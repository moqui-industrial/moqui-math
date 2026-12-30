//! Pure-Rust CPU tensor runtime, `.npy` & `.safetensors` readers, broadcast, and 36 reference ops.

use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorData {
    pub shape: Vec<usize>,
    /// Row-major; the real parts of complex numbers.
    pub data: Vec<f64>,
    /// The imaginary parts, as many as `data`, when the numbers are complex (Language.md 8.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imaginary: Option<Vec<f64>>,
}

impl TensorData {
    pub fn new(shape: Vec<usize>, data: Vec<f64>) -> Result<Self, String> {
        // an overflow is a product that no data has
        let expected = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d));
        if expected != Some(data.len()) {
            let expected = expected.map_or("too many".to_string(), |n| n.to_string());
            return Err(format!(
                "tensor shape {shape:?} expects {expected} elements, got {}",
                data.len()
            ));
        }
        Ok(Self { shape, data, imaginary: None })
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let n = shape.iter().product();
        Self {
            shape,
            data: vec![0.0; n],
            imaginary: None,
        }
    }

    /// Complex numbers from their parts.
    pub fn complex(shape: Vec<usize>, data: Vec<f64>, imaginary: Vec<f64>) -> Result<Self, String> {
        if data.len() != imaginary.len() {
            return Err(format!("{} real parts and {} imaginary ones", data.len(), imaginary.len()));
        }
        Ok(Self { imaginary: Some(imaginary), ..Self::new(shape, data)? })
    }

    /// The bytes of its numbers in memory.
    pub fn bytes(&self) -> usize {
        (self.data.len() + self.imaginary.as_ref().map_or(0, Vec::len)) * 8
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

/// Reads a NumPy `.npy` file (v1.0/v2.0/v3.0) into `TensorData`.
pub fn read_npy(bytes: &[u8]) -> Result<TensorData, String> {
    let (descr, shape, by_columns, data_offset) = npy_header(bytes)?;
    let raw = &bytes[data_offset..];
    let t = match descr.as_str() {
        "<c16" => pairs(shape, decode_typed_bytes("<f8", raw)?)?,
        "<c8" => pairs(shape, decode_typed_bytes("<f4", raw)?)?,
        _ => TensorData::new(shape, decode_typed_bytes(&descr, raw)?)?,
    };
    Ok(if by_columns { from_columns(t) } else { t })
}

/// Complex numbers written one after the other, each as its real and its imaginary part.
fn pairs(shape: Vec<usize>, parts: Vec<f64>) -> Result<TensorData, String> {
    if !parts.len().is_multiple_of(2) {
        return Err("a complex number without its imaginary part".into());
    }
    let (re, im) = parts.chunks_exact(2).map(|p| (p[0], p[1])).unzip();
    TensorData::complex(shape, re, im)
}

/// The elements of a tensor stored with its first axis fastest (`fortran_order`), in row-major order.
fn from_columns(t: TensorData) -> TensorData {
    if t.shape.len() < 2 || t.data.is_empty() {
        return t;
    }
    let mut strides = vec![1; t.shape.len()];
    for k in 1..t.shape.len() {
        strides[k] = strides[k - 1] * t.shape[k - 1];
    }
    let mut at = vec![0; t.shape.len()];
    let mut from = Vec::with_capacity(t.data.len());
    for _ in 0..t.data.len() {
        from.push(at.iter().zip(&strides).map(|(i, s)| i * s).sum::<usize>());
        for k in (0..at.len()).rev() {
            at[k] += 1;
            if at[k] < t.shape[k] {
                break;
            }
            at[k] = 0;
        }
    }
    let rows = |v: &Vec<f64>| from.iter().map(|i| v[*i]).collect();
    TensorData { data: rows(&t.data), imaginary: t.imaginary.as_ref().map(rows), shape: t.shape }
}

/// The element type of a `.npy` file: its kind (`f` floating point, `i` signed integer, `u` unsigned integer, `b`
/// boolean, `c` complex) and its width in bytes (Language.md 8.6, `E021`).
pub fn npy_element(bytes: &[u8]) -> Result<(char, usize), String> {
    let (descr, _, _, _) = npy_header(bytes)?;
    if descr == "bf16" {
        return Ok(('f', 2));
    }
    let code = descr.trim_start_matches(['<', '|', '=']);
    let mut chars = code.chars();
    let kind = match chars.next() {
        Some('V') => 'f',
        Some('?') => return Ok(('b', 1)),
        Some(k @ ('f' | 'i' | 'u' | 'b' | 'c')) => k,
        _ => return Err(format!("unsupported dtype `{descr}`")),
    };
    let width = chars.as_str().parse().map_err(|_| format!("unsupported dtype `{descr}`"))?;
    Ok((kind, width))
}

/// The `descr`, the shape, whether the data are by columns, and their offset, of a `.npy` file.
fn npy_header(bytes: &[u8]) -> Result<(String, Vec<usize>, bool, usize), String> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("invalid .npy magic header".into());
    }
    let major = bytes[6];
    let (header_len, data_offset) = if major == 1 {
        let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (len, 10 + len)
    } else {
        if bytes.len() < 12 {
            return Err("truncated .npy v2 header".into());
        }
        let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (len, 12 + len)
    };
    if bytes.len() < data_offset {
        return Err("truncated .npy payload".into());
    }
    let header = std::str::from_utf8(&bytes[data_offset - header_len..data_offset])
        .map_err(|e| format!("invalid .npy header UTF-8: {e}"))?;

    let descr = extract_py_str(header, "'descr'")?;
    let shape = extract_py_shape(header)?;
    let order = header.split_once("'fortran_order'").map(|(_, rest)| rest.trim_start_matches([' ', ':']));
    let by_columns = match order {
        Some(rest) if rest.starts_with("True") => true,
        Some(rest) if rest.starts_with("False") => false,
        _ => return Err("malformed .npy fortran_order".into()),
    };
    Ok((descr, shape, by_columns, data_offset))
}

/// A `.npy` (v1, little-endian `float64` or `complex128`, C order) of `t`.
pub fn write_npy(t: &TensorData) -> Vec<u8> {
    if let Some(im) = &t.imaginary {
        let mut out = npy_prefix(t, "<c16");
        for (x, y) in t.data.iter().zip(im) {
            out.extend(x.to_le_bytes());
            out.extend(y.to_le_bytes());
        }
        return out;
    }
    let mut out = npy_prefix(t, "<f8");
    for x in &t.data {
        out.extend(x.to_le_bytes());
    }
    out
}

fn npy_prefix(t: &TensorData, descr: &str) -> Vec<u8> {
    let shape = match t.shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", t.shape[0]),
        _ => format!("({})", t.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header.as_bytes());
    out
}

/// Persist the declared type. Worker transport continues to use write_npy (f64).
pub fn write_typed_npy(t: &TensorData, element: &str) -> Result<(Vec<u8>, &'static str), String> {
    if let Some(im) = &t.imaginary {
        return match element {
            "DtComplex128" => Ok((write_npy(t), "complex128")),
            "DtComplex64" => {
                let mut out = npy_prefix(t, "<c8");
                for (i, x) in t.data.iter().zip(im).flat_map(|(x, y)| [*x, *y]).enumerate() {
                    if x.is_finite() && !(x as f32).is_finite() {
                        return Err(format!("element {} ({x}) cannot be stored as {element}", i / 2));
                    }
                    out.extend((x as f32).to_le_bytes());
                }
                Ok((out, "complex64"))
            }
            _ => Err(format!("complex numbers cannot be stored as {element}")),
        };
    }
    // a real value of a complex record
    if element.starts_with("DtComplex") {
        return write_typed_npy(&TensorData { imaginary: Some(vec![0.0; t.data.len()]), ..t.clone() }, element);
    }
    let (descr, name) = match element {
        "DtFloat64" => return Ok((write_npy(t), "float64")),
        "DtFloat32" => ("<f4", "float32"),
        "DtFloat16" => ("<f2", "float16"),
        "DtBool" => ("|b1", "bool"),
        "DtInt8" => ("|i1", "int8"),
        "DtUInt8" => ("|u1", "uint8"),
        "DtInt32" => ("<i4", "int32"),
        "DtInt64" => ("<i8", "int64"),
        _ => return Err(format!("no lossless NPY encoding from real values for {element}")),
    };
    let mut out = npy_prefix(t, descr);
    for (i, &x) in t.data.iter().enumerate() {
        let integer = x.fract() == 0.0;
        match descr {
            "|b1" if x == 0.0 || x == 1.0 => out.push(x as u8),
            "|i1" if integer && (-128.0..128.0).contains(&x) => out.push(x as i8 as u8),
            "|u1" if integer && (0.0..256.0).contains(&x) => out.push(x as u8),
            "<i4" if integer && (i32::MIN as f64..=i32::MAX as f64).contains(&x) => out.extend((x as i32).to_le_bytes()),
            "<i8" if integer && (i64::MIN as f64..-(i64::MIN as f64)).contains(&x) => out.extend((x as i64).to_le_bytes()),
            "<f4" if (x as f32).is_finite() => out.extend((x as f32).to_le_bytes()),
            "<f2" if f16::from_f64(x).is_finite() => out.extend(f16::from_f64(x).to_le_bytes()),
            _ => return Err(format!("element {i} ({x}) cannot be stored as {element}")),
        }
    }
    Ok((out, name))
}

fn size_of(n: &serde_json::Value, name: &str) -> Result<usize, String> {
    n.as_u64()
        .and_then(|x| usize::try_from(x).ok())
        .ok_or_else(|| format!("size {n} in the shape of `{name}` is not valid"))
}

/// Reads a `.safetensors` file into a map of tensor name -> `TensorData`.
pub fn read_safetensors(bytes: &[u8]) -> Result<HashMap<String, TensorData>, String> {
    if bytes.len() < 8 {
        return Err("truncated safetensors header".into());
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let base = 8usize.checked_add(header_len).ok_or("truncated safetensors metadata")?;
    if bytes.len() < base {
        return Err("truncated safetensors metadata".into());
    }
    let meta: serde_json::Value =
        serde_json::from_slice(&bytes[8..base]).map_err(|e| format!("invalid safetensors JSON: {e}"))?;
    let obj = meta
        .as_object()
        .ok_or_else(|| "safetensors header is not an object".to_string())?;
    let mut out = HashMap::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = val
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("missing dtype for `{name}`"))?;
        let shape: Vec<usize> = val
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("missing shape for `{name}`"))?
            .iter()
            .map(|n| size_of(n, name))
            .collect::<Result<_, _>>()?;
        let offsets = val
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("missing data_offsets for `{name}`"))?;
        let start = offsets.first().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let end = offsets.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let raw = bytes
            .get(base.saturating_add(start)..base.saturating_add(end))
            .ok_or_else(|| format!("out-of-bounds safetensors slice for `{name}`"))?;
        let descr = match dtype {
            "F64" => "<f8",
            "F32" => "<f4",
            "F16" => "<f2",
            "BF16" => "bf16",
            "I64" => "<i8",
            "I32" => "<i4",
            other => return Err(format!("unsupported safetensors dtype `{other}`")),
        };
        let data = decode_typed_bytes(descr, raw)?;
        out.insert(name.clone(), TensorData::new(shape, data)?);
    }
    Ok(out)
}

/// The entry `name` of a `.safetensors` file: its `dtype`, its shape and its bytes; `None` when the file has none.
fn safetensors_entry<'b>(bytes: &'b [u8], name: &str) -> Result<Option<(String, Vec<usize>, &'b [u8])>, String> {
    if bytes.len() < 8 {
        return Err("truncated safetensors header".into());
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let base = 8usize.checked_add(header_len).ok_or("truncated safetensors metadata")?;
    if bytes.len() < base {
        return Err("truncated safetensors metadata".into());
    }
    let meta: serde_json::Value =
        serde_json::from_slice(&bytes[8..base]).map_err(|e| format!("invalid safetensors JSON: {e}"))?;
    let Some(val) = meta.get(name).filter(|_| name != "__metadata__") else {
        return Ok(None);
    };
    let dtype = val
        .get("dtype")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("missing dtype for `{name}`"))?;
    let shape: Vec<usize> = val
        .get("shape")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing shape for `{name}`"))?
        .iter()
        .map(|n| size_of(n, name))
        .collect::<Result<_, _>>()?;
    let offsets = val
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing data_offsets for `{name}`"))?;
    let start = offsets.first().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let end = offsets.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let raw = bytes
        .get(base.saturating_add(start)..base.saturating_add(end))
        .ok_or_else(|| format!("out-of-bounds safetensors slice for `{name}`"))?;
    Ok(Some((dtype.to_string(), shape, raw)))
}

/// The element kind and width of the tensor `name` of a `.safetensors` file, as `npy_element`; `None` when the file
/// has no tensor of that name.
pub fn safetensors_element(bytes: &[u8], name: &str) -> Result<Option<(char, usize)>, String> {
    let Some((dtype, _, _)) = safetensors_entry(bytes, name)? else {
        return Ok(None);
    };
    Ok(Some(match dtype.as_str() {
        "F64" => ('f', 8),
        "F32" => ('f', 4),
        "F16" | "BF16" => ('f', 2),
        "I64" => ('i', 8),
        "I32" => ('i', 4),
        other => return Err(format!("unsupported dtype `{other}`")),
    }))
}

/// The tensor `name` of a `.safetensors` file, only that one decoded.
pub fn read_safetensors_tensor(bytes: &[u8], name: &str) -> Result<TensorData, String> {
    let (dtype, shape, raw) =
        safetensors_entry(bytes, name)?.ok_or_else(|| format!("no tensor `{name}` in the file"))?;
    let descr = match dtype.as_str() {
        "F64" => "<f8",
        "F32" => "<f4",
        "F16" => "<f2",
        "BF16" => "bf16",
        "I64" => "<i8",
        "I32" => "<i4",
        other => return Err(format!("unsupported safetensors dtype `{other}`")),
    };
    TensorData::new(shape, decode_typed_bytes(descr, raw)?)
}

/// A whole number as `f64`, if it is one: above 2^53 not all are.
fn whole(v: i64) -> Result<f64, String> {
    let x = v as f64;
    if x as i128 == i128::from(v) {
        Ok(x)
    } else {
        Err(format!("the int64 element {v} is not exact in f64, in which the engines compute"))
    }
}

fn decode_typed_bytes(descr: &str, raw: &[u8]) -> Result<Vec<f64>, String> {
    let width = match descr.trim_start_matches(['<', '|']) {
        "f8" | "i8" if !descr.starts_with('|') => 8,
        "f4" | "i4" => 4,
        "f2" | "V2" | "bf16" => 2,
        _ => 1,
    };
    if !raw.len().is_multiple_of(width) {
        return Err(format!("{} bytes of data are no whole number of `{descr}` elements", raw.len()));
    }
    match descr {
        "|b1" | "b1" => Ok(raw.iter().map(|&x| if x == 0 { 0.0 } else { 1.0 }).collect()),
        "|i1" | "i1" => Ok(raw.iter().map(|&x| x as i8 as f64).collect()),
        "|u1" | "u1" => Ok(raw.iter().map(|&x| x as f64).collect()),
        "<f8" | "f8" => Ok(raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        "<f4" | "f4" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect()),
        "<f2" | "f2" => Ok(raw
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f64())
            .collect()),
        "bf16" | "<V2" => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes(c.try_into().unwrap()).to_f64())
            .collect()),
        "<i8" | "i8" => Ok(raw
            .chunks_exact(8)
            .map(|c| whole(i64::from_le_bytes(c.try_into().unwrap())))
            .collect::<Result<_, _>>()?),
        "<i4" | "i4" => Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect()),
        other => Err(format!("unsupported dtype `{other}`")),
    }
}

fn extract_py_str(header: &str, key: &str) -> Result<String, String> {
    let idx = header
        .find(key)
        .ok_or_else(|| format!("missing {key} in .npy header"))?;
    let rest = &header[idx + key.len()..];
    let q1 = rest.find('\'').ok_or("malformed .npy string")? + 1;
    let q2 = rest[q1..].find('\'').ok_or("malformed .npy string")?;
    Ok(rest[q1..q1 + q2].to_string())
}

fn extract_py_shape(header: &str) -> Result<Vec<usize>, String> {
    let idx = header
        .find("'shape'")
        .ok_or_else(|| "missing 'shape' in .npy header".to_string())?;
    let rest = &header[idx..];
    let p1 = rest.find('(').ok_or("malformed .npy shape")? + 1;
    let p2 = rest[p1..].find(')').ok_or("malformed .npy shape")?;
    let inner = &rest[p1..p1 + p2];
    inner
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| format!("size `{s}` in the .npy shape is not valid")))
        .collect()
}

/// Computes NumPy broadcast shape or returns shape mismatch error.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, String> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for i in 0..rank {
        let da = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
        let db = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
        if da != db && da != 1 && db != 1 {
            return Err(format!("incompatible broadcast shapes {a:?} and {b:?}"));
        }
        // A size-1 axis stretches to the other one, also to 0: [1] against [0] is [0], an empty result.
        out[rank - 1 - i] = if da == 1 { db } else { da };
    }
    Ok(out)
}

fn flat_to_coords(mut idx: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0; shape.len()];
    for i in (0..shape.len()).rev() {
        let d = shape[i].max(1);
        coords[i] = idx % d;
        idx /= d;
    }
    coords
}

fn coords_to_flat(coords: &[usize], shape: &[usize]) -> usize {
    let mut flat = 0;
    let offset = coords.len().saturating_sub(shape.len());
    for (i, &dim) in shape.iter().enumerate() {
        let c = if dim <= 1 { 0 } else { coords[offset + i] };
        flat = flat * dim + c;
    }
    flat
}

pub fn binary_broadcast(a: &TensorData, b: &TensorData, f: impl Fn(f64, f64) -> f64) -> Result<TensorData, String> {
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    let n: usize = shape.iter().product();
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        let coords = flat_to_coords(i, &shape);
        let va = a.data[coords_to_flat(&coords, &a.shape)];
        let vb = b.data[coords_to_flat(&coords, &b.shape)];
        data.push(f(va, vb));
    }
    TensorData::new(shape, data)
}

pub fn unary_map(a: &TensorData, f: impl Fn(f64) -> f64) -> TensorData {
    TensorData {
        shape: a.shape.clone(),
        data: a.data.iter().copied().map(f).collect(),
        imaginary: None,
    }
}

pub fn matmul_2d(a: &TensorData, b: &TensorData) -> Result<TensorData, String> {
    if a.shape.len() != 2 || b.shape.len() != 2 {
        return Err(format!(
            "matmul_2d expects 2D tensors, got {:?} and {:?}",
            a.shape, b.shape
        ));
    }
    let (m, k1) = (a.shape[0], a.shape[1]);
    let (k2, n) = (b.shape[0], b.shape[1]);
    if k1 != k2 {
        return Err(format!("incompatible matmul shapes: ({m}x{k1}) * ({k2}x{n})"));
    }
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for k in 0..k1 {
            let aik = a.data[i * k1 + k];
            for j in 0..n {
                out[i * n + j] += aik * b.data[k * n + j];
            }
        }
    }
    TensorData::new(vec![m, n], out)
}

pub fn relu(a: &TensorData) -> TensorData {
    unary_map(a, |x| x.max(0.0))
}

/// `x Φ(x)` with the Gaussian CDF, as `torch.nn.GELU(approximate='none')`.
pub fn gelu_exact(a: &TensorData) -> TensorData {
    unary_map(a, |x| 0.5 * x * (1.0 + libm::erf(x / std::f64::consts::SQRT_2)))
}

pub fn gelu_tanh(a: &TensorData) -> TensorData {
    let c = (2.0_f64 / std::f64::consts::PI).sqrt();
    unary_map(a, |x| 0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh()))
}

pub fn silu(a: &TensorData) -> TensorData {
    unary_map(a, |x| x / (1.0 + (-x).exp()))
}

pub fn sigmoid(a: &TensorData) -> TensorData {
    unary_map(a, |x| 1.0 / (1.0 + (-x).exp()))
}

pub fn softmax_last(a: &TensorData) -> Result<TensorData, String> {
    let last = *a.shape.last().ok_or("cannot softmax scalar")?;
    let outer = a.data.len() / last;
    let mut out = vec![0.0; a.data.len()];
    for o in 0..outer {
        let slice = &a.data[o * last..(o + 1) * last];
        let max_v = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for (j, &v) in slice.iter().enumerate() {
            let e = (v - max_v).exp();
            out[o * last + j] = e;
            sum += e;
        }
        for j in 0..last {
            out[o * last + j] /= sum;
        }
    }
    TensorData::new(a.shape.clone(), out)
}

#[test]
fn declared_npy_types_round_trip() {
    for (typ, kind, width) in [("DtBool",'b',1),("DtInt8",'i',1),("DtUInt8",'u',1),
        ("DtInt32",'i',4),("DtInt64",'i',8),("DtFloat16",'f',2),("DtFloat32",'f',4),("DtFloat64",'f',8)] {
        let t = TensorData::new(vec![8193], (0..8193).map(|i| (i%2) as f64).collect()).unwrap();
        let (bytes, _) = write_typed_npy(&t,typ).unwrap();
        assert_eq!(npy_element(&bytes).unwrap(), (kind,width));
        assert_eq!(read_npy(&bytes).unwrap().data, t.data);
    }
    for (typ,x) in [("DtBool",2.),("DtUInt8",-1.),("DtInt8",128.),("DtInt32",0.5),
        ("DtInt64",2f64.powi(63)),("DtFloat16",1e20),("DtFloat32",1e100),("DtComplex64",1e100)] {
        assert!(write_typed_npy(&TensorData::new(vec![1], vec![x]).unwrap(),typ).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn npy_and_safetensors_parity_with_groovy_math_fixtures() {
        let gm = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test/fixtures/groovy-math");
        let neg_bytes = std::fs::read(gm.join("decoder_ops/ops/neg.npy")).unwrap();
        let neg = read_npy(&neg_bytes).unwrap();
        assert!(!neg.data.is_empty());

        let st_bytes = std::fs::read(gm.join("safetensors/fixture.safetensors")).unwrap();
        let tensors = read_safetensors(&st_bytes).unwrap();
        assert!(!tensors.is_empty());
        if let Some(w_f32) = tensors.get("weight_f32") {
            let exp_bytes = std::fs::read(gm.join("safetensors/expected_weight_f32.npy")).unwrap();
            let exp = read_npy(&exp_bytes).unwrap();
            assert_eq!(w_f32.shape, exp.shape);
            for (a, b) in w_f32.data.iter().zip(exp.data.iter()) {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }

    /// A file with the header `header` of the stated length and 16 bytes of data.
    fn safetensors(header: &str, length: u64) -> Vec<u8> {
        [&length.to_le_bytes()[..], header.as_bytes(), &[0; 16]].concat()
    }

    #[test]
    fn a_broken_safetensors_file_is_refused() {
        let of = |dtype: &str, offsets: &str| {
            let h = format!(r#"{{"w":{{"dtype":"{dtype}","shape":[2],"data_offsets":{offsets}}}}}"#);
            safetensors(&h, h.len() as u64)
        };
        let error = |bytes: &[u8], name: &str| {
            assert!(read_safetensors(bytes).is_err() || name != "w");
            read_safetensors_tensor(bytes, name).unwrap_err()
        };
        assert_eq!(read_safetensors_tensor(&of("I64", "[0,16]"), "w").unwrap().data, [0.0, 0.0]);
        assert!(error(&of("I64", "[0,16]"), "missing").contains("`missing`"));
        assert!(error(&of("U8", "[0,2]"), "w").contains("dtype `U8`"));
        assert!(error(&of("I64", "[0,64]"), "w").contains("out-of-bounds"));
        assert!(error(&of("I64", "[18446744073709551615,18446744073709551615]"), "w").contains("out-of-bounds"));
        for length in [1 << 40, u64::MAX] {
            assert!(error(&safetensors("{}", length), "w").contains("truncated"));
        }
    }

    #[test]
    fn rejects_incompatible_broadcast_shapes() {
        let a = TensorData::zeros(vec![2, 3]);
        let b = TensorData::zeros(vec![4, 2]);
        assert!(binary_broadcast(&a, &b, |x, y| x + y).is_err());
    }
}
