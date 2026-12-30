//! A boolean array of any rank, and its persistent form by the boolean buffer contract
//! (docs/BooleanBufferContract.md): the rows of the last axis packed LSB0 and byte-aligned, the padding zero, a
//! JSON manifest with the shape, the identity of the axes and the SHA-256 of the payload.

use math_text::{Text, text};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::relation::Relation;
use super::set::{Subset, Universe, WORD, hex, same, tail, words, zeros};

/// Sizes and byte counts of a buffer stay below 2⁵³, so that JavaScript reads them exactly.
const EXACT: u64 = 1 << 53;

/// A refusal of the contract's reader: the code of the check that failed (section 3), and why.
#[derive(Clone, Debug, PartialEq)]
pub struct Fault {
    pub code: &'static str,
    pub reason: Text,
}

fn fault(code: &'static str, reason: Text) -> Fault {
    Fault { code, reason }
}

/// χ : A₀ × … × Aₙ₋₁ → 𝔹. Each index of the leading axes is a row of the last axis, in words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoolArray {
    axes: Vec<Universe>,
    /// Words of a row.
    stride: usize,
    words: Vec<u64>,
}

impl BoolArray {
    /// All false.
    pub fn new(axes: Vec<Universe>) -> Result<Self, Text> {
        let Some(last) = axes.last() else {
            return Err(text!("a boolean array has at least one axis"));
        };
        let stride = words(last.size());
        let rows = axes[..axes.len() - 1]
            .iter()
            .try_fold(1usize, |n, a| n.checked_mul(a.size()));
        Ok(Self {
            words: zeros(rows.and_then(|r| r.checked_mul(stride)))?,
            axes,
            stride,
        })
    }

    pub fn axes(&self) -> &[Universe] {
        &self.axes
    }

    pub fn shape(&self) -> Vec<usize> {
        self.axes.iter().map(Universe::size).collect()
    }

    fn rows(&self) -> usize {
        self.axes[..self.axes.len() - 1].iter().map(Universe::size).product()
    }

    fn offset(&self, index: &[usize]) -> Result<(usize, u64), Text> {
        if index.len() != self.axes.len() || index.iter().zip(&self.axes).any(|(i, a)| *i >= a.size()) {
            return Err(text!(
                "index ${index} outside a boolean array of shape ${shape}",
                index = format!("{index:?}"),
                shape = format!("{:?}", self.shape())
            ));
        }
        let (lead, last) = index.split_at(index.len() - 1);
        let row = lead.iter().zip(&self.axes).fold(0usize, |r, (i, a)| r * a.size() + i);
        Ok((row * self.stride + last[0] / WORD, 1u64 << (last[0] % WORD)))
    }

    pub fn get(&self, index: &[usize]) -> Result<bool, Text> {
        let (w, b) = self.offset(index)?;
        Ok(self.words[w] & b != 0)
    }

    pub fn set(&mut self, index: &[usize], value: bool) -> Result<(), Text> {
        let (w, b) = self.offset(index)?;
        if value {
            self.words[w] |= b;
        } else {
            self.words[w] &= !b;
        }
        Ok(())
    }

    /// An array of these axes from its elements in row-major order, as many as the axes have.
    pub fn from_elements(axes: Vec<Universe>, elements: impl IntoIterator<Item = bool>) -> Result<Self, Text> {
        let mut a = Self::new(axes)?;
        let last = a.axes[a.axes.len() - 1].size();
        let (mut row, mut j, mut count) = (0usize, 0usize, 0usize);
        let total = if last == 0 { 0 } else { a.rows() * last };
        for e in elements {
            if count == total {
                return Err(text!(
                    "more elements than a boolean array of shape ${shape} has",
                    shape = format!("{:?}", a.shape())
                ));
            }
            if e {
                a.words[row * a.stride + j / WORD] |= 1u64 << (j % WORD);
            }
            count += 1;
            j += 1;
            if j == last {
                j = 0;
                row += 1;
            }
        }
        if count != total {
            return Err(text!(
                "${given} elements for a boolean array of shape ${shape}",
                given = count,
                shape = format!("{:?}", a.shape())
            ));
        }
        Ok(a)
    }

    fn zip(&self, o: &Self, f: impl Fn(u64, u64) -> u64) -> Result<Self, Text> {
        if self.axes.len() != o.axes.len() {
            return Err(text!(
                "boolean arrays of shapes ${left} and ${right}",
                left = format!("{:?}", self.shape()),
                right = format!("{:?}", o.shape())
            ));
        }
        for (a, b) in self.axes.iter().zip(&o.axes) {
            same(a, b)?;
        }
        let words = self.words.iter().zip(&o.words).map(|(a, b)| f(*a, *b)).collect();
        Ok(Self {
            axes: self.axes.clone(),
            stride: self.stride,
            words,
        })
    }

    /// a ∧ b, element by element, over the same axes.
    pub fn and(&self, o: &Self) -> Result<Self, Text> {
        self.zip(o, |a, b| a & b)
    }

    /// a ∨ b.
    pub fn or(&self, o: &Self) -> Result<Self, Text> {
        self.zip(o, |a, b| a | b)
    }

    /// a ⊕ b.
    pub fn xor(&self, o: &Self) -> Result<Self, Text> {
        self.zip(o, |a, b| a ^ b)
    }

    /// ¬a, the bits after the last element of each row kept zero.
    pub fn not(&self) -> Self {
        let mask = tail(self.axes[self.axes.len() - 1].size());
        let mut words: Vec<u64> = self.words.iter().map(|w| !w).collect();
        if self.stride > 0 {
            for row in words.chunks_mut(self.stride) {
                row[self.stride - 1] &= mask;
            }
        }
        Self {
            axes: self.axes.clone(),
            stride: self.stride,
            words,
        }
    }

    /// Whether an element is true.
    pub fn any(&self) -> bool {
        self.words.iter().any(|w| *w != 0)
    }

    /// The number of true elements.
    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// The elements in row-major order.
    pub fn to_bools(&self) -> Vec<bool> {
        let last = self.axes[self.axes.len() - 1].size();
        let rows = if last == 0 { 0 } else { self.rows() };
        let mut out = Vec::with_capacity(rows * last);
        for r in 0..rows {
            for j in 0..last {
                out.push(self.words[r * self.stride + j / WORD] & (1u64 << (j % WORD)) != 0);
            }
        }
        out
    }

    /// The payload and its manifest (section 4): the same bits give the same bytes on every machine.
    pub fn encode(&self) -> (Value, Vec<u8>) {
        let last = self.axes[self.axes.len() - 1].size();
        let row_bytes = last.div_ceil(8);
        let rows = if row_bytes == 0 { 0 } else { self.rows() };
        let mut payload = Vec::with_capacity(rows * row_bytes);
        for r in 0..rows {
            let row = &self.words[r * self.stride..(r + 1) * self.stride];
            payload.extend(row.iter().flat_map(|w| w.to_le_bytes()).take(row_bytes));
        }
        let axes: Vec<Value> = self
            .axes
            .iter()
            .map(|a| match a.member_digest() {
                Some(d) => json!({"size": a.size(), "memberDigest": d}),
                None => json!({"size": a.size()}),
            })
            .collect();
        let manifest = json!({
            "version": 1,
            "shape": self.shape(),
            "layout": "row-major",
            "bitOrder": "lsb0",
            "rowStrideBytes": row_bytes,
            "encoding": "packed",
            "axes": axes,
            "payloadChecksum": format!("sha256:{}", hex(&Sha256::digest(&payload))),
        });
        (manifest, payload)
    }

    /// Reads a buffer by the checks of section 3, in their order, refusing at the first that fails: nothing is
    /// allocated for the bits before the size is within `max_bytes`, nothing is used before the checksum.
    /// `expected` are the sets the reader expects on each axis; an axis whose expected set has member ids must
    /// carry the same `memberDigest`.
    pub fn decode(
        manifest: &Value,
        payload: &[u8],
        expected: Option<&[Universe]>,
        max_bytes: u64,
    ) -> Result<Self, Fault> {
        let m = manifest
            .as_object()
            .ok_or_else(|| fault("BB001", text!("a buffer's manifest is not a JSON object")))?;
        if m.get("version").and_then(Value::as_u64) != Some(1) {
            return Err(fault("BB001", text!("a boolean buffer of a version other than 1")));
        }
        let is = |k: &str, v: &str| m.get(k).and_then(Value::as_str) == Some(v);
        if !(is("layout", "row-major") && is("bitOrder", "lsb0") && is("encoding", "packed")) {
            return Err(fault(
                "BB007",
                text!("a boolean buffer whose layout, bit order or encoding is not row-major, lsb0, packed"),
            ));
        }
        let shape = shape_of(m)?;
        let last = shape[shape.len() - 1];
        let row_bytes = last.div_ceil(8);
        let rows = shape[..shape.len() - 1].iter().try_fold(1u64, |n, d| n.checked_mul(*d));
        let bytes = rows.and_then(|r| r.checked_mul(row_bytes)).filter(|b| *b < EXACT);
        let (Some(rows), Some(bytes)) = (rows, bytes) else {
            return Err(fault(
                "BB002",
                text!("a boolean buffer of more bytes than a manifest counts exactly"),
            ));
        };
        if m.get("rowStrideBytes").and_then(Value::as_u64) != Some(row_bytes) {
            return Err(fault(
                "BB002",
                text!(
                    "a row stride that is not the one of the shape, ${stride} bytes",
                    stride = row_bytes
                ),
            ));
        }
        if bytes > max_bytes {
            return Err(fault(
                "BB008",
                text!(
                    "a boolean buffer of ${bytes} bytes, past the reader's limit of ${limit}",
                    bytes,
                    limit = max_bytes
                ),
            ));
        }
        if payload.len() as u64 != bytes {
            return Err(fault(
                "BB003",
                text!(
                    "a boolean buffer of ${given} bytes where its shape has ${bytes}",
                    given = payload.len(),
                    bytes
                ),
            ));
        }
        let checksum = format!("sha256:{}", hex(&Sha256::digest(payload)));
        if m.get("payloadChecksum").and_then(Value::as_str) != Some(checksum.as_str()) {
            return Err(fault(
                "BB005",
                text!("a boolean buffer whose bytes are not those of its checksum"),
            ));
        }
        let (rows, row_bytes, last) = (rows as usize, row_bytes as usize, last as usize);
        if row_bytes > 0 && last % 8 != 0 {
            let pad = 0xFFu8 << (last % 8);
            if (0..rows).any(|r| payload[r * row_bytes + row_bytes - 1] & pad != 0) {
                return Err(fault("BB004", text!("a boolean buffer with a padding bit set")));
            }
        }
        let axes = axes_of(m, &shape, expected)?;
        let stride = words(last);
        let mut out = Self::new(axes).map_err(|e| fault("BB008", e))?;
        for r in 0..if row_bytes == 0 { 0 } else { rows } {
            let row = &payload[r * row_bytes..(r + 1) * row_bytes];
            for (w, chunk) in row.chunks(8).enumerate() {
                let mut b = [0u8; 8];
                b[..chunk.len()].copy_from_slice(chunk);
                out.words[r * stride + w] = u64::from_le_bytes(b);
            }
        }
        Ok(out)
    }
}

/// The shape of a manifest: a rank of at least one, whole sizes below 2⁵³ (BB002).
fn shape_of(m: &Map<String, Value>) -> Result<Vec<u64>, Fault> {
    let bad = || {
        fault(
            "BB002",
            text!("a boolean buffer's shape is not a list of whole numbers from 0 to 2^53 - 1"),
        )
    };
    let shape = m.get("shape").and_then(Value::as_array).ok_or_else(bad)?;
    if shape.is_empty() {
        return Err(bad());
    }
    shape
        .iter()
        .map(|d| d.as_u64().filter(|d| *d < EXACT).ok_or_else(bad))
        .collect()
}

/// The axes of a manifest, each its size and, when it has one, the digest of its members; checked against the sets
/// the reader expects (BB006).
fn axes_of(m: &Map<String, Value>, shape: &[u64], expected: Option<&[Universe]>) -> Result<Vec<Universe>, Fault> {
    let given: Vec<Option<&Value>> = match m.get("axes") {
        None => vec![None; shape.len()],
        Some(a) => {
            let a = a.as_array().filter(|a| a.len() == shape.len()).ok_or_else(|| {
                fault(
                    "BB006",
                    text!("a boolean buffer whose axes are not one for each size of its shape"),
                )
            })?;
            a.iter().map(Some).collect()
        }
    };
    let mut axes = Vec::with_capacity(shape.len());
    for (k, (size, axis)) in shape.iter().zip(given).enumerate() {
        if let Some(axis) = axis
            && axis.get("size").and_then(Value::as_u64) != Some(*size)
        {
            return Err(fault(
                "BB006",
                text!(
                    "axis ${axis} of a boolean buffer has another size than its shape",
                    axis = k
                ),
            ));
        }
        let digest = match axis.and_then(|a| a.get("memberDigest")) {
            None => None,
            Some(d) => Some(digest_of(d).ok_or_else(|| {
                fault(
                    "BB006",
                    text!(
                        "axis ${axis} of a boolean buffer has a member digest that is not sha256: and 64 hex digits",
                        axis = k
                    ),
                )
            })?),
        };
        let size = *size as usize;
        if let Some(want) = expected.and_then(|e| e.get(k))
            && (want.size() != size || (want.digest().is_some() && want.digest() != digest))
        {
            return Err(fault(
                "BB006",
                text!(
                    "axis ${axis} of a boolean buffer runs over other members than the set expected",
                    axis = k
                ),
            ));
        }
        axes.push(Universe::with_digest(size, digest));
    }
    Ok(axes)
}

fn digest_of(v: &Value) -> Option<[u8; 32]> {
    let h = v.as_str()?.strip_prefix("sha256:")?;
    if h.len() != 64 || !h.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
        return None;
    }
    let mut d = [0u8; 32];
    for (i, b) in d.iter_mut().enumerate() {
        *b = u8::from_str_radix(&h[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(d)
}

impl From<&Subset> for BoolArray {
    fn from(s: &Subset) -> Self {
        Self {
            axes: vec![s.universe().clone()],
            stride: words(s.universe().size()),
            words: s.words().to_vec(),
        }
    }
}

impl From<&Relation> for BoolArray {
    fn from(r: &Relation) -> Self {
        Self {
            axes: vec![r.rows().clone(), r.cols().clone()],
            stride: words(r.cols().size()),
            words: r.words().to_vec(),
        }
    }
}

impl TryFrom<BoolArray> for Subset {
    type Error = Text;
    fn try_from(a: BoolArray) -> Result<Self, Text> {
        match a.axes.as_slice() {
            [u] => Subset::from_words(u, a.words),
            _ => Err(text!(
                "a boolean array of rank ${rank} is not a subset of one set",
                rank = a.axes.len()
            )),
        }
    }
}

impl TryFrom<BoolArray> for Relation {
    type Error = Text;
    fn try_from(a: BoolArray) -> Result<Self, Text> {
        match a.axes.as_slice() {
            [r, c] => Relation::from_words(r, c, a.words),
            _ => Err(text!(
                "a boolean array of rank ${rank} is not a relation between two sets",
                rank = a.axes.len()
            )),
        }
    }
}
