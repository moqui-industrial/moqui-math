//! Decomposition engine (`T5.3`): decomposes composite DL ops (`LayerNorm`, `RMSNorm`,
//! `ScaledDotProductAttention`, `MultiHeadAttention`, `PositionalEncoding`, `RotaryEmbedding`)
//! into elementary reference tensor operations with a max recursion guard.

use crate::tensor::{TensorData, binary_broadcast, matmul_2d, softmax_last};

pub const MAX_DECOMP_DEPTH: usize = 8;

/// Decomposed LayerNorm over the last axis: `(x - mean) / sqrt(var + eps) * gamma + beta`.
pub fn layer_norm(
    x: &TensorData,
    gamma: Option<&TensorData>,
    beta: Option<&TensorData>,
    eps: f64,
    depth: usize,
) -> Result<TensorData, String> {
    if depth > MAX_DECOMP_DEPTH {
        return Err("decomposition exceeded max recursion depth".into());
    }
    let last = *x.shape.last().ok_or("LayerNorm requires rank >= 1")?;
    let outer = x.data.len() / last;
    let mut out = vec![0.0; x.data.len()];
    for o in 0..outer {
        let row = &x.data[o * last..(o + 1) * last];
        let mean = row.iter().sum::<f64>() / (last as f64);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (last as f64);
        let inv_std = 1.0 / (var + eps).sqrt();
        for j in 0..last {
            let mut val = (row[j] - mean) * inv_std;
            if let Some(g) = gamma {
                val *= g.data[j];
            }
            if let Some(b) = beta {
                val += b.data[j];
            }
            out[o * last + j] = val;
        }
    }
    TensorData::new(x.shape.clone(), out)
}

/// Decomposed RMSNorm over the last axis: `x / sqrt(mean(x^2) + eps) * weight`.
pub fn rms_norm(x: &TensorData, weight: Option<&TensorData>, eps: f64, depth: usize) -> Result<TensorData, String> {
    if depth > MAX_DECOMP_DEPTH {
        return Err("decomposition exceeded max recursion depth".into());
    }
    let last = *x.shape.last().ok_or("RMSNorm requires rank >= 1")?;
    let outer = x.data.len() / last;
    let mut out = vec![0.0; x.data.len()];
    for o in 0..outer {
        let row = &x.data[o * last..(o + 1) * last];
        let mean_sq = row.iter().map(|&v| v * v).sum::<f64>() / (last as f64);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        for j in 0..last {
            let mut val = row[j] * inv_rms;
            if let Some(w) = weight {
                val *= w.data[j];
            }
            out[o * last + j] = val;
        }
    }
    TensorData::new(x.shape.clone(), out)
}

/// Decomposed Scaled Dot-Product Attention: `softmax((Q K^T) / sqrt(d_k) + mask) V`.
pub fn scaled_dot_product_attention(
    q: &TensorData,
    k: &TensorData,
    v: &TensorData,
    mask: Option<&TensorData>,
    scale: Option<f64>,
    depth: usize,
) -> Result<TensorData, String> {
    if depth > MAX_DECOMP_DEPTH {
        return Err("decomposition exceeded max recursion depth".into());
    }
    let rank = q.shape.len();
    if rank < 2 || k.shape.len() != rank || v.shape.len() != rank {
        return Err(format!(
            "SDPA expects Q, K and V of one rank, at least 2 (… × seq × d); found {:?}, {:?}, {:?}",
            q.shape, k.shape, v.shape
        ));
    }
    if rank > 2 {
        // the leading axes (batch, heads) are a batch of 2D attentions; the mask is the same for each, or one each
        let lead = &q.shape[..rank - 2];
        if &k.shape[..rank - 2] != lead || &v.shape[..rank - 2] != lead {
            return Err(format!(
                "SDPA: the leading axes of Q, K and V differ: {:?}, {:?}, {:?}",
                q.shape, k.shape, v.shape
            ));
        }
        let per_mask = match mask {
            Some(m) if m.shape.len() == rank && &m.shape[..rank - 2] == lead => true,
            Some(m) if m.shape.len() <= 2 => false,
            Some(m) => {
                return Err(format!(
                    "SDPA: a mask of shape {:?} for Q of shape {:?}",
                    m.shape, q.shape
                ));
            }
            None => false,
        };
        let part = |t: &TensorData, b: usize| -> Result<TensorData, String> {
            let (r, c) = (t.shape[rank - 2], t.shape[rank - 1]);
            TensorData::new(vec![r, c], t.data[b * r * c..(b + 1) * r * c].to_vec())
        };
        let mut data = Vec::new();
        let mut last = Vec::new();
        for b in 0..lead.iter().product() {
            let m = match (mask, per_mask) {
                (Some(m), true) => Some(part(m, b)?),
                (Some(m), false) => Some(m.clone()),
                (None, _) => None,
            };
            let out =
                scaled_dot_product_attention(&part(q, b)?, &part(k, b)?, &part(v, b)?, m.as_ref(), scale, depth + 1)?;
            last = out.shape;
            data.extend(out.data);
        }
        let mut shape = lead.to_vec();
        shape.extend(last);
        return TensorData::new(shape, data);
    }
    let (sk, dk) = (k.shape[0], k.shape[1]);
    let mut kt = vec![0.0; sk * dk];
    for i in 0..sk {
        for j in 0..dk {
            kt[j * sk + i] = k.data[i * dk + j];
        }
    }
    let k_t = TensorData::new(vec![dk, sk], kt)?;
    let mut scores = matmul_2d(q, &k_t)?;
    let root = (dk as f64).sqrt();
    for s in &mut scores.data {
        *s = scale.map_or_else(|| *s / root, |f| *s * f);
    }
    if let Some(m) = mask {
        scores = binary_broadcast(&scores, m, |a, b| a + b)?;
    }
    let probs = softmax_last(&scores)?;
    matmul_2d(&probs, v)
}

/// `x Wᵀ + b` over the last axis, with `W` as `torch.nn.Linear` stores it (`[out, in]`).
pub fn linear(x: &TensorData, w: &TensorData, b: Option<&TensorData>) -> Result<TensorData, String> {
    let [out_f, in_f] = w.shape[..] else {
        return Err(format!("a weight of shape {:?}: [out, in] is needed", w.shape));
    };
    let last = *x.shape.last().ok_or("linear on a scalar")?;
    if last != in_f {
        return Err(format!("linear: last axis {last}, the weight expects {in_f}"));
    }
    if let Some(b) = b
        && b.data.len() != out_f
    {
        return Err(format!(
            "linear: a bias of {} elements, the weight gives {out_f}",
            b.data.len()
        ));
    }
    let rows = x.data.len() / in_f;
    let mut data = Vec::with_capacity(rows * out_f);
    for r in 0..rows {
        let xr = &x.data[r * in_f..(r + 1) * in_f];
        for o in 0..out_f {
            let wr = &w.data[o * in_f..(o + 1) * in_f];
            let mut acc: f64 = xr.iter().zip(wr).map(|(a, b)| a * b).sum();
            if let Some(b) = b {
                acc += b.data[o];
            }
            data.push(acc);
        }
    }
    let mut shape = x.shape.clone();
    *shape.last_mut().expect("rank ≥ 1") = out_f;
    TensorData::new(shape, data)
}

/// The weights of a multi-head attention, as `torch.nn.MultiheadAttention` with separate projections.
pub struct MhaWeights<'a> {
    pub wq: &'a TensorData,
    pub wk: &'a TensorData,
    pub wv: &'a TensorData,
    pub wo: &'a TensorData,
    /// All four or none (bias=True / bias=False).
    pub biases: Option<[&'a TensorData; 4]>,
}

/// Recipe `standard_mha` (groovy-math `TtMultiHeadAttention`): `out_proj(SDPA(split(q_proj(x)), split(k_proj(x)),
/// split(v_proj(x)), mask))` on `x` of shape `[B, T, D]`, with `heads` dividing `D`.
pub fn multi_head_attention(
    x: &TensorData,
    w: &MhaWeights<'_>,
    heads: usize,
    mask: Option<&TensorData>,
    depth: usize,
) -> Result<TensorData, String> {
    if depth > MAX_DECOMP_DEPTH {
        return Err("decomposition exceeded max recursion depth".into());
    }
    let [b, t, d] = x.shape[..] else {
        return Err(format!(
            "Multi-Head Attention requires a 3D input tensor [batchSize, seqLen, embedDim]; found {:?}",
            x.shape
        ));
    };
    if heads == 0 || d % heads != 0 {
        return Err(format!("Embedding dimension {d} is not divisible by numHeads {heads}"));
    }
    let dk = d / heads;
    let bias = |i: usize| w.biases.map(|bs| bs[i]);
    let q = linear(x, w.wq, bias(0))?;
    let k = linear(x, w.wk, bias(1))?;
    let v = linear(x, w.wv, bias(2))?;
    // head h of batch n: columns h·dk..(h+1)·dk of the rows of batch n
    let head = |m: &TensorData, n: usize, h: usize| -> Result<TensorData, String> {
        let mut data = Vec::with_capacity(t * dk);
        for i in 0..t {
            let row = (n * t + i) * d + h * dk;
            data.extend_from_slice(&m.data[row..row + dk]);
        }
        TensorData::new(vec![t, dk], data)
    };
    let mut joined = vec![0.0; b * t * d];
    for n in 0..b {
        for h in 0..heads {
            let a = scaled_dot_product_attention(
                &head(&q, n, h)?,
                &head(&k, n, h)?,
                &head(&v, n, h)?,
                mask,
                None,
                depth + 1,
            )?;
            for i in 0..t {
                let row = (n * t + i) * d + h * dk;
                joined[row..row + dk].copy_from_slice(&a.data[i * dk..(i + 1) * dk]);
            }
        }
    }
    linear(&TensorData::new(vec![b, t, d], joined)?, w.wo, bias(3))
}

/// Recipe `sinusoidal` (groovy-math `TtPositionalEncoding`): `x + PE` on `[B, T, D]`, with
/// `PE(t, 2i) = sin(t / s^(2i/D))`, `PE(t, 2i+1) = cos(t / s^(2i/D))`.
pub fn positional_encoding(x: &TensorData, max_timescale: f64) -> Result<TensorData, String> {
    let [_, t, d] = x.shape[..] else {
        return Err(format!("TtPositionalEncoding expects [B, T, D]; found {:?}", x.shape));
    };
    let mut out = x.data.clone();
    for (k, v) in out.iter_mut().enumerate() {
        let (pos, j) = ((k / d) % t, k % d);
        let angle = pos as f64 / max_timescale.powf((j - j % 2) as f64 / d as f64);
        *v += if j % 2 == 0 { angle.sin() } else { angle.cos() };
    }
    TensorData::new(x.shape.clone(), out)
}

/// Recipe `rotate_half` (groovy-math `TtRotaryEmbedding`, Llama layout) on `[B, H, T, d]`:
/// `x cos + rotate_half(x) sin` with `angle(t, i) = t θ^(−2i/d)`, `rotate_half(x) = cat(−x[d/2:], x[:d/2])`.
pub fn rotary_embedding(x: &TensorData, theta: f64) -> Result<TensorData, String> {
    let [_, _, t, d] = x.shape[..] else {
        return Err(format!("TtRotaryEmbedding expects [B, H, T, d]; found {:?}", x.shape));
    };
    if d % 2 != 0 {
        return Err(format!("TtRotaryEmbedding needs an even head dimension; found {d}"));
    }
    let half = d / 2;
    let mut out = vec![0.0; x.data.len()];
    for (row, chunk) in x.data.chunks(d).enumerate() {
        let pos = (row % t) as f64;
        for j in 0..d {
            let angle = pos * theta.powf(-2.0 * (j % half) as f64 / d as f64);
            let rotated = if j < half { -chunk[j + half] } else { chunk[j - half] };
            out[row * d + j] = chunk[j] * angle.cos() + rotated * angle.sin();
        }
    }
    TensorData::new(x.shape.clone(), out)
}
