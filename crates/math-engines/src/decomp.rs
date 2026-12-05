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
pub fn rms_norm(
    x: &TensorData,
    weight: Option<&TensorData>,
    eps: f64,
    depth: usize,
) -> Result<TensorData, String> {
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
    depth: usize,
) -> Result<TensorData, String> {
    if depth > MAX_DECOMP_DEPTH {
        return Err("decomposition exceeded max recursion depth".into());
    }
    if q.shape.len() != 2 || k.shape.len() != 2 || v.shape.len() != 2 {
        return Err("SDPA expects 2D (seq x d) tensors".into());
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
    let scale = (dk as f64).sqrt();
    for s in &mut scores.data {
        *s /= scale;
    }
    if let Some(m) = mask {
        scores = binary_broadcast(&scores, m, |a, b| a + b)?;
    }
    let probs = softmax_last(&scores)?;
    matmul_2d(&probs, v)
}
