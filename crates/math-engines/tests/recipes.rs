//! The recipes MHA, PositionalEncoding and RotaryEmbedding against the groovy-math fixtures (Correzioni D, 1e-6),
//! each from `.math` text run by the reference executor.

mod common;
use common::ir_of;
use math_engines::tensor::{TensorData, read_npy};
use math_engines::{Inputs, MathProvider, PlanRequest, ReferenceProvider, RunBudget};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/fixtures/groovy-math")
}

/// A fixture, after checking its sha256 against the `config.json` of its folder.
fn npy(folder: &str, rel: &str) -> TensorData {
    use sha2::{Digest, Sha256};
    let dir = fixtures().join(folder);
    let bytes = std::fs::read(dir.join(rel)).unwrap_or_else(|e| panic!("{folder}/{rel}: {e}"));
    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let expected = config["checksums"][rel]
        .as_str()
        .unwrap_or_else(|| panic!("{rel} has no checksum"));
    let got: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(got, expected, "checksum of {folder}/{rel}");
    read_npy(&bytes).unwrap()
}

fn defaults() -> HashMap<String, f64> {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    math_lang::vocab::seed::SeedVocabulary::load_from_component_dir(&component)
        .unwrap()
        .parameter_defaults()
}

fn run(src: &str, inputs: Vec<(&str, TensorData)>, outputs: &[&str]) -> HashMap<String, TensorData> {
    let ir = ir_of(src);
    let req = PlanRequest {
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        defaults: defaults(),
        ..Default::default()
    };
    let mut i = Inputs::default();
    for (n, t) in inputs {
        i.tensors.insert(n.to_string(), t);
    }
    ReferenceProvider
        .compile(&ir, &req)
        .unwrap()
        .execute(&i, &RunBudget::new(60, 1 << 30))
        .unwrap()
        .tensors
}

fn assert_parity(name: &str, got: &TensorData, expected: &TensorData) {
    assert_eq!(got.shape, expected.shape, "{name}");
    let worst = got
        .data
        .iter()
        .zip(&expected.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(worst < 1e-6, "{name}: largest difference {worst:e}");
}

const ENCODINGS: &str = "definition Encodings \"Position encodings\" : DeepLearningModel, Inference

  let B = 2,  T = 6,  D = 16,  H = 2,  d = 8
  let x ∈ ℝ^{B×T×D},  q ∈ ℝ^{B×H×T×d}

  p ≔ PE(x)
  p₁₀₀ ≔ PE(x; maxTimescale = 100)
  ρ ≔ RoPE(q)
  ρ₅₀₀ ≔ RoPE(q; ropeTheta = 500)

model encodings ≔ Encodings solved by Direct
";

#[test]
fn positional_encoding_and_rope_match_groovy_math() {
    let out = run(
        ENCODINGS,
        vec![
            ("x", npy("decoder_ops", "ops/x.npy")),
            ("q", npy("decoder_ops", "ops/rope_x.npy")),
        ],
        &["p", "p₁₀₀", "ρ", "ρ₅₀₀"],
    );
    assert_parity("PE", &out["p"], &npy("decoder_ops", "ops/positional_encoding.npy"));
    assert_parity(
        "PE timescale 100",
        &out["p₁₀₀"],
        &npy("decoder_ops", "ops/positional_encoding_ts100.npy"),
    );
    assert_parity("RoPE", &out["ρ"], &npy("decoder_ops", "ops/rope.npy"));
    assert_parity("RoPE θ 500", &out["ρ₅₀₀"], &npy("decoder_ops", "ops/rope_theta500.npy"));
}

const BLOCK: &str = "definition PreLnBlock \"Pre-LN transformer block\" : DeepLearningModel, Inference

  let B = 2,  T = 8,  D = 64,  F = 256,  H = 4
  let x ∈ ℝ^{B×T×D},  W_q, W_k, W_v, W_o ∈ ℝ^{D×D},  W₁ ∈ ℝ^{F×D},  W₂ ∈ ℝ^{D×F},
      b_q, b_k, b_v, b_o, b₂, γ₁, β₁, γ₂, β₂ ∈ ℝ^D,  b₁ ∈ ℝ^F

  a ≔ MHA(LN(x; γ₁, β₁); W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o, heads = H)
  r ≔ x + a
  y ≔ r + GELU(LN(r; γ₂, β₂) W₁ᵀ + b₁) W₂ᵀ + b₂

model block ≔ PreLnBlock solved by Direct
";

#[test]
fn multi_head_attention_in_the_pre_ln_block_matches_the_float64_golden() {
    let w = |f: &str| npy("transformer_block", &format!("{f}.npy"));
    let out = run(
        BLOCK,
        vec![
            ("x", w("input")),
            ("γ₁", w("ln1_w")),
            ("β₁", w("ln1_b")),
            ("W_q", w("q_w")),
            ("b_q", w("q_b")),
            ("W_k", w("k_w")),
            ("b_k", w("k_b")),
            ("W_v", w("v_w")),
            ("b_v", w("v_b")),
            ("W_o", w("out_w")),
            ("b_o", w("out_b")),
            ("γ₂", w("ln2_w")),
            ("β₂", w("ln2_b")),
            ("W₁", w("ffn1_w")),
            ("b₁", w("ffn1_b")),
            ("W₂", w("ffn2_w")),
            ("b₂", w("ffn2_b")),
        ],
        &["y"],
    );
    assert_parity(
        "Pre-LN block (MHA)",
        &out["y"],
        &npy("decoder_ops", "dtype/golden_f64.npy"),
    );
}
