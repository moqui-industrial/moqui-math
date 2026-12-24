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
    assert_eq!(got.data.len(), expected.data.len(), "{name}");
    let worst = got
        .data
        .iter()
        .zip(&expected.data)
        .map(|(a, b)| if a == b || (a.is_nan() && b.is_nan()) { 0.0 } else { (a - b).abs() })
        .fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) });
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

/// GPT-2's `gelu_new`: `GELU(x; approximate = 1)` is the tanh approximation, `GELU(x)` the exact one.
#[test]
fn gelu_with_approximate_1_is_the_tanh_approximation() {
    let src = "definition GeluForms \"GELU, exact and tanh\" : DeepLearningModel, Inference

  let x ∈ ℝ^{2×3}

  g ≔ GELU(x)
  t ≔ GELU(x; approximate = 1)

model gelu_forms ≔ GeluForms solved by Direct
";
    let x = TensorData::new(vec![2, 3], vec![-3.0, -1.0, -0.25, 0.5, 1.5, 4.0]).unwrap();
    let out = run(src, vec![("x", x.clone())], &["g", "t"]);
    let c = (2.0 / std::f64::consts::PI).sqrt();
    for (i, v) in x.data.iter().enumerate() {
        let tanh = 0.5 * v * (1.0 + (c * (v + 0.044715 * v.powi(3))).tanh());
        assert!(
            (out["t"].data[i] - tanh).abs() < 1e-12,
            "tanh form at {v}: {}",
            out["t"].data[i]
        );
        assert!(
            (out["g"].data[i] - out["t"].data[i]).abs() > 1e-6 || v.abs() > 3.5,
            "exact form at {v}"
        );
    }
}

/// The head operations of a decoder: `reshape` to the declared shape, `permute` of the axes, a slice of an axis.
#[test]
fn reshape_permute_and_slice_move_elements_as_numpy_does() {
    let src = "definition Heads \"head operations\" : DeepLearningModel, Inference

  let x ∈ ℝ^{2×3×4},  q ∈ ℝ^{2×3×2×2},  z ∈ ℝ^{2×3×4}

  q ≔ reshape(x)
  p ≔ permute(q; axes = (1, 3, 2, 4))
  z ≔ reshape(permute(p; axes = (1, 3, 2, 4)))
  s ≔ x[:, 2:3, 3:4]

model heads ≔ Heads solved by Direct
";
    let x = TensorData::new(vec![2, 3, 4], (0..24).map(f64::from).collect()).unwrap();
    let out = run(src, vec![("x", x.clone())], &["q", "p", "z", "s"]);
    assert_eq!(out["q"].shape, vec![2, 3, 2, 2]);
    assert_eq!(out["q"].data, x.data);
    // p[b, h, t, k] = x[b, t, 2h + k]
    assert_eq!(out["p"].shape, vec![2, 2, 3, 2]);
    let mut expected = Vec::new();
    for b in 0..2 {
        for h in 0..2 {
            for t in 0..3 {
                for k in 0..2 {
                    expected.push(x.data[b * 12 + t * 4 + 2 * h + k]);
                }
            }
        }
    }
    assert_eq!(out["p"].data, expected);
    assert_eq!(
        out["z"].data, x.data,
        "the permutation back and the reshape give x again"
    );
    // rows 2..3, columns 3..4 (1-based, both included)
    assert_eq!(out["s"].shape, vec![2, 2, 2]);
    assert_eq!(out["s"].data, vec![6.0, 7.0, 10.0, 11.0, 18.0, 19.0, 22.0, 23.0]);
}

/// `x (W)ᵀ` with `x` a value is the product `x Wᵀ`, not an application of `x` (Language.md 5).
#[test]
fn a_value_before_parentheses_multiplies_with_the_postfix_on_the_factor() {
    let src = "definition Juxtaposed \"products by juxtaposition\" : DeepLearningModel, Inference

  let x ∈ ℝ^{2×3},  W ∈ ℝ^{4×3}

  p ≔ x (W)ᵀ
  q ≔ x Wᵀ

model juxtaposed ≔ Juxtaposed solved by Direct
";
    let x = TensorData::new(vec![2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.0]).unwrap();
    let w = TensorData::new(vec![4, 3], (0..12).map(f64::from).collect()).unwrap();
    let out = run(src, vec![("x", x), ("W", w)], &["p", "q"]);
    assert_eq!(out["p"].shape, vec![2, 4]);
    assert_eq!(out["p"].data, out["q"].data);
}

const DECODER_OPERATIONS: &str =
    "definition DecoderOperations \"Operations of the decoders\" : DeepLearningModel, Inference

  let B = 2,  T = 6,  D = 16,  H = 2,  d = 8,  F = 24
  let x ∈ ℝ^{B×T×D},  q ∈ ℝ^{B×H×T×d}
  let γ, γ₁, β₁ ∈ ℝ^D,  W₁, W₃ ∈ ℝ^{F×D}

  s₁ ≔ x[:, :, 1:6]
  s₂ ≔ x[:, :, 7:16]
  c ≔ cat(s₂, s₁; dim = 3)
  n ≔ −x
  m ≔ RMSNorm(x; γ, eps = 10⁻⁶)
  m₁ ≔ RMSNorm(x; γ, eps = 0.25)
  l ≔ LN(x; γ₁, β₁, eps = 0.5)
  l₁ ≔ LN(x; γ₁, β₁)
  g ≔ SiLU(x W₁ᵀ) ⊙ (x W₃ᵀ)
  p ≔ x³
  z ≔ softmax(x; dim = 2)
  μ ≔ mean(x; dim = 1, keepdim = 1)
  a ≔ Attention(q; K = q, V = q, scale = 0.3)

model decoder_operations ≔ DecoderOperations solved by Direct
";

/// Each operation against PyTorch, its settings far from their defaults (groovy-math's `decoder_ops`); `W[ids]` runs in
/// LibTorch only (`test/acceptance/MathDecoders.spec.js`).
#[test]
fn the_operations_of_the_decoders_match_pytorch_with_their_declared_settings() {
    let op = |name: &str| npy("decoder_ops", &format!("ops/{name}.npy"));
    let expected = [
        ("s₁", "split_first"),
        ("s₂", "split_second"),
        ("c", "concat_swapped"),
        ("n", "neg"),
        ("m", "rms_norm"),
        ("m₁", "rms_far_eps"),
        ("l", "ln_far_eps"),
        ("g", "swiglu"),
        ("p", "pow3"),
        ("z", "softmax_dim1"),
        ("μ", "mean_dim0"),
        ("a", "sdpa_scale03"),
    ];
    let names: Vec<&str> = expected.iter().map(|(n, _)| *n).chain(["l₁"]).collect();
    let out = run(
        DECODER_OPERATIONS,
        vec![
            ("x", op("x")),
            ("q", op("rope_x")),
            ("γ", op("rms_w")),
            ("γ₁", op("ln_far_w")),
            ("β₁", op("ln_far_b")),
            ("W₁", op("swiglu_w1")),
            ("W₃", op("swiglu_w3")),
        ],
        &names,
    );
    // the goldens are in float32: 1e-5
    for (name, golden) in expected {
        let golden_values = op(golden);
        assert_eq!(out[name].data.len(), golden_values.data.len(), "{golden}");
        let worst = out[name]
            .data
            .iter()
            .zip(&golden_values.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) });
        assert!(worst < 1e-5, "{golden}: largest difference {worst:e}");
    }
    // the setting matters: with the default ε the result is another one
    let far = op("ln_far_eps");
    assert!(out["l₁"].data.iter().zip(&far.data).any(|(a, b)| (a - b).abs() > 1e-2));
}

#[test]
fn a_layer_norm_without_gain_and_bias_refuses_one() {
    let src = |call: &str| {
        format!(
            "definition Norms \"LN\" : DeepLearningModel, Inference\n  let x, γ ∈ ℝ^{{4}}\n  y ≔ {call}\nmodel norms ≔ Norms solved by Direct\n"
        )
    };
    let x = || TensorData::new(vec![4], vec![1.0, 2.0, 3.0, 6.0]).unwrap();
    let plain = run(&src("LN(x; elementwiseAffine = 0)"), vec![("x", x())], &["y"]);
    assert_parity("LN", &plain["y"], &run(&src("LN(x)"), vec![("x", x())], &["y"])["y"]);
    let ir = ir_of(&src("LN(x; γ, elementwiseAffine = 0)"));
    let req = PlanRequest {
        outputs: vec!["y".into()],
        defaults: defaults(),
        ..Default::default()
    };
    let mut given = Inputs::default();
    given.tensors.insert("x".into(), x());
    given.tensors.insert("γ".into(), x());
    let refused = ReferenceProvider
        .compile(&ir, &req)
        .unwrap()
        .execute(&given, &RunBudget::new(60, 1 << 30))
        .unwrap_err();
    assert!(refused.message.contains("with elementwiseAffine = 0"), "{refused}");
}
