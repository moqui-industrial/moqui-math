//! Integration and parity tests for `CandleProvider` (`MmsmCandle` and `MmsmCandleTraining`, F2–F6).

use std::path::PathBuf;

use candle_core::DType;
use math_engines::candle_provider::{CandleBackend, CandleProvider};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathProvider, PlanRequest, RunBudget};
use math_ir::MathIr;
use math_lang::translate;
use math_lang::vocab::seed::SeedVocabulary;

fn component_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn compile_math(src: &str, model_id: &str) -> (MathIr, PlanRequest) {
    let root = component_root();
    let vocab = SeedVocabulary::load_from_component_dir(&root).expect("vocab from component root");
    let tr = translate(src, "<candle-test>", &vocab, &Default::default()).expect("translate");
    let ir = MathIr::from_seed_xml(&tr.xml).expect("parse MathIr");
    let plan = PlanRequest {
        model_id: Some(model_id.to_string()),
        defaults: vocab.parameter_defaults(),
        choices: vocab.parameter_choices(),
        ..Default::default()
    };
    (ir, plan)
}

#[test]
fn candle_provider_refuses_unavailable_gpu_without_cpu_fallback() {
    for backend in [
        CandleBackend::Cuda(0),
        CandleBackend::Metal(0),
        CandleBackend::Vulkan(0),
    ] {
        let err = backend.to_device().unwrap_err();
        assert_eq!(err.code, Some("E013"), "{err}");
    }
    let err = CandleProvider::validate_dtype_for_device(DType::F64, CandleBackend::Vulkan(0)).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err}");
}

#[test]
fn candle_scaled_norm_handles_extreme_scales_r1() {
    let src = r#"
definition ExtremeNorm "Scaled 2-norm at 1e+/-200" : DeepLearningModel, Inference
  let I be a set
  let v ∈ ℝ^I
  n ≔ ‖v‖
  a ≔ ‖v‖₁
  b ≔ ‖v‖_∞
model m ≔ ExtremeNorm solved by Candle
"#;
    let (ir, plan) = compile_math(src, "m");
    let provider = CandleProvider::default();
    let mut compiled = provider.compile(&ir, &plan).expect("compile");
    let budget = RunBudget::new(30, 1024 * 1024);

    for scale in [1e200_f64, 1e-200_f64] {
        let mut inputs = Inputs::default();
        inputs
            .sets
            .insert("I".into(), vec!["i1".into(), "i2".into()]);
        inputs
            .tensors
            .insert("v".into(), TensorData::new(vec![2], vec![3.0 * scale, 4.0 * scale]).unwrap());
        let out = compiled.execute(&inputs, &budget).expect("execute");
        assert!((out.tensors["a"].data[0] / scale - 7.0).abs() < 1e-12);
        assert!((out.tensors["b"].data[0] / scale - 4.0).abs() < 1e-12);
        let n = out.tensors["n"].data[0];
        let expected = 5.0 * scale;
        assert!(
            (n - expected).abs() <= expected * 1e-12,
            "scale {scale}: got {n}, expected {expected}"
        );
    }
}

#[test]
fn candle_net_fixture_trains_150_steps_in_50_epochs_f6() {
    let path = component_root().join("test/fixtures/candle/net.math");
    let src = std::fs::read_to_string(&path).expect("read net.math");
    let (ir, plan) = compile_math(&src, "net_candle");

    let provider = CandleProvider::default();
    let mut compiled = provider.compile(&ir, &plan).expect("compile net_candle");
    let budget = RunBudget::new(30, 1024 * 1024);

    // N = 10, B = 3, H = 4, C = 3 => 4 + 4 + 2 = 3 batches/epoch, 50 epochs = 150 steps
    let n_members: Vec<String> = (1..=10).map(|i| format!("n{i}")).collect();
    let mut x_data = Vec::with_capacity(30);
    let mut y_data = Vec::with_capacity(30);
    for i in 0..10 {
        let cls = i % 3;
        x_data.extend_from_slice(&[
            (i as f64 + 1.0) * 0.1,
            ((i * 2) as f64 % 5.0) * 0.2 - 0.3,
            if cls == 0 { 1.0 } else { -0.5 },
        ]);
        for c in 0..3 {
            y_data.push(if c == cls { 1.0 } else { 0.0 });
        }
    }
    let u0_data = vec![0.1; 12];
    let v0_data = vec![-0.1; 12];

    let mut inputs = Inputs::default();
    inputs.sets.insert("N".into(), n_members);
    inputs.sets.insert("B".into(), vec!["b1".into(), "b2".into(), "b3".into()]);
    inputs.sets.insert("H".into(), vec!["h1".into(), "h2".into(), "h3".into(), "h4".into()]);
    inputs.sets.insert("C".into(), vec!["c1".into(), "c2".into(), "c3".into()]);
    inputs.tensors.insert("X".into(), TensorData::new(vec![10, 3], x_data).unwrap());
    inputs.tensors.insert("Y".into(), TensorData::new(vec![10, 3], y_data).unwrap());
    inputs.tensors.insert("U₀".into(), TensorData::new(vec![3, 4], u0_data).unwrap());
    inputs.tensors.insert("V₀".into(), TensorData::new(vec![4, 3], v0_data).unwrap());

    let out = compiled.execute(&inputs, &budget).expect("execute net_candle");
    assert_eq!(out.status.as_deref(), Some("Solved"));
    assert_eq!(out.measures["epochs"], 50.0);
    assert_eq!(out.measures["batches"], 150.0);
    assert_eq!(out.curve.len(), 50);
    assert!(
        out.curve.last().unwrap()[1] < out.curve.first().unwrap()[1],
        "expected loss to decrease: first={} last={}",
        out.curve.first().unwrap()[1],
        out.curve.last().unwrap()[1]
    );
    assert_eq!(out.tensors["U"].shape, vec![3, 4]);
    assert_eq!(out.tensors["u"].shape, vec![4]);
    assert_eq!(out.tensors["V"].shape, vec![4, 3]);
    assert_eq!(out.tensors["v"].shape, vec![3]);
}

#[test]
fn candle_single_sgd_step_matches_independent_oracle_f6() {
    let src = r#"
definition TinyReg "One linear step" : DeepLearningModel, Training
  let N, B be sets
  let X ∈ ℝ^{N×B}, y ∈ ℝ^N
  let w₀ ∈ ℝ^B
  r ≔ X w + b − y
  min_{w ∈ ℝ^B, b ∈ ℝ} mean(r ⊙ r)

model m_sgd ≔ TinyReg solved by CandleTraining over N with EngineOptimizer = Sgd, EngineLearningRate = 0.1, EngineEpochs = 1, EngineBatchSize = 2, EngineShuffle = 0
  starting from w = w₀, b = 0
"#;
    let (ir, plan) = compile_math(src, "m_sgd");
    let provider = CandleProvider::default();
    let mut compiled = provider.compile(&ir, &plan).expect("compile");
    let budget = RunBudget::new(30, 1024 * 1024);

    // X = [[1, 2], [3, -1]], y = [1, 2], w0 = [0.5, -0.5], b0 = 0
    // r0 = 1*0.5 + 2*(-0.5) - 1 = -1.5, r1 = 3*0.5 + (-1)*(-0.5) - 2 = 0.0
    // L = (r0^2 + r1^2) / 2 = 2.25 / 2 = 1.125
    // dL/dr = [r0, r1] = [-1.5, 0.0]
    // dL/dw = X^T r / 2 = [[1,3],[2,-1]] * [-1.5, 0] / 2 = [-0.75, -1.5]
    // dL/db = mean(r) = -0.75
    // w_new = [0.5 - 0.1*(-0.75), -0.5 - 0.1*(-1.5)] = [0.575, -0.35]
    // b_new = 0 - 0.1*(-0.75) = 0.075
    let mut inputs = Inputs::default();
    inputs.sets.insert("N".into(), vec!["n1".into(), "n2".into()]);
    inputs.sets.insert("B".into(), vec!["b1".into(), "b2".into()]);
    inputs.tensors.insert("X".into(), TensorData::new(vec![2, 2], vec![1.0, 2.0, 3.0, -1.0]).unwrap());
    inputs.tensors.insert("y".into(), TensorData::new(vec![2], vec![1.0, 2.0]).unwrap());
    inputs.tensors.insert("w₀".into(), TensorData::new(vec![2], vec![0.5, -0.5]).unwrap());

    let out = compiled.execute(&inputs, &budget).expect("execute");
    let w = &out.tensors["w"].data;
    let b = out.tensors["b"].data[0];
    // dL/dw = [-1.5, -3.0], dL/db = -1.5
    // w_new = [0.65, -0.20], b_new = 0.15
    assert!((w[0] - 0.65).abs() < 1e-12, "w[0]={}", w[0]);
    assert!((w[1] - (-0.20)).abs() < 1e-12, "w[1]={}", w[1]);
    assert!((b - 0.15).abs() < 1e-12, "b={b}");
}

#[test]
fn candle_minimal_causal_decoder_preserves_prefix_logits_f6() {
    let src = r#"
definition TinyDecoder "Minimal causal attention + embedding" : DeepLearningModel, Inference
  let T, V, D be sets
  let idx ∈ ℝ^T
  let E ∈ ℝ^{V×D}, Wq ∈ ℝ^{D×D}, Wk ∈ ℝ^{D×D}, Wv ∈ ℝ^{D×D}, mask ∈ ℝ^{T×T}
  h ≔ E[idx]
  q ≔ h Wq
  k ≔ h Wk
  v ≔ h Wv
  attn ≔ Attention(q; K = k, V = v, mask = mask)
  logits ≔ attn Eᵀ
model m ≔ TinyDecoder solved by Candle
"#;
    let (ir, plan) = compile_math(src, "m");
    let provider = CandleProvider::default();
    let mut compiled = provider.compile(&ir, &plan).expect("compile");
    let budget = RunBudget::new(30, 1024 * 1024);

    let t_set = vec!["t1".into(), "t2".into(), "t3".into()];
    let v_set = vec!["v0".into(), "v1".into(), "v2".into(), "v3".into()];
    let d_set = vec!["d1".into(), "d2".into()];
    let neg_inf = -1e9_f64;
    let mask = TensorData::new(
        vec![3, 3],
        vec![
            0.0, neg_inf, neg_inf,
            0.0, 0.0, neg_inf,
            0.0, 0.0, 0.0,
        ],
    )
    .unwrap();
    let emb = TensorData::new(vec![4, 2], vec![0.1, 0.2, -0.3, 0.4, 0.5, -0.1, 0.2, 0.8]).unwrap();
    let eye2 = TensorData::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();

    let mut run = |tokens: Vec<f64>| {
        let mut inputs = Inputs::default();
        inputs.sets.insert("T".into(), t_set.clone());
        inputs.sets.insert("V".into(), v_set.clone());
        inputs.sets.insert("D".into(), d_set.clone());
        inputs.tensors.insert("idx".into(), TensorData::new(vec![3], tokens).unwrap());
        inputs.tensors.insert("E".into(), emb.clone());
        inputs.tensors.insert("Wq".into(), eye2.clone());
        inputs.tensors.insert("Wk".into(), eye2.clone());
        inputs.tensors.insert("Wv".into(), eye2.clone());
        inputs.tensors.insert("mask".into(), mask.clone());
        compiled.execute(&inputs, &budget).expect("execute")
    };

    // Changing the last token (index 2 vs index 3) must NOT alter logits at positions 0 and 1
    let out_a = run(vec![0.0, 1.0, 2.0]);
    let out_b = run(vec![0.0, 1.0, 3.0]);
    let la = &out_a.tensors["logits"].data;
    let lb = &out_b.tensors["logits"].data;
    for i in 0..8 {
        assert!((la[i] - lb[i]).abs() < 1e-12, "prefix logit {i} changed: {} vs {}", la[i], lb[i]);
    }
    assert!((la[8] - lb[8]).abs() > 1e-4, "last token logit should differ");
}

#[test]
fn f2_coverage_manifest_is_valid_and_complete() {
    let path = component_root().join("docs/provider-coverage.json");
    let raw = std::fs::read_to_string(&path).expect("read provider-coverage.json");
    let val: serde_json::Value = serde_json::from_str(&raw).expect("parse json");
    assert_eq!(
        val["candle_rev"].as_str(),
        Some("f56391a037a48006af968518fca08551cbb7bbe0")
    );
    let entries = val["entries"].as_array().expect("entries array");
    assert!(!entries.is_empty());

    let supported: std::collections::HashSet<&str> =
        math_engines::candle_provider::OPERATIONS.iter().copied().collect();
    let mut json_verified = 0usize;
    for e in entries {
        assert!(e["symbol"].as_str().is_some_and(|s| !s.is_empty()));
        let status = e["status"].as_str().expect("status string");
        if status == "verified_cpu" {
            json_verified += 1;
            let enum_str = e["enum"].as_str().expect("enum string");
            let tts: Vec<&str> = enum_str
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|tok| tok.starts_with("Tt"))
                .collect();
            assert!(!tts.is_empty(), "verified_cpu entry missing Tt enum: {e:?}");
            for tt in tts {
                assert!(
                    supported.contains(tt),
                    "manifest claims verified_cpu for {tt}, which is NOT in CandleProvider::OPERATIONS"
                );
            }
        }
    }

    let md = std::fs::read_to_string(component_root().join("docs/ProviderCoverage.md"))
        .expect("read ProviderCoverage.md");
    let md_verified = md
        .lines()
        .filter(|l| l.starts_with("| `") && l.contains("| `verified_cpu` |"))
        .count();
    assert_eq!(
        json_verified, md_verified,
        "provider-coverage.json ({json_verified}) and ProviderCoverage.md ({md_verified}) disagree"
    );
}

#[test]
fn candle_provider_from_descriptor_handles_cpu_and_refuses_unavailable_gpu_p0_4() {
    let src = r#"
definition TinyId : DeepLearningModel, Inference
  let x ∈ ℝ^{2}
  y ≔ x + x
model m ≔ TinyId solved by Candle
"#;
    let (ir, plan) = compile_math(src, "m");
    let cpu_prov = CandleProvider::from_descriptor("cpu", 0, "float64").expect("cpu descriptor");
    let mut compiled = cpu_prov.compile(&ir, &plan).expect("compile cpu");
    let mut inputs = Inputs::default();
    inputs.tensors.insert("x".into(), TensorData::new(vec![2], vec![1.0, 2.0]).unwrap());
    let out = compiled.execute(&inputs, &RunBudget::new(30, 1024 * 1024)).expect("execute cpu");
    assert_eq!(out.tensors["y"].data, vec![2.0, 4.0]);

    let cuda_prov = CandleProvider::from_descriptor("cuda", 0, "float32").expect("cuda descriptor parse");
    let err = match cuda_prov.compile(&ir, &plan) {
        Ok(_) => panic!("cuda must refuse on CPU-only host without silent fallback"),
        Err(e) => e,
    };
    assert_eq!(err.code, Some("E013"));
}

#[test]
fn candle_norm_distinguishes_l1_l2_linf_p0_6() {
    let src = r#"
definition Norms : DeepLearningModel, Inference
  let x ∈ ℝ^{2}
  n1 ≔ ‖x‖₁
  n2 ≔ ‖x‖₂
  ni ≔ ‖x‖_∞
model m ≔ Norms solved by Candle
"#;
    let (ir, plan) = compile_math(src, "m");
    let mut compiled = CandleProvider::default().compile(&ir, &plan).expect("compile norms");
    let mut inputs = Inputs::default();
    inputs.tensors.insert("x".into(), TensorData::new(vec![2], vec![3.0, 4.0]).unwrap());
    let out = compiled.execute(&inputs, &RunBudget::new(30, 1024 * 1024)).expect("execute norms");
    assert!((out.tensors["n1"].data[0] - 7.0).abs() < 1e-12);
    assert!((out.tensors["n2"].data[0] - 5.0).abs() < 1e-12);
    assert!((out.tensors["ni"].data[0] - 4.0).abs() < 1e-12);
}

#[test]
fn candle_variance_and_boolean_classes_follow_the_declaration() {
    let source = r#"
definition Stats : DeepLearningModel, Inference
  let I, J be sets
  let x ∈ ℝ^{I×J}
  let y ∈ 𝔹^I
  p ≔ var(x; correction = 0)
  s ≔ var(x; dim = 1, correction = 1)
  z ≔ var(x; correction = 4)
  c ≔ cross_entropy(x, y)
model m ≔ Stats solved by Candle
"#;
    let (ir, plan) = compile_math(source, "m");
    let mut compiled = CandleProvider::default().compile(&ir, &plan).unwrap();
    let mut inputs = Inputs::default();
    for axis in ["I", "J"] {
        inputs.sets.insert(axis.into(), vec!["a".into(), "b".into()]);
    }
    inputs.tensors.insert("x".into(), TensorData::new(vec![2, 2], vec![1., 2., 3., 4.]).unwrap());
    for (labels, extra) in [(vec![0., 1.], 0.5), (vec![1., 1.], 0.0)] {
        inputs.tensors.insert("y".into(), TensorData::new(vec![2], labels).unwrap());
        let out = compiled.execute(&inputs, &RunBudget::new(30, 1024 * 1024)).unwrap();
        assert_eq!(out.tensors["p"].data, [1.25]);
        assert_eq!(out.tensors["s"].data, [2., 2.]);
        assert!(out.tensors["z"].data[0].is_nan());
        assert!((out.tensors["c"].data[0] - (-1_f64).exp().ln_1p() - extra).abs() < 1e-12);
    }
}
