//! Executable coverage, reference parity, PyTorch training parity, and F0/F2/F3/F5/F6 tests for `CandleProvider`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use candle_core::DType;
use math_engines::candle_provider::{CandleBackend, CandleProvider, HOST_STEPS, HostSteps, OPERATIONS};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathProvider, PlanRequest, ReferenceProvider, RunBudget};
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

fn vocab() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&component_root()).expect("vocab from component root")
}

fn compile_math(src: &str, model_id: Option<&str>) -> (MathIr, PlanRequest) {
    let v = vocab();
    let tr = translate(src, "<candle-test>", &v, &Default::default())
        .unwrap_or_else(|ds| panic!("{}", ds.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
    let ir = MathIr::from_seed_xml(&tr.xml).expect("parse MathIr");
    let plan = PlanRequest {
        model_id: model_id.map(str::to_string),
        defaults: v.parameter_defaults(),
        choices: v.parameter_choices(),
        ..Default::default()
    };
    (ir, plan)
}

fn values(shape: &[usize], seed: usize, positive: bool) -> TensorData {
    let n: usize = shape.iter().product();
    let data = (0..n)
        .map(|k| {
            let v = (((k * 37 + seed * 11) % 17) as f64 - 8.0) / 4.0 + seed as f64 * 0.01;
            if positive { v.abs() + 0.5 } else { v }
        })
        .collect();
    TensorData::new(shape.to_vec(), data).unwrap()
}

fn make_inputs(given: Vec<(&str, TensorData)>) -> Inputs {
    let mut i = Inputs::default();
    for (n, t) in given {
        i.tensors.insert(n.to_string(), t);
    }
    i
}

fn largest_difference(got: &TensorData, expected: &TensorData) -> f64 {
    assert_eq!(got.shape, expected.shape, "shape mismatch: {:?} vs {:?}", got.shape, expected.shape);
    assert_eq!(got.data.len(), expected.data.len());
    got.data
        .iter()
        .zip(&expected.data)
        .map(|(a, b)| {
            if a == b || (a.is_nan() && b.is_nan()) {
                0.0
            } else if !a.is_finite() || !b.is_finite() {
                f64::INFINITY
            } else {
                (a - b).abs()
            }
        })
        .fold(0.0, f64::max)
}

fn run_parity(src: &str, given: &Inputs, tol: f64) -> BTreeSet<String> {
    let (ir, plan) = compile_math(src, None);
    let budget = RunBudget::new(60, 1 << 28);
    let expected: BTreeMap<String, TensorData> = ReferenceProvider
        .compile(&ir, &plan)
        .and_then(|mut p| p.execute(given, &budget))
        .unwrap_or_else(|e| panic!("ReferenceProvider failed: {}", e.message))
        .tensors
        .into_iter()
        .collect();
    let got: BTreeMap<String, TensorData> = CandleProvider::default()
        .compile(&ir, &plan)
        .and_then(|mut p| p.execute(given, &budget))
        .unwrap_or_else(|e| panic!("CandleProvider failed: {}", e.message))
        .tensors
        .into_iter()
        .collect();
    assert_eq!(got.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>(), "output symbol keys");
    for (name, exp_t) in &expected {
        let diff = largest_difference(&got[name], exp_t);
        assert!(diff <= tol, "{name}: max diff {diff:e} > {tol:e}\ngot={:?}\nexp={:?}", got[name], exp_t);
    }
    ir.entities["moqui.math.Transformation"]
        .values()
        .filter_map(|a| a.get("transformationTypeEnumId").cloned())
        .collect()
}

fn extract_dispatcher_ops() -> BTreeSet<String> {
    let src = std::fs::read_to_string(component_root().join("crates/math-engines/src/candle_provider.rs"))
        .expect("read candle_provider.rs");
    let body = src
        .split("fn transformation(&mut self, id: &str)")
        .nth(1)
        .expect("fn transformation in candle_provider.rs");
    let match_body = body
        .split("let result = match ty.as_str() {")
        .nth(1)
        .expect("match ty.as_str() in transformation");
    let mut out = BTreeSet::new();
    for line in match_body.lines() {
        let trimmed = line.trim();
        // Match arm headers containing "Tt..."
        if (trimmed.starts_with("\"Tt") || trimmed.starts_with("| \"Tt"))
            && (trimmed.contains("=>") || !trimmed.contains('('))
        {
            for piece in trimmed.split('"').skip(1).step_by(2) {
                if piece.starts_with("Tt") {
                    out.insert(piece.to_string());
                }
            }
        }
    }
    out
}

fn validate_coverage_manifest(
    json_raw: &str,
    md_raw: &str,
    executed_ops: &BTreeSet<String>,
) -> Result<usize, String> {
    let val: serde_json::Value = serde_json::from_str(json_raw).map_err(|e| e.to_string())?;
    if val["candle_rev"].as_str() != Some("07871cb2bf99bc6d5dc79c8dfc10708e378de479") {
        return Err("wrong candle_rev".into());
    }
    let entries = val["entries"].as_array().ok_or("missing entries array")?;
    if entries.is_empty() {
        return Err("empty entries".into());
    }
    let declared: BTreeSet<String> = OPERATIONS.iter().map(|s| s.to_string()).collect();
    let dispatched = extract_dispatcher_ops();
    if declared != dispatched {
        return Err(format!("OPERATIONS != dispatcher match arms: only_declared={:?}, only_dispatched={:?}",
            declared.difference(&dispatched).collect::<Vec<_>>(),
            dispatched.difference(&declared).collect::<Vec<_>>()));
    }

    let mut json_verified = 0usize;
    for e in entries {
        let sym = e["symbol"].as_str().ok_or("missing symbol")?;
        if sym.is_empty() {
            return Err("empty symbol".into());
        }
        let status = e["status"].as_str().ok_or("missing status")?;
        let test_fn = e["test"].as_str().ok_or("missing test field")?;
        let ir_sup = e["ir_support"].as_str().ok_or("missing ir_support")?;
        let enum_str = e["enum"].as_str().ok_or("missing enum")?;
        if status == "verified_cpu" {
            json_verified += 1;
            if test_fn.is_empty() || test_fn == "none" {
                return Err(format!("verified_cpu entry {sym} has no test reference"));
            }
            if ir_sup == "runtime_marshalling" || ir_sup == "runtime_autograd" {
                continue;
            }
            let tts: Vec<&str> = enum_str
                .split('+')
                .filter(|tok| tok.starts_with("Tt"))
                .collect();
            if tts.is_empty() {
                return Err(format!("verified_cpu entry {sym} has no Tt enum: {enum_str}"));
            }
            for tt in tts {
                if !declared.contains(tt) {
                    return Err(format!("manifest claims verified_cpu for {tt} ({sym}), not in OPERATIONS"));
                }
                if !dispatched.contains(tt) {
                    return Err(format!("manifest claims verified_cpu for {tt} ({sym}), not in dispatcher"));
                }
                if !executed_ops.contains(tt) {
                    return Err(format!("manifest claims verified_cpu for {tt} ({sym}), not executed in tests"));
                }
            }
        } else if status != "blocked_no_dsl_op" && status != "excluded_inference_only" {
            return Err(format!("unexpected status {status} on {sym}"));
        }
    }

    let md_verified = md_raw
        .lines()
        .filter(|l| l.starts_with("| `") && l.contains("| `verified_cpu` |"))
        .count();
    if json_verified != md_verified {
        return Err(format!(
            "provider-coverage.json ({json_verified}) and ProviderCoverage.md ({md_verified}) disagree"
        ));
    }
    Ok(json_verified)
}

#[test]
fn candle_executes_every_declared_operation_against_oracle() {
    let declared: BTreeSet<String> = OPERATIONS.iter().map(|s| s.to_string()).collect();
    let dispatched = extract_dispatcher_ops();
    assert_eq!(declared, dispatched, "OPERATIONS and dispatcher arms must match 1-to-1");

    let mut executed = BTreeSet::new();
    math_engines::candle_host::start_recording();

    // 1. Core tensor, arithmetic, elementwise, norm, identity, upper triang, function call
    let tensor_ops = r#"
definition TensorOps : DeepLearningModel, Inference
  let A, B, R ∈ ℝ^{2×3}, u, v ∈ ℝ^{3}, M ∈ ℝ^{3×3}, W ∈ ℝ^{3×4}, c ∈ ℝ^{4}
  f(x) ≔ x + 1
  s1 ≔ A + B
  s2 ≔ A − B
  s3 ≔ A ⊙ B
  s4 ≔ A / B
  s5 ≔ −A
  s6 ≔ A³
  s7 ≔ B^{A}
  s8 ≔ √B
  s9 ≔ exp(A)
  s10 ≔ log(B)
  s11 ≔ cos(A)
  s12 ≔ sin(A)
  s13 ≔ tanh(A)
  s14 ≔ |A|
  s15 ≔ ReLU(A)
  s16 ≔ GELU(A)
  s17 ≔ GELU(A; approximate = 1)
  s18 ≔ SiLU(A)
  s19 ≔ σ(A)
  s20 ≔ softmax(A)
  s21 ≔ A W
  s22 ≔ Aᵀ
  s23 ≔ u ⊗ v
  s24 ≔ A W + c
  s25 ≔ ‖M‖_F
  s26 ≔ triu(M)
  s27 ≔ M⁰
  s28 ≔ LN(A)
  s29 ≔ RMSNorm(A)
  s30 ≔ erf(A)
  s31 ≔ ceil(R)
  s32 ≔ floor(R)
  s33 ≔ round(R)
  s34 ≔ sign(R)
  s35 ≔ reciprocal(B)
  s36 ≔ clamp(A; lower = −1, upper = 0.5)
  s37 ≔ ELU(A; alpha = 0.7)
  s38 ≔ LeakyReLU(A; slope = 0.2)
  s39 ≔ maximum(A, u)
  s40 ≔ minimum(A, R)
  s41 ≔ (u, 2, u)
  s42 ≔ f(A)
model m ≔ TensorOps solved by Direct
"#;
    executed.extend(run_parity(
        tensor_ops,
        &make_inputs(vec![
            ("A", values(&[2, 3], 1, false)),
            ("B", values(&[2, 3], 2, true)),
            ("R", values(&[2, 3], 3, false)),
            ("u", values(&[3], 4, false)),
            ("v", values(&[3], 5, false)),
            ("M", values(&[3, 3], 6, false)),
            ("W", values(&[3, 4], 7, false)),
            ("c", values(&[4], 8, false)),
        ]),
        1e-10,
    ));

    // 2. Comparisons, where, reductions, sorting, log_softmax
    let bool_and_red_ops = r#"
definition BoolRedOps : DeepLearningModel, Inference
  let A, R ∈ ℝ^{2×3}, u ∈ ℝ^{3}, T ∈ ℝ^{2×3×4}
  b1 ≔ A > R
  b2 ≔ A ≥ u
  b3 ≔ A < 0
  b4 ≔ A ≤ R
  b5 ≔ R = 1
  b6 ≔ R ≠ 1
  b7 ≔ where(A > R, A, R)
  r1 ≔ sum(A; dim = 2)
  r2 ≔ mean(T; dim = 1, keepdim = 1)
  r3 ≔ var(T; dim = −1)
  r4 ≔ var(A; correction = 0)
  r5 ≔ max(T; dim = 2)
  r6 ≔ max(A, 2)
  r7 ≔ min(A; dim = 1)
  r8 ≔ argmax(T; dim = 3)
  r9 ≔ argmin(A)
  r10 ≔ cumsum(T; dim = 2)
  r11 ≔ sort(A; descending = 1)
  r12 ≔ sort(T; dim = 1)
  r13 ≔ log_softmax(T)
model m ≔ BoolRedOps solved by Direct
"#;
    executed.extend(run_parity(
        bool_and_red_ops,
        &make_inputs(vec![
            ("A", values(&[2, 3], 9, false)),
            ("R", values(&[2, 3], 10, false)),
            ("u", values(&[3], 11, false)),
            ("T", values(&[2, 3, 4], 12, false)),
        ]),
        1e-10,
    ));

    // 3. Indexed ops, SDPA, MHA, PE, RoPE, reshape, permute, split
    let indexed_and_heads = r#"
definition IndexedAndHeads : DeepLearningModel, Inference
  let I, J be sets
  let a ∈ ℝ^{I×J}, u, v ∈ ℝ^J
  let Q, K, V ∈ ℝ^{4×2}
  let x ∈ ℝ^{2×3×8}, M ∈ ℝ^{3×3}, q, k ∈ ℝ^{2×3×2×2}, z ∈ ℝ^{2×3×4}
  let Xm ∈ ℝ^{2×3×4}, W_q, W_k, W_v, W_o ∈ ℝ^{4×4}, b_q, b_k, b_v, b_o ∈ ℝ^4
  d ≔ Σ_{j∈J} u_j v_j
  e1 ≔ u_{second}
  e2 ≔ u[2]
  att1 ≔ Attention(Q; K, V)
  att2 ≔ Attention(Q; K, V, scale = 0.3)
  pe ≔ PE(Xm)
  mha ≔ MHA(Xm; W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o, heads = 2)
  q ≔ reshape(x[:, :, 1:4])
  k ≔ reshape(x[:, :, 5:8])
  ah ≔ Attention(RoPE(permute(q; axes = (1, 3, 2, 4))); K = RoPE(permute(k; axes = (1, 3, 2, 4))), V = permute(k; axes = (1, 3, 2, 4)), mask = M)
  z ≔ reshape(permute(ah; axes = (1, 3, 2, 4)))
model m ≔ IndexedAndHeads solved by Direct
  where I = {p, q}, J = {first, second, third}
"#;
    executed.extend(run_parity(
        indexed_and_heads,
        &make_inputs(vec![
            ("a", values(&[2, 3], 13, false)),
            ("u", values(&[3], 14, false)),
            ("v", values(&[3], 15, false)),
            ("Q", values(&[4, 2], 16, false)),
            ("K", values(&[4, 2], 17, false)),
            ("V", values(&[4, 2], 18, false)),
            ("x", values(&[2, 3, 8], 19, false)),
            ("M", TensorData::new(vec![3, 3], vec![0.0, -1e9, -1e9, 0.0, 0.0, -1e9, 0.0, 0.0, 0.0]).unwrap()),
            ("Xm", values(&[2, 3, 4], 20, false)),
            ("W_q", values(&[4, 4], 21, false)),
            ("W_k", values(&[4, 4], 22, false)),
            ("W_v", values(&[4, 4], 23, false)),
            ("W_o", values(&[4, 4], 24, false)),
            ("b_q", values(&[4], 25, false)),
            ("b_k", values(&[4], 26, false)),
            ("b_v", values(&[4], 27, false)),
            ("b_o", values(&[4], 28, false)),
        ]),
        1e-9,
    ));

    // 4. Shape & 1-based indexing ops
    let shape_and_index_ops = r#"
definition ShapeIndexOps : DeepLearningModel, Inference
  let A ∈ ℝ^{2×3}, B ∈ ℝ^{1×3}, T ∈ ℝ^{2×3×4}, v ∈ ℝ^4
  let S, G, H ∈ ℝ^{2×2}, J ∈ ℝ^{1×3}, p ∈ ℝ^3, q ∈ ℝ^1
  s1 ≔ cat(A, B)
  s2 ≔ cat(T, T; dim = −1)
  s3 ≔ squeeze(B)
  s4 ≔ squeeze(B; dim = 1)
  s5 ≔ unsqueeze(T; dim = 4)
  s6 ≔ expand(B; shape = (2, 2, −1))
  s7 ≔ repeat(A; repeats = (2, 1, 3))
  s8 ≔ flip(T; dims = (1, 3))
  s9 ≔ pad(T; pad = (1, 2, 0, 1), value = 0.5)
  s10 ≔ pad(A; pad = (−1, 1))
  s11 ≔ replication_pad(v; pad = (3, 1))
  g1 ≔ gather(A; dim = 2, index = G)
  i1 ≔ index_select(A; dim = 2, index = p)
  sc1 ≔ scatter(A; dim = 2, index = H, src = S)
  sc2 ≔ scatter(A; dim = 2, index = H, value = 9)
  sc3 ≔ scatter_add(A; dim = 2, index = G, src = S)
  ia1 ≔ index_add(A; dim = 1, index = q, src = J)
model m ≔ ShapeIndexOps solved by Direct
"#;
    executed.extend(run_parity(
        shape_and_index_ops,
        &make_inputs(vec![
            ("A", values(&[2, 3], 29, false)),
            ("B", values(&[1, 3], 30, false)),
            ("T", values(&[2, 3, 4], 31, false)),
            ("v", values(&[4], 32, false)),
            ("S", values(&[2, 2], 33, false)),
            ("G", TensorData::new(vec![2, 2], vec![1.0, 3.0, 2.0, 1.0]).unwrap()),
            // Distinct columns per row so scatter order is deterministic
            ("H", TensorData::new(vec![2, 2], vec![1.0, 3.0, 3.0, 2.0]).unwrap()),
            ("J", values(&[1, 3], 34, false)),
            ("p", TensorData::new(vec![3], vec![3.0, 1.0, 2.0]).unwrap()),
            ("q", TensorData::new(vec![1], vec![2.0]).unwrap()),
        ]),
        1e-10,
    ));

    // 5. Vision, pooling, normalization, upsample
    let vision_and_norm_ops = r#"
definition VisionNormOps : DeepLearningModel, Inference
  let x ∈ ℝ^{1×2×5×5}, W ∈ ℝ^{3×2×3×3}, b ∈ ℝ^3, v ∈ ℝ^{2×7}, K ∈ ℝ^{4×1×3}
  let xb ∈ ℝ^{2×3×4}, γ, β, μ, ν ∈ ℝ^3, q ∈ ℝ^{1×4×2×4}, δ, ε ∈ ℝ^4
  let I ∈ ℝ^{1×2×3×4}, l ∈ ℝ^{1×1×4}
  y1 ≔ conv2d(x; W, b, stride = 2, padding = 1)
  y2 ≔ conv1d(v; weight = K, padding = 2, dilation = 2, groups = 2)
  m1 ≔ max_pool2d(x; kernel_size = 2, stride = 2)
  m2 ≔ max_pool2d(x; kernel_size = 3, stride = 2, padding = 1)
  a1 ≔ avg_pool2d(x; kernel_size = (3, 2), stride = 1, padding = (1, 0))
  a2 ≔ avg_pool2d(x; kernel_size = 3, stride = 2, padding = 1, count_include_pad = 0)
  a3 ≔ avg_pool2d(x; kernel_size = 2, divisor_override = 3)
  bn1 ≔ BatchNorm(xb; γ, β)
  bn2 ≔ batch_norm(xb; γ, β, mean = μ, var = ν)
  gn1 ≔ GroupNorm(q; weight = δ, bias = ε, groups = 2)
  u1 ≔ interpolate(I; scale_factor = 2)
  u2 ≔ interpolate(I; size = (5, 6), mode = "bilinear")
  u3 ≔ interpolate(I; size = (4, 7), mode = "bilinear", align_corners = 1)
  u4 ≔ interpolate(l; size = 8)
model m ≔ VisionNormOps solved by Direct
"#;
    executed.extend(run_parity(
        vision_and_norm_ops,
        &make_inputs(vec![
            ("x", values(&[1, 2, 5, 5], 35, false)),
            ("W", values(&[3, 2, 3, 3], 36, false)),
            ("b", values(&[3], 37, false)),
            ("v", values(&[2, 7], 38, false)),
            ("K", values(&[4, 1, 3], 39, false)),
            ("xb", values(&[2, 3, 4], 40, false)),
            ("γ", values(&[3], 41, true)),
            ("β", values(&[3], 42, false)),
            ("μ", values(&[3], 43, false)),
            ("ν", values(&[3], 44, true)),
            ("q", values(&[1, 4, 2, 4], 45, false)),
            ("δ", values(&[4], 46, true)),
            ("ε", values(&[4], 47, false)),
            ("I", values(&[1, 2, 3, 4], 48, false)),
            ("l", values(&[1, 1, 4], 49, false)),
        ]),
        1e-9,
    ));

    // 6. Loss ops + Dropout (inference)
    let loss_ops = r#"
definition LossOps : DeepLearningModel, Inference
  let a, b ∈ ℝ^{3×2}, z ∈ ℝ^{4×3}, q ∈ ℝ^{4×3}, k ∈ ℝ^4, w ∈ ℝ^3
  let T ∈ ℝ^{2×3×2}, m ∈ ℝ^{2×2}, s ∈ ℝ
  l1 ≔ mse_loss(a, b)
  l2 ≔ mse_loss(a, b; reduction = "none")
  l3 ≔ l1_loss(a, b)
  l4 ≔ l1_loss(a, b; reduction = "sum")
  l5 ≔ bce_with_logits(a, b)
  l6 ≔ bce_with_logits(a, b; reduction = "none")
  l7 ≔ cross_entropy(z, k)
  l8 ≔ cross_entropy(z, k; weights = w, label_smoothing = 0.3)
  l9 ≔ cross_entropy(z, k; weights = w, label_smoothing = 0.3, reduction = "none")
  c1 ≔ cross_entropy(z, q)
  c2 ≔ cross_entropy(z, q; weights = w, label_smoothing = 0.3)
  c3 ≔ cross_entropy(z, q; weights = w, reduction = "sum")
  c4 ≔ cross_entropy(T, m; weights = w)
  c5 ≔ cross_entropy(T, m; reduction = "none")
  c6 ≔ cross_entropy(w, s)
  d ≔ Dropout(a; p = 0.5)
model m ≔ LossOps solved by Direct
"#;
    executed.extend(run_parity(
        loss_ops,
        &make_inputs(vec![
            ("a", values(&[3, 2], 50, false)),
            ("b", values(&[3, 2], 51, true)),
            ("z", values(&[4, 3], 52, false)),
            ("q", TensorData::new(vec![4, 3], vec![0.7, 0.2, 0.1, 0.1, 0.8, 0.1, 0.2, 0.3, 0.5, 0.0, 1.0, 0.0]).unwrap()),
            ("k", TensorData::new(vec![4], vec![1.0, 3.0, 2.0, 1.0]).unwrap()),
            ("w", TensorData::new(vec![3], vec![1.5, 0.5, 2.0]).unwrap()),
            ("T", values(&[2, 3, 2], 53, false)),
            ("m", TensorData::new(vec![2, 2], vec![1.0, 3.0, 2.0, 2.0]).unwrap()),
            ("s", TensorData::new(vec![], vec![2.0]).unwrap()),
        ]),
        1e-10,
    ));

    // 7. Beyond ReferenceProvider: TtEmbedding, TtMatrixLowerTriang, TtMinimize, TtMaximize
    let emb_and_tril = r#"
definition EmbTril : DeepLearningModel, Inference
  let E ∈ ℝ^{4×2}, idx ∈ ℝ^3, M ∈ ℝ^{3×3}
  h ≔ E[idx]
  lo ≔ tril(M)
model m ≔ EmbTril solved by Candle
"#;
    let (ir_et, plan_et) = compile_math(emb_and_tril, Some("m"));
    let mut comp_et = CandleProvider::default().compile(&ir_et, &plan_et).unwrap();
    let out_et = comp_et
        .execute(
            &make_inputs(vec![
                ("E", TensorData::new(vec![4, 2], vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0]).unwrap()),
                ("idx", TensorData::new(vec![3], vec![3.0, 0.0, 2.0]).unwrap()),
                ("M", TensorData::new(vec![3, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).unwrap()),
            ]),
            &RunBudget::new(30, 1 << 24),
        )
        .unwrap();
    assert_eq!(out_et.tensors["h"].data, vec![40.0, 41.0, 10.0, 11.0, 30.0, 31.0]);
    assert_eq!(out_et.tensors["lo"].data, vec![1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 7.0, 8.0, 9.0]);
    executed.extend(
        ir_et.entities["moqui.math.Transformation"]
            .values()
            .filter_map(|a| a.get("transformationTypeEnumId").cloned()),
    );
    // Out-of-range embedding token ID -> E019
    let err_emb = comp_et
        .execute(
            &make_inputs(vec![
                ("E", TensorData::new(vec![4, 2], vec![0.0; 8]).unwrap()),
                ("idx", TensorData::new(vec![3], vec![0.0, 4.0, 1.0]).unwrap()),
                ("M", TensorData::new(vec![3, 3], vec![0.0; 9]).unwrap()),
            ]),
            &RunBudget::new(30, 1 << 24),
        )
        .unwrap_err();
    assert_eq!(err_emb.code, Some("E019"));

    // 8. What LibTorch runs and Candle has no kernel for: from Candle operations, or a host step (candle_host.rs)
    let parity_ops = r#"
definition ParityOps : DeepLearningModel, Inference
  let A, B, R, S, P ∈ ℝ^{2×3}, I, J ∈ ℤ^{2×3}
  p1 ≔ tan(S)
  p2 ≔ sinh(A)
  p3 ≔ cosh(A)
  p4 ≔ asin(S)
  p5 ≔ acos(S)
  p6 ≔ atan(A)
  p7 ≔ asinh(A)
  p8 ≔ acosh(P)
  p9 ≔ atanh(S)
  p10 ≔ expm1(S)
  p11 ≔ log1p(B)
  p12 ≔ log2(B)
  p13 ≔ log10(B)
  p14 ≔ rsqrt(B)
  p15 ≔ trunc(R)
  p16 ≔ hardtanh(A; lower = −1, upper = 0.5)
  p17 ≔ atan2(A, R)
  p18 ≔ fmod(A, B)
  p19 ≔ remainder(A, B)
  p20 ≔ (A > 0) ∧ (R > 0)
  p21 ≔ (A > 0) ∨ (R > 0)
  p22 ≔ xor(A > 0, R > 0)
  p23 ≔ ¬(A > 0)
  p24 ≔ 𝟙(A > 0)
  p25 ≔ isnan(A)
  p26 ≔ isinf(A)
  p27 ≔ bitwise_and(I, J)
  p28 ≔ bitwise_or(I, J)
  p29 ≔ bitwise_xor(I, J)
  p30 ≔ bitwise_not(I)
  p31 ≔ prod(A)
  p32 ≔ prod(A; dim = 2)
  p33 ≔ prod(A; dim = 1, keepdim = 1)
  p34 ≔ any(A > 1)
  p35 ≔ any(A > 1; dim = 2)
  p36 ≔ topk(R; k = 2)
  p37 ≔ topk(R; k = 2, largest = 0, dim = 1)
  p38 ≔ nonzero(I)
  p39 ≔ bitwise_and(A > 0, R > 0)
  p40 ≔ bitwise_not(A > 0)
model m ≔ ParityOps solved by Direct
"#;
    let ints = |v: &[f64]| TensorData::new(vec![2, 3], v.to_vec()).unwrap();
    executed.extend(run_parity(
        parity_ops,
        &make_inputs(vec![
            ("A", values(&[2, 3], 1, false)),
            ("B", values(&[2, 3], 2, true)),
            // a tie (2.5 twice) and values of both signs, for trunc, the order of topk and the sign of fmod
            ("R", ints(&[2.5, -1.75, 2.5, -0.5, 3.25, -3.75])),
            ("S", ints(&[-0.9, -0.4, 0.0, 0.3, 0.6, 0.85])),
            ("P", ints(&[1.5, 2.0, 3.5, 1.1, 7.0, 10.0])),
            ("I", ints(&[0.0, 5.0, -3.0, 12.0, 0.0, 7.0])),
            ("J", ints(&[1.0, 3.0, 6.0, -4.0, 9.0, 7.0])),
        ]),
        1e-12,
    ));

    // 9. Elements moved, written or added at positions: a map of copies on the host, one index_select on the device
    let moved_ops = r#"
definition MovedOps : DeepLearningModel, Inference
  let A ∈ ℝ^{2×3}, M ∈ ℝ^{3×4}, S ∈ ℝ^{2×2}, C, T ∈ ℝ^{3×2}, d ∈ ℝ^{2}, e ∈ ℝ^{3}, v ∈ ℤ^{2}, I ∈ ℤ^{2×2}, r ∈ ℤ^{2}, q ∈ ℤ^{2}
  q1 ≔ reflection_pad(A; pad = (2, 1))
  q2 ≔ circular_pad(A; pad = (1, 3, 1, 0))
  q3 ≔ index_fill(A; dim = 2, index = v, value = −7)
  q4 ≔ index_copy(M; dim = 2, index = v, src = C)
  q5 ≔ index_put(A; indices = (r, q), values = d, accumulate = 0)
  q6 ≔ index_put(A; indices = (r, q), values = d, accumulate = 1)
  q7 ≔ scatter_reduce(A; dim = 2, index = I, src = S, reduce = "sum", include_self = 1)
  q8 ≔ scatter_reduce(A; dim = 2, index = I, src = S, reduce = "mean", include_self = 0)
  q9 ≔ scatter_reduce(A; dim = 2, index = I, src = S, reduce = "amax", include_self = 1)
  q10 ≔ scatter_reduce(A; dim = 2, index = I, src = S, reduce = "amin", include_self = 0)
  q11 ≔ scatter_reduce(A; dim = 2, index = I, src = S, reduce = "prod", include_self = 1)
  q12 ≔ select_scatter(M; src = e, dim = 2, index = 3)
  q13 ≔ slice_scatter(M; src = T, dim = 2, start = 1, end = 4, step = 2)
  q14 ≔ diagonal_scatter(M; src = e, offset = 1)
  q15 ≔ diag(M)
  q16 ≔ band_{−1,1}(M)
  q17 ≔ M[1:2, 2:4]
model m ≔ MovedOps solved by Direct
"#;
    executed.extend(run_parity(
        moved_ops,
        &make_inputs(vec![
            ("A", values(&[2, 3], 3, false)),
            ("M", values(&[3, 4], 4, false)),
            ("S", TensorData::new(vec![2, 2], vec![9.5, -4.0, 0.25, 6.0]).unwrap()),
            ("C", values(&[3, 2], 5, false)),
            ("T", values(&[3, 2], 6, false)),
            ("d", TensorData::new(vec![2], vec![11.0, -12.5]).unwrap()),
            ("e", TensorData::new(vec![3], vec![1.5, 2.5, 3.5]).unwrap()),
            // positions 1-based; a position given twice (2 in a row of I, and the pair (1, 2) of r, q twice)
            ("v", TensorData::new(vec![2], vec![3.0, 1.0]).unwrap()),
            ("I", TensorData::new(vec![2, 2], vec![2.0, 2.0, 3.0, 1.0]).unwrap()),
            ("r", TensorData::new(vec![2], vec![1.0, 1.0]).unwrap()),
            ("q", TensorData::new(vec![2], vec![2.0, 2.0]).unwrap()),
        ]),
        1e-12,
    ));

    // 10. Windows Candle has no kernel for: a table of copies, multiplied, averaged or its largest picked
    let window_ops = r#"
definition WindowOps : DeepLearningModel, Inference
  let X ∈ ℝ^{2×3×5}, V ∈ ℝ^{1×2×3×4×4}, W₁ ∈ ℝ^{4×1×2×2×3}, b ∈ ℝ^{4}, Y ∈ ℝ^{1×2×5×6}, G ∈ ℝ^{1×2×3×2}, U ∈ ℝ^{1×8×8}
  let W₂ ∈ ℝ^{5×3}, J ∈ ℤ^{2×3}, w ∈ ℝ^{2×3}, P ∈ ℝ^{4×3}, Q ∈ ℝ^{2×3}, N ∈ ℝ^{2×3×4}, γ, β ∈ ℝ^{3}
  r1 ≔ conv3d(V; W₁, b, stride = (1, 2, 1), padding = 1, groups = 2)
  r2 ≔ max_pool1d(X; kernel_size = 3, stride = 2, padding = 1, ceil_mode = 1)
  r3 ≔ max_pool3d(V; kernel_size = 2, dilation = (1, 2, 1))
  r4 ≔ avg_pool1d(X; kernel_size = 2, padding = 1, count_include_pad = 0)
  r5 ≔ avg_pool3d(V; kernel_size = (2, 3, 2), stride = 1, padding = 1, divisor_override = 5)
  r6 ≔ adaptive_avg_pool1d(X; output_size = 3)
  r7 ≔ adaptive_avg_pool2d(Y; output_size = (3, 4))
  r8 ≔ adaptive_avg_pool3d(V; output_size = 2)
  r9 ≔ adaptive_max_pool1d(X; output_size = 2)
  r10 ≔ adaptive_max_pool2d(Y; output_size = (2, 4))
  r11 ≔ adaptive_max_pool3d(V; output_size = (1, 2, 3))
  r12 ≔ unfold(Y; kernel_size = (2, 3), padding = 1, stride = 2)
  r13 ≔ fold(U; output_size = (4, 5), kernel_size = 2, stride = (2, 1))
  r14 ≔ grid_sample(Y; grid = G, mode = "bilinear", padding_mode = "border", align_corners = 1)
  r15 ≔ grid_sample(Y; grid = G, mode = "nearest", padding_mode = "zeros")
  r16 ≔ embedding_bag(J; W₂, mode = "mean")
  r17 ≔ embedding_bag(J; W₂, mode = "max")
  r18 ≔ embedding_bag(J; W₂, mode = "sum", per_sample_weights = w)
  r19 ≔ cdist(P, Q; p = 2)
  r20 ≔ cdist(P, Q; p = 1)
  r21 ≔ pdist(P; p = 3)
  r22 ≔ pdist(P; p = 0)
  r23 ≔ InstanceNorm(N; γ, β, eps = 0.001)
  r24 ≔ InstanceNorm(N)
model m ≔ WindowOps solved by Direct
"#;
    executed.extend(run_parity(
        window_ops,
        &make_inputs(vec![
            ("X", values(&[2, 3, 5], 8, false)),
            ("V", values(&[1, 2, 3, 4, 4], 9, false)),
            ("W₁", values(&[4, 1, 2, 2, 3], 10, false)),
            ("b", values(&[4], 11, false)),
            ("Y", values(&[1, 2, 5, 6], 12, false)),
            ("G", TensorData::new(vec![1, 2, 3, 2], vec![-1.0, -1.0, 0.3, -0.2, 1.2, 0.7, -0.6, 0.9, 0.0, 0.0, 0.95, -1.4]).unwrap()),
            ("U", values(&[1, 8, 8], 13, false)),
            ("W₂", values(&[5, 3], 14, false)),
            // ids from 0, as the rows of W[ids]; a row twice in a bag
            ("J", TensorData::new(vec![2, 3], vec![4.0, 0.0, 4.0, 1.0, 2.0, 3.0]).unwrap()),
            ("w", values(&[2, 3], 15, false)),
            // a pair of equal rows (rows 1 and 3 of P), a distance 0
            ("P", TensorData::new(vec![4, 3], vec![1.0, -2.0, 0.5, 3.0, 0.25, -1.0, 1.0, -2.0, 0.5, -0.75, 2.0, 4.0]).unwrap()),
            ("Q", values(&[2, 3], 16, false)),
            ("N", values(&[2, 3, 4], 17, false)),
            ("γ", values(&[3], 18, true)),
            ("β", values(&[3], 19, false)),
        ]),
        1e-12,
    ));

    // 11. Functions Candle has and the language had no operator for (Language.md 8.4): activations, reductions,
    // shapes, classes and losses
    let named_ops = r#"
definition NamedOps : DeepLearningModel, Inference
  let X ∈ ℝ^{2×3×4}, a, w ∈ ℝ^{3}, M ∈ ℝ^{2×6}, Z ∈ ℝ^{4×3}, y ∈ ℤ^{4}, P, Q, B ∈ ℝ^{2×3}, t ∈ ℝ^{9}, k ∈ 𝔹^{4}, c ∈ ℝ
  s1 ≔ selu(X)
  s2 ≔ mish(t)
  s3 ≔ hard_sigmoid(t)
  s4 ≔ prelu(X; weight = a)
  s5 ≔ PReLU(t; weight = c)
  s6 ≔ swiglu(M)
  s7 ≔ logsumexp(X)
  s8 ≔ logsumexp(X; dim = 2, keepdim = 1)
  s9 ≔ logsumexp(t; dim = 1)
  s10 ≔ argsort(Z; dim = 1)
  s11 ≔ argsort(Z; descending = 1)
  s12 ≔ stack(P, Q, B; dim = 2)
  s13 ≔ stack(P, Q; dim = −1)
  s14 ≔ roll(X; shifts = (1, −2), dims = (2, 3))
  s15 ≔ roll(X; shifts = 5)
  s16 ≔ one_hot(y; classes = 3)
  s17 ≔ one_hot(k; classes = 2)
  s18 ≔ nll_loss(log_softmax(Z; dim = 2), y; weights = w)
  s19 ≔ nll_loss(Z, y; reduction = "sum")
  s20 ≔ huber_loss(P, Q; delta = 0.5)
  s21 ≔ huber_loss(P, Q; reduction = "none")
  s22 ≔ selu(t)
  s23 ≔ windows(X; length = 2, step = 1, dim = 3)
  s24 ≔ windows(t; length = 4, step = 2)
  s25 ≔ windows(X; length = 3, step = 2, dim = 2)
model m ≔ NamedOps solved by Direct
"#;
    executed.extend(run_parity(
        named_ops,
        &make_inputs(vec![
            ("X", values(&[2, 3, 4], 20, false)),
            ("a", values(&[3], 21, false)),
            ("w", values(&[3], 22, true)),
            ("M", values(&[2, 6], 23, false)),
            // equal values in a lane: their order is kept
            ("Z", TensorData::new(vec![4, 3], vec![0.5, -1.0, 0.5, 2.0, 2.0, -3.0, 0.0, 1.5, -0.25, -2.0, -2.0, -2.0]).unwrap()),
            ("y", TensorData::new(vec![4], vec![1.0, 3.0, 2.0, 3.0]).unwrap()),
            ("P", values(&[2, 3], 24, false)),
            ("Q", values(&[2, 3], 25, false)),
            ("B", values(&[2, 3], 26, false)),
            // the corners of hard_sigmoid, far values where eˣ leaves the numbers, and 0
            ("t", TensorData::new(vec![9], vec![-800.0, -50.0, -3.0, -0.5, 0.0, 0.75, 3.0, 50.0, 800.0]).unwrap()),
            ("k", TensorData::new(vec![4], vec![0.0, 1.0, 1.0, 0.0]).unwrap()),
            ("c", TensorData::new(vec![], vec![0.25]).unwrap()),
        ]),
        1e-12,
    ));

    // 12. Arrays of known numbers, grids, element types and random draws (Language.md 8.4): the draws of Candle are
    // those of the reference executor, from the same seed and stream
    let arrays = r#"
definition Arrays : DeepLearningModel, Inference
  let x ∈ ℝ^{3}, y ∈ ℝ^{2}, z ∈ ℝ^{4}, c ∈ ℝ, v ∈ ℝ^{8}, u ∈ ℝ^{6}, m ∈ ℝ^{3}, s ∈ ℝ^{3}
  a1 ≔ zeros(2, 3)
  a2 ≔ ones(4)
  a3 ≔ full(c; shape = (2, 2))
  a4 ≔ full(2c + 1; shape = (3))
  a5 ≔ arange(0, 1; step = 0.1)
  a6 ≔ arange(5, −2; step = −1.5)
  a7 ≔ arange(3, 6)
  g1 g2 ≔ meshgrid(x, y)
  h1 h2 h3 ≔ meshgrid(x, y, z; indexing = "xy")
  k1 k2 k3 ≔ meshgrid(x, y, z)
  d1 ≔ to_dtype(v; dtype = "F32")
  d2 ≔ to_dtype(v; dtype = "F16")
  d3 ≔ to_dtype(v; dtype = "BF16")
  d4 ≔ to_dtype(u; dtype = "I64")
  d5 ≔ to_dtype(u; dtype = "I32")
  d6 ≔ to_dtype(u; dtype = "U32")
  d7 ≔ to_dtype(u; dtype = "U8")
  d8 ≔ to_dtype(v; dtype = "F64")
  r1 ≔ random(11; distribution = normal(0, 1), shape = (2, 3))
  r2 ≔ random(11; distribution = uniform(0, 1), shape = 5, stream = 1)
  r3 ≔ random(12; distribution = normal(m, s))
  r4 ≔ random(13; distribution = uniform_integer(1, 6), shape = 7)
  r5 ≔ random(14; distribution = exponential(2), shape = 4)
model m ≔ Arrays solved by Direct
"#;
    executed.extend(run_parity(
        arrays,
        &make_inputs(vec![
            ("x", values(&[3], 30, false)),
            ("y", values(&[2], 31, false)),
            ("z", values(&[4], 32, false)),
            ("c", TensorData::new(vec![], vec![-0.75]).unwrap()),
            // ties to even, overflow of F16, below its smallest number, and ordinary values
            ("v", TensorData::new(vec![8], vec![1.0 / 3.0, 65519.0, 65520.0, 1e-8, -2.7, 300.5, 1.00390625, 1.01171875]).unwrap()),
            ("u", TensorData::new(vec![6], vec![0.0, 2.7, 255.9, 7.5, 100.0, 0.25]).unwrap()),
            ("m", TensorData::new(vec![3], vec![-1.0, 0.0, 10.0]).unwrap()),
            ("s", TensorData::new(vec![3], vec![0.5, 1.0, 2.0]).unwrap()),
        ]),
        1e-12,
    ));

    // the derivative through the parameter of a draw: min over μ of Σ (μ + zᵢ − 3)², whose minimum is 3 − mean(z)
    let drawn = r#"
definition Drawn : DeepLearningModel, Training
  min_{μ ∈ ℝ} sum((random(7; distribution = normal(μ, 1), shape = 4) − 3)²)
model m_drawn ≔ Drawn solved by CandleTraining with EngineOptimizer = Sgd, EngineLearningRate = 0.05, EngineEpochs = 200
"#;
    let z = math_engines::probability::random_draws("DkNormal", &[(vec![], vec![0.0]), (vec![], vec![1.0])], &[4], 7.0, 0.0).unwrap().values;
    let best = 3.0 - z.iter().sum::<f64>() / 4.0;
    let (ir_d, plan_d) = compile_math(drawn, Some("m_drawn"));
    let out_d = CandleProvider::default()
        .compile(&ir_d, &plan_d)
        .unwrap()
        .execute(&Inputs::default(), &RunBudget::new(30, 1 << 24))
        .unwrap();
    assert!((out_d.tensors["μ"].data[0] - best).abs() < 1e-6, "μ={} ≠ {best}", out_d.tensors["μ"].data[0]);

    // 13. Transposed convolutions (Language.md 8.4): Candle's own functions where they fit, the table elsewhere (2-D
    // groups, a stride for each axis, 3-D)
    let transposed = r#"
definition Transposed : DeepLearningModel, Inference
  let x ∈ ℝ^{2×4×5}, W ∈ ℝ^{4×3×3}, b ∈ ℝ^{3}, H ∈ ℝ^{4×2×2}, q ∈ ℝ^{2×4×3×3}, K ∈ ℝ^{4×2×2×3}, G ∈ ℝ^{4×1×2×2}, r ∈ ℝ^{2×3×3×2}, L ∈ ℝ^{2×2×2×2×2}, c ∈ ℝ^{2}
  t1 ≔ conv_transpose1d(x; weight = W, bias = b, stride = 2, padding = 1, output_padding = 1)
  t2 ≔ conv_transpose1d(x; weight = W, dilation = 2)
  t3 ≔ conv_transpose1d(x; weight = H, groups = 2, stride = 3)
  t4 ≔ conv_transpose2d(q; weight = K, stride = 2, padding = 1)
  t5 ≔ conv_transpose2d(q; weight = K, stride = (2, 1), output_padding = (1, 0))
  t6 ≔ conv_transpose2d(q; weight = G, groups = 4)
  t7 ≔ conv_transpose3d(r; weight = L, bias = c, stride = (1, 2, 1), dilation = (1, 1, 2))
  t8 ≔ conv_transpose1d(x[1, :, :]; weight = W)
model m ≔ Transposed solved by Direct
"#;
    executed.extend(run_parity(
        transposed,
        &make_inputs(vec![
            ("x", values(&[2, 4, 5], 40, false)),
            ("W", values(&[4, 3, 3], 41, false)),
            ("b", values(&[3], 42, false)),
            ("H", values(&[4, 2, 2], 43, false)),
            ("q", values(&[2, 4, 3, 3], 44, false)),
            ("K", values(&[4, 2, 2, 3], 45, false)),
            ("G", values(&[4, 1, 2, 2], 46, false)),
            ("r", values(&[2, 3, 3, 2], 47, false)),
            ("L", values(&[2, 2, 2, 2, 2], 48, false)),
            ("c", values(&[2], 49, false)),
        ]),
        1e-12,
    ));

    // the derivative through the kernel of a transposed convolution, on the table: the kernel W that gives the output
    // of a known kernel V is V
    let fitted = r#"
definition Fitted : DeepLearningModel, Training
  let V ∈ ℝ^{1×1×2}
  x ≔ unsqueeze(arange(1, 4); dim = 1)
  v ≔ arange(2, −2; step = −3)
  V ≔ unsqueeze(unsqueeze(v; dim = 1); dim = 1)
  min_{W ∈ ℝ^{1×1×2}} sum((conv_transpose1d(x; weight = W, stride = 2) − conv_transpose1d(x; weight = V, stride = 2))²)
model m_fit ≔ Fitted solved by CandleTraining with EngineOptimizer = Sgd, EngineLearningRate = 0.02, EngineEpochs = 400
"#;
    let (ir_f, plan_f) = compile_math(fitted, Some("m_fit"));
    let out_f = CandleProvider::default()
        .compile(&ir_f, &plan_f)
        .unwrap()
        .execute(&Inputs::default(), &RunBudget::new(30, 1 << 24))
        .unwrap();
    let w = &out_f.tensors["W"].data;
    assert!((w[0] - 2.0).abs() < 1e-9 && (w[1] + 1.0).abs() < 1e-9, "W={w:?}");

    // 14. Recurrent layers through Candle's own LSTM and GRU, and the Gumbel softmax with the draws of the reference
    // executor (Language.md 8.4)
    let recurrent = r#"
definition Recurrent : DeepLearningModel, Inference
  let x ∈ ℝ^{4×3}, z ∈ ℝ^{2×4×3}, W ∈ ℝ^{8×3}, U ∈ ℝ^{8×2}, b ∈ ℝ^{8}, b_U ∈ ℝ^{8}, h₀ ∈ ℝ^{2}, c₀ ∈ ℝ^{2}, s ∈ ℝ^{2×2}
  let V ∈ ℝ^{6×3}, R ∈ ℝ^{6×2}, a ∈ ℝ^{6}, a_U ∈ ℝ^{6}, l ∈ ℝ^{2×5}
  y1 ≔ lstm(x; W, U, b, b_U)
  y2 ≔ lstm(x; W, U, b, b_U, h₀, c₀, output = "cell")
  y3 ≔ lstm(z; W, U, hidden = s, cell = s)
  y4 ≔ lstm(z; W, U, b, h₀)
  y5 ≔ gru(x; weight = V, recurrent = R, bias = a, recurrent_bias = a_U)
  y6 ≔ gru(z; weight = V, recurrent = R, recurrent_bias = a_U, hidden = s)
  y7 ≔ gru(x; weight = V, recurrent = R, hidden = h₀)
  g1 ≔ gumbel_softmax(l; seed = 5)
  g2 ≔ gumbel_softmax(l; seed = 5, stream = 1, temperature = 0.3, hard = 1)
  g3 ≔ gumbel_softmax(l; seed = 5, stream = 2, dim = 1, temperature = 2)
model m ≔ Recurrent solved by Direct
"#;
    executed.extend(run_parity(
        recurrent,
        &make_inputs(vec![
            ("x", values(&[4, 3], 50, false)),
            ("z", values(&[2, 4, 3], 51, false)),
            ("W", values(&[8, 3], 52, false)),
            ("U", values(&[8, 2], 53, false)),
            ("b", values(&[8], 54, false)),
            ("b_U", values(&[8], 55, false)),
            ("h₀", values(&[2], 56, false)),
            ("c₀", values(&[2], 57, false)),
            ("s", values(&[2, 2], 58, false)),
            ("V", values(&[6, 3], 59, false)),
            ("R", values(&[6, 2], 60, false)),
            ("a", values(&[6], 61, false)),
            ("a_U", values(&[6], 62, false)),
            ("l", values(&[2, 5], 63, false)),
        ]),
        1e-12,
    ));

    // the derivative through Candle's LSTM: the bias b that gives the states of a known bias is found again
    let learned = r#"
definition Learned : DeepLearningModel, Training
  let x ∈ ℝ^{3×2}, W ∈ ℝ^{4×2}, U ∈ ℝ^{4×1}, B ∈ ℝ^{4}
  min_{b ∈ ℝ^{4}} sum((lstm(x; W, U, b) − lstm(x; W, U, bias = B))²) + 0.01 sum((b − B)²)
model m_learned ≔ Learned solved by CandleTraining with EngineOptimizer = Adam, EngineLearningRate = 0.05, EngineEpochs = 3000
"#;
    let (ir_l, plan_l) = compile_math(learned, Some("m_learned"));
    let target = [0.3, -0.2, 0.1, 0.4];
    let out_l = CandleProvider::default()
        .compile(&ir_l, &plan_l)
        .unwrap()
        .execute(
            &make_inputs(vec![
                ("x", TensorData::new(vec![3, 2], vec![1.0, -1.0, 0.5, 2.0, -0.3, 0.8]).unwrap()),
                ("W", TensorData::new(vec![4, 2], vec![0.1, 0.2, 0.3, -0.1, 0.5, 0.4, -0.2, 0.3]).unwrap()),
                ("U", TensorData::new(vec![4, 1], vec![0.6, -0.4, 0.2, 0.1]).unwrap()),
                ("B", TensorData::new(vec![4], target.to_vec()).unwrap()),
            ]),
            &RunBudget::new(60, 1 << 24),
        )
        .unwrap();
    let b = &out_l.tensors["b"].data;
    math_engines::compare::assert_within(b, &target, 1e-6, "b");

    // the derivative through the Gumbel softmax: the θ whose softmax(θ + g) is q, with the draws g of seed 3
    let tilted = r#"
definition Tilted : DeepLearningModel, Training
  let q ∈ ℝ^{3}
  min_{θ ∈ ℝ^{3}} sum((gumbel_softmax(θ; seed = 3) − q)²) + 0.001 sum(θ)²
model m_tilted ≔ Tilted solved by CandleTraining with EngineOptimizer = Adam, EngineLearningRate = 0.05, EngineEpochs = 3000
"#;
    let q = [0.2, 0.5, 0.3];
    let (ir_t, plan_t) = compile_math(tilted, Some("m_tilted"));
    let out_t = CandleProvider::default()
        .compile(&ir_t, &plan_t)
        .unwrap()
        .execute(&make_inputs(vec![("q", TensorData::new(vec![3], q.to_vec()).unwrap())]), &RunBudget::new(60, 1 << 24))
        .unwrap();
    let e = math_engines::probability::random_draws("DkExponential", &[(vec![], vec![1.0])], &[3], 3.0, 0.0).unwrap().values;
    let theta = &out_t.tensors["θ"].data;
    let shifted: Vec<f64> = theta.iter().zip(&e).map(|(t, e)| t - e.ln()).collect();
    let total: f64 = shifted.iter().map(|v| v.exp()).sum();
    let p: Vec<f64> = shifted.iter().map(|v| v.exp() / total).collect();
    math_engines::compare::assert_within(&p, &q, 1e-6, "softmax(θ + g)");

    // 15. The gated delta rule (Language.md 8.4): Candle's operations in F64 against the reference executor, its fused
    // kernel in an F32 run without derivative, and the derivative through the operations in a training
    let delta = r#"
definition Delta : DeepLearningModel, Inference
  let q ∈ ℝ^{4×2×4}, k ∈ ℝ^{4×2×4}, v ∈ ℝ^{4×4×4}, b ∈ ℝ^{4×4}, a ∈ ℝ^{4×4}, d ∈ ℝ^{4}, A ∈ ℝ^{4}, z ∈ ℝ^{4×4×4}, w ∈ ℝ^{4}, S ∈ ℝ^{4×4×4}
  o1 ≔ gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w)
  o2 ≔ gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w, state = S, scale = 0.3, eps = 0.0001, gate_activation = "sigmoid")
  s1 ≔ gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w, state = S, output = "state")
model m ≔ Delta solved by Direct
"#;
    let decay_rate = TensorData::new(vec![4], vec![-0.5, -1.0, -0.2, -2.0]).unwrap();
    let delta_inputs = make_inputs(vec![
        ("q", values(&[4, 2, 4], 70, false)),
        ("k", values(&[4, 2, 4], 71, false)),
        ("v", values(&[4, 4, 4], 72, false)),
        ("b", values(&[4, 4], 73, false)),
        ("a", values(&[4, 4], 74, false)),
        ("d", values(&[4], 75, false)),
        ("A", decay_rate),
        ("z", values(&[4, 4, 4], 76, false)),
        ("w", values(&[4], 77, false)),
        ("S", values(&[4, 4, 4], 78, false)),
    ]);
    executed.extend(run_parity(delta, &delta_inputs, 1e-12));
    let (ir_g, plan_g) = compile_math(delta, None);
    let budget = RunBudget::new(60, 1 << 28);
    let reference = ReferenceProvider.compile(&ir_g, &plan_g).unwrap().execute(&delta_inputs, &budget).unwrap();
    let fused = CandleProvider::with_backend(CandleBackend::Cpu, Some(DType::F32))
        .compile(&ir_g, &plan_g)
        .unwrap()
        .execute(&delta_inputs, &budget)
        .unwrap();
    assert!(
        fused.messages.iter().any(|m| m.starts_with("fused kernels:") && m.contains("candle_nn::gated_delta_net")),
        "the F32 run used the fused kernel: {:?}",
        fused.messages
    );
    for name in ["o1", "o2", "s1"] {
        let diff = largest_difference(&fused.tensors[name], &reference.tensors[name]);
        assert!(diff <= 2e-5, "{name} fused in F32: max diff {diff:e}");
    }

    // the derivative through the operations of the rule: the norm weight that gives known outputs, which are linear in it
    let fitted_rule = r#"
definition FittedRule : DeepLearningModel, Training
  let q ∈ ℝ^{4×2×4}, k ∈ ℝ^{4×2×4}, v ∈ ℝ^{4×4×4}, b ∈ ℝ^{4×4}, a ∈ ℝ^{4×4}, d ∈ ℝ^{4}, A ∈ ℝ^{4}, z ∈ ℝ^{4×4×4}, W ∈ ℝ^{4}
  min_{w ∈ ℝ^{4}} sum((gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w) − gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = W))²)
model m_rule ≔ FittedRule solved by CandleTraining with EngineOptimizer = Adam, EngineLearningRate = 0.05, EngineEpochs = 2000
"#;
    let target = [0.7, -1.1, 0.4, 1.5];
    let mut rule_inputs = delta_inputs.clone();
    rule_inputs.tensors.remove("S");
    rule_inputs.tensors.remove("w");
    rule_inputs.tensors.insert("W".into(), TensorData::new(vec![4], target.to_vec()).unwrap());
    let (ir_r, plan_r) = compile_math(fitted_rule, Some("m_rule"));
    let out_r = CandleProvider::default().compile(&ir_r, &plan_r).unwrap().execute(&rule_inputs, &RunBudget::new(60, 1 << 24)).unwrap();
    let got = &out_r.tensors["w"].data;
    math_engines::compare::assert_within(got, &target, 1e-6, "w");

    // 16. The compositions the fork runs as one fused kernel (Language.md 8.4, Fused kernels): in an F32 run without
    // derivative Candle names each in the messages and stays within the rounding of 32 bits of the reference; in F64
    // and in a training they run as written; a shape the kernel does not take runs as written too
    let fusable = r#"
definition Fusable : DeepLearningModel, Inference
  let g ∈ ℝ^{3×5}, u ∈ ℝ^{3×5}, x ∈ ℝ^{4×6}, X ∈ ℝ^{3×4×5}, G ∈ ℝ^{3×4×5}, Q ∈ ℝ^{2×5×4}, K ∈ ℝ^{2×6×4}, V ∈ ℝ^{2×6×4}, q ∈ ℝ^{5×4}
  let z ∈ ℝ^{2×4×3}, γ ∈ ℝ^4, β ∈ ℝ^4
  y1 ≔ SiLU(g) ⊙ u
  h ≔ SiLU(g)
  y2 ≔ u ⊙ h
  t1 ≔ softmax(topk(x; k = 3))
  m1 ≔ mean(X ⊙ sigmoid(G); dim = 2)
  a1 ≔ Attention(Q; K, V)
  a2 ≔ Attention(q; K = q, V = q, scale = 0.3)
  t2 ≔ softmax(topk(x; k = 3, largest = 0))
  m2 ≔ mean(X ⊙ sigmoid(G); dim = 3)
  n1 ≔ GroupNorm(z; γ, β, groups = 2)
model m_fusable ≔ Fusable solved by Direct
"#;
    let fusable_inputs = make_inputs(vec![
        ("g", values(&[3, 5], 80, false)),
        ("u", values(&[3, 5], 81, false)),
        ("x", values(&[4, 6], 82, false)),
        ("X", values(&[3, 4, 5], 83, false)),
        ("G", values(&[3, 4, 5], 84, false)),
        ("Q", values(&[2, 5, 4], 85, false)),
        ("K", values(&[2, 6, 4], 86, false)),
        ("V", values(&[2, 6, 4], 87, false)),
        ("q", values(&[5, 4], 88, false)),
        ("z", values(&[2, 4, 3], 89, false)),
        ("γ", values(&[4], 90, false)),
        ("β", values(&[4], 91, false)),
    ]);
    executed.extend(run_parity(fusable, &fusable_inputs, 1e-12));
    let (ir_f, plan_f) = compile_math(fusable, None);
    let reference = ReferenceProvider.compile(&ir_f, &plan_f).unwrap().execute(&fusable_inputs, &budget).unwrap();
    let wide = CandleProvider::default().compile(&ir_f, &plan_f).unwrap().execute(&fusable_inputs, &budget).unwrap();
    assert!(!wide.messages.iter().any(|m| m.starts_with("fused kernels:")), "no fused kernel in F64: {:?}", wide.messages);
    let narrow = CandleProvider::with_backend(CandleBackend::Cpu, Some(DType::F32))
        .compile(&ir_f, &plan_f)
        .unwrap()
        .execute(&fusable_inputs, &budget)
        .unwrap();
    let used = narrow.messages.iter().find(|m| m.starts_with("fused kernels:")).cloned().unwrap_or_default();
    for kernel in ["silu_mul", "topk_softmax", "hc_mix", "flash_attn"] {
        assert!(used.contains(kernel), "{kernel} fused in F32: {used}");
    }
    assert_eq!(used.matches("silu_mul").count(), 2, "both products of a SiLU: {used}");
    assert_eq!(used.matches("topk_softmax").count(), 1, "the smallest are not the kernel's: {used}");
    assert_eq!(used.matches("hc_mix").count(), 1, "a mean along another axis is not the kernel's: {used}");
    assert_eq!(used.matches("flash_attn").count(), 2, "both attentions: {used}");
    // the fused group norm is CUDA's: on the CPU it gives None and the formula runs
    assert!(!used.contains("group_norm") || cfg!(feature = "candle-cuda"), "group_norm on the CPU: {used}");
    for name in ["y1", "y2", "t1", "m1", "a1", "a2", "t2", "m2", "n1"] {
        let diff = largest_difference(&narrow.tensors[name], &reference.tensors[name]);
        assert!(diff <= 2e-6, "{name} in F32: max diff {diff:e}");
    }

    // Minimize and Maximize execution
    let min_max = r#"
definition MinQuad : DeepLearningModel, Training
  min_{w ∈ ℝ} (w − 2)²
definition MaxQuad : DeepLearningModel, Training
  max_{w ∈ ℝ} −(w − 3)²
model m_min ≔ MinQuad solved by CandleTraining with EngineOptimizer = Sgd, EngineLearningRate = 0.2, EngineEpochs = 15
model m_max ≔ MaxQuad solved by CandleTraining with EngineOptimizer = Sgd, EngineLearningRate = 0.2, EngineEpochs = 15
"#;
    for (mid, target_w) in [("m_min", 2.0_f64), ("m_max", 3.0_f64)] {
        let (ir_mm, plan_mm) = compile_math(min_max, Some(mid));
        let out_mm = CandleProvider::default()
            .compile(&ir_mm, &plan_mm)
            .unwrap()
            .execute(&Inputs::default(), &RunBudget::new(30, 1 << 24))
            .unwrap();
        assert!((out_mm.tensors["w"].data[0] - target_w).abs() < 5e-3, "{mid}: w={}", out_mm.tensors["w"].data[0]);
        executed.extend(
            ir_mm.entities["moqui.math.Transformation"]
                .values()
                .filter_map(|a| a.get("transformationTypeEnumId").cloned()),
        );
    }

    // changes of coordinates (Language.md 8.3, D9): the map is its matrix, the homogeneous form checked on the host;
    // the oracle is the acceptance example, worked by hand
    let frames = r#"
definition FrameOps : LinearAlgebra
  let a, b be coordinate systems in ℝ³
  let c, d be coordinate systems in ℝ²
  let H = [0 -1 0 10; 1 0 0 20; 0 0 1 30; 0 0 0 1]
  let R = [0 -1; 1 0]
  let p ∈ ℝ^3, u ∈ ℝ^2
  T_{a→b} ≔ H
  T_{c→d} ≔ R
  q ≔ T_{a→b}(p)
  w ≔ T⃗_{a→b}(p)
  z ≔ T_{c→d}(u)
model m_frames ≔ FrameOps
"#;
    let (ir_fr, plan_fr) = compile_math(frames, Some("m_frames"));
    let mut frame_inputs = Inputs::default();
    frame_inputs.tensors.insert("p".into(), TensorData::new(vec![3], vec![1., 0., 0.]).unwrap());
    frame_inputs.tensors.insert("u".into(), TensorData::new(vec![2], vec![1., 0.]).unwrap());
    let out_fr = CandleProvider::default()
        .compile(&ir_fr, &plan_fr)
        .unwrap()
        .execute(&frame_inputs, &RunBudget::new(30, 1 << 24))
        .unwrap();
    for (name, want) in [("q", vec![10., 21., 30.]), ("w", vec![0., 1., 0.]), ("z", vec![0., 1.])] {
        let got = &out_fr.tensors[name].data;
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-12) && got.len() == want.len(), "{name}: {got:?}");
    }
    executed.extend(
        ir_fr.entities["moqui.math.Transformation"]
            .values()
            .filter_map(|a| a.get("transformationTypeEnumId").cloned()),
    );

    // the boolean semiring (Language.md 8.19): edges 1 → 2, 2 → 3 on {1, 2, 3}
    let relations = r#"definition RelOps : LinearAlgebra
  let V = {1, 2, 3}
  let R ∈ 𝔹^{V×V}
  D ≔ R²
  P ≔ R⁺
  Q ≔ R*

model m_relations ≔ RelOps
"#;
    let (ir_rel, plan_rel) = compile_math(relations, Some("m_relations"));
    let mut rel_inputs = Inputs::default();
    rel_inputs
        .tensors
        .insert("R".into(), TensorData::new(vec![3, 3], vec![0., 1., 0., 0., 0., 1., 0., 0., 0.]).unwrap());
    let out_rel = CandleProvider::default()
        .compile(&ir_rel, &plan_rel)
        .unwrap()
        .execute(&rel_inputs, &RunBudget::new(30, 1 << 24))
        .unwrap();
    for (name, want) in [
        ("D", vec![0., 0., 1., 0., 0., 0., 0., 0., 0.]),
        ("P", vec![0., 1., 1., 0., 0., 1., 0., 0., 0.]),
        ("Q", vec![1., 1., 1., 0., 1., 1., 0., 0., 1.]),
    ] {
        assert_eq!(out_rel.tensors[name].data, want, "{name}");
    }
    executed.extend(
        ir_rel.entities["moqui.math.Transformation"]
            .values()
            .filter_map(|a| a.get("transformationTypeEnumId").cloned()),
    );

    // the operations that read values on the host are the table that the check before a run on an accelerator
    // reads (G0.3): none missing from it, none listed that no test sees reading
    let host: BTreeSet<String> = math_engines::candle_host::take_recorded().into_iter().map(|r| r.kind).collect();
    let listed: BTreeSet<String> = HOST_STEPS.iter().map(|s| s.to_string()).collect();
    assert_eq!(
        host, listed,
        "HOST_STEPS must be the operations seen reading on the host; unlisted={:?}, never seen={:?}",
        host.difference(&listed).collect::<Vec<_>>(),
        listed.difference(&host).collect::<Vec<_>>()
    );
    assert_eq!(
        executed, declared,
        "Every single declared Candle operation must be executed in tests; missing={:?}",
        declared.difference(&executed).collect::<Vec<_>>()
    );

    // Validate coverage manifest against the actually executed operations
    let json_raw = std::fs::read_to_string(component_root().join("docs/provider-coverage.json")).unwrap();
    let md_raw = std::fs::read_to_string(component_root().join("docs/ProviderCoverage.md")).unwrap();
    let verified_count = validate_coverage_manifest(&json_raw, &md_raw, &executed)
        .expect("coverage manifest must match executed operations");
    assert_eq!(verified_count, 146);

    // Negative check (Reviewer 3.1): claiming verified_cpu for an unimplemented/unexecuted op MUST fail!
    // a symbol that is not verified (one for inference only), claimed verified under an operation that no test executes
    let mut tampered: serde_json::Value = serde_json::from_str(&json_raw).unwrap();
    let blocked = tampered["entries"]
        .as_array()
        .unwrap()
        .iter()
        .position(|e| e["status"] != "verified_cpu")
        .expect("a symbol that is not verified");
    tampered["entries"][blocked]["enum"] = serde_json::Value::String("TtNotExecuted".into());
    tampered["entries"][blocked]["status"] = serde_json::Value::String("verified_cpu".into());
    tampered["entries"][blocked]["test"] = serde_json::Value::String("fake_test".into());
    let tampered_err = validate_coverage_manifest(&serde_json::to_string(&tampered).unwrap(), &md_raw, &executed);
    assert!(tampered_err.is_err(), "tampered manifest claiming unexecuted op must fail");
    // and a verified symbol moved to an operation that no test executes
    let mut moved: serde_json::Value = serde_json::from_str(&json_raw).unwrap();
    let verified = moved["entries"].as_array().unwrap().iter().position(|e| e["status"] == "verified_cpu").unwrap();
    moved["entries"][verified]["enum"] = serde_json::Value::String("TtNotExecuted".into());
    let moved_err = validate_coverage_manifest(&serde_json::to_string(&moved).unwrap(), &md_raw, &executed);
    assert!(moved_err.is_err(), "a verified symbol under an unexecuted op must fail");
}

#[test]
fn f3_training_classification_and_setting_aliases_without_hardcoded_ids() {
    // 1. Add a brand-new solving method ID with optionValue="training" to catalog only (no compiler/provider code edit)
    let root = component_root();
    let fixture = std::env::temp_dir().join(format!("moqui-candle-vocab-{}", std::process::id()));
    std::fs::create_dir_all(fixture.join("entity")).unwrap();
    std::fs::create_dir_all(fixture.join("data")).unwrap();
    for file in ["entity/MathEntities.xml", "data/MathData.xml", "MoquiConf.xml"] {
        std::fs::copy(root.join(file), fixture.join(file)).unwrap();
    }
    std::fs::write(fixture.join("data/Custom.xml"), r#"<entity-facade-xml>
        <moqui.basic.Enumeration enumId="MmsmCustomGradTraining" enumTypeId="MathModelSolvingMethod"
            enumCode="CustomGradTraining" optionValue="training"/>
    </entity-facade-xml>"#).unwrap();
    let mut custom_vocab = SeedVocabulary::load_from_component_dir(&fixture).unwrap();
    custom_vocab.configure_methods("MmsmReference", &[("MmsmCustomGradTraining".into(), "MmsmCandle".into())]);
    std::fs::remove_dir_all(fixture).unwrap();

    let src_custom = r#"
definition TinyCustom : DeepLearningModel, Training
  let N, B be sets
  let X ∈ ℝ^{N×B}, y ∈ ℝ^N
  r ≔ X w − y
  min_{w ∈ ℝ^B} mean(r ⊙ r)
model m_custom ≔ TinyCustom solved by CustomGradTraining over N with LibTorchOptimizer = Sgd, EngineLearningRate = 0.1, LibTorchMomentum = 0.5, EngineEpochs = 3, EngineBatchSize = 2, LibTorchShuffle = 0
"#;
    let tr = translate(src_custom, "<custom-method>", &custom_vocab, &Default::default())
        .expect("custom training method with optionValue=training must lower `over N` and `LibTorch*` aliases");
    let ir = MathIr::from_seed_xml(&tr.xml).unwrap();
    let plan = PlanRequest {
        model_id: Some("m_custom".into()),
        defaults: custom_vocab.parameter_defaults(),
        choices: custom_vocab.parameter_choices(),
        ..Default::default()
    };
    let mut inputs = Inputs::default();
    inputs.sets.insert("N".into(), vec!["n1".into(), "n2".into()]);
    inputs.sets.insert("B".into(), vec!["b1".into()]);
    inputs.tensors.insert("X".into(), TensorData::new(vec![2, 1], vec![1.0, 2.0]).unwrap());
    inputs.tensors.insert("y".into(), TensorData::new(vec![2], vec![2.0, 4.0]).unwrap());

    let out = CandleProvider::default()
        .compile(&ir, &plan)
        .expect("CandleProvider must recognize custom training method from catalog choices")
        .execute(&inputs, &RunBudget::new(30, 1 << 24))
        .expect("execute custom training method");
    assert_eq!(out.status.as_deref(), Some("Solved"));
    assert!(out.tensors["w"].data[0] > 0.5, "w progressed via SGD+momentum: {}", out.tensors["w"].data[0]);

    // 2. Setting both EngineOptimizer and LibTorchOptimizer must fail with E022
    let conflict_src = r#"
definition TinyConflict : DeepLearningModel, Training
  min_{w ∈ ℝ} w²
model m_conf ≔ TinyConflict solved by CandleTraining with EngineOptimizer = Sgd, LibTorchOptimizer = AdamW
"#;
    let errs = translate(conflict_src, "<conflict>", &vocab(), &Default::default()).unwrap_err();
    assert!(errs.iter().any(|d| d.code == "M029"), "expected M029 on Engine* + LibTorch* conflict: {errs:?}");
}

fn json_tensor(v: &serde_json::Value) -> TensorData {
    fn walk(v: &serde_json::Value, depth: usize, shape: &mut Vec<usize>, data: &mut Vec<f64>) {
        match v.as_array() {
            Some(items) => {
                if shape.len() == depth {
                    shape.push(items.len());
                }
                items.iter().for_each(|i| walk(i, depth + 1, shape, data));
            }
            None => data.push(v.as_f64().unwrap()),
        }
    }
    let (mut shape, mut data) = (Vec::new(), Vec::new());
    walk(v, 0, &mut shape, &mut data);
    TensorData::new(shape, data).unwrap()
}

#[test]
fn candle_training_matches_pytorch_oracle_across_optimizers_and_schedules_f5_f6() {
    let raw_oracle = std::fs::read_to_string(component_root().join("test/fixtures/training/training.json")).unwrap();
    let oracle: serde_json::Value = serde_json::from_str(&raw_oracle).unwrap();
    let raw_math = std::fs::read_to_string(component_root().join("test/fixtures/training/training.math")).unwrap();
    let candle_math = raw_math.replace("solved by LibTorchTraining", "solved by CandleTraining");

    for model in ["regression", "classifier", "cosine", "exponential", "plateau", "clamped"] {
        let case = &oracle[model];
        let expected = &case["expected"];
        let (ir, plan) = compile_math(&candle_math, Some(model));
        let mut inputs = Inputs::default();
        inputs.sets.insert("N".into(), (1..=10).map(|i| format!("n{i}")).collect());
        inputs.sets.insert("B".into(), (1..=3).map(|i| format!("b{i}")).collect());
        for (sym, key) in [("X", "X"), ("y", "y"), ("c", "c")] {
            if let Some(v) = case.get(key) {
                inputs.tensors.insert(sym.into(), json_tensor(v));
            }
        }
        let out = CandleProvider::default()
            .compile(&ir, &plan)
            .unwrap_or_else(|e| panic!("{model} compile: {}", e.message))
            .execute(&inputs, &RunBudget::new(60, 1 << 26))
            .unwrap_or_else(|e| panic!("{model} execute: {}", e.message));

        let exp_curve = expected["curve"].as_array().unwrap();
        assert_eq!(out.curve.len(), exp_curve.len(), "{model}: curve length");
        for (got_pt, exp_pt) in out.curve.iter().zip(exp_curve) {
            let e: Vec<f64> = exp_pt.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            assert_eq!(got_pt[0], e[0], "{model}: epoch index");
            assert!(
                (got_pt[1] - e[1]).abs() < 1e-10,
                "{model} epoch {}: loss {} vs PyTorch {}",
                e[0],
                got_pt[1],
                e[1]
            );
            assert!(
                (got_pt[2] - e[2]).abs() < 1e-13,
                "{model} epoch {}: lr {} vs PyTorch {}",
                e[0],
                got_pt[2],
                e[2]
            );
        }
        let exp_w = json_tensor(&expected["w"]);
        assert!(
            largest_difference(&out.tensors["w"], &exp_w) < 1e-10,
            "{model}: final w {:?} vs PyTorch {:?}",
            out.tensors["w"].data,
            exp_w.data
        );
        let exp_b = expected["b"].as_f64().unwrap();
        assert!(
            (out.tensors["b"].data[0] - exp_b).abs() < 1e-10,
            "{model}: final b {} vs PyTorch {}",
            out.tensors["b"].data[0],
            exp_b
        );
    }
}

#[test]
fn candle_provider_refuses_unavailable_gpu_and_runs_float32_closure_r2() {
    // a backend built without its feature is refused; one built with it gives its device or is refused, never the CPU
    for (backend, built) in [
        (CandleBackend::Cuda(0), cfg!(feature = "candle-cuda")),
        (CandleBackend::Metal(0), cfg!(feature = "candle-metal")),
        (CandleBackend::Vulkan(0), cfg!(feature = "candle-vulkan")),
    ] {
        match backend.to_device() {
            Ok(device) => assert!(built && !device.is_cpu(), "{} gave {device:?}", backend.label()),
            Err(err) => assert_eq!(err.code, Some("E013"), "{err}"),
        }
    }
    let err = CandleProvider::validate_dtype_for_device(DType::F64, CandleBackend::Vulkan(0)).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err}");

    let cpu_prov = CandleProvider::from_descriptor("cpu", 0, None, "float32").expect("cpu f32 descriptor");
    let src = r#"
definition MultiPrec : DeepLearningModel, Inference
  let x ∈ ℝ^{2}
  y ≔ sin(x) + cos(x)
model m_a ≔ MultiPrec solved by Candle
definition OtherPrecision : DeepLearningModel, Inference
  let t ∈ ℝ^{2×2×2}
  z ≔ sin(t)
model m_b ≔ OtherPrecision solved by Candle
"#;
    let (mut ir, mut plan_a) = compile_math(src, Some("m_a"));
    // Tag m_b tensors with DevCuda; running m_a must succeed via owned closure without failing on m_b!
    let view_a = math_engines::model::ModelView::new(&ir, Some("m_a")).unwrap();
    let view_b = math_engines::model::ModelView::new(&ir, Some("m_b")).unwrap();
    let other: Vec<_> = ir.entities["moqui.math.Tensor"].keys()
        .filter(|id| view_b.owns_record("moqui.math.Tensor", id) && !view_a.owns_record("moqui.math.Tensor", id))
        .cloned().collect();
    assert!(!other.is_empty());
    for id in other {
        ir.entities.get_mut("moqui.math.Tensor").unwrap().get_mut(&id).unwrap()
            .insert("deviceEnumId".into(), "DevCuda".into());
    }
    plan_a.model_id = Some("m_a".into());
    let out32 = cpu_prov
        .compile(&ir, &plan_a)
        .unwrap()
        .execute(&make_inputs(vec![("x", TensorData::new(vec![2], vec![0.3, 1.1]).unwrap())]), &RunBudget::new(30, 1 << 24))
        .unwrap();
    let out64 = CandleProvider::default()
        .compile(&ir, &plan_a)
        .unwrap()
        .execute(&make_inputs(vec![("x", TensorData::new(vec![2], vec![0.3, 1.1]).unwrap())]), &RunBudget::new(30, 1 << 24))
        .unwrap();
    let diff = largest_difference(&out32.tensors["y"], &out64.tensors["y"]);
    assert!(diff < 1e-6 && diff > 1e-12, "float32 execution must round to f32 precision, diff={diff:e}");
}

#[test]
fn candle_scaled_norm_variance_and_r10_training_edge_cases() {
    // R1: Scaled norm at 1e+/-200, explicit NoVec2, Frobenius, Inf, and var with N - correction <= 0
    let src_r1 = r#"
definition ExtremeR1 : DeepLearningModel, Inference
  let I be a set
  let v ∈ ℝ^I, M ∈ ℝ^{2×2}
  n_def ≔ ‖v‖
  n_l2 ≔ ‖v‖₂
  n_l1 ≔ ‖v‖₁
  n_inf ≔ ‖v‖_∞
  n_frob ≔ ‖M‖_F
  v_nan ≔ var(v; correction = 2)
model m ≔ ExtremeR1 solved by Candle
"#;
    let (ir, plan) = compile_math(src_r1, Some("m"));
    let mut compiled = CandleProvider::default().compile(&ir, &plan).unwrap();
    let budget = RunBudget::new(30, 1 << 24);
    for scale in [1e200_f64, 1e-200_f64] {
        let mut inputs = Inputs::default();
        inputs.sets.insert("I".into(), vec!["i1".into(), "i2".into()]);
        inputs.tensors.insert("v".into(), TensorData::new(vec![2], vec![3.0 * scale, 4.0 * scale]).unwrap());
        inputs.tensors.insert("M".into(), TensorData::new(vec![2, 2], vec![3.0 * scale, 0.0, 0.0, 4.0 * scale]).unwrap());
        let out = compiled.execute(&inputs, &budget).unwrap();
        let expected = 5.0 * scale;
        assert!((out.tensors["n_def"].data[0] - expected).abs() <= expected * 1e-12);
        assert!((out.tensors["n_l2"].data[0] - expected).abs() <= expected * 1e-12);
        assert!((out.tensors["n_frob"].data[0] - expected).abs() <= expected * 1e-12);
        assert!((out.tensors["n_l1"].data[0] / scale - 7.0).abs() < 1e-12);
        assert!((out.tensors["n_inf"].data[0] / scale - 4.0).abs() < 1e-12);
        assert!(out.tensors["v_nan"].data[0].is_nan());
    }

    // R10a: Plateau on maximization must keep initial LR while objective improves and cut LR only after stalling
    let src_plat_max = r#"
definition MaxPlateau : DeepLearningModel, Training
  max_{w ∈ ℝ} −(w − 4)²
model m_pmax ≔ MaxPlateau solved by CandleTraining with EngineOptimizer = Sgd, EngineLearningRate = 0.4, EngineEpochs = 18, EngineLrSchedule = Plateau, EngineLrPatience = 2, EngineLrGamma = 0.5, EngineLrThreshold = 1e-3
"#;
    let (ir_pm, plan_pm) = compile_math(src_plat_max, Some("m_pmax"));
    let out_pm = CandleProvider::default()
        .compile(&ir_pm, &plan_pm)
        .unwrap()
        .execute(&Inputs::default(), &budget)
        .unwrap();
    // Early epochs rapidly improve objective (-16 -> ~0): LR must NOT be cut at epoch 4!
    assert_eq!(out_pm.curve[0][2], 0.4);
    assert_eq!(out_pm.curve[3][2], 0.4, "Plateau cut LR while maximization was actively improving: {:?}", out_pm.curve);
    // Once near w = 4 (stalled within threshold), LR eventually drops below 0.4
    assert!(out_pm.curve.last().unwrap()[2] < 0.4, "Plateau never reduced LR after convergence: {:?}", out_pm.curve);

    // R10b: Boolean cross_entropy with mini-batch split {1, 1} containing NO class 0
    let src_bool_batch = r#"
definition BoolBatch : DeepLearningModel, Training
  let N, C be sets
  let X ∈ ℝ^{N×C}, y ∈ 𝔹^N, W₀ ∈ ℝ^{C×C}
  logits ≔ X W
  min_{W ∈ ℝ^{C×C}} cross_entropy(logits, y)
model m_bb ≔ BoolBatch solved by CandleTraining over N with EngineOptimizer = Sgd, EngineLearningRate = 0.1, EngineEpochs = 2, EngineBatchSize = 2, EngineShuffle = 0
  starting from W = W₀
"#;
    let (ir_bb, plan_bb) = compile_math(src_bool_batch, Some("m_bb"));
    let mut in_bb = Inputs::default();
    in_bb.sets.insert("N".into(), vec!["n1".into(), "n2".into(), "n3".into(), "n4".into()]);
    in_bb.sets.insert("C".into(), vec!["c0".into(), "c1".into()]);
    in_bb.tensors.insert("X".into(), TensorData::new(vec![4, 2], vec![1.0, 2.0, 0.5, 1.5, 2.0, -1.0, 1.0, -0.5]).unwrap());
    // First batch of size 2 has ONLY {1, 1} (no 0 in that batch!); second batch has {0, 1}
    in_bb.tensors.insert("y".into(), TensorData::new(vec![4], vec![1.0, 1.0, 0.0, 1.0]).unwrap());
    in_bb.tensors.insert("W₀".into(), TensorData::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap());
    let out_bb = CandleProvider::default()
        .compile(&ir_bb, &plan_bb)
        .unwrap()
        .execute(&in_bb, &budget)
        .unwrap();
    assert_eq!(out_bb.status.as_deref(), Some("Solved"));
    assert!(out_bb.curve[1][1] < out_bb.curve[0][1]);

    // R10c: Warm start SGD 10 + 10 == continuous 20, while Adam 10 + 10 != continuous 20 (weights-only warm start vs optimizer state)
    let src_warm = r#"
definition WarmQuad : DeepLearningModel, Training
  let w₀ ∈ ℝ
  min_{w ∈ ℝ} (w − 5)²
model sgd_20 ≔ WarmQuad solved by CandleTraining with EngineOptimizer = Sgd, EngineLearningRate = 0.05, EngineEpochs = 20
  starting from w = w₀
model sgd_10 ≔ WarmQuad solved by CandleTraining with EngineOptimizer = Sgd, EngineLearningRate = 0.05, EngineEpochs = 10
  starting from w = w₀
model adam_20 ≔ WarmQuad solved by CandleTraining with EngineOptimizer = Adam, EngineLearningRate = 0.1, EngineEpochs = 20
  starting from w = w₀
model adam_10 ≔ WarmQuad solved by CandleTraining with EngineOptimizer = Adam, EngineLearningRate = 0.1, EngineEpochs = 10
  starting from w = w₀
"#;
    let run_warm = |mid: &str, w0: f64| -> f64 {
        let (ir_w, plan_w) = compile_math(src_warm, Some(mid));
        let mut inp = Inputs::default();
        inp.tensors.insert("w₀".into(), TensorData::new(vec![], vec![w0]).unwrap());
        CandleProvider::default()
            .compile(&ir_w, &plan_w)
            .unwrap()
            .execute(&inp, &budget)
            .unwrap()
            .tensors["w"]
            .data[0]
    };
    let sgd20 = run_warm("sgd_20", 0.0);
    let sgd10_a = run_warm("sgd_10", 0.0);
    let sgd10_b = run_warm("sgd_10", sgd10_a);
    assert!((sgd20 - sgd10_b).abs() < 1e-12, "stateless SGD 10+10 must match 20: {sgd10_b} vs {sgd20}");

    let adam20 = run_warm("adam_20", 0.0);
    let adam10_a = run_warm("adam_10", 0.0);
    let adam10_b = run_warm("adam_10", adam10_a);
    assert!((adam20 - adam10_b).abs() > 1e-4, "weights-only warm start resets Adam moments and must not claim exact checkpoint resume");
}

#[test]
fn candle_net_fixture_single_sgd_step_and_causal_decoder_f6() {
    // 1. net_candle 4+4+2 = 3 batches/epoch * 50 epochs = 150 steps
    let net_src = std::fs::read_to_string(component_root().join("test/fixtures/candle/net.math")).unwrap();
    let (ir_net, plan_net) = compile_math(&net_src, Some("net_candle"));
    let budget = RunBudget::new(30, 1 << 24);
    let raw_oracle = std::fs::read_to_string(component_root().join("test/fixtures/training/training.json")).unwrap();
    let oracle: serde_json::Value = serde_json::from_str(&raw_oracle).unwrap();
    let mut in_net = Inputs::default();
    in_net.sets.insert("N".into(), (1..=10).map(|i| format!("n{i}")).collect());
    in_net.sets.insert("B".into(), (1..=3).map(|i| format!("b{i}")).collect());
    in_net.sets.insert("H".into(), (1..=5).map(|i| format!("h{i}")).collect());
    in_net.sets.insert("C".into(), (1..=3).map(|i| format!("c{i}")).collect());
    in_net.tensors.insert("X".into(), json_tensor(&oracle["net"]["X"]));
    in_net.tensors.insert("Y".into(), json_tensor(&oracle["net"]["Y"]));
    in_net.tensors.insert("U₀".into(), json_tensor(&oracle["net"]["U0"]));
    in_net.tensors.insert("V₀".into(), json_tensor(&oracle["net"]["V0"]));
    let out_net = CandleProvider::default()
        .compile(&ir_net, &plan_net)
        .unwrap()
        .execute(&in_net, &budget)
        .unwrap();
    assert_eq!(out_net.measures["epochs"], 50.0);
    assert_eq!(out_net.measures["totalBatches"], 150.0);
    assert_eq!(out_net.measures["paramCount"], 38.0);
    assert!(out_net.curve.last().unwrap()[1] < out_net.curve.first().unwrap()[1]);

    // 2. Single SGD update against hand-computed analytical gradient
    let sgd_src = r#"
definition TinyReg : DeepLearningModel, Training
  let N, B be sets
  let X ∈ ℝ^{N×B}, y ∈ ℝ^N, w₀ ∈ ℝ^B
  r ≔ X w + b − y
  min_{w ∈ ℝ^B, b ∈ ℝ} mean(r ⊙ r)
model m_sgd ≔ TinyReg solved by CandleTraining over N with EngineOptimizer = Sgd, EngineLearningRate = 0.1, EngineEpochs = 1, EngineBatchSize = 2, EngineShuffle = 0
  starting from w = w₀, b = 0
"#;
    let (ir_s, plan_s) = compile_math(sgd_src, Some("m_sgd"));
    let mut in_s = Inputs::default();
    in_s.sets.insert("N".into(), vec!["n1".into(), "n2".into()]);
    in_s.sets.insert("B".into(), vec!["b1".into(), "b2".into()]);
    in_s.tensors.insert("X".into(), TensorData::new(vec![2, 2], vec![1.0, 2.0, 3.0, -1.0]).unwrap());
    in_s.tensors.insert("y".into(), TensorData::new(vec![2], vec![1.0, 2.0]).unwrap());
    in_s.tensors.insert("w₀".into(), TensorData::new(vec![2], vec![0.5, -0.5]).unwrap());
    let out_s = CandleProvider::default().compile(&ir_s, &plan_s).unwrap().execute(&in_s, &budget).unwrap();
    assert!((out_s.tensors["w"].data[0] - 0.65).abs() < 1e-12);
    assert!((out_s.tensors["w"].data[1] - (-0.20)).abs() < 1e-12);
    assert!((out_s.tensors["b"].data[0] - 0.15).abs() < 1e-12);

    // 3. Minimal causal decoder: prefix invariance + 0-based Embedding + 1-based positional cross_entropy target
    let dec_src = r#"
definition TinyDecoder : DeepLearningModel, Inference
  let T, V, D be sets
  let idx ∈ ℝ^T, tgt ∈ ℝ^T
  let E ∈ ℝ^{V×D}, Wq ∈ ℝ^{D×D}, Wk ∈ ℝ^{D×D}, Wv ∈ ℝ^{D×D}, mask ∈ ℝ^{T×T}
  h ≔ E[idx]
  attn ≔ Attention(h Wq; K = h Wk, V = h Wv, mask = mask)
  logits ≔ attn Eᵀ
  loss ≔ cross_entropy(logits, tgt)
model m ≔ TinyDecoder solved by Candle
"#;
    let (ir_d, plan_d) = compile_math(dec_src, Some("m"));
    let mut comp_d = CandleProvider::default().compile(&ir_d, &plan_d).unwrap();
    let run_dec = |comp: &mut Box<dyn math_engines::Plan>, tokens: Vec<f64>, targets: Vec<f64>| {
        let mut inp = Inputs::default();
        inp.sets.insert("T".into(), vec!["t1".into(), "t2".into(), "t3".into()]);
        inp.sets.insert("V".into(), vec!["v0".into(), "v1".into(), "v2".into(), "v3".into()]);
        inp.sets.insert("D".into(), vec!["d1".into(), "d2".into()]);
        inp.tensors.insert("idx".into(), TensorData::new(vec![3], tokens).unwrap());
        inp.tensors.insert("tgt".into(), TensorData::new(vec![3], targets).unwrap());
        inp.tensors.insert("E".into(), TensorData::new(vec![4, 2], vec![0.1, 0.2, -0.3, 0.4, 0.5, -0.1, 0.2, 0.8]).unwrap());
        let eye = TensorData::new(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        inp.tensors.insert("Wq".into(), eye.clone());
        inp.tensors.insert("Wk".into(), eye.clone());
        inp.tensors.insert("Wv".into(), eye);
        inp.tensors.insert("mask".into(), TensorData::new(vec![3, 3], vec![0.0, -1e9, -1e9, 0.0, 0.0, -1e9, 0.0, 0.0, 0.0]).unwrap());
        comp.execute(&inp, &budget)
    };
    let out_a = run_dec(&mut comp_d, vec![0.0, 1.0, 2.0], vec![2.0, 3.0, 4.0]).unwrap();
    let out_b = run_dec(&mut comp_d, vec![0.0, 1.0, 3.0], vec![2.0, 3.0, 4.0]).unwrap();
    for i in 0..8 {
        assert!((out_a.tensors["logits"].data[i] - out_b.tensors["logits"].data[i]).abs() < 1e-12);
    }
    assert!((out_a.tensors["logits"].data[8] - out_b.tensors["logits"].data[8]).abs() > 1e-4);
    // Target 0 on non-boolean positional target must be rejected with E019 (1-based targets 1..=4)
    let err_tgt0 = run_dec(&mut comp_d, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0]).unwrap_err();
    assert_eq!(err_tgt0.code, Some("E019"));
}

/// A target in 𝔹 holds the classes 0 and 1 in Candle as in the reference executor (Language.md 8.4, losses): the
/// scores (0, 0), (0, ln 3), (ln 3, 0) with false, true, false give ln 2, ln 4/3, ln 4/3 (by hand); 2 is refused.
#[test]
fn candle_reads_a_boolean_target_as_the_reference_executor() {
    let src = r#"
definition D : DeepLearningModel, Inference
  let x ∈ ℝ^{3×2}, y ∈ 𝔹^3
  l ≔ cross_entropy(x, y; reduction = "none")
model d ≔ D solved by Candle
"#;
    let (ir, plan) = compile_math(src, Some("d"));
    let budget = RunBudget::new(30, 1 << 24);
    let three = 3f64.ln();
    let given = |y: Vec<f64>| {
        let mut inp = Inputs::default();
        inp.tensors.insert("x".into(), TensorData::new(vec![3, 2], vec![0.0, 0.0, 0.0, three, three, 0.0]).unwrap());
        inp.tensors.insert("y".into(), TensorData::new(vec![3], y).unwrap());
        inp
    };
    let mut candle = CandleProvider::with_backend(CandleBackend::Cpu, Some(DType::F64)).compile(&ir, &plan).unwrap();
    let out = candle.execute(&given(vec![0.0, 1.0, 0.0]), &budget).unwrap();
    let want = [std::f64::consts::LN_2, (4.0f64 / 3.0).ln(), (4.0f64 / 3.0).ln()];
    for (g, w) in out.tensors["l"].data.iter().zip(want) {
        assert!((g - w).abs() <= 4.0 * f64::EPSILON, "{g} ≠ {w}");
    }
    let e = candle.execute(&given(vec![0.0, 2.0, 0.0]), &budget).unwrap_err();
    assert!(e.code == Some("E019") && e.message.to_string().contains("from 0 to 1"), "{e:?}");
}

/// On a machine with an accelerator whose backend this build has (`candle-cuda`, `candle-metal`, `candle-vulkan`), a
/// model runs on it in F32, in inference and in a training, against the reference executor; with none, the test says so
/// and passes, as nothing can run there.
#[test]
fn candle_runs_on_an_accelerator_when_present() {
    let src = r#"
definition OnDevice : DeepLearningModel, Inference
  let x ∈ ℝ^{4×6}, W ∈ ℝ^{6×3}, Q ∈ ℝ^{2×5×4}, K ∈ ℝ^{2×6×4}, V ∈ ℝ^{2×6×4}
  y ≔ softmax(tanh(x W))
  s ≔ sum(SiLU(x) ⊙ x; dim = 2)
  a ≔ Attention(Q; K, V)
model m_device ≔ OnDevice solved by Direct
"#;
    let given = make_inputs(vec![
        ("x", values(&[4, 6], 90, false)),
        ("W", values(&[6, 3], 91, false)),
        ("Q", values(&[2, 5, 4], 92, false)),
        ("K", values(&[2, 6, 4], 93, false)),
        ("V", values(&[2, 6, 4], 94, false)),
    ]);
    let (ir, plan) = compile_math(src, None);
    let budget = RunBudget::new(60, 1 << 26);
    let reference = ReferenceProvider.compile(&ir, &plan).unwrap().execute(&given, &budget).unwrap();
    let fitted = r#"
definition FitOnDevice : DeepLearningModel, Training
  let A ∈ ℝ^{3×2}, b ∈ ℝ^{3}
  min_{w ∈ ℝ^{2}} sum((A w − b)²)
model m_fit ≔ FitOnDevice solved by CandleTraining with EngineOptimizer = Adam, EngineLearningRate = 0.05, EngineEpochs = 3000
"#;
    let (ir_f, plan_f) = compile_math(fitted, Some("m_fit"));
    // A w = b has the exact solution w = (1, -2)
    let fit_given = make_inputs(vec![
        ("A", TensorData::new(vec![3, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap()),
        ("b", TensorData::new(vec![3], vec![1.0, -2.0, -1.0]).unwrap()),
    ]);
    let mut ran = 0;
    // the CPU first, so the checks run on every machine, then each accelerator present
    for backend in [CandleBackend::Cpu, CandleBackend::Cuda(0), CandleBackend::Metal(0), CandleBackend::Vulkan(0)] {
        if backend.to_device().is_err() {
            eprintln!("no {} device in this build or on this machine", backend.label());
            continue;
        }
        let out = CandleProvider::with_backend(backend, Some(DType::F32)).compile(&ir, &plan).unwrap().execute(&given, &budget).unwrap();
        for name in ["y", "s", "a"] {
            let diff = largest_difference(&out.tensors[name], &reference.tensors[name]);
            assert!(diff <= 1e-5, "{name} on {}: max diff {diff:e}", backend.label());
        }
        let fit = CandleProvider::with_backend(backend, Some(DType::F32)).compile(&ir_f, &plan_f).unwrap().execute(&fit_given, &budget).unwrap();
        let w = &fit.tensors["w"].data;
        assert!((w[0] - 1.0).abs() < 1e-4 && (w[1] + 2.0).abs() < 1e-4, "w on {}: {w:?}", backend.label());
        ran += usize::from(backend != CandleBackend::Cpu);
    }
    if ran == 0 {
        eprintln!("no accelerator: the model ran on none");
    }
}

/// A CUDA resource is opened at the ordinal of its uuid among the GPUs this process sees, on simulated machines:
/// the runtime's order differs from nvidia-smi's, GPUs are hidden, two GPUs are of the same model, a uuid is on no
/// GPU, the configured ordinal is stale, and a partition (MIG) is named by its own uuid.
#[test]
fn a_cuda_gpu_is_found_by_its_uuid_not_by_its_ordinal() {
    use math_engines::candle_provider::{VisibleGpu, resolve_gpu_ordinal, uuid_digits};
    let a = "GPU-11111111-2222-3333-4444-555555555555";
    let b = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";
    let mig = "MIG-0f0f0f0f-1e1e-2d2d-3c3c-4b4b4b4b4b4b";
    let gpu = |ordinal, uuid: &str| VisibleGpu { ordinal, uuid: uuid.to_string() };
    let machine = |gpus: Vec<VisibleGpu>, vis: Option<&str>| {
        let vis = vis.map(str::to_string);
        move || Ok((gpus, vis))
    };
    let backend = |uuid: Option<&str>, ordinal, gpus: Vec<VisibleGpu>, vis: Option<&str>| {
        CandleProvider::from_descriptor_with("cuda", ordinal, uuid, "float32", machine(gpus, vis)).map(|p| p.backend)
    };
    // the runtime lists B first (the fastest first, as CUDA does by default): A is its ordinal 1
    assert_eq!(backend(Some(a), 0, vec![gpu(0, b), gpu(1, a)], None).unwrap(), CandleBackend::Cuda(1));
    // two GPUs of the same model differ by uuid only: each resolves to its own ordinal
    assert_eq!(backend(Some(b), 1, vec![gpu(0, b), gpu(1, a)], None).unwrap(), CandleBackend::Cuda(0));
    // a stale configured ordinal (0 after a reboot moved the GPU) is not used
    assert_eq!(backend(Some(a), 0, vec![gpu(0, b), gpu(1, a)], None).unwrap(), CandleBackend::Cuda(1));
    // CUDA_VISIBLE_DEVICES=1 shows the second GPU only, as ordinal 0
    assert_eq!(backend(Some(a), 1, vec![gpu(0, a)], Some("1")).unwrap(), CandleBackend::Cuda(0));
    // a hidden GPU is refused, naming the visibility, and no other GPU is opened in its place
    let hidden = backend(Some(b), 0, vec![gpu(0, a)], Some("1")).unwrap_err().to_string();
    assert!(hidden.contains("E013") && hidden.contains("CUDA_VISIBLE_DEVICES=1") && hidden.contains("hidden"), "{hidden}");
    // a uuid on no GPU of the machine
    let missing = backend(Some("GPU-99999999-9999-9999-9999-999999999999"), 0, vec![gpu(0, a), gpu(1, b)], None)
        .unwrap_err().to_string();
    assert!(missing.contains("E013") && missing.contains("unset"), "{missing}");
    // a partition is its own device, found by its MIG uuid
    assert_eq!(backend(Some(mig), 0, vec![gpu(0, a), gpu(1, mig)], Some(mig)).unwrap(), CandleBackend::Cuda(1));
    let old_mig = backend(Some("MIG-GPU-11111111-2222-3333-4444-555555555555/1/0"), 0, vec![gpu(0, a)], None)
        .unwrap_err().to_string();
    assert!(old_mig.contains("MIG-GPU-…/gi/ci"), "{old_mig}");
    // no uuid: the ordinal alone is refused
    let bare = backend(None, 0, vec![gpu(0, a)], None).unwrap_err().to_string();
    assert!(bare.contains("needs the uuid"), "{bare}");
    // the printed form and the 16 bytes of cuDeviceGetUuid are the same digits, whatever the case
    assert_eq!(uuid_digits("GPU-AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE").unwrap(), uuid_digits(b).unwrap());
    assert_eq!(resolve_gpu_ordinal(&b.to_uppercase(), &[gpu(3, b)], None).unwrap(), 3);
    // the CPU and the other backends do not look for a GPU
    assert_eq!(
        CandleProvider::from_descriptor_with("cpu", 0, None, "float64", || panic!("no GPU list for the CPU")).unwrap().backend,
        CandleBackend::Cpu
    );
}

/// Before the first step of a training in batches, the memory of the loss of an epoch on all the examples is estimated
/// from the same pass on one batch: beyond max-tensor-bytes the run is refused, within it the run trains.
#[test]
fn a_training_whose_epoch_loss_would_not_fit_is_refused_before_it_starts() {
    let src = r#"
definition WideReg : DeepLearningModel, Training
  let N, B be sets
  let X ∈ ℝ^{N×B}, y ∈ ℝ^N, w₀ ∈ ℝ^B
  r ≔ X w + b − y
  min_{w ∈ ℝ^B, b ∈ ℝ} mean(r ⊙ r)
model m_wide ≔ WideReg solved by CandleTraining over N with EngineOptimizer = Sgd, EngineLearningRate = 0.01, EngineEpochs = 2, EngineBatchSize = 2, EngineShuffle = 0
  starting from w = w₀, b = 0
"#;
    let (ir, plan) = compile_math(src, Some("m_wide"));
    let n = 64;
    let mut inputs = Inputs::default();
    inputs.sets.insert("N".into(), (0..n).map(|i| format!("n{i}")).collect());
    inputs.sets.insert("B".into(), vec!["b1".into(), "b2".into()]);
    inputs.tensors.insert("X".into(), TensorData::new(vec![n, 2], (0..2 * n).map(|i| (i % 7) as f64 / 7.0).collect()).unwrap());
    inputs.tensors.insert("y".into(), TensorData::new(vec![n], (0..n).map(|i| (i % 5) as f64).collect()).unwrap());
    inputs.tensors.insert("w₀".into(), TensorData::new(vec![2], vec![0.0, 0.0]).unwrap());
    let mut compiled = CandleProvider::default().compile(&ir, &plan).unwrap();
    // the pass on all 64 rows holds X (1 KiB), y and four results of 64 numbers: some 4 KiB, beyond 2 KiB
    let refused = compiled.execute(&inputs, &RunBudget::new(30, 2048)).unwrap_err().to_string();
    assert!(refused.contains("E013") && refused.contains("64 examples") && refused.contains("max-tensor-bytes"), "{refused}");
    let out = compiled.execute(&inputs, &RunBudget::new(30, 1 << 24)).unwrap();
    assert!(out.tensors["w"].data.iter().all(|v| v.is_finite()));
}

/// Host steps (Providers.md; HigherOrderPlan.md H13, HuggingFacePlan.md G0.3): a run on an accelerator names the
/// operations that read values on the host, and with `candle-host-steps="refuse"` a model with one is refused before
/// any device is opened.
#[test]
fn host_steps_are_named_and_refused_on_an_accelerator_g0_3() {
    let with_step = "definition HostStep : DeepLearningModel, Inference\n  let x ∈ ℝ^{3}\n  y ≔ asin(x)\n  z ≔ exp(y)\nmodel m ≔ HostStep solved by Direct\n";
    let without = "definition NoHostStep : DeepLearningModel, Inference\n  let x ∈ ℝ^{3}\n  z ≔ exp(x)\nmodel m ≔ NoHostStep solved by Direct\n";
    let given = make_inputs(vec![("x", TensorData { shape: vec![3], data: vec![0.1, 0.2, -0.3], imaginary: None })]);
    let budget = RunBudget::new(30, 1 << 24);
    let on = |backend, host_steps| CandleProvider { backend, dtype: None, host_steps };

    // refused before computing, naming the transformation and its operation
    let (ir, plan) = compile_math(with_step, None);
    let asin = ir.entities["moqui.math.Transformation"]
        .iter()
        .find(|(_, a)| a.get("transformationTypeEnumId").map(String::as_str) == Some("TtTensorAsin"))
        .map(|(id, _)| id.clone())
        .unwrap();
    let refused = on(CandleBackend::Cuda(0), HostSteps::Refuse).compile(&ir, &plan).err().expect("refused");
    assert_eq!(refused.code, Some("E013"), "{}", refused.message);
    let message = refused.message.to_string();
    assert!(message.contains(&format!("{asin} (TtTensorAsin)")) && message.contains("candle-host-steps"), "{message}");
    // the same on the other accelerators
    for backend in [CandleBackend::Metal(0), CandleBackend::Vulkan(0)] {
        let plan32 = plan.clone();
        let e = CandleProvider { backend, dtype: Some(DType::F32), host_steps: HostSteps::Refuse }.compile(&ir, &plan32).err().unwrap();
        assert!(e.message.to_string().contains("candle-host-steps"), "{}", e.message);
    }
    // allowed, the check does not refuse it (without the device the opening fails, with another message)
    if let Err(e) = on(CandleBackend::Cuda(0), HostSteps::Allow).compile(&ir, &plan) {
        assert!(!e.message.to_string().contains("candle-host-steps"), "{}", e.message);
    }
    // a model without host steps is not refused by the check
    let (ir_n, plan_n) = compile_math(without, None);
    if let Err(e) = on(CandleBackend::Cuda(0), HostSteps::Refuse).compile(&ir_n, &plan_n) {
        assert!(!e.message.to_string().contains("candle-host-steps"), "{}", e.message);
    }
    // on the CPU there is no copy: the model runs, without a message of host steps, and the reads are recorded
    math_engines::candle_host::start_recording();
    let out = on(CandleBackend::Cpu, HostSteps::Refuse).compile(&ir, &plan).and_then(|mut p| p.execute(&given, &budget)).unwrap();
    let reads = math_engines::candle_host::take_recorded();
    assert!(!out.messages.iter().any(|m| m.starts_with("host steps")), "{:?}", out.messages);
    assert_eq!(reads.len(), 1, "{reads:?}");
    assert_eq!((reads[0].transformation.as_str(), reads[0].kind.as_str(), reads[0].elements), (asin.as_str(), "TtTensorAsin", 3));
    let (ir_n2, plan_n2) = compile_math(without, None);
    math_engines::candle_host::start_recording();
    on(CandleBackend::Cpu, HostSteps::Allow).compile(&ir_n2, &plan_n2).and_then(|mut p| p.execute(&given, &budget)).unwrap();
    assert!(math_engines::candle_host::take_recorded().is_empty());

    assert_eq!(HostSteps::parse("allow"), Some(HostSteps::Allow));
    assert_eq!(HostSteps::parse("refuse"), Some(HostSteps::Refuse));
    assert_eq!(HostSteps::parse("warn"), None);
}

/// Every read of values in the middle of a plan goes through `candle_host::read`, `read_u32` or a recorded
/// `from_candle`, so that the table of host steps cannot miss a path that reads without recording.
#[test]
fn every_read_on_the_host_is_recorded_g0_3() {
    let src = |f: &str| std::fs::read_to_string(component_root().join("crates/math-engines/src").join(f)).unwrap();
    let reads = |text: &str| -> Vec<String> {
        text.lines()
            .filter(|l| ["to_vec0", "to_vec1", "to_vec2", "to_vec3", "to_scalar"].iter().any(|r| l.contains(r)))
            .map(|l| l.trim().to_string())
            .collect()
    };
    let provider = src("candle_provider.rs");
    let found = reads(&provider);
    assert_eq!(found.len(), 1, "{found:?}");
    let from = provider.split("pub(crate) fn from_candle").nth(1).unwrap();
    assert!(from.split("\n}\n").next().unwrap().contains("candle_host::noted(t)") && from.split("\n}\n").next().unwrap().contains(&found[0]));
    let host = src("candle_host.rs");
    let body = host.split("#[cfg(test)]").next().unwrap();
    let found = reads(body);
    assert_eq!(found, vec!["x.to_dtype(DType::F64)?.flatten_all()?.to_vec1()", "x.flatten_all()?.to_vec1()"], "{found:?}");
}
