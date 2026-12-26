//! Routing to experts and a recurrence with a state, written with the operations the language already has
//! (CompositionPlan.md A3, MC10–MC12): no operator of their own, so that a scientist changes the policy in the text.
//! The values are worked by hand from the fixtures of HigherOrderPlan.md D2 and D3.

use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, MathProvider, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

fn component() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn engines() -> Vec<&'static str> {
    let mut e = vec!["MmsmReference"];
    if cfg!(feature = "candle") {
        e.push("MmsmCandle");
    }
    e
}

fn ir(src: &str) -> math_ir::MathIr {
    let vocab = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let t = math_lang::translate(src, "test.math", &vocab, &math_lang::Options::default())
        .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
    math_ir::MathIr::from_seed_xml(&t.xml).expect("seed xml")
}

fn run(src: &str, engine: &str, model: &str, outputs: &[&str], inputs: &Inputs) -> Result<Outputs, MathError> {
    let ir = ir(src);
    let view = math_engines::model::ModelView::new(&ir, Some(model))?;
    math_engines::check::structure(&view)?;
    let seed = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let request = PlanRequest {
        model_id: Some(model.into()),
        outputs: outputs.iter().map(|o| o.to_string()).collect(),
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    let provider = registry.get(engine).unwrap_or_else(|| panic!("engine {engine}"));
    provider.compile(&ir, &request)?.execute(inputs, &RunBudget::new(60, 1 << 28))
}

fn array(data: &[f64]) -> TensorData {
    TensorData {
        shape: vec![data.len()],
        data: data.to_vec(),
        imaginary: None,
    }
}

fn scalar(v: f64) -> TensorData {
    TensorData {
        shape: vec![],
        data: vec![v],
        imaginary: None,
    }
}

fn near(engine: &str, name: &str, got: &TensorData, want: &[f64]) {
    assert_eq!(got.data.len(), want.len(), "{engine} {name}: {:?} against {want:?}", got.data);
    for (g, w) in got.data.iter().zip(want) {
        assert!(g.is_finite() && (g - w).abs() <= 1e-12, "{engine} {name}: {:?} against {want:?}", got.data);
    }
}

/// The two policies of HigherOrderPlan.md D2 after the scores: the experts' outputs `Y`, the shared output `h`.
const ROUTES: &str = "definition Qwen \"normalized top-2, half the shared branch\" : DeepLearningModel
  let s, Y ∈ ℝ^3
  let h ∈ ℝ
  R ≔ argsort(s; descending = 1)
  I ≔ R[1:2]
  w ≔ gather(s; dim = 1, index = I)
  p ≔ w / sum(w)
  y ≔ sum(p ⊙ gather(Y; dim = 1, index = I)) + σ(0) h

definition DeepSeek \"a correction for the choice only, scale 2, the whole shared branch\" : DeepLearningModel
  let s, Y, b ∈ ℝ^3
  let h ∈ ℝ
  R ≔ argsort(s + b; descending = 1)
  I ≔ R[1:2]
  w ≔ gather(s; dim = 1, index = I)
  p ≔ 2 w / sum(w)
  y ≔ sum(p ⊙ gather(Y; dim = 1, index = I)) + h

definition Table \"the experts read from a table, scale 2\" : DeepLearningModel
  let s, Y ∈ ℝ^3
  let I ∈ ℤ^2
  let h ∈ ℝ
  w ≔ gather(s; dim = 1, index = I)
  p ≔ 2 w / sum(w)
  y ≔ sum(p ⊙ gather(Y; dim = 1, index = I)) + h

model qwen ≔ Qwen
model deepseek ≔ DeepSeek
model table ≔ Table
";

fn route_inputs(s: [f64; 3]) -> Inputs {
    route_of("", s)
}

/// The inputs of one model: `b` for DeepSeek only, `I` for the table only.
fn route_of(model: &str, s: [f64; 3]) -> Inputs {
    let mut i = Inputs::default();
    i.tensors.insert("s".into(), array(&s));
    i.tensors.insert("Y".into(), array(&[2.0, 4.0, 8.0]));
    if model == "deepseek" {
        i.tensors.insert("b".into(), array(&[0.0, 0.0, 0.4]));
    }
    if model == "table" {
        i.tensors.insert("I".into(), array(&[2.0, 3.0]));
    }
    i.tensors.insert("h".into(), scalar(6.0));
    i
}

/// MC11: Qwen picks experts 1 and 2 with (2/3, 1/3) and gives 17/3; DeepSeek picks 1 and 3 with the correction and
/// weighs them 12/7 and 2/7 from the scores before it, 82/7; the table (2, 3) gives 1.5 and 0.5, 16.
#[test]
fn the_policies_of_a_router_give_the_values_by_hand() {
    let p = [0.6, 0.3, 0.1];
    for e in engines() {
        let q = run(ROUTES, e, "qwen", &["I", "p", "y"], &route_of("qwen", p)).unwrap();
        near(e, "qwen I", &q.tensors["I"], &[1.0, 2.0]);
        near(e, "qwen p", &q.tensors["p"], &[2.0 / 3.0, 1.0 / 3.0]);
        near(e, "qwen y", &q.tensors["y"], &[17.0 / 3.0]);
        let d = run(ROUTES, e, "deepseek", &["I", "p", "y"], &route_of("deepseek", p)).unwrap();
        near(e, "deepseek I", &d.tensors["I"], &[1.0, 3.0]);
        near(e, "deepseek p", &d.tensors["p"], &[12.0 / 7.0, 2.0 / 7.0]);
        near(e, "deepseek y", &d.tensors["y"], &[82.0 / 7.0]);
        let t = run(ROUTES, e, "table", &["p", "y"], &route_of("table", p)).unwrap();
        near(e, "table p", &t.tensors["p"], &[1.5, 0.5]);
        near(e, "table y", &t.tensors["y"], &[16.0]);
    }
}

/// MC10: the same records choose other experts for another token: (0.05, 0.25, 0.70) gives experts 3 and 2 with
/// 14/19 and 5/19, so y = (14·8 + 5·4)/19 + 3 = 189/19. Equal scores take the first expert (a stable order).
#[test]
fn the_same_router_chooses_other_experts_for_another_token() {
    let src = ir(ROUTES);
    let records = src.entities.get("moqui.math.Transformation").map(|t| t.len());
    for e in engines() {
        let q = run(ROUTES, e, "qwen", &["I", "p", "y"], &route_inputs([0.05, 0.25, 0.70])).unwrap();
        near(e, "I", &q.tensors["I"], &[3.0, 2.0]);
        near(e, "p", &q.tensors["p"], &[14.0 / 19.0, 5.0 / 19.0]);
        near(e, "y", &q.tensors["y"], &[189.0 / 19.0]);
        let tie = run(ROUTES, e, "qwen", &["I"], &route_inputs([0.4, 0.4, 0.2])).unwrap();
        near(e, "tie", &tie.tensors["I"], &[1.0, 2.0]);
    }
    assert_eq!(ir(ROUTES).entities.get("moqui.math.Transformation").map(|t| t.len()), records);
}

/// HigherOrderPlan.md D3 with S⁽⁰⁾ = 0, k = 1, β = 1/2: step one (q, v, g) = (1, 4, 0) gives the state 2 and the
/// output 2; step two (2, 5, log ½) decays the state to 1, updates it to 3 and gives 6.
const DELTA: &str = "definition Delta \"a gated delta rule over two steps\" : DeepLearningModel
  let L = (0, 1)
  let k, β ∈ ℝ
  let q⁽ˡ⁾, v⁽ˡ⁾, g⁽ˡ⁾ ∈ ℝ ∀ ℓ ∈ L
  S⁽⁰⁾ ≔ 0
  ∀ ℓ ∈ L:
    D⁽ˡ⁾ ≔ exp(g⁽ˡ⁾) S⁽ˡ⁾
    S⁽ˡ⁺¹⁾ ≔ D⁽ˡ⁾ + k β (v⁽ˡ⁾ − k D⁽ˡ⁾)
    y⁽ˡ⁾ ≔ q⁽ˡ⁾ S⁽ˡ⁺¹⁾

definition Reset \"the same, the state forgotten at step two\" : DeepLearningModel
  let L = (0, 1)
  let k, β ∈ ℝ
  let q⁽ˡ⁾, v⁽ˡ⁾, g⁽ˡ⁾ ∈ ℝ ∀ ℓ ∈ L
  S⁽⁰⁾ ≔ 0
  ∀ ℓ ∈ L:
    D⁽ˡ⁾ ≔ exp(g⁽ˡ⁾) S⁽⁰⁾
    S⁽ˡ⁺¹⁾ ≔ D⁽ˡ⁾ + k β (v⁽ˡ⁾ − k D⁽ˡ⁾)
    y⁽ˡ⁾ ≔ q⁽ˡ⁾ S⁽ˡ⁺¹⁾

model delta ≔ Delta
model reset ≔ Reset
";

fn steps() -> Inputs {
    let mut i = Inputs::default();
    i.tensors.insert("k".into(), scalar(1.0));
    i.tensors.insert("β".into(), scalar(0.5));
    for (name, a, b) in [("q", 1.0, 2.0), ("v", 4.0, 5.0), ("g", 0.0, 0.5f64.ln())] {
        i.tensors.insert(format!("{name}⁽⁰⁾"), scalar(a));
        i.tensors.insert(format!("{name}⁽¹⁾"), scalar(b));
    }
    i
}

/// MC12: the outputs 2 and 6, and the state 3; the control that forgets the state at step two gives 5, so a
/// state that is not carried is seen.
#[test]
fn a_state_carried_over_two_steps_gives_the_values_by_hand() {
    for e in engines() {
        let d = run(DELTA, e, "delta", &["y⁽⁰⁾", "y⁽¹⁾", "S⁽¹⁾", "S⁽²⁾"], &steps()).unwrap();
        near(e, "y⁽⁰⁾", &d.tensors["y⁽⁰⁾"], &[2.0]);
        near(e, "S⁽¹⁾", &d.tensors["S⁽¹⁾"], &[2.0]);
        near(e, "S⁽²⁾", &d.tensors["S⁽²⁾"], &[3.0]);
        near(e, "y⁽¹⁾", &d.tensors["y⁽¹⁾"], &[6.0]);
        let r = run(DELTA, e, "reset", &["y⁽¹⁾"], &steps()).unwrap();
        near(e, "reset y⁽¹⁾", &r.tensors["y⁽¹⁾"], &[5.0]);
    }
}

/// MC08, the state: a step used over the ordered set `L = (1, 2)` twice, as the chains `a` and `c`; each chain carries
/// its own state, both read the one weight `w`. With w = ½, `a` reads v = (4, 5): S = 0 → 2 → 3.5; `c` reads
/// v = (2, 2): S = 0 → 1 → 1.5. A state shared by mistake would start `c` from 3.5.
const PAIR: &str = "definition Step \"a state that moves toward its input\" : DeepLearningModel
  let S, v, β ∈ ℝ
  y ≔ S + β (v − S)

definition Pair \"two chains of steps, one weight\" : DeepLearningModel
  let w, s₀ ∈ ℝ
  let L = (1, 2)
  uses Step as a_ℓ, ℓ ∈ L
  uses Step as c_ℓ, ℓ ∈ L
  a_1: S = s₀, β = w
  a_ℓ: S = a_{ℓ−1}.y, β = w, ℓ ∈ L ∖ {1}
  c_1: S = s₀, β = w
  c_ℓ: S = c_{ℓ−1}.y, β = w, ℓ ∈ L ∖ {1}
  out ≔ a_2.y + c_2.y

model pair ≔ Pair
";

#[test]
fn two_uses_share_a_weight_and_keep_their_own_state() {
    let ir = ir(PAIR);
    let tensors: Vec<String> = ["moqui.math.Parameter", "moqui.math.Tensor"]
        .iter()
        .flat_map(|e| ir.entities.get(*e).map(|p| p.keys().cloned().collect::<Vec<_>>()).unwrap_or_default())
        .collect();
    assert!(!tensors.iter().any(|p| p.contains(".β")), "β is the composite's w, one record: {tensors:?}");
    let mut i = Inputs::default();
    i.tensors.insert("w".into(), scalar(0.5));
    i.tensors.insert("s₀".into(), scalar(0.0));
    for (o, v) in [("a", [4.0, 5.0]), ("c", [2.0, 2.0])] {
        i.tensors.insert(format!("{o}_1.v"), scalar(v[0]));
        i.tensors.insert(format!("{o}_2.v"), scalar(v[1]));
    }
    for e in engines() {
        let r = run(PAIR, e, "pair", &["a_1.y", "a_2.y", "c_1.y", "c_2.y", "out"], &i).unwrap();
        near(e, "a_1.y", &r.tensors["a_1.y"], &[2.0]);
        near(e, "a_2.y", &r.tensors["a_2.y"], &[3.5]);
        near(e, "c_1.y", &r.tensors["c_1.y"], &[1.0]);
        near(e, "c_2.y", &r.tensors["c_2.y"], &[1.5]);
        near(e, "out", &r.tensors["out"], &[5.0]);
    }
}
