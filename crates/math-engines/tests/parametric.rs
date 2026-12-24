//! A definition whose setting reads a scalar declared without value (`let e ∈ ℝ`, `LN(X; eps = e)`) is complete in
//! its records and takes the value at the run (Language.md 8.4): from the caller's inputs or from the where of the
//! model, on each engine, against the layer norm computed by hand.

mod common;

use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const NORM: &str = "definition Norm : DeepLearningModel
  let B, T, D be sets
  let X ∈ ℝ^{B×T×D}
  let g, b ∈ ℝ^D
  let e ∈ ℝ

  Y ≔ LN(X; γ = g, β = b, eps = e)

model given ≔ Norm

model fixed ≔ Norm
  where e = 0.5
";

fn component() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run(engine: &str, model: &str, inputs: &Inputs) -> Result<Outputs, MathError> {
    let ir = ir_of(NORM);
    let view = math_engines::model::ModelView::new(&ir, Some(model))?;
    math_engines::check::structure(&view)?;
    let seed = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let request = PlanRequest {
        model_id: Some(model.into()),
        outputs: vec!["Y".into()],
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    let provider = registry.get(engine).unwrap_or_else(|| panic!("engine {engine}"));
    provider.compile(&ir, &request)?.execute(inputs, &RunBudget::new(60, 1 << 28))
}

fn array(shape: &[usize], data: &[f64]) -> TensorData {
    TensorData {
        shape: shape.to_vec(),
        data: data.to_vec(),
        imaginary: None,
    }
}

/// One row of three, x = (1, 2, 3), γ = (1, 2, 1), β = (0, 0, 1).
fn inputs(e: Option<f64>) -> Inputs {
    let mut i = Inputs::default();
    i.sets.insert("B".into(), vec!["b1".into()]);
    i.sets.insert("T".into(), vec!["t1".into()]);
    i.sets.insert("D".into(), vec!["d1".into(), "d2".into(), "d3".into()]);
    i.tensors.insert("X".into(), array(&[1, 1, 3], &[1.0, 2.0, 3.0]));
    i.tensors.insert("g".into(), array(&[3], &[1.0, 2.0, 1.0]));
    i.tensors.insert("b".into(), array(&[3], &[0.0, 0.0, 1.0]));
    if let Some(e) = e {
        i.tensors.insert("e".into(), array(&[], &[e]));
    }
    i
}

/// By hand: mean 2, variance 2/3, so Y = γ (x − 2) / √(2/3 + ε) + β.
fn by_hand(e: f64) -> Vec<f64> {
    let s = (2.0 / 3.0 + e).sqrt();
    vec![-1.0 / s, 0.0, 1.0 / s + 1.0]
}

fn engines() -> Vec<&'static str> {
    let mut e = vec!["MmsmReference"];
    if cfg!(feature = "candle") {
        e.push("MmsmCandle");
    }
    e
}

fn assert_close(engine: &str, got: &TensorData, want: &[f64]) {
    assert_eq!(got.shape, vec![1, 1, 3], "{engine}: shape");
    assert_eq!(got.data.len(), want.len(), "{engine}: length");
    for (g, w) in got.data.iter().zip(want) {
        assert!(g.is_finite() && (g - w).abs() <= 1e-12, "{engine}: {:?} against {want:?}", got.data);
    }
}

#[test]
fn the_definition_is_stored_with_the_setting_naming_its_scalar() {
    let ir = ir_of(NORM);
    let params = &ir.entities["moqui.math.Parameter"];
    let role = params
        .values()
        .find(|p| p.get("parameterDefId").map(String::as_str) == Some("LayerNormEpsilon"))
        .expect("the eps of LN");
    assert_eq!(role.get("symbolicValue").map(String::as_str), Some("e"));
    assert!(!role.contains_key("numericValue"), "no number: the run gives it");
    assert!(ir.entities.contains_key("moqui.math.MathModelData"), "owned links: readable from the database");
}

#[test]
fn eps_comes_from_the_inputs() {
    for engine in engines() {
        for e in [1e-5, 0.25] {
            let out = run(engine, "given", &inputs(Some(e))).unwrap_or_else(|x| panic!("{engine}: {}", x.message));
            assert_close(engine, &out.tensors["Y"], &by_hand(e));
        }
    }
}

#[test]
fn eps_comes_from_the_where_of_the_model() {
    for engine in engines() {
        let out = run(engine, "fixed", &inputs(None)).unwrap_or_else(|x| panic!("{engine}: {}", x.message));
        assert_close(engine, &out.tensors["Y"], &by_hand(0.5));
    }
}

#[test]
fn eps_without_value_at_the_run_is_refused() {
    for engine in engines() {
        let err = run(engine, "given", &inputs(None)).err().unwrap_or_else(|| panic!("{engine}: ran without e"));
        assert_eq!(err.code.as_deref(), Some("E015"), "{engine}: {}", err.message);
    }
}

fn block(name: &str) -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/transformers/blocks");
    std::fs::read_to_string(dir.join(format!("{name}.math"))).unwrap()
}

fn run_text(engine: &str, src: &str, model: &str, inputs: &Inputs) -> Outputs {
    let ir = ir_of(src);
    let view = math_engines::model::ModelView::new(&ir, Some(model)).unwrap();
    math_engines::check::structure(&view).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
    let seed = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let request = PlanRequest {
        model_id: Some(model.into()),
        outputs: vec!["Y".into()],
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    registry
        .get(engine)
        .unwrap()
        .compile(&ir, &request)
        .and_then(|mut p| p.execute(inputs, &RunBudget::new(60, 1 << 28)))
        .unwrap_or_else(|e| panic!("{engine}: {}", e.message))
}

/// Numbers no two alike, small enough for any layer.
fn data(shape: &[usize], seed: usize) -> TensorData {
    let n: usize = shape.iter().product();
    array(shape, &(0..n).map(|k| (((k + seed) * 37 % 23) as f64 - 11.0) / 16.0).collect::<Vec<_>>())
}

fn members(i: &mut Inputs, set: &str, n: usize) {
    i.sets.insert(set.into(), (1..=n).map(|k| format!("{set}{k}")).collect());
}

/// A block of the proof run on its own with its scalar given at the run, against the same block with the scalar a
/// number of the definition, the form the proof checked against Hugging Face.
fn same_as_with_the_number(name: &str, scalar: &str, value: f64, inputs: &Inputs) {
    let text = block(name);
    let given = format!("{text}\nmodel run ≔ {name}\n");
    let declared = format!("let {scalar} ∈ ℝ");
    assert!(text.contains(&declared), "{name} declares {scalar}");
    let numbered = format!("{}\nmodel run ≔ {name}\n", text.replace(&declared, &format!("let {scalar} = {value}")));
    let mut with_value = inputs.clone();
    with_value.tensors.insert(scalar.into(), array(&[], &[value]));
    for engine in engines() {
        let a = &run_text(engine, &given, "run", &with_value).tensors["Y"];
        let b = &run_text(engine, &numbered, "run", inputs).tensors["Y"];
        assert_eq!(a.shape, b.shape, "{engine} {name}: shape");
        assert!(!a.data.is_empty() && a.data.len() == b.data.len(), "{engine} {name}: length");
        for (x, y) in a.data.iter().zip(&b.data) {
            assert!(x.is_finite() && x == y, "{engine} {name}: {x} against {y}");
        }
    }
}

#[test]
fn the_blocks_of_the_proof_run_on_their_own_with_their_settings_given_at_the_run() {
    let mut common = Inputs::default();
    members(&mut common, "B", 1);
    members(&mut common, "T", 3);
    members(&mut common, "D", 4);
    common.tensors.insert("X".into(), data(&[1, 3, 4], 1));
    let mut heads = common.clone();
    heads.tensors.insert("M".into(), array(&[3, 3], &[0.0; 9]));
    for (k, w) in ["Wq", "Wk", "Wv", "Wo"].iter().enumerate() {
        heads.tensors.insert(w.to_string(), data(&[4, 4], 3 + k));
    }
    for (k, b) in ["bq", "bk", "bv", "bo"].iter().enumerate() {
        heads.tensors.insert(b.to_string(), data(&[4], 7 + k));
    }
    let mut feed = common;
    members(&mut feed, "F", 5);
    feed.tensors.insert("U".into(), data(&[4, 5], 11));
    feed.tensors.insert("c".into(), data(&[5], 12));
    feed.tensors.insert("V".into(), data(&[5, 4], 13));
    feed.tensors.insert("d".into(), data(&[4], 14));
    same_as_with_the_number("Heads", "H", 2.0, &heads);
    same_as_with_the_number("Feed", "mode", 0.0, &feed);
    same_as_with_the_number("Feed", "mode", 1.0, &feed);
}
