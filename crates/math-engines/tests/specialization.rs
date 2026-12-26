//! A map chosen by its parameters, `Linear(W, b)(x)` (Language.md 11.18, NotationPlan N2): the curried form, the flat
//! form and the specialization give the same values, and the specialization binds the formal of a residual block.
//! By hand, with W = diag(2, 3), b = (1, −1), x = (1, 2): W x + b = (3, 5), x + W x + b = (4, 7), x + W x = (3, 8).

use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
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

fn near(engine: &str, name: &str, got: &TensorData, want: &[f64]) {
    assert_eq!(got.data.len(), want.len(), "{engine} {name}: {:?} against {want:?}", got.data);
    for (g, w) in got.data.iter().zip(want) {
        assert!(g.is_finite() && (g - w).abs() <= 1e-12, "{engine} {name}: {:?} against {want:?}", got.data);
    }
}

const LIN: &str = "definition Residual \"x + F(x)\" : LinearAlgebra
  let x ∈ ℝ^2
  F : ℝ^2 → ℝ^2
  y ≔ x + F(x)

definition Lin \"a map chosen by its parameters\" : LinearAlgebra
  let W, A ∈ ℝ^{2×2},  b, c, x, z ∈ ℝ^2
  Linear(A, c)(z) ≔ A z + c
  L ≔ Linear(W, b)
  g(z) ≔ W z
  curried ≔ Linear(W, b)(x)
  flat ≔ Linear(W, b, x)
  named ≔ L(x)
  r ≔ x + L(x)
  uses Residual as res, bare
  res: x = x, F = L
  bare: x = x, F = g
  viaUse ≔ res.y
  biasFree ≔ bare.y

model lin ≔ Lin
";

fn matrix(rows: usize, cols: usize, data: &[f64]) -> TensorData {
    TensorData {
        shape: vec![rows, cols],
        data: data.to_vec(),
        imaginary: None,
    }
}

#[test]
fn a_map_chosen_by_its_parameters_gives_the_values_by_hand() {
    let mut inputs = Inputs::default();
    inputs.tensors.insert("W".into(), matrix(2, 2, &[2.0, 0.0, 0.0, 3.0]));
    inputs.tensors.insert("b".into(), array(&[1.0, -1.0]));
    inputs.tensors.insert("x".into(), array(&[1.0, 2.0]));
    let names = ["curried", "flat", "named", "r", "viaUse", "biasFree"];
    for engine in engines() {
        let out = run(LIN, engine, "lin", &names, &inputs).unwrap_or_else(|e| panic!("{engine}: {e}"));
        for (name, want) in [
            ("curried", [3.0, 5.0]),
            ("flat", [3.0, 5.0]),
            ("named", [3.0, 5.0]),
            ("r", [4.0, 7.0]),
            ("viaUse", [4.0, 7.0]),
            ("biasFree", [3.0, 8.0]),
        ] {
            near(engine, name, out.tensors.get(name).unwrap_or_else(|| panic!("{engine}: no {name}")), &want);
        }
    }
}
