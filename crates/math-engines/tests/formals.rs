//! Operations as inputs of a definition (Language.md 11.13): a component leaves `F : ℝ^X → ℝ^X` open, each use binds
//! it, and after the expansion the run sees ordinary formulas. The values are worked by hand: x = (1, 2) and
//! W = diag(2, 3) give F(x) = (2, 6) and y = x + F(x) = (3, 8); W the identity gives (2, 4).

mod common;

use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathProvider, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const RESIDUAL: &str = "definition Residual \"x + F(x)\" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X
  F : ℝ^X → ℝ^X
  y ≔ x + F(x)

definition Linear \"W x\" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X, W ∈ ℝ^{X×X}
  y ≔ W x
";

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

fn run(src: &str, engine: &str, model: &str, outputs: &[&str], inputs: &Inputs) -> Result<Outputs, MathError> {
    run_ir(&unchecked(src), engine, model, outputs, inputs)
}

fn run_ir(ir: &math_ir::MathIr, engine: &str, model: &str, outputs: &[&str], inputs: &Inputs) -> Result<Outputs, MathError> {
    let ir = ir.clone();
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

/// The records of `src`, without the check of every model that `ir_of` makes: `run` checks the one it runs.
fn unchecked(src: &str) -> math_ir::MathIr {
    let vocab = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let t = math_lang::translate(src, "test.math", &vocab, &math_lang::Options::default())
        .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
    math_ir::MathIr::from_seed_xml(&t.xml).expect("seed xml")
}

fn array(shape: &[usize], data: &[f64]) -> TensorData {
    TensorData {
        shape: shape.to_vec(),
        data: data.to_vec(),
        imaginary: None,
    }
}

/// X = {x1, x2}, the vector `a` = (1, 2) and the matrix `m`.
fn inputs(vector: &str, matrix: &str, m: [f64; 4]) -> Inputs {
    let mut i = Inputs::default();
    i.sets.insert("X".into(), vec!["x1".into(), "x2".into()]);
    i.tensors.insert(vector.into(), array(&[2], &[1.0, 2.0]));
    i.tensors.insert(matrix.into(), array(&[2, 2], &m));
    i
}

const DIAG: [f64; 4] = [2.0, 0.0, 0.0, 3.0];
const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 1.0];

fn assert_values(engine: &str, got: &TensorData, want: &[f64]) {
    assert_eq!(got.data.len(), want.len(), "{engine}: {:?} against {want:?}", got.data);
    for (g, w) in got.data.iter().zip(want) {
        assert!(g.is_finite() && (g - w).abs() <= 1e-12, "{engine}: {:?} against {want:?}", got.data);
    }
}

fn block(binding: &str, extra: &str) -> String {
    format!(
        "{RESIDUAL}
definition Block \"a residual layer\" : DeepLearningModel, Inference
  let X be a set
  let a ∈ ℝ^X, M ∈ ℝ^{{X×X}}
{extra}  {binding}
  out ≔ r.y
model b ≔ Block
"
    )
}

#[test]
fn a_definition_bound_to_the_formal_gives_the_values_by_hand() {
    let src = block("uses Residual(Linear) as r\n  r: x = a, F.W = M", "");
    for engine in engines() {
        let out = run(&src, engine, "b", &["out", "r.F.y"], &inputs("a", "M", DIAG)).unwrap();
        assert_values(engine, &out.tensors["r.F.y"], &[2.0, 6.0]);
        assert_values(engine, &out.tensors["out"], &[3.0, 8.0]);
        let out = run(&src, engine, "b", &["out"], &inputs("a", "M", IDENTITY)).unwrap();
        assert_values(engine, &out.tensors["out"], &[2.0, 4.0]);
    }
}

#[test]
fn the_long_binding_is_the_shorthand() {
    let short = block("uses Residual(Linear) as r\n  r: x = a, F.W = M", "");
    let long = block("uses Residual as r\n  r: x = a, F = Linear, F.W = M", "");
    let ports = block("uses Residual as r\n  r: x = a, F = Linear(x ↦ y), F.W = M", "");
    let records = |s: &str| common::ir_of(s).to_seed_xml();
    assert_eq!(records(&short), records(&long));
    assert_eq!(records(&short), records(&ports));
}

#[test]
fn an_operation_of_the_language_and_a_function_of_the_composite_bind_the_formal() {
    let tanh = block("uses Residual(tanh) as r\n  r: x = a", "");
    let rule = block("uses Residual(g) as r\n  r: x = a", "  let z ∈ ℝ^X\n  g(z) ≔ M z\n");
    for engine in engines() {
        let out = run(&tanh, engine, "b", &["out"], &inputs("a", "M", DIAG)).unwrap();
        assert_values(engine, &out.tensors["out"], &[1.0 + 1f64.tanh(), 2.0 + 2f64.tanh()]);
        let out = run(&rule, engine, "b", &["out"], &inputs("a", "M", DIAG)).unwrap();
        assert_values(engine, &out.tensors["out"], &[3.0, 8.0]);
    }
}

#[test]
fn a_name_of_the_operation_never_meets_one_of_the_composite() {
    // `x` is the input of Linear, of Residual and of the composite: each is renamed by its occurrence
    let src = format!(
        "{RESIDUAL}
definition Block : DeepLearningModel, Inference
  let X be a set
  let x ∈ ℝ^X, W ∈ ℝ^{{X×X}}
  uses Residual(Linear) as r
  r: x = x, F.W = W
  out ≔ r.y
model b ≔ Block
"
    );
    for engine in engines() {
        let out = run(&src, engine, "b", &["out"], &inputs("x", "W", DIAG)).unwrap();
        assert_values(engine, &out.tensors["out"], &[3.0, 8.0]);
    }
}

const TWICE: &str = "definition Twice \"F(2) + F(3)\" : DeepLearningModel
  F : ℝ → ℝ
  y ≔ F(2) + F(3)

definition Scale \"w s\" : DeepLearningModel
  let s, w ∈ ℝ
  v ≔ w s
";

#[test]
fn an_operation_applied_twice_reads_one_weight() {
    // the weight left unbound is one input `r.F.w` for both copies `r.F_1` and `r.F_2`
    let src = format!(
        "{TWICE}
definition Both : DeepLearningModel, Inference
  uses Twice as r
  r: F = Scale(s ↦ v)
  out ≔ r.y
model m ≔ Both
"
    );
    let xml = common::ir_of(&src).to_seed_xml();
    assert_eq!(xml.matches("parameterAlias=\"r.F.w\"").count(), 1, "one declaration of the shared weight:\n{xml}");
    assert_eq!(xml.matches("operandParameterId=\"Both_r.F.w\"").count(), 2, "read by both copies:\n{xml}");
    assert!(xml.contains("symbol=\"r.F_1.v\"") && xml.contains("symbol=\"r.F_2.v\""), "{xml}");
    let mut i = Inputs::default();
    i.tensors.insert("r.F.w".into(), array(&[], &[1.5]));
    for engine in engines() {
        let out = run(&src, engine, "m", &["out"], &i).unwrap();
        assert_values(engine, &out.tensors["out"], &[7.5]);
    }
}

#[cfg(feature = "candle")]
#[test]
fn a_shared_weight_has_one_gradient_and_one_update() {
    // L = ½ (2w + 3w)²: dL/dw = 25 w = 25 at w = 1, the 10 and 15 of the two copies; one SGD step of 0.01 gives 0.75
    let src = format!(
        "{TWICE}
definition Shared : DeepLearningModel, Training
  uses Twice as r
  r: F = Scale(s ↦ v), F.w = w
  min_{{w ∈ ℝ}} ½ (r.y)²
model m ≔ Shared solved by CandleTraining with EngineOptimizer = Sgd, EngineLearningRate = 0.01, EngineEpochs = 1
  starting from w = 1
"
    );
    let ir = ir_of(&src);
    let seed = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let request = PlanRequest {
        model_id: Some("m".into()),
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let out = math_engines::candle_provider::CandleProvider::default()
        .compile(&ir, &request)
        .unwrap()
        .execute(&Inputs::default(), &RunBudget::new(30, 1 << 24))
        .unwrap();
    let w = out.tensors["w"].data[0];
    assert!((w - 0.75).abs() <= 1e-12, "w after one step: {w}");
}

#[test]
fn a_definition_with_a_formal_alone_does_not_run() {
    let src = format!("{RESIDUAL}model r ≔ Residual\n");
    let mut i = Inputs::default();
    i.sets.insert("X".into(), vec!["x1".into(), "x2".into()]);
    i.tensors.insert("x".into(), array(&[2], &[1.0, 2.0]));
    for engine in engines() {
        let err = run(&src, engine, "r", &["y"], &i).err().unwrap_or_else(|| panic!("{engine}: ran"));
        assert!(err.to_string().contains("E015") && err.to_string().contains("`F`"), "{engine}: {err}");
    }
}

/// `src` translated with `components` read from the database (Language.md 11.11): each translated alone, and taken
/// back as the closure of its `MathModelDef`, as the server reads it after `persist=true`.
fn from_database(components: &[(&str, &str)], src: &str) -> math_ir::MathIr {
    let vocab = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let stored = components
        .iter()
        .map(|(name, text)| {
            let t = math_lang::translate(text, &format!("{name}.math"), &vocab, &math_lang::Options::default()).unwrap();
            let ir = math_ir::MathIr::from_seed_xml(&t.xml).unwrap();
            let closure = math_ir::closure::definition_closure(name, &ir).unwrap().expect("the definition");
            math_lang::StoredDefinition {
                def: name.to_string(),
                records: closure.entities.into_iter().flat_map(|(e, m)| m.into_values().map(move |a| (e.clone(), a))).collect(),
            }
        })
        .collect();
    let opts = math_lang::Options { stored, ..Default::default() };
    let t = math_lang::translate(src, "test.math", &vocab, &opts)
        .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
    math_ir::MathIr::from_seed_xml(&t.xml).expect("seed xml")
}

const LINEAR: &str = "definition Linear \"W x\" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X, W ∈ ℝ^{X×X}
  y ≔ W x
";

#[test]
fn a_component_with_a_formal_from_the_database_gives_the_values_by_hand() {
    let residual = RESIDUAL.split("definition Linear").next().unwrap();
    let block = "definition Block : DeepLearningModel, Inference
  let X be a set
  let a ∈ ℝ^X, M ∈ ℝ^{X×X}
  uses Residual(Linear) as r
  r: x = a, F.W = M
  out ≔ r.y
model b ≔ Block
";
    let ir = from_database(&[("Residual", residual), ("Linear", LINEAR)], block);
    let tanh = from_database(&[("Residual", residual)], &block.replace("Residual(Linear)", "Residual(tanh)").replace(", F.W = M", ""));
    let twice = TWICE.split("definition Scale").next().unwrap();
    let scale = &TWICE[TWICE.find("definition Scale").unwrap()..];
    let both = from_database(&[("Twice", twice), ("Scale", scale)], "definition Both : DeepLearningModel, Inference\n  uses Twice as r\n  r: F = Scale(s ↦ v)\n  out ≔ r.y\nmodel m ≔ Both\n");
    let mut w = Inputs::default();
    w.tensors.insert("r.F.w".into(), array(&[], &[1.5]));
    for engine in engines() {
        let out = run_ir(&ir, engine, "b", &["out", "r.F.y"], &inputs("a", "M", DIAG)).unwrap();
        assert_values(engine, &out.tensors["r.F.y"], &[2.0, 6.0]);
        assert_values(engine, &out.tensors["out"], &[3.0, 8.0]);
        let out = run_ir(&ir, engine, "b", &["out"], &inputs("a", "M", IDENTITY)).unwrap();
        assert_values(engine, &out.tensors["out"], &[2.0, 4.0]);
        let out = run_ir(&tanh, engine, "b", &["out"], &inputs("a", "M", DIAG)).unwrap();
        assert_values(engine, &out.tensors["out"], &[1.0 + 1f64.tanh(), 2.0 + 2f64.tanh()]);
        let out = run_ir(&both, engine, "m", &["out"], &w).unwrap();
        assert_values(engine, &out.tensors["out"], &[7.5]);
    }
}

#[test]
fn the_categorical_form_gives_the_values_by_hand() {
    // R ≔ add ∘ (id × F) ∘ duplicate is x + F(x) (Language.md 11.14): the third form of MC04
    let diagram = block("uses Residual(Linear) as r\n  r: x = a, F.W = M", "")
        .replace("  y ≔ x + F(x)\n", "  R ≔ add ∘ (id × F) ∘ duplicate\n  y ≔ R(x)\n");
    assert!(diagram.contains("duplicate"), "{diagram}");
    for engine in engines() {
        let out = run(&diagram, engine, "b", &["out", "r.F.y"], &inputs("a", "M", DIAG)).unwrap();
        assert_values(engine, &out.tensors["r.F.y"], &[2.0, 6.0]);
        assert_values(engine, &out.tensors["out"], &[3.0, 8.0]);
        let out = run(&diagram, engine, "b", &["out"], &inputs("a", "M", IDENTITY)).unwrap();
        assert_values(engine, &out.tensors["out"], &[2.0, 4.0]);
    }
}

/// MC18: a diagram respects the source and the target of its arrows, in the order of application. `G ∘ F` with
/// F : ℝ² → ℝ³ (Wide) and G : ℝ³ → ℝ² (Narrow): a = (1, 2), A = [[1, 0], [0, 1], [1, 1]] gives F(a) = (1, 2, 3), and
/// B = [[1, 0, 1], [0, 1, 1]] gives G(F(a)) = (4, 5). `F ∘ G` applies G to a vector of two components where it
/// takes three, and is refused before anything runs.
const CHAIN: &str = "definition Chain \"G after F\" : DeepLearningModel
  let x ∈ ℝ^2
  F : ℝ^2 → ℝ^3
  G : ℝ^3 → ℝ^2
  R ≔ G ∘ F
  y ≔ R(x)

definition Wide \"W x\" : DeepLearningModel
  let x ∈ ℝ^2, W ∈ ℝ^{3×2}
  y ≔ W x

definition Narrow \"V x\" : DeepLearningModel
  let x ∈ ℝ^3, V ∈ ℝ^{2×3}
  y ≔ V x

definition Use : DeepLearningModel
  let a ∈ ℝ^2, A ∈ ℝ^{3×2}, B ∈ ℝ^{2×3}
  uses Chain(Wide, Narrow) as c
  c: x = a, F.W = A, G.V = B
  out ≔ c.y

model use ≔ Use solved by Direct
";

#[test]
fn a_diagram_respects_the_source_and_target_of_its_arrows() {
    let mut i = Inputs::default();
    i.tensors.insert("a".into(), array(&[2], &[1.0, 2.0]));
    i.tensors.insert("A".into(), array(&[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]));
    i.tensors.insert("B".into(), array(&[2, 3], &[1.0, 0.0, 1.0, 0.0, 1.0, 1.0]));
    for e in engines() {
        let out = run(CHAIN, e, "use", &["out"], &i).unwrap_or_else(|err| panic!("{e}: {err:?}"));
        assert_values(e, &out.tensors["out"], &[4.0, 5.0]);
    }
    let vocab = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let reversed = CHAIN.replace("R ≔ G ∘ F", "R ≔ F ∘ G");
    let refused = math_lang::translate(&reversed, "test.math", &vocab, &math_lang::Options::default()).err().expect("refused");
    assert!(refused.iter().any(|d| d.code.starts_with('M')), "{refused:?}");
}
