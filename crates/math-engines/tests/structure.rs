//! The structure of a model, checked before the engine (Language.md 10, `E010`–`E018`; 11.5): every translation
//! passes it, each code on a model broken by hand, and random breakages of the corpus end in a result or a code,
//! never in a panic or a loop.

mod common;
use math_engines::check::structure;
use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use proptest::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

type Attrs = BTreeMap<String, String>;

const OPERAND: &str = "moqui.math.TransformationOperand";
const TRANSFORMATION: &str = "moqui.math.Transformation";

/// A model of the corpus, with the pure-Rust engine its method runs on here and the inputs it needs.
#[derive(Clone)]
struct Case {
    name: String,
    model: String,
    ir: MathIr,
    /// `None` for an engine of the worker: the structure is checked, nothing is run.
    engine: Option<&'static str>,
    inputs: Inputs,
}

fn defaults() -> HashMap<String, f64> {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    math_lang::vocab::seed::SeedVocabulary::load_from_component_dir(&component)
        .unwrap()
        .parameter_defaults()
}

/// The engines of MoquiConf.xml, with Clarabel for the corpus' `Simplex` (HiGHS is in the worker), as the oracles.
fn engine_of(method: &str) -> Option<&'static str> {
    match method {
        "MmsmDirect" => Some("MmsmFaer"),
        "MmsmSimplex" | "MmsmInteriorPoint" => Some("MmsmClarabel"),
        "MmsmOdeBdf" | "MmsmOdeRungeKutta" => Some("MmsmDiffsol"),
        "MmsmConstraintProgramming" => Some("MmsmPumpkin"),
        "MmsmQuasiNewton" | "MmsmNelderMead" => Some("MmsmArgmin"),
        _ => None,
    }
}

fn cases() -> &'static Vec<Case> {
    static CASES: OnceLock<Vec<Case>> = OnceLock::new();
    CASES.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/math");
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|n| n.ends_with(".math"))
            .collect();
        names.sort();
        let mut out = Vec::new();
        for name in names {
            let ir = common::ir_of(&common::corpus(&name));
            let models: Vec<String> = ir
                .entities
                .get("moqui.math.MathModel")
                .into_iter()
                .flat_map(|m| m.keys().cloned())
                .collect();
            for model in models {
                let method = ir.entities["moqui.math.MathModel"][&model]
                    .get("solvingMethodEnumId")
                    .cloned()
                    .unwrap_or_else(|| "MmsmDirect".to_string());
                let mut inputs = Inputs::default();
                if model == "matrix_product" {
                    inputs.tensors.insert(
                        "A".into(),
                        TensorData::new(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap(),
                    );
                }
                out.push(Case {
                    name: name.clone(),
                    model,
                    ir: ir.clone(),
                    engine: engine_of(&method),
                    inputs,
                });
            }
        }
        out
    })
}

/// What a run does with the IR, as `run#MathModel`: the view, the structure, then the engine.
fn run(case: &Case, ir: &MathIr) -> Result<(), MathError> {
    let view = ModelView::new(ir, Some(&case.model))?;
    structure(&view)?;
    let Some(engine) = case.engine else { return Ok(()) };
    let req = PlanRequest {
        model_id: Some(case.model.clone()),
        outputs: Vec::new(),
        defaults: defaults(),
        ..Default::default()
    };
    let mut plan = ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .expect("registered")
        .compile(ir, &req)?;
    plan.execute(&case.inputs, &RunBudget::new(1, 1 << 28)).map(drop)
}

/// [`run`] in a thread of its own: a panic or a run over a second is the test's failure, not its crash.
fn guarded(case: &Case, ir: MathIr) -> Result<Result<(), MathError>, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    let c = case.clone();
    let handle = std::thread::spawn(move || {
        let _ = tx.send(run(&c, &ir));
    });
    match rx.recv_timeout(Duration::from_secs(1)) {
        Ok(r) => Ok(r),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err("oltre 1 s".to_string()),
        Err(_) => Err(format!(
            "panic: {:?}",
            handle.join().err().and_then(|p| p.downcast_ref::<String>().cloned())
        )),
    }
}

fn case(model: &str) -> Case {
    cases()
        .iter()
        .find(|c| c.model == model)
        .unwrap_or_else(|| panic!("{model} is not in the corpus"))
        .clone()
}

fn err_of(case: &Case, ir: MathIr) -> MathError {
    match guarded(case, ir).unwrap() {
        Ok(()) => panic!("{}: no error", case.model),
        Err(e) => e,
    }
}

fn operand_key(ir: &MathIr, transformation: &str, role: &str) -> String {
    ir.entities[OPERAND]
        .iter()
        .find(|(_, a)| {
            a.get("transformationId").map(String::as_str) == Some(transformation) && a["operandTypeEnumId"] == role
        })
        .map(|(k, _)| k.clone())
        .unwrap_or_else(|| panic!("{transformation} has no {role}"))
}

#[test]
fn every_model_of_the_corpus_passes_the_structure() {
    for c in cases() {
        let view = ModelView::new(&c.ir, Some(&c.model)).unwrap();
        structure(&view).unwrap_or_else(|e| panic!("{} {}: {e}", c.name, c.model));
    }
}

#[test]
fn each_code_on_a_model_broken_by_hand() {
    let mp = case("matrix_product");
    assert!(
        guarded(&mp, mp.ir.clone()).unwrap().is_ok(),
        "matrix_product as translated"
    );
    let c = "MatrixAlgebra_C";

    // E010: the right operand taken out
    let mut ir = mp.ir.clone();
    let right = operand_key(&ir, c, "TotRightMatrix");
    ir.entities.get_mut(OPERAND).unwrap().remove(&right);
    let e = err_of(&mp, ir);
    assert_eq!(
        (e.code, e.message.as_str()),
        (
            Some("E010"),
            "Transformation MatrixAlgebra_C (TtMatrixProduct): the role TotRight… is missing"
        )
    );

    // E011: an operand pointing at a matrix that is not there
    let mut ir = mp.ir.clone();
    ir.entities
        .get_mut(OPERAND)
        .unwrap()
        .get_mut(&right)
        .unwrap()
        .insert("operandMatrixId".into(), "X".into());
    let e = err_of(&mp, ir);
    assert_eq!(e.code, Some("E011"));
    assert!(
        e.message.starts_with("TransformationOperand MatrixAlgebra_C/")
            && e.message.ends_with(": the Matrix X does not exist"),
        "{}",
        e.message
    );

    // E017: the left role twice, and a role the product does not have
    let mut ir = mp.ir.clone();
    ir.entities
        .get_mut(OPERAND)
        .unwrap()
        .get_mut(&right)
        .unwrap()
        .insert("operandTypeEnumId".into(), "TotLeft".into());
    assert_eq!(
        err_of(&mp, ir).message,
        "Transformation MatrixAlgebra_C (TtMatrixProduct): role TotLeft repeated"
    );
    let mut ir = mp.ir.clone();
    ir.entities
        .get_mut(OPERAND)
        .unwrap()
        .get_mut(&right)
        .unwrap()
        .insert("operandTypeEnumId".into(), "TotSingle".into());
    let e = err_of(&mp, ir);
    assert_eq!(
        (e.code, e.message.as_str()),
        (
            Some("E017"),
            "Transformation MatrixAlgebra_C (TtMatrixProduct): unknown role TotSingle for TtMatrixProduct"
        )
    );

    // E012: the product reads itself
    let mut ir = mp.ir.clone();
    let op = ir.entities.get_mut(OPERAND).unwrap().get_mut(&right).unwrap();
    op.remove("operandMatrixId");
    op.insert("operandTransformationId".into(), c.into());
    let e = err_of(&mp, ir);
    assert_eq!(
        (e.code, e.message.as_str()),
        (Some("E012"), "cycle: MatrixAlgebra_C → MatrixAlgebra_C")
    );

    // E013: an operation faer does not run
    let mut ir = mp.ir.clone();
    ir.entities
        .get_mut(TRANSFORMATION)
        .unwrap()
        .get_mut(c)
        .unwrap()
        .insert("transformationTypeEnumId".into(), "TtLessEqual".into());
    let e = err_of(&mp, ir);
    assert_eq!(e.code, Some("E013"), "{e}");
    assert!(
        e.message
            .starts_with("engine MmsmFaer does not run TtLessEqual (Transformation MatrixAlgebra_C"),
        "{}",
        e.message
    );

    // E014: A B with A in place of B, [2, 3]·[2, 3]
    let mut ir = mp.ir.clone();
    let a = ir.entities[OPERAND][&operand_key(&ir, c, "TotLeftMatrix")]["operandMatrixId"].clone();
    ir.entities
        .get_mut(OPERAND)
        .unwrap()
        .get_mut(&right)
        .unwrap()
        .insert("operandMatrixId".into(), a);
    let mut small = mp.clone();
    small.engine = Some("MmsmReference");
    let e = err_of(&small, ir);
    assert_eq!(e.code, Some("E014"), "{e}");
    assert!(
        e.message
            .starts_with("Transformation MatrixAlgebra_C (TtMatrixProduct): shapes"),
        "{}",
        e.message
    );

    // E014: ΣA with ReductionDim 0.5, which is no axis (it was axis 0)
    let mut ir = mp.ir.clone();
    ir.entities
        .get_mut(TRANSFORMATION)
        .unwrap()
        .get_mut(c)
        .unwrap()
        .insert("transformationTypeEnumId".into(), "TtTensorSum".into());
    let left = operand_key(&ir, c, "TotLeftMatrix");
    ir.entities
        .get_mut(OPERAND)
        .unwrap()
        .get_mut(&left)
        .unwrap()
        .insert("operandTypeEnumId".into(), "TotSingle".into());
    let half: Attrs = [
        ("parameterId", "Half"),
        ("parameterDefId", "ReductionDim"),
        ("numericValue", "0.5"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect();
    ir.insert_record("moqui.math.Parameter", "Half", half);
    let op = ir.entities.get_mut(OPERAND).unwrap().get_mut(&right).unwrap();
    op.remove("operandMatrixId");
    op.insert("operandTypeEnumId".into(), "TotParameter".into());
    op.insert("operandParameterId".into(), "Half".into());
    let e = err_of(&small, ir);
    assert_eq!(
        (e.code, e.message.as_str()),
        (
            Some("E014"),
            "Transformation MatrixAlgebra_C (TtTensorSum): ReductionDim 0.5 is not an axis of an operand of rank 2"
        )
    );

    // E015: A not given
    let mut bare = mp.clone();
    bare.inputs = Inputs::default();
    assert_eq!(err_of(&bare, mp.ir.clone()).code, Some("E015"));
}

#[test]
fn a_cycle_through_a_computed_record_is_e012_with_its_path() {
    // C ≔ A B, then B read as the record C computes: the product reads its own result
    let mp = case("matrix_product");
    let mut ir = mp.ir.clone();
    let result = ir.entities[TRANSFORMATION]["MatrixAlgebra_C"]["resultMatrixId"].clone();
    let right = operand_key(&ir, "MatrixAlgebra_C", "TotRightMatrix");
    ir.entities
        .get_mut(OPERAND)
        .unwrap()
        .get_mut(&right)
        .unwrap()
        .insert("operandMatrixId".into(), result);
    let e = err_of(&mp, ir);
    assert_eq!(
        (e.code, e.message.as_str()),
        (Some("E012"), "cycle: MatrixAlgebra_C → MatrixAlgebra_C")
    );
}

#[test]
fn a_record_computed_by_two_transformations_is_e018() {
    // a second transformation, a sum, writing the matrix C ≔ A B writes
    let mp = case("matrix_product");
    let mut ir = mp.ir.clone();
    let mut other = ir.entities[TRANSFORMATION]["MatrixAlgebra_C"].clone();
    let result = other["resultMatrixId"].clone();
    other.insert("transformationId".into(), "MatrixAlgebra_D".into());
    other.insert("transformationTypeEnumId".into(), "TtTensorAdd".into());
    ir.insert_record(TRANSFORMATION, "MatrixAlgebra_D", other);
    let e = err_of(&mp, ir);
    assert_eq!(
        (e.code, e.message.as_str(), e.record.as_deref()),
        (
            Some("E018"),
            format!("Matrix {result} is computed by 2 transformations: MatrixAlgebra_C, MatrixAlgebra_D").as_str(),
            Some("MatrixAlgebra_C")
        )
    );
}

/// The operations a mutation gives a transformation: the table's, one of each kind.
const TYPES: [&str; 14] = [
    "TtTensorAdd",
    "TtTensorMul",
    "TtMatrixProduct",
    "TtVectorDot",
    "TtLessEqual",
    "TtAnd",
    "TtTensorNeg",
    "TtMinimize",
    "TtTensorPow",
    "TtTensorSum",
    "TtTensorElement",
    "TtAffine",
    "TtSobel",
    "TtCumulative",
];

/// One breakage of a model (Language.md 11.5): an operand taken out, a type changed, an operand pointing at
/// nothing, or a cycle.
fn mutate(ir: &mut MathIr, kind: u8, a: usize, b: usize) {
    let operands: Vec<String> = ir
        .entities
        .get(OPERAND)
        .into_iter()
        .flat_map(|m| m.keys().cloned())
        .collect();
    let transformations: Vec<String> = ir
        .entities
        .get(TRANSFORMATION)
        .into_iter()
        .flat_map(|m| m.keys().cloned())
        .collect();
    if operands.is_empty() || transformations.is_empty() {
        return;
    }
    let op = operands[a % operands.len()].clone();
    match kind {
        0 => {
            ir.entities.get_mut(OPERAND).unwrap().remove(&op);
        }
        1 => {
            let t = &transformations[a % transformations.len()];
            ir.entities
                .get_mut(TRANSFORMATION)
                .unwrap()
                .get_mut(t)
                .unwrap()
                .insert("transformationTypeEnumId".into(), TYPES[b % TYPES.len()].into());
        }
        2 => {
            let attrs: &mut Attrs = ir.entities.get_mut(OPERAND).unwrap().get_mut(&op).unwrap();
            let field = attrs
                .keys()
                .find(|k| k.starts_with("operand") && k.ends_with("Id") && *k != "operandEnumId")
                .cloned();
            if let Some(f) = field {
                attrs.insert(f, "Nowhere".into());
            }
        }
        _ => {
            // the operand of `t` now reads a transformation that reads `t`, or `t` itself
            let t = ir.entities[OPERAND][&op]
                .get("transformationId")
                .cloned()
                .unwrap_or_default();
            let readers: Vec<String> = ir.entities[OPERAND]
                .values()
                .filter(|o| o.get("operandTransformationId") == Some(&t))
                .filter_map(|o| o.get("transformationId").cloned())
                .collect();
            let target = if readers.is_empty() {
                t.clone()
            } else {
                readers[b % readers.len()].clone()
            };
            let attrs: &mut Attrs = ir.entities.get_mut(OPERAND).unwrap().get_mut(&op).unwrap();
            attrs.retain(|k, _| !(k.starts_with("operand") && k.ends_with("Id") && k != "operandTypeEnumId"));
            attrs.insert("operandTransformationId".into(), target);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1024, failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn a_broken_model_ends_in_a_result_or_a_code(which in any::<usize>(), kind in 0u8..4, a in any::<usize>(), b in any::<usize>()) {
        let all = cases();
        let c = &all[which % all.len()];
        let mut ir = c.ir.clone();
        mutate(&mut ir, kind, a, b);
        match guarded(c, ir) {
            Err(why) => prop_assert!(false, "{} {} (mutation {kind}, {a}, {b}): {why}", c.name, c.model),
            Ok(Ok(())) => {}
            Ok(Err(e)) => prop_assert!(e.code.is_some(), "{} {} (mutation {kind}, {a}, {b}): error without a code: {e}", c.name, c.model),
        }
    }
}
