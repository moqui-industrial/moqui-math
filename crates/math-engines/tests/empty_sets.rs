//! B1 (Language.md 8.18, B0.1): the empty set is declared, not missing. An array over it has an axis of size 0, and
//! every engine gives what every book gives: the product of a 3 × 0 by a 0 × 4 is the zero matrix 0₃ₓ₄, a sum over ∅
//! is 0 (a product over ∅, 1, comes with B5, the products indexed by a set). A set given with no members by the run is the same empty set; a set given nothing
//! is not empty, it is missing (E001).
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

fn text(set: &str) -> String {
    format!(
        "definition Empty : LinearAlgebra\n  {set}\n  let A ∈ ℝ^{{3×J}}\n  let B ∈ ℝ^{{J×4}}\n  let v ∈ ℝ^J\n  C ≔ A B\n  \
         s ≔ Σ_{{j∈J}} v_j\n\nmodel nothing ≔ Empty solved by Direct\n"
    )
}

fn run(engine: &str, ir: &MathIr, members: Option<Vec<String>>) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest { defaults: seed.parameter_defaults(), choices: seed.parameter_choices(), ..Default::default() };
    let mut inputs = Inputs::default();
    if let Some(m) = members {
        inputs.sets.insert("J".into(), m);
    }
    inputs.tensors.insert("A".into(), TensorData::new(vec![3, 0], vec![]).unwrap());
    inputs.tensors.insert("B".into(), TensorData::new(vec![0, 4], vec![]).unwrap());
    inputs.tensors.insert("v".into(), TensorData::new(vec![0], vec![]).unwrap());
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap_or_else(|| panic!("engine {engine}"))
        .compile(ir, &request)
        .and_then(|mut plan| plan.execute(&inputs, &RunBudget::new(60, 1 << 30)))
}

const ENGINES: [&str; 3] = ["MmsmReference", "MmsmFaer", "MmsmCandle"];

fn check(engine: &str, out: &Outputs) {
    let c = out.tensors.get("C").unwrap_or_else(|| panic!("{engine}: no C in {:?}", out.tensors.keys()));
    assert_eq!(c.shape, vec![3, 4], "{engine}: the shape of A B");
    assert!(c.data.iter().all(|x| *x == 0.0) && c.data.len() == 12, "{engine}: A B is 0₃ₓ₄, {:?}", c.data);
    assert_eq!(out.tensors["s"].data, vec![0.0], "{engine}: a sum over ∅");
}

#[test]
fn a_set_declared_empty_gives_zero_sizes_on_every_engine() {
    for set in ["let J = ∅", "let J = {}"] {
        let ir = ir_of(&text(set));
        for engine in ENGINES {
            let out = run(engine, &ir, None).unwrap_or_else(|e| panic!("{set} on {engine}: {}", e.message));
            check(engine, &out);
        }
    }
}

#[test]
fn a_set_given_no_members_by_the_run_is_empty_and_a_set_given_nothing_is_missing() {
    let ir = ir_of(&text("let J be a set"));
    for engine in ENGINES {
        let out = run(engine, &ir, Some(vec![])).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        check(engine, &out);
        let missing = run(engine, &ir, None).expect_err("J without members");
        assert_eq!(missing.code, Some("E001"), "{engine}: {}", missing.message);
    }
}
