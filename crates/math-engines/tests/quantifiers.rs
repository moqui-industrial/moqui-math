//! B1 (Language.md 8.18): ∀, ∃, ∃! over finite sets, computed as booleans by every engine. Expected by hand:
//! - A = {1, 2, 3, 4}, B = {3, 4, 5}: ∀ x ∈ A: x > 0 true; ∃ x ∈ A: x mod 2 = 0 true; ∃! x ∈ A: x = 3 true;
//!   ∃! x ∈ A: x > 2 false (3 and 4); ∀ x ∈ A: x ∈ B false; ∃ x ∈ A: x ∈ B true; ∃ x ∈ A: x ∉ B true (1);
//! - over ∅: ∀ true, ∃ false, ∃! false, whatever the body (1/x is never computed);
//! - v = (1, 2, 3, 4) over A: ∀ a ∈ A: v_a > 0 true, ∃ a ∈ A: v_a > 3 true (4), ∀ a ∈ A: v_a > 1 false;
//! - nested: ∀ x ∈ A: ∃ y ∈ A: x + y = 5 true (4, 3, 2, 1); ∃ x ∈ A: ∀ y ∈ A: x ≥ y true (4); ∀ x ∈ A: ∀ y ∈ A: x = y false;
//! - B0.2, the domain is the set's: over C = {1, 2}, ∀ x ∈ C: 1/x > 0 and ∃ x ∈ C: log(x) = 0 are true; 0 is not in C;
//!   Σ_{x∈C} 1/x = 1 + 1/2 = 3/2, Σ over ∅ is 0, Σ_{x∈A} 𝟙(x ∈ B) = |{3, 4}| = 2.
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const LAWS: &[(&str, &str, bool)] = &[
    ("allPositive", "∀ x ∈ A: x > 0", true),
    ("hasEven", "∃ x ∈ A: x mod 2 = 0", true),
    ("oneThree", "∃! x ∈ A: x = 3", true),
    ("oneBig", "∃! x ∈ A: x > 2", false),
    ("allInB", "∀ x ∈ A: x ∈ B", false),
    ("someInB", "∃ x ∈ A: x ∈ B", true),
    ("someOut", "∃ x ∈ A: x ∉ B", true),
    ("emptyAll", "∀ x ∈ E: 1 / x > 0", true),
    ("emptySome", "∃ x ∈ E: x > 0", false),
    ("emptyOne", "∃! x ∈ E: x > 0", false),
    ("dataAll", "∀ a ∈ A: v_a > 0", true),
    ("dataSome", "∃ a ∈ A: v_a > 3", true),
    ("dataNot", "∀ a ∈ A: v_a > 1", false),
    ("pairs", "∀ x ∈ A: ∃ y ∈ A: x + y = 5", true),
    ("largest", "∃ x ∈ A: ∀ y ∈ A: x ≥ y", true),
    ("allEqual", "∀ x ∈ A: ∀ y ∈ A: x = y", false),
    ("reciprocal", "∀ x ∈ C: 1 / x > 0", true),
    ("logZero", "∃ x ∈ C: log(x) = 0", true),
    ("harmonic", "Σ_{x ∈ C} 1 / x = 3 / 2", true),
    ("emptySum", "Σ_{x ∈ E} 1 / x = 0", true),
    ("inside", "Σ_{x ∈ A} 𝟙(x ∈ B) = 2", true),
];

fn text(laws: &[(&str, &str, bool)]) -> String {
    let lines: String = laws.iter().map(|(n, law, _)| format!("  {n} ≔ {law}\n")).collect();
    format!(
        "definition Laws : LinearAlgebra\n  let A = {{1, 2, 3, 4}}\n  let B = {{3, 4, 5}}\n  let C = {{1, 2}}\n  let E = ∅\n  \
         let v ∈ ℝ^A\n{lines}\nmodel laws ≔ Laws solved by Direct\n"
    )
}

fn run(engine: &str, ir: &MathIr) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest { defaults: seed.parameter_defaults(), choices: seed.parameter_choices(), ..Default::default() };
    let mut inputs = Inputs::default();
    inputs.tensors.insert("v".into(), TensorData::new(vec![4], vec![1., 2., 3., 4.]).unwrap());
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap_or_else(|| panic!("engine {engine}"))
        .compile(ir, &request)
        .and_then(|mut plan| plan.execute(&inputs, &RunBudget::new(60, 1 << 30)))
}

const ENGINES: [&str; 3] = ["MmsmReference", "MmsmFaer", "MmsmCandle"];

#[test]
fn quantifiers_over_finite_sets_give_the_values_of_the_paper_on_every_engine() {
    // each law alone first, so that a failure names its law; then all of them in one definition
    for law in LAWS {
        let ir = ir_of(&text(std::slice::from_ref(law)));
        for engine in ENGINES {
            let out = std::panic::catch_unwind(|| run(engine, &ir))
                .unwrap_or_else(|_| panic!("{engine} panicked on {}", law.1))
                .unwrap_or_else(|e| panic!("{engine}: {}: {}", law.1, e.message));
            let got = out.tensors.get(law.0).unwrap_or_else(|| panic!("{engine}: no {}", law.0)).data.clone();
            assert_eq!(got, vec![if law.2 { 1.0 } else { 0.0 }], "{engine}: {}", law.1);
        }
    }
    let ir = ir_of(&text(LAWS));
    for engine in ENGINES {
        let out = run(engine, &ir).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        for (name, law, expected) in LAWS {
            assert_eq!(out.tensors[*name].data, vec![if *expected { 1.0 } else { 0.0 }], "{engine}: {law}, all together");
        }
    }
}
