//! Language.md 8.3: an axis given by a scalar without value in the definition has the size the scalar has at the run,
//! from the where of the model as from the inputs. By hand: 2 · (1, 2, 3) = (2, 4, 6).
mod common;
use common::ir_of;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};

fn run(engine: &str, src: &str) -> Result<Outputs, MathError> {
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(src), &PlanRequest::default())
        .and_then(|mut p| p.execute(&Inputs::default(), &RunBudget::new(60, 1 << 30)))
}

fn text(where_: &str) -> String {
    format!(
        "definition Len : LinearAlgebra, Analysis\n  let n ∈ ℕ\n  let w ∈ ℝ^n\n  W ≔ 2 · w\n\nmodel len_m ≔ Len solved by Direct\n  where {where_}\n"
    )
}

#[test]
fn a_size_given_by_a_scalar_is_its_value_in_the_where() {
    for engine in ["MmsmReference", "MmsmFaer"] {
        let out = run(engine, &text("n = 3, w = (1, 2, 3)")).unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(out.tensors["W"].data, vec![2.0, 4.0, 6.0], "{engine}");
    }
}

#[test]
fn values_that_do_not_fit_the_size_of_the_scalar_are_refused() {
    let e = run("MmsmReference", &text("n = 2, w = (1, 2, 3)")).unwrap_err();
    assert!(e.code.is_some(), "{e}");
}
