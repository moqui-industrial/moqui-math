//! Notation plan N5.1: `find … such that` (Language.md 8.5), a point where the relations hold, nothing to minimize.
//! Every expected value by hand: x + y = 3, x − y = 1 gives (2, 1); 2x + 3y = 12 with x ≥ 1 in 0..5 gives (3, 2),
//! the only one; a + b ≥ 1, b ≤ c, c = 0 in 𝔹 gives (1, 0, 0); x x = 4 in −5..5 gives 2 or −2.
mod common;
use common::ir_of;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

fn seed() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
}

fn answer(engine: &str, src: &str) -> Result<Outputs, MathError> {
    let req = PlanRequest {
        defaults: seed().parameter_defaults(),
        choices: seed().parameter_choices(),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(src), &req)
        .and_then(|mut p| p.execute(&Inputs::default(), &RunBudget::new(60, 1 << 30)))
}

fn one(out: &Outputs, name: &str) -> f64 {
    let v = &out.tensors.get(name).unwrap_or_else(|| panic!("no `{name}` in {:?}", out.tensors.keys())).data;
    assert_eq!(v.len(), 1);
    v[0]
}

fn near(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() <= 1e-7 * want.abs().max(1.0), "{what}: {got}, want {want}");
}

fn xml(src: &str) -> String {
    math_lang::translate(src, "t.math", &seed(), &math_lang::Options::default())
        .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")))
        .xml
}

fn diagnostics(src: &str) -> String {
    match math_lang::translate(src, "t.math", &seed(), &math_lang::Options::default()) {
        Ok(_) => String::new(),
        Err(d) => d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n"),
    }
}

const SYSTEM: &str = "definition Sys \"two equations\" : LinearProgram, Optimisation
  find x, y ∈ ℝ
  s.t.
    x + y = 3
    x − y = 1

model sys ≔ Sys solved by InteriorPoint
";

#[test]
fn the_record_keeps_find_and_has_no_expression() {
    let x = xml(SYSTEM);
    assert!(x.contains(r#"transformationId="Sys_objective" transformationTypeEnumId="TtFind"/>"#), "{x}");
    assert!(!x.contains("Sys_objective_Op_0"), "{x}");
    // the form with `such that` gives the same records
    let such = SYSTEM.replace("  find x, y ∈ ℝ\n  s.t.\n", "  find x, y ∈ ℝ such that\n");
    assert_eq!(xml(&such), x);
    // `find` stays a name where it is not this statement
    let named = "definition N : LinearAlgebra\n  let find ∈ ℝ\n  y ≔ 2 find\n";
    assert_eq!(diagnostics(named), "");
}

#[test]
fn a_linear_system_and_an_underdetermined_one() {
    let out = answer("MmsmClarabel", SYSTEM).unwrap();
    assert_eq!(out.status.as_deref(), Some("Solved"));
    near(one(&out, "x"), 2.0, "x");
    near(one(&out, "y"), 1.0, "y");
    assert!(!out.tensors.contains_key("objective"));
    assert!(out.messages.iter().any(|m| m.starts_with("Clarabel: 1 solve, 2 unknowns,")), "{:?}", out.messages);
    // one equation for two unknowns: one point where it holds, no promise of which
    let out = answer("MmsmClarabel", &SYSTEM.replace("    x − y = 1\n", "")).unwrap();
    assert_eq!(out.status.as_deref(), Some("Solved"));
    near(one(&out, "x") + one(&out, "y"), 3.0, "x + y");
    // two that contradict: proved to have none
    let out = answer("MmsmClarabel", &SYSTEM.replace("x − y = 1", "x + y = 4")).unwrap();
    assert_eq!(out.status.as_deref(), Some("Infeasible"));
    assert!(out.tensors.is_empty());
}

#[test]
fn integers_and_booleans_as_a_satisfaction_problem() {
    let ints = "definition I : LinearProgram, Optimisation
  find x, y ∈ ℤ, 0 ≤ x ≤ 5, 0 ≤ y ≤ 5 such that
    2 x + 3 y = 12
    x ≥ 1

model i ≔ I solved by ConstraintProgramming
";
    let out = answer("MmsmPumpkin", ints).unwrap();
    assert_eq!(out.status.as_deref(), Some("Satisfiable"));
    assert_eq!((one(&out, "x"), one(&out, "y")), (3.0, 2.0));
    let out = answer("MmsmPumpkin", &ints.replace("2 x + 3 y = 12", "2 x + 2 y = 7")).unwrap();
    assert_eq!(out.status.as_deref(), Some("Unsatisfiable"));
    let bools = "definition B : LinearProgram, Optimisation
  find a, b, c ∈ 𝔹 such that
    a + b ≥ 1
    b ≤ c
    c = 0

model b ≔ B solved by ConstraintProgramming
";
    let out = answer("MmsmPumpkin", bools).unwrap();
    assert_eq!((one(&out, "a"), one(&out, "b"), one(&out, "c")), (1.0, 0.0, 0.0));
}

#[test]
fn an_equation_with_two_solutions_gives_one_and_an_engine_without_it_says_so() {
    let square = "definition S : LinearProgram, Optimisation
  find x ∈ ℤ, −5 ≤ x ≤ 5 such that
    x x = 4

model s ≔ S solved by ConstraintProgramming
";
    let out = answer("MmsmPumpkin", square).unwrap();
    assert_eq!(out.status.as_deref(), Some("Satisfiable"));
    let x = one(&out, "x");
    assert!(x == 2.0 || x == -2.0, "{x}");
    // over the reals on Clarabel: an operation it does not run, before it solves
    let reals = "definition R : NonlinearProgram, Optimisation
  find x ∈ ℝ such that
    x² = 4

model r ≔ R solved by InteriorPoint
";
    let err = answer("MmsmClarabel", reals).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err}");
}

#[test]
fn find_is_one_problem_with_one_objective_and_no_training() {
    let two = "definition T : LinearProgram, Optimisation
  find x ∈ ℝ such that
    x = 1
  min_{y ∈ [0, 1]}  y

model t ≔ T solved by InteriorPoint
";
    assert!(diagnostics(two).contains("M045"), "{}", diagnostics(two));
    let argmin = "definition A : NonlinearProgram, Optimisation
  find x ∈ ℝ such that
    x = 1

model a ≔ A solved by NelderMead
";
    let err = answer("MmsmArgmin", argmin).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err}");
}

/// R032: `find` as the search of a counterexample on a constraint program. A false statement over a finite box gives a
/// witness that the test checks by itself; a true one gives `Unsatisfiable`, which the test justifies by going
/// through every point of the box.
#[test]
fn a_counterexample_is_a_witness_checked_apart_or_its_absence_is_proved() {
    // "x y ≤ x + y + 5 on 0 … 6" is false: a witness of x y ≥ x + y + 6
    let false_one = "definition C : LinearProgram, Optimisation
  find x, y ∈ ℤ, 0 ≤ x ≤ 6, 0 ≤ y ≤ 6 such that
    x y ≥ x + y + 6

model c ≔ C solved by ConstraintProgramming
";
    let out = answer("MmsmPumpkin", false_one).unwrap();
    assert_eq!(out.status.as_deref(), Some("Satisfiable"));
    let (x, y) = (one(&out, "x"), one(&out, "y"));
    assert!((0.0..=6.0).contains(&x) && (0.0..=6.0).contains(&y) && x.fract() == 0.0 && y.fract() == 0.0, "{x} {y}");
    assert!(x * y >= x + y + 6.0, "the witness ({x}, {y}) is not a counterexample");
    // "x y ≥ x + y − 1 on 1 … 6" is true, (x − 1)(y − 1) ≥ 0: no point of x y ≤ x + y − 2
    let true_one = "definition T : LinearProgram, Optimisation
  find x, y ∈ ℤ, 1 ≤ x ≤ 6, 1 ≤ y ≤ 6 such that
    x y ≤ x + y − 2

model t ≔ T solved by ConstraintProgramming
";
    let out = answer("MmsmPumpkin", true_one).unwrap();
    assert_eq!(out.status.as_deref(), Some("Unsatisfiable"));
    assert!(out.tensors.is_empty());
    let any = (1..=6).flat_map(|x| (1..=6).map(move |y| (x, y))).any(|(x, y)| x * y <= x + y - 2);
    assert!(!any, "the box has a point the solver did not find");
}
