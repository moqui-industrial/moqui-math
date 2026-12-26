//! Notation plan N4, 6.2: the weak form checked against the analytical solution, the independent oracle.
//! −u″ = 2 on [0, 1] with u(0) = u(1) = 0 has u = x (1 − x). By hand, for linear elements on equal intervals of length
//! h the nodal values are exact in one dimension and the largest error is at the middle of each interval, h²/4: 1/16
//! on two intervals, 1/64 on four. On two intervals the value at 1/4 is the mean of the nodal values 0 and 1/4, 1/8,
//! where the solution is 3/16. Quadratic elements hold x (1 − x) and find it but for the rounding. The sign fixture:
//! u = x, k = 1, no source, u(0) = 0; the boundary term of ∫ k u′ v′ is ∫_Γ k ∇u·n v, so the datum on the right is
//! k ∇u·n = +1 and the heat that leaves, q = −k ∇u·n, is −1.
#![cfg(feature = "fem")]

mod common;

use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};

const DEFAULTS: [(&str, f64); 6] = [
    ("FemExtraDegree", 2.0),
    ("FemBoundaryTolerance", 1e-8),
    ("FemTimeTolerance", 1e-5),
    ("FemSampleCount", 21.0),
    ("FemNewtonTolerance", 1e-10),
    ("FemNewtonSteps", 50.0),
];

fn run(src: &str, inputs: &Inputs, outputs: &[&str]) -> Result<Outputs, MathError> {
    let ir = common::ir_of(src);
    let request = PlanRequest {
        outputs: outputs.iter().map(|o| o.to_string()).collect(),
        defaults: DEFAULTS.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        ..Default::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    registry
        .get("MmsmFem")
        .expect("the engine")
        .compile(&ir, &request)?
        .execute(inputs, &RunBudget::new(60, 1 << 28))
}

/// The points 0, 1/400, …, 1: the middles of the intervals of 2 and 4 cells among them.
fn grid() -> Vec<f64> {
    (0..=400).map(|i| i as f64 / 400.0).collect()
}

/// The values of u on the grid, from P_degree on `cells` equal intervals.
fn rod(degree: usize, cells: usize) -> Vec<f64> {
    let src = format!(
        "definition Rod \"−u″ = 2 on [0, 1]\" : PDEs, Analysis
  let r, K ∈ ℕ
  let Z ∈ ℝ^K
  let Ω = [0, 1],  x ∈ Ω
  let 𝓣 = segments(Ω; cells = r)
  let V = P_{degree}(𝓣),  u ∈ V
  ∫_Ω (∂u/∂x) (∂v/∂x) = ∫_Ω 2 v   ∀ v ∈ V
  u = 0 on ∂Ω
  U ≔ u(Z)
model rod ≔ Rod solved by Fem
  where r = {cells}
"
    );
    let z = grid();
    let mut inputs = Inputs::default();
    inputs.tensors.insert(
        "K".into(),
        TensorData {
            shape: vec![],
            data: vec![z.len() as f64],
            imaginary: None,
        },
    );
    inputs.tensors.insert(
        "Z".into(),
        TensorData {
            shape: vec![z.len()],
            data: z,
            imaginary: None,
        },
    );
    run(&src, &inputs, &["U"])
        .unwrap_or_else(|e| panic!("{e}\n{src}"))
        .tensors["U"]
        .data
        .clone()
}

fn exact(x: f64) -> f64 {
    x * (1.0 - x)
}

/// The largest error on the grid: a result of another length, empty, or with a number that is not finite is not one.
fn largest_error(values: &[f64]) -> f64 {
    let want: Vec<f64> = grid().into_iter().map(exact).collect();
    math_engines::compare::largest_difference(values, &want).unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn linear_elements_have_the_error_of_the_book_and_fall_by_four() {
    let two = rod(1, 2);
    let at = |values: &[f64], x: f64| values[(x * 400.0).round() as usize];
    // the nodes are exact: the middle of [0, 1] is 1/4
    assert!((at(&two, 0.5) - 0.25).abs() < 1e-14, "{}", at(&two, 0.5));
    // at 1/4 the element gives the mean of 0 and 1/4, where the solution is 3/16
    assert!((at(&two, 0.25) - 0.125).abs() < 1e-14, "{}", at(&two, 0.25));
    assert!((exact(0.25) - 3.0 / 16.0).abs() < 1e-15);
    let (e2, e4) = (largest_error(&two), largest_error(&rod(1, 4)));
    assert!((e2 - 1.0 / 16.0).abs() < 1e-14, "two intervals: {e2}");
    assert!((e4 - 1.0 / 64.0).abs() < 1e-14, "four intervals: {e4}");
    // a midpoint alone is not the check: the error is everywhere but at the nodes
    assert!(e2 > 0.06, "the error is there");
}

#[test]
fn quadratic_elements_find_the_solution_but_for_the_rounding() {
    for cells in [1, 2, 4] {
        let e = largest_error(&rod(2, cells));
        assert!(e < 1e-13, "P2 on {cells}: {e}");
    }
}

/// u = x with the flux given on the right as the form reads it, k ∇u·n; the essential end holds u = 0.
fn flux(datum: &str) -> Outputs {
    let src = format!(
        "definition Bar \"u = x: the heat that leaves on the right\" : PDEs, Analysis
  let k ∈ ℝ
  let Ω = [0, 1],  x ∈ Ω
  let 𝓣 = segments(Ω; cells = 3)
  let V = P_1(𝓣),  u ∈ V
  let Γ_0 = {{x ∈ ∂Ω : x = 0}},  Γ_1 = {{x ∈ ∂Ω : x = 1}}
  ∫_Ω k (∂u/∂x) (∂v/∂x) = ∫_{{Γ_1}} {datum} v   ∀ v ∈ V
  u = 0 on Γ_0
  a ≔ u(0)
  b ≔ u(1)
  q ≔ −∫_{{Γ_1}} k ∇u·n
model bar ≔ Bar solved by Fem
  where k = 1
"
    );
    run(&src, &Inputs::default(), &["a", "b", "q"]).unwrap_or_else(|e| panic!("{e}\n{src}"))
}

#[test]
fn the_heat_that_leaves_is_minus_one_and_the_reversed_sign_is_seen() {
    let one = |out: &Outputs, name: &str| out.tensors[name].data[0];
    let out = flux("1");
    assert!(one(&out, "a").abs() < 1e-14, "the essential end: {}", one(&out, "a"));
    assert!((one(&out, "b") - 1.0).abs() < 1e-12, "u = x: {}", one(&out, "b"));
    assert!((one(&out, "q") + 1.0).abs() < 1e-12, "q = −k ∇u·n: {}", one(&out, "q"));
    // the datum written as the heat that leaves, −1, where the form takes k ∇u·n: u = −x, and q = +1 tells it
    let reversed = flux("(−1)");
    assert!((one(&reversed, "b") + 1.0).abs() < 1e-12, "{}", one(&reversed, "b"));
    assert!((one(&reversed, "q") - 1.0).abs() < 1e-12, "{}", one(&reversed, "q"));
}

/// The settings the engine read and the degree of its integrals, as the run records them (Language.md 8.0).
#[test]
fn the_engine_reports_the_settings_it_read_and_the_degree_of_its_integrals() {
    let out = flux("1");
    assert_eq!(out.settings.get("FemExtraDegree"), Some(&2.0));
    assert_eq!(out.settings.get("FemBoundaryTolerance"), Some(&1e-8));
    // P1: exact to degree 2·1 + 2
    assert_eq!(out.derived.get("quadratureDegree"), Some(&4.0));
    // a linear form needs no Newton, a field without time no time settings: not read, not reported
    assert!(
        !out.settings.contains_key("FemNewtonTolerance") && !out.settings.contains_key("FemTimeTolerance"),
        "{:?}",
        out.settings
    );
}
