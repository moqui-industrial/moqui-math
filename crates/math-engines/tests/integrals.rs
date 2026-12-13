//! Integrals over an interval (Language.md 8.12): values against closed forms worked out by hand.

mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::f64::consts::{E, PI};

fn run_on(engine: &str, src: &str, inputs: &[(&str, Vec<f64>)], outputs: &[&str]) -> Result<Outputs, MathError> {
    let component = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let seed = SeedVocabulary::load_from_component_dir(&component).expect("seed vocabulary");
    let req = PlanRequest {
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        defaults: seed.parameter_defaults().into_iter().collect(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    let mut plan = registry.get(engine).expect("engine").compile(&ir_of(src), &req)?;
    let mut given = Inputs::default();
    for (name, data) in inputs {
        let shape = if data.len() == 1 { vec![] } else { vec![data.len()] };
        given
            .tensors
            .insert(name.to_string(), TensorData::new(shape, data.clone()).unwrap());
    }
    plan.execute(&given, &RunBudget::new(60, 1 << 30))
}

fn reference(body: &str, inputs: &[(&str, Vec<f64>)]) -> Result<Vec<f64>, MathError> {
    let src = format!("definition D \"integrals\" : LinearAlgebra, Analysis\n{body}\nmodel m ≔ D solved by Direct\n");
    run_on("MmsmReference", &src, inputs, &["r"]).map(|o| o.tensors["r"].data.clone())
}

fn gives(body: &str, inputs: &[(&str, Vec<f64>)], want: &[f64], tolerance: f64) {
    let got = reference(body, inputs).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tolerance * w.abs().max(1.0), "{got:?} vs {want:?}");
    }
}

#[test]
fn finite_and_iterated_integrals() {
    let body = "  let x, y ∈ ℝ
  a ≔ ∫_0^π sin(x) dx
  b ≔ ∫_0^1 x² dx
  c ≔ ∫_0^1 ∫_0^1 x y dx dy
  d ≔ ∫_0^1 ∫_0^y 1 dx dy
  e ≔ 2 ∫_1^0 x dx + 3
  r ≔ (a, b, c, d, e, ∫_0^0 x dx)";
    gives(body, &[], &[2.0, 1.0 / 3.0, 0.25, 0.5, 2.0, 0.0], 1e-14);
}

#[test]
fn infinite_limits_in_every_direction() {
    let body = "  let x ∈ ℝ
  g(x) ≔ e^{−x²}
  r ≔ (∫_0^∞ g(x) dx, ∫_{−∞}^∞ g(x) dx, ∫_-inf^0 e^x dx, ∫_∞^0 g(x) dx, integral_1^inf 1/x² dx, ∫_∞^{−∞} g(x) dx)";
    let s = PI.sqrt();
    gives(body, &[], &[s / 2.0, s, 1.0, -s / 2.0, 1.0, -s], 1e-10);
}

#[test]
fn the_oscillator_over_ten_seconds() {
    let (z, w, t) = (0.12f64, 4.0f64, 10.0f64);
    let (a, b) = (z * w, w * (1.0 - z * z).sqrt());
    let primitive = |t: f64| (-a * t).exp() * (b * (b * t).sin() - a * (b * t).cos()) / (a * a + b * b);
    let body = "  let t, A, ζ, ω ∈ ℝ
  ω_d ≔ ω √(1 − ζ²)
  x(t) ≔ A e^{−ζ ω t} cos(ω_d t)
  r ≔ (∫_0^10 x(t) dt, ∫_0^10 x(t) dt)";
    let given = [("A", vec![1.0]), ("ζ", vec![z]), ("ω", vec![w])];
    let want = primitive(t) - primitive(0.0);
    assert!((want - 0.031952500955779).abs() < 1e-14, "{want}");
    gives(body, &given, &[want, want], 1e-10);
}

#[test]
fn the_variable_keeps_its_value_outside() {
    // x = 3 outside: the limit, the factor, and f(x) computed before and after the integral
    let body = "  let x ∈ ℝ
  f(x) ≔ x²
  h ≔ x + 1
  r ≔ (f(x), ∫_0^x f(x) dx, f(x), x ∫_0^1 h dx, h)";
    gives(body, &[("x", vec![3.0])], &[9.0, 9.0, 9.0, 4.5, 4.0], 1e-12);
}

#[test]
fn a_function_defined_by_an_integral_and_its_derivatives() {
    // F' = f by the fundamental theorem, F'' = f';  G(a) = ∫_0^1 e^{a t} dt, G'(0) = 1/2, G''(0) = 1/3
    let body = "  let y, t, a ∈ ℝ,  v ∈ ℝ^3
  f(t) ≔ e^{−t²}
  F(y) ≔ ∫_0^y f(t) dt
  G(a) ≔ ∫_0^1 e^{a t} dt
  H(y) ≔ ∫_y^∞ e^{−y t} dt
  p ≔ (F'(1), F''(1), G'(0), G''(0), G(1))
  r ≔ (p, F(v), H'(1))";
    // H(y) = e^{−y²}/y: H'(1) = −3/e;  F(v) element by element with F(−1) = −F(1)
    let erf1 = PI.sqrt() / 2.0 * 0.842_700_792_949_714_9;
    let want = [1.0 / E, -2.0 / E, 0.5, 1.0 / 3.0, E - 1.0, 0.0, erf1, -erf1, -3.0 / E];
    gives(body, &[("v", vec![0.0, 1.0, -1.0])], &want, 1e-10);
}

#[test]
fn a_derivative_inside_an_integral_and_a_symbol_that_reads_the_variable() {
    let body = "  let x ∈ ℝ
  f(x) ≔ x³
  r ≔ (∫_0^2 f'(x) dx, ∫_0^2 d²f/dx² dx, ∫_0^1 f(x + 1) dx)";
    gives(body, &[], &[8.0, 12.0, 15.0 / 4.0], 1e-13);
}

#[test]
fn what_does_not_converge_is_e025_with_its_error() {
    let body = "  let x ∈ ℝ\n  r ≔ ";
    let fails = |integral: &str| {
        let e = reference(&format!("{body}{integral}"), &[]).unwrap_err();
        assert_eq!(e.code, Some("E025"), "{e:?}");
        e.message
    };
    assert!(fails("∫_0^1 1/x dx").contains("estimated error of"));
    let m = fails("∫_0^1 √x dx; tol = 10⁻¹⁵, subdivisions = 1");
    assert!(m.contains("0.66") && m.contains("on 1 intervals"), "{m}");
    assert!(fails("∫_0^1 log(x − 2) dx").contains("no finite value at 0.00"));
    // and with the tolerance it can reach
    gives(
        &format!("{body}(∫_0^1 √x dx; tol = 10⁻¹², 0)"),
        &[],
        &[2.0 / 3.0, 0.0],
        1e-11,
    );
}

#[test]
fn an_integral_inside_an_optimization() {
    // ∫_0^1 (x − t)² dt is least at x = 1/2
    let src = "definition Fit : LinearProgram, Optimisation
  let t ∈ ℝ
  min_{x ∈ ℝ}  ∫_0^1 (x − t)² dt
model fit ≔ Fit solved by QuasiNewton
  starting from x = 3
";
    for method in ["QuasiNewton", "Newton", "NelderMead"] {
        let out = run_on("MmsmArgmin", &src.replace("QuasiNewton", method), &[], &["x"])
            .unwrap_or_else(|e| panic!("{method}: {e}"));
        let x = out.tensors["x"].data[0];
        assert!((x - 0.5).abs() < 1e-4, "{method}: {x}");
    }
    // a linear program: the integral is a coefficient; of an unknown it is E013
    let lp = "definition L : LinearProgram, Optimisation
  let t ∈ ℝ
  k ≔ ∫_0^1 2 t dt
  max_{x ∈ ℝ₊}  k x
  s.t.
    c:  x ≤ 4
model l ≔ L solved by InteriorPoint
";
    let out = run_on("MmsmClarabel", lp, &[], &["x"]).unwrap();
    assert!((out.tensors["x"].data[0] - 4.0).abs() < 1e-6);
    let unknown = lp.replace("k x\n", "∫_0^1 x t dt\n");
    assert_eq!(
        run_on("MmsmClarabel", &unknown, &[], &["x"]).unwrap_err().code,
        Some("E013")
    );
}
