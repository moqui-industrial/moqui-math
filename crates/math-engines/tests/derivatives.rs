//! Functions and their derivatives (Language.md 8.11): values against closed forms worked out by hand.

mod common;
use common::{corpus, ir_of};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::f64::consts::E;

fn run_on(engine: &str, src: &str, inputs: &[(&str, Vec<f64>)], outputs: &[&str]) -> Result<Outputs, MathError> {
    run_within(None, engine, src, inputs, outputs)
}

/// As `run_on`, with the server's limit on the Taylor coefficients.
fn run_within(
    derivative_coefficients: Option<usize>,
    engine: &str,
    src: &str,
    inputs: &[(&str, Vec<f64>)],
    outputs: &[&str],
) -> Result<Outputs, MathError> {
    let component = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let seed = SeedVocabulary::load_from_component_dir(&component).expect("seed vocabulary");
    let req = PlanRequest {
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        defaults: seed.parameter_defaults().into_iter().collect(),
        choices: seed.parameter_choices(),
        derivative_coefficients,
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

fn definition(body: &str, solved: &str) -> String {
    format!("definition D \"functions\" : LinearAlgebra, Analysis\n{body}\nmodel m ≔ D solved by {solved}\n")
}

fn evaluate(body: &str, inputs: &[(&str, Vec<f64>)], output: &str) -> Vec<f64> {
    let out = run_on("MmsmReference", &definition(body, "Direct"), inputs, &[output]).unwrap_or_else(|e| panic!("{e}"));
    out.tensors[output].data.clone()
}

fn close(got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tolerance * w.abs().max(1.0), "{got:?} vs {want:?}");
    }
}

#[test]
fn the_corpus_model_gives_the_closed_forms() {
    let src = corpus("derivatives.math");
    let (s, c) = (1f64.sin(), 1f64.cos());
    // no outputs named: the functions, whose variables have no value, are left out
    let out = run_on("MmsmReference", &src, &[], &[]).unwrap();
    let mut names: Vec<&str> = out.tensors.keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(names, ["a", "b", "c", "v"]);
    close(&out.tensors["a"].data, &[4.0 * 2f64.sin()], 1e-12);
    close(&out.tensors["b"].data, &[s + 4.0 * c], 1e-12);
    close(&out.tensors["b"].data, &[3.002680208280456], 1e-12);
    close(&out.tensors["c"].data, &[2.0 + 3.0 * E * E], 1e-12);
    close(&out.tensors["v"].data, &[-0.48], 1e-12);
    // the derivative as a function: an output where its variable has a value
    let out = run_on("MmsmReference", &src, &[("x", vec![1.0])], &["f₁"]).unwrap();
    close(&out.tensors["f₁"].data, &[2.223244275483933], 1e-12);
}

#[test]
fn partial_derivatives_in_every_notation() {
    let body = "  let x, y ∈ ℝ
  g(x, y) ≔ x² y + e^{x y}
  gx(x, y) ≔ ∂g/∂x
  gxx(x, y) ≔ partial(g, x, x)
  gyy(x, y) ≔ ∂²g/∂y²
  r ≔ (gx(1, 2), gxx(1, 2), gyy(1, 2), 2 gx(1, 2) − gx(1, 0))";
    let e2 = E * E;
    let want = [4.0 + 2.0 * e2, 4.0 + 4.0 * e2, e2, 8.0 + 4.0 * e2];
    close(&evaluate(body, &[], "r"), &want, 1e-12);
}

#[test]
fn factors_before_a_derivative_multiply_it() {
    let body = "  let x ∈ ℝ
  f(x) ≔ x³
  h(x) ≔ 3 df/dx + x d²f/dx² − ∂f/∂x ∂f/∂x
  k(x) ≔ −df/dx
  r ≔ (h(2), k(2), f'(2)²)";
    // 3·12 + 2·12 − 144,  −12,  144
    close(&evaluate(body, &[], "r"), &[-84.0, -12.0, 144.0], 1e-12);
}

#[test]
fn a_function_is_applied_element_by_element_and_inside_functions() {
    let body = "  let x, z ∈ ℝ
  let J = {a, b, c}
  let w ∈ ℝ^J
  f(x) ≔ x² + 1
  h(z) ≔ f(z + 1) f(z)
  s ≔ Σ_{j∈J} f(w_j)
  d ≔ Σ_{j∈J} f'(w_j)
  r ≔ (h(1), h'(1), s, d)";
    // h = ((z+1)² + 1)(z² + 1): h(1) = 5·2, h'(1) = 4·2 + 5·2;  Σ w² + 3 = 17, Σ 2w = 12 for w = (1, 2, 3)
    close(
        &evaluate(body, &[("w", vec![1.0, 2.0, 3.0])], "r"),
        &[10.0, 18.0, 17.0, 12.0],
        1e-12,
    );
}

#[test]
fn a_variable_outside_its_function_keeps_its_value() {
    let body = "  let x ∈ ℝ
  f(x) ≔ x²
  r ≔ (f(3), f(x), x, f(f(x)), f'(x), f'(f(x)))";
    close(
        &evaluate(body, &[("x", vec![2.0])], "r"),
        &[9.0, 4.0, 2.0, 16.0, 4.0, 8.0],
        1e-12,
    );
}

#[test]
fn a_function_of_a_vector() {
    let body = "  let J = {a, b}
  let w, u ∈ ℝ^J
  n(w) ≔ Σ_{j∈J} w_j²
  r ≔ n(u) + 1";
    close(&evaluate(body, &[("u", vec![3.0, 4.0])], "r"), &[26.0], 1e-12);
}

#[test]
fn a_name_or_a_number_alone_is_a_value() {
    let body = "  let x ∈ ℝ
  let v ∈ ℝ^3
  b ≔ x
  c ≔ 3
  w ≔ v
  f(x) ≔ x
  r ≔ (b, c, f(5), f'(5))";
    close(&evaluate(body, &[("x", vec![2.0])], "r"), &[2.0, 3.0, 5.0, 1.0], 0.0);
    close(
        &evaluate(body, &[("v", vec![1.0, 2.0, 3.0])], "w"),
        &[1.0, 2.0, 3.0],
        0.0,
    );
}

#[test]
fn the_convention_at_a_corner_is_the_one_of_the_dual_numbers() {
    let body = "  let x ∈ ℝ
  let v ∈ ℝ^3
  f(x) ≔ |x|
  r ≔ f'(v)";
    close(
        &evaluate(body, &[("v", vec![-2.0, 0.0, 2.0])], "r"),
        &[-1.0, 0.0, 1.0],
        0.0,
    );
}

#[test]
#[cfg(feature = "argmin")]
fn an_optimizer_derives_the_derivative_once_more() {
    // the stationary point of F(x) = x⁴/4 − 8x: min F'(θ)² at F'(θ) = θ³ − 8 = 0
    let body = "  let x ∈ ℝ
  F(x) ≔ x^4 / 4 − 8 x
  min_{θ ∈ ℝ}  F'(θ)²
";
    let src = definition(body, "QuasiNewton\n  starting from θ = 1.5");
    let out = run_on("MmsmArgmin", &src, &[], &["θ"]).unwrap_or_else(|e| panic!("{e}"));
    close(&out.tensors["θ"].data, &[2.0], 1e-5);
    // the gradient of a second derivative is a third: F'' = 3 θ², min (F''(θ) − 12)² at θ = 2
    let src = src.replace("F'(θ)²", "(F''(θ) − 12)²");
    let out = run_on("MmsmArgmin", &src, &[], &["θ"]).unwrap_or_else(|e| panic!("{e}"));
    close(&out.tensors["θ"].data, &[2.0], 1e-5);
    // and its Hessian a fourth
    let src = src.replace("QuasiNewton", "Newton");
    let out = run_on("MmsmArgmin", &src, &[], &["θ"]).unwrap_or_else(|e| panic!("{e}"));
    close(&out.tensors["θ"].data, &[2.0], 1e-5);
}

/// (x² sin x)⁽ⁿ⁾ = x² sin(x + nπ/2) + 2 n x sin(x + (n−1)π/2) + n(n−1) sin(x + (n−2)π/2), by Leibniz.
#[test]
fn derivatives_of_any_order() {
    let nth = |n: f64, x: f64| {
        let s = |k: f64| (x + k * std::f64::consts::FRAC_PI_2).sin();
        x * x * s(n) + 2.0 * n * x * s(n - 1.0) + n * (n - 1.0) * s(n - 2.0)
    };
    let body = "  let x ∈ ℝ
  f(x) ≔ x² sin(x)
  f₂(x) ≔ d²f/dx²
  f₅(x) ≔ f₂'''(x)
  e₂₀(x) ≔ e^{2 x}
  p(x) ≔ x^{170}
  r ≔ (f'''(0.5), f₅(0.5), partial(f₅, x, x, x))
  s(x) ≔ d²⁰f/dx²⁰
  u(x) ≔ d²⁰e₂₀/dx²⁰
  q(x) ≔ ∂¹⁷⁰p/∂x¹⁷⁰
  w ≔ (s(0.5), u(0.5))
  z ≔ q(3)";
    let x = [("x", vec![0.5])];
    close(
        &evaluate(body, &x, "r"),
        &[nth(3.0, 0.5), nth(5.0, 0.5), nth(8.0, 0.5)],
        1e-12,
    );
    close(&evaluate(body, &[], "w"), &[nth(20.0, 0.5), 2f64.powi(20) * E], 1e-11);
    let factorial: f64 = (1..=170).map(f64::from).product();
    close(&evaluate(body, &[], "z"), &[factorial], 1e-12);
}

#[test]
fn mixed_derivatives_of_any_order() {
    // ∂³/∂x²∂y (x² y + e^{xy}) = 2 + (2y + x y²) e^{xy};  ∂⁴/∂x²∂y² = (2 + 4xy + x²y²) e^{xy}, in any sequence
    let body = "  let x, y ∈ ℝ
  g(x, y) ≔ x² y + e^{x y}
  a(x, y) ≔ ∂³g/∂x²∂y
  b(x, y) ≔ ∂⁴g/∂x∂y²∂x
  c(x, y) ≔ ∂²a/∂y∂x
  r ≔ (a(1, 2), b(1, 2), c(1, 0))";
    let e2 = E * E;
    // ∂⁵/∂x³∂y² e^{xy} at y = 0: ∂x³ gives y³ e^{xy}, whose second derivative in y is 0 there
    close(&evaluate(body, &[], "r"), &[2.0 + 8.0 * e2, 14.0 * e2, 0.0], 1e-12);
}

#[test]
fn an_integral_is_derived_to_any_order() {
    // F(x) = ∫₀¹ e^{x s} ds: F⁽³⁾(x) = ∫₀¹ s³ e^{x s} ds, 1/4 at 0 and 6 − 2e at 1
    let body = "  let x, s ∈ ℝ
  F(x) ≔ ∫_0^1 e^{x s} ds
  r ≔ (F'''(0), F'''(1))";
    close(&evaluate(body, &[], "r"), &[0.25, 6.0 - 2.0 * E], 1e-10);
}

#[test]
fn functions_that_derive_each_other_too_many_times_are_refused() {
    let mut body = "  let x ∈ ℝ\n  f0(x) ≔ e^x\n".to_string();
    for k in 1..=13 {
        body += &format!("  f{k}(x) ≔ f{}'(x)\n", k - 1);
    }
    close(&evaluate(&format!("{body}  r ≔ f8(1)"), &[], "r"), &[E], 1e-12);
    let src = definition(&format!("{body}  r ≔ f13(1)"), "Direct");
    let err = run_on("MmsmReference", &src, &[], &["r"]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err}");
}

#[test]
#[cfg(feature = "clarabel")]
fn a_linear_program_reads_through_a_function() {
    let body = "  let x ∈ ℝ
  cost(x) ≔ 3 x + 2
  V(x) ≔ x²
  min_{p ∈ ℝ₊}  cost(p)
  s.t.
    low: p ≥ V'(2)
";
    let src = definition(body, "InteriorPoint");
    let out = run_on("MmsmClarabel", &src, &[], &["p", "objective"]).unwrap_or_else(|e| panic!("{e}"));
    close(&out.tensors["p"].data, &[4.0], 1e-6);
    close(&out.tensors["objective"].data, &[14.0], 1e-6);
    let err = run_on("MmsmClarabel", &src.replace("p ≥ V'(2)", "V'(p) ≥ 2"), &[], &["p"]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err}");
}

#[test]
#[cfg(feature = "diffsol")]
fn the_force_of_a_potential_drives_an_ode() {
    // V = k x²/2: ẍ = −V'(x) = −k x, x = cos(√k t)
    for method in ["OdeRungeKutta", "OdeBdf"] {
        let src = format!(
            "definition Spring \"a force from its potential\" : ODEs, Analysis
  let t ∈ [0, 3]
  let x, u ∈ ℝ
  let k ∈ ℝ₊
  V(x) ≔ k x² / 2
  ẋ = u
  u̇ = −V'(x)
model spring ≔ Spring solved by {method}
  where k = 4
  starting from x = 1, u = 0
"
        );
        let out = run_on("MmsmDiffsol", &src, &[], &["t", "x"]).unwrap_or_else(|e| panic!("{method}: {e}"));
        let want: Vec<f64> = out.tensors["t"].data.iter().map(|t| (2.0 * t).cos()).collect();
        close(&out.tensors["x"].data, &want, 1e-5);
    }
}

#[test]
fn the_derivative_of_a_maximum_is_the_one_of_the_element_chosen() {
    let body = "  let x ∈ ℝ
  f(x) ≔ max(x², 4 x, 1)
  g(x) ≔ min(x³, 2 x)
  r ≔ (f'(2), f''(5), f'(0), g'(1), g''(1), g'(3))";
    // f is 4x on [1/4, 4], x² above, 1 below; g is x³ on [0, √2], 2x above
    close(&evaluate(body, &[], "r"), &[4.0, 2.0, 0.0, 3.0, 6.0, 2.0], 1e-12);
}

#[test]
fn where_there_is_no_derivative_the_documented_value() {
    let body = "  let x ∈ ℝ
  f(x) ≔ |x|
  g(x) ≔ max(0, x)
  h(x) ≔ floor(x)
  r ≔ (f'(0), f'(−3), g'(0), h'(1), h'(1.5))";
    close(&evaluate(body, &[], "r"), &[0.0, -1.0, 0.0, 0.0, 0.0], 0.0);
}

#[test]
fn a_function_whose_vector_has_no_value_is_not_an_output_by_default() {
    let src = definition("  let v ∈ ℝ^3,  u ∈ ℝ^3\n  n(v) ≔ 2 v + u\n  b ≔ n(n(u))", "Direct");
    let u = ("u", vec![1.0, 2.0, 3.0]);
    let out = run_on("MmsmReference", &src, std::slice::from_ref(&u), &[]).unwrap();
    assert_eq!(out.tensors.keys().collect::<Vec<_>>(), ["b"]);
    close(&out.tensors["b"].data, &[7.0, 14.0, 21.0], 1e-12);
    let out = run_on("MmsmReference", &src, &[u, ("v", vec![1.0, 1.0, 1.0])], &[]).unwrap();
    close(&out.tensors["n"].data, &[3.0, 4.0, 5.0], 1e-12);
}

/// The signature of a function (Language.md 8.4): its variables in order, also one the rule does not read; and no
/// `ApproximatedFunction`, which is for an approximation that was computed or measured.
#[test]
fn a_function_is_its_rule_with_its_variables_in_order() {
    let body = "  let t, s, k ∈ ℝ,  u ∈ ℝ^{2}
  c(t, s) ≔ 7
  h(s, t) ≔ t − s
  w(t)    ≔ t u
  b ≔ c(1, 2) + h(1, 5)
  z ≔ w(3)";
    let ir = ir_of(&definition(body, "Direct"));
    assert!(!ir.entities.contains_key("moqui.math.ApproximatedFunction"));
    let view = math_engines::model::ModelView::new(&ir, None).unwrap();
    let signature = |name: &str| -> Vec<String> {
        let rule = view
            .function_rule(name)
            .unwrap_or_else(|| panic!("{name} is not a function"));
        let of = |o: &math_engines::model::OperandRef| match &o.operand {
            math_engines::model::Operand::Parameter(p) => view.symbol_of_record(p).unwrap().name.clone(),
            other => panic!("{other:?}"),
        };
        view.function_variables(&rule).iter().map(of).collect()
    };
    assert_eq!(signature("c"), ["t", "s"]);
    assert_eq!(signature("h"), ["s", "t"]);
    assert_eq!(signature("w"), ["t"]);
    assert_eq!(view.function_rule("b"), None);
    close(&evaluate(body, &[], "b"), &[11.0], 1e-12);
    close(&evaluate(body, &[("u", vec![1.0, 2.0])], "z"), &[3.0, 6.0], 1e-12);
}

#[test]
fn the_highest_order_is_computed_and_a_higher_one_in_the_records_refused() {
    // the 170th derivative of e^(x/2) is e^(x/2) / 2^170
    let model = definition(
        "  let x ∈ ℝ\n  f(x) ≔ e^(x/2)\n  g(x) ≔ d¹⁷⁰f/dx¹⁷⁰\n  r ≔ g(0)",
        "Direct",
    );
    let out = run_on("MmsmReference", &model, &[], &["r"]).unwrap_or_else(|e| panic!("{e}"));
    let (got, want) = (out.tensors["r"].data[0], 2f64.powi(-170));
    assert!((got / want - 1.0).abs() < 1e-12, "{got:e} vs {want:e}");
    // derivatives as small and as large as an f64 may be: the coefficients over n! do not leave its range
    for (rate, order, n) in [
        ("x/32", "¹⁷⁰", 170),
        ("x/2", "⁹⁰", 90),
        ("16 x", "¹⁷⁰", 170),
        ("32 x", "¹²⁰", 120),
    ] {
        let base = match rate {
            "x/32" => 1.0 / 32.0,
            "x/2" => 0.5,
            "16 x" => 16.0f64,
            _ => 32.0,
        };
        let body = format!("  let x ∈ ℝ\n  f(x) ≔ e^({rate})\n  g(x) ≔ d{order}f/dx{order}\n  r ≔ g(0)");
        let got = evaluate(&body, &[], "r")[0];
        let want = base.powi(n);
        assert!((got / want - 1.0).abs() < 1e-12, "{rate} {n}: {got:e} vs {want:e}");
    }

    // a seed may say what the language refuses: one variable more on the same derivative
    let mut ir = ir_of(&model);
    let derivative = ir.entities["moqui.math.Transformation"]
        .iter()
        .find(|(_, t)| t.get("transformationTypeEnumId").map(String::as_str) == Some("TtDerivative"))
        .map(|(id, _)| id.clone())
        .expect("a derivative");
    let operands = ir.entities.get_mut("moqui.math.TransformationOperand").unwrap();
    let mut last = operands
        .values()
        .filter(|o| o.get("transformationId") == Some(&derivative) && o["operandTypeEnumId"] != "TotFormalVariable")
        .max_by_key(|o| o["operandIndex"].parse::<usize>().unwrap())
        .unwrap()
        .clone();
    last.insert("operandIndex".into(), "500".into());
    operands.insert(format!("{derivative}.more"), last);
    let request = PlanRequest {
        outputs: vec!["r".into()],
        ..Default::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    let mut plan = registry.get("MmsmReference").unwrap().compile(&ir, &request).unwrap();
    let err = plan
        .execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
        .unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err}");
    assert!(err.to_string().contains("of order 171, above 170"), "{err}");
}

#[test]
fn the_server_says_how_many_coefficients_a_derivation_carries() {
    let model = definition("  let x ∈ ℝ\n  f(x) ≔ x⁹\n  g(x) ≔ d⁸f/dx⁸\n  r ≔ g(1)", "Direct");
    let run = |limit| run_within(limit, "MmsmReference", &model, &[], &["r"]);
    // 9! x: nine coefficients
    for limit in [None, Some(9)] {
        close(&run(limit).unwrap().tensors["r"].data, &[362880.0], 1e-12);
    }
    let err = run(Some(8)).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err}");
    assert!(err.to_string().contains("9 Taylor coefficients, above 8"), "{err}");
}
