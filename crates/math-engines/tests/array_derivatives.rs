//! Derivatives with respect to an array (Language.md 8.11, M8), against closed forms written here, the identities that
//! bind them, and the forward walk against the backward one.

mod common;

use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

type Values = HashMap<String, TensorData>;

fn run_on(
    engine: &str,
    src: &str,
    inputs: &[(&str, &[usize], &[f64])],
    outputs: &[&str],
    bytes: usize,
) -> Result<Values, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        outputs: outputs.iter().map(|o| o.to_string()).collect(),
        ..Default::default()
    };
    let tensor =
        |(n, s, d): &(&str, &[usize], &[f64])| (n.to_string(), TensorData::new(s.to_vec(), d.to_vec()).unwrap());
    let inputs = Inputs {
        tensors: inputs.iter().map(tensor).collect(),
        ..Default::default()
    };
    let out = ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(src), &request)?
        .execute(&inputs, &RunBudget::new(120, bytes))?;
    Ok(out.tensors)
}

fn run(src: &str, inputs: &[(&str, &[usize], &[f64])], outputs: &[&str]) -> Values {
    run_on("MmsmReference", src, inputs, outputs, 1 << 28).unwrap_or_else(|e| panic!("{e}"))
}

fn definition(body: &str) -> String {
    format!("definition D : LinearAlgebra, Analysis\n{body}\nmodel m ≔ D\n")
}

fn close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tolerance * w.abs().max(1.0),
            "{what}: {got:?} ≠ {want:?}"
        );
    }
}

const X: [f64; 3] = [0.5, -1.25, 2.0];
const A: [f64; 6] = [1.0, 2.0, -0.5, 0.25, -1.0, 0.75];

/// f(x) = Σ xᵢ³ + x₁ x₂, h(x) = z ⊙ e^z with z = A x: the derivatives by hand.
const CLOSED: &str = "  let x, v, p ∈ ℝ^3
  let w ∈ ℝ^2
  let A ∈ ℝ^{2×3}
  f(x) ≔ sum(x ⊙ x ⊙ x) + x[1] x[2]
  h(x) ≔ (A x) ⊙ e^{A x}
  g ≔ gradient(f, x)
  n ≔ ∇f
  q ≔ 2 ∇f(p)
  J ≔ jacobian(h, x)
  H ≔ hessian(f, x)
  a ≔ jvp(h, x, v)
  b ≔ vjp(h, x, w)
  G(x) ≔ gradient(f, x)
  c ≔ G(p)
  K ≔ jacobian(G, x)
  T ≔ jacobian(K₂, x)
  K₂(x) ≔ jacobian(h, x)
";

fn gradient_of_f(x: &[f64]) -> Vec<f64> {
    vec![3.0 * x[0] * x[0] + x[1], 3.0 * x[1] * x[1] + x[0], 3.0 * x[2] * x[2]]
}

#[test]
fn closed_forms() {
    // T reads K₂, declared before it
    let lines: Vec<&str> = CLOSED.lines().collect();
    let (last, t) = (lines[lines.len() - 1], lines[lines.len() - 2]);
    let body = [&lines[..lines.len() - 2], &[last, t]].concat().join("\n");
    let (v, p, w) = ([1.0, -2.0, 0.5], [0.0, 1.0, -1.0], [3.0, -0.5]);
    let inputs: [(&str, &[usize], &[f64]); 5] = [
        ("x", &[3], &X),
        ("v", &[3], &v),
        ("p", &[3], &p),
        ("w", &[2], &w),
        ("A", &[2, 3], &A),
    ];
    let names = ["g", "n", "q", "J", "H", "a", "b", "c", "K", "T"];
    let out = run(&definition(&body), &inputs, &names);
    let z: Vec<f64> = (0..2).map(|i| (0..3).map(|j| A[i * 3 + j] * X[j]).sum()).collect();
    // ∂h_i/∂x_j = A_ij (1 + z_i) e^{z_i}, ∂²h_i/∂x_j∂x_k = A_ij A_ik (2 + z_i) e^{z_i}
    let jacobian: Vec<f64> = (0..6).map(|k| A[k] * (1.0 + z[k / 3]) * z[k / 3].exp()).collect();
    let second: Vec<f64> = (0..18)
        .map(|k| {
            let (i, j, l) = (k / 9, k / 3 % 3, k % 3);
            A[i * 3 + j] * A[i * 3 + l] * (2.0 + z[i]) * z[i].exp()
        })
        .collect();
    let hessian = [6.0 * X[0], 1.0, 0.0, 1.0, 6.0 * X[1], 0.0, 0.0, 0.0, 6.0 * X[2]];
    let eps = 1e-14;
    close(&out["g"].data, &gradient_of_f(&X), eps, "gradient");
    close(&out["n"].data, &gradient_of_f(&X), eps, "∇f");
    close(
        &out["q"].data,
        &gradient_of_f(&p).iter().map(|x| 2.0 * x).collect::<Vec<_>>(),
        eps,
        "2 ∇f(p)",
    );
    close(&out["c"].data, &gradient_of_f(&p), eps, "G(p)");
    assert_eq!(
        (&out["J"].shape[..], &out["T"].shape[..]),
        (&[2, 3][..], &[2, 3, 3][..])
    );
    close(&out["J"].data, &jacobian, eps, "jacobian");
    close(&out["H"].data, &hessian, eps, "hessian");
    close(
        &out["K"].data,
        &hessian,
        eps,
        "the Jacobian of the gradient is the Hessian",
    );
    close(&out["T"].data, &second, eps, "the Jacobian of a Jacobian");
    let jv: Vec<f64> = (0..2)
        .map(|i| (0..3).map(|j| jacobian[i * 3 + j] * v[j]).sum())
        .collect();
    let wj: Vec<f64> = (0..3)
        .map(|j| (0..2).map(|i| jacobian[i * 3 + j] * w[i]).sum())
        .collect();
    close(&out["a"].data, &jv, eps, "J v");
    close(&out["b"].data, &wj, eps, "Jᵀ w");
}

/// Rules of x ∈ ℝ^4, above 0, whose value is an array: every kind of operation that has a derivative.
const RULES: [&str; 23] = [
    "x ⊙ sin(x) ⊙ cos(x)",
    "e^{−x} + log(x) − tanh(x)",
    "x / (1 + x ⊙ x)",
    "√x + x^{2.5} + x^{−1}",
    "erf(x) + atan(x) + sinh(x) / cosh(x)",
    "M x + ReLU(x − 1)",
    "GELU(M x) + SiLU(x − 1)",
    "softmax(x)",
    "sigmoid(M x)",
    "(x ⊗ x) M",
    "x ⊗ x",
    "maximum(x, 1.5 · x ⊙ x) + minimum(x, 0.75)",
    "atan2(x, x ⊙ x + 1)",
    "cumsum(x) ⊙ x",
    "x[1:2] ⊙ x[3:4]",
    "cat(x, x ⊙ x; dim = 1)",
    "sort(x) ⊙ c",
    "|x − 1|",
    "max(x) x",
    "log_softmax(x)",
    "x^{x}",
    "‖x‖ x",
    "convolve(x, x)",
];

#[test]
fn the_products_agree_with_the_jacobian_and_with_each_other() {
    let x = [0.4, 1.3, 0.9, 2.2];
    let m: Vec<f64> = (0..16).map(|k| ((k * 7 + 3) % 11) as f64 / 5.0 - 1.0).collect();
    let c = [1.0, -2.0, 0.5, 3.0];
    let v = [0.3, -1.1, 0.7, 0.2];
    let mut left_out = Vec::new();
    for rule in RULES {
        let body = |shape: &str, with_w: bool| {
            let w = if with_w {
                format!("  let w ∈ ℝ^{shape}\n  b ≔ vjp(h, x, w)\n")
            } else {
                String::new()
            };
            definition(&format!(
                "  let x, v, c ∈ ℝ^4\n  let M ∈ ℝ^{{4×4}}\n  h(x) ≔ {rule}\n  y ≔ h(x)\n  J ≔ jacobian(h, x)\n  a ≔ jvp(h, x, v)\n{w}"
            ))
        };
        let given: Vec<(&str, &[usize], &[f64])> =
            vec![("x", &[4], &x), ("v", &[4], &v), ("c", &[4], &c), ("M", &[4, 4], &m)];
        let parsed = std::panic::catch_unwind(|| ir_of(&body("", false)));
        if parsed.is_err() {
            left_out.push(rule);
            continue;
        }
        let first = run(&body("", false), &given, &["y", "J", "a"]);
        let (y, j) = (&first["y"], &first["J"]);
        assert_eq!(j.shape, [&y.shape[..], &[4]].concat(), "{rule}");
        let rows = y.data.len();
        let w: Vec<f64> = (0..rows).map(|k| ((k * 5 + 2) % 7) as f64 / 3.0 - 1.0).collect();
        let shape = format!(
            "{{{}}}",
            y.shape.iter().map(usize::to_string).collect::<Vec<_>>().join("×")
        );
        let mut all = given.clone();
        all.push(("w", &y.shape, &w));
        let b = run(&body(&shape, true), &all, &["b"]).remove("b").unwrap();
        let jv: Vec<f64> = (0..rows)
            .map(|i| (0..4).map(|k| j.data[i * 4 + k] * v[k]).sum())
            .collect();
        let wj: Vec<f64> = (0..4)
            .map(|k| (0..rows).map(|i| j.data[i * 4 + k] * w[i]).sum())
            .collect();
        close(&first["a"].data, &jv, 1e-12, rule);
        close(&b.data, &wj, 1e-12, rule);
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let (one, other) = (dot(&first["a"].data, &w), dot(&v, &b.data));
        assert!(
            (one - other).abs() <= 1e-12 * one.abs().max(1.0),
            "⟨J v, w⟩ = ⟨v, Jᵀ w⟩, {rule}: {one} ≠ {other}"
        );
    }
    assert!(left_out.is_empty(), "not accepted by the language: {left_out:?}");
}

#[test]
fn a_hessian_is_symmetric_and_the_jacobian_of_the_gradient() {
    let x = [0.4, 1.3, 0.9, 2.2];
    let m: Vec<f64> = (0..16).map(|k| ((k * 7 + 3) % 11) as f64 / 5.0 - 1.0).collect();
    for rule in [
        "sum(x ⊙ sin(M x))",
        "‖M x‖ + sum(log(x))",
        "sum(e^{x ⊙ x / 10}) · x[1] / x[2]",
        "max(x) · sum(x^{3})",
        "sum(softmax(x) ⊙ (M x))",
        "sum(x^{x})",
    ] {
        let src = definition(&format!(
            "  let x ∈ ℝ^4\n  let M ∈ ℝ^{{4×4}}\n  f(x) ≔ {rule}\n  H ≔ hessian(f, x)\n  G(x) ≔ gradient(f, x)\n  K ≔ jacobian(G, x)"
        ));
        let out = run(&src, &[("x", &[4], &x), ("M", &[4, 4], &m)], &["H", "K"]);
        let h = &out["H"].data;
        close(h, &out["K"].data, 1e-12, rule);
        for i in 0..4 {
            for j in 0..i {
                let (a, b) = (h[i * 4 + j], h[j * 4 + i]);
                assert!(
                    (a - b).abs() <= 1e-12 * a.abs().max(1.0),
                    "{rule}: H[{i}, {j}] {a} ≠ {b}"
                );
            }
        }
    }
}

#[test]
fn other_variables_stay_and_scalars_have_derivatives_too() {
    // f(x, t) = t² Σ x: ∂f/∂x = t², ∂f/∂t = 2 t Σ x, ∂²f/∂t² = 2 Σ x
    let src = definition(
        "  let x ∈ ℝ^2\n  let t ∈ ℝ\n  f(x, t) ≔ t² sum(x)\n  a ≔ gradient(f, x)\n  b ≔ gradient(f, t)\n  c ≔ hessian(f, t)\n  d ≔ ∂f/∂t\n  h(x, t) ≔ t x\n  e ≔ jacobian(h, t)",
    );
    let out = run(
        &src,
        &[("x", &[2], &[3.0, 4.0]), ("t", &[], &[5.0])],
        &["a", "b", "c", "d", "e"],
    );
    assert_eq!(out["a"].data, [25.0, 25.0]);
    assert_eq!(
        (out["b"].data[0], out["c"].data[0], out["d"].data[0]),
        (70.0, 14.0, 70.0)
    );
    assert!(out["b"].shape.is_empty() && out["c"].shape.is_empty());
    assert_eq!((&out["e"].shape[..], &out["e"].data[..]), (&[2][..], &[3.0, 4.0][..]));
}

#[test]
fn through_an_integral_and_another_derivative() {
    // f(x) = ∫₀¹ x₁ e^{x₂ s} ds, forward since the rule integrates; at x = (2, 0): ∂₁ = 1, ∂₂ = 2 ∫ s = 1, ∂₂² = 2/3
    let src = definition(
        "  let x ∈ ℝ^2\n  let s ∈ ℝ\n  f(x) ≔ ∫_0^1 x[1] e^{x[2] s} ds\n  g ≔ gradient(f, x)\n  H ≔ hessian(f, x)",
    );
    let out = run(&src, &[("x", &[2], &[2.0, 0.0])], &["g", "H"]);
    close(&out["g"].data, &[1.0, 1.0], 1e-12, "∇ of an integral");
    close(
        &out["H"].data,
        &[0.0, 0.5, 0.5, 2.0 / 3.0],
        1e-12,
        "Hessian of an integral",
    );
    // y = |∇f|² with f = Σ x³/3: ∇f = x², y = Σ x⁴, ∇y = 4 x³
    let src = definition(
        "  let x ∈ ℝ^3\n  f(x) ≔ sum(x ⊙ x ⊙ x) / 3\n  G(x) ≔ gradient(f, x)\n  e(x) ≔ sum(G(x) ⊙ G(x))\n  g ≔ gradient(e, x)\n  H ≔ hessian(e, x)",
    );
    let out = run(&src, &[("x", &[3], &X)], &["g", "H"]);
    close(
        &out["g"].data,
        &X.map(|x| 4.0 * x * x * x),
        1e-14,
        "the gradient of a gradient",
    );
    let diagonal: Vec<f64> = (0..9)
        .map(|k| if k % 4 == 0 { 12.0 * X[k / 4] * X[k / 4] } else { 0.0 })
        .collect();
    close(&out["H"].data, &diagonal, 1e-14, "its Hessian, of order 3");
}

#[test]
#[cfg(feature = "argmin")]
fn an_optimizer_adds_its_order() {
    // min ‖∇f(u)‖² with f = Σ (uᵢ − cᵢ)⁴/4 + (uᵢ − cᵢ)²/2 is 0 at u = c: L-BFGS derives the gradient once more, Newton twice
    for method in ["QuasiNewton", "Newton"] {
        let src = format!(
            "definition D : NonlinearProgram, Optimisation\n  let x, c ∈ ℝ^2\n  let y ∈ ℝ^2\n  y ≔ x − c\n  f(x) ≔ sum((x − c)^{{4}}) / 4 + sum((x − c)^{{2}}) / 2\n  G(x) ≔ gradient(f, x)\n  min_{{u ∈ ℝ^2}} sum(G(u) ⊙ G(u))\nmodel m ≔ D solved by {method}\n"
        );
        let seed =
            SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
        let request = PlanRequest {
            defaults: seed.parameter_defaults(),
            choices: seed.parameter_choices(),
            outputs: vec!["u".into()],
            ..Default::default()
        };
        let inputs = Inputs {
            tensors: [("c".to_string(), TensorData::new(vec![2], vec![1.5, -0.5]).unwrap())].into(),
            ..Default::default()
        };
        let out = ProviderRegistry::with_builtin_pure_rust()
            .get("MmsmArgmin")
            .unwrap()
            .compile(&ir_of(&src), &request)
            .unwrap()
            .execute(&inputs, &RunBudget::new(60, 1 << 28))
            .unwrap_or_else(|e| panic!("{method}: {e}"));
        close(&out.tensors["u"].data, &[1.5, -0.5], 1e-6, method);
    }
}

#[test]
#[cfg(feature = "clarabel")]
fn a_gradient_is_a_number_of_the_data_of_a_linear_problem() {
    // f = Σ x³/3, ∇f(p) = (1, 4): the point of u₁ + 4 u₂ = 17 nearest 0 is (1, 4)
    let src = "definition D : QuadraticProgram, Optimisation
  let x, p ∈ ℝ^2
  f(x) ≔ sum(x ⊙ x ⊙ x) / 3
  min_{u ∈ ℝ^2} uᵀ u
  s.t.
    line: ∇f(p) · u = 17
model m ≔ D solved by InteriorPoint
";
    let out =
        run_on("MmsmClarabel", src, &[("p", &[2], &[1.0, 2.0])], &["u"], 1 << 28).unwrap_or_else(|e| panic!("{e}"));
    close(&out["u"].data, &[1.0, 4.0], 1e-7, "u");
    // at a point that holds the unknown it is not linear
    let e = run_on("MmsmClarabel", &src.replace("∇f(p)", "∇f(u)"), &[], &["u"], 1 << 28).unwrap_err();
    assert_eq!(e.code.as_deref(), Some("E013"), "{e}");
}

#[test]
fn activations() {
    // σ' = σ(1 − σ), also far from 0 where e^{−x} overflows; ReLU' at 0 is 0; GELU' = Φ(x) + x φ(x); SiLU' = σ + x σ(1 − σ)
    let x = [-1000.0, -0.5, 0.0, 2.0, 1000.0];
    let sigma = |x: f64| 1.0 / (1.0 + (-x).exp());
    let body = ["sigmoid", "ReLU", "GELU", "SiLU"]
        .map(|f| {
            format!("  {f}f(x) ≔ sum({f}(x))\n  {f}g ≔ gradient({f}f, x)\n  {f}v ≔ {f}(x)\n  {f}H ≔ hessian({f}f, x)\n")
        })
        .concat();
    let src = definition(&format!("  let x ∈ ℝ^5\n{body}"));
    let names = ["sigmoidg", "ReLUg", "GELUg", "SiLUg", "sigmoidH"];
    let out = run(&src, &[("x", &[5], &x)], &names);
    let slope = |x: f64| sigma(x) * (1.0 - sigma(x));
    close(&out["sigmoidg"].data, &x.map(slope), 1e-15, "σ'");
    let second: Vec<f64> = (0..25)
        .map(|k| {
            if k % 6 == 0 {
                slope(x[k / 6]) * (1.0 - 2.0 * sigma(x[k / 6]))
            } else {
                0.0
            }
        })
        .collect();
    close(&out["sigmoidH"].data, &second, 1e-15, "σ''");
    assert_eq!(out["ReLUg"].data, [0.0, 0.0, 0.0, 1.0, 1.0]);
    let density = |x: f64| (-x * x / 2.0).exp() / std::f64::consts::TAU.sqrt();
    // Φ(−0.5), Φ(2) from the tables of the normal distribution
    let normal = [0.0, 0.308_537_538_725_986_9, 0.5, 0.977_249_868_051_820_8, 1.0];
    let gelu: Vec<f64> = (0..5).map(|i| normal[i] + x[i] * density(x[i])).collect();
    close(&out["GELUg"].data, &gelu, 1e-14, "GELU'");
    close(&out["SiLUg"].data, &x.map(|x| sigma(x) + x * slope(x)), 1e-14, "SiLU'");
}

#[test]
fn where_a_function_has_no_derivative() {
    // ‖x‖ at 0 has the subgradient 0 and |x| at 0 the derivative 0, backward as forward
    for rule in ["‖x‖", "sum(|x|)"] {
        let src = definition(&format!(
            "  let x ∈ ℝ^3\n  f(x) ≔ {rule}\n  g ≔ gradient(f, x)\n  J ≔ jacobian(f, x)"
        ));
        let out = run(&src, &[("x", &[3], &[0.0; 3])], &["g", "J"]);
        assert_eq!(
            (&out["g"].data[..], &out["J"].data[..]),
            (&[0.0; 3][..], &[0.0; 3][..]),
            "{rule}"
        );
    }
}

/// A function of n variables with n operations a few times: Σ (xᵢ² + sin(xᵢ xᵢ₊₁)).
fn chain() -> String {
    definition(
        "  let N be a set\n  let x ∈ ℝ^N\n  f(x) ≔ sum(x ⊙ x + sin(x ⊙ flip(x; dims = (1))))\n  g ≔ gradient(f, x)\n  J ≔ jacobian(f, x)\n  y ≔ f(x)\n  H ≔ hessian(f, x)",
    )
}

fn timed(n: usize, output: &str, bytes: usize) -> (f64, Result<Vec<f64>, MathError>) {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        outputs: vec![output.into()],
        ..Default::default()
    };
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let inputs = Inputs {
        sets: [("N".to_string(), (0..n).map(|i| format!("n{i}")).collect())].into(),
        tensors: [("x".to_string(), TensorData::new(vec![n], x).unwrap())].into(),
        ..Default::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    let mut plan = registry
        .get("MmsmReference")
        .unwrap()
        .compile(&ir_of(&chain()), &request)
        .unwrap();
    let start = Instant::now();
    let out = plan.execute(&inputs, &RunBudget::new(120, bytes));
    (
        start.elapsed().as_secs_f64(),
        out.map(|mut o| o.tensors.remove(output).unwrap().data),
    )
}

#[test]
fn a_gradient_of_many_variables_is_read_backward() {
    for n in [1, 2, 7, 300] {
        let (_, g) = timed(n, "g", 1 << 28);
        let (_, j) = timed(n, "J", 1 << 28);
        close(&g.unwrap(), &j.unwrap(), 1e-14, "backward and forward");
    }
    // 1e5 variables: forward it would be 1e5 walks of 1e5 elements
    let (seconds, g) = timed(100_000, "g", 1 << 28);
    assert_eq!(g.unwrap().len(), 100_000);
    assert!(seconds < 5.0, "{seconds}");
    // the tape within the memory of the run
    let (_, refused) = timed(100_000, "g", 1 << 20);
    let e = refused.unwrap_err();
    assert_eq!(e.code.as_deref(), Some("E013"), "{e}");
    assert!(e.to_string().contains("max-tensor-bytes"), "{e}");
}

/// `cargo test --release --test array_derivatives -- --ignored --nocapture the_cost`
#[test]
#[ignore = "a measure, not a check"]
fn the_cost_of_forward_and_backward() {
    let best = |n: usize, output: &str| {
        (0..5)
            .map(|_| timed(n, output, 1 << 30).0)
            .fold(f64::INFINITY, f64::min)
            * 1e3
    };
    println!(
        "{:>7} {:>10} {:>10} {:>10} {:>10}",
        "n", "f ms", "backward", "forward", "Hessian"
    );
    for n in [1, 3, 10, 30, 100, 300, 1000, 3000] {
        let hessian = if n <= 300 { best(n, "H") } else { f64::NAN };
        println!(
            "{n:>7} {:>10.4} {:>10.4} {:>10.4} {hessian:>10.3}",
            best(n, "y"),
            best(n, "g"),
            best(n, "J")
        );
    }
}
