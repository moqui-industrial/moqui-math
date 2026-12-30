//! Each provider from `.math` text (Correzioni D): the DAG compiled to the engine's problem and solved.

mod common;
use common::{corpus, ir_of};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use std::collections::HashMap;
use std::path::Path;

fn seed() -> math_lang::vocab::seed::SeedVocabulary {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    math_lang::vocab::seed::SeedVocabulary::load_from_component_dir(&component).unwrap()
}

/// The seed's defaults (ADR 0007), as the service passes them.
fn defaults() -> HashMap<String, f64> {
    seed().parameter_defaults()
}

fn run_on(engine: &str, src: &str, inputs: Inputs, outputs: &[&str]) -> Result<Outputs, MathError> {
    let ir = ir_of(src);
    let req = PlanRequest {
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        defaults: defaults(),
        choices: seed().parameter_choices(),
        ..Default::default()
    };
    let reg = ProviderRegistry::with_builtin_pure_rust();
    let mut plan = reg
        .get(engine)
        .unwrap_or_else(|| panic!("{engine} not registered"))
        .compile(&ir, &req)?;
    plan.execute(&inputs, &RunBudget::new(60, 1 << 30))
}

fn scalar(out: &Outputs, name: &str) -> f64 {
    let t = out
        .tensors
        .get(name)
        .unwrap_or_else(|| panic!("{name} is missing: {:?}", out.tensors.keys()));
    assert_eq!(t.data.len(), 1, "{name}: {t:?}");
    t.data[0]
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + b.abs())
}

// ── Clarabel ───────────────────────────────────────────────────────────────────────────────────────────────────────

#[test]
fn clarabel_ortools_lp_is_34_at_6_4() {
    let src = corpus("ortools_lp.math").replace("solved by Simplex", "solved by InteriorPoint");
    let out = run_on("MmsmClarabel", &src, Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Solved"));
    assert!(
        close(scalar(&out, "x"), 6.0, 1e-7) && close(scalar(&out, "y"), 4.0, 1e-7),
        "{:?}",
        out.tensors
    );
    assert!(close(scalar(&out, "objective"), 34.0, 1e-7));
}

#[test]
fn clarabel_energy_dispatch_is_minus_24_at_4_2() {
    let out = run_on("MmsmClarabel", &corpus("energy_dispatch.math"), Inputs::default(), &[]).unwrap();
    assert!(
        close(scalar(&out, "p"), 4.0, 1e-6) && close(scalar(&out, "e"), 2.0, 1e-6),
        "{:?}",
        out.tensors
    );
    assert!(close(scalar(&out, "objective"), -24.0, 1e-7));
}

const PRODUCTION_SCALAR: &str = "definition Production2 \"Two products\" : LinearProgram, Optimisation

  max_{x₁ ∈ [0, 40], x₂ ∈ [0, 50]}  40 x₁ + 30 x₂
  s.t.
    machineA:  2 x₁ + x₂ ≤ 100
    machineB:  x₁ + 2 x₂ ≤ 80

model production2 ≔ Production2 solved by InteriorPoint
";

#[test]
fn clarabel_production_plan_scalar_is_2200_at_40_20() {
    let out = run_on("MmsmClarabel", PRODUCTION_SCALAR, Inputs::default(), &[]).unwrap();
    assert!(
        close(scalar(&out, "x₁"), 40.0, 1e-6) && close(scalar(&out, "x₂"), 20.0, 1e-6),
        "{:?}",
        out.tensors
    );
    assert!(close(scalar(&out, "objective"), 2200.0, 1e-7));
}

#[test]
fn clarabel_production_plan_indexed_is_2200_at_40_20() {
    let src = corpus("production_plan.math").replace("solved by Simplex", "solved by InteriorPoint");
    let out = run_on("MmsmClarabel", &src, Inputs::default(), &[]).unwrap();
    let x = &out.tensors["x"];
    assert_eq!(x.shape, vec![2]);
    assert!(close(x.data[0], 40.0, 1e-6) && close(x.data[1], 20.0, 1e-6), "{x:?}");
    assert!(close(scalar(&out, "objective"), 2200.0, 1e-7));
}

#[test]
fn clarabel_infeasible_is_a_status_not_an_error() {
    let src = "definition NoPoint \"No point\" : LinearProgram, Optimisation

  min_{x ∈ ℝ}  x
  s.t.
    low:   x ≥ 2
    high:  x ≤ 1

model nopoint ≔ NoPoint solved by InteriorPoint
";
    let out = run_on("MmsmClarabel", src, Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Infeasible"));
    assert!(out.tensors.is_empty());
}

// ── Clarabel cones (phase 3, 2-ter d) ──────────────────────────────────────────────────────────────────────────────

/// The least-squares fit of faer's `B \ y` as a second-order cone: t is the residual's norm.
const FIT: &str = "definition Fit \"Least misfit\" : SecondOrderConeProgram, Optimisation

  let B = [ 1 2
            3 4
            5 6 ]
  let y ∈ ℝ^3
  min_{x ∈ ℝ^2, t ∈ ℝ}  t
  s.t.
    misfit:  ‖B x − y‖ ≤ t

model fit ≔ Fit solved by InteriorPoint
  where y = (1, 2, 2)
";

#[test]
fn clarabel_second_order_cone_is_the_least_squares_fit() {
    let out = run_on("MmsmClarabel", FIT, Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Solved"));
    let x = &out.tensors["x"];
    // numpy.linalg.lstsq(B, y): (-2/3, 11/12), residual norm √(1/6)
    assert!(
        close(x.data[0], -2. / 3., 1e-6) && close(x.data[1], 11. / 12., 1e-6),
        "{x:?}"
    );
    assert!(close(scalar(&out, "t"), 0.40824829046386285, 1e-6), "{:?}", out.tensors);
}

#[test]
fn clarabel_exponential_and_log_cones_reach_e_and_ln_5() {
    let exp = "definition Grow : NonlinearProgram, Optimisation

  min_{x ∈ ℝ, u ∈ ℝ}  u
  s.t.
    grow:  e^{x} ≤ u
    low:   x ≥ 1

model grow ≔ Grow solved by InteriorPoint
";
    let out = run_on("MmsmClarabel", exp, Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Solved"));
    assert!(close(scalar(&out, "u"), std::f64::consts::E, 1e-6), "{:?}", out.tensors);
    let log = "definition Lg : NonlinearProgram, Optimisation

  max_{t ∈ ℝ, v ∈ ℝ}  t
  s.t.
    lg:   log(v) ≥ t
    cap:  v ≤ 5

model lg ≔ Lg solved by InteriorPoint
";
    let out = run_on("MmsmClarabel", log, Inputs::default(), &[]).unwrap();
    assert!(close(scalar(&out, "t"), 5f64.ln(), 1e-6), "{:?}", out.tensors);
    assert!(close(scalar(&out, "v"), 5.0, 1e-6), "{:?}", out.tensors);
}

const GEO: &str = "definition Geo : NonlinearProgram, Optimisation

  max_{u ∈ ℝ, v ∈ ℝ, z ∈ ℝ}  z
  s.t.
    geo:     |z| ≤ u^{0.3} v^{0.7}
    budget:  u + v ≤ 2

model geo ≔ Geo solved by InteriorPoint
";

#[test]
fn clarabel_power_cone_is_the_weighted_geometric_mean() {
    let out = run_on("MmsmClarabel", GEO, Inputs::default(), &[]).unwrap();
    // the optimum splits the budget by the exponents: u = 0.6, v = 1.4, z = 0.6^0.3 1.4^0.7
    assert!(
        close(scalar(&out, "u"), 0.6, 1e-5) && close(scalar(&out, "v"), 1.4, 1e-5),
        "{:?}",
        out.tensors
    );
    assert!(close(scalar(&out, "z"), 1.0857629053796507, 1e-6), "{:?}", out.tensors);
}

#[test]
fn a_constraint_in_no_conic_form_is_e024_and_another_engine_refuses_a_norm() {
    let cases = [
        (
            FIT.replace("‖B x − y‖ ≤ t", "‖B x − y‖_Nuclear ≤ t"),
            "a norm NoMatNuclear is not a cone Clarabel takes: only the 2-norm (Frobenius for a matrix)",
        ),
        (
            GEO.replace("u^{0.3} v^{0.7}", "u^{0.3} v^{0.6}"),
            "a power cone needs exponents that add up to 1: 0.3 + 0.6",
        ),
        (
            GEO.replace("|z| ≤ u^{0.3} v^{0.7}", "‖z‖ ≥ u"),
            "the constraint is not a cone Clarabel takes (Language.md 8.5)",
        ),
        (
            GEO.replace("|z| ≤ u^{0.3} v^{0.7}", "e^{z} ≥ u"),
            "the constraint is not a cone Clarabel takes (Language.md 8.5)",
        ),
    ];
    for (src, why) in &cases {
        let err = run_on("MmsmClarabel", src, Inputs::default(), &[]).unwrap_err();
        assert_eq!(err.code, Some("E024"), "{err:?}");
        assert_eq!(err.text.to_string(), *why);
    }
    let err = run_on("MmsmReference", FIT, Inputs::default(), &[]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
}

#[test]
fn a_semidefinite_constraint_is_e013_until_an_engine_takes_it() {
    // λ_max of A as min t s.t. t I ⪰ A: deferred, Clarabel's semidefinite cone links a native LAPACK (Language.md 8.5)
    let src = "definition Top : SemidefiniteProgram, Optimisation

  let A = [ 2 1
            1 2 ]
  let I = [ 1 0
            0 1 ]
  min_{t ∈ ℝ}  t
  s.t.
    top:  t I ⪰ A

model top ≔ Top solved by InteriorPoint
";
    let err = run_on("MmsmClarabel", src, Inputs::default(), &[]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
    assert!(err.message.contains("TtPsdGreaterEqual"), "{}", err.message);
}

// ── argmin ─────────────────────────────────────────────────────────────────────────────────────────────────────────

fn rosenbrock(method: &str) -> String {
    format!(
        "definition Rosenbrock \"Rosenbrock\" : Nlp, Optimisation

  min_{{x, y ∈ ℝ}}  (1 − x)² + 100 (y − x²)²

model rosen ≔ Rosenbrock solved by {method}
  starting from x = −1.2, y = 1
"
    )
}

#[test]
fn argmin_rosenbrock_lbfgs_reaches_1_1_within_1e_6() {
    let out = run_on("MmsmArgmin", &rosenbrock("QuasiNewton"), Inputs::default(), &[]).unwrap();
    let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
    assert!((x - 1.0).abs() < 1e-6 && (y - 1.0).abs() < 1e-6, "({x}, {y})");
}

#[test]
fn argmin_rosenbrock_nelder_mead_reaches_1_1_within_1e_4() {
    let out = run_on("MmsmArgmin", &rosenbrock("NelderMead"), Inputs::default(), &[]).unwrap();
    let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
    assert!((x - 1.0).abs() < 1e-4 && (y - 1.0).abs() < 1e-4, "({x}, {y})");
}

/// Each quasi-Newton update with each line search (Language.md 8.6, choice settings): Rosenbrock's minimum (1, 1).
/// DFP keeps its inverse Hessian positive definite only under the curvature condition, which Backtracking (Armijo
/// alone) does not give: that pair is not one to use (docs/Providers.md).
#[test]
fn argmin_quasi_newton_updates_and_line_searches_reach_1_1() {
    for update in ["Lbfgs", "Bfgs", "Dfp"] {
        for ls in ["MoreThuente", "HagerZhang", "Backtracking"] {
            if (update, ls) == ("Dfp", "Backtracking") {
                continue;
            }
            let method = format!("QuasiNewton with ArgminQuasiNewton = {update}, ArgminLineSearch = {ls}");
            let out = run_on("MmsmArgmin", &rosenbrock(&method), Inputs::default(), &[]).unwrap();
            let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
            assert!(
                (x - 1.0).abs() < 1e-6 && (y - 1.0).abs() < 1e-6,
                "{method}: ({x}, {y}) {:?}",
                out.messages
            );
        }
    }
}

/// Gradient descent and conjugate gradient on the quadratic (x − 1)² + 10 (y − 2)² + x y, whose minimum solves
/// 2 (x − 1) + y = 0, 20 (y − 2) + x = 0: x = 0, y = 2.
#[test]
fn argmin_gradient_descent_and_conjugate_gradient_reach_the_minimum_of_a_quadratic() {
    for method in [
        "GradientDescent",
        "ConjugateGradient",
        "ConjugateGradient with ArgminLineSearch = HagerZhang",
    ] {
        let src = format!(
            "definition Bowl : Nlp, Optimisation

  min_{{x, y ∈ ℝ}}  (x − 1)² + 10 (y − 2)² + x y

model bowl ≔ Bowl solved by {method}
  starting from x = 0, y = 0
"
        );
        let out = run_on("MmsmArgmin", &src, Inputs::default(), &[]).unwrap();
        let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
        assert!(
            x.abs() < 1e-6 && (y - 2.0).abs() < 1e-6,
            "{method}: ({x}, {y}) {:?}",
            out.messages
        );
        let ls = if method.ends_with("HagerZhang") {
            "Hager-Zhang"
        } else {
            "Moré-Thuente"
        };
        assert!(
            out.messages[0].contains(&format!("{ls} line search")),
            "{:?}",
            out.messages
        );
    }
    let out = run_on("MmsmArgmin", &rosenbrock("ConjugateGradient"), Inputs::default(), &[]).unwrap();
    let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
    assert!(
        (x - 1.0).abs() < 1e-6 && (y - 1.0).abs() < 1e-6,
        "CG: ({x}, {y}) {:?}",
        out.messages
    );
}

/// Newton with the exact Hessian (hyper-dual numbers): one step to the minimum (0, 2) of a quadratic; on a function of
/// e^, log and √, the minimum (ln 2, 1, 0, 0).
#[test]
fn argmin_newton_steps_with_the_exact_hessian() {
    let bowl = "definition Bowl : Nlp, Optimisation

  min_{x, y ∈ ℝ}  (x − 1)² + 10 (y − 2)² + x y

model bowl ≔ Bowl solved by Newton
  starting from x = 5, y = −3
";
    let out = run_on("MmsmArgmin", bowl, Inputs::default(), &[]).unwrap();
    assert!(
        scalar(&out, "x").abs() < 1e-12 && (scalar(&out, "y") - 2.0).abs() < 1e-12,
        "{:?}",
        out.tensors
    );
    assert!(out.messages[0].ends_with(", 1 iterations"), "{:?}", out.messages);
    let mixed = "definition Mixed : Nlp, Optimisation

  min_{x, y, z, w ∈ ℝ}  e^{x} − 2 x + (y − 1)² + log(1 + z²) + √(1 + w²)

model mixed ≔ Mixed solved by Newton
  starting from x = 0, y = 0, z = 0.5, w = 0.5
";
    let out = run_on("MmsmArgmin", mixed, Inputs::default(), &[]).unwrap();
    let got = ["x", "y", "z", "w"].map(|n| scalar(&out, n));
    let want = [2f64.ln(), 1.0, 0.0, 0.0];
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-9, "{got:?} {:?}", out.messages);
    }
}

/// The trust region with each step, and SR1 in a trust region: Rosenbrock's minimum (1, 1), reached on the gradient
/// tolerance (Steihaug solves its subproblem to it).
#[test]
fn argmin_trust_region_and_sr1_reach_1_1() {
    for method in [
        "TrustRegion",
        "TrustRegion with ArgminTrustRegionStep = Dogleg",
        "QuasiNewton with ArgminQuasiNewton = Sr1",
    ] {
        let out = run_on("MmsmArgmin", &rosenbrock(method), Inputs::default(), &[]).unwrap();
        let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
        assert!(
            (x - 1.0).abs() < 1e-6 && (y - 1.0).abs() < 1e-6,
            "{method}: ({x}, {y}) {:?}",
            out.messages
        );
        // converged on the gradient, not stopped by ArgminMaxIters
        assert!(
            !out.messages[0].ends_with(" 10000 iterations"),
            "{method}: {:?}",
            out.messages
        );
    }
}

/// Gauss–Newton on `min ‖E‖²`: linear residuals give numpy's least squares; an exponential through exact data gives
/// its parameters; Rosenbrock written as a sum is not this form.
#[test]
fn argmin_gauss_newton_minimizes_a_squared_norm_of_residuals() {
    let fit = "definition Fit : Nlp, Optimisation

  let B = [ 1 2
            3 4
            5 6 ]
  let y ∈ ℝ^3
  min_{x ∈ ℝ^2}  ‖B x − y‖²

model fit ≔ Fit solved by GaussNewton
  where y = (1, 2, 2)
";
    let out = run_on("MmsmArgmin", fit, Inputs::default(), &[]).unwrap();
    let x = &out.tensors["x"].data;
    assert!(
        (x[0] + 2. / 3.).abs() < 1e-12 && (x[1] - 11. / 12.).abs() < 1e-12,
        "{x:?} {:?}",
        out.messages
    );
    // a nonlinear fit with zero residual: y = 2 e^{t/2} at t = 0, 1, 2, 3
    let growth = "definition Growth : Nlp, Optimisation

  let t ∈ ℝ^4,  y ∈ ℝ^4
  min_{a, b ∈ ℝ}  ‖a e^{b t} − y‖²

model growth ≔ Growth solved by GaussNewton
  where t = (0, 1, 2, 3),
        y = (2, 3.2974425414002564, 5.43656365691809, 8.963378140676129)
  starting from a = 1, b = 0
";
    let out = run_on("MmsmArgmin", growth, Inputs::default(), &[]).unwrap();
    let (a, b) = (scalar(&out, "a"), scalar(&out, "b"));
    assert!(
        (a - 2.0).abs() < 1e-9 && (b - 0.5).abs() < 1e-9,
        "({a}, {b}) {:?}",
        out.messages
    );
    let err = run_on("MmsmArgmin", &rosenbrock("GaussNewton"), Inputs::default(), &[]).unwrap_err();
    assert!(err.message.contains("min ‖E‖²"), "{}", err.message);
}

/// Particle swarm in a box: Rastrigin's global minimum (0, 0) among its many local ones; seeded by EngineSeed, so
/// the same run gives the same point.
#[test]
fn argmin_particle_swarm_finds_rastrigins_global_minimum_in_its_box() {
    let src = "definition Rastrigin : Nlp, Optimisation

  min_{x, y ∈ [−5.12, 5.12]}  20 + x² − 10 cos(6.283185307179586 x) + y² − 10 cos(6.283185307179586 y)

model rastrigin ≔ Rastrigin solved by ParticleSwarm
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
    assert!(x.abs() < 1e-3 && y.abs() < 1e-3, "({x}, {y}) {:?}", out.messages);
    let again = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    assert_eq!((scalar(&again, "x"), scalar(&again, "y")), (x, y));
    let err = run_on("MmsmArgmin", &rosenbrock("ParticleSwarm"), Inputs::default(), &[]).unwrap_err();
    assert!(
        err.message.contains("needs a finite lower and upper bound"),
        "{}",
        err.message
    );
}

/// Brent on the interval of one unknown: the minimum ln 2 of e^x − 2x on [0, 2].
#[test]
fn argmin_brent_minimizes_one_unknown_on_its_interval() {
    let src = "definition Dip : Nlp, Optimisation

  min_{x ∈ [0, 2]}  e^{x} − 2 x

model dip ≔ Dip solved by Brent
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    assert!((scalar(&out, "x") - 2f64.ln()).abs() < 1e-7, "{:?}", out.tensors);
    let two = "definition Two : Nlp, Optimisation

  min_{x, y ∈ [0, 2]}  (x − 1)² + (y − 1)²

model two ≔ Two solved by Brent
";
    let err = run_on("MmsmArgmin", two, Inputs::default(), &[]).unwrap_err();
    assert!(err.message.contains("takes one scalar unknown"), "{}", err.message);
}

#[test]
fn argmin_refuses_a_constrained_problem() {
    let src = corpus("energy_dispatch.math").replace("solved by InteriorPoint", "solved by QuasiNewton");
    let err = run_on("MmsmArgmin", &src, Inputs::default(), &[]).unwrap_err();
    assert!(
        err.message.contains("bounded domain") || err.message.contains("without constraints"),
        "{}",
        err.message
    );
}

// ── Pumpkin ────────────────────────────────────────────────────────────────────────────────────────────────────────

fn sub(i: usize) -> String {
    i.to_string()
        .chars()
        .map(|c| char::from_u32(0x2080 + c.to_digit(10).unwrap()).unwrap())
        .collect()
}

/// n queens, one per column: `qᵢ` is the row of the queen of column i.
fn queens(n: usize) -> String {
    let vars: Vec<String> = (1..=n).map(|i| format!("q{}", sub(i))).collect();
    let mut s = format!(
        "definition Queens{n} \"{n} queens\" : Cp, Optimisation\n\n  min_{{{} ∈ ℤ}}  0\n  s.t.\n",
        vars.join(", ")
    );
    for v in &vars {
        s.push_str(&format!("    1 ≤ {v} ≤ {n}\n"));
    }
    for i in 0..n {
        for j in i + 1..n {
            let d = j - i;
            s.push_str(&format!(
                "    {a} ≠ {b}\n    {a} − {b} ≠ {d}\n    {b} − {a} ≠ {d}\n",
                a = vars[i],
                b = vars[j]
            ));
        }
    }
    s.push_str(&format!(
        "\nmodel queens{n} ≔ Queens{n} solved by ConstraintProgramming\n"
    ));
    s
}

#[test]
fn pumpkin_8_queens_is_satisfiable_and_the_solution_holds() {
    let out = run_on("MmsmPumpkin", &queens(8), Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Satisfiable"));
    let q: Vec<i64> = (1..=8).map(|i| scalar(&out, &format!("q{}", sub(i))) as i64).collect();
    for i in 0..8 {
        assert!((1..=8).contains(&q[i]));
        for j in i + 1..8 {
            assert!(q[i] != q[j] && (q[i] - q[j]).abs() != (j - i) as i64, "{q:?}");
        }
    }
}

#[test]
fn pumpkin_3_queens_is_unsatisfiable() {
    let out = run_on("MmsmPumpkin", &queens(3), Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Unsatisfiable"));
    assert!(out.tensors.is_empty());
}

#[test]
fn pumpkin_optimises_a_linear_objective() {
    let src = "definition Knap \"Small knapsack\" : Cp, Optimisation

  max_{a, b ∈ ℤ}  3a + 2b
  s.t.
    0 ≤ a ≤ 5
    0 ≤ b ≤ 5
    room:  2a + b ≤ 7

model knap ≔ Knap solved by ConstraintProgramming
";
    let out = run_on("MmsmPumpkin", src, Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Optimal"));
    // a = 1, b = 5 gives 13; a = 2, b = 3 gives 12; a = 3, b = 1 gives 11
    assert_eq!(scalar(&out, "objective"), 13.0);
}

/// Phase 2, section 2: four tasks on one resource of capacity 2. Area 3·1 + 2·1 + 2·2 + 1·1 = 10, so M ≥ 10 / 2 = 5;
/// C in [0, 2), A in [2, 5), B in [2, 4), D in [4, 5) reaches it. The horizon H = Σ durations bounds the domains.
const SCHEDULE: &str = "definition Scheduling \"Four tasks on one resource of capacity 2\" : Cp, Optimisation

  let T = {A, B, C, D}
  let dur, dem ∈ ℤ₊^T,  cap ∈ ℤ₊,  H ∈ ℤ₊

  min_{start ∈ ℤ^T, 0 ≤ start ≤ H, M ∈ ℤ, 0 ≤ M ≤ H}  M
  s.t.
    ends:      start_t + dur_t ≤ M        ∀ t ∈ T
    resource:  cumulative(start; duration = dur, demand = dem, capacity = cap)

model schedule ≔ Scheduling solved by ConstraintProgramming
  where dur = (3, 2, 2, 1),  dem = (1, 1, 2, 1),  cap = 2,  H = 8
";

#[test]
fn pumpkin_cumulative_schedule_ends_at_5_within_capacity() {
    let out = run_on("MmsmPumpkin", SCHEDULE, Inputs::default(), &["start", "M"]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Optimal"), "{:?}", out.messages);
    assert_eq!(scalar(&out, "objective"), 5.0);
    let start = &out.tensors["start"].data;
    let (dur, dem) = ([3.0, 2.0, 2.0, 1.0], [1.0, 1.0, 2.0, 1.0]);
    // an independent check of the plan: every task ends by 5, and at no instant the running demands exceed 2
    for t in 0..4 {
        assert!(start[t] >= 0.0 && start[t] + dur[t] <= 5.0, "{start:?}");
    }
    for instant in 0..5 {
        let load: f64 = (0..4)
            .filter(|&t| start[t] <= instant as f64 && (instant as f64) < start[t] + dur[t])
            .map(|t| dem[t])
            .sum();
        assert!(load <= 2.0, "instant {instant}: demand {load} with starts {start:?}");
    }
}

#[test]
fn cumulative_is_refused_by_an_engine_without_it() {
    let err = run_on("MmsmClarabel", SCHEDULE, Inputs::default(), &[]).unwrap_err();
    assert!(err.message.contains("TtCumulative"), "{err:?}");
}

#[test]
fn cumulative_with_data_of_another_length_is_an_error_not_a_panic() {
    // one duration for four tasks: Pumpkin would panic on the lengths, the provider stops first
    let src = SCHEDULE.replace("duration = dur", "duration = cap");
    let err = run_on("MmsmPumpkin", &src, Inputs::default(), &[]).unwrap_err();
    assert!(err.message.contains("4 starts, 1 durations and 4 demands"), "{err:?}");
    assert_eq!(err.record.as_deref(), Some("Scheduling_resource"));
}

/// Phase 3, 2-ter f: `all_different` on four workers' tasks, weighted: the brute force over the 24 permutations with
/// a₁ ≥ 2 gives 21 at (2, 1, 3, 4).
#[test]
fn pumpkin_all_different_assignment_is_21_at_2_1_3_4() {
    let src = "definition Assign : Cp, Optimisation

  let W = {w1, w2, w3, w4}
  let c ∈ ℤ₊^W

  min_{a ∈ ℤ^W, 1 ≤ a ≤ 4}  Σ_{w∈W} c_w a_w
  s.t.
    first:     a_{w1} ≥ 2
    distinct:  all_different(a)

model assign ≔ Assign solved by ConstraintProgramming
  where c = (4, 3, 2, 1)
";
    let out = run_on("MmsmPumpkin", src, Inputs::default(), &["a"]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Optimal"), "{:?}", out.messages);
    assert_eq!(scalar(&out, "objective"), 21.0);
    assert_eq!(out.tensors["a"].data, vec![2.0, 1.0, 3.0, 4.0]);
}

/// `disjunctive`: three tasks of 3, 2 and 4 on one machine end at 9, one after another.
#[test]
fn pumpkin_disjunctive_tasks_do_not_overlap_and_end_at_9() {
    let src = "definition Machine : Cp, Optimisation

  let T = {A, B, C}
  let d ∈ ℤ₊^T

  min_{s ∈ ℤ^T, 0 ≤ s ≤ 20, e ∈ ℤ, 0 ≤ e ≤ 30}  e
  s.t.
    ends:    s_t + d_t ≤ e        ∀ t ∈ T
    single:  disjunctive(s; duration = d)

model machine ≔ Machine solved by ConstraintProgramming
  where d = (3, 2, 4)
";
    let out = run_on("MmsmPumpkin", src, Inputs::default(), &["s", "e"]).unwrap();
    assert_eq!(scalar(&out, "objective"), 9.0, "{:?}", out.messages);
    let s = &out.tensors["s"].data;
    let d = [3.0, 2.0, 4.0];
    for i in 0..3 {
        for j in i + 1..3 {
            assert!(s[i] + d[i] <= s[j] || s[j] + d[j] <= s[i], "{s:?}");
        }
    }
    let err = run_on("MmsmClarabel", src, Inputs::default(), &[]).unwrap_err();
    assert!(err.message.contains("TtDisjunctive"), "{err:?}");
}

/// Products and absolute values of integer unknowns get auxiliary variables: x y = 12 with |x − y| least is a pair
/// of neighbours, 3 and 4; x² + y² = 25 on ℕ with x > y is (4, 3). `e^` is refused at compile, a power that is not
/// whole at the run.
#[test]
fn pumpkin_takes_products_and_absolute_values_of_the_unknowns() {
    let src = "definition Factor : Cp, Optimisation

  min_{x, y ∈ ℤ}  |x − y|
  s.t.
    xrange:   1 ≤ x ≤ 12
    range:    −12 ≤ y ≤ 12
    product:  x y = 12

model factor ≔ Factor solved by ConstraintProgramming
";
    let out = run_on("MmsmPumpkin", src, Inputs::default(), &[]).unwrap();
    let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
    assert_eq!((x * y, (x - y).abs()), (12.0, 1.0), "({x}, {y}) {:?}", out.messages);
    assert_eq!(scalar(&out, "objective"), 1.0);
    let squares = "definition Squares : Cp, Optimisation

  min_{x, y ∈ ℤ}  0
  s.t.
    xrange:  0 ≤ x ≤ 5
    yrange:  0 ≤ y ≤ 5
    circle:  x² + y² = 25
    order:   x > y
    inside:  x y ≥ 1

model squares ≔ Squares solved by ConstraintProgramming
";
    let out = run_on("MmsmPumpkin", squares, Inputs::default(), &[]).unwrap();
    assert_eq!((scalar(&out, "x"), scalar(&out, "y")), (4.0, 3.0), "{:?}", out.messages);
    let exp = src.replace("x y = 12", "e^{x} ≤ 12");
    let err = run_on("MmsmPumpkin", &exp, Inputs::default(), &[]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
    assert!(err.message.contains("TtTensorExp"), "{err:?}");
    let root = src.replace("x y = 12", "x^{0.5} ≤ 3");
    let err = run_on("MmsmPumpkin", &root, Inputs::default(), &[]).unwrap_err();
    assert!(
        err.message
            .contains("Pumpkin takes whole powers of the unknowns: given 0.5"),
        "{err:?}"
    );
}

/// Phase 3, 2-ter f (2): `c[a]` at an index of the unknowns (1-based) and `max`/`min` of them. Three workers on three
/// tasks, worker 1 at cost p[x], 2 at q[y], 3 at r[z]: the brute force over the 6 assignments gives 6 as the least
/// largest cost and 3 as the largest least cost.
const BOTTLENECK: &str = "definition Bottleneck : Cp, Optimisation

  let p, q, r ∈ ℤ₊^3

  min_{x, y, z ∈ ℤ}  max(p[x], q[y], r[z])
  s.t.
    xs:  1 ≤ x ≤ 3
    ys:  1 ≤ y ≤ 3
    zs:  1 ≤ z ≤ 3
    xy:  x ≠ y
    yz:  y ≠ z
    xz:  x ≠ z

model bottleneck ≔ Bottleneck solved by ConstraintProgramming
  where p = (4, 2, 8),  q = (4, 3, 7),  r = (3, 1, 6)
";

#[test]
fn pumpkin_element_at_an_unknown_index_and_max_min_of_the_unknowns() {
    let (p, q, r): ([f64; 3], [f64; 3], [f64; 3]) = ([4.0, 2.0, 8.0], [4.0, 3.0, 7.0], [3.0, 1.0, 6.0]);
    let at = |out: &Outputs| {
        let k = |n: &str| scalar(out, n) as usize - 1;
        (p[k("x")], q[k("y")], r[k("z")])
    };
    let out = run_on("MmsmPumpkin", BOTTLENECK, Inputs::default(), &[]).unwrap();
    assert_eq!(scalar(&out, "objective"), 6.0, "{:?}", out.messages);
    let (a, b, c) = at(&out);
    assert_eq!(a.max(b).max(c), 6.0);
    let maxmin = BOTTLENECK.replace("min_{x, y, z ∈ ℤ}  max(", "max_{x, y, z ∈ ℤ}  min(");
    let out = run_on("MmsmPumpkin", &maxmin, Inputs::default(), &[]).unwrap();
    assert_eq!(scalar(&out, "objective"), 3.0, "{:?}", out.messages);
    let (a, b, c) = at(&out);
    assert_eq!(a.min(b).min(c), 3.0);
    // another engine: max of the unknowns is refused at compile, an index of the unknowns at the run
    let clarabel = BOTTLENECK.replace("ConstraintProgramming", "InteriorPoint");
    let err = run_on("MmsmClarabel", &clarabel, Inputs::default(), &[]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
    let element = "definition Pick : LinearProgram, Optimisation

  let p ∈ ℝ^3

  min_{x ∈ ℝ}  p[x]
  s.t.
    xs:  1 ≤ x ≤ 3

model pick ≔ Pick solved by InteriorPoint
  where p = (4, 2, 8)
";
    let err = run_on("MmsmClarabel", element, Inputs::default(), &[]).unwrap_err();
    assert!(
        err.message
            .contains("an index of the unknowns: only a CP engine takes it"),
        "{err:?}"
    );
}

/// Phase 3, 2-ter f (3): clauses on reified relations. Of x, y in 0..5 with one of them 1 and x ≠ y, the largest sum
/// is 6; the clauses p ∨ q, ¬p ∨ r, ¬q ∨ ¬r on 𝔹 have their least model (0, 1, 0), as the brute force; a ∧ inside a
/// ∨ gives y − x at most 5, at (0, 5).
#[test]
fn pumpkin_posts_clauses_on_reified_relations() {
    let either = "definition Either : Cp, Optimisation

  max_{x, y ∈ ℤ}  x + y
  s.t.
    xs:      0 ≤ x ≤ 5
    ys:      0 ≤ y ≤ 5
    either:  x = 1 ∨ y = 1
    apart:   ¬(x = y)

model either ≔ Either solved by ConstraintProgramming
";
    let out = run_on("MmsmPumpkin", either, Inputs::default(), &[]).unwrap();
    let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
    assert_eq!(scalar(&out, "objective"), 6.0, "{:?}", out.messages);
    assert!((x == 1.0 || y == 1.0) && x != y, "({x}, {y})");
    let boolean = "definition Sat : Cp, Optimisation

  min_{p, q, r ∈ 𝔹}  p + q + r
  s.t.
    one:    p ∨ q
    two:    ¬p ∨ r
    three:  ¬q ∨ ¬r

model sat ≔ Sat solved by ConstraintProgramming
";
    let out = run_on("MmsmPumpkin", boolean, Inputs::default(), &[]).unwrap();
    assert_eq!(scalar(&out, "objective"), 1.0, "{:?}", out.messages);
    assert_eq!(["p", "q", "r"].map(|n| scalar(&out, n)), [0.0, 1.0, 0.0]);
    let nested = "definition Nested : Cp, Optimisation

  max_{x, y ∈ ℤ}  y − x
  s.t.
    xs:    0 ≤ x ≤ 5
    ys:    0 ≤ y ≤ 5
    pick:  (x ≤ 1 ∧ y ≥ 4) ∨ x ≥ 4

model nested ≔ Nested solved by ConstraintProgramming
";
    let out = run_on("MmsmPumpkin", nested, Inputs::default(), &[]).unwrap();
    assert_eq!(scalar(&out, "objective"), 5.0, "{:?}", out.messages);
    assert_eq!((scalar(&out, "x"), scalar(&out, "y")), (0.0, 5.0));
    let err = run_on(
        "MmsmClarabel",
        &either.replace("ConstraintProgramming", "InteriorPoint"),
        Inputs::default(),
        &[],
    )
    .unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
}

/// Tables: `a ∈ T`, a row of T, and `a ∉ X`. With weights (3, 1, 2) the rows give 11, 14, 12, 7: the best is 14 at
/// (3, 1, 2), and 12 at (2, 2, 2) once that row is excluded. A scalar membership in a clause: s ∈ (3, 7) or s = 0,
/// largest 7.
#[test]
fn pumpkin_tables_and_negative_tables() {
    let src = "definition Rows : Cp, Optimisation

  let T = [ 1 2 3
            3 1 2
            2 2 2
            0 5 1 ]
  let w ∈ ℤ₊^3

  max_{a ∈ ℤ^3, 0 ≤ a ≤ 5}  w · a
  s.t.
    allowed:  a ∈ T

model rows ≔ Rows solved by ConstraintProgramming
  where w = (3, 1, 2)
";
    let out = run_on("MmsmPumpkin", src, Inputs::default(), &["a"]).unwrap();
    assert_eq!(scalar(&out, "objective"), 14.0, "{:?}", out.messages);
    assert_eq!(out.tensors["a"].data, vec![3.0, 1.0, 2.0]);
    let excluded = src
        .replace("    allowed:  a ∈ T\n", "    allowed:  a ∈ T\n    exclude:  a ∉ X\n")
        .replace("  let w ∈ ℤ₊^3\n", "  let w ∈ ℤ₊^3\n  let X = [ 3 1 2 ]\n");
    let out = run_on("MmsmPumpkin", &excluded, Inputs::default(), &["a"]).unwrap();
    assert_eq!(scalar(&out, "objective"), 12.0, "{:?}", out.messages);
    assert_eq!(out.tensors["a"].data, vec![2.0, 2.0, 2.0]);
    let scalar_in = "definition Pick : Cp, Optimisation

  let v ∈ ℤ₊^2

  max_{s ∈ ℤ}  s
  s.t.
    range:  0 ≤ s ≤ 10
    pick:   s ∈ v ∨ s = 0

model pick ≔ Pick solved by ConstraintProgramming
  where v = (3, 7)
";
    let out = run_on("MmsmPumpkin", scalar_in, Inputs::default(), &[]).unwrap();
    assert_eq!(scalar(&out, "objective"), 7.0, "{:?}", out.messages);
    let err = run_on(
        "MmsmClarabel",
        &src.replace("ConstraintProgramming", "InteriorPoint"),
        Inputs::default(),
        &[],
    )
    .unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
}

/// Phase 3, 2-ter f (4), Decisions.md V6: every solution, each unknown with an axis more. 6 queens have 4 solutions,
/// each checked here and all distinct; 8 queens have 92, cut at CpMaxSolutions; a vector unknown keeps its axis
/// after the one of the solutions; 3 queens have none; a model with an objective is refused.
#[test]
fn pumpkin_lists_all_solutions_along_a_first_axis() {
    let all = |n: usize, extra: &str| {
        queens(n).replace(
            "solved by ConstraintProgramming\n",
            &format!("solved by ConstraintProgramming with CpAllSolutions = 1{extra}\n"),
        )
    };
    let out = run_on("MmsmPumpkin", &all(6, ""), Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("AllSolutions"), "{:?}", out.messages);
    let cols: Vec<Vec<f64>> = (1..=6)
        .map(|i| out.tensors[&format!("q{}", sub(i))].data.clone())
        .collect();
    assert!(cols.iter().all(|c| c.len() == 4), "{:?}", out.tensors);
    let mut seen = Vec::new();
    for k in 0..4 {
        let q: Vec<i64> = cols.iter().map(|c| c[k] as i64).collect();
        for i in 0..6 {
            for j in i + 1..6 {
                assert!(
                    q[i] != q[j] && (q[i] - q[j]).abs() != (j - i) as i64,
                    "solution {k}: {q:?}"
                );
            }
        }
        assert!(!seen.contains(&q), "{q:?} twice");
        seen.push(q);
    }
    let out = run_on("MmsmPumpkin", &all(8, ", CpMaxSolutions = 3"), Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("SomeSolutions"));
    assert_eq!(out.tensors["q₁"].shape, vec![3]);
    let out = run_on("MmsmPumpkin", &all(3, ""), Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Unsatisfiable"));
    assert!(out.tensors.is_empty());
    let perms = "definition Perm : Cp, Optimisation

  min_{a ∈ ℤ^3, 1 ≤ a ≤ 3}  0
  s.t.
    distinct:  all_different(a)

model perm ≔ Perm solved by ConstraintProgramming with CpAllSolutions = 1
";
    let out = run_on("MmsmPumpkin", perms, Inputs::default(), &["a"]).unwrap();
    assert_eq!(out.status.as_deref(), Some("AllSolutions"));
    assert_eq!(out.tensors["a"].shape, vec![6, 3]);
    let mut rows: Vec<Vec<i64>> = out.tensors["a"]
        .data
        .chunks(3)
        .map(|r| r.iter().map(|v| *v as i64).collect())
        .collect();
    rows.sort();
    assert_eq!(
        rows,
        vec![
            vec![1, 2, 3],
            vec![1, 3, 2],
            vec![2, 1, 3],
            vec![2, 3, 1],
            vec![3, 1, 2],
            vec![3, 2, 1]
        ]
    );
    let goal = "definition Goal : Cp, Optimisation

  min_{x ∈ ℤ}  x
  s.t.
    range:  0 ≤ x ≤ 3

model goal ≔ Goal solved by ConstraintProgramming with CpAllSolutions = 1
";
    let err = run_on("MmsmPumpkin", goal, Inputs::default(), &[]).unwrap_err();
    assert!(
        err.message
            .contains("CpAllSolutions lists the solutions of a model without an objective"),
        "{err:?}"
    );
}

/// `max` and `min` of known values in any engine: the reference executor.
#[test]
fn reference_max_and_min_of_data() {
    let src = "definition Extremes : LinearAlgebra, Analysis

  let v ∈ ℝ^4
  hi ≔ max(v)
  lo ≔ min(v, −2, 7)

model extremes ≔ Extremes
  where v = (1.5, −1, 4, 0)
";
    let out = run_on("MmsmReference", src, Inputs::default(), &["hi", "lo"]).unwrap();
    assert_eq!((scalar(&out, "hi"), scalar(&out, "lo")), (4.0, -2.0));
}

/// Phase 3, 2-ter h: the small gaps of the language. A tuple of expressions is a vector, `π` a constant (a declared
/// `π` wins), `x[k]` with a scalar index the element at position k (1-based), `a^b` with an exponent of data.
#[test]
fn reference_tuple_pi_scalar_index_and_power() {
    let src = "definition Gaps : LinearAlgebra, Analysis

  let a, b, r, k ∈ ℝ
  let W ∈ ℝ^4
  n ≔ ‖(a − 1, 2 b)‖
  v ≔ (a, W, 1)
  c ≔ 2 π r
  w ≔ W[3]
  u ≔ W[k]
  p ≔ a^b

model gaps ≔ Gaps
  where a = 4, b = 2, r = 1, k = 2, W = (1.5, 2.5, 3.5, 4.5)
";
    let out = run_on("MmsmReference", src, Inputs::default(), &["n", "v", "c", "w", "u", "p"]).unwrap();
    assert_eq!(scalar(&out, "n"), 5.0);
    assert_eq!(out.tensors["v"].shape, vec![6]);
    assert_eq!(out.tensors["v"].data, vec![4.0, 1.5, 2.5, 3.5, 4.5, 1.0]);
    assert!(close(scalar(&out, "c"), 2.0 * std::f64::consts::PI, 1e-15));
    assert_eq!((scalar(&out, "w"), scalar(&out, "u")), (3.5, 2.5));
    assert_eq!(scalar(&out, "p"), 16.0);
    // a declared π is the definition's own symbol
    let own = src
        .replace("let a, b, r, k ∈ ℝ", "let a, b, r, k, π ∈ ℝ")
        .replace("r = 1,", "r = 1, π = 3,");
    let out = run_on("MmsmReference", &own, Inputs::default(), &["c"]).unwrap();
    assert_eq!(scalar(&out, "c"), 6.0);
    // a position outside 1 to 4
    let out_of = src.replace("k = 2", "k = 5");
    let err = run_on("MmsmReference", &out_of, Inputs::default(), &["u"]).unwrap_err();
    assert!(
        err.message.contains("the index 5 is not a position from 1 to 4"),
        "{err:?}"
    );
}

/// `π` in a bound of a domain is the number: Brent finds the minimum of cos θ on [0, 2π] at π.
#[test]
fn argmin_pi_in_the_bounds_of_a_domain() {
    let src = "definition Turn : Nlp, Optimisation

  min_{θ ∈ [0, 2π]}  cos(θ)

model turn ≔ Turn solved by Brent
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    assert!(
        close(scalar(&out, "θ"), std::f64::consts::PI, 1e-6),
        "{}",
        scalar(&out, "θ")
    );
}

/// The residuals of Rosenbrock written as a tuple: GaussNewton reaches (1, 1); an unknown in an exponent: 2^x − x
/// is least at x = −ln(ln 2)/ln 2.
#[test]
fn argmin_tuple_of_residuals_and_power_of_an_unknown() {
    let src = "definition Rosen : Nlp, Optimisation

  min_{x, y ∈ ℝ}  ‖(1 − x, 10 (y − x²))‖²

model rosen ≔ Rosen solved by GaussNewton
  starting from x = −1.2, y = 1
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    assert!(
        close(scalar(&out, "x"), 1.0, 1e-6) && close(scalar(&out, "y"), 1.0, 1e-6),
        "{:?}",
        out.tensors
    );
    let src = "definition Exp2 : Nlp, Optimisation

  min_{x ∈ ℝ}  2^x − x

model exp2 ≔ Exp2 solved by QuasiNewton
  starting from x = 0
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    let l2 = 2f64.ln();
    assert!(close(scalar(&out, "x"), -l2.ln() / l2, 1e-6), "{}", scalar(&out, "x"));
}

/// Several bounds after one domain, each on the unknown it names; a tuple of unknowns in a table.
#[test]
fn pumpkin_several_bounds_after_a_domain_and_a_tuple_in_a_table() {
    let src = "definition Box : Nlp, Optimisation

  max_{x, y ∈ ℤ, 0 ≤ x ≤ 9, −12 ≤ y ≤ 12}  x − y

model box ≔ Box solved by ConstraintProgramming
";
    let out = run_on("MmsmPumpkin", src, Inputs::default(), &[]).unwrap();
    assert_eq!((scalar(&out, "x"), scalar(&out, "y")), (9.0, -12.0));
    let src = "definition Half : Nlp, Optimisation

  max_{x ∈ ℤ, 0 ≤ x, x ≤ 9}  x

model half ≔ Half solved by ConstraintProgramming
";
    let out = run_on("MmsmPumpkin", src, Inputs::default(), &[]).unwrap();
    assert_eq!(scalar(&out, "x"), 9.0);
    let src = "definition Rows : Nlp, Optimisation

  let T ∈ ℝ^{3×2}
  max_{x, y ∈ ℤ, 0 ≤ x ≤ 9, 0 ≤ y ≤ 9}  x + 2 y
  s.t.
    (x, y) ∈ T

model rows ≔ Rows solved by ConstraintProgramming
  where T = [1 5; 4 4; 9 1]
";
    let out = run_on("MmsmPumpkin", src, Inputs::default(), &[]).unwrap();
    assert_eq!((scalar(&out, "x"), scalar(&out, "y")), (4.0, 4.0));
}

/// Phase 3, 2-bis a: the element-wise functions from the text, on a vector of data, against the values of the
/// standard library; the two-operand ones in order, the parameters by name.
#[test]
fn reference_element_wise_functions() {
    let src = "definition Fns : LinearAlgebra, Analysis

  let x ∈ ℝ^3
  let y ∈ ℝ^3
  t ≔ tan(x)
  ac ≔ arccos(x)
  ah ≔ asinh(x)
  ef ≔ erf(x)
  l2 ≔ log2(y)
  r ≔ round(y)
  s ≔ sign(x)
  rs ≔ rsqrt(y)
  c ≔ clamp(y; lower = 1, upper = 2)
  ht ≔ hardtanh(x)
  e ≔ ELU(x; alpha = 0.5)
  lr ≔ leaky_relu(x)
  a2 ≔ atan2(x, y)
  fm ≔ fmod(y, 2)
  rm ≔ remainder(−y, 2)
  mx ≔ maximum(x, 0)

model fns ≔ Fns
  where x = (−0.5, 0, 0.25), y = (0.5, 2.5, 3.5)
";
    let names = [
        "t", "ac", "ah", "ef", "l2", "r", "s", "rs", "c", "ht", "e", "lr", "a2", "fm", "rm", "mx",
    ];
    let out = run_on("MmsmReference", src, Inputs::default(), &names).unwrap();
    let (x, y) = ([-0.5f64, 0.0, 0.25], [0.5f64, 2.5, 3.5]);
    let each = |f: &dyn Fn(usize) -> f64| (0..3).map(f).collect::<Vec<f64>>();
    let expected: Vec<(&str, Vec<f64>)> = vec![
        ("t", each(&|i| x[i].tan())),
        ("ac", each(&|i| x[i].acos())),
        ("ah", each(&|i| x[i].asinh())),
        ("ef", vec![-0.520_499_877_813_046_5, 0.0, 0.276_326_390_168_236_9]),
        ("l2", each(&|i| y[i].log2())),
        ("r", vec![0.0, 2.0, 4.0]),
        ("s", vec![-1.0, 0.0, 1.0]),
        ("rs", each(&|i| 1.0 / y[i].sqrt())),
        ("c", vec![1.0, 2.0, 2.0]),
        ("ht", vec![-0.5, 0.0, 0.25]),
        ("e", vec![0.5 * (-0.5f64).exp_m1(), 0.0, 0.25]),
        ("lr", vec![-0.005, 0.0, 0.25]),
        ("a2", each(&|i| x[i].atan2(y[i]))),
        ("fm", vec![0.5, 0.5, 1.5]),
        ("rm", vec![1.5, 1.5, 0.5]),
        ("mx", vec![0.0, 0.0, 0.25]),
    ];
    for (name, want) in expected {
        let got = &out.tensors[name].data;
        assert_eq!(got.len(), want.len(), "{name}");
        assert!(
            got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-15),
            "{name}: {got:?}, expected {want:?}"
        );
    }
}

/// argmin's Newton method on functions of 2-bis a: the exact Hessian of cosh and asinh reaches the minimum of
/// cosh(x − 2) + (asinh(y) − 1)² at (2, sinh 1); Clarabel does not run them.
#[test]
fn argmin_newton_on_element_wise_functions() {
    let src = "definition Fns : Nlp, Optimisation

  min_{x, y ∈ ℝ}  cosh(x − 2) + (asinh(y) − 1)²

model fns ≔ Fns solved by Newton
  starting from x = 0.5, y = 0.5
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    assert!(
        close(scalar(&out, "x"), 2.0, 1e-8) && close(scalar(&out, "y"), 1f64.sinh(), 1e-8),
        "{:?}",
        out.tensors
    );
    let err = run_on("MmsmClarabel", src, Inputs::default(), &[]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
}

/// Phase 3, 2-bis b: booleans. A comparison inside an expression is a boolean, returned as 1 and 0; `where` picks a
/// side, `𝟙` makes a number, the bits of integers and the logic of booleans (Language.md 8.4).
#[test]
fn reference_booleans() {
    let src = "definition Bools : LinearAlgebra, Analysis

  let x ∈ ℝ^3
  let y ∈ ℝ^3
  let k ∈ ℤ^3
  g ≔ x > 0
  le ≔ x ≤ y
  ne ≔ x ≠ y
  w ≔ where(x > 0, x, 0.1 x)
  n ≔ ¬(x > 0) ∧ y = 0
  o ≔ xor(x < 0, y > 0)
  i ≔ 2 𝟙(x ≥ 0)
  c ≔ −1 < x ≤ 0
  ba ≔ bitwise_and(k, 3)
  bn ≔ bitwise_not(k)
  bb ≔ bitwise_or(x > 0, y > 0)
  bm ≔ bitwise_not(x > 0)
  wb ≔ where(y > 0, x < 0, x > 0)
  nan ≔ isnan(log(x))
  inf ≔ isinf(log(y))

model bools ≔ Bools
  where x = (−1, 0, 2), y = (0, 0, 3), k = (6, 3, 5)
";
    let names = [
        "g", "le", "ne", "w", "n", "o", "i", "c", "ba", "bn", "bb", "bm", "wb", "nan", "inf",
    ];
    let out = run_on("MmsmReference", src, Inputs::default(), &names).unwrap();
    let expected: Vec<(&str, Vec<f64>)> = vec![
        ("g", vec![0.0, 0.0, 1.0]),
        ("le", vec![1.0, 1.0, 1.0]),
        ("ne", vec![1.0, 0.0, 1.0]),
        ("w", vec![-0.1, 0.0, 2.0]),
        ("n", vec![1.0, 1.0, 0.0]),
        ("o", vec![1.0, 0.0, 1.0]),
        ("i", vec![0.0, 2.0, 2.0]),
        ("c", vec![0.0, 1.0, 0.0]),
        ("ba", vec![2.0, 3.0, 1.0]),
        ("bn", vec![-7.0, -4.0, -6.0]),
        ("bb", vec![0.0, 0.0, 1.0]),
        ("bm", vec![1.0, 1.0, 0.0]),
        ("wb", vec![0.0, 0.0, 0.0]),
        ("nan", vec![1.0, 0.0, 0.0]),
        ("inf", vec![1.0, 1.0, 0.0]),
    ];
    for (name, want) in expected {
        let got = &out.tensors[name].data;
        assert!(
            got.len() == want.len() && got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-12),
            "{name}: {got:?} ≠ {want:?}"
        );
    }
    // Clarabel takes no boolean
    let err = run_on("MmsmClarabel", src, Inputs::default(), &["g"]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
}

/// Phase 3, 2-bis b: `where` has the derivative of the side chosen at the point: BFGS from x = 2 stays on the side
/// x > 1, where (x − 3)² is least at 3.
#[test]
fn argmin_where_takes_the_side_at_the_point() {
    let src = "definition Piecewise : Nlp, Optimisation

  min_{x ∈ ℝ}  where(x > 1, (x − 3)², 4 − x)

model piecewise ≔ Piecewise solved by QuasiNewton
  starting from x = 2
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    assert!(close(scalar(&out, "x"), 3.0, 1e-6), "{:?}", out.tensors);
}

/// Phase 3, 2-bis b: a right side with `where`: ẋ = −x while x > 0.5, then −2x; x(2) = 0.5 e^{−2(2 − ln 2)}.
#[test]
fn diffsol_where_on_the_right_side() {
    let src = "definition Switch : ODEs, Analysis

  let t ∈ [0, 2]
  let x ∈ ℝ

  ẋ = where(x > 0.5, −x, −2 x)

model switch ≔ Switch solved by OdeBdf
  starting from x = 1
";
    let want = 0.5 * (-2.0 * (2.0 - 2f64.ln())).exp();
    for method in ["OdeBdf", "OdeRungeKutta"] {
        let out = run_on("MmsmDiffsol", &src.replace("OdeBdf", method), Inputs::default(), &[]).unwrap();
        let x = &out.tensors["x"].data;
        let last = x[x.len() - 1];
        assert!((last - want).abs() < 1e-4, "{method}: {last} ≠ {want}");
    }
}

// ── diffsol ────────────────────────────────────────────────────────────────────────────────────────────────────────

const OSCILLATOR: &str = "definition Oscillator \"Damped oscillator\" : ODEs, Analysis

  let ζ ∈ [0, 1],  ωₙ ∈ ℝ₊
  let t ∈ [0, 10]
  let x, v ∈ ℝ

  ẋ = v
  v̇ = −2 ζ ωₙ v − ωₙ² x

model osc ≔ Oscillator solved by OdeRungeKutta
  where ζ = 0.12,  ωₙ = 4
  starting from x = 1, v = 0
";

fn oscillator_closed_form(t: f64) -> f64 {
    // x(0) = 1, ẋ(0) = 0: x = e^{−ζωt} (cos ω_d t + ζω/ω_d sin ω_d t)
    let (z, w) = (0.12f64, 4.0f64);
    let wd = w * (1.0 - z * z).sqrt();
    (-z * w * t).exp() * ((wd * t).cos() + z * w / wd * (wd * t).sin())
}

fn check_oscillator(method: &str) {
    check_oscillator_within(method, 1e-6);
}

fn check_oscillator_within(method: &str, tolerance: f64) {
    let src = OSCILLATOR.replace("OdeRungeKutta", method);
    let out = run_on("MmsmDiffsol", &src, Inputs::default(), &[]).unwrap();
    let (t, x) = (&out.tensors["t"], &out.tensors["x"]);
    assert_eq!(t.data.len(), 101);
    assert_eq!(x.data.len(), t.data.len());
    assert_eq!((t.data[0], t.data[100]), (0.0, 10.0));
    let worst = t
        .data
        .iter()
        .zip(&x.data)
        .map(|(t, x)| (x - oscillator_closed_form(*t)).abs())
        .fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) });
    assert!(worst < tolerance, "{method}: largest error {worst:e}");
}

#[test]
fn diffsol_oscillator_runge_kutta_matches_the_closed_form() {
    check_oscillator("OdeRungeKutta");
}

#[test]
fn diffsol_oscillator_bdf_matches_the_closed_form() {
    check_oscillator("OdeBdf");
}

/// Phase 3, 2-ter g (1): SDIRK with each tableau of the choice `OdeScheme`. TR-BDF2 is of order 2: at the seed's
/// rtol 1e-10 it takes tens of thousands of steps, so it runs here at 1e-7, within 1e-4 of the closed form.
#[test]
fn diffsol_oscillator_sdirk_matches_the_closed_form() {
    check_oscillator_within("OdeSdirk with OdeRelTol = 1e-7, OdeAbsTol = 1e-9", 1e-4);
    check_oscillator("OdeSdirk with OdeScheme = Esdirk34");
}

// ── engine settings (`with`, Language.md 8.6) ─────────────────────────────────────────────────────────────────────

#[test]
fn a_setting_of_with_replaces_the_seed_default_for_that_model_only() {
    // 3 iterations of L-BFGS from (−1.2, 1) are far from the minimum; the seed's default reaches it (test above)
    let src = rosenbrock("QuasiNewton with ArgminMaxIters = 3");
    let out = run_on("MmsmArgmin", &src, Inputs::default(), &[]).unwrap();
    let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
    assert!(
        (x - 1.0).abs() > 1e-3 || (y - 1.0).abs() > 1e-3,
        "({x}, {y}) after 3 iterations"
    );
    assert!(
        out.messages.iter().any(|m| m.ends_with(", 3 iterations")),
        "{:?}",
        out.messages
    );
    let ir = ir_of(&src);
    let p = &ir.entities["moqui.math.Parameter"]["rosen.ArgminMaxIters"];
    assert_eq!((p["mathModelId"].as_str(), p["numericValue"].as_str()), ("rosen", "3"));
}

#[test]
fn an_engine_named_as_the_method_runs_its_default_solver() {
    let out = run_on("MmsmArgmin", &rosenbrock("Argmin"), Inputs::default(), &[]).unwrap();
    let (x, y) = (scalar(&out, "x"), scalar(&out, "y"));
    assert!((x - 1.0).abs() < 1e-6 && (y - 1.0).abs() < 1e-6, "L-BFGS: ({x}, {y})");
    let src = OSCILLATOR.replace("OdeRungeKutta", "Diffsol with OdeSampleCount = 11");
    let out = run_on("MmsmDiffsol", &src, Inputs::default(), &[]).unwrap();
    let (t, x) = (&out.tensors["t"], &out.tensors["x"]);
    assert_eq!(t.data.len(), 11, "OdeSampleCount of the model");
    for (t, x) in t.data.iter().zip(&x.data) {
        assert!((x - oscillator_closed_form(*t)).abs() < 1e-6, "BDF at t = {t}");
    }
    let out = run_on(
        "MmsmPumpkin",
        &SCHEDULE.replace("ConstraintProgramming", "Pumpkin"),
        Inputs::default(),
        &[],
    )
    .unwrap();
    assert_eq!(scalar(&out, "objective"), 5.0);
}

const ROBERTSON: &str = "definition Robertson \"Robertson chemical kinetics\" : ODEs, Analysis

  let t ∈ [0, 10¹¹]
  let y₁, y₂, y₃ ∈ ℝ

  ẏ₁ = −0.04 y₁ + 10⁴ y₂ y₃
  ẏ₂ = 0.04 y₁ − 10⁴ y₂ y₃ − 3·10⁷ y₂²
  ẏ₃ = 3·10⁷ y₂²

model robertson ≔ Robertson solved by OdeBdf
  starting from y₁ = 1, y₂ = 0, y₃ = 0
";

#[test]
fn diffsol_robertson_matches_the_published_values() {
    check_robertson(ROBERTSON);
}

fn check_robertson(src: &str) {
    let fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/fixtures/robertson_reference.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let out = run_on("MmsmDiffsol", src, Inputs::default(), &[]).unwrap();
    let ts = &out.tensors["t"].data;
    let ys = [
        &out.tensors["y₁"].data,
        &out.tensors["y₂"].data,
        &out.tensors["y₃"].data,
    ];
    let points = fixture["points"].as_array().expect("points");
    assert!(!points.is_empty());
    for p in points {
        let t = p["t"].as_f64().unwrap();
        let k = ts
            .iter()
            .position(|s| (s - t).abs() < 1e-9)
            .unwrap_or_else(|| panic!("t = {t} not sampled"));
        for (i, y) in p["y"].as_array().unwrap().iter().enumerate() {
            let y = y.as_f64().unwrap();
            let rel = (ys[i][k] - y).abs() / y.abs();
            assert!(
                rel < 1e-4,
                "t = {t}, y{}: {} contro {y} (relativo {rel:e})",
                i + 1,
                ys[i][k]
            );
        }
    }
}

/// The stiff Robertson system with SDIRK ESDIRK 3(4): the same published values within 1e-4.
#[test]
fn diffsol_robertson_sdirk_matches_the_published_values() {
    let src = ROBERTSON.replace("solved by OdeBdf", "solved by OdeSdirk with OdeScheme = Esdirk34");
    check_robertson(&src);
}

/// Phase 3, 2-ter g (2): Robertson as a DAE, the conservation 0 = y₁ + y₂ + y₃ − 1 in place of the third
/// equation: the same published values, with BDF and with SDIRK, on a singular mass matrix.
const ROBERTSON_DAE: &str = "definition RobertsonDae \"Robertson as a DAE\" : ODEs, Analysis

  let t ∈ [0, 10¹¹]
  let y₁, y₂, y₃ ∈ ℝ

  ẏ₁ = −0.04 y₁ + 10⁴ y₂ y₃
  ẏ₂ = 0.04 y₁ − 10⁴ y₂ y₃ − 3·10⁷ y₂²
  0 = y₁ + y₂ + y₃ − 1

model robertson_dae ≔ RobertsonDae solved by OdeBdf
  starting from y₁ = 1, y₂ = 0, y₃ = 0
";

#[test]
fn diffsol_robertson_dae_matches_the_published_values() {
    check_robertson(ROBERTSON_DAE);
    check_robertson(&ROBERTSON_DAE.replace("solved by OdeBdf", "solved by OdeSdirk with OdeScheme = Esdirk34"));
    let ir = ir_of(ROBERTSON_DAE);
    let algebraic = &ir.entities["moqui.math.VectorComponent"]["robertson_dae_AlgebraicVars_0"];
    assert_eq!(algebraic.get("symbolicValue").map(String::as_str), Some("y₃"));
}

/// Phase 3, 2-ter g (3): `stop when x = 0.5` on ẋ = −x, x(0) = 1, stops at t = ln 2 with x = 0.5; the samples of
/// the grid before it are kept. An event that never happens leaves the run `Solved`; another relation is refused.
#[test]
fn diffsol_event_stops_at_its_root() {
    let src = "definition Decay : ODEs, Analysis

  let t ∈ [0, 10]
  let x ∈ ℝ

  ẋ = −x
  stop when x = 0.5

model decay ≔ Decay solved by OdeBdf
  starting from x = 1
";
    for method in ["OdeBdf", "OdeSdirk with OdeScheme = Esdirk34", "OdeRungeKutta"] {
        let out = run_on("MmsmDiffsol", &src.replace("OdeBdf", method), Inputs::default(), &[]).unwrap();
        assert_eq!(out.status.as_deref(), Some("Stopped"), "{method}: {:?}", out.messages);
        let (t, x) = (&out.tensors["t"].data, &out.tensors["x"].data);
        // the grid 0, 0.1, …, 0.6, then the root
        assert_eq!(t.len(), 8, "{method}: {t:?}");
        let (tr, xr) = (t[7], x[7]);
        assert!(
            (tr - 2f64.ln()).abs() < 1e-6 && (xr - 0.5).abs() < 1e-6,
            "{method}: ({tr}, {xr})"
        );
        assert!((x[5] - (-0.5f64).exp()).abs() < 1e-6, "{method}: {x:?}");
        assert!(
            out.messages.iter().any(|m| m.contains("by the event Decay_event_1")),
            "{:?}",
            out.messages
        );
    }
    let never = src.replace("stop when x = 0.5", "stop when x = 2");
    let out = run_on("MmsmDiffsol", &never, Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Solved"));
    assert_eq!(out.tensors["t"].data.len(), 101);
    let below = src.replace("stop when x = 0.5", "stop when x ≤ 0.5");
    let err = run_on("MmsmDiffsol", &below, Inputs::default(), &[]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
}

/// Phase 3, 2-ter g (4): forward sensitivities asked as outputs. ẋ = −k x gives ∂x/∂k = −t e^{−kt}; for the damped
/// oscillator ∂x/∂ωₙ is checked against the central difference of the closed form, with each method.
#[test]
fn diffsol_sensitivities_match_the_closed_forms() {
    let decay = "definition Decay : ODEs, Analysis

  let k ∈ ℝ₊
  let t ∈ [0, 4]
  let x ∈ ℝ

  ẋ = −k x

model decay ≔ Decay solved by OdeBdf
  where k = 0.5
  starting from x = 1
";
    let out = run_on("MmsmDiffsol", decay, Inputs::default(), &["x", "∂x/∂k"]).unwrap();
    let (t, s) = (&out.tensors["t"].data, &out.tensors["∂x/∂k"].data);
    assert!(!t.is_empty() && t.len() == s.len());
    let worst = t
        .iter()
        .zip(s)
        .map(|(t, s)| (s + t * (-0.5 * t).exp()).abs())
        .fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) });
    assert!(worst < 1e-6, "∂x/∂k: largest error {worst:e}");
    let wn = |t: f64, w: f64| {
        let z = 0.12f64;
        let wd = w * (1.0 - z * z).sqrt();
        (-z * w * t).exp() * ((wd * t).cos() + z * w / wd * (wd * t).sin())
    };
    for method in ["OdeBdf", "OdeSdirk with OdeScheme = Esdirk34", "OdeRungeKutta"] {
        let src = OSCILLATOR.replace("OdeRungeKutta", method);
        let out = run_on("MmsmDiffsol", &src, Inputs::default(), &["x", "∂x/∂ωₙ"]).unwrap();
        let (t, s) = (&out.tensors["t"].data, &out.tensors["∂x/∂ωₙ"].data);
        assert!(!t.is_empty() && t.len() == s.len(), "{method}");
        let h = 1e-6;
        let worst = t
            .iter()
            .zip(s)
            .map(|(t, s)| (s - (wn(*t, 4.0 + h) - wn(*t, 4.0 - h)) / (2.0 * h)).abs())
            .fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) });
        assert!(worst < 1e-5, "{method}: ∂x/∂ωₙ largest error {worst:e}");
    }
    let err = run_on("MmsmDiffsol", decay, Inputs::default(), &["∂z/∂k"]).unwrap_err();
    assert!(err.message.contains("`z` is not a state of the model"), "{err:?}");
    let err = run_on("MmsmDiffsol", decay, Inputs::default(), &["∂x/∂q"]).unwrap_err();
    assert!(
        err.message
            .contains("`q` is not a scalar symbol with a value of the model"),
        "{err:?}"
    );
}

/// Phase 3, 2-ter g (5): integrals as quadrature states. ẋ = −k x, x(0) = 1, k = 1: ∫_0^2 x dt = 1 − e^{−2}, and
/// ∫_{1/3}^1 (x² + t) dt = (e^{−2/3} − e^{−2})/2 + (1 − 1/9)/2, with each method; the limit 1/3 is not a sample.
#[test]
fn diffsol_integrals_match_the_closed_forms() {
    let src = "definition Decay : ODEs, Analysis

  let k ∈ ℝ₊
  let t ∈ [0, 2]
  let x ∈ ℝ

  ẋ = −k x
  J ≔ ∫_0^2 x dt
  E ≔ integral_{1/3}^1 x^2 + t dt

model decay ≔ Decay solved by OdeBdf
  where k = 1
  starting from x = 1
";
    let j = 1.0 - (-2f64).exp();
    let e = ((-2.0f64 / 3.0).exp() - (-2f64).exp()) / 2.0 + (1.0 - 1.0 / 9.0) / 2.0;
    for method in ["OdeBdf", "OdeSdirk with OdeScheme = Esdirk34", "OdeRungeKutta"] {
        let out = run_on("MmsmDiffsol", &src.replace("OdeBdf", method), Inputs::default(), &[]).unwrap();
        assert!(close(scalar(&out, "J"), j, 1e-6), "{method}: {}", scalar(&out, "J"));
        assert!(close(scalar(&out, "E"), e, 1e-6), "{method}: {}", scalar(&out, "E"));
        // the samples of the grid only
        assert_eq!(out.tensors["t"].data.len(), 101, "{method}");
        assert_eq!(out.tensors["x"].data.len(), 101, "{method}");
    }
    // with a sensitivity: the blocks and the quadrature states side by side
    let out = run_on("MmsmDiffsol", src, Inputs::default(), &["t", "x", "J", "∂x/∂k"]).unwrap();
    assert!(close(scalar(&out, "J"), j, 1e-6));
    let (t, s) = (&out.tensors["t"].data, &out.tensors["∂x/∂k"].data);
    assert!((s[100] + t[100] * (-t[100]).exp()).abs() < 1e-6, "{}", s[100]);
    // an event at ln 2 ends both integrals there
    let stopped = src.replace("  J ≔", "  stop when x = 0.5\n  J ≔");
    let out = run_on("MmsmDiffsol", &stopped, Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Stopped"));
    let l = 2f64.ln();
    let e_stop = ((-2.0f64 / 3.0).exp() - 0.25) / 2.0 + (l * l - 1.0 / 9.0) / 2.0;
    assert!(close(scalar(&out, "J"), 0.5, 1e-6), "{}", scalar(&out, "J"));
    assert!(close(scalar(&out, "E"), e_stop, 1e-6), "{}", scalar(&out, "E"));
    // limits outside the interval of t, another variable, another engine
    let outside = src.replace("∫_0^2", "∫_0^3");
    let err = run_on("MmsmDiffsol", &outside, Inputs::default(), &[]).unwrap_err();
    assert!(
        err.message.contains("must lie in order in the interval of `t`"),
        "{err:?}"
    );
    // an equation that reads the integral of a state: the state is known at one time only
    let read = src.replace("ẋ = −k x", "ẋ = −k x ∫_0^2 x dt");
    let err = run_on("MmsmDiffsol", &read, Inputs::default(), &[]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
    assert!(err.message.contains("a state of its own"), "{err:?}");
    // over another variable it is a number of the equation: ∫_0^1 2 z dz = 1
    let over_s = src
        .replace("ẋ = −k x", "ẋ = −k x ∫_0^1 2 z dz")
        .replace("let x ∈ ℝ", "let x, z ∈ ℝ");
    let out = run_on("MmsmDiffsol", &over_s, Inputs::default(), &[]).unwrap();
    assert!(close(scalar(&out, "J"), j, 1e-6), "{}", scalar(&out, "J"));
    let err = run_on("MmsmClarabel", src, Inputs::default(), &[]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
}

#[test]
fn diffsol_dae_refusals() {
    let rk = ROBERTSON_DAE.replace("solved by OdeBdf", "solved by OdeRungeKutta");
    let err = run_on("MmsmDiffsol", &rk, Inputs::default(), &[]).unwrap_err();
    assert!(
        err.message.contains("an explicit method cannot integrate them"),
        "{err:?}"
    );
    // y₃ named in starting from with no algebraic equation for it
    let extra = ROBERTSON.replace("  ẏ₃ = 3·10⁷ y₂²\n", "");
    let err = run_on("MmsmDiffsol", &extra, Inputs::default(), &[]).unwrap_err();
    assert!(
        err.message.contains("0 algebraic equations for 1 algebraic variables"),
        "{err:?}"
    );
}

#[test]
fn diffsol_initial_state_must_cover_every_state() {
    let src = OSCILLATOR.replace("starting from x = 1, v = 0", "starting from x = 1");
    let err = run_on("MmsmDiffsol", &src, Inputs::default(), &[]);
    assert!(err.is_err());
}

// ── faer and the registry ──────────────────────────────────────────────────────────────────────────────────────────

#[test]
fn faer_matrix_product_matches_reference() {
    let mut inputs = Inputs::default();
    inputs.tensors.insert(
        "A".into(),
        TensorData::new(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap(),
    );
    let out = run_on("MmsmFaer", &corpus("matrix_product.math"), inputs, &["C"]).unwrap();
    assert_eq!(out.tensors["C"].data, vec![58., 64., 139., 154.]);
}

#[test]
fn faer_frobenius_norm_is_sqrt_70() {
    let out = run_on("MmsmFaer", &decompositions_for_faer(), Inputs::default(), &["ν"]).unwrap();
    assert!((scalar(&out, "ν") - 70f64.sqrt()).abs() < 1e-12);
}

/// `matrix_decompositions.math` without Tucker and the coordinate map, which faer does not run.
fn decompositions_for_faer() -> String {
    corpus("matrix_decompositions.math")
        .lines()
        .filter(|l| {
            !["𝒯", "𝒢", "coordinate systems", "T_{world"]
                .iter()
                .any(|k| l.contains(k))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

const A4: [f64; 16] = [4., 1., 0., 0., 1., 4., 1., 0., 0., 1., 4., 1., 0., 0., 1., 4.];

#[test]
fn faer_svd_factors_rebuild_a() {
    let out = run_on(
        "MmsmFaer",
        &decompositions_for_faer(),
        Inputs::default(),
        &["U", "Σ", "Vᵀ"],
    )
    .unwrap();
    let (u, s, vt) = (&out.tensors["U"], &out.tensors["Σ"], &out.tensors["Vᵀ"]);
    assert_eq!(
        (u.shape.clone(), s.shape.clone(), vt.shape.clone()),
        (vec![4, 4], vec![4, 4], vec![4, 4])
    );
    for i in 0..4 {
        for j in 0..4 {
            let a: f64 = (0..4)
                .map(|k| u.data[i * 4 + k] * s.data[k * 4 + k] * vt.data[k * 4 + j])
                .sum();
            assert!((a - A4[i * 4 + j]).abs() < 1e-12, "A[{i},{j}] = {a}");
        }
    }
    // A is symmetric positive definite: its singular values are its eigenvalues 4 + 2 cos(kπ/5)
    let mut expected: Vec<f64> = (1..=4)
        .map(|k| 4.0 + 2.0 * (k as f64 * std::f64::consts::PI / 5.0).cos())
        .collect();
    expected.sort_by(|a, b| b.partial_cmp(a).unwrap());
    for k in 0..4 {
        assert!((s.data[k * 4 + k] - expected[k]).abs() < 1e-12);
    }
}

#[test]
fn faer_extractions_of_a() {
    let out = run_on(
        "MmsmFaer",
        &decompositions_for_faer(),
        Inputs::default(),
        &["d", "Aᵤ", "T", "A₁₁"],
    )
    .unwrap();
    assert_eq!(out.tensors["d"].data, vec![4., 4., 4., 4.]);
    assert_eq!(
        out.tensors["Aᵤ"].data,
        vec![4., 1., 0., 0., 0., 4., 1., 0., 0., 0., 4., 1., 0., 0., 0., 4.]
    );
    assert_eq!(out.tensors["T"].data, A4.to_vec());
    assert_eq!(
        (out.tensors["A₁₁"].shape.clone(), out.tensors["A₁₁"].data.clone()),
        (vec![2, 2], vec![4., 1., 1., 4.])
    );
}

#[test]
fn faer_refuses_tucker_by_name_at_compile() {
    let err = run_on(
        "MmsmFaer",
        &corpus("matrix_decompositions.math"),
        Inputs::default(),
        &["ν"],
    )
    .unwrap_err();
    assert!(
        err.message.contains("engine MmsmFaer does not run TtTensorDecomp"),
        "{}",
        err.message
    );
    assert_eq!(err.record.as_deref(), Some("MatrixDecompositions_calG_U0_U1_U2"));
}

/// Phase 3, 2-ter c: the decompositions of faer (Language.md 8.4), checked against LAPACK through numpy/scipy
/// (`scipy.linalg.lu(C, permute_l=True)`, `numpy.linalg.cholesky`, `eigh`, `svd`, `qr`), and by the identities each
/// one promises.
const DECOMPOSITIONS: &str = "definition Decompositions : LinearAlgebra, Analysis

  let A = [ 4 1 2
            1 5 3
            2 3 6 ]
  let B = [ 1 2
            3 4
            5 6 ]
  let C = [ 0 2 1
            1 1 0
            3 0 1 ]
  L U   ≔ lu(C)
  Q R   ≔ qr(B)
  G     ≔ chol(A)
  M D   ≔ ldl(A)
  Λ V   ≔ eigh(A)
  P S W ≔ svd(B)

model decompositions ≔ Decompositions
";

fn mat(out: &Outputs, name: &str) -> (usize, usize, Vec<f64>) {
    let t = &out.tensors[name];
    assert_eq!(t.shape.len(), 2, "{name}: {:?}", t.shape);
    (t.shape[0], t.shape[1], t.data.clone())
}

fn product(a: &(usize, usize, Vec<f64>), b: &(usize, usize, Vec<f64>)) -> Vec<f64> {
    let (m, k, n) = (a.0, a.1, b.1);
    assert_eq!(k, b.0);
    (0..m * n)
        .map(|ij| (0..k).map(|p| a.2[ij / n * k + p] * b.2[p * n + ij % n]).sum())
        .collect()
}

fn transposed(a: &(usize, usize, Vec<f64>)) -> (usize, usize, Vec<f64>) {
    (
        a.1,
        a.0,
        (0..a.0 * a.1).map(|ij| a.2[ij % a.0 * a.1 + ij / a.0]).collect(),
    )
}

fn assert_close(what: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "{what}[{i}] = {g}, expected {w}");
    }
}

const A3: [f64; 9] = [4., 1., 2., 1., 5., 3., 2., 3., 6.];
const B32: [f64; 6] = [1., 2., 3., 4., 5., 6.];
const C3: [f64; 9] = [0., 2., 1., 1., 1., 0., 3., 0., 1.];
const I2: [f64; 4] = [1., 0., 0., 1.];
const I3: [f64; 9] = [1., 0., 0., 0., 1., 0., 0., 0., 1.];

#[test]
fn faer_lu_qr_chol_ldl_eigh_svd_match_lapack() {
    let names = ["L", "U", "Q", "R", "G", "M", "D", "Λ", "V", "P", "S", "W"];
    let out = run_on("MmsmFaer", DECOMPOSITIONS, Inputs::default(), &names).unwrap();
    // lu: L holds the row exchanges (scipy's permute_l), U upper triangular, as LAPACK's getrf
    let (l, u) = (mat(&out, "L"), mat(&out, "U"));
    assert_close("L", &l.2, &[0., 1., 0., 1. / 3., 0.5, 1., 1., 0., 0.], 1e-15);
    assert_close("U", &u.2, &[3., 0., 1., 0., 2., 1., 0., 0., -5. / 6.], 1e-15);
    assert_close("L U", &product(&l, &u), &C3, 1e-15);
    // qr: thin, B = Q R, QᵀQ = I, R upper triangular with |rᵢᵢ| those of numpy
    let (q, r) = (mat(&out, "Q"), mat(&out, "R"));
    assert_eq!((q.0, q.1, r.0, r.1), (3, 2, 2, 2));
    assert_close("Q R", &product(&q, &r), &B32, 1e-14);
    assert_close("QᵀQ", &product(&transposed(&q), &q), &I2, 1e-14);
    assert_eq!(r.2[2], 0.0);
    assert_close(
        "|diag R|",
        &[r.2[0].abs(), r.2[3].abs()],
        &[5.916079783099616, 0.828078671210825],
        1e-14,
    );
    // chol: unique, numpy's
    let g = mat(&out, "G");
    let numpy = [
        2.,
        0.,
        0.,
        0.5,
        2.179449471770337,
        0.,
        1.,
        1.1470786693528088,
        1.9194297398747862,
    ];
    assert_close("G", &g.2, &numpy, 1e-14);
    // ldl: unique without pivoting, L = G diag(G)⁻¹, D = diag(G)²
    let (m, d) = (mat(&out, "M"), mat(&out, "D"));
    assert_close(
        "M",
        &m.2,
        &[1., 0., 0., 0.25, 1., 0., 0.5, 0.5263157894736842, 1.],
        1e-14,
    );
    assert_close(
        "D",
        &d.2,
        &[4., 0., 0., 0., 4.75, 0., 0., 0., 3.6842105263157894],
        1e-14,
    );
    // eigh: eigenvalues in nondecreasing order as numpy's, V orthonormal, A = V Λ Vᵀ
    let (w, v) = (mat(&out, "Λ"), mat(&out, "V"));
    assert_close(
        "Λ",
        &[w.2[0], w.2[4], w.2[8]],
        &[2.1943971674224088, 3.386770156607549, 9.418832675970037],
        1e-13,
    );
    assert_close("VᵀV", &product(&transposed(&v), &v), &I3, 1e-14);
    assert_close(
        "V Λ Vᵀ",
        &product(&(3, 3, product(&v, &w)), &transposed(&v)),
        &A3,
        1e-13,
    );
    // svd without a rank: k = min(3, 2), singular values as numpy's
    let (p, s, wt) = (mat(&out, "P"), mat(&out, "S"), mat(&out, "W"));
    assert_eq!((p.0, p.1, s.0, wt.0, wt.1), (3, 2, 2, 2, 2));
    assert_close("S", &[s.2[0], s.2[3]], &[9.525518091565107, 0.5143005806586443], 1e-13);
    assert_close("P S W", &product(&(3, 2, product(&p, &s)), &wt), &B32, 1e-13);
    let ir = ir_of(DECOMPOSITIONS);
    let types: Vec<&str> = ir.entities["moqui.math.Transformation"]
        .values()
        .filter_map(|t| t.get("transformationTypeEnumId").map(String::as_str))
        .collect();
    for ty in [
        "TtLuDecomp",
        "TtQrDecomp",
        "TtCholeskyDecomp",
        "TtLDLDecomp",
        "TtEigh",
        "TtSvd",
    ] {
        assert!(types.contains(&ty), "{ty} in {types:?}");
    }
}

#[test]
fn a_matrix_a_decomposition_cannot_take_is_e023() {
    // symmetric, eigenvalues −1 and 3: no Cholesky factor
    let indefinite = "definition Indef : LinearAlgebra, Analysis\n\n  let A = [ 1 2\n            2 1 ]\n  G ≔ chol(A)\n\nmodel indef ≔ Indef\n";
    let err = run_on("MmsmFaer", indefinite, Inputs::default(), &["G"]).unwrap_err();
    assert_eq!((err.code, err.record.as_deref()), (Some("E023"), Some("Indef_G")));
    assert_eq!(
        err.text.to_string(),
        "TtCholeskyDecomp: the matrix is not positive definite"
    );
    let skew = indefinite
        .replace("2 1 ]", "3 1 ]")
        .replace("G ≔ chol(A)", "Λ V ≔ eigh(A)");
    let err = run_on("MmsmFaer", &skew, Inputs::default(), &["Λ"]).unwrap_err();
    assert_eq!(err.code, Some("E023"));
    assert_eq!(err.text.to_string(), "TtEigh: the matrix is not symmetric");
    // another engine does not decompose
    let err = run_on("MmsmReference", indefinite, Inputs::default(), &["G"]).unwrap_err();
    assert!(err.message.contains("does not run TtCholeskyDecomp"), "{}", err.message);
}

/// A principal component analysis in one model: the mean of each column, the centred data, their covariance, its
/// eigenvectors and the scores. Five rows against numpy 2.5.1; three rows on a line, by hand: eigenvalues 0 and 5.
#[test]
fn faer_pca_in_one_model_matches_numpy() {
    let src = |rows: usize, values: &str| {
        format!(
            "definition Pca : LinearAlgebra, Analysis
  let X ∈ ℝ^{{{rows}×2}}
  μ ≔ mean(X; dim = 1, keepdim = 1)
  Z ≔ X − μ
  C ≔ (Zᵀ Z) / {}
  Λ V ≔ eigh(C)
  s ≔ Z V
model pca ≔ Pca
  where X = {values}
",
            rows - 1
        )
    };
    let names = ["μ", "C", "Λ", "V", "s"];
    let five = corpus("pca.math");
    let out = run_on("MmsmFaer", &five, Inputs::default(), &names).unwrap();
    assert_close("μ", &out.tensors["μ"].data, &[2.04, 2.24], 1e-14);
    assert_close("C", &mat(&out, "C").2, &[0.938, 0.8405, 0.8405, 0.853], 1e-14);
    assert_close(
        "Λ",
        &mat(&out, "Λ").2,
        &[0.05392617673789313, 0., 0., 1.7370738232621068],
        1e-14,
    );
    // the direction of an eigenvector is free: the scores on the first component up to its sign
    let s = mat(&out, "s").2;
    let want = [
        -0.44362444280870694,
        2.1771940447906886,
        -0.5707123885045612,
        0.1290246493796061,
        -1.2918818628570272,
    ];
    let sign = (s[1] * want[0]).signum();
    let first: Vec<f64> = s.chunks(2).map(|r| sign * r[1]).collect();
    assert_close("s", &first, &want, 1e-13);

    let out = run_on("MmsmFaer", &src(3, "[1 2; 2 4; 3 6]"), Inputs::default(), &names).unwrap();
    assert_close("μ", &out.tensors["μ"].data, &[2., 4.], 1e-14);
    assert_close("C", &mat(&out, "C").2, &[1., 2., 2., 4.], 1e-14);
    assert_close("Λ", &mat(&out, "Λ").2, &[0., 0., 0., 5.], 1e-14);
}

/// Phase 3, 2-ter c (2): `A \ B`, `A⁻¹`, `A†` (Language.md 8.4) against numpy (`solve`, `inv`, `lstsq`, `pinv`),
/// whose values are these fractions.
const SYSTEMS: &str = "definition Systems : LinearAlgebra, Analysis

  let A = [ 4 1 2
            1 5 3
            2 3 6 ]
  let B = [ 1 2
            3 4
            5 6 ]
  let C = [ 0 2 1
            1 1 0
            3 0 1 ]
  let E = [ 1 0
            0 1
            1 1 ]
  let S = [ 1 2
            2 4 ]
  let b, y ∈ ℝ^3
  x  ≔ A \\ b
  X  ≔ C \\ E
  Cᵢ ≔ C⁻¹
  z  ≔ B \\ y
  Bp ≔ B†
  Sp ≔ S†

model systems ≔ Systems
  where b = (1, 2, 3),  y = (1, 2, 2)
";

#[test]
fn faer_solves_inverts_and_pseudo_inverts_as_numpy() {
    let out = run_on(
        "MmsmFaer",
        SYSTEMS,
        Inputs::default(),
        &["x", "X", "Cᵢ", "z", "Bp", "Sp"],
    )
    .unwrap();
    let t = |n: &str| (out.tensors[n].shape.clone(), out.tensors[n].data.clone());
    let (shape, x) = t("x");
    assert_eq!(shape, vec![3]);
    assert_close("x", &x, &[0., 1. / 7., 3. / 7.], 1e-15);
    let (shape, xx) = t("X");
    assert_eq!(shape, vec![3, 2]);
    assert_close("X", &xx, &[0., 0.6, 0., 0.4, 1., -0.8], 1e-15);
    assert_close(
        "C⁻¹",
        &t("Cᵢ").1,
        &[-0.2, 0.4, 0.2, 0.2, 0.6, -0.2, 0.6, -1.2, 0.4],
        1e-15,
    );
    // least squares: B has more rows than columns
    assert_close("z", &t("z").1, &[-2. / 3., 11. / 12.], 1e-14);
    let (shape, bp) = t("Bp");
    assert_eq!(shape, vec![2, 3]);
    let numpy: Vec<f64> = [-16., -4., 8., 13., 4., -5.].iter().map(|v| v / 12.).collect();
    assert_close("B†", &bp, &numpy, 1e-14);
    // rank 1: the pseudoinverse is Sᵀ / ‖S‖_F² = S / 25
    assert_close("S†", &t("Sp").1, &[0.04, 0.08, 0.08, 0.16], 1e-15);
}

#[test]
fn a_singular_system_is_e023_and_another_engine_refuses_it() {
    let src = "definition Sing : LinearAlgebra, Analysis\n\n  let S = [ 1 2\n            2 4 ]\n  let b ∈ ℝ^2\n  x ≔ S \\ b\n  Sᵢ ≔ S⁻¹\n\nmodel sing ≔ Sing\n  where b = (1, 2)\n";
    for name in ["x", "Sᵢ"] {
        let err = run_on("MmsmFaer", src, Inputs::default(), &[name]).unwrap_err();
        assert_eq!(err.code, Some("E023"), "{name}: {err:?}");
        assert!(
            err.text.to_string().ends_with(": the matrix is singular"),
            "{}",
            err.text
        );
    }
    let tall = "definition Dep : LinearAlgebra, Analysis\n\n  let D = [ 1 2\n            2 4\n            3 6 ]\n  let y ∈ ℝ^3\n  z ≔ D \\ y\n\nmodel dep ≔ Dep\n  where y = (1, 2, 3)\n";
    let err = run_on("MmsmFaer", tall, Inputs::default(), &["z"]).unwrap_err();
    assert_eq!(err.code, Some("E023"));
    assert!(
        err.text.to_string().ends_with("no unique least-squares solution"),
        "{}",
        err.text
    );
    let err = run_on("MmsmReference", SYSTEMS, Inputs::default(), &["x"]).unwrap_err();
    assert!(err.message.contains("does not run TtTensorSolve"), "{}", err.message);
}

// ── Sets without members (phase 2, section 3) ──────────────────────────────────────────────────────────────────────

/// test/math/production_plan.math without its where: J and I come from the run.
fn free_plan(extra: &str, model: &str) -> String {
    corpus("production_plan.math")
        .replace("solved by Simplex", "solved by InteriorPoint")
        .replace(
            "    capacity:  Σ_{j∈J} a_{ij} x_j ≤ b_i      ∀ i ∈ I\n",
            &format!("    capacity:  Σ_{{j∈J}} a_{{ij}} x_j ≤ b_i      ∀ i ∈ I\n{extra}"),
        )
        .split("model production_plan")
        .next()
        .unwrap()
        .to_string()
        + model
}

fn names(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| s.to_string()).collect()
}

fn t(shape: Vec<usize>, data: Vec<f64>) -> TensorData {
    TensorData::new(shape, data).unwrap()
}

/// Two products from the where, then deluxe added by the run.
fn deluxe_inputs() -> Inputs {
    let mut i = Inputs::default();
    i.sets.insert("J".into(), names(&["standard", "premium", "deluxe"]));
    i.tensors.insert("c".into(), t(vec![3], vec![40.0, 30.0, 55.0]));
    i.tensors.insert("u".into(), t(vec![3], vec![40.0, 50.0, 30.0]));
    i.tensors
        .insert("a".into(), t(vec![2, 3], vec![2.0, 1.0, 2.0, 1.0, 2.0, 1.0]));
    i
}

/// The message of a run error, which must carry `code` as its field.
fn err_of(r: Result<Outputs, MathError>, code: &str) -> String {
    match r {
        Ok(o) => panic!("an error was expected, got {:?}", o.tensors),
        Err(e) => {
            assert_eq!(e.code, Some(code), "{e}");
            assert_eq!(e.to_string(), format!("{code}: {}", e.message));
            e.message
        }
    }
}

#[test]
fn clarabel_production_plan_with_premium_at_least_30_is_1700_at_20_30() {
    // premium ≥ 30 moves the vertex: machineB s + 2p ≤ 80 with p = 30 gives s ≤ 20 (machineA 2s + p ≤ 100 gives
    // s ≤ 35, u gives 40); along s + 2p = 80 the objective 40s + 30p falls by 50 per unit of p, so p = 30, s = 20:
    // 40·20 + 30·30 = 1700 (scipy linprog: 1700 at (20, 30))
    let src = corpus("production_plan.math")
        .replace("solved by Simplex", "solved by InteriorPoint")
        .replace("∀ i ∈ I\n", "∀ i ∈ I\n    premium:   x_{premium} ≥ 30\n");
    let out = run_on("MmsmClarabel", &src, Inputs::default(), &[]).unwrap();
    let x = &out.tensors["x"];
    assert!(close(x.data[0], 20.0, 1e-6) && close(x.data[1], 30.0, 1e-6), "{x:?}");
    assert!(close(scalar(&out, "objective"), 1700.0, 1e-7));
}

#[test]
fn clarabel_deluxe_from_inputs_is_2650_at_10_20_30() {
    // deluxe c = 55, u = 30, a = (2, 1): at its bound 30 it leaves machineA 100 − 60 = 40 and machineB 80 − 30 = 50;
    // 2s + p = 40, s + 2p = 50 → s = 10, p = 20. Duals of the machines from s, p basic: 2yA + yB = 40,
    // yA + 2yB = 30 → yA = 50/3, yB = 20/3; deluxe gains 55 − (2·50/3 + 20/3) = 15 > 0 per unit, so it stays at 30.
    // 40·10 + 30·20 + 55·30 = 2650 (scipy linprog: 2650 at (10, 20, 30))
    let src = corpus("production_plan.math").replace("solved by Simplex", "solved by InteriorPoint");
    let out = run_on("MmsmClarabel", &src, deluxe_inputs(), &[]).unwrap();
    let x = &out.tensors["x"];
    assert_eq!(x.shape, vec![3]);
    assert!(
        close(x.data[0], 10.0, 1e-6) && close(x.data[1], 20.0, 1e-6) && close(x.data[2], 30.0, 1e-6),
        "{x:?}"
    );
    assert!(close(scalar(&out, "objective"), 2650.0, 1e-7));
}

#[test]
fn clarabel_deluxe_by_member_name_in_reverse_order_is_the_same_plan() {
    let src = free_plan("", "model plan ≔ ProductionPlanning solved by InteriorPoint\n");
    let mut i = Inputs::default();
    i.sets.insert("J".into(), names(&["deluxe", "premium", "standard"]));
    i.sets.insert("I".into(), names(&["machineB", "machineA"]));
    let by_j = |v: [f64; 3]| -> Vec<(Vec<String>, f64)> {
        ["standard", "premium", "deluxe"]
            .iter()
            .zip(v)
            .map(|(m, x)| (vec![m.to_string()], x))
            .collect()
    };
    i.keyed.insert("c".into(), by_j([40.0, 30.0, 55.0]));
    i.keyed.insert("u".into(), by_j([40.0, 50.0, 30.0]));
    i.keyed.insert(
        "b".into(),
        vec![(names(&["machineA"]), 100.0), (names(&["machineB"]), 80.0)],
    );
    let mut a = Vec::new();
    for (m, row) in [("machineA", [2.0, 1.0, 2.0]), ("machineB", [1.0, 2.0, 1.0])] {
        for (p, v) in ["standard", "premium", "deluxe"].iter().zip(row) {
            a.push((names(&[m, p]), v));
        }
    }
    i.keyed.insert("a".into(), a);
    let out = run_on("MmsmClarabel", &src, i, &[]).unwrap();
    let x = &out.tensors["x"];
    // the members of the run, deluxe first: (30, 20, 10)
    assert!(
        close(x.data[0], 30.0, 1e-6) && close(x.data[1], 20.0, 1e-6) && close(x.data[2], 10.0, 1e-6),
        "{x:?}"
    );
    assert!(close(scalar(&out, "objective"), 2650.0, 1e-7));
}

#[test]
fn e001_a_set_without_members_anywhere_stops_the_run() {
    let src = free_plan("", "model plan ≔ ProductionPlanning solved by InteriorPoint\n");
    let mut i = Inputs::default();
    i.sets.insert("I".into(), names(&["machineA", "machineB"]));
    i.tensors.insert("c".into(), t(vec![2], vec![40.0, 30.0]));
    let e = err_of(run_on("MmsmClarabel", &src, i, &[]), "E001");
    assert!(e.starts_with("set J has no members"), "{e}");
}

#[test]
fn an_empty_set_is_bound_and_data_for_other_members_stop_the_run() {
    // J given empty is the empty set (Language.md 8.18, B0.1); the where's c for two products does not fit it
    let src = corpus("production_plan.math").replace("solved by Simplex", "solved by InteriorPoint");
    let mut i = Inputs::default();
    i.sets.insert("J".into(), Vec::new());
    let e = err_of(run_on("MmsmClarabel", &src, i, &[]), "E003");
    assert!(e.ends_with("has 2 values but J is empty"), "{e}");
}

#[test]
fn e003_data_of_the_where_for_other_members_stop_the_run() {
    // the run adds deluxe but keeps the where's c, u for two products
    let src = corpus("production_plan.math").replace("solved by Simplex", "solved by InteriorPoint");
    let mut i = Inputs::default();
    i.sets.insert("J".into(), names(&["standard", "premium", "deluxe"]));
    let e = err_of(run_on("MmsmClarabel", &src, i, &[]), "E003");
    assert!(
        e.ends_with("has 2 values but J has 3 members (standard, premium, deluxe)"),
        "{e}"
    );
}

#[test]
fn e004_a_map_with_names_other_than_the_members_stops_the_run() {
    let src = corpus("production_plan.math").replace("solved by Simplex", "solved by InteriorPoint");
    let mut i = Inputs::default();
    i.keyed.insert(
        "c".into(),
        vec![(names(&["standard"]), 40.0), (names(&["premiun"]), 30.0)],
    );
    let e = err_of(run_on("MmsmClarabel", &src, i, &[]), "E004");
    assert_eq!(e, "c: premium is missing; premiun is not a member of J");
}

#[test]
fn e005_an_element_at_a_member_the_run_does_not_have_stops_the_run() {
    let src = free_plan(
        "    premium:   x_{premium} ≥ 30\n",
        "model plan ≔ ProductionPlanning solved by InteriorPoint\n",
    );
    let mut i = Inputs::default();
    i.sets.insert("J".into(), names(&["standard", "deluxe"]));
    i.sets.insert("I".into(), names(&["machineA", "machineB"]));
    i.tensors.insert("c".into(), t(vec![2], vec![40.0, 55.0]));
    i.tensors.insert("u".into(), t(vec![2], vec![40.0, 30.0]));
    i.tensors.insert("a".into(), t(vec![2, 2], vec![2.0, 2.0, 1.0, 1.0]));
    i.tensors.insert("b".into(), t(vec![2], vec![100.0, 80.0]));
    let e = err_of(run_on("MmsmClarabel", &src, i, &[]), "E005");
    assert_eq!(e, "x_{premium}: premium is not a member of J (standard, deluxe)");
}

#[test]
fn e006_a_repeated_member_stops_the_run() {
    let src = corpus("production_plan.math").replace("solved by Simplex", "solved by InteriorPoint");
    let mut i = Inputs::default();
    i.sets.insert("J".into(), names(&["standard", "premium", "standard"]));
    let e = err_of(run_on("MmsmClarabel", &src, i, &[]), "E006");
    assert_eq!(e, "J: standard repeated");
}

#[test]
fn clarabel_load_limit_with_a_parameter_named_max_load_is_12() {
    // max_load is a parameter, not the operator (Language.md 2.1): max x with x ≤ max_load = 12 is 12
    let src = corpus("load_limit.math").replace("solved by Simplex", "solved by InteriorPoint");
    let out = run_on("MmsmClarabel", &src, Inputs::default(), &[]).unwrap();
    assert!(close(scalar(&out, "x"), 12.0, 1e-7), "{:?}", out.tensors);
}

#[test]
fn an_empty_list_for_a_set_is_an_empty_set() {
    // JSON `J: []` reaches the engine as an empty numeric input, not as members: the empty set, as above
    let src = corpus("production_plan.math").replace("solved by Simplex", "solved by InteriorPoint");
    let mut i = Inputs::default();
    i.tensors.insert("J".into(), t(vec![0], Vec::new()));
    let e = err_of(run_on("MmsmClarabel", &src, i, &[]), "E003");
    assert!(e.ends_with("has 2 values but J is empty"), "{e}");
}

// ── 2-bis c: reductions and sorting ───────────────────────────────────────────────────────────────────────────────

fn tensor_inputs(items: &[(&str, Vec<usize>, Vec<f64>)]) -> Inputs {
    let mut inputs = Inputs::default();
    for (name, shape, data) in items {
        inputs
            .tensors
            .insert(name.to_string(), TensorData::new(shape.clone(), data.clone()).unwrap());
    }
    inputs
}

/// Phase 3, 2-bis c: every reduction and sort on A = ((3, 1, 2), (−1, 5, 4)) against values worked out by hand.
#[test]
fn reference_reductions() {
    let src = "definition Reductions : LinearAlgebra, Analysis

  let A ∈ ℝ^{2×3}
  let v ∈ ℝ^4

  s₁ ≔ sum(A; dim = 2)
  s₂ ≔ sum(A; dim = 1, keepdim = 1)
  me ≔ mean(A)
  mk ≔ mean(A; keepdim = 1)
  pr ≔ prod(A; dim = −1)
  va ≔ var(v)
  vp ≔ var(v; correction = 0)
  mx ≔ max(A; dim = 1)
  am ≔ amin(A)
  mn ≔ min(A; dim = 2)
  m2 ≔ max(A, 7)
  ax ≔ argmax(A)
  ai ≔ argmin(A; dim = 2)
  an ≔ any(A > 4; dim = 2)
  cs ≔ cumsum(A; dim = 2)
  c1 ≔ cumsum(A; dim = 1)
  so ≔ sort(A)
  sd ≔ sort(v; descending = 1)
  tk ≔ topk(A; k = 2)
  tl ≔ topk(v; k = 1, largest = 0)
  ls ≔ log_softmax(v)

model reductions ≔ Reductions
";
    let inputs = tensor_inputs(&[
        ("A", vec![2, 3], vec![3.0, 1.0, 2.0, -1.0, 5.0, 4.0]),
        ("v", vec![4], vec![1.0, 2.0, 3.0, 6.0]),
    ]);
    let names = [
        "s₁", "s₂", "me", "mk", "pr", "va", "vp", "mx", "am", "mn", "m2", "ax", "ai", "an", "cs", "c1", "so", "sd",
        "tk", "tl", "ls",
    ];
    let out = run_on("MmsmReference", src, inputs, &names).unwrap();
    let lse = (1f64.exp() + 2f64.exp() + 3f64.exp() + 6f64.exp()).ln();
    let expected: Vec<(&str, Vec<usize>, Vec<f64>)> = vec![
        ("s₁", vec![2], vec![6.0, 8.0]),
        ("s₂", vec![1, 3], vec![2.0, 6.0, 6.0]),
        ("me", vec![], vec![14.0 / 6.0]),
        ("mk", vec![1, 1], vec![14.0 / 6.0]),
        ("pr", vec![2], vec![6.0, -20.0]),
        // mean 3, squares 4 + 1 + 0 + 9 = 14
        ("va", vec![], vec![14.0 / 3.0]),
        ("vp", vec![], vec![14.0 / 4.0]),
        ("mx", vec![3], vec![3.0, 5.0, 4.0]),
        ("am", vec![], vec![-1.0]),
        ("mn", vec![2], vec![1.0, -1.0]),
        ("m2", vec![], vec![7.0]),
        ("ax", vec![], vec![5.0]),
        ("ai", vec![2], vec![2.0, 1.0]),
        ("an", vec![2], vec![0.0, 1.0]),
        ("cs", vec![2, 3], vec![3.0, 4.0, 6.0, -1.0, 4.0, 8.0]),
        ("c1", vec![2, 3], vec![3.0, 1.0, 2.0, 2.0, 6.0, 6.0]),
        ("so", vec![2, 3], vec![1.0, 2.0, 3.0, -1.0, 4.0, 5.0]),
        ("sd", vec![4], vec![6.0, 3.0, 2.0, 1.0]),
        ("tk", vec![2, 2], vec![3.0, 2.0, 5.0, 4.0]),
        ("tl", vec![1], vec![1.0]),
        ("ls", vec![4], vec![1.0 - lse, 2.0 - lse, 3.0 - lse, 6.0 - lse]),
    ];
    for (name, shape, want) in expected {
        let got = &out.tensors[name];
        assert!(
            got.shape == shape && got.data.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-12),
            "{name}: {got:?} ≠ {shape:?} {want:?}"
        );
    }
    // Clarabel takes sum only
    let err = run_on(
        "MmsmClarabel",
        "definition M : LinearAlgebra, Analysis\n  let v ∈ ℝ^3\n  m ≔ mean(v)\nmodel m ≔ M\n  where v = (1, 2, 3)\n",
        Inputs::default(),
        &["m"],
    )
    .unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
}

/// Phase 3, 2-bis d: every shape function on A = ((1, 2, 3), (4, 5, 6)), B = ((7, 8, 9)) and v = (1, 2, 3, 4),
/// against values worked out by hand.
#[test]
fn reference_shape_functions() {
    let src = "definition Shapes : LinearAlgebra, Analysis

  let A ∈ ℝ^{2×3}
  let B ∈ ℝ^{1×3}
  let v ∈ ℝ^4

  c₀ ≔ cat(A, B)
  c₁ ≔ cat(A, A; dim = 2)
  p₁ p₂ ≔ split(v; sizes = (1, 3))
  h₁ h₂ ≔ split(A; sizes = (2, 1), dim = 2)
  s₀ ≔ squeeze(B)
  s₁ ≔ squeeze(B; dim = 2)
  u₀ ≔ unsqueeze(v; dim = 1)
  u₁ ≔ unsqueeze(v; dim = −1)
  e₁ ≔ expand(B; shape = (2, −1))
  e₂ ≔ expand(v; shape = (2, 4))
  r₁ ≔ repeat(v; repeats = 2)
  r₂ ≔ repeat(B; repeats = (2, 2))
  f₁ ≔ flip(A; dims = 2)
  f₂ ≔ flip(A; dims = (1, 2))
  d₁ ≔ pad(v; pad = (1, 2), value = 9)
  d₂ ≔ pad(A; pad = (−1, 0))
  d₃ ≔ pad(A; pad = (0, 0, 1, 0))
  g₁ ≔ reflection_pad(v; pad = (2, 1))
  g₂ ≔ replication_pad(v; pad = (1, 2))
  g₃ ≔ circular_pad(v; pad = (1, 2))

model shapes ≔ Shapes
";
    let inputs = tensor_inputs(&[
        ("A", vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("B", vec![1, 3], vec![7.0, 8.0, 9.0]),
        ("v", vec![4], vec![1.0, 2.0, 3.0, 4.0]),
    ]);
    let expected: Vec<(&str, Vec<usize>, Vec<f64>)> = vec![
        ("c₀", vec![3, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]),
        (
            "c₁",
            vec![2, 6],
            vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 4.0, 5.0, 6.0],
        ),
        ("p₁", vec![1], vec![1.0]),
        ("p₂", vec![3], vec![2.0, 3.0, 4.0]),
        ("h₁", vec![2, 2], vec![1.0, 2.0, 4.0, 5.0]),
        ("h₂", vec![2, 1], vec![3.0, 6.0]),
        ("s₀", vec![3], vec![7.0, 8.0, 9.0]),
        ("s₁", vec![1, 3], vec![7.0, 8.0, 9.0]),
        ("u₀", vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]),
        ("u₁", vec![4, 1], vec![1.0, 2.0, 3.0, 4.0]),
        ("e₁", vec![2, 3], vec![7.0, 8.0, 9.0, 7.0, 8.0, 9.0]),
        ("e₂", vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]),
        ("r₁", vec![8], vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]),
        (
            "r₂",
            vec![2, 6],
            vec![7.0, 8.0, 9.0, 7.0, 8.0, 9.0, 7.0, 8.0, 9.0, 7.0, 8.0, 9.0],
        ),
        ("f₁", vec![2, 3], vec![3.0, 2.0, 1.0, 6.0, 5.0, 4.0]),
        ("f₂", vec![2, 3], vec![6.0, 5.0, 4.0, 3.0, 2.0, 1.0]),
        ("d₁", vec![7], vec![9.0, 1.0, 2.0, 3.0, 4.0, 9.0, 9.0]),
        ("d₂", vec![2, 2], vec![2.0, 3.0, 5.0, 6.0]),
        ("d₃", vec![3, 3], vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("g₁", vec![7], vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0]),
        ("g₂", vec![7], vec![1.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0]),
        ("g₃", vec![7], vec![4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0]),
    ];
    let names: Vec<&str> = expected.iter().map(|(n, _, _)| *n).collect();
    let out = run_on("MmsmReference", src, inputs, &names).unwrap();
    for (name, shape, want) in expected {
        let got = &out.tensors[name];
        assert!(
            got.shape == shape
                && got.data.len() == want.len()
                && got.data.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-12),
            "{name}: {got:?} ≠ {shape:?} {want:?}"
        );
    }
}

/// Phase 3, 2-bis d: every indexing function on A = ((1, 2, 3), (4, 5, 6)), the positions 1-based, against values
/// worked out by hand.
#[test]
fn reference_indexing_functions() {
    let src = "definition Indexing : LinearAlgebra, Analysis

  let A, Z, Y ∈ ℝ^{2×3}
  let S, G, H ∈ ℝ^{2×2}
  let J, B ∈ ℝ^{1×3}
  let p, u ∈ ℝ^3
  let q ∈ ℝ^1
  let r, c, w ∈ ℝ^2

  g₁ ≔ gather(A; dim = 2, index = G)
  g₂ ≔ gather(A; dim = 1, index = J)
  i₁ ≔ index_select(A; dim = 2, index = p)
  s₁ ≔ scatter(Z; dim = 2, index = H, src = S)
  s₂ ≔ scatter(A; dim = 2, index = H, value = 9)
  s₃ ≔ scatter_add(A; dim = 2, index = G, src = S)
  s₄ ≔ scatter_reduce(A; dim = 2, index = G, src = S, reduce = \"amax\")
  s₅ ≔ scatter_reduce(A; dim = 2, index = G, src = S, reduce = \"mean\", include_self = 0)
  s₆ ≔ scatter_reduce(A; dim = 2, index = G, src = S, reduce = \"prod\")
  a₁ ≔ index_add(A; dim = 1, index = q, src = B)
  a₂ ≔ index_copy(A; dim = 1, index = q, src = B)
  a₃ ≔ index_fill(A; dim = 2, index = p, value = 0)
  a₄ ≔ index_put(A; indices = (r, c), values = w)
  a₅ ≔ index_put(A; indices = (r, c), values = w, accumulate = 1)
  a₆ ≔ index_put(A; indices = q, values = B)
  c₁ ≔ select_scatter(A; src = u, dim = 1, index = 2)
  c₂ ≔ slice_scatter(A; src = S, dim = 2, start = 1, end = 3, step = 2)
  c₃ ≔ diagonal_scatter(A; src = w, offset = 1)
  n₁ ≔ nonzero(Y)
  n₂ ≔ nonzero(A > 4)

model indexing ≔ Indexing
";
    let inputs = tensor_inputs(&[
        ("A", vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("Z", vec![2, 3], vec![0.0; 6]),
        ("Y", vec![2, 3], vec![0.0, 3.0, 0.0, 5.0, 0.0, 0.0]),
        ("S", vec![2, 2], vec![10.0, 20.0, 30.0, 40.0]),
        ("G", vec![2, 2], vec![3.0, 1.0, 2.0, 2.0]),
        ("H", vec![2, 2], vec![3.0, 1.0, 2.0, 1.0]),
        ("J", vec![1, 3], vec![2.0, 1.0, 2.0]),
        ("B", vec![1, 3], vec![7.0, 8.0, 9.0]),
        ("p", vec![3], vec![3.0, 1.0, 3.0]),
        ("u", vec![3], vec![7.0, 8.0, 9.0]),
        ("q", vec![1], vec![2.0]),
        ("r", vec![2], vec![1.0, 2.0]),
        ("c", vec![2], vec![3.0, 1.0]),
        ("w", vec![2], vec![70.0, 80.0]),
    ]);
    let expected: Vec<(&str, Vec<usize>, Vec<f64>)> = vec![
        ("g₁", vec![2, 2], vec![3.0, 1.0, 5.0, 5.0]),
        ("g₂", vec![1, 3], vec![4.0, 2.0, 6.0]),
        ("i₁", vec![2, 3], vec![3.0, 1.0, 3.0, 6.0, 4.0, 6.0]),
        ("s₁", vec![2, 3], vec![20.0, 0.0, 10.0, 40.0, 30.0, 0.0]),
        ("s₂", vec![2, 3], vec![9.0, 2.0, 9.0, 9.0, 9.0, 6.0]),
        ("s₃", vec![2, 3], vec![21.0, 2.0, 13.0, 4.0, 75.0, 6.0]),
        ("s₄", vec![2, 3], vec![20.0, 2.0, 10.0, 4.0, 40.0, 6.0]),
        ("s₅", vec![2, 3], vec![20.0, 2.0, 10.0, 4.0, 35.0, 6.0]),
        ("s₆", vec![2, 3], vec![20.0, 2.0, 30.0, 4.0, 6000.0, 6.0]),
        ("a₁", vec![2, 3], vec![1.0, 2.0, 3.0, 11.0, 13.0, 15.0]),
        ("a₂", vec![2, 3], vec![1.0, 2.0, 3.0, 7.0, 8.0, 9.0]),
        ("a₃", vec![2, 3], vec![0.0, 2.0, 0.0, 0.0, 5.0, 0.0]),
        ("a₄", vec![2, 3], vec![1.0, 2.0, 70.0, 80.0, 5.0, 6.0]),
        ("a₅", vec![2, 3], vec![1.0, 2.0, 73.0, 84.0, 5.0, 6.0]),
        ("a₆", vec![2, 3], vec![1.0, 2.0, 3.0, 7.0, 8.0, 9.0]),
        ("c₁", vec![2, 3], vec![1.0, 2.0, 3.0, 7.0, 8.0, 9.0]),
        ("c₂", vec![2, 3], vec![10.0, 2.0, 20.0, 30.0, 5.0, 40.0]),
        ("c₃", vec![2, 3], vec![1.0, 70.0, 3.0, 4.0, 5.0, 80.0]),
        ("n₁", vec![2, 2], vec![1.0, 2.0, 2.0, 1.0]),
        ("n₂", vec![2, 2], vec![2.0, 2.0, 2.0, 3.0]),
    ];
    let names: Vec<&str> = expected.iter().map(|(n, _, _)| *n).collect();
    let out = run_on("MmsmReference", src, inputs, &names).unwrap();
    for (name, shape, want) in expected {
        let got = &out.tensors[name];
        assert!(
            got.shape == shape
                && got.data.len() == want.len()
                && got.data.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-12),
            "{name}: {got:?} ≠ {shape:?} {want:?}"
        );
    }
    // a position outside its axis is an error at the run
    let err = run_on(
        "MmsmReference",
        "definition M : LinearAlgebra, Analysis\n  let v ∈ ℝ^3,  k ∈ ℝ^2\n  g ≔ index_select(v; dim = 1, index = k)\nmodel m ≔ M\n  where v = (1, 2, 3),  k = (1, 4)\n",
        Inputs::default(),
        &["g"],
    )
    .unwrap_err();
    assert_eq!(err.code, Some("E014"), "{err:?}");
}

/// Phase 3, 2-bis e: convolution and pooling in 1, 2 and 3 spatial axes, batched and not, against an independent
/// oracle written with numpy from torch's formulas (padding, dilation, groups, ceil mode, count_include_pad, divisor).
#[test]
fn reference_convolution_and_pooling() {
    let src = "definition Vision : DeepLearningModel, Inference

  let x ∈ ℝ^{1×2×5×5},  W ∈ ℝ^{3×2×3×3},  b ∈ ℝ^3,  v ∈ ℝ^{2×7},  K ∈ ℝ^{4×1×3}
  let u ∈ ℝ^{1×1×3×3×3},  C ∈ ℝ^{2×1×2×2×2}

  y₁ ≔ conv2d(x; W, b, stride = 2, padding = 1)
  y₂ ≔ conv1d(v; weight = K, padding = 2, dilation = 2, groups = 2)
  y₃ ≔ conv3d(u; weight = C)
  m₁ ≔ max_pool2d(x; kernel_size = 2, ceil_mode = 1)
  m₂ ≔ max_pool1d(v; kernel_size = 3, stride = 2, padding = 1, dilation = 2)
  m₃ ≔ max_pool3d(u; kernel_size = 2, stride = 1)
  a₁ ≔ avg_pool2d(x; kernel_size = (3, 2), stride = 1, padding = (1, 0))
  a₂ ≔ avg_pool2d(x; kernel_size = 3, stride = 2, padding = 1, count_include_pad = 0)
  a₃ ≔ avg_pool1d(v; kernel_size = 2, ceil_mode = 1)
  a₄ ≔ avg_pool2d(x; kernel_size = 2, divisor_override = 3)
  a₅ ≔ avg_pool3d(u; kernel_size = (1, 2, 2))
  a₆ ≔ avg_pool2d(x; kernel_size = 3, stride = 2, padding = 1, ceil_mode = 1)
  p₁ ≔ adaptive_avg_pool1d(v; output_size = 3)
  p₂ ≔ adaptive_max_pool2d(x; output_size = (2, 3))
  p₃ ≔ adaptive_avg_pool3d(u; output_size = 2)
  p₄ ≔ adaptive_max_pool1d(v; output_size = 4)
  p₅ ≔ adaptive_avg_pool2d(x; output_size = 3)
  p₆ ≔ adaptive_max_pool3d(u; output_size = (1, 2, 3))

model vision ≔ Vision
";
    let inputs = tensor_inputs(&[
        (
            "x",
            vec![1, 2, 5, 5],
            vec![
                -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -3.0, -2.0, -1.0, 0.0, 1.0,
                2.0, 3.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -3.0, -2.0, -1.0,
                0.0, 1.0, 2.0, 3.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -3.0,
            ],
        ),
        (
            "W",
            vec![3, 2, 3, 3],
            vec![
                -2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0, 1.0,
                2.0, -2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0,
                1.0, 2.0, -2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0, 1.0,
            ],
        ),
        ("b", vec![3], vec![0.5, -1.0, 2.0]),
        (
            "v",
            vec![2, 7],
            vec![
                -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -2.0, -1.0,
            ],
        ),
        (
            "K",
            vec![4, 1, 3],
            vec![1.0, -1.0, 2.0, 0.0, 3.0, -2.0, 1.0, 1.0, 1.0, -1.0, 0.0, 2.0],
        ),
        (
            "u",
            vec![1, 1, 3, 3, 3],
            vec![
                -1.0, 0.0, 1.0, 2.0, -1.0, 0.0, 1.0, 2.0, -1.0, 0.0, 1.0, 2.0, -1.0, 0.0, 1.0, 2.0, -1.0, 0.0, 1.0,
                2.0, -1.0, 0.0, 1.0, 2.0, -1.0, 0.0, 1.0,
            ],
        ),
        (
            "C",
            vec![2, 1, 2, 2, 2],
            vec![
                1.0, 0.0, -1.0, 2.0, 1.0, 1.0, 0.0, -1.0, 2.0, 0.0, 1.0, 1.0, -1.0, 1.0, 0.0, 2.0,
            ],
        ),
    ]);
    let expected: Vec<(&str, Vec<usize>, Vec<f64>)> = vec![
        (
            "y₁",
            vec![1, 3, 3, 3],
            vec![
                7.5, -12.5, -4.5, -11.5, -9.5, 5.5, 9.5, 19.5, -9.5, -13.0, 6.0, 13.0, 3.0, 10.0, -12.0, 2.0, -13.0,
                1.0, 16.0, 9.0, -10.0, 2.0, -16.0, 15.0, -6.0, -1.0, 1.0,
            ],
        ),
        (
            "y₂",
            vec![4, 7],
            vec![
                2.0, 3.0, 2.0, 4.0, -6.0, -2.0, 4.0, -6.0, -5.0, -4.0, -3.0, 10.0, 9.0, -6.0, 0.0, 2.0, 3.0, 0.0, 3.0,
                0.0, 2.0, 2.0, 4.0, 7.0, -4.0, -3.0, -2.0, -3.0,
            ],
        ),
        (
            "y₃",
            vec![1, 2, 2, 2, 2],
            vec![
                -4.0, 3.0, 5.0, -4.0, 3.0, 2.0, -4.0, 3.0, 0.0, 2.0, 6.0, 0.0, 2.0, 4.0, 0.0, 2.0,
            ],
        ),
        (
            "m₁",
            vec![1, 2, 3, 3],
            vec![
                3.0, 0.0, 1.0, 1.0, 3.0, 2.0, 3.0, -1.0, 0.0, 2.0, 3.0, 3.0, 3.0, 0.0, 1.0, 1.0, 3.0, -3.0,
            ],
        ),
        ("m₂", vec![2, 3], vec![1.0, 3.0, 3.0, 2.0, 2.0, 2.0]),
        ("m₃", vec![1, 1, 2, 2, 2], vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
        (
            "a₁",
            vec![1, 2, 5, 4],
            vec![
                0.0,
                -0.5,
                -1.0,
                -0.333333333333,
                0.166666666667,
                0.0,
                -0.166666666667,
                -0.333333333333,
                0.5,
                0.333333333333,
                0.166666666667,
                0.0,
                -0.333333333333,
                -0.5,
                0.5,
                0.333333333333,
                -0.5,
                -1.0,
                -0.333333333333,
                0.333333333333,
                0.333333333333,
                1.0,
                0.5,
                0.0,
                -0.5,
                0.5,
                0.333333333333,
                0.166666666667,
                -0.166666666667,
                -0.333333333333,
                -0.5,
                0.5,
                0.166666666667,
                0.0,
                -0.166666666667,
                -0.333333333333,
                1.0,
                0.5,
                0.0,
                -0.5,
            ],
        ),
        (
            "a₂",
            vec![1, 2, 3, 3],
            vec![
                0.0,
                -0.833333333333,
                -0.5,
                0.5,
                0.444444444444,
                0.0,
                -0.75,
                -1.0,
                0.5,
                0.5,
                0.833333333333,
                0.0,
                -0.166666666667,
                -0.222222222222,
                0.5,
                1.5,
                0.666666666667,
                -0.75,
            ],
        ),
        ("a₃", vec![2, 4], vec![-1.5, 0.5, 2.5, -2.0, -0.5, 1.5, 0.5, -1.0]),
        (
            "a₄",
            vec![1, 2, 2, 2],
            vec![0.0, -2.0, -0.666666666667, 2.0, 0.666666666667, 1.0, 0.0, -2.0],
        ),
        ("a₅", vec![1, 1, 3, 1, 1], vec![0.0, 0.0, 1.0]),
        (
            "a₆",
            vec![1, 2, 3, 3],
            vec![
                0.0,
                -0.555555555556,
                -0.222222222222,
                0.333333333333,
                0.444444444444,
                0.0,
                -0.333333333333,
                -0.666666666667,
                0.222222222222,
                0.222222222222,
                0.555555555556,
                0.0,
                -0.111111111111,
                -0.222222222222,
                0.333333333333,
                0.666666666667,
                0.444444444444,
                -0.333333333333,
            ],
        ),
        ("p₁", vec![2, 3], vec![-1.0, 1.0, 1.0, 0.0, 2.0, 0.0]),
        (
            "p₂",
            vec![1, 2, 2, 3],
            vec![3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0],
        ),
        ("p₃", vec![1, 1, 2, 2, 2], vec![0.0, 0.5, 0.5, 0.0, 0.5, 1.0, 0.0, 0.5]),
        ("p₄", vec![2, 4], vec![-1.0, 1.0, 3.0, 3.0, 0.0, 2.0, 3.0, -1.0]),
        (
            "p₅",
            vec![1, 2, 3, 3],
            vec![
                0.0,
                -0.833333333333,
                -0.5,
                0.5,
                0.444444444444,
                0.0,
                -0.75,
                -1.0,
                0.5,
                0.5,
                0.833333333333,
                0.0,
                -0.166666666667,
                -0.222222222222,
                0.5,
                1.5,
                0.666666666667,
                -0.75,
            ],
        ),
        ("p₆", vec![1, 1, 1, 2, 3], vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
    ];
    let names: Vec<&str> = expected.iter().map(|(n, _, _)| *n).collect();
    let out = run_on("MmsmReference", src, inputs, &names).unwrap();
    for (name, shape, want) in expected {
        let got = &out.tensors[name];
        assert!(
            got.shape == shape
                && got.data.len() == want.len()
                && got.data.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-9),
            "{name}: {got:?} ≠ {shape:?} {want:?}"
        );
    }
}

/// Phase 3, 2-bis e: the derivative follows the values through a convolution, a max pool and an average pool; the
/// kernel that gives the targets is found again.
#[test]
fn argmin_through_convolution_and_pooling() {
    let src = "definition Fit : Nlp, Optimisation

  let v ∈ ℝ^{1×6},  t ∈ ℝ^{1×4},  m, a ∈ ℝ^{1×2}

  min_{w ∈ ℝ^{1×1×3}}  ‖conv1d(v; weight = w) − t‖² + ‖max_pool1d(conv1d(v; weight = w); kernel_size = 2) − m‖² + ‖avg_pool1d(conv1d(v; weight = w); kernel_size = 2) − a‖²

model fit ≔ Fit solved by QuasiNewton
  where v = [1 2 0 3 1 4],  t = [-3 5 -5 5],  m = [5 5],  a = [1 0]
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    let w = &out.tensors["w"].data;
    assert!(
        w.len() == 3 && w.iter().zip([1.0, -2.0, 1.0]).all(|(g, e)| (g - e).abs() < 1e-6),
        "{:?}",
        out.tensors
    );
}

/// Phase 3, 2-bis e: batch, group and instance normalization, interpolate in every mode and grid_sample in every mode
/// and padding, against an independent oracle written with numpy from torch's formulas.
#[test]
fn reference_normalization_interpolation_and_sampling() {
    let src = "definition Sampling : DeepLearningModel, Inference

  let x ∈ ℝ^{2×3×4},  γ, β, μ, ν ∈ ℝ^3,  q ∈ ℝ^{1×4×2×4},  δ, ε ∈ ℝ^4
  let I ∈ ℝ^{1×2×3×4},  l ∈ ℝ^{1×1×5},  V ∈ ℝ^{1×1×2×2×2},  G ∈ ℝ^{1×2×3×2}

  b₁ ≔ BatchNorm(x; γ, β)
  b₂ ≔ batch_norm(x; γ, β, mean = μ, var = ν)
  b₃ ≔ BatchNorm(q)
  g₁ ≔ GroupNorm(q; weight = δ, bias = ε, groups = 2)
  g₂ ≔ group_norm(q; groups = 4)
  n₁ ≔ InstanceNorm(x; γ, β)
  n₂ ≔ instance_norm(q)
  u₁ ≔ interpolate(I; scale_factor = 2)
  u₂ ≔ interpolate(I; size = (5, 7), mode = \"nearest-exact\")
  u₃ ≔ interpolate(I; size = (5, 6), mode = \"bilinear\")
  u₄ ≔ interpolate(I; scale_factor = (1.5, 2.5), mode = \"bilinear\")
  u₅ ≔ interpolate(I; size = (4, 7), mode = \"bilinear\", align_corners = 1)
  u₆ ≔ interpolate(I; size = (5, 6), mode = \"bicubic\")
  u₇ ≔ interpolate(I; scale_factor = 2, mode = \"bicubic\", align_corners = 1)
  u₈ ≔ interpolate(l; size = 8, mode = \"linear\")
  u₉ ≔ interpolate(V; scale_factor = 1.5, mode = \"trilinear\")
  u₁₀ ≔ interpolate(l; size = 3)
  s₁ ≔ grid_sample(I; grid = G)
  s₂ ≔ grid_sample(I; grid = G, mode = \"nearest\", padding_mode = \"border\")
  s₃ ≔ grid_sample(I; grid = G, padding_mode = \"reflection\", align_corners = 1)
  s₄ ≔ grid_sample(I; grid = G, mode = \"bicubic\")
  s₅ ≔ grid_sample(I; grid = G, mode = \"bicubic\", padding_mode = \"reflection\")
  s₆ ≔ grid_sample(I; grid = G, padding_mode = \"border\", align_corners = 1)

model sampling ≔ Sampling
";
    let inputs = tensor_inputs(&[
        (
            "x",
            vec![2, 3, 4],
            vec![
                -1.0,
                -0.4,
                0.2,
                0.8,
                1.4,
                -0.5,
                0.10000000000000009,
                0.7000000000000001,
                1.3,
                1.9,
                0.0,
                0.6000000000000001,
                1.2000000000000002,
                1.8,
                2.4000000000000004,
                0.5,
                1.1,
                1.7000000000000002,
                2.3,
                2.9000000000000004,
                1.0,
                1.6,
                2.2,
                2.8000000000000003,
            ],
        ),
        ("γ", vec![3], vec![1.5, -0.5, 2.0]),
        ("β", vec![3], vec![0.1, 0.2, -0.3]),
        ("μ", vec![3], vec![0.5, 1.0, -1.0]),
        ("ν", vec![3], vec![2.0, 0.5, 1.5]),
        (
            "q",
            vec![1, 4, 2, 4],
            vec![
                -0.75,
                -0.45,
                -0.15,
                0.15000000000000002,
                0.45,
                0.75,
                1.05,
                -0.39999999999999997,
                -0.09999999999999998,
                0.2,
                0.5,
                0.8,
                1.1,
                1.4,
                -0.04999999999999993,
                0.25,
                0.55,
                0.8500000000000001,
                1.15,
                1.4500000000000002,
                1.75,
                0.30000000000000004,
                0.6000000000000001,
                0.9000000000000001,
                1.2000000000000002,
                1.5,
                1.8,
                2.1,
                0.6500000000000001,
                0.9500000000000002,
                1.25,
                1.55,
            ],
        ),
        ("δ", vec![4], vec![1.0, 2.0, -1.0, 0.5]),
        ("ε", vec![4], vec![0.0, 1.0, 0.0, -1.0]),
        (
            "I",
            vec![1, 2, 3, 4],
            vec![
                -4.0,
                -2.9,
                -1.8,
                -0.7,
                0.4,
                1.5,
                2.6,
                3.7,
                4.8,
                -3.1,
                -2.0,
                -0.8999999999999999,
                0.20000000000000018,
                1.3,
                2.4000000000000004,
                3.5,
                4.6,
                5.7,
                -2.2,
                -1.0999999999999999,
                0.0,
                1.1,
                2.2,
                3.3000000000000003,
            ],
        ),
        ("l", vec![1, 1, 5], vec![1.0, 3.0, -2.0, 4.0, 0.0]),
        ("V", vec![1, 1, 2, 2, 2], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        (
            "G",
            vec![1, 2, 3, 2],
            vec![-1.0, -1.0, 0.3, -0.2, 1.2, 0.5, 0.9, 1.1, -0.6, 0.4, 0.0, 0.0],
        ),
    ]);
    let expected: Vec<(&str, Vec<usize>, Vec<f64>)> = vec![
        (
            "b₁",
            vec![2, 3, 4],
            vec![
                -2.3204997670108862,
                -1.4598776276292373,
                -0.5992554882475893,
                0.26136665113405916,
                0.1103518604810783,
                1.0187863409394848,
                0.7319122944789354,
                0.44503824801838593,
                -0.5973484134722462,
                0.829923971194533,
                -3.689771913583602,
                -2.2624995289168224,
                0.8351147440551582,
                1.6957368834368065,
                2.5563590228184556,
                -0.16894441855676515,
                0.25378888371135294,
                -0.03308516274919657,
                -0.3199592092097458,
                -0.6068332556702956,
                -1.3109846058056362,
                0.11628777886114361,
                1.5435601635279235,
                2.9708325481947035,
            ],
        ),
        (
            "b₂",
            vec![2, 3, 4],
            vec![
                -1.490986280209003,
                -0.8545917681254019,
                -0.2181972560418006,
                0.4181972560418007,
                -0.08283988408991994,
                1.2606495653371999,
                0.8363897392023198,
                0.41212991306743996,
                3.455871752715896,
                4.435664383859174,
                1.3329877185721288,
                2.3127803497154065,
                0.8424602640975349,
                1.4788547761811361,
                2.115249288264738,
                0.1,
                0.12929002897751996,
                -0.2949697971573601,
                -0.7192296232922397,
                -1.1434894494271202,
                2.965975437144258,
                3.945768068287535,
                4.925560699430813,
                5.90535333057409,
            ],
        ),
        (
            "b₃",
            vec![1, 4, 2, 4],
            vec![
                -1.4089065264284162,
                -0.9004289830557546,
                -0.3919514396830932,
                0.11652610368956826,
                0.6250036470622298,
                1.1334811904348912,
                1.6419587338075525,
                -0.8156827258269777,
                -1.2029969054870906,
                -0.6137739313709647,
                -0.024550957254838714,
                0.5646720168612873,
                1.1538949909774134,
                1.7431179650935391,
                -1.1047930764677363,
                -0.5155701023516104,
                -0.8677277676418776,
                -0.20660184943854207,
                0.45452406876479295,
                1.115649986968129,
                1.776775905171464,
                -1.4186660328113239,
                -0.7575401146079882,
                -0.09641419640465274,
                -0.4034625692778068,
                0.28818754948414804,
                0.9798376682461034,
                1.6714877870080587,
                -1.6714877870080582,
                -0.9798376682461029,
                -0.28818754948414804,
                0.4034625692778073,
            ],
        ),
        (
            "g₁",
            vec![1, 4, 2, 4],
            vec![
                -1.7691462739638402,
                -1.2621670432159935,
                -0.7551878124681467,
                -0.24820858172030003,
                0.2587706490275467,
                0.7657498797753934,
                1.2727291105232403,
                -1.177670504758019,
                -0.3413825480203445,
                0.6725759134753488,
                1.6865343749710422,
                2.700492836466736,
                3.71445129796243,
                4.728409759458122,
                -0.17238947110439562,
                0.8415689903912977,
                1.2348693396249775,
                0.626933664732681,
                0.018997989840384984,
                -0.5889376850519119,
                -1.196873359944208,
                1.7414824020352244,
                1.133546727142928,
                0.5256110522506315,
                -0.9588376886791675,
                -0.6548698512330196,
                -0.35090201378687125,
                -0.046934176340723055,
                -1.5161120573304392,
                -1.212144219884291,
                -0.908176382438143,
                -0.6042085449919947,
            ],
        ),
        (
            "g₂",
            vec![1, 4, 2, 4],
            vec![
                -1.4089065264284162,
                -0.9004289830557546,
                -0.3919514396830932,
                0.11652610368956826,
                0.6250036470622298,
                1.1334811904348912,
                1.6419587338075525,
                -0.8156827258269777,
                -1.2029969054870906,
                -0.6137739313709647,
                -0.024550957254838714,
                0.5646720168612873,
                1.1538949909774134,
                1.7431179650935391,
                -1.1047930764677363,
                -0.5155701023516104,
                -0.8677277676418776,
                -0.20660184943854207,
                0.45452406876479295,
                1.115649986968129,
                1.776775905171464,
                -1.4186660328113239,
                -0.7575401146079882,
                -0.09641419640465274,
                -0.4034625692778068,
                0.28818754948414804,
                0.9798376682461034,
                1.6714877870080587,
                -1.6714877870080582,
                -0.9798376682461029,
                -0.28818754948414804,
                0.4034625692778073,
            ],
        ),
        (
            "n₁",
            vec![2, 3, 4],
            vec![
                -1.9124388194427069,
                -0.5708129398142358,
                0.7708129398142355,
                2.112438819442707,
                -0.49158677024990033,
                0.856120782031957,
                0.4305289234166335,
                0.00493706480131012,
                0.6777928746812631,
                2.354009231277714,
                -2.9540092312777144,
                -1.277792874681263,
                -0.48518880559606936,
                0.7915867702499002,
                2.068362346095871,
                -1.9747603107497014,
                0.8708129398142355,
                0.42360431327141174,
                -0.023604313271411714,
                -0.47081293981423583,
                -2.983251759256943,
                -1.1944172530856483,
                0.5944172530856469,
                2.383251759256942,
            ],
        ),
        (
            "n₂",
            vec![1, 4, 2, 4],
            vec![
                -1.4089065264284162,
                -0.9004289830557546,
                -0.3919514396830932,
                0.11652610368956826,
                0.6250036470622298,
                1.1334811904348912,
                1.6419587338075525,
                -0.8156827258269777,
                -1.2029969054870906,
                -0.6137739313709647,
                -0.024550957254838714,
                0.5646720168612873,
                1.1538949909774134,
                1.7431179650935391,
                -1.1047930764677363,
                -0.5155701023516104,
                -0.8677277676418776,
                -0.20660184943854207,
                0.45452406876479295,
                1.115649986968129,
                1.776775905171464,
                -1.4186660328113239,
                -0.7575401146079882,
                -0.09641419640465274,
                -0.4034625692778068,
                0.28818754948414804,
                0.9798376682461034,
                1.6714877870080587,
                -1.6714877870080582,
                -0.9798376682461029,
                -0.28818754948414804,
                0.4034625692778073,
            ],
        ),
        (
            "u₁",
            vec![1, 2, 6, 8],
            vec![
                -4.0,
                -4.0,
                -2.9,
                -2.9,
                -1.8,
                -1.8,
                -0.7,
                -0.7,
                -4.0,
                -4.0,
                -2.9,
                -2.9,
                -1.8,
                -1.8,
                -0.7,
                -0.7,
                0.4,
                0.4,
                1.5,
                1.5,
                2.6,
                2.6,
                3.7,
                3.7,
                0.4,
                0.4,
                1.5,
                1.5,
                2.6,
                2.6,
                3.7,
                3.7,
                4.8,
                4.8,
                -3.1,
                -3.1,
                -2.0,
                -2.0,
                -0.8999999999999999,
                -0.8999999999999999,
                4.8,
                4.8,
                -3.1,
                -3.1,
                -2.0,
                -2.0,
                -0.8999999999999999,
                -0.8999999999999999,
                0.20000000000000018,
                0.20000000000000018,
                1.3,
                1.3,
                2.4000000000000004,
                2.4000000000000004,
                3.5,
                3.5,
                0.20000000000000018,
                0.20000000000000018,
                1.3,
                1.3,
                2.4000000000000004,
                2.4000000000000004,
                3.5,
                3.5,
                4.6,
                4.6,
                5.7,
                5.7,
                -2.2,
                -2.2,
                -1.0999999999999999,
                -1.0999999999999999,
                4.6,
                4.6,
                5.7,
                5.7,
                -2.2,
                -2.2,
                -1.0999999999999999,
                -1.0999999999999999,
                0.0,
                0.0,
                1.1,
                1.1,
                2.2,
                2.2,
                3.3000000000000003,
                3.3000000000000003,
                0.0,
                0.0,
                1.1,
                1.1,
                2.2,
                2.2,
                3.3000000000000003,
                3.3000000000000003,
            ],
        ),
        (
            "u₂",
            vec![1, 2, 5, 7],
            vec![
                -4.0,
                -4.0,
                -2.9,
                -1.8,
                -1.8,
                -0.7,
                -0.7,
                -4.0,
                -4.0,
                -2.9,
                -1.8,
                -1.8,
                -0.7,
                -0.7,
                0.4,
                0.4,
                1.5,
                2.6,
                2.6,
                3.7,
                3.7,
                4.8,
                4.8,
                -3.1,
                -2.0,
                -2.0,
                -0.8999999999999999,
                -0.8999999999999999,
                4.8,
                4.8,
                -3.1,
                -2.0,
                -2.0,
                -0.8999999999999999,
                -0.8999999999999999,
                0.20000000000000018,
                0.20000000000000018,
                1.3,
                2.4000000000000004,
                2.4000000000000004,
                3.5,
                3.5,
                0.20000000000000018,
                0.20000000000000018,
                1.3,
                2.4000000000000004,
                2.4000000000000004,
                3.5,
                3.5,
                4.6,
                4.6,
                5.7,
                -2.2,
                -2.2,
                -1.0999999999999999,
                -1.0999999999999999,
                0.0,
                0.0,
                1.1,
                2.2,
                2.2,
                3.3000000000000003,
                3.3000000000000003,
                0.0,
                0.0,
                1.1,
                2.2,
                2.2,
                3.3000000000000003,
                3.3000000000000003,
            ],
        ),
        (
            "u₃",
            vec![1, 2, 5, 6],
            vec![
                -4.0,
                -3.45,
                -2.716666666666667,
                -1.9833333333333338,
                -1.25,
                -0.7,
                -2.24,
                -1.6900000000000004,
                -0.956666666666667,
                -0.22333333333333405,
                0.5099999999999996,
                1.0599999999999998,
                0.4,
                0.95,
                1.6833333333333331,
                2.4166666666666665,
                3.1500000000000004,
                3.7,
                3.0400000000000005,
                0.8899999999999999,
                -1.076666666666667,
                -0.34333333333333393,
                0.3899999999999997,
                0.9399999999999998,
                4.8,
                0.8499999999999999,
                -2.916666666666667,
                -2.1833333333333336,
                -1.45,
                -0.8999999999999998,
                0.20000000000000018,
                0.7500000000000001,
                1.4833333333333332,
                2.216666666666667,
                2.95,
                3.5,
                1.9599999999999995,
                2.51,
                2.6433333333333335,
                0.9766666666666679,
                1.1100000000000005,
                1.6600000000000001,
                4.6,
                5.15,
                4.383333333333335,
                -0.8833333333333311,
                -1.65,
                -1.0999999999999999,
                1.8399999999999994,
                2.3899999999999997,
                2.5233333333333334,
                0.8566666666666678,
                0.9900000000000004,
                1.5400000000000007,
                0.0,
                0.55,
                1.2833333333333332,
                2.0166666666666666,
                2.7500000000000004,
                3.3000000000000003,
            ],
        ),
        (
            "u₄",
            vec![1, 2, 4, 10],
            vec![
                -4.0,
                -3.8899999999999997,
                -3.45,
                -3.01,
                -2.57,
                -2.13,
                -1.69,
                -1.25,
                -0.8099999999999996,
                -0.7,
                -1.8,
                -1.69,
                -1.25,
                -0.8099999999999998,
                -0.36999999999999994,
                0.07000000000000017,
                0.5100000000000001,
                0.9500000000000001,
                1.3900000000000006,
                1.5,
                1.1333333333333326,
                1.0933333333333328,
                0.9333333333333333,
                0.7733333333333339,
                1.063333333333334,
                1.5033333333333343,
                1.9433333333333345,
                2.383333333333334,
                2.8233333333333346,
                2.9333333333333345,
                4.066666666666665,
                3.426666666666665,
                0.8666666666666665,
                -1.6933333333333334,
                -2.0033333333333316,
                -1.5633333333333317,
                -1.123333333333332,
                -0.6833333333333318,
                -0.24333333333333146,
                -0.13333333333333186,
                0.20000000000000018,
                0.3100000000000003,
                0.7500000000000001,
                1.1900000000000002,
                1.6300000000000001,
                2.0700000000000003,
                2.5100000000000007,
                2.95,
                3.3900000000000006,
                3.5,
                2.4,
                2.5100000000000002,
                2.95,
                3.39,
                2.48,
                1.1199999999999994,
                0.2100000000000003,
                0.6500000000000001,
                1.0900000000000005,
                1.2000000000000002,
                3.833333333333334,
                3.9433333333333342,
                4.383333333333335,
                4.823333333333334,
                3.013333333333333,
                0.45333333333333176,
                -1.3566666666666676,
                -0.9166666666666673,
                -0.47666666666666674,
                -0.36666666666666714,
                0.7666666666666679,
                0.876666666666668,
                1.316666666666668,
                1.7566666666666684,
                1.746666666666667,
                1.586666666666666,
                1.5766666666666656,
                2.0166666666666657,
                2.4566666666666657,
                2.5666666666666655,
            ],
        ),
        (
            "u₅",
            vec![1, 2, 4, 7],
            vec![
                -4.0,
                -3.45,
                -2.9,
                -2.35,
                -1.8,
                -1.25,
                -0.7,
                -1.0666666666666669,
                -0.5166666666666668,
                0.033333333333333215,
                0.5833333333333333,
                1.1333333333333333,
                1.6833333333333333,
                2.2333333333333334,
                1.8666666666666663,
                0.9166666666666665,
                -0.033333333333333215,
                0.5166666666666668,
                1.066666666666667,
                1.6166666666666674,
                2.1666666666666674,
                4.8,
                0.8499999999999999,
                -3.1,
                -2.55,
                -2.0,
                -1.45,
                -0.8999999999999999,
                0.20000000000000018,
                0.7500000000000001,
                1.3,
                1.85,
                2.4000000000000004,
                2.95,
                3.5,
                3.1333333333333333,
                3.683333333333333,
                4.233333333333333,
                1.7833333333333332,
                -0.6666666666666666,
                -0.11666666666666659,
                0.43333333333333357,
                3.066666666666667,
                3.6166666666666667,
                4.166666666666667,
                1.716666666666667,
                -0.7333333333333337,
                -0.18333333333333346,
                0.3666666666666666,
                0.0,
                0.55,
                1.1,
                1.6500000000000001,
                2.2,
                2.75,
                3.3000000000000003,
            ],
        ),
        (
            "u₆",
            vec![1, 2, 5, 6],
            vec![
                -4.5178861111111095,
                -3.975525000000001,
                -3.0881407407407413,
                -2.4566592592592587,
                -1.5692750000000006,
                -1.0269138888888893,
                -2.76133611111111,
                -1.8387250000000006,
                -0.5710907407407397,
                0.01539074074074158,
                0.8915249999999995,
                1.433886111111111,
                0.30451388888888886,
                0.8468749999999999,
                1.7342592592592605,
                2.3657407407407414,
                3.253125,
                3.795486111111112,
                3.792238888888887,
                1.102475,
                -1.2422657407407423,
                -0.22828425925926144,
                0.7547249999999998,
                1.297086111111111,
                5.983163888888883,
                0.7372749999999995,
                -4.163590740740742,
                -2.8471092592592626,
                -1.7884749999999996,
                -1.246113888888889,
                -0.31788611111111087,
                0.1434749999999997,
                1.2358592592592612,
                2.483340740740742,
                3.575725000000001,
                4.0370861111111145,
                2.1429138888888866,
                3.073399999999999,
                2.978492592592592,
                0.6583074074074081,
                0.5634000000000006,
                1.4938861111111121,
                4.504513888888885,
                5.890624999999999,
                4.6425925925925915,
                -1.142592592592593,
                -2.3906250000000004,
                -1.0045138888888885,
                2.006113888888887,
                2.936599999999999,
                2.8416925925925924,
                0.5215074074074079,
                0.4266000000000005,
                1.357086111111112,
                -0.5370861111111108,
                -0.0757250000000006,
                1.0166592592592603,
                2.2641407407407415,
                3.356525,
                3.817886111111111,
            ],
        ),
        (
            "u₇",
            vec![1, 2, 6, 8],
            vec![
                -4.0,
                -3.624781341107873,
                -3.1196793002915473,
                -2.537609329446064,
                -2.162390670553934,
                -1.5803206997084551,
                -1.0752186588921289,
                -0.7,
                -2.6095999999999995,
                -1.9623346938775519,
                -1.1596816326530623,
                -0.4283638483964997,
                -0.09565247813410888,
                0.45807930029154603,
                0.9631813411078719,
                1.3384000000000005,
                -0.7968000000000018,
                -0.05885247813411352,
                0.8429842565597654,
                1.6240513119533544,
                1.9425935860058305,
                2.486879300291547,
                2.991981341107872,
                3.3672000000000004,
                1.596800000000007,
                1.3070157434402367,
                1.0847708454810499,
                1.3020128279883374,
                1.7811381924198217,
                2.4324793002915466,
                2.93758134110787,
                3.3127999999999997,
                3.4096,
                1.4724221574344039,
                -0.5516594752186574,
                -1.2381959183673472,
                -0.5016653061224519,
                0.3212793002915453,
                0.826381341107871,
                1.2015999999999996,
                4.8,
                1.3967930029154547,
                -2.230758017492709,
                -3.7215743440233253,
                -2.755976676384843,
                -1.7803206997084553,
                -1.2752186588921288,
                -0.8999999999999999,
                0.20000000000000018,
                0.5752186588921274,
                1.0803206997084551,
                1.6623906705539382,
                2.037609329446064,
                2.619679300291547,
                3.1247813411078718,
                3.5,
                2.2384000000000004,
                2.939507871720118,
                3.444609912536445,
                2.608458309037902,
                1.028341690962098,
                0.19219008746355717,
                0.6972921282798822,
                1.3983999999999992,
                4.2672,
                5.294197084548109,
                5.799299125364435,
                3.5449259475218664,
                0.0094740524781333,
                -2.244899125364431,
                -1.7397970845481046,
                -0.712799999999999,
                4.212799999999999,
                5.239797084548107,
                5.744899125364434,
                3.490525947521866,
                -0.04492594752186651,
                -2.299299125364431,
                -1.794197084548104,
                -0.7671999999999982,
                2.101599999999999,
                2.8027078717201173,
                3.3078099125364435,
                2.4716583090379016,
                0.8915416909620983,
                0.05539008746355803,
                0.5604921282798835,
                1.2616000000000005,
                0.0,
                0.37521865889212735,
                0.880320699708455,
                1.4623906705539382,
                1.837609329446064,
                2.419679300291547,
                2.924781341107872,
                3.3000000000000003,
            ],
        ),
        (
            "u₈",
            vec![1, 1, 8],
            vec![1.0, 1.875, 2.6875, -0.4375, -0.125, 3.625, 1.75, 0.0],
        ),
        (
            "u₉",
            vec![1, 1, 3, 3, 3],
            vec![
                0.0,
                0.5,
                1.0,
                1.0,
                1.5,
                2.0,
                2.0,
                2.5,
                3.0,
                2.0,
                2.5,
                3.0,
                3.0,
                3.5,
                4.0,
                4.0,
                4.499999999999999,
                5.0,
                4.0,
                4.5,
                4.999999999999999,
                5.0,
                5.499999999999999,
                6.0,
                6.0,
                6.499999999999999,
                7.0,
            ],
        ),
        ("u₁₀", vec![1, 1, 3], vec![1.0, 3.0, 4.0]),
        (
            "s₁",
            vec![1, 2, 2, 3],
            vec![
                -1.0,
                1.390000000000001,
                0.024999999999999925,
                -0.2204999999999998,
                1.7499999999999991,
                2.05,
                0.050000000000000044,
                -0.7100000000000007,
                0.21999999999999925,
                0.8084999999999994,
                2.1700000000000017,
                1.75,
            ],
        ),
        (
            "s₂",
            vec![1, 2, 2, 3],
            vec![
                -4.0,
                2.6,
                -0.8999999999999999,
                -0.8999999999999999,
                4.8,
                2.6,
                0.20000000000000018,
                -2.2,
                3.3000000000000003,
                3.3000000000000003,
                0.0,
                -2.2,
            ],
        ),
        (
            "s₃",
            vec![1, 2, 2, 3],
            vec![
                -4.0,
                1.6650000000000005,
                1.0699999999999998,
                -0.605,
                0.6599999999999997,
                2.05,
                0.20000000000000018,
                -0.9750000000000013,
                0.7699999999999998,
                2.6949999999999994,
                3.420000000000001,
                1.75,
            ],
        ),
        (
            "s₄",
            vec![1, 2, 2, 3],
            vec![
                -1.2578125,
                1.978833137500001,
                0.024768261718749768,
                -0.3737293546874977,
                2.8355989000000004,
                2.05,
                -0.2078124999999999,
                -1.5792617000000013,
                0.2123432617187494,
                1.0219869515624989,
                2.811373300000003,
                1.7499999999999998,
            ],
        ),
        (
            "s₅",
            vec![1, 2, 2, 3],
            vec![
                -5.03125,
                2.036575000000006,
                0.37112499999999965,
                -1.5116249999999956,
                2.127793000000001,
                2.05,
                -0.8312499999999998,
                -1.6991609375000036,
                2.2156562500000003,
                4.223999999999997,
                2.5521400000000027,
                1.7499999999999998,
            ],
        ),
        (
            "s₆",
            vec![1, 2, 2, 3],
            vec![
                -4.0,
                1.6650000000000005,
                1.4000000000000001,
                -1.0650000000000004,
                0.6599999999999997,
                2.05,
                0.20000000000000018,
                -0.9750000000000013,
                1.1,
                3.1350000000000002,
                3.420000000000001,
                1.75,
            ],
        ),
    ];
    let names: Vec<&str> = expected.iter().map(|(n, _, _)| *n).collect();
    let out = run_on("MmsmReference", src, inputs, &names).unwrap();
    for (name, shape, want) in expected {
        let got = &out.tensors[name];
        assert!(
            got.shape == shape
                && got.data.len() == want.len()
                && got.data.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-9),
            "{name}: {got:?} ≠ {shape:?} {want:?}"
        );
    }
}

/// Phase 3, 2-bis e: the derivative follows the values through a batch normalization (its mean and variance
/// included) and an interpolation: the scale γ and shift β that give the target are found again.
#[test]
fn argmin_through_normalization_and_interpolation() {
    let src = "definition Fit : Nlp, Optimisation

  let x, t ∈ ℝ^{1×2×3},  u ∈ ℝ^{1×2×6}

  min_{γ, β ∈ ℝ^2}  ‖BatchNorm(x; γ, β) − t‖² + ‖interpolate(BatchNorm(x; γ, β); size = 6, mode = \"linear\") − u‖²

model fit ≔ Fit solved by QuasiNewton
  starting from γ = 1,  β = 0
";
    // BatchNorm(x) per channel is (−1, 0, 1) / √(var + 10⁻⁵), var = 2/3 and 8/3; with γ = (2, −1), β = (0.5, 3)
    // the targets follow
    let (s1, s2) = (1.0 / (2.0f64 / 3.0 + 1e-5).sqrt(), 2.0 / (8.0f64 / 3.0 + 1e-5).sqrt());
    let t = vec![0.5 - 2.0 * s1, 0.5, 0.5 + 2.0 * s1, 3.0 + s2, 3.0, 3.0 - s2];
    let lin = |row: &[f64]| -> Vec<f64> {
        (0..6)
            .map(|o| {
                let real = ((o as f64 + 0.5) * 0.5 - 0.5).max(0.0);
                let i = (real.floor() as usize).min(2);
                let j = if i < 2 { i + 1 } else { i };
                let l = real - i as f64;
                row[i] * (1.0 - l) + row[j] * l
            })
            .collect()
    };
    let u: Vec<f64> = [lin(&t[..3]), lin(&t[3..])].concat();
    let inputs = tensor_inputs(&[
        ("x", vec![1, 2, 3], vec![1.0, 2.0, 3.0, -2.0, 0.0, 2.0]),
        ("t", vec![1, 2, 3], t),
        ("u", vec![1, 2, 6], u),
    ]);
    let out = run_on("MmsmArgmin", src, inputs, &[]).unwrap();
    let (g, b) = (&out.tensors["γ"].data, &out.tensors["β"].data);
    assert!(
        g.iter()
            .zip([2.0, -1.0])
            .chain(b.iter().zip([0.5, 3.0]))
            .all(|(x, e)| (x - e).abs() < 1e-5),
        "{:?}",
        out.tensors
    );
}

/// Phase 3, 2-bis e: unfold and fold with dilation, padding and stride, embedding_bag in its modes, cdist and pdist
/// for several p, against an independent oracle written with numpy from torch's formulas.
// the expected values are numpy's, digit for digit: √2 among them is a distance, not the constant
#[test]
#[allow(clippy::approx_constant)]
fn reference_patches_bags_and_distances() {
    let src = "definition Patches : DeepLearningModel, Inference

  let I ∈ ℝ^{1×2×4×5},  J ∈ ℝ^{2×3×4},  U ∈ ℝ^{1×12×9},  V ∈ ℝ^{1×8×15},  K ∈ ℝ^{8×4}
  let W ∈ ℝ^{5×3},  i, w ∈ ℝ^{2×3},  X ∈ ℝ^{2×3×3},  Y ∈ ℝ^{2×2×3},  M ∈ ℝ^{4×3}

  f₁ ≔ unfold(I; kernel_size = (2, 3))
  f₂ ≔ unfold(I; kernel_size = 2, dilation = (1, 2), padding = 1, stride = (2, 1))
  f₃ ≔ unfold(J; kernel_size = 2, stride = 2)
  f₄ ≔ fold(U; output_size = (4, 5), kernel_size = (2, 3))
  f₅ ≔ fold(V; output_size = (4, 5), kernel_size = 2, dilation = (1, 2), padding = 1, stride = (2, 1))
  f₆ ≔ fold(K; output_size = (3, 4), kernel_size = 2, stride = (1, 2))
  e₁ ≔ embedding_bag(i; W, mode = \"sum\")
  e₂ ≔ embedding_bag(i; W)
  e₃ ≔ embedding_bag(i; W, mode = \"max\")
  e₄ ≔ embedding_bag(i; W, mode = \"sum\", per_sample_weights = w)
  c₁ ≔ cdist(X, Y)
  c₂ ≔ cdist(X, Y; p = 1)
  c₃ ≔ cdist(X, Y; p = 3.5)
  c₄ ≔ cdist(X, Y; p = 0)
  c₅ ≔ cdist(squeeze(X[1, :, :]; dim = 1), squeeze(Y[2, :, :]; dim = 1))
  p₁ ≔ pdist(M)
  p₂ ≔ pdist(M; p = 1)
  p₃ ≔ pdist(M; p = 0.5)
  p₄ ≔ pdist(M; p = 0)

model patches ≔ Patches
";
    let inputs = tensor_inputs(&[
        (
            "I",
            vec![1, 2, 4, 5],
            vec![
                -3.0,
                -1.9,
                -0.8,
                0.30000000000000004,
                1.4,
                2.5,
                3.6,
                -2.3,
                -1.2,
                -0.09999999999999998,
                1.0,
                2.1,
                3.2,
                4.3,
                -1.5999999999999999,
                -0.5,
                0.6000000000000001,
                1.7000000000000002,
                2.8,
                3.9000000000000004,
                5.0,
                -0.8999999999999999,
                0.20000000000000018,
                1.3000000000000003,
                2.4000000000000004,
                3.5,
                4.6,
                5.7,
                -0.19999999999999973,
                0.9000000000000004,
                2.0,
                3.1,
                4.2,
                5.300000000000001,
                6.4,
                0.5,
                1.6,
                2.7,
                3.8000000000000003,
                4.9,
            ],
        ),
        (
            "J",
            vec![2, 3, 4],
            vec![
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0,
                19.0, 20.0, 21.0, 22.0, 23.0,
            ],
        ),
        (
            "U",
            vec![1, 12, 9],
            vec![
                -3.0,
                -1.9,
                -0.8,
                2.5,
                3.6,
                -2.3,
                1.0,
                2.1,
                3.2,
                -1.9,
                -0.8,
                0.30000000000000004,
                3.6,
                -2.3,
                -1.2,
                2.1,
                3.2,
                4.3,
                -0.8,
                0.30000000000000004,
                1.4,
                -2.3,
                -1.2,
                -0.09999999999999998,
                3.2,
                4.3,
                -1.5999999999999999,
                2.5,
                3.6,
                -2.3,
                1.0,
                2.1,
                3.2,
                -0.5,
                0.6000000000000001,
                1.7000000000000002,
                3.6,
                -2.3,
                -1.2,
                2.1,
                3.2,
                4.3,
                0.6000000000000001,
                1.7000000000000002,
                2.8,
                -2.3,
                -1.2,
                -0.09999999999999998,
                3.2,
                4.3,
                -1.5999999999999999,
                1.7000000000000002,
                2.8,
                3.9000000000000004,
                5.0,
                -0.8999999999999999,
                0.20000000000000018,
                3.5,
                4.6,
                5.7,
                2.0,
                3.1,
                4.2,
                -0.8999999999999999,
                0.20000000000000018,
                1.3000000000000003,
                4.6,
                5.7,
                -0.19999999999999973,
                3.1,
                4.2,
                5.300000000000001,
                0.20000000000000018,
                1.3000000000000003,
                2.4000000000000004,
                5.7,
                -0.19999999999999973,
                0.9000000000000004,
                4.2,
                5.300000000000001,
                6.4,
                3.5,
                4.6,
                5.7,
                2.0,
                3.1,
                4.2,
                0.5,
                1.6,
                2.7,
                4.6,
                5.7,
                -0.19999999999999973,
                3.1,
                4.2,
                5.300000000000001,
                1.6,
                2.7,
                3.8000000000000003,
                5.7,
                -0.19999999999999973,
                0.9000000000000004,
                4.2,
                5.300000000000001,
                6.4,
                2.7,
                3.8000000000000003,
                4.9,
            ],
        ),
        (
            "V",
            vec![1, 8, 15],
            vec![
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                2.5,
                3.6,
                -2.3,
                -1.2,
                0.0,
                -0.5,
                0.6000000000000001,
                1.7000000000000002,
                2.8,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                3.6,
                -2.3,
                -1.2,
                -0.09999999999999998,
                0.0,
                0.6000000000000001,
                1.7000000000000002,
                2.8,
                3.9000000000000004,
                0.0,
                0.0,
                -3.0,
                -1.9,
                -0.8,
                0.30000000000000004,
                0.0,
                1.0,
                2.1,
                3.2,
                4.3,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -1.9,
                -0.8,
                0.30000000000000004,
                1.4,
                0.0,
                2.1,
                3.2,
                4.3,
                -1.5999999999999999,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                3.5,
                4.6,
                5.7,
                -0.19999999999999973,
                0.0,
                0.5,
                1.6,
                2.7,
                3.8000000000000003,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                4.6,
                5.7,
                -0.19999999999999973,
                0.9000000000000004,
                0.0,
                1.6,
                2.7,
                3.8000000000000003,
                4.9,
                0.0,
                0.0,
                5.0,
                -0.8999999999999999,
                0.20000000000000018,
                1.3000000000000003,
                0.0,
                2.0,
                3.1,
                4.2,
                5.300000000000001,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.8999999999999999,
                0.20000000000000018,
                1.3000000000000003,
                2.4000000000000004,
                0.0,
                3.1,
                4.2,
                5.300000000000001,
                6.4,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ),
        (
            "K",
            vec![8, 4],
            vec![
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0,
                19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0,
            ],
        ),
        (
            "W",
            vec![5, 3],
            vec![
                -1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5, 1.5, -1.5, -0.5, 0.5,
            ],
        ),
        ("i", vec![2, 3], vec![0.0, 2.0, 4.0, 1.0, 1.0, 3.0]),
        ("w", vec![2, 3], vec![0.5, 2.0, -1.0, 1.0, 3.0, 0.25]),
        (
            "X",
            vec![2, 3, 3],
            vec![
                0.0, 1.0, 2.0, 3.0, -1.0, 0.5, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, -1.0, -1.0, 4.0,
            ],
        ),
        (
            "Y",
            vec![2, 2, 3],
            vec![1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -2.0, 0.5],
        ),
        (
            "M",
            vec![4, 3],
            vec![0.0, 1.0, 2.0, 3.0, -1.0, 0.5, 1.0, 1.0, 1.0, 2.0, 2.0, -2.0],
        ),
    ]);
    let expected: Vec<(&str, Vec<usize>, Vec<f64>)> = vec![
        (
            "f₁",
            vec![1, 12, 9],
            vec![
                -3.0,
                -1.9,
                -0.8,
                2.5,
                3.6,
                -2.3,
                1.0,
                2.1,
                3.2,
                -1.9,
                -0.8,
                0.30000000000000004,
                3.6,
                -2.3,
                -1.2,
                2.1,
                3.2,
                4.3,
                -0.8,
                0.30000000000000004,
                1.4,
                -2.3,
                -1.2,
                -0.09999999999999998,
                3.2,
                4.3,
                -1.5999999999999999,
                2.5,
                3.6,
                -2.3,
                1.0,
                2.1,
                3.2,
                -0.5,
                0.6000000000000001,
                1.7000000000000002,
                3.6,
                -2.3,
                -1.2,
                2.1,
                3.2,
                4.3,
                0.6000000000000001,
                1.7000000000000002,
                2.8,
                -2.3,
                -1.2,
                -0.09999999999999998,
                3.2,
                4.3,
                -1.5999999999999999,
                1.7000000000000002,
                2.8,
                3.9000000000000004,
                5.0,
                -0.8999999999999999,
                0.20000000000000018,
                3.5,
                4.6,
                5.7,
                2.0,
                3.1,
                4.2,
                -0.8999999999999999,
                0.20000000000000018,
                1.3000000000000003,
                4.6,
                5.7,
                -0.19999999999999973,
                3.1,
                4.2,
                5.300000000000001,
                0.20000000000000018,
                1.3000000000000003,
                2.4000000000000004,
                5.7,
                -0.19999999999999973,
                0.9000000000000004,
                4.2,
                5.300000000000001,
                6.4,
                3.5,
                4.6,
                5.7,
                2.0,
                3.1,
                4.2,
                0.5,
                1.6,
                2.7,
                4.6,
                5.7,
                -0.19999999999999973,
                3.1,
                4.2,
                5.300000000000001,
                1.6,
                2.7,
                3.8000000000000003,
                5.7,
                -0.19999999999999973,
                0.9000000000000004,
                4.2,
                5.300000000000001,
                6.4,
                2.7,
                3.8000000000000003,
                4.9,
            ],
        ),
        (
            "f₂",
            vec![1, 8, 15],
            vec![
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                2.5,
                3.6,
                -2.3,
                -1.2,
                0.0,
                -0.5,
                0.6000000000000001,
                1.7000000000000002,
                2.8,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                3.6,
                -2.3,
                -1.2,
                -0.09999999999999998,
                0.0,
                0.6000000000000001,
                1.7000000000000002,
                2.8,
                3.9000000000000004,
                0.0,
                0.0,
                -3.0,
                -1.9,
                -0.8,
                0.30000000000000004,
                0.0,
                1.0,
                2.1,
                3.2,
                4.3,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -1.9,
                -0.8,
                0.30000000000000004,
                1.4,
                0.0,
                2.1,
                3.2,
                4.3,
                -1.5999999999999999,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                3.5,
                4.6,
                5.7,
                -0.19999999999999973,
                0.0,
                0.5,
                1.6,
                2.7,
                3.8000000000000003,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                4.6,
                5.7,
                -0.19999999999999973,
                0.9000000000000004,
                0.0,
                1.6,
                2.7,
                3.8000000000000003,
                4.9,
                0.0,
                0.0,
                5.0,
                -0.8999999999999999,
                0.20000000000000018,
                1.3000000000000003,
                0.0,
                2.0,
                3.1,
                4.2,
                5.300000000000001,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.8999999999999999,
                0.20000000000000018,
                1.3000000000000003,
                2.4000000000000004,
                0.0,
                3.1,
                4.2,
                5.300000000000001,
                6.4,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        ),
        (
            "f₃",
            vec![8, 2],
            vec![
                0.0, 2.0, 1.0, 3.0, 4.0, 6.0, 5.0, 7.0, 12.0, 14.0, 13.0, 15.0, 16.0, 18.0, 17.0, 19.0,
            ],
        ),
        (
            "f₄",
            vec![1, 2, 4, 5],
            vec![
                -3.0,
                -3.8,
                -2.4000000000000004,
                0.6000000000000001,
                1.4,
                5.0,
                14.4,
                -13.8,
                -4.8,
                -0.19999999999999996,
                2.0,
                8.4,
                19.2,
                17.2,
                -3.1999999999999997,
                -0.5,
                1.2000000000000002,
                5.1000000000000005,
                5.6,
                3.9000000000000004,
                5.0,
                -1.7999999999999998,
                0.6000000000000005,
                2.6000000000000005,
                2.4000000000000004,
                7.0,
                18.4,
                34.2,
                -0.7999999999999989,
                1.8000000000000007,
                4.0,
                12.4,
                25.2,
                21.200000000000003,
                12.8,
                0.5,
                3.2,
                8.100000000000001,
                7.6000000000000005,
                4.9,
            ],
        ),
        (
            "f₅",
            vec![1, 2, 4, 5],
            vec![
                -3.0,
                -3.8,
                -1.6,
                0.6000000000000001,
                1.4,
                2.5,
                7.2,
                -4.6,
                -2.4,
                -0.09999999999999998,
                1.0,
                4.2,
                6.4,
                8.6,
                -1.5999999999999999,
                -0.5,
                1.2000000000000002,
                3.4000000000000004,
                5.6,
                3.9000000000000004,
                5.0,
                -1.7999999999999998,
                0.40000000000000036,
                2.6000000000000005,
                2.4000000000000004,
                3.5,
                9.2,
                11.4,
                -0.39999999999999947,
                0.9000000000000004,
                2.0,
                6.2,
                8.4,
                10.600000000000001,
                6.4,
                0.5,
                3.2,
                5.4,
                7.6000000000000005,
                4.9,
            ],
        ),
        (
            "f₆",
            vec![2, 3, 4],
            vec![
                0.0, 4.0, 1.0, 5.0, 10.0, 18.0, 12.0, 20.0, 10.0, 14.0, 11.0, 15.0, 16.0, 20.0, 17.0, 21.0, 42.0, 50.0,
                44.0, 52.0, 26.0, 30.0, 27.0, 31.0,
            ],
        ),
        ("e₁", vec![2, 3], vec![-2.5, 0.5, -0.5, 2.5, -2.5, 0.5]),
        (
            "e₂",
            vec![2, 3],
            vec![
                -0.8333333333333334,
                0.16666666666666666,
                -0.16666666666666666,
                0.8333333333333334,
                -0.8333333333333334,
                0.16666666666666666,
            ],
        ),
        ("e₃", vec![2, 3], vec![0.5, 1.5, 0.5, 1.5, 0.5, 1.5]),
        ("e₄", vec![2, 3], vec![1.75, 3.25, -3.25, 5.875, -5.875, -1.625]),
        (
            "c₁",
            vec![2, 3, 2],
            vec![
                1.4142135623730951,
                2.23606797749979,
                2.692582403567252,
                3.2015621187164243,
                1.4142135623730951,
                1.7320508075688772,
                1.7320508075688772,
                2.0615528128088303,
                1.7320508075688772,
                4.5,
                4.123105625617661,
                4.716990566028302,
            ],
        ),
        (
            "c₂",
            vec![2, 3, 2],
            vec![2.0, 3.0, 4.5, 4.5, 2.0, 3.0, 3.0, 2.5, 3.0, 6.5, 7.0, 7.5],
        ),
        (
            "c₃",
            vec![2, 3, 2],
            vec![
                1.2190136542044754,
                2.048989234866056,
                2.2256405168850772,
                3.019784972461592,
                1.2190136542044754,
                1.3687381066422017,
                1.3687381066422017,
                2.0044518848746855,
                1.3687381066422017,
                4.09872115431245,
                3.358070517850877,
                3.999795987291265,
            ],
        ),
        (
            "c₄",
            vec![2, 3, 2],
            vec![2.0, 2.0, 3.0, 3.0, 2.0, 3.0, 3.0, 2.0, 3.0, 3.0, 3.0, 3.0],
        ),
        (
            "c₅",
            vec![3, 2],
            vec![
                1.4142135623730951,
                3.905124837953327,
                2.8722813232690143,
                1.4142135623730951,
                0.0,
                3.2015621187164243,
            ],
        ),
        (
            "p₁",
            vec![6],
            vec![
                3.905124837953327,
                1.4142135623730951,
                4.58257569495584,
                2.8722813232690143,
                4.031128874149275,
                3.3166247903554,
            ],
        ),
        ("p₂", vec![6], vec![6.5, 2.0, 7.0, 4.5, 6.5, 5.0]),
        (
            "p₃",
            vec![6],
            vec![
                19.105721787823402,
                4.0,
                19.485281374238568,
                12.500000000000002,
                18.603604850357794,
                13.928203230275509,
            ],
        ),
        ("p₄", vec![6], vec![3.0, 2.0, 3.0, 3.0, 3.0, 3.0]),
    ];
    let names: Vec<&str> = expected.iter().map(|(n, _, _)| *n).collect();
    let out = run_on("MmsmReference", src, inputs, &names).unwrap();
    for (name, shape, want) in expected {
        let got = &out.tensors[name];
        assert!(
            got.shape == shape
                && got.data.len() == want.len()
                && got.data.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-9),
            "{name}: {got:?} ≠ {shape:?} {want:?}"
        );
    }
}

/// Phase 3, 2-bis e: the derivative follows the values through cdist and embedding_bag: the point whose distances to
/// three anchors are given, and the rows whose bag sums are given, are found again.
#[test]
fn argmin_through_distances_and_bags() {
    let src = "definition Fit : Nlp, Optimisation

  let A ∈ ℝ^{3×2},  t ∈ ℝ^{1×3},  i, s ∈ ℝ^{3×2},  x₀ ∈ ℝ^{1×2}

  min_{x ∈ ℝ^{1×2}, W ∈ ℝ^{3×2}}  ‖cdist(x, A) − t‖² + ‖embedding_bag(i; W, mode = \"sum\") − s‖²

model fit ≔ Fit solved by QuasiNewton
  where A = [0 0; 4 0; 0 3],  i = [0 1; 1 2; 2 2],  s = [4 1; 3.5 -0.5; 1 1],  x₀ = [2 2]
  starting from x = x₀
";
    let t = vec![2.0f64.sqrt(), 10.0f64.sqrt(), 5.0f64.sqrt()];
    let out = run_on("MmsmArgmin", src, tensor_inputs(&[("t", vec![1, 3], t)]), &[]).unwrap();
    let (x, w) = (&out.tensors["x"].data, &out.tensors["W"].data);
    let want = [1.0, 2.0, 3.0, -1.0, 0.5, 0.5];
    assert!(
        x.iter()
            .zip([1.0, 1.0])
            .chain(w.iter().zip(want))
            .all(|(g, e)| (g - e).abs() < 1e-5),
        "{:?}",
        out.tensors
    );
}

/// Language.md 8.5: a formula before the objective names its unknowns. The line through (0, 1), (1, 3), (2, 5) is 2x + 1,
/// and the nearest one to (0, 0), (1, 3), (2, 0) is the constant 1: by the normal equations.
#[test]
fn a_formula_before_the_objective_names_its_unknowns() {
    let src = |method: &str| {
        format!(
            "definition Line : Nlp, Optimisation\n\n  let x, y ∈ ℝ^3\n  p ≔ a x + b\n  r ≔ p − y\n\n  min_{{a, b ∈ ℝ}}  sum(r ⊙ r)\n\nmodel line ≔ Line solved by {method}\n  where x = (0, 1, 2)\n"
        )
    };
    for (y, want, left) in [
        ([1.0, 3.0, 5.0], [2.0, 1.0], [0.0; 3]),
        ([0.0, 3.0, 0.0], [0.0, 1.0], [1.0, -2.0, 1.0]),
    ] {
        for (engine, method) in [("MmsmArgmin", "QuasiNewton"), ("MmsmClarabel", "InteriorPoint")] {
            let inputs = tensor_inputs(&[("y", vec![3], y.to_vec())]);
            let out = run_on(engine, &src(method), inputs, &["a", "b", "r"]).unwrap();
            let got = [scalar(&out, "a"), scalar(&out, "b")];
            assert!(
                got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-6),
                "{method}: {got:?}"
            );
            let r = &out.tensors["r"].data;
            assert!(r.iter().zip(left).all(|(g, w)| (g - w).abs() < 1e-6), "{method}: {r:?}");
        }
    }
}

/// Language.md 8.14: an unknown starts from the value of a symbol, given or computed. Each element of (x² − 1)² has its
/// minima at −1 and 1 and a stationary point at 0: the one found tells where the search began.
#[test]
fn an_unknown_starts_from_the_value_of_a_symbol() {
    let src = |start: &str| {
        format!(
            "definition Wells : Nlp, Optimisation\n\n  let a, b ∈ ℝ^3,  c ∈ ℝ^2\n  h ≔ −a\n\n  min_{{x ∈ ℝ^3}}  sum((x ⊙ x − 1) ⊙ (x ⊙ x − 1))\n\nmodel wells ≔ Wells solved by QuasiNewton\n  where a = (1.1, −1.05, 0.9),  c = (1, 2)\n  starting from x = {start}\n"
        )
    };
    let found = |start: &str| run_on("MmsmArgmin", &src(start), Inputs::default(), &["x"]);
    for (start, want) in [("a", [1.0, -1.0, 1.0]), ("h", [-1.0, 1.0, -1.0]), ("1.4", [1.0; 3])] {
        let x = found(start).unwrap().tensors["x"].data.clone();
        assert_eq!(x.len(), 3, "from {start}");
        assert!(
            x.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-6),
            "from {start}: {x:?}"
        );
    }
    // another shape, and a symbol without a value
    assert_eq!(found("c").unwrap_err().code, Some("E014"));
    assert_eq!(found("b").unwrap_err().code, Some("E015"));
    // what is neither a number nor a symbol with a value is refused: it was left out, and the search began at 0
    for start in ["(1, 2, 3)", "x", "q"] {
        let t = math_lang::translate(&src(start), "wells.math", &seed(), &Default::default());
        assert!(t.is_err_and(|d| d.iter().any(|d| d.code == "M037")), "{start}");
    }
}

/// Phase 3, 2-bis d: the derivative follows the values through gather, index_select, scatter_add and slice_scatter;
/// the tensors of indices are data. The fit is exact at x = (1, 2, 3).
#[test]
fn argmin_through_indexing_functions() {
    let src = "definition Fit : Nlp, Optimisation

  let k, t, s ∈ ℝ^3
  let m, d ∈ ℝ^2
  let z, f ∈ ℝ^4

  min_{x ∈ ℝ^3}  ‖gather(x; dim = 1, index = k) − t‖² + ‖index_select(x; dim = 1, index = m) − d‖² + ‖scatter_add(z; dim = 1, index = s, src = x) − f‖²

model fit ≔ Fit solved by QuasiNewton
  where k = (3, 1, 2),  t = (3, 1, 2),  m = (2, 2),  d = (2, 2),
        s = (1, 2, 4),  z = (0, 0, 0, 0),  f = (1, 2, 0, 3)
  starting from x = 0
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    let x = &out.tensors["x"].data;
    assert!(
        x.len() == 3 && x.iter().zip([1.0, 2.0, 3.0]).all(|(g, w)| (g - w).abs() < 1e-6),
        "{:?}",
        out.tensors
    );
}

/// Phase 3, 2-bis d: the derivative moves with the elements through flip, pad, repeat, unsqueeze and squeeze; the fit is
/// exact at x = (1, 2, 3).
#[test]
fn argmin_through_shape_functions() {
    let src = "definition Fit : Nlp, Optimisation

  let t ∈ ℝ^4
  let r ∈ ℝ^6
  let w ∈ ℝ^3

  min_{x ∈ ℝ^3}  ‖pad(flip(x; dims = 1); pad = (1, 0)) − t‖² + ‖repeat(x; repeats = 2) − r‖² + ‖squeeze(unsqueeze(x; dim = 2)) − w‖²

model fit ≔ Fit solved by QuasiNewton
  where t = (0, 3, 2, 1),  r = (1, 2, 3, 1, 2, 3),  w = (1, 2, 3)
  starting from x = 0
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    let x = &out.tensors["x"].data;
    assert!(
        x.len() == 3 && x.iter().zip([1.0, 2.0, 3.0]).all(|(g, w)| (g - w).abs() < 1e-6),
        "{:?}",
        out.tensors
    );
}

/// Phase 3, 2-bis c: derivatives through the reductions: their own for var and log_softmax, the picked element's for
/// max, none for argmax.
#[test]
fn argmin_through_reductions() {
    let src = "definition Spread : Nlp, Optimisation

  min_{x ∈ ℝ}  var((x, 1, 3); correction = 0) + log_softmax((x, 0))[1]²

model spread ≔ Spread solved by QuasiNewton
  starting from x = 0.5
";
    // f(x) = ((x−m)² + (1−m)² + (3−m)²)/3 with m = (x+4)/3, plus (x − ln(eˣ + 1))²: numerically by bisection of f'
    let f = |x: f64| {
        let m = (x + 4.0) / 3.0;
        let v = ((x - m).powi(2) + (1.0 - m).powi(2) + (3.0 - m).powi(2)) / 3.0;
        let l = x - (x.exp() + 1.0).ln();
        v + l * l
    };
    let d = |x: f64| (f(x + 1e-6) - f(x - 1e-6)) / 2e-6;
    let (mut lo, mut hi) = (-5.0, 5.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if d(mid) > 0.0 { hi = mid } else { lo = mid }
    }
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    assert!(
        close(scalar(&out, "x"), 0.5 * (lo + hi), 1e-5),
        "{:?} vs {}",
        out.tensors,
        0.5 * (lo + hi)
    );

    // max picks the first element, (x − 1)², with its derivative; cumsum((x, x)) sums to 3x; argmax is constant:
    // f(x) = (x − 1)² + 1.5 x + 1, least at x = 0.25
    let src = "definition Picks : Nlp, Optimisation

  min_{x ∈ ℝ}  max(((x − 1)², (x − 1)² − 1); dim = 1) + 0.5 sum(cumsum((x, x))) + argmax((x, 0))

model picks ≔ Picks solved by QuasiNewton
  starting from x = 3
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    assert!(close(scalar(&out, "x"), 0.25, 1e-6), "{:?}", out.tensors);
}

/// Phase 3, 2-bis c: a right side with reductions: ẋ = −mean((x, 3x)) − var((x, x)) = −2x, x(2) = e^{−4}.
#[test]
fn diffsol_reductions_on_the_right_side() {
    let src = "definition Decay : ODEs, Analysis

  let t ∈ [0, 2]
  let x ∈ ℝ

  ẋ = −mean((x, 3 x)) − var((x, x)) + 0 prod(cumsum((x, 1)))

model decay ≔ Decay solved by OdeBdf
  starting from x = 1
";
    for method in ["OdeBdf", "OdeRungeKutta"] {
        let out = run_on("MmsmDiffsol", &src.replace("OdeBdf", method), Inputs::default(), &[]).unwrap();
        let x = &out.tensors["x"].data;
        let last = x[x.len() - 1];
        assert!((last - (-4f64).exp()).abs() < 1e-5, "{method}: {last}");
    }
}

/// Phase 3, 2-bis c: Pumpkin takes `max` of one vector of the unknowns with `dim` too: the least of max(x, 6 − x) is 3,
/// at x = 3, and `amin` the same way for the largest least.
#[test]
fn pumpkin_max_along_an_axis_of_the_unknowns() {
    let src = "definition Balance : Cp, Optimisation

  min_{x ∈ ℤ}  max((x, 6 − x); dim = 1)
  s.t.
    xs:  0 ≤ x ≤ 6

model balance ≔ Balance solved by ConstraintProgramming
";
    let out = run_on("MmsmPumpkin", src, Inputs::default(), &[]).unwrap();
    assert_eq!(scalar(&out, "objective"), 3.0, "{:?}", out.messages);
    assert_eq!(scalar(&out, "x"), 3.0);
    let src = src.replace("min_{x ∈ ℤ}  max((x, 6 − x); dim = 1)", "max_{x ∈ ℤ}  amin((x, 6 − x))");
    let out = run_on("MmsmPumpkin", &src, Inputs::default(), &[]).unwrap();
    assert_eq!(scalar(&out, "objective"), 3.0, "{:?}", out.messages);
    // the other reductions of the unknowns are not Pumpkin's
    let src = src.replace("amin((x, 6 − x))", "mean((x, 6 − x))");
    let err = run_on("MmsmPumpkin", &src, Inputs::default(), &[]).unwrap_err();
    assert_eq!(err.code, Some("E013"), "{err:?}");
}

/// Phase 3, 2-bis c: `softmax` along its `dim` (before, the last axis whatever `dim` said).
#[test]
fn reference_softmax_along_its_axis() {
    let src = "definition Soft : LinearAlgebra, Analysis\n  let A ∈ ℝ^{2×2}\n  p ≔ softmax(A; dim = 1)\n  q ≔ softmax(A)\nmodel soft ≔ Soft\n";
    let inputs = tensor_inputs(&[("A", vec![2, 2], vec![0.0, 1.0, 2.0, 3.0])]);
    let out = run_on("MmsmReference", src, inputs, &["p", "q"]).unwrap();
    let (a, b) = (1.0 / (1.0 + 2f64.exp()), 1.0 / (1.0 + 1f64.exp()));
    let want_p = [a, a, 1.0 - a, 1.0 - a];
    let want_q = [b, 1.0 - b, b, 1.0 - b];
    for (got, want) in [(&out.tensors["p"].data, want_p), (&out.tensors["q"].data, want_q)] {
        assert_eq!(got.len(), 4);
        assert!(
            got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-12),
            "{got:?} ≠ {want:?}"
        );
    }
}

// ── index notation: operands aligned by the names of their indices (Language.md 8.4) ────────────────────────────────

/// An LP over `x ∈ ℝ₊^{I×J}`, both sets of two members so that a wrong alignment has a valid shape: its optimum.
fn aligned_lp(objective: &str, constraint: &str) -> f64 {
    let src = format!(
        "definition Aligned \"Aligned by index\" : LinearProgram, Optimisation

  let I = {{i1, i2}}
  let J = {{j1, j2}}
  let b ∈ ℝ^I,  c ∈ ℝ^J,  u, v ∈ ℝ^{{I×J}},  w ∈ ℝ^{{J×I}}

  max_{{x ∈ ℝ₊^{{I×J}}}}  {objective}
  s.t.
    Cap:  {constraint}

model aligned ≔ Aligned solved by InteriorPoint
  where b = (1, 10),  c = (2, 5),  u = [1 1; 0 0],  v = [1 2; 3 4],  w = [1 2; 3 4]
"
    );
    let out = run_on("MmsmClarabel", &src, Inputs::default(), &[]).unwrap_or_else(|e| panic!("{objective}: {e:?}"));
    assert_eq!(out.status.as_deref(), Some("Solved"));
    scalar(&out, "objective")
}

#[test]
fn index_notation_aligns_operands_by_the_names_of_their_indices() {
    let cap = "x_{ij} ≤ u_{ij}   ∀ i ∈ I, j ∈ J";
    let sum = |e: &str| format!("Σ_{{i∈I}} Σ_{{j∈J}} {e}");
    for (objective, constraint, want) in [
        // u is 1 on the row i1 only: x is (1, 1; 0, 0)
        (sum("b_i x_{ij}"), cap, 2.0),
        (sum("x_{ij} b_i"), cap, 2.0),
        (sum("c_j x_{ij}"), cap, 7.0),
        (sum("b_i c_j x_{ij}"), cap, 7.0),
        (sum("(c_j + b_i) x_{ij}"), cap, 9.0),
        (sum("(b_i − c_j) x_{ij}"), cap, 0.0),
        // w_{ji} is the transpose of w: w_{j1,i1} = 1 and w_{j2,i1} = 3
        (sum("w_{ji} x_{ij}"), cap, 4.0),
        (sum("b_i · x_{ij}"), cap, 2.0),
        // the sides of a relation: x_{ij} ≤ b_i gives the rows 1 1 and 10 10
        (sum("v_{ij} x_{ij}"), "x_{ij} ≤ b_i   ∀ i ∈ I, j ∈ J", 3.0 + 70.0),
        (
            sum("v_{ij} x_{ij}"),
            "x_{ij} ≤ c_j   ∀ i ∈ I, j ∈ J",
            2.0 + 10.0 + 6.0 + 20.0,
        ),
        (
            sum("v_{ij} x_{ij}"),
            "x_{ij} ≤ w_{ji}   ∀ i ∈ I, j ∈ J",
            1.0 + 6.0 + 6.0 + 16.0,
        ),
        (
            sum("x_{ij}"),
            "b_i x_{ij} ≤ c_j   ∀ i ∈ I, j ∈ J",
            2.0 + 5.0 + 0.2 + 0.5,
        ),
    ] {
        let got = aligned_lp(&objective, constraint);
        assert!(
            close(got, want, 1e-6),
            "{objective} with {constraint}: {got}, not {want}"
        );
    }
}

#[test]
fn a_sum_over_an_index_its_expression_does_not_use_is_refused() {
    let src = corpus("production_plan.math").replace("c_j x_j", "3");
    let errors = math_lang::translate(&src, "t.math", &seed(), &Default::default()).unwrap_err();
    assert!(errors.iter().any(|d| d.code == "M017"), "{errors:?}");
}

// ── tuple sets (Language.md 8.10) ──────────────────────────────────────────────────────────────────────────────────

#[test]
fn clarabel_shortest_path_is_8_by_s_b_a_t() {
    let src = corpus("shortest_path.math").replace("solved by Simplex", "solved by InteriorPoint");
    let out = run_on("MmsmClarabel", &src, Inputs::default(), &[]).unwrap();
    assert!(close(scalar(&out, "objective"), 8.0, 1e-6));
    // the roads in the order of the where: (s,a), (s,b), (b,a), (a,t), (b,t)
    let x = &out.tensors["x"];
    assert_eq!(x.shape, vec![5]);
    for (got, want) in x.data.iter().zip([0.0, 1.0, 1.0, 1.0, 0.0]) {
        assert!((got - want).abs() < 1e-6, "{x:?}");
    }
}

#[test]
fn pumpkin_shift_assignment_is_21() {
    // by enumeration of the 8 ways to give each job one of its places, the ones without a clash: 21 is the least
    let src = corpus("shift_assignment.math").replace("solved by BranchAndBound", "solved by ConstraintProgramming");
    let out = run_on("MmsmPumpkin", &src, Inputs::default(), &[]).unwrap();
    assert!(close(scalar(&out, "objective"), 21.0, 1e-9), "{:?}", out.tensors);
}

/// The least value of `objective` under `constraint`, over x ∈ ℝ₊^E, y ∈ ℝ₊^{E×V}.
fn on_roads(objective: &str, constraint: &str, inputs: Inputs) -> Result<f64, MathError> {
    // Each unknown is declared only where the case reads it: an unknown nothing reads is M045 (Language.md 8.5).
    let reads = |name: &str| objective.contains(name) || constraint.contains(name);
    let unknowns = [("x_", "x ∈ ℝ₊^E"), ("y_", "y ∈ ℝ₊^{E×V}")]
        .iter()
        .filter(|(name, _)| reads(name))
        .map(|(_, declared)| *declared)
        .collect::<Vec<_>>()
        .join(", ");
    let src = format!(
        "definition Roads \"Roads\" : LinearProgram, Optimisation\n\n  let V be a set\n  let E, F ⊆ V × V\n  \
         let v ∈ ℝ^E,  h ∈ ℝ^F,  u ∈ ℝ^V,  w ∈ ℝ^{{V×V}}\n\n  min_{{{unknowns}}}  {objective}\n  s.t.\n    \
         C:  {constraint}\n\nmodel roads ≔ Roads solved by InteriorPoint\n  where V = {{p, q, r}},\n        \
         E = {{(p,q), (q,r), (p,r), (r,p)}},\n        F = {{(q,p), (r,q), (r,r)}},\n        v = (1, 2, 3, 4),  \
         h = (1, 2, 3),  u = (10, 20, 30),\n        w = [ 1 2 3\n              4 5 6\n              7 8 9 ]\n"
    );
    run_on("MmsmClarabel", &src, inputs, &[]).map(|out| scalar(&out, "objective"))
}

#[test]
fn sums_and_relations_over_tuples_give_the_values_of_the_enumeration() {
    let fixed = "x_{ij} = v_{ij}   ∀ (i, j) ∈ E";
    let all = "Σ_{(i,j) ∈ E} x_{ij}";
    let every = "Σ_{(i,j) ∈ E} Σ_{k∈V} y_{ijk}";
    for (objective, constraint, want) in [
        // x = (1, 2, 3, 4) on (p,q), (q,r), (p,r), (r,p)
        ("Σ_{(i,j) ∈ E} u_i x_{ij}", fixed, 200.0),
        ("Σ_{(i,j) ∈ E} x_{ij} u_j", fixed, 210.0),
        ("Σ_{(i,j) ∈ E} w_{ij} x_{ij}", fixed, 51.0),
        ("Σ_{(i,j) ∈ E} w_{ji} x_{ij}", fixed, 53.0),
        ("Σ_{(i,j) ∈ E} (u_i − u_j) x_{ij}", fixed, -10.0),
        ("Σ_{(a,b) ∈ E} x_{ab}", fixed, 10.0),
        ("Σ_{i∈V} u_i Σ_{j : (i,j) ∈ E} x_{ij}", fixed, 200.0),
        ("Σ_{j∈V} Σ_{i : (i,j) ∈ E} u_i x_{ij}", fixed, 200.0),
        ("Σ_{i,j : (i,j) ∈ E} u_i x_{ij}", fixed, 200.0),
        // the sum over F at j: 1 at q, 5 at r, 0 at p where no tuple matches
        ("Σ_{(i,j) ∈ E} x_{ij} Σ_{k : (j,k) ∈ F} h_{jk}", fixed, 26.0),
        ("Σ_{(i,j) ∈ E} Σ_{k∈V} w_{ik} x_{ij}", fixed, 150.0),
        (
            "Σ_{(i,j) ∈ E} x_{ij} Σ_{k∈V} w_{ik} w_{jk}",
            fixed,
            32.0 + 244.0 + 150.0 + 200.0,
        ),
        // the neighbours of p are q and r, of q r, of r p
        ("Σ_{i∈V} Σ_{j : (i,j) ∈ E} (x_{ij} + u_j)", fixed, 10.0 + 90.0),
        // one relation per tuple: x ≥ 0 and x ≥ u_i − u_j, which is 20 at (r,p) and below 0 elsewhere
        (all, "x_{ij} ≥ u_i − u_j   ∀ (i, j) ∈ E", 20.0),
        (all, "x_{ij} ≥ Σ_{k : (j,k) ∈ F} h_{jk}   ∀ (i, j) ∈ E", 11.0),
        (all, "x_{ij} ≥ w_{ij}   ∀ (i, j) ∈ E", 18.0),
        (all, "w_{ji} ≤ x_{ij}   ∀ (i, j) ∈ E", 22.0),
        (all, "x_{ij} ≥ 1   ∀ (i, j) ∈ E", 4.0),
        (all, "1 ≤ x_{ij} ≤ u_i   ∀ (i, j) ∈ E", 4.0),
        (all, "x_{ij} + u_i ≥ 25   ∀ (i, j) ∈ E", 35.0),
        (all, "Σ_{j : (i,j) ∈ E} x_{ij} ≥ u_i   ∀ i ∈ V", 60.0),
        // an axis of tuples and one of a set
        (every, "y_{ijk} ≥ w_{ik}   ∀ (i, j) ∈ E, k ∈ V", 51.0),
        (every, "Σ_{j : (i,j) ∈ E} y_{ijk} ≥ w_{ik}   ∀ i ∈ V, k ∈ V", 45.0),
        (every, "x_{ij} ≥ 0 ∧ Σ_{k∈V} y_{ijk} ≥ u_j   ∀ (i, j) ∈ E", 90.0),
    ] {
        let got = on_roads(objective, constraint, Inputs::default())
            .unwrap_or_else(|e| panic!("{objective} with {constraint}: {e}"));
        assert!(
            close(got, want, 1e-6),
            "{objective} with {constraint}: {got}, not {want}"
        );
    }
}

#[test]
fn a_run_gives_the_tuples_and_its_errors_are_told() {
    let tuples = |t: &[&[&str]]| t.iter().map(|n| names(n)).collect::<Vec<_>>();
    let objective = "Σ_{(i,j) ∈ E} u_i x_{ij}";
    let fixed = "x_{ij} = v_{ij}   ∀ (i, j) ∈ E";
    let with = |e: &[&[&str]]| {
        let mut i = Inputs::default();
        i.tuples.insert("E".into(), tuples(e));
        i
    };
    // two roads, the values by name in another order: 30·5 + 20·7
    let mut i = with(&[&["r", "q"], &["q", "p"]]);
    i.keyed
        .insert("v".into(), vec![(names(&["q", "p"]), 7.0), (names(&["r", "q"]), 5.0)]);
    assert!(close(on_roads(objective, fixed, i).unwrap(), 290.0, 1e-6));
    // the members of V in another order, with u and w in that order: the stored tuples follow their names
    let mut i = Inputs::default();
    i.sets.insert("V".into(), names(&["r", "q", "p"]));
    i.tensors.insert("u".into(), t(vec![3], vec![30.0, 20.0, 10.0]));
    assert!(close(on_roads(objective, fixed, i).unwrap(), 200.0, 1e-6));

    // members whose names are numbers
    let src = corpus("shortest_path.math").replace("solved by Simplex", "solved by InteriorPoint");
    let src = &src[..src.find("  where V").unwrap()];
    let mut i = Inputs::default();
    i.tensors.insert("V".into(), t(vec![3], vec![1.0, 2.0, 3.0]));
    i.tensors
        .insert("E".into(), t(vec![3, 2], vec![1.0, 2.0, 2.0, 3.0, 1.0, 3.0]));
    i.tensors.insert("c".into(), t(vec![3], vec![4.0, 1.0, 6.0]));
    i.tensors.insert("b".into(), t(vec![3], vec![1.0, 0.0, -1.0]));
    let out = run_on("MmsmClarabel", src, i, &[]).unwrap();
    assert!(close(scalar(&out, "objective"), 5.0, 1e-6));

    let text = |r: Result<f64, MathError>, code: &str| match r {
        Ok(v) => panic!("an error was expected, got {v}"),
        Err(e) => {
            assert_eq!(e.code, Some(code), "{e}");
            e.message
        }
    };
    assert_eq!(
        text(on_roads(objective, fixed, with(&[&["p", "z"]])), "E005"),
        "E: z is not a member of V (p, q, r)"
    );
    assert_eq!(
        text(on_roads(objective, fixed, with(&[&["p", "q"], &["p", "q"]])), "E006"),
        "E: (p, q) repeated"
    );
    assert_eq!(
        text(on_roads(objective, fixed, with(&[&["p", "q", "r"]])), "E003"),
        "E: (p, q, r) has 3 names, a tuple of E has 2"
    );
    assert_eq!(text(on_roads(objective, fixed, with(&[])), "E002"), "set E is empty");
    // v has four values in the where, the run has one tuple
    assert_eq!(
        text(on_roads(objective, fixed, with(&[&["p", "q"]])), "E003"),
        "v has 4 values but E has 1 members ((p, q))"
    );
    let mut i = with(&[&["p", "q"]]);
    i.keyed.insert("v".into(), vec![(names(&["q", "p"]), 7.0)]);
    assert_eq!(
        text(on_roads(objective, fixed, i), "E004"),
        "v: p,q is missing; (q, p) is not a member of E"
    );
}

#[test]
fn clarabel_route_transport_is_390_with_the_routes_of_the_definition() {
    let out = run_on("MmsmClarabel", &corpus("route_transport.math"), Inputs::default(), &[]).unwrap();
    assert!(close(scalar(&out, "objective"), 390.0, 1e-6));
    // (P1,C1), (P1,C2), (P2,C2), (P2,C3)
    let x = &out.tensors["x"];
    for (got, want) in x.data.iter().zip([20.0, 10.0, 15.0, 25.0]) {
        assert!((got - want).abs() < 1e-5, "{x:?}");
    }
}

#[test]
fn argmin_and_the_reference_read_data_at_the_tuples() {
    // Σ (x_ij − u_i)²: the least is 0 at x = (u_p, u_q, u_p, u_r)
    let head = "definition Near \"Near\" : NonlinearProgram, Optimisation\n\n  let V = {p, q, r}\n  \
                let E = {(p,q), (q,r), (p,r), (r,p)} ⊆ V × V\n  let u ∈ ℝ^V,  c ∈ ℝ^E\n\n";
    let data = "  where u = (10, 20, 30),  c = (1, 2, 3, 4)\n";
    let src = format!(
        "{head}  min_{{x ∈ ℝ^E}}  Σ_{{(i,j) ∈ E}} (x_{{ij}} − u_i)²\n\nmodel near ≔ Near solved by QuasiNewton\n{data}  \
         starting from x = 0\n"
    );
    match run_on("MmsmArgmin", &src, Inputs::default(), &[]) {
        Ok(out) => {
            for (got, want) in out.tensors["x"].data.iter().zip([10.0, 20.0, 10.0, 30.0]) {
                assert!(close(*got, want, 1e-5), "{:?}", out.tensors["x"]);
            }
        }
        Err(e) => panic!("{e}"),
    }
    // computed directly: the sum of the costs out of each place, (1 + 3, 2, 4), and Σ u_i c_ij = 10 + 40 + 30 + 120
    let src = format!(
        "{head}  out ≔ Σ_{{j : (i,j) ∈ E}} c_{{ij}}\n  total ≔ Σ_{{(i,j) ∈ E}} u_i c_{{ij}}\n\nmodel near ≔ Near\n{data}"
    );
    let out = run_on("MmsmReference", &src, Inputs::default(), &["out", "total"]).unwrap();
    assert_eq!(out.tensors["out"].data, vec![4.0, 2.0, 4.0]);
    assert_eq!(scalar(&out, "total"), 200.0);
    // the engine of a model without `solved by`
    let out = run_on("MmsmFaer", &src, Inputs::default(), &["total"]).unwrap();
    assert_eq!(scalar(&out, "total"), 200.0);
}

/// Plan 7187983, M3: the calculus on samples of x³ at spacings that differ. A polynomial of degree 3 on 5 samples and a
/// not-a-knot spline are exact on it, so every value is worked out by hand; straight lines give the trapezoids.
#[test]
fn reference_calculus_on_samples() {
    let src = "definition Axis : LinearAlgebra, Analysis

  let x, y ∈ ℝ^5,  Y ∈ ℝ^{5×2},  M ∈ ℝ^{5×4×4},  p ∈ ℝ^3,  q ∈ ℝ^{2×2},  b ∈ ℝ

  d₁ ≔ differentiate(x, y; window = 5, degree = 3)
  d₂ ≔ differentiate(x, y; order = 2, window = 5, degree = 3)
  d₃ ≔ differentiate(x, y; order = 3, window = 5, degree = 3)
  s ≔ smooth(x, y; window = 5, degree = 3)
  v ≔ interp(x, y, p; mode = \"cubic_spline\")
  w ≔ interp(x, Y, q; mode = \"cubic_spline\", order = 1)
  l ≔ interp(x, y, p)
  n ≔ interp(x, y, x; order = 1)
  i₁ ≔ integrate(x, y; mode = \"cubic_spline\")
  i₂ ≔ integrate(x, y)
  i₃ ≔ integrate(x, Y, 0.1, b; mode = \"cubic_spline\")
  D ≔ differentiate(x, M; window = 5, degree = 3)
  I ≔ integrate(x, M; mode = \"cubic_spline\")
  m ≔ integrate(x, y; mode = \"cubic_spline\") / 2
  a ≔ smooth(x, differentiate(x, y; window = 5, degree = 3))

model axis ≔ Axis
";
    let x: [f64; 5] = [0.0, 0.1, 0.45, 1.2, 2.0];
    let cube = |v: &f64| v.powi(3);
    let y: Vec<f64> = x.iter().map(cube).collect();
    // an element of the matrix is (r + 1) x³ + c
    let element = |v: f64, k: usize| ((k / 4) as f64 + 1.0) * v.powi(3) + (k % 4) as f64;
    let inputs = tensor_inputs(&[
        ("x", vec![5], x.to_vec()),
        ("y", vec![5], y.clone()),
        ("Y", vec![5, 2], y.iter().flat_map(|v| [*v, 2.0 * v + 1.0]).collect()),
        (
            "M",
            vec![5, 4, 4],
            x.iter().flat_map(|v| (0..16).map(move |k| element(*v, k))).collect(),
        ),
        ("p", vec![3], vec![0.0, 0.7, 2.0]),
        ("q", vec![2, 2], vec![0.2, 0.45, 1.5, 2.0]),
        ("b", vec![], vec![1.0]),
    ]);
    let out = run_on("MmsmReference", src, inputs.clone(), &[]).unwrap();
    assert_eq!(out.tensors, run_on("MmsmFaer", src, inputs, &[]).unwrap().tensors);
    let is = |name: &str, shape: &[usize], want: &[f64]| {
        let t = &out.tensors[name];
        assert_eq!(t.shape, shape, "{name}");
        assert_eq!(t.data.len(), want.len(), "{name}");
        assert!(
            t.data.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-10),
            "{name}: {:?} is not {want:?}",
            t.data
        );
    };
    let of = |f: &dyn Fn(f64) -> f64| x.iter().map(|v| f(*v)).collect::<Vec<f64>>();
    let first = of(&|v| 3.0 * v * v);
    is("d₁", &[5], &first);
    is("d₂", &[5], &of(&|v| 6.0 * v));
    is("d₃", &[5], &[6.0; 5]);
    is("s", &[5], &y);
    is("a", &[5], &first);
    is("v", &[3], &[0.0, 0.343, 8.0]);
    is("w", &[2, 2, 2], &[0.12, 0.24, 0.6075, 1.215, 6.75, 13.5, 12.0, 24.0]);
    // between 0.45 and 1.2 a third of the way: 0.091125 + (1.728 − 0.091125)/3
    is("l", &[3], &[0.0, 0.63675, 8.0]);
    let slope = |i: usize| (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
    // at a corner the slope on the right, at the last sample the one on the left
    is("n", &[5], &[slope(0), slope(1), slope(2), slope(3), slope(3)]);
    is("i₁", &[], &[4.0]);
    is("m", &[], &[2.0]);
    let trapezoids: f64 = (0..4).map(|i| 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i])).sum();
    is("i₂", &[], &[trapezoids]);
    let quarter = (1.0 - 1e-4) / 4.0;
    is("i₃", &[2], &[quarter, 2.0 * quarter + 0.9]);
    let d: Vec<f64> = x
        .iter()
        .flat_map(|v| (0..16).map(move |k| ((k / 4) as f64 + 1.0) * 3.0 * v * v))
        .collect();
    is("D", &[5, 4, 4], &d);
    let i: Vec<f64> = (0..16)
        .map(|k| 4.0 * ((k / 4) as f64 + 1.0) + 2.0 * (k % 4) as f64)
        .collect();
    is("I", &[4, 4], &i);
}

/// What the samples cannot give is refused with its code, never completed or extrapolated.
#[test]
fn samples_that_do_not_fit_are_refused() {
    let with = |rule: &str, x: &[f64], y: &[f64]| {
        let n = x.len();
        let src = format!(
            "definition Axis : LinearAlgebra, Analysis\n\n  let x, y ∈ ℝ^{n}\n\n  r ≔ {rule}\n\nmodel axis ≔ Axis\n"
        );
        let inputs = tensor_inputs(&[("x", vec![n], x.to_vec()), ("y", vec![n], y.to_vec())]);
        let e = run_on("MmsmReference", &src, inputs, &[]).unwrap_err();
        (e.code.map(|c| c.to_string()).unwrap_or_default(), e.to_string())
    };
    let (x, y) = ([0.0, 1.0, 2.0], [0.0, 1.0, 8.0]);
    for (rule, x, y, says) in [
        ("interp(x, y, 2.5)", x, y, "2.5 is outside the samples"),
        ("integrate(x, y, −1, 1)", x, y, "−1 is outside the samples"),
        ("integrate(x, y)", [0.0, 1.0, 1.0], y, "must increase"),
        ("smooth(x, y)", x, y, "a window of 5 samples on 3"),
        ("differentiate(x, y; order = 3)", x, y, "degree 3 at least"),
        (
            "differentiate(x, y; window = 3, degree = 3)",
            x,
            y,
            "window of 4 samples",
        ),
        ("interp(x, y, 1)", x, [0.0, f64::NAN, 1.0], "not a finite number"),
    ] {
        let (code, message) = with(rule, &x, &y);
        assert_eq!(code, "E026", "{rule}: {message}");
        let says = says.replace('−', "-");
        assert!(message.contains(&says), "{rule}: {message}");
    }
}

/// The results move with the values, the points and the limits: the corner values of a curve, the point where it takes a
/// value and the limit that gives an area are found again.
#[test]
fn argmin_through_samples() {
    let src = "definition Fit : Nlp, Optimisation

  let x, y ∈ ℝ^5,  t ∈ ℝ^5

  min_{z ∈ ℝ^5, p ∈ ℝ, b ∈ ℝ}  ‖smooth(x, z; window = 5, degree = 4) − t‖² + (interp(x, y, p; mode = \"cubic_spline\") − 0.343)² + (integrate(x, y, 0, b; mode = \"cubic_spline\") − 0.25)²

model fit ≔ Fit solved by QuasiNewton
  where x = [0; 0.1; 0.45; 1.2; 2],  y = [0; 0.001; 0.091125; 1.728; 8],  t = [1; 2; -1; 0.5; 3]
  starting from p = 0.72, b = 0.95
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    let z = &out.tensors["z"].data;
    assert_eq!(out.status.as_deref(), Some("Solved"));
    assert!(
        z.iter()
            .zip([1.0, 2.0, -1.0, 0.5, 3.0])
            .all(|(g, w)| (g - w).abs() < 1e-5),
        "{z:?}"
    );
    assert!((scalar(&out, "p") - 0.7).abs() < 1e-5, "{:?}", out.tensors);
    assert!((scalar(&out, "b") - 1.0).abs() < 1e-5, "{:?}", out.tensors);
    // a step out of the samples ends the run with the model's error, not with the start called a solution
    let e = run_on("MmsmArgmin", &src.replace("p = 0.72", "p = 1"), Inputs::default(), &[]).unwrap_err();
    assert_eq!(e.code, Some("E026"), "{e}");
}

/// A measured table drives an equation of state: x' = u(t), u straight between (0, 0), (1, 2), (2, 2): x(2) = 1 + 2.
#[test]
fn diffsol_reads_a_table_at_the_time() {
    let src = "definition Driven : ODEs, Analysis

  let a, u ∈ ℝ^3
  let t ∈ [0, 2]
  let x ∈ ℝ

  ẋ = interp(a, u, t)

model driven ≔ Driven solved by OdeBdf
  where a = [0; 1; 2],  u = [0; 2; 2]
  starting from x = 0
";
    let out = run_on("MmsmDiffsol", src, Inputs::default(), &[]).unwrap();
    let last = out.tensors["x"].data.last().copied().unwrap();
    assert!((last - 3.0).abs() < 1e-3, "{:?}", out.tensors);
}

/// A limit reached is not a solution: one iteration on Rosenbrock's valley is `IterationLimit`, all of them `Solved`.
#[test]
fn argmin_says_what_stopped_it() {
    let src = "definition Valley : Nlp, Optimisation

  min_{x, y ∈ ℝ}  (1 − x)^2 + 100 (y − x^2)^2

model valley ≔ Valley solved by QuasiNewton
  starting from x = −1.2, y = 1
";
    let out = run_on("MmsmArgmin", src, Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("Solved"), "{:?}", out.messages);
    let short = src.replace("solved by QuasiNewton", "solved by QuasiNewton with ArgminMaxIters = 1");
    let out = run_on("MmsmArgmin", &short, Inputs::default(), &[]).unwrap();
    assert_eq!(out.status.as_deref(), Some("IterationLimit"), "{:?}", out.messages);
}

/// `wᵀ C w` on a solver of quadratics. C = [2 ½; ½ 1], w₁ + w₂ = 1: w ∝ C⁻¹ 1 = (½, 3/2) / 1.75, so (¼, ¾) and the
/// value 2/16 + 2 · ½ · 3/16 + 9/16 = 7/8. On whole numbers C = [4 1; 1 2] and w₁ + w₂ = 4 give
/// 4 w₁² − 8 w₁ + 32, so (1, 3) and 28.
#[test]
fn a_quadratic_form_of_the_unknowns() {
    let portfolio = "definition Variance \"least variance\" : QuadraticProgram, Optimisation
  let C = [2 0.5; 0.5 1]
  min_{w ∈ ℝ₊^2}  wᵀ C w
  s.t.
    budget:  sum(w) = 1

model variance ≔ Variance solved by InteriorPoint
";
    let out = run_on("MmsmClarabel", portfolio, Inputs::default(), &[]).unwrap();
    let w = &out.tensors["w"].data;
    assert!(close(w[0], 0.25, 1e-6) && close(w[1], 0.75, 1e-6), "{w:?}");
    assert!(close(scalar(&out, "objective"), 0.875, 1e-8));
    // whole numbers, C of whole numbers
    let whole = portfolio
        .replace("[2 0.5; 0.5 1]", "[4 1; 1 2]")
        .replace("w ∈ ℝ₊^2", "w ∈ ℤ^2, 0 ≤ w ≤ 4")
        .replace("= 1\n", "= 4\n")
        .replace("InteriorPoint", "ConstraintProgramming");
    let out = run_on("MmsmPumpkin", &whole, Inputs::default(), &[]).unwrap();
    assert_eq!(out.tensors["w"].data, [1.0, 3.0]);
    assert_eq!(scalar(&out, "objective"), 28.0);
}

/// The unit of a `let` stays when `≔` computes the symbol, as it does for an array.
#[test]
fn a_computed_number_keeps_its_unit() {
    let ir = ir_of(
        "definition Load : LinearAlgebra, Analysis\n  let m, t ∈ ℝ kg\n  t ≔ 2 · m\n  u ≔ 2 · m\n\nmodel load ≔ Load\n",
    );
    let unit = |id: &str| {
        ir.entities["moqui.math.Parameter"][id]
            .get("parameterUomId")
            .map(String::as_str)
    };
    assert_eq!((unit("Load_t"), unit("Load_u")), (Some("WT_kg"), None));
    assert_eq!(
        ir.entities["moqui.math.ParameterDef"]["Load_t"]["uomTypeEnumId"],
        "UT_WEIGHT_MEASURE"
    );
}

#[test]
fn a_computed_number_keeps_its_type() {
    let ir = ir_of(
        "definition Count : LinearAlgebra, Analysis\n  let k, j ∈ ℤ\n  j ≔ k + 1\n  u ≔ k + 1\n\nmodel count ≔ Count\n",
    );
    let of = |id: &str| ir.entities["moqui.math.ParameterDef"][id]["parameterTypeEnumId"].as_str();
    assert_eq!((of("Count_j"), of("Count_u")), ("PtNumberInteger", "PtNumberDecimal"));
}
