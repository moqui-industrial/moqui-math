//! Notation plan N5: subsystems joined by physical laws (Language.md 8.17), the start of a DAE (8.6) and the residual
//! of an equation run alone (11.6). Every expected value is by hand:
//! - two conductors at 100 and 40 degrees, 2 and 1 W/K: 2 (100 − T) + (40 − T) = 0, T = 80, flows +40 and −40;
//! - a third at 10 degrees, 1 W/K: 2 (100 − T) + (40 − T) + (10 − T) = 0, T = 62.5, flows 75, −22.5, −52.5;
//! - ẋ = −x + z, 0 = x + z − 3, x(0) = 1: z = 3 − x, ẋ = 3 − 2x, x = 3/2 − e^{−2t}/2, z(0) = 2.
mod common;
use common::ir_of;
use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use math_engines::transformation::Alone;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const TOL: f64 = 1e-7;

fn seed() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
}

/// The engine's answer, or its structured error.
fn answer(engine: &str, src: &str) -> Result<Outputs, MathError> {
    let ir = ir_of(src);
    let req = PlanRequest {
        defaults: seed().parameter_defaults(),
        choices: seed().parameter_choices(),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir, &req)
        .and_then(|mut p| p.execute(&Inputs::default(), &RunBudget::new(60, 1 << 30)))
}

fn run_on(engine: &str, src: &str) -> Outputs {
    answer(engine, src).unwrap_or_else(|e| panic!("{e}"))
}

fn one(out: &Outputs, name: &str) -> f64 {
    let v = &out.tensors.get(name).unwrap_or_else(|| panic!("no output `{name}`")).data;
    assert_eq!(v.len(), 1, "`{name}` is one value");
    v[0]
}

fn near(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() <= TOL * want.abs().max(1.0), "{what}: {got}, want {want}");
}

/// Solved by Clarabel in one call, on `unknowns` unknowns.
fn solved(src: &str, unknowns: usize) -> Outputs {
    let out = run_on("MmsmClarabel", src);
    assert_eq!(out.status.as_deref(), Some("Solved"), "{:?}", out.messages);
    let calls: Vec<&String> = out.messages.iter().filter(|m| m.starts_with("Clarabel:")).collect();
    assert_eq!(calls.len(), 1, "{:?}", out.messages);
    assert!(calls[0].starts_with(&format!("Clarabel: 1 solve, {unknowns} unknowns,")), "{calls:?}");
    out
}

fn diagnostics(src: &str) -> String {
    match math_lang::translate(src, "t.math", &seed(), &math_lang::Options::default()) {
        Ok(_) => String::new(),
        Err(d) => d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n"),
    }
}

const JUNCTION: &str = "definition Junction \"two bodies and a junction\" : LinearProgram, Optimisation
  let T₁, T₂, G₁, G₂ ∈ ℝ
  find T, Q₁, Q₂ ∈ ℝ such that
    Q₁ = G₁ (T₁ − T)
    Q₂ = G₂ (T₂ − T)
    Q₁ + Q₂ = 0

model j ≔ Junction solved by InteriorPoint
  where T₁ = 100, T₂ = 40, G₁ = 2, G₂ = 1
";

#[test]
fn the_explicit_laws_and_balance_give_the_junction_by_hand() {
    let out = solved(JUNCTION, 3);
    near(one(&out, "T"), 80.0, "T");
    near(one(&out, "Q₁"), 40.0, "Q₁");
    near(one(&out, "Q₂"), -40.0, "Q₂");
    // the order of the equations changes nothing, and a balance written twice is the same balance
    let reordered = JUNCTION.replace(
        "    Q₁ = G₁ (T₁ − T)\n    Q₂ = G₂ (T₂ − T)\n    Q₁ + Q₂ = 0\n",
        "    Q₂ + Q₁ = 0\n    Q₂ = G₂ (T₂ − T)\n    Q₁ = G₁ (T₁ − T)\n    Q₁ + Q₂ = 0\n",
    );
    let out = solved(&reordered, 3);
    near(one(&out, "T"), 80.0, "T, reordered and twice");
    near(one(&out, "Q₂"), -40.0, "Q₂, reordered and twice");
    // `find` has no objective to report; `min 0` with the same relations keeps its objective of 0 and the same point
    assert!(!solved(JUNCTION, 3).tensors.contains_key("objective"));
    let min0 = JUNCTION.replace("  find T, Q₁, Q₂ ∈ ℝ such that\n", "  min_{T ∈ ℝ, Q₁ ∈ ℝ, Q₂ ∈ ℝ}  0\n  s.t.\n");
    let out = solved(&min0, 3);
    near(one(&out, "T"), 80.0, "T by min 0");
    near(one(&out, "objective"), 0.0, "objective of min 0");
}

#[test]
fn three_ends_have_one_balance_not_one_per_pair() {
    let three = "definition Three \"three bodies and a junction\" : LinearProgram, Optimisation
  find T, Q₁, Q₂, Q₃ ∈ ℝ such that
    Q₁ = 2 (100 − T)
    Q₂ = 1 (40 − T)
    Q₃ = 1 (10 − T)
    Q₁ + Q₂ + Q₃ = 0

model three ≔ Three solved by InteriorPoint
";
    let out = solved(three, 4);
    near(one(&out, "T"), 62.5, "T");
    near(one(&out, "Q₁"), 75.0, "Q₁");
    near(one(&out, "Q₂"), -22.5, "Q₂");
    near(one(&out, "Q₃"), -52.5, "Q₃");
    // a balance per pair asks T = 80 for the first pair and T = 25 for the second: no solution
    let pairs = three.replace("    Q₁ + Q₂ + Q₃ = 0\n", "    Q₁ + Q₂ = 0\n    Q₂ + Q₃ = 0\n");
    // Clarabel reaches its iteration limit on it rather than proving it infeasible: a status, no values, and no
    // claim that there is no solution (Language.md 8.5)
    let out = answer("MmsmClarabel", &pairs).expect("a status, not an error");
    assert_eq!(out.status.as_deref(), Some("IterationLimit"), "{:?}", out.messages);
    assert!(out.tensors.is_empty(), "{:?}", out.tensors.keys());
}

/// The law written once, used twice; the same name `T` at an end of each use is the equal potential.
fn conductors(c1: &str, balance: &str) -> String {
    format!(
        "definition Conductor \"heat through a conductance\" : LinearProgram
  let G, Ta, Tb ∈ ℝ
  Q ≔ G (Ta − Tb)

definition Joined \"two conductors at one junction\" : LinearProgram, Optimisation
  uses Conductor as c1, c2
  c1: {c1}
  c2: G = 1, Ta = 40, Tb = T
  find T ∈ ℝ such that
    Balance:  {balance}

model joined ≔ Joined solved by InteriorPoint
"
    )
}

#[test]
fn reusable_laws_joined_by_the_balance_give_the_same_junction() {
    let out = solved(&conductors("G = 2, Ta = 100, Tb = T", "c1.Q + c2.Q = 0"), 1);
    near(one(&out, "T"), 80.0, "T");
    // the first law the other way round gives the flow that leaves: the balance takes it with a minus
    let out = solved(&conductors("G = 2, Ta = T, Tb = 100", "−c1.Q + c2.Q = 0"), 1);
    near(one(&out, "T"), 80.0, "T, reversed with its sign");
    // reversed without its sign the balance is another one: 2 (T − 100) + (40 − T) = 0, T = 160
    let out = solved(&conductors("G = 2, Ta = T, Tb = 100", "c1.Q + c2.Q = 0"), 1);
    near(one(&out, "T"), 160.0, "T, reversed without its sign");
    // the uses bound in the other order: the same problem
    let swapped = conductors("G = 2, Ta = 100, Tb = T", "c2.Q + c1.Q = 0").replace(
        "  c1: G = 2, Ta = 100, Tb = T\n  c2: G = 1, Ta = 40, Tb = T\n",
        "  c2: G = 1, Ta = 40, Tb = T\n  c1: G = 2, Ta = 100, Tb = T\n",
    );
    near(one(&solved(&swapped, 1), "T"), 80.0, "T, uses swapped");
}

#[test]
fn laws_that_fix_no_temperature_are_infeasible() {
    // G₂ = −2: the balance is 2 (100 − T) − 2 (40 − T) = 120 whatever T is
    let out = run_on("MmsmClarabel", &JUNCTION.replace("G₂ = 1", "G₂ = −2"));
    assert_eq!(out.status.as_deref(), Some("Infeasible"), "{:?}", out.messages);
}

#[test]
fn a_loop_of_formulas_and_a_component_that_uses_itself_are_refused() {
    let looped = diagnostics(
        "definition Loop : LinearProgram, Optimisation
  let G ∈ ℝ
  Q ≔ G (100 − T)
  T ≔ Q / G
  min_{y ∈ [0, 1]}  y + T

model l ≔ Loop solved by InteriorPoint
  where G = 2
",
    );
    assert!(looped.contains("M003 3:16 undeclared symbol `T`"), "{looped}");
    assert!(looped.contains("given by its formula at line 4, after this one"), "{looped}");
    assert!(looped.contains("write the laws with `=`"), "{looped}");
    let recursive = diagnostics(
        "definition A1 : LinearProgram
  let a ∈ ℝ
  uses B1 as b
  b: a = a
  f ≔ b.f

definition B1 : LinearProgram
  let a ∈ ℝ
  uses A1 as c
  c: a = a
  f ≔ c.f

definition Top : LinearProgram, Optimisation
  uses A1 as t
  t: a = y
  min_{y ∈ [0, 1]}  t.f

model top ≔ Top solved by InteriorPoint
",
    );
    assert!(recursive.contains("M039") && recursive.contains("A1 → B1 → A1"), "{recursive}");
}

fn lag(z0: &str) -> String {
    format!(
        "definition Lag \"a state and an algebraic variable\" : ODEs, Analysis
  let t ∈ [0, 1]
  let x, z ∈ ℝ
  ẋ = −x + z
  0 = x + z − 3

model lag ≔ Lag solved by OdeBdf
  starting from x = 1, z = {z0}
"
    )
}

#[test]
fn an_algebraic_guess_that_the_equations_move_is_said() {
    for (z0, said) in [("2", false), ("3", true)] {
        let out = run_on("MmsmDiffsol", &lag(z0));
        assert_eq!(out.status.as_deref(), Some("Solved"));
        let (x, z) = (&out.tensors["x"].data, &out.tensors["z"].data);
        near(x[0], 1.0, "x(0), never moved");
        near(z[0], 2.0, "z(0), where the equation holds");
        near(*x.last().unwrap(), 1.5 - 0.5 * (-2f64).exp(), "x(1)");
        near(*z.last().unwrap(), 1.5 + 0.5 * (-2f64).exp(), "z(1)");
        let note: Vec<&String> = out.messages.iter().filter(|m| m.contains("algebraic variable")).collect();
        if said {
            assert_eq!(note.len(), 1, "{:?}", out.messages);
            assert!(note[0].contains("`z` started from 2, not from its guess 3"), "{note:?}");
        } else {
            assert!(note.is_empty(), "{:?}", out.messages);
        }
    }
}

fn residual(id: &str, given: &[(&str, f64)]) -> Result<f64, String> {
    let all = ir_of(&lag("2"));
    let ir = math_ir::closure::transformation_closure(id, &all).unwrap().expect("the equation");
    let a = Alone::new(ir, id).map_err(|e| e.to_string())?;
    let mut inputs = Inputs::default();
    for (n, v) in given {
        inputs.tensors.insert(n.to_string(), TensorData::new(vec![], vec![*v]).unwrap());
    }
    let text = |e: MathError| e.to_string();
    let mut view = ModelView::new(&a.ir, Some(&a.id)).map_err(text)?;
    math_engines::check::structure(&view).map_err(text)?;
    a.check_symbols(&view, &inputs).map_err(text)?;
    view.bind_inputs(&inputs).map_err(text)?;
    let request = PlanRequest {
        model_id: Some(a.id.clone()),
        outputs: a.computed.iter().map(|c| c.symbol.clone()).collect(),
        ..PlanRequest::default()
    };
    let mut plan = ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmReference")
        .unwrap()
        .compile(&a.ir, &request)
        .map_err(text)?;
    let out = plan.execute(&inputs, &RunBudget::new(10, 1 << 20)).map_err(text)?;
    Ok(out.tensors[&a.computed[0].symbol].data[0])
}

#[test]
fn an_equation_run_alone_gives_its_residual() {
    for (z, want) in [(2.0, 0.0), (3.0, -1.0)] {
        // ẋ − (−x + z) with ẋ = 1, x = 1
        let r = residual("Lag_equation_1", &[("x", 1.0), ("z", z), ("dot(x)", 1.0)]).unwrap();
        near(r, want, "residual of ẋ = −x + z");
        // 0 − (x + z − 3)
        let r = residual("Lag_equation_2", &[("x", 1.0), ("z", z)]).unwrap();
        near(r, want, "residual of 0 = x + z − 3");
    }
    // the derivative is a value to give: without it the residual has none
    assert!(residual("Lag_equation_1", &[("x", 1.0), ("z", 2.0)]).is_err());
}
