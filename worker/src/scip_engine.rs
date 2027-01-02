//! `MmsmScip` (phase 3 section 5, docs/Providers.md): LP, MILP and MINLP read from the model's DAG and solved by SCIP
//! to the global optimum. The DAG is evaluated as by the reference executor on expressions of the unknowns ([`Sx`]),
//! which become SCIP's expression trees; a linear objective gives the variables' costs, another one is `min t` with
//! `f(x) ≤ t`.

use math_engines::eval::{Elem, Func, Tens};
use math_engines::model::ModelView;
use math_engines::problem::{Domain, Problem, Rel, Sense};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Text, text};
use math_ir::MathIr;
use russcip::builder::cons::ConsBuilder;
use russcip::prelude::*;
use russcip::{ProblemCreated, Variable};
use std::collections::{BTreeMap, HashMap};

/// The operations the engine takes: those [`Sx`] evaluates and the relations of a problem.
pub const OPERATIONS: &[&str] = &[
    "TtMinimize",
    "TtMaximize",
    "TtFind",
    "TtEquality",
    "TtLessEqual",
    "TtGreaterEqual",
    "TtLessThan",
    "TtGreaterThan",
    "TtAnd",
    "TtTensorAdd",
    "TtTensorSub",
    "TtTensorMul",
    "TtTensorPermute",
    "TtTupleSelect",
    "TtTupleSum",
    "TtFunctionValue",
    "TtDerivative",
    "TtIntegral",
    "TtTensorUnsqueeze",
    "TtTensorDiv",
    "TtTensorNeg",
    "TtTensorPow",
    "TtTensorSqrt",
    "TtTensorExp",
    "TtTensorLog",
    "TtTensorSin",
    "TtTensorCos",
    "TtTensorAbs",
    "TtTensorSum",
    "TtVectorDot",
    "TtTensorElement",
    "TtMatrixProduct",
    "TtMatrixTranspose",
    "TtTensorConcat",
    "TtNorm",
];

/// An expression of the unknowns (by index), as SCIP's expressions are built: constants folded as it is made.
#[derive(Debug, Clone, PartialEq)]
pub enum Sx {
    C(f64),
    V(usize),
    Sum(Vec<Sx>),
    Prod(Vec<Sx>),
    Pow(Box<Sx>, f64),
    Exp(Box<Sx>),
    Log(Box<Sx>),
    Sin(Box<Sx>),
    Cos(Box<Sx>),
    Abs(Box<Sx>),
}

impl Sx {
    /// `Σ cᵢ xᵢ + c` when the expression is linear in the unknowns.
    fn linear(&self) -> Option<(BTreeMap<usize, f64>, f64)> {
        match self {
            Sx::C(v) => Some((BTreeMap::new(), *v)),
            Sx::V(i) => Some((BTreeMap::from([(*i, 1.0)]), 0.0)),
            Sx::Sum(terms) => {
                let mut lin = BTreeMap::new();
                let mut c = 0.0;
                for t in terms {
                    let (l, k) = t.linear()?;
                    for (i, v) in l {
                        *lin.entry(i).or_insert(0.0) += v;
                    }
                    c += k;
                }
                Some((lin, c))
            }
            Sx::Prod(factors) => {
                let mut k = 1.0;
                let mut rest = None;
                for f in factors {
                    match f {
                        Sx::C(v) => k *= v,
                        other if rest.is_none() => rest = Some(other.linear()?),
                        _ => return None,
                    }
                }
                Some(match rest {
                    None => (BTreeMap::new(), k),
                    Some((l, c)) => (l.into_iter().map(|(i, v)| (i, k * v)).collect(), k * c),
                })
            }
            _ => None,
        }
    }

    fn to_expr(&self, vars: &[Variable]) -> Expr {
        let one = |a: &Sx| a.to_expr(vars);
        match self {
            Sx::C(v) => Expr::constant(*v),
            Sx::V(i) => Expr::var(&vars[*i]),
            Sx::Sum(t) => Expr::sum(t.iter().map(one)),
            Sx::Prod(f) => Expr::product(f.iter().map(one)),
            Sx::Pow(a, p) => Expr::pow(one(a), *p),
            Sx::Exp(a) => Expr::exp(one(a)),
            Sx::Log(a) => Expr::log(one(a)),
            Sx::Sin(a) => Expr::sin(one(a)),
            Sx::Cos(a) => Expr::cos(one(a)),
            Sx::Abs(a) => Expr::abs(one(a)),
        }
    }
}

fn sum(a: &Sx, b: &Sx) -> Sx {
    match (a, b) {
        (Sx::C(x), Sx::C(y)) => Sx::C(x + y),
        (Sx::C(z), o) | (o, Sx::C(z)) if *z == 0.0 => o.clone(),
        _ => {
            let mut terms = Vec::new();
            for t in [a, b] {
                match t {
                    Sx::Sum(inner) => terms.extend(inner.iter().cloned()),
                    other => terms.push(other.clone()),
                }
            }
            Sx::Sum(terms)
        }
    }
}

fn product(a: &Sx, b: &Sx) -> Sx {
    match (a, b) {
        (Sx::C(x), Sx::C(y)) => Sx::C(x * y),
        (Sx::C(z), _) | (_, Sx::C(z)) if *z == 0.0 => Sx::C(0.0),
        (Sx::C(z), o) | (o, Sx::C(z)) if *z == 1.0 => o.clone(),
        _ => {
            let mut factors = Vec::new();
            for f in [a, b] {
                match f {
                    Sx::Prod(inner) => factors.extend(inner.iter().cloned()),
                    other => factors.push(other.clone()),
                }
            }
            Sx::Prod(factors)
        }
    }
}

impl Elem for Sx {
    fn constant(v: f64) -> Self {
        Sx::C(v)
    }

    fn as_constant(&self) -> Option<f64> {
        match self {
            Sx::C(v) => Some(*v),
            _ => None,
        }
    }

    fn add(&self, o: &Self) -> Result<Self, Text> {
        Ok(sum(self, o))
    }

    fn sub(&self, o: &Self) -> Result<Self, Text> {
        Ok(sum(self, &o.neg()))
    }

    fn mul(&self, o: &Self) -> Result<Self, Text> {
        Ok(product(self, o))
    }

    fn div(&self, o: &Self) -> Result<Self, Text> {
        match o {
            Sx::C(v) => Ok(product(self, &Sx::C(1.0 / v))),
            _ => Ok(product(self, &o.powf(-1.0)?)),
        }
    }

    fn neg(&self) -> Self {
        product(&Sx::C(-1.0), self)
    }

    fn powf(&self, e: f64) -> Result<Self, Text> {
        Ok(match self {
            Sx::C(v) => Sx::C(f64::powf(*v, e)),
            _ if e == 0.0 => Sx::C(1.0),
            _ if e == 1.0 => self.clone(),
            _ => Sx::Pow(Box::new(self.clone()), e),
        })
    }

    fn apply(&self, f: Func) -> Result<Self, Text> {
        if let Sx::C(v) = self {
            return Ok(Sx::C(<f64 as Elem>::apply(v, f)?));
        }
        let b = || Box::new(self.clone());
        Ok(match f {
            Func::Sqrt => Sx::Pow(b(), 0.5),
            Func::Rsqrt => Sx::Pow(b(), -0.5),
            Func::Reciprocal => Sx::Pow(b(), -1.0),
            Func::Exp => Sx::Exp(b()),
            Func::Expm1 => sum(&Sx::Exp(b()), &Sx::C(-1.0)),
            Func::Log => Sx::Log(b()),
            Func::Log1p => Sx::Log(Box::new(sum(self, &Sx::C(1.0)))),
            Func::Log2 => product(&Sx::C(1.0 / std::f64::consts::LN_2), &Sx::Log(b())),
            Func::Log10 => product(&Sx::C(1.0 / std::f64::consts::LN_10), &Sx::Log(b())),
            Func::Sin => Sx::Sin(b()),
            Func::Cos => Sx::Cos(b()),
            Func::Abs => Sx::Abs(b()),
            other => {
                return Err(text!(
                    "${function} of the unknowns: SCIP has no expression for it",
                    function = format!("{other:?}")
                ));
            }
        })
    }
}

/// What a run gives: the values by symbol, the status and the messages to record.
pub struct Solved {
    pub tensors: BTreeMap<String, TensorData>,
    pub status: String,
    pub messages: Vec<String>,
}

fn unsupported(message: String, id: &str) -> MathError {
    MathError::coded("E013", message, id)
}

/// SCIP's infinity: a bound beyond it is no bound.
const INFINITY: f64 = 1e20;

fn add_var(model: &mut Model<ProblemCreated>, name: &str, cost: f64, lo: f64, hi: f64, domain: Domain) -> Variable {
    let (lo, hi) = (lo.max(-INFINITY), hi.min(INFINITY));
    let b = var().name(name).obj(cost);
    let b = match domain {
        Domain::Binary => b.bin(),
        Domain::Integer => {
            let (l, h) = (lo.ceil() as isize, hi.floor() as isize);
            match (lo > -INFINITY, hi < INFINITY) {
                (true, true) => b.int(l..=h),
                (true, false) => b.int(l..),
                (false, true) => b.int(..=h),
                (false, false) => b.int(..),
            }
        }
        Domain::Continuous => match (lo > -INFINITY, hi < INFINITY) {
            (true, true) => b.cont(lo..=hi),
            (true, false) => b.cont(lo..),
            (false, true) => b.cont(..=hi),
            (false, false) => b.cont(..),
        },
    };
    model.add(b)
}

pub fn run(
    ir: &MathIr,
    model_id: Option<&str>,
    defaults: &BTreeMap<String, f64>,
    inputs: &Inputs,
    outputs: &[String],
) -> Result<Solved, MathError> {
    let mut view = ModelView::new(ir, model_id)?;
    view.set_defaults(defaults.iter().map(|(k, v)| (k.clone(), *v)).collect());
    view.bind_inputs(inputs)?;
    for t in view.topological(&view.linked_transformations())? {
        let ty = view
            .transformation(&t)
            .and_then(|a| a.get("transformationTypeEnumId"))
            .cloned()
            .unwrap_or_default();
        if !OPERATIONS.contains(&ty.as_str()) {
            return Err(unsupported(
                format!("engine MmsmScip does not run {ty} (Transformation {t}, docs/Providers.md)"),
                &t,
            ));
        }
    }
    let problem = Problem::new(&view)?;
    if let Some(g) = problem.globals.first() {
        return Err(unsupported(
            format!("global constraint (Transformation {g}): only a CP method takes it"),
            g,
        ));
    }
    let n = problem.n;
    let xs: Vec<Sx> = (0..n).map(Sx::V).collect();
    let mut ev = problem.eval_at(&xs);
    let (sense, objective_id) = problem
        .objective
        .clone()
        .ok_or_else(|| MathError::at("the model has no objective", &view.def_id))?;
    let f = problem.objective_at(&mut ev)?;
    let relations = problem.relations(&mut ev)?;

    let mut model = Model::default().hide_output();
    model = match sense {
        // `find`: the objective is 0 (Language.md 8.5)
        Sense::Minimize | Sense::Find => model.minimize(),
        Sense::Maximize => model.maximize(),
    };
    let linear = f.linear();
    let names: Vec<String> = (0..n).map(|i| format!("x{i}")).collect();
    let mut vars = Vec::with_capacity(n);
    for i in 0..n {
        let cost = linear.as_ref().and_then(|(l, _)| l.get(&i).copied()).unwrap_or(0.0);
        let (lo, hi) = problem.bounds[i];
        vars.push(add_var(&mut model, &names[i], cost, lo, hi, problem.domains[i]));
    }
    if linear.is_none() {
        // min t with f(x) − t ≤ 0, max t with f(x) − t ≥ 0
        let t = add_var(&mut model, "objective", 1.0, -INFINITY, INFINITY, Domain::Continuous);
        let e = Expr::sum([f.to_expr(&vars), Expr::product([Expr::constant(-1.0), Expr::var(&t)])]);
        model.add(match sense {
            Sense::Minimize | Sense::Find => cons().name(&objective_id).expression(e).le(0.0),
            Sense::Maximize => cons().name(&objective_id).expression(e).ge(0.0),
        });
    }
    for r in &relations {
        for (k, g) in r.g.data.iter().enumerate() {
            let name = format!("{}_{k}", r.record);
            let lin = g.linear();
            // a linear g leaves its constant on the right-hand side
            let rhs = lin.as_ref().map(|(_, c)| -c).unwrap_or(0.0);
            let builder: ConsBuilder<'_> = match &lin {
                Some((coefs, _)) => {
                    let mut b = cons().name(&name);
                    for (i, v) in coefs {
                        if *v != 0.0 {
                            b = b.coef(&vars[*i], *v);
                        }
                    }
                    b
                }
                None => cons().name(&name).expression(g.to_expr(&vars)),
            };
            match r.rel {
                Rel::Equal => model.add(builder.eq(rhs)),
                Rel::LessEqual | Rel::Less => model.add(builder.le(rhs)),
                Rel::NotEqual => {
                    return Err(unsupported(
                        format!("≠ (Transformation {}): use a CP method", r.record),
                        &r.record,
                    ));
                }
            };
        }
    }
    let (gap, feastol, time) = (
        problem.default("ScipGapLimit")?,
        problem.default("ScipFeasTol")?,
        problem.default("ScipTimeLimit")?,
    );
    let model = model
        .set_real_param("limits/gap", gap)
        .and_then(|m| m.set_real_param("numerics/feastol", feastol))
        .and_then(|m| m.set_real_param("limits/time", time))
        .and_then(|m| m.set_int_param("randomization/randomseedshift", 0))
        .map_err(|e| MathError::new(format!("SCIP settings: {e:?}")))?;
    let solved = model.solve();
    let best = solved.best_sol();
    let status = scip_status(solved.status(), best.is_some())
        .map_err(|other| MathError::new(format!("SCIP did not solve the problem: {other}")))?;
    let mut messages = vec![format!(
        "SCIP: {} nodes, {} LP iterations, {:.3} s",
        solved.n_nodes(),
        solved.n_lp_iterations(),
        solved.solving_time()
    )];
    if status == "Feasible" {
        messages.push(format!("SCIP: stopped by {:?}, best bound {}", solved.status(), solved.best_bound()));
    }
    let Some(best) = best.filter(|_| matches!(status, "Solved" | "Feasible")) else {
        return Ok(Solved {
            tensors: BTreeMap::new(),
            status: status.into(),
            messages,
        });
    };
    let mut x: Vec<f64> = vars.iter().map(|v| best.val(v)).collect();
    for (i, d) in problem.domains.iter().enumerate() {
        if *d != Domain::Continuous {
            x[i] = x[i].round();
        }
    }
    let out = problem.outputs(&x, status)?;
    let mut tensors: BTreeMap<String, TensorData> = out.tensors.into_iter().collect();
    let mut overrides = HashMap::new();
    for u in &problem.unknowns {
        let size: usize = u.shape.iter().product();
        overrides.insert(
            u.record.clone(),
            Tens {
                shape: u.shape.clone(),
                data: x[u.offset..u.offset + size].to_vec(),
            },
        );
    }
    let rest: Vec<String> = outputs.iter().filter(|o| !tensors.contains_key(*o)).cloned().collect();
    let mut extra = math_engines::Outputs::default();
    math_engines::problem::computed_outputs(&view, &rest, overrides, &mut extra)?;
    tensors.extend(extra.tensors);
    Ok(Solved {
        tensors,
        status: status.into(),
        messages,
    })
}

/// The status of a run from SCIP's (Language.md 8.5): a limit with a solution is `Feasible`, without one the limit
/// itself, never a value; a status that is no answer is refused with its name.
fn scip_status(status: Status, found: bool) -> Result<&'static str, String> {
    Ok(match status {
        Status::Optimal => "Solved",
        Status::Infeasible => "Infeasible",
        Status::Unbounded => "Unbounded",
        Status::Inforunbd => "InfeasibleOrUnbounded",
        Status::GapLimit if found => "Solved",
        Status::TimeLimit
        | Status::NodeLimit
        | Status::TotalNodeLimit
        | Status::StallNodeLimit
        | Status::MemoryLimit
        | Status::SolutionLimit
        | Status::BestSolutionLimit
        | Status::UserInterrupt
            if found =>
        {
            "Feasible"
        }
        Status::TimeLimit => "TimeLimit",
        Status::NodeLimit | Status::TotalNodeLimit | Status::StallNodeLimit => "IterationLimit",
        Status::MemoryLimit => "Stalled",
        Status::SolutionLimit | Status::BestSolutionLimit | Status::UserInterrupt | Status::GapLimit => "Unknown",
        other => return Err(format!("{other:?}")),
    })
}

#[cfg(test)]
mod tests {
    //! The MILPs with HiGHS's optima, MINLPs with optima computed by hand (one with a non-convex objective, one whose
    //! relaxation is below its integer optimum), `e^x` and `log` against closed forms, and the statuses without values.
    use super::*;
    use math_lang::vocab::seed::SeedVocabulary;
    use math_lang::{Options, translate};
    use std::path::Path;

    fn component() -> &'static Path {
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
    }

    fn vocab() -> SeedVocabulary {
        SeedVocabulary::load_from_component_dir(component()).unwrap()
    }

    fn solve(src: &str) -> Result<Solved, MathError> {
        let t = translate(src, "test.math", &vocab(), &Options::default())
            .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
        let ir = MathIr::from_seed_xml(&t.xml).unwrap();
        let defaults = vocab().parameter_defaults().into_iter().collect();
        // the outputs the server asks for when the caller names none: the unknowns and the computed symbols
        let outputs = math_engines::default_outputs(&ModelView::new(&ir, None).unwrap());
        run(&ir, None, &defaults, &Inputs::default(), &outputs)
    }

    fn value(s: &Solved, name: &str) -> Vec<f64> {
        s.tensors.get(name).unwrap_or_else(|| panic!("no {name}")).data.clone()
    }

    fn close(found: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(found.len(), expected.len(), "{found:?} vs {expected:?}");
        for (f, e) in found.iter().zip(expected) {
            assert!((f - e).abs() <= tol * e.abs().max(1.0), "{found:?} vs {expected:?}");
        }
    }

    /// R044: each status of SCIP, injected, gives its own status of the run.
    #[test]
    fn each_status_of_scip_is_its_own() {
        for (status, found, want) in [
            (Status::Optimal, true, Ok("Solved")),
            (Status::GapLimit, true, Ok("Solved")),
            (Status::Infeasible, false, Ok("Infeasible")),
            (Status::Unbounded, false, Ok("Unbounded")),
            (Status::Inforunbd, false, Ok("InfeasibleOrUnbounded")),
            (Status::TimeLimit, true, Ok("Feasible")),
            (Status::NodeLimit, true, Ok("Feasible")),
            (Status::TimeLimit, false, Ok("TimeLimit")),
            (Status::NodeLimit, false, Ok("IterationLimit")),
            (Status::StallNodeLimit, false, Ok("IterationLimit")),
            (Status::MemoryLimit, false, Ok("Stalled")),
            (Status::UserInterrupt, false, Ok("Unknown")),
            (Status::GapLimit, false, Ok("Unknown")),
        ] {
            assert_eq!(scip_status(status, found), want, "{status:?} {found}");
        }
    }

    #[test]
    fn the_milps_reach_highs_optima() {
        let src = std::fs::read_to_string(component().join("test/math/plan_multmip1.math")).unwrap();
        let s = solve(&src).unwrap();
        assert_eq!(s.status, "Solved");
        close(&value(&s, "objective"), &[420.0], 1e-9);
        close(&value(&s, "Use"), &[1.0, 0.0, 0.0, 1.0], 0.0);
        let pick = solve(
            "definition Pick \"integer pick\" : MixedIntegerLinearProgram, Optimisation\n\
             \x20 max_{x, y ∈ ℤ}  8x + 5y\n\
             \x20 s.t.\n\
             \x20   a:  x + y ≤ 6\n\
             \x20   b:  9x + 5y ≤ 45\n\
             \x20   c:  x ≥ 0\n\
             \x20   d:  y ≥ 0\n\
             model pick ≔ Pick solved by Scip\n",
        )
        .unwrap();
        close(&value(&pick, "objective"), &[40.0], 1e-9);
        close(&value(&pick, "x"), &[5.0], 0.0);
    }

    #[test]
    fn a_non_convex_integer_objective_reaches_its_global_optimum() {
        // max x y with x + 3y ≤ 14 on integers ≥ 0: y = 1, 2, 3, 4 give x = 11, 8, 5, 2 and x y = 11, 16, 15, 8
        let s = solve(
            "definition Area \"integer area\" : MixedIntegerQuadraticProgram, Optimisation\n\
             \x20 max_{x, y ∈ ℤ}  x y\n\
             \x20 s.t.\n\
             \x20   side:  x + 3y ≤ 14\n\
             \x20   c:  x ≥ 0\n\
             \x20   d:  y ≥ 0\n\
             model area ≔ Area solved by Scip\n",
        )
        .unwrap();
        assert_eq!(s.status, "Solved");
        close(&value(&s, "objective"), &[16.0], 1e-9);
        close(&value(&s, "x"), &[8.0], 0.0);
        close(&value(&s, "y"), &[2.0], 0.0);
    }

    #[test]
    fn an_integer_optimum_above_its_relaxation() {
        // min x² + y² with x + y ≥ 3: 4.5 at (1.5, 1.5) on the reals, 5 at (1, 2) or (2, 1) on the integers
        let s = solve(
            "definition Near \"near the origin\" : MixedIntegerQuadraticProgram, Optimisation\n\
             \x20 min_{x, y ∈ ℤ}  x² + y²\n\
             \x20 s.t.\n\
             \x20   far:  x + y ≥ 3\n\
             model near ≔ Near solved by Scip\n",
        )
        .unwrap();
        close(&value(&s, "objective"), &[5.0], 1e-9);
        let (x, y) = (value(&s, "x")[0], value(&s, "y")[0]);
        assert!((x, y) == (1.0, 2.0) || (x, y) == (2.0, 1.0), "({x}, {y})");
    }

    #[test]
    fn exponential_and_logarithm_against_closed_forms() {
        // max x with e^x ≤ 5: ln 5
        let s = solve(
            "definition Grow \"growth\" : NonlinearProgram, Optimisation\n\
             \x20 max_{x ∈ ℝ}  x\n\
             \x20 s.t.\n\
             \x20   cap:  e^{x} ≤ 5\n\
             model grow ≔ Grow solved by Scip\n",
        )
        .unwrap();
        close(&value(&s, "x"), &[5f64.ln()], 1e-6);
        // min e^x − 2x on [−5, 5]: e^x = 2, x = ln 2, value 2 − 2 ln 2
        let s = solve(
            "definition Valley \"valley\" : NonlinearProgram, Optimisation\n\
             \x20 min_{x ∈ [−5, 5]}  e^{x} − 2x\n\
             model valley ≔ Valley solved by Scip\n",
        )
        .unwrap();
        assert_eq!(s.status, "Solved");
        close(&value(&s, "x"), &[2f64.ln()], 1e-5);
        close(&value(&s, "objective"), &[2.0 - 2.0 * 2f64.ln()], 1e-8);
        // max log(x) + log(y) with x + y ≤ 4: x = y = 2, 2 ln 2
        let s = solve(
            "definition Share \"fair share\" : NonlinearProgram, Optimisation\n\
             \x20 max_{x, y ∈ [0.1, 10]}  log(x) + log(y)\n\
             \x20 s.t.\n\
             \x20   total:  x + y ≤ 4\n\
             model share ≔ Share solved by Scip\n",
        )
        .unwrap();
        close(&value(&s, "objective"), &[2.0 * 2f64.ln()], 1e-7);
        close(&value(&s, "x"), &[2.0], 1e-5);
    }

    #[test]
    fn infeasible_and_unbounded_are_statuses_without_values() {
        let infeasible = solve(
            "definition Never \"never\" : MixedIntegerLinearProgram, Optimisation\n\
             \x20 max_{x ∈ ℤ}  x\n\
             \x20 s.t.\n\
             \x20   low:  2x ≥ 3\n\
             \x20   high: 2x ≤ 3.5\n\
             model never ≔ Never solved by Scip\n",
        )
        .unwrap();
        assert!(
            matches!(infeasible.status.as_str(), "Infeasible" | "InfeasibleOrUnbounded"),
            "{}",
            infeasible.status
        );
        assert!(infeasible.tensors.is_empty());
        let unbounded = solve(
            "definition Endless \"endless\" : LinearProgram, Optimisation\n\
             \x20 max_{x, y ∈ ℝ₊}  x + y\n\
             \x20 s.t.\n\
             \x20   gap:  x − y ≤ 1\n\
             model endless ≔ Endless solved by Scip\n",
        )
        .unwrap();
        assert!(
            matches!(unbounded.status.as_str(), "Unbounded" | "InfeasibleOrUnbounded"),
            "{}",
            unbounded.status
        );
        assert!(unbounded.tensors.is_empty());
    }

    #[test]
    fn a_function_scip_has_no_expression_for_is_refused() {
        let e = solve(
            "definition Wave \"wave\" : NonlinearProgram, Optimisation\n\
             \x20 max_{x ∈ [0, 1]}  tanh(x)\n\
             model wave ≔ Wave solved by Scip\n",
        )
        .err()
        .expect("refused");
        assert_eq!(e.code.as_deref(), Some("E013"), "{}", e.message);
    }
}
