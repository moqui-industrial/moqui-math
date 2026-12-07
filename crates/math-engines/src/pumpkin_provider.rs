//! `MmsmPumpkin` (T5.7): constraint programming over the model's integer unknowns. The constraints are read as
//! linear expressions with integer coefficients ([`Quad`] of degree 1) and posted as `≤`, `<`, `=`, `≠`; a domain
//! comes from the bounds and from the constraints on one variable. A constant objective is a satisfaction problem,
//! a linear one is optimised (linear SAT-UNSAT).

use crate::eval::{Elem, Quad};
use crate::model::ModelView;
use crate::problem::{Domain, Problem, Rel, Sense};
use crate::{Inputs, MathError, MathProvider, Outputs, Plan, PlanRequest, RunBudget, text};
use math_ir::MathIr;
use pumpkin_solver::Solver;
use pumpkin_solver::constraints;
use pumpkin_solver::optimisation::OptimisationDirection;
use pumpkin_solver::optimisation::linear_sat_unsat::LinearSatUnsat;
use pumpkin_solver::results::{OptimisationResult, ProblemSolution, SatisfactionResult, SolutionReference};
use pumpkin_solver::termination::TimeBudget;
use pumpkin_solver::variables::{AffineView, DomainId, TransformableVariable};
use std::time::Duration;

pub struct PumpkinProvider;

impl MathProvider for PumpkinProvider {
    fn engine(&self) -> &'static str {
        "MmsmPumpkin"
    }

    fn version(&self) -> &'static str {
        "pumpkin-solver 0.2"
    }

    fn capabilities(&self) -> &[&'static str] {
        &[
            "TtMinimize",
            "TtMaximize",
            "TtEquality",
            "TtNotEqual",
            "TtLessEqual",
            "TtLessThan",
            "TtGreaterEqual",
            "TtGreaterThan",
            "TtAnd",
            "TtTensorAdd",
            "TtTensorSub",
            "TtTensorMul",
            "TtTensorNeg",
            "TtTensorSum",
            "TtVectorDot",
            "TtTensorElement",
            "TtMatrixProduct",
            "TtCumulative",
        ]
    }

    fn compile(&self, ir: &MathIr, plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError> {
        let view = ModelView::new(ir, plan.model_id.as_deref())?;
        crate::require_capabilities(&view, self)?;
        Ok(Box::new(PumpkinPlan {
            ir: ir.clone(),
            request: plan.clone(),
        }))
    }
}

struct PumpkinPlan {
    ir: MathIr,
    request: PlanRequest,
}

/// `v` as an integer; `what` names it in the error (`the duration`), as a phrase of its own (Language.md 6.1).
fn integer(v: f64, what: &str, record: &str) -> Result<i32, MathError> {
    if v.fract() != 0.0 || v.abs() > i32::MAX as f64 {
        return Err(MathError::at(
            text!("${what} ${value} is not an integer: Pumpkin takes integer coefficients", what = @text!(what), value = v),
            record,
        ));
    }
    Ok(v as i32)
}

/// `Σ a_i x_i + c` as Pumpkin terms and the constant moved to the right: `Σ a_i x_i ⋈ −c`.
fn linear(g: &Quad, vars: &[DomainId], record: &str) -> Result<(Vec<AffineView<DomainId>>, i32), MathError> {
    if g.degree() > 1 {
        return Err(MathError::coded(
            "E013",
            text!(
                "non-linear constraint (Transformation ${id}): Pumpkin takes linear constraints",
                id = record
            ),
            record,
        ));
    }
    let terms = g
        .lin
        .iter()
        .filter(|(_, a)| **a != 0.0)
        .map(|(i, a)| Ok(vars[*i].scaled(integer(*a, "the coefficient", record)?)))
        .collect::<Result<Vec<_>, MathError>>()?;
    Ok((terms, integer(-g.c, "the constant term", record)?))
}

impl Plan for PumpkinPlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.set_defaults(self.request.defaults.clone());
        view.bind_inputs(inputs)?;
        let problem = Problem::new(&view)?;
        if let Some(k) = problem.domains.iter().position(|d| *d == Domain::Continuous) {
            let u = problem
                .unknowns
                .iter()
                .rev()
                .find(|u| u.offset <= k)
                .expect("an unknown");
            return Err(MathError::at(
                text!(
                    "`${name}` is continuous: Pumpkin solves integer problems (ℤ, ℕ, 𝔹)",
                    name = u.name
                ),
                &u.record,
            ));
        }
        let n = problem.n;
        let x: Vec<Quad> = (0..n).map(Quad::var).collect();
        let mut ev = problem.eval_at(&x);
        let relations = problem.relations(&mut ev)?;

        // domains: the bounds, narrowed by the constraints on one variable
        let mut bounds: Vec<(f64, f64)> = problem.bounds.clone();
        for (i, d) in problem.domains.iter().enumerate() {
            if *d == Domain::Binary {
                bounds[i] = (bounds[i].0.max(0.0), bounds[i].1.min(1.0));
            }
        }
        for r in &relations {
            for g in &r.g.data {
                if g.degree() == 1 && g.lin.len() == 1 && matches!(r.rel, Rel::LessEqual | Rel::Less) {
                    let (i, a) = g.lin.iter().next().map(|(i, a)| (*i, *a)).expect("one term");
                    let strict = if r.rel == Rel::Less { 1.0 } else { 0.0 };
                    // a x + c ≤ 0 (or < 0)
                    let limit = -g.c / a;
                    if a > 0.0 {
                        bounds[i].1 = bounds[i].1.min((limit - strict / a).floor());
                    } else {
                        bounds[i].0 = bounds[i].0.max((limit - strict / a).ceil());
                    }
                }
            }
        }
        let mut solver = Solver::default();
        let mut vars = Vec::with_capacity(n);
        for (i, (lo, hi)) in bounds.iter().enumerate() {
            if !lo.is_finite() || !hi.is_finite() {
                let u = problem
                    .unknowns
                    .iter()
                    .rev()
                    .find(|u| u.offset <= i)
                    .expect("an unknown");
                return Err(MathError::at(
                    text!(
                        "the domain of `${name}` is not bounded: give its bounds in the domain or with a constraint",
                        name = u.name
                    ),
                    &u.record,
                ));
            }
            vars.push(solver.new_bounded_integer(*lo as i32, *hi as i32));
        }
        let tag = solver.new_constraint_tag();
        let mut infeasible_constant = None;
        for r in &relations {
            for g in &r.g.data {
                let (terms, rhs) = linear(g, &vars, &r.record)?;
                if terms.is_empty() {
                    let holds = match r.rel {
                        Rel::LessEqual => 0 <= rhs,
                        Rel::Less => 0 < rhs,
                        Rel::Equal => rhs == 0,
                        Rel::NotEqual => rhs != 0,
                    };
                    if !holds {
                        infeasible_constant = Some(r.record.clone());
                    }
                    continue;
                }
                let posted = match r.rel {
                    Rel::LessEqual => solver
                        .add_constraint(constraints::less_than_or_equals(terms, rhs, tag))
                        .post(),
                    Rel::Less => solver.add_constraint(constraints::less_than(terms, rhs, tag)).post(),
                    Rel::Equal => solver.add_constraint(constraints::equals(terms, rhs, tag)).post(),
                    Rel::NotEqual => solver.add_constraint(constraints::not_equals(terms, rhs, tag)).post(),
                };
                if posted.is_err() {
                    infeasible_constant = Some(r.record.clone());
                }
            }
        }
        for c in problem.cumulatives(&mut ev)? {
            let ints = |v: &[f64], what: &str| -> Result<Vec<i32>, MathError> {
                v.iter().map(|x| integer(*x, what, &c.record)).collect()
            };
            let durations = ints(&c.durations, "the duration")?;
            let demands = ints(&c.demands, "the demand")?;
            let capacity = integer(c.capacity, "the capacity", &c.record)?;
            let starts: Vec<DomainId> = c.starts.iter().map(|i| vars[*i]).collect();
            if solver
                .add_constraint(constraints::cumulative(starts, durations, demands, capacity, tag))
                .post()
                .is_err()
            {
                infeasible_constant = Some(c.record.clone());
            }
        }
        if let Some(record) = infeasible_constant {
            let mut out = Outputs {
                status: Some("Unsatisfiable".into()),
                ..Default::default()
            };
            out.messages
                .push(format!("Pumpkin: unsatisfiable at the root ({record})"));
            return Ok(out);
        }
        budget.check()?;
        let mut termination = TimeBudget::starting_now(Duration::from_secs(budget.max_run_seconds));
        let mut brancher = solver.default_brancher();
        let objective = problem.objective_at(&mut ev)?;
        let read = |sol: &dyn Fn(DomainId) -> i32| vars.iter().map(|v| sol(*v) as f64).collect::<Vec<f64>>();
        let (status, values) = if objective.as_constant().is_some() {
            match solver.satisfy(&mut brancher, &mut termination) {
                SatisfactionResult::Satisfiable(s) => {
                    let sol = s.solution();
                    ("Satisfiable", Some(read(&|v| sol.get_integer_value(v))))
                }
                SatisfactionResult::Unsatisfiable(_, _) => ("Unsatisfiable", None),
                SatisfactionResult::Unknown(_, _) => ("Unknown", None),
            }
        } else {
            let (_, oid) = problem.objective.clone().expect("an objective");
            let (terms, rhs) = linear(&objective, &vars, &oid)?;
            let reach: i64 = objective
                .lin
                .iter()
                .map(|(i, a)| (a.abs() * bounds[*i].0.abs().max(bounds[*i].1.abs())) as i64)
                .sum::<i64>()
                + rhs.unsigned_abs() as i64;
            let reach =
                i32::try_from(reach).map_err(|_| MathError::at("objective beyond the 32-bit integers", &oid))?;
            let o = solver.new_bounded_integer(-reach, reach);
            // o = Σ a_i x_i + c
            let mut with_o = terms;
            with_o.push(o.scaled(-1));
            let _ = solver.add_constraint(constraints::equals(with_o, rhs, tag)).post();
            let direction = match problem.objective.as_ref().map(|(s, _)| *s) {
                Some(Sense::Maximize) => OptimisationDirection::Maximise,
                _ => OptimisationDirection::Minimise,
            };
            let callback = |_: &Solver, _: SolutionReference, _: &_| {};
            match solver.optimise(
                &mut brancher,
                &mut termination,
                LinearSatUnsat::new(direction, o, callback),
            ) {
                OptimisationResult::Optimal(sol) => ("Optimal", Some(read(&|v| sol.get_integer_value(v)))),
                OptimisationResult::Satisfiable(sol) => ("Satisfiable", Some(read(&|v| sol.get_integer_value(v)))),
                OptimisationResult::Unsatisfiable => ("Unsatisfiable", None),
                OptimisationResult::Unknown => ("Unknown", None),
            }
        };
        match values {
            Some(x) => {
                let mut out = problem.outputs(&x, status)?;
                out.messages.push(format!("Pumpkin: {status}"));
                Ok(out)
            }
            None => {
                let mut out = Outputs {
                    status: Some(status.into()),
                    ..Default::default()
                };
                out.messages.push(format!("Pumpkin: {status}, no solution"));
                Ok(out)
            }
        }
    }
}
