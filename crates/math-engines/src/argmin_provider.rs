//! `MmsmArgmin` (T5.6): unconstrained nonlinear minimization of the model's objective. The cost is the objective's
//! DAG evaluated at the point; the gradient is exact, one forward pass with [`Dual`] numbers per variable (no
//! finite differences). The method of the model picks the solver: `MmsmQuasiNewton` L-BFGS with a Moré–Thuente
//! line search, `MmsmNelderMead` Nelder–Mead, `MmsmSimAnn` simulated annealing.

use crate::eval::Dual;
use crate::model::ModelView;
use crate::problem::{Problem, Sense};
use crate::{Inputs, MathError, MathProvider, Outputs, Plan, PlanRequest, RunBudget, text};
use argmin::core::{CostFunction, Error, Executor, Gradient, State};
use argmin::solver::linesearch::MoreThuenteLineSearch;
use argmin::solver::neldermead::NelderMead;
use argmin::solver::quasinewton::LBFGS;
use argmin::solver::simulatedannealing::{Anneal, SimulatedAnnealing};
use math_ir::MathIr;
use rand::{Rng, SeedableRng};
use std::sync::Mutex;
use std::time::Duration;

pub struct ArgminProvider;

impl MathProvider for ArgminProvider {
    fn engine(&self) -> &'static str {
        "MmsmArgmin"
    }

    fn version(&self) -> &'static str {
        "argmin 0.10"
    }

    fn capabilities(&self) -> &[&'static str] {
        &[
            "TtMinimize",
            "TtMaximize",
            "TtTensorAdd",
            "TtTensorSub",
            "TtTensorMul",
            "TtTensorDiv",
            "TtTensorNeg",
            "TtTensorPow",
            "TtTensorSqrt",
            "TtTensorExp",
            "TtTensorLog",
            "TtTensorCos",
            "TtTensorSin",
            "TtTensorTanh",
            "TtTensorAbs",
            "TtTensorSum",
            "TtVectorDot",
            "TtTensorElement",
            "TtMatrixProduct",
            "TtNorm",
        ]
    }

    fn compile(&self, ir: &MathIr, plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError> {
        let mut view = ModelView::new(ir, plan.model_id.as_deref())?;
        view.engine_as_method("MmsmArgmin", "MmsmQuasiNewton");
        crate::require_capabilities(&view, self)?;
        match view.method.as_deref() {
            Some("MmsmQuasiNewton" | "MmsmNelderMead" | "MmsmSimAnn") => {}
            other => {
                return Err(MathError::at(
                    text!(
                        "argmin has no solver for the method ${method}",
                        method = format!("{other:?}")
                    ),
                    &view.model_id,
                ));
            }
        }
        Ok(Box::new(ArgminPlan {
            ir: ir.clone(),
            request: plan.clone(),
        }))
    }
}

struct ArgminPlan {
    ir: MathIr,
    request: PlanRequest,
}

/// The objective of a problem as argmin sees it: always minimized.
struct Objective<'p, 'v, 'a> {
    problem: &'p Problem<'v, 'a>,
    sign: f64,
    rng: Mutex<rand::rngs::StdRng>,
    step: f64,
}

impl CostFunction for Objective<'_, '_, '_> {
    type Param = Vec<f64>;
    type Output = f64;
    fn cost(&self, x: &Self::Param) -> Result<f64, Error> {
        let mut ev = self.problem.eval_at::<f64>(x);
        let f = self.problem.objective_at(&mut ev).map_err(|e| Error::msg(e.message))?;
        Ok(self.sign * f)
    }
}

impl Gradient for Objective<'_, '_, '_> {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Self::Param) -> Result<Vec<f64>, Error> {
        let mut g = Vec::with_capacity(x.len());
        for i in 0..x.len() {
            let xd: Vec<Dual> = x
                .iter()
                .enumerate()
                .map(|(k, v)| Dual {
                    v: *v,
                    d: if k == i { 1.0 } else { 0.0 },
                })
                .collect();
            let mut ev = self.problem.eval_at::<Dual>(&xd);
            let f = self.problem.objective_at(&mut ev).map_err(|e| Error::msg(e.message))?;
            g.push(self.sign * f.d);
        }
        Ok(g)
    }
}

impl Anneal for Objective<'_, '_, '_> {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Float = f64;
    fn anneal(&self, x: &Vec<f64>, extent: f64) -> Result<Vec<f64>, Error> {
        let mut rng = self.rng.lock().map_err(|e| Error::msg(e.to_string()))?;
        let mut next = x.clone();
        let k = rng.gen_range(0..x.len());
        let (lo, hi) = self.problem.bounds[k];
        next[k] = (next[k] + rng.gen_range(-1.0..1.0) * self.step * extent).clamp(lo, hi);
        Ok(next)
    }
}

impl Plan for ArgminPlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.engine_as_method("MmsmArgmin", "MmsmQuasiNewton");
        view.set_defaults(self.request.defaults.clone());
        view.bind_inputs(inputs)?;
        let problem = Problem::new(&view)?;
        if let Some(c) = problem.constraints.first() {
            return Err(MathError::at(
                "argmin solves problems without constraints: use MmsmInteriorPoint (Clarabel) for a constrained problem",
                c,
            ));
        }
        let method = view.method.clone().unwrap_or_default();
        if method != "MmsmSimAnn"
            && let Some(k) = problem
                .bounds
                .iter()
                .position(|(lo, hi)| lo.is_finite() || hi.is_finite())
        {
            let u = problem
                .unknowns
                .iter()
                .rev()
                .find(|u| u.offset <= k)
                .expect("an unknown");
            return Err(MathError::at(
                text!(
                    "`${name}` has a bounded domain: ${method} takes no bounds (use MmsmSimAnn or MmsmInteriorPoint)",
                    name = u.name,
                    method
                ),
                &u.record,
            ));
        }
        let sign = match problem.objective.as_ref().map(|(s, _)| *s) {
            Some(Sense::Maximize) => -1.0,
            _ => 1.0,
        };
        let seed = view.default_of("EngineSeed").unwrap_or_default() as u64;
        let objective = Objective {
            problem: &problem,
            sign,
            rng: Mutex::new(rand::rngs::StdRng::seed_from_u64(seed)),
            step: problem.default("ArgminAnnealStep")?,
        };
        let x0 = problem.start();
        let max_iters = problem.default("ArgminMaxIters")? as u64;
        let timeout = Duration::from_secs(budget.max_run_seconds);
        let fail = |e: Error| MathError::new(format!("argmin ({method}): {e}"));
        let (x, iterations, note) = match method.as_str() {
            "MmsmQuasiNewton" => {
                let solver = LBFGS::new(
                    MoreThuenteLineSearch::new(),
                    problem.default("ArgminLbfgsMemory")? as usize,
                )
                .with_tolerance_grad(problem.default("ArgminTolGrad")?)
                .map_err(fail)?
                .with_tolerance_cost(problem.default("ArgminTolCost")?)
                .map_err(fail)?;
                let res = Executor::new(objective, solver)
                    .configure(|s| s.param(x0).max_iters(max_iters))
                    .timeout(timeout)
                    .run()
                    .map_err(fail)?;
                let it = res.state().get_iter();
                (
                    res.state
                        .best_param
                        .clone()
                        .ok_or_else(|| MathError::new(text!("${method} found no solution", method = "L-BFGS")))?,
                    it,
                    "L-BFGS, exact gradient (dual numbers)",
                )
            }
            "MmsmNelderMead" => {
                let step = problem.default("ArgminSimplexStep")?;
                let mut simplex = vec![x0.clone()];
                for i in 0..x0.len() {
                    let mut v = x0.clone();
                    v[i] += step;
                    simplex.push(v);
                }
                let solver = NelderMead::new(simplex)
                    .with_sd_tolerance(problem.default("ArgminSimplexTol")?)
                    .map_err(fail)?;
                let res = Executor::new(objective, solver)
                    .configure(|s| s.max_iters(max_iters))
                    .timeout(timeout)
                    .run()
                    .map_err(fail)?;
                let it = res.state().get_iter();
                (
                    res.state
                        .best_param
                        .clone()
                        .ok_or_else(|| MathError::new(text!("${method} found no solution", method = "Nelder-Mead")))?,
                    it,
                    "Nelder-Mead",
                )
            }
            _ => {
                let rng = rand::rngs::StdRng::seed_from_u64(seed);
                let solver =
                    SimulatedAnnealing::new_with_rng(problem.default("ArgminAnnealTemp")?, rng).map_err(fail)?;
                let res = Executor::new(objective, solver)
                    .configure(|s| s.param(x0).max_iters(max_iters))
                    .timeout(timeout)
                    .run()
                    .map_err(fail)?;
                let it = res.state().get_iter();
                (
                    res.state.best_param.clone().ok_or_else(|| {
                        MathError::new(text!("${method} found no solution", method = "simulated annealing"))
                    })?,
                    it,
                    "simulated annealing",
                )
            }
        };
        let mut out = problem.outputs(&x, "Solved")?;
        out.messages.push(format!("argmin: {note}, {iterations} iterations"));
        Ok(out)
    }
}
