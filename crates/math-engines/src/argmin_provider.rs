//! `MmsmArgmin` (T5.6): unconstrained nonlinear minimization of the model's objective. The cost is the objective's
//! DAG evaluated at the point; the gradient is exact, one forward pass with [`Dual`] numbers per variable (no
//! finite differences). The method of the model picks the solver: `MmsmQuasiNewton` (L-BFGS, BFGS or DFP by the
//! choice `ArgminQuasiNewton`), `MmsmGradientDescent` steepest descent, `MmsmConjugateGradient` nonlinear conjugate
//! gradient (Polak–Ribière+, Powell's restart `ArgminCgRestart`), each with the line search of the choice `ArgminLineSearch` (Moré–Thuente, Hager–Zhang,
//! Backtracking); `MmsmNelderMead` Nelder–Mead, `MmsmSimAnn` simulated annealing. Every gradient solver stops at the
//! gradient norm `ArgminTolGrad`.

use crate::eval::Dual;
use crate::model::ModelView;
use crate::problem::{Problem, Sense};
use crate::{Inputs, MathError, MathProvider, Outputs, Plan, PlanRequest, RunBudget, text};
use argmin::core::{
    CostFunction, Error, Executor, Gradient, IterState, KV, Problem as ArgminProblem, Solver, State, TerminationReason,
    TerminationStatus,
};
use argmin::solver::conjugategradient::NonlinearConjugateGradient;
use argmin::solver::conjugategradient::beta::PolakRibierePlus;
use argmin::solver::gradientdescent::SteepestDescent;
use argmin::solver::linesearch::condition::ArmijoCondition;
use argmin::solver::linesearch::{BacktrackingLineSearch, HagerZhangLineSearch, MoreThuenteLineSearch};
use argmin::solver::neldermead::NelderMead;
use argmin::solver::quasinewton::{BFGS, DFP, LBFGS};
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
            Some(
                "MmsmQuasiNewton" | "MmsmGradientDescent" | "MmsmConjugateGradient" | "MmsmNelderMead" | "MmsmSimAnn",
            ) => {}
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

/// The state of argmin's gradient solvers: the point and the gradient as vectors, `H` the inverse Hessian of BFGS and
/// DFP (`()` for the others).
type GradState<H> = IterState<Vec<f64>, Vec<f64>, (), H, (), f64>;

/// A gradient solver that also stops when the norm of the gradient falls to `tol` (`ArgminTolGrad`): steepest descent
/// and conjugate gradient have no such test of their own. Steepest descent does not keep the gradient of its new point
/// in the state (`measure`): it is computed here.
struct GradTol<S> {
    inner: S,
    tol: f64,
    measure: bool,
}

impl<O, S, H> Solver<O, GradState<H>> for GradTol<S>
where
    O: Gradient<Param = Vec<f64>, Gradient = Vec<f64>>,
    S: Solver<O, GradState<H>>,
{
    const NAME: &'static str = S::NAME;

    fn init(
        &mut self,
        problem: &mut ArgminProblem<O>,
        state: GradState<H>,
    ) -> Result<(GradState<H>, Option<KV>), Error> {
        self.inner.init(problem, state)
    }

    fn next_iter(
        &mut self,
        problem: &mut ArgminProblem<O>,
        state: GradState<H>,
    ) -> Result<(GradState<H>, Option<KV>), Error> {
        let (state, kv) = self.inner.next_iter(problem, state)?;
        match state.get_param() {
            Some(x) if self.measure => {
                let g = problem.gradient(x)?;
                Ok((state.gradient(g), kv))
            }
            _ => Ok((state, kv)),
        }
    }

    fn terminate(&mut self, state: &GradState<H>) -> TerminationStatus {
        if state
            .get_gradient()
            .is_some_and(|g| g.iter().map(|v| v * v).sum::<f64>().sqrt() <= self.tol)
        {
            return TerminationStatus::Terminated(TerminationReason::SolverConverged);
        }
        self.inner.terminate(state)
    }
}

/// Runs a gradient solver from `x0` (and the inverse Hessian `h0` of BFGS and DFP): the best point and the iterations.
fn run_gradient<S, H>(
    objective: Objective<'_, '_, '_>,
    solver: S,
    x0: Vec<f64>,
    h0: Option<H>,
    tol: f64,
    measure: bool,
    max_iters: u64,
    timeout: Duration,
) -> Result<(Option<Vec<f64>>, u64), Error>
where
    for<'p, 'v, 'a> S: Solver<Objective<'p, 'v, 'a>, GradState<H>>,
{
    let res = Executor::new(
        objective,
        GradTol {
            inner: solver,
            tol,
            measure,
        },
    )
    .configure(|s| {
        let s = s.param(x0).max_iters(max_iters);
        match h0 {
            Some(h) => s.inv_hessian(h),
            None => s,
        }
    })
    .timeout(timeout)
    .run()?;
    let it = res.state().get_iter();
    Ok((res.state.best_param.clone(), it))
}

/// Binds `$ls` to the line search of the choice `ArgminLineSearch` and evaluates `$body` with it.
macro_rules! with_line_search {
    ($choice:expr, $armijo:expr, $fail:expr, $ls:ident => $body:expr) => {
        match $choice {
            "AlsHagerZhang" => {
                let $ls = HagerZhangLineSearch::new();
                $body
            }
            "AlsBacktracking" => {
                let $ls = BacktrackingLineSearch::new(ArmijoCondition::new($armijo).map_err($fail)?);
                $body
            }
            _ => {
                let $ls = MoreThuenteLineSearch::new();
                $body
            }
        }
    };
}

impl Plan for ArgminPlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.engine_as_method("MmsmArgmin", "MmsmQuasiNewton");
        view.set_defaults(self.request.defaults.clone());
        view.set_choices(self.request.choices.clone());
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
        let line_search = view.choice_of("ArgminLineSearch").unwrap_or_default();
        let ls_name = match line_search.as_str() {
            "AlsHagerZhang" => "Hager-Zhang",
            "AlsBacktracking" => "backtracking",
            _ => "Moré-Thuente",
        };
        let armijo = problem.default("ArgminArmijo")?;
        let tol_grad = problem.default("ArgminTolGrad")?;
        let cg_restart = problem.default("ArgminCgRestart")?;
        let none = |what: &str| MathError::new(text!("${method} found no solution", method = what.to_string()));
        let (x, iterations, note) = match method.as_str() {
            "MmsmQuasiNewton" => {
                let update = view.choice_of("ArgminQuasiNewton").unwrap_or_default();
                let n = x0.len();
                let eye = (0..n)
                    .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect::<Vec<f64>>())
                    .collect::<Vec<_>>();
                let tol_cost = problem.default("ArgminTolCost")?;
                let (x, it, name) = with_line_search!(line_search.as_str(), armijo, fail, ls => match update.as_str() {
                    "AqnBfgs" => {
                        let solver = BFGS::new(ls)
                            .with_tolerance_grad(tol_grad)
                            .map_err(fail)?
                            .with_tolerance_cost(tol_cost)
                            .map_err(fail)?;
                        let (x, it) = run_gradient(objective, solver, x0, Some(eye), tol_grad, false, max_iters, timeout)
                            .map_err(fail)?;
                        (x, it, "BFGS")
                    }
                    "AqnDfp" => {
                        let solver = DFP::new(ls).with_tolerance_grad(tol_grad).map_err(fail)?;
                        let (x, it) = run_gradient(objective, solver, x0, Some(eye), tol_grad, false, max_iters, timeout)
                            .map_err(fail)?;
                        (x, it, "DFP")
                    }
                    _ => {
                        let solver = LBFGS::new(ls, problem.default("ArgminLbfgsMemory")? as usize)
                            .with_tolerance_grad(tol_grad)
                            .map_err(fail)?
                            .with_tolerance_cost(tol_cost)
                            .map_err(fail)?;
                        let (x, it) = run_gradient(objective, solver, x0, None::<()>, tol_grad, false, max_iters, timeout)
                            .map_err(fail)?;
                        (x, it, "L-BFGS")
                    }
                });
                (
                    x.ok_or_else(|| none(name))?,
                    it,
                    format!("{name}, {ls_name} line search, exact gradient (dual numbers)"),
                )
            }
            "MmsmGradientDescent" => {
                let (x, it) = with_line_search!(line_search.as_str(), armijo, fail, ls => run_gradient(
                    objective,
                    SteepestDescent::new(ls),
                    x0,
                    None::<()>,
                    tol_grad,
                    true,
                    max_iters,
                    timeout
                )
                .map_err(fail)?);
                (
                    x.ok_or_else(|| none("gradient descent"))?,
                    it,
                    format!("gradient descent, {ls_name} line search, exact gradient (dual numbers)"),
                )
            }
            "MmsmConjugateGradient" => {
                let (x, it) = with_line_search!(line_search.as_str(), armijo, fail, ls => run_gradient(
                    objective,
                    NonlinearConjugateGradient::new(ls, PolakRibierePlus::new())
                        .restart_orthogonality(cg_restart),
                    x0,
                    None::<()>,
                    tol_grad,
                    false,
                    max_iters,
                    timeout
                )
                .map_err(fail)?);
                (
                    x.ok_or_else(|| none("conjugate gradient"))?,
                    it,
                    format!(
                        "conjugate gradient (Polak-Ribière+), {ls_name} line search, exact gradient (dual numbers)"
                    ),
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
                    "Nelder-Mead".to_string(),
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
                    "simulated annealing".to_string(),
                )
            }
        };
        let mut out = problem.outputs(&x, "Solved")?;
        out.messages.push(format!("argmin: {note}, {iterations} iterations"));
        Ok(out)
    }
}
