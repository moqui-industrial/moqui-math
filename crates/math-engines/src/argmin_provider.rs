//! `MmsmArgmin` (T5.6): unconstrained nonlinear minimization of the model's objective. The cost is the objective's
//! DAG evaluated at the point; the gradient is exact, one forward pass with [`Dual`] numbers per variable (no
//! finite differences). The method of the model picks the solver: `MmsmQuasiNewton` (L-BFGS, BFGS or DFP by the
//! choice `ArgminQuasiNewton`), `MmsmGradientDescent` steepest descent, `MmsmConjugateGradient` nonlinear conjugate
//! gradient (Polak–Ribière+, Powell's restart `ArgminCgRestart`), each with the line search of the choice `ArgminLineSearch` (Moré–Thuente, Hager–Zhang,
//! Backtracking); `MmsmNelderMead` Nelder–Mead, `MmsmSimAnn` simulated annealing. Every gradient solver stops at the
//! gradient norm `ArgminTolGrad`.

use crate::eval::{Dual, HyperDual};
use crate::model::{ModelView, Operand, OperandRef};
use crate::problem::{Problem, Sense};
use crate::{Inputs, MathError, MathProvider, Outputs, Plan, PlanRequest, RunBudget, text};
use argmin::core::{
    CostFunction, Error, Executor, Gradient, Hessian, IterState, Jacobian, KV, Operator, Problem as ArgminProblem,
    Solver, State, TerminationReason, TerminationStatus,
};
use argmin::solver::brent::BrentOpt;
use argmin::solver::conjugategradient::NonlinearConjugateGradient;
use argmin::solver::conjugategradient::beta::PolakRibierePlus;
use argmin::solver::gaussnewton::GaussNewton;
use argmin::solver::gradientdescent::SteepestDescent;
use argmin::solver::linesearch::condition::ArmijoCondition;
use argmin::solver::linesearch::{BacktrackingLineSearch, HagerZhangLineSearch, MoreThuenteLineSearch};
use argmin::solver::neldermead::NelderMead;
use argmin::solver::newton::Newton;
use argmin::solver::particleswarm::ParticleSwarm;
use argmin::solver::quasinewton::{BFGS, DFP, LBFGS, SR1TrustRegion};
use argmin::solver::simulatedannealing::{Anneal, SimulatedAnnealing};
use argmin::solver::trustregion::{Dogleg, Steihaug, TrustRegion};
use argmin_math::{ArgminAdd, ArgminDot, ArgminInv, ArgminMul, ArgminTranspose};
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
            "TtTensorConcat",
            "TtTensorTan",
            "TtTensorSinh",
            "TtTensorCosh",
            "TtTensorAcos",
            "TtTensorAsin",
            "TtTensorAtan",
            "TtTensorAcosh",
            "TtTensorAsinh",
            "TtTensorAtanh",
            "TtTensorErf",
            "TtTensorExpm1",
            "TtTensorLog1p",
            "TtTensorLog2",
            "TtTensorLog10",
            "TtTensorCeil",
            "TtTensorFloor",
            "TtTensorTrunc",
            "TtTensorRound",
            "TtTensorSign",
            "TtTensorReciprocal",
            "TtTensorRsqrt",
            "TtTensorClamp",
            "TtTensorHardTanh",
            "TtTensorElu",
            "TtTensorLeakyReLu",
            "TtTensorAtan2",
            "TtTensorFmod",
            "TtTensorRemainder",
            "TtTensorMaximum",
            "TtTensorMinimum",
            "TtTensorEq",
            "TtTensorNe",
            "TtTensorLt",
            "TtTensorLe",
            "TtTensorGt",
            "TtTensorGe",
            "TtTensorLogicalAnd",
            "TtTensorLogicalOr",
            "TtTensorLogicalNot",
            "TtTensorLogicalXor",
            "TtTensorBitwiseAnd",
            "TtTensorBitwiseOr",
            "TtTensorBitwiseXor",
            "TtTensorBitwiseNot",
            "TtTensorWhere",
            "TtTensorIsNan",
            "TtTensorIsInf",
            "TtTensorIndicator",
            // phase 3, 2-bis c: reductions and sorting (Language.md 8.4)
            "TtTensorMax",
            "TtTensorMin",
            "TtTensorMean",
            "TtWeightedMean",
            "TtWeightedVar",
            "TtTensorQuantile",
            "TtTensorMoment",
            "TtCovariance",
            "TtCorrelation",
            "TtHistogram",
            "TtTensorWindows",
            #[cfg(feature = "signal")]
            "TtConvolution",
            #[cfg(feature = "signal")]
            "TtAutocorrelation",
            #[cfg(feature = "probability")]
            "TtProbabilityDensity",
            #[cfg(feature = "probability")]
            "TtCumulativeProbability",
            #[cfg(feature = "probability")]
            "TtInverseProbability",
            #[cfg(feature = "probability")]
            "TtRandom",
            #[cfg(feature = "probability")]
            "TtGumbelSoftmax",
            "TtTensorProd",
            "TtTensorVar",
            "TtTensorArgMax",
            "TtTensorArgMin",
            "TtTensorAny",
            "TtTensorCumSum",
            "TtTensorSqueeze",
            "TtTensorUnsqueeze",
            "TtTensorPermute",
            "TtTupleSelect",
            "TtTupleSum",
            "TtFunctionValue",
            "TtDerivative",
            "TtTensorReLu",
            "TtTensorGelu",
            "TtTensorSilu",
            "TtTensorSelu",
            "TtTensorMish",
            "TtTensorHardSigmoid",
            "TtTensorPRelu",
            "TtTensorSwiGlu",
            "TtTensorLogSumExp",
            "TtTensorArgSort",
            "TtTensorStack",
            "TtTensorRoll",
            "TtTensorOneHot",
            "TtLossNll",
            "TtLossHuber",
            "TtTensorFull",
            "TtTensorArange",
            "TtTensorMeshgrid",
            "TtTensorToDtype",
            "TtTensorSigmoid",
            "TtGradient",
            "TtJacobian",
            "TtHessian",
            "TtJvp",
            "TtVjp",
            "TtIntegral",
            "TtRangeSum",
            "TtRangeProd",
            "TtMatrixDeterminant",
            "TtMatrixTrace",
            "TtMatrixIdentity",
            "TtVectorCross",
            "TtFactorial",
            "TtTensorExpand",
            "TtTensorRepeat",
            "TtTensorFlip",
            "TtTensorPad",
            "TtTensorReflectionPad",
            "TtTensorReplicationPad",
            "TtTensorCircularPad",
            "TtTensorGather",
            "TtTensorIndexSelect",
            "TtTensorScatter",
            "TtTensorScatterAdd",
            "TtTensorScatterReduce",
            "TtTensorIndexAdd",
            "TtTensorIndexCopy",
            "TtTensorIndexFill",
            "TtTensorIndexPut",
            "TtTensorSelectScatter",
            "TtTensorSliceScatter",
            "TtTensorDiagonalScatter",
            "TtTensorNonzero",
            "TtConv1d",
            "TtConv2d",
            "TtConv3d",
            "TtConvTranspose1d",
            "TtConvTranspose2d",
            "TtConvTranspose3d",
            "TtLstm",
            "TtGru",
            "TtGatedDeltaNet",
            "TtMaxPool1d",
            "TtMaxPool2d",
            "TtMaxPool3d",
            "TtAvgPool1d",
            "TtAvgPool2d",
            "TtAvgPool3d",
            "TtAdaptiveAvgPool1d",
            "TtAdaptiveAvgPool2d",
            "TtAdaptiveAvgPool3d",
            "TtAdaptiveMaxPool1d",
            "TtAdaptiveMaxPool2d",
            "TtAdaptiveMaxPool3d",
            "TtBatchNorm",
            "TtGroupNorm",
            "TtInstanceNorm",
            "TtUpsample",
            "TtGridSample",
            "TtUnfold",
            "TtFold",
            "TtEmbeddingBag",
            "TtCdist",
            "TtPdist",
            "TtSampledValue",
            "TtSampledIntegral",
            "TtSampledDerivative",
            "TtSampledSmooth",
            "TtTensorSort",
            "TtTensorTopK",
            "TtTensorLogSoftmax",
            "TtLossMse",
            "TtLossL1",
            "TtLossBceWithLogits",
            "TtLossCrossEntropy",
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
                "MmsmQuasiNewton"
                | "MmsmGradientDescent"
                | "MmsmConjugateGradient"
                | "MmsmNewton"
                | "MmsmTrustRegion"
                | "MmsmGaussNewton"
                | "MmsmParticleSwarm"
                | "MmsmBrent"
                | "MmsmNelderMead"
                | "MmsmSimAnn",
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
    /// The run's budget: a run stopped stops at the next evaluation (R041).
    budget: &'p RunBudget,
    sign: f64,
    rng: Mutex<rand::rngs::StdRng>,
    step: f64,
    /// The last error of the model: L-BFGS ends on one of its line search with only its text.
    failed: &'p Mutex<Option<MathError>>,
    /// Why the solver stopped, as the status of the run.
    stopped: &'p Mutex<&'static str>,
}

/// The status of a run from what stopped its solver. A method that always makes all its moves (`whole`: annealing, a
/// swarm) has no test of convergence, and their end is its end.
fn status_of(end: &TerminationStatus, whole: bool) -> &'static str {
    match end {
        TerminationStatus::Terminated(TerminationReason::MaxItersReached) if !whole => "IterationLimit",
        TerminationStatus::Terminated(TerminationReason::Timeout) => "TimeLimit",
        TerminationStatus::Terminated(TerminationReason::SolverExit(_) | TerminationReason::Interrupt) => "Stalled",
        _ => "Solved",
    }
}

impl Objective<'_, '_, '_> {
    fn refused(&self, e: MathError) -> Error {
        if let Ok(mut last) = self.failed.lock() {
            *last = Some(e.clone());
        }
        Error::new(e)
    }
}

impl CostFunction for Objective<'_, '_, '_> {
    type Param = Vec<f64>;
    type Output = f64;
    fn cost(&self, x: &Self::Param) -> Result<f64, Error> {
        self.budget.check().map_err(|e| self.refused(e))?;
        let mut ev = self.problem.eval_at::<f64>(x);
        let f = self.problem.objective_at(&mut ev).map_err(|e| self.refused(e))?;
        Ok(self.sign * f)
    }
}

impl Gradient for Objective<'_, '_, '_> {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Self::Param) -> Result<Vec<f64>, Error> {
        self.budget.check().map_err(|e| self.refused(e))?;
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
            let f = self.problem.objective_at(&mut ev).map_err(|e| self.refused(e))?;
            g.push(self.sign * f.d);
        }
        Ok(g)
    }
}

/// The Hessian as a row-major matrix, with the operations argmin's Newton, trust-region and SR1 solvers ask of it that
/// argmin-math's `vec` backend lacks (the inverse above all: Gauss–Jordan with partial pivoting).
#[derive(Debug, Clone)]
struct Mat(Vec<Vec<f64>>);

impl ArgminInv<Mat> for Mat {
    fn inv(&self) -> Result<Mat, Error> {
        let n = self.0.len();
        let mut a: Vec<Vec<f64>> = self
            .0
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut r = row.clone();
                r.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
                r
            })
            .collect();
        for c in 0..n {
            let p = (c..n)
                .max_by(|x, y| a[*x][c].abs().total_cmp(&a[*y][c].abs()))
                .unwrap_or(c);
            if a[p][c] == 0.0 || !a[p][c].is_finite() {
                return Err(Error::msg("the Hessian is singular"));
            }
            a.swap(c, p);
            let d = a[c][c];
            for v in a[c].iter_mut() {
                *v /= d;
            }
            for r in 0..n {
                if r != c {
                    let f = a[r][c];
                    if f != 0.0 {
                        for k in 0..2 * n {
                            a[r][k] -= f * a[c][k];
                        }
                    }
                }
            }
        }
        Ok(Mat(a.into_iter().map(|r| r[n..].to_vec()).collect()))
    }
}

impl ArgminDot<Vec<f64>, Vec<f64>> for Mat {
    fn dot(&self, v: &Vec<f64>) -> Vec<f64> {
        self.0
            .iter()
            .map(|r| r.iter().zip(v).map(|(a, b)| a * b).sum())
            .collect()
    }
}

/// The outer product u vᵀ (SR1's update).
impl ArgminDot<Vec<f64>, Mat> for Vec<f64> {
    fn dot(&self, v: &Vec<f64>) -> Mat {
        Mat(self.iter().map(|a| v.iter().map(|b| a * b).collect()).collect())
    }
}

impl ArgminTranspose<Mat> for Mat {
    fn t(self) -> Mat {
        let (m, n) = (self.0.len(), self.0.first().map_or(0, Vec::len));
        Mat((0..n).map(|j| (0..m).map(|i| self.0[i][j]).collect()).collect())
    }
}

/// The product of two matrices (Gauss–Newton's Jᵀ J).
impl ArgminDot<Mat, Mat> for Mat {
    fn dot(&self, o: &Mat) -> Mat {
        let n = o.0.first().map_or(0, Vec::len);
        Mat(self
            .0
            .iter()
            .map(|r| {
                (0..n)
                    .map(|j| r.iter().zip(&o.0).map(|(a, row)| a * row[j]).sum())
                    .collect()
            })
            .collect())
    }
}

impl ArgminAdd<Mat, Mat> for Mat {
    fn add(&self, o: &Mat) -> Mat {
        Mat(self
            .0
            .iter()
            .zip(&o.0)
            .map(|(r, s)| r.iter().zip(s).map(|(a, b)| a + b).collect())
            .collect())
    }
}

impl ArgminMul<f64, Mat> for Mat {
    fn mul(&self, k: &f64) -> Mat {
        Mat(self.0.iter().map(|r| r.iter().map(|a| a * k).collect()).collect())
    }
}

impl Hessian for Objective<'_, '_, '_> {
    type Param = Vec<f64>;
    type Hessian = Mat;
    /// Exact: one walk with hyper-dual numbers per pair i ≤ j.
    fn hessian(&self, x: &Self::Param) -> Result<Mat, Error> {
        let n = x.len();
        let mut h = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in i..n {
                let xd: Vec<HyperDual> = x
                    .iter()
                    .enumerate()
                    .map(|(k, v)| HyperDual {
                        v: *v,
                        a: if k == i { 1.0 } else { 0.0 },
                        b: if k == j { 1.0 } else { 0.0 },
                        ab: 0.0,
                    })
                    .collect();
                let mut ev = self.problem.eval_at::<HyperDual>(&xd);
                let f = self.problem.objective_at(&mut ev).map_err(Error::new)?;
                h[i][j] = self.sign * f.ab;
                h[j][i] = h[i][j];
            }
        }
        Ok(Mat(h))
    }
}

/// The residuals E of an objective `min ‖E‖²` (Language.md 8.5), for Gauss–Newton: the vector and its Jacobian, one
/// walk with dual numbers per unknown.
struct Residuals<'p, 'v, 'a> {
    problem: &'p Problem<'v, 'a>,
    e: OperandRef,
}

impl Operator for Residuals<'_, '_, '_> {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    fn apply(&self, x: &Self::Param) -> Result<Vec<f64>, Error> {
        let mut ev = self.problem.eval_at::<f64>(x);
        Ok(ev.operand(&self.e).map_err(Error::new)?.data)
    }
}

impl Jacobian for Residuals<'_, '_, '_> {
    type Param = Vec<f64>;
    type Jacobian = Mat;
    fn jacobian(&self, x: &Self::Param) -> Result<Mat, Error> {
        let mut columns = Vec::with_capacity(x.len());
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
            let r = ev.operand(&self.e).map_err(Error::new)?;
            columns.push(r.data.iter().map(|q| q.d).collect::<Vec<f64>>());
        }
        let m = columns.first().map_or(0, Vec::len);
        Ok(Mat((0..m).map(|i| columns.iter().map(|c| c[i]).collect()).collect()))
    }
}

/// The residuals of a `min ‖E‖²` objective, `None` for another objective.
fn residuals_of(problem: &Problem<'_, '_>) -> Option<OperandRef> {
    let (sense, id) = problem.objective.as_ref()?;
    if *sense != Sense::Minimize {
        return None;
    }
    let view = problem.view;
    let tr = |o: &OperandRef| match &o.operand {
        Operand::Transformation(t) => view
            .transformation(t)
            .and_then(|a| a.get("transformationTypeEnumId"))
            .map(|ty| (ty.clone(), t.clone())),
        _ => None,
    };
    let role = |t: &str, r: &str| view.operands(t).iter().find(|o| o.role == r).cloned();
    let (ty, pow) = tr(&role(id, "TotSingle")?)?;
    if ty != "TtTensorPow" {
        return None;
    }
    // `E²` and `E^{2}`: base `TotSingle`, exponent `TotParameter` (Language.md 8.4)
    let exponent = role(&pow, "TotParameter")?;
    let mut ev = problem.eval_at::<f64>(&vec![0.0; problem.n]);
    if ev.operand(&exponent).ok()?.data != [2.0] {
        return None;
    }
    let (ty, norm) = tr(&role(&pow, "TotSingle")?)?;
    let order = view.operands(&norm).iter().find_map(|o| match &o.operand {
        Operand::Enum(e) => Some(e.clone()),
        _ => None,
    });
    (ty == "TtNorm"
        && matches!(
            order.as_deref(),
            None | Some("NoVec2" | "NoVecDefault" | "NoMatFrobenius")
        ))
    .then(|| role(&norm, "TotSingle"))
    .flatten()
}

/// The objective of a model of one scalar unknown as a function of a number, for Brent.
struct OfOne<'o, 'p, 'v, 'a>(&'o Objective<'p, 'v, 'a>);

impl CostFunction for OfOne<'_, '_, '_, '_> {
    type Param = f64;
    type Output = f64;
    fn cost(&self, x: &f64) -> Result<f64, Error> {
        self.0.cost(&vec![*x])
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

/// What a solver starts from besides the point: the inverse Hessian of BFGS and DFP, the Hessian of SR1.
enum Start<H> {
    Point,
    InvHessian(H),
    Hessian(H),
}

/// Runs a gradient solver from `x0` and `start`: the best point and the iterations.
fn run_gradient<S, H>(
    objective: Objective<'_, '_, '_>,
    solver: S,
    x0: Vec<f64>,
    start: Start<H>,
    tol: f64,
    measure: bool,
    max_iters: u64,
    timeout: Duration,
) -> Result<(Option<Vec<f64>>, u64), Error>
where
    for<'p, 'v, 'a> S: Solver<Objective<'p, 'v, 'a>, GradState<H>>,
{
    let (failed, stopped) = (objective.failed, objective.stopped);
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
        match start {
            Start::Point => s,
            Start::InvHessian(h) => s.inv_hessian(h),
            Start::Hessian(h) => s.hessian(h),
        }
    })
    .timeout(timeout)
    .run()?;
    if let TerminationStatus::Terminated(TerminationReason::SolverExit(_)) = res.state().get_termination_status()
        && let Some(e) = failed.lock().ok().and_then(|mut last| last.take())
    {
        return Err(Error::new(e));
    }
    if let Ok(mut status) = stopped.lock() {
        *status = status_of(res.state().get_termination_status(), false);
    }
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

/// Binds `$tr` to the trust-region step of the choice `ArgminTrustRegionStep` and evaluates `$body` with it; Steihaug
/// solves its subproblem to the gradient tolerance `$tol`.
macro_rules! with_trust_step {
    ($choice:expr, $tol:expr, $fail:expr, $tr:ident => $body:expr) => {
        match $choice {
            "AtrDogleg" => {
                let $tr = Dogleg::new();
                $body
            }
            _ => {
                // the subproblem gives a zero step once the gradient is below its epsilon: the run's tolerance
                let $tr = Steihaug::new().with_epsilon($tol).map_err($fail)?;
                $body
            }
        }
    };
}

impl Plan for ArgminPlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.engine_as_method("MmsmArgmin", "MmsmQuasiNewton");
        view.set_request(&self.request);
        view.bind_inputs(inputs)?;
        let problem = Problem::new(&view)?;
        if let Some(c) = problem.constraints.first() {
            return Err(MathError::at(
                "argmin solves problems without constraints: use MmsmInteriorPoint (Clarabel) for a constrained problem",
                c,
            ));
        }
        let method = view.method.clone().unwrap_or_default();
        let boxed = matches!(method.as_str(), "MmsmParticleSwarm" | "MmsmBrent");
        let unknown_at = |k: usize| {
            problem
                .unknowns
                .iter()
                .rev()
                .find(|u| u.offset <= k)
                .expect("an unknown")
        };
        if boxed
            && let Some(k) = problem
                .bounds
                .iter()
                .position(|(lo, hi)| !(lo.is_finite() && hi.is_finite()))
        {
            let u = unknown_at(k);
            return Err(MathError::at(
                text!(
                    "`${name}` needs a finite lower and upper bound: ${method} searches the box of the domains, `${name} ∈ [a, b]`",
                    name = u.name,
                    method
                ),
                &u.record,
            ));
        }
        if method == "MmsmBrent" && problem.n != 1 {
            return Err(MathError::at(
                text!(
                    "MmsmBrent takes one scalar unknown: the model has ${count} values to find",
                    count = problem.n
                ),
                &view.model_id,
            ));
        }
        if method != "MmsmSimAnn"
            && !boxed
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
                    "`${name}` has a bounded domain: ${method} takes no bounds (use MmsmSimAnn, MmsmParticleSwarm or MmsmInteriorPoint)",
                    name = u.name,
                    method
                ),
                &u.record,
            ));
        }
        let sign = match problem.objective.as_ref() {
            Some((Sense::Maximize, _)) => -1.0,
            Some((Sense::Find, id)) => {
                return Err(MathError::coded(
                    "E013",
                    text!("argmin minimizes a function, and `find` has none: solve it with a method for relations, as InteriorPoint or ConstraintProgramming (Language.md 8.5)"),
                    id,
                ));
            }
            _ => 1.0,
        };
        let seed = view.default_of("EngineSeed").unwrap_or_default() as u64;
        let failed = Mutex::new(None);
        let stopped = Mutex::new("Solved");
        let status = || stopped.lock().map_or("Solved", |s| *s);
        let ended = |end: &TerminationStatus, whole: bool| {
            if let Ok(mut s) = stopped.lock() {
                *s = status_of(end, whole);
            }
        };
        let objective = Objective {
            failed: &failed,
            stopped: &stopped,
            problem: &problem,
            budget,
            sign,
            rng: Mutex::new(rand::rngs::StdRng::seed_from_u64(seed)),
            step: problem.default("ArgminAnnealStep")?,
        };
        let x0 = problem.start()?;
        let max_iters = problem.default("ArgminMaxIters")? as u64;
        let timeout = Duration::from_secs(budget.max_run_seconds);
        // an error of the model keeps its code and its record
        let fail = |e: Error| {
            e.downcast::<MathError>()
                .unwrap_or_else(|e| MathError::new(format!("argmin ({method}): {e}")))
        };
        let line_search = view.choice_of("ArgminLineSearch").unwrap_or_default();
        let ls_name = match line_search.as_str() {
            "AlsHagerZhang" => "Hager-Zhang",
            "AlsBacktracking" => "backtracking",
            _ => "Moré-Thuente",
        };
        let armijo = problem.default("ArgminArmijo")?;
        let tol_grad = problem.default("ArgminTolGrad")?;
        let cg_restart = problem.default("ArgminCgRestart")?;
        let trust_step = view.choice_of("ArgminTrustRegionStep").unwrap_or_default();
        let tr_name = if trust_step == "AtrDogleg" {
            "dogleg"
        } else {
            "Steihaug"
        };
        let radius = problem.default("ArgminTrustRadius")?;
        let none = |what: &str| MathError::new(text!("${method} found no solution", method = what.to_string()));
        let (x, iterations, note) = match method.as_str() {
            "MmsmQuasiNewton" => {
                let update = view.choice_of("ArgminQuasiNewton").unwrap_or_default();
                let n = x0.len();
                let eye = (0..n)
                    .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect::<Vec<f64>>())
                    .collect::<Vec<_>>();
                let tol_cost = problem.default("ArgminTolCost")?;
                if update == "AqnSr1" {
                    let (x, it) = with_trust_step!(trust_step.as_str(), tol_grad, fail, tr => run_gradient(
                        objective,
                        SR1TrustRegion::new(tr)
                            .with_radius(radius)
                            .with_tolerance_grad(tol_grad)
                            .map_err(fail)?,
                        x0,
                        Start::Hessian(Mat(eye)),
                        tol_grad,
                        false,
                        max_iters,
                        timeout
                    )
                    .map_err(fail)?);
                    let x = x.ok_or_else(|| none("SR1"))?;
                    let note = format!("SR1 in a trust region, {tr_name} step, exact gradient (dual numbers)");
                    let mut out = problem.outputs_with(&x, status(), &self.request.outputs)?;
                    out.messages.push(format!("argmin: {note}, {it} iterations"));
                    out.messages.extend(view.draws_note());
                    return Ok(out);
                }
                let (x, it, name) = with_line_search!(line_search.as_str(), armijo, fail, ls => match update.as_str() {
                    "AqnBfgs" => {
                        let solver = BFGS::new(ls)
                            .with_tolerance_grad(tol_grad)
                            .map_err(fail)?
                            .with_tolerance_cost(tol_cost)
                            .map_err(fail)?;
                        let (x, it) = run_gradient(objective, solver, x0, Start::InvHessian(eye.clone()), tol_grad, false, max_iters, timeout)
                            .map_err(fail)?;
                        (x, it, "BFGS")
                    }
                    "AqnDfp" => {
                        let solver = DFP::new(ls).with_tolerance_grad(tol_grad).map_err(fail)?;
                        let (x, it) = run_gradient(objective, solver, x0, Start::InvHessian(eye.clone()), tol_grad, false, max_iters, timeout)
                            .map_err(fail)?;
                        (x, it, "DFP")
                    }
                    _ => {
                        let solver = LBFGS::new(ls, problem.default("ArgminLbfgsMemory")? as usize)
                            .with_tolerance_grad(tol_grad)
                            .map_err(fail)?
                            .with_tolerance_cost(tol_cost)
                            .map_err(fail)?;
                        let (x, it) = run_gradient(objective, solver, x0, Start::<()>::Point, tol_grad, false, max_iters, timeout)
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
                    Start::<()>::Point,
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
                    Start::<()>::Point,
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
            "MmsmNewton" => {
                let (x, it) = run_gradient(
                    objective,
                    Newton::new(),
                    x0,
                    Start::<Mat>::Point,
                    tol_grad,
                    true,
                    max_iters,
                    timeout,
                )
                .map_err(fail)?;
                (
                    x.ok_or_else(|| none("Newton"))?,
                    it,
                    "Newton, exact gradient and Hessian (dual and hyper-dual numbers)".to_string(),
                )
            }
            "MmsmTrustRegion" => {
                let radius_max = problem.default("ArgminTrustRadiusMax")?;
                let (x, it) = with_trust_step!(trust_step.as_str(), tol_grad, fail, tr => run_gradient(
                    objective,
                    TrustRegion::new(tr)
                        .with_radius(radius)
                        .map_err(fail)?
                        .with_max_radius(radius_max)
                        .map_err(fail)?,
                    x0,
                    Start::<Mat>::Point,
                    tol_grad,
                    true,
                    max_iters,
                    timeout
                )
                .map_err(fail)?);
                (
                    x.ok_or_else(|| none("trust region"))?,
                    it,
                    format!("trust region, {tr_name} step, exact gradient and Hessian (dual and hyper-dual numbers)"),
                )
            }
            "MmsmGaussNewton" => {
                let e = residuals_of(&problem).ok_or_else(|| {
                    MathError::at(
                        text!("MmsmGaussNewton minimizes a squared norm of residuals: the objective must be min ‖E‖²"),
                        problem
                            .objective
                            .as_ref()
                            .map_or(view.model_id.as_str(), |o| o.1.as_str()),
                    )
                })?;
                let solver = GaussNewton::new()
                    .with_tolerance(problem.default("ArgminGaussNewtonTol")?)
                    .map_err(fail)?;
                let res = Executor::new(Residuals { problem: &problem, e }, solver)
                    .configure(|s| s.param(x0).max_iters(max_iters))
                    .timeout(timeout)
                    .run()
                    .map_err(fail)?;
                ended(res.state().get_termination_status(), false);
                let it = res.state().get_iter();
                (
                    res.state.best_param.clone().ok_or_else(|| none("Gauss-Newton"))?,
                    it,
                    "Gauss-Newton, exact Jacobian (dual numbers)".to_string(),
                )
            }
            "MmsmParticleSwarm" => {
                let lower: Vec<f64> = problem.bounds.iter().map(|b| b.0).collect();
                let upper: Vec<f64> = problem.bounds.iter().map(|b| b.1).collect();
                let solver = ParticleSwarm::new((lower, upper), problem.default("ArgminSwarmSize")? as usize)
                    .with_rng_generator(rand::rngs::StdRng::seed_from_u64(seed));
                let iters = problem.default("ArgminSwarmIters")? as u64;
                let res = Executor::new(objective, solver)
                    .configure(|s| s.max_iters(iters))
                    .timeout(timeout)
                    .run()
                    .map_err(fail)?;
                ended(res.state().get_termination_status(), true);
                let it = res.state().get_iter();
                (
                    res.state
                        .best_individual
                        .clone()
                        .map(|p| p.position)
                        .ok_or_else(|| none("particle swarm"))?,
                    it,
                    "particle swarm".to_string(),
                )
            }
            "MmsmBrent" => {
                let (lo, hi) = problem.bounds[0];
                // the relative tolerance is argmin's, the square root of the machine epsilon
                let solver =
                    BrentOpt::new(lo, hi).set_tolerance(f64::EPSILON.sqrt(), problem.default("ArgminBrentTol")?);
                let res = Executor::new(OfOne(&objective), solver)
                    .configure(|s| s.max_iters(max_iters))
                    .timeout(timeout)
                    .run()
                    .map_err(fail)?;
                ended(res.state().get_termination_status(), false);
                let it = res.state().get_iter();
                (
                    vec![res.state.best_param.ok_or_else(|| none("Brent"))?],
                    it,
                    "Brent".to_string(),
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
                ended(res.state().get_termination_status(), false);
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
                ended(res.state().get_termination_status(), true);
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
        let mut out = problem.outputs_with(&x, status(), &self.request.outputs)?;
        out.messages.push(format!("argmin: {note}, {iterations} iterations"));
        out.messages.extend(view.draws_note());
        Ok(out)
    }
}

#[cfg(test)]
mod status_tests {
    use super::*;

    /// R044: what stops argmin, injected: a limit, a timeout and an exit apart from a solution; a method that makes
    /// all its moves ends at its last one.
    #[test]
    fn each_end_of_argmin_is_its_own() {
        use TerminationReason as R;
        use TerminationStatus as T;
        let end = |r: R| T::Terminated(r);
        assert_eq!(status_of(&end(R::MaxItersReached), false), "IterationLimit");
        assert_eq!(status_of(&end(R::MaxItersReached), true), "Solved");
        assert_eq!(status_of(&end(R::Timeout), false), "TimeLimit");
        assert_eq!(status_of(&end(R::Timeout), true), "TimeLimit");
        assert_eq!(status_of(&end(R::Interrupt), false), "Stalled");
        assert_eq!(status_of(&end(R::SolverExit("no progress".into())), false), "Stalled");
        assert_eq!(status_of(&end(R::SolverConverged), false), "Solved");
        assert_eq!(status_of(&end(R::TargetCostReached), false), "Solved");
    }
}
