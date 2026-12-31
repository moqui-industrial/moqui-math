//! `MmsmClarabel` (T5.5): LP and QP from the model's DAG. The objective and the constraints are read as polynomials
//! of degree at most 2 in the unknowns ([`Quad`]) and put in Clarabel's conic form
//! `min ½ xᵀPx + qᵀx  s.t.  A x + s = b, s ∈ K` (equalities in the zero cone, inequalities in the nonnegative cone,
//! the conic constraints of [`crate::cones`] in the second-order, exponential and power cones).

use crate::cones::Cone;
use crate::eval::{Elem, Quad};
use crate::model::ModelView;
use crate::problem::{Domain, Problem, Rel, Sense};
use crate::{Inputs, MathError, MathProvider, Outputs, Plan, PlanRequest, RunBudget, text};
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettingsBuilder, DefaultSolver, IPSolver, SolverStatus, SupportedConeT};
use math_ir::MathIr;
use std::collections::BTreeMap;

pub struct ClarabelProvider;

impl MathProvider for ClarabelProvider {
    fn engine(&self) -> &'static str {
        "MmsmClarabel"
    }

    fn version(&self) -> &'static str {
        "clarabel 0.11"
    }

    fn capabilities(&self) -> &[&'static str] {
        &[
            "TtMinimize",
            "TtMaximize",
            "TtFind",
            "TtEquality",
            "TtLessEqual",
            "TtGreaterEqual",
            "TtAnd",
            "TtTensorAdd",
            "TtTensorSub",
            "TtTensorMul",
            "TtTensorPermute",
            "TtMatrixTranspose",
            "TtTupleSelect",
            "TtTupleSum",
            "TtFunctionValue",
            "TtDerivative",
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
            "TtTensorUnsqueeze",
            "TtTensorDiv",
            "TtTensorNeg",
            "TtTensorPow",
            "TtTensorSum",
            "TtVectorDot",
            "TtTensorElement",
            "TtMatrixProduct",
            "TtNorm",
            "TtTensorExp",
            "TtTensorLog",
            "TtTensorAbs",
            "TtTensorConcat",
        ]
    }

    fn compile(&self, ir: &MathIr, plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError> {
        let view = ModelView::new(ir, plan.model_id.as_deref())?;
        crate::require_capabilities(&view, self)?;
        Ok(Box::new(ClarabelPlan {
            ir: ir.clone(),
            request: plan.clone(),
        }))
    }
}

struct ClarabelPlan {
    ir: MathIr,
    request: PlanRequest,
}

/// Columns of a sparse matrix from its entries.
fn csc(rows: usize, cols: usize, entries: &BTreeMap<(usize, usize), f64>) -> CscMatrix<f64> {
    let mut colptr = vec![0usize; cols + 1];
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    for c in 0..cols {
        for ((r, _), v) in entries.range((0, c)..).filter(|((_, cc), _)| *cc == c) {
            if *v != 0.0 {
                rowval.push(*r);
                nzval.push(*v);
            }
        }
        colptr[c + 1] = rowval.len();
    }
    CscMatrix::new(rows, cols, colptr, rowval, nzval)
}

impl Plan for ClarabelPlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.set_request(&self.request);
        view.bind_inputs(inputs)?;
        let problem = Problem::new(&view)?;
        if let Some(k) = problem.domains.iter().position(|d| *d != Domain::Continuous) {
            let u = problem
                .unknowns
                .iter()
                .rev()
                .find(|u| u.offset <= k)
                .expect("an unknown");
            return Err(MathError::at(
                text!(
                    "`${name}` is an integer: Clarabel solves continuous problems (use a MILP or CP method)",
                    name = u.name
                ),
                &u.record,
            ));
        }
        let n = problem.n;
        let vars: Vec<Quad> = (0..n).map(Quad::var).collect();
        let mut ev = problem.eval_at(&vars);
        let (sense, objective_id) = problem
            .objective
            .clone()
            .ok_or_else(|| MathError::at("the model has no objective", &view.def_id))?;
        let mut f = problem.objective_at(&mut ev)?;
        if sense == Sense::Maximize {
            f = f.neg();
        }
        if f.degree() > 2 {
            return Err(MathError::at("an objective of degree above 2", &objective_id));
        }
        let mut p = BTreeMap::new();
        for ((i, j), v) in &f.quad {
            // ½ xᵀPx: P upper triangular, x_i² counts twice
            *p.entry((*i, *j)).or_default() += if i == j { 2.0 * v } else { *v };
        }
        let mut q = vec![0.0; n];
        for (i, v) in &f.lin {
            q[*i] += v;
        }

        // the conic constraints (Language.md 8.5), the others read as relations
        let mut relations = Vec::new();
        let mut conic = Vec::new();
        for c in &problem.constraints {
            match crate::cones::cone_of(problem.view, &mut ev, c)? {
                Some(k) => conic.push((c.clone(), k)),
                None => problem.relation(&mut ev, c, &mut relations)?,
            }
        }
        let mut zero_rows: Vec<(BTreeMap<usize, f64>, f64)> = Vec::new();
        let mut nonneg_rows: Vec<(BTreeMap<usize, f64>, f64)> = Vec::new();
        for r in &relations {
            for g in &r.g.data {
                if g.degree() > 1 {
                    return Err(MathError::coded(
                        "E013",
                        text!(
                            "non-linear constraint (Transformation ${id}): Clarabel takes linear constraints",
                            id = r.record
                        ),
                        &r.record,
                    ));
                }
                let row = (g.lin.clone(), -g.c);
                match r.rel {
                    Rel::Equal => zero_rows.push(row),
                    Rel::LessEqual | Rel::Less => nonneg_rows.push(row),
                    Rel::NotEqual => {
                        return Err(MathError::at("≠ has no conic form: use a CP method", &r.record));
                    }
                }
            }
        }
        for (i, (lo, hi)) in problem.bounds.iter().enumerate() {
            if hi.is_finite() {
                nonneg_rows.push((BTreeMap::from([(i, 1.0)]), *hi));
            }
            if lo.is_finite() {
                nonneg_rows.push((BTreeMap::from([(i, -1.0)]), -*lo));
            }
        }
        // each element q of a cone's vector is a row of s = b − A x: A = −(q's coefficients), b = q's constant
        let mut cone_rows: Vec<(BTreeMap<usize, f64>, f64)> = Vec::new();
        let mut cone_kinds = Vec::new();
        for (_, k) in &conic {
            let (elements, kind): (Vec<&Quad>, SupportedConeT<f64>) = match k {
                Cone::SecondOrder(v) => (v.iter().collect(), SupportedConeT::SecondOrderConeT(v.len())),
                Cone::Exponential(v) => (v.iter().collect(), SupportedConeT::ExponentialConeT()),
                Cone::Power(alpha, v) => (v.iter().collect(), SupportedConeT::PowerConeT(*alpha)),
            };
            for q in elements {
                cone_rows.push((q.lin.iter().map(|(i, v)| (*i, -v)).collect(), q.c));
            }
            cone_kinds.push(kind);
        }
        let mut a = BTreeMap::new();
        let mut b = Vec::new();
        for (r, (row, rhs)) in zero_rows
            .iter()
            .chain(nonneg_rows.iter())
            .chain(cone_rows.iter())
            .enumerate()
        {
            for (c, v) in row {
                *a.entry((r, *c)).or_default() += v;
            }
            b.push(*rhs);
        }
        let mut cones = Vec::new();
        if !zero_rows.is_empty() {
            cones.push(SupportedConeT::ZeroConeT(zero_rows.len()));
        }
        if !nonneg_rows.is_empty() {
            cones.push(SupportedConeT::NonnegativeConeT(nonneg_rows.len()));
        }
        cones.extend(cone_kinds);
        budget.check()?;
        let settings = DefaultSettingsBuilder::default()
            .verbose(false)
            .tol_gap_abs(problem.default("ClarabelTolGapAbs")?)
            .tol_gap_rel(problem.default("ClarabelTolGapRel")?)
            .tol_feas(problem.default("ClarabelTolFeas")?)
            .max_iter(problem.default("ClarabelMaxIter")? as u32)
            .time_limit(budget.max_run_seconds as f64)
            .build()
            .map_err(|e| MathError::new(text!("Clarabel settings: ${problem}", problem = format!("{e:?}"))))?;
        let mut solver = DefaultSolver::new(&csc(n, n, &p), &q, &csc(b.len(), n, &a), &b, &cones, settings)
            .map_err(|e| MathError::new(format!("Clarabel: {e:?}")))?;
        // the submissions to the solver, counted where they are made (R045)
        let mut submissions = 0usize;
        submissions += 1;
        solver.solve();
        let status = clarabel_status(solver.solution.status).map_err(|other| {
            MathError::new(text!("Clarabel did not solve the problem: ${status}", status = other))
        })?;
        if !matches!(status, "Solved" | "AlmostSolved") {
            return Ok(Outputs {
                status: Some(status.into()),
                ..Default::default()
            });
        }
        let x = solver.solution.x.clone();
        let mut out = problem.outputs_with(&x, status, &self.request.outputs)?;
        // one solve of the whole problem: what a composition of components gives is one call, never one per piece
        out.messages.push(format!(
            "Clarabel: {submissions} solve{}, {} unknowns, {} iterations",
            if submissions == 1 { "" } else { "s" },
            n,
            solver.solution.iterations
        ));
        Ok(out)
    }
}

/// The status of a run from Clarabel's (Language.md 8.5): a limit or a failure is a status without values.
fn clarabel_status(status: SolverStatus) -> Result<&'static str, String> {
    Ok(match status {
        SolverStatus::Solved => "Solved",
        SolverStatus::AlmostSolved => "AlmostSolved",
        SolverStatus::PrimalInfeasible | SolverStatus::AlmostPrimalInfeasible => "Infeasible",
        SolverStatus::DualInfeasible | SolverStatus::AlmostDualInfeasible => "Unbounded",
        // a limit or a failure proves nothing about a solution: a status of the run, no values (Language.md 8.5)
        SolverStatus::MaxIterations => "IterationLimit",
        SolverStatus::MaxTime => "TimeLimit",
        SolverStatus::NumericalError | SolverStatus::InsufficientProgress => "Stalled",
        other => return Err(format!("{other:?}")),
    })
}

#[cfg(test)]
mod status_tests {
    use super::*;

    /// R044: each status of Clarabel, injected: full, approximate, no solution, limit and stalled apart.
    #[test]
    fn each_status_of_clarabel_is_its_own() {
        use SolverStatus as S;
        for (status, want) in [
            (S::Solved, "Solved"),
            (S::AlmostSolved, "AlmostSolved"),
            (S::PrimalInfeasible, "Infeasible"),
            (S::AlmostPrimalInfeasible, "Infeasible"),
            (S::DualInfeasible, "Unbounded"),
            (S::AlmostDualInfeasible, "Unbounded"),
            (S::MaxIterations, "IterationLimit"),
            (S::MaxTime, "TimeLimit"),
            (S::NumericalError, "Stalled"),
            (S::InsufficientProgress, "Stalled"),
        ] {
            assert_eq!(clarabel_status(status), Ok(want), "{status:?}");
        }
        assert!(clarabel_status(S::Unsolved).is_err());
    }
}
