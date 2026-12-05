//! `Clarabel` LP / QP / SOCP interior-point provider (`MmsmClarabel`, T5.5).

use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SolverStatus, SupportedConeT};

#[derive(Debug, Clone, PartialEq)]
pub struct ConicResult {
    pub status: String,
    pub objective: Option<f64>,
    pub x: Vec<f64>,
}

/// Solves `min 0.5 x^T P x + q^T x` s.t. `A x + s = b, s in K`.
pub fn solve_conic(
    p_csc: CscMatrix<f64>,
    q: &[f64],
    a_csc: CscMatrix<f64>,
    b: &[f64],
    cones: &[SupportedConeT<f64>],
) -> Result<ConicResult, String> {
    let mut settings = DefaultSettings::default();
    settings.verbose = false;
    settings.tol_gap_abs = 1e-10;
    settings.tol_gap_rel = 1e-10;
    settings.tol_feas = 1e-10;
    let mut solver = DefaultSolver::new(&p_csc, q, &a_csc, b, cones, settings)
        .map_err(|e| format!("Clarabel setup failed: {e:?}"))?;
    solver.solve();
    let status = match solver.solution.status {
        SolverStatus::Solved => "Solved",
        SolverStatus::PrimalInfeasible => "PrimalInfeasible",
        SolverStatus::DualInfeasible => "DualInfeasible",
        SolverStatus::AlmostSolved => "AlmostSolved",
        other => {
            return Ok(ConicResult {
                status: format!("{other:?}"),
                objective: None,
                x: Vec::new(),
            });
        }
    };
    let objective = if matches!(
        solver.solution.status,
        SolverStatus::Solved | SolverStatus::AlmostSolved
    ) {
        Some(solver.solution.obj_val)
    } else {
        None
    };
    Ok(ConicResult {
        status: status.to_string(),
        objective,
        x: solver.solution.x.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ortools_lp_oracle() {
        // max 3x + 4y <=> min -3x - 4y
        // s.t. x + 2y <= 14, -3x + y <= 0, x - y <= 2, x >= 0, y >= 0
        let p = CscMatrix::zeros((2, 2));
        let q = [-3.0, -4.0];
        let a = CscMatrix::from(&[
            [1.0, 2.0],
            [-3.0, 1.0],
            [1.0, -1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
        ]);
        let b = [14.0, 0.0, 2.0, 0.0, 0.0];
        let cones = [SupportedConeT::NonnegativeConeT(5)];
        let res = solve_conic(p, &q, a, &b, &cones).unwrap();
        assert_eq!(res.status, "Solved");
        assert!((res.x[0] - 6.0).abs() < 1e-6);
        assert!((res.x[1] - 4.0).abs() < 1e-6);
        assert!((-res.objective.unwrap() - 34.0).abs() < 1e-6);
    }

    #[test]
    fn energy_dispatch_oracle() {
        // min p^2 + 2e^2 - 8p - 8e = 0.5 * x^T [2 0; 0 4] x + [-8 -8]^T x
        // s.t. 0 <= p <= 5, 0 <= e <= 3
        let p = CscMatrix::from(&[[2.0, 0.0], [0.0, 4.0]]);
        let q = [-8.0, -8.0];
        let a = CscMatrix::from(&[
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
        ]);
        let b = [5.0, 0.0, 3.0, 0.0];
        let cones = [SupportedConeT::NonnegativeConeT(4)];
        let res = solve_conic(p, &q, a, &b, &cones).unwrap();
        assert_eq!(res.status, "Solved");
        assert!((res.x[0] - 4.0).abs() < 1e-6);
        assert!((res.x[1] - 2.0).abs() < 1e-6);
        assert!((res.objective.unwrap() - (-24.0)).abs() < 1e-6);
    }

    #[test]
    fn production_plan_oracle() {
        // max 40s + 30p s.t. 2s + p <= 100, s + 2p <= 80, 0 <= s <= 40, 0 <= p <= 50
        let p = CscMatrix::zeros((2, 2));
        let q = [-40.0, -30.0];
        let a = CscMatrix::from(&[
            [2.0, 1.0],
            [1.0, 2.0],
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
        ]);
        let b = [100.0, 80.0, 40.0, 0.0, 50.0, 0.0];
        let cones = [SupportedConeT::NonnegativeConeT(6)];
        let res = solve_conic(p, &q, a, &b, &cones).unwrap();
        assert_eq!(res.status, "Solved");
        assert!((res.x[0] - 40.0).abs() < 1e-6);
        assert!((res.x[1] - 20.0).abs() < 1e-6);
        assert!((-res.objective.unwrap() - 2200.0).abs() < 1e-6);
    }

    #[test]
    fn infeasible_and_unbounded_return_status_not_number() {
        // x <= 1 and x >= 2 => PrimalInfeasible
        let p = CscMatrix::zeros((1, 1));
        let q = [1.0];
        let a = CscMatrix::from(&[[1.0], [-1.0]]);
        let b = [1.0, -2.0];
        let res = solve_conic(p, &q, a, &b, &[SupportedConeT::NonnegativeConeT(2)]).unwrap();
        assert_eq!(res.status, "PrimalInfeasible");
        assert!(res.objective.is_none());

        // min -x with x >= 0 => DualInfeasible (unbounded)
        let p2 = CscMatrix::zeros((1, 1));
        let q2 = [-1.0];
        let a2 = CscMatrix::from(&[[-1.0]]);
        let b2 = [0.0];
        let res2 = solve_conic(p2, &q2, a2, &b2, &[SupportedConeT::NonnegativeConeT(1)]).unwrap();
        assert_eq!(res2.status, "DualInfeasible");
        assert!(res2.objective.is_none());
    }
}
