//! `argmin` nonlinear optimization provider (`MmsmArgmin`, T5.6).

use argmin::core::{CostFunction, Error, Executor, Gradient};
use argmin::solver::linesearch::MoreThuenteLineSearch;
use argmin::solver::neldermead::NelderMead;
use argmin::solver::quasinewton::LBFGS;

pub struct SmoothProblem<F, G> {
    pub cost_fn: F,
    pub grad_fn: G,
}

impl<F, G> CostFunction for SmoothProblem<F, G>
where
    F: Fn(&Vec<f64>) -> f64,
{
    type Param = Vec<f64>;
    type Output = f64;
    fn cost(&self, param: &Self::Param) -> Result<Self::Output, Error> {
        Ok((self.cost_fn)(param))
    }
}

impl<F, G> Gradient for SmoothProblem<F, G>
where
    G: Fn(&Vec<f64>) -> Vec<f64>,
{
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;
    fn gradient(&self, param: &Self::Param) -> Result<Self::Gradient, Error> {
        Ok((self.grad_fn)(param))
    }
}

pub fn minimize_lbfgs<F, G>(
    init: Vec<f64>,
    cost_fn: F,
    grad_fn: G,
    max_iters: u64,
) -> Result<(Vec<f64>, f64), String>
where
    F: Fn(&Vec<f64>) -> f64,
    G: Fn(&Vec<f64>) -> Vec<f64>,
{
    let prob = SmoothProblem { cost_fn, grad_fn };
    let ls = MoreThuenteLineSearch::new();
    let solver = LBFGS::new(ls, 7);
    let res = Executor::new(prob, solver)
        .configure(|state| state.param(init).max_iters(max_iters))
        .run()
        .map_err(|e| format!("argmin L-BFGS failed: {e}"))?;
    let best = res.state.best_param.ok_or("no best param")?;
    let cost = res.state.best_cost;
    Ok((best, cost))
}

pub fn minimize_nelder_mead<F>(
    simplex: Vec<Vec<f64>>,
    cost_fn: F,
    max_iters: u64,
) -> Result<(Vec<f64>, f64), String>
where
    F: Fn(&Vec<f64>) -> f64,
{
    let prob = SmoothProblem {
        cost_fn,
        grad_fn: |_: &Vec<f64>| Vec::<f64>::new(),
    };
    let solver = NelderMead::new(simplex);
    let res = Executor::new(prob, solver)
        .configure(|state| state.max_iters(max_iters))
        .run()
        .map_err(|e| format!("argmin Nelder-Mead failed: {e}"))?;
    let best = res.state.best_param.ok_or("no best param")?;
    let cost = res.state.best_cost;
    Ok((best, cost))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rosenbrock(x: &Vec<f64>) -> f64 {
        (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
    }

    fn rosenbrock_grad(x: &Vec<f64>) -> Vec<f64> {
        vec![
            -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]),
            200.0 * (x[1] - x[0] * x[0]),
        ]
    }

    #[test]
    fn rosenbrock_oracles_lbfgs_and_nelder_mead() {
        let (x_lbfgs, f_lbfgs) =
            minimize_lbfgs(vec![-1.2, 1.0], rosenbrock, rosenbrock_grad, 200).unwrap();
        assert!((x_lbfgs[0] - 1.0).abs() < 1e-6);
        assert!((x_lbfgs[1] - 1.0).abs() < 1e-6);
        assert!(f_lbfgs.abs() < 1e-6);

        let (x_nm, f_nm) = minimize_nelder_mead(
            vec![vec![-1.2, 1.0], vec![-0.5, 1.0], vec![-1.2, 0.2]],
            rosenbrock,
            500,
        )
        .unwrap();
        assert!((x_nm[0] - 1.0).abs() < 1e-4);
        assert!((x_nm[1] - 1.0).abs() < 1e-4);
        assert!(f_nm.abs() < 1e-4);
    }
}
