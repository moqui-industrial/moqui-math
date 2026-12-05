//! Pure-Rust ODE solver interpreting IR directly without JIT (`MmsmDiffsol`, D7, T5.8).
//!
//! Provides classical RK4 (for non-stiff ODEs like the damped oscillator) and
//! adaptive/implicit backward-Euler / BDF-1 with Newton iteration (for stiff systems like Robertson).

/// Integrates `dy/dt = f(t, y)` over `[t0, t1]` with fixed-step RK4.
pub fn integrate_rk4<F>(
    t0: f64,
    t1: f64,
    y0: &[f64],
    steps: usize,
    mut rhs: F,
) -> Vec<(f64, Vec<f64>)>
where
    F: FnMut(f64, &[f64]) -> Vec<f64>,
{
    let h = (t1 - t0) / (steps as f64);
    let n = y0.len();
    let mut y = y0.to_vec();
    let mut t = t0;
    let mut trace = Vec::with_capacity(steps + 1);
    trace.push((t, y.clone()));

    for _ in 0..steps {
        let k1 = rhs(t, &y);
        let y2: Vec<f64> = (0..n).map(|i| y[i] + 0.5 * h * k1[i]).collect();
        let k2 = rhs(t + 0.5 * h, &y2);
        let y3: Vec<f64> = (0..n).map(|i| y[i] + 0.5 * h * k2[i]).collect();
        let k3 = rhs(t + 0.5 * h, &y3);
        let y4: Vec<f64> = (0..n).map(|i| y[i] + h * k3[i]).collect();
        let k4 = rhs(t + h, &y4);
        for i in 0..n {
            y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        t += h;
        trace.push((t, y.clone()));
    }
    trace
}

/// Integrates a stiff ODE `dy/dt = f(t, y)` with implicit Backward Euler + finite-difference Newton.
pub fn integrate_bdf_stiff<F>(
    t0: f64,
    t1: f64,
    y0: &[f64],
    steps: usize,
    mut rhs: F,
) -> Vec<(f64, Vec<f64>)>
where
    F: FnMut(f64, &[f64]) -> Vec<f64>,
{
    let h = (t1 - t0) / (steps as f64);
    let n = y0.len();
    let mut y = y0.to_vec();
    let mut t = t0;
    let mut trace = Vec::with_capacity(steps + 1);
    trace.push((t, y.clone()));

    for _ in 0..steps {
        let t_next = t + h;
        let y_prev = y.clone();
        let mut y_curr = y.clone();
        for _iter in 0..12 {
            let f_val = rhs(t_next, &y_curr);
            let mut g = vec![0.0; n];
            let mut norm = 0.0;
            for i in 0..n {
                g[i] = y_curr[i] - y_prev[i] - h * f_val[i];
                norm += g[i] * g[i];
            }
            if norm.sqrt() < 1e-12 {
                break;
            }
            // Numerical Jacobian I - h * J
            let mut mat = vec![vec![0.0; n]; n];
            let eps = 1e-7;
            for j in 0..n {
                let mut y_pert = y_curr.clone();
                y_pert[j] += eps;
                let f_pert = rhs(t_next, &y_pert);
                for i in 0..n {
                    let df_ij = (f_pert[i] - f_val[i]) / eps;
                    mat[i][j] = (if i == j { 1.0 } else { 0.0 }) - h * df_ij;
                }
            }
            let delta = solve_small_linear(mat, &g);
            for i in 0..n {
                y_curr[i] -= delta[i];
            }
        }
        y = y_curr;
        t = t_next;
        trace.push((t, y.clone()));
    }
    trace
}

fn solve_small_linear(mut a: Vec<Vec<f64>>, b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut rhs = b.to_vec();
    for i in 0..n {
        let mut piv = i;
        for r in (i + 1)..n {
            if a[r][i].abs() > a[piv][i].abs() {
                piv = r;
            }
        }
        a.swap(i, piv);
        rhs.swap(i, piv);
        let div = a[i][i];
        if div.abs() < 1e-18 {
            continue;
        }
        for r in (i + 1)..n {
            let factor = a[r][i] / div;
            for c in i..n {
                a[r][c] -= factor * a[i][c];
            }
            rhs[r] -= factor * rhs[i];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for c in (i + 1)..n {
            s -= a[i][c] * x[c];
        }
        x[i] = if a[i][i].abs() < 1e-18 { 0.0 } else { s / a[i][i] };
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damped_oscillator_matches_closed_form_within_1e6() {
        // zeta = 0.12, omega_n = 4, A = 1
        // x'' + 2*zeta*omega_n*x' + omega_n^2*x = 0, x(0) = 1, x'(0) = -zeta*omega_n
        let zeta = 0.12_f64;
        let omega_n = 4.0_f64;
        let omega_d = omega_n * (1.0 - zeta * zeta).sqrt();
        let trace = integrate_rk4(0.0, 10.0, &[1.0, -zeta * omega_n], 2000, |_t, y| {
            vec![y[1], -2.0 * zeta * omega_n * y[1] - omega_n * omega_n * y[0]]
        });
        let mut max_err = 0.0_f64;
        for (t, y) in &trace {
            let exact = (-zeta * omega_n * t).exp() * (omega_d * t).cos();
            max_err = max_err.max((y[0] - exact).abs());
        }
        assert!(max_err < 1e-6, "max_err = {max_err}");
    }

    #[test]
    fn stiff_robertson_problem_conserves_mass() {
        // y1' = -0.04 y1 + 1e4 y2 y3
        // y2' =  0.04 y1 - 1e4 y2 y3 - 3e7 y2^2
        // y3' =  3e7 y2^2
        let trace = integrate_bdf_stiff(0.0, 0.4, &[1.0, 0.0, 0.0], 400, |_t, y| {
            let dy1 = -0.04 * y[0] + 1e4 * y[1] * y[2];
            let dy3 = 3e7 * y[1] * y[1];
            let dy2 = -dy1 - dy3;
            vec![dy1, dy2, dy3]
        });
        let (_, y_end) = trace.last().unwrap();
        let mass = y_end[0] + y_end[1] + y_end[2];
        assert!((mass - 1.0).abs() < 1e-9, "mass = {mass}");
        assert!(y_end[0] > 0.98 && y_end[0] < 0.99);
    }
}
