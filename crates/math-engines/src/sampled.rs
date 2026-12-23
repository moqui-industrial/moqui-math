//! Numerical calculus on a sampled function (docs/SampledFunctions.md): interpolation, smoothing, derivation,
//! integration and statistics of samples at any increasing abscissas, not only equidistant ones. A function given by a
//! rule is derived and integrated exactly instead (`eval.rs`); these are for what was measured or computed at points.

use crate::{Text, text};

/// Samples of a function of one variable: `y[i]` are the values at `x[i]`, a channel per component.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampled {
    x: Vec<f64>,
    y: Vec<Vec<f64>>,
}

/// How the function is read between its samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    /// Straight from a sample to the next.
    Linear,
    /// The cubic spline with continuous second derivative, not-a-knot at the ends.
    CubicSpline,
    /// Cubics through the samples with the slope of the neighbours at each, continuous first derivative.
    CatmullRom,
}

impl Interpolation {
    /// The curve of an `ApproxFuncInterpolation` that is computed here.
    pub fn of(id: &str) -> Option<Self> {
        match id {
            "AfiPiecewise" | "AfiLinearPath" => Some(Interpolation::Linear),
            "AfiInterpCubicSplinesPath" => Some(Interpolation::CubicSpline),
            "AfiCatmullRomSpline" => Some(Interpolation::CatmullRom),
            _ => None,
        }
    }
}

/// The local polynomial of [`Sampled::local`]: of `degree` on `window` samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Local {
    pub window: usize,
    pub degree: usize,
}

impl Local {
    /// The finite differences of a derivative: the smallest odd window of `order + extra` samples or more, with the
    /// polynomial through all its samples. With `extra` 2 it is of second order at least, at the ends too.
    pub fn differences(order: usize, extra: usize, samples: usize) -> Self {
        let window = (order.saturating_add(extra) | 1).min(samples);
        Local {
            window,
            degree: window.saturating_sub(1),
        }
    }

    /// The polynomial of a derivative of `order` with what is given of it: the one of [`Local::differences`], or on
    /// another window, which is for noise, the lowest degree that has the derivative with its change along the window.
    pub fn derivative(
        order: usize,
        window: Option<usize>,
        degree: Option<usize>,
        extra: usize,
        samples: usize,
    ) -> Self {
        let differences = Self::differences(order, extra, samples);
        let window = window.unwrap_or(differences.window);
        let degree = degree.unwrap_or(if window == differences.window {
            differences.degree
        } else {
            (order + 1).min(window.saturating_sub(1))
        });
        Local { window, degree }
    }
}

/// What the samples of a channel are like.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Statistics {
    pub count: usize,
    pub minimum: f64,
    pub maximum: f64,
    pub mean: f64,
    /// With n − 1 (0 of one sample).
    pub variance: f64,
    pub standard_deviation: f64,
    pub median: f64,
    pub root_mean_square: f64,
    /// The mean over the abscissa, `∫ y dx / (b − a)`: the samples weigh by the interval they stand for.
    pub weighted_mean: f64,
}

/// A cubic per interval: `c₀ + c₁ t + c₂ t² + c₃ t³`, `t` from the interval's left end.
struct Piecewise<'a> {
    x: &'a [f64],
    c: Vec<[f64; 4]>,
}

impl Piecewise<'_> {
    fn interval(&self, at: f64) -> usize {
        self.x.partition_point(|x| *x <= at).clamp(1, self.c.len()) - 1
    }

    fn value(&self, at: f64, order: usize) -> f64 {
        let i = self.interval(at);
        let t = at - self.x[i];
        (order..4).rev().fold(0.0, |sum, k| {
            let falling: f64 = (k - order + 1..=k).map(|j| j as f64).product();
            sum * t + falling * self.c[i][k]
        })
    }

    /// `∫` from the left end of interval `i` to `t` after it.
    fn part(&self, i: usize, t: f64) -> f64 {
        (0..4)
            .rev()
            .fold(0.0, |sum, k| (sum + self.c[i][k] / (k as f64 + 1.0)) * t)
    }

    fn integral(&self, a: f64, b: f64) -> f64 {
        if a > b {
            return -self.integral(b, a);
        }
        let (i, j) = (self.interval(a), self.interval(b));
        let whole: f64 = (i..j).map(|k| self.part(k, self.x[k + 1] - self.x[k])).sum();
        whole + self.part(j, b - self.x[j]) - self.part(i, a - self.x[i])
    }
}

impl Sampled {
    /// The abscissas strictly increasing, every number finite, as many channels at each sample.
    pub fn new(x: Vec<f64>, y: Vec<Vec<f64>>) -> Result<Self, Text> {
        if x.is_empty() || x.len() != y.len() {
            return Err(text!("no samples"));
        }
        if let Some(i) = (0..x.len()).find(|i| !x[*i].is_finite() || y[*i].iter().any(|v| !v.is_finite())) {
            return Err(text!(
                "sample ${number} has a value that is not a finite number",
                number = i + 1
            ));
        }
        if let Some(i) = (1..x.len()).find(|i| x[*i] <= x[*i - 1]) {
            return Err(text!(
                "the abscissas must increase from a sample to the next: sample ${number} is at ${value} after ${before}",
                number = i + 1,
                value = x[i],
                before = x[i - 1]
            ));
        }
        if let Some(i) = (1..y.len()).find(|i| y[*i].len() != y[0].len()) {
            return Err(text!(
                "sample ${number} has ${count} values, the first ${first}",
                number = i + 1,
                count = y[i].len(),
                first = y[0].len()
            ));
        }
        Ok(Self { x, y })
    }

    pub fn x(&self) -> &[f64] {
        &self.x
    }

    pub fn y(&self) -> &[Vec<f64>] {
        &self.y
    }

    pub fn channels(&self) -> usize {
        self.y[0].len()
    }

    /// The derivative of order `order` (0: the smoothed value) at each sample, from the polynomial of `local.degree`
    /// nearest in least squares to the `local.window` samples around it; at the ends the first and the last window serve
    /// the samples without one of their own. With a degree one less than the window the polynomial goes through them.
    pub fn local(&self, order: usize, local: Local) -> Result<Self, Text> {
        let Local { window, degree } = local;
        let n = self.x.len();
        if window > n {
            return Err(text!("a window of ${window} samples on ${count}", window, count = n));
        }
        if degree >= window {
            return Err(text!(
                "a polynomial of degree ${degree} needs a window of ${needed} samples at least, not ${window}",
                degree,
                needed = degree + 1,
                window
            ));
        }
        if order > degree {
            return Err(text!(
                "a derivative of order ${order} needs a polynomial of degree ${order} at least, not ${degree}",
                order,
                degree
            ));
        }
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let from = i.saturating_sub(window / 2).min(n - window);
            let weights = weights(&self.x[from..from + window], self.x[i], order, degree);
            let at = |c: usize| -> f64 {
                // A derivative annihilates constants. Remove the offset before applying the stencil.
                let offset = if order > 0 { self.y[i][c] } else { 0.0 };
                weights.iter().zip(&self.y[from..]).map(|(w, y)| w * (y[c] - offset)).sum()
            };
            y.push((0..self.channels()).map(at).collect());
        }
        Self::new(self.x.clone(), y)
    }

    fn piecewise(&self, channel: usize, how: Interpolation) -> Piecewise<'_> {
        let x = &self.x;
        let n = x.len();
        let y: Vec<f64> = self.y.iter().map(|y| y[channel]).collect();
        if n == 1 {
            return Piecewise {
                x,
                c: vec![[y[0], 0.0, 0.0, 0.0]],
            };
        }
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let slope: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
        let tangents = match how {
            Interpolation::Linear => None,
            Interpolation::CatmullRom => Some(
                (0..n)
                    .map(|i| {
                        let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
                        (y[b] - y[a]) / (x[b] - x[a])
                    })
                    .collect(),
            ),
            Interpolation::CubicSpline => Some(spline_tangents(&h, &slope)),
        };
        let c = (0..n - 1).map(|i| match &tangents {
            None => [y[i], slope[i], 0.0, 0.0],
            Some(m) => {
                let t = (m[i] + m[i + 1] - 2.0 * slope[i]) / h[i];
                [y[i], m[i], (slope[i] - m[i]) / h[i] - t, t / h[i]]
            }
        });
        Piecewise { x, c: c.collect() }
    }

    fn inside(&self, at: f64) -> Result<(), Text> {
        let (first, last) = (self.x[0], self.x[self.x.len() - 1]);
        if !(first..=last).contains(&at) {
            return Err(text!(
                "${value} is outside the samples, from ${first} to ${last}: a sampled function is not extrapolated",
                value = at,
                first,
                last
            ));
        }
        Ok(())
    }

    /// The values at `points`, or the derivative of order `order` of the interpolating curve.
    pub fn evaluate(&self, points: &[f64], order: usize, how: Interpolation) -> Result<Vec<Vec<f64>>, Text> {
        points.iter().try_for_each(|p| self.inside(*p))?;
        let curves: Vec<Piecewise<'_>> = (0..self.channels()).map(|c| self.piecewise(c, how)).collect();
        Ok(points
            .iter()
            .map(|p| curves.iter().map(|c| c.value(*p, order)).collect())
            .collect())
    }

    /// `∫_a^b` of each channel, exact on the interpolating curve (with straight lines, the trapezoidal rule).
    pub fn integrate(&self, a: f64, b: f64, how: Interpolation) -> Result<Vec<f64>, Text> {
        self.inside(a)?;
        self.inside(b)?;
        Ok((0..self.channels())
            .map(|c| self.piecewise(c, how).integral(a, b))
            .collect())
    }

    pub fn statistics(&self) -> Vec<Statistics> {
        let n = self.x.len();
        let width = self.x[n - 1] - self.x[0];
        (0..self.channels())
            .map(|c| {
                let mut v: Vec<f64> = self.y.iter().map(|y| y[c]).collect();
                // Welford's recurrence: no difference of large sums
                let (mut mean, mut squares) = (0.0, 0.0);
                for (k, x) in v.iter().enumerate() {
                    let before = x - mean;
                    mean += before / (k as f64 + 1.0);
                    squares += before * (x - mean);
                }
                // one sample has none
                let variance = if n > 1 { squares / (n as f64 - 1.0) } else { f64::NAN };
                let root_mean_square = (v.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
                let weighted_mean = match width > 0.0 {
                    true => {
                        self.piecewise(c, Interpolation::Linear)
                            .integral(self.x[0], self.x[n - 1])
                            / width
                    }
                    false => v[0],
                };
                v.sort_by(f64::total_cmp);
                Statistics {
                    count: n,
                    minimum: v[0],
                    maximum: v[n - 1],
                    mean,
                    variance,
                    standard_deviation: variance.sqrt(),
                    median: 0.5 * (v[(n - 1) / 2] + v[n / 2]),
                    root_mean_square,
                    weighted_mean,
                }
            })
            .collect()
    }
}

/// The weights that give from the values at `x` the derivative of order `order` at `at` of the least-squares polynomial
/// of degree `degree`: with polynomials orthogonal on the points (Forsythe), no normal equations to solve.
fn weights(x: &[f64], at: f64, order: usize, degree: usize) -> Vec<f64> {
    // the abscissas from the point, in units of the window: no large numbers in the powers
    let scale = x
        .iter()
        .map(|x| (x - at).abs())
        .fold(0.0, f64::max)
        .max(f64::MIN_POSITIVE);
    let t: Vec<f64> = x.iter().map(|x| (x - at) / scale).collect();
    let mut out = vec![0.0; t.len()];
    let (mut before, mut p) = (vec![0.0; t.len()], vec![1.0; t.len()]);
    // the derivatives at the point, from order 0, of the same two polynomials
    let (mut d_before, mut d) = (vec![0.0; order + 1], vec![0.0; order + 1]);
    d[0] = 1.0;
    let mut norm_before = 1.0;
    for j in 0..=degree {
        let norm: f64 = p.iter().map(|p| p * p).sum();
        for (o, p) in out.iter_mut().zip(&p) {
            *o += p * d[order] / norm;
        }
        if j == degree {
            break;
        }
        let a = t.iter().zip(&p).map(|(t, p)| t * p * p).sum::<f64>() / norm;
        let b = if j == 0 { 0.0 } else { norm / norm_before };
        let next: Vec<f64> = (0..t.len()).map(|i| (t[i] - a) * p[i] - b * before[i]).collect();
        let d_next: Vec<f64> = (0..=order)
            .map(|k| {
                let lower = if k > 0 { k as f64 * d[k - 1] } else { 0.0 };
                lower - a * d[k] - b * d_before[k]
            })
            .collect();
        (before, p) = (p, next);
        (d_before, d) = (d, d_next);
        norm_before = norm;
    }
    let unit = scale.powi(order as i32);
    out.iter().map(|w| w / unit).collect()
}

/// The slopes at the samples of the not-a-knot cubic spline: the first two and the last two intervals share a cubic.
fn spline_tangents(h: &[f64], slope: &[f64]) -> Vec<f64> {
    let n = h.len() + 1;
    if n == 2 {
        return vec![slope[0]; 2];
    }
    if n == 3 {
        // one parabola through the three samples
        let c = (slope[1] - slope[0]) / (h[0] + h[1]);
        return vec![slope[0] - c * h[0], slope[0] + c * h[0], slope[1] + c * h[1]];
    }
    // tridiagonal: lower, diagonal, upper, right side
    let (mut l, mut d, mut u, mut r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 1..n - 1 {
        l[i] = h[i];
        d[i] = 2.0 * (h[i - 1] + h[i]);
        u[i] = h[i - 1];
        r[i] = 3.0 * (h[i] * slope[i - 1] + h[i - 1] * slope[i]);
    }
    let s = h[0] + h[1];
    (d[0], u[0]) = (h[1], s);
    r[0] = ((h[0] + 2.0 * s) * h[1] * slope[0] + h[0] * h[0] * slope[1]) / s;
    let (a, b) = (h[n - 2], h[n - 3]);
    let s = a + b;
    (d[n - 1], l[n - 1]) = (b, s);
    r[n - 1] = (a * a * slope[n - 3] + (2.0 * s + a) * b * slope[n - 2]) / s;
    for i in 1..n {
        let w = l[i] / d[i - 1];
        d[i] -= w * u[i - 1];
        r[i] -= w * r[i - 1];
    }
    let mut m = vec![0.0; n];
    m[n - 1] = r[n - 1] / d[n - 1];
    for i in (0..n - 1).rev() {
        m[i] = (r[i] - u[i] * m[i + 1]) / d[i];
    }
    m
}

#[cfg(test)]
mod derivative_regression {
    use super::*;

    #[test]
    fn fourth_derivative_of_a_constant_millimetre_position_is_zero() {
        let series = Sampled::new((0..7).map(|i| f64::from(i) * 0.001).collect(), vec![vec![1000.0]; 7]).unwrap();
        let delta = series.local(4, Local { window: 7, degree: 6 }).unwrap();
        assert_eq!(delta.y, vec![vec![0.0]; 7]);
    }
}
