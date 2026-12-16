//! Adaptive Gauss–Kronrod quadrature on [0, 1] with 7 and 15 points (Language.md 8.12): the rule and the error
//! estimate of QUADPACK's `qk15` (Piessens, de Doncker-Kapenga, Überhuber, Kahaner 1983), the interval with the
//! largest error halved first.
//!
//! It integrates several values at once in the numbers of the evaluation: with dual numbers each derivative has an
//! estimate of its own, so that the derivative of an integral converges as its value does.

use crate::MathError;
use crate::eval::Elem;
use crate::{Text, text};

/// The points of the 15-point rule on [−1, 1] from the outermost to the centre; the odd ones are Gauss's.
const NODES: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_47,
    0.0,
];
const KRONROD: [f64; 8] = [
    0.022_935_322_010_529_224,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_18,
    0.140_653_259_715_525_92,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_83,
];
/// Gauss's weights of `NODES[1]`, `NODES[3]`, `NODES[5]` and the centre.
const GAUSS: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_7,
    0.381_830_050_505_118_93,
    0.417_959_183_673_469_4,
];

/// When the quadrature stops.
#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    pub relative: f64,
    pub absolute: f64,
    pub subdivisions: usize,
}

/// An integral that did not reach its tolerance: the value reached and its estimated error, where it is worst.
#[derive(Debug, Clone, Copy)]
pub struct Unreached {
    pub value: f64,
    pub error: f64,
    pub intervals: usize,
}

/// The numbers of one value: the value itself and its derivatives, 0 those a number has not.
type Parts = Vec<f64>;

struct Interval<T> {
    piece: usize,
    from: f64,
    to: f64,
    value: Vec<T>,
    /// Of each value, by part: the estimated error, and the integral of the absolute value.
    error: Vec<Parts>,
    size: Vec<Parts>,
}

/// The sum over the pieces 0, 1, … of the integral of `f(piece, u)` for u from 0 to 1.
pub fn integrate<T: Elem>(
    pieces: usize,
    tolerance: Tolerance,
    f: &mut dyn FnMut(usize, f64) -> Result<Vec<T>, MathError>,
) -> Result<Result<Vec<T>, Unreached>, MathError> {
    let mut intervals = Vec::new();
    for piece in 0..pieces {
        intervals.push(rule(piece, 0.0, 1.0, f)?);
    }
    loop {
        let count = intervals[0].value.len();
        let mut total = vec![T::constant(0.0); count];
        for q in &intervals {
            for (t, v) in total.iter_mut().zip(&q.value) {
                *t = t.add(v).map_err(MathError::new)?;
            }
        }
        // the value and part furthest from its tolerance
        let mut worst: Option<(f64, usize, usize)> = None;
        for (i, t) in total.iter().enumerate() {
            let t = t.parts();
            for p in 0..intervals.iter().map(|q| q.error[i].len()).max().unwrap_or(0) {
                let part = t.get(p).copied().unwrap_or(0.0);
                let sum = |of: &dyn Fn(&Interval<T>) -> f64| intervals.iter().map(of).sum::<f64>();
                let at = |v: &Parts| v.get(p).copied().unwrap_or(0.0);
                let error = sum(&|q| at(&q.error[i]));
                let allowed = tolerance
                    .absolute
                    .max(tolerance.relative * part.abs())
                    .max(50.0 * f64::EPSILON * sum(&|q| at(&q.size[i])));
                // `!(error <= allowed)`: an error that is not a number is not within it
                if !(error <= allowed) {
                    let ratio = if allowed > 0.0 { error / allowed } else { f64::INFINITY };
                    if worst.is_none_or(|(r, ..)| !(ratio <= r)) {
                        worst = Some((ratio, i, p));
                    }
                }
            }
        }
        let Some((_, i, p)) = worst else {
            return Ok(Ok(total));
        };
        let error = |q: &Interval<T>| q.error[i].get(p).copied().unwrap_or(0.0);
        let k = (0..intervals.len())
            .max_by(|a, b| error(&intervals[*a]).total_cmp(&error(&intervals[*b])))
            .unwrap_or(0);
        let (piece, from, to) = (intervals[k].piece, intervals[k].from, intervals[k].to);
        let middle = 0.5 * (from + to);
        // out of subdivisions, or an interval that has no number inside it any more
        if intervals.len() >= tolerance.subdivisions || !(from < middle && middle < to) {
            return Ok(Err(Unreached {
                value: total[i].parts().get(p).copied().unwrap_or(0.0),
                error: intervals.iter().map(error).sum(),
                intervals: intervals.len(),
            }));
        }
        intervals[k] = rule(piece, from, middle, f)?;
        intervals.push(rule(piece, middle, to, f)?);
    }
}

/// The 15-point rule on one interval, with the error estimated from the 7 points of Gauss among them.
fn rule<T: Elem>(
    piece: usize,
    from: f64,
    to: f64,
    f: &mut dyn FnMut(usize, f64) -> Result<Vec<T>, MathError>,
) -> Result<Interval<T>, MathError> {
    let (centre, half) = (0.5 * (from + to), 0.5 * (to - from));
    let mut samples = Vec::with_capacity(15);
    for (j, x) in NODES.iter().enumerate() {
        let gauss = if j % 2 == 1 { GAUSS[j / 2] } else { 0.0 };
        samples.push((KRONROD[j], gauss, f(piece, centre - half * x)?));
        if *x != 0.0 {
            samples.push((KRONROD[j], gauss, f(piece, centre + half * x)?));
        }
    }
    let count = samples[0].2.len();
    let mut value = vec![T::constant(0.0); count];
    for (w, _, v) in &samples {
        for (t, x) in value.iter_mut().zip(v) {
            let term = x.mul(&T::constant(w * half)).and_then(|x| t.add(&x));
            *t = term.map_err(MathError::new)?;
        }
    }
    let (mut error, mut size) = (vec![Vec::new(); count], vec![Vec::new(); count]);
    for i in 0..count {
        let parts: Vec<(f64, f64, Parts)> = samples.iter().map(|(k, g, v)| (*k, *g, v[i].parts())).collect();
        for p in 0..parts.iter().map(|(_, _, v)| v.len()).max().unwrap_or(0) {
            let at = |v: &Parts| v.get(p).copied().unwrap_or(0.0);
            let sum =
                |of: &dyn Fn(f64, f64, f64) -> f64| half * parts.iter().map(|(k, g, v)| of(*k, *g, at(v))).sum::<f64>();
            let kronrod = sum(&|k, _, v| k * v);
            let mean = kronrod / (2.0 * half);
            let spread = sum(&|k, _, v| k * (v - mean).abs());
            let mut e = (kronrod - sum(&|_, g, v| g * v)).abs();
            if spread != 0.0 && e != 0.0 {
                e = spread * (200.0 * e / spread).powf(1.5).min(1.0);
            }
            error[i].push(e);
            size[i].push(sum(&|k, _, v| k * v.abs()));
        }
    }
    Ok(Interval {
        piece,
        from,
        to,
        value,
        error,
        size,
    })
}

/// The text of `E025` when the tolerance is not reached.
pub fn unreached_text(id: &str, u: &Unreached) -> Text {
    text!(
        "Transformation ${id} (TtIntegral): the integral does not reach its tolerance: ${value} with an estimated error of ${error} on ${count} intervals; it may have no finite value, or need a larger `tol` or more `subdivisions`",
        id,
        value = format!("{}", u.value),
        error = format!("{:e}", u.error),
        count = u.intervals
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIGHT: Tolerance = Tolerance {
        relative: 1e-13,
        absolute: 0.0,
        subdivisions: 100,
    };

    fn of(tolerance: Tolerance, f: impl Fn(f64) -> f64) -> Result<f64, Unreached> {
        integrate(1, tolerance, &mut |_, u| Ok(vec![f(u)]))
            .unwrap()
            .map(|v| v[0])
    }

    /// The 15 points are exact on polynomials up to degree 22, Gauss's 7 up to degree 13: the weights and the nodes.
    #[test]
    fn the_two_rules_are_exact_on_the_polynomials_of_their_degree() {
        for degree in 0..=22 {
            let exact = if degree % 2 == 0 {
                2.0 / (degree as f64 + 1.0)
            } else {
                0.0
            };
            let (mut k, mut g) = (0.0, 0.0);
            for (j, x) in NODES.iter().enumerate() {
                let points = if *x == 0.0 { vec![0.0] } else { vec![-*x, *x] };
                for x in points {
                    k += KRONROD[j] * x.powi(degree);
                    g += if j % 2 == 1 { GAUSS[j / 2] * x.powi(degree) } else { 0.0 };
                }
            }
            assert!((k - exact).abs() < 4e-16, "Kronrod, degree {degree}: {k} for {exact}");
            if degree <= 13 {
                assert!((g - exact).abs() < 4e-16, "Gauss, degree {degree}: {g} for {exact}");
            }
        }
    }

    #[test]
    fn smooth_peaked_and_singular_integrands_reach_the_tolerance() {
        let close = |got: Result<f64, Unreached>, want: f64, tol: f64| {
            let got = got.unwrap();
            assert!((got - want).abs() <= tol * want.abs(), "{got} for {want}");
        };
        close(of(TIGHT, f64::exp), 1f64.exp() - 1.0, 1e-14);
        // a peak of width 1e-3 at 0.3
        let peak = |u: f64| 1e-3 / ((u - 0.3).powi(2) + 1e-6);
        close(of(TIGHT, peak), (700f64).atan() + (300f64).atan(), 1e-12);
        close(of(TIGHT, f64::sqrt), 2.0 / 3.0, 1e-12);
        close(of(TIGHT, f64::ln), -1.0, 1e-12);
        close(of(TIGHT, |u| (u - 1.0 / 3.0).abs()), 5.0 / 18.0, 1e-12);
    }

    #[test]
    fn what_does_not_converge_is_told_with_its_error() {
        let u = of(TIGHT, |u| 1.0 / u).unwrap_err();
        assert!(u.error > 0.1 && u.intervals <= 100, "{u:?}");
        let one = Tolerance {
            relative: 1e-15,
            subdivisions: 1,
            ..TIGHT
        };
        let u = of(one, f64::sqrt).unwrap_err();
        assert_eq!(u.intervals, 1);
        assert!((u.value - 2.0 / 3.0).abs() <= u.error, "{u:?}");
    }
}
