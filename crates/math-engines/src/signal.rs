//! Signals sampled at equal steps (Language.md 8.4, M5): Fourier transforms by RustFFT, frequencies, windows, density of
//! power, convolution and autocorrelation.

use crate::eval::{Elem, Tens};
use crate::{Text, text};
use num_complex::Complex64;
use rustfft::FftPlanner;
use std::f64::consts::TAU;

/// Where the factor of a transform and of its inverse stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Norm {
    Backward,
    Forward,
    Ortho,
}

impl Norm {
    pub fn of(enum_id: &str) -> Option<Self> {
        Some(match enum_id {
            "FnBackward" => Self::Backward,
            "FnForward" => Self::Forward,
            "FnOrtho" => Self::Ortho,
            _ => return None,
        })
    }

    fn factor(self, n: usize, inverse: bool) -> f64 {
        match (self, inverse) {
            (Self::Ortho, _) => 1.0 / (n as f64).sqrt(),
            (Self::Backward, true) | (Self::Forward, false) => 1.0 / n as f64,
            _ => 1.0,
        }
    }
}

/// The transform of `lane`, or its inverse, in place.
fn transform(lane: &mut [Complex64], inverse: bool, norm: Norm) {
    if lane.is_empty() {
        return;
    }
    let mut planner = FftPlanner::new();
    let plan = if inverse { planner.plan_fft_inverse(lane.len()) } else { planner.plan_fft_forward(lane.len()) };
    plan.process(lane);
    let factor = norm.factor(lane.len(), inverse);
    if factor != 1.0 {
        lane.iter_mut().for_each(|z| *z *= factor);
    }
}

/// The lanes of `x` along `axis`, each through `f`, which may give another length.
pub(crate) fn lanes<A: Clone, B: Clone>(
    (shape, data): (&[usize], &[A]),
    axis: usize,
    length: usize,
    mut f: impl FnMut(Vec<A>) -> Result<Vec<B>, Text>,
) -> Result<Tens<B>, Text> {
    let size = shape[axis];
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let mut out: Vec<Option<B>> = vec![None; outer * length * inner];
    for o in 0..outer {
        for i in 0..inner {
            let lane = f((0..size).map(|k| data[(o * size + k) * inner + i].clone()).collect())?;
            debug_assert_eq!(lane.len(), length);
            for (k, v) in lane.into_iter().enumerate() {
                out[(o * length + k) * inner + i] = Some(v);
            }
        }
    }
    let mut shape = shape.to_vec();
    shape[axis] = length;
    Ok(Tens { shape, data: out.into_iter().map(|v| v.expect("every lane is written")).collect() })
}

fn parts<T: Elem>(x: &Tens<T>) -> Result<Vec<Complex64>, Text> {
    let part = |v: &T| v.complex().ok_or_else(|| text!("a transform of expressions of the unknowns"));
    x.data.iter().map(part).collect()
}

fn number<T: Elem>(z: Complex64) -> Result<T, Text> {
    T::of_parts(z.re, z.im).ok_or_else(|| text!("a complex value where this engine computes with real numbers"))
}

fn empty(size: usize) -> Result<(), Text> {
    if size == 0 { Err(text!("a transform of no elements")) } else { Ok(()) }
}

/// `fft` and `ifft`.
pub fn fourier<T: Elem>(x: &Tens<T>, axis: usize, inverse: bool, norm: Norm) -> Result<Tens<T>, Text> {
    let size = x.shape[axis];
    empty(size)?;
    lanes((&x.shape, &parts(x)?), axis, size, |mut lane| {
        transform(&mut lane, inverse, norm);
        lane.into_iter().map(number).collect()
    })
}

/// `rfft`: the elements from 0 to ⌊N/2⌋.
pub fn real_fourier<T: Elem>(x: &Tens<T>, axis: usize, norm: Norm) -> Result<Tens<T>, Text> {
    let size = x.shape[axis];
    empty(size)?;
    let data = parts(x)?;
    if data.iter().any(|z| z.im != 0.0) {
        return Err(text!("`rfft` is of real numbers: `fft` takes complex ones"));
    }
    lanes((&x.shape, &data), axis, size / 2 + 1, |mut lane| {
        transform(&mut lane, false, norm);
        lane.truncate(size / 2 + 1);
        lane.into_iter().map(number).collect()
    })
}

/// `irfft`: the real signal of `length` elements.
pub fn inverse_real_fourier<T: Elem>(x: &Tens<T>, axis: usize, length: usize, norm: Norm) -> Result<Tens<T>, Text> {
    let size = x.shape[axis];
    if length == 0 || size != length / 2 + 1 {
        return Err(text!(
            "a real signal of ${length} elements has a transform of ${want}, not of ${size}",
            length,
            want = length / 2 + 1,
            size
        ));
    }
    lanes((&x.shape, &parts(x)?), axis, length, |half| {
        let largest = half.iter().map(|z| z.re.hypot(z.im)).fold(0.0, f64::max);
        // the elements that are their own conjugate
        for k in std::iter::once(0).chain(length.is_multiple_of(2).then_some(length / 2)) {
            if half[k].im.abs() > 1e-9 * largest {
                return Err(text!(
                    "not the transform of a real signal: its element ${position} has the imaginary part ${part}",
                    position = k + 1,
                    part = half[k].im
                ));
            }
        }
        let own = |k: usize| k == 0 || 2 * k == length;
        let mut lane: Vec<Complex64> = (0..length)
            .map(|k| match k {
                k if own(k) => Complex64::new(half[k].re, 0.0),
                k if k < size => half[k],
                k => half[length - k].conj(),
            })
            .collect();
        transform(&mut lane, true, norm);
        Ok(lane.into_iter().map(|z| T::constant(z.re)).collect())
    })
}

/// The step of abscissas that are equally apart; an error says which one is not.
pub fn step<T: Elem>(t: &Tens<T>) -> Result<f64, Text> {
    let at: Option<Vec<f64>> = t.data.iter().map(T::as_constant).collect();
    let at = at.ok_or_else(|| text!("an unknown among the abscissas of the samples"))?;
    if t.shape.len() != 1 || at.len() < 2 {
        return Err(text!("the abscissas are a vector of two or more numbers, not of shape ${shape}", shape = format!("{:?}", t.shape)));
    }
    let step = (at[at.len() - 1] - at[0]) / (at.len() - 1) as f64;
    if !step.is_finite() || step <= 0.0 || at.iter().any(|x| !x.is_finite()) {
        return Err(text!("the abscissas do not increase, or are not finite"));
    }
    let largest = at.iter().fold(0f64, |m, x| m.max(x.abs()));
    let allowed = 1e-6 * step + 4.0 * f64::EPSILON * largest;
    for (i, x) in at.iter().enumerate() {
        if (x - (at[0] + i as f64 * step)).abs() > allowed {
            return Err(text!(
                "the abscissa ${position}, ${value}, is not at a step of ${step} from the others: a transform takes equal steps, `interp(t, x, p)` gives the samples at the points p",
                position = i + 1,
                value = x,
                step
            ));
        }
    }
    Ok(step)
}

/// `frequencies`: k / (n Δ).
pub fn frequencies<T: Elem>(step: f64, n: usize) -> Result<Tens<T>, Text> {
    empty(n)?;
    let data: Vec<T> = (0..=n / 2).map(|k| T::constant(k as f64 / (n as f64 * step))).collect();
    Ok(Tens { shape: vec![data.len()], data })
}

/// The `n` factors of a window; `periodic` is over n steps, else over n − 1.
pub fn window(enum_id: &str, n: usize, periodic: bool) -> Option<Vec<f64>> {
    let (a0, a1, a2) = match enum_id {
        "WkBoxcar" => (1.0, 0.0, 0.0),
        "WkHann" => (0.5, 0.5, 0.0),
        "WkHamming" => (0.54, 0.46, 0.0),
        "WkBlackman" => (0.42, 0.5, 0.08),
        _ => return None,
    };
    // one element is the top of the window
    if n == 1 {
        return Some(vec![1.0]);
    }
    let m = if periodic { n } else { n - 1 } as f64;
    Some((0..n).map(|t| TAU * t as f64 / m).map(|w| a0 - a1 * w.cos() + a2 * (2.0 * w).cos()).collect())
}

/// `taper`: the lanes along `axis` times the window.
pub fn taper<T: Elem>(x: &Tens<T>, axis: usize, window: &[f64]) -> Result<Tens<T>, Text> {
    lanes((&x.shape, &x.data), axis, x.shape[axis], |lane| {
        lane.iter().zip(window).map(|(v, w)| v.mul(&T::constant(*w))).collect()
    })
}

/// How `psd` cuts its signal.
#[derive(Clone, Copy, Debug)]
pub struct Segments {
    pub length: usize,
    pub overlap: usize,
    pub detrend: bool,
}

/// `psd`: the one-sided density of power, the mean over the segments (Welch).
pub fn power<T: Elem>(x: &Tens<T>, step: f64, how: Segments, window: &[f64]) -> Result<Tens<T>, Text> {
    let Segments { length: n, overlap, detrend } = how;
    let [size] = x.shape[..] else {
        return Err(text!("`psd` takes a vector, not an array of shape ${shape}", shape = format!("{:?}", x.shape)));
    };
    if n == 0 || n > size || overlap >= n {
        return Err(text!(
            "segments of ${length} elements, ${overlap} of them in the one before, along an axis of length ${size}",
            length = n,
            overlap,
            size
        ));
    }
    if !(step.is_finite() && step > 0.0) {
        return Err(text!("the step ${step} between two samples is not a number above 0", step));
    }
    let data: Option<Vec<f64>> = x.data.iter().map(T::as_constant).collect();
    let data = data.ok_or_else(|| text!("a transform of expressions of the unknowns"))?;
    let energy: f64 = window.iter().map(|w| w * w).sum();
    let mut sums = vec![0.0; n / 2 + 1];
    let starts: Vec<usize> = (0..=size - n).step_by(n - overlap).collect();
    for s in &starts {
        let segment = &data[*s..s + n];
        let mean = if detrend { segment.iter().sum::<f64>() / n as f64 } else { 0.0 };
        let mut lane: Vec<Complex64> =
            segment.iter().zip(window).map(|(v, w)| Complex64::new((v - mean) * w, 0.0)).collect();
        transform(&mut lane, false, Norm::Backward);
        for (k, sum) in sums.iter_mut().enumerate() {
            let own = k == 0 || 2 * k == n;
            *sum += if own { 1.0 } else { 2.0 } * lane[k].norm_sqr();
        }
    }
    let factor = step / (energy * starts.len() as f64);
    Ok(Tens { shape: vec![sums.len()], data: sums.into_iter().map(|s| T::constant(s * factor)).collect() })
}

/// `convolve`: the sum as written; `mode` is a member of `ConvolutionMode`.
pub fn convolve<T: Elem>(x: &Tens<T>, y: &Tens<T>, mode: &str) -> Result<Tens<T>, Text> {
    let ([n], [m]) = (&x.shape[..], &y.shape[..]) else {
        return Err(text!(
            "`convolve` takes two vectors, not shapes ${a} and ${b}",
            a = format!("{:?}", x.shape),
            b = format!("{:?}", y.shape)
        ));
    };
    let (n, m) = (*n, *m);
    if n == 0 || m == 0 {
        return Err(text!("a convolution with no elements"));
    }
    let (from, count) = match mode {
        "CmFull" => (0, n + m - 1),
        "CmSame" => ((n.min(m) - 1) / 2, n.max(m)),
        "CmValid" => (n.min(m) - 1, n.abs_diff(m) + 1),
        _ => return Err(text!("${mode} is not a mode of a convolution", mode)),
    };
    let mut data = Vec::with_capacity(count);
    for at in from..from + count {
        let mut sum = T::constant(0.0);
        for k in at.saturating_sub(m - 1)..=at.min(n - 1) {
            sum = sum.add(&x.data[k].mul(&y.data[at - k])?)?;
        }
        data.push(sum);
    }
    Ok(Tens { shape: vec![count], data })
}

/// `autocorr`: the correlations with itself at the distances from 0 to `lags`.
pub fn autocorrelation<T: Elem>(x: &Tens<T>, lags: usize) -> Result<Tens<T>, Text> {
    let [n] = x.shape[..] else {
        return Err(text!("`autocorr` takes a vector, not an array of shape ${shape}", shape = format!("{:?}", x.shape)));
    };
    if lags >= n {
        return Err(text!("${lags} lags of a signal of ${size} elements", lags, size = n));
    }
    let mut sum = T::constant(0.0);
    for v in &x.data {
        sum = sum.add(v)?;
    }
    let mean = sum.div(&T::constant(n as f64))?;
    let first = x.data[0].as_constant();
    // a constant has no digits of its own in x − x̄
    if first.is_some() && x.data.iter().all(|v| v.as_constant() == first) {
        return Ok(Tens { shape: vec![lags + 1], data: vec![T::constant(f64::NAN); lags + 1] });
    }
    let d: Vec<T> = x.data.iter().map(|v| v.sub(&mean)).collect::<Result<_, _>>()?;
    let product = |k: usize| -> Result<T, Text> {
        let mut sum = T::constant(0.0);
        for t in 0..n - k {
            sum = sum.add(&d[t].mul(&d[t + k])?)?;
        }
        Ok(sum)
    };
    let whole = product(0)?;
    let data = (0..=lags).map(|k| product(k)?.div(&whole)).collect::<Result<_, _>>()?;
    Ok(Tens { shape: vec![lags + 1], data })
}
