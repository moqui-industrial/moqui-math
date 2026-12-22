//! Digital filters (Language.md 8.4): the designs of numeris (Butterworth, Chebyshev), carried to a band, those by a
//! window, what a filter gives of a signal, once or there and back, and its response.

use crate::eval::{Elem, Tens};
use crate::{Text, signal, text};
use num_complex::Complex64;
use numeris::control::{
    BiquadCascade, butterworth_highpass, butterworth_lowpass, chebyshev1_highpass, chebyshev1_lowpass,
};
use std::f64::consts::PI;

/// The numbers of a second-order section: b₀ b₁ b₂ 1 a₁ a₂, as scipy's `sos`.
pub const COLUMNS: usize = 6;
/// The largest order of a design.
const LARGEST: usize = 24;

/// What a filter lets through, with the ends of its band in parts of the rate, above 0 and below 1/2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Band {
    Low(f64),
    High(f64),
    Pass(f64, f64),
    Stop(f64, f64),
}

impl Band {
    /// The band of a member of `FilterKind`, from the frequencies and the rate as given.
    pub fn of(kind: &str, edges: &[f64], rate: f64) -> Result<Self, Text> {
        if !(rate.is_finite() && rate > 0.0) {
            return Err(text!("the rate ${rate} of the samples is not a number above 0", rate));
        }
        if let Some(f) = edges.iter().find(|f| !(**f > 0.0 && **f < rate / 2.0)) {
            return Err(text!(
                "the frequency ${frequency} is not between 0 and ${half}, half the rate of the samples",
                frequency = f,
                half = rate / 2.0
            ));
        }
        Ok(match (kind, edges) {
            ("FkLowpass", [f]) => Self::Low(f / rate),
            ("FkHighpass", [f]) => Self::High(f / rate),
            ("FkBandpass", [a, b]) if a < b => Self::Pass(a / rate, b / rate),
            ("FkBandstop", [a, b]) if a < b => Self::Stop(a / rate, b / rate),
            (_, [a, b]) if a >= b => {
                return Err(text!("the band from ${from} to ${to} is empty", from = a, to = b));
            }
            _ => {
                return Err(text!(
                    "${count} frequencies: a lowpass or a highpass has one, a band has two",
                    count = edges.len()
                ));
            }
        })
    }
}

type Section = [f64; COLUMNS];

/// The sections of numeris for an order that is known at the run: their number is a constant of its types.
fn sections(order: usize, ripple: Option<f64>, high: bool, cutoff: f64) -> Result<Vec<Section>, Text> {
    fn rows<const N: usize>(c: BiquadCascade<f64, N>) -> Vec<Section> {
        let row = |s: &numeris::control::Biquad<f64>| {
            let (b, a) = s.coefficients();
            [b[0], b[1], b[2], a[0], a[1], a[2]]
        };
        c.sections.iter().map(row).collect()
    }
    macro_rules! of_order {
        ($($n:literal)*) => {
            match order.div_ceil(2) {
                $($n => match (ripple, high) {
                    (None, false) => butterworth_lowpass::<f64, $n>(order, cutoff, 1.0),
                    (None, true) => butterworth_highpass::<f64, $n>(order, cutoff, 1.0),
                    (Some(r), false) => chebyshev1_lowpass::<f64, $n>(order, r, cutoff, 1.0),
                    (Some(r), true) => chebyshev1_highpass::<f64, $n>(order, r, cutoff, 1.0),
                }
                .map(rows)
                .map_err(|e| text!("the filter cannot be designed: ${reason}", reason = e.to_string())),)*
                _ => Err(text!("the order ${order} of a filter is not a whole number from 1 to ${most}", order, most = LARGEST)),
            }
        };
    }
    of_order!(1 2 3 4 5 6 7 8 9 10 11 12)
}

/// z⁻¹ for a frequency in parts of the rate.
fn delay(f: f64) -> Complex64 {
    Complex64::from_polar(1.0, -2.0 * PI * f)
}

fn section_at(s: &Section, d: Complex64) -> Complex64 {
    (s[0] + d * (s[1] + d * s[2])) / (s[3] + d * (s[4] + d * s[5]))
}

/// The two roots of 1 + a₁ z⁻¹ + a₂ z⁻² in z, or the one of 1 + a₁ z⁻¹.
fn poles(s: &Section) -> Vec<Complex64> {
    if s[5] == 0.0 {
        return vec![Complex64::new(-s[4], 0.0)];
    }
    let half = -s[4] / 2.0;
    let root = Complex64::new(half * half - s[5], 0.0).sqrt();
    vec![half + root, half - root]
}

/// A design of Butterworth, or of Chebyshev with a `ripple` in decibel, as its sections one after the other.
pub fn design(order: f64, ripple: Option<f64>, band: Band) -> Result<Vec<f64>, Text> {
    if order.fract() != 0.0 || order < 1.0 || order > LARGEST as f64 {
        return Err(text!(
            "the order ${order} of a filter is not a whole number from 1 to ${most}",
            order,
            most = LARGEST
        ));
    }
    if let Some(r) = ripple.filter(|r| !(r.is_finite() && *r > 0.0)) {
        return Err(text!(
            "the ripple ${ripple} of a filter is not a number of decibel above 0",
            ripple = r
        ));
    }
    let n = order as usize;
    let (a, b, stop) = match band {
        Band::Low(f) => return Ok(sections(n, ripple, false, f)?.concat()),
        Band::High(f) => return Ok(sections(n, ripple, true, f)?.concat()),
        Band::Pass(a, b) => (a, b, false),
        Band::Stop(a, b) => (a, b, true),
    };
    // The lowpass that ends at a quarter of the rate is the one of the books, that ends at 1: s = (z − 1) / (z + 1). Its
    // poles go to the band by s → (s² + ω²) / (w s), or the inverse of that for a band that is stopped.
    let (low, high) = ((PI * a).tan(), (PI * b).tan());
    let (w, square) = (high - low, low * high);
    let lowpass = sections(n, ripple, false, 0.25)?;
    let mut out: Vec<Section> = Vec::with_capacity(n);
    let mut add = |z: Complex64, other: Complex64| {
        // the zeros: at 0 and at half the rate, or at the middle of the band
        let zeros = match stop {
            false => [1.0, 0.0, -1.0],
            true => [1.0, -2.0 * (1.0 - square) / (1.0 + square), 1.0],
        };
        out.push([zeros[0], zeros[1], zeros[2], 1.0, -(z + other).re, (z * other).re]);
    };
    for s in &lowpass {
        for z in poles(s) {
            let p = (z - 1.0) / (z + 1.0);
            let p = if stop { w / (2.0 * p) } else { p * w / 2.0 };
            let root = (p * p - square).sqrt();
            let [first, second] = [p + root, p - root].map(|s| (1.0 + s) / (1.0 - s));
            // of a pair of conjugate poles the first gives two pairs, the other would give the same ones
            if z.im > 0.0 {
                add(first, first.conj());
                add(second, second.conj());
            } else if z.im == 0.0 {
                add(first, second);
            }
        }
    }
    // the gain is that of the lowpass at 0, found in the middle of the band, or at 0 where a band is stopped
    let gain: f64 = lowpass
        .iter()
        .map(|s| section_at(s, Complex64::new(1.0, 0.0)).re)
        .product();
    let at = delay(if stop { 0.0 } else { square.sqrt().atan() / PI });
    for s in &mut out {
        let unit = section_at(s, at).norm();
        s[..3].iter_mut().for_each(|v| *v /= unit);
    }
    out[0][..3].iter_mut().for_each(|v| *v *= gain);
    Ok(out.concat())
}

/// `firwin`: the ideal response cut by a window, 1 in the middle of what it lets through.
pub fn window_design(taps: f64, band: Band, window: &str) -> Result<Vec<f64>, Text> {
    if taps.fract() != 0.0 || !(1.0..=1e6).contains(&taps) {
        return Err(text!(
            "the ${taps} coefficients of a filter are not a whole number from 1",
            taps
        ));
    }
    let n = taps as usize;
    let (parts, whole): (&[(f64, f64)], f64) = match band {
        Band::Low(f) => (&[(0.0, f)], 0.0),
        Band::High(f) => (&[(f, 0.5)], 0.5),
        Band::Pass(a, b) => (&[(a, b)], (a + b) / 2.0),
        Band::Stop(a, b) => (&[(0.0, a), (b, 0.5)], 0.0),
    };
    if n.is_multiple_of(2) && matches!(band, Band::High(_) | Band::Stop(..)) {
        return Err(text!(
            "${taps} coefficients: an even number of them gives 0 at half the rate, which a highpass or a stopped band lets through",
            taps
        ));
    }
    let w = signal::window(window, n, false).ok_or_else(|| text!("${window} is not a window", window))?;
    // 2 f sin(2π f m) / (2π f m)
    let ideal = |f: f64, m: f64| {
        if m == 0.0 {
            2.0 * f
        } else {
            (2.0 * PI * f * m).sin() / (PI * m)
        }
    };
    let middle = (n - 1) as f64 / 2.0;
    let h: Vec<f64> = (0..n)
        .map(|k| {
            let m = k as f64 - middle;
            w[k] * parts.iter().map(|(a, b)| ideal(*b, m) - ideal(*a, m)).sum::<f64>()
        })
        .collect();
    let sum: f64 = h
        .iter()
        .enumerate()
        .map(|(k, v)| v * (2.0 * PI * whole * (k as f64 - middle)).cos())
        .sum();
    Ok(h.into_iter().map(|v| v / sum).collect())
}

/// A filter as it is given: its sections, a matrix of six columns, or the coefficients of a sum, a vector.
pub enum Filter {
    Sections(Vec<Section>),
    Sum(Vec<f64>),
}

impl Filter {
    pub fn of(shape: &[usize], data: &[f64]) -> Result<Self, Text> {
        if let Some(v) = data.iter().find(|v| !v.is_finite()) {
            return Err(text!(
                "the coefficient ${value} of a filter is not a finite number",
                value = v
            ));
        }
        match shape {
            [n] if *n > 0 => Ok(Self::Sum(data.to_vec())),
            [n, COLUMNS] if *n > 0 => {
                let rows: Vec<Section> = data.chunks(COLUMNS).map(|r| r.try_into().expect("six")).collect();
                match rows.iter().any(|r| r[3] != 1.0) {
                    true => Err(text!("the fourth number of a section of a filter is not 1")),
                    false => Ok(Self::Sections(rows)),
                }
            }
            _ => Err(text!(
                "an array of shape ${shape} is not a filter: sections in rows of 6, or a vector of coefficients",
                shape = format!("{shape:?}")
            )),
        }
    }

    /// The response at a frequency in parts of the rate.
    pub fn response(&self, f: f64) -> Complex64 {
        let d = delay(f);
        match self {
            Self::Sections(rows) => rows.iter().map(|s| section_at(s, d)).product(),
            Self::Sum(h) => h.iter().rev().fold(Complex64::new(0.0, 0.0), |sum, v| sum * d + v),
        }
    }

    /// The filter over a lane; with `settled`, as if the first sample had always been there.
    fn over<T: Elem>(&self, x: Vec<T>, settled: bool) -> Result<Vec<T>, Text> {
        let times = |v: &T, k: f64| v.mul(&T::constant(k));
        match self {
            Self::Sum(h) => (0..x.len())
                .map(|n| {
                    let mut sum = T::constant(0.0);
                    for (k, c) in h.iter().enumerate() {
                        if k <= n {
                            sum = sum.add(&times(&x[n - k], *c)?)?;
                        } else if settled {
                            sum = sum.add(&times(&x[0], *c)?)?;
                        }
                    }
                    Ok(sum)
                })
                .collect(),
            Self::Sections(rows) => {
                let mut x = x;
                for [b0, b1, b2, _, a1, a2] in rows {
                    // the state that a constant input leaves
                    let (mut s1, mut s2) = (T::constant(0.0), T::constant(0.0));
                    if settled && let Some(first) = x.first() {
                        let y = (b0 + b1 + b2) / (1.0 + a1 + a2);
                        s2 = times(first, b2 - a2 * y)?;
                        s1 = times(first, b1 - a1 * y + b2 - a2 * y)?;
                    }
                    for v in &mut x {
                        let y = times(v, *b0)?.add(&s1)?;
                        s1 = times(v, *b1)?.sub(&times(&y, *a1)?)?.add(&s2)?;
                        s2 = times(v, *b2)?.sub(&times(&y, *a2)?)?;
                        *v = y;
                    }
                }
                Ok(x)
            }
        }
    }

    /// How many samples are added at each end before the filter goes there and back: scipy's.
    fn margin(&self) -> usize {
        3 * match self {
            Self::Sum(h) => h.len(),
            Self::Sections(rows) => {
                let without = |k: usize| rows.iter().filter(|r| r[k] == 0.0).count();
                2 * rows.len() + 1 - without(2).min(without(5))
            }
        }
    }

    /// `filter`, or `filtfilt` with `back`, over the last axis of `x`.
    pub fn apply<T: Elem>(&self, x: &Tens<T>, back: bool) -> Result<Tens<T>, Text> {
        let Some(axis) = x.shape.len().checked_sub(1) else {
            return Err(text!("a filter takes a signal, not a number"));
        };
        let size = x.shape[axis];
        let margin = self.margin();
        if back && size <= margin {
            return Err(text!(
                "a signal of ${size} samples: there and back this filter takes more than ${least}",
                size,
                least = margin
            ));
        }
        signal::lanes((&x.shape, &x.data), axis, size, |lane| {
            if !back {
                return self.over(lane, false);
            }
            // the signal goes on beyond its ends turned about them: 2 x₁ − x₁₊ₖ
            let turned = |end: &T, v: &T| end.add(end)?.sub(v);
            let last = &lane[size - 1];
            let mut long = Vec::with_capacity(size + 2 * margin);
            for k in (1..=margin).rev() {
                long.push(turned(&lane[0], &lane[k])?);
            }
            long.extend(lane.iter().cloned());
            for k in 1..=margin {
                long.push(turned(last, &lane[size - 1 - k])?);
            }
            for _ in 0..2 {
                long = self.over(long, true)?;
                long.reverse();
            }
            Ok(long[margin..margin + size].to_vec())
        })
    }
}
