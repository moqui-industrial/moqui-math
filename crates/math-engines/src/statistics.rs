//! Statistics of weighted observations (Language.md 8.4, M4): means, moments, quantiles, covariances, counts. A weight
//! says how many times its observation counts. A value that is not a number makes the result not a number, unless its
//! weight is 0.

use crate::Text;
use crate::eval::{Elem, Func, Tens};
use crate::text;

/// The two conventions that a quantile takes together: where it reads among the ordered observations (h, from
/// their number and the part asked), and what it makes of the two elements around h.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Quantile {
    /// h = n p + α + p (1 − α − β) − 1, on a straight line between its two elements.
    Line {
        alpha: f64,
        beta: f64,
    },
    Lower,
    Higher,
    Midpoint,
    InvertedCdf,
}

impl Quantile {
    /// The convention of a member of `QuantileMethod`.
    pub fn of(enum_id: &str) -> Option<Self> {
        let line = |a| Self::Line { alpha: a, beta: a };
        Some(match enum_id {
            "QmLinear" => line(1.0),
            "QmHazen" => line(0.5),
            "QmWeibull" => line(0.0),
            "QmMedianUnbiased" => line(1.0 / 3.0),
            "QmLower" => Self::Lower,
            "QmHigher" => Self::Higher,
            "QmMidpoint" => Self::Midpoint,
            "QmInvertedCdf" => Self::InvertedCdf,
            _ => return None,
        })
    }

    /// The two positions read among `n` ordered observations, and the part of the way from the first to the second.
    fn at(self, n: f64, p: f64) -> (f64, f64, f64) {
        // (n − 1) p and n p are computed with a rounding: next to a whole number they are that number
        let near = |h: f64| {
            let whole = h.round();
            let h = if (h - whole).abs() <= 4.0 * f64::EPSILON * n.max(1.0) {
                whole
            } else {
                h
            };
            h.clamp(0.0, n - 1.0)
        };
        let h = near((n - 1.0) * p);
        match self {
            Self::Line { alpha, beta } => {
                let h = near(n * p + alpha + p * (1.0 - alpha - beta) - 1.0);
                (h.floor(), h.ceil(), h - h.floor())
            }
            Self::Lower => (h.floor(), h.floor(), 0.0),
            Self::Higher => (h.ceil(), h.ceil(), 0.0),
            Self::Midpoint => (h.floor(), h.ceil(), 0.5),
            Self::InvertedCdf => {
                let h = (near(n * p - 1.0)).ceil();
                (h, h, 0.0)
            }
        }
    }
}

/// What a reduction computes of the observations it takes together.
#[derive(Clone, Copy, Debug)]
pub enum Statistic {
    Mean,
    Variance { correction: f64 },
    Quantile { p: f64, how: Quantile },
    Moment { order: u32, standardized: bool },
}

/// The observations with their weights, without those of weight 0 (Language.md 8.4).
struct Observed<T> {
    x: Vec<T>,
    w: Vec<T>,
}

fn value<T: Elem>(x: &T) -> Result<f64, Text> {
    x.primal()
        .ok_or_else(|| text!("a statistic of expressions of the unknowns"))
}

fn not_a_number<T: Elem>() -> T {
    T::constant(f64::NAN)
}

fn weight_of<T: Elem>(w: &T) -> Result<f64, Text> {
    let v = value(w)?;
    if !v.is_finite() || v < 0.0 {
        return Err(text!("the weight ${weight} is not a number from 0 on", weight = v));
    }
    Ok(v)
}

fn sum<T: Elem>(items: impl Iterator<Item = Result<T, Text>>) -> Result<T, Text> {
    let mut acc = T::constant(0.0);
    for x in items {
        acc = acc.add(&x?)?;
    }
    Ok(acc)
}

impl<T: Elem> Observed<T> {
    fn new(items: impl Iterator<Item = (T, Option<T>)>) -> Result<Self, Text> {
        let mut out = Self {
            x: Vec::new(),
            w: Vec::new(),
        };
        for (x, w) in items {
            let w = match w {
                Some(w) => {
                    // 0 · NaN is not 0, nor 0 · ∞: the observation is left out, not multiplied; a weight 0 that moves
                    // with an unknown stays, for its derivative
                    let none = weight_of(&w)? == 0.0;
                    if none && (w.as_constant() == Some(0.0) || !value(&x)?.is_finite()) {
                        continue;
                    }
                    w
                }
                None => T::constant(1.0),
            };
            out.x.push(x);
            out.w.push(w);
        }
        Ok(out)
    }

    fn total(&self) -> Result<T, Text> {
        sum(self.w.iter().cloned().map(Ok))
    }

    /// Σ wᵢ and xᵢ − x̄. The values are taken from the first one that counts: those of a constant are exactly 0.
    fn centred(&self) -> Result<(T, Vec<T>), Text> {
        let total = self.total()?;
        let mut counted = self
            .x
            .iter()
            .zip(&self.w)
            .filter(|(_, w)| w.primal().is_some_and(|w| w > 0.0));
        let Some(first) = counted.next().map(|(x, _)| x).or(self.x.first()) else {
            return Ok((total, Vec::new()));
        };
        let from_first = self.x.iter().map(|x| x.sub(first)).collect::<Result<Vec<T>, Text>>()?;
        let shift = sum(from_first.iter().zip(&self.w).map(|(d, w)| d.mul(w)))?.div(&total)?;
        let deviations = from_first.iter().map(|d| d.sub(&shift)).collect::<Result<_, Text>>()?;
        Ok((total, deviations))
    }

    fn statistic(&self, what: Statistic) -> Result<T, Text> {
        match what {
            Statistic::Mean => sum(self.x.iter().zip(&self.w).map(|(x, w)| x.mul(w)))?.div(&self.total()?),
            Statistic::Variance { correction } => {
                let (total, d) = self.centred()?;
                over(
                    sum(d.iter().zip(&self.w).map(|(d, w)| d.mul(d)?.mul(w)))?,
                    &total,
                    correction,
                )
            }
            Statistic::Moment { order, standardized } => {
                let (total, d) = self.centred()?;
                let moment = |k: u32| {
                    over(
                        sum(d.iter().zip(&self.w).map(|(d, w)| power(d, k)?.mul(w)))?,
                        &total,
                        0.0,
                    )
                };
                let m = moment(order)?;
                if !standardized {
                    return Ok(m);
                }
                m.div(&power(&moment(2)?.apply(Func::Sqrt)?, order)?)
            }
            Statistic::Quantile { p, how } => self.quantile(p, how),
        }
    }

    fn quantile(&self, p: f64, how: Quantile) -> Result<T, Text> {
        let mut order: Vec<(f64, f64, usize)> = Vec::with_capacity(self.x.len());
        for (i, (x, w)) in self.x.iter().zip(&self.w).enumerate() {
            let (v, w) = (value(x)?, weight_of(w)?);
            if w.fract() != 0.0 {
                return Err(text!(
                    "the weight ${weight} of a quantile is not a whole number",
                    weight = w
                ));
            }
            if w > 0.0 {
                if v.is_nan() {
                    return Ok(not_a_number());
                }
                order.push((v, w, i));
            }
        }
        let n: f64 = order.iter().map(|(_, w, _)| w).sum();
        if n == 0.0 {
            return Ok(not_a_number());
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (low, high, part) = how.at(n, p);
        let read = |position: f64| {
            let mut before = 0.0;
            for (_, w, i) in &order {
                before += w;
                if position < before {
                    return &self.x[*i];
                }
            }
            &self.x[order[order.len() - 1].2]
        };
        let (a, b) = (read(low), read(high));
        if part == 0.0 {
            return Ok(a.clone());
        }
        // between two elements of opposite signs b − a may be beyond the numbers, (1 − t) a + t b is not
        if value(a)? < 0.0 && value(b)? > 0.0 {
            return a.mul(&T::constant(1.0 - part))?.add(&b.mul(&T::constant(part))?);
        }
        a.add(&b.sub(a)?.mul(&T::constant(part))?)
    }
}

/// `x / (total − correction)`, not a number where there are too few observations.
fn over<T: Elem>(x: T, total: &T, correction: f64) -> Result<T, Text> {
    let left = total.sub(&T::constant(correction))?;
    if value(&left)? <= 0.0 {
        return Ok(not_a_number());
    }
    x.div(&left)
}

fn power<T: Elem>(x: &T, k: u32) -> Result<T, Text> {
    let mut out = x.clone();
    for _ in 1..k {
        out = out.mul(x)?;
    }
    Ok(out)
}

/// The variance of `l`, each element once.
pub fn variance<T: Elem>(l: &[T], correction: f64) -> Result<T, Text> {
    Observed::new(l.iter().map(|x| (x.clone(), None)))?.statistic(Statistic::Variance { correction })
}

/// A statistic of every element (`axis` none) or along one axis, which stays with length 1 when `keep`.
pub fn reduce<T: Elem>(
    x: &Tens<T>,
    weights: Option<&Tens<T>>,
    axis: Option<usize>,
    keep: bool,
    what: Statistic,
) -> Result<Tens<T>, Text> {
    if let Some(w) = weights
        && w.shape != x.shape
        && axis.is_none_or(|a| w.shape != [x.shape[a]])
    {
        return Err(text!(
            "weights of shape ${weights} for an operand of shape ${shape}: one for each element, or for each position of the axis `dim`",
            weights = format!("{:?}", w.shape),
            shape = format!("{:?}", x.shape)
        ));
    }
    let (outer, size, inner) = match axis {
        None => (1, x.data.len(), 1),
        Some(a) => (
            x.shape[..a].iter().product(),
            x.shape[a],
            x.shape[a + 1..].iter().product(),
        ),
    };
    let mut data = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        for i in 0..inner {
            let items = (0..size).map(|s| {
                let at = (o * size + s) * inner + i;
                let w = weights.map(|w| w.data[if w.shape == x.shape { at } else { s }].clone());
                (x.data[at].clone(), w)
            });
            data.push(Observed::new(items)?.statistic(what)?);
        }
    }
    let shape = match axis {
        None if keep => vec![1; x.shape.len()],
        None => Vec::new(),
        Some(a) => {
            let mut s = x.shape.clone();
            if keep {
                s[a] = 1;
            } else {
                s.remove(a);
            }
            s
        }
    };
    Ok(Tens { shape, data })
}

/// The covariances of the variables of a matrix with its observations along the axis `dim`, or (`correction` none) their
/// correlations.
pub fn covariance<T: Elem>(
    x: &Tens<T>,
    weights: Option<&Tens<T>>,
    dim: usize,
    correction: Option<f64>,
) -> Result<Tens<T>, Text> {
    let [rows, cols] = x.shape[..] else {
        return Err(text!(
            "observations of shape ${shape}: a matrix, one observation for each position of the axis `dim`",
            shape = format!("{:?}", x.shape)
        ));
    };
    let (n, p) = if dim == 0 { (rows, cols) } else { (cols, rows) };
    if let Some(w) = weights
        && w.shape != [n]
    {
        return Err(text!(
            "weights of shape ${weights}: one for each of the ${count} observations",
            weights = format!("{:?}", w.shape),
            count = n
        ));
    }
    let at = |i: usize, j: usize| &x.data[if dim == 0 { i * cols + j } else { j * cols + i }];
    // an observation of weight 0 goes whole, if one of its values is missing
    let mut kept = Vec::with_capacity(n);
    for i in 0..n {
        let mut whole = true;
        for j in 0..p {
            whole &= value(at(i, j))?.is_finite();
        }
        if whole || weights.map_or(Ok(1.0), |w| weight_of(&w.data[i]))? != 0.0 {
            kept.push(i);
        }
    }
    let mut columns = Vec::with_capacity(p);
    let mut total = T::constant(0.0);
    let mut w = Vec::new();
    for j in 0..p {
        let o = Observed::new(
            kept.iter()
                .map(|&i| (at(i, j).clone(), weights.map(|w| w.data[i].clone()))),
        )?;
        let (sum, deviations) = o.centred()?;
        (total, w) = (sum, o.w);
        columns.push(deviations);
    }
    let mut data = vec![T::constant(0.0); p * p];
    for j in 0..p {
        for k in 0..=j {
            let products = columns[j]
                .iter()
                .zip(&columns[k])
                .zip(&w)
                .map(|((a, b), w)| a.mul(b)?.mul(w));
            let c = over(sum(products)?, &total, correction.unwrap_or(0.0))?;
            (data[j * p + k], data[k * p + j]) = (c.clone(), c);
        }
    }
    if correction.is_none() {
        let deviation = (0..p)
            .map(|j| data[j * p + j].apply(Func::Sqrt))
            .collect::<Result<Vec<T>, Text>>()?;
        for j in 0..p {
            for k in 0..p {
                let both = deviation[j].mul(&deviation[k])?;
                data[j * p + k] = if j == k && value(&both)? > 0.0 {
                    T::constant(1.0)
                } else {
                    data[j * p + k].div(&both)?
                };
            }
        }
    }
    Ok(Tens {
        shape: vec![p, p],
        data,
    })
}

/// The weights of the elements between each edge and the next, or with `density` their part over the width.
pub fn histogram<T: Elem>(
    x: &Tens<T>,
    edges: &Tens<T>,
    weights: Option<&Tens<T>>,
    density: bool,
) -> Result<Tens<T>, Text> {
    let e = edges.data.iter().map(value).collect::<Result<Vec<f64>, Text>>()?;
    if edges.shape.len() != 1 || e.len() < 2 || e.iter().any(|x| !x.is_finite()) || e.windows(2).any(|p| p[0] >= p[1]) {
        return Err(text!("the edges are not two or more increasing numbers"));
    }
    if let Some(w) = weights
        && w.shape != x.shape
    {
        return Err(text!(
            "weights of shape ${weights} for an operand of shape ${shape}: one for each element, or for each position of the axis `dim`",
            weights = format!("{:?}", w.shape),
            shape = format!("{:?}", x.shape)
        ));
    }
    let bins = e.len() - 1;
    let mut data = vec![T::constant(0.0); bins];
    for (i, x) in x.data.iter().enumerate() {
        let (v, w) = (
            value(x)?,
            weights.map_or_else(|| T::constant(1.0), |w| w.data[i].clone()),
        );
        if v.is_nan() {
            if weight_of(&w)? == 0.0 {
                continue;
            }
            return Err(text!(
                "the element ${position} is not a number: no interval of a histogram has it, unless its weight is 0",
                position = i + 1
            ));
        }
        weight_of(&w)?;
        // the edges up to v: the last one closes the last interval
        let k = if v == e[bins] {
            bins
        } else {
            e.partition_point(|edge| *edge <= v)
        };
        if (1..=bins).contains(&k) {
            data[k - 1] = data[k - 1].add(&w)?;
        }
    }
    if density {
        let total = sum(data.iter().cloned().map(Ok))?;
        for (k, c) in data.iter_mut().enumerate() {
            *c = c.div(&total.mul(&T::constant(e[k + 1] - e[k]))?)?;
        }
    }
    Ok(Tens {
        shape: vec![bins],
        data,
    })
}

/// The windows of `length` elements along `axis`, one every `step`, their elements on a new last axis.
pub fn windows<T: Elem>(x: &Tens<T>, axis: usize, length: usize, step: usize) -> Result<Tens<T>, Text> {
    let size = x.shape[axis];
    if length == 0 || step == 0 || length > size {
        return Err(text!(
            "windows of ${length} elements, one every ${step}, along an axis of length ${size}",
            length,
            step,
            size
        ));
    }
    let count = (size - length) / step + 1;
    let outer: usize = x.shape[..axis].iter().product();
    let inner: usize = x.shape[axis + 1..].iter().product();
    let mut data = Vec::with_capacity(outer * count * inner * length);
    for o in 0..outer {
        for c in 0..count {
            for i in 0..inner {
                data.extend((0..length).map(|l| x.data[(o * size + c * step + l) * inner + i].clone()));
            }
        }
    }
    let mut shape = x.shape.clone();
    shape[axis] = count;
    shape.push(length);
    Ok(Tens { shape, data })
}
