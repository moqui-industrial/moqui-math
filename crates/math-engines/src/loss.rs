//! The losses (Language.md 8.4): what a model says against what it should say.

use crate::eval::{Elem, Func, Tens, log_softmax, point};
use crate::{MathError, Text, text};

/// What is given of the terms of a loss: a member of `LossReduction`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reduction {
    Mean,
    Sum,
    Each,
}

impl Reduction {
    /// The mean when it is left out.
    pub fn of(member: Option<&str>) -> Option<Self> {
        Some(match member {
            None | Some("LrMean") => Self::Mean,
            Some("LrSum") => Self::Sum,
            Some("LrNone") => Self::Each,
            Some(_) => return None,
        })
    }

    /// The terms, their sum, or their sum over `count`.
    fn give<T: Elem>(self, terms: Tens<T>, count: &T) -> Result<Tens<T>, Text> {
        if self == Self::Each {
            return Ok(terms);
        }
        let sum = total(&terms.data)?;
        Ok(Tens::scalar(match self {
            Self::Mean => sum.div(count)?,
            _ => sum,
        }))
    }
}

fn total<T: Elem>(items: &[T]) -> Result<T, Text> {
    items.iter().try_fold(T::constant(0.0), |acc, x| acc.add(x))
}

/// Two operands of one shape: the broadcast of N × 1 against N would compare every pair.
pub fn same_shape(operation: &str, said: &[usize], target: &[usize]) -> Result<(), Text> {
    if said == target {
        return Ok(());
    }
    Err(text!(
        "`${operation}`: shapes ${a} and ${b} are not the same: one target for each value",
        operation,
        a = format!("{said:?}"),
        b = format!("{target:?}")
    ))
}

/// A loss of one term for each element: `TtLossMse`, `TtLossL1`, `TtLossBceWithLogits`.
pub fn each<T: Elem>(operation: &str, said: &Tens<T>, target: &Tens<T>, reduction: Reduction) -> Result<Tens<T>, Text> {
    same_shape(operation, &said.shape, &target.shape)?;
    let one = T::constant(1.0);
    let term = |x: &T, y: &T| -> Result<T, Text> {
        match operation {
            "TtLossMse" => {
                let d = x.sub(y)?;
                d.mul(&d)
            }
            "TtLossL1" => x.sub(y)?.apply(Func::Abs),
            // ln(1 + eˣ) − x y, without a large number taken from another: x (1 − y) + ln(1 + e⁻ˣ) for x > 0
            _ => {
                if point(x)? > 0.0 {
                    let tail = T::constant(0.0).sub(x)?.apply(Func::Exp)?.apply(Func::Log1p)?;
                    x.mul(&one.sub(y)?)?.add(&tail)
                } else {
                    x.apply(Func::Exp)?.apply(Func::Log1p)?.sub(&x.mul(y)?)
                }
            }
        }
    };
    let terms = said.data.iter().zip(&target.data).map(|(x, y)| term(x, y));
    let count = T::constant(said.data.len() as f64);
    let terms = Tens {
        shape: said.shape.clone(),
        data: terms.collect::<Result<_, _>>()?,
    };
    reduction.give(terms, &count)
}

/// How the scores of `cross_entropy` are laid out: the examples before the axis of the classes, the classes, the places
/// after it. The classes are the second axis, the only one of a vector.
pub struct Classes {
    pub axis: usize,
    pub outer: usize,
    pub count: usize,
    pub inner: usize,
    /// The shape without the axis of the classes: that of the positions, and of the terms.
    pub rest: Vec<usize>,
    /// The first class as a target writes it: 1, or 0 for a target in 𝔹 (false and true).
    pub first: usize,
    /// The loss, for its messages.
    pub operation: &'static str,
}

impl Classes {
    pub fn of(scores: &[usize]) -> Result<Self, Text> {
        let axis = match scores.len() {
            0 => {
                return Err(text!(
                    "`cross_entropy` takes the score of each class: an operand without axes has none"
                ));
            }
            1 => 0,
            _ => 1,
        };
        let mut rest = scores.to_vec();
        let count = rest.remove(axis);
        Ok(Self {
            axis,
            outer: scores[..axis].iter().product(),
            count,
            inner: scores[axis + 1..].iter().product(),
            rest,
            first: 1,
            operation: "TtLossCrossEntropy",
        })
    }

    /// The same classes for a target in 𝔹, whose classes are 0 and 1 (Language.md 8.4, losses).
    pub fn of_boolean(self, boolean: bool) -> Self {
        Self {
            first: if boolean { 0 } else { 1 },
            ..self
        }
    }

    /// Whether the target holds positions of classes; else, with the shape of the scores, their probabilities.
    pub fn positions(&self, scores: &[usize], target: &[usize]) -> Result<bool, Text> {
        if target == self.rest {
            Ok(true)
        } else if target == scores {
            Ok(false)
        } else {
            Err(text!(
                "`cross_entropy`: a target of shape ${target} for scores of shape ${scores}: it has the shape ${rest}, the position of each class, or that of the scores, their probabilities",
                target = format!("{target:?}"),
                scores = format!("{scores:?}"),
                rest = format!("{:?}", self.rest)
            ))
        }
    }

    pub fn weights(&self, weights: &[usize]) -> Result<(), Text> {
        if weights == [self.count] {
            return Ok(());
        }
        Err(text!(
            "`cross_entropy`: weights of shape ${weights} for ${count} classes: one for each class",
            weights = format!("{weights:?}"),
            count = self.count
        ))
    }

    /// The class, 0-based, that the target `value` names (`first` is the first).
    pub fn at(&self, value: Option<f64>, id: &str) -> Result<usize, MathError> {
        let (first, last) = (self.first as f64, (self.count + self.first) as f64 - 1.0);
        match value {
            Some(k) if k.fract() == 0.0 && k >= first && k <= last => Ok((k - first) as usize),
            other => Err(MathError::coded(
                "E019",
                text!(
                    "Transformation ${id} (${operation}): the target ${bad} is not the position of a class, from ${first} to ${last}",
                    id,
                    operation = self.operation,
                    bad = other.map_or_else(|| "of an unknown".to_string(), |k| k.to_string()),
                    first = self.first,
                    last = last
                ),
                id,
            )),
        }
    }
}

/// `label_smoothing`, from 0 to 1.
pub fn smoothing(value: f64) -> Result<f64, Text> {
    if (0.0..=1.0).contains(&value) {
        return Ok(value);
    }
    Err(text!("`label_smoothing` is ${value}, not from 0 to 1", value))
}

/// The probability of `Dropout`, from 0 to 1.
pub fn dropped(p: f64) -> Result<f64, Text> {
    if (0.0..=1.0).contains(&p) {
        return Ok(p);
    }
    Err(text!("the probability ${p} of `Dropout` is not from 0 to 1", p))
}

/// `cross_entropy`: −Σ_c w_c t_c ln softmax(z)_c.
pub fn cross_entropy<T: Elem>(
    id: &str,
    scores: &Tens<T>,
    target: &Tens<T>,
    weights: Option<&Tens<T>>,
    smoothing: f64,
    reduction: Reduction,
    boolean: bool,
) -> Result<Tens<T>, MathError> {
    let shape = |m: Text| MathError::coded("E014", m, id);
    let classes = Classes::of(&scores.shape).map_err(shape)?.of_boolean(boolean);
    let positions = classes.positions(&scores.shape, &target.shape).map_err(shape)?;
    if let Some(w) = weights {
        classes.weights(&w.shape).map_err(shape)?;
    }
    let weight = |c: usize| weights.map_or_else(|| T::constant(1.0), |w| w.data[c].clone());
    let (keep, spread) = (
        T::constant(1.0 - smoothing),
        T::constant(smoothing / classes.count.max(1) as f64),
    );
    let mut terms = Vec::with_capacity(classes.outer * classes.inner);
    let mut counted = Vec::new();
    for o in 0..classes.outer {
        for i in 0..classes.inner {
            let place = |c: usize| (o * classes.count + c) * classes.inner + i;
            let lane: Vec<T> = (0..classes.count).map(|c| scores.data[place(c)].clone()).collect();
            let logs = log_softmax(&lane).map_err(shape)?;
            let known = match positions {
                true => Some(classes.at(target.data[o * classes.inner + i].primal(), id)?),
                false => None,
            };
            counted.push(known.map_or_else(|| T::constant(1.0), weight));
            let term = || -> Result<T, Text> {
                let mut acc = T::constant(0.0);
                for (c, log) in logs.iter().enumerate() {
                    let t = match known {
                        Some(k) => T::constant(f64::from(k == c)),
                        None => target.data[place(c)].clone(),
                    };
                    // a class of probability 0 gives nothing, its logarithm being −∞ too
                    if smoothing == 0.0 && t.as_constant() == Some(0.0) {
                        continue;
                    }
                    let t = match smoothing == 0.0 {
                        true => t,
                        false => t.mul(&keep)?.add(&spread)?,
                    };
                    acc = acc.sub(&weight(c).mul(&t)?.mul(log)?)?;
                }
                Ok(acc)
            };
            terms.push(term().map_err(shape)?);
        }
    }
    let count = total(&counted).map_err(shape)?;
    let terms = Tens {
        shape: classes.rest.clone(),
        data: terms,
    };
    reduction.give(terms, &count).map_err(shape)
}

/// `huber_loss`: ½ d² where |d| ≤ δ, δ (|d| − ½ δ) elsewhere, d = ŷ − y; δ > 0.
pub fn huber<T: Elem>(said: &Tens<T>, target: &Tens<T>, delta: f64, reduction: Reduction) -> Result<Tens<T>, Text> {
    same_shape("TtLossHuber", &said.shape, &target.shape)?;
    if !(delta > 0.0) {
        return Err(text!("`delta` of `huber_loss` is ${delta}, not more than 0", delta));
    }
    let (half, d) = (T::constant(0.5), T::constant(delta));
    let term = |x: &T, y: &T| -> Result<T, Text> {
        let diff = x.sub(y)?;
        let size = diff.apply(Func::Abs)?;
        if point(&size)? <= delta {
            diff.mul(&diff)?.mul(&half)
        } else {
            size.sub(&T::constant(0.5 * delta))?.mul(&d)
        }
    };
    let terms = said.data.iter().zip(&target.data).map(|(x, y)| term(x, y)).collect::<Result<Vec<T>, Text>>()?;
    let count = T::constant(said.data.len() as f64);
    reduction.give(Tens { shape: said.shape.clone(), data: terms }, &count)
}

/// `nll_loss`: −w_{yₙ} p_{n, yₙ}, p log-probabilities with the classes on the second axis, y positions as a target of
/// `cross_entropy`; the mean over Σ w_{yₙ}.
pub fn nll<T: Elem>(
    id: &str,
    logs: &Tens<T>,
    target: &Tens<T>,
    weights: Option<&Tens<T>>,
    reduction: Reduction,
    boolean: bool,
) -> Result<Tens<T>, MathError> {
    let shape = |m: Text| MathError::coded("E014", m, id);
    if logs.shape.is_empty() {
        return Err(shape(text!("`nll_loss` takes the log-probability of each class: an operand without axes has none")));
    }
    let classes = Classes { operation: "TtLossNll", ..Classes::of(&logs.shape).map_err(shape)?.of_boolean(boolean) };
    if target.shape != classes.rest {
        return Err(shape(text!(
            "`nll_loss`: a target of shape ${target} for log-probabilities of shape ${scores}: it has the shape ${rest}, the position of each class",
            target = format!("{:?}", target.shape),
            scores = format!("{:?}", logs.shape),
            rest = format!("{:?}", classes.rest)
        )));
    }
    if let Some(w) = weights {
        classes.weights(&w.shape).map_err(shape)?;
    }
    let weight = |c: usize| weights.map_or_else(|| T::constant(1.0), |w| w.data[c].clone());
    let mut terms = Vec::with_capacity(classes.outer * classes.inner);
    let mut counted = Vec::new();
    for o in 0..classes.outer {
        for i in 0..classes.inner {
            let k = classes.at(target.data[o * classes.inner + i].primal(), id)?;
            let w = weight(k);
            let place = (o * classes.count + k) * classes.inner + i;
            terms.push(T::constant(0.0).sub(&w.mul(&logs.data[place]).map_err(shape)?).map_err(shape)?);
            counted.push(w);
        }
    }
    let count = total(&counted).map_err(shape)?;
    reduction.give(Tens { shape: classes.rest.clone(), data: terms }, &count).map_err(shape)
}
