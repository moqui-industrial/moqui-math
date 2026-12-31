//! The evaluator of a model's DAG (`MmsmReference`, T5.2): transformations in topological order, operands by role.
//! It is generic over the element type, so one walk serves every engine: `f64` evaluates, [`Dual`] carries one
//! directional derivative (exact gradients for argmin, `J v` for diffsol), [`Jet`] those of any order, [`Quad`] keeps a polynomial of degree
//! at most 2 in the unknowns (the conic form for Clarabel, the linear constraints for Pumpkin).

use crate::boolean::{BoolArray, Relation, Universe};
use crate::gradient::backward_walks;
use crate::jet::{self, Jet};
use crate::loss::{self, Reduction};
use crate::model::{ModelView, Operand, OperandRef};
use crate::quadrature::{self, Tolerance};
use crate::sampled::{Interpolation, Local, Sampled};
use crate::sparse::Sparse;
use crate::statistics::{self, Quantile, Statistic};
use crate::tensor::TensorData;
use crate::{MathError, Text, text};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

/// Elementary functions an element may support.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Func {
    Sqrt,
    Exp,
    Log,
    Cos,
    Sin,
    Tanh,
    Abs,
    // phase 3, 2-bis a (Language.md 8.4)
    Tan,
    Sinh,
    Cosh,
    Acos,
    Asin,
    Atan,
    Acosh,
    Asinh,
    Atanh,
    Erf,
    /// 1 − erf, with its digits where erf is next to 1.
    Erfc,
    Expm1,
    Log1p,
    Log2,
    Log10,
    Ceil,
    Floor,
    Trunc,
    Round,
    Sign,
    Reciprocal,
    Rsqrt,
    /// x held in [lower, upper] (±∞ for a bound left out): `clamp`, `hardtanh`.
    Clamp(f64, f64),
    /// x for x > 0, α(eˣ − 1) otherwise.
    Elu(f64),
    /// x for x > 0, αx otherwise.
    LeakyRelu(f64),
    // M5: the parts of a complex number (Language.md 8.4), also of a real one
    Real,
    Imag,
    /// The angle, in (−π, π].
    Arg,
    Conj,
}

/// g′ times an increment, 0 when the increment is 0 even where g′ is infinite: ‖e‖ = √(Σ e²) at e = 0 has the
/// subgradient 0, and ‖e‖² the gradient 0 of its minimum, instead of ∞ · 0 = NaN.
pub(crate) fn times(g: f64, increment: f64) -> f64 {
    if increment == 0.0 { 0.0 } else { g * increment }
}

/// `g(x)`, `g′(x)` and `g″(x)` of an elementary function: the derivatives of the side a step or corner is on.
pub(crate) fn derivs(f: Func, x: f64) -> (f64, f64, f64) {
    use std::f64::consts::{LN_2, LN_10, PI};
    match f {
        Func::Sqrt => (x.sqrt(), 0.5 / x.sqrt(), -0.25 / (x * x.sqrt())),
        Func::Exp => (x.exp(), x.exp(), x.exp()),
        Func::Log => (x.ln(), 1.0 / x, -1.0 / (x * x)),
        Func::Cos => (x.cos(), -x.sin(), -x.cos()),
        Func::Sin => (x.sin(), x.cos(), -x.sin()),
        Func::Tanh => {
            let t = x.tanh();
            (t, 1.0 - t * t, -2.0 * t * (1.0 - t * t))
        }
        Func::Abs => (x.abs(), sign(x), 0.0),
        Func::Tan => {
            let t = x.tan();
            (t, 1.0 + t * t, 2.0 * t * (1.0 + t * t))
        }
        Func::Sinh => (x.sinh(), x.cosh(), x.sinh()),
        Func::Cosh => (x.cosh(), x.sinh(), x.cosh()),
        Func::Acos => {
            let q = 1.0 - x * x;
            (x.acos(), -1.0 / q.sqrt(), -x / (q * q.sqrt()))
        }
        Func::Asin => {
            let q = 1.0 - x * x;
            (x.asin(), 1.0 / q.sqrt(), x / (q * q.sqrt()))
        }
        Func::Atan => {
            let q = 1.0 + x * x;
            (x.atan(), 1.0 / q, -2.0 * x / (q * q))
        }
        Func::Acosh => {
            let q = x * x - 1.0;
            (x.acosh(), 1.0 / q.sqrt(), -x / (q * q.sqrt()))
        }
        Func::Asinh => {
            let q = x * x + 1.0;
            (x.asinh(), 1.0 / q.sqrt(), -x / (q * q.sqrt()))
        }
        Func::Atanh => {
            let q = 1.0 - x * x;
            (x.atanh(), 1.0 / q, 2.0 * x / (q * q))
        }
        Func::Erf => {
            let g1 = 2.0 / PI.sqrt() * (-x * x).exp();
            (libm::erf(x), g1, -2.0 * x * g1)
        }
        Func::Erfc => {
            let g1 = -2.0 / PI.sqrt() * (-x * x).exp();
            (libm::erfc(x), g1, -2.0 * x * g1)
        }
        Func::Expm1 => (x.exp_m1(), x.exp(), x.exp()),
        Func::Log1p => (x.ln_1p(), 1.0 / (1.0 + x), -1.0 / ((1.0 + x) * (1.0 + x))),
        Func::Log2 => (x.log2(), 1.0 / (x * LN_2), -1.0 / (x * x * LN_2)),
        Func::Log10 => (x.log10(), 1.0 / (x * LN_10), -1.0 / (x * x * LN_10)),
        Func::Ceil => (x.ceil(), 0.0, 0.0),
        Func::Floor => (x.floor(), 0.0, 0.0),
        Func::Trunc => (x.trunc(), 0.0, 0.0),
        Func::Round => (x.round_ties_even(), 0.0, 0.0),
        Func::Sign => (sign(x), 0.0, 0.0),
        Func::Real | Func::Conj => (x, 1.0, 0.0),
        Func::Imag => (0.0, 0.0, 0.0),
        Func::Arg => (0f64.atan2(x), 0.0, 0.0),
        Func::Reciprocal => (1.0 / x, -1.0 / (x * x), 2.0 / (x * x * x)),
        Func::Rsqrt => {
            let r = 1.0 / x.sqrt();
            (r, -0.5 * r / x, 0.75 * r / (x * x))
        }
        Func::Clamp(lo, hi) => {
            if x < lo {
                (lo, 0.0, 0.0)
            } else if x > hi {
                (hi, 0.0, 0.0)
            } else {
                (x, 1.0, 0.0)
            }
        }
        Func::Elu(a) => {
            if x > 0.0 {
                (x, 1.0, 0.0)
            } else {
                (a * x.exp_m1(), a * x.exp(), a * x.exp())
            }
        }
        Func::LeakyRelu(a) => {
            if x > 0.0 {
                (x, 1.0, 0.0)
            } else {
                (a * x, a, 0.0)
            }
        }
    }
}

/// −1, 0 or 1 (`f64::signum` gives 1 at 0; `torch.sign` gives 0); NaN stays NaN.
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

/// The element-wise functions of two operands (Language.md 8.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binary {
    Atan2,
    Fmod,
    Remainder,
    Maximum,
    Minimum,
}

pub trait Elem: Clone + std::fmt::Debug {
    /// The derivative of `function` with respect to `variables`, one per order, at their values (Language.md 8.11). An
    /// algebra without derivatives takes one that holds no unknown: a number.
    fn derivative(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variables: &[OperandRef],
    ) -> Result<Tens<Self>, MathError> {
        let mut reads = walk.reads_of(function);
        for v in variables {
            reads.insert(record_of(v, id)?);
        }
        let mut numbers = walk.in_f64(&reads, || {
            text!(
                "Transformation ${id} (TtDerivative): this engine does not derive a function of the unknowns",
                id
            )
        })?;
        let value = f64::derivative(&mut numbers, id, function, variables)?;
        Ok(Tens {
            shape: value.shape,
            data: value.data.into_iter().map(Self::constant).collect(),
        })
    }

    /// The derivative of `function` along each of `directions` of `variable`, one after the other (Language.md 8.11, M8).
    /// An algebra without derivatives takes one that holds no unknown, as above.
    fn along(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variable: &OperandRef,
        directions: &[Vec<Self>],
    ) -> Result<Tens<Self>, MathError> {
        let mut reads = walk.reads_of(function);
        reads.insert(record_of(variable, id)?);
        let unknown = || text!("Transformation ${id} (TtDerivative): this engine does not derive a function of the unknowns", id);
        let mut numbers = walk.in_f64(&reads, unknown)?;
        let known = |d: &Vec<Self>| d.iter().map(Self::as_constant).collect::<Option<Vec<f64>>>();
        let directions: Option<Vec<Vec<f64>>> = directions.iter().map(known).collect();
        let directions = directions.ok_or_else(|| MathError::coded("E013", unknown(), id))?;
        let value = f64::along(&mut numbers, id, function, variable, &directions)?;
        Ok(Tens {
            shape: value.shape,
            data: value.data.into_iter().map(Self::constant).collect(),
        })
    }

    /// The shape of the function's value and the derivatives of its sum, weighted by `w`, with respect to each element of
    /// `variable`, in one walk read backward; `None` where this algebra or this function takes forward walks.
    fn backward(
        _walk: &mut Eval<'_, '_, Self>,
        _id: &str,
        _function: &OperandRef,
        _variable: &OperandRef,
        _w: Option<&Tens<Self>>,
    ) -> Result<Option<(Vec<usize>, Vec<Self>)>, MathError> {
        Ok(None)
    }

    /// The same for the second derivatives, by rows: one walk for each element of `variable`.
    fn backward_twice(
        _walk: &mut Eval<'_, '_, Self>,
        _id: &str,
        _function: &OperandRef,
        _variable: &OperandRef,
    ) -> Result<Option<(Vec<usize>, Vec<Self>)>, MathError> {
        Ok(None)
    }

    /// The integral `id` (Language.md 8.12). An algebra without values takes one that holds no unknown: a number.
    fn integral(walk: &mut Eval<'_, '_, Self>, id: &str, ops: &[OperandRef]) -> Result<Tens<Self>, MathError> {
        let reads = walk.view.reads(id);
        let mut numbers = walk.in_f64(&reads, || {
            text!(
                "Transformation ${id} (TtIntegral): this engine does not integrate a function of the unknowns",
                id
            )
        })?;
        let value = numbers.integrate(id, ops)?;
        Ok(Tens {
            shape: value.shape,
            data: value.data.into_iter().map(Self::constant).collect(),
        })
    }

    /// The value and its derivatives, the numbers an error is estimated on; a number may have its value alone.
    fn parts(&self) -> Vec<f64> {
        vec![self.as_constant().unwrap_or(f64::NAN)]
    }

    fn constant(v: f64) -> Self;

    /// A complex number; `None` for an algebra of real ones.
    fn of_parts(_re: f64, _im: f64) -> Option<Self> {
        None
    }

    /// The value as a complex number, when it is known.
    fn complex(&self) -> Option<num_complex::Complex64> {
        self.as_constant().map(|v| num_complex::Complex64::new(v, 0.0))
    }

    /// |x|²
    fn squared_modulus(&self) -> Result<Self, Text> {
        self.mul(self)
    }

    /// Whether two values are equal at the point.
    fn equals(&self, o: &Self) -> Option<bool> {
        Some(self.primal()? == o.primal()?)
    }

    /// Whether the value, or a part of a complex one, has the property.
    fn any_part(&self, of: fn(f64) -> bool) -> Option<bool> {
        self.primal().map(of)
    }

    /// The value where the algebra has one for each of many points (src/fem.rs), or the only one.
    fn samples(&self) -> Option<Vec<f64>> {
        self.as_constant().map(|v| vec![v])
    }
    fn of_samples(v: Vec<f64>) -> Self {
        Self::constant(v[0])
    }

    fn as_constant(&self) -> Option<f64>;
    fn add(&self, o: &Self) -> Result<Self, Text>;
    fn sub(&self, o: &Self) -> Result<Self, Text>;
    fn mul(&self, o: &Self) -> Result<Self, Text>;
    fn div(&self, o: &Self) -> Result<Self, Text>;
    fn neg(&self) -> Self;
    fn powf(&self, e: f64) -> Result<Self, Text>;
    fn apply(&self, f: Func) -> Result<Self, Text>;

    /// `self^p` with an exponent of the element type (Language.md 8.4): a known exponent is `powf`; an exponent that
    /// holds an unknown is e^{p ln self}, for a base > 0.
    fn pow(&self, p: &Self) -> Result<Self, Text> {
        match p.as_constant() {
            Some(k) => self.powf(k),
            None => p.mul(&self.apply(Func::Log)?)?.apply(Func::Exp),
        }
    }

    /// The value the element stands for at the current point, when it has one (a dual's value; a polynomial of the
    /// unknowns has none): it picks the side of a corner of a function of two operands.
    fn primal(&self) -> Option<f64> {
        self.as_constant()
    }

    /// A function of two operands (Language.md 8.4): `atan2(self, o)`, `fmod`, `remainder`, `maximum`, `minimum`.
    fn binary_func(&self, o: &Self, f: Binary) -> Result<Self, Text> {
        // known values: the functions of the C library, as LibTorch computes them
        if let (Some(a), Some(b)) = (self.as_constant(), o.as_constant()) {
            return Ok(Self::constant(match f {
                Binary::Atan2 => a.atan2(b),
                Binary::Fmod => a % b,
                Binary::Remainder => {
                    let r = a % b;
                    if r != 0.0 && (r < 0.0) != (b < 0.0) { r + b } else { r }
                }
                Binary::Maximum => a.max(b),
                Binary::Minimum => a.min(b),
            }));
        }
        match f {
            Binary::Maximum | Binary::Minimum => match (self.primal(), o.primal()) {
                (Some(a), Some(b)) => Ok(if (a >= b) == (f == Binary::Maximum) {
                    self.clone()
                } else {
                    o.clone()
                }),
                _ => Self::extremum(&[self.clone(), o.clone()], f == Binary::Maximum),
            },
            // a − b·trunc(a/b), a − b·floor(a/b): the quotient's step has derivative 0
            Binary::Fmod | Binary::Remainder => {
                let step = if f == Binary::Fmod { Func::Trunc } else { Func::Floor };
                let q = self.div(o)?.apply(step)?;
                self.sub(&o.mul(&q)?)
            }
            // atan(y/x) + kπ, or sign(y)·π/2 − atan(x/y) where |x| < |y|: smooth away from the origin
            Binary::Atan2 => {
                let (Some(y), Some(x)) = (self.primal(), o.primal()) else {
                    return Err(text!("atan2 of a polynomial of the unknowns"));
                };
                use std::f64::consts::{FRAC_PI_2, PI};
                if x.abs() >= y.abs() {
                    let base = self.div(o)?.apply(Func::Atan)?;
                    let k = ((y.atan2(x) - (y / x).atan()) / PI).round();
                    base.add(&Self::constant(k * PI))
                } else {
                    let half = if y > 0.0 { FRAC_PI_2 } else { -FRAC_PI_2 };
                    Ok(Self::constant(half).sub(&o.div(self)?.apply(Func::Atan)?)?)
                }
            }
        }
    }

    /// `items[index]` with `index` 1-based (Language.md 8.4): a known index picks the element; an index of the
    /// unknowns is a CP `element`, which only a CP engine's element type takes.
    fn element(items: &[Self], index: &Self) -> Result<Self, Text> {
        let Some(k) = index.as_constant() else {
            return Err(text!("an index of the unknowns: only a CP engine takes it"));
        };
        if k.fract() != 0.0 || k < 1.0 || k > items.len() as f64 {
            return Err(text!(
                "the index ${index} is not a position from 1 to ${count}",
                index = k,
                count = items.len()
            ));
        }
        Ok(items[k as usize - 1].clone())
    }

    /// The largest (`max`) or the smallest of `items`, the first when several are equal: its derivatives go with it.
    /// Of expressions of the unknowns (no value yet) only a CP engine's element type takes it.
    fn extremum(items: &[Self], max: bool) -> Result<Self, Text> {
        let mut best: Option<(f64, &Self)> = None;
        for x in items {
            let Some(v) = x.primal() else {
                return Err(text!(
                    "max or min of expressions of the unknowns: only a CP engine takes it"
                ));
            };
            // a value that is not a number is the result (Language.md 8.4, missing values)
            if best.is_none_or(|(b, _)| !b.is_nan() && (v.is_nan() || if max { v > b } else { v < b })) {
                best = Some((v, x));
            }
        }
        best.map(|(_, x)| x.clone())
            .ok_or_else(|| text!("max or min of no value"))
    }
}

pub(crate) fn func_f64(f: Func, x: f64) -> f64 {
    match f {
        Func::Sqrt => x.sqrt(),
        Func::Exp => x.exp(),
        Func::Log => x.ln(),
        Func::Cos => x.cos(),
        Func::Sin => x.sin(),
        Func::Tanh => x.tanh(),
        Func::Abs => x.abs(),
        other => derivs(other, x).0,
    }
}

impl Elem for f64 {
    fn integral(walk: &mut Eval<'_, '_, Self>, id: &str, ops: &[OperandRef]) -> Result<Tens<Self>, MathError> {
        walk.integrate(id, ops)
    }

    fn derivative(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variables: &[OperandRef],
    ) -> Result<Tens<Self>, MathError> {
        match variables {
            [_] => walk
                .in_numbers(
                    id,
                    function,
                    variables,
                    |v| Dual { v: *v, d: 0.0 },
                    |_, v, _| Dual { v: *v, d: 1.0 },
                )?
                .each(|x| x.d),
            [_, _] => {
                let seed = |_: usize, v: &f64, at: &[bool]| HyperDual {
                    v: *v,
                    a: f64::from(at[0]),
                    b: f64::from(at[1]),
                    ab: 0.0,
                };
                walk.in_numbers(id, function, variables, |v| HyperDual::constant(*v), seed)?
                    .each(|x| x.ab)
            }
            _ => jet::derivative(walk, id, function, variables, |v| Jet::constant(*v), |j| j.coefficient(0)),
        }
    }

    fn along(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variable: &OperandRef,
        directions: &[Vec<Self>],
    ) -> Result<Tens<Self>, MathError> {
        let of = std::slice::from_ref(variable);
        match directions {
            [a] => walk
                .in_numbers(id, function, of, |v| Dual::constant(*v), |i, v, _| Dual { v: *v, d: a[i] })?
                .each(|x| x.d),
            [a, b] => walk
                .in_numbers(id, function, of, |v| HyperDual::constant(*v), |i, v, _| HyperDual {
                    v: *v,
                    a: a[i],
                    b: b[i],
                    ab: 0.0,
                })?
                .each(|x| x.ab),
            _ => jet::along(walk, id, function, variable, directions, |v| Jet::constant(*v), |j| j.coefficient(0)),
        }
    }

    fn backward(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variable: &OperandRef,
        w: Option<&Tens<Self>>,
    ) -> Result<Option<(Vec<usize>, Vec<Self>)>, MathError> {
        let mut out = Vec::new();
        let shape = backward_walks(walk, id, function, variable, w, 1, |_, _, v| v, |g: Vec<f64>| out = g)?;
        Ok(shape.map(|s| (s, out)))
    }

    /// The gradient in dual numbers: what it has along eⱼ is the row j of the Hessian.
    fn backward_twice(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variable: &OperandRef,
    ) -> Result<Option<(Vec<usize>, Vec<Self>)>, MathError> {
        let mut out = Vec::new();
        let n = walk.operand(variable)?.data.len();
        let seed = |pass: usize, i: usize, v: f64| Dual { v, d: f64::from(i == pass) };
        let each = |g: Vec<Dual>| out.extend(g.iter().map(|x| x.d));
        let shape = backward_walks(walk, id, function, variable, None, n, seed, each)?;
        Ok(shape.map(|s| (s, out)))
    }

    fn constant(v: f64) -> Self {
        v
    }
    fn as_constant(&self) -> Option<f64> {
        Some(*self)
    }
    fn add(&self, o: &Self) -> Result<Self, Text> {
        Ok(self + o)
    }
    fn sub(&self, o: &Self) -> Result<Self, Text> {
        Ok(self - o)
    }
    fn mul(&self, o: &Self) -> Result<Self, Text> {
        Ok(self * o)
    }
    fn div(&self, o: &Self) -> Result<Self, Text> {
        Ok(self / o)
    }
    fn neg(&self) -> Self {
        -self
    }
    fn powf(&self, e: f64) -> Result<Self, Text> {
        Ok(if e.fract() == 0.0 && e.abs() < i32::MAX as f64 {
            f64::powi(*self, e as i32)
        } else {
            f64::powf(*self, e)
        })
    }
    fn apply(&self, f: Func) -> Result<Self, Text> {
        Ok(func_f64(f, *self))
    }
}

/// A value and its derivative along one direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual {
    pub v: f64,
    pub d: f64,
}

impl Elem for Dual {
    fn integral(walk: &mut Eval<'_, '_, Self>, id: &str, ops: &[OperandRef]) -> Result<Tens<Self>, MathError> {
        walk.integrate(id, ops)
    }

    fn parts(&self) -> Vec<f64> {
        vec![self.v, self.d]
    }

    /// The direction that the dual number already follows is the second of a hyper-dual one.
    fn derivative(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variables: &[OperandRef],
    ) -> Result<Tens<Self>, MathError> {
        let [_] = variables else {
            let to = |x: &Dual| Jet::new(&[1], vec![x.v, x.d]);
            let from = |j: &Jet| Dual {
                v: j.coefficient(0),
                d: j.coefficient(1),
            };
            return jet::derivative(walk, id, function, variables, to, from);
        };
        let along = |x: &Dual, a: f64| HyperDual {
            v: x.v,
            a,
            b: x.d,
            ab: 0.0,
        };
        walk.in_numbers(id, function, variables, |x| along(x, 0.0), |_, x, _| along(x, 1.0))?
            .each(|x| Dual { v: x.a, d: x.ab })
    }

    fn along(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variable: &OperandRef,
        directions: &[Vec<Self>],
    ) -> Result<Tens<Self>, MathError> {
        let [along] = directions else {
            let to = |x: &Dual| Jet::new(&[1], vec![x.v, x.d]);
            let from = |j: &Jet| Dual {
                v: j.coefficient(0),
                d: j.coefficient(1),
            };
            return jet::along(walk, id, function, variable, directions, to, from);
        };
        let still = |x: &Dual| HyperDual { v: x.v, a: 0.0, b: x.d, ab: 0.0 };
        let of = std::slice::from_ref(variable);
        walk.in_numbers(id, function, of, still, |i, x, _| HyperDual {
            v: x.v,
            a: along[i].v,
            b: x.d,
            ab: along[i].d,
        })?
        .each(|x| Dual { v: x.a, d: x.ab })
    }

    fn constant(v: f64) -> Self {
        Dual { v, d: 0.0 }
    }
    fn as_constant(&self) -> Option<f64> {
        (self.d == 0.0).then_some(self.v)
    }
    fn add(&self, o: &Self) -> Result<Self, Text> {
        Ok(Dual {
            v: self.v + o.v,
            d: self.d + o.d,
        })
    }
    fn sub(&self, o: &Self) -> Result<Self, Text> {
        Ok(Dual {
            v: self.v - o.v,
            d: self.d - o.d,
        })
    }
    fn mul(&self, o: &Self) -> Result<Self, Text> {
        Ok(Dual {
            v: self.v * o.v,
            d: self.d * o.v + self.v * o.d,
        })
    }
    fn div(&self, o: &Self) -> Result<Self, Text> {
        Ok(Dual {
            v: self.v / o.v,
            d: (self.d * o.v - self.v * o.d) / (o.v * o.v),
        })
    }
    fn neg(&self) -> Self {
        Dual { v: -self.v, d: -self.d }
    }
    fn powf(&self, e: f64) -> Result<Self, Text> {
        let v = Elem::powf(&self.v, e)?;
        let dv = if e == 0.0 {
            0.0
        } else {
            e * Elem::powf(&self.v, e - 1.0)?
        };
        Ok(Dual {
            v,
            d: times(dv, self.d),
        })
    }
    fn apply(&self, f: Func) -> Result<Self, Text> {
        let (v, dv, _) = derivs(f, self.v);
        Ok(Dual {
            v,
            d: times(dv, self.d),
        })
    }
    fn primal(&self) -> Option<f64> {
        Some(self.v)
    }
}

/// A value with its derivatives along two directions a and b and the second derivative along both (a hyper-dual
/// number): seeded with a = eᵢ, b = eⱼ, a walk gives ∂²f/∂xᵢ∂xⱼ exactly in `ab`, the Hessian of argmin's Newton and
/// trust-region methods without a difference step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HyperDual {
    pub v: f64,
    pub a: f64,
    pub b: f64,
    pub ab: f64,
}

impl HyperDual {
    /// g(x) for g with value `g0`, first derivative `g1` and second `g2` at x.
    fn chain(&self, g0: f64, g1: f64, g2: f64) -> Self {
        HyperDual {
            v: g0,
            a: times(g1, self.a),
            b: times(g1, self.b),
            ab: times(g1, self.ab) + times(g2, self.a * self.b),
        }
    }
}

impl Elem for HyperDual {
    fn integral(walk: &mut Eval<'_, '_, Self>, id: &str, ops: &[OperandRef]) -> Result<Tens<Self>, MathError> {
        walk.integrate(id, ops)
    }

    fn parts(&self) -> Vec<f64> {
        vec![self.v, self.a, self.b, self.ab]
    }

    fn derivative(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variables: &[OperandRef],
    ) -> Result<Tens<Self>, MathError> {
        let to = |x: &HyperDual| Jet::new(&[1, 1], vec![x.v, x.b, x.a, x.ab]);
        let from = |j: &Jet| HyperDual {
            v: j.coefficient(0),
            a: j.coefficient(2),
            b: j.coefficient(1),
            ab: j.coefficient(3),
        };
        jet::derivative(walk, id, function, variables, to, from)
    }

    fn along(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variable: &OperandRef,
        directions: &[Vec<Self>],
    ) -> Result<Tens<Self>, MathError> {
        let to = |x: &HyperDual| Jet::new(&[1, 1], vec![x.v, x.b, x.a, x.ab]);
        let from = |j: &Jet| HyperDual {
            v: j.coefficient(0),
            a: j.coefficient(2),
            b: j.coefficient(1),
            ab: j.coefficient(3),
        };
        jet::along(walk, id, function, variable, directions, to, from)
    }

    fn constant(v: f64) -> Self {
        HyperDual {
            v,
            a: 0.0,
            b: 0.0,
            ab: 0.0,
        }
    }
    fn as_constant(&self) -> Option<f64> {
        (self.a == 0.0 && self.b == 0.0 && self.ab == 0.0).then_some(self.v)
    }
    fn add(&self, o: &Self) -> Result<Self, Text> {
        Ok(HyperDual {
            v: self.v + o.v,
            a: self.a + o.a,
            b: self.b + o.b,
            ab: self.ab + o.ab,
        })
    }
    fn sub(&self, o: &Self) -> Result<Self, Text> {
        Ok(HyperDual {
            v: self.v - o.v,
            a: self.a - o.a,
            b: self.b - o.b,
            ab: self.ab - o.ab,
        })
    }
    fn mul(&self, o: &Self) -> Result<Self, Text> {
        Ok(HyperDual {
            v: self.v * o.v,
            a: self.a * o.v + self.v * o.a,
            b: self.b * o.v + self.v * o.b,
            ab: self.ab * o.v + self.a * o.b + self.b * o.a + self.v * o.ab,
        })
    }
    fn div(&self, o: &Self) -> Result<Self, Text> {
        let y = o.v;
        self.mul(&o.chain(1.0 / y, -1.0 / (y * y), 2.0 / (y * y * y)))
    }
    fn neg(&self) -> Self {
        HyperDual {
            v: -self.v,
            a: -self.a,
            b: -self.b,
            ab: -self.ab,
        }
    }
    fn powf(&self, e: f64) -> Result<Self, Text> {
        let x = self.v;
        let g0 = Elem::powf(&x, e)?;
        let g1 = if e == 0.0 { 0.0 } else { e * Elem::powf(&x, e - 1.0)? };
        let g2 = if e == 0.0 || e == 1.0 {
            0.0
        } else {
            e * (e - 1.0) * Elem::powf(&x, e - 2.0)?
        };
        Ok(self.chain(g0, g1, g2))
    }
    fn apply(&self, f: Func) -> Result<Self, Text> {
        let (g0, g1, g2) = derivs(f, self.v);
        Ok(self.chain(g0, g1, g2))
    }
    fn primal(&self) -> Option<f64> {
        Some(self.v)
    }
}

/// A polynomial of degree at most 2 in the unknowns (by index).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Quad {
    pub c: f64,
    pub lin: BTreeMap<usize, f64>,
    pub quad: BTreeMap<(usize, usize), f64>,
}

impl Quad {
    pub fn var(i: usize) -> Self {
        Quad {
            c: 0.0,
            lin: BTreeMap::from([(i, 1.0)]),
            quad: BTreeMap::new(),
        }
    }
    pub fn degree(&self) -> usize {
        if self.quad.values().any(|v| *v != 0.0) {
            2
        } else if self.lin.values().any(|v| *v != 0.0) {
            1
        } else {
            0
        }
    }
    fn scale(&self, k: f64) -> Self {
        Quad {
            c: self.c * k,
            lin: self.lin.iter().map(|(i, v)| (*i, v * k)).collect(),
            quad: self.quad.iter().map(|(i, v)| (*i, v * k)).collect(),
        }
    }
    fn combine(&self, o: &Self, k: f64) -> Self {
        let mut out = self.clone();
        out.c += k * o.c;
        for (i, v) in &o.lin {
            *out.lin.entry(*i).or_default() += k * v;
        }
        for (i, v) in &o.quad {
            *out.quad.entry(*i).or_default() += k * v;
        }
        out
    }
}

impl Elem for Quad {
    fn constant(v: f64) -> Self {
        Quad {
            c: v,
            ..Default::default()
        }
    }
    fn as_constant(&self) -> Option<f64> {
        (self.degree() == 0).then_some(self.c)
    }
    fn add(&self, o: &Self) -> Result<Self, Text> {
        Ok(self.combine(o, 1.0))
    }
    fn sub(&self, o: &Self) -> Result<Self, Text> {
        Ok(self.combine(o, -1.0))
    }
    fn mul(&self, o: &Self) -> Result<Self, Text> {
        if let Some(k) = o.as_constant() {
            return Ok(self.scale(k));
        }
        if let Some(k) = self.as_constant() {
            return Ok(o.scale(k));
        }
        if self.degree() > 1 || o.degree() > 1 {
            return Err(text!("a polynomial of degree above 2"));
        }
        let mut out = Quad::constant(self.c * o.c);
        for (i, v) in &self.lin {
            *out.lin.entry(*i).or_default() += v * o.c;
        }
        for (i, v) in &o.lin {
            *out.lin.entry(*i).or_default() += v * self.c;
        }
        for (i, a) in &self.lin {
            for (j, b) in &o.lin {
                let key = if i <= j { (*i, *j) } else { (*j, *i) };
                *out.quad.entry(key).or_default() += a * b;
            }
        }
        Ok(out)
    }
    fn div(&self, o: &Self) -> Result<Self, Text> {
        let k = o
            .as_constant()
            .ok_or_else(|| text!("a division by an expression of the unknowns"))?;
        Ok(self.scale(1.0 / k))
    }
    fn neg(&self) -> Self {
        self.scale(-1.0)
    }
    fn powf(&self, e: f64) -> Result<Self, Text> {
        if let Some(c) = self.as_constant() {
            return Ok(Quad::constant(Elem::powf(&c, e)?));
        }
        match e {
            0.0 => Ok(Quad::constant(1.0)),
            1.0 => Ok(self.clone()),
            2.0 => self.mul(self),
            _ => Err(text!(
                "power ${exponent} of the unknowns: not a polynomial of degree 2",
                exponent = e
            )),
        }
    }
    fn apply(&self, f: Func) -> Result<Self, Text> {
        self.as_constant()
            .map(|c| Quad::constant(func_f64(f, c)))
            .ok_or_else(|| {
                text!(
                    "${function} of the unknowns: not a polynomial of degree 2",
                    function = format!("{f:?}")
                )
            })
    }
}

/// A tensor of elements, row-major; a scalar has shape `[]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Tens<T> {
    pub shape: Vec<usize>,
    pub data: Vec<T>,
}

impl<T: Elem> Tens<T> {
    pub fn scalar(v: T) -> Self {
        Tens {
            shape: Vec::new(),
            data: vec![v],
        }
    }
    pub fn from_f64(t: &TensorData) -> Self {
        debug_assert!(t.imaginary.is_none(), "a complex value read as a real one");
        Tens {
            shape: t.shape.clone(),
            data: t.data.iter().map(|v| T::constant(*v)).collect(),
        }
    }

    /// A value with its imaginary part, which an algebra of real numbers refuses.
    pub fn from_data(t: &TensorData) -> Result<Self, Text> {
        let Some(im) = &t.imaginary else {
            return Ok(Self::from_f64(t));
        };
        let data: Option<Vec<T>> = t.data.iter().zip(im).map(|(re, im)| T::of_parts(*re, *im)).collect();
        Ok(Tens {
            shape: t.shape.clone(),
            data: data.ok_or_else(|| text!("a complex value where this engine computes with real numbers"))?,
        })
    }
    pub fn to_f64(&self) -> Option<TensorData> {
        let data: Option<Vec<f64>> = self.data.iter().map(Elem::as_constant).collect();
        Some(TensorData {
            shape: self.shape.clone(),
            data: data?,
            imaginary: None,
        })
    }
    /// Each element as another number.
    pub(crate) fn each<U>(&self, f: impl Fn(&T) -> U) -> Result<Tens<U>, MathError> {
        Ok(Tens {
            shape: self.shape.clone(),
            data: self.data.iter().map(f).collect(),
        })
    }

    fn map(&self, f: impl Fn(&T) -> Result<T, Text>) -> Result<Self, Text> {
        Ok(Tens {
            shape: self.shape.clone(),
            data: self.data.iter().map(f).collect::<Result<_, _>>()?,
        })
    }
}

pub(crate) fn broadcast<T: Elem>(
    a: &Tens<T>,
    b: &Tens<T>,
    f: impl Fn(&T, &T) -> Result<T, Text>,
) -> Result<Tens<T>, Text> {
    let shape = crate::tensor::broadcast_shape(&a.shape, &b.shape)?;
    let n: usize = shape.iter().product();
    let index = |coords: &[usize], s: &[usize]| -> usize {
        let offset = coords.len() - s.len();
        s.iter()
            .enumerate()
            .fold(0, |acc, (i, d)| acc * d + if *d == 1 { 0 } else { coords[offset + i] })
    };
    let mut data = Vec::with_capacity(n);
    let mut coords = vec![0usize; shape.len()];
    for _ in 0..n {
        data.push(f(&a.data[index(&coords, &a.shape)], &b.data[index(&coords, &b.shape)])?);
        for k in (0..shape.len()).rev() {
            coords[k] += 1;
            if coords[k] < shape[k] {
                break;
            }
            coords[k] = 0;
        }
    }
    Ok(Tens { shape, data })
}

/// `f(c, a, b)` element by element, the three broadcast together (`where`, Language.md 8.4).
fn broadcast3<T: Elem>(
    c: &Tens<T>,
    a: &Tens<T>,
    b: &Tens<T>,
    f: impl Fn(&T, &T, &T) -> Result<T, Text>,
) -> Result<Tens<T>, Text> {
    let shape = crate::tensor::broadcast_shape(&crate::tensor::broadcast_shape(&c.shape, &a.shape)?, &b.shape)?;
    let n: usize = shape.iter().product();
    let index = |coords: &[usize], s: &[usize]| -> usize {
        let offset = coords.len() - s.len();
        s.iter()
            .enumerate()
            .fold(0, |acc, (i, d)| acc * d + if *d == 1 { 0 } else { coords[offset + i] })
    };
    let mut data = Vec::with_capacity(n);
    let mut coords = vec![0usize; shape.len()];
    for _ in 0..n {
        data.push(f(
            &c.data[index(&coords, &c.shape)],
            &a.data[index(&coords, &a.shape)],
            &b.data[index(&coords, &b.shape)],
        )?);
        for k in (0..shape.len()).rev() {
            coords[k] += 1;
            if coords[k] < shape[k] {
                break;
            }
            coords[k] = 0;
        }
    }
    Ok(Tens { shape, data })
}

/// The comparisons that give a boolean (Language.md 8.4, booleans).
#[derive(Debug, Clone, Copy)]
enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
}

/// The operations on booleans and on the bits of integers (Language.md 8.4, booleans).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Logic {
    And,
    Or,
    Xor,
}

/// A boolean is held as 1 for true and 0 for false, without derivative.
fn boolean<T: Elem>(b: bool) -> T {
    T::constant(if b { 1.0 } else { 0.0 })
}

/// What the boolean kernel gives of a transformation: an array kept packed, or a value.
enum Fast<T> {
    Bits(BoolArray),
    Value(Tens<T>),
}

/// The numbers 1 and 0 of a packed array, for an operation that needs numbers.
/// A boolean array of rank 1 or 2 as a relation: a vector as one row (`row`) or one column.
fn relation(a: &BoolArray, row: bool) -> Result<Relation, Text> {
    let axes = a.axes();
    let (rows, cols) = match (axes, row) {
        ([v], true) => (Universe::indices(1), v.clone()),
        ([v], false) => (v.clone(), Universe::indices(1)),
        ([r, c], _) => (r.clone(), c.clone()),
        _ => return Err(text!("a relation has one or two axes")),
    };
    Relation::from_bools(&rows, &cols, &a.to_bools())
}

fn unpacked<T: Elem>(b: &BoolArray) -> Tens<T> {
    Tens { shape: b.shape(), data: b.to_bools().into_iter().map(boolean).collect() }
}

/// The value at the point: a boolean is decided by values, never by a polynomial of the unknowns.
pub(crate) fn point<T: Elem>(x: &T) -> Result<f64, Text> {
    decided(x.primal())
}

fn decided<V>(v: Option<V>) -> Result<V, Text> {
    v.ok_or_else(|| text!("a comparison or a boolean of the unknowns: only a value at a point decides it"))
}

fn compare<T: Elem>(a: &T, b: &T, c: Cmp) -> Result<T, Text> {
    let (x, y) = (point(a)?, point(b)?);
    Ok(boolean(match c {
        Cmp::Lt => x < y,
        Cmp::Le => x <= y,
        Cmp::Gt => x > y,
        Cmp::Ge => x >= y,
    }))
}

fn logic<T: Elem>(a: &T, b: &T, l: Logic) -> Result<T, Text> {
    let (x, y) = (point(a)? != 0.0, point(b)? != 0.0);
    Ok(boolean(match l {
        Logic::And => x && y,
        Logic::Or => x || y,
        Logic::Xor => x != y,
    }))
}

/// The integer a value holds, for an operation on its bits.
fn integer<T: Elem>(x: &T) -> Result<i64, Text> {
    let v = point(x)?;
    if v.fract() != 0.0 || v.abs() > 9.007_199_254_740_992e15 {
        return Err(text!(
            "an operation on bits of ${value}, which is not an integer",
            value = v
        ));
    }
    Ok(v as i64)
}

fn bits<T: Elem>(a: &T, b: &T, l: Logic) -> Result<T, Text> {
    let (x, y) = (integer(a)?, integer(b)?);
    Ok(T::constant(match l {
        Logic::And => x & y,
        Logic::Or => x | y,
        Logic::Xor => x ^ y,
    } as f64))
}

/// The family (`TtConv`, `TtMaxPool`, `TtAvgPool`, `TtAdaptiveAvgPool`, `TtAdaptiveMaxPool`) and the number of
/// spatial axes of a convolution or a pooling (Language.md 8.4, 2-bis e).
pub fn spatial_family(ttype: &str) -> Option<(&'static str, usize)> {
    [
        "TtConv",
        "TtConvTranspose",
        "TtMaxPool",
        "TtAvgPool",
        "TtAdaptiveAvgPool",
        "TtAdaptiveMaxPool",
    ]
    .into_iter()
    .find_map(|f| match ttype.strip_prefix(f)? {
        "1d" => Some((f, 1)),
        "2d" => Some((f, 2)),
        "3d" => Some((f, 3)),
        _ => None,
    })
}

/// The output length of a sliding window along an axis of length `l` (torch's pooling_output_shape), at least 1.
pub fn window_length(
    l: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    ceil: bool,
) -> Option<usize> {
    let span = (l + 2 * padding) as i64 - (dilation * (kernel - 1)) as i64 - 1;
    if span < 0 || stride == 0 {
        return None;
    }
    let s = stride as i64;
    let mut n = if ceil { (span + s - 1) / s + 1 } else { span / s + 1 };
    if ceil && (n - 1) * s >= (l + padding) as i64 {
        n -= 1;
    }
    (n >= 1).then_some(n as usize)
}

/// The cubic convolution of torch's bicubic interpolation (A = −0.75): the weights of the four taps i − 1 … i + 2 at a
/// fraction t past i.
pub fn cubic_weights(t: f64) -> [f64; 4] {
    let a = -0.75;
    let near = |x: f64| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    let far = |x: f64| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
}

/// The taps (source position, weight) of output position `o` along an axis of length `l` resampled to `out` by an
/// interpolation of torch (`UmNearest`, `UmNearestExact`, linear kinds, `UmBicubic`), with the scale factor when given.
pub fn interpolation_taps(
    mode: &str,
    o: usize,
    l: usize,
    out: usize,
    scale: Option<f64>,
    align: bool,
) -> Vec<(usize, f64)> {
    let last = l.saturating_sub(1);
    let ratio = if align && !mode.starts_with("UmNearest") {
        if out > 1 { last as f64 / (out - 1) as f64 } else { 0.0 }
    } else {
        scale.map_or(l as f64 / out as f64, |s| 1.0 / s)
    };
    let o = o as f64;
    match mode {
        "UmNearest" => vec![(((o * ratio).floor() as usize).min(last), 1.0)],
        "UmNearestExact" => vec![((((o + 0.5) * ratio).floor() as usize).min(last), 1.0)],
        "UmBicubic" => {
            let real = if align { ratio * o } else { ratio * (o + 0.5) - 0.5 };
            let i = real.floor();
            let w = cubic_weights(real - i);
            (0..4)
                .map(|m| (((i as i64 - 1 + m as i64).clamp(0, last as i64)) as usize, w[m]))
                .collect()
        }
        _ => {
            let real = if align {
                ratio * o
            } else {
                (ratio * (o + 0.5) - 0.5).max(0.0)
            };
            let i = (real.floor() as usize).min(last);
            let lambda = (real - i as f64).clamp(0.0, 1.0);
            let j = if i < last { i + 1 } else { i };
            vec![(i, 1.0 - lambda), (j, lambda)]
        }
    }
}

/// A coordinate of grid_sample moved inside an axis of `size` by its padding mode (`GpmBorder`, `GpmReflection`;
/// `GpmZeros` leaves it), as torch's compute_coordinates.
pub fn grid_coordinate(x: f64, size: usize, padding: &str, align: bool) -> f64 {
    let clip = |x: f64| x.max(0.0).min(size as f64 - 1.0);
    let reflect = |x: f64, low2: f64, high2: f64| {
        if low2 == high2 {
            return 0.0;
        }
        let (min, span) = (low2 / 2.0, (high2 - low2) / 2.0);
        let x = (x - min).abs();
        let extra = x % span;
        if ((x / span).floor() as i64) % 2 == 0 {
            extra + min
        } else {
            span - extra + min
        }
    };
    match padding {
        "GpmBorder" => clip(x),
        "GpmReflection" if align => clip(reflect(x, 0.0, 2.0 * (size as f64 - 1.0))),
        "GpmReflection" => clip(reflect(x, -1.0, 2.0 * size as f64 - 1.0)),
        _ => x,
    }
}

/// The taps (column, row, weight) of grid_sample at the grid point (gx, gy) on an operand of w columns and h rows;
/// a tap outside reads 0.
pub fn grid_taps(gx: f64, gy: f64, w: usize, h: usize, mode: &str, padding: &str, align: bool) -> Vec<(i64, i64, f64)> {
    let unnormalize = |c: f64, size: usize| {
        if align {
            (c + 1.0) / 2.0 * (size as f64 - 1.0)
        } else {
            ((c + 1.0) * size as f64 - 1.0) / 2.0
        }
    };
    let (ux, uy) = (unnormalize(gx, w), unnormalize(gy, h));
    match mode {
        "GsmBicubic" => {
            let (x0, y0) = (ux.floor(), uy.floor());
            let (cx, cy) = (cubic_weights(ux - x0), cubic_weights(uy - y0));
            let mut out = Vec::new();
            for j in 0..4 {
                for i in 0..4 {
                    let x = grid_coordinate(x0 - 1.0 + i as f64, w, padding, align);
                    let y = grid_coordinate(y0 - 1.0 + j as f64, h, padding, align);
                    out.push((x as i64, y as i64, cx[i] * cy[j]));
                }
            }
            out
        }
        "GsmNearest" => {
            let (x, y) = (
                grid_coordinate(ux, w, padding, align),
                grid_coordinate(uy, h, padding, align),
            );
            vec![(x.round_ties_even() as i64, y.round_ties_even() as i64, 1.0)]
        }
        _ => {
            let (x, y) = (
                grid_coordinate(ux, w, padding, align),
                grid_coordinate(uy, h, padding, align),
            );
            let (x0, y0) = (x.floor(), y.floor());
            let (fx, fy) = (x - x0, y - y0);
            let (x0, y0) = (x0 as i64, y0 as i64);
            vec![
                (x0, y0, (1.0 - fx) * (1.0 - fy)),
                (x0 + 1, y0, fx * (1.0 - fy)),
                (x0, y0 + 1, (1.0 - fx) * fy),
                (x0 + 1, y0 + 1, fx * fy),
            ]
        }
    }
}

fn sum_of<T: Elem>(items: impl Iterator<Item = Result<T, Text>>) -> Result<T, Text> {
    let mut acc = T::constant(0.0);
    for x in items {
        acc = acc.add(&x?)?;
    }
    Ok(acc)
}

/// The axes of `a` in the order `axes` (0-based), the data copied in the new row-major order.
/// The determinant of the n × n matrix `a`: elimination with partial pivoting, and without divisions (Bird, 2011) the last
/// 3 × 3 block and what is left at a zero pivot, where the derivatives are not zero.
fn determinant<T: Elem>(mut a: Vec<T>, n: usize) -> Result<T, Text> {
    let size = |x: &T| x.primal().map(f64::abs).or_else(|| x.complex().map(|c| c.norm()));
    let mut product = T::constant(1.0);
    let mut k = 0;
    while n - k > 3 {
        let mut pivot = (k, 0.0);
        for i in k..n {
            match size(&a[i * n + k]) {
                Some(s) if s > pivot.1 => pivot = (i, s),
                Some(_) => {}
                None => {
                    pivot.1 = 0.0;
                    break;
                }
            }
        }
        if pivot.1 == 0.0 {
            break;
        }
        if pivot.0 != k {
            (0..n).for_each(|j| a.swap(k * n + j, pivot.0 * n + j));
            product = product.neg();
        }
        for i in k + 1..n {
            let f = a[i * n + k].div(&a[k * n + k])?;
            for j in k + 1..n {
                a[i * n + j] = a[i * n + j].sub(&f.mul(&a[k * n + j])?)?;
            }
        }
        product = product.mul(&a[k * n + k])?;
        k += 1;
    }
    let m = n - k;
    if m == 0 {
        return Ok(product);
    }
    let rest: Vec<T> = (0..m * m).map(|p| a[(k + p / m) * n + k + p % m].clone()).collect();
    let mut x = rest.clone();
    for _ in 1..m {
        // the strict upper part of x, and on the diagonal minus the sum of what follows it
        let mut upper = vec![T::constant(0.0); m * m];
        let mut below = T::constant(0.0);
        for i in (0..m).rev() {
            upper[i * m + i] = below.neg();
            below = below.add(&x[i * m + i])?;
            for j in i + 1..m {
                upper[i * m + j] = x[i * m + j].clone();
            }
        }
        x = (0..m * m)
            .map(|p| sum_of((p / m..m).map(|l| upper[p / m * m + l].mul(&rest[l * m + p % m]))))
            .collect::<Result<_, _>>()?;
    }
    product.mul(&if m.is_multiple_of(2) { x[0].neg() } else { x[0].clone() })
}

fn permute<T: Elem>(a: &Tens<T>, axes: &[f64]) -> Result<Tens<T>, Text> {
    let rank = a.shape.len();
    let perm: Vec<usize> = axes
        .iter()
        .filter(|x| x.fract() == 0.0 && **x >= 0.0)
        .map(|x| *x as usize)
        .collect();
    let mut seen = vec![false; rank];
    if perm.len() != axes.len()
        || perm.len() != rank
        || perm.iter().any(|&p| p >= rank || std::mem::replace(&mut seen[p], true))
    {
        return Err(text!(
            "the axes ${axes} are not a permutation of the ${rank} axes of the operand",
            axes = format!("{axes:?}"),
            rank
        ));
    }
    let shape: Vec<usize> = perm.iter().map(|&p| a.shape[p]).collect();
    Ok(Tens {
        data: gather(&a.data, &a.shape, &shape, |out, at| {
            perm.iter().zip(out).for_each(|(&p, &i)| at[p] = i)
        }),
        shape,
    })
}

/// The row-major strides of `shape`.
fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![1; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        out[k] = out[k + 1] * shape[k + 1];
    }
    out
}

/// An output of `shape`, each element the one of `a` at the index `place` gives for it, or `fill` where it gives none
/// (2-bis d).
fn remap<T: Elem>(
    a: &Tens<T>,
    shape: Vec<usize>,
    place: impl Fn(&[usize]) -> Option<Vec<usize>>,
    fill: impl Fn() -> T,
) -> Tens<T> {
    let (from, count) = (strides(&a.shape), shape.iter().product::<usize>());
    let to = strides(&shape);
    let data = (0..count)
        .map(|n| {
            let index: Vec<usize> = to.iter().zip(&shape).map(|(s, d)| n / s % d).collect();
            match place(&index) {
                Some(at) => a.data[at.iter().zip(&from).map(|(i, s)| i * s).sum::<usize>()].clone(),
                None => fill(),
            }
        })
        .collect();
    Tens { shape, data }
}

/// The index of element `n` of a row-major tensor of `shape`.
fn unravel(n: usize, shape: &[usize]) -> Vec<usize> {
    strides(shape).iter().zip(shape).map(|(s, d)| n / s % d).collect()
}

/// The place in the row-major data of `shape` of the element at `index`.
fn ravel(index: &[usize], shape: &[usize]) -> usize {
    index.iter().zip(strides(shape)).map(|(i, s)| i * s).sum()
}

/// The index of `t` (of `shape`) that an output index reads when `t` is broadcast to it: aligned on the last axes,
/// an axis of length 1 read at 0.
fn broadcast_at(index: &[usize], shape: &[usize]) -> Vec<usize> {
    let lead = index.len() - shape.len();
    shape
        .iter()
        .enumerate()
        .map(|(k, n)| if *n == 1 { 0 } else { index[lead + k] })
        .collect()
}

/// The broadcast shape of `shapes`, when they fit.
fn broadcast_all(shapes: &[&[usize]]) -> Result<Vec<usize>, Text> {
    let rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1; rank];
    for s in shapes {
        for (k, n) in s.iter().enumerate() {
            let o = &mut out[rank - s.len() + k];
            match (*o, *n) {
                (a, b) if a == b || b == 1 => {}
                (1, b) => *o = b,
                _ => {
                    return Err(text!(
                        "shapes ${shapes} do not broadcast together",
                        shapes = format!("{shapes:?}")
                    ));
                }
            }
        }
    }
    Ok(out)
}

/// The 0-based positions a tensor of indices holds 1-based, each a whole number from 1 to `length` (Language.md 8.4,
/// 2-bis d).
fn positions<T: Elem>(t: &Tens<T>, length: usize) -> Result<Vec<usize>, Text> {
    t.data
        .iter()
        .map(|x| match x.primal() {
            Some(p) if p.fract() == 0.0 && p >= 1.0 && p <= length as f64 => Ok(p as usize - 1),
            p => Err(text!(
                "the index ${index} is not a position from 1 to ${length}",
                index = p.map_or("an expression of the unknowns".to_string(), |p| p.to_string()),
                length
            )),
        })
        .collect()
}

/// `cat(a, b, …; dim = k)`: the operands one after another along `axis` (Language.md 8.4, 2-bis d).
fn concat_along<T: Elem>(items: &[Tens<T>], axis: usize) -> Result<Tens<T>, Text> {
    let first = &items[0];
    for t in items {
        let fits = t.shape.len() == first.shape.len()
            && t.shape
                .iter()
                .zip(&first.shape)
                .enumerate()
                .all(|(k, (x, y))| k == axis || x == y);
        if !fits {
            return Err(text!(
                "operands of shapes ${left} and ${right} do not follow one another along axis ${axis}",
                left = format!("{:?}", first.shape),
                right = format!("{:?}", t.shape),
                axis = axis + 1
            ));
        }
    }
    let mut shape = first.shape.clone();
    shape[axis] = items.iter().map(|t| t.shape[axis]).sum();
    let outer: usize = first.shape[..axis].iter().product();
    let mut data = Vec::with_capacity(shape.iter().product());
    for o in 0..outer {
        for t in items {
            let block = t.shape[axis..].iter().product::<usize>();
            data.extend_from_slice(&t.data[o * block..(o + 1) * block]);
        }
    }
    Ok(Tens { shape, data })
}

/// The cuts of a `TensorSlice`, `[{"axis": 2, "start": 0, "end": 16}]` (0-based, `end` excluded).
fn slice<T: Elem>(a: &Tens<T>, json: &str) -> Result<Tens<T>, Text> {
    #[derive(serde::Deserialize)]
    struct Cut {
        axis: usize,
        start: usize,
        end: usize,
    }
    let cuts: Vec<Cut> = serde_json::from_str(json).map_err(|e| {
        text!(
            "the slice ${slice} is not read: ${problem}",
            slice = json,
            problem = e.to_string()
        )
    })?;
    let mut start = vec![0; a.shape.len()];
    let mut shape = a.shape.clone();
    for c in &cuts {
        if c.axis >= a.shape.len() || c.start >= c.end || c.end > a.shape[c.axis] {
            return Err(text!(
                "the slice ${slice} is outside the shape ${shape}",
                slice = json,
                shape = format!("{:?}", a.shape)
            ));
        }
        start[c.axis] = c.start;
        shape[c.axis] = c.end - c.start;
    }
    Ok(Tens {
        data: gather(&a.data, &a.shape, &shape, |out, at| {
            at.iter_mut()
                .zip(out.iter().zip(&start))
                .for_each(|(x, (i, s))| *x = i + s)
        }),
        shape,
    })
}

/// The elements of an output of `shape`, each read from `data` (of `from`) at the index `place` gives for it.
fn gather<T: Clone>(data: &[T], from: &[usize], shape: &[usize], place: impl Fn(&[usize], &mut [usize])) -> Vec<T> {
    let mut strides = vec![1; from.len()];
    for k in (0..from.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * from[k + 1];
    }
    let total: usize = shape.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut index = vec![0; shape.len()];
    let mut at = vec![0; from.len()];
    for _ in 0..total {
        place(&index, &mut at);
        out.push(data[at.iter().zip(&strides).map(|(i, s)| i * s).sum::<usize>()].clone());
        for k in (0..shape.len()).rev() {
            index[k] += 1;
            if index[k] < shape[k] {
                break;
            }
            index[k] = 0;
        }
    }
    out
}

fn matmul<T: Elem>(a: &Tens<T>, b: &Tens<T>) -> Result<Tens<T>, Text> {
    // `[…, m, k] · [k, n]`: the leading axes of the left side are a batch, as `torch.matmul`
    if a.shape.len() > 2 && b.shape.len() == 2 {
        let (m, k) = (a.shape[a.shape.len() - 2], a.shape[a.shape.len() - 1]);
        let mut data = Vec::new();
        for chunk in a.data.chunks(m * k) {
            data.extend(
                matmul(
                    &Tens {
                        shape: vec![m, k],
                        data: chunk.to_vec(),
                    },
                    b,
                )?
                .data,
            );
        }
        let mut shape = a.shape.clone();
        *shape.last_mut().expect("rank > 2") = b.shape[1];
        return Ok(Tens { shape, data });
    }
    let (m, k, a_vec) = match a.shape.as_slice() {
        [m, k] => (*m, *k, false),
        [k] => (1, *k, true),
        s => return Err(text!("matrix product: left shape ${shape}", shape = format!("{s:?}"))),
    };
    let (k2, n, b_vec) = match b.shape.as_slice() {
        [k2, n] => (*k2, *n, false),
        [k2] => (*k2, 1, true),
        s => return Err(text!("matrix product: right shape ${shape}", shape = format!("{s:?}"))),
    };
    if k != k2 {
        return Err(text!(
            "matrix product: shapes ${left} and ${right} do not fit",
            left = format!("{:?}", a.shape),
            right = format!("{:?}", b.shape)
        ));
    }
    let mut data = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            data.push(sum_of((0..k).map(|p| a.data[i * k + p].mul(&b.data[p * n + j])))?);
        }
    }
    let shape = match (a_vec, b_vec) {
        (false, false) => vec![m, n],
        (false, true) => vec![m],
        (true, false) => vec![n],
        (true, true) => vec![],
    };
    Ok(Tens { shape, data })
}

/// The shapes [`matmul`] multiplies: `[…, m, k] · [k, n]`, or a vector on either side (Language.md 10, `E014`).
fn matmul_fits(a: &[usize], b: &[usize]) -> Result<(), Text> {
    let fits = match (a.len(), b.len()) {
        (1 | 2, 1 | 2) => a[a.len() - 1] == b[0],
        // a batch of empty matrices would split the data in chunks of 0, which panics
        (r, 2) if r > 2 => a[r - 1] == b[0] && a[r - 2] * a[r - 1] > 0,
        _ => false,
    };
    match fits {
        true => Ok(()),
        false => Err(text!(
            "shapes ${left} and ${right} do not fit the matrix product",
            left = format!("{a:?}"),
            right = format!("{b:?}")
        )),
    }
}

/// Two shapes an element-wise operation broadcasts (Language.md 10, `E014`).
fn broadcast_fits(a: &[usize], b: &[usize]) -> Result<(), Text> {
    crate::tensor::broadcast_shape(a, b).map(drop).map_err(|_| {
        text!(
            "shapes ${left} and ${right} do not fit",
            left = format!("{a:?}"),
            right = format!("{b:?}")
        )
    })
}

/// The 0-based axis of a parameter held 0-based, a negative one back from the last (Language.md 8.4, 2-bis c).
fn axis_at(d: f64, rank: usize, param: &str) -> Result<usize, Text> {
    let r = rank as f64;
    let axis = if d < 0.0 { r + d } else { d };
    if d.fract() != 0.0 || axis < 0.0 || axis >= r {
        return Err(text!(
            "${parameter} ${dim} is not an axis of an operand of rank ${rank}",
            parameter = param,
            dim = d,
            rank
        ));
    }
    Ok(axis as usize)
}

/// `f` on each lane of `a` along `axis` (the elements that differ only in that index); each lane's `len` results take
/// its place.
fn lanes<T: Elem>(
    a: &Tens<T>,
    axis: usize,
    len: usize,
    mut f: impl FnMut(Vec<T>) -> Result<Vec<T>, Text>,
) -> Result<Tens<T>, Text> {
    let outer: usize = a.shape[..axis].iter().product();
    let size = a.shape[axis];
    let inner: usize = a.shape[axis + 1..].iter().product();
    let mut data: Vec<Option<T>> = vec![None; outer * len * inner];
    for o in 0..outer {
        for i in 0..inner {
            let lane = (0..size).map(|s| a.data[(o * size + s) * inner + i].clone()).collect();
            for (s, x) in f(lane)?.into_iter().enumerate().take(len) {
                data[(o * len + s) * inner + i] = Some(x);
            }
        }
    }
    let mut shape = a.shape.clone();
    shape[axis] = len;
    let data = data
        .into_iter()
        .collect::<Option<Vec<T>>>()
        .ok_or_else(|| text!("a lane gave too few results"))?;
    Ok(Tens { shape, data })
}

/// A reduction: every element to one value (`dim` none) or the axis `dim` to one, which stays with length 1 when
/// `keep`.
fn reduce<T: Elem>(
    a: &Tens<T>,
    dim: Option<usize>,
    keep: bool,
    f: impl FnMut(Vec<T>) -> Result<Vec<T>, Text>,
) -> Result<Tens<T>, Text> {
    match dim {
        None => {
            let flat = Tens {
                shape: vec![a.data.len()],
                data: a.data.clone(),
            };
            let one = lanes(&flat, 0, 1, f)?;
            Ok(Tens {
                shape: if keep { vec![1; a.shape.len()] } else { Vec::new() },
                data: one.data,
            })
        }
        Some(axis) => {
            let mut out = lanes(a, axis, 1, f)?;
            if !keep {
                out.shape.remove(axis);
            }
            Ok(out)
        }
    }
}

/// The positions of `l` from the largest (`desc`) or from the smallest, the first first on a tie: decided by the
/// values at the point.
fn ranked<T: Elem>(l: &[T], desc: bool) -> Result<Vec<usize>, Text> {
    let values = l.iter().map(point).collect::<Result<Vec<f64>, Text>>()?;
    let mut order: Vec<usize> = (0..l.len()).collect();
    order.sort_by(|&i, &j| {
        // not a number is above every number, whatever its sign bit (torch)
        let (a, b) = (values[i], values[j]);
        let c = a.is_nan().cmp(&b.is_nan()).then(a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal));
        if desc { c.reverse() } else { c }
    });
    Ok(order)
}

/// The largest (`max`) or the smallest element: picked by the values at the point, the first on a tie, with its
/// derivative; without values (a CP engine's unknowns) the element type's own extremum.
fn pick<T: Elem>(l: &[T], max: bool) -> Result<T, Text> {
    if l.is_empty() {
        return Err(text!("max or min of no value"));
    }
    if let Some(x) = l.iter().find(|x| x.primal().is_some_and(f64::is_nan)) {
        return Ok(x.clone());
    }
    if l.iter().all(|x| x.primal().is_some()) {
        return Ok(l[ranked(l, max)?[0]].clone());
    }
    T::extremum(l, max)
}

/// λ and α of SELU (Klambauer et al. 2017, as torch.nn.SELU).
/// A value of `to_dtype` (Language.md 8.4, 2-bis d): rounded in a floating type, whose derivative is that of the
/// identity, or a whole number, whose derivative is 0.
pub enum DtypeValue {
    Floating(f64),
    Whole(f64),
}

/// `x` rounded to a value of the element type `dtype` (a `TensorDtype` enumeration): `F16` and `BF16` from the value
/// rounded to `F32`, as torch; an integer type toward zero, `None` when `x` is not a number or is outside the type.
pub fn to_dtype(x: f64, dtype: &str) -> Option<DtypeValue> {
    let whole = |low: f64, high: f64| {
        let t = x.trunc();
        (t >= low && t <= high).then_some(DtypeValue::Whole(t + 0.0))
    };
    match dtype {
        "TdtF64" => Some(DtypeValue::Floating(x)),
        "TdtF32" => Some(DtypeValue::Floating(x as f32 as f64)),
        "TdtF16" => Some(DtypeValue::Floating(half::f16::from_f32(x as f32).to_f64())),
        "TdtBF16" => Some(DtypeValue::Floating(half::bf16::from_f32(x as f32).to_f64())),
        "TdtI64" => whole(-(2f64.powi(63)), 2f64.powi(63) - 1024.0),
        "TdtI32" => whole(-(2f64.powi(31)), 2f64.powi(31) - 1.0),
        "TdtU32" => whole(0.0, 2f64.powi(32) - 1.0),
        "TdtU8" => whole(0.0, 255.0),
        _ => None,
    }
}

const SELU_SCALE: f64 = 1.0507009873554804934193349852946;
const SELU_ALPHA: f64 = 1.6732632423543772848170429916717;

/// ln(1 + eˣ) as max(x, 0) + ln(1 + e^{−|x|}): no e^{x} leaves the range of the numbers.
fn softplus<T: Elem>(x: &T) -> Result<T, Text> {
    let zero = T::constant(0.0);
    let tail = zero.sub(&x.apply(Func::Abs)?)?.apply(Func::Exp)?.apply(Func::Log1p)?;
    T::extremum(&[zero, x.clone()], true)?.add(&tail)
}

/// σ(x) = (1 + tanh(x/2)) / 2, finite with its derivative for every x.
fn sigmoid<T: Elem>(x: &T) -> Result<T, Text> {
    let half = T::constant(0.5);
    x.mul(&half)?.apply(Func::Tanh)?.mul(&half)?.add(&half)
}

/// m + ln Σᵢ e^{xᵢ − m}, m the largest value, held as a number: the derivative is that of the sum (Language.md 8.4).
/// Not a number when one is; ±∞ when m is.
fn log_sum_exp<T: Elem>(l: &[T]) -> Result<T, Text> {
    let values = l.iter().map(point).collect::<Result<Vec<f64>, Text>>()?;
    if let Some(i) = values.iter().position(|v| v.is_nan()) {
        return Ok(l[i].clone());
    }
    let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if top.is_infinite() || l.is_empty() {
        return Ok(T::constant(top));
    }
    let m = T::constant(top);
    let sum = sum_of(l.iter().map(|x| x.sub(&m)?.apply(Func::Exp)))?;
    sum.apply(Func::Log)?.add(&m)
}

/// (xᵢ − m) − ln Σⱼ e^{xⱼ − m}, m the largest value: m is never added back, where ln 2 next to 10¹⁶ would be lost.
pub(crate) fn log_softmax<T: Elem>(l: &[T]) -> Result<Vec<T>, Text> {
    let values = l.iter().map(point).collect::<Result<Vec<f64>, Text>>()?;
    let top = T::constant(values.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let shifted = l.iter().map(|x| x.sub(&top)).collect::<Result<Vec<T>, Text>>()?;
    let lse = sum_of(shifted.iter().map(|x| x.apply(Func::Exp)))?.apply(Func::Log)?;
    shifted.iter().map(|x| x.sub(&lse)).collect()
}

fn transpose<T: Elem>(a: &Tens<T>) -> Result<Tens<T>, Text> {
    match a.shape.as_slice() {
        [m, n] => {
            let (m, n) = (*m, *n);
            let mut data = Vec::with_capacity(m * n);
            for j in 0..n {
                for i in 0..m {
                    data.push(a.data[i * n + j].clone());
                }
            }
            Ok(Tens {
                shape: vec![n, m],
                data,
            })
        }
        [_] | [] => Ok(a.clone()),
        s => Err(text!(
            "transpose of a tensor of shape ${shape}",
            shape = format!("{s:?}")
        )),
    }
}

/// The operations the evaluator runs, in the order of docs/Providers.md.
pub const REFERENCE_OPERATIONS: &[&str] = &[
    "TtTensorAdd",
    "TtTensorSub",
    "TtTensorMul",
    "TtTensorDiv",
    "TtTensorNeg",
    "TtTensorPow",
    "TtTensorSqrt",
    "TtTensorExp",
    "TtTensorLog",
    "TtTensorCos",
    "TtTensorSin",
    "TtTensorTanh",
    "TtTensorAbs",
    "TtTensorReLu",
    "TtTensorGelu",
    "TtTensorSilu",
    "TtTensorSigmoid",
    "TtTensorSoftmax",
    "TtMatrixProduct",
    "TtRelationProduct",
    "TtRelationClosure",
    "TtRelationReflexiveClosure",
    "TtVectorDot",
    "TtTensorElement",
    "TtTensorConcat",
    "TtTensorTan",
    "TtTensorSinh",
    "TtTensorCosh",
    "TtTensorAcos",
    "TtTensorAsin",
    "TtTensorAtan",
    "TtTensorAcosh",
    "TtTensorAsinh",
    "TtTensorAtanh",
    "TtTensorErf",
    "TtTensorExpm1",
    "TtTensorLog1p",
    "TtTensorLog2",
    "TtTensorLog10",
    "TtTensorCeil",
    "TtTensorFloor",
    "TtTensorTrunc",
    "TtTensorRound",
    "TtTensorSign",
    "TtTensorReciprocal",
    "TtTensorRsqrt",
    "TtTensorClamp",
    "TtTensorHardTanh",
    "TtTensorElu",
    "TtTensorLeakyReLu",
    "TtTensorAtan2",
    "TtTensorFmod",
    "TtTensorRemainder",
    "TtTensorMaximum",
    "TtTensorMinimum",
    "TtTensorEq",
    "TtTensorNe",
    "TtTensorLt",
    "TtTensorLe",
    "TtTensorGt",
    "TtTensorGe",
    "TtTensorLogicalAnd",
    "TtTensorLogicalOr",
    "TtTensorLogicalNot",
    "TtTensorLogicalXor",
    "TtTensorBitwiseAnd",
    "TtTensorBitwiseOr",
    "TtTensorBitwiseXor",
    "TtTensorBitwiseNot",
    "TtTensorWhere",
    "TtTensorIsNan",
    "TtTensorIsInf",
    "TtTensorIndicator",
    // phase 3, 2-bis c: reductions and sorting (Language.md 8.4)
    "TtTensorMean",
    // M4: statistics (Language.md 8.4)
    "TtWeightedMean",
    "TtWeightedVar",
    "TtTensorQuantile",
    "TtTensorMoment",
    "TtCovariance",
    "TtCorrelation",
    "TtHistogram",
    "TtTensorWindows",
    // M5: signals (Language.md 8.4)
    #[cfg(feature = "signal")]
    "TtFourier",
    #[cfg(feature = "signal")]
    "TtInverseFourier",
    #[cfg(feature = "signal")]
    "TtRealFourier",
    #[cfg(feature = "signal")]
    "TtInverseRealFourier",
    #[cfg(feature = "signal")]
    "TtFrequencies",
    #[cfg(feature = "signal")]
    "TtTaper",
    #[cfg(feature = "signal")]
    "TtPowerSpectrum",
    #[cfg(feature = "signal")]
    "TtConvolution",
    #[cfg(feature = "signal")]
    "TtAutocorrelation",
    // M4: probability (Language.md 8.4)
    #[cfg(feature = "probability")]
    "TtProbabilityDensity",
    #[cfg(feature = "probability")]
    "TtCumulativeProbability",
    #[cfg(feature = "probability")]
    "TtInverseProbability",
    #[cfg(feature = "probability")]
    "TtRandom",
    #[cfg(feature = "probability")]
    "TtGumbelSoftmax",
    "TtLstm",
    "TtGru",
    "TtGatedDeltaNet",
    "TtTensorProd",
    "TtTensorVar",
    "TtTensorArgMax",
    "TtTensorArgMin",
    "TtTensorAny",
    "TtTensorCumSum",
    "TtTensorSort",
    "TtTensorTopK",
    "TtTensorLogSoftmax",
    // the losses and dropout (Language.md 8.4)
    "TtLossMse",
    "TtLossL1",
    "TtLossBceWithLogits",
    "TtLossCrossEntropy",
    "TtDropout",
    "TtTensorMax",
    "TtTensorMin",
    "TtMatrixTranspose",
    // M5: complex numbers (Language.md 8.4)
    "TtMatrixAdjoint",
    "TtTensorConj",
    "TtTensorReal",
    "TtTensorImag",
    "TtTensorArg",
    "TtTensorSum",
    "TtTensorOuter",
    "TtAffine",
    "TtLinearMap",
    "TtHomogeneousMap",
    "TtNorm",
    "TtDiagExtract",
    "TtMatrixUpperTriang",
    "TtMatrixBandExtract",
    "TtBlockMatrixExtr",
    "TtLayerNorm",
    "TtRMSNorm",
    "TtScaledDotProductAttention",
    "TtMultiHeadAttention",
    "TtPositionalEncoding",
    "TtRotaryEmbedding",
    "TtTensorReshape",
    "TtTensorPermute",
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
    "TtRangeMax",
    "TtRangeMin",
    "TtIntervalMax",
    "TtIntervalMin",
    "TtMatrixDeterminant",
    "TtMatrixTrace",
    "TtMatrixIdentity",
    "TtVectorCross",
    "TtFactorial",
    "TtTensorSplit",
    // phase 3, 2-bis d: shape (Language.md 8.4)
    "TtTensorSqueeze",
    "TtTensorUnsqueeze",
    "TtTensorExpand",
    "TtTensorRepeat",
    "TtTensorFlip",
    "TtTensorPad",
    "TtTensorReflectionPad",
    "TtTensorReplicationPad",
    "TtTensorCircularPad",
    // phase 3, 2-bis d: indexing (Language.md 8.4)
    "TtTensorGather",
    "TtTensorIndexSelect",
    "TtTensorScatter",
    "TtTensorScatterAdd",
    "TtTensorScatterReduce",
    "TtTensorIndexAdd",
    "TtTensorIndexCopy",
    "TtTensorIndexFill",
    "TtTensorIndexPut",
    "TtTensorSelectScatter",
    "TtTensorSliceScatter",
    "TtTensorDiagonalScatter",
    "TtTensorNonzero",
    // phase 3, 2-bis e: convolution and pooling (Language.md 8.4)
    "TtConv1d",
    "TtConv2d",
    "TtConv3d",
    "TtConvTranspose1d",
    "TtConvTranspose2d",
    "TtConvTranspose3d",
    "TtMaxPool1d",
    "TtMaxPool2d",
    "TtMaxPool3d",
    "TtAvgPool1d",
    "TtAvgPool2d",
    "TtAvgPool3d",
    "TtAdaptiveAvgPool1d",
    "TtAdaptiveAvgPool2d",
    "TtAdaptiveAvgPool3d",
    "TtAdaptiveMaxPool1d",
    "TtAdaptiveMaxPool2d",
    "TtAdaptiveMaxPool3d",
    "TtBatchNorm",
    "TtGroupNorm",
    "TtInstanceNorm",
    "TtUpsample",
    "TtGridSample",
    "TtUnfold",
    "TtFold",
    "TtEmbeddingBag",
    "TtCdist",
    "TtPdist",
    // trees, forests and clusters (Language.md 8.4)
    #[cfg(feature = "learn")]
    "TtDecisionTree",
    #[cfg(feature = "learn")]
    "TtRandomForest",
    #[cfg(feature = "learn")]
    "TtTreePredict",
    #[cfg(feature = "learn")]
    "TtTreeProbability",
    #[cfg(feature = "learn")]
    "TtGradientBoosting",
    #[cfg(feature = "learn")]
    "TtTreeImportance",
    #[cfg(feature = "learn")]
    "TtKMeans",
    // filters (Language.md 8.4)
    #[cfg(feature = "signal")]
    "TtButterworth",
    #[cfg(feature = "signal")]
    "TtChebyshev1",
    #[cfg(feature = "signal")]
    "TtFirDesign",
    #[cfg(feature = "signal")]
    "TtFilterOnce",
    #[cfg(feature = "signal")]
    "TtFilterBothWays",
    #[cfg(feature = "signal")]
    "TtFilterResponse",
    // hypothesis tests (Language.md 8.4)
    #[cfg(feature = "hypothesis")]
    "TtTTest",
    #[cfg(feature = "hypothesis")]
    "TtAnova",
    #[cfg(feature = "hypothesis")]
    "TtLevene",
    #[cfg(feature = "hypothesis")]
    "TtKruskalWallis",
    #[cfg(feature = "hypothesis")]
    "TtMannWhitney",
    #[cfg(feature = "hypothesis")]
    "TtWilcoxon",
    #[cfg(feature = "hypothesis")]
    "TtKolmogorovSmirnov",
    #[cfg(feature = "hypothesis")]
    "TtChiSquareTest",
    #[cfg(feature = "hypothesis")]
    "TtFisherExact",
    #[cfg(feature = "hypothesis")]
    "TtShapiroWilk",
    #[cfg(feature = "hypothesis")]
    "TtJarqueBera",
    #[cfg(feature = "hypothesis")]
    "TtNormalTest",
    #[cfg(feature = "hypothesis")]
    "TtCorrelationTest",
    #[cfg(feature = "hypothesis")]
    "TtTukey",
    #[cfg(feature = "hypothesis")]
    "TtTukeyInterval",
    #[cfg(feature = "hypothesis")]
    "TtTwoWayAnova",
    #[cfg(feature = "hypothesis")]
    "TtPValueAdjust",
    "TtSampledValue",
    "TtSampledIntegral",
    "TtSampledDerivative",
    "TtSampledSmooth",
    "TtTensorSelu",
    "TtTensorMish",
    "TtTensorHardSigmoid",
    "TtTensorPRelu",
    "TtTensorSwiGlu",
    "TtTensorLogSumExp",
    "TtTensorArgSort",
    "TtTensorStack",
    "TtTensorRoll",
    "TtTensorOneHot",
    "TtLossNll",
    "TtLossHuber",
    "TtTensorFull",
    "TtTensorArange",
    "TtTensorMeshgrid",
    "TtTensorToDtype",
];

/// The samples beyond the order in the window of `differentiate` (Language.md 8.4): of second order, at the ends too.
const DERIVATIVE_EXTRA_SAMPLES: usize = 2;

/// The mesh an engine lends to the walk (Language.md 8.15).
pub trait OnMesh {
    /// The value of an integral over a domain, of the nodes of a space or of the cells of the mesh.
    fn whole(&self, id: &str) -> Result<TensorData, MathError>;
    /// The values of the field of `id` at points, given by coordinate, and the number of its components.
    fn at(&self, id: &str, points: &[Vec<f64>]) -> Result<(Vec<f64>, Option<usize>), MathError>;
}

/// The linear algebra an engine lends to the walk (Language.md 8.4). The error is a code (`E023`) or none for shapes
/// that do not fit (`E014`), and its text.
#[derive(Clone, Copy)]
pub struct LinAlg {
    /// `TtTensorSolve` (A, B), `TtMatrixInverse`, `TtMatrixPseudoInverse` and the functions of a matrix (A), with the
    /// value of their parameter.
    pub dense: fn(&str, &[TensorData], Option<f64>) -> Result<Solved, (Option<&'static str>, Text)>,
    /// `TtTensorSolve` with A over a set of pairs (Language.md 8.10).
    pub sparse: fn(&Sparse, &TensorData) -> Result<Solved, (Option<&'static str>, Text)>,
}

/// A result of linear algebra and, for a square system, an estimate of its condition in the norm 1.
#[derive(Debug, Clone)]
pub struct Solved {
    pub value: TensorData,
    pub condition: Option<f64>,
}

/// Why the values over a set of pairs are not the matrix of a system.
enum NoMatrix {
    Shape(Text),
    Other(MathError),
}

impl NoMatrix {
    fn at(self, id: &str) -> MathError {
        match self {
            Self::Shape(m) => MathError::coded("E014", m, id),
            Self::Other(e) => e,
        }
    }
}

/// A function implemented by content (`f : D → C implemented by "m.onnx" (Onnx)`): called with the content's id, the
/// transformation's id and the arguments' values, it gives the call's value (Language.md 8.6).
pub type Opaque<'v> = Box<dyn FnMut(&str, &str, &[TensorData]) -> Result<TensorData, MathError> + 'v>;

/// The record a variable of a function names.
fn record_of(variable: &OperandRef, id: &str) -> Result<String, MathError> {
    match &variable.operand {
        Operand::Parameter(r) | Operand::Vector(r) | Operand::Matrix(r) | Operand::Tensor(r) => Ok(r.clone()),
        _ => Err(MathError::at(
            text!("Transformation ${id}: a variable is the record of a symbol", id),
            id,
        )),
    }
}

/// The record of each variable, in order.
pub(crate) fn records_of(variables: &[OperandRef], id: &str) -> Result<Vec<String>, MathError> {
    variables.iter().map(|v| record_of(v, id)).collect()
}

/// One walk of a model's DAG.
pub struct Eval<'v, 'a, T: Elem> {
    pub view: &'v ModelView<'a>,
    /// Values put in place of records (an unknown, a state, the independent variable) or of transformations (a
    /// state's derivative `ẋ` read on a right-hand side), by record id.
    pub overrides: HashMap<String, Tens<T>>,
    /// Checked before each transformation: a run out of time or cancelled stops there.
    pub stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Set by an engine that solves linear systems (faer); without it those operations are `E013`.
    pub linalg: Option<LinAlg>,
    /// Set by an engine that runs functions implemented by content (ONNX Runtime); without it they are `E013`.
    pub opaque: Option<Opaque<'v>>,
    /// Set by the engine of finite elements; without it the operations on a mesh are `E013`.
    pub mesh: Option<&'v dyn OnMesh>,
    /// The most bytes the tape of a backward derivation takes (`max-tensor-bytes`).
    pub max_bytes: usize,
    cache: HashMap<String, Tens<T>>,
    /// Values of logical operations held packed by the boolean kernel (docs/BooleanAlgebra.md): kept packed from one
    /// logical operation to the next, numbers in `cache` only when an operation needs them.
    bits: HashMap<String, BoolArray>,
    /// Of an integrand and its variable, the transformations to compute again at each point of the quadrature.
    dependents: HashMap<(String, String), Rc<[String]>>,
}

impl<'v, 'a, T: Elem> Eval<'v, 'a, T> {
    pub fn new(view: &'v ModelView<'a>) -> Self {
        Self {
            view,
            overrides: HashMap::new(),
            stop: None,
            linalg: None,
            opaque: None,
            mesh: None,
            max_bytes: 1 << 28,
            dependents: HashMap::new(),
            cache: HashMap::new(),
            bits: HashMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.cache.clear();
        self.bits.clear();
    }

    /// Forgets what was computed of `t`, packed or not, and gives back its numbers if it had them.
    fn forget(&mut self, t: &str) -> Option<Tens<T>> {
        self.bits.remove(t);
        self.cache.remove(t)
    }

    /// The value of transformation `id`, its operands first.
    pub fn transformation(&mut self, id: &str) -> Result<Tens<T>, MathError> {
        if let Some(v) = self.overrides.get(id).or_else(|| self.cache.get(id)) {
            return Ok(v.clone());
        }
        if let Some(b) = self.bits.get(id) {
            let v = unpacked(b);
            self.cache.insert(id.to_string(), v.clone());
            return Ok(v);
        }
        for t in self.view.evaluation_order(&[id.to_string()], &|t| {
            self.overrides.contains_key(t) || self.cache.contains_key(t) || self.bits.contains_key(t)
        })? {
            if let Some(v) = self.overrides.get(&t) {
                self.cache.insert(t, v.clone());
                continue;
            }
            if self
                .stop
                .as_ref()
                .is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed))
            {
                return Err(MathError::new("run stopped"));
            }
            if !self.cache.contains_key(&t) && !self.bits.contains_key(&t) {
                match self.packed(&t).map_err(|e| e.or_at(&t))? {
                    Some(Fast::Bits(b)) => {
                        self.bits.insert(t, b);
                    }
                    Some(Fast::Value(v)) => {
                        self.cache.insert(t, v);
                    }
                    None => {
                        let v = self.node(&t).map_err(|e| e.or_at(&t))?;
                        self.cache.insert(t, v);
                    }
                }
            }
        }
        if let Some(v) = self.cache.get(id) {
            return Ok(v.clone());
        }
        let v = unpacked(&self.bits[id]);
        self.cache.insert(id.to_string(), v.clone());
        Ok(v)
    }

    /// A logical operation on packed operands, or ∃ of a packed operand (docs/BooleanAlgebra.md): the same values as
    /// `node`, `None` where the kernel does not apply (another operation, a scalar, operands of different shapes,
    /// which `node` broadcasts) and `node` computes it.
    fn packed(&mut self, id: &str) -> Result<Option<Fast<T>>, MathError> {
        let Some(attrs) = self.view.transformation(id) else {
            return Ok(None);
        };
        let ttype = attrs.get("transformationTypeEnumId").cloned().unwrap_or_default();
        let ops: Vec<OperandRef> = self.view.operands(id).to_vec();
        let wrap = |m: Text| {
            MathError::coded("E013", text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @m), id)
        };
        match ttype.as_str() {
            "TtTensorLogicalAnd" | "TtTensorLogicalOr" | "TtTensorLogicalXor" => {
                let (Some(l), Some(r)) = (Self::role(&ops, |r| r.contains("Left")).cloned(), Self::role(&ops, |r| r.contains("Right")).cloned()) else {
                    return Ok(None);
                };
                let (Some(a), Some(b)) = (self.packed_operand(&l, &wrap)?, self.packed_operand(&r, &wrap)?) else {
                    return Ok(None);
                };
                if a.shape() != b.shape() {
                    return Ok(None);
                }
                let c = match ttype.as_str() {
                    "TtTensorLogicalAnd" => a.and(&b),
                    "TtTensorLogicalOr" => a.or(&b),
                    _ => a.xor(&b),
                };
                Ok(Some(Fast::Bits(c.map_err(wrap)?)))
            }
            "TtTensorLogicalNot" => {
                let Some(x) = Self::role(&ops, |r| r == "TotSingle").cloned() else {
                    return Ok(None);
                };
                Ok(self.packed_operand(&x, &wrap)?.map(|a| Fast::Bits(a.not())))
            }
            "TtTensorAny" => {
                // of all the elements only, and only of an operand already packed: packing numbers to look at them once
                // gains nothing
                let Some(x) = Self::role(&ops, |r| r == "TotSingle").cloned() else {
                    return Ok(None);
                };
                let Operand::Transformation(of) = &x.operand else {
                    return Ok(None);
                };
                if self.overrides.contains_key(of)
                    || self.param(&ops, "ReductionDim")?.is_some()
                    || self.param(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0
                {
                    return Ok(None);
                }
                Ok(self.bits.get(of).map(|b| Fast::Value(Tens::scalar(boolean(b.any())))))
            }
            // 𝟙 of a packed operand: the same 1 and 0, kept as bits until an operation asks for numbers; a sum of all
            // the elements of a packed array is the population count of its words (|S|, ∃!; docs/BooleanAlgebra.md)
            "TtTensorIndicator" => {
                let Some(Operand::Transformation(of)) = Self::role(&ops, |r| r == "TotSingle").map(|o| o.operand.clone()) else {
                    return Ok(None);
                };
                if self.overrides.contains_key(&of) {
                    return Ok(None);
                }
                Ok(self.bits.get(&of).map(|b| Fast::Bits(b.clone())))
            }
            "TtTensorSum" => {
                let Some(Operand::Transformation(of)) = Self::role(&ops, |r| r == "TotSingle").map(|o| o.operand.clone()) else {
                    return Ok(None);
                };
                if self.overrides.contains_key(&of) || self.param(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0 {
                    return Ok(None);
                }
                let Some(b) = self.bits.get(&of) else {
                    return Ok(None);
                };
                // all the elements: no axis named, or the only axis of a vector
                match self.param(&ops, "ReductionDim")? {
                    None => {}
                    Some(d) if d == 0.0 && b.shape().len() == 1 => {}
                    Some(_) => return Ok(None),
                }
                Ok(Some(Fast::Value(Tens::scalar(T::constant(b.count() as f64)))))
            }
            // a comparison of two arrays of one shape, or of an array and a number: its bits directly, without the
            // numbers 1 and 0 (docs/BooleanAlgebra.md, section 6)
            "TtTensorEq" | "TtTensorNe" | "TtTensorLt" | "TtTensorLe" | "TtTensorGt" | "TtTensorGe" => {
                self.packed_comparison(&ttype, &ops, &wrap)
            }
            // the boolean semiring (Language.md 8.19): always packed, out of line so that this frame, on the path of
            // nested evaluations, stays small
            "TtRelationProduct" => self.relation_product(&ops, &wrap).map(|b| Some(Fast::Bits(b))),
            "TtRelationClosure" | "TtRelationReflexiveClosure" => {
                self.relation_closure(&ops, ttype == "TtRelationClosure", &wrap).map(|b| Some(Fast::Bits(b)))
            }
            _ => Ok(None),
        }
    }

    /// `a < b` and the other comparisons, packed: the same values as `node` (equality and order at the point, a
    /// value that is not one at a point refused alike); `None` for two numbers, or two arrays of different shapes that
    /// `node` broadcasts.
    #[inline(never)]
    fn packed_comparison(&mut self, ttype: &str, ops: &[OperandRef], wrap: &dyn Fn(Text) -> MathError) -> Result<Option<Fast<T>>, MathError> {
        let (Some(l), Some(r)) = (Self::role(ops, |r| r.contains("Left")).cloned(), Self::role(ops, |r| r.contains("Right")).cloned()) else {
            return Ok(None);
        };
        let a = self.operand(&l)?;
        let b = self.operand(&r)?;
        let shape = match (a.shape.is_empty(), b.shape.is_empty()) {
            (true, true) => return Ok(None),
            (false, true) => a.shape.clone(),
            (true, false) => b.shape.clone(),
            (false, false) if a.shape == b.shape => a.shape.clone(),
            _ => return Ok(None),
        };
        let n: usize = shape.iter().product();
        let at = |t: &Tens<T>, i: usize| if t.shape.is_empty() { 0 } else { i };
        let mut elements = Vec::with_capacity(n);
        for i in 0..n {
            let (x, y) = (&a.data[at(&a, i)], &b.data[at(&b, i)]);
            let v = match ttype {
                "TtTensorEq" => decided(x.equals(y)),
                "TtTensorNe" => decided(x.equals(y)).map(|e| !e),
                _ => {
                    let (x, y) = (point(x).map_err(wrap)?, point(y).map_err(wrap)?);
                    Ok(match ttype {
                        "TtTensorLt" => x < y,
                        "TtTensorLe" => x <= y,
                        "TtTensorGt" => x > y,
                        _ => x >= y,
                    })
                }
            };
            elements.push(v.map_err(wrap)?);
        }
        let axes = shape.iter().map(|d| Universe::indices(*d)).collect();
        BoolArray::from_elements(axes, elements).map(|b| Some(Fast::Bits(b))).map_err(wrap)
    }

    /// `R · S` of relations or subsets in 𝔹 (Language.md 8.19), a vector one row on the left and one column on the right.
    #[inline(never)]
    fn relation_product(&mut self, ops: &[OperandRef], wrap: &dyn Fn(Text) -> MathError) -> Result<BoolArray, MathError> {
        let (Some(l), Some(r)) = (Self::role(ops, |r| r.contains("Left")).cloned(), Self::role(ops, |r| r.contains("Right")).cloned()) else {
            return Err(wrap(text!("the product of relations takes a left and a right operand")));
        };
        let (Some(a), Some(b)) = (self.packed_operand(&l, wrap)?, self.packed_operand(&r, wrap)?) else {
            return Err(wrap(text!("the product of relations takes vectors and matrices, not a scalar")));
        };
        let (ra, rb) = (a.shape().len(), b.shape().len());
        if ra > 2 || rb > 2 || (ra, rb) == (1, 1) {
            return Err(wrap(text!(
                "the product of relations takes a vector and a matrix or two matrices, not shapes ${left} and ${right}",
                left = format!("{:?}", a.shape()),
                right = format!("{:?}", b.shape())
            )));
        }
        // a vector on the left is a row, on the right a column
        let left = relation(&a, ra == 1).map_err(wrap)?;
        let right = relation(&b, false).map_err(wrap)?;
        if left.cols().size() != right.rows().size() {
            return Err(wrap(text!(
                "shapes ${left} and ${right} do not fit",
                left = format!("{:?}", a.shape()),
                right = format!("{:?}", b.shape())
            )));
        }
        let c = left.product(&right).map_err(wrap)?;
        let axes = match (ra, rb) {
            (1, _) => vec![c.cols().clone()],
            (_, 1) => vec![c.rows().clone()],
            _ => vec![c.rows().clone(), c.cols().clone()],
        };
        BoolArray::from_elements(axes, c.to_bools()).map_err(wrap)
    }

    /// `R⁺` (`transitive`) or `R*` of a square relation in 𝔹 (Language.md 8.19).
    #[inline(never)]
    fn relation_closure(&mut self, ops: &[OperandRef], transitive: bool, wrap: &dyn Fn(Text) -> MathError) -> Result<BoolArray, MathError> {
        let Some(x) = Self::role(ops, |r| r == "TotSingle").cloned() else {
            return Err(wrap(text!("a closure takes one operand")));
        };
        let a = self.packed_operand(&x, wrap)?.filter(|a| a.shape().len() == 2);
        let Some(a) = a.filter(|a| a.shape()[0] == a.shape()[1]) else {
            return Err(wrap(text!("a closure takes a square relation")));
        };
        let r = relation(&a, false).map_err(wrap)?;
        let c = if transitive { r.closure() } else { r.star() }.map_err(wrap)?;
        BoolArray::from_elements(a.axes().to_vec(), c.to_bools()).map_err(wrap)
    }

    /// An operand packed: as it is when a logical operation left it packed, else its numbers packed (true where not
    /// zero, as `logic` reads them); `None` for a scalar, which `node` computes as fast.
    fn packed_operand(&mut self, o: &OperandRef, wrap: &dyn Fn(Text) -> MathError) -> Result<Option<BoolArray>, MathError> {
        if let Operand::Transformation(id) = &o.operand
            && !self.overrides.contains_key(id)
            && let Some(b) = self.bits.get(id)
        {
            return Ok(Some(b.clone()));
        }
        let v = self.operand(o)?;
        if v.shape.is_empty() {
            return Ok(None);
        }
        let mut elements = Vec::with_capacity(v.data.len());
        for x in &v.data {
            elements.push(point(x).map_err(wrap)? != 0.0);
        }
        let axes = v.shape.iter().map(|d| Universe::indices(*d)).collect();
        BoolArray::from_elements(axes, elements).map(Some).map_err(wrap)
    }

    /// The value of one operand.
    /// Whether an operand is a boolean, read from the operations that give it (Language.md 8.4, booleans): a 𝔹
    /// datum is a number.
    fn is_boolean(&self, o: &OperandRef) -> bool {
        let (Operand::Transformation(id) | Operand::Tensor(id)) = &o.operand else {
            return false;
        };
        let Some(attrs) = self.view.transformation(id) else {
            return false;
        };
        let ops = self.view.operands(id);
        let first = |pred: &dyn Fn(&str) -> bool| ops.iter().find(|o| pred(&o.role)).cloned();
        match attrs
            .get("transformationTypeEnumId")
            .map(String::as_str)
            .unwrap_or_default()
        {
            "TtTensorEq" | "TtTensorNe" | "TtTensorLt" | "TtTensorLe" | "TtTensorGt" | "TtTensorGe"
            | "TtTensorLogicalAnd" | "TtTensorLogicalOr" | "TtTensorLogicalXor" | "TtTensorLogicalNot"
            | "TtTensorIsNan" | "TtTensorIsInf" | "TtRelationProduct" | "TtRelationClosure"
            | "TtRelationReflexiveClosure" => true,
            "TtMatrixTranspose" => first(&|r| r == "TotSingle").is_some_and(|l| self.is_boolean(&l)),
            "TtTensorWhere" | "TtTensorBitwiseAnd" | "TtTensorBitwiseOr" | "TtTensorBitwiseXor" => {
                first(&|r| r == "TotLeft").is_some_and(|l| self.is_boolean(&l))
            }
            "TtTensorBitwiseNot" | "TtFunctionValue" => {
                first(&|r| r == "TotSingle").is_some_and(|l| self.is_boolean(&l))
            }
            _ => false,
        }
    }

    pub fn operand(&mut self, o: &OperandRef) -> Result<Tens<T>, MathError> {
        let id = match &o.operand {
            Operand::Transformation(t) => return self.transformation(t),
            Operand::Enum(e) => {
                return Err(MathError::new(text!(
                    "the enum operand ${operand} has no value",
                    operand = e
                )));
            }
            Operand::Parameter(p) | Operand::Vector(p) | Operand::Matrix(p) | Operand::Tensor(p) => p,
        };
        if let Some(v) = self.overrides.get(id) {
            return Ok(v.clone());
        }
        match &o.operand {
            Operand::Parameter(p) => {
                if let Some(sym) = self.view.symbol_of_record(p)
                    && sym.kind == crate::model::SymbolKind::Computed
                    && let Some(t) = self.view.ir.entities.get("moqui.math.Transformation").and_then(|m| {
                        m.iter()
                            .find(|(_, a)| a.get("resultParameterId") == Some(p))
                            .map(|(id, _)| id.clone())
                    })
                {
                    return self.transformation(&t);
                }
                Ok(Tens::scalar(T::constant(self.view.parameter_value(p)?)))
            }
            Operand::Vector(v) => self.array("moqui.math.Vector", v),
            Operand::Matrix(m) => self.array("moqui.math.Matrix", m),
            Operand::Tensor(t) => self.array("moqui.math.Tensor", t),
            _ => unreachable!(),
        }
    }

    fn array(&mut self, entity: &str, id: &str) -> Result<Tens<T>, MathError> {
        // an array computed by a transformation (`C` of `C ≔ A B`)
        let result_field = match entity {
            "moqui.math.Vector" => "resultVectorId",
            "moqui.math.Matrix" => "resultMatrixId",
            _ => "resultTensorId",
        };
        if let Some(t) = self.view.ir.entities.get("moqui.math.Transformation").and_then(|m| {
            m.iter()
                .find(|(_, a)| a.get(result_field).map(String::as_str) == Some(id))
                .map(|(t, _)| t.clone())
        }) {
            return self.transformation(&t);
        }
        Tens::from_data(&self.view.array_value(entity, id)?).map_err(|m| MathError::coded("E013", m, id))
    }

    fn role(ops: &[OperandRef], pred: impl Fn(&str) -> bool) -> Option<&OperandRef> {
        ops.iter().find(|o| pred(&o.role))
    }

    /// A parameter given, else its default in the seed (ADR 0007: no numbers in the engine).
    fn setting(&self, ops: &[OperandRef], def: &str, ttype: &str, id: &str) -> Result<f64, MathError> {
        self.param(ops, def)?
            .or_else(|| self.view.default_of(def))
            .ok_or_else(|| {
                MathError::at(
                    text!(
                        "${operation}: ${parameter} not given and without a default in the seed",
                        operation = ttype,
                        parameter = def
                    ),
                    id,
                )
            })
    }

    /// Every value of a parameter given once per element of a tuple, in the order of the operands (2-bis d).
    fn params(&self, ops: &[OperandRef], def: &str) -> Result<Vec<f64>, MathError> {
        let mut out = Vec::new();
        for o in ops {
            if let Operand::Parameter(p) = &o.operand
                && self.view.parameter_def(p) == Some(def)
            {
                out.push(self.view.parameter_value(p)?);
            }
        }
        Ok(out)
    }

    fn param(&self, ops: &[OperandRef], def: &str) -> Result<Option<f64>, MathError> {
        for o in ops {
            if let Operand::Parameter(p) = &o.operand
                && self.view.parameter_def(p) == Some(def)
            {
                return self.view.parameter_value(p).map(Some);
            }
        }
        Ok(None)
    }

    /// Trees, forests and clusters (Language.md 8.4), learnt from numbers: none of them has a derivative.
    #[cfg(feature = "learn")]
    fn learnt(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        use crate::learn::{self, Draws, Growth, Rows};
        let coded = |code: &'static str, m: Text| {
            MathError::coded(
                code,
                text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @m),
                id,
            )
        };
        let bad = |m: Text| coded("E014", m);
        let mut numbers = |role: &str| -> Result<Option<(Vec<usize>, Vec<f64>)>, MathError> {
            let Some(o) = ops.iter().find(|o| o.role == role || o.role.starts_with(role) && role == "TotRight") else {
                return Ok(None);
            };
            let t = self.operand(o)?;
            let data: Option<Vec<f64>> = t.data.iter().map(T::as_constant).collect();
            let data = data.ok_or_else(|| {
                coded("E013", text!("an unknown among the operands of `${operation}`, which has no derivative", operation = ttype))
            })?;
            Ok(Some((t.shape, data)))
        };
        let missing = |role: &str| coded("E010", text!("the role ${role} is missing", role));
        let first = numbers("TotSingle")?.ok_or_else(|| missing("TotSingle"))?;
        let second = numbers("TotRight")?;
        let start = numbers("TotStart")?;
        let rows = |(shape, _): &(Vec<usize>, Vec<f64>)| match shape[..] {
            [count, width] => Ok((count, width)),
            _ => Err(bad(text!(
                "`${operation}` takes an operand of ${count} axes, not ${rank}",
                operation = ttype,
                count = 2,
                rank = shape.len()
            ))),
        };
        let (count, width) = rows(&first)?;
        let x = Rows { count, width, data: &first.1 };
        // a whole number of the operation, from its least value on
        let whole = |def: &str, least: f64| -> Result<Option<f64>, MathError> {
            let v = self.param(ops, def)?.or_else(|| self.view.default_of(def));
            match v {
                Some(v) if v.fract() != 0.0 || v < least || v > 9_007_199_254_740_992.0 => {
                    Err(bad(text!("${parameter} is ${value}, not a whole number from ${least}", parameter = def, value = v, least)))
                }
                v => Ok(v),
            }
        };
        let set = |def: &str, least: f64| {
            whole(def, least)?.ok_or_else(|| {
                bad(text!("${operation}: ${parameter} not given and without a default in the seed", operation = ttype, parameter = def))
            })
        };
        let (shape, data) = match ttype {
            "TtKMeans" => {
                let k = set("KMeansClusters", 1.0)? as usize;
                let given = match &start {
                    Some(s) => {
                        let (count, width) = rows(s)?;
                        Some(Rows { count, width, data: &s.1 })
                    }
                    None => None,
                };
                let (runs, seed) = (set("KMeansRuns", 1.0)? as usize, set("KMeansSeed", 0.0)? as u64);
                (vec![k, width], learn::centres(x, k, given, runs, seed).map_err(bad)?)
            }
            "TtDecisionTree" | "TtRandomForest" => {
                let y = second.ok_or_else(|| missing("TotRight"))?;
                let criterion = ops.iter().find(|o| o.role == "TotEnumValue").and_then(|o| match &o.operand {
                    Operand::Enum(e) => Some(e.as_str()),
                    _ => None,
                });
                let growth = Growth {
                    depth: whole("TreeDepth", 1.0)?.map(|d| d as usize),
                    leaf: set("TreeMinSamplesLeaf", 1.0)? as usize,
                    split: set("TreeMinSamplesSplit", 2.0)? as usize,
                };
                let draws = match ttype {
                    "TtRandomForest" => Some(Draws {
                        trees: set("ForestTrees", 1.0)? as usize,
                        features: whole("ForestMaxFeatures", 1.0)?.map(|m| m as usize),
                        seed: set("ForestSeed", 0.0)? as u64,
                    }),
                    _ => None,
                };
                let criterion = criterion.ok_or_else(|| missing("TotEnumValue"))?;
                let (columns, data) = learn::grow(x, &y.1, criterion, growth, draws).map_err(bad)?;
                (vec![data.len() / columns, columns], data)
            }
            "TtGradientBoosting" => {
                let y = second.ok_or_else(|| missing("TotRight"))?;
                let loss = ops
                    .iter()
                    .find(|o| o.role == "TotEnumValue")
                    .and_then(|o| match &o.operand {
                        Operand::Enum(e) => Some(e.as_str()),
                        _ => None,
                    })
                    .ok_or_else(|| missing("TotEnumValue"))?;
                let growth = Growth {
                    depth: Some(set("BoostDepth", 1.0)? as usize),
                    leaf: set("TreeMinSamplesLeaf", 1.0)? as usize,
                    split: set("TreeMinSamplesSplit", 2.0)? as usize,
                };
                let boosting = learn::Boosting {
                    trees: set("BoostTrees", 1.0)? as usize,
                    rate: self
                        .param(ops, "BoostLearningRate")?
                        .or_else(|| self.view.default_of("BoostLearningRate"))
                        .ok_or_else(|| missing("BoostLearningRate"))?,
                };
                let (columns, data) = learn::boost(x, &y.1, loss, growth, boosting).map_err(bad)?;
                (vec![data.len() / columns, columns], data)
            }
            "TtTreeImportance" => {
                let z = second.ok_or_else(|| missing("TotRight"))?;
                let (_, columns) = rows(&z)?;
                (vec![columns], learn::importance(x, columns).map_err(bad)?)
            }
            _ => {
                let z = second.ok_or_else(|| missing("TotRight"))?;
                let (count, columns) = rows(&z)?;
                let parts = ttype == "TtTreeProbability";
                let data = learn::predict(x, Rows { count, width: columns, data: &z.1 }, parts).map_err(bad)?;
                let mut shape = vec![count];
                // the classes: the parts of a tree or a forest, the start of a boosting
                if parts {
                    shape.push(if count == 0 { 0 } else { data.len() / count });
                }
                (shape, data)
            }
        };
        Ok(Tens {
            shape,
            data: data.into_iter().map(T::constant).collect(),
        })
    }

    /// Filters (Language.md 8.4): their design and their response from numbers, what they give of any signal.
    #[cfg(feature = "signal")]
    fn filtered(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        use crate::filters::{self, Band, Filter};
        let coded = |code: &'static str, m: Text| {
            MathError::coded(
                code,
                text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @m),
                id,
            )
        };
        let bad = |m: Text| coded("E014", m);
        let mut read = |role: &str| -> Result<Vec<Tens<T>>, MathError> {
            ops.iter().filter(|o| o.role == role || role == "TotRight" && o.role.starts_with(role)).map(|o| self.operand(o)).collect()
        };
        let constants = |x: &Tens<T>| -> Result<Vec<f64>, MathError> {
            let data: Option<Vec<f64>> = x.data.iter().map(T::as_constant).collect();
            data.ok_or_else(|| coded("E013", text!("an unknown among the operands of `${operation}`, which has no derivative", operation = ttype)))
        };
        let missing = |role: &str| coded("E010", text!("the role ${role} is missing", role));
        let number = |x: &Tens<T>, what: &str| match constants(x)?[..] {
            [v] => Ok(v),
            _ => Err(bad(text!("${what} of a filter is one number, not an array of shape ${shape}", what, shape = format!("{:?}", x.shape)))),
        };
        let first = read("TotSingle")?.pop().ok_or_else(|| missing("TotSingle"))?;
        let rate = match read("TotRate")?.pop() {
            Some(r) => Some(number(&r, "rate")?),
            None => None,
        };
        if matches!(ttype, "TtButterworth" | "TtChebyshev1" | "TtFirDesign") {
            let edges = read("TotFrequency")?.iter().map(|f| number(f, "frequency")).collect::<Result<Vec<_>, _>>()?;
            let choice = |prefix: &str| {
                ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(e) if e.starts_with(prefix) => Some(e.as_str()),
                    _ => None,
                })
            };
            let kind = choice("Fk").ok_or_else(|| missing("TotEnumValue"))?;
            let band = Band::of(kind, &edges, rate.ok_or_else(|| missing("TotRate"))?).map_err(bad)?;
            let count = number(&first, "order")?;
            let (columns, data) = match ttype {
                "TtFirDesign" => (0, filters::window_design(count, band, choice("Wk").unwrap_or("WkHamming")).map_err(bad)?),
                _ => {
                    let ripple = match ttype {
                        "TtChebyshev1" => Some(self.setting(ops, "FilterRipple", ttype, id)?),
                        _ => None,
                    };
                    (filters::COLUMNS, filters::design(count, ripple, band).map_err(bad)?)
                }
            };
            let shape = if columns == 0 { vec![data.len()] } else { vec![data.len() / columns, columns] };
            return Ok(Tens { shape, data: data.into_iter().map(T::constant).collect() });
        }
        let filter = Filter::of(&first.shape, &constants(&first)?).map_err(bad)?;
        let x = read("TotRight")?.pop().ok_or_else(|| missing("TotRight"))?;
        if ttype != "TtFilterResponse" {
            return filter.apply(&x, ttype == "TtFilterBothWays").map_err(bad);
        }
        let rate = rate.ok_or_else(|| missing("TotRate"))?;
        if !(rate.is_finite() && rate > 0.0) {
            return Err(bad(text!("the rate ${rate} of the samples is not a number above 0", rate)));
        }
        let data = constants(&x)?.into_iter().map(|f| {
            let h = filter.response(f / rate);
            T::of_parts(h.re, h.im).ok_or_else(|| bad(text!("a complex value where this engine computes with real numbers")))
        });
        Ok(Tens { data: data.collect::<Result<_, _>>()?, shape: x.shape })
    }

    /// The hypothesis tests (Language.md 8.4), on numbers: none of them has a derivative.
    #[cfg(feature = "hypothesis")]
    fn hypothesis(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        use crate::hypothesis::{self as tests, How};
        let coded = |code: &'static str, m: Text| {
            MathError::coded(
                code,
                text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @m),
                id,
            )
        };
        let bad = |m: Text| coded("E014", m);
        let mut numbers = |role: &str| -> Result<Vec<(Vec<usize>, Vec<f64>)>, MathError> {
            let mut out = Vec::new();
            for o in ops.iter().filter(|o| o.role == role || o.role.starts_with(role) && role == "TotRight") {
                let t = self.operand(o)?;
                let data: Option<Vec<f64>> = t.data.iter().map(T::as_constant).collect();
                let data = data.ok_or_else(|| {
                    coded("E013", text!("an unknown among the operands of `${operation}`, which has no derivative", operation = ttype))
                })?;
                if let Some(v) = data.iter().find(|v| !v.is_finite()) {
                    return Err(bad(text!("the value ${value} of a sample is not a finite number", value = v)));
                }
                out.push((t.shape, data));
            }
            Ok(out)
        };
        let first = numbers("TotSingle")?;
        let second = numbers("TotRight")?.pop();
        let groups = numbers("TotGroups")?.pop();
        let second_groups = numbers("TotSecondGroups")?.pop();
        let expected = numbers("TotExpected")?.pop();
        let Some((shape, data)) = first.first() else {
            return Err(coded("E010", text!("the role ${role} is missing", role = "TotSingle")));
        };
        let table = ttype == "TtFisherExact" || ttype == "TtChiSquareTest" && shape.len() == 2;
        let axes = if table { 2 } else { 1 };
        for (shape, _) in first.iter().chain(&second).chain(&groups).chain(&second_groups).chain(&expected) {
            if shape.len() != axes {
                return Err(bad(text!(
                    "`${operation}` takes an operand of ${count} axes, not ${rank}",
                    operation = ttype,
                    count = axes,
                    rank = shape.len()
                )));
            }
        }
        // a parameter that the test has, and its default
        let set = |def: &str| self.param(ops, def).map(|v| v.or_else(|| self.view.default_of(def)));
        let how = How {
            alternative: tests::Alternative::TwoSided,
            mean: set("TTestMean")?.unwrap_or(0.0),
            level: set("TestLevel")?.unwrap_or(0.95),
            equal_var: set("TestEqualVar")?.unwrap_or(1.0) != 0.0,
            paired: set("TTestPaired")?.unwrap_or(0.0) != 0.0,
            correction: set("TestCorrection")?.unwrap_or(1.0) != 0.0,
        };
        let choice = ops.iter().find(|o| o.role == "TotEnumValue").and_then(|o| match &o.operand {
            Operand::Enum(e) => Some(e.as_str()),
            _ => None,
        });
        let how = match (ttype, choice) {
            ("TtCorrelationTest" | "TtPValueAdjust", _) | (_, None) => how,
            (_, Some(e)) => How {
                alternative: tests::alternative(e).ok_or_else(|| bad(text!("${value} is not an alternative of a test", value = e)))?,
                ..how
            },
        };
        let samples = || match &groups {
            Some((_, g)) => tests::by_group(data, g),
            None => Ok(first.iter().map(|(_, x)| x.clone()).collect()),
        };
        let y = second.as_ref().map(|(_, y)| y.as_slice());
        let out = match ttype {
            "TtAnova" | "TtLevene" | "TtKruskalWallis" => samples().and_then(|g| tests::of_groups(ttype, &g, &how)),
            "TtTukey" => {
                let groups = samples().map_err(bad)?;
                let k = groups.len();
                let data = tests::tukey(&groups).map_err(bad)?;
                return Ok(Tens { shape: vec![k, k], data: data.into_iter().map(T::constant).collect() });
            }
            "TtTukeyInterval" => {
                let groups = samples().map_err(bad)?;
                let k = groups.len();
                let level = set("TukeyLevel")?.unwrap_or(0.95);
                let data = tests::tukey_interval(&groups, level).map_err(bad)?;
                return Ok(Tens { shape: vec![2, k, k], data: data.into_iter().map(T::constant).collect() });
            }
            "TtTwoWayAnova" => {
                let (Some((_, a)), Some((_, b))) = (&groups, &second_groups) else {
                    return Err(coded("E010", text!("the role ${role} is missing", role = "TotGroups, TotSecondGroups")));
                };
                let interaction = set("AnovaInteraction")?.unwrap_or(1.0) != 0.0;
                let kind = set("AnovaSumType")?.unwrap_or(2.0);
                let rows = tests::two_way(data, a, b, interaction, kind).map_err(bad)?;
                let count = rows.len() / 5;
                return Ok(Tens { shape: vec![count, 5], data: rows.into_iter().map(T::constant).collect() });
            }
            "TtChiSquareTest" if table => tests::independence(data, shape[0], shape[1], how.correction),
            "TtChiSquareTest" => tests::fit(data, expected.as_ref().map(|(_, e)| e.as_slice())),
            "TtFisherExact" => tests::fisher(data, shape[0], shape[1], &how),
            "TtPValueAdjust" => tests::adjust(data, choice.unwrap_or("PamHolm")),
            "TtCorrelationTest" => match y {
                Some(y) => tests::correlation(data, y, choice.unwrap_or("CmtPearson")),
                None => Err(text!("the test takes two samples")),
            },
            _ => tests::of_samples(ttype, data, y, &how),
        }
        .map_err(bad)?;
        Ok(Tens { shape: vec![out.len()], data: out.into_iter().map(T::constant).collect() })
    }

    /// The calculus on samples (Language.md 8.4), by the kernel of the services (`sampled.rs`). Every operation is
    /// linear in the values: with unknowns among them the kernel gives the weights, as the images of the unit values.
    fn samples(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        let coded = |code: &'static str, m: Text| {
            MathError::coded(
                code,
                text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @m),
                id,
            )
        };
        let refused = |m: Text| coded("E026", m);
        let given = |role: &str| ops.iter().find(|o| o.role == role || o.role.starts_with(role) && role == "TotRight");
        let missing = |role: &str| {
            coded("E010", text!("the role ${role} is missing", role))
        };
        let x = self.operand(given("TotSingle").ok_or_else(|| missing("TotSingle"))?)?;
        let y = self.operand(given("TotRight").ok_or_else(|| missing("TotRight"))?)?;
        if x.shape.len() != 1 || y.shape.first() != x.shape.first() {
            return Err(coded(
                "E014",
                text!(
                    "`${operation}`: shapes ${a} and ${b} are not N abscissas and N values, one for each",
                    operation = ttype,
                    a = format!("{:?}", x.shape),
                    b = format!("{:?}", y.shape)
                ),
            ));
        }
        let n = x.data.len();
        let at: Option<Vec<f64>> = x.data.iter().map(T::as_constant).collect();
        let at = at.ok_or_else(|| coded("E013", text!("an unknown among the abscissas of the samples")))?;
        let value_shape = y.shape[1..].to_vec();
        let width: usize = value_shape.iter().product();
        let known: Option<Vec<f64>> = y.data.iter().map(T::as_constant).collect();
        let rows = match &known {
            Some(v) => (0..n).map(|i| v[i * width..(i + 1) * width].to_vec()).collect(),
            None => (0..n).map(|i| (0..n).map(|j| f64::from(i == j)).collect()).collect(),
        };
        let samples = Sampled::new(at, rows).map_err(refused)?;
        // a row of the kernel's answer as a value of the samples
        let value = |row: &[f64]| -> Result<Vec<T>, MathError> {
            if known.is_some() {
                return Ok(row.iter().map(|v| T::constant(*v)).collect());
            }
            (0..width)
                .map(|c| {
                    let used = row.iter().enumerate().filter(|(_, w)| **w != 0.0);
                    sum_of(used.map(|(i, w)| T::constant(*w).mul(&y.data[i * width + c])))
                })
                .collect::<Result<_, Text>>()
                .map_err(|m| coded("E013", m))
        };
        let whole = |def: &str, v: f64| {
            if v >= 0.0 && v.fract() == 0.0 && v < 1e9 {
                Ok(v as usize)
            } else {
                Err(refused(text!("${parameter} = ${value} is not a whole number from 0 on", parameter = def, value = v)))
            }
        };
        if let "TtSampledDerivative" | "TtSampledSmooth" = ttype {
            let (order, local) = if ttype == "TtSampledSmooth" {
                let of = |def: &str| whole(def, self.setting(ops, def, ttype, id)?);
                let (window, degree) = (of("SampledSmoothWindow")?, of("SampledSmoothDegree")?);
                (0, Local { window, degree })
            } else {
                let order = "SampledDerivativeOrder";
                let order = whole(order, self.setting(ops, order, ttype, id)?)?;
                let of = |def: &str| self.param(ops, def)?.map(|v| whole(def, v)).transpose();
                let (window, degree) = (of("SampledDerivativeWindow")?, of("SampledDerivativeDegree")?);
                (order, Local::derivative(order, window, degree, DERIVATIVE_EXTRA_SAMPLES, n))
            };
            let made = samples.local(order, local).map_err(refused)?;
            let mut data = Vec::with_capacity(y.data.len());
            for row in made.y() {
                data.extend(value(row)?);
            }
            return Ok(Tens { shape: y.shape.clone(), data });
        }
        let mode = ops.iter().find_map(|o| match &o.operand {
            Operand::Enum(e) if o.role == "TotEnumValue" => Some(e.as_str()),
            _ => None,
        });
        let how = Interpolation::of(mode.unwrap_or("AfiLinearPath")).ok_or_else(|| {
            refused(text!(
                "the interpolation ${interpolation} is not computed here",
                interpolation = mode.unwrap_or_default()
            ))
        })?;
        // a point that is an unknown moves the result as the cubic it stands on, without remainder
        let place = |p: &T| -> Result<(f64, Option<T>), MathError> {
            let v = p
                .primal()
                .ok_or_else(|| coded("E013", text!("this engine has no value for a point that is an unknown")))?;
            let moves = match p.as_constant() {
                Some(_) => None,
                None => Some(p.sub(&T::constant(v)).map_err(|m| coded("E013", m))?),
            };
            Ok((v, moves))
        };
        // Σ cₖ dᵏ⁺ᶠ / (k + f)!, for the derivatives c₀, c₁, … of the curve at the point
        let series = |v: f64, d: &T, order: usize, first: i32| -> Result<Vec<T>, MathError> {
            let mut sum: Vec<T> = vec![T::constant(0.0); width];
            let mut factorial = 1.0;
            for k in 0..4 {
                let power = k + first;
                factorial *= f64::from(power.max(1));
                let c = samples.evaluate(&[v], order + k as usize, how).map_err(refused)?;
                let step = match power {
                    0 => T::constant(1.0),
                    1 => d.clone(),
                    _ => d.powf(f64::from(power)).map_err(|m| coded("E013", m))?,
                };
                for (s, c) in sum.iter_mut().zip(value(&c[0])?) {
                    let term = c.mul(&step).and_then(|t| t.div(&T::constant(factorial)));
                    *s = term.and_then(|t| s.add(&t)).map_err(|m| coded("E013", m))?;
                }
            }
            Ok(sum)
        };
        if ttype == "TtSampledValue" {
            let order = whole("SampledValueOrder", self.setting(ops, "SampledValueOrder", ttype, id)?)?;
            let p = self.operand(given("TotGrid").ok_or_else(|| missing("TotGrid"))?)?;
            let places = p.data.iter().map(place).collect::<Result<Vec<_>, _>>()?;
            let points: Vec<f64> = places.iter().map(|(v, _)| *v).collect();
            let found = samples.evaluate(&points, order, how).map_err(refused)?;
            let mut data = Vec::with_capacity(found.len() * width);
            for (row, (v, moves)) in found.iter().zip(&places) {
                data.extend(match moves {
                    None => value(row)?,
                    Some(d) => series(*v, d, order, 0)?,
                });
            }
            let shape = p.shape.iter().copied().chain(value_shape).collect();
            return Ok(Tens { shape, data });
        }
        let ends = (samples.x()[0], samples.x()[n - 1]);
        let (a, b) = match (given("TotLowerLimit"), given("TotUpperLimit")) {
            (None, None) => ((ends.0, None), (ends.1, None)),
            (Some(a), Some(b)) => {
                let (a, b) = (self.operand(a)?, self.operand(b)?);
                let (1, 1) = (a.data.len(), b.data.len()) else {
                    return Err(coded("E014", text!("a limit of integration is not a number")));
                };
                (place(&a.data[0])?, place(&b.data[0])?)
            }
            (None, _) => return Err(missing("TotLowerLimit")),
            (_, None) => return Err(missing("TotUpperLimit")),
        };
        let mut data = value(&samples.integrate(a.0, b.0, how).map_err(refused)?)?;
        for (limit, sign) in [(a, -1.0), (b, 1.0)] {
            if let (v, Some(d)) = limit {
                for (s, t) in data.iter_mut().zip(series(v, &d, 0, 1)?) {
                    let term = t.mul(&T::constant(sign)).and_then(|t| s.add(&t));
                    *s = term.map_err(|m| coded("E013", m))?;
                }
            }
        }
        Ok(Tens { shape: value_shape, data })
    }

    fn node(&mut self, id: &str) -> Result<Tens<T>, MathError> {
        let attrs = self
            .view
            .transformation(id)
            .ok_or_else(|| MathError::at(text!("${id} not found", id), id))?;
        let ttype = attrs.get("transformationTypeEnumId").cloned().unwrap_or_default();
        let ops: Vec<OperandRef> = self.view.operands(id).to_vec();
        let left = Self::role(&ops, |r| r.contains("Left")).cloned();
        let right = Self::role(&ops, |r| r.contains("Right")).cloned();
        let single = Self::role(&ops, |r| r == "TotSingle").cloned();
        let need = |o: Option<OperandRef>, what: &str| {
            o.ok_or_else(|| {
                MathError::at(
                    text!(
                        "${operation}: the operand ${role} is missing",
                        operation = ttype,
                        role = what
                    ),
                    id,
                )
            })
        };
        // what the engine's algebra cannot do (a polynomial of degree above 2 for a quadratic solver): `E013`
        let e = |r: Result<Tens<T>, Text>| {
            r.map_err(|m| {
                MathError::coded(
                    "E013",
                    text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @m),
                    id,
                )
            })
        };
        // shapes that do not fit the operation (Language.md 10)
        let shape = |m: Text| {
            MathError::coded(
                "E014",
                text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @m),
                id,
            )
        };
        let binary = |s: &mut Self, f: fn(&T, &T) -> Result<T, Text>| -> Result<Tens<T>, MathError> {
            let a = s.operand(&need(left.clone(), "TotLeft")?)?;
            let b = s.operand(&need(right.clone(), "TotRight")?)?;
            broadcast_fits(&a.shape, &b.shape).map_err(shape)?;
            e(broadcast(&a, &b, f))
        };
        let unary = |s: &mut Self, f: Func| -> Result<Tens<T>, MathError> {
            let a = s.operand(&need(single.clone(), "TotSingle")?)?;
            e(a.map(|x| x.apply(f)))
        };
        if ttype == "TtOpaqueFunction" {
            let content = attrs.get("mathModelDefContentId").cloned().unwrap_or_default();
            let mut args = Vec::new();
            for o in ops.iter().filter(|o| o.role == "TotSingle") {
                let v = self.operand(o)?;
                args.push(v.to_f64().ok_or_else(|| {
                    MathError::coded(
                        "E013",
                        text!(
                            "Transformation ${id} (${operation}): a function implemented by content has no derivative",
                            id,
                            operation = ttype
                        ),
                        id,
                    )
                })?);
            }
            let Some(f) = self.opaque.as_mut() else {
                return Err(MathError::coded(
                    "E013",
                    text!(
                        "Transformation ${id} (${operation}): this engine does not run a function implemented by content",
                        id,
                        operation = ttype
                    ),
                    id,
                ));
            };
            return f(&content, id, &args).map(|t| Tens::from_f64(&t));
        }
        match ttype.as_str() {
            "TtFunctionValue" => self.function_value(id, &need(single, "TotSingle")?, &ops),
            "TtDomainIntegral" | "TtFieldValue" | "TtFieldGradient" | "TtBoundaryNormal" | "TtMeshNodes" | "TtMeshCells" => {
                self.on_mesh(id, &ttype, &ops)
            }
            "TtIntegral" => T::integral(self, id, &ops),
            "TtRangeSum" | "TtRangeProd" => self.range(id, &ttype, &ops),
            "TtRangeMax" | "TtRangeMin" | "TtIntervalMax" | "TtIntervalMin" => self.extremum(id, &ttype, &ops),
            // the identity of the shape of a square matrix (Language.md 2.5)
            "TtMatrixIdentity" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                match a.shape[..] {
                    [n, m] if n == m => {
                        let data = (0..n * n).map(|k| T::constant(if k % (n + 1) == 0 { 1.0 } else { 0.0 })).collect();
                        Ok(Tens { shape: a.shape, data })
                    }
                    _ => Err(shape(text!("a square matrix is needed, not a value of shape ${shape}", shape = format!("{:?}", a.shape)))),
                }
            }
            "TtMatrixDeterminant" | "TtMatrixTrace" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let [n, m] = a.shape[..] else {
                    return Err(shape(text!("a square matrix is needed, not a value of shape ${shape}", shape = format!("{:?}", a.shape))));
                };
                if n != m {
                    return Err(shape(text!("a square matrix is needed, not a value of shape ${shape}", shape = format!("{:?}", a.shape))));
                }
                e(match ttype.as_str() {
                    "TtMatrixTrace" => sum_of((0..n).map(|i| Ok(a.data[i * n + i].clone()))),
                    _ => determinant(a.data, n),
                }
                .map(Tens::scalar))
            }
            "TtVectorCross" => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                if a.shape != [3] || b.shape != [3] {
                    return Err(shape(text!(
                        "two vectors of 3 elements are needed, shapes ${left} and ${right}",
                        left = format!("{:?}", a.shape),
                        right = format!("{:?}", b.shape)
                    )));
                }
                let (a, b) = (&a.data, &b.data);
                let minor = |i: usize, j: usize| a[i].mul(&b[j])?.sub(&a[j].mul(&b[i])?);
                let data: Result<Vec<T>, Text> = [(1, 2), (2, 0), (0, 1)].into_iter().map(|(i, j)| minor(i, j)).collect();
                e(data.map(|data| Tens { shape: vec![3], data }))
            }
            "TtFactorial" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let mut data = Vec::with_capacity(a.data.len());
                for x in &a.data {
                    let Some(n) = x.as_constant() else {
                        return e(Err(text!("the factorial of an unknown")));
                    };
                    // 171! is above the largest number
                    if n.fract() != 0.0 || !(0.0..=170.0).contains(&n) {
                        return Err(shape(text!("the factorial is of a whole number from 0 to 170, not of ${number}", number = n)));
                    }
                    data.push(T::constant((1..=n as u32).map(f64::from).product()));
                }
                Ok(Tens { shape: a.shape, data })
            }
            "TtDerivative" => T::derivative(self, id, &need(single, "TotSingle")?, &Self::variables(&ops)),
            ty if crate::gradient::TYPES.contains(&ty) => self.array_derivative(id, ty, &ops),
            "TtTensorAdd" => binary(self, T::add),
            "TtTensorSub" => binary(self, T::sub),
            "TtTensorMul" => binary(self, T::mul),
            "TtTensorDiv" => binary(self, T::div),
            "TtTensorNeg" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                e(a.map(|x| Ok(x.neg())))
            }
            // `a^b` with an exponent that is not a number: base TotLeft, exponent TotRight (Language.md 8.4)
            "TtTensorPow" if left.is_some() => binary(self, T::pow),
            "TtTensorPow" if let Some(norm) = self.view.squared_norm(id) => {
                let inside = self.view.operands(&norm).iter().find(|o| o.role == "TotSingle").cloned();
                let a = self.operand(&need(inside, "TotSingle")?)?;
                e(sum_of(a.data.iter().map(Elem::squared_modulus)).map(Tens::scalar))
            }
            "TtTensorPow" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let p = self.param(&ops, "PowExponent")?.ok_or_else(|| {
                    MathError::coded(
                        "E010",
                        text!(
                            "Transformation ${id} (TtTensorPow): the parameter PowExponent is missing",
                            id
                        ),
                        id,
                    )
                })?;
                e(a.map(|x| x.powf(p)))
            }
            "TtTensorSqrt" => unary(self, Func::Sqrt),
            "TtTensorExp" => unary(self, Func::Exp),
            "TtTensorLog" => unary(self, Func::Log),
            "TtTensorCos" => unary(self, Func::Cos),
            "TtTensorSin" => unary(self, Func::Sin),
            "TtTensorTanh" => unary(self, Func::Tanh),
            "TtTensorAbs" => unary(self, Func::Abs),
            // M5: the parts of a complex number (Language.md 8.4)
            "TtTensorReal" => unary(self, Func::Real),
            "TtTensorImag" => unary(self, Func::Imag),
            "TtTensorArg" => unary(self, Func::Arg),
            "TtTensorConj" => unary(self, Func::Conj),
            // phase 3, 2-bis a (Language.md 8.4)
            "TtTensorTan" => unary(self, Func::Tan),
            "TtTensorSinh" => unary(self, Func::Sinh),
            "TtTensorCosh" => unary(self, Func::Cosh),
            "TtTensorAcos" => unary(self, Func::Acos),
            "TtTensorAsin" => unary(self, Func::Asin),
            "TtTensorAtan" => unary(self, Func::Atan),
            "TtTensorAcosh" => unary(self, Func::Acosh),
            "TtTensorAsinh" => unary(self, Func::Asinh),
            "TtTensorAtanh" => unary(self, Func::Atanh),
            "TtTensorErf" => unary(self, Func::Erf),
            "TtTensorExpm1" => unary(self, Func::Expm1),
            "TtTensorLog1p" => unary(self, Func::Log1p),
            "TtTensorLog2" => unary(self, Func::Log2),
            "TtTensorLog10" => unary(self, Func::Log10),
            "TtTensorCeil" => unary(self, Func::Ceil),
            "TtTensorFloor" => unary(self, Func::Floor),
            "TtTensorTrunc" => unary(self, Func::Trunc),
            "TtTensorRound" => unary(self, Func::Round),
            "TtTensorSign" => unary(self, Func::Sign),
            "TtTensorReciprocal" => unary(self, Func::Reciprocal),
            "TtTensorRsqrt" => unary(self, Func::Rsqrt),
            "TtTensorClamp" | "TtTensorHardTanh" => {
                let (lo, hi) = if ttype == "TtTensorClamp" {
                    ("ClampLower", "ClampUpper")
                } else {
                    ("HardTanhLower", "HardTanhUpper")
                };
                let bound = |s: &Self, def: &str, none: f64| -> Result<f64, MathError> {
                    Ok(s.param(&ops, def)?.or_else(|| s.view.default_of(def)).unwrap_or(none))
                };
                let f = Func::Clamp(bound(self, lo, f64::NEG_INFINITY)?, bound(self, hi, f64::INFINITY)?);
                unary(self, f)
            }
            "TtTensorElu" | "TtTensorLeakyReLu" => {
                let def = if ttype == "TtTensorElu" {
                    "EluAlpha"
                } else {
                    "LeakyReluNegativeSlope"
                };
                let a = self
                    .param(&ops, def)?
                    .or_else(|| self.view.default_of(def))
                    .ok_or_else(|| {
                        MathError::at(
                            text!(
                                "${operation}: ${parameter} not given and without a default in the seed",
                                operation = ttype.clone(),
                                parameter = def
                            ),
                            id,
                        )
                    })?;
                unary(
                    self,
                    if ttype == "TtTensorElu" {
                        Func::Elu(a)
                    } else {
                        Func::LeakyRelu(a)
                    },
                )
            }
            // Klambauer et al. 2017: the constants of the method, not settings
            "TtTensorSelu" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let scale = T::constant(SELU_SCALE);
                e(a.map(|x| x.apply(Func::Elu(SELU_ALPHA))?.mul(&scale)))
            }
            "TtTensorHardSigmoid" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let (sixth, half) = (T::constant(1.0 / 6.0), T::constant(0.5));
                e(a.map(|x| x.mul(&sixth)?.add(&half)?.apply(Func::Clamp(0.0, 1.0))))
            }
            "TtTensorMish" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                e(a.map(|x| x.mul(&softplus(x)?.apply(Func::Tanh)?)))
            }
            "TtTensorPRelu" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let slopes = self.operand(&need(
                    Self::role(&ops, |r| r.starts_with("TotKernel")).cloned(),
                    "TotKernel",
                )?)?;
                let axis = usize::from(x.shape.len() > 1);
                let channels = x.shape.get(axis).copied().unwrap_or(1);
                let inner: usize = x.shape.iter().skip(axis + 1).product();
                if slopes.data.len() != 1 && slopes.data.len() != channels || slopes.shape.len() > 1 {
                    return Err(shape(text!(
                        "the weight of PReLU has shape ${shape}: one slope, or one for each of the ${count} channels",
                        shape = format!("{:?}", slopes.shape),
                        count = channels
                    )));
                }
                let data = x
                    .data
                    .iter()
                    .enumerate()
                    .map(|(n, v)| {
                        let a = &slopes.data[if slopes.data.len() == 1 { 0 } else { n / inner.max(1) % channels }];
                        if point(v)? > 0.0 { Ok(v.clone()) } else { a.mul(v) }
                    })
                    .collect::<Result<Vec<T>, Text>>();
                Ok(Tens { shape: x.shape.clone(), data: e(data.map(|d| Tens { shape: vec![d.len()], data: d }))?.data })
            }
            "TtTensorSwiGlu" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let Some(&n) = x.shape.last() else {
                    return Err(shape(text!("swiglu cuts the last axis in two: an operand without axes has none")));
                };
                if n % 2 == 1 {
                    return Err(shape(text!("swiglu cuts the last axis in two halves: its length ${length} is odd", length = n)));
                }
                let half = n / 2;
                let data = x
                    .data
                    .chunks(n.max(1))
                    .flat_map(|row| (0..half).map(move |j| (row[j].clone(), row[half + j].clone())))
                    .map(|(a, b)| a.mul(&sigmoid(&a)?)?.mul(&b))
                    .collect::<Result<Vec<T>, Text>>();
                let mut to = x.shape.clone();
                *to.last_mut().unwrap_or(&mut 0) = half;
                Ok(Tens { shape: to, data: e(data.map(|d| Tens { shape: vec![d.len()], data: d }))?.data })
            }
            "TtTensorAtan2" => binary(self, |a, b| a.binary_func(b, Binary::Atan2)),
            "TtTensorFmod" => binary(self, |a, b| a.binary_func(b, Binary::Fmod)),
            "TtTensorRemainder" => binary(self, |a, b| a.binary_func(b, Binary::Remainder)),
            "TtTensorMaximum" => binary(self, |a, b| a.binary_func(b, Binary::Maximum)),
            "TtTensorMinimum" => binary(self, |a, b| a.binary_func(b, Binary::Minimum)),
            // phase 3, 2-bis b: booleans, held as 1 and 0 (Language.md 8.4)
            "TtTensorEq" => binary(self, |a, b| Ok(boolean(decided(a.equals(b))?))),
            "TtTensorNe" => binary(self, |a, b| Ok(boolean(!decided(a.equals(b))?))),
            "TtTensorLt" => binary(self, |a, b| compare(a, b, Cmp::Lt)),
            "TtTensorLe" => binary(self, |a, b| compare(a, b, Cmp::Le)),
            "TtTensorGt" => binary(self, |a, b| compare(a, b, Cmp::Gt)),
            "TtTensorGe" => binary(self, |a, b| compare(a, b, Cmp::Ge)),
            "TtTensorLogicalAnd" => binary(self, |a, b| logic(a, b, Logic::And)),
            "TtTensorLogicalOr" => binary(self, |a, b| logic(a, b, Logic::Or)),
            "TtTensorLogicalXor" => binary(self, |a, b| logic(a, b, Logic::Xor)),
            "TtTensorLogicalNot" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                e(a.map(|x| Ok(boolean(point(x)? == 0.0))))
            }
            "TtTensorBitwiseAnd" | "TtTensorBitwiseOr" | "TtTensorBitwiseXor" => {
                let l = need(left.clone(), "TotLeft")?;
                let on_booleans = self.is_boolean(&l);
                match (ttype.as_str(), on_booleans) {
                    ("TtTensorBitwiseAnd", true) => binary(self, |a, b| logic(a, b, Logic::And)),
                    ("TtTensorBitwiseOr", true) => binary(self, |a, b| logic(a, b, Logic::Or)),
                    (_, true) => binary(self, |a, b| logic(a, b, Logic::Xor)),
                    ("TtTensorBitwiseAnd", false) => binary(self, |a, b| bits(a, b, Logic::And)),
                    ("TtTensorBitwiseOr", false) => binary(self, |a, b| bits(a, b, Logic::Or)),
                    (_, false) => binary(self, |a, b| bits(a, b, Logic::Xor)),
                }
            }
            "TtTensorBitwiseNot" => {
                let o = need(single, "TotSingle")?;
                let on_booleans = self.is_boolean(&o);
                let a = self.operand(&o)?;
                if on_booleans {
                    e(a.map(|x| Ok(boolean(point(x)? == 0.0))))
                } else {
                    e(a.map(|x| Ok(T::constant(!integer(x)? as f64))))
                }
            }
            "TtTensorIsNan" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                e(a.map(|x| Ok(boolean(decided(x.any_part(f64::is_nan))?))))
            }
            "TtTensorIsInf" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                e(a.map(|x| Ok(boolean(decided(x.any_part(f64::is_infinite))?))))
            }
            "TtTensorIndicator" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                e(a.map(|x| Ok(boolean(point(x)? != 0.0))))
            }
            // the side chosen at the point, with its derivative
            "TtTensorWhere" => {
                let c = Self::role(&ops, |r| r == "TotCondition").cloned();
                let c = self.operand(&need(c, "TotCondition")?)?;
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                broadcast_fits(&c.shape, &a.shape).map_err(shape)?;
                broadcast_fits(&a.shape, &b.shape).map_err(shape)?;
                e(broadcast3(&c, &a, &b, |c, a, b| {
                    Ok(if point(c)? != 0.0 { a.clone() } else { b.clone() })
                }))
            }
            "TtTensorSolve" | "TtMatrixInverse" | "TtMatrixPseudoInverse" | "TtMatrixRank" | "TtMatrixCondition" | "TtEigenvalues"
            | "TtEigenvectors" | "TtMatrixExp" => {
                let args = if ttype == "TtTensorSolve" {
                    vec![need(left, "TotLeft")?, need(right, "TotRight")?]
                } else {
                    vec![need(single, "TotSingle")?]
                };
                let Some(linalg) = self.linalg else {
                    return e(Err(text!("this engine does not solve linear systems (MmsmFaer does)")));
                };
                let mut values = Vec::new();
                for a in &args {
                    let v = self.operand(a)?;
                    // a complex operand keeps its imaginary part (Language.md 8.4, Complex numbers)
                    let parts: Option<Vec<num_complex::Complex64>> = v.data.iter().map(Elem::complex).collect();
                    let parts = parts.ok_or_else(|| MathError::at("an operand that is not numeric", id))?;
                    let imaginary = parts.iter().any(|z| z.im != 0.0).then(|| parts.iter().map(|z| z.im).collect());
                    values.push(TensorData { shape: v.shape.clone(), data: parts.iter().map(|z| z.re).collect(), imaginary });
                }
                let pairs = ops.iter().find(|o| ttype == "TtTensorSolve" && o.role == "TotIndex");
                let solved = match pairs {
                    Some(o) => (linalg.sparse)(&self.over_pairs(o, &values[0], &values[1]).map_err(|m| m.at(id))?, &values[1]),
                    None => (linalg.dense)(&ttype, &values, self.param(&ops, "RankTolerance")?),
                };
                match solved {
                    Ok(Solved { value, condition }) => {
                        if let Some(k) = condition {
                            self.view.note_condition(id, k);
                        }
                        Tens::from_data(&value).map_err(shape)
                    }
                    Err((None, m)) => Err(shape(m)),
                    Err((Some(code), m)) => Err(MathError::coded(
                        code,
                        text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @m),
                        id,
                    )),
                }
            }
            "TtMatrixProduct" => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                matmul_fits(&a.shape, &b.shape).map_err(shape)?;
                e(matmul(&a, &b))
            }
            "TtVectorDot" => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                if a.shape != b.shape {
                    return Err(shape(text!(
                        "shapes ${left} and ${right} do not fit",
                        left = format!("{:?}", a.shape),
                        right = format!("{:?}", b.shape)
                    )));
                }
                e(sum_of(a.data.iter().zip(&b.data).map(|(x, y)| x.mul(y))).map(Tens::scalar))
            }
            // x_{premium}: the element of x at a member of its set, by the members of this run (E005)
            // `(a, b, …)`: the elements of the items in order, scalars and vectors (Language.md 8.4)
            "TtTensorConcat" if self.param(&ops, "CatDim")?.is_none() => {
                let mut items = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    let v = self.operand(o)?;
                    if v.shape.len() > 1 {
                        return Err(shape(text!(
                            "an item of shape ${shape} in a tuple: its items are scalars or vectors",
                            shape = format!("{:?}", v.shape)
                        )));
                    }
                    items.extend(v.data);
                }
                Ok(Tens {
                    shape: vec![items.len()],
                    data: items,
                })
            }
            "TtTensorMax" | "TtTensorMin" if ops.iter().filter(|o| o.role == "TotSingle").count() > 1 => {
                let mut items = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    items.extend(self.operand(o)?.data);
                }
                T::extremum(&items, ttype == "TtTensorMax")
                    .map(Tens::scalar)
                    .map_err(|m| MathError::at(m, id))
            }
            // c[a]: the index an expression (Language.md 8.4), 1-based
            "TtTensorElement"
                if ops
                    .iter()
                    .any(|o| o.role == "TotIndex" && !matches!(o.operand, Operand::Enum(_))) =>
            {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let index = ops.iter().find(|o| o.role == "TotIndex").cloned().expect("an index");
                let k = self.operand(&index)?;
                // `A[i, j]`: one index for each axis
                let others: Vec<OperandRef> = ops.iter().filter(|o| o.role == "TotIndex").skip(1).cloned().collect();
                if !others.is_empty() && others.len() + 1 == a.shape.len() && k.data.len() == 1 {
                    let mut place = 0;
                    for (o, n) in std::iter::once(index).chain(others).zip(&a.shape) {
                        let k = self.operand(&o)?;
                        let axis: Vec<T> = (0..*n).map(|i| T::constant(i as f64)).collect();
                        let at = k.data.first().map(|k| T::element(&axis, k)).unwrap_or_else(|| Err(text!("an empty index")));
                        let at = at.map_err(|m| MathError::at(m, id))?.as_constant().unwrap_or(0.0);
                        place = place * n + at as usize;
                    }
                    return Ok(Tens::scalar(a.data[place].clone()));
                }
                if a.shape.len() != 1 || k.data.len() != 1 {
                    return Err(shape(text!(
                        "a vector and one index are needed, shapes ${vector} and ${index}",
                        vector = format!("{:?}", a.shape),
                        index = format!("{:?}", k.shape)
                    )));
                }
                T::element(&a.data, &k.data[0])
                    .map(Tens::scalar)
                    .map_err(|m| MathError::at(m, id))
            }
            "TtTensorElement" => {
                let single = need(single, "TotSingle")?;
                let member = ops
                    .iter()
                    .find_map(|o| match &o.operand {
                        Operand::Enum(m) if o.role == "TotIndex" => Some(m.clone()),
                        _ => None,
                    })
                    .ok_or_else(|| MathError::at("TtTensorElement: the operand TotIndex is missing", id))?;
                let vector = match &single.operand {
                    Operand::Vector(v) | Operand::Tensor(v) | Operand::Matrix(v) => v.clone(),
                    _ => String::new(),
                };
                let k = self.view.member_index(&member, &vector)?;
                let a = self.operand(&single)?;
                if a.shape.len() != 1 || k >= a.data.len() {
                    return Err(shape(text!(
                        "a vector over the set is needed, shape ${shape}",
                        shape = format!("{:?}", a.shape)
                    )));
                }
                Ok(Tens::scalar(a.data[k].clone()))
            }
            "TtMatrixTranspose" | "TtMatrixAdjoint" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let a = transpose(&a).map_err(shape)?;
                if ttype == "TtMatrixAdjoint" { e(a.map(|x| x.apply(Func::Conj))) } else { Ok(a) }
            }
            "TtTensorReshape" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let (entity, record) = [
                    ("moqui.math.Tensor", "resultTensorId"),
                    ("moqui.math.Matrix", "resultMatrixId"),
                    ("moqui.math.Vector", "resultVectorId"),
                ]
                .iter()
                .find_map(|(entity, field)| attrs.get(*field).map(|r| (*entity, r.clone())))
                .ok_or_else(|| shape(text!("the reshape has no declared result to take its shape from")))?;
                let target = self.view.shape(entity, &record)?;
                if target.iter().product::<usize>() != a.data.len() {
                    return Err(shape(text!(
                        "${count} elements do not fill the shape ${shape} of ${record}",
                        count = a.data.len(),
                        shape = format!("{target:?}"),
                        record
                    )));
                }
                Ok(Tens {
                    shape: target,
                    data: a.data,
                })
            }
            // tuple sets (Language.md 8.10): the first axes read at the tuples, or the tuples summed
            "TtTupleSelect" | "TtTupleSum" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let index = need(ops.iter().find(|o| o.role == "TotIndex").cloned(), "TotIndex")?;
                let Operand::Tensor(set) = &index.operand else {
                    return Err(shape(text!("the operand TotIndex is not a tuple set")));
                };
                if !self.view.is_tuples(set) {
                    return Err(shape(text!("the operand TotIndex is not a tuple set")));
                }
                let tuples = self.view.tuple_positions(set)?;
                let mut components = Vec::new();
                for o in &ops {
                    if let Operand::Parameter(p) = &o.operand
                        && self.view.parameter_def(p) == Some("TupleAxis")
                    {
                        components.push(self.view.parameter_value(p)? as usize);
                    }
                }
                let sizes = self.view.shape("moqui.math.Tensor", set)?;
                if components.is_empty() || components.iter().any(|c| *c >= sizes.len()) {
                    return Err(shape(text!(
                        "the components ${components} are not those of tuples of ${count}",
                        components = format!("{components:?}"),
                        count = sizes.len()
                    )));
                }
                let kept: Vec<usize> = components.iter().map(|c| sizes[*c]).collect();
                let (fits, rest) = if ttype == "TtTupleSelect" {
                    (
                        a.shape.starts_with(&kept),
                        a.shape.get(kept.len()..).unwrap_or_default(),
                    )
                } else {
                    (
                        a.shape.first() == Some(&tuples.len()),
                        a.shape.get(1..).unwrap_or_default(),
                    )
                };
                if !fits {
                    return Err(shape(text!(
                        "an operand of shape ${shape} does not fit ${count} tuples over sets of ${sizes} members",
                        shape = format!("{:?}", a.shape),
                        count = tuples.len(),
                        sizes = format!("{sizes:?}")
                    )));
                }
                let block: usize = rest.iter().product();
                let row = |t: &[usize]| components.iter().zip(&kept).fold(0, |li, (c, n)| li * n + t[*c]);
                if ttype == "TtTupleSelect" {
                    let data = tuples
                        .iter()
                        .flat_map(|t| a.data[row(t) * block..(row(t) + 1) * block].iter().cloned())
                        .collect();
                    return Ok(Tens {
                        shape: [&[tuples.len()], rest].concat(),
                        data,
                    });
                }
                let mut terms: Vec<Vec<T>> = vec![Vec::new(); kept.iter().product::<usize>() * block];
                for (n, t) in tuples.iter().enumerate() {
                    for b in 0..block {
                        terms[row(t) * block + b].push(a.data[n * block + b].clone());
                    }
                }
                Ok(Tens {
                    shape: [kept.as_slice(), rest].concat(),
                    data: terms
                        .into_iter()
                        // no tuple: 0
                        .map(|l| sum_of(l.into_iter().map(Ok)))
                        .collect::<Result<_, _>>()
                        .map_err(shape)?,
                })
            }
            "TtTensorPermute" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let mut axes = Vec::new();
                for o in &ops {
                    if let Operand::Parameter(p) = &o.operand
                        && self.view.parameter_def(p) == Some("PermuteAxis")
                    {
                        axes.push(self.view.parameter_value(p)?);
                    }
                }
                permute(&a, &axes).map_err(shape)
            }
            // phase 3, 2-bis d: shape (Language.md 8.4), the parameters held 0-based
            "TtTensorConcat" if self.param(&ops, "CatDim")?.is_some() => {
                let mut items = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    items.push(self.operand(o)?);
                }
                let rank = items.first().map_or(0, |t| t.shape.len());
                let axis = axis_at(self.param(&ops, "CatDim")?.unwrap_or(0.0), rank, "CatDim").map_err(shape)?;
                concat_along(&items, axis).map_err(shape)
            }
            "TtTensorSqueeze" | "TtTensorUnsqueeze" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let mut to = a.shape.clone();
                match (
                    ttype.as_str(),
                    self.param(&ops, "SqueezeDim")?,
                    self.param(&ops, "UnsqueezeDim")?,
                ) {
                    ("TtTensorSqueeze", Some(d), _) => {
                        let axis = axis_at(d, to.len(), "SqueezeDim").map_err(shape)?;
                        if to[axis] == 1 {
                            to.remove(axis);
                        }
                    }
                    ("TtTensorSqueeze", None, _) => to.retain(|n| *n != 1),
                    (_, _, Some(d)) => {
                        let axis = axis_at(d, to.len() + 1, "UnsqueezeDim").map_err(shape)?;
                        to.insert(axis, 1);
                    }
                    _ => return Err(shape(text!("the unsqueeze has no UnsqueezeDim"))),
                }
                Ok(Tens {
                    shape: to,
                    data: a.data,
                })
            }
            "TtTensorExpand" | "TtTensorRepeat" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let def = if ttype == "TtTensorExpand" {
                    "ExpandSize"
                } else {
                    "RepeatCount"
                };
                let given = self.params(&ops, def)?;
                let rank = a.shape.len();
                if given.len() < rank || given.iter().any(|n| n.fract() != 0.0 || *n < -1.0) {
                    return Err(shape(text!(
                        "${parameter} ${values} does not fit an operand of shape ${shape}",
                        parameter = def,
                        values = format!("{given:?}"),
                        shape = format!("{:?}", a.shape)
                    )));
                }
                let lead = given.len() - rank;
                let mut to = Vec::new();
                for (k, n) in given.iter().map(|n| *n as i64).enumerate() {
                    let have = k.checked_sub(lead).map(|j| a.shape[j]);
                    let length = match (ttype.as_str(), have) {
                        ("TtTensorExpand", None) if n >= 0 => n as usize,
                        ("TtTensorExpand", Some(h)) if n == -1 || n as usize == h => h,
                        ("TtTensorExpand", Some(1)) if n >= 0 => n as usize,
                        ("TtTensorRepeat", h) if n >= 0 => h.unwrap_or(1) * n as usize,
                        _ => {
                            return Err(shape(text!(
                                "${parameter} ${values} does not fit an operand of shape ${shape}",
                                parameter = def,
                                values = format!("{given:?}"),
                                shape = format!("{:?}", a.shape)
                            )));
                        }
                    };
                    to.push(length);
                }
                let from = a.shape.clone();
                Ok(remap(
                    &a,
                    to,
                    |out| Some(out[lead..].iter().zip(&from).map(|(i, n)| i % n).collect()),
                    || T::constant(0.0),
                ))
            }
            "TtTensorStack" => {
                let mut parts = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    parts.push(self.operand(o)?);
                }
                let Some(first) = parts.first() else {
                    return Err(shape(text!("stack of no operand")));
                };
                let rank = first.shape.len();
                let d = self.setting(&ops, "StackDim", &ttype, id)?;
                let axis = axis_at(d, rank + 1, "StackDim").map_err(shape)?;
                if let Some(p) = parts.iter().find(|p| p.shape != first.shape) {
                    return Err(shape(text!(
                        "stack of shapes ${a} and ${b}: the operands have one shape",
                        a = format!("{:?}", first.shape),
                        b = format!("{:?}", p.shape)
                    )));
                }
                let outer: usize = first.shape[..axis].iter().product();
                let inner: usize = first.shape[axis..].iter().product();
                let mut data = Vec::with_capacity(outer * inner * parts.len());
                for o in 0..outer {
                    for p in &parts {
                        data.extend_from_slice(&p.data[o * inner..(o + 1) * inner]);
                    }
                }
                let mut to = first.shape.clone();
                to.insert(axis, parts.len());
                Ok(Tens { shape: to, data })
            }
            "TtTensorFull" => {
                let c = self.operand(&need(single, "TotSingle")?)?;
                let [c] = c.data.as_slice() else {
                    return Err(shape(text!("full fills with one number, not ${count}", count = c.data.len())));
                };
                let to: Vec<usize> = self.params(&ops, "FullShape")?.iter().map(|n| n.max(0.0) as usize).collect();
                let count = to.iter().product();
                Ok(Tens { shape: to, data: vec![c.clone(); count] })
            }
            "TtTensorArange" => {
                let start = self.setting(&ops, "ArangeStart", &ttype, id)?;
                let end = self.setting(&ops, "ArangeEnd", &ttype, id)?;
                let step = self.setting(&ops, "ArangeStep", &ttype, id)?;
                let count = ((end - start) / step).ceil();
                if step == 0.0 || !count.is_finite() || count < 1.0 {
                    return Err(shape(text!("arange from ${start} to ${end} with step ${step} has no number", start, end, step)));
                }
                let data = (0..count as usize).map(|k| T::constant(start + k as f64 * step)).collect();
                Ok(Tens { shape: vec![count as usize], data })
            }
            "TtTensorMeshgrid" => {
                let mut vectors = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    vectors.push(self.operand(o)?);
                }
                let output = self.setting(&ops, "MeshgridOutput", &ttype, id)? as usize;
                let xy = ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "MgiXy"));
                let Some(x) = vectors.get(output) else {
                    return Err(shape(text!("meshgrid of ${count} vectors has no grid ${output}", count = vectors.len(), output = output + 1)));
                };
                if let Some(v) = vectors.iter().find(|v| v.shape.len() != 1) {
                    return Err(shape(text!("meshgrid takes vectors, not shape ${shape}", shape = format!("{:?}", v.shape))));
                }
                // the axis each vector stands along: its own, the first two swapped by "xy"
                let along = |k: usize| match (xy && vectors.len() >= 2, k) {
                    (true, 0) => 1,
                    (true, 1) => 0,
                    _ => k,
                };
                let mut to = vec![0; vectors.len()];
                for (k, v) in vectors.iter().enumerate() {
                    to[along(k)] = v.data.len();
                }
                let axis = along(output);
                let inner: usize = to[axis + 1..].iter().product();
                let count: usize = to.iter().product();
                let data = (0..count).map(|n| x.data[(n / inner.max(1)) % to[axis].max(1)].clone()).collect();
                Ok(Tens { shape: to, data })
            }
            "TtTensorToDtype" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let typed = ops.iter().find(|o| matches!(&o.operand, Operand::Enum(e) if e.starts_with("Tdt"))).cloned();
                let Operand::Enum(dtype) = need(typed, "TotEnumValue")?.operand else { unreachable!() };
                let data = a
                    .data
                    .iter()
                    .map(|v| {
                        let p = v.primal().unwrap_or(f64::NAN);
                        match to_dtype(p, &dtype) {
                            Some(DtypeValue::Floating(r)) => v.add(&T::constant(r - p)),
                            Some(DtypeValue::Whole(r)) => Ok(T::constant(r)),
                            None => Err(text!("${value} is not a value of ${dtype}", value = p, dtype = dtype.trim_start_matches("Tdt"))),
                        }
                    })
                    .collect::<Result<Vec<T>, Text>>()
                    .map_err(|e| MathError::coded("E014", e, id))?;
                Ok(Tens { shape: a.shape.clone(), data })
            }
            "TtTensorRoll" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let shifts = self.params(&ops, "RollShift")?;
                let dims = self.params(&ops, "RollDim")?;
                let roll = |n: usize, s: f64| if n == 0 { 0 } else { (s as i64).rem_euclid(n as i64) as usize };
                if dims.is_empty() {
                    let [s] = shifts.as_slice() else {
                        return Err(shape(text!("roll without dims takes one shift, not ${count}", count = shifts.len())));
                    };
                    let n = a.data.len();
                    let k = roll(n, *s);
                    let data = (0..n).map(|i| a.data[(i + n - k) % n.max(1)].clone()).collect();
                    return Ok(Tens { shape: a.shape.clone(), data });
                }
                if dims.len() != shifts.len() {
                    return Err(shape(text!(
                        "roll takes one shift for each axis: ${shifts} shifts and ${dims} axes",
                        shifts = shifts.len(),
                        dims = dims.len()
                    )));
                }
                let mut by = vec![0usize; a.shape.len()];
                for (d, s) in dims.iter().zip(&shifts) {
                    let axis = axis_at(*d, a.shape.len(), "RollDim").map_err(shape)?;
                    by[axis] = (by[axis] + roll(a.shape[axis], *s)) % a.shape[axis].max(1);
                }
                let from = a.shape.clone();
                Ok(remap(
                    &a,
                    from.clone(),
                    |out| Some(out.iter().zip(&from).zip(&by).map(|((i, n), k)| (i + n - k) % n).collect()),
                    || T::constant(0.0),
                ))
            }
            "TtTensorOneHot" => {
                let y_ref = need(single, "TotSingle")?;
                let first = if self.view.is_boolean(&y_ref.operand) { 0.0 } else { 1.0 };
                let y = self.operand(&y_ref)?;
                let classes = self.setting(&ops, "OneHotClasses", &ttype, id)?;
                if classes.fract() != 0.0 || classes < 1.0 {
                    return Err(shape(text!("one_hot of ${classes} classes: a whole number from 1", classes)));
                }
                let c = classes as usize;
                let mut data = Vec::with_capacity(y.data.len() * c);
                for v in &y.data {
                    let k = v.primal();
                    let at = match k {
                        Some(k) if k.fract() == 0.0 && k >= first && k < first + classes => (k - first) as usize,
                        other => {
                            return Err(MathError::coded(
                                "E019",
                                text!(
                                    "Transformation ${id} (TtTensorOneHot): ${bad} is not a class, from ${first} to ${last}",
                                    id,
                                    bad = other.map_or_else(|| "a value of an unknown".to_string(), |k| k.to_string()),
                                    first = first,
                                    last = first + classes - 1.0
                                ),
                                id,
                            ));
                        }
                    };
                    data.extend((0..c).map(|j| T::constant(f64::from(j == at))));
                }
                let mut to = y.shape.clone();
                to.push(c);
                Ok(Tens { shape: to, data })
            }
            "TtTensorFlip" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let mut flipped = vec![false; a.shape.len()];
                for d in self.params(&ops, "FlipDim")? {
                    flipped[axis_at(d, a.shape.len(), "FlipDim").map_err(shape)?] = true;
                }
                let from = a.shape.clone();
                Ok(remap(
                    &a,
                    from.clone(),
                    |out| {
                        Some(
                            out.iter()
                                .zip(&from)
                                .zip(&flipped)
                                .map(|((i, n), f)| if *f { n - 1 - i } else { *i })
                                .collect(),
                        )
                    },
                    || T::constant(0.0),
                ))
            }
            "TtTensorPad" | "TtTensorReflectionPad" | "TtTensorReplicationPad" | "TtTensorCircularPad" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let widths = self.params(&ops, "PadWidth")?;
                let rank = a.shape.len();
                let value = match ttype.as_str() {
                    "TtTensorPad" => self.setting(&ops, "PadValue", &ttype, id)?,
                    _ => 0.0,
                };
                let wrong = || {
                    shape(text!(
                        "PadWidth ${widths} does not fit ${operation} of an operand of shape ${shape}",
                        widths = format!("{widths:?}"),
                        operation = ttype.clone(),
                        shape = format!("{:?}", a.shape)
                    ))
                };
                if widths.is_empty() || widths.len() % 2 == 1 || widths.len() / 2 > rank {
                    return Err(wrong());
                }
                // before and after each axis, the first pair for the last axis
                let mut pads = vec![(0i64, 0i64); rank];
                for (k, pair) in widths.chunks(2).enumerate() {
                    pads[rank - 1 - k] = (pair[0] as i64, pair[1] as i64);
                }
                let mut to = Vec::new();
                for (n, (l, r)) in a.shape.iter().map(|n| *n as i64).zip(&pads) {
                    let fits = match ttype.as_str() {
                        "TtTensorPad" => n + l + r >= 0,
                        "TtTensorReflectionPad" => *l >= 0 && *r >= 0 && *l < n && *r < n,
                        "TtTensorCircularPad" => *l >= 0 && *r >= 0 && *l <= n && *r <= n,
                        _ => *l >= 0 && *r >= 0 && n > 0,
                    };
                    if !fits {
                        return Err(wrong());
                    }
                    to.push((n + l + r) as usize);
                }
                let from = a.shape.clone();
                let mode = ttype.clone();
                Ok(remap(
                    &a,
                    to,
                    |out| {
                        out.iter()
                            .zip(&from)
                            .zip(&pads)
                            .map(|((i, n), (l, _))| {
                                let (i, n) = (*i as i64 - l, *n as i64);
                                let at = match mode.as_str() {
                                    _ if (0..n).contains(&i) => i,
                                    "TtTensorReflectionPad" if i < 0 => -i,
                                    "TtTensorReflectionPad" => 2 * (n - 1) - i,
                                    "TtTensorReplicationPad" => i.clamp(0, n - 1),
                                    "TtTensorCircularPad" => i.rem_euclid(n),
                                    _ => return None,
                                };
                                Some(at as usize)
                            })
                            .collect()
                    },
                    || T::constant(value),
                ))
            }
            // phase 3, 2-bis d: indexing (Language.md 8.4), the positions 1-based in the tensors of indices
            "TtTensorGather"
            | "TtTensorIndexSelect"
            | "TtTensorScatter"
            | "TtTensorScatterAdd"
            | "TtTensorScatterReduce"
            | "TtTensorIndexAdd"
            | "TtTensorIndexCopy"
            | "TtTensorIndexFill" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let index = self.operand(&need(ops.iter().find(|o| o.role == "TotIndex").cloned(), "TotIndex")?)?;
                let def = match ttype.as_str() {
                    "TtTensorGather" => "GatherDim",
                    "TtTensorScatter" | "TtTensorScatterAdd" | "TtTensorScatterReduce" => "ScatterDim",
                    _ => "IndexDim",
                };
                let d = self
                    .param(&ops, def)?
                    .ok_or_else(|| shape(text!("the ${parameter} is missing", parameter = def)))?;
                let axis = axis_at(d, a.shape.len(), def).map_err(shape)?;
                let pos = positions(&index, a.shape[axis]).map_err(shape)?;
                let source = match ops.iter().find(|o| o.role == "TotSource").cloned() {
                    Some(o) => Some(self.operand(&o)?),
                    None => None,
                };
                let wrong = |what: &str| {
                    shape(text!(
                        "the ${what} of shape ${given} does not fit an operand of shape ${shape} along axis ${axis}",
                        what,
                        given = format!("{:?}", index.shape),
                        shape = format!("{:?}", a.shape),
                        axis = axis + 1
                    ))
                };
                match ttype.as_str() {
                    // the elements along the axis, of the shape of the index, as torch.gather
                    "TtTensorGather" => {
                        let fits = index.shape.len() == a.shape.len()
                            && index
                                .shape
                                .iter()
                                .zip(&a.shape)
                                .enumerate()
                                .all(|(k, (i, n))| k == axis || i <= n);
                        if !fits {
                            return Err(wrong("index"));
                        }
                        let data = (0..index.data.len())
                            .map(|n| {
                                let mut at = unravel(n, &index.shape);
                                at[axis] = pos[n];
                                a.data[ravel(&at, &a.shape)].clone()
                            })
                            .collect();
                        Ok(Tens {
                            shape: index.shape.clone(),
                            data,
                        })
                    }
                    "TtTensorIndexSelect" => {
                        if index.shape.len() > 1 {
                            return Err(wrong("index"));
                        }
                        let mut to = a.shape.clone();
                        to[axis] = pos.len();
                        Ok(remap(
                            &a,
                            to,
                            |out| {
                                let mut at = out.to_vec();
                                at[axis] = pos[out[axis]];
                                Some(at)
                            },
                            || T::constant(0.0),
                        ))
                    }
                    "TtTensorIndexFill" => {
                        let c = T::constant(self.param(&ops, "IndexFillValue")?.unwrap_or(0.0));
                        let mut out = a.clone();
                        for (n, x) in out.data.iter_mut().enumerate() {
                            if pos.contains(&unravel(n, &a.shape)[axis]) {
                                *x = c.clone();
                            }
                        }
                        Ok(out)
                    }
                    // the slice j of the source added to (written in) the slice of position j
                    "TtTensorIndexAdd" | "TtTensorIndexCopy" => {
                        let s = source.ok_or_else(|| shape(text!("the source is missing")))?;
                        let mut want = a.shape.clone();
                        want[axis] = pos.len();
                        if index.shape.len() > 1 || s.shape != want {
                            return Err(wrong("source"));
                        }
                        let mut out = a.clone();
                        for (n, v) in s.data.iter().enumerate() {
                            let mut at = unravel(n, &s.shape);
                            at[axis] = pos[at[axis]];
                            let t = ravel(&at, &a.shape);
                            out.data[t] = if ttype == "TtTensorIndexAdd" {
                                out.data[t].add(v).map_err(shape)?
                            } else {
                                v.clone()
                            };
                        }
                        Ok(out)
                    }
                    // scatter, scatter_add, scatter_reduce: the element n of the source goes to the place of
                    // index n with its position on the axis
                    _ => {
                        let fits = |t: &[usize]| {
                            t.len() == index.shape.len() && index.shape.iter().zip(t).all(|(i, n)| i <= n)
                        };
                        let mut within = a.shape.clone();
                        within[axis] = usize::MAX;
                        if !fits(&within) || source.as_ref().is_some_and(|s| !fits(&s.shape)) {
                            return Err(wrong("index"));
                        }
                        let value = self.param(&ops, "ScatterValue")?;
                        let mut out = a.clone();
                        let kind = ops.iter().find_map(|o| match &o.operand {
                            Operand::Enum(k) if o.role == "TotEnumValue" => Some(k.clone()),
                            _ => None,
                        });
                        let include = ttype != "TtTensorScatterReduce"
                            || self.setting(&ops, "ScatterIncludeSelf", &ttype, id)? != 0.0;
                        let mut groups: BTreeMap<usize, Vec<T>> = BTreeMap::new();
                        for (n, p) in pos.iter().enumerate() {
                            let mut at = unravel(n, &index.shape);
                            let v = match (&source, value) {
                                (Some(s), _) => s.data[ravel(&at, &s.shape)].clone(),
                                (None, Some(c)) => T::constant(c),
                                (None, None) => return Err(shape(text!("the source is missing"))),
                            };
                            at[axis] = *p;
                            let t = ravel(&at, &a.shape);
                            match ttype.as_str() {
                                "TtTensorScatter" => out.data[t] = v,
                                "TtTensorScatterAdd" => out.data[t] = out.data[t].add(&v).map_err(shape)?,
                                _ => groups
                                    .entry(t)
                                    .or_insert_with(|| if include { vec![a.data[t].clone()] } else { Vec::new() })
                                    .push(v),
                            }
                        }
                        for (t, items) in groups {
                            let n = T::constant(items.len() as f64);
                            out.data[t] = match kind.as_deref() {
                                Some("SrkSum") => sum_of(items.into_iter().map(Ok)),
                                Some("SrkMean") => sum_of(items.into_iter().map(Ok)).and_then(|s| s.div(&n)),
                                Some("SrkProd") => items.iter().skip(1).try_fold(items[0].clone(), |acc, x| acc.mul(x)),
                                Some("SrkAmax") => pick(&items, true),
                                Some("SrkAmin") => pick(&items, false),
                                other => Err(text!("reduce ${kind} is not known", kind = format!("{other:?}"))),
                            }
                            .map_err(shape)?;
                        }
                        Ok(out)
                    }
                }
            }
            // V written (added) at the positions (I₁, …, Iₙ) of the first n axes, broadcast together
            "TtTensorIndexPut" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let mut indices = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotIndex") {
                    indices.push(self.operand(o)?);
                }
                let v = self.operand(&need(ops.iter().find(|o| o.role == "TotSource").cloned(), "TotSource")?)?;
                if indices.is_empty() || indices.len() > a.shape.len() {
                    return Err(shape(text!(
                        "${count} index tensors for an operand of rank ${rank}",
                        count = indices.len(),
                        rank = a.shape.len()
                    )));
                }
                let pos = indices
                    .iter()
                    .enumerate()
                    .map(|(k, t)| positions(t, a.shape[k]))
                    .collect::<Result<Vec<_>, Text>>()
                    .map_err(shape)?;
                let shapes: Vec<&[usize]> = indices.iter().map(|t| t.shape.as_slice()).collect();
                let b = broadcast_all(&shapes).map_err(shape)?;
                let trailing = a.shape[indices.len()..].to_vec();
                let full = [b.clone(), trailing.clone()].concat();
                if broadcast_all(&[&full, &v.shape]).map_err(shape)? != full {
                    return Err(shape(text!(
                        "values of shape ${given} do not broadcast to ${shape}",
                        given = format!("{:?}", v.shape),
                        shape = format!("{full:?}")
                    )));
                }
                let add = self.setting(&ops, "IndexPutAccumulate", &ttype, id)? != 0.0;
                let mut out = a.clone();
                for n in 0..full.iter().product::<usize>() {
                    let at = unravel(n, &full);
                    let (lead, rest) = at.split_at(b.len());
                    let mut target: Vec<usize> = pos
                        .iter()
                        .zip(&indices)
                        .map(|(p, t)| p[ravel(&broadcast_at(lead, &t.shape), &t.shape)])
                        .collect();
                    target.extend_from_slice(rest);
                    let t = ravel(&target, &a.shape);
                    let x = v.data[ravel(&broadcast_at(&at, &v.shape), &v.shape)].clone();
                    out.data[t] = if add { out.data[t].add(&x).map_err(shape)? } else { x };
                }
                Ok(out)
            }
            "TtTensorSelectScatter" | "TtTensorSliceScatter" | "TtTensorDiagonalScatter" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let s = self.operand(&need(ops.iter().find(|o| o.role == "TotSource").cloned(), "TotSource")?)?;
                let rank = a.shape.len();
                // the place in `a` of each element of the source
                let (want, place): (Vec<usize>, Box<dyn Fn(&[usize]) -> Vec<usize>>) = match ttype.as_str() {
                    "TtTensorSelectScatter" => {
                        let d = self.setting(&ops, "SelectDim", &ttype, id)?;
                        let axis = axis_at(d, rank, "SelectDim").map_err(shape)?;
                        let p = self.setting(&ops, "SelectIndex", &ttype, id)? as usize;
                        if p >= a.shape[axis] {
                            return Err(shape(text!(
                                "position ${position} is outside axis ${axis}",
                                position = p + 1,
                                axis = axis + 1
                            )));
                        }
                        let mut want = a.shape.clone();
                        want.remove(axis);
                        (
                            want,
                            Box::new(move |i: &[usize]| {
                                let mut at = i.to_vec();
                                at.insert(axis, p);
                                at
                            }),
                        )
                    }
                    "TtTensorSliceScatter" => {
                        let d = self.setting(&ops, "SliceDim", &ttype, id)?;
                        let axis = axis_at(d, rank, "SliceDim").map_err(shape)?;
                        let start = self.setting(&ops, "SliceStart", &ttype, id)? as usize;
                        let end = self.param(&ops, "SliceEnd")?.map_or(a.shape[axis], |e| e as usize);
                        let step = self.setting(&ops, "SliceStep", &ttype, id)?.max(1.0) as usize;
                        if start >= end || end > a.shape[axis] {
                            return Err(shape(text!(
                                "the range ${start} to ${end} is outside axis ${axis}, of length ${length}",
                                start = start + 1,
                                end,
                                axis = axis + 1,
                                length = a.shape[axis]
                            )));
                        }
                        let mut want = a.shape.clone();
                        want[axis] = (end - start).div_ceil(step);
                        (
                            want,
                            Box::new(move |i: &[usize]| {
                                let mut at = i.to_vec();
                                at[axis] = start + i[axis] * step;
                                at
                            }),
                        )
                    }
                    _ => {
                        let o = self.setting(&ops, "DiagonalOffset", &ttype, id)? as i64;
                        let d1 = axis_at(self.setting(&ops, "DiagonalDim1", &ttype, id)?, rank, "DiagonalDim1")
                            .map_err(shape)?;
                        let d2 = axis_at(self.setting(&ops, "DiagonalDim2", &ttype, id)?, rank, "DiagonalDim2")
                            .map_err(shape)?;
                        if d1 == d2 {
                            return Err(shape(text!(
                                "the two axes of a diagonal are one, ${axis}",
                                axis = d1 + 1
                            )));
                        }
                        let (n1, n2) = (a.shape[d1] as i64, a.shape[d2] as i64);
                        let length = if o >= 0 { n1.min(n2 - o) } else { (n1 + o).min(n2) }.max(0) as usize;
                        let mut want: Vec<usize> = a
                            .shape
                            .iter()
                            .enumerate()
                            .filter(|(k, _)| *k != d1 && *k != d2)
                            .map(|(_, n)| *n)
                            .collect();
                        want.push(length);
                        (
                            want,
                            Box::new(move |i: &[usize]| {
                                let (rest, k) = i.split_at(i.len() - 1);
                                let k = k[0] as i64;
                                let mut rest = rest.iter();
                                (0..rank)
                                    .map(|axis| match axis {
                                        _ if axis == d1 => (k + (-o).max(0)) as usize,
                                        _ if axis == d2 => (k + o.max(0)) as usize,
                                        _ => *rest.next().unwrap_or(&0),
                                    })
                                    .collect()
                            }),
                        )
                    }
                };
                if s.shape != want {
                    return Err(shape(text!(
                        "a source of shape ${given} where ${wanted} goes",
                        given = format!("{:?}", s.shape),
                        wanted = format!("{want:?}")
                    )));
                }
                let mut out = a.clone();
                for (n, v) in s.data.iter().enumerate() {
                    let t = ravel(&place(&unravel(n, &s.shape)), &a.shape);
                    out.data[t] = v.clone();
                }
                Ok(out)
            }
            // phase 3, 2-bis e: convolution and pooling over the last k axes, a batch axis added when there is none
            _ if spatial_family(&ttype).is_some() => {
                let (family, k) = spatial_family(&ttype).unwrap_or(("", 0));
                let x = self.operand(&need(single, "TotSingle")?)?;
                let rank = x.shape.len();
                if rank != k + 1 && rank != k + 2 {
                    return Err(shape(text!(
                        "`${operation}` takes an operand with ${k} spatial axes after its channels, and a batch axis before them or none: ${a} or ${b} axes, not ${rank}",
                        operation = ttype,
                        k,
                        a = k + 1,
                        b = k + 2,
                        rank
                    )));
                }
                let batched = rank == k + 2;
                let mut xs = x.shape.clone();
                if !batched {
                    xs.insert(0, 1);
                }
                let (n, c, lengths) = (xs[0], xs[1], xs[2..].to_vec());
                let per_axis = |this: &Self,
                                def: &str,
                                default: Option<usize>|
                 -> Result<Option<Vec<usize>>, MathError> {
                    let v = this.params(&ops, def)?;
                    match v.len() {
                        0 => Ok(default.map(|d| vec![d; k])),
                        1 => Ok(Some(vec![v[0] as usize; k])),
                        m if m == k => Ok(Some(v.iter().map(|x| *x as usize).collect())),
                        m => Err(shape(text!(
                            "`${parameter}` of `${operation}` takes one value or ${k}, one per spatial axis, not ${count}",
                            parameter = def,
                            operation = ttype,
                            k,
                            count = m
                        ))),
                    }
                };
                let lengths_of = |kernel: &[usize],
                                  stride: &[usize],
                                  padding: &[usize],
                                  dilation: &[usize],
                                  ceil: bool| {
                    (0..k)
                        .map(|j| {
                            window_length(lengths[j], kernel[j], stride[j], padding[j], dilation[j], ceil).ok_or_else(|| {
                                shape(text!(
                                    "`${operation}`: the window does not fit axis ${axis}, of length ${length} with padding ${padding}",
                                    operation = ttype,
                                    axis = rank - k + j + 1,
                                    length = lengths[j],
                                    padding = padding[j]
                                ))
                            })
                        })
                        .collect::<Result<Vec<usize>, MathError>>()
                };
                let at = |n: usize, c: usize, place: &[i64]| -> Option<usize> {
                    let mut i = vec![n, c];
                    for (j, p) in place.iter().enumerate() {
                        if *p < 0 || *p as usize >= lengths[j] {
                            return None;
                        }
                        i.push(*p as usize);
                    }
                    Some(ravel(&i, &xs))
                };
                let (channels, outs, data): (usize, Vec<usize>, Vec<T>) = match family {
                    "TtConv" => {
                        let w = self.operand(&need(
                            ops.iter().find(|o| o.role.starts_with("TotKernel")).cloned(),
                            "TotKernel",
                        )?)?;
                        let b = match ops.iter().find(|o| o.role.starts_with("TotBias")).cloned() {
                            Some(o) => Some(self.operand(&o)?),
                            None => None,
                        };
                        let groups = self.setting(&ops, "ConvGroups", &ttype, id)?.max(1.0) as usize;
                        if w.shape.len() != k + 2 {
                            return Err(shape(text!(
                                "`${operation}`: the kernel has ${rank} axes, not ${want} (kernels × channels × ${k} spatial)",
                                operation = ttype,
                                rank = w.shape.len(),
                                want = k + 2,
                                k
                            )));
                        }
                        let (count, inputs) = (w.shape[0], w.shape[1]);
                        if count % groups != 0 {
                            return Err(shape(text!(
                                "`${operation}`: `groups = ${groups}` does not divide the ${count} kernels",
                                operation = ttype,
                                groups,
                                count
                            )));
                        }
                        if inputs * groups != c {
                            return Err(shape(text!(
                                "`${operation}`: the kernel takes ${need} input channels with `groups = ${groups}`, the operand has ${channels}",
                                operation = ttype,
                                need = inputs * groups,
                                groups,
                                channels = c
                            )));
                        }
                        if let Some(b) = &b
                            && b.shape != [count]
                        {
                            return Err(shape(text!(
                                "`${operation}`: the bias has shape ${shape}, not one value per kernel (${count})",
                                operation = ttype,
                                shape = format!("{:?}", b.shape),
                                count
                            )));
                        }
                        let kernel = w.shape[2..].to_vec();
                        let stride = per_axis(self, "ConvStride", Some(1))?.unwrap_or_default();
                        let padding = per_axis(self, "ConvPadding", Some(0))?.unwrap_or_default();
                        let dilation = per_axis(self, "ConvDilation", Some(1))?.unwrap_or_default();
                        let outs = lengths_of(&kernel, &stride, &padding, &dilation, false)?;
                        let out_shape = [vec![n, count], outs.clone()].concat();
                        let taps = [vec![inputs], kernel.clone()].concat();
                        let per_group = count / groups;
                        let mut data = Vec::with_capacity(out_shape.iter().product());
                        for m in 0..out_shape.iter().product::<usize>() {
                            let o = unravel(m, &out_shape);
                            let (b_, co) = (o[0], o[1]);
                            let mut acc = b.as_ref().map_or(T::constant(0.0), |b| b.data[co].clone());
                            for t in 0..taps.iter().product::<usize>() {
                                let tap = unravel(t, &taps);
                                let ci = (co / per_group) * inputs + tap[0];
                                let place: Vec<i64> = (0..k)
                                    .map(|j| {
                                        (o[2 + j] * stride[j] + tap[1 + j] * dilation[j]) as i64 - padding[j] as i64
                                    })
                                    .collect();
                                if let Some(i) = at(b_, ci, &place) {
                                    let wi = ravel(&[vec![co], tap.clone()].concat(), &w.shape);
                                    acc = acc.add(&x.data[i].mul(&w.data[wi]).map_err(shape)?).map_err(shape)?;
                                }
                            }
                            data.push(acc);
                        }
                        (count, outs, data)
                    }
                    "TtConvTranspose" => {
                        let w = self.operand(&need(
                            ops.iter().find(|o| o.role.starts_with("TotKernel")).cloned(),
                            "TotKernel",
                        )?)?;
                        let b = match ops.iter().find(|o| o.role.starts_with("TotBias")).cloned() {
                            Some(o) => Some(self.operand(&o)?),
                            None => None,
                        };
                        let groups = self.setting(&ops, "ConvGroups", &ttype, id)?.max(1.0) as usize;
                        if w.shape.len() != k + 2 || w.shape[0] != c || c % groups != 0 {
                            return Err(shape(text!(
                                "`${operation}`: kernels of shape ${kernels} for ${channels} input channels in ${groups} groups",
                                operation = ttype,
                                kernels = format!("{:?}", w.shape),
                                channels = c,
                                groups
                            )));
                        }
                        let (inputs, per_group) = (c / groups, w.shape[1]);
                        let count = per_group * groups;
                        if let Some(b) = &b
                            && b.shape != [count]
                        {
                            return Err(shape(text!(
                                "`${operation}`: the bias has shape ${shape}, not one value per kernel (${count})",
                                operation = ttype,
                                shape = format!("{:?}", b.shape),
                                count
                            )));
                        }
                        let kernel = w.shape[2..].to_vec();
                        let stride = per_axis(self, "ConvStride", Some(1))?.unwrap_or_default();
                        let padding = per_axis(self, "ConvPadding", Some(0))?.unwrap_or_default();
                        let extra = per_axis(self, "ConvOutputPadding", Some(0))?.unwrap_or_default();
                        let dilation = per_axis(self, "ConvDilation", Some(1))?.unwrap_or_default();
                        let mut outs = Vec::with_capacity(k);
                        for j in 0..k {
                            let o = (lengths[j] as i64 - 1) * stride[j] as i64 - 2 * padding[j] as i64
                                + (dilation[j] * (kernel[j].max(1) - 1)) as i64
                                + extra[j] as i64
                                + 1;
                            if o < 1 || (extra[j] >= stride[j] && extra[j] >= dilation[j]) {
                                return Err(shape(text!(
                                    "`${operation}`: axis ${axis} of length ${length} gives no output with these settings",
                                    operation = ttype,
                                    axis = rank - k + j + 1,
                                    length = lengths[j]
                                )));
                            }
                            outs.push(o as usize);
                        }
                        let out_shape = [vec![n, count], outs.clone()].concat();
                        let taps: usize = kernel.iter().product();
                        let mut data = Vec::with_capacity(out_shape.iter().product());
                        for m in 0..out_shape.iter().product::<usize>() {
                            let o = unravel(m, &out_shape);
                            let (b_, co) = (o[0], o[1]);
                            let (group, within) = (co / per_group, co % per_group);
                            let mut acc = b.as_ref().map_or(T::constant(0.0), |b| b.data[co].clone());
                            for t in 0..taps {
                                let tap = unravel(t, &kernel);
                                // the input element whose kernel reaches this output with this tap: o = i s − p + tap d
                                let place: Option<Vec<i64>> = (0..k)
                                    .map(|j| {
                                        let reach = o[2 + j] as i64 + padding[j] as i64 - (tap[j] * dilation[j]) as i64;
                                        (reach % stride[j] as i64 == 0).then(|| reach / stride[j] as i64)
                                    })
                                    .collect();
                                let Some(place) = place else { continue };
                                for ci in group * inputs..(group + 1) * inputs {
                                    if let Some(i) = at(b_, ci, &place) {
                                        let wi = ravel(&[vec![ci, within], tap.clone()].concat(), &w.shape);
                                        acc = acc.add(&x.data[i].mul(&w.data[wi]).map_err(shape)?).map_err(shape)?;
                                    }
                                }
                            }
                            data.push(acc);
                        }
                        (count, outs, data)
                    }
                    "TtMaxPool" | "TtAvgPool" => {
                        let kernel = per_axis(self, "PoolKernelSize", None)?.ok_or_else(|| {
                            shape(text!(
                                "`${operation}` needs `${parameter}`, as `${example}`",
                                operation = ttype,
                                parameter = "kernel_size",
                                example = "kernel_size = 2"
                            ))
                        })?;
                        let stride = per_axis(self, "PoolStride", None)?.unwrap_or_else(|| kernel.clone());
                        let padding = per_axis(self, "PoolPadding", Some(0))?.unwrap_or_default();
                        let dilation = if family == "TtMaxPool" {
                            per_axis(self, "PoolDilation", Some(1))?.unwrap_or_default()
                        } else {
                            vec![1; k]
                        };
                        for j in 0..k {
                            if padding[j] * 2 > kernel[j] {
                                return Err(shape(text!(
                                    "`${operation}`: the padding ${padding} is more than half the kernel ${kernel}",
                                    operation = ttype,
                                    padding = padding[j],
                                    kernel = kernel[j]
                                )));
                            }
                        }
                        let ceil = self.setting(&ops, "PoolCeilMode", &ttype, id)? != 0.0;
                        let outs = lengths_of(&kernel, &stride, &padding, &dilation, ceil)?;
                        let include =
                            family == "TtAvgPool" && self.setting(&ops, "PoolCountIncludePad", &ttype, id)? != 0.0;
                        let divisor = self.param(&ops, "PoolDivisor")?;
                        let out_shape = [vec![n, c], outs.clone()].concat();
                        let mut data = Vec::with_capacity(out_shape.iter().product());
                        for m in 0..out_shape.iter().product::<usize>() {
                            let o = unravel(m, &out_shape);
                            let mut items = Vec::new();
                            for t in 0..kernel.iter().product::<usize>() {
                                let tap = unravel(t, &kernel);
                                let place: Vec<i64> = (0..k)
                                    .map(|j| (o[2 + j] * stride[j] + tap[j] * dilation[j]) as i64 - padding[j] as i64)
                                    .collect();
                                if let Some(i) = at(o[0], o[1], &place) {
                                    items.push(x.data[i].clone());
                                }
                            }
                            data.push(if family == "TtMaxPool" {
                                pick(&items, true).map_err(shape)?
                            } else {
                                // the size of the window up to the padding, past it only when the ceil mode takes it there
                                let padded: usize = (0..k)
                                    .map(|j| {
                                        let start = (o[2 + j] * stride[j]) as i64 - padding[j] as i64;
                                        let end = (start + kernel[j] as i64).min((lengths[j] + padding[j]) as i64);
                                        (end - start) as usize
                                    })
                                    .product();
                                let d = divisor.unwrap_or(if include { padded as f64 } else { items.len() as f64 });
                                sum_of(items.into_iter().map(Ok))
                                    .and_then(|s| s.div(&T::constant(d)))
                                    .map_err(shape)?
                            });
                        }
                        (c, outs, data)
                    }
                    _ => {
                        let outs = per_axis(self, "AdaptiveOutputSize", None)?.ok_or_else(|| {
                            shape(text!(
                                "`${operation}` needs `${parameter}`, as `${example}`",
                                operation = ttype,
                                parameter = "output_size",
                                example = "output_size = 4"
                            ))
                        })?;
                        let out_shape = [vec![n, c], outs.clone()].concat();
                        let mut data = Vec::with_capacity(out_shape.iter().product());
                        for m in 0..out_shape.iter().product::<usize>() {
                            let o = unravel(m, &out_shape);
                            let ranges: Vec<(usize, usize)> = (0..k)
                                .map(|j| {
                                    (
                                        o[2 + j] * lengths[j] / outs[j],
                                        ((o[2 + j] + 1) * lengths[j]).div_ceil(outs[j]),
                                    )
                                })
                                .collect();
                            let span: Vec<usize> = ranges.iter().map(|(a, b)| b - a).collect();
                            let mut items = Vec::new();
                            for t in 0..span.iter().product::<usize>() {
                                let tap = unravel(t, &span);
                                let place: Vec<i64> = (0..k).map(|j| (ranges[j].0 + tap[j]) as i64).collect();
                                if let Some(i) = at(o[0], o[1], &place) {
                                    items.push(x.data[i].clone());
                                }
                            }
                            data.push(if family == "TtAdaptiveMaxPool" {
                                pick(&items, true).map_err(shape)?
                            } else {
                                let d = T::constant(items.len() as f64);
                                sum_of(items.into_iter().map(Ok))
                                    .and_then(|s| s.div(&d))
                                    .map_err(shape)?
                            });
                        }
                        (c, outs, data)
                    }
                };
                let mut out_shape = [vec![n, channels], outs].concat();
                if !batched {
                    out_shape.remove(0);
                }
                Ok(Tens { shape: out_shape, data })
            }
            // phase 3, 2-bis e: normalizations over a channel axis, γ and β per channel
            "TtBatchNorm" | "TtGroupNorm" | "TtInstanceNorm" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let least = if ttype == "TtInstanceNorm" { 3 } else { 2 };
                if x.shape.len() < least {
                    return Err(shape(text!(
                        "`${operation}` takes an operand with a batch axis, a channel axis and the spatial axes: at least ${least} axes, not ${rank}",
                        operation = ttype,
                        least,
                        rank = x.shape.len()
                    )));
                }
                let (n, c) = (x.shape[0], x.shape[1]);
                let spatial: usize = x.shape[2..].iter().product();
                let channel = |prefix: &str, this: &mut Self| -> Result<Option<Tens<T>>, MathError> {
                    match ops.iter().find(|o| o.role.starts_with(prefix)).cloned() {
                        Some(o) => {
                            let t = this.operand(&o)?;
                            if t.shape != [c] {
                                return Err(shape(text!(
                                    "`${operation}`: `${role}` has shape ${shape}, not one value per channel (${count})",
                                    operation = ttype,
                                    role = prefix,
                                    shape = format!("{:?}", t.shape),
                                    count = c
                                )));
                            }
                            Ok(Some(t))
                        }
                        None => Ok(None),
                    }
                };
                let gamma = channel("TotKernel", self)?;
                let beta = channel("TotBias", self)?;
                let mean = channel("TotRunningMean", self)?;
                let var = channel("TotRunningVar", self)?;
                let eps = match ttype.as_str() {
                    "TtBatchNorm" => self.setting(&ops, "BatchNormEps", &ttype, id)?,
                    "TtGroupNorm" => self.setting(&ops, "GroupNormEps", &ttype, id)?,
                    _ => self.setting(&ops, "InstanceNormEps", &ttype, id)?,
                };
                let at = |b: usize, ch: usize, s: usize| (b * c + ch) * spatial + s;
                // the places sharing one mean and variance
                let groups: Vec<Vec<usize>> = match ttype.as_str() {
                    "TtBatchNorm" => (0..c)
                        .map(|ch| (0..n).flat_map(|b| (0..spatial).map(move |s| at(b, ch, s))).collect())
                        .collect(),
                    "TtGroupNorm" => {
                        let g = self.setting(&ops, "GroupNormGroups", &ttype, id)? as usize;
                        if g == 0 || c % g != 0 {
                            return Err(shape(text!(
                                "`${operation}`: `groups = ${groups}` does not divide the ${count} channels",
                                operation = ttype,
                                groups = g,
                                count = c
                            )));
                        }
                        let per = c / g;
                        (0..n * g)
                            .map(|k| {
                                let (b, gi) = (k / g, k % g);
                                (gi * per..(gi + 1) * per)
                                    .flat_map(|ch| (0..spatial).map(move |s| at(b, ch, s)))
                                    .collect()
                            })
                            .collect()
                    }
                    _ => (0..n * c)
                        .map(|k| (0..spatial).map(|s| at(k / c, k % c, s)).collect())
                        .collect(),
                };
                let mut data = x.data.clone();
                let affine = |ch: usize, v: T| -> Result<T, Text> {
                    let v = match &gamma {
                        Some(g) => v.mul(&g.data[ch])?,
                        None => v,
                    };
                    match &beta {
                        Some(b) => v.add(&b.data[ch]),
                        None => Ok(v),
                    }
                };
                match (&mean, &var) {
                    (Some(m), Some(v)) => {
                        for (i, d) in data.iter_mut().enumerate() {
                            let ch = i / spatial % c;
                            let inv = v.data[ch]
                                .add(&T::constant(eps))
                                .and_then(|t| t.powf(-0.5))
                                .map_err(shape)?;
                            *d = x.data[i]
                                .sub(&m.data[ch])
                                .and_then(|t| t.mul(&inv))
                                .and_then(|t| affine(ch, t))
                                .map_err(shape)?;
                        }
                    }
                    _ => {
                        for places in groups {
                            let count = T::constant(places.len() as f64);
                            let mu = sum_of(places.iter().map(|i| Ok(x.data[*i].clone())))
                                .and_then(|s| s.div(&count))
                                .map_err(shape)?;
                            let var = sum_of(places.iter().map(|i| {
                                let d = x.data[*i].sub(&mu)?;
                                d.mul(&d)
                            }))
                            .and_then(|s| s.div(&count))
                            .map_err(shape)?;
                            let inv = var.add(&T::constant(eps)).and_then(|t| t.powf(-0.5)).map_err(shape)?;
                            for i in places {
                                let ch = i / spatial % c;
                                data[i] = x.data[i]
                                    .sub(&mu)
                                    .and_then(|t| t.mul(&inv))
                                    .and_then(|t| affine(ch, t))
                                    .map_err(shape)?;
                            }
                        }
                    }
                }
                Ok(Tens {
                    shape: x.shape.clone(),
                    data,
                })
            }
            // torch's interpolate on the spatial axes, separable: the product of the taps of each axis
            "TtUpsample" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let rank = x.shape.len();
                if !(3..=5).contains(&rank) {
                    return Err(shape(text!(
                        "`${operation}` takes an operand with a batch axis, a channel axis and the spatial axes: ${least} to ${most} axes, not ${rank}",
                        operation = ttype,
                        least = 3,
                        most = 5,
                        rank
                    )));
                }
                let k = rank - 2;
                let mode = ops
                    .iter()
                    .find_map(|o| match &o.operand {
                        Operand::Enum(e) if o.role == "TotEnumValue" => Some(e.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "UmNearest".into());
                let align = self.setting(&ops, "UpsampleAlignCorners", &ttype, id)? != 0.0;
                let expand = |v: Vec<f64>| if v.len() == 1 { vec![v[0]; k] } else { v };
                let (size, scale) = (
                    expand(self.params(&ops, "UpsampleSize")?),
                    expand(self.params(&ops, "UpsampleScale")?),
                );
                let lengths = x.shape[2..].to_vec();
                let (outs, scales): (Vec<usize>, Vec<Option<f64>>) = if !size.is_empty() {
                    (size.iter().map(|s| *s as usize).collect(), vec![None; k])
                } else if !scale.is_empty() {
                    (
                        (0..k)
                            .map(|j| (lengths[j] as f64 * scale[j]).floor() as usize)
                            .collect(),
                        scale.iter().map(|s| Some(*s)).collect(),
                    )
                } else {
                    return Err(shape(text!(
                        "`${operation}` takes `size` or `scale_factor`, exactly one of the two",
                        operation = ttype
                    )));
                };
                if outs.len() != k || outs.contains(&0) {
                    return Err(shape(text!(
                        "`${operation}` takes `size` or `scale_factor`, exactly one of the two",
                        operation = ttype
                    )));
                }
                let taps: Vec<Vec<Vec<(usize, f64)>>> = (0..k)
                    .map(|j| {
                        (0..outs[j])
                            .map(|o| interpolation_taps(&mode, o, lengths[j], outs[j], scales[j], align))
                            .collect()
                    })
                    .collect();
                let out_shape = [x.shape[..2].to_vec(), outs.clone()].concat();
                let mut data = Vec::with_capacity(out_shape.iter().product());
                for m in 0..out_shape.iter().product::<usize>() {
                    let o = unravel(m, &out_shape);
                    let per: Vec<&Vec<(usize, f64)>> = (0..k).map(|j| &taps[j][o[2 + j]]).collect();
                    let counts: Vec<usize> = per.iter().map(|t| t.len()).collect();
                    let mut acc = T::constant(0.0);
                    for t in 0..counts.iter().product::<usize>() {
                        let pick_ = unravel(t, &counts);
                        let mut place = vec![o[0], o[1]];
                        let mut weight = 1.0;
                        for j in 0..k {
                            let (i, w) = per[j][pick_[j]];
                            place.push(i);
                            weight *= w;
                        }
                        if weight != 0.0 {
                            acc = acc
                                .add(
                                    &x.data[ravel(&place, &x.shape)]
                                        .mul(&T::constant(weight))
                                        .map_err(shape)?,
                                )
                                .map_err(shape)?;
                        }
                    }
                    data.push(acc);
                }
                Ok(Tens { shape: out_shape, data })
            }
            "TtGridSample" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let g = self.operand(&need(ops.iter().find(|o| o.role == "TotGrid").cloned(), "TotGrid")?)?;
                if x.shape.len() != 4 || g.shape.len() != 4 || g.shape[3] != 2 || g.shape[0] != x.shape[0] {
                    return Err(shape(text!(
                        "`${operation}`: the grid has shape ${shape}, not N × H × W × 2 with the batch of the operand",
                        operation = ttype,
                        shape = format!("{:?}", g.shape)
                    )));
                }
                let choice = |prefix: &str, default: &str| {
                    ops.iter()
                        .find_map(|o| match &o.operand {
                            Operand::Enum(e) if o.role == "TotEnumValue" && e.starts_with(prefix) => Some(e.clone()),
                            _ => None,
                        })
                        .unwrap_or_else(|| default.into())
                };
                let (mode, padding) = (choice("Gsm", "GsmBilinear"), choice("Gpm", "GpmZeros"));
                let align = self.setting(&ops, "GridAlignCorners", &ttype, id)? != 0.0;
                let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
                let (ho, wo) = (g.shape[1], g.shape[2]);
                let out_shape = vec![n, c, ho, wo];
                let mut data = vec![T::constant(0.0); n * c * ho * wo];
                for b in 0..n {
                    for i in 0..ho {
                        for j in 0..wo {
                            let base = ((b * ho + i) * wo + j) * 2;
                            let (gx, gy) = match (g.data[base].primal(), g.data[base + 1].primal()) {
                                (Some(gx), Some(gy)) => (gx, gy),
                                _ => {
                                    return Err(shape(text!(
                                        "the grid of grid_sample is data, not an expression of the unknowns"
                                    )));
                                }
                            };
                            let taps = grid_taps(gx, gy, w, h, &mode, &padding, align);
                            for ch in 0..c {
                                let mut acc = T::constant(0.0);
                                for (tx, ty, wt) in &taps {
                                    if *tx >= 0 && *ty >= 0 && (*tx as usize) < w && (*ty as usize) < h && *wt != 0.0 {
                                        let v = &x.data[((b * c + ch) * h + *ty as usize) * w + *tx as usize];
                                        acc = acc.add(&v.mul(&T::constant(*wt)).map_err(shape)?).map_err(shape)?;
                                    }
                                }
                                data[((b * c + ch) * ho + i) * wo + j] = acc;
                            }
                        }
                    }
                }
                Ok(Tens { shape: out_shape, data })
            }
            // phase 3, 2-bis e: patches as columns (im2col) and back (col2im), the overlaps added
            "TtUnfold" | "TtFold" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let two = |this: &Self, def: &str, default: Option<usize>| -> Result<Option<[usize; 2]>, MathError> {
                    let v = this.params(&ops, def)?;
                    Ok(match v.len() {
                        0 => default.map(|d| [d; 2]),
                        1 => Some([v[0] as usize; 2]),
                        _ => Some([v[0] as usize, v[1] as usize]),
                    })
                };
                let missing = |code: &str| {
                    shape(text!(
                        "`${operation}` needs `${parameter}`, as `${example}`",
                        operation = ttype,
                        parameter = code,
                        example = format!("{code} = 2")
                    ))
                };
                let k = two(self, "FoldKernelSize", None)?.ok_or_else(|| missing("kernel_size"))?;
                let d = two(self, "FoldDilation", Some(1))?.unwrap_or([1, 1]);
                let p = two(self, "FoldPadding", Some(0))?.unwrap_or([0, 0]);
                let st = two(self, "FoldStride", Some(1))?.unwrap_or([1, 1]);
                let unfold = ttype == "TtUnfold";
                let (lead, spatial) = if unfold {
                    if !(3..=4).contains(&x.shape.len()) {
                        return Err(shape(text!(
                            "`${operation}` takes an operand of ${least} to ${most} axes, not ${rank}",
                            operation = ttype,
                            least = 3,
                            most = 4,
                            rank = x.shape.len()
                        )));
                    }
                    (
                        x.shape.len() - 3,
                        [x.shape[x.shape.len() - 2], x.shape[x.shape.len() - 1]],
                    )
                } else {
                    if !(2..=3).contains(&x.shape.len()) {
                        return Err(shape(text!(
                            "`${operation}` takes an operand of ${least} to ${most} axes, not ${rank}",
                            operation = ttype,
                            least = 2,
                            most = 3,
                            rank = x.shape.len()
                        )));
                    }
                    let o = two(self, "FoldOutputSize", None)?.ok_or_else(|| missing("output_size"))?;
                    (x.shape.len() - 2, o)
                };
                let mut wins = [0usize; 2];
                for j in 0..2 {
                    wins[j] = window_length(spatial[j], k[j], st[j], p[j], d[j], false).ok_or_else(|| {
                        shape(text!(
                            "`${operation}`: the window does not fit axis ${axis}, of length ${length} with padding ${padding}",
                            operation = ttype,
                            axis = j + 1,
                            length = spatial[j],
                            padding = p[j]
                        ))
                    })?;
                }
                let (patch, count) = (k[0] * k[1], wins[0] * wins[1]);
                let batch = if lead == 1 { x.shape[0] } else { 1 };
                // the place in the image of patch element (i, j) of window l, when inside
                let place = |l: usize, i: usize, j: usize| -> Option<(usize, usize)> {
                    let (oh, ow) = (l / wins[1], l % wins[1]);
                    let h = (oh * st[0] + i * d[0]) as i64 - p[0] as i64;
                    let w = (ow * st[1] + j * d[1]) as i64 - p[1] as i64;
                    (h >= 0 && w >= 0 && (h as usize) < spatial[0] && (w as usize) < spatial[1])
                        .then_some((h as usize, w as usize))
                };
                if unfold {
                    let c = x.shape[lead];
                    let mut data = vec![T::constant(0.0); batch * c * patch * count];
                    for b in 0..batch {
                        for ch in 0..c {
                            for t in 0..patch {
                                for l in 0..count {
                                    if let Some((h, w)) = place(l, t / k[1], t % k[1]) {
                                        data[(b * c * patch + ch * patch + t) * count + l] =
                                            x.data[((b * c + ch) * spatial[0] + h) * spatial[1] + w].clone();
                                    }
                                }
                            }
                        }
                    }
                    let mut out_shape = x.shape[..lead].to_vec();
                    out_shape.extend([c * patch, count]);
                    Ok(Tens { shape: out_shape, data })
                } else {
                    let (rows, cols) = (x.shape[lead], x.shape[lead + 1]);
                    if rows % patch != 0 || cols != count {
                        return Err(shape(text!(
                            "`${operation}`: an operand of shape ${shape} is not C × ${patch} rows by ${count} windows",
                            operation = ttype,
                            shape = format!("{:?}", x.shape),
                            patch,
                            count
                        )));
                    }
                    let c = rows / patch;
                    let mut data = vec![T::constant(0.0); batch * c * spatial[0] * spatial[1]];
                    for b in 0..batch {
                        for ch in 0..c {
                            for t in 0..patch {
                                for l in 0..count {
                                    if let Some((h, w)) = place(l, t / k[1], t % k[1]) {
                                        let o = ((b * c + ch) * spatial[0] + h) * spatial[1] + w;
                                        data[o] = data[o]
                                            .add(&x.data[(b * rows + ch * patch + t) * count + l])
                                            .map_err(shape)?;
                                    }
                                }
                            }
                        }
                    }
                    let mut out_shape = x.shape[..lead].to_vec();
                    out_shape.extend([c, spatial[0], spatial[1]]);
                    Ok(Tens { shape: out_shape, data })
                }
            }
            // bags of rows of W, the ids from 0 as those of W[ids]
            // 2-bis e: the states of every step of a sequence, with their derivative (Language.md 8.4)
            "TtGatedDeltaNet" => self.delta_rule(id, &ttype, &ops),
            "TtLstm" | "TtGru" => {
                let lstm = ttype == "TtLstm";
                let gates = if lstm { 4 } else { 3 };
                let x = self.operand(&need(single, "TotSingle")?)?;
                let w = self.operand(&need(ops.iter().find(|o| o.role.starts_with("TotKernel")).cloned(), "TotKernel")?)?;
                let u = self.operand(&need(ops.iter().find(|o| o.role == "TotRecurrentKernel").cloned(), "TotRecurrentKernel")?)?;
                let mut given = Vec::new();
                for role in ["TotBias", "TotRecurrentBias", "TotInitialHidden", "TotInitialCell"] {
                    let found = ops.iter().find(|o| if role == "TotBias" { o.role.starts_with(role) } else { o.role == role }).cloned();
                    given.push(match found {
                        Some(o) => Some(self.operand(&o)?),
                        None => None,
                    });
                }
                let mut given = given.into_iter();
                let (b, bu, h0, c0) = (given.next().flatten(), given.next().flatten(), given.next().flatten(), given.next().flatten());
                let cells = ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "RoCell"));
                let rank = x.shape.len();
                let h = if u.shape.len() == 2 { u.shape[1] } else { 0 };
                let (n, l, i) = match x.shape.as_slice() {
                    [l, i] => (1, *l, *i),
                    [n, l, i] => (*n, *l, *i),
                    _ => (0, 0, 0),
                };
                let gh = gates * h;
                let state_fits = |s: &Option<Tens<T>>| s.as_ref().is_none_or(|t| t.data.len() == h || (rank == 3 && t.shape == [n, h]));
                if !(2..=3).contains(&rank)
                    || h == 0
                    || u.shape != [gh, h]
                    || w.shape != [gh, i]
                    || [&b, &bu].iter().any(|v| v.as_ref().is_some_and(|t| t.shape != [gh]))
                    || !state_fits(&h0)
                    || !state_fits(&c0)
                    || (!lstm && (cells || c0.is_some()))
                {
                    return Err(shape(text!(
                        "`${operation}`: x of shape ${x}, W of shape ${w}, U of shape ${u}: not x ∈ ℝ^{L×I} or ℝ^{N×L×I}, W ∈ ℝ^{${gates}H×I}, U ∈ ℝ^{${gates}H×H}, the biases of ${gates}H elements and the states of H or N × H",
                        operation = ttype,
                        x = format!("{:?}", x.shape),
                        w = format!("{:?}", w.shape),
                        u = format!("{:?}", u.shape),
                        gates
                    )));
                }
                // M v + c, the rows of M times v plus the bias, zero without one
                let affine = |m: &Tens<T>, cols: usize, v: &[T], c: Option<&Tens<T>>| -> Result<Vec<T>, Text> {
                    (0..gh)
                        .map(|r| {
                            let mut acc = c.map_or_else(|| T::constant(0.0), |c| c.data[r].clone());
                            for k in 0..cols {
                                acc = acc.add(&m.data[r * cols + k].mul(&v[k])?)?;
                            }
                            Ok(acc)
                        })
                        .collect()
                };
                let start = |s: &Option<Tens<T>>, k: usize| match s {
                    Some(t) if t.data.len() == h => t.data.clone(),
                    Some(t) => t.data[k * h..(k + 1) * h].to_vec(),
                    None => vec![T::constant(0.0); h],
                };
                let steps = || -> Result<Vec<T>, Text> {
                    let mut data = Vec::with_capacity(n * l * h);
                    for k in 0..n {
                        let (mut hs, mut cs) = (start(&h0, k), start(&c0, k));
                        for t in 0..l {
                            let at = (k * l + t) * i;
                            let a = affine(&w, i, &x.data[at..at + i], b.as_ref())?;
                            let r = affine(&u, h, &hs, bu.as_ref())?;
                            if lstm {
                                for j in 0..h {
                                    let gate = |g: usize| a[g * h + j].add(&r[g * h + j]);
                                    let (input, forget) = (sigmoid(&gate(0)?)?, sigmoid(&gate(1)?)?);
                                    let (cell, out) = (gate(2)?.apply(Func::Tanh)?, sigmoid(&gate(3)?)?);
                                    cs[j] = forget.mul(&cs[j])?.add(&input.mul(&cell)?)?;
                                    hs[j] = out.mul(&cs[j].apply(Func::Tanh)?)?;
                                }
                            } else {
                                for j in 0..h {
                                    let reset = sigmoid(&a[j].add(&r[j])?)?;
                                    let update = sigmoid(&a[h + j].add(&r[h + j])?)?;
                                    let new = a[2 * h + j].add(&reset.mul(&r[2 * h + j])?)?.apply(Func::Tanh)?;
                                    // (1 − z) ⊙ n + z ⊙ hₜ₋₁
                                    hs[j] = T::constant(1.0).sub(&update)?.mul(&new)?.add(&update.mul(&hs[j])?)?;
                                }
                            }
                            data.extend(if cells { &cs } else { &hs }.iter().cloned());
                        }
                    }
                    Ok(data)
                };
                let mut out = x.shape.clone();
                out[rank - 1] = h;
                Ok(Tens { shape: out, data: steps().map_err(shape)? })
            }
            // M4: softmax((x + g) / τ) with Gumbel draws g, soft or one-hot (Language.md 8.4)
            #[cfg(feature = "probability")]
            "TtGumbelSoftmax" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let seed = self.operand(&need(ops.iter().find(|o| o.role == "TotSeed").cloned(), "TotSeed")?)?;
                let tau = self.setting(&ops, "GumbelTemperature", &ttype, id)?;
                let hard = self.setting(&ops, "GumbelHard", &ttype, id)? != 0.0;
                let d = self.setting(&ops, "SoftmaxDim", &ttype, id)?;
                if tau <= 0.0 || !tau.is_finite() {
                    return Err(shape(text!("`${operation}`: `temperature = ${value}` is not greater than 0", operation = ttype, value = tau)));
                }
                let mut draws = self.draws_of(id, &seed, &ops)?;
                let law = crate::probability::Law::new(crate::probability::Kind::Exponential, &[T::constant(1.0)]).map_err(shape)?;
                let flat = Tens {
                    shape: if x.shape.is_empty() { vec![1] } else { x.shape.clone() },
                    data: x.data.clone(),
                };
                let mut shifted = Vec::with_capacity(flat.data.len());
                for v in &flat.data {
                    // g = −ln E, E exponential of rate 1: a number, the draws have no derivative
                    let e = point(&draws.draw(&law).map_err(shape)?).map_err(shape)?;
                    let g = -e.ln();
                    if !g.is_finite() {
                        return Err(shape(text!("`${operation}`: a draw of the Gumbel distribution is not a number", operation = ttype)));
                    }
                    shifted.push(v.add(&T::constant(g)).and_then(|s| s.div(&T::constant(tau))).map_err(shape)?);
                }
                let axis = axis_at(d, flat.shape.len(), "SoftmaxDim").map_err(shape)?;
                let size = flat.shape[axis];
                let soft = e(lanes(&Tens { shape: flat.shape.clone(), data: shifted }, axis, size, |l| {
                    log_softmax(&l)?.iter().map(|x| x.apply(Func::Exp)).collect()
                }))?;
                let out = if hard {
                    // the one-hot value with the derivative of the soft one: 1ₖ + (y − value of y)
                    e(lanes(&soft, axis, size, |l| {
                        let top = ranked(&l, true)?.first().copied().unwrap_or(0);
                        l.iter()
                            .enumerate()
                            .map(|(k, y)| y.sub(&T::constant(point(y)?))?.add(&T::constant(if k == top { 1.0 } else { 0.0 })))
                            .collect()
                    }))?
                } else {
                    soft
                };
                Ok(if x.shape.is_empty() { Tens::scalar(out.data[0].clone()) } else { out })
            }
            "TtEmbeddingBag" => {
                let ids = self.operand(&need(single, "TotSingle")?)?;
                let w = self.operand(&need(
                    ops.iter().find(|o| o.role.starts_with("TotKernel")).cloned(),
                    "TotKernel",
                )?)?;
                let weights = match ops.iter().find(|o| o.role == "TotPerSampleWeights").cloned() {
                    Some(o) => Some(self.operand(&o)?),
                    None => None,
                };
                if ids.shape.len() != 2 || w.shape.len() != 2 || weights.as_ref().is_some_and(|t| t.shape != ids.shape)
                {
                    return Err(shape(text!(
                        "`${operation}`: ids of shape ${ids}, weight of shape ${weight}: the ids are bags × ids, the weight rows × columns",
                        operation = ttype,
                        ids = format!("{:?}", ids.shape),
                        weight = format!("{:?}", w.shape)
                    )));
                }
                let mode = ops
                    .iter()
                    .find_map(|o| match &o.operand {
                        Operand::Enum(e) if o.role == "TotEnumValue" => Some(e.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "EbmMean".into());
                if weights.is_some() && mode != "EbmSum" {
                    return Err(shape(text!(
                        "`per_sample_weights` of embedding_bag goes with `mode = \"sum\"`"
                    )));
                }
                let (bags, n, rows, cols) = (ids.shape[0], ids.shape[1], w.shape[0], w.shape[1]);
                let mut data = Vec::with_capacity(bags * cols);
                for b in 0..bags {
                    let mut picked = Vec::with_capacity(n);
                    for k in 0..n {
                        let row = ids.data[b * n + k].primal().unwrap_or(-1.0);
                        if row.fract() != 0.0 || row < 0.0 || row >= rows as f64 {
                            return Err(MathError::coded(
                                "E019",
                                text!(
                                    "Transformation ${id} (${operation}): id ${bad} is not a row of the weight (0 to ${last})",
                                    id,
                                    operation = ttype,
                                    bad = row,
                                    last = rows as i64 - 1
                                ),
                                id,
                            ));
                        }
                        picked.push(row as usize);
                    }
                    for col in 0..cols {
                        let items: Vec<T> = picked
                            .iter()
                            .enumerate()
                            .map(|(k, r)| match &weights {
                                Some(ws) => w.data[r * cols + col].mul(&ws.data[b * n + k]),
                                None => Ok(w.data[r * cols + col].clone()),
                            })
                            .collect::<Result<_, Text>>()
                            .map_err(shape)?;
                        data.push(match mode.as_str() {
                            "EbmMax" => pick(&items, true).map_err(shape)?,
                            "EbmSum" => sum_of(items.into_iter().map(Ok)).map_err(shape)?,
                            _ => sum_of(items.into_iter().map(Ok))
                                .and_then(|s| s.div(&T::constant(n as f64)))
                                .map_err(shape)?,
                        });
                    }
                }
                Ok(Tens {
                    shape: vec![bags, cols],
                    data,
                })
            }
            // p-norm distances between rows: every pair of x and y, or the pairs i < j of the rows of x
            "TtCdist" | "TtPdist" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let p = self.setting(&ops, "DistanceP", &ttype, id)?;
                let distance = |a: &[T], b: &[T]| -> Result<T, Text> {
                    if p == 0.0 {
                        let differ = a.iter().zip(b).filter(|(u, v)| u.primal() != v.primal()).count();
                        return Ok(T::constant(differ as f64));
                    }
                    let terms = a.iter().zip(b).map(|(u, v)| u.sub(v)?.apply(Func::Abs)?.powf(p));
                    let s = sum_of(terms)?;
                    if p == 1.0 { Ok(s) } else { s.powf(1.0 / p) }
                };
                if ttype == "TtPdist" {
                    if x.shape.len() != 2 {
                        return Err(shape(text!(
                            "`${operation}` takes an operand of ${count} axes, not ${rank}",
                            operation = ttype,
                            count = 2,
                            rank = x.shape.len()
                        )));
                    }
                    let (n, m) = (x.shape[0], x.shape[1]);
                    let mut data = Vec::new();
                    for i in 0..n {
                        for j in i + 1..n {
                            data.push(
                                distance(&x.data[i * m..(i + 1) * m], &x.data[j * m..(j + 1) * m]).map_err(shape)?,
                            );
                        }
                    }
                    return Ok(Tens {
                        shape: vec![data.len()],
                        data,
                    });
                }
                let y = self.operand(&need(right, "TotRight")?)?;
                let rank = x.shape.len();
                if rank < 2
                    || y.shape.len() != rank
                    || x.shape[..rank - 2] != y.shape[..rank - 2]
                    || x.shape[rank - 1] != y.shape[rank - 1]
                {
                    return Err(shape(text!(
                        "`${operation}`: shapes ${a} and ${b} are not … × P × M and … × R × M",
                        operation = ttype,
                        a = format!("{:?}", x.shape),
                        b = format!("{:?}", y.shape)
                    )));
                }
                let (pp, r, m) = (x.shape[rank - 2], y.shape[rank - 2], x.shape[rank - 1]);
                let batch: usize = x.shape[..rank - 2].iter().product();
                let mut data = Vec::with_capacity(batch * pp * r);
                for b in 0..batch {
                    for i in 0..pp {
                        for j in 0..r {
                            let a = &x.data[(b * pp + i) * m..(b * pp + i + 1) * m];
                            let c = &y.data[(b * r + j) * m..(b * r + j + 1) * m];
                            data.push(distance(a, c).map_err(shape)?);
                        }
                    }
                }
                let mut out_shape = x.shape[..rank - 1].to_vec();
                out_shape.push(r);
                Ok(Tens { shape: out_shape, data })
            }
            "TtSampledValue" | "TtSampledIntegral" | "TtSampledDerivative" | "TtSampledSmooth" => {
                self.samples(id, &ttype, &ops)
            }
            #[cfg(feature = "learn")]
            "TtDecisionTree" | "TtRandomForest" | "TtGradientBoosting" | "TtTreePredict" | "TtTreeProbability"
            | "TtTreeImportance" | "TtKMeans" => {
                self.learnt(id, &ttype, &ops)
            }
            #[cfg(feature = "signal")]
            "TtButterworth" | "TtChebyshev1" | "TtFirDesign" | "TtFilterOnce" | "TtFilterBothWays" | "TtFilterResponse" => {
                self.filtered(id, &ttype, &ops)
            }
            #[cfg(feature = "hypothesis")]
            "TtTTest" | "TtAnova" | "TtLevene" | "TtKruskalWallis" | "TtMannWhitney" | "TtWilcoxon" | "TtKolmogorovSmirnov"
            | "TtChiSquareTest" | "TtFisherExact" | "TtShapiroWilk" | "TtJarqueBera" | "TtNormalTest" | "TtCorrelationTest"
            | "TtTukey" | "TtTukeyInterval" | "TtTwoWayAnova" | "TtPValueAdjust" => self.hypothesis(id, &ttype, &ops),
            // the 1-based positions of the elements that are not 0, one row each
            "TtTensorNonzero" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let mut data = Vec::new();
                for (n, x) in a.data.iter().enumerate() {
                    let v = x
                        .primal()
                        .ok_or_else(|| shape(text!("nonzero of an expression of the unknowns")))?;
                    if v != 0.0 {
                        data.extend(unravel(n, &a.shape).iter().map(|i| T::constant(*i as f64 + 1.0)));
                    }
                }
                let rank = a.shape.len();
                Ok(Tens {
                    shape: vec![
                        if rank == 0 {
                            usize::from(!data.is_empty())
                        } else {
                            data.len() / rank
                        },
                        rank,
                    ],
                    data,
                })
            }
            "TtTensorSplit" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let json = self
                    .view
                    .record("moqui.math.TensorSlice", id)
                    .and_then(|s| s.get("sliceDefinitionJson"))
                    .ok_or_else(|| shape(text!("the split has no TensorSlice")))?;
                slice(&a, json).map_err(shape)
            }
            // M4: statistics (Language.md 8.4)
            "TtWeightedMean" | "TtWeightedVar" | "TtTensorQuantile" | "TtTensorMoment" | "TtCovariance"
            | "TtCorrelation" | "TtHistogram" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let weights = match ops.iter().find(|o| o.role == "TotWeights").cloned() {
                    Some(w) => Some(self.operand(&w)?),
                    None => None,
                };
                let weights = weights.as_ref();
                let what = match ttype.as_str() {
                    "TtHistogram" => {
                        let edges = ops.iter().find(|o| o.role == "TotEdges").cloned();
                        let edges = self.operand(&need(edges, "TotEdges")?)?;
                        let density = self.setting(&ops, "HistogramDensity", &ttype, id)? != 0.0;
                        return statistics::histogram(&a, &edges, weights, density).map_err(shape);
                    }
                    "TtCovariance" | "TtCorrelation" => {
                        let d = self.setting(&ops, "ObservationDim", &ttype, id)?;
                        let dim = axis_at(d, a.shape.len(), "ObservationDim").map_err(shape)?;
                        let correction = match ttype.as_str() {
                            "TtCovariance" => Some(self.setting(&ops, "CovarianceCorrection", &ttype, id)?),
                            _ => None,
                        };
                        return statistics::covariance(&a, weights, dim, correction).map_err(shape);
                    }
                    "TtWeightedMean" => Statistic::Mean,
                    "TtWeightedVar" => Statistic::Variance {
                        correction: self.setting(&ops, "WeightedVarCorrection", &ttype, id)?,
                    },
                    "TtTensorMoment" => {
                        let order = self.setting(&ops, "MomentOrder", &ttype, id)?;
                        if order.fract() != 0.0 || !(1.0..=64.0).contains(&order) {
                            return Err(shape(text!("the order ${order} of a moment is not a whole number from 1 to 64", order)));
                        }
                        Statistic::Moment {
                            order: order as u32,
                            standardized: self.setting(&ops, "MomentStandardized", &ttype, id)? != 0.0,
                        }
                    }
                    _ => {
                        let p = self.setting(&ops, "QuantileProbability", &ttype, id)?;
                        if !(0.0..=1.0).contains(&p) {
                            return Err(shape(text!("the part ${part} of a quantile is not from 0 to 1", part = p)));
                        }
                        let method = ops.iter().find_map(|o| match &o.operand {
                            Operand::Enum(k) => Some(k.as_str()),
                            _ => None,
                        });
                        let method = method.unwrap_or("QmLinear");
                        let how = Quantile::of(method)
                            .ok_or_else(|| shape(text!("${method} is not a convention of quantiles", method)))?;
                        Statistic::Quantile { p, how }
                    }
                };
                let keep = self.param(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                let dim = match self.param(&ops, "ReductionDim")? {
                    Some(d) => Some(axis_at(d, a.shape.len(), "ReductionDim").map_err(shape)?),
                    None => None,
                };
                statistics::reduce(&a, weights, dim, keep, what).map_err(shape)
            }
            "TtTensorWindows" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let d = self.setting(&ops, "WindowsDim", &ttype, id)?;
                let axis = axis_at(d, a.shape.len(), "WindowsDim").map_err(shape)?;
                let (length, step) = (
                    self.setting(&ops, "WindowsLength", &ttype, id)?,
                    self.setting(&ops, "WindowsStep", &ttype, id)?,
                );
                statistics::windows(&a, axis, length.max(0.0) as usize, step.max(0.0) as usize).map_err(shape)
            }
            // M5: signals (Language.md 8.4)
            #[cfg(feature = "signal")]
            "TtFourier" | "TtInverseFourier" | "TtRealFourier" | "TtInverseRealFourier"
            | "TtFrequencies" | "TtTaper" | "TtPowerSpectrum" | "TtConvolution" | "TtAutocorrelation" => self.signal(id, &ttype, &ops),
            // M4: probability (Language.md 8.4)
            #[cfg(feature = "probability")]
            "TtProbabilityDensity" | "TtCumulativeProbability" | "TtInverseProbability" | "TtRandom" => {
                self.probability(id, &ttype, &ops)
            }
            // phase 3, 2-bis c: reductions (Language.md 8.4)
            "TtTensorSum" | "TtTensorMean" | "TtTensorProd" | "TtTensorVar" | "TtTensorMax" | "TtTensorMin"
            | "TtTensorArgMax" | "TtTensorArgMin" | "TtTensorAny" | "TtTensorLogSumExp" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let keep = self.param(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                let dim = match self.param(&ops, "ReductionDim")? {
                    Some(d) => Some(axis_at(d, a.shape.len(), "ReductionDim").map_err(shape)?),
                    None => None,
                };
                let correction = if ttype == "TtTensorVar" {
                    self.setting(&ops, "VarCorrection", &ttype, id)?
                } else {
                    0.0
                };
                let lane: Box<dyn Fn(Vec<T>) -> Result<Vec<T>, Text>> = match ttype.as_str() {
                    "TtTensorSum" => Box::new(|l| Ok(vec![sum_of(l.into_iter().map(Ok))?])),
                    "TtTensorMean" => Box::new(|l| {
                        let n = l.len() as f64;
                        Ok(vec![sum_of(l.into_iter().map(Ok))?.div(&T::constant(n))?])
                    }),
                    "TtTensorProd" => Box::new(|l| {
                        let mut acc = T::constant(1.0);
                        for x in &l {
                            acc = acc.mul(x)?;
                        }
                        Ok(vec![acc])
                    }),
                    "TtTensorVar" => Box::new(move |l| Ok(vec![statistics::variance(&l, correction)?])),
                    "TtTensorLogSumExp" => Box::new(|l| Ok(vec![log_sum_exp(&l)?])),
                    "TtTensorMax" | "TtTensorMin" => {
                        let max = ttype == "TtTensorMax";
                        Box::new(move |l| Ok(vec![pick(&l, max)?]))
                    }
                    "TtTensorArgMax" | "TtTensorArgMin" => {
                        let max = ttype == "TtTensorArgMax";
                        Box::new(move |l| {
                            let order = ranked(&l, max)?;
                            Ok(vec![T::constant(order.first().map_or(0.0, |&i| i as f64 + 1.0))])
                        })
                    }
                    _ => Box::new(|l| {
                        let mut any = false;
                        for x in &l {
                            any |= point(x)? != 0.0;
                        }
                        Ok(vec![boolean(any)])
                    }),
                };
                e(reduce(&a, dim, keep, lane))
            }
            // phase 3, 2-bis c: along one axis (Language.md 8.4)
            "TtTensorCumSum" | "TtTensorSort" | "TtTensorArgSort" | "TtTensorTopK" | "TtTensorLogSoftmax" | "TtTensorSoftmax" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let def = if ttype == "TtTensorLogSoftmax" || ttype == "TtTensorSoftmax" {
                    "SoftmaxDim"
                } else {
                    "AlongDim"
                };
                let d = self.setting(&ops, def, &ttype, id)?;
                let rank = a.shape.len().max(1);
                let axis = axis_at(d, rank, def).map_err(shape)?;
                // a single value is a lane of one
                let flat = Tens {
                    shape: if a.shape.is_empty() { vec![1] } else { a.shape.clone() },
                    data: a.data.clone(),
                };
                let size = flat.shape[axis];
                let out = match ttype.as_str() {
                    "TtTensorCumSum" => e(lanes(&flat, axis, size, |l| {
                        let mut acc = T::constant(0.0);
                        l.iter()
                            .map(|x| {
                                acc = acc.add(x)?;
                                Ok(acc.clone())
                            })
                            .collect()
                    }))?,
                    "TtTensorSort" => {
                        let desc = self.setting(&ops, "SortDescending", &ttype, id)? != 0.0;
                        e(lanes(&flat, axis, size, |l| {
                            Ok(ranked(&l, desc)?.into_iter().map(|i| l[i].clone()).collect())
                        }))?
                    }
                    // the positions, 1-based, constant (derivative 0)
                    "TtTensorArgSort" => {
                        let desc = self.setting(&ops, "SortDescending", &ttype, id)? != 0.0;
                        e(lanes(&flat, axis, size, |l| {
                            Ok(ranked(&l, desc)?.into_iter().map(|i| T::constant(i as f64 + 1.0)).collect())
                        }))?
                    }
                    "TtTensorTopK" => {
                        let k = self.setting(&ops, "TopK", &ttype, id)?;
                        if k.fract() != 0.0 || k < 1.0 || k > size as f64 {
                            return Err(shape(text!(
                                "k ${k} is not a number of elements from 1 to ${count}",
                                k = k,
                                count = size
                            )));
                        }
                        let largest = self.setting(&ops, "TopKLargest", &ttype, id)? != 0.0;
                        e(lanes(&flat, axis, k as usize, |l| {
                            Ok(ranked(&l, largest)?
                                .into_iter()
                                .take(k as usize)
                                .map(|i| l[i].clone())
                                .collect())
                        }))?
                    }
                    // e^{log_softmax}: the values sum to one along the axis, with their derivative
                    "TtTensorSoftmax" => e(lanes(&flat, axis, size, |l| {
                        log_softmax(&l)?.iter().map(|x| x.apply(Func::Exp)).collect()
                    }))?,
                    _ => e(lanes(&flat, axis, size, |l| log_softmax(&l)))?,
                };
                Ok(if a.shape.is_empty() && out.data.len() == 1 {
                    Tens::scalar(out.data[0].clone())
                } else {
                    out
                })
            }
            "TtLossMse" | "TtLossL1" | "TtLossBceWithLogits" | "TtLossCrossEntropy" | "TtLossNll" | "TtLossHuber" => {
                let said = self.operand(&need(single, "TotSingle")?)?;
                let target_ref = need(right, "TotRight")?;
                let boolean = self.view.is_boolean(&target_ref.operand);
                let target = self.operand(&target_ref)?;
                let chosen = ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(k) => Some(k.as_str()),
                    _ => None,
                });
                let reduction = Reduction::of(chosen).ok_or_else(|| {
                    shape(text!("${reduction} is not a reduction of a loss", reduction = chosen.unwrap_or_default()))
                })?;
                if ttype == "TtLossHuber" {
                    let delta = self.setting(&ops, "HuberDelta", &ttype, id)?;
                    return loss::huber(&said, &target, delta, reduction).map_err(shape);
                }
                if !matches!(ttype.as_str(), "TtLossCrossEntropy" | "TtLossNll") {
                    return loss::each(&ttype, &said, &target, reduction).map_err(shape);
                }
                let weights = match ops.iter().find(|o| o.role == "TotWeights").cloned() {
                    Some(w) => Some(self.operand(&w)?),
                    None => None,
                };
                if ttype == "TtLossNll" {
                    return loss::nll(id, &said, &target, weights.as_ref(), reduction, boolean);
                }
                let smoothing = loss::smoothing(self.setting(&ops, "LabelSmoothing", &ttype, id)?).map_err(shape)?;
                loss::cross_entropy(id, &said, &target, weights.as_ref(), smoothing, reduction, boolean)
            }
            // only a training drops (Language.md 8.14)
            "TtDropout" => {
                loss::dropped(self.setting(&ops, "DropoutProbability", &ttype, id)?).map_err(shape)?;
                self.operand(&need(single, "TotSingle")?)
            }
            "TtTensorOuter" => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                let mut data = Vec::with_capacity(a.data.len() * b.data.len());
                for x in &a.data {
                    for y in &b.data {
                        data.push(e(x.mul(y).map(Tens::scalar))?.data.remove(0));
                    }
                }
                Ok(Tens {
                    shape: [a.shape.clone(), b.shape.clone()].concat(),
                    data,
                })
            }
            // a change of coordinates is a definition: its value is its matrix, checked for its form (Language.md 8.3)
            "TtLinearMap" | "TtHomogeneousMap" => {
                let m = self.operand(&need(single, "TotSingle")?)?;
                if let Some(values) = m.data.iter().map(Elem::as_constant).collect::<Option<Vec<f64>>>() {
                    let homogeneous = ttype == "TtHomogeneousMap";
                    if homogeneous {
                        crate::frames::homogeneous_last_row(id, &m.shape, &values)?;
                    }
                    crate::frames::invertible(id, &m.shape, &values, homogeneous)?;
                }
                Ok(m)
            }
            "TtAffine" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let w = self.operand(&need(
                    Self::role(&ops, |r| r.starts_with("TotKernel")).cloned(),
                    "TotKernel",
                )?)?;
                matmul_fits(&x.shape, &w.shape).map_err(shape)?;
                let y = e(matmul(&x, &w))?;
                match Self::role(&ops, |r| r.starts_with("TotBias")).cloned() {
                    Some(b) => {
                        let b = self.operand(&b)?;
                        broadcast_fits(&y.shape, &b.shape).map_err(shape)?;
                        e(broadcast(&y, &b, T::add))
                    }
                    None => Ok(y),
                }
            }
            "TtNorm" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let kind = ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(k) => Some(k.clone()),
                    _ => None,
                });
                match kind.as_deref() {
                    None | Some("NoMatFrobenius" | "NoVecDefault" | "NoVec2") => {
                        // s √(Σ |xᵢ / s|²), s the largest modulus: the squares stay within the numbers
                        let largest = a
                            .data
                            .iter()
                            .map(|x| match x.complex() {
                                Some(z) => z.re.abs().max(z.im.abs()),
                                None => x.primal().map_or(0.0, f64::abs),
                            })
                            .fold(0.0_f64, f64::max);
                        let scale = (largest.is_finite() && largest > 0.0).then(|| T::constant(largest));
                        let s = match &scale {
                            Some(k) => sum_of(a.data.iter().map(|x| x.div(k)?.squared_modulus()))
                                .and_then(|s| s.apply(Func::Sqrt)?.mul(k)),
                            None => sum_of(a.data.iter().map(Elem::squared_modulus)).and_then(|s| s.apply(Func::Sqrt)),
                        }
                        .map_err(|m| MathError::at(text!("TtNorm: ${problem}", problem = @m), id))?;
                        Ok(Tens::scalar(s))
                    }
                    Some("NoVec1") => e(sum_of(a.data.iter().map(|x| x.apply(Func::Abs))).map(Tens::scalar)),
                    Some("NoVecInf") => {
                        let sizes: Result<Vec<T>, Text> = a.data.iter().map(|x| x.apply(Func::Abs)).collect();
                        e(sizes.and_then(|s| if s.is_empty() { Ok(T::constant(0.0)) } else { T::extremum(&s, true) }).map(Tens::scalar))
                    }
                    // the largest sum of the moduli of a column, of a row
                    Some(k @ ("NoMat1" | "NoMatInf")) if a.shape.len() == 2 && !a.data.is_empty() => {
                        let (r, c) = (a.shape[0], a.shape[1]);
                        let sizes: Result<Vec<T>, Text> = match k {
                            "NoMat1" => (0..c).map(|j| sum_of((0..r).map(|i| a.data[i * c + j].apply(Func::Abs)))).collect(),
                            _ => (0..r).map(|i| sum_of((0..c).map(|j| a.data[i * c + j].apply(Func::Abs)))).collect(),
                        };
                        e(sizes.and_then(|s| T::extremum(&s, true)).map(Tens::scalar))
                    }
                    Some(k) => Err(MathError::coded(
                        "E013",
                        text!(
                            "Transformation ${id} (TtNorm): norm ${kind} not supported",
                            id,
                            kind = k
                        ),
                        id,
                    )),
                }
            }
            "TtDiagExtract" | "TtMatrixUpperTriang" | "TtMatrixBandExtract" | "TtBlockMatrixExtr" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let [r, c] = a.shape[..] else {
                    return Err(shape(text!(
                        "a matrix is needed, shape ${shape}",
                        shape = format!("{:?}", a.shape)
                    )));
                };
                let ext = |entity: &str, field: &str| -> Option<i64> {
                    self.view
                        .record(entity, id)
                        .and_then(|x| x.get(field))
                        .and_then(|v| v.parse().ok())
                };
                let at = |i: usize, j: usize| a.data[i * c + j].clone();
                let zero = T::constant(0.0);
                match ttype.as_str() {
                    "TtDiagExtract" => {
                        let k = ext("moqui.math.DiagonalExtraction", "axisOffset").unwrap_or(0);
                        let data: Vec<T> = (0..r)
                            .filter_map(|i| {
                                let j = i as i64 + k;
                                (j >= 0 && (j as usize) < c).then(|| at(i, j as usize))
                            })
                            .collect();
                        Ok(Tens {
                            shape: vec![data.len()],
                            data,
                        })
                    }
                    "TtMatrixUpperTriang" | "TtMatrixBandExtract" => {
                        let (lo, hi) = if ttype == "TtMatrixUpperTriang" {
                            (0, c as i64)
                        } else {
                            let b = |f| {
                                ext("moqui.math.BandExtraction", f).ok_or_else(|| {
                                    MathError::at(
                                        text!("${operation}: ${role} is missing", operation = ttype, role = f),
                                        id,
                                    )
                                })
                            };
                            (b("lowerBand")?, b("upperBand")?)
                        };
                        let data = (0..r * c)
                            .map(|k| {
                                let d = (k % c) as i64 - (k / c) as i64;
                                if -lo <= d && d <= hi {
                                    at(k / c, k % c)
                                } else {
                                    zero.clone()
                                }
                            })
                            .collect();
                        Ok(Tens {
                            shape: vec![r, c],
                            data,
                        })
                    }
                    _ => {
                        let b = |f| {
                            ext("moqui.math.BlockMatrixExtraction", f)
                                .map(|v| v as usize)
                                .ok_or_else(|| {
                                    MathError::at(
                                        text!("${operation}: ${role} is missing", operation = ttype, role = f),
                                        id,
                                    )
                                })
                        };
                        let (r0, r1, c0, c1) = (
                            b("startRowBlock")?,
                            b("endRowBlock")?,
                            b("startColBlock")?,
                            b("endColBlock")?,
                        );
                        if r1 < r0 || c1 < c0 || r1 >= r || c1 >= c {
                            return Err(shape(text!(
                                "block ${block} outside ${rows}×${columns}",
                                block = format!("[{r0}..{r1}, {c0}..{c1}]"),
                                rows = r,
                                columns = c
                            )));
                        }
                        let data = (r0..=r1)
                            .flat_map(|i| (c0..=c1).map(move |j| (i, j)))
                            .map(|(i, j)| at(i, j))
                            .collect();
                        Ok(Tens {
                            shape: vec![r1 - r0 + 1, c1 - c0 + 1],
                            data,
                        })
                    }
                }
            }
            "TtTensorReLu"
            | "TtTensorGelu"
            | "TtTensorSilu"
            | "TtTensorSigmoid"
            | "TtLayerNorm"
            | "TtRMSNorm"
            | "TtScaledDotProductAttention"
            | "TtMultiHeadAttention"
            | "TtPositionalEncoding"
            | "TtRotaryEmbedding" => self.numeric_only(id, &ttype, &ops),
            "" => Err(MathError::coded(
                "E013",
                text!("Transformation ${id} has no type", id),
                id,
            )),
            other => Err(MathError::coded(
                "E013",
                text!(
                    "the reference executor does not run ${operation} (Transformation ${id})",
                    operation = other,
                    id
                ),
                id,
            )),
        }
    }

    fn variables(ops: &[OperandRef]) -> Vec<OperandRef> {
        ops.iter().filter(|o| o.role == "TotVariable").cloned().collect()
    }

    /// The value of a function with the arguments in the place of its variables (Language.md 8.11).
    fn function_value(&mut self, id: &str, function: &OperandRef, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        let variables = Self::variables(ops);
        let arguments: Vec<&OperandRef> = ops.iter().filter(|o| o.role == "TotArgument").collect();
        if variables.is_empty() && arguments.is_empty() {
            return self.operand(function);
        }
        if variables.len() != arguments.len() {
            return Err(MathError::coded(
                "E010",
                text!(
                    "Transformation ${id} (TtFunctionValue): ${variables} variables and ${arguments} arguments",
                    id,
                    variables = variables.len(),
                    arguments = arguments.len()
                ),
                id,
            ));
        }
        let mut values = Vec::new();
        for (v, a) in variables.iter().zip(arguments) {
            values.push((record_of(v, id)?, self.operand(a)?));
        }
        // the rule is computed apart: what it gives depends on these values
        let around = std::mem::take(&mut self.cache);
        let around_bits = std::mem::take(&mut self.bits);
        let before: Vec<_> = values
            .into_iter()
            .map(|(r, v)| (r.clone(), self.overrides.insert(r, v)))
            .collect();
        let value = self.operand(function);
        for (r, v) in before.into_iter().rev() {
            match v {
                Some(v) => self.overrides.insert(r, v),
                None => self.overrides.remove(&r),
            };
        }
        self.cache = around;
        self.bits = around_bits;
        value
    }

    /// The records that the value of an operand reads.
    fn reads_of(&self, o: &OperandRef) -> HashSet<String> {
        match &o.operand {
            Operand::Transformation(t) => self.view.reads(t),
            _ => HashSet::new(),
        }
    }

    /// What is read on the mesh of a weak form (Language.md 8.15): `u(a, b)`, an integral over a domain, its nodes.
    fn on_mesh(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        let Some(mesh) = self.mesh else {
            return Err(MathError::coded(
                "E013",
                text!("Transformation ${id} (${operation}): this engine has no mesh (MmsmFem does)", id, operation = ttype),
                id,
            ));
        };
        let arguments: Vec<&OperandRef> = ops.iter().filter(|o| o.role == "TotArgument").collect();
        if arguments.is_empty() {
            return Ok(Tens::from_f64(&mesh.whole(id)?));
        }
        let mut coordinates = Vec::new();
        for a in arguments {
            coordinates.push(self.operand(a)?);
        }
        let shape = coordinates.iter().map(|c| c.shape.clone()).max_by_key(Vec::len).unwrap_or_default();
        let count = shape.iter().product::<usize>();
        if coordinates.iter().any(|c| c.shape != shape && !c.shape.is_empty()) {
            return Err(MathError::coded("E014", text!("Transformation ${id} (${operation}): the coordinates have different sizes", id, operation = ttype), id));
        }
        let mut samples = Vec::new();
        for c in &coordinates {
            let of: Option<Vec<Vec<f64>>> = c.data.iter().map(Elem::samples).collect();
            samples.push(of.ok_or_else(|| {
                MathError::coded("E013", text!("Transformation ${id} (${operation}): the point of a field is an expression of the unknowns", id, operation = ttype), id)
            })?);
        }
        let of = |k: usize, i: usize| &samples[k][if samples[k].len() == 1 { 0 } else { i }];
        let mut out: Vec<T> = Vec::new();
        let mut components = None;
        for i in 0..count {
            let many = (0..samples.len()).map(|k| of(k, i).len()).max().unwrap_or(1);
            let points: Vec<Vec<f64>> =
                (0..samples.len()).map(|k| if of(k, i).len() == many { of(k, i).clone() } else { vec![of(k, i)[0]; many] }).collect();
            let (values, c) = mesh.at(id, &points)?;
            components = c;
            let width = c.unwrap_or(1);
            out.extend((0..width).map(|c| T::of_samples(values.iter().skip(c).step_by(width).copied().collect())));
        }
        Ok(Tens { shape: shape.into_iter().chain(components).collect(), data: out })
    }

    /// The matrix whose elements at the pairs of `index` are `k`, for a system with the right side `b` (Language.md 8.10).
    fn over_pairs(&self, index: &OperandRef, k: &TensorData, b: &TensorData) -> Result<Sparse, NoMatrix> {
        let set = match &index.operand {
            Operand::Tensor(set) if self.view.is_tuples(set) => set,
            _ => return Err(NoMatrix::Shape(text!("the operand TotIndex is not a tuple set"))),
        };
        let sizes = self.view.shape("moqui.math.Tensor", set).map_err(NoMatrix::Other)?;
        let pairs = self.view.tuple_positions(set).map_err(NoMatrix::Other)?;
        let [rows, columns] = sizes[..] else {
            return Err(NoMatrix::Shape(text!("a sparse matrix is over pairs, not over tuples of ${count}", count = sizes.len())));
        };
        if k.shape != [pairs.len()] {
            return Err(NoMatrix::Shape(text!(
                "${count} pairs, and values of shape ${shape}",
                count = pairs.len(),
                shape = format!("{:?}", k.shape)
            )));
        }
        if rows != columns {
            return Err(NoMatrix::Shape(text!("A must be square: it is ${rows} × ${cols}", rows, cols = columns)));
        }
        if !matches!(b.shape[..], [r] | [r, _] if r == rows) {
            return Err(NoMatrix::Shape(text!(
                "the right side of a system of ${rows} rows has the shape ${shape}",
                rows,
                shape = format!("{:?}", b.shape)
            )));
        }
        let elements: Vec<(usize, usize, f64)> = pairs.iter().zip(&k.data).map(|(p, v)| (p[0], p[1], *v)).collect();
        Sparse::new(rows, columns, &elements).map_err(NoMatrix::Shape)
    }

    /// The same evaluation in `f64`, for what reads `reads`: `E013` when an unknown without a value is among them.
    /// The functions of a distribution, element by element, and the draws from it (Language.md 8.4, M4).
    /// An operation on a signal sampled at equal steps (Language.md 8.4, M5).
    #[cfg(feature = "signal")]
    fn signal(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        use crate::signal::{self, Norm, Segments};
        let shape = |m: Text| MathError::coded("E014", m, id);
        let missing = |role: &str| {
            MathError::at(text!("${operation}: the operand ${role} is missing", operation = ttype, role), id)
        };
        // the right operand says its kind too: TotRightVector, TotRightTensor
        let given = |role: &str| ops.iter().find(|o| o.role == role || role == "TotRight" && o.role.starts_with(role));
        let chosen = ops.iter().find_map(|o| match &o.operand {
            Operand::Enum(k) => Some(k.as_str()),
            _ => None,
        });
        let x = self.operand(given("TotSingle").ok_or_else(|| missing("TotSingle"))?)?;
        let uneven = |m: Text| {
            MathError::coded(
                "E026",
                text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @m),
                id,
            )
        };
        let whole = |v: f64| if v.fract() == 0.0 && v >= 0.0 { v as usize } else { 0 };
        if ttype == "TtFrequencies" {
            let step = signal::step(&x).map_err(uneven)?;
            let n = self.param(ops, "FrequenciesLength")?.map_or(x.data.len(), whole);
            return signal::frequencies(step, n).map_err(shape);
        }
        if ttype == "TtConvolution" {
            let y = self.operand(given("TotRight").ok_or_else(|| missing("TotRight"))?)?;
            return signal::convolve(&x, &y, chosen.unwrap_or("CmFull")).map_err(shape);
        }
        let axis = match ttype {
            "TtPowerSpectrum" | "TtAutocorrelation" => 0,
            _ => axis_at(self.setting(ops, "FourierDim", ttype, id)?, x.shape.len(), "FourierDim").map_err(shape)?,
        };
        // the abscissas, checked, give the step
        let mut step = None;
        if let Some(at) = given("TotAbscissas") {
            let t = self.operand(at)?;
            if x.shape.get(axis) != Some(&t.data.len()) {
                return Err(shape(text!(
                    "${count} abscissas for a signal of shape ${shape}",
                    count = t.data.len(),
                    shape = format!("{:?}", x.shape)
                )));
            }
            step = Some(signal::step(&t).map_err(uneven)?);
        }
        let window = |name: &str, n: usize, periodic: bool| {
            signal::window(name, n, periodic).ok_or_else(|| shape(text!("${window} is not a window", window = name)))
        };
        match ttype {
            "TtAutocorrelation" => {
                signal::autocorrelation(&x, whole(self.setting(ops, "AutocorrelationLags", ttype, id)?)).map_err(shape)
            }
            "TtTaper" => {
                let periodic = self.setting(ops, "TaperPeriodic", ttype, id)? != 0.0;
                let w = window(chosen.ok_or_else(|| missing("TotEnumValue"))?, x.shape[axis], periodic)?;
                signal::taper(&x, axis, &w).map_err(shape)
            }
            "TtPowerSpectrum" => {
                let step = match (step, given("TotStep")) {
                    (Some(step), None) => step,
                    (None, Some(o)) => match self.operand(o)?.data.as_slice() {
                        [v] => v.as_constant().ok_or_else(|| shape(text!("a transform of expressions of the unknowns")))?,
                        _ => return Err(shape(text!("the step between two samples is one number"))),
                    },
                    _ => return Err(shape(text!("a density of power takes the abscissas or the step, one of the two"))),
                };
                let how = Segments {
                    length: self.param(ops, "SpectrumLength")?.map_or(x.data.len(), whole),
                    overlap: whole(self.setting(ops, "SpectrumOverlap", ttype, id)?),
                    detrend: self.setting(ops, "SpectrumDetrend", ttype, id)? != 0.0,
                };
                // the length is checked before the window is built
                let w = window(chosen.unwrap_or("WkHann"), how.length.min(x.data.len()), true)?;
                signal::power(&x, step, how, &w).map_err(shape)
            }
            _ => {
                let norm = chosen.unwrap_or("FnBackward");
                let norm = Norm::of(norm).ok_or_else(|| shape(text!("${norm} is not a normalization of a transform", norm)))?;
                match ttype {
                    "TtRealFourier" => signal::real_fourier(&x, axis, norm),
                    "TtInverseRealFourier" => {
                        let length = whole(self.setting(ops, "FourierLength", ttype, id)?);
                        signal::inverse_real_fourier(&x, axis, length, norm)
                    }
                    _ => signal::fourier(&x, axis, ttype == "TtInverseFourier", norm),
                }
                .map_err(shape)
            }
        }
    }

    /// The generator of an operation that draws: its seed, the value `seed`, and its stream, the `TotStream`
    /// operand or 0, each a whole number from 0 to 2⁵³, not those of another operation of the run (Language.md 8.4, M4).
    /// The gated delta rule of `gated_delta_net`, token by token, with its derivative (Language.md 8.4, 2-bis e).
    /// Apart from the match of the operations: its frame stays small.
    #[inline(never)]
    fn delta_rule(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        let shape = |m: Text| MathError::coded("E014", m, id);
        let roles = [
            "TotSingle",
            "TotKeyTensor",
            "TotValueTensor",
            "TotDeltaBeta",
            "TotDeltaAlpha",
            "TotDeltaTimeBias",
            "TotDecayRate",
            "TotGate",
            "TotKernel",
            "TotInitialState",
        ];
        let mut given: Vec<Option<Tens<T>>> = Vec::new();
        for r in roles {
            let found = ops.iter().find(|o| if r == "TotKernel" { o.role.starts_with(r) } else { o.role == r }).cloned();
            given.push(match found {
                Some(o) => Some(self.operand(&o)?),
                None if r == "TotInitialState" => None,
                None => {
                    return Err(MathError::at(text!("${operation}: the operand ${role} is missing", operation = ttype, role = r), id));
                }
            });
        }
        let s0 = given.pop().flatten();
        let mut given = given.into_iter().flatten();
        let mut next = || given.next().ok_or_else(|| MathError::at(text!("${operation}: the operand ${role} is missing", operation = ttype, role = "TotSingle"), id));
        let (q, k, v, b, a, d, decay, z, w) = (next()?, next()?, next()?, next()?, next()?, next()?, next()?, next()?, next()?);
        let silu = !ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "GdgSigmoid"));
        let state_out = ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "RoState"));
        let (t, hk, width) = match q.shape.as_slice() {
            [t, h, d] => (*t, *h, *d),
            _ => (0, 0, 0),
        };
        let hv = v.shape.get(1).copied().unwrap_or(0);
        let fits = width > 0
            && hk > 0
            && hv % hk == 0
            && k.shape == q.shape
            && v.shape == [t, hv, width]
            && z.shape == v.shape
            && b.shape == [t, hv]
            && a.shape == [t, hv]
            && d.shape == [hv]
            && decay.shape == [hv]
            && w.shape == [width]
            && s0.as_ref().is_none_or(|s| s.shape == [hv, width, width]);
        if !fits {
            let shapes: Vec<String> = [&q, &k, &v, &b, &a, &d, &decay, &z, &w].iter().map(|x| format!("{:?}", x.shape)).collect();
            return Err(shape(text!(
                "`${operation}`: operands of shapes ${shapes} are not q, k ∈ ℝ^{T×H_k×D}, v, z ∈ ℝ^{T×H_v×D}, b, a ∈ ℝ^{T×H_v}, d, A ∈ ℝ^{H_v}, w ∈ ℝ^D and S₀ ∈ ℝ^{H_v×D×D}, H_v a multiple of H_k",
                operation = ttype,
                shapes = shapes.join(", ")
            )));
        }
        let eps = self.setting(ops, "GatedDeltaEps", ttype, id)?;
        let scale = self.param(ops, "GatedDeltaScale")?.unwrap_or(1.0 / (width as f64).sqrt());
        if eps <= 0.0 || scale <= 0.0 {
            return Err(shape(text!("`${operation}`: `eps` and `scale` are greater than 0", operation = ttype)));
        }
        let rule = || -> Result<Tens<T>, Text> {
            let c = T::constant;
            // x / √(Σ x² + ε)
            let unit = |x: &[T]| -> Result<Vec<T>, Text> {
                let n = sum_of(x.iter().map(|e| e.mul(e)))?.add(&c(eps))?.apply(Func::Sqrt)?;
                x.iter().map(|e| e.div(&n)).collect()
            };
            let mut out = vec![c(0.0); t * hv * width];
            let mut states = Vec::with_capacity(hv * width * width);
            for h in 0..hv {
                let kh = h % hk;
                let mut st: Vec<T> = match &s0 {
                    Some(s) => s.data[h * width * width..(h + 1) * width * width].to_vec(),
                    None => vec![c(0.0); width * width],
                };
                for ti in 0..t {
                    let at = |x: &Tens<T>, heads: usize, head: usize| x.data[(ti * heads + head) * width..(ti * heads + head + 1) * width].to_vec();
                    let (qh, kk) = (unit(&at(&q, hk, kh))?, unit(&at(&k, hk, kh))?);
                    let vv = at(&v, hv, h);
                    let beta = sigmoid(&b.data[ti * hv + h])?;
                    // exp(softplus(a + d) · A)
                    // softplus as (x + |x|)/2 + ln(1 + e^{−|x|}), which no x takes out of the numbers
                    let x = a.data[ti * hv + h].add(&d.data[h])?;
                    let m = x.apply(Func::Abs)?;
                    let softplus = x.add(&m)?.mul(&c(0.5))?.add(&c(0.0).sub(&m)?.apply(Func::Exp)?.apply(Func::Log1p)?)?;
                    let gamma = softplus.mul(&decay.data[h])?.apply(Func::Exp)?;
                    for e in st.iter_mut() {
                        *e = e.mul(&gamma)?;
                    }
                    let mut o = Vec::with_capacity(width);
                    let mut delta = Vec::with_capacity(width);
                    for j in 0..width {
                        let ks = sum_of((0..width).map(|i| st[i * width + j].mul(&kk[i])))?;
                        delta.push(vv[j].sub(&ks)?.mul(&beta)?);
                    }
                    for i in 0..width {
                        for j in 0..width {
                            st[i * width + j] = st[i * width + j].add(&kk[i].mul(&delta[j])?)?;
                        }
                    }
                    for j in 0..width {
                        o.push(sum_of((0..width).map(|i| st[i * width + j].mul(&qh[i])))?.mul(&c(scale))?);
                    }
                    let rms = sum_of(o.iter().map(|e| e.mul(e)))?.div(&c(width as f64))?.add(&c(eps))?.apply(Func::Sqrt)?;
                    let gate = at(&z, hv, h);
                    for j in 0..width {
                        let g = if silu { gate[j].mul(&sigmoid(&gate[j])?)? } else { sigmoid(&gate[j])? };
                        out[(ti * hv + h) * width + j] = o[j].div(&rms)?.mul(&w.data[j])?.mul(&g)?;
                    }
                }
                states.extend(st);
            }
            Ok(if state_out {
                Tens { shape: vec![hv, width, width], data: states }
            } else {
                Tens { shape: vec![t, hv, width], data: out }
            })
        };
        rule().map_err(shape)
    }

    #[cfg(feature = "probability")]
    fn draws_of(&mut self, id: &str, seed: &Tens<T>, ops: &[OperandRef]) -> Result<crate::probability::Draws, MathError> {
        let shape = |m: Text| MathError::coded("E014", m, id);
        let whole = |t: &Tens<T>| match t.data.as_slice() {
            [x] => x
                .as_constant()
                .filter(|x| x.fract() == 0.0 && (0.0..=2f64.powi(53)).contains(x))
                .map(|x| x as u64),
            _ => None,
        }
        .ok_or_else(|| shape(text!("the seed and the stream of random numbers are whole numbers from 0 to 2^53")));
        let seed = whole(seed)?;
        let stream = match ops.iter().find(|o| o.role == "TotStream") {
            Some(s) => whole(&self.operand(s)?)?,
            None => 0,
        };
        if let Some(other) = self.view.draws_from(seed, stream, id) {
            return Err(shape(text!(
                "the seed ${seed} with the stream ${stream} is also that of ${other}: the two would draw the same numbers, give each its `stream`",
                seed,
                stream,
                other
            )));
        }
        Ok(crate::probability::Draws::new(seed, stream))
    }

    #[cfg(feature = "probability")]
    fn probability(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        use crate::probability::{Kind, Law};
        let shape = |m: Text| MathError::coded("E014", m, id);
        let missing = |role: &str| {
            MathError::at(
                text!("${operation}: the operand ${role} is missing", operation = ttype, role),
                id,
            )
        };
        let kind = ops
            .iter()
            .find_map(|o| match &o.operand {
                Operand::Enum(k) => Kind::of(k),
                _ => None,
            })
            .ok_or_else(|| missing("TotEnumValue"))?;
        let mut parameters = Vec::new();
        for o in ops.iter().filter(|o| o.role == "TotDistributionParameter") {
            parameters.push(self.operand(o)?);
        }
        if parameters.len() != kind.parameters() {
            return Err(shape(text!(
                "the distribution takes ${count} parameters, not ${given}",
                count = kind.parameters(),
                given = parameters.len()
            )));
        }
        let single = ops.iter().find(|o| o.role == "TotSingle").ok_or_else(|| missing("TotSingle"))?;
        let x = self.operand(single)?;
        let mut out_shape = match ttype {
            "TtRandom" => self.params(ops, "RandomShape")?.iter().map(|n| n.max(0.0) as usize).collect(),
            _ => x.shape.clone(),
        };
        // without `RandomShape`, a draw for each element of the parameters
        let drawn = !out_shape.is_empty();
        for p in &parameters {
            let both = crate::tensor::broadcast_shape(&out_shape, &p.shape)
                .map_err(|e| MathError::coded("E014", e, id))?;
            if ttype == "TtRandom" && drawn && both != out_shape {
                return Err(shape(text!(
                    "a parameter of shape ${parameter} for draws of shape ${shape}",
                    parameter = format!("{:?}", p.shape),
                    shape = format!("{out_shape:?}")
                )));
            }
            out_shape = both;
        }
        let count: usize = out_shape.iter().product();
        let like = Tens { shape: out_shape.clone(), data: vec![T::constant(0.0); count] };
        let spread = |t: &Tens<T>| broadcast(&like, t, |_, v| Ok(v.clone())).map_err(shape);
        // one law for all where its parameters are numbers
        let single_law = match parameters.iter().all(|p| p.data.len() == 1) {
            true => {
                let p: Vec<T> = parameters.iter().map(|p| p.data[0].clone()).collect();
                Some(Law::new(kind, &p).map_err(shape)?)
            }
            false => None,
        };
        let spread_parameters = match single_law {
            Some(_) => Vec::new(),
            None => parameters.iter().map(spread).collect::<Result<Vec<_>, _>>()?,
        };
        let law = |i: usize| match &single_law {
            Some(l) => Ok(l.clone()),
            None => Law::new(kind, &spread_parameters.iter().map(|p| p.data[i].clone()).collect::<Vec<T>>()),
        };
        let data = if ttype == "TtRandom" {
            let mut draws = self.draws_of(id, &x, ops)?;
            (0..count).map(|i| draws.draw(&law(i)?)).collect::<Result<Vec<T>, Text>>()
        } else {
            let upper = match ttype {
                "TtProbabilityDensity" => self.setting(ops, "DensityLog", ttype, id)?,
                "TtCumulativeProbability" => self.setting(ops, "CumulativeUpper", ttype, id)?,
                _ => self.setting(ops, "InverseUpper", ttype, id)?,
            } != 0.0;
            let x = spread(&x)?;
            (0..count)
                .map(|i| match ttype {
                    "TtProbabilityDensity" => law(i)?.density(&x.data[i], upper),
                    "TtCumulativeProbability" => law(i)?.cumulative(&x.data[i], upper),
                    _ => law(i)?.inverse(&x.data[i], upper),
                })
                .collect()
        };
        Ok(Tens { shape: out_shape, data: data.map_err(shape)? })
    }

    fn in_f64(&self, reads: &HashSet<String>, unknown: impl Fn() -> Text) -> Result<Eval<'v, 'a, f64>, MathError> {
        let mut numbers: Eval<'v, 'a, f64> = Eval::new(self.view);
        (numbers.stop, numbers.linalg, numbers.max_bytes, numbers.mesh) = (self.stop.clone(), self.linalg, self.max_bytes, self.mesh);
        for (r, v) in self.overrides.iter().filter(|(r, _)| reads.contains(*r)) {
            let v = v.to_f64().ok_or_else(|| MathError::coded("E013", unknown(), r))?;
            numbers.overrides.insert(r.clone(), Tens::from_f64(&v));
        }
        Ok(numbers)
    }

    /// `∫_a^b e dx` by adaptive quadrature (Language.md 8.12). The limits may be vectors, where a function of scalars is
    /// applied element by element: all the elements are integrated together, each with its own `x`.
    pub(crate) fn integrate(&mut self, id: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        let fail = |m: Text| MathError::coded("E025", m, id);
        let role = |r: &str| {
            ops.iter().find(|o| o.role == r).ok_or_else(|| {
                MathError::at(
                    text!(
                        "${operation}: the operand ${role} is missing",
                        operation = "TtIntegral",
                        role = r
                    ),
                    id,
                )
            })
        };
        let (integrand, variable) = (role("TotSingle")?, record_of(role("TotVariable")?, id)?);
        let (a, b) = (
            self.operand(role("TotLowerLimit")?)?,
            self.operand(role("TotUpperLimit")?)?,
        );
        let tolerance = Tolerance {
            relative: self.setting(ops, "IntegralTolRel", "TtIntegral", id)?,
            absolute: self.setting(ops, "IntegralTolAbs", "TtIntegral", id)?,
            subdivisions: self.setting(ops, "IntegralSubdivisions", "TtIntegral", id)? as usize,
        };
        let shape = crate::tensor::broadcast_shape(&a.shape, &b.shape).map_err(|e| MathError::coded("E014", e, id))?;
        let count: usize = shape.iter().product();
        let spread = |t: &Tens<T>| -> Vec<T> {
            match t.data.len() {
                1 => vec![t.data[0].clone(); count],
                _ => t.data.clone(),
            }
        };
        let (a, b) = (spread(&a), spread(&b));
        // −1, 0 or 1 for −∞, a number, ∞: one for all the elements
        let kind = |limit: &[T]| -> Result<i32, MathError> {
            let of = |x: &T| match x.parts()[0] {
                v if v.is_infinite() => v.signum() as i32,
                _ => 0,
            };
            let first = limit.first().map_or(0, &of);
            match limit.iter().all(|x| of(x) == first) {
                true => Ok(first),
                false => Err(fail(text!(
                    "Transformation ${id} (TtIntegral): the limits of the elements are finite for some and infinite for others",
                    id
                ))),
            }
        };
        let limits = (kind(&a)?, kind(&b)?);
        if limits.0 == limits.1 && limits.0 != 0 {
            return Ok(Tens {
                shape,
                data: vec![T::constant(0.0); count],
            });
        }
        // [a, b] as a + (b − a) u; a half-line from its finite end c as c ± u/(1 − u); the whole line from 0 both ways.
        // Each piece: its end c, its direction, and the sign of its part of the integral
        let origin = || vec![T::constant(0.0); count];
        let pieces: Vec<(Vec<T>, f64, f64)> = match limits {
            (0, 0) => Vec::new(),
            (0, up) => vec![(a.clone(), up as f64, up as f64)],
            (low, 0) => vec![(b.clone(), low as f64, -low as f64)],
            (_, up) => vec![(origin(), 1.0, up as f64), (origin(), -1.0, up as f64)],
        };
        // what depends on the variable is computed again at each point, the rest once; what the evaluation had of it,
        // with the value of the symbol outside the integral, comes back at the end
        let dependent = self.dependent_on(integrand, &variable)?;
        let before: Vec<Option<Tens<T>>> = dependent.iter().map(|t| self.forget(t)).collect();
        let outside = self.overrides.remove(&variable);
        let mut sample = |piece: usize, u: f64| -> Result<Vec<T>, MathError> {
            let one = |m: Text| MathError::at(m, id);
            let (mut x, mut weight) = (Vec::with_capacity(count), Vec::with_capacity(count));
            for i in 0..count {
                let (xi, wi) = match pieces.get(piece) {
                    None => {
                        let width = b[i].sub(&a[i]).map_err(one)?;
                        let step = width.mul(&T::constant(u)).map_err(one)?;
                        (a[i].add(&step).map_err(one)?, width)
                    }
                    Some((end, direction, sign)) => {
                        let step = T::constant(direction * u / (1.0 - u));
                        let w = sign / ((1.0 - u) * (1.0 - u));
                        (end[i].add(&step).map_err(one)?, T::constant(w))
                    }
                };
                x.push(xi);
                weight.push(wi);
            }
            let at = x.clone();
            self.overrides.insert(
                variable.clone(),
                Tens {
                    shape: shape.clone(),
                    data: x,
                },
            );
            for t in dependent.iter() {
                self.forget(t);
            }
            let value = self.operand(integrand)?;
            if value.data.len() != 1 && value.shape != shape {
                return Err(MathError::coded(
                    "E014",
                    text!(
                        "Transformation ${id} (TtIntegral): an integrand of shape ${shape}, not a scalar",
                        id,
                        shape = format!("{:?}", value.shape)
                    ),
                    id,
                ));
            }
            let mut out = Vec::with_capacity(count);
            for (i, (v, w)) in spread(&value).iter().zip(&weight).enumerate() {
                let term = v.mul(w).map_err(one)?;
                if term.parts().iter().any(|p| !p.is_finite()) {
                    return Err(fail(text!(
                        "Transformation ${id} (TtIntegral): the integrand has no finite value at ${point}",
                        id,
                        point = at[i].parts()[0]
                    )));
                }
                out.push(term);
            }
            Ok(out)
        };
        let value = quadrature::integrate(pieces.len().max(1), tolerance, &mut sample);
        for (t, v) in dependent.iter().zip(before) {
            match v {
                Some(v) => self.cache.insert(t.clone(), v),
                None => self.forget(t),
            };
        }
        match outside {
            Some(v) => self.overrides.insert(variable, v),
            None => self.overrides.remove(&variable),
        };
        let data = value?.map_err(|u| fail(quadrature::unreached_text(id, &u)))?;
        Ok(Tens { shape, data })
    }

    /// `Σ_{k=a}^b e`, `Π_{k=a}^b e` (Language.md 8.13): the term computed for each whole number of the variable.
    /// `max_i e`, `min_i e` over the whole numbers from a to b, and `max{e : a ≤ x ≤ b}`, `min{…}` over an interval: 2000
    /// equal steps, then the golden section between the steps around the best one (Language.md 2.5).
    fn extremum(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        let role = |r: &str| {
            ops.iter()
                .find(|o| o.role == r)
                .ok_or_else(|| MathError::at(text!("${operation}: the operand ${role} is missing", operation = ttype, role = r), id))
        };
        let bad = |problem: Text| {
            MathError::coded("E014", text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @problem), id)
        };
        let whole = matches!(ttype, "TtRangeMax" | "TtRangeMin");
        let largest = matches!(ttype, "TtRangeMax" | "TtIntervalMax");
        let (term, variable) = (role("TotSingle")?, record_of(role("TotVariable")?, id)?);
        let mut limits = [0f64; 2];
        for (limit, name) in limits.iter_mut().zip(["TotLowerLimit", "TotUpperLimit"]) {
            let value = self.operand(role(name)?)?;
            let known = match &value.data[..] {
                [x] => x.as_constant(),
                _ => None,
            };
            *limit = known
                .filter(|x| x.is_finite() && (!whole || x.fract() == 0.0))
                .ok_or_else(|| {
                    let given = known.map_or_else(|| format!("{:?}", value.shape), |x| x.to_string());
                    bad(text!("the limits are known finite numbers, whole for the positions, given ${given}", given))
                })?;
        }
        let [a, b] = limits;
        if a > b {
            return Err(bad(text!("the lower limit ${low} is above the upper one ${high}", low = a, high = b)));
        }
        let dependent = self.dependent_on(term, &variable)?;
        let before: Vec<Option<Tens<T>>> = dependent.iter().map(|t| self.forget(t)).collect();
        let outside = self.overrides.remove(&variable);
        let mut run = || -> Result<T, MathError> {
            // the value at x, as a number to make as large as possible
            let mut at = |x: f64| -> Result<(f64, T), MathError> {
                if self.stop.as_ref().is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed)) {
                    return Err(MathError::new("run stopped"));
                }
                self.overrides.insert(variable.clone(), Tens::scalar(T::constant(x)));
                for t in dependent.iter() {
                    self.forget(t);
                }
                let value = self.operand(term)?;
                let [only] = &value.data[..] else {
                    return Err(bad(text!("the term is a scalar for each value of the variable, given ${shape}", shape = format!("{:?}", value.shape))));
                };
                let score = only.parts()[0];
                if score.is_nan() {
                    return Err(bad(text!("the term is not a number at ${x}", x)));
                }
                Ok((if largest { score } else { -score }, only.clone()))
            };
            let steps = if whole { (b - a) as usize } else { 2000 };
            let step = if steps == 0 { 0.0 } else { (b - a) / steps as f64 };
            let mut best = (0usize, at(a)?);
            for k in 1..=steps {
                let x = if k == steps { b } else { a + step * k as f64 };
                let found = at(x)?;
                if found.0 > best.1.0 {
                    best = (k, found);
                }
            }
            if whole || steps == 0 {
                return Ok(best.1.1);
            }
            // the golden section between the steps on the two sides of the best one
            let (mut lo, mut hi) = (a + step * best.0.saturating_sub(1) as f64, (a + step * (best.0 + 1) as f64).min(b));
            let ratio = (5f64.sqrt() - 1.0) / 2.0;
            let (mut x1, mut x2) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
            let (mut f1, mut f2) = (at(x1)?, at(x2)?);
            for _ in 0..200 {
                if hi - lo <= (b - a) * 1e-12 {
                    break;
                }
                if f1.0 >= f2.0 {
                    (hi, x2, f2) = (x2, x1, f1);
                    x1 = hi - ratio * (hi - lo);
                    f1 = at(x1)?;
                } else {
                    (lo, x1, f1) = (x1, x2, f2);
                    x2 = lo + ratio * (hi - lo);
                    f2 = at(x2)?;
                }
            }
            let inside = if f1.0 >= f2.0 { f1 } else { f2 };
            Ok(if inside.0 > best.1.0 { inside.1 } else { best.1.1 })
        };
        let found = run();
        for (t, v) in dependent.iter().zip(before) {
            match v {
                Some(v) => self.cache.insert(t.clone(), v),
                None => self.forget(t),
            };
        }
        match outside {
            Some(v) => self.overrides.insert(variable, v),
            None => self.overrides.remove(&variable),
        };
        Ok(Tens::scalar(found?))
    }

    fn range(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        let role = |r: &str| {
            ops.iter()
                .find(|o| o.role == r)
                .ok_or_else(|| MathError::at(text!("${operation}: the operand ${role} is missing", operation = ttype, role = r), id))
        };
        let bad = |problem: Text| {
            MathError::coded("E014", text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @problem), id)
        };
        let (term, variable) = (role("TotSingle")?, record_of(role("TotVariable")?, id)?);
        let mut limits = [0i64; 2];
        for (limit, name) in limits.iter_mut().zip(["TotLowerLimit", "TotUpperLimit"]) {
            let value = self.operand(role(name)?)?;
            let known = match &value.data[..] {
                [x] => x.as_constant(),
                _ => None,
            };
            *limit = known
                .filter(|x| x.fract() == 0.0 && x.abs() < 9e15)
                .map(|x| x as i64)
                .ok_or_else(|| {
                    let given = known.map_or_else(|| format!("{:?}", value.shape), |x| x.to_string());
                    bad(text!("the limits of a sum are known whole numbers, given ${given}", given))
                })?;
        }
        let dependent = self.dependent_on(term, &variable)?;
        let before: Vec<Option<Tens<T>>> = dependent.iter().map(|t| self.forget(t)).collect();
        let outside = self.overrides.remove(&variable);
        let sum = ttype == "TtRangeSum";
        let mut run = || -> Result<Option<Tens<T>>, MathError> {
            let mut total: Option<Tens<T>> = None;
            for k in limits[0]..=limits[1] {
                if self.stop.as_ref().is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed)) {
                    return Err(MathError::new("run stopped"));
                }
                self.overrides.insert(variable.clone(), Tens::scalar(T::constant(k as f64)));
                for t in dependent.iter() {
                    self.forget(t);
                }
                let value = self.operand(term)?;
                total = Some(match total {
                    None => value,
                    Some(mut total) => {
                        if total.shape != value.shape {
                            return Err(bad(text!(
                                "the terms have different shapes, ${first} and ${other}",
                                first = format!("{:?}", total.shape),
                                other = format!("{:?}", value.shape)
                            )));
                        }
                        for (t, v) in total.data.iter_mut().zip(&value.data) {
                            *t = if sum { t.add(v) } else { t.mul(v) }.map_err(|m| MathError::at(m, id))?;
                        }
                        total
                    }
                });
            }
            Ok(total)
        };
        let total = run();
        for (t, v) in dependent.iter().zip(before) {
            match v {
                Some(v) => self.cache.insert(t.clone(), v),
                None => self.forget(t),
            };
        }
        match outside {
            Some(v) => self.overrides.insert(variable, v),
            None => self.overrides.remove(&variable),
        };
        Ok(total?.unwrap_or_else(|| Tens::scalar(T::constant(if sum { 0.0 } else { 1.0 }))))
    }

    /// The transformations to compute for `integrand` whose value depends on the record `variable`.
    fn dependent_on(&mut self, integrand: &OperandRef, variable: &str) -> Result<Rc<[String]>, MathError> {
        let Operand::Transformation(t) = &integrand.operand else {
            return Ok(Rc::new([]));
        };
        let key = (t.clone(), variable.to_string());
        if let Some(known) = self.dependents.get(&key) {
            return Ok(known.clone());
        }
        // also those inside an integral or a sum of the integrand, which reads `variable` too: `∫_0^1 ∫_0^1 x² y dy dx`
        let (mut open, mut seen) = (vec![t.clone()], HashSet::new());
        while let Some(t) = open.pop() {
            if seen.insert(t.clone()) {
                open.extend(self.view.dependencies(&t));
            }
        }
        let found: Rc<[String]> = seen.into_iter().filter(|t| self.view.reads(t).contains(variable)).collect();
        self.dependents.insert(key, found.clone());
        Ok(found)
    }

    /// The value of `function` in the numbers `U`: everything put in the place of a record goes through `lift`, and
    /// the variables through `seed`, with the element and the orders that are of the variable.
    pub(crate) fn in_numbers<U: Elem>(
        &mut self,
        id: &str,
        function: &OperandRef,
        variables: &[OperandRef],
        lift: impl Fn(&T) -> U,
        seed: impl Fn(usize, &T, &[bool]) -> U,
    ) -> Result<Tens<U>, MathError> {
        let over = |t: &Tens<T>, f: &dyn Fn(&T) -> U| Tens {
            shape: t.shape.clone(),
            data: t.data.iter().map(f).collect(),
        };
        let mut walk: Eval<'v, 'a, U> = Eval::new(self.view);
        (walk.stop, walk.linalg, walk.max_bytes, walk.mesh) = (self.stop.clone(), self.linalg, self.max_bytes, self.mesh);
        walk.overrides = self
            .overrides
            .iter()
            .map(|(r, v)| (r.clone(), over(v, &lift)))
            .collect();
        let records = records_of(variables, id)?;
        for (v, r) in variables.iter().zip(&records) {
            let directions: Vec<bool> = records.iter().map(|x| x == r).collect();
            let value = self.operand(v)?;
            walk.overrides
                .insert(
                    r.clone(),
                    Tens {
                        shape: value.shape.clone(),
                        data: value.data.iter().enumerate().map(|(i, x)| seed(i, x, &directions)).collect(),
                    },
                );
        }
        walk.opaque = self.opaque.take();
        let value = walk.operand(function);
        self.opaque = walk.opaque.take();
        value
    }

    /// The activations of an expression of the unknowns: forms that stay finite, with their derivatives, for any x.
    fn activation(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Option<Tens<T>>, MathError> {
        if !matches!(ttype, "TtTensorReLu" | "TtTensorGelu" | "TtTensorSilu" | "TtTensorSigmoid") {
            return Ok(None);
        }
        let Some(single) = ops.iter().find(|o| o.role == "TotSingle") else {
            return Ok(None);
        };
        let x = self.operand(single)?;
        if x.data.iter().all(|x| x.as_constant().is_some()) {
            return Ok(None);
        }
        let half = T::constant(0.5);
        // (1 + g(u)) / 2
        let gate = |u: T, g: Func| u.apply(g)?.mul(&half)?.add(&half);
        // σ(x) = (1 + tanh(x/2)) / 2
        let sigmoid = |x: &T| gate(x.mul(&half)?, Func::Tanh);
        let tanh = ttype == "TtTensorGelu" && self.setting(ops, "GeluApproximate", ttype, id)? != 0.0;
        let one = |x: &T| match ttype {
            "TtTensorReLu" => T::extremum(&[T::constant(0.0), x.clone()], true),
            "TtTensorSigmoid" => sigmoid(x),
            "TtTensorSilu" => x.mul(&sigmoid(x)?),
            _ if tanh => {
                let cube = x.powf(3.0)?.mul(&T::constant(0.044715))?;
                let u = x.add(&cube)?.mul(&T::constant((2.0 / std::f64::consts::PI).sqrt()))?;
                x.mul(&gate(u, Func::Tanh)?)
            }
            _ => x.mul(&gate(x.mul(&T::constant(std::f64::consts::FRAC_1_SQRT_2))?, Func::Erf)?),
        };
        x.map(one).map(Some).map_err(|m| {
            MathError::coded(
                "E013",
                text!("Transformation ${id} (${operation}): ${problem}", id, operation = ttype, problem = @m),
                id,
            )
        })
    }

    /// Operations computed on numbers only (their operands must not depend on the unknowns).
    fn numeric_only(&mut self, id: &str, ttype: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        if let Some(v) = self.activation(id, ttype, ops)? {
            return Ok(v);
        }
        let mut by_role: HashMap<String, TensorData> = HashMap::new();
        for o in ops {
            if matches!(o.operand, Operand::Enum(_)) {
                continue;
            }
            let v = self.operand(o)?;
            let n = v.to_f64().ok_or_else(|| {
                MathError::coded(
                    "E013",
                    text!(
                        "${operation} of an expression of the unknowns is not supported",
                        operation = ttype
                    ),
                    id,
                )
            })?;
            by_role.insert(o.role.clone(), n);
        }
        let x = by_role
            .get("TotSingle")
            .or_else(|| {
                by_role
                    .iter()
                    .find(|(r, _)| r.contains("Input") || r.contains("Query"))
                    .map(|(_, v)| v)
            })
            .cloned()
            .ok_or_else(|| {
                MathError::at(
                    text!("${operation}: the operand TotSingle is missing", operation = ttype),
                    id,
                )
            })?;
        let kernel = by_role
            .iter()
            .find(|(r, _)| r.starts_with("TotKernel"))
            .map(|(_, v)| v.clone());
        let bias = by_role
            .iter()
            .find(|(r, _)| r.starts_with("TotBias"))
            .map(|(_, v)| v.clone());
        let eps = |def: &str| -> Result<f64, MathError> {
            self.param(ops, def)?
                .or_else(|| self.view.default_of(def))
                .ok_or_else(|| {
                    MathError::at(
                        text!(
                            "${operation}: ${parameter} not given and without a default in the seed",
                            operation = ttype,
                            parameter = def
                        ),
                        id,
                    )
                })
        };
        let out = match ttype {
            "TtTensorReLu" => Ok(crate::tensor::relu(&x)),
            "TtTensorGelu" => match eps("GeluApproximate")? as i64 {
                0 => Ok(crate::tensor::gelu_exact(&x)),
                _ => Ok(crate::tensor::gelu_tanh(&x)),
            },
            "TtPositionalEncoding" => crate::decomp::positional_encoding(&x, eps("PositionalEncodingMaxTimescale")?),
            "TtRotaryEmbedding" => crate::decomp::rotary_embedding(&x, eps("RopeTheta")?),
            "TtMultiHeadAttention" => {
                let role = |r: &str| {
                    by_role.get(r).ok_or_else(|| {
                        MathError::at(
                            text!(
                                "${operation}: ${role} is missing",
                                operation = "TtMultiHeadAttention",
                                role = r
                            ),
                            id,
                        )
                    })
                };
                let biases: Vec<&TensorData> = ["TotQueryBias", "TotKeyBias", "TotValueBias", "TotOutputBias"]
                    .iter()
                    .filter_map(|r| by_role.get(*r))
                    .collect();
                let biases = match biases.len() {
                    0 => None,
                    4 => Some([biases[0], biases[1], biases[2], biases[3]]),
                    n => {
                        return Err(MathError::at(
                            text!(
                                "TtMultiHeadAttention: ${count} of the 4 projection biases; give all of them (bias=True) or none",
                                count = n
                            ),
                            id,
                        ));
                    }
                };
                let w = crate::decomp::MhaWeights {
                    wq: role("TotQueryKernel")?,
                    wk: role("TotKeyKernel")?,
                    wv: role("TotValueKernel")?,
                    wo: role("TotOutputKernel")?,
                    biases,
                };
                let heads = self.param(ops, "NumHeads")?.ok_or_else(|| {
                    MathError::at(
                        text!(
                            "${operation}: ${role} is missing",
                            operation = "TtMultiHeadAttention",
                            role = "NumHeads"
                        ),
                        id,
                    )
                })?;
                crate::decomp::multi_head_attention(&x, &w, heads as usize, by_role.get("TotMaskTensor"), 0)
            }
            "TtTensorSilu" => Ok(crate::tensor::silu(&x)),
            "TtTensorSigmoid" => Ok(crate::tensor::sigmoid(&x)),
            "TtLayerNorm"
                if (kernel.is_some() || bias.is_some()) && self.param(ops, "LayerNormAffine")? == Some(0.0) =>
            {
                return Err(MathError::at(
                    text!(
                        "${operation}: a gain or a bias with elementwiseAffine = 0",
                        operation = ttype
                    ),
                    id,
                ));
            }
            "TtLayerNorm" => crate::decomp::layer_norm(&x, kernel.as_ref(), bias.as_ref(), eps("LayerNormEpsilon")?, 0),
            "TtRMSNorm" => crate::decomp::rms_norm(&x, kernel.as_ref(), eps("RmsNormEpsilon")?, 0),
            _ => {
                let q = by_role.get("TotQueryTensor").cloned().unwrap_or(x.clone());
                let k = by_role.get("TotKeyTensor").cloned().ok_or_else(|| {
                    MathError::at(
                        text!(
                            "${operation}: ${role} is missing",
                            operation = ttype,
                            role = "TotKeyTensor"
                        ),
                        id,
                    )
                })?;
                let v = by_role.get("TotValueTensor").cloned().ok_or_else(|| {
                    MathError::at(
                        text!(
                            "${operation}: ${role} is missing",
                            operation = ttype,
                            role = "TotValueTensor"
                        ),
                        id,
                    )
                })?;
                crate::decomp::scaled_dot_product_attention(
                    &q,
                    &k,
                    &v,
                    by_role.get("TotMaskTensor"),
                    self.param(ops, "AttentionScale")?,
                    0,
                )
            }
        };
        out.map(|t| Tens::from_f64(&t)).map_err(|m| {
            MathError::at(
                text!("${operation}: ${problem}", operation = ttype, problem = @Text::from(m)),
                id,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each function's first and second derivative against central differences, at points inside its domain and
    /// away from its steps.
    #[test]
    fn derivatives_match_central_differences() {
        let funcs = [
            (Func::Sqrt, 1.7),
            (Func::Exp, 0.3),
            (Func::Log, 1.7),
            (Func::Cos, 0.7),
            (Func::Sin, 0.7),
            (Func::Tanh, 0.4),
            (Func::Abs, -0.6),
            (Func::Tan, 0.6),
            (Func::Sinh, 0.8),
            (Func::Cosh, -0.8),
            (Func::Acos, 0.3),
            (Func::Asin, -0.4),
            (Func::Atan, 1.3),
            (Func::Acosh, 1.9),
            (Func::Asinh, -1.2),
            (Func::Atanh, 0.5),
            (Func::Erf, 0.45),
            (Func::Erfc, 0.45),
            (Func::Expm1, -0.7),
            (Func::Log1p, 0.6),
            (Func::Log2, 2.3),
            (Func::Log10, 3.1),
            (Func::Ceil, 0.4),
            (Func::Floor, 0.4),
            (Func::Trunc, -0.4),
            (Func::Round, 0.3),
            (Func::Sign, -0.4),
            (Func::Reciprocal, 1.6),
            (Func::Rsqrt, 1.6),
            (Func::Clamp(-1.0, 2.0), 0.5),
            (Func::Clamp(-1.0, 2.0), 2.5),
            (Func::Elu(0.7), -0.8),
            (Func::Elu(0.7), 0.8),
            (Func::LeakyRelu(0.1), -0.8),
            (Func::Real, -0.8),
            (Func::Imag, -0.8),
            (Func::Arg, -0.8),
            (Func::Conj, -0.8),
        ];
        let h = 1e-5;
        for (f, x) in funcs {
            let (g0, g1, g2) = derivs(f, x);
            let (m, p) = (func_f64(f, x - h), func_f64(f, x + h));
            let d1 = (p - m) / (2.0 * h);
            let d2 = (p - 2.0 * g0 + m) / (h * h);
            assert!(
                (g1 - d1).abs() < 1e-6 * (1.0 + g1.abs()),
                "{f:?} at {x}: g′ {g1}, difference {d1}"
            );
            assert!(
                (g2 - d2).abs() < 1e-3 * (1.0 + g2.abs()),
                "{f:?} at {x}: g″ {g2}, difference {d2}"
            );
            // the dual and the hyper-dual carry them
            let d = Dual { v: x, d: 1.0 }.apply(f).unwrap();
            let hd = HyperDual {
                v: x,
                a: 1.0,
                b: 1.0,
                ab: 0.0,
            }
            .apply(f)
            .unwrap();
            assert_eq!((d.v, d.d, hd.ab), (g0, g1, g2), "{f:?}");
        }
    }

    /// The conventions of PyTorch: a half rounds to the even integer, sign(0) = 0, fmod takes the sign of a and
    /// remainder the sign of b, atan2 is the angle in (−π, π].
    #[test]
    fn values_follow_torch() {
        assert_eq!(
            [2.5, -0.5, 1.5, -2.5].map(|x| func_f64(Func::Round, x)),
            [2.0, -0.0, 2.0, -2.0]
        );
        assert_eq!([-2.0, 0.0, 3.0].map(|x| func_f64(Func::Sign, x)), [-1.0, 0.0, 1.0]);
        let b = |a: f64, b: f64, f| a.binary_func(&b, f).unwrap();
        assert_eq!((b(-7.0, 3.0, Binary::Fmod), b(7.0, -3.0, Binary::Fmod)), (-1.0, 1.0));
        assert_eq!(
            (b(-7.0, 3.0, Binary::Remainder), b(7.0, -3.0, Binary::Remainder)),
            (2.0, -2.0)
        );
        assert_eq!(b(1.0, -1.0, Binary::Atan2), 3.0 * std::f64::consts::FRAC_PI_4);
        assert_eq!(b(0.0, 0.0, Binary::Atan2), 0.0);
        assert_eq!((b(2.0, 5.0, Binary::Maximum), b(2.0, 5.0, Binary::Minimum)), (5.0, 2.0));
        assert_eq!(
            [-3.0, 0.5, 4.0].map(|x| func_f64(Func::Clamp(-1.0, 1.0), x)),
            [-1.0, 0.5, 1.0]
        );
    }

    /// The derivatives of the functions of two operands along both, against central differences.
    #[test]
    fn binary_derivatives_match_central_differences() {
        let h = 1e-6;
        for (f, y, x) in [
            (Binary::Atan2, 0.7, -1.3),
            (Binary::Atan2, 2.0, 0.4),
            (Binary::Atan2, -2.0, 0.4),
            (Binary::Fmod, 7.3, 2.1),
            (Binary::Remainder, -7.3, 2.1),
            (Binary::Maximum, 1.2, 0.4),
            (Binary::Minimum, 1.2, 0.4),
        ] {
            let val = |a: f64, b: f64| a.binary_func(&b, f).unwrap();
            let dy = (val(y + h, x) - val(y - h, x)) / (2.0 * h);
            let dx = (val(y, x + h) - val(y, x - h)) / (2.0 * h);
            let along_y = Dual { v: y, d: 1.0 }.binary_func(&Dual { v: x, d: 0.0 }, f).unwrap();
            let along_x = Dual { v: y, d: 0.0 }.binary_func(&Dual { v: x, d: 1.0 }, f).unwrap();
            assert!((along_y.v - val(y, x)).abs() < 1e-12, "{f:?}: {}", along_y.v);
            assert!(
                (along_y.d - dy).abs() < 1e-6 && (along_x.d - dx).abs() < 1e-6,
                "{f:?}: {along_y:?} {along_x:?} {dy} {dx}"
            );
        }
    }
}
