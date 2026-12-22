//! Derivatives of any order by automatic differentiation (Language.md 8.11): a [`Jet`] is the Taylor polynomial of a
//! value around the point, cut at a degree per direction. One walk of a rule with `x + δ` in the place of `x` gives
//! every derivative up to the one asked, exact to the rounding of `f64`.

use crate::eval::{Elem, Eval, Func, Tens, derivs, times};
use crate::model::OperandRef;
use crate::{MathError, Text};
use std::rc::Rc;

pub use math_ir::MAX_DERIVATIVE_ORDER as MAX_ORDER;
/// The most coefficients that a jet carries, where the request of the run has no limit of its own.
pub const MAX_COEFFICIENTS: usize = 4096;

/// `Σ c_β δ^β` over the exponents `β ≤ degrees`, row-major with the last direction fastest. A jet without directions
/// is a number, and goes with the jets of any.
#[derive(Debug, Clone, PartialEq)]
pub struct Jet {
    degrees: Rc<[usize]>,
    c: Vec<f64>,
}

fn size(degrees: &[usize]) -> usize {
    degrees.iter().fold(1, |n, d| n.saturating_mul(d + 1))
}

/// `out += a b`, without the terms above the degrees.
fn multiply(degrees: &[usize], a: &[f64], b: &[f64], out: &mut [f64]) {
    let Some((d, inner)) = degrees.split_first() else {
        out[0] += a[0] * b[0];
        return;
    };
    let n = size(inner);
    for i in 0..=*d {
        for j in 0..=d - i {
            let (x, y, z) = (i * n, j * n, (i + j) * n);
            if inner.is_empty() {
                out[z] += a[x] * b[y];
            } else {
                multiply(inner, &a[x..x + n], &b[y..y + n], &mut out[z..z + n]);
            }
        }
    }
}

impl Jet {
    /// `c` has a coefficient per exponent up to `degrees`.
    pub fn new(degrees: &[usize], c: Vec<f64>) -> Self {
        debug_assert_eq!(size(degrees), c.len());
        Jet {
            degrees: degrees.into(),
            c,
        }
    }

    /// The coefficient of `δ^at`, 0 where the jet is a number.
    pub fn coefficient(&self, at: usize) -> f64 {
        self.c.get(at).copied().unwrap_or(0.0)
    }

    fn with(&self, o: &Self, f: impl Fn(f64, f64) -> f64) -> Self {
        let wide = if self.c.len() >= o.c.len() { self } else { o };
        let c = (0..wide.c.len()).map(|k| f(self.coefficient(k), o.coefficient(k)));
        Jet {
            degrees: wide.degrees.clone(),
            c: c.collect(),
        }
    }

    fn scaled(&self, k: f64) -> Self {
        Jet {
            degrees: self.degrees.clone(),
            c: self.c.iter().map(|x| x * k).collect(),
        }
    }

    fn times(&self, o: &Self) -> Self {
        if o.c.len() == 1 {
            return self.scaled(o.c[0]);
        }
        if self.c.len() == 1 {
            return o.scaled(self.c[0]);
        }
        let mut c = vec![0.0; self.c.len()];
        multiply(&self.degrees, &self.c, &o.c, &mut c);
        Jet {
            degrees: self.degrees.clone(),
            c,
        }
    }

    /// `g` of the jet, from the Taylor coefficients `g⁽ᵏ⁾(v)/k!` of `g` at its value up to the order given.
    fn compose(&self, taylor: impl Fn(usize) -> Vec<f64>) -> Self {
        let order = self.degrees.iter().sum();
        let t = taylor(order);
        let mut out = Jet {
            degrees: self.degrees.clone(),
            c: vec![0.0; self.c.len()],
        };
        out.c[0] = t[0];
        let mut delta = self.clone();
        delta.c[0] = 0.0;
        // δ / 2^e of size one, and 2^(e k) with the k-th coefficient: the powers of δ alone may leave the range of f64
        // where their products with the coefficients do not
        let largest = delta.c.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let e = if largest > 0.0 && largest.is_finite() {
            libm::ilogb(largest)
        } else {
            0
        };
        delta.c.iter_mut().for_each(|x| *x = libm::scalbn(*x, -e));
        let mut power = delta.clone();
        for (k, tk) in t.iter().enumerate().skip(1) {
            if power.c.iter().all(|x| *x == 0.0) {
                break;
            }
            let tk = libm::scalbn(*tk, e * k as i32);
            for (o, p) in out.c.iter_mut().zip(&power.c) {
                *o += times(tk, *p);
            }
            if k < order {
                power = power.times(&delta);
            }
        }
        out
    }
}

/// The Taylor coefficients of `x^e`: `C(e, k) x^{e−k}`, 0 past an exponent that is a natural number.
fn power(x: f64, e: f64, order: usize) -> Vec<f64> {
    let mut binomial = 1.0;
    (0..=order)
        .map(|k| {
            if k > 0 {
                binomial *= (e - (k as f64 - 1.0)) / k as f64;
            }
            match binomial {
                0.0 => 0.0,
                b => b * Elem::powf(&x, e - k as f64).unwrap_or(f64::NAN),
            }
        })
        .collect()
}

/// The coefficients of a function from those of its derivative.
fn integrated(value: f64, derivative: &[f64]) -> Vec<f64> {
    let rest = derivative.iter().enumerate().map(|(k, d)| d / (k as f64 + 1.0));
    std::iter::once(value).chain(rest).collect()
}

/// The coefficients of `q^e` for `q = q₀ + q₁ δ + q₂ δ²`, `order` of them.
fn power_of_quadratic(q: [f64; 3], e: f64, order: usize) -> Vec<f64> {
    let mut h = vec![Elem::powf(&q[0], e).unwrap_or(f64::NAN)];
    for k in 1..order {
        let sum: f64 = (1..=k.min(2))
            .map(|j| (e * j as f64 - (k - j) as f64) * q[j] * h[k - j])
            .sum();
        h.push(sum / (k as f64 * q[0]));
    }
    h
}

/// The Taylor coefficients `f⁽ᵏ⁾(x)/k!` for k from 0 to `order`, of the side that a step or a corner is on.
pub(crate) fn taylor(f: Func, x: f64, order: usize) -> Vec<f64> {
    let (value, slope, _) = derivs(f, x);
    let n = order + 1;
    // c_k = value, d₁/1!, d₂/2!, … for derivatives that repeat
    let cycle = |d: &[f64]| -> Vec<f64> {
        let mut factorial = 1.0;
        let mut out = vec![value];
        for k in 1..n {
            factorial *= k as f64;
            out.push(d[k % d.len()] / factorial);
        }
        out
    };
    // the derivative of a logarithm: scale / y, at y
    let logarithm = |y: f64, scale: f64| -> Vec<f64> {
        let mut p = -scale;
        let mut out = vec![value];
        for k in 1..n {
            p /= -y;
            out.push(p / k as f64);
        }
        out
    };
    let mut out = match f {
        Func::Sqrt => power(x, 0.5, order),
        Func::Rsqrt => {
            let mut t = power(x, -0.5, order);
            t[0] = value;
            t
        }
        Func::Reciprocal => power(x, -1.0, order),
        Func::Exp | Func::Expm1 => cycle(&[x.exp()]),
        Func::Log => logarithm(x, 1.0),
        Func::Log2 => logarithm(x, std::f64::consts::LN_2.recip()),
        Func::Log10 => logarithm(x, std::f64::consts::LN_10.recip()),
        Func::Log1p => logarithm(1.0 + x, 1.0),
        Func::Sin => cycle(&[x.sin(), x.cos(), -x.sin(), -x.cos()]),
        Func::Cos => cycle(&[x.cos(), -x.sin(), -x.cos(), x.sin()]),
        Func::Sinh => cycle(&[x.sinh(), x.cosh()]),
        Func::Cosh => cycle(&[x.cosh(), x.sinh()]),
        // t′ = 1 ± t²
        Func::Tan | Func::Tanh => {
            let s = if f == Func::Tan { 1.0 } else { -1.0 };
            let mut t = vec![value];
            for k in 0..order {
                let square: f64 = (0..=k).map(|i| t[i] * t[k - i]).sum();
                t.push((f64::from(k == 0) + s * square) / (k as f64 + 1.0));
            }
            t
        }
        Func::Atan => integrated(value, &power_of_quadratic([1.0 + x * x, 2.0 * x, 1.0], -1.0, order)),
        Func::Atanh => integrated(value, &power_of_quadratic([1.0 - x * x, -2.0 * x, -1.0], -1.0, order)),
        Func::Asin => integrated(value, &power_of_quadratic([1.0 - x * x, -2.0 * x, -1.0], -0.5, order)),
        Func::Acos => {
            let h = power_of_quadratic([1.0 - x * x, -2.0 * x, -1.0], -0.5, order);
            integrated(value, &h.iter().map(|h| -h).collect::<Vec<_>>())
        }
        Func::Asinh => integrated(value, &power_of_quadratic([1.0 + x * x, 2.0 * x, 1.0], -0.5, order)),
        Func::Acosh => integrated(value, &power_of_quadratic([x * x - 1.0, 2.0 * x, 1.0], -0.5, order)),
        // h = ±erf′: h′ = −2 x h
        Func::Erf | Func::Erfc => {
            let mut h = vec![slope];
            for k in 1..order {
                let before = if k > 1 { h[k - 2] } else { 0.0 };
                h.push(-2.0 * (x * h[k - 1] + before) / k as f64);
            }
            integrated(value, &h)
        }
        Func::Elu(a) if x <= 0.0 => cycle(&[a * x.exp()]),
        // straight on each side
        Func::Abs
        | Func::Ceil
        | Func::Floor
        | Func::Trunc
        | Func::Round
        | Func::Sign
        | Func::Real
        | Func::Imag
        | Func::Arg
        | Func::Conj
        | Func::Clamp(..)
        | Func::Elu(_)
        | Func::LeakyRelu(_) => {
            let mut t = vec![0.0; n.max(2)];
            (t[0], t[1]) = (value, slope);
            t
        }
    };
    out.truncate(n);
    out
}

/// The step of a direction of `order` derivations, the power of two under `order / e`: `n!` is near its n-th power, so a
/// coefficient `step^n f⁽ⁿ⁾/n!` has the size of the derivative, where `f⁽ⁿ⁾/n!` alone would leave the range of `f64`.
/// A power of two changes no digit.
fn step(order: usize) -> f64 {
    let mut s = 1.0;
    while 2.0 * s * std::f64::consts::E <= order as f64 {
        s *= 2.0;
    }
    s
}

/// The derivative of `function` with respect to `variables`, one per order, in the numbers of the walk: each is a jet
/// (`to`, `from`), and the variables of the derivative are directions beside those it already has.
pub(crate) fn derivative<T: Elem>(
    walk: &mut Eval<'_, '_, T>,
    id: &str,
    function: &OperandRef,
    variables: &[OperandRef],
    to: impl Fn(&T) -> Jet,
    from: impl Fn(&Jet) -> T,
) -> Result<Tens<T>, MathError> {
    let records = crate::eval::records_of(variables, id)?;
    let mut own: Vec<(&String, usize)> = Vec::new();
    for r in &records {
        match own.iter_mut().find(|(o, _)| *o == r) {
            Some((_, order)) => *order += 1,
            None => own.push((r, 1)),
        }
    }
    let inner: Vec<usize> = own.iter().map(|(_, order)| *order).collect();
    // the directions of the numbers of this walk: one set for all, and none where every value is a number
    let mut outer: Rc<[usize]> = Rc::new([]);
    let mut note = |t: &Tens<T>| {
        if let Some(j) = t.data.iter().map(&to).find(|j| !j.degrees.is_empty()) {
            outer = j.degrees;
        }
    };
    walk.overrides.values().for_each(&mut note);
    for v in variables {
        note(&walk.operand(v)?);
    }
    let degrees: Rc<[usize]> = outer.iter().chain(&inner).copied().collect();
    let order: usize = degrees.iter().sum();
    if order > MAX_ORDER {
        return Err(MathError::coded("E013", too_high(id, order), id));
    }
    let limit = walk.view.derivative_coefficients;
    if size(&degrees) > limit {
        return Err(MathError::coded("E013", too_wide(id, size(&degrees), limit), id));
    }
    let n = size(&inner);
    let spread = |x: &T| -> Vec<f64> {
        let x = to(x);
        let mut c = vec![0.0; size(&degrees)];
        for (k, v) in x.c.iter().enumerate() {
            c[k * n] = *v;
        }
        c
    };
    let lift = |x: &T| {
        let c = spread(x);
        match c[1..].iter().all(|v| *v == 0.0) {
            true => Jet::constant(c[0]),
            false => Jet {
                degrees: degrees.clone(),
                c,
            },
        }
    };
    let seed = |_: usize, x: &T, at: &[bool]| {
        let mut c = spread(x);
        // x + step δ along its own direction
        let direction = records
            .iter()
            .zip(at)
            .find(|(_, at)| **at)
            .and_then(|(r, _)| own.iter().position(|(o, _)| *o == r));
        if let Some(d) = direction {
            c[size(&inner[d + 1..])] += step(inner[d]);
        }
        Jet {
            degrees: degrees.clone(),
            c,
        }
    };
    let factorials: f64 = inner
        .iter()
        .map(|d| (1..=*d).map(|k| k as f64 / step(*d)).product::<f64>())
        .product();
    walk.in_numbers(id, function, variables, lift, seed)?.each(|x| {
        let c = (0..size(&outer)).map(|k| x.coefficient(k * n + n - 1) * factorials);
        from(&Jet {
            degrees: outer.clone(),
            c: c.collect(),
        })
    })
}

/// The derivative of `function` along each of `directions` of `variable`, one after the other: each is a direction of
/// its own, of order 1, beside those the numbers of the walk already have.
pub(crate) fn along<T: Elem>(
    walk: &mut Eval<'_, '_, T>,
    id: &str,
    function: &OperandRef,
    variable: &OperandRef,
    directions: &[Vec<T>],
    to: impl Fn(&T) -> Jet,
    from: impl Fn(&Jet) -> T,
) -> Result<Tens<T>, MathError> {
    let mut outer: Rc<[usize]> = Rc::new([]);
    let mut note = |t: &[T]| {
        if let Some(j) = t.iter().map(&to).find(|j| !j.degrees.is_empty()) {
            outer = j.degrees;
        }
    };
    walk.overrides.values().for_each(|t| note(&t.data));
    directions.iter().for_each(|d| note(d));
    note(&walk.operand(variable)?.data);
    let inner = vec![1; directions.len()];
    let degrees: Rc<[usize]> = outer.iter().chain(&inner).copied().collect();
    let order: usize = degrees.iter().sum();
    if order > MAX_ORDER {
        return Err(MathError::coded("E013", too_high(id, order), id));
    }
    let limit = walk.view.derivative_coefficients;
    if size(&degrees) > limit {
        return Err(MathError::coded("E013", too_wide(id, size(&degrees), limit), id));
    }
    let n = size(&inner);
    // the coefficients of `x`, from the place `at` of the new directions
    let put = |c: &mut [f64], x: &T, at: usize| {
        for (k, v) in to(x).c.iter().enumerate() {
            c[k * n + at] += v;
        }
    };
    let jet = |c: Vec<f64>| match c[1..].iter().all(|v| *v == 0.0) {
        true => Jet::constant(c[0]),
        false => Jet {
            degrees: degrees.clone(),
            c,
        },
    };
    let lift = |x: &T| {
        let mut c = vec![0.0; size(&degrees)];
        put(&mut c, x, 0);
        jet(c)
    };
    let seed = |i: usize, x: &T, _: &[bool]| {
        let mut c = vec![0.0; size(&degrees)];
        put(&mut c, x, 0);
        for (d, v) in directions.iter().enumerate() {
            put(&mut c, &v[i], size(&inner[d + 1..]));
        }
        jet(c)
    };
    walk.in_numbers(id, function, std::slice::from_ref(variable), lift, seed)?
        .each(|x| {
            let c = (0..size(&outer)).map(|k| x.coefficient(k * n + n - 1));
            from(&Jet {
                degrees: outer.clone(),
                c: c.collect(),
            })
        })
}

fn too_high(id: &str, order: usize) -> Text {
    crate::text!(
        "Transformation ${id} (TtDerivative): a derivative of order ${order}, above ${limit}, the derivatives that the engine takes by itself included",
        id,
        order,
        limit = MAX_ORDER
    )
}

fn too_wide(id: &str, coefficients: usize, limit: usize) -> Text {
    crate::text!(
        "Transformation ${id} (TtDerivative): ${coefficients} Taylor coefficients, above ${limit}: write a high derivative in one step, `d⁸f/dx⁸`, not as functions that derive each other",
        id,
        coefficients,
        limit
    )
}

impl Elem for Jet {
    fn integral(walk: &mut Eval<'_, '_, Self>, id: &str, ops: &[OperandRef]) -> Result<Tens<Self>, MathError> {
        walk.integrate(id, ops)
    }

    fn parts(&self) -> Vec<f64> {
        self.c.clone()
    }

    fn along(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variable: &OperandRef,
        directions: &[Vec<Self>],
    ) -> Result<Tens<Self>, MathError> {
        along(walk, id, function, variable, directions, Jet::clone, Jet::clone)
    }

    fn derivative(
        walk: &mut Eval<'_, '_, Self>,
        id: &str,
        function: &OperandRef,
        variables: &[OperandRef],
    ) -> Result<Tens<Self>, MathError> {
        derivative(walk, id, function, variables, Jet::clone, Jet::clone)
    }

    fn constant(v: f64) -> Self {
        Jet {
            degrees: Rc::new([]),
            c: vec![v],
        }
    }
    fn as_constant(&self) -> Option<f64> {
        self.c[1..].iter().all(|x| *x == 0.0).then_some(self.c[0])
    }
    fn add(&self, o: &Self) -> Result<Self, Text> {
        Ok(self.with(o, |a, b| a + b))
    }
    fn sub(&self, o: &Self) -> Result<Self, Text> {
        Ok(self.with(o, |a, b| a - b))
    }
    fn mul(&self, o: &Self) -> Result<Self, Text> {
        Ok(self.times(o))
    }
    /// `q = a / b` from `q b = a`, a coefficient after the other.
    fn div(&self, o: &Self) -> Result<Self, Text> {
        let mut q = if o.c.len() == 1 {
            Jet {
                degrees: self.degrees.clone(),
                c: self.c.iter().map(|x| x / o.c[0]).collect(),
            }
        } else {
            self.times(&o.compose(|n| taylor(Func::Reciprocal, o.c[0], n)))
        };
        q.c[0] = self.c[0] / o.c[0];
        Ok(q)
    }
    fn neg(&self) -> Self {
        self.scaled(-1.0)
    }
    fn powf(&self, e: f64) -> Result<Self, Text> {
        Ok(self.compose(|n| power(self.c[0], e, n)))
    }
    fn apply(&self, f: Func) -> Result<Self, Text> {
        Ok(self.compose(|n| taylor(f, self.c[0], n)))
    }
    fn primal(&self) -> Option<f64> {
        Some(self.c[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x_plus_delta(x: f64, order: usize) -> Jet {
        let mut c = vec![0.0; order + 1];
        (c[0], c[1]) = (x, 1.0);
        Jet::new(&[order], c)
    }

    fn close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g - w).abs() <= tolerance * w.abs().max(1.0),
                "{what}: {got:?} vs {want:?}"
            );
        }
    }

    const ALL: [(Func, f64); 37] = [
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
        (Func::Elu(0.7), -0.8),
        (Func::Elu(0.7), 0.8),
        (Func::LeakyRelu(0.1), -0.8),
        (Func::Real, -0.8),
        (Func::Imag, -0.8),
        (Func::Arg, -0.8),
        (Func::Conj, -0.8),
    ];

    /// Up to the second order the coefficients are the derivatives that the dual numbers carry.
    #[test]
    fn the_first_orders_are_those_of_the_dual_numbers() {
        for (f, x) in ALL {
            let (g0, g1, g2) = derivs(f, x);
            close(&taylor(f, x, 2), &[g0, g1, g2 / 2.0], 1e-14, &format!("{f:?}"));
            assert_eq!(taylor(f, x, 0), [g0], "{f:?}");
        }
    }

    /// The polynomial of degree 24 gives the function near the point: every coefficient counts in the sum, and the
    /// first 6 again by the series at the point moved by h, whose value is the sum.
    #[test]
    fn the_polynomial_is_the_function_near_the_point() {
        for (f, x) in ALL {
            let t = taylor(f, x, 24);
            for h in [-0.06, 0.05] {
                for (k, moved) in taylor(f, x + h, 6).iter().enumerate() {
                    // the coefficient k at x + h is Σ_n C(n, k) t_n h^{n−k}
                    let mut sum = 0.0;
                    let mut term = 1.0;
                    for (n, tn) in t.iter().enumerate().skip(k) {
                        sum += term * tn;
                        term *= h * (n as f64 + 1.0) / (n as f64 + 1.0 - k as f64);
                    }
                    assert!(
                        (sum - moved).abs() <= 1e-9 * moved.abs().max(1.0),
                        "{f:?} at {x}, coefficient {k}: {sum} for {moved}"
                    );
                }
            }
        }
    }

    #[test]
    fn products_quotients_and_powers_undo_each_other() {
        let x = x_plus_delta(0.8, 12);
        let y = x.apply(Func::Sin).unwrap().add(&Jet::constant(2.0)).unwrap();
        close(&x.mul(&y).unwrap().div(&y).unwrap().c, &x.c, 1e-12, "x y / y");
        close(&y.powf(0.5).unwrap().powf(2.0).unwrap().c, &y.c, 1e-12, "√y²");
        close(
            &y.powf(3.0).unwrap().c,
            &y.mul(&y).unwrap().mul(&y).unwrap().c,
            1e-11,
            "y³",
        );
        // at 0 a whole power is a polynomial, with no 0 · ∞ past its degree
        let zero = x_plus_delta(0.0, 5);
        assert_eq!(zero.powf(3.0).unwrap().c, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(zero.powf(0.0).unwrap().c, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn two_directions_have_their_own_degrees() {
        // (1 + a)² (2 + b)³ with degrees 2 in a and 3 in b: the coefficient of a² b³ is 1, of a b² it is 2 · 6
        let mut a = vec![0.0; 12];
        (a[0], a[4]) = (1.0, 1.0);
        let mut b = vec![0.0; 12];
        (b[0], b[1]) = (2.0, 1.0);
        let (a, b) = (Jet::new(&[2, 3], a), Jet::new(&[2, 3], b));
        let p = a.powf(2.0).unwrap().mul(&b.powf(3.0).unwrap()).unwrap();
        assert_eq!(p.c, [8.0, 12.0, 6.0, 1.0, 16.0, 24.0, 12.0, 2.0, 8.0, 12.0, 6.0, 1.0]);
    }
}
