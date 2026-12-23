//! Distributions (Language.md 8.4, M4): density, the two tails, their inverse, and draws from a seed and a stream. The
//! incomplete gamma function is that of `statrs`, the draws those of `rand_distr`.

use crate::eval::{Elem, Func};
use crate::{Text, text};
use rand_chacha::ChaCha20Rng;
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_distr::Distribution;
use statrs::function::erf::erfc_inv;
use statrs::function::gamma::{gamma_lr, gamma_ur};
use std::f64::consts::{PI, SQRT_2};

/// What draws the numbers, written in the messages of a run: another version may draw others.
pub const GENERATOR: &str = "ChaCha20 (rand_chacha 0.9), draws of rand_distr 0.5";

/// A member of `DistributionKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Normal,
    Lognormal,
    Uniform,
    Exponential,
    Gamma,
    Weibull,
    Beta,
    ChiSquared,
    Student,
    Fisher,
    Binomial,
    Poisson,
    UniformInteger,
}

impl Kind {
    pub fn of(enum_id: &str) -> Option<Self> {
        Some(match enum_id {
            "DkNormal" => Self::Normal,
            "DkLognormal" => Self::Lognormal,
            "DkUniform" => Self::Uniform,
            "DkExponential" => Self::Exponential,
            "DkGamma" => Self::Gamma,
            "DkWeibull" => Self::Weibull,
            "DkBeta" => Self::Beta,
            "DkChiSquared" => Self::ChiSquared,
            "DkStudent" => Self::Student,
            "DkFisher" => Self::Fisher,
            "DkBinomial" => Self::Binomial,
            "DkPoisson" => Self::Poisson,
            "DkUniformInteger" => Self::UniformInteger,
            _ => return None,
        })
    }

    pub fn parameters(self) -> usize {
        match self {
            Self::Exponential | Self::ChiSquared | Self::Student | Self::Poisson => 1,
            _ => 2,
        }
    }

    fn discrete(self) -> bool {
        matches!(self, Self::Binomial | Self::Poisson | Self::UniformInteger)
    }
}

/// A distribution with the parameters of one element.
#[derive(Clone, Debug)]
pub struct Law<T> {
    kind: Kind,
    /// The second one of a distribution of one parameter is not read.
    a: T,
    b: T,
}

fn value<T: Elem>(x: &T) -> Result<f64, Text> {
    x.primal()
        .ok_or_else(|| text!("a probability of expressions of the unknowns"))
}

/// A number that this operation does not derive.
fn fixed<T: Elem>(x: &T) -> Result<f64, Text> {
    x.as_constant()
        .ok_or_else(|| text!("this function of a distribution has no derivative with respect to this operand"))
}

fn number<T: Elem>(x: f64) -> T {
    T::constant(x)
}

/// `k · ln x`, 0 where k is 0 also at x = 0.
fn times_log<T: Elem>(k: &T, x: &T) -> Result<T, Text> {
    if k.as_constant() == Some(0.0) {
        return Ok(number(0.0));
    }
    k.mul(&x.apply(Func::Log)?)
}

fn ln_gamma<T: Elem>(x: &T) -> Result<T, Text> {
    Ok(number(libm::lgamma(fixed(x)?)))
}

fn ln_beta<T: Elem>(a: &T, b: &T) -> Result<T, Text> {
    Ok(number(ln_beta_of(fixed(a)?, fixed(b)?)))
}

/// ln B(a, b). Where the larger one is above 50 its two ln Γ, next to each other, are taken together by Stirling's
/// series: their difference would have no digits left.
fn ln_beta_of(a: f64, b: f64) -> f64 {
    let (small, large) = (a.min(b), a.max(b));
    if large < 50.0 {
        return libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b);
    }
    let rest = |x: f64| (1.0 / 12.0 - (1.0 / 360.0 - 1.0 / (1260.0 * x * x)) / (x * x)) / x;
    libm::lgamma(small) - (large - 0.5) * (small / large).ln_1p() - small * (large + small).ln() + small + rest(large)
        - rest(large + small)
}

/// I_x(a, b) below the mean, with 1 − x given: the continued fraction (Numerical Recipes 6.4.5) by Lentz's method, until
/// it stands. `statrs` stops after 140 terms without a word, and takes 1 − x from a rounded x.
fn beta_fraction(a: f64, b: f64, x: f64, rest: f64) -> f64 {
    let held = |v: f64| if v.abs() < 1e-300 { 1e-300 } else { v };
    let ln_x = if rest < 0.5 { (-rest).ln_1p() } else { x.ln() };
    let ln_rest = if x < 0.5 { (-x).ln_1p() } else { rest.ln() };
    let front = (a * ln_x + b * ln_rest - ln_beta_of(a, b)).exp() / a;
    let (mut c, mut d) = (1.0, 1.0 / held(1.0 - (a + b) * x / (a + 1.0)));
    let mut h = d;
    for m in 1..100_000 {
        let m = f64::from(m);
        for term in [
            m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0)),
        ] {
            d = 1.0 / held(1.0 + term * d);
            c = held(1.0 + term / c);
            h *= d * c;
        }
        if (d * c - 1.0).abs() <= f64::EPSILON {
            return front * h;
        }
    }
    f64::NAN
}

/// P(X ≤ x) and P(X > x) of a gamma distribution of scale 1.
fn gamma_tail(k: f64, x: f64, upper: bool) -> f64 {
    match (x <= 0.0, x == f64::INFINITY) {
        (true, _) => f64::from(u8::from(upper)),
        (_, true) => f64::from(u8::from(!upper)),
        _ if upper => gamma_ur(k, x),
        _ => gamma_lr(k, x),
    }
}

/// I_x(a, b), with x and 1 − x both given: the smaller one has the digits.
fn beta_tail(a: f64, b: f64, x: f64, rest: f64, upper: bool) -> f64 {
    let (a, b, x, rest) = if upper { (b, a, rest, x) } else { (a, b, x, rest) };
    if x <= 0.0 {
        return 0.0;
    }
    if rest <= 0.0 {
        return 1.0;
    }
    // below the mean the value is the small one
    match x < (a + 1.0) / (a + b + 2.0) {
        true => beta_fraction(a, b, x, rest),
        false => 1.0 - beta_fraction(b, a, rest, x),
    }
}

/// P(T > t) for t ≥ 0.
fn student_tail(t: f64, nu: f64) -> f64 {
    let s = t * t;
    0.5 * beta_tail(0.5 * nu, 0.5, 1.0 / (1.0 + s / nu), 1.0 / (1.0 + nu / s), false)
}

impl<T: Elem> Law<T> {
    pub fn new(kind: Kind, parameters: &[T]) -> Result<Self, Text> {
        let law = Self {
            kind,
            a: parameters[0].clone(),
            b: parameters.get(1).cloned().unwrap_or_else(|| number(0.0)),
        };
        let (a, b) = (value(&law.a)?, value(&law.b)?);
        let whole = |x: f64| x.fract() == 0.0 && x.abs() <= 2f64.powi(53);
        let fits = a.is_finite()
            && b.is_finite()
            && match kind {
                Kind::Normal | Kind::Lognormal => b > 0.0,
                Kind::Uniform => a < b,
                Kind::Exponential | Kind::ChiSquared | Kind::Student | Kind::Poisson => a > 0.0,
                Kind::Gamma | Kind::Weibull | Kind::Beta | Kind::Fisher => a > 0.0 && b > 0.0,
                Kind::Binomial => whole(a) && a >= 0.0 && (0.0..=1.0).contains(&b),
                Kind::UniformInteger => whole(a) && whole(b) && a <= b,
            };
        if !fits {
            return Err(text!(
                "a distribution has a parameter outside its range: ${parameters}",
                parameters = parameters
                    .iter()
                    .map(|p| p.primal().unwrap_or(f64::NAN).to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        Ok(law)
    }

    /// (x − μ) / σ
    fn standard(&self, x: &T) -> Result<T, Text> {
        x.sub(&self.a)?.div(&self.b)
    }

    /// The density at x, or its logarithm.
    pub fn density(&self, x: &T, log: bool) -> Result<T, Text> {
        let at = value(x)?;
        if at.is_nan() {
            return Ok(number(f64::NAN));
        }
        let (a, b) = (&self.a, &self.b);
        let (low, high) = match self.kind {
            Kind::Normal | Kind::Student => (f64::NEG_INFINITY, f64::INFINITY),
            Kind::Uniform | Kind::UniformInteger => (value(a)?, value(b)?),
            Kind::Beta => (0.0, 1.0),
            Kind::Binomial => (0.0, value(a)?),
            _ => (0.0, f64::INFINITY),
        };
        let outside = at < low || at > high || at.is_infinite() || self.kind.discrete() && at.fract() != 0.0;
        if outside || self.kind == Kind::Lognormal && at == 0.0 {
            return Ok(number(if log { f64::NEG_INFINITY } else { 0.0 }));
        }
        let (one, half) = (number::<T>(1.0), number::<T>(0.5));
        let gamma = |k: &T, theta: &T| {
            times_log(&k.sub(&one)?, x)?
                .sub(&x.div(theta)?)?
                .sub(&ln_gamma(k)?)?
                .sub(&k.mul(&theta.apply(Func::Log)?)?)
        };
        let normal = |z: T| {
            let square = z.mul(&z)?.mul(&number(-0.5))?;
            square.sub(&b.apply(Func::Log)?)?.sub(&number(0.5 * (2.0 * PI).ln()))
        };
        let density = match self.kind {
            Kind::Normal => normal(self.standard(x)?)?,
            Kind::Lognormal => {
                let l = x.apply(Func::Log)?;
                normal(self.standard(&l)?)?.sub(&l)?
            }
            Kind::Uniform => b.sub(a)?.apply(Func::Log)?.neg(),
            Kind::UniformInteger => b.sub(a)?.add(&one)?.apply(Func::Log)?.neg(),
            Kind::Exponential => a.apply(Func::Log)?.sub(&a.mul(x)?)?,
            Kind::Gamma => gamma(a, b)?,
            Kind::ChiSquared => gamma(&a.mul(&half)?, &number(2.0))?,
            Kind::Weibull => {
                let r = x.div(b)?;
                let power = if at == 0.0 { number(0.0) } else { r.pow(a)? };
                a.div(b)?
                    .apply(Func::Log)?
                    .add(&times_log(&a.sub(&one)?, &r)?)?
                    .sub(&power)?
            }
            Kind::Beta => times_log(&a.sub(&one)?, x)?
                .add(&times_log(&b.sub(&one)?, &one.sub(x)?)?)?
                .sub(&ln_beta(a, b)?)?,
            Kind::Student => {
                let k = a.add(&one)?.mul(&half)?;
                let spread = k.mul(&x.mul(x)?.div(a)?.apply(Func::Log1p)?)?;
                // −ln(B(1/2, ν/2) √ν)
                ln_beta(&half, &a.mul(&half)?)?
                    .add(&a.apply(Func::Log)?.mul(&half)?)?
                    .add(&spread)?
                    .neg()
            }
            Kind::Fisher => {
                let (p, q, r) = (a.mul(&half)?, b.mul(&half)?, a.div(b)?);
                times_log(&p.sub(&one)?, x)?
                    .add(&p.mul(&r.apply(Func::Log)?)?)?
                    .sub(&p.add(&q)?.mul(&r.mul(x)?.apply(Func::Log1p)?)?)?
                    .sub(&ln_beta(&p, &q)?)?
            }
            Kind::Binomial => {
                let n = fixed(a)?;
                let choices = libm::lgamma(n + 1.0) - libm::lgamma(at + 1.0) - libm::lgamma(n - at + 1.0);
                number::<T>(choices)
                    .add(&times_log(&number(at), b)?)?
                    .add(&times_log(&number(n - at), &one.sub(b)?)?)?
            }
            Kind::Poisson => times_log(&number(at), a)?
                .sub(a)?
                .sub(&number(libm::lgamma(at + 1.0)))?,
        };
        if log { Ok(density) } else { density.apply(Func::Exp) }
    }

    /// P(X ≤ x), or P(X > x).
    pub fn cumulative(&self, x: &T, upper: bool) -> Result<T, Text> {
        let at = value(x)?;
        if at.is_nan() {
            return Ok(number(f64::NAN));
        }
        let (a, b) = (&self.a, &self.b);
        let (none, all) = (number(f64::from(u8::from(upper))), number(f64::from(u8::from(!upper))));
        // P(X > x) = e^{−t}
        let survival = |t: T| match upper {
            true => t.neg().apply(Func::Exp),
            false => Ok(t.neg().apply(Func::Expm1)?.neg()),
        };
        let normal = |z: T| {
            let z = if upper { z } else { z.neg() };
            z.mul(&number(1.0 / SQRT_2))?.apply(Func::Erfc)?.mul(&number(0.5))
        };
        match self.kind {
            Kind::Normal => normal(self.standard(x)?),
            Kind::Lognormal | Kind::Exponential | Kind::Weibull if at <= 0.0 => Ok(none),
            Kind::Lognormal => normal(self.standard(&x.apply(Func::Log)?)?),
            Kind::Exponential => survival(a.mul(x)?),
            Kind::Weibull => survival(x.div(b)?.pow(a)?),
            Kind::Uniform if at <= value(a)? => Ok(none),
            Kind::Uniform if at >= value(b)? => Ok(all),
            Kind::Uniform if upper => b.sub(x)?.div(&b.sub(a)?),
            Kind::Uniform => x.sub(a)?.div(&b.sub(a)?),
            _ => {
                let at = if self.kind.discrete() { at } else { fixed(x)? };
                Ok(number(tail(self.kind, at, fixed(a)?, fixed(b)?, upper)))
            }
        }
    }

    /// The x with P(X ≤ x) = p, or P(X > x) = p.
    pub fn inverse(&self, p: &T, upper: bool) -> Result<T, Text> {
        let part = value(p)?;
        if part.is_nan() {
            return Ok(number(f64::NAN));
        }
        if !(0.0..=1.0).contains(&part) {
            return Err(text!(
                "the probability ${probability} is not from 0 to 1",
                probability = part
            ));
        }
        let (a, b) = (&self.a, &self.b);
        // the t with P(X > x) = e^{−t}
        let survival = || match upper {
            true => Ok(p.apply(Func::Log)?.neg()),
            false => Ok::<T, Text>(p.neg().apply(Func::Log1p)?.neg()),
        };
        match self.kind {
            Kind::Normal | Kind::Lognormal => {
                let z = normal_inverse(fixed(p)?, upper);
                let x = if z.is_infinite() {
                    number(z)
                } else {
                    a.add(&b.mul(&number(z))?)?
                };
                if self.kind == Kind::Normal {
                    Ok(x)
                } else {
                    x.apply(Func::Exp)
                }
            }
            Kind::Uniform if upper => b.sub(&p.mul(&b.sub(a)?)?),
            Kind::Uniform => a.add(&p.mul(&b.sub(a)?)?),
            Kind::Exponential => survival()?.div(a),
            Kind::Weibull if part == f64::from(u8::from(upper)) => Ok(number(0.0)),
            Kind::Weibull => b.mul(&survival()?.pow(&number::<T>(1.0).div(a)?)?),
            _ => Ok(number(solve(self.kind, fixed(p)?, fixed(a)?, fixed(b)?, upper))),
        }
    }
}

/// The distributions computed by the incomplete functions, and those on whole numbers.
fn tail(kind: Kind, x: f64, a: f64, b: f64, upper: bool) -> f64 {
    let k = x.floor();
    match kind {
        Kind::Gamma => gamma_tail(a, x / b, upper),
        Kind::ChiSquared => gamma_tail(0.5 * a, 0.5 * x, upper),
        Kind::Beta => beta_tail(a, b, x.clamp(0.0, 1.0), (1.0 - x).clamp(0.0, 1.0), upper),
        Kind::Student => {
            let beyond = student_tail(x.abs(), a);
            if (x > 0.0) == upper { beyond } else { 1.0 - beyond }
        }
        Kind::Fisher => {
            let r = a * x.max(0.0) / b;
            beta_tail(0.5 * a, 0.5 * b, 1.0 / (1.0 + 1.0 / r), 1.0 / (1.0 + r), upper)
        }
        Kind::Binomial | Kind::Poisson | Kind::UniformInteger
            if k < if kind == Kind::UniformInteger { a } else { 0.0 } =>
        {
            f64::from(u8::from(upper))
        }
        // X ≤ k: no success before the (n − k)-th failure
        Kind::Binomial if k >= a => f64::from(u8::from(!upper)),
        Kind::Binomial => beta_tail(k + 1.0, a - k, b, 1.0 - b, !upper),
        Kind::Poisson if k == f64::INFINITY => f64::from(u8::from(!upper)),
        Kind::Poisson => gamma_tail(k + 1.0, a, !upper),
        _ => {
            let (below, n) = ((k.min(b) - a + 1.0), b - a + 1.0);
            if upper { (n - below) / n } else { below / n }
        }
    }
}

/// z with P(Z ≤ z) = p, or P(Z > z) = p: the approximation of `erfc`'s inverse, then one step of Halley on the tail.
fn normal_inverse(p: f64, upper: bool) -> f64 {
    let (q, sign) = match p <= 0.5 {
        true => (p, if upper { 1.0 } else { -1.0 }),
        false => (1.0 - p, if upper { -1.0 } else { 1.0 }),
    };
    if q == 0.0 {
        return sign * f64::INFINITY;
    }
    let mut z = SQRT_2 * erfc_inv(2.0 * q);
    let density = (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
    if density > 0.0 {
        let step = (0.5 * libm::erfc(z / SQRT_2) - q) / density;
        z += step / (1.0 - 0.5 * z * step);
    }
    sign * z
}

/// The inverse of [`tail`] by bisection: of a continuous distribution on the numbers themselves, down to two next to
/// each other.
fn solve(kind: Kind, p: f64, a: f64, b: f64, upper: bool) -> f64 {
    if kind.discrete() {
        return solve_discrete(kind, p, a, b, upper);
    }
    let (least, most) = match kind {
        Kind::Beta => (0.0, 1.0),
        Kind::Student => (f64::NEG_INFINITY, f64::INFINITY),
        _ => (0.0, f64::INFINITY),
    };
    if p == 0.0 || p == 1.0 {
        return if (p == 1.0) == upper { least } else { most };
    }
    // in the tail that holds the digits
    let (p, upper) = if p > 0.5 { (1.0 - p, !upper) } else { (p, upper) };
    if kind == Kind::Student && p == 0.5 {
        return 0.0;
    }
    // of a symmetric distribution the positive side
    let (side, sign) = match kind {
        Kind::Student => (true, if upper { 1.0 } else { -1.0 }),
        _ => (upper, 1.0),
    };
    let beyond = |x: f64| {
        let t = tail(kind, x, a, b, side);
        if side { t < p } else { t >= p }
    };
    let (mut low, mut high) = (0u64, if kind == Kind::Beta { 1.0f64 } else { f64::MAX }.to_bits());
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if beyond(f64::from_bits(middle)) {
            high = middle
        } else {
            low = middle
        }
    }
    let (x, y) = (f64::from_bits(low), f64::from_bits(high));
    let miss = |x: f64| (tail(kind, x, a, b, side) - p).abs();
    sign * if miss(x) < miss(y) { x } else { y }
}

fn solve_discrete(kind: Kind, p: f64, a: f64, b: f64, upper: bool) -> f64 {
    let (least, most) = match kind {
        Kind::Binomial => (0.0, a),
        Kind::Poisson => (0.0, f64::INFINITY),
        _ => (a, b),
    };
    if p == 0.0 || p == 1.0 {
        return if (p == 1.0) == upper { least } else { most };
    }
    // a probability computed with a rounding still holds its own value (R's margin)
    let margin = 64.0 * f64::EPSILON;
    let enough = |k: f64| match upper {
        true => tail(kind, k, a, b, true) <= p * (1.0 + margin),
        false => tail(kind, k, a, b, false) >= p * (1.0 - margin),
    };
    let (mut low, mut high) = (least - 1.0, if most.is_finite() { most } else { a.ceil() + 1.0 });
    while most.is_infinite() && !enough(high) {
        (low, high) = (high, 2.0 * high);
    }
    while high - low > 1.0 {
        let middle = (0.5 * (low + high)).floor();
        if enough(middle) { high = middle } else { low = middle }
    }
    high
}

/// The generator of a seed and a stream, whole numbers from 0 to 2⁵³.
pub struct Draws(ChaCha20Rng);

impl Draws {
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut key = [0u8; 32];
        key[..8].copy_from_slice(&seed.to_le_bytes());
        let mut rng = ChaCha20Rng::from_seed(key);
        rng.set_stream(stream);
        Self(rng)
    }

    /// From 0 to 1, 1 excluded, in steps of 2⁻⁵³.
    fn part(&mut self) -> f64 {
        (self.0.next_u64() >> 11) as f64 * 2f64.powi(-53)
    }

    pub fn draw<T: Elem>(&mut self, law: &Law<T>) -> Result<T, Text> {
        let (a, b) = (&law.a, &law.b);
        let refused = || text!("no draws from a distribution with these parameters");
        let rng = &mut self.0;
        Ok(match law.kind {
            Kind::Normal | Kind::Lognormal => {
                let z: f64 = rand_distr::StandardNormal.sample(rng);
                let x = a.add(&b.mul(&number(z))?)?;
                if law.kind == Kind::Normal {
                    x
                } else {
                    x.apply(Func::Exp)?
                }
            }
            Kind::Uniform => a.add(&b.sub(a)?.mul(&number(self.part()))?)?,
            Kind::UniformInteger => {
                let (a, b) = (fixed(a)?, fixed(b)?);
                number((a + ((b - a + 1.0) * self.part()).floor()).min(b))
            }
            Kind::Exponential | Kind::Weibull => {
                let e: f64 = rand_distr::Exp1.sample(rng);
                match law.kind {
                    Kind::Exponential => number::<T>(e).div(a)?,
                    _ => b.mul(&number::<T>(e).pow(&number::<T>(1.0).div(a)?)?)?,
                }
            }
            kind => {
                let (a, b) = (fixed(a)?, fixed(b)?);
                number(match kind {
                    Kind::Gamma => rand_distr::Gamma::new(a, b).map_err(|_| refused())?.sample(rng),
                    Kind::ChiSquared => rand_distr::ChiSquared::new(a).map_err(|_| refused())?.sample(rng),
                    Kind::Beta => rand_distr::Beta::new(a, b).map_err(|_| refused())?.sample(rng),
                    Kind::Student => rand_distr::StudentT::new(a).map_err(|_| refused())?.sample(rng),
                    Kind::Fisher => rand_distr::FisherF::new(a, b).map_err(|_| refused())?.sample(rng),
                    Kind::Binomial => rand_distr::Binomial::new(a as u64, b)
                        .map_err(|_| refused())?
                        .sample(rng) as f64,
                    _ => rand_distr::Poisson::new(a).map_err(|_| refused())?.sample(rng),
                })
            }
        })
    }
}

/// The draws of `random` (Language.md 8.4, M4) as the reference executor makes them, for an engine that holds its
/// arrays elsewhere (Candle, LibTorch): their shape and values, and for each parameter of the distribution the
/// derivative of each draw with respect to its element, or why there is none.
pub struct RandomDraws {
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
    pub partials: Vec<Result<Vec<f64>, Text>>,
}

/// `random(seed; distribution = kind(parameters…), shape = …, stream = …)`: `kind` its `DistributionKind`, each
/// parameter a shape and its elements in row-major order, `shape` empty for one draw for each element of the
/// parameters.
pub fn random_draws(kind: &str, parameters: &[(Vec<usize>, Vec<f64>)], shape: &[usize], seed: f64, stream: f64) -> Result<RandomDraws, Text> {
    let law = Kind::of(kind).ok_or_else(|| text!("${kind} is not a distribution", kind))?;
    if parameters.len() != law.parameters() {
        return Err(text!(
            "the distribution takes ${count} parameters, not ${given}",
            count = law.parameters(),
            given = parameters.len()
        ));
    }
    let whole = |x: f64| {
        (x.fract() == 0.0 && (0.0..=2f64.powi(53)).contains(&x))
            .then_some(x as u64)
            .ok_or_else(|| text!("the seed and the stream of random numbers are whole numbers from 0 to 2^53"))
    };
    let (seed, stream) = (whole(seed)?, whole(stream)?);
    let mut out = shape.to_vec();
    let drawn = !out.is_empty();
    for (s, _) in parameters {
        let both = crate::tensor::broadcast_shape(&out, s).map_err(|e| text!("${problem}", problem = e))?;
        if drawn && both != out {
            return Err(text!(
                "a parameter of shape ${parameter} for draws of shape ${shape}",
                parameter = format!("{s:?}"),
                shape = format!("{out:?}")
            ));
        }
        out = both;
    }
    let count: usize = out.iter().product();
    // the element of a parameter of shape `s` at the n-th place of `out`, broadcast as numpy
    let at = |s: &[usize], n: usize| {
        let (mut rest, mut index, mut stride) = (n, 0, 1);
        for (axis, length) in out.iter().enumerate().rev() {
            let i = rest % length.max(&1);
            rest /= length.max(&1);
            if let Some(k) = (axis + s.len()).checked_sub(out.len()) {
                if s[k] != 1 {
                    index += i * stride;
                }
                stride *= s[k];
            }
        }
        index
    };
    let mut draws = Draws::new(seed, stream);
    let mut values = Vec::with_capacity(count);
    for n in 0..count {
        let p: Vec<f64> = parameters.iter().map(|(s, d)| d[at(s, n)]).collect();
        values.push(draws.draw(&Law::new(law, &p)?)?);
    }
    // the same draws again, each parameter in its turn the direction of a dual number
    let partials = (0..parameters.len())
        .map(|k| {
            let mut draws = Draws::new(seed, stream);
            (0..count)
                .map(|n| {
                    let p: Vec<crate::eval::Dual> = parameters
                        .iter()
                        .enumerate()
                        .map(|(j, (s, d))| crate::eval::Dual { v: d[at(s, n)], d: if j == k { 1.0 } else { 0.0 } })
                        .collect();
                    Ok(draws.draw(&Law::new(law, &p)?)?.d)
                })
                .collect::<Result<Vec<f64>, Text>>()
        })
        .collect();
    Ok(RandomDraws { shape: out, values, partials })
}
