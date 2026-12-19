//! Derivatives with respect to an array (Language.md 8.11, M8): gradient, Jacobian, Hessian, J v and Jᵀ w. Forward, one
//! walk of the rule along each direction; backward, one walk that records every operation on a tape, then the tape
//! read from its end ([`Taped`]).

use crate::eval::{Dual, Elem, Eval, Func, Tens, derivs, records_of};
use crate::model::{Operand, OperandRef};
use crate::{MathError, Text, text};
use std::cell::RefCell;
use std::collections::HashSet;

pub const TYPES: [&str; 5] = ["TtGradient", "TtJacobian", "TtHessian", "TtJvp", "TtVjp"];

/// The operations whose rule a backward walk does not record: they derive or integrate inside.
const FORWARD_ONLY: [&str; 7] = [
    "TtDerivative",
    "TtIntegral",
    "TtGradient",
    "TtJacobian",
    "TtHessian",
    "TtJvp",
    "TtVjp",
];

/// The numbers a tape is written in: `f64`, or [`Dual`] for the derivatives of a gradient along a direction.
pub trait Number: Elem + Copy + 'static {
    /// g′ at the number.
    fn slope(&self, f: Func) -> Self;
    fn is_zero(&self) -> bool;
    fn tape() -> &'static std::thread::LocalKey<RefCell<Tape<Self>>>;
    fn plus(self, o: Self) -> Self;
    fn by(self, o: Self) -> Self;
}

/// The operations in the order they were computed: for each, the numbers it read (their place on the tape from 1, 0 for
/// none) and its derivative with respect to them.
#[derive(Debug)]
pub struct Tape<U> {
    nodes: Vec<([u32; 2], [U; 2])>,
    limit: usize,
}

impl<U> Tape<U> {
    const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            limit: 0,
        }
    }
}

thread_local! {
    static NUMBERS: RefCell<Tape<f64>> = const { RefCell::new(Tape::new()) };
    static DUALS: RefCell<Tape<Dual>> = const { RefCell::new(Tape::new()) };
}

impl Number for f64 {
    fn slope(&self, f: Func) -> Self {
        derivs(f, *self).1
    }
    fn is_zero(&self) -> bool {
        *self == 0.0
    }
    fn tape() -> &'static std::thread::LocalKey<RefCell<Tape<Self>>> {
        &NUMBERS
    }
    fn plus(self, o: Self) -> Self {
        self + o
    }
    fn by(self, o: Self) -> Self {
        self * o
    }
}

impl Number for Dual {
    fn slope(&self, f: Func) -> Self {
        let (_, first, second) = derivs(f, self.v);
        Dual {
            v: first,
            d: crate::eval::times(second, self.d),
        }
    }
    fn is_zero(&self) -> bool {
        self.v == 0.0 && self.d == 0.0
    }
    fn tape() -> &'static std::thread::LocalKey<RefCell<Tape<Self>>> {
        &DUALS
    }
    fn plus(self, o: Self) -> Self {
        Dual {
            v: self.v + o.v,
            d: self.d + o.d,
        }
    }
    fn by(self, o: Self) -> Self {
        Dual {
            v: self.v * o.v,
            d: self.d * o.v + self.v * o.d,
        }
    }
}

/// A number and its place on the tape of the thread, from 1; 0 for one that depends on no variable.
#[derive(Debug, Clone, Copy)]
pub struct Taped<U> {
    v: U,
    at: u32,
}

impl<U: Number> Taped<U> {
    fn record(v: U, by: [(u32, U); 2]) -> Self {
        if by[0].0 == 0 && by[1].0 == 0 {
            return Self { v, at: 0 };
        }
        let at = U::tape().with_borrow_mut(|t| {
            // one past the limit is enough to refuse the run; what follows is not kept
            if t.nodes.len() <= t.limit {
                t.nodes.push(([by[0].0, by[1].0], [by[0].1, by[1].1]));
            }
            t.nodes.len() as u32
        });
        Self { v, at }
    }

    /// The same, or why the tape cannot hold it.
    fn held(self) -> Result<Self, Text> {
        let (full, limit) = U::tape().with_borrow(|t| (t.nodes.len() > t.limit, t.limit));
        match full {
            false => Ok(self),
            true => Err(text!(
                "a derivative read backward keeps every operation of its function, here more than ${limit}, the number that max-tensor-bytes holds: `jacobian` and `jvp` keep none",
                limit
            )),
        }
    }

    fn one(&self, v: U, slope: U) -> Self {
        Self::record(v, [(self.at, slope), (0, slope)])
    }
}

impl<U: Number> Elem for Taped<U> {
    fn constant(v: f64) -> Self {
        Self {
            v: U::constant(v),
            at: 0,
        }
    }
    fn as_constant(&self) -> Option<f64> {
        if self.at == 0 { self.v.as_constant() } else { None }
    }
    fn primal(&self) -> Option<f64> {
        self.v.primal()
    }
    fn add(&self, o: &Self) -> Result<Self, Text> {
        let one = U::constant(1.0);
        Self::record(self.v.add(&o.v)?, [(self.at, one), (o.at, one)]).held()
    }
    fn sub(&self, o: &Self) -> Result<Self, Text> {
        Self::record(
            self.v.sub(&o.v)?,
            [(self.at, U::constant(1.0)), (o.at, U::constant(-1.0))],
        )
        .held()
    }
    fn mul(&self, o: &Self) -> Result<Self, Text> {
        Self::record(self.v.mul(&o.v)?, [(self.at, o.v), (o.at, self.v)]).held()
    }
    fn div(&self, o: &Self) -> Result<Self, Text> {
        let quotient = self.v.div(&o.v)?;
        let below = quotient.div(&o.v)?.neg();
        Self::record(quotient, [(self.at, U::constant(1.0).div(&o.v)?), (o.at, below)]).held()
    }
    fn neg(&self) -> Self {
        self.one(self.v.neg(), U::constant(-1.0))
    }
    fn powf(&self, e: f64) -> Result<Self, Text> {
        let slope = match e {
            0.0 => U::constant(0.0),
            _ => U::constant(e).mul(&self.v.powf(e - 1.0)?)?,
        };
        self.one(self.v.powf(e)?, slope).held()
    }
    fn apply(&self, f: Func) -> Result<Self, Text> {
        self.one(self.v.apply(f)?, self.v.slope(f)).held()
    }
}

/// The tape of the thread while one function is derived; what was there before comes back at the end.
struct Recording<U: Number>(Option<Tape<U>>);

impl<U: Number> Recording<U> {
    /// The tape begins with `variables` numbers that read nothing.
    fn start(variables: usize, limit: usize) -> Self {
        let zero = U::constant(0.0);
        let nodes = vec![([0, 0], [zero, zero]); variables];
        Self(Some(U::tape().replace(Tape {
            nodes,
            limit: limit.max(variables).min(u32::MAX as usize - 1),
        })))
    }
}

impl<U: Number> Drop for Recording<U> {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            U::tape().set(before);
        }
    }
}

/// The derivatives of Σ wₖ yₖ with respect to the first `variables` numbers of the tape.
fn backward<U: Number>(y: &[Taped<U>], w: &[U], variables: usize) -> Vec<U> {
    U::tape().with_borrow(|t| {
        let mut total = vec![U::constant(0.0); t.nodes.len()];
        for (y, w) in y.iter().zip(w) {
            if y.at > 0 {
                let of = &mut total[y.at as usize - 1];
                *of = of.plus(*w);
            }
        }
        for k in (variables..t.nodes.len()).rev() {
            let so_far = total[k];
            if so_far.is_zero() {
                continue;
            }
            let (from, slope) = &t.nodes[k];
            for (at, slope) in from.iter().zip(slope) {
                // a slope of 0 gives 0 also below an infinite one: ‖e‖ at e = 0 has the subgradient 0, as forward
                if *at > 0 && !slope.is_zero() {
                    let of = &mut total[*at as usize - 1];
                    *of = of.plus(slope.by(so_far));
                }
            }
        }
        total.truncate(variables);
        total
    })
}

impl<'v, 'a, T: Elem> Eval<'v, 'a, T> {
    /// The value of a derivative with respect to an array (Language.md 8.11).
    pub(crate) fn array_derivative(&mut self, id: &str, ty: &str, ops: &[OperandRef]) -> Result<Tens<T>, MathError> {
        let role = |r: &str| ops.iter().find(|o| o.role == r);
        let coded = |code: &'static str, m: Text| {
            MathError::coded(
                code,
                text!("Transformation ${id} (${operation}): ${problem}", id, operation = ty, problem = @m),
                id,
            )
        };
        let missing = |r: &str| coded("E010", text!("the role ${role} is missing", role = r));
        let function = role("TotSingle").ok_or_else(|| missing("TotSingle"))?;
        let Some(variable) = role("TotVariable") else {
            // `∇u` of the unknown of an equation
            return Err(coded("E013", text!("only a function has a derivative here")));
        };
        let x = self.operand(variable)?;
        let n = x.data.len();
        let unit = |i: usize| (0..n).map(|k| T::constant(f64::from(i == k))).collect::<Vec<T>>();
        let scalar = |shape: &[usize]| match shape.iter().product::<usize>() {
            1 => Ok(()),
            _ => Err(coded(
                "E014",
                text!(
                    "the function has the shape ${shape}: it is not a scalar",
                    shape = format!("{shape:?}")
                ),
            )),
        };
        let argument = |s: &mut Self| s.operand(role("TotArgument").ok_or_else(|| missing("TotArgument"))?);
        let fits = |given: &[usize], wanted: &[usize]| match given == wanted {
            true => Ok(()),
            false => Err(coded(
                "E014",
                text!(
                    "an array of shape ${given} in the place of one of ${wanted}",
                    given = format!("{given:?}"),
                    wanted = format!("{wanted:?}")
                ),
            )),
        };
        let one = |m: Text| coded("E013", m);
        match ty {
            "TtJvp" => {
                let v = argument(self)?;
                fits(&v.shape, &x.shape)?;
                T::along(self, id, function, variable, &[v.data])
            }
            "TtGradient" => {
                if let Some(g) = T::backward(self, id, function, variable, None)? {
                    scalar(&g.0)?;
                    return Ok(Tens {
                        shape: x.shape,
                        data: g.1,
                    });
                }
                let mut data = Vec::with_capacity(n);
                for i in 0..n {
                    let d = T::along(self, id, function, variable, &[unit(i)])?;
                    scalar(&d.shape)?;
                    data.extend(d.data);
                }
                Ok(Tens { shape: x.shape, data })
            }
            "TtVjp" => {
                let w = argument(self)?;
                if let Some(g) = T::backward(self, id, function, variable, Some(&w))? {
                    fits(&w.shape, &g.0)?;
                    return Ok(Tens {
                        shape: x.shape,
                        data: g.1,
                    });
                }
                let mut data = Vec::with_capacity(n);
                for i in 0..n {
                    let d = T::along(self, id, function, variable, &[unit(i)])?;
                    fits(&w.shape, &d.shape)?;
                    let mut sum = T::constant(0.0);
                    for (a, b) in d.data.iter().zip(&w.data) {
                        sum = a.mul(b).and_then(|p| sum.add(&p)).map_err(one)?;
                    }
                    data.push(sum);
                }
                Ok(Tens { shape: x.shape, data })
            }
            "TtJacobian" => {
                let mut columns = Vec::with_capacity(n);
                for i in 0..n {
                    columns.push(T::along(self, id, function, variable, &[unit(i)])?);
                }
                let rows = columns.first().map(|c| c.shape.clone()).unwrap_or_default();
                let count: usize = rows.iter().product();
                let data = (0..count * n).map(|k| columns[k % n].data[k / n].clone()).collect();
                Ok(Tens {
                    shape: [rows, x.shape].concat(),
                    data,
                })
            }
            _ => {
                let shape = [x.shape.clone(), x.shape].concat();
                if let Some((of, data)) = T::backward_twice(self, id, function, variable)? {
                    scalar(&of)?;
                    return Ok(Tens { shape, data });
                }
                let mut data = vec![T::constant(0.0); n * n];
                for i in 0..n {
                    for j in i..n {
                        let d = T::along(self, id, function, variable, &[unit(i), unit(j)])?;
                        scalar(&d.shape)?;
                        data[i * n + j] = d.data[0].clone();
                        data[j * n + i] = d.data[0].clone();
                    }
                }
                Ok(Tens { shape, data })
            }
        }
    }

    /// Whether a backward walk records the whole rule of `function`.
    fn recorded(&self, function: &OperandRef) -> Result<bool, MathError> {
        let Operand::Transformation(t) = &function.operand else {
            return Ok(true);
        };
        let (mut open, mut seen) = (vec![t.clone()], HashSet::new());
        while let Some(t) = open.pop() {
            if !seen.insert(t.clone()) {
                continue;
            }
            let ty = self
                .view
                .transformation(&t)
                .and_then(|a| a.get("transformationTypeEnumId"));
            if ty.is_some_and(|ty| FORWARD_ONLY.contains(&ty.as_str())) {
                return Ok(false);
            }
            open.extend(self.view.dependencies(&t));
        }
        Ok(true)
    }
}

/// The shape of the function's value and the derivatives of its sum, or of its sum by `w`, with respect to `variable`,
/// in one backward walk for each of the numbers `seed` gives (a direction of duals); `None` when the rule derives or
/// integrates inside.
pub(crate) fn backward_walks<U: Number>(
    walk: &mut Eval<'_, '_, f64>,
    id: &str,
    function: &OperandRef,
    variable: &OperandRef,
    w: Option<&Tens<f64>>,
    walks: usize,
    seed: impl Fn(usize, usize, f64) -> U,
    mut each: impl FnMut(Vec<U>),
) -> Result<Option<Vec<usize>>, MathError> {
    if !walk.recorded(function)? {
        return Ok(None);
    }
    let x = walk.operand(variable)?;
    let n = x.data.len();
    let variables = std::slice::from_ref(variable);
    records_of(variables, id)?;
    let limit = walk.max_bytes / std::mem::size_of::<([u32; 2], [U; 2])>();
    let mut shape = Vec::new();
    for pass in 0..walks {
        let _tape = Recording::<U>::start(n, limit);
        let y = walk.in_numbers(
            id,
            function,
            variables,
            |v| Taped {
                v: U::constant(*v),
                at: 0,
            },
            |i, v, _| Taped {
                v: seed(pass, i, *v),
                at: i as u32 + 1,
            },
        )?;
        let ones = match w {
            Some(w) if w.data.len() == y.data.len() => w.data.iter().map(|w| U::constant(*w)).collect(),
            _ => vec![U::constant(1.0); y.data.len()],
        };
        each(backward(&y.data, &ones, n));
        shape = y.shape;
    }
    Ok(Some(shape))
}
