//! Complex numbers (Language.md 8.4): the algebra of the evaluator on ℂ, which values of a model are complex, and the walk
//! that computes them beside the real ones, each in its own algebra.

use crate::eval::{Elem, Eval, Func, Tens};
use crate::model::{ModelView, Operand, OperandRef, SymbolKind};
use crate::tensor::TensorData;
use crate::{MathError, Text, text};
use num_complex::Complex64;
use std::collections::{HashMap, HashSet};

/// a / b, scaled by the larger part of b (Smith): |b|² neither overflows nor vanishes on the way.
fn quotient(a: Complex64, b: Complex64) -> Complex64 {
    if b.re.abs() >= b.im.abs() {
        let r = b.im / b.re;
        let d = b.re + b.im * r;
        Complex64::new((a.re + a.im * r) / d, (a.im - a.re * r) / d)
    } else {
        let r = b.re / b.im;
        let d = b.re * r + b.im;
        Complex64::new((a.re * r + a.im) / d, (a.im * r - a.re) / d)
    }
}

/// The root with a real part from 0 on; the cut is the negative real axis, where it is i√|z|.
fn square_root(z: Complex64) -> Complex64 {
    if z.re == 0.0 && z.im == 0.0 {
        return Complex64::new(0.0, z.im);
    }
    // a half of the sum, not the sum: no overflow
    let t = (z.re.abs() / 2.0 + z.re.hypot(z.im) / 2.0).sqrt();
    if z.re >= 0.0 {
        Complex64::new(t, z.im / (2.0 * t))
    } else {
        Complex64::new(z.im.abs() / (2.0 * t), t.copysign(z.im))
    }
}

fn logarithm(z: Complex64) -> Complex64 {
    let (x, y) = (z.re.abs().max(z.im.abs()), z.re.abs().min(z.im.abs()));
    let r = x.hypot(y);
    // ln √(x² + y²) next to 1: from what the square is beyond 1
    let re = if (0.5..2.0).contains(&r) {
        0.5 * ((x - 1.0) * (x + 1.0) + y * y).ln_1p()
    } else {
        r.ln()
    };
    Complex64::new(re, z.arg())
}

fn hyperbolic_tangent(z: Complex64) -> Complex64 {
    if z.re.abs() > 20.0 {
        // cosh² is e^{2|x|}/4 here
        return Complex64::new(
            1f64.copysign(z.re),
            4.0 * z.im.sin() * z.im.cos() * (-2.0 * z.re.abs()).exp(),
        );
    }
    // sinh x cosh x + i sin y cos y over sinh² x + cos² y
    let d = z.re.sinh().powi(2) + z.im.cos().powi(2);
    Complex64::new(z.re.sinh() * z.re.cosh() / d, z.im.sin() * z.im.cos() / d)
}

impl Elem for Complex64 {
    fn constant(v: f64) -> Self {
        Complex64::new(v, 0.0)
    }
    /// The value when it is real: a position, an exponent.
    fn as_constant(&self) -> Option<f64> {
        (self.im == 0.0).then_some(self.re)
    }
    fn of_parts(re: f64, im: f64) -> Option<Self> {
        Some(Complex64::new(re, im))
    }
    fn complex(&self) -> Option<Complex64> {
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
        Ok(quotient(*self, *o))
    }
    fn neg(&self) -> Self {
        -self
    }
    fn squared_modulus(&self) -> Result<Self, Text> {
        Ok(Self::constant(self.norm_sqr()))
    }
    fn equals(&self, o: &Self) -> Option<bool> {
        Some(self == o)
    }
    fn any_part(&self, of: fn(f64) -> bool) -> Option<bool> {
        Some(of(self.re) || of(self.im))
    }
    fn powf(&self, e: f64) -> Result<Self, Text> {
        if e.fract() == 0.0 && e.abs() < f64::from(i32::MAX) {
            let p = self.powu(e.abs() as u32);
            return Ok(if e < 0.0 { quotient(Self::constant(1.0), p) } else { p });
        }
        if *self == Self::constant(0.0) && e > 0.0 {
            return Ok(Self::constant(0.0));
        }
        Ok((logarithm(*self) * e).exp())
    }
    fn pow(&self, p: &Self) -> Result<Self, Text> {
        match p.as_constant() {
            Some(e) => self.powf(e),
            None => Ok((logarithm(*self) * p).exp()),
        }
    }
    fn apply(&self, f: Func) -> Result<Self, Text> {
        Ok(match f {
            Func::Sqrt => square_root(*self),
            Func::Exp => self.exp(),
            Func::Log => logarithm(*self),
            Func::Cos => self.cos(),
            Func::Sin => self.sin(),
            Func::Cosh => self.cosh(),
            Func::Sinh => self.sinh(),
            Func::Tanh => hyperbolic_tangent(*self),
            // tan z = −i tanh(iz)
            Func::Tan => {
                let t = hyperbolic_tangent(Complex64::new(-self.im, self.re));
                Complex64::new(t.im, -t.re)
            }
            Func::Abs => Self::constant(self.re.hypot(self.im)),
            Func::Real => Self::constant(self.re),
            Func::Imag => Self::constant(self.im),
            Func::Arg => Self::constant(self.arg()),
            Func::Conj => self.conj(),
            _ => {
                return Err(text!(
                    "the function ${name} of a complex number",
                    name = format!("{f:?}")
                ));
            }
        })
    }
}

/// Which transformations of a model have complex numbers.
#[derive(Debug, Default)]
pub struct Types {
    /// Those whose value is complex.
    values: HashSet<String>,
    /// Those and the ones that read them: computed in the complex algebra.
    touched: HashSet<String>,
    /// The complex factors of the decompositions, by the id of their `Matrix`.
    factors: HashSet<String>,
}

impl Types {
    /// The types of the model `view`; `E013` at the first operation that does not take its complex operands.
    pub fn of(view: &ModelView<'_>) -> Result<Self, MathError> {
        let mut types = Self::default();
        let roots: Vec<String> = view.symbols().filter_map(|s| view.transformation_of(&s.name)).collect();
        // the decompositions first, since their factors are read as matrices and not as their results
        let (decompositions, others): (Vec<String>, Vec<String>) = view
            .linked_transformations()
            .into_iter()
            .partition(|t| view.record("moqui.math.MatrixDecomposition", t).is_some());
        let roots = [decompositions, others, roots].concat();
        for id in view.topological(&roots)? {
            let operands: Vec<(&str, bool)> = view
                .operands(&id)
                .iter()
                .map(|o| (o.role.as_str(), types.operand(view, o)))
                .collect();
            let attrs = view.transformation(&id);
            let field = |f: &str| attrs.and_then(|a| a.get(f)).filter(|v| !v.is_empty());
            let ty = field("transformationTypeEnumId").cloned().unwrap_or_default();
            // neither reads a complex number nor gives one, as a transform does
            if !operands.iter().any(|(_, complex)| *complex) && !math_ir::complex::gives(&ty) {
                continue;
            }
            let refused = |m: Text| {
                MathError::coded(
                    "E013",
                    text!("Transformation ${id} (${operation}): ${problem}", id = &id, operation = &ty, problem = @m),
                    &id,
                )
            };
            let Some(complex) = math_ir::complex::value(&ty, operands) else {
                return Err(refused(text!("the operation does not take complex numbers")));
            };
            types.touched.insert(id.clone());
            if complex {
                // a number of a `Parameter` and a real `Tensor` have no place for an imaginary part
                let real = field("resultParameterId")
                    .or_else(|| field("resultTensorId").filter(|t| !is_complex_type(view, t)));
                if let Some(record) = real {
                    return Err(refused(text!(
                        "the complex result has the real record ${record}",
                        record
                    )));
                }
                if let Some(d) = view.record("moqui.math.MatrixDecomposition", &id) {
                    for field in ["leftMatrixId", "diagMatrixId", "rightMatrixId"] {
                        if let Some(m) = d.get(field).filter(|_| !math_ir::complex::real_factor(&ty, field)) {
                            types.factors.insert(m.clone());
                        }
                    }
                }
                types.values.insert(id);
            }
        }
        Ok(types)
    }

    /// Whether the decomposition `id` is of a complex matrix.
    pub fn complex(&self, id: &str) -> bool {
        self.values.contains(id)
    }

    /// Whether the model computes with complex numbers.
    pub fn any(&self) -> bool {
        !self.touched.is_empty()
    }

    /// A transformation that reads or gives complex numbers, the first by id.
    pub fn first(&self) -> Option<&String> {
        self.touched.iter().min()
    }

    fn operand(&self, view: &ModelView<'_>, o: &OperandRef) -> bool {
        let (entity, id) = match &o.operand {
            Operand::Transformation(t) => return self.values.contains(t),
            Operand::Vector(id) => ("moqui.math.Vector", id),
            Operand::Matrix(id) => ("moqui.math.Matrix", id),
            Operand::Tensor(id) => ("moqui.math.Tensor", id),
            Operand::Parameter(_) | Operand::Enum(_) => return false,
        };
        match view.computed_by(entity, id) {
            Some(t) => self.values.contains(&t),
            None => self.factors.contains(id) || view.is_complex(entity, id),
        }
    }
}

fn is_complex_type(view: &ModelView<'_>, tensor: &str) -> bool {
    view.record("moqui.math.Tensor", tensor)
        .and_then(|a| a.get("dataTypeEnumId"))
        .is_some_and(|t| t.starts_with("DtComplex"))
}

/// A model with complex numbers on `engine`, which computes with real ones only: `E013` before it starts.
pub fn refuse(view: &ModelView<'_>, engine: &str) -> Result<(), MathError> {
    let given = view
        .symbols()
        .find(|s| s.kind == SymbolKind::Array && view.is_complex(&s.entity, &s.record));
    let types = Types::of(view)?;
    let Some(record) = types
        .first()
        .or(given.map(|s| &s.record))
        .or(view.complex_array())
        .cloned()
    else {
        return Ok(());
    };
    Err(MathError::coded(
        "E013",
        text!(
            "engine ${engine} computes with real numbers: ${record} is complex (docs/Providers.md)",
            engine,
            record = &record
        ),
        &record,
    ))
}

/// The values of a model with complex numbers: what reads or gives one in the complex algebra, the rest in the real one
/// with all its operations.
pub struct Walk<'w, 'v, 'a> {
    real: &'w mut Eval<'v, 'a, f64>,
    complex: Eval<'v, 'a, Complex64>,
    types: Types,
}

impl<'w, 'v, 'a> Walk<'w, 'v, 'a> {
    /// Beside `real`, whose overrides (the factors of a decomposition) it reads.
    pub fn new(real: &'w mut Eval<'v, 'a, f64>, types: Types) -> Self {
        let mut complex: Eval<'v, 'a, Complex64> = Eval::new(real.view);
        (complex.stop, complex.linalg) = (real.stop.clone(), real.linalg);
        complex.overrides = real
            .overrides
            .iter()
            .map(|(k, v)| (k.clone(), lifted(v)))
            .collect::<HashMap<_, _>>();
        Self { real, complex, types }
    }

    /// The value of a symbol.
    pub fn symbol(&mut self, name: &str) -> Result<TensorData, MathError> {
        let view = self.real.view;
        let Some(t) = view
            .symbol(name)
            .filter(|s| s.kind == SymbolKind::Computed)
            .and_then(|_| view.transformation_of(name))
        else {
            return crate::evaluate_symbol(view, self.real, name);
        };
        self.settle(&t)?;
        if !self.types.values.contains(&t) {
            return crate::evaluate_symbol(view, self.real, name);
        }
        Ok(parts(&self.complex.overrides[&t]))
    }

    /// The operand of a decomposition of a complex matrix, with its imaginary part (Language.md 8.4).
    pub fn complex_operand(&mut self, o: &OperandRef) -> Result<TensorData, MathError> {
        if let Operand::Transformation(t) = &o.operand {
            self.settle(t)?;
        }
        Ok(parts(&self.complex.operand(o)?))
    }

    /// A factor of a decomposition in place of its matrix `id`; one with an imaginary part only for the complex numbers.
    pub fn put(&mut self, id: &str, value: &TensorData) -> Result<(), MathError> {
        let complex = Tens::<Complex64>::from_data(value).map_err(MathError::new)?;
        if value.imaginary.is_none() {
            self.real.overrides.insert(id.to_string(), Tens::from_f64(value));
        }
        self.complex.overrides.insert(id.to_string(), complex);
        Ok(())
    }

    /// The operand of a decomposition of a real matrix.
    pub fn real_operand(&mut self, o: &OperandRef) -> Result<Tens<f64>, MathError> {
        self.real.operand(o)
    }

    /// The decomposition `id` is of a complex matrix.
    pub fn is_complex(&self, id: &str) -> bool {
        self.types.complex(id)
    }

    /// The value of transformation `t` and of those under it, each in its algebra.
    fn settle(&mut self, t: &str) -> Result<(), MathError> {
        let view = self.real.view;
        for id in view.evaluation_order(&[t.to_string()], &|id| self.complex.overrides.contains_key(id))? {
            if self.complex.overrides.contains_key(&id) {
                continue;
            }
            if !self.types.touched.contains(&id) {
                let v = self.real.transformation(&id)?;
                self.complex.overrides.insert(id, lifted(&v));
                continue;
            }
            let v = self.complex.transformation(&id)?;
            if !self.types.values.contains(&id) {
                self.real.overrides.insert(id.clone(), v.each(|z| z.re)?);
            }
            self.complex.overrides.insert(id, v);
        }
        Ok(())
    }
}

fn parts(v: &Tens<Complex64>) -> TensorData {
    TensorData {
        shape: v.shape.clone(),
        data: v.data.iter().map(|z| z.re).collect(),
        imaginary: Some(v.data.iter().map(|z| z.im).collect()),
    }
}

fn lifted(v: &Tens<f64>) -> Tens<Complex64> {
    Tens {
        shape: v.shape.clone(),
        data: v.data.iter().map(|x| Complex64::new(*x, 0.0)).collect(),
    }
}
