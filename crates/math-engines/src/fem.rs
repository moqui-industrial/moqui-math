//! `MmsmFem`: weak forms on a mesh (Language.md 8.15) with Lagrange elements of degree 1 and 2 on segments, triangles and
//! tetrahedra. No library of finite elements takes a form written by the user (docs/Decisions.md): the assembly is here,
//! the sparse system goes to faer.
//!
//! Each integral is read at all the points of many cells in one walk of its DAG, with [`Form`] numbers: polynomials of
//! degree 2 in the values and the derivatives of the fields at the point, whose coefficients are the values at those points. The
//! coefficient of the derivative i of v times the derivative j of u is what the element matrix needs.

use crate::eval::{Binary, Elem, Eval, Func, OnMesh, Quad, Tens, func_f64};
use crate::faer_provider::Factor;
use crate::mesh::{Bary, Geometry, Mesh, Nodes, Side, on_side, rule};
use crate::model::{ModelView, Operand, OperandRef};
use crate::outline::{self, Loop};
use crate::sparse::Sparse;
use crate::tensor::TensorData;
use crate::{Inputs, MathError, MathProvider, Outputs, Plan, PlanRequest, RunBudget, Text, text};
use math_ir::MathIr;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;
use std::sync::LazyLock;

mod time;

/// The points of one walk of an integrand.
const POINTS: usize = 2048;
/// The elements of the matrix that wait to be added to those of the same place.
const PENDING: usize = 1 << 22;
/// A system whose condition is beyond this one has no digit right: it is singular but for the rounding.
const SINGULAR: f64 = 1.0 / f64::EPSILON;

/// A number at each point of a walk, or the same at all of them.
#[derive(Debug, Clone, PartialEq)]
enum Val {
    One(f64),
    Each(Rc<[f64]>),
}

impl Val {
    fn at(&self, p: usize) -> f64 {
        match self {
            Val::One(v) => *v,
            Val::Each(v) => v[p],
        }
    }

    fn with(&self, o: &Val, f: impl Fn(f64, f64) -> f64) -> Val {
        match (self, o) {
            (Val::One(a), Val::One(b)) => Val::One(f(*a, *b)),
            (Val::Each(a), Val::One(b)) => Val::Each(a.iter().map(|a| f(*a, *b)).collect()),
            (Val::One(a), Val::Each(b)) => Val::Each(b.iter().map(|b| f(*a, *b)).collect()),
            (Val::Each(a), Val::Each(b)) => Val::Each(a.iter().zip(b.iter()).map(|(a, b)| f(*a, *b)).collect()),
        }
    }

    fn try_each(&self, f: impl Fn(f64) -> Result<f64, Text>) -> Result<Val, Text> {
        Ok(match self {
            Val::One(a) => Val::One(f(*a)?),
            Val::Each(a) => Val::Each(a.iter().map(|a| f(*a)).collect::<Result<_, Text>>()?),
        })
    }

    fn uniform(&self) -> Option<f64> {
        match self {
            Val::One(v) => Some(*v),
            Val::Each(v) => v.first().copied().filter(|a| v.iter().all(|b| b == a)),
        }
    }

    fn is_zero(&self) -> bool {
        *self == Val::One(0.0)
    }

    /// 0 at every point.
    fn vanishes(&self) -> bool {
        match self {
            Val::One(v) => *v == 0.0,
            Val::Each(v) => v.iter().all(|x| *x == 0.0),
        }
    }
}

/// A polynomial of degree at most 2 in the values and the derivatives of the fields, at each point.
///
/// For Newton's method (Language.md 8.15, Equations that are not linear) the variables below `cut` are the corrections δ of
/// the unknowns at the values of the step, in `c`: a product of two of them is left out, and a function of them is its
/// value and its derivative there. A variable from `cut` up is of a test function, which stays linear. `cut` is 0 otherwise.
#[derive(Debug, Clone)]
pub struct Form {
    c: Val,
    lin: BTreeMap<usize, Val>,
    quad: BTreeMap<(usize, usize), Val>,
    cut: usize,
}

impl Form {
    fn known(c: Val) -> Self {
        Self {
            c,
            lin: BTreeMap::new(),
            quad: BTreeMap::new(),
            cut: 0,
        }
    }

    fn var(i: usize) -> Self {
        Self {
            lin: BTreeMap::from([(i, Val::One(1.0))]),
            ..Self::known(Val::One(0.0))
        }
    }

    /// The value `c` of an unknown at the points, and its correction, the variable `i`, for Newton's method.
    fn step(c: Val, i: usize, cut: usize) -> Self {
        Self {
            lin: BTreeMap::from([(i, Val::One(1.0))]),
            cut,
            ..Self::known(c)
        }
    }

    fn is_known(&self) -> bool {
        self.lin.is_empty() && self.quad.is_empty()
    }

    /// Whether it holds a test function, for Newton's method.
    fn has_tests(&self) -> bool {
        !self.quad.is_empty() || self.lin.keys().any(|k| *k >= self.cut)
    }

    fn scale(&self, k: &Val) -> Self {
        // a coefficient that is not there stays so, whatever multiplies it
        let by = |v: &Val| {
            if v.is_zero() || k.is_zero() {
                Val::One(0.0)
            } else {
                v.with(k, |a, b| a * b)
            }
        };
        let mut out = Self::known(by(&self.c));
        out.cut = self.cut;
        out.lin = self
            .lin
            .iter()
            .map(|(i, v)| (*i, by(v)))
            .filter(|(_, v)| !v.is_zero())
            .collect();
        out.quad = self
            .quad
            .iter()
            .map(|(i, v)| (*i, by(v)))
            .filter(|(_, v)| !v.is_zero())
            .collect();
        out
    }

    fn plus(&self, o: &Self, k: f64) -> Self {
        fn join<K: Ord + Copy>(a: &mut BTreeMap<K, Val>, b: &BTreeMap<K, Val>, k: f64) {
            for (i, v) in b {
                let sum = a.get(i).unwrap_or(&Val::One(0.0)).with(v, |x, y| x + k * y);
                if sum.is_zero() {
                    a.remove(i);
                } else {
                    a.insert(*i, sum);
                }
            }
        }
        let mut out = self.clone();
        out.cut = self.cut.max(o.cut);
        out.c = out.c.with(&o.c, |x, y| x + k * y);
        join(&mut out.lin, &o.lin, k);
        join(&mut out.quad, &o.quad, k);
        out
    }

    fn unknown(what: String) -> Text {
        text!(
            "${function} of the unknowns: not a polynomial of degree 2",
            function = what
        )
    }

    fn test_inside(what: String) -> Text {
        text!("${operation} of a test function: a weak form is linear in its test functions", operation = what)
    }

    /// g(self) with g and its derivative at each point by `g`, for Newton's method: without a test function.
    fn chain(&self, what: &str, g: impl Fn(f64) -> (f64, f64)) -> Result<Self, Text> {
        if self.has_tests() {
            return Err(Self::test_inside(what.to_string()));
        }
        let (value, slope) = match &self.c {
            Val::One(v) => {
                let (a, b) = g(*v);
                (Val::One(a), Val::One(b))
            }
            Val::Each(v) => {
                let (a, b): (Vec<f64>, Vec<f64>) = v.iter().map(|v| g(*v)).unzip();
                (Val::Each(a.into()), Val::Each(b.into()))
            }
        };
        let mut out = Self { c: Val::One(0.0), ..self.scale(&slope) };
        out.c = value;
        Ok(out)
    }

    /// The product for Newton's method: the terms of two corrections are left out.
    fn product(&self, o: &Self) -> Result<Self, Text> {
        let cut = self.cut.max(o.cut);
        let lines = |f: &Self| Self { quad: BTreeMap::new(), c: Val::One(0.0), ..f.clone() };
        let mut out = lines(self).scale(&o.c).plus(&lines(o).scale(&self.c), 1.0);
        let squares = |f: &Self| Self { lin: BTreeMap::new(), c: Val::One(0.0), ..f.clone() };
        out = out.plus(&squares(self).scale(&o.c), 1.0).plus(&squares(o).scale(&self.c), 1.0);
        out.c = self.c.with(&o.c, |a, b| a * b);
        out.cut = cut;
        let twice = || Err(text!("a product of two test functions: a weak form is linear in its test functions"));
        for (i, a) in &self.lin {
            for (j, b) in &o.lin {
                match (*i < cut, *j < cut) {
                    (true, true) => {}
                    (false, false) => return twice(),
                    _ => {
                        let product = Self {
                            quad: BTreeMap::from([((*i.min(j), *i.max(j)), a.with(b, |a, b| a * b))]),
                            cut,
                            ..Self::known(Val::One(0.0))
                        };
                        out = out.plus(&product, 1.0);
                    }
                }
            }
        }
        // a correction and a test function times a correction is left out; times a test function it is not linear
        let beside = |q: &Self, l: &Self| q.quad.is_empty() || l.quad.is_empty() && l.lin.keys().all(|k| *k < cut);
        if !beside(self, o) || !beside(o, self) {
            return twice();
        }
        Ok(out)
    }
}

impl Elem for Form {
    fn constant(v: f64) -> Self {
        Self::known(Val::One(v))
    }
    fn as_constant(&self) -> Option<f64> {
        self.is_known().then(|| self.c.uniform())?
    }
    fn samples(&self) -> Option<Vec<f64>> {
        self.is_known().then(|| match &self.c {
            Val::One(v) => vec![*v],
            Val::Each(v) => v.to_vec(),
        })
    }
    fn of_samples(v: Vec<f64>) -> Self {
        Self::known(if let [one] = v[..] {
            Val::One(one)
        } else {
            Val::Each(v.into())
        })
    }
    fn add(&self, o: &Self) -> Result<Self, Text> {
        Ok(self.plus(o, 1.0))
    }
    fn sub(&self, o: &Self) -> Result<Self, Text> {
        Ok(self.plus(o, -1.0))
    }
    fn mul(&self, o: &Self) -> Result<Self, Text> {
        if self.is_known() && o.is_known() {
            return Ok(Self::known(self.c.with(&o.c, |a, b| a * b)));
        }
        if o.is_known() {
            return Ok(self.scale(&o.c));
        }
        if self.is_known() {
            return Ok(o.scale(&self.c));
        }
        if self.cut.max(o.cut) > 0 {
            return self.product(o);
        }
        if !self.quad.is_empty() || !o.quad.is_empty() {
            return Err(text!("a polynomial of degree above 2"));
        }
        let lines = Self {
            quad: BTreeMap::new(),
            c: Val::One(0.0),
            lin: self.lin.clone(),
            cut: 0,
        };
        let mut out = lines.scale(&o.c).plus(&o.scale(&self.c), 1.0);
        for (i, a) in &self.lin {
            for (j, b) in &o.lin {
                let product = Self {
                    quad: BTreeMap::from([(if i <= j { (*i, *j) } else { (*j, *i) }, a.with(b, |a, b| a * b))]),
                    ..Self::known(Val::One(0.0))
                };
                out = out.plus(&product, 1.0);
            }
        }
        Ok(out)
    }
    fn div(&self, o: &Self) -> Result<Self, Text> {
        if !o.is_known() {
            if o.cut == 0 {
                return Err(text!("a division by an expression of the unknowns"));
            }
            // 1/o and its derivative, then the product
            let inverse = o.chain("a division", |v| (1.0 / v, -1.0 / (v * v)))?;
            return self.mul(&inverse);
        }
        if self.is_known() {
            return Ok(Self::known(self.c.with(&o.c, |a, b| a / b)));
        }
        Ok(self.scale(&o.c.with(&Val::One(1.0), |a, _| 1.0 / a)))
    }
    fn neg(&self) -> Self {
        self.scale(&Val::One(-1.0))
    }
    fn powf(&self, e: f64) -> Result<Self, Text> {
        if self.is_known() {
            return Ok(Self::known(self.c.try_each(|v| Elem::powf(&v, e))?));
        }
        match e {
            0.0 => Ok(Self::constant(1.0)),
            1.0 => Ok(self.clone()),
            2.0 => self.mul(self),
            _ if self.cut > 0 => self.chain("a power", |v| {
                let p = |x: f64, e: f64| Elem::powf(&x, e).unwrap_or(f64::NAN);
                (p(v, e), e * p(v, e - 1.0))
            }),
            _ => Err(text!(
                "power ${exponent} of the unknowns: not a polynomial of degree 2",
                exponent = e
            )),
        }
    }
    fn apply(&self, f: Func) -> Result<Self, Text> {
        if !self.is_known() {
            if self.cut > 0 {
                return self.chain(&format!("{f:?}"), |v| {
                    let (value, slope, _) = crate::eval::derivs(f, v);
                    (value, slope)
                });
            }
            return Err(Self::unknown(format!("{f:?}")));
        }
        Ok(Self::known(self.c.try_each(|v| Ok(func_f64(f, v)))?))
    }
    fn pow(&self, p: &Self) -> Result<Self, Text> {
        match p.as_constant() {
            Some(k) => self.powf(k),
            None if self.is_known() && p.is_known() => Ok(Self::known(self.c.with(&p.c, f64::powf))),
            // a^p = e^{p log a}
            None if self.cut.max(p.cut) > 0 => p.mul(&self.apply(Func::Log)?)?.apply(Func::Exp),
            None => Err(Self::unknown("Pow".into())),
        }
    }
    fn binary_func(&self, o: &Self, f: Binary) -> Result<Self, Text> {
        if !self.is_known() || !o.is_known() {
            return Err(Self::unknown(format!("{f:?}")));
        }
        Ok(Self::known(
            self.c
                .with(&o.c, |a, b| Elem::binary_func(&a, &b, f).unwrap_or(f64::NAN)),
        ))
    }
}

pub struct FemProvider;

impl MathProvider for FemProvider {
    fn engine(&self) -> &'static str {
        "MmsmFem"
    }

    fn version(&self) -> &'static str {
        "faer 0.24"
    }

    fn capabilities(&self) -> &[&'static str] {
        &OPERATIONS
    }

    fn compile(&self, ir: &MathIr, plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError> {
        let view = ModelView::new(ir, plan.model_id.as_deref())?;
        if !is_weak(&view) {
            return Err(MathError::coded(
                "E013",
                text!(
                    "MmsmFem solves a weak form on a mesh, `∫_Ω … = … ∀ v ∈ V`, and ${definition} has none",
                    definition = &view.def_id
                ),
                &view.model_id,
            ));
        }
        crate::require_capabilities(&view, self)?;
        Ok(Box::new(FemPlan {
            ir: ir.clone(),
            request: plan.clone(),
        }))
    }
}

/// Those of the reference executor, for what a definition computes from its fields, the linear algebra that has a value
/// of its own, and the forms.
static OPERATIONS: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    let own = [
        "TtTensorSolve",
        "TtMatrixInverse",
        "TtMatrixPseudoInverse",
        "TtMatrixRank",
        "TtMatrixCondition",
        "TtEigenvalues",
        "TtEigenvectors",
        "TtMatrixExp",
        "TtEquality",
        "TtFunctionSpace",
        "TtDomainIntegral",
        "TtFieldValue",
        "TtFieldGradient",
        "TtTimeDerivative",
        "TtBoundaryNormal",
        "TtMeshNodes",
        "TtMeshCells",
    ];
    [crate::eval::REFERENCE_OPERATIONS, &own].concat()
});

/// Whether the model has a weak form: a test function.
pub fn is_weak(view: &ModelView<'_>) -> bool {
    view.model_data()
        .iter()
        .any(|a| a.get("purposeEnumId").map(String::as_str) == Some("MmdpTestFunction"))
}

/// The fields that the equations of the model find: those they read and the run does not give.
pub fn solved_fields(view: &ModelView<'_>) -> Vec<String> {
    let links = Links::of(view);
    let mut out = Vec::new();
    for e in &links.equations {
        let reads = view.reads(e);
        for f in links.fields.iter().filter(|f| reads.contains(&f.record)) {
            if let Some(s) = view.symbol_of_record(&f.record)
                && !out.contains(&s.name)
                && view.array_value(&s.entity, &s.record).is_err()
            {
                out.push(s.name.clone());
            }
        }
    }
    out
}

/// Whether a record is a field on the mesh of the model.
pub fn is_field(view: &ModelView<'_>, record: &str) -> bool {
    is_weak(view) && Links::of(view).fields.iter().any(|f| f.record == record)
}

/// Whether the fields change with the time: a derivative with respect to it is in the equations.
pub fn in_time(view: &ModelView<'_>) -> bool {
    let derivative = |id: &String| {
        view.transformation(id)
            .and_then(|a| a.get("transformationTypeEnumId"))
            .is_some_and(|t| t == "TtTimeDerivative")
    };
    is_weak(view)
        && view
            .topological(&Links::of(view).equations)
            .is_ok_and(|all| all.iter().any(derivative))
}

struct FemPlan {
    ir: MathIr,
    request: PlanRequest,
}

impl Plan for FemPlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.set_request(&self.request);
        view.bind_inputs(inputs)?;
        let outputs = if self.request.outputs.is_empty() {
            crate::default_outputs(&view)
        } else {
            self.request.outputs.clone()
        };
        let mut fem = Fem::new(&view, budget)?;
        let mut out = Outputs::default();
        out.messages.push(fem.solve()?);
        out.settings = fem.settings.borrow().clone();
        out.derived.insert("quadratureDegree".into(), fem.degree as f64);
        let (meshes, outputs): (Vec<String>, Vec<String>) =
            outputs.into_iter().partition(|o| o.starts_with(crate::MESH));
        for name in meshes {
            let pieces = fem.pieces(&name[crate::MESH.len()..])?;
            out.tensors.insert(name, pieces);
        }
        if !fem.samples.is_empty() {
            fem.over_time(&outputs, &mut out)?;
            return Ok(out);
        }
        let mut ev: Eval<'_, '_, f64> = fem.walk();
        for name in outputs {
            budget.check()?;
            let field = view.symbol(&name).and_then(|s| fem.known.get(&s.record));
            let value = match field {
                Some(v) => v.clone(),
                None => crate::evaluate_symbol(&view, &mut ev, &name)?,
            };
            out.tensors.insert(name, value);
        }
        out.messages.extend(view.draws_note());
        out.messages.extend(view.conditions_note());
        Ok(out)
    }
}

/// A field or a test function: its record and the one of its space.
#[derive(Debug, Clone)]
struct Link {
    record: String,
    space: String,
}

/// What the `MathModelData` of the model says of its forms.
#[derive(Default)]
struct Links {
    fields: Vec<Link>,
    tests: Vec<Link>,
    coordinates: Vec<String>,
    equations: Vec<String>,
    /// The part of the boundary of each integral, and the condition of each part.
    region: HashMap<String, String>,
    condition: HashMap<String, String>,
    groups: Vec<String>,
    /// `u = g on Γ`: the equality and the part, in the order written.
    given: Vec<(String, String)>,
    /// `u = g at t = 0`: the equality.
    start: Vec<String>,
}

impl Links {
    fn of(view: &ModelView<'_>) -> Self {
        let mut out = Self::default();
        let purpose = |t: &str| {
            view.transformation(t)
                .and_then(|a| a.get("purposeEnumId"))
                .map(String::as_str)
        };
        for a in view.model_data() {
            let get = |f: &str| a.get(f).cloned();
            let (transformation, group) = (get("transformationId"), get("meshGroupId"));
            let array = get("vectorId").or_else(|| get("matrixId"));
            match (a.get("purposeEnumId").map(String::as_str), transformation, group) {
                (Some("MmdpCoordinate"), ..) => out.coordinates.extend(get("parameterId")),
                (Some("MmdpRegion"), t, Some(g)) => {
                    if !out.groups.contains(&g) {
                        out.groups.push(g.clone());
                    }
                    match t {
                        Some(t) if purpose(&t) == Some("TpPredicate") => drop(out.condition.insert(g, t)),
                        Some(t) => drop(out.region.insert(t, g)),
                        None => {}
                    }
                }
                (Some("MmdpBcDirichlet"), Some(t), Some(g)) => out.given.push((t, g)),
                (Some("MmdpInitialCondition"), Some(t), None) => out.start.push(t),
                (p, Some(t), None) => match array {
                    Some(record) if purpose(&t) == Some("TpFunctionSpace") => {
                        let link = Link { record, space: t };
                        if p == Some("MmdpTestFunction") {
                            out.tests.push(link)
                        } else {
                            out.fields.push(link)
                        }
                    }
                    None if purpose(&t) == Some("TpEquation") => out.equations.push(t),
                    _ => {}
                },
                _ => {}
            }
        }
        out
    }
}

struct Space {
    nodes: Nodes,
    components: Option<usize>,
}

impl Space {
    fn size(&self, dimension: usize) -> usize {
        self.nodes.points.len() / dimension * self.components.unwrap_or(1)
    }

    fn shape(&self, dimension: usize) -> Vec<usize> {
        [Some(self.nodes.points.len() / dimension), self.components]
            .into_iter()
            .flatten()
            .collect()
    }
}

/// The mesh of a run, its spaces and what is known of its fields.
struct Fem<'v, 'a> {
    view: &'v ModelView<'a>,
    budget: &'v RunBudget,
    links: Links,
    mesh: Mesh,
    /// The lines around the domain and its holes, for `∂D`; none for the other meshes.
    loops: Vec<Loop>,
    geometry: Vec<Geometry>,
    spaces: BTreeMap<String, Space>,
    /// The sides of each part of the boundary.
    sides: HashMap<String, Vec<Side>>,
    /// The values of the fields given and, after the solution, of those found.
    known: HashMap<String, TensorData>,
    /// `t` and its value, in a model whose fields change with it.
    time: Option<(String, f64)>,
    /// The fields found at each time asked for.
    samples: Vec<(f64, HashMap<String, TensorData>)>,
    /// The degree of the rules.
    degree: usize,
    tolerance: f64,
    /// The values of a step of Newton's method, while it assembles the equations made linear there.
    newton: std::cell::RefCell<Option<Newton>>,
    /// Whether a form was found not linear in its unknowns.
    nonlinear: std::cell::Cell<bool>,
    /// The settings read, with the values used (Language.md 8.0): what the run records as effectiveSettings.
    settings: std::cell::RefCell<BTreeMap<String, f64>>,
}

/// A step of Newton's method (Language.md 8.15, Equations that are not linear).
struct Newton {
    /// The first variable of the test functions.
    cut: usize,
    /// The values of the unknowns at the step.
    values: HashMap<String, TensorData>,
}

/// The place of a field among the variables of a [`Form`], and of its values in the system.
#[derive(Clone)]
struct Unknown {
    record: String,
    space: String,
    /// Its first variable: for each component its value, then its derivatives.
    first: usize,
    /// Its first value among those of all the unknowns.
    offset: usize,
    test: bool,
    /// Which derivative of it with respect to the time: 0 for itself.
    rate: usize,
}

/// Some cells or sides, and the points of their rules.
struct Chunk<'m> {
    items: &'m [Side],
    on_sides: bool,
    rule: Rc<Rule>,
    each: usize,
}

/// The points of a cell, or of each of its sides, and the functions of each space there, the same on every cell.
struct Rule {
    points: Vec<(Bary, f64)>,
    /// For each space, for each side and point: the value of each function and its derivatives with respect to the λ.
    tables: BTreeMap<String, Vec<Table>>,
}

type Table = Vec<(f64, [f64; 4])>;

impl<'v, 'a> Fem<'v, 'a> {
    /// A setting of the seed or of the model, recorded with the value used (Language.md 8.0).
    fn setting(&self, name: &str) -> Result<f64, MathError> {
        let v = self
            .view
            .default_of(name)
            .ok_or_else(|| MathError::new(text!("the seed gives no default for ${parameter}", parameter = name)))?;
        self.settings.borrow_mut().insert(name.to_string(), v);
        Ok(v)
    }

    fn new(view: &'v ModelView<'a>, budget: &'v RunBudget) -> Result<Self, MathError> {
        let links = Links::of(view);
        let settings = std::cell::RefCell::new(BTreeMap::new());
        let default = |d: &str| {
            let v = view
                .default_of(d)
                .ok_or_else(|| MathError::new(text!("the seed gives no default for ${parameter}", parameter = d)))?;
            settings.borrow_mut().insert(d.to_string(), v);
            Ok::<f64, MathError>(v)
        };
        let extra = default("FemExtraDegree")?;
        if extra.fract() != 0.0 || !(0.0..=20.0).contains(&extra) {
            return Err(MathError::at(
                text!(
                    "${parameter} is ${value}, not a whole number from ${least}",
                    parameter = "FemExtraDegree",
                    value = extra,
                    least = 0
                ),
                &view.model_id,
            ));
        }
        let group = |g: &str, f: &str| view.record("moqui.math.MeshGroup", g).and_then(|a| a.get(f)).cloned();
        let mesh_id = links
            .groups
            .iter()
            .find_map(|g| group(g, "meshId"))
            .ok_or_else(|| MathError::at("the weak form has no mesh", &view.def_id))?;
        let (mesh, loops) = mesh(view, &mesh_id, budget)?;
        let d = mesh.dimension;
        if links.coordinates.len() > d {
            return Err(MathError::at(
                text!("a point of the mesh has ${count} coordinates", count = d),
                &mesh_id,
            ));
        }
        let geometry: Result<Vec<Geometry>, Text> = (0..mesh.count()).map(|c| mesh.geometry(c)).collect();
        let geometry = geometry.map_err(|m| MathError::coded("E033", m, &mesh_id))?;
        let mut spaces = BTreeMap::new();
        for id in links.fields.iter().chain(&links.tests).map(|f| &f.space) {
            if spaces.contains_key(id) {
                continue;
            }
            let number = |def: &str| {
                view.operands(id).iter().find_map(|o| match &o.operand {
                    Operand::Parameter(p) if view.parameter_def(p) == Some(def) => view.parameter_value(p).ok(),
                    _ => None,
                })
            };
            let degree = number("FemDegree").filter(|p| *p == 1.0 || *p == 2.0).ok_or_else(|| {
                MathError::coded(
                    "E033",
                    text!("a space of functions on a mesh has the degree 1 or 2 (FemDegree)"),
                    id,
                )
            })?;
            let components = number("FemComponents").map(|c| c as usize);
            spaces.insert(
                id.clone(),
                Space {
                    nodes: Nodes::new(&mesh, degree as usize),
                    components,
                },
            );
        }
        let highest = spaces.values().map(|s| s.nodes.degree).max().unwrap_or(1);
        let mut out = Self {
            view,
            budget,
            geometry,
            spaces,
            sides: HashMap::new(),
            known: HashMap::new(),
            time: None,
            samples: Vec::new(),
            degree: 2 * highest + extra as usize,
            tolerance: default("FemBoundaryTolerance")? * mesh.size(),
            settings,
            newton: std::cell::RefCell::new(None),
            nonlinear: std::cell::Cell::new(false),
            links,
            mesh,
            loops,
        };
        out.parts()?;
        out.given_fields()?;
        Ok(out)
    }

    /// The sides of each part of the boundary: those with their vertices and their centre where its condition holds.
    fn parts(&mut self) -> Result<(), MathError> {
        let boundary = self.mesh.boundary();
        let d = self.mesh.dimension;
        for g in self.links.groups.clone() {
            let name = self
                .view
                .record("moqui.math.MeshGroup", &g)
                .and_then(|a| a.get("groupName"))
                .cloned()
                .unwrap_or_default();
            let sides = match self.links.condition.get(&g).cloned() {
                // `∂D`, with D a shape that bounds the domain; `∂Ω` is all of it
                None if name
                    .strip_prefix('∂')
                    .is_some_and(|n| self.loops.iter().any(|l| l.name == n)) =>
                {
                    outline::on_loop(&self.mesh, &self.loops, &name['∂'.len_utf8()..], &boundary)
                }
                None if name.starts_with('∂') => boundary.clone(),
                None => {
                    return Err(MathError::at(
                        text!("the part `${part}` of the boundary has no condition", part = name),
                        &g,
                    ));
                }
                Some(condition) => {
                    let mut ev = self.walk();
                    let mut holds = |place: &[f64]| {
                        ev.clear();
                        for (c, x) in self.links.coordinates.iter().zip(place) {
                            ev.overrides.insert(c.clone(), Tens::scalar(*x));
                        }
                        self.holds(&mut ev, &condition)
                    };
                    let mut at: HashMap<usize, bool> = HashMap::new();
                    let mut sides = Vec::new();
                    for s in &boundary {
                        self.budget.check()?;
                        let vertices: Vec<usize> = self
                            .mesh
                            .cell(s.cell)
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| *i != s.opposite)
                            .map(|(_, v)| *v)
                            .collect();
                        let mut inside = true;
                        for v in &vertices {
                            let known = match at.get(v) {
                                Some(k) => *k,
                                None => holds(self.mesh.point(*v))?,
                            };
                            at.insert(*v, known);
                            inside &= known;
                        }
                        let centre = on_side(d, s.opposite, &[1.0 / d as f64; 4]);
                        if inside && (d == 1 || holds(&self.mesh.at(s.cell, &centre))?) {
                            sides.push(*s);
                        }
                    }
                    if sides.is_empty() {
                        return Err(MathError::coded(
                            "E033",
                            text!(
                                "no side of the mesh is in the part `${part}` of the boundary: its condition holds on none",
                                part = name
                            ),
                            &g,
                        ));
                    }
                    sides
                }
            };
            self.sides.insert(g, sides);
        }
        Ok(())
    }

    /// A condition at the point of `ev`, where numbers nearer than the tolerance are equal.
    fn holds(&self, ev: &mut Eval<'_, '_, f64>, id: &str) -> Result<bool, MathError> {
        let ops = self.view.operands(id);
        let side = |r: &str| ops.iter().find(|o| o.role.starts_with(r));
        let ty = self
            .view
            .transformation(id)
            .and_then(|a| a.get("transformationTypeEnumId"))
            .cloned()
            .unwrap_or_default();
        let nested = |ev: &mut Eval<'_, '_, f64>, o: &OperandRef| match &o.operand {
            Operand::Transformation(t) => self.holds(ev, t),
            _ => Ok(ev.operand(o)?.data.iter().all(|v| *v != 0.0)),
        };
        match (ty.as_str(), side("TotLeft"), side("TotRight"), side("TotSingle")) {
            ("TtTensorLogicalAnd", Some(a), Some(b), _) => Ok(nested(ev, a)? && nested(ev, b)?),
            ("TtTensorLogicalOr", Some(a), Some(b), _) => Ok(nested(ev, a)? || nested(ev, b)?),
            ("TtTensorLogicalNot", _, _, Some(a)) => Ok(!nested(ev, a)?),
            (
                "TtTensorEq" | "TtTensorNe" | "TtTensorLt" | "TtTensorLe" | "TtTensorGt" | "TtTensorGe",
                Some(a),
                Some(b),
                _,
            ) => {
                let (a, b) = (ev.operand(a)?, ev.operand(b)?);
                let ([a], [b]) = (&a.data[..], &b.data[..]) else {
                    return Err(MathError::at(
                        "the condition of a part of a boundary is not on numbers",
                        id,
                    ));
                };
                let near = (a - b).abs() <= self.tolerance;
                Ok(match ty.as_str() {
                    "TtTensorEq" => near,
                    "TtTensorNe" => !near,
                    "TtTensorLt" => a < b && !near,
                    "TtTensorLe" => a <= b || near,
                    "TtTensorGt" => a > b && !near,
                    _ => a >= b || near,
                })
            }
            _ => Ok(ev.transformation(id)?.data.iter().all(|v| *v != 0.0)),
        }
    }

    /// The fields whose values are in the inputs or in the records.
    fn given_fields(&mut self) -> Result<(), MathError> {
        for f in &self.links.fields {
            let Some(s) = self.view.symbol_of_record(&f.record) else {
                continue;
            };
            let Ok(mut value) = self.view.array_value(&s.entity, &s.record) else {
                continue;
            };
            let shape = self.spaces[&f.space].shape(self.mesh.dimension);
            if value.data.len() != shape.iter().product::<usize>() || value.shape.first() != shape.first() {
                return Err(MathError::coded(
                    "E014",
                    text!(
                        "`${name}` is given with the shape ${shape}, and the space has ${count} nodes, one row for each",
                        name = &s.name,
                        shape = format!("{:?}", value.shape),
                        count = shape[0]
                    ),
                    &f.record,
                ));
            }
            value.shape = shape;
            self.known.insert(f.record.clone(), value);
        }
        Ok(())
    }

    /// A walk of the DAG that knows the fields known so far.
    fn walk<T: Elem>(&self) -> Eval<'_, 'a, T> {
        let mut ev: Eval<'_, 'a, T> = Eval::new(self.view);
        ev.stop = Some(self.budget.stop.clone());
        ev.max_bytes = self.budget.max_tensor_bytes;
        ev.linalg = Some(crate::faer_provider::LINEAR_ALGEBRA);
        ev.mesh = Some(self);
        ev.overrides
            .extend(self.known.iter().map(|(r, v)| (r.clone(), Tens::from_f64(v))));
        if let Some((record, t)) = &self.time {
            let t = TensorData {
                shape: Vec::new(),
                data: vec![*t],
                imaginary: None,
            };
            ev.overrides.insert(record.clone(), Tens::from_f64(&t));
        }
        ev
    }

    fn kind(&self, id: &str) -> &str {
        self.view
            .transformation(id)
            .and_then(|a| a.get("transformationTypeEnumId"))
            .map(String::as_str)
            .unwrap_or_default()
    }

    /// The functions of a space at the point `p` of a chunk: for each its value, then its derivatives.
    fn basis(&self, chunk: &Chunk<'_>, space: &str, p: usize, out: &mut Vec<[f64; 4]>) {
        let side = chunk.items[p / chunk.each];
        let table = &chunk.rule.tables[space][side.opposite * chunk.each + p % chunk.each];
        let g = &self.geometry[side.cell];
        out.clear();
        out.extend(table.iter().map(|(v, by)| {
            let s = g.slope(by);
            [*v, s[0], s[1], s[2]]
        }));
    }

    /// The point `p` of a chunk: its cell, its place and its weight.
    fn point(&self, chunk: &Chunk<'_>, p: usize) -> (usize, Bary, f64) {
        let side = chunk.items[p / chunk.each];
        let (l, w) = chunk.rule.points[p % chunk.each];
        let g = &self.geometry[side.cell];
        if !chunk.on_sides {
            return (side.cell, l, w * g.measure);
        }
        let d = self.mesh.dimension;
        let slope = g.gradient[side.opposite].iter().map(|x| x * x).sum::<f64>().sqrt();
        (
            side.cell,
            on_side(d, side.opposite, &l),
            w * d as f64 * g.measure * slope,
        )
    }

    /// The integrand at the points `from..to` of a chunk, in pieces where all go the same way: a condition that holds at
    /// some of them only divides them.
    fn at_points(
        &self,
        integrand: &OperandRef,
        chunk: &Chunk<'_>,
        (from, to): (usize, usize),
        unknowns: &[Unknown],
        out: &mut Vec<(usize, usize, Form)>,
    ) -> Result<(), MathError> {
        match self.form(integrand, chunk, (from, to), unknowns, false) {
            Ok(f) => out.push((from, to, f)),
            Err(e) if to - from == 1 => {
                // what stands when the fields are numbers fails only for them
                let linear = unknowns.is_empty() || self.form(integrand, chunk, (from, to), unknowns, true).is_err();
                let record = e.record.clone().unwrap_or_default();
                let newton = self.newton.borrow().is_some();
                if !linear && !newton {
                    self.nonlinear.set(true);
                }
                return Err(if linear {
                    e
                } else if newton {
                    MathError::coded(
                        "E033",
                        text!("the weak form is not linear in its test functions: ${problem}", problem = @e.text),
                        &record,
                    )
                } else {
                    MathError::coded(
                        "E033",
                        text!("the weak form is not linear in the unknowns: ${problem}", problem = @e.text),
                        &record,
                    )
                });
            }
            Err(e) if e.message == "run stopped" => return Err(e),
            Err(_) => {
                let middle = from.midpoint(to);
                self.at_points(integrand, chunk, (from, middle), unknowns, out)?;
                self.at_points(integrand, chunk, (middle, to), unknowns, out)?;
            }
        }
        Ok(())
    }

    /// The integrand as a form of the unknowns, or with a number in the place of each.
    fn form(
        &self,
        integrand: &OperandRef,
        chunk: &Chunk<'_>,
        (from, to): (usize, usize),
        unknowns: &[Unknown],
        numbers: bool,
    ) -> Result<Form, MathError> {
        let d = self.mesh.dimension;
        let mut ev: Eval<'_, 'a, Form> = self.walk();
        let places: Vec<(usize, Bary, f64)> = (from..to).map(|p| self.point(chunk, p)).collect();
        let at: Vec<Vec<f64>> = places.iter().map(|(c, l, _)| self.mesh.at(*c, l)).collect();
        for (k, c) in self.links.coordinates.iter().enumerate() {
            let x = Form::of_samples(at.iter().map(|x| x[k]).collect());
            ev.overrides.insert(c.clone(), Tens::scalar(x));
        }
        let Operand::Transformation(root) = &integrand.operand else {
            return self.scalar(ev.operand(integrand)?, integrand);
        };
        // the basis of each space at the points, once
        let mut bases: HashMap<&str, Vec<Vec<[f64; 4]>>> = HashMap::new();
        for id in self.view.topological(std::slice::from_ref(root))? {
            let mut rate = 0;
            let gradient = match self.kind(&id) {
                "TtBoundaryNormal" => {
                    if !chunk.on_sides {
                        return Err(MathError::at(
                            "the normal `n` is of a boundary, and the integral is over the domain",
                            &id,
                        ));
                    }
                    let normal = |k: usize| {
                        let of = |p: usize| {
                            let side = chunk.items[p / chunk.each];
                            let g = &self.geometry[side.cell].gradient[side.opposite];
                            -g[k] / g.iter().map(|x| x * x).sum::<f64>().sqrt()
                        };
                        Form::of_samples((from..to).map(of).collect())
                    };
                    ev.overrides.insert(
                        id,
                        Tens {
                            shape: vec![d],
                            data: (0..d).map(normal).collect(),
                        },
                    );
                    continue;
                }
                "TtFieldGradient" => true,
                "TtFieldValue" if self.view.operands(&id).len() == 1 => false,
                "TtTimeDerivative" => {
                    rate = self.rate_of(&id).map_or(0, |(_, k)| k);
                    if rate == 0 {
                        return Err(MathError::coded(
                            "E033",
                            text!("`∂…/∂t` in a weak form is of a field, `∂u/∂t`"),
                            &id,
                        ));
                    }
                    false
                }
                _ => continue,
            };
            let record = match self.rate_of(&id) {
                Some((r, _)) => r,
                None => self.field_of(&id)?,
            };
            let link = self
                .links
                .fields
                .iter()
                .chain(&self.links.tests)
                .find(|f| f.record == record);
            let space_id = link
                .map(|f| f.space.as_str())
                .ok_or_else(|| MathError::at(text!("${id} is not a field of the model", id = record), &id))?;
            let space = &self.spaces[space_id];
            let count = space.components.unwrap_or(1);
            let mut at_point = Vec::new();
            let parts: Vec<usize> = if gradient { (1..=d).collect() } else { vec![0] };
            let shape: Vec<usize> = [space.components, gradient.then_some(d)]
                .into_iter()
                .flatten()
                .collect();
            let mut data = Vec::with_capacity(count * parts.len());
            if let Some(values) = self.known.get(record).filter(|_| rate == 0) {
                let basis = bases.entry(space_id).or_insert_with(|| {
                    (from..to)
                        .map(|p| {
                            self.basis(chunk, space_id, p, &mut at_point);
                            at_point.clone()
                        })
                        .collect()
                });
                for c in 0..count {
                    for k in &parts {
                        let of = |p: usize| {
                            let nodes = space.nodes.cell(places[p].0);
                            basis[p]
                                .iter()
                                .zip(nodes)
                                .map(|(b, n)| b[*k] * values.data[n * count + c])
                                .sum::<f64>()
                        };
                        data.push(Form::of_samples((0..places.len()).map(of).collect()));
                    }
                }
            } else {
                let unknown = unknowns
                    .iter()
                    .find(|u| u.record == record && u.rate == rate)
                    .ok_or_else(|| {
                        let name = self.view.symbol_of_record(record).map_or(record, |s| s.name.as_str());
                        let msg = match rate {
                            0 => text!("`${name}` is not known: no equation of the model finds it", name),
                            _ => text!("`∂${name}/∂t` stands in an equation that finds `${name}` only", name),
                        };
                        MathError::coded("E033", msg, &id)
                    })?;
                let newton = self.newton.borrow();
                let cut = newton.as_ref().map_or(0, |n| n.cut);
                match newton.as_ref().and_then(|n| n.values.get(record)).filter(|_| !numbers && !unknown.test) {
                    // the value of the step and its correction
                    Some(values) => {
                        let basis = bases.entry(space_id).or_insert_with(|| {
                            (from..to)
                                .map(|p| {
                                    self.basis(chunk, space_id, p, &mut at_point);
                                    at_point.clone()
                                })
                                .collect()
                        });
                        for c in 0..count {
                            for k in &parts {
                                let of = |p: usize| {
                                    let nodes = space.nodes.cell(places[p].0);
                                    basis[p].iter().zip(nodes).map(|(b, n)| b[*k] * values.data[n * count + c]).sum::<f64>()
                                };
                                let value = Form::of_samples((0..places.len()).map(of).collect()).c;
                                data.push(Form::step(value, unknown.first + c * (d + 1) + k, cut));
                            }
                        }
                    }
                    None => {
                        for c in 0..count {
                            data.extend(parts.iter().map(|k| match numbers {
                                true => Form::constant(1.0),
                                false => Form { cut, ..Form::var(unknown.first + c * (d + 1) + k) },
                            }));
                        }
                    }
                }
            }
            ev.overrides.insert(id, Tens { shape, data });
        }
        self.scalar(ev.operand(integrand)?, integrand)
    }

    fn scalar(&self, v: Tens<Form>, of: &OperandRef) -> Result<Form, MathError> {
        match <[Form; 1]>::try_from(v.data) {
            Ok([f]) => Ok(f),
            Err(_) => {
                let id = if let Operand::Transformation(t) = &of.operand {
                    t
                } else {
                    &self.view.def_id
                };
                Err(MathError::coded(
                    "E014",
                    text!(
                        "an integral over a domain is of a number, not of a value of shape ${shape}",
                        shape = format!("{:?}", v.shape)
                    ),
                    id,
                ))
            }
        }
    }

    /// The record of the field that `u` or `∇u` reads.
    fn field_of(&self, id: &str) -> Result<&'v str, MathError> {
        self.view
            .operands(id)
            .iter()
            .find_map(|o| match &o.operand {
                Operand::Vector(r) | Operand::Matrix(r) if o.role.starts_with("TotSingle") => Some(r.as_str()),
                _ => None,
            })
            .ok_or_else(|| MathError::at("a value of a field without its field", id))
    }

    /// The integrand and the cells or sides of an integral.
    fn region(&self, id: &str) -> Result<(&'v OperandRef, Vec<Side>, bool), MathError> {
        let integrand = self.view.operands(id).iter().find(|o| o.role == "TotSingle");
        let integrand =
            integrand.ok_or_else(|| MathError::at("an integral over a domain without its integrand", id))?;
        Ok(match self.links.region.get(id) {
            Some(g) => (integrand, self.sides[g].clone(), true),
            None => (
                integrand,
                (0..self.mesh.count()).map(|cell| Side { cell, opposite: 0 }).collect(),
                false,
            ),
        })
    }

    /// The value of an integral of known fields.
    fn integral(&self, id: &str) -> Result<f64, MathError> {
        let (integrand, items, on_sides) = self.region(id)?;
        let mut sum = 0.0;
        for chunk in self.chunks_of(&items, on_sides) {
            self.budget.check()?;
            let mut pieces = Vec::new();
            self.at_points(integrand, &chunk, (0, chunk.items.len() * chunk.each), &[], &mut pieces)?;
            for (from, to, f) in pieces {
                sum += (from..to)
                    .map(|p| self.point(&chunk, p).2 * f.c.at(p - from))
                    .sum::<f64>();
            }
        }
        if !sum.is_finite() {
            return Err(MathError::coded("E033", text!("the integral has no finite value"), id));
        }
        Ok(sum)
    }

    /// Finds the unknowns; what was solved, in words.
    fn solve(&mut self) -> Result<String, MathError> {
        let d = self.mesh.dimension;
        let mut unknowns: Vec<Unknown> = Vec::new();
        let reads: Vec<HashSet<String>> = self.links.equations.iter().map(|e| self.view.reads(e)).collect();
        let (mut first, mut size) = (0, 0);
        for f in &self.links.fields {
            if self.known.contains_key(&f.record) || !reads.iter().any(|r| r.contains(&f.record)) {
                continue;
            }
            let space = &self.spaces[&f.space];
            unknowns.push(Unknown {
                record: f.record.clone(),
                space: f.space.clone(),
                first,
                offset: size,
                test: false,
                rate: 0,
            });
            first += space.components.unwrap_or(1) * (d + 1);
            size += space.size(d);
        }
        let found = unknowns.len();
        // the derivatives with respect to the time are variables of the form too, their columns after those of the values
        for k in 0..found {
            for rate in 1..=self.order_of(&unknowns[k].record)? {
                let u = &unknowns[k];
                let of = Unknown {
                    record: u.record.clone(),
                    space: u.space.clone(),
                    first,
                    offset: u.offset + rate * size,
                    test: false,
                    rate,
                };
                first += self.spaces[&u.space].components.unwrap_or(1) * (d + 1);
                unknowns.push(of);
            }
        }
        if unknowns.len() > found {
            return self.march(unknowns, first, found, size);
        }
        let fixed = self.fixed(&unknowns, size)?;
        let (free, count) = numbered(&fixed);
        let mut system = System {
            fixed,
            free,
            rhs: vec![0.0; count],
            elements: Vec::new(),
            limit: self.budget.max_tensor_bytes,
            whole: false,
        };
        match self.assemble(&mut unknowns, first, found, &mut system, Which::All) {
            Ok(()) => {}
            // a form that is not linear in its unknowns: Newton's method
            Err(_) if self.nonlinear.get() => return self.newton(unknowns, first, found, system.fixed),
            Err(e) => return Err(e),
        }
        let elements = system.merged(true)?;
        let values = match count {
            0 => Vec::new(),
            _ => self.factored(count, &elements)?.solve(&system.rhs),
        };
        let all: Vec<f64> = system
            .fixed
            .iter()
            .zip(&system.free)
            .map(|(f, k)| f.unwrap_or_else(|| values[*k]))
            .collect();
        for u in &unknowns {
            let space = &self.spaces[&u.space];
            let data = all[u.offset..u.offset + space.size(d)].to_vec();
            self.known.insert(
                u.record.clone(),
                TensorData {
                    shape: space.shape(d),
                    data,
                    imaginary: None,
                },
            );
        }
        Ok(format!(
            "finite elements: {} cells, {size} values, {count} of them unknown, {} elements of the matrix",
            self.mesh.count(),
            elements.len()
        ))
    }

    /// The unknowns of a form that is not linear in them, by Newton's method from the values given on the boundary and 0
    /// elsewhere (Language.md 8.15, Equations that are not linear); what was done, in words.
    fn newton(&mut self, mut unknowns: Vec<Unknown>, first: usize, found: usize, fixed: Vec<Option<f64>>) -> Result<String, MathError> {
        let d = self.mesh.dimension;
        let default = |p: &str| self.setting(p);
        let (tolerance, most) = (default("FemNewtonTolerance")?, default("FemNewtonSteps")?);
        if !(tolerance > 0.0) || !(most >= 1.0) || most.fract() != 0.0 {
            return Err(MathError::at(
                text!("FemNewtonTolerance is a number above 0 and FemNewtonSteps a whole number from 1"),
                &self.view.model_id,
            ));
        }
        let (free, count) = numbered(&fixed);
        // the correction is 0 where the values are given
        let still: Vec<Option<f64>> = fixed.iter().map(|f| f.map(|_| 0.0)).collect();
        let mut all: Vec<f64> = fixed.iter().map(|f| f.unwrap_or(0.0)).collect();
        let found_ones: Vec<Unknown> = unknowns[..found].to_vec();
        let fields = |all: &[f64]| -> HashMap<String, TensorData> {
            found_ones
                .iter()
                .map(|u| {
                    let space = &self.spaces[&u.space];
                    let data = all[u.offset..u.offset + space.size(d)].to_vec();
                    (u.record.clone(), TensorData { shape: space.shape(d), data, imaginary: None })
                })
                .collect()
        };
        let id = self.links.equations[0].clone();
        // the system made linear at the values `all`, its elements, and the size of its residual
        let at = |fem: &Self, all: &[f64], unknowns: &mut Vec<Unknown>| -> Result<(System, Vec<(usize, usize, f64)>, f64), MathError> {
            *fem.newton.borrow_mut() = Some(Newton { cut: first, values: fields(all) });
            let mut system = System {
                fixed: still.clone(),
                free: free.clone(),
                rhs: vec![0.0; count],
                elements: Vec::new(),
                limit: fem.budget.max_tensor_bytes,
                whole: false,
            };
            let assembled = fem.assemble(unknowns, first, found, &mut system, Which::All);
            *fem.newton.borrow_mut() = None;
            assembled?;
            let elements = system.merged(true)?;
            let residual = system.rhs.iter().map(|r| r * r).sum::<f64>().sqrt();
            Ok((system, elements, residual))
        };
        let not_finite = || MathError::coded("E034", text!("Newton's method met a value that is not finite"), &id);
        let (mut system, mut elements, mut residual) = at(self, &all, &mut unknowns)?;
        let mut change = f64::NAN;
        for step in 1..=most as usize {
            self.budget.check()?;
            if !residual.is_finite() {
                return Err(not_finite());
            }
            let delta = match count {
                0 => Vec::new(),
                _ => self.factored(count, &elements)?.solve(&system.rhs),
            };
            change = delta.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            if !change.is_finite() {
                return Err(not_finite());
            }
            let moved = |all: &[f64], lambda: f64| {
                let mut next = all.to_vec();
                for (k, f) in free.iter().enumerate() {
                    if fixed[k].is_none() {
                        next[k] += lambda * delta[*f];
                    }
                }
                next
            };
            let whole = moved(&all, 1.0);
            let largest = whole.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            if change <= tolerance * largest.max(1.0) {
                self.known.extend(fields(&whole));
                return Ok(format!(
                    "finite elements: {} cells, {} values, {count} of them unknown, {} elements of the matrix; Newton's method in {step} steps, the last correction {change:.1e}",
                    self.mesh.count(),
                    whole.len(),
                    elements.len()
                ));
            }
            // the line search: half the step as long as the residual does not fall
            let mut lambda = 1.0;
            let mut halvings = 0;
            loop {
                let next = if lambda == 1.0 { whole.clone() } else { moved(&all, lambda) };
                let (s, e, r) = at(self, &next, &mut unknowns)?;
                if r.is_finite() && r <= (1.0 - 1e-4 * lambda) * residual {
                    (all, system, elements, residual) = (next, s, e, r);
                    break;
                }
                halvings += 1;
                if halvings > 20 {
                    return Err(MathError::coded(
                        "E034",
                        text!("Newton's method found no step that lowers the residual at its step ${step}", step),
                        &id,
                    ));
                }
                lambda /= 2.0;
            }
        }
        let largest = all.iter().fold(0.0_f64, |m, x| m.max(x.abs())).max(1.0);
        Err(MathError::coded(
            "E034",
            text!(
                "Newton's method did not converge in ${steps} steps: the last correction is ${change} of the field",
                steps = most,
                change = format!("{:.1e}", change / largest)
            ),
            &id,
        ))
    }

    /// Adds the equations to the system, or the integrals of one kind. `found` is the number of the unknowns, whose
    /// derivatives follow them; `first` the first variable for the test functions.
    fn assemble(
        &self,
        unknowns: &mut Vec<Unknown>,
        first: usize,
        found: usize,
        system: &mut System,
        which: Which,
    ) -> Result<(), MathError> {
        let d = self.mesh.dimension;
        // a test function of an equation goes with the next unknown of its space
        let mut taken: HashSet<usize> = HashSet::new();
        let variables = unknowns.len();
        for e in &self.links.equations {
            let reads = self.view.reads(e);
            unknowns.truncate(variables);
            let mut next = first;
            for t in self.links.tests.iter().filter(|t| reads.contains(&t.record)) {
                let of = (0..found).find(|k| unknowns[*k].space == t.space && !taken.contains(k)).ok_or_else(|| {
                    MathError::coded(
                        "E033",
                        text!("the equations have more test functions than unknowns in the space `${space}`: each unknown has one", space = self.name(&t.space)),
                        e,
                    )
                })?;
                taken.insert(of);
                let offset = unknowns[of].offset;
                unknowns.push(Unknown {
                    record: t.record.clone(),
                    space: t.space.clone(),
                    first: next,
                    offset,
                    test: true,
                    rate: 0,
                });
                next += self.spaces[&t.space].components.unwrap_or(1) * (d + 1);
            }
            self.equation(e, unknowns, first, system, which)?;
        }
        unknowns.truncate(variables);
        if let Some(k) = (0..found).find(|k| !taken.contains(k)) {
            let name = self
                .view
                .symbol_of_record(&unknowns[k].record)
                .map_or(unknowns[k].record.as_str(), |s| s.name.as_str());
            return Err(MathError::coded(
                "E033",
                text!(
                    "the unknown `${name}` has no test function of its space: a weak form has one for each unknown",
                    name
                ),
                &unknowns[k].record,
            ));
        }
        Ok(())
    }

    /// The factor of the matrix of these elements.
    fn factored(&self, count: usize, elements: &[(usize, usize, f64)]) -> Result<Factor, MathError> {
        let first = &self.links.equations[0];
        let matrix = Sparse::new(count, count, elements).map_err(|m| MathError::at(m, first))?;
        let singular = || {
            MathError::coded(
                "E023",
                text!(
                    "the system of the weak form is singular: it does not say which solution, as when no value of the unknown is given on any part of the boundary"
                ),
                first,
            )
        };
        let factor = Factor::of(&matrix).map_err(|(code, m)| match code {
            Some("E023") if matrix.value.iter().all(|v| v.is_finite()) => singular(),
            Some(code) => MathError::coded(code, m, first),
            None => MathError::at(m, first),
        })?;
        if factor.condition > SINGULAR {
            return Err(singular());
        }
        self.view.note_condition(first, factor.condition);
        Ok(factor)
    }

    /// The mesh of a field as its chart draws it (`crate::MESH`): a cell of degree 2 in the cells that its nodes make, so
    /// that the value of each node is seen.
    fn pieces(&self, name: &str) -> Result<TensorData, MathError> {
        let link = self
            .view
            .symbol(name)
            .and_then(|s| self.links.fields.iter().find(|f| f.record == s.record));
        let link = link.ok_or_else(|| MathError::at("the space has no field in the model", &self.view.def_id))?;
        let (d, nodes) = (self.mesh.dimension, &self.spaces[&link.space].nodes);
        // the vertices of the cell, then the middles of its edges in the order of `mesh::edges`
        let parts: &[&[usize]] = match (d, nodes.degree) {
            (1, 1) => &[&[0, 1]],
            (1, _) => &[&[0, 2], &[2, 1]],
            (2, 1) => &[&[0, 1, 2]],
            (2, _) => &[&[0, 3, 4], &[3, 1, 5], &[4, 5, 2], &[3, 5, 4]],
            _ => &[&[0, 1, 2, 3]],
        };
        let mut data = Vec::with_capacity(self.mesh.count() * parts.len() * (d + 1) * (d + 1));
        for c in 0..self.mesh.count() {
            let cell = nodes.cell(c);
            for n in parts.iter().flat_map(|p| p.iter()).map(|i| cell[*i]) {
                data.push((n + 1) as f64);
                data.extend_from_slice(&nodes.points[n * d..(n + 1) * d]);
            }
        }
        Ok(TensorData {
            shape: vec![data.len() / ((d + 1) * (d + 1)), d + 1, d + 1],
            data,
            imaginary: None,
        })
    }

    /// The outputs of fields that change: `t`, and what is computed from it or from them with a first axis for the times.
    fn over_time(&mut self, outputs: &[String], out: &mut Outputs) -> Result<(), MathError> {
        let samples = std::mem::take(&mut self.samples);
        let record = self.time.as_ref().map(|t| t.0.clone()).unwrap_or_default();
        let changes = |name: &String| {
            let read = |id: String| {
                let reads = self.view.reads(&id);
                reads.contains(&record) || samples[0].1.keys().any(|r| reads.contains(r))
            };
            let itself = self
                .view
                .symbol(name)
                .is_some_and(|s| samples[0].1.contains_key(&s.record));
            itself || self.view.transformation_of(name).is_some_and(read)
        };
        let changing: Vec<bool> = outputs.iter().map(changes).collect();
        let mut stacked: Vec<Option<TensorData>> = vec![None; outputs.len()];
        let count = samples.len();
        let times: Vec<f64> = samples.iter().map(|s| s.0).collect();
        for (k, (t, fields)) in samples.into_iter().enumerate() {
            self.budget.check()?;
            self.known.extend(fields);
            self.time = Some((record.clone(), t));
            let mut ev: Eval<'_, '_, f64> = self.walk();
            for ((name, changes), stack) in outputs.iter().zip(&changing).zip(&mut stacked) {
                if name == "t" || k > 0 && !changes {
                    continue;
                }
                let field = self.view.symbol(name).and_then(|s| self.known.get(&s.record));
                let value = match field {
                    Some(v) => v.clone(),
                    None => crate::evaluate_symbol(self.view, &mut ev, name)?,
                };
                match stack {
                    None if *changes => {
                        let shape = [vec![count], value.shape].concat();
                        *stack = Some(TensorData { shape, ..value });
                    }
                    None => *stack = Some(value),
                    Some(s) => {
                        s.data.extend(value.data);
                        if let (Some(a), Some(b)) = (&mut s.imaginary, value.imaginary) {
                            a.extend(b);
                        }
                    }
                }
            }
        }
        for (name, value) in outputs.iter().zip(stacked) {
            let times = TensorData {
                shape: vec![count],
                data: times.clone(),
                imaginary: None,
            };
            out.tensors.insert(name.clone(), value.unwrap_or(times));
        }
        out.messages.extend(self.view.draws_note());
        out.messages.extend(self.view.conditions_note());
        Ok(())
    }

    fn name(&self, space: &str) -> String {
        self.view
            .transformation(space)
            .and_then(|a| a.get("symbol"))
            .cloned()
            .unwrap_or_else(|| space.to_string())
    }

    /// The values that the conditions `u = g on Γ` give, in the order written: the last one holds.
    fn fixed(&self, unknowns: &[Unknown], size: usize) -> Result<Vec<Option<f64>>, MathError> {
        let d = self.mesh.dimension;
        let mut fixed = vec![None; size];
        for (id, group) in &self.links.given {
            let ops = self.view.operands(id);
            let record = ops.iter().find_map(|o| match &o.operand {
                Operand::Vector(r) | Operand::Matrix(r) if o.role.starts_with("TotLeft") => Some(r),
                _ => None,
            });
            let Some(u) = unknowns.iter().find(|u| Some(&u.record) == record) else {
                continue;
            };
            let space = &self.spaces[&u.space];
            let mut nodes: Vec<usize> = self.sides[group].iter().flat_map(|s| space.nodes.on(d, *s)).collect();
            nodes.sort_unstable();
            nodes.dedup();
            self.set_given(id, u, &nodes, &mut fixed)?;
        }
        Ok(fixed)
    }

    /// Sets the values that the equality `id` gives to `u` at these nodes.
    fn set_given(&self, id: &str, u: &Unknown, nodes: &[usize], values: &mut [Option<f64>]) -> Result<(), MathError> {
        let ops = self.view.operands(id);
        let value = ops
            .iter()
            .find(|o| o.role.starts_with("TotRight"))
            .ok_or_else(|| MathError::at("a condition without its value", id))?;
        let component = ops.iter().find_map(|o| match &o.operand {
            Operand::Parameter(p) if self.view.parameter_def(p) == Some("FemComponent") => {
                self.view.parameter_value(p).ok()
            }
            _ => None,
        });
        let space = &self.spaces[&u.space];
        let count = space.components.unwrap_or(1);
        for chunk in nodes.chunks(POINTS) {
            self.budget.check()?;
            self.set_nodes(value, id, space, chunk, &mut |node, given| {
                match component {
                    Some(k) => values[u.offset + node * count + k as usize - 1] = Some(given[0]),
                    None => (0..count)
                        .for_each(|c| values[u.offset + node * count + c] = Some(given[c.min(given.len() - 1)])),
                };
            })?;
        }
        Ok(())
    }

    /// The value of a condition at some nodes, divided where a condition inside it holds at some of them only.
    fn set_nodes(
        &self,
        value: &OperandRef,
        id: &str,
        space: &Space,
        nodes: &[usize],
        set: &mut dyn FnMut(usize, &[f64]),
    ) -> Result<(), MathError> {
        let d = self.mesh.dimension;
        let mut ev: Eval<'_, 'a, Form> = self.walk();
        for (k, c) in self.links.coordinates.iter().enumerate() {
            let x = nodes.iter().map(|n| space.nodes.points[n * d + k]).collect();
            ev.overrides.insert(c.clone(), Tens::scalar(Form::of_samples(x)));
        }
        let given = match ev.operand(value) {
            Err(_) if nodes.len() > 1 => {
                let (a, b) = nodes.split_at(nodes.len() / 2);
                self.set_nodes(value, id, space, a, set)?;
                return self.set_nodes(value, id, space, b, set);
            }
            v => v?,
        };
        for (p, node) in nodes.iter().enumerate() {
            let at: Vec<f64> = given.data.iter().map(|f| f.c.at(p)).collect();
            if at.is_empty() || at.iter().any(|v| !v.is_finite()) {
                return Err(MathError::coded(
                    "E033",
                    text!("the value given on a part of the boundary is not finite at a node"),
                    id,
                ));
            }
            set(*node, &at);
        }
        Ok(())
    }

    /// Adds an equation to the system: `left − right` is a sum of integrals times numbers.
    fn equation(
        &self,
        id: &str,
        unknowns: &[Unknown],
        tests: usize,
        system: &mut System,
        which: Which,
    ) -> Result<(), MathError> {
        let view = self.view;
        // an integral with a test function is a term; another one is a number
        let terms: Vec<String> = view
            .topological(&[id.to_string()])?
            .into_iter()
            .filter(|t| self.kind(t) == "TtDomainIntegral")
            .filter(|t| {
                view.reads(t)
                    .iter()
                    .any(|r| self.links.tests.iter().any(|f| f.record == *r))
            })
            .collect();
        let time = self.time.as_ref().map(|t| t.0.as_str());
        // whether the numbers before the integrals change with the time: they have no value without it
        let factors_change = time.is_some_and(|t| {
            let mut ev: Eval<'_, 'a, Quad> = self.walk();
            ev.overrides.remove(t);
            for (k, t) in terms.iter().enumerate() {
                ev.overrides.insert(t.clone(), Tens::scalar(Quad::var(k)));
            }
            view.operands(id).iter().any(|o| ev.operand(o).is_err())
        });
        let mut ev: Eval<'_, 'a, Quad> = self.walk();
        for (k, t) in terms.iter().enumerate() {
            ev.overrides.insert(t.clone(), Tens::scalar(Quad::var(k)));
        }
        let ops = view.operands(id);
        let mut side = |r: &str| match ops.iter().find(|o| o.role.starts_with(r)) {
            Some(o) => ev.operand(o),
            None => Err(MathError::at("an equation without a side", id)),
        };
        let (left, right) = (side("TotLeft")?, side("TotRight")?);
        let ([left], [right]) = (&left.data[..], &right.data[..]) else {
            return Err(MathError::coded(
                "E033",
                text!("a weak form is an equality of numbers"),
                id,
            ));
        };
        let sum = left.sub(right).map_err(|m| MathError::at(m, id))?;
        let without = || MathError::coded("E033", text!("a term of the weak form has no test function"), id);
        if sum.degree() > 1 {
            return Err(MathError::coded(
                "E033",
                text!("a product of integrals in a weak form"),
                id,
            ));
        }
        if sum.c != 0.0 {
            return Err(without());
        }
        for (k, factor) in &sum.lin {
            let changes = factors_change || time.is_some_and(|t| view.reads(&terms[*k]).contains(t));
            if which != Which::All && changes != (which == Which::Changing) {
                continue;
            }
            self.term(&terms[*k], *factor, unknowns, tests, system)?;
        }
        Ok(())
    }

    /// Adds `factor ∫ e` to the system.
    fn term(
        &self,
        id: &str,
        factor: f64,
        unknowns: &[Unknown],
        tests: usize,
        system: &mut System,
    ) -> Result<(), MathError> {
        let d = self.mesh.dimension;
        let (integrand, items, on_sides) = self.region(id)?;
        let refused = |m: Text| MathError::coded("E033", m, id);
        // of a variable of the form, its unknown, the component and the derivative
        let what = |v: usize| {
            let u = unknowns
                .iter()
                .rposition(|u| u.first <= v)
                .expect("a variable of an unknown");
            let v = v - unknowns[u].first;
            (u, v / (d + 1), v % (d + 1))
        };
        // the values of each unknown and test function on a cell
        let local: Vec<usize> = unknowns
            .iter()
            .map(|u| self.spaces[&u.space].nodes.local * self.spaces[&u.space].components.unwrap_or(1))
            .collect();
        let starts: Vec<usize> = (0..local.len())
            .map(|k| {
                (0..k)
                    .filter(|j| unknowns[*j].test == unknowns[k].test)
                    .map(|j| local[j])
                    .sum()
            })
            .collect();
        let total = |test: bool| {
            unknowns
                .iter()
                .zip(&local)
                .filter(|(u, _)| u.test == test)
                .map(|(_, n)| n)
                .sum::<usize>()
        };
        let (rows, columns) = (total(true), total(false));
        let mut matrix = vec![0.0; rows * columns];
        let mut load = vec![0.0; rows];
        let mut spaces: Vec<&str> = unknowns.iter().map(|u| u.space.as_str()).collect();
        spaces.sort_unstable();
        spaces.dedup();
        let space_of: Vec<usize> = unknowns
            .iter()
            .map(|u| spaces.iter().position(|s| *s == u.space).expect("a space"))
            .collect();
        let mut bases: Vec<Vec<[f64; 4]>> = vec![Vec::new(); spaces.len()];
        let components: Vec<usize> = unknowns
            .iter()
            .map(|u| self.spaces[&u.space].components.unwrap_or(1))
            .collect();
        for chunk in self.chunks_of(&items, on_sides) {
            self.budget.check()?;
            let mut pieces = Vec::new();
            self.at_points(
                integrand,
                &chunk,
                (0, chunk.items.len() * chunk.each),
                unknowns,
                &mut pieces,
            )?;
            for (_, _, f) in &pieces {
                // a product with a test function of value 0 leaves coefficients that are 0 at every point
                if f.lin.iter().any(|(v, c)| *v < tests && !c.vanishes()) || !f.c.vanishes() {
                    return Err(refused(text!("a term of the weak form has no test function")));
                }
                if f.quad.iter().any(|((a, b), c)| (*b < tests || *a >= tests) && !c.vanishes()) {
                    return Err(refused(text!(
                        "the weak form is not linear in the unknowns and in the test functions"
                    )));
                }
            }
            let mut piece = 0;
            for (i, item) in chunk.items.iter().enumerate() {
                matrix.fill(0.0);
                load.fill(0.0);
                for p in i * chunk.each..(i + 1) * chunk.each {
                    while p >= pieces[piece].1 {
                        piece += 1;
                    }
                    let (from, _, form) = &pieces[piece];
                    let (_, _, w) = self.point(&chunk, p);
                    for (space, basis) in spaces.iter().zip(&mut bases) {
                        self.basis(&chunk, space, p, basis);
                    }
                    let basis = |u: usize| &bases[space_of[u]];
                    let place = |u: usize, node: usize, c: usize| starts[u] + node * components[u] + c;
                    for (v, value) in &form.lin {
                        let (t, c, k) = what(*v);
                        let value = factor * w * value.at(p - from);
                        for (node, b) in basis(t).iter().enumerate() {
                            load[place(t, node, c)] += value * b[k];
                        }
                    }
                    for ((v, r), value) in &form.quad {
                        let ((u, cu, ku), (t, ct, kt)) = (what(*v), what(*r));
                        let value = factor * w * value.at(p - from);
                        for (row, a) in basis(t).iter().enumerate() {
                            let a = value * a[kt];
                            let at = place(t, row, ct) * columns;
                            for (column, b) in basis(u).iter().enumerate() {
                                matrix[at + place(u, column, cu)] += a * b[ku];
                            }
                        }
                    }
                }
                // where the values of the cell are in the system
                let global = |test: bool| {
                    let of = |(u, _): (&Unknown, usize)| {
                        let space = &self.spaces[&u.space];
                        let count = space.components.unwrap_or(1);
                        let offset = u.offset;
                        space
                            .nodes
                            .cell(item.cell)
                            .iter()
                            .flat_map(move |n| (0..count).map(move |c| offset + n * count + c))
                            .collect::<Vec<_>>()
                    };
                    unknowns
                        .iter()
                        .zip(0..)
                        .filter(|(u, _)| u.test == test)
                        .flat_map(of)
                        .collect::<Vec<usize>>()
                };
                system.add(&global(true), &global(false), &matrix, &load)?;
            }
        }
        Ok(())
    }

    /// The cells or the sides of an integral in chunks.
    fn chunks_of<'m>(&self, items: &'m [Side], on_sides: bool) -> impl Iterator<Item = Chunk<'m>> {
        let d = self.mesh.dimension;
        let points = rule(d - usize::from(on_sides), self.degree);
        let each = points.len();
        let table = |space: &Space| -> Vec<Table> {
            let of = |l: &Bary| {
                space
                    .nodes
                    .values(d, l)
                    .into_iter()
                    .zip(space.nodes.slopes(d, l))
                    .collect()
            };
            match on_sides {
                false => points.iter().map(|(l, _)| of(l)).collect(),
                true => (0..=d)
                    .flat_map(|o| points.iter().map(move |(l, _)| on_side(d, o, l)))
                    .map(|l| of(&l))
                    .collect(),
            }
        };
        let tables = self.spaces.iter().map(|(id, s)| (id.clone(), table(s))).collect();
        let rule = Rc::new(Rule { points, tables });
        items.chunks((POINTS / each).max(1)).map(move |items| Chunk {
            items,
            on_sides,
            rule: rule.clone(),
            each,
        })
    }
}

/// The equations of the free values.
struct System {
    fixed: Vec<Option<f64>>,
    free: Vec<usize>,
    rhs: Vec<f64>,
    elements: Vec<(usize, usize, f64)>,
    limit: usize,
    /// Whether the columns are all the values, those given too, and their derivatives after them.
    whole: bool,
}

/// The integrals of an equation to add: all, those that do not change with the time, or those that do.
#[derive(Clone, Copy, PartialEq)]
enum Which {
    All,
    Still,
    Changing,
}

/// The number of each free value among them, and how many they are.
fn numbered(fixed: &[Option<f64>]) -> (Vec<usize>, usize) {
    let mut count = 0;
    let number = |f: &Option<f64>| match f {
        Some(_) => usize::MAX,
        None => {
            count += 1;
            count - 1
        }
    };
    let free = fixed.iter().map(number).collect();
    (free, count)
}

impl System {
    /// Adds the matrix and the load of a cell.
    fn add(&mut self, rows: &[usize], columns: &[usize], matrix: &[f64], load: &[f64]) -> Result<(), MathError> {
        for (i, row) in rows.iter().enumerate() {
            if self.fixed[*row].is_some() {
                continue;
            }
            let at = self.free[*row];
            self.rhs[at] -= load[i];
            for (column, value) in columns.iter().zip(&matrix[i * columns.len()..]) {
                if self.whole {
                    if *value != 0.0 {
                        self.elements.push((at, *column, *value));
                    }
                    continue;
                }
                match self.fixed[*column] {
                    Some(known) => self.rhs[at] -= value * known,
                    None if *value != 0.0 => self.elements.push((at, self.free[*column], *value)),
                    None => {}
                }
            }
        }
        if self.elements.len() > PENDING {
            self.elements = self.merged(false)?;
        }
        Ok(())
    }

    /// The elements with those of the same place added up.
    fn merged(&mut self, last: bool) -> Result<Vec<(usize, usize, f64)>, MathError> {
        let mut all = std::mem::take(&mut self.elements);
        // a stable order: the sum of a place does not depend on the sort
        all.sort_by_key(|(i, j, _)| (*j, *i));
        let mut out: Vec<(usize, usize, f64)> = Vec::with_capacity(if last { 0 } else { PENDING });
        for (i, j, v) in all {
            match out.last_mut() {
                Some(l) if (l.0, l.1) == (i, j) => l.2 += v,
                _ => out.push((i, j, v)),
            }
        }
        let bytes = out.len() * std::mem::size_of::<(usize, usize, f64)>();
        if bytes > self.limit {
            return Err(MathError::new(text!(
                "the matrix takes ${bytes} bytes, over the ${limit} of max-tensor-bytes",
                bytes,
                limit = self.limit
            )));
        }
        Ok(out)
    }
}

impl OnMesh for Fem<'_, '_> {
    fn whole(&self, id: &str) -> Result<TensorData, MathError> {
        let d = self.mesh.dimension;
        let shaped = |shape: Vec<usize>, data: Vec<f64>| TensorData {
            shape,
            data,
            imaginary: None,
        };
        match self.kind(id) {
            "TtDomainIntegral" => Ok(shaped(Vec::new(), vec![self.integral(id)?])),
            "TtMeshNodes" => {
                let space = self.view.operands(id).iter().find_map(|o| match &o.operand {
                    Operand::Transformation(t) => self.spaces.get(t),
                    _ => None,
                });
                let space = space.ok_or_else(|| MathError::at("the space has no field in the model", id))?;
                Ok(shaped(
                    vec![space.nodes.points.len() / d, d],
                    space.nodes.points.clone(),
                ))
            }
            "TtMeshCells" => Ok(shaped(
                vec![self.mesh.count(), d + 1],
                self.mesh.cells.iter().map(|v| (v + 1) as f64).collect(),
            )),
            _ => Err(MathError::coded(
                "E033",
                text!("a field, its gradient or the normal outside an integral over a domain"),
                id,
            )),
        }
    }

    fn at(&self, id: &str, points: &[Vec<f64>]) -> Result<(Vec<f64>, Option<usize>), MathError> {
        let d = self.mesh.dimension;
        let record = self.field_of(id)?;
        let name = || {
            self.view
                .symbol_of_record(record)
                .map_or_else(|| record.to_string(), |s| s.name.clone())
        };
        let (Some(link), Some(values)) = (
            self.links.fields.iter().find(|f| f.record == record),
            self.known.get(record),
        ) else {
            return Err(MathError::coded(
                "E033",
                text!(
                    "the value of `${name}` at a point is not known in a weak form that finds it",
                    name = name()
                ),
                id,
            ));
        };
        if points.len() != d {
            return Err(MathError::coded(
                "E014",
                text!("a point of the mesh has ${count} coordinates", count = d),
                id,
            ));
        }
        let space = &self.spaces[&link.space];
        let count = space.components.unwrap_or(1);
        let mut out = Vec::with_capacity(points[0].len() * count);
        let mut last = 0;
        for p in 0..points[0].len() {
            let x: Vec<f64> = points.iter().map(|c| c[p]).collect();
            let Some((cell, l)) = self.locate(&x, last) else {
                return Err(MathError::coded(
                    "E033",
                    text!(
                        "the point (${point}) is outside the mesh of `${name}`",
                        point = x.iter().map(f64::to_string).collect::<Vec<_>>().join(", "),
                        name = name()
                    ),
                    id,
                ));
            };
            last = cell;
            let basis = space.nodes.values(d, &l);
            for c in 0..count {
                out.push(
                    basis
                        .iter()
                        .zip(space.nodes.cell(cell))
                        .map(|(b, n)| b * values.data[n * count + c])
                        .sum(),
                );
            }
        }
        Ok((out, space.components))
    }
}

impl Fem<'_, '_> {
    /// The cell of a point, from the cell `near` on, and its place there.
    fn locate(&self, x: &[f64], near: usize) -> Option<(usize, Bary)> {
        const OUTSIDE: f64 = -1e-9;
        let d = self.mesh.dimension;
        let count = self.mesh.count();
        (near..count).chain(0..near).find_map(|c| {
            let origin = self.mesh.point(self.mesh.cell(c)[0]);
            let mut l: Bary = [1.0, 0.0, 0.0, 0.0];
            for i in 1..=d {
                l[i] = (0..d)
                    .map(|k| (x[k] - origin[k]) * self.geometry[c].gradient[i][k])
                    .sum();
                l[0] -= l[i];
                // `!(… ≥ …)`: a coordinate that is not a number is in no cell
                if !(l[i] >= OUTSIDE) {
                    return None;
                }
            }
            (l[0] >= OUTSIDE).then_some((c, l))
        })
    }
}

/// The mesh of the record `id`: its generator with the numbers of the run.
fn mesh(view: &ModelView<'_>, id: &str, budget: &RunBudget) -> Result<(Mesh, Vec<Loop>), MathError> {
    let refused = |m: Text| MathError::coded("E033", m, id);
    let record = view
        .record("moqui.math.Mesh", id)
        .ok_or_else(|| MathError::at(text!("${id} not found", id), id))?;
    let topology: serde_json::Value = record
        .get("topology")
        .and_then(|t| serde_json::from_str(t).ok())
        .unwrap_or_default();
    let text = |k: &str| topology.get(k).and_then(|v| v.as_str()).unwrap_or_default();
    let scalar = |name: &str| -> Result<f64, MathError> {
        let s = view.symbol(name).ok_or_else(|| {
            MathError::at(
                text!("`${name}` is not a symbol of the model", name = name.to_string()),
                id,
            )
        })?;
        match view.transformation_of(name) {
            Some(t) => Eval::<f64>::new(view)
                .transformation(&t)?
                .data
                .first()
                .copied()
                .ok_or_else(|| MathError::at("no value", id)),
            None => view.parameter_value(&s.record),
        }
    };
    let number = |t: &str| match t.replace('−', "-").parse::<f64>() {
        Ok(v) => Ok(v),
        Err(_) => scalar(t),
    };
    let limit = |count: f64| match count * 8.0 > budget.max_tensor_bytes as f64 {
        true => Err(refused(text!(
            "the mesh takes ${bytes} bytes, over the ${limit} of max-tensor-bytes",
            bytes = count * 8.0,
            limit = budget.max_tensor_bytes
        ))),
        false => Ok(()),
    };
    let generator = text("generator");
    let array = |name: &str| {
        let s = view.symbol(name).ok_or_else(|| {
            MathError::at(
                text!("`${name}` is not a symbol of the model", name = name.to_string()),
                id,
            )
        })?;
        match view.transformation_of(name) {
            Some(t) => Eval::<f64>::new(view)
                .transformation(&t)?
                .to_f64()
                .ok_or_else(|| MathError::at("no value", id)),
            None => view.array_value(&s.entity, &s.record),
        }
    };
    if generator == "mesh" {
        let (points, cells) = (array(text("vertices"))?, array(text("cells"))?);
        let ([_, d], [count, width]) = (&points.shape[..], &cells.shape[..]) else {
            return Err(refused(text!(
                "the points and the cells of a mesh are matrices, a row for each"
            )));
        };
        if *width != d + 1 || !(1..=3).contains(d) || *count == 0 {
            return Err(refused(text!(
                "the cells of a mesh of points of ${dimension} coordinates have ${count} vertices, not ${given}",
                dimension = *d,
                count = d + 1,
                given = *width
            )));
        }
        limit((points.data.len() + cells.data.len()) as f64)?;
        if let Some(k) = cells
            .data
            .iter()
            .position(|v| v.fract() != 0.0 || *v < 1.0 || *v > 9e15)
        {
            return Err(refused(text!(
                "the cell ${cell} has the point ${point}: the points are counted from 1",
                cell = k / width + 1,
                point = cells.data[k]
            )));
        }
        let made = Mesh::of_data(*d, points.data, cells.data.iter().map(|v| *v as usize - 1).collect());
        return Ok((made.map_err(refused)?, Vec::new()));
    }
    // `2 r`, `-r`, `0.1`: a product of numbers and scalars
    let product = |v: &serde_json::Value| -> Result<f64, MathError> {
        let serde_json::Value::String(s) = v else {
            return Ok(v.as_f64().unwrap_or(f64::NAN));
        };
        let mut out = 1.0;
        for f in s.split([' ', '·', '*', '×']).filter(|f| !f.is_empty()) {
            out *= match f.strip_prefix(['-', '−']) {
                Some(f) => -number(f)?,
                None => number(f)?,
            };
        }
        Ok(out)
    };
    if let Some(shape) = topology.get("outline") {
        let size = product(&topology["size"])?;
        if !(size > 0.0) || !size.is_finite() {
            return Err(refused(text!(
                "the size of the triangles of a mesh is a number above 0, not ${size}",
                size
            )));
        }
        let line = |s: &serde_json::Value| -> Result<Loop, MathError> {
            let name = s.get("name").and_then(|n| n.as_str()).unwrap_or_default();
            let list = |v: &serde_json::Value| {
                v.as_array()
                    .into_iter()
                    .flatten()
                    .map(product)
                    .collect::<Result<Vec<f64>, _>>()
            };
            if let Some(disk) = s.get("disk") {
                let d = list(disk)?;
                let [x, y, radius] = d[..] else {
                    return Err(MathError::at("a disk has a centre and a radius", id));
                };
                if !(radius > 0.0) || !radius.is_finite() {
                    return Err(refused(text!(
                        "the radius of a disk is a number above 0, not ${radius}",
                        radius
                    )));
                }
                limit(2.0 * std::f64::consts::PI * radius / size * 2.0)?;
                return Ok(Loop::disk(name, [x, y], radius, size));
            }
            if let Some(ends) = s.get("box").and_then(|b| b.as_array()) {
                let ends = ends.iter().map(list).collect::<Result<Vec<_>, _>>()?.concat();
                let [a, b, c, d] = ends[..] else {
                    return Err(MathError::at("a rectangle has two ends in each direction", id));
                };
                if !(a < b && c < d) {
                    return Err(refused(text!(
                        "the domain of the mesh is empty: its ends are ${low} and ${high}",
                        low = format!("{:?}", [a, c]),
                        high = format!("{:?}", [b, d])
                    )));
                }
                return Ok(Loop::polygon(name, vec![[a, c], [b, c], [b, d], [a, d]]));
            }
            if let Some(corners) = s.get("polygon").and_then(|p| p.as_str()) {
                let given = array(corners)?;
                if given.shape.len() != 2 || given.shape[1] != 2 {
                    return Err(refused(text!(
                        "the corners of a polygon are a matrix with two columns, a row for each"
                    )));
                }
                return Ok(Loop::polygon(
                    name,
                    given.data.chunks_exact(2).map(|p| [p[0], p[1]]).collect(),
                ));
            }
            let mut points = Vec::new();
            for p in s.get("polygon").and_then(|p| p.as_array()).into_iter().flatten() {
                let p = list(p)?;
                let [x, y] = p[..] else {
                    return Err(MathError::at("a corner of a polygon has two coordinates", id));
                };
                points.push([x, y]);
            }
            Ok(Loop::polygon(name, points))
        };
        let outer = line(shape)?;
        let holes = topology
            .get("holes")
            .and_then(|h| h.as_array())
            .into_iter()
            .flatten()
            .map(line)
            .collect::<Result<Vec<_>, _>>()?;
        // a solid along a height: ⌈(b − a)/h⌉ layers of three tetrahedra on each triangle (Language.md 8.15)
        let height = match topology.get("height").and_then(|h| h.as_array()) {
            Some(ends) => {
                let ends = ends.iter().map(product).collect::<Result<Vec<f64>, _>>()?;
                let [a, b] = ends[..] else {
                    return Err(MathError::at("a solid along a height has two ends of it", id));
                };
                if !(a < b) || !(b - a).is_finite() {
                    return Err(refused(text!(
                        "the solid of the mesh is empty: its height goes from ${low} to ${high}",
                        low = a,
                        high = b
                    )));
                }
                Some((a, b, ((b - a) / size).ceil().max(1.0)))
            }
            None => None,
        };
        // three vertices for each triangle, of 8 bytes; four for each of the three tetrahedra of a prism
        let layers = height.map_or(1.0, |(_, _, n)| 4.0 * n);
        limit(3.0 * outline::estimate(&outer, &holes, size) * layers)?;
        budget.check()?;
        let most = budget.max_tensor_bytes / 24 / layers as usize;
        let made = outline::triangles(&outer, &holes, size, most.max(1)).map_err(refused)?;
        let made = match height {
            Some((a, b, n)) => Mesh::extrude(&made, a, b, n as usize),
            None => made,
        };
        return Ok((made, [vec![outer], holes].concat()));
    }
    let dimension = match generator {
        "segments" => 1,
        "triangles" => 2,
        "tetrahedra" => 3,
        other => {
            return Err(MathError::coded(
                "E013",
                text!(
                    "MmsmFem does not run on a mesh of `${generator}`: write `segments`, `triangles`, `tetrahedra` or `mesh`",
                    generator = other.to_string()
                ),
                id,
            ));
        }
    };
    let corner = |field: &str| -> Result<Vec<f64>, MathError> {
        let vector = record.get(field).cloned().unwrap_or_default();
        let mut out = vec![None; dimension];
        for (_, c) in view
            .ir
            .entities
            .get("moqui.math.VectorComponent")
            .into_iter()
            .flat_map(|m| m.iter())
        {
            if c.get("vectorId") == Some(&vector)
                && let Some(k) = c.get("dimensionIndex").and_then(|k| k.parse::<usize>().ok())
                && k < dimension
                && let Some(v) = c.get("symbolicValue").or_else(|| c.get("realValue"))
            {
                out[k] = Some(number(v)?);
            }
        }
        out.into_iter()
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(|| MathError::at("the domain of the mesh has no ends", id))
    };
    let (low, high) = (corner("boundingBoxMinVectorId")?, corner("boundingBoxMaxVectorId")?);
    if low.iter().zip(&high).any(|(a, b)| !(a < b) || !(b - a).is_finite()) {
        return Err(refused(text!(
            "the domain of the mesh is empty: its ends are ${low} and ${high}",
            low = format!("{low:?}"),
            high = format!("{high:?}")
        )));
    }
    let mut counts = Vec::new();
    for c in topology.get("cells").and_then(|c| c.as_array()).into_iter().flatten() {
        let count = product(c)?;
        if !(count >= 1.0) || count.fract() != 0.0 {
            return Err(refused(text!(
                "a mesh has a whole number of cells from 1 in each direction, not ${count}",
                count
            )));
        }
        counts.push(count);
    }
    if counts.len() != dimension {
        return Err(MathError::at("the mesh has no number of cells for each direction", id));
    }
    let simplices = [1.0, 2.0, 6.0][dimension - 1] * (dimension + 1) as f64;
    limit(counts.iter().product::<f64>() * simplices)?;
    Ok((
        Mesh::of_box(&low, &high, &counts.iter().map(|c| *c as usize).collect::<Vec<_>>()),
        Vec::new(),
    ))
}
