//! Pure-Rust execution providers and registry (`MmsmReference`, `MmsmFaer`,
//! `MmsmClarabel`, `MmsmArgmin`, `MmsmPumpkin`, `MmsmDiffsol`, `MmsmFem`).

// `!(a > b)` refuses a NaN with the values out of range, which `a <= b` would let through; the other lints are of
// taste, as the numbers of arguments and the size of the errors; the constants are as their sources publish them.
#![allow(
    clippy::neg_cmp_op_on_partial_ord,
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::large_enum_variant,
    clippy::result_large_err,
    clippy::needless_range_loop,
    clippy::excessive_precision,
    clippy::chunks_exact_to_as_chunks,
    clippy::manual_checked_ops
)]

pub use math_text::{Text, text};

#[cfg(feature = "argmin")]
pub mod argmin_provider;
#[cfg(feature = "candle")]
pub mod candle_host;
#[cfg(feature = "candle")]
pub mod candle_provider;
#[cfg(feature = "candle")]
pub mod candle_training;
pub mod cells;
pub mod check;
pub mod compare;
pub mod complex;
#[cfg(feature = "clarabel")]
pub mod clarabel_provider;
#[cfg(feature = "clarabel")]
pub mod cones;
pub mod decomp;
pub mod eval;
pub mod frames;
#[cfg(feature = "faer")]
pub mod faer_provider;
#[cfg(feature = "fem")]
pub mod fem;
pub mod gradient;
pub mod boolean;
#[cfg(feature = "graph")]
pub mod graph;
pub mod indexing;
pub mod jet;
pub mod loss;
pub mod mesh;
pub mod model;
#[cfg(feature = "diffsol")]
pub mod ode_provider;
#[cfg(feature = "fem")]
pub mod outline;
#[cfg(feature = "signal")]
pub mod filters;
#[cfg(feature = "hypothesis")]
pub mod hypothesis;
#[cfg(feature = "learn")]
pub mod learn;
#[cfg(feature = "probability")]
pub mod probability;
#[cfg(feature = "signal")]
pub mod signal;
pub mod problem;
#[cfg(feature = "pumpkin")]
pub mod pumpkin_provider;
pub mod quadrature;
pub mod sampled;
pub mod sparse;
pub mod statistics;
pub mod tensor;
pub mod transformation;
pub mod unroll;
pub mod viz;

use math_ir::MathIr;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tensor::TensorData;

/// What a run asks of a plan.
#[derive(Debug, Clone, Default)]
pub struct PlanRequest {
    /// The model to run (the IR's only model when `None`).
    pub model_id: Option<String>,
    /// The symbols to return; empty: the model's outputs.
    pub outputs: Vec<String>,
    /// Defaults of the seed's `ParameterDef`s by id (ADR 0007): no numeric default is written in an engine.
    pub defaults: HashMap<String, f64>,
    /// The seed's `defaultEnumId` of each choice setting (a `ParameterDef` of type `PtEnumeration`) by id.
    pub choices: HashMap<String, String>,
    /// The most Taylor coefficients that a value carries in a derivation, as the server allows; the engines' own
    /// bound (`jet::MAX_COEFFICIENTS`) when `None`.
    pub derivative_coefficients: Option<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct Inputs {
    pub tensors: HashMap<String, TensorData>,
    /// The members of a set, in order (Language.md 3.4).
    pub sets: HashMap<String, Vec<String>>,
    /// The tuples of a tuple set, in order (Language.md 8.10).
    pub tuples: HashMap<String, Vec<Vec<String>>>,
    /// Data on sets given by member name, `{"standard": 40}` or `{"machineA": {"standard": 2}}`: each value with
    /// its members, one per axis. Ordered by the members of the sets when the model is bound.
    pub keyed: HashMap<String, Vec<(Vec<String>, f64)>>,
}

#[derive(Debug, Clone, Default)]
pub struct Outputs {
    pub tensors: HashMap<String, TensorData>,
    /// The solver's status (`Solved`, `Infeasible`, ...), when the engine solves a problem.
    pub status: Option<String>,
    /// What the run should record: method, gradients, iterations.
    pub messages: Vec<String>,
    /// What the run measured, by field of `MathModelPerf`: a training gives its epochs, its batches and its loss.
    pub measures: HashMap<String, f64>,
    /// The curve of a training (Language.md 8.14): the epoch, the loss after it and the learning rate of its steps.
    pub curve: Vec<[f64; 3]>,
    /// The settings the engine read, each `ParameterDef` with the value it used (Language.md 8.0, the settings a run used).
    pub settings: std::collections::BTreeMap<String, f64>,
    /// The values it computed from them that change the numbers, as the quadrature degree of the finite elements.
    pub derived: std::collections::BTreeMap<String, f64>,
}

#[derive(Debug, Clone)]
pub struct RunBudget {
    pub max_run_seconds: u64,
    pub max_tensor_bytes: usize,
    /// Set when the run is cancelled or out of time: a plan stops at its next check.
    pub stop: Arc<AtomicBool>,
}

impl RunBudget {
    pub fn new(max_run_seconds: u64, max_tensor_bytes: usize) -> Self {
        Self {
            max_run_seconds,
            max_tensor_bytes,
            stop: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn check(&self) -> Result<(), MathError> {
        if self.stop.load(Ordering::Relaxed) {
            Err(MathError::new("run stopped"))
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone)]
pub struct MathError {
    /// The message in English.
    pub message: String,
    /// The message as a template and its places, for the user's locale (Language.md 6.1).
    pub text: Text,
    /// The record the error is about, for the `.math` line and column through the source map.
    pub record: Option<String>,
    /// The run error's code (`E001`…, Language.md 10), when it has one.
    pub code: Option<&'static str>,
}

impl MathError {
    pub fn new(msg: impl Into<Text>) -> Self {
        let text = msg.into();
        Self {
            message: text.to_string(),
            text,
            record: None,
            code: None,
        }
    }

    pub fn at(msg: impl Into<Text>, record: &str) -> Self {
        Self {
            record: Some(record.to_string()),
            ..Self::new(msg)
        }
    }

    /// A run error of the catalogue (Language.md 10), about `record`.
    pub fn coded(code: &'static str, msg: impl Into<Text>, record: &str) -> Self {
        Self {
            record: Some(record.to_string()),
            code: Some(code),
            ..Self::new(msg)
        }
    }

    /// A run error of the catalogue that names no record.
    pub fn coded_free(code: &'static str, msg: impl Into<Text>) -> Self {
        Self {
            code: Some(code),
            ..Self::new(msg)
        }
    }

    /// This error, about `record` if it names none.
    pub fn or_at(mut self, record: &str) -> Self {
        if self.record.is_none() {
            self.record = Some(record.to_string());
        }
        self
    }
}

impl From<String> for MathError {
    fn from(m: String) -> Self {
        MathError::new(m)
    }
}

impl std::fmt::Display for MathError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.code {
            Some(c) => write!(f, "{c}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for MathError {}

pub trait Plan: Send {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError>;
}

pub trait MathProvider: Send + Sync {
    fn engine(&self) -> &'static str;
    fn version(&self) -> &'static str;
    fn capabilities(&self) -> &[&'static str];
    /// Whether it computes with complex numbers (Language.md 8.4); a model that has them is refused otherwise.
    fn complex(&self) -> bool {
        false
    }
    fn compile(&self, ir: &MathIr, plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError>;
}

#[derive(Default)]
pub struct ProviderRegistry {
    providers: BTreeMap<String, Arc<dyn MathProvider>>,
}

impl ProviderRegistry {
    /// The engines that run in the server process: Reference, and each one whose feature the build has.
    pub fn with_builtin_pure_rust() -> Self {
        let mut reg = Self::default();
        reg.register(Arc::new(ReferenceProvider));
        #[cfg(feature = "faer")]
        reg.register(Arc::new(faer_provider::FaerProvider));
        #[cfg(feature = "clarabel")]
        reg.register(Arc::new(clarabel_provider::ClarabelProvider));
        #[cfg(feature = "argmin")]
        reg.register(Arc::new(argmin_provider::ArgminProvider));
        #[cfg(feature = "pumpkin")]
        reg.register(Arc::new(pumpkin_provider::PumpkinProvider));
        #[cfg(feature = "diffsol")]
        reg.register(Arc::new(ode_provider::DiffsolProvider));
        #[cfg(feature = "fem")]
        reg.register(Arc::new(fem::FemProvider));
        #[cfg(feature = "candle")]
        reg.register(Arc::new(candle_provider::CandleProvider::default()));
        reg
    }

    pub fn register(&mut self, provider: Arc<dyn MathProvider>) {
        self.providers.insert(provider.engine().to_string(), provider);
    }

    pub fn get(&self, engine: &str) -> Option<&Arc<dyn MathProvider>> {
        self.providers.get(engine)
    }

    pub fn providers(&self) -> impl Iterator<Item = &Arc<dyn MathProvider>> {
        self.providers.values()
    }
}

/// Every operation of the model's DAG is one `engine` runs: otherwise an error on the first record that is not.
pub fn require_capabilities(view: &model::ModelView<'_>, provider: &dyn MathProvider) -> Result<(), MathError> {
    let caps = provider.capabilities();
    for t in view.topological(&view.linked_transformations())? {
        let ty = view
            .transformation(&t)
            .and_then(|a| a.get("transformationTypeEnumId"))
            .cloned()
            .unwrap_or_default();
        if !caps.contains(&ty.as_str()) {
            return Err(MathError::coded(
                "E013",
                text!(
                    "engine ${engine} does not run ${operation} (Transformation ${id}, docs/Providers.md)",
                    engine = provider.engine(),
                    operation = ty,
                    id = t
                ),
                &t,
            ));
        }
    }
    if !provider.complex() {
        complex::refuse(view, provider.engine())?;
    }
    Ok(())
}

/// The prefix of the output that gives the mesh of a field to its chart: `mesh:u` has a row for each interval, triangle or
/// tetrahedron, with the node of each corner, from 1, and its coordinates.
pub const MESH: &str = "mesh:";

/// The fields that a weak form finds (only the engine of finite elements runs one).
pub fn weak_fields(view: &model::ModelView<'_>) -> Vec<String> {
    #[cfg(feature = "fem")]
    if fem::is_weak(view) {
        return fem::solved_fields(view);
    }
    let _ = view;
    Vec::new()
}

/// The outputs a run returns when the caller names none: the model's computed symbols and unknowns.
pub fn default_outputs(view: &model::ModelView<'_>) -> Vec<String> {
    // a system of ODEs (only diffsol runs one): the time, then the states
    #[cfg(feature = "diffsol")]
    if ode_provider::is_ode(view) {
        return ode_provider::ode_outputs(view);
    }
    let fields = weak_fields(view);
    #[cfg(feature = "fem")]
    let fields = if fem::in_time(view) { [vec!["t".to_string()], fields].concat() } else { fields };
    // `V Λ ≔ eigh(C)`: the transformation has no value of its own, its factors have
    let factors = |s: &model::Symbol| view.record("moqui.math.MatrixDecomposition", &s.record);
    let matrices: HashSet<&String> = view
        .symbols()
        .filter_map(factors)
        .flat_map(|d| ["leftMatrixId", "diagMatrixId", "rightMatrixId"].iter().filter_map(|f| d.get(*f)))
        .collect();
    view.symbols()
        .filter(|s| {
            matches!(s.kind, model::SymbolKind::Computed | model::SymbolKind::Unknown) && factors(s).is_none()
                || matrices.contains(&s.record)
                || fields.contains(&s.name)
        })
        .filter(|s| !view.is_open_function(&s.name))
        // `t p ≔ t_test(x, y)`: the vector behind the two names is not a result
        .filter(|s| !(s.name.contains(' ') && s.name.split(' ').all(|n| view.symbol(n).is_some())))
        .map(|s| s.name.clone())
        .collect()
}

/// A code of the catalogue of run errors (Language.md 10), from the text an engine in another process sends.
pub fn run_code(code: &str) -> Option<&'static str> {
    const CODES: &[&str] = &[
        "E001", "E002", "E003", "E004", "E005", "E006", "E007", "E010", "E011", "E012", "E013", "E014", "E015", "E016",
        "E017", "E018", "E019", "E020", "E021", "E022", "E023", "E024", "E025", "E026", "E027", "E028", "E029", "E030",
        "E031", "E032", "E033", "E034",
    ];
    CODES.iter().find(|c| **c == code).copied()
}

/// The reference executor: the DAG in topological order, on `f64`.
pub struct ReferenceProvider;

impl MathProvider for ReferenceProvider {
    fn engine(&self) -> &'static str {
        "MmsmReference"
    }

    fn version(&self) -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    fn capabilities(&self) -> &[&'static str] {
        eval::REFERENCE_OPERATIONS
    }

    fn complex(&self) -> bool {
        true
    }

    fn compile(&self, ir: &MathIr, plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError> {
        let view = model::ModelView::new(ir, plan.model_id.as_deref())?;
        crate::require_capabilities(&view, self)?;
        Ok(Box::new(EvalPlan {
            ir: ir.clone(),
            request: plan.clone(),
        }))
    }
}

/// A plan that evaluates the requested symbols with [`eval::Eval`].
pub struct EvalPlan {
    pub ir: MathIr,
    pub request: PlanRequest,
}

impl Plan for EvalPlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut view = model::ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.set_request(&self.request);
        view.bind_inputs(inputs)?;
        view.check_sizes(budget.max_tensor_bytes, &self.request.outputs)?;
        let outputs = if self.request.outputs.is_empty() {
            default_outputs(&view)
        } else {
            self.request.outputs.clone()
        };
        let mut ev: eval::Eval<'_, '_, f64> = eval::Eval::new(&view);
        ev.stop = Some(budget.stop.clone());
        ev.max_bytes = budget.max_tensor_bytes;
        let mut walk = complex::Walk::new(&mut ev, complex::Types::of(&view)?);
        let mut out = Outputs::default();
        for name in outputs {
            budget.check()?;
            let value = walk.symbol(&name)?;
            out.tensors.insert(name, value);
        }
        out.messages.extend(view.draws_note());
        Ok(out)
    }
}

/// The value of symbol `name`: computed by its transformation, else its given value.
pub fn evaluate_symbol(
    view: &model::ModelView<'_>,
    ev: &mut eval::Eval<'_, '_, f64>,
    name: &str,
) -> Result<TensorData, MathError> {
    let sym = view.symbol(name).ok_or_else(|| {
        MathError::at(
            text!("output `${name}` not declared in ${definition}", name, definition = &view.def_id),
            &view.def_id,
        )
    })?;
    let value = match sym.kind {
        model::SymbolKind::Computed => {
            let t = view
                .transformation_of(name)
                .ok_or_else(|| MathError::at(text!("no transformation computes `${name}`", name), &sym.record))?;
            ev.transformation(&t)?
        }
        model::SymbolKind::Unknown => {
            return Err(MathError::at(
                text!("`${name}` is an unknown: an optimization engine finds it, not the direct executor", name),
                &sym.record,
            ));
        }
        model::SymbolKind::Scalar => eval::Tens::scalar(view.parameter_value(&sym.record)?),
        model::SymbolKind::Array => return view.array_value(&sym.entity, &sym.record),
        model::SymbolKind::Set | model::SymbolKind::Tuples => {
            return Err(MathError::at(
                text!("`${name}` is a set, not a value", name),
                &sym.record,
            ));
        }
    };
    value
        .to_f64()
        .ok_or_else(|| MathError::at(text!("`${name}` has no numeric value", name), &sym.record))
}
