//! A model as the engines read it: the records of one `MathModel` of a [`MathIr`], its symbols, the values the
//! model and the caller give them, and the expression DAG of its transformations with operands by role
//! (ADR 0005: a role is found by its name, never by position).

use crate::tensor::TensorData;
use crate::{Inputs, MathError, Text, text};
use math_ir::MathIr;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

pub type Attrs = BTreeMap<String, String>;

/// The names of members given as numbers, written as the numbers are (`2`, `2.5`): a number past 2⁵³ is not exact.
fn member_names(row: &[f64]) -> Result<Vec<String>, Text> {
    row.iter()
        .map(|x| {
            if !x.is_finite() || x.abs() >= 9_007_199_254_740_992.0 {
                return Err(text!(
                    "the member ${member} is a number past 2⁵³, which is not exact: give the members as names",
                    member = x
                ));
            }
            Ok(x.to_string())
        })
        .collect()
}

/// What a symbol of the definition is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKind {
    /// A scalar `ParameterDef` / `Parameter` of the definition.
    Scalar,
    /// A vector, matrix or tensor of the definition.
    Array,
    /// A set (`EnumerationType`).
    Set,
    /// A tuple set (a `Tensor` with `TpTupleSet`, Language.md 8.10).
    Tuples,
    /// A transformation with a symbol (`C ≔ A B`): computed, never given.
    Computed,
    /// An unknown of the objective's subscript: found by the engine.
    Unknown,
}

#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: String,
    pub kind: SymbolKind,
    /// The record that declares it (`Parameter`, `Matrix`, ...), for the source map.
    pub record: String,
    pub entity: String,
}

/// An operand of a transformation.
#[derive(Debug, Clone)]
pub enum Operand {
    Transformation(String),
    Parameter(String),
    Vector(String),
    Matrix(String),
    Tensor(String),
    Enum(String),
}

#[derive(Debug, Clone)]
pub struct OperandRef {
    pub index: i64,
    pub role: String,
    pub operand: Operand,
}

/// The fields of `Transformation` that name the record it computes, with the operand field that reads that record.
const RESULT_FIELDS: [(&str, &str); 4] = [
    ("resultParameterId", "operandParameterId"),
    ("resultVectorId", "operandVectorId"),
    ("resultMatrixId", "operandMatrixId"),
    ("resultTensorId", "operandTensorId"),
];

/// Fields of `TransformationOperand` that point at an operand, with the operand they make.
type MakeOperand = fn(String) -> Operand;

const OPERAND_FIELDS: [(&str, MakeOperand); 6] = [
    ("operandTransformationId", Operand::Transformation),
    ("operandParameterId", Operand::Parameter),
    ("operandVectorId", Operand::Vector),
    ("operandMatrixId", Operand::Matrix),
    ("operandTensorId", Operand::Tensor),
    ("operandEnumId", Operand::Enum),
];

/// The tuples of a tuple set, each as the 0-based positions of its members in their sets.
pub type Tuples = Arc<Vec<Vec<usize>>>;

pub struct ModelView<'a> {
    pub ir: &'a MathIr,
    pub model_id: String,
    pub def_id: String,
    pub method: Option<String>,
    /// The records of this model where the text has several definitions or models; none where every record is of it, as
    /// in a closure (Language.md 11.5).
    scope: Option<MathIr>,
    symbols: BTreeMap<String, Symbol>,
    /// The first symbol of each record.
    by_record: HashMap<String, String>,
    operands: HashMap<String, Vec<OperandRef>>,
    /// The variables of each function, by the transformation that is its rule (Language.md 8.4): no operands of it.
    variables: HashMap<String, Vec<OperandRef>>,
    /// The transformation that computes a record, by the operand field that reads it (`operandVectorId`, …) and id.
    results: HashMap<(&'static str, String), String>,
    /// The vectors and matrices with a component that has an imaginary part (Language.md 8.4).
    complex: HashSet<String>,
    /// The caller's values by symbol.
    inputs: HashMap<String, TensorData>,
    /// The caller's set members by symbol.
    sets: HashMap<String, Vec<String>>,
    /// The caller's tuples by symbol of the tuple set.
    tuples: HashMap<String, Vec<Vec<String>>>,
    /// The tuples of each tuple set as positions in its sets, read once.
    positions: Mutex<HashMap<String, Tuples>>,
    /// The seed's defaults by `parameterDefId`.
    defaults: HashMap<String, f64>,
    /// The seed's `defaultEnumId` of each choice setting by `parameterDefId`.
    choices: HashMap<String, String>,
    /// The record that draws from each seed and stream.
    draws: Mutex<BTreeMap<(u64, u64), String>>,
    /// The condition of each system that was solved.
    conditions: Mutex<BTreeMap<String, f64>>,
    /// The most Taylor coefficients of a value in a derivation.
    pub(crate) derivative_coefficients: usize,
}

fn records<'a>(ir: &'a MathIr, entity: &str) -> impl Iterator<Item = (&'a String, &'a Attrs)> + 'a {
    ir.entities.get(entity).into_iter().flat_map(|m| m.iter())
}

/// A `Tensor` that is a tuple set (Language.md 8.10).
fn is_tuple_set(attrs: &Attrs) -> bool {
    attrs.get("purposeEnumId").map(String::as_str) == Some("TpTupleSet")
}

/// `a`, or `(a, b)` for the names of a tuple.
fn names_text(names: &[String]) -> String {
    match names {
        [one] => one.clone(),
        _ => format!("({})", names.join(", ")),
    }
}

fn num(attrs: &Attrs, field: &str) -> Option<f64> {
    attrs.get(field).and_then(|v| v.parse().ok())
}

impl<'a> ModelView<'a> {
    /// The view of model `model_id` (the IR's model when `None`).
    pub fn new(ir: &'a MathIr, model_id: Option<&str>) -> Result<Self, MathError> {
        let models: Vec<&String> = records(ir, "moqui.math.MathModel").map(|(id, _)| id).collect();
        let model_id = match model_id {
            Some(m) => m.to_string(),
            None if models.len() == 1 => models[0].clone(),
            None if models.is_empty() => return Err(MathError::new("the text defines no model")),
            None => {
                return Err(MathError::new(text!(
                    "the text defines more than one model (${models}): name the one to run with modelName",
                    models = models.iter().map(|m| m.as_str()).collect::<Vec<_>>().join(", ")
                )));
            }
        };
        let model = ir
            .entities
            .get("moqui.math.MathModel")
            .and_then(|m| m.get(&model_id))
            .ok_or_else(|| MathError::new(text!("model ${model} not found", model = model_id)))?;
        let def_id = model.get("mathModelDefId").cloned().unwrap_or_default();
        let method = model.get("solvingMethodEnumId").cloned();

        let mut operands: HashMap<String, Vec<OperandRef>> = HashMap::new();
        let mut variables: HashMap<String, Vec<OperandRef>> = HashMap::new();
        for (_, a) in records(ir, "moqui.math.TransformationOperand") {
            let Some(tid) = a.get("transformationId") else { continue };
            let Some(operand) = OPERAND_FIELDS
                .iter()
                .find_map(|(f, make)| a.get(*f).map(|v| make(v.clone())))
            else {
                continue;
            };
            let of_function = a.get("operandTypeEnumId").map(String::as_str) == Some("TotFormalVariable");
            let list = if of_function { &mut variables } else { &mut operands };
            list.entry(tid.clone()).or_default().push(OperandRef {
                index: a.get("operandIndex").and_then(|v| v.parse().ok()).unwrap_or(0),
                role: a.get("operandTypeEnumId").cloned().unwrap_or_default(),
                operand,
            });
        }
        for list in operands.values_mut().chain(variables.values_mut()) {
            list.sort_by_key(|o| o.index);
        }
        let mut results = HashMap::new();
        for (tid, a) in records(ir, "moqui.math.Transformation") {
            for (result, operand) in RESULT_FIELDS {
                if let Some(r) = a.get(result) {
                    results.insert((operand, r.clone()), tid.clone());
                }
            }
        }

        let mut complex = HashSet::new();
        for (entity, field) in [
            ("moqui.math.VectorComponent", "vectorId"),
            ("moqui.math.MatrixComponent", "matrixId"),
        ] {
            let parts = records(ir, entity).filter(|(_, c)| num(c, "imaginaryValue").is_some_and(|v| v != 0.0));
            complex.extend(parts.filter_map(|(_, c)| c.get(field).cloned()));
        }
        let scope = if models.len() > 1
            || records(ir, "moqui.math.MathModelDef").count() > 1
            // a function the model reads brings the records it was made with, whose symbols are not the model's
            || records(ir, "moqui.math.MathModelData").any(|(_, a)| a.contains_key("approximatedFunctionId"))
            // and a coordinate system its origin, base vectors and metric
            || records(ir, "moqui.math.CoordinateSystem")
                .any(|(_, a)| a.get("coordinateSystemTypeEnumId").map(String::as_str) != Some("CstIndexed"))
        {
            math_ir::closure::owned_closure(&model_id, ir).map_err(MathError::new)?
        } else {
            None
        };
        let mut view = Self {
            scope,
            ir,
            model_id,
            def_id,
            method,
            symbols: BTreeMap::new(),
            by_record: HashMap::new(),
            operands,
            variables,
            results,
            complex,
            inputs: HashMap::new(),
            sets: HashMap::new(),
            tuples: HashMap::new(),
            positions: Mutex::default(),
            defaults: HashMap::new(),
            derivative_coefficients: crate::jet::MAX_COEFFICIENTS,
            choices: HashMap::new(),
            draws: Mutex::default(),
            conditions: Mutex::default(),
        };
        view.collect_symbols();
        // the indexing systems of the model's arrays, checked once (Language.md 8.3, E045)
        for entity in ["moqui.math.Vector", "moqui.math.Matrix", "moqui.math.Tensor"] {
            for (id, a) in records(ir, entity) {
                if a.contains_key("coordinateSystemId") && view.owns(entity, id) {
                    crate::indexing::axes(ir, entity, id)?;
                }
            }
        }
        Ok(view)
    }

    /// The record each axis of a tensor is over: the group of a set (or the set, before it has members), or a tuple
    /// set; `None` for an axis of a fixed size or a scalar. From the tensor's indexing system (Language.md 8.3); a
    /// tensor without one has no axis over a set.
    pub fn axis_refs(&self, id: &str) -> Vec<Option<String>> {
        use crate::indexing::Domain;
        if let Ok(Some(domains)) = crate::indexing::axes(self.ir, "moqui.math.Tensor", id) {
            return domains
                .into_iter()
                .map(|d| match d {
                    Domain::Set { type_id, group } => group.or(type_id),
                    Domain::Tuples(t) => Some(t),
                    _ => None,
                })
                .collect();
        }
        // without an indexing system no axis is over a set (8.3)
        let rank = records(self.ir, "moqui.math.TensorAxis")
            .filter(|(_, x)| x.get("tensorId").map(String::as_str) == Some(id))
            .count();
        vec![None; rank]
    }

    /// Whether the record is of the definition or the model: reached from them by its links, whatever its id.
    pub fn owns_record(&self, entity: &str, id: &str) -> bool {
        self.owns(entity, id)
    }

    fn owns(&self, entity: &str, id: &str) -> bool {
        self.scope
            .as_ref()
            .is_none_or(|s| s.entities.get(entity).is_some_and(|m| m.contains_key(id)))
    }

    fn collect_symbols(&mut self) {
        let unknowns = self.unknown_names();
        let add = |symbols: &mut BTreeMap<String, Symbol>, name: &str, kind, record: &str, entity: &str| {
            symbols.entry(name.to_string()).or_insert(Symbol {
                name: name.to_string(),
                kind,
                record: record.to_string(),
                entity: entity.to_string(),
            });
        };
        let mut symbols = BTreeMap::new();
        // what a transformation computes: a number by its record, an array by its record and symbol
        let mut numbers: HashSet<&String> = HashSet::new();
        let mut arrays: HashSet<(Option<&String>, &String)> = HashSet::new();
        for (_, t) in records(self.ir, "moqui.math.Transformation") {
            numbers.extend(t.get("resultParameterId"));
            let results = ["resultVectorId", "resultMatrixId", "resultTensorId"]
                .iter()
                .filter_map(|f| t.get(*f));
            arrays.extend(results.map(|r| (t.get("symbol"), r)));
        }
        for (id, a) in records(self.ir, "moqui.math.Parameter") {
            let Some(alias) = a.get("parameterAlias") else { continue };
            if !self.owns("moqui.math.Parameter", id) || a.contains_key("mathModelId") {
                continue;
            }
            let computed = numbers.contains(id);
            let kind = if unknowns.contains(alias) {
                SymbolKind::Unknown
            } else if computed {
                SymbolKind::Computed
            } else {
                SymbolKind::Scalar
            };
            add(&mut symbols, alias, kind, id, "moqui.math.Parameter");
        }
        // the space of each set in the model has the set's symbol: it is the model's, not a vector of the definition
        let spaces = self.linked("MmdpIndexSet", "vectorId");
        for entity in ["moqui.math.Vector", "moqui.math.Matrix", "moqui.math.Tensor"] {
            for (id, a) in records(self.ir, entity) {
                let Some(sym) = a.get("symbol") else { continue };
                let of_model = ["parentVectorId", "parentMatrixId", "parentTensorId"]
                    .iter()
                    .any(|f| a.contains_key(*f));
                if !self.owns(entity, id) || of_model || (entity == "moqui.math.Vector" && spaces.contains(id)) {
                    continue;
                }
                let computed = arrays.contains(&(Some(sym), id));
                let kind = if unknowns.contains(sym) {
                    SymbolKind::Unknown
                } else if computed {
                    SymbolKind::Computed
                } else if is_tuple_set(a) {
                    SymbolKind::Tuples
                } else {
                    SymbolKind::Array
                };
                add(&mut symbols, sym, kind, id, entity);
            }
        }
        for (id, a) in records(self.ir, "moqui.basic.EnumerationType") {
            if let (Some(sym), true) = (a.get("description"), self.owns("moqui.basic.EnumerationType", id)) {
                add(&mut symbols, sym, SymbolKind::Set, id, "moqui.basic.EnumerationType");
            }
        }
        for (id, a) in records(self.ir, "moqui.math.Transformation") {
            if let (Some(sym), None, true) = (
                a.get("symbol"),
                a.get("purposeEnumId"),
                self.owns("moqui.math.Transformation", id),
            ) {
                add(&mut symbols, sym, SymbolKind::Computed, id, "moqui.math.Transformation");
            }
        }
        self.by_record.clear();
        for s in symbols.values() {
            self.by_record.entry(s.record.clone()).or_insert_with(|| s.name.clone());
        }
        self.symbols = symbols;
    }

    /// The `MathModelData` of the model, in `sequenceNum` order.
    pub fn model_data(&self) -> Vec<&'a Attrs> {
        let mut out: Vec<&Attrs> = records(self.ir, "moqui.math.MathModelData")
            .filter(|(_, a)| {
                !a.contains_key("generatedByRunId")
                    && (a.get("mathModelId") == Some(&self.model_id) || a.get("mathModelDefId") == Some(&self.def_id))
            })
            .map(|(_, a)| a)
            .collect();
        out.sort_by_key(|a| a.get("sequenceNum").and_then(|s| s.parse::<i64>().ok()).unwrap_or(0));
        out
    }

    /// The ids linked by the model's `MathModelData` with this purpose, in order.
    pub fn linked(&self, purpose: &str, field: &str) -> Vec<String> {
        self.model_data()
            .into_iter()
            .filter(|a| a.get("purposeEnumId").map(String::as_str) == Some(purpose))
            .filter_map(|a| a.get(field).cloned())
            .collect()
    }

    /// The transformations the model links with no purpose and the ones linked as equations (`TpEquation`).
    pub fn linked_transformations(&self) -> Vec<String> {
        self.model_data()
            .into_iter()
            .filter(|a| a.get("dataTypeEnumId").map(String::as_str) == Some("MmdtTransformation"))
            .filter_map(|a| a.get("transformationId").cloned())
            .collect()
    }

    fn unknown_names(&self) -> HashSet<String> {
        let mut out = HashSet::new();
        for v in self.linked("MmdpDecisionVars", "vectorId") {
            for (_, c) in records(self.ir, "moqui.math.VectorComponent") {
                if c.get("vectorId") == Some(&v)
                    && let Some(s) = c.get("symbolicValue")
                {
                    out.insert(s.clone());
                }
            }
        }
        out
    }

    /// `solved by <Engine>` (Language.md 8.6): the engine named as the method runs its default solver, `default`.
    pub fn engine_as_method(&mut self, engine: &str, default: &str) {
        if self.method.as_deref() == Some(engine) {
            self.method = Some(default.to_string());
        }
    }

    pub fn set_defaults(&mut self, defaults: HashMap<String, f64>) {
        self.defaults = defaults;
    }

    /// Notes that `id` draws from a seed and a stream: another record that already does, if any.
    pub fn draws_from(&self, seed: u64, stream: u64, id: &str) -> Option<String> {
        let mut draws = self.draws.lock().unwrap_or_else(|e| e.into_inner());
        let first = draws.entry((seed, stream)).or_insert_with(|| id.to_string());
        (first != id).then(|| first.clone())
    }

    /// The message of a run that drew random numbers: what drew them, and from which seeds and streams.
    #[cfg(feature = "probability")]
    pub fn draws_note(&self) -> Option<String> {
        const SHOWN: usize = 20;
        let draws = self.draws.lock().unwrap_or_else(|e| e.into_inner());
        let shown: Vec<String> = draws
            .iter()
            .take(SHOWN)
            .map(|((seed, stream), id)| format!("{id} seed {seed} stream {stream}"))
            .collect();
        let more = match draws.len().saturating_sub(SHOWN) {
            0 => String::new(),
            n => format!(", and {n} more"),
        };
        (!shown.is_empty()).then(|| {
            format!(
                "random numbers: {}; {}{more}",
                crate::probability::GENERATOR,
                shown.join(", ")
            )
        })
    }

    #[cfg(not(feature = "probability"))]
    pub fn draws_note(&self) -> Option<String> {
        None
    }

    /// The condition of a system that was solved, the greatest of those of `id`.
    pub fn note_condition(&self, id: &str, condition: f64) {
        let mut all = self.conditions.lock().unwrap_or_else(|e| e.into_inner());
        let known = all.entry(id.to_string()).or_insert(condition);
        *known = known.max(condition);
    }

    /// The message of a run that solved systems whose solution the rounding can change much (Language.md 8.4).
    pub fn conditions_note(&self) -> Option<String> {
        const MANY: f64 = 1e10;
        let all = self.conditions.lock().unwrap_or_else(|e| e.into_inner());
        let shown: Vec<String> = all
            .iter()
            .filter(|(_, k)| **k > MANY)
            .map(|(id, k)| format!("{id} has the condition {k:.0e}"))
            .collect();
        (!shown.is_empty()).then(|| {
            format!(
                "ill-conditioned systems: {}; the relative error of a solution can be about 1e-16 times that",
                shown.join(", ")
            )
        })
    }

    /// The model's explicit numeric setting for `parameter_def` (`with`), ignoring seed defaults.
    pub fn model_number_of(&self, parameter_def: &str) -> Option<f64> {
        records(self.ir, "moqui.math.Parameter")
            .find(|(_, p)| {
                p.get("mathModelId") == Some(&self.model_id)
                    && p.get("parameterDefId").map(String::as_str) == Some(parameter_def)
                    && !p.contains_key("parameterAlias")
            })
            .and_then(|(_, p)| num(p, "numericValue"))
    }

    /// The model's engine setting of a `ParameterDef` (`with`, Language.md 8.6), else the seed's default (ADR 0007).
    pub fn default_of(&self, parameter_def: &str) -> Option<f64> {
        self.model_number_of(parameter_def)
            .or_else(|| self.defaults.get(parameter_def).copied())
    }

    /// Resolves a shared `Engine*` numeric setting with an optional historical `LibTorch*` alias:
    /// model overrides win over seed defaults; setting both primary and alias on the same model is `E022`.
    pub fn default_of_alias(&self, primary: &str, alias: Option<&str>) -> Result<Option<f64>, MathError> {
        let p_val = self.model_number_of(primary);
        let a_val = alias.and_then(|a| self.model_number_of(a));
        if let (Some(_), Some(_), Some(a)) = (p_val, a_val, alias) {
            return Err(MathError::coded_free(
                "E022",
                text!(
                    "`${name}` and its alias `${alias}` cannot both be set on the same model",
                    name = primary,
                    alias = a
                ),
            ));
        }
        Ok(p_val
            .or(a_val)
            .or_else(|| self.defaults.get(primary).copied())
            .or_else(|| alias.and_then(|a| self.defaults.get(a).copied())))
    }

    /// The record of the independent variable, `let t ∈ [t₀, t₁]`, and its interval.
    pub fn time_interval(&self) -> Result<(String, f64, f64), MathError> {
        let view = self;
        let t = view.symbol("t").ok_or_else(|| {
            MathError::at(
                "the independent variable is missing: declare `let t ∈ [t₀, t₁]`",
                &view.def_id,
            )
        })?;
        let def = view
            .parameter_def(&t.record)
            .and_then(|d| view.record("moqui.math.ParameterDef", d));
        let bound = |f: &str| def.and_then(|a| a.get(f)).and_then(|v| v.parse::<f64>().ok());
        let (Some(t0), Some(t1)) = (bound("minValue"), bound("maxValue")) else {
            return Err(MathError::at(
                "the interval of `t` is not closed: declare `let t ∈ [t₀, t₁]`",
                &t.record,
            ));
        };
        if t1 <= t0 {
            return Err(MathError::at(
                text!("the interval of `t` is empty: [${from}, ${to}]", from = t0, to = t1),
                &t.record,
            ));
        }
        Ok((t.record.clone(), t0, t1))
    }

    /// What the request of a run gives beside the records: the seed's defaults and choices, and the server's limits.
    pub fn set_request(&mut self, request: &crate::PlanRequest) {
        self.set_defaults(request.defaults.clone());
        self.choices = request.choices.clone();
        if let Some(n) = request.derivative_coefficients {
            self.derivative_coefficients = n;
        }
    }

    /// The model's explicit choice for `parameter_def` (`with`), ignoring seed defaults.
    pub fn model_choice_of(&self, parameter_def: &str) -> Option<String> {
        records(self.ir, "moqui.math.Parameter")
            .find(|(_, p)| {
                p.get("mathModelId") == Some(&self.model_id)
                    && p.get("parameterDefId").map(String::as_str) == Some(parameter_def)
                    && !p.contains_key("parameterAlias")
            })
            .and_then(|(_, p)| p.get("parameterEnumId").cloned())
    }

    /// The model's choice for a `PtEnumeration` setting (`with ArgminLineSearch = HagerZhang`, Language.md 8.6), an
    /// `enumId`, else the seed's `defaultEnumId`.
    pub fn choice_of(&self, parameter_def: &str) -> Option<String> {
        self.model_choice_of(parameter_def)
            .or_else(|| self.choices.get(parameter_def).cloned())
    }

    /// Resolves a shared `Engine*` choice setting with an optional historical `LibTorch*` alias:
    /// model overrides win over seed defaults; setting both primary and alias on the same model is `E022`.
    pub fn choice_of_alias(&self, primary: &str, alias: Option<&str>) -> Result<Option<String>, MathError> {
        let p_val = self.model_choice_of(primary);
        let a_val = alias.and_then(|a| self.model_choice_of(a));
        if let (Some(_), Some(_), Some(a)) = (&p_val, &a_val, alias) {
            return Err(MathError::coded_free(
                "E022",
                text!(
                    "`${name}` and its alias `${alias}` cannot both be set on the same model",
                    name = primary,
                    alias = a
                ),
            ));
        }
        Ok(p_val
            .or(a_val)
            .or_else(|| self.choices.get(primary).cloned())
            .or_else(|| alias.and_then(|a| self.choices.get(a).cloned())))
    }

    /// Whether the model's solving method is classified as a training method (`optionValue="training"` in the seed
    /// catalog, or linked `MmdpTrainingData` in the IR), without comparing hardcoded provider method IDs.
    pub fn is_training(&self) -> bool {
        if !self.linked("MmdpTrainingData", "indexEnumTypeId").is_empty() {
            return true;
        }
        let Some(m) = self.method.as_deref() else {
            return false;
        };
        if self
            .choices
            .get(&format!("method.optionValue.{m}"))
            .is_some_and(|v| v == "training")
        {
            return true;
        }
        self.record("moqui.basic.Enumeration", m)
            .and_then(|r| r.get("optionValue"))
            .is_some_and(|v| v == "training")
    }

    pub fn symbols(&self) -> impl Iterator<Item = &Symbol> {
        self.symbols.values()
    }

    pub fn symbol(&self, name: &str) -> Option<&Symbol> {
        self.symbols.get(name)
    }

    /// The symbol a record declares, if any.
    pub fn symbol_of_record(&self, record: &str) -> Option<&Symbol> {
        self.by_record.get(record).and_then(|name| self.symbols.get(name))
    }

    /// Takes the caller's inputs: each must name a declared symbol that is given, not computed or found. Sets
    /// first, so that data given by member name (`keyed`) are ordered by their members (Language.md 3.4–3.5).
    /// The inputs as the symbols they are given to declare them (Language.md 3.4): the names of a set are names,
    /// whatever their characters (`001` is not `1`), and a list of names that read as numbers, given to an array, is
    /// its numbers. Members given as numbers (`V: [1, 2, 3]`, `E: [[1, 2], [2, 3]]`) are names written as the numbers
    /// are; past 2⁵³ a number is not exact, and is refused.
    pub fn settle_inputs(&self, inputs: &mut Inputs) -> Result<(), MathError> {
        let kind = |name: &str| self.symbols.get(name).map(|s| s.kind);
        let numbers = |row: &[String]| {
            row.iter()
                .map(|m| m.trim().parse::<f64>().ok())
                .collect::<Option<Vec<f64>>>()
        };
        let names: Vec<String> = inputs.sets.keys().cloned().collect();
        for name in names {
            if matches!(kind(&name), Some(k) if k != SymbolKind::Set)
                && let Some(data) = numbers(&inputs.sets[&name])
            {
                inputs.sets.remove(&name);
                let t = TensorData::new(vec![data.len()], data).map_err(MathError::new)?;
                inputs.tensors.insert(name, t);
            }
        }
        let names: Vec<String> = inputs.tuples.keys().cloned().collect();
        for name in names {
            let rows = &inputs.tuples[&name];
            let width = rows.first().map_or(0, Vec::len);
            if matches!(kind(&name), Some(k) if k != SymbolKind::Tuples)
                && rows.iter().all(|r| r.len() == width)
                && let Some(data) = rows.iter().map(|r| numbers(r)).collect::<Option<Vec<_>>>()
            {
                let count = rows.len();
                inputs.tuples.remove(&name);
                let t = TensorData::new(vec![count, width], data.concat()).map_err(MathError::new)?;
                inputs.tensors.insert(name, t);
            }
        }
        let names: Vec<String> = inputs.tensors.keys().cloned().collect();
        for name in names {
            let v = &inputs.tensors[&name];
            let record = || self.symbols[&name].record.clone();
            match (kind(&name), v.shape.as_slice()) {
                (Some(SymbolKind::Set), [n]) if *n > 0 => {
                    let members = member_names(&v.data).map_err(|m| MathError::coded("E006", m, &record()))?;
                    inputs.tensors.remove(&name);
                    inputs.sets.insert(name, members);
                }
                (Some(SymbolKind::Tuples), [n, width]) if n * width > 0 => {
                    let rows = v
                        .data
                        .chunks(*width)
                        .map(member_names)
                        .collect::<Result<Vec<_>, Text>>();
                    let rows = rows.map_err(|m| MathError::coded("E006", m, &record()))?;
                    inputs.tensors.remove(&name);
                    inputs.tuples.insert(name, rows);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Every array of the model, its sets bound, within `max_bytes` of f64 numbers before anything is computed
    /// (AuditPlan.md R041, Language.md 9): a table of n³ numbers is refused by its size, not by the memory it would
    /// exhaust. Only what the run computes counts: the given arrays and the results under `outputs` (all the model's
    /// outputs when empty), so a large result nobody asked for does not stop a small one. An array whose shape is not
    /// known yet is left to the engine.
    pub fn check_sizes(&self, max_bytes: usize, outputs: &[String]) -> Result<(), MathError> {
        let outputs = if outputs.is_empty() { crate::default_outputs(self) } else { outputs.to_vec() };
        let roots: Vec<String> = outputs
            .iter()
            .filter_map(|o| self.symbols.get(o))
            .filter(|s| s.kind == SymbolKind::Computed)
            .map(|s| s.record.clone())
            .collect();
        // a cycle or a missing record is the engine's to report, with its own code
        let Ok(needed) = self.topological(&roots) else { return Ok(()) };
        let needed: HashSet<String> = needed.into_iter().collect();
        for sym in self.symbols.values() {
            // a given array is its own record; a computed one has its shape on the record of its result
            let (entity, record) = match sym.kind {
                SymbolKind::Array => (sym.entity.clone(), sym.record.clone()),
                // an array computed by a transformation: its own record (the symbol of the result) is checked when
                // the run computes it, whatever its id and the transformation's
                SymbolKind::Computed if sym.entity != "moqui.math.Transformation" => {
                    match self.computed_by(&sym.entity, &sym.record) {
                        Some(t) if needed.contains(&t) => (sym.entity.clone(), sym.record.clone()),
                        _ => continue,
                    }
                }
                SymbolKind::Computed if needed.contains(&sym.record) => {
                    let Some(t) = self.record("moqui.math.Transformation", &sym.record) else { continue };
                    let Some((entity, id)) = [
                        ("moqui.math.Tensor", "resultTensorId"),
                        ("moqui.math.Matrix", "resultMatrixId"),
                        ("moqui.math.Vector", "resultVectorId"),
                    ]
                    .iter()
                    .find_map(|(entity, field)| t.get(*field).map(|id| (entity.to_string(), id.clone()))) else {
                        continue;
                    };
                    (entity, id)
                }
                _ => continue,
            };
            let Ok(shape) = self.shape(&entity, &record) else {
                continue;
            };
            let bytes = shape.iter().try_fold(8usize, |n, d| n.checked_mul(*d));
            if bytes.is_none_or(|b| b > max_bytes) {
                return Err(MathError::coded(
                    "E013",
                    text!(
                        "${name} of shape ${shape} would hold ${bytes} bytes, beyond max-tensor-bytes ${limit}: nothing was computed",
                        name = &sym.name,
                        shape = format!("{shape:?}"),
                        bytes = bytes.map_or_else(|| "more than 2⁶⁴".to_string(), |b| b.to_string()),
                        limit = max_bytes
                    ),
                    &sym.record,
                ));
            }
        }
        Ok(())
    }

    pub fn bind_inputs(&mut self, inputs: &Inputs) -> Result<(), MathError> {
        self.positions = Mutex::default();
        let mut inputs = inputs.clone();
        self.settle_inputs(&mut inputs)?;
        let (sets, tuples) = (inputs.sets.clone(), inputs.tuples.clone());
        for (name, members) in &sets {
            let sym = self.symbols.get(name).ok_or_else(|| self.undeclared(name))?;
            if sym.kind != SymbolKind::Set {
                return Err(MathError::at(text!("symbol `${name}` is not a set", name), &sym.record));
            }
            // no members is the empty set, a binding (Language.md 8.18, B0.1); nothing given is E001
            let mut seen = HashSet::new();
            for m in members {
                // a name is what a member is (Language.md 8.10): the empty string names nothing
                if m.trim().is_empty() {
                    return Err(MathError::coded("E006", text!("${set}: a member without a name", set = name), &sym.record));
                }
                if !seen.insert(m) {
                    return Err(MathError::coded(
                        "E006",
                        text!("${set}: ${member} repeated", set = name, member = m),
                        &sym.record,
                    ));
                }
            }
            self.sets.insert(name.clone(), members.clone());
        }
        for (name, tuples) in &tuples {
            let sym = self.symbols.get(name).ok_or_else(|| self.undeclared(name))?;
            if sym.kind != SymbolKind::Tuples {
                return Err(MathError::at(
                    text!("symbol `${name}` is not a tuple set", name),
                    &sym.record,
                ));
            }
            let record = sym.record.clone();
            self.tuples.insert(name.clone(), tuples.clone());
            self.tuple_positions(&record)?;
        }
        for (name, value) in inputs
            .tensors
            .iter()
            .filter(|(n, _)| !sets.contains_key(*n) && !tuples.contains_key(*n))
        {
            // `J: []` from JSON is an empty list, read as numbers: for a set it is the empty set (B0.1); a tuple set
            // without tuples is not taken yet (8.10)
            if value.numel() == 0
                && let Some(sym) = self.symbols.get(name)
                && matches!(sym.kind, SymbolKind::Set | SymbolKind::Tuples)
            {
                if sym.kind == SymbolKind::Set {
                    self.sets.insert(name.clone(), Vec::new());
                    continue;
                }
                return Err(MathError::coded(
                    "E002",
                    text!("set ${set} is empty", set = name),
                    &sym.record,
                ));
            }
            let sym = self.input_symbol(name)?;
            let (entity, record) = (&self.symbols[&sym].entity, &self.symbols[&sym].record);
            let mut value = value.clone();
            if entity == "moqui.math.Tensor" && self.is_complex(entity, record) {
                value.imaginary.get_or_insert_with(|| vec![0.0; value.data.len()]);
            } else if value.imaginary.is_some() {
                return Err(MathError::coded(
                    "E021",
                    text!(
                        "${symbol} is given complex numbers, and it is of real ones",
                        symbol = name
                    ),
                    record,
                ));
            }
            self.inputs.insert(sym, value);
        }
        for (name, entries) in &inputs.keyed {
            let sym = self.input_symbol(name)?;
            let mut value = self.keyed_value(&sym, entries)?;
            if self.is_complex(&self.symbols[&sym].entity, &self.symbols[&sym].record) {
                value.imaginary = Some(vec![0.0; value.data.len()]);
            }
            self.inputs.insert(sym, value);
        }
        Ok(())
    }

    /// The inputs of a run on model `model_id`, checked against its sets, with the data given by member name as arrays in
    /// the order of the members: what an engine in another process takes.
    pub fn resolved_inputs(ir: &MathIr, model_id: Option<&str>, inputs: &Inputs) -> Result<Inputs, MathError> {
        let mut view = ModelView::new(ir, model_id)?;
        view.bind_inputs(inputs)?;
        Ok(Inputs {
            tensors: view.inputs,
            sets: view.sets,
            tuples: view.tuples,
            keyed: HashMap::new(),
        })
    }

    fn undeclared(&self, name: &str) -> MathError {
        MathError::at(
            text!(
                "symbol `${name}` not declared in ${definition}",
                name,
                definition = &self.def_id
            ),
            &self.def_id,
        )
    }

    /// The symbol an input names: declared, and given rather than computed, found or a set.
    fn input_symbol(&self, name: &str) -> Result<String, MathError> {
        let sym = self.symbols.get(name).ok_or_else(|| self.undeclared(name))?;
        match sym.kind {
            SymbolKind::Computed | SymbolKind::Unknown => Err(MathError::at(
                text!("symbol `${name}` is computed by the model, it is not an input", name),
                &sym.record,
            )),
            SymbolKind::Set => Err(MathError::at(
                text!("symbol `${name}` is a set: give its members as a list of names", name),
                &sym.record,
            )),
            SymbolKind::Tuples => Err(MathError::at(
                text!(
                    "symbol `${name}` is a tuple set: give its tuples as a list of lists of names",
                    name
                ),
                &sym.record,
            )),
            _ => Ok(name.to_string()),
        }
    }

    /// Data given by member name, ordered by the members of the sets of the array's axes (E004 when the names
    /// are not the members).
    fn keyed_value(&self, name: &str, entries: &[(Vec<String>, f64)]) -> Result<TensorData, MathError> {
        let sym = &self.symbols[name];
        let sets = self.axis_sets(&sym.record);
        if sets.is_empty() || sets.iter().any(Option::is_none) {
            return Err(MathError::at(
                text!("`${name}`: a map by member name is only for data indexed by sets", name),
                &sym.record,
            ));
        }
        let sets: Vec<String> = sets.into_iter().flatten().collect();
        // the names of each position of an axis: one for a set, one per set of the tuple for a tuple set
        let members: Vec<Vec<Vec<String>>> = sets.iter().map(|s| self.axis_names(s)).collect::<Result<_, _>>()?;
        let levels: Vec<usize> = members.iter().map(|m| m.first().map_or(1, Vec::len)).collect();
        let shape: Vec<usize> = members.iter().map(Vec::len).collect();
        let mut data = vec![f64::NAN; shape.iter().product()];
        let mut problems: Vec<crate::Text> = Vec::new();
        for (path, v) in entries {
            if path.len() != levels.iter().sum::<usize>() {
                return Err(MathError::at(
                    text!(
                        "`${name}`: ${levels} levels of names, the sets are ${sets}",
                        name,
                        levels = path.len(),
                        sets = levels.iter().sum::<usize>()
                    ),
                    &sym.record,
                ));
            }
            let mut li = 0usize;
            let mut ok = true;
            let mut rest = path.as_slice();
            for (k, n) in levels.iter().enumerate() {
                let (m, after) = rest.split_at(*n);
                rest = after;
                match members[k].iter().position(|x| x == m) {
                    Some(i) => li = li * shape[k] + i,
                    None => {
                        let p = text!(
                            "${member} is not a member of ${set}",
                            member = names_text(m),
                            set = self.set_name(&sets[k])
                        );
                        if !problems.contains(&p) {
                            problems.push(p);
                        }
                        ok = false;
                    }
                }
            }
            if ok {
                data[li] = *v;
            }
        }
        let mut missing: Vec<crate::Text> = Vec::new();
        for (li, x) in data.iter().enumerate() {
            if x.is_nan() {
                let mut rest = li;
                let mut path = vec![String::new(); shape.len()];
                for k in (0..shape.len()).rev() {
                    path[k] = members[k][rest % shape[k]].join(",");
                    rest /= shape[k];
                }
                missing.push(text!("${member} is missing", member = path.join(",")));
            }
        }
        if !missing.is_empty() || !problems.is_empty() {
            missing.extend(problems);
            return Err(MathError::coded(
                "E004",
                text!("${name}: ${problems}", name).with_texts("problems", missing, "; "),
                &sym.record,
            ));
        }
        TensorData::new(shape, data).map_err(|e| MathError::at(e, &sym.record))
    }

    /// The set of each axis of an array record (its `EnumerationType`), `None` for an axis not indexed by a set.
    pub fn axis_sets(&self, id: &str) -> Vec<Option<String>> {
        self.axis_refs(id).into_iter().map(|r| r.map(|s| self.set_type(&s))).collect()
    }

    /// The set an axis points at: its `EnumerationType`, through the group when it is a model's group (S3).
    pub fn set_type(&self, id: &str) -> String {
        if let Some(a) = self.record("moqui.math.Tensor", id).filter(|a| is_tuple_set(a)) {
            return a.get("parentTensorId").cloned().unwrap_or_else(|| id.to_string());
        }
        match self.record("moqui.basic.Enumeration", id) {
            Some(a) if a.get("enumTypeId").map(String::as_str) == Some("EnumGroup") => {
                a.get("relatedEnumTypeId").cloned().unwrap_or_else(|| id.to_string())
            }
            _ => id.to_string(),
        }
    }

    /// The symbol of a set, for messages.
    pub fn set_name(&self, id: &str) -> String {
        let t = self.set_type(id);
        self.symbol_of_record(&t).map(|s| s.name.clone()).unwrap_or(t)
    }

    pub(crate) fn no_members(&self, id: &str) -> MathError {
        let t = self.set_type(id);
        MathError::coded(
            "E001",
            text!(
                "set ${set} has no members: give them in the where or in the inputs",
                set = self.set_name(&t)
            ),
            &t,
        )
    }

    /// Whether an axis' set is a tuple set.
    pub fn is_tuples(&self, id: &str) -> bool {
        self.record("moqui.math.Tensor", id).is_some_and(is_tuple_set)
    }

    /// The names of each position of an axis over this set: one, or those of the tuple.
    fn axis_names(&self, id: &str) -> Result<Vec<Vec<String>>, MathError> {
        if !self.is_tuples(id) {
            let members = self.set_members(id).ok_or_else(|| self.no_members(id))?;
            return Ok(members.into_iter().map(|m| vec![m]).collect());
        }
        let id = self.set_type(id);
        let sets: Vec<Vec<String>> = self
            .tuple_over(&id)
            .iter()
            .map(|s| self.set_members(s).unwrap_or_default())
            .collect();
        let positions = self.tuple_positions(&id)?;
        Ok(positions
            .iter()
            .map(|t| t.iter().zip(&sets).map(|(i, s)| s[*i].clone()).collect())
            .collect())
    }

    /// The sets of a tuple set's components.
    fn tuple_over(&self, id: &str) -> Vec<String> {
        self.axis_sets(id).into_iter().flatten().collect()
    }

    /// The tuples of a tuple set, in order: the caller's, else the model's, else the definition's fixed ones, as the
    /// positions of their members in the sets of this run (Language.md 8.10).
    pub fn tuple_positions(&self, id: &str) -> Result<Tuples, MathError> {
        let id = self.set_type(id);
        if let Some(t) = self.positions.lock().ok().and_then(|p| p.get(&id).cloned()) {
            return Ok(t);
        }
        let name = self.set_name(&id);
        let tuples = match self.tuples.get(&name) {
            Some(t) => t.clone(),
            None => self.stored_tuples(&id).ok_or_else(|| self.no_members(&id))?,
        };
        if tuples.is_empty() {
            return Err(MathError::coded("E002", text!("set ${set} is empty", set = name), &id));
        }
        let over = self.tuple_over(&id);
        let mut sets: Vec<(Vec<String>, HashMap<String, usize>)> = Vec::new();
        for s in &over {
            let members = self.set_members(s).ok_or_else(|| self.no_members(s))?;
            let at = members.iter().enumerate().map(|(i, m)| (m.clone(), i)).collect();
            sets.push((members, at));
        }
        let mut out = Vec::with_capacity(tuples.len());
        let mut seen = HashSet::new();
        for t in &tuples {
            if t.len() != over.len() {
                return Err(MathError::coded(
                    "E003",
                    text!(
                        "${set}: ${tuple} has ${given} names, a tuple of ${set} has ${want}",
                        set = name,
                        tuple = names_text(t),
                        given = t.len(),
                        want = over.len()
                    ),
                    &id,
                ));
            }
            let mut at = Vec::with_capacity(t.len());
            for (k, m) in t.iter().enumerate() {
                at.push(*sets[k].1.get(m).ok_or_else(|| {
                    MathError::coded(
                        "E005",
                        text!(
                            "${tuples}: ${member} is not a member of ${set} (${members})",
                            tuples = name.clone(),
                            member = m,
                            set = self.set_name(&over[k]),
                            members = sets[k].0.join(", ")
                        ),
                        &id,
                    )
                })?);
            }
            if !seen.insert(at.clone()) {
                return Err(MathError::coded(
                    "E006",
                    text!("${set}: ${member} repeated", set = name, member = names_text(t)),
                    &id,
                ));
            }
            out.push(at);
        }
        let out: Tuples = Arc::new(out);
        if let Ok(mut p) = self.positions.lock() {
            p.insert(id, out.clone());
        }
        Ok(out)
    }

    /// The tuples of the records, as names: the model's copy, else the definition's.
    fn stored_tuples(&self, id: &str) -> Option<Vec<Vec<String>>> {
        let source = self
            .linked("MmdpIndexSet", "tensorId")
            .into_iter()
            .find(|t| t != id && self.set_type(t) == id)
            .unwrap_or_else(|| id.to_string());
        let mut elements: Vec<(i64, &String)> = records(self.ir, "moqui.math.TensorElement")
            .filter(|(_, a)| a.get("tensorId") == Some(&source))
            .map(|(e, a)| (num(a, "realValue").unwrap_or(0.0) as i64, e))
            .collect();
        if elements.is_empty() {
            return None;
        }
        elements.sort();
        // the sets as they were when the tuples were stored: a run's members can be others
        let sets: Vec<Vec<String>> = self
            .axis_refs(&source)
            .into_iter()
            .flatten()
            .map(|s| self.stored_members(&s).unwrap_or_default())
            .collect();
        let mut at: HashMap<&String, Vec<usize>> = HashMap::new();
        for (_, a) in records(self.ir, "moqui.math.TensorElementIndex") {
            if let (Some(e), Some(k), Some(i)) =
                (a.get("tensorElementId"), num(a, "axisIndex"), num(a, "dimensionValue"))
            {
                let t = at.entry(e).or_insert_with(|| vec![usize::MAX; sets.len()]);
                if let Some(slot) = t.get_mut(k as usize) {
                    *slot = i as usize;
                }
            }
        }
        Some(
            elements
                .iter()
                .map(|(_, e)| {
                    let t = at.get(e).cloned().unwrap_or_default();
                    t.iter()
                        .zip(&sets)
                        .map(|(i, s)| s.get(*i).cloned().unwrap_or_else(|| format!("#{i}")))
                        .collect()
                })
                .collect(),
        )
    }

    /// The members of a set (its `EnumerationType` or a model's group), in order: the caller's, else those of the
    /// model's group (MmdpIndexSet, S3), else the definition's fixed ones; `None` when nothing gives them.
    pub fn set_members(&self, id: &str) -> Option<Vec<String>> {
        if self.is_tuples(id) {
            return self
                .axis_names(id)
                .ok()
                .map(|t| t.iter().map(|n| names_text(n)).collect());
        }
        let type_id = self.set_type(id);
        if let Some(sym) = self.symbol_of_record(&type_id)
            && let Some(m) = self.sets.get(&sym.name)
        {
            return Some(m.clone());
        }
        self.stored_members(id)
    }

    /// The members of the records: the model's group, else the definition's fixed ones.
    fn stored_members(&self, id: &str) -> Option<Vec<String>> {
        let type_id = self.set_type(id);
        let code = |e: &str| {
            self.record("moqui.basic.Enumeration", e)
                .and_then(|a| a.get("enumCode"))
                .cloned()
                .unwrap_or_else(|| e.to_string())
        };
        for v in self.linked("MmdpIndexSet", "vectorId") {
            let Some(g) = self
                .record("moqui.math.Vector", &v)
                .and_then(|a| a.get("vectorSpaceEnumId"))
            else {
                continue;
            };
            if self.set_type(g) != type_id || g == &type_id {
                continue;
            }
            let mut members: Vec<(i64, String)> = records(self.ir, "moqui.basic.EnumGroupMember")
                .filter(|(_, a)| a.get("enumGroupEnumId") == Some(g))
                .map(|(_, a)| {
                    (
                        a.get("sequenceNum").and_then(|s| s.parse().ok()).unwrap_or(0),
                        code(a.get("enumId").map(String::as_str).unwrap_or_default()),
                    )
                })
                .collect();
            members.sort();
            return Some(members.into_iter().map(|(_, m)| m).collect());
        }
        // fixed in the definition: the members with their sequenceNum (a set without members has none)
        let mut members: Vec<(i64, String)> = records(self.ir, "moqui.basic.Enumeration")
            .filter(|(_, a)| a.get("enumTypeId").map(String::as_str) == Some(type_id.as_str()))
            .filter_map(|(id, a)| {
                Some((
                    a.get("sequenceNum")?.parse().ok()?,
                    a.get("enumCode").cloned().unwrap_or_else(|| id.clone()),
                ))
            })
            .collect();
        if members.is_empty() {
            // `let J = ∅`: a group of the set's type with no member is the set declared empty; no group is a set
            // whose members are still to come (Language.md 8.18, B0.1)
            let declared_empty = records(self.ir, "moqui.basic.Enumeration").any(|(g, a)| {
                a.get("enumTypeId").map(String::as_str) == Some("EnumGroup")
                    && a.get("relatedEnumTypeId") == Some(&type_id)
                    && !records(self.ir, "moqui.basic.EnumGroupMember").any(|(_, m)| m.get("enumGroupEnumId") == Some(g))
            });
            return declared_empty.then(Vec::new);
        }
        members.sort();
        Some(members.into_iter().map(|(_, m)| m).collect())
    }

    /// The position of member `enum_id` (an `Enumeration` of a set) among the set's members of this run (E005).
    pub fn member_index(&self, enum_id: &str, vector: &str) -> Result<usize, MathError> {
        let a = self
            .record("moqui.basic.Enumeration", enum_id)
            .ok_or_else(|| MathError::at(text!("member ${member} not found", member = enum_id), enum_id))?;
        let set = a.get("enumTypeId").cloned().unwrap_or_default();
        let code = a.get("enumCode").cloned().unwrap_or_else(|| enum_id.to_string());
        let members = self.set_members(&set).ok_or_else(|| self.no_members(&set))?;
        members.iter().position(|m| *m == code).ok_or_else(|| {
            let x = self
                .symbol_of_record(vector)
                .map(|s| s.name.clone())
                .unwrap_or_else(|| vector.to_string());
            MathError::coded(
                "E005",
                text!(
                    "${symbol}_{${member}}: ${member} is not a member of ${set} (${members})",
                    symbol = x,
                    member = code,
                    set = self.set_name(&set),
                    members = members.join(", ")
                ),
                enum_id,
            )
        })
    }

    /// E003: data of a size other than the members of their sets.
    fn size_mismatch(&self, id: &str, name: &str, given: &[usize], want: &[usize]) -> MathError {
        let sets = self.axis_sets(id);
        if let ([g], [w], [Some(set)]) = (given, want, sets.as_slice()) {
            let members = self.set_members(set).unwrap_or_default();
            if members.is_empty() {
                // the empty set (Language.md 8.18): no list of members to show
                return MathError::coded(
                    "E003",
                    text!("${name} has ${given} values but ${set} is empty", name, given = g, set = self.set_name(set)),
                    id,
                );
            }
            return MathError::coded(
                "E003",
                text!(
                    "${name} has ${given} values but ${set} has ${count} members (${members})",
                    name,
                    given = g,
                    set = self.set_name(set),
                    count = w,
                    members = members.join(", ")
                ),
                id,
            );
        }
        if sets.iter().any(Option::is_some) {
            let names: Vec<String> = sets
                .iter()
                .map(|s| s.as_ref().map_or_else(|| "·".into(), |s| self.set_name(s)))
                .collect();
            return MathError::coded(
                "E003",
                text!(
                    "${name} has shape ${given} but ${sets} wants ${want}",
                    name,
                    given = format!("{given:?}"),
                    sets = names.join("×"),
                    want = format!("{want:?}")
                ),
                id,
            );
        }
        MathError::at(
            text!(
                "`${name}`: expected shape ${want}, given ${given}",
                name,
                want = format!("{want:?}"),
                given = format!("{given:?}")
            ),
            id,
        )
    }

    pub fn transformation(&self, id: &str) -> Option<&'a Attrs> {
        self.ir
            .entities
            .get("moqui.math.Transformation")
            .and_then(|m| m.get(id))
    }

    pub fn record(&self, entity: &str, id: &str) -> Option<&'a Attrs> {
        self.ir.entities.get(entity).and_then(|m| m.get(id))
    }

    pub fn operands(&self, transformation: &str) -> &[OperandRef] {
        self.operands.get(transformation).map(Vec::as_slice).unwrap_or(&[])
    }

    /// The transformation that computes a symbol.
    pub fn transformation_of(&self, symbol: &str) -> Option<String> {
        records(self.ir, "moqui.math.Transformation")
            .find(|(id, a)| {
                a.get("symbol").map(String::as_str) == Some(symbol) && self.owns("moqui.math.Transformation", id)
            })
            .map(|(id, _)| id.clone())
    }

    /// The transformations a transformation reads (Language.md 10, `E012`): its operands that are transformations,
    /// and those that compute a record it reads.
    pub fn dependencies(&self, id: &str) -> Vec<String> {
        self.operands(id)
            .iter()
            .filter_map(|o| match &o.operand {
                Operand::Transformation(t) => Some(t.clone()),
                Operand::Parameter(r) => self.results.get(&("operandParameterId", r.clone())).cloned(),
                Operand::Vector(r) => self.results.get(&("operandVectorId", r.clone())).cloned(),
                Operand::Matrix(r) => self.results.get(&("operandMatrixId", r.clone())).cloned(),
                Operand::Tensor(r) => self.results.get(&("operandTensorId", r.clone())).cloned(),
                Operand::Enum(_) => None,
            })
            .collect()
    }

    /// [`Self::dependencies`] reversed, so that popping them visits the operands in their order; without the function
    /// that `id` evaluates at a point or derives when `evaluation` is set.
    fn dependencies_last_first(&self, id: &str, known: Option<&dyn Fn(&str) -> bool>) -> Vec<String> {
        if known.is_some_and(|k| k(id)) {
            return Vec::new();
        }
        let mut d = self.dependencies(id);
        if known.is_some()
            && let Some(f) = self.function_under(id)
        {
            d.retain(|t| *t != f);
        }
        if known.is_some()
            && let Some(norm) = self.squared_norm(id)
        {
            d = self.dependencies(&norm);
        }
        d.reverse();
        d
    }

    /// The Euclidean norm that `id` squares, `‖x‖²`: the sum of the squares, computed without the root, which a
    /// polynomial of the unknowns does not have, nor a derivative at 0.
    pub(crate) fn squared_norm(&self, id: &str) -> Option<String> {
        let ty = |t: &str| {
            self.transformation(t)?
                .get("transformationTypeEnumId")
                .map(String::as_str)
        };
        let [base, exponent] = self.operands(id) else {
            return None;
        };
        let (Operand::Transformation(norm), Operand::Parameter(p)) = (&base.operand, &exponent.operand) else {
            return None;
        };
        let two = self
            .record("moqui.math.Parameter", p)?
            .get("numericValue")?
            .parse::<f64>()
            .ok()?
            == 2.0;
        let euclidean = self.operands(norm).iter().all(|o| match &o.operand {
            Operand::Enum(k) => matches!(k.as_str(), "NoMatFrobenius" | "NoVecDefault" | "NoVec2"),
            _ => true,
        });
        (two && euclidean && ty(id) == Some("TtTensorPow") && ty(norm) == Some("TtNorm")).then(|| norm.clone())
    }

    /// The function of a `TtFunctionValue` with variables or of a derivative, the integrand of a `TtIntegral` or the term of a sum: it
    /// is computed with other values of its variables than those around it, so never before that transformation
    /// (Language.md 8.11, 8.12).
    fn function_under(&self, id: &str) -> Option<String> {
        let ty = self.transformation(id)?.get("transformationTypeEnumId")?;
        let ops = self.operands(id);
        // an integrand on a mesh is read at the points of its cells, and a space is no value (Language.md 8.15)
        if matches!(ty.as_str(), "TtDomainIntegral" | "TtMeshNodes") {
            return self.dependencies(id).into_iter().next();
        }
        if !(matches!(ty.as_str(), "TtFunctionValue" | "TtDerivative" | "TtIntegral")
            || RANGES.contains(&ty.as_str())
            || crate::gradient::TYPES.contains(&ty.as_str()))
            || ops.iter().all(|o| o.role != "TotVariable")
        {
            return None;
        }
        ops.iter().find_map(|o| match &o.operand {
            Operand::Transformation(t) if o.role == "TotSingle" => Some(t.clone()),
            _ => None,
        })
    }

    /// The records of the parameters and arrays that the value of `id` reads: a variable of a function evaluated at a
    /// point is not read outside its rule.
    pub fn reads(&self, id: &str) -> HashSet<String> {
        self.reads_once(id, &mut HashMap::new())
    }

    /// Each transformation once; one met again before its end (a cycle, `E012` elsewhere) reads nothing more.
    fn reads_once(&self, id: &str, known: &mut HashMap<String, HashSet<String>>) -> HashSet<String> {
        if let Some(r) = known.get(id) {
            return r.clone();
        }
        known.insert(id.to_string(), HashSet::new());
        let mut out = HashSet::new();
        let function = self.function_under(id);
        for o in self.operands(id) {
            match &o.operand {
                Operand::Transformation(t) => {
                    let inside = self.reads_once(t, known);
                    if function.as_ref() == Some(t) && o.role == "TotSingle" {
                        out.extend(inside.into_iter().filter(|r| !self.replaces(id, r)));
                    } else {
                        out.extend(inside);
                    }
                }
                Operand::Parameter(r) | Operand::Vector(r) | Operand::Matrix(r) | Operand::Tensor(r) => {
                    let computed = [
                        "operandParameterId",
                        "operandVectorId",
                        "operandMatrixId",
                        "operandTensorId",
                    ]
                    .iter()
                    .find_map(|f| self.results.get(&(*f, r.clone())));
                    match computed {
                        Some(t) => out.extend(self.reads_once(t, known)),
                        None if matches!(o.role.as_str(), "TotVariable" | "TotSingle") && self.replaces(id, r) => {}
                        None => {
                            out.insert(r.clone());
                        }
                    }
                }
                Operand::Enum(_) => {}
            }
        }
        known.insert(id.to_string(), out.clone());
        out
    }

    /// Whether the transformation `id` gives its own value to the variable `record`.
    fn replaces(&self, id: &str, record: &str) -> bool {
        let of = |o: &OperandRef| {
            matches!(&o.operand, Operand::Parameter(r) | Operand::Vector(r) | Operand::Matrix(r) | Operand::Tensor(r)
                if r == record)
        };
        self.transformation(id)
            .and_then(|a| a.get("transformationTypeEnumId"))
            .is_some_and(|t| matches!(t.as_str(), "TtFunctionValue" | "TtIntegral") || RANGES.contains(&t.as_str()))
            && self.operands(id).iter().any(|o| o.role == "TotVariable" && of(o))
    }

    /// The transformation that computes a function `f(x) ≔ …` of the definition (Language.md 8.4).
    pub fn function_rule(&self, symbol: &str) -> Option<String> {
        records(self.ir, "moqui.math.Transformation")
            .find(|(id, a)| {
                a.get("symbol").map(String::as_str) == Some(symbol)
                    && self.variables.contains_key(*id)
                    && self.owns("moqui.math.Transformation", id)
            })
            .map(|(id, _)| id.clone())
    }

    /// The variables of the function whose rule is the transformation `rule`, in order.
    pub fn function_variables(&self, rule: &str) -> &[OperandRef] {
        self.variables.get(rule).map(Vec::as_slice).unwrap_or(&[])
    }

    /// What the caller gives for a symbol in this run.
    pub fn given(&self, symbol: &str) -> Option<&TensorData> {
        self.inputs.get(symbol)
    }

    /// The sets and sets of tuples with no members, or with `data` the scalars and arrays with no value, in this run.
    pub fn without_value(&self, data: bool) -> Vec<&Symbol> {
        self.symbols
            .values()
            .filter(|s| match s.kind {
                SymbolKind::Set => !data && self.set_members(&s.record).is_none(),
                SymbolKind::Tuples => {
                    !data && !self.tuples.contains_key(&s.name) && self.stored_tuples(&s.record).is_none()
                }
                SymbolKind::Scalar => data && self.parameter_value(&s.record).is_err(),
                SymbolKind::Array => data && self.array_value(&s.entity, &s.record).is_err(),
                SymbolKind::Computed | SymbolKind::Unknown => false,
            })
            .collect()
    }

    /// Whether `symbol` is a function with a variable that has no value in this run (Language.md 8.11).
    pub fn is_open_function(&self, symbol: &str) -> bool {
        self.function_rule(symbol).is_some_and(|t| {
            self.reads(&t).iter().any(|r| {
                self.symbol_of_record(r).is_some_and(|s| match s.kind {
                    SymbolKind::Scalar => self.parameter_value(r).is_err(),
                    SymbolKind::Array => self.array_value(&s.entity, r).is_err(),
                    _ => false,
                })
            })
        })
    }

    /// The transformations under `roots`, each after the ones it reads (topological order); a cycle is `E012`, with
    /// its path.
    pub fn topological(&self, roots: &[String]) -> Result<Vec<String>, MathError> {
        self.order(roots, None)
    }

    /// [`Self::topological`] for a computation: without the functions evaluated at a point or derived, which are
    /// computed there with their own values of the variables. Nothing under a value already `known` is in it.
    pub fn evaluation_order(&self, roots: &[String], known: &dyn Fn(&str) -> bool) -> Result<Vec<String>, MathError> {
        self.order(roots, Some(known))
    }

    fn order(&self, roots: &[String], known: Option<&dyn Fn(&str) -> bool>) -> Result<Vec<String>, MathError> {
        let mut order = Vec::new();
        let mut done: HashSet<String> = HashSet::new();
        // depth-first without recursion: a hand-made cycle of any length must not overflow the stack
        for root in roots {
            if done.contains(root) {
                continue;
            }
            let mut path: Vec<String> = vec![root.clone()];
            // what is on the path, to find a cycle in constant time; the path itself gives its order
            let mut on_path: HashSet<String> = HashSet::from([root.clone()]);
            let mut pending: Vec<Vec<String>> = vec![self.dependencies_last_first(root, known)];
            while let Some(next) = pending.last_mut() {
                match next.pop() {
                    Some(d) if done.contains(&d) => {}
                    Some(d) => {
                        if on_path.contains(&d) {
                            let at = path.iter().position(|p| *p == d).expect("on the path");
                            let mut cycle = path[at..].to_vec();
                            cycle.push(d.clone());
                            return Err(MathError::coded(
                                "E012",
                                text!("cycle: ${path}", path = cycle.join(" → ")),
                                &d,
                            ));
                        }
                        pending.push(self.dependencies_last_first(&d, known));
                        on_path.insert(d.clone());
                        path.push(d);
                    }
                    None => {
                        pending.pop();
                        let id = path.pop().expect("one per pending");
                        on_path.remove(&id);
                        done.insert(id.clone());
                        order.push(id);
                    }
                }
            }
        }
        Ok(order)
    }

    /// The shape of an array record, with set axes sized by the members of their set.
    pub fn shape(&self, entity: &str, id: &str) -> Result<Vec<usize>, MathError> {
        let a = self
            .record(entity, id)
            .ok_or_else(|| MathError::at(text!("${id} not found", id), id))?;
        let dim = |f: &str| num(a, f).map(|v| v as i64);
        let parse = |v: Option<i64>| -> Option<usize> { v.filter(|v| *v >= 0).map(|v| v as usize) };
        match entity {
            "moqui.math.Vector" => Ok(vec![parse(dim("dimension")).ok_or_else(|| self.free(id))?]),
            "moqui.math.Matrix" => Ok(vec![
                parse(dim("rows")).ok_or_else(|| self.free(id))?,
                parse(dim("cols")).ok_or_else(|| self.free(id))?,
            ]),
            _ => {
                let mut axes: Vec<(i64, Attrs)> = records(self.ir, "moqui.math.TensorAxis")
                    .filter(|(_, x)| x.get("tensorId").map(String::as_str) == Some(id))
                    .map(|(_, x)| (x.get("axisIndex").and_then(|v| v.parse().ok()).unwrap_or(0), x.clone()))
                    .collect();
                axes.sort_by_key(|(i, _)| *i);
                if axes.is_empty() {
                    let shape = a.get("shape").cloned().unwrap_or_default();
                    return shape
                        .trim_matches(|c| c == '[' || c == ']')
                        .split(',')
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| {
                            s.trim()
                                .parse::<i64>()
                                .ok()
                                .and_then(|v| parse(Some(v)))
                                .ok_or_else(|| self.free(id))
                        })
                        .collect();
                }
                let refs = self.axis_refs(id);
                let domains = crate::indexing::axes(self.ir, "moqui.math.Tensor", id).ok().flatten().unwrap_or_default();
                axes.iter()
                    .enumerate()
                    .map(|(k, (_, x))| {
                        if let Some(Some(set)) = refs.get(k) {
                            if self.is_tuples(set) {
                                return self.tuple_positions(set).map(|t| t.len());
                            }
                            return match self.set_members(set) {
                                // an axis over the empty set has size 0 (B0.1)
                                Some(m) => Ok(m.len()),
                                None => Err(self.no_members(set)),
                            };
                        }
                        if let Some(size) = parse(num(x, "axisSize").map(|v| v as i64)) {
                            return Ok(size);
                        }
                        // a size given by a scalar: the value it has at the run, from the inputs or the where
                        // (Language.md 8.3)
                        if let Some(crate::indexing::Domain::Parameter(p)) = domains.get(k) {
                            let Ok(v) = self.parameter_value(p) else {
                                return Err(self.free(id));
                            };
                            if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v < 9_007_199_254_740_992.0 {
                                return Ok(v as usize);
                            }
                            return Err(MathError::coded(
                                "E014",
                                text!("a dimension of `${name}` is ${value}, not a whole number of 0 or more", name = self.symbol_of_record(id).map(|s| s.name.clone()).unwrap_or_else(|| id.to_string()), value = v.to_string()),
                                id,
                            ));
                        }
                        Err(self.free(id))
                    })
                    .collect()
            }
        }
    }

    fn free(&self, id: &str) -> MathError {
        let name = self
            .symbol_of_record(id)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| id.to_string());
        MathError::at(
            text!(
                "the size of `${name}` is not given: give the set or the value in the inputs",
                name
            ),
            id,
        )
    }

    /// The transformation that computes an array record.
    pub fn computed_by(&self, entity: &str, id: &str) -> Option<String> {
        let field = match entity {
            "moqui.math.Vector" => "operandVectorId",
            "moqui.math.Matrix" => "operandMatrixId",
            _ => "operandTensorId",
        };
        self.results.get(&(field, id.to_string())).cloned()
    }

    /// Whether an array record holds complex numbers (Language.md 8.4): a `Tensor` by its type, a `Vector` and a `Matrix`,
    /// which have none, by their components.
    pub fn is_complex(&self, entity: &str, id: &str) -> bool {
        if entity == "moqui.math.Tensor" {
            let element = self.record(entity, id).and_then(|a| a.get("dataTypeEnumId"));
            return element.is_some_and(|t| t.starts_with("DtComplex"));
        }
        !self.complex.is_empty()
            && (self.complex.contains(id) || self.copy_of(entity, id).is_some_and(|c| self.complex.contains(&c)))
    }

    /// A vector or a matrix with complex components, the first by id.
    pub fn complex_array(&self) -> Option<&String> {
        self.complex.iter().min()
    }

    /// The model's own values of an array of its definition, or of the definition's.
    fn copy_of(&self, entity: &str, id: &str) -> Option<String> {
        let (parent_field, link_field) = match entity {
            "moqui.math.Vector" => ("parentVectorId", "vectorId"),
            "moqui.math.Matrix" => ("parentMatrixId", "matrixId"),
            _ => ("parentTensorId", "tensorId"),
        };
        records(self.ir, entity)
            .filter(|(_, a)| a.get(parent_field).map(String::as_str) == Some(id))
            .find(|(cid, _)| {
                records(self.ir, "moqui.math.MathModelData").any(|(_, d)| {
                    (d.get("mathModelId") == Some(&self.model_id) || d.get("mathModelDefId") == Some(&self.def_id))
                        && d.get(link_field) == Some(*cid)
                })
            })
            .map(|(cid, _)| cid.clone())
    }

    /// The value of an array record: the caller's, the model's copy, or the definition's own components.
    pub fn array_value(&self, entity: &str, id: &str) -> Result<TensorData, MathError> {
        let sym = self.symbol_of_record(id).cloned();
        if let Some(s) = &sym
            && let Some(v) = self.inputs.get(&s.name)
        {
            let shape = match self.shape(entity, id) {
                Ok(shape) => Some(shape),
                // a set without members is an error, other free sizes take the input's
                Err(e) if e.code.is_some() => return Err(e),
                Err(_) => None,
            };
            return match shape {
                Some(shape) if shape.iter().product::<usize>() == v.numel() => Ok(TensorData { shape, ..v.clone() }),
                Some(shape) => Err(self.size_mismatch(id, &s.name, &v.shape, &shape)),
                None => Ok(v.clone()),
            };
        }
        let source = self.copy_of(entity, id).unwrap_or_else(|| id.to_string());
        let shape = match self.shape(entity, &source) {
            Ok(s) => s,
            Err(e) if e.code.is_some() => return Err(e),
            Err(_) => self.shape(entity, id)?,
        };
        // the model's values were given for the members of its where; the run may give other members (E003)
        if entity == "moqui.math.Tensor" && source != id {
            // an axis of size −1 is dynamic (a size given by a scalar): no size declared to compare
            let declared: Vec<Option<usize>> = {
                let mut axes: Vec<(i64, Option<usize>)> = records(self.ir, "moqui.math.TensorAxis")
                    .filter(|(_, x)| x.get("tensorId") == Some(&source))
                    .map(|(_, x)| {
                        (
                            x.get("axisIndex").and_then(|v| v.parse().ok()).unwrap_or(0),
                            num(x, "axisSize").filter(|v| *v >= 0.0).map(|v| v as usize),
                        )
                    })
                    .collect();
                axes.sort();
                axes.into_iter().map(|(_, n)| n).collect()
            };
            if declared.len() == shape.len() && declared.iter().zip(&shape).any(|(d, s)| d.is_some_and(|d| d != *s)) {
                let name = sym.as_ref().map_or(id, |s| s.name.as_str());
                let declared: Vec<usize> = declared.iter().zip(&shape).map(|(d, s)| d.unwrap_or(*s)).collect();
                return Err(self.size_mismatch(id, name, &declared, &shape));
            }
        }
        let n: usize = shape.iter().product();
        let sparse = self.kept_sparse(entity, &source)?;
        let mut data = vec![if sparse { 0.0 } else { f64::NAN }; n];
        let mut imaginary = self.is_complex(entity, id).then(|| vec![0.0; n]);
        let kind = entity.rsplit('.').next().unwrap_or(entity);
        let (records_of, owner) = match entity {
            "moqui.math.Vector" => ("moqui.math.VectorComponent", "vectorId"),
            "moqui.math.Matrix" => ("moqui.math.MatrixComponent", "matrixId"),
            _ => ("moqui.math.TensorElement", "tensorId"),
        };
        // a whole number in [0, limit) or E047, naming the record and the field
        let index = |rid: &str, c: &Attrs, field: &str, limit: usize| -> Result<usize, MathError> {
            match num(c, field) {
                Some(v) if v >= 0.0 && v.fract() == 0.0 && v < limit as f64 => Ok(v as usize),
                v => Err(MathError::coded(
                    "E047",
                    text!(
                        "${kind} ${id}: ${record} has ${field} ${value}, not a whole number in [0, ${limit})",
                        kind,
                        id = source.as_str(),
                        record = rid,
                        field,
                        value = v.map_or_else(|| "–".to_string(), |v| v.to_string()),
                        limit
                    ),
                    id,
                )),
            }
        };
        let mut given: HashMap<usize, &str> = HashMap::new();
        let mut unvalued: Option<(&str, usize)> = None;
        let mut elements: Vec<(&str, usize)> = Vec::new();
        for (rid, c) in records(self.ir, records_of) {
            if c.get(owner) != Some(&source) {
                continue;
            }
            let at = match entity {
                "moqui.math.Vector" => index(rid, c, "dimensionIndex", n)?,
                "moqui.math.Matrix" => {
                    let (rows, cols) = (shape[0], shape[1]);
                    index(rid, c, "rowIndex", rows)? * cols + index(rid, c, "colIndex", cols)?
                }
                _ => index(rid, c, "linearIndex", n)?,
            };
            if let Some(first) = given.insert(at, rid) {
                let place = match entity {
                    "moqui.math.Matrix" => format!("({}, {})", at / shape[1], at % shape[1]),
                    _ => at.to_string(),
                };
                return Err(MathError::coded(
                    "E047",
                    text!(
                        "${kind} ${id}: the element at ${place} is given twice, by ${first} and ${second}",
                        kind,
                        id = source.as_str(),
                        place,
                        first,
                        second = rid
                    ),
                    id,
                ));
            }
            elements.push((rid, at));
            match num(c, "realValue") {
                Some(v) => {
                    data[at] = v;
                    if let Some(im) = &mut imaginary {
                        im[at] = num(c, "imaginaryValue").unwrap_or(0.0);
                    }
                }
                None => {
                    data[at] = f64::NAN;
                    unvalued.get_or_insert((rid, at));
                }
            }
        }
        if entity == "moqui.math.Tensor" {
            self.element_indices(&source, &shape, &elements)?;
        }
        if sparse {
            if let Some((rid, _)) = unvalued {
                return Err(MathError::coded(
                    "E015",
                    text!(
                        "${kind} ${id}: the element of ${record} has a record and no value: a sparse record gives 0 only to the elements it does not hold",
                        kind,
                        id = source.as_str(),
                        record = rid
                    ),
                    id,
                ));
            }
        } else if given.len() < n || unvalued.is_some() {
            let name = sym.map(|s| s.name).unwrap_or_else(|| id.to_string());
            return Err(MathError::coded(
                "E015",
                text!(
                    "symbol `${name}` has no value: give it in the inputs or in the where",
                    name
                ),
                id,
            ));
        }
        Ok(TensorData { shape, data, imaginary })
    }

    /// Whether the elements of a `Matrix` or a `Tensor` of the database are kept sparse (Language.md 8.10): its records
    /// are the elements that are not 0. Said by `MtSparse` or `TtSparse`, never guessed; a sparse tensor kept in a field
    /// or with a fill value other than 0 is E047.
    fn kept_sparse(&self, entity: &str, id: &str) -> Result<bool, MathError> {
        let Some(a) = self.record(entity, id) else { return Ok(false) };
        match entity {
            "moqui.math.Matrix" => Ok(a.get("matrixTypeEnumId").map(String::as_str) == Some("MtSparse")),
            "moqui.math.Tensor" if a.get("tensorTypeEnumId").map(String::as_str) == Some("TtSparse") => {
                if let Some(storage) = a.get("storageTypeEnumId").filter(|s| s.as_str() != "TstRowElement") {
                    return Err(MathError::coded(
                        "E047",
                        text!(
                            "Tensor ${id}: kept as ${storage}, in a field the run does not read: give its elements as TensorElement records",
                            id,
                            storage = storage.as_str()
                        ),
                        id,
                    ));
                }
                let fill = a.get("fillValueSymbolic").cloned().or_else(|| num(a, "fillValueReal").filter(|v| *v != 0.0).map(|v| v.to_string()));
                if let Some(fill) = fill {
                    return Err(MathError::coded(
                        "E047",
                        text!(
                            "Tensor ${id}: its elements without a record would be ${fill}: a sparse tensor gives them 0, and no other value",
                            id,
                            fill = fill.as_str()
                        ),
                        id,
                    ));
                }
                if let Some(nnz) = num(a, "nnz") {
                    let count = records(self.ir, "moqui.math.TensorElement").filter(|(_, c)| c.get("tensorId").map(String::as_str) == Some(id)).count();
                    if nnz != count as f64 {
                        return Err(MathError::coded(
                            "E047",
                            text!("Tensor ${id}: nnz is ${nnz} and it has ${count} elements", id, nnz = nnz.to_string(), count),
                            id,
                        ));
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// The `TensorElementIndex` of the elements of a tensor, where it has them, against their `linearIndex`: one per axis,
    /// inside its size, and the position in row-major order (E047). An element without them is read by its
    /// `linearIndex` alone.
    fn element_indices(&self, tensor: &str, shape: &[usize], elements: &[(&str, usize)]) -> Result<(), MathError> {
        let wanted: HashMap<&str, usize> = elements.iter().map(|(rid, at)| (*rid, *at)).collect();
        let mut at: HashMap<&str, Vec<Option<f64>>> = HashMap::new();
        let mut broken: Option<&str> = None;
        for (_, a) in records(self.ir, "moqui.math.TensorElementIndex") {
            let Some(e) = a.get("tensorElementId").map(String::as_str).filter(|e| wanted.contains_key(e)) else { continue };
            let slots = at.entry(e).or_insert_with(|| vec![None; shape.len()]);
            match num(a, "axisIndex") {
                Some(k) if k >= 0.0 && k.fract() == 0.0 && (k as usize) < shape.len() && slots[k as usize].is_none() => {
                    slots[k as usize] = num(a, "dimensionValue").or(Some(f64::NAN));
                }
                _ => {
                    broken.get_or_insert(e);
                }
            }
        }
        let fits = |e: &str, slots: &[Option<f64>]| -> bool {
            let mut li = 0usize;
            for (v, size) in slots.iter().zip(shape) {
                match v {
                    Some(i) if *i >= 0.0 && i.fract() == 0.0 && (*i as usize) < *size => li = li * size + *i as usize,
                    _ => return false,
                }
            }
            li == wanted[e]
        };
        let bad = broken.or_else(|| {
            let mut ids: Vec<&&str> = at.keys().collect();
            ids.sort();
            ids.into_iter().find(|e| !fits(e, &at[**e])).copied()
        });
        match bad {
            Some(e) => Err(MathError::coded(
                "E047",
                text!(
                    "Tensor ${id}: the TensorElementIndex of ${record} do not give its linearIndex ${li}: one per axis, inside its size, in row-major order",
                    id = tensor,
                    record = e,
                    li = wanted[e]
                ),
                tensor,
            )),
            None => Ok(()),
        }
    }

    /// The value of a `Parameter`: a literal, the model's value of a symbol, or the caller's.
    pub fn parameter_value(&self, id: &str) -> Result<f64, MathError> {
        let a = self
            .record("moqui.math.Parameter", id)
            .ok_or_else(|| MathError::at(text!("parameter ${id} not found", id), id))?;
        if let Some(alias) = a.get("parameterAlias") {
            if let Some(v) = self.inputs.get(alias) {
                return v.data.first().copied().filter(|_| v.numel() == 1).ok_or_else(|| {
                    MathError::at(
                        text!(
                            "`${name}` is a scalar: given ${shape}",
                            name = alias,
                            shape = format!("{:?}", v.shape)
                        ),
                        id,
                    )
                });
            }
            let def = a.get("parameterDefId");
            if let Some(v) = records(self.ir, "moqui.math.Parameter")
                .find(|(_, p)| p.get("mathModelId") == Some(&self.model_id) && p.get("parameterDefId") == def)
                .and_then(|(_, p)| num(p, "numericValue"))
            {
                return Ok(v);
            }
            if let Some(v) = num(a, "numericValue") {
                return Ok(v);
            }
            return Err(MathError::coded(
                "E015",
                text!(
                    "symbol `${name}` has no value: give it in the inputs or in the where",
                    name = alias
                ),
                id,
            ));
        }
        // the infinite limit of an integral (Language.md 8.12)
        match a.get("symbolicValue").map(String::as_str) {
            Some("+∞") => return Ok(f64::INFINITY),
            Some("−∞") => return Ok(f64::NEG_INFINITY),
            // a setting given by a scalar of the definition, `LN(X; eps = e)` (Language.md 8.4): its value at the run
            Some(name) if num(a, "numericValue").is_none() => {
                let sym = self.symbol(name).filter(|s| s.entity == "moqui.math.Parameter" && s.record != id);
                return match sym {
                    Some(s) => self.parameter_value(&s.record.clone()),
                    None => Err(MathError::coded(
                        "E015",
                        text!("`${name}` is not a scalar of the definition: Parameter ${id} takes its value", name, id),
                        id,
                    )),
                };
            }
            _ => {}
        }
        num(a, "numericValue").ok_or_else(|| MathError::coded("E015", text!("Parameter ${id} has no value", id), id))
    }

    /// The `parameterDefId` of a parameter.
    pub fn parameter_def(&self, id: &str) -> Option<&'a str> {
        self.record("moqui.math.Parameter", id)
            .and_then(|a| a.get("parameterDefId"))
            .map(String::as_str)
    }

    /// Whether the operand is in 𝔹: a `Tensor` of `DtBool`, a boolean `Parameter`, or an operation that gives one (a
    /// comparison, a logical operation, `where` and the operations on bits of booleans; Language.md 8.4, booleans).
    pub fn is_boolean(&self, operand: &Operand) -> bool {
        match operand {
            Operand::Tensor(r) => self
                .record("moqui.math.Tensor", r)
                .and_then(|a| a.get("dataTypeEnumId"))
                .is_some_and(|t| t == "DtBool"),
            Operand::Parameter(r) => self.parameter_def(r) == Some("PdGenericBoolean"),
            Operand::Transformation(r) => {
                let Some(attrs) = self.record("moqui.math.Transformation", r) else {
                    return false;
                };
                if attrs.get("resultTensorId").is_some_and(|t| self.is_boolean(&Operand::Tensor(t.clone()))) {
                    return true;
                }
                // what the operation gives, as the reference executor reads it
                let first = |role: &str| self.operands(r).iter().find(|o| o.role == role).map(|o| o.operand.clone());
                match attrs.get("transformationTypeEnumId").map(String::as_str).unwrap_or_default() {
                    "TtTensorEq" | "TtTensorNe" | "TtTensorLt" | "TtTensorLe" | "TtTensorGt" | "TtTensorGe"
                    | "TtTensorLogicalAnd" | "TtTensorLogicalOr" | "TtTensorLogicalXor" | "TtTensorLogicalNot"
                    | "TtTensorIsNan" | "TtTensorIsInf" => true,
                    "TtTensorWhere" | "TtTensorBitwiseAnd" | "TtTensorBitwiseOr" | "TtTensorBitwiseXor" => {
                        first("TotLeft").is_some_and(|o| self.is_boolean(&o))
                    }
                    "TtTensorBitwiseNot" | "TtFunctionValue" => first("TotSingle").is_some_and(|o| self.is_boolean(&o)),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// The value of the model's `Vector` linked with `purpose`, in component order.
    pub fn linked_vector(&self, purpose: &str) -> Option<Vec<f64>> {
        let v = self.linked(purpose, "vectorId").into_iter().next()?;
        self.array_value("moqui.math.Vector", &v).ok().map(|t| t.data)
    }

    /// The numbers of the model's `Vector` linked with `purpose`, by position from 0: a component without one is left out.
    pub fn linked_numbers(&self, purpose: &str) -> BTreeMap<usize, f64> {
        let Some(v) = self.linked(purpose, "vectorId").into_iter().next() else {
            return BTreeMap::new();
        };
        records(self.ir, "moqui.math.VectorComponent")
            .filter(|(_, c)| c.get("vectorId") == Some(&v))
            .filter_map(|(_, c)| {
                let at = c.get("dimensionIndex")?.parse().ok()?;
                Some((at, c.get("realValue")?.parse().ok()?))
            })
            .collect()
    }

    /// The names of the model's `Vector` linked with `purpose`, by position from 0: a component with a number is left out.
    pub fn linked_names(&self, purpose: &str) -> BTreeMap<usize, String> {
        let Some(v) = self.linked(purpose, "vectorId").into_iter().next() else {
            return BTreeMap::new();
        };
        records(self.ir, "moqui.math.VectorComponent")
            .filter(|(_, c)| c.get("vectorId") == Some(&v))
            .filter_map(|(_, c)| Some((c.get("dimensionIndex")?.parse().ok()?, c.get("symbolicValue")?.clone())))
            .collect()
    }

    /// The symbolic components of the model's `Vector` linked with `purpose`, in order.
    pub fn linked_symbols(&self, purpose: &str) -> Vec<String> {
        let Some(v) = self.linked(purpose, "vectorId").into_iter().next() else {
            return Vec::new();
        };
        let mut comps: Vec<(i64, String)> = records(self.ir, "moqui.math.VectorComponent")
            .filter(|(_, c)| c.get("vectorId") == Some(&v))
            .filter_map(|(_, c)| {
                Some((
                    c.get("dimensionIndex").and_then(|s| s.parse().ok()).unwrap_or(0),
                    c.get("symbolicValue")?.clone(),
                ))
            })
            .collect();
        comps.sort();
        comps.into_iter().map(|(_, s)| s).collect()
    }

    /// The bounds matrix of the unknowns: (lower, upper) per unknown, ±∞ as infinities.
    pub fn var_bounds(&self) -> Vec<(f64, f64)> {
        let Some(m) = self.linked("MmdpVarBounds", "matrixId").into_iter().next() else {
            return Vec::new();
        };
        let cols = self
            .record("moqui.math.Matrix", &m)
            .and_then(|a| num(a, "cols"))
            .unwrap_or(0.0) as usize;
        let mut out = vec![(f64::NEG_INFINITY, f64::INFINITY); cols];
        for (_, c) in records(self.ir, "moqui.math.MatrixComponent") {
            if c.get("matrixId") != Some(&m) {
                continue;
            }
            let (Some(r), Some(k)) = (num(c, "rowIndex"), num(c, "colIndex")) else {
                continue;
            };
            let v = num(c, "realValue").unwrap_or_else(|| match c.get("symbolicValue").map(String::as_str) {
                Some("−∞") | Some("-∞") => f64::NEG_INFINITY,
                _ => f64::INFINITY,
            });
            if let Some(slot) = out.get_mut(k as usize) {
                if r as usize == 0 {
                    slot.0 = v;
                } else {
                    slot.1 = v;
                }
            }
        }
        out
    }
}

/// The operations that compute their term for each value of a variable (Language.md 2.5, 8.13).
const RANGES: [&str; 6] = [
    "TtRangeSum",
    "TtRangeProd",
    "TtRangeMax",
    "TtRangeMin",
    "TtIntervalMax",
    "TtIntervalMin",
];
