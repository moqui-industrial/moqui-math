//! A model as the engines read it: the records of one `MathModel` of a [`MathIr`], its symbols, the values the
//! model and the caller give them, and the expression DAG of its transformations with operands by role
//! (ADR 0005: a role is found by its name, never by position).

use crate::tensor::TensorData;
use crate::{Inputs, MathError};
use math_ir::MathIr;
use std::collections::{BTreeMap, HashMap, HashSet};

pub type Attrs = BTreeMap<String, String>;

/// What a symbol of the definition is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKind {
    /// A scalar `ParameterDef` / `Parameter` of the definition.
    Scalar,
    /// A vector, matrix or tensor of the definition.
    Array,
    /// A set (`EnumerationType`).
    Set,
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

pub struct ModelView<'a> {
    pub ir: &'a MathIr,
    pub model_id: String,
    pub def_id: String,
    pub method: Option<String>,
    symbols: BTreeMap<String, Symbol>,
    operands: HashMap<String, Vec<OperandRef>>,
    /// The caller's values by symbol.
    inputs: HashMap<String, TensorData>,
    /// The caller's set members by symbol.
    sets: HashMap<String, Vec<String>>,
    /// The seed's defaults by `parameterDefId`.
    defaults: HashMap<String, f64>,
}

fn records<'a>(ir: &'a MathIr, entity: &str) -> impl Iterator<Item = (&'a String, &'a Attrs)> + 'a {
    ir.entities.get(entity).into_iter().flat_map(|m| m.iter())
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
            None if models.is_empty() => return Err(MathError::new("il testo non definisce nessun model")),
            None => {
                return Err(MathError::new(format!(
                    "il testo definisce più model ({}): indicare quale eseguire",
                    models.iter().map(|m| m.as_str()).collect::<Vec<_>>().join(", ")
                )));
            }
        };
        let model = ir
            .entities
            .get("moqui.math.MathModel")
            .and_then(|m| m.get(&model_id))
            .ok_or_else(|| MathError::new(format!("model {model_id} non trovato")))?;
        let def_id = model.get("mathModelDefId").cloned().unwrap_or_default();
        let method = model.get("solvingMethodEnumId").cloned();

        let mut operands: HashMap<String, Vec<OperandRef>> = HashMap::new();
        for (_, a) in records(ir, "moqui.math.TransformationOperand") {
            let Some(tid) = a.get("transformationId") else { continue };
            let Some(operand) = OPERAND_FIELDS
                .iter()
                .find_map(|(f, make)| a.get(*f).map(|v| make(v.clone())))
            else {
                continue;
            };
            operands.entry(tid.clone()).or_default().push(OperandRef {
                index: a.get("operandIndex").and_then(|v| v.parse().ok()).unwrap_or(0),
                role: a.get("operandTypeEnumId").cloned().unwrap_or_default(),
                operand,
            });
        }
        for list in operands.values_mut() {
            list.sort_by_key(|o| o.index);
        }

        let mut view = Self {
            ir,
            model_id,
            def_id,
            method,
            symbols: BTreeMap::new(),
            operands,
            inputs: HashMap::new(),
            sets: HashMap::new(),
            defaults: HashMap::new(),
        };
        view.collect_symbols();
        Ok(view)
    }

    fn collect_symbols(&mut self) {
        let def = self.def_id.clone();
        let prefix = format!("{def}_");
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
        for (id, a) in records(self.ir, "moqui.math.Parameter") {
            let Some(alias) = a.get("parameterAlias") else { continue };
            if !id.starts_with(&prefix) || a.contains_key("mathModelId") {
                continue;
            }
            let computed =
                records(self.ir, "moqui.math.Transformation").any(|(_, t)| t.get("resultParameterId") == Some(id));
            let kind = if unknowns.contains(alias) {
                SymbolKind::Unknown
            } else if computed {
                SymbolKind::Computed
            } else {
                SymbolKind::Scalar
            };
            add(&mut symbols, alias, kind, id, "moqui.math.Parameter");
        }
        for entity in ["moqui.math.Vector", "moqui.math.Matrix", "moqui.math.Tensor"] {
            for (id, a) in records(self.ir, entity) {
                let Some(sym) = a.get("symbol") else { continue };
                if !id.starts_with(&prefix) {
                    continue;
                }
                let computed = records(self.ir, "moqui.math.Transformation").any(|(_, t)| {
                    t.get("symbol") == Some(sym)
                        && ["resultVectorId", "resultMatrixId", "resultTensorId"]
                            .iter()
                            .any(|f| t.get(*f) == Some(id))
                });
                let kind = if unknowns.contains(sym) {
                    SymbolKind::Unknown
                } else if computed {
                    SymbolKind::Computed
                } else {
                    SymbolKind::Array
                };
                add(&mut symbols, sym, kind, id, entity);
            }
        }
        for (id, a) in records(self.ir, "moqui.basic.EnumerationType") {
            if let (Some(sym), true) = (a.get("description"), id.starts_with(&prefix)) {
                add(&mut symbols, sym, SymbolKind::Set, id, "moqui.basic.EnumerationType");
            }
        }
        for (id, a) in records(self.ir, "moqui.math.Transformation") {
            if let (Some(sym), None, true) = (a.get("symbol"), a.get("purposeEnumId"), id.starts_with(&prefix)) {
                add(&mut symbols, sym, SymbolKind::Computed, id, "moqui.math.Transformation");
            }
        }
        self.symbols = symbols;
    }

    /// The `MathModelData` of the model, in `sequenceNum` order.
    pub fn model_data(&self) -> Vec<&'a Attrs> {
        let mut out: Vec<&Attrs> = records(self.ir, "moqui.math.MathModelData")
            .filter(|(_, a)| a.get("mathModelId") == Some(&self.model_id))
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

    pub fn set_defaults(&mut self, defaults: HashMap<String, f64>) {
        self.defaults = defaults;
    }

    /// The seed's default of a `ParameterDef` (ADR 0007).
    pub fn default_of(&self, parameter_def: &str) -> Option<f64> {
        self.defaults.get(parameter_def).copied()
    }

    pub fn symbols(&self) -> impl Iterator<Item = &Symbol> {
        self.symbols.values()
    }

    pub fn symbol(&self, name: &str) -> Option<&Symbol> {
        self.symbols.get(name)
    }

    /// The symbol a record declares, if any.
    pub fn symbol_of_record(&self, record: &str) -> Option<&Symbol> {
        self.symbols.values().find(|s| s.record == record)
    }

    /// Takes the caller's inputs: each must name a declared symbol that is given, not computed or found.
    pub fn bind_inputs(&mut self, inputs: &Inputs) -> Result<(), MathError> {
        for (name, value) in &inputs.tensors {
            let sym = self.symbols.get(name).ok_or_else(|| {
                MathError::at(
                    format!("simbolo `{name}` non dichiarato in {}", self.def_id),
                    &self.def_id,
                )
            })?;
            match sym.kind {
                SymbolKind::Computed | SymbolKind::Unknown => {
                    return Err(MathError::at(
                        format!("simbolo `{name}` è calcolato dal modello, non è un ingresso"),
                        &sym.record,
                    ));
                }
                SymbolKind::Set => {
                    return Err(MathError::at(
                        format!("simbolo `{name}` è un insieme: i suoi membri vanno dati come lista di nomi"),
                        &sym.record,
                    ));
                }
                _ => {}
            }
            self.inputs.insert(name.clone(), value.clone());
        }
        for (name, members) in &inputs.sets {
            let sym = self.symbols.get(name).ok_or_else(|| {
                MathError::at(
                    format!("simbolo `{name}` non dichiarato in {}", self.def_id),
                    &self.def_id,
                )
            })?;
            if sym.kind != SymbolKind::Set {
                return Err(MathError::at(format!("simbolo `{name}` non è un insieme"), &sym.record));
            }
            self.sets.insert(name.clone(), members.clone());
        }
        Ok(())
    }

    /// The members of a set: the caller's, else the definition's.
    pub fn set_members(&self, enum_type_id: &str) -> Vec<String> {
        if let Some(sym) = self.symbol_of_record(enum_type_id)
            && let Some(m) = self.sets.get(&sym.name)
        {
            return m.clone();
        }
        let mut members: Vec<(i64, String)> = records(self.ir, "moqui.basic.Enumeration")
            .filter(|(_, a)| a.get("enumTypeId").map(String::as_str) == Some(enum_type_id))
            .map(|(id, a)| {
                (
                    a.get("sequenceNum").and_then(|s| s.parse().ok()).unwrap_or(0),
                    a.get("enumCode").cloned().unwrap_or_else(|| id.clone()),
                )
            })
            .collect();
        members.sort();
        members.into_iter().map(|(_, m)| m).collect()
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
            .find(|(id, a)| a.get("symbol").map(String::as_str) == Some(symbol) && id.starts_with(&self.def_id))
            .map(|(id, _)| id.clone())
    }

    /// The transformations under `roots`, each after the ones it reads (topological order).
    pub fn topological(&self, roots: &[String]) -> Result<Vec<String>, MathError> {
        let mut order = Vec::new();
        let mut state: HashMap<String, bool> = HashMap::new();
        fn visit(
            view: &ModelView<'_>,
            id: &str,
            state: &mut HashMap<String, bool>,
            order: &mut Vec<String>,
        ) -> Result<(), MathError> {
            match state.get(id) {
                Some(true) => return Ok(()),
                Some(false) => return Err(MathError::at(format!("ciclo nel DAG attraverso {id}"), id)),
                None => {}
            }
            state.insert(id.to_string(), false);
            for o in view.operands(id) {
                if let Operand::Transformation(child) = &o.operand {
                    visit(view, child, state, order)?;
                }
            }
            state.insert(id.to_string(), true);
            order.push(id.to_string());
            Ok(())
        }
        for r in roots {
            visit(self, r, &mut state, &mut order)?;
        }
        Ok(order)
    }

    /// The shape of an array record, with set axes sized by the members of their set.
    pub fn shape(&self, entity: &str, id: &str) -> Result<Vec<usize>, MathError> {
        let a = self
            .record(entity, id)
            .ok_or_else(|| MathError::at(format!("{id} non trovato"), id))?;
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
                axes.iter()
                    .map(|(_, x)| {
                        if let Some(set) = x.get("refPkPrimaryValue") {
                            let n = self.set_members(set).len();
                            if n > 0 {
                                return Ok(n);
                            }
                        }
                        parse(num(x, "axisSize").map(|v| v as i64)).ok_or_else(|| self.free(id))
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
            format!("la dimensione di `{name}` non è data: dare l'insieme o il valore negli inputs"),
            id,
        )
    }

    /// The value of an array record: the caller's, the model's copy, or the definition's own components.
    pub fn array_value(&self, entity: &str, id: &str) -> Result<TensorData, MathError> {
        let sym = self.symbol_of_record(id).cloned();
        if let Some(s) = &sym
            && let Some(v) = self.inputs.get(&s.name)
        {
            let shape = self.shape(entity, id).ok();
            return match shape {
                Some(shape) if shape.iter().product::<usize>() == v.numel() => {
                    TensorData::new(shape, v.data.clone()).map_err(|e| MathError::at(e, id))
                }
                Some(shape) => Err(MathError::at(
                    format!("`{}`: attesa forma {shape:?}, data {:?}", s.name, v.shape),
                    id,
                )),
                None => Ok(v.clone()),
            };
        }
        let parent_field = match entity {
            "moqui.math.Vector" => "parentVectorId",
            "moqui.math.Matrix" => "parentMatrixId",
            _ => "parentTensorId",
        };
        let copy = records(self.ir, entity)
            .find(|(cid, a)| {
                a.get(parent_field).map(String::as_str) == Some(id) && cid.starts_with(&format!("{}_", self.model_id))
            })
            .map(|(cid, _)| cid.clone());
        let source = copy.unwrap_or_else(|| id.to_string());
        let shape = self.shape(entity, &source).or_else(|_| self.shape(entity, id))?;
        let n: usize = shape.iter().product();
        let mut data = vec![f64::NAN; n];
        let mut found = 0usize;
        match entity {
            "moqui.math.Vector" => {
                for (_, c) in records(self.ir, "moqui.math.VectorComponent") {
                    if c.get("vectorId") == Some(&source)
                        && let (Some(i), Some(v)) = (num(c, "dimensionIndex"), num(c, "realValue"))
                        && (i as usize) < n
                    {
                        data[i as usize] = v;
                        found += 1;
                    }
                }
            }
            "moqui.math.Matrix" => {
                let cols = shape[1];
                for (_, c) in records(self.ir, "moqui.math.MatrixComponent") {
                    if c.get("matrixId") == Some(&source)
                        && let (Some(r), Some(k), Some(v)) =
                            (num(c, "rowIndex"), num(c, "colIndex"), num(c, "realValue"))
                        && (r as usize) * cols + (k as usize) < n
                    {
                        data[(r as usize) * cols + k as usize] = v;
                        found += 1;
                    }
                }
            }
            _ => {
                for (_, c) in records(self.ir, "moqui.math.TensorElement") {
                    if c.get("tensorId") == Some(&source)
                        && let (Some(i), Some(v)) = (num(c, "linearIndex"), num(c, "realValue"))
                        && (i as usize) < n
                    {
                        data[i as usize] = v;
                        found += 1;
                    }
                }
            }
        }
        if found < n {
            let name = sym.map(|s| s.name).unwrap_or_else(|| id.to_string());
            return Err(MathError::at(
                format!("simbolo `{name}` senza valore: darlo negli inputs o nel where"),
                id,
            ));
        }
        TensorData::new(shape, data).map_err(|e| MathError::at(e, id))
    }

    /// The value of a `Parameter`: a literal, the model's value of a symbol, or the caller's.
    pub fn parameter_value(&self, id: &str) -> Result<f64, MathError> {
        let a = self
            .record("moqui.math.Parameter", id)
            .ok_or_else(|| MathError::at(format!("parametro {id} non trovato"), id))?;
        if let Some(alias) = a.get("parameterAlias") {
            if let Some(v) = self.inputs.get(alias) {
                return v
                    .data
                    .first()
                    .copied()
                    .filter(|_| v.numel() == 1)
                    .ok_or_else(|| MathError::at(format!("`{alias}` è uno scalare: dato {:?}", v.shape), id));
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
            return Err(MathError::at(
                format!("simbolo `{alias}` senza valore: darlo negli inputs o nel where"),
                id,
            ));
        }
        num(a, "numericValue").ok_or_else(|| MathError::at(format!("parametro {id} senza valore"), id))
    }

    /// The `parameterDefId` of a parameter.
    pub fn parameter_def(&self, id: &str) -> Option<&'a str> {
        self.record("moqui.math.Parameter", id)
            .and_then(|a| a.get("parameterDefId"))
            .map(String::as_str)
    }

    /// The value of the model's `Vector` linked with `purpose`, in component order.
    pub fn linked_vector(&self, purpose: &str) -> Option<Vec<f64>> {
        let v = self.linked(purpose, "vectorId").into_iter().next()?;
        self.array_value("moqui.math.Vector", &v).ok().map(|t| t.data)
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
