//! `run#ConnectedMathModels`: a model with the models its inputs come from (Language.md 11.7).

use crate::conf::MathConf;
use crate::l10n::fail;
use crate::services::{
    Chained, choose_engine, coded, finish_run, placed, read_inputs, require_permission, run, run_event, stored_model,
    write_value,
};
use math_engines::model::{ModelView, SymbolKind};
use math_engines::tensor::TensorData;
use math_engines::unroll::unroll;
use math_engines::{Inputs, MathError, check};
use math_ir::MathIr;
use math_text::{Text, text};
use moqui_core::context::ExecutionContext;
use moqui_core::entity::Condition;
use moqui_core::native::{Parameters, ServiceInfo};
use moqui_lib::error::Error as LibError;
use moqui_lib::object::{Value, ValueMap};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

pub(crate) const LOCATION: &str = moqui_core::service_location!(run_connected_math_models);

/// A `MathModelConnection`: `input` of the model it is listed under is `symbol` of the model `source`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Connection {
    pub input: String,
    pub source: String,
    pub symbol: String,
}

/// The connections of each model, by `mathModelId`.
type Connections = BTreeMap<String, Vec<Connection>>;

/// For each connection, by the reading model and its input, a word for each axis: `named` or `positional` (11.7).
type Axes = HashMap<(String, String), Vec<&'static str>>;

/// The connections `last` needs, through any number of models; a model without one has an empty list.
fn connections(ec: &ExecutionContext, last: &str) -> Result<Connections, LibError> {
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let mut found = Connections::from([(last.to_string(), Vec::new())]);
    let mut next: Vec<String> = vec![last.to_string()];
    while !next.is_empty() {
        let rows = facade
            .find("moqui.math.MathModelConnection")?
            .condition(Condition::is_in(
                "mathModelId",
                next.iter().map(Value::string).collect(),
            ))
            .order_by("mathModelId", false)
            .order_by("inputSymbol", false)
            .use_cache(false)
            .list()?;
        next.clear();
        for row in rows.iter() {
            let field = |n: &str| {
                row.get(n)
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default()
            };
            let c = Connection {
                input: field("inputSymbol"),
                source: field("sourceModelId"),
                symbol: field("sourceSymbol"),
            };
            if !found.contains_key(&c.source) {
                found.insert(c.source.clone(), Vec::new());
                next.push(c.source.clone());
            }
            found.entry(field("mathModelId")).or_default().push(c);
        }
    }
    Ok(found)
}

/// The models of `connections`, each after those it reads; models that wait for one another are `E028`.
fn ordered(connections: &Connections, last: &str) -> Result<Vec<String>, MathError> {
    let mut order: Vec<String> = Vec::new();
    let mut path: Vec<(&str, usize)> = vec![(last, 0)];
    while let Some((model, at)) = path.last_mut() {
        let model = *model;
        let Some(c) = connections[model].get(*at) else {
            order.push(model.to_string());
            path.pop();
            continue;
        };
        *at += 1;
        if let Some(from) = path.iter().position(|(m, _)| *m == c.source) {
            let mut cycle: Vec<&str> = path[from..].iter().map(|(m, _)| *m).collect();
            cycle.push(&c.source);
            return Err(MathError::coded_free(
                "E028",
                text!("cycle of models: ${path}", path = cycle.join(" → ")),
            ));
        }
        if !order.contains(&c.source) {
            path.push((&c.source, 0));
        }
    }
    Ok(order)
}

/// An element type by what it holds exactly: whole numbers only, a sign, the bits of its digits.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Element {
    whole: bool,
    signed: bool,
    bits: u32,
    complex: bool,
}

impl Element {
    fn of(id: &str) -> Option<Self> {
        let (whole, signed, bits) = match id {
            "DtBool" => (true, false, 1),
            "DtUInt8" => (true, false, 8),
            "DtInt8" => (true, true, 7),
            "DtInt32" => (true, true, 31),
            "DtInt64" => (true, true, 53),
            "DtBFloat16" => (false, true, 8),
            "DtFloat16" => (false, true, 11),
            "DtFloat32" => (false, true, 24),
            "DtFloat64" => (false, true, 53),
            "DtComplex64" => return Self::of("DtFloat32").map(|e| Self { complex: true, ..e }),
            "DtComplex128" => return Self::of("DtFloat64").map(|e| Self { complex: true, ..e }),
            _ => return None,
        };
        Some(Self {
            whole,
            signed,
            bits,
            complex: false,
        })
    }

    /// Whether every value of `self` is one of `other`.
    fn fits(self, other: Self) -> bool {
        self.bits <= other.bits
            && (self.whole || !other.whole)
            && (!self.signed || other.signed)
            && (!self.complex || other.complex)
    }
}

/// The type of a symbol, the seed's id of it.
fn element_type(view: &ModelView<'_>, symbol: &str) -> String {
    let Some(s) = view.symbol(symbol) else {
        return "DtFloat64".into();
    };
    let Some(record) = view.record(&s.entity, &s.record) else {
        return "DtFloat64".into();
    };
    if s.entity == "moqui.math.Parameter" {
        let kind = record
            .get("parameterDefId")
            .and_then(|d| view.record("moqui.math.ParameterDef", d))
            .and_then(|d| d.get("parameterTypeEnumId"));
        return match kind.map(String::as_str) {
            Some("PtNumberInteger") => "DtInt64",
            Some("PtTextIndicator") => "DtBool",
            _ => "DtFloat64",
        }
        .into();
    }
    record
        .get("dataTypeEnumId")
        .cloned()
        .unwrap_or_else(|| "DtFloat64".into())
}

/// The unit of a symbol: of a number on its `Parameter`, of an array on the link of its definition (Language.md 8.3).
fn unit(view: &ModelView<'_>, symbol: &str) -> Option<String> {
    let s = view.symbol(symbol)?;
    if s.entity == "moqui.math.Parameter" {
        return view.record(&s.entity, &s.record)?.get("parameterUomId").cloned();
    }
    let field = match s.entity.as_str() {
        "moqui.math.Vector" => "vectorId",
        "moqui.math.Matrix" => "matrixId",
        _ => "tensorId",
    };
    let mut links = view.ir.entities.get("moqui.math.MathModelData")?.values();
    links.find_map(|l| l.get("uomId").filter(|_| l.get(field) == Some(&s.record)).cloned())
}

/// Whether the model computes `symbol` or finds it: a factor of a decomposition too, which is declared as an array.
fn is_result(view: &ModelView<'_>, symbol: &str) -> bool {
    let Some(s) = view.symbol(symbol) else {
        return symbol == "objective";
    };
    const FACTORS: [(&str, &[&str]); 3] = [
        (
            "moqui.math.MatrixDecomposition",
            &["leftMatrixId", "diagMatrixId", "rightMatrixId"],
        ),
        ("moqui.math.TensorDecomposition", &["coreTensorId"]),
        ("moqui.math.TensorDecompositionFactor", &["factorMatrixId"]),
    ];
    let factor = || {
        FACTORS.iter().any(|(entity, fields)| {
            let records = view.ir.entities.get(*entity).into_iter().flat_map(|m| m.values());
            records
                .into_iter()
                .any(|r| fields.iter().any(|f| r.get(*f) == Some(&s.record)))
        })
    };
    match s.kind {
        SymbolKind::Computed | SymbolKind::Unknown => !view.is_open_function(symbol),
        SymbolKind::Array => factor(),
        _ => false,
    }
}

/// A model of the plan, as the database has it.
struct Planned {
    ir: MathIr,
    engine: String,
}

/// The problem of an input that has a value of its own, from the model, its files or samples.
fn own_value(stored: &ModelView<'_>, input: &str) -> Option<Text> {
    let own = crate::contents::symbols(stored.ir, &stored.model_id).contains(&input)
        || crate::sampled::links(stored).iter().any(|l| l.0 == input)
        || !stored.without_value(true).iter().any(|s| s.name == input);
    own.then(|| {
        text!(
            "${symbol} has a value of its own in ${model}",
            symbol = input,
            model = &stored.model_id
        )
    })
}

/// Why a symbol of one model cannot be the input of another (Language.md 11.7, point 1), or nothing. `over_a_value`: the
/// input can have a value of its own.
pub(crate) fn misfit(
    ec: &ExecutionContext,
    (reader, reads, stored): (&ModelView<'_>, &ModelView<'_>, &ModelView<'_>),
    engine: &str,
    c: &Connection,
    over_a_value: bool,
) -> Option<Text> {
    let absent = |view: &ModelView<'_>, symbol: &str| {
        text!(
            "the model ${model} has no symbol ${symbol}",
            model = &view.model_id,
            symbol
        )
    };
    // the data of a family, `W⁽ˡ⁾`, is a symbol of the stored model only
    let family = reader.symbol(&c.input).is_none();
    let shapes = reader;
    let reader = if family { stored } else { reader };
    let Some(input) = reader.symbol(&c.input) else {
        return Some(absent(reader, &c.input));
    };
    if reads.symbol(&c.symbol).is_none() && c.symbol != "objective" {
        return Some(absent(reads, &c.symbol));
    }
    if !matches!(input.kind, SymbolKind::Scalar | SymbolKind::Array) || is_result(reader, &c.input) {
        return Some(text!(
            "${symbol} is not data of ${model}",
            symbol = &c.input,
            model = &reader.model_id
        ));
    }
    if let Some(problem) = own_value(stored, &c.input).filter(|_| !over_a_value) {
        return Some(problem);
    }
    // a field of a weak form is a datum or an unknown by what the run gives: here it can be read, above it can be given
    if !is_result(reads, &c.symbol) && !math_engines::weak_fields(reads).contains(&c.symbol) {
        return Some(text!(
            "${symbol} is not a result of ${model}",
            symbol = &c.symbol,
            model = &reads.model_id
        ));
    }
    let units = (unit(reads, &c.symbol), unit(reader, &c.input));
    if units.0 != units.1 {
        let name = |u: &Option<String>| match u {
            Some(u) => Text::from(crate::services::uom_abbreviation(ec, u).unwrap_or_else(|| u.clone())),
            None => text!("no unit"),
        };
        return Some(text!("the units differ: ${from}, ${to}", from = @name(&units.0), to = @name(&units.1)));
    }
    let types = (element_type(reads, &c.symbol), element_type(reader, &c.input));
    let fits = match (Element::of(&types.0), Element::of(&types.1)) {
        (Some(from), Some(to)) => from.fits(to),
        _ => types.0 == types.1,
    };
    if !fits {
        return Some(text!(
            "a ${from} does not fit in a ${to}",
            from = &types.0,
            to = &types.1
        ));
    }
    // a state over the time and a list of solutions have an axis more than their record: the run has their size
    if matches!(engine, "MmsmDiffsol" | "MmsmPumpkin") {
        return None;
    }
    let shape = |view: &ModelView<'_>, symbol: &str| match view.symbol(symbol) {
        Some(s) if s.entity != "moqui.math.Parameter" => view.shape(&s.entity, &s.record).ok(),
        Some(_) => Some(Vec::new()),
        // the objective's value; a family has its members on a first axis, which the run checks
        None => (symbol == "objective").then(Vec::new),
    };
    match (shape(reads, &c.symbol), shape(shapes, &c.input)) {
        (Some(from), Some(to)) if from != to => Some(text!(
            "the shapes differ: ${from}, ${to}",
            from = format!("{from:?}"),
            to = format!("{to:?}")
        )),
        // the same size is not the same meaning: an axis over a set has the same members in the same order (11.7)
        _ => {
            let none = std::collections::HashMap::new();
            crate::learned::other_members_known((reads, &none, &c.symbol), (shapes, &none, &c.input), true)
        }
    }
}

/// Reads the models and checks the plan, before any of them runs.
fn planned(
    ec: &ExecutionContext,
    conf: &MathConf,
    connections: &Connections,
    inputs: &ValueMap,
) -> Result<(HashMap<String, Planned>, Axes), LibError> {
    let mut axes = Axes::new();
    let registry = crate::engines::registry_for(conf);
    let mut models: HashMap<String, Planned> = HashMap::new();
    for id in connections.keys() {
        let ir = stored_model(ec, id)?;
        let method = ModelView::new(&ir, Some(id))
            .map_err(|e| fail(placed(&e, None)))?
            .method
            .clone();
        let (engine, _) =
            choose_engine(conf, &method.unwrap_or_else(|| conf.default_method.clone()), &registry).map_err(fail)?;
        models.insert(id.clone(), Planned { ir, engine });
    }
    // as the database has them, and with what the call gives them
    let mut stored: HashMap<&str, ModelView<'_>> = HashMap::new();
    let mut given: HashMap<&str, ModelView<'_>> = HashMap::new();
    // the models with the members of this call in their blocks (Language.md 8.7)
    let mut unrolled: HashMap<&str, (Option<MathIr>, Inputs)> = HashMap::new();
    for (id, model) in &models {
        let mut own = read_inputs(ec, &call_of(id, inputs, &[]), conf)?;
        ModelView::new(&model.ir, Some(id))
            .and_then(|view| view.settle_inputs(&mut own))
            .map_err(|e| fail(placed(&e, None)))?;
        let ir =
            unroll(&model.ir, Some(id), &mut own, conf.max_unrolled_records).map_err(|e| fail(placed(&e, None)))?;
        unrolled.insert(id, (ir.map(|u| u.ir), own));
    }
    for (id, model) in &models {
        let failed = |e: MathError| fail(placed(&e, None));
        let view = ModelView::new(&model.ir, Some(id)).map_err(failed)?;
        check::structure(&view).map_err(failed)?;
        stored.insert(id, view);
        let (ir, own) = &unrolled[id.as_str()];
        let mut view = ModelView::new(ir.as_ref().unwrap_or(&model.ir), Some(id)).map_err(failed)?;
        view.bind_inputs(own).map_err(failed)?;
        given.insert(id, view);
    }
    for (id, list) in connections {
        let own = inputs.get(id.as_str());
        for c in list {
            let twice = matches!(own, Some(Value::Map(m)) if m.contains_key(c.input.as_str()));
            let problem = match twice {
                true => Some(text!(
                    "the inputs give ${symbol} too: which one it takes is not said",
                    symbol = &c.input
                )),
                false => {
                    let views = (&given[id.as_str()], &given[c.source.as_str()], &stored[id.as_str()]);
                    misfit(ec, views, &models[&c.source].engine, c, false)
                }
            };
            if problem.is_none() {
                let (reader, reads) = (&given[id.as_str()], &given[c.source.as_str()]);
                let none = HashMap::new();
                let count = match reader.symbol(&c.input).or_else(|| stored[id.as_str()].symbol(&c.input)) {
                    Some(s) if s.entity != "moqui.math.Parameter" => {
                        reader.shape(&s.entity, &s.record).map_or(0, |shape| shape.len())
                    }
                    _ => 0,
                };
                let words = crate::learned::axis_words((reads, &none, &c.symbol), (reader, &none, &c.input), count);
                axes.insert((id.clone(), c.input.clone()), words);
            }
            if let Some(problem) = problem {
                let text = text!(
                    "${model}.${input} ← ${source}.${symbol}: ${problem}",
                    model = id,
                    input = &c.input,
                    source = &c.source,
                    symbol = &c.symbol,
                    problem = @problem
                );
                return Err(fail(coded(&MathError::coded_free("E027", text))));
            }
        }
    }
    drop((stored, given));
    Ok((models, axes))
}

/// The parameters of `run#MathModel` for one model of the plan.
fn call_of(model: &str, inputs: &ValueMap, outputs: &[Value]) -> Parameters {
    let own = match inputs.get(model) {
        Some(Value::Map(m)) => m.clone(),
        _ => ValueMap::default(),
    };
    Parameters::from([
        ("mathModelId".to_string(), Value::string(model)),
        ("inputs".to_string(), Value::Map(own)),
        ("outputs".to_string(), Value::List(outputs.to_vec())),
    ])
}

/// Whether what a model ended with can be read by another: an answer, not the place where a limit stopped it.
/// The statuses of the engines, the `enumCode` of the members of `MathSolverStatus` (Language.md 11.1).
pub(crate) const SOLVER_STATUSES: [&str; 16] = [
    "Solved",
    "Optimal",
    "AllSolutions",
    "Stopped",
    "Satisfiable",
    "AlmostSolved",
    "Feasible",
    "SomeSolutions",
    "IterationLimit",
    "TimeLimit",
    "Stalled",
    "Infeasible",
    "Unbounded",
    "InfeasibleOrUnbounded",
    "Unsatisfiable",
    "Unknown",
];

/// The member of `MathSolverStatus` of a status; one that no member names is `MssUnknown`, and `messages` keeps its text.
pub(crate) fn status_enum(status: &str) -> String {
    let known = SOLVER_STATUSES.contains(&status);
    format!("Mss{}", if known { status } else { "Unknown" })
}

/// A run's answer is complete (Language.md 11.1): a run with an objective and no status is not.
pub(crate) fn is_complete(status: Option<&str>, has_objective: bool) -> bool {
    match status {
        None => !has_objective,
        Some("Solved" | "Optimal" | "AllSolutions" | "Stopped") => true,
        // of a model with an objective it is a solution not proved to be the best
        Some("Satisfiable") => !has_objective,
        Some(_) => false,
    }
}

pub fn run_connected_math_models(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let last = match parameters.get("mathModelId") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => return Err(LibError::new("mathModelId is required")),
    };
    let inputs = match parameters.get("inputs") {
        Some(Value::Map(m)) => m.clone(),
        _ => ValueMap::default(),
    };
    let outputs = match parameters.get("outputs") {
        Some(Value::List(l)) => l.clone(),
        _ => Vec::new(),
    };
    let conf = MathConf::load(ec).map_err(fail)?;
    let connections = connections(ec, &last)?;
    for (id, value) in &inputs {
        if !connections.contains_key(id.as_str()) {
            return Err(fail(text!(
                "inputs.${model}: the model ${last} does not need it",
                model = id,
                last = &last
            )));
        }
        if !matches!(value, Value::Map(_)) {
            return Err(fail(text!(
                "inputs.${model}: the inputs are by model, then by symbol",
                model = id
            )));
        }
    }
    let order = ordered(&connections, &last).map_err(|e| fail(coded(&e)))?;
    // dropped here: each model is read again by its own run
    let (_, axes) = planned(ec, &conf, &connections, &inputs)?;

    let started = Instant::now();
    let summary = format!("{} connected models", order.len());
    let used: Vec<serde_json::Value> = connections
        .iter()
        .flat_map(|(id, list)| list.iter().map(move |c| (id, c)))
        .map(|(id, c)| {
            let words = axes.get(&(id.clone(), c.input.clone())).cloned().unwrap_or_default();
            serde_json::json!({ "mathModelId": id, "inputSymbol": c.input, "sourceModelId": c.source, "sourceSymbol": c.symbol, "axes": words })
        })
        .collect();
    let answered = moqui_lib::json::from_json(&serde_json::json!(used));
    let recorded = serde_json::json!({
        "source": { "mathModelId": &last },
        "order": &order,
        "connections": used,
        "outputs": outputs.iter().map(moqui_lib::json::to_json).collect::<Vec<_>>(),
        "inputs": moqui_lib::json::to_json(&Value::Map(inputs.clone())),
    });
    let call = write_value(
        ec,
        "moqui.math.MathModelRun",
        &[
            ("mathModelId", Value::string(&last)),
            ("startTime", crate::services::now()),
            ("parameters", Value::string(recorded.to_string())),
            ("messages", Value::string(format!("{summary}: running"))),
        ],
        true,
    )?;
    let mut runs: BTreeMap<String, String> = BTreeMap::new();
    let outcome = (|| -> Result<(Parameters, Option<String>), LibError> {
        run_event(ec, &call, 1, "MmetStart", "started", &summary)?;
        let mut values: HashMap<(String, String), TensorData> = HashMap::new();
        for id in &order {
            let is_last = *id == last;
            // what the models after it read, once each
            let wanted: BTreeSet<&str> = connections
                .values()
                .flatten()
                .filter(|c| c.source == *id)
                .map(|c| c.symbol.as_str())
                .collect();
            let asked = match is_last {
                true => outputs.clone(),
                false => wanted.iter().map(|s| Value::string(*s)).collect(),
            };
            let connected = connections[id]
                .iter()
                .map(|c| (c.input.clone(), values[&(c.source.clone(), c.symbol.clone())].clone()))
                .collect();
            let chained = Chained {
                parent_run_id: &call,
                connected,
            };
            let ran = run(ec, &call_of(id, &inputs, &asked), None, Some(chained))?;
            if let Some(Value::String(run_id)) = ran.result.get("mathModelRunId") {
                runs.insert(id.clone(), run_id.clone());
            }
            let status = ran.result.get("status").and_then(Value::as_str).map(str::to_string);
            if is_last {
                return Ok((ran.result, status));
            }
            if !is_complete(status.as_deref(), ran.tensors.contains_key("objective")) {
                return Err(fail(coded(&MathError::coded_free(
                    "E029",
                    text!(
                        "the model ${model} ended as ${status}: the models that read it did not run",
                        model = id,
                        status = status.unwrap_or_default()
                    ),
                ))));
            }
            let wanted: HashSet<String> = wanted.into_iter().map(str::to_string).collect();
            values.extend(
                ran.tensors
                    .into_iter()
                    .filter(|(n, _)| wanted.contains(n))
                    .map(|(n, t)| ((id.clone(), n), t)),
            );
            // what no model still to run reads is let go
            let after = order.iter().skip_while(|m| *m != id).skip(1);
            let needed: HashSet<(&str, &str)> = after
                .flat_map(|m| &connections[m])
                .map(|c| (c.source.as_str(), c.symbol.as_str()))
                .collect();
            values.retain(|(m, s), _| needed.contains(&(m.as_str(), s.as_str())));
        }
        unreachable!("the last model is the last of the order")
    })();
    let results = serde_json::json!(runs).to_string();
    match outcome {
        Ok((mut result, status)) => {
            let messages = match &status {
                Some(s) => format!("{summary}; solver status {s}"),
                None => summary,
            };
            finish_run(
                ec,
                &call,
                started,
                "MmetCompleted",
                None,
                &messages,
                Some(&results),
                status.as_deref(),
            )?;
            let runs = runs.into_iter().map(|(m, r)| (m, Value::String(r))).collect();
            result.insert("mathModelRunId".to_string(), Value::string(&call));
            result.insert("runs".to_string(), Value::Map(runs));
            result.insert("connections".to_string(), answered);
            Ok(result)
        }
        Err(e) => {
            let message = e.to_string();
            if let Err(e) = finish_run(
                ec,
                &call,
                started,
                "MmetDiverged",
                Some((&message, None)),
                &summary,
                Some(&results),
                None,
            ) {
                tracing::warn!(run = %call, error = %e, "the run could not be closed");
            }
            Err(fail(text!("connected run ${id}: ${message}", id = &call, message)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(links: &[(&str, &str)]) -> Connections {
        let mut found = Connections::new();
        for (model, source) in links {
            found.entry(source.to_string()).or_default();
            let c = Connection {
                input: "x".into(),
                source: source.to_string(),
                symbol: "y".into(),
            };
            found.entry(model.to_string()).or_default().push(c);
        }
        found
    }

    #[test]
    fn each_model_after_those_it_reads_once() {
        // d reads b and c, which both read a
        let order = ordered(&plan(&[("d", "b"), ("d", "c"), ("b", "a"), ("c", "a")]), "d").unwrap();
        assert_eq!(order, ["a", "b", "c", "d"]);
    }

    #[test]
    fn models_that_wait_for_one_another() {
        let of = |links: &[(&str, &str)]| ordered(&plan(links), "a").unwrap_err();
        let e = of(&[("a", "b"), ("b", "c"), ("c", "b")]);
        assert_eq!(
            (e.code, e.message.as_str()),
            (Some("E028"), "cycle of models: b → c → b")
        );
        assert_eq!(of(&[("a", "a")]).message, "cycle of models: a → a");
    }

    #[test]
    fn a_type_fits_where_its_values_are_exact() {
        let fits = |a: &str, b: &str| Element::of(a).unwrap().fits(Element::of(b).unwrap());
        for (a, b) in [
            ("DtBool", "DtUInt8"),
            ("DtUInt8", "DtInt32"),
            ("DtInt8", "DtFloat16"),
            ("DtInt64", "DtFloat64"),
            ("DtFloat32", "DtFloat64"),
            ("DtFloat64", "DtFloat64"),
            ("DtFloat64", "DtComplex128"),
            ("DtInt8", "DtComplex64"),
            ("DtComplex64", "DtComplex128"),
        ] {
            assert!(fits(a, b), "{a} in {b}");
        }
        for (a, b) in [
            ("DtFloat64", "DtInt64"),
            ("DtInt8", "DtUInt8"),
            ("DtUInt8", "DtInt8"),
            ("DtInt32", "DtFloat32"),
            ("DtFloat64", "DtFloat32"),
            ("DtUInt8", "DtBool"),
            ("DtComplex128", "DtFloat64"),
            ("DtComplex128", "DtComplex64"),
        ] {
            assert!(!fits(a, b), "{a} in {b}");
        }
    }

    #[test]
    fn only_an_answer_goes_on() {
        assert!(
            is_complete(None, false) && is_complete(Some("Solved"), true) && is_complete(Some("Satisfiable"), false)
        );
        for s in [
            "Satisfiable",
            "Infeasible",
            "IterationLimit",
            "TimeLimit",
            "Stalled",
            "Feasible",
            "AlmostSolved",
            "Unknown",
        ] {
            assert!(!is_complete(Some(s), true), "{s}");
        }
        // a run with an objective and no status did not say that it ended well
        assert!(!is_complete(None, true));
    }

    /// The statuses are the members of `MathSolverStatus` in the seed, in their order, and nothing else.
    #[test]
    fn the_statuses_are_those_of_the_seed() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let seed = std::fs::read_to_string(dir.join("data/MathData.xml")).unwrap();
        let codes: Vec<&str> = seed
            .lines()
            .filter(|l| l.contains("enumTypeId=\"MathSolverStatus\""))
            .map(|l| l.split("enumCode=\"").nth(1).and_then(|r| r.split('"').next()).unwrap())
            .collect();
        assert_eq!(codes, SOLVER_STATUSES);
        assert!(
            seed.lines()
                .filter(|l| l.contains("enumTypeId=\"MathSolverStatus\""))
                .all(|l| {
                    let code = l.split("enumCode=\"").nth(1).and_then(|r| r.split('"').next()).unwrap();
                    l.contains(&format!("enumId=\"{}\"", status_enum(code)))
                })
        );
        assert_eq!(status_enum("NotAStatus"), "MssUnknown");
    }
}
