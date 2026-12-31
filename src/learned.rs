//! A value that an earlier run computed, as the input of a model (Language.md 11.8): what a training learned, read by
//! the model that predicts.

use crate::conf::MathConf;
use crate::connected::{Connection, is_complete, misfit};
use crate::l10n::fail;
use crate::sampled::{Row, rows, text_of, whole};
use crate::services::{coded, sha256_hex, stored_f64, stored_model};
use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError};
use math_text::{Text, text};
use moqui_core::context::ExecutionContext;
use moqui_core::native::Parameters;
use moqui_lib::error::Error as LibError;
use moqui_lib::object::Value;
use std::collections::HashMap;

/// `{mathModelRunId, symbol}` for an input.
pub(crate) struct Learned {
    pub input: String,
    run: String,
    symbol: String,
}

/// The inputs that name a value of an earlier run. `symbol` is the input's own name when left out.
pub(crate) fn named(parameters: &Parameters) -> Vec<Learned> {
    let Some(Value::Map(map)) = parameters.get("inputs") else {
        return Vec::new();
    };
    map.iter()
        .filter_map(|(input, v)| {
            let Value::Map(m) = v else { return None };
            let text = |k: &str| m.get(k).and_then(Value::as_str).map(str::to_string);
            Some(Learned {
                input: input.clone(),
                run: text("mathModelRunId")?,
                symbol: text("symbol").unwrap_or_else(|| input.clone()),
            })
        })
        .collect()
}

/// The value of `learned` for `view`, whose other inputs are `inputs`; `E031` when it does not fit.
pub(crate) fn value(
    ec: &ExecutionContext,
    conf: &MathConf,
    view: &ModelView<'_>,
    inputs: &Inputs,
    learned: &Learned,
) -> Result<TensorData, LibError> {
    let refused = |problem: Text| {
        let text = text!(
            "inputs.${input} ← run ${run}, ${symbol}: ${problem}",
            input = &learned.input,
            run = &learned.run,
            symbol = &learned.symbol,
            problem = @problem
        );
        fail(coded(&MathError::coded_free("E031", text)))
    };
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let one = |entity: &str, key: &str, id: &str, fields: &[&str]| -> Result<Option<Row>, LibError> {
        Ok(rows(&facade, 1, entity, key, &[id.to_string()], fields)?.pop())
    };
    const RUN: &str = "moqui.math.MathModelRun";
    let fields = [
        "mathModelId",
        "hasError",
        "endDate",
        "parameters",
        "results",
        "solverStatusEnumId",
    ];
    let Some(run) = one(RUN, "mathModelRunId", &learned.run, &fields)? else {
        return Err(refused(text!("there is no such run")));
    };
    let json = |field: &str| {
        text_of(&run, field)
            .and_then(|t| serde_json::from_str::<serde_json::Value>(t).ok())
            .unwrap_or_default()
    };
    let (parameters, results) = (json("parameters"), json("results"));
    let status = text_of(&run, "solverStatusEnumId").and_then(|s| s.strip_prefix("Mss"));
    if !run.contains_key("endDate") || text_of(&run, "hasError") == Some("Y") {
        return Err(refused(text!("the run did not end well")));
    }
    if !is_complete(status, results.get("objective").is_some()) {
        return Err(refused(text!(
            "the run ended as ${status}",
            status = status.unwrap_or_default()
        )));
    }
    let Some(result) = results.get(&learned.symbol).and_then(|r| r.as_object()) else {
        return Err(refused(text!("it is not a result of the run")));
    };
    // what the symbol means is in the records of its model: they are to be the ones that ran
    let model = text_of(&run, "mathModelId").unwrap_or_default();
    let ir = stored_model(ec, model)?;
    // by the way the run computed it: only a run without modelHashVersion, written before it, has the whole canonical
    // form; a version that is there but not known is refused, never read as the current one
    let version = match parameters.get("modelHashVersion") {
        None => Some(1),
        Some(v) => v.as_i64(),
    };
    let Some(hash) = version.and_then(|v| crate::services::model_hash(&ir, v)) else {
        let version = parameters.get("modelHashVersion").map(|v| v.to_string()).unwrap_or_default();
        return Err(refused(text!(
            "the run's modelHashVersion ${version} is not known: its model cannot be checked",
            version
        )));
    };
    if parameters.get("modelHash").and_then(|h| h.as_str()) != Some(&hash) {
        return Err(refused(text!("the model ${model} was changed after the run", model)));
    }
    let source = ModelView::new(&ir, Some(model)).map_err(|e| fail(coded(&e)))?;
    let c = Connection {
        input: learned.input.clone(),
        source: model.to_string(),
        symbol: learned.symbol.clone(),
    };
    // the sizes are those of the run, which this model checks when it runs
    if let Some(problem) = misfit(ec, (view, &source, view), "MmsmDiffsol", &c, true) {
        return Err(refused(problem));
    }
    let shape = result.get("shape").cloned().unwrap_or_else(|| serde_json::json!([]));
    if let Some(wanted) = other_axes(view, &learned.input, shape.as_array().map_or(0, Vec::len)) {
        return Err(refused(text!(
            "the shapes differ: ${from}, ${to}",
            from = shape.to_string(),
            to = wanted
        )));
    }
    let then: HashMap<String, Vec<String>> = parameters
        .get("inputs")
        .and_then(|i| i.as_object())
        .into_iter()
        .flatten()
        .filter_map(|(k, v)| {
            // names as they were given, and numbers as ModelView::settle_inputs names them
            let name = |n: &serde_json::Value| match n {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Number(x) => x.as_f64().map(|x| x.to_string()),
                _ => None,
            };
            let names: Option<Vec<String>> = v.as_array()?.iter().map(name).collect();
            Some((k.clone(), names?))
        })
        .collect();
    if let Some(problem) = other_members((&source, &then, &learned.symbol), (view, &inputs.sets, &learned.input)) {
        return Err(refused(problem));
    }
    read(
        conf,
        &one,
        &|entity, key, id, fields| rows(&facade, 1, entity, key, &[id.to_string()], fields),
        result,
    )?
    .ok_or_else(|| refused(text!("its values are not those that the run wrote, or not there")))
}

/// The shape of the input `symbol`, as its record says it, when it has another number of axes than `axes`.
fn other_axes(view: &ModelView<'_>, symbol: &str, axes: usize) -> Option<String> {
    let s = view.symbol(symbol)?;
    let record = view.record(&s.entity, &s.record)?;
    let field = |f: &str| record.get(f).cloned().unwrap_or_default();
    let (wanted, shape) = match s.entity.as_str() {
        "moqui.math.Parameter" => (0, "[]".to_string()),
        "moqui.math.Vector" => (1, format!("[{}]", field("dimension"))),
        "moqui.math.Matrix" => (2, format!("[{},{}]", field("rows"), field("cols"))),
        _ => (field("rank").parse().ok()?, field("shape")),
    };
    (wanted != axes).then_some(shape)
}

pub(crate) type Members<'a> = (&'a ModelView<'a>, &'a HashMap<String, Vec<String>>, &'a str);

/// The first set of an axis whose members, or their order, are not the same at the run and now: a coefficient would
/// go to another feature.
pub(crate) fn other_members(then: Members<'_>, now: Members<'_>) -> Option<Text> {
    other_members_known(then, now, false)
}

/// [`other_members`]; with `known_only`, an axis whose members one side does not know yet (a set the run derives, or
/// one the caller gives later), or with a set on one side only, is left to the run instead of refused.
/// For each axis of a symbol: none without a set, else the set and its members, none when they are not known.
fn axis_members((view, given, symbol): Members<'_>) -> Vec<Option<(String, Option<Vec<String>>)>> {
    let Some(s) = view.symbol(symbol).filter(|s| s.entity == "moqui.math.Tensor") else {
        return Vec::new();
    };
    let members = |set: String| {
        let name = view.set_name(&set);
        let members = given.get(&name).cloned().or_else(|| view.set_members(&set));
        (name, members)
    };
    view.axis_sets(&s.record).into_iter().map(|a| a.map(members)).collect()
}

/// One word for each of the `count` axes of a connection (Language.md 11.7): `named` when both sides know the members
/// of a set on it, which `other_members_known` compared, `positional` when only its place was.
pub(crate) fn axis_words(then: Members<'_>, now: Members<'_>, count: usize) -> Vec<&'static str> {
    let (then, now) = (axis_members(then), axis_members(now));
    let known = |axes: &[Option<(String, Option<Vec<String>>)>], k: usize| matches!(axes.get(k), Some(Some((_, Some(_)))));
    (0..count).map(|k| if known(&then, k) && known(&now, k) { "named" } else { "positional" }).collect()
}

pub(crate) fn other_members_known(then: Members<'_>, now: Members<'_>, known_only: bool) -> Option<Text> {
    axis_members(then).into_iter().zip(axis_members(now)).find_map(|(then, now)| {
        // an axis with a set on one side only, or whose members one side does not know, is not the same axis
        let (then, set, now) = match (then, now) {
            (None, None) => return None,
            (Some((_, Some(then))), Some((set, Some(now)))) => (then, set, now),
            // an axis whose members one side does not know yet, or that has no set on one side (positional), is the run's
            (Some((_, None)) | None, _) | (_, Some((_, None)) | None) if known_only => return None,
            (then, now) => {
                let set = then.or(now).map(|(s, _)| s).unwrap_or_default();
                return Some(text!(
                    "the members of ${set} are not known at the run and now: they are to be the same",
                    set
                ));
            }
        };
        let at = (0..then.len().max(now.len())).find(|i| then.get(*i) != now.get(*i))?;
        let name = |m: &[String]| m.get(at).cloned().unwrap_or_else(|| "—".into());
        Some(text!(
            "the member ${n} of ${set} was ${was} and is ${is}: the members are to be the same, in the same order",
            n = at + 1,
            set,
            was = name(&then),
            is = name(&now)
        ))
    })
}

/// The array or the number of a run's result, from its components or its file; `None` when they are not all there.
#[allow(clippy::type_complexity)]
fn read(
    conf: &MathConf,
    one: &dyn Fn(&str, &str, &str, &[&str]) -> Result<Option<Row>, LibError>,
    all: &dyn Fn(&str, &str, &str, &[&str]) -> Result<Vec<Row>, LibError>,
    result: &serde_json::Map<String, serde_json::Value>,
) -> Result<Option<TensorData>, LibError> {
    let number = |row: &Row, field: &str| row.get(field).and_then(stored_f64);
    let shape: Vec<usize> = result
        .get("shape")
        .and_then(|s| s.as_array())
        .map(|s| s.iter().filter_map(|n| n.as_u64().map(|n| n as usize)).collect())
        .unwrap_or_default();
    let id_of = |field: &str| result.get(field).and_then(|v| v.as_str());
    if let Some(id) = id_of("parameterId") {
        let row = one("moqui.math.Parameter", "parameterId", id, &["numericValue"])?;
        return Ok(row.and_then(|r| number(&r, "numericValue")).map(|x| TensorData {
            shape: Vec::new(),
            data: vec![x],
            imaginary: None,
        }));
    }
    let entities = ["moqui.math.Vector", "moqui.math.Matrix", "moqui.math.Tensor"];
    let Some((kind, id)) = entities
        .iter()
        .map(|e| crate::results::kind_of(e))
        .find_map(|k| Some((k, id_of(k.id)?)))
    else {
        return Ok(None);
    };
    if let Some((entity, _)) = kind.content
        && let Some(file) = one(entity, kind.id, id, &["contentLocation", "arrayChecksum", "contentTypeEnumId", "manifestLocation"])?
    {
        let location = text_of(&file, "contentLocation").unwrap_or_default();
        let path = crate::path_guard::resolve_under_root(&conf.run_root, location)?;
        let bytes = crate::contents::read_at_most(&path, conf.max_tensor_bytes)
            .map_err(|e| LibError::new(format!("{location}: {e}")))?
            .map_err(|size| {
                LibError::new(format!(
                    "{location}: {size} bytes beyond max-tensor-bytes ({})",
                    conf.max_tensor_bytes
                ))
            })?;
        if text_of(&file, "arrayChecksum") != Some(&format!("sha256:{}", sha256_hex(&bytes))) {
            return Ok(None);
        }
        if text_of(&file, "contentTypeEnumId") == Some("TCntBoolBitmap") {
            // a boolean result (BM5): its manifest beside it, the buffer read by the checks of the contract; what does
            // not pass them is not the run's value
            let Some(side) = text_of(&file, "manifestLocation") else { return Ok(None) };
            let side_path = crate::path_guard::resolve_under_root(&conf.run_root, side)?;
            let Ok(Ok(side_bytes)) = crate::contents::read_at_most(&side_path, conf.max_tensor_bytes) else { return Ok(None) };
            let Ok(manifest) = serde_json::from_slice::<serde_json::Value>(&side_bytes) else { return Ok(None) };
            let Ok(array) = math_engines::boolean::BoolArray::decode(&manifest, &bytes, None, conf.max_tensor_bytes as u64) else {
                return Ok(None);
            };
            if array.shape() != shape.as_slice() {
                return Ok(None);
            }
            let data = array.to_bools().into_iter().map(|b| if b { 1.0 } else { 0.0 }).collect();
            return Ok(Some(TensorData { shape, data, imaginary: None }));
        }
        return math_engines::tensor::read_npy(&bytes)
            .map(Some)
            .map_err(|e| LibError::new(format!("{location}: {e}")));
    }
    let index: &[&str] = match kind.entity {
        "moqui.math.Vector" => &["dimensionIndex"],
        "moqui.math.Matrix" => &["rowIndex", "colIndex"],
        _ => &["linearIndex"],
    };
    let size: usize = shape.iter().product();
    let mut data = vec![None; size];
    let mut imaginary: Option<Vec<f64>> = None;
    let (entity, _) = kind.components.expect("an array has components");
    let fields = [&["realValue", "imaginaryValue"][..], index].concat();
    for row in all(entity, kind.id, id, &fields)? {
        let place: Option<Vec<usize>> = index
            .iter()
            .map(|f| whole(&row, f).and_then(|i| usize::try_from(i).ok()))
            .collect();
        let at = match place.as_deref() {
            Some([i]) => *i,
            Some([i, j]) => i * shape.get(1).copied().unwrap_or(0) + j,
            _ => return Ok(None),
        };
        let Some(slot) = data.get_mut(at) else { return Ok(None) };
        *slot = number(&row, "realValue");
        if let Some(y) = number(&row, "imaginaryValue") {
            imaginary.get_or_insert_with(|| vec![0.0; size])[at] = y;
        }
    }
    Ok(data
        .into_iter()
        .collect::<Option<Vec<f64>>>()
        .map(|data| TensorData { shape, data, imaginary }))
}
