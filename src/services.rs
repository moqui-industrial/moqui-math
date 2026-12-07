//! Native `type="rust"` service implementations for `moqui.math.MathServices.*`.

use crate::conf::MathConf;
use crate::path_guard::resolve_under_root;
use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Diagnostic, Options, translate};
use moqui_core::context::{Error, ExecutionContext};
use moqui_core::native::{NativeRegistry, Parameters, ServiceInfo};
use moqui_lib::error::Error as LibError;
use moqui_lib::object::{Value, ValueMap};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub(crate) fn register(registry: &mut NativeRegistry) -> Result<(), Error> {
    registry.service_function(moqui_core::service_location!(check_math), check_math)?;
    registry.service_function(moqui_core::service_location!(translate_math), translate_math)?;
    registry.service_function(moqui_core::service_location!(load_math), load_math)?;
    registry.service_function(moqui_core::service_location!(run_math_model), run_math_model)?;
    registry.service_function(moqui_core::service_location!(read_math_model), read_math_model)?;
    registry.service_function(
        moqui_core::service_location!(get_provider_status),
        get_provider_status,
    )
}

fn require_permission(perm: &str) -> Result<(), LibError> {
    let allowed = moqui_core::user::has_permission(perm)
        .map_err(|e| LibError::new(format!("permission check failed for {perm}: {e}")))?;
    if !allowed {
        return Err(LibError::new(format!(
            "User lacks required permission {perm}"
        )));
    }
    Ok(())
}

fn component_dir(ec: &ExecutionContext) -> PathBuf {
    let runtime = ec.factory().runtime_dir();
    let addon = runtime.join("components/addon/moqui-math");
    if addon.is_dir() {
        return addon;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_source(
    ec: &ExecutionContext,
    parameters: &Parameters,
    allow_model_id: bool,
) -> Result<(String, String), LibError> {
    let text = parameters
        .get("text")
        .and_then(|v| match v {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            _ => None,
        });
    let location = parameters
        .get("location")
        .and_then(|v| match v {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            _ => None,
        });
    let model_id = parameters
        .get("mathModelId")
        .and_then(|v| match v {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            _ => None,
        });

    let count = text.is_some() as u8 + location.is_some() as u8 + (allow_model_id && model_id.is_some()) as u8;
    if count != 1 {
        return Err(LibError::new(if allow_model_id {
            "exactly one of `text`, `location`, or `mathModelId` must be provided"
        } else {
            "exactly one of `text` or `location` must be provided"
        }));
    }

    if let Some(t) = text {
        return Ok((t, "<inline>.math".to_string()));
    }
    if let Some(loc) = location {
        if let Some(rest) = loc.strip_prefix("component://moqui-math/") {
            let root = component_dir(ec);
            let resolved = resolve_under_root(&root, rest)?;
            let content = std::fs::read_to_string(&resolved)
                .map_err(|e| LibError::new(format!("failed to read `{loc}`: {e}")))?;
            return Ok((content, loc));
        }
        let data_root = ec.factory().runtime_dir().join("math/data");
        std::fs::create_dir_all(&data_root)
            .map_err(|e| LibError::new(format!("cannot initialize data-root: {e}")))?;
        let resolved = resolve_under_root(&data_root, &loc)?;
        let content = std::fs::read_to_string(&resolved)
            .map_err(|e| LibError::new(format!("failed to read `{loc}`: {e}")))?;
        return Ok((content, loc));
    }
    Err(LibError::new("mathModelId lookup requires persisted model"))
}

fn diags_to_value(diags: &[Diagnostic]) -> Value {
    let items: Vec<Value> = diags
        .iter()
        .map(|d| {
            let mut m = ValueMap::default();
            m.insert("code".to_string(), Value::String(d.code.to_string()));
            m.insert("file".to_string(), Value::String(d.file.clone()));
            m.insert("line".to_string(), Value::I64(d.line as i64));
            m.insert("col".to_string(), Value::I64(d.col as i64));
            m.insert("message".to_string(), Value::String(d.message.clone()));
            Value::Map(m)
        })
        .collect();
    Value::List(items)
}

pub fn check_math(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let (src, file) = read_source(ec, parameters, false)?;
    let vocab = SeedVocabulary::load_from_component_dir(&component_dir(ec))
        .map_err(LibError::new)?;
    let (stored, _) = stored_sources(ec, &src, &file)?;
    let opts = Options { stored, ..Default::default() };
    let diags = translate(&src, &file, &vocab, &opts).err().unwrap_or_default();
    let mut out = Parameters::new();
    out.insert("valid".to_string(), Value::Bool(diags.is_empty()));
    out.insert("diagnostics".to_string(), diags_to_value(&diags));
    Ok(out)
}

pub fn translate_math(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_EDIT")?;
    let (src, file) = read_source(ec, parameters, false)?;
    let vocab = SeedVocabulary::load_from_component_dir(&component_dir(ec))
        .map_err(LibError::new)?;
    let opts = translation_options(ec, &src, &file, false)?;
    match translate(&src, &file, &vocab, &opts) {
        Ok(tr) => {
            let mut out = Parameters::new();
            out.insert("xmlText".to_string(), Value::String(tr.xml));
            let sm: ValueMap = tr
                .source_map
                .entries
                .into_iter()
                .map(|(k, v)| (k, Value::String(v)))
                .collect();
            out.insert("sourceMap".to_string(), Value::Map(sm));
            out.insert(
                "defs".to_string(),
                Value::List(tr.defs.into_iter().map(Value::String).collect()),
            );
            out.insert(
                "models".to_string(),
                Value::List(tr.models.into_iter().map(Value::String).collect()),
            );
            out.insert("diagnostics".to_string(), Value::List(Vec::new()));
            Ok(out)
        }
        Err(diags) => {
            let mut out = Parameters::new();
            out.insert("diagnostics".to_string(), diags_to_value(&diags));
            Err(LibError::new(
                diags
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join("; "),
            ))
        }
    }
}

/// Sources from the database as (location, text), and the definitions that are not there.
type StoredSources = (Vec<(String, String)>, Vec<String>);

/// Where `persist` keeps the source of each definition (Language.md 11.4).
pub(crate) const DEFINITION_SOURCES: &str = "dbresource://math/defs/";

/// The sources of the definitions the models of `src` name and `src` does not have, from the database (Language.md
/// 11.4), checked against their `contentHash`; and the names of those that are not there.
fn stored_sources(ec: &ExecutionContext, src: &str, file: &str) -> Result<StoredSources, LibError> {
    let missing = math_lang::missing_definitions(src, file);
    if missing.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let (mut found, mut absent) = (Vec::new(), Vec::new());
    for def in missing {
        let id = math_lang::ids::fit_moqui_id(&format!("{def}_Source"));
        let content = facade
            .find("moqui.math.MathModelDefContent")?
            .condition(moqui_core::entity::Condition::equals("mathModelDefContentId", Value::string(&id)))
            .use_cache(false)
            .list()?;
        let Some(content) = content.iter().next() else {
            absent.push(def);
            continue;
        };
        let text = |f: &str| content.get(f).and_then(Value::as_str).unwrap_or_default().to_string();
        let (location, hash) = (text("contentLocation"), text("contentHash"));
        let bytes = if location.starts_with("dbresource://") { facade.read_db_resource_bytes(&location)? } else { None };
        let source = bytes.and_then(|b| String::from_utf8(b).ok()).unwrap_or_default();
        if format!("sha256:{}", sha256_hex(source.as_bytes())) != hash {
            return Err(LibError::new(format!(
                "il sorgente di {def} in {location} non corrisponde al suo contentHash ({hash}): \
                 salvalo di nuovo con persist=true, replace=true"
            )));
        }
        found.push((location, source));
    }
    Ok((found, absent))
}

/// The options of a translation: the definitions from the database and, when it is persisted, where their sources go.
fn translation_options(ec: &ExecutionContext, src: &str, file: &str, persist: bool) -> Result<Options, LibError> {
    let (stored, absent) = stored_sources(ec, src, file)?;
    if let Some(def) = absent.first() {
        return Err(LibError::new(format!("definizione {def} non trovata: né nel testo né nel database")));
    }
    Ok(Options {
        stored,
        definition_location: persist.then(|| DEFINITION_SOURCES.to_string()),
        ..Default::default()
    })
}

fn translation_error(diags: &[Diagnostic]) -> LibError {
    LibError::new(diags.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("; "))
}

fn flag(parameters: &Parameters, name: &str) -> bool {
    matches!(parameters.get(name), Some(Value::Bool(true)))
}

/// `persist` and `replace` of a call (Language.md 11.1): writing needs MATH_MODEL_EDIT, and `replace` alone is an
/// error.
fn writing(parameters: &Parameters) -> Result<(bool, bool), LibError> {
    let (persist, replace) = (flag(parameters, "persist"), flag(parameters, "replace"));
    if replace && !persist {
        return Err(LibError::new("replace=true senza persist=true: una chiamata che non scrive non sostituisce nulla"));
    }
    if persist {
        require_permission("MATH_MODEL_EDIT")?;
    }
    Ok((persist, replace))
}

/// The directory of a run that writes no `MathModelRun` (Language.md 11.1): `tmp-<uuid>`.
fn tmp_run_id() -> String {
    use std::hash::BuildHasher;
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let a = std::collections::hash_map::RandomState::new().hash_one((nanos, std::process::id()));
    let b = std::collections::hash_map::RandomState::new().hash_one((a, std::thread::current().id()));
    let h = format!("{a:016x}{b:016x}");
    format!("tmp-{}-{}-4{}-{}-{}", &h[0..8], &h[8..12], &h[13..16], &h[16..20], &h[20..32])
}

pub fn load_math(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let (persist, replace) = writing(parameters)?;
    let (src, file) = read_source(ec, parameters, false)?;
    let vocab = SeedVocabulary::load_from_component_dir(&component_dir(ec))
        .map_err(LibError::new)?;
    let opts = translation_options(ec, &src, &file, persist)?;
    let tr = translate(&src, &file, &vocab, &opts).map_err(|d| translation_error(&d))?;
    // what is written, in the form read#MathModel reads it back (Language.md 11.5)
    let canonical = translation_ir(&tr)?.canonical_json();
    if persist {
        let _authz = ec.disable_authz();
        let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
        let dir = component_dir(ec);
        crate::persist::write_translation(&facade, &dir, &src, &tr, &file, replace, || Ok(()))?;
    }
    let mut out = Parameters::new();
    out.insert(
        "mathModelDefIds".to_string(),
        Value::List(tr.defs.into_iter().map(Value::String).collect()),
    );
    out.insert(
        "mathModelIds".to_string(),
        Value::List(tr.models.into_iter().map(Value::String).collect()),
    );
    out.insert("diagnostics".to_string(), Value::List(Vec::new()));
    out.insert("canonical".to_string(), Value::String(canonical));
    Ok(out)
}

/// What `MathModelRun.errors` keeps of a run error with a code (Language.md 10): `{"code", "message", "at"}`; an
/// error without a code is kept as its text.
fn stored_error(err: &MathError, source_map: Option<&BTreeMap<String, String>>) -> String {
    match err.code {
        Some(code) => {
            let mut j = serde_json::json!({ "code": code, "message": err.message });
            match (source_map, &err.record) {
                (Some(map), Some(r)) => {
                    if let Some(at) = map.get(r) {
                        j["at"] = serde_json::Value::String(at.clone());
                    }
                }
                // a stored model's records have no .math place: the record in its stead (Language.md 11.5)
                (None, Some(r)) => j["record"] = serde_json::Value::String(r.clone()),
                _ => {}
            }
            j.to_string()
        }
        None => placed(err, source_map),
    }
}

/// [`located`] for a run from text; for a stored model (`None`), the record in place of the .math place:
/// `<record>: E0xx: …` (Language.md 11.5).
fn placed(err: &MathError, source_map: Option<&BTreeMap<String, String>>) -> String {
    match (source_map, &err.record) {
        (Some(map), _) => located(err, map),
        (None, Some(r)) => format!("{r}: {err}"),
        (None, None) => err.to_string(),
    }
}

/// The IR of a translation, with the definitions it took from the database (Language.md 11.4).
fn translation_ir(tr: &math_lang::Translation) -> Result<MathIr, LibError> {
    let mut ir = MathIr::from_seed_xml(&tr.xml).map_err(LibError::new)?;
    for part in &tr.stored_xml {
        for (entity, recs) in MathIr::from_seed_xml(part).map_err(LibError::new)?.entities {
            for (key, attrs) in recs {
                ir.insert_record(entity.clone(), key, attrs);
            }
        }
    }
    Ok(ir)
}

/// A stored model as the database has it now (Language.md 11.5); `E016` when there is none.
fn stored_model(ec: &ExecutionContext, model_id: &str) -> Result<MathIr, LibError> {
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    match crate::persist::read_model(&facade, &component_dir(ec), model_id)? {
        Some(ir) => Ok(ir),
        None => Err(LibError::new(
            MathError { message: format!("mathModelId {model_id} non trovato"), record: None, code: Some("E016") }
                .to_string(),
        )),
    }
}

/// `read#MathModel`: a stored model's closure as seed XML and in canonical form (Language.md 11.5).
pub fn read_math_model(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let id = match parameters.get("mathModelId") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => return Err(LibError::new("mathModelId is required")),
    };
    let ir = stored_model(ec, &id)?;
    let mut out = Parameters::new();
    out.insert("xmlText".to_string(), Value::String(ir.to_seed_xml()));
    out.insert("canonical".to_string(), Value::String(ir.canonical_json()));
    Ok(out)
}

/// The `.math` place of a record (`file:line:col`), through the translation's source map, then the error with its
/// code (`E005: …`, Language.md 10).
fn located(err: &MathError, source_map: &BTreeMap<String, String>) -> String {
    match err.record.as_ref().and_then(|r| source_map.get(r)) {
        Some(at) => format!("{at}: {err}"),
        None => err.to_string(),
    }
}

fn to_f64(v: &Value) -> Option<f64> {
    match v {
        Value::I32(i) => Some(f64::from(*i)),
        Value::I64(i) => Some(*i as f64),
        Value::F64(f) => Some(*f),
        Value::Decimal(d) => d.to_string().parse().ok(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// A map by member name, nested one level per axis: each number with the members that lead to it.
fn keyed(v: &Value, path: &mut Vec<String>, out: &mut Vec<(Vec<String>, f64)>, name: &str) -> Result<(), String> {
    match v {
        Value::Map(m) if !m.is_empty() => {
            for (k, x) in m {
                path.push(k.clone());
                keyed(x, path, out, name)?;
                path.pop();
            }
            Ok(())
        }
        _ => match to_f64(v) {
            Some(x) if !path.is_empty() => {
                out.push((path.clone(), x));
                Ok(())
            }
            _ => Err(format!(
                "inputs.{name}: una mappa per membro vuole numeri o mappe di numeri ({})",
                path.join(".")
            )),
        },
    }
}

/// A number, a list or a list of lists: its shape and its elements, row-major.
fn numeric(v: &Value, name: &str) -> Result<TensorData, String> {
    if let Some(x) = to_f64(v) {
        return Ok(TensorData { shape: Vec::new(), data: vec![x] });
    }
    let Value::List(items) = v else {
        return Err(format!("inputs.{name}: atteso un numero, una lista o una lista di liste"));
    };
    let parts: Vec<TensorData> = items.iter().map(|i| numeric(i, name)).collect::<Result<_, _>>()?;
    let inner = parts.first().map(|p| p.shape.clone()).unwrap_or_default();
    if parts.iter().any(|p| p.shape != inner) {
        return Err(format!("inputs.{name}: righe di lunghezza diversa"));
    }
    let mut shape = vec![parts.len()];
    shape.extend(inner);
    Ok(TensorData { shape, data: parts.into_iter().flat_map(|p| p.data).collect() })
}

/// The caller's `inputs` (T4.2–T4.3): numbers, lists, lists of lists, set members (lists of names) and
/// `{location}` of a `.npy` under `data-root`.
fn read_inputs(parameters: &Parameters, conf: &MathConf) -> Result<Inputs, LibError> {
    let mut inputs = Inputs::default();
    let Some(Value::Map(map)) = parameters.get("inputs") else {
        return Ok(inputs);
    };
    for (name, v) in map {
        match v {
            Value::List(items) if !items.is_empty() && items.iter().all(|i| matches!(i, Value::String(s) if s.trim().parse::<f64>().is_err())) => {
                inputs.sets.insert(
                    name.clone(),
                    items.iter().filter_map(|i| i.as_str().map(str::to_string)).collect(),
                );
            }
            // data on sets by member name: {"standard": 40} or {"machineA": {"standard": 2}} (Language.md 3.4)
            Value::Map(m) if !m.contains_key("location") => {
                let mut entries = Vec::new();
                keyed(v, &mut Vec::new(), &mut entries, name).map_err(LibError::new)?;
                inputs.keyed.insert(name.clone(), entries);
            }
            Value::Map(m) => {
                let loc = m
                    .get("location")
                    .and_then(Value::as_str)
                    .ok_or_else(|| LibError::new(format!("inputs.{name}: una mappa deve avere location")))?;
                std::fs::create_dir_all(&conf.data_root)
                    .map_err(|e| LibError::new(format!("data-root non utilizzabile: {e}")))?;
                let path = resolve_under_root(&conf.data_root, loc)?;
                let bytes = std::fs::read(&path).map_err(|e| LibError::new(format!("inputs.{name}: {loc}: {e}")))?;
                if bytes.len() > conf.max_tensor_bytes {
                    return Err(LibError::new(format!(
                        "inputs.{name}: {} byte oltre max-tensor-bytes ({})",
                        bytes.len(),
                        conf.max_tensor_bytes
                    )));
                }
                let t = math_engines::tensor::read_npy(&bytes).map_err(|e| LibError::new(format!("inputs.{name}: {e}")))?;
                inputs.tensors.insert(name.clone(), t);
            }
            _ => {
                inputs.tensors.insert(name.clone(), numeric(v, name).map_err(LibError::new)?);
            }
        }
    }
    Ok(inputs)
}

/// A result as the caller gets it: a number, a list or nested lists.
fn tensor_value(t: &TensorData) -> Value {
    fn nest(shape: &[usize], data: &[f64]) -> Value {
        match shape {
            [] => Value::F64(data[0]),
            [_] => Value::List(data.iter().map(|x| Value::F64(*x)).collect()),
            [n, rest @ ..] => {
                let step: usize = rest.iter().product();
                Value::List((0..*n).map(|i| nest(rest, &data[i * step..(i + 1) * step])).collect())
            }
        }
    }
    if t.data.is_empty() {
        return Value::List(Vec::new());
    }
    nest(&t.shape, &t.data)
}

/// Bytes of a little-endian `f8` `.npy` file.
fn npy_bytes(t: &TensorData) -> Vec<u8> {
    math_engines::tensor::write_npy(t)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    let digest = sha2::Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Results up to this size go back in `results`; larger ones as a file of the run (docs/Services.md).
const INLINE_RESULT_BYTES: usize = 64 * 1024;

fn now() -> Value {
    Value::Timestamp(jiff::Timestamp::now())
}

/// One committed write: the run's records stay when the run fails.
fn write_value(ec: &ExecutionContext, entity: &str, fields: &[(&str, Value)], sequenced: bool) -> Result<String, LibError> {
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let tx = facade.transactions_for(entity)?.scope(None)?;
    let mut row = facade.make_value(entity)?;
    if sequenced {
        row.set_sequenced_id_primary(&facade)?;
    }
    for (f, v) in fields {
        row.set(*f, v.clone());
    }
    row.create_or_update(&facade)?;
    tx.commit()?;
    let pk = row.get(match entity {
        "moqui.math.MathModelRun" => "mathModelRunId",
        "moqui.math.MathModelEvent" => "mathModelEventId",
        _ => "",
    });
    Ok(pk.and_then(Value::as_str).unwrap_or_default().to_string())
}

/// A state of a run, as a `MathModelEvent` (the `MathModelRun` has no status field: D2).
fn run_event(ec: &ExecutionContext, run_id: &str, seq: i64, event: &str, name: &str, payload: &str) -> Result<(), LibError> {
    write_value(
        ec,
        "moqui.math.MathModelEvent",
        &[
            ("mathModelRunId", Value::string(run_id)),
            ("eventTypeEnumId", Value::string(event)),
            ("eventTimestamp", now()),
            ("eventName", Value::string(name)),
            ("eventPayload", Value::string(payload)),
            ("sequenceNum", Value::I64(seq)),
        ],
        true,
    )?;
    Ok(())
}

/// Closes a run: end, duration, state and message.
fn finish_run(
    ec: &ExecutionContext,
    run_id: &str,
    started: Instant,
    event: &str,
    // the error's text and, when it differs, what MathModelRun.errors keeps (Language.md 10)
    error: Option<(&str, Option<&str>)>,
    messages: &str,
    results: Option<&str>,
) -> Result<(), LibError> {
    let mut fields = vec![
        ("mathModelRunId", Value::string(run_id)),
        ("endDate", now()),
        ("runningTimeMillis", Value::F64(started.elapsed().as_secs_f64() * 1000.0)),
        ("hasError", Value::string(if error.is_some() { "Y" } else { "N" })),
        ("messages", Value::string(messages)),
    ];
    if let Some((text, stored)) = error {
        fields.push(("errors", Value::string(stored.unwrap_or(text))));
    }
    if let Some(r) = results {
        fields.push(("results", Value::string(r)));
    }
    write_value(ec, "moqui.math.MathModelRun", &fields, false)?;
    let state = match event {
        "MmetCompleted" => "completata",
        "MmetTimeout" => "timeout",
        "MmetCancelled" => "cancellata",
        _ => "fallita",
    };
    run_event(ec, run_id, 2, event, state, error.map_or(messages, |(text, _)| text))
}

/// The engine of a model's method from `<method-engine>` (D13), and where it runs: the server's registry, else the
/// worker when it offers it. Anything else is an error that names the engine and the alternatives.
fn choose_engine(
    conf: &MathConf,
    method: &str,
    registry: &math_engines::ProviderRegistry,
) -> Result<(String, bool), String> {
    let worker = crate::worker_supervisor::worker_engines(conf);
    let available = |engine: &str| registry.get(engine).is_some() || worker.as_ref().is_ok_and(|w| w.iter().any(|e| e == engine));
    let alternatives = || {
        let alts: Vec<String> = conf
            .method_engine
            .iter()
            .filter(|(m, e)| m != method && available(e))
            .map(|(m, e)| format!("{m} ({e})"))
            .collect();
        if alts.is_empty() { "nessuna".to_string() } else { alts.join(", ") }
    };
    let engine = conf
        .engine_for(method)
        .map_err(|e| format!("{e}; metodi con un'engine disponibile: {}", alternatives()))?;
    if registry.get(engine).is_some() {
        return Ok((engine.to_string(), false));
    }
    match &worker {
        Ok(engines) if engines.iter().any(|e| e == engine) => Ok((engine.to_string(), true)),
        Ok(_) => Err(format!(
            "engine {engine} (metodo {method}) non disponibile: né il server né il worker la offrono; alternative: {}",
            alternatives()
        )),
        Err(why) => Err(format!(
            "engine {engine} (metodo {method}) non disponibile: {why}; alternative: {}",
            alternatives()
        )),
    }
}

/// The seed's `ParameterDef` defaults, by id (ADR 0007): engines read them, never a literal of their own.
fn seed_defaults(vocab: &SeedVocabulary) -> HashMap<String, f64> {
    vocab.parameter_defaults()
}

/// Why a plan gave no outputs.
#[derive(Debug)]
enum Stopped {
    Failed(MathError),
    Timeout,
}

/// Runs a plan on its own thread and waits at most `limit`; past it the plan is told to stop and its outputs, if any
/// come later, are dropped (T4.6: no partial result).
fn execute_with_timeout(
    mut plan: Box<dyn math_engines::Plan>,
    inputs: Inputs,
    budget: RunBudget,
    limit: Duration,
    run_id: &str,
) -> Result<Outputs, Stopped> {
    let stop = budget.stop.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name(format!("math-run-{run_id}"))
        .spawn(move || {
            let _ = tx.send(plan.execute(&inputs, &budget));
        })
        .map_err(|e| Stopped::Failed(MathError::new(format!("thread della run: {e}"))))?;
    match rx.recv_timeout(limit) {
        Ok(r) => r.map_err(Stopped::Failed),
        Err(_) => {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            Err(Stopped::Timeout)
        }
    }
}

pub fn run_math_model(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    // a stored model (Language.md 11.5): read from the database, its run always recorded, no text to write
    let stored_id = match parameters.get("mathModelId") {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    };
    let (persist, replace) = match &stored_id {
        Some(_) if flag(parameters, "replace") => {
            return Err(LibError::new("replace=true con mathModelId: non c'è un testo da scrivere"));
        }
        Some(_) => (false, false),
        None => writing(parameters)?,
    };
    if matches!(parameters.get("async"), Some(Value::Bool(true))) {
        return Err(LibError::new("run#MathModel con async=true non è ancora implementato (T4.6): usare async=false"));
    }
    let conf = MathConf::load(ec).map_err(LibError::new)?;
    let vocab = SeedVocabulary::load_from_component_dir(&component_dir(ec)).map_err(LibError::new)?;
    let (ir, text, smap) = match &stored_id {
        Some(id) => {
            if ["text", "location"].iter().any(|n| matches!(parameters.get(*n), Some(Value::String(s)) if !s.is_empty())) {
                return Err(LibError::new("exactly one of `text`, `location`, or `mathModelId` must be provided"));
            }
            (stored_model(ec, id)?, None, None)
        }
        None => {
            let (src, file) = read_source(ec, parameters, true)?;
            let opts = translation_options(ec, &src, &file, persist)?;
            let tr = translate(&src, &file, &vocab, &opts).map_err(|d| translation_error(&d))?;
            // the model with its definition, also when the definition comes from the database (Language.md 11.4)
            let ir = translation_ir(&tr)?;
            let mut smap = tr.source_map.entries.clone();
            smap.extend(tr.stored_map.entries.clone());
            (ir, Some((src, file, tr)), Some(smap))
        }
    };
    let smap = smap.as_ref();
    let fail = |e: MathError| LibError::new(placed(&e, smap));

    let mut view = ModelView::new(&ir, stored_id.as_deref()).map_err(fail)?;
    // the structure before the engine: E010–E018 (Language.md 10)
    math_engines::check::structure(&view).map_err(fail)?;
    // a model without `solved by` is evaluated directly (Language.md 8.6)
    let method = view.method.clone().unwrap_or_else(|| "MmsmDirect".to_string());
    let registry = crate::engines::registry();
    let (engine, in_worker) = choose_engine(&conf, &method, &registry).map_err(LibError::new)?;

    let inputs = read_inputs(parameters, &conf)?;
    view.bind_inputs(&inputs).map_err(fail)?;
    let outputs: Vec<String> = match parameters.get("outputs") {
        Some(Value::List(l)) => l.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        _ => Vec::new(),
    };
    for o in &outputs {
        if view.symbol(o).is_none() && o != "objective" {
            return Err(fail(MathError::at(format!("output `{o}` non dichiarato in {}", view.def_id), &view.def_id)));
        }
    }
    let model_id = view.model_id.clone();
    let def_id = view.def_id.clone();
    let outputs = if outputs.is_empty() { math_engines::default_outputs(&view) } else { outputs };
    drop(view);

    let source_json = match (&stored_id, parameters.get("text"), &text) {
        (Some(id), _, _) => serde_json::json!({ "mathModelId": id }),
        (None, Some(Value::String(t)), _) if !t.is_empty() => serde_json::json!({ "text": t }),
        (None, _, Some((_, file, _))) => serde_json::json!({ "location": file }),
        _ => serde_json::Value::Null,
    };
    let run_parameters = serde_json::json!({
        "source": source_json,
        "method": method,
        "engine": engine,
        "outputs": outputs,
        "inputs": parameters.get("inputs").map(moqui_lib::json::to_json),
        // the source it ran, also after a replace (Language.md 11.1)
        "contentHash": ir
            .entities
            .get("moqui.math.MathModelDefContent")
            .into_iter()
            .flat_map(|m| m.values())
            .find(|a| a.get("mathModelDefId") == Some(&def_id))
            .and_then(|a| a.get("contentHash")),
    });
    let start_run = || {
        write_value(
            ec,
            "moqui.math.MathModelRun",
            &[
                ("mathModelId", Value::string(&model_id)),
                ("startTime", now()),
                ("parameters", Value::string(run_parameters.to_string())),
                ("messages", Value::string(format!("engine {engine}, metodo {method}: in corso"))),
            ],
            true,
        )
    };
    // with persist, the model and the run in one transaction (Language.md 11.3); a stored model's run is always
    // recorded (11.5); from text without persist, nothing is written
    let record_id = match (&text, persist) {
        (Some((src, file, tr)), true) => {
            let _authz = ec.disable_authz();
            let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
            let dir = component_dir(ec);
            Some(crate::persist::write_translation(&facade, &dir, src, tr, file, replace, start_run)?)
        }
        (None, _) => {
            let _authz = ec.disable_authz();
            Some(start_run()?)
        }
        (Some(_), false) => None,
    };
    if let Some(id) = &record_id {
        run_event(ec, id, 1, "MmetStart", "avviata", &format!("engine {engine}, metodo {method}"))?;
    }
    let recorded = record_id.is_some();
    let started = Instant::now();
    let run_id = record_id.clone().unwrap_or_else(tmp_run_id);
    // a failed run's text names the run when there is one (Language.md 10)
    let named = |message: &str| match &record_id {
        Some(id) => format!("run {id}: {message}"),
        None => message.to_string(),
    };
    // a run without a record keeps its directory only for the files of its results (Language.md 11.1)
    let tidy = |dir: &std::path::Path| {
        if record_id.is_none() {
            let _ = std::fs::remove_dir(dir);
        }
    };
    let run_dir = conf.run_root.join(&run_id);
    std::fs::create_dir_all(&run_dir).map_err(|e| LibError::new(format!("run-root non utilizzabile: {e}")))?;

    let request = math_engines::PlanRequest {
        model_id: Some(model_id.clone()),
        outputs: outputs.clone(),
        defaults: seed_defaults(&vocab),
    };
    let summary = format!("engine {engine}, metodo {method}");
    // a failed run: its text, its event and, for a run error with a code, what MathModelRun.errors keeps
    let diverged = |e: &MathError| (placed(e, smap), "MmetDiverged", e.code.map(|_| stored_error(e, smap)));
    let outcome = (|| -> Result<Outputs, (String, &'static str, Option<String>)> {
        if in_worker {
            // the worker's engine: Compile/Execute through the supervisor, files in the run's directory
            use crate::worker_supervisor::{Job, WorkerFailure};
            let sup = crate::worker_supervisor::supervisor(&conf).map_err(|m| (m, "MmetDiverged", None))?;
            let job = Job {
                plan_id: run_id.clone(),
                engine: engine.clone(),
                model_id: Some(model_id.clone()),
                ir: &ir,
                inputs: &inputs,
                outputs: &outputs,
                run_dir: &run_dir,
            };
            return sup.run(&job, Duration::from_secs(conf.max_run_seconds)).map_err(|f| match f {
                WorkerFailure::Timeout(_) => (
                    format!("timeout: la run ha superato max-run-seconds ({} s), worker terminato", conf.max_run_seconds),
                    "MmetTimeout",
                    None,
                ),
                WorkerFailure::Refused { message, transformation_id, .. } => {
                    diverged(&MathError { message, record: transformation_id, code: None })
                }
                other => (other.to_string(), "MmetDiverged", None),
            });
        }
        let provider = registry.get(&engine).expect("chosen from the registry");
        let plan = provider.compile(&ir, &request).map_err(|e| diverged(&e))?;
        let budget = RunBudget::new(conf.max_run_seconds, conf.max_tensor_bytes);
        match execute_with_timeout(plan, inputs, budget, Duration::from_secs(conf.max_run_seconds), &run_id) {
            Ok(out) => Ok(out),
            Err(Stopped::Failed(e)) => Err(diverged(&e)),
            Err(Stopped::Timeout) => Err((
                format!("timeout: la run ha superato max-run-seconds ({} s)", conf.max_run_seconds),
                "MmetTimeout",
                None,
            )),
        }
    })();
    let out = match outcome {
        Ok(out) => out,
        Err((message, event, stored)) => {
            if record_id.is_some() {
                finish_run(ec, &run_id, started, event, Some((&message, stored.as_deref())), &summary, None)?;
            }
            tidy(&run_dir);
            return Err(LibError::new(named(&message)));
        }
    };
    // never an empty result: every requested output is there, unless the solver proved there is no solution
    // (an infeasible or unsatisfiable model is an answer, with its status and no values)
    let no_solution = matches!(out.status.as_deref(), Some("Infeasible" | "Unbounded" | "Unsatisfiable"));
    if !no_solution && let Some(missing) = outputs.iter().find(|o| !out.tensors.contains_key(*o)) {
        let message = format!("output `{missing}` non prodotto da {engine}");
        if record_id.is_some() {
            finish_run(ec, &run_id, started, "MmetDiverged", Some((&message, None)), &summary, None)?;
        }
        tidy(&run_dir);
        return Err(LibError::new(named(&message)));
    }

    let mut results = ValueMap::default();
    let mut stored = serde_json::Map::new();
    // the outputs asked for (or the model's default ones) and the objective's value: what else the engine computed
    // on the way (the time samples of an ODE when only the states are asked) is not stored
    let mut names: Vec<&String> =
        out.tensors.keys().filter(|n| outputs.contains(n) || n.as_str() == "objective").collect();
    names.sort();
    for (n, name) in names.into_iter().enumerate() {
        let t = &out.tensors[name];
        let tensor_id = format!("{run_id}_Out_{}", n + 1);
        let shape = format!("[{}]", t.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","));
        // without persist the results are in the response only (Language.md 11.1)
        let write = |entity: &str, fields: &[(&str, Value)]| match recorded {
            true => write_value(ec, entity, fields, false).map(drop),
            false => Ok(()),
        };
        write(
            "moqui.math.Tensor",
            &[
                ("tensorId", Value::string(&tensor_id)),
                ("symbol", Value::string(name)),
                ("rank", Value::I64(t.shape.len() as i64)),
                ("shape", Value::string(&shape)),
                ("dataTypeEnumId", Value::string("DtFloat64")),
            ],
        )?;
        let bytes = t.data.len() * 8;
        if bytes <= INLINE_RESULT_BYTES {
            for (i, x) in t.data.iter().enumerate() {
                write(
                    "moqui.math.TensorElement",
                    &[
                        ("tensorElementId", Value::string(format!("{tensor_id}_{i}"))),
                        ("tensorId", Value::string(&tensor_id)),
                        ("elementTypeEnumId", Value::string("TctDense")),
                        ("linearIndex", Value::I64(i as i64)),
                        ("realValue", Value::F64(*x)),
                    ],
                )?;
            }
            results.insert(name.clone(), tensor_value(t));
        } else {
            let data = npy_bytes(t);
            let sha = sha256_hex(&data);
            let file_name = format!("{tensor_id}.npy");
            std::fs::write(run_dir.join(&file_name), &data)
                .map_err(|e| LibError::new(format!("risultato {name}: {e}")))?;
            let location = format!("{run_id}/{file_name}");
            write(
                "moqui.math.TensorContent",
                &[
                    ("tensorContentId", Value::string(&tensor_id)),
                    ("tensorId", Value::string(&tensor_id)),
                    ("contentLocation", Value::string(&location)),
                    ("contentTypeEnumId", Value::string("TCntNpy")),
                    ("arrayChecksum", Value::string(format!("sha256:{sha}"))),
                ],
            )?;
            let mut m = ValueMap::default();
            m.insert("location".into(), Value::string(&location));
            m.insert("shape".into(), Value::List(t.shape.iter().map(|d| Value::I64(*d as i64)).collect()));
            m.insert("dtype".into(), Value::string("float64"));
            m.insert("sha256".into(), Value::string(&sha));
            results.insert(name.clone(), Value::Map(m));
        }
        write(
            "moqui.math.MathModelData",
            &[
                ("mathModelDataId", Value::string(format!("{run_id}_Data_{}", n + 1))),
                ("mathModelId", Value::string(&model_id)),
                ("sequenceNum", Value::I64(n as i64 + 1)),
                ("dataTypeEnumId", Value::string("MmdtTensor")),
                ("purposeEnumId", Value::string("MmdpModelOutputs")),
                ("tensorId", Value::string(&tensor_id)),
                ("generatedByRunId", Value::string(&run_id)),
                ("fromDate", now()),
            ],
        )?;
        stored.insert(name.clone(), serde_json::json!({ "tensorId": tensor_id, "shape": t.shape }));
    }
    let mut messages = summary.clone();
    if let Some(st) = &out.status {
        messages.push_str(&format!("; stato del solutore {st}"));
    }
    for m in &out.messages {
        messages.push_str("; ");
        messages.push_str(m);
    }
    if recorded {
        let stored = serde_json::Value::Object(stored).to_string();
        finish_run(ec, &run_id, started, "MmetCompleted", None, &messages, Some(&stored))?;
    }

    tidy(&run_dir);
    let mut result = Parameters::new();
    result.insert("results".to_string(), Value::Map(results));
    if let Some(id) = &record_id {
        result.insert("mathModelRunId".to_string(), Value::string(id));
    }
    result.insert("engine".to_string(), Value::string(&engine));
    result.insert("status".to_string(), out.status.map_or(Value::Null, Value::String));
    result.insert("diagnostics".to_string(), Value::List(Vec::new()));
    Ok(result)
}

pub fn get_provider_status(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    _parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let conf = MathConf::load(ec).map_err(LibError::new)?;
    let registry = crate::engines::registry();
    let worker = crate::worker_supervisor::status(&conf);
    let mut engines = Vec::new();
    for p in registry.providers() {
        let mut m = ValueMap::default();
        m.insert("engine".into(), Value::string(p.engine()));
        m.insert("version".into(), Value::string(p.version()));
        m.insert("process".into(), Value::string("server"));
        m.insert(
            "capabilities".into(),
            Value::List(p.capabilities().iter().map(|c| Value::string(*c)).collect()),
        );
        engines.push(Value::Map(m));
    }
    for e in &worker.engines {
        let mut m = ValueMap::default();
        m.insert("engine".into(), Value::string(e));
        m.insert("process".into(), Value::string("worker"));
        engines.push(Value::Map(m));
    }
    let methods: Vec<Value> = conf
        .method_engine
        .iter()
        .map(|(method, engine)| {
            let mut m = ValueMap::default();
            m.insert("method".into(), Value::string(method));
            m.insert("engine".into(), Value::string(engine));
            let available = registry.get(engine).is_some() || worker.engines.iter().any(|w| w == engine);
            m.insert("available".into(), Value::Bool(available));
            Value::Map(m)
        })
        .collect();
    let mut ws = ValueMap::default();
    ws.insert("status".into(), Value::string(&worker.status));
    ws.insert("path".into(), Value::string(&worker.path));
    ws.insert("engines".into(), Value::List(worker.engines.iter().map(Value::string).collect()));
    let mut out = Parameters::new();
    out.insert("engines".to_string(), Value::List(engines));
    out.insert("methods".to_string(), Value::List(methods));
    out.insert("workerStatus".to_string(), Value::Map(ws));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plan that works until it is told to stop.
    struct Busy;

    impl math_engines::Plan for Busy {
        fn execute(&mut self, _inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
            loop {
                budget.check()?;
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    #[test]
    fn a_plan_over_its_limit_is_a_timeout_and_is_told_to_stop() {
        let budget = RunBudget::new(1, 1);
        let stop = budget.stop.clone();
        let r = execute_with_timeout(Box::new(Busy), Inputs::default(), budget, Duration::from_millis(50), "t");
        assert!(matches!(r, Err(Stopped::Timeout)), "{r:?}");
        assert!(stop.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn results_inline_or_npy_with_their_shape() {
        let t = TensorData { shape: vec![2, 2], data: vec![1., 2., 3., 4.] };
        let v = tensor_value(&t);
        assert_eq!(format!("{v:?}"), format!("{:?}", Value::List(vec![
            Value::List(vec![Value::F64(1.), Value::F64(2.)]),
            Value::List(vec![Value::F64(3.), Value::F64(4.)]),
        ])));
        let npy = npy_bytes(&t);
        assert_eq!(math_engines::tensor::read_npy(&npy).unwrap(), t);
        assert_eq!((npy.len() - 4 * 8) % 64, 0, "the header is padded to 64 bytes");
    }
}
