//! Native `type="rust"` service implementations for `moqui.math.MathServices.*`.

use crate::sampled::Part;
use crate::conf::MathConf;
use crate::l10n::{fail, localized};
use crate::path_guard::resolve_under_root;
use crate::results::Declared;
use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use math_engines::viz::{self, Chart, Layers};
use math_engines::{Inputs, MathError, Outputs, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::Vocabulary;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Diagnostic, Options, translate};
use math_text::{Text, text};
use moqui_core::context::{Error, ExecutionContext};
use moqui_core::entity::Condition;
use moqui_core::native::{NativeRegistry, Parameters, ServiceInfo};
use moqui_lib::error::Error as LibError;
use moqui_lib::object::{Value, ValueMap};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub(crate) fn register(registry: &mut NativeRegistry) -> Result<(), Error> {
    registry.service_function(moqui_core::service_location!(check_math), check_math)?;
    registry.service_function(moqui_core::service_location!(compare_vocabulary), compare_vocabulary)?;
    registry.service_function(moqui_core::service_location!(translate_math), translate_math)?;
    registry.service_function(moqui_core::service_location!(load_math), load_math)?;
    registry.service_function(moqui_core::service_location!(run_math_model), run_math_model)?;
    registry.service_function(moqui_core::service_location!(read_math_model), read_math_model)?;
    registry.service_function(crate::connected::LOCATION, crate::connected::run_connected_math_models)?;
    registry.service_function(crate::transformation::LOCATION, crate::transformation::run_transformation)?;
    registry.service_function(crate::objects::SOURCES, crate::objects::get_category_object_sources)?;
    registry.service_function(crate::sampled::EVALUATE, crate::sampled::evaluate)?;
    registry.service_function(crate::sampled::INTEGRATE, crate::sampled::integrate)?;
    registry.service_function(crate::sampled::STATISTICS, crate::sampled::statistics)?;
    registry.service_function(crate::sampled::SMOOTH, crate::sampled::smooth)?;
    registry.service_function(crate::sampled::DERIVE, crate::sampled::derive)?;
    registry.service_function(crate::mesh::MATRIX, crate::mesh::matrix)?;
    #[cfg(feature = "graph")]
    {
        registry.service_function(crate::graph::STRUCTURE, crate::graph::structure)?;
        registry.service_function(crate::graph::VISIT, crate::graph::visit)?;
        registry.service_function(crate::graph::PATH, crate::graph::path)?;
        registry.service_function(crate::graph::DISTANCES, crate::graph::distances)?;
        registry.service_function(crate::graph::FOREST, crate::graph::forest)?;
        registry.service_function(crate::graph::MATRIX, crate::graph::matrix)?;
        registry.service_function(crate::graph::INVALIDATE, crate::graph::invalidate)?;
    }
    registry.service_function(
        moqui_core::service_location!(get_provider_status),
        get_provider_status,
    )
}

pub(crate) fn require_permission(perm: &str) -> Result<(), LibError> {
    let allowed = moqui_core::user::has_permission(perm)
        .map_err(|e| LibError::new(format!("permission check failed for {perm}: {e}")))?;
    if !allowed {
        return Err(LibError::new(format!(
            "User lacks required permission {perm}"
        )));
    }
    Ok(())
}

pub(crate) fn component_dir(ec: &ExecutionContext) -> PathBuf {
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
        // a `.math` of any component, under that component's directory (docs/Usage.md)
        if let Some(rest) = loc.strip_prefix("component://") {
            let (name, path) = rest.split_once('/').unwrap_or((rest, ""));
            let root = match name {
                "moqui-math" => component_dir(ec),
                _ => ec
                    .factory()
                    .components()
                    .iter()
                    .find(|c| c.name == name)
                    .map(|c| PathBuf::from(&c.location))
                    .ok_or_else(|| fail(text!("no component ${name} for `${location}`", name, location = &loc)))?,
            };
            if !path.ends_with(".math") {
                return Err(fail(text!("`${location}` is not a `.math` file", location = &loc)));
            }
            let resolved = resolve_under_root(&root, path)?;
            if resolved.extension().is_none_or(|e| e != "math") {
                return Err(fail(text!("`${location}` is not a `.math` file", location = &loc)));
            }
            let content = std::fs::read_to_string(&resolved)
                .map_err(|e| LibError::new(format!("failed to read `{loc}`: {e}")))?;
            return Ok((content, loc));
        }
        let data_root = MathConf::load(ec).map_err(fail)?.data_root;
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
            m.insert("message".to_string(), Value::String(localized(&d.text)));
            let notes = d.notes.iter().map(|n| Value::String(localized(n))).collect();
            m.insert("notes".to_string(), Value::List(notes));
            Value::Map(m)
        })
        .collect();
    Value::List(items)
}

/// The vocabulary of the database (Language.md 8.0).
fn vocabulary(ec: &ExecutionContext, conf: &MathConf) -> Result<SeedVocabulary, LibError> {
    crate::vocab_cache::database_vocabulary(ec, conf)
}

/// What differs between the vocabulary of the database and that of the seed files (Language.md 8.0).
pub fn compare_vocabulary(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    _parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let differences = crate::vocab_cache::differences_with_files(ec, &MathConf::load(ec).map_err(fail)?)?;
    let mut out = Parameters::new();
    out.insert("same".to_string(), Value::Bool(differences.is_empty()));
    out.insert("differences".to_string(), Value::List(differences.into_iter().map(Value::String).collect()));
    Ok(out)
}

pub fn check_math(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let (src, file) = read_source(ec, parameters, false)?;
    let vocab = vocabulary(ec, &MathConf::load(ec).map_err(fail)?)?;
    let opts = translation_options(ec, &src, &file)?;
    let (valid, diags) = match translate(&src, &file, &vocab, &opts) {
        Ok(tr) => (true, tr.warnings),
        Err(d) => (false, d),
    };
    let mut out = Parameters::new();
    out.insert("valid".to_string(), Value::Bool(valid));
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
    let vocab = vocabulary(ec, &MathConf::load(ec).map_err(fail)?)?;
    let opts = translation_options(ec, &src, &file)?;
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
            out.insert("diagnostics".to_string(), diags_to_value(&tr.warnings));
            Ok(out)
        }
        Err(diags) => Err(translation_error(&diags)),
    }
}

/// The options of a translation: the definitions the models of `src` name and `src` does not have, and the
/// components its definitions use and it does not have, read from the records of the database (Language.md 11.4,
/// 11.11).
fn translation_options(ec: &ExecutionContext, src: &str, file: &str) -> Result<Options, LibError> {
    let conf = MathConf::load(ec).map_err(fail)?;
    // the limits of the expansion of components (Language.md 11.10)
    let composition = math_lang::compose::Limits {
        depth: conf.composition_max_depth,
        occurrences: conf.composition_max_occurrences,
        statements: conf.composition_max_statements,
    };
    // what a status of a component of the database decides (Language.md 11.12)
    let policy = math_lang::compose::ComponentPolicy {
        refused: conf.component_refused_statuses.clone(),
        warned: conf.component_warned_statuses.clone(),
    };
    let missing = math_lang::missing_definitions(src, file);
    if missing.is_empty() {
        return Ok(Options { composition, component_policy: policy, ..Default::default() });
    }
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let dir = component_dir(ec);
    // a component the database does not have is left to the translation, which names it with its occurrence (M039)
    let components = math_lang::missing_components(src, file);
    let (mut stored, mut patterns) = (Vec::new(), Vec::new());
    for def in missing {
        // a design pattern: the definitions that implement it now, for the translation to choose from (Language.md 11.16)
        if let Some(ids) = crate::persist::pattern_implementations(&facade, &def)? {
            let found = ids.iter().filter_map(|id| crate::persist::read_definition(&facade, &conf, &dir, id).ok()).collect();
            patterns.push((def, found));
            continue;
        }
        match crate::persist::read_definition(&facade, &conf, &dir, &def) {
            Ok(s) => stored.push(s),
            Err(_) if components.contains(&def) && !crate::persist::definition_exists(&facade, &def)? => {}
            Err(e) => return Err(e),
        }
    }
    Ok(Options { stored, composition, component_policy: policy, patterns, ..Default::default() })
}

fn translation_error(diags: &[Diagnostic]) -> LibError {
    LibError::new(diags.iter().map(shown_diagnostic).collect::<Vec<_>>().join("; "))
}

/// A diagnostic on one line, its message in the user's locale and its notes in parentheses (Language.md 6.1, 6.2).
fn shown_diagnostic(d: &Diagnostic) -> String {
    let message = format!("{} {}:{} {}", d.code, d.line, d.col, localized(&d.text));
    if d.notes.is_empty() {
        return message;
    }
    format!("{message} ({})", d.notes.iter().map(localized).collect::<Vec<_>>().join("; "))
}

fn flag(parameters: &Parameters, name: &str) -> bool {
    matches!(parameters.get(name), Some(Value::Bool(true)))
}

/// `persist` and `replace` of a call (Language.md 11.1): writing needs MATH_MODEL_EDIT, and `replace` alone is an
/// error.
pub(crate) fn writing(parameters: &Parameters) -> Result<(bool, bool), LibError> {
    let (persist, replace) = (flag(parameters, "persist"), flag(parameters, "replace"));
    if replace && !persist {
        return Err(fail("replace=true without persist=true: a call that writes nothing replaces nothing"));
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
    let vocab = vocabulary(ec, &MathConf::load(ec).map_err(fail)?)?;
    let opts = translation_options(ec, &src, &file)?;
    let tr = translate(&src, &file, &vocab, &opts).map_err(|d| translation_error(&d))?;
    // what is written, in the form read#MathModel reads it back (Language.md 11.5)
    let canonical = translation_ir(&tr)?.canonical_json();
    if persist {
        let _authz = ec.disable_authz();
        let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
        let dir = component_dir(ec);
        let used = crate::persist::used_definitions(&opts.stored);
        crate::persist::write_translation(&facade, &MathConf::load(ec).map_err(fail)?, &dir, &src, &tr, &file, replace, &used, || Ok(()))?;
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
    out.insert("diagnostics".to_string(), diags_to_value(&tr.warnings));
    out.insert("canonical".to_string(), Value::String(canonical));
    Ok(out)
}

/// What `MathModelRun.errors` keeps of a run error with a code (Language.md 10): `{"code", "message", "at"}`; an
/// error without a code is kept as its text.
fn stored_error(err: &MathError, source_map: Option<&BTreeMap<String, String>>) -> String {
    // stored in English (Language.md 6.1)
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
        None => placed(err, source_map).to_string(),
    }
}

/// An error with its code: `E005: …` (Language.md 10).
pub(crate) fn coded(err: &MathError) -> Text {
    match err.code {
        Some(code) => text!("${code}: ${message}", code, message = @err.text.clone()),
        None => err.text.clone(),
    }
}

/// The error with its place (Language.md 10): the `.math` place of its record through the translation's source map
/// (`file:line:col`), or for a stored model (`None`) the record itself (11.5). Shown with
/// [`localized`], stored with `to_string`.
pub(crate) fn placed(err: &MathError, source_map: Option<&BTreeMap<String, String>>) -> Text {
    let at = match (source_map, &err.record) {
        (Some(map), Some(r)) => map.get(r).cloned(),
        (None, Some(r)) => Some(r.clone()),
        _ => None,
    };
    match at {
        Some(at) => text!("${at}: ${error}", at, error = @coded(err)),
        None => coded(err),
    }
}

/// The IR of a translation, with the definitions it took from the database (Language.md 11.4).
/// The IR of a translation, from its records with their final ids (`emit::finalize`), not from its XML: the
/// definitions taken from the database with those of the text (tests/direct_ir.rs checks it is the XML's IR).
fn translation_ir(tr: &math_lang::Translation) -> Result<MathIr, LibError> {
    let records = tr.records.iter().chain(tr.stored_records.iter().flatten());
    Ok(MathIr::from_records(records.map(|r| (r.entity.clone(), r.attrs.clone()))))
}

/// A stored model as the database has it now (Language.md 11.5); `E016` when there is none.
pub(crate) fn stored_model(ec: &ExecutionContext, model_id: &str) -> Result<MathIr, LibError> {
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    match crate::persist::read_model(&facade, &MathConf::load(ec).map_err(fail)?, &component_dir(ec), model_id)? {
        Some(ir) => Ok(ir),
        None => Err(fail(coded(&MathError::coded_free(
            "E016",
            text!("mathModelId ${id} not found", id = model_id),
        )))),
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

/// A number of the caller as the engines hold it, a binary64 float (Language.md 2.3): `None` when `v` is not a number,
/// an error naming `name` when it is a whole number that binary64 cannot hold exactly, as 2⁵³ + 1, which would
/// silently become a neighbour. A float, or a string with an exponent, is binary64 by choice and taken as it is.
pub(crate) fn to_f64(v: &Value, name: &str) -> Option<Result<f64, Text>> {
    match v {
        // 𝔹 fits ℤ and ℝ without loss: false and true are 0 and 1 (Language.md 8.18, data declared in 𝔹)
        Value::Bool(b) => Some(Ok(f64::from(u8::from(*b)))),
        Value::I32(i) => Some(Ok(f64::from(*i))),
        Value::I64(i) => Some(whole(i128::from(*i), &i.to_string(), name)),
        Value::F64(f) => Some(Ok(*f)),
        Value::Decimal(d) => digits(&d.to_string(), name),
        Value::String(s) => digits(s.trim(), name),
        _ => None,
    }
}

/// A number of a stored record: an inexact whole number (Language.md 2.3) is no number, so that the reader refuses
/// the record as one without it rather than compute with a neighbour.
pub(crate) fn stored_f64(v: &Value) -> Option<f64> {
    to_f64(v, "").and_then(Result::ok)
}

/// A number written in digits: its exact value when it is whole, its nearest binary64 value when it has a fraction or
/// an exponent.
fn digits(s: &str, name: &str) -> Option<Result<f64, Text>> {
    let x: f64 = s.parse().ok()?;
    let unsigned = s.strip_prefix(['-', '+']).unwrap_or(s);
    let (int, frac) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    let written_whole = !int.is_empty() && int.bytes().all(|b| b.is_ascii_digit()) && frac.bytes().all(|b| b == b'0');
    if !written_whole {
        return Some(Ok(x));
    }
    match int.parse::<i128>() {
        Ok(n) => Some(whole(if s.starts_with('-') { -n } else { n }, s, name)),
        // more digits than an i128: binary64 holds such a number only by chance, and it is refused as one it cannot
        Err(_) => Some(Err(inexact(name, s, x))),
    }
}

/// A whole number, kept when binary64 holds it exactly.
fn whole(n: i128, written: &str, name: &str) -> Result<f64, Text> {
    math_lang::exact_whole(n).ok_or_else(|| inexact(name, written, n as f64))
}

fn inexact(name: &str, written: &str, nearest: f64) -> Text {
    text!(
        "${name}: the whole number ${written} has no exact binary64 value, the numbers of the engines, and would become ${nearest}: give it as a float, or with an exponent, to accept the nearest value (Language.md 2.3)",
        name,
        written,
        nearest = format!("{nearest:e}")
    )
}

/// A map by member name, nested one level per axis: each number with the members that lead to it.
fn keyed(v: &Value, path: &mut Vec<String>, out: &mut Vec<(Vec<String>, f64)>, name: &str) -> Result<(), Text> {
    match v {
        Value::Map(m) if !m.is_empty() => {
            for (k, x) in m {
                path.push(k.clone());
                keyed(x, path, out, name)?;
                path.pop();
            }
            Ok(())
        }
        _ => match to_f64(v, &format!("inputs.{name}")) {
            Some(Err(e)) => Err(e),
            Some(Ok(x)) if !path.is_empty() => {
                out.push((path.clone(), x));
                Ok(())
            }
            _ => Err(text!(
                "inputs.${name}: a map by member wants numbers or maps of numbers (${path})",
                name,
                path = path.join(".")
            )),
        },
    }
}

/// A number, a list or a list of lists: its shape and its elements, row-major.
fn numeric(v: &Value, name: &str) -> Result<TensorData, Text> {
    if let Some(x) = to_f64(v, &format!("inputs.{name}")) {
        let x = x?;
        return Ok(TensorData { shape: Vec::new(), data: vec![x], imaginary: None });
    }
    let Value::List(items) = v else {
        return Err(text!("inputs.${name}: a number, a list or a list of lists is expected", name));
    };
    let parts: Vec<TensorData> = items.iter().map(|i| numeric(i, name)).collect::<Result<_, _>>()?;
    let inner = parts.first().map(|p| p.shape.clone()).unwrap_or_default();
    if parts.iter().any(|p| p.shape != inner) {
        return Err(text!("inputs.${name}: rows of different lengths", name));
    }
    let mut shape = vec![parts.len()];
    shape.extend(inner);
    Ok(TensorData { shape, data: parts.into_iter().flat_map(|p| p.data).collect(), imaginary: None })
}

/// The caller's `inputs` (T4.2–T4.3): numbers, lists, lists of lists, set members (lists of names),
/// `{location}` of a `.npy` under `data-root` and `{approximatedFunctionId, part}` of a sampled function.
pub(crate) fn read_inputs(ec: &ExecutionContext, parameters: &Parameters, conf: &MathConf) -> Result<Inputs, LibError> {
    let mut inputs = Inputs::default();
    let Some(Value::Map(map)) = parameters.get("inputs") else {
        return Ok(inputs);
    };
    for (name, v) in map {
        match v {
            // names as they are written, whatever their characters: the model's view turns those of an array into its
            // numbers (ModelView::settle_inputs)
            Value::List(items) if !items.is_empty() && items.iter().all(|i| matches!(i, Value::String(_))) => {
                inputs.sets.insert(
                    name.clone(),
                    items.iter().filter_map(|i| i.as_str().map(str::to_string)).collect(),
                );
            }
            // the tuples of a tuple set: [["P1", "C1"], ["P1", "C2"]] (Language.md 8.10)
            Value::List(items)
                if !items.is_empty()
                    && items.iter().all(|i| matches!(i, Value::List(t) if !t.is_empty() && t.iter().all(|m| matches!(m, Value::String(_))))) =>
            {
                let names = |t: &Value| match t {
                    Value::List(t) => t.iter().filter_map(|m| m.as_str().map(str::to_string)).collect(),
                    _ => Vec::new(),
                };
                inputs.tuples.insert(name.clone(), items.iter().map(names).collect());
            }
            Value::Map(m) if m.contains_key("approximatedFunctionId") => {
                let text = |k: &str| m.get(k).and_then(Value::as_str).unwrap_or_default();
                let part = match text("part") {
                    "abscissas" => Part::Abscissas,
                    "values" => Part::Values,
                    _ => return Err(fail(text!("inputs.${name}: part is \"abscissas\" or \"values\"", name))),
                };
                let samples = crate::sampled::array(ec, conf, text("approximatedFunctionId"), part)?;
                inputs.tensors.insert(name.clone(), samples);
            }
            // complex numbers by their parts (Language.md 8.4)
            Value::Map(m) if m.len() == 2 && m.contains_key("real") && m.contains_key("imaginary") => {
                let part = |k: &str| numeric(&m[k], name).map_err(fail);
                let (re, im) = (part("real")?, part("imaginary")?);
                if re.shape != im.shape {
                    return Err(fail(text!("inputs.${name}: the real and the imaginary parts have different shapes", name)));
                }
                inputs.tensors.insert(name.clone(), TensorData { imaginary: Some(im.data), ..re });
            }
            // a value of an earlier run: learned::value reads it, for the model that it is given to
            Value::Map(m) if m.contains_key("mathModelRunId") => {}
            // data on sets by member name: {"standard": 40} or {"machineA": {"standard": 2}} (Language.md 3.4)
            Value::Map(m) if !m.contains_key("location") => {
                let mut entries = Vec::new();
                keyed(v, &mut Vec::new(), &mut entries, name).map_err(fail)?;
                inputs.keyed.insert(name.clone(), entries);
            }
            Value::Map(m) => {
                let loc = m
                    .get("location")
                    .and_then(Value::as_str)
                    .ok_or_else(|| fail(text!("inputs.${name}: a map must have a location", name)))?;
                std::fs::create_dir_all(&conf.data_root)
                    .map_err(|e| fail(text!("data-root cannot be used: ${problem}", problem = e)))?;
                let path = resolve_under_root(&conf.data_root, loc)?;
                // the limit before the memory (contents::read_at_most)
                let bytes = crate::contents::read_at_most(&path, conf.max_tensor_bytes)
                    .map_err(|e| LibError::new(format!("inputs.{name}: {loc}: {e}")))?
                    .map_err(|size| {
                        fail(text!(
                            "inputs.${name}: ${bytes} bytes beyond max-tensor-bytes (${limit})",
                            name,
                            bytes = size,
                            limit = conf.max_tensor_bytes
                        ))
                    })?;
                let t = math_engines::tensor::read_npy(&bytes).map_err(|e| LibError::new(format!("inputs.{name}: {e}")))?;
                inputs.tensors.insert(name.clone(), t);
            }
            _ => {
                inputs.tensors.insert(name.clone(), numeric(v, name).map_err(fail)?);
            }
        }
    }
    Ok(inputs)
}

/// A result as the caller gets it: a number, a list or nested lists; complex numbers as their `real` and `imaginary`
/// parts.
pub(crate) fn tensor_value(t: &TensorData) -> Value {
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
    let part = |data: &[f64]| if data.is_empty() { Value::List(Vec::new()) } else { nest(&t.shape, data) };
    let Some(im) = &t.imaginary else { return part(&t.data) };
    let mut parts = ValueMap::default();
    parts.insert("real".into(), part(&t.data));
    parts.insert("imaginary".into(), part(im));
    Value::Map(parts)
}

#[cfg(test)]
/// Bytes of a little-endian `f8` `.npy` file.
fn npy_bytes(t: &TensorData) -> Vec<u8> {
    math_engines::tensor::write_npy(t)
}

/// The way a run's `modelHash` is computed now (Language.md 11.2): 2, the computational identity of its model's records,
/// without what is documentation only. A run that records no version has 1, their whole canonical form.
pub(crate) const MODEL_HASH_VERSION: i64 = 2;

/// The `modelHash` of a model's records by the way `version` computes it: a run's hash is checked by its own way,
/// never written again. `None` for a version that is not known (a later one, or one written wrong).
pub(crate) fn model_hash(ir: &math_ir::MathIr, version: i64) -> Option<String> {
    let form = match version {
        1 => ir.canonical_json(),
        2 => ir.computational_json(),
        _ => return None,
    };
    Some(format!("sha256:{}", sha256_hex(form.as_bytes())))
}

/// The `modelHash` a run writes now, by [`MODEL_HASH_VERSION`].
pub(crate) fn current_model_hash(ir: &math_ir::MathIr) -> String {
    format!("sha256:{}", sha256_hex(ir.computational_json().as_bytes()))
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    let digest = sha2::Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn now() -> Value {
    Value::Timestamp(jiff::Timestamp::now())
}

/// A duration in whole microseconds, the unit of every `…Micros` field; a duration past `i64::MAX` µs (about 292 000
/// years) is stored as `i64::MAX`.
pub(crate) fn micros(d: std::time::Duration) -> i64 {
    i64::try_from(d.as_micros()).unwrap_or(i64::MAX)
}

/// One committed write: the run's records stay when the run fails.
pub(crate) fn write_value(ec: &ExecutionContext, entity: &str, fields: &[(&str, Value)], sequenced: bool) -> Result<String, LibError> {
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
pub(crate) fn run_event(ec: &ExecutionContext, run_id: &str, seq: i64, event: &str, name: &str, payload: &str) -> Result<(), LibError> {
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

/// The buffer of a boolean result and its manifest (docs/BooleanBufferContract.md, BM5): an axis over a set the run
/// has carries the digest of its members, the others are positions; an element other than 0 or 1 is refused.
fn bool_buffer(what: &Declared, t: &math_engines::tensor::TensorData) -> Result<(serde_json::Value, Vec<u8>), math_text::Text> {
    use math_engines::boolean::{BoolArray, Universe};
    let axes = (0..t.shape.len())
        .map(|k| match what.set_axis(t, k) {
            Some(axis) => Universe::of(&axis.members),
            None => Ok(Universe::indices(t.shape[k])),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(v) = t.data.iter().find(|v| **v != 0.0 && **v != 1.0) {
        return Err(text!("a boolean other than 0 or 1: ${value}", value = v));
    }
    let array = BoolArray::from_elements(axes, t.data.iter().map(|v| *v == 1.0))?;
    Ok(array.encode())
}

/// The `TensorAxis` of a run's result `record` (Language.md 11.1), and its indexing system: an axis over a set names
/// the set's type only, never a group: the members are the model's while the run's `modelHash` is its model's, and a
/// model written again without them is not held by its past results. The others are positional.
fn write_axes(ec: &ExecutionContext, record: &str, what: &Declared, t: &math_engines::tensor::TensorData) -> Result<(), LibError> {
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let tx = facade.transactions_for("moqui.math.CoordinateSystem")?.scope(None)?;
    let sets: Vec<Option<(String, String)>> =
        (0..t.shape.len()).map(|k| what.set_axis(t, k).map(|axis| (axis.set_type.clone(), axis.label.clone()))).collect();
    // the result's indexing system (Language.md 8.3), written before the tensor names it
    if sets.iter().any(Option::is_some) {
        let system = math_lang::ids::fit_moqui_id(&format!("{record}_ix"));
        let mut cs = facade.make_value("moqui.math.CoordinateSystem")?;
        for (f, v) in [
            ("coordinateSystemId", Value::string(&system)),
            ("coordinateSystemTypeEnumId", Value::string("CstIndexed")),
            ("name", Value::string(format!("axes of {record}"))),
        ] {
            cs.set(f, v);
        }
        cs.create(&facade)?;
        for (k, set) in sets.iter().enumerate() {
            let mut axis = facade.make_value("moqui.math.CoordinateSystemAxis")?;
            axis.set("coordinateSystemId", Value::string(&system));
            axis.set("axisIndex", Value::I64(k as i64));
            match set {
                Some((set_type, _)) => {
                    axis.set("axisTypeEnumId", Value::string("CsatSet"));
                    axis.set("indexEnumTypeId", Value::string(set_type));
                }
                None => axis.set("axisTypeEnumId", Value::string("CsatPositional")),
            }
            axis.create(&facade)?;
        }
        let mut tensor = facade.make_value("moqui.math.Tensor")?;
        tensor.set("tensorId", Value::string(record));
        tensor.set("coordinateSystemId", Value::string(&system));
        tensor.update(&facade)?;
    }
    let mut stride: usize = t.shape.iter().product();
    for (k, size) in t.shape.iter().enumerate() {
        stride /= (*size).max(1);
        let mut fields = vec![
            ("tensorId", Value::string(record)),
            ("axisIndex", Value::I64(k as i64)),
            ("axisSize", Value::I64(*size as i64)),
            ("axisStride", Value::I64(stride as i64)),
            ("axisTypeEnumId", Value::string("TatDense")),
        ];
        match &sets[k] {
            Some((_, label)) => {
                // the set is said by the indexing system; the axis keeps the symbol to show
                fields.push(("purposeEnumId", Value::string("TapIndexSet")));
                fields.push(("label", Value::string(label)));
            }
            None => fields.push(("purposeEnumId", Value::string("TapFeature"))),
        }
        let mut row = facade.make_value("moqui.math.TensorAxis")?;
        for (f, v) in fields {
            row.set(f, v);
        }
        row.create(&facade)?;
    }
    tx.commit()?;
    Ok(())
}

/// The fields of `MathModelPerf` that an engine measures, and whether each is a whole number.
const PERFORMANCE: &[(&str, bool)] =
    &[("epochs", true), ("totalBatches", true), ("trainLossFinal", false), ("paramCount", true)];

/// The curve of a training (Language.md 8.14): an `ApproximatedFunction` of the run, one sample an epoch whose vector is
/// the epoch, the loss after it and its learning rate, linked to the run as its outputs are: a `MathModelData` with
/// `generatedByRunId`, and named by `MathModelRun.approximatedFunctionId`.
fn store_curve(ec: &ExecutionContext, run_id: &str, model_id: &str, curve: &[[f64; 3]]) -> Result<(), LibError> {
    let function = format!("{run_id}_Curve");
    write_value(
        ec,
        "moqui.math.ApproximatedFunction",
        &[
            ("approximatedFunctionId", Value::string(&function)),
            ("purposeEnumId", Value::string("AfpTrainingCurve")),
            ("vectorSpaceEnumId", Value::string("EngNDEuclideanSpace")),
            ("codomainTypeEnumId", Value::string("AfctVector")),
            ("parametrizationDegree", Value::I64(1)),
            ("dataStorageEnumId", Value::string("AfdsPointTable")),
            ("approximatedFunctionTypeEnumId", Value::string("AftSampled")),
            // stored, so in English (Language.md 6.1)
            ("name", Value::string("Training curve")),
            ("description", Value::string(format!("Run {run_id}: epoch, loss after it, learning rate"))),
        ],
        false,
    )?;
    let vector = crate::results::kind_of("moqui.math.Vector");
    let (entity, key) = vector.components.expect("a vector has components");
    for (i, point) in curve.iter().enumerate() {
        let id = format!("{function}_{}", i + 1);
        write_value(ec, vector.entity, &[(vector.id, Value::string(&id)), ("dimension", Value::I64(3))], false)?;
        let value = math_engines::tensor::TensorData { shape: vec![3], data: point.to_vec(), imaginary: None };
        for k in 0..3 {
            let mut fields = crate::results::component(vector, &id, &value, k);
            fields.push((key, Value::string(format!("{id}_{k}"))));
            write_value(ec, entity, &fields, false)?;
        }
        write_value(
            ec,
            "moqui.math.ApproximatedFunctionSample",
            &[
                ("approximatedFunctionId", Value::string(&function)),
                ("approximatedFunctionSampleId", Value::string(format!("{:06}", i + 1))),
                ("sampleTypeEnumId", Value::string("AfstCalculatedPoint")),
                ("sampleCode", Value::string(format!("E{:06}", i + 1))),
                ("sequenceNum", Value::I64(i as i64 + 1)),
                ("sampleVectorId", Value::string(&id)),
            ],
            false,
        )?;
    }
    write_value(
        ec,
        "moqui.math.MathModelData",
        &[
            ("mathModelDataId", Value::string(format!("{run_id}_Data_Curve"))),
            ("mathModelId", Value::string(model_id)),
            ("dataTypeEnumId", Value::string("MmdtApproxFunc")),
            ("purposeEnumId", Value::string("MmdpModelOutputs")),
            ("approximatedFunctionId", Value::string(&function)),
            ("generatedByRunId", Value::string(run_id)),
            ("fromDate", now()),
        ],
        false,
    )?;
    write_value(
        ec,
        "moqui.math.MathModelRun",
        &[("mathModelRunId", Value::string(run_id)), ("approximatedFunctionId", Value::string(&function))],
        false,
    )
    .map(drop)
}

/// Closes a run: end, duration, state and message.
pub(crate) fn finish_run(
    ec: &ExecutionContext,
    run_id: &str,
    started: Instant,
    event: &str,
    // the error's text and, when it differs, what MathModelRun.errors keeps (Language.md 10)
    error: Option<(&str, Option<&str>)>,
    messages: &str,
    results: Option<&str>,
    status: Option<&str>,
) -> Result<(), LibError> {
    let mut fields = vec![
        ("mathModelRunId", Value::string(run_id)),
        ("endDate", now()),
        ("runningTimeMicros", Value::I64(micros(started.elapsed()))),
        ("hasError", Value::string(if error.is_some() { "Y" } else { "N" })),
        ("messages", Value::string(messages)),
    ];
    if let Some((text, stored)) = error {
        fields.push(("errors", Value::string(stored.unwrap_or(text))));
    }
    if let Some(r) = results {
        fields.push(("results", Value::string(r)));
    }
    if let Some(s) = status {
        fields.push(("solverStatusEnumId", Value::string(crate::connected::status_enum(s))));
    }
    write_value(ec, "moqui.math.MathModelRun", &fields, false)?;
    let state = match event {
        "MmetCompleted" => "completed",
        "MmetTimeout" => "timeout",
        "MmetCancelled" => "cancelled",
        _ => "failed",
    };
    run_event(ec, run_id, 2, event, state, error.map_or(messages, |(text, _)| text))
}

/// The engine of a model's method from `<method-engine>` (D13), and where it runs: the server's registry, else the
/// worker when it offers it. Anything else is an error that names the engine and the alternatives.
pub(crate) fn choose_engine(
    conf: &MathConf,
    method: &str,
    registry: &math_engines::ProviderRegistry,
) -> Result<(String, bool), Text> {
    let worker = crate::worker_supervisor::worker_engines(conf);
    let available = |engine: &str| registry.get(engine).is_some() || worker.as_ref().is_ok_and(|w| w.iter().any(|e| e == engine));
    let alternatives = || {
        let alts: Vec<String> = conf
            .method_engine
            .iter()
            .filter(|(m, e)| m != method && available(e))
            .map(|(m, e)| format!("{m} ({e})"))
            .collect();
        if alts.is_empty() { text!("none") } else { Text::from(alts.join(", ")) }
    };
    let engine = conf.engine_for(method).map_err(|e| {
        text!("${problem}; methods with an available engine: ${alternatives}", problem = @e, alternatives = @alternatives())
    })?;
    if registry.get(engine).is_some() {
        return Ok((engine.to_string(), false));
    }
    match &worker {
        Ok(engines) if engines.iter().any(|e| e == engine) => Ok((engine.to_string(), true)),
        Ok(_) => Err(text!(
            "engine ${engine} (method ${method}) not available: neither the server nor the worker offers it; alternatives: ${alternatives}",
            engine,
            method,
            alternatives = @alternatives()
        )),
        Err(why) => Err(text!(
            "engine ${engine} (method ${method}) not available: ${problem}; alternatives: ${alternatives}",
            engine,
            method,
            problem = @why.clone(),
            alternatives = @alternatives()
        )),
    }
}

/// Why a plan gave no outputs.
#[derive(Debug)]
pub(crate) enum Stopped {
    Failed(MathError),
    Timeout,
}

/// Runs a plan on its own thread and waits at most `limit`; past it the plan is told to stop and its outputs, if any
/// come later, are dropped (T4.6: no partial result).
pub(crate) fn execute_with_timeout(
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
        .map_err(|e| Stopped::Failed(MathError::new(text!("the run's thread: ${problem}", problem = e))))?;
    match rx.recv_timeout(limit) {
        Ok(r) => r.map_err(Stopped::Failed),
        Err(_) => {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            Err(Stopped::Timeout)
        }
    }
}

/// The abbreviation of a `Uom`, for the title of an axis.
pub(crate) fn uom_abbreviation(ec: &ExecutionContext, uom_id: &str) -> Option<String> {
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity()?;
    let row = facade.find("moqui.basic.Uom").ok()?.condition(Condition::equals("uomId", Value::string(uom_id))).use_cache(true).one().ok()??;
    row.get("abbreviation").and_then(Value::as_str).map(str::to_string)
}

pub fn run_math_model(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    run(ec, parameters, None, None).map(|ran| ran.result)
}

/// What a run gets from the models it is connected to (Language.md 11.7).
pub(crate) struct Chained<'a> {
    /// The run of the call, the parent of this one.
    pub parent_run_id: &'a str,
    /// The values its inputs take, by symbol.
    pub connected: HashMap<String, TensorData>,
}

/// A run that ended, with the values it computed.
pub(crate) struct Ran {
    /// The out-parameters of `run#MathModel`.
    pub result: Parameters,
    /// The symbols it writes.
    #[cfg_attr(not(feature = "script-runner"), allow(dead_code))]
    pub written: Vec<String>,
    pub tensors: HashMap<String, TensorData>,
}

/// The run of a `.math` as a script (docs/Usage.md): `names` gives the values of the symbols that have none, and the
/// symbols it writes come with the result.
#[cfg(feature = "script-runner")]
pub(crate) fn run_script(
    ec: &ExecutionContext,
    location: &str,
    names: &dyn Fn(&str) -> Option<Value>,
) -> Result<(Parameters, Vec<String>), LibError> {
    run(ec, &Parameters::from([("location".to_string(), Value::string(location))]), Some(names), None)
        .map(|ran| (ran.result, ran.written))
}

pub(crate) fn run(
    ec: &ExecutionContext,
    parameters: &Parameters,
    names: Option<&dyn Fn(&str) -> Option<Value>>,
    chained: Option<Chained<'_>>,
) -> Result<Ran, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    // a stored model (Language.md 11.5): read from the database, its run always recorded, no text to write
    let stored_id = match parameters.get("mathModelId") {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    };
    // the model of a text to run, when it has several (Language.md 11.1)
    let model_name = match parameters.get("modelName") {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    };
    if stored_id.is_some() && model_name.is_some() {
        return Err(fail("modelName goes with text or location: mathModelId names the model already"));
    }
    let (persist, replace) = match &stored_id {
        Some(_) if flag(parameters, "replace") => {
            return Err(fail("replace=true with mathModelId: there is no text to write"));
        }
        Some(_) => (false, false),
        None => writing(parameters)?,
    };
    if matches!(parameters.get("async"), Some(Value::Bool(true))) {
        return Err(fail("run#MathModel with async=true is not implemented yet (T4.6): use async=false"));
    }
    let conf = MathConf::load(ec).map_err(fail)?;
    let vocab = vocabulary(ec, &conf)?;
    let mut used: Vec<(String, String)> = Vec::new();
    let mut warnings: Vec<Diagnostic> = Vec::new();
    let (ir, text, smap) = match &stored_id {
        Some(id) => {
            if ["text", "location"].iter().any(|n| matches!(parameters.get(*n), Some(Value::String(s)) if !s.is_empty())) {
                return Err(LibError::new("exactly one of `text`, `location`, or `mathModelId` must be provided"));
            }
            (stored_model(ec, id)?, None, None)
        }
        None => {
            let (src, file) = read_source(ec, parameters, true)?;
            let opts = translation_options(ec, &src, &file)?;
            let tr = translate(&src, &file, &vocab, &opts).map_err(|d| translation_error(&d))?;
            used = crate::persist::used_definitions(&opts.stored);
            warnings = tr.warnings.clone();
            // the model with its definition, also when the definition comes from the database (Language.md 11.4)
            let ir = translation_ir(&tr)?;
            let mut smap = tr.source_map.entries.clone();
            smap.extend(tr.stored_map.entries.clone());
            (ir, Some((src, file, tr)), Some(smap))
        }
    };
    let smap = smap.as_ref();
    let failed = |e: MathError| fail(placed(&e, smap));

    let chosen = match (&stored_id, &model_name) {
        (Some(id), _) => Some(id.clone()),
        (None, Some(name)) => {
            let id = math_lang::ids::fit_moqui_id(name);
            let models: Vec<&String> =
                ir.entities.get("moqui.math.MathModel").map(|m| m.keys().collect()).unwrap_or_default();
            if !models.contains(&&id) {
                return Err(fail(text!(
                    "model ${model} is not in the text, which has ${models}",
                    model = name,
                    models = models.iter().map(|m| m.as_str()).collect::<Vec<_>>().join(", ")
                )));
            }
            Some(id)
        }
        (None, None) => None,
    };
    let selected_id = ModelView::new(&ir, chosen.as_deref()).map_err(failed)?.model_id.clone();
    let ir = math_ir::closure::closure(&selected_id, &ir).map_err(LibError::new)?.unwrap_or(ir);
    // the records of Moqui the model reads (Language.md 11.17): read now, with the user of the run; the hash is that
    // of the model's records, not of the values read
    let stored_ir = ir.clone();
    let given_names: Vec<String> = match parameters.get("inputs") {
        Some(Value::Map(m)) => m.keys().map(|k| k.to_string()).collect(),
        _ => Vec::new(),
    };
    let projected = crate::objects::read_projections(&ir, &selected_id, &vocab, &given_names)?;
    let (ir, object_texts, objects_read) = (projected.ir, projected.texts, projected.objects);
    let mut view = ModelView::new(&ir, Some(&selected_id)).map_err(failed)?;
    // the structure before the engine: E010–E018 (Language.md 10)
    math_engines::check::structure(&view).map_err(failed)?;
    // a model without `solved by` is evaluated directly (Language.md 8.6)
    let method = view.method.clone().unwrap_or_else(|| conf.default_method.clone());
    let registry = crate::engines::registry_for(&conf);
    let (engine, in_worker) = choose_engine(&conf, &method, &registry).map_err(fail)?;
    let mut registry = registry;
    if let Some(resource) = parameters.get("resourceDescriptor").filter(|v| !matches!(v, Value::Null)) {
        let trusted = ec.factory().conf_setting("moqui-math", "resource-assignment-service");
        let callers = ec.artifact_stack_frames();
        if !callers.iter().filter(|(_, ty, _)| ty == "AT_SERVICE").nth(1)
            .is_some_and(|(name, _, _)| !trusted.is_empty() && *name == trusted) {
            return Err(fail("A resource assignment requires the configured preparation service"));
        }
        let Value::Map(desc) = resource else { return Err(fail("Invalid resource descriptor")); };
        if in_worker || engine != "MmsmCandle" {
            return Err(fail("The selected engine cannot accept the prepared resource"));
        }
        #[cfg(feature = "candle")]
        {
            let field = |key| desc.get(key).and_then(Value::as_str).filter(|s| !s.trim().is_empty())
                .ok_or_else(|| fail("Missing resource descriptor field"));
            let ordinal = match desc.get("ordinal") {
                Some(Value::I64(n)) => usize::try_from(*n).ok(),
                Some(Value::I32(n)) => usize::try_from(*n).ok(),
                Some(Value::F64(n)) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n < usize::MAX as f64 => Some(*n as usize),
                _ => None,
            }.ok_or_else(|| fail("Invalid resource ordinal"))?;
            // a CUDA GPU is found by the uuid of its PhysicalDevice, the one the device driver configured
            let uuid = desc.get("uuid").and_then(Value::as_str);
            let mut provider = math_engines::candle_provider::CandleProvider::from_descriptor(field("backend")?, ordinal, uuid, field("dtype")?).map_err(failed)?;
            if conf.candle_refuse_host_steps {
                provider.host_steps = math_engines::candle_provider::HostSteps::Refuse;
            }
            registry.register(std::sync::Arc::new(provider));
        }
        #[cfg(not(feature = "candle"))]
        return Err(fail("Candle is unavailable"));
    }
    // the worker's engines compute with real numbers (docs/Worker.md); those of this process refuse by themselves
    if in_worker {
        math_engines::complex::refuse(&view, &engine).map_err(failed)?;
    }

    // a script's inputs are the caller's names: the sets first, which give the arrays their shapes
    let mut given = parameters.clone();
    if let Some(names) = names {
        let written = math_engines::default_outputs(&view);
        let linked = crate::sampled::links(&view);
        let mut filed = crate::contents::symbols(&ir, &view.model_id);
        filed.extend(linked.iter().map(|l| l.0.as_str()));
        let mut found = ValueMap::default();
        for data in [false, true] {
            for symbol in view.without_value(data) {
                let name = &symbol.name;
                if !written.contains(name)
                    && !filed.contains(&name.as_str())
                    && let Some(value) = names(name).filter(|v| !matches!(v, Value::Null))
                {
                    found.insert(name.clone(), value);
                }
            }
            given.insert("inputs".to_string(), Value::Map(found.clone()));
            view.bind_inputs(&read_inputs(ec, &given, &conf)?).map_err(failed)?;
        }
    }
    let parameters = &given;
    let mut inputs = read_inputs(ec, parameters, &conf)?;
    view.settle_inputs(&mut inputs).map_err(failed)?;
    for learned in crate::learned::named(parameters) {
        let value = crate::learned::value(ec, &conf, &view, &inputs, &learned)?;
        inputs.tensors.insert(learned.input, value);
    }
    let parent_run_id = chained.as_ref().map(|c| c.parent_run_id.to_string());
    inputs.tensors.extend(chained.into_iter().flat_map(|c| c.connected));
    for (symbol, function, part) in crate::sampled::links(&view) {
        if inputs.tensors.contains_key(&symbol) || inputs.keyed.contains_key(&symbol) {
            continue;
        }
        if !view.without_value(true).iter().any(|s| s.name == symbol) {
            return Err(fail(text!(
                "`${symbol}` has a value of its own and the samples of ApproximatedFunction ${id}: which one it takes is not said",
                symbol = &symbol,
                id = &function
            )));
        }
        inputs.tensors.insert(symbol, crate::sampled::array(ec, &conf, &function, part)?);
    }
    let model_id = view.model_id.clone();
    drop(view);
    // the model alone, as the database keeps it (Language.md 11.5): the other models of its text are not part of it
    let model_hash = current_model_hash(&stored_ir);
    drop(stored_ir);
    // the blocks over a set whose members come with the run (Language.md 8.7): from here on the model has their
    // iterations, whose errors have the place of the block
    let unrolled = math_engines::unroll::unroll(&ir, Some(&model_id), &mut inputs, conf.max_unrolled_records).map_err(failed)?;
    let (ir, smap) = match unrolled {
        Some(unrolled) => {
            let smap = smap.map(|places| {
                let new = unrolled.origin.iter().filter_map(|(id, from)| Some((id.clone(), places.get(from)?.clone())));
                places.clone().into_iter().chain(new).collect::<BTreeMap<_, _>>()
            });
            (unrolled.ir, smap)
        }
        None => (ir, smap.cloned()),
    };
    let smap = smap.as_ref();
    let failed = |e: MathError| fail(placed(&e, smap));
    let mut view = ModelView::new(&ir, Some(&model_id)).map_err(failed)?;
    math_engines::check::structure(&view).map_err(failed)?;
    let inputs = inputs;
    view.bind_inputs(&inputs).map_err(failed)?;
    let outputs: Vec<String> = match parameters.get("outputs") {
        Some(Value::List(l)) => l.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        _ => Vec::new(),
    };
    // `chart:x`: what is drawn, and what the engine computes for it (docs/Usage.md, Charts)
    let mut charts: Vec<Chart> = Vec::new();
    // `chart:x,v`: several symbols on one chart
    let mut layers: Vec<Layers> = Vec::new();
    for o in &outputs {
        if let Some(name) = o.strip_prefix(viz::PREFIX) {
            match name.contains(',') {
                true => layers.push(Layers::of(&view, name).map_err(failed)?),
                false => charts.push(Chart::of(&view, name).map_err(failed)?),
            }
            continue;
        }
        if view.symbol(o).is_none() && o != "objective" {
            return Err(failed(MathError::at(
                text!("output `${output}` not declared in ${definition}", output = o, definition = view.def_id),
                &view.def_id,
            )));
        }
    }
    let outputs = if outputs.is_empty() { math_engines::default_outputs(&view) } else { outputs };
    let declared: HashMap<String, Declared> = outputs.iter().map(|o| (o.clone(), Declared::of(&view, o))).collect();
    drop(view);
    let mut computed: Vec<String> = outputs.iter().filter(|o| !o.starts_with(viz::PREFIX)).cloned().collect();
    for name in charts.iter().flat_map(Chart::needs).chain(layers.iter().flat_map(Layers::needs)) {
        if !computed.contains(&name) {
            computed.push(name);
        }
    }
    let curves: Vec<Chart> =
        charts.iter().chain(layers.iter().flat_map(|l| &l.charts)).filter(|c| c.is_function()).cloned().collect();
    // a run of curves only has nothing for the method's engine, whose settings are checked all the same
    let method_engine = engine;
    let (engine, in_worker) = match computed.is_empty() {
        true => ("MmsmReference".to_string(), false),
        false => (method_engine.clone(), in_worker),
    };

    let source_json = match (&stored_id, parameters.get("text"), &text) {
        (Some(id), _, _) => serde_json::json!({ "mathModelId": id }),
        (None, Some(Value::String(t)), _) if !t.is_empty() => serde_json::json!({ "text": t }),
        (None, _, Some((_, file, _))) => serde_json::json!({ "location": file }),
        _ => serde_json::Value::Null,
    };
    // the instance's own source, apart from its definition's (Language.md 11.1)
    let source_hash = text.as_ref().map(|(src, _, _)| math_lang::lower::source_hash(src));
    let run_parameters = serde_json::json!({
        "source": source_json,
        "method": method,
        "engine": engine,
        "outputs": outputs,
        "inputs": parameters.get("inputs").map(moqui_lib::json::to_json),
        "sourceHash": source_hash,
        "modelName": model_name,
        // the records it ran, also after a replace (Language.md 11.1)
        "modelHash": model_hash,
        "modelHashVersion": MODEL_HASH_VERSION,
        // the defaults of the vocabulary it was given (Language.md 8.0)
        "defaultsHash": crate::binding::defaults_hash(&vocab),
    });
    let mut run_parameters = run_parameters;
    if !objects_read.is_empty() {
        run_parameters["objects"] = serde_json::Value::Array(objects_read);
    }
    let run_parameters = run_parameters;
    let start_run = || {
        let mut fields = vec![
            ("mathModelId", Value::string(&model_id)),
            ("startTime", now()),
            ("parameters", Value::string(run_parameters.to_string())),
            ("messages", Value::string(format!("engine {engine}, method {method}: running"))),
        ];
        fields.extend(parent_run_id.as_ref().map(|id| ("parentRunId", Value::string(id))));
        write_value(ec, "moqui.math.MathModelRun", &fields, true)
    };
    // with persist, the model and the run in one transaction (Language.md 11.3); a stored model's run is always
    // recorded (11.5); from text without persist, nothing is written
    let record_id = match (&text, persist) {
        (Some((src, file, tr)), true) => {
            let _authz = ec.disable_authz();
            let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
            let dir = component_dir(ec);
            Some(crate::persist::write_translation(&facade, &conf, &dir, src, tr, file, replace, &used, start_run)?)
        }
        (None, _) => {
            let _authz = ec.disable_authz();
            Some(start_run()?)
        }
        (Some(_), false) => {
            // nothing is written: the components it read are checked in a short transaction of their own (11.11)
            if !used.is_empty() {
                let _authz = ec.disable_authz();
                let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
                crate::persist::verify_used_alone(&facade, &conf, &component_dir(ec), &used)?;
            }
            None
        }
    };
    let recorded = record_id.is_some();
    let started = Instant::now();
    let run_id = record_id.clone().unwrap_or_else(tmp_run_id);
    // a failed run's text names the run when there is one (Language.md 10)
    let named = |message: &Text| match &record_id {
        Some(id) => fail(text!("run ${id}: ${message}", id, message = @message.clone())),
        None => fail(message.clone()),
    };
    // a run without a record keeps its directory only for the files of its results (Language.md 11.1)
    let tidy = |dir: &std::path::Path| {
        if record_id.is_none() {
            let _ = std::fs::remove_dir(dir);
        }
    };
    let run_dir = conf.run_root.join(&run_id);
    // the run's messages are stored in English (Language.md 6.1)
    let summary = format!("engine {engine}, method {method}");
    // a recorded run ends with one closing event, whatever fails after its start (Language.md 11.1)
    let abort = |message: Text| -> LibError {
        if record_id.is_some()
            && let Err(e) = finish_run(ec, &run_id, started, "MmetDiverged", Some((&message.to_string(), None)), &summary, None, None)
        {
            tracing::warn!(run = %run_id, error = %e, "the run could not be closed");
        }
        tidy(&run_dir);
        named(&message)
    };
    if let Some(id) = &record_id
        && let Err(e) = run_event(ec, id, 1, "MmetStart", "started", &summary)
    {
        return Err(abort(text!("${problem}", problem = e.to_string())));
    }
    if let Err(e) = std::fs::create_dir_all(&run_dir) {
        return Err(abort(text!("run-root cannot be used: ${problem}", problem = e)));
    }

    let request = crate::binding::plan_request(&model_id, &computed, &vocab, &conf);
    // a failed run: its text, its event and, for a run error with a code, what MathModelRun.errors keeps
    let diverged = |e: &MathError| (placed(e, smap), "MmetDiverged", e.code.map(|_| stored_error(e, smap)));
    // the curves are computed before the engine, from the same inputs
    let curve_inputs = (!curves.is_empty()).then(|| inputs.clone());
    let outcome = (|| -> Result<Outputs, (Text, &'static str, Option<String>)> {
        // the model's data files, checked, for what the inputs do not give (Language.md 8.6, T7.2); a stored model's
        // record gets the arrayChecksum it did not have
        let load = |inputs: &Inputs| -> Result<HashMap<String, TensorData>, MathError> {
            let loaded = crate::contents::load(&ir, &model_id, inputs, &conf.data_root, conf.max_tensor_bytes)?;
            if recorded {
                for c in &loaded.checksums {
                    let fields = [(c.key, Value::string(&c.id)), (c.field, Value::string(&c.value))];
                    write_value(ec, c.entity, &fields, false).map_err(|e| MathError::new(text!("${problem}", problem = e)))?;
                }
            }
            Ok(loaded.tensors.into_iter().collect())
        };
        crate::binding::check_settings(&ir, &model_id, &method_engine, &vocab).map_err(|e| diverged(&e))?;
        let timeout = || {
            let seconds = conf.max_run_seconds;
            (text!("timeout: the run went beyond max-run-seconds (${seconds} s)", seconds), "MmetTimeout", None)
        };
        let limit = Duration::from_secs(conf.max_run_seconds);
        let drawn = match curve_inputs {
            None => Outputs::default(),
            Some(mut inputs) => {
                inputs.tensors.extend(load(&inputs).map_err(|e| diverged(&e))?);
                let plan = viz::CurvePlan { ir: ir.clone(), request: request.clone(), charts: curves.clone() };
                let budget = RunBudget::new(conf.max_run_seconds, conf.max_tensor_bytes);
                match execute_with_timeout(Box::new(plan), inputs, budget, limit, &run_id) {
                    Ok(out) => out,
                    Err(Stopped::Failed(e)) => return Err(diverged(&e)),
                    Err(Stopped::Timeout) => return Err(timeout()),
                }
            }
        };
        if computed.is_empty() {
            return Ok(drawn);
        }
        let with_curves = |mut out: Outputs| {
            out.tensors.extend(drawn.tensors);
            out
        };
        // every array the run reads or computes, from its shape, before any engine (R041): the engines that do not
        // check it themselves (argmin, diffsol, Clarabel, Pumpkin, the worker's) are refused here before they allocate;
        // inputs that do not bind are left to the engine, which says why
        if let Ok(mut view) = ModelView::new(&ir, Some(&model_id)) {
            view.set_request(&request);
            if view.bind_inputs(&inputs).is_ok() {
                view.check_sizes(conf.max_tensor_bytes, &request.outputs).map_err(|e| diverged(&e))?;
            }
        }
        let mut inputs = inputs;
        if in_worker {
            // the worker's engine: Compile/Execute through the supervisor, files in the run's directory; the plan stays
            // in the worker under its key, with the data files read once (docs/Worker.md, Resident plans)
            use crate::worker_supervisor::{Job, WorkerFailure};
            let sup = crate::worker_supervisor::supervisor(&conf).map_err(|m| (m, "MmetDiverged", None))?;
            let material = crate::contents::key_material(&ir, &model_id, &inputs, &conf.data_root, conf.max_tensor_bytes)
                .map_err(|e| diverged(&e))?;
            // the ONNX graphs the calls name, checked; a stored definition's content gets the contentHash it did not
            // have (Language.md 8.6)
            let graphs = crate::contents::graphs(&ir, &conf.data_root, conf.max_tensor_bytes).map_err(|e| diverged(&e))?;
            if recorded {
                for c in graphs.iter().filter_map(|g| g.checksum.as_ref()) {
                    let fields = [(c.key, Value::string(&c.id)), (c.field, Value::string(&c.value))];
                    write_value(ec, c.entity, &fields, false)
                        .map_err(|e| diverged(&MathError::new(text!("${problem}", problem = e))))?;
                }
            }
            let canonical = serde_json::json!({
                "ir": &ir,
                "engine": &engine,
                "defaults": request.defaults.iter().collect::<BTreeMap<_, _>>(),
                "choices": request.choices.iter().collect::<BTreeMap<_, _>>(),
                "data": material,
                "graphs": graphs.iter().map(|g| (&g.id, &g.sha256)).collect::<Vec<_>>(),
            });
            let plan_id = format!("{model_id}@{}", sha256_hex(canonical.to_string().as_bytes()));
            let weights = || {
                load(&inputs).map_err(|e| WorkerFailure::Data { code: e.code, message: e.text, record: e.record })
            };
            let job = Job {
                plan_id,
                engine: engine.clone(),
                model_id: Some(model_id.clone()),
                ir: &ir,
                inputs: &inputs,
                outputs: &computed,
                defaults: &request.defaults,
                choices: &request.choices,
                run_dir: &run_dir,
                weights: &weights,
                contents: &graphs,
            };
            return sup.run(&job, limit).map(with_curves).map_err(|f| match f {
                WorkerFailure::Timeout(_) => (
                    text!(
                        "timeout: the run went beyond max-run-seconds (${seconds} s), worker stopped",
                        seconds = conf.max_run_seconds
                    ),
                    "MmetTimeout",
                    None,
                ),
                WorkerFailure::Refused { code, message, transformation_id } => {
                    let mut e = match transformation_id {
                        Some(id) => MathError::at(message, &id),
                        None => MathError::new(message),
                    };
                    e.code = math_engines::run_code(&code);
                    diverged(&e)
                }
                WorkerFailure::Data { code, message, record } => {
                    diverged(&MathError { code, message: message.to_string(), text: message, record })
                }
                other => (other.text(), "MmetDiverged", None),
            });
        }
        inputs.tensors.extend(load(&inputs).map_err(|e| diverged(&e))?);
        let provider = registry.get(&engine).expect("chosen from the registry");
        let plan = provider.compile(&ir, &request).map_err(|e| diverged(&e))?;
        let budget = RunBudget::new(conf.max_run_seconds, conf.max_tensor_bytes);
        match execute_with_timeout(plan, inputs, budget, limit, &run_id) {
            Ok(out) => Ok(with_curves(out)),
            Err(Stopped::Failed(e)) => Err(diverged(&e)),
            Err(Stopped::Timeout) => Err(timeout()),
        }
    })();
    // never an empty result: every requested output is there, unless the solver proved there is no solution
    // (an infeasible or unsatisfiable model is an answer, with its status and no values)
    let unsolved = |out: &Outputs| {
        matches!(out.status.as_deref(), Some("Infeasible" | "Unbounded" | "InfeasibleOrUnbounded" | "Unsatisfiable"))
    };
    let mut specifications: HashMap<String, serde_json::Value> = HashMap::new();
    let outcome = outcome.and_then(|mut out| {
        for chart in &charts {
            if unsolved(&out) && chart.needs().iter().any(|n| !out.tensors.contains_key(n)) {
                continue;
            }
            let points = chart.points(&out).map_err(|e| diverged(&e))?;
            let spec = chart.specification(&points, &|uom| uom_abbreviation(ec, uom), &|id| {
                vocab.parameter_def(id).and_then(|d| d.default_value.clone())
            });
            let name = format!("{}{}", viz::PREFIX, chart.symbol);
            out.tensors.insert(name.clone(), viz::table(&points));
            specifications.insert(name, spec);
        }
        for layer in &layers {
            if unsolved(&out) && layer.needs().iter().any(|n| !out.tensors.contains_key(n)) {
                continue;
            }
            let series = layer.points(&out).map_err(|e| diverged(&e))?;
            let spec = layer.specification(&series, &|uom| uom_abbreviation(ec, uom), &|id| {
                vocab.parameter_def(id).and_then(|d| d.default_value.clone())
            });
            let name = format!("{}{}", viz::PREFIX, layer.name);
            out.tensors.insert(name.clone(), viz::layers_table(&series));
            specifications.insert(name, spec);
        }
        Ok(out)
    });
    let out = match outcome {
        Ok(out) => out,
        Err((message, event, stored)) => {
            if record_id.is_some() {
                finish_run(ec, &run_id, started, event, Some((&message.to_string(), stored.as_deref())), &summary, None, None)?;
            }
            tidy(&run_dir);
            return Err(named(&message));
        }
    };
    let no_solution = unsolved(&out);
    if !no_solution && let Some(missing) = outputs.iter().find(|o| !out.tensors.contains_key(*o)) {
        return Err(abort(text!("output `${output}` not produced by ${engine}", output = missing, engine)));
    }

    let mut results = ValueMap::default();
    let mut stored = serde_json::Map::new();
    // the `.npy` files written, removed when the results cannot be stored
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    // the results and the closing in one transaction (Language.md 11.1)
    let tx = match recorded {
        true => Some(
            ec.factory()
                .entity()
                .ok_or_else(|| LibError::new("no entity facade"))
                .and_then(|f| f.transactions_for("moqui.math.MathModelRun")?.scope(None)),
        ),
        false => None,
    };
    let publish = (|| -> Result<(), LibError> {
        let _authz = ec.disable_authz();
        if let Some(Err(e)) = &tx {
            return Err(LibError::new(e.to_string()));
        }
    // the outputs asked for (or the model's default ones) and the objective's value: what else the engine computed
    // on the way (the time samples of an ODE when only the states are asked) is not stored
    let mut names: Vec<&String> =
        out.tensors.keys().filter(|n| outputs.contains(n) || n.as_str() == "objective").collect();
    names.sort();
    for (n, name) in names.into_iter().enumerate() {
        let t = &out.tensors[name];
        let specification = specifications.get(name.as_str());
        if let (Some(spec), false) = (specification, recorded) {
            results.insert(name.clone(), moqui_lib::json::from_json(spec));
            continue;
        }
        let record = format!("{run_id}_Out_{}", n + 1);
        let what = match specification {
            Some(_) => Declared::table(),
            None => declared.get(name).cloned().unwrap_or_default(),
        };
        let kind = what.kind(t);
        let inline = t.bytes() <= conf.inline_result_bytes;
        // without persist the results are in the response only (Language.md 11.1)
        let write = |entity: &str, fields: &[(&str, Value)]| match recorded {
            true => write_value(ec, entity, fields, false).map(drop),
            false => Ok(()),
        };
        write(kind.entity, &what.record(&record, name, t))?;
        // the axes of a result over sets, each naming its set's type (Language.md 11.1)
        if recorded && what.parent.is_some() && kind.entity == "moqui.math.Tensor" {
            write_axes(ec, &record, &what, t)?;
        }
        if inline {
            if let Some((entity, key)) = kind.components {
                for i in 0..t.numel() {
                    let mut fields = crate::results::component(kind, &record, t, i);
                    fields.push((key, Value::string(format!("{record}_{i}"))));
                    write(entity, &fields)?;
                }
            }
            results.insert(name.clone(), tensor_value(t));
        } else if what.element_type(t) == "DtBool" {
            // a boolean result: a buffer of docs/BooleanBufferContract.md and its manifest beside it (BM5)
            let (manifest, payload) = bool_buffer(&what, t).map_err(|problem| fail(text!("result ${name}: ${problem}", name, problem)))?;
            let manifest = serde_json::to_vec(&manifest).map_err(|e| fail(text!("result ${name}: ${problem}", name, problem = e)))?;
            let sha = sha256_hex(&payload);
            let file_name = format!("{record}.bits");
            for (file, bytes) in [(file_name.clone(), &payload), (format!("{file_name}.json"), &manifest)] {
                std::fs::write(run_dir.join(&file), bytes).map_err(|e| fail(text!("result ${name}: ${problem}", name, problem = e)))?;
                files.push(run_dir.join(&file));
            }
            let location = format!("{run_id}/{file_name}");
            let (entity, key) = kind.content.expect("an array: a number is never in a file");
            write(
                entity,
                &[
                    (key, Value::string(&record)),
                    (kind.id, Value::string(&record)),
                    ("contentLocation", Value::string(&location)),
                    ("manifestLocation", Value::string(format!("{location}.json"))),
                    ("contentTypeEnumId", Value::string("TCntBoolBitmap")),
                    ("arrayEncodingEnumId", Value::string("TaeBoolPacked")),
                    ("arrayChecksum", Value::string(format!("sha256:{sha}"))),
                ],
            )?;
            let mut m = ValueMap::default();
            m.insert("location".into(), Value::string(&location));
            m.insert("manifest".into(), Value::string(format!("{location}.json")));
            m.insert("shape".into(), Value::List(t.shape.iter().map(|d| Value::I64(*d as i64)).collect()));
            m.insert("dtype".into(), Value::string("bool"));
            m.insert("sha256".into(), Value::string(&sha));
            results.insert(name.clone(), Value::Map(m));
        } else {
            let (data, dtype) = math_engines::tensor::write_typed_npy(t, what.element_type(t)).map_err(LibError::new)?;
            let sha = sha256_hex(&data);
            let file_name = format!("{record}.npy");
            std::fs::write(run_dir.join(&file_name), &data)
                .map_err(|e| fail(text!("result ${name}: ${problem}", name, problem = e)))?;
            files.push(run_dir.join(&file_name));
            let location = format!("{run_id}/{file_name}");
            let (entity, key) = kind.content.expect("an array: a number is never in a file");
            write(
                entity,
                &[
                    (key, Value::string(&record)),
                    (kind.id, Value::string(&record)),
                    ("contentLocation", Value::string(&location)),
                    ("contentTypeEnumId", Value::string("TCntNpy")),
                    ("arrayChecksum", Value::string(format!("sha256:{sha}"))),
                ],
            )?;
            let mut m = ValueMap::default();
            m.insert("location".into(), Value::string(&location));
            m.insert("shape".into(), Value::List(t.shape.iter().map(|d| Value::I64(*d as i64)).collect()));
            m.insert("dtype".into(), Value::string(dtype));
            m.insert("sha256".into(), Value::string(&sha));
            results.insert(name.clone(), Value::Map(m));
        }
        // a chart stores its points, and gives its specification
        if let Some(spec) = specification {
            results.insert(name.clone(), moqui_lib::json::from_json(spec));
        }
        write(
            "moqui.math.MathModelData",
            &[
                ("mathModelDataId", Value::string(format!("{run_id}_Data_{}", n + 1))),
                ("mathModelId", Value::string(&model_id)),
                ("sequenceNum", Value::I64(n as i64 + 1)),
                ("dataTypeEnumId", Value::string(kind.link)),
                ("purposeEnumId", Value::string("MmdpModelOutputs")),
                (kind.id, Value::string(&record)),
                ("generatedByRunId", Value::string(&run_id)),
                ("fromDate", now()),
            ],
        )?;
        stored.insert(name.clone(), serde_json::json!({ kind.id: record, "shape": t.shape }));
    }
    let mut messages = summary.clone();
    if let Some(st) = &out.status {
        messages.push_str(&format!("; solver status {st}"));
    }
    for m in &out.messages {
        messages.push_str("; ");
        messages.push_str(m);
    }
    // what a training measured (Language.md 8.14)
    if recorded && !out.measures.is_empty() {
        let mut fields = vec![("mathModelRunId", Value::string(&run_id))];
        for (field, whole) in PERFORMANCE {
            if let Some(v) = out.measures.get(*field) {
                fields.push((field, if *whole { Value::I64(*v as i64) } else { Value::F64(*v) }));
            }
        }
        fields.push(("totalDurationSec", Value::F64(started.elapsed().as_secs_f64())));
        write_value(ec, "moqui.math.MathModelPerf", &fields, true)?;
    }
    if recorded && !out.curve.is_empty() {
        store_curve(ec, &run_id, &model_id, &out.curve)?;
    }
    // the settings the engine read and what it derived from them, beside the digest (Language.md 8.0)
    if recorded && (!out.settings.is_empty() || !out.derived.is_empty()) {
        let mut with_settings = run_parameters.clone();
        with_settings["effectiveSettings"] = serde_json::json!(out.settings);
        with_settings["derivedSettings"] = serde_json::json!(out.derived);
        let fields = [("mathModelRunId", Value::string(&run_id)), ("parameters", Value::string(with_settings.to_string()))];
        write_value(ec, "moqui.math.MathModelRun", &fields, false)?;
    }
    if recorded {
        let stored = serde_json::Value::Object(std::mem::take(&mut stored)).to_string();
        finish_run(ec, &run_id, started, "MmetCompleted", None, &messages, Some(&stored), out.status.as_deref())?;
    }
    match tx {
        Some(Ok(tx)) => Ok(tx.commit()?),
        _ => Ok(()),
    }
    })();
    if let Err(e) = publish {
        // the transaction has rolled back: nothing of the results stays, nor their files
        for f in &files {
            let _ = std::fs::remove_file(f);
        }
        return Err(abort(text!("the results could not be stored: ${problem}", problem = e.to_string())));
    }

    tidy(&run_dir);
    let mut result = Parameters::new();
    // the texts read from records (Language.md 11.17): in the results of the call, the run keeps their SHA-256
    let mut results = results;
    for (symbol, text) in object_texts {
        results.insert(symbol, Value::string(text));
    }
    result.insert("results".to_string(), Value::Map(results));
    if let Some(id) = &record_id {
        result.insert("mathModelRunId".to_string(), Value::string(id));
    }
    result.insert("engine".to_string(), Value::string(&engine));
    result.insert("status".to_string(), out.status.map_or(Value::Null, Value::String));
    result.insert("diagnostics".to_string(), diags_to_value(&warnings));
    Ok(Ran { result, written: outputs, tensors: out.tensors })
}

pub fn get_provider_status(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    _parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let conf = MathConf::load(ec).map_err(fail)?;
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
        m.insert("version".into(), worker.versions.get(e).map_or(Value::Null, Value::string));
        m.insert("process".into(), Value::string("worker"));
        m.insert(
            "capabilities".into(),
            Value::List(worker.capabilities.get(e).into_iter().flatten().map(Value::string).collect()),
        );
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
    ws.insert("status".into(), Value::string(localized(&worker.status)));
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
    #[test]
    fn a_duration_is_stored_in_whole_microseconds() {
        use std::time::Duration;
        assert_eq!(super::micros(Duration::from_nanos(1_999)), 1);
        assert_eq!(super::micros(Duration::from_millis(2)), 2_000);
        assert_eq!(super::micros(Duration::from_secs(i64::MAX as u64 / 1_000_000 + 1)), i64::MAX);
        assert_eq!(super::micros(Duration::MAX), i64::MAX);
    }

    use super::*;

    /// Language.md 2.3: a whole number of the caller is exact or refused, however it comes; a float or an exponent
    /// is binary64 by choice. 2⁵³ + 1 and 2⁵³ must not become one number.
    #[test]
    fn a_whole_number_is_exact_or_refused() {
        let decimal = |s: &str| Value::Decimal(s.parse::<moqui_lib::format::Decimal>().unwrap());
        let kept = [
            (Value::I64(9_007_199_254_740_992), 9_007_199_254_740_992.0),
            (Value::I64(-9_007_199_254_740_991), -9_007_199_254_740_991.0),
            (Value::I64(1 << 60), (1u64 << 60) as f64),
            (Value::I64(i64::MIN), i64::MIN as f64),
            (Value::I32(i32::MAX), f64::from(i32::MAX)),
            (Value::I32(0), 0.0),
            (Value::Bool(true), 1.0),
            (Value::Bool(false), 0.0),
            (decimal("0.10"), 0.1),
            (decimal("9007199254740992.000000"), 9_007_199_254_740_992.0),
            (Value::string("-17"), -17.0),
            (Value::string("00017"), 17.0),
            (Value::string("9.007199254740993e15"), 9_007_199_254_740_992.0),
            (Value::F64(9_007_199_254_740_993_f64), 9_007_199_254_740_992.0),
            (Value::string("100000000000000000000"), 1e20),
        ];
        for (v, want) in kept {
            assert_eq!(to_f64(&v, "x").unwrap().unwrap().to_bits(), want.to_bits(), "{v:?}");
        }
        let refused = [
            Value::I64(9_007_199_254_740_993),
            Value::I64(-9_007_199_254_740_993),
            Value::I64(i64::MAX),
            decimal("9007199254740993"),
            decimal("9007199254740993.000000"),
            Value::string("9007199254740993"),
            Value::string("-9007199254740993.0"),
            Value::string("123456789012345678901234567890123456789012"),
            // i128::MAX becomes 2¹²⁷, and the cast back saturates to i128::MAX: still inexact
            Value::string("170141183460469231731687303715884105727"),
        ];
        for v in refused {
            let e = to_f64(&v, "inputs.n").unwrap().unwrap_err().to_string();
            assert!(e.starts_with("inputs.n: the whole number") && e.contains("Language.md 2.3"), "{v:?}: {e}");
        }
        assert!(to_f64(&Value::string("east"), "x").is_none());
        assert!(stored_f64(&Value::I64(9_007_199_254_740_993)).is_none(), "a stored inexact number is no number");
        // the run input: a scalar and a list refuse it by name, before the engines
        let e = numeric(&Value::List(vec![Value::I64(1), Value::I64(9_007_199_254_740_993)]), "n").unwrap_err().to_string();
        assert!(e.starts_with("inputs.n: the whole number 9007199254740993"), "{e}");
    }

    /// MC49, MC50: the engine of a method is that engine or an error, never another in its place. Without a worker, a
    /// method of a worker engine is refused, saying why and naming the methods that have an engine; a server engine
    /// is itself.
    #[test]
    fn a_method_whose_engine_is_not_there_is_refused_never_run_by_another() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/MoquiConf.xml")).unwrap();
        let mut conf = crate::conf::MathConf::parse_table(&text).unwrap();
        conf.worker_path = String::new();
        let registry = math_engines::ProviderRegistry::with_builtin_pure_rust();
        assert_eq!(choose_engine(&conf, "MmsmDirect", &registry).unwrap(), ("MmsmFaer".to_string(), false));
        for method in ["MmsmLibTorch", "MmsmOnnx", "MmsmSimplex"] {
            let e = choose_engine(&conf, method, &registry).unwrap_err().to_string();
            assert!(e.contains(&format!("(method {method}) not available: worker not installed")), "{e}");
            assert!(e.contains("alternatives:") && e.contains("MmsmDirect (MmsmFaer)"), "{e}");
        }
        let e = choose_engine(&conf, "MmsmJax", &registry).unwrap_err().to_string();
        assert!(e.starts_with("no engine for MmsmJax"), "{e}");
    }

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
        let t = TensorData { shape: vec![2, 2], data: vec![1., 2., 3., 4.], imaginary: None };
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
