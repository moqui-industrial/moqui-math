//! Native `type="rust"` service implementations for `moqui.math.MathServices.*`.

use crate::path_guard::resolve_under_root;
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Diagnostic, Options, check, translate};
use moqui_core::context::{Error, ExecutionContext};
use moqui_core::native::{NativeRegistry, Parameters, ServiceInfo};
use moqui_lib::error::Error as LibError;
use moqui_lib::object::{Value, ValueMap};
use std::path::PathBuf;

pub(crate) fn register(registry: &mut NativeRegistry) -> Result<(), Error> {
    registry.service_function(moqui_core::service_location!(check_math), check_math)?;
    registry.service_function(moqui_core::service_location!(translate_math), translate_math)?;
    registry.service_function(moqui_core::service_location!(load_math), load_math)?;
    registry.service_function(moqui_core::service_location!(run_math_model), run_math_model)?;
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
    let diags = check(&src, &file, &vocab);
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
    match translate(&src, &file, &vocab, &Options::default()) {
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

pub fn load_math(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    let persist = matches!(parameters.get("persist"), Some(Value::Bool(true)));
    if persist {
        require_permission("MATH_MODEL_EDIT")?;
    } else {
        require_permission("MATH_MODEL_RUN")?;
    }
    let (src, file) = read_source(ec, parameters, false)?;
    let vocab = SeedVocabulary::load_from_component_dir(&component_dir(ec))
        .map_err(LibError::new)?;
    let tr = translate(&src, &file, &vocab, &Options::default()).map_err(|diags| {
        LibError::new(
            diags
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;
    let _ir = MathIr::from_seed_xml(&tr.xml).map_err(LibError::new)?;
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
    Ok(out)
}

pub fn run_math_model(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let (src, file) = read_source(ec, parameters, true)?;
    let vocab = SeedVocabulary::load_from_component_dir(&component_dir(ec))
        .map_err(LibError::new)?;
    let tr = translate(&src, &file, &vocab, &Options::default()).map_err(|diags| {
        LibError::new(
            diags
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("; "),
        )
    })?;
    let ir = MathIr::from_seed_xml(&tr.xml).map_err(LibError::new)?;

    if let Some(method) = &ir.solving_method_enum_id
        && matches!(
            method.as_str(),
            "MmsmJax" | "MmsmJaxJit" | "MmsmOrTools" | "MmsmPetscTao" | "MmsmJena"
                | "MmsmFem" | "MmsmFdm" | "MmsmDg" | "MmsmSem" | "MmsmMeshless"
                | "MmsmHeuristicGA" | "MmsmTabu" | "MmsmAugLag" | "MmsmAdmm"
                | "MmsmLibTorchTraining"
        )
    {
        return Err(LibError::new(format!("nessuna engine per {method}")));
    }

    let reg = math_engines::ProviderRegistry::with_builtin_pure_rust();
    let engine_id = match ir.solving_method_enum_id.as_deref() {
        Some("MmsmDirect") | None => "MmsmReference",
        Some(other) => other,
    };
    if crate::worker_supervisor::is_worker_method(engine_id) {
        let wp = crate::worker_supervisor::require_worker_path("")
            .map_err(LibError::new)?;
        let run_root = ec.factory().runtime_dir().join("math/runs");
        let client = crate::worker_supervisor::WorkerClient::spawn(&wp, &run_root)
            .map_err(LibError::new)?;
        client.shutdown();
    }
    let mut results_map = ValueMap::default();
    if let Some(provider) = reg.get(engine_id) {
        let mut plan = provider
            .compile(&ir, &math_engines::PlanRequest { outputs: Vec::new() })
            .map_err(|e| LibError::new(e.to_string()))?;
        let outs = plan
            .execute(
                &math_engines::Inputs::default(),
                &math_engines::RunBudget::default(),
            )
            .map_err(|e| LibError::new(e.to_string()))?;
        for (sym, td) in outs.tensors {
            let vals: Vec<Value> = td.data.into_iter().map(Value::F64).collect();
            results_map.insert(sym, Value::List(vals));
        }
    }

    let mut out = Parameters::new();
    out.insert("results".to_string(), Value::Map(results_map));
    out.insert("diagnostics".to_string(), Value::List(Vec::new()));
    Ok(out)
}

pub fn get_provider_status(
    _ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    _parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let mut out = Parameters::new();
    let engines = vec![
        Value::String("MmsmReference".to_string()),
        Value::String("MmsmFaer".to_string()),
        Value::String("MmsmClarabel".to_string()),
        Value::String("MmsmArgmin".to_string()),
        Value::String("MmsmPumpkin".to_string()),
        Value::String("MmsmDiffsol".to_string()),
    ];
    out.insert("engines".to_string(), Value::List(engines));
    let mut ws = ValueMap::default();
    ws.insert("status".to_string(), Value::String("not_started".to_string()));
    out.insert("workerStatus".to_string(), Value::Map(ws));
    Ok(out)
}
