//! `run#Transformation` (Language.md 11.6): an expression of the database run alone, with no model around it, and its
//! value written in the record that the expression names as its result.

use crate::conf::MathConf;
use crate::l10n::fail;
use crate::services::{
    INLINE_RESULT_BYTES, Stopped, choose_engine, component_dir, execute_with_timeout, placed, read_inputs,
    require_permission, tensor_value, writing,
};
use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use math_engines::transformation::Alone;
use math_engines::{MathError, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use math_text::text;
use moqui_core::context::ExecutionContext;
use moqui_core::entity::{Condition, EntityFacade};
use moqui_core::native::{Parameters, ServiceInfo};
use moqui_core::transaction::TransactionAttribute;
use moqui_lib::error::Error as LibError;
use moqui_lib::object::{Value, ValueMap};
use std::time::Duration;

/// The longest the writing of a result may take.
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);

/// The service's location (MathServices.xml).
pub(crate) const LOCATION: &str = moqui_core::service_location!(run_transformation);

pub fn run_transformation(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    parameters: &Parameters,
) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let (persist, _) = writing(parameters)?;
    let named = |name: &str| parameters.get(name).and_then(Value::as_str).filter(|s| !s.is_empty());
    let id = named("transformationId").ok_or_else(|| LibError::new("transformationId is required"))?;
    // as a model without `solved by` (Language.md 8.6)
    let method = named("solvingMethodEnumId").unwrap_or("MmsmDirect");
    // the records have no .math place: an error names its record (Language.md 11.5)
    let failed = |e: MathError| fail(placed(&e, None));

    let conf = MathConf::load(ec).map_err(fail)?;
    let vocab = SeedVocabulary::load_from_component_dir(&component_dir(ec)).map_err(LibError::new)?;
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let stored = {
        let _authz = ec.disable_authz();
        crate::persist::read_transformation(&facade, &component_dir(ec), id)?
    };
    let ir = stored.ok_or_else(|| {
        failed(MathError::coded_free(
            "E016",
            text!("transformationId ${id} not found", id),
        ))
    })?;
    let alone = Alone::new(ir, id).map_err(failed)?;
    if persist && let Some(c) = alone.computed.iter().find(|c| c.record.is_none()) {
        return Err(fail(text!(
            "persist=true: the Transformation ${id} names no record for its result `${name}`",
            id,
            name = &c.symbol
        )));
    }

    let mut view = ModelView::new(&alone.ir, Some(id)).map_err(failed)?;
    math_engines::check::structure(&view).map_err(failed)?;
    let registry = crate::engines::registry();
    let (engine, in_worker) = choose_engine(&conf, method, &registry).map_err(fail)?;
    if in_worker {
        return Err(fail(text!(
            "engine ${engine} is in the worker, which runs models only: run the Transformation ${id} in a model",
            engine,
            id
        )));
    }
    let mut inputs = read_inputs(parameters, &conf)?;
    alone.check_symbols(&view, &inputs).map_err(failed)?;
    view.bind_inputs(&inputs).map_err(failed)?;
    let files =
        crate::contents::load(&alone.ir, id, &inputs, &conf.data_root, conf.max_tensor_bytes).map_err(failed)?;
    inputs.tensors.extend(files.tensors);

    let outputs: Vec<String> = alone.computed.iter().map(|c| c.symbol.clone()).collect();
    let request = crate::binding::plan_request(id, &outputs, &vocab);
    let provider = registry.get(&engine).expect("chosen from the registry");
    let plan = provider.compile(&alone.ir, &request).map_err(failed)?;
    let budget = RunBudget::new(conf.max_run_seconds, conf.max_tensor_bytes);
    let out = execute_with_timeout(plan, inputs, budget, Duration::from_secs(conf.max_run_seconds), id).map_err(
        |stopped| match stopped {
            Stopped::Failed(e) => failed(e),
            Stopped::Timeout => fail(text!(
                "timeout: the run went beyond max-run-seconds (${seconds} s)",
                seconds = conf.max_run_seconds
            )),
        },
    )?;

    let mut values: Vec<(&math_engines::transformation::Computed, &TensorData)> = Vec::new();
    for c in &alone.computed {
        let value = out.tensors.get(&c.symbol).ok_or_else(|| {
            fail(text!(
                "output `${output}` not produced by ${engine}",
                output = &c.symbol,
                engine = &engine
            ))
        })?;
        values.push((c, value));
    }
    if persist {
        let _authz = ec.disable_authz();
        facade
            .default_transactions()?
            .run(TransactionAttribute::UseOrBegin, Some(WRITE_TIMEOUT), || {
                for (c, value) in &values {
                    if let Some((entity, record)) = &c.record {
                        write_result(&facade, &view, entity, record, value)?;
                    }
                }
                Ok::<(), LibError>(())
            })?;
    }

    let results: ValueMap = values
        .iter()
        .map(|(c, value)| (c.symbol.clone(), tensor_value(value)))
        .collect();
    let mut result = Parameters::new();
    result.insert("results".to_string(), Value::Map(results));
    result.insert("engine".to_string(), Value::string(&engine));
    result.insert("status".to_string(), out.status.map_or(Value::Null, Value::String));
    Ok(result)
}

/// The value of a `Parameter`, or the components of an array in place of those it has.
fn write_result(
    facade: &EntityFacade,
    view: &ModelView<'_>,
    entity: &str,
    id: &str,
    value: &TensorData,
) -> Result<(), LibError> {
    let refused = |problem| {
        fail(text!("the result cannot be written in ${entity} ${id}: ${problem}", entity, id, problem = @problem))
    };
    if value.data.iter().any(|x| !x.is_finite()) {
        return Err(refused(text!("it has values that are not finite")));
    }
    if entity == "moqui.math.Parameter" {
        let [x] = value.data.as_slice() else {
            return Err(refused(text!(
                "its shape is ${shape}, not a number",
                shape = format!("{:?}", value.shape)
            )));
        };
        let mut row = facade.make_value(entity)?;
        row.set("parameterId", Value::string(id));
        row.set("numericValue", Value::F64(*x));
        row.create_or_update(facade)?;
        return Ok(());
    }
    let declared = view.shape(entity, id).map_err(|e| refused(e.text))?;
    if declared != value.shape {
        return Err(refused(text!(
            "its shape is ${shape}, the record's is ${declared}",
            shape = format!("{:?}", value.shape),
            declared = format!("{declared:?}")
        )));
    }
    let bytes = value.data.len() * 8;
    if bytes > INLINE_RESULT_BYTES {
        return Err(refused(text!(
            "${bytes} bytes beyond ${limit}",
            bytes,
            limit = INLINE_RESULT_BYTES
        )));
    }
    let (owner, components, ty, dense) = match entity {
        "moqui.math.Vector" => (
            "vectorId",
            "moqui.math.VectorComponent",
            "componentTypeEnumId",
            "VctCanonical",
        ),
        "moqui.math.Matrix" => (
            "matrixId",
            "moqui.math.MatrixComponent",
            "componentTypeEnumId",
            "MctCanonical",
        ),
        _ => ("tensorId", "moqui.math.TensorElement", "elementTypeEnumId", "TctDense"),
    };
    let of_record = |entity: &str| -> Result<_, LibError> {
        Ok(facade
            .find(entity)?
            .condition(Condition::equals(owner, Value::string(id)))
            .use_cache(false))
    };
    if !of_record(&format!("{entity}Content"))?.list()?.is_empty() {
        return Err(refused(text!("its values are in a data file")));
    }
    if components == "moqui.math.TensorElement" {
        let elements: Vec<Value> = of_record(components)?
            .list()?
            .iter()
            .filter_map(|e| e.get("tensorElementId").cloned())
            .collect();
        if !elements.is_empty() {
            facade
                .find("moqui.math.TensorElementIndex")?
                .condition(Condition::is_in("tensorElementId", elements))
                .delete_all()?;
        }
    }
    of_record(components)?.delete_all()?;
    for (i, x) in value.data.iter().enumerate() {
        let mut row = facade.make_value(components)?;
        row.set_sequenced_id_primary(facade)?;
        row.set(owner, Value::string(id));
        match components {
            "moqui.math.VectorComponent" => row.set("dimensionIndex", Value::I64(i as i64)),
            "moqui.math.MatrixComponent" => {
                row.set("rowIndex", Value::I64((i / declared[1]) as i64));
                row.set("colIndex", Value::I64((i % declared[1]) as i64))
            }
            _ => row.set("linearIndex", Value::I64(i as i64)),
        }
        row.set(ty, Value::string(dense));
        row.set("realValue", Value::F64(*x));
        row.create(facade)?;
    }
    Ok(())
}
