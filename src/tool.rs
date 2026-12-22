//! `MathTool`: exposes `check`, `translate`, `run`, `status` via `ec.factory.getTool("Math")`; `MathScriptRunner`: a
//! `.math` as a script.

use moqui_core::context::{Error, ExecutionContext, ExecutionContextFactory};
#[cfg(feature = "script-runner")]
use moqui_core::native::ScriptRunner;
use moqui_core::native::{NativeRegistry, Parameters, Tool, ToolFactory};
use moqui_lib::object::{Value, ValueMap};
use std::sync::Arc;

const CLASS: &str = "moqui_math::tool::MathToolFactory";

pub(crate) fn register(registry: &mut NativeRegistry) -> Result<(), Error> {
    registry.tool(CLASS, || Arc::new(MathToolFactory))?;
    #[cfg(feature = "script-runner")]
    registry.script_runner("moqui_math::tool::MathScriptRunner", Arc::new(MathScriptRunner))?;
    Ok(())
}

/// `<script location="….math"/>`: the symbols are names of the context (docs/Usage.md).
#[cfg(feature = "script-runner")]
struct MathScriptRunner;

#[cfg(feature = "script-runner")]
impl ScriptRunner for MathScriptRunner {
    fn run(&self, ec: &ExecutionContext, location: &str) -> Result<Value, Error> {
        let (result, written) = crate::services::run_script(ec, location, &moqui_core::script::context_value)
            .map_err(|e| Error::new(e.to_string()))?;
        if let Some(Value::Map(results)) = result.get("results") {
            // a symbol the solver found no value for is null, never the value of an earlier run
            for name in &written {
                let value = results.get(name.as_str()).cloned().unwrap_or(Value::Null);
                moqui_core::script::set_context_name(name, value)?;
            }
        }
        Ok(Value::Map(result.into_iter().collect()))
    }
}

/// The parameters of `run#MathModel` that `run({…})` takes.
const RUN_PARAMETERS: [&str; 8] = [
    "text",
    "location",
    "mathModelId",
    "modelName",
    "inputs",
    "outputs",
    "persist",
    "replace",
];

#[derive(Default)]
struct MathToolFactory;

impl ToolFactory for MathToolFactory {
    fn name(&self) -> &str {
        "Math"
    }

    fn get_instance(&self, _parameters: &[Value]) -> Result<Arc<dyn Tool>, Error> {
        Ok(Arc::new(MathTool))
    }

    /// Checks the `<method-engine>` table against the known engines: an unknown one is a warning here and an error
    /// when a run asks for it, never another engine in its place (docs/Providers.md).
    fn init(&self, factory: &Arc<ExecutionContextFactory>) -> Result<(), Error> {
        match crate::conf::MathConf::parse_table(&factory.conf_text()) {
            Ok(conf) => {
                let registry = crate::engines::registry();
                let server: Vec<&str> = registry.providers().map(|p| p.engine()).collect();
                for (method, engine) in conf.unknown_engines(&server) {
                    tracing::warn!(%method, %engine, "moqui-math: <method-engine> names an engine neither the server nor a worker has");
                }
            }
            Err(e) => tracing::warn!(error = %e, "moqui-math: the <method-engine> table cannot be read"),
        }
        Ok(())
    }

    fn type_declaration(&self) -> Option<&'static str> {
        Some(
            "{ check(text: string): { valid: boolean; diagnostics: any[] }; \
             translate(text: string): { xmlText: string; defs: string[]; models: string[] }; \
             run(text: string, inputs?: Record<string, any>): { results: Record<string, any>; engine: string; status: string | null; mathModelRunId?: string; diagnostics: any[] }; \
             run(request: { text?: string; location?: string; mathModelId?: string; modelName?: string; \
             inputs?: Record<string, any>; outputs?: string[]; persist?: boolean; replace?: boolean }): { results: Record<string, any>; engine: string; status: string | null; mathModelRunId?: string; diagnostics: any[] }; \
             status(): { engines: string[]; workerStatus: Record<string, any> } }",
        )
    }
}

struct MathTool;

impl Tool for MathTool {
    fn methods(&self) -> &'static [&'static str] {
        &["check", "translate", "run", "status"]
    }

    fn call(&self, ec: &ExecutionContext, method: &str, args: &[Value]) -> Result<Value, Error> {
        let mut params = Parameters::new();
        if let Some(arg0) = args.first() {
            params.insert("text".to_string(), arg0.clone());
        }
        let dummy = moqui_core::native::ServiceInfo {
            name: "moqui.math.MathTool",
            service_type: "rust",
            location: "moqui_math::tool::MathTool",
            method,
        };
        let res = match method {
            "check" => crate::services::check_math(ec, &dummy, &params),
            "translate" => crate::services::translate_math(ec, &dummy, &params),
            // run({location, inputs, outputs, …}): the parameters of run#MathModel (docs/Usage.md)
            "run" if matches!(args.first(), Some(Value::Map(_))) => {
                let mut request = Parameters::new();
                if let Some(Value::Map(m)) = args.first() {
                    for (name, value) in m.iter() {
                        if !RUN_PARAMETERS.contains(&name.as_str()) {
                            return Err(Error::new(format!(
                                "MathTool.run has no parameter `{name}`: it takes {}",
                                RUN_PARAMETERS.join(", ")
                            )));
                        }
                        request.insert(name.to_string(), value.clone());
                    }
                }
                crate::services::run_math_model(ec, &dummy, &request)
            }
            "run" => {
                if let Some(inputs) = args.get(1) {
                    params.insert("inputs".to_string(), inputs.clone());
                }
                crate::services::run_math_model(ec, &dummy, &params)
            }
            "status" => crate::services::get_provider_status(ec, &dummy, &params),
            _ => return Err(Error::new(format!("MathTool has no method `{method}`"))),
        };
        let out_map = res.map_err(|e| Error::new(e.to_string()))?;
        let map: ValueMap = out_map.into_iter().collect();
        Ok(Value::Map(map))
    }
}
