//! `MathTool`: exposes `check`, `translate`, `run`, `status` via `ec.factory.getTool("Math")`.

use moqui_core::context::{Error, ExecutionContext, ExecutionContextFactory};
use moqui_core::native::{NativeRegistry, Parameters, Tool, ToolFactory};
use moqui_lib::object::{Value, ValueMap};
use std::sync::Arc;

const CLASS: &str = "moqui_math::tool::MathToolFactory";

pub(crate) fn register(registry: &mut NativeRegistry) -> Result<(), Error> {
    registry.tool(CLASS, || Arc::new(MathToolFactory))
}

#[derive(Default)]
struct MathToolFactory;

impl ToolFactory for MathToolFactory {
    fn name(&self) -> &str {
        "Math"
    }

    fn get_instance(&self, _parameters: &[Value]) -> Result<Arc<dyn Tool>, Error> {
        Ok(Arc::new(MathTool))
    }

    fn init(&self, _factory: &Arc<ExecutionContextFactory>) -> Result<(), Error> {
        Ok(())
    }

    fn type_declaration(&self) -> Option<&'static str> {
        Some(
            "{ check(text: string): { valid: boolean; diagnostics: any[] }; \
             translate(text: string): { xmlText: string; defs: string[]; models: string[] }; \
             run(text: string, inputs?: Record<string, any>): { results: Record<string, any> }; \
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
