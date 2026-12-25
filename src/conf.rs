//! The `<moqui-math>` element of the conf (T1.8, D13): roots, limits and the method → engine table. Nothing here is a
//! default of its own: the values come from `MoquiConf.xml` (each attribute there has its default and comment) or
//! from an override of it (`moqui_conf__moqui_math__<attr>`, `withConf`).

use math_text::{Text, text};
use moqui_core::context::ExecutionContext;
use moqui_lib::node::MNode;
use std::path::PathBuf;

/// The engines a worker may offer (docs/Worker.md); whether this worker offers one is known from its `Hello`.
pub const WORKER_ENGINES: &[&str] = &["MmsmLibTorch", "MmsmOnnx", "MmsmHighs", "MmsmScip"];

#[derive(Debug, Clone)]
pub struct MathConf {
    pub inline_result_bytes: usize,
    /// The most Taylor coefficients of a value in a derivation (Language.md 8.11).
    pub derivative_coefficients: usize,
    /// How samples are read, smoothed and derived when neither the call nor the function says it (docs/SampledFunctions.md).
    pub default_interpolation: String,
    pub smoothing_window: usize,
    pub smoothing_degree: usize,
    pub derivation_order: usize,
    pub derivation_extra_samples: usize,
    pub definition_write_seconds: u64,
    pub transformation_write_seconds: u64,
    pub query_batch_size: usize,
    /// The most records the blocks `∀` of a model may give in a run (Language.md 8.7).
    pub max_unrolled_records: usize,
    /// The limits of the expansion of components (Language.md 11.10).
    pub composition_max_depth: usize,
    pub composition_max_occurrences: usize,
    pub composition_max_statements: usize,
    /// The statuses of the life of a definition and of its components (Language.md 11.3, 11.12).
    pub component_refused_statuses: Vec<String>,
    pub component_warned_statuses: Vec<String>,
    pub approval_statuses: Vec<String>,
    pub component_release_statuses: Vec<String>,
    pub released_statuses: Vec<String>,
    /// `candle-host-steps="refuse"`: a model on an accelerator with an operation that reads values on the host is
    /// refused before computing (docs/Providers.md, Host steps).
    pub candle_refuse_host_steps: bool,
    pub worker_resident_plans: usize,
    pub worker_hello_seconds: u64,
    pub worker_close_seconds: u64,
    pub worker_ping_seconds: u64,
    pub worker_probe_seconds: u64,
    pub worker_retry_seconds: u64,
    pub worker_retry_max_seconds: u64,
    pub worker_poll_ms: u64,
    pub worker_poll_min_ms: u64,
    pub default_method: String,
    pub definition_sources: String,
    pub worker_path: String,
    pub run_root: PathBuf,
    pub data_root: PathBuf,
    pub max_run_seconds: u64,
    pub max_tensor_bytes: usize,
    pub worker_idle_seconds: u64,
    /// Worker processes run in parallel, one request at a time each (T6.3).
    pub worker_processes: usize,
    /// The most memory of a worker process, in megabytes; 0 is the memory of the machine.
    pub worker_max_memory_mb: u64,
    /// `<method-engine method engine>` in conf order.
    pub method_engine: Vec<(String, String)>,
}

/// Reads a numeric setting, or an error that names it.
fn number<T: std::str::FromStr>(value: &str, name: &str) -> Result<T, Text> {
    value.trim().parse().map_err(|_| {
        text!(
            "setting moqui-math@${name} not valid: `${value}` is not a positive integer",
            name,
            value
        )
    })
}

/// `candle-host-steps`: `allow` (or empty) or `refuse` (docs/Providers.md, Host steps).
fn refuse_host_steps(value: &str) -> Result<bool, Text> {
    match value.trim() {
        "" | "allow" => Ok(false),
        "refuse" => Ok(true),
        other => Err(text!("moqui-math@candle-host-steps is allow or refuse, not ${value}", value = other.to_string())),
    }
}

/// A list of `StatusItem` ids, comma-separated; empty is no status.
fn statuses(value: &str) -> Vec<String> {
    value.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect()
}

fn positive<T: std::str::FromStr + Default + PartialEq>(value: &str, name: &str) -> Result<T, Text> {
    let v = number::<T>(value, name)?;
    if v == T::default() {
        return Err(text!("setting moqui-math@${name} must be positive", name));
    }
    Ok(v)
}

impl MathConf {
    /// The conf of the running server; a relative root is under the runtime directory.
    pub fn load(ec: &ExecutionContext) -> Result<Self, Text> {
        let factory = ec.factory();
        let setting = |name: &str| factory.conf_setting("moqui-math", name);
        let text = factory.conf_text();
        let mut conf = Self::parse_table(&text)?;
        let runtime = factory.runtime_dir().to_path_buf();
        let root = |name: &str| -> Result<PathBuf, Text> {
            let v = setting(name);
            if v.is_empty() {
                return Err(text!("setting moqui-math@${name} is empty", name));
            }
            let p = PathBuf::from(v.strip_prefix("runtime/").unwrap_or(&v));
            Ok(if p.is_absolute() { p } else { runtime.join(p) })
        };
        // a relative worker path is under the runtime directory, as the roots
        let wp = setting("worker-path");
        conf.worker_path = if wp.trim().is_empty() {
            String::new()
        } else {
            root("worker-path")?.to_string_lossy().into_owned()
        };
        conf.inline_result_bytes = positive(&setting("inline-result-bytes"), "inline-result-bytes")?;
        conf.definition_write_seconds = positive(&setting("definition-write-seconds"), "definition-write-seconds")?;
        conf.transformation_write_seconds =
            positive(&setting("transformation-write-seconds"), "transformation-write-seconds")?;
        conf.query_batch_size = positive(&setting("query-batch-size"), "query-batch-size")?;
        conf.max_unrolled_records = positive(&setting("max-unrolled-records"), "max-unrolled-records")?;
        conf.composition_max_depth = positive(&setting("composition-max-depth"), "composition-max-depth")?;
        conf.composition_max_occurrences =
            positive(&setting("composition-max-occurrences"), "composition-max-occurrences")?;
        conf.composition_max_statements =
            positive(&setting("composition-max-statements"), "composition-max-statements")?;
        conf.component_refused_statuses = statuses(&setting("component-refused-statuses"));
        conf.component_warned_statuses = statuses(&setting("component-warned-statuses"));
        conf.approval_statuses = statuses(&setting("approval-statuses"));
        conf.component_release_statuses = statuses(&setting("component-release-statuses"));
        conf.released_statuses = statuses(&setting("released-statuses"));
        conf.candle_refuse_host_steps = refuse_host_steps(&setting("candle-host-steps"))?;
        conf.worker_resident_plans = positive(&setting("worker-resident-plans"), "worker-resident-plans")?;
        conf.worker_hello_seconds = positive(&setting("worker-hello-seconds"), "worker-hello-seconds")?;
        conf.worker_close_seconds = positive(&setting("worker-close-seconds"), "worker-close-seconds")?;
        conf.worker_ping_seconds = positive(&setting("worker-ping-seconds"), "worker-ping-seconds")?;
        conf.worker_probe_seconds = positive(&setting("worker-probe-seconds"), "worker-probe-seconds")?;
        conf.worker_retry_seconds = positive(&setting("worker-retry-seconds"), "worker-retry-seconds")?;
        conf.worker_retry_max_seconds = positive(&setting("worker-retry-max-seconds"), "worker-retry-max-seconds")?;
        conf.worker_poll_ms = positive(&setting("worker-poll-ms"), "worker-poll-ms")?;
        conf.worker_poll_min_ms = positive(&setting("worker-poll-min-ms"), "worker-poll-min-ms")?;
        conf.derivative_coefficients = positive(&setting("derivative-coefficients"), "derivative-coefficients")?;
        conf.smoothing_window = positive(&setting("smoothing-window"), "smoothing-window")?;
        conf.smoothing_degree = number(&setting("smoothing-degree"), "smoothing-degree")?;
        conf.derivation_order = positive(&setting("derivation-order"), "derivation-order")?;
        conf.derivation_extra_samples = positive(&setting("derivation-extra-samples"), "derivation-extra-samples")?;
        if conf.smoothing_degree >= conf.smoothing_window {
            return Err(text!(
                "setting moqui-math@smoothing-degree must be below smoothing-window"
            ));
        }
        conf.default_interpolation = setting("default-interpolation");
        if math_engines::sampled::Interpolation::of(&conf.default_interpolation).is_none() {
            return Err(text!(
                "setting moqui-math@${name} not valid: `${value}`",
                name = "default-interpolation",
                value = &conf.default_interpolation
            ));
        }
        conf.default_method = setting("default-method");
        if conf.default_method.trim().is_empty() {
            return Err(text!("invalid moqui-math@default-method"));
        }
        conf.definition_sources = setting("definition-sources");
        if conf.definition_sources.trim().is_empty() {
            return Err(text!("invalid moqui-math@definition-sources"));
        }
        conf.run_root = root("run-root")?;
        conf.data_root = root("data-root")?;
        conf.max_run_seconds = number(&setting("max-run-seconds"), "max-run-seconds")?;
        conf.max_tensor_bytes = number(&setting("max-tensor-bytes"), "max-tensor-bytes")?;
        conf.worker_idle_seconds = number(&setting("worker-idle-seconds"), "worker-idle-seconds")?;
        conf.worker_processes = number(&setting("worker-processes"), "worker-processes")?;
        conf.worker_max_memory_mb = number(&setting("worker-max-memory-mb"), "worker-max-memory-mb")?;
        if conf.worker_processes == 0 {
            return Err(text!(
                "setting moqui-math@worker-processes not valid: it must be at least 1"
            ));
        }
        if conf.max_run_seconds == 0 {
            return Err(text!(
                "setting moqui-math@max-run-seconds not valid: it must be above 0"
            ));
        }
        if conf.inline_result_bytes < std::mem::size_of::<f64>()
            || conf.worker_poll_min_ms > conf.worker_poll_ms
            || conf.worker_retry_seconds > conf.worker_retry_max_seconds
            || !conf.definition_sources.starts_with("dbresource://")
            || !conf.definition_sources.ends_with('/')
            || conf.max_tensor_bytes == 0
        {
            return Err(text!("inconsistent moqui-math limits or definition-sources"));
        }
        conf.engine_for(&conf.default_method)?;
        Ok(conf)
    }

    /// The `<method-engine>` table of a conf text.
    pub fn parse_table(conf_text: &str) -> Result<Self, Text> {
        let root = MNode::parse_text_raw("conf", conf_text)
            .map_err(|e| text!("the conf cannot be read: ${problem}", problem = e))?;
        let mut method_engine = Vec::new();
        if let Some(mm) = root.children_named("moqui-math").into_iter().next() {
            for me in mm.children_named("method-engine") {
                let method = me.attribute("method").unwrap_or_default();
                let engine = me.attribute("engine").unwrap_or_default();
                if method.is_empty() || engine.is_empty() {
                    return Err(text!(
                        "setting moqui-math/method-engine not valid: method and engine are needed"
                    ));
                }
                method_engine.push((method, engine));
            }
        }
        Ok(Self {
            inline_result_bytes: 0,
            derivative_coefficients: 0,
            default_interpolation: String::new(),
            smoothing_window: 0,
            smoothing_degree: 0,
            derivation_order: 0,
            derivation_extra_samples: 0,
            definition_write_seconds: 0,
            transformation_write_seconds: 0,
            query_batch_size: 0,
            max_unrolled_records: 0,
            composition_max_depth: 0,
            composition_max_occurrences: 0,
            composition_max_statements: 0,
            component_refused_statuses: Vec::new(),
            component_warned_statuses: Vec::new(),
            approval_statuses: Vec::new(),
            component_release_statuses: Vec::new(),
            released_statuses: Vec::new(),
            candle_refuse_host_steps: false,
            worker_resident_plans: 0,
            worker_hello_seconds: 0,
            worker_close_seconds: 0,
            worker_ping_seconds: 0,
            worker_probe_seconds: 0,
            worker_retry_seconds: 0,
            worker_retry_max_seconds: 0,
            worker_poll_ms: 0,
            worker_poll_min_ms: 0,
            default_method: String::new(),
            definition_sources: String::new(),
            worker_path: String::new(),
            run_root: PathBuf::new(),
            data_root: PathBuf::new(),
            max_run_seconds: 0,
            max_tensor_bytes: 0,
            worker_idle_seconds: 0,
            worker_processes: 0,
            worker_max_memory_mb: 0,
            method_engine,
        })
    }

    /// The rows of `<method-engine>` whose engine is neither one of `server` (the server's registry) nor one of
    /// [`WORKER_ENGINES`]: a warning at startup, an error at the run, never another engine in its place.
    pub fn unknown_engines(&self, server: &[&str]) -> Vec<(String, String)> {
        self.method_engine
            .iter()
            .filter(|(_, e)| !server.contains(&e.as_str()) && !WORKER_ENGINES.contains(&e.as_str()))
            .cloned()
            .collect()
    }

    /// The engine of a solving method, or "no engine for <method>".
    pub fn engine_for(&self, method: &str) -> Result<&str, Text> {
        self.method_engine
            .iter()
            .find(|(m, _)| m == method)
            .map(|(_, e)| e.as_str())
            .ok_or_else(|| text!("no engine for ${method}", method))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_comes_from_the_component_conf() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/MoquiConf.xml")).unwrap();
        let conf = MathConf::parse_table(&text).unwrap();
        assert_eq!(conf.engine_for("MmsmInteriorPoint").unwrap(), "MmsmClarabel");
        assert_eq!(conf.engine_for("MmsmOdeBdf").unwrap(), "MmsmDiffsol");
        assert_eq!(
            conf.engine_for("MmsmJax").unwrap_err().to_string(),
            "no engine for MmsmJax"
        );
    }

    #[test]
    fn every_engine_of_the_component_conf_is_known_and_an_unknown_one_is_named() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/MoquiConf.xml")).unwrap();
        let registry = crate::engines::registry();
        let server: Vec<&str> = registry.providers().map(|p| p.engine()).collect();
        assert_eq!(MathConf::parse_table(&text).unwrap().unknown_engines(&server), vec![]);
        let odd = MathConf::parse_table(
            "<moqui-conf><moqui-math><method-engine method=\"MmsmSimplex\" engine=\"MmsmHighs\"/>\
             <method-engine method=\"MmsmJax\" engine=\"MmsmJaxEngine\"/></moqui-math></moqui-conf>",
        )
        .unwrap();
        assert_eq!(
            odd.unknown_engines(&server),
            vec![("MmsmJax".to_string(), "MmsmJaxEngine".to_string())]
        );
    }

    #[test]
    fn host_steps_are_allowed_or_refused_and_nothing_else() {
        assert_eq!(refuse_host_steps("allow").unwrap(), false);
        assert_eq!(refuse_host_steps("").unwrap(), false);
        assert_eq!(refuse_host_steps(" refuse ").unwrap(), true);
        let err = refuse_host_steps("warn").unwrap_err().to_string();
        assert!(err.contains("moqui-math@candle-host-steps") && err.contains("warn"), "{err}");
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/MoquiConf.xml")).unwrap();
        assert!(text.contains("candle-host-steps=\"allow\""));
    }

    #[test]
    fn an_invalid_number_names_the_setting() {
        let err = number::<u64>("ten", "max-run-seconds").unwrap_err().to_string();
        assert!(err.contains("moqui-math@max-run-seconds"), "{err}");
    }
}
