//! Pure-Rust execution providers and registry (`MmsmReference`, `MmsmFaer`,
//! `MmsmClarabel`, `MmsmArgmin`, `MmsmPumpkin`, `MmsmDiffsol`).

pub mod argmin_provider;
pub mod clarabel_provider;
pub mod decomp;
pub mod faer_provider;
pub mod ode_provider;
pub mod pumpkin_provider;
pub mod tensor;
pub mod viz;

use math_ir::MathIr;
use std::collections::HashMap;
use std::sync::Arc;
use tensor::TensorData;

#[derive(Debug, Clone)]
pub struct PlanRequest {
    pub outputs: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Inputs {
    pub tensors: HashMap<String, TensorData>,
    pub sets: HashMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Default)]
pub struct Outputs {
    pub tensors: HashMap<String, TensorData>,
}

#[derive(Debug, Clone)]
pub struct RunBudget {
    pub max_run_seconds: u64,
    pub max_tensor_bytes: usize,
}

impl Default for RunBudget {
    fn default() -> Self {
        Self {
            max_run_seconds: 600,
            max_tensor_bytes: 1024 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MathError {
    pub message: String,
}

impl MathError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
        }
    }
}

impl std::fmt::Display for MathError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for MathError {}

pub trait Plan: Send {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError>;
}

pub trait MathProvider: Send + Sync {
    fn engine(&self) -> &'static str;
    fn capabilities(&self) -> &[&'static str];
    fn compile(&self, ir: &MathIr, plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError>;
}

#[derive(Default)]
pub struct ProviderRegistry {
    providers: HashMap<String, Arc<dyn MathProvider>>,
}

impl ProviderRegistry {
    pub fn with_builtin_pure_rust() -> Self {
        let mut reg = Self::default();
        reg.register(Arc::new(ReferenceProvider));
        reg
    }

    pub fn register(&mut self, provider: Arc<dyn MathProvider>) {
        self.providers
            .insert(provider.engine().to_string(), provider);
    }

    pub fn get(&self, engine: &str) -> Option<&Arc<dyn MathProvider>> {
        self.providers.get(engine)
    }
}

pub struct ReferenceProvider;

impl MathProvider for ReferenceProvider {
    fn engine(&self) -> &'static str {
        "MmsmReference"
    }

    fn capabilities(&self) -> &[&'static str] {
        &[
            "TtTensorAdd",
            "TtTensorSub",
            "TtTensorMul",
            "TtTensorDiv",
            "TtMatrixProduct",
            "TtTensorReLu",
            "TtTensorGelu",
            "TtTensorSilu",
            "TtTensorSigmoid",
            "TtTensorTanh",
            "TtTensorSoftmax",
            "TtLayerNorm",
            "TtRMSNorm",
            "TtScaledDotProductAttention",
        ]
    }

    fn compile(&self, ir: &MathIr, _plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError> {
        Ok(Box::new(ReferencePlan { ir: ir.clone() }))
    }
}

struct ReferencePlan {
    ir: MathIr,
}

impl Plan for ReferencePlan {
    fn execute(&mut self, inputs: &Inputs, _budget: &RunBudget) -> Result<Outputs, MathError> {
        let mut out = Outputs::default();
        for (k, v) in &inputs.tensors {
            out.tensors.insert(k.clone(), v.clone());
        }
        if let Some(tfs) = self.ir.entities.get("moqui.math.Transformation") {
            for (_tf_id, attrs) in tfs {
                let tt = attrs
                    .get("transformationTypeEnumId")
                    .map(|s| s.as_str())
                    .unwrap_or("");
                if tt == "TtTensorReLu"
                    && let Some(sym) = attrs.get("symbol")
                    && let Some(first) = inputs.tensors.values().next()
                {
                    out.tensors.insert(sym.clone(), tensor::relu(first));
                }
            }
        }
        Ok(out)
    }
}
