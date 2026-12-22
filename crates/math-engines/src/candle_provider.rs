//! Pure-Rust Candle execution provider (`MmsmCandle`, `MmsmCandleTraining`, F4–F5).
//!
//! Evaluates `MathIr` DAGs directly on `candle_core::Tensor` across CPU, CUDA, Metal, and Vulkan backends
//! (matching the exact framework `moqui/candle` revision) without silent CPU fallbacks.

use std::collections::HashMap;

use candle_core::{DType, Device, IndexOp, Tensor};
use math_ir::MathIr;

use crate::candle_training;
use crate::model::{ModelView, Operand, OperandRef, SymbolKind};
use crate::tensor::{TensorData, broadcast_shape};
use crate::{Inputs, MathError, MathProvider, Outputs, Plan, PlanRequest, RunBudget, Text, text};

/// Supported Candle target backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CandleBackend {
    #[default]
    Cpu,
    Cuda(usize),
    Metal(usize),
    Vulkan(usize),
}

impl CandleBackend {
    pub fn label(&self) -> String {
        match self {
            Self::Cpu => "cpu".to_string(),
            Self::Cuda(i) => format!("cuda:{i}"),
            Self::Metal(i) => format!("metal:{i}"),
            Self::Vulkan(i) => format!("vulkan:{i}"),
        }
    }

    /// Resolve to a real Candle `Device` without silent fallback to CPU.
    pub fn to_device(&self) -> Result<Device, MathError> {
        match self {
            Self::Cpu => Ok(Device::Cpu),
            Self::Cuda(ord) => {
                if !cfg!(feature = "candle-cuda") {
                    return Err(MathError::coded_free(
                        "E013",
                        text!("Candle CUDA backend requested (cuda:${ord}) but `candle-cuda` feature is not enabled", ord),
                    ));
                }
                Device::new_cuda(*ord).map_err(|e| {
                    MathError::coded_free(
                        "E013",
                        text!("Candle CUDA device ${ord} unavailable: ${err}", ord, err = e.to_string()),
                    )
                })
            }
            Self::Metal(ord) => {
                if !cfg!(feature = "candle-metal") {
                    return Err(MathError::coded_free(
                        "E013",
                        text!("Candle Metal backend requested (metal:${ord}) but `candle-metal` feature is not enabled", ord),
                    ));
                }
                Device::new_metal(*ord).map_err(|e| {
                    MathError::coded_free(
                        "E013",
                        text!("Candle Metal device ${ord} unavailable: ${err}", ord, err = e.to_string()),
                    )
                })
            }
            Self::Vulkan(ord) => {
                if !cfg!(feature = "candle-vulkan") {
                    return Err(MathError::coded_free(
                        "E013",
                        text!("Candle Vulkan backend requested (vulkan:${ord}) but `candle-vulkan` feature is not enabled", ord),
                    ));
                }
                Device::new_vulkan(*ord).map_err(|e| {
                    MathError::coded_free(
                        "E013",
                        text!("Candle Vulkan device ${ord} unavailable: ${err}", ord, err = e.to_string()),
                    )
                })
            }
        }
    }
}

/// Operations actually implemented in `CandleEval`'s dispatcher.
pub const OPERATIONS: &[&str] = &[
    "TtTensorAdd",
    "TtTensorSub",
    "TtTensorMul",
    "TtTensorDiv",
    "TtTensorNeg",
    "TtTensorNegate",
    "TtMinimize",
    "TtMaximize",
    "TtTensorPow",
    "TtTensorSqrt",
    "TtTensorExp",
    "TtTensorLog",
    "TtTensorCos",
    "TtTensorSin",
    "TtTensorTanh",
    "TtTensorAbs",
    "TtTensorReLu",
    "TtTensorGelu",
    "TtTensorSilu",
    "TtTensorSigmoid",
    "TtTensorSoftmax",
    "TtTensorLogSoftmax",
    "TtMatrixProduct",
    "TtVectorDot",
    "TtTensorElement",
    "TtMatrixTranspose",
    "TtTensorSum",
    "TtAffine",
    "TtNorm",
    "TtLayerNorm",
    "TtRMSNorm",
    "TtScaledDotProductAttention",
    "TtMultiHeadAttention",
    "TtEmbedding",
    "TtTensorReshape",
    "TtTensorConcat",
    "TtTensorErf",
    "TtTensorCeil",
    "TtTensorFloor",
    "TtTensorRound",
    "TtTensorSign",
    "TtTensorReciprocal",
    "TtTensorClamp",
    "TtTensorElu",
    "TtTensorLeakyReLu",
    "TtTensorMaximum",
    "TtTensorMinimum",
    "TtTensorEq",
    "TtTensorNe",
    "TtTensorLt",
    "TtTensorLe",
    "TtTensorGt",
    "TtTensorGe",
    "TtTensorWhere",
    "TtTensorMean",
    "TtTensorVar",
    "TtTensorMax",
    "TtTensorMin",
    "TtTensorArgMax",
    "TtTensorArgMin",
    "TtTensorCumSum",
    "TtLossMse",
    "TtLossL1",
    "TtLossBceWithLogits",
    "TtLossCrossEntropy",
    "TtDropout",
];

#[derive(Debug, Clone, Default)]
pub struct CandleProvider {
    pub backend: CandleBackend,
    pub dtype: Option<DType>,
}

impl CandleProvider {
    pub fn with_backend(backend: CandleBackend, dtype: Option<DType>) -> Self {
        Self { backend, dtype }
    }

    pub fn from_descriptor(backend: &str, ordinal: usize, dtype: &str) -> Result<Self, MathError> {
        let b = match backend.trim().to_ascii_lowercase().as_str() {
            "" | "cpu" => CandleBackend::Cpu,
            "cuda" => CandleBackend::Cuda(ordinal),
            "metal" => CandleBackend::Metal(ordinal),
            "vulkan" => CandleBackend::Vulkan(ordinal),
            other => {
                return Err(MathError::coded_free(
                    "E013",
                    text!("Unsupported Candle backend in resourceDescriptor: ${other}", other),
                ));
            }
        };
        let dt = match dtype.trim().to_ascii_lowercase().as_str() {
            "" => None,
            "float64" | "f64" => Some(DType::F64),
            "float32" | "f32" => Some(DType::F32),
            "bfloat16" | "bf16" => Some(DType::BF16),
            "float16" | "f16" => Some(DType::F16),
            other => {
                return Err(MathError::coded_free(
                    "E013",
                    text!("Unsupported Candle dtype in resourceDescriptor: ${other}", other),
                ));
            }
        };
        if let Some(d) = dt {
            Self::validate_dtype_for_device(d, b)?;
        }
        Ok(Self { backend: b, dtype: dt })
    }

    pub fn validate_dtype_for_device(dtype: DType, backend: CandleBackend) -> Result<(), MathError> {
        match (backend, dtype) {
            (CandleBackend::Metal(_) | CandleBackend::Vulkan(_), DType::F64) => Err(MathError::coded_free(
                "E013",
                text!(
                    "Candle backend ${b} does not support float64; select float32 or bfloat16",
                    b = backend.label()
                ),
            )),
            _ => Ok(()),
        }
    }
}

impl MathProvider for CandleProvider {
    fn engine(&self) -> &'static str {
        "MmsmCandle"
    }

    fn version(&self) -> &'static str {
        "candle-0.11.1"
    }

    fn capabilities(&self) -> &[&'static str] {
        OPERATIONS
    }

    fn compile(&self, ir: &MathIr, plan: &PlanRequest) -> Result<Box<dyn Plan>, MathError> {
        let mut view = ModelView::new(ir, plan.model_id.as_deref())?;
        view.set_request(plan);
        if view.complex_array().is_some() {
            return Err(MathError::coded_free(
                "E013",
                text!("MmsmCandle does not support complex numbers"),
            ));
        }
        let default_dtype = match self.backend {
            CandleBackend::Cpu | CandleBackend::Cuda(_) => DType::F64,
            CandleBackend::Metal(_) | CandleBackend::Vulkan(_) => DType::F32,
        };
        let dtype = self.dtype.unwrap_or(default_dtype);
        Self::validate_dtype_for_device(dtype, self.backend)?;
        let device = self.backend.to_device()?;
        let is_training = view.method.as_deref() == Some("MmsmCandleTraining")
            || !view.linked("MmdpTrainingData", "indexEnumTypeId").is_empty();
        Ok(Box::new(CandlePlan {
            ir: ir.clone(),
            plan: plan.clone(),
            backend: self.backend,
            device,
            dtype,
            is_training,
        }))
    }
}

struct CandlePlan {
    ir: MathIr,
    plan: PlanRequest,
    backend: CandleBackend,
    device: Device,
    dtype: DType,
    is_training: bool,
}

impl Plan for CandlePlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        budget.check()?;
        let mut view = ModelView::new(&self.ir, self.plan.model_id.as_deref())?;
        view.set_request(&self.plan);
        let mut settled = inputs.clone();
        view.settle_inputs(&mut settled)?;
        view.bind_inputs(&settled)?;

        if self.is_training {
            return candle_training::train(&view, &settled, &self.device, self.dtype, self.backend, budget);
        }

        let mut ev = CandleEval::new(&view, &self.device, self.dtype, false);
        for sym in view.symbols().filter(|s| s.kind == SymbolKind::Array) {
            if let Some(td) = view.given(&sym.name) {
                ev.arguments.insert(sym.record.clone(), to_candle(td, &self.device, self.dtype, &sym.record)?);
            }
        }
        let mut targets: Vec<String> = self.plan.outputs.clone();
        if targets.is_empty() {
            targets = view
                .symbols()
                .filter(|s| view.transformation_of(&s.name).is_some())
                .map(|s| s.name.clone())
                .collect();
        }
        let mut out = Outputs::default();
        for name in targets {
            budget.check()?;
            if let Some(sym) = view.symbol(&name) {
                let t = ev.symbol_value(&sym.record)?;
                out.tensors.insert(name, from_candle(&t, &sym.record)?);
            }
        }
        out.status = Some("Solved".to_string());
        out.messages.push(format!("engine=MmsmCandle backend={}", self.backend.label()));
        Ok(out)
    }
}

pub(crate) fn ce(e: candle_core::Error, record: &str) -> MathError {
    MathError::at(Text::from(format!("Candle: {e}")), record)
}

pub(crate) fn to_candle(td: &TensorData, device: &Device, dtype: DType, record: &str) -> Result<Tensor, MathError> {
    if td.imaginary.is_some() {
        return Err(MathError::coded(
            "E013",
            text!("Candle does not support complex tensors"),
            record,
        ));
    }
    let t = Tensor::from_vec(td.data.clone(), td.shape.as_slice(), &Device::Cpu).map_err(|e| ce(e, record))?;
    let t = if t.dtype() != dtype {
        t.to_dtype(dtype).map_err(|e| ce(e, record))?
    } else {
        t
    };
    if !matches!(device, Device::Cpu) {
        t.to_device(device).map_err(|e| ce(e, record))
    } else {
        Ok(t)
    }
}

pub(crate) fn from_candle(t: &Tensor, record: &str) -> Result<TensorData, MathError> {
    let cpu = if !matches!(t.device(), Device::Cpu) {
        t.to_device(&Device::Cpu).map_err(|e| ce(e, record))?
    } else {
        t.clone()
    };
    let f64_t = if cpu.dtype() != DType::F64 {
        cpu.to_dtype(DType::F64).map_err(|e| ce(e, record))?
    } else {
        cpu
    };
    let shape = f64_t.dims().to_vec();
    let data = f64_t.flatten_all().map_err(|e| ce(e, record))?.to_vec1::<f64>().map_err(|e| ce(e, record))?;
    TensorData::new(shape, data).map_err(|m| MathError::at(m, record))
}

pub(crate) fn scalar_tensor(val: f64, device: &Device, dtype: DType, record: &str) -> Result<Tensor, MathError> {
    let t = Tensor::new(val, &Device::Cpu).map_err(|e| ce(e, record))?;
    let t = if t.dtype() != dtype {
        t.to_dtype(dtype).map_err(|e| ce(e, record))?
    } else {
        t
    };
    if !matches!(device, Device::Cpu) {
        t.to_device(device).map_err(|e| ce(e, record))
    } else {
        Ok(t)
    }
}

pub(crate) struct CandleEval<'v, 'a> {
    pub view: &'v ModelView<'a>,
    pub device: &'v Device,
    pub dtype: DType,
    pub training: bool,
    pub arguments: HashMap<String, Tensor>,
    cache: HashMap<String, Tensor>,
}

impl<'v, 'a> CandleEval<'v, 'a> {
    pub fn new(view: &'v ModelView<'a>, device: &'v Device, dtype: DType, training: bool) -> Self {
        Self {
            view,
            device,
            dtype,
            training,
            arguments: HashMap::new(),
            cache: HashMap::new(),
        }
    }

    pub fn symbol_value(&mut self, record: &str) -> Result<Tensor, MathError> {
        if let Some(t) = self.arguments.get(record) {
            return Ok(t.clone());
        }
        if let Some(t) = self.cache.get(record) {
            return Ok(t.clone());
        }
        if let Some(sym) = self.view.symbol_of_record(record) {
            if let Some(tid) = self.view.transformation_of(&sym.name) {
                let t = self.transformation(&tid)?;
                self.cache.insert(record.to_string(), t.clone());
                return Ok(t);
            }
            if let Some(td) = self.view.given(&sym.name) {
                let t = to_candle(td, self.device, self.dtype, record)?;
                self.cache.insert(record.to_string(), t.clone());
                return Ok(t);
            }
        }
        Err(MathError::coded(
            "E001",
            text!("symbol ${record} has no value", record),
            record,
        ))
    }

    pub fn operand(&mut self, op: &OperandRef) -> Result<Tensor, MathError> {
        match &op.operand {
            Operand::Parameter(r) | Operand::Vector(r) | Operand::Matrix(r) | Operand::Tensor(r) => {
                self.symbol_value(r)
            }
            Operand::Transformation(tid) => self.transformation(tid),
            Operand::Enum(e) => Err(MathError::coded_free(
                "E013",
                text!("unexpected enum operand ${e} in numeric context", e),
            )),
        }
    }

    fn role_pred(ops: &[OperandRef], pred: impl Fn(&str) -> bool) -> Option<OperandRef> {
        ops.iter().find(|o| pred(&o.role)).cloned()
    }

    fn param_f64(&self, ops: &[OperandRef], def: &str) -> Result<Option<f64>, MathError> {
        for o in ops {
            if let Operand::Parameter(p) = &o.operand
                && self.view.parameter_def(p) == Some(def)
            {
                return self.view.parameter_value(p).map(Some);
            }
        }
        Ok(None)
    }

    fn one_based_dim(&self, rank: usize, dim_ir: i64, id: &str) -> Result<usize, MathError> {
        let d = if dim_ir < 0 {
            rank as i64 + dim_ir
        } else {
            dim_ir
        };
        if d < 0 || d >= rank as i64 {
            return Err(MathError::coded(
                "E014",
                text!("Transformation ${id}: dim ${dim_ir} out of range for rank ${rank}", id, dim_ir, rank),
                id,
            ));
        }
        Ok(d as usize)
    }

    fn transformation(&mut self, id: &str) -> Result<Tensor, MathError> {
        if let Some(t) = self.cache.get(id) {
            return Ok(t.clone());
        }
        let op = self
            .view
            .transformation(id)
            .ok_or_else(|| MathError::at(text!("missing transformation ${id}", id), id))?
            .clone();
        let ty = op.get("transformationTypeEnumId").map(String::as_str).unwrap_or("").to_string();
        let ops = self.view.operands(id).to_vec();

        let left = Self::role_pred(&ops, |r| r.contains("Left"));
        let right = Self::role_pred(&ops, |r| r.contains("Right"));
        let single = Self::role_pred(&ops, |r| r == "TotSingle");
        let get_first = |r: &str| -> Option<OperandRef> { Self::role_pred(&ops, |role| role == r) };
        let need = |o: Option<OperandRef>, what: &str| -> Result<OperandRef, MathError> {
            o.ok_or_else(|| MathError::at(text!("Transformation ${id} (${ty}): missing ${what}", id, ty, what), id))
        };

        let result = match ty.as_str() {
            "TtTensorAdd" => {
                let a = self.operand(&need(left.clone().or_else(|| single.clone()), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_add(&b).map_err(|e| ce(e, id))
            }
            "TtTensorSub" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_sub(&b).map_err(|e| ce(e, id))
            }
            "TtTensorMul" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_mul(&b).map_err(|e| ce(e, id))
            }
            "TtTensorDiv" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_div(&b).map_err(|e| ce(e, id))
            }
            "TtTensorNeg" | "TtTensorNegate" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                x.neg().map_err(|e| ce(e, id))
            }
            "TtMinimize" | "TtMaximize" => self.operand(&need(single.clone(), "TotSingle")?),
            "TtTensorPow" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_pow(&b).map_err(|e| ce(e, id))
            }
            "TtTensorSqrt" => self.operand(&need(single.clone(), "TotSingle")?)?.sqrt().map_err(|e| ce(e, id)),
            "TtTensorExp" => self.operand(&need(single.clone(), "TotSingle")?)?.exp().map_err(|e| ce(e, id)),
            "TtTensorLog" => self.operand(&need(single.clone(), "TotSingle")?)?.log().map_err(|e| ce(e, id)),
            "TtTensorCos" => self.operand(&need(single.clone(), "TotSingle")?)?.cos().map_err(|e| ce(e, id)),
            "TtTensorSin" => self.operand(&need(single.clone(), "TotSingle")?)?.sin().map_err(|e| ce(e, id)),
            "TtTensorTanh" => self.operand(&need(single.clone(), "TotSingle")?)?.tanh().map_err(|e| ce(e, id)),
            "TtTensorAbs" => self.operand(&need(single.clone(), "TotSingle")?)?.abs().map_err(|e| ce(e, id)),
            "TtTensorErf" => self.operand(&need(single.clone(), "TotSingle")?)?.erf().map_err(|e| ce(e, id)),
            "TtTensorCeil" => self.operand(&need(single.clone(), "TotSingle")?)?.ceil().map_err(|e| ce(e, id)),
            "TtTensorFloor" => self.operand(&need(single.clone(), "TotSingle")?)?.floor().map_err(|e| ce(e, id)),
            "TtTensorRound" => self.operand(&need(single.clone(), "TotSingle")?)?.round().map_err(|e| ce(e, id)),
            "TtTensorSign" => self.operand(&need(single.clone(), "TotSingle")?)?.sign().map_err(|e| ce(e, id)),
            "TtTensorReciprocal" => self.operand(&need(single.clone(), "TotSingle")?)?.recip().map_err(|e| ce(e, id)),
            "TtTensorReLu" => self.operand(&need(single.clone(), "TotSingle")?)?.relu().map_err(|e| ce(e, id)),
            "TtTensorGelu" => self.operand(&need(single.clone(), "TotSingle")?)?.gelu().map_err(|e| ce(e, id)),
            "TtTensorSilu" => self.operand(&need(single.clone(), "TotSingle")?)?.silu().map_err(|e| ce(e, id)),
            "TtTensorSigmoid" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                candle_nn::ops::sigmoid(&x).map_err(|e| ce(e, id))
            }
            "TtTensorElu" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let alpha = self.param_f64(&ops, "EluAlpha")?.unwrap_or(1.0);
                x.elu(alpha).map_err(|e| ce(e, id))
            }
            "TtTensorLeakyReLu" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let slope = self.param_f64(&ops, "LeakyReluSlope")?.unwrap_or(0.01);
                candle_nn::ops::leaky_relu(&x, slope).map_err(|e| ce(e, id))
            }
            "TtTensorSoftmax" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let dim = match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => self.one_based_dim(x.rank(), d as i64, id)?,
                    None => x.rank().saturating_sub(1),
                };
                candle_nn::ops::softmax(&x, dim).map_err(|e| ce(e, id))
            }
            "TtTensorLogSoftmax" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let dim = match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => self.one_based_dim(x.rank(), d as i64, id)?,
                    None => x.rank().saturating_sub(1),
                };
                candle_nn::ops::log_softmax(&x, dim).map_err(|e| ce(e, id))
            }
            "TtDropout" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let p = self.param_f64(&ops, "DropoutProbability")?.unwrap_or(0.5) as f32;
                if self.training && p > 0.0 {
                    candle_nn::ops::dropout(&x, p).map_err(|e| ce(e, id))
                } else {
                    Ok(x)
                }
            }
            "TtMatrixProduct" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                match (a.rank(), b.rank()) {
                    (2, 1) => {
                        let b2 = b.unsqueeze(1).map_err(|e| ce(e, id))?;
                        a.matmul(&b2).and_then(|r| r.squeeze(1)).map_err(|e| ce(e, id))
                    }
                    (1, 2) => {
                        let a2 = a.unsqueeze(0).map_err(|e| ce(e, id))?;
                        a2.matmul(&b).and_then(|r| r.squeeze(0)).map_err(|e| ce(e, id))
                    }
                    (1, 1) => {
                        let a2 = a.unsqueeze(0).map_err(|e| ce(e, id))?;
                        let b2 = b.unsqueeze(1).map_err(|e| ce(e, id))?;
                        a2.matmul(&b2).and_then(|r| r.reshape(())).map_err(|e| ce(e, id))
                    }
                    _ => a.broadcast_matmul(&b).map_err(|e| ce(e, id)),
                }
            }
            "TtVectorDot" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_mul(&b).and_then(|m| m.sum_all()).map_err(|e| ce(e, id))
            }
            "TtMatrixTranspose" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                if x.rank() < 2 {
                    Ok(x)
                } else {
                    x.t().map_err(|e| ce(e, id))
                }
            }
            "TtAffine" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let w = self.operand(&need(Self::role_pred(&ops, |r| r.starts_with("TotKernel")), "TotKernel")?)?;
                let prod = match (x.rank(), w.rank()) {
                    (2, 1) => x.matmul(&w.unsqueeze(1).map_err(|e| ce(e, id))?).and_then(|r| r.squeeze(1)),
                    _ => x.broadcast_matmul(&w),
                }
                .map_err(|e| ce(e, id))?;
                if let Some(b_ref) = Self::role_pred(&ops, |r| r.starts_with("TotBias")) {
                    let b = self.operand(&b_ref)?;
                    prod.broadcast_add(&b).map_err(|e| ce(e, id))
                } else {
                    Ok(prod)
                }
            }
            "TtNorm" => {
                // R1: scaled L2 / Frobenius norm to avoid overflow/underflow at 1e+/-200
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let abs_x = x.abs().map_err(|e| ce(e, id))?;
                let kind = ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(k) => Some(k.as_str()),
                    _ => None,
                });
                match kind {
                    Some("NoVec1") => abs_x.sum_all(),
                    Some("NoVecInf") => abs_x.max_all(),
                    Some("NoMat1") if x.rank() == 2 => abs_x.sum(0).and_then(|v| v.max_all()),
                    Some("NoMatInf") if x.rank() == 2 => abs_x.sum(1).and_then(|v| v.max_all()),
                    None | Some("NoVecDefault" | "NoVec2" | "NoMatFrobenius") => {
                        let scale = abs_x.max_all().map_err(|e| ce(e, id))?.detach();
                        let m = scale.to_dtype(DType::F64).and_then(|v| v.to_scalar::<f64>()).map_err(|e| ce(e, id))?;
                        if m == 0.0 {
                            x.sum_all().and_then(|s| s.affine(0.0, 0.0))
                        } else {
                            x.broadcast_div(&scale).and_then(|v| v.sqr()).and_then(|v| v.sum_all())
                                .and_then(|v| v.sqrt()).and_then(|v| v.broadcast_mul(&scale))
                        }
                    }
                    Some(k) => return Err(MathError::coded("E013", text!("Unsupported norm ${k}", k), id)),
                }.map_err(|e| ce(e, id))
            }
            "TtTensorSum" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => {
                        let dim = self.one_based_dim(x.rank(), d as i64, id)?;
                        x.sum(dim).map_err(|e| ce(e, id))
                    }
                    None => x.sum_all().map_err(|e| ce(e, id)),
                }
            }
            "TtTensorMean" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => {
                        let dim = self.one_based_dim(x.rank(), d as i64, id)?;
                        x.mean(dim).map_err(|e| ce(e, id))
                    }
                    None => x.mean_all().map_err(|e| ce(e, id)),
                }
            }
            "TtTensorVar" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let correction = self.param_f64(&ops, "VarCorrection")?.or_else(|| self.view.default_of("VarCorrection"))
                    .ok_or_else(|| MathError::at(text!("Missing VarCorrection"), id))?;
                let keep = self.param_f64(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                let axis = self.param_f64(&ops, "ReductionDim")?.map(|d| self.one_based_dim(x.rank(), d as i64, id)).transpose()?;
                let n = axis.map_or_else(|| x.elem_count(), |d| x.dims()[d]);
                let mean = match axis {
                    Some(d) => x.mean_keepdim(d),
                    None => x.mean_all(),
                }.map_err(|e| ce(e, id))?;
                let squares = x.broadcast_sub(&mean).and_then(|v| v.sqr()).map_err(|e| ce(e, id))?;
                let sum = match axis {
                    Some(d) if keep => squares.sum_keepdim(d),
                    Some(d) => squares.sum(d),
                    None if keep => squares.sum_all().and_then(|v| v.reshape(vec![1; x.rank()])),
                    None => squares.sum_all(),
                }.map_err(|e| ce(e, id))?;
                let denominator = n as f64 - correction;
                let factor = if denominator > 0.0 { denominator.recip() } else { f64::NAN };
                sum.affine(factor, 0.0).map_err(|e| ce(e, id))
            }
            "TtTensorMax" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => {
                        let dim = self.one_based_dim(x.rank(), d as i64, id)?;
                        x.max(dim).map_err(|e| ce(e, id))
                    }
                    None => x.max_all().map_err(|e| ce(e, id)),
                }
            }
            "TtTensorMin" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => {
                        let dim = self.one_based_dim(x.rank(), d as i64, id)?;
                        x.min(dim).map_err(|e| ce(e, id))
                    }
                    None => x.min_all().map_err(|e| ce(e, id)),
                }
            }
            "TtTensorArgMax" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let dim = match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => self.one_based_dim(x.rank(), d as i64, id)?,
                    None => x.rank().saturating_sub(1),
                };
                x.argmax(dim).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorArgMin" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let dim = match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => self.one_based_dim(x.rank(), d as i64, id)?,
                    None => x.rank().saturating_sub(1),
                };
                x.argmin(dim).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorCumSum" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let dim = match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => self.one_based_dim(x.rank(), d as i64, id)?,
                    None => x.rank().saturating_sub(1),
                };
                x.cumsum(dim).map_err(|e| ce(e, id))
            }
            "TtTensorMaximum" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_maximum(&b).map_err(|e| ce(e, id))
            }
            "TtTensorMinimum" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_minimum(&b).map_err(|e| ce(e, id))
            }
            "TtTensorClamp" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let lo = self.param_f64(&ops, "ClampMin")?.unwrap_or(f64::NEG_INFINITY);
                let hi = self.param_f64(&ops, "ClampMax")?.unwrap_or(f64::INFINITY);
                x.clamp(lo, hi).map_err(|e| ce(e, id))
            }
            "TtTensorEq" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_eq(&b).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorNe" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_ne(&b).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorLt" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_lt(&b).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorLe" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_le(&b).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorGt" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_gt(&b).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorGe" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                a.broadcast_ge(&b).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorWhere" => {
                let c = self.operand(&need(get_first("TotCondition"), "TotCondition")?)?.to_dtype(DType::U8).map_err(|e| ce(e, id))?;
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                let shape = broadcast_shape(c.dims(), &broadcast_shape(a.dims(), b.dims()).map_err(|m| MathError::at(m, id))?)
                    .map_err(|m| MathError::at(m, id))?;
                let c = c.broadcast_as(shape.as_slice()).map_err(|e| ce(e, id))?;
                let a = a.broadcast_as(shape.as_slice()).map_err(|e| ce(e, id))?;
                let b = b.broadcast_as(shape.as_slice()).map_err(|e| ce(e, id))?;
                c.where_cond(&a, &b).map_err(|e| ce(e, id))
            }
            "TtLayerNorm" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let eps = self.param_f64(&ops, "LayerNormEpsilon")?.unwrap_or(1e-5);
                let last = *x.dims().last().ok_or_else(|| MathError::coded("E014", text!("LayerNorm requires rank >= 1"), id))?;
                let last_dim = x.rank() - 1;
                let w = match Self::role_pred(&ops, |r| r.starts_with("TotKernel")) {
                    Some(r) => self.operand(&r)?,
                    None => Tensor::ones(last, self.dtype, self.device).map_err(|e| ce(e, id))?,
                };
                let b = match Self::role_pred(&ops, |r| r.starts_with("TotBias")) {
                    Some(r) => self.operand(&r)?,
                    None => Tensor::zeros(last, self.dtype, self.device).map_err(|e| ce(e, id))?,
                };
                let mean = x.mean_keepdim(last_dim).map_err(|e| ce(e, id))?;
                let centered = x.broadcast_sub(&mean).map_err(|e| ce(e, id))?;
                let var = centered
                    .sqr()
                    .and_then(|s| s.mean_keepdim(last_dim))
                    .map_err(|e| ce(e, id))?;
                let std = (var + eps).and_then(|v| v.sqrt()).map_err(|e| ce(e, id))?;
                let norm = centered.broadcast_div(&std).map_err(|e| ce(e, id))?;
                norm.broadcast_mul(&w)
                    .and_then(|t| t.broadcast_add(&b))
                    .map_err(|e| ce(e, id))
            }
            "TtRMSNorm" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let eps = self.param_f64(&ops, "RmsNormEpsilon")?.unwrap_or(1e-5);
                let last = *x.dims().last().ok_or_else(|| MathError::coded("E014", text!("RMSNorm requires rank >= 1"), id))?;
                let last_dim = x.rank() - 1;
                let w = match Self::role_pred(&ops, |r| r.starts_with("TotKernel")) {
                    Some(r) => self.operand(&r)?,
                    None => Tensor::ones(last, self.dtype, self.device).map_err(|e| ce(e, id))?,
                };
                let rms = x
                    .sqr()
                    .and_then(|s| s.mean_keepdim(last_dim))
                    .and_then(|m| m + eps)
                    .and_then(|v| v.sqrt())
                    .map_err(|e| ce(e, id))?;
                x.broadcast_div(&rms)
                    .and_then(|t| t.broadcast_mul(&w))
                    .map_err(|e| ce(e, id))
            }
            "TtEmbedding" => {
                let ids = self.operand(&need(single.clone(), "TotSingle")?)?;
                let w = self.operand(&need(Self::role_pred(&ops, |r| r.starts_with("TotKernel")), "TotKernel")?)?;
                let rows = w.dims().first().copied().unwrap_or(0);
                let host_ids = from_candle(&ids, id)?;
                if let Some(bad) = host_ids.data.iter().find(|v| v.fract() != 0.0 || **v < 0.0 || **v >= rows as f64) {
                    return Err(MathError::coded(
                        "E019",
                        text!("Transformation ${id} (TtEmbedding): id ${bad} out of range 0..${rows}", id, bad, rows),
                        id,
                    ));
                }
                let idx = ids.to_dtype(DType::U32).map_err(|e| ce(e, id))?;
                w.embedding(&idx).map_err(|e| ce(e, id))
            }
            "TtScaledDotProductAttention" => {
                let q = if let Some(r) = get_first("TotQueryTensor") {
                    self.operand(&r)?
                } else {
                    self.operand(&need(single.clone(), "TotSingle")?)?
                };
                let k = self.operand(&need(get_first("TotKeyTensor"), "TotKeyTensor")?)?;
                let v = self.operand(&need(get_first("TotValueTensor"), "TotValueTensor")?)?;
                let dk = *q.dims().last().ok_or_else(|| MathError::coded("E014", text!("SDPA requires rank >= 2"), id))?;
                let scale = self.param_f64(&ops, "AttentionScale")?.unwrap_or_else(|| 1.0 / (dk as f64).sqrt());
                let scores = q.matmul(&k.t().map_err(|e| ce(e, id))?).map_err(|e| ce(e, id))?;
                let scaled = (scores * scale).map_err(|e| ce(e, id))?;
                let masked = if let Some(m_ref) = get_first("TotMaskTensor") {
                    let m = self.operand(&m_ref)?;
                    scaled.broadcast_add(&m).map_err(|e| ce(e, id))?
                } else {
                    scaled
                };
                let attn = candle_nn::ops::softmax_last_dim(&masked).map_err(|e| ce(e, id))?;
                attn.matmul(&v).map_err(|e| ce(e, id))
            }
            "TtMultiHeadAttention" => {
                let x_in = self.operand(&need(single.clone(), "TotSingle")?)?;
                let was_2d = x_in.rank() == 2;
                let x = if was_2d {
                    x_in.unsqueeze(0).map_err(|e| ce(e, id))?
                } else {
                    x_in
                };
                if x.rank() != 3 {
                    return Err(MathError::coded(
                        "E014",
                        text!("TtMultiHeadAttention expects rank 2 or 3 input"),
                        id,
                    ));
                }
                let (b_sz, t_len, d_model) = x.dims3().map_err(|e| ce(e, id))?;
                let heads = self
                    .param_f64(&ops, "NumHeads")?
                    .map(|h| h as usize)
                    .filter(|&h| h > 0)
                    .ok_or_else(|| MathError::coded("E014", text!("TtMultiHeadAttention: NumHeads is missing"), id))?;
                if d_model % heads != 0 {
                    return Err(MathError::coded(
                        "E014",
                        text!("TtMultiHeadAttention: embedding dim must be divisible by NumHeads"),
                        id,
                    ));
                }
                let d_head = d_model / heads;

                let wq = self.operand(&need(get_first("TotQueryKernel"), "TotQueryKernel")?)?;
                let wk = self.operand(&need(get_first("TotKeyKernel"), "TotKeyKernel")?)?;
                let wv = self.operand(&need(get_first("TotValueKernel"), "TotValueKernel")?)?;
                let wo = self.operand(&need(get_first("TotOutputKernel"), "TotOutputKernel")?)?;
                let bq = get_first("TotQueryBias").map(|r| self.operand(&r)).transpose()?;
                let bk = get_first("TotKeyBias").map(|r| self.operand(&r)).transpose()?;
                let bv = get_first("TotValueBias").map(|r| self.operand(&r)).transpose()?;
                let bo = get_first("TotOutputBias").map(|r| self.operand(&r)).transpose()?;
                let mask_t = get_first("TotMaskTensor").map(|r| self.operand(&r)).transpose()?;

                let proj = |inp: &Tensor, w: &Tensor, bias: Option<&Tensor>| -> Result<Tensor, MathError> {
                    let wt = w.t().map_err(|e| ce(e, id))?;
                    let out = inp.broadcast_matmul(&wt).map_err(|e| ce(e, id))?;
                    if let Some(b) = bias {
                        out.broadcast_add(b).map_err(|e| ce(e, id))
                    } else {
                        Ok(out)
                    }
                };

                let q = proj(&x, &wq, bq.as_ref())?
                    .reshape((b_sz, t_len, heads, d_head))
                    .and_then(|t| t.transpose(1, 2))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ce(e, id))?;
                let k = proj(&x, &wk, bk.as_ref())?
                    .reshape((b_sz, t_len, heads, d_head))
                    .and_then(|t| t.transpose(1, 2))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ce(e, id))?;
                let v = proj(&x, &wv, bv.as_ref())?
                    .reshape((b_sz, t_len, heads, d_head))
                    .and_then(|t| t.transpose(1, 2))
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ce(e, id))?;

                let scale = 1.0 / (d_head as f64).sqrt();
                let kt = k.transpose(2, 3).map_err(|e| ce(e, id))?;
                let scores = (q.matmul(&kt).map_err(|e| ce(e, id))? * scale).map_err(|e| ce(e, id))?;
                let masked = if let Some(m) = mask_t.as_ref() {
                    scores.broadcast_add(m).map_err(|e| ce(e, id))?
                } else {
                    scores
                };
                let attn = candle_nn::ops::softmax_last_dim(&masked).map_err(|e| ce(e, id))?;
                let ctx = attn
                    .matmul(&v)
                    .and_then(|t| t.transpose(1, 2))
                    .and_then(|t| t.contiguous())
                    .and_then(|t| t.reshape((b_sz, t_len, d_model)))
                    .map_err(|e| ce(e, id))?;
                let out = proj(&ctx, &wo, bo.as_ref())?;
                if was_2d {
                    out.squeeze(0).map_err(|e| ce(e, id))
                } else {
                    Ok(out)
                }
            }
            "TtLossMse" => {
                let pred = self.operand(&need(left.clone().or_else(|| single.clone()), "TotLeft")?)?;
                let target = self.operand(&need(right.clone(), "TotRight")?)?;
                candle_nn::loss::mse(&pred, &target).map_err(|e| ce(e, id))
            }
            "TtLossL1" => {
                let pred = self.operand(&need(left.clone().or_else(|| single.clone()), "TotLeft")?)?;
                let target = self.operand(&need(right.clone(), "TotRight")?)?;
                pred.broadcast_sub(&target).and_then(|d| d.abs()).and_then(|a| a.mean_all()).map_err(|e| ce(e, id))
            }
            "TtLossBceWithLogits" => {
                let logits = self.operand(&need(left.clone().or_else(|| single.clone()), "TotLeft")?)?;
                let target = self.operand(&need(right.clone(), "TotRight")?)?;
                candle_nn::loss::binary_cross_entropy_with_logit(&logits, &target).map_err(|e| ce(e, id))
            }
            "TtLossCrossEntropy" => {
                let logits = self.operand(&need(left.clone().or_else(|| single.clone()), "TotLeft")?)?;
                let target_ref = need(right.clone(), "TotRight")?;
                let boolean = match &target_ref.operand {
                    Operand::Tensor(r) | Operand::Transformation(r) => self.view.record("moqui.math.Tensor", r)
                        .and_then(|attrs| attrs.get("dataTypeEnumId")).is_some_and(|ty| ty == "DtBool"),
                    Operand::Parameter(r) => self.view.parameter_def(r) == Some("PdGenericBoolean"),
                    _ => false,
                };
                let target = self.operand(&target_ref)?;
                let classes = *logits.dims().last().ok_or_else(|| MathError::coded("E014", text!("cross_entropy expects rank >= 1"), id))?;
                let host_t = from_candle(&target, id)?;
                let first = if boolean { 0.0 } else { 1.0 };
                let shifted = host_t.data.iter().map(|&v| {
                    let index = v - first;
                    if v.fract() == 0.0 && index >= 0.0 && index < classes as f64 && (!boolean || v <= 1.0) {
                        Ok(index as u32)
                    } else {
                        Err(MathError::coded("E019", text!("Invalid class index ${v}", v), id))
                    }
                }).collect::<Result<Vec<_>, _>>()?;
                let idx_t = Tensor::from_vec(shifted, host_t.shape.as_slice(), self.device).map_err(|e| ce(e, id))?;
                let label_smoothing = self.param_f64(&ops, "LabelSmoothing")?.unwrap_or(0.0);
                if label_smoothing > 0.0 {
                    let log_probs = candle_nn::ops::log_softmax(&logits, logits.rank() - 1).map_err(|e| ce(e, id))?;
                    let nll = log_probs
                        .gather(&idx_t.unsqueeze(log_probs.rank() - 1).map_err(|e| ce(e, id))?, log_probs.rank() - 1)
                        .and_then(|g| g.squeeze(log_probs.rank() - 1))
                        .and_then(|g| g.mean_all())
                        .and_then(|g| g.neg())
                        .map_err(|e| ce(e, id))?;
                    let smooth = log_probs.mean_all().and_then(|m| m.neg()).map_err(|e| ce(e, id))?;
                    let a = scalar_tensor(1.0 - label_smoothing, self.device, self.dtype, id)?;
                    let b = scalar_tensor(label_smoothing, self.device, self.dtype, id)?;
                    nll.broadcast_mul(&a)
                        .and_then(|x| smooth.broadcast_mul(&b).and_then(|y| x.broadcast_add(&y)))
                        .map_err(|e| ce(e, id))
                } else {
                    candle_nn::loss::cross_entropy(&logits, &idx_t).map_err(|e| ce(e, id))
                }
            }
            "TtTensorReshape" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let shape = self.view.shape("Transformation", id)?;
                x.reshape(shape.as_slice()).map_err(|e| ce(e, id))
            }
            "TtTensorConcat" => {
                let items = ops.iter().filter(|o| o.role == "TotSingle").cloned().collect::<Vec<_>>();
                let tensors: Vec<Tensor> = items.iter().map(|o| self.operand(o)).collect::<Result<_, _>>()?;
                let dim = match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => self.one_based_dim(tensors.first().map_or(1, Tensor::rank), d as i64, id)?,
                    None => 0,
                };
                Tensor::cat(&tensors, dim).map_err(|e| ce(e, id))
            }
            "TtTensorElement" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let idx_ops = ops.iter().filter(|o| o.role == "TotIndex").cloned().collect::<Vec<_>>();
                let mut cur = x;
                for (axis_i, idx_op) in idx_ops.iter().enumerate() {
                    let idx_t = from_candle(&self.operand(idx_op)?, id)?;
                    let idx_val = idx_t.data.first().copied().unwrap_or(0.0);
                    let len = cur.dims().first().copied().unwrap_or(0);
                    let i = idx_val as i64 - 1;
                    if idx_val.fract() != 0.0 || i < 0 || i >= len as i64 {
                        return Err(MathError::coded(
                            "E019",
                            text!("Transformation ${id}: index ${idx_val} out of range 1..=${len} on axis ${axis_i}", id, idx_val, len, axis_i),
                            id,
                        ));
                    }
                    cur = cur.i(i as usize).map_err(|e| ce(e, id))?;
                }
                Ok(cur)
            }
            other => Err(MathError::coded(
                "E013",
                text!("Candle does not run ${other} (Transformation ${id})", other, id),
                id,
            )),
        }?;
        self.cache.insert(id.to_string(), result.clone());
        Ok(result)
    }
}
