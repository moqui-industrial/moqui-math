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
    "TtFunctionValue",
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
    "TtTensorOuter",
    "TtAffine",
    "TtNorm",
    "TtMatrixUpperTriang",
    "TtLayerNorm",
    "TtRMSNorm",
    "TtScaledDotProductAttention",
    "TtMultiHeadAttention",
    "TtPositionalEncoding",
    "TtRotaryEmbedding",
    "TtEmbedding",
    "TtTensorReshape",
    "TtTensorPermute",
    "TtTensorSplit",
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
    "TtTensorSort",
    "TtTensorSqueeze",
    "TtTensorUnsqueeze",
    "TtTensorExpand",
    "TtTensorRepeat",
    "TtTensorFlip",
    "TtTensorPad",
    "TtTensorGather",
    "TtTensorIndexSelect",
    "TtTensorScatter",
    "TtTensorScatterAdd",
    "TtTensorIndexAdd",
    "TtConv1d",
    "TtConv2d",
    "TtMaxPool2d",
    "TtAvgPool2d",
    "TtMatrixIdentity",
    "TtMatrixLowerTriang",
    "TtTensorReplicationPad",
    "TtBatchNorm",
    "TtGroupNorm",
    "TtUpsample",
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
        let mut backend = self.backend;
        let mut saw_f32 = false;
        let mut saw_f64 = false;
        let mut saw_bf16 = false;
        let mut saw_f16 = false;
        if let Some(tensors) = ir.entities.get("moqui.math.Tensor") {
            for (tid, attrs) in tensors {
                if !view.owns_record("moqui.math.Tensor", tid) {
                    continue;
                }
                if self.backend == CandleBackend::Cpu
                    && let Some(dev_enum) = attrs.get("deviceEnumId").map(String::as_str)
                {
                    match dev_enum {
                        "DevCpu" => {}
                        "DevCuda" => backend = CandleBackend::Cuda(0),
                        "DevMetal" => backend = CandleBackend::Metal(0),
                        "DevVulkan" => backend = CandleBackend::Vulkan(0),
                        other => {
                            return Err(MathError::coded(
                                "E013",
                                text!("Tensor ${tid}: device ${other} is not available in Candle", tid, other),
                                tid,
                            ));
                        }
                    }
                }
                match attrs.get("dataTypeEnumId").map(String::as_str) {
                    None | Some("DtFloat64") => saw_f64 = true,
                    Some("DtFloat32") => saw_f32 = true,
                    Some("DtBFloat16") => saw_bf16 = true,
                    Some("DtFloat16") => saw_f16 = true,
                    Some(d) if d == "DtBool" || d.starts_with("DtInt") || d.starts_with("DtUInt") || d.starts_with("DtUint") => {}
                    Some(other) => {
                        return Err(MathError::coded(
                            "E013",
                            text!("Tensor ${tid}: unsupported data type ${other}", tid, other),
                            tid,
                        ));
                    }
                }
            }
        }
        let default_dtype = match backend {
            CandleBackend::Cpu | CandleBackend::Cuda(_) => {
                if saw_f32 && !saw_f64 {
                    DType::F32
                } else if saw_bf16 && !saw_f64 && !saw_f32 {
                    DType::BF16
                } else if saw_f16 && !saw_f64 && !saw_f32 && !saw_bf16 {
                    DType::F16
                } else {
                    DType::F64
                }
            }
            CandleBackend::Metal(_) | CandleBackend::Vulkan(_) => {
                if saw_bf16 && !saw_f32 && !saw_f64 {
                    DType::BF16
                } else if saw_f16 && !saw_f32 && !saw_f64 && !saw_bf16 {
                    DType::F16
                } else {
                    DType::F32
                }
            }
        };
        let dtype = self.dtype.unwrap_or(default_dtype);
        Self::validate_dtype_for_device(dtype, backend)?;
        let device = backend.to_device()?;
        let is_training = view.is_training();
        Ok(Box::new(CandlePlan {
            ir: ir.clone(),
            plan: plan.clone(),
            backend,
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
        let targets: Vec<String> = if self.plan.outputs.is_empty() {
            crate::default_outputs(&view)
        } else {
            self.plan.outputs.clone()
        };
        let mut out = Outputs::default();
        for name in targets {
            budget.check()?;
            out.tensors.insert(name.clone(), ev.eval_symbol(&name)?);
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

    fn producer(&self, field: &str, id: &str) -> Option<String> {
        self.view.ir.entities.get("moqui.math.Transformation").and_then(|m| {
            m.iter()
                .find(|(_, a)| self.view.owns_record("moqui.math.Transformation", a.get("transformationId").map(String::as_str).unwrap_or(""))
                    && a.get(field).map(String::as_str) == Some(id))
                .or_else(|| {
                    m.iter()
                        .find(|(tid, a)| self.view.owns_record("moqui.math.Transformation", tid) && a.get(field).map(String::as_str) == Some(id))
                })
                .map(|(t, _)| t.clone())
        })
    }

    pub fn eval_symbol(&mut self, name: &str) -> Result<TensorData, MathError> {
        let sym = self.view.symbol(name).ok_or_else(|| {
            MathError::at(
                text!("output `${name}` not declared in ${def}", name, def = self.view.def_id.clone()),
                &self.view.def_id,
            )
        })?;
        match sym.kind {
            SymbolKind::Computed => {
                let tid = self
                    .view
                    .transformation_of(name)
                    .or_else(|| {
                        let field = match sym.entity.as_str() {
                            "moqui.math.Parameter" => "resultParameterId",
                            "moqui.math.Vector" => "resultVectorId",
                            "moqui.math.Matrix" => "resultMatrixId",
                            _ => "resultTensorId",
                        };
                        self.producer(field, &sym.record)
                    })
                    .ok_or_else(|| MathError::at(text!("no transformation computes `${name}`", name), &sym.record))?;
                let v = self.transformation(&tid)?;
                from_candle(&v, &tid)
            }
            SymbolKind::Unknown => {
                if let Some(v) = self.arguments.get(&sym.record) {
                    from_candle(v, &sym.record)
                } else {
                    Err(MathError::at(
                        text!("`${name}` is an unknown requiring a training or optimization method", name),
                        &sym.record,
                    ))
                }
            }
            SymbolKind::Scalar => {
                if let Some(v) = self.arguments.get(&sym.record) {
                    from_candle(v, &sym.record)
                } else {
                    TensorData::new(vec![], vec![self.view.parameter_value(&sym.record)?])
                        .map_err(|m| MathError::at(m, &sym.record))
                }
            }
            SymbolKind::Array => {
                if let Some(v) = self.arguments.get(&sym.record) {
                    from_candle(v, &sym.record)
                } else {
                    self.view.array_value(&sym.entity, &sym.record)
                }
            }
            SymbolKind::Set | SymbolKind::Tuples => Err(MathError::at(
                text!("`${name}` is a set, not a numeric tensor", name),
                &sym.record,
            )),
        }
    }

    pub fn operand(&mut self, op: &OperandRef) -> Result<Tensor, MathError> {
        let (field, entity, id) = match &op.operand {
            Operand::Transformation(tid) => return self.transformation(tid),
            Operand::Enum(e) => {
                return Err(MathError::coded_free(
                    "E013",
                    text!("unexpected enum operand ${e} in numeric context", e),
                ));
            }
            Operand::Parameter(p) => ("resultParameterId", "", p.as_str()),
            Operand::Vector(v) => ("resultVectorId", "moqui.math.Vector", v.as_str()),
            Operand::Matrix(m) => ("resultMatrixId", "moqui.math.Matrix", m.as_str()),
            Operand::Tensor(t) => ("resultTensorId", "moqui.math.Tensor", t.as_str()),
        };
        if let Some(v) = self.arguments.get(id) {
            return Ok(v.clone());
        }
        if let Some(v) = self.cache.get(id) {
            return Ok(v.clone());
        }
        if let Some(tid) = self.producer(field, id) {
            let computed = !entity.is_empty()
                || self
                    .view
                    .symbol_of_record(id)
                    .is_some_and(|s| s.kind == SymbolKind::Computed);
            if computed {
                let t = self.transformation(&tid)?;
                self.cache.insert(id.to_string(), t.clone());
                return Ok(t);
            }
        }
        let t = if entity.is_empty() {
            let v = self.view.parameter_value(id)?;
            scalar_tensor(v, self.device, self.dtype, id)?
        } else {
            let data = self.view.array_value(entity, id)?;
            to_candle(&data, self.device, self.dtype, id)?
        };
        self.cache.insert(id.to_string(), t.clone());
        Ok(t)
    }

    fn function_value(&mut self, id: &str, function: &OperandRef, ops: &[OperandRef]) -> Result<Tensor, MathError> {
        let vars: Vec<&OperandRef> = ops.iter().filter(|o| o.role == "TotVariable").collect();
        let args: Vec<&OperandRef> = ops.iter().filter(|o| o.role == "TotArgument").collect();
        if vars.len() != args.len() {
            return Err(MathError::coded(
                "E010",
                text!("Transformation ${id} (TtFunctionValue): arity mismatch", id),
                id,
            ));
        }
        if vars.is_empty() {
            return self.operand(function);
        }
        let mut bound = HashMap::new();
        for (v, a) in vars.into_iter().zip(args) {
            let (Operand::Parameter(r) | Operand::Vector(r) | Operand::Matrix(r) | Operand::Tensor(r)) = &v.operand
            else {
                return Err(MathError::at(
                    text!("Transformation ${id}: formal variable must be a symbol record", id),
                    id,
                ));
            };
            bound.insert(r.clone(), self.operand(a)?);
        }
        let prev_cache = std::mem::take(&mut self.cache);
        let prev_args = self.arguments.clone();
        self.arguments.extend(bound);
        let out = self.operand(function);
        self.cache = prev_cache;
        self.arguments = prev_args;
        out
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

    fn params_f64(&self, ops: &[OperandRef], def: &str) -> Result<Vec<f64>, MathError> {
        let mut out = Vec::new();
        for o in ops {
            if let Operand::Parameter(p) = &o.operand
                && self.view.parameter_def(p) == Some(def)
            {
                out.push(self.view.parameter_value(p)?);
            }
        }
        Ok(out)
    }

    fn setting_f64(&self, ops: &[OperandRef], def: &str, id: &str) -> Result<f64, MathError> {
        self.param_f64(ops, def)?
            .or_else(|| self.view.default_of(def))
            .ok_or_else(|| MathError::at(text!("Missing parameter ${def}", def), id))
    }

    fn index_positions(&self, index: &Tensor, axis_len: usize, id: &str) -> Result<Tensor, MathError> {
        let host = from_candle(index, id)?;
        let mut out = Vec::with_capacity(host.data.len());
        for &v in &host.data {
            let p = v - 1.0;
            if v.fract() != 0.0 || p < 0.0 || p >= axis_len as f64 {
                return Err(MathError::coded(
                    "E019",
                    text!("Transformation ${id}: index ${v} out of range 1..=${axis_len}", id, v, axis_len),
                    id,
                ));
            }
            out.push(p as u32);
        }
        Tensor::from_vec(out, host.shape.as_slice(), self.device).map_err(|e| ce(e, id))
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
            "TtTensorNeg" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                x.neg().map_err(|e| ce(e, id))
            }
            "TtFunctionValue" => {
                let func = need(single.clone(), "TotSingle")?;
                self.function_value(id, &func, &ops)
            }
            "TtMinimize" | "TtMaximize" => self.operand(&need(single.clone(), "TotSingle")?),
            "TtTensorPow" => {
                let a = self.operand(&need(left.clone().or_else(|| single.clone()), "TotLeft")?)?;
                if let Some(r) = right.clone() {
                    let b = self.operand(&r)?;
                    a.broadcast_pow(&b).map_err(|e| ce(e, id))
                } else if let Some(exp) = self.param_f64(&ops, "PowExponent")? {
                    a.powf(exp).map_err(|e| ce(e, id))
                } else {
                    Err(MathError::coded(
                        "E010",
                        text!("Transformation ${id} (TtTensorPow): missing exponent", id),
                        id,
                    ))
                }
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
            "TtTensorGelu" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let approx = self
                    .param_f64(&ops, "GeluApproximate")?
                    .or_else(|| self.view.default_of("GeluApproximate"))
                    .unwrap_or(0.0);
                if approx == 0.0 {
                    x.gelu_erf().map_err(|e| ce(e, id))
                } else {
                    x.gelu().map_err(|e| ce(e, id))
                }
            }
            "TtTensorSilu" => self.operand(&need(single.clone(), "TotSingle")?)?.silu().map_err(|e| ce(e, id)),
            "TtTensorSigmoid" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                candle_nn::ops::sigmoid(&x).map_err(|e| ce(e, id))
            }
            "TtTensorElu" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let alpha = self
                    .param_f64(&ops, "EluAlpha")?
                    .or_else(|| self.view.default_of("EluAlpha"))
                    .unwrap_or(1.0);
                x.elu(alpha).map_err(|e| ce(e, id))
            }
            "TtTensorLeakyReLu" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let slope = self
                    .param_f64(&ops, "LeakyReluNegativeSlope")?
                    .or_else(|| self.view.default_of("LeakyReluNegativeSlope"))
                    .unwrap_or(0.01);
                candle_nn::ops::leaky_relu(&x, slope).map_err(|e| ce(e, id))
            }
            "TtTensorSoftmax" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                if x.rank() == 0 {
                    x.ones_like().map_err(|e| ce(e, id))
                } else {
                    let dim = match self
                        .param_f64(&ops, "SoftmaxDim")?
                        .or(self.param_f64(&ops, "ReductionDim")?)
                        .or_else(|| self.view.default_of("SoftmaxDim"))
                    {
                        Some(d) => self.one_based_dim(x.rank(), d as i64, id)?,
                        None => x.rank() - 1,
                    };
                    candle_nn::ops::softmax(&x, dim).map_err(|e| ce(e, id))
                }
            }
            "TtTensorLogSoftmax" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                if x.rank() == 0 {
                    x.zeros_like().map_err(|e| ce(e, id))
                } else {
                    let dim = match self
                        .param_f64(&ops, "SoftmaxDim")?
                        .or(self.param_f64(&ops, "ReductionDim")?)
                        .or_else(|| self.view.default_of("SoftmaxDim"))
                    {
                        Some(d) => self.one_based_dim(x.rank(), d as i64, id)?,
                        None => x.rank() - 1,
                    };
                    candle_nn::ops::log_softmax(&x, dim).map_err(|e| ce(e, id))
                }
            }
            "TtDropout" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let p = crate::loss::dropped(self.setting_f64(&ops, "DropoutProbability", id)?)
                    .map_err(|m| MathError::coded("E014", m, id))?;
                if self.training && p > 0.0 {
                    candle_nn::ops::dropout(&x, p as f32).map_err(|e| ce(e, id))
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
                match x.rank() {
                    0 | 1 => Ok(x),
                    2 => x.t().map_err(|e| ce(e, id)),
                    r => Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtMatrixTranspose): expected rank <= 2, got ${r}", id, r),
                        id,
                    )),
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
                        } else if !m.is_finite() {
                            x.sqr().and_then(|v| v.sum_all()).and_then(|v| v.sqrt())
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
                let keep = self.param_f64(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => {
                        let dim = self.one_based_dim(x.rank(), d as i64, id)?;
                        if keep { x.sum_keepdim(dim) } else { x.sum(dim) }.map_err(|e| ce(e, id))
                    }
                    None if keep => x.sum_all().and_then(|v| v.reshape(vec![1; x.rank()])).map_err(|e| ce(e, id)),
                    None => x.sum_all().map_err(|e| ce(e, id)),
                }
            }
            "TtTensorMean" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let keep = self.param_f64(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => {
                        let dim = self.one_based_dim(x.rank(), d as i64, id)?;
                        if keep { x.mean_keepdim(dim) } else { x.mean(dim) }.map_err(|e| ce(e, id))
                    }
                    None if keep => x.mean_all().and_then(|v| v.reshape(vec![1; x.rank()])).map_err(|e| ce(e, id)),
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
            "TtTensorMax" | "TtTensorMin" if ops.iter().filter(|o| o.role == "TotSingle").count() > 1 => {
                let mut flat = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    flat.push(self.operand(o)?.flatten_all().map_err(|e| ce(e, id))?);
                }
                let all = Tensor::cat(&flat, 0).map_err(|e| ce(e, id))?;
                if ty == "TtTensorMax" {
                    all.max_all().map_err(|e| ce(e, id))
                } else {
                    all.min_all().map_err(|e| ce(e, id))
                }
            }
            "TtTensorMax" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let keep = self.param_f64(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => {
                        let dim = self.one_based_dim(x.rank(), d as i64, id)?;
                        if keep { x.max_keepdim(dim) } else { x.max(dim) }.map_err(|e| ce(e, id))
                    }
                    None if keep => x.max_all().and_then(|v| v.reshape(vec![1; x.rank()])).map_err(|e| ce(e, id)),
                    None => x.max_all().map_err(|e| ce(e, id)),
                }
            }
            "TtTensorMin" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let keep = self.param_f64(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => {
                        let dim = self.one_based_dim(x.rank(), d as i64, id)?;
                        if keep { x.min_keepdim(dim) } else { x.min(dim) }.map_err(|e| ce(e, id))
                    }
                    None if keep => x.min_all().and_then(|v| v.reshape(vec![1; x.rank()])).map_err(|e| ce(e, id)),
                    None => x.min_all().map_err(|e| ce(e, id)),
                }
            }
            "TtTensorArgMax" | "TtTensorArgMin" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let rank = x.rank();
                let keep = self.param_f64(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                let is_max = ty == "TtTensorArgMax";
                let raw = match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => {
                        let dim = self.one_based_dim(rank, d as i64, id)?;
                        match (is_max, keep) {
                            (true, true) => x.argmax_keepdim(dim),
                            (true, false) => x.argmax(dim),
                            (false, true) => x.argmin_keepdim(dim),
                            (false, false) => x.argmin(dim),
                        }
                        .map_err(|e| ce(e, id))?
                    }
                    None => {
                        let flat = x.flatten_all().map_err(|e| ce(e, id))?;
                        let idx = if is_max { flat.argmax(0) } else { flat.argmin(0) }.map_err(|e| ce(e, id))?;
                        if keep {
                            idx.reshape(vec![1; rank]).map_err(|e| ce(e, id))?
                        } else {
                            idx
                        }
                    }
                };
                // 1-based index positions (Language.md / D12)
                raw.to_dtype(self.dtype).and_then(|t| t.affine(1.0, 1.0)).map_err(|e| ce(e, id))
            }
            "TtTensorCumSum" => {
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let scalar = a.rank() == 0;
                let x = if scalar { a.reshape(1).map_err(|e| ce(e, id))? } else { a };
                let d_raw = self
                    .param_f64(&ops, "AlongDim")?
                    .or(self.param_f64(&ops, "ReductionDim")?)
                    .or_else(|| self.view.default_of("AlongDim"))
                    .unwrap_or((x.rank().saturating_sub(1)) as f64);
                let dim = self.one_based_dim(x.rank(), d_raw as i64, id)?;
                let out = x.cumsum(dim).map_err(|e| ce(e, id))?;
                if scalar { out.reshape(()).map_err(|e| ce(e, id)) } else { Ok(out) }
            }
            "TtTensorSort" => {
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let scalar = a.rank() == 0;
                let x = if scalar { a.reshape(1).map_err(|e| ce(e, id))? } else { a };
                let d_raw = self
                    .param_f64(&ops, "AlongDim")?
                    .or_else(|| self.view.default_of("AlongDim"))
                    .unwrap_or((x.rank().saturating_sub(1)) as f64);
                let dim = self.one_based_dim(x.rank(), d_raw as i64, id)?;
                let desc = self
                    .param_f64(&ops, "SortDescending")?
                    .or_else(|| self.view.default_of("SortDescending"))
                    .unwrap_or(0.0)
                    != 0.0;
                let last = x.rank() - 1;
                let sorted = if dim == last {
                    x.contiguous().and_then(|c| c.sort_last_dim(!desc)).map_err(|e| ce(e, id))?.0
                } else {
                    let swapped = x.transpose(dim, last).and_then(|t| t.contiguous()).map_err(|e| ce(e, id))?;
                    let (s, _) = swapped.sort_last_dim(!desc).map_err(|e| ce(e, id))?;
                    s.transpose(dim, last).and_then(|t| t.contiguous()).map_err(|e| ce(e, id))?
                };
                if scalar { sorted.reshape(()).map_err(|e| ce(e, id)) } else { Ok(sorted) }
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
                let lo = self.param_f64(&ops, "ClampLower")?;
                let hi = self.param_f64(&ops, "ClampUpper")?;
                match (lo, hi) {
                    (Some(l), Some(h)) => x.clamp(l, h).map_err(|e| ce(e, id)),
                    (Some(l), None) => {
                        let lb = scalar_tensor(l, self.device, self.dtype, id)?;
                        x.broadcast_maximum(&lb).map_err(|e| ce(e, id))
                    }
                    (None, Some(h)) => {
                        let hb = scalar_tensor(h, self.device, self.dtype, id)?;
                        x.broadcast_minimum(&hb).map_err(|e| ce(e, id))
                    }
                    (None, None) => Ok(x),
                }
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
                let eps = self
                    .param_f64(&ops, "LayerNormEpsilon")?
                    .or_else(|| self.view.default_of("LayerNormEpsilon"))
                    .unwrap_or(1e-5);
                let affine = self
                    .param_f64(&ops, "LayerNormAffine")?
                    .or_else(|| self.view.default_of("LayerNormAffine"))
                    .unwrap_or(1.0)
                    != 0.0;
                let k_ref = Self::role_pred(&ops, |r| r.starts_with("TotKernel"));
                let b_ref = Self::role_pred(&ops, |r| r.starts_with("TotBias"));
                if !affine && (k_ref.is_some() || b_ref.is_some()) {
                    return Err(MathError::coded(
                        "E014",
                        text!("TtLayerNorm: a gain or a bias with elementwiseAffine = 0"),
                        id,
                    ));
                }
                let last = *x.dims().last().ok_or_else(|| MathError::coded("E014", text!("LayerNorm requires rank >= 1"), id))?;
                let last_dim = x.rank() - 1;
                let mean = x.mean_keepdim(last_dim).map_err(|e| ce(e, id))?;
                let centered = x.broadcast_sub(&mean).map_err(|e| ce(e, id))?;
                let var = centered
                    .sqr()
                    .and_then(|s| s.mean_keepdim(last_dim))
                    .map_err(|e| ce(e, id))?;
                let std = (var + eps).and_then(|v| v.sqrt()).map_err(|e| ce(e, id))?;
                let norm = centered.broadcast_div(&std).map_err(|e| ce(e, id))?;
                if !affine {
                    Ok(norm)
                } else {
                    let w = match k_ref {
                        Some(r) => self.operand(&r)?,
                        None => Tensor::ones(last, self.dtype, self.device).map_err(|e| ce(e, id))?,
                    };
                    let b = match b_ref {
                        Some(r) => self.operand(&r)?,
                        None => Tensor::zeros(last, self.dtype, self.device).map_err(|e| ce(e, id))?,
                    };
                    norm.broadcast_mul(&w)
                        .and_then(|t| t.broadcast_add(&b))
                        .map_err(|e| ce(e, id))
                }
            }
            "TtRMSNorm" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let eps = self.setting_f64(&ops, "RmsNormEpsilon", id)?;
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
                let bias_count = [&bq, &bk, &bv, &bo].iter().filter(|b| b.is_some()).count();
                if !matches!(bias_count, 0 | 4) {
                    return Err(MathError::coded(
                        "E014",
                        text!("TtMultiHeadAttention requires all 4 projection biases or none"),
                        id,
                    ));
                }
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
            "TtLossMse" | "TtLossL1" | "TtLossBceWithLogits" | "TtLossCrossEntropy" => {
                let pred = self.operand(&need(left.clone().or_else(|| single.clone()), "TotLeft")?)?;
                let target_ref = need(right.clone(), "TotRight")?;
                let target = self.operand(&target_ref)?;
                let chosen = ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(k) => Some(k.as_str()),
                    _ => None,
                });
                let reduction = crate::loss::Reduction::of(chosen).ok_or_else(|| {
                    MathError::coded(
                        "E014",
                        text!("Transformation ${id}: invalid loss reduction", id),
                        id,
                    )
                })?;
                if ty != "TtLossCrossEntropy" {
                    crate::loss::same_shape(&ty, pred.dims(), target.dims())
                        .map_err(|m| MathError::coded("E014", m, id))?;
                    let terms = match ty.as_str() {
                        "TtLossMse" => pred.broadcast_sub(&target).and_then(|d| d.sqr()).map_err(|e| ce(e, id))?,
                        "TtLossL1" => pred.broadcast_sub(&target).and_then(|d| d.abs()).map_err(|e| ce(e, id))?,
                        _ => {
                            // Numerically stable softplus(z) - z*y with smooth derivative at z = 0:
                            // m = detach(relu(z)), softplus(z) = m + ln(exp(-m) + exp(z - m)).
                            let m = pred.relu().map_err(|e| ce(e, id))?.detach();
                            let exp_neg_m = m.neg().and_then(|t| t.exp()).map_err(|e| ce(e, id))?;
                            let exp_shift = pred.broadcast_sub(&m).and_then(|t| t.exp()).map_err(|e| ce(e, id))?;
                            let softplus = exp_neg_m
                                .broadcast_add(&exp_shift)
                                .and_then(|t| t.log())
                                .and_then(|t| m.broadcast_add(&t))
                                .map_err(|e| ce(e, id))?;
                            let zy = pred.broadcast_mul(&target).map_err(|e| ce(e, id))?;
                            softplus.broadcast_sub(&zy).map_err(|e| ce(e, id))?
                        }
                    };
                    match reduction {
                        crate::loss::Reduction::Each => Ok(terms),
                        crate::loss::Reduction::Sum => terms.sum_all().map_err(|e| ce(e, id)),
                        crate::loss::Reduction::Mean => terms.mean_all().map_err(|e| ce(e, id)),
                    }
                } else {
                    let classes = crate::loss::Classes::of(pred.dims())
                        .map_err(|m| MathError::coded("E014", m, id))?;
                    let is_positions = classes
                        .positions(pred.dims(), target.dims())
                        .map_err(|m| MathError::coded("E014", m, id))?;
                    let smoothing = crate::loss::smoothing(self.setting_f64(&ops, "LabelSmoothing", id)?)
                        .map_err(|m| MathError::coded("E014", m, id))?;
                    let weights_host_and_b = match get_first("TotWeights") {
                        Some(w_ref) => {
                            let w_t = self.operand(&w_ref)?;
                            classes
                                .weights(w_t.dims())
                                .map_err(|m| MathError::coded("E014", m, id))?;
                            let w_host = from_candle(&w_t, id)?;
                            let mut along = vec![1usize; pred.rank()];
                            along[classes.axis] = classes.count;
                            let w_b = w_t.reshape(along.as_slice()).map_err(|e| ce(e, id))?;
                            Some((w_host.data, w_b))
                        }
                        None => None,
                    };
                    let (t_dist, weighted_count) = if is_positions {
                        let boolean = match &target_ref.operand {
                            Operand::Tensor(r) | Operand::Transformation(r) => self
                                .view
                                .record("moqui.math.Tensor", r)
                                .and_then(|attrs| attrs.get("dataTypeEnumId"))
                                .is_some_and(|dt| dt == "DtBool"),
                            Operand::Parameter(r) => self.view.parameter_def(r) == Some("PdGenericBoolean"),
                            _ => false,
                        };
                        let host_t = from_candle(&target, id)?;
                        let first = if boolean { 0.0 } else { 1.0 };
                        let mut one_hot = vec![0.0_f64; classes.outer * classes.count * classes.inner];
                        let mut w_sum = 0.0_f64;
                        for o in 0..classes.outer {
                            for i in 0..classes.inner {
                                let v = host_t.data[o * classes.inner + i];
                                let idx = v - first;
                                if v.fract() != 0.0
                                    || idx < 0.0
                                    || idx >= classes.count as f64
                                    || (boolean && v > 1.0)
                                {
                                    return Err(MathError::coded(
                                        "E019",
                                        text!("Invalid class index ${v}", v),
                                        id,
                                    ));
                                }
                                let c = idx as usize;
                                one_hot[(o * classes.count + c) * classes.inner + i] = 1.0;
                                if let Some((ref w_vec, _)) = weights_host_and_b {
                                    w_sum += w_vec[c];
                                }
                            }
                        }
                        let oh = Tensor::from_vec(one_hot, pred.dims(), self.device)
                            .and_then(|t| t.to_dtype(self.dtype))
                            .map_err(|e| ce(e, id))?;
                        let wc = weights_host_and_b.as_ref().map(|_| w_sum);
                        (oh, wc)
                    } else {
                        (target, None)
                    };
                    let t_smoothed = if smoothing == 0.0 {
                        t_dist
                    } else {
                        t_dist
                            .affine(1.0 - smoothing, smoothing / classes.count.max(1) as f64)
                            .map_err(|e| ce(e, id))?
                    };
                    let logs = candle_nn::ops::log_softmax(&pred, classes.axis).map_err(|e| ce(e, id))?;
                    let mut each = t_smoothed.broadcast_mul(&logs).map_err(|e| ce(e, id))?;
                    if let Some((_, ref w_b)) = weights_host_and_b {
                        each = each.broadcast_mul(w_b).map_err(|e| ce(e, id))?;
                    }
                    let terms = each
                        .sum(classes.axis)
                        .and_then(|s| s.neg())
                        .map_err(|e| ce(e, id))?;
                    match (reduction, weighted_count) {
                        (crate::loss::Reduction::Each, _) => Ok(terms),
                        (crate::loss::Reduction::Sum, _) => terms.sum_all().map_err(|e| ce(e, id)),
                        (crate::loss::Reduction::Mean, Some(w_sum)) => terms
                            .sum_all()
                            .and_then(|s| s.affine(if w_sum > 0.0 { 1.0 / w_sum } else { f64::NAN }, 0.0))
                            .map_err(|e| ce(e, id)),
                        (crate::loss::Reduction::Mean, None) => terms.mean_all().map_err(|e| ce(e, id)),
                    }
                }
            }
            "TtTensorReshape" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let (entity, record) = [
                    ("moqui.math.Tensor", "resultTensorId"),
                    ("moqui.math.Matrix", "resultMatrixId"),
                    ("moqui.math.Vector", "resultVectorId"),
                ]
                .iter()
                .find_map(|(entity, field)| op.get(*field).map(|r| (*entity, r.clone())))
                .ok_or_else(|| {
                    MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtTensorReshape): missing declared result shape", id),
                        id,
                    )
                })?;
                let target = self.view.shape(entity, &record)?;
                if target.iter().product::<usize>() != x.elem_count() {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtTensorReshape): element count mismatch", id),
                        id,
                    ));
                }
                x.reshape(target.as_slice()).map_err(|e| ce(e, id))
            }
            "TtTensorConcat" => {
                let items = ops.iter().filter(|o| o.role == "TotSingle").cloned().collect::<Vec<_>>();
                let tensors: Vec<Tensor> = items.iter().map(|o| self.operand(o)).collect::<Result<_, _>>()?;
                if tensors.is_empty() {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtTensorConcat): no operands", id),
                        id,
                    ));
                }
                if let Some(d) = self.param_f64(&ops, "CatDim")? {
                    let dim = self.one_based_dim(tensors[0].rank(), d as i64, id)?;
                    Tensor::cat(&tensors, dim).map_err(|e| ce(e, id))
                } else {
                    let mut flat = Vec::with_capacity(tensors.len());
                    for t in tensors {
                        if t.rank() > 1 {
                            return Err(MathError::coded(
                                "E014",
                                text!("Transformation ${id} (TtTensorConcat): tuple items must be scalars or vectors", id),
                                id,
                            ));
                        }
                        let n = t.elem_count();
                        flat.push(t.reshape(n).map_err(|e| ce(e, id))?);
                    }
                    Tensor::cat(&flat, 0).map_err(|e| ce(e, id))
                }
            }
            "TtTensorElement" => {
                let single_ref = need(single.clone(), "TotSingle")?;
                let x = self.operand(&single_ref)?;
                if let Some(member) = ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(m) if o.role == "TotIndex" => Some(m.clone()),
                    _ => None,
                }) {
                    let vector = match &single_ref.operand {
                        Operand::Vector(v) | Operand::Tensor(v) | Operand::Matrix(v) => v.clone(),
                        _ => String::new(),
                    };
                    let k = self.view.member_index(&member, &vector)?;
                    if x.rank() != 1 || k >= x.elem_count() {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtTensorElement): expected vector over set", id),
                            id,
                        ));
                    }
                    x.i(k).map_err(|e| ce(e, id))
                } else {
                    let idx_ops = ops.iter().filter(|o| o.role == "TotIndex").cloned().collect::<Vec<_>>();
                    if idx_ops.is_empty() || (idx_ops.len() != 1 && idx_ops.len() != x.rank()) || (idx_ops.len() == 1 && x.rank() != 1) {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtTensorElement): invalid index count for operand rank", id),
                            id,
                        ));
                    }
                    let mut cur = x;
                    for (axis_i, idx_op) in idx_ops.iter().enumerate() {
                        let idx_t = from_candle(&self.operand(idx_op)?, id)?;
                        if idx_t.data.len() != 1 {
                            return Err(MathError::coded(
                                "E014",
                                text!("Transformation ${id} (TtTensorElement): expected scalar index", id),
                                id,
                            ));
                        }
                        let idx_val = idx_t.data[0];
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
            }
            "TtTensorOuter" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                let out_shape: Vec<usize> = a.dims().iter().chain(b.dims()).copied().collect();
                let a_col = a.reshape((a.elem_count(), 1)).map_err(|e| ce(e, id))?;
                let b_row = b.reshape((1, b.elem_count())).map_err(|e| ce(e, id))?;
                a_col
                    .broadcast_mul(&b_row)
                    .and_then(|p| p.reshape(out_shape.as_slice()))
                    .map_err(|e| ce(e, id))
            }
            "TtMatrixUpperTriang" => {
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let (r, c) = a.dims2().map_err(|_| {
                    MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtMatrixUpperTriang): expected 2D matrix", id),
                        id,
                    )
                })?;
                let mut mask_data = Vec::with_capacity(r * c);
                for i in 0..r {
                    for j in 0..c {
                        mask_data.push(if j >= i { 1.0_f64 } else { 0.0_f64 });
                    }
                }
                let mask = Tensor::from_vec(mask_data, (r, c), self.device)
                    .and_then(|m| m.to_dtype(self.dtype))
                    .map_err(|e| ce(e, id))?;
                a.broadcast_mul(&mask).map_err(|e| ce(e, id))
            }
            "TtPositionalEncoding" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let max_ts = self.setting_f64(&ops, "PositionalEncodingMaxTimescale", id)?;
                let (_b, t, d) = x.dims3().map_err(|_| {
                    MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtPositionalEncoding): expected [B, T, D]", id),
                        id,
                    )
                })?;
                let mut pe_data = Vec::with_capacity(t * d);
                for pos in 0..t {
                    for j in 0..d {
                        let even_j = j - (j % 2);
                        let denom = max_ts.powf(even_j as f64 / d as f64);
                        let angle = pos as f64 / denom;
                        pe_data.push(if j % 2 == 0 { angle.sin() } else { angle.cos() });
                    }
                }
                let pe = Tensor::from_vec(pe_data, (1, t, d), self.device)
                    .and_then(|p| p.to_dtype(self.dtype))
                    .map_err(|e| ce(e, id))?;
                x.broadcast_add(&pe).map_err(|e| ce(e, id))
            }
            "TtRotaryEmbedding" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let theta = self.setting_f64(&ops, "RopeTheta", id)?;
                let (_b, _h, t, d) = x.dims4().map_err(|_| {
                    MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtRotaryEmbedding): expected [B, H, T, d]", id),
                        id,
                    )
                })?;
                if d % 2 != 0 {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtRotaryEmbedding): head dimension ${d} must be even", id, d),
                        id,
                    ));
                }
                let half = d / 2;
                let mut cos_data = Vec::with_capacity(t * d);
                let mut sin_data = Vec::with_capacity(t * d);
                for pos in 0..t {
                    for j in 0..d {
                        let i = j % half;
                        let angle = (pos as f64) * theta.powf(-2.0 * (i as f64) / (d as f64));
                        cos_data.push(angle.cos());
                        sin_data.push(angle.sin());
                    }
                }
                let cos_t = Tensor::from_vec(cos_data, (1, 1, t, d), self.device)
                    .and_then(|p| p.to_dtype(self.dtype))
                    .map_err(|e| ce(e, id))?;
                let sin_t = Tensor::from_vec(sin_data, (1, 1, t, d), self.device)
                    .and_then(|p| p.to_dtype(self.dtype))
                    .map_err(|e| ce(e, id))?;
                let x1 = x.narrow(3, 0, half).map_err(|e| ce(e, id))?;
                let x2_neg = x.narrow(3, half, half).and_then(|p| p.neg()).map_err(|e| ce(e, id))?;
                let rotated = Tensor::cat(&[x2_neg, x1], 3).map_err(|e| ce(e, id))?;
                let a = x.broadcast_mul(&cos_t).map_err(|e| ce(e, id))?;
                let b = rotated.broadcast_mul(&sin_t).map_err(|e| ce(e, id))?;
                a.broadcast_add(&b).map_err(|e| ce(e, id))
            }
            "TtTensorPermute" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let axes = self.params_f64(&ops, "PermuteAxis")?;
                let rank = x.rank();
                let mut seen = vec![false; rank];
                let mut perm = Vec::with_capacity(axes.len());
                for &a in &axes {
                    if a.fract() != 0.0 || a < 0.0 || (a as usize) >= rank || seen[a as usize] {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtTensorPermute): invalid permutation axes", id),
                            id,
                        ));
                    }
                    seen[a as usize] = true;
                    perm.push(a as usize);
                }
                if perm.len() != rank {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtTensorPermute): expected ${rank} axes", id, rank),
                        id,
                    ));
                }
                x.permute(perm.as_slice())
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ce(e, id))
            }
            "TtTensorSplit" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let json = self
                    .view
                    .record("moqui.math.TensorSlice", id)
                    .and_then(|s| s.get("sliceDefinitionJson"))
                    .ok_or_else(|| {
                        MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtTensorSplit): missing TensorSlice", id),
                            id,
                        )
                    })?;
                let cuts: Vec<serde_json::Value> = serde_json::from_str(json).map_err(|_| {
                    MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtTensorSplit): malformed slice JSON", id),
                        id,
                    )
                })?;
                let orig_dims = x.dims().to_vec();
                let mut out = x;
                for c in &cuts {
                    let field = |f: &str| c.get(f).and_then(serde_json::Value::as_u64).map(|v| v as usize);
                    match (field("axis"), field("start"), field("end")) {
                        (Some(axis), Some(start), Some(end))
                            if axis < orig_dims.len() && start < end && end <= orig_dims[axis] =>
                        {
                            out = out.narrow(axis, start, end - start).map_err(|e| ce(e, id))?;
                        }
                        _ => {
                            return Err(MathError::coded(
                                "E014",
                                text!("Transformation ${id} (TtTensorSplit): slice out of bounds", id),
                                id,
                            ));
                        }
                    }
                }
                out.contiguous().map_err(|e| ce(e, id))
            }
            "TtTensorSqueeze" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                if let Some(d) = self.param_f64(&ops, "SqueezeDim")? {
                    let axis = self.one_based_dim(x.rank(), d as i64, id)?;
                    if x.dims()[axis] == 1 {
                        x.squeeze(axis).map_err(|e| ce(e, id))
                    } else {
                        Ok(x)
                    }
                } else {
                    let kept: Vec<usize> = x.dims().iter().copied().filter(|&n| n != 1).collect();
                    x.reshape(kept.as_slice()).map_err(|e| ce(e, id))
                }
            }
            "TtTensorUnsqueeze" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let d = self.param_f64(&ops, "UnsqueezeDim")?.ok_or_else(|| {
                    MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtTensorUnsqueeze): missing UnsqueezeDim", id),
                        id,
                    )
                })?;
                let axis = self.one_based_dim(x.rank() + 1, d as i64, id)?;
                x.unsqueeze(axis).map_err(|e| ce(e, id))
            }
            "TtTensorExpand" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let given = self.params_f64(&ops, "ExpandSize")?;
                let rank = x.rank();
                if given.len() < rank || given.iter().any(|n| n.fract() != 0.0 || *n < -1.0) {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtTensorExpand): invalid ExpandSize", id),
                        id,
                    ));
                }
                let lead = given.len() - rank;
                let mut to = Vec::with_capacity(given.len());
                for (k, n) in given.iter().map(|v| *v as i64).enumerate() {
                    let have = k.checked_sub(lead).map(|j| x.dims()[j]);
                    let len = match have {
                        None if n >= 0 => n as usize,
                        Some(h) if n == -1 || n as usize == h => h,
                        Some(1) if n >= 0 => n as usize,
                        _ => {
                            return Err(MathError::coded(
                                "E014",
                                text!("Transformation ${id} (TtTensorExpand): incompatible ExpandSize", id),
                                id,
                            ));
                        }
                    };
                    to.push(len);
                }
                let mut cur = x;
                for _ in 0..lead {
                    cur = cur.unsqueeze(0).map_err(|e| ce(e, id))?;
                }
                cur.broadcast_as(to.as_slice())
                    .and_then(|t| t.contiguous())
                    .map_err(|e| ce(e, id))
            }
            "TtTensorRepeat" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let given = self.params_f64(&ops, "RepeatCount")?;
                let rank = x.rank();
                if given.len() < rank || given.iter().any(|n| n.fract() != 0.0 || *n < 0.0) {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtTensorRepeat): invalid RepeatCount", id),
                        id,
                    ));
                }
                let lead = given.len() - rank;
                let mut cur = x;
                for _ in 0..lead {
                    cur = cur.unsqueeze(0).map_err(|e| ce(e, id))?;
                }
                for (axis, count) in given.iter().map(|v| *v as usize).enumerate() {
                    if count == 0 {
                        let mut z_shape = cur.dims().to_vec();
                        z_shape[axis] = 0;
                        cur = Tensor::zeros(z_shape.as_slice(), self.dtype, self.device).map_err(|e| ce(e, id))?;
                    } else if count > 1 {
                        let copies = vec![cur.clone(); count];
                        cur = Tensor::cat(&copies, axis).map_err(|e| ce(e, id))?;
                    }
                }
                cur.contiguous().map_err(|e| ce(e, id))
            }
            "TtTensorFlip" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let mut flipped = vec![false; x.rank()];
                for d in self.params_f64(&ops, "FlipDim")? {
                    if d.fract() != 0.0 {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtTensorFlip): non-integer FlipDim", id),
                            id,
                        ));
                    }
                    let axis = self.one_based_dim(x.rank(), d as i64, id)?;
                    flipped[axis] = true;
                }
                let mut cur = x.contiguous().map_err(|e| ce(e, id))?;
                for (axis, &do_flip) in flipped.iter().enumerate() {
                    if do_flip {
                        let len = cur.dims()[axis];
                        if len > 1 {
                            let rev: Vec<u32> = (0..len as u32).rev().collect();
                            let rev_t = Tensor::from_vec(rev, len, self.device).map_err(|e| ce(e, id))?;
                            cur = cur.index_select(&rev_t, axis).map_err(|e| ce(e, id))?;
                        }
                    }
                }
                Ok(cur)
            }
            "TtTensorPad" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let widths = self.params_f64(&ops, "PadWidth")?;
                let value = self.setting_f64(&ops, "PadValue", id)?;
                let rank = x.rank();
                if widths.is_empty()
                    || widths.len() % 2 == 1
                    || widths.len() / 2 > rank
                    || widths.iter().any(|w| w.fract() != 0.0)
                {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtTensorPad): invalid PadWidth", id),
                        id,
                    ));
                }
                let mut pads = vec![(0i64, 0i64); rank];
                for (k, pair) in widths.chunks(2).enumerate() {
                    pads[rank - 1 - k] = (pair[0] as i64, pair[1] as i64);
                }
                let mut cur = x;
                for (axis, &(l, r)) in pads.iter().enumerate() {
                    let n = cur.dims()[axis] as i64;
                    if n + l + r < 0 {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtTensorPad): negative padded axis length", id),
                            id,
                        ));
                    }
                    let crop_l = (-l).max(0) as usize;
                    let crop_r = (-r).max(0) as usize;
                    if crop_l > 0 || crop_r > 0 {
                        let kept = cur.dims()[axis] - crop_l - crop_r;
                        cur = cur.narrow(axis, crop_l, kept).map_err(|e| ce(e, id))?;
                    }
                    let pad_l = l.max(0) as usize;
                    let pad_r = r.max(0) as usize;
                    if pad_l > 0 || pad_r > 0 {
                        if value == 0.0 {
                            cur = cur.pad_with_zeros(axis, pad_l, pad_r).map_err(|e| ce(e, id))?;
                        } else {
                            let mut parts = Vec::with_capacity(3);
                            if pad_l > 0 {
                                let mut s = cur.dims().to_vec();
                                s[axis] = pad_l;
                                let fill = Tensor::ones(s.as_slice(), self.dtype, self.device)
                                    .and_then(|t| t.affine(value, 0.0))
                                    .map_err(|e| ce(e, id))?;
                                parts.push(fill);
                            }
                            parts.push(cur);
                            if pad_r > 0 {
                                let mut s = parts.last().unwrap().dims().to_vec();
                                s[axis] = pad_r;
                                let fill = Tensor::ones(s.as_slice(), self.dtype, self.device)
                                    .and_then(|t| t.affine(value, 0.0))
                                    .map_err(|e| ce(e, id))?;
                                parts.push(fill);
                            }
                            cur = Tensor::cat(&parts, axis).map_err(|e| ce(e, id))?;
                        }
                    }
                }
                cur.contiguous().map_err(|e| ce(e, id))
            }
            "TtTensorGather"
            | "TtTensorIndexSelect"
            | "TtTensorScatter"
            | "TtTensorScatterAdd"
            | "TtTensorIndexAdd" => {
                let x = self
                    .operand(&need(single.clone(), "TotSingle")?)?
                    .contiguous()
                    .map_err(|e| ce(e, id))?;
                let index = self.operand(&need(get_first("TotIndex"), "TotIndex")?)?;
                let def = match ty.as_str() {
                    "TtTensorGather" => "GatherDim",
                    "TtTensorScatter" | "TtTensorScatterAdd" => "ScatterDim",
                    _ => "IndexDim",
                };
                let d = self.param_f64(&ops, def)?.ok_or_else(|| {
                    MathError::coded(
                        "E014",
                        text!("Transformation ${id}: missing ${def}", id, def),
                        id,
                    )
                })?;
                let axis = self.one_based_dim(x.rank(), d as i64, id)?;
                let at = self
                    .index_positions(&index, x.dims()[axis], id)?
                    .contiguous()
                    .map_err(|e| ce(e, id))?;
                let source = get_first("TotSource")
                    .map(|o| self.operand(&o).and_then(|t| t.contiguous().map_err(|e| ce(e, id))))
                    .transpose()?;
                match ty.as_str() {
                    "TtTensorGather" => x.gather(&at, axis).map_err(|e| ce(e, id)),
                    "TtTensorIndexSelect" => {
                        let at_1d = at.flatten_all().map_err(|e| ce(e, id))?;
                        x.index_select(&at_1d, axis).map_err(|e| ce(e, id))
                    }
                    "TtTensorIndexAdd" => {
                        let src = source.ok_or_else(|| {
                            MathError::coded(
                                "E014",
                                text!("Transformation ${id} (TtTensorIndexAdd): missing TotSource", id),
                                id,
                            )
                        })?;
                        let at_1d = at.flatten_all().map_err(|e| ce(e, id))?;
                        x.index_add(&at_1d, &src, axis).map_err(|e| ce(e, id))
                    }
                    _ => {
                        let src = match (source, self.param_f64(&ops, "ScatterValue")?) {
                            (Some(s), _) => s,
                            (None, Some(c)) => Tensor::ones(at.dims(), self.dtype, self.device)
                                .and_then(|t| t.affine(c, 0.0))
                                .map_err(|e| ce(e, id))?,
                            (None, None) => {
                                return Err(MathError::coded(
                                    "E014",
                                    text!("Transformation ${id} (${ty}): missing TotSource or ScatterValue", id, ty),
                                    id,
                                ));
                            }
                        };
                        if ty == "TtTensorScatter" {
                            x.scatter(&at, &src, axis).map_err(|e| ce(e, id))
                        } else {
                            x.scatter_add(&at, &src, axis).map_err(|e| ce(e, id))
                        }
                    }
                }
            }
            "TtConv1d" | "TtConv2d" => {
                let k = if ty == "TtConv1d" { 1usize } else { 2usize };
                let x_in = self.operand(&need(single.clone(), "TotSingle")?)?;
                if x_in.rank() != k + 1 && x_in.rank() != k + 2 {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (${ty}): invalid input rank", id, ty),
                        id,
                    ));
                }
                let unbatched = x_in.rank() == k + 1;
                let mut x = if unbatched {
                    x_in.unsqueeze(0).map_err(|e| ce(e, id))?
                } else {
                    x_in
                };
                let w = self.operand(&need(Self::role_pred(&ops, |r| r.starts_with("TotKernel")), "TotKernel")?)?;
                let b = Self::role_pred(&ops, |r| r.starts_with("TotBias"))
                    .map(|o| self.operand(&o))
                    .transpose()?;
                let per_axis = |vals: Vec<f64>, default: usize, def: &str| -> Result<Vec<usize>, MathError> {
                    if vals.iter().any(|v| v.fract() != 0.0 || *v < 0.0) {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id}: invalid ${def}", id, def),
                            id,
                        ));
                    }
                    match vals.len() {
                        0 => Ok(vec![default; k]),
                        1 => Ok(vec![vals[0] as usize; k]),
                        m if m == k => Ok(vals.into_iter().map(|v| v as usize).collect()),
                        _ => Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id}: wrong arity for ${def}", id, def),
                            id,
                        )),
                    }
                };
                let stride = per_axis(self.params_f64(&ops, "ConvStride")?, 1, "ConvStride")?;
                let padding = per_axis(self.params_f64(&ops, "ConvPadding")?, 0, "ConvPadding")?;
                let dilation = per_axis(self.params_f64(&ops, "ConvDilation")?, 1, "ConvDilation")?;
                let groups = self.setting_f64(&ops, "ConvGroups", id)? as usize;
                let mut y = if k == 1 {
                    x.conv1d(&w, padding[0], stride[0], dilation[0], groups)
                        .map_err(|e| ce(e, id))?
                } else {
                    if stride[0] != stride[1] || dilation[0] != dilation[1] {
                        return Err(MathError::coded(
                            "E013",
                            text!("Transformation ${id} (TtConv2d): anisotropic stride or dilation is not supported by Candle", id),
                            id,
                        ));
                    }
                    let pad = if padding[0] == padding[1] {
                        padding[0]
                    } else {
                        if padding[0] > 0 {
                            x = x.pad_with_zeros(2, padding[0], padding[0]).map_err(|e| ce(e, id))?;
                        }
                        if padding[1] > 0 {
                            x = x.pad_with_zeros(3, padding[1], padding[1]).map_err(|e| ce(e, id))?;
                        }
                        0
                    };
                    x.conv2d(&w, pad, stride[0], dilation[0], groups)
                        .map_err(|e| ce(e, id))?
                };
                if let Some(bias) = b {
                    let c_out = y.dims()[1];
                    let b_shape = if k == 1 {
                        vec![1, c_out, 1]
                    } else {
                        vec![1, c_out, 1, 1]
                    };
                    let b_view = bias.reshape(b_shape.as_slice()).map_err(|e| ce(e, id))?;
                    y = y.broadcast_add(&b_view).map_err(|e| ce(e, id))?;
                }
                if unbatched {
                    y.squeeze(0).map_err(|e| ce(e, id))
                } else {
                    Ok(y)
                }
            }
            "TtMaxPool2d" | "TtAvgPool2d" => {
                let x_in = self.operand(&need(single.clone(), "TotSingle")?)?;
                if x_in.rank() != 3 && x_in.rank() != 4 {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (${ty}): expected rank 3 or 4", id, ty),
                        id,
                    ));
                }
                let unbatched = x_in.rank() == 3;
                let mut x = if unbatched {
                    x_in.unsqueeze(0).map_err(|e| ce(e, id))?
                } else {
                    x_in
                };
                let pair = |vals: Vec<f64>, default: Option<usize>, def: &str| -> Result<Option<(usize, usize)>, MathError> {
                    if vals.iter().any(|v| v.fract() != 0.0 || *v < 0.0) {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id}: invalid ${def}", id, def),
                            id,
                        ));
                    }
                    match vals.len() {
                        0 => Ok(default.map(|d| (d, d))),
                        1 => Ok(Some((vals[0] as usize, vals[0] as usize))),
                        2 => Ok(Some((vals[0] as usize, vals[1] as usize))),
                        _ => Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id}: wrong arity for ${def}", id, def),
                            id,
                        )),
                    }
                };
                let kernel = pair(self.params_f64(&ops, "PoolKernelSize")?, None, "PoolKernelSize")?
                    .ok_or_else(|| {
                        MathError::coded(
                            "E014",
                            text!("Transformation ${id} (${ty}): missing PoolKernelSize", id, ty),
                            id,
                        )
                    })?;
                let stride = pair(self.params_f64(&ops, "PoolStride")?, None, "PoolStride")?.unwrap_or(kernel);
                let padding = pair(self.params_f64(&ops, "PoolPadding")?, Some(0), "PoolPadding")?.unwrap_or((0, 0));
                let ceil = self.setting_f64(&ops, "PoolCeilMode", id)? != 0.0;
                if ceil {
                    return Err(MathError::coded(
                        "E013",
                        text!("Transformation ${id} (${ty}): ceil_mode is not supported by Candle", id, ty),
                        id,
                    ));
                }
                let y = if ty == "TtMaxPool2d" {
                    let dilation = pair(self.params_f64(&ops, "PoolDilation")?, Some(1), "PoolDilation")?.unwrap_or((1, 1));
                    if dilation != (1, 1) {
                        return Err(MathError::coded(
                            "E013",
                            text!("Transformation ${id} (TtMaxPool2d): dilation != 1 is not supported by Candle", id),
                            id,
                        ));
                    }
                    for (axis, pad) in [(2usize, padding.0), (3usize, padding.1)] {
                        if pad > 0 {
                            let mut pad_shape = x.dims().to_vec();
                            pad_shape[axis] = pad;
                            let neg_inf = Tensor::from_vec(
                                vec![f64::NEG_INFINITY; pad_shape.iter().product()],
                                pad_shape.as_slice(),
                                self.device,
                            )
                            .and_then(|t| t.to_dtype(self.dtype))
                            .map_err(|e| ce(e, id))?;
                            x = Tensor::cat(&[neg_inf.clone(), x, neg_inf], axis).map_err(|e| ce(e, id))?;
                        }
                    }
                    x.max_pool2d_with_stride(kernel, stride).map_err(|e| ce(e, id))?
                } else {
                    let include_pad = self.setting_f64(&ops, "PoolCountIncludePad", id)? != 0.0;
                    let divisor = self.param_f64(&ops, "PoolDivisor")?;
                    let orig_dims = x.dims().to_vec();
                    if padding.0 > 0 {
                        x = x.pad_with_zeros(2, padding.0, padding.0).map_err(|e| ce(e, id))?;
                    }
                    if padding.1 > 0 {
                        x = x.pad_with_zeros(3, padding.1, padding.1).map_err(|e| ce(e, id))?;
                    }
                    let pooled = x.avg_pool2d_with_stride(kernel, stride).map_err(|e| ce(e, id))?;
                    let k_area = (kernel.0 * kernel.1) as f64;
                    if let Some(div) = divisor {
                        pooled.affine(k_area / div, 0.0).map_err(|e| ce(e, id))?
                    } else if !include_pad && (padding.0 > 0 || padding.1 > 0) {
                        let mut mask = Tensor::ones(orig_dims.as_slice(), self.dtype, self.device)
                            .map_err(|e| ce(e, id))?;
                        if padding.0 > 0 {
                            mask = mask.pad_with_zeros(2, padding.0, padding.0).map_err(|e| ce(e, id))?;
                        }
                        if padding.1 > 0 {
                            mask = mask.pad_with_zeros(3, padding.1, padding.1).map_err(|e| ce(e, id))?;
                        }
                        let valid_frac = mask.avg_pool2d_with_stride(kernel, stride).map_err(|e| ce(e, id))?;
                        pooled.broadcast_div(&valid_frac).map_err(|e| ce(e, id))?
                    } else {
                        pooled
                    }
                };
                if unbatched {
                    y.squeeze(0).map_err(|e| ce(e, id))
                } else {
                    Ok(y)
                }
            }
            "TtMatrixIdentity" => {
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let (n, m) = a.dims2().map_err(|_| {
                    MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtMatrixIdentity): expected square matrix", id),
                        id,
                    )
                })?;
                if n != m {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtMatrixIdentity): expected square matrix, got ${n}x${m}", id, n, m),
                        id,
                    ));
                }
                Tensor::eye(n, self.dtype, self.device).map_err(|e| ce(e, id))
            }
            "TtMatrixLowerTriang" => {
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let (r, c) = a.dims2().map_err(|_| {
                    MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtMatrixLowerTriang): expected 2D matrix", id),
                        id,
                    )
                })?;
                let mut mask_data = Vec::with_capacity(r * c);
                for i in 0..r {
                    for j in 0..c {
                        mask_data.push(if j <= i { 1.0_f64 } else { 0.0_f64 });
                    }
                }
                let mask = Tensor::from_vec(mask_data, (r, c), self.device)
                    .and_then(|m| m.to_dtype(self.dtype))
                    .map_err(|e| ce(e, id))?;
                a.broadcast_mul(&mask).map_err(|e| ce(e, id))
            }
            "TtTensorReplicationPad" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let widths = self.params_f64(&ops, "PadWidth")?;
                let rank = x.rank();
                if widths.is_empty()
                    || widths.len() % 2 == 1
                    || widths.len() / 2 > rank
                    || widths.iter().any(|w| w.fract() != 0.0 || *w < 0.0)
                {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtTensorReplicationPad): invalid PadWidth", id),
                        id,
                    ));
                }
                let mut pads = vec![(0usize, 0usize); rank];
                for (k, pair) in widths.chunks(2).enumerate() {
                    pads[rank - 1 - k] = (pair[0] as usize, pair[1] as usize);
                }
                let mut cur = x;
                for (axis, &(l, r)) in pads.iter().enumerate() {
                    if cur.dims()[axis] == 0 {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtTensorReplicationPad): empty axis", id),
                            id,
                        ));
                    }
                    if l > 0 || r > 0 {
                        cur = cur.pad_with_same(axis, l, r).map_err(|e| ce(e, id))?;
                    }
                }
                cur.contiguous().map_err(|e| ce(e, id))
            }
            "TtBatchNorm" | "TtGroupNorm" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                if x.rank() < 2 {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (${ty}): expected rank >= 2", id, ty),
                        id,
                    ));
                }
                let dims = x.dims().to_vec();
                let (n, c) = (dims[0], dims[1]);
                let spatial: usize = dims[2..].iter().product();
                let mut ch_view = vec![1usize; dims.len()];
                ch_view[1] = c;
                let channel_param = |prefix: &str, this: &mut Self| -> Result<Option<Tensor>, MathError> {
                    match Self::role_pred(&ops, |r| r.starts_with(prefix)) {
                        Some(o) => {
                            let t = this.operand(&o)?;
                            if t.dims() != [c] {
                                return Err(MathError::coded(
                                    "E014",
                                    text!("Transformation ${id} (${ty}): channel parameter must have length ${c}", id, ty, c),
                                    id,
                                ));
                            }
                            t.reshape(ch_view.as_slice()).map(Some).map_err(|e| ce(e, id))
                        }
                        None => Ok(None),
                    }
                };
                let gamma = channel_param("TotKernel", self)?;
                let beta = channel_param("TotBias", self)?;
                let mut normed = if ty == "TtBatchNorm" {
                    let eps = self.setting_f64(&ops, "BatchNormEps", id)?;
                    let r_mean = channel_param("TotRunningMean", self)?;
                    let r_var = channel_param("TotRunningVar", self)?;
                    if let (Some(m), Some(v)) = (r_mean, r_var) {
                        let std = (v + eps).and_then(|t| t.sqrt()).map_err(|e| ce(e, id))?;
                        x.broadcast_sub(&m)
                            .and_then(|t| t.broadcast_div(&std))
                            .map_err(|e| ce(e, id))?
                    } else {
                        // Reshape [N, C, S] -> [C, N * S] to reduce per channel
                        let x3 = x.reshape((n, c, spatial)).map_err(|e| ce(e, id))?;
                        let xc = x3.transpose(0, 1).and_then(|t| t.reshape((c, n * spatial))).map_err(|e| ce(e, id))?;
                        let mean = xc.mean_keepdim(1).map_err(|e| ce(e, id))?;
                        let centered = xc.broadcast_sub(&mean).map_err(|e| ce(e, id))?;
                        let var = centered.sqr().and_then(|s| s.mean_keepdim(1)).map_err(|e| ce(e, id))?;
                        let std = (var + eps).and_then(|v| v.sqrt()).map_err(|e| ce(e, id))?;
                        centered
                            .broadcast_div(&std)
                            .and_then(|t| t.reshape((c, n, spatial)))
                            .and_then(|t| t.transpose(0, 1))
                            .and_then(|t| t.contiguous())
                            .and_then(|t| t.reshape(dims.as_slice()))
                            .map_err(|e| ce(e, id))?
                    }
                } else {
                    let eps = self.setting_f64(&ops, "GroupNormEps", id)?;
                    let g = self.setting_f64(&ops, "GroupNormGroups", id)? as usize;
                    if g == 0 || c % g != 0 {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtGroupNorm): groups ${g} does not divide channels ${c}", id, g, c),
                            id,
                        ));
                    }
                    let group_elems = (c / g) * spatial;
                    let xg = x.reshape((n, g, group_elems)).map_err(|e| ce(e, id))?;
                    let mean = xg.mean_keepdim(2).map_err(|e| ce(e, id))?;
                    let centered = xg.broadcast_sub(&mean).map_err(|e| ce(e, id))?;
                    let var = centered.sqr().and_then(|s| s.mean_keepdim(2)).map_err(|e| ce(e, id))?;
                    let std = (var + eps).and_then(|v| v.sqrt()).map_err(|e| ce(e, id))?;
                    centered
                        .broadcast_div(&std)
                        .and_then(|t| t.reshape(dims.as_slice()))
                        .map_err(|e| ce(e, id))?
                };
                if let Some(g) = gamma {
                    normed = normed.broadcast_mul(&g).map_err(|e| ce(e, id))?;
                }
                if let Some(b) = beta {
                    normed = normed.broadcast_add(&b).map_err(|e| ce(e, id))?;
                }
                Ok(normed)
            }
            "TtUpsample" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let rank = x.rank();
                if !(3..=5).contains(&rank) {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtUpsample): expected rank 3..=5, got ${rank}", id, rank),
                        id,
                    ));
                }
                let k = rank - 2;
                let mode = ops
                    .iter()
                    .find_map(|o| match &o.operand {
                        Operand::Enum(e) if o.role == "TotEnumValue" => Some(e.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "UmNearest".into());
                let align = self.setting_f64(&ops, "UpsampleAlignCorners", id)? != 0.0;
                let expand = |v: Vec<f64>| if v.len() == 1 { vec![v[0]; k] } else { v };
                let size = expand(self.params_f64(&ops, "UpsampleSize")?);
                let scale = expand(self.params_f64(&ops, "UpsampleScale")?);
                if (!size.is_empty() && !scale.is_empty()) || (size.is_empty() && scale.is_empty()) {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id} (TtUpsample): specify exactly one of UpsampleSize or UpsampleScale", id),
                        id,
                    ));
                }
                let lengths = &x.dims()[2..];
                let (outs, scales): (Vec<usize>, Option<Vec<f64>>) = if !size.is_empty() {
                    if size.len() != k || size.iter().any(|s| s.fract() != 0.0 || *s < 1.0) {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtUpsample): invalid UpsampleSize", id),
                            id,
                        ));
                    }
                    (size.into_iter().map(|s| s as usize).collect(), None)
                } else {
                    if scale.len() != k || scale.iter().any(|s| *s <= 0.0) {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtUpsample): invalid UpsampleScale", id),
                            id,
                        ));
                    }
                    let computed: Vec<usize> = (0..k).map(|j| (lengths[j] as f64 * scale[j]).floor() as usize).collect();
                    if computed.contains(&0) {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id} (TtUpsample): zero output length", id),
                            id,
                        ));
                    }
                    (computed, Some(scale))
                };
                match (mode.as_str(), k) {
                    ("UmNearest", 1) => {
                        if let Some(ref sc) = scales
                            && (lengths[0] as f64 * sc[0] - outs[0] as f64).abs() > 1e-12
                        {
                            return Err(MathError::coded(
                                "E013",
                                text!("Transformation ${id} (TtUpsample): fractional nearest scale is not supported by Candle", id),
                                id,
                            ));
                        }
                        x.upsample_nearest1d(outs[0]).map_err(|e| ce(e, id))
                    }
                    ("UmNearest", 2) => {
                        if let Some(ref sc) = scales
                            && ((lengths[0] as f64 * sc[0] - outs[0] as f64).abs() > 1e-12
                                || (lengths[1] as f64 * sc[1] - outs[1] as f64).abs() > 1e-12)
                        {
                            return Err(MathError::coded(
                                "E013",
                                text!("Transformation ${id} (TtUpsample): fractional nearest scale is not supported by Candle", id),
                                id,
                            ));
                        }
                        x.upsample_nearest2d(outs[0], outs[1]).map_err(|e| ce(e, id))
                    }
                    ("UmBilinear", 2) => match scales {
                        Some(sc) => x.upsample_bilinear2d_with_scale(sc[0], sc[1], align).map_err(|e| ce(e, id)),
                        None => x.upsample_bilinear2d(outs[0], outs[1], align).map_err(|e| ce(e, id)),
                    },
                    (m, _) => Err(MathError::coded(
                        "E013",
                        text!("Transformation ${id} (TtUpsample): mode ${m} on ${k}D is not supported by Candle", id, m, k),
                        id,
                    )),
                }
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
