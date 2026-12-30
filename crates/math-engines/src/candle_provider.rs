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

/// A GPU as the CUDA runtime of this process lists it: its ordinal there and its uuid. Three things are kept apart:
/// the physical identity of a GPU (its uuid, `PhysicalDevice.uuid`, the one the device driver writes to), its
/// visibility in this process (`CUDA_VISIBLE_DEVICES` hides and reorders GPUs), and the ordinal the runtime gives it
/// among the visible ones, which is what Candle opens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisibleGpu {
    pub ordinal: usize,
    pub uuid: String,
}

/// The 32 hexadecimal digits of a GPU uuid as `nvidia-smi` prints it (`GPU-…`) or of a partition (`MIG-…`), lower
/// case and without dashes: the 16 bytes `cuDeviceGetUuid` gives for the same GPU or partition.
pub fn uuid_digits(uuid: &str) -> Result<String, MathError> {
    let t = uuid.trim();
    let body = t.strip_prefix("GPU-").or_else(|| t.strip_prefix("MIG-")).unwrap_or(t);
    let digits: String = body.chars().filter(|c| *c != '-').collect::<String>().to_ascii_lowercase();
    if digits.len() != 32 || !digits.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(MathError::coded_free(
            "E013",
            text!(
                "GPU uuid ${uuid} is not a uuid of a GPU or of a partition (GPU-… or MIG-… with 32 hexadecimal digits); the form MIG-GPU-…/gi/ci of old drivers is not accepted",
                uuid = t
            ),
        ));
    }
    Ok(digits)
}

/// The ordinal of the GPU of uuid `uuid` among those the runtime of this process lists in `visible`. A GPU hidden
/// by `visibility` (the value of `CUDA_VISIBLE_DEVICES`, named in the message) or missing from the machine is
/// refused: no other GPU is taken in its place.
pub fn resolve_gpu_ordinal(uuid: &str, visible: &[VisibleGpu], visibility: Option<&str>) -> Result<usize, MathError> {
    let want = uuid_digits(uuid)?;
    let mut found = Vec::new();
    for gpu in visible {
        if uuid_digits(&gpu.uuid)? == want {
            found.push(gpu.ordinal);
        }
    }
    match found.as_slice() {
        [ordinal] => Ok(*ordinal),
        [] => {
            let listed = visible.iter().map(|g| format!("{}={}", g.ordinal, g.uuid)).collect::<Vec<_>>().join(", ");
            Err(MathError::coded_free(
                "E013",
                text!(
                    "GPU ${uuid} is not among the GPUs this process sees (CUDA_VISIBLE_DEVICES=${vis}; visible: ${listed}): it is hidden or not on this machine",
                    uuid = uuid.trim(),
                    vis = visibility.unwrap_or("unset"),
                    listed = if listed.is_empty() { "none".to_string() } else { listed }
                ),
            ))
        }
        _ => Err(MathError::coded_free(
            "E013",
            text!("GPU ${uuid} is listed more than once by the CUDA runtime", uuid = uuid.trim()),
        )),
    }
}

/// The GPUs the CUDA runtime of this process lists, with their uuids (`cuDeviceGetUuid`).
///
/// NOT VERIFIED: written against cudarc 0.19.10 and never built or run, since this machine has no CUDA toolkit or
/// GPU (docs/Verification.md); the resolution above is tested on simulated lists.
#[cfg(feature = "candle-cuda")]
pub fn cuda_visible_gpus() -> Result<Vec<VisibleGpu>, MathError> {
    use candle_core::cuda_backend::cudarc::driver::result;
    let failed = |e: result::DriverError| {
        MathError::coded_free("E013", text!("The CUDA runtime cannot list its GPUs: ${err}", err = e.to_string()))
    };
    result::init().map_err(failed)?;
    let count = result::device::get_count().map_err(failed)?;
    let mut out = Vec::new();
    for ordinal in 0..count {
        let dev = result::device::get(ordinal).map_err(failed)?;
        let id = result::device::get_uuid(dev).map_err(failed)?;
        let hex: String = id.bytes.iter().map(|b| format!("{:02x}", *b as u8)).collect();
        let uuid = format!("GPU-{}-{}-{}-{}-{}", &hex[0..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..32]);
        out.push(VisibleGpu { ordinal: ordinal as usize, uuid });
    }
    Ok(out)
}

#[cfg(not(feature = "candle-cuda"))]
pub fn cuda_visible_gpus() -> Result<Vec<VisibleGpu>, MathError> {
    Err(MathError::coded_free(
        "E013",
        text!("Candle CUDA backend requested but `candle-cuda` feature is not enabled"),
    ))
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
    "TtGumbelSoftmax",
    "TtLstm",
    "TtGru",
    "TtGatedDeltaNet",
    "TtTensorLogSoftmax",
    "TtMatrixProduct",
    "TtRelationProduct",
    "TtRelationClosure",
    "TtRelationReflexiveClosure",
    "TtVectorDot",
    "TtTensorElement",
    "TtMatrixTranspose",
    "TtLinearMap",
    "TtHomogeneousMap",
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
    "TtTensorTan",
    "TtTensorSinh",
    "TtTensorCosh",
    "TtTensorAsin",
    "TtTensorAcos",
    "TtTensorAtan",
    "TtTensorAsinh",
    "TtTensorAcosh",
    "TtTensorAtanh",
    "TtTensorExpm1",
    "TtTensorLog1p",
    "TtTensorLog2",
    "TtTensorLog10",
    "TtTensorRsqrt",
    "TtTensorTrunc",
    "TtTensorHardTanh",
    "TtTensorAtan2",
    "TtTensorFmod",
    "TtTensorRemainder",
    "TtTensorLogicalAnd",
    "TtTensorLogicalOr",
    "TtTensorLogicalXor",
    "TtTensorLogicalNot",
    "TtTensorIndicator",
    "TtTensorIsNan",
    "TtTensorIsInf",
    "TtTensorBitwiseAnd",
    "TtTensorBitwiseOr",
    "TtTensorBitwiseXor",
    "TtTensorBitwiseNot",
    "TtTensorProd",
    "TtTensorAny",
    "TtTensorTopK",
    "TtTensorWindows",
    "TtTensorSelu",
    "TtTensorMish",
    "TtTensorHardSigmoid",
    "TtTensorPRelu",
    "TtTensorSwiGlu",
    "TtTensorLogSumExp",
    "TtTensorArgSort",
    "TtTensorStack",
    "TtTensorRoll",
    "TtTensorOneHot",
    "TtLossNll",
    "TtLossHuber",
    "TtTensorFull",
    "TtTensorArange",
    "TtTensorMeshgrid",
    "TtTensorToDtype",
    "TtRandom",
    "TtTensorNonzero",
    "TtTensorReflectionPad",
    "TtTensorCircularPad",
    "TtTensorIndexFill",
    "TtTensorIndexCopy",
    "TtTensorIndexPut",
    "TtTensorScatterReduce",
    "TtTensorSelectScatter",
    "TtTensorSliceScatter",
    "TtTensorDiagonalScatter",
    "TtDiagExtract",
    "TtMatrixBandExtract",
    "TtBlockMatrixExtr",
    "TtInstanceNorm",
    "TtConv3d",
    "TtConvTranspose1d",
    "TtConvTranspose2d",
    "TtConvTranspose3d",
    "TtMaxPool1d",
    "TtMaxPool3d",
    "TtAvgPool1d",
    "TtAvgPool3d",
    "TtAdaptiveAvgPool1d",
    "TtAdaptiveAvgPool2d",
    "TtAdaptiveAvgPool3d",
    "TtAdaptiveMaxPool1d",
    "TtAdaptiveMaxPool2d",
    "TtAdaptiveMaxPool3d",
    "TtUnfold",
    "TtFold",
    "TtGridSample",
    "TtEmbeddingBag",
    "TtCdist",
    "TtPdist",
];

/// The operations that read values of the device on the host while they compute (Providers.md, *Host steps*):
/// a value computed on the host, positions or a number read to build a copy, a check of their values. On a GPU each
/// is a copy to the host. The test over every operation records the reads and requires this list, no more, no less.
pub const HOST_STEPS: &[&str] = &[
    "TtAdaptiveMaxPool1d",
    "TtAdaptiveMaxPool2d",
    "TtAdaptiveMaxPool3d",
    "TtEmbedding",
    "TtEmbeddingBag",
    "TtGridSample",
    "TtGumbelSoftmax",
    "TtHomogeneousMap",
    "TtLinearMap",
    "TtLossCrossEntropy",
    "TtLossNll",
    "TtMaxPool1d",
    "TtMaxPool3d",
    "TtNorm",
    "TtRandom",
    "TtTensorAcos",
    "TtTensorAcosh",
    "TtTensorArgSort",
    "TtTensorAsin",
    "TtTensorAsinh",
    "TtTensorAtan",
    "TtTensorAtan2",
    "TtTensorAtanh",
    "TtTensorBitwiseAnd",
    "TtTensorBitwiseNot",
    "TtTensorBitwiseOr",
    "TtTensorBitwiseXor",
    "TtTensorElement",
    "TtTensorExpm1",
    "TtTensorFmod",
    "TtTensorFull",
    "TtTensorGather",
    "TtTensorIndexAdd",
    "TtTensorIndexCopy",
    "TtTensorIndexFill",
    "TtTensorIndexPut",
    "TtTensorIndexSelect",
    "TtTensorLog1p",
    "TtTensorNonzero",
    "TtTensorOneHot",
    "TtTensorProd",
    "TtTensorRemainder",
    "TtTensorScatter",
    "TtTensorScatterAdd",
    "TtTensorScatterReduce",
    "TtTensorToDtype",
    "TtTensorTopK",
];

/// What a plan on an accelerator does with the operations of [`HOST_STEPS`] (`candle-host-steps` in MoquiConf.xml):
/// `Allow` runs them, naming them in the messages of the run; `Refuse` refuses the model before computing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HostSteps {
    #[default]
    Allow,
    Refuse,
}

impl HostSteps {
    /// The setting's value, `allow` or `refuse`.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "allow" => Some(Self::Allow),
            "refuse" => Some(Self::Refuse),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CandleProvider {
    pub backend: CandleBackend,
    pub dtype: Option<DType>,
    pub host_steps: HostSteps,
}

/// The transformations of the model that read values on the host (type in [`HOST_STEPS`]), by id.
pub fn host_transformations(ir: &MathIr, view: &ModelView<'_>) -> Vec<(String, String)> {
    ir.entities
        .get("moqui.math.Transformation")
        .into_iter()
        .flatten()
        .filter(|(id, _)| view.owns_record("moqui.math.Transformation", id))
        .filter_map(|(id, a)| {
            let kind = a.get("transformationTypeEnumId")?;
            HOST_STEPS.contains(&kind.as_str()).then(|| (id.clone(), kind.clone()))
        })
        .collect()
}

impl CandleProvider {
    pub fn with_backend(backend: CandleBackend, dtype: Option<DType>) -> Self {
        Self { backend, dtype, host_steps: HostSteps::Allow }
    }

    /// The provider of a resource descriptor. A CUDA GPU is found by its `uuid` among the GPUs this process sees,
    /// never by the descriptor's ordinal, which may name another GPU once `CUDA_VISIBLE_DEVICES`, a second GPU or a
    /// reboot changes the order; Metal and Vulkan devices are opened by their ordinal.
    pub fn from_descriptor(backend: &str, ordinal: usize, uuid: Option<&str>, dtype: &str) -> Result<Self, MathError> {
        Self::from_descriptor_with(backend, ordinal, uuid, dtype, || {
            let visibility = std::env::var("CUDA_VISIBLE_DEVICES").ok();
            Ok((cuda_visible_gpus()?, visibility))
        })
    }

    /// `from_descriptor` with the GPUs of this process listed by `visible` (with the value of
    /// `CUDA_VISIBLE_DEVICES`), so that the resolution is tested on simulated machines.
    pub fn from_descriptor_with(
        backend: &str,
        ordinal: usize,
        uuid: Option<&str>,
        dtype: &str,
        visible: impl FnOnce() -> Result<(Vec<VisibleGpu>, Option<String>), MathError>,
    ) -> Result<Self, MathError> {
        let b = match backend.trim().to_ascii_lowercase().as_str() {
            "" | "cpu" => CandleBackend::Cpu,
            "cuda" => {
                let Some(uuid) = uuid.map(str::trim).filter(|u| !u.is_empty()) else {
                    return Err(MathError::coded_free(
                        "E013",
                        text!("A CUDA resource needs the uuid of its GPU (PhysicalDevice.uuid): an ordinal alone may name another GPU"),
                    ));
                };
                let (gpus, visibility) = visible()?;
                CandleBackend::Cuda(resolve_gpu_ordinal(uuid, &gpus, visibility.as_deref())?)
            }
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
        Ok(Self { backend: b, dtype: dt, host_steps: HostSteps::Allow })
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
        if backend != CandleBackend::Cpu && self.host_steps == HostSteps::Refuse {
            let found = host_transformations(ir, &view);
            if !found.is_empty() {
                let list = found.iter().map(|(id, kind)| format!("{id} ({kind})")).collect::<Vec<_>>().join(", ");
                return Err(MathError::coded_free(
                    "E013",
                    text!(
                        "on ${backend} the model reads values on the host in ${list}, and candle-host-steps is refuse (Providers.md, Host steps)",
                        backend = backend.label(),
                        list
                    ),
                ));
            }
        }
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

/// The stack of the thread a plan of Candle runs on. `CandleEval::transformation` recurs through the operands, and a
/// frame of its match over every operation is large in a build without optimization (about half a MiB): the 2 MiB of
/// a thread of the server or of a test hold a few levels only. The memory is reserved, and used only as deep as the
/// model goes.
const CANDLE_STACK: usize = 256 << 20;

impl Plan for CandlePlan {
    fn execute(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        let backend = self.backend;
        let (result, reads) = std::thread::scope(|scope| {
            let run = std::thread::Builder::new()
                .name("candle".into())
                .stack_size(CANDLE_STACK)
                .spawn_scoped(scope, || {
                    crate::candle_host::start_recording();
                    let result = self.run(inputs, budget);
                    (result, crate::candle_host::take_recorded())
                })
                .map_err(|e| MathError::coded("E013", text!("the Candle engine has no thread: ${error}", error = e.to_string()), ""))?;
            Ok::<_, MathError>(run.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
        })?;
        let note = (backend != CandleBackend::Cpu).then(|| host_steps_note(&reads)).flatten();
        crate::candle_host::extend_recorded(reads);
        let mut out = result?;
        out.messages.extend(note);
        Ok(out)
    }
}

impl CandlePlan {
    fn run(&mut self, inputs: &Inputs, budget: &RunBudget) -> Result<Outputs, MathError> {
        budget.check()?;
        let mut view = ModelView::new(&self.ir, self.plan.model_id.as_deref())?;
        view.set_request(&self.plan);
        let mut settled = inputs.clone();
        view.settle_inputs(&mut settled)?;
        view.bind_inputs(&settled)?;
        view.check_sizes(budget.max_tensor_bytes, &self.plan.outputs)?;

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
        if !ev.fused.is_empty() {
            out.messages.push(format!("fused kernels: {}", ev.fused.join(", ")));
        }
        out.messages.extend(view.draws_note());
        Ok(out)
    }
}

/// The message of a run on an accelerator that read values on the host (Providers.md, *Host steps*): each
/// transformation with how many reads and elements, in the order of its first read.
fn host_steps_note(reads: &[crate::candle_host::HostRead]) -> Option<String> {
    let mut order: Vec<(&str, &str, usize, usize)> = Vec::new();
    for r in reads {
        match order.iter_mut().find(|o| o.0 == r.transformation) {
            Some(o) => {
                o.2 += 1;
                o.3 += r.elements;
            }
            None => order.push((&r.transformation, &r.kind, 1, r.elements)),
        }
    }
    (!order.is_empty()).then(|| {
        let parts: Vec<String> = order.iter().map(|(t, k, n, e)| format!("{t} {k} ×{n} ({e} elements)")).collect();
        format!("host steps: {}", parts.join(", "))
    })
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

/// λ and α of SELU (Klambauer et al. 2017), as the reference executor.
const SELU_SCALE: f64 = 1.0507009873554804934193349852946;
const SELU_ALPHA: f64 = 1.6732632423543772848170429916717;

pub(crate) fn from_candle(t: &Tensor, record: &str) -> Result<TensorData, MathError> {
    crate::candle_host::noted(t);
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
    /// The fused kernels of Candle the run used, each with its transformation (Language.md 8.4): the run's messages say
    /// them.
    pub fused: Vec<String>,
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
            fused: Vec::new(),
        }
    }

    /// The bytes of the tensors this evaluation holds: its arguments and every result it keeps until it ends.
    pub fn held_bytes(&self) -> usize {
        self.arguments.values().chain(self.cache.values()).map(|t| t.elem_count() * t.dtype().size_in_bytes()).sum()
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
                // a position outside its axis is E014, as on the reference engine and LibTorch (Language.md 8.4)
                return Err(MathError::coded(
                    "E014",
                    text!("Transformation ${id}: index ${v} out of range 1..=${axis_len}", id, v, axis_len),
                    id,
                ));
            }
            out.push(p as u32);
        }
        Tensor::from_vec(out, host.shape.as_slice(), self.device).map_err(|e| ce(e, id))
    }

    /// Two operands broadcast to their common shape, for an operation of one shape on both.
    fn broadcast_pair(&mut self, l: &OperandRef, r: &OperandRef, id: &str) -> Result<(Tensor, Tensor), MathError> {
        let a = self.operand(l)?;
        let b = self.operand(r)?;
        let shape = broadcast_shape(a.dims(), b.dims()).map_err(|m| MathError::at(m, id))?;
        let a = a.broadcast_as(shape.as_slice()).map_err(|e| ce(e, id))?;
        let b = b.broadcast_as(shape.as_slice()).map_err(|e| ce(e, id))?;
        Ok((a, b))
    }

    /// An operation on bits takes whole numbers, as the reference executor (`E014` otherwise).
    fn whole_numbers(&self, x: &Tensor, id: &str) -> Result<(), MathError> {
        let values = crate::candle_host::read(x).map_err(|e| ce(e, id))?;
        match values.into_iter().find(|v| v.fract() != 0.0 || v.abs() > 9.007_199_254_740_992e15) {
            Some(value) => Err(MathError::coded(
                "E014",
                text!("Transformation ${id}: an operation on bits of ${value}, which is not an integer", id, value),
                id,
            )),
            None => Ok(()),
        }
    }

    /// The 0-based positions held 1-based in a tensor of indices, on the host.
    fn host_positions(&self, index: &Tensor, axis_len: usize, id: &str) -> Result<Vec<usize>, MathError> {
        let at = self.index_positions(index, axis_len, id)?;
        let v = crate::candle_host::read_u32(&at).map_err(|e| ce(e, id))?;
        Ok(v.into_iter().map(|p| p as usize).collect())
    }

    /// A number of an extraction record of the transformation (`DiagonalExtraction`, `BandExtraction`, …).
    fn extraction(&self, entity: &str, field: &str, id: &str) -> Option<i64> {
        self.view.record(entity, id).and_then(|x| x.get(field)).and_then(|v| v.parse().ok())
    }

    /// A convolution or a pooling over the last k axes that Candle has no kernel for (`conv3d`, the poolings of 1 and 3
    /// axes, the adaptive ones), as the reference executor: the window of each result read from a table of copies
    /// (candle_host::copied), multiplied by the kernels, averaged, or its largest element picked.
    fn spatial(&mut self, id: &str, ty: &str, ops: &[OperandRef], single: Option<OperandRef>) -> Result<Tensor, MathError> {
        use crate::candle_host::{copied, ravel, unravel};
        let (family, k) = crate::eval::spatial_family(ty).unwrap_or(("", 0));
        let fail = |what: Text| MathError::coded("E014", what, id);
        let x = self.operand(&single.ok_or_else(|| MathError::at(text!("Transformation ${id} (${ty}): missing TotSingle", id, ty = ty.to_string()), id))?)?;
        let rank = x.rank();
        if rank != k + 1 && rank != k + 2 {
            return Err(fail(text!("Transformation ${id}: `${operation}` takes ${a} or ${b} axes, not ${rank}", id, operation = ty.to_string(), a = k + 1, b = k + 2, rank)));
        }
        let batched = rank == k + 2;
        let mut xs = x.dims().to_vec();
        if !batched {
            xs.insert(0, 1);
        }
        let (n, c, lengths) = (xs[0], xs[1], xs[2..].to_vec());
        let per_axis = |this: &Self, def: &str, default: Option<usize>| -> Result<Option<Vec<usize>>, MathError> {
            let v = this.params_f64(ops, def)?;
            match v.len() {
                0 => Ok(default.map(|d| vec![d; k])),
                1 => Ok(Some(vec![v[0] as usize; k])),
                m if m == k => Ok(Some(v.iter().map(|x| *x as usize).collect())),
                m => Err(fail(text!("Transformation ${id}: `${parameter}` takes one value or ${k}, not ${count}", id, parameter = def.to_string(), k, count = m))),
            }
        };
        let lengths_of = |kernel: &[usize], stride: &[usize], padding: &[usize], dilation: &[usize], ceil: bool| -> Result<Vec<usize>, MathError> {
            (0..k).map(|j| crate::eval::window_length(lengths[j], kernel[j], stride[j], padding[j], dilation[j], ceil)
                .ok_or_else(|| fail(text!("Transformation ${id}: the window does not fit axis ${axis}, of length ${length} with padding ${padding}", id, axis = rank - k + j + 1, length = lengths[j], padding = padding[j]))))
                .collect()
        };
        let at = |b: usize, ch: usize, place: &[i64]| -> Option<usize> {
            let mut i = vec![b, ch];
            for (j, p) in place.iter().enumerate() {
                if *p < 0 || *p as usize >= lengths[j] {
                    return None;
                }
                i.push(*p as usize);
            }
            Some(ravel(&i, &xs))
        };
        let (channels, outs, flat) = match family {
            "TtConv" => {
                let w = self.operand(&Self::role_pred(ops, |r| r.starts_with("TotKernel")).ok_or_else(|| fail(text!("Transformation ${id}: missing TotKernel", id)))?)?;
                let bias = Self::role_pred(ops, |r| r.starts_with("TotBias")).map(|o| self.operand(&o)).transpose()?;
                let groups = self.setting_f64(ops, "ConvGroups", id)?.max(1.0) as usize;
                if w.rank() != k + 2 {
                    return Err(fail(text!("Transformation ${id}: the kernel has ${rank} axes, not ${want}", id, rank = w.rank(), want = k + 2)));
                }
                let (count, inputs) = (w.dims()[0], w.dims()[1]);
                if count % groups != 0 || inputs * groups != c || bias.as_ref().is_some_and(|b| b.dims() != [count]) {
                    return Err(fail(text!("Transformation ${id}: kernels ${kernels}, groups ${groups} and ${channels} input channels do not fit", id, kernels = format!("{:?}", w.dims()), groups, channels = c)));
                }
                let kernel = w.dims()[2..].to_vec();
                let stride = per_axis(self, "ConvStride", Some(1))?.unwrap_or_default();
                let padding = per_axis(self, "ConvPadding", Some(0))?.unwrap_or_default();
                let dilation = per_axis(self, "ConvDilation", Some(1))?.unwrap_or_default();
                let outs = lengths_of(&kernel, &stride, &padding, &dilation, false)?;
                let (places, taps): (usize, usize) = (outs.iter().product(), kernel.iter().product());
                // the table n × places × (channel, tap): the input under each tap of each window, 0 in the padding
                let mut map = Vec::with_capacity(n * places * c * taps);
                for b in 0..n {
                    for pl in 0..places {
                        let o = unravel(pl, &outs);
                        for ch in 0..c {
                            for t in 0..taps {
                                let tap = unravel(t, &kernel);
                                let place: Vec<i64> = (0..k).map(|j| (o[j] * stride[j] + tap[j] * dilation[j]) as i64 - padding[j] as i64).collect();
                                map.push(at(b, ch, &place));
                            }
                        }
                    }
                }
                let table = copied(&[&x], &map, 0.0, &[n, places, c * taps]).map_err(|e| ce(e, id))?;
                let per_group = count / groups;
                let mut parts = Vec::with_capacity(groups);
                for g in 0..groups {
                    let cols = table.narrow(2, g * inputs * taps, inputs * taps).map_err(|e| ce(e, id))?;
                    let wg = w.narrow(0, g * per_group, per_group).and_then(|t| t.reshape((per_group, inputs * taps))).and_then(|t| t.t()).map_err(|e| ce(e, id))?;
                    parts.push(cols.broadcast_matmul(&wg).map_err(|e| ce(e, id))?);
                }
                let mut y = Tensor::cat(&parts, 2).and_then(|t| t.transpose(1, 2)).and_then(|t| t.contiguous()).map_err(|e| ce(e, id))?;
                if let Some(b) = bias {
                    y = y.broadcast_add(&b.reshape((1, count, 1)).map_err(|e| ce(e, id))?).map_err(|e| ce(e, id))?;
                }
                (count, outs, y)
            }
            "TtConvTranspose" => {
                let w = self.operand(&Self::role_pred(ops, |r| r.starts_with("TotKernel")).ok_or_else(|| fail(text!("Transformation ${id}: missing TotKernel", id)))?)?;
                let bias = Self::role_pred(ops, |r| r.starts_with("TotBias")).map(|o| self.operand(&o)).transpose()?;
                let groups = self.setting_f64(ops, "ConvGroups", id)?.max(1.0) as usize;
                if w.rank() != k + 2 || w.dims()[0] != c || c % groups != 0 {
                    return Err(fail(text!("Transformation ${id}: kernels ${kernels}, groups ${groups} and ${channels} input channels do not fit", id, kernels = format!("{:?}", w.dims()), groups, channels = c)));
                }
                let (inputs, per_group) = (c / groups, w.dims()[1]);
                let count = per_group * groups;
                if bias.as_ref().is_some_and(|b| b.dims() != [count]) {
                    return Err(fail(text!("Transformation ${id}: kernels ${kernels}, groups ${groups} and ${channels} input channels do not fit", id, kernels = format!("{:?}", w.dims()), groups, channels = c)));
                }
                let kernel = w.dims()[2..].to_vec();
                let stride = per_axis(self, "ConvStride", Some(1))?.unwrap_or_default();
                let padding = per_axis(self, "ConvPadding", Some(0))?.unwrap_or_default();
                let extra = per_axis(self, "ConvOutputPadding", Some(0))?.unwrap_or_default();
                let dilation = per_axis(self, "ConvDilation", Some(1))?.unwrap_or_default();
                let mut outs = Vec::with_capacity(k);
                for j in 0..k {
                    let o = (lengths[j] as i64 - 1) * stride[j] as i64 - 2 * padding[j] as i64 + (dilation[j] * (kernel[j].max(1) - 1)) as i64 + extra[j] as i64 + 1;
                    if o < 1 || (extra[j] >= stride[j] && extra[j] >= dilation[j]) {
                        return Err(fail(text!("Transformation ${id}: the window does not fit axis ${axis}, of length ${length} with padding ${padding}", id, axis = rank - k + j + 1, length = lengths[j], padding = padding[j])));
                    }
                    outs.push(o as usize);
                }
                let (places, taps): (usize, usize) = (outs.iter().product(), kernel.iter().product());
                // the table n × places × (channel, tap): the input element whose kernel reaches each output with
                // each tap (o = i s − p + tap d), 0 where none does
                let mut map = Vec::with_capacity(n * places * c * taps);
                for b in 0..n {
                    for pl in 0..places {
                        let o = unravel(pl, &outs);
                        for ch in 0..c {
                            for t in 0..taps {
                                let tap = unravel(t, &kernel);
                                let place: Option<Vec<i64>> = (0..k)
                                    .map(|j| {
                                        let reach = o[j] as i64 + padding[j] as i64 - (tap[j] * dilation[j]) as i64;
                                        (reach % stride[j] as i64 == 0).then(|| reach / stride[j] as i64)
                                    })
                                    .collect();
                                map.push(place.and_then(|p| at(b, ch, &p)));
                            }
                        }
                    }
                }
                let table = copied(&[&x], &map, 0.0, &[n, places, c * taps]).map_err(|e| ce(e, id))?;
                let mut parts = Vec::with_capacity(groups);
                for g in 0..groups {
                    let cols = table.narrow(2, g * inputs * taps, inputs * taps).map_err(|e| ce(e, id))?;
                    let wg = w
                        .narrow(0, g * inputs, inputs)
                        .and_then(|t| t.reshape((inputs, per_group, taps)))
                        .and_then(|t| t.permute((0, 2, 1)))
                        .and_then(|t| t.reshape((inputs * taps, per_group)))
                        .map_err(|e| ce(e, id))?;
                    parts.push(cols.broadcast_matmul(&wg).map_err(|e| ce(e, id))?);
                }
                let mut y = Tensor::cat(&parts, 2).and_then(|t| t.transpose(1, 2)).and_then(|t| t.contiguous()).map_err(|e| ce(e, id))?;
                if let Some(b) = bias {
                    y = y.broadcast_add(&b.reshape((1, count, 1)).map_err(|e| ce(e, id))?).map_err(|e| ce(e, id))?;
                }
                (count, outs, y)
            }
            "TtMaxPool" | "TtAvgPool" => {
                let kernel = per_axis(self, "PoolKernelSize", None)?.ok_or_else(|| fail(text!("Transformation ${id}: `${operation}` needs `kernel_size`", id, operation = ty.to_string())))?;
                let stride = per_axis(self, "PoolStride", None)?.unwrap_or_else(|| kernel.clone());
                let padding = per_axis(self, "PoolPadding", Some(0))?.unwrap_or_default();
                let dilation = if family == "TtMaxPool" { per_axis(self, "PoolDilation", Some(1))?.unwrap_or_default() } else { vec![1; k] };
                if (0..k).any(|j| padding[j] * 2 > kernel[j]) {
                    return Err(fail(text!("Transformation ${id}: the padding is more than half the kernel", id)));
                }
                let ceil = self.setting_f64(ops, "PoolCeilMode", id)? != 0.0;
                let outs = lengths_of(&kernel, &stride, &padding, &dilation, ceil)?;
                let include = family == "TtAvgPool" && self.setting_f64(ops, "PoolCountIncludePad", id)? != 0.0;
                let divisor = self.param_f64(ops, "PoolDivisor")?;
                let places: usize = outs.iter().product();
                let taps: usize = kernel.iter().product();
                let mut members = Vec::with_capacity(n * c * places);
                let mut factor = Vec::with_capacity(n * c * places);
                for b in 0..n {
                    for ch in 0..c {
                        for pl in 0..places {
                            let o = unravel(pl, &outs);
                            let row: Vec<usize> = (0..taps).filter_map(|t| {
                                let tap = unravel(t, &kernel);
                                let place: Vec<i64> = (0..k).map(|j| (o[j] * stride[j] + tap[j] * dilation[j]) as i64 - padding[j] as i64).collect();
                                at(b, ch, &place)
                            }).collect();
                            let padded: usize = (0..k).map(|j| {
                                let start = (o[j] * stride[j]) as i64 - padding[j] as i64;
                                let end = (start + kernel[j] as i64).min((lengths[j] + padding[j]) as i64);
                                (end - start) as usize
                            }).product();
                            factor.push(divisor.unwrap_or(if include { padded as f64 } else { row.len() as f64 }).recip());
                            members.push(row);
                        }
                    }
                }
                let y = self.pooled(&x, &members, &factor, family == "TtMaxPool", id)?;
                (c, outs, y)
            }
            _ => {
                let outs = per_axis(self, "AdaptiveOutputSize", None)?.ok_or_else(|| fail(text!("Transformation ${id}: `${operation}` needs `output_size`", id, operation = ty.to_string())))?;
                let places: usize = outs.iter().product();
                let mut members = Vec::with_capacity(n * c * places);
                let mut factor = Vec::with_capacity(n * c * places);
                for b in 0..n {
                    for ch in 0..c {
                        for pl in 0..places {
                            let o = unravel(pl, &outs);
                            let ranges: Vec<(usize, usize)> = (0..k).map(|j| (o[j] * lengths[j] / outs[j], ((o[j] + 1) * lengths[j]).div_ceil(outs[j]))).collect();
                            let span: Vec<usize> = ranges.iter().map(|(a, b)| b - a).collect();
                            let row: Vec<usize> = (0..span.iter().product::<usize>()).filter_map(|t| {
                                let tap = unravel(t, &span);
                                let place: Vec<i64> = (0..k).map(|j| (ranges[j].0 + tap[j]) as i64).collect();
                                at(b, ch, &place)
                            }).collect();
                            factor.push((row.len() as f64).recip());
                            members.push(row);
                        }
                    }
                }
                let y = self.pooled(&x, &members, &factor, family == "TtAdaptiveMaxPool", id)?;
                (c, outs, y)
            }
        };
        let mut out_shape = [vec![n, channels], outs].concat();
        if !batched {
            out_shape.remove(0);
        }
        flat.reshape(out_shape.as_slice()).map_err(|e| ce(e, id))
    }

    /// The windows `members` of `x`: their largest element picked at the point (`max`), or their sum times `factor`.
    fn pooled(&self, x: &Tensor, members: &[Vec<usize>], factor: &[f64], max: bool, id: &str) -> Result<Tensor, MathError> {
        use crate::candle_host::{copied, picked, row_sums};
        if max {
            let values = crate::candle_host::read(x).map_err(|e| ce(e, id))?;
            if members.iter().any(Vec::is_empty) {
                return Err(MathError::coded("E014", text!("Transformation ${id}: max or min of no value", id), id));
            }
            let map: Vec<Option<usize>> = members.iter().map(|row| Some(picked(&values, row, true))).collect();
            copied(&[x], &map, 0.0, &[map.len()]).map_err(|e| ce(e, id))
        } else {
            let rows: Vec<Vec<Option<usize>>> = members.iter().map(|r| r.iter().map(|m| Some(*m)).collect()).collect();
            row_sums(x, &rows, factor, None).map_err(|e| ce(e, id))
        }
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

    // 2-bis e: Candle's own LSTM and GRU, fed with the weights of the model through a VarBuilder of tensors,
    // which keeps them in the graph: their derivative reaches the training (Language.md 8.4)
    /// Whether a fused kernel of Candle, which has no derivative and computes in 32 bits, may take the place of the
    /// operations it fuses: a run in F32 that does not train, no operand carrying a derivative (Language.md 8.4).
    fn may_fuse(&self, operands: &[&Tensor]) -> bool {
        self.dtype == DType::F32 && !self.training && operands.iter().all(|t| !t.track_op())
    }

    /// The transformation that computes an operand and its type, when the plan computes it: a value given to the run,
    /// or one held in the database, has none.
    fn computed_by(&self, op: &OperandRef) -> Option<(String, String)> {
        let tid = match &op.operand {
            Operand::Transformation(tid) => tid.clone(),
            Operand::Tensor(r) | Operand::Vector(r) | Operand::Matrix(r) => {
                if self.arguments.contains_key(r.as_str()) {
                    return None;
                }
                let field = match &op.operand {
                    Operand::Tensor(_) => "resultTensorId",
                    Operand::Vector(_) => "resultVectorId",
                    _ => "resultMatrixId",
                };
                self.producer(field, r)?
            }
            _ => return None,
        };
        let ty = self.view.transformation(&tid)?.get("transformationTypeEnumId")?.clone();
        Some((tid, ty))
    }

    /// A composition the fork of Candle runs as one fused kernel (Language.md 8.4, Fused kernels): `silu(g) ⊙ u`,
    /// `softmax(topk(x; k))` along the rows of a matrix, the mean over the streams of `x ⊙ σ(g)` and the scaled
    /// dot-product attention without a mask. Only where `may_fuse` holds; otherwise, and for any other shape, `None`
    /// and the operations as written.
    #[inline(never)]
    fn fused_composition(&mut self, id: &str, ty: &str, ops: &[OperandRef]) -> Result<Option<Tensor>, MathError> {
        if self.dtype != DType::F32 || self.training {
            return Ok(None);
        }
        let role = |ops: &[OperandRef], r: &str| ops.iter().find(|o| o.role == r).cloned();
        let side = |ops: &[OperandRef], r: &str| ops.iter().find(|o| o.role.contains(r)).cloned();
        match ty {
            "TtTensorMul" => {
                let (Some(l), Some(r)) = (side(ops, "Left"), side(ops, "Right")) else { return Ok(None) };
                let (silu, other) = match (self.computed_by(&l), self.computed_by(&r)) {
                    (Some((t, k)), _) if k == "TtTensorSilu" => (t, r),
                    (_, Some((t, k))) if k == "TtTensorSilu" => (t, l),
                    _ => return Ok(None),
                };
                let inner = self.view.operands(&silu).to_vec();
                let Some(g) = role(&inner, "TotSingle") else { return Ok(None) };
                let (g, u) = (self.operand(&g)?, self.operand(&other)?);
                if g.shape() != u.shape() || g.rank() == 0 || !self.may_fuse(&[&g, &u]) {
                    return Ok(None);
                }
                let out = candle_nn::fused::silu_mul(&g, &u).map_err(|e| ce(e, id))?;
                self.fused.push(format!("candle_nn::fused::silu_mul at {id}"));
                Ok(Some(out))
            }
            "TtTensorSoftmax" => {
                let Some(x) = role(ops, "TotSingle") else { return Ok(None) };
                let Some((topk, "TtTensorTopK")) = self.computed_by(&x).as_ref().map(|(t, k)| (t.clone(), k.as_str())) else {
                    return Ok(None);
                };
                let dim = self.param_f64(ops, "SoftmaxDim")?.or(self.param_f64(ops, "ReductionDim")?).or_else(|| self.view.default_of("SoftmaxDim"));
                let inner = self.view.operands(&topk).to_vec();
                let Some(a) = role(&inner, "TotSingle") else { return Ok(None) };
                let a = self.operand(&a)?;
                if a.rank() != 2 || dim.is_some_and(|d| self.one_based_dim(2, d as i64, id).ok() != Some(1)) {
                    return Ok(None);
                }
                let along = self.param_f64(&inner, "AlongDim")?.or_else(|| self.view.default_of("AlongDim"));
                if along.is_some_and(|d| self.one_based_dim(2, d as i64, &topk).ok() != Some(1)) {
                    return Ok(None);
                }
                let k = self.setting_f64(&inner, "TopK", &topk)?;
                let largest = self.setting_f64(&inner, "TopKLargest", &topk)? != 0.0;
                let e = a.dims()[1];
                if !largest || k.fract() != 0.0 || k < 1.0 || k > 32.0 || k > e as f64 || !self.may_fuse(&[&a]) {
                    return Ok(None);
                }
                let (_, weights) = candle_nn::fused::topk_softmax(&a, k as usize).map_err(|e| ce(e, id))?;
                self.fused.push(format!("candle_nn::fused::topk_softmax at {id}"));
                Ok(Some(weights))
            }
            "TtTensorMean" => {
                let Some(x) = role(ops, "TotSingle") else { return Ok(None) };
                if self.param_f64(ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0 {
                    return Ok(None);
                }
                let Some(d) = self.param_f64(ops, "ReductionDim")? else { return Ok(None) };
                let Some((mul, kind)) = self.computed_by(&x) else { return Ok(None) };
                if kind != "TtTensorMul" {
                    return Ok(None);
                }
                let inner = self.view.operands(&mul).to_vec();
                let (Some(l), Some(r)) = (side(&inner, "Left"), side(&inner, "Right")) else { return Ok(None) };
                let (sigmoid, other) = match (self.computed_by(&l), self.computed_by(&r)) {
                    (_, Some((t, k))) if k == "TtTensorSigmoid" => (t, l),
                    (Some((t, k)), _) if k == "TtTensorSigmoid" => (t, r),
                    _ => return Ok(None),
                };
                let gate_ops = self.view.operands(&sigmoid).to_vec();
                let Some(g) = role(&gate_ops, "TotSingle") else { return Ok(None) };
                let (g, xn) = (self.operand(&g)?, self.operand(&other)?);
                if xn.rank() != 3 || g.shape() != xn.shape() || self.one_based_dim(3, d as i64, id).ok() != Some(1) || !self.may_fuse(&[&g, &xn]) {
                    return Ok(None);
                }
                let out = candle_nn::hyper_connection::hc_mix(&xn, &g).map_err(|e| ce(e, id))?;
                self.fused.push(format!("candle_nn::hyper_connection::hc_mix at {id}"));
                Ok(Some(out))
            }
            "TtScaledDotProductAttention" => {
                if role(ops, "TotMaskTensor").is_some() {
                    return Ok(None);
                }
                let (Some(q), Some(k), Some(v)) = (role(ops, "TotQueryTensor").or_else(|| role(ops, "TotSingle")), role(ops, "TotKeyTensor"), role(ops, "TotValueTensor")) else {
                    return Ok(None);
                };
                let (q, k, v) = (self.operand(&q)?, self.operand(&k)?, self.operand(&v)?);
                let rank = q.rank();
                if !(2..=4).contains(&rank) || k.rank() != rank || v.rank() != rank || !self.may_fuse(&[&q, &k, &v]) {
                    return Ok(None);
                }
                let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
                // the same leading axes, the same width of q and k, the same rows of k and v, and v as wide as q
                if qd[..rank - 2] != kd[..rank - 2] || kd[..rank - 2] != vd[..rank - 2] || qd[rank - 1] != kd[rank - 1]
                    || kd[rank - 2] != vd[rank - 2] || vd[rank - 1] != qd[rank - 1] {
                    return Ok(None);
                }
                let dk = qd[rank - 1];
                let scale = self.param_f64(ops, "AttentionScale")?.unwrap_or_else(|| 1.0 / (dk as f64).sqrt());
                // (B, H, S, D) to the (B, S, H, D) of the kernel, and its (B, H, S, D) back to the rank written
                let four = |t: &Tensor| -> candle_core::Result<Tensor> {
                    let t = match t.rank() {
                        2 => t.unsqueeze(0)?.unsqueeze(0)?,
                        3 => t.unsqueeze(0)?,
                        _ => t.clone(),
                    };
                    t.transpose(1, 2)?.contiguous()
                };
                let (q4, k4, v4) = (four(&q).map_err(|e| ce(e, id))?, four(&k).map_err(|e| ce(e, id))?, four(&v).map_err(|e| ce(e, id))?);
                let out = candle_nn::attention::flash_attn::<f32>(&q4, &k4, &v4, scale as f32, candle_nn::attention::AttnMask::None, None, None)
                    .and_then(|o| o.reshape(qd))
                    .map_err(|e| ce(e, id))?;
                self.fused.push(format!("candle_nn::attention::flash_attn at {id}"));
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }

    /// The gated delta rule of `gated_delta_net` (Language.md 8.4, 2-bis e): Candle's fused kernel where `may_fuse`,
    /// else its operations, token by token, which keep the derivative.
    #[inline(never)]
    fn delta_rule(&mut self, id: &str, ty: &str, ops: &[OperandRef]) -> Result<Tensor, MathError> {
        let roles = [
            "TotSingle",
            "TotKeyTensor",
            "TotValueTensor",
            "TotDeltaBeta",
            "TotDeltaAlpha",
            "TotDeltaTimeBias",
            "TotDecayRate",
            "TotGate",
            "TotKernel",
            "TotInitialState",
        ];
        let mut given: Vec<Option<Tensor>> = Vec::new();
        for r in roles {
            let found = ops.iter().find(|o| if r == "TotKernel" { o.role.starts_with(r) } else { o.role == r }).cloned();
            given.push(match found {
                Some(o) => Some(self.operand(&o)?),
                None if r == "TotInitialState" => None,
                None => return Err(MathError::at(text!("${operation}: the operand ${role} is missing", operation = ty, role = r), id)),
            });
        }
        let s0 = given.pop().flatten();
        let all: Vec<Tensor> = given.into_iter().flatten().collect();
        let [q, k, v, b, a, d, decay, z, w]: [Tensor; 9] =
            all.try_into().map_err(|_| MathError::at(text!("${operation}: the operand ${role} is missing", operation = ty, role = "TotSingle"), id))?;
        let silu = !ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "GdgSigmoid"));
        let state_out = ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "RoState"));
        let (t, hk, width) = match q.dims() {
            [t, h, d] => (*t, *h, *d),
            _ => (0, 0, 0),
        };
        let hv = v.dims().get(1).copied().unwrap_or(0);
        let fits = width > 0
            && hk > 0
            && hv % hk == 0
            && k.dims() == q.dims()
            && v.dims() == [t, hv, width]
            && z.dims() == v.dims()
            && b.dims() == [t, hv]
            && a.dims() == [t, hv]
            && d.dims() == [hv]
            && decay.dims() == [hv]
            && w.dims() == [width]
            && s0.as_ref().is_none_or(|s| s.dims() == [hv, width, width]);
        if !fits {
            let shapes: Vec<String> = [&q, &k, &v, &b, &a, &d, &decay, &z, &w].iter().map(|x| format!("{:?}", x.dims())).collect();
            return Err(MathError::coded(
                "E014",
                text!(
                    "`${operation}`: operands of shapes ${shapes} are not q, k ∈ ℝ^{T×H_k×D}, v, z ∈ ℝ^{T×H_v×D}, b, a ∈ ℝ^{T×H_v}, d, A ∈ ℝ^{H_v}, w ∈ ℝ^D and S₀ ∈ ℝ^{H_v×D×D}, H_v a multiple of H_k",
                    operation = ty,
                    shapes = shapes.join(", ")
                ),
                id,
            ));
        }
        let eps = self.setting_f64(ops, "GatedDeltaEps", id)?;
        let scale = self.param_f64(ops, "GatedDeltaScale")?.unwrap_or(1.0 / (width as f64).sqrt());
        if eps <= 0.0 || scale <= 0.0 {
            return Err(MathError::coded("E014", text!("`${operation}`: `eps` and `scale` are greater than 0", operation = ty), id));
        }
        let (device, dtype) = (self.device, self.dtype);
        let mut operands = vec![&q, &k, &v, &b, &a, &d, &decay, &z, &w];
        if let Some(s) = &s0 {
            operands.push(s);
        }
        // the CUDA kernel takes heads of 64 or 128
        let fused = self.may_fuse(&operands) && (!device.is_cuda() || matches!(width, 64 | 128));
        let result = (|| -> candle_core::Result<Tensor> {
            let state = match &s0 {
                Some(s) => s.clone(),
                None => Tensor::zeros((hv, width, width), dtype, device)?,
            };
            if fused {
                let qkv = Tensor::cat(&[q.reshape((t, hk * width))?, k.reshape((t, hk * width))?, v.reshape((t, hv * width))?], 1)?;
                let ba = Tensor::cat(&[&b, &a], 1)?;
                let cfg = candle_nn::gated_delta_net::GatedDeltaNetConfig {
                    k_heads: hk,
                    v_heads: hv,
                    head_dim: width,
                    eps: eps as f32,
                    scale: scale as f32,
                    gate_silu: silu,
                };
                let (out, after) = candle_nn::gated_delta_net::gated_delta_net(
                    &qkv,
                    &ba,
                    &z.reshape((t, hv * width))?,
                    &d,
                    &decay,
                    &w,
                    &state.contiguous()?,
                    cfg,
                )?;
                return if state_out { Ok(after) } else { out.reshape((t, hv, width)) };
            }
            // value head h reads key head h mod H_k
            let heads = Tensor::from_vec((0..hv).map(|h| (h % hk) as u32).collect::<Vec<_>>(), hv, device)?;
            let unit = |x: &Tensor| -> candle_core::Result<Tensor> { x.broadcast_div(&x.sqr()?.sum_keepdim(1)?.affine(1.0, eps)?.sqrt()?) };
            let mut st = state;
            let mut outs = Vec::with_capacity(t);
            for ti in 0..t {
                let qh = unit(&q.get(ti)?.index_select(&heads, 0)?)?;
                let kk = unit(&k.get(ti)?.index_select(&heads, 0)?)?;
                let beta = candle_nn::ops::sigmoid(&b.get(ti)?)?;
                // exp(softplus(a + d) · A), softplus as (x + |x|)/2 + ln(1 + e^{−|x|})
                let x = a.get(ti)?.add(&d)?;
                let m = x.abs()?;
                let softplus = x.add(&m)?.affine(0.5, 0.0)?.add(&m.neg()?.exp()?.affine(1.0, 1.0)?.log()?)?;
                let gamma = (softplus * &decay)?.exp()?;
                st = st.broadcast_mul(&gamma.reshape((hv, 1, 1))?)?;
                let ks = st.broadcast_mul(&kk.unsqueeze(2)?)?.sum(1)?;
                let delta = v.get(ti)?.sub(&ks)?.broadcast_mul(&beta.unsqueeze(1)?)?;
                st = st.add(&kk.unsqueeze(2)?.broadcast_mul(&delta.unsqueeze(1)?)?)?;
                let o = st.broadcast_mul(&qh.unsqueeze(2)?)?.sum(1)?.affine(scale, 0.0)?;
                let rms = o.sqr()?.mean_keepdim(1)?.affine(1.0, eps)?.sqrt()?;
                let zt = z.get(ti)?;
                let gate = if silu { zt.mul(&candle_nn::ops::sigmoid(&zt)?)? } else { candle_nn::ops::sigmoid(&zt)? };
                outs.push(o.broadcast_div(&rms)?.broadcast_mul(&w.unsqueeze(0)?)?.mul(&gate)?);
            }
            if state_out { Ok(st) } else { Tensor::stack(&outs, 0) }
        })()
        .map_err(|e| ce(e, id))?;
        if fused {
            self.fused.push(format!("candle_nn::gated_delta_net at {id}"));
        }
        Ok(result)
    }

    /// Apart from `transformation`, which recurs through the operands: its frame stays small.
    #[inline(never)]
    fn recurrent(&mut self, id: &str, ty: &str, ops: &[OperandRef]) -> Result<Tensor, MathError> {
        let single = Self::role_pred(ops, |r| r == "TotSingle");
        let need = |o: Option<OperandRef>, what: &str| -> Result<OperandRef, MathError> {
            o.ok_or_else(|| MathError::at(text!("Transformation ${id} (${ty}): missing ${what}", id, ty, what), id))
        };
        use candle_nn::rnn::{GRUState, LSTMState};
        use candle_nn::RNN;
        let lstm = ty == "TtLstm";
        let gates = if lstm { 4 } else { 3 };
        let find = |r: &str| {
            ops.iter()
                .find(|o| if matches!(r, "TotKernel" | "TotBias") { o.role.starts_with(r) } else { o.role == r })
                .cloned()
        };
        let x = self.operand(&need(single.clone(), "TotSingle")?)?;
        let w = self.operand(&need(find("TotKernel"), "TotKernel")?)?;
        let u = self.operand(&need(find("TotRecurrentKernel"), "TotRecurrentKernel")?)?;
        let mut given = Vec::new();
        for r in ["TotBias", "TotRecurrentBias", "TotInitialHidden", "TotInitialCell"] {
            given.push(match find(r) {
                Some(o) => Some(self.operand(&o)?),
                None => None,
            });
        }
        let mut given = given.into_iter();
        let (b, bu, h0, c0) = (given.next().flatten(), given.next().flatten(), given.next().flatten(), given.next().flatten());
        let cells = ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "RoCell"));
        let rank = x.rank();
        let h = if u.rank() == 2 { u.dims()[1] } else { 0 };
        let i = x.dims().last().copied().unwrap_or(0);
        let n = if rank == 3 { x.dims()[0] } else { 1 };
        let gh = gates * h;
        let state_fits = |s: &Option<Tensor>| s.as_ref().is_none_or(|t| t.dims() == [h] || (rank == 3 && t.dims() == [n, h]));
        if !(2..=3).contains(&rank)
            || h == 0
            || u.dims() != [gh, h]
            || w.dims() != [gh, i]
            || [&b, &bu].iter().any(|v| v.as_ref().is_some_and(|t| t.dims() != [gh]))
            || !state_fits(&h0)
            || !state_fits(&c0)
            || (!lstm && (cells || c0.is_some()))
        {
            return Err(MathError::coded(
                "E014",
                text!(
                    "`${operation}`: x of shape ${x}, W of shape ${w}, U of shape ${u}: not x ∈ ℝ^{L×I} or ℝ^{N×L×I}, W ∈ ℝ^{${gates}H×I}, U ∈ ℝ^{${gates}H×H}, the biases of ${gates}H elements and the states of H or N × H",
                    operation = ty,
                    x = format!("{:?}", x.dims()),
                    w = format!("{:?}", w.dims()),
                    u = format!("{:?}", u.dims()),
                    gates
                ),
                id,
            ));
        }
        let (device, dtype) = (self.device, self.dtype);
        (|| -> candle_core::Result<Tensor> {
            let zeros = |len: usize| Tensor::zeros(len, dtype, device);
            let start = |s: Option<Tensor>| -> candle_core::Result<Tensor> {
                match s {
                    Some(t) if t.rank() == 1 => t.unsqueeze(0)?.broadcast_as((n, h))?.contiguous(),
                    Some(t) => Ok(t),
                    None => Tensor::zeros((n, h), dtype, device),
                }
            };
            let mut weights = std::collections::HashMap::new();
            weights.insert("weight_ih_l0".to_string(), w);
            weights.insert("weight_hh_l0".to_string(), u);
            weights.insert("bias_ih_l0".to_string(), match b { Some(b) => b, None => zeros(gh)? });
            weights.insert("bias_hh_l0".to_string(), match bu { Some(b) => b, None => zeros(gh)? });
            let vb = candle_nn::VarBuilder::from_tensors(weights, dtype, device);
            let sequence = if rank == 2 { x.unsqueeze(0)? } else { x };
            let steps: Vec<Tensor> = if lstm {
                let net = candle_nn::lstm(i, h, candle_nn::LSTMConfig::default(), vb)?;
                let states = net.seq_init(&sequence, &LSTMState::new(start(h0)?, start(c0)?))?;
                states.into_iter().map(|s| if cells { s.c } else { s.h }).collect()
            } else {
                let net = candle_nn::gru(i, h, candle_nn::GRUConfig::default(), vb)?;
                let states = net.seq_init(&sequence, &GRUState { h: start(h0)? })?;
                states.into_iter().map(|s| s.h).collect()
            };
            let out = Tensor::stack(&steps, 1)?;
            if rank == 2 { out.squeeze(0) } else { Ok(out) }
        })()
        .map_err(|e| ce(e, id))
    }

    // M4: softmax((x + g) / τ) with the Gumbel draws g = −ln E of the reference executor, E exponential of
    // rate 1 by the seed and the stream; Candle's own gumbel_softmax gives only the argmax, from a generator
    // of its own (Language.md 8.4)
    #[inline(never)]
    fn gumbel_softmax(&mut self, id: &str, ty: &str, ops: &[OperandRef]) -> Result<Tensor, MathError> {
        let single = Self::role_pred(ops, |r| r == "TotSingle");
        let need = |o: Option<OperandRef>, what: &str| -> Result<OperandRef, MathError> {
            o.ok_or_else(|| MathError::at(text!("Transformation ${id} (${ty}): missing ${what}", id, ty, what), id))
        };
        let refused = |m: Text| MathError::coded("E014", m, id);
        let scalar = |t: &Tensor| -> Result<f64, MathError> {
            let host = from_candle(t, id)?;
            Ok(match host.data.as_slice() {
                [v] => *v,
                _ => f64::NAN,
            })
        };
        let x = self.operand(&need(single.clone(), "TotSingle")?)?;
        let seed = scalar(&self.operand(&need(ops.iter().find(|o| o.role == "TotSeed").cloned(), "TotSeed")?)?)?;
        let stream = match ops.iter().find(|o| o.role == "TotStream") {
            Some(o) => scalar(&self.operand(o)?)?,
            None => 0.0,
        };
        let tau = self.setting_f64(ops, "GumbelTemperature", id)?;
        let hard = self.setting_f64(ops, "GumbelHard", id)? != 0.0;
        if tau <= 0.0 || !tau.is_finite() {
            return Err(refused(text!("`${operation}`: `temperature = ${value}` is not greater than 0", operation = ty, value = tau)));
        }
        let flat = if x.rank() == 0 { x.reshape(1).map_err(|e| ce(e, id))? } else { x.clone() };
        let dim = match self.param_f64(ops, "SoftmaxDim")?.or_else(|| self.view.default_of("SoftmaxDim")) {
            Some(d) => self.one_based_dim(flat.rank(), d as i64, id)?,
            None => flat.rank() - 1,
        };
        let shape = flat.dims().to_vec();
        let drawn = crate::probability::random_draws("DkExponential", &[(Vec::new(), vec![1.0])], &shape, seed, stream)
            .map_err(refused)?;
        if let Some(other) = self.view.draws_from(seed as u64, stream as u64, id) {
            return Err(refused(text!(
                "the seed ${seed} with the stream ${stream} is also that of ${other}: the two would draw the same numbers, give each its `stream`",
                seed = seed as u64,
                stream = stream as u64,
                other
            )));
        }
        let g: Vec<f64> = drawn.values.iter().map(|e| -e.ln()).collect();
        if g.iter().any(|v| !v.is_finite()) {
            return Err(refused(text!("`${operation}`: a draw of the Gumbel distribution is not a number", operation = ty)));
        }
        let (device, dtype) = (self.device, self.dtype);
        let out = (|| -> candle_core::Result<Tensor> {
            let g = Tensor::from_vec(g, shape.as_slice(), device)?.to_dtype(dtype)?;
            let soft = candle_nn::ops::softmax(&flat.add(&g)?.affine(1.0 / tau, 0.0)?, dim)?;
            if !hard {
                return Ok(soft);
            }
            // one-hot at the largest soft value, the first on a tie, with the derivative of the soft value
            let top = soft.argmax_keepdim(dim)?;
            let positions = Tensor::arange(0u32, shape[dim] as u32, device)?;
            let mut along = vec![1usize; shape.len()];
            along[dim] = shape[dim];
            let one_hot = positions.reshape(along)?.broadcast_eq(&top.to_dtype(DType::U32)?)?.to_dtype(dtype)?;
            soft.sub(&soft.detach())?.add(&one_hot)
        })()
        .map_err(|e| ce(e, id))?;
        if x.rank() == 0 { out.reshape(()).map_err(|e| ce(e, id)) } else { Ok(out) }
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
        let _at = crate::candle_host::at(id, &ty);
        let ops = self.view.operands(id).to_vec();

        let left = Self::role_pred(&ops, |r| r.contains("Left"));
        let right = Self::role_pred(&ops, |r| r.contains("Right"));
        let single = Self::role_pred(&ops, |r| r == "TotSingle");
        let get_first = |r: &str| -> Option<OperandRef> { Self::role_pred(&ops, |role| role == r) };
        let need = |o: Option<OperandRef>, what: &str| -> Result<OperandRef, MathError> {
            o.ok_or_else(|| MathError::at(text!("Transformation ${id} (${ty}): missing ${what}", id, ty, what), id))
        };
        if let Some(t) = self.fused_composition(id, &ty, &ops)? {
            self.cache.insert(id.to_string(), t.clone());
            return Ok(t);
        }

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
                let approx = self.setting_f64(&ops, "GeluApproximate", id)?;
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
                let alpha = self.setting_f64(&ops, "EluAlpha", id)?;
                x.elu(alpha).map_err(|e| ce(e, id))
            }
            "TtTensorLeakyReLu" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let slope = self.setting_f64(&ops, "LeakyReluNegativeSlope", id)?;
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
            // a change of coordinates is its matrix, checked on the host: invertible, and the homogeneous form (Language.md 8.3)
            "TtLinearMap" | "TtHomogeneousMap" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let host = from_candle(&x, id)?;
                if ty == "TtHomogeneousMap" {
                    crate::frames::homogeneous_last_row(id, &host.shape, &host.data)?;
                }
                crate::frames::invertible(id, &host.shape, &host.data, ty == "TtHomogeneousMap")?;
                Ok(x)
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
                        let m = crate::candle_host::read(&scale).map_err(|e| ce(e, id))?[0];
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
            // SELU with the constants of the method in f64 (candle_nn::ops::selu takes them in f32)
            "TtTensorSelu" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                x.elu(SELU_ALPHA).and_then(|v| v.affine(SELU_SCALE, 0.0)).map_err(|e| ce(e, id))
            }
            "TtTensorHardSigmoid" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                candle_nn::ops::hard_sigmoid(&x).map_err(|e| ce(e, id))
            }
            // x tanh(ln(1 + eˣ)) from e = e^{−|x|} ≤ 1, which never leaves the range (candle_nn::ops::mish takes eˣ):
            // tanh(ln(1 + n)) = n(n + 2) / (n(n + 2) + 2), n = e for x < 0 and 1/e for x ≥ 0
            "TtTensorMish" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                (|| -> candle_core::Result<Tensor> {
                    let e = x.abs()?.neg()?.exp()?;
                    let low = {
                        let q = e.mul(&e.affine(1.0, 2.0)?)?;
                        q.div(&q.affine(1.0, 2.0)?)?
                    };
                    let high = {
                        let top = e.affine(2.0, 1.0)?;
                        top.div(&top.add(&e.sqr()?.affine(2.0, 0.0)?)?)?
                    };
                    let t = x.ge(0f64)?.where_cond(&high, &low)?;
                    x.mul(&t)
                })()
                .map_err(|e| ce(e, id))
            }
            "TtTensorPRelu" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let a = self.operand(&need(Self::role_pred(&ops, |r| r.starts_with("TotKernel")), "TotKernel")?)?;
                let axis = usize::from(x.rank() > 1);
                let channels = x.dims().get(axis).copied().unwrap_or(1);
                if a.rank() > 1 || a.elem_count() != 1 && a.elem_count() != channels {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id}: the weight of PReLU has shape ${shape}: one slope, or one for each of the ${count} channels", id, shape = format!("{:?}", a.dims()), count = channels),
                        id,
                    ));
                }
                let mut along = vec![1usize; x.rank()];
                if a.elem_count() > 1 {
                    along[axis] = channels;
                }
                (|| -> candle_core::Result<Tensor> {
                    let a = a.reshape(along.as_slice())?;
                    let zero = x.zeros_like()?;
                    x.maximum(&zero)?.add(&x.minimum(&zero)?.broadcast_mul(&a)?)
                })()
                .map_err(|e| ce(e, id))
            }
            "TtTensorSwiGlu" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                match x.dims().last() {
                    Some(n) if n % 2 == 0 => candle_nn::ops::swiglu(&x).map_err(|e| ce(e, id)),
                    _ => Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id}: swiglu cuts the last axis of shape ${shape} in two halves", id, shape = format!("{:?}", x.dims())),
                        id,
                    )),
                }
            }
            // m + ln Σ e^{x − m}, m the largest held as a number, 0 where it is not finite: −∞ of all −∞, +∞ of a +∞
            "TtTensorLogSumExp" => {
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let keep = self.param_f64(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                let axis = self.param_f64(&ops, "ReductionDim")?.map(|d| self.one_based_dim(a.rank(), d as i64, id)).transpose()?;
                (|| -> candle_core::Result<Tensor> {
                    let (x, dim) = match axis {
                        Some(d) => (a.clone(), d),
                        None => (a.flatten_all()?, 0),
                    };
                    let m = x.max_keepdim(dim)?.detach();
                    let m = m.abs()?.lt(f64::INFINITY)?.where_cond(&m, &m.zeros_like()?)?;
                    let out = x.broadcast_sub(&m)?.exp()?.sum_keepdim(dim)?.log()?.add(&m)?;
                    match (axis, keep) {
                        (Some(_), true) => Ok(out),
                        (Some(d), false) => out.squeeze(d),
                        (None, true) => out.reshape(vec![1; a.rank()]),
                        (None, false) => out.reshape(()),
                    }
                })()
                .map_err(|e| ce(e, id))
            }
            // the positions, 1-based, of a stable order on the host (candle_host::ranked_positions): constant
            "TtTensorArgSort" => {
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let scalar = a.rank() == 0;
                let x = if scalar { a.reshape(1).map_err(|e| ce(e, id))? } else { a };
                let d_raw = self.param_f64(&ops, "AlongDim")?.or_else(|| self.view.default_of("AlongDim"))
                    .unwrap_or((x.rank().saturating_sub(1)) as f64);
                let dim = self.one_based_dim(x.rank(), d_raw as i64, id)?;
                let desc = self.setting_f64(&ops, "SortDescending", id)? != 0.0;
                let last = x.rank() - 1;
                (|| -> candle_core::Result<Tensor> {
                    let moved = x.transpose(dim, last)?.contiguous()?;
                    let size = moved.dims()[last];
                    let order = crate::candle_host::ranked_positions(&moved, size, desc)?;
                    let out = order.to_dtype(x.dtype())?.affine(1.0, 1.0)?.transpose(dim, last)?.contiguous()?;
                    if scalar { out.reshape(()) } else { Ok(out) }
                })()
                .map_err(|e| ce(e, id))
            }
            // the windows of n elements, one every s: one index_select of their places along the axis (the derivative
            // follows the copies), the axis cut into (windows, n) and n moved last, as Tensor::unfold of torch
            "TtTensorWindows" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let d = self.setting_f64(&ops, "WindowsDim", id)?;
                let axis = self.one_based_dim(x.rank(), d as i64, id)?;
                let (length, step) = (self.setting_f64(&ops, "WindowsLength", id)?, self.setting_f64(&ops, "WindowsStep", id)?);
                let size = x.dims()[axis];
                if length < 1.0 || step < 1.0 || length > size as f64 || length.fract() != 0.0 || step.fract() != 0.0 {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id}: windows of ${length} elements, one every ${step}, along an axis of length ${size}", id, length, step, size),
                        id,
                    ));
                }
                let (n, s) = (length as usize, step as usize);
                let count = (size - n) / s + 1;
                let places: Vec<u32> = (0..count).flat_map(|c| (0..n).map(move |l| (c * s + l) as u32)).collect();
                (|| -> candle_core::Result<Tensor> {
                    let index = Tensor::from_vec(places, count * n, self.device)?;
                    let picked = x.contiguous()?.index_select(&index, axis)?;
                    let mut cut = x.dims().to_vec();
                    cut[axis] = count;
                    cut.insert(axis + 1, n);
                    let shaped = picked.reshape(cut.as_slice())?;
                    let mut order: Vec<usize> = (0..shaped.rank()).filter(|&k| k != axis + 1).collect();
                    order.push(axis + 1);
                    shaped.permute(order)?.contiguous()
                })()
                .map_err(|e| ce(e, id))
            }
            "TtTensorStack" => {
                let items = ops.iter().filter(|o| o.role == "TotSingle").cloned().collect::<Vec<_>>();
                let tensors: Vec<Tensor> = items.iter().map(|o| self.operand(o)).collect::<Result<_, _>>()?;
                let Some(first) = tensors.first() else {
                    return Err(MathError::coded("E014", text!("Transformation ${id} (TtTensorStack): no operands", id), id));
                };
                if let Some(t) = tensors.iter().find(|t| t.dims() != first.dims()) {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id}: stack of shapes ${a} and ${b}: the operands have one shape", id, a = format!("{:?}", first.dims()), b = format!("{:?}", t.dims())),
                        id,
                    ));
                }
                let d = self.setting_f64(&ops, "StackDim", id)?;
                let dim = self.one_based_dim(first.rank() + 1, d as i64, id)?;
                Tensor::stack(&tensors, dim).map_err(|e| ce(e, id))
            }
            "TtTensorRoll" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let shifts = self.params_f64(&ops, "RollShift")?;
                let dims = self.params_f64(&ops, "RollDim")?;
                if dims.is_empty() && shifts.len() != 1 || !dims.is_empty() && dims.len() != shifts.len() {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id}: roll takes one shift for each axis: ${shifts} shifts and ${dims} axes", id, shifts = shifts.len(), dims = dims.len()),
                        id,
                    ));
                }
                if dims.is_empty() {
                    return x
                        .flatten_all()
                        .and_then(|f| {
                            let n = f.elem_count().max(1) as i64;
                            f.roll((shifts[0] as i64).rem_euclid(n) as i32, 0)
                        })
                        .and_then(|r| r.reshape(x.dims()))
                        .map_err(|e| ce(e, id));
                }
                let mut cur = x;
                for (d, s) in dims.iter().zip(&shifts) {
                    let axis = self.one_based_dim(cur.rank(), *d as i64, id)?;
                    let n = cur.dims()[axis].max(1) as i64;
                    cur = cur.roll((*s as i64).rem_euclid(n) as i32, axis).map_err(|e| ce(e, id))?;
                }
                Ok(cur)
            }
            // a constant of the classes (candle_nn::encoding::one_hot): the positions checked on the host as the
            // reference executor does, from 1 or, in 𝔹, from 0
            "TtTensorOneHot" => {
                let y_ref = need(single.clone(), "TotSingle")?;
                let first = if self.view.is_boolean(&y_ref.operand) { 0.0 } else { 1.0 };
                let y = self.operand(&y_ref)?;
                let classes = self.setting_f64(&ops, "OneHotClasses", id)?;
                if classes.fract() != 0.0 || classes < 1.0 {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: one_hot of ${classes} classes: a whole number from 1", id, classes), id));
                }
                let host = from_candle(&y, id)?;
                let mut at = Vec::with_capacity(host.data.len());
                for k in &host.data {
                    if k.fract() != 0.0 || *k < first || *k >= first + classes {
                        return Err(MathError::coded(
                            "E019",
                            text!(
                                "Transformation ${id} (TtTensorOneHot): ${bad} is not a class, from ${first} to ${last}",
                                id,
                                bad = k.to_string(),
                                first = first,
                                last = first + classes - 1.0
                            ),
                            id,
                        ));
                    }
                    at.push((k - first) as i64);
                }
                (|| -> candle_core::Result<Tensor> {
                    let indices = Tensor::from_vec(at, y.dims(), self.device)?;
                    candle_nn::encoding::one_hot(indices, classes as usize, 1f64, 0f64)?.to_dtype(self.dtype)
                })()
                .map_err(|e| ce(e, id))
            }
            "TtTensorFull" => {
                let c = self.operand(&need(single.clone(), "TotSingle")?)?;
                let to: Vec<usize> = self.params_f64(&ops, "FullShape")?.iter().map(|n| n.max(0.0) as usize).collect();
                if c.elem_count() != 1 {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: full fills with one number, not ${count}", id, count = c.elem_count()), id));
                }
                // a number known in the model is Candle's `full`; one that is computed keeps its derivative
                (|| -> candle_core::Result<Tensor> {
                    if c.track_op() {
                        c.reshape(())?.broadcast_as(to.as_slice())?.contiguous()
                    } else {
                        let v = crate::candle_host::read(&c)?[0];
                        match v {
                            0.0 => Tensor::zeros(to.as_slice(), self.dtype, self.device),
                            1.0 => Tensor::ones(to.as_slice(), self.dtype, self.device),
                            _ => Tensor::full(v, to.as_slice(), self.device)?.to_dtype(self.dtype),
                        }
                    }
                })()
                .map_err(|e| ce(e, id))
            }
            "TtTensorArange" => {
                let start = self.setting_f64(&ops, "ArangeStart", id)?;
                let end = self.setting_f64(&ops, "ArangeEnd", id)?;
                let step = self.setting_f64(&ops, "ArangeStep", id)?;
                let count = ((end - start) / step).ceil();
                if step == 0.0 || !count.is_finite() || count < 1.0 {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id}: arange from ${start} to ${end} with step ${step} has no number", id, start, end, step),
                        id,
                    ));
                }
                // the k-th element is start + k step, as torch computes it: from the whole numbers 0, 1, …
                (|| -> candle_core::Result<Tensor> {
                    Tensor::arange(0i64, count as i64, self.device)?.to_dtype(DType::F64)?.affine(step, start)?.to_dtype(self.dtype)
                })()
                .map_err(|e| ce(e, id))
            }
            "TtTensorMeshgrid" => {
                let items = ops.iter().filter(|o| o.role == "TotSingle").cloned().collect::<Vec<_>>();
                let vectors: Vec<Tensor> = items.iter().map(|o| self.operand(o)).collect::<Result<_, _>>()?;
                let output = self.setting_f64(&ops, "MeshgridOutput", id)? as usize;
                let xy = ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "MgiXy"));
                if let Some(v) = vectors.iter().find(|v| v.rank() != 1) {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: meshgrid takes vectors, not shape ${shape}", id, shape = format!("{:?}", v.dims())), id));
                }
                if output >= vectors.len() {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id}: meshgrid of ${count} vectors has no grid ${output}", id, count = vectors.len(), output = output + 1),
                        id,
                    ));
                }
                // the grids of "ij"; "xy" swaps their first two axes, as numpy and torch (Candle's reverses them all)
                (|| -> candle_core::Result<Tensor> {
                    let grid = match vectors.len() {
                        1 => vectors[0].clone(),
                        _ => Tensor::meshgrid(&vectors, false)?.swap_remove(output),
                    };
                    if xy && vectors.len() >= 2 { grid.transpose(0, 1)?.contiguous() } else { Ok(grid) }
                })()
                .map_err(|e| ce(e, id))
            }
            "TtTensorToDtype" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let dtype = ops
                    .iter()
                    .find_map(|o| match &o.operand {
                        Operand::Enum(e) if o.role == "TotEnumValue" && e.starts_with("Tdt") => Some(e.clone()),
                        _ => None,
                    })
                    .ok_or_else(|| MathError::coded("E010", text!("Transformation ${id}: to_dtype without its type", id), id))?;
                let floating = |t: DType| -> candle_core::Result<Tensor> {
                    // F16 and BF16 from the value already rounded to F32, as torch
                    let x32 = x.to_dtype(DType::F64)?.to_dtype(DType::F32)?;
                    let typed = if t == DType::F32 { x32 } else { x32.to_dtype(t)? };
                    typed.to_dtype(self.dtype)
                };
                let whole = |t: DType| -> Result<Tensor, MathError> {
                    let host = from_candle(&x, id)?;
                    if let Some(bad) = host.data.iter().find(|v| crate::eval::to_dtype(**v, &dtype).is_none()) {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id}: ${value} is not a value of ${dtype}", id, value = bad.to_string(), dtype = dtype.trim_start_matches("Tdt")),
                            id,
                        ));
                    }
                    // toward zero, a value of the type: its derivative is 0
                    x.detach().to_dtype(DType::F64).and_then(|v| v.to_dtype(t)).and_then(|v| v.to_dtype(self.dtype)).map_err(|e| ce(e, id))
                };
                match dtype.as_str() {
                    "TdtF64" => Ok(x),
                    "TdtF32" => floating(DType::F32).map_err(|e| ce(e, id)),
                    "TdtF16" => floating(DType::F16).map_err(|e| ce(e, id)),
                    "TdtBF16" => floating(DType::BF16).map_err(|e| ce(e, id)),
                    "TdtI64" => whole(DType::I64),
                    "TdtI32" => whole(DType::I32),
                    "TdtU32" => whole(DType::U32),
                    "TdtU8" => whole(DType::U8),
                    other => Err(MathError::coded("E014", text!("Transformation ${id}: ${dtype} is not an element type", id, dtype = other), id)),
                }
            }
            "TtRandom" => {
                let scalar = |t: &Tensor| -> Result<f64, MathError> {
                    let host = from_candle(t, id)?;
                    Ok(match host.data.as_slice() {
                        [v] => *v,
                        _ => f64::NAN,
                    })
                };
                let seed = scalar(&self.operand(&need(single.clone(), "TotSingle")?)?)?;
                let stream = match ops.iter().find(|o| o.role == "TotStream") {
                    Some(o) => scalar(&self.operand(o)?)?,
                    None => 0.0,
                };
                let kind = ops
                    .iter()
                    .find_map(|o| match &o.operand {
                        Operand::Enum(k) if o.role == "TotEnumValue" => Some(k.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                let mut parameters = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotDistributionParameter") {
                    parameters.push(self.operand(o)?);
                }
                let host = parameters
                    .iter()
                    .map(|p| from_candle(p, id).map(|h| (h.shape, h.data)))
                    .collect::<Result<Vec<_>, _>>()?;
                let shape: Vec<usize> = self.params_f64(&ops, "RandomShape")?.iter().map(|n| n.max(0.0) as usize).collect();
                let refused = |m: Text| MathError::coded("E014", m, id);
                let drawn = crate::probability::random_draws(&kind, &host, &shape, seed, stream).map_err(refused)?;
                if let Some(other) = self.view.draws_from(seed as u64, stream as u64, id) {
                    return Err(refused(text!(
                        "the seed ${seed} with the stream ${stream} is also that of ${other}: the two would draw the same numbers, give each its `stream`",
                        seed = seed as u64,
                        stream = stream as u64,
                        other
                    )));
                }
                let to = drawn.shape.clone();
                let mut out = Tensor::from_vec(drawn.values, to.as_slice(), self.device)
                    .and_then(|t| t.to_dtype(self.dtype))
                    .map_err(|e| ce(e, id))?;
                // the draws stay the same; a parameter that is computed gives them its derivative: p − p detached is 0
                for (p, partial) in parameters.iter().zip(drawn.partials) {
                    if !p.track_op() {
                        continue;
                    }
                    let partial = partial.map_err(refused)?;
                    out = (|| -> candle_core::Result<Tensor> {
                        let spread = p.broadcast_as(to.as_slice())?;
                        let slope = Tensor::from_vec(partial, to.as_slice(), self.device)?.to_dtype(self.dtype)?;
                        out.add(&spread.sub(&spread.detach())?.mul(&slope)?)
                    })()
                    .map_err(|e| ce(e, id))?;
                }
                Ok(out)
            }
            "TtLstm" | "TtGru" => self.recurrent(id, &ty, &ops),
            "TtGatedDeltaNet" => self.delta_rule(id, &ty, &ops),
            "TtGumbelSoftmax" => self.gumbel_softmax(id, &ty, &ops),
            "TtTensorSort" => {
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let scalar = a.rank() == 0;
                let x = if scalar { a.reshape(1).map_err(|e| ce(e, id))? } else { a };
                let d_raw = self
                    .param_f64(&ops, "AlongDim")?
                    .or_else(|| self.view.default_of("AlongDim"))
                    .unwrap_or((x.rank().saturating_sub(1)) as f64);
                let dim = self.one_based_dim(x.rank(), d_raw as i64, id)?;
                let desc = self.setting_f64(&ops, "SortDescending", id)?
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
            // the elementary functions that Candle lacks: from its operations, or a host step (candle_host.rs)
            "TtTensorTan" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                x.sin().and_then(|s| s.div(&x.cos()?)).map_err(|e| ce(e, id))
            }
            "TtTensorSinh" | "TtTensorCosh" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let (p, n) = (x.exp().map_err(|e| ce(e, id))?, x.neg().and_then(|v| v.exp()).map_err(|e| ce(e, id))?);
                if ty == "TtTensorSinh" { p.sub(&n) } else { p.add(&n) }.and_then(|v| v.affine(0.5, 0.0)).map_err(|e| ce(e, id))
            }
            "TtTensorAsin" | "TtTensorAcos" | "TtTensorAtan" | "TtTensorAsinh" | "TtTensorAcosh" | "TtTensorAtanh"
            | "TtTensorExpm1" | "TtTensorLog1p" => {
                use crate::candle_host::Elementary as F;
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let f = match ty.as_str() {
                    "TtTensorAsin" => F::Asin,
                    "TtTensorAcos" => F::Acos,
                    "TtTensorAtan" => F::Atan,
                    "TtTensorAsinh" => F::Asinh,
                    "TtTensorAcosh" => F::Acosh,
                    "TtTensorAtanh" => F::Atanh,
                    "TtTensorExpm1" => F::Expm1,
                    _ => F::Log1p,
                };
                crate::candle_host::on_host1(&x, f).map_err(|e| ce(e, id))
            }
            "TtTensorLog2" | "TtTensorLog10" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let base = if ty == "TtTensorLog2" { std::f64::consts::LN_2 } else { std::f64::consts::LN_10 };
                x.log().and_then(|v| v.affine(base.recip(), 0.0)).map_err(|e| ce(e, id))
            }
            "TtTensorRsqrt" => self.operand(&need(single.clone(), "TotSingle")?)?.sqrt().and_then(|v| v.recip()).map_err(|e| ce(e, id)),
            "TtTensorTrunc" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                x.ge(&x.zeros_like().map_err(|e| ce(e, id))?)
                    .and_then(|up| up.where_cond(&x.floor()?, &x.ceil()?))
                    .map_err(|e| ce(e, id))
            }
            "TtTensorHardTanh" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let lo = self.param_f64(&ops, "HardTanhLower")?.or_else(|| self.view.default_of("HardTanhLower")).unwrap_or(f64::NEG_INFINITY);
                let hi = self.param_f64(&ops, "HardTanhUpper")?.or_else(|| self.view.default_of("HardTanhUpper")).unwrap_or(f64::INFINITY);
                let lb = scalar_tensor(lo, self.device, self.dtype, id)?;
                let hb = scalar_tensor(hi, self.device, self.dtype, id)?;
                x.broadcast_maximum(&lb).and_then(|v| v.broadcast_minimum(&hb)).map_err(|e| ce(e, id))
            }
            "TtTensorAtan2" | "TtTensorFmod" | "TtTensorRemainder" => {
                let (a, b) = self.broadcast_pair(&need(left.clone(), "TotLeft")?, &need(right.clone(), "TotRight")?, id)?;
                if ty == "TtTensorAtan2" {
                    crate::candle_host::on_host2(&a, &b, crate::candle_host::Atan2).map_err(|e| ce(e, id))
                } else {
                    // a − b q, q the whole quotient of fmod (toward 0) or of the remainder (toward −∞), exact and
                    // without a derivative: ∂/∂a = 1, ∂/∂b = −q
                    let floored = ty == "TtTensorRemainder";
                    let q = crate::candle_host::host_zip(&a, &b, |a, b| {
                        let mut r = a % b;
                        if floored && r != 0.0 && (r < 0.0) != (b < 0.0) {
                            r += b;
                        }
                        ((a - r) / b).round()
                    })
                    .map_err(|e| ce(e, id))?;
                    a.sub(&b.mul(&q).map_err(|e| ce(e, id))?).map_err(|e| ce(e, id))
                }
            }
            // the boolean semiring (Language.md 8.19): the product of the numbers 0 and 1 compared with 0
            "TtRelationProduct" => {
                let a = self.operand(&need(left.clone(), "TotLeft")?)?;
                let b = self.operand(&need(right.clone(), "TotRight")?)?;
                let dtype = self.dtype;
                let truth = |t: &Tensor| t.ne(&t.zeros_like()?)?.to_dtype(dtype);
                let (a, b) = (truth(&a).map_err(|e| ce(e, id))?, truth(&b).map_err(|e| ce(e, id))?);
                let counts = match (a.rank(), b.rank()) {
                    (2, 1) => b.unsqueeze(1).and_then(|b2| a.matmul(&b2)).and_then(|r| r.squeeze(1)),
                    (1, 2) => a.unsqueeze(0).and_then(|a2| a2.matmul(&b)).and_then(|r| r.squeeze(0)),
                    (2, 2) => a.matmul(&b),
                    (ra, rb) => {
                        return Err(MathError::coded(
                            "E013",
                            text!(
                                "Transformation ${id} (${operation}): the product of relations takes a vector and a matrix or two matrices, not ranks ${left} and ${right}",
                                id,
                                operation = ty,
                                left = ra,
                                right = rb
                            ),
                            id,
                        ));
                    }
                };
                counts.and_then(|c| truth(&c)).map_err(|e| ce(e, id))
            }
            // R⁺ by squaring: after k steps C holds the paths of 1 to 2ᵏ steps, so ⌈log₂ n⌉ steps reach every path
            "TtRelationClosure" | "TtRelationReflexiveClosure" => {
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let dtype = self.dtype;
                let truth = |t: &Tensor| t.ne(&t.zeros_like()?)?.to_dtype(dtype);
                let n = match a.dims() {
                    [r, c] if r == c => *r,
                    d => {
                        return Err(MathError::coded(
                            "E013",
                            text!(
                                "Transformation ${id} (${operation}): a closure takes a square relation, not shape ${shape}",
                                id,
                                operation = ty,
                                shape = format!("{d:?}")
                            ),
                            id,
                        ));
                    }
                };
                let mut c = truth(&a).map_err(|e| ce(e, id))?;
                let steps = if n <= 1 { 0 } else { usize::BITS - (n - 1).leading_zeros() };
                for _ in 0..steps {
                    c = c.matmul(&c).and_then(|cc| c.add(&cc)).and_then(|t| truth(&t)).map_err(|e| ce(e, id))?;
                }
                if ty == "TtRelationReflexiveClosure" {
                    let eye = Tensor::eye(n, self.dtype, self.device).map_err(|e| ce(e, id))?;
                    c = c.maximum(&eye).map_err(|e| ce(e, id))?;
                }
                Ok(c)
            }
            "TtTensorLogicalAnd" | "TtTensorLogicalOr" | "TtTensorLogicalXor" => {
                let (a, b) = self.broadcast_pair(&need(left.clone(), "TotLeft")?, &need(right.clone(), "TotRight")?, id)?;
                let truth = |t: &Tensor| t.ne(&t.zeros_like()?)?.to_dtype(self.dtype);
                let (x, y) = (truth(&a).map_err(|e| ce(e, id))?, truth(&b).map_err(|e| ce(e, id))?);
                match ty.as_str() {
                    "TtTensorLogicalAnd" => x.mul(&y),
                    "TtTensorLogicalOr" => x.maximum(&y),
                    _ => x.ne(&y).and_then(|t| t.to_dtype(self.dtype)),
                }
                .map_err(|e| ce(e, id))
            }
            "TtTensorLogicalNot" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                x.eq(&x.zeros_like().map_err(|e| ce(e, id))?).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorIndicator" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                x.ne(&x.zeros_like().map_err(|e| ce(e, id))?).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorIsNan" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                x.ne(&x).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorIsInf" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let inf = scalar_tensor(f64::INFINITY, self.device, self.dtype, id)?;
                x.abs().and_then(|a| a.broadcast_eq(&inf)).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))
            }
            "TtTensorBitwiseAnd" | "TtTensorBitwiseOr" | "TtTensorBitwiseXor" => {
                let l = need(left.clone(), "TotLeft")?;
                let on_booleans = self.view.is_boolean(&l.operand);
                let (a, b) = self.broadcast_pair(&l, &need(right.clone(), "TotRight")?, id)?;
                let op = ty.clone();
                if on_booleans {
                    // of booleans, the logical operation
                    crate::candle_host::host_zip(&a, &b, move |x, y| {
                        let (x, y) = (x != 0.0, y != 0.0);
                        f64::from(u8::from(match op.as_str() { "TtTensorBitwiseAnd" => x && y, "TtTensorBitwiseOr" => x || y, _ => x != y }))
                    })
                    .map_err(|e| ce(e, id))
                } else {
                    self.whole_numbers(&a, id)?;
                    self.whole_numbers(&b, id)?;
                    crate::candle_host::host_zip(&a, &b, move |x, y| {
                        let (x, y) = (x as i64, y as i64);
                        (match op.as_str() { "TtTensorBitwiseAnd" => x & y, "TtTensorBitwiseOr" => x | y, _ => x ^ y }) as f64
                    })
                    .map_err(|e| ce(e, id))
                }
            }
            "TtTensorBitwiseNot" => {
                let o = need(single.clone(), "TotSingle")?;
                let on_booleans = self.view.is_boolean(&o.operand);
                let x = self.operand(&o)?;
                if on_booleans {
                    crate::candle_host::host_map(&x, |v| f64::from(u8::from(v == 0.0))).map_err(|e| ce(e, id))
                } else {
                    self.whole_numbers(&x, id)?;
                    crate::candle_host::host_map(&x, |v| !(v as i64) as f64).map_err(|e| ce(e, id))
                }
            }
            "TtTensorProd" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let keep = self.param_f64(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                let dim = self.param_f64(&ops, "ReductionDim")?.map(|d| self.one_based_dim(x.rank(), d as i64, id)).transpose()?;
                let kept = crate::candle_host::on_host1(&x, crate::candle_host::Product { dim }).map_err(|e| ce(e, id))?;
                match (dim, keep) {
                    (_, true) => Ok(kept),
                    (Some(d), false) => kept.squeeze(d).map_err(|e| ce(e, id)),
                    (None, false) => kept.reshape(()).map_err(|e| ce(e, id)),
                }
            }
            "TtTensorAny" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let keep = self.param_f64(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                let truth = x.ne(&x.zeros_like().map_err(|e| ce(e, id))?).and_then(|t| t.to_dtype(self.dtype)).map_err(|e| ce(e, id))?;
                match self.param_f64(&ops, "ReductionDim")? {
                    Some(d) => {
                        let dim = self.one_based_dim(x.rank(), d as i64, id)?;
                        // A count of the true entries capped at 1, not a max: over an empty axis it is 0, false, where Candle's max refuses.
                        if keep { truth.sum_keepdim(dim) } else { truth.sum(dim) }.and_then(|c| c.clamp(0.0, 1.0)).map_err(|e| ce(e, id))
                    }
                    None if keep => truth.sum_all().and_then(|c| c.clamp(0.0, 1.0)).and_then(|v| v.reshape(vec![1; x.rank()])).map_err(|e| ce(e, id)),
                    None => truth.sum_all().and_then(|c| c.clamp(0.0, 1.0)).map_err(|e| ce(e, id)),
                }
            }
            "TtTensorTopK" => {
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let scalar = a.rank() == 0;
                let x = if scalar { a.reshape(1).map_err(|e| ce(e, id))? } else { a };
                let d_raw = self.param_f64(&ops, "AlongDim")?.or_else(|| self.view.default_of("AlongDim"))
                    .unwrap_or((x.rank().saturating_sub(1)) as f64);
                let dim = self.one_based_dim(x.rank(), d_raw as i64, id)?;
                let size = x.dims()[dim];
                let k = self.setting_f64(&ops, "TopK", id)?;
                if k.fract() != 0.0 || k < 1.0 || k > size as f64 {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: k ${k} is not a number of elements from 1 to ${count}", id, k, count = size), id));
                }
                let largest = self.setting_f64(&ops, "TopKLargest", id)? != 0.0;
                let last = x.rank() - 1;
                let moved = x.transpose(dim, last).and_then(|t| t.contiguous()).map_err(|e| ce(e, id))?;
                // the positions in order, then the values gathered by them: the derivative goes to the elements picked
                let order = crate::candle_host::ranked_positions(&moved, k as usize, largest).map_err(|e| ce(e, id))?;
                let picked = moved.gather(&order, last).map_err(|e| ce(e, id))?;
                picked.transpose(dim, last).and_then(|t| t.contiguous()).map_err(|e| ce(e, id))
            }
            "TtTensorNonzero" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                crate::candle_host::nonzero(&x).map_err(|e| ce(e, id))
            }
            // what moves elements and Candle has no kernel for: a map of copies built on the host, one index_select
            // on the device (candle_host::copied), the derivative along the copies
            "TtTensorReflectionPad" | "TtTensorCircularPad" => {
                use crate::candle_host::{copied, unravel};
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let widths = self.params_f64(&ops, "PadWidth")?;
                let from = x.dims().to_vec();
                let rank = from.len();
                let wrong = || MathError::coded("E014", text!("Transformation ${id} (${ty}): PadWidth ${widths} does not fit an operand of shape ${shape}", id, ty, widths = format!("{widths:?}"), shape = format!("{from:?}")), id);
                if widths.is_empty() || widths.len() % 2 == 1 || widths.len() / 2 > rank || widths.iter().any(|w| w.fract() != 0.0) {
                    return Err(wrong());
                }
                let mut pads = vec![(0i64, 0i64); rank];
                for (k, pair) in widths.chunks(2).enumerate() {
                    pads[rank - 1 - k] = (pair[0] as i64, pair[1] as i64);
                }
                let reflect = ty == "TtTensorReflectionPad";
                let mut to = Vec::with_capacity(rank);
                for (n, (l, r)) in from.iter().map(|n| *n as i64).zip(&pads) {
                    let fits = if reflect { *l >= 0 && *r >= 0 && *l < n && *r < n } else { *l >= 0 && *r >= 0 && *l <= n && *r <= n };
                    if !fits {
                        return Err(wrong());
                    }
                    to.push((n + l + r) as usize);
                }
                let count: usize = to.iter().product();
                let map: Vec<Option<usize>> = (0..count).map(|k| {
                    let out = unravel(k, &to);
                    let at: Vec<usize> = out.iter().zip(&from).zip(&pads).map(|((i, n), (l, _))| {
                        let (i, n) = (*i as i64 - l, *n as i64);
                        (if (0..n).contains(&i) { i } else if reflect && i < 0 { -i } else if reflect { 2 * (n - 1) - i } else { i.rem_euclid(n) }) as usize
                    }).collect();
                    Some(crate::candle_host::ravel(&at, &from))
                }).collect();
                copied(&[&x], &map, 0.0, &to).map_err(|e| ce(e, id))
            }
            "TtTensorIndexFill" | "TtTensorIndexCopy" => {
                use crate::candle_host::{copied, ravel, unravel};
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let dims = x.dims().to_vec();
                let index = self.operand(&need(get_first("TotIndex"), "TotIndex")?)?;
                let d = self.param_f64(&ops, "IndexDim")?.ok_or_else(|| MathError::coded("E014", text!("Transformation ${id}: missing ${def}", id, def = "IndexDim"), id))?;
                let axis = self.one_based_dim(x.rank(), d as i64, id)?;
                let pos = self.host_positions(&index, dims[axis], id)?;
                let n: usize = dims.iter().product();
                let mut map: Vec<Option<usize>> = (0..n).map(Some).collect();
                if ty == "TtTensorIndexFill" {
                    let c = self.param_f64(&ops, "IndexFillValue")?.unwrap_or(0.0);
                    for (k, m) in map.iter_mut().enumerate() {
                        if pos.contains(&unravel(k, &dims)[axis]) {
                            *m = None;
                        }
                    }
                    copied(&[&x], &map, c, &dims).map_err(|e| ce(e, id))
                } else {
                    let src = self.operand(&need(get_first("TotSource"), "TotSource")?)?;
                    let mut want = dims.clone();
                    want[axis] = pos.len();
                    if index.rank() > 1 || src.dims() != want.as_slice() {
                        return Err(MathError::coded("E014", text!("Transformation ${id} (TtTensorIndexCopy): the source of shape ${given} does not fit an operand of shape ${shape} along axis ${axis}", id, given = format!("{:?}", src.dims()), shape = format!("{dims:?}"), axis = axis + 1), id));
                    }
                    // the source in order, a later write over an earlier one
                    for k in 0..src.elem_count() {
                        let mut at = unravel(k, &want);
                        at[axis] = pos[at[axis]];
                        map[ravel(&at, &dims)] = Some(n + k);
                    }
                    copied(&[&x, &src], &map, 0.0, &dims).map_err(|e| ce(e, id))
                }
            }
            "TtTensorIndexPut" => {
                use crate::candle_host::{copied, ravel, unravel};
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let dims = x.dims().to_vec();
                let mut indices = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotIndex") {
                    indices.push(self.operand(o)?);
                }
                let v = self.operand(&need(get_first("TotSource"), "TotSource")?)?;
                if indices.is_empty() || indices.len() > dims.len() {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: ${count} index tensors for an operand of rank ${rank}", id, count = indices.len(), rank = dims.len()), id));
                }
                let mut pos = Vec::new();
                let mut b: Vec<usize> = Vec::new();
                for (k, t) in indices.iter().enumerate() {
                    pos.push(self.host_positions(t, dims[k], id)?);
                    b = broadcast_shape(&b, t.dims()).map_err(|m| MathError::at(m, id))?;
                }
                let full = [b.clone(), dims[indices.len()..].to_vec()].concat();
                if broadcast_shape(&full, v.dims()).map_err(|m| MathError::at(m, id))? != full {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: values of shape ${given} do not broadcast to ${shape}", id, given = format!("{:?}", v.dims()), shape = format!("{full:?}")), id));
                }
                let read = |at: &[usize], shape: &[usize]| -> usize {
                    let lead = at.len() - shape.len();
                    let i: Vec<usize> = shape.iter().enumerate().map(|(k, n)| if *n == 1 { 0 } else { at[lead + k] }).collect();
                    ravel(&i, shape)
                };
                let add = self.setting_f64(&ops, "IndexPutAccumulate", id)? != 0.0;
                let n: usize = dims.iter().product();
                let count: usize = full.iter().product();
                let mut targets = Vec::with_capacity(count);
                let mut sources = Vec::with_capacity(count);
                for k in 0..count {
                    let at = unravel(k, &full);
                    let (lead, rest) = at.split_at(b.len());
                    let mut target: Vec<usize> = pos.iter().zip(&indices).map(|(p, t)| p[read(lead, t.dims())]).collect();
                    target.extend_from_slice(rest);
                    targets.push(ravel(&target, &dims));
                    sources.push(read(&at, v.dims()));
                }
                if add {
                    // x, and the values added at their places: a place given twice adds both
                    let vals = copied(&[&v], &sources.iter().map(|s| Some(*s)).collect::<Vec<_>>(), 0.0, &[count]).map_err(|e| ce(e, id))?;
                    let at = Tensor::from_vec(targets.iter().map(|t| *t as u32).collect::<Vec<_>>(), count, self.device).map_err(|e| ce(e, id))?;
                    x.flatten_all().and_then(|f| f.index_add(&at, &vals, 0)).and_then(|t| t.reshape(dims.as_slice())).map_err(|e| ce(e, id))
                } else {
                    let mut map: Vec<Option<usize>> = (0..n).map(Some).collect();
                    for (t, src) in targets.iter().zip(&sources) {
                        map[*t] = Some(n + src);
                    }
                    copied(&[&x, &v], &map, 0.0, &dims).map_err(|e| ce(e, id))
                }
            }
            "TtTensorScatterReduce" => {
                use crate::candle_host::{copied, ravel, unravel};
                let x = self.operand(&need(single.clone(), "TotSingle")?)?.contiguous().map_err(|e| ce(e, id))?;
                let dims = x.dims().to_vec();
                let index = self.operand(&need(get_first("TotIndex"), "TotIndex")?)?;
                let d = self.param_f64(&ops, "ScatterDim")?.ok_or_else(|| MathError::coded("E014", text!("Transformation ${id}: missing ${def}", id, def = "ScatterDim"), id))?;
                let axis = self.one_based_dim(x.rank(), d as i64, id)?;
                let pos = self.host_positions(&index, dims[axis], id)?;
                let src = match (get_first("TotSource"), self.param_f64(&ops, "ScatterValue")?) {
                    (Some(o), _) => self.operand(&o)?,
                    (None, Some(c)) => Tensor::ones(index.dims(), self.dtype, self.device).and_then(|t| t.affine(c, 0.0)).map_err(|e| ce(e, id))?,
                    (None, None) => return Err(MathError::coded("E014", text!("Transformation ${id} (${ty}): missing TotSource or ScatterValue", id, ty), id)),
                };
                let idims = index.dims().to_vec();
                let fits = |t: &[usize]| t.len() == idims.len() && idims.iter().zip(t).enumerate().all(|(k, (i, n))| k == axis || i <= n);
                if !fits(&dims) || !fits(src.dims()) || idims.get(axis).is_none() || src.dims()[axis] < idims[axis] {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: the index of shape ${given} does not fit an operand of shape ${shape} along axis ${axis}", id, given = format!("{idims:?}"), shape = format!("{dims:?}"), axis = axis + 1), id));
                }
                let kind = ops.iter().find_map(|o| match &o.operand { Operand::Enum(k) if o.role == "TotEnumValue" => Some(k.clone()), _ => None }).unwrap_or_default();
                let include = self.setting_f64(&ops, "ScatterIncludeSelf", id)? != 0.0;
                let n: usize = dims.iter().product();
                let sdims = src.dims().to_vec();
                // the members of each place reached, in order: (from x itself, or the element k of the source)
                let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
                for (k, p) in pos.iter().enumerate() {
                    let mut at = unravel(k, &idims);
                    let from = n + ravel(&at, &sdims);
                    at[axis] = *p;
                    let t = ravel(&at, &dims);
                    groups.entry(t).or_insert_with(|| if include { vec![t] } else { Vec::new() }).push(from);
                }
                match kind.as_str() {
                    "SrkSum" | "SrkMean" => {
                        let mut map: Vec<Option<usize>> = (0..n).map(Some).collect();
                        let mut factor = vec![1.0; n];
                        let (mut targets, mut members) = (Vec::new(), Vec::new());
                        for (t, items) in &groups {
                            map[*t] = None;
                            factor[*t] = if kind == "SrkMean" { (items.len() as f64).recip() } else { 1.0 };
                            for m in items {
                                targets.push(*t as u32);
                                members.push(Some(*m));
                            }
                        }
                        let base = copied(&[&x, &src], &map, 0.0, &[n]).map_err(|e| ce(e, id))?;
                        let vals = copied(&[&x, &src], &members, 0.0, &[members.len()]).map_err(|e| ce(e, id))?;
                        let at = Tensor::from_vec(targets, members.len(), self.device).map_err(|e| ce(e, id))?;
                        let factor = Tensor::from_vec(factor, n, self.device).and_then(|f| f.to_dtype(self.dtype)).map_err(|e| ce(e, id))?;
                        base.index_add(&at, &vals, 0).and_then(|t| t.mul(&factor)).and_then(|t| t.reshape(dims.as_slice())).map_err(|e| ce(e, id))
                    }
                    "SrkAmax" | "SrkAmin" => {
                        // the member picked at the point, as the reference executor: one that is not a number, else
                        // the largest (smallest), the first on a tie
                        let mut host = crate::candle_host::read(&x).map_err(|e| ce(e, id))?;
                        host.extend(crate::candle_host::read(&src).map_err(|e| ce(e, id))?);
                        let largest = kind == "SrkAmax";
                        let mut map: Vec<Option<usize>> = (0..n).map(Some).collect();
                        for (t, items) in &groups {
                            let pick = items.iter().copied().find(|m| host[*m].is_nan()).unwrap_or_else(|| {
                                let mut best = items[0];
                                for &m in &items[1..] {
                                    if (largest && host[m] > host[best]) || (!largest && host[m] < host[best]) {
                                        best = m;
                                    }
                                }
                                best
                            });
                            map[*t] = Some(pick);
                        }
                        copied(&[&x, &src], &map, 0.0, &dims).map_err(|e| ce(e, id))
                    }
                    "SrkProd" => {
                        // each group a row of its members, filled with 1, multiplied along the row
                        let width = groups.values().map(Vec::len).max().unwrap_or(1).max(1);
                        let mut rows = Vec::with_capacity(groups.len() * width);
                        for items in groups.values() {
                            rows.extend(items.iter().map(|m| Some(*m)));
                            rows.extend(std::iter::repeat_n(None, width - items.len()));
                        }
                        let mut map: Vec<Option<usize>> = (0..n).map(Some).collect();
                        if !groups.is_empty() {
                            let table = copied(&[&x, &src], &rows, 1.0, &[groups.len(), width]).map_err(|e| ce(e, id))?;
                            let products = crate::candle_host::on_host1(&table, crate::candle_host::Product { dim: Some(1) }).map_err(|e| ce(e, id))?;
                            for (g, t) in groups.keys().enumerate() {
                                map[*t] = Some(n + g);
                            }
                            copied(&[&x, &products], &map, 0.0, &dims).map_err(|e| ce(e, id))
                        } else {
                            copied(&[&x], &map, 0.0, &dims).map_err(|e| ce(e, id))
                        }
                    }
                    other => Err(MathError::coded("E014", text!("Transformation ${id}: reduce ${kind} is not known", id, kind = other.to_string()), id)),
                }
            }
            "TtTensorSelectScatter" | "TtTensorSliceScatter" | "TtTensorDiagonalScatter" => {
                use crate::candle_host::{copied, ravel, unravel};
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let s = self.operand(&need(get_first("TotSource"), "TotSource")?)?;
                let dims = x.dims().to_vec();
                let rank = dims.len();
                let out_of = |what: Text| MathError::coded("E014", what, id);
                let (want, place): (Vec<usize>, Box<dyn Fn(&[usize]) -> Vec<usize>>) = match ty.as_str() {
                    "TtTensorSelectScatter" => {
                        let axis = self.one_based_dim(rank, self.setting_f64(&ops, "SelectDim", id)? as i64, id)?;
                        let p = self.setting_f64(&ops, "SelectIndex", id)? as usize;
                        if p >= dims[axis] {
                            return Err(out_of(text!("Transformation ${id}: position ${position} is outside axis ${axis}", id, position = p + 1, axis = axis + 1)));
                        }
                        let mut want = dims.clone();
                        want.remove(axis);
                        (want, Box::new(move |i: &[usize]| { let mut at = i.to_vec(); at.insert(axis, p); at }))
                    }
                    "TtTensorSliceScatter" => {
                        let axis = self.one_based_dim(rank, self.setting_f64(&ops, "SliceDim", id)? as i64, id)?;
                        let start = self.setting_f64(&ops, "SliceStart", id)? as usize;
                        let end = self.param_f64(&ops, "SliceEnd")?.map_or(dims[axis], |e| e as usize);
                        let step = self.setting_f64(&ops, "SliceStep", id)?.max(1.0) as usize;
                        if start >= end || end > dims[axis] {
                            return Err(out_of(text!("Transformation ${id}: the range ${start} to ${end} is outside axis ${axis}, of length ${length}", id, start = start + 1, end, axis = axis + 1, length = dims[axis])));
                        }
                        let mut want = dims.clone();
                        want[axis] = (end - start).div_ceil(step);
                        (want, Box::new(move |i: &[usize]| { let mut at = i.to_vec(); at[axis] = start + i[axis] * step; at }))
                    }
                    _ => {
                        let o = self.setting_f64(&ops, "DiagonalOffset", id)? as i64;
                        let d1 = self.one_based_dim(rank, self.setting_f64(&ops, "DiagonalDim1", id)? as i64, id)?;
                        let d2 = self.one_based_dim(rank, self.setting_f64(&ops, "DiagonalDim2", id)? as i64, id)?;
                        if d1 == d2 {
                            return Err(out_of(text!("Transformation ${id}: the two axes of a diagonal are one, ${axis}", id, axis = d1 + 1)));
                        }
                        let (n1, n2) = (dims[d1] as i64, dims[d2] as i64);
                        let length = if o >= 0 { n1.min(n2 - o) } else { (n1 + o).min(n2) }.max(0) as usize;
                        let mut want: Vec<usize> = dims.iter().enumerate().filter(|(k, _)| *k != d1 && *k != d2).map(|(_, n)| *n).collect();
                        want.push(length);
                        (want, Box::new(move |i: &[usize]| {
                            let (rest, k) = i.split_at(i.len() - 1);
                            let k = k[0] as i64;
                            let mut rest = rest.iter();
                            (0..rank).map(|axis| match axis {
                                _ if axis == d1 => (k + (-o).max(0)) as usize,
                                _ if axis == d2 => (k + o.max(0)) as usize,
                                _ => *rest.next().unwrap_or(&0),
                            }).collect()
                        }))
                    }
                };
                if s.dims() != want.as_slice() {
                    return Err(out_of(text!("Transformation ${id}: a source of shape ${given} where ${wanted} goes", id, given = format!("{:?}", s.dims()), wanted = format!("{want:?}"))));
                }
                let n: usize = dims.iter().product();
                let mut map: Vec<Option<usize>> = (0..n).map(Some).collect();
                for k in 0..s.elem_count() {
                    map[ravel(&place(&unravel(k, &want)), &dims)] = Some(n + k);
                }
                copied(&[&x, &s], &map, 0.0, &dims).map_err(|e| ce(e, id))
            }
            "TtDiagExtract" | "TtMatrixBandExtract" | "TtBlockMatrixExtr" => {
                use crate::candle_host::copied;
                let a = self.operand(&need(single.clone(), "TotSingle")?)?;
                let (r, c) = a.dims2().map_err(|_| MathError::coded("E014", text!("Transformation ${id} (${ty}): a matrix is needed, shape ${shape}", id, ty, shape = format!("{:?}", a.dims())), id))?;
                let missing = |f: &str| MathError::at(text!("${operation}: ${role} is missing", operation = ty.clone(), role = f.to_string()), id);
                match ty.as_str() {
                    "TtDiagExtract" => {
                        let k = self.extraction("moqui.math.DiagonalExtraction", "axisOffset", id).unwrap_or(0);
                        let map: Vec<Option<usize>> = (0..r).filter_map(|i| {
                            let j = i as i64 + k;
                            (j >= 0 && (j as usize) < c).then_some(Some(i * c + j as usize))
                        }).collect();
                        let len = map.len();
                        copied(&[&a], &map, 0.0, &[len]).map_err(|e| ce(e, id))
                    }
                    "TtMatrixBandExtract" => {
                        let lo = self.extraction("moqui.math.BandExtraction", "lowerBand", id).ok_or_else(|| missing("lowerBand"))?;
                        let hi = self.extraction("moqui.math.BandExtraction", "upperBand", id).ok_or_else(|| missing("upperBand"))?;
                        let map: Vec<Option<usize>> = (0..r * c).map(|k| {
                            let d = (k % c) as i64 - (k / c) as i64;
                            (-lo <= d && d <= hi).then_some(k)
                        }).collect();
                        copied(&[&a], &map, 0.0, &[r, c]).map_err(|e| ce(e, id))
                    }
                    _ => {
                        let b = |f: &str| self.extraction("moqui.math.BlockMatrixExtraction", f, id).map(|v| v as usize).ok_or_else(|| missing(f));
                        let (r0, r1, c0, c1) = (b("startRowBlock")?, b("endRowBlock")?, b("startColBlock")?, b("endColBlock")?);
                        if r1 < r0 || c1 < c0 || r1 >= r || c1 >= c {
                            return Err(MathError::coded("E014", text!("Transformation ${id}: block ${block} outside ${rows}×${columns}", id, block = format!("[{r0}..{r1}, {c0}..{c1}]"), rows = r, columns = c), id));
                        }
                        let map: Vec<Option<usize>> = (r0..=r1).flat_map(|i| (c0..=c1).map(move |j| Some(i * c + j))).collect();
                        copied(&[&a], &map, 0.0, &[r1 - r0 + 1, c1 - c0 + 1]).map_err(|e| ce(e, id))
                    }
                }
            }
            "TtConvTranspose1d" | "TtConvTranspose2d" | "TtConvTranspose3d" => {
                // Candle's conv_transpose1d and conv_transpose2d where they fit: without derivative (Candle has none
                // for the 1-D one), one value for all the axes, and for 2-D one group; the table otherwise
                let k = if ty == "TtConvTranspose1d" { 1 } else if ty == "TtConvTranspose2d" { 2 } else { 3 };
                let kernel_ref = Self::role_pred(&ops, |r| r.starts_with("TotKernel"));
                let bias_ref = Self::role_pred(&ops, |r| r.starts_with("TotBias"));
                let one = |this: &Self, def: &str| -> Result<Option<usize>, MathError> {
                    let v = this.params_f64(&ops, def)?;
                    Ok(match v.as_slice() {
                        [] => this.view.default_of(def).map(|d| d as usize),
                        [a] => Some(*a as usize),
                        many if many.iter().all(|m| *m == many[0]) && many.len() == k => Some(many[0] as usize),
                        _ => None,
                    })
                };
                let settings = (one(self, "ConvStride")?, one(self, "ConvPadding")?, one(self, "ConvOutputPadding")?, one(self, "ConvDilation")?);
                let groups = self.setting_f64(&ops, "ConvGroups", id)?.max(1.0) as usize;
                let x_in = self.operand(&need(single.clone(), "TotSingle")?)?;
                let w = kernel_ref.as_ref().map(|o| self.operand(o)).transpose()?;
                let b = bias_ref.as_ref().map(|o| self.operand(o)).transpose()?;
                let traced = x_in.track_op() || w.as_ref().is_some_and(|w| w.track_op()) || b.as_ref().is_some_and(|b| b.track_op());
                let fits = |w: &Tensor| {
                    (x_in.rank() == k + 1 || x_in.rank() == k + 2)
                        && w.rank() == k + 2
                        && w.dims()[0] == x_in.dims()[x_in.rank() - k - 1]
                        && (k == 1 && w.dims()[0] % groups == 0 || k == 2 && groups == 1)
                };
                match (k, settings, &w) {
                    (1 | 2, (Some(s), Some(p), Some(q), Some(d)), Some(w)) if !traced && fits(w) && (q < s || q < d) => {
                        (|| -> candle_core::Result<Tensor> {
                            let unbatched = x_in.rank() == k + 1;
                            let x = if unbatched { x_in.unsqueeze(0)? } else { x_in.clone() };
                            let mut y = if k == 1 { x.conv_transpose1d(w, p, q, s, d, groups)? } else { x.conv_transpose2d(w, p, q, s, d)? };
                            if let Some(b) = &b {
                                let c_out = y.dims()[1];
                                let at = if k == 1 { vec![1, c_out, 1] } else { vec![1, c_out, 1, 1] };
                                y = y.broadcast_add(&b.reshape(at.as_slice())?)?;
                            }
                            if unbatched { y.squeeze(0) } else { Ok(y) }
                        })()
                        .map_err(|e| ce(e, id))
                    }
                    _ => self.spatial(id, &ty, &ops, single.clone()),
                }
            }
            "TtConv3d" | "TtMaxPool1d" | "TtMaxPool3d" | "TtAvgPool1d" | "TtAvgPool3d" | "TtAdaptiveAvgPool1d"
            | "TtAdaptiveAvgPool2d" | "TtAdaptiveAvgPool3d" | "TtAdaptiveMaxPool1d" | "TtAdaptiveMaxPool2d"
            | "TtAdaptiveMaxPool3d" => self.spatial(id, &ty, &ops, single.clone()),
            "TtUnfold" | "TtFold" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let fail = |what: Text| MathError::coded("E014", what, id);
                let two = |this: &Self, def: &str, default: Option<usize>| -> Result<Option<[usize; 2]>, MathError> {
                    let v = this.params_f64(&ops, def)?;
                    Ok(match v.len() {
                        0 => default.map(|d| [d; 2]),
                        1 => Some([v[0] as usize; 2]),
                        _ => Some([v[0] as usize, v[1] as usize]),
                    })
                };
                let kk = two(self, "FoldKernelSize", None)?.ok_or_else(|| fail(text!("Transformation ${id}: `${operation}` needs `kernel_size`", id, operation = ty.clone())))?;
                let d = two(self, "FoldDilation", Some(1))?.unwrap_or([1, 1]);
                let p = two(self, "FoldPadding", Some(0))?.unwrap_or([0, 0]);
                let st = two(self, "FoldStride", Some(1))?.unwrap_or([1, 1]);
                let unfold = ty == "TtUnfold";
                let dims = x.dims().to_vec();
                let (lead, spatial) = if unfold {
                    if !(3..=4).contains(&dims.len()) {
                        return Err(fail(text!("Transformation ${id}: `${operation}` takes 3 to 4 axes, not ${rank}", id, operation = ty.clone(), rank = dims.len())));
                    }
                    (dims.len() - 3, [dims[dims.len() - 2], dims[dims.len() - 1]])
                } else {
                    if !(2..=3).contains(&dims.len()) {
                        return Err(fail(text!("Transformation ${id}: `${operation}` takes 2 to 3 axes, not ${rank}", id, operation = ty.clone(), rank = dims.len())));
                    }
                    let o = two(self, "FoldOutputSize", None)?.ok_or_else(|| fail(text!("Transformation ${id}: `${operation}` needs `output_size`", id, operation = ty.clone())))?;
                    (dims.len() - 2, o)
                };
                let mut wins = [0usize; 2];
                for j in 0..2 {
                    wins[j] = crate::eval::window_length(spatial[j], kk[j], st[j], p[j], d[j], false)
                        .ok_or_else(|| fail(text!("Transformation ${id}: the window does not fit axis ${axis}, of length ${length} with padding ${padding}", id, axis = j + 1, length = spatial[j], padding = p[j])))?;
                }
                let (patch, count) = (kk[0] * kk[1], wins[0] * wins[1]);
                let batch = if lead == 1 { dims[0] } else { 1 };
                let place = |l: usize, i: usize, j: usize| -> Option<(usize, usize)> {
                    let (oh, ow) = (l / wins[1], l % wins[1]);
                    let h = (oh * st[0] + i * d[0]) as i64 - p[0] as i64;
                    let w = (ow * st[1] + j * d[1]) as i64 - p[1] as i64;
                    (h >= 0 && w >= 0 && (h as usize) < spatial[0] && (w as usize) < spatial[1]).then_some((h as usize, w as usize))
                };
                if unfold {
                    let c = dims[lead];
                    let mut map = Vec::with_capacity(batch * c * patch * count);
                    for b in 0..batch {
                        for ch in 0..c {
                            for t in 0..patch {
                                for l in 0..count {
                                    map.push(place(l, t / kk[1], t % kk[1]).map(|(h, w)| ((b * c + ch) * spatial[0] + h) * spatial[1] + w));
                                }
                            }
                        }
                    }
                    let mut out_shape = dims[..lead].to_vec();
                    out_shape.extend([c * patch, count]);
                    crate::candle_host::copied(&[&x], &map, 0.0, &out_shape).map_err(|e| ce(e, id))
                } else {
                    let (rows, cols) = (dims[lead], dims[lead + 1]);
                    if rows % patch != 0 || cols != count {
                        return Err(fail(text!("Transformation ${id}: an operand of shape ${shape} is not C × ${patch} rows by ${count} windows", id, shape = format!("{dims:?}"), patch, count)));
                    }
                    let c = rows / patch;
                    // each column element added at its place in the image: overlaps add
                    let out_len = batch * c * spatial[0] * spatial[1];
                    let (mut targets, mut sources) = (Vec::new(), Vec::new());
                    for b in 0..batch {
                        for ch in 0..c {
                            for t in 0..patch {
                                for l in 0..count {
                                    if let Some((h, w)) = place(l, t / kk[1], t % kk[1]) {
                                        targets.push((((b * c + ch) * spatial[0] + h) * spatial[1] + w) as u32);
                                        sources.push(Some((b * rows + ch * patch + t) * count + l));
                                    }
                                }
                            }
                        }
                    }
                    let mut out_shape = dims[..lead].to_vec();
                    out_shape.extend([c, spatial[0], spatial[1]]);
                    let zeros = Tensor::zeros(out_len, self.dtype, self.device).map_err(|e| ce(e, id))?;
                    if targets.is_empty() {
                        return zeros.reshape(out_shape.as_slice()).map_err(|e| ce(e, id));
                    }
                    let vals = crate::candle_host::copied(&[&x], &sources, 0.0, &[sources.len()]).map_err(|e| ce(e, id))?;
                    let at = Tensor::from_vec(targets, sources.len(), self.device).map_err(|e| ce(e, id))?;
                    zeros.index_add(&at, &vals, 0).and_then(|t| t.reshape(out_shape.as_slice())).map_err(|e| ce(e, id))
                }
            }
            "TtGridSample" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let g = self.operand(&need(get_first("TotGrid"), "TotGrid")?)?;
                let (xd, gd) = (x.dims().to_vec(), g.dims().to_vec());
                if xd.len() != 4 || gd.len() != 4 || gd[3] != 2 || gd[0] != xd[0] {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: the grid has shape ${shape}, not N × H × W × 2 with the batch of the operand", id, shape = format!("{gd:?}")), id));
                }
                let choice = |prefix: &str, default: &str| ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(e) if o.role == "TotEnumValue" && e.starts_with(prefix) => Some(e.clone()),
                    _ => None,
                }).unwrap_or_else(|| default.into());
                let (mode, padding) = (choice("Gsm", "GsmBilinear"), choice("Gpm", "GpmZeros"));
                let align = self.setting_f64(&ops, "GridAlignCorners", id)? != 0.0;
                let (n, c, h, w) = (xd[0], xd[1], xd[2], xd[3]);
                let (ho, wo) = (gd[1], gd[2]);
                // the grid is data (Language.md 8.4): the taps and their weights at the point, the values with their derivative
                let grid = crate::candle_host::read(&g).map_err(|e| ce(e, id))?;
                let mut members = Vec::with_capacity(n * c * ho * wo);
                let mut weights = Vec::with_capacity(n * c * ho * wo);
                for b in 0..n {
                    for ch in 0..c {
                        for i in 0..ho {
                            for j in 0..wo {
                                let base = ((b * ho + i) * wo + j) * 2;
                                let taps = crate::eval::grid_taps(grid[base], grid[base + 1], w, h, &mode, &padding, align);
                                let (mut row, mut wt) = (Vec::new(), Vec::new());
                                for (tx, ty_, weight) in taps {
                                    if tx >= 0 && ty_ >= 0 && (tx as usize) < w && (ty_ as usize) < h && weight != 0.0 {
                                        row.push(Some(((b * c + ch) * h + ty_ as usize) * w + tx as usize));
                                        wt.push(weight);
                                    }
                                }
                                members.push(row);
                                weights.push(wt);
                            }
                        }
                    }
                }
                let ones = vec![1.0; members.len()];
                crate::candle_host::row_sums(&x, &members, &ones, Some(&weights))
                    .and_then(|t| t.reshape((n, c, ho, wo)))
                    .map_err(|e| ce(e, id))
            }
            "TtEmbeddingBag" => {
                let ids = self.operand(&need(single.clone(), "TotSingle")?)?;
                let w = self.operand(&need(Self::role_pred(&ops, |r| r.starts_with("TotKernel")), "TotKernel")?)?;
                let weights = get_first("TotPerSampleWeights").map(|o| self.operand(&o)).transpose()?;
                if ids.rank() != 2 || w.rank() != 2 || weights.as_ref().is_some_and(|t| t.dims() != ids.dims()) {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: ids of shape ${ids}, weight of shape ${weight}: the ids are bags × ids, the weight rows × columns", id, ids = format!("{:?}", ids.dims()), weight = format!("{:?}", w.dims())), id));
                }
                let mode = ops.iter().find_map(|o| match &o.operand { Operand::Enum(e) if o.role == "TotEnumValue" => Some(e.clone()), _ => None }).unwrap_or_else(|| "EbmMean".into());
                if weights.is_some() && mode != "EbmSum" {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: `per_sample_weights` of embedding_bag goes with `mode = \"sum\"`", id), id));
                }
                let (bags, per, rows, cols) = (ids.dims()[0], ids.dims()[1], w.dims()[0], w.dims()[1]);
                let idv = crate::candle_host::read(&ids).map_err(|e| ce(e, id))?;
                if let Some(bad) = idv.iter().find(|r| r.fract() != 0.0 || **r < 0.0 || **r >= rows as f64) {
                    return Err(MathError::coded("E019", text!("Transformation ${id} (${operation}): id ${bad} is not a row of the weight (0 to ${last})", id, operation = ty.clone(), bad = *bad, last = rows as i64 - 1), id));
                }
                let mut members = Vec::with_capacity(bags * cols);
                for b in 0..bags {
                    for col in 0..cols {
                        members.push((0..per).map(|k| idv[b * per + k] as usize * cols + col).collect::<Vec<usize>>());
                    }
                }
                match (mode.as_str(), weights) {
                    ("EbmMax", _) => self.pooled(&w, &members, &[], true, id).and_then(|t| t.reshape((bags, cols)).map_err(|e| ce(e, id))),
                    (_, Some(ws)) => {
                        // the rows weighted, the weights with their derivative: Σ wₖ W[idₖ]
                        let picked = crate::candle_host::copied(&[&w], &members.iter().flatten().map(|m| Some(*m)).collect::<Vec<_>>(), 0.0, &[bags, cols, per]).map_err(|e| ce(e, id))?;
                        picked.broadcast_mul(&ws.reshape((bags, 1, per)).map_err(|e| ce(e, id))?).and_then(|t| t.sum(2)).map_err(|e| ce(e, id))
                    }
                    (m, None) => {
                        let f = if m == "EbmSum" { 1.0 } else { (per as f64).recip() };
                        self.pooled(&w, &members, &vec![f; members.len()], false, id).and_then(|t| t.reshape((bags, cols)).map_err(|e| ce(e, id)))
                    }
                }
            }
            "TtCdist" | "TtPdist" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                let p = self.setting_f64(&ops, "DistanceP", id)?;
                let fail = |what: Text| MathError::coded("E014", what, id);
                // the pairs of rows: (a, b) of shape … × pairs × M
                let (a, b, out_shape) = if ty == "TtPdist" {
                    let (n, _) = x.dims2().map_err(|_| fail(text!("Transformation ${id}: `${operation}` takes an operand of 2 axes, not ${rank}", id, operation = ty.clone(), rank = x.rank())))?;
                    let (mut is, mut js) = (Vec::new(), Vec::new());
                    for i in 0..n {
                        for j in i + 1..n {
                            is.push(i as u32);
                            js.push(j as u32);
                        }
                    }
                    let count = is.len();
                    let is = Tensor::from_vec(is, count, self.device).map_err(|e| ce(e, id))?;
                    let js = Tensor::from_vec(js, count, self.device).map_err(|e| ce(e, id))?;
                    (x.index_select(&is, 0).map_err(|e| ce(e, id))?, x.index_select(&js, 0).map_err(|e| ce(e, id))?, vec![count])
                } else {
                    let y = self.operand(&need(right.clone(), "TotRight")?)?;
                    let (xd, yd) = (x.dims().to_vec(), y.dims().to_vec());
                    let rank = xd.len();
                    if rank < 2 || yd.len() != rank || xd[..rank - 2] != yd[..rank - 2] || xd[rank - 1] != yd[rank - 1] {
                        return Err(fail(text!("Transformation ${id}: shapes ${a} and ${b} are not … × P × M and … × R × M", id, a = format!("{xd:?}"), b = format!("{yd:?}"))));
                    }
                    let mut out_shape = xd[..rank - 1].to_vec();
                    out_shape.push(yd[rank - 2]);
                    (x.unsqueeze(rank - 1).map_err(|e| ce(e, id))?, y.unsqueeze(rank - 2).map_err(|e| ce(e, id))?, out_shape)
                };
                let diff = a.broadcast_sub(&b).map_err(|e| ce(e, id))?;
                let last = diff.rank() - 1;
                let d = if p == 0.0 {
                    // the number of components that differ: no derivative
                    diff.ne(&diff.zeros_like().map_err(|e| ce(e, id))?).and_then(|t| t.to_dtype(self.dtype)).and_then(|t| t.sum(last)).and_then(|t| t.detach().contiguous())
                } else {
                    let s = diff.abs().and_then(|t| t.powf(p)).and_then(|t| t.sum(last)).map_err(|e| ce(e, id))?;
                    if p == 1.0 { Ok(s) } else { s.powf(p.recip()) }
                }
                .map_err(|e| ce(e, id))?;
                d.reshape(out_shape.as_slice()).map_err(|e| ce(e, id))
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
                let eps = self.setting_f64(&ops, "LayerNormEpsilon", id)?;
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
                // the result has the shape of ids followed by the columns of W (Language.md 8.4), whatever the rank of
                // ids: Candle's embedding takes ids of one axis, so they are flattened and the shape put back
                let idx = ids.flatten_all().and_then(|t| t.to_dtype(DType::U32)).map_err(|e| ce(e, id))?;
                let mut shape = ids.dims().to_vec();
                shape.push(w.dims().get(1).copied().unwrap_or(1));
                w.embedding(&idx).and_then(|t| t.reshape(shape)).map_err(|e| ce(e, id))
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
            "TtLossHuber" => {
                let pred = self.operand(&need(single.clone(), "TotSingle")?)?;
                let target = self.operand(&need(right.clone(), "TotRight")?)?;
                crate::loss::same_shape(&ty, pred.dims(), target.dims()).map_err(|m| MathError::coded("E014", m, id))?;
                let delta = self.setting_f64(&ops, "HuberDelta", id)?;
                if !(delta > 0.0) {
                    return Err(MathError::coded("E014", text!("`delta` of `huber_loss` is ${delta}, not more than 0", delta), id));
                }
                let chosen = ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(k) => Some(k.as_str()),
                    _ => None,
                });
                let reduction = crate::loss::Reduction::of(chosen)
                    .ok_or_else(|| MathError::coded("E014", text!("Transformation ${id}: invalid loss reduction", id), id))?;
                // ½ d² inside δ, δ(|d| − ½δ) outside, as candle_nn::loss::huber, whose mean this is
                let terms = (|| -> candle_core::Result<Tensor> {
                    let d = pred.sub(&target)?;
                    let size = d.abs()?;
                    let inside = d.sqr()?.affine(0.5, 0.0)?;
                    let outside = size.affine(delta, -0.5 * delta * delta)?;
                    size.le(delta)?.where_cond(&inside, &outside)
                })()
                .map_err(|e| ce(e, id))?;
                match reduction {
                    crate::loss::Reduction::Each => Ok(terms),
                    crate::loss::Reduction::Sum => terms.sum_all().map_err(|e| ce(e, id)),
                    crate::loss::Reduction::Mean => terms.mean_all().map_err(|e| ce(e, id)),
                }
            }
            // −w_{yₙ} p_{n, yₙ}: the log-probability of the class gathered (candle_nn::loss::nll for a matrix)
            "TtLossNll" => {
                let logs = self.operand(&need(single.clone(), "TotSingle")?)?;
                let target_ref = need(right.clone(), "TotRight")?;
                let target = self.operand(&target_ref)?;
                let chosen = ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(k) => Some(k.as_str()),
                    _ => None,
                });
                let reduction = crate::loss::Reduction::of(chosen)
                    .ok_or_else(|| MathError::coded("E014", text!("Transformation ${id}: invalid loss reduction", id), id))?;
                let shape = |m: Text| MathError::coded("E014", m, id);
                let classes = crate::loss::Classes {
                    operation: "TtLossNll",
                    ..crate::loss::Classes::of(logs.dims()).map_err(shape)?.of_boolean(self.view.is_boolean(&target_ref.operand))
                };
                if target.dims() != classes.rest.as_slice() {
                    return Err(shape(text!(
                        "`nll_loss`: a target of shape ${target} for log-probabilities of shape ${scores}: it has the shape ${rest}, the position of each class",
                        target = format!("{:?}", target.dims()),
                        scores = format!("{:?}", logs.dims()),
                        rest = format!("{:?}", classes.rest)
                    )));
                }
                let weights = match get_first("TotWeights") {
                    Some(w) => {
                        let w = self.operand(&w)?;
                        classes.weights(w.dims()).map_err(shape)?;
                        Some(from_candle(&w, id)?.data)
                    }
                    None => None,
                };
                let host = from_candle(&target, id)?;
                let mut at = Vec::with_capacity(host.data.len());
                let mut picked_weights = Vec::with_capacity(host.data.len());
                for k in &host.data {
                    let c = classes.at(Some(*k), id)?;
                    at.push(c as u32);
                    picked_weights.push(weights.as_ref().map_or(1.0, |w| w[c]));
                }
                let total: f64 = picked_weights.iter().sum();
                (|| -> candle_core::Result<Tensor> {
                    let index = Tensor::from_vec(at, classes.rest.as_slice(), self.device)?.unsqueeze(classes.axis)?;
                    let picked = logs.contiguous()?.gather(&index, classes.axis)?.squeeze(classes.axis)?;
                    let w = Tensor::from_vec(picked_weights, classes.rest.as_slice(), self.device)?.to_dtype(self.dtype)?;
                    let terms = picked.mul(&w)?.neg()?;
                    match reduction {
                        crate::loss::Reduction::Each => Ok(terms),
                        crate::loss::Reduction::Sum => terms.sum_all(),
                        crate::loss::Reduction::Mean => terms.sum_all()?.affine(1.0 / total, 0.0),
                    }
                })()
                .map_err(|e| ce(e, id))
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
                        .map_err(|m| MathError::coded("E014", m, id))?
                        .of_boolean(self.view.is_boolean(&target_ref.operand));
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
                        let host_t = from_candle(&target, id)?;
                        let mut one_hot = vec![0.0_f64; classes.outer * classes.count * classes.inner];
                        let mut w_sum = 0.0_f64;
                        for o in 0..classes.outer {
                            for i in 0..classes.inner {
                                let c = classes.at(Some(host_t.data[o * classes.inner + i]), id)?;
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
                                "E014",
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
            "TtBatchNorm" | "TtGroupNorm" | "TtInstanceNorm" => {
                let x = self.operand(&need(single.clone(), "TotSingle")?)?;
                if x.rank() < if ty == "TtInstanceNorm" { 3 } else { 2 } {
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
                // the fork's fused group norm (CUDA, F32, no derivative): `None` elsewhere, and the formula below
                if ty == "TtGroupNorm"
                    && Self::role_pred(&ops, |r| r.starts_with("TotRunning")).is_none()
                    && let (Some(g), Some(b)) = (&gamma, &beta)
                    && self.may_fuse(&[&x, g, b])
                {
                    let groups = self.setting_f64(&ops, "GroupNormGroups", id)?;
                    let eps = self.setting_f64(&ops, "GroupNormEps", id)?;
                    let (w, bias) = (g.flatten_all().map_err(|e| ce(e, id))?, b.flatten_all().map_err(|e| ce(e, id))?);
                    if groups >= 1.0
                        && groups.fract() == 0.0
                        && c % groups as usize == 0
                        && let Some(out) = candle_nn::fused::group_norm(&x, groups as usize, &w, &bias, eps).map_err(|e| ce(e, id))?
                    {
                        self.fused.push(format!("candle_nn::fused::group_norm at {id}"));
                        self.cache.insert(id.to_string(), out.clone());
                        return Ok(out);
                    }
                }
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
                } else if let (Some(m), Some(v)) = (channel_param("TotRunningMean", self)?, channel_param("TotRunningVar", self)?) {
                    // given statistics, as the reference executor
                    let eps = self.setting_f64(&ops, if ty == "TtInstanceNorm" { "InstanceNormEps" } else { "GroupNormEps" }, id)?;
                    let std = (v + eps).and_then(|t| t.sqrt()).map_err(|e| ce(e, id))?;
                    x.broadcast_sub(&m).and_then(|t| t.broadcast_div(&std)).map_err(|e| ce(e, id))?
                } else {
                    // an instance norm is a group norm of one channel a group
                    let instance = ty == "TtInstanceNorm";
                    let eps = self.setting_f64(&ops, if instance { "InstanceNormEps" } else { "GroupNormEps" }, id)?;
                    let g = if instance { c } else { self.setting_f64(&ops, "GroupNormGroups", id)? as usize };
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
