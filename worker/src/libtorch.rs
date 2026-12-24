//! The LibTorch engine (`MmsmLibTorch`, M7): a model's DAG walked as the reference executor walks it (operands by
//! role, parameters by their `ParameterDef`, the seed's defaults), each operation computed by LibTorch on the CPU in
//! `float64`. The operations and their meaning are those of `docs/Providers.md`; where an operation does not fit its
//! operands, the error is the reference's (`E013`, `E014`), never a LibTorch panic: only fallible calls are used.

use math_engines::loss::{self, Classes, Reduction};
use math_engines::model::{ModelView, Operand, OperandRef, SymbolKind};
use math_engines::tensor::{TensorData, broadcast_shape};
use math_engines::{Inputs, MathError, PlanRequest, Text, text};
use math_ir::MathIr;
use std::collections::{BTreeMap, HashMap};
use tch::{Device, Kind, TchError, Tensor};

/// The operations this engine runs, in the order of docs/Providers.md.
pub const OPERATIONS: &[&str] = &[
    "TtTensorAdd",
    "TtTensorSub",
    "TtTensorMul",
    "TtTensorDiv",
    "TtTensorNeg",
    "TtFunctionValue",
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
    "TtMatrixProduct",
    "TtVectorDot",
    "TtTensorElement",
    "TtMatrixTranspose",
    "TtTensorSum",
    "TtTensorOuter",
    "TtAffine",
    "TtNorm",
    "TtDiagExtract",
    "TtMatrixUpperTriang",
    "TtMatrixBandExtract",
    "TtBlockMatrixExtr",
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
    // phase 3, 2-ter h and 2-bis a (Language.md 8.4)
    "TtTensorConcat",
    "TtTensorTan",
    "TtTensorSinh",
    "TtTensorCosh",
    "TtTensorAcos",
    "TtTensorAsin",
    "TtTensorAtan",
    "TtTensorAcosh",
    "TtTensorAsinh",
    "TtTensorAtanh",
    "TtTensorErf",
    "TtTensorExpm1",
    "TtTensorLog1p",
    "TtTensorLog2",
    "TtTensorLog10",
    "TtTensorCeil",
    "TtTensorFloor",
    "TtTensorTrunc",
    "TtTensorRound",
    "TtTensorSign",
    "TtTensorReciprocal",
    "TtTensorRsqrt",
    "TtTensorClamp",
    "TtTensorHardTanh",
    "TtTensorElu",
    "TtTensorLeakyReLu",
    "TtTensorAtan2",
    "TtTensorFmod",
    "TtTensorRemainder",
    "TtTensorMaximum",
    "TtTensorMinimum",
    "TtTensorEq",
    "TtTensorNe",
    "TtTensorLt",
    "TtTensorLe",
    "TtTensorGt",
    "TtTensorGe",
    "TtTensorLogicalAnd",
    "TtTensorLogicalOr",
    "TtTensorLogicalNot",
    "TtTensorLogicalXor",
    "TtTensorBitwiseAnd",
    "TtTensorBitwiseOr",
    "TtTensorBitwiseXor",
    "TtTensorBitwiseNot",
    "TtTensorWhere",
    "TtTensorIsNan",
    "TtTensorIsInf",
    "TtTensorIndicator",
    // phase 3, 2-bis c: reductions and sorting (Language.md 8.4)
    "TtTensorMean",
    "TtTensorProd",
    "TtTensorVar",
    "TtTensorMax",
    "TtTensorMin",
    "TtTensorArgMax",
    "TtTensorArgMin",
    "TtTensorAny",
    "TtTensorCumSum",
    "TtTensorSort",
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
    "TtTensorLogSoftmax",
    // the losses and dropout (Language.md 8.4)
    "TtLossMse",
    "TtLossL1",
    "TtLossBceWithLogits",
    "TtLossCrossEntropy",
    "TtDropout",
    // phase 3, 2-bis d: shape (Language.md 8.4)
    "TtTensorSqueeze",
    "TtTensorUnsqueeze",
    "TtTensorExpand",
    "TtTensorRepeat",
    "TtTensorFlip",
    "TtTensorPad",
    "TtTensorReflectionPad",
    "TtTensorReplicationPad",
    "TtTensorCircularPad",
    // phase 3, 2-bis d: indexing (Language.md 8.4)
    "TtTensorGather",
    "TtTensorIndexSelect",
    "TtTensorScatter",
    "TtTensorScatterAdd",
    "TtTensorScatterReduce",
    "TtTensorIndexAdd",
    "TtTensorIndexCopy",
    "TtTensorIndexFill",
    "TtTensorIndexPut",
    "TtTensorSelectScatter",
    "TtTensorSliceScatter",
    "TtTensorDiagonalScatter",
    "TtTensorNonzero",
    // phase 3, 2-bis e: convolution and pooling (Language.md 8.4)
    "TtConv1d",
    "TtConv2d",
    "TtConv3d",
    "TtConvTranspose1d",
    "TtConvTranspose2d",
    "TtConvTranspose3d",
    "TtMaxPool1d",
    "TtMaxPool2d",
    "TtMaxPool3d",
    "TtAvgPool1d",
    "TtAvgPool2d",
    "TtAvgPool3d",
    "TtAdaptiveAvgPool1d",
    "TtAdaptiveAvgPool2d",
    "TtAdaptiveAvgPool3d",
    "TtAdaptiveMaxPool1d",
    "TtAdaptiveMaxPool2d",
    "TtAdaptiveMaxPool3d",
    "TtBatchNorm",
    "TtGroupNorm",
    "TtInstanceNorm",
    "TtUpsample",
    "TtGridSample",
    "TtUnfold",
    "TtFold",
    "TtEmbeddingBag",
    "TtCdist",
    "TtPdist",
];

/// The 0-based axis of a parameter held 0-based, a negative one back from the last (Language.md 8.4, 2-bis c).
fn axis_at(d: f64, rank: usize, param: &str) -> Result<i64, String> {
    let r = rank as f64;
    let axis = if d < 0.0 { r + d } else { d };
    if d.fract() != 0.0 || axis < 0.0 || axis >= r {
        return Err(format!("{param} {d} is not an axis of an operand of rank {rank}"));
    }
    Ok(axis as i64)
}

fn msg(s: String) -> Text {
    Text::from(s)
}

/// A tensor of LibTorch holding `t`, in `float64`.
pub fn to_torch(t: &TensorData) -> Result<Tensor, TchError> {
    let shape: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
    Tensor::f_from_slice(&t.data)?.f_reshape(shape.as_slice())
}

/// The values of a LibTorch tensor, in `float64`.
pub fn from_torch(t: &Tensor) -> Result<TensorData, TchError> {
    let t = t.f_to_kind(Kind::Double)?.f_contiguous()?;
    let shape: Vec<usize> = t.size().iter().map(|&d| d as usize).collect();
    let n = t.numel();
    let mut data = vec![0.0; n];
    t.f_copy_data(&mut data, n)?;
    Ok(TensorData {
        shape,
        data,
        imaginary: None,
    })
}

/// The 0-based positions, as LibTorch takes them, of a tensor of indices that holds them 1-based: each a whole number
/// from 1 to `length` (Language.md 8.4, 2-bis d).
fn positions(t: &Tensor, length: i64) -> Result<Tensor, String> {
    let values = t
        .f_to_kind(Kind::Double)
        .and_then(|x| x.f_reshape([-1]))
        .and_then(|x| Vec::<f64>::try_from(&x).map_err(|e| TchError::Kind(e.to_string())))
        .map_err(|e| e.to_string())?;
    if let Some(bad) = values
        .iter()
        .find(|p| p.fract() != 0.0 || **p < 1.0 || **p > length as f64)
    {
        return Err(format!("the index {bad} is not a position from 1 to {length}"));
    }
    t.f_to_kind(Kind::Int64)
        .and_then(|x| x.f_sub_scalar(1))
        .map_err(|e| e.to_string())
}

fn shape(t: &Tensor) -> Vec<usize> {
    t.size().iter().map(|&d| d as usize).collect()
}

fn scalar(v: f64) -> Result<Tensor, TchError> {
    Tensor::f_from_slice(&[v])?.f_reshape([0i64; 0].as_slice())
}

/// What a run gives: a computation its values only, a training (Language.md 8.14) also what the run records.
#[derive(Debug, Default)]
pub struct Ran {
    pub tensors: BTreeMap<String, TensorData>,
    pub status: Option<String>,
    pub messages: Vec<String>,
    /// By field of `MathModelPerf`.
    pub measures: BTreeMap<String, f64>,
    /// The epoch, the loss after it and its learning rate.
    pub curve: Vec<[f64; 3]>,
}

/// Runs model `model_id` of `ir` and returns `outputs` (the model's outputs when empty), as `EvalPlan` does.
pub fn run(
    ir: &MathIr,
    model_id: Option<&str>,
    defaults: &BTreeMap<String, f64>,
    choices: &BTreeMap<String, String>,
    inputs: &Inputs,
    outputs: &[String],
) -> Result<Ran, MathError> {
    let mut view = ModelView::new(ir, model_id)?;
    view.set_request(&PlanRequest {
        defaults: defaults.iter().map(|(k, v)| (k.clone(), *v)).collect(),
        choices: choices.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        ..Default::default()
    });
    view.bind_inputs(inputs)?;
    let outputs = if outputs.is_empty() {
        math_engines::default_outputs(&view)
    } else {
        outputs.to_vec()
    };
    if view.is_training() || view.method.as_deref() == Some(crate::training::METHOD) {
        let t = crate::training::train(ir, &view, defaults, inputs, &outputs)?;
        return Ok(Ran {
            tensors: t.tensors,
            status: Some("Solved".into()),
            messages: t.messages,
            measures: t.measures,
            curve: t.curve,
        });
    }
    let mut ev = TorchEval::new(&view, run_kind(ir)?);
    let mut out = Ran::default();
    for name in outputs {
        let value = ev.symbol(&name)?;
        out.tensors.insert(name, value);
    }
    out.messages.extend(view.draws_note());
    Ok(out)
}

/// The element type of a run (docs/Providers.md): float32 when every floating-point `Tensor` record of the model
/// declares `DtFloat32`, else float64 (a float64 among them promotes the run, as LibTorch promotes an operation).
/// Integers and `DtBool` are data, held as the run's type. Another type is `E013`, and so is a device other than
/// the CPU: this worker runs LibTorch on the CPU, never with a silent fallback (T7.7).
pub fn run_kind(ir: &MathIr) -> Result<Kind, MathError> {
    let mut float32 = false;
    let mut float64 = false;
    for (id, rec) in ir.entities.get("moqui.math.Tensor").into_iter().flatten() {
        if let Some(device) = rec.get("deviceEnumId").filter(|d| d.as_str() != "DevCpu") {
            return Err(MathError::coded(
                "E013",
                msg(format!(
                    "Tensor {id}: device {device} is not available: this worker runs LibTorch on the CPU"
                )),
                id,
            ));
        }
        match rec.get("dataTypeEnumId").map(String::as_str) {
            Some("DtFloat32") => float32 = true,
            None | Some("DtFloat64") => float64 = true,
            Some(d) if d == "DtBool" || d.starts_with("DtInt") || d.starts_with("DtUint") => {}
            Some(other) => {
                return Err(MathError::coded(
                    "E013",
                    msg(format!(
                        "Tensor {id}: data type {other} is not run by LibTorch here (float32 or float64)"
                    )),
                    id,
                ));
            }
        }
    }
    Ok(if float32 && !float64 { Kind::Float } else { Kind::Double })
}

/// One walk of a model's DAG with LibTorch tensors.
pub struct TorchEval<'v, 'a> {
    view: &'v ModelView<'a>,
    cache: HashMap<String, Tensor>,
    /// The arguments in the place of the variables of the function under evaluation, by record (Language.md 8.11).
    pub arguments: HashMap<String, Tensor>,
    /// The element type of the run (`run_kind`): every value is held in it.
    kind: Kind,
    /// Whether the walk is a step of a training: only there `Dropout` drops (Language.md 8.14).
    pub training: bool,
}

impl<'v, 'a> TorchEval<'v, 'a> {
    pub fn new(view: &'v ModelView<'a>, kind: Kind) -> Self {
        Self {
            view,
            cache: HashMap::new(),
            arguments: HashMap::new(),
            kind,
            training: false,
        }
    }

    /// The value of symbol `name`: computed by its transformation, else its given value (`evaluate_symbol`).
    pub fn symbol(&mut self, name: &str) -> Result<TensorData, MathError> {
        let view = self.view;
        let sym = view.symbol(name).ok_or_else(|| {
            MathError::at(
                msg(format!("output `{name}` not declared in {}", view.def_id)),
                &view.def_id,
            )
        })?;
        match sym.kind {
            SymbolKind::Computed => {
                let t = view
                    .transformation_of(name)
                    .ok_or_else(|| MathError::at(msg(format!("no transformation computes `{name}`")), &sym.record))?;
                let v = self.transformation(&t)?;
                from_torch(&v).map_err(|e| MathError::at(msg(format!("`{name}`: LibTorch: {e}")), &t))
            }
            SymbolKind::Unknown => Err(MathError::at(
                msg(format!(
                    "`{name}` is an unknown: an optimization engine finds it, or a training (solved by LibTorchTraining)"
                )),
                &sym.record,
            )),
            SymbolKind::Scalar => Ok(TensorData {
                shape: Vec::new(),
                data: vec![view.parameter_value(&sym.record)?],
                imaginary: None,
            }),
            SymbolKind::Array => view.array_value(&sym.entity, &sym.record),
            SymbolKind::Set | SymbolKind::Tuples => Err(MathError::at(
                msg(format!("`{name}` is a set, not a value")),
                &sym.record,
            )),
        }
    }

    /// The value of transformation `id`, its operands first.
    pub fn transformation(&mut self, id: &str) -> Result<Tensor, MathError> {
        if let Some(v) = self.cache.get(id) {
            return Ok(v.shallow_clone());
        }
        for t in self
            .view
            .evaluation_order(&[id.to_string()], &|t| self.cache.contains_key(t))?
        {
            if !self.cache.contains_key(&t) {
                let v = self.node(&t).map_err(|e| e.or_at(&t))?;
                self.cache.insert(t, v);
            }
        }
        Ok(self.cache[id].shallow_clone())
    }

    fn producer(&self, field: &str, id: &str) -> Option<String> {
        self.view.ir.entities.get("moqui.math.Transformation").and_then(|m| {
            m.iter()
                .find(|(_, a)| a.get(field).map(String::as_str) == Some(id))
                .map(|(t, _)| t.clone())
        })
    }

    fn torch(&self, t: &TensorData, record: &str) -> Result<Tensor, MathError> {
        to_torch(t)
            .and_then(|x| x.f_to_kind(self.kind))
            .map_err(|e| MathError::at(msg(format!("LibTorch: {e}")), record))
    }

    /// The value of one operand.
    pub fn operand(&mut self, o: &OperandRef) -> Result<Tensor, MathError> {
        let (field, entity, id) = match &o.operand {
            Operand::Transformation(t) => return self.transformation(t),
            Operand::Enum(e) => {
                return Err(MathError::new(msg(format!("the enum operand {e} has no value"))));
            }
            Operand::Parameter(p) => ("resultParameterId", "", p),
            Operand::Vector(v) => ("resultVectorId", "moqui.math.Vector", v),
            Operand::Matrix(m) => ("resultMatrixId", "moqui.math.Matrix", m),
            Operand::Tensor(t) => ("resultTensorId", "moqui.math.Tensor", t),
        };
        if let Some(v) = self.arguments.get(id) {
            return Ok(v.shallow_clone());
        }
        if let Some(t) = self.producer(field, id) {
            let computed = !entity.is_empty()
                || self
                    .view
                    .symbol_of_record(id)
                    .is_some_and(|s| s.kind == SymbolKind::Computed);
            if computed {
                return self.transformation(&t);
            }
        }
        if entity.is_empty() {
            let v = self.view.parameter_value(id)?;
            return scalar(v)
                .and_then(|x| x.f_to_kind(self.kind))
                .map_err(|e| MathError::at(msg(format!("LibTorch: {e}")), id));
        }
        let data = self.view.array_value(entity, id)?;
        self.torch(&data, id)
    }

    fn role(ops: &[OperandRef], pred: impl Fn(&str) -> bool) -> Option<&OperandRef> {
        ops.iter().find(|o| pred(&o.role))
    }

    /// Every value of a parameter given once per element of a tuple, in the order of the operands (2-bis d).
    fn params(&self, ops: &[OperandRef], def: &str) -> Result<Vec<i64>, MathError> {
        let mut out = Vec::new();
        for o in ops {
            if let Operand::Parameter(p) = &o.operand
                && self.view.parameter_def(p) == Some(def)
            {
                out.push(self.view.parameter_value(p)? as i64);
            }
        }
        Ok(out)
    }

    fn param(&self, ops: &[OperandRef], def: &str) -> Result<Option<f64>, MathError> {
        for o in ops {
            if let Operand::Parameter(p) = &o.operand
                && self.view.parameter_def(p) == Some(def)
            {
                return self.view.parameter_value(p).map(Some);
            }
        }
        Ok(None)
    }

    /// The value of `function` with the `TotArgument`s in the place of its `TotVariable`s; without variables, the
    /// value itself (`b ≔ s`).
    fn function_value(&mut self, id: &str, function: &OperandRef, ops: &[OperandRef]) -> Result<Tensor, MathError> {
        let with = |role: &str| ops.iter().filter(|o| o.role == role).collect::<Vec<_>>();
        let (variables, arguments) = (with("TotVariable"), with("TotArgument"));
        if variables.len() != arguments.len() {
            return Err(MathError::coded(
                "E010",
                msg(format!(
                    "Transformation {id} (TtFunctionValue): {} variables and {} arguments",
                    variables.len(),
                    arguments.len()
                )),
                id,
            ));
        }
        if variables.is_empty() {
            return self.operand(function);
        }
        let mut values = HashMap::new();
        for (v, a) in variables.into_iter().zip(arguments) {
            let (Operand::Parameter(r) | Operand::Vector(r) | Operand::Matrix(r) | Operand::Tensor(r)) = &v.operand
            else {
                return Err(MathError::at(
                    msg(format!("Transformation {id}: a variable is the record of a symbol")),
                    id,
                ));
            };
            values.insert(r.clone(), self.operand(a)?);
        }
        // the rule is computed apart: what it gives depends on these values; the arguments of a function around this
        // one still hold for the symbols that are not its variables
        let cache = std::mem::take(&mut self.cache);
        let around = self
            .arguments
            .iter()
            .map(|(r, v)| (r.clone(), v.shallow_clone()))
            .collect();
        self.arguments.extend(values);
        let value = self.operand(function);
        (self.cache, self.arguments) = (cache, around);
        value
    }

    fn node(&mut self, id: &str) -> Result<Tensor, MathError> {
        let attrs = self
            .view
            .transformation(id)
            .ok_or_else(|| MathError::at(msg(format!("{id} not found")), id))?;
        let op = attrs.get("transformationTypeEnumId").cloned().unwrap_or_default();
        let ops: Vec<OperandRef> = self.view.operands(id).to_vec();
        let left = Self::role(&ops, |r| r.contains("Left")).cloned();
        let right = Self::role(&ops, |r| r.contains("Right")).cloned();
        let single = Self::role(&ops, |r| r == "TotSingle").cloned();
        let need = |o: Option<OperandRef>, what: &str| {
            o.ok_or_else(|| MathError::at(msg(format!("{op}: the operand {what} is missing")), id))
        };
        // shapes that do not fit the operation (Language.md 10)
        let shape_err =
            |problem: String| MathError::coded("E014", msg(format!("Transformation {id} ({op}): {problem}")), id);
        // what LibTorch refuses after the checks: its own message, at the transformation
        let lt = |e: TchError| MathError::at(msg(format!("Transformation {id} ({op}): LibTorch: {e}")), id);
        let fits = |a: &Tensor, b: &Tensor| {
            broadcast_shape(&shape(a), &shape(b))
                .map(drop)
                .map_err(|_| shape_err(format!("shapes {:?} and {:?} do not fit", shape(a), shape(b))))
        };
        match op.as_str() {
            "TtTensorAdd" | "TtTensorSub" | "TtTensorMul" | "TtTensorDiv" => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                fits(&a, &b)?;
                match op.as_str() {
                    "TtTensorAdd" => a.f_add(&b),
                    "TtTensorSub" => a.f_sub(&b),
                    "TtTensorMul" => a.f_mul(&b),
                    _ => a.f_div(&b),
                }
                .map_err(lt)
            }
            "TtFunctionValue" => {
                let function = need(single, "TotSingle")?;
                self.function_value(id, &function, &ops)
            }
            "TtTensorNeg" | "TtTensorSqrt" | "TtTensorExp" | "TtTensorLog" | "TtTensorCos" | "TtTensorSin"
            | "TtTensorTanh" | "TtTensorAbs" | "TtTensorReLu" | "TtTensorSilu" | "TtTensorSigmoid" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                match op.as_str() {
                    "TtTensorNeg" => a.f_neg(),
                    "TtTensorSqrt" => a.f_sqrt(),
                    "TtTensorExp" => a.f_exp(),
                    "TtTensorLog" => a.f_log(),
                    "TtTensorCos" => a.f_cos(),
                    "TtTensorSin" => a.f_sin(),
                    "TtTensorTanh" => a.f_tanh(),
                    "TtTensorAbs" => a.f_abs(),
                    "TtTensorReLu" => a.f_relu(),
                    "TtTensorSilu" => a.f_silu(),
                    _ => a.f_sigmoid(),
                }
                .map_err(lt)
            }
            // `a^b` with an exponent that is not a number (Language.md 8.4)
            "TtTensorPow" if left.is_some() => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                fits(&a, &b)?;
                a.f_pow(&b).map_err(lt)
            }
            "TtTensorPow" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let p = self.param(&ops, "PowExponent")?.ok_or_else(|| {
                    MathError::coded(
                        "E010",
                        msg(format!(
                            "Transformation {id} (TtTensorPow): the parameter PowExponent is missing"
                        )),
                        id,
                    )
                })?;
                a.f_pow_tensor_scalar(p).map_err(lt)
            }
            "TtTensorGelu" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let approximate = self.setting(&ops, id, &op, "GeluApproximate")?;
                a.f_gelu(if approximate as i64 == 0 { "none" } else { "tanh" })
                    .map_err(lt)
            }
            // phase 3, 2-bis a: element-wise functions (Language.md 8.4)
            "TtTensorTan" | "TtTensorSinh" | "TtTensorCosh" | "TtTensorAcos" | "TtTensorAsin" | "TtTensorAtan"
            | "TtTensorAcosh" | "TtTensorAsinh" | "TtTensorAtanh" | "TtTensorErf" | "TtTensorExpm1"
            | "TtTensorLog1p" | "TtTensorLog2" | "TtTensorLog10" | "TtTensorCeil" | "TtTensorFloor"
            | "TtTensorTrunc" | "TtTensorRound" | "TtTensorSign" | "TtTensorReciprocal" | "TtTensorRsqrt" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                match op.as_str() {
                    "TtTensorTan" => a.f_tan(),
                    "TtTensorSinh" => a.f_sinh(),
                    "TtTensorCosh" => a.f_cosh(),
                    "TtTensorAcos" => a.f_acos(),
                    "TtTensorAsin" => a.f_asin(),
                    "TtTensorAtan" => a.f_atan(),
                    "TtTensorAcosh" => a.f_acosh(),
                    "TtTensorAsinh" => a.f_asinh(),
                    "TtTensorAtanh" => a.f_atanh(),
                    "TtTensorErf" => a.f_erf(),
                    "TtTensorExpm1" => a.f_expm1(),
                    "TtTensorLog1p" => a.f_log1p(),
                    "TtTensorLog2" => a.f_log2(),
                    "TtTensorLog10" => a.f_log10(),
                    "TtTensorCeil" => a.f_ceil(),
                    "TtTensorFloor" => a.f_floor(),
                    "TtTensorTrunc" => a.f_trunc(),
                    "TtTensorRound" => a.f_round(),
                    "TtTensorSign" => a.f_sign(),
                    "TtTensorReciprocal" => a.f_reciprocal(),
                    _ => a.f_rsqrt(),
                }
                .map_err(lt)
            }
            "TtTensorClamp" | "TtTensorHardTanh" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let (lo, hi) = if op == "TtTensorClamp" {
                    (self.param(&ops, "ClampLower")?, self.param(&ops, "ClampUpper")?)
                } else {
                    (
                        Some(self.setting(&ops, id, &op, "HardTanhLower")?),
                        Some(self.setting(&ops, id, &op, "HardTanhUpper")?),
                    )
                };
                match (lo, hi) {
                    (Some(l), Some(h)) => a.f_clamp(l, h),
                    (Some(l), None) => a.f_clamp_min(l),
                    (None, Some(h)) => a.f_clamp_max(h),
                    (None, None) => Ok(a.shallow_clone()),
                }
                .map_err(lt)
            }
            // x for x > 0, else α(eˣ − 1) and αx: LibTorch's elu and leaky_relu take no α through tch
            "TtTensorElu" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let alpha = self.setting(&ops, id, &op, "EluAlpha")?;
                let neg = a
                    .f_clamp_max(0.0)
                    .and_then(|n| n.f_expm1())
                    .and_then(|n| n.f_mul_scalar(alpha));
                a.f_clamp_min(0.0)
                    .and_then(|p| neg.and_then(|n| p.f_add(&n)))
                    .map_err(lt)
            }
            "TtTensorSelu" => self.operand(&need(single, "TotSingle")?)?.f_selu().map_err(lt),
            "TtTensorMish" => self.operand(&need(single, "TotSingle")?)?.f_mish().map_err(lt),
            "TtTensorHardSigmoid" => self.operand(&need(single, "TotSingle")?)?.f_hardsigmoid().map_err(lt),
            // torch counts a vector as one channel: its slopes, one for each element, go on a row of one
            "TtTensorPRelu" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let w = ops
                    .iter()
                    .find(|o| o.role.starts_with("TotKernel"))
                    .cloned()
                    .ok_or_else(|| shape_err("PReLU has no weight".into()))?;
                let w = self.operand(&w)?.f_reshape([-1i64].as_slice()).map_err(lt)?;
                if x.dim() == 1 && w.numel() > 1 {
                    x.f_unsqueeze(0).and_then(|r| r.f_prelu(&w)).and_then(|r| r.f_squeeze_dim(0)).map_err(lt)
                } else {
                    x.f_prelu(&w).map_err(lt)
                }
            }
            "TtTensorSwiGlu" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let halves = x.f_chunk(2, -1).map_err(lt)?;
                if halves.len() != 2 || x.size().last().is_none_or(|n| n % 2 == 1) {
                    return Err(shape_err(format!("swiglu cuts the last axis of shape {:?} in two halves", shape(&x))));
                }
                halves[0].f_silu().and_then(|a| a.f_mul(&halves[1])).map_err(lt)
            }
            "TtTensorWindows" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let d = axis_at(self.setting(&ops, id, &op, "WindowsDim")?, a.dim(), "WindowsDim").map_err(shape_err)?;
                let (length, step) = (self.setting(&ops, id, &op, "WindowsLength")?, self.setting(&ops, id, &op, "WindowsStep")?);
                let size = a.size()[d as usize];
                if length < 1.0 || step < 1.0 || length as i64 > size {
                    return Err(shape_err(format!("windows of {length} elements, one every {step}, along an axis of length {size}")));
                }
                a.f_unfold(d, length as i64, step as i64).and_then(|t| t.f_contiguous()).map_err(lt)
            }
            "TtTensorStack" => {
                let mut items = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    items.push(self.operand(o)?);
                }
                let rank = items.first().map_or(0, |t| t.dim());
                let axis = axis_at(self.setting(&ops, id, &op, "StackDim")?, rank + 1, "StackDim").map_err(shape_err)?;
                Tensor::f_stack(&items, axis).map_err(lt)
            }
            "TtTensorRoll" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let shifts = self.params(&ops, "RollShift")?;
                let mut dims = Vec::new();
                for d in self.params(&ops, "RollDim")? {
                    dims.push(axis_at(d as f64, a.dim(), "RollDim").map_err(shape_err)?);
                }
                a.f_roll(&shifts[..], &dims[..]).map_err(lt)
            }
            // the classes from 1, in 𝔹 from 0, held from 0 as torch
            "TtTensorFull" => {
                let c = self.operand(&need(single, "TotSingle")?)?;
                let to = self.params(&ops, "FullShape")?;
                if c.numel() != 1 {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: full fills with one number, not ${count}", id, count = c.numel()), id));
                }
                if c.requires_grad() {
                    c.f_reshape([0i64; 0].as_slice()).and_then(|t| t.f_expand(to.as_slice(), false)).and_then(|t| t.f_contiguous()).map_err(lt)
                } else {
                    let v = from_torch(&c).map_err(lt)?.data[0];
                    Tensor::f_full(to.as_slice(), v, (self.kind, tch::Device::Cpu)).map_err(lt)
                }
            }
            "TtTensorArange" => {
                let start = self.setting(&ops, id, &op, "ArangeStart")?;
                let end = self.setting(&ops, id, &op, "ArangeEnd")?;
                let step = self.setting(&ops, id, &op, "ArangeStep")?;
                let count = ((end - start) / step).ceil();
                if step == 0.0 || !count.is_finite() || count < 1.0 {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id}: arange from ${start} to ${end} with step ${step} has no number", id, start, end, step),
                        id,
                    ));
                }
                Tensor::f_arange_start_step(start, end, step, (tch::Kind::Double, tch::Device::Cpu))
                    .and_then(|t| t.f_to_kind(self.kind))
                    .map_err(lt)
            }
            "TtTensorMeshgrid" => {
                let mut vectors = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    vectors.push(self.operand(o)?);
                }
                let output = self.setting(&ops, id, &op, "MeshgridOutput")? as usize;
                let xy = ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "MgiXy"));
                if let Some(v) = vectors.iter().find(|v| v.dim() != 1) {
                    return Err(MathError::coded("E014", text!("Transformation ${id}: meshgrid takes vectors, not shape ${shape}", id, shape = format!("{:?}", v.size())), id));
                }
                if output >= vectors.len() {
                    return Err(MathError::coded(
                        "E014",
                        text!("Transformation ${id}: meshgrid of ${count} vectors has no grid ${output}", id, count = vectors.len(), output = output + 1),
                        id,
                    ));
                }
                let mut grids = Tensor::f_meshgrid_indexing(&vectors, if xy { "xy" } else { "ij" }).map_err(lt)?;
                grids.swap_remove(output).f_contiguous().map_err(lt)
            }
            "TtTensorToDtype" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let dtype = ops
                    .iter()
                    .find_map(|o| match &o.operand {
                        Operand::Enum(e) if o.role == "TotEnumValue" && e.starts_with("Tdt") => Some(e.clone()),
                        _ => None,
                    })
                    .ok_or_else(|| MathError::coded("E010", text!("Transformation ${id}: to_dtype without its type", id), id))?;
                // F16 and BF16 from the value already rounded to F32, as torch converts a float64
                let floating = |k: tch::Kind| {
                    x.f_to_kind(tch::Kind::Float)
                        .and_then(|t| if k == tch::Kind::Float { Ok(t) } else { t.f_to_kind(k) })
                        .and_then(|t| t.f_to_kind(self.kind))
                        .map_err(lt)
                };
                let whole = |k: tch::Kind| {
                    let host = from_torch(&x).map_err(lt)?;
                    if let Some(bad) = host.data.iter().find(|v| math_engines::eval::to_dtype(**v, &dtype).is_none()) {
                        return Err(MathError::coded(
                            "E014",
                            text!("Transformation ${id}: ${value} is not a value of ${dtype}", id, value = bad.to_string(), dtype = dtype.trim_start_matches("Tdt")),
                            id,
                        ));
                    }
                    // toward zero, a value of the type: its derivative is 0
                    x.f_detach().and_then(|t| t.f_to_kind(k)).and_then(|t| t.f_to_kind(self.kind)).map_err(lt)
                };
                match dtype.as_str() {
                    "TdtF64" => Ok(x),
                    "TdtF32" => floating(tch::Kind::Float),
                    "TdtF16" => floating(tch::Kind::Half),
                    "TdtBF16" => floating(tch::Kind::BFloat16),
                    // U32 is held as Int64: its values, checked above, are the same
                    "TdtI64" | "TdtU32" => whole(tch::Kind::Int64),
                    "TdtI32" => whole(tch::Kind::Int),
                    "TdtU8" => whole(tch::Kind::Uint8),
                    other => Err(MathError::coded("E014", text!("Transformation ${id}: ${dtype} is not an element type", id, dtype = other), id)),
                }
            }
            "TtRandom" => {
                let scalar = |t: &Tensor| -> Result<f64, MathError> {
                    let host = from_torch(t).map_err(lt)?;
                    Ok(match host.data.as_slice() {
                        [v] => *v,
                        _ => f64::NAN,
                    })
                };
                let seed = scalar(&self.operand(&need(single, "TotSingle")?)?)?;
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
                    .map(|p| from_torch(p).map(|h| (h.shape, h.data)).map_err(lt))
                    .collect::<Result<Vec<_>, _>>()?;
                let shape: Vec<usize> = self.params(&ops, "RandomShape")?.iter().map(|n| (*n).max(0) as usize).collect();
                let refused = |m: Text| MathError::coded("E014", m, id);
                let drawn = math_engines::probability::random_draws(&kind, &host, &shape, seed, stream).map_err(refused)?;
                if let Some(other) = self.view.draws_from(seed as u64, stream as u64, id) {
                    return Err(refused(text!(
                        "the seed ${seed} with the stream ${stream} is also that of ${other}: the two would draw the same numbers, give each its `stream`",
                        seed = seed as u64,
                        stream = stream as u64,
                        other
                    )));
                }
                let to: Vec<i64> = drawn.shape.iter().map(|n| *n as i64).collect();
                let shaped = |data: &[f64]| Tensor::f_from_slice(data).and_then(|t| t.f_reshape(to.as_slice())).and_then(|t| t.f_to_kind(self.kind));
                let mut out = shaped(&drawn.values).map_err(lt)?;
                // the draws stay the same; a parameter that is computed gives them its derivative: p − p detached is 0
                for (p, partial) in parameters.iter().zip(drawn.partials) {
                    if !p.requires_grad() {
                        continue;
                    }
                    let partial = partial.map_err(refused)?;
                    out = p
                        .f_expand(to.as_slice(), false)
                        .and_then(|e| e.f_detach().and_then(|d| e.f_sub(&d)))
                        .and_then(|delta| shaped(&partial).and_then(|slope| delta.f_mul(&slope)))
                        .and_then(|term| out.f_add(&term))
                        .map_err(lt)?;
                }
                Ok(out)
            }
            // 2-bis e: the gated delta rule token by token, with LibTorch's operations (Language.md 8.4)
            "TtGatedDeltaNet" => {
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
                        None => return Err(MathError::at(msg(format!("{op}: the operand {r} is missing")), id)),
                    });
                }
                let s0 = given.pop().flatten();
                let all: Vec<Tensor> = given.into_iter().flatten().collect();
                let [q, k, v, b, a, d, decay, z, w]: [Tensor; 9] = all.try_into().map_err(|_| MathError::at(msg(format!("{op}: an operand is missing")), id))?;
                let silu = !ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "GdgSigmoid"));
                let state_out = ops.iter().any(|o| matches!(&o.operand, Operand::Enum(e) if e == "RoState"));
                let qs = shape(&q);
                let (t, hk, width) = match qs.as_slice() {
                    [t, h, d] => (*t, *h, *d),
                    _ => (0, 0, 0),
                };
                let hv = shape(&v).get(1).copied().unwrap_or(0);
                let fits = width > 0
                    && hk > 0
                    && hv % hk == 0
                    && shape(&k) == qs
                    && shape(&v) == [t, hv, width]
                    && shape(&z) == [t, hv, width]
                    && shape(&b) == [t, hv]
                    && shape(&a) == [t, hv]
                    && shape(&d) == [hv]
                    && shape(&decay) == [hv]
                    && shape(&w) == [width]
                    && s0.as_ref().is_none_or(|s| shape(s) == [hv, width, width]);
                if !fits {
                    let shapes: Vec<String> = [&q, &k, &v, &b, &a, &d, &decay, &z, &w].iter().map(|x| format!("{:?}", shape(x))).collect();
                    return Err(MathError::coded(
                        "E014",
                        text!(
                            "`${operation}`: operands of shapes ${shapes} are not q, k ∈ ℝ^{T×H_k×D}, v, z ∈ ℝ^{T×H_v×D}, b, a ∈ ℝ^{T×H_v}, d, A ∈ ℝ^{H_v}, w ∈ ℝ^D and S₀ ∈ ℝ^{H_v×D×D}, H_v a multiple of H_k",
                            operation = op.as_str(),
                            shapes = shapes.join(", ")
                        ),
                        id,
                    ));
                }
                let eps = self.setting(&ops, id, &op, "GatedDeltaEps")?;
                let scale = self.param(&ops, "GatedDeltaScale")?.unwrap_or(1.0 / (width as f64).sqrt());
                if eps <= 0.0 || scale <= 0.0 {
                    return Err(MathError::coded("E014", text!("`${operation}`: `eps` and `scale` are greater than 0", operation = op.as_str()), id));
                }
                let kind = self.kind;
                (|| -> Result<Tensor, TchError> {
                    let heads = Tensor::f_from_slice(&(0..hv).map(|h| (h % hk) as i64).collect::<Vec<_>>())?.f_to_device(q.device())?;
                    let unit = |x: &Tensor| -> Result<Tensor, TchError> {
                        x.f_div(&x.f_square()?.f_sum_dim_intlist(1, true, kind)?.f_add_scalar(eps)?.f_sqrt()?)
                    };
                    let mut st = match &s0 {
                        Some(s) => s.shallow_clone(),
                        None => Tensor::f_zeros([hv as i64, width as i64, width as i64], (kind, q.device()))?,
                    };
                    let mut outs = Vec::with_capacity(t);
                    for ti in 0..t as i64 {
                        let qh = unit(&q.f_select(0, ti)?.f_index_select(0, &heads)?)?;
                        let kk = unit(&k.f_select(0, ti)?.f_index_select(0, &heads)?)?;
                        let beta = b.f_select(0, ti)?.f_sigmoid()?;
                        // exp(softplus(a + d) · A), softplus as (x + |x|)/2 + ln(1 + e^{−|x|})
                        let x = a.f_select(0, ti)?.f_add(&d)?;
                        let m = x.f_abs()?;
                        let softplus = x.f_add(&m)?.f_mul_scalar(0.5)?.f_add(&m.f_neg()?.f_exp()?.f_log1p()?)?;
                        let gamma = softplus.f_mul(&decay)?.f_exp()?;
                        st = st.f_mul(&gamma.f_reshape([hv as i64, 1, 1])?)?;
                        let ks = st.f_mul(&kk.f_unsqueeze(2)?)?.f_sum_dim_intlist(1, false, kind)?;
                        let delta = v.f_select(0, ti)?.f_sub(&ks)?.f_mul(&beta.f_unsqueeze(1)?)?;
                        st = st.f_add(&kk.f_unsqueeze(2)?.f_mul(&delta.f_unsqueeze(1)?)?)?;
                        let o = st.f_mul(&qh.f_unsqueeze(2)?)?.f_sum_dim_intlist(1, false, kind)?.f_mul_scalar(scale)?;
                        let rms = o.f_square()?.f_mean_dim(1, true, kind)?.f_add_scalar(eps)?.f_sqrt()?;
                        let zt = z.f_select(0, ti)?;
                        let gate = if silu { zt.f_mul(&zt.f_sigmoid()?)? } else { zt.f_sigmoid()? };
                        outs.push(o.f_div(&rms)?.f_mul(&w.f_unsqueeze(0)?)?.f_mul(&gate)?);
                    }
                    if state_out { Ok(st) } else { Tensor::f_stack(&outs, 0) }
                })()
                .map_err(lt)
            }
            // 2-bis e: the states of every step, one lstm_cell or gru_cell of LibTorch at a time (Language.md 8.4)
            "TtLstm" | "TtGru" => {
                let lstm = op == "TtLstm";
                let gates = if lstm { 4 } else { 3 };
                let find = |r: &str| {
                    ops.iter()
                        .find(|o| if matches!(r, "TotKernel" | "TotBias") { o.role.starts_with(r) } else { o.role == r })
                        .cloned()
                };
                let x = self.operand(&need(single, "TotSingle")?)?;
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
                let (xs, ws, us) = (shape(&x), shape(&w), shape(&u));
                let rank = xs.len();
                let h = if us.len() == 2 { us[1] } else { 0 };
                let i = xs.last().copied().unwrap_or(0);
                let n = if rank == 3 { xs[0] } else { 1 };
                let gh = gates * h;
                let state_fits = |s: &Option<Tensor>| s.as_ref().is_none_or(|t| shape(t) == [h] || (rank == 3 && shape(t) == [n, h]));
                if !(2..=3).contains(&rank)
                    || h == 0
                    || us != [gh, h]
                    || ws != [gh, i]
                    || [&b, &bu].iter().any(|v| v.as_ref().is_some_and(|t| shape(t) != [gh]))
                    || !state_fits(&h0)
                    || !state_fits(&c0)
                    || (!lstm && (cells || c0.is_some()))
                {
                    return Err(MathError::coded(
                        "E014",
                        text!(
                            "`${operation}`: x of shape ${x}, W of shape ${w}, U of shape ${u}: not x ∈ ℝ^{L×I} or ℝ^{N×L×I}, W ∈ ℝ^{${gates}H×I}, U ∈ ℝ^{${gates}H×H}, the biases of ${gates}H elements and the states of H or N × H",
                            operation = op.as_str(),
                            x = format!("{xs:?}"),
                            w = format!("{ws:?}"),
                            u = format!("{us:?}"),
                            gates
                        ),
                        id,
                    ));
                }
                let kind = self.kind;
                (|| -> Result<Tensor, TchError> {
                    let both = [n as i64, h as i64];
                    let start = |s: &Option<Tensor>| -> Result<Tensor, TchError> {
                        match s {
                            Some(t) if t.dim() == 1 => t.f_unsqueeze(0)?.f_expand(both, false),
                            Some(t) => Ok(t.shallow_clone()),
                            None => Tensor::f_zeros(both, (kind, x.device())),
                        }
                    };
                    let sequence = if rank == 2 { x.f_unsqueeze(0)? } else { x.shallow_clone() };
                    let (mut hs, mut cs) = (start(&h0)?, start(&c0)?);
                    let mut steps = Vec::with_capacity(xs[rank - 2]);
                    for t in 0..xs[rank - 2] {
                        let at = sequence.f_select(1, t as i64)?;
                        if lstm {
                            (hs, cs) = at.f_lstm_cell(&[&hs, &cs], &w, &u, b.as_ref(), bu.as_ref())?;
                            steps.push(if cells { cs.shallow_clone() } else { hs.shallow_clone() });
                        } else {
                            hs = at.f_gru_cell(&hs, &w, &u, b.as_ref(), bu.as_ref())?;
                            steps.push(hs.shallow_clone());
                        }
                    }
                    let out = Tensor::f_stack(&steps, 1)?;
                    if rank == 2 { out.f_squeeze_dim(0) } else { Ok(out) }
                })()
                .map_err(lt)
            }
            // M4: softmax((x + g) / τ) with the Gumbel draws g = −ln E of the reference executor (Language.md 8.4)
            "TtGumbelSoftmax" => {
                let scalar = |t: &Tensor| -> Result<f64, MathError> {
                    let host = from_torch(t).map_err(lt)?;
                    Ok(match host.data.as_slice() {
                        [v] => *v,
                        _ => f64::NAN,
                    })
                };
                let refused = |m: Text| MathError::coded("E014", m, id);
                let x = self.operand(&need(single, "TotSingle")?)?;
                let seed = scalar(&self.operand(&need(ops.iter().find(|o| o.role == "TotSeed").cloned(), "TotSeed")?)?)?;
                let stream = match ops.iter().find(|o| o.role == "TotStream") {
                    Some(o) => scalar(&self.operand(o)?)?,
                    None => 0.0,
                };
                let tau = self.setting(&ops, id, &op, "GumbelTemperature")?;
                let hard = self.setting(&ops, id, &op, "GumbelHard")? != 0.0;
                if tau <= 0.0 || !tau.is_finite() {
                    return Err(refused(text!("`${operation}`: `temperature = ${value}` is not greater than 0", operation = op.as_str(), value = tau)));
                }
                let flat = if x.dim() == 0 { x.f_reshape([1]).map_err(lt)? } else { x.shallow_clone() };
                let d = axis_at(self.setting(&ops, id, &op, "SoftmaxDim")?, flat.dim(), "SoftmaxDim").map_err(shape_err)?;
                let shp = shape(&flat);
                let drawn = math_engines::probability::random_draws("DkExponential", &[(Vec::new(), vec![1.0])], &shp, seed, stream)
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
                    return Err(refused(text!("`${operation}`: a draw of the Gumbel distribution is not a number", operation = op.as_str())));
                }
                let to: Vec<i64> = shp.iter().map(|n| *n as i64).collect();
                let kind = self.kind;
                let out = (|| -> Result<Tensor, TchError> {
                    let g = Tensor::f_from_slice(&g)?.f_reshape(to.as_slice())?.f_to_kind(kind)?;
                    let soft = flat.f_add(&g)?.f_div_scalar(tau)?.f_softmax(d, kind)?;
                    if !hard {
                        return Ok(soft);
                    }
                    // one-hot at the largest soft value, the first on a tie, with the derivative of the soft value
                    let top = soft.f_argmax(d, true)?;
                    let one_hot = soft.f_zeros_like()?.f_scatter_value(d, &top, 1.0)?;
                    soft.f_sub(&soft.f_detach()?)?.f_add(&one_hot)
                })()
                .map_err(lt)?;
                if x.dim() == 0 { out.f_reshape(Vec::<i64>::new()).map_err(lt) } else { Ok(out) }
            }
            "TtTensorOneHot" => {
                let y_ref = need(single, "TotSingle")?;
                let first = if self.view.is_boolean(&y_ref.operand) { 0.0 } else { 1.0 };
                let y = self.operand(&y_ref)?;
                let classes = self.setting(&ops, id, &op, "OneHotClasses")?;
                let host = from_torch(&y).map_err(lt)?;
                if let Some(bad) = host.data.iter().find(|k| k.fract() != 0.0 || **k < first || **k >= first + classes) {
                    return Err(MathError::coded(
                        "E019",
                        text!(
                            "Transformation ${id} (TtTensorOneHot): ${bad} is not a class, from ${first} to ${last}",
                            id,
                            bad = bad.to_string(),
                            first = first,
                            last = first + classes - 1.0
                        ),
                        id,
                    ));
                }
                y.f_sub_scalar(first)
                    .and_then(|t| t.f_to_kind(tch::Kind::Int64))
                    .and_then(|t| t.f_one_hot(classes as i64))
                    .and_then(|t| t.f_to_kind(self.kind))
                    .map_err(lt)
            }
            "TtTensorLeakyReLu" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let slope = self.setting(&ops, id, &op, "LeakyReluNegativeSlope")?;
                let neg = a.f_clamp_max(0.0).and_then(|n| n.f_mul_scalar(slope));
                a.f_clamp_min(0.0)
                    .and_then(|p| neg.and_then(|n| p.f_add(&n)))
                    .map_err(lt)
            }
            "TtTensorAtan2" | "TtTensorFmod" | "TtTensorRemainder" | "TtTensorMaximum" | "TtTensorMinimum" => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                fits(&a, &b)?;
                match op.as_str() {
                    "TtTensorAtan2" => a.f_atan2(&b),
                    "TtTensorFmod" => a.f_fmod_tensor(&b),
                    "TtTensorRemainder" => a.f_remainder_tensor(&b),
                    "TtTensorMaximum" => a.f_maximum(&b),
                    _ => a.f_minimum(&b),
                }
                .map_err(lt)
            }
            // phase 3, 2-bis b: booleans are LibTorch's `bool` tensors (Language.md 8.4)
            "TtTensorEq" | "TtTensorNe" | "TtTensorLt" | "TtTensorLe" | "TtTensorGt" | "TtTensorGe"
            | "TtTensorLogicalAnd" | "TtTensorLogicalOr" | "TtTensorLogicalXor" => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                fits(&a, &b)?;
                match op.as_str() {
                    "TtTensorEq" => a.f_eq_tensor(&b),
                    "TtTensorNe" => a.f_ne_tensor(&b),
                    "TtTensorLt" => a.f_lt_tensor(&b),
                    "TtTensorLe" => a.f_le_tensor(&b),
                    "TtTensorGt" => a.f_gt_tensor(&b),
                    "TtTensorGe" => a.f_ge_tensor(&b),
                    "TtTensorLogicalAnd" => a.f_logical_and(&b),
                    "TtTensorLogicalOr" => a.f_logical_or(&b),
                    _ => a.f_logical_xor(&b),
                }
                .map_err(lt)
            }
            "TtTensorLogicalNot" | "TtTensorIsNan" | "TtTensorIsInf" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                match op.as_str() {
                    "TtTensorLogicalNot" => a.f_logical_not(),
                    "TtTensorIsNan" => a.f_isnan(),
                    _ => a.f_isinf(),
                }
                .map_err(lt)
            }
            "TtTensorIndicator" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                a.f_to_kind(self.kind).map_err(lt)
            }
            // the bits of integers, held as the run's type: `int64` for the operation, then back
            "TtTensorBitwiseAnd" | "TtTensorBitwiseOr" | "TtTensorBitwiseXor" | "TtTensorBitwiseNot" => {
                let a = self.operand(&need(
                    if op == "TtTensorBitwiseNot" { single } else { left },
                    "TotLeft",
                )?)?;
                let b = if op == "TtTensorBitwiseNot" {
                    None
                } else {
                    let b = self.operand(&need(right, "TotRight")?)?;
                    fits(&a, &b)?;
                    Some(b)
                };
                let booleans = a.kind() == Kind::Bool;
                let int = |t: &Tensor| -> Result<Tensor, MathError> {
                    if booleans {
                        return Ok(t.shallow_clone());
                    }
                    let whole = t
                        .f_eq_tensor(&t.f_trunc().map_err(lt)?)
                        .and_then(|w| w.f_all())
                        .map_err(lt)?;
                    if whole.f_int64_value(&[]).map_err(lt)? == 0 {
                        return Err(MathError::at(
                            msg(format!(
                                "Transformation {id} ({op}): an operation on bits of a value that is not an integer"
                            )),
                            id,
                        ));
                    }
                    t.f_to_kind(Kind::Int64).map_err(lt)
                };
                let x = int(&a)?;
                let r = match (op.as_str(), &b) {
                    ("TtTensorBitwiseNot", _) => x.f_bitwise_not(),
                    (_, Some(b)) => {
                        let y = int(b)?;
                        match op.as_str() {
                            "TtTensorBitwiseAnd" => x.f_bitwise_and_tensor(&y),
                            "TtTensorBitwiseOr" => x.f_bitwise_or_tensor(&y),
                            _ => x.f_bitwise_xor_tensor(&y),
                        }
                    }
                    _ => unreachable!("a binary operation has its right operand"),
                }
                .map_err(lt)?;
                if booleans {
                    Ok(r)
                } else {
                    r.f_to_kind(self.kind).map_err(lt)
                }
            }
            "TtTensorWhere" => {
                let c = Self::role(&ops, |r| r == "TotCondition").cloned();
                let c = self.operand(&need(c, "TotCondition")?)?;
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                fits(&c, &a)?;
                fits(&a, &b)?;
                a.f_where_self(&c, &b).map_err(lt)
            }
            // `(a, b, …)`: the elements of the items in order (Language.md 8.4)
            // phase 3, 2-bis d: shape (Language.md 8.4), the parameters held 0-based
            "TtTensorConcat" if self.param(&ops, "CatDim")?.is_some() => {
                let mut items = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    items.push(self.operand(o)?);
                }
                let rank = items.first().map_or(0, |t| t.dim());
                let axis = axis_at(self.param(&ops, "CatDim")?.unwrap_or(0.0), rank, "CatDim").map_err(shape_err)?;
                Tensor::f_cat(&items, axis).map_err(lt)
            }
            "TtTensorSqueeze" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                match self.param(&ops, "SqueezeDim")? {
                    Some(d) => a.f_squeeze_dim(axis_at(d, a.dim(), "SqueezeDim").map_err(shape_err)?),
                    None => a.f_squeeze(),
                }
                .map_err(lt)
            }
            "TtTensorUnsqueeze" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let d = self
                    .param(&ops, "UnsqueezeDim")?
                    .ok_or_else(|| shape_err("the unsqueeze has no UnsqueezeDim".into()))?;
                a.f_unsqueeze(axis_at(d, a.dim() + 1, "UnsqueezeDim").map_err(shape_err)?)
                    .map_err(lt)
            }
            "TtTensorExpand" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let sizes = self.params(&ops, "ExpandSize")?;
                a.f_expand(&sizes[..], false).and_then(|t| t.f_contiguous()).map_err(lt)
            }
            "TtTensorRepeat" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                a.f_repeat(&self.params(&ops, "RepeatCount")?[..]).map_err(lt)
            }
            "TtTensorFlip" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let mut dims = Vec::new();
                for d in self.params(&ops, "FlipDim")? {
                    dims.push(axis_at(d as f64, a.dim(), "FlipDim").map_err(shape_err)?);
                }
                a.f_flip(&dims[..]).map_err(lt)
            }
            "TtTensorPad" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let value = self
                    .param(&ops, "PadValue")?
                    .or_else(|| self.view.default_of("PadValue"))
                    .unwrap_or(0.0);
                a.f_pad(&self.params(&ops, "PadWidth")?[..], "constant", Some(value))
                    .map_err(lt)
            }
            // torch pads k axes in these modes on a batch and a channel axis before them: the other axes are folded
            // into the channel one, and unfolded after
            "TtTensorReflectionPad" | "TtTensorReplicationPad" | "TtTensorCircularPad" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let pad = self.params(&ops, "PadWidth")?;
                let (rank, k) = (a.dim(), pad.len() / 2);
                if pad.len() % 2 == 1 || k == 0 || k > 3 || k > rank {
                    return Err(shape_err(format!(
                        "PadWidth {pad:?} does not fit an operand of rank {rank}"
                    )));
                }
                let dims = a.size();
                let (lead, last) = dims.split_at(rank - k);
                let mut folded = vec![1, lead.iter().product::<i64>()];
                folded.extend_from_slice(last);
                let mode = match op.as_str() {
                    "TtTensorReflectionPad" => "reflect",
                    "TtTensorReplicationPad" => "replicate",
                    _ => "circular",
                };
                let padded = a
                    .f_reshape(&folded[..])
                    .and_then(|t| t.f_pad(&pad[..], mode, None::<f64>))
                    .map_err(lt)?;
                let mut out: Vec<i64> = lead.to_vec();
                out.extend_from_slice(&padded.size()[2..]);
                padded.f_reshape(&out[..]).map_err(lt)
            }
            // phase 3, 2-bis d: indexing (Language.md 8.4), the positions 1-based in the tensors of indices
            "TtTensorGather"
            | "TtTensorIndexSelect"
            | "TtTensorScatter"
            | "TtTensorScatterAdd"
            | "TtTensorScatterReduce"
            | "TtTensorIndexAdd"
            | "TtTensorIndexCopy"
            | "TtTensorIndexFill" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let index = self.operand(&need(Self::role(&ops, |r| r == "TotIndex").cloned(), "TotIndex")?)?;
                let def = match op.as_str() {
                    "TtTensorGather" => "GatherDim",
                    "TtTensorScatter" | "TtTensorScatterAdd" | "TtTensorScatterReduce" => "ScatterDim",
                    _ => "IndexDim",
                };
                let d = self
                    .param(&ops, def)?
                    .ok_or_else(|| shape_err(format!("the {def} is missing")))?;
                let axis = axis_at(d, a.dim(), def).map_err(shape_err)?;
                let at = positions(&index, a.size()[axis as usize]).map_err(shape_err)?;
                let source = match Self::role(&ops, |r| r == "TotSource").cloned() {
                    Some(o) => Some(self.operand(&o)?),
                    None => None,
                };
                let source_of = |s: Option<Tensor>| s.ok_or_else(|| shape_err("the source is missing".into()));
                match op.as_str() {
                    "TtTensorGather" => a.f_gather(axis, &at, false),
                    "TtTensorIndexSelect" => a.f_index_select(axis, &at.f_reshape([-1]).map_err(lt)?),
                    "TtTensorIndexFill" => {
                        let c = self.param(&ops, "IndexFillValue")?.unwrap_or(0.0);
                        a.f_index_fill(axis, &at.f_reshape([-1]).map_err(lt)?, c)
                    }
                    "TtTensorIndexAdd" => a.f_index_add(axis, &at.f_reshape([-1]).map_err(lt)?, &source_of(source)?),
                    "TtTensorIndexCopy" => a.f_index_copy(axis, &at.f_reshape([-1]).map_err(lt)?, &source_of(source)?),
                    "TtTensorScatterReduce" => {
                        let kind = ops.iter().find_map(|o| match &o.operand {
                            Operand::Enum(k) if o.role == "TotEnumValue" => Some(k.clone()),
                            _ => None,
                        });
                        let reduce = match kind.as_deref() {
                            Some("SrkSum") => "sum",
                            Some("SrkProd") => "prod",
                            Some("SrkMean") => "mean",
                            Some("SrkAmax") => "amax",
                            Some("SrkAmin") => "amin",
                            other => return Err(shape_err(format!("reduce {other:?} is not known"))),
                        };
                        let include = self.setting(&ops, id, &op, "ScatterIncludeSelf")? != 0.0;
                        a.f_internal_scatter_reduce(axis, &at, &source_of(source)?, reduce, include)
                    }
                    _ => match (source, self.param(&ops, "ScatterValue")?) {
                        (Some(s), _) if op == "TtTensorScatter" => a.f_scatter(axis, &at, &s),
                        (Some(s), _) => a.f_scatter_add(axis, &at, &s),
                        (None, Some(c)) if op == "TtTensorScatter" => a.f_scatter_value(axis, &at, c),
                        (None, Some(c)) => at
                            .f_ones_like()
                            .and_then(|o| o.f_to_kind(self.kind))
                            .and_then(|o| o.f_mul_scalar(c))
                            .and_then(|s| a.f_scatter_add(axis, &at, &s)),
                        (None, None) => return Err(shape_err("the source is missing".into())),
                    },
                }
                .map_err(lt)
            }
            // V written (added) at the positions (I₁, …, Iₙ) of the first n axes, broadcast together
            "TtTensorIndexPut" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let mut indices = Vec::new();
                for (k, o) in ops.iter().filter(|o| o.role == "TotIndex").enumerate() {
                    let t = self.operand(o)?;
                    if k >= a.dim() {
                        return Err(shape_err(format!(
                            "more index tensors than the rank {} of the operand",
                            a.dim()
                        )));
                    }
                    indices.push(Some(positions(&t, a.size()[k]).map_err(shape_err)?));
                }
                let v = self.operand(&need(Self::role(&ops, |r| r == "TotSource").cloned(), "TotSource")?)?;
                let add = self.setting(&ops, id, &op, "IndexPutAccumulate")? != 0.0;
                a.f_index_put(&indices, &v, add).map_err(lt)
            }
            "TtTensorSelectScatter" | "TtTensorSliceScatter" | "TtTensorDiagonalScatter" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let s = self.operand(&need(Self::role(&ops, |r| r == "TotSource").cloned(), "TotSource")?)?;
                let rank = a.dim();
                let at = |def: &str, this: &Self| -> Result<i64, MathError> {
                    axis_at(this.setting(&ops, id, &op, def)?, rank, def).map_err(shape_err)
                };
                match op.as_str() {
                    "TtTensorSelectScatter" => {
                        let axis = at("SelectDim", self)?;
                        let p = self.setting(&ops, id, &op, "SelectIndex")? as i64;
                        if p >= a.size()[axis as usize] {
                            return Err(shape_err(format!("position {} is outside axis {}", p + 1, axis + 1)));
                        }
                        a.f_select_scatter(&s, axis, p)
                    }
                    "TtTensorSliceScatter" => {
                        let axis = at("SliceDim", self)?;
                        let start = self.setting(&ops, id, &op, "SliceStart")? as i64;
                        let end = self.param(&ops, "SliceEnd")?.map(|e| e as i64);
                        let step = (self.setting(&ops, id, &op, "SliceStep")? as i64).max(1);
                        a.f_slice_scatter(&s, axis, Some(start), end, step)
                    }
                    _ => {
                        let o = self.setting(&ops, id, &op, "DiagonalOffset")? as i64;
                        let (d1, d2) = (at("DiagonalDim1", self)?, at("DiagonalDim2", self)?);
                        a.f_diagonal_scatter(&s, o, d1, d2)
                    }
                }
                .map_err(lt)
            }
            // phase 3, 2-bis e: convolution and pooling over the last k axes (the reference's spatial_family)
            _ if math_engines::eval::spatial_family(&op).is_some() => {
                let (family, k) = math_engines::eval::spatial_family(&op).unwrap_or(("", 0));
                let x = self.operand(&need(single, "TotSingle")?)?;
                let rank = x.dim();
                if rank != k + 1 && rank != k + 2 {
                    return Err(shape_err(format!(
                        "{op} takes an operand with {k} spatial axes after its channels, and a batch axis before them or none: {} or {} axes, not {rank}",
                        k + 1,
                        k + 2
                    )));
                }
                let per_axis = |this: &Self, def: &str, default: Option<i64>| -> Result<Option<Vec<i64>>, MathError> {
                    let v = this.params(&ops, def)?;
                    match v.len() {
                        0 => Ok(default.map(|d| vec![d; k])),
                        1 => Ok(Some(vec![v[0]; k])),
                        m if m == k => Ok(Some(v)),
                        m => Err(shape_err(format!(
                            "{def} takes one value or {k}, one per spatial axis, not {m}"
                        ))),
                    }
                };
                let required =
                    |v: Option<Vec<i64>>, def: &str| v.ok_or_else(|| shape_err(format!("the {def} is missing")));
                match family {
                    "TtConv" => {
                        let w = self.operand(&need(
                            Self::role(&ops, |r| r.starts_with("TotKernel")).cloned(),
                            "TotKernel",
                        )?)?;
                        let b = match Self::role(&ops, |r| r.starts_with("TotBias")).cloned() {
                            Some(o) => Some(self.operand(&o)?),
                            None => None,
                        };
                        let stride = required(per_axis(self, "ConvStride", Some(1))?, "ConvStride")?;
                        let padding = required(per_axis(self, "ConvPadding", Some(0))?, "ConvPadding")?;
                        let dilation = required(per_axis(self, "ConvDilation", Some(1))?, "ConvDilation")?;
                        let groups = self.setting(&ops, id, &op, "ConvGroups")? as i64;
                        match k {
                            1 => x.f_conv1d(&w, b.as_ref(), &stride[..], &padding[..], &dilation[..], groups),
                            2 => x.f_conv2d(&w, b.as_ref(), &stride[..], &padding[..], &dilation[..], groups),
                            _ => x.f_conv3d(&w, b.as_ref(), &stride[..], &padding[..], &dilation[..], groups),
                        }
                        .map_err(lt)
                    }
                    "TtConvTranspose" => {
                        let w = self.operand(&need(
                            Self::role(&ops, |r| r.starts_with("TotKernel")).cloned(),
                            "TotKernel",
                        )?)?;
                        let b = match Self::role(&ops, |r| r.starts_with("TotBias")).cloned() {
                            Some(o) => Some(self.operand(&o)?),
                            None => None,
                        };
                        let stride = required(per_axis(self, "ConvStride", Some(1))?, "ConvStride")?;
                        let padding = required(per_axis(self, "ConvPadding", Some(0))?, "ConvPadding")?;
                        let extra = required(per_axis(self, "ConvOutputPadding", Some(0))?, "ConvOutputPadding")?;
                        let dilation = required(per_axis(self, "ConvDilation", Some(1))?, "ConvDilation")?;
                        let groups = self.setting(&ops, id, &op, "ConvGroups")? as i64;
                        match k {
                            1 => x.f_conv_transpose1d(&w, b.as_ref(), &stride[..], &padding[..], &extra[..], groups, &dilation[..]),
                            2 => x.f_conv_transpose2d(&w, b.as_ref(), &stride[..], &padding[..], &extra[..], groups, &dilation[..]),
                            _ => x.f_conv_transpose3d(&w, b.as_ref(), &stride[..], &padding[..], &extra[..], groups, &dilation[..]),
                        }
                        .map_err(lt)
                    }
                    "TtMaxPool" | "TtAvgPool" => {
                        let kernel = required(per_axis(self, "PoolKernelSize", None)?, "PoolKernelSize")?;
                        let stride = per_axis(self, "PoolStride", None)?.unwrap_or_else(|| kernel.clone());
                        let padding = required(per_axis(self, "PoolPadding", Some(0))?, "PoolPadding")?;
                        let ceil = self.setting(&ops, id, &op, "PoolCeilMode")? != 0.0;
                        if family == "TtMaxPool" {
                            let dilation = required(per_axis(self, "PoolDilation", Some(1))?, "PoolDilation")?;
                            match k {
                                1 => x.f_max_pool1d(&kernel[..], &stride[..], &padding[..], &dilation[..], ceil),
                                2 => x.f_max_pool2d(&kernel[..], &stride[..], &padding[..], &dilation[..], ceil),
                                _ => x.f_max_pool3d(&kernel[..], &stride[..], &padding[..], &dilation[..], ceil),
                            }
                            .map_err(lt)
                        } else {
                            let include = self.setting(&ops, id, &op, "PoolCountIncludePad")? != 0.0;
                            let divisor = self.param(&ops, "PoolDivisor")?.map(|d| d as i64);
                            match (k, divisor) {
                                (1, None) => x.f_avg_pool1d(&kernel[..], &stride[..], &padding[..], ceil, include),
                                // avg_pool1d has no divisor_override: the axis as the second of a 2-d pool
                                (1, Some(d)) => x
                                    .f_unsqueeze(-2)
                                    .and_then(|t| {
                                        t.f_avg_pool2d(
                                            [1, kernel[0]],
                                            [1, stride[0]],
                                            [0, padding[0]],
                                            ceil,
                                            include,
                                            d,
                                        )
                                    })
                                    .and_then(|t| t.f_squeeze_dim(-2)),
                                (2, d) => x.f_avg_pool2d(&kernel[..], &stride[..], &padding[..], ceil, include, d),
                                (_, d) => x.f_avg_pool3d(&kernel[..], &stride[..], &padding[..], ceil, include, d),
                            }
                            .map_err(lt)
                        }
                    }
                    _ => {
                        let sizes = required(per_axis(self, "AdaptiveOutputSize", None)?, "AdaptiveOutputSize")?;
                        match (family, k) {
                            ("TtAdaptiveAvgPool", 1) => x.f_adaptive_avg_pool1d(&sizes[..]),
                            ("TtAdaptiveAvgPool", 2) => x.f_adaptive_avg_pool2d(&sizes[..]),
                            ("TtAdaptiveAvgPool", _) => x.f_adaptive_avg_pool3d(&sizes[..]),
                            (_, 1) => x.f_adaptive_max_pool1d(&sizes[..]).map(|(t, _)| t),
                            (_, 2) => x.f_adaptive_max_pool2d(&sizes[..]).map(|(t, _)| t),
                            _ => x.f_adaptive_max_pool3d(&sizes[..]).map(|(t, _)| t),
                        }
                        .map_err(lt)
                    }
                }
            }
            // phase 3, 2-bis e: normalizations, interpolation and grid sampling (Language.md 8.4)
            "TtBatchNorm" | "TtGroupNorm" | "TtInstanceNorm" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let by = |prefix: &str, this: &mut Self| -> Result<Option<Tensor>, MathError> {
                    match Self::role(&ops, |r| r.starts_with(prefix)).cloned() {
                        Some(o) => this.operand(&o).map(Some),
                        None => Ok(None),
                    }
                };
                let (gamma, beta) = (by("TotKernel", self)?, by("TotBias", self)?);
                let (mean, var) = (by("TotRunningMean", self)?, by("TotRunningVar", self)?);
                match op.as_str() {
                    "TtBatchNorm" => {
                        let eps = self.setting(&ops, id, &op, "BatchNormEps")?;
                        let training = mean.is_none();
                        x.f_batch_norm(
                            gamma.as_ref(),
                            beta.as_ref(),
                            mean.as_ref(),
                            var.as_ref(),
                            training,
                            0.1,
                            eps,
                            false,
                        )
                    }
                    "TtGroupNorm" => {
                        let eps = self.setting(&ops, id, &op, "GroupNormEps")?;
                        let g = self.setting(&ops, id, &op, "GroupNormGroups")? as i64;
                        x.f_group_norm(g, gamma.as_ref(), beta.as_ref(), eps, false)
                    }
                    _ => {
                        let eps = self.setting(&ops, id, &op, "InstanceNormEps")?;
                        x.f_instance_norm(
                            gamma.as_ref(),
                            beta.as_ref(),
                            None::<&Tensor>,
                            None::<&Tensor>,
                            true,
                            0.1,
                            eps,
                            false,
                        )
                    }
                }
                .map_err(lt)
            }
            "TtUpsample" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let rank = x.dim();
                if !(3..=5).contains(&rank) {
                    return Err(shape_err(format!("{op} takes 3 to 5 axes, not {rank}")));
                }
                let k = rank - 2;
                let mode = ops
                    .iter()
                    .find_map(|o| match &o.operand {
                        Operand::Enum(e) if o.role == "TotEnumValue" => Some(e.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "UmNearest".into());
                let align = self.setting(&ops, id, &op, "UpsampleAlignCorners")? != 0.0;
                let size: Vec<i64> = self.params(&ops, "UpsampleSize")?;
                let mut scale: Vec<f64> = Vec::new();
                for o in &ops {
                    if let Operand::Parameter(p) = &o.operand
                        && self.view.parameter_def(p) == Some("UpsampleScale")
                    {
                        scale.push(self.view.parameter_value(p)?);
                    }
                }
                let lengths = &x.size()[2..];
                let (outs, scales): (Vec<i64>, Vec<Option<f64>>) = if !size.is_empty() {
                    let s = if size.len() == 1 { vec![size[0]; k] } else { size };
                    (s, vec![None; k])
                } else {
                    let s = if scale.len() == 1 { vec![scale[0]; k] } else { scale };
                    if s.len() != k {
                        return Err(shape_err(format!(
                            "{op} takes size or scale_factor, exactly one of the two"
                        )));
                    }
                    (
                        (0..k).map(|j| (lengths[j] as f64 * s[j]).floor() as i64).collect(),
                        s.into_iter().map(Some).collect(),
                    )
                };
                match (mode.as_str(), k) {
                    ("UmNearest", 1) => x.f_upsample_nearest1d(&outs[..], scales[0]),
                    ("UmNearest", 2) => x.f_upsample_nearest2d(&outs[..], scales[0], scales[1]),
                    ("UmNearest", _) => x.f_upsample_nearest3d(&outs[..], scales[0], scales[1], scales[2]),
                    ("UmNearestExact", 1) => x.f_internal_upsample_nearest_exact1d(&outs[..], scales[0]),
                    ("UmNearestExact", 2) => x.f_internal_upsample_nearest_exact2d(&outs[..], scales[0], scales[1]),
                    ("UmNearestExact", _) => {
                        x.f_internal_upsample_nearest_exact3d(&outs[..], scales[0], scales[1], scales[2])
                    }
                    ("UmLinear", 1) => x.f_upsample_linear1d(&outs[..], align, scales[0]),
                    ("UmBilinear", 2) => x.f_upsample_bilinear2d(&outs[..], align, scales[0], scales[1]),
                    ("UmBicubic", 2) => x.f_upsample_bicubic2d(&outs[..], align, scales[0], scales[1]),
                    ("UmTrilinear", 3) => x.f_upsample_trilinear3d(&outs[..], align, scales[0], scales[1], scales[2]),
                    (m, k) => return Err(shape_err(format!("{op}: mode {m} does not resample {k} spatial axes"))),
                }
                .map_err(lt)
            }
            "TtGridSample" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let g = self.operand(&need(Self::role(&ops, |r| r == "TotGrid").cloned(), "TotGrid")?)?;
                let choice = |prefix: &str| {
                    ops.iter().find_map(|o| match &o.operand {
                        Operand::Enum(e) if o.role == "TotEnumValue" && e.starts_with(prefix) => Some(e.clone()),
                        _ => None,
                    })
                };
                let mode = match choice("Gsm").as_deref() {
                    Some("GsmNearest") => 1,
                    Some("GsmBicubic") => 2,
                    _ => 0,
                };
                let padding = match choice("Gpm").as_deref() {
                    Some("GpmBorder") => 1,
                    Some("GpmReflection") => 2,
                    _ => 0,
                };
                let align = self.setting(&ops, id, &op, "GridAlignCorners")? != 0.0;
                x.f_grid_sampler_2d(&g, mode, padding, align).map_err(lt)
            }
            // phase 3, 2-bis e: patches, bags and distances (Language.md 8.4)
            "TtUnfold" | "TtFold" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let two = |this: &Self, def: &str, default: i64| -> Result<Vec<i64>, MathError> {
                    let v = this.params(&ops, def)?;
                    Ok(match v.len() {
                        0 => vec![default; 2],
                        1 => vec![v[0]; 2],
                        _ => v,
                    })
                };
                let k = two(self, "FoldKernelSize", 0)?;
                if k[0] < 1 {
                    return Err(shape_err(format!("{op} needs kernel_size")));
                }
                let (d, p, st) = (
                    two(self, "FoldDilation", 1)?,
                    two(self, "FoldPadding", 0)?,
                    two(self, "FoldStride", 1)?,
                );
                if op == "TtUnfold" {
                    x.f_im2col(&k[..], &d[..], &p[..], &st[..]).map_err(lt)
                } else {
                    let o = two(self, "FoldOutputSize", 0)?;
                    x.f_col2im(&o[..], &k[..], &d[..], &p[..], &st[..]).map_err(lt)
                }
            }
            "TtEmbeddingBag" => {
                let ids = self.operand(&need(single, "TotSingle")?)?;
                let w = self.operand(&need(
                    Self::role(&ops, |r| r.starts_with("TotKernel")).cloned(),
                    "TotKernel",
                )?)?;
                let weights = match Self::role(&ops, |r| r == "TotPerSampleWeights").cloned() {
                    Some(o) => Some(self.operand(&o)?.f_reshape([-1]).map_err(lt)?),
                    None => None,
                };
                let (ids_shape, w_shape) = (shape(&ids), shape(&w));
                let ([bags, n], [rows, _]) = (&ids_shape[..], &w_shape[..]) else {
                    return Err(shape_err(format!(
                        "{op}: ids of shape {:?}, weight of shape {:?}",
                        shape(&ids),
                        shape(&w)
                    )));
                };
                let (bags, n, rows) = (*bags, *n, *rows);
                let mode = ops
                    .iter()
                    .find_map(|o| match &o.operand {
                        Operand::Enum(e) if o.role == "TotEnumValue" => Some(e.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "EbmMean".into());
                if weights.is_some() && mode != "EbmSum" {
                    return Err(shape_err(format!("{op}: per_sample_weights goes with mode sum")));
                }
                // the ids are data, 0-based rows of the weight as those of W[ids] (E019)
                let values = from_torch(&ids).map_err(lt)?;
                if let Some(bad) = values
                    .data
                    .iter()
                    .find(|v| v.fract() != 0.0 || **v < 0.0 || **v >= rows as f64)
                {
                    return Err(MathError::coded(
                        "E019",
                        msg(format!(
                            "Transformation {id} (TtEmbeddingBag): id {bad} is not a row of the weight (0 to {})",
                            rows as i64 - 1
                        )),
                        id,
                    ));
                }
                let flat = ids.f_reshape([-1]).and_then(|t| t.f_to_kind(Kind::Int64)).map_err(lt)?;
                let offsets = Tensor::f_arange_start_step(0, (bags * n) as i64, n as i64, (Kind::Int64, ids.device()))
                    .map_err(lt)?;
                let m = match mode.as_str() {
                    "EbmSum" => 0,
                    "EbmMax" => 2,
                    _ => 1,
                };
                Tensor::f_embedding_bag(&w, &flat, &offsets, false, m, false, weights.as_ref(), false)
                    .map(|(t, _, _, _)| t)
                    .map_err(lt)
            }
            "TtCdist" | "TtPdist" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let p = self.setting(&ops, id, &op, "DistanceP")?;
                if op == "TtPdist" {
                    x.f_pdist(p).map_err(lt)
                } else {
                    let y = self.operand(&need(right, "TotRight")?)?;
                    Tensor::f_cdist(&x, &y, p, None).map_err(lt)
                }
            }
            // the 1-based positions of the elements that are not 0, one row each
            "TtTensorNonzero" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                a.f_nonzero()
                    .and_then(|t| t.f_add_scalar(1))
                    .and_then(|t| t.f_to_kind(self.kind))
                    .map_err(lt)
            }
            "TtTensorConcat" => {
                let mut items = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    let t = self.operand(o)?;
                    if t.dim() > 1 {
                        return Err(shape_err(format!(
                            "an item of shape {:?} in a tuple: its items are scalars or vectors",
                            shape(&t)
                        )));
                    }
                    items.push(t.f_reshape([-1]).map_err(lt)?);
                }
                Tensor::f_cat(&items, 0).map_err(lt)
            }
            "TtTensorSoftmax" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                // a single value is a lane of one, as the reference: 1
                if a.dim() == 0 {
                    return a.f_ones_like().map_err(lt);
                }
                let d =
                    axis_at(self.setting(&ops, id, &op, "SoftmaxDim")?, a.dim(), "SoftmaxDim").map_err(shape_err)?;
                a.f_softmax(d, a.kind()).map_err(lt)
            }
            "TtMatrixProduct" => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                matmul_fits(&shape(&a), &shape(&b)).map_err(shape_err)?;
                a.f_matmul(&b).map_err(lt)
            }
            "TtVectorDot" => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                if shape(&a) != shape(&b) {
                    return Err(shape_err(format!(
                        "shapes {:?} and {:?} do not fit",
                        shape(&a),
                        shape(&b)
                    )));
                }
                a.f_mul(&b).and_then(|p| p.f_sum(p.kind())).map_err(lt)
            }
            "TtTensorElement" => {
                let single = need(single, "TotSingle")?;
                let member = ops
                    .iter()
                    .find_map(|o| match &o.operand {
                        Operand::Enum(m) if o.role == "TotIndex" => Some(m.clone()),
                        _ => None,
                    })
                    .ok_or_else(|| MathError::at(msg("TtTensorElement: the operand TotIndex is missing".into()), id))?;
                let vector = match &single.operand {
                    Operand::Vector(v) | Operand::Tensor(v) | Operand::Matrix(v) => v.clone(),
                    _ => String::new(),
                };
                let k = self.view.member_index(&member, &vector)?;
                let a = self.operand(&single)?;
                if a.dim() != 1 || k >= a.numel() {
                    return Err(shape_err(format!(
                        "a vector over the set is needed, shape {:?}",
                        shape(&a)
                    )));
                }
                a.f_select(0, k as i64).map_err(lt)
            }
            "TtMatrixTranspose" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                match a.dim() {
                    2 => a.f_transpose(0, 1).map_err(lt),
                    0 | 1 => Ok(a),
                    _ => Err(shape_err(format!("transpose of a tensor of shape {:?}", shape(&a)))),
                }
            }
            "TtTensorReshape" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let (entity, record) = [
                    ("moqui.math.Tensor", "resultTensorId"),
                    ("moqui.math.Matrix", "resultMatrixId"),
                    ("moqui.math.Vector", "resultVectorId"),
                ]
                .iter()
                .find_map(|(entity, field)| attrs.get(*field).map(|r| (*entity, r.clone())))
                .ok_or_else(|| shape_err("the reshape has no declared result to take its shape from".into()))?;
                let target = self.view.shape(entity, &record)?;
                if target.iter().product::<usize>() != shape(&a).iter().product::<usize>() {
                    return Err(shape_err(format!(
                        "{:?} does not fill the shape {target:?} of {record}",
                        shape(&a)
                    )));
                }
                let target: Vec<i64> = target.iter().map(|&d| d as i64).collect();
                a.f_reshape(&target[..]).map_err(lt)
            }
            "TtTensorPermute" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let mut axes = Vec::new();
                for o in &ops {
                    if let OperandRef {
                        operand: Operand::Parameter(p),
                        ..
                    } = o
                        && self.view.parameter_def(p) == Some("PermuteAxis")
                    {
                        axes.push(self.view.parameter_value(p)?);
                    }
                }
                let rank = a.dim();
                let mut sorted: Vec<f64> = axes.clone();
                sorted.sort_by(f64::total_cmp);
                if sorted != (0..rank).map(|k| k as f64).collect::<Vec<_>>() {
                    return Err(shape_err(format!(
                        "the axes {axes:?} are not a permutation of the {rank} axes of the operand"
                    )));
                }
                let axes: Vec<i64> = axes.iter().map(|&k| k as i64).collect();
                a.f_permute(&axes[..]).and_then(|t| t.f_contiguous()).map_err(lt)
            }
            "TtTensorSplit" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let json = self
                    .view
                    .record("moqui.math.TensorSlice", id)
                    .and_then(|s| s.get("sliceDefinitionJson"))
                    .ok_or_else(|| shape_err("the split has no TensorSlice".into()))?;
                let cuts: Vec<serde_json::Value> =
                    serde_json::from_str(json).map_err(|e| shape_err(format!("the slice {json} is not read: {e}")))?;
                let dims = shape(&a);
                let mut out = a;
                for c in &cuts {
                    let field = |f: &str| c.get(f).and_then(serde_json::Value::as_u64).map(|v| v as usize);
                    match (field("axis"), field("start"), field("end")) {
                        (Some(axis), Some(start), Some(end))
                            if axis < dims.len() && start < end && end <= dims[axis] =>
                        {
                            out = out.f_slice(axis as i64, start as i64, end as i64, 1).map_err(lt)?;
                        }
                        _ => return Err(shape_err(format!("the slice {json} is outside the shape {dims:?}"))),
                    }
                }
                out.f_contiguous().map_err(lt)
            }
            // max and min of several operands: the largest (smallest) of all their elements
            "TtTensorMax" | "TtTensorMin" if ops.iter().filter(|o| o.role == "TotSingle").count() > 1 => {
                let mut items = Vec::new();
                for o in ops.iter().filter(|o| o.role == "TotSingle") {
                    items.push(self.operand(o)?.f_flatten(0, -1).map_err(lt)?);
                }
                let all = Tensor::f_cat(&items, 0).map_err(lt)?;
                if op == "TtTensorMax" {
                    all.f_amax([0i64].as_slice(), false)
                } else {
                    all.f_amin([0i64].as_slice(), false)
                }
                .map_err(lt)
            }
            // phase 3, 2-bis c: reductions (Language.md 8.4); without `dim` over the elements read row by row
            "TtTensorSum" | "TtTensorMean" | "TtTensorProd" | "TtTensorVar" | "TtTensorMax" | "TtTensorMin"
            | "TtTensorArgMax" | "TtTensorArgMin" | "TtTensorAny" | "TtTensorLogSumExp" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let rank = a.dim();
                let keep = self.param(&ops, "ReductionKeepdim")?.unwrap_or(0.0) != 0.0;
                let (x, d, whole) = match self.param(&ops, "ReductionDim")? {
                    Some(d) => (
                        a.shallow_clone(),
                        axis_at(d, rank, "ReductionDim").map_err(shape_err)?,
                        false,
                    ),
                    None => (a.f_flatten(0, -1).map_err(lt)?, 0, true),
                };
                let k = keep && !whole;
                let kind = self.kind;
                let out = match op.as_str() {
                    "TtTensorSum" => x.f_sum_dim_intlist([d].as_slice(), k, kind),
                    "TtTensorMean" => x.f_mean_dim([d].as_slice(), k, kind),
                    "TtTensorProd" => x.f_prod_dim_int(d, k, kind),
                    "TtTensorVar" => {
                        let c = self.setting(&ops, id, &op, "VarCorrection")?;
                        let n = x.size()[d as usize] as f64;
                        x.f_mean_dim([d].as_slice(), true, kind)
                            .and_then(|m| x.f_sub(&m))
                            .and_then(|dev| dev.f_square())
                            .and_then(|sq| sq.f_sum_dim_intlist([d].as_slice(), k, kind))
                            .and_then(|ss| ss.f_div_scalar(n - c))
                    }
                    "TtTensorLogSumExp" => x.f_logsumexp([d].as_slice(), k),
                    "TtTensorMax" => x.f_amax([d].as_slice(), k),
                    "TtTensorMin" => x.f_amin([d].as_slice(), k),
                    // positions 1-based (D12)
                    "TtTensorArgMax" => x
                        .f_argmax(d, k)
                        .and_then(|i| i.f_add_scalar(1))
                        .and_then(|i| i.f_to_kind(kind)),
                    "TtTensorArgMin" => x
                        .f_argmin(d, k)
                        .and_then(|i| i.f_add_scalar(1))
                        .and_then(|i| i.f_to_kind(kind)),
                    _ => x.f_any_dim(d, k),
                }
                .map_err(lt)?;
                if whole && keep {
                    out.f_reshape(vec![1i64; rank].as_slice()).map_err(lt)
                } else {
                    Ok(out)
                }
            }
            // phase 3, 2-bis c: along one axis (Language.md 8.4); a single value is a lane of one
            "TtTensorCumSum" | "TtTensorSort" | "TtTensorArgSort" | "TtTensorTopK" | "TtTensorLogSoftmax" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let scalar = a.dim() == 0;
                let x = if scalar {
                    a.f_reshape([1i64].as_slice()).map_err(lt)?
                } else {
                    a
                };
                let def = if op == "TtTensorLogSoftmax" {
                    "SoftmaxDim"
                } else {
                    "AlongDim"
                };
                let d = axis_at(self.setting(&ops, id, &op, def)?, x.dim(), def).map_err(shape_err)?;
                let size = x.size()[d as usize];
                let out = match op.as_str() {
                    "TtTensorCumSum" => x.f_cumsum(d, self.kind).map_err(lt)?,
                    "TtTensorSort" => {
                        let desc = self.setting(&ops, id, &op, "SortDescending")? != 0.0;
                        x.f_sort(d, desc).map_err(lt)?.0
                    }
                    // positions 1-based (D12), equal elements in their order
                    "TtTensorArgSort" => {
                        let desc = self.setting(&ops, id, &op, "SortDescending")? != 0.0;
                        x.f_argsort_stable(true, d, desc)
                            .and_then(|i| i.f_add_scalar(1))
                            .and_then(|i| i.f_to_kind(self.kind))
                            .map_err(lt)?
                    }
                    "TtTensorTopK" => {
                        let k = self.setting(&ops, id, &op, "TopK")?;
                        if k.fract() != 0.0 || k < 1.0 || k > size as f64 {
                            return Err(shape_err(format!("k {k} is not a number of elements from 1 to {size}")));
                        }
                        let largest = self.setting(&ops, id, &op, "TopKLargest")? != 0.0;
                        x.f_topk(k as i64, d, largest, true).map_err(lt)?.0
                    }
                    _ => x.f_log_softmax(d, self.kind).map_err(lt)?,
                };
                if scalar && out.numel() == 1 {
                    out.f_reshape([0i64; 0].as_slice()).map_err(lt)
                } else {
                    Ok(out)
                }
            }
            "TtLossMse" | "TtLossL1" | "TtLossBceWithLogits" | "TtLossCrossEntropy" | "TtLossHuber" | "TtLossNll" => {
                let said = self.operand(&need(single, "TotSingle")?)?;
                let target_ref = need(right, "TotRight")?;
                let boolean = self.view.is_boolean(&target_ref.operand);
                let target = self.operand(&target_ref)?;
                let text_err = |m: Text| MathError::coded("E014", m, id);
                let chosen = ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(k) => Some(k.as_str()),
                    _ => None,
                });
                let reduction = Reduction::of(chosen)
                    .ok_or_else(|| shape_err(format!("{} is not a reduction of a loss", chosen.unwrap_or_default())))?;
                let by = match reduction {
                    Reduction::Mean => tch::Reduction::Mean,
                    Reduction::Sum => tch::Reduction::Sum,
                    Reduction::Each => tch::Reduction::None,
                };
                if op == "TtLossNll" {
                    let classes = Classes { operation: "TtLossNll", ..Classes::of(&shape(&said)).map_err(text_err)?.of_boolean(boolean) };
                    if shape(&target) != classes.rest {
                        return Err(shape_err(format!(
                            "nll_loss: a target of shape {:?} for log-probabilities of shape {:?}",
                            shape(&target),
                            shape(&said)
                        )));
                    }
                    let weights = match ops.iter().find(|o| o.role == "TotWeights").cloned() {
                        Some(w) => {
                            let w = self.operand(&w)?;
                            classes.weights(&shape(&w)).map_err(text_err)?;
                            Some(w)
                        }
                        None => None,
                    };
                    let at = from_torch(&target).map_err(lt)?;
                    let at = at.data.iter().map(|k| Ok(classes.at(Some(*k), id)? as i64));
                    let at = at.collect::<Result<Vec<i64>, MathError>>()?;
                    let at = Tensor::f_from_slice(&at).and_then(|t| t.f_reshape(target.size().as_slice())).map_err(lt)?;
                    // a vector of log-probabilities is one example
                    return if said.dim() == 1 {
                        said.f_unsqueeze(0)
                            .and_then(|s| s.f_nll_loss_nd(&at.f_reshape([1i64].as_slice())?, weights.as_ref(), by, -100))
                            .and_then(|r| if reduction == Reduction::Each { r.f_squeeze_dim(0) } else { Ok(r) })
                            .map_err(lt)
                    } else {
                        said.f_nll_loss_nd(&at, weights.as_ref(), by, -100).map_err(lt)
                    };
                }
                if op != "TtLossCrossEntropy" {
                    loss::same_shape(&op, &shape(&said), &shape(&target)).map_err(text_err)?;
                    return match op.as_str() {
                        "TtLossHuber" => {
                            let delta = self.setting(&ops, id, &op, "HuberDelta")?;
                            if !(delta > 0.0) {
                                return Err(text_err(text!("`delta` of `huber_loss` is ${delta}, not more than 0", delta)));
                            }
                            said.f_huber_loss(&target, by, delta)
                        }
                        "TtLossMse" => said.f_mse_loss(&target, by),
                        "TtLossL1" => said.f_l1_loss(&target, by),
                        _ => said.f_binary_cross_entropy_with_logits(&target, None::<&Tensor>, None::<&Tensor>, by),
                    }
                    .map_err(lt);
                }
                // written with log_softmax: torch's cross_entropy gives no derivative for the weights
                let classes = Classes::of(&shape(&said)).map_err(text_err)?.of_boolean(boolean);
                let positions = classes.positions(&shape(&said), &shape(&target)).map_err(text_err)?;
                let smoothing = loss::smoothing(self.setting(&ops, id, &op, "LabelSmoothing")?).map_err(text_err)?;
                let (axis, count) = (classes.axis as i64, classes.count as i64);
                // the weights along the axis of the classes
                let weights = match ops.iter().find(|o| o.role == "TotWeights").cloned() {
                    Some(w) => {
                        let w = self.operand(&w)?;
                        classes.weights(&shape(&w)).map_err(text_err)?;
                        let mut along = vec![1i64; said.dim()];
                        along[classes.axis] = count;
                        Some(w.f_reshape(along.as_slice()).map_err(lt)?)
                    }
                    None => None,
                };
                let known = match positions {
                    true => {
                        let at = from_torch(&target).map_err(lt)?;
                        let at = at.data.iter().map(|k| Ok(classes.at(Some(*k), id)? as i64));
                        let at = at.collect::<Result<Vec<i64>, MathError>>()?;
                        Some(
                            Tensor::f_from_slice(&at)
                                .and_then(|t| t.f_reshape(target.size().as_slice()))
                                .and_then(|t| t.f_unsqueeze(axis))
                                .map_err(lt)?,
                        )
                    }
                    false => None,
                };
                let terms = || -> Result<(Tensor, Option<Tensor>), TchError> {
                    let logs = said.f_log_softmax(axis, self.kind)?;
                    let t = match &known {
                        Some(at) => logs.f_zeros_like()?.f_scatter_value(axis, at, 1.0)?,
                        None => target,
                    };
                    let t = match smoothing == 0.0 {
                        true => t,
                        false => t
                            .f_mul_scalar(1.0 - smoothing)?
                            .f_add_scalar(smoothing / count as f64)?,
                    };
                    let mut each = t.f_mul(&logs)?;
                    // the mean over positions counts each with the weight of its class
                    let mut counted = None;
                    if let Some(w) = &weights {
                        each = each.f_mul(w)?;
                        if let Some(at) = &known {
                            counted = Some(w.f_expand_as(&said)?.f_gather(axis, at, false)?.f_sum(self.kind)?);
                        }
                    }
                    Ok((each.f_sum_dim_intlist(axis, false, self.kind)?.f_neg()?, counted))
                };
                let (each, counted) = terms().map_err(lt)?;
                match (reduction, counted) {
                    (Reduction::Each, _) => Ok(each),
                    (Reduction::Sum, _) => each.f_sum(self.kind).map_err(lt),
                    (Reduction::Mean, None) => each.f_mean(self.kind).map_err(lt),
                    (Reduction::Mean, Some(n)) => each.f_sum(self.kind).and_then(|s| s.f_div(&n)).map_err(lt),
                }
            }
            "TtDropout" => {
                let p = loss::dropped(self.setting(&ops, id, &op, "DropoutProbability")?)
                    .map_err(|m| MathError::coded("E014", m, id))?;
                let x = self.operand(&need(single, "TotSingle")?)?;
                match self.training {
                    true => x.f_dropout(p, true).map_err(lt),
                    false => Ok(x),
                }
            }
            "TtTensorOuter" => {
                let a = self.operand(&need(left, "TotLeft")?)?;
                let b = self.operand(&need(right, "TotRight")?)?;
                let to: Vec<i64> = a.size().into_iter().chain(b.size()).collect();
                a.f_reshape([-1i64, 1].as_slice())
                    .and_then(|x| x.f_mul(&b.f_reshape([1i64, -1].as_slice())?))
                    .and_then(|p| p.f_reshape(to.as_slice()))
                    .map_err(lt)
            }
            "TtAffine" => {
                let x = self.operand(&need(single, "TotSingle")?)?;
                let w = self.operand(&need(
                    Self::role(&ops, |r| r.starts_with("TotKernel")).cloned(),
                    "TotKernel",
                )?)?;
                matmul_fits(&shape(&x), &shape(&w)).map_err(shape_err)?;
                let y = x.f_matmul(&w).map_err(lt)?;
                match Self::role(&ops, |r| r.starts_with("TotBias")).cloned() {
                    Some(b) => {
                        let b = self.operand(&b)?;
                        fits(&y, &b)?;
                        y.f_add(&b).map_err(lt)
                    }
                    None => Ok(y),
                }
            }
            "TtNorm" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let kind = ops.iter().find_map(|o| match &o.operand {
                    Operand::Enum(k) => Some(k.clone()),
                    _ => None,
                });
                match kind.as_deref() {
                    None | Some("NoMatFrobenius") | Some("NoVecEuclidean") | Some("NoVecL2") => a
                        .f_mul(&a)
                        .and_then(|s| s.f_sum(s.kind()))
                        .and_then(|s| s.f_sqrt())
                        .map_err(lt),
                    Some(k) => Err(MathError::coded(
                        "E013",
                        msg(format!("Transformation {id} (TtNorm): norm {k} not supported")),
                        id,
                    )),
                }
            }
            "TtDiagExtract" | "TtMatrixUpperTriang" | "TtMatrixBandExtract" | "TtBlockMatrixExtr" => {
                let a = self.operand(&need(single, "TotSingle")?)?;
                let [r, c] = shape(&a)[..] else {
                    return Err(shape_err(format!("a matrix is needed, shape {:?}", shape(&a))));
                };
                let ext = |entity: &str, field: &str| -> Option<i64> {
                    self.view
                        .record(entity, id)
                        .and_then(|x| x.get(field))
                        .and_then(|v| v.parse().ok())
                };
                let missing = |field: &str| MathError::at(msg(format!("{op}: {field} is missing")), id);
                match op.as_str() {
                    "TtDiagExtract" => {
                        let k = ext("moqui.math.DiagonalExtraction", "axisOffset").unwrap_or(0);
                        a.f_diagonal(k, 0, 1).map_err(lt)
                    }
                    "TtMatrixUpperTriang" => a.f_triu(0).map_err(lt),
                    "TtMatrixBandExtract" => {
                        let lo = ext("moqui.math.BandExtraction", "lowerBand").ok_or_else(|| missing("lowerBand"))?;
                        let hi = ext("moqui.math.BandExtraction", "upperBand").ok_or_else(|| missing("upperBand"))?;
                        a.f_triu(-lo).and_then(|t| t.f_tril(hi)).map_err(lt)
                    }
                    _ => {
                        let b = |f: &str| {
                            ext("moqui.math.BlockMatrixExtraction", f)
                                .map(|v| v as usize)
                                .ok_or_else(|| missing(f))
                        };
                        let (r0, r1, c0, c1) = (
                            b("startRowBlock")?,
                            b("endRowBlock")?,
                            b("startColBlock")?,
                            b("endColBlock")?,
                        );
                        if r1 < r0 || c1 < c0 || r1 >= r || c1 >= c {
                            return Err(shape_err(format!("block [{r0}..{r1}, {c0}..{c1}] outside {r}×{c}")));
                        }
                        a.f_narrow(0, r0 as i64, (r1 - r0 + 1) as i64)
                            .and_then(|t| t.f_narrow(1, c0 as i64, (c1 - c0 + 1) as i64))
                            .map_err(lt)
                    }
                }
            }
            "TtEmbedding" => {
                let ids = self.operand(&need(single, "TotSingle")?)?;
                let weight_ref = need(Self::role(&ops, |r| r.starts_with("TotKernel")).cloned(), "TotKernel")?;
                let w = self.operand(&weight_ref)?;
                let [rows, _] = shape(&w)[..] else {
                    return Err(shape_err(format!("a weight matrix is needed, shape {:?}", shape(&w))));
                };
                // the ids are data, 0-based rows of the weight (Language.md 8.4, E019)
                let values = from_torch(&ids).map_err(lt)?;
                if let Some(bad) = values
                    .data
                    .iter()
                    .find(|v| v.fract() != 0.0 || **v < 0.0 || **v >= rows as f64)
                {
                    let weight = match &weight_ref.operand {
                        Operand::Matrix(m) | Operand::Tensor(m) | Operand::Vector(m) => self
                            .view
                            .symbol_of_record(m)
                            .map(|s| s.name.clone())
                            .unwrap_or_else(|| m.clone()),
                        _ => "the weight".to_string(),
                    };
                    return Err(MathError::coded(
                        "E019",
                        msg(format!(
                            "Transformation {id} (TtEmbedding): id {bad} is not a row of {weight} (0 to {})",
                            rows as i64 - 1
                        )),
                        id,
                    ));
                }
                let ids = ids.f_to_kind(Kind::Int64).map_err(lt)?;
                Tensor::f_embedding(&w, &ids, -1, false, false).map_err(lt)
            }
            "TtLayerNorm"
            | "TtRMSNorm"
            | "TtScaledDotProductAttention"
            | "TtMultiHeadAttention"
            | "TtPositionalEncoding"
            | "TtRotaryEmbedding" => self.composite(id, &op, &ops),
            "" => Err(MathError::coded(
                "E013",
                msg(format!("Transformation {id} has no type")),
                id,
            )),
            other => Err(MathError::coded(
                "E013",
                msg(format!("LibTorch does not run {other} (Transformation {id})")),
                id,
            )),
        }
    }

    /// A setting of the operation: its parameter, else the seed's default (ADR 0007).
    fn setting(&self, ops: &[OperandRef], id: &str, op: &str, def: &str) -> Result<f64, MathError> {
        self.param(ops, def)?
            .or_else(|| self.view.default_of(def))
            .ok_or_else(|| {
                MathError::at(
                    msg(format!("{op}: {def} not given and without a default in the seed")),
                    id,
                )
            })
    }

    /// The composite operations (`decomp.rs` of the reference), written with LibTorch's tensors.
    fn composite(&mut self, id: &str, op: &str, ops: &[OperandRef]) -> Result<Tensor, MathError> {
        let mut by_role: HashMap<String, Tensor> = HashMap::new();
        for o in ops {
            if matches!(o.operand, Operand::Enum(_)) {
                continue;
            }
            let v = self.operand(o)?;
            by_role.insert(o.role.clone(), v);
        }
        let failed = |problem: String| MathError::at(msg(format!("{op}: {problem}")), id);
        let lt = |e: TchError| failed(e.to_string());
        let x = by_role
            .get("TotSingle")
            .or_else(|| {
                by_role
                    .iter()
                    .find(|(r, _)| r.contains("Input") || r.contains("Query"))
                    .map(|(_, v)| v)
            })
            .map(Tensor::shallow_clone)
            .ok_or_else(|| failed("the operand TotSingle is missing".into()))?;
        let found = |pred: &dyn Fn(&str) -> bool| by_role.iter().find(|(r, _)| pred(r)).map(|(_, v)| v.shallow_clone());
        let kernel = found(&|r| r.starts_with("TotKernel"));
        let bias = found(&|r| r.starts_with("TotBias"));
        let role = |r: &str| {
            by_role
                .get(r)
                .map(Tensor::shallow_clone)
                .ok_or_else(|| failed(format!("{r} is missing")))
        };
        match op {
            "TtLayerNorm" => {
                if (kernel.is_some() || bias.is_some()) && self.param(ops, "LayerNormAffine")? == Some(0.0) {
                    return Err(failed("a gain or a bias with elementwiseAffine = 0".into()));
                }
                let eps = self.setting(ops, id, op, "LayerNormEpsilon")?;
                let last = *x
                    .size()
                    .last()
                    .ok_or_else(|| failed("LayerNorm requires rank >= 1".into()))?;
                x.f_layer_norm([last].as_slice(), kernel.as_ref(), bias.as_ref(), eps, false)
                    .map_err(lt)
            }
            "TtRMSNorm" => {
                let eps = self.setting(ops, id, op, "RmsNormEpsilon")?;
                if x.dim() == 0 {
                    return Err(failed("RMSNorm requires rank >= 1".into()));
                }
                let y = x
                    .f_mul(&x)
                    .and_then(|s| s.f_mean_dim([-1i64].as_slice(), true, s.kind()))
                    .and_then(|m| m.f_add_scalar(eps))
                    .and_then(|m| m.f_rsqrt())
                    .and_then(|r| x.f_mul(&r))
                    .map_err(lt)?;
                match kernel {
                    Some(w) => y.f_mul(&w).map_err(lt),
                    None => Ok(y),
                }
            }
            "TtScaledDotProductAttention" => {
                let q = by_role.get("TotQueryTensor").map(Tensor::shallow_clone).unwrap_or(x);
                let k = role("TotKeyTensor")?;
                let v = role("TotValueTensor")?;
                // as the reference: one rank of at least 2, the same leading axes, a mask the same for each or one each
                let (sq, sk, sv) = (q.size(), k.size(), v.size());
                let rank = sq.len();
                if rank < 2 || sk.len() != rank || sv.len() != rank {
                    return Err(failed(format!(
                        "SDPA expects Q, K and V of one rank, at least 2 (… × seq × d); found {sq:?}, {sk:?}, {sv:?}"
                    )));
                }
                let lead = &sq[..rank - 2];
                if &sk[..rank - 2] != lead || &sv[..rank - 2] != lead {
                    return Err(failed(format!(
                        "SDPA: the leading axes of Q, K and V differ: {sq:?}, {sk:?}, {sv:?}"
                    )));
                }
                if let Some(m) = by_role.get("TotMaskTensor") {
                    let sm = m.size();
                    if !(sm.len() <= 2 || (sm.len() == rank && &sm[..rank - 2] == lead)) {
                        return Err(failed(format!("SDPA: a mask of shape {sm:?} for Q of shape {sq:?}")));
                    }
                }
                attention(
                    &q,
                    &k,
                    &v,
                    by_role.get("TotMaskTensor"),
                    self.param(ops, "AttentionScale")?,
                )
                .map_err(lt)
            }
            "TtMultiHeadAttention" => {
                let biases: Vec<Tensor> = ["TotQueryBias", "TotKeyBias", "TotValueBias", "TotOutputBias"]
                    .iter()
                    .filter_map(|r| by_role.get(*r).map(Tensor::shallow_clone))
                    .collect();
                if !matches!(biases.len(), 0 | 4) {
                    return Err(failed(format!(
                        "{} of the 4 projection biases; give all of them (bias=True) or none",
                        biases.len()
                    )));
                }
                let bias = |i: usize| biases.get(i);
                let (wq, wk, wv, wo) = (
                    role("TotQueryKernel")?,
                    role("TotKeyKernel")?,
                    role("TotValueKernel")?,
                    role("TotOutputKernel")?,
                );
                let heads = self
                    .param(ops, "NumHeads")?
                    .ok_or_else(|| failed("NumHeads is missing".into()))?;
                let [b, t, d] = x.size()[..] else {
                    return Err(failed(format!(
                        "Multi-Head Attention requires a 3D input tensor [batchSize, seqLen, embedDim]; found {:?}",
                        shape(&x)
                    )));
                };
                let h = heads as i64;
                if h <= 0 || d % h != 0 {
                    return Err(failed(format!(
                        "Embedding dimension {d} is not divisible by numHeads {h}"
                    )));
                }
                let dk = d / h;
                // [B, T, D] → [B, H, T, dk]
                let split = |m: Tensor| m.f_reshape([b, t, h, dk].as_slice())?.f_transpose(1, 2);
                let q = split(linear(&x, &wq, bias(0)).map_err(lt)?).map_err(lt)?;
                let k = split(linear(&x, &wk, bias(1)).map_err(lt)?).map_err(lt)?;
                let v = split(linear(&x, &wv, bias(2)).map_err(lt)?).map_err(lt)?;
                let joined = attention(&q, &k, &v, by_role.get("TotMaskTensor"), None)
                    .and_then(|a| a.f_transpose(1, 2)?.f_contiguous()?.f_reshape([b, t, d].as_slice()))
                    .map_err(lt)?;
                linear(&joined, &wo, bias(3)).map_err(lt)
            }
            "TtPositionalEncoding" => {
                let s = self.setting(ops, id, op, "PositionalEncodingMaxTimescale")?;
                let [_, t, d] = x.size()[..] else {
                    return Err(failed(format!(
                        "TtPositionalEncoding expects [B, T, D]; found {:?}",
                        shape(&x)
                    )));
                };
                positional_encoding(&x, t, d, s).map_err(lt)
            }
            _ => {
                let theta = self.setting(ops, id, op, "RopeTheta")?;
                let [_, _, t, d] = x.size()[..] else {
                    return Err(failed(format!(
                        "TtRotaryEmbedding expects [B, H, T, d]; found {:?}",
                        shape(&x)
                    )));
                };
                if d % 2 != 0 {
                    return Err(failed(format!(
                        "TtRotaryEmbedding needs an even head dimension; found {d}"
                    )));
                }
                rotary_embedding(&x, t, d, theta).map_err(lt)
            }
        }
    }
}

/// The shapes the reference multiplies: `[…, m, k] · [k, n]`, or a vector on either side (Language.md 10, `E014`).
fn matmul_fits(a: &[usize], b: &[usize]) -> Result<(), String> {
    let fits = match (a.len(), b.len()) {
        (1 | 2, 1 | 2) => a[a.len() - 1] == b[0],
        (r, 2) if r > 2 => a[r - 1] == b[0] && a[r - 2] * a[r - 1] > 0,
        _ => false,
    };
    match fits {
        true => Ok(()),
        false => Err(format!("shapes {a:?} and {b:?} do not fit the matrix product")),
    }
}

/// `x Wᵀ + b`, with `W` as `torch.nn.Linear` stores it (`[out, in]`).
fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor, TchError> {
    let y = x.f_matmul(&w.f_transpose(0, 1)?)?;
    match b {
        Some(b) => y.f_add(b),
        None => Ok(y),
    }
}

/// `softmax(Q Kᵀ / √d_k + mask) V` over the last two axes.
fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: Option<f64>,
) -> Result<Tensor, TchError> {
    let dk = *k.size().last().unwrap_or(&1) as f64;
    let products = q.f_matmul(&k.f_transpose(-2, -1)?)?;
    let mut scores = match scale {
        Some(f) => products.f_mul_scalar(f)?,
        None => products.f_div_scalar(dk.sqrt())?,
    };
    if let Some(m) = mask {
        scores = scores.f_add(m)?;
    }
    scores.f_softmax(-1, scores.kind())?.f_matmul(v)
}

/// `x + PE` with `PE(t, 2i) = sin(t / s^(2i/D))`, `PE(t, 2i+1) = cos(t / s^(2i/D))` (`decomp::positional_encoding`).
fn positional_encoding(x: &Tensor, t: i64, d: i64, s: f64) -> Result<Tensor, TchError> {
    let on = (x.kind(), Device::Cpu);
    let pos = Tensor::f_arange(t, on)?.f_reshape([t, 1].as_slice())?;
    let j = Tensor::f_arange(d, on)?;
    let parity = j.f_remainder(2)?;
    let exponent = j.f_sub(&parity)?.f_div_scalar(d as f64)?;
    let angle = pos.f_div(&Tensor::f_pow_scalar(s, &exponent)?)?;
    let even = parity.f_eq(0)?;
    let pe = angle.f_sin()?.f_where_self(&even, &angle.f_cos()?)?;
    x.f_add(&pe)
}

/// `x cos + rotate_half(x) sin` with `angle(t, i) = t θ^(−2i/d)` on `[B, H, T, d]` (`decomp::rotary_embedding`).
fn rotary_embedding(x: &Tensor, t: i64, d: i64, theta: f64) -> Result<Tensor, TchError> {
    let half = d / 2;
    let on = (x.kind(), Device::Cpu);
    let pos = Tensor::f_arange(t, on)?.f_reshape([t, 1].as_slice())?;
    let i = Tensor::f_arange(d, on)?.f_remainder(half)?;
    let inv = Tensor::f_pow_scalar(theta, &i.f_mul_scalar(-2.0 / d as f64)?)?;
    let angle = pos.f_mul(&inv)?;
    let rotated = Tensor::f_cat(&[x.f_narrow(-1, half, half)?.f_neg()?, x.f_narrow(-1, 0, half)?], -1)?;
    x.f_mul(&angle.f_cos()?)?.f_add(&rotated.f_mul(&angle.f_sin()?)?)
}

#[cfg(test)]
mod tests {
    //! Parity with the reference executor (T7.1, 1e-6 in `float64`) on `.math` text, and the golden values of the
    //! groovy-math fixtures for the composite operations.
    use super::*;
    use math_engines::{MathProvider, PlanRequest, ReferenceProvider, RunBudget};
    use math_lang::vocab::seed::SeedVocabulary;
    use math_lang::{Options, translate};
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    fn component() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
    }

    fn vocab() -> SeedVocabulary {
        SeedVocabulary::load_from_component_dir(&component()).expect("seed vocabulary")
    }

    fn ir_of(src: &str) -> MathIr {
        let t = translate(src, "test.math", &vocab(), &Options::default())
            .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
        MathIr::from_seed_xml(&t.xml).expect("seed xml")
    }

    fn defaults() -> BTreeMap<String, f64> {
        vocab().parameter_defaults().into_iter().collect()
    }

    /// Values in [−2, 2] that differ from one tensor to the next; positive ones (in [0.5, 2.5]) when `positive`.
    fn values(shape: &[usize], seed: usize, positive: bool) -> TensorData {
        let n: usize = shape.iter().product();
        let data = (0..n)
            .map(|k| {
                let v = (((k * 37 + seed * 11) % 17) as f64 - 8.0) / 4.0 + seed as f64 * 0.01;
                if positive { v.abs() + 0.5 } else { v }
            })
            .collect();
        TensorData {
            shape: shape.to_vec(),
            data,
            imaginary: None,
        }
    }

    fn inputs(given: Vec<(&str, TensorData)>) -> Inputs {
        let mut i = Inputs::default();
        for (n, t) in given {
            i.tensors.insert(n.to_string(), t);
        }
        i
    }

    fn reference(ir: &MathIr, given: &Inputs) -> BTreeMap<String, TensorData> {
        let req = PlanRequest {
            defaults: defaults().into_iter().collect(),
            ..Default::default()
        };
        ReferenceProvider
            .compile(ir, &req)
            .and_then(|mut p| p.execute(given, &RunBudget::new(60, 1 << 30)))
            .unwrap_or_else(|e| panic!("reference: {}", e.message))
            .tensors
            .into_iter()
            .collect()
    }

    fn torch(ir: &MathIr, given: &Inputs) -> BTreeMap<String, TensorData> {
        run(ir, None, &defaults(), &Default::default(), given, &[])
            .map(|r| r.tensors)
            .unwrap_or_else(|e| panic!("LibTorch: {}", e.message))
    }

    /// The largest difference, of arrays of as many numbers: two NaN at one place agree, one NaN does not.
    fn largest_difference(got: &TensorData, expected: &TensorData) -> f64 {
        assert_eq!(got.data.len(), expected.data.len(), "as many numbers");
        got.data
            .iter()
            .zip(&expected.data)
            .map(|(a, b)| if a == b || (a.is_nan() && b.is_nan()) { 0.0 } else { (a - b).abs() })
            .fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) })
    }

    fn assert_close(name: &str, got: &TensorData, expected: &TensorData) {
        assert_eq!(got.shape, expected.shape, "{name}: shape");
        let worst = largest_difference(got, expected);
        assert!(worst < 1e-6, "{name}: largest difference {worst:e}");
    }

    /// The model with every `Tensor` record given `field` = `value`.
    fn with_tensors(mut ir: MathIr, field: &str, value: &str) -> MathIr {
        for rec in ir.entities.get_mut("moqui.math.Tensor").expect("tensors").values_mut() {
            rec.insert(field.to_string(), value.to_string());
        }
        ir
    }

    /// The two transformers of the composition proof (crates/math-engines/tests/fixtures/transformers): the expanded
    /// texts give on LibTorch, in `float64`, the 15 values of each model that agree with Hugging Face 4.57.1.
    #[test]
    fn the_transformers_of_the_composition_proof_agree_with_the_fixture() {
        fn tensor(v: &serde_json::Value) -> TensorData {
            fn walk(v: &serde_json::Value, depth: usize, shape: &mut Vec<usize>, data: &mut Vec<f64>) {
                match v {
                    serde_json::Value::Array(items) => {
                        if shape.len() == depth {
                            shape.push(items.len());
                        }
                        for item in items {
                            walk(item, depth + 1, shape, data);
                        }
                    }
                    serde_json::Value::Number(n) => data.push(n.as_f64().unwrap()),
                    other => panic!("not a number: {other}"),
                }
            }
            let (mut shape, mut data) = (Vec::new(), Vec::new());
            walk(v, 0, &mut shape, &mut data);
            TensorData { shape, data, imaginary: None }
        }
        let dir = component().join("crates/math-engines/tests/fixtures/transformers");
        for name in ["TinyBert", "TinyGpt"] {
            let ir = ir_of(&std::fs::read_to_string(dir.join(format!("expanded/{name}.math"))).unwrap());
            let json: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join(format!("fixtures/{name}.json"))).unwrap()).unwrap();
            let mut given = Inputs::default();
            for (k, v) in json["inputs"].as_object().unwrap() {
                given.tensors.insert(k.clone(), tensor(v));
            }
            let got = torch(&ir, &given);
            let mut worst = 0.0_f64;
            for (symbol, v) in json["expected"].as_object().unwrap() {
                let want = tensor(v);
                let value = got.get(symbol).unwrap_or_else(|| panic!("{name}: {symbol} not computed"));
                assert_eq!(value.shape, want.shape, "{name}: {symbol} shape");
                assert!(value.data.iter().all(|x| x.is_finite()), "{name}: {symbol} not finite");
                let d = largest_difference(value, &want);
                assert!(d <= 1e-10, "{name}: {symbol} differs by {d:e}");
                worst = worst.max(d);
            }
            eprintln!("{name} on LibTorch: largest difference {worst:e}");
        }
    }

    /// A setting given by a scalar of the definition declared without value (`eps = e`, Language.md 8.4) takes the
    /// value of the run, as on the other engines: the layer norm against the one computed by hand.
    #[test]
    fn a_setting_given_by_a_scalar_of_the_definition_takes_its_value_at_the_run() {
        let ir = ir_of(
            "definition Norm : DeepLearningModel\n  let B, T, D be sets\n  let X ∈ ℝ^{B×T×D}\n  let g, b ∈ ℝ^D\n  let e ∈ ℝ\n  Y ≔ LN(X; γ = g, β = b, eps = e)\nmodel run ≔ Norm\n",
        );
        let array = |shape: &[usize], data: &[f64]| TensorData { shape: shape.to_vec(), data: data.to_vec(), imaginary: None };
        let mut given = Inputs::default();
        given.sets.insert("B".into(), vec!["b1".into()]);
        given.sets.insert("T".into(), vec!["t1".into()]);
        given.sets.insert("D".into(), vec!["d1".into(), "d2".into(), "d3".into()]);
        given.tensors.insert("X".into(), array(&[1, 1, 3], &[1.0, 2.0, 3.0]));
        given.tensors.insert("g".into(), array(&[3], &[1.0, 2.0, 1.0]));
        given.tensors.insert("b".into(), array(&[3], &[0.0, 0.0, 1.0]));
        let err = run(&ir, None, &defaults(), &Default::default(), &given, &[]).err().expect("ran without e");
        assert_eq!(err.code, Some("E015"), "{}", err.message);
        given.tensors.insert("e".into(), array(&[], &[0.25]));
        let y = &torch(&ir, &given)["Y"];
        // mean 2, variance 2/3: Y = γ (x − 2) / √(2/3 + ε) + β
        let s = (2.0_f64 / 3.0 + 0.25).sqrt();
        let want = [-1.0 / s, 0.0, 1.0 / s + 1.0];
        assert_eq!(y.shape, vec![1, 1, 3]);
        assert_eq!(y.data.len(), 3);
        for (g, w) in y.data.iter().zip(want) {
            assert!(g.is_finite() && (g - w).abs() <= 1e-12, "{:?} against {want:?}", y.data);
        }
    }

    #[test]
    fn a_model_of_float32_tensors_runs_in_float32_within_1e_5() {
        let ir = ir_of(ENCODINGS);
        let given = inputs(vec![
            ("x", fixture("decoder_ops", "ops/x.npy")),
            ("q", fixture("decoder_ops", "ops/rope_x.npy")),
        ]);
        let f64_out = torch(&ir, &given);
        let ir32 = with_tensors(ir, "dataTypeEnumId", "DtFloat32");
        assert_eq!(run_kind(&ir32).unwrap(), Kind::Float);
        let expected = reference(&ir32, &given);
        let got = run(&ir32, None, &defaults(), &Default::default(), &given, &[])
            .unwrap()
            .tensors;
        let mut rounded = false;
        for (name, e) in &expected {
            let worst = largest_difference(&got[name], e);
            assert!(worst < 1e-5, "{name} in float32: largest difference {worst:e}");
            rounded |= largest_difference(&got[name], &f64_out[name]) > 1e-9;
        }
        assert!(
            rounded,
            "the float32 run gave the float64 values: it did not run in float32"
        );
    }

    #[test]
    fn a_device_other_than_the_cpu_or_a_half_type_is_e013() {
        let given = inputs(vec![
            ("x", values(&[2, 6, 16], 1, false)),
            ("q", values(&[2, 2, 6, 8], 2, false)),
        ]);
        let cuda = with_tensors(ir_of(ENCODINGS), "deviceEnumId", "DevCuda");
        let e = run(&cuda, None, &defaults(), &Default::default(), &given, &[]).unwrap_err();
        assert_eq!(e.code, Some("E013"), "{}", e.message);
        assert!(e.message.contains("device DevCuda is not available"), "{}", e.message);
        let half = with_tensors(ir_of(ENCODINGS), "dataTypeEnumId", "DtFloat16");
        let e = run(&half, None, &defaults(), &Default::default(), &given, &[]).unwrap_err();
        assert_eq!(e.code, Some("E013"), "{}", e.message);
        assert!(e.message.contains("data type DtFloat16"), "{}", e.message);
    }

    /// Every output of the model, by LibTorch and by the reference; the operations of the model are returned.
    fn parity(src: &str, given: &Inputs) -> BTreeSet<String> {
        let ir = ir_of(src);
        let (expected, got) = (reference(&ir, given), torch(&ir, given));
        assert_eq!(
            got.keys().collect::<Vec<_>>(),
            expected.keys().collect::<Vec<_>>(),
            "the outputs"
        );
        for (name, e) in &expected {
            assert_close(name, &got[name], e);
        }
        ir.entities["moqui.math.Transformation"]
            .values()
            .filter_map(|a| a.get("transformationTypeEnumId").cloned())
            .collect()
    }

    const TENSOR_OPS: &str =
        "definition TensorOps \"The operations LibTorch runs, one each\" : DeepLearningModel, Inference

  let A, B ∈ ℝ^{2×3},  u, v ∈ ℝ^{3},  M ∈ ℝ^{3×3},  W ∈ ℝ^{3×4},  c ∈ ℝ^{4}

  s₁ ≔ A + B
  s₂ ≔ A − B
  s₃ ≔ A ⊙ B
  s₄ ≔ A / B
  s₅ ≔ −A
  s₆ ≔ A³
  s₇ ≔ √B
  s₈ ≔ exp(A)
  s₉ ≔ log(B)
  s₁₀ ≔ cos(A)
  s₁₁ ≔ sin(A)
  s₁₂ ≔ tanh(A)
  s₁₃ ≔ |A|
  s₁₄ ≔ ReLU(A)
  s₁₅ ≔ GELU(A)
  s₁₆ ≔ SiLU(A)
  s₁₇ ≔ σ(A)
  s₁₈ ≔ softmax(A)
  p ≔ A W
  t ≔ Aᵀ
  o ≔ u ⊗ v
  f ≔ A W + c
  n ≔ ‖M‖_F
  g₁ ≔ diag(M)
  g₂ ≔ triu(M)
  g₃ ≔ band_{−1,0}(M)
  g₄ ≔ M[1:2, 2:3]
  l₁ ≔ LN(A)
  l₂ ≔ RMSNorm(A)

model ops ≔ TensorOps solved by Direct
";

    const LOSS_OPS: &str =
        "definition LossOps \"The losses, each with its reductions and targets\" : DeepLearningModel, Inference

  let a, b ∈ ℝ^{3×2},  z ∈ ℝ^{4×3},  q ∈ ℝ^{4×3},  k ∈ ℝ^4,  w ∈ ℝ^3
  let T ∈ ℝ^{2×3×2},  m ∈ ℝ^{2×2},  s ∈ ℝ
  let y ∈ 𝔹^4

  l₁ ≔ mse_loss(a, b)
  l₂ ≔ mse_loss(a, b; reduction = \"none\")
  l₃ ≔ l1_loss(a, b)
  l₄ ≔ l1_loss(a, b; reduction = \"sum\")
  l₅ ≔ bce_with_logits(a, b)
  l₆ ≔ bce_with_logits(a, b; reduction = \"none\")
  l₇ ≔ cross_entropy(z, k)
  l₈ ≔ cross_entropy(z, k; weights = w, label_smoothing = 0.3)
  l₉ ≔ cross_entropy(z, k; weights = w, label_smoothing = 0.3, reduction = \"none\")
  c₁ ≔ cross_entropy(z, q)
  c₂ ≔ cross_entropy(z, q; weights = w, label_smoothing = 0.3)
  c₃ ≔ cross_entropy(z, q; weights = w, reduction = \"sum\")
  c₄ ≔ cross_entropy(T, m; weights = w)
  c₅ ≔ cross_entropy(T, m; reduction = \"none\")
  c₆ ≔ cross_entropy(w, s)
  c₇ ≔ cross_entropy(z, y; reduction = \"none\")
  d ≔ Dropout(a; p = 0.9)

model losses ≔ LossOps solved by Direct
";

    const INDEXED_OPS: &str =
        "definition IndexedOps \"Sums, dot product, element, attention\" : DeepLearningModel, Inference

  let I, J be sets
  let a ∈ ℝ^{I×J},  u, v ∈ ℝ^J
  let Q, K, V ∈ ℝ^{4×2}

  d ≔ Σ_{j∈J} u_j v_j
  r ≔ Σ_{j∈J} a_{ij}
  e ≔ u_{second}
  z ≔ Attention(Q; K, V)
  z₁ ≔ Attention(Q; K, V, scale = 0.3)

model indexed ≔ IndexedOps solved by Direct
  where I = {p, q},  J = {first, second, third}
";

    const ELEMENTWISE_OPS: &str =
        "definition ElementwiseOps \"Element-wise functions of 2-bis a\" : DeepLearningModel, Inference

  let A, B, R ∈ ℝ^{2×3},  u ∈ ℝ^{3}

  e₁ ≔ tan(A)
  e₂ ≔ sinh(A)
  e₃ ≔ cosh(A)
  e₄ ≔ acos(tanh(A))
  e₅ ≔ asin(tanh(A))
  e₆ ≔ atan(A)
  e₇ ≔ acosh(B + 1)
  e₈ ≔ asinh(A)
  e₉ ≔ atanh(tanh(A))
  e₁₀ ≔ erf(A)
  e₁₁ ≔ expm1(A)
  e₁₂ ≔ log1p(B)
  e₁₃ ≔ log2(B)
  e₁₄ ≔ log10(B)
  e₁₅ ≔ ceil(R)
  e₁₆ ≔ floor(R)
  e₁₇ ≔ trunc(R)
  e₁₈ ≔ round(R)
  e₁₉ ≔ sign(R)
  e₂₀ ≔ reciprocal(B)
  e₂₁ ≔ rsqrt(B)
  e₂₂ ≔ clamp(A; lower = −1, upper = 0.5)
  e₂₃ ≔ clamp(A; upper = 0.5)
  e₂₄ ≔ hardtanh(A)
  e₂₅ ≔ ELU(A; alpha = 0.7)
  e₂₆ ≔ LeakyReLU(A; slope = 0.2)
  e₂₇ ≔ atan2(A, R)
  e₂₈ ≔ fmod(A, B)
  e₂₉ ≔ remainder(A, B)
  e₃₀ ≔ maximum(A, u)
  e₃₁ ≔ minimum(A, R)
  e₃₂ ≔ (u, 2, u)
  e₃₃ ≔ B^{A}

model elementwise ≔ ElementwiseOps solved by Direct
";

    const BOOLEAN_OPS: &str = "definition BooleanOps \"Booleans of 2-bis b\" : DeepLearningModel, Inference

  let A, R ∈ ℝ^{2×3},  u ∈ ℝ^{3},  k, j ∈ ℤ^{2×3}

  b₁ ≔ A > R
  b₂ ≔ A ≥ u
  b₃ ≔ A < 0
  b₄ ≔ A ≤ R
  b₅ ≔ R = 1
  b₆ ≔ R ≠ 1
  b₇ ≔ A > 0 ∧ R < 1
  b₈ ≔ A > 0 ∨ R < 1
  b₉ ≔ ¬(A > R)
  b₁₀ ≔ xor(A > 0, R > 0)
  b₁₁ ≔ where(A > R, A, R)
  b₁₂ ≔ where(A > 0, A > R, R > 0)
  b₁₃ ≔ 2 𝟙(A > u) + A
  b₁₄ ≔ isnan(log(A))
  b₁₅ ≔ isinf(1 / R)
  b₁₆ ≔ bitwise_and(k, j)
  b₁₇ ≔ bitwise_or(k, j)
  b₁₈ ≔ bitwise_xor(k, j)
  b₁₉ ≔ bitwise_not(k)
  b₂₀ ≔ bitwise_and(A > 0, R > 0)
  b₂₁ ≔ bitwise_not(A > 0)

model booleans ≔ BooleanOps solved by Direct
";

    const SHAPE_OPS: &str = "definition ShapeOps \"Shape functions of 2-bis d\" : DeepLearningModel, Inference

  let A ∈ ℝ^{2×3},  B ∈ ℝ^{1×3},  T ∈ ℝ^{2×3×4},  v ∈ ℝ^4

  s₁ ≔ cat(A, B)
  s₂ ≔ cat(T, T; dim = −1)
  p₁ p₂ ≔ split(T; sizes = (1, 3), dim = 3)
  s₃ ≔ squeeze(B)
  s₄ ≔ squeeze(B; dim = 1)
  s₅ ≔ unsqueeze(T; dim = 4)
  s₆ ≔ unsqueeze(v; dim = 1)
  s₇ ≔ expand(B; shape = (2, 2, −1))
  s₈ ≔ repeat(A; repeats = (2, 1, 3))
  s₉ ≔ flip(T; dims = (1, 3))
  s₁₀ ≔ pad(T; pad = (1, 2, 0, 1), value = 0.5)
  s₁₁ ≔ pad(A; pad = (−1, 1))
  s₁₂ ≔ reflection_pad(T; pad = (2, 1, 1, 1))
  s₁₃ ≔ replication_pad(v; pad = (3, 1))
  s₁₄ ≔ circular_pad(T; pad = (1, 4, 2, 0, 1, 1))

model shapes ≔ ShapeOps solved by Direct
";

    const INDEX_OPS: &str = "definition IndexOps \"Indexing of 2-bis d\" : DeepLearningModel, Inference

  let A, Y ∈ ℝ^{2×3},  S, G, H ∈ ℝ^{2×2},  J, B ∈ ℝ^{1×3},  p, u ∈ ℝ^3,  q ∈ ℝ^1,  r, c, w ∈ ℝ^2

  g₁ ≔ gather(A; dim = 2, index = G)
  g₂ ≔ gather(A; dim = 1, index = J)
  i₁ ≔ index_select(A; dim = 2, index = p)
  s₁ ≔ scatter(A; dim = 2, index = H, src = S)
  s₂ ≔ scatter(A; dim = 2, index = H, value = 9)
  s₃ ≔ scatter_add(A; dim = 2, index = G, src = S)
  s₄ ≔ scatter_reduce(A; dim = 2, index = G, src = S, reduce = \"amax\")
  s₅ ≔ scatter_reduce(A; dim = 2, index = G, src = S, reduce = \"mean\", include_self = 0)
  s₆ ≔ scatter_reduce(A; dim = 2, index = G, src = S, reduce = \"prod\")
  s₇ ≔ scatter_reduce(A; dim = 2, index = G, src = S, reduce = \"sum\")
  s₈ ≔ scatter_reduce(A; dim = 2, index = G, src = S, reduce = \"amin\", include_self = 0)
  a₁ ≔ index_add(A; dim = 1, index = q, src = B)
  a₂ ≔ index_copy(A; dim = 1, index = q, src = B)
  a₃ ≔ index_fill(A; dim = 2, index = p, value = 0.5)
  a₄ ≔ index_put(A; indices = (r, c), values = w)
  a₅ ≔ index_put(A; indices = (r, c), values = w, accumulate = 1)
  a₆ ≔ index_put(A; indices = q, values = B)
  c₁ ≔ select_scatter(A; src = u, dim = 1, index = 2)
  c₂ ≔ slice_scatter(A; src = S, dim = 2, start = 1, end = 3, step = 2)
  c₃ ≔ diagonal_scatter(A; src = w, offset = 1)
  n₁ ≔ nonzero(Y)
  n₂ ≔ nonzero(A > 0)

model indexing ≔ IndexOps solved by Direct
";

    const VISION_OPS: &str =
        "definition VisionOps \"Convolution and pooling of 2-bis e\" : DeepLearningModel, Inference

  let x ∈ ℝ^{1×2×5×5},  W ∈ ℝ^{3×2×3×3},  b ∈ ℝ^3,  v ∈ ℝ^{2×7},  K ∈ ℝ^{4×1×3}
  let u ∈ ℝ^{1×1×3×3×3},  C ∈ ℝ^{2×1×2×2×2}

  y₁ ≔ conv2d(x; W, b, stride = 2, padding = 1)
  y₂ ≔ conv1d(v; weight = K, padding = 2, dilation = 2, groups = 2)
  y₃ ≔ conv3d(u; weight = C)
  m₁ ≔ max_pool2d(x; kernel_size = 2, ceil_mode = 1)
  m₂ ≔ max_pool1d(v; kernel_size = 3, stride = 2, padding = 1, dilation = 2)
  m₃ ≔ max_pool3d(u; kernel_size = 2, stride = 1)
  a₁ ≔ avg_pool2d(x; kernel_size = (3, 2), stride = 1, padding = (1, 0))
  a₂ ≔ avg_pool2d(x; kernel_size = 3, stride = 2, padding = 1, count_include_pad = 0)
  a₃ ≔ avg_pool1d(v; kernel_size = 2, ceil_mode = 1)
  a₄ ≔ avg_pool2d(x; kernel_size = 2, divisor_override = 3)
  a₅ ≔ avg_pool3d(u; kernel_size = (1, 2, 2))
  a₆ ≔ avg_pool2d(x; kernel_size = 3, stride = 2, padding = 1, ceil_mode = 1)
  a₇ ≔ avg_pool1d(v; kernel_size = 3, stride = 2, padding = 1, divisor_override = 2)
  p₁ ≔ adaptive_avg_pool1d(v; output_size = 3)
  p₂ ≔ adaptive_max_pool2d(x; output_size = (2, 3))
  p₃ ≔ adaptive_avg_pool3d(u; output_size = 2)
  p₄ ≔ adaptive_max_pool1d(v; output_size = 4)
  p₅ ≔ adaptive_avg_pool2d(x; output_size = 3)
  p₆ ≔ adaptive_max_pool3d(u; output_size = (1, 2, 3))

model vision ≔ VisionOps solved by Direct
";

    const PATCH_OPS: &str =
        "definition PatchOps \"Patches, bags and distances of 2-bis e\" : DeepLearningModel, Inference

  let I ∈ ℝ^{1×2×4×5},  J ∈ ℝ^{2×3×4},  U ∈ ℝ^{1×12×9},  V ∈ ℝ^{1×8×15},  K ∈ ℝ^{8×4}
  let W ∈ ℝ^{5×3},  i, w ∈ ℝ^{2×3},  X ∈ ℝ^{2×3×3},  Y ∈ ℝ^{2×2×3},  M ∈ ℝ^{4×3}

  f₁ ≔ unfold(I; kernel_size = (2, 3))
  f₂ ≔ unfold(I; kernel_size = 2, dilation = (1, 2), padding = 1, stride = (2, 1))
  f₃ ≔ unfold(J; kernel_size = 2, stride = 2)
  f₄ ≔ fold(U; output_size = (4, 5), kernel_size = (2, 3))
  f₅ ≔ fold(V; output_size = (4, 5), kernel_size = 2, dilation = (1, 2), padding = 1, stride = (2, 1))
  f₆ ≔ fold(K; output_size = (3, 4), kernel_size = 2, stride = (1, 2))
  e₁ ≔ embedding_bag(i; W, mode = \"sum\")
  e₂ ≔ embedding_bag(i; W)
  e₃ ≔ embedding_bag(i; W, mode = \"max\")
  e₄ ≔ embedding_bag(i; W, mode = \"sum\", per_sample_weights = w)
  c₁ ≔ cdist(X, Y)
  c₂ ≔ cdist(X, Y; p = 1)
  c₃ ≔ cdist(X, Y; p = 3.5)
  c₄ ≔ cdist(X, Y; p = 0)
  c₅ ≔ cdist(squeeze(X[1, :, :]; dim = 1), squeeze(Y[2, :, :]; dim = 1))
  p₁ ≔ pdist(M)
  p₂ ≔ pdist(M; p = 1)
  p₃ ≔ pdist(M; p = 0.5)
  p₄ ≔ pdist(M; p = 0)

model patches ≔ PatchOps solved by Direct
";

    const SAMPLING_OPS: &str =
        "definition SamplingOps \"Normalization, interpolation and sampling of 2-bis e\" : DeepLearningModel, Inference

  let x ∈ ℝ^{2×3×4},  γ, β, μ, ν ∈ ℝ^3,  q ∈ ℝ^{1×4×2×4},  δ, ε ∈ ℝ^4
  let I ∈ ℝ^{1×2×3×4},  l ∈ ℝ^{1×1×5},  V ∈ ℝ^{1×1×2×2×2},  G ∈ ℝ^{1×2×3×2}

  b₁ ≔ BatchNorm(x; γ, β)
  b₂ ≔ batch_norm(x; γ, β, mean = μ, var = ν)
  b₃ ≔ BatchNorm(q)
  g₁ ≔ GroupNorm(q; weight = δ, bias = ε, groups = 2)
  g₂ ≔ group_norm(q; groups = 4)
  n₁ ≔ InstanceNorm(x; γ, β)
  n₂ ≔ instance_norm(q)
  u₁ ≔ interpolate(I; scale_factor = 2)
  u₂ ≔ interpolate(I; size = (5, 7), mode = \"nearest-exact\")
  u₃ ≔ interpolate(I; size = (5, 6), mode = \"bilinear\")
  u₄ ≔ interpolate(I; scale_factor = (1.5, 2.5), mode = \"bilinear\")
  u₅ ≔ interpolate(I; size = (4, 7), mode = \"bilinear\", align_corners = 1)
  u₆ ≔ interpolate(I; size = (5, 6), mode = \"bicubic\")
  u₇ ≔ interpolate(I; scale_factor = 2, mode = \"bicubic\", align_corners = 1)
  u₈ ≔ interpolate(l; size = 8, mode = \"linear\")
  u₉ ≔ interpolate(V; scale_factor = 1.5, mode = \"trilinear\")
  u₁₀ ≔ interpolate(l; size = 3)
  u₁₁ ≔ interpolate(V; size = (3, 3, 4), mode = \"nearest-exact\")
  u₁₂ ≔ interpolate(l; scale_factor = 1.7, mode = \"nearest-exact\")
  s₁ ≔ grid_sample(I; grid = G)
  s₂ ≔ grid_sample(I; grid = G, mode = \"nearest\", padding_mode = \"border\")
  s₃ ≔ grid_sample(I; grid = G, padding_mode = \"reflection\", align_corners = 1)
  s₄ ≔ grid_sample(I; grid = G, mode = \"bicubic\")
  s₅ ≔ grid_sample(I; grid = G, mode = \"bicubic\", padding_mode = \"reflection\")
  s₆ ≔ grid_sample(I; grid = G, padding_mode = \"border\", align_corners = 1)
  s₇ ≔ grid_sample(I; grid = G, mode = \"nearest\", padding_mode = \"reflection\")

model sampling ≔ SamplingOps solved by Direct
";

    const REDUCTION_OPS: &str =
        "definition ReductionOps \"Reductions and sorting of 2-bis c\" : DeepLearningModel, Inference

  let A ∈ ℝ^{2×3},  T ∈ ℝ^{2×3×4}

  r₁ ≔ sum(A; dim = 2)
  r₂ ≔ mean(T; dim = 1, keepdim = 1)
  r₃ ≔ prod(A)
  r₄ ≔ var(T; dim = −1)
  r₅ ≔ var(A; correction = 0)
  r₆ ≔ max(T; dim = 2)
  r₇ ≔ amin(A)
  r₈ ≔ max(A, 2)
  r₉ ≔ argmax(T; dim = 3)
  r₁₀ ≔ argmin(A)
  r₁₁ ≔ any(A > 1; dim = 1)
  r₁₂ ≔ cumsum(T; dim = 2)
  r₁₃ ≔ sort(A; descending = 1)
  r₁₄ ≔ topk(T; k = 2, dim = 2)
  r₁₅ ≔ log_softmax(T)
  r₁₆ ≔ min(A; dim = 1)
  r₁₇ ≔ topk(A; k = 1, largest = 0)
  r₁₈ ≔ sort(T; dim = 1)
  r₁₉ ≔ mean(A; keepdim = 1)
  r₂₀ ≔ softmax(T; dim = 2)

model reductions ≔ ReductionOps solved by Direct
";

    const HEAD_OPS: &str = "definition HeadOps \"Heads of a decoder: reshape, permute, slice\" : DeepLearningModel, Inference

  let x ∈ ℝ^{2×3×8},  M ∈ ℝ^{3×3},  q, k ∈ ℝ^{2×3×2×2},  z ∈ ℝ^{2×3×4}

  q ≔ reshape(x[:, :, 1:4])
  k ≔ reshape(x[:, :, 5:8])
  a ≔ Attention(RoPE(permute(q; axes = (1, 3, 2, 4))); K = RoPE(permute(k; axes = (1, 3, 2, 4))), V = permute(k; axes = (1, 3, 2, 4)), mask = M)
  z ≔ reshape(permute(a; axes = (1, 3, 2, 4)))

model heads ≔ HeadOps solved by Direct
";

    const FUNCTION_OPS: &str =
        "definition FunctionOps \"Functions at a point, of functions, along a vector\" : DeepLearningModel, Inference

  let x, z ∈ ℝ,  u ∈ ℝ^{3},  v, r ∈ ℝ^{3},  M ∈ ℝ^{3×3}

  f(x)    ≔ x² sin(x) + 1
  g(x, z) ≔ f(x z) − f(z)
  n(v)    ≔ M v + u
  p ≔ f(2)
  q ≔ g(f(1), 0.5)
  a ≔ f(u)
  b ≔ n(n(u))
  c ≔ p

model functions ≔ FunctionOps solved by Direct
";

    const NAMED_OPS: &str = "definition NamedOps \"Activations, reductions, shapes, classes and losses of Candle\" : DeepLearningModel, Inference

  let X ∈ ℝ^{2×3×4},  a, w ∈ ℝ^{3},  M ∈ ℝ^{2×6},  Z ∈ ℝ^{4×3},  y ∈ ℤ^{4},  P, Q, B ∈ ℝ^{2×3},  t ∈ ℝ^{9},  k ∈ 𝔹^{4},  c ∈ ℝ

  s₁ ≔ selu(X)
  s₂ ≔ mish(t)
  s₃ ≔ hard_sigmoid(t)
  s₄ ≔ prelu(X; weight = a)
  s₅ ≔ PReLU(t; weight = c)
  s₆ ≔ swiglu(M)
  s₇ ≔ logsumexp(X)
  s₈ ≔ logsumexp(X; dim = 2, keepdim = 1)
  s₉ ≔ argsort(Z; dim = 1)
  s₁₀ ≔ argsort(Z; descending = 1)
  s₁₁ ≔ stack(P, Q, B; dim = 2)
  s₁₂ ≔ roll(X; shifts = (1, −2), dims = (2, 3))
  s₁₃ ≔ roll(X; shifts = 5)
  s₁₄ ≔ one_hot(y; classes = 3)
  s₁₅ ≔ one_hot(k; classes = 2)
  s₁₆ ≔ nll_loss(log_softmax(Z; dim = 2), y; weights = w)
  s₁₇ ≔ nll_loss(Z, y; reduction = \"none\")
  s₁₈ ≔ huber_loss(P, Q; delta = 0.5)
  s₁₉ ≔ huber_loss(P, Q; reduction = \"sum\")
  s₂₀ ≔ prelu(t; weight = t)
  s₂₁ ≔ windows(X; length = 2, step = 1, dim = 3)
  s₂₂ ≔ windows(t; length = 4, step = 2)

model named ≔ NamedOps solved by Direct
";

    const ARRAY_OPS: &str = "definition Arrays \"Arrays of known numbers, grids, element types and draws\" : DeepLearningModel, Inference

  let x ∈ ℝ^{3},  y ∈ ℝ^{2},  z ∈ ℝ^{4},  c ∈ ℝ,  v ∈ ℝ^{8},  u ∈ ℝ^{6},  m ∈ ℝ^{3},  s ∈ ℝ^{3}

  a₁ ≔ zeros(2, 3)
  a₂ ≔ ones(4)
  a₃ ≔ full(c; shape = (2, 2))
  a₄ ≔ arange(0, 1; step = 0.1)
  a₅ ≔ arange(5, −2; step = −1.5)
  g₁ g₂ ≔ meshgrid(x, y)
  h₁ h₂ h₃ ≔ meshgrid(x, y, z; indexing = \"xy\")
  d₁ ≔ to_dtype(v; dtype = \"F32\")
  d₂ ≔ to_dtype(v; dtype = \"F16\")
  d₃ ≔ to_dtype(v; dtype = \"BF16\")
  d₄ ≔ to_dtype(u; dtype = \"I64\")
  d₅ ≔ to_dtype(u; dtype = \"I32\")
  d₆ ≔ to_dtype(u; dtype = \"U32\")
  d₇ ≔ to_dtype(u; dtype = \"U8\")
  r₁ ≔ random(11; distribution = normal(0, 1), shape = (2, 3))
  r₂ ≔ random(12; distribution = normal(m, s))
  r₃ ≔ random(13; distribution = uniform_integer(1, 6), shape = 7, stream = 2)

model arrays ≔ Arrays solved by Direct
";

    const TRANSPOSED_OPS: &str = "definition Transposed \"Transposed convolutions\" : DeepLearningModel, Inference

  let x ∈ ℝ^{2×4×5},  W ∈ ℝ^{4×3×3},  b ∈ ℝ^{3},  H ∈ ℝ^{4×2×2},  q ∈ ℝ^{2×4×3×3},  G ∈ ℝ^{4×1×2×2},  r ∈ ℝ^{2×3×3×2},  L ∈ ℝ^{2×2×2×2×2}

  t₁ ≔ conv_transpose1d(x; weight = W, bias = b, stride = 2, padding = 1, output_padding = 1)
  t₂ ≔ conv_transpose1d(x; weight = H, groups = 2, stride = 3, dilation = 2)
  t₃ ≔ conv_transpose2d(q; weight = G, groups = 4, stride = (2, 1), output_padding = (1, 0))
  t₄ ≔ conv_transpose3d(r; weight = L, stride = (1, 2, 1), dilation = (1, 1, 2))

model transposed ≔ Transposed solved by Direct
";

    const RECURRENT_OPS: &str = "definition Recurrent \"Recurrent layers and the Gumbel softmax\" : DeepLearningModel, Inference

  let x ∈ ℝ^{4×3},  z ∈ ℝ^{2×4×3},  W ∈ ℝ^{8×3},  U ∈ ℝ^{8×2},  b ∈ ℝ^{8},  b_U ∈ ℝ^{8},  h₀ ∈ ℝ^{2},  s ∈ ℝ^{2×2}
  let V ∈ ℝ^{6×3},  R ∈ ℝ^{6×2},  a ∈ ℝ^{6},  l ∈ ℝ^{2×5}
  let q ∈ ℝ^{3×1×2},  k ∈ ℝ^{3×1×2},  u ∈ ℝ^{3×2×2},  c ∈ ℝ^{3×2},  f ∈ ℝ^{3×2},  e ∈ ℝ^{2},  A ∈ ℝ^{2},  n ∈ ℝ^{3×2×2},  m ∈ ℝ^{2},  P ∈ ℝ^{2×2×2}

  y₁ ≔ lstm(x; W, U, b, b_U)
  y₂ ≔ lstm(z; W, U, b, b_U, hidden = s, cell = h₀, output = \"cell\")
  y₃ ≔ gru(x; weight = V, recurrent = R, bias = a, recurrent_bias = a)
  y₄ ≔ gru(z; weight = V, recurrent = R, hidden = s)
  g₁ ≔ gumbel_softmax(l; seed = 5, temperature = 0.3)
  g₂ ≔ gumbel_softmax(l; seed = 5, stream = 1, dim = 1, hard = 1)
  o₁ ≔ gated_delta_net(q; key = k, value = u, beta = c, alpha = f, dt_bias = e, decay = A, gate = n, weight = m, state = P, output = \"state\")
  o₂ ≔ gated_delta_net(q; key = k, value = u, beta = c, alpha = f, dt_bias = e, decay = A, gate = n, weight = m, scale = 0.3, gate_activation = \"sigmoid\")

model recurrent ≔ Recurrent solved by Direct
";

    #[test]
    fn every_operation_matches_the_reference() {
        let mut seen = parity(
            TENSOR_OPS,
            &inputs(vec![
                ("A", values(&[2, 3], 1, false)),
                ("B", values(&[2, 3], 2, true)),
                ("u", values(&[3], 3, false)),
                ("v", values(&[3], 4, false)),
                ("M", values(&[3, 3], 5, false)),
                ("W", values(&[3, 4], 6, false)),
                ("c", values(&[4], 7, false)),
            ]),
        );
        seen.extend(parity(
            INDEXED_OPS,
            &inputs(vec![
                ("a", values(&[2, 3], 8, false)),
                ("u", values(&[3], 9, false)),
                ("v", values(&[3], 10, false)),
                ("Q", values(&[4, 2], 11, false)),
                ("K", values(&[4, 2], 12, false)),
                ("V", values(&[4, 2], 13, false)),
            ]),
        ));
        seen.extend(encodings_and_block());
        seen.extend(parity(
            FUNCTION_OPS,
            &inputs(vec![("M", values(&[3, 3], 14, false)), ("u", values(&[3], 15, false))]),
        ));
        seen.extend(embedding_by_hand());
        seen.extend(parity(
            ELEMENTWISE_OPS,
            &inputs(vec![
                ("A", values(&[2, 3], 16, false)),
                ("B", values(&[2, 3], 17, true)),
                ("R", values(&[2, 3], 0, false)),
                ("u", values(&[3], 18, false)),
            ]),
        ));
        seen.extend(parity(
            BOOLEAN_OPS,
            &inputs(vec![
                ("A", values(&[2, 3], 19, false)),
                (
                    "R",
                    TensorData::new(vec![2, 3], vec![1.0, 0.0, -1.0, 2.0, 1.0, -0.5]).unwrap(),
                ),
                ("u", values(&[3], 20, false)),
                (
                    "k",
                    TensorData::new(vec![2, 3], vec![6.0, 3.0, -5.0, 12.0, 0.0, 7.0]).unwrap(),
                ),
                (
                    "j",
                    TensorData::new(vec![2, 3], vec![3.0, 5.0, 2.0, -1.0, 9.0, 7.0]).unwrap(),
                ),
            ]),
        ));
        seen.extend(parity(
            REDUCTION_OPS,
            &inputs(vec![
                ("A", values(&[2, 3], 21, false)),
                ("T", values(&[2, 3, 4], 22, false)),
            ]),
        ));
        seen.extend(parity(
            SHAPE_OPS,
            &inputs(vec![
                ("A", values(&[2, 3], 23, false)),
                ("B", values(&[1, 3], 24, false)),
                ("T", values(&[2, 3, 4], 25, false)),
                ("v", values(&[4], 26, false)),
            ]),
        ));
        let fixed = |shape: Vec<usize>, data: &[f64]| TensorData::new(shape, data.to_vec()).unwrap();
        seen.extend(parity(
            SAMPLING_OPS,
            &inputs(vec![
                ("x", values(&[2, 3, 4], 39, false)),
                ("γ", values(&[3], 40, false)),
                ("β", values(&[3], 41, false)),
                ("μ", values(&[3], 42, false)),
                ("ν", values(&[3], 43, true)),
                ("q", values(&[1, 4, 2, 4], 44, false)),
                ("δ", values(&[4], 45, false)),
                ("ε", values(&[4], 46, false)),
                ("I", values(&[1, 2, 3, 4], 47, false)),
                ("l", values(&[1, 1, 5], 48, false)),
                ("V", values(&[1, 1, 2, 2, 2], 49, false)),
                (
                    "G",
                    fixed(
                        vec![1, 2, 3, 2],
                        &[-1.0, -1.0, 0.3, -0.2, 1.2, 0.5, 0.9, 1.1, -0.6, 0.4, 0.0, 0.0],
                    ),
                ),
            ]),
        ));
        seen.extend(parity(
            LOSS_OPS,
            &inputs(vec![
                ("a", values(&[3, 2], 60, false)),
                ("b", values(&[3, 2], 61, true)),
                ("z", values(&[4, 3], 62, false)),
                ("q", values(&[4, 3], 63, true)),
                ("k", fixed(vec![4], &[3.0, 1.0, 1.0, 2.0])),
                ("w", values(&[3], 64, true)),
                ("T", values(&[2, 3, 2], 65, false)),
                ("m", fixed(vec![2, 2], &[1.0, 3.0, 2.0, 2.0])),
                ("s", fixed(vec![], &[2.0])),
                ("y", fixed(vec![4], &[0.0, 1.0, 1.0, 0.0])),
            ]),
        ));
        seen.extend(parity(
            PATCH_OPS,
            &inputs(vec![
                ("I", values(&[1, 2, 4, 5], 50, false)),
                ("J", values(&[2, 3, 4], 51, false)),
                ("U", values(&[1, 12, 9], 52, false)),
                ("V", values(&[1, 8, 15], 53, false)),
                ("K", values(&[8, 4], 54, false)),
                ("W", values(&[5, 3], 55, false)),
                ("i", fixed(vec![2, 3], &[4.0, 0.0, 2.0, 1.0, 1.0, 3.0])),
                ("w", values(&[2, 3], 56, false)),
                ("X", values(&[2, 3, 3], 57, false)),
                ("Y", values(&[2, 2, 3], 58, false)),
                ("M", values(&[4, 3], 59, false)),
            ]),
        ));
        seen.extend(parity(
            VISION_OPS,
            &inputs(vec![
                ("x", values(&[1, 2, 5, 5], 32, false)),
                ("W", values(&[3, 2, 3, 3], 33, false)),
                ("b", values(&[3], 34, false)),
                ("v", values(&[2, 7], 35, false)),
                ("K", values(&[4, 1, 3], 36, false)),
                ("u", values(&[1, 1, 3, 3, 3], 37, false)),
                ("C", values(&[2, 1, 2, 2, 2], 38, false)),
            ]),
        ));
        seen.extend(parity(
            INDEX_OPS,
            &inputs(vec![
                ("A", values(&[2, 3], 27, false)),
                ("Y", fixed(vec![2, 3], &[0.0, 3.0, 0.0, 5.0, 0.0, 0.0])),
                ("S", values(&[2, 2], 28, false)),
                ("G", fixed(vec![2, 2], &[3.0, 1.0, 2.0, 2.0])),
                ("H", fixed(vec![2, 2], &[3.0, 1.0, 2.0, 1.0])),
                ("J", fixed(vec![1, 3], &[2.0, 1.0, 2.0])),
                ("B", values(&[1, 3], 29, false)),
                ("p", fixed(vec![3], &[3.0, 1.0, 3.0])),
                ("u", values(&[3], 30, false)),
                ("q", fixed(vec![1], &[2.0])),
                ("r", fixed(vec![2], &[1.0, 2.0])),
                ("c", fixed(vec![2], &[3.0, 1.0])),
                ("w", values(&[2], 31, false)),
            ]),
        ));
        seen.extend(parity(
            HEAD_OPS,
            &inputs(vec![
                ("x", values(&[2, 3, 8], 14, false)),
                ("M", values(&[3, 3], 15, false)),
            ]),
        ));
        seen.extend(parity(
            NAMED_OPS,
            &inputs(vec![
                ("X", values(&[2, 3, 4], 60, false)),
                ("a", values(&[3], 61, false)),
                ("w", values(&[3], 62, true)),
                ("M", values(&[2, 6], 63, false)),
                // equal values in a lane: their order is kept
                ("Z", fixed(vec![4, 3], &[0.5, -1.0, 0.5, 2.0, 2.0, -3.0, 0.0, 1.5, -0.25, -2.0, -2.0, -2.0])),
                ("y", fixed(vec![4], &[1.0, 3.0, 2.0, 3.0])),
                ("P", values(&[2, 3], 64, false)),
                ("Q", values(&[2, 3], 65, false)),
                ("B", values(&[2, 3], 66, false)),
                ("t", fixed(vec![9], &[-800.0, -50.0, -3.0, -0.5, 0.0, 0.75, 3.0, 50.0, 800.0])),
                ("k", fixed(vec![4], &[0.0, 1.0, 1.0, 0.0])),
                ("c", fixed(vec![], &[0.25])),
            ]),
        ));
        seen.extend(parity(
            TRANSPOSED_OPS,
            &inputs(vec![
                ("x", values(&[2, 4, 5], 80, false)),
                ("W", values(&[4, 3, 3], 81, false)),
                ("b", values(&[3], 82, false)),
                ("H", values(&[4, 2, 2], 83, false)),
                ("q", values(&[2, 4, 3, 3], 84, false)),
                ("G", values(&[4, 1, 2, 2], 85, false)),
                ("r", values(&[2, 3, 3, 2], 86, false)),
                ("L", values(&[2, 2, 2, 2, 2], 87, false)),
            ]),
        ));
        seen.extend(parity(
            RECURRENT_OPS,
            &inputs(vec![
                ("x", values(&[4, 3], 90, false)),
                ("z", values(&[2, 4, 3], 91, false)),
                ("W", values(&[8, 3], 92, false)),
                ("U", values(&[8, 2], 93, false)),
                ("b", values(&[8], 94, false)),
                ("b_U", values(&[8], 95, false)),
                ("h₀", values(&[2], 96, false)),
                ("s", values(&[2, 2], 97, false)),
                ("V", values(&[6, 3], 98, false)),
                ("R", values(&[6, 2], 99, false)),
                ("a", values(&[6], 100, false)),
                ("l", values(&[2, 5], 101, false)),
                ("q", values(&[3, 1, 2], 102, false)),
                ("k", values(&[3, 1, 2], 103, false)),
                ("u", values(&[3, 2, 2], 104, false)),
                ("c", values(&[3, 2], 105, false)),
                ("f", values(&[3, 2], 106, false)),
                ("e", values(&[2], 107, false)),
                ("A", fixed(vec![2], &[-0.5, -1.5])),
                ("n", values(&[3, 2, 2], 108, false)),
                ("m", values(&[2], 109, false)),
                ("P", values(&[2, 2, 2], 110, false)),
            ]),
        ));
        seen.extend(parity(
            ARRAY_OPS,
            &inputs(vec![
                ("x", values(&[3], 70, false)),
                ("y", values(&[2], 71, false)),
                ("z", values(&[4], 72, false)),
                ("c", fixed(vec![], &[-0.75])),
                ("v", fixed(vec![8], &[1.0 / 3.0, 65519.0, 65520.0, 1e-8, -2.7, 300.5, 1.00390625, 1.01171875])),
                ("u", fixed(vec![6], &[0.0, 2.7, 255.9, 7.5, 100.0, 0.25])),
                ("m", fixed(vec![3], &[-1.0, 0.0, 10.0])),
                ("s", fixed(vec![3], &[0.5, 1.0, 2.0])),
            ]),
        ));
        let all: BTreeSet<String> = OPERATIONS.iter().map(|s| s.to_string()).collect();
        assert_eq!(
            all.difference(&seen).collect::<Vec<_>>(),
            Vec::<&String>::new(),
            "operations without a parity test"
        );
    }

    #[test]
    fn linear_relu_of_the_corpus_matches_the_reference() {
        let src = std::fs::read_to_string(component().join("test/math/linear_relu.math")).unwrap();
        parity(
            &src,
            &inputs(vec![
                ("x", values(&[1, 4], 1, false)),
                ("W", values(&[4, 8], 2, false)),
                ("b", values(&[8], 3, false)),
            ]),
        );
    }

    /// A fixture of groovy-math, after checking its sha256 against the `config.json` of its folder.
    fn fixture(folder: &str, rel: &str) -> TensorData {
        use sha2::{Digest, Sha256};
        let dir = component().join("test/fixtures/groovy-math").join(folder);
        let bytes = std::fs::read(dir.join(rel)).unwrap_or_else(|e| panic!("{folder}/{rel}: {e}"));
        let config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let expected = config["checksums"][rel]
            .as_str()
            .unwrap_or_else(|| panic!("{rel} has no checksum"));
        let got: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(got, expected, "checksum of {folder}/{rel}");
        math_engines::tensor::read_npy(&bytes).unwrap()
    }

    const ENCODINGS: &str = "definition Encodings \"Position encodings\" : DeepLearningModel, Inference

  let B = 2,  T = 6,  D = 16,  H = 2,  d = 8
  let x ∈ ℝ^{B×T×D},  q ∈ ℝ^{B×H×T×d}

  p ≔ PE(x)
  p₁₀₀ ≔ PE(x; maxTimescale = 100)
  ρ ≔ RoPE(q)
  ρ₅₀₀ ≔ RoPE(q; ropeTheta = 500)

model encodings ≔ Encodings solved by Direct
";

    const BLOCK: &str = "definition PreLnBlock \"Pre-LN transformer block\" : DeepLearningModel, Inference

  let B = 2,  T = 8,  D = 64,  F = 256,  H = 4
  let x ∈ ℝ^{B×T×D},  W_q, W_k, W_v, W_o ∈ ℝ^{D×D},  W₁ ∈ ℝ^{F×D},  W₂ ∈ ℝ^{D×F},
      b_q, b_k, b_v, b_o, b₂, γ₁, β₁, γ₂, β₂ ∈ ℝ^D,  b₁ ∈ ℝ^F

  a ≔ MHA(LN(x; γ₁, β₁); W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o, heads = H)
  r ≔ x + a
  y ≔ r + GELU(LN(r; γ₂, β₂) W₁ᵀ + b₁) W₂ᵀ + b₂

model block ≔ PreLnBlock solved by Direct
";

    /// PE, RoPE and the Pre-LN block with its MHA: LibTorch against the golden values (1e-6) and the reference.
    fn encodings_and_block() -> BTreeSet<String> {
        let ir = ir_of(ENCODINGS);
        let given = inputs(vec![
            ("x", fixture("decoder_ops", "ops/x.npy")),
            ("q", fixture("decoder_ops", "ops/rope_x.npy")),
        ]);
        let got = torch(&ir, &given);
        assert_close("PE", &got["p"], &fixture("decoder_ops", "ops/positional_encoding.npy"));
        assert_close(
            "PE timescale 100",
            &got["p₁₀₀"],
            &fixture("decoder_ops", "ops/positional_encoding_ts100.npy"),
        );
        assert_close("RoPE", &got["ρ"], &fixture("decoder_ops", "ops/rope.npy"));
        assert_close(
            "RoPE θ 500",
            &got["ρ₅₀₀"],
            &fixture("decoder_ops", "ops/rope_theta500.npy"),
        );
        let w = |f: &str| fixture("transformer_block", &format!("{f}.npy"));
        let block = [
            ("x", "input"),
            ("γ₁", "ln1_w"),
            ("β₁", "ln1_b"),
            ("W_q", "q_w"),
            ("b_q", "q_b"),
            ("W_k", "k_w"),
            ("b_k", "k_b"),
            ("W_v", "v_w"),
            ("b_v", "v_b"),
            ("W_o", "out_w"),
            ("b_o", "out_b"),
            ("γ₂", "ln2_w"),
            ("β₂", "ln2_b"),
            ("W₁", "ffn1_w"),
            ("b₁", "ffn1_b"),
            ("W₂", "ffn2_w"),
            ("b₂", "ffn2_b"),
        ];
        let block_ir = ir_of(BLOCK);
        let block_inputs = inputs(block.iter().map(|(s, f)| (*s, w(f))).collect());
        let got = torch(&block_ir, &block_inputs);
        assert_close(
            "Pre-LN block (MHA)",
            &got["y"],
            &fixture("decoder_ops", "dtype/golden_f64.npy"),
        );
        let mut seen = parity(ENCODINGS, &given);
        seen.extend(parity(BLOCK, &block_inputs));
        seen
    }

    #[test]
    fn shapes_that_do_not_fit_are_the_reference_error_not_a_panic() {
        // the translator accepts `A B` over sets; the shapes, `[2, 3]` and `[4, 2]`, meet only at the run
        let src = "definition Bad \"Shapes known at the run\" : DeepLearningModel, Inference\n\n  let I, J, K be sets\n  let A ∈ ℝ^{I×J},  B ∈ ℝ^{K×I}\n\n  C ≔ A B\n\nmodel bad ≔ Bad solved by Direct\n  where I = {p, q},  J = {a, b, c},  K = {x, y, z, w}\n";
        let ir = ir_of(src);
        let given = inputs(vec![("A", values(&[2, 3], 1, false)), ("B", values(&[4, 2], 2, false))]);
        let req = PlanRequest {
            defaults: defaults().into_iter().collect(),
            ..Default::default()
        };
        let expected = ReferenceProvider
            .compile(&ir, &req)
            .and_then(|mut p| p.execute(&given, &RunBudget::new(60, 1 << 30)))
            .unwrap_err();
        let e = run(&ir, None, &defaults(), &Default::default(), &given, &[]).unwrap_err();
        assert_eq!(e.code, expected.code, "{} / reference: {}", e.message, expected.message);
        assert_eq!(e.record, expected.record, "{}", e.message);
        assert_eq!(e.code, Some("E014"), "{}", e.message);
    }

    const EMBED: &str = "definition Embed \"Token embeddings\" : DeepLearningModel, Inference\n  let ids ∈ ℤ^{2×3},  W ∈ ℝ^{5×4}\n  h ≔ W[ids]\nmodel embed ≔ Embed solved by Direct\n";

    /// `W[ids]` is not run by the reference: its rows are picked here by hand.
    fn embedding_by_hand() -> BTreeSet<String> {
        let ir = ir_of(EMBED);
        let w = values(&[5, 4], 1, false);
        let ids = [4.0, 0.0, 2.0, 2.0, 1.0, 3.0];
        let given = inputs(vec![
            ("W", w.clone()),
            (
                "ids",
                TensorData {
                    shape: vec![2, 3],
                    data: ids.to_vec(),
                    imaginary: None,
                },
            ),
        ]);
        let got = torch(&ir, &given);
        let expected = TensorData {
            shape: vec![2, 3, 4],
            data: ids
                .iter()
                .flat_map(|&r| w.data[r as usize * 4..r as usize * 4 + 4].to_vec())
                .collect(),
            imaginary: None,
        };
        assert_close("W[ids]", &got["h"], &expected);
        BTreeSet::from(["TtEmbedding".to_string()])
    }

    #[test]
    fn an_id_outside_the_rows_of_the_weight_is_e019() {
        let ir = ir_of(EMBED);
        for bad in [5.0, -1.0, 1.5] {
            let given = inputs(vec![
                ("W", values(&[5, 4], 1, false)),
                (
                    "ids",
                    TensorData {
                        shape: vec![2, 3],
                        data: vec![0.0, 1.0, bad, 2.0, 3.0, 4.0],
                        imaginary: None,
                    },
                ),
            ]);
            let e = run(&ir, None, &defaults(), &Default::default(), &given, &[]).unwrap_err();
            assert_eq!(e.code, Some("E019"), "{}", e.message);
            assert_eq!(e.record.as_deref(), Some("Embed_h"));
            assert!(
                e.message.contains(&format!("id {bad} is not a row of W (0 to 4)")),
                "{}",
                e.message
            );
        }
    }

    #[test]
    fn an_operation_it_does_not_run_is_e013() {
        let src = "definition Inv \"An inverse\" : DeepLearningModel, Inference\n\n  let A ∈ ℝ^{2×2}\n\n  C ≔ A⁻¹\n\nmodel inv ≔ Inv solved by Direct\n";
        let ir = ir_of(src);
        let e = run(
            &ir,
            None,
            &defaults(),
            &Default::default(),
            &inputs(vec![("A", values(&[2, 2], 1, false))]),
            &[],
        )
        .unwrap_err();
        assert_eq!(e.code, Some("E013"), "{}", e.message);
        assert!(e.message.contains("TtMatrixInverse"), "{}", e.message);
    }

    /// `docs/Providers.md` states the engine's operations under `### \`MmsmLibTorch\``: they are `OPERATIONS`.
    #[test]
    fn providers_md_documents_exactly_its_operations() {
        let doc = std::fs::read_to_string(component().join("docs/Providers.md")).unwrap();
        let section = doc
            .split("### `MmsmLibTorch`")
            .nth(1)
            .expect("a section ### `MmsmLibTorch`");
        let section = section.split("\n#").next().unwrap();
        let start = section.find("\nOperations:").expect("an Operations: paragraph");
        let para = section[start + 1..].split("\n\n").next().unwrap();
        let documented: BTreeSet<&str> = para.split('`').skip(1).step_by(2).collect();
        let code: BTreeSet<&str> = OPERATIONS.iter().copied().collect();
        assert_eq!(documented, code);
    }
}
