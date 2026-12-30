//! The structure of a model's records, checked before the engine (Language.md 10, `E010`–`E018`): operands and
//! links that name records that are there, the roles each operation needs and allows, and a DAG without cycles.

use crate::model::ModelView;
use crate::{MathError, Text, text};
use std::collections::BTreeMap;

/// A definition whose operation is left open (Language.md 11.13) does not run: only a use that binds it does.
fn formals(view: &ModelView<'_>) -> Result<(), MathError> {
    for (id, a) in records(view, "moqui.math.Transformation").filter(|(id, _)| view.owns_record("moqui.math.Transformation", id)) {
        if a.get("transformationTypeEnumId").map(String::as_str) == Some("TtOperatorFormal") {
            let name = a.get("symbol").cloned().unwrap_or_else(|| id.clone());
            return Err(MathError::coded(
                "E015",
                text!(
                    "the operation `${name}` has no realization: a definition with a formal runs only through a use that binds it (Language.md 11.13)",
                    name
                ),
                id,
            ));
        }
    }
    Ok(())
}

/// The roles of one operand of an operation: any one of them.
type Slot = &'static [&'static str];

const LEFT: Slot = &["TotLeft", "TotLeftTensor", "TotLeftMatrix", "TotLeftVector"];
const RIGHT: Slot = &["TotRight", "TotRightTensor", "TotRightMatrix", "TotRightVector"];
const SINGLE: Slot = &["TotSingle"];
const VARIABLE: Slot = &["TotVariable"];
const PARAMETER: Slot = &["TotParameter"];
const ARGUMENT: Slot = &["TotArgument"];
const INDEX: Slot = &["TotIndex"];
const CONDITION: Slot = &["TotCondition"];
const ENUM_VALUE: Slot = &["TotEnumValue"];
const SOURCE: Slot = &["TotSource"];
const WEIGHTS: Slot = &["TotWeights"];
const ABSCISSAS: Slot = &["TotAbscissas"];
const STEP: Slot = &["TotStep"];
const EDGES: Slot = &["TotEdges"];
const DISTRIBUTION_PARAMETER: Slot = &["TotDistributionParameter"];
const STREAM: Slot = &["TotStream"];
const RUNNING_MEAN: Slot = &["TotRunningMean"];
const RUNNING_VAR: Slot = &["TotRunningVar"];
const FREQUENCY: Slot = &["TotFrequency"];
const RATE: Slot = &["TotRate"];
const GROUPS: Slot = &["TotGroups"];
const SECOND_GROUPS: Slot = &["TotSecondGroups"];
const EXPECTED: Slot = &["TotExpected"];
const START: Slot = &["TotStart"];
const GRID: Slot = &["TotGrid"];
const LOWER_LIMIT: Slot = &["TotLowerLimit"];
const UPPER_LIMIT: Slot = &["TotUpperLimit"];
const PER_SAMPLE_WEIGHTS: Slot = &["TotPerSampleWeights"];
const KERNEL: Slot = &["TotKernel", "TotKernelTensor", "TotKernelMatrix", "TotKernelVector"];
const BIAS: Slot = &["TotBias", "TotBiasTensor", "TotBiasMatrix", "TotBiasVector"];
const RECURRENT_KERNEL: Slot = &["TotRecurrentKernel"];
const RECURRENT_BIAS: Slot = &["TotRecurrentBias"];
const INITIAL_HIDDEN: Slot = &["TotInitialHidden"];
const INITIAL_CELL: Slot = &["TotInitialCell"];
const SEED: Slot = &["TotSeed"];
const KEY: Slot = &["TotKeyTensor"];
const VALUE_TENSOR: Slot = &["TotValueTensor"];
const DELTA_BETA: Slot = &["TotDeltaBeta"];
const DELTA_ALPHA: Slot = &["TotDeltaAlpha"];
const DELTA_TIME_BIAS: Slot = &["TotDeltaTimeBias"];
const DECAY_RATE: Slot = &["TotDecayRate"];
const GATE: Slot = &["TotGate"];
const INITIAL_STATE: Slot = &["TotInitialState"];

/// The relations: a constraint is one of them (`TtAnd` of two for a chain `a ≤ x ≤ b`; `TtPsdGreaterEqual` for
/// `A ⪰ B`, which no engine takes yet).
pub const RELATIONS: [&str; 8] = [
    "TtLessEqual",
    "TtPsdGreaterEqual",
    "TtLessThan",
    "TtGreaterEqual",
    "TtGreaterThan",
    "TtEquality",
    "TtNotEqual",
    "TtAnd",
];

/// The roles an operation needs and the ones it also allows (the table of Language.md 10); `None` for an operation
/// its engine alone checks.
fn roles(ty: &str) -> Option<(&'static [Slot], &'static [Slot])> {
    Some(match ty {
        "TtTensorAdd" | "TtTensorSub" | "TtTensorMul" | "TtTensorDiv" | "TtMatrixProduct" | "TtVectorDot"
        | "TtTensorOuter" => (&[LEFT, RIGHT], &[]),
        // `u₁ = 0 on Γ` has its component (Language.md 8.15)
        "TtEquality" => (&[LEFT, RIGHT], &[PARAMETER]),
        relation if RELATIONS.contains(&relation) => (&[LEFT, RIGHT], &[]),
        "TtTensorNeg"
        | "TtTensorSqrt"
        | "TtTensorExp"
        | "TtTensorLog"
        | "TtTensorCos"
        | "TtTensorSin"
        | "TtTensorTanh"
        | "TtTensorAbs"
        | "TtMatrixTranspose"
        | "TtMatrixAdjoint"
        | "TtTensorConj"
        | "TtTensorReal"
        | "TtTensorImag"
        | "TtTensorArg"
        | "TtDiagExtract"
        | "TtMatrixUpperTriang"
        | "TtMatrixBandExtract"
        | "TtBlockMatrixExtr"
        | "TtMinimize"
        | "TtMaximize"
        | "TtTimeDerivative" => (&[SINGLE], &[]),
        // `find` has no expression (Language.md 8.5)
        "TtFind" => (&[], &[]),
        // a block over a set of the run has its body as child transformations (Language.md 8.7)
        "TtForAll" => (&[], &[]),
        "TtTensorPow" => (&[SINGLE, PARAMETER], &[]),
        "TtTensorConcat" => (&[SINGLE], &[PARAMETER]),
        // weak forms on a mesh (Language.md 8.15)
        "TtFunctionSpace" => (&[PARAMETER], &[]),
        "TtDomainIntegral" | "TtFieldGradient" | "TtMeshNodes" => (&[SINGLE], &[]),
        "TtFieldValue" => (&[SINGLE], &[ARGUMENT]),
        "TtBoundaryNormal" | "TtMeshCells" => (&[], &[]),
        // phase 3, 2-bis d: indexing (Language.md 8.4); index_put has one TotIndex per axis
        "TtTensorGather" | "TtTensorIndexSelect" | "TtTensorIndexFill" => (&[SINGLE, INDEX], &[PARAMETER]),
        "TtTensorScatter" => (&[SINGLE, INDEX], &[SOURCE, PARAMETER]),
        "TtTensorScatterAdd" | "TtTensorIndexAdd" | "TtTensorIndexCopy" | "TtTensorIndexPut" => {
            (&[SINGLE, INDEX, SOURCE], &[PARAMETER])
        }
        "TtTensorScatterReduce" => (&[SINGLE, INDEX, SOURCE, ENUM_VALUE], &[PARAMETER]),
        "TtTensorSelectScatter" | "TtTensorSliceScatter" | "TtTensorDiagonalScatter" => {
            (&[SINGLE, SOURCE], &[PARAMETER])
        }
        "TtTensorNonzero" => (&[SINGLE], &[]),
        // the shape of a reshape is its result's (Language.md 8.4); A \ B, with the tuple set of a sparse K (8.10)
        "TtTensorReshape" => (&[SINGLE], &[]),
        "TtTensorSolve" => (&[LEFT, RIGHT], &[INDEX]),
        "TtConv1d" | "TtConv2d" | "TtConv3d" => (&[SINGLE, KERNEL], &[BIAS, PARAMETER]),
        "TtConvTranspose1d" | "TtConvTranspose2d" | "TtConvTranspose3d" => (&[SINGLE, KERNEL], &[BIAS, PARAMETER]),
        "TtLstm" => (&[SINGLE, KERNEL, RECURRENT_KERNEL], &[BIAS, RECURRENT_BIAS, INITIAL_HIDDEN, INITIAL_CELL, ENUM_VALUE]),
        "TtGru" => (&[SINGLE, KERNEL, RECURRENT_KERNEL], &[BIAS, RECURRENT_BIAS, INITIAL_HIDDEN, ENUM_VALUE]),
        "TtGumbelSoftmax" => (&[SINGLE, SEED], &[STREAM, PARAMETER]),
        "TtGatedDeltaNet" => (
            &[SINGLE, KEY, VALUE_TENSOR, DELTA_BETA, DELTA_ALPHA, DELTA_TIME_BIAS, DECAY_RATE, GATE, KERNEL],
            &[INITIAL_STATE, ENUM_VALUE, PARAMETER],
        ),
        "TtBatchNorm" => (&[SINGLE], &[KERNEL, BIAS, RUNNING_MEAN, RUNNING_VAR, PARAMETER]),
        "TtGroupNorm" | "TtInstanceNorm" => (&[SINGLE], &[KERNEL, BIAS, PARAMETER]),
        "TtUpsample" => (&[SINGLE], &[ENUM_VALUE, PARAMETER]),
        "TtUnfold" | "TtFold" | "TtPdist" => (&[SINGLE], &[PARAMETER]),
        "TtEmbeddingBag" => (&[SINGLE, KERNEL], &[PER_SAMPLE_WEIGHTS, ENUM_VALUE]),
        "TtCdist" => (&[SINGLE, RIGHT], &[PARAMETER]),
        // trees, forests and clusters (Language.md 8.4)
        "TtDecisionTree" | "TtRandomForest" | "TtGradientBoosting" => (&[SINGLE, RIGHT, ENUM_VALUE], &[PARAMETER]),
        "TtTreePredict" | "TtTreeProbability" | "TtTreeImportance" => (&[SINGLE, RIGHT], &[]),
        "TtKMeans" => (&[SINGLE], &[START, PARAMETER]),
        // filters (Language.md 8.4)
        "TtButterworth" | "TtFirDesign" => (&[SINGLE, FREQUENCY, RATE, ENUM_VALUE], &[]),
        "TtChebyshev1" => (&[SINGLE, FREQUENCY, RATE, ENUM_VALUE], &[PARAMETER]),
        "TtFilterOnce" | "TtFilterBothWays" => (&[SINGLE, RIGHT], &[]),
        "TtFilterResponse" => (&[SINGLE, RIGHT, RATE], &[]),
        // hypothesis tests (Language.md 8.4)
        "TtTTest" => (&[SINGLE], &[RIGHT, ENUM_VALUE, PARAMETER]),
        "TtWilcoxon" => (&[SINGLE], &[RIGHT, ENUM_VALUE, PARAMETER]),
        "TtMannWhitney" => (&[SINGLE, RIGHT], &[ENUM_VALUE, PARAMETER]),
        "TtKolmogorovSmirnov" | "TtCorrelationTest" => (&[SINGLE, RIGHT], &[ENUM_VALUE]),
        "TtAnova" => (&[SINGLE], &[GROUPS, PARAMETER]),
        "TtLevene" | "TtKruskalWallis" | "TtTukey" => (&[SINGLE], &[GROUPS]),
        "TtTukeyInterval" => (&[SINGLE], &[GROUPS, PARAMETER]),
        "TtTwoWayAnova" => (&[SINGLE, GROUPS, SECOND_GROUPS], &[PARAMETER]),
        "TtChiSquareTest" => (&[SINGLE], &[EXPECTED, PARAMETER]),
        "TtFisherExact" | "TtPValueAdjust" => (&[SINGLE], &[ENUM_VALUE]),
        "TtShapiroWilk" | "TtJarqueBera" | "TtNormalTest" => (&[SINGLE], &[]),
        "TtSampledValue" => (&[SINGLE, RIGHT, GRID], &[ENUM_VALUE, PARAMETER]),
        "TtSampledIntegral" => (&[SINGLE, RIGHT], &[LOWER_LIMIT, UPPER_LIMIT, ENUM_VALUE]),
        "TtSampledDerivative" | "TtSampledSmooth" => (&[SINGLE, RIGHT], &[PARAMETER]),
        "TtGridSample" => (&[SINGLE, GRID], &[ENUM_VALUE, PARAMETER]),
        "TtMaxPool1d"
        | "TtMaxPool2d"
        | "TtMaxPool3d"
        | "TtAvgPool1d"
        | "TtAvgPool2d"
        | "TtAvgPool3d"
        | "TtAdaptiveAvgPool1d"
        | "TtAdaptiveAvgPool2d"
        | "TtAdaptiveAvgPool3d"
        | "TtAdaptiveMaxPool1d"
        | "TtAdaptiveMaxPool2d"
        | "TtAdaptiveMaxPool3d" => (&[SINGLE], &[PARAMETER]),
        // phase 3, 2-bis d: shape (Language.md 8.4)
        "TtTensorSqueeze"
        | "TtTensorUnsqueeze"
        | "TtTensorExpand"
        | "TtTensorRepeat"
        | "TtTensorFlip"
        | "TtTensorPad"
        | "TtTensorReflectionPad"
        | "TtTensorReplicationPad"
        | "TtTensorCircularPad" => (&[SINGLE], &[PARAMETER]),
        // phase 3, 2-bis c: reductions and sorting (Language.md 8.4); max and min take several operands
        "TtTensorMax" | "TtTensorMin" | "TtTensorMean" | "TtTensorProd" | "TtTensorVar" | "TtTensorArgMax"
        | "TtTensorArgMin" | "TtTensorAny" | "TtTensorCumSum" | "TtTensorSort" | "TtTensorTopK"
        | "TtTensorLogSoftmax" | "TtTensorLogSumExp" | "TtTensorArgSort" => (&[SINGLE], &[PARAMETER]),
        "TtTensorRoll" | "TtTensorOneHot" | "TtTensorStack" => (&[SINGLE], &[PARAMETER]),
        "TtTensorFull" => (&[SINGLE], &[PARAMETER]),
        "TtTensorArange" => (&[PARAMETER], &[]),
        "TtTensorMeshgrid" => (&[SINGLE, PARAMETER], &[ENUM_VALUE]),
        "TtTensorToDtype" => (&[SINGLE, ENUM_VALUE], &[]),
        "TtLossMse" | "TtLossL1" | "TtLossBceWithLogits" => (&[SINGLE, RIGHT], &[ENUM_VALUE]),
        "TtLossCrossEntropy" => (&[SINGLE, RIGHT], &[WEIGHTS, ENUM_VALUE, PARAMETER]),
        "TtLossNll" => (&[SINGLE, RIGHT], &[WEIGHTS, ENUM_VALUE]),
        "TtLossHuber" => (&[SINGLE, RIGHT], &[ENUM_VALUE, PARAMETER]),
        "TtDropout" => (&[SINGLE], &[PARAMETER]),
        // M4: statistics (Language.md 8.4)
        "TtWeightedMean" | "TtWeightedVar" => (&[SINGLE, WEIGHTS], &[PARAMETER]),
        "TtTensorQuantile" => (&[SINGLE], &[WEIGHTS, ENUM_VALUE, PARAMETER]),
        "TtTensorMoment" | "TtCovariance" | "TtCorrelation" => (&[SINGLE], &[WEIGHTS, PARAMETER]),
        "TtHistogram" => (&[SINGLE, EDGES], &[WEIGHTS, PARAMETER]),
        "TtTensorWindows" => (&[SINGLE], &[PARAMETER]),
        // M7: functions of a matrix (Language.md 8.4)
        "TtMatrixRank" => (&[SINGLE], &[PARAMETER]),
        "TtSvd" | "TtLuDecomp" | "TtQrDecomp" | "TtCholeskyDecomp" | "TtLDLDecomp" | "TtEigh" | "TtQrPivotDecomp"
        | "TtLDLPivotDecomp" => (&[SINGLE], &[]),
        "TtMatrixCondition" | "TtEigenvalues" | "TtEigenvectors" | "TtMatrixExp" => (&[SINGLE], &[]),
        // M5: signals (Language.md 8.4); the abscissas or the step of a density are checked by its value
        "TtFourier" | "TtRealFourier" => (&[SINGLE], &[ABSCISSAS, ENUM_VALUE, PARAMETER]),
        "TtInverseFourier" | "TtInverseRealFourier" => (&[SINGLE], &[ENUM_VALUE, PARAMETER]),
        "TtTaper" => (&[SINGLE, ENUM_VALUE], &[PARAMETER]),
        "TtFrequencies" => (&[SINGLE], &[PARAMETER]),
        "TtPowerSpectrum" => (&[SINGLE], &[ABSCISSAS, STEP, ENUM_VALUE, PARAMETER]),
        "TtConvolution" => (&[SINGLE, RIGHT], &[ENUM_VALUE]),
        "TtAutocorrelation" => (&[SINGLE], &[ABSCISSAS, PARAMETER]),
        // M4: probability (Language.md 8.4)
        "TtProbabilityDensity" | "TtCumulativeProbability" | "TtInverseProbability" => {
            (&[SINGLE, ENUM_VALUE, DISTRIBUTION_PARAMETER], &[PARAMETER])
        }
        "TtRandom" => (&[SINGLE, ENUM_VALUE, DISTRIBUTION_PARAMETER], &[STREAM, PARAMETER]),
        // phase 3, 2-bis a (Language.md 8.4)
        "TtTensorTan" | "TtTensorSinh" | "TtTensorCosh" | "TtTensorAcos" | "TtTensorAsin" | "TtTensorAtan"
        | "TtTensorAcosh" | "TtTensorAsinh" | "TtTensorAtanh" | "TtTensorErf" | "TtTensorExpm1" | "TtTensorLog1p"
        | "TtTensorLog2" | "TtTensorLog10" | "TtTensorCeil" | "TtTensorFloor" | "TtTensorTrunc" | "TtTensorRound"
        | "TtTensorSign" | "TtTensorReciprocal" | "TtTensorRsqrt" | "TtTensorSelu" | "TtTensorMish"
        | "TtTensorHardSigmoid" | "TtTensorSwiGlu" => (&[SINGLE], &[]),
        "TtTensorPRelu" => (&[SINGLE, KERNEL], &[]),
        "TtTensorClamp" | "TtTensorHardTanh" | "TtTensorElu" | "TtTensorLeakyReLu" => (&[SINGLE], &[PARAMETER]),
        "TtTensorAtan2" | "TtTensorFmod" | "TtTensorRemainder" | "TtTensorMaximum" | "TtTensorMinimum" => {
            (&[LEFT, RIGHT], &[])
        }
        // phase 3, 2-bis b: booleans (Language.md 8.4)
        "TtTensorEq" | "TtTensorNe" | "TtTensorLt" | "TtTensorLe" | "TtTensorGt" | "TtTensorGe"
        | "TtTensorLogicalAnd" | "TtTensorLogicalOr" | "TtTensorLogicalXor" | "TtTensorBitwiseAnd"
        | "TtTensorBitwiseOr" | "TtTensorBitwiseXor" => (&[LEFT, RIGHT], &[]),
        "TtTensorLogicalNot" | "TtTensorBitwiseNot" | "TtTensorIsNan" | "TtTensorIsInf" | "TtTensorIndicator" => {
            (&[SINGLE], &[])
        }
        "TtTensorWhere" => (&[CONDITION, LEFT, RIGHT], &[]),
        // the boolean semiring (Language.md 8.19)
        "TtRelationProduct" => (&[LEFT, RIGHT], &[]),
        "TtRelationClosure" | "TtRelationReflexiveClosure" => (&[SINGLE], &[]),
        "TtTensorSum"
        | "TtTensorReLu"
        | "TtTensorGelu"
        | "TtTensorSilu"
        | "TtTensorSigmoid"
        | "TtTensorSoftmax"
        | "TtPositionalEncoding"
        | "TtRotaryEmbedding"
        | "TtSvdTruncated"
        | "TtTensorDecomp"
        | "TtDivergence"
        | "TtLaplacian"
        | "TtLinearMap"
        | "TtHomogeneousMap"
        | "TtOpaqueFunction"
        | "TtGaussianBlur"
        | "TtSobel" => (&[SINGLE], &[PARAMETER]),
        "TtTensorElement" => (&[SINGLE, INDEX], &[]),
        "TtTupleSum" | "TtTupleSelect" => (&[SINGLE, INDEX, PARAMETER], &[]),
        "TtNorm" => (&[SINGLE], &[ENUM_VALUE]),
        "TtAffine" => (&[SINGLE, KERNEL], &[BIAS]),
        "TtEmbedding" | "TtFilter2D" => (&[SINGLE, KERNEL], &[PARAMETER]),
        "TtLayerNorm" | "TtRMSNorm" => (&[SINGLE], &[KERNEL, BIAS, PARAMETER]),
        "TtMultiHeadAttention" => (
            &[
                SINGLE,
                &["TotQueryKernel"],
                &["TotKeyKernel"],
                &["TotValueKernel"],
                &["TotOutputKernel"],
            ],
            &[
                &["TotQueryBias"],
                &["TotKeyBias"],
                &["TotValueBias"],
                &["TotOutputBias"],
                &["TotMaskTensor"],
                PARAMETER,
            ],
        ),
        "TtScaledDotProductAttention" => (
            &[SINGLE, &["TotKeyTensor"], &["TotValueTensor"]],
            &[&["TotQueryTensor"], &["TotMaskTensor"], PARAMETER],
        ),
        "TtCumulative" => (&[SINGLE, &["TotDuration"], &["TotDemand"], &["TotCapacity"]], &[]),
        "TtAllDifferent" => (&[SINGLE], &[]),
        "TtDisjunctive" => (&[SINGLE, &["TotDuration"]], &[]),
        "TtDerivative" | "TtJacobian" | "TtHessian" => (&[SINGLE, VARIABLE], &[]),
        // `∇u` of the unknown of an equation has no variable (Language.md 8.8)
        "TtGradient" => (&[SINGLE], &[VARIABLE, PARAMETER]),
        "TtJvp" | "TtVjp" => (&[SINGLE, VARIABLE, &["TotArgument"]], &[]),
        "TtFunctionValue" => (&[SINGLE], &[VARIABLE, &["TotArgument"]]),
        "TtIntegral" => (
            &[SINGLE, &["TotVariable"], &["TotLowerLimit"], &["TotUpperLimit"]],
            &[PARAMETER],
        ),
        "TtRangeSum" | "TtRangeProd" | "TtRangeMax" | "TtRangeMin" | "TtIntervalMax" | "TtIntervalMin" => {
            (&[SINGLE, &["TotVariable"], &["TotLowerLimit"], &["TotUpperLimit"]], &[])
        }
        "TtVectorCross" => (&[LEFT, RIGHT], &[]),
        "TtMatrixDeterminant" | "TtMatrixTrace" | "TtMatrixIdentity" | "TtFactorial" => (&[SINGLE], &[]),
        _ => return None,
    })
}

/// A slot's name in a message: `TotLeft…` for a family.
fn slot_name(slot: Slot) -> String {
    if slot.len() > 1 {
        format!("{}…", slot[0])
    } else {
        slot[0].to_string()
    }
}

/// The fields that point at a record, with its entity and how a message names it.
const POINTERS: [(&str, &str, &str); 5] = [
    ("Transformation", "moqui.math.Transformation", "the Transformation"),
    ("Parameter", "moqui.math.Parameter", "the Parameter"),
    ("Vector", "moqui.math.Vector", "the Vector"),
    ("Matrix", "moqui.math.Matrix", "the Matrix"),
    ("Tensor", "moqui.math.Tensor", "the Tensor"),
];

fn records<'a>(view: &ModelView<'a>, entity: &str) -> impl Iterator<Item = (&'a String, &'a BTreeMap<String, String>)> {
    view.ir.entities.get(entity).into_iter().flat_map(|m| m.iter())
}

/// `E011`: an operand, or a link of the model's `MathModelData`, that names a record not there.
fn dangling(view: &ModelView<'_>) -> Result<(), MathError> {
    let missing = |a: &BTreeMap<String, String>, prefix: &str| {
        POINTERS.iter().find_map(|(name, entity, said)| {
            let field = if prefix.is_empty() {
                let mut f = name.to_string();
                f[..1].make_ascii_lowercase();
                f + "Id"
            } else {
                format!("{prefix}{name}Id")
            };
            a.get(&field)
                .filter(|id| view.record(entity, id).is_none())
                .map(|id| text!("${record} ${id} does not exist", record = @text!(*said), id))
        })
    };
    for (_, a) in records(view, "moqui.math.TransformationOperand") {
        if let Some(m) = missing(a, "operand") {
            let tid = a.get("transformationId").cloned().unwrap_or_default();
            let index = a.get("operandIndex").cloned().unwrap_or_default();
            return Err(MathError::coded(
                "E011",
                text!("TransformationOperand ${id}/${index}: ${problem}", id = tid, index, problem = @m),
                &tid,
            ));
        }
    }
    for (id, a) in records(view, "moqui.math.MathModelData") {
        if (a.get("mathModelId") == Some(&view.model_id) || a.get("mathModelDefId") == Some(&view.def_id))
            && !a.contains_key("generatedByRunId")
            && let Some(m) = missing(a, "")
        {
            return Err(MathError::coded(
                "E011",
                text!("MathModelData ${id}: ${problem}", id, problem = @m),
                id,
            ));
        }
    }
    Ok(())
}

/// The fields of `Transformation` that name the record it computes, with that record's kind.
const RESULTS: [(&str, &str); 5] = [
    ("resultParameterId", "Parameter"),
    ("resultVectorId", "Vector"),
    ("resultMatrixId", "Matrix"),
    ("resultTensorId", "Tensor"),
    ("resultFunctionId", "ApproximatedFunction"),
];

/// `E018`: a record that more than one transformation computes, since which one gives its value is not said.
fn computed_once(view: &ModelView<'_>) -> Result<(), MathError> {
    let mut by: BTreeMap<(&str, &str), Vec<&str>> = BTreeMap::new();
    for (id, a) in records(view, "moqui.math.Transformation") {
        for (field, kind) in RESULTS {
            if let Some(r) = a.get(field).filter(|r| !r.is_empty()) {
                by.entry((kind, r.as_str())).or_default().push(id);
            }
        }
    }
    match by.into_iter().find(|(_, ts)| ts.len() > 1) {
        Some(((kind, r), ts)) => Err(MathError::coded(
            "E018",
            text!(
                "${kind} ${id} is computed by ${count} transformations: ${transformations}",
                kind,
                id = r,
                count = ts.len(),
                transformations = ts.join(", ")
            ),
            ts[0],
        )),
        None => Ok(()),
    }
}

/// `E017`, then `E010`: the roles of each transformation against the table.
fn roles_of(view: &ModelView<'_>) -> Result<(), MathError> {
    for (id, a) in records(view, "moqui.math.Transformation") {
        let ty = a
            .get("transformationTypeEnumId")
            .map(String::as_str)
            .unwrap_or_default();
        let Some((mut needed, mut allowed)) = roles(ty) else {
            continue;
        };
        // `a^b` with an exponent that is not a number: base and exponent as left and right (Language.md 8.4)
        if ty == "TtTensorPow" && view.operands(id).iter().any(|o| LEFT.contains(&o.role.as_str())) {
            (needed, allowed) = (&[LEFT, RIGHT], &[]);
        }
        let at = |m: Text| {
            MathError::coded(
                "E017",
                text!("Transformation ${id} (${operation}): ${problem}", id, operation = ty, problem = @m),
                id,
            )
        };
        let mut seen: Vec<Slot> = Vec::new();
        for o in view.operands(id) {
            let Some(slot) = needed.iter().chain(allowed).find(|s| s.contains(&o.role.as_str())) else {
                return Err(at(text!(
                    "unknown role ${role} for ${operation}",
                    role = o.role,
                    operation = ty
                )));
            };
            // `max(a, b, …)`: one TotSingle per argument (Language.md 8.4)
            let many = *slot == SINGLE && matches!(ty, "TtTensorMax" | "TtTensorMin" | "TtTensorConcat" | "TtTensorStack" | "TtTensorMeshgrid"
                | "TtAnova" | "TtLevene" | "TtKruskalWallis" | "TtTukey" | "TtTukeyInterval")
                // one index for each axis, `A[i, j]`
                || *slot == INDEX && matches!(ty, "TtTensorIndexPut" | "TtTensorElement")
                || *slot == DISTRIBUTION_PARAMETER
                || *slot == FREQUENCY
                || matches!(ty, "TtDerivative" | "TtFunctionValue" | "TtFieldValue") && *slot != SINGLE
                || *slot == ENUM_VALUE && matches!(ty, "TtGridSample" | "TtFirDesign" | "TtGatedDeltaNet");
            if seen.contains(slot) && *slot != PARAMETER && !many {
                return Err(at(text!("role ${role} repeated", role = o.role)));
            }
            seen.push(slot);
        }
        if let Some(slot) = needed.iter().find(|s| !seen.contains(s)) {
            return Err(MathError::coded(
                "E010",
                text!(
                    "Transformation ${id} (${operation}): the role ${role} is missing",
                    id,
                    operation = ty,
                    role = slot_name(slot)
                ),
                id,
            ));
        }
    }
    Ok(())
}

/// The structure of the records `view` runs (Language.md 10): `E011`, `E018`, `E017`, `E010` and `E012`, before
/// the engine.
/// The order of the members of a set as the records keep it (Language.md 8.6, `E006`): each member of a model's group, and
/// each member a definition fixes, has its own place and its own name. Two at one place, one with no place in a model's
/// group, or one name twice under two ids, is refused rather than ordered by its code.
fn stored_orders(view: &ModelView<'_>) -> Result<(), MathError> {
    let code = |e: &str| {
        view.record("moqui.basic.Enumeration", e).and_then(|a| a.get("enumCode")).cloned().unwrap_or_else(|| e.to_string())
    };
    let refuse = |set: &str, problem: Text, at: &str| {
        Err(MathError::coded("E006", text!("${set}: ${problem}", set = &view.set_name(set), problem = @problem), at))
    };
    let check = |set: &str, members: Vec<(Option<i64>, String, String)>, at: &str| -> Result<(), MathError> {
        let mut places: BTreeMap<i64, &str> = BTreeMap::new();
        let mut names: BTreeMap<&str, &str> = BTreeMap::new();
        for (place, name, id) in &members {
            let Some(place) = place else {
                return refuse(set, text!("${member} has no place in the stored order", member = name), at);
            };
            if let Some(other) = places.insert(*place, name) {
                return refuse(set, text!("${a} and ${b} are both at place ${n}", a = other, b = name, n = *place), at);
            }
            if let Some(other) = names.insert(name, id) {
                return refuse(set, text!("${member} repeated, as ${a} and ${b}", member = name, a = other, b = id), at);
            }
        }
        Ok(())
    };
    for v in view.linked("MmdpIndexSet", "vectorId") {
        let Some(g) = view.record("moqui.math.Vector", &v).and_then(|a| a.get("vectorSpaceEnumId")) else { continue };
        let set = view.set_type(g);
        if &set == g {
            continue;
        }
        let members = records(view, "moqui.basic.EnumGroupMember")
            .filter(|(_, a)| a.get("enumGroupEnumId") == Some(g))
            .map(|(_, a)| {
                let id = a.get("enumId").cloned().unwrap_or_default();
                (a.get("sequenceNum").and_then(|s| s.parse().ok()), code(&id), id)
            })
            .collect();
        check(&set, members, g)?;
    }
    // the members a definition fixes are those with a place; the others are the universe of the set (8.3)
    let mut fixed: BTreeMap<&str, Vec<(Option<i64>, String, String)>> = BTreeMap::new();
    for (id, a) in records(view, "moqui.basic.Enumeration") {
        if let (Some(t), Some(n)) = (a.get("enumTypeId"), a.get("sequenceNum").and_then(|s| s.parse().ok())) {
            if view.record("moqui.basic.EnumerationType", t).is_some() && view.owns_record("moqui.basic.EnumerationType", t) {
                fixed.entry(t).or_default().push((Some(n), code(id), id.clone()));
            }
        }
    }
    for (set, members) in fixed {
        check(set, members, set)?;
    }
    Ok(())
}

pub fn structure(view: &ModelView<'_>) -> Result<(), MathError> {
    formals(view)?;
    stored_orders(view)?;
    dangling(view)?;
    computed_once(view)?;
    roles_of(view)?;
    let all: Vec<String> = records(view, "moqui.math.Transformation")
        .map(|(id, _)| id.clone())
        .collect();
    view.topological(&all)?;
    Ok(())
}
