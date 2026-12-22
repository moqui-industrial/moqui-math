//! Which operations take complex numbers, and which of them give one (Language.md 8.4, Complex numbers): one rule for the
//! translator and the engines.

/// The operations of complex operands with a complex result.
const COMPLEX: &[&str] = &[
    "TtTensorAdd",
    "TtTensorSub",
    "TtTensorMul",
    "TtTensorDiv",
    "TtTensorNeg",
    "TtTensorPow",
    "TtTensorSqrt",
    "TtTensorExp",
    "TtTensorLog",
    "TtTensorCos",
    "TtTensorSin",
    "TtTensorTan",
    "TtTensorCosh",
    "TtTensorSinh",
    "TtTensorTanh",
    "TtTensorConj",
    "TtMatrixProduct",
    "TtVectorDot",
    "TtTensorOuter",
    "TtAffine",
    "TtMatrixTranspose",
    "TtMatrixAdjoint",
    "TtTensorPermute",
    "TtTensorReshape",
    "TtTensorSqueeze",
    "TtTensorUnsqueeze",
    "TtTensorExpand",
    "TtTensorRepeat",
    "TtTensorFlip",
    "TtTensorPad",
    "TtTensorConcat",
    "TtTensorElement",
    "TtTensorSplit",
    "TtTensorIndexSelect",
    "TtTensorGather",
    "TtTensorSum",
    "TtTensorMean",
    "TtTensorProd",
    "TtTensorCumSum",
    "TtTensorWhere",
    "TtFunctionValue",
    "TtFourier",
    "TtInverseFourier",
    "TtTaper",
    "TtConvolution",
    "TtRangeSum",
    "TtRangeProd",
    "TtMatrixTrace",
    "TtMatrixDeterminant",
    "TtVectorCross",
    "TtTensorSolve",
    "TtMatrixInverse",
    "TtMatrixExp",
    "TtMatrixPseudoInverse",
    "TtEigenvalues",
    "TtEigenvectors",
    // the decompositions, whose factors are complex but for those of `real_factor`
    "TtSvd",
    "TtSvdTruncated",
    "TtLuDecomp",
    "TtQrDecomp",
    "TtQrPivotDecomp",
    "TtCholeskyDecomp",
    "TtLDLDecomp",
    "TtLDLPivotDecomp",
    "TtEigh",
];

/// Whether the factor `field` of a `MatrixDecomposition` of type `ty` is real also of a complex matrix: Σ of the SVD, Λ of
/// `eigh`, D of `ldl` and the permutation of `qrp` (Language.md 8.4, Of a complex matrix).
pub fn real_factor(ty: &str, field: &str) -> bool {
    matches!(
        (ty, field),
        ("TtSvd" | "TtSvdTruncated" | "TtEigh" | "TtLDLDecomp", "diagMatrixId") | ("TtQrPivotDecomp", "rightMatrixId")
    )
}

/// The operations with a complex result whatever their operands.
const ALWAYS: &[&str] = &[
    "TtFourier",
    "TtInverseFourier",
    "TtRealFourier",
    "TtFilterResponse",
    "TtEigenvalues",
    "TtEigenvectors",
];

/// Whether operation `ty` gives complex numbers also from real ones: a transform.
pub fn gives(ty: &str) -> bool {
    ALWAYS.contains(&ty)
}

/// The operations of complex operands with a real result.
const REAL: &[&str] = &[
    "TtTensorReal",
    "TtTensorImag",
    "TtTensorArg",
    "TtTensorAbs",
    "TtMatrixIdentity",
    "TtNorm",
    "TtTensorEq",
    "TtTensorNe",
    "TtTensorIsNan",
    "TtTensorIsInf",
    "TtInverseRealFourier",
    "TtMatrixRank",
    "TtMatrixCondition",
];

/// Whether the value of operation `ty` is complex, from its operands as (role, whether it is complex); `None` when it does
/// not take the complex ones it has.
pub fn value<'r>(ty: &str, operands: impl IntoIterator<Item = (&'r str, bool)>) -> Option<bool> {
    let operands: Vec<(&str, bool)> = operands.into_iter().collect();
    if !operands.iter().any(|(_, complex)| *complex) {
        return Some(gives(ty));
    }
    // a position, a condition and an argument are real
    let data = |role: &str| {
        !matches!(
            role,
            "TotIndex" | "TotCondition" | "TotVariable" | "TotArgument" | "TotAbscissas"
        )
    };
    if operands.iter().any(|(role, complex)| *complex && !data(role))
        // the value of a function at a point
        || ty == "TtFunctionValue" && operands.iter().any(|(role, _)| !data(role))
    {
        return None;
    }
    if REAL.contains(&ty) {
        Some(false)
    } else {
        COMPLEX.contains(&ty).then_some(true)
    }
}

#[cfg(test)]
mod tests {
    use super::value;

    #[test]
    fn a_value_is_complex_when_an_operand_is_and_the_operation_takes_it() {
        assert_eq!(value("TtTensorSort", [("TotSingle", false)]), Some(false));
        assert_eq!(value("TtTensorSort", [("TotSingle", true)]), None);
        assert_eq!(
            value("TtTensorMul", [("TotLeft", false), ("TotRight", true)]),
            Some(true)
        );
        assert_eq!(value("TtTensorAbs", [("TotSingle", true)]), Some(false));
        assert_eq!(
            value("TtTensorIndexSelect", [("TotSingle", true), ("TotIndex", false)]),
            Some(true)
        );
        assert_eq!(
            value("TtTensorIndexSelect", [("TotSingle", false), ("TotIndex", true)]),
            None
        );
        // a transform gives complex numbers from real ones; that of real numbers does not take complex ones
        assert_eq!(value("TtFourier", [("TotSingle", false)]), Some(true));
        assert_eq!(value("TtFourier", [("TotSingle", true), ("TotAbscissas", true)]), None);
        assert_eq!(value("TtRealFourier", [("TotSingle", false)]), Some(true));
        assert_eq!(value("TtRealFourier", [("TotSingle", true)]), None);
        assert_eq!(value("TtInverseRealFourier", [("TotSingle", true)]), Some(false));
        // `w ≔ z` is the value of z; a function at a point is not taken yet
        assert_eq!(value("TtFunctionValue", [("TotSingle", true)]), Some(true));
        assert_eq!(
            value("TtFunctionValue", [("TotSingle", true), ("TotVariable", false)]),
            None
        );
        // the functions of a complex matrix: rank and condition are real, the decompositions complex (Language.md 8.4)
        assert_eq!(value("TtMatrixRank", [("TotSingle", true)]), Some(false));
        assert_eq!(value("TtMatrixCondition", [("TotSingle", true)]), Some(false));
        assert_eq!(value("TtMatrixPseudoInverse", [("TotSingle", true)]), Some(true));
        assert_eq!(value("TtEigh", [("TotSingle", true)]), Some(true));
        assert!(super::real_factor("TtSvd", "diagMatrixId") && super::real_factor("TtQrPivotDecomp", "rightMatrixId"));
        assert!(
            !super::real_factor("TtSvd", "rightMatrixId") && !super::real_factor("TtLDLPivotDecomp", "diagMatrixId")
        );
    }
}
