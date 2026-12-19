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
];

/// The operations of complex operands with a real result.
const REAL: &[&str] = &[
    "TtTensorReal",
    "TtTensorImag",
    "TtTensorArg",
    "TtTensorAbs",
    "TtNorm",
    "TtTensorEq",
    "TtTensorNe",
    "TtTensorIsNan",
    "TtTensorIsInf",
];

/// Whether the value of operation `ty` is complex, from its operands as (role, whether it is complex); `None` when it does
/// not take the complex ones it has.
pub fn value<'r>(ty: &str, operands: impl IntoIterator<Item = (&'r str, bool)>) -> Option<bool> {
    let operands: Vec<(&str, bool)> = operands.into_iter().collect();
    if !operands.iter().any(|(_, complex)| *complex) {
        return Some(false);
    }
    // a position, a condition and an argument are real
    let data = |role: &str| !matches!(role, "TotIndex" | "TotCondition" | "TotVariable" | "TotArgument");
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
        assert_eq!(value("TtTensorMul", [("TotLeft", false), ("TotRight", true)]), Some(true));
        assert_eq!(value("TtTensorAbs", [("TotSingle", true)]), Some(false));
        assert_eq!(value("TtTensorIndexSelect", [("TotSingle", true), ("TotIndex", false)]), Some(true));
        assert_eq!(value("TtTensorIndexSelect", [("TotSingle", false), ("TotIndex", true)]), None);
        // `w ≔ z` is the value of z; a function at a point is not taken yet
        assert_eq!(value("TtFunctionValue", [("TotSingle", true)]), Some(true));
        assert_eq!(value("TtFunctionValue", [("TotSingle", true), ("TotVariable", false)]), None);
    }
}
