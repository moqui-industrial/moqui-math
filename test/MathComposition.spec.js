/*
 * Definitions made of definitions (Language.md 11.9): MathModelDefComposition, its rules (E035), the bill of a
 * definition, where a definition is used and the catalog of design patterns.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."
const DEFS = ["CmpSiamese", "CmpEncoder", "CmpHead", "CmpLayer"]

const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    const errors = ec.message.hasError() ? ec.message.getErrorsString() : null
    ec.message.clearErrors()
    return errors
}
const fresh = () => {
    ec.entity.find("moqui.math.MathModelDefComposition").condition("mathModelDefId", "in", DEFS).deleteAll()
    for (const id of DEFS)
        ec.entity.makeValue("moqui.math.MathModelDef").setAll({ mathModelDefId: id, modelName: id,
            modelTypeEnumId: "MmtDlModel" }).createOrUpdate()
}
const link = (mathModelDefId, toMathModelDefId, compositionTypeEnumId, occurrenceName, sequenceNum) =>
    call(S + "store#MathModelDefComposition", { mathModelDefId, toMathModelDefId, compositionTypeEnumId,
        occurrenceName, sequenceNum }).mathModelDefCompositionId
const siamese = () => {
    fresh()
    link("CmpSiamese", "CmpEncoder", "MdctComponent", "encoder₁", 1)
    link("CmpSiamese", "CmpEncoder", "MdctComponent", "encoder₂", 2)
    link("CmpSiamese", "CmpHead", "MdctComponent", "head", 3)
    link("CmpEncoder", "CmpLayer", "MdctComponent", "layer", 1)
    link("CmpSiamese", "PatternEncoderDecoder", "MdctImplements")
}

feature("the bill of a definition has each occurrence of a component, at every depth, and the patterns it follows", {
    when() {
        siamese()
        return call(S + "get#MathModelDefComposition", { mathModelDefId: "CmpSiamese" })
    },
    then({ components, patterns }) {
        components.map((c) => c.path + " " + c.depth).join(", ") ==
            "CmpSiamese/encoder₁ 1, CmpSiamese/encoder₁/layer 2, CmpSiamese/encoder₂ 1, CmpSiamese/encoder₂/layer 2, CmpSiamese/head 1"
        components.filter((c) => c.mathModelDefId == "CmpEncoder").length == 2
        patterns.join(",") == "PatternEncoderDecoder"
    }
})

feature("where a definition is used: the definitions that contain it at any depth, and those that implement a pattern", {
    when() {
        siamese()
        return {
            layer: call(S + "get#MathModelDefComposition", { toMathModelDefId: "CmpLayer" }).usedBy,
            pattern: call(S + "get#MathModelDefComposition", { toMathModelDefId: "PatternEncoderDecoder" }).usedBy
        }
    },
    then({ layer, pattern }) {
        layer.map((u) => u.mathModelDefId + " " + u.depth).join(", ") == "CmpEncoder 1, CmpSiamese 2, CmpSiamese 2"
        pattern.filter((u) => u.mathModelDefId == "CmpSiamese" && u.compositionTypeEnumId == "MdctImplements").length == 1
    }
})

feature("a link that breaks a rule is E035, and nothing is written", {
    when() {
        siamese()
        const before = Number(ec.entity.find("moqui.math.MathModelDefComposition").useCache(false).count())
        const refused = {
            cycle: failure(() => link("CmpLayer", "CmpSiamese", "MdctComponent", "back")),
            itself: failure(() => link("CmpHead", "CmpHead", "MdctComponent", "self")),
            patternPart: failure(() => link("CmpHead", "PatternEnsemble", "MdctComponent", "p")),
            notPattern: failure(() => link("CmpHead", "CmpLayer", "MdctImplements")),
            role: failure(() => link("CmpSiamese", "CmpHead", "MdctComponent", "head")),
            missing: failure(() => link("CmpHead", "CmpNowhere", "MdctComponent", "x"))
        }
        const after = Number(ec.entity.find("moqui.math.MathModelDefComposition").useCache(false).count())
        return { refused, before, after }
    },
    then({ refused, before, after }) {
        refused.cycle.includes("E035") && refused.cycle.includes("CmpLayer → CmpSiamese → CmpEncoder → CmpLayer")
        refused.itself.includes("E035")
        refused.patternPart.includes("E035") && refused.patternPart.includes("PatternEnsemble")
        refused.notPattern.includes("E035") && refused.notPattern.includes("is not a design pattern")
        refused.role.includes("E035") && refused.role.includes("in the role head")
        refused.missing.includes("E035") && refused.missing.includes("CmpNowhere")
        after == before
    }
})

feature("a link holds only between its dates", {
    when() {
        siamese()
        const id = ec.entity.find("moqui.math.MathModelDefComposition").condition("occurrenceName", "head")
            .condition("mathModelDefId", "CmpSiamese").useCache(false).one().mathModelDefCompositionId
        ec.entity.makeValue("moqui.math.MathModelDefComposition").setAll({ mathModelDefCompositionId: id,
            thruDate: ec.user.nowTimestamp }).update()
        return call(S + "get#MathModelDefComposition", { mathModelDefId: "CmpSiamese" })
    },
    then({ components }) {
        components.filter((c) => c.occurrenceName == "head").length == 0
    }
})

feature("the catalog of design patterns is in the seed", {
    when() {
        const ids = []
        for (const d of ec.entity.find("moqui.math.MathModelDef").condition("modelTypeEnumId", "MmtDesignPattern")
            .useCache(false).list()) ids.push(d.mathModelDefId)
        return {ids}
    },
    then({ids}) {
        ids.length >= 9
        ids.includes("PatternGreyBox") && ids.includes("PatternStateEstimator") && ids.includes("PatternModelPredictiveControl")
    }
})
