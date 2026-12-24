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

const linkAt = (mathModelDefId, toMathModelDefId, occurrenceName, fromDate, thruDate) =>
    call(S + "store#MathModelDefComposition", { mathModelDefId, toMathModelDefId, compositionTypeEnumId: "MdctComponent",
        occurrenceName, fromDate, thruDate }).mathModelDefCompositionId
const inDays = (n) => ec.l10n.addPeriod(ec.user.nowTimestamp, n, "TF_day")

feature("a cycle or a role taken twice is refused over every time the links hold, the future ones too", {
    when() {
        fresh()
        linkAt("CmpHead", "CmpLayer", "layer", inDays(1))
        const futureCycle = failure(() => linkAt("CmpLayer", "CmpHead", "head", inDays(1)))
        // two links that never hold at the same time make no cycle
        fresh()
        linkAt("CmpHead", "CmpLayer", "layer", null, inDays(1))
        const apart = failure(() => linkAt("CmpLayer", "CmpHead", "head", inDays(2)))
        fresh()
        const tomorrow = inDays(1)
        linkAt("CmpSiamese", "CmpEncoder", "encoder", tomorrow)
        const futureRole = failure(() => linkAt("CmpSiamese", "CmpHead", "encoder"))
        // until tomorrow, when the other takes the role
        const laterRole = failure(() => linkAt("CmpSiamese", "CmpHead", "encoder", null, tomorrow))
        const never = failure(() => linkAt("CmpSiamese", "CmpLayer", "x", inDays(2), inDays(1)))
        return { futureCycle, apart, futureRole, laterRole, never }
    },
    then({ futureCycle, apart, futureRole, laterRole, never }) {
        futureCycle.includes("E035") && futureCycle.includes("CmpLayer → CmpHead → CmpLayer")
        apart == null
        futureRole.includes("E035") && futureRole.includes("in the role encoder")
        laterRole == null
        never.includes("E035") && never.includes("holds at no time")
    }
})

feature("the links of a released definition do not change; a link to it is written", {
    when() {
        siamese()
        ec.entity.makeValue("moqui.math.MathModelDef").setAll({ mathModelDefId: "CmpEncoder",
            releaseStatusId: "MathModelApproved" }).update()
        const id = ec.entity.find("moqui.math.MathModelDefComposition").condition("mathModelDefId", "CmpEncoder")
            .useCache(false).one().mathModelDefCompositionId
        const added = failure(() => link("CmpEncoder", "CmpHead", "MdctComponent", "extra"))
        const ended = failure(() => call(S + "store#MathModelDefComposition", { mathModelDefCompositionId: id,
            mathModelDefId: "CmpEncoder", toMathModelDefId: "CmpLayer", compositionTypeEnumId: "MdctComponent",
            occurrenceName: "layer", thruDate: ec.user.nowTimestamp }))
        const moved = failure(() => call(S + "store#MathModelDefComposition", { mathModelDefCompositionId: id,
            mathModelDefId: "CmpHead", toMathModelDefId: "CmpLayer", compositionTypeEnumId: "MdctComponent",
            occurrenceName: "layer" }))
        const toIt = failure(() => link("CmpHead", "CmpEncoder", "MdctComponent", "encoder"))
        ec.entity.makeValue("moqui.math.MathModelDef").setAll({ mathModelDefId: "CmpEncoder", releaseStatusId: null }).update()
        return { added, ended, moved, toIt }
    },
    then({ added, ended, moved, toIt }) {
        added.includes("E035") && added.includes("CmpEncoder is released")
        ended.includes("E035") && ended.includes("CmpEncoder is released")
        moved.includes("E035") && moved.includes("CmpEncoder is released")
        toIt == null
    }
})

feature("a cycle written past the service is refused by the bill with its path, not read without end", {
    when() {
        fresh()
        link("CmpHead", "CmpLayer", "MdctComponent", "layer")
        ec.entity.makeValue("moqui.math.MathModelDefComposition").setAll({ mathModelDefCompositionId: "CmpBackDoor",
            mathModelDefId: "CmpLayer", toMathModelDefId: "CmpHead", compositionTypeEnumId: "MdctComponent",
            occurrenceName: "head" }).create()
        const bill = failure(() => call(S + "get#MathModelDefComposition", { mathModelDefId: "CmpHead" }))
        ec.entity.find("moqui.math.MathModelDefComposition").condition("mathModelDefCompositionId", "CmpBackDoor").deleteAll()
        return { bill }
    },
    then({ bill }) {
        bill.includes("E035") && bill.includes("CmpHead → CmpLayer → CmpHead")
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

// a definition that uses another in its formulas (Language.md 11.10): two occurrences of one layer, the second with
// the weights of the first
const PAIR = `
definition CmpDense "One layer" : DeepLearningModel
  let I, O be sets
  let x ∈ ℝ^I, W ∈ ℝ^{O×I}, c ∈ ℝ^O
  y ≔ tanh(W x + c)

definition CmpPair "Two inputs through the same layer" : DeepLearningModel, Inference
  let I, O be sets
  let a ∈ ℝ^I, b ∈ ℝ^I
  uses CmpDense as left, right
  left: x = a
  right: x = b, W = left.W, c = left.c
  d ≔ ‖left.y − right.y‖²

model cmp_pair ≔ CmpPair solved by Direct
`

feature("a definition that uses components is stored with its bill and runs from the database as one model and one run", {
    when() {
        login("john.doe")
        const first = call(S + "load#Math", { text: PAIR, persist: true, replace: true })
        call(S + "load#Math", { text: PAIR, persist: true, replace: true })
        const W = [[0.5, -0.25], [0.125, 1.0], [-1.5, 0.75]], c = [0.1, -0.2, 0.3]
        const a = [1.0, 2.0], b = [-0.5, 0.25]
        const runs = () => ec.entity.find("moqui.math.MathModelRun").condition("mathModelId", "cmp_pair").useCache(false).count()
        const before = runs()
        const r = call(S + "run#MathModel", { mathModelId: "cmp_pair",
            inputs: { I: ["i1", "i2"], O: ["o1", "o2", "o3"], a, b, "left.W": W, "left.c": c }, outputs: ["d", "left.y"] })
        // by hand: y = tanh(W x + c) for each input, d the square of the distance
        const layer = (x) => W.map((row, i) => Math.tanh(row[0] * x[0] + row[1] * x[1] + c[i]))
        const ya = layer(a), yb = layer(b)
        const d = ya.reduce((s, v, i) => s + (v - yb[i]) ** 2, 0)
        const bill = ec.entity.find("moqui.math.MathModelDefComposition").condition("mathModelDefId", "CmpPair")
            .orderBy("sequenceNum").useCache(false).list()
        const used = call(S + "get#MathModelDefComposition", { toMathModelDefId: "CmpDense" })
        const copies = ec.entity.find("moqui.math.Tensor").condition("tensorId", "like", "CmpPair_right.%").useCache(false).count()
        return { first, r, d, ya, bill, used, copies, runs: runs() - before }
    },
    then({ r, d, ya, bill, used, copies, runs }) {
        Math.abs(r.results.d - d) < 1e-12
        r.results["left.y"].every((v, i) => Math.abs(v - ya[i]) < 1e-12)
        runs == 1
        bill.length == 2
        bill.map((x) => x.occurrenceName + ":" + x.toMathModelDefId + ":" + x.compositionTypeEnumId).join(",") ==
            "left:CmpDense:MdctComponent,right:CmpDense:MdctComponent"
        JSON.stringify(used).includes("CmpPair")
        copies == 1
    }
})

const NORM = `definition CmpNorm : DeepLearningModel
  let B, T, D be sets
  let X ∈ ℝ^{B×T×D}
  let g, b ∈ ℝ^D
  let e ∈ ℝ
  Y ≔ LN(X; γ = g, β = b, eps = e)

model cmp_norm ≔ CmpNorm
`

feature("a definition whose setting reads a scalar without value is stored in full and runs from the database with the value of the run", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: NORM, persist: true, replace: true })
        const role = ec.entity.find("moqui.math.Parameter").condition("parameterDefId", "LayerNormEpsilon")
            .condition("parameterId", "like", "CmpNorm_%").useCache(false).list()
        const links = ec.entity.find("moqui.math.MathModelData").condition("mathModelDefId", "CmpNorm").useCache(false).count()
        const given = { B: ["b1"], T: ["t1"], D: ["d1", "d2", "d3"], X: [[[1, 2, 3]]], g: [1, 2, 1], b: [0, 0, 1] }
        const ran = call(S + "run#MathModel", { mathModelId: "cmp_norm", inputs: Object.assign({ e: 0.25 }, given), outputs: ["Y"] })
        const missing = failure(() => call(S + "run#MathModel", { mathModelId: "cmp_norm", inputs: given, outputs: ["Y"] }))
        // by hand: mean 2, variance 2/3, Y = γ (x − 2) / √(2/3 + ε) + β
        const s = Math.sqrt(2 / 3 + 0.25)
        const y = JSON.stringify(ran.results.Y).replace(/[\[\]]/g, "").split(",").map(Number)
        return { role, links, y, want: [-1 / s, 0, 1 / s + 1], missing }
    },
    then({ role, links, y, want, missing }) {
        role.length == 1
        role[0].symbolicValue == "e"
        role[0].numericValue == null
        links > 0
        y.length == 3
        y.every((v, i) => Math.abs(v - want[i]) < 1e-12)
        String(missing).includes("E015")
    }
})
