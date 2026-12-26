/*
 * A design pattern in a use (Language.md 11.16; CompositionPlan A2, MC13–MC14): the implementations of a pattern of the
 * database are read when a text names it; the one that fits the use takes its place, the bill names it and never the
 * pattern, and where it is used reads it back. None, or more than one, is M042; a retired one or one not yet valid is
 * never taken; a pattern is never a component of the bill.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        clear()
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."
const PATTERN = "PatTestResidual"
const IMPLS = ["PatResLinear", "PatResTanh", "PatResGated"]
const TEXTS = {
    PatResLinear: "definition PatResLinear : DeepLearningModel\n  let x ∈ ℝ^2\n  F : ℝ^2 → ℝ^2\n  y ≔ x + F(x)\n",
    PatResTanh: "definition PatResTanh : DeepLearningModel\n  let x ∈ ℝ^2\n  y ≔ x + tanh(x)\n",
    PatResGated: "definition PatResGated : DeepLearningModel\n  let x, g ∈ ℝ^2\n  y ≔ x + g ⊙ tanh(x)\n",
    PatLinear: "definition PatLinear : DeepLearningModel\n  let x ∈ ℝ^2, W ∈ ℝ^{2×2}\n  y ≔ W x\n",
}
const block = (uses, binds) => "definition PatBlock : DeepLearningModel\n  let a, c ∈ ℝ^2, M ∈ ℝ^{2×2}\n  " + uses +
    " as r\n  r: " + binds + "\n  out ≔ r.y\n\nmodel patblock ≔ PatBlock solved by Direct\n"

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
const links = (field, id) => ec.entity.find("moqui.math.MathModelDefComposition").condition(field, id).useCache(false)
function clear() {
    for (const id of ["PatBlock"].concat(IMPLS)) links("mathModelDefId", id).deleteAll()
    links("toMathModelDefId", PATTERN).deleteAll()
    ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", PATTERN).deleteAll()
}
// the pattern, its three implementations and the operation in the database, each linked to the pattern from now
function fresh() {
    clear()
    ec.entity.makeValue("moqui.math.MathModelDef").setAll({ mathModelDefId: PATTERN, modelName: PATTERN,
        modelTypeEnumId: "MmtDesignPattern" }).createOrUpdate()
    for (const [id, t] of Object.entries(TEXTS)) call(S + "load#Math", { text: t, persist: true, replace: true })
    for (const id of IMPLS) {
        const d = ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", id).useCache(false).one()
        d.set("releaseStatusId", null); d.update()
        call(S + "store#MathModelDefComposition", { mathModelDefId: id, toMathModelDefId: PATTERN,
            compositionTypeEnumId: "MdctImplements" })
    }
}
const notes = (r) => JSON.stringify(r.diagnostics || [])

feature("the use of a pattern takes the implementation that fits it, writes it in the bill and runs as the use that names it", {
    when() {
        login("john.doe")
        fresh()
        const linear = call(S + "check#Math", { text: block("uses PatTestResidual(PatLinear)", "x = a, F.W = M") })
        const gated = call(S + "check#Math", { text: block("uses PatTestResidual", "x = a, g = c") })
        const run = call(S + "run#MathModel", { text: block("uses PatTestResidual(PatLinear)", "x = a, F.W = M"),
            persist: true, replace: true, inputs: { a: [1, 2], M: [[2, 0], [0, 3]] }, outputs: ["out"] })
        const bill = links("mathModelDefId", "PatBlock").list().map(l => l.toMathModelDefId + ":" + l.compositionTypeEnumId)
        const usedBy = call(S + "get#MathModelDefComposition", { toMathModelDefId: "PatResLinear" }).usedBy
            .map(u => u.mathModelDefId)
        const implementations = call(S + "get#MathPatternImplementations", { mathModelDefId: PATTERN }).implementations
            .map(i => i.mathModelDefId)
        return { linear, gated, out: run.results.out, bill, usedBy, implementations }
    },
    then({ linear, gated, out, bill, usedBy, implementations }) {
        linear.valid == true
        notes(linear).includes("W042")
        notes(linear).includes("PatResLinear")
        gated.valid == true
        notes(gated).includes("PatResGated")
        JSON.stringify(out) == "[3,8]"
        bill.includes("PatResLinear:MdctComponent")
        !bill.some(b => b.startsWith(PATTERN))
        usedBy.includes("PatBlock")
        JSON.stringify(implementations.slice().sort()) == JSON.stringify(IMPLS.slice().sort())
    }
})

feature("two implementations that fit, or none, are M042 with their names; a retired one or one not yet valid is not taken", {
    when() {
        login("john.doe")
        fresh()
        const both = call(S + "check#Math", { text: block("uses PatTestResidual", "x = a") })
        const two = call(S + "check#Math", { text: block("uses PatTestResidual(PatLinear, PatLinear)", "x = a") })
        const gated = ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", "PatResGated").useCache(false).one()
        gated.set("releaseStatusId", "MathModelRetired"); gated.update()
        const retired = call(S + "check#Math", { text: block("uses PatTestResidual", "x = a") })
        gated.set("releaseStatusId", null); gated.update()
        // the link of PatResTanh starts tomorrow: only PatResGated holds now
        const tanh = links("mathModelDefId", "PatResTanh").list()[0]
        tanh.set("fromDate", Date.now() + 86400000); tanh.update()
        const future = call(S + "check#Math", { text: block("uses PatTestResidual", "x = a") })
        links("toMathModelDefId", PATTERN).deleteAll()
        const none = call(S + "check#Math", { text: block("uses PatTestResidual", "x = a") })
        return { both, two, retired, future, none }
    },
    then({ both, two, retired, future, none }) {
        both.valid == false
        notes(both).includes("M042")
        notes(both).includes("PatResGated, PatResTanh")
        two.valid == false
        notes(two).includes("M042")
        notes(retired).includes("PatResTanh")
        notes(future).includes("PatResGated")
        none.valid == false
        notes(none).includes("M042")
        notes(none).includes("no implementation")
    }
})

feature("a pattern is never a component: the bill refuses it, and a text written with it holds the implementation", {
    when() {
        login("john.doe")
        fresh()
        const refused = failure(() => call(S + "store#MathModelDefComposition", { mathModelDefId: "PatResTanh",
            toMathModelDefId: PATTERN, compositionTypeEnumId: "MdctComponent", occurrenceName: "p" }))
        call(S + "load#Math", { text: block("uses PatTestResidual(PatLinear)", "x = a, F.W = M"), persist: true, replace: true })
        const toPattern = links("toMathModelDefId", PATTERN).list().filter(l => l.compositionTypeEnumId == "MdctComponent").length
        return { refused, toPattern }
    },
    then({ refused, toPattern }) {
        String(refused).includes("only the target of MdctImplements")
        toPattern == 0
    }
})

feature("a link that ends at a millisecond holds one millisecond before and not at it, for where-used and for implementations", {
    when() {
        login("john.doe")
        fresh()
        const end = Math.floor(Date.now() / 1000) * 1000 + 3600500
        const tanh = links("mathModelDefId", "PatResTanh").list()[0]
        tanh.set("thruDate", end); tanh.update()
        const at = (asOf) => ({
            impls: call(S + "get#MathPatternImplementations", { mathModelDefId: PATTERN, asOf }).implementations.map(i => i.mathModelDefId),
            users: call(S + "get#MathModelDefComposition", { toMathModelDefId: PATTERN, asOf }).usedBy.map(u => u.mathModelDefId),
        })
        return { before: at(end - 1), atEnd: at(end) }
    },
    then({ before, atEnd }) {
        before.impls.includes("PatResTanh")
        before.users.includes("PatResTanh")
        !atEnd.impls.includes("PatResTanh")
        !atEnd.users.includes("PatResTanh")
        atEnd.impls.includes("PatResLinear")
    }
})

// the composite approved with its implementation, then the implementation relabeled in the catalog and replaced by a
// new definition: the approved composite reads and runs as before, and its bill and its components do not change
feature("an approved composite stays reproducible after its component is relabeled and replaced", {
    when() {
        login("john.doe")
        fresh()
        links("mathModelDefId", "PatResLinear2").deleteAll()
        call(S + "load#Math", { text: block("uses PatTestResidual(PatLinear)", "x = a, F.W = M"), persist: true, replace: true })
        const approve = (id) => {
            for (const s of ["MathModelTested", "MathModelApproved"])
                call(S + "update#MathModelDefStatus", { mathModelDefId: id, releaseStatusId: s })
        }
        for (const id of ["PatResLinear", "PatLinear", "PatBlock"]) approve(id)
        const before = call(S + "read#MathModel", { mathModelId: "patblock" }).canonical
        // relabeled: a category of the catalog
        const member = call(S + "store#MathModelDefCategoryMember", { mathModelDefCategoryId: "MdcStructural",
            mathModelDefId: "PatResLinear" }).mathModelDefCategoryMemberId
        // replaced: a new definition that replaces the approved one
        call(S + "load#Math", { text: TEXTS.PatResLinear.replace(/PatResLinear/g, "PatResLinear2").replace("x + F(x)", "F(x) + x"),
            persist: true, replace: true })
        call(S + "store#MathModelDefComposition", { mathModelDefId: "PatResLinear2", toMathModelDefId: "PatResLinear",
            compositionTypeEnumId: "MdctReplacement" })
        const after = call(S + "read#MathModel", { mathModelId: "patblock" }).canonical
        const run = call(S + "run#MathModel", { mathModelId: "patblock", inputs: { a: [1, 2], M: [[2, 0], [0, 3]] }, outputs: ["out"] })
        const rebill = failure(() => call(S + "store#MathModelDefComposition", { mathModelDefId: "PatBlock",
            toMathModelDefId: "PatResLinear2", compositionTypeEnumId: "MdctComponent", occurrenceName: "r2" }))
        const rewrite = failure(() => call(S + "load#Math", { text: TEXTS.PatResLinear.replace("x + F(x)", "F(x) + x"),
            persist: true, replace: true }))
        // undo for the other features
        ec.entity.find("moqui.math.MathModelDefCategoryMember").condition("mathModelDefCategoryMemberId", member).deleteAll()
        for (const id of ["PatResLinear", "PatLinear", "PatBlock", "PatResLinear2"]) {
            const d = ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", id).useCache(false).one()
            if (d) { d.set("releaseStatusId", null); d.update() }
        }
        links("mathModelDefId", "PatResLinear2").deleteAll()
        return { same: before == after, out: run.results.out, rebill, rewrite }
    },
    then({ same, out, rebill, rewrite }) {
        same == true
        JSON.stringify(out) == "[3,8]"
        String(rebill).includes("released")
        String(rewrite).includes("released")
    }
})
