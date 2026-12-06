/*
 * Phase 2, section 4 (Language.md 11): what persist writes, in one transaction; an error when the model is already
 * there; replace=true through the model's closure, keeping MathModel and MathModelDef; nothing changed when a
 * replace fails.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

function failure(fn) {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}

// test/math/production_plan.math with the constraint of test/math/premium_floor.math, under names of its own
function plan(def, model, floor) {
    return [
        "definition " + def + " : LinearProgram, Optimisation",
        "",
        "  let J, I be sets",
        "  let c, u ∈ ℝ^J,  a ∈ ℝ^{I×J},  b ∈ ℝ^I",
        "",
        "  max_{x ∈ ℝ^J, 0 ≤ x ≤ u}  Σ_{j∈J} c_j x_j",
        "  s.t.",
        "    capacity:  Σ_{j∈J} a_{ij} x_j ≤ b_i      ∀ i ∈ I",
        floor ? "    premium:   x_{premium} ≥ 30" : "",
        "",
        "model " + model + " ≔ " + def + " solved by InteriorPoint",
        "  where J = {standard, premium},  I = {machineA, machineB},",
        "        c = (40, 30),  u = (40, 50),  a = [2 1; 1 2],  b = (100, 80)",
        ""
    ].join("\n")
}

const WITH_FLOOR = plan("PersistPlanning", "persist_plan", true)
const NO_FLOOR = plan("PersistPlanning", "persist_plan", false)

function counts() {
    const n = e => ec.entity.find(e).useCache(false).count()
    return [n("moqui.math.MathModelDef"), n("moqui.math.MathModel"), n("moqui.math.Transformation"),
        n("moqui.math.MathModelRun")].join(",")
}

function has(entity, field, id) {
    return ec.entity.find(entity).condition(field, id).useCache(false).count() > 0
}

function run(text, extra) {
    return call("moqui.math.MathServices.run#MathModel", Object.assign({ text }, extra || {}))
}

feature("run#MathModel from text without persist writes nothing: no records, no MathModelRun, results in the response", {
    when() {
        login("john.doe")
        const before = counts()
        // premium ≥ 30: 1700 at (20, 30), as the premium-floor oracle
        const r = run(plan("TransientPlanning", "transient_plan", true))
        return { r, before, after: counts(), def: has("moqui.math.MathModelDef", "mathModelDefId", "TransientPlanning") }
    },
    then({ r, before, after, def }) {
        Math.abs(r.results.objective - 1700) < 1e-6
        r.mathModelRunId == null
        after == before
        def == false
    }
})

feature("load#Math writes nothing without persist; with persist the definition and the model, and again is an error", {
    when() {
        login("john.doe")
        const before = counts()
        const dry = call("moqui.math.MathServices.load#Math", { text: plan("DryPlanning", "dry_plan", true) })
        const after = counts()
        // persist with replace, so that the state is the same on every run of the spec
        call("moqui.math.MathServices.load#Math", { text: WITH_FLOOR, persist: true, replace: true })
        const written = has("moqui.math.MathModelDef", "mathModelDefId", "PersistPlanning") &&
            has("moqui.math.MathModel", "mathModelId", "persist_plan") &&
            has("moqui.math.Transformation", "transformationId", "PersistPlanning_premium")
        const again = failure(() => call("moqui.math.MathServices.load#Math", { text: WITH_FLOOR, persist: true }))
        const runAgain = failure(() => run(WITH_FLOOR, { persist: true }))
        const noPersist = failure(() => call("moqui.math.MathServices.load#Math", { text: WITH_FLOOR, replace: true }))
        return { dry, before, after, written, again, runAgain, noPersist }
    },
    then({ dry, before, after, written, again, runAgain, noPersist }) {
        dry.mathModelIds[0] == "dry_plan"
        after == before
        written == true
        again.includes("MathModelDef PersistPlanning, MathModel persist_plan esiste già: usa replace=true per sostituirlo")
        runAgain.includes("MathModelDef PersistPlanning, MathModel persist_plan esiste già")
        noPersist.includes("replace=true senza persist=true")
    }
})

feature("replace after taking a constraint out: it is no longer in the database and no longer run; past runs stay", {
    when() {
        login("john.doe")
        const first = run(WITH_FLOOR, { persist: true, replace: true })
        const before = has("moqui.math.Transformation", "transformationId", "PersistPlanning_premium")
        const second = run(NO_FLOOR, { persist: true, replace: true })
        const gone = ["PersistPlanning_premium", "PersistPlanning_premium_Op_0"]
            .filter(id => has("moqui.math.Transformation", "transformationId", id))
            .concat(has("moqui.math.TransformationOperand", "transformationId", "PersistPlanning_premium") ? ["operand"] : [])
            .concat(has("moqui.math.Parameter", "parameterId", "PersistPlanning_premium_Op_1") ? ["parameter"] : [])
        const runs = [first, second].map(r =>
            ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId).one())
        const results = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", first.mathModelRunId).count()
        return { first, second, before, gone, runs, results }
    },
    then({ first, second, before, gone, runs, results }) {
        // 1700 with premium ≥ 30, 2200 without (the production-plan oracle)
        Math.abs(first.results.objective - 1700) < 1e-6
        Math.abs(second.results.objective - 2200) < 1e-6
        before == true
        gone.length == 0
        runs[0].mathModelId == "persist_plan"
        runs[1].mathModelId == "persist_plan"
        results > 0
        JSON.parse(runs[0].parameters).contentHash != JSON.parse(runs[1].parameters).contentHash
        /^sha256:[0-9a-f]{64}$/.test(JSON.parse(runs[0].parameters).contentHash)
    }
})

feature("a definition used by a model the text does not define is not replaced", {
    when() {
        login("john.doe")
        call("moqui.math.MathServices.load#Math", { text: WITH_FLOOR, persist: true, replace: true })
        const before = counts()
        const err = failure(() => call("moqui.math.MathServices.load#Math",
            { text: plan("PersistPlanning", "persist_plan_b", true), persist: true, replace: true }))
        return { err, before, after: counts(), b: has("moqui.math.MathModel", "mathModelId", "persist_plan_b") }
    },
    then({ err, before, after, b }) {
        err.includes("replace non possibile: la definizione PersistPlanning è usata anche da MathModel persist_plan")
        after == before
        b == false
    }
})

feature("a replace that cannot delete a record of the closure fails with the record and changes nothing", {
    when() {
        login("john.doe")
        call("moqui.math.MathServices.load#Math", { text: WITH_FLOOR, persist: true, replace: true })
        // a tensor outside the model that points at one of its definition's tensors
        if (!has("moqui.math.Tensor", "tensorId", "persist_intruder")) {
            ec.entity.makeValue("moqui.math.Tensor").setAll({ tensorId: "persist_intruder",
                parentTensorId: "PersistPlanning_c", rank: 1, shape: "[2]", dataTypeEnumId: "DtFloat64" }).create()
        }
        const before = counts()
        const err = failure(() => call("moqui.math.MathServices.load#Math", { text: NO_FLOOR, persist: true, replace: true }))
        const after = counts()
        const kept = has("moqui.math.Transformation", "transformationId", "PersistPlanning_premium") &&
            has("moqui.math.Tensor", "tensorId", "persist_plan_c") &&
            has("moqui.math.TensorElement", "tensorId", "persist_plan_c")
        ec.entity.find("moqui.math.Tensor").condition("tensorId", "persist_intruder").deleteAll()
        return { err, before, after, kept }
    },
    then({ err, before, after, kept }) {
        /replace non possibile: moqui\.math\.Tensor [^:]*PersistPlanning_c[^:]* non si può cancellare: /.test(err)
        after == before
        kept == true
    }
})

// Language.md 11.2, rule 1: Plan_B_k begins with Plan_ but is Plan_B's
function small(def, model, k) {
    return "definition " + def + " : LinearProgram, Optimisation\n  let k = " + k + "\n  max_{x ∈ ℝ₊}  x\n  s.t.\n" +
        "    cap:  x ≤ k\n\nmodel " + model + " ≔ " + def + " solved by InteriorPoint\n"
}

feature("a replace of Plan leaves the constants of Plan_B, whose ids begin with Plan_", {
    when() {
        login("john.doe")
        call("moqui.math.MathServices.load#Math", { text: small("Plan_B", "plan_b", 3), persist: true, replace: true })
        call("moqui.math.MathServices.load#Math", { text: small("Plan", "plan_a", 2), persist: true, replace: true })
        const r = run(small("Plan", "plan_a", 5), { persist: true, replace: true })
        const k = ec.entity.find("moqui.math.Parameter").condition("parameterId", "Plan_B_k").useCache(false).one()
        const b = run(small("Plan_B", "plan_b", 3))
        return { r, k, b }
    },
    then({ r, k, b }) {
        Math.abs(r.results.objective - 5) < 1e-6
        k != null
        k.numericValue.toNumber() == 3
        Math.abs(b.results.objective - 3) < 1e-6
    }
})
