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

// Language.md 11.4: where persist keeps the source of a definition
const SOURCES = "dbresource://math/defs/"

function versions(location) {
    return Array.from(ec.resource.getLocationReference(location).getVersionHistory()).length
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

// one scenario for what reloads PersistPlanning: load without persist, persist, the errors on a second write, a replace
// that takes a constraint out, and the source's version history
feature("persist and replace of one model: nothing written without persist, an error again, replace drops a constraint and keeps runs and source versions", {
    when() {
        login("john.doe")
        const at = SOURCES + "PersistPlanning.math"
        const before = counts()
        const dry = call("moqui.math.MathServices.load#Math", { text: plan("DryPlanning", "dry_plan", true) })
        const after = counts()
        // persist with replace, so that the state is the same on every run of the spec
        const first = run(WITH_FLOOR, { persist: true, replace: true })
        const written = has("moqui.math.MathModelDef", "mathModelDefId", "PersistPlanning") &&
            has("moqui.math.MathModel", "mathModelId", "persist_plan") &&
            has("moqui.math.Transformation", "transformationId", "PersistPlanning_premium")
        const n1 = versions(at)
        const again = failure(() => call("moqui.math.MathServices.load#Math", { text: WITH_FLOOR, persist: true }))
        const runAgain = failure(() => run(WITH_FLOOR, { persist: true }))
        const noPersist = failure(() => call("moqui.math.MathServices.load#Math", { text: WITH_FLOOR, replace: true }))
        const second = run(NO_FLOOR, { persist: true, replace: true })
        const gone = ["PersistPlanning_premium", "PersistPlanning_premium_Op_0"]
            .filter(id => has("moqui.math.Transformation", "transformationId", id))
            .concat(has("moqui.math.TransformationOperand", "transformationId", "PersistPlanning_premium") ? ["operand"] : [])
            .concat(has("moqui.math.Parameter", "parameterId", "PersistPlanning_premium_Op_1") ? ["parameter"] : [])
        const runs = [first, second].map(r =>
            ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId).one())
        const results = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", first.mathModelRunId).count()
        const ref = ec.resource.getLocationReference(at)
        const history = Array.from(ref.getVersionHistory())
        return { dry, before, after, first, written, n1, again, runAgain, noPersist, second, gone, runs, results,
            n2: history.length, current: ref.getText(), previous: history.slice(1).map(v => v.getText()) }
    },
    then({ dry, before, after, first, written, n1, again, runAgain, noPersist, second, gone, runs, results, n2, current,
        previous }) {
        // load#Math without persist writes nothing
        dry.mathModelIds[0] == "dry_plan"
        after == before
        // persist writes the definition and the model; again without replace is an error
        written == true
        again.includes("MathModelDef PersistPlanning, MathModel persist_plan already exists: use replace=true to replace it")
        runAgain.includes("MathModelDef PersistPlanning, MathModel persist_plan already exists")
        noPersist.includes("replace=true without persist=true")
        // 1700 with premium ≥ 30, 2200 without (the production-plan oracle)
        Math.abs(first.results.objective - 1700) < 1e-6
        Math.abs(second.results.objective - 2200) < 1e-6
        // the constraint taken out is no longer in the database; the past run and its results stay
        gone.length == 0
        runs[0].mathModelId == "persist_plan"
        runs[1].mathModelId == "persist_plan"
        results > 0
        JSON.parse(runs[0].parameters).modelHash != JSON.parse(runs[1].parameters).modelHash
        Boolean(/^sha256:[0-9a-f]{64}$/.test(JSON.parse(runs[0].parameters).modelHash))
        // the replace makes a new version of the source and keeps the previous one in its history
        n2 == n1 + 1
        current == NO_FLOOR
        previous[0] == WITH_FLOOR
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
        err.includes("replace not possible: the definition PersistPlanning is also used by MathModel persist_plan")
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
        const source = ec.resource.getLocationReference(SOURCES + "PersistPlanning.math")
        const before = counts() + "," + versions(SOURCES + "PersistPlanning.math")
        const err = failure(() => call("moqui.math.MathServices.load#Math", { text: NO_FLOOR, persist: true, replace: true }))
        const after = counts() + "," + versions(SOURCES + "PersistPlanning.math")
        const sourceKept = source.getText() == WITH_FLOOR
        const kept = has("moqui.math.Transformation", "transformationId", "PersistPlanning_premium") &&
            has("moqui.math.Tensor", "tensorId", "persist_plan_c") &&
            has("moqui.math.TensorElement", "tensorId", "persist_plan_c")
        ec.entity.find("moqui.math.Tensor").condition("tensorId", "persist_intruder").deleteAll()
        return { err, before, after, kept, sourceKept }
    },
    then({ err, before, after, kept, sourceKept }) {
        Boolean(/replace not possible: moqui\.math\.Tensor [^:]*PersistPlanning_c[^:]* cannot be deleted: /.test(err))
        after == before
        kept == true
        sourceKept == true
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
        Number(k.numericValue) == 3
        Math.abs(b.results.objective - 3) < 1e-6
    }
})

// Language.md 11.4: a file with only models stands on a definition in the database
function modelOnly(def, model, c) {
    return "model " + model + " ≔ " + def + " solved by InteriorPoint\n" +
        "  where J = {standard, premium},  I = {machineA, machineB},\n" +
        "        c = (" + c + "),  u = (40, 50),  a = [2 1; 1 2],  b = (100, 80)\n"
}

feature("a file with only a model stands on a definition in the database: two models share it, the definition untouched", {
    when() {
        login("john.doe")
        // the definition with its first model, once: then shared_b uses it too, and a replace of it is refused
        if (!has("moqui.math.MathModelDef", "mathModelDefId", "SharedPlanning")) {
            call("moqui.math.MathServices.load#Math", { text: plan("SharedPlanning", "shared_a", false), persist: true })
        }
        const before = counts()
        const def = () => ec.entity.find("moqui.math.Transformation").condition("transformationId", "SharedPlanning_capacity")
            .useCache(false).one()
        const stamp = def().lastUpdatedStamp
        const loaded = call("moqui.math.MathServices.load#Math",
            { text: modelOnly("SharedPlanning", "shared_b", "50, 30"), persist: true, replace: true })
        const after = counts()
        const contents = ec.entity.find("moqui.math.MathModelDefContent")
            .condition("mathModelDefId", "SharedPlanning").useCache(false).count()
        // the same source for every run of the spec: the model file again, with replace, leaves the definition
        call("moqui.math.MathServices.load#Math",
            { text: modelOnly("SharedPlanning", "shared_b", "50, 30"), persist: true, replace: true })
        const a = run(modelOnly("SharedPlanning", "shared_a", "40, 30"))
        const b = run(modelOnly("SharedPlanning", "shared_b", "50, 30"))
        return { loaded, before, after, contents, a, b, same: String(def().lastUpdatedStamp) == String(stamp),
            both: has("moqui.math.MathModel", "mathModelId", "shared_a") && has("moqui.math.MathModel", "mathModelId", "shared_b") }
    },
    then({ loaded, before, after, contents, a, b, same, both }) {
        loaded.mathModelDefIds.length == 0
        loaded.mathModelIds[0] == "shared_b"
        // no definition record written: MathModelDef and Transformation counts as before
        after.split(",").slice(0, 1).join() == before.split(",").slice(0, 1).join()
        after.split(",")[2] == before.split(",")[2]
        same == true
        both == true
        // a .math is not a content of its definition
        contents == 0
        // c = (40, 30): 2200 at (40, 20); c = (50, 30): 2600 at the same vertex
        Math.abs(a.results.objective - 2200) < 1e-6
        Math.abs(b.results.objective - 2600) < 1e-6
    }
})

// Language.md 11.4: the records are enough, without any .math
feature("a definition can be used before its first model and without its source", {
    when() {
        login("john.doe")
        const ghost = failure(() => call("moqui.math.MathServices.load#Math", { text: modelOnly("NoSuchPlanning", "ghost", "1, 1") }))
        call("moqui.math.MathServices.load#Math", { text: plan("AlonePlanning", "alone_a", false), persist: true, replace: true })
        const text = plan("IndependentPlan", "first_model", false).split("\nmodel ")[0]
        call("moqui.math.MathServices.load#Math", { text, persist: true, replace: true })
        ec.resource.getLocationReference(SOURCES + "IndependentPlan.math").putText("invalid")
        const first = run(modelOnly("IndependentPlan", "first_model", "50, 30"))
        const ref = ec.resource.getLocationReference(SOURCES + "AlonePlanning.math")
        ref.putText("not a model at all")
        const alone = run(modelOnly("AlonePlanning", "alone_b", "50, 30"))
        if (!has("moqui.math.MathModelDef", "mathModelDefId", "BarePlanning")) {
            ec.entity.makeValue("moqui.math.MathModelDef").setAll({ mathModelDefId: "BarePlanning" }).create()
        }
        const bare = failure(() => run(modelOnly("BarePlanning", "bare_a", "1, 1")))
        return { ghost, alone, bare, first }
    },
    then({ ghost, alone, bare, first }) {
        Math.abs(first.results.objective - 2600) < 1e-6
        ghost.includes("definition NoSuchPlanning not found: neither in the text nor in the database")
        Math.abs(alone.results.objective - 2600) < 1e-6
        bare.includes("definition BarePlanning has no owned data links")
    }
})

feature("a run records the hash of the records it ran, the same from the text and by mathModelId, and the text's apart", {
    when() {
        login("john.doe")
        if (!has("moqui.math.MathModelDef", "mathModelDefId", "SharedPlanning")) {
            call("moqui.math.MathServices.load#Math", { text: plan("SharedPlanning", "shared_a", false), persist: true })
        }
        const fromText = run(modelOnly("SharedPlanning", "shared_c", "45, 30"), { persist: true, replace: true })
        const fromDb = call("moqui.math.MathServices.run#MathModel", { mathModelId: "shared_c" })
        const params = id => JSON.parse(ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", id)
            .useCache(false).one().parameters)
        return { a: params(fromText.mathModelRunId), b: params(fromDb.mathModelRunId) }
    },
    then({ a, b }) {
        Boolean(/^sha256:[0-9a-f]{64}$/.test(a.modelHash))
        a.modelHash == b.modelHash
        Boolean(/^sha256:[0-9a-f]{64}$/.test(a.sourceHash))
        b.sourceHash == null
    }
})

// Language.md 8.10: the tuples are a sparse Tensor, its elements and their indices
feature("a tuple set is written with its tuples, read back by a run, and a replace leaves none of the old ones", {
    when() {
        login("john.doe")
        const text = ec.resource.getLocationText("component://moqui-math/test/math/shortest_path.math", false)
            .replace("solved by Simplex", "solved by InteriorPoint")
            .replace("ShortestPath ", "PersistPath ").replace("≔ ShortestPath", "≔ PersistPath").replace("small_town", "persist_town")
        const elements = () => ec.entity.find("moqui.math.TensorElement").condition("tensorId", "persist_town_E")
            .useCache(false).orderBy("realValue").list().map(e => e.tensorElementId)
        const indices = ids => ids.map(id => ec.entity.find("moqui.math.TensorElementIndex").condition("tensorElementId", id)
            .useCache(false).orderBy("axisIndex").list().map(i => Number(i.dimensionValue)).join(",")).join(" ")
        const first = run(text, { persist: true, replace: true })
        const ids = elements()
        const written = indices(ids)
        const fromDb = call("moqui.math.MathServices.run#MathModel", { mathModelId: "persist_town" })
        // other tuples for this run only; a name that is not in V; a tuple twice
        const other = call("moqui.math.MathServices.run#MathModel", { mathModelId: "persist_town",
            inputs: { E: [["s", "t"], ["s", "a"], ["a", "t"]], c: [9, 1, 3] } })
        const go = E => failure(() => call("moqui.math.MathServices.run#MathModel", { mathModelId: "persist_town", inputs: { E } }))
        const errs = [go([["s", "z"]]), go([["s", "a"], ["s", "a"]]), go([["s", "a", "t"]]), go(["s", "a"])]
        const second = run(text.replace("(s,a), (s,b), (b,a), (a,t), (b,t)", "(s,b), (b,t)").replace("(4, 1, 2, 5, 8)", "(1, 8)"),
            { persist: true, replace: true })
        const left = ids.filter(id => has("moqui.math.TensorElementIndex", "tensorElementId", id)).length
        return { first, written, fromDb, other, errs, second, left, now: indices(elements()) }
    },
    then({ first, written, fromDb, other, errs, second, left, now }) {
        Math.abs(first.results.objective - 8) < 1e-6
        // V = {s, a, b, t}: (s,a) (s,b) (b,a) (a,t) (b,t), in the order of the where
        written == "0,1 0,2 2,1 1,3 2,3"
        Math.abs(fromDb.results.objective - 8) < 1e-6
        Math.abs(other.results.objective - 4) < 1e-6
        errs[0].includes("E005: E: z is not a member of V (s, a, b, t)")
        errs[1].includes("E006: E: (s, a) repeated")
        errs[2].includes("E003: E: (s, a, t) has 3 names, a tuple of E has 2")
        errs[3].includes("is a tuple set") || errs[3].includes("is not a set")
        Math.abs(second.results.objective - 9) < 1e-6
        now == "0,2 2,3"
        left == 2
    }
})

feature("a load in a transaction that rolls back leaves no record of it, and the same load then commits (R051)", {
    when() {
        login("john.doe")
        const text = plan("RolledPlanning", "rolled_plan", true)
        const before = counts()
        const failed = failure(() => ec.transaction.runRequireNew(30, "a load rolled back", () => {
            call("moqui.math.MathServices.load#Math", { text, persist: true })
            throw new Error("rolled back on purpose")
        }))
        const left = {
            counts: counts(),
            def: ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", "RolledPlanning").useCache(false).count(),
            parts: ec.entity.find("moqui.math.Transformation").condition("transformationId", "like", "RolledPlanning%").useCache(false).count()
        }
        call("moqui.math.MathServices.load#Math", { text, persist: true })
        const run = call("moqui.math.MathServices.run#MathModel", { mathModelId: "rolled_plan" })
        return { before, failed, left, run }
    },
    then({ before, failed, left, run }) {
        String(failed).includes("rolled back on purpose")
        left.counts == before && left.def == 0 && left.parts == 0
        run.status == "Solved"
    }
})

feature("a model is run again from its records alone after every cache is cleared, with the same hash and values (R042)", {
    when() {
        login("john.doe")
        call("moqui.math.MathServices.load#Math", { text: plan("ClearedPlanning", "cleared_plan", true), persist: true, replace: true })
        const first = call("moqui.math.MathServices.run#MathModel", { mathModelId: "cleared_plan" })
        ec.cache.clearAllCaches()
        const again = call("moqui.math.MathServices.run#MathModel", { mathModelId: "cleared_plan" })
        const hash = id => JSON.parse(ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", id)
            .useCache(false).one().parameters).modelHash
        return { first, again, a: hash(first.mathModelRunId), b: hash(again.mathModelRunId) }
    },
    then({ first, again, a, b }) {
        again.status == "Solved"
        a == b
        JSON.stringify(again.results) == JSON.stringify(first.results)
    }
})

feature("two loads of one model in transactions open at the same time leave one whole version, or a conflict, never a mix (MC58, N47)", {
    when() {
        login("john.doe")
        const texts = [plan("ConcPlanning", "conc_plan", true), plan("ConcPlanning", "conc_plan", false)]
        call("moqui.math.MathServices.load#Math", { text: texts[1], persist: true, replace: true })
        // each thread its own connection and transaction: it loads, holds the transaction open, then commits
        const outcomes = parallel(2, (n, a) => {
            login("john.doe")
            ec.artifactExecution.disableAuthz()
            const began = ec.transaction.begin(60)
            try {
                call("moqui.math.MathServices.load#Math", { text: a.texts[n], persist: true, replace: true })
                const loaded = Date.now()
                sleep(1500)
                ec.transaction.commit(began)
                return { ok: true, loaded }
            } catch (e) {
                ec.transaction.rollback(began, "MC58 a load that could not finish", null)
                return { ok: false, error: String(e) }
            }
        }, { texts }, { transaction: false })
        const premium = ec.entity.find("moqui.math.Transformation").condition("transformationId", "ConcPlanning_premium")
            .useCache(false).count()
        const run = call("moqui.math.MathServices.run#MathModel", { mathModelId: "conc_plan" })
        return { outcomes, premium, run }
    },
    then({ outcomes, premium, run }) {
        outcomes.some(o => o.ok)
        run.status == "Solved"
        // the floor and its constraint together, or neither: 1700 with the constraint, 2200 without it
        premium > 0 ? Math.abs(run.results.objective - 1700) < 1e-6 : Math.abs(run.results.objective - 2200) < 1e-6
    }
})
