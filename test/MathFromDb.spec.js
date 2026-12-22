/*
 * Phase 2, section 5 (Language.md 11.5): a model run from the database by its mathModelId. Every model of the corpus
 * reads back as its translation; a model broken by hand in the database, through the entity API, fails with its
 * code (Language.md 10, E010–E018) and names the record.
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

// the files of test/math with a model
const CORPUS = ["ampl_diet", "ampl_multmip1", "ampl_steel", "ampl_transport", "damped_oscillator", "derivatives",
    "energy_dispatch", "integrals", "linear_relu", "load_limit", "matrix_decompositions", "matrix_product", "nanogpt", "onnx_classifier",
    "image_filters", "cavity_flow", "ortools_lp", "pca", "premium_floor", "production_plan",
    "route_transport", "shift_assignment", "shortest_path", "array_derivatives", "sparse_grid", "cstr_m83"]

// a JSON value with the keys of its objects in order, so that two equal values print the same
function sorted(v) {
    if (Array.isArray(v)) return v.map(sorted)
    if (v === null || typeof v !== "object") return v
    const out = {}
    for (const k of Object.keys(v).sort()) out[k] = sorted(v[k])
    return out
}

feature("every model of the corpus, loaded with persist, reads back from the database as it was written, and can be replaced", {
    when() {
        login("john.doe")
        const differ = []
        let models = 0
        for (const name of CORPUS) {
            const location = "component://moqui-math/test/math/" + name + ".math"
            const loaded = call("moqui.math.MathServices.load#Math", { location, persist: true, replace: true })
            const expected = loaded.canonical
            // the closures of the file's models together (two files have two models)
            const read = {}
            for (const m of loaded.mathModelIds) {
                models++
                const c = JSON.parse(call("moqui.math.MathServices.read#MathModel", { mathModelId: m }).canonical)
                for (const e of Object.keys(c)) read[e] = Object.assign(read[e] || {}, c[e])
            }
            // what differs, by entity and key, for the failure's message
            const ex = JSON.parse(expected)
            if (JSON.stringify(sorted(read)) != JSON.stringify(sorted(ex))) {
                const d = []
                for (const e of new Set(Object.keys(read).concat(Object.keys(ex)))) {
                    for (const k of new Set(Object.keys(read[e] || {}).concat(Object.keys(ex[e] || {})))) {
                        const a = JSON.stringify(sorted((read[e] || {})[k])), b = JSON.stringify(sorted((ex[e] || {})[k]))
                        if (a != b) d.push(e + " " + k + ": db " + a + " / tr " + b)
                    }
                }
                differ.push(name + ": " + d.slice(0, 6).join(" | "))
            }
            const again = failure(() => call("moqui.math.MathServices.load#Math", { location, persist: true, replace: true }))
            if (again) differ.push(name + ": " + again)
        }
        return { differ: differ.join("\n"), models }
    },
    then({ differ, models }) {
        // 26 files, three of them with two models
        models == 29
        differ == ""
    }
})

const MP = "matrix_product"
const C = "MatrixAlgebra_C"
const A = { A: [[1, 2, 3], [4, 5, 6]] }

function run(extra) {
    return call("moqui.math.MathServices.run#MathModel", Object.assign({ mathModelId: MP }, extra || {}))
}

function operand(role) {
    return ec.entity.find("moqui.math.TransformationOperand").condition("transformationId", C)
        .condition("operandTypeEnumId", role).useCache(false).one()
}

// the error of a run of the stored model after `change`, which `undo` takes back
function broken(change, undo, extra) {
    const kept = change()
    const err = failure(() => run(extra === undefined ? { inputs: A } : extra))
    undo(kept)
    return err
}

// the right operand with other fields, put back as it was after the run
function rightOperand(fields) {
    return broken(() => {
        const o = operand("TotRightMatrix")
        const before = o.getMap()
        o.setAll(fields).update()
        return before
    }, before => {
        const o = ec.entity.find("moqui.math.TransformationOperand").condition("transformationId", C)
            .condition("operandIndex", before.operandIndex).useCache(false).one()
        o.setAll(before).update()
    })
}

feature("a title of 255 characters is stored in modelName and reads back whole", {
    when() {
        login("john.doe")
        // 255 characters: the width of text-medium, the type of MathModelDef.modelName
        const title = ("A long title of a definition, written as a sentence, which the record keeps whole. ").repeat(4).slice(0, 255)
        const text = "definition LongTitled \"" + title + "\" : LinearAlgebra, Analysis\n  let x ∈ ℝ\n  r ≔ 2 x\n\nmodel long_titled ≔ LongTitled\n"
        const loaded = call("moqui.math.MathServices.load#Math", { text, persist: true, replace: true })
        const def = ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", "LongTitled").useCache(false).one()
        return { title, stored: def ? def.modelName : null, ids: loaded.mathModelIds }
    },
    then({ title, stored, ids }) {
        title.length == 255
        stored == title
        ids.length == 1
    }
})

feature("a stored model runs by its mathModelId, recorded, as from its text; and each run reads the database again", {
    when() {
        login("john.doe")
        call("moqui.math.MathServices.load#Math", { location: "component://moqui-math/test/math/" + MP + ".math",
            persist: true, replace: true })
        const r = run({ inputs: A })
        const record = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId)
            .useCache(false).one()
        // B changed by hand is the B of the next run: [7 8; 9 10; 11 12] with 7 → 70
        const b = ec.entity.find("moqui.math.MatrixComponent").condition("matrixId", "MatrixAlgebra_B")
            .condition("rowIndex", 0).condition("colIndex", 0).useCache(false).one()
        const was = b.realValue
        b.set("realValue", 70).update()
        const again = run({ inputs: A })
        b.set("realValue", was).update()
        const replace = failure(() => run({ inputs: A, replace: true }))
        const both = failure(() => run({ inputs: A, text: "model x ≔ MatrixAlgebra\n" }))
        return { r, record, again, replace, both }
    },
    then({ r, record, again, replace, both }) {
        // A B = [58 64; 139 154]
        r.results.C[0][0] == 58
        r.results.C[1][1] == 154
        record.mathModelId == "matrix_product"
        JSON.parse(record.parameters).source.mathModelId == "matrix_product"
        Boolean(/^sha256:/.test(JSON.parse(record.parameters).modelHash))
        // 1·70 + 2·9 + 3·11
        again.results.C[0][0] == 121
        replace.includes("replace=true with mathModelId")
        both.includes("exactly one of `text`, `location`, or `mathModelId`")
    }
})

feature("a stored model broken by hand fails with its code and names the record: E010, E012, E013, E014, E015, E016, E017", {
    when() {
        login("john.doe")
        call("moqui.math.MathServices.load#Math", { location: "component://moqui-math/test/math/" + MP + ".math",
            persist: true, replace: true })
        const e010 = broken(() => {
            const o = operand("TotRightMatrix")
            const before = o.getMap()
            o.delete()
            return before
        }, before => ec.entity.makeValue("moqui.math.TransformationOperand").setAll(before).create())
        const e012 = rightOperand({ operandMatrixId: null, operandTransformationId: C })
        const e013 = broken(() => {
            const t = ec.entity.find("moqui.math.Transformation").condition("transformationId", C).useCache(false).one()
            t.set("transformationTypeEnumId", "TtLessEqual").update()
        }, () => ec.entity.find("moqui.math.Transformation").condition("transformationId", C).useCache(false).one()
            .set("transformationTypeEnumId", "TtMatrixProduct").update())
        const e014 = rightOperand({ operandMatrixId: "MatrixAlgebra_A" })
        const e015 = failure(() => run({}))
        const e016 = failure(() => call("moqui.math.MathServices.run#MathModel", { mathModelId: "no_such_model" }))
        const e016read = failure(() => call("moqui.math.MathServices.read#MathModel", { mathModelId: "no_such_model" }))
        const e017 = rightOperand({ operandTypeEnumId: "TotLeft" })
        // a dangling operand: the database's foreign key refuses it before any run (E011 is for the Rust test)
        const dangling = failure(() => operand("TotRightMatrix").set("operandMatrixId", "X").update())
        const ok = run({ inputs: A })
        return { e010, e012, e013, e014, e015, e016, e016read, e017, dangling, ok }
    },
    then({ e010, e012, e013, e014, e015, e016, e016read, e017, dangling, ok }) {
        e010.includes("MatrixAlgebra_C: E010: Transformation MatrixAlgebra_C (TtMatrixProduct): the role TotRight… is missing")
        e012.includes("MatrixAlgebra_C: E012: cycle: MatrixAlgebra_C → MatrixAlgebra_C")
        e013.includes("MatrixAlgebra_C: E013: engine MmsmFaer does not run TtLessEqual (Transformation MatrixAlgebra_C")
        e014.includes("MatrixAlgebra_C: E014: Transformation MatrixAlgebra_C (TtMatrixProduct): shapes [2, 3] and [2, 3]")
        e015.includes(": E015: symbol `A` has no value")
        e016.includes("E016: mathModelId no_such_model not found")
        e016read.includes("E016: mathModelId no_such_model not found")
        e017.includes("MatrixAlgebra_C: E017: Transformation MatrixAlgebra_C (TtMatrixProduct): role TotLeft repeated")
        dangling != null
        // every change was taken back
        ok.results.C[0][0] == 58
    }
})
