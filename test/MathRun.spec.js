/*
 * Correzioni C (M4): run#MathModel runs the model with the engine of its method in the conf's method-engine table,
 * takes inputs and outputs and, with persist=true (Language.md 11), records a MathModelRun (state in its
 * MathModelEvent rows) and stores each result as a MathModelData with generatedByRunId; get#ProviderStatus comes
 * from the real registry and worker.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

// test/math/matrix_product.math
const MATRIX_PRODUCT = "definition MatrixAlgebra \"Matrix algebra transformations\" : LinearAlgebra, Inference\n" +
    "\n" +
    "  let A ∈ ℝ^{2×3}                 % input, supplied at execution time\n" +
    "  let B = [  7  8\n" +
    "             9 10\n" +
    "            11 12 ]\n" +
    "  C ≔ A B\n" +
    "\n" +
    "model matrix_product ≔ MatrixAlgebra\n"

function failure(fn) {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}

function events(runId) {
    return ec.entity.find("moqui.math.MathModelEvent").condition("mathModelRunId", runId)
        .orderBy("sequenceNum").list().map(e => e.eventTypeEnumId)
}

feature("matrix-product: C = A B with A from inputs, exact, recorded with persist as a run with its results", {
    when() {
        login("john.doe")
        const r = call("moqui.math.MathServices.run#MathModel",
            { text: MATRIX_PRODUCT, persist: true, replace: true, inputs: { A: [[1, 2, 3], [4, 5, 6]] }, outputs: ["C"] })
        const run = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId).one()
        const data = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", r.mathModelRunId).list()
        const matrix = data.length == 1 ?
            ec.entity.find("moqui.math.Matrix").condition("matrixId", data[0].matrixId).one() : null
        const cells = ec.entity.find("moqui.math.MatrixComponent").condition("matrixId", data[0].matrixId)
            .orderBy("rowIndex,colIndex").list().map(c => Number(c.realValue))
        return { r, run, data, matrix, cells, ev: events(r.mathModelRunId) }
    },
    then({ r, run, data, matrix, cells, ev }) {
        // [1 2 3; 4 5 6] [7 8; 9 10; 11 12] by hand
        JSON.stringify(r.results.C) == JSON.stringify([[58, 64], [139, 154]])
        r.engine == "MmsmFaer"
        run.mathModelId == "matrix_product"
        run.hasError == "N"
        run.endDate != null
        run.runningTimeMicros >= 0
        run.messages.includes("engine MmsmFaer, method MmsmDirect")
        JSON.parse(run.parameters).engine == "MmsmFaer"
        Boolean(/^sha256:[0-9a-f]{64}$/.test(JSON.parse(run.parameters).modelHash))
        JSON.stringify(ev) == JSON.stringify(["MmetStart", "MmetCompleted"])
        data.length == 1
        data[0].mathModelId == "matrix_product"
        data[0].purposeEnumId == "MmdpModelOutputs"
        data[0].dataTypeEnumId == "MmdtMatrix"
        data[0].tensorId == null
        matrix.symbol == "C"
        matrix.rows == 2
        matrix.cols == 2
        JSON.stringify(cells) == JSON.stringify([58, 64, 139, 154])
        JSON.stringify(JSON.parse(run.results)) == JSON.stringify({ C: { matrixId: data[0].matrixId, shape: [2, 2] } })
    }
})

const KINDS = "definition ResultKinds : LinearAlgebra, Inference\n\n  let a ∈ ℝ\n  let v ∈ ℝ^{2}\n" +
    "  s ≔ 2 a\n  w ≔ a v\n  b ≔ v ≤ 1\n\nmodel result_kinds ≔ ResultKinds solved by Reference\n"

feature("each result is stored as what it is, a number, a vector or a boolean tensor, and stays after a replace", {
    when() {
        login("john.doe")
        const go = () => call("moqui.math.MathServices.run#MathModel",
            { text: KINDS, persist: true, replace: true, inputs: { a: 3, v: [1, 2] }, outputs: ["s", "w", "b"] })
        const r = go()
        go()
        const stored = JSON.parse(ec.entity.find("moqui.math.MathModelRun")
            .condition("mathModelRunId", r.mathModelRunId).useCache(false).one().results)
        const links = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", r.mathModelRunId)
            .useCache(false).list().map(d => d.dataTypeEnumId).sort().join()
        const s = ec.entity.find("moqui.math.Parameter").condition("parameterId", stored.s.parameterId).useCache(false).one()
        const w = ec.entity.find("moqui.math.VectorComponent").condition("vectorId", stored.w.vectorId)
            .orderBy("dimensionIndex").useCache(false).list().map(c => Number(c.realValue))
        const b = ec.entity.find("moqui.math.Tensor").condition("tensorId", stored.b.tensorId).useCache(false).one()
        return { r, links, s, w, b }
    },
    then({ r, links, s, w, b }) {
        JSON.stringify([r.results.s, r.results.w, r.results.b]) == JSON.stringify([6, [3, 6], [1, 0]])
        links == "MmdtParameter,MmdtTensor,MmdtVector"
        s.parameterAlias == "s"
        Number(s.numericValue) == 6
        s.mathModelId == null
        JSON.stringify(w) == JSON.stringify([3, 6])
        b.dataTypeEnumId == "DtBool"
        b.shape == "[2]"
    }
})

const PCA = "definition PcaRun : LinearAlgebra, Analysis\n  let X ∈ ℝ^{3×2}\n  μ ≔ mean(X; dim = 1, keepdim = 1)\n" +
    "  Z ≔ X − μ\n  C ≔ (Zᵀ Z) / 2\n  Λ V ≔ eigh(C)\n  a ≔ |Z|\nmodel pca_run ≔ PcaRun\n"

feature("a PCA is one model, stored and run again from the database, with an absolute value", {
    when() {
        login("john.doe")
        const inputs = { X: [[1, 2], [2, 4], [3, 6]] }, outputs = ["C", "Λ", "a"]
        const text = call("moqui.math.MathServices.run#MathModel", { text: PCA, persist: true, replace: true, inputs, outputs })
        const stored = call("moqui.math.MathServices.run#MathModel", { mathModelId: "pca_run", inputs, outputs })
        return { text: text.results, stored: stored.results }
    },
    then({ text, stored }) {
        // by hand: the rows are on a line, the eigenvalues 0 and 5
        JSON.stringify(text.C) == JSON.stringify([[1, 2], [2, 4]])
        Math.abs(text["Λ"][0][0]) < 1e-12
        Math.abs(text["Λ"][1][1] - 5) < 1e-12
        JSON.stringify(text.a) == JSON.stringify([[1, 2], [0, 0], [1, 2]])
        JSON.stringify(stored) == JSON.stringify(text)
    }
})

feature("a missing value, an undeclared input and an undeclared output are errors at their .math line and column", {
    when() {
        login("john.doe")
        const missing = failure(() => call("moqui.math.MathServices.run#MathModel", { text: MATRIX_PRODUCT, outputs: ["C"] }))
        const undeclared = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: MATRIX_PRODUCT, inputs: { A: [[1, 2, 3], [4, 5, 6]], Z: 1 } }))
        const computed = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: MATRIX_PRODUCT, inputs: { C: [[1, 2], [3, 4]] } }))
        const output = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: MATRIX_PRODUCT, inputs: { A: [[1, 2, 3], [4, 5, 6]] }, outputs: ["W"] }))
        return { missing, undeclared, computed, output }
    },
    then({ missing, undeclared, computed, output }) {
        missing.includes("<inline>.math:3:")
        missing.includes("symbol `A` has no value")
        undeclared.includes("<inline>.math:1:")
        undeclared.includes("symbol `Z` not declared in MatrixAlgebra")
        computed.includes("<inline>.math:7:")
        computed.includes("`C` is computed by the model")
        output.includes("output `W` not declared")
    }
})

feature("a failed run recorded with persist keeps its state and message", {
    when() {
        login("john.doe")
        const err = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: MATRIX_PRODUCT, persist: true, replace: true, inputs: { A: [[1, 2], [3, 4]] }, outputs: ["C"] }))
        const runId = /run (\S+):/.exec(err)[1]
        const run = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", runId).one()
        const data = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", runId).list()
        return { err, run, ev: events(runId), data }
    },
    then({ err, run, ev, data }) {
        err.includes("expected shape [2, 3]")
        run.hasError == "Y"
        run.errors.includes("expected shape [2, 3]")
        JSON.stringify(ev) == JSON.stringify(["MmetStart", "MmetDiverged"])
        data.length == 0
    }
})

feature("an engine that is not available is an error naming it and the alternatives; a method without engine too", {
    when() {
        login("john.doe")
        const simplex = withConf("moqui-math@worker-path", "", () => failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: "definition LpModel : LinearProgram, Optimisation\n\n  max_{x, y ∈ ℝ₊}  3x + 4y\n  s.t.\n    x + 2y ≤ 14\n\nmodel lp ≔ LpModel solved by Simplex\n" })))
        const jax = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: "definition D1 : DeepLearningModel, Inference\n  let x ∈ ℝ^{2}\n  y ≔ ReLU(x)\nmodel jax_m ≔ D1 solved by Jax\n" }))
        return { simplex, jax }
    },
    then({ simplex, jax }) {
        simplex.includes("engine MmsmHighs (method MmsmSimplex) not available")
        simplex.includes("worker not installed")
        simplex.includes("alternatives: ")
        simplex.includes("MmsmDirect (MmsmFaer)")
        jax.includes("no engine for MmsmJax")
        jax.includes("methods with an available engine")
    }
})

feature("an invalid max-run-seconds is an error naming the setting", {
    when() {
        login("john.doe")
        const err = withConf("moqui-math@max-run-seconds", "ten", () => failure(() =>
            call("moqui.math.MathServices.run#MathModel", { text: MATRIX_PRODUCT, inputs: { A: [[1, 2, 3], [4, 5, 6]] } })))
        return { err }
    },
    then({ err }) {
        err.includes("moqui-math@max-run-seconds not valid")
    }
})

feature("a caller without MATH_MODEL_RUN is refused", {
    when() {
        login("joe@public.com")
        const err = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: MATRIX_PRODUCT, inputs: { A: [[1, 2, 3], [4, 5, 6]] } }))
        return { err }
    },
    then({ err }) {
        err.includes("MATH_MODEL_RUN")
    }
})

feature("get#ProviderStatus lists the registry's engines, the method table and the worker's real state", {
    when() {
        login("john.doe")
        // as a server without a worker, also where one is set
        return { st: withConf("moqui-math@worker-path", "", () => call("moqui.math.MathServices.get#ProviderStatus", {})) }
    },
    then({ st }) {
        st.engines.some(e => e.engine == "MmsmFaer" && e.process == "server" && e.capabilities.includes("TtMatrixProduct"))
        st.methods.some(m => m.method == "MmsmDirect" && m.engine == "MmsmFaer" && m.available == true)
        st.methods.some(m => m.method == "MmsmSimplex" && m.engine == "MmsmHighs" && m.available == false)
        st.workerStatus.status.includes("worker not installed")
    }
})

// test/math/production_plan.math with the extra constraint of test/math/premium_floor.math (Language.md 10)
const PLAN_WITH_FLOOR = [
    "definition ProductionPlanning \"Linear production planning\" : LinearProgram, Optimisation",
    "",
    "  let J, I be sets",
    "  let c, u ∈ ℝ^J,  a ∈ ℝ^{I×J},  b ∈ ℝ^I",
    "",
    "  max_{x ∈ ℝ^J, 0 ≤ x ≤ u}  Σ_{j∈J} c_j x_j",
    "  s.t.",
    "    capacity:  Σ_{j∈J} a_{ij} x_j ≤ b_i      ∀ i ∈ I",
    "    premium:   x_{premium} ≥ 30",
    "",
    "model production_plan ≔ ProductionPlanning solved by InteriorPoint",
    "  where J = {standard, premium},  I = {machineA, machineB},",
    "        c = (40, 30),  u = (40, 50),  a = [2 1; 1 2],  b = (100, 80)",
    ""
].join("\n")

// the same without the where: J and I come from the run
const PLAN_NO_WHERE = PLAN_WITH_FLOOR.split("  where")[0]

feature("every run error E001, E003–E006 reads <file>:<line>:<col>: Exxx: <message>, and a recorded run keeps it as JSON with its code", {
    when() {
        login("john.doe")
        // recorded runs (persist=true): those that get as far as the run keep the error in MathModelRun.errors
        const call1 = (text, inputs) => failure(() => call("moqui.math.MathServices.run#MathModel",
            { text, inputs, persist: true, replace: true }))
        const go = inputs => call1(PLAN_WITH_FLOOR, inputs)
        const goFree = inputs => call1(PLAN_NO_WHERE, inputs)
        const errs = {
            E001: goFree({ I: ["machineA", "machineB"], c: [40, 30] }),
            E003: go({ J: ["standard", "premium", "deluxe"] }),
            E004: go({ c: { standard: 40, premiun: 30 } }),
            E005: go({ J: ["standard", "deluxe"], c: [40, 55], u: [40, 30], a: [[2, 2], [1, 1]] }),
            E006: go({ J: ["standard", "premium", "standard"] })
        }
        // the runs recorded before failing, with what MathModelRun.errors keeps
        const stored = {}
        for (const code of Object.keys(errs)) {
            const m = /run (\S+): /.exec(errs[code])
            if (m) {
                const run = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", m[1]).one()
                stored[code] = JSON.parse(run.errors)
            }
        }
        // J given empty is the empty set (Language.md 8.18): the two values of c do not fit it
        const empty = go({ J: [] })
        return { errs, stored, empty }
    },
    then({ errs, stored, empty }) {
        Boolean(/<inline>\.math:\d+:\d+: E001: set J has no members: give them in the where or in the inputs/.test(errs.E001))
        Boolean(/<inline>\.math:\d+:\d+: E003: c has 2 values but J is empty/.test(empty))
        Boolean(/<inline>\.math:\d+:\d+: E003: c has 2 values but J has 3 members \(standard, premium, deluxe\)/.test(errs.E003))
        Boolean(/<inline>\.math:\d+:\d+: E004: c: premium is missing; premiun is not a member of J/.test(errs.E004))
        Boolean(/<inline>\.math:\d+:\d+: E005: x_\{premium\}: premium is not a member of J \(standard, deluxe\)/.test(errs.E005))
        Boolean(/<inline>\.math:\d+:\d+: E006: J: standard repeated/.test(errs.E006))
        // E001, E003, E005 stop a recorded run (found while building the problem); E004, E006 stop the
        // binding of the inputs, before the run exists
        Object.keys(stored).sort().join(",") == "E001,E003,E005"
        stored.E005.code == "E005"
        stored.E005.message == "x_{premium}: premium is not a member of J (standard, deluxe)"
        Boolean(/^<inline>\.math:\d+:\d+$/.test(stored.E005.at))
        stored.E001.code == "E001"
        stored.E003.code == "E003"
    }
})

const TWO_MODELS = MATRIX_PRODUCT + "\nmodel matrix_product_b ≔ MatrixAlgebra\n"

feature("modelName picks the model to run of a text of several; without it, a wrong one or with mathModelId it is an error", {
    when() {
        login("john.doe")
        const inputs = { A: [[1, 2, 3], [4, 5, 6]] }
        const none = failure(() => call("moqui.math.MathServices.run#MathModel", { text: TWO_MODELS, inputs, outputs: ["C"] }))
        const b = call("moqui.math.MathServices.run#MathModel",
            { text: TWO_MODELS, modelName: "matrix_product_b", inputs, outputs: ["C"] })
        const wrong = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: TWO_MODELS, modelName: "matrix_product_c", inputs, outputs: ["C"] }))
        const both = failure(() => call("moqui.math.MathServices.run#MathModel",
            { mathModelId: "matrix_product", modelName: "matrix_product" }))
        return { none, b, wrong, both }
    },
    then({ none, b, wrong, both }) {
        none.includes("name the one to run with modelName")
        JSON.stringify(b.results.C) == JSON.stringify([[58, 64], [139, 154]])
        wrong.includes("model matrix_product_c is not in the text, which has")
        wrong.includes("matrix_product_b")
        both.includes("modelName goes with text or location")
    }
})

// both outputs are over 64 KiB and go to .npy files: where the second (b) goes there is a directory before the run,
// so its file cannot be written after the first (a) is
const N = 91
const TWO_OUTPUTS = "definition TwoOutputs : LinearAlgebra, Inference\n\n  let A ∈ ℝ^{" + N + "×" + N + "}\n" +
    "  a ≔ A + A\n  b ≔ A A\n\nmodel two_outputs ≔ TwoOutputs\n"
const IDENTITY = Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (i == j ? 1 : 0)))

feature("results that cannot be stored leave none of them, and the run closes as failed", {
    when() {
        login("john.doe")
        // the run takes one of the next ids of its sequence
        const next = Number(ec.entity.sequencedIdPrimary("moqui.math.MathModelRun", null, null))
        const candidates = [1, 2, 3].map(k => String(next + k))
        candidates.forEach(id => ec.resource.getLocationReference(
            "runtime://math/runs/" + id + "/" + id + "_Out_2.npy/blocked").putText("a directory where a file goes"))
        const err = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: TWO_OUTPUTS, persist: true, replace: true, inputs: { A: IDENTITY }, outputs: ["a", "b"] }))
        const m = /run (\S+):/.exec(err || "")
        const runId = m ? m[1] : null
        const run = runId ? ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", runId).useCache(false).one() : null
        const data = runId ? ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", runId).useCache(false).list() : []
        const tensors = runId ? ec.entity.find("moqui.math.Matrix").condition("matrixId", runId + "_Out_1").useCache(false).list() : []
        const first = runId ? ec.resource.getLocationReference("runtime://math/runs/" + runId + "/" + runId + "_Out_1.npy").getExists() : true
        return { next: candidates.includes(runId), err, run, ev: runId ? events(runId) : [], data, tensors, first }
    },
    then({ next, err, run, ev, data, tensors, first }) {
        err.includes("the results could not be stored")
        next
        !first
        run.hasError == "Y"
        JSON.stringify(ev) == JSON.stringify(["MmetStart", "MmetDiverged"])
        data.length == 0
        tensors.length == 0
    }
})

feature("the inline limit changes the representation of a boolean result and preserves its declared type", {
    when() {
        login("john.doe")
        const run = bytes => withConf("moqui-math@inline-result-bytes", String(bytes), () =>
            call("moqui.math.MathServices.run#MathModel",
                { text: KINDS, persist: true, replace: true, inputs: { a: 3, v: [1, 2] }, outputs: ["b"] }))
        const inline = run(16)
        const file = run(8)
        const result = JSON.parse(ec.entity.find("moqui.math.MathModelRun")
            .condition("mathModelRunId", file.mathModelRunId).useCache(false).one().results)
        const tensor = ec.entity.find("moqui.math.Tensor").condition("tensorId", result.b.tensorId).useCache(false).one()
        // BM5: above the limit a boolean result is a buffer of docs/BooleanBufferContract.md, its manifest beside it
        const content = ec.entity.find("moqui.math.TensorContent").condition("tensorId", result.b.tensorId).useCache(false).one()
        const manifest = JSON.parse(ec.resource.getLocationReference("runtime://math/runs/" + content.manifestLocation).getText())
        // over a set its axis carries the digest of the members
        const OVER = "definition OverJ : LinearAlgebra\n  let J = {p, q, r}\n  let v ∈ ℝ^J\n  b ≔ v ≤ 1\n\nmodel over_j ≔ OverJ solved by Reference\n"
        const overJ = withConf("moqui-math@inline-result-bytes", "8", () =>
            call("moqui.math.MathServices.run#MathModel", { text: OVER, persist: true, replace: true, inputs: { v: [1, 2, 0] }, outputs: ["b"] }))
        const setManifest = JSON.parse(ec.resource.getLocationReference("runtime://math/runs/" + overJ.results.b.manifest).getText())
        return { inline, file, tensor, content, manifest, overJ, setManifest }
    },
    then({ inline, file, tensor, content, manifest, overJ, setManifest }) {
        JSON.stringify(inline.results.b) == "[1,0]"
        file.results.b.dtype == "bool"
        tensor.dataTypeEnumId == "DtBool"
        file.results.b.location.endsWith(".bits")
        content.contentTypeEnumId == "TCntBoolBitmap"
        content.arrayEncodingEnumId == "TaeBoolPacked"
        content.arrayChecksum == "sha256:4bf5122f344554c53bde2ebb8cd2b7e3d1600ad631c385a5d7cce23c7785459a"
        JSON.stringify(manifest.shape) == "[2]"
        manifest.rowStrideBytes == 1
        manifest.payloadChecksum == content.arrayChecksum
        manifest.axes[0].memberDigest === undefined
        // (1, 0, 1) is the byte 0x05
        overJ.results.b.sha256 == "e77b9a9ae9e30b0dbdb6f510a264ef9de781501d7b6b92ae89eb059c5ab743db"
        setManifest.payloadChecksum == "sha256:" + overJ.results.b.sha256
        setManifest.axes[0].memberDigest == "sha256:e895d746d50fd0a74331119ea43d7a9606fa09800dcd98e74c46552d817abc5c"
    }
})

// BM22: a boolean result kept as a buffer is read again as the input of another model while its model is the one
// that ran; a change of the formula or of the order of the members makes it unusable (E031), never read in another way
feature("a boolean result kept as a buffer is an input while its model is unchanged, and is refused after a change", {
    when() {
        login("john.doe")
        const S = "moqui.math.MathServices."
        const producer = (formula, members) => "definition Positive : LinearAlgebra\n  let J = {" + members + "}\n  let v ∈ ℝ^J\n  b ≔ " + formula +
            "\n\nmodel positive ≔ Positive solved by Reference\n"
        const consumer = (members) => "definition Counter : LinearAlgebra\n  let J = {" + members + "}\n  let b ∈ 𝔹^J\n  n ≔ sum(𝟙(b))\n" +
            "\nmodel counter ≔ Counter solved by Reference\n"
        const load = (text) => call(S + "load#Math", { text, persist: true, replace: true })
        const produce = () => withConf("moqui-math@inline-result-bytes", "8", () =>
            call(S + "run#MathModel", { mathModelId: "positive", inputs: { v: [1, -1, 2, 0] }, outputs: ["b"] }))
        const count = (runId) => call(S + "run#MathModel", { mathModelId: "counter", outputs: ["n"],
            inputs: { b: { mathModelRunId: runId, symbol: "b" } } }).results
        load(producer("v > 0", "p, q, r, s"))
        load(consumer("p, q, r, s"))
        const run = produce()
        const read = count(run.mathModelRunId)
        // the consumer over the same members in another order: a member would be read for another
        load(consumer("q, p, r, s"))
        const reordered = failure(() => count(run.mathModelRunId))
        load(consumer("p, q, r, s"))
        // the producer's formula changed after the run
        load(producer("v ≥ 0", "p, q, r, s"))
        const changed = failure(() => count(run.mathModelRunId))
        const again = produce()
        return { run, read, reordered, changed, fresh: count(again.mathModelRunId) }
    },
    then({ run, read, reordered, changed, fresh }) {
        run.results.b.location.endsWith(".bits")
        read.n == 2
        String(reordered).includes("E031") && String(reordered).includes("same order")
        String(changed).includes("E031") && String(changed).includes("was changed after the run")
        fresh.n == 3
    }
})

feature("a computed subset kept as a result is an input while its model is unchanged, and is refused after a change (B243)", {
    when() {
        login("john.doe")
        const S = "moqui.math.MathServices."
        const producer = (formula) => "definition Chosen : LinearAlgebra\n  let J = {p, q, r, s}\n  let v ∈ ℝ^J\n  B ≔ {x ∈ J | " + formula +
            "}\n\nmodel chosen ≔ Chosen solved by Reference\n"
        const consumer = "definition Sized : LinearAlgebra\n  let J = {p, q, r, s}\n  let b ∈ 𝔹^J\n  T ≔ {x ∈ J | b_x}\n  n ≔ |T|\n" +
            "\nmodel sized ≔ Sized solved by Reference\n"
        const load = (text) => call(S + "load#Math", { text, persist: true, replace: true })
        const produce = () => call(S + "run#MathModel", { mathModelId: "chosen", inputs: { v: [1, -1, 2, 0] }, outputs: ["B"] })
        const count = (runId) => call(S + "run#MathModel", { mathModelId: "sized", outputs: ["n"],
            inputs: { b: { mathModelRunId: runId, symbol: "B" } } }).results.n
        load(producer("v_x > 0"))
        load(consumer)
        const run = produce()
        const read = count(run.mathModelRunId)
        load(producer("v_x ≥ 0"))
        const changed = failure(() => count(run.mathModelRunId))
        return { run, read, changed, fresh: count(produce().mathModelRunId) }
    },
    then({ run, read, changed, fresh }) {
        JSON.stringify(run.results.B) == "[1,0,1,0]" || JSON.stringify(run.results.B) == "[true,false,true,false]"
        read == 2
        String(changed).includes("E031") && String(changed).includes("was changed after the run")
        fresh == 3
    }
})

// "<" before a name or a digit reads as the start of a tag to the check of service parameters: the source is no HTML
feature("a text that compares with < is a source, not HTML, for every service that takes one", {
    when() {
        login("john.doe")
        const text = "definition Below : LinearAlgebra, Analysis\n  let x ∈ ℝ^3\n  let b ∈ ℝ^3\n  m ≔ x <b\n  n ≔ (x < 2) ∧ (b > 1)\n\nmodel below ≔ Below solved by Reference\n"
        const inputs = { x: [1, 2, 3], b: [2, 2, 2] }
        const r = call("moqui.math.MathServices.run#MathModel", { text, inputs, outputs: ["m", "n"] })
        const loaded = call("moqui.math.MathServices.load#Math", { text, persist: true, replace: true })
        const stored = call("moqui.math.MathServices.run#MathModel", { mathModelId: "below", inputs, outputs: ["m", "n"] })
        return { checked: call("moqui.math.MathServices.check#Math", { text }), loaded, r, stored,
            xml: call("moqui.math.MathServices.translate#Math", { text }).xmlText }
    },
    then({ checked, loaded, r, stored, xml }) {
        checked.valid
        loaded.mathModelIds.includes("below")
        xml.includes("TtTensorLt")
        JSON.stringify(r.results.m) == "[1,0,0]"
        JSON.stringify(r.results.n) == "[1,0,0]"
        JSON.stringify(stored.results) == JSON.stringify(r.results)
    }
})
