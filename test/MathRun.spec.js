/*
 * Correzioni C (M4): run#MathModel runs the model with the engine of its method in the conf's method-engine table,
 * takes inputs and outputs, records a MathModelRun (state in its MathModelEvent rows) and stores each result as a
 * MathModelData with generatedByRunId; get#ProviderStatus comes from the real registry and worker.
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

feature("matrix-product: C = A B with A from inputs, exact, recorded as a run with its results", {
    when() {
        login("john.doe")
        const r = call("moqui.math.MathServices.run#MathModel",
            { text: MATRIX_PRODUCT, inputs: { A: [[1, 2, 3], [4, 5, 6]] }, outputs: ["C"] })
        const run = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId).one()
        const data = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", r.mathModelRunId).list()
        const tensor = data.length == 1 ?
            ec.entity.find("moqui.math.Tensor").condition("tensorId", data[0].tensorId).one() : null
        return { r, run, data, tensor, ev: events(r.mathModelRunId) }
    },
    then({ r, run, data, tensor, ev }) {
        // [1 2 3; 4 5 6] [7 8; 9 10; 11 12] by hand
        JSON.stringify(r.results.C) == JSON.stringify([[58, 64], [139, 154]])
        r.engine == "MmsmFaer"
        run.mathModelId == "matrix_product"
        run.hasError == "N"
        run.endDate != null
        run.runningTimeMillis >= 0
        run.messages.includes("engine MmsmFaer, metodo MmsmDirect")
        JSON.parse(run.parameters).engine == "MmsmFaer"
        JSON.stringify(ev) == JSON.stringify(["MmetStart", "MmetCompleted"])
        data.length == 1
        data[0].mathModelId == "matrix_product"
        data[0].purposeEnumId == "MmdpModelOutputs"
        tensor.symbol == "C"
        tensor.shape == "[2,2]"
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
        missing.includes("simbolo `A` senza valore")
        undeclared.includes("<inline>.math:1:")
        undeclared.includes("simbolo `Z` non dichiarato in MatrixAlgebra")
        computed.includes("<inline>.math:7:")
        computed.includes("`C` è calcolato dal modello")
        output.includes("output `W` non dichiarato")
    }
})

feature("a failed run keeps its state and message", {
    when() {
        login("john.doe")
        const err = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: MATRIX_PRODUCT, inputs: { A: [[1, 2], [3, 4]] }, outputs: ["C"] }))
        const runId = /run (\S+):/.exec(err)[1]
        const run = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", runId).one()
        const data = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", runId).list()
        return { err, run, ev: events(runId), data }
    },
    then({ err, run, ev, data }) {
        err.includes("attesa forma [2, 3]")
        run.hasError == "Y"
        run.errors.includes("attesa forma [2, 3]")
        JSON.stringify(ev) == JSON.stringify(["MmetStart", "MmetDiverged"])
        data.length == 0
    }
})

feature("an engine that is not available is an error naming it and the alternatives; a method without engine too", {
    when() {
        login("john.doe")
        const simplex = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: "definition LpModel : LinearProgram, Optimisation\n\n  max_{x, y ∈ ℝ₊}  3x + 4y\n  s.t.\n    x + 2y ≤ 14\n\nmodel lp ≔ LpModel solved by Simplex\n" }))
        const jax = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: "definition D1 : DeepLearningModel, Inference\n  let x ∈ ℝ^{2}\n  y ≔ ReLU(x)\nmodel jax_m ≔ D1 solved by Jax\n" }))
        return { simplex, jax }
    },
    then({ simplex, jax }) {
        simplex.includes("engine MmsmHighs (metodo MmsmSimplex) non disponibile")
        simplex.includes("worker non installato")
        simplex.includes("alternative: ")
        simplex.includes("MmsmDirect (MmsmFaer)")
        jax.includes("nessuna engine per MmsmJax")
        jax.includes("metodi con un'engine disponibile")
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
        err.includes("moqui-math@max-run-seconds non valida")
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
        return { st: call("moqui.math.MathServices.get#ProviderStatus", {}) }
    },
    then({ st }) {
        st.engines.some(e => e.engine == "MmsmFaer" && e.process == "server" && e.capabilities.includes("TtMatrixProduct"))
        st.methods.some(m => m.method == "MmsmDirect" && m.engine == "MmsmFaer" && m.available == true)
        st.methods.some(m => m.method == "MmsmSimplex" && m.engine == "MmsmHighs" && m.available == false)
        st.workerStatus.status.includes("worker non installato")
    }
})
