/*
 * Correzioni F (T6.3): run#MathModel sends a model whose engine is the worker's through the supervisor — Compile,
 * Execute, outputs read back with their sha256 — and records a worker crash as a failed run. The worker is the fake
 * one of examples/fake_worker.rs (built by `cargo test`), which computes with the reference executor and offers
 * MmsmLibTorch; without it the feature skips. Timeout, restart with backoff, another protocol version and two
 * parallel processes are in tests/worker_supervisor.rs.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const FAKE_WORKER = "components/addon/moqui-math/target/debug/examples/fake_worker"

// one definition, two models: the second file has only its model and takes the definition from the database
// (Language.md 11.4)
const WORKER_ALGEBRA = "definition WorkerAlgebra : LinearAlgebra, Inference\n" +
    "  let A ∈ ℝ^{2×3}\n" +
    "  let B = [  7  8\n" +
    "             9 10\n" +
    "            11 12 ]\n" +
    "  C ≔ A B\n"

function stored(def) {
    return ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", def).useCache(false).count() > 0
}

function model(name, alone) {
    return (alone ? "" : WORKER_ALGEBRA) + "model " + name + " ≔ WorkerAlgebra solved by LibTorch\n"
}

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

feature("a LibTorch model runs in the worker with checked outputs; a worker crash is a failed run", {
    when() {
        login("john.doe")
        return withConf("moqui-math@worker-path", FAKE_WORKER, () => {
            const st = call("moqui.math.MathServices.get#ProviderStatus", {})
            if (!st.workerStatus.engines.includes("MmsmLibTorch")) {
                skip("worker finto non costruito (" + FAKE_WORKER + "): `cargo test` nel componente")
            }
            const r = call("moqui.math.MathServices.run#MathModel",
                { text: model("worker_product", stored("WorkerAlgebra")), persist: true, replace: true, inputs: { A: [[1, 2, 3], [4, 5, 6]] }, outputs: ["C"] })
            const run = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId).one()
            const err = failure(() => call("moqui.math.MathServices.run#MathModel",
                { text: model("crash_product", true), persist: true, replace: true, inputs: { A: [[1, 2, 3], [4, 5, 6]] }, outputs: ["C"] }))
            const crashId = /run (\S+):/.exec(err)[1]
            const crash = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", crashId).one()
            return { r, run, ev: events(r.mathModelRunId), err, crash, crashEv: events(crashId) }
        })
    },
    then({ r, run, ev, err, crash, crashEv }) {
        // [1 2 3; 4 5 6] [7 8; 9 10; 11 12] by hand
        JSON.stringify(r.results.C) == JSON.stringify([[58, 64], [139, 154]])
        r.engine == "MmsmLibTorch"
        run.hasError == "N"
        JSON.stringify(ev) == JSON.stringify(["MmetStart", "MmetCompleted"])
        err.includes("il worker è terminato durante la run")
        crash.hasError == "Y"
        JSON.stringify(crashEv) == JSON.stringify(["MmetStart", "MmetDiverged"])
    }
})
