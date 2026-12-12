/*
 * Phase 3, section 3 (Language.md 8.6): MmsmOnnx. With a worker at moqui-math@worker-path that offers MmsmOnnx (the
 * launcher podman/moqui-math-worker, docs/Worker.md), the classifier of test/fixtures/onnx, called as a function
 * implemented by an ONNX graph, gives within 1e-5 what the reference executor gives for the same graph written in
 * .math on the same weights; a stored definition's content gets its contentHash at the first run, and a graph that
 * differs from it is E020. Without such a worker each feature skips, never passes.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

function requireOnnx() {
    const st = call("moqui.math.MathServices.get#ProviderStatus", {})
    if (!st.workerStatus.engines.includes("MmsmOnnx")) {
        skip("no worker offering MmsmOnnx at moqui-math@worker-path (podman/moqui-math-worker, docs/Worker.md)")
    }
}

const FIXTURES = "component://moqui-math/test/fixtures/onnx/"
const DIR = "test-onnx/"
const DATA = "file:" + ec.factory.getRuntimePath() + "/math/data/" + DIR

// a fixture under data-root, as `name`
function place(fixture, name) {
    const stream = ec.resource.getLocationReference(FIXTURES + fixture).openStream()
    try {
        ec.resource.getLocationReference(DATA + (name || fixture)).putStream(stream)
    } finally {
        stream.close()
    }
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

const X = [[0.3, -1.2, 0.8, 0.05, -0.4, 1.5, -0.7, 0.2]]

const ONNX = name => [
    "definition OnnxSpec" + name + " : DeepLearningModel, Inference",
    "  let x ∈ ℝ^{1×8}",
    "  f : ℝ^{1×8} → ℝ^{4}   implemented by \"" + DIR + "classifier.onnx\" (Onnx)",
    "  y ≔ f(x)",
    "model onnx_spec_" + name + " ≔ OnnxSpec" + name + " solved by Onnx",
    ""
].join("\n")

// the same graph, its weights from the fixture's .npy files
const WRITTEN = [
    "definition OnnxSpecWritten : DeepLearningModel, Inference",
    "  let x ∈ ℝ^{1×8},  W₁ ∈ ℝ^{8×16},  b₁ ∈ ℝ^{16},  W₂ ∈ ℝ^{16×4},  b₂ ∈ ℝ^{4}",
    "  y ≔ softmax(ReLU(x W₁ + b₁) W₂ + b₂)",
    "model onnx_spec_written ≔ OnnxSpecWritten solved by Reference",
    "  where in \"" + DIR + "\" verified by \"manifest.json\":",
    "    W₁ ← \"w1.npy\",  b₁ ← \"b1.npy\",  W₂ ← \"w2.npy\",  b₂ ← \"b2.npy\"",
    ""
].join("\n")

function largestDifference(got, expected) {
    const a = [got].flat(Infinity), b = [expected].flat(Infinity)
    if (a.length != b.length) return Infinity
    return a.reduce((worst, x, i) => Math.max(worst, Math.abs(x - b[i])), 0)
}

feature("the ONNX classifier gives what the same graph written in .math gives", {
    when() {
        login("john.doe")
        requireOnnx()
        for (const f of ["classifier.onnx", "w1.npy", "b1.npy", "w2.npy", "b2.npy", "manifest.json"]) place(f)
        const onnx = call("moqui.math.MathServices.run#MathModel", { text: ONNX("a"), inputs: { x: X }, outputs: ["y"] })
        const written = call("moqui.math.MathServices.run#MathModel", { text: WRITTEN, inputs: { x: X }, outputs: ["y"] })
        return { onnx, written }
    },
    then({ onnx, written }) {
        onnx.engine == "MmsmOnnx"
        written.engine == "MmsmReference"
        onnx.results.y.length == 4
        largestDifference(onnx.results.y, written.results.y[0] || written.results.y) < 1e-5
    }
})

feature("a stored definition's graph gets its contentHash, and a graph that differs from it is E020", {
    when() {
        login("john.doe")
        requireOnnx()
        place("classifier.onnx")
        const first = call("moqui.math.MathServices.run#MathModel",
            { text: ONNX("b"), inputs: { x: X }, outputs: ["y"], persist: true, replace: true })
        const content = ec.entity.find("moqui.math.MathModelDefContent").condition("mathModelDefContentId", "OnnxSpecb_f")
            .useCache(false).one()
        // another file in its place
        place("w1.npy", "classifier.onnx")
        const changed = failure(() => call("moqui.math.MathServices.run#MathModel",
            { mathModelId: "onnx_spec_b", inputs: { x: X }, outputs: ["y"] }))
        place("classifier.onnx")
        return { first, hash: content ? content.contentHash : null, changed }
    },
    then({ first, hash, changed }) {
        first.engine == "MmsmOnnx"
        hash == "sha256:aa47fc5560d33cef7db910c7a617f7023b4c6817fcb4b777a818019dc0f775ca"
        changed != null && changed.includes("E020") && changed.includes("contentHash")
    }
})
