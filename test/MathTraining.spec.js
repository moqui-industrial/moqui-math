/*
 * Trainings (Language.md 8.14): the gradient and the optimizers of LibTorch on a loss written in .math, through run#MathModel.
 * The oracle is PyTorch (test/fixtures/training/training.py). With a worker at moqui-math@worker-path that offers MmsmLibTorch
 * (podman/moqui-math-worker, docs/Worker.md); without one each feature skips, never passes.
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
const HOME = "component://moqui-math/test/fixtures/training/training"
const ORACLE = JSON.parse(ec.resource.getLocationText(HOME + ".json", false))

function requireLibTorch() {
    const st = call(S + "get#ProviderStatus", {})
    if (!st.workerStatus.engines.includes("MmsmLibTorch")) {
        skip("no worker offering MmsmLibTorch at moqui-math@worker-path (podman/moqui-math-worker, docs/Worker.md)")
    }
}

const named = (prefix, n) => Array.from({ length: n }, (_, i) => prefix + (i + 1))
const ROWS = named("n", 10), B = named("b", 3)
const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}
const apart = (a, b) => {
    const x = [a].flat(Infinity), y = [b].flat(Infinity)
    return x.length != y.length ? Infinity : Math.max(...x.map((v, i) => Math.abs(v - y[i])))
}

feature("a network is trained as PyTorch trains it, and a model predicts with what it learned", {
    when() {
        login("john.doe")
        requireLibTorch()
        call(S + "load#Math", { location: HOME + ".math", persist: true, replace: true })
        call(S + "load#Math", { persist: true, replace: true, text:
            "definition NetSays : DeepLearningModel, Inference\n  let M, B, H, C be sets\n  let X ∈ ℝ^{M×B}\n" +
            "  let U ∈ ℝ^{B×H},  u ∈ ℝ^H,  V ∈ ℝ^{H×C},  v ∈ ℝ^C\n" +
            "  p ≔ softmax(ReLU(X U + u) V + v; dim = 2)\nmodel net_says ≔ NetSays\n" })
        const { X, Y, U0, V0, expected } = ORACLE.net
        const H = named("h", 5), C = named("c", 3)
        const r = call(S + "run#MathModel", { mathModelId: "net", inputs: { N: ROWS, B, H, C, X, Y, "U₀": U0, "V₀": V0 },
            outputs: ["U", "u", "V", "v"] })
        const of = (symbol) => ({ mathModelRunId: r.mathModelRunId, symbol })
        const said = call(S + "run#MathModel", { mathModelId: "net_says", outputs: ["p"],
            inputs: { M: ROWS, B, H, C, X, U: of("U"), u: of("u"), V: of("V"), v: of("v") } }).results.p
        // the loss again, from the probabilities of the model that predicts
        const loss = -said.map((row, n) => Math.log(row[Y[n].indexOf(1)])).reduce((a, b) => a + b) / said.length
        return {
            r, loss, expected,
            perf: ec.entity.find("moqui.math.MathModelPerf").condition("mathModelRunId", r.mathModelRunId).one(),
            messages: ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId).one().messages
        }
    },
    then({ r, loss, expected, perf, messages }) {
        r.engine == "MmsmLibTorch"
        r.status == "Solved"
        ["U", "u", "V", "v", "objective"].every((k) => apart(r.results[k], expected[k]) < 1e-10)
        Math.abs(loss - expected.objective) < 1e-10
        perf.epochs == 50
        perf.totalBatches == 150
        perf.paramCount == 38
        Math.abs(perf.trainLossFinal - expected.objective) < 1e-10
        messages.includes("training: 50 epochs over the 10 members of N in batches of 4, 150 steps")
        messages.includes("started from 0: u, v")
    }
})

feature("a training goes on from an earlier run: ten steps and ten more are twenty", {
    when() {
        login("john.doe")
        requireLibTorch()
        const text = (epochs) =>
            "definition GoOn : DeepLearningModel, Training\n  let N, B be sets\n  let X ∈ ℝ^{N×B},  y ∈ ℝ^N,  w₀ ∈ ℝ^B,  b₀ ∈ ℝ\n" +
            "  r ≔ X w + b − y\n  min_{w ∈ ℝ^B, b ∈ ℝ}  mean(r ⊙ r)\n" +
            "model go_on ≔ GoOn solved by LibTorchTraining with LibTorchOptimizer = Sgd, EngineLearningRate = 0.1, EngineEpochs = " +
            epochs + "\n  starting from w = w₀,  b = b₀\n"
        const { X, y } = ORACLE.regression
        const train = (epochs, w, b) => call(S + "run#MathModel", { text: text(epochs), persist: true, replace: true,
            inputs: { N: ROWS, B, X, y, "w₀": w, "b₀": b }, outputs: ["w", "b"] })
        const whole = train(20, [0, 0, 0], 0).results
        // the model stays the same between the two halves: a changed one could not be read (11.8)
        const first = train(10, [0, 0, 0], 0)
        const of = (symbol) => ({ mathModelRunId: first.mathModelRunId, symbol })
        const second = call(S + "run#MathModel", { mathModelId: "go_on",
            inputs: { N: ROWS, B, X, y, "w₀": of("w"), "b₀": of("b") }, outputs: ["w", "b"] }).results
        return { whole, first: first.results, second }
    },
    then({ whole, first, second }) {
        apart(first.w, whole.w) > 1e-6
        apart(second.w, whole.w) < 1e-12
        apart(second.b, whole.b) < 1e-12
        second.objective < first.objective
    }
})

feature("a training whose loss grows without end fails with its code and gives nothing back", {
    when() {
        login("john.doe")
        requireLibTorch()
        const { X, y } = ORACLE.regression
        const err = failure(() => call(S + "run#MathModel", { persist: true, replace: true, inputs: { N: ROWS, B, X, y }, outputs: ["w"], text:
            "definition TooFast : DeepLearningModel, Training\n  let N, B be sets\n  let X ∈ ℝ^{N×B},  y ∈ ℝ^N\n  r ≔ X w − y\n" +
            "  min_{w ∈ ℝ^B}  mean(r ⊙ r)\n" +
            "model too_fast ≔ TooFast solved by LibTorchTraining with LibTorchOptimizer = Sgd, EngineLearningRate = 1e200\n" }))
        const last = ec.entity.find("moqui.math.MathModelRun").condition("mathModelId", "too_fast").one()
        return {
            err, last,
            results: Number(ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", last.mathModelRunId).count())
        }
    },
    then({ err, last, results }) {
        err.includes("E032")
        err.includes("the loss is not finite at step")
        JSON.parse(last.errors).code == "E032"
        results == 0
    }
})

feature("a training with dropout and the positions of the classes is PyTorch's, and the stored loss keeps its reduction", {
    when() {
        login("john.doe")
        requireLibTorch()
        call(S + "load#Math", { location: HOME + ".math", persist: true, replace: true })
        const { X, y, U0, V0, expected } = ORACLE.dropped
        const r = call(S + "run#MathModel", { mathModelId: "dropped", outputs: ["U", "u", "V", "v"],
            inputs: { N: ROWS, B, H: named("h", 5), C: named("c", 3), X, y, "U₀": U0, "V₀": V0 } })
        const each = call(S + "run#MathModel", { persist: true, replace: true, outputs: ["l"], text:
            "definition EachLoss : LinearAlgebra, Analysis\n  let a, b ∈ ℝ^3\n  l ≔ mse_loss(a, b; reduction = \"none\")\nmodel each_loss ≔ EachLoss\n",
            inputs: { a: [1, 2, 3], b: [1, 0, 6] } }).results.l
        const bad = failure(() => call(S + "run#MathModel", { mathModelId: "dropped",
            inputs: { N: ROWS, B, H: named("h", 5), C: named("c", 3), X, y: y.map((k) => k - 1), "U₀": U0, "V₀": V0 } }))
        return {
            r, expected, each, bad,
            reduction: ec.entity.find("moqui.math.TransformationOperand").condition("transformationId", "EachLoss_l")
                .condition("operandTypeEnumId", "TotEnumValue").list().length
        }
    },
    then({ r, expected, each, bad, reduction }) {
        ["U", "u", "V", "v", "objective"].every((k) => apart(r.results[k], expected[k]) < 1e-10)
        apart(each, [0, 4, 9]) == 0
        reduction == 1
        bad.includes("E019")
        bad.includes("from 1 to 3")
    }
})

feature("a training with a cosine rate keeps its curve, and another model reads it as a matrix", {
    when() {
        login("john.doe")
        requireLibTorch()
        call(S + "load#Math", { location: HOME + ".math", persist: true, replace: true })
        const { X, y, expected } = ORACLE.cosine
        const r = call(S + "run#MathModel", { mathModelId: "cosine", inputs: { N: ROWS, B, X, y }, outputs: ["w", "b"] })
        const run = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId).one()
        const link = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", r.mathModelRunId)
            .condition("dataTypeEnumId", "MmdtApproxFunc").one()
        const id = link.approximatedFunctionId
        const curve = ec.entity.find("moqui.math.ApproximatedFunction").condition("approximatedFunctionId", id).one()
        const part = (part) => ({ approximatedFunctionId: id, part })
        const read = call(S + "run#MathModel", { text:
            "definition CurveRead : DeepLearningModel, Inference\n  let L ∈ ℝ^{20×2},  t ∈ ℝ^20\n" +
            "  total ≔ sum(L; dim = 1)\n  epochs ≔ sum(t)\nmodel curve_read ≔ CurveRead\n",
            inputs: { L: part("values"), t: part("abscissas") }, outputs: ["total", "epochs"] }).results
        return { r, expected, run, curve, read }
    },
    then({ r, expected, run, curve, read }) {
        ["w", "b", "objective"].every((k) => apart(r.results[k], expected[k]) < 1e-10)
        curve.purposeEnumId == "AfpTrainingCurve"
        run.approximatedFunctionId == curve.approximatedFunctionId
        // the epochs, the losses and the rates of CosineAnnealingLR, one sample an epoch
        read.epochs == 210
        Math.abs(read.total[0] - expected.curve.map((p) => p[1]).reduce((a, b) => a + b)) < 1e-9
        Math.abs(read.total[1] - expected.curve.map((p) => p[2]).reduce((a, b) => a + b)) < 1e-12
        run.messages.includes("learning rate from 1.000000e-1 to 1.609427e-3")
    }
})

feature("one cycle of the rate and a clipped gradient train as PyTorch, through the settings of the model", {
    when() {
        login("john.doe")
        requireLibTorch()
        call(S + "load#Math", { location: HOME + ".math", persist: true, replace: true })
        const { X, Y, U0, V0, expected } = ORACLE.clipped
        const H = named("h", 5), C = named("c", 3)
        const r = call(S + "run#MathModel", { mathModelId: "clipped", inputs: { N: ROWS, B, H, C, X, Y, "U₀": U0, "V₀": V0 },
            outputs: ["U", "u", "V", "v"] })
        return { r, expected }
    },
    then({ r, expected }) {
        ["U", "u", "V", "v", "objective"].every((k) => apart(r.results[k], expected[k]) < 1e-10)
    }
})
