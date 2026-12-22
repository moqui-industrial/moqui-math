/*
 * F5/F6/F10: Acceptance spec for MmsmCandle (inference) and MmsmCandleTraining (training) through run#MathModel.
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
const CANDLE_NET = "component://moqui-math/test/fixtures/candle/net.math"
const TORCH_ORACLE = JSON.parse(ec.resource.getLocationText("component://moqui-math/test/fixtures/training/training.json", false))

const matmul = (a, b) => a.map(row => b[0].map((_, j) => row.reduce((s, x, k) => s + x * b[k][j], 0)))
const transpose = m => m[0].map((_, j) => m.map(row => row[j]))
const addRow = (m, v) => m.map(row => row.map((x, j) => x + v[j]))
const add = (a, b) => a.map((row, i) => row.map((x, j) => x + b[i][j]))
const relu = m => m.map(row => row.map(x => Math.max(0, x)))
const layerNorm = (m, g, b) => m.map(row => {
    const mean = row.reduce((s, x) => s + x, 0) / row.length
    const v = row.reduce((s, x) => s + (x - mean) * (x - mean), 0) / row.length
    return row.map((x, j) => (x - mean) / Math.sqrt(v + 1e-5) * g[j] + b[j])
})
const softmax = row => {
    const top = Math.max(...row)
    const e = row.map(x => Math.exp(x - top))
    const s = e.reduce((a, x) => a + x, 0)
    return e.map(x => x / s)
}
const linear = (x, w, b) => addRow(matmul(x, transpose(w)), b)
function mha(x, w, heads) {
    const q = linear(x, w.Wq, w.bq), k = linear(x, w.Wk, w.bk), v = linear(x, w.Wv, w.bv)
    const dk = x[0].length / heads
    const out = x.map(() => new Array(x[0].length).fill(0))
    for (let h = 0; h < heads; h++) {
        const cols = m => m.map(row => row.slice(h * dk, (h + 1) * dk))
        const scores = matmul(cols(q), transpose(cols(k))).map(row => softmax(row.map(s => s / Math.sqrt(dk))))
        matmul(scores, cols(v)).forEach((row, i) => row.forEach((y, j) => { out[i][h * dk + j] = y }))
    }
    return linear(out, w.Wo, w.bo)
}

function largestDifference(got, expected) {
    const a = [got].flat(Infinity), b = [expected].flat(Infinity)
    if (a.length != b.length) return Infinity
    return a.reduce((worst, x, i) => Math.max(worst, Math.abs(x - b[i])), 0)
}

function values(rows, cols, seed) {
    return Array.from({ length: rows }, (_, i) =>
        Array.from({ length: cols }, (_, j) => (((i * cols + j) * 37 + seed * 11) % 17 - 8) / 8))
}
const vector = (n, seed) => values(1, n, seed)[0]
const named = (prefix, n) => Array.from({ length: n }, (_, i) => prefix + (i + 1))

const LINEAR_RELU = "definition CandleLinearRelu \"Linear followed by ReLU\" : DeepLearningModel, Inference\n" +
    "  let x ∈ ℝ^{2×4},  W ∈ ℝ^{4×3},  b ∈ ℝ^{3}\n" +
    "  h ≔ x W + b\n" +
    "  y ≔ ReLU(h)\n" +
    "model candle_linear_relu ≔ CandleLinearRelu solved by Candle\n"

const BLOCK = "definition CandleBlock \"A small Pre-LN transformer block\" : DeepLearningModel, Inference\n" +
    "  let B = 1,  T = 2,  D = 4,  F = 6,  H = 2\n" +
    "  let x ∈ ℝ^{B×T×D},  W_q, W_k, W_v, W_o ∈ ℝ^{D×D},  W₁ ∈ ℝ^{F×D},  W₂ ∈ ℝ^{D×F},\n" +
    "      b_q, b_k, b_v, b_o, b₂, γ₁, β₁, γ₂, β₂ ∈ ℝ^D,  b₁ ∈ ℝ^F\n" +
    "  a ≔ MHA(LN(x; γ₁, β₁); W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o, heads = H)\n" +
    "  r ≔ x + a\n" +
    "  y ≔ r + ReLU(LN(r; γ₂, β₂) W₁ᵀ + b₁) W₂ᵀ + b₂\n" +
    "model candle_block ≔ CandleBlock solved by Candle\n"

feature("linear-relu in Candle gives the values computed by hand", {
    when() {
        login("john.doe")
        const x = values(2, 4, 1), W = values(4, 3, 2), b = vector(3, 3)
        const r = call(S + "run#MathModel",
            { text: LINEAR_RELU, inputs: { x, W, b }, outputs: ["h", "y"] })
        const h = addRow(matmul(x, W), b)
        return { r, h, y: relu(h) }
    },
    then({ r, h, y }) {
        r.engine == "MmsmCandle"
        r.status == "Solved"
        largestDifference(r.results.h, h) < 1e-6
        largestDifference(r.results.y, y) < 1e-6
    }
})

feature("a Pre-LN transformer block in Candle gives the values computed by hand", {
    when() {
        login("john.doe")
        const x = values(2, 4, 1)
        const W_q = values(4, 4, 2), W_k = values(4, 4, 3), W_v = values(4, 4, 4), W_o = values(4, 4, 5)
        const b_q = vector(4, 6), b_k = vector(4, 7), b_v = vector(4, 8), b_o = vector(4, 9)
        const g1 = vector(4, 10).map(v => v + 1.5), be1 = vector(4, 11)
        const g2 = vector(4, 12).map(v => v + 1.5), be2 = vector(4, 13)
        const W1 = values(6, 4, 14), b1 = vector(6, 15), W2 = values(4, 6, 16), b2 = vector(4, 17)
        const r = call(S + "run#MathModel", {
            text: BLOCK,
            inputs: {
                x: [x], W_q, W_k, W_v, W_o, b_q, b_k, b_v, b_o,
                "γ₁": g1, "β₁": be1, "γ₂": g2, "β₂": be2,
                "W₁": W1, "b₁": b1, "W₂": W2, "b₂": b2
            },
            outputs: ["y"]
        })
        const attn = mha(layerNorm(x, g1, be1), {
            Wq: W_q, bq: b_q, Wk: W_k, bk: b_k, Wv: W_v, bv: b_v, Wo: W_o, bo: b_o
        }, 2)
        const res = add(x, attn)
        const mlp = linear(relu(linear(layerNorm(res, g2, be2), W1, b1)), W2, b2)
        return { r, expected: [add(res, mlp)] }
    },
    then({ r, expected }) {
        r.engine == "MmsmCandle"
        r.status == "Solved"
        largestDifference(r.results.y, expected) < 1e-5
    }
})

feature("net_candle in CandleTraining trains 50 epochs / 150 steps and reduces loss", {
    when() {
        login("john.doe")
        call(S + "load#Math", { location: CANDLE_NET, persist: true, replace: true })
        const { X, Y, U0, V0 } = TORCH_ORACLE.net
        const N = named("n", 10), B = named("b", 3), H = named("h", 5), C = named("c", 3)
        const r = call(S + "run#MathModel", {
            mathModelId: "net_candle",
            inputs: { N, B, H, C, X, Y, "U₀": U0, "V₀": V0 },
            outputs: ["U", "u", "V", "v"]
        })
        return {
            r,
            perf: ec.entity.find("moqui.math.MathModelPerf").condition("mathModelRunId", r.mathModelRunId).one()
        }
    },
    then({ r, perf }) {
        r.status == "Solved"
        r.engine == "MmsmCandle"
        perf.epochs == 50
        perf.totalBatches == 150
        perf.paramCount == 38
        perf.trainLossFinal > 0 && perf.trainLossFinal < 2.5
        Math.abs(r.results.objective - perf.trainLossFinal) < 1e-10
        r.results.U.length == 3
        r.results.V.length == 5
    }
})

feature("deterministic EngineShuffle = 0 CandleTraining matches exact JS SGD oracle", {
    when() {
        login("john.doe")
        const modelSrc = "definition TinySgd : DeepLearningModel, Training\n" +
            "  let N, B be sets\n" +
            "  let X ∈ ℝ^{N×B}, y ∈ ℝ^N\n" +
            "  let w₀ ∈ ℝ^B\n" +
            "  r ≔ X w + b − y\n" +
            "  min_{w ∈ ℝ^B, b ∈ ℝ} mean(r ⊙ r)\n" +
            "model candle_sgd_det ≔ TinySgd solved by CandleTraining over N with EngineOptimizer = Sgd, EngineLearningRate = 0.1, EngineEpochs = 1, EngineBatchSize = 2, EngineShuffle = 0\n" +
            "  starting from w = w₀, b = 0\n"
        const r = call(S + "run#MathModel", {
            text: modelSrc,
            inputs: {
                N: ["n1", "n2"],
                B: ["b1", "b2"],
                X: [[1.0, 2.0], [3.0, -1.0]],
                y: [1.0, 2.0],
                "w₀": [0.5, -0.5]
            },
            outputs: ["w", "b"]
        })
        return { r }
    },
    then({ r }) {
        r.status == "Solved"
        r.engine == "MmsmCandle"
        largestDifference(r.results.w, [0.65, -0.20]) < 1e-10
        largestDifference(r.results.b, [0.15]) < 1e-10
    }
})
