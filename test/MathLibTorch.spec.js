/*
 * T7.4: light regression of MmsmLibTorch. With a worker at moqui-math@worker-path that offers MmsmLibTorch (the
 * launcher podman/moqui-math-worker, docs/Worker.md), linear-relu and a small Pre-LN transformer block run in
 * LibTorch and give, within 1e-6, the values computed here by hand. Without such a worker each feature skips, never
 * passes: the regression stays within its budget on a machine without the worker image.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

function requireLibTorch() {
    const st = call("moqui.math.MathServices.get#ProviderStatus", {})
    if (!st.workerStatus.engines.includes("MmsmLibTorch")) {
        skip("no worker offering MmsmLibTorch at moqui-math@worker-path (podman/moqui-math-worker, docs/Worker.md)")
    }
}

// ---- the oracle: plain JavaScript on nested arrays ----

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
// x Wᵀ + b, with W as torch.nn.Linear stores it ([out, in])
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

// ---- the models ----

const LINEAR_RELU = "definition TorchLinearRelu \"Linear followed by ReLU\" : DeepLearningModel, Inference\n" +
    "  let x ∈ ℝ^{2×4},  W ∈ ℝ^{4×3},  b ∈ ℝ^{3}\n" +
    "  h ≔ x W + b\n" +
    "  y ≔ ReLU(h)\n" +
    "model torch_linear_relu ≔ TorchLinearRelu solved by LibTorch\n"

const BLOCK = "definition TorchBlock \"A small Pre-LN transformer block\" : DeepLearningModel, Inference\n" +
    "  let B = 1,  T = 2,  D = 4,  F = 6,  H = 2\n" +
    "  let x ∈ ℝ^{B×T×D},  W_q, W_k, W_v, W_o ∈ ℝ^{D×D},  W₁ ∈ ℝ^{F×D},  W₂ ∈ ℝ^{D×F},\n" +
    "      b_q, b_k, b_v, b_o, b₂, γ₁, β₁, γ₂, β₂ ∈ ℝ^D,  b₁ ∈ ℝ^F\n" +
    "  a ≔ MHA(LN(x; γ₁, β₁); W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o, heads = H)\n" +
    "  r ≔ x + a\n" +
    "  y ≔ r + ReLU(LN(r; γ₂, β₂) W₁ᵀ + b₁) W₂ᵀ + b₂\n" +
    "model torch_block ≔ TorchBlock solved by LibTorch\n"

// deterministic values in [-1, 1]
function values(rows, cols, seed) {
    return Array.from({ length: rows }, (_, i) =>
        Array.from({ length: cols }, (_, j) => (((i * cols + j) * 37 + seed * 11) % 17 - 8) / 8))
}
const vector = (n, seed) => values(1, n, seed)[0]

feature("linear-relu in LibTorch gives the values computed by hand", {
    when() {
        login("john.doe")
        requireLibTorch()
        const x = values(2, 4, 1), W = values(4, 3, 2), b = vector(3, 3)
        const r = call("moqui.math.MathServices.run#MathModel",
            { text: LINEAR_RELU, inputs: { x, W, b }, outputs: ["h", "y"] })
        const h = addRow(matmul(x, W), b)
        return { r, h, y: relu(h) }
    },
    then({ r, h, y }) {
        r.engine == "MmsmLibTorch"
        largestDifference(r.results.h, h) < 1e-6
        largestDifference(r.results.y, y) < 1e-6
    }
})

feature("a small Pre-LN transformer block in LibTorch gives the values computed by hand", {
    when() {
        login("john.doe")
        requireLibTorch()
        const w = {
            Wq: values(4, 4, 1), Wk: values(4, 4, 2), Wv: values(4, 4, 3), Wo: values(4, 4, 4),
            bq: vector(4, 5), bk: vector(4, 6), bv: vector(4, 7), bo: vector(4, 8)
        }
        const x = values(2, 4, 9), W1 = values(6, 4, 10), W2 = values(4, 6, 11), b1 = vector(6, 12), b2 = vector(4, 13)
        const g1 = vector(4, 14), be1 = vector(4, 15), g2 = vector(4, 16), be2 = vector(4, 17)
        const r = call("moqui.math.MathServices.run#MathModel", {
            text: BLOCK,
            inputs: {
                x: [x], "W_q": w.Wq, "W_k": w.Wk, "W_v": w.Wv, "W_o": w.Wo,
                "b_q": w.bq, "b_k": w.bk, "b_v": w.bv, "b_o": w.bo,
                "W₁": W1, "W₂": W2, "b₁": b1, "b₂": b2, "γ₁": g1, "β₁": be1, "γ₂": g2, "β₂": be2
            },
            outputs: ["y"]
        })
        const res = add(x, mha(layerNorm(x, g1, be1), w, 2))
        const y = add(res, linear(relu(linear(layerNorm(res, g2, be2), W1, b1)), W2, b2))
        return { r, y: [y] }
    },
    then({ r, y }) {
        r.engine == "MmsmLibTorch"
        largestDifference(r.results.y, y) < 1e-6
    }
})
