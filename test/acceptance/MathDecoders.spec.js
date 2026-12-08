/*
 * Phase 3, T7.5: the Pre-LN transformer blocks and the nanoGPT decoders of groovy-math run in LibTorch through the
 * worker, their weights read from data-root and checked against their config.json (Language.md 8.6), and give
 * groovy-math's golden values within 1e-4 (as its DecoderParityTest). The fixtures are those of
 * test/fixtures/groovy-math (sha256 in test/fixtures/MANIFEST.json), copied under data-root by each feature.
 * Without a worker offering MmsmLibTorch (podman/moqui-math-worker, docs/Worker.md) each feature skips.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const FIXTURES = "component://moqui-math/test/fixtures/groovy-math/"
const DATA = "file:" + ec.factory.getRuntimePath() + "/math/data/models/"

function requireLibTorch() {
    const st = call("moqui.math.MathServices.get#ProviderStatus", {})
    if (!st.workerStatus.engines.includes("MmsmLibTorch")) {
        skip("no worker offering MmsmLibTorch at moqui-math@worker-path (podman/moqui-math-worker, docs/Worker.md)")
    }
}

function bytes(location) {
    const stream = ec.resource.getLocationReference(location).openStream()
    try {
        return stream.readAllBytes()
    } finally {
        stream.close()
    }
}

// a fixture folder under data-root at models/<folder>/: its config.json and the files it lists; the config
function place(folder) {
    const config = JSON.parse(ec.resource.getLocationReference(FIXTURES + folder + "/config.json").getText())
    for (const file of ["config.json"].concat(Object.keys(config.checksums))) {
        ec.resource.getLocationReference(DATA + folder + "/" + file).putStream(bytes(FIXTURES + folder + "/" + file))
    }
    return config
}

// the values of a little-endian float32 or float64 .npy, flat, with its shape
function npy(location) {
    const b = bytes(location)
    const view = new DataView(b.buffer, b.byteOffset, b.byteLength)
    const length = b[6] == 1 ? view.getUint16(8, true) : view.getUint32(8, true)
    const start = (b[6] == 1 ? 10 : 12) + length
    const header = String.fromCharCode.apply(null, Array.from(b.slice(start - length, start)))
    const descr = /'descr': '([^']*)'/.exec(header)[1]
    const shape = /'shape': \(([^)]*)\)/.exec(header)[1].split(",").map(s => s.trim()).filter(s => s).map(Number)
    const width = descr == "<f4" ? 4 : descr == "<f8" ? 8 : 0
    if (!width) throw new Error(location + ": " + descr + " is not float32 or float64")
    const n = shape.reduce((p, d) => p * d, 1)
    const values = []
    for (let i = 0; i < n; i++) {
        values.push(width == 4 ? view.getFloat32(start + 4 * i, true) : view.getFloat64(start + 8 * i, true))
    }
    return { shape, values }
}

function largestDifference(got, expected) {
    const a = [got].flat(Infinity)
    if (a.length != expected.length) return Infinity
    return a.reduce((worst, x, i) => Math.max(worst, Math.abs(x - expected[i])), 0)
}

function run(text, output) {
    return call("moqui.math.MathServices.run#MathModel", { text, outputs: [output] }).results[output]
}

// ---- the Pre-LN transformer block (generate_transformer_golden.py: LayerNorm, MHA with biases, exact GELU) ----

function block(folder, n) {
    const c = place(folder)
    return [
        "definition PreLnBlockParity" + n + " \"Pre-LN transformer block\" : DeepLearningModel, Inference",
        "",
        "  let B = " + c.batch_size + ",  T = " + c.seq_len + ",  D = " + c.d_model + ",  F = " + c.d_ffn +
            ",  H = " + c.num_heads,
        "  let x ∈ ℝ^{B×T×D},  W_q, W_k, W_v, W_o ∈ ℝ^{D×D},  W₁ ∈ ℝ^{F×D},  W₂ ∈ ℝ^{D×F},",
        "      b_q, b_k, b_v, b_o, b₂, γ₁, β₁, γ₂, β₂ ∈ ℝ^D,  b₁ ∈ ℝ^F",
        "",
        "  a ≔ MHA(LN(x; γ₁, β₁); W_q, b_q, W_k, b_k, W_v, b_v, W_o, b_o, heads = H)",
        "  r ≔ x + a",
        "  y ≔ r + GELU(LN(r; γ₂, β₂) W₁ᵀ + b₁) W₂ᵀ + b₂",
        "",
        "model block_parity_" + n + " ≔ PreLnBlockParity" + n + " solved by LibTorch",
        "  where in \"models/" + folder + "/\" verified by \"config.json\":",
        "    x ← \"input.npy\",  γ₁ ← \"ln1_w.npy\",  β₁ ← \"ln1_b.npy\",  γ₂ ← \"ln2_w.npy\",  β₂ ← \"ln2_b.npy\",",
        "    W_q ← \"q_w.npy\",  b_q ← \"q_b.npy\",  W_k ← \"k_w.npy\",  b_k ← \"k_b.npy\",",
        "    W_v ← \"v_w.npy\",  b_v ← \"v_b.npy\",  W_o ← \"out_w.npy\",  b_o ← \"out_b.npy\",",
        "    W₁ ← \"ffn1_w.npy\",  b₁ ← \"ffn1_b.npy\",  W₂ ← \"ffn2_w.npy\",  b₂ ← \"ffn2_b.npy\"",
        ""
    ].join("\n")
}

// the largest difference from the golden output of the block of `folder`
function blockParity(folder, n) {
    login("john.doe")
    requireLibTorch()
    const y = run(block(folder, n), "y")
    return { worst: largestDifference(y, npy(FIXTURES + folder + "/golden_output.npy").values) }
}

feature("the Pre-LN block transformer_block in LibTorch is groovy-math's golden within 1e-4", {
    when() {
        return blockParity("transformer_block", "1")
    },
    then({ worst }) {
        worst < 1e-4
    }
})

feature("the Pre-LN block transformer_block_config2 in LibTorch is groovy-math's golden within 1e-4", {
    when() {
        return blockParity("transformer_block_config2", "2")
    },
    then({ worst }) {
        worst < 1e-4
    }
})

feature("the Pre-LN block transformer_block_config3 in LibTorch is groovy-math's golden within 1e-4", {
    when() {
        return blockParity("transformer_block_config3", "3")
    },
    then({ worst }) {
        worst < 1e-4
    }
})

feature("the Pre-LN block transformer_block_random in LibTorch is groovy-math's golden within 1e-4", {
    when() {
        return blockParity("transformer_block_random", "r")
    },
    then({ worst }) {
        worst < 1e-4
    }
})

// ---- nanoGPT (generate_decoder_goldens.py, gpt style): test/math/nanogpt.math, and its seeded dimensions ----

const NANOGPT = ec.resource.getLocationReference("component://moqui-math/test/math/nanogpt.math").getText()
const SUPERSCRIPT = "⁰¹²³⁴⁵⁶⁷⁸⁹"

// nanogpt.math with the dimensions of config `c` and the files of models/decoders/<folder>/
function nanogpt(c, folder) {
    const rows = Array.from({ length: c.B }, () => Array.from({ length: c.T }, (_, t) => t).join(" ")).join("; ")
    const swaps = [
        [/let B = 2, {2}T = 6, {2}V = 24, {2}D = 16, {2}F = 64, {2}H = 2/,
            "let B = " + c.B + ",  T = " + c.T + ",  V = " + c.V + ",  D = " + c.D + ",  F = " + c.d_ff + ",  H = " + c.H],
        [/let L = \(0, 1\)/, "let L = (" + Array.from({ length: c.blocks }, (_, i) => i).join(", ") + ")"],
        [/h⁽²⁾/, "h⁽" + SUPERSCRIPT[c.blocks] + "⁾"],
        [/where pos = \[[^\]]*\]/, "where pos = [" + rows + "]"],
        [/models\/decoders\/gpt_small\//, "models/decoders/" + folder + "/"],
        [/definition NanoGpt /, "definition NanoGptParity" + folder.replace("gpt_", "") + " "],
        [/model nanogpt ≔ NanoGpt /, "model nanogpt_" + folder + " ≔ NanoGptParity" + folder.replace("gpt_", "") + " "]
    ]
    let text = NANOGPT
    for (const [from, to] of swaps) {
        if (!from.test(text)) throw new Error("nanogpt.math no longer has " + from)
        text = text.replace(from, to)
    }
    return text
}

// the largest difference from the logits of the decoder of `folder`
function decoderParity(folder) {
    login("john.doe")
    requireLibTorch()
    const c = place("decoders/" + folder)
    const logits = run(nanogpt(c, folder), "logits")
    return { worst: largestDifference(logits, npy(FIXTURES + "decoders/" + folder + "/logits.npy").values) }
}

feature("nanoGPT gpt_small in LibTorch gives groovy-math's logits within 1e-4", {
    when() {
        return decoderParity("gpt_small")
    },
    then({ worst }) {
        worst < 1e-4
    }
})

feature("nanoGPT gpt_seeded in LibTorch gives groovy-math's logits within 1e-4", {
    when() {
        return decoderParity("gpt_seeded")
    },
    then({ worst }) {
        worst < 1e-4
    }
})
