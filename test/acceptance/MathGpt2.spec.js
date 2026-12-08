/*
 * Phase 3, T7.5/T7.6: GPT-2 small (124M parameters) in LibTorch through the worker, its weights read by name from
 * the published model.safetensors (Language.md 8.6) and checked against test/fixtures/gpt2/manifest.json, gives
 * the logits of Hugging Face transformers for one prompt within 1e-3, in two forms that agree within 1e-5:
 * - the heads by hand: the fused projection c_attn applied, its output sliced into q, k and v, reshaped and
 *   permuted into heads for Attention;
 * - the fused weight sliced into the weights of q, k and v, transposed to the layout of MHA.
 * GELU is GPT-2's gelu_new, GELU(x; approximate = 1). Conv1D stores its weights [in, out]: x W, not x Wᵀ.
 * The weights (548 MB) stay out of git: test/fixtures/gpt2/fetch-weights.sh puts them in place; without them, or
 * without a worker offering MmsmLibTorch, the feature skips.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const FIXTURES = "component://moqui-math/test/fixtures/gpt2/"
const DATA = "file:" + ec.factory.getRuntimePath() + "/math/data/models/gpt2/"
const RUNS = "file:" + ec.factory.getRuntimePath() + "/math/runs/"

function copy(from, to) {
    const stream = ec.resource.getLocationReference(from).openStream()
    try {
        ec.resource.getLocationReference(to).putStream(stream)
    } finally {
        stream.close()
    }
}

// the files of the reference and the weights under data-root at models/gpt2/
function place() {
    const weights = ec.resource.getLocationReference(FIXTURES + "weights/model.safetensors")
    if (!weights.getExists()) {
        skip("no weights at test/fixtures/gpt2/weights/model.safetensors: run test/fixtures/gpt2/fetch-weights.sh")
    }
    for (const file of ["manifest.json", "input_ids.npy", "causal_mask.npy"]) {
        copy(FIXTURES + file, DATA + file)
    }
    copy(FIXTURES + "weights/model.safetensors", DATA + "model.safetensors")
}

// the values of a little-endian float32 or float64 .npy, flat
function npy(location) {
    const stream = ec.resource.getLocationReference(location).openStream()
    let b
    try {
        b = stream.readAllBytes()
    } finally {
        stream.close()
    }
    const view = new DataView(b.buffer, b.byteOffset, b.byteLength)
    const length = b[6] == 1 ? view.getUint16(8, true) : view.getUint32(8, true)
    const start = (b[6] == 1 ? 10 : 12) + length
    const header = String.fromCharCode.apply(null, Array.from(b.slice(start - length, start)))
    const width = /'descr': '<f4'/.test(header) ? 4 : /'descr': '<f8'/.test(header) ? 8 : 0
    if (!width) throw new Error(location + ": not float32 or float64")
    const n = (b.length - start) / width
    const values = new Array(n)
    for (let i = 0; i < n; i++) {
        values[i] = width == 4 ? view.getFloat32(start + 4 * i, true) : view.getFloat64(start + 8 * i, true)
    }
    return values
}

function largestDifference(a, b) {
    if (a.length != b.length) return Infinity
    let worst = 0
    for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]))
    return worst
}

const L = "(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)"
const P = "(1, 3, 2, 4)"

// the definition `name`, its block `block` (lines for ℓ), and the model `model` reading the published weights
function gpt2(name, description, declarations, block, model) {
    const w = (symbol, tensor) => symbol + " ← \"model.safetensors\"[\"" + tensor + "\"]"
    return [
        "definition " + name + " \"" + description + "\" : DeepLearningModel, Inference",
        "",
        "  let B = 1,  T = 13,  V = 50257,  N = 1024,  D = 768,  E = 2304,  F = 3072,  H = 12,  d_k = 64",
        "  let L = " + L,
        "",
        "  let ids, pos ∈ ℤ^{B×T},  W_te ∈ ℝ^{V×D},  W_pe ∈ ℝ^{N×D},  M ∈ ℝ^{T×T},  γ_f, β_f ∈ ℝ^D",
        "  let W_a⁽ˡ⁾ ∈ ℝ^{D×E},  b_a⁽ˡ⁾ ∈ ℝ^E,  W_p⁽ˡ⁾ ∈ ℝ^{D×D},  W_f⁽ˡ⁾ ∈ ℝ^{D×F},  b_f⁽ˡ⁾ ∈ ℝ^F,  W_m⁽ˡ⁾ ∈ ℝ^{F×D},",
        "      b_o⁽ˡ⁾, b_m⁽ˡ⁾, γ₁⁽ˡ⁾, β₁⁽ˡ⁾, γ₂⁽ˡ⁾, β₂⁽ˡ⁾ ∈ ℝ^D     ∀ ℓ ∈ L"
    ].concat(declarations, [
        "",
        "  h⁽⁰⁾ ≔ W_te[ids] + W_pe[pos]",
        "",
        "  ∀ ℓ ∈ L:"
    ], block.map(line => "    " + line), [
        "    h⁽ˡ⁺¹⁾ ≔ r⁽ˡ⁾ + GELU(LN(r⁽ˡ⁾; γ₂⁽ˡ⁾, β₂⁽ˡ⁾) W_f⁽ˡ⁾ + b_f⁽ˡ⁾; approximate = 1) W_m⁽ˡ⁾ + b_m⁽ˡ⁾",
        "",
        "  logits ≔ LN(h⁽¹²⁾; γ_f, β_f) W_teᵀ                   % tied head",
        "",
        "model " + model + " ≔ " + name + " solved by LibTorch",
        "  where pos = [0 1 2 3 4 5 6 7 8 9 10 11 12]",
        "  where in \"models/gpt2/\" verified by \"manifest.json\":",
        "    ids ← \"input_ids.npy\",  M ← \"causal_mask.npy\",  " + w("W_te", "wte.weight") + ",  " +
            w("W_pe", "wpe.weight") + ",",
        "    " + w("γ_f", "ln_f.weight") + ",  " + w("β_f", "ln_f.bias") + ",",
        "    " + w("W_a⁽ˡ⁾", "h.{ℓ}.attn.c_attn.weight") + ",  " + w("b_a⁽ˡ⁾", "h.{ℓ}.attn.c_attn.bias") + ",",
        "    " + w("W_p⁽ˡ⁾", "h.{ℓ}.attn.c_proj.weight") + ",  " + w("b_o⁽ˡ⁾", "h.{ℓ}.attn.c_proj.bias") + ",",
        "    " + w("W_f⁽ˡ⁾", "h.{ℓ}.mlp.c_fc.weight") + ",  " + w("b_f⁽ˡ⁾", "h.{ℓ}.mlp.c_fc.bias") + ",",
        "    " + w("W_m⁽ˡ⁾", "h.{ℓ}.mlp.c_proj.weight") + ",  " + w("b_m⁽ˡ⁾", "h.{ℓ}.mlp.c_proj.bias") + ",",
        "    " + w("γ₁⁽ˡ⁾", "h.{ℓ}.ln_1.weight") + ",  " + w("β₁⁽ˡ⁾", "h.{ℓ}.ln_1.bias") + ",",
        "    " + w("γ₂⁽ˡ⁾", "h.{ℓ}.ln_2.weight") + ",  " + w("β₂⁽ˡ⁾", "h.{ℓ}.ln_2.bias") + "     ∀ ℓ ∈ L",
        ""
    ]).join("\n")
}

// the heads by hand: the output of the fused projection sliced
const HEADS = gpt2("Gpt2Heads", "GPT-2 small, attention by heads", [
    "  let q⁽ˡ⁾, k⁽ˡ⁾, v⁽ˡ⁾ ∈ ℝ^{B×T×H×d_k},  z⁽ˡ⁾ ∈ ℝ^{B×T×D}     ∀ ℓ ∈ L"
], [
    "c⁽ˡ⁾   ≔ LN(h⁽ˡ⁾; γ₁⁽ˡ⁾, β₁⁽ˡ⁾) W_a⁽ˡ⁾ + b_a⁽ˡ⁾",
    "q⁽ˡ⁾   ≔ reshape(c⁽ˡ⁾[:, :, 1:D])",
    "k⁽ˡ⁾   ≔ reshape(c⁽ˡ⁾[:, :, D+1:2 D])",
    "v⁽ˡ⁾   ≔ reshape(c⁽ˡ⁾[:, :, 2 D+1:3 D])",
    "a⁽ˡ⁾   ≔ Attention(permute(q⁽ˡ⁾; axes = " + P + "); K = permute(k⁽ˡ⁾; axes = " + P + "),  V = permute(v⁽ˡ⁾; axes = " +
        P + "),  mask = M)",
    "z⁽ˡ⁾   ≔ reshape(permute(a⁽ˡ⁾; axes = " + P + "))",
    "r⁽ˡ⁾   ≔ h⁽ˡ⁾ + z⁽ˡ⁾ W_p⁽ˡ⁾ + b_o⁽ˡ⁾"
], "gpt2_heads")

// the fused weight sliced: the weights of MHA, in the layout [out, in] of torch.nn.Linear
const MHA = gpt2("Gpt2Mha", "GPT-2 small, the fused weight split for MHA", [], [
    "W_q⁽ˡ⁾ ≔ (W_a⁽ˡ⁾[:, 1:D])ᵀ",
    "W_k⁽ˡ⁾ ≔ (W_a⁽ˡ⁾[:, D+1:2 D])ᵀ",
    "W_v⁽ˡ⁾ ≔ (W_a⁽ˡ⁾[:, 2 D+1:3 D])ᵀ",
    "b_q⁽ˡ⁾ ≔ b_a⁽ˡ⁾[1:D]",
    "b_k⁽ˡ⁾ ≔ b_a⁽ˡ⁾[D+1:2 D]",
    "b_v⁽ˡ⁾ ≔ b_a⁽ˡ⁾[2 D+1:3 D]",
    "W_o⁽ˡ⁾ ≔ (W_p⁽ˡ⁾)ᵀ",
    "a⁽ˡ⁾   ≔ MHA(LN(h⁽ˡ⁾; γ₁⁽ˡ⁾, β₁⁽ˡ⁾); W_q⁽ˡ⁾, b_q⁽ˡ⁾, W_k⁽ˡ⁾, b_k⁽ˡ⁾, W_v⁽ˡ⁾, b_v⁽ˡ⁾, W_o⁽ˡ⁾, b_o⁽ˡ⁾, mask = M, heads = H)",
    "r⁽ˡ⁾   ≔ h⁽ˡ⁾ + a⁽ˡ⁾"
], "gpt2_mha")

// the logits of a model, read from the .npy of the result
function logits(text) {
    const result = call("moqui.math.MathServices.run#MathModel", { text, outputs: ["logits"] }).results.logits
    return npy(RUNS + result.location)
}

feature("GPT-2 small in LibTorch gives transformers' logits within 1e-3, the heads by hand and MHA within 1e-5", {
    when() {
        login("john.doe")
        const st = call("moqui.math.MathServices.get#ProviderStatus", {})
        if (!st.workerStatus.engines.includes("MmsmLibTorch")) {
            skip("no worker offering MmsmLibTorch at moqui-math@worker-path (podman/moqui-math-worker, docs/Worker.md)")
        }
        place()
        const expected = npy(FIXTURES + "logits.npy")
        const heads = logits(HEADS)
        const mha = logits(MHA)
        return {
            heads: largestDifference(heads, expected),
            mha: largestDifference(mha, expected),
            forms: largestDifference(heads, mha)
        }
    },
    then({ heads, mha, forms }) {
        heads < 1e-3
        mha < 1e-3
        forms < 1e-5
    }
})
