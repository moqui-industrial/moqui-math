/*
 * Phase 3, T7.2 (Language.md 8.6): the data files of `where in "dir" verified by "manifest"`, read by the server at
 * the run for what the inputs do not give, checked by sha256 against the manifest and the record's arrayChecksum
 * (E020, recorded in the MathModelRun) and by element type against the object's kind (E021). A tensor of a
 * .safetensors file is loaded by its name, the file checked as a whole (2e (4)).
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const FIXTURES = "component://moqui-math/test/fixtures/groovy-math/transformer_block/"
const DIR = "test-contents/"
const DATA = "file:" + ec.factory.getRuntimePath() + "/math/data/" + DIR

// a fixture under data-root, as `name`
function place(fixture, name) {
    const source = ec.resource.getLocationReference(FIXTURES + fixture)
    const stream = source.openStream()
    try {
        ec.resource.getLocationReference(DATA + name).putStream(stream)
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

function model(name, kind, file) {
    return [
        "definition ContentAlgebra" + name + " : LinearAlgebra, Inference",
        "  let u ∈ ℝ^{1×64},  A ∈ " + kind + "^{64×64}",
        "  C ≔ u A",
        "model content_" + name + " ≔ ContentAlgebra" + name,
        "  where in \"" + DIR + "\" verified by \"config.json\":",
        "    A ← \"" + file + "\"",
        ""
    ].join("\n")
}

// a row that tells the rows of A apart
const U = [Array.from({ length: 64 }, (_, i) => (i + 1) / 64)]

function run(text, extra) {
    const parameters = Object.assign({ text, outputs: ["C"] }, extra || {})
    parameters.inputs = Object.assign({ u: U }, parameters.inputs || {})
    return call("moqui.math.MathServices.run#MathModel", parameters)
}

// a result inline or in a file: the same values
function same(a, b) {
    return a.sha256 ? a.sha256 == b.sha256 : JSON.stringify(a) == JSON.stringify(b)
}

const Q_SHA = "sha256:" + JSON.parse(ec.resource.getLocationReference(FIXTURES + "config.json").getText()).checksums["q_w.npy"]

feature("a model's file is read and checked at the run, its arrayChecksum written the first time", {
    when() {
        login("john.doe")
        place("config.json", "config.json")
        place("q_w.npy", "q_w.npy")
        const fromFile = run(model("p", "ℝ", "q_w.npy"), { persist: true, replace: true })
        const given = run(model("p", "ℝ", "q_w.npy"), { inputs: { A: { location: DIR + "q_w.npy" } } })
        const content = ec.entity.find("moqui.math.MatrixContent").condition("matrixContentId", "content_p_A").useCache(false).one()
        return { fromFile, given, checksum: content ? content.arrayChecksum : null }
    },
    then({ fromFile, given, checksum }) {
        same(fromFile.results.C, given.results.C)
        checksum == Q_SHA
    }
})

feature("a file whose sha256 is not its manifest's, or not in it, is E020 and the run records it; the inputs win", {
    when() {
        login("john.doe")
        place("config.json", "config.json")
        place("k_w.npy", "q_w.npy")
        place("k_w.npy", "other.npy")
        const tampered = failure(() => run(model("p", "ℝ", "q_w.npy"), { persist: true, replace: true }))
        const recorded = ec.entity.find("moqui.math.MathModelRun").condition("mathModelId", "content_p")
            .orderBy("-startTime").useCache(false).list()[0]
        const missing = failure(() => run(model("m", "ℝ", "other.npy")))
        const given = run(model("p", "ℝ", "q_w.npy"), { inputs: { A: { location: DIR + "other.npy" } } })
        place("q_w.npy", "q_w.npy")
        return { tampered, errors: recorded.errors, missing, given }
    },
    then({ tampered, errors, missing, given }) {
        tampered.includes("E020")
        tampered.includes("q_w.npy has sha256")
        tampered.includes("its manifest " + DIR + "config.json says")
        errors.includes("E020")
        missing.includes("E020")
        missing.includes("other.npy is not in its manifest")
        given.results.C != null
    }
})

feature("a float file for an object of ℤ is E021", {
    when() {
        login("john.doe")
        place("config.json", "config.json")
        place("q_w.npy", "q_w.npy")
        return { wrong: failure(() => run(model("z", "ℤ", "q_w.npy"))) }
    },
    then({ wrong }) {
        wrong.includes("E021")
        wrong.includes("q_w.npy holds float32")
    }
})

// ---- a .safetensors file (groovy-math fixture: float32, float16 and bfloat16 tensors and their float64 values) ----

const SAFE = "component://moqui-math/test/fixtures/groovy-math/safetensors/"

// the float64 values of a little-endian .npy of <f8, flat
function float64s(location) {
    const stream = ec.resource.getLocationReference(location).openStream()
    let b
    try {
        b = stream.readAllBytes()
    } finally {
        stream.close()
    }
    const view = new DataView(b.buffer, b.byteOffset, b.byteLength)
    const start = 10 + view.getUint16(8, true)
    return Array.from({ length: (b.length - start) / 8 }, (_, i) => view.getFloat64(start + 8 * i, true))
}

function safeModel(name) {
    return [
        "definition SafeWeights : LinearAlgebra, Inference",
        "  let W ∈ ℝ^{3×4},  H ∈ ℝ^{2×5},  g ∈ ℝ^6",
        "  Y ≔ W + W",
        "  Z ≔ H + H",
        "  z ≔ g + g",
        "model safe_weights ≔ SafeWeights",
        "  where in \"" + DIR + "safe/\" verified by \"config.json\":",
        "    W ← \"fixture.safetensors\"[\"" + name + "\"],  H ← \"fixture.safetensors\"[\"block.weight_f16\"],",
        "    g ← \"fixture.safetensors\"[\"block.weight_bf16\"]",
        ""
    ].join("\n")
}

function largest(got, expected) {
    const a = [got].flat(Infinity)
    if (a.length != expected.length) return Infinity
    return a.reduce((worst, x, i) => Math.max(worst, Math.abs(x - 2 * expected[i])), 0)
}

feature("tensors of float32, float16 and bfloat16 are read from a .safetensors file by name; a missing name is E020", {
    when() {
        login("john.doe")
        for (const file of ["config.json", "fixture.safetensors"]) {
            const stream = ec.resource.getLocationReference(SAFE + file).openStream()
            try {
                ec.resource.getLocationReference(DATA + "safe/" + file).putStream(stream)
            } finally {
                stream.close()
            }
        }
        const results = call("moqui.math.MathServices.run#MathModel", {
            text: safeModel("block.weight_f32"), outputs: ["Y", "Z", "z"]
        }).results
        const missing = failure(() => call("moqui.math.MathServices.run#MathModel", {
            text: safeModel("block.weight_f64"), outputs: ["Y"]
        }))
        return {
            f32: largest(results.Y, float64s(SAFE + "expected_weight_f32.npy")),
            f16: largest(results.Z, float64s(SAFE + "expected_weight_f16.npy")),
            bf16: largest(results.z, float64s(SAFE + "expected_weight_bf16.npy")),
            missing
        }
    },
    then({ f32, f16, bf16, missing }) {
        f32 == 0
        f16 == 0
        bf16 == 0
        missing.includes("E020")
        missing.includes("fixture.safetensors has no tensor block.weight_f64")
    }
})
