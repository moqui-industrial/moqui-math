/*
 * Complex numbers (Language.md 8.4, M5) through the services: the values of a caller, the records, the files and the
 * models that read one another. Every expected value is by hand; numpy is in crates/math-engines/tests/complex.rs.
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
const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}
const load = (text) => call(S + "load#Math", { text, persist: true, replace: true })
const run = (mathModelId, extra) => call(S + "run#MathModel", Object.assign({ mathModelId }, extra || {}))
const same = (a, b) => JSON.stringify(a) == JSON.stringify(b)
const elements = (tensorId) => ec.entity.find("moqui.math.TensorElement").condition("tensorId", tensorId)
    .orderBy("linearIndex").useCache(false).list().map((e) => [Number(e.realValue), Number(e.imaginaryValue || 0)])

// A is its own adjoint: zᴴ A z is a real number, kept in the type of its operands
const FORM = `definition CxForm : LinearAlgebra, Analysis
  let A = [  1  ⅈ
            −ⅈ  2 ]
  let z ∈ ℂ^2
  y ≔ A z
  energy ≔ zᴴ y
  size ≔ |z|
  unit ≔ ⅈ²

model cx_form ≔ CxForm
  where z = (1 + 2 ⅈ, 3 − ⅈ)
`
const Y = { real: [2, 8], imaginary: [5, -3] }

feature("a stored model keeps both parts, from its text, its seed and its results", {
    when() {
        login("john.doe")
        load(FORM)
        const seed = call(S + "read#MathModel", { mathModelId: "cx_form" }).xmlText
        const first = run("cx_form", { persist: true })
        ec.entity.makeDataLoader().xmlText(seed).load()
        const stored = JSON.parse(ec.entity.find("moqui.math.MathModelRun")
            .condition("mathModelRunId", first.mathModelRunId).useCache(false).one().results)
        const record = ec.entity.find("moqui.math.Tensor").condition("tensorId", stored.y.tensorId).useCache(false).one()
        // the Transformation alone, its result written in the model's own record
        const alone = call(S + "run#Transformation", { transformationId: "CxForm_y", persist: true,
            inputs: { z: { real: [0, 1], imaginary: [1, 0] } } })
        return { engine: first.engine, first: first.results, again: run("cx_form").results, type: record.dataTypeEnumId,
            kept: elements(stored.y.tensorId), matrix: elements("CxForm_A"), alone: alone.results, written: elements("CxForm_y") }
    },
    then({ engine, first, again, type, kept, matrix, alone, written }) {
        engine == "MmsmFaer"
        same(first.y, Y)
        same(first.energy, { real: 39, imaginary: 0 })
        same(first.size, [Math.sqrt(5), Math.sqrt(10)])
        same(first.unit, { real: -1, imaginary: 0 })
        same(again, first)
        type == "DtComplex128"
        same(kept, [[2, 5], [8, -3]])
        same(matrix, [[1, 0], [0, 1], [0, -1], [2, 0]])
        // A (ⅈ, 1) = (2 ⅈ, 3)
        same(alone.y, { real: [0, 3], imaginary: [2, 0] })
        same(written, [[0, 2], [3, 0]])
    }
})

feature("the values of a caller, by their parts or in a file, and what does not fit", {
    when() {
        login("john.doe")
        load(FORM)
        const given = (z) => ({ inputs: { z } })
        const parts = run("cx_form", given({ real: [0, 1], imaginary: [1, 0] })).results.y
        const real = run("cx_form", given([1, 1])).results.y
        // 2 numbers of 16 bytes are beyond a limit that 2 real ones would be within
        const file = withConf("moqui-math@inline-result-bytes", "16", () => run("cx_form", { persist: true }))
        const bytes = ec.resource.getLocationReference("runtime://math/runs/" + file.results.y.location).openStream()
        try {
            ec.resource.getLocationReference("runtime://math/data/cx-y.npy").putStream(bytes)
        } finally {
            bytes.close()
        }
        // the file of y as the z of another run
        const back = run("cx_form", given({ location: "cx-y.npy" })).results.y
        const wrong = {
            shapes: failure(() => run("cx_form", given({ real: [0, 1], imaginary: [1] }))),
            real: failure(() => call(S + "run#MathModel", { inputs: { x: { real: [1, 2], imaginary: [0, 0] } },
                text: "definition CxReal : LinearAlgebra, Analysis\n  let x ∈ ℝ^2\n  y ≔ 2 x\n\nmodel cx_real ≔ CxReal\n" })),
            engine: failure(() => call(S + "run#MathModel", { inputs: { c: { real: 1, imaginary: 1 } },
                text: "definition CxLeast : Nlp, Optimisation\n  let c ∈ ℂ\n\n  min_{x ∈ ℝ}  (x − 1)² + |c|\n\nmodel cx_least ≔ CxLeast solved by QuasiNewton\n" })),
            chart: failure(() => run("cx_form", { outputs: ["chart:y"] })),
            order: failure(() => call(S + "run#MathModel", { inputs: {},
                text: "definition CxOrder : LinearAlgebra, Analysis\n  let z ∈ ℂ^2\n  y ≔ z < 1\n\nmodel cx_order ≔ CxOrder\n  where z = (ⅈ, 1)\n" }))
        }
        return { parts, real, file: file.results, back, wrong }
    },
    then({ parts, real, file, back, wrong }) {
        same(parts, { real: [0, 3], imaginary: [2, 0] })
        same(real, { real: [1, 2], imaginary: [1, -1] })
        file.y.dtype == "complex128"
        same(file.size, [Math.sqrt(5), Math.sqrt(10)])
        // A (2 + 5 ⅈ, 8 − 3 ⅈ) = (5 + 13 ⅈ, 21 − 8 ⅈ)
        same(back, { real: [5, 21], imaginary: [13, -8] })
        wrong.shapes.includes("the real and the imaginary parts have different shapes")
        wrong.real.includes("E021: x is given complex numbers, and it is of real ones")
        wrong.engine.includes("E013") && wrong.engine.includes("computes with real numbers")
        wrong.chart.includes("its values are complex, and a chart draws real numbers")
        wrong.order.includes("M035")
    }
})

feature("a model reads the complex result of another, never in place of real numbers", {
    when() {
        login("john.doe")
        load(FORM)
        load("definition CxNext : LinearAlgebra, Analysis\n  let w ∈ ℂ^2\n  r ≔ real(w)\n\nmodel cx_next ≔ CxNext\n")
        load("definition CxPlain : LinearAlgebra, Analysis\n  let w ∈ ℝ^2\n  r ≔ 2 w\n\nmodel cx_plain ≔ CxPlain\n")
        for (const mathModelId of ["cx_next", "cx_plain"]) {
            ec.entity.find("moqui.math.MathModelConnection").condition("mathModelId", mathModelId).deleteAll()
            ec.entity.makeValue("moqui.math.MathModelConnection")
                .setAll({ mathModelId, inputSymbol: "w", sourceModelId: "cx_form", sourceSymbol: "y" }).create()
        }
        const connected = (mathModelId) => call(S + "run#ConnectedMathModels", { mathModelId, inputs: {}, outputs: [] })
        return { read: connected("cx_next").results.r, refused: failure(() => connected("cx_plain")) }
    },
    then({ read, refused }) {
        same(read, [2, 8])
        refused.includes("a DtComplex128 does not fit in a DtFloat64")
    }
})

// e^A, a system and an inverse of complex numbers (Language.md 8.4), every value by hand: a quarter turn, e^{ⅈπ} = −1,
// the z of CxForm from its y, and the inverse of A, whose determinant is 1
const SOLVED = `definition CxSolved : LinearAlgebra, Analysis
  let A = [  1  ⅈ
            −ⅈ  2 ]
  let J = [ 0  −1
            1   0 ]
  let D = [ (ⅈ π)  0
              0     1 ]
  let y ∈ ℂ^2
  turn ≔ e^{π/2 · J}
  phase ≔ expm(D)
  z ≔ A \\ y
  inverse ≔ A⁻¹

model cx_solved ≔ CxSolved
  where y = (2 + 5 ⅈ, 8 − 3 ⅈ)
`

feature("e^A, a system and an inverse of complex numbers are those written by hand", {
    when() {
        login("john.doe")
        load(SOLVED)
        const r = run("cx_solved", { outputs: ["turn", "phase", "z", "inverse"] })
        return { engine: r.engine, out: r.results, elementwise: failure(() => call(S + "load#Math", { text:
            SOLVED.replace("turn ≔ e^{π/2 · J}", "turn ≔ expm((1, 2))"), persist: false })) }
    },
    then({ engine, out, elementwise }) {
        engine == "MmsmFaer"
        const near = (got, want) => [got].flat(Infinity).every((v, i) => Math.abs(v - [want].flat(Infinity)[i]) < 1e-14)
        near(out.turn, [[0, -1], [1, 0]])
        near(out.phase.real, [[-1, 0], [0, Math.E]])
        near(out.phase.imaginary, [[0, 0], [0, 0]])
        near(out.z.real, [1, 3])
        near(out.z.imaginary, [2, -1])
        near(out.inverse.real, [[2, 0], [0, 1]])
        near(out.inverse.imaginary, [[0, -1], [1, 0]])
        // a vector is no matrix: the exponential of a matrix is of a square one
        elementwise.includes("M004") || elementwise.includes("`expm` takes a matrix")
    }
})

// The factors of a complex matrix (Language.md 8.4, Of a complex matrix), by hand: H = L Lᴴ with L = [2 0; −ⅈ 1], its
// eigenvalues 3 ∓ √5 (trace 6, determinant 4), real as Λ's record, its rank 2 and its condition (3 + √5)/(3 − √5)
const FACTORS = `definition CxFactors : LinearAlgebra, Analysis
  let H = [   4     (2 ⅈ)
           (−2 ⅈ)     2   ]
  L ≔ chol(H)
  Λ V ≔ eigh(H)
  r ≔ rank(H)
  c ≔ cond(H)
  back ≔ V Λ Vᴴ

model cx_factors ≔ CxFactors
`

feature("the factors of a complex matrix are those written by hand", {
    when() {
        login("john.doe")
        load(FACTORS)
        return run("cx_factors", { outputs: ["L", "Λ", "r", "c", "back"] }).results
    },
    then(out) {
        const near = (got, want) => [got].flat(Infinity).every((v, i) => Math.abs(v - [want].flat(Infinity)[i]) < 1e-14)
        near(out.L.real, [[2, 0], [0, 1]])
        near(out.L.imaginary, [[0, 0], [-1, 0]])
        near(out["Λ"], [[3 - Math.sqrt(5), 0], [0, 3 + Math.sqrt(5)]])
        out.r == 2
        Math.abs(out.c - (3 + Math.sqrt(5)) / (3 - Math.sqrt(5))) < 1e-13
        near(out.back.real, [[4, 0], [0, 2]])
        near(out.back.imaginary, [[0, 2], [-2, 0]])
    }
})
