/*
 * Sparse systems and linear algebra (Language.md 8.4, 8.10, M7) in a stored model. Every expected value is by hand; numpy
 * and scipy are in crates/math-engines/tests/linear_algebra.rs.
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
const near = (a, b) => a.length === b.length && a.every((x, i) => Math.abs(x - b[i]) <= 1e-12)
const near2 = (a, b) => a.length === b.length && a.every((row, i) => near(row, b[i]))

const GRID = `definition SpGrid : LinearAlgebra, Analysis
  let V be a set
  let E ⊆ V × V
  let K ∈ ℝ^E,  b ∈ ℝ^V
  x ≔ K \\ b

model sp_grid ≔ SpGrid
  where V = {a, b, c}, E = {(a,a), (a,b), (b,a), (b,b), (b,c), (c,b), (c,c)}, K = (2, -1, -1, 2, -1, -1, 2), b = (0, 0, 4)
`

feature("a stored sparse system is solved from its records, and again from its seed", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: GRID, persist: true, replace: true })
        const run = (inputs) => call(S + "run#MathModel", { mathModelId: "sp_grid", persist: true, inputs: inputs || {} })
        const first = run()
        ec.entity.makeDataLoader().xmlText(call(S + "read#MathModel", { mathModelId: "sp_grid" }).xmlText).load()
        const again = run()
        const diagonal = (n, value) => ({ V: Array.from({ length: n }, (_, i) => "v" + i),
            E: Array.from({ length: n }, (_, i) => ["v" + i, "v" + i]),
            K: Array.from({ length: n }, (_, i) => value(i)), b: Array.from({ length: n }, () => 1) })
        const messages = (r) => String(ec.entity.find("moqui.math.MathModelRun")
            .condition("mathModelRunId", r.mathModelRunId).useCache(false).one().messages)
        const ill = run(diagonal(2, (i) => i ? 1e-12 : 1))
        return { first: first.results, again: again.results, larger: run(diagonal(60, (i) => i + 1)).results,
            operands: ec.entity.find("moqui.math.TransformationOperand").condition("transformationId", "SpGrid_x")
                .orderBy("operandIndex").useCache(false).list().map((o) => o.operandTypeEnumId + ":" + o.operandTensorId),
            well: messages(first), ill: messages(ill),
            singular: failure(() => run(diagonal(2, (i) => i))),
            twice: failure(() => run({ V: ["u"], E: [["u", "u"], ["u", "u"]], K: [1, 1], b: [1] })) }
    },
    then({ first, again, larger, operands, well, ill, singular, twice }) {
        near(first.x, [1, 2, 3])
        JSON.stringify(again) == JSON.stringify(first)
        larger.x.length == 60 && near(larger.x, Array.from({ length: 60 }, (_, i) => 1 / (i + 1)))
        operands.join(",") == "TotLeftTensor:SpGrid_K,TotRightTensor:SpGrid_b,TotIndex:SpGrid_E"
        !well.includes("ill-conditioned")
        ill.includes("ill-conditioned systems: SpGrid_x has the condition 1e12")
        singular.includes("E023")
        twice.includes("E006")
    }
})

const MATRIX = `definition SpMatrix : LinearAlgebra, Analysis
  let A, S ∈ ℝ^{2×2}
  λ ≔ eigvals(A)
  W ≔ eigvecs(A)
  k ≔ rank(S)
  c ≔ cond(A)
  L D ≔ ldlp(S)
  Q R P ≔ qrp(S)

model sp_matrix ≔ SpMatrix
`

feature("rank, condition, eigenvalues and decompositions with exchanges, stored as records", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: MATRIX, persist: true, replace: true })
        // a quarter turn, twice as long; a singular symmetric matrix
        const r = call(S + "run#MathModel", { mathModelId: "sp_matrix", persist: true,
            inputs: { A: [[0, -2], [2, 0]], S: [[0, 0], [0, 5]] } })
        const stored = JSON.parse(ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId)
            .useCache(false).one().results)
        return { r: r.results, decomposition: ec.entity.find("moqui.math.MatrixDecomposition")
                .condition("transformationId", "SpMatrix_Q_R_P").useCache(false).one().getMap(),
            type: ec.entity.find("moqui.math.Tensor").condition("tensorId", stored["λ"].tensorId).useCache(false).one().dataTypeEnumId }
    },
    then({ r, decomposition, type }) {
        near(r["λ"].real, [0, 0])
        near(r["λ"].imaginary, [-2, 2])
        // each column of norm 1: the moduli of its elements are √½
        r.W.real.every((row, i) => row.every((x, j) => Math.abs(Math.hypot(x, r.W.imaginary[i][j]) - Math.SQRT1_2) < 1e-12))
        r.k == 1
        Math.abs(r.c - 1) < 1e-12
        // S = L D Lᵀ and S = Q R P: the second column goes first
        near2(r.P, [[0, 1], [1, 0]])
        Math.abs(Math.abs(r.R[0][0]) - 5) < 1e-12 && r.R[1][0] == 0
        Math.abs(r.D[0][0] * r.D[1][1]) < 1e-12 && Math.abs(Math.abs(r.D[0][0] + r.D[1][1]) - 5) < 1e-12
        decomposition.diagMatrixId == "SpMatrix_R" && decomposition.rightMatrixId == "SpMatrix_P"
        type == "DtComplex128"
    }
})
