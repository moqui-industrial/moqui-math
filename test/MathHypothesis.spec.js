/*
 * Hypothesis tests (Language.md 8.4) through run#MathModel: the samples are inputs of the run, the groups a column of it.
 * The oracle is scipy (test/fixtures/hypothesis/hypothesis.py).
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
const DATA = JSON.parse(ec.resource.getLocationText("component://moqui-math/test/fixtures/hypothesis/hypothesis.json", false))
const FACTORS = JSON.parse(ec.resource.getLocationText("component://moqui-math/test/fixtures/hypothesis/factors.json", false))
const named = (prefix, n) => Array.from({ length: n }, (_, i) => prefix + (i + 1))
const near = (a, b) => Math.abs(a - b) <= 1e-9 * Math.abs(b)

feature("a stored model compares the samples of a run, two apart and three in one column", {
    when() {
        login("john.doe")
        call(S + "load#Math", { persist: true, replace: true, text:
            "definition Compares : LinearAlgebra, Analysis\n  let N, M, K be sets\n  let x ∈ ℝ^N,  y ∈ ℝ^M,  h ∈ ℝ^K,  g ∈ ℤ^K\n" +
            "  t p ≔ t_test(x, y)\n  F q ≔ anova(h; groups = g)\n  T ≔ tukey(h; groups = g)\nmodel compares ≔ Compares\n" })
        const { x, y, z } = DATA
        const h = [...x, ...y, ...z], g = [...x.map(() => 1), ...y.map(() => 2), ...z.map(() => 3)]
        const run = (outputs) => call(S + "run#MathModel", { mathModelId: "compares", outputs,
            inputs: { N: named("n", x.length), M: named("m", y.length), K: named("k", h.length), x, y, h, g } }).results
        return { r: run(["t", "p", "F", "q", "T"]), all: run(undefined), want: DATA.results }
    },
    then({ r, all, want }) {
        near(r.t, want["t_equal_two-sided"][0])
        near(r.p, want["t_equal_two-sided"][1])
        near(r.F, want.anova[0])
        near(r.q, want.anova[1])
        r.T.length == 3
        Math.abs(r.T[1][2] - want.tukey[1][2]) < 1e-6
        Object.keys(all).sort().join() == "F,T,p,q,t"
    }
})

feature("a stored model weighs two factors of a run and gives the intervals of Tukey of its samples", {
    when() {
        login("john.doe")
        call(S + "load#Math", { persist: true, replace: true, text:
            "definition Factors : LinearAlgebra, Analysis\n  let N, K be sets\n  let y ∈ ℝ^N,  a, b ∈ ℤ^N,  h ∈ ℝ^K,  g ∈ ℤ^K\n" +
            "  A B AB R ≔ anova2(y, a, b; type = 3)\n  L U ≔ tukey_interval(h; groups = g, level = 0.9)\nmodel factors ≔ Factors\n" })
        const { y, a, b, tukey } = FACTORS
        const h = tukey.samples.flat(), g = tukey.samples.flatMap((s, k) => s.map(() => k + 1))
        return call(S + "run#MathModel", { mathModelId: "factors", outputs: ["A", "AB", "R", "L", "U"],
            inputs: { N: named("n", y.length), K: named("k", h.length), y, a, b, h, g } }).results
    },
    then(r) {
        const [A, , AB, R] = FACTORS.anova["3"]
        near(r.A[0], A[0])
        near(r.A[1], A[1])
        near(r.A[4], A[4])
        near(r.AB[0], AB[0])
        near(r.R[4], R[4])
        r.R[2] == R[2]
        near(r.L[0][1], FACTORS.tukey.intervals["0.9"][0][0][1])
        near(r.U[3][2], FACTORS.tukey.intervals["0.9"][1][3][2])
    }
})
