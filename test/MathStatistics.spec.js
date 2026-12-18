/*
 * Statistics of observations (Language.md 8.4, M4), in a stored model without `solved by`: its engine is faer. Every
 * expected value is by hand; numpy and scipy are in crates/math-engines/tests/statistics.rs.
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
const near = (a, b) => [a].flat(3).every((x, i) => Math.abs(x - [b].flat(3)[i]) <= 1e-12 * Math.max(1, Math.abs(x)))
    && [a].flat(3).length === [b].flat(3).length

// the observations and the variables come with the run
const SURVEY = `definition Survey : LinearAlgebra, Analysis
  let N, P be ordered sets
  let X ∈ ℝ^{N×P}
  let w ∈ ℝ^N

  x̄ ≔ mean(X; weights = w, dim = 1)
  C ≔ cov(X; weights = w)
  R ≔ corr(X; weights = w)
  Q ≔ quantile(X; q = 0.25, dim = 1, method = "hazen", weights = w)
  H ≔ histogram(X; edges = (0, 2, 4, 8))
  Λ V ≔ eigh(C)

model survey ≔ Survey
`
const four = { N: ["a", "b", "c", "d"], P: ["p", "q"], X: [[1, 2], [2, 4], [3, 6], [4, 8]], w: [1, 1, 1, 1] }

feature("one stored model gives the statistics of tables of any size, from its records only", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: SURVEY, persist: true, replace: true })
        const run = (inputs) => call(S + "run#MathModel", { mathModelId: "survey", inputs })
        const seed = call(S + "read#MathModel", { mathModelId: "survey" }).xmlText
        const text = run(four)
        ec.entity.makeDataLoader().xmlText(seed).load()
        // the second row counts for nothing, the third twice
        const weighted = run({ ...four, w: [1, 0, 2, 1] })
        const wide = run({ N: ["a", "b"], P: ["p", "q", "r"], X: [[1, 0, 5], [3, 0, 1]], w: [1, 1] })
        return { engine: text.engine, text: text.results, again: run(four).results, weighted: weighted.results, wide: wide.results }
    },
    then({ engine, text, again, weighted, wide }) {
        engine == "MmsmFaer"
        near(text["x̄"], [2.5, 5])
        near(text.C, [[5 / 3, 10 / 3], [10 / 3, 20 / 3]])
        near(text.R, [[1, 1], [1, 1]])
        // position 4 · 0.25 − 0.5
        near(text.Q, [1.5, 3])
        // 1 | 2 2 3 | 4 4 6 8
        near(text.H, [1, 3, 4])
        near(text["Λ"], [[0, 0], [0, 25 / 3]])
        JSON.stringify(again) == JSON.stringify(text)
        // 1, 3, 3, 4: squares 49/16 + 2/16 + 25/16 over 3
        near(weighted["x̄"], [2.75, 5.5])
        near(weighted.C, [[19 / 12, 19 / 6], [19 / 6, 19 / 3]])
        near(wide.C, [[2, 0, -4], [0, 0, 0], [-4, 0, 8]])
        // a constant has no correlation
        near(wide.R[0][2], -1)
        Number.isNaN(wide.R[0][1])
        Number.isNaN(wide.R[1][1])
    }
})

feature("a value that is missing is never passed over in silence", {
    when() {
        login("john.doe")
        const text = `definition Gaps : LinearAlgebra, Analysis
  let x ∈ ℝ^4
  plain ≔ mean(x)
  kept ≔ mean(x; weights = 𝟙(¬isnan(x)))
  spread ≔ var(x; weights = 𝟙(¬isnan(x)))
  middle ≔ median(x; weights = 𝟙(¬isnan(x)))
model gaps ≔ Gaps
`
        const counted = text.replace("  plain ≔ mean(x)\n", "  counts ≔ histogram(x; edges = (0, 9))\n")
        const inputs = { x: [1, NaN, 2, 6] }
        return { gaps: call(S + "run#MathModel", { text, inputs }).results,
            refused: failure(() => call(S + "run#MathModel", { text: counted, inputs })) }
    },
    then({ gaps, refused }) {
        Number.isNaN(gaps.plain)
        near(gaps.kept, 3)
        near(gaps.spread, 7)
        near(gaps.middle, 2)
        refused.includes("E014")
        refused.includes("the element 2 is not a number")
    }
})

const TESTS = "component://moqui-math/test/fixtures/statistics/tests.math"

feature("a bootstrap is played again from its records and its seed, and the run says what drew the numbers", {
    when() {
        login("john.doe")
        call(S + "load#Math", { location: TESTS, persist: true, replace: true })
        const x = [5.1, 4.9, 6.2, 5.8, 6, 5.5, 5.3, 6.7]
        const run = (seed) => call(S + "run#MathModel", { mathModelId: "bootstrap_median", inputs: { x, seed }, outputs: ["M", "low", "high"] })
        const first = run(2026)
        ec.entity.makeDataLoader().xmlText(call(S + "read#MathModel", { mathModelId: "bootstrap_median" }).xmlText).load()
        const again = run(2026), other = run(2027)
        const welch = call(S + "run#MathModel", { mathModelId: "welch_test", inputs: { x, y: [4.1, 5, 4.4, 4.8, 3.9, 4.6] } }).results
        return { first: first.results, again: again.results, other: other.results, welch,
            messages: ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", first.mathModelRunId).useCache(false).one().messages }
    },
    then({ first, again, other, welch, messages }) {
        // numpy on ChaCha20 written apart, scipy: crates/math-engines/tests/probability.rs
        near([first.low, first.high], [5.1, 6.2])
        JSON.stringify(again) == JSON.stringify(first)
        JSON.stringify(other.M) != JSON.stringify(first.M)
        near([welch.t, welch["ν"], welch.p], [4.469054490247127, 11.965258360944983, 0.0007723428727106803])
        messages.includes("ChaCha20 (rand_chacha 0.9), draws of rand_distr 0.5")
        messages.includes("seed 2026 stream 0")
    }
})
