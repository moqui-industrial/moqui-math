/*
 * Signals (Language.md 8.4, M5) in a stored model. Every expected value is by hand; numpy and scipy are in
 * crates/math-engines/tests/signals.rs.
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

// samples of any number, at the times of the run; its spectrum is of those at equal steps
const TONE = `definition SgTone : LinearAlgebra, Analysis
  let N, M be ordered sets
  let t, x ∈ ℝ^N
  let p ∈ ℝ^M

  e ≔ interp(t, x, p)
  f ≔ frequencies(p)
  X ≔ rfft(e; at = p)
  P ≔ psd(e; at = p, window = "boxcar")
  peak ≔ argmax(P)

model sg_tone ≔ SgTone
`
const names = (n) => Array.from({ length: n }, (_, i) => "s" + i)
// cos(2π t) at 8 samples a second: 1, √½, 0, −√½, −1, …
const times = (n) => Array.from({ length: n }, (_, i) => i / 8)
const tone = (n) => times(n).map((t) => Math.cos(2 * Math.PI * t))

feature("a stored model finds the frequency of signals of any length, from its records only", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TONE, persist: true, replace: true })
        const run = (n, t) => call(S + "run#MathModel", { mathModelId: "sg_tone", persist: true,
            inputs: { N: names(n), M: names(n), t: t || times(n), x: tone(n), p: times(n) } })
        const seed = call(S + "read#MathModel", { mathModelId: "sg_tone" }).xmlText
        const eight = run(8)
        ec.entity.makeDataLoader().xmlText(seed).load()
        const stored = JSON.parse(ec.entity.find("moqui.math.MathModelRun")
            .condition("mathModelRunId", eight.mathModelRunId).useCache(false).one().results)
        const norms = ec.entity.find("moqui.math.TransformationOperand").condition("transformationId", "SgTone_P")
            .orderBy("operandIndex").useCache(false).list().map((o) => o.operandTypeEnumId + ":" + (o.operandEnumId || ""))
        return { eight: eight.results, again: run(8).results, sixteen: run(16).results, norms,
            type: ec.entity.find("moqui.math.Tensor").condition("tensorId", stored.X.tensorId).useCache(false).one().dataTypeEnumId,
            uneven: failure(() => call(S + "run#MathModel", { mathModelId: "sg_tone",
                inputs: { N: names(4), M: names(4), t: [0, 1, 2, 4], x: [1, 2, 3, 4], p: [0, 1, 2, 4] } })) }
    },
    then({ eight, again, sixteen, norms, type, uneven }) {
        near(eight.f, [0, 1, 2, 3, 4])
        near(eight.X.real, [0, 4, 0, 0, 0])
        near(eight.X.imaginary, [0, 0, 0, 0, 0])
        // the mean square 1/2 in the one frequency, 1 apart from the next
        near(eight.P, [0, 0.5, 0, 0, 0])
        JSON.stringify(again) == JSON.stringify(eight)
        // two periods: 1/2 apart, so twice the density
        near(sixteen.f, [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4])
        near(sixteen.P, [0, 0, 1, 0, 0, 0, 0, 0, 0])
        eight.peak == 1 + sixteen.peak - 2
        type == "DtComplex128"
        norms.includes("TotEnumValue:WkBoxcar")
        uneven.includes("E026") && uneven.includes("is not at a step of")
    }
})
