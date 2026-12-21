/*
 * Filters (Language.md 8.4) through run#MathModel: the signal is an input of the run, the filter a matrix that it gives.
 * The oracle is scipy (test/fixtures/filters/filters.py).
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
const DATA = JSON.parse(ec.resource.getLocationText("component://moqui-math/test/fixtures/filters/filters.json", false))
const CASE = DATA.iir.find((c) => c.family == "butter" && c.order == 4 && c.kind == "bandpass" && c.edges[0] == 7)
const apart = (a, b) => a.length == b.length ? Math.max(...a.map((v, i) => Math.abs(v - b[i]))) : Infinity

feature("the signal of a run goes through a filter, and another model uses the filter that the run gave", {
    when() {
        login("john.doe")
        call(S + "load#Math", { persist: true, replace: true, text:
            "definition Cleans : LinearAlgebra, Analysis\n  let x ∈ ℝ^120,  f ∈ ℝ^11\n  s ≔ butter(4, 7, 21; rate = 200)\n" +
            "  y ≔ filtfilt(s, x)\n  G ≔ |freqz(s, f; rate = 200)|\nmodel cleans ≔ Cleans\n" +
            "definition Applies : LinearAlgebra, Analysis\n  let c ∈ ℝ^{4×6},  x ∈ ℝ^120\n  z ≔ filter(c, x)\nmodel applies ≔ Applies\n" })
        const run = (mathModelId, inputs) => call(S + "run#MathModel", { mathModelId, inputs }).results
        const first = run("cleans", { x: DATA.x, f: DATA.at })
        return { first, second: run("applies", { c: first.s, x: DATA.x }) }
    },
    then({ first, second }) {
        first.s.length == 4
        first.s[0].length == 6
        apart(first.y, CASE.twice) < 1e-9
        apart(first.G, CASE.response.map(([re, im]) => Math.hypot(re, im))) < 1e-9
        apart(second.z, CASE.once) < 1e-9
    }
})
