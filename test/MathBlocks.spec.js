/*
 * Blocks ∀ over a set whose members come with the run (Language.md 8.7): the records hold the block once, and one
 * stored model runs at any depth.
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
const RESIDUAL = "component://moqui-math/test/fixtures/blocks/residual.math"
const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}
// layer k has the weights [k 1; 0 1] and the step 1/2
const inputs = (n, L) => ({
    x: [1, -0.5], L: L || Array.from({ length: n }, (_, k) => k),
    "W⁽ˡ⁾": Array.from({ length: n }, (_, k) => [[k, 1], [0, 1]]), "s⁽ˡ⁾": Array.from({ length: n }, () => 0.5)
})
// by hand: h ← h + (k h₀ + h₁, h₁) / 2 from (2, -1)
const expected = (n) => {
    let h = [2, -1]
    for (let k = 0; k < n; k++) h = [h[0] + 0.5 * (k * h[0] + h[1]), h[1] + 0.5 * h[1]]
    return h
}
const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i])

feature("one stored model runs at any depth, also at once, and reads back as it was written", {
    when() {
        login("john.doe")
        const loaded = call(S + "load#Math", { location: RESIDUAL, persist: true, replace: true })
        const again = call(S + "load#Math", { location: RESIDUAL, persist: true, replace: true })
        const stored = call(S + "read#MathModel", { mathModelId: "residual_two" }).canonical
        const run = (mathModelId, given) => call(S + "run#MathModel", { mathModelId, inputs: given, outputs: ["h⁽ᴸ⁾"] })
        const one = run("residual", inputs(1)), deep = run("residual", inputs(17))
        const { L, ...data } = inputs(2)
        const ofModel = run("residual_two", data)
        const start = (n) => ec.service.async().name(S + "run#MathModel")
            .parameters({ mathModelId: "residual", inputs: inputs(n), outputs: ["h⁽ᴸ⁾"] }).callFuture()
        const futures = [3, 40, 5, 12].map(start)
        const atOnce = futures.map((f) => f.get().results["h⁽ᴸ⁾"])
        const hash = (r) => JSON.parse(ec.entity.find("moqui.math.MathModelRun")
            .condition("mathModelRunId", r.mathModelRunId).useCache(false).one().parameters).modelHash
        return { loaded: loaded.canonical, again: again.canonical, stored, one, deep, ofModel, atOnce,
            hashes: [hash(one), hash(deep)] }
    },
    then({ loaded, again, stored, one, deep, ofModel, atOnce, hashes }) {
        again == loaded
        stored.includes("TtForAll")
        stored.includes("Residual_h_next")
        same(one.results["h⁽ᴸ⁾"], expected(1))
        same(deep.results["h⁽ᴸ⁾"], expected(17))
        same(ofModel.results["h⁽ᴸ⁾"], expected(2))
        same(atOnce[0], expected(3))
        same(atOnce[1], expected(40))
        same(atOnce[2], expected(5))
        same(atOnce[3], expected(12))
        hashes[0] == hashes[1]
    }
})

feature("the symbols of a run are those of the members written in the definition, and an error has the block's place", {
    when() {
        login("john.doe")
        const all = call(S + "run#MathModel", { location: RESIDUAL, modelName: "residual", inputs: inputs(2) }).results
        const told = (given) => failure(() => call(S + "run#MathModel", { location: RESIDUAL, modelName: "residual", inputs: given }))
        const { "W⁽ˡ⁾": W, ...noWeights } = inputs(2)
        return { names: Object.keys(all).sort().join(" "), order: told(inputs(2, [1, 0])), zero: call(S + "run#MathModel", { location: RESIDUAL, modelName: "residual", inputs: inputs(0) }).results,
            data: told(Object.assign(inputs(2), { "s⁽ˡ⁾": [1] })), missing: told(noWeights) }
    },
    then({ names, order, zero, data, missing }) {
        names == ["a⁽⁰⁾", "a⁽¹⁾", "h⁽⁰⁾", "h⁽¹⁾", "h⁽²⁾", "h⁽ᴸ⁾", "y"].sort().join(" ")
        order.includes("E007: L: the members of a block ∀ are whole numbers that increase, not 1, 0")
        // no member: no layer, h⁽ᴸ⁾ is the start 2 x = (2, −1) (Language.md 8.18)
        zero["h⁽ᴸ⁾"].join(",") == "2,-1"
        Number(zero.y) == 1
        data.includes("E003")
        data.includes("s⁽ˡ⁾")
        // line 6 of the file declares the family
        missing.includes("residual.math:6:")
        missing.includes("W⁽⁰⁾")
    }
})

// the weights of all the layers are one result of another model
const WEIGHTS = `definition LayerWeights : LinearAlgebra, Analysis
  let L, D be ordered sets
  let B ∈ ℝ^{L×D×D}
  W ≔ B + B

model layer_weights ≔ LayerWeights
`

feature("a family takes its data from another model", {
    when() {
        login("john.doe")
        call(S + "load#Math", { location: RESIDUAL, persist: true, replace: true })
        call(S + "load#Math", { text: WEIGHTS, persist: true, replace: true })
        ec.entity.find("moqui.math.MathModelConnection").condition("mathModelId", "residual").deleteAll()
        ec.entity.makeValue("moqui.math.MathModelConnection").setAll({ mathModelId: "residual", inputSymbol: "W⁽ˡ⁾",
            sourceModelId: "layer_weights", sourceSymbol: "W" }).create()
        const run = (n) => {
            const { "W⁽ˡ⁾": W, ...own } = inputs(n)
            const B = W.map((m) => m.map((r) => r.map((v) => v / 2)))
            return call(S + "run#ConnectedMathModels", { mathModelId: "residual", outputs: ["h⁽ᴸ⁾"], inputs: {
                residual: own, layer_weights: { L: own.L, D: ["a", "b"], B } } }).results["h⁽ᴸ⁾"]
        }
        return { two: run(2), six: run(6) }
    },
    then({ two, six }) {
        same(two, expected(2))
        same(six, expected(6))
    }
})
