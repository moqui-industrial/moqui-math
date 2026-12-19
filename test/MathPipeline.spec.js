/*
 * From samples at unequal times to a diagnosis: resampling, spectrum, features, principal components, regression
 * (Language.md 11.7). Every value between is compared with test/fixtures/pipeline/vibration.py, which is numpy alone.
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
const HOME = "component://moqui-math/test/fixtures/pipeline/vibration"
const MODELS = ["uniform", "spectrum", "features", "components", "severity"]
// reader.input: source, where both have the same symbol
const LINKS = [["spectrum", "u", "uniform"], ["features", "f", "spectrum"], ["features", "P", "spectrum"],
    ["components", "F", "features"], ["severity", "q", "components"]]
const CASES = JSON.parse(ec.resource.getLocationText(HOME + ".json", false)).cases

const links = (prefix) => LINKS.map(([reader, inputSymbol, source]) =>
    ({ mathModelId: prefix + reader, inputSymbol, sourceModelId: prefix + source, sourceSymbol: inputSymbol }))
const loadText = () => {
    call(S + "load#Math", { location: HOME + ".math", persist: true, replace: true })
    for (const link of links("vibration_")) ec.entity.makeValue("moqui.math.MathModelConnection").setAll(link).createOrUpdate()
}
const named = (prefix, n) => Array.from({ length: n }, (_, i) => prefix + (i + 1))
const inputs = ({ t, x, p, low, high, y }, prefix) => {
    const N = named("n", t.length), M = named("m", p.length), K = named("k", p.length / 2 + 1), W = named("w", y.length)
    const B = named("b", low.length)
    const own = { uniform: { N, M, W, t, x, p }, spectrum: { M, W, p }, features: { K, W, B, low, high }, components: { W, B },
        severity: { W, y } }
    return (last) => Object.fromEntries(MODELS.slice(0, MODELS.indexOf(last) + 1).map((m) => [prefix + m, own[m]]))
}
const WANTED = { uniform: ["u"], spectrum: ["f", "P"], features: ["F"], components: ["r", "q"], severity: ["a", "c", "objective"] }
// each model of `last`, all of them when left out, as the last of the chain: its values, and the status of its call
const pipeline = (given, prefix, last) => {
    const of = inputs(given, prefix)
    return (last || MODELS).map((m) => {
        const { status, results, runs } = call(S + "run#ConnectedMathModels",
            { mathModelId: prefix + m, inputs: of(m), outputs: WANTED[m] })
        return { status, results, runs: Object.keys(runs).length }
    })
}
// the largest difference, in parts of the largest value
const apart = (a, b) => {
    const x = [a].flat(Infinity), y = [b].flat(Infinity)
    if (x.length != y.length) return Infinity
    const size = Math.max(...y.map(Math.abs))
    return Math.max(...x.map((v, i) => Math.abs(v - y[i]))) / size
}

feature("every value between, on two observations with windows of different number and length", {
    when() {
        login("john.doe")
        loadText()
        return { all: CASES.map(({ given, expected }) => {
            const steps = pipeline(given, "vibration_")
            const [{ u }, { f, P }, { F }, { r, q }, { a, c, objective }] = steps.map((s) => s.results)
            const errors = Object.entries({ u, f, P, F, r: r.map((row, i) => row[i]), q })
                .map(([name, value]) => [name, apart(value, expected[name])])
            return {
                status: steps[4].status, runs: steps.map((s) => s.runs).join(" "),
                far: errors.filter(([, e]) => !(e < 1e-9)),
                solved: [apart(a, expected.a), apart(c, expected.c), apart(objective, expected.objective)],
                // half the square of each amplitude that the data were made with
                physical: apart(F, expected.truth)
            }
        }) }
    },
    then({ all }) {
        all.length == 2
        all.every((o) => o.status == "Solved")
        all.every((o) => o.runs == "1 2 3 4 5")
        all.map((o) => o.far) == [[], []]
        all.every((o) => o.solved.every((e) => e < 1e-6))
        // what the resampling on straight lines loses
        all.every((o) => o.physical < 0.05)
    }
})

feature("records made from the seed alone, for which there never was a text, give the same digits", {
    when() {
        login("john.doe")
        // a second time: the records of the first are replaced
        loadText()
        const seed = MODELS.map((m) => call(S + "read#MathModel", { mathModelId: "vibration_" + m }).xmlText)
        for (const xml of seed) ec.entity.makeDataLoader().xmlText(xml.replace(/vibration_/g, "replayed_").replace(/Vibration/g, "Replayed")).load()
        const row = (l) => `<moqui.math.MathModelConnection ${Object.entries(l).map(([k, v]) => `${k}="${v}"`).join(" ")}/>`
        ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed">${links("replayed_").map(row).join("")}</entity-facade-xml>`).load()
        const { given } = CASES[1]
        return { contents: seed.filter((xml) => xml.includes("MathModelDefContent")).length,
            first: JSON.stringify(pipeline(given, "vibration_", ["severity"])), again: JSON.stringify(pipeline(given, "replayed_", ["severity"])) }
    },
    then({ contents, first, again }) {
        contents == 0
        again == first
    }
})

feature("times that are not equally apart stop the chain before the spectrum", {
    when() {
        login("john.doe")
        const { given } = CASES[0]
        const p = given.p.slice()
        p[10] += 0.004
        let told = null
        try {
            pipeline(Object.assign({}, given, { p }), "vibration_", ["spectrum"])
        } catch (e) {
            ec.message.clearErrors()
            told = String(e)
        }
        return { told }
    },
    then({ told }) {
        told.includes("E026")
    }
})
