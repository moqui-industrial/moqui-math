/*
 * Learning on records (Language.md 11.8): what a training learned is the result of its run, and the models that predict and
 * measure take it from there by the id of the run. The oracle is test/fixtures/learning/learning.py, numpy alone.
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
const HOME = "component://moqui-math/test/fixtures/learning/learning"
const DATA = JSON.parse(ec.resource.getLocationText(HOME + ".json", false))
const B = DATA.columns

const load = (what) => call(S + "load#Math", Object.assign({ persist: true, replace: true }, what))
const run = (mathModelId, inputs, outputs) => {
    const { results, mathModelRunId, status } = call(S + "run#MathModel", { mathModelId, inputs, outputs: outputs || [] })
    return { results, id: mathModelRunId, status }
}
const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}
const from = (trained, symbol) => ({ mathModelRunId: trained.id, symbol })
const named = (prefix, n) => Array.from({ length: n }, (_, i) => prefix + (i + 1))
// the largest difference, in parts of the largest value
const apart = (a, b) => {
    const x = [a].flat(Infinity), y = [b].flat(Infinity)
    if (x.length != y.length) return Infinity
    return Math.max(...x.map((v, i) => Math.abs(v - y[i]))) / Math.max(...y.map(Math.abs))
}
const far = (values, expected, most) => Object.keys(expected).map((k) => [k, apart(values[k], expected[k])]).filter(([, e]) => !(e < most))

// the trainings on the rows with g = 1, each of them a recorded run
const train = ({ X, y, c, g }) => {
    const N = named("n", y.length)
    const scale = run("learn_scale", { N, B, X, g }, ["μ", "σ", "Z"]), Z = from(scale, "Z")
    return {
        scale,
        value: run("learn_value", { N, B, Z, y, g }, ["b", "w"]),
        chance: run("learn_class", { N, B, Z, c, g, "λ": DATA.lambda }, ["w", "b", "objective"]),
        plane: run("learn_plane", { N, B, Z, g }, ["P"])
    }
}
const predict = (by, X, columns, rows) => run("predict_rows", { M: named(rows || "m", X.length), B: columns || B, X,
    "μ": from(by.scale, "μ"), "σ": from(by.scale, "σ"), w: from(by.value), b: from(by.value), v: from(by.chance, "w"), a: from(by.chance, "b") },
["value", "chance"])
const measure = (by, { X, y, c }, g) => {
    const said = predict(by, X, B, "n")
    return run("held_out", { N: named("n", y.length), B, g, y, c, value: from(said), chance: from(said), Z: from(by.scale), P: from(by.plane) }).results
}

feature("what was learned on the rows that train predicts new rows, and is measured on the rows kept out", {
    when() {
        login("john.doe")
        load({ location: HOME + ".math" })
        const { given } = DATA
        const by = train(given)
        return {
            by,
            said: predict(by, given.new).results,
            heldOut: measure(by, given, given.g),
            trained: measure(by, given, given.g.map((x) => 1 - x)),
            contents: Number(ec.entity.find("moqui.math.MathModelDefContent").condition("mathModelDefId", "Prediction").count()),
            source: JSON.parse(ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", predict(by, given.new).id).one().parameters).inputs.v
        }
    },
    then({ by, said, heldOut, trained, contents, source }) {
        const { expected } = DATA
        far({ mu: by.scale.results["μ"], sigma: by.scale.results["σ"] }, { mu: expected.mu, sigma: expected.sigma }, 1e-12) == []
        far(by.value.results, { b: expected.b, w: expected.w }, 1e-11) == []
        by.chance.status == "Solved"
        far(by.chance.results, { w: expected.v, b: expected.a, objective: expected.objective }, 1e-8) == []
        far(by.plane.results, { P: expected.P }, 1e-11) == []
        far(said, { value: expected.value, chance: expected.chance }, 1e-8) == []
        far(heldOut, expected.heldOut, 1e-8) == []
        far(trained, expected.trained, 1e-8) == []
        contents == 0
        source == { mathModelRunId: by.chance.id, symbol: "w" }
    }
})

feature("the rows that train are drawn from a seed, the same at every run, and every row is on one side", {
    when() {
        login("john.doe")
        const N = named("n", 1000), part = N.map(() => 0.7)
        const of = (seed) => run("learn_rows", { N, seed, part }).results.g
        const g = of(5)
        return { same: JSON.stringify(of(5)) == JSON.stringify(g), other: JSON.stringify(of(6)) != JSON.stringify(g),
            whole: g.every((x) => x == 0 || x == 1), kept: g.reduce((a, x) => a + x, 0) }
    },
    then({ same, other, whole, kept }) {
        same
        other
        whole
        // 700 expected, with a standard deviation of 14.5
        Math.abs(kept - 700) < 60
    }
})

feature("a learned value that does not fit stops the model before it computes", {
    when() {
        login("john.doe")
        const { given } = DATA
        const by = train(given)
        const rows = () => Number(ec.entity.find("moqui.math.MathModelRun").useCache(false).count())
        const before = rows()
        const N = named("n", 60), g = given.g
        const told = {
            order: failure(() => predict(by, given.new, ["speed", "load", "temperature", "wear"])),
            fewer: failure(() => predict(by, given.new.map((r) => r.slice(0, 3)), B.slice(0, 3))),
            noRun: failure(() => predict({ scale: { id: "NOT_A_RUN" }, value: by.value, chance: by.chance }, given.new)),
            noResult: failure(() => predict({ scale: by.value, value: by.value, chance: by.chance }, given.new)),
            size: failure(() => run("learn_value", { N, B, Z: from(by.scale, "μ"), y: given.y, g }))
        }
        const refused = rows() - before

        // two iterations are not enough, and their place is not an answer
        load({ text: "model learn_short ≔ Logistic solved by QuasiNewton with ArgminMaxIters = 2\n" })
        const short = run("learn_short", { N, B, Z: from(by.scale), c: given.c, g, "λ": 0.5 }, ["w", "b"])
        told.status = failure(() => predict(Object.assign({}, by, { chance: short }), given.new))
        // what the solver found is a field of the run; a run that only evaluates has none
        const status = (id) => ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", id).useCache(false).one().solverStatusEnumId
        const statuses = { short: status(short.id), learned: status(by.chance.id), evaluated: status(by.scale.id) || "none" }

        failure(() => run("learn_value", { N, B, Z: from(by.scale), y: given.y.slice(1), g }, ["b", "w"]))
        const failed = ec.entity.find("moqui.math.MathModelRun").condition({ mathModelId: "learn_value", hasError: "Y" }).useCache(false).list()
        told.failed = failed.length ? failure(() => predict(Object.assign({}, by, { value: { id: failed[0].mathModelRunId } }), given.new)) : "no failed run"

        load({ text: "definition InUnits : LinearAlgebra, Analysis\n  let x, m ∈ ℝ kg\n  let k, j ∈ ℤ\n  m ≔ 2 · x\n  r ≔ k / 2\n  j ≔ k + 1\n" +
            "definition InOthers : LinearAlgebra, Analysis\n  let m ∈ ℝ g\n  let j ∈ ℤ\n  y ≔ m + m\n  i ≔ j + 1\n" +
            "model in_units ≔ InUnits\nmodel in_others ≔ InOthers\n" })
        const weighed = run("in_units", { x: 2, k: 3 })
        told.unit = failure(() => run("in_others", { m: from(weighed), j: 1 }, ["y"]))
        told.type = failure(() => run("in_others", { m: 1, j: from(weighed, "r") }, ["i"]))
        const whole = run("in_others", { m: 1, j: from(weighed) }, ["i"]).results.i

        // the definition of the training is another one, with the same symbols
        load({ text: "definition InUnits : LinearAlgebra, Analysis\n  let x, m ∈ ℝ kg\n  let k, j ∈ ℤ\n  m ≔ 3 · x\n  r ≔ k / 2\n  j ≔ k + 1\nmodel in_units ≔ InUnits\n" })
        told.changed = failure(() => run("in_others", { m: 1, j: from(weighed) }, ["i"]))
        return { told, refused, whole, statuses }
    },
    then({ told, refused, whole, statuses }) {
        Object.entries(told).filter(([, t]) => !String(t).includes("E031")) == []
        told.order.includes("the member 1 of B was load and is speed")
        told.fewer.includes("the member 4 of B was wear and is —")
        told.noRun.includes("there is no such run")
        told.noResult.includes("it is not a result of the run")
        told.size.includes("the shapes differ")
        told.status.includes("the run ended as IterationLimit")
        told.failed.includes("the run did not end well")
        told.unit.includes("the units differ: kg, g")
        told.type.includes("does not fit in a")
        told.changed.includes("was changed after the run")
        // refused before a run begins
        refused == 0
        Number(whole) == 5
        statuses.short == "MssIterationLimit"
        statuses.learned == "MssSolved"
        statuses.evaluated == "none"
    }
})

feature("a learned array kept in a file is read from it, and one whose file was changed is not", {
    when() {
        login("john.doe")
        // 10 000 rows of 4 columns are above inline-result-bytes
        const X = Array.from({ length: 10000 }, (_, i) => B.map((_, j) => (i * (j + 3)) % 101))
        const N = named("n", X.length), g = N.map((_, i) => i % 2)
        const scale = run("learn_scale", { N, B, X, g }, ["Z"])
        const P = B.map((_, i) => B.map((_, j) => i == j ? 1 : 0)), zero = N.map(() => 0)
        const lost = () => Number(run("held_out", { N, B, g, y: zero, c: zero, value: zero, chance: zero, Z: from(scale), P }, ["lost"]).results.lost)
        const whole = lost()
        const { location } = scale.results.Z
        const file = ec.entity.find("moqui.math.TensorContent").condition("contentLocation", location).useCache(false).one()
        ec.entity.find("moqui.math.TensorContent").condition("contentLocation", location).updateAll({ arrayChecksum: "sha256:0" })
        return { whole, location, file: !!file, changed: failure(lost) }
    },
    then({ whole, location, file, changed }) {
        // on the plane of all the columns nothing is lost
        whole == 0
        String(location).endsWith(".npy")
        file
        String(changed).includes("E031")
        changed.includes("its values are not those that the run wrote, or not there")
    }
})

feature("the members of a set are names, whatever their characters, and the model of a run is that model alone", {
    when() {
        login("john.doe")
        load({ text: "definition DoubledMembers : LinearAlgebra, Analysis\n  let P be a set\n  let x ∈ ℝ^P\n  m ≔ 2 · x\n" +
            "definition TotalMembers : LinearAlgebra, Analysis\n  let P be a set\n  let m ∈ ℝ^P\n  s ≔ sum(m)\n" +
            "model doubled_members ≔ DoubledMembers\nmodel total_members ≔ TotalMembers\n" })
        const doubled = (P) => run("doubled_members", { P, x: [1, 2, 3] }, ["m"])
        const total = (P, m) => failure(() => run("total_members", { P, m }, ["s"]))
        const told = {}
        // names that read as numbers stay as they are written: 01 is not 1, and 001 and 1 are two members
        told.written = total(["1", "2", "3"], from(doubled(["01", "02", "03"]), "m"))
        const two = run("total_members", { P: ["001", "1", "01"], m: [1, 2, 3] }, ["s"]).results.s
        // members given as numbers are checked as those given as names
        told.numbered = total([3, 2, 1], from(doubled([1, 2, 3]), "m"))
        const same = run("total_members", { P: [1, 2, 3], m: from(doubled([1, 2, 3]), "m") }, ["s"]).results.s
        // a run from the text of two models is the run of the one asked: its value is taken after the other one changed
        const pair = (k) => "definition RunTwice : LinearAlgebra, Analysis\n  let x ∈ ℝ\n  y ≔ 2 · x\n" +
            "definition RunOther : LinearAlgebra, Analysis\n  let x ∈ ℝ\n  y ≔ " + k + " · x\n" +
            "model run_twice ≔ RunTwice\nmodel run_other ≔ RunOther\n"
        const first = call(S + "run#MathModel", { text: pair(3), modelName: "run_twice", persist: true, replace: true, inputs: { x: 4 }, outputs: ["y"] })
        load({ text: pair(5) })
        load({ text: "definition RunPlusOne : LinearAlgebra, Analysis\n  let y ∈ ℝ\n  z ≔ y + 1\nmodel run_plus_one ≔ RunPlusOne\n" })
        const taken = run("run_plus_one", { y: { mathModelRunId: first.mathModelRunId, symbol: "y" } }, ["z"]).results.z
        return { told, two, same, taken }
    },
    then({ told, two, same, taken }) {
        Object.entries(told).filter(([, t]) => !String(t).includes("E031")) == []
        told.written.includes("the member 1 of P was 01 and is 1")
        told.numbered.includes("the member 1 of P was 1 and is 3")
        Number(two) == 6
        Number(same) == 12
        Number(taken) == 9
    }
})
