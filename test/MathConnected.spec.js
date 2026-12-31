/*
 * Models that take their inputs from other models (Language.md 11.7): run#ConnectedMathModels, its plan
 * (MathModelConnection), its checks before any computation and its runs.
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
const PIPELINE = "component://moqui-math/test/fixtures/pipeline/minimum_variance.math"
const CENTERED = "centered_returns", COVARIANCE = "return_covariance", WEIGHTS = "minimum_variance"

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
// "reader.input": "source.symbol"; what the models read before is taken away
const connect = (links) => {
    const part = (s) => [s.slice(0, s.indexOf(".")), s.slice(s.indexOf(".") + 1)]
    for (const model of new Set(Object.keys(links).map((k) => part(k)[0]))) {
        ec.entity.find("moqui.math.MathModelConnection").condition("mathModelId", model).deleteAll()
    }
    for (const reader of Object.keys(links)) {
        const [mathModelId, inputSymbol] = part(reader), [sourceModelId, sourceSymbol] = part(links[reader])
        ec.entity.makeValue("moqui.math.MathModelConnection")
            .setAll({ mathModelId, inputSymbol, sourceModelId, sourceSymbol }).create()
    }
}
const connected = (mathModelId, inputs, outputs) => call(S + "run#ConnectedMathModels", { mathModelId, inputs, outputs: outputs || [] })
const rows = (entity) => Number(ec.entity.find("moqui.math." + entity).useCache(false).count())
const runOf = (id) => ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", id).useCache(false).one()
const childrenOf = (id) => ec.entity.find("moqui.math.MathModelRun").condition("parentRunId", id)
    .orderBy("mathModelRunId").useCache(false).list().map((r) => r.mathModelId + " " + r.hasError)
const eventsOf = (id) => ec.entity.find("moqui.math.MathModelEvent").condition("mathModelRunId", id)
    .orderBy("sequenceNum").useCache(false).list().map((e) => e.eventTypeEnumId).join(" ")

const loadPipeline = () => {
    call(S + "load#Math", { location: PIPELINE, persist: true, replace: true })
    connect({
        [COVARIANCE + ".Z"]: CENTERED + ".Z",
        [WEIGHTS + ".C"]: COVARIANCE + ".P"
    })
}
const named = (prefix, n) => Array.from({ length: n }, (_, i) => prefix + (i + 1))
const returns = (R) => {
    const N = named("day", R.length), K = named("asset", R[0].length)
    return { [CENTERED]: { N, K, R }, [COVARIANCE]: { N, K, n: R.length }, [WEIGHTS]: { K } }
}
const R3 = [[2, 9, 4], [4, 3, 8], [6, 5, 1], [8, 7, 7]]
const R5 = [[3, 1, 4, 1, 5], [9, 2, 6, 5, 3], [5, 8, 9, 7, 9], [3, 2, 3, 8, 4], [6, 2, 6, 4, 3], [3, 8, 3, 2, 7],
    [9, 5, 0, 2, 8]]
const near = (a, b, tol) => a.length === b.length && a.every((x, i) => Math.abs(x - b[i]) <= tol)

// Oracle: numpy, every set of weights above 0 tried with the solution of its linear system (the least variance wins).
// In the second table the second weight stops at its bound.
feature("the same records run on two tables of different size, on three engines", {
    when() {
        login("john.doe")
        loadPipeline()
        const small = connected(WEIGHTS, returns(R3)), wide = connected(WEIGHTS, returns(R5), ["w", "objective"])
        // orthogonal columns of one length: the covariance is 4/3 of the identity
        const same = connected(WEIGHTS, returns([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]))
        const engines = [CENTERED, COVARIANCE, WEIGHTS].map((m) => JSON.parse(runOf(small.runs[m]).parameters).engine)
        return { small, wide, same, engines, children: childrenOf(small.mathModelRunId),
            call: runOf(small.mathModelRunId), events: eventsOf(small.mathModelRunId) }
    },
    then({ small, wide, same, engines, children, call, events }) {
        small.status == "Solved"
        near(small.results.w, [0.33606557377049184, 0.41803278688524587, 0.24590163934426226], 1e-6)
        near([small.results.objective], [1.8469945355191253], 1e-8)
        near(wide.results.w, [0.27939516749602417, 0, 0.15010089091810738, 0.2210280613553583, 0.34947588023051007], 1e-6)
        near([wide.results.objective], [1.764081265639517], 1e-8)
        near(same.results.w, [1 / 3, 1 / 3, 1 / 3], 1e-9)
        engines.join(" ") == "MmsmReference MmsmFaer MmsmClarabel"
        children == [CENTERED + " N", COVARIANCE + " N", WEIGHTS + " N"]
        call.mathModelId == WEIGHTS
        call.parentRunId == null
        call.hasError == "N"
        JSON.parse(call.results)[COVARIANCE] == small.runs[COVARIANCE]
        JSON.parse(call.parameters).connections.length == 2
        events == "MmetStart MmetCompleted"
    }
})

feature("the values are those of the models run one by one, digit by digit, and a replace keeps the connections", {
    when() {
        login("john.doe")
        loadPipeline()
        const own = returns(R5), run = (mathModelId, inputs, outputs) =>
            call(S + "run#MathModel", { mathModelId, inputs, outputs }).results
        const Z = run(CENTERED, own[CENTERED], ["Z"]).Z
        const P = run(COVARIANCE, Object.assign({ Z }, own[COVARIANCE]), ["P"]).P
        const w = run(WEIGHTS, Object.assign({ C: P }, own[WEIGHTS]), ["w"]).w
        call(S + "load#Math", { location: PIPELINE, persist: true, replace: true })
        return { w: JSON.stringify(w), again: JSON.stringify(connected(WEIGHTS, own, ["w"]).results.w) }
    },
    then({ w, again }) {
        again == w
    }
})

// a = x², b = a + 1, c = 2 a, d = b · c: with x = 3 it is (9 + 1) · 18 = 180
const DIAMOND = `definition Sq : LinearAlgebra, Analysis
  let x ∈ ℝ
  a ≔ x · x
definition Inc : LinearAlgebra, Analysis
  let a ∈ ℝ
  b ≔ a + 1
definition Twice : LinearAlgebra, Analysis
  let a ∈ ℝ
  c ≔ 2 · a
definition Join : LinearAlgebra, Analysis
  let b, c ∈ ℝ
  d ≔ b · c

model cn_sq ≔ Sq
model cn_inc ≔ Inc solved by Reference
model cn_twice ≔ Twice
model cn_join ≔ Join
`
const DIAMOND_LINKS = { "cn_inc.a": "cn_sq.a", "cn_twice.a": "cn_sq.a", "cn_join.b": "cn_inc.b", "cn_join.c": "cn_twice.c" }

feature("a branch that joins again: the model that two read runs once, and two calls at once keep apart", {
    when() {
        login("john.doe")
        load(DIAMOND)
        connect(DIAMOND_LINKS)
        const one = connected("cn_join", { cn_sq: { x: 3 } })
        const start = (x) => ec.service.async().name(S + "run#ConnectedMathModels")
            .parameters({ mathModelId: "cn_join", inputs: { cn_sq: { x } }, outputs: [] }).callFuture()
        const futures = [1, 2, 3, 4, 5, 6].map(start)
        const both = futures.map((f) => f.get())
        return { one, children: childrenOf(one.mathModelRunId).length, both: both.map((r) => r.results.d),
            runs: new Set(both.map((r) => r.mathModelRunId)).size }
    },
    then({ one, children, both, runs }) {
        one.results.d == 180
        children == 4
        // (x² + 1) · 2 x²
        both == [4, 40, 180, 544, 1300, 2664]
        runs == 6
    }
})

const CHAIN = `definition First : LinearAlgebra, Analysis
  let x ∈ ℝ
  let k ∈ ℝ kg
  let i ∈ ℤ
  let f ∈ 𝔹
  let v ∈ ℝ^2
  let m ∈ ℝ kg
  y ≔ 2 · x
  m ≔ 2 · k
  u ≔ v + v
definition Next : LinearAlgebra, Analysis
  let y, q ∈ ℝ
  let g ∈ ℝ g
  let k ∈ ℝ kg
  let j ∈ ℤ
  let v ∈ ℝ^3
  let w ∈ ℝ^2
  let r = 4
  z ≔ y + q

model cn_first ≔ First
model cn_next ≔ Next
`

feature("what does not fit is refused before any computation, and nothing is recorded", {
    when() {
        login("john.doe")
        load(DIAMOND)
        load(CHAIN)
        const before = rows("MathModelRun")
        const of = (links, model, inputs) => failure(() => {
            connect(links)
            connected(model || "cn_next", inputs || {})
        })
        const told = {
            noSource: of({ "cn_next.y": "cn_first.nothing" }),
            noInput: of({ "cn_next.nothing": "cn_first.y" }),
            given: of({ "cn_next.y": "cn_first.x" }),
            computed: of({ "cn_next.z": "cn_first.y" }),
            constant: of({ "cn_next.r": "cn_first.y" }),
            unit: of({ "cn_next.g": "cn_first.m" }),
            noUnit: of({ "cn_next.k": "cn_first.y" }),
            type: of({ "cn_next.j": "cn_first.y" }),
            size: of({ "cn_next.v": "cn_first.u" }),
            twice: of({ "cn_next.y": "cn_first.y" }, "cn_next", { cn_next: { y: 1 } }),
            unneeded: of({ "cn_next.y": "cn_first.y" }, "cn_next", { cn_sq: { x: 1 } }),
            cycle: of({ "cn_first.x": "cn_next.z", "cn_next.y": "cn_first.y" }),
            missing: failure(() => connected("cn_no_such_model", {}))
        }
        ec.entity.find("moqui.math.MathModelConnection").condition("mathModelId", "cn_first").deleteAll()
        return { told, recorded: rows("MathModelRun") - before }
    },
    then({ told, recorded }) {
        told.noSource.includes("E027: cn_next.y ← cn_first.nothing: the model cn_first has no symbol nothing")
        told.noInput.includes("E027: cn_next.nothing ← cn_first.y: the model cn_next has no symbol nothing")
        told.given.includes("x is not a result of cn_first")
        told.computed.includes("z is not data of cn_next")
        told.constant.includes("r has a value of its own in cn_next")
        told.unit.includes("the units differ: kg, g")
        told.noUnit.includes("the units differ: no unit, kg")
        told.type.includes("a DtFloat64 does not fit in a DtInt64")
        told.size.includes("the shapes differ: [2], [3]")
        told.twice.includes("the inputs give y too")
        told.unneeded.includes("the model cn_next does not need it")
        told.cycle.includes("E028: cycle of models: cn_next → cn_first → cn_next")
        told.missing.includes("E016")
        recorded == 0
    }
})

const STOPPED = `definition Bound : LinearProgram, Optimisation
  let lo ∈ ℝ
  min_{x ∈ [0, 10]}  x
  s.t.
    least: x ≥ lo
definition Use : LinearAlgebra, Analysis
  let x ∈ ℝ
  s ≔ √x
definition After : LinearAlgebra, Analysis
  let s ∈ ℝ
  t ≔ s + 1

model cn_bound ≔ Bound solved by InteriorPoint
model cn_use ≔ Use
model cn_after ≔ After
`

feature("a model that ends without an answer stops those that read it, and an earlier result does not stand in", {
    when() {
        login("john.doe")
        load(STOPPED)
        connect({ "cn_use.x": "cn_bound.x", "cn_after.s": "cn_use.s" })
        const good = connected("cn_after", { cn_bound: { lo: 4 } })
        const outcome = (lo) => {
            const told = failure(() => connected("cn_after", { cn_bound: lo === null ? {} : { lo } }))
            const id = /connected run (\w+):/.exec(told)[1]
            return { told, children: childrenOf(id), run: runOf(id), events: eventsOf(id) }
        }
        // the last model's own status is the call's answer
        const last = connected("cn_bound", { cn_bound: { lo: 11 } })
        return { good: good.results.t, infeasible: outcome(11), missing: outcome(null), last: last.status }
    },
    then({ good, infeasible, missing, last }) {
        Math.abs(good - 3) < 1e-7
        infeasible.told.includes("E029: the model cn_bound ended as Infeasible")
        infeasible.children == ["cn_bound N"]
        infeasible.run.hasError == "Y"
        infeasible.run.errors.includes("E029")
        infeasible.events == "MmetStart MmetDiverged"
        missing.told.includes("lo")
        missing.children == ["cn_bound Y"]
        missing.run.hasError == "Y"
        last == "Infeasible"
    }
})

feature("without MATH_MODEL_RUN nothing runs", {
    when() {
        login("john.doe")
        load(DIAMOND)
        connect(DIAMOND_LINKS)
        const before = rows("MathModelRun")
        login("joe@public.com")
        return { told: failure(() => connected("cn_join", { cn_sq: { x: 3 } })), recorded: rows("MathModelRun") - before }
    },
    then({ told, recorded }) {
        told.includes("MATH_MODEL_RUN")
        recorded == 0
    }
})

feature("a computed subset passes to the model that reads it, over the same members in the same order (B244)", {
    when() {
        login("john.doe")
        load("definition Chosen : LinearAlgebra\n  let J = {p, q, r, s}\n  let v ∈ ℝ^J\n  B ≔ {x ∈ J | v_x > 0}\n" +
            "\nmodel chosen ≔ Chosen solved by Reference\n  where v = (1, −1, 2, 0)\n")
        const reader = (name, members) => "definition " + name + " : LinearAlgebra\n  let J = {" + members + "}\n  let b ∈ 𝔹^J\n" +
            "  T ≔ {x ∈ J | b_x}\n  n ≔ |T|\n  kept ≔ 𝟙(b)\n\nmodel " + name.toLowerCase() + " ≔ " + name + " solved by Reference\n"
        load(reader("Sized", "p, q, r, s"))
        load(reader("Swapped", "q, p, r, s"))
        connect({ "sized.b": "chosen.B", "swapped.b": "chosen.B" })
        const same = connected("sized", {}, ["n", "kept"])
        const other = failure(() => connected("swapped", {}, ["n"]))
        return { same, other }
    },
    then({ same, other }) {
        same.results.n == 2
        JSON.stringify(same.results.kept) == "[1,0,1,0]"
        String(other).includes("E027")
    }
})
