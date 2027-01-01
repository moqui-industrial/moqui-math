/*
 * Audit plan R2 §3.2 (R017–R019): what the rows and columns of an array mean, read back from the stored records
 * alone, and kept when an array goes from one model to another (Language.md 11.7).
 * test/math/named_axes.math is stored; each model is run from its mathModelId, without the text. The names of the
 * positions are read from the records: the model's group of each set (MathModelData MmdpIndexSet → Vector →
 * EnumGroupMember by sequenceNum). By hand: A B = [12 7; 45 16] by (I, K) whatever the order of J; T at
 * (west, flow, high) is 121 in both models.
 * A connection compares the members of each axis by name and order and never realigns: P over
 * K = (low, high) into an input over K = (high, low), or over K = (cold, hot), is E027; the same order runs.
 */
const S = 'moqui.math.MathServices.'

spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const TEXT = ec.resource.getLocationText("component://moqui-math/test/math/named_axes.math", false)
const READER = `definition ReadsP "twice the table it is given" : LinearAlgebra, Analysis
  let I, K be ordered sets
  let P ∈ ℝ^{I×K}
  Y ≔ 2 · P

model reads_same ≔ ReadsP solved by Direct
  where I = (east, west), K = (low, high)

model reads_swapped ≔ ReadsP solved by Direct
  where I = (east, west), K = (high, low)

model reads_other ≔ ReadsP solved by Direct
  where I = (east, west), K = (cold, hot)
`

const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}

// the members of the set `set` of `model`, in order, from its stored group
const members = (model, set) => {
    const links = ec.entity.find("moqui.math.MathModelData").condition("mathModelId", model)
        .condition("purposeEnumId", "MmdpIndexSet").useCache(false).list()
    for (const link of links) {
        const vector = ec.entity.find("moqui.math.Vector").condition("vectorId", link.vectorId).useCache(false).one()
        if (vector == null || vector.symbol != set) continue
        return ec.entity.find("moqui.basic.EnumGroupMember").condition("enumGroupEnumId", vector.vectorSpaceEnumId)
            .orderBy("sequenceNum").useCache(false).list()
            .map((m) => ec.entity.find("moqui.basic.Enumeration").condition("enumId", m.enumId).useCache(false).one().enumCode)
    }
    return null
}

// the values of a nested list by the names of its axes: { "west|flow|high": 121, ... }
const byNames = (value, axes) => {
    const out = {}
    const walk = (v, names) => {
        if (names.length == axes.length) { out[names.join("|")] = Number(v); return }
        const own = axes[names.length]
        v.forEach((x, i) => walk(x, names.concat([own[i]])))
    }
    walk(value, [])
    return out
}

const connect = (mathModelId) => {
    ec.entity.find("moqui.math.MathModelConnection").condition("mathModelId", mathModelId).deleteAll()
    ec.entity.makeValue("moqui.math.MathModelConnection")
        .setAll({ mathModelId, inputSymbol: "P", sourceModelId: "first_order", sourceSymbol: "P" }).create()
}

feature("the meaning of the rows and columns comes back from the stored records, in both orders", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        const read = (model) => {
            const run = call(S + "run#MathModel", { mathModelId: model })
            const [I, J, K] = ["I", "J", "K"].map((s) => members(model, s))
            return { J, P: byNames(run.results.P, [I, K]), T: byNames(run.results.T, [I, J, K]) }
        }
        return { first: read("first_order"), second: read("second_order") }
    },
    then({ first, second }) {
        JSON.stringify(first.J) == JSON.stringify(["pressure", "temperature", "flow"])
        JSON.stringify(second.J) == JSON.stringify(["flow", "pressure", "temperature"])
        first.P["east|low"] == 12 && first.P["east|high"] == 7 && first.P["west|low"] == 45 && first.P["west|high"] == 16
        JSON.stringify(first.P) == JSON.stringify(Object.fromEntries(Object.keys(first.P).map((k) => [k, second.P[k]])))
        first.T["west|flow|high"] == 121 && second.T["west|flow|high"] == 121
        Object.keys(first.T).every((k) => first.T[k] == second.T[k])
    }
})

feature("a connection keeps the members of each axis: the same order runs, another order or other members are E027", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        call(S + "load#Math", { text: READER, persist: true, replace: true })
        const outcome = (model) => {
            connect(model)
            let result = null
            const problem = failure(() => {
                result = call(S + "run#ConnectedMathModels", { mathModelId: model, outputs: ["Y"] })
            })
            return { problem, Y: result && result.results ? result.results.Y : null }
        }
        return { same: outcome("reads_same"), swapped: outcome("reads_swapped"), other: outcome("reads_other") }
    },
    then({ same, swapped, other }) {
        same.problem == null
        JSON.stringify(same.Y) == JSON.stringify([[24, 14], [90, 32]])
        String(swapped.problem).includes("E027") && String(swapped.problem).includes("the member 1 of K was low and is high")
        String(other.problem).includes("E027") && String(other.problem).includes("the member 1 of K was low and is cold")
    }
})

const COLD = `definition NamedCold "a table over I × K and its transpose, and a length from a parameter" : LinearAlgebra, Analysis
  let I, J, K be ordered sets
  let A ∈ ℝ^{I×J}
  let B ∈ ℝ^{J×K}
  let n ∈ ℕ
  let w ∈ ℝ^n
  P ≔ A B
  Q ≔ Pᵀ
  W ≔ 2 · w

model cold_reference ≔ NamedCold solved by Reference
  where I = (east, west), J = (pressure, temperature, flow), K = (low, high),
        A = [1 2 3; 4 5 6], B = [10 0; 1 2; 0 1], n = 3, w = (1, 2, 3)

model cold_faer ≔ NamedCold solved by Direct
  where I = (east, west), J = (pressure, temperature, flow), K = (low, high),
        A = [1 2 3; 4 5 6], B = [10 0; 1 2; 0 1], n = 3, w = (1, 2, 3)

model cold_candle ≔ NamedCold solved by Candle
  where I = (east, west), J = (pressure, temperature, flow), K = (low, high),
        A = [1 2 3; 4 5 6], B = [10 0; 1 2; 0 1], n = 3, w = (1, 2, 3)
`

feature("after every cache is cleared, a model run by its id on Reference, Faer and Candle reads I × K and K × I and a length from a parameter from its records (AX07, AX08, AX14, AX39)", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: COLD, persist: true, replace: true })
        ec.cache.clearAllCaches()
        const read = (model) => {
            const run = call(S + "run#MathModel", { mathModelId: model })
            const [I, K] = ["I", "K"].map((s) => members(model, s))
            const engine = JSON.parse(ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", run.mathModelRunId)
                .useCache(false).one().parameters).engine
            return { engine, P: byNames(run.results.P, [I, K]), Q: byNames(run.results.Q, [K, I]), W: run.results.W }
        }
        return { runs: ["cold_reference", "cold_faer", "cold_candle"].map(read) }
    },
    then({ runs }) {
        runs.map((r) => r.engine).join(" ") == "MmsmReference MmsmFaer MmsmCandle"
        // A B by hand: [12 7; 45 16] by (I, K); its transpose by (K, I)
        runs.every((r) => r.P["east|low"] == 12 && r.P["east|high"] == 7 && r.P["west|low"] == 45 && r.P["west|high"] == 16)
        runs.every((r) => r.Q["low|east"] == 12 && r.Q["high|east"] == 7 && r.Q["low|west"] == 45 && r.Q["high|west"] == 16)
        runs.every((r) => JSON.stringify(r.W) == "[2,4,6]")
    }
})
