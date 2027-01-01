/*
 * Audit plan R2 and FrozenRemovalPlan.md B2-B3 (Language.md 11.1, 8.3, 11.7; docs/Graphs.md): a stored result names
 * its model's sets and groups, and a model rewritten makes its earlier results unusable, never re-read; a matrix gets no space from its size; a connection says which axes it checked by
 * name; get#GraphMatrix never overwrites a matrix that is not the graph's, nor one that is history.
 * test/math/named_axes.math, by hand: A B = [12 7; 45 16] by (I, K) whatever the order of J; T at (west, flow, high)
 * is 121 in both orders.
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
// first_order written again with J in the order of second_order, and the data in that order
const REORDERED = TEXT.replace(
    `model first_order ≔ NamedAxes solved by Direct
  where I = (east, west), J = (pressure, temperature, flow), K = (low, high),
        v = (1, 2), A = [1 2 3; 4 5 6], B = [10 0; 1 2; 0 1],
        t = (0, 1, 10, 11, 20, 21, 100, 101, 110, 111, 120, 121)`,
    `model first_order ≔ NamedAxes solved by Direct
  where I = (east, west), J = (flow, pressure, temperature), K = (low, high),
        v = (1, 2), A = [3 1 2; 6 4 5], B = [0 1; 10 0; 1 2],
        t = (20, 21, 0, 1, 10, 11, 120, 121, 100, 101, 110, 111)`)

const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}
const one = (entity, field, value) => ec.entity.find(entity).condition(field, value).useCache(false).one()
const all = (entity, field, value, order) => ec.entity.find(entity).condition(field, value).orderBy(order).useCache(false).list()

// the members of a group, by sequenceNum
const ordered = (group) => all("moqui.basic.EnumGroupMember", "enumGroupEnumId", group, "sequenceNum")
    .map((m) => one("moqui.basic.Enumeration", "enumId", m.enumId).enumCode)

// the model's own group of a set type: the EnumGroup that one of its MmdpIndexSet vectors names
const modelGroup = (mathModelId, type) => {
    for (const d of ec.entity.find("moqui.math.MathModelData").condition("mathModelId", mathModelId)
        .condition("purposeEnumId", "MmdpIndexSet").useCache(false).list()) {
        const v = d.vectorId ? one("moqui.math.Vector", "vectorId", d.vectorId) : null
        const g = v && v.vectorSpaceEnumId ? one("moqui.basic.Enumeration", "enumId", v.vectorSpaceEnumId) : null
        if (g && g.enumTypeId == "EnumGroup" && g.relatedEnumTypeId == type) return g.enumId
    }
    return null
}

// a stored result read from the records alone: its axes (the model's group, its members) and its values by member names
const stored = (runId, symbol) => {
    const run = one("moqui.math.MathModelRun", "mathModelRunId", runId)
    const id = JSON.parse(run.results)[symbol].tensorId
    const tensor = one("moqui.math.Tensor", "tensorId", id)
    // the sets of its axes from its indexing system (Language.md 8.3), the symbol from the set's type, never a label
    const system = tensor.coordinateSystemId ? one("moqui.math.CoordinateSystem", "coordinateSystemId", tensor.coordinateSystemId) : null
    const indexed = system ? all("moqui.math.CoordinateSystemAxis", "coordinateSystemId", system.coordinateSystemId, "axisIndex") : []
    const axes = all("moqui.math.TensorAxis", "tensorId", id, "axisIndex").map((a, k) => {
        const x = indexed[k]
        // a result names its set's type only; the members are those of its model's group (valid while its run's
        // modelHash is its model's)
        const group = x && x.indexEnumTypeId ? modelGroup(run.mathModelId, x.indexEnumTypeId) : null
        return {
            purpose: a.purposeEnumId, kind: x && x.axisTypeEnumId, size: Number(a.axisSize), group,
            label: x && x.indexEnumTypeId ? one("moqui.basic.EnumerationType", "enumTypeId", x.indexEnumTypeId).description : null,
            members: group ? ordered(group) : null, named: x ? x.indexEnumGroupId : null, type: x ? x.indexEnumTypeId : null
        }
    })
    const shape = axes.map((a) => a.size)
    const values = {}
    for (const e of all("moqui.math.TensorElement", "tensorId", id, "linearIndex")) {
        let rest = Number(e.linearIndex)
        const names = []
        for (let k = shape.length - 1; k >= 0; k--) {
            names.unshift(axes[k].members ? axes[k].members[rest % shape[k]] : String(rest % shape[k]))
            rest = Math.floor(rest / shape[k])
        }
        values[names.join("|")] = Number(e.realValue)
    }
    return { tensor, axes, values }
}

const count = (entity, field, op, value) => ec.entity.find(entity).condition(field, op, value).useCache(false).count()
const groups = () => count("moqui.basic.Enumeration", "enumTypeId", "equals", "EnumGroup")

const UNWRITTEN = `definition UnwrittenProbe "twice a vector on a set, never written" : LinearAlgebra, Analysis
  let S be an ordered set
  let u ∈ ℝ^S
  w ≔ 2 · u

model unwritten_probe ≔ UnwrittenProbe solved by Direct
  where S = (x, y), u = (1, 2)
`

feature("a stored result names its model's sets and groups, never a copy; a model written again in another order makes its earlier results unusable, never read in the new order", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        call(S + "load#Math", { text: READER, persist: true, replace: true })
        const before = call(S + "run#MathModel", { mathModelId: "first_order", outputs: ["P", "T"] }).mathModelRunId
        const groupsBefore = groups()
        const again = call(S + "run#MathModel", { mathModelId: "first_order", outputs: ["T"] }).mathModelRunId
        const groupsAgain = groups()
        // from text without persist nothing is written, an indexing system neither
        const systems = count("moqui.math.CoordinateSystem", "coordinateSystemId", "is-not-null", null)
        call(S + "run#MathModel", { text: UNWRITTEN, outputs: ["w"] })
        const systemsAfter = count("moqui.math.CoordinateSystem", "coordinateSystemId", "is-not-null", null)
        const read = (runId) => call(S + "run#MathModel", { mathModelId: "reads_named", outputs: ["Y"], inputs: { P: { mathModelRunId: runId, symbol: "P" } } }).results.Y
        const reused = read(before)
        const old = stored(before, "T"), oldP = stored(before, "P"), sameRun = stored(again, "T")
        call(S + "load#Math", { text: REORDERED, persist: true, replace: true })
        const after = call(S + "run#MathModel", { mathModelId: "first_order", outputs: ["P", "T"] }).mathModelRunId
        const hash = (runId) => JSON.parse(one("moqui.math.MathModelRun", "mathModelRunId", runId).parameters).modelHash
        return {
            old, oldP, sameRun, now: stored(after, "T"), nowP: stored(after, "P"), groupsBefore, groupsAgain, systems, systemsAfter,
            reused, refused: failure(() => read(before)), fresh: read(after), hashes: [hash(before), hash(again), hash(after)],
            copies: count("moqui.basic.Enumeration", "enumId", "like", "MathSet_%")
        }
    },
    then({ old, oldP, sameRun, now, nowP, groupsBefore, groupsAgain, systems, systemsAfter, reused, refused, fresh, hashes, copies }) {
        // the axes name the model's own sets and groups: no copy of a set is made, by this run or another
        copies == 0
        old.axes.every((a) => a.purpose == "TapIndexSet" && a.kind == "CsatSet" && a.named == null && a.group != null)
        JSON.stringify(old.axes.map((a) => a.label)) == JSON.stringify(["I", "J", "K"])
        JSON.stringify(old.axes.map((a) => a.members)) == JSON.stringify([["east", "west"], ["pressure", "temperature", "flow"], ["low", "high"]])
        old.tensor.coordinateSystemId == old.tensor.tensorId + "_ix"
        // a second run of the same model names the same groups and writes none
        sameRun.axes.every((a, k) => a.group == old.axes[k].group) && groupsAgain == groupsBefore
        systemsAfter == systems
        oldP.values["east|low"] == 12 && oldP.values["east|high"] == 7 && oldP.values["west|low"] == 45 && oldP.values["west|high"] == 16
        JSON.stringify(reused) == JSON.stringify([[24, 14], [90, 32]])
        // rewritten in place, the group now has the new order; the earlier run's result is not read in it
        now.axes[1].group == old.axes[1].group && JSON.stringify(now.axes[1].members) == JSON.stringify(["flow", "pressure", "temperature"])
        hashes[0] == hashes[1] && hashes[0] != hashes[2]
        String(refused).includes("E031") && String(refused).includes("was changed after the run")
        JSON.stringify(fresh) == JSON.stringify([[24, 14], [90, 32]])
        now.values["west|flow|high"] == 121 && Object.keys(now.values).length == 12
        Object.keys(oldP.values).every((k) => oldP.values[k] == nowP.values[k])
        // a result is not tied to a record of the definition by its parent
        old.tensor.parentTensorId == null && old.tensor.symbol == "T"
    }
})

// a set of its own, so that the model this feature rewrites is no other spec's
const PROBE = `definition ResultProbe "twice a vector on a set" : LinearAlgebra, Analysis
  let S be an ordered set
  let u ∈ ℝ^S
  w ≔ 2 · u

model result_probe ≔ ResultProbe solved by Direct
  where S = (x, y), u = (1, 2)
`

feature("a definition written again without a set that stored results name is refused, naming it, and nothing changes; a model written again without its members is not", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: PROBE, persist: true, replace: true })
        const first = call(S + "run#MathModel", { mathModelId: "result_probe", outputs: ["w"] })
        const read = stored(first.mathModelRunId, "w")
        const replaced = failure(() => call(S + "load#Math", { text: PROBE.replace(/\bS\b/g, "R"), persist: true, replace: true }))
        const still = call(S + "run#MathModel", { mathModelId: "result_probe", outputs: ["w"] })
        // the model without its where: its group goes, which no result holds; then written back
        const unbound = failure(() => call(S + "load#Math", { text: PROBE.split("  where")[0], persist: true, replace: true }))
        call(S + "load#Math", { text: PROBE, persist: true, replace: true })
        // members given to the run are the run's: its result names the set's type, not the model's group
        const given = call(S + "run#MathModel", { mathModelId: "result_probe", outputs: ["w"], inputs: { S: ["y", "x"], u: [3, 5] } })
        return { w: first.results.w, read, replaced, unbound, still: stored(still.mathModelRunId, "w"), given: stored(given.mathModelRunId, "w"), givenW: given.results.w }
    },
    then({ w, read, replaced, unbound, still, given, givenW }) {
        JSON.stringify(w) == JSON.stringify([2, 4]) && read.values.x == 2 && read.values.y == 4
        read.axes[0].group != null && read.axes[0].label == "S"
        String(replaced).includes("replace not possible") && String(replaced).includes("ResultProbe_S")
        unbound == null
        still.axes[0].group == read.axes[0].group && JSON.stringify(still.axes[0].members) == JSON.stringify(["x", "y"])
        JSON.stringify(givenW) == JSON.stringify([6, 10])
        given.axes[0].kind == "CsatSet" && given.axes[0].named == null && given.axes[0].type == read.axes[0].type && given.axes[0].label == "S"
    }
})

const DESCRIBED = `definition DescribedProbe "twice a vector on a set" : LinearAlgebra, Analysis
  let S be an ordered set
  let u ∈ ℝ^S
  w ≔ 2 · u

model described_probe ≔ DescribedProbe solved by Direct
  where S = (x, y), u = (1, 2)
`

feature("a description written again leaves a run's results usable; a value changed does not (modelHashVersion 2)", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: DESCRIBED, persist: true, replace: true })
        const first = call(S + "run#MathModel", { mathModelId: "described_probe", outputs: ["w"] }).mathModelRunId
        const again = () => call(S + "run#MathModel", { mathModelId: "described_probe", outputs: ["w"], inputs: { u: { mathModelRunId: first, symbol: "w" } } })
        call(S + "load#Math", { text: DESCRIBED.replace("twice a vector on a set", "twice the vector it is given, over its set"), persist: true, replace: true })
        const described = again()
        call(S + "load#Math", { text: DESCRIBED.replace("u = (1, 2)", "u = (1, 3)"), persist: true, replace: true })
        const changed = failure(again)
        const parameters = (runId) => JSON.parse(one("moqui.math.MathModelRun", "mathModelRunId", runId).parameters)
        // the version of a run's hash as the run wrote it, then as a later or a broken writer would have: only its
        // absence means version 1, any other value that is not 1 or 2 is refused
        call(S + "load#Math", { text: DESCRIBED, persist: true, replace: true })
        const latest = call(S + "run#MathModel", { mathModelId: "described_probe", outputs: ["w"] }).mathModelRunId
        const written = parameters(latest)
        const reuse = (version) => {
            const p = Object.assign({}, written)
            if (version === undefined) delete p.modelHashVersion; else p.modelHashVersion = version
            ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", latest).one().set("parameters", JSON.stringify(p)).update()
            return failure(() => call(S + "run#MathModel", { mathModelId: "described_probe", outputs: ["w"], inputs: { u: { mathModelRunId: latest, symbol: "w" } } }))
        }
        const versions = { two: reuse(2), later: reuse(3), text: reuse("2"), absent: reuse(undefined) }
        return { first: parameters(first), described: parameters(described.mathModelRunId), w: described.results.w, changed, versions }
    },
    then({ first, described, w, changed, versions }) {
        first.modelHashVersion == 2 && Boolean(/^sha256:[0-9a-f]{64}$/.test(first.modelHash))
        described.modelHash == first.modelHash
        JSON.stringify(w) == JSON.stringify([4, 8])
        String(changed).includes("E031") && String(changed).includes("was changed after the run")
        versions.two == null
        String(versions.later).includes("modelHashVersion 3 is not known")
        String(versions.text).includes("is not known")
        // read as version 1, the whole canonical form, which is not the hash this run wrote by version 2
        String(versions.absent).includes("was changed after the run")
    }
})

const SHARED = `definition SharedProbe "a set over two arrays" : LinearAlgebra, Analysis
  let S be an ordered set
  let u ∈ ℝ^S
  let k ∈ ℝ^S
  w ≔ 2 · u

model shared_probe ≔ SharedProbe solved by Direct
  where S = (x, y), u = (1, 2), k = (0, 0)
`

feature("an indexing system that an array outside the model names is not deleted by its replace (CS05)", {
    when() {
        login("john.doe")
        ec.entity.find("moqui.math.Tensor").condition("tensorId", "SharedOther").deleteAll()
        call(S + "load#Math", { text: SHARED, persist: true, replace: true })
        // the model's array u, over the model's group of S
        const system = one("moqui.math.Tensor", "tensorId", "shared_probe_u").coordinateSystemId
        // another array, outside the model, read over the same system
        ec.entity.makeValue("moqui.math.Tensor").setAll({ tensorId: "SharedOther", rank: 1, shape: "[2]", dataTypeEnumId: "DtFloat64", coordinateSystemId: system }).create()
        // the model written again: u no longer over S, so the model no longer needs the system
        const replaced = failure(() => call(S + "load#Math", { text: SHARED.replace("let u ∈ ℝ^S", "let u ∈ ℝ^{2}"), persist: true, replace: true }))
        const w = call(S + "run#MathModel", { mathModelId: "shared_probe", outputs: ["w"] }).results.w
        const axes = all("moqui.math.CoordinateSystemAxis", "coordinateSystemId", system, "axisIndex")
        const kept = one("moqui.math.CoordinateSystem", "coordinateSystemId", system)
        ec.entity.find("moqui.math.Tensor").condition("tensorId", "SharedOther").deleteAll()
        return { system, replaced, w, axes, kept }
    },
    then({ system, replaced, w, axes, kept }) {
        system != null
        replaced == null
        JSON.stringify(w) == JSON.stringify([2, 4])
        kept != null && kept.coordinateSystemTypeEnumId == "CstIndexed"
        axes.length == 1 && axes[0].axisTypeEnumId == "CsatSet" && axes[0].indexEnumTypeId == "SharedProbe_S" && axes[0].indexEnumGroupId == "shared_probe_S"
    }
})

const PLAIN = `definition PlainProduct "a product of two matrices of numbered rows" : LinearAlgebra, Analysis
  let A ∈ ℝ^{3×3}
  let B ∈ ℝ^{3×2}
  C ≔ A B

model plain_product ≔ PlainProduct solved by Direct
  where A = [1 0 0; 0 2 0; 0 0 3], B = [1 2; 3 4; 5 6]

definition Halves "half of what it is given" : LinearAlgebra, Analysis
  let C ∈ ℝ^{3×2}
  H ≔ 0.5 · C

model halves ≔ Halves solved by Direct
`

feature("a matrix gets no space from its size: neither the declared one nor a stored result", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: PLAIN, persist: true, replace: true })
        const run = call(S + "run#MathModel", { mathModelId: "plain_product", outputs: ["C"] })
        const record = one("moqui.math.MathModelRun", "mathModelRunId", run.mathModelRunId)
        const result = one("moqui.math.Matrix", "matrixId", JSON.parse(record.results).C.matrixId)
        return { declared: one("moqui.math.Matrix", "matrixId", "PlainProduct_A"), result, C: run.results.C }
    },
    then({ declared, result, C }) {
        declared.vectorSpaceEnumId == null && Number(declared.rows) == 3
        result.vectorSpaceEnumId == null && Number(result.rows) == 3 && Number(result.cols) == 2
        JSON.stringify(C) == JSON.stringify([[1, 2], [6, 8], [15, 18]])
    }
})

const READER = `definition ReadsNamed "twice the table it is given" : LinearAlgebra, Analysis
  let I, K be ordered sets
  let P ∈ ℝ^{I×K}
  Y ≔ 2 · P

model reads_named ≔ ReadsNamed solved by Direct
  where I = (east, west), K = (low, high)
`

const connect = (mathModelId, inputSymbol, sourceModelId, sourceSymbol) => {
    ec.entity.find("moqui.math.MathModelConnection").condition("mathModelId", mathModelId).deleteAll()
    ec.entity.makeValue("moqui.math.MathModelConnection").setAll({ mathModelId, inputSymbol, sourceModelId, sourceSymbol }).create()
}

feature("a connection says which axes it checked by name and which by place only", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        call(S + "load#Math", { text: READER, persist: true, replace: true })
        call(S + "load#Math", { text: PLAIN, persist: true, replace: true })
        connect("reads_named", "P", "first_order", "P")
        connect("halves", "C", "plain_product", "C")
        const named = call(S + "run#ConnectedMathModels", { mathModelId: "reads_named", outputs: ["Y"] })
        const plain = call(S + "run#ConnectedMathModels", { mathModelId: "halves", outputs: ["H"] })
        const recorded = JSON.parse(one("moqui.math.MathModelRun", "mathModelRunId", plain.mathModelRunId).parameters)
        return { named, plain, recorded }
    },
    then({ named, plain, recorded }) {
        JSON.stringify(named.connections.map((c) => c.axes)) == JSON.stringify([["named", "named"]])
        JSON.stringify(named.results.Y) == JSON.stringify([[24, 14], [90, 32]])
        JSON.stringify(plain.connections.map((c) => c.axes)) == JSON.stringify([["positional", "positional"]])
        JSON.stringify(recorded.connections.map((c) => c.axes)) == JSON.stringify([["positional", "positional"]])
        JSON.stringify(plain.results.H) == JSON.stringify([[0.5, 1], [3, 4], [7.5, 9]])
    }
})

const GRAPH = `graph GrGuard "three places"
  V = { a, b, c }
  a —road:1→ b —road:2→ c
`

feature("get#GraphMatrix never overwrites a matrix that is not the graph's, nor one that is history", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: GRAPH, persist: true })
        const graph = () => one("moqui.math.Graph", "graphId", "GrGuard")
        const point = (matrixId) => {
            const g = graph()
            g.adjacencyMatrixId = matrixId
            g.update()
        }
        const persist = () => call(S + "get#GraphMatrix", { graphId: "GrGuard", matrix: "adjacency", persist: true })
        // another component's matrix of 4 by 2, its values a componentArray, named by the graph's field
        ec.entity.find("moqui.math.Matrix").condition("matrixId", "GrGuardOther").deleteAll()
        ec.entity.makeValue("moqui.math.Matrix").setAll({ matrixId: "GrGuardOther", matrixTypeEnumId: "MtDense", rows: 4,
            cols: 2, componentArray: "[1,0,0,1,1,1,0,0]" }).create()
        point("GrGuardOther")
        const other = failure(persist)
        const otherAfter = one("moqui.math.Matrix", "matrixId", "GrGuardOther")
        const stillNamed = graph().adjacencyMatrixId
        // the graph's own matrix, then used by a model: kept as history, a new one written
        point(null)
        const first = persist()
        const own = persist()
        call(S + "load#Math", { text: PLAIN, persist: true, replace: true })
        ec.entity.makeValue("moqui.math.MathModelData").setAll({ mathModelDataId: "GrGuardUse", mathModelId: "plain_product",
            sequenceNum: 99, dataTypeEnumId: "MmdtMatrix", purposeEnumId: "MmdpModelCoefficients", matrixId: own.matrixId,
            fromDate: ec.user.nowTimestamp }).create()
        const components = (id) => ec.entity.find("moqui.math.MatrixComponent").condition("matrixId", id).useCache(false).count()
        const kept = components(own.matrixId)
        const next = persist()
        const result = { other, otherAfter, stillNamed, first, own, next, kept, keptAfter: components(own.matrixId),
            namedAfter: graph().adjacencyMatrixId, written: one("moqui.math.Matrix", "matrixId", next.matrixId) }
        ec.entity.find("moqui.math.MathModelData").condition("mathModelDataId", "GrGuardUse").deleteAll()
        return result
    },
    then({ other, otherAfter, stillNamed, first, own, next, kept, keptAfter, namedAfter, written }) {
        String(other).includes("E044") && String(other).includes("GrGuardOther") && String(other).includes("it has no symbol A")
        Number(otherAfter.rows) == 4 && otherAfter.componentArray == "[1,0,0,1,1,1,0,0]" && stillNamed == "GrGuardOther"
        // its own matrix, used by nothing, takes the new values in place
        own.matrixId == first.matrixId && own.previousMatrixId == null
        // used by a model: it stays, with its values, and the graph names a new one
        next.matrixId != own.matrixId && next.previousMatrixId == own.matrixId
        kept == 9 && keptAfter == 9 && namedAfter == next.matrixId
        written.symbol == "A" && written.vectorSpaceEnumId == null
        JSON.stringify(next.values) == JSON.stringify([[0, 1, 0], [0, 0, 2], [0, 0, 0]])
    }
})

// the model's group of a set: MathModelData MmdpIndexSet → Vector of that symbol → its vectorSpaceEnumId
const groupOf = (model, set) => {
    for (const link of ec.entity.find("moqui.math.MathModelData").condition("mathModelId", model)
        .condition("purposeEnumId", "MmdpIndexSet").useCache(false).list()) {
        const vector = one("moqui.math.Vector", "vectorId", link.vectorId)
        if (vector && vector.symbol == set) return vector.vectorSpaceEnumId
    }
    return null
}

feature("a stored order with a member without place, two at one place, or one name twice is E006 before the run", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        const group = groupOf("first_order", "J")
        const member = (enumId) => ec.entity.find("moqui.basic.EnumGroupMember").condition("enumGroupEnumId", group)
            .condition("enumId", enumId).useCache(false).one()
        const place = (enumId, n) => {
            const m = member(enumId)
            m.sequenceNum = n
            m.update()
        }
        const run = () => failure(() => call(S + "run#MathModel", { mathModelId: "first_order", outputs: ["P"] }))
        const flow = member("NamedAxes_J_flow").sequenceNum
        place("NamedAxes_J_flow", 2)
        const tie = run()
        place("NamedAxes_J_flow", null)
        const none = run()
        place("NamedAxes_J_flow", flow)
        ec.entity.makeValue("moqui.basic.Enumeration").setAll({ enumId: "NamedAxes_J_flow_again", enumTypeId: "NamedAxes_J",
            enumCode: "flow", description: "flow" }).create()
        ec.entity.makeValue("moqui.basic.EnumGroupMember").setAll({ enumGroupEnumId: group, enumId: "NamedAxes_J_flow_again",
            sequenceNum: 4 }).create()
        const twice = run()
        ec.entity.find("moqui.basic.EnumGroupMember").condition("enumGroupEnumId", group).condition("enumId", "NamedAxes_J_flow_again").deleteAll()
        ec.entity.find("moqui.basic.Enumeration").condition("enumId", "NamedAxes_J_flow_again").deleteAll()
        const fine = call(S + "run#MathModel", { mathModelId: "first_order", outputs: ["P"] }).results.P
        return { tie, none, twice, fine }
    },
    then({ tie, none, twice, fine }) {
        String(tie).includes("E006") && String(tie).includes("are both at place 2")
        String(none).includes("E006") && String(none).includes("flow has no place in the stored order")
        String(twice).includes("E006") && String(twice).includes("flow repeated")
        JSON.stringify(fine) == JSON.stringify([[12, 7], [45, 16]])
    }
})

const SPACES = `<entity-facade-xml type="seed">
    <moqui.basic.EnumGroupMember enumId="DimX" enumGroupEnumId="Eng3DEuclideanSpace" sequenceNum="1"/>
    <moqui.basic.EnumGroupMember enumId="DimY" enumGroupEnumId="Eng3DEuclideanSpace" sequenceNum="2"/>
    <moqui.basic.EnumGroupMember enumId="DimZ" enumGroupEnumId="Eng3DEuclideanSpace" sequenceNum="3"/>
</entity-facade-xml>`

feature("the Euclidean groups of the seed have their places, which a second load keeps and a load gives back", {
    when() {
        const order = (group) => all("moqui.basic.EnumGroupMember", "enumGroupEnumId", group, "sequenceNum")
            .map((m) => `${m.enumId}:${m.sequenceNum}`)
        const loaded = { r2: order("Eng2DEuclideanSpace"), r3: order("Eng3DEuclideanSpace"), st: order("EngSpaceTime") }
        ec.entity.makeDataLoader().xmlText(SPACES).load()
        ec.entity.makeDataLoader().xmlText(SPACES).load()
        const twice = order("Eng3DEuclideanSpace")
        // a database whose order was changed by hand: the seed is what the load writes
        for (const [id, n] of [["DimX", 3], ["DimZ", 1]]) {
            const m = ec.entity.find("moqui.basic.EnumGroupMember").condition("enumGroupEnumId", "Eng3DEuclideanSpace")
                .condition("enumId", id).useCache(false).one()
            m.sequenceNum = n
            m.update()
        }
        const changed = order("Eng3DEuclideanSpace")
        ec.entity.makeDataLoader().xmlText(SPACES).load()
        return { loaded, twice, changed, back: order("Eng3DEuclideanSpace") }
    },
    then({ loaded, twice, changed, back }) {
        JSON.stringify(loaded.r2) == JSON.stringify(["DimX:1", "DimY:2"])
        JSON.stringify(loaded.r3) == JSON.stringify(["DimX:1", "DimY:2", "DimZ:3"])
        JSON.stringify(loaded.st) == JSON.stringify(["DimX:1", "DimY:2", "DimZ:3", "DimTime:4"])
        JSON.stringify(twice) == JSON.stringify(loaded.r3)
        JSON.stringify(changed) == JSON.stringify(["DimZ:1", "DimY:2", "DimX:3"])
        JSON.stringify(back) == JSON.stringify(loaded.r3)
    }
})

feature("a member substituted or a size changed makes an earlier result unusable, a model not rewritten keeps its own, and a run that is not there is refused (F19, F21, F22, F24)", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        call(S + "load#Math", { text: READER, persist: true, replace: true })
        const read = (runId) => call(S + "run#MathModel", { mathModelId: "reads_named", outputs: ["Y"], inputs: { P: { mathModelRunId: runId, symbol: "P" } } }).results.Y
        const produce = (model) => call(S + "run#MathModel", { mathModelId: model, outputs: ["P", "T"] }).mathModelRunId
        const rewrite = (from, to) => call(S + "load#Math", { text: TEXT.replace(from, to), persist: true, replace: true })
        // F24: a value of first_order changed; second_order was not rewritten, its result stays usable. A member
        // would not do: the two models share the set types of their definition, whose members are in the closure
        // of both (Language.md 11.2, rule 5)
        const before = produce("first_order"), second = produce("second_order")
        rewrite("A = [1 2 3; 4 5 6]", "A = [1 2 3; 4 5 7]")
        const changed = failure(() => read(before))
        const kept = read(second)
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        // F21: high becomes top in first_order
        const first = produce("first_order")
        rewrite("where I = (east, west), J = (pressure, temperature, flow), K = (low, high)", "where I = (east, west), J = (pressure, temperature, flow), K = (low, top)")
        const substituted = failure(() => read(first))
        // F22: first_order with three members of K
        const three = produce("first_order")
        rewrite("J = (pressure, temperature, flow), K = (low, high),\n        v = (1, 2), A = [1 2 3; 4 5 6], B = [10 0; 1 2; 0 1]",
            "J = (pressure, temperature, flow), K = (low, mid, high),\n        v = (1, 2), A = [1 2 3; 4 5 6], B = [10 0 0; 1 0 2; 0 0 1]")
        const resized = failure(() => read(three))
        // F19: a run that is not there
        const missing = failure(() => read("NoSuchRun"))
        return { changed, substituted, kept, resized, missing }
    },
    then({ changed, substituted, kept, resized, missing }) {
        String(changed).includes("E031")
        String(substituted).includes("E031")
        String(resized).includes("E031")
        JSON.stringify(kept) == JSON.stringify([[24, 14], [90, 32]])
        missing != null
    }
})
