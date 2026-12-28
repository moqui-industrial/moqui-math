/*
 * Audit plan R2, R020 (Language.md 11.1, 8.3, 11.7; docs/Graphs.md): a stored result keeps what its rows and columns
 * are when its model is rewritten; a matrix gets no space from its size; a connection says which axes it checked by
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

// the members of a frozen order, by sequenceNum
const ordered = (group) => all("moqui.basic.EnumGroupMember", "enumGroupEnumId", group, "sequenceNum")
    .map((m) => one("moqui.basic.Enumeration", "enumId", m.enumId).enumCode)

// a stored result read from the records alone: its axes (frozen group, members) and its values by member names
const stored = (runId, symbol) => {
    const run = one("moqui.math.MathModelRun", "mathModelRunId", runId)
    const id = JSON.parse(run.results)[symbol].tensorId
    const tensor = one("moqui.math.Tensor", "tensorId", id)
    // the sets of its axes from its indexing system (Language.md 8.3), the symbol from the set's type, never a label
    const system = tensor.coordinateSystemId ? one("moqui.math.CoordinateSystem", "coordinateSystemId", tensor.coordinateSystemId) : null
    const indexed = system ? all("moqui.math.CoordinateSystemAxis", "coordinateSystemId", system.coordinateSystemId, "axisIndex") : []
    const axes = all("moqui.math.TensorAxis", "tensorId", id, "axisIndex").map((a, k) => {
        const x = indexed[k]
        const group = x && x.indexEnumGroupId
        return {
            purpose: a.purposeEnumId, kind: x && x.axisTypeEnumId, size: Number(a.axisSize), group,
            label: x && x.indexEnumTypeId ? one("moqui.basic.EnumerationType", "enumTypeId", x.indexEnumTypeId).description : null,
            members: group ? ordered(group) : null,
            // the reference TensorAxis still carries until TensorAxisPlan.md A6, to be the same
            legacy: a.refPkPrimaryValue || null
        }
    })
    const shape = axes.map((a) => a.size)
    const values = {}
    for (const e of all("moqui.math.TensorElement", "tensorId", id, "linearIndex")) {
        let rest = Number(e.linearIndex)
        const names = []
        for (let k = shape.length - 1; k >= 0; k--) {
            names.unshift(axes[k].members[rest % shape[k]])
            rest = Math.floor(rest / shape[k])
        }
        values[names.join("|")] = Number(e.realValue)
    }
    return { tensor, axes, values }
}

feature("a stored result keeps the order of its run's members after its model is written again in another order", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        const before = call(S + "run#MathModel", { mathModelId: "first_order", outputs: ["P", "T"] }).mathModelRunId
        call(S + "load#Math", { text: REORDERED, persist: true, replace: true })
        const after = call(S + "run#MathModel", { mathModelId: "first_order", outputs: ["P", "T"] }).mathModelRunId
        const again = call(S + "run#MathModel", { mathModelId: "first_order", outputs: ["T"] }).mathModelRunId
        return {
            old: stored(before, "T"), oldP: stored(before, "P"), now: stored(after, "T"), nowP: stored(after, "P"),
            again: stored(again, "T")
        }
    },
    then({ old, oldP, now, nowP, again }) {
        // the run before the rewrite still names its members as it had them
        JSON.stringify(old.axes.map((a) => a.members)) == JSON.stringify([["east", "west"], ["pressure", "temperature", "flow"], ["low", "high"]])
        JSON.stringify(now.axes[1].members) == JSON.stringify(["flow", "pressure", "temperature"])
        old.axes.every((a) => a.purpose == "TapIndexSet" && a.group.startsWith("MathSet_"))
        old.tensor.coordinateSystemId == old.tensor.tensorId + "_ix"
        old.axes.every((a) => a.kind == "CsatSet" && a.group == a.legacy)
        now.axes.every((a) => a.kind == "CsatSet" && a.group == a.legacy)
        JSON.stringify(old.axes.map((a) => a.label)) == JSON.stringify(["I", "J", "K"])
        // another order is another group; the same order is the same group; I and K did not change
        old.axes[1].group != now.axes[1].group && again.axes[1].group == now.axes[1].group
        old.axes[0].group == now.axes[0].group && old.axes[2].group == now.axes[2].group
        // by member, the two runs agree element by element
        old.values["west|flow|high"] == 121 && now.values["west|flow|high"] == 121
        Object.keys(old.values).length == 12 && Object.keys(old.values).every((k) => old.values[k] == now.values[k])
        oldP.values["east|low"] == 12 && oldP.values["east|high"] == 7 && oldP.values["west|low"] == 45 && oldP.values["west|high"] == 16
        Object.keys(oldP.values).every((k) => oldP.values[k] == nowP.values[k])
        // a result is not tied to a record of the definition: the replace above went through
        old.tensor.parentTensorId == null && old.tensor.symbol == "T"
    }
})

// a set of its own, so that the order this feature tampers with is no other spec's
const PROBE = `definition FrozenProbe "twice a vector on a set" : LinearAlgebra, Analysis
  let S be an ordered set
  let u ∈ ℝ^S
  w ≔ 2 · u

model frozen_probe ≔ FrozenProbe solved by Direct
  where S = (x, y), u = (1, 2)
`

feature("a frozen order is never changed: an update or a delete is E039, a member added is E039 at the next run, which stores nothing", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: PROBE, persist: true, replace: true })
        const first = call(S + "run#MathModel", { mathModelId: "frozen_probe", outputs: ["w"] })
        const read = stored(first.mathModelRunId, "w")
        const group = read.axes[0].group
        const member = all("moqui.basic.EnumGroupMember", "enumGroupEnumId", group, "sequenceNum")[0]
        const update = failure(() => {
            const m = ec.entity.find("moqui.basic.EnumGroupMember").condition("enumGroupEnumId", group)
                .condition("enumId", member.enumId).useCache(false).one()
            m.sequenceNum = 9
            m.update()
        })
        const remove = failure(() => ec.entity.find("moqui.basic.EnumGroupMember").condition("enumGroupEnumId", group)
            .condition("enumId", member.enumId).deleteAll())
        const rename = failure(() => {
            const g = one("moqui.basic.Enumeration", "enumId", group)
            g.description = "another"
            g.update()
        })
        const unchanged = ordered(group)
        const outputs = () => ec.entity.find("moqui.math.MathModelData").condition("mathModelId", "frozen_probe")
            .condition("generatedByRunId", "is-not-null", null).useCache(false).count()
        // a member added is not refused when written; the next run that needs the order finds it changed
        ec.entity.makeValue("moqui.basic.EnumGroupMember").setAll({ enumGroupEnumId: group, enumId: "DimX", sequenceNum: 3 }).create()
        const outputsBefore = outputs()
        const later = failure(() => call(S + "run#MathModel", { mathModelId: "frozen_probe", outputs: ["w"] }))
        return { w: first.results.w, read, update, remove, rename, unchanged, later, outputsBefore, outputsAfter: outputs(), group }
    },
    then({ w, read, update, remove, rename, unchanged, later, outputsBefore, outputsAfter, group }) {
        JSON.stringify(w) == JSON.stringify([2, 4]) && read.values.x == 2 && read.values.y == 4
        String(update).includes("E039") && String(update).includes(group)
        String(remove).includes("E039")
        String(rename).includes("E039")
        JSON.stringify(unchanged) == JSON.stringify(["x", "y"])
        String(later).includes("E039") && String(later).includes("it has other members now")
        outputsAfter == outputsBefore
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
        declared.domainSpaceEnumId == null && declared.codomainSpaceEnumId == null && Number(declared.rows) == 3
        result.domainSpaceEnumId == null && result.codomainSpaceEnumId == null && Number(result.rows) == 3 && Number(result.cols) == 2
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
        written.symbol == "A" && written.domainSpaceEnumId == null && written.codomainSpaceEnumId == null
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
