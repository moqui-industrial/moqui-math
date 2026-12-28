/*
 * A matrix of a graph is valid for the vertices and edges it was computed from (docs/Graphs.md, Validity). Whoever
 * changes them takes the matrices away with invalidate#GraphMatrices: no rule does it on its own. The Matrix records
 * stay. get#GraphMatrix computes from the graph as it is. FrozenRemovalPlan.md B4.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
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
const MATRICES = ["adjacencyMatrixId", "incidenceMatrixId", "degreeMatrixId", "laplacianMatrixId"]
const WORDS = { adjacencyMatrixId: "adjacency", incidenceMatrixId: "incidence", degreeMatrixId: "degree", laplacianMatrixId: "laplacian" }

function clear(g) {
    for (const e of ["moqui.math.GraphEdge", "moqui.math.GraphVertex"]) ec.entity.find(e).condition("graphId", g).deleteAll()
    ec.entity.find("moqui.math.Graph").condition("graphId", g).deleteAll()
}
// a path of n vertices, g_0 — g_1 — … — g_{n−1}
function path(g, n) {
    clear(g)
    let xml = `<moqui.math.Graph graphId="${g}"/>`
    for (let i = 0; i < n; i++) xml += `<moqui.math.GraphVertex graphVertexId="${g}_${i}" graphId="${g}" label="v${i}"/>`
    for (let i = 1; i < n; i++) xml += `<moqui.math.GraphEdge graphEdgeId="${g}_e${i}" graphId="${g}" fromVertexId="${g}_${i - 1}" toVertexId="${g}_${i}" isDirected="N"/>`
    ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed">${xml}</entity-facade-xml>`).load()
}
const header = (g) => ec.entity.find("moqui.math.Graph").condition("graphId", g).useCache(false).one()
const named = (g) => { const h = header(g); return Object.fromEntries(MATRICES.map(f => [f, h.get(f) || null])) }
function materialize(g) {
    for (const f of MATRICES) call(S + "get#GraphMatrix", { graphId: g, matrix: WORDS[f], persist: true })
    return named(g)
}
const invalidate = (g, matrices) => call(S + "invalidate#GraphMatrices", matrices ? { graphId: g, matrices } : { graphId: g }).cleared
const matrixExists = (id) => ec.entity.find("moqui.math.Matrix").condition("matrixId", id).useCache(false).count() == 1
const edge = (g, id, from, to) => ec.entity.makeValue("moqui.math.GraphEdge").setAll({ graphEdgeId: id, graphId: g, fromVertexId: from, toVertexId: to, isDirected: "N" }).create()

feature("an edge written changes no matrix of its own: the writer takes all four away with invalidate#GraphMatrices, the Matrix records kept", {
    when() {
        path("GvAll", 3)
        const before = materialize("GvAll")
        edge("GvAll", "GvAll_x", "GvAll_0", "GvAll_2")
        const written = named("GvAll")
        const cleared = invalidate("GvAll")
        return { before, written, cleared, after: named("GvAll") }
    },
    then({ before, written, cleared, after }) {
        MATRICES.every(f => before[f] != null)
        JSON.stringify(written) == JSON.stringify(before)
        JSON.stringify(cleared) == JSON.stringify(MATRICES)
        MATRICES.every(f => after[f] == null)
        MATRICES.every(f => matrixExists(before[f]))
    }
})

feature("the matrices named are taken away alone; a graph that names none of them is not written", {
    when() {
        path("GvSome", 3)
        const before = materialize("GvSome")
        const first = invalidate("GvSome", ["incidence", "laplacian"])
        const after = named("GvSome")
        const stamp = String(header("GvSome").get("lastUpdatedStamp"))
        const second = invalidate("GvSome", ["incidence"])
        return { before, first, after, second, same: String(header("GvSome").get("lastUpdatedStamp")) == stamp }
    },
    then({ before, first, after, second, same }) {
        JSON.stringify(first) == JSON.stringify(["incidenceMatrixId", "laplacianMatrixId"])
        after.incidenceMatrixId == null && after.laplacianMatrixId == null
        after.adjacencyMatrixId == before.adjacencyMatrixId && after.degreeMatrixId == before.degreeMatrixId
        JSON.stringify(second) == "[]" && same
    }
})

feature("a matrix that is not one of the four, or a graph that is not there, is refused", {
    when() {
        path("GvWords", 2)
        return {
            word: failure(() => invalidate("GvWords", ["distance"])),
            graph: failure(() => invalidate("GvNoSuchGraph")),
        }
    },
    then({ word, graph }) {
        word.includes("matrices is distance: it must be one of adjacency, incidence, degree, laplacian")
        graph.includes("GvNoSuchGraph not found")
    }
})

feature("an invalidation in a transaction that rolls back leaves the matrices named", {
    when() {
        path("GvBack", 3)
        const before = materialize("GvBack")
        const failed = failure(() => ec.transaction.runRequireNew(10, "an invalidation rolled back", () => {
            invalidate("GvBack")
            throw new Error("rolled back on purpose")
        }))
        return { before, failed, after: named("GvBack") }
    },
    then({ before, failed, after }) {
        String(failed).includes("rolled back on purpose")
        JSON.stringify(after) == JSON.stringify(before)
    }
})

feature("get#GraphMatrix computes from the graph as it is, whatever matrix the graph still names; with persist it names the new one", {
    when() {
        path("GvNow", 3)
        const before = materialize("GvNow")
        edge("GvNow", "GvNow_x", "GvNow_0", "GvNow_2")
        const computed = call(S + "get#GraphMatrix", { graphId: "GvNow", matrix: "incidence" })
        const stored = call(S + "get#GraphMatrix", { graphId: "GvNow", matrix: "incidence", persist: true })
        return { before, edges: computed.columnEdges, stored, after: named("GvNow") }
    },
    then({ before, edges, stored, after }) {
        edges.length == 3 && edges.includes("GvNow_x")
        after.incidenceMatrixId == stored.matrixId
        Number(ec.entity.find("moqui.math.Matrix").condition("matrixId", after.incidenceMatrixId).useCache(false).one().cols) == 3
    }
})

feature("a matrix written and taken away in one transaction stays taken away: get#GraphMatrix and invalidate#GraphMatrices lock the graph", {
    when() {
        path("GvLock", 3)
        ec.transaction.runRequireNew(10, "a matrix, an edge, its invalidation", () => {
            call(S + "get#GraphMatrix", { graphId: "GvLock", matrix: "incidence", persist: true })
            edge("GvLock", "GvLock_x", "GvLock_0", "GvLock_2")
            invalidate("GvLock")
        })
        return { after: named("GvLock") }
    },
    then({ after }) {
        after.incidenceMatrixId == null
    }
})

feature("the cost the contract leaves to the writer: one invalidation against computing a matrix again on a graph of 2000 vertices", {
    when() {
        const n = 2000
        path("GvCost", n)
        // the four names on one small matrix: what is measured is the invalidation, not the writing of 4 · n² components
        ec.entity.find("moqui.math.Matrix").condition("matrixId", "GvCostM").deleteAll()
        ec.entity.makeValue("moqui.math.Matrix").setAll({ matrixId: "GvCostM", rows: 1, cols: 1, matrixTypeEnumId: "MtDense" }).create()
        const h = header("GvCost")
        for (const f of MATRICES) h.set(f, "GvCostM")
        h.update()
        let start = Date.now()
        invalidate("GvCost")
        const invalidation = Date.now() - start
        start = Date.now()
        call(S + "get#GraphMatrix", { graphId: "GvCost", matrix: "laplacian" })
        const recompute = Date.now() - start
        ec.logger.warn(`B4 cost: invalidate#GraphMatrices ${invalidation} ms, the Laplacian of ${n} vertices computed again ${recompute} ms`)
        return { invalidation, recompute, after: named("GvCost") }
    },
    then({ invalidation, recompute, after }) {
        MATRICES.every(f => after[f] == null) && matrixExists("GvCostM")
        invalidation >= 0 && recompute >= 0
    }
})
