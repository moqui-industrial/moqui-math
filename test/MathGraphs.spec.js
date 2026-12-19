/*
 * Algorithms on graphs (docs/Graphs.md), on the records. The graphs are small and every expected value is found by hand;
 * the comparison with every path of random graphs is in crates/math-engines/tests/graphs.rs.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
        call(S + "load#Math", { text: TOWN, persist: true })
        ec.entity.makeDataLoader().xmlText(DATA).load()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."
// the edges of test/math/shortest_path.math, two parallel roads from b to t and a place without roads
const TOWN = `graph GrTown "Places and roads"
  V = { s, a, b, t, island }
  s —road:4→ a,   s —road:1→ b —road:2→ a —road:5→ t
  b —road:8→ t,   b —ferry:8→ t
`
const graph = (id, type, extra) => `<moqui.math.Graph graphId="${id}" ${type ? `graphTypeEnumId="${type}"` : ""} ${extra || ""}/>`
const vertex = (g, v, extra) => `<moqui.math.GraphVertex graphVertexId="${g}_${v}" graphId="${g}" label="${v}" ${extra || ""}/>`
const edge = (g, u, v, extra) => `<moqui.math.GraphEdge graphEdgeId="${g}_${u}${v}" graphId="${g}" fromVertexId="${g}_${u}"
    toVertexId="${g}_${v}" ${extra || ""}/>`
const point = (id, values) => `<moqui.math.Vector vectorId="${id}" dimension="${values.length}"/>` + values.map((x, i) =>
    `<moqui.math.VectorComponent vectorComponentId="${id}_${i}" vectorId="${id}" dimensionIndex="${i}" realValue="${x}"/>`).join("")
// a rectangle of 3 by 4 whose roads go both ways, with the lengths of its sides
const CORNERS = { a: [0, 0], b: [3, 0], c: [3, 4], d: [0, 4] }
const DATA = `<entity-facade-xml type="seed">
${graph("GrLoss", "GtDirected", 'isWeighted="Y"')}${["a", "b", "c"].map(v => vertex("GrLoss", v)).join("")}
${edge("GrLoss", "a", "b", 'weight="1"')}${edge("GrLoss", "b", "c", 'weight="-3"')}${edge("GrLoss", "a", "c", 'weight="0"')}
${graph("GrLoop", "GtDAG", 'isWeighted="Y"')}${["a", "b", "c"].map(v => vertex("GrLoop", v)).join("")}
${edge("GrLoop", "a", "b", 'weight="1"')}${edge("GrLoop", "b", "c", 'weight="-3"')}${edge("GrLoop", "c", "a", 'weight="1"')}
${Object.entries(CORNERS).map(([v, p]) => point(`GrBox_${v}_P`, p)).join("")}
${graph("GrBox", "GtUndirectedSimple")}${Object.keys(CORNERS).map(v => vertex("GrBox", v, `positionVectorId="GrBox_${v}_P"`)).join("")}
${edge("GrBox", "a", "b", 'length="3"')}${edge("GrBox", "b", "c", 'length="4"')}${edge("GrBox", "c", "d", 'length="3"')}
${edge("GrBox", "a", "d", 'length="4"')}${edge("GrBox", "a", "c", 'length="6"')}
${graph("GrTime", "GtDirected")}${["a", "b", "c", "d"].map(v => vertex("GrTime", v, v == "d" ? 'statusId="MesWithdrawn"' : "")).join("")}
${edge("GrTime", "a", "b", 'thruDate="2020-01-01 00:00:00"')}${edge("GrTime", "b", "c", 'fromDate="2010-01-01 00:00:00"')}
${edge("GrTime", "c", "a", 'statusId="MesWithdrawn"')}${edge("GrTime", "c", "d")}
${graph("GrSilent")}${vertex("GrSilent", "a")}${vertex("GrSilent", "b")}${edge("GrSilent", "a", "b")}
${graph("GrTwice", "GtDirected")}${vertex("GrTwice", "a")}${vertex("GrTwice", "b")}${edge("GrTwice", "a", "b", 'isDirected="N"')}
${graph("GrHeavy", "GtDirected")}${vertex("GrHeavy", "a")}${vertex("GrHeavy", "b")}${vertex("GrHeavy", "c")}
${edge("GrHeavy", "a", "b", 'weight="7"')}${edge("GrHeavy", "b", "c")}
${graph("GrHyper", "GtHypergraph")}
</entity-facade-xml>`

const on = (service, graphId, extra) => call(S + service, Object.assign({ graphId }, extra || {}))
const refusal = fn => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return ""
}
const same = (a, b) => JSON.stringify(a) == JSON.stringify(b)
const edges = path => path.steps.map(s => s.graphEdgeId)

feature("the shortest path of the linear program is that of its graph", {
    when() {
        const ends = { fromVertexId: "GrTown_s", toVertexId: "GrTown_t" }
        return { of: ["dijkstra", "bellman_ford", undefined].map(algorithm => on("find#GraphPath", "GrTown", { ...ends, algorithm })),
            hops: on("find#GraphPath", "GrTown", { ...ends, weightBy: "edges" }),
            away: on("find#GraphPath", "GrTown", { ...ends, toVertexId: "GrTown_island" }),
            all: on("get#GraphDistances", "GrTown", { fromVertexId: "GrTown_s" }) }
    },
    then({ of, hops, away, all }) {
        of.every(p => p.isReachable && Number(p.distance) == 8 && p.weightBy == "weight")
        of.every(p => same(edges(p), ["GrTown_s_road_b", "GrTown_b_road_a", "GrTown_a_road_t"]))
        same(of[0].steps.map(s => [s.fromVertexId, s.toVertexId, Number(s.weight)]),
            [["GrTown_s", "GrTown_b", 1], ["GrTown_b", "GrTown_a", 2], ["GrTown_a", "GrTown_t", 5]])
        // three ways of two edges: the last edge whose id comes first
        Number(hops.distance) == 2
        same(edges(hops), ["GrTown_s_road_a", "GrTown_a_road_t"])
        away.isReachable === false
        away.distance == null && away.steps == null
        same(all.vertices.map(v => [v.graphVertexId, Number(v.distance), v.depth, v.graphEdgeId || ""]),
            [["GrTown_a", 3, 2, "GrTown_b_road_a"], ["GrTown_b", 1, 1, "GrTown_s_road_b"], ["GrTown_s", 0, 0, ""],
             ["GrTown_t", 8, 3, "GrTown_a_road_t"]])
    }
})

feature("negative weights are for Bellman and Ford, and a cycle of them for no one", {
    when() {
        const path = (g, algorithm) => on("find#GraphPath", g, { fromVertexId: `${g}_a`, toVertexId: `${g}_c`, algorithm })
        return { found: path("GrLoss", "bellman_ford"), dijkstra: refusal(() => path("GrLoss")),
            cycle: refusal(() => path("GrLoop", "bellman_ford")), other: refusal(() => path("GrLoss", "floyd")) }
    },
    then({ found, dijkstra, cycle, other }) {
        Number(found.distance) == -2
        same(edges(found), ["GrLoss_ab", "GrLoss_bc"])
        dijkstra.includes("GrLoss_bc")
        dijkstra.includes("bellman_ford")
        ["GrLoop_a", "GrLoop_b", "GrLoop_c"].every(v => cycle.includes(v))
        other.includes("floyd")
    }
})

feature("A* is led by the positions, and refuses an edge shorter than the straight line", {
    when() {
        const ends = { fromVertexId: "GrBox_a", toVertexId: "GrBox_c", algorithm: "a_star" }
        return { found: on("find#GraphPath", "GrBox", { ...ends, weightBy: "length" }),
            shorter: refusal(() => on("find#GraphPath", "GrBox", { ...ends, weightBy: "edges" })),
            nowhere: refusal(() => on("find#GraphPath", "GrTown", { fromVertexId: "GrTown_s", toVertexId: "GrTown_t", algorithm: "a_star" })),
            distances: refusal(() => on("get#GraphDistances", "GrBox", { fromVertexId: "GrBox_a", algorithm: "a_star" })) }
    },
    then({ found, shorter, nowhere, distances }) {
        Number(found.distance) == 6
        same(edges(found), ["GrBox_ac"])
        shorter.includes("GrBox_ab")
        nowhere.includes("GrTown_a")
        distances.includes("a_star")
    }
})

feature("structure, visits and forests", {
    when() {
        const visit = visitOrder => on("visit#Graph", "GrTown", { fromVertexId: "GrTown_s", visitOrder }).vertices
        return { town: on("get#GraphStructure", "GrTown"), loop: on("get#GraphStructure", "GrLoop"), box: on("get#GraphStructure", "GrBox"),
            wide: visit(), deep: visit("depth_first"), forest: on("get#GraphForest", "GrBox", { weightBy: "length" }),
            directed: refusal(() => on("get#GraphForest", "GrTown")) }
    },
    then({ town, loop, box, wide, deep, forest, directed }) {
        same([town.order, town.size, town.componentCount, town.strongComponentCount, town.isConnected], [5, 6, 2, 5, false])
        town.vertices.map(v => [v.degree, v.inDegree, v.outDegree].join(" ")).join("; ") == "3 2 1; 4 1 3; 0 0 0; 2 0 2; 3 3 0"
        const at = v => town.topologicalOrder.indexOf("GrTown_" + v)
        at("s") < at("b") && at("b") < at("a") && at("a") < at("t") && at("island") >= 0
        town.cycleEdges == null
        loop.topologicalOrder == null && same([...loop.cycleEdges].sort(), ["GrLoop_ab", "GrLoop_bc", "GrLoop_ca"])
        loop.strongComponentCount == 1
        box.isConnected && box.topologicalOrder == null && box.cycleEdges == null
        wide.map(v => v.graphVertexId.slice(7) + v.depth).join(" ") == "s0 a1 b1 t2"
        deep.map(v => v.graphVertexId.slice(7) + v.depth).join(" ") == "s0 a1 t2 b1"
        // 3 + 3 + 4, and of the two sides of 4 the first
        Number(forest.weight) == 10
        same(forest.edges, ["GrBox_ab", "GrBox_ad", "GrBox_cd"]) && forest.treeCount == 1
        directed.includes("GrTown_a_road_t")
    }
})

feature("the matrices of a graph, kept as its own", {
    when() {
        const get = (matrix, extra) => on("get#GraphMatrix", "GrTown", { matrix, ...(extra || {}) })
        const first = get("laplacian", { persist: true }), second = get("laplacian", { persist: true, weightBy: "edges" })
        const graphOf = ec.entity.find("moqui.math.Graph").condition("graphId", "GrTown").useCache(false).one()
        const stored = ec.entity.find("moqui.math.MatrixComponent").condition("matrixId", first.matrixId).useCache(false)
            .orderBy("rowIndex,colIndex").list().map(c => Number(c.realValue))
        return { adjacency: get("adjacency"), incidence: get("incidence"), degree: get("degree"), first, second,
            laplacianMatrixId: graphOf.laplacianMatrixId, stored, other: refusal(() => get("distance")) }
    },
    then({ adjacency, incidence, degree, first, second, laplacianMatrixId, stored, other }) {
        const rows = m => m.values.map(r => r.map(Number).join(" ")).join("; ")
        same(adjacency.rowVertices, ["a", "b", "island", "s", "t"].map(v => "GrTown_" + v))
        // the two ways from b to t add up
        rows(adjacency) == "0 0 0 0 5; 2 0 0 0 16; 0 0 0 0 0; 4 1 0 0 0; 0 0 0 0 0"
        rows(degree) == "5 0 0 0 0; 0 18 0 0 0; 0 0 0 0 0; 0 0 0 5 0; 0 0 0 0 0"
        rows(first) == "5 0 0 0 -5; -2 18 0 0 -16; 0 0 0 0 0; -4 -1 0 5 0; 0 0 0 0 0"
        incidence.columnEdges.length == 6
        rows(incidence) == "-1 0 1 0 1 0; 0 -1 -1 -1 0 1; 0 0 0 0 0 0; 0 0 0 0 -1 -1; 1 1 0 1 0 0"
        // the same record, with the new values
        second.matrixId == first.matrixId && laplacianMatrixId == first.matrixId
        stored.join(" ") == "1 0 0 0 -1 -1 3 0 0 -2 0 0 0 0 0 -1 -1 0 2 0 0 0 0 0 0"
        other.includes("distance")
    }
})

feature("what the records do not say is asked, and what does not hold is left out", {
    when() {
        const size = validDate => {
            const s = on("get#GraphStructure", "GrTime", { validDate })
            return [s.order, s.size]
        }
        const heavy = weightBy => on("find#GraphPath", "GrHeavy", { fromVertexId: "GrHeavy_a", toVertexId: "GrHeavy_c", weightBy })
        return { now: size(), before: size("2015-06-01 00:00:00"), early: size("2005-06-01 00:00:00"),
            silent: refusal(() => on("get#GraphStructure", "GrSilent")), twice: refusal(() => on("get#GraphStructure", "GrTwice")),
            hyper: refusal(() => on("get#GraphStructure", "GrHyper")), missing: refusal(() => on("get#GraphStructure", "GrNone")),
            unsaid: refusal(() => heavy()), partial: refusal(() => heavy("weight")), counted: Number(heavy("edges").distance),
            stranger: refusal(() => on("visit#Graph", "GrTown", { fromVertexId: "GrBox_a" })) }
    },
    then(r) {
        same([r.now, r.before, r.early], [[3, 1], [3, 2], [3, 1]])
        r.silent.includes("GrSilent_ab")
        r.twice.includes("GrTwice_ab")
        r.hyper.includes("GrHyper")
        r.missing.includes("GrNone")
        r.unsaid.includes("weightBy")
        r.partial.includes("GrHeavy_bc")
        r.counted == 2
        r.stranger.includes("GrBox_a")
    }
})

feature("the algorithms ask for the permission to run", {
    when() {
        login("joe@public.com")
        const services = ["get#GraphStructure", "get#GraphForest", "get#GraphMatrix"]
        return { refusals: services.map(s => refusal(() => on(s, "GrTown"))) }
    },
    then({ refusals }) {
        refusals.every(r => r.includes("MATH_MODEL_RUN"))
    }
})
