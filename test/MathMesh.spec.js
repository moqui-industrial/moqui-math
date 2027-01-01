/*
 * The oriented incidence of a mesh from its records (Language.md 8.16, docs/Meshes.md, NotationPlan N4 6.1): two cells
 * and three faces whose ids are shuffled, so that the order of the rows is not the order along the line; the balance of
 * finite volumes on the matrix read back; the refusals with the pair of cells; a group; and a graph read as a mesh of
 * dimension 1, whose boundary is get#GraphMatrix's incidence and balances the shortest path of test/math/shortest_path.math.
 * Every expected value is by hand; ∂∂ = 0 on a triangle and a tetrahedron is in crates/math-engines/src/cells.rs.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
        ec.entity.makeDataLoader().xmlText(DATA).load()
        call(S + "load#Math", { text: TOWN, persist: true, replace: true })
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."
const cell = (mesh, id, dimension) => `<moqui.math.MeshKCell meshKCellId="${mesh}_${id}" meshId="${mesh}" dimension="${dimension}"/>`
const inc = (mesh, h, l, o) => `<moqui.math.MeshKCellIncidence higherCellId="${mesh}_${h}" lowerCellId="${mesh}_${l}"${o ? ` orientation="${o}"` : ""}/>`
const mesh = id => `<moqui.math.Graph graphId="${id}"/><moqui.math.Mesh meshId="${id}" graphId="${id}"/>`
// L is q and R is b, the faces left, internal and right are y, d and k: the ids sort R before L, and d, k, y
const DATA = `<entity-facade-xml type="seed">
${mesh("MsTwo")}${cell("MsTwo", "q", 3)}${cell("MsTwo", "b", 3)}${cell("MsTwo", "y", 2)}${cell("MsTwo", "d", 2)}${cell("MsTwo", "k", 2)}
${inc("MsTwo", "b", "k", "Y")}${inc("MsTwo", "q", "d", "Y")}${inc("MsTwo", "b", "d", "N")}${inc("MsTwo", "q", "y", "N")}
<moqui.math.MeshGroup meshGroupId="MsTwo_left" meshId="MsTwo"/>
${["q", "y", "d"].map(c => `<moqui.math.MeshGroupMember meshGroupId="MsTwo_left" meshKCellId="MsTwo_${c}"/>`).join("")}
${mesh("MsNone")}${cell("MsNone", "c", 3)}${cell("MsNone", "f", 2)}${inc("MsNone", "c", "f", "")}
${mesh("MsSkip")}${cell("MsSkip", "c", 3)}${cell("MsSkip", "e", 1)}${inc("MsSkip", "c", "e", "Y")}
${mesh("MsAbroad")}${cell("MsAbroad", "c", 3)}<moqui.math.MeshKCellIncidence higherCellId="MsAbroad_c" lowerCellId="MsTwo_y" orientation="Y"/>
<moqui.math.MeshGroup meshGroupId="MsAbroad_all" meshId="MsAbroad"/>
${mesh("MsWide")}${cell("MsWide", "c", 3)}${["y", "d", "k"].map(f => `<moqui.math.MeshKCellIncidence higherCellId="MsWide_c" lowerCellId="MsTwo_${f}" orientation="Y"/>`).join("")}
</entity-facade-xml>`

// the places and roads of test/math/shortest_path.math, with a second road from b to t
const TOWN = `graph MsTown "Places and roads"
  V = { s, a, b, t }
  s —road:4→ a,   s —road:1→ b —road:2→ a —road:5→ t
  b —road:8→ t,   b —ferry:8→ t
`

const BALANCE = `definition MsBalance "storage + outward flux − source, by cell" : LinearAlgebra
  let C, F be sets
  let B ∈ ℝ^{C×F}, q ∈ ℝ^F, m ∈ ℝ^C, s ∈ ℝ^C
  r ≔ m + B q − s

model ms_balance ≔ MsBalance
`

const on = (meshId, extra) => call(S + "get#MeshMatrix", Object.assign({ meshId }, extra || {}))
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

feature("two cells and three faces give the rows by hand, in the order of the ids, and balance", {
    when() {
        const b = on("MsTwo", { higherDimension: 3, matrix: "coboundary" })
        const d = on("MsTwo", { higherDimension: 3 })
        const elements = on("MsTwo", { higherDimension: 3, matrix: "coboundary", format: "elements" })
        // the flux of each face by its id: internal 2.25, the boundaries 2
        const flux = { MsTwo_y: 2, MsTwo_d: 2.25, MsTwo_k: 2 }
        const run = call(S + "run#MathModel", { text: BALANCE, outputs: ["r"],
            inputs: { C: b.rowCells, F: b.columnCells, B: b.values, q: b.columnCells.map(f => flux[f]), m: [0, 0], s: [0, 0] } })
        return { b, d, elements, r: run.results.r }
    },
    then({ b, d, elements, r }) {
        same(b.rowCells, ["MsTwo_b", "MsTwo_q"])
        same(b.columnCells, ["MsTwo_d", "MsTwo_k", "MsTwo_y"])
        // R: −1 at the internal face, +1 at the right one; L: +1 at the internal face, −1 at the left one
        same(b.values, [[-1, 1, 0], [1, 0, -1]])
        b.elementCount == 4
        same(d.rowCells, b.columnCells) && same(d.columnCells, b.rowCells)
        same(d.values, [[-1, 1], [1, 0], [0, -1]])
        same(elements.elements, [[0, 0, -1], [0, 1, 1], [1, 0, 1], [1, 2, -1]])
        elements.values == null
        // R loses 0.25 to L through the internal face, L gains it: the sum is 0, each cell sees it
        same(r, [-0.25, 0.25])
    }
})

feature("an incidence that is not an oriented one is refused with its pair of cells", {
    when() {
        return {
            none: refusal(() => on("MsNone", { higherDimension: 3 })),
            skip: refusal(() => on("MsSkip", { higherDimension: 3 })),
            abroad: refusal(() => on("MsAbroad", { higherDimension: 3 })),
            zero: refusal(() => on("MsTwo", { higherDimension: 0 })),
            group: refusal(() => on("MsTwo", { higherDimension: 3, meshGroupId: "MsAbroad_all" })),
            word: refusal(() => on("MsTwo", { higherDimension: 3, matrix: "laplacian" })),
            persistElements: refusal(() => on("MsTwo", { higherDimension: 3, format: "elements", persist: true }))
        }
    },
    then({ none, skip, abroad, zero, group, word, persistElements }) {
        none.includes("MsNone_c → MsNone_f") && none.includes("(none)")
        skip.includes("MsSkip_c → MsSkip_e") && skip.includes("dimension 1")
        abroad.includes("MsAbroad_c → MsTwo_y") && abroad.includes("not a cell of this mesh")
        zero.includes("k = 1")
        group.includes("MsAbroad_all") && group.includes("MsAbroad")
        word.includes("boundary, coboundary")
        persistElements.includes("format dense")
    }
})

feature("the size is checked from the counts of the records, before they are read", {
    when() {
        const limit = (bytes, f) => withConf("moqui-math@max-tensor-bytes", String(bytes), f)
        return {
            // 5 cells of 24 bytes each: 120 over 100, refused before a cell is read
            cells: limit(100, () => refusal(() => on("MsTwo", { higherDimension: 3 }))),
            // 1 cell (24) fits in 50, its 3 incidences (72) do not: refused before they are read, where reading them
            // would refuse them as cells of another mesh
            incidences: limit(50, () => refusal(() => on("MsWide", { higherDimension: 3 }))),
            read: limit(50, () => refusal(() => on("MsWide", { higherDimension: 3, format: "elements" }))),
            wide: refusal(() => on("MsWide", { higherDimension: 3 })),
            fits: limit(1000, () => on("MsTwo", { higherDimension: 3, matrix: "coboundary", format: "elements" }))
        }
    },
    then({ cells, incidences, read, wide, fits }) {
        cells.includes("its 5 cells take at least 120 bytes, over the 100 of max-tensor-bytes")
        incidences.includes("its 3 elements take 72 bytes, over the 50 of max-tensor-bytes")
        !incidences.includes("not a cell of this mesh")
        read.includes("72 bytes")
        wide.includes("not a cell of this mesh")
        fits.elementCount == 4
    }
})

feature("a group keeps its members and the incidences between them; persist writes the Matrix", {
    when() {
        const left = on("MsTwo", { higherDimension: 3, matrix: "coboundary", meshGroupId: "MsTwo_left" })
        const written = on("MsTwo", { higherDimension: 3, matrix: "coboundary", persist: true })
        const matrix = ec.entity.find("moqui.math.Matrix").condition("matrixId", written.matrixId).useCache(false).one()
        return { left, written, matrix }
    },
    then({ left, written, matrix }) {
        same(left.rowCells, ["MsTwo_q"]) && same(left.columnCells, ["MsTwo_d", "MsTwo_y"])
        same(left.values, [[1, -1]])
        Boolean(written.matrixId)
        matrix.rows == 2 && matrix.cols == 3
        matrix.symbol == "δ_2"
    }
})

feature("a graph read as a mesh of dimension 1 has get#GraphMatrix's incidence as its boundary", {
    when() {
        // a 0-cell for each place and a 1-cell for each road, N at its start and Y at its end
        const vertices = ec.entity.find("moqui.math.GraphVertex").condition("graphId", "MsTown").useCache(false).list()
        const edges = ec.entity.find("moqui.math.GraphEdge").condition("graphId", "MsTown").useCache(false).list()
        const v = id => "MsTownMesh_v_" + id
        const e = id => "MsTownMesh_e_" + id
        const rows = [`<moqui.math.Mesh meshId="MsTownMesh" graphId="MsTown"/>`]
        for (const x of vertices) rows.push(`<moqui.math.MeshKCell meshKCellId="${v(x.graphVertexId)}" meshId="MsTownMesh" dimension="0"/>`,
            `<moqui.math.MeshKCellVertex meshKCellId="${v(x.graphVertexId)}" graphVertexId="${x.graphVertexId}"/>`)
        for (const x of edges) rows.push(`<moqui.math.MeshKCell meshKCellId="${e(x.graphEdgeId)}" meshId="MsTownMesh" dimension="1"/>`,
            `<moqui.math.MeshKCellEdge meshKCellId="${e(x.graphEdgeId)}" graphEdgeId="${x.graphEdgeId}"/>`,
            `<moqui.math.MeshKCellIncidence higherCellId="${e(x.graphEdgeId)}" lowerCellId="${v(x.fromVertexId)}" orientation="N"/>`,
            `<moqui.math.MeshKCellIncidence higherCellId="${e(x.graphEdgeId)}" lowerCellId="${v(x.toVertexId)}" orientation="Y"/>`)
        ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed">${rows.join("")}</entity-facade-xml>`).load()
        const graph = call(S + "get#GraphMatrix", { graphId: "MsTown", matrix: "incidence" })
        const boundary = on("MsTownMesh", { higherDimension: 1 })
        // the cells back to the vertices and edges they are, through MeshKCellVertex and MeshKCellEdge
        const vertexOf = c => ec.entity.find("moqui.math.MeshKCellVertex").condition("meshKCellId", c).useCache(false).one().graphVertexId
        const edgeOf = c => ec.entity.find("moqui.math.MeshKCellEdge").condition("meshKCellId", c).useCache(false).one().graphEdgeId
        const rowsBy = boundary.rowCells.map(vertexOf), columnsBy = boundary.columnCells.map(edgeOf)
        const element = (vertex, edge) => boundary.values[rowsBy.indexOf(vertex)][columnsBy.indexOf(edge)]
        let differences = 0
        graph.rowVertices.forEach((vertex, i) => graph.columnEdges.forEach((edge, j) => {
            if (graph.values[i][j] != element(vertex, edge)) differences++
        }))
        // the shortest path s → b → a → t, 8, as a flow of 1 on its roads
        const on_path = x => [["s", "b"], ["b", "a"], ["a", "t"]].some(([f, t]) => x.fromVertexId == "MsTown_" + f && x.toVertexId == "MsTown_" + t)
        const flow = columnsBy.map(id => on_path(edges.find(x => x.graphEdgeId == id)) ? 1 : 0)
        const balance = {}
        rowsBy.forEach((vertex, i) => balance[vertex] = boundary.values[i].reduce((sum, b, j) => sum + b * flow[j], 0))
        const cost = columnsBy.reduce((sum, id, j) => sum + flow[j] * edges.find(x => x.graphEdgeId == id).weight, 0)
        return { graph, boundary, differences, balance, cost }
    },
    then({ graph, boundary, differences, balance, cost }) {
        boundary.rowCells.length == 4 && boundary.columnCells.length == 6
        graph.rowVertices.length == 4 && graph.columnEdges.length == 6
        differences == 0
        // ∂ x: −1 where the path leaves s, +1 where it arrives at t, 0 at the places it passes
        balance.MsTown_s == -1 && balance.MsTown_t == 1 && balance.MsTown_a == 0 && balance.MsTown_b == 0
        cost == 8
    }
})

feature("a Matrix written from a mesh keeps the records it was made from; a cell replaced afterwards is the next call's (R022, R025)", {
    when() {
        ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed">${mesh("MsRe")}${cell("MsRe", "c", 3)}${cell("MsRe", "a", 2)}${cell("MsRe", "b", 2)}
${inc("MsRe", "c", "a", "Y")}${inc("MsRe", "c", "b", "N")}</entity-facade-xml>`).load()
        const values = id => {
            const m = ec.entity.find("moqui.math.Matrix").condition("matrixId", id).useCache(false).one()
            const cs = ec.entity.find("moqui.math.MatrixComponent").condition("matrixId", id).orderBy("rowIndex,colIndex").useCache(false).list()
            return { description: m.description, values: cs.map(c => c.realValue) }
        }
        const first = on("MsRe", { higherDimension: 3, persist: true })
        // the face b replaced by e, oriented the other way
        ec.entity.find("moqui.math.MeshKCellIncidence").condition("higherCellId", "MsRe_c").condition("lowerCellId", "MsRe_b").deleteAll()
        ec.entity.find("moqui.math.MeshKCell").condition("meshKCellId", "MsRe_b").deleteAll()
        ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed">${cell("MsRe", "e", 2)}${inc("MsRe", "c", "e", "Y")}</entity-facade-xml>`).load()
        const now = on("MsRe", { higherDimension: 3 })
        const second = on("MsRe", { higherDimension: 3, persist: true })
        return { first, second, now, before: values(first.matrixId), after: values(second.matrixId) }
    },
    then({ first, second, now, before, after }) {
        same(first.rowCells, ["MsRe_a", "MsRe_b"]) && same(first.values, [[1], [-1]])
        same(now.rowCells, ["MsRe_a", "MsRe_e"]) && same(now.values, [[1], [1]])
        first.matrixId != second.matrixId
        // the first Matrix is still the matrix of the records it was made from, and says which they were
        same(before.values, [1, -1]) && before.description == "∂_3 of the mesh MsRe; rows MsRe_a, MsRe_b; columns MsRe_c"
        same(after.values, [1, 1]) && after.description == "∂_3 of the mesh MsRe; rows MsRe_a, MsRe_e; columns MsRe_c"
    }
})
