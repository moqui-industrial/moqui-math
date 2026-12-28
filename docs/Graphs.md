# Algorithms on graphs

A `Graph` is its `GraphVertex` and `GraphEdge` records: a network of devices, the steps of a process, the roads between
some places. The services here compute on them: visits, shortest paths, components, orders, forests and matrices. They
are in `moqui.math.MathServices` and need the permission `MATH_MODEL_RUN`; only `get#GraphMatrix` writes, with
`persist=true`, which needs `MATH_MODEL_EDIT`.

| Service | Gives |
| --- | --- |
| `get#GraphStructure` | The degrees, the components, the strong components, and an order of the vertices or a cycle |
| `visit#Graph` | The vertices reached from one, breadth first or depth first |
| `find#GraphPath` | The shortest path between two vertices |
| `get#GraphDistances` | The distances from one vertex to all those it reaches |
| `get#GraphForest` | The edges that join the vertices with the least weight |
| `get#GraphMatrix` | The adjacency, incidence, degree or Laplacian matrix |

```text
graph Town "Places and roads"
  V = { s, a, b, t }
  s —road:4→ a,   s —road:1→ b —road:2→ a —road:5→ t,   b —road:8→ t
```

```js
const path = ec.service.sync().name("moqui.math.MathServices.find#GraphPath")
    .parameters({ graphId: "Town", fromVertexId: "Town_s", toVertexId: "Town_t" }).call()
path.distance  // 8
path.steps     // [{graphEdgeId: "Town_s_road_b", fromVertexId: "Town_s", toVertexId: "Town_b", weight: 1}, …]
```

The same problem as a linear program is `test/math/shortest_path.math`. The text of a graph is in `Language.md` 8.9.

## Which graph is read

- **Identity.** Vertices and edges are their ids, in the answers too. Their order is that of the ids, since a graph has
  no order of its own. Another name can change which of two equal paths is given, never a distance or a count.
- **Parallel edges** stay apart. **Isolated vertices** are part of the graph: they are components of one vertex, rows of
  0 of the matrices.
- **Direction.** An edge has a direction when its `isDirected` is `Y`, its type `GetDirected`, or its graph of type
  `GtDirected` or one below it; none when they are `N`, `GetUndirected`, `GtUndirected` or one below it. What is given
  must agree, and one at least must be given: anything else is refused. In a `GtMixed` graph each edge says its own. An
  edge without a direction can be gone both ways.
- **Weights.** `weightBy` is `weight` or `length`, the field of the edges, or `edges`, where each counts 1. Without it:
  `weight` if the graph has `isWeighted` `Y`, else `edges`. A graph whose edges have weights and that does not say
  `isWeighted` is refused until the call says which. An edge without the field asked for is refused.
- **Time.** A vertex or an edge that is withdrawn (`MesWithdrawn`), or that does not hold at `validDate` (now, without
  it), is left out, and an edge goes with its vertices.
- A hypergraph is refused.

## Structure

`degree` counts the ends of edges at the vertex, so that a loop counts two, and `inDegree` and `outDegree` the edges with
a direction. `component` numbers the parts that hold together whatever the direction of the edges, and
`strongComponent` those in which each vertex is reached from every other. Both start from 0 in the order of the vertices.

When all the edges have a direction there is also `topologicalOrder`, in which each goes from an earlier vertex to a
later one, or, when there is none, `cycleEdges`, the edges of a cycle.

## Shortest paths

| `algorithm` | Weights | |
| --- | --- | --- |
| `dijkstra`, the default | Not negative | |
| `bellman_ford` | Any | Refused when a cycle of negative weight can be reached; the message names its vertices |
| `a_star` | Not negative | Only `find#GraphPath`. Looks first towards the target, from the `positionVectorId` of the vertices |

An algorithm is never replaced by another: `dijkstra` refuses a negative weight and says where it is. An edge without a
direction and of negative weight is itself a cycle, gone forth and back.

`a_star` finds a shortest path when no edge is shorter than the straight line between its ends. This is checked, and an
edge that is shorter is refused. Every vertex must have a position, all of as many components.

Of two paths of the same weight `dijkstra` and `bellman_ford` give the one of fewer edges, and of two of as many the one
whose last edge comes first. `a_star` gives a path of the same weight, which can be another one. Weights are added as
floating point numbers, so two paths that are equal by hand, with weights such as 0.1, can differ in the last digit.

Where there is no path, `isReachable` is false and there is no `distance`. `get#GraphDistances` lists only what is
reached.

## Forests

The spanning forest of least weight is of graphs whose edges have no direction: a directed one is refused. It has one
tree for each component. Weights can be negative. Of two edges of the same weight the first is taken.

## Matrices

Rows are the vertices, in the order of `rowVertices`. For an edge of weight w:

| `matrix` | An edge from u to v | An edge u, v without a direction |
| --- | --- | --- |
| `adjacency` A | w at (u, v) | w at (u, v) and (v, u) |
| `degree` D | w at (u, u) | w at (u, u) and (v, v) |
| `laplacian` L = D − A | | |
| `incidence` B, one column for each edge | −1 at u, 1 at v | 1 at u and v |

Parallel edges add up in A, D and L and are separate columns in B, which does not take the weight. A loop without a
direction counts twice in A and in D and is a 2 in B; one with a direction counts once in A and in D and is a column of 0
in B. So every row of L adds up to 0, and L is symmetric when no edge has a direction.

`persist=true` writes the matrix as a `Matrix` with all its components and names it in the graph (`adjacencyMatrixId`,
`incidenceMatrixId`, `degreeMatrixId`, `laplacianMatrixId`). The matrix does not follow later changes of the graph
(Validity, below). It has no `vectorSpaceEnumId`, and no transformation gives it spaces: its rows and columns are
vertices and edges, not the axes of a
Euclidean space, and `rowVertices` and `columnVertices` or `columnEdges` say which.

When the graph already names one, that record is never overwritten silently:

- it takes the new values when it is this matrix: the symbol (`A`, `B`, `D`, `L`), dense, its values as components,
  and square for A, D and L. Its size can change with the graph;
- a record that is not this matrix is refused with `E044`, and nothing is written: another symbol, another storage
  (a `MatrixContent` file, a `componentArray`, `MtSparse`), or not square for A, D or L. Another component may use the
  field for a matrix of its own; it is not taken for the graph's;
- a record that a `MathModelData` links (the data of a definition or a model, the result of a run) is history: it stays
  as it is, a new `Matrix` is written and named in the graph, and the answer gives the old one as `previousMatrixId`.
The matrix is dense and cannot be larger than the setting `max-tensor-bytes`.

The incidence B is the boundary ∂₁ of the graph read as a mesh of dimension 1, with the same sign: `get#MeshMatrix`
(docs/Meshes.md) gives it from `MeshKCellIncidence` records, also as its elements alone for a large mesh.

### Validity

A matrix of a graph is valid for the vertices and edges it was computed from. **Whoever changes them is responsible
for the matrices**: the service or the application model that creates, deletes or changes a vertex or an edge in a way
`get#GraphMatrix` reads (a vertex's `graphId`, `statusId`, `fromDate`, `thruDate`; an edge's ends, `isDirected`,
`edgeTypeEnumId`, `weight`, `length` too), and the one that loads many of them at once, takes the graph's matrices away,
or writes them again, in the same transaction. No rule of the entity engine does it for them, and no process runs
later: a write that is not followed by it leaves a matrix named that no longer is the graph's.

- `invalidate#GraphMatrices` (`graphId`, `matrices`: adjacency, incidence, degree, laplacian, all four without it)
  empties the fields of the matrices named and returns them in `cleared`. The `Matrix` records stay: a
  `MathModelData` may link one as history, another record may name it; none is deleted, here or later. A graph that
  names none of them is not written, so a load can call it once at its end.
- `get#GraphMatrix` computes from the graph as it is, whatever matrix the graph still names; with `persist` it names
  the new one.
- Both lock the `Graph` row for their transaction (`get#GraphMatrix` only with `persist`): a matrix written and an
  invalidation by another transaction wait for each other, so the last one to commit is what the graph names.
- Time is the writer's too: a vertex or an edge whose `thruDate` passes changes the graph at that date without any
  write. A reader that needs the matrix of a date computes it (`get#GraphMatrix` with `validDate`, without `persist`);
  a model that keeps matrices across such dates invalidates them when they pass.
- `adjacencyMatrixId` is one of the four like the others. mantle-compliance keeps its applicability matrix there until
  its plan C4.1, and calls no invalidation of it.

## The engine

`crates/math-engines/src/graph.rs`, with petgraph (feature `graph`, on by default) for shortest paths, strong
components, orders and forests. A build without the feature does not register these services. They take no part in a
`MathModel`.
