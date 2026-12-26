# The matrices of a mesh

A `Mesh` stored as records is an oriented cell complex: its `MeshKCell` of each dimension k (0 a vertex, 1 an edge, 2
a face, 3 a volume) and, in `MeshKCellIncidence`, for each k-cell the (k−1)-cells of its boundary with a sign. The
service `get#MeshMatrix` gives the matrices of that complex. The rule is `Language.md` 8.16; this page is how to call it.

| `matrix` | Rows | Columns | |
| --- | --- | --- | --- |
| `boundary`, the default | the (k−1)-cells | the k-cells | ∂_k |
| `coboundary` | the k-cells | the (k−1)-cells | δ_{k−1} = ∂_kᵀ |

`higherDimension` is k, at least 1. Rows and columns are in the order of the cell ids, given back in `rowCells` and
`columnCells`: a mesh has no order of its own, and a definition takes them as the members of its sets.

## The sign

| `orientation` | Element | Meaning |
| --- | --- | --- |
| `Y` | +1 | the lower cell agrees with the orientation the higher cell induces on it |
| `N` | −1 | it disagrees |
| empty | refused | unknown: the service names the pair of cells |

The meaning is the same in every dimension. For an edge from `u` to `v`: `N` at `u`, `Y` at `v`. For a volume cell and a
face: `Y` when the face's normal points out of the cell, the outward normal of finite volumes. An incidence whose lower
cell is not of dimension k − 1, or not a cell of this mesh, is refused with its pair, as is an unknown orientation.

## What is checked

- ∂_{k−1} ∂_k = 0 and δ_k δ_{k−1} = 0 on a triangle and a tetrahedron, whatever the ids; a cell reversed in all its
  incidences keeps them, one incidence reversed alone breaks them (`crates/math-engines/src/cells.rs`).
- Two cells and three faces with shuffled ids give the rows by hand and the balance of finite volumes on them
  (`crates/math-engines/tests/mesh_balance.rs`, `test/MathMesh.spec.js`).
- A graph read as a mesh of dimension 1, a 0-cell for each vertex and a 1-cell for each edge, has as boundary the
  incidence of `get#GraphMatrix`, −1 at the start and +1 at the end, element by element; the shortest path of
  `test/math/shortest_path.math` balances on it: −1 at s, +1 at t, 0 between, cost 8 (`test/MathMesh.spec.js`).

## Topology, not physics

The matrix needs no boundary condition: a face on the boundary is a column like any other. Whether each boundary face has
its condition (`MmdpBcDirichlet`, `MmdpBcNeumann`, `MmdpBcRobin` on a `MeshGroup`) is checked by the formulation that
needs it (`Language.md` 8.15). `meshGroupId` keeps the cells that are members of the group and the incidences between
two of them; a group of another mesh is refused.

## Size

A k-cell has a few cells in its boundary, so the matrix has a few elements per cell: a mesh of a million cells and three
million faces has some six million, where its dense form would be 24 TB. `format=elements` gives them as
`[row, column, value]` from 0, in the order of the rows and then of the columns, refused only when the elements
themselves pass `max-tensor-bytes`. `format=dense`, the default, gives the rows in `values`, and is refused before the
matrix is made when rows × columns × 8 bytes pass `max-tensor-bytes`.

`persist=true` writes the dense matrix as a new `Matrix` (`MATH_MODEL_EDIT`), symbol `∂_k` or `δ_{k−1}`; the mesh has no
field that names it, so each call writes a new one. A sparse `Matrix` (`MtSparse`, only the elements that are not 0) is
in the data model but read by no engine yet, so it is not written.

## Permissions

`MATH_MODEL_RUN` to read, `MATH_MODEL_EDIT` to write. The service takes no part in a `MathModel`: a definition reads its
matrix as data (`let B ∈ ℝ^{C×F}`), and nothing in the language is of one discipline.
