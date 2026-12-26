# What the rows and columns of a stored matrix are (proposal, frozen)

Status: **frozen** on 26 December 2026 by [SemanticFoundations.md](SemanticFoundations.md) §4. None of the fields,
the entity or the enumerations below is in the schema, and none will be added before an executable example shows a
fact that the existing records (ordered sets through `EnumGroupMember`, `MathModelData`, `TensorAxis`,
`CoordinateSystemTransformation`, the run history) cannot keep. That evidence work is [AuditPlan.md](AuditPlan.md) R2,
with its checks R016–R029 in [release-checks.csv](release-checks.csv). The text is kept as the record of the proposal.

A matrix is a linear map written in two ordered bases: ∂_k : C_k(K) → C_{k−1}(K) is a `Matrix` only once the k-cells
(its columns) and the (k−1)-cells (its rows) are put in an order. The same holds far from meshes: the state matrix A
of ẋ = A x + B u means something only when row 2 is known to be the pressure. Today a stored `Matrix` keeps its
numbers and its size; which object each row and column stands for is lost, and so is how it was computed.

## What the entities have, and why it is not enough

| Structure | What it holds | Why it does not give the rows of a matrix |
| --- | --- | --- |
| `Matrix.domainSpaceEnumId`, `codomainSpaceEnumId` | the kind of space (`Eng2DEuclideanSpace`, `EngNDEuclideanSpace`) | a kind, not a space with members |
| `Matrix.coordinateSystemId` | one coordinate system | one for both sides; a map between two spaces has two |
| `CoordinateSystem` + `CoordinateSystemBaseVector` | an ordered basis (`baseIndex`) | each element is a `Vector` (it is in the key): a basis of a million cells would be a million vectors, and an element cannot be a cell, a parameter or an enumeration |
| `TensorAxis.refEntityName`, `refPkPrimaryValue` | the entity an axis of a `Tensor` is over | one reference per axis, not per member; of a `Tensor` only |
| `CategoryObject` | a reference to any record | no order; one row per element would double every basis |
| `MathModelData` | how a model uses a datum | needs exactly one owner, a definition or a model; a matrix is an asset of its own |

## The proposal

Three things, each with its own record:

1. **How the matrix was computed: a `Transformation`.** `TtBoundaryOperator` or `TtCoboundaryOperator` (new
   enumerations of `TransformationType`), `resultMatrixId` the matrix, its operands the mesh, the group and k:
   - `TransformationOperand.operandMeshId` and `operandMeshGroupId`, **two new fields** with their relationships;
   - k as a `Parameter` through `operandParameterId`, as any other number.
   The same operation is then an operation of the catalog that a `.math` text can name.
2. **What the rows and columns are: ordered bases, shared.** A basis is a `CoordinateSystem` (a new type
   `CstOrderedBasis`); its elements are rows of a **new entity** `CoordinateSystemElement`:

   | Field | |
   | --- | --- |
   | `coordinateSystemId` (pk) | the basis |
   | `baseIndex` (pk) | the position, from 0 |
   | `refEntityName`, `refPkPrimaryValue`, `refPkSecondaryValue` | the record it stands for, as `TensorAxis` names one |
   | `label` | its name for a reader, kept when the record is gone |

   `Matrix` gets **two new fields**, `domainCoordinateSystemId` (the columns) and `codomainCoordinateSystemId` (the
   rows); `coordinateSystemId` stays for the geometric matrices it serves today. A basis is shared: the basis of
   C_2 of a mesh is the columns of ∂₂, the rows of ∂₃ and both sides of its Laplacian, written once.
3. **Where it is used: `MathModelData`, as today.** A model that reads the matrix links it; a matrix needs no model to
   exist, and several models read the same one.

**History.** The values are frozen in the `Matrix`, and an element keeps the id it stood for as text, without a
foreign key, so it survives the cell being changed or removed. To know whether the mesh changed since, the
`Transformation` keeps the digest of what it read: sha256 of the sorted cells and incidences (higher, lower,
orientation). That needs **one new field**, `Transformation.sourceHash`, unless an existing field is meant to carry it.

## Examples

- **Boundary of a mesh.** `get#MeshMatrix` with `persist=true` writes the `Matrix` ∂₃; a `Transformation`
  `TtBoundaryOperator` with operands mesh `MsTwo`, k = 3; the basis of the faces (rows: `MsTwo_d`, `MsTwo_k`,
  `MsTwo_y`) and of the cells (columns: `MsTwo_b`, `MsTwo_q`), each element `refEntityName = moqui.math.MeshKCell`.
  A second call for δ₂ reuses both bases, swapped.
- **Graph incidence.** The same, the elements `GraphVertex` (rows) and `GraphEdge` (columns).
- **State space.** A of a reactor: one basis of three elements, `ParameterDef` T, p, c, both sides of A, and the
  columns of B another basis of the inputs.
- **Experimental matrix.** The rows `Device` records of a test bench, the columns `Enumeration` members of the
  measured quantities.

## The changes, in one list

| Change | Kind |
| --- | --- |
| `TransformationOperand.operandMeshId`, `operandMeshGroupId` | two fields |
| `Matrix.domainCoordinateSystemId`, `codomainCoordinateSystemId` | two fields |
| `CoordinateSystemElement` | one entity |
| `Transformation.sourceHash` | one field (or an existing one) |
| `TtBoundaryOperator`, `TtCoboundaryOperator`, `CstOrderedBasis` | seed enumerations |

Open: whether `CoordinateSystemElement` is worth its own entity or `CoordinateSystemBaseVector` should take
`refEntityName` and an optional `vectorId` (its key would change); whether the digest belongs to the `Transformation`
or to the basis.
