# Audit work log (AuditPlan.md)

The evidence record of [AuditPlan.md](AuditPlan.md), read after [SemanticFoundations.md](SemanticFoundations.md). Each
delivery says what was checked, on which revision, what changed and what is still open. The fresh statuses are in
[release-checks.csv](release-checks.csv), column `ReleaseStatus`; the historical columns are left as they came.

## Frozen orders removed · FrozenRemovalPlan.md B0–B2, B5 (28 December 2026)

The orchestrator withdrew the frozen orders of R020: a result is valid for the model it was computed with, and its
reproducibility belongs to the model's lifecycle, not to a copy of its sets. Register: `coordinate-axis-checks.csv`,
rows F01–F49.

- **B0, inventory (F01–F05).** The frozen orders were `src/frozen.rs` (called only by `write_axes` in
  `src/services.rs`), its `mod` in `src/lib.rs`, `entity/FrozenOrder.eecas.xml` with two EECAs on `EnumGroupMember`
  and `Enumeration` (`MathFrozenOrderMember`, `MathFrozenOrderGroup`), `service/moqui/math/FrozenOrder.js`, error
  `E039`, two Italian rows in mr-l10n, two features of `MathResultAxes.spec.js` and the texts of Language.md 8.3,
  11.1 and E039. No entity or field was made for them: they wrote records of existing entities (one
  `EnumerationType`, one `EnumGroup` `Enumeration`, an `Enumeration` and an `EnumGroupMember` per member). The checks
  of reuse do not read them: `E031` (`learned.rs`, `connected.rs`) compares the run's `modelHash` and its recorded
  inputs with the model now, and that stays, with the content checksums, `E006` and the one-owner rule `E038`. No
  skill names them. Before the removal, one run of `learn_scale` over 10 000 members wrote 20 002 records for the
  order of one axis, and the feature took 40 to 77 s (it took 0.3 s before R020).
- **B1, removal (F06–F11).** Those files, EECAs, messages and features are gone; `E039` is retired, never given
  another meaning.
- **B2, the axes of a result.** `write_axes` names the set's `EnumerationType` only. A first version also named the
  model's group: the full verification then failed one feature (`MathRun`, E001–E006), a model written again
  without its `where` after a run, whose group the database key kept from being deleted. A result valid only while
  its run's `modelHash` is its model's needs no group: its members are the model's group's, or the run's recorded
  inputs. Runs of a model write no set record; each result keeps its own indexing system `<result>_ix`, which the
  plan allows.
- **B3, a changed model.** The model written again with J in another order has another `modelHash`; its earlier
  result, used as an input, is `E031` (`the model first_order was changed after the run`), and it is never read in
  the new order. A `replace` whose new definition drops a set that a stored result names is refused by the foreign key of
  `CoordinateSystemAxis.indexEnumTypeId`, naming the records, and the model stays as it was (F27); a model written
  again without its `where` is not (its group is named by no result).
- **F26, the computational identity.** The orchestrator approved leaving out the fields proven documentation only,
  each by entity and field. Census of the reads of `description`: the language and the engines read
  `EnumerationType.description` (the symbol of a set: `model.rs`, `transformation.rs`, `compose.rs`, `stored.rs`,
  `copy.rs`) and `Enumeration.description` (a member's name without `enumCode`, `stored.rs`), and no other;
  `MathModelDef.modelName`, where a header's quoted text goes, only titles a chart (`viz.rs`). `math_ir::DOCUMENTARY`
  lists the 38 `description` fields of moqui-math entities and `MathModelDef.modelName`;
  `MathIr::computational_json` leaves them out, `canonical_json` is unchanged. A run records `modelHashVersion` 2;
  one without it is checked by version 1, its hash never written again. No better place for a set's symbol was
  found among the existing fields of `EnumerationType` (`enumTypeId`, `parentTypeId`, `hasTable`, `description`):
  it stays in `description`, inside the identity.
- **CS05, F16.** A `replace` deleted an indexing system of its closure, axes and all, also when an array outside
  the model named it (the database key then refused the replace). `persist.rs` now keeps such a system and its
  axes (`indexing_systems_named_outside`), as it keeps a frame with geometry. Witness: a `Tensor` written by hand over
  the system of a model's array; the model written again without that array's set still runs, and the hand-written
  tensor's system keeps its `CsatSet` axis over S and the model's group. With the protection taken out, the replace
  is refused (mutation). No automatic deduplication: one system per array, shared only when something names it.
- **B7A (orchestrator, 28 December 2026).** `Matrix` gets `vectorSpaceEnumId`, the vector space the matrix itself
  belongs to (a space of matrices, only when a declaration says it: never the space of its rows or columns).
  `Transformation` gets `domainSpaceEnumId` and `codomainSpaceEnumId` with their relationships. The change of
  coordinates `T_{a→b} ≔ A` puts its spaces on its `Transformation`, taken from its two coordinate systems, never from
  the size of the matrix; a sampled function's point table gets no space. `Matrix.domainSpaceEnumId` and
  `codomainSpaceEnumId` stay, with their relationships and index, as deprecated fields: moqui-math writes and reads
  them no more and copies nothing between old and new fields, because mantle-compliance (`Applicability.js`) still
  writes them. **B7B**, the removal, waits for its C4.1.
- **B7B (29 December 2026).** mantle-compliance published C4.1 (`bf73307`): it writes neither field any more and
  checks `isField` before reading them, and its applicability matrix no longer sits in `Graph.adjacencyMatrixId`.
  `Matrix.domainSpaceEnumId`, `codomainSpaceEnumId`, the relationships `DomainVectorSpace` and `CodomainVectorSpace`
  and the index `MATRIX_DOM_COD` are removed. The converter of the old derivative rows
  (`scripts/convert_function_derivatives.py`) no longer gives its error table spaces, and the two legacy fixtures lose
  the fields. The fixtures of the transformers proof (`crates/math-engines/tests/fixtures/transformers/seed`) keep them:
  they are the orchestrator's files with their checksums, and nothing loads them into a database. No migration.
- **R6 (29 December 2026).** math-ir generates its structural metadata from `MathEntities.xml` and a verbatim copy
  of the four basic definitions (`build.rs`, `entity_meta`): keys, numeric fields, defaults, relationships. The tables
  written by hand are gone; `DELETE_ORDER`, `children`, `OWN` and the operand contracts stay in Rust as model rules.
  One latent error found on the way: rule 3 followed the nine `ct` fields `…NaturalTransformationId` as if they named a
  `Transformation`. Details and proofs in MetadataReusePlan.md §7 and Verification.md.
- **The space of a coordinate system (orchestrator §C; Igor's choices of 28 December 2026).** `let a, b be coordinate
  systems in ℝ³` (`in ℝ²`, `in ℝ^n`) declares the space: `Eng2DEuclideanSpace`, `Eng3DEuclideanSpace`, else the existing
  `EngNDEuclideanSpace`, whose n the compiler keeps for its checks. The form without `in` is refused (`M046`): no space
  is taken from a matrix any more. A change of coordinates is between systems of one space, its matrix n × n or
  (n + 1) × (n + 1), the homogeneous form, both `TtLinearMap` (`TtAffine` is x W + b with a kernel and a bias, another
  contract). Census of the spaces in the seed: the `EnumGroup` spaces (`Eng2DEuclideanSpace`, `Eng3DEuclideanSpace`,
  `EngNDEuclideanSpace`, `EngSpaceTime`) are what `vectorSpaceEnumId` names; the `AlgebraicStructureType` members
  (`AsRn3`, `EuclideanSpace2D`, …) classify structures and are not used as spaces. A frame is `CstCartesian` with a
  space; an indexing system `CstIndexed` without one; an affine space has no record of its own: its points are the
  origin vector of a frame plus vectors of the space. No entity, field or enumeration added.
- **B4, the matrices of a graph (orchestrator's decision of 28 December).** No rule of the entity engine, no entity, no
  later collection: whoever changes the vertices or the edges of a graph (also in bulk, also by the passing of a
  `thruDate`) takes its matrices away or writes them again (docs/Graphs.md, Validity). An EECA design on `GraphVertex`
  and `GraphEdge` was drafted, never published, and dropped. New service `invalidate#GraphMatrices` (`graphId`,
  `matrices`): empties the fields named, keeps the `Matrix` records, writes the graph only when it named one, under a
  lock on the `Graph` row. `get#GraphMatrix` still computes from the graph as it is; with `persist` it now reads and
  writes under the same lock (`SELECT … FOR UPDATE` on the `Graph` row, then the computation, in one transaction), so
  a matrix and an invalidation of two transactions are ordered by the lock and the last to commit is what the graph
  names. The four fields stay on `Graph`. Witness: `test/MathGraphValidity.spec.js` (7 features: an edge written
  changes no matrix of its own; the matrices named alone; refusals; rollback; computing from the graph as it is; a
  matrix and its invalidation in one transaction; the cost of one invalidation against computing a Laplacian of 2000
  vertices again). The lock is shown in one transaction only: two concurrent transactions are not driven by the specs.
- **B8, TensorAxis at seven fields.** `refEntityName`, `refPkPrimaryValue`, `refPkSecondaryValue`, `domainMin`,
  `domainMax`, `uomId`, the indexes `TENSAXIS_ENTPKPR`, `TENSAXIS_PKPRIM` and the relation to `Uom` are gone;
  `TENSAXIS_AXISPURP` stays. Writers changed: the translator (`lower.rs`) and a stored result (`services.rs`
  `write_axes`) write `purposeEnumId` and `label` only. Readers changed: `stored.rs` and `compose.rs` read a tensor
  without an indexing system as sizes alone, `model.rs` `axis_refs` gives no set without one, `closure.rs` lost the
  `TensorAxis` branch of rule 5 (the sets, tuples and scalars are reached through the indexing system's
  `CoordinateSystemAxis`), `numeric_fields` lost `domainMin` and `domainMax`. The 14 goldens lost the six attributes and
  nothing else. New test `no_tensor_axis_carries_a_retired_field`. No migration (existing databases do not matter,
  only the seed): Moqui drops no column, so an existing database keeps the old values in columns no one reads.
- **B5 (F36, F38).** The feature over 10 000 members takes 0.28 s again, with no `Enumeration` written for a result.

## CoordinateSystemAxis plan · A4–A5: the writers and readers of indexing systems (28 December 2026)

The old `TensorAxis` references (`refEntityName`, `refPkPrimaryValue`, `label`) are still written, and no reader of
an array with a system uses them; they go at A6.

- **The translation** (`lower.rs`, `indexing_system`) writes one `CstIndexed` system `<array>_ix` for each array
  with an axis over a set, a tuple set or a scalar, before the array, with `CsatSet` (type, and group in a model's
  array), `CsatTuples`, `CsatParameter` or `CsatPositional` axes. One system per array: a model that is replaced
  deletes only its own (CS05 does not share systems). 14 goldens gain exactly these records and the arrays'
  `coordinateSystemId`; a script checked that no other record changed before adding them.
- **The closure** (`math-ir`) follows an array's indexing system even where it leaves a frame out (`Keep::Indexing`),
  with its axes and their groups; the key of a `CoordinateSystemAxis` is its system and index. **The delete order**
  of a reload deletes the axes before the arrays, scalars and tuple sets they name, by system.
- **The copy of a stored component** copies the systems of the arrays it copies, not of those it leaves out (an
  interface array bound to the using model).
- **The readers**: the engines (`axis_refs`, under `axis_sets`, the stored tuple order and the shape) read the set
  of each axis from the system; `stored.rs` and `compose.rs` read the symbol of a set from its `EnumerationType`,
  not from a label. A model's arrays have their systems checked once when its view opens (`E045`).
- **A run's stored result over sets** gets `<result>_ix`, its set axes over the model's sets and groups (11.1;
  the frozen groups this line named first were removed, FrozenRemovalPlan.md).
- **Proof that the readers use the new records**: with the compiler writing no old reference, every crate test
  passes but the golden comparison, whose files hold them. Server readers are checked again at A6.
- `MathResultAxes.spec.js` reads a historical result from its indexing system, and checks that it agrees with the old
  references (AX21, AX23).

## CoordinateSystemAxis plan · the review of 9009df8, CS06–CS09 and CS11 (27–28 December 2026)

The orchestrator's review of stage 1, with a check that fails before each correction (the old reader gave an order to
the cases below; each correction is also undone once to see its test fail, then restored).

- **Lockfile.** The dependency change of stage 1 came from the verification script, which deleted `Cargo.lock` before
  each build; the published lock is restored, the script builds with `--locked`, the worker already did, and the
  framework's lock is unchanged. The re-resolution had brought `flate2` 1.2.0 with `sirocco` and `adler32furious`
  (official optional dependencies, per the orchestrator); no dependency changes in this migration.
- **P0.1 order of a group.** `members` read a missing or unreadable `sequenceNum` as 0 and broke ties by name: now a
  member without a place, two at one place, one name under two ids are `E006`, with the words of 8.6.
- **P0.2 array by id.** The reader took the first of `Vector`, `Matrix`, `Tensor` with the id: now the array is named
  by entity and id; three arrays `A` read their own systems.
- **P0.3 rank.** A missing or unreadable `rank` was 0: now a rank missing, not a whole number to 64, or not that of
  the shape or of the `TensorAxis` rows is `E045`, before anything is sized by it.
- **CS06** (PASS on the numbers): G with vertices (v3, v1, v2), edges (e2, e1) gives B = [[1,0],[0,−1],[−1,1]],
  B·(5, 2) = (5, −2, −3), columns summing to 0; its axes are records of `moqui.math.Graph`, roles
  `CsapGraphVertices` and `CsapGraphEdges`.
- **CS09** (PASS in the reader): records of an entity or role the server does not read, or with no role, are `E045`
  when the system is read. Permissions do not arise yet: no record of a collection is read.
- **CS07** (BLOCKED): no existing record keeps an ordered list of arbitrary record keys. A frozen group needs an
  `Enumeration` per record (excluded), a tuple set holds positions as numbers (keys as floats, excluded), a graph is
  mutable and unversioned, `CategoryObject` has no order, and member tables are excluded by the plan. So the order of
  records is refused (`E045`) rather than taken from the graph as it is today. The smallest change that would lift it
  is an ordered snapshot of keys (a member table, or a versioned graph); not proposed further without a decision.
- **CS08** (NOT RUN): keys of more than two fields are kept as written (`refPkRestCombinedValue`, the framework's
  form); parsing them belongs to the read of a collection, which CS07 blocks. The codec exists in
  `service/moqui/math/CategoryObjectQuery.js` (`restPkOf`, `parseRestPk`) and is to be reused.
- **CS11** (PASS, `test/MathTrajectoryFrame.spec.js`; corrected on 28 December). The first reading took a bare array of
  points as the trajectory and found that one `coordinateSystemId` cannot name both the time set and the frame; it
  proposed an axis kind `CsatFrame` with a field `frameSystemId`. That proposal is withdrawn: the data model already
  has the entities of a trajectory, and they keep the two apart. The frame (with its parent, origin, basis and metric)
  is on `ParametricPath.coordinateSystemId`, the order on `ApproximatedFunctionSample.sequenceNum`, the time on
  `TrajectoryPoint.pointTimeOffsetMicros`, the points on the samples' vectors. The test stores a frame turned 90°
  about z at origin (1, 2, 0), with a Gram matrix I, and three points at 0, 0.5 and 1 s under ids that sort against
  their order; it reads the order and the times back, evaluates the trajectory at 0.25 s ((0.5, 0, 0), the existing
  `evaluate#ApproximatedFunction`), and maps the points to World from the frame's records alone, (1, 2, 0), (1, 3, 0),
  (0, 4, 0), all by hand; the frame and another vector in it are unchanged. Swapping two base vectors makes it fail.
  The Rust test `an_array_names_one_system_and_a_trajectory_keeps_its_frame_on_its_path` keeps the limit of a bare
  array. No schema change.

## CoordinateSystemAxis plan · stage 1: the additive schema and the reader, proved on records (27 December 2026)

Plan: [CoordinateSystemAxisPlan.md](CoordinateSystemAxisPlan.md), register
[coordinate-axis-checks.csv](coordinate-axis-checks.csv); it supersedes the storage choices of
[TensorAxisPlan.md](TensorAxisPlan.md) and keeps its checks. `MathModelDataAxis` (the bridge proposed above) is
dropped: the order of an array's axes belongs to the array's coordinates, reachable without any model.

**What changed.** Language.md 8.3 (*Indexing systems*) and the error `E045`; the schema, additive only:
`CoordinateSystem.vectorSpaceEnumId` is optional, required by the reader for every system but `CstIndexed` (new seed);
the new `CoordinateSystemAxis` (one per axis: kind `CsatPositional`, `CsatSet`, `CsatTuples`, `CsatParameter`,
`CsatRecords`, with that kind's fields only; records split their key as `CategoryObject` does; roles
`CsapGraphVertices`, `CsapGraphEdges`); the reader `crates/math-engines/src/indexing.rs`. Nothing writes the new
records yet and no run reads them: the lowering, the result writer, the closure and `TensorAxis` are as at `9990dd3`.

**Proof on records** (`crates/math-engines/src/indexing/tests.rs`, read back from seed XML, no text, no label, ids
that sort against the order of the members):
- AX08: the same numbers [[1,2],[3,4]] over I × K and over K × I, two arrays and two systems: (a,c) (a,d) (b,c) (b,d)
  and (c,a) (c,b) (d,a) (d,b), the oracle of the plan;
- AX09: I × I gives one domain twice; I × 3 × K keeps the positional axis 1;
- AX10, AX13: other ids and another record order, the same places; type and group under unrelated keys;
- AX07, AX14, AX15: a set of a definition (type only, members unknown), a size by a scalar, a tuple set;
- CS01–CS03: a frame without space, an axis missing, past the rank, negative, of no kind, with a field of another
  kind, a group of another set or not an `EnumGroup`, a set naming nothing, a tuple set that is the array: `E045`;
  a record not there: `E011`; an array without a system is positional;
- CS05: one system named by two arrays reads alike.

Mutation: with the members not sorted by `sequenceNum`, 3 of the 7 tests fail; restored, all pass.

**Not done yet** (next stages): the lowering, the closure, stored components and the result writer still write and
read the old `TensorAxis` references; CS04 (reinterpretation against transposition) needs the writers; CS06–CS09
(axes over records, the graph incidence and its historical order) are not started; the spaces of `Matrix` and
`Transformation` (section 5) are not touched; the six fields are still on `TensorAxis`.

## TensorAxis plan · A0–A3, the field ledger and the blocking case (27 December 2026)

Plan: [TensorAxisPlan.md](TensorAxisPlan.md), register [axis-checks.csv](axis-checks.csv). Baseline `9990dd3` on
`mr-moqui`, framework `9e8453fd8`, clean tree. Nothing of the schema, the writers or the readers is changed yet: the
plan's gate A3 stops on the case below, which needs a schema decision.

### Field ledger (A1)

| Use | Where | Fields | Kind |
|---|---|---|---|
| Lowering writes the domain of each axis | `crates/math-lang/src/lower.rs` `axis_records` | `refEntityName`, `refPkPrimaryValue` | write: `Dim::S` unbound → `EnumerationType`, bound → the model's group `Enumeration`, `Dim::T` → tuple `Tensor`, `Dim::P` → `Parameter` |
| A run's result axes | `src/services.rs` `write_axes` | same | write: the frozen order `Enumeration` |
| Set of each axis | `crates/math-engines/src/model.rs` `axis_sets` | `refPkPrimaryValue` | read: named inputs and outputs, connections (`E027`), result axes |
| Order of a stored tuple set | `model.rs` (stored components) | `refPkPrimaryValue` | read |
| Size of an axis from its set or tuples | `model.rs` shape evaluation | `refPkPrimaryValue` | read |
| Closure of a definition | `crates/math-ir/src/closure.rs` rule 5 | `refEntityName`, `refPkPrimaryValue` | read: keeps the referenced type, group, parameter or tuple tensor in the closure |
| Stored component back to a declaration | `crates/math-lang/src/lower/stored.rs` `shape` | `refEntityName`, `refPkPrimaryValue`, `label` | read; the set symbol comes from `label` |
| Component expansion | `crates/math-lang/src/compose.rs` | `refEntityName`, `label` | read; the set name comes from `label` |
| Copy of a component | `crates/math-lang/src/lower/copy.rs` | `refPkPrimaryValue` | id remap |
| Numeric typing | `crates/math-ir/src/numeric_fields.rs` | `domainMin`, `domainMax` | type table only |
| Tests | `crates/math-engines/tests/free_ids.rs`, `crates/math-lang/src/stored_tests.rs`, `tests/direct_ir.rs`, `test/MathResultAxes.spec.js` | `refPkPrimaryValue` | test |
| Goldens | 14 `test/math/*.expected.xml` | `refEntityName`, `refPkPrimaryValue` | canonical output |
| Schema | `entity/MathEntities.xml` `TensorAxis` | all six, `uom` relationship, 2 indexes | definition |

`uomId`, `domainMin`, `domainMax` and `refPkSecondaryValue` have no writer and no reader: they can go at the cutover with
no replacement. Two readers already take a set's *symbol* from `label` (stored components, expansion): the plan forbids
that, and the replacement must fix it too.

### The blocking case (A2/A3, AX04, AX08)

`crates/math-lang/src/axis_tests.rs` translates the same model twice, `let A ∈ ℝ^{I×K}` and `let A ∈ ℝ^{K×I}`, with
`I = (a, b)`, `K = (c, d)`, `A = [1 2; 3 4]`. Projected onto what remains a key (no retiring field, no axis label, no
shape naming sets), **the records of the two texts are identical**, model records included; with today's fields they
differ only by `refPkPrimaryValue` (`Swap_I, Swap_K` against `Swap_K, Swap_I`). Yet `A[0, 1]` is `(a, d)` in one and
`(c, b)` in the other. So no existing record keeps which set is on which axis.

Why the existing links cannot take it over:
- a `MathModelData` row with a target *and* `indexEnumTypeId` already means "repeated over that set"
  (`crates/math-engines/src/unroll.rs`, the `∀` blocks of Language.md 11.10): reusing it for an axis hijacks
  repetition;
- the row has one `tensorId`, so an axis over a tuple set (another `Tensor`) cannot be said on the row of the tensor;
- `sequenceNum` orders the links of an owner; it cannot also be an axis ordinal, and a positional axis between two
  set axes (`W[I,3,J]`) would leave no trace;
- the decision variables of an optimization (`x` of `plan_transport` and 9 more in the goldens) have no link of their
  own at all: they are reached through operands.

### Proposal for review (not applied)

The smallest typed association at model-data level, one record per non-positional axis of one data use:

```xml
<entity entity-name="MathModelDataAxis" package="moqui.math" use="nontransactional" cache="never">
    <field name="mathModelDataId" type="id" is-pk="true"/>
    <field name="axisIndex" type="number-integer" is-pk="true"/>
    <field name="indexEnumTypeId" type="id"/>  <!-- an ordered set: its EnumerationType -->
    <field name="tupleTensorId" type="id"/>    <!-- a tuple set: its Tensor -->
    <field name="parameterId" type="id"/>      <!-- a size given by a scalar -->
    <relationship type="one" related="moqui.math.MathModelData"/>
    <relationship type="one" related="moqui.basic.EnumerationType"><key-map field-name="indexEnumTypeId" related="enumTypeId"/></relationship>
    <relationship type="one" title="Tuple" related="moqui.math.Tensor"><key-map field-name="tupleTensorId" related="tensorId"/></relationship>
    <relationship type="one" related="moqui.math.Parameter"/>
</entity>
```

- **Exactly one** of the three fields; an axis with no row is positional, so `W[I,3,J]` keeps its gap.
- **Owner**: the `MathModelData` row, which already has exactly one owner (`E038`); the axis rows are written and
  deleted with it. The same payload used by two models has two links, hence two interpretations (I×K and K×I).
- **Bound group**: derived, not stored: the owner model's group (`MmdpIndexSet`) whose `relatedEnumTypeId` is the
  type (one per model and type); for a stored result, `indexEnumTypeId` is the frozen order's own type, whose single
  group relates to it. No id parsing.
- **Cost**: one link per decision-variable tensor that has set axes (today they have none); the closure follows the
  three fields instead of `refPkPrimaryValue`; `stored.rs` and `compose.rs` take the set from the type, not the label.
- **Alternatives**: (a) keep one typed field on `TensorAxis` (refused by the plan: seven fields only);
  (b) one `MathModelData` row per axis with a new data type, which overloads `sequenceNum` and still cannot name a
  tuple tensor on the row of the tensor it describes.

## Delivery A · R0 and R1 (26 December 2026, night)

### R0 · Pins

| Item | Value |
|---|---|
| moqui-math | branch `mr-moqui`, base `10f8785` (the plan's pin), changes of this delivery on top |
| MR Moqui framework | `moqui-industrial/mr-moqui` branch `codex-workbench` at `48f4f7820`. The plan pins `moqui/mr-moqui` master `10d5d67`, which is not in this checkout: the cited sources were read at the local revision, and the lines below are local |
| Database | PostgreSQL through the test runner (`moq test … `), a fresh database for each suite; the shared installation is never used |
| Dialect types (MoquiDefaultConf.xml, `database name="postgres"`) | `number-integer` → `BIGINT`, `number-float` → `FLOAT8`; `number-decimal` and `number-rate` keep the dictionary defaults `NUMERIC(26,6)` and `NUMERIC(28,12)` |
| Crate tests | default features and `--features fem`, never `--all-features` |

The live DDL was not read from the database: the column types above are those of the configuration, and the type
ledger says which values reach a provider, which is what decides a loss.

### Answers to the design check (AuditPlan.md §0)

1. **2⁵³ + 1.** PostgreSQL keeps it (`BIGINT`), the Rust host keeps it (`Value::I64`), the Oxide bridge refuses to
   give it to JS as a number (an unsafe integer), so a JS caller can only pass it as a string. Every engine computes
   in binary64, so the loss was at the one place that turns host values into engine numbers, `to_f64` in
   `src/services.rs`, which cast `I64` and parsed decimals and strings as `f64`: 9007199254740993 became
   9007199254740992 without a word, and so did the literal in a `.math` text (the lexer parses with `f64`). No stage
   between the caller and the engine knows whether a role is exact: the declared domain (ℤ, a set, a count) is known to
   the model view, after the conversion. So the rule is by the number, not by the role: a whole number that binary64
   holds is kept, one it does not hold is refused (Language.md 2.3). Set members given as numbers were already safe:
   the model refuses any member at or past 2⁵³ (`E006`, `member_names` in `model.rs`).
2. **Without the `.math` text** the records stay: `MathModelDef`; `Transformation` with its ordered
   `TransformationOperand`s (the operation and its operands, `parentTransformationId` for the tree);
   `ParameterDef`/`Parameter`, `Vector`/`Matrix`/`Tensor` and their components; the sets as an `Enumeration` of type
   `EnumGroup` with ordered `EnumGroupMember`s, named by a component-free `Vector`; and `MathModelData`, one owner per
   row (a definition or an instance) with its purpose. Generated results are rows of the instance with
   `generatedByRunId`. A run is a `MathModelRun` with its `parameters` (inputs, effective settings). That the closure
   reloads alone is checked by the source-free reruns (`MathFind.spec.js`, `MathStoredComponents.spec.js`).
3. **A frame change** is `CoordinateSystemTransformation` (source frame, target frame, the matrix), exercised by
   `test/MathFrames.spec.js`. **A change of storage order** is another order of the members of an index set
   (`EnumGroupMember.sequenceNum`), with the values permuted alike; the values by member are the same. R2 checks the
   second with the matrices of AuditPlan.md §3.2.
4. **A universal decision over a finite mask** is `¬any(¬m)` (`TtTensorAny`, `TtNot`, the table of Language.md 8.4): one
   boolean. `∀` (`TtForAll`) repeats a block over an ordered set and gives one result per member; it reduces nothing,
   so it certifies nothing by itself.
5. **To disprove associativity** without touching the approved example: a second model of the same definition with
   the mutated table as its own data (or a copy of the definition), run on its own. The approved records are not
   edited. R3 builds it.
6. **After the source mesh changes**: a result of a model run keeps its `generatedByRunId` and the run its inputs;
   a matrix saved by `get#MeshMatrix` alone keeps only its values and symbol. Which of mesh, group, k, row 1 and
   column 1 can be recovered in each case is R2's experiment 3, not assumed here.

### R1 · Type ledger

| Path | Comes as | Reaches the engine as | Policy (after this delivery) |
|---|---|---|---|
| `.math` literal | text | `f64` (lexer) | whole number in digits: exact or `M001`; fraction: nearest `f64`; exponent: nearest `f64` |
| run `inputs` scalar, list, map by member | `I32`, `I64`, `F64`, `Decimal`, `String` | `f64` (`to_f64`) | whole (`I64`, integral decimal, integral digit string): exact or refused naming `inputs.<name>`; `F64` and exponent strings as given |
| run `inputs` set members | strings, or numbers | names | numbers at or past 2⁵³: `E006` (unchanged) |
| entity projection (11.9) | field `Value` | `f64` | as the inputs, refused with the role and the object |
| sampled function services (`count`, `number`, `points`) | parameter `Value` | `f64` | as the inputs, refused by name |
| `get#MeshMatrix higherDimension`, `get#GraphMatrix` weight field | parameter / field | `f64` | as the inputs, refused with the mesh or graph |
| stored components and parameters (`realValue`, `numericValue`, `dimension`, …) | `FLOAT8` / `BIGINT` | `f64` | `stored_f64`: an inexact whole number is no number, so the reader refuses the record instead of using a neighbour; `whole()` of `sampled.rs` reads `I32`/`I64` directly |
| engine buffers, worker JSON | `f64` | `f64` | unchanged |

Decimals with a fraction (0.10 + 0.20) have no exact path: every engine computes in binary64, and the documented
contract is the nearest value (Language.md 2.3 and 11.1: "Engine and worker buffers remain f64"). NaN and infinities in
the inputs are passed on by design; each operation that cannot take them refuses them by its own code (`E014`, `E023`,
`E026`, `E032`, `E034`), and the probability functions give NaN where x is not a number (Language.md 8.4, Probability). Arithmetic agrees between the
reference engine and Candle on −1 mod 3 = 2, fmod(−1, 3) = −1, 7 mod −3 = −2, x + y, A B, A ⊙ A and 2 · A + 1
(`tests/numbers.rs`).

### Changes

- `src/services.rs`: `to_f64(v, name)` gives `None` for a non-number and an error for an inexact whole number;
  `stored_f64` for fields of stored records. Callers in `services.rs`, `sampled.rs`, `objects.rs`, `graph.rs`,
  `mesh.rs`, `learned.rs` updated.
- `crates/math-lang/src/lexer.rs`: `M001` for an inexact whole literal; the token stays so the text is still checked.
- Language.md 2.3: the rule. mr-l10n: the Italian of the new message.

### Evidence

- `src/services.rs` test `a_whole_number_is_exact_or_refused`: 2⁵³, −(2⁵³ − 1), 2⁶⁰, `i64::MIN`, `i32::MAX`, 0.10,
  `"00017"`, `"9.007199254740993e15"`, 10²⁰ kept bit for bit; 2⁵³ + 1 (`I64`, decimal, decimal with scale, digit
  string, negative), `i64::MAX` and a 42-digit string refused by name; a list input refused before the engine.
  Mutation: the old cast of `I64` back in makes it fail; restored.
- `crates/math-lang/src/lexer.rs` test `a_whole_number_binary64_cannot_hold_is_refused`.
- `crates/math-engines/tests/numbers.rs` on `MmsmReference` and `MmsmCandle`.

### Open in R0–R1

- R002: an upgrade of a database that already has the seed was not run; every suite loads a fresh one.
- R003: the inventory of entities, readers and writers (next).
- R007: the JS side of the integer edges was read in the framework source, not run.
- R009: identifiers such as `"00017"` are kept as names in sets and read as numbers in numeric inputs (Language.md
  8.10); `text-indicator` Y/N against booleans and solver 0/1 not probed yet.
- R011: units in the offline vocabulary (the watt is missing there) — known gap, not probed again.
- R013: `compare#MathVocabulary` with a new test unit not rerun at this revision.

## Delivery C · R3, finite laws with the existing operators (27 December 2026)

Done before R2, because its route (a law as a boolean mask) is what AuditPlan.md Appendix A, experiment 4, asks to
settle first. No new grammar, no new record, no new operator.

### How a law is written

The carrier is an ordered set of names; the operation is the table of positions M[a, b] (the position of a ⊕ b). A
law is a boolean mask over all the tuples it quantifies, reduced to one value by `¬any(m ≠ …)`, and its
counterexamples are `nonzero` of the mask, as 1-based positions. A lookup at computed positions is `gather` of the
table broadcast to three axes (`unsqueeze` plus a zero tensor of the right shape, so that the carrier needs no
written size), or `index_select` in the flattened table at (i − 1)·columns + j where the sizes are fixed. Both
definitions are in `test/math/finite_magma.math` and `test/math/binary_plane.math`, with their seed XML as goldens
(`*.expected.xml`, checked by the math-lang corpus).

- `FiniteMagma` (a set without members, any size): closure, commutativity on all pairs, associativity on all triples
  with the counterexamples, the designated identity on both sides, the designated inverses on both sides, and whether
  any element is a two-sided identity.
- `BinaryPlane` (F₂ and F₂², fixed sets): the distribution of the action over vector addition (32 cases) and over
  scalar addition (16, with counterexamples), compatibility (16), the scalar identity (4), closure (8), the
  distribution in F₂ (8), 0 ≠ 1, and that c₁ e₁ + c₂ e₂ gives the four points once each. The additive laws of F₂ and
  of F₂², and the multiplicative ones of F₂, are `FiniteMagma` bound to three different carriers.

### Results (each also by an independent enumeration in Python, outside the repository)

| Table | Result |
|---|---|
| addition mod 3 | every law holds; no counterexample |
| z1 ⊕ z1 = z0 | closed and commutative; associativity fails at 4 of 27 triples, (z1,z1,z2), (z1,z2,z2), (z2,z1,z1), (z2,z2,z1); at the first, left z2 and right z1 |
| a ⊕ b = a | associative, closed; not commutative; no two-sided identity |
| z1 ⊕ z2 = a fourth element | refused at the lookup with `E014` on the reference engine and Candle, before any law is computed (since the review of 1ba687f: not closed, the laws false and the pair named; see below) |
| F₂² with the true action | every law holds |
| F₂² with 0·v = v | the distribution over scalar addition fails at 12 of 16 cases, first (k0, k0, v01); the coordinates fail too (c·e = e for both scalars, so the four combinations are one point); the other laws hold |

The same results on `MmsmReference` and `MmsmCandle` (`crates/math-engines/tests/finite_laws.rs`, 7 tests), and,
stored and run from the `mathModelId` alone, on `MmsmFaer`, the engine the server picked
(`test/MathFiniteLaws.spec.js`): the broken table is a model of its own and the approved one is not written by its
run. A finite check says what it checked: these three tables and this plane, every tuple, exactly (whole numbers,
compared with `≠`). It proves nothing for another carrier.

### Defects found on the way, fixed

- **Candle gave `E019` for a position outside its axis** (`index_select`, `gather` and the other index operations,
  and `x[i]`), where Language.md 8.4, the reference engine and LibTorch give `E014`. Now `E014`.
- **Two definitions, or two models, of one name in a text were accepted.** Their records share their keys, and the
  second silently overwrote the first when loaded (`model m … where a = 1` then `model m … where a = 2` kept 2).
  Now `M014` with the line of the first (Language.md 6, `test/math/errors/duplicate_*.math`).
- **`TtTensorReshape` and `TtTensorSolve` were missing from the structure check** (`check.rs`): a record without
  its operand ended in an error without a code, found by the property test `tests/structure.rs` as soon as the new
  corpus files gave it a reshape to break. Both are in the table now (reshape: its operand; solve: A and B, the tuple
  set optional); every other operation of the corpus was already there.

### Open in R3

Superseded by the review of 1ba687f below: R030, R034 and R041 are closed there.

## Review of 1ba687f · the regression checks the orchestrator asked for (27 December 2026)

No new grammar, entity, field or enumeration. MatrixBases.md stays frozen.

### 1. Exact whole numbers and the saturating cast (R006)

`i128::MAX` (170141183460469231731687303715884105727) becomes 2¹²⁷ in binary64, and the cast back to `i128`
saturates to `i128::MAX`, so `x as i128 == n` called it exact. The compiler and the run now share one test,
`math_lang::exact_whole`, which also requires the float to be below 2¹²⁷; both refuse `i128::MAX` (lexer test, run
test, and a unit test of the helper with `i128::MIN`, 2⁵³ and 2⁵³ + 1). Language.md 2.3 now says the guarantee is on
the numbers given: the arithmetic is binary64, and `n + 1` at n = 2⁵³ is still 2⁵³.

### 2–3. Positions derived from the set; Z3 permuted (R033)

`FiniteMagma` no longer takes the positions `p` as an input: `p ≔ cumsum(𝟙(¬any(M ≠ M; dim = 2)))`, one per member
of G, 1 to |G|. So `p = (1, 1, 1)` cannot be given, and the constant operation (all entries 1) on three distinct
members is associative and commutative and **not a group** (no inverses: only one result). Z3 with its carrier
permuted, G = (z2, z0, z1), table [3 1 2; 1 2 3; 2 3 1], identity [2], inverses (3, 2, 1), is a group; its broken
table [3 1 2; 1 2 3; 2 3 2] fails associativity at the same four triples **by member name** as the unpermuted one,
(z1,z1,z2), (z1,z2,z2), (z2,z1,z1), (z2,z2,z1), which are the positions (3,3,1), (3,1,1), (1,3,3), (1,1,3)
(independent enumeration). Checked on the reference engine and Candle, and stored and rerun from the `mathModelId`
in `test/MathFiniteLaws.spec.js`.

### 4. Three outcomes kept apart (R034)

| Table | Outcome |
|---|---|
| an entry that is not a whole number (1.5) | not a table of positions: `E014` at the lookup, no law computed |
| a whole entry outside 1..\|G\| (4) | not closed: `closed` false, every law that needs closure false, and `open_pairs` names the pair, (2, 3) = (z1, z2); the lookups read a clamped table, so nothing is read outside it |
| a closed table | each law true or false, the counterexamples by position |

### 5. The size of an array checked before it is made (R041)

The shapes the compiler wrote for broadcasts were wrong: `unsqueeze(M; dim = 2) + Z` was recorded as G×1×G instead of
G×G×G (an axis of 1 kept the 1 instead of taking the other side's). Fixed in the compiler's `broadcast`; only the
finite_magma golden changed in the corpus. A declared shape that the right side contradicts was silently replaced
(`let Y ∈ ℝ^{G×G}` with a G×G×G right side); it is now `M004` (Language.md 3, `test/math/errors/declared_shape.math`).
With the shapes right, the reference executor, Faer and Candle check every array of the model, given or computed,
from its shape after the inputs are bound and before computing: one beyond `max-tensor-bytes` is `E013`, naming
it, its shape and its bytes, and nothing is computed. A 100-member carrier with a 1 MiB budget is refused at
[100, 100, 100] = 8000000 bytes; with 1 GiB it runs and is a group. Interruption and progressive evaluation are
not there: an engine computes an array whole.

### R030 · a predicate and a residual

`holds ≔ x = y` is a `Tensor` of `DtBool`; `gap ≔ x − y` and `count ≔ 𝟙(x ≠ y)` are numbers; at (2, 2) and (2, 3)
both engines give the values by hand; `x + (x ≠ y)` is `M030`. The residual of an equation statement is the N5
test in `tests/physical.rs`.

### 7. Structure and behaviour

Nothing of this touched the CRUD of the structural entities: the carrier is an `Enumeration` set, the table a
`Tensor`, and every law lives in the definition and runs in a model.

### 8. From the notation of a book to these tensor expressions (no syntax added now)

A law over a finite carrier, as a mathematician writes it, maps one to one onto what `finite_magma.math` spells out,
so a later compiler step could generate it:

| Written | Generated |
|---|---|
| each bound variable, `∀ a, b, c ∈ G` | one axis over G, in the order of the quantifiers (a → 1, b → 2, c → 3) |
| `M[a, b]` with a, b bound | M on the axes of a and b, `unsqueeze` on the others |
| `M[t, c]` with t an array over (a, b) | `gather` of M, broadcast to the three axes, at the positions t along the first index |
| `=`, `≠` between two such arrays | the element-wise boolean mask |
| `∀` over all variables | `¬any(¬mask)` |
| `∃ e ∈ G : ∀ a ∈ G : P` | `any` over the axis of e of `¬any(¬P; dim = a)` |
| the counterexamples | `nonzero(¬mask)`, positions in quantifier order, names through the set |
| the cost | the mask holds \|G\|^k for k bound variables, the size the check before computing reads |

So `associative ≔ ∀ a, b, c ∈ G : M[M[a, b], c] = M[a, M[b, c]]` would become the five lines of
`finite_magma.math` (Z, X, L, R, `¬any(L ≠ R)`). The data model needs nothing more for it; the step is grammar, and
waits for the decision on the notation.

### Still open

- R031: an empty carrier (the universal true, the existential false) not run.
- R032: a counterexample search with `find` on a CP engine not tried.
- R040: classification in the catalog not run with these definitions.
- R041 in the other engines (argmin, diffsol, Clarabel, Pumpkin, LibTorch): no check before computing yet.

## Delivery B, part 2 · results that keep their meaning, spaces, connections, graph matrices (R2, 27 December 2026)

The orchestrator's review of 38b5c00 approved writing the axes of stored results with existing records (R020), asked to
stop inferring Euclidean spaces from a matrix's size (making the two space fields of `Matrix` optional if needed), to
say which axes a connection checked by name, to protect the matrices `get#GraphMatrix` writes, to complete the
ordered-set checks and R021, and to find out whether axes over Moqui records (vertices, edges, cells, `CategoryObject`)
need one `Enumeration` per record. `MatrixBases.md` stays frozen.

### The axes of a stored result (R020) — superseded

Superseded on 28 December 2026 by FrozenRemovalPlan.md: the frozen orders below were removed (section "Frozen orders
removed" above). The text stays as the record of what was done.

A result declared as a `Tensor` over sets now has one `TensorAxis` per axis. An axis over a set points at a **frozen
order** (Language.md 11.1): an `EnumGroup` `MathSet_<20 hex digits>`, the digits those of the SHA-256 of the JSON array of
the set's type and the member codes in order, with members of its own under an `EnumerationType` of the same id, and an
`EnumGroupMember` per member with `sequenceNum` from 1. Equal orders share one group, so a thousand runs of one order
write one group and one copy of its members.

The first version pointed at the definition's members. The full verification showed what that costs: 9 specs failed,
because a `replace` that drops members could not delete them any more (a past result pointed at them), and a run
whose call gave new members wrote them into the definition's type, which changed the `modelHash` and made every later
reading of a learned array `E031`. A frozen order with its own members points at nothing of the definition, and adds
nothing to it.

- `named_axes.math`, first_order run, then written again (`replace`) with J = (flow, pressure, temperature) and the
  data in that order, then run again: the first run still names (pressure, temperature, flow) on its J axis, the second
  (flow, pressure, temperature), I and K share their groups, and by member the two runs agree on all 12 elements of T
  (121 at west, flow, high) and the 4 of P (12, 7, 45, 16). A third run of the second order reuses its group.
- A frozen order is never changed: an update or a delete of a `MathSet_` group or of one of its members is `E039`
  (`entity/FrozenOrder.eecas.xml`, a condition on the id keeps the script off every other `Enumeration` a load
  updates). A member added to one is not refused when written; the next run that needs that order finds other members
  and fails with `E039`, and none of its results is stored (the results transaction).
- **Not `parentTensorId`.** The review asked to link the result to its declaration by `Tensor.parentTensorId`. That
  field is a foreign key, and `replace` (11.3) deletes and writes again the records of the definition: a result
  pointing at one would make every later replace of the text fail. The result names its declaration by its `symbol`
  and the model of its `MathModelData`; the frozen order keeps the meaning, outside the closure of the model.

### No space from the size

A `Matrix` had `domainSpaceEnumId`/`codomainSpaceEnumId` `Eng2DEuclideanSpace`, `Eng3DEuclideanSpace` or
`EngNDEuclideanSpace` from its number of columns and rows, in the translation (declared matrices, a model's copies, the
bounds of a box) and in the results. Both fields were `not-null`. Now:

- the two fields are optional (`entity/MathEntities.xml`); a table created before keeps its `NOT NULL` column, which
  the additive table check does not drop (an existing database, by the decision of 22 December, does not matter; the
  test database is new for each suite);
- the translation writes them only for the matrix of a change of coordinates (`T_{a→b} ≔ A`), whose coordinate systems
  are frames of a Euclidean space; a model's copy of a matrix takes its definition's spaces, never its size;
- a stored result `Matrix`, a graph's matrix and a mesh's matrix have none;
- 24 goldens lost the two attributes (by hand, a removal; the corpus test compares the rest), and
  `matrix_decompositions.expected.xml` keeps them on `A`, the matrix of its change of coordinates;
- `ApproximatedFunction.vectorSpaceEnumId` of a training curve is still `EngNDEuclideanSpace` and required: the curve
  is (epoch, loss, learning rate), not a Euclidean space. Left as it is, a finding for later.

The seed groups `Eng2DEuclideanSpace`, `Eng3DEuclideanSpace` and `EngSpaceTime` now give their members places (x, y,
z, t): their memberships had no `sequenceNum` (R014). No code reads these orders.

### Connections: named or positional (11.7)

`run#ConnectedMathModels` answers, and records in the call's `parameters`, `connections`, each with `axes`, one word per
axis: `named` when the members of its set were compared by name on both sides, `positional` when only its place was. A
positional axis is never presented as a checked meaning. `first_order.P` into `ReadsNamed.P` is `named, named`; a
3 × 2 matrix of numbered rows into another is `positional, positional`.

### get#GraphMatrix does not overwrite what is not the graph's

The graph's field may name a matrix that another component wrote for itself (mantle-compliance writes its
applicability matrix HOOK × region under `adjacencyMatrixId`; its agent moves it). `get#GraphMatrix` with
`persist=true` now takes the record only when it is this matrix (its symbol, dense, values as components, square for
A, D and L); another one is `E044`, nothing written. A record a `MathModelData` links is history: it stays as it was, a
new `Matrix` is written and named in the graph, and the answer gives `previousMatrixId`. Checked with a 4 × 2 matrix
of no symbol whose values are a `componentArray`, and with the graph's own matrix linked by a model.

### Stored orders that do not say one order (R015, §3.2 item 2)

`ModelView::stored_members` ordered a model's group by (`sequenceNum`, code): two members at one place were ordered by
their code, one without a place counted as 0, and one name under two ids gave a set with a repeated member. The
structure check before every run now refuses all three (`E006`), also for the members a definition fixes. Checked on
the records (`tests/named_axes.rs`) and on the server (`MathResultAxes.spec.js`). A seed group changed by hand gets
its seed order back at the next load of the seed: the seed is what a load writes.

### R021 under transactions and with the rules off

In one transaction a link of one owner and a refused one leave nothing: `use="nontransactional"` on `MathModelData`
names a use, and its rows go with the transaction. With the entity rules turned off (`disableEntityEca`) a link of two
owners is written: code that turns them off is not stopped where it writes. The model is then refused when it is read
(`exactly one owner required`, `crates/math-ir/src/closure.rs`), so the run never uses it.

### Axes over records of Moqui (R022–R029, investigation)

Can an axis be over graph vertices, graph edges, mesh cells or `CategoryObject`s without one `Enumeration` per record?

- `TensorAxis` names one record per axis (`refEntityName`, `refPkPrimaryValue`, `refPkSecondaryValue`): the set, not
  its members. The members, and their order, must be somewhere else.
- **Mesh cells:** `MeshGroupMember` has `sequenceNum`, so a `MeshGroup` is an ordered list of cells without
  duplicates: an axis could point at it (`refEntityName="moqui.math.MeshGroup"`). It is not frozen (members can be
  edited), so a stored matrix would need a group of its own, written once.
- **Graph vertices and edges:** no ordered list exists. The order today is that of the ids (docs/Graphs.md), which
  `get#GraphMatrix` answers as `rowVertices` and `columnVertices`/`columnEdges`; a vertex added later shifts it, and
  nothing keeps the order a stored matrix had.
- **`CategoryObject`:** it identifies any record (entity and key), and a `Category` groups them, but it has no
  `sequenceNum`: a category is a set without order. `GraphVertexCategoryObject` links vertices and objects one to one,
  without order either.
- So for HOOK × CategoryObject, or a graph of 100 000 vertices, the existing records give either one `Enumeration` per
  record (the duplication the review wants to avoid) or the order of the ids (not frozen). This is the counterexample
  the frozen proposal asked for, reported here and not fixed: the smallest change would be an order for the members of
  a category (`sequenceNum` on `CategoryObject`, or a group of objects with places), so that an axis points at a
  category and its objects in order. A decision for the user.

### Still open in R2

The mesh cases of R022–R029 (standalone and through a model, shuffled ids, triangle, tetrahedron, wrong dimension,
foreign cell, a cell replaced, frames, two meshes, memory, sparse), and the decision on axes over records of Moqui.

## Delivery B, part 1 · the meaning of rows and columns (R2 §3.2, 27 December 2026)

No new entity, field or enumeration; MatrixBases.md stays frozen. Witness: `test/math/named_axes.math` (golden
`named_axes.expected.xml`), I = (east, west), J = (pressure, temperature, flow), K = (low, high), two models that give J
in two orders with A and B in that order.

### What the records hold (R016)

| Symbol | Record | Where its rows and columns get their meaning |
|---|---|---|
| v over I, A over I×J, B over J×K, T over I×J×K, P = A B | `Tensor` (not `Matrix`), `shape` `[I,J]`… | one `TensorAxis` per axis, `purposeEnumId` `TapIndexSet`, `refPkPrimaryValue` the set's `EnumerationType` |
| the same in a model | `Tensor` with `parentTensorId` and numeric `shape` | `TensorAxis` pointing at the model's group (`Enumeration` of type `EnumGroup`, `relatedEnumTypeId` the set) |
| the members and their order | `EnumGroupMember` of the model's group | `sequenceNum` 1…n; the group linked by `MathModelData` `MmdpIndexSet` through a `Vector` `<model>_<set>` |

Two axes of equal size (I and K) are told apart by their sets, never by their size. A `Matrix` is only what has numbered
rows (`ℝ^{2×3}`): it has no set and is positional.

### Results (R017–R019), by hand and on the reference engine, Candle and Faer

- A B by names is (east, low) 12, (east, high) 7, (west, low) 45, (west, high) 16 in both models; T at (west, flow,
  high) is 121 in both, and every element is 100 i + 10 j + k by the places of the first order.
- A of the second order with B of the first (the labels unchanged): the first row is (31, 4). No check of labels can
  see it; the independent oracle does.
- Stored, then each model run from its `mathModelId` alone: the names read from the stored groups give the same values
  (`test/MathNamedAxes.spec.js`).

### Defect found and fixed: a connection realigned nothing and checked nothing (R019)

A `MathModelConnection` compared the units, the types and the sizes only, so P over K = (low, high) went positionally
into an input over K = (high, low), or over K = (cold, hot): another meaning, silently. It now compares the members of
each axis by name and order, with the check that an input from a run already had (11.8, `E031`): another order or
other members are `E027` with the first member that differs, the same order runs (Y = 2 P by names). An axis
without a set on one side stays positional, and the members compared are those known before the run: a set whose
members a run derives (the frequencies of the vibration pipeline) is not compared at the plan, a limit to lift with a
check when the values pass (Language.md 11.7). Nothing is ever realigned by name, sort or size.

### The one-owner rule kept where a link is written (R021)

The rule of 8.6 was a description only: the entity facade and a seed accepted a link of two owners, of none, or a run's
result owned by a definition. `entity/MathModelData.eecas.xml` now refuses them before the write, with `E038` naming the
link (create, update, and a seed loaded with its rules on); nothing is written. Every link a stored text and a run
write has one owner. Not checked: a seed loaded with the entity rules turned off, and how a refused link inside a
larger transaction behaves given `use="nontransactional"` on the entity.

### Where the meaning stops (R020)

A result stored by a run (`<run>_Out_n`) is a `Tensor` or `Matrix` with numeric shape only: no `parentTensorId` to the
definition's record and no `TensorAxis` to the model's groups, which the model's inputs have. Its meaning comes back
through `MathModelData` (`mathModelId`, `generatedByRunId`) and the symbol, read with the model's records as they are
now: if the model is replaced with its members in another order, an input that names the run is refused (`E031`, a
model changed after the run), so the change is detected, not reconstructed. A stored result `Matrix` also gets
`domainSpaceEnumId`/`codomainSpaceEnumId` `Eng2DEuclideanSpace`/`Eng3DEuclideanSpace` from its size alone, which says
nothing true about a table of 2 rows. Both are findings for a decision, not fixed here: the first needs only existing
records (the result's axes as the inputs have them), the second a choice of what a result matrix's spaces mean.

### Also seen

- `ModelView::stored_members` orders a group by (`sequenceNum`, code): two members with one `sequenceNum` are ordered by
  their code, and a missing one counts as 0 (R015, not yet run).
- The size check before computing (R041) found a computed array through a transformation of the same id; it now
  follows the result record (`computed_by`), whatever the ids.

### Still open in R2

R014–R015 and the duplicate labels were done in part 2 (above); R022–R029 remain.

