# Moqui Math · Correct the axis representation before continuing Delivery B

Implementation brief for the Math agent · 27 December 2026 · Baseline [9990dd3](https://github.com/moqui-industrial/moqui-math/tree/9990dd379c97324ef12fea8395a2498b77247cd5) on mr-moqui. Companion register: MoquiMath-Axis-Checks.csv. Read this brief before docs/AuditPlan.md and docs/release-checks.csv. This decision supersedes earlier instructions to persist domain references on TensorAxis and any conditional approval to introduce IndexSet. Keep unrelated audit requirements.

## 1. Mandate and first deliverable

Make TensorAxis structural. First repair the existing language, persistence and execution paths that rely on the six retiring fields. Then remove them. Demonstrate equivalent mathematical behaviour with records alone. Resume R022–R029 only after this correction is complete and verified. Do not start a parallel redesign of graph provenance.

Work only in moqui-math. **The mantle-compliance agent is paused.** No changes to that repository, data, runtime, indexes or plans. No dependency on its code. Use synthetic Math fixtures for graph compatibility. Do not edit MR Moqui, Mantle, Device, agent skills or translation repositories as a side effect. Record necessary external follow-ups separately. Respect the current branch and other people's work. Report progress in Italian, keep code and repository documentation in English.

The first delivery is a failing regression test suite, a field-use inventory, and a working record-only proof of the replacement using existing structures. Continue directly if that proof passes. If a necessary binding cannot survive compilation, persistence and reload, preserve the old reader and data, present the smallest failing case and propose a narrowly typed model-level change for review. Continue independent tests and documentation. Do not drop fields merely to produce a clean grep.

## 2. Design rationale and hard boundaries

A vector, matrix or tensor can be a literal value in one bounded context and part of an identified, versioned business object in another. A database PK alone does not determine DDD identity or equality. In this design the headers describe structure and can also store bulk values. ParameterDef/Parameter is a useful analogy, without implying identical storage rules.

| Object | Structural or value responsibility | Responsibility of the model |
|---|---|---|
| ParameterDef and Parameter | Scalar definition and value | Role of the scalar in the calculation |
| Vector and its components/content | Dimension, values and declared geometric identity | Which measurements or features the positions stand for |
| Matrix and its components/content | Rows, columns, values, declared spaces and frame | Meaning of named dimensions, producer and use |
| Tensor and TensorAxis | Rank, shape, layout, declared space/frame and axis metadata | Declaration of index sets, parameter-dependent extent, tuple domains and input binding |
| TensorElement and TensorElementIndex | One element and its numeric coordinates | No vocabulary lookup in the coordinate record |
| MathModelDef, MathModel, MathModelData and MathModelRun | Compiled declarations, instance data and historical execution links | Reproduce which model revision interpreted which data |

TensorAxis describes a whole dimension. TensorElementIndex is already the counterpart of MatrixComponent.rowIndex and colIndex for an arbitrary rank. Do not collapse these entities or create an axis record per tensor element.

Example: the same contiguous [32,128,768] tensor can mean batches × tokens × hidden features or machines × sensors × samples. Both have strides [98304,768,1]. They may share the same numeric payload. A tensor's stored geometric identity still matters. Two otherwise equal values may be interpreted in different declared coordinate systems. This change never authorizes dropping, synthesizing or ignoring those fields.

Git and Dev AIDE retain the versioned .math source and implementation artifacts. MathModelDefContent retains its established role for algorithmic artifacts. Do not put a .math copy there to bypass compilation. Moqui records still support execution after a cold start without Git, source text or compilation cache. A historical result need not adapt to a later architecture. A changed input snapshot or incompatible model must be detected. Preserve the original ordered interpretation where previously supported. Pin dynamic inputs separately from source revision. An old hash can detect a change but cannot recover lost inputs.

### Exact XML delta

Keep the existing package, cache, composite PK, field types, required flags and remaining relationship aliases. This is the target field list, not a replacement for the whole entity with its seed block.

~~~xml
<field name="tensorId" type="id" is-pk="true"/>
<field name="axisIndex" type="number-integer" is-pk="true"/>
<field name="axisSize" type="number-integer" not-null="true"/>
<field name="axisStride" type="number-integer" not-null="true"/>
<field name="axisTypeEnumId" type="id" not-null="true"/>
<field name="purposeEnumId" type="id" not-null="true"/>
<field name="label" type="text-short"/>
~~~

Remove exactly **uomId, domainMin, domainMax, refEntityName, refPkPrimaryValue, refPkSecondaryValue** from moqui.math.TensorAxis. Also remove its Uom relationship (short alias uom) and indexes TENSAXIS_ENTPKPR and TENSAXIS_PKPRIM. Keep TENSAXIS_AXISPURP, the Tensor, type and purpose relationships and inline seed data. Keep TatDense, TatSparse, TatRagged and current purpose values, including those declared outside the inline block. Preserve label as optional display metadata and purpose as a classification. Neither may function as a hidden external key. Do not move keys into shape, symbols, serialized expressions, comments, ID prefixes, JSON or positional tricks.

**Retain without schema changes** Vector.vectorSpaceEnumId, Vector.coordinateSystemId, Matrix.domainSpaceEnumId, Matrix.codomainSpaceEnumId, Matrix.coordinateSystemId, Tensor.vectorSpaceEnumId and Tensor.coordinateSystemId. Retain the nullability decisions from 9990dd3. Retain intentional space declarations, including coordinate transformations. Do not infer Euclidean geometry from sizes 2, 3 or n. Do not change global value equality or geometric operations as part of this migration.

Excluded: IndexSet, IndexSetMember, CoordinateSystemElement, CategoryObject.sequenceNum, extra Matrix fields, generic record links on numeric values, new .math syntax, new providers, dependencies or production vocabulary. Reuse existing EnumerationType, Enumeration and EnumGroupMember where they already represent declared finite sets. Avoid creating an Enumeration for every arbitrary business record. Keep the existing .math syntax and old source compatibility.

## 3. Correct the regression before deleting fields

### A0 · Pin and reproduce

Record HEAD, dirty paths, toolchain, features, framework SHA, generated files, DB version, test command lines and input hashes. If HEAD moved, inspect the delta and update the location map. Use separate disposable databases for original, upgraded and fresh states. Use a private verified export for any existing data. No destructive operation on the shared installation.

Run the old tests first, including result axes, named axes, connections, stored components, finite laws and owner checks. Record actual passed, failed, ignored and skipped counts separately. The agent's report of 627 Rust passes is historical evidence. Reconcile the phrase “251 of 251 with one skipped” against the raw test runner. Save the original seed records and results before touching expected files.

Start with these searches and follow references into helper methods, sources of generated code, validators, import/export, ECA, fixture generation and all workspace crates. Include untracked generated files separately. Do not remove fields belonging to other entities.

~~~bash
git status --short --branch
git rev-parse HEAD
git grep -nE 'TensorAxis|TENSAXIS_|TapIndexSet|TapParameter|MathSet_' -- .
git grep -nE 'refEntityName|refPkPrimaryValue|refPkSecondaryValue|domainMin|domainMax|uomId' -- .
git grep -nE 'axis_sets|stored_members|tuple_positions|MmdtIndexType|indexEnumTypeId|generatedByRunId' -- .
~~~

Classify each hit as write, read, derivation, export, test, documentation, unrelated or legacy conversion only. Record field, owner, reader, writer, current test, replacement and expected failure if forgotten. An XML grep alone will miss dynamic maps and aliases. Parse XML and inspect keys on actual compiled records, including nested seed records.

### A1 · Mandatory source map at the pinned revision

| File / locator | Known use | Required change or verification |
|---|---|---|
| entity/MathEntities.xml, TensorAxis around 933–961 | Fields, FK, two retiring indexes and one retained index | Change last. Review the inline seed block and all generated entity metadata. |
| crates/math-lang/src/lower.rs around 1924–1963 | Dim::N, S, T, P currently materialize different references | Capture axis declarations in the model representation before producing structural axes. Preserve dimensional order. |
| lower.rs around 746, 8817, 8835 | MmdtIndexType and existing indexEnumTypeId uses for training/repetition | Identify existing link meanings. Prove any reuse cannot hijack component repetition or training data. |
| crates/math-engines/src/model.rs around 945, 1107, 1570–1608 and 1700 | axis_sets, ordered/tuple member lookup, shape and axis reads | Introduce one internal model-aware lookup. Check all consumers of its output. |
| src/persist.rs around 285–359 | Closure collection and parent key selection | Ensure all referenced model bindings survive DB read, canonicalization, replacement and garbage collection. |
| src/services.rs around 699–725 and src/frozen.rs | Run output axes currently refer directly to frozen EnumGroups | Keep structure on the value. Preserve run-specific order through model-owned records. Avoid parentTensorId on historical outputs. |
| src/connected.rs, src/learned.rs, src/results.rs | Axis compatibility, learned values and result kind selection | Compare resolved domains without weakening E027. Preserve rank, numeric type, declared geometry and output shape. |
| entity/FrozenOrder.eecas.xml, service/moqui/math/FrozenOrder.js and DataOwner.js | Order protection and one-owner checks | Keep E038/E039. Check orphaned groups, insertions, concurrency and rollback. |
| test/MathResultAxes.spec.js 53–54, test/MathNamedAxes.spec.js, test/math/named_axes.expected.xml | Direct reads of retired keys and canonical outputs | Change tests to assert the model relationship and user result. Keep a separate legacy fixture. |
| docs/Language.md around 452, 582, 1898, 1907, 2623 | Current storage contract, tuple sets and frozen results | Update with runnable examples, migration policy and the new record path. |

### A2 · Write the red tests

First demonstrate that removing refPkPrimaryValue from a copy of the current IR breaks restoration of a named axis or loses a verified connection. Capture the old behaviour. Add a failing test that expects no retired fields anywhere in newly emitted TensorAxis records and still requires the correct named result after reload. Add negative tests that remove or corrupt one required model binding. A successful positional calculation is a failure of this test if the source declared an indexed domain.

Keep the reference .math text and hand-computed expected values unchanged. Do not regenerate the XML goldens until the old and new semantic oracles agree. Use an isolated copy for deliberate mutations.
## 4. A3 · Prove the replacement at model level

### One lookup contract, several storage cases

Implement a small internal resolver with a typed result. This is a conceptual interface, not new public syntax or a new entity. Its input identifies the exact declaration or model data link, model/definition revision, optional run and zero-based axis index. Its output distinguishes a numerical extent, an ordered set with type and optional concrete order, a tuple domain, a parameter-dependent extent, an unresolved declared domain and an invalid binding. Do not locate the binding by tensor ID alone when the same value is used twice. Preserve the effective owner and the occurrence of a reused component. Carry the axis ordinal explicitly through filtering, including positional gaps.

| Current case | Required behaviour after removal |
|---|---|
| Dim::N | Position and extent only. No domain required. |
| Dim::S, unbound | Definition retains the declared set identity even if no members are supplied. Keep the existing symbolic shape convention and −1 sentinel only where supported. |
| Dim::S, bound | Resolve the model's ordered group and validate against the declared type, extent and order. |
| Dim::T | Resolve the tuple-set tensor and its ordered component domains, including a mixture of numeric and named dimensions. Do not flatten tuple identity into a label. |
| Dim::P | Resolve the dimension parameter, its owner and actual value. Recompute shape and dependent strides without reading the label. |
| Historical output | Resolve symbol and ordered members as used by the producing run even after replacement of the current definition. No mutable FK to today's declaration. |
| Derived axis | For spectrum frequencies, time and other generated dimensions, retain what is actually known, identify unresolved cases and never silently report a verified correspondence. |

### Decision procedure for storage

1. Trace what already survives in the compiled definition, AST operands, model links, typed set declarations and runtime snapshots. Produce the exact rows and read queries for each case. Derive a relationship only when the derivation is unique from the records. Derived outputs may inherit axes according to operator semantics. A transpose permutes them, a contraction drops contracted axes and a reduction changes rank. Reshape alone cannot recover a named domain.
2. Test the existing MathModelData links first. mathModelDefId and mathModelId are exclusive owners. generatedByRunId belongs only to a model instance. indexEnumTypeId refers to EnumerationType. The bound EnumGroup is an Enumeration. A parameter is neither of them. sequenceNum already orders links. It is not automatically an axis ordinal. MmdtIndexType rows in named_axes.expected.xml list declared sets. This alone does not encode the association of each set to each axis.
3. Prove the mapping on X[I,J], Y[J,I], Z[I,I], W[I,3,J] with equal sizes and non-alphabetical order. Reuse the same payload in two model contexts. Add a tuple set, a parameter-sized dimension and two different occurrences of a macro. Delete label and rename display fields in a copy. Reverse record insertion order and randomize nonsemantic IDs consistently. Require the exact ordered vector of resolved domains, including repetitions and missing positions. Distinguish renaming an identifier in all references from changing the declared member order.
4. If existing rows suffice, document the invariant, uniqueness rule, owner, invalidation and deletion order. Use it everywhere. If they cannot distinguish two declarations that require different execution, give two minimal seed bundles projected onto the retained fields and show the ambiguity. Propose the smallest typed association at the model-data level with one owner, one particular data use, an axis ordinal and a typed source. Include cardinality, lifecycle, integrity checks, migration cost and alternatives. Do not implement extra schema or seeds without a separate decision. Do not silently use the position of a link in an XML file, a copied .math source, or a parser of generated IDs.
5. The same discipline applies to historical results. Preserve reusable frozen groups where they solve a real problem. The owner of a reference to a frozen order belongs to the historical interpretation of the model data. A frozen order stores member identities in order. It does not preserve all old values of a mutable external record. Keep the existing source snapshot requirements. Preserve E031 for incompatible reuse. Do not adapt old weights to a new shape.

### Concrete example to include in the first report

The same stored 2 × 2 payload may be used by a declaration over I × K and by another over K × I. Both axis sizes are 2. Equal structure, an absent label and equal element bytes must still permit two different interpretations. Show how a read starting from each MathModelData link reaches the intended first and second domain. Show how two runs over different orders retain their own interpretations. If this path does not exist in current records, that is the blocking design evidence. Do not claim that it exists just because field names look suitable.

## 5. A4–A6 · Change readers and writers, then schema

### A4 · New readers first

- Introduce the model-level resolver behind existing APIs. Migrate shape evaluation, axis_sets, ordered set lookup, tuple expansion, dynamic sizes, named inputs/outputs, indexing, connection validation, training and stored component expansion. Examine other providers and workers consuming IR. Do not couple providers to SQL, JS or the source parser.
- During migration only, compare the new result to a separate read of the legacy reference. A disagreement must stop conversion with record, model, symbol and axis number. Never allow a missing required domain to fall back to positional silently. A documented genuinely positional axis remains valid.
- Freeze a representation-independent test oracle before changing goldens. Compare domain type, ordered member codes or tuple members, parameter identity, sizes, strides, data type, units, geometric fields and actual values. A changed canonical XML hash is expected across formats. Do not weaken hash or authorization checks to accept old revisions.

### A5 · New writers and persisted history

- Update .math lowering, generated seed records, pure in-memory execution, persist=true, reload, run outputs and export. Verify stored and local components, repeated symbols, shared parameters and nested uses. Persist=false must leave no new model, data links, run-owned bindings, groups or other persistent residue.
- Generate each TensorAxis once with the approved keys. Keep the required purpose and type. Numeric extent and layout stay independent of model-specific record references. Preserve the documented shape/stride cache and validate against the structural rows. Do not create two writable sources of truth.
- Do not use the removed uomId to shift every dimension's unit onto a whole array. MathModelData.uomId currently describes an array's unit. Preserve parameter units where declared. For domainMin/domainMax distinguish domain bounds from sampled extrema. Migrate only where an equivalent authoritative model declaration already exists. Present any unmatched legacy metadata for review with lossless backup.
- For frozen orders test shared order reuse, different orders, replacement of the definition, concurrent creation and interruption. At the pinned revision updates/deletes are blocked and a member appended after creation is detected on the next run. Check read as well as write. Ensure a corrupt group cannot yield a valid-looking historical interpretation. Preserve the legitimate initial creation path. Do not suppress the old tests merely because their lookup changed.

### A6 · Data conversion and exact XML removal

1. Build a read-only preflight on the old schema. Count populated fields by case, instances versus definitions versus runs, typed targets, rows with both primary and secondary values, orphan links, conflicts, custom units/bounds and unknown entities. Include XML seeds loaded outside the server. Export the exact original records and related data. Verify recovery in an isolated runtime.
2. Test an idempotent conversion on a clone while old fields are readable. Use existing authorized services and EntityFacade. Bind only when deterministic. Reject an unknown composite reference or missing original order with a diagnostic. Do not infer the original order from the current model. If the deployment policy uses only fresh databases, still provide a legacy fixture and import preflight. State which upgrades are actually supported.
3. Compare projected old/new results after a cold restart. Include invalid inputs, owner and permission failures. Record old and new revision identifiers separately. Historical inputs stay tied to their valid revision. Keep a reproducible mapping or an archived old reader for old formats. No in-place rewriting of released historical signatures.
4. Run all live readers with access to legacy columns disabled. Only an isolated import/conversion path may read those fields on older records. Test corrupting an obsolete column after conversion on a copy. It must not influence the new runtime.
5. Apply the XML delta in section 2. Remove dependent aliases, stale index and FK references, generated metadata, docs and active fixtures referring to removed fields. Keep historical migration fixtures clearly separated. Do not edit unrelated uomId or domain fields. Confirm no dependency in model canonicalization, validation and language error checking.
6. Verify fresh PostgreSQL DDL and upgraded DB separately. XML removal does not guarantee physical column drop. Inspect actual FK and index names. Supply reviewed, reversible migration instructions scoped to the six fields and two indexes. Distinguish a logical cleanup from a completed physical migration. Do not perform destructive DDL on shared data. Keep a rollback path with original values, not just empty re-created columns.
7. Regenerate canonical fixtures from the verified compiler. Review a diff by entity and field. Allowed differences are removed keys and approved model-level representation changes. Compare all remaining geometric fields individually. Seed reload twice must be idempotent. Include raw XML and a database rerun without source in the evidence.

## 6. A7 · Acceptance tests before resuming the audit

Run the new checks in the companion CSV and preserve the original release IDs. Required hand oracle from test/math/named_axes.math:

~~~text
I = (east, west)
J = (pressure, temperature, flow)
K = (low, high)
A = [[1,2,3],[4,5,6]]
B = [[10,0],[1,2],[0,1]]
P = A B = [[12,7],[45,16]]
T[west,flow,high] = 121
~~~

Change J to (flow, pressure, temperature) with both payloads coherently permuted. Check every element by named position in both models. Permute only A's columns while leaving B and its labels unchanged. The first row becomes [31,4]. An independent oracle must detect that change. Metadata cannot detect a producer lying about which data it supplied. Separately test a declared member mismatch, which must be rejected before calculation with E027 when previously verified.

Verify the existing conventions for coordinate changes, scalar results, time-dependent results, dynamic shapes, duplicate codes, tied and missing positions, empty sets, training, FFT and tuple-indexed arrays. Include E006, E027, E031, E038, E039 and E044 where applicable. Keep cases on Reference, Candle and Faer where supported, as well as a cold DB run by ID. Report which engine actually ran. Do not mark missing optional engines as passing.

The agent must demonstrate all of the following before continuing B: no six fields on active TensorAxis, no loss of named checks, no model lookup from a label, no data left by transient calls, no partial migration on error, exact geometric schema preservation and a reproducible rollback in isolation. If a necessary storage decision is blocked, report the exact failing gate without claiming completion.
## 7. A8 · Resume the prior plan, in order

Reopen R014–R021 and the affected R3 tests on the new revision. Record fresh evidence in docs/Audit.md and docs/release-checks.csv. Preserve the old status as history. Continue with the following work in moqui-math only.

| Existing checks | Work and exit condition |
|---|---|
| R022 | Standalone graph/mesh exports and the same operation in model context. Keep returned axis order and signs explicit. Standalone CRUD remains possible. Model-specific lineage includes input snapshot, ordering rule, operator, dimension, producer and revision. |
| R023–R024 | Shuffle IDs and insertion order, reverse orientation, test isolated vertices, parallel edges, triangle and tetrahedron. Verify the signed boundary of a boundary is zero. Reject a foreign cell or wrong dimension. Compare by ID after applying the known permutation. |
| R025 | Replace a source cell and consume the earlier matrix in another model. Preserve producer and consumer identities separately. Show either the archived input revision or a clear historical limitation. Test graph matrix protection with an unrelated square dense matrix of symbol A and a rectangular truth table. No integration work in Compliance. |
| R026 | Change frame while retaining labels, then labels while retaining frame. CoordinateSystemTransformation and declared domain/codomain survive the migration. Confirm dimension alone never assigns space. Review the training curve default separately. |
| R027 | Separate meshes require an explicit transfer. Test the actual MeshGroup semantics on the pin. Do not silently reinterpret memberships or deduce a coupling from size. |
| R028–R029 | Enforce memory limits before allocation, including temporary buffers. Test bounded export, implicit zeros, failure with no partial output. Keep full sparse qualification an extension until supported end to end. |
| R030–R041 | Repeat the algebraic law suite with positions derived from the declared model domains. Check empty carriers, invalid tables, counterexample names after permutation and tuple budget. Retain the distinction between boolean predicates and numeric residuals. |
| R042–R052 | Execute the existing database-only, find, solver status, one-submission, DAE, numeric, replay, provider settings, permissions, rollback and job tests on the new representation. |
| R053–R055 | Reconcile open N/MC items in the Math audit only, verify release builds and optional suites, record approved scope and remaining limitations. The separate Compliance programme stays paused. |

### Working loop and delivery

1. Produce a small reviewable commit per working stage. Keep incompatible schema and active writer changes together at cutover. No public intermediate revision may require deleted fields.
2. Run focused Rust tests first. Discover exact Cargo package names, feature sets and workspace commands from the pinned manifests, docs/Verification.md and handoff. Preserve the historical default and FEM runs, worker build and server build. Use the actual installed CLI. Examples from the MR root, after confirming the isolated DB target:

~~~bash
./target/release/moqui check runtime/components/addon/moqui-math
./target/release/moqui test moqui-math --spec MathNamedAxes,MathResultAxes,MathDataOwner --db fresh
./target/release/moqui test moqui-math --db fresh
~~~

3. For each repaired path demonstrate one red mutation and a green correction. Re-run the targeted case at least twice and repeat concurrency tests with a deterministic barrier. A run with stale binaries or failed seed imports is invalid. No automatic baseline overwrite. Investigate every unexpected failure before moving to the next dependent stage.
4. Record status per check as PASS, FAIL, PARTIAL, BLOCKED or NOT RUN, with commit, environment, exact command, engine and evidence. A conditional optional run without hardware remains NOT RUN. Report historical Device failures separately only if relevant. Do not unblock Compliance implicitly.
5. Deliver the field-use ledger, old/new record traces, schema and seed diffs, migration/rollback rehearsal, release-check updates and a short list of unresolved decisions. Include one example showing that an ordinary numeric Tensor can be used without domain bindings and one showing how a named model obtains its bindings without these six fields.

### Source anchors

- [MathEntities.xml](https://github.com/moqui-industrial/moqui-math/blob/9990dd3/entity/MathEntities.xml#L933-L962) and [MathModelData](https://github.com/moqui-industrial/moqui-math/blob/9990dd3/entity/MathEntities.xml#L2496-L2535)
- [Lowering](https://github.com/moqui-industrial/moqui-math/blob/9990dd3/crates/math-lang/src/lower.rs#L1924-L1963), [model reads](https://github.com/moqui-industrial/moqui-math/blob/9990dd3/crates/math-engines/src/model.rs#L944-L961), [result writer](https://github.com/moqui-industrial/moqui-math/blob/9990dd3/src/services.rs#L699-L730)
- [Named axes seed](https://github.com/moqui-industrial/moqui-math/blob/9990dd3/test/math/named_axes.expected.xml), [output tests](https://github.com/moqui-industrial/moqui-math/blob/9990dd3/test/MathResultAxes.spec.js), [audit register](https://github.com/moqui-industrial/moqui-math/blob/9990dd3/docs/release-checks.csv)

