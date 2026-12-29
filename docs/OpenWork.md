# Open work — consolidated (28 December 2026)

Asked by the orchestrator after B4 and B8: one list of what is still open, from `ReleaseRoadmap.md`,
`MetadataReusePlan.md`, `Audit.md` and the five registers (`release-checks.csv`, `coordinate-axis-checks.csv`,
`axis-checks.csv`, `notation-verification.csv`, `composition-verification.csv`). No entity and no automatism is
introduced by this review. Rows overtaken by the latest decisions are kept in their register as `SUPERSEDED`, with
the reason in `Observed`; they are listed at the end and are no longer planned.

Priorities: **P0** blocks the release or another component; **P1** before the schema freeze or before the language
work resumes; **P2** before the final release verification; **P3** after the release (the roadmap's later phases).

State of the structural revision: B0–B3, B5 published (`1e4ee2d`, `eb48956`); CS05 and the hash versions published
(`7c002c0`); B4 (contract, `invalidate#GraphMatrices`, lock) and B8 (TensorAxis at seven fields) in their full
verification at the time of writing; B7 held on the local branch `b7-held` (`c811b68`) until mantle-compliance C4.1.

Update, 29 December 2026: the final consolidation plan is in `ReleaseRoadmap.md` §8. Every register now has a
`Class` column (RELEASE, NEXT, FUTURE, EXTERNAL, SUPERSEDED); counted once, 89 RELEASE checks are open, 19 NEXT,
12 FUTURE, 12 EXTERNAL. B7B (`a515743`) and R6 (`7476b60`) are published; the B7 hold below is over.

## 1. Functional and semantic defects

| ID | What | Priority | Depends on | Acceptance | Why |
|---|---|---|---|---|---|
| D1 | **Done** (29 December 2026): B7A `844f778`, B7B after mantle-compliance C4.1 (`bf73307`): the two `Matrix` space fields, their relationships and index removed | — | — | full verification with the whole mantle-compliance suite | — |
| D2 | **Done** (28 December 2026): `let a, b be coordinate systems in ℝ³` declares the space, the form without `in` is `M046`; see Audit.md | — | — | `frame_tests.rs`, `MathFrames.spec.js` | — |
| D9 | **Done** (29 December 2026): a change of coordinates runs on Reference, Faer and Candle. `T_{a→b}(p)` moves a point (`R p + t` for the homogeneous form), `T⃗_{a→b}(v)` (keyboard `lin(T_{a→b})(v)`) turns a free vector; inverse and composition chain the systems; a homogeneous matrix whose last row is not (0 … 0 1) is `M046` in the text, `E046` at the run; the type (`TtLinearMap`, `TtHomogeneousMap`) tells ℝ⁴ homogeneous 5 × 5 from ℝ⁵ linear 5 × 5 with no new entity | — | — | `frame_tests.rs`, `tests/frames.rs`, `tests/candle.rs`; release-checks D901–D911 | — |
| D10 | **Done** (29 December 2026, review of M4/D9): A1 the planner numbers its samples 1 … N as moqui-math and the recipe export do, proved from the planner to the recipe; A2 the pauses, latencies and jitter of the trajectory records in whole microseconds; A3 waypoint times rounded in whole numbers (exact past 2⁵³) and limited by `trajectory-waypoint-max` before allocation; A4 ID10 with two simultaneous PostgreSQL transactions; A5 a change of coordinates needs n and the size known in the text (`M046`); A6 a dimension is a whole number (`M047`); A7 the linear part of a change of coordinates is invertible (`M046` in the text, `E046` at the run); A8 the stored example runs from its records on three engines | — | — | release-checks RV01, TM18–TM21, ID10, D912–D916 | — |
| D11 | **Done** (29 December 2026, review of 6ad12d3): `TtLinearMap` and `TtHomogeneousMap` are children of `TtUnaryLin`: a change of coordinates is one operator fixed by its matrix and applied to one operand (`TotSingle`); `TtMatrixApply` and `TtMatrixProduct`, the product of two operands, stay under `TtBinaryLin`. No code reads these parents (the compiler, the catalog and the engines walk other hierarchies); Language.md 8.3 | — | — | `MathEntities.xml`, Language.md 8.3 | — |
| D12 | **Done in the export** (29 December 2026): the PLC protocol has `isBreakPoint` but no duration, so `trajectoryLines` refuses a point whose `breakDurationMicros` is not 0, naming the point and the duration; the model keeps the field and the protocol is unchanged. Still open: a field in the recipe when the PLC takes one | moqui-device | the PLC contract | `Device.spec.js` (the refused export) | a planned pause reaches the device, or the export says it does not |
| D3 | Type ledger incomplete: R005 (XSD vs columns), R007 (integer edges via Rust and JS), R008 (decimal), R009 (zero, false, Y/N, empty, null), R010 (non-finite data vs symbolic bounds) — all PARTIAL | P2 | none | each row's expected result shown by a test on the release revision | a value must keep its meaning from XML to the engines |
| D4 | R041 tuple budget checked before computing in the reference path only; argmin, diffsol, Clarabel, Pumpkin, LibTorch compute first | P2 | none | an over-budget enumeration refused before any allocation in every engine that enumerates | no huge allocation, no incomplete result presented as complete |
| D5 | Notation ambiguities PARTIAL: N05 (glyphs in nested scopes), N06 (permuted index sets, empty neighbourhoods), N10 (ambiguous ports, recursive substitution), N20 (unsupported integrality, inconclusive convexity) | P1 | none | each refused or resolved at its span before any provider is chosen, with no write | a formula must have one reading or be refused |
| D6 | Indexing systems PARTIAL: CS01 (frame without space refused in the service too), CS09 (unknown or denied collection role), AX07/AX14/AX15 (every `Dim` through a cold read), AX40 (E006 cases), F19 (unavailable source never compatible) | P1 | none | the rows' expected results on the release revision | the reading of an axis must not depend on a warm cache or on the writer |
| D7 | **Closed** (29 December 2026): three runs without builds, 48.8–50.3 s against 53.2 s at `1e4ee2d`; the 125–156 s were measured while compiling. Not done: three runs of `1e4ee2d` itself | — | — | Verification.md, feature time | the budget is not raised, no scenario moved |
| D8 | moqui-device ComputePrep: two failures (nvidia-smi without an NVIDIA device, fencing token) | outside moqui-math | moqui-device | reported in every full verification as the known baseline | not a moqui-math defect; must not hide a new one |

## 2. Missing verifications

| Group | Rows | Priority | Depends on | Acceptance | Why |
|---|---|---|---|---|---|
| V1 Baseline and reload | R002, R003, N01–N04, AX02, CS18, MC01–MC03 | P2 | B4, B8, D1 published | fresh database load, inventory of readers and writers, corpus compared with the goldens, core without addons | the release evidence starts from a known baseline |
| V2 Frozen-removal leftovers | F13, F14 (axes through transpose and reduction), F21, F22, F24, F28, F29, F30, F32–F35, F37, AX16, AX17, AX19, AX22, AX27, AX28, AX11, AX12 | P1 | none | each as written in its row; F32, F35 and AX05, AX32, AX33, AX36, F42–F45, F49 are expected to close with the B4/B8 verification | the result-validity model must be shown, not assumed |
| V3 Graph and mesh (roadmap phase 2) | R022–R029, AX43–AX46, CS13 | P1 | B4 published | mesh matrices standalone and through a model, shuffled ids, triangle, tetrahedron, wrong dimension, foreign cell, frames, two meshes, dense and sparse memory preflight | needed by mantle-compliance, FEM and CFD |
| V4 Algebraic structures (phase 3) | R031, R032, R040, R041, AX47 | P2 | D4 | empty carrier truths; a counterexample found by `find`; catalog classification without promoting a finite check to a theorem | the finite-structure demonstration must be complete |
| V5 Execution and reproducibility (phase 4) | R042–R052, AX39, AX41, AX42, MC57–MC60, N46–N50 | P2 | none | source-free reload, `find` vs `min 0`, solver statuses, one real submission, DAE fixtures, NaN and shapes, FEM settings recovered, per-provider replay, authorization, interrupted loads, training retries | a model must run again and say how it ran |
| V6 Register reconciliation (phase 5) | R053–R055 and the copies of N01–N53, MC01–MC63 in `release-checks.csv` | P2 | V1–V5 | every open row assigned, no historical PASS promoted, no unapproved schema or grammar change | the release states what it proves |

## 3. Data-model changes still needed

| ID | What | Priority | Depends on | Acceptance | Why |
|---|---|---|---|---|---|
| M1 | **Done**: B7A and B7B (D1) | — | — | as D1 | — |
| M2 | Nothing else is planned. `MatrixBases.md` stays frozen; no `CoordinateSystemElement`, no `IndexSet`; the four matrix fields stay on `Graph`; `TensorAxis` keeps seven fields | — | — | the schema freeze after M1 and R6 (§5) | the orchestrator closed the structural revision; new structures only with an executable counterexample |
| M3 | **Done** (R6): `MathEntities.xml` and `MathViewEntities.xml` name `mr-entity-definition.xsd` and validate | — | — | `xmllint --schema`, test `the_base_schema_follows_the_mr_moqui_xsd` | part of R6, not a model change |
| M4 | **Done** (29 December 2026): times and durations in whole microseconds (`number-integer`), means and sums of squares in float fields; `MathModelDefIdentification` with a sequenced id per period (K1); `TensorElement.indicesJson` removed; moqui-device's seed text shortened. moqui-math has no entity lint error left; moqui-device keeps `date-in-key` on `DeviceMathModel.fromDate`, its owner's | — | — | release-checks TM01–TM17, ID01–ID13, M43 | — |

## 4. Migrations of existing databases

None. The user decided that existing databases do not matter and that a complete, reloadable seed does; Moqui drops no
column, so a database built before B7 or B8 keeps the old values in columns that no reader uses. The migration rows
(AX30, AX31, AX37, AX38, CS15, CS16, F46–F48) are `SUPERSEDED`. What stays checked: the seed loads on a fresh database
(F45) and no value is silently lost (F49). A physical `NOT NULL` left in an old compliance database is the
compliance agent's concern in C4.1.

## 5. R6 — reuse of the metadata and of the native MR Moqui infrastructure

From `MetadataReusePlan.md`. Before the schema freeze; no repository split.

| Step | What | Priority | Depends on | Acceptance | Why |
|---|---|---|---|---|---|
| R6.1 | **Done** (MetadataReusePlan.md §6–7) — Census of entity knowledge duplicated in Rust (`primary_id_for` composite keys, `numeric_fields.rs`, dependency order, hand-written FK lists) | P1 | none | a list in the plan, each with its source in `MathEntities.xml` | one source of truth |
| R6.2 | **Done** (MetadataReusePlan.md §6–7) — Which MR Moqui crates read and resolve entity definitions on their own | P1 | R6.1 | a crate that parses `mr-entity-definition.xsd` entities without a server, or a documented absence | do not build a second Entity Engine |
| R6.3 | **Done** (MetadataReusePlan.md §6–7) — XSD alignment (M3) | P1 | R6.2 | header changed, `moqui check` clean | the files say which language they are written in |
| R6.4 | **Done** (MetadataReusePlan.md §6–7) — Metadata from the XML: `build.rs` generation or an `EntityMetadataProvider` (`XmlMetadataProvider` standalone, `MoquiMetadataProvider` integrated) | P1 | R6.2 | the manual PK and numeric tables removed; the existing tests unchanged | extensions of other components are seen; no drift |
| R6.5 | **Done** (MetadataReusePlan.md §6–7) — Structural dependencies from declared relationships; mathematical ownership rules kept apart | P1 | R6.4 | closure and load order equal to today's on the corpus | an FK does not say a lifecycle |
| R6.6 | **Done** (MetadataReusePlan.md §6–7) — Parity standalone vs integrated; round trip `.math → seed XML → MathIr → seed XML`; build and run without a full MR Moqui checkout; licences of any Moqui artefact in a standalone package | P1 | R6.4 | identical canonical JSON both ways; a CLI run of a corpus file outside the server | the data model as a portable representation of computational mathematics |

## 6. Completing the mathematical language

The orchestrator's direction: the structural revision is closed; the next work is how well a mathematician states and
solves real problems. Each rule is written in `Language.md` before its code.

| ID | What | Priority | Depends on | Acceptance | Why |
|---|---|---|---|---|---|
| L1 | Declaring the space of a coordinate system (closes D2) | P1 | a notation choice by the user | Language.md rule, golden, spec | a frame's space should be said, not guessed |
| L2 | Finite quantifiers and indexed laws as written on a blackboard: `∀ a, b, c ∈ G : M[M[a,b],c] = M[a,M[b,c]]`, `∃ e ∈ G : …`, lowered to the existing tensor Transformations (documented in Delivery B, no syntax yet) | P1 | V4 (R031 empty carriers) | the algebra examples rewritten in that notation give the same records' results and counterexamples | the tensor encoding works but no mathematician writes it |
| L3 | Ergonomics left PARTIAL or open: N05, N06, N10, N11 (a compound argument evaluated once), N12 (durable pattern vs local arrow) | P1 | D5 | the rows' expected results | one reading per formula, explained refusals |
| L4 | Feasibility and counterexamples: R043 (`find` intent survives persistence), R032 | P2 | none | as written | `find` is the declarative search of the language |
| L5 | Physical interconnection and implicit systems: N31–N33 (connectors, algebraic loops vs recursive expansion, DAE residuals) | P2 | none | as written | composition of physical systems by equations |
| L6 | Left for later slices in Language.md: ordered families of operations (`uses Expert as f_e, e ∈ E`), choice of a layer by cases, a block `∀` inside a component (M039) | P2 | L2 | each with its rule first | needed by MoE and recurrent architectures |
| L7 | Separability of objectives (a loss as a sum over independent examples), needed before chunked end-of-epoch losses | P3 | L2 | a classification rule and its refusals | optimisation of training without wrong results |

## 7. Later: control, statistics, machine learning, model composition

| ID | What | Priority | Depends on | Acceptance | Why |
|---|---|---|---|---|---|
| C1 | Control and statistics: N34–N37 (bounded control optimum, fitted coefficient reused, interactions, likelihood normalisation) | P3 | L4 | the rows' numbers | the data-science goal |
| C2 | Attention, transformers, MoE, diffusion: N38–N42, MC10–MC12 | P3 | L6 | pinned independent references | the Hugging Face porting resumes after the release |
| C3 | Composition: MC04–MC09 (three authoring forms, formal resolution, shared optimiser update, ordered families) | P3 | L3, L6 | the rows' numbers, no Rust change for a new composition | composition is the language's main reuse mechanism |
| C4 | Catalog and categorical form: MC13–MC19 | P3 | C3 | pattern integrity, browse vs execute permission, as-of boundaries, approved revisions | catalog of reusable mathematical patterns |
| C5 | CategoryObject resolution and synchronisation: MC20–MC31 | P3 | none | composite keys, read policy, concurrent sync, reimport | the bridge to records of other components |
| C6 | Tokenizers and the compliance document path: MC32–MC42, N44, N45 | P3 | C5; compliance work | pinned tokenizer references, denied projections stay denied | text as mathematical input without leaking data |
| C7 | Models executed by different engines and the physics–diffusion demonstration: MC43–MC56, N28–N30 | P3 | a qualified external engine (OpenFOAM) | real providers recorded, convergence evidence | engine-independent composition |
| C8 | Hugging Face porting (configurations, weights, tokenizers, architecture catalogue) | P3 | release | per architecture: pinned reference outputs on Candle and LibTorch | roadmap §4 |
| C9 | Usability: N51–N53 (browser review by role, domain pilot, release evidence) | P3 | C4 | as written | evidence that mathematicians can use it |

## Superseded and removed from the plan

| Rows | Reason |
|---|---|
| `axis-checks.csv`, every row not PASS (46) | carried into `coordinate-axis-checks.csv`, where the row of the same ID is the live one |
| R020; AX23, AX25, AX26; CS07, CS12 | the frozen orders were removed (FrozenRemovalPlan.md): a result is valid for the model it ran |
| AX18, AX29 | the TensorAxis references and unit are gone (B8) |
| AX30, AX31, AX37, AX38, CS15, CS16, F46, F47, F48 | no migration of existing databases (§4) |
| F31 | no automatic detection of a graph change: the writer's contract (docs/Graphs.md, Validity) |
| The EECA design of B4 | dropped by the orchestrator: no rule, no entity, no garbage collection |
