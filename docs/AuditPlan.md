# Moqui Math | Audit, remediation and release plan

**Implementer handoff • 26 December 2026 • mr-moqui branch**  
Read [Semantic foundations](SemanticFoundations.md) in full before editing. Source markers S01–S27 refer to its pinned source map. Use [the combined register](release-checks.csv) as the execution log. Keep the two existing repository registers authoritative for their original cases. This document supplements the existing composition and notation plans and supersedes only their conflicting schema assumptions.

## 0. Mandate and limits

The release target is a reproducible MR Moqui component that preserves existing mathematical meaning across translation, seed data, model binding, typed execution and historical inspection. Demonstrate two finite algebraic structures, one physical mesh, a shared model and a real existing learning path. Preserve the existing numerical, geometric and categorical work.

The first delivery is evidence and remediation using the current XSD, entities, seed vocabulary, services, grammar and providers. New tests, examples, explanations and minimal fixes are expected. Do not start by implementing MatrixBases.md, new fields, new classifications, an algebra package, a theorem prover or a separate language. No production dependency, new provider or framework fork is justified by the examples alone. Keep the current branch convention and workspace instructions. Do not modify unrelated repositories or publish generated changes from another task.

### Mandatory design check

Answer the following in the first work log with references to the actual functions or XML. Continue autonomously through the evidence work.

1. For the same integer at 2^53+1, how can the PostgreSQL, Rust, Oxide and provider results differ? Which stage knows whether the role is exact?
2. Which records survive if the .math text disappears? Who owns an operation, its usage, the input order and a generated result?
3. How does a frame change differ from a change of storage order? Which old fixture demonstrates each?
4. Which current construct can reduce a finite Boolean mask to one universal decision? Why does an iteration block alone give no certificate?
5. How can one disprove associativity on a candidate carrier while preserving the original approved example?
6. Which model result can still be interpreted after the source mesh changes? Show the evidence rather than assuming it.

## 1. Runbook and change control

### R0 · Establish and freeze the comparison

Use an isolated PostgreSQL database and isolated artifact directory. Record SHA, dirty paths, submodule/component revisions, features, command-line flags, installed workers, locale, precision, DB dialect, authorization profile and hardware. Compare to S01–S27. A newer branch requires a delta note. The two pins are for source review, not a certified combination. Inspect actual CLI help before adapting these commands.

~~~sh
git status --short --branch
git rev-parse HEAD
git diff --stat
git grep -n -E 'MmdpIndexSet|TpPredicate|TtForAll|TtFind|MmdpSymbolic|EnumGroupMember'
git grep -n -E 'to_f64|numericValue|as f64|defaultsHash|effectiveSettings|generatedByRunId'
git grep -n -E 'MathModelData|CoordinateSystemTransformation|MeshGroupMember|domainSpaceEnumId'
~~~

From the workspace root verify the configured profile and actual location of the component. Never use a fresh database flag against a shared installation.

~~~sh
./moq check runtime/components/addon/moqui-math
./moq test moqui-math --spec MathFind,MathJoint,MathMesh,MathRunSettings --db fresh
./moq test moqui-math --db fresh
~~~

Resolve workspace membership with cargo metadata. Run the existing tests in their actual crates, including the feature switches used by CI. Examples from the math-engines crate are below.

~~~sh
cargo test --release --test find
cargo test --release --test joint
cargo test --release --test physical
cargo test --release --features fem --test fem_notation
~~~

Rebuild release binaries and workers when stale. Run the math-lang corpus, engine unit tests, workers and the active compliance integration under its actual component name. Reproduce the reported ComputePrep failures on the unchanged pin before attributing them to another component. The earlier agent's 607 Rust and 238 component passes are historical claims. Capture new totals and skipped features. Inspect all seed-loader messages and FK errors independently of test totals.

### Verification loop for every slice

1. Save a minimal witness and an independent expected value. Record whether the baseline already passes.
2. Trigger the failure with a controlled mutation or invalid fixture. The test must detect the intended fault. An unexpected panic or unrelated failure does not count.
3. Identify the first divergence in source → typed tree → emitted records → EntityFacade → readback → provider arguments → results → recorded history. Change the narrowest responsible layer.
4. Run the affected positive and negative cases, then the unchanged examples. For every persisted feature repeat in a fresh process without access to the original source or a warm cache.
5. Check numerical shape, cardinality, finiteness and preselected tolerances. Compare exact labels, keys, masks, order and integral witnesses exactly. A valid empty logical domain is a separate semantic case from an unexpectedly empty numerical result.
6. Reconcile evidence and changes. If a failure persists, return to step 2. If the behavior is already correct, keep the regression witness or cite the existing test. Avoid a production diff for a green case.
7. For a structural gap stop only that extension. Write the failed source, lost fact, attempted existing representation, smallest compatible alternative, migration and rollback impact. Continue independent work.

### Decision ladder when something is missing

| First viable remedy | Action |
|---|---|
| Incorrect documentation or ambiguous example | Correct the explanation and add a counterexample |
| Existing enum, service, binding or operator works | Reuse it and add a witness |
| A reader or writer drops a supported value | Fix that boundary and prove round trip and compatibility |
| Existing general operation can implement the spelling | Use existing syntax. Defer parser sugar until there are two independent uses |
| A proposed seed would add a distinct, queryable role | Prototype in disposable test data first. Show the real reader honors it. Request a narrow decision before expanding production vocabulary |
| No representation preserves the fact | Submit a decision record with minimal failing example. No speculative field, entity, JSON escape hatch or encoded identifier |

## 2. R1 · Trace inherited types and operations end to end

**Reason.** A type mismatch can turn two distinct states into the same state while the solver still returns a plausible answer. Start at the boundary with the highest consequence, not with syntax.

Build a table with one row per supported path. Include XSD type, effective SQL type and scale, Rust Value variant, JS exposure, .math declared domain, compiler literal representation, seed representation, provider dtype, persisted result and conversion policy. Use S01–S10, the actual active configuration and live metadata. Exercise source literals, runtime inputs, bound entity records and stored results independently. Inspect service conversions and worker serialization as well as native Rust.

| Probe | Required behavior |
|---|---|
| Integer 0, ±1, 2^31, 2^53−1, 2^53, 2^53+1 and signed 64-bit edges | Preserve exact accepted integers or reject explicitly before loss. Compare via exact textual or typed witnesses. Do not use a rounded JS literal to create the oracle |
| Decimal 0.10 + 0.20, 1.234567, 1.2345678 and rate with 12 decimal places | Compare exact decimal paths as decimals. Document actual rounding at scale boundaries, including changed DB dialect. A floating projection needs declared approximation |
| Identifier 00017, enum code 0, numeric zero, false, missing, null and empty string | Preserve distinct roles. Test text-indicator Y/N separately from Boolean and solver 0/1 |
| NaN, infinity, overflow, signed zero, very small values, optional unknowns | Reject malformed finite-only inputs at a named boundary. Preserve intentional symbolic unbounded bounds. Document any normalization |
| Units and dimensions | Check m versus cm, m versus s, absolute temperature versus a temperature difference, unitless versus unknown. Reuse the installed Uom system. Reject unsupported conversions |
| Arithmetic | Trace x+y, scalar multiplication, matrix product, elementwise product and a remainder with negative input. Ensure constant folding and the chosen engine agree within the declared policy |

Use S09 as a lead. Determine every caller of to_f64 and which earlier parsers already lost information. For integer-only roles validate before the conversion, including bounds, tensor indices, sizes, counters and enumeration codes. Do not globally disable legitimate floating calculations. An exact decimal-to-float projection must carry a documented contract or an explicit refusal. Record one accepted case, one rejected case and the precise diagnostic for each affected API. Test CLI, server, JS and worker where present. Reuse LocalizedMessage codes, with English and Italian coverage for changed diagnostics. Configuration belongs in the existing framework configuration or seed-defined settings as appropriate. Mathematical constants and test oracles have a different role from operational defaults.

**Exit.** A reader can follow a value to the exact conversion point. Accepted exact values retain identity. No new arithmetic implementation or shadow dictionary appears.

## 3. R2 · Restore structural and indexing invariants

### 3.1 Entity and seed audit

Inventory every entity, extend-entity, view, field, key map, enum reference and seed block in the component. Include framework extensions, data files, generated references, status transitions and migrations. Compare declaration, actual reader, writer and at least one test. Mark unused, metadata-only, executable or unresolved. Count from the actual pin. Never delete an entity solely because a provider does not read it.

Check EnumerationType, Enumeration, EnumGroupMember, relatedEnumTypeId, parentEnumId, sequenceNum and Uom references. Distinguish an enum type from an enum record of type EnumGroup. Inspect both inline seed-data and data/MathData.xml. Audit classifications separately from executable laws. Run compare#MathVocabulary online and with an offline input. Preserve the established behavior already recorded in N03. Avoid parsing only the addon XML on the server.

For Eng2DEuclideanSpace, Eng3DEuclideanSpace and EngSpaceTime, load fresh, reload twice, restart, then upgrade a pre-existing database with intentionally reordered members. Test explicit sequences, missing sequences, ties and group membership from different enumeration types. If consumers require a stable order and no other mechanism already supplies it, propose a data-only fix respecting X,Y,Z,time order. Never silently renumber a user's existing group. Make the migration idempotent and preserve the original scientific interpretation. Verify every index base independently.

### 3.2 Witness for the original matrix question

Use the following mathematical fixture. Translate it into accepted syntax from Language.md. Retain the actual .math and generated seed XML alongside the test. A declaration on its own does not prove that the compiler emits a Matrix rather than a Tensor. Inspect the emitted entity class for each route.

~~~text
I = (east, west)
J = (pressure, temperature, flow)
K = (low, high)
v = (1, 2) over I
A = [[1,2,3], [4,5,6]] over I × J
B = [[10,0], [1,2], [0,1]] over J × K
T[i,j,k] = 100 i + 10 j + k for the local zero-based oracle
~~~

The product AB must be [[12,7],[45,16]]. Changing J to (flow,pressure,temperature) requires A columns (3,1,2) and the corresponding B rows (3,1,2), expressed here as one-based permutations. The product is unchanged. With only A numerically permuted under fixed B order, the first row becomes (31,4). If labels expose the mismatch, require a deterministic reindex or refusal. No software can detect a dishonest value permutation with unchanged labels in general. Use the independent oracle to detect that fixture corruption.

Run through each of the following.

1. Read the raw seed records for v, A, B and T, including set types, owner keys and generated group member order. Locate MmdtIndexType, MmdpIndexSet, component-free Vector, TensorAxis and tuple representations. Record how two different axes of equal size are distinguished.
2. Persist two instances of one definition with different member order. Clear process state and reload by ID. Verify named element T[west,flow,high]=121 in both cases using permuted data. Include duplicate labels with different stable IDs.
3. Pass A into another model. Inspect both the producer's and consumer's reconstructed axes. Test distinct equal-length sets with different keys. Preserve legacy positional matrices that do not declare semantics. Avoid auto-alignment by label, lexicographic sort or dimension alone.
4. Repeat with a native Matrix/MatrixComponent path, not just tensor lowering. Compare the observed identities across sources. If they disappear, report the first lost link, not merely a missing field.
5. Verify the one-owner rule and definition/instance distinction for MathModelData. A generated result must identify its actual run. Test invalid mixed ownership through a service and through seed loading. Check actual transaction participation given use="nontransactional" on MathModelData. Do not infer rollback behavior from an XML attribute.

### 3.3 Mesh, geometry and provenance

Use get#MeshMatrix and get#GraphMatrix exactly as installed. Read actual rowCells and columnCells, compare by key, and preserve the graph's directed −1/+1 convention. Test ∂₁, ∂₂ and the coboundary transpose. Repeat with shuffled IDs, a triangle, tetrahedron and the two-cell balance. Verify orientation agreement Y and disagreement N. Test an unassigned physical boundary in a topology-only call. Invalid dimension, unknown orientation and cross-mesh incidence must fail with context.

Run THREE independent paths.

- Standalone inspection or dense export. Preserve the existing invocation without a model. Retrieve all components, position and value. Document what the standalone Matrix can answer from its ID alone.
- Model-based scientific derivation. Use an instance meshId or graphId and existing selected groups. Resolve the operator, dimension, ordered row and column identities and generating run. Test an existing MathModelData linkage with two matrix uses and two groups. Check whether a link with matrixId and meshGroupId is legal, read, exported and preserved. Do not assume a field combination is valid merely because XML accepts it.
- Reuse of that matrix by another model followed by source edits. Reorder members, change a sign and replace one cell in a disposable copy. Ask which input created the original and which rows corresponded to its output. Distinguish reconstructible, drift detectable only and unknown. A hash can detect change but cannot restore the original data. Use existing versioned records or preserved inputs first. No overwrite of earlier evidence.

For two meshes, use independent named model contexts and a declared transfer before considering an aggregate mesh structure. For a geometric transformation check existing source and target frame relationships using CoordinateSystemTransformation. Test a rotated frame independently of an axis permutation.

Audit peak memory as well as numeric payload. In src/mesh.rs inspect record_count, members, rows, allocations, serialization and effects of a concurrent membership change. A count times 24 bytes is a lower estimate. Test limits immediately below and above the threshold and ensure a rejected request leaves no partial writes. Follow docs/Meshes.md for optional sparse work in order of readers, provider handoff, writers and named model inputs. Verify missing means zero only for MtSparse, reject duplicate/out-of-range coordinates and avoid dense expansion before checking the budget. Retain rejection of unsupported sparse persistence until every required reader is ready.

## 4. R3 · Execute finite laws with existing mechanisms

**Reason.** A classification is cheap to store. The scientific value is the ability to exhibit a counterexample, explain exactly what was tested and bind a second realization without rewriting the law.

### Start with existing language and data

Read S11–S19 and Language.md §§2.5, 8.4–8.6, 11.9–11.14. Trace a comparison from parser to Boolean output. Compare the code for predicates, equations, solver constraints and numerical residuals. A scalar residual of zero has different semantics from a Boolean false. A category equation or classification is not automatically executed.

1. Compile the smallest Boolean equality and membership case. Inspect Transformation, TransformationOperand.operandIndex, parentTransformationId, results, linkage and variable identity. Reuse typed formals and hygienic expansion. Test a nested binder and shadowed name.
2. Before adding any keyword, exercise the documented expressions a mod n, remainder(a,n), any(m) and ¬any(¬m). For a positive modulus include a negative input. Test gather if the carrier uses table lookup. Confirm the selected provider actually implements the paths. Existing spellings in Language.md do not imply every provider supports them.
3. For each law form a finite mask of predicate values. Reduce to a single Boolean on the correct axes. Independently search for a counterexample using find where the provider supports the predicate and finite domain. If no provider supports a formulation, use an existing finite table path or report the missing kernel. Keep computation in the numerical provider and orchestration in Moqui. No per-tuple EntityFacade call.
4. For an empty domain verify mathematical empty AND/OR conventions. If the tensor representation rejects zero length, handle the declared empty domain at the binding or validation layer before a kernel, or report a precise unsupported case. Do not equate missing data with an empty set. Require nonempty group and field carriers.
5. Associate laws through the owning MathModelDef and MathModelData. Start with current roles and the existing catalog. Verify two definitions can use the same expression with different intended roles without changing each other. Respect ownership rules by hygienic expansion where sharing a raw ID would violate closure semantics. If an axiom cannot be distinguished durably from an arbitrary constraint, submit that narrow gap. Do not invent a proof status.
6. Reuse MdctComponent and role bindings. Keep the executable definition separate from an abstract MmtDesignPattern. Verify classification and backward discovery with get#MathPatternImplementations and get#MathModelDefComposition. A successful instance check must not promote the template to a universal theorem.

### Deliver two executable witnesses

Use the exact carrier tables and expected values from guide §5. For each deliver accepted .math, corresponding translator-generated seed XML, one independent oracle, service result, source-free rerun and one failing variant. Fixture names such as FiniteZ3 and BinaryPlane are suggestions for test data, not production identifiers.

- **Z3.** Test closure by every returned ID, the designated identity and inverse in both orders, all 27 associativity triples and nine commutativity pairs. Verify an out-of-carrier result is reported before attempting an invalid table lookup. Apply the two guide mutations. Capture law, bound IDs, actual left and right results, revision and complete scope. Never change approved data to create the fault.
- **Binary plane.** Verify the two-element field including 0 ≠ 1, all field laws and inverses only for nonzero elements. Reuse one additive-group law on the field and the four vectors. Prove the binding scopes are independent. Verify scalar action and both distributive laws, scalar identity, compatibility and unique coordinates. Run the defective zero action with a nonzero vector. A single failure is enough to refute the claim. A success needs complete coverage.
- **Budget.** Estimate tuple count with checked arithmetic before expansion. Test a threshold crossing without allocating a Cartesian product. Prefer streaming or blocked evaluation through existing mechanisms for larger carriers. Preserve unknown or incomplete status if interrupted. An exact finite test is different from sampling or a floating approximate check. Keep existing configuration limits and require evidence of a gap before adding a new one.

Record a law report in test evidence using existing outputs and run IDs. Include inputs, intended domain, operation version, expected tuple counts, actual coverage, numerical policy, first witness and termination reason. A test report needs no new production table.

## 5. R4 · Preserve the meaning of execution

### Service protocol

Use the verified namespace moqui.math.MathServices (S21). Invoke services via the normal effective user and EntityFacade. Resolve exact parameter names from the installed XML. No direct SQL shortcuts in application behavior.

| Order | Existing path | Expected observation |
|---|---|---|
| 1 | check#Math and compare#MathVocabulary | Valid or localized diagnosis. No write. Compare DB and offline vocabulary including a new test unit |
| 2 | translate#Math | Inspect xmlText, sourceMap, definitions and models. Keep stable seed output and typed bindings |
| 3 | load#Math with persist=false | Dry load leaves no durable definitions, instances, inputs or outputs |
| 4 | load#Math with persist=true | Coherent stored closure. Inject failure after parent creation and confirm rollback from a second connection |
| 5 | read#MathModel for an instance | Compare semantic ownership and keys. A write envelope may include read-in components beyond the instance closure. Compare like with like |
| 6 | get#ProviderStatus and run#MathModel | Confirm actual engine, status, requested outputs, input version and history. Repeat from stored ID without source after restart |
| 7 | run#Transformation | Exercise a standalone small operation and a residual. Respect its own persistence contract |
| 8 | run#ConnectedMathModels | Use for solved outputs. A joint optimization or physical equation assembly must not be split into sequential solves |
| 9 | validate#MathCatalog, find#MathModelDefsByCategory, get#MathModelDefCategories | Check discoverability, temporal validity and permissions. A catalog permission grants no implicit run permission |
| 10 | store#MathModelDefComposition and update#MathModelDefStatus | Verify released closure immutability, replacement and the effective asOf used by readers |

### Solver and verification corrections

- Preserve TtFind with no operand and no reported objective, including reload. Compare min 0 as a legacy formulation with its own objective. For x+y=3 over bounded integers verify assignments, not a particular witness. Test a contradiction separately. The existing x²=4 witness is bounded integer evidence. The real nonlinear case in S25 expects a Clarabel rejection. Do not announce a real nonlinear solver from that result.
- S24 maps approximate and full infeasibility to one normalized status, and two failure causes to Stalled. Preserve the native termination reason in existing run diagnostics. Unit-test the mapping directly, including Stalled, without manufacturing an unstable physical case. Distinguish no certificate, certified outcome, relaxed outcome and time/iteration limits. A finite law verifier must not treat a relaxed status as proof.
- S24 emits a literal message containing “1 solve” after success. This is not an independent invocation counter. Inspect Clarabel and tests. Instrument the actual submission in a test adapter or existing hook and assert the count for the joint problem. Mutate the harness to submit twice and require detection.
- Preserve the thermal junction example at T=80 and ±40, the three-port result 62.5 and flows 75, −22.5, −52.5, and the changed orientation. Recheck DAE initial correction and signed residuals. Avoid panic-based error matching. Repeated observation must not change scientific state.
- Recheck shared numerical assertions. Require expected shapes before flattening and reject NaN, infinity, truncation and empty unexpected outputs. Document the intentional ONNX [1,4] to [4] conversion only at that contract. Test [2,2] and an extra output failing.

### History, operations and permissions

Use the FEM run test S23 as the starting point. It replays an old setting by editing the test source. Distinguish that evidence from a service that can replay a run by ID. Start with recorded effective values and derived quadrature, then qualify the current provider list one at a time. Capture active settings, actual method, provider version where available, dtype, deterministic seed or supplied randomness and input versions. Use existing run result and parameter mechanisms. Never place secrets or unauthorized input bodies in the log. Test default changes and deliberate overrides. Preserve a clear “cannot reproduce” outcome when inputs are missing.

Exercise the current read, run, edit and catalog permissions separately. Include stale caches and a second principal. Inspect any disable_authz block, service-level guards and permitted projections. Verify English and Italian messages for new or changed diagnostics. Use MoquiConf.xml for operational defaults where appropriate, existing ParameterDef settings for numerical method choices and existing localized messages. Never equate a service call with an authorized read of every referenced entity.

Check transaction boundaries explicitly. The XML run#MathModel uses transaction="ignore". Locate the inner transactions and test an injected failure. Distinguish a retained failed-run record from a partial definition. Concurrent edits must select a consistent revision or report a retryable conflict. Use real barriers and two independent connections. Avoid holding a transaction lock across long calculations. Verify existing ServiceJob and ServiceJobParameter capabilities before using them. A retry must not apply a second optimizer step. ECA integration is optional and must respect commit ordering.

## 6. R5 · Complete the previous plans without restarting them

The attached register copies the 53 N and 63 MC cases at the pinned revision. These reports span older revisions and may describe different builds. The 55 historical PASS rows, eight PARTIAL and 53 NOT RUN are provenance, not this release's verdict. The additional R cases are independent review checks. Fill in the fresh status and attach actual evidence. Never convert historical NOT RUN to PASS based only on a document.

| Previous cases | Remaining decision or proof |
|---|---|
| N01–N04, N07–N09, N11–N19, N21–N27, N31–N33, N49 | Regress at the current pin. Keep scoped successes. Review N15's invocation count and N17's named problem structure separately from a hash |
| N05 | Show resolved glyph and original source span with a declared n and boundary normal. Reuse translate#Math and sourceMap before extending UI |
| N06 | Reconcile the stale cross-reference to N13. Exercise both permutation and actual execution of an empty neighborhood. A zero left side with a positive demand must remain infeasible |
| N10 | Rerun M039 recursion, ambiguous ports and M040 on the stored path. Confirm no writes or provider launch |
| N20 | Split supported integrality from absent convexity inference. Never infer nonconvexity from failure to classify. Keep unimplemented analysis explicit |
| N28–N30 and MC51–MC56 | Keep concrete external CFD claims locked to executed cases. An interface test or substitute is not a real solver run. Require conservation, units, mesh transfer, pressure gauge where relevant, cancellation and reproducible case files |
| N34–N37 | Verify control and parameter identification first. For x₁=2+u and J=x₁²+u²/2 the bounds [−1,1] yield (−1,1.5). Lower −2 yields (−4/3,4/3). Fitting y=ax on (1,2),(2,5) yields a=2.4 and SSE=0.2. Verify the design row (1,2,3,6) gives 38 and normal log likelihood includes log σ |
| N38–N42 | Check named axes using asymmetric equal-length matrices, tiny BERT/GPT, tied weight gradient 5 versus independent (2,3), expert pairing 4 versus 8, deterministic denoising with fixed noise. Preserve alternate engines and report device-specific evidence |
| N43–N48, N50–N53 | Core-only install, projections and caches, catalog validity, concurrent update, rollback, job retry, browser review, pilot and full verification. N43 and N45 still have partial evidence |
| MC01–MC19 | Reconcile composition register with stored examples and catalog checks. Protect pattern, implementation, occurrence and service-arrow semantics. Preserve existing operator forms |
| MC20–MC42 | Keep CategoryObject key and permission tests. Resolve real article hooks only through authorized components. Compare prepared data and catalog tokenizer path. Test different vocabularies of equal size, padding, mask and actual frozen parameters |
| MC43–MC50, MC57–MC63 | Recheck connected workflows, absent providers, external derivative boundary, reload, isolation and offline use. Distinguish compile-time neutrality from actual backend availability |

For N6 use accepted operations first. Do not implement an entire statistics DSL for one design-matrix example. For N7 keep the historical six-axis catalog examples and verify a seventh axis loads through metadata. Use the existing screen and real browser where available. Pilot with domain readers using counterbalanced tasks. Record correctness, time and misunderstandings, or NOT RUN if no participants.

## 7. Release sequence and stop conditions

| Delivery | Required result before moving the release label |
|---|---|
| A · R0/R1 | Baseline, type ledger, precision and vocabulary probes. Every confirmed silent corruption corrected or affected path explicitly blocked |
| B · R2 | Index and source-free matrix witness, structural exports preserved, model-specific lineage report, migration and rollback checks if applicable |
| C · R3 | Z3 and binary-plane fixtures with law reports, negative witnesses and a clear statement about unsupported execution. No new schema by default |
| D · R4 | Provider status semantics, real invocation measurement, replay evidence, permissions and transaction tests |
| E · R5 | Complete N6 and N7 tasks that the release advertises. Reconcile all N and MC rows. List pending integrations and conditions for unlocking each |
| F · Final | Build from a clean checkout, repeat full verification, publish evidence and limitations with the change set |

Work on independent branches of the plan may continue while an extension is blocked. Do not declare the whole backlog complete when a provider, pilot or integration is untested. A smaller release may be designated “verified core” only if all core checks pass, unsupported capabilities are explicitly excluded, and each remaining row has a reason and owner. A failing scientific or authorization invariant on any advertised path blocks that path. The current scope never requires a universal proof assistant, every Hugging Face model, or a new CFD engine.

### Deliverable checklist for the agent

- A typed-value ledger and source map with exact changed files and the first boundary that lost meaning.
- Small executable examples, their generated seed XML, named service calls, negative mutations, independent results and restart evidence.
- A diff grouped by root cause. Keep fixes, fixtures, documentation and any separately approved seed migration reviewable. Report whether the schema remained unchanged.
- Updated Language.md, Verification.md, Meshes.md, MatrixBases.md decision status, catalog notes where affected and both original registers. Preserve past measurements.
- Fresh CSV results with exact commands, SHA, build profile, DB/worker/hardware, evidence path, owner and remaining limitation. Include failed, skipped and ignored counts and the isolated baseline comparison.
- A release note distinguishing working examples, supported semantics, rejected input and items that need a separate decision. If a capability could not be implemented through existing structures, present the counterexample before proposing an extension.

## Appendix A · Suggested first five experiments

Start here if time is short. Use disposable fixtures. These tests decide the need for changes more reliably than an entity diagram.

1. Pass the neighboring large integers as exact strings and typed host integers using an audited test path. Compare the live DB value, Oxide outcome, to_f64 caller and provider input. Record the first collision or successful rejection. A rounded input constructed inside JS invalidates the experiment.
2. Run the existing set fixture without changing syntax, then reorder one set with its values and record the keys of every emitted object. Check the original consumer and a second model after restart.
3. Save the two-cell matrix through the current standalone service. In another process start from the matrix ID alone. Then repeat starting from a model and run ID. List exactly which of mesh, group, k, row 1 and column 1 can be recovered in each situation. Distinguish current object state from historical state.
4. Evaluate the documentation's Boolean idiom against a finite mask and after a single bit is flipped. Record whether the compiler, binder, operator inventory or provider is the first blocker. Use the resulting route for the exhaustive witnesses.
5. Translate the existing FindJunction example from test/MathFind.spec.js. Run once from text and once by ID. Then run the analogous law check using an explicit finite table or mask. A feasibility solution supplies a witness. It does not certify every assignment.

### Index of additional register cases

| Cases | Work |
|---|---|
| R001–R004 | Baseline and inventory |
| R005–R013 | Inherited numeric contracts |
| R014–R029 | Sets, geometry, mesh and provenance |
| R030–R041 | Predicates, finite algebra and verification scope |
| R042–R052 | Execution, historical settings, authorization and concurrency |
| R053–R055 | Closure, evidence and change control |

### Additional primary code references

- [Language.md · 90–94](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/Language.md#L90-L94)
- [Language.md · 670–676](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/Language.md#L670-L676)
- [Language.md · 719–725](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/Language.md#L719-L725)
- [Language.md · 1464–1476](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/Language.md#L1464-L1476)
- [MathServices.xml · 15–134](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/service/moqui/math/MathServices.xml#L15-L134)
- [MathServices.xml · 156–206](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/service/moqui/math/MathServices.xml#L156-L206)
- [MathServices.xml · 302–406](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/service/moqui/math/MathServices.xml#L302-L406)
- [mesh.rs · 70–173](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/src/mesh.rs#L70-L173)
- [compare.rs · 1–60](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/crates/math-engines/src/compare.rs#L1-L60)
- [Meshes.md · 1–90](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/Meshes.md#L1-L90)
- [CompositionPlan.md · 1–31](https://github.com/moqui-industrial/moqui-math/blob/10f8785ed817b19ac0479da905903edc68723b0a/docs/CompositionPlan.md#L1-L31)
