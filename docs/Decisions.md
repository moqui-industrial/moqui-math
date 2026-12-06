# Architecture & Language Decisions (`moqui-math`)

Pinned framework baseline:
- `mr-moqui` commit: `b29e052d4a80ef507c8575970eb59ce6328695f4`
- `moqui-math` baseline commit (`mr-moqui` branch): `aba93d866080a5e0e3dc6a64e37202d452ea4c2f`
- Baseline regression run (`./moq test --nobuild moqui-math --db fresh`): 3 features passed, 0 failed in 0.2s feature time (171.38s total with fresh DB load).

## Core Architectural Decisions (D1–D13)

Numbered as in the plan (*Piano di implementazione linguaggio .math in moqui-math su MR-Moqui*), which is the
reference: tests, error messages and `docs/Porting.md` cite these numbers. Before the review of 2026-12-05 this
table used a different numbering (for example D7 named `ode_solvers`/`nalgebra` and D8 the no-fallback rule); it
was realigned to the plan then.

| ID | Decision | Rationale |
|---|---|---|
| D1 | `.math` is declarative only: definitions, equations, problem statements. No loops or conditions as statements, I/O, queries, service calls, entities or EECA. | "SQL of mathematics" scope. |
| D2 | Every construct ends in a moqui-math entity. What is missing is added as seed data (M1); the entity schema does not change. | Metamodel first. |
| D3 | The logic lives in moqui-math: services in `service/moqui/math/`, a native crate beside `component.xml`, library crates in `crates/`. | Explicit request. |
| D4 | Entry points: `run#MathModel` now, and `<script location="….math"/>` after the upstream addition T9.3. No `service type="math"`. | Decision of 4 December. |
| D5 | Only pure-Rust crates in the `moqui` process: `cargo tree -e build -i cc` on the component crate stays empty. | MR-Moqui `docs/Build-Test.md`, *Native code and C libraries*. |
| D6 | C/C++ engines (LibTorch, HiGHS, SCIP, ONNX Runtime, OpenCV) and OpenFOAM run in `moqui-math-worker`, a separate process with a versioned protocol, modelled on `mr-gpl-helper`. | Approved 5 December; also isolates native crashes. |
| D7 | No JIT, even where a crate offers one (DiffSL of diffsol): ODEs are evaluated by interpreting the IR. | MR-Moqui *No JIT* rule. |
| D8 | Excluded: JAX, Jena and Oxigraph, PETSc/TAO, OR-Tools, good_lp. Graphs remain declarable as data. | Decisions of 4 December. |
| D9 | Syntax: that of the examples document, made normative by Appendix A of the plan. | Decisions of 4 December. |
| D10 | Inference first; training (`TtOptimizer*`, `MmsmLibTorchTraining`) is outside the plan. | Scope. |
| D11 | Regression budget: raised when needed, after measuring, with the measured time in the commit. Heavy checks stay in the acceptance suite. | Approved 5 December. |
| D12 | 1-based indices in `.math` text; converted to moqui-math's 0-based indices in one place (`lower::index_base`). | Approved 5 December. |
| D13 | `MathModelSolvingMethod` enums name a method or an engine. A method resolves to an engine through `<moqui-math><method-engine/>` in the conf, with no silent substitution: if the engine is missing, the run fails and the message lists the alternatives. | Consistency with the existing seed. |

## Reopening of M3–M8 (review of 2026-12-05)

The review of commit `0403366` (file *Correzioni M3-M8.md* beside the plan) found that a `.math` file never
reached a numeric result, although every test was green. It supersedes the final report of the previous agent.

| Milestone | State | Reason |
| --- | --- | --- |
| M0, M1, M2 | closed | — |
| M3 translator | reopened | the seed loses the mathematics: no `TransformationOperand` in the whole corpus, objectives and constraints without expressions, `≥` emitted as `TtLessEqual`, no decision variables, bounds or parameters; one golden only, regenerated from the output |
| M4 services | reopened | `run#MathModel` does not execute models, ignores `inputs`/`outputs` and `<method-engine>`, returns empty results for an unregistered engine, records no `MathModelRun` |
| M5 providers | reopened | providers not compiled from the IR; diffsol replaced by a hand-written implicit Euler; recipes MHA, PE, RoPE missing |
| M6 worker | partial | protocol and security tested; the supervisor never sends work |
| M7, M8 | not started | worker features without dependencies; no native engine |
| M9, M10 | to be reviewed | `docs/Porting.md` marked as ported what did not exist; reset to the real state |

Work proceeds in the order A–F of that file, one commit per point, and closes only when the specs of point E
(one spec per Appendix C oracle, starting from `.math` text and calling `run#MathModel`) are green.

### Point B: the seed carries the whole model

- **Exceptions to D2, approved by the user on 2026-12-05.** Three changes to the entities, because the seed
  alone could not hold what the text says: `MathModelDefContent.contentHash` (sha256 of the `.math` source);
  `Transformation.mathModelDefContentId` with its relationship, for a function implemented by a content
  (`f : … implemented by "x.onnx" (Onnx)`, transformation type `TtOpaqueFunction`); `arrayChecksum` of
  `VectorContent`, `MatrixContent`, `TensorContent` widened from `text-short` to `text-medium`, filled and checked
  by the server before a run (T7.2), since the translator does not read the manifest.
- **Seed additions (M1 style):** `EngNDEuclideanSpace`; `TtTensorCos`, `TtTensorSin`; `TtOpaqueFunction`;
  `UT_ANGULAR_VELOCITY`, `UT_KINEMATIC_VISCOSITY` with the units `ANGVEL_rad_s` (`rad/s`) and `KVISC_m2_s`
  (`m2/s`); `PcSobel` with `SobelDx`, `SobelDy`; `MmdpBcEmpty`.
- **Corpus:** `openfoam_cavity.math` declares the mesh bounds, cell counts and grading it uses, and its unknowns
  `u`, `p` (approved: an undeclared symbol is `M003`, so the corpus had to declare them); the new negative case
  `errors/undeclared_mesh_symbol.math` keeps that rule.
- **Goldens** are written by hand from `docs/Language.md` section 8 and compared as sets of records in canonical
  form; `MathIr` keeps every record (it used to key operands and components by their parent and lose them), and
  `seed → MathIr → seed` is tested on the whole corpus.

### Point C: a service that runs

- **Engine.** `run#MathModel` takes the engine of the model's method from `<method-engine>` of the conf (D13); the
  code holds no list of methods or engines. A model without `solved by` runs as `MmsmDirect`. An engine runs in
  the server when the registry of `src/engines.rs` has it, in the worker when the worker's `Hello` offers it;
  otherwise the run is refused with the engine, the reason (for example `worker non installato`) and the methods
  whose engine is available. A method absent from the table is `nessuna engine per <metodo>` with the same list.
  An engine of the worker is refused until point F sends it `Compile`/`Execute`.
- **Inputs and outputs (T4.2–T4.3).** `inputs` gives numbers, lists, lists of lists, members of a set (a list of
  names) or `{location}` of a `.npy` under `data-root`. A name that is not a symbol of the definition, a computed
  symbol, an unknown, and a symbol that has no value when the engine needs it are errors that cite the `.math`
  file, line and column, through the translation's source map (an undeclared name cites the definition). An output
  the engine does not produce is an error: a run never returns empty results.
- **Runs (T4.5).** The model's records are written (create or update) before the run, so that the run and its
  results can point at them. `MathModelRun` keeps start, end, duration, `parameters` (source, method, engine,
  inputs, outputs), `messages`, `hasError`/`errors`. The entity has no status field and D2 forbids adding one, so
  the state is the type of the run's last `MathModelEvent`: `MmetStart`, then `MmetCompleted`, `MmetTimeout`,
  `MmetCancelled` (seed additions) or `MmetDiverged` on an engine error. Each result is a `Tensor`
  `<runId>_Out_<n>` (with `symbol`) linked by a `MathModelData` with `generatedByRunId` and purpose
  `MmdpModelOutputs`. Up to 64 KiB it returns in `results` as a number or nested lists and is stored as
  `TensorElement`s; above, it is a `.npy` in `run-root/<runId>/` with a `TensorContent` (`arrayChecksum`
  `sha256:…`) and returns as `{location, shape, dtype, sha256}`. The service has `transaction="ignore"` and writes
  each record in its own transaction, so a failed run keeps its state and message.
- **Timeout (T4.6).** The plan runs on its own thread; past `max-run-seconds` the run is `MmetTimeout`, the plan
  is told to stop (the evaluator checks before each transformation) and nothing it gives later is stored. Tested
  in Rust with a 50 ms limit, because the conf counts whole seconds and a one-second spec would take the
  component past its regression budget. `async=true` is refused with a message: not done yet.
- **Status.** `get#ProviderStatus` lists the registry's engines with version and capabilities, the worker's engines
  from its `Hello`, the method table with whether each engine is available, and the worker's state.
- **Language (needed by the ODE oracles of point E).** `ẋ`, `ẏ₁`, `ẍ` (precomposed, or with a combining dot or
  diaeresis) are the time derivative of the symbol without the mark; `·` between scalars is `TtTensorMul`;
  `starting from` on a definition without unknowns gives the initial state of the equations `ẋ = …`, in their
  order.

### Point D: providers compiled from the IR

- **One reading of the DAG.** `Eval<T>` walks the model's transformations in topological order; the element type
  says what an engine needs from it: `f64` (reference, faer, the ODE right side), `Dual` (exact gradients for
  argmin and the ODE Jacobian-vector product), `Quad`, a polynomial of degree ≤ 2 in the unknowns (Clarabel's
  `P`, `q`, `A`, `b`; Pumpkin's linear constraints with integer coefficients). `Problem` (`problem.rs`) reads the
  optimization records of Language.md 8.5 once for all three solvers. `Eval` also takes values for records and for
  transformations, which is how unknowns, ODE states, `t` and the derivative nodes `ẋ` of a right side are set.
- **Capabilities are enforced.** `compile` refuses a model with an operation the engine does not list, naming the
  operation and its record (the `.math` line through the source map). `docs/Providers.md` lists each engine's
  operations; `tests/providers_doc.rs` checks the list against `capabilities()` both ways.
- **No solution is an answer.** Clarabel's `Infeasible`/`Unbounded` and Pumpkin's `Unsatisfiable` return the status
  with no values; `run#MathModel` accepts a missing output only with one of these statuses.
- **diffsol without DiffSL (D7).** diffsol 0.20 with nalgebra, closures over `Eval`. BDF for `MmsmOdeBdf`,
  Tsitouras 5(4) for `MmsmOdeRungeKutta`. Tolerances and the number of samples are seed defaults
  (`OdeRelTol` 1e-10, `OdeAbsTol` 1e-14, `OdeSampleCount` 101), equally spaced on `let t ∈ [t₀, t₁]`.
- **Recipes.** MHA, PositionalEncoding and RotaryEmbedding follow the groovy-math decompositions
  (`standard_mha`, `sinusoidal`, `rotate_half`); `TtTensorGelu` honours `GeluApproximate` (default 0, exact), where
  it used the tanh form before. Parity is tested from `.math` text against the groovy-math goldens copied with their
  checksums into `test/fixtures/groovy-math`. The evaluator's product accepts a batch on the left
  (`[…, m, k] · [k, n]`, as `torch.matmul`).
- **Robertson's oracle (decided with the user, 2026-12-06).** The published SUNDIALS outputs at t = 0.4, 4, 40 come
  from solves at rtol 1e-4 and differ from each other by up to 5e-4, so they cannot check 1e-4. The oracle is the
  reference of the Bari Test Set for IVP Solvers (ROBER, Table II.10.3, RADAU in extended precision) at t = 10¹¹,
  with 1e-4 relative; diffsol's BDF is within 1e-6.
- **Language.** Three values were lost without a word and are now right or an error:
  - A named argument before the `;` of a call (`PE(x, maxTimescale = 100)`) became a second `TotSingle`. It is now
    M006, with the form to use: `PE(x; maxTimescale = 100)`.
  - A run of superscript digits was one exponent per digit, so `10¹¹` was 10^1^1 = 10. It is now one number.
  - A bound or value written as arithmetic of numbers (`[0, 10¹¹]`, `3·10⁷`) was dropped, because only a literal
    was read. It is now computed.

### Point E: the oracles through the service

- `test/MathOracles.spec.js` has one feature per oracle, each from `.math` text through `run#MathModel` with the
  engine of its method: ortools-lp, production plan (scalar, and indexed with `I`, `J` and the data from `inputs`),
  energy dispatch, ‖A‖_F, Rosenbrock, queens, damped oscillator, Robertson. `test/MathRun.spec.js` (point C) has
  matrix-product, the unregistered engine, the missing permission and the recorded `MathModelRun`.
- ortools-lp is `solved by InteriorPoint` in the spec: the corpus file says `Simplex`, which is HiGHS in the
  worker (point F).
- The language has no set without members: the indexed production plan declares `I` and `J` with members and the
  spec replaces them from `inputs` (in another order, with the data permuted, so the result shows whose they are).
- A run stores the outputs asked for (or the model's default ones) and the objective, not every tensor the engine
  computed on the way.
- Two features of `MathServices.spec.js` (the `MmsmJax` refusal, `worker non installato` for LibTorch) were removed:
  `MathRun.spec.js` asserts the same refusals and more.

### Point F: the worker

- The supervisor sends `Compile`/`Execute` and checks the outputs (sha256, shape, inside the run directory); it
  handles crash, timeout, restart with backoff, another protocol version and `worker-processes` parallel processes.
  Protocol 2: `Compile` names the engine and the model (the worker needs the model's records for OpenFOAM).
- `worker-path` is resolved like the roots: relative to the runtime directory unless absolute.
- The tests use a fake worker (`examples/fake_worker.rs`), never the real one, and never one the host builds.
- M7 and M8 stay open: `tch`, `ort`, `highs`, `russcip` and `opencv` are not dependencies of the worker, so it
  offers no engine and `Execute` answers `ENGINE_NOT_BUILT`; their Porting.md rows stay `da fare`.
- `validate_openfoam_case` compared group names with mesh group ids and read a field that does not exist
  (`dataPurposeEnumId`); it now compares the boundary-condition `MeshGroup` ids with the `meshGroupId` of the
  model's `MmdpBc*` data, with a positive test on the cavity golden and a negative one without Γ_fb.
- A run with input sets is refused in the worker: the protocol carries tensors only.

## Language Design Decisions (12 Points)

1. Canonical pattern recognition (`x W + b` → `TtAffine`) alongside explicit operator form.
2. 1-based indexing at surface syntax; 0-based conversion isolated to `lower::index_base`.
3. LP/MILP stored as canonical expression DAG; solver matrices derived by the executor.
4. `∀ ℓ ∈ L:` unrolled for fixed sets, vectorized for data-driven sets.
5. `model M ≔ M₀` copies parameters from `M₀` then applies `where` overrides.
6. Unit symbols mapped to Moqui `Uom` IDs during lowering, found in the seed by abbreviation (superscripts read as digits: `m²/s` → `m2/s`).
7. Role binding by explicit `role = arg` or symbol homonymy only (never positional).
8. ASCII aliases always accepted (`:=`, `<=`, `>=`, `in`, `R^{...}`, `sum_{...}`, `'`, `dot(x)`, `ddot(x)`, `-label->`, `|->`).
9. Comments start with `%`.
10. Section headings (`Mesh.`, `Physical properties.`, `Boundary conditions.`, `Equations.`, `Solver control.`, `Numerical scheme.`) map to `ParameterDef.purposeEnumId`.
11. Graph (`graph Name`) and finite category (`category Name : Small`) declarations map to `Graph`/`GraphVertex`/`GraphEdge` and `Category`/`CategoryObject`/`Morphism` without execution bindings.
12. Independent oracles and tolerances defined per model family in `docs/Porting.md` and verified in Rust + Moqui specs.

## Schema Provenance Diff (`groovy-math` vs `mr-moqui`)

Compared `groovy-math/src/main/resources/moqui-math/SCHEMA-PROVENANCE.properties` (synced `2026-09-25` from `moqui/moqui-math @ 7a6e7a50a188b9cd40d25eb9ef5f83a2064ad99f`) against `mr-moqui` `runtime/components/addon/moqui-math`:

- `entity/MathEntities.xml`: `groovy-math` sha256 `3748d57b...` vs `mr-moqui` sha256 `c9b9e376...` (adapted for `mr-moqui` entity conventions).
- `entity/MathViewEntities.xml`: `groovy-math` sha256 `28143729...` vs `mr-moqui` sha256 `64659e84...` (MR Moqui SQL adaptations for matrix/tensor projections and `ParametricPath.events` join on `approximatedFunctionId`).
- `data/MathData.xml`: `groovy-math` sha256 `283b1ac2...` vs `mr-moqui` sha256 `d57bdd67...` (includes `TtFilter2D` and MR Moqui seed updates).

## Testkit Probes (T0.5)

- **Acceptance suite discovery (`./moq accept --nobuild moqui-math --spec ProbeAccept`)**: `ProbeAccept.spec.js` under `test/acceptance/` is discovered and passes (`1 features: 1 passed`).
- **`skip(reason)` syntax**: `skip("probe skip syntax works")` in `when()` reports `SKIPPED (0.00s) probe skip syntax works` without failing the run.
- **Authz in specs**: Calling `ec.entity.find(...)` without `ec.artifactExecution.disableAuthz()` or `login(...)` fails with `User [No User] is not authorized for AT_ENTITY [...] action view` (consistent with `MathModel.spec.js` using `disableAuthz()` in `setup()`).
