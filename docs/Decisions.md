# Architecture & Language Decisions (`moqui-math`)

Pinned framework baseline:
- `mr-moqui` commit: `b29e052d4a80ef507c8575970eb59ce6328695f4`
- `moqui-math` baseline commit (`mr-moqui` branch): `aba93d866080a5e0e3dc6a64e37202d452ea4c2f`
- Baseline regression run (`./moq test --nobuild moqui-math --db fresh`): 3 features passed, 0 failed in 0.2s feature time (171.38s total with fresh DB load).

## Core Architectural Decisions (D1–D13)

Numbered as in the plan (*Piano di implementazione linguaggio .math in moqui-math su MR-Moqui*), which is the
reference: tests and error messages cite these numbers. Before the review of 2026-12-05 this
table used a different numbering (for example D7 named `ode_solvers`/`nalgebra` and D8 the no-fallback rule); it
was realigned to the plan then.

| ID | Decision | Rationale |
|---|---|---|
| D1 | `.math` is declarative only: definitions, equations, problem statements. No loops or conditions as statements, I/O, queries, service calls, entities or EECA. | "SQL of mathematics" scope. |
| D2 | Every construct ends in a moqui-math entity. What is missing is added as seed data (M1); the entity schema does not change. | Metamodel first. |
| D3 | The logic lives in moqui-math: services in `service/moqui/math/`, a native crate beside `component.xml`, library crates in `crates/`. | Explicit request. |
| D4 | Entry points: `run#MathModel` now, and `<script location="….math"/>` after the upstream addition T9.3. No `service type="math"`. | Decision of 4 December. |
| D5 | Only pure-Rust crates in the `moqui` process: `cargo tree -e build -i cc` on the component crate stays empty. | MR-Moqui `docs/Build-Test.md`, *Native code and C libraries*. |
| D6 | C/C++ engines (LibTorch, HiGHS, SCIP, ONNX Runtime) run in `moqui-math-worker`, a separate process with a versioned protocol, modelled on `mr-gpl-helper`. OpenCV and OpenFOAM were taken out on 2026-12-12 (V10). | Approved 5 December; also isolates native crashes. |
| D7 | No JIT, even where a crate offers one (DiffSL of diffsol): ODEs are evaluated by interpreting the IR. | MR-Moqui *No JIT* rule. |
| D8 | Excluded: JAX, Jena and Oxigraph, PETSc/TAO, OR-Tools, good_lp. Graphs remain declarable as data. | Decisions of 4 December. |
| D9 | Syntax: that of the examples document, made normative by Appendix A of the plan. | Decisions of 4 December. |
| D10 | Inference first; training (`TtOptimizer*`, `MmsmLibTorchTraining`) is outside the plan. | Scope. Replaced as a direction by G2. |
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
| M9, M10 | to be reviewed | the porting table (`docs/Porting.md`, since removed) marked as ported what did not exist; reset to the real state |

Work proceeds in the order A–F of that file, one commit per point, and closes only when the specs of point E
(one spec per Appendix C oracle, starting from `.math` text and calling `run#MathModel`) are green.

### Point B: the seed carries the whole model

- **Exceptions to D2, approved by the user on 2026-12-05.** Three changes to the entities, because the seed
  alone could not hold what the text says: `MathModelDefContent.contentHash` (sha256 of the `.math` source);
  `Transformation.mathModelDefContentId` with its relationship, for a function implemented by a content
  (`f : … implemented by "x.onnx" (Onnx)`, transformation type `TtOpaqueFunction`); `arrayChecksum` of
  `VectorContent`, `MatrixContent`, `TensorContent` widened from `text-short` to `text-medium`, filled and checked
  by the server before a run (T7.2), since the translator does not read the manifest; `manifestLocation` on the
  same three entities (2e (4)), the manifest that verifies the file, so that `contentKey` keeps its
  meaning in the schema: the tensor named in a container such as a `.safetensors` file.
- **Seed additions (M1 style):** `EngNDEuclideanSpace`; `TtTensorCos`, `TtTensorSin`; `TtOpaqueFunction`;
  `UT_ANGULAR_VELOCITY`, `UT_KINEMATIC_VISCOSITY` with the units `ANGVEL_rad_s` (`rad/s`) and `KVISC_m2_s`
  (`m2/s`); `PcSobel` with `SobelDx`, `SobelDy`; `MmdpBcEmpty`.
- **Corpus:** `openfoam_cavity.math` (today `cavity_flow.math`) declares the mesh bounds, cell counts and grading it uses, and its unknowns
  `u`, `p` (approved: an undeclared symbol is `M003`, so the corpus had to declare them); the new negative case
  `errors/undeclared_mesh_symbol.math` keeps that rule.
- **Goldens** are written by hand from `docs/Language.md` section 8 and compared as sets of records in canonical
  form; `MathIr` keeps every record (it used to key operands and components by their parent and lose them), and
  `seed → MathIr → seed` is tested on the whole corpus.

### Point C: a service that runs

- **Engine.** `run#MathModel` takes the engine of the model's method from `<method-engine>` of the conf (D13); the
  code holds no list of methods or engines. A model without `solved by` runs as `MmsmDirect`. An engine runs in
  the server when the registry of `src/engines.rs` has it, in the worker when the worker's `Hello` offers it;
  otherwise the run is refused with the engine, the reason (for example `worker not installed`) and the methods
  whose engine is available. A method absent from the table is `no engine for <method>` with the same list.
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
  `MmetCancelled` (seed additions) or `MmetDiverged` on an engine error. Each result is a record
  `<runId>_Out_<n>` of its own kind (Language.md 11.1; every one a `Tensor` until December 2026) linked by a `MathModelData` with `generatedByRunId` and purpose
  `MmdpModelOutputs`. Up to 64 KiB it returns in `results` as a number or nested lists and is stored as
  components; above, it is a `.npy` in `run-root/<runId>/` with its content record (`arrayChecksum`
  `sha256:…`) and returns as `{location, shape, dtype, sha256}`. The service has `transaction="ignore"` and writes
  each record in its own transaction, so a failed run keeps its state and message.
- **Timeout (T4.6).** The plan runs on its own thread; past `max-run-seconds` the run is `MmetTimeout`, the plan
  is told to stop (the evaluator checks before each transformation) and nothing it gives later is stored. Tested
  in Rust with a 50 ms limit, because the conf counts whole seconds and a one-second spec would take the
  component past its regression budget. `async=true` is refused with a message: not done yet.
- **Status.** `get#ProviderStatus` lists the registry's engines with version and capabilities, the worker's engines
  with the library behind each and its operations from its `Hello` (protocol 6, phase 3 section 7), the method table
  with whether each engine is available, and the worker's state. At startup the `<method-engine>` table is checked
  against the known engines (the registry's and `WORKER_ENGINES` of `src/conf.rs`): an unknown one is a warning in
  the log, then an error when a run asks for it, never another engine in its place.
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
- The language had no set without members then (phase 2 added them, F2 below): the indexed production plan declares
  `I` and `J` with members and the spec replaces them from `inputs` (in another order, with the data permuted, so the result shows whose they are).
- A run stores the outputs asked for (or the model's default ones) and the objective, not every tensor the engine
  computed on the way.
- Two features of `MathServices.spec.js` (the `MmsmJax` refusal, `worker not installed` for LibTorch) were removed:
  `MathRun.spec.js` asserts the same refusals and more.

### Point F: the worker

- The supervisor sends `Compile`/`Execute` and checks the outputs (sha256, shape, inside the run directory); it
  handles crash, timeout, restart with backoff, another protocol version and `worker-processes` parallel processes.
  Protocol 2: `Compile` names the engine and the model (the worker needs the model's records for OpenFOAM).
- `worker-path` is resolved like the roots: relative to the runtime directory unless absolute.
- The tests use a fake worker (`examples/fake_worker.rs`), never the real one, and never one the host builds.
- M7 and M8 stay open: `tch`, `ort`, `highs`, `russcip` and `opencv` are not dependencies of the worker, so it
  offers no engine and `Execute` answers `ENGINE_NOT_BUILT`.
- `validate_openfoam_case` compared group names with mesh group ids and read a field that does not exist
  (`dataPurposeEnumId`); it now compares the boundary-condition `MeshGroup` ids with the `meshGroupId` of the
  model's `MmdpBc*` data, with a positive test on the cavity golden and a negative one without Γ_fb.
- A run with input sets is refused in the worker: the protocol carries tensors only.

## Phase 2: the language and models in the database (2026-12-06)

Decisions of the phase 2 plan (*Piano fase 2 - linguaggio e DB*), confirmed on 6 December. The two ways to the
engines: the engines read the moqui-math entities only, never the `.math` text. From text (`text` or `location`) the
translator checks everything and refuses a wrong model with `file:line:col` errors; from the database
(`mathModelId`) nothing checks beforehand, as for a mantle `Invoice`: incoherent records make the run fail with a
clean error that names the entity. A model born from a `.math` file and then changed in the database takes the
database way; keeping the `.math` in step is up to whoever changes the database.

| ID | Decision | Rationale |
|---|---|---|
| F1 | No free indices: every index is bound by a `Σ` or a `∀`, also several in one `∀` (`∀ i ∈ ORIG, j ∈ DEST`). Otherwise `M017`; an index bound twice is `M018` (Language.md 1.1–1.3). | An unbound index has no meaning the engines could read. |
| F2 | Sets without members: `let J, I be sets` and `let L be an ordered set`. The members come from the model's `where` or from the run's `inputs` (the `inputs` win). A set missing or empty stops the run before the solver (`E001`–`E006`). | One definition for many data sets. |
| F3 | A run from text writes nothing to the database unless `persist=true`. | Trying a model costs no records. |
| F4 | `run#MathModel` with `mathModelId` reads the model from the database at every call and runs it; there is no IR cache by id. | A record changed by hand is what the next run runs. |
| F5 | Pumpkin: the `cumulative` constraint yes; a certificate of unsatisfiability no. | Decision of 6 December; the requirement was dropped from the plan. |
| F6 | Asynchronous runs are outside phase 2: in production a service job calls `run#MathModel`. `async` stays in the service definition, and `async=true` is an error that says so. | No silent synchronous run. |
| F7 | The intermediate format is the seed XML, checked by the entity definitions (the loader and `moqui check`), not by an XSD. | One schema, the entities. |
| S1 | An axis over a set without members has `axisSize="-1"` (free size), the axis before it `axisStride="-1"`, `Tensor.shape` is symbolic (`[J]`, `[I,J]`), and `refEntityName`/`refPkPrimaryValue` point at the set's `EnumerationType`. | The existing convention (`onnx_classifier`); no schema change, and `0` would read as an empty set. |
| S2 | `persist=true` on a model already in the database is an error, unless `replace=true`. `replace` keeps the `MathModel` and `MathModelDef` records (same ids) and replaces their content, so past runs stay valid; every run records in `MathModelRun.parameters` the `contentHash` of the source it ran. | Runs keep pointing at a model that exists. |
| S3 | A model reaches the members of a set through a `Vector` of the space indexed by the set (`Vector.vectorSpaceEnumId` → `EnumGroup`), with `MathModelData` purpose `MmdpIndexSet`. | How moqui-math already represents spaces; no schema change. |

Decided while doing it:

| ID | Decision | Rationale |
|---|---|---|
| P1 | `E018`: a record computed by more than one transformation stops the run; which one gives its value is not said. | With two results the value would depend on the order of evaluation. |
| P2 | The canonical form compares a model from text and from the database: values normalized as text (a number written once, never rounded), the defaults of the entities filled in, `…Id` fields never read as numbers, and what the database adds (stamps, run records) left out. | The equivalence test of phase 2, section 5.3. |
| P3 | `load#Math` returns `canonical`; `translate#Math` does not. | Only a loaded model is compared with the database. |
| P4 | Messages are written in English only, as templates with `${name}` places; the services give them in the user's locale through `moqui.basic.LocalizedMessage`, and what is stored stays in English. The Italian rows are data of mr-l10n (`data/it/ItMoquiMath.xml`). | The framework's localization, as in mr-mantle (Language.md 6.1). |
| P5 | The table that mapped each groovy-math test to moqui-math (`docs/Porting.md`) and its check (`scripts/check-porting.sh`) left the repository on 8 December: it is a working document beside the plans until groovy-math is retired (M10). The fixtures taken from groovy-math stay listed in `test/fixtures/MANIFEST.json`. | The table served the porting work, not the readers of the component, and most of its rows went stale. |

## Phase 3: many engines, one model (2026-12-09)

A design check wrote, for every function of faer, Clarabel, argmin, Pumpkin and diffsol that moqui-math does not use
yet, a notation, an example model and its records: none needs a schema change; about half need seed data only. The
structure is that of moqui-device-gateway: one public service (`run#MathModel`), one trait per engine
(`MathProvider`), a registry, capabilities checked against this document, and the entities read only on the way to
the IR.

| ID | Decision | Rationale |
|---|---|---|
| V1 | Engine settings per model: `solved by S with ClarabelMaxIter = 400`, a `Parameter` of the model of a `ParameterDef` of class `PcEngine…`; it replaces the seed default (ADR 0007) for that model. A setting of another engine is `M029` when translating, `E022` at the run (Language.md 8.6). | The gateway takes its settings from records; `Parameter.mathModelId` already exists. |
| V2 | `solved by <Engine>` (`solved by Clarabel`): `<method-engine>` maps each engine to itself; argmin and diffsol run their default solver (L-BFGS, BDF). | The engine is chosen in the model itself, without a method between. |
| V3 | Cargo features per engine and one module where the records become the IR come before the next engine. | A deployment builds only its engines. |
| V4 | The mathematics says what (a cone, a global constraint, an algebraic equation), `solved by` with which algorithm, `with` how it is tuned: no notation of one engine enters a `.math` file. | The language does not grow with the engines. |
| V5 | `A ⪰ B` and `A ⪯ B` (ASCII `>>=`, `<<=`) are one record, `TtPsdGreaterEqual`, with the larger side as `TotLeft`. On 2026-12-10 the semidefinite cone was deferred: the language has it, no engine takes it (`E013`). | Clarabel 0.11 has `PSDTriangleConeT` only with its `sdp` feature, which links a native BLAS and LAPACK (`dsyevr`, `dpotrf`, `dgesdd`, `dgemm`, …); the server's engines have no native build dependency. Neither HiGHS nor SCIP solves semidefinite problems (checked 2026-12-11): it comes back with these routines written on faer. |
| V6 | All the solutions of a CP model (`with CpAllSolutions = 1`) are one tensor per unknown with an axis more in front, one index per solution; status `AllSolutions` or `SomeSolutions` (stopped at `CpMaxSolutions` or at the time). Only a model without an objective: listing the optimal ones would take a second search (2026-12-10). | The result keeps the shape of the unknowns, and the axis says how many. |
| V7 | `eig` of a matrix that is not symmetric, the FFT and the adjoint sensitivities wait for an engine that needs them. | No engine of the server asks for them yet. |
| V8 | An element at an index of the unknowns, `c[a]`, is 1-based as every index of the text (D12): `TtTensorElement` with the index expression as `TotIndex`; a CP engine gives its solver `a − 1`. With an index of data only `W[ids]` stays `TtEmbedding`, 0-based (decided 2026-12-10). | One rule for indices in the text; the 0-based ids of a tokenizer are data. |
| V10 | The worker's engines are LibTorch, ONNX Runtime, HiGHS and SCIP (`russcip`). OpenCV and OpenFOAM are out (decided 2026-12-11, done 2026-12-12): the vision operations run on LibTorch (`conv2d`, pooling, `grid_sample`, …); `GaussianBlur` and `Sobel` stay in the language with no engine (`E013`). Partial differential equations are deferred: `cavity_flow.math` stays a text of the language, `solved by Fvm`, a method without an engine. | Fewer native libraries, none under GPL; no finite-element library in Rust is mature enough yet. |
| V11 | A run, and the save with `replace`, build the IR from the translation's records with their final ids (`emit::finalize` in `crates/math-lang`), not by reading its XML again; `translate#Math` and the entity loader still get the XML, written from the same records by `emit::write_xml`. | Review of 12 December, point 4: one parse instead of two, and the shortening of ids and the check of their collisions (`M015`) no longer inside the writer. `tests/direct_ir.rs` checks, on every corpus model and with a definition from the database, that the records give the IR of the XML. |
| V9 | Maximum and minimum inside an expression are calls, `max(x)` of a vector and `max(a, b, …)` of scalars (`TtTensorMax`, `TtTensorMin`, one `TotSingle` per argument); `max_` and `min_` remain the objective (decided 2026-12-10). | No ambiguity with the objective at the head of a line. |

## The goal (19 December 2026)

Compared with MR-Moqui's `ec.llm` and `ec.ml`, which serve language models and the inference of trained networks, the direction
of this component was confirmed:

- **G1. `.math` is to data science what SQL is to data.** Mathematics as it is written on paper, declared and not programmed.
  The aim is that the work a data scientist does in Python can be done here, and that what is missing can be added. Where it
  stands is in `docs/Architecture.md`, "What Python does today".
- **G2. LibTorch stays, training included.** Candle, which `ec.ml` is built on, does not replace PyTorch. This replaces the
  "Inference first" of D10 as the direction. Training runs since 20 December 2026 (Language.md 8.14).
- **G3. The data model is not cut**, its categorical part included.
- **G4. Control and robotics were looked at and are not a line of work.** The models of the arms stay as tests.
- **G5. A training is a minimum like the others** (20 December 2026). The loss is the objective of the definition, the
  coefficients are its unknowns; how it is trained (the examples, the optimizer, its numbers, the start) is of the model. So
  one loss can be solved by argmin on a small case and by LibTorch on a large one, no entity was added, and nothing of PyTorch
  enters the mathematics (V4). A start is given and never invented: an unknown without one starts from 0, as before, and
  the run says so.
- **G6. LibTorch stays in this component's worker**, apart from `mr-gpl-helper`. That repository holds what must be GPL; LibTorch
  is BSD, ONNX Runtime and HiGHS are MIT, SCIP is Apache with Ipopt (EPL) and MUMPS (CeCILL-C): none of them asks for it. The two have
  the same shape: a process of its own, JSON lines on stdin and stdout, files under one directory, the versions in the hello.
  From it comes the idea of a process that limits itself (Landlock, a limit of memory); the code is written here, since that
  repository is GPL and this one is not.
- **G7. The losses are torch's, the positions are the language's.** Names, reductions and the two means of
  `cross_entropy` are those of torch, so that a training gives the same numbers. Two things differ on purpose: the classes count
  from 1 as every position of the text (D12), and operands of different shapes are refused where torch stretches them.
  `Dropout` is an operation of the model, not a mode of the run: only `LibTorchTraining` draws, and an engine that has no steps
  refuses it.
- **G8. The rate of an epoch is a formula, the curve a record.** The schedules are engine settings with the closed form of
  PyTorch's `StepLR`, `ExponentialLR` and `CosineAnnealingLR`, set once an epoch; PyTorch finds the same rates step after step,
  equal within 1e-13. Schedules that read a validation loss (`ReduceLROnPlateau`) or change the rate at each step (`OneCycleLR`)
  are not there yet. The curve is the loss on all the data after each epoch, as `objective` is, not the mean of the batches:
  it costs one evaluation an epoch and says what the coefficients are worth. It is an `ApproximatedFunction` linked to the run
  as its outputs are (`MathModelData`, `generatedByRunId`), as moqui-device links a planned trajectory, so that another model
  reads it as any sampled function. `MathModelRun.approximatedFunctionId` names it too: its relationship asked for a
  `Trajectory`, and so for a `ParametricPath`; on 20 December it was made one to `ApproximatedFunction`, which a trajectory
  of moqui-device still is.
- **G9. `e^A` of a square matrix is the exponential of the matrix**, as a book prints it (21 December, Igor); `exp(A)` is that of the
  elements, `expm(A)` another name of `e^A`. For a day `e^A` was the exponential of the elements: no model used it so. The rule reads the
  declared axes, never the number of members, so that data do not change what a formula means. `A²` stays an error that shows
  both readings (`M036`). `\`, `⁻¹` and `expm` take complex matrices on faer; `A†`, `rank`, `cond` and the decompositions do not yet.
- **G10. The form of a partial differential equation is the model's, the assembly is ours** (21 December, plan approved by Igor). A
  library was looked for first. `ndelement` and `ndgrid` 0.4 (BSD-3) want OpenBLAS and LAPACK; `gemlab` 7.0 (MIT) wants C libraries;
  `fenris` 0.0.33 has not moved since 2023; `tpt-fem` 0.2 has fixed problems only and few users; `formoniq` 0.2 takes
  differential forms. None assembles a weak form written by the user: they would give shape functions and
  tables of quadrature, about a hundred lines, tested here against the exact integrals of polynomials. So the assembly is here and the
  linear algebra is faer's. The triangles of a polygon with holes are spade's, a problem of geometry that does not depend on the form. No entity was added: a mesh is still its generator, a space and an integral are `Transformation`s.

## Language Design Decisions (12 Points)

1. Canonical pattern recognition (`x W + b` → `TtAffine`) alongside explicit operator form.
2. 1-based indexing at surface syntax; 0-based conversion isolated to `lower::index_base`.
3. LP/MILP stored as canonical expression DAG; solver matrices derived by the executor.
4. `∀ ℓ ∈ L:` unrolled for fixed sets. A block `∀` over an ordered set without members is in the
   records once (`TtForAll`, its body as child transformations, the set in `MathModelData.indexEnumTypeId`), and each
   run writes its iterations before the engine is chosen (Language.md 8.7). The objects of a family keep `⁽ˡ⁾` and
   `⁽ˡ⁺¹⁾` in their symbols, so the run has the symbols and the values of the same text with fixed members. The other
   form, a family as one tensor with the set on its first axis, would give a fixed and a free set two models; it is
   the form of the inputs only.
5. `model M ≔ M₀` copies parameters from `M₀` then applies `where` overrides.
6. Unit symbols mapped to Moqui `Uom` IDs during lowering, found in the seed by abbreviation (superscripts read as digits: `m²/s` → `m2/s`).
7. Role binding by explicit `role = arg` or symbol homonymy only (never positional).
8. ASCII aliases always accepted (`:=`, `<=`, `>=`, `in`, `R^{...}`, `sum_{...}`, `'`, `dot(x)`, `ddot(x)`, `-label->`, `|->`).
9. Comments start with `%`.
10. Section headings (`Mesh.`, `Physical properties.`, `Boundary conditions.`, `Equations.`, `Solver control.`, `Numerical scheme.`) map to `ParameterDef.purposeEnumId`.
11. Graph (`graph Name`) and finite category (`category Name : Small`) declarations map to `Graph`/`GraphVertex`/`GraphEdge` and `Category`/`CategoryObject`/`Morphism` without execution bindings.
12. Independent oracles and tolerances per model family, each in the Rust test or the Moqui spec that checks it.

## Schema Provenance Diff (`groovy-math` vs `mr-moqui`)

Compared `groovy-math/src/main/resources/moqui-math/SCHEMA-PROVENANCE.properties` (synced `2026-09-25` from `moqui/moqui-math @ 7a6e7a50a188b9cd40d25eb9ef5f83a2064ad99f`) against `mr-moqui` `runtime/components/addon/moqui-math`:

- `entity/MathEntities.xml`: `groovy-math` sha256 `3748d57b...` vs `mr-moqui` sha256 `c9b9e376...` (adapted for `mr-moqui` entity conventions).
- `entity/MathViewEntities.xml`: `groovy-math` sha256 `28143729...` vs `mr-moqui` sha256 `64659e84...` (MR Moqui SQL adaptations for matrix/tensor projections and `ParametricPath.events` join on `approximatedFunctionId`).
- `data/MathData.xml`: `groovy-math` sha256 `283b1ac2...` vs `mr-moqui` sha256 `d57bdd67...` (includes `TtFilter2D` and MR Moqui seed updates).

## Testkit Probes (T0.5)

- **Acceptance suite discovery (`./moq accept --nobuild moqui-math --spec ProbeAccept`)**: `ProbeAccept.spec.js` under `test/acceptance/` is discovered and passes (`1 features: 1 passed`).
- **`skip(reason)` syntax**: `skip("probe skip syntax works")` in `when()` reports `SKIPPED (0.00s) probe skip syntax works` without failing the run.
- **Authz in specs**: Calling `ec.entity.find(...)` without `ec.artifactExecution.disableAuthz()` or `login(...)` fails with `User [No User] is not authorized for AT_ENTITY [...] action view` (consistent with `MathModel.spec.js` using `disableAuthz()` in `setup()`).
