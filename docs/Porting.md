# Porting from `groovy-math` & Test Oracles (`moqui-math`)

Source baseline: `moqui-industrial/groovy-math` @ `cdeca004e135b418a2b12149c92b4538dceae1f0`.

## Reused Fixtures

269 binary/data fixtures from `groovy-math/src/test/resources/models/` are inventoried with byte sizes and SHA-256 checksums in [test/fixtures/MANIFEST.json](../test/fixtures/MANIFEST.json).

## Status vocabulary

The status column uses exactly one of three words, followed by its evidence or reason:

- **`portato`**: the behaviour the groovy-math test checks is demonstrated by a test of moqui-math.
  The row names that test as `` `<path>::<test name>` ``, where the path is relative to the component.
  For Rust the name is a `#[test]` function; for a spec it is the `feature(...)` title.
- **`da fare (M<n>)`**: not ported yet, with the milestone that ports it and what is missing.
  Partial coverage is `da fare`, and the row says which part already has a test.
- **`abbandonato (D<n>)`**: dropped by a decision of the plan, which the row cites.

`scripts/check-porting.sh` checks that the table lists every groovy-math test exactly once, that every status
starts with one of the three words, and that every `portato` row cites a test that exists.

The reopening of M3–M8 (review of 2026-12-05, see `docs/Decisions.md`) reset every row to its real state:
before that review the table marked 70 of 81 rows "Ported" without a test that demonstrated them.

## `groovy-math` Test Coverage Matrix (81 `*Test.groovy` files)

| `groovy-math` Test File | Destination in `moqui-math` | Status |
| --- | --- | --- |
| `src/test/groovy/org/moqui/math/MathDispatcherTest.groovy` | `src/services.rs` + `test/MathServices.spec.js` | da fare (M4) — `run#MathModel` does not execute models yet; only the MmsmJax refusal is tested |
| `src/test/groovy/org/moqui/math/builder/FluentMathTest.groovy` | — | abbandonato (D1) — programmatic builder replaced by declarative `.math` and the MR-Moqui entity engine |
| `src/test/groovy/org/moqui/math/criteria/CanonicalEquivalenceSuiteTest.groovy` | `crates/math-ir` | da fare (M4) — canonical form exists, but it is computed from seeds without operands, so equivalence is not shown |
| `src/test/groovy/org/moqui/math/criteria/MathCriteriaTest.groovy` | — | abbandonato (D1) — programmatic criteria replaced by MR-Moqui entity find |
| `src/test/groovy/org/moqui/math/defaults/EngineDefaultsTest.groovy` | `MoquiConf.xml` `<method-engine>` + `src/services.rs` | da fare (M4) — method → engine is hard-coded; `<method-engine>` is not read |
| `src/test/groovy/org/moqui/math/defaults/NoHardcodedDefaultsTest.groovy` | `crates/math-engines` (T5.1) | da fare (M5) — no scan for numeric literals in provider code; defaults are not read from `ParameterDef` |
| `src/test/groovy/org/moqui/math/dl/DeclaredValuesReachTheKernelTest.groovy` | `crates/math-engines` | da fare (M5) — the declared RoPE base and PE timescale are tested (`recipes.rs`, θ 500 and timescale 100); LayerNorm/RMSNorm ε, exponent, softmax and reduction axes, attention scale are not |
| `src/test/groovy/org/moqui/math/dl/DecoderOpsParityTest.groovy` | `crates/math-engines/src/tensor.rs` | da fare (M5) — about 10 of the 36 operations exist, none checked against `decoder_ops` |
| `src/test/groovy/org/moqui/math/dl/DecoderParityTest.groovy` | `worker` (feature `libtorch`) | da fare (M7) — the feature has no dependency; `worker/src/engines.rs` has no LibTorch code |
| `src/test/groovy/org/moqui/math/dl/DecompositionParityTest.groovy` | `crates/math-engines/src/decomp.rs` | portato — the six recipes run from `.math` text; MHA (in the Pre-LN block, float64 golden), PE and RoPE (each at two parameter values) within 1e-6: `crates/math-engines/tests/recipes.rs::multi_head_attention_in_the_pre_ln_block_matches_the_float64_golden`, `crates/math-engines/tests/recipes.rs::positional_encoding_and_rope_match_groovy_math` |
| `src/test/groovy/org/moqui/math/dl/DeepLearningParityTest.groovy` | `worker` (feature `libtorch`) | da fare (M7) — no LibTorch engine |
| `src/test/groovy/org/moqui/math/dl/DtypeParityTest.groovy` | `crates/math-engines/src/tensor.rs` | da fare (M5) — dtype reading covered by `npy_and_safetensors_parity_with_groovy_math_fixtures`; computation parity per dtype and refusal of mixed types missing |
| `src/test/groovy/org/moqui/math/dl/Gpt2FusedAttentionTest.groovy` | `worker` (feature `libtorch`), acceptance | da fare (M7) — no LibTorch engine |
| `src/test/groovy/org/moqui/math/dl/Gpt2ParityTest.groovy` | `worker` (feature `libtorch`), acceptance | da fare (M7) — no LibTorch engine |
| `src/test/groovy/org/moqui/math/dl/JaxCompilationTest.groovy` | — | abbandonato (D8) — JAX excluded |
| `src/test/groovy/org/moqui/math/dl/ReadmeMinimalSnippetSmokeTest.groovy` | `test/math/linear_relu.math` + spec | da fare (M4) — the file parses, but no run from `.math` text reaches a result |
| `src/test/groovy/org/moqui/math/doctor/ProviderDoctorTest.groovy` | `get#ProviderStatus` | da fare (M8) — `get#ProviderStatus` returns a fixed list and a fixed worker status |
| `src/test/groovy/org/moqui/math/dsl/AffineWeightConventionTest.groovy` | `crates/math-lang` + `worker` | da fare (M3) — `x W + b` carries no operands, so the weight convention cannot be checked |
| `src/test/groovy/org/moqui/math/dsl/CanonicalDslSuiteTest.groovy` | `crates/math-lang` corpus goldens | da fare (M3) — only `matrix_product.expected.xml` existed, and it was regenerated from the output |
| `src/test/groovy/org/moqui/math/dsl/CanonicalDumpTest.groovy` | `crates/math-ir` | da fare (M3) — needs the round trip seed → `MathIr` → canonical form over a corpus with operands |
| `src/test/groovy/org/moqui/math/dsl/CategoryDslTest.groovy` | `test/math/order_to_cash_category.math` | da fare (M3) — translation checked only for determinism, not against a golden |
| `src/test/groovy/org/moqui/math/dsl/DecoderErgonomicsTest.groovy` | `test/math/nanogpt.math` | da fare (M3) — translation checked only for determinism |
| `src/test/groovy/org/moqui/math/dsl/DslFunctionTest.groovy` | `test/math/damped_oscillator.math` | da fare (M3) — `x(t)` becomes `TtMatrixProduct`, not `ApproximatedFunction` |
| `src/test/groovy/org/moqui/math/dsl/DslInferenceTest.groovy` | `crates/math-lang/src/types.rs` | da fare (M3) — no positive inference test |
| `src/test/groovy/org/moqui/math/dsl/DslOptimizationTest.groovy` | `test/math/ortools_lp.math` etc. + Clarabel | da fare (M3) — objective and constraints lose their expressions; `≥` is emitted as `TtLessEqual` |
| `src/test/groovy/org/moqui/math/dsl/DslParameterTest.groovy` | `crates/math-lang` | da fare (M3) — scalar symbols are not emitted as `ParameterDef`/`Parameter` |
| `src/test/groovy/org/moqui/math/dsl/DslProceduralTest.groovy` | — | abbandonato (D1) — loops and helpers are excluded from `.math`; their refusal (`M013`) is checked by `negative_corpus_matches_expected_diagnostics` |
| `src/test/groovy/org/moqui/math/dsl/DslShapeInferenceTest.groovy` | `crates/math-lang/src/types.rs` | da fare (M3) — only the `M004` refusal is tested; no positive shape propagation |
| `src/test/groovy/org/moqui/math/dsl/DslSymbolResolutionTest.groovy` | `crates/math-lang/src/resolve.rs` | da fare (M3) — only the `M003` refusal is tested; contextual enum resolution untested |
| `src/test/groovy/org/moqui/math/dsl/DslUomDimensionTest.groovy` | `crates/math-lang/src/types.rs` | da fare (M3) — only the `M008` refusal is tested; units are not emitted |
| `src/test/groovy/org/moqui/math/dsl/DslVocabularyTest.groovy` | `crates/math-lang/src/vocab/seed.rs` | da fare (M3) — catalog loading and suggestions tested; ambiguous symbol untested |
| `src/test/groovy/org/moqui/math/dsl/EnumCatalogueTest.groovy` | `crates/math-lang/src/vocab/seed.rs` + `test/MathSeed.spec.js` | da fare (M3) — M1 enums tested; "every corpus file declares only known enumerations" untested |
| `src/test/groovy/org/moqui/math/dsl/GalleryEquivalenceTest.groovy` | `crates/math-ir` | da fare (M10) — T10.4 not started |
| `src/test/groovy/org/moqui/math/dsl/MathDslPrettyPrinterTest.groovy` | canonical formatter | da fare (M3) — no canonical formatter |
| `src/test/groovy/org/moqui/math/dsl/MathDslSecurityTest.groovy` | — | abbandonato (D1) — `.math` contains no executable code to sandbox; permissions and paths are separate tests |
| `src/test/groovy/org/moqui/math/dsl/MathDslTest.groovy` | `crates/math-lang` | da fare (M3) — needs the corpus goldens |
| `src/test/groovy/org/moqui/math/dsl/MatrixProductPrototypeTest.groovy` | `test/math/matrix_product.math` | da fare (M3) — `TtMatrixProduct` has no operands |
| `src/test/groovy/org/moqui/math/dsl/NoHardcodedDefaultsTest.groovy` | `crates/math-lang` + `crates/math-engines` | da fare (M5) — no literal scan; defaults not resolved from `ParameterDef` |
| `src/test/groovy/org/moqui/math/dsl/NoPositionalFallbackTest.groovy` | `crates/math-engines` (operands by role) | da fare (M5) — no operand reading by role exists |
| `src/test/groovy/org/moqui/math/dsl/PurePlanExecutionTest.groovy` | `crates/math-engines` reference executor | da fare (M5) — the reference executor walks the DAG; matrix product with a supplied input tested (`crates/math-engines/tests/reference.rs::matrix_product_uses_the_callers_a`); pre-populated input data and LibTorch availability (worker, M7) not |
| `src/test/groovy/org/moqui/math/dsl/ReadmeCapabilitiesTest.groovy` | `docs/Providers.md` vs `capabilities()` | portato — `crates/math-engines/tests/providers_doc.rs::every_engine_documents_exactly_its_capabilities` |
| `src/test/groovy/org/moqui/math/dsl/ScopedParameterTest.groovy` | `crates/math-lang` | da fare (M3) — parameters are not emitted |
| `src/test/groovy/org/moqui/math/dsl/TimeSeriesAndParametricPathTest.groovy` | `crates/math-lang` + `test/MathModel.spec.js` | da fare (M3) — the view join is tested; declaring a time series from `.math` is not |
| `src/test/groovy/org/moqui/math/dsl/TransformerContractTest.groovy` | `test/math/nanogpt.math` + worker | da fare (M7) |
| `src/test/groovy/org/moqui/math/dsl/VocabularySnapshotTest.groovy` | `crates/math-lang/src/vocab/seed.rs` | da fare (M3) — no snapshot of the vocabulary |
| `src/test/groovy/org/moqui/math/entity/ModelValueTest.groovy` | `crates/math-ir` | da fare (M4) — the plan maps `model/*` to `math-ir`; not demonstrated |
| `src/test/groovy/org/moqui/math/entity/NamedModelContainerTest.groovy` | to be decided | da fare (M10) — no destination in the plan; needs the author's decision |
| `src/test/groovy/org/moqui/math/jax/JaxPanamaTest.groovy` | — | abbandonato (D8) — JAX excluded |
| `src/test/groovy/org/moqui/math/jena/JenaGraphAdapterTest.groovy` | — | abbandonato (D8) — Jena excluded |
| `src/test/groovy/org/moqui/math/libtorch/LibTorchGuardRailTest.groovy` | `worker` (feature `libtorch`) | da fare (M7) — path and sha256 guards tested by `worker_hello_protocol_check_and_security_guards`; segment and shape guards need LibTorch |
| `src/test/groovy/org/moqui/math/libtorch/LibTorchNativeLifecycleTest.groovy` | `src/worker_supervisor.rs` | da fare (M7) — the supervisor's side (Compile/Execute, unknown plan, Release) is tested with the fake worker in `tests/worker_supervisor.rs`; the plan handles of a real LibTorch engine are not, the worker has none |
| `src/test/groovy/org/moqui/math/libtorch/LibTorchNativeTest.groovy` | `worker` (feature `libtorch`) | da fare (M7) — no LibTorch engine |
| `src/test/groovy/org/moqui/math/libtorch/LibTorchPanamaTest.groovy` | — | abbandonato (D6) — Panama replaced by the worker process |
| `src/test/groovy/org/moqui/math/libtorch/LibTorchProviderTest.groovy` | `worker` + `test/MathWorkerSkip.spec.js` | da fare (M7) — the spec only skips |
| `src/test/groovy/org/moqui/math/memory/ExternalContentTest.groovy` | `crates/math-lang` (`←`) + `src/path_guard.rs` | da fare (M4) — path guard tested by `rejects_parent_traversal_and_outside_paths`; `.npy` content loaded through `←` untested |
| `src/test/groovy/org/moqui/math/memory/NativeMemoryMapperTest.groovy` | worker memory management | da fare (M7) — the plan maps it to the worker (M6–M7) |
| `src/test/groovy/org/moqui/math/memory/SafetensorsReaderTest.groovy` | `crates/math-engines/src/tensor.rs` | da fare (M5) — reading every dtype covered by `npy_and_safetensors_parity_with_groovy_math_fixtures`; error cases (missing tensor, unknown dtype, corrupt header) untested |
| `src/test/groovy/org/moqui/math/memory/ScopedArenaTest.groovy` | worker memory management | da fare (M7) — the plan maps it to the worker (M6–M7) |
| `src/test/groovy/org/moqui/math/memory/TensorMemoryPoolTest.groovy` | worker memory management | da fare (M7) — the plan maps it to the worker (M6–M7) |
| `src/test/groovy/org/moqui/math/moqui/MoquiLookupsTest.groovy` | to be decided | da fare (M10) — no destination in the plan; MR-Moqui offers the lookups natively, needs the author's decision |
| `src/test/groovy/org/moqui/math/moqui/MoquiSchemaInspectorTest.groovy` | to be decided | da fare (M10) — no destination in the plan; needs the author's decision |
| `src/test/groovy/org/moqui/math/onnx/OnnxRuntimeTest.groovy` | `worker` (feature `ort`) | da fare (M8) — the feature has no dependency |
| `src/test/groovy/org/moqui/math/opencv/OpenCvPanamaTest.groovy` | `worker` (feature `opencv`) | da fare (M8) — the feature has no dependency |
| `src/test/groovy/org/moqui/math/openfoam/OpenFoamProviderTest.groovy` | `worker` (feature `openfoam`) | da fare (M8) — `validate_openfoam_case` compares `meshGroupId`s (positive and negative test in `worker/src/engines.rs`); no OpenFOAM run |
| `src/test/groovy/org/moqui/math/ortools/OrToolsProviderTest.groovy` | Clarabel (M5) + HiGHS (M8) | da fare (M8) — the LP oracles run on Clarabel from `.math` (`crates/math-engines/tests/engines.rs::clarabel_ortools_lp_is_34_at_6_4`, production plan scalar and indexed); HiGHS (worker) missing |
| `src/test/groovy/org/moqui/math/petsctao/PetscTaoNativeTest.groovy` | Clarabel QP | da fare (M5) — energy dispatch solved by Clarabel from `.math` (`crates/math-engines/tests/engines.rs::clarabel_energy_dispatch_is_minus_24_at_4_2`); calls from two threads untested |
| `src/test/groovy/org/moqui/math/petsctao/PetscTaoPanamaTest.groovy` | — | abbandonato (D5) — Panama binding replaced by pure-Rust Clarabel and argmin |
| `src/test/groovy/org/moqui/math/petsctao/PetscTaoProviderTest.groovy` | Clarabel + argmin | da fare (M5) — the bounded QP is lowered from the IR to Clarabel's conic form (energy dispatch); the refusal of a non-symmetric Hessian has no test (P is built symmetric from the DAG) |
| `src/test/groovy/org/moqui/math/pool/ConcurrentEnginePoolTest.groovy` | `src/worker_supervisor.rs` | da fare (M7) — two parallel runs on `worker-processes=2` are tested with the fake worker (`tests/worker_supervisor.rs::two_runs_in_parallel_on_two_processes_do_not_mix`); the pool of real engines is not |
| `src/test/groovy/org/moqui/math/resilience/NativeCrashResilienceTest.groovy` | `src/worker_supervisor.rs` | da fare (M7) — crash, hang, restart and tampered outputs are tested with the fake worker (`tests/worker_supervisor.rs`); the test's subject, bad arguments to LibTorch and OpenCV that must not crash, needs the real engines |
| `src/test/groovy/org/moqui/math/spi/MathProviderRegistryTest.groovy` | `crates/math-engines` registry | da fare (M5) — the registry holds Reference, faer, Clarabel, argmin, Pumpkin, diffsol and routes by the conf's method table; routing by declared operators and third-party engines not done |
| `src/test/groovy/org/moqui/math/spi/MathProviderTest.groovy` | `crates/math-engines` | da fare (M5) — every provider compiles its own plan from the IR (`tests/engines.rs`); no test that a plan is refused by another provider |
| `src/test/groovy/org/moqui/math/status/StatusFlowEngineTest.groovy` | — | abbandonato (D2) — `MathModel` uses the Moqui `StatusFlow` already in the schema |
| `src/test/groovy/org/moqui/math/tensor/TensorValidatorTest.groovy` | `crates/math-engines/src/tensor.rs` | da fare (M5) — broadcast refusal tested by `rejects_incompatible_broadcast_shapes`; contract validation before execution untested |
| `src/test/groovy/org/moqui/math/viz/ChartDeductionTest.groovy` | `crates/math-engines/src/viz.rs` | da fare (M9) — no chart deduction |
| `src/test/groovy/org/moqui/math/viz/ChartDslTest.groovy` | `test/math/damped_oscillator.math` | da fare (M9) — `chart:` outputs not implemented |
| `src/test/groovy/org/moqui/math/viz/ChartViewerHtmlTest.groovy` | `crates/math-engines/src/viz.rs` | da fare (M9) |
| `src/test/groovy/org/moqui/math/viz/CoordinateSystemTest.groovy` | `test/math/matrix_decompositions.math` | da fare (M3) — coordinate systems not checked against a golden |
| `src/test/groovy/org/moqui/math/viz/OpenFoamCavityVisualizationTest.groovy` | `test/math/openfoam_cavity.math` | da fare (M9) |
| `src/test/groovy/org/moqui/math/viz/UomConversionVizTest.groovy` | `crates/math-lang/src/types.rs` | da fare (M9) — no unit conversion |
| `src/test/groovy/org/moqui/math/viz/VegaLiteCompilerTest.groovy` | `crates/math-engines/src/viz.rs` | da fare (M9) — single mark tested by `damped_oscillator_vegalite_v5_output` without golden or schema validation; layered charts and overrides missing |
