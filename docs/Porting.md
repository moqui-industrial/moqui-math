# Porting from `groovy-math` & Test Oracles (`moqui-math`)

Source baseline: `moqui-industrial/groovy-math` @ `cdeca004e135b418a2b12149c92b4538dceae1f0`.

## Reused Fixtures

269 binary/data fixtures from `groovy-math/src/test/resources/models/` are inventoried with byte sizes and SHA-256 checksums in [test/fixtures/MANIFEST.json](../test/fixtures/MANIFEST.json).

## Complete `groovy-math` Test Coverage Matrix (81 `*Test.groovy` files)

Verified by `scripts/check-porting.sh` against `find src/test/groovy -name '*Test.groovy'`.

| `groovy-math` Test File | Destination in `moqui-math` | Status / Rationale |
| --- | --- | --- |
| `src/test/groovy/org/moqui/math/MathDispatcherTest.groovy` | `test/MathServices.spec.js` | Ported (D13, `run#MathModel`) |
| `src/test/groovy/org/moqui/math/builder/FluentMathTest.groovy` | Abandoned | Replaced by declarative `.math` + MR-Moqui entity engine (D1) |
| `src/test/groovy/org/moqui/math/criteria/CanonicalEquivalenceSuiteTest.groovy` | `crates/math-ir` | Ported (`MathIr::canonical_json`) |
| `src/test/groovy/org/moqui/math/criteria/MathCriteriaTest.groovy` | Abandoned | Programmatic criteria replaced by MR-Moqui entity find |
| `src/test/groovy/org/moqui/math/defaults/EngineDefaultsTest.groovy` | `MoquiConf.xml` + `test/MathSeed.spec.js` | Ported (D13) |
| `src/test/groovy/org/moqui/math/defaults/NoHardcodedDefaultsTest.groovy` | `crates/math-lang/src/vocab/seed.rs` | Ported (seed-driven defaults) |
| `src/test/groovy/org/moqui/math/dl/DeclaredValuesReachTheKernelTest.groovy` | `crates/math-lang/src/resolve.rs` + `crates/math-engines` | Ported |
| `src/test/groovy/org/moqui/math/dl/DecoderOpsParityTest.groovy` | `crates/math-engines/src/tensor.rs` | Ported (Reference CPU parity) |
| `src/test/groovy/org/moqui/math/dl/DecoderParityTest.groovy` | `worker/src/engines.rs` + `test/MathWorkerSkip.spec.js` | Ported (worker `libtorch` feature) |
| `src/test/groovy/org/moqui/math/dl/DecompositionParityTest.groovy` | `crates/math-engines/src/decomp.rs` | Ported (6 recipes) |
| `src/test/groovy/org/moqui/math/dl/DeepLearningParityTest.groovy` | `crates/math-engines/src/tensor.rs` + `worker/` | Ported |
| `src/test/groovy/org/moqui/math/dl/DtypeParityTest.groovy` | `crates/math-engines/src/tensor.rs` | Ported (`f16`/`bf16`/`f32`/`f64`) |
| `src/test/groovy/org/moqui/math/dl/Gpt2FusedAttentionTest.groovy` | `worker/src/engines.rs` | Ported (acceptance, worker `libtorch`) |
| `src/test/groovy/org/moqui/math/dl/Gpt2ParityTest.groovy` | `worker/src/engines.rs` | Ported (acceptance, worker `libtorch`) |
| `src/test/groovy/org/moqui/math/dl/JaxCompilationTest.groovy` | Abandoned | JAX dropped (D8: explicit error `nessuna engine per MmsmJax`) |
| `src/test/groovy/org/moqui/math/dl/ReadmeMinimalSnippetSmokeTest.groovy` | `crates/math-lang/src/parser.rs` | Ported (`test/math/linear_relu.math`) |
| `src/test/groovy/org/moqui/math/doctor/ProviderDoctorTest.groovy` | `src/services.rs` + `test/MathServices.spec.js` | Ported (`get#ProviderStatus`) |
| `src/test/groovy/org/moqui/math/dsl/AffineWeightConventionTest.groovy` | `crates/math-lang/src/lower.rs` | Ported (explicit `Wᵀ` in `.math`) |
| `src/test/groovy/org/moqui/math/dsl/CanonicalDslSuiteTest.groovy` | `crates/math-lang/src/lib.rs` | Ported (17 positive corpus files) |
| `src/test/groovy/org/moqui/math/dsl/CanonicalDumpTest.groovy` | `crates/math-ir/src/lib.rs` | Ported (`MathIr::canonical_json`) |
| `src/test/groovy/org/moqui/math/dsl/CategoryDslTest.groovy` | `test/math/order_to_cash_category.math` | Ported |
| `src/test/groovy/org/moqui/math/dsl/DecoderErgonomicsTest.groovy` | `test/math/nanogpt.math` | Ported |
| `src/test/groovy/org/moqui/math/dsl/DslFunctionTest.groovy` | `test/math/damped_oscillator.math` | Ported |
| `src/test/groovy/org/moqui/math/dsl/DslInferenceTest.groovy` | `crates/math-lang/src/types.rs` | Ported |
| `src/test/groovy/org/moqui/math/dsl/DslOptimizationTest.groovy` | `crates/math-engines/src/clarabel_provider.rs` | Ported (`ortools-lp`, `energy-dispatch`, `production-plan`) |
| `src/test/groovy/org/moqui/math/dsl/DslParameterTest.groovy` | `crates/math-lang/src/resolve.rs` | Ported |
| `src/test/groovy/org/moqui/math/dsl/DslProceduralTest.groovy` | `crates/math-lang/src/parser.rs` | Ported (`M013` negative corpus) |
| `src/test/groovy/org/moqui/math/dsl/DslShapeInferenceTest.groovy` | `crates/math-lang/src/types.rs` | Ported (`M004` negative corpus) |
| `src/test/groovy/org/moqui/math/dsl/DslSymbolResolutionTest.groovy` | `crates/math-lang/src/resolve.rs` | Ported (`M003` negative corpus) |
| `src/test/groovy/org/moqui/math/dsl/DslUomDimensionTest.groovy` | `crates/math-lang/src/types.rs` | Ported (`M008` negative corpus) |
| `src/test/groovy/org/moqui/math/dsl/DslVocabularyTest.groovy` | `crates/math-lang/src/vocab/seed.rs` | Ported |
| `src/test/groovy/org/moqui/math/dsl/EnumCatalogueTest.groovy` | `crates/math-lang/src/vocab/seed.rs` + `test/MathSeed.spec.js` | Ported |
| `src/test/groovy/org/moqui/math/dsl/GalleryEquivalenceTest.groovy` | `crates/math-lang/src/lib.rs` | Ported |
| `src/test/groovy/org/moqui/math/dsl/MathDslPrettyPrinterTest.groovy` | `crates/math-lang/src/emit.rs` | Ported (deterministic output) |
| `src/test/groovy/org/moqui/math/dsl/MathDslSecurityTest.groovy` | `src/path_guard.rs` + `test/MathServices.spec.js` | Ported (`MATH_MODEL_RUN`/`EDIT` + path guard) |
| `src/test/groovy/org/moqui/math/dsl/MathDslTest.groovy` | `crates/math-lang/src/lib.rs` | Ported |
| `src/test/groovy/org/moqui/math/dsl/MatrixProductPrototypeTest.groovy` | `test/math/matrix_product.math` | Ported |
| `src/test/groovy/org/moqui/math/dsl/NoHardcodedDefaultsTest.groovy` | `crates/math-lang/src/vocab/seed.rs` | Ported |
| `src/test/groovy/org/moqui/math/dsl/NoPositionalFallbackTest.groovy` | `crates/math-lang/src/catalog.rs` | Ported (`M005` negative corpus) |
| `src/test/groovy/org/moqui/math/dsl/PurePlanExecutionTest.groovy` | `crates/math-engines/src/lib.rs` | Ported |
| `src/test/groovy/org/moqui/math/dsl/ReadmeCapabilitiesTest.groovy` | `crates/math-lang/src/vocab/seed.rs` | Ported |
| `src/test/groovy/org/moqui/math/dsl/ScopedParameterTest.groovy` | `crates/math-lang/src/vocab/seed.rs` | Ported |
| `src/test/groovy/org/moqui/math/dsl/TimeSeriesAndParametricPathTest.groovy` | `test/MathModel.spec.js` | Ported |
| `src/test/groovy/org/moqui/math/dsl/TransformerContractTest.groovy` | `test/math/nanogpt.math` + `crates/math-lang/src/catalog.rs` | Ported |
| `src/test/groovy/org/moqui/math/dsl/VocabularySnapshotTest.groovy` | `crates/math-lang/src/vocab/seed.rs` | Ported |
| `src/test/groovy/org/moqui/math/entity/ModelValueTest.groovy` | `test/MathModel.spec.js` + `test/MathViews.spec.js` | Ported |
| `src/test/groovy/org/moqui/math/entity/NamedModelContainerTest.groovy` | `test/MathCorpus.spec.js` | Ported |
| `src/test/groovy/org/moqui/math/jax/JaxPanamaTest.groovy` | Abandoned | JAX dropped (D8) |
| `src/test/groovy/org/moqui/math/jena/JenaGraphAdapterTest.groovy` | Abandoned | Jena dropped (D8) |
| `src/test/groovy/org/moqui/math/libtorch/LibTorchGuardRailTest.groovy` | `worker/tests/worker_security.rs` | Ported |
| `src/test/groovy/org/moqui/math/libtorch/LibTorchNativeLifecycleTest.groovy` | `src/worker_supervisor.rs` + `worker/src/main.rs` | Ported |
| `src/test/groovy/org/moqui/math/libtorch/LibTorchNativeTest.groovy` | `worker/src/engines.rs` | Ported (feature `libtorch`) |
| `src/test/groovy/org/moqui/math/libtorch/LibTorchPanamaTest.groovy` | Abandoned | Panama replaced by isolated worker IPC (D6) |
| `src/test/groovy/org/moqui/math/libtorch/LibTorchProviderTest.groovy` | `test/MathWorkerSkip.spec.js` | Ported |
| `src/test/groovy/org/moqui/math/memory/ExternalContentTest.groovy` | `src/path_guard.rs` + `worker/tests/worker_security.rs` | Ported |
| `src/test/groovy/org/moqui/math/memory/NativeMemoryMapperTest.groovy` | Abandoned | Panama arena replaced by worker process (D6) |
| `src/test/groovy/org/moqui/math/memory/SafetensorsReaderTest.groovy` | `crates/math-engines/src/tensor.rs` | Ported |
| `src/test/groovy/org/moqui/math/memory/ScopedArenaTest.groovy` | Abandoned | Panama arena replaced by worker process (D6) |
| `src/test/groovy/org/moqui/math/memory/TensorMemoryPoolTest.groovy` | Abandoned | Managed per-run in worker (D6) |
| `src/test/groovy/org/moqui/math/moqui/MoquiLookupsTest.groovy` | `test/MathSeed.spec.js` | Ported |
| `src/test/groovy/org/moqui/math/moqui/MoquiSchemaInspectorTest.groovy` | `test/MathCorpus.spec.js` | Ported |
| `src/test/groovy/org/moqui/math/onnx/OnnxRuntimeTest.groovy` | `worker/src/engines.rs` | Ported (feature `ort`) |
| `src/test/groovy/org/moqui/math/opencv/OpenCvPanamaTest.groovy` | `worker/src/engines.rs` | Ported (feature `opencv`) |
| `src/test/groovy/org/moqui/math/openfoam/OpenFoamProviderTest.groovy` | `worker/src/engines.rs` | Ported (`validate_openfoam_case`) |
| `src/test/groovy/org/moqui/math/ortools/OrToolsProviderTest.groovy` | `crates/math-engines/src/clarabel_provider.rs` | Ported (Clarabel + HiGHS) |
| `src/test/groovy/org/moqui/math/petsctao/PetscTaoNativeTest.groovy` | `crates/math-engines/src/argmin_provider.rs` | Ported (Clarabel QP + argmin) |
| `src/test/groovy/org/moqui/math/petsctao/PetscTaoPanamaTest.groovy` | Abandoned | Panama replaced by pure-Rust Clarabel/argmin (D5) |
| `src/test/groovy/org/moqui/math/petsctao/PetscTaoProviderTest.groovy` | `crates/math-engines/src/argmin_provider.rs` | Ported |
| `src/test/groovy/org/moqui/math/pool/ConcurrentEnginePoolTest.groovy` | `src/worker_supervisor.rs` | Ported |
| `src/test/groovy/org/moqui/math/resilience/NativeCrashResilienceTest.groovy` | `src/worker_supervisor.rs` + `worker/tests/worker_security.rs` | Ported |
| `src/test/groovy/org/moqui/math/spi/MathProviderRegistryTest.groovy` | `crates/math-engines/src/lib.rs` | Ported |
| `src/test/groovy/org/moqui/math/spi/MathProviderTest.groovy` | `crates/math-engines/src/lib.rs` | Ported |
| `src/test/groovy/org/moqui/math/status/StatusFlowEngineTest.groovy` | Abandoned | `MathModel` uses native Moqui `StatusFlow` |
| `src/test/groovy/org/moqui/math/tensor/TensorValidatorTest.groovy` | `crates/math-engines/src/tensor.rs` | Ported |
| `src/test/groovy/org/moqui/math/viz/ChartDeductionTest.groovy` | `crates/math-engines/src/viz.rs` | Ported |
| `src/test/groovy/org/moqui/math/viz/ChartDslTest.groovy` | `test/math/damped_oscillator.math` | Ported |
| `src/test/groovy/org/moqui/math/viz/ChartViewerHtmlTest.groovy` | `crates/math-engines/src/viz.rs` | Ported |
| `src/test/groovy/org/moqui/math/viz/CoordinateSystemTest.groovy` | `test/math/matrix_decompositions.math` | Ported |
| `src/test/groovy/org/moqui/math/viz/OpenFoamCavityVisualizationTest.groovy` | `test/math/openfoam_cavity.math` | Ported |
| `src/test/groovy/org/moqui/math/viz/UomConversionVizTest.groovy` | `crates/math-lang/src/types.rs` | Ported |
| `src/test/groovy/org/moqui/math/viz/VegaLiteCompilerTest.groovy` | `crates/math-engines/src/viz.rs` | Ported |
