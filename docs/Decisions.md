# Architecture & Language Decisions (`moqui-math`)

Pinned framework baseline:
- `mr-moqui` commit: `b29e052d4a80ef507c8575970eb59ce6328695f4`
- `moqui-math` baseline commit (`mr-moqui` branch): `aba93d866080a5e0e3dc6a64e37202d452ea4c2f`
- Baseline regression run (`./moq test --nobuild moqui-math --db fresh`): 3 features passed, 0 failed in 0.2s feature time (171.38s total with fresh DB load).

## Core Architectural Decisions (D1–D13)

| ID | Decision | Rationale |
|---|---|---|
| D1 | `.math` is purely declarative (AMPL `.mod`/`.dat` separation: `definition` / `model`). | No loops, assignments, or imperative statements in `.math`; execution is requested via services (`run#MathModel`, etc.). |
| D2 | No schema changes to `MathEntities.xml`. | All entities, fields, and relationships remain fixed; only seed enumerations (`MathData.xml`) are extended in M1. |
| D3 | Pure-Rust server crate (`moqui_math`) + sub-crates (`crates/math-lang`, `crates/math-ir`, `crates/math-worker-proto`). | Keeps the `moqui` server binary free of C/C++ toolchains and isolates parsing/IR from runtime dependencies. |
| D4 | Type-directed parsing, deterministic IDs (ADR 0008), and role binding by name or homonymy — never positional. | Prevents silent operand swaps (ADR 0005). |
| D5 | Zero C/C++ build dependencies in `moqui_math` (`cargo tree -e build -i cc` must be empty). | Preserves fast, clean `mr-moqui` builds and prevents ABI/sanitizer contamination. |
| D6 | External C/C++ engines (`tch`, `highs`, `russcip`, `ort`, `opencv`, OpenFOAM) run in a separate `moqui-math-worker` process over framed length-prefixed JSON IPC. | Crash/OOM isolation, independent linking, explicit timeout and memory limits. |
| D7 | No JIT (no `diffsol` DiffSL JIT compilation); interpret IR directly in Rust (`ode_solvers` / `nalgebra`). | Avoids runtime codegen / Cranelift/LLVM dependencies in server or worker. |
| D8 | Explicit failure when a `solvingMethod` has no wired engine; no silent fallbacks. | Guarantees provenance and prevents mismatched solver results. |
| D9 | External weights/models (`← "file.npy"`, `implemented by "m.onnx"`) stored as `TensorContent` / `MathModelDefContent` with SHA-256 verification. | Reproducible provenance; no Python in `moqui-math` runtime or tests. |
| D10 | `model M2 := M1` copies parameter values from `M1` and applies overrides from `where`. | Matches `MathModel` flat schema without introducing parent-model FK. |
| D11 | `∀ ℓ ∈ L:` unrolls when `L` is fixed in the definition and vectorizes when `L` comes from model data. | Supports both Transformer blocks (nanoGPT) and indexed LP/MILP formulations. |
| D12 | 1-based indexing in `.math` syntax; converted to 0-based in a single lowering pass (`lower::index_base`). | Matches mathematical notation while keeping internal tensor/matrix indexing 0-based. |
| D13 | Native Rust `type="rust"` services registered via `submit_component!` and `MoquiConf.xml` tool factory where stateful. | Follows `mr-moqui` native component model (`runtime/components/dev/example`). |

## Language Design Decisions (12 Points)

1. Canonical pattern recognition (`x W + b` → `TtAffine`) alongside explicit operator form.
2. 1-based indexing at surface syntax; 0-based conversion isolated to `lower::index_base`.
3. LP/MILP stored as canonical expression DAG; solver matrices derived by the executor.
4. `∀ ℓ ∈ L:` unrolled for fixed sets, vectorized for data-driven sets.
5. `model M ≔ M₀` copies parameters from `M₀` then applies `where` overrides.
6. Unit symbols mapped to Moqui `Uom` IDs during lowering (`rad/s`, `m`, `s`, `m²/s`, `kg/m³`, `USD`, etc.).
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
