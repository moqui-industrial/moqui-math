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
