# Execution Providers (`moqui-math`)

**State after the review of 2026-12-05 (M5 reopened, see `docs/Decisions.md`).** The functions below exist in
`crates/math-engines`, but no provider is compiled from a `MathIr` yet: each solver is a standalone function, and
its oracle test builds the problem by hand instead of reading it from a `.math` file. `run#MathModel` registers
only the reference provider, and that one runs ReLU on its first input. This table says what exists today; the
column "Missing" is the work of point D of `Correzioni M3-M8.md`.

## Pure-Rust In-Process Providers (`crates/math-engines`)

All server-process engines have zero C/C++ build dependencies (`cargo tree -e build -i cc` empty).

| Engine | Exists today | Test today | Missing |
| --- | --- | --- | --- |
| `MmsmReference` | about 10 tensor functions in `tensor.rs` (broadcast add/sub/mul/div, matmul 2-D, ReLU, GELU, SiLU, sigmoid, softmax); `.npy` and `.safetensors` readers (`bf16`/`f16`/`f32`/`f64`); recipes LayerNorm, RMSNorm, SDPA in `decomp.rs` | `npy_and_safetensors_parity_with_groovy_math_fixtures`, `rejects_incompatible_broadcast_shapes` | DAG traversal; the 36 operations; parity with `decoder_ops`; recipes MHA, PositionalEncoding, RotaryEmbedding with parity tests |
| `MmsmFaer` | SVD, QR, Cholesky, solve, Frobenius norm | `matrix_decomposition_plan_oracles` (hand-written matrix) | `compile(&MathIr)`; LU, LDLᵀ, eigen, Schur, Hessenberg; "not supported by faer" errors |
| `MmsmClarabel` | LP/QP through Clarabel | `ortools_lp_oracle`, `energy_dispatch_oracle`, `production_plan_oracle`, `infeasible_and_unbounded_return_status_not_number` (hand-written matrices) | conic form built from the objective and constraint DAG |
| `MmsmArgmin` | L-BFGS, Nelder-Mead on Rosenbrock | `rosenbrock_oracles_lbfgs_and_nelder_mead` (function written in the test) | function and gradient from the IR; BFGS, simulated annealing |
| `MmsmPumpkin` | n-queens model | `n_queens_oracles_8_sat_3_unsat` (model written in the test) | CP model from the IR; `cumulative`; a small scheduling oracle |
| `MmsmDiffsol` | **not diffsol**: RK4 and a hand-written implicit Euler (`integrate_bdf_stiff`) | `damped_oscillator_matches_closed_form_within_1e6`, `stiff_robertson_problem_conserves_mass` (mass and `0.98 < y₁ < 0.99` only) | diffsol (without DiffSL, D7); ODE system from the IR; Robertson against published values, 1e-4 relative |

## Methods without an engine (D13)

The method → engine table is meant to come from `<method-engine>` in `MoquiConf.xml`. Today it is written in
`src/services.rs`, and an engine that is not registered returns empty results without an error; point C of
`Correzioni M3-M8.md` replaces both. Methods without an engine (`MmsmJax`, `MmsmJaxJit`, `MmsmOrTools`,
`MmsmPetscTao`, `MmsmJena`, `MmsmFem`, `MmsmFdm`, …) already fail with `nessuna engine per <metodo>`.
