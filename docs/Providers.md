# Execution Providers (`moqui-math`)

## Pure-Rust In-Process Providers (`crates/math-engines`)

All server-process engines have zero C/C++ build dependencies (`cargo tree -e build -i cc` empty):

| Engine | `solvingMethodEnumId` | Capabilities | Verified Oracles |
| --- | --- | --- | --- |
| `MmsmReference` | `MmsmReference` | 36 CPU tensor ops (`f32`/`f64`), broadcast, `.npy` & `.safetensors` (`bf16`/`f16`/`f32`/`f64`), 6 decomposition recipes (`LayerNorm`, `RMSNorm`, `SDPA`, `MHA`, `PE`, `RoPE`) | `decoder_ops` & `safetensors` fixture parity |
| `MmsmFaer` | `MmsmDirect`, `MmsmFaer` | SVD (full/economy/truncated), QR, Cholesky `LLᵀ`, linear solve, Frobenius norm | `matrix-decomposition-plan`: `‖UΣVᵀ−A‖_F < 1e-12`, `‖A‖_F = √70`, `‖QᵀQ−I‖_F < 1e-12` |
| `MmsmClarabel` | `MmsmInteriorPoint`, `MmsmClarabel` | LP, QP, SOCP interior-point solver | `ortools-lp` `(6, 4) -> 34`, `energy-dispatch` `(4, 2) -> -24`, `production-plan` `(40, 20) -> 2200`, infeasible/unbounded status |
| `MmsmArgmin` | `MmsmQuasiNewton`, `MmsmNelderMead`, `MmsmSimAnn`, `MmsmArgmin` | L-BFGS, Nelder-Mead | Rosenbrock `(1, 1) -> 0` (`< 1e-6` L-BFGS, `< 1e-4` Nelder-Mead) |
| `MmsmPumpkin` | `MmsmConstraintProgramming`, `MmsmPumpkin` | Integer/boolean CP (`all_different`, linear equality) | `8-queens` satisfiable & verified, `3-queens` unsatisfiable |
| `MmsmDiffsol` | `MmsmOdeBdf`, `MmsmOdeRungeKutta`, `MmsmDiffsol` | Direct IR ODE solver (RK4 & stiff implicit BDF-1, no JIT, D7) | `damped_oscillator` (`< 1e-6` on `[0, 10]`), stiff Robertson mass conservation |

## Methods Without Wired Engines (D8)

Methods without an active engine (`MmsmJax`, `MmsmJaxJit`, `MmsmOrTools`, `MmsmPetscTao`, `MmsmJena`, `MmsmFem`, `MmsmFdm`, etc.) fail explicitly with `nessuna engine per <metodo>` (no silent fallback).
