# Candle Provider Coverage

Pinned fork: `https://github.com/moqui/candle` (`0.11.1`, rev `07871cb2bf99bc6d5dc79c8dfc10708e378de479`).
Machine-readable manifest: `docs/provider-coverage.json`.

## Summary Metrics

- **Inventoried public mathematical symbols**: `149 / 149 (100.0%)`
- **IR-representable primitives implemented in `CandleProvider` / `CandleTraining`**: `146 / 146 (100.0%)`
- **IR-representable primitives verified by executable CPU tests (`verified_cpu`)**: `146 / 146 (100.0%)` (`146 / 149` = `98.0%` of total inventory)
- **Distinct `MmsmCandle` `TransformationType` operations executed and verified on CPU**: `183 / 183 (100.0%)`
- **Blocked on missing DSL / seed `TransformationType` (`blocked_no_dsl_op`)**: `0 / 149 (0.0%)` (the operators of the language still to add)
- **Fork inference-only kernels without autograd (`excluded_inference_only`)**: `3 / 149 (2.0%)`
- **Physical GPU verification (`cuda`, `metal`, `vulkan`)**: `0 / 146 (0.0%)` (`blocked_no_hardware` on CPU-only verification host; device selection and explicit `E013` refusal without CPU fallback are verified)
- **LibTorch parity**: `179 / 179` of `MmsmLibTorch`'s operations are also in `MmsmCandle` (`183` operations in `MmsmCandle`, adding `TtMinimize`, `TtMaximize`, `TtMatrixIdentity`, `TtMatrixLowerTriang`), each against the reference executor in `candle_executes_every_declared_operation_against_oracle`; those Candle has no kernel for are built from its operations, copied by a map of places, or computed in a *host step* (Providers.md, `MmsmCandle`), whose derivatives `candle_host` checks against differences. Deterministic PyTorch training trajectory parity (`< 1e-10`) on `test/fixtures/training`.

## Relevant Mathematical Primitives

| Symbol | Version | Category | `.math` Signature | Enum | Adapter | AD | Test | Status |
|---|---|---|---|---|---|---|---|---|
| `candle_core::Tensor::zeros` | `0.11.1` | creation | `zeros(n₁, …)` | `TtTensorFull` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::ones` | `0.11.1` | creation | `ones(n₁, …)` | `TtTensorFull` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::full` | `0.11.1` | creation | `full(c; shape = (n₁, …))` | `TtTensorFull` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::eye` | `0.11.1` | creation | `eye(n)` | `TtMatrixIdentity` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::arange` | `0.11.1` | creation | `arange(a, b)` | `TtTensorArange` | composition | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::arange_step` | `0.11.1` | creation | `arange(a, b; step = h)` | `TtTensorArange` | composition | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::rand` | `0.11.1` | creation | `random(s; distribution = uniform(0, 1), shape)` | `TtRandom` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::randn` | `0.11.1` | creation | `random(s; distribution = normal(0, 1), shape)` | `TtRandom` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::from_vec` | `0.11.1` | creation | `literal/input tensor` | `N/A` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::reshape` | `0.11.1` | shape | `reshape(x, shape)` | `TtTensorReshape` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::transpose` | `0.11.1` | shape | `transpose(x; dim0, dim1)` | `TtTensorPermute` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::t` | `0.11.1` | shape | `xᵀ` | `TtMatrixTranspose` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::permute` | `0.11.1` | shape | `permute(x, dims)` | `TtTensorPermute` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::squeeze` | `0.11.1` | shape | `squeeze(x; dim)` | `TtTensorSqueeze` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::unsqueeze` | `0.11.1` | shape | `unsqueeze(x; dim)` | `TtTensorUnsqueeze` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::flatten` | `0.11.1` | shape | `flatten(x; start, end)` | `TtTensorReshape` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_as` | `0.11.1` | shape | `broadcast(x, shape)` | `TtTensorExpand` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::expand` | `0.11.1` | shape | `expand(x, shape)` | `TtTensorExpand` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::cat` | `0.11.1` | shape | `concat(xs; dim)` | `TtTensorConcat` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::stack` | `0.11.1` | shape | `stack(a, b, …; dim = k)` | `TtTensorStack` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::narrow` | `0.11.1` | indexing | `slice(x; dim, start, len)` | `TtTensorSplit` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::chunk` | `0.11.1` | indexing | `chunk(x; chunks, dim)` | `TtTensorSplit` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::repeat` | `0.11.1` | shape | `repeat(x, repeats)` | `TtTensorRepeat` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::pad_with_zeros` | `0.11.1` | shape | `pad(x; dim, left, right)` | `TtTensorPad` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::pad_with_same` | `0.11.1` | shape | `pad_edge(x; dim, left, right)` | `TtTensorReplicationPad` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::flip` | `0.11.1` | shape | `flip(x, dims)` | `TtTensorFlip` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::roll` | `0.11.1` | shape | `roll(x; shifts, dims)` | `TtTensorRoll` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::tril2` | `0.11.1` | shape | `tril(x; k)` | `TtMatrixLowerTriang` | composition | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::triu2` | `0.11.1` | shape | `triu(x; k)` | `TtMatrixUpperTriang` | composition | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::to_dtype` | `0.11.1` | dtype | `to_dtype(x; dtype)` | `TtTensorToDtype` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::index_select` | `0.11.1` | indexing | `index_select(x, idx; dim)` | `TtTensorIndexSelect` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::gather` | `0.11.1` | indexing | `gather(x, idx; dim)` | `TtTensorGather` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::scatter` | `0.11.1` | indexing | `scatter(x, idx, src; dim)` | `TtTensorScatter` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::scatter_add` | `0.11.1` | indexing | `scatter_add(x, idx, src; dim)` | `TtTensorScatterAdd` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::index_add` | `0.11.1` | indexing | `index_add(x, idx, src; dim)` | `TtTensorIndexAdd` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::where_cond` | `0.11.1` | indexing | `where(cond, a, b)` | `TtTensorWhere` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::meshgrid` | `0.11.1` | creation | `X Y ≔ meshgrid(x, y; indexing)` | `TtTensorMeshgrid` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::unfold` | `0.11.1` | shape | `windows(x; length, step, dim)` | `TtTensorWindows` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::sort::sort_last_dim` | `0.11.1` | indexing | `sort(x; asc)` | `TtTensorSort` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::sort::arg_sort_last_dim` | `0.11.1` | indexing | `argsort(x; dim, descending)` | `TtTensorArgSort` | composition | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_add` | `0.11.1` | arithmetic | `a + b` | `TtTensorAdd` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_sub` | `0.11.1` | arithmetic | `a - b` | `TtTensorSub` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_mul` | `0.11.1` | arithmetic | `a ⊙ b` | `TtTensorMul` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_div` | `0.11.1` | arithmetic | `a / b` | `TtTensorDiv` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_pow` | `0.11.1` | arithmetic | `a ^ b` | `TtTensorPow` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::powf` | `0.11.1` | arithmetic | `x ^ p` | `TtTensorPow` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::affine` | `0.11.1` | arithmetic | `a*x + b` | `TtAffine` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::neg` | `0.11.1` | arithmetic | `-x` | `TtTensorNeg` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::abs` | `0.11.1` | arithmetic | `|x|` | `TtTensorAbs` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::sqr` | `0.11.1` | arithmetic | `x²` | `TtTensorPow` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::sqrt` | `0.11.1` | arithmetic | `√x` | `TtTensorSqrt` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::recip` | `0.11.1` | arithmetic | `1/x` | `TtTensorReciprocal` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::exp` | `0.11.1` | arithmetic | `exp(x)` | `TtTensorExp` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::log` | `0.11.1` | arithmetic | `ln(x)` | `TtTensorLog` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::sin` | `0.11.1` | arithmetic | `sin(x)` | `TtTensorSin` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::cos` | `0.11.1` | arithmetic | `cos(x)` | `TtTensorCos` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::tanh` | `0.11.1` | arithmetic | `tanh(x)` | `TtTensorTanh` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::erf` | `0.11.1` | arithmetic | `erf(x)` | `TtTensorErf` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::ceil` | `0.11.1` | arithmetic | `ceil(x)` | `TtTensorCeil` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::floor` | `0.11.1` | arithmetic | `floor(x)` | `TtTensorFloor` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::round` | `0.11.1` | arithmetic | `round(x)` | `TtTensorRound` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::sign` | `0.11.1` | arithmetic | `sign(x)` | `TtTensorSign` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::clamp` | `0.11.1` | arithmetic | `clamp(x; min, max)` | `TtTensorClamp` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_maximum` | `0.11.1` | arithmetic | `max(a, b)` | `TtTensorMaximum` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_minimum` | `0.11.1` | arithmetic | `min(a, b)` | `TtTensorMinimum` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_eq` | `0.11.1` | comparison | `a = b` | `TtTensorEq` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_ne` | `0.11.1` | comparison | `a ≠ b` | `TtTensorNe` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_lt` | `0.11.1` | comparison | `a < b` | `TtTensorLt` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_le` | `0.11.1` | comparison | `a ≤ b` | `TtTensorLe` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_gt` | `0.11.1` | comparison | `a > b` | `TtTensorGt` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_ge` | `0.11.1` | comparison | `a ≥ b` | `TtTensorGe` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::sum` | `0.11.1` | reduction | `sum(x; dim)` | `TtTensorSum` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::sum_keepdim` | `0.11.1` | reduction | `sum(x; dim, keepdim=true)` | `TtTensorSum` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::sum_all` | `0.11.1` | reduction | `sum(x)` | `TtTensorSum` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::mean` | `0.11.1` | reduction | `mean(x; dim)` | `TtTensorMean` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::mean_keepdim` | `0.11.1` | reduction | `mean(x; dim, keepdim=true)` | `TtTensorMean` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::mean_all` | `0.11.1` | reduction | `mean(x)` | `TtTensorMean` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::var` | `0.11.1` | reduction | `var(x; dim)` | `TtTensorVar` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::var_keepdim` | `0.11.1` | reduction | `var(x; dim, keepdim=true)` | `TtTensorVar` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::max` | `0.11.1` | reduction | `max(x; dim)` | `TtTensorMax` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::max_keepdim` | `0.11.1` | reduction | `max(x; dim, keepdim=true)` | `TtTensorMax` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::max_all` | `0.11.1` | reduction | `max(x)` | `TtTensorMax` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::min` | `0.11.1` | reduction | `min(x; dim)` | `TtTensorMin` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::min_keepdim` | `0.11.1` | reduction | `min(x; dim, keepdim=true)` | `TtTensorMin` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::min_all` | `0.11.1` | reduction | `min(x)` | `TtTensorMin` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::argmax` | `0.11.1` | reduction | `argmax(x; dim)` | `TtTensorArgMax` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::argmax_keepdim` | `0.11.1` | reduction | `argmax(x; dim, keepdim=true)` | `TtTensorArgMax` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::argmin` | `0.11.1` | reduction | `argmin(x; dim)` | `TtTensorArgMin` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::argmin_keepdim` | `0.11.1` | reduction | `argmin(x; dim, keepdim=true)` | `TtTensorArgMin` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::cumsum` | `0.11.1` | reduction | `cumsum(x; dim)` | `TtTensorCumSum` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::log_sum_exp` | `0.11.1` | reduction | `logsumexp(x; dim, keepdim)` | `TtTensorLogSumExp` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::matmul` | `0.11.1` | linalg | `A B` | `TtMatrixProduct` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::broadcast_matmul` | `0.11.1` | linalg | `A B` | `TtMatrixProduct` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::mv` | `0.11.1` | linalg | `A v` | `TtMatrixProduct` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::dot` | `0.11.1` | linalg | `u ⋅ v` | `TtVectorDot` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::norm` | `0.11.1` | linalg | `‖x‖` | `TtNorm` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::relu` | `0.11.1` | activation | `ReLU(x)` | `TtTensorReLu` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::gelu` | `0.11.1` | activation | `GeLU(x)` | `TtTensorGelu` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::gelu_erf` | `0.11.1` | activation | `GeLU(x)` | `TtTensorGelu` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::silu` | `0.11.1` | activation | `SiLU(x)` | `TtTensorSilu` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::elu` | `0.11.1` | activation | `ELU(x; alpha)` | `TtTensorElu` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::ops::sigmoid` | `0.11.1` | activation | `sigmoid(x)` | `TtTensorSigmoid` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::ops::hard_sigmoid` | `0.11.1` | activation | `hard_sigmoid(x)` | `TtTensorHardSigmoid` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::ops::leaky_relu` | `0.11.1` | activation | `leaky_relu(x; slope)` | `TtTensorLeakyReLu` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::ops::selu` | `0.11.1` | activation | `selu(x)` | `TtTensorSelu` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::ops::mish` | `0.11.1` | activation | `mish(x)` | `TtTensorMish` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::ops::swiglu` | `0.11.1` | activation | `swiglu(x)` | `TtTensorSwiGlu` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::ops::softmax` | `0.11.1` | activation | `softmax(x; dim)` | `TtTensorSoftmax` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::ops::log_softmax` | `0.11.1` | activation | `log_softmax(x; dim)` | `TtTensorLogSoftmax` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::activation::prelu` | `0.11.1` | activation | `prelu(x; weight = a)` | `TtTensorPRelu` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::ops::dropout` | `0.11.1` | regularization | `dropout(x; p)` | `TtDropout` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::linear::linear` | `0.11.1` | layer | `linear(x, W, b)` | `TtAffine` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::layer_norm::layer_norm` | `0.11.1` | normalization | `LN(x; gamma, beta, eps)` | `TtLayerNorm` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::layer_norm::rms_norm` | `0.11.1` | normalization | `RMSNorm(x; gamma, eps)` | `TtRMSNorm` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::batch_norm::BatchNorm` | `0.11.1` | normalization | `BN(x; gamma, beta, mean, var)` | `TtBatchNorm` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::group_norm::group_norm` | `0.11.1` | normalization | `GN(x; groups, gamma, beta, eps)` | `TtGroupNorm` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::embedding::embedding` | `0.11.1` | layer | `E[idx]` | `TtEmbedding` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::encoding::one_hot` | `0.11.1` | encoding | `one_hot(y; classes = C)` | `TtTensorOneHot` | direct | no | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::sampling::gumbel_softmax` | `0.11.1` | sampling | `gumbel_softmax(x; seed, temperature, dim, hard, stream); the argmax of hard = 1 is Candle's sample, with the repeatable draws of the reference executor` | `TtGumbelSoftmax` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::conv::conv1d` | `0.11.1` | conv | `conv1d(x, k; stride, pad, dilation, groups)` | `TtConv1d` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::conv::conv_transpose1d` | `0.11.1` | conv | `conv_transpose1d(x; W, b, stride, padding, output_padding, dilation, groups)` | `TtConvTranspose1d` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::conv::conv2d` | `0.11.1` | conv | `conv2d(x, k; stride, pad, dilation, groups)` | `TtConv2d` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::conv::conv_transpose2d` | `0.11.1` | conv | `conv_transpose2d(x; W, b, stride, padding, output_padding, dilation, groups)` | `TtConvTranspose2d` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::avg_pool2d` | `0.11.1` | pooling | `avg_pool2d(x; kernel, stride)` | `TtAvgPool2d` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::max_pool2d` | `0.11.1` | pooling | `max_pool2d(x; kernel, stride)` | `TtMaxPool2d` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::upsample_nearest1d` | `0.11.1` | upsample | `upsample_nearest1d(x; size)` | `TtUpsample` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::upsample_nearest2d` | `0.11.1` | upsample | `upsample_nearest2d(x; h, w)` | `TtUpsample` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::upsample_bilinear2d` | `0.11.1` | upsample | `upsample_bilinear2d(x; h, w)` | `TtUpsample` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::rotary_emb::rope` | `0.11.1` | attention | `rope(x, cos, sin)` | `TtRotaryEmbedding` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::rotary_emb::rope_i` | `0.11.1` | attention | `rope_i(x, cos, sin)` | `TtRotaryEmbedding` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::rotary_emb::rope_thd` | `0.11.1` | attention | `rope_thd(x, cos, sin)` | `TtRotaryEmbedding` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::rnn::lstm` | `0.11.1` | rnn | `lstm(x; W, U, b, b_U, h₀, c₀, output)` | `TtLstm` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::rnn::gru` | `0.11.1` | rnn | `gru(x; W, U, b, b_U, h₀, output)` | `TtGru` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_core::Tensor::backward` | `0.11.1` | autograd | `grad(loss, params)` | `N/A` | direct | yes | `candle_training_matches_pytorch_oracle_across_optimizers_and_schedules_f5_f6` | `verified_cpu` |
| `candle_nn::loss::nll` | `0.11.1` | loss | `nll_loss(p, y; weights, reduction)` | `TtLossNll` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::loss::cross_entropy` | `0.11.1` | loss | `cross_entropy(logits, target)` | `TtLossCrossEntropy` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::loss::mse` | `0.11.1` | loss | `mean((pred - target)²)` | `TtLossMse` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::loss::binary_cross_entropy_with_logit` | `0.11.1` | loss | `bce_with_logits(logits, target)` | `TtLossBceWithLogits` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::loss::huber` | `0.11.1` | loss | `huber_loss(ŷ, y; delta, reduction)` | `TtLossHuber` | composition | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::optim::SGD` | `0.11.1` | optimizer | `SGD(lr, momentum)` | `TtOptimizerSgd` | composition | yes | `candle_training_matches_pytorch_oracle_across_optimizers_and_schedules_f5_f6` | `verified_cpu` |
| `candle_nn::optim::AdamW` | `0.11.1` | optimizer | `AdamW(lr, beta1, beta2, eps, wd)` | `TtOptimizerAdamW` | composition | yes | `candle_training_matches_pytorch_oracle_across_optimizers_and_schedules_f5_f6` | `verified_cpu` |
| `candle_nn::attention::cpu_flash::flash_attn` | `0.11.1` | fork_op | `Attention(Q; K, V, scale) without a mask: the fused kernel in an F32 run without derivative, the operations otherwise` | `TtScaledDotProductAttention` | fused | no (the operations in a training) | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::fused::causal_conv1d` | `0.11.1` | fork_op | `N/A (inference-only)` | `N/A` | excluded_inference | inference_only | `none` | `excluded_inference_only` |
| `candle_nn::fused::silu_mul` | `0.11.1` | fork_op | `silu(a) ⊙ b` | `TtTensorSilu+TtTensorMul` | composition | inference_only | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::fused::qk_norm_rope` | `0.11.1` | fork_op | `N/A (inference-only)` | `N/A` | excluded_inference | inference_only | `none` | `excluded_inference_only` |
| `candle_nn::fused::topk_softmax` | `0.11.1` | fork_op | `softmax(topk(x; k)) along the rows of a matrix, largest, k <= 32: the fused kernel in an F32 run without derivative, the operations otherwise` | `TtTensorSoftmax+TtTensorTopK` | fused | no (the operations in a training) | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::gated_delta_net::gated_delta_net` | `0.11.1` | fork_op | `gated_delta_net(q; key, value, beta, alpha, dt_bias, decay, gate, weight, state, eps, scale, gate_activation, output); the fused kernel in F32 inference runs, the same rule from Candle operations otherwise` | `TtGatedDeltaNet` | direct | yes | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::hyper_connection::hc_mix` | `0.11.1` | fork_op | `mean(X ⊙ σ(G); dim = 2) of X, G in R^{rows x streams x d}: the fused kernel in an F32 run without derivative, the operations otherwise` | `TtTensorMean+TtTensorMul+TtTensorSigmoid` | fused | no (the operations in a training) | `candle_executes_every_declared_operation_against_oracle` | `verified_cpu` |
| `candle_nn::moe::moe_gemm` | `0.11.1` | fork_op | `N/A (inference-only)` | `N/A` | excluded_inference | inference_only | `none` | `excluded_inference_only` |

## Fused Kernels of the Fork

The fork adds 26 fused kernels: one computation in a single pass, in 32 bits and without a derivative. The language
has no operator for them but `gated_delta_net`, whose rule it could not write otherwise ([Language.md](Language.md),
Fused kernels). Candle runs a kernel *recognized* in place of the composition it computes, when the run is in F32,
does not train and no operand carries a derivative, and names it in the messages of the run (`fused kernels: …`);
in any other run, and for a shape the kernel does not take, the operations run as written. A kernel *as written* is a
composition the plan holds in too many forms to recognize, or not a function of its operands: its values are those
of the operations. Checked by `candle.rs` blocks 15 and 16; listed in `provider-coverage.json` (`fused_kernels`).

| Kernel | Use | Composition | Note |
|---|---|---|---|
| `candle_nn::gated_delta_net::gated_delta_net` | operator | `gated_delta_net(q; key, value, beta, alpha, dt_bias, decay, gate, weight, state, ...)` | the operator of the language; its fused kernel in an F32 run without derivative |
| `candle_nn::attention::flash_attn` | recognized | `Attention(Q; K, V, scale) without a mask, the same heads in Q, K and V` | used in an F32 run without derivative |
| `candle_nn::fused::topk_softmax` | recognized | `softmax(topk(x; k)) along the rows of a matrix, largest, k <= 32` | used in an F32 run without derivative |
| `candle_nn::fused::silu_mul` | recognized | `SiLU(g) ⊙ u, g and u of one shape` | used in an F32 run without derivative |
| `candle_nn::hyper_connection::hc_mix` | recognized | `mean(X ⊙ σ(G); dim = 2), X and G of rank 3 and one shape` | used in an F32 run without derivative |
| `candle_nn::fused::group_norm` | recognized | `GroupNorm(x; groups, γ, β, eps)` with γ and β of the channels, no running statistics | used in an F32 run without derivative; CUDA's kernel, `None` on another device, where the formula runs as written; not run on a GPU here (since `07871cb`) |
| `candle_nn::fused::silu_scaled_prefix` | as written | `SiLU(c · x[:, 1:w])` | runs as written: a slice and a scaling the plan has in many forms; the values are the same |
| `candle_nn::fused::weighted_sum` | as written | `sum(w ⊙ y; dim = 2) with w broadcast over the last axis` | runs as written: the broadcast of w has many forms; the values are the same |
| `candle_nn::fused::add_gated` | as written | `b + y ⊙ σ(x · v)` | runs as written: the product by rows has many forms; the values are the same |
| `candle_nn::hyper_connection::hc_combine` | as written | `R + 2 · out ⊙ σ(c · inject) broadcast over the streams` | runs as written: the broadcast over the streams has many forms; the values are the same |
| `candle_nn::hyper_connection::hc_norm` | as written | `the RMS norm of each stream scaled by its weights` | runs as written: RMSNorm and a product; the kernel's normalization axis is fixed |
| `candle_nn::fused::causal_conv1d` | as written | `a depthwise causal convolution with a carried state` | runs as written (conv1d with groups and padding): the kernel returns a state for the next call, which a run does not carry |
| `candle_nn::fused::qk_norm_rope` | as written | `per-head RMS norm and rotary embedding of queries and keys` | runs as written (RMSNorm, RoPE): a layout of one model family, queries and gates interleaved |
| `candle_nn::fused::qk_norm_rope_cos_sin` | as written | `qk_norm_rope with angles given` | runs as written: the layout of qk_norm_rope |
| `candle_nn::fused::attention_gated` | as written | `causal attention over a key/value cache, gated by σ` | runs as written: it reads a cache written in place |
| `candle_nn::fused::attention_gated_selected` | as written | `attention_gated over selected blocks` | runs as written: the cache and a block selection of one model |
| `candle_nn::fused::sdpa_half` | as written | `softmax(q kᵀ · scale) v` with f16 products on CUDA's tensor cores | not used: its f16 products change the values and it does not check the range of f16, so an F32 run keeps `flash_attn`; inference only (since `07871cb`) |
| `candle_nn::fused::kv_write` | as written | `writes keys and values in a cache` | not a function: it changes its operand in place |
| `candle_nn::fused::qsa_select` | as written | `the block choice of a sparse attention` | not used: an indexer of one model, its result positions for attention_gated_selected |
| `candle_nn::fused::qsa_pool` | as written | `pools the rows of a block, in place` | not a function: it writes its operand in place |
| `candle_nn::fused::qsa_query` | as written | `per-head RMS norm and rotation of the queries of the sparse attention` | not used: a step of one model's sparse attention |
| `candle_nn::fused::qsa_scores` | as written | `block scores of the sparse attention` | not used: a step of one model's sparse attention |
| `candle_nn::fused::top_k` | as written | `the k largest of each row in no order` | not used: its order is unspecified, while topk gives the largest first |
| `candle_nn::moe::moe_gemm` | as written | `grouped products of the experts of a mixture` | not used: CUDA only, which this host has no device for |
| `candle_nn::moe::moe_gemm_gguf` | as written | `moe_gemm on quantized weights` | not used: quantized weights are outside the language |
| `candle_nn::gated_delta_net::gated_delta_net_in_place` | as written | `gated_delta_net updating its state in place` | not a function: it changes its operand in place; gated_delta_net with output = "state" gives the state |
| `candle_nn::attention::flash_attn_varlen_unfused` | as written | `attention over sequences of different lengths packed together` | not used: ragged sequences are outside the language |
| `candle_nn::attention::flash_attn_varlen_cpu` | as written | `flash_attn over packed sequences of different lengths` | not used: ragged sequences are outside the language; flash_attn uses it for a batch |

## Excluded Non-Mathematical / Infrastructure Modules

| Module / Group | Verifiable Reason |
|---|---|
| `candle_core::backend` | Internal BackendStorage / BackendDevice traits and CPU/CUDA/Metal/Vulkan storage buffers |
| `candle_core::dummy_*` | Compile-time stub backends when GPU features are disabled |
| `candle_core::display` | Tensor formatting and PrinterOptions |
| `candle_core::npy / pickle / safetensors` | File format serialization; moqui-math uses contents.rs and tensor.rs |
| `candle_core::quantized` | GGUF/k-quant inference-only quantized storage (no autograd) |
| `candle_core::vulkan_shared / accelerate / mkl` | Platform-specific FFI / driver wrappers |
| `candle_nn::kv_cache` | Stateful LLM KV-cache for autoregressive production inference in ec.ml |
| `candle_nn::var_builder / var_map / init / sequential / func` | Model-construction helpers; moqui-math builds parameters from IR and MathModelData |
