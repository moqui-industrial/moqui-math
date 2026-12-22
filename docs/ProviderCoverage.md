# Candle Provider Coverage

Pinned fork: `https://github.com/moqui/candle` (`0.11.1`, rev `f56391a037a48006af968518fca08551cbb7bbe0`).
Machine-readable manifest: `docs/provider-coverage.json`.

## Summary Metrics

- **Inventoried relevant mathematical primitives**: 142 / 142 (100.0%)
- **Fork inference-only ops (explicitly classified, no AD)**: 7
- **Implemented in `math-engines` Candle provider**: 27 / 142 (19.0%)
- **Verified on CPU**: 27 / 142 (19.0%) [+0 fork ops = 27/149]
- **CUDA / Metal / Vulkan physical verification**: tracked separately per backend (hardware-gated).

## Relevant Mathematical Primitives

| Symbol | Category | `.math` Signature | Enum | Adapter | AD | Status |
|---|---|---|---|---|---|---|
| `candle_core::Tensor::zeros` | creation | `zeros(shape; dtype)` | `TtTensorZeros` | direct | no | `planned` |
| `candle_core::Tensor::ones` | creation | `ones(shape; dtype)` | `TtTensorOnes` | direct | no | `planned` |
| `candle_core::Tensor::full` | creation | `fill(shape, value)` | `TtTensorFull` | direct | no | `planned` |
| `candle_core::Tensor::eye` | creation | `eye(n)` | `TtMatrixIdentity` | direct | no | `planned` |
| `candle_core::Tensor::arange` | creation | `arange(start, end)` | `TtTensorArange` | direct | no | `planned` |
| `candle_core::Tensor::arange_step` | creation | `arange(start, end; step)` | `TtTensorArange` | direct | no | `planned` |
| `candle_core::Tensor::rand` | creation | `rand_uniform(shape; lo, hi)` | `TtRandomUniform` | direct | no | `planned` |
| `candle_core::Tensor::randn` | creation | `rand_normal(shape; mean, std)` | `TtRandomNormal` | direct | no | `planned` |
| `candle_core::Tensor::from_vec` | creation | `literal/input tensor` | `N/A` | direct | no | `planned` |
| `candle_core::Tensor::reshape` | shape | `reshape(x, shape)` | `TtTensorReshape` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::transpose` | shape | `transpose(x; dim0, dim1)` | `TtTensorTranspose` | direct | yes | `planned` |
| `candle_core::Tensor::t` | shape | `xᵀ` | `TtTensorTranspose` | direct | yes | `planned` |
| `candle_core::Tensor::permute` | shape | `permute(x, dims)` | `TtTensorPermute` | direct | yes | `planned` |
| `candle_core::Tensor::squeeze` | shape | `squeeze(x; dim)` | `TtTensorSqueeze` | direct | yes | `planned` |
| `candle_core::Tensor::unsqueeze` | shape | `unsqueeze(x; dim)` | `TtTensorUnsqueeze` | direct | yes | `planned` |
| `candle_core::Tensor::flatten` | shape | `flatten(x; start, end)` | `TtTensorFlatten` | direct | yes | `planned` |
| `candle_core::Tensor::broadcast_as` | shape | `broadcast(x, shape)` | `TtTensorBroadcast` | direct | yes | `planned` |
| `candle_core::Tensor::expand` | shape | `expand(x, shape)` | `TtTensorBroadcast` | direct | yes | `planned` |
| `candle_core::Tensor::cat` | shape | `concat(xs; dim)` | `TtTensorConcat` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::stack` | shape | `stack(xs; dim)` | `TtTensorStack` | direct | yes | `planned` |
| `candle_core::Tensor::narrow` | indexing | `slice(x; dim, start, len)` | `TtTensorSlice` | direct | yes | `planned` |
| `candle_core::Tensor::chunk` | indexing | `chunk(x; chunks, dim)` | `TtTensorSplit` | direct | yes | `planned` |
| `candle_core::Tensor::repeat` | shape | `repeat(x, repeats)` | `TtTensorRepeat` | direct | yes | `planned` |
| `candle_core::Tensor::pad_with_zeros` | shape | `pad(x; dim, left, right)` | `TtTensorPad` | direct | yes | `planned` |
| `candle_core::Tensor::pad_with_same` | shape | `pad_edge(x; dim, left, right)` | `TtTensorPad` | direct | yes | `planned` |
| `candle_core::Tensor::flip` | shape | `flip(x, dims)` | `TtTensorFlip` | direct | yes | `planned` |
| `candle_core::Tensor::roll` | shape | `roll(x; shift, dim)` | `TtTensorRoll` | direct | yes | `planned` |
| `candle_core::Tensor::tril2` | shape | `tril(x; k)` | `TtMatrixTril` | direct | no | `planned` |
| `candle_core::Tensor::triu2` | shape | `triu(x; k)` | `TtMatrixTriu` | direct | no | `planned` |
| `candle_core::Tensor::to_dtype` | dtype | `cast(x; dtype)` | `TtTensorCast` | direct | yes | `planned` |
| `candle_core::Tensor::index_select` | indexing | `index_select(x, idx; dim)` | `TtTensorIndexSelect` | direct | yes | `planned` |
| `candle_core::Tensor::gather` | indexing | `gather(x, idx; dim)` | `TtTensorGather` | direct | yes | `planned` |
| `candle_core::Tensor::scatter` | indexing | `scatter(x, idx, src; dim)` | `TtTensorScatter` | direct | no | `planned` |
| `candle_core::Tensor::scatter_add` | indexing | `scatter_add(x, idx, src; dim)` | `TtTensorScatterAdd` | direct | no | `planned` |
| `candle_core::Tensor::index_add` | indexing | `index_add(x, idx, src; dim)` | `TtTensorIndexAdd` | direct | no | `planned` |
| `candle_core::Tensor::where_cond` | indexing | `where(cond, a, b)` | `TtTensorWhere` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::meshgrid` | creation | `meshgrid(xs)` | `TtTensorMeshgrid` | direct | no | `planned` |
| `candle_core::Tensor::unfold` | shape | `unfold(x; dim, size, step)` | `TtTensorUnfold` | direct | no | `planned` |
| `candle_core::sort::sort_last_dim` | indexing | `sort(x; asc)` | `TtTensorSort` | direct | no | `planned` |
| `candle_core::sort::arg_sort_last_dim` | indexing | `argsort(x; asc)` | `TtTensorArgSort` | direct | no | `planned` |
| `candle_core::Tensor::broadcast_add` | arithmetic | `a + b` | `TtAdd` | direct | yes | `planned` |
| `candle_core::Tensor::broadcast_sub` | arithmetic | `a - b` | `TtSubtract` | direct | yes | `planned` |
| `candle_core::Tensor::broadcast_mul` | arithmetic | `a ⊙ b` | `TtMultiply` | direct | yes | `planned` |
| `candle_core::Tensor::broadcast_div` | arithmetic | `a / b` | `TtDivide` | direct | yes | `planned` |
| `candle_core::Tensor::broadcast_pow` | arithmetic | `a ^ b` | `TtPower` | direct | yes | `planned` |
| `candle_core::Tensor::powf` | arithmetic | `x ^ p` | `TtPower` | direct | yes | `planned` |
| `candle_core::Tensor::affine` | arithmetic | `a*x + b` | `TtAffine` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::neg` | arithmetic | `-x` | `TtNegate` | direct | yes | `planned` |
| `candle_core::Tensor::abs` | arithmetic | `|x|` | `TtAbs` | direct | yes | `planned` |
| `candle_core::Tensor::sqr` | arithmetic | `x²` | `TtSquare` | direct | yes | `planned` |
| `candle_core::Tensor::sqrt` | arithmetic | `√x` | `TtSqrt` | direct | yes | `planned` |
| `candle_core::Tensor::recip` | arithmetic | `1/x` | `TtReciprocal` | direct | yes | `planned` |
| `candle_core::Tensor::exp` | arithmetic | `exp(x)` | `TtExp` | direct | yes | `planned` |
| `candle_core::Tensor::log` | arithmetic | `ln(x)` | `TtLog` | direct | yes | `planned` |
| `candle_core::Tensor::sin` | arithmetic | `sin(x)` | `TtSin` | direct | yes | `planned` |
| `candle_core::Tensor::cos` | arithmetic | `cos(x)` | `TtCos` | direct | yes | `planned` |
| `candle_core::Tensor::tanh` | arithmetic | `tanh(x)` | `TtTanh` | direct | yes | `planned` |
| `candle_core::Tensor::erf` | arithmetic | `erf(x)` | `TtErf` | direct | yes | `planned` |
| `candle_core::Tensor::ceil` | arithmetic | `ceil(x)` | `TtCeil` | direct | no | `planned` |
| `candle_core::Tensor::floor` | arithmetic | `floor(x)` | `TtFloor` | direct | no | `planned` |
| `candle_core::Tensor::round` | arithmetic | `round(x)` | `TtRound` | direct | no | `planned` |
| `candle_core::Tensor::sign` | arithmetic | `sign(x)` | `TtSign` | direct | no | `planned` |
| `candle_core::Tensor::clamp` | arithmetic | `clamp(x; min, max)` | `TtClamp` | direct | yes | `planned` |
| `candle_core::Tensor::broadcast_maximum` | arithmetic | `max(a, b)` | `TtMaximum` | direct | yes | `planned` |
| `candle_core::Tensor::broadcast_minimum` | arithmetic | `min(a, b)` | `TtMinimum` | direct | yes | `planned` |
| `candle_core::Tensor::broadcast_eq` | comparison | `a = b` | `TtEqual` | direct | no | `planned` |
| `candle_core::Tensor::broadcast_ne` | comparison | `a ≠ b` | `TtNotEqual` | direct | no | `planned` |
| `candle_core::Tensor::broadcast_lt` | comparison | `a < b` | `TtLess` | direct | no | `planned` |
| `candle_core::Tensor::broadcast_le` | comparison | `a ≤ b` | `TtLessEqual` | direct | no | `planned` |
| `candle_core::Tensor::broadcast_gt` | comparison | `a > b` | `TtGreater` | direct | no | `planned` |
| `candle_core::Tensor::broadcast_ge` | comparison | `a ≥ b` | `TtGreaterEqual` | direct | no | `planned` |
| `candle_core::Tensor::sum` | reduction | `sum(x; dim)` | `TtTensorSum` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::sum_keepdim` | reduction | `sum(x; dim, keepdim=true)` | `TtTensorSum` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::sum_all` | reduction | `sum(x)` | `TtTensorSum` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::mean` | reduction | `mean(x; dim)` | `TtTensorMean` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::mean_keepdim` | reduction | `mean(x; dim, keepdim=true)` | `TtTensorMean` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::mean_all` | reduction | `mean(x)` | `TtTensorMean` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::var` | reduction | `var(x; dim)` | `TtTensorVar` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::var_keepdim` | reduction | `var(x; dim, keepdim=true)` | `TtTensorVar` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::max` | reduction | `max(x; dim)` | `TtTensorMax` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::max_keepdim` | reduction | `max(x; dim, keepdim=true)` | `TtTensorMax` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::max_all` | reduction | `max(x)` | `TtTensorMax` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::min` | reduction | `min(x; dim)` | `TtTensorMin` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::min_keepdim` | reduction | `min(x; dim, keepdim=true)` | `TtTensorMin` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::min_all` | reduction | `min(x)` | `TtTensorMin` | direct | yes | `verified_cpu` |
| `candle_core::Tensor::argmax` | reduction | `argmax(x; dim)` | `TtTensorArgMax` | direct | no | `verified_cpu` |
| `candle_core::Tensor::argmax_keepdim` | reduction | `argmax(x; dim, keepdim=true)` | `TtTensorArgMax` | direct | no | `verified_cpu` |
| `candle_core::Tensor::argmin` | reduction | `argmin(x; dim)` | `TtTensorArgMin` | direct | no | `verified_cpu` |
| `candle_core::Tensor::argmin_keepdim` | reduction | `argmin(x; dim, keepdim=true)` | `TtTensorArgMin` | direct | no | `verified_cpu` |
| `candle_core::Tensor::cumsum` | reduction | `cumsum(x; dim)` | `TtTensorCumSum` | direct | no | `verified_cpu` |
| `candle_core::Tensor::log_sum_exp` | reduction | `logsumexp(x; dim)` | `TtLogSumExp` | direct | yes | `planned` |
| `candle_core::Tensor::matmul` | linalg | `A B` | `TtMatrixMultiply` | direct | yes | `planned` |
| `candle_core::Tensor::broadcast_matmul` | linalg | `A B` | `TtMatrixMultiply` | direct | yes | `planned` |
| `candle_core::Tensor::mv` | linalg | `A v` | `TtMatrixMultiply` | composition | yes | `planned` |
| `candle_core::Tensor::dot` | linalg | `u ⋅ v` | `TtDotProduct` | composition | yes | `planned` |
| `candle_core::Tensor::norm` | linalg | `‖x‖` | `TtNorm` | composition | yes | `verified_cpu` |
| `candle_core::Tensor::relu` | activation | `ReLU(x)` | `TtRelu` | direct | yes | `planned` |
| `candle_core::Tensor::gelu` | activation | `GeLU(x)` | `TtGelu` | direct | yes | `planned` |
| `candle_core::Tensor::gelu_erf` | activation | `GeLU(x)` | `TtGelu` | direct | yes | `planned` |
| `candle_core::Tensor::silu` | activation | `SiLU(x)` | `TtSilu` | direct | yes | `planned` |
| `candle_core::Tensor::elu` | activation | `ELU(x; alpha)` | `TtElu` | direct | yes | `planned` |
| `candle_nn::ops::sigmoid` | activation | `sigmoid(x)` | `TtSigmoid` | direct | yes | `planned` |
| `candle_nn::ops::hard_sigmoid` | activation | `hard_sigmoid(x)` | `TtHardSigmoid` | direct | yes | `planned` |
| `candle_nn::ops::leaky_relu` | activation | `leaky_relu(x; slope)` | `TtLeakyRelu` | direct | yes | `planned` |
| `candle_nn::ops::selu` | activation | `selu(x)` | `TtSelu` | direct | yes | `planned` |
| `candle_nn::ops::mish` | activation | `mish(x)` | `TtMish` | direct | yes | `planned` |
| `candle_nn::ops::swiglu` | activation | `swiglu(x)` | `TtSwiglu` | direct | yes | `planned` |
| `candle_nn::ops::softmax` | activation | `softmax(x; dim)` | `TtSoftmax` | direct | yes | `planned` |
| `candle_nn::ops::log_softmax` | activation | `log_softmax(x; dim)` | `TtLogSoftmax` | direct | yes | `planned` |
| `candle_nn::activation::prelu` | activation | `prelu(x, w)` | `TtPrelu` | direct | yes | `planned` |
| `candle_nn::ops::dropout` | regularization | `dropout(x; p)` | `TtDropout` | direct | yes | `verified_cpu` |
| `candle_nn::linear::linear` | layer | `linear(x, W, b)` | `TtLinear` | direct | yes | `planned` |
| `candle_nn::layer_norm::layer_norm` | normalization | `LN(x; gamma, beta, eps)` | `TtLayerNorm` | direct | yes | `verified_cpu` |
| `candle_nn::layer_norm::rms_norm` | normalization | `RMSNorm(x; gamma, eps)` | `TtRmsNorm` | direct | yes | `planned` |
| `candle_nn::batch_norm::BatchNorm` | normalization | `BN(x; gamma, beta, mean, var)` | `TtBatchNorm` | direct | yes | `planned` |
| `candle_nn::group_norm::group_norm` | normalization | `GN(x; groups, gamma, beta, eps)` | `TtGroupNorm` | direct | yes | `planned` |
| `candle_nn::embedding::embedding` | layer | `E[idx]` | `TtEmbedding` | direct | yes | `verified_cpu` |
| `candle_nn::encoding::one_hot` | encoding | `one_hot(idx; depth)` | `TtOneHot` | direct | no | `planned` |
| `candle_nn::sampling::gumbel_softmax` | sampling | `gumbel_softmax(logits; tau)` | `TtGumbelSoftmax` | direct | yes | `planned` |
| `candle_core::conv::conv1d` | conv | `conv1d(x, k; stride, pad, dilation, groups)` | `TtConv1D` | direct | yes | `planned` |
| `candle_core::conv::conv_transpose1d` | conv | `conv_transpose1d(x, k)` | `TtConvTranspose1D` | direct | yes | `planned` |
| `candle_core::conv::conv2d` | conv | `conv2d(x, k; stride, pad, dilation, groups)` | `TtConv2D` | direct | yes | `planned` |
| `candle_core::conv::conv_transpose2d` | conv | `conv_transpose2d(x, k)` | `TtConvTranspose2D` | direct | yes | `planned` |
| `candle_core::Tensor::avg_pool2d` | pooling | `avg_pool2d(x; kernel, stride)` | `TtAvgPool2D` | direct | yes | `planned` |
| `candle_core::Tensor::max_pool2d` | pooling | `max_pool2d(x; kernel, stride)` | `TtMaxPool2D` | direct | yes | `planned` |
| `candle_core::Tensor::upsample_nearest1d` | upsample | `upsample_nearest1d(x; size)` | `TtUpsample` | direct | yes | `planned` |
| `candle_core::Tensor::upsample_nearest2d` | upsample | `upsample_nearest2d(x; h, w)` | `TtUpsample` | direct | yes | `planned` |
| `candle_core::Tensor::upsample_bilinear2d` | upsample | `upsample_bilinear2d(x; h, w)` | `TtUpsample` | direct | yes | `planned` |
| `candle_nn::rotary_emb::rope` | attention | `rope(x, cos, sin)` | `TtRotaryEmbedding` | direct | yes | `planned` |
| `candle_nn::rotary_emb::rope_i` | attention | `rope_i(x, cos, sin)` | `TtRotaryEmbedding` | direct | yes | `planned` |
| `candle_nn::rotary_emb::rope_thd` | attention | `rope_thd(x, cos, sin)` | `TtRotaryEmbedding` | direct | yes | `planned` |
| `candle_nn::rnn::lstm` | rnn | `lstm(x, state)` | `TtLstm` | direct | yes | `planned` |
| `candle_nn::rnn::gru` | rnn | `gru(x, h)` | `TtGru` | direct | yes | `planned` |
| `candle_core::Tensor::backward` | autograd | `grad(loss, params)` | `N/A` | direct | yes | `planned` |
| `candle_nn::loss::nll` | loss | `nll(log_probs, target)` | `TtNllLoss` | direct | yes | `planned` |
| `candle_nn::loss::cross_entropy` | loss | `cross_entropy(logits, target)` | `TtCrossEntropy` | direct | yes | `planned` |
| `candle_nn::loss::mse` | loss | `mean((pred - target)²)` | `TtMseLoss` | direct | yes | `planned` |
| `candle_nn::loss::binary_cross_entropy_with_logit` | loss | `bce_with_logits(logits, target)` | `TtBceWithLogits` | direct | yes | `planned` |
| `candle_nn::loss::huber` | loss | `huber(pred, target; delta)` | `TtHuberLoss` | direct | yes | `planned` |
| `candle_nn::optim::SGD` | optimizer | `SGD(lr, momentum)` | `N/A` | composition | yes | `planned` |
| `candle_nn::optim::AdamW` | optimizer | `AdamW(lr, beta1, beta2, eps, wd)` | `N/A` | direct | yes | `planned` |
| `candle_nn::attention::cpu_flash::flash_attn` | fork_op | `N/A (inference-only)` | `N/A` | excluded_inference | inference_only | `planned` |
| `candle_nn::fused::causal_conv1d` | fork_op | `N/A (inference-only)` | `N/A` | excluded_inference | inference_only | `planned` |
| `candle_nn::fused::silu_mul` | fork_op | `silu(a) ⊙ b` | `N/A` | composition | inference_only | `planned` |
| `candle_nn::fused::qk_norm_rope` | fork_op | `N/A (inference-only)` | `N/A` | excluded_inference | inference_only | `planned` |
| `candle_nn::fused::topk_softmax` | fork_op | `N/A (inference-only)` | `N/A` | excluded_inference | inference_only | `planned` |
| `candle_nn::gated_delta_net::gated_delta_net` | fork_op | `N/A (inference-only)` | `N/A` | excluded_inference | inference_only | `planned` |
| `candle_nn::hyper_connection::hc_mix` | fork_op | `N/A (inference-only)` | `N/A` | excluded_inference | inference_only | `planned` |
| `candle_nn::moe::moe_gemm` | fork_op | `N/A (inference-only)` | `N/A` | excluded_inference | inference_only | `planned` |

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
- **CPU coverage**: `27/149` primitives `verified_cpu`, `122/149` `planned` (GPU backends CUDA/Metal/Vulkan `blocked` on CPU-only host).
