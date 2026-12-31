# Execution Providers (`moqui-math`)

Every engine is a `MathProvider` of `crates/math-engines`: `compile(&MathIr, &PlanRequest)` reads the model's DAG
and builds the problem the engine solves; `execute` runs it on the caller's inputs. The method of a model picks
the engine through `<method-engine>` in `MoquiConf.xml` (point C of `Correzioni M3-M8.md`); an engine that is not
registered is an error that names it and the alternatives. Each engine is also its own method (`solved by Clarabel`).
An engine reads its settings (`ParameterDef`s of class `PcEngine…`) from the model when the model gives them
(`with`, Language.md 8.6), otherwise from the seed's defaults.

`compile` refuses a model that contains an operation the engine does not run: the error (`E013`, Language.md 10)
names the operation and its record. Before `compile`, every run checks the structure of the model's records
(`E010`–`E018`, `crates/math-engines/src/check.rs`). The operations of each engine are listed below on its `Operations:` line, and
`tests/providers_doc.rs` checks that they are exactly the engine's `capabilities()`.

All server-process engines have zero C/C++ build dependencies (`cargo tree -e build -i cc` empty).

Each in-process engine is a Cargo feature of `crates/math-engines` (`faer`, `clarabel`, `argmin`, `pumpkin`,
`diffsol`), forwarded by the component's crate, all on by default; Reference is always built. A server built
without one has no provider for it: its methods fail with "not available", and `get#ProviderStatus` does not list
it. The worker builds `math-engines` without them (it uses the reference executor only).
A feature of the same kind, `probability`, holds the distributions and the random numbers that the engines share
(Language.md 8.4): without it those operations are `E013`. Its crates, `statrs` (MIT; the incomplete gamma function and
the first approximation of the normal quantile), `rand_distr` and `rand_chacha` (MIT or Apache-2.0), are Rust only and were in the
server already. `statrs` is not used for the incomplete beta function: it stops after 140 terms without saying so, and has
no digits left in the far tail of a Student with many degrees of freedom (`src/probability.rs`). The records become what an
engine is given in one place, `src/binding.rs` (the `PlanRequest`, the check of the model's settings): the engines
see the IR and that request, never the entities nor the conf.

## Complex numbers

`MmsmReference` and `MmsmFaer` run the operations that take complex numbers (Language.md 8.4, "Complex numbers";
`crates/math-ir/src/complex.rs` is the list, for the translator too). The element is `Complex64` of `num-complex` 0.4 (MIT or
Apache-2.0, Rust only, the type RustFFT computes with); its quotient, root, logarithm and hyperbolic tangent are written in
`src/complex.rs`, so that a modulus near the ends of the range of `f64` does not overflow on the way. What reads or gives a complex value is
computed in the complex algebra, the rest of the model in the real one with all its operations.

Any other engine, those of the worker too, refuses a model that holds a complex value (`E013`) before it computes: the
trait's `complex()` is false unless the engine says otherwise.

## Signals

The feature `signal`, on by default, holds the operations on sampled signals (Language.md 8.4, "Signals";
`crates/math-engines/src/signal.rs`). The transforms are RustFFT's 6.4 (MIT or Apache-2.0, Rust only, in the server already): N log N
for every length, also a prime one. An `rfft` is the complex transform without the conjugates: the crate `realfft` would save half of
the time and was left out. A convolution is the sum as written, N M products, never replaced by a transform in silence.

## Functions and their derivatives

`TtFunctionValue` and `TtDerivative` (Language.md 8.11) are the model's, not an engine's: the evaluator that every
engine shares (`eval.rs`) reads the rule of the function through with its arguments, and derives it by automatic
differentiation: dual numbers for the first order, hyper-dual ones for the second, and above them jets (`jet.rs`),
Taylor polynomials cut at the order asked of each variable. The values are exact to the rounding of `f64`: no
difference step, no symbolic result.

- **Where a function has no derivative**, the value is: 0 for `|x|` at 0, for `floor`, `ceil`, `trunc`, `round`, `sign`
  everywhere; the derivative of the element chosen for `max`, `min`, `maximum`, `minimum`, the first one written when
  several are equal (`max(0, x)` at 0 gives 0). `√x` at 0 gives an infinite or undefined value, as the limit does.
- **Orders.** An engine that takes derivatives by itself adds its own: the gradient of argmin, the Gauss–Newton Jacobian
  and the Jacobian of diffsol's implicit methods are of order 1, argmin's Hessian (Newton, trust region) is of order 2.
  The sum is at most 170 (`E013`).
- **What an order costs.** `∂^{m+n}g/∂xᵐ∂yⁿ` carries (m + 1)(n + 1) coefficients through the rule: `d⁸f/dx⁸` nine. Each
  function that is the derivative of another doubles them instead: eight functions, each the derivative of the one
  before, carry 256. Above the setting
  `derivative-coefficients`, 4096, it is `E013`, before anything is computed.
- **Rounding.** The relative error grows with the order where the terms of a derivative cancel, as for any computation
  in `f64`.
- **Linear, quadratic and conic forms** (Clarabel, HiGHS, SCIP, Pumpkin): the rule of a function is read with the
  unknowns in its arguments; a derivative is a number of the data, and `E013` at a point that holds an unknown.
- `MmsmLibTorch` computes the value of a function with its own walk of the rule, and refuses a derivative (`E013`).

**With respect to an array** (`gradient.rs`, M8). The same numbers, along the directions of the array, and a tape for what is
cheaper from the end:

| Operation | How | Walks of the rule |
| --- | --- | --- |
| `TtJvp` | dual numbers along v | 1 |
| `TtJacobian` | dual numbers along each element of x | n |
| `TtGradient`, `TtVjp` | backward: each operation and its slopes kept on a tape, which is then read from its end | 1 |
| `TtHessian` | backward, on a tape of dual numbers along each element of x | n |

- A rule that integrates or derives inside, and a derivative inside a problem of argmin or diffsol, is derived forward
  instead: n walks for a gradient, n(n + 1)/2 for a Hessian. The value is the same but for the rounding.
- The tape takes 24 bytes per operation that depends on x (40 for a Hessian), within `max-tensor-bytes`; beyond it the run is
  `E013`, and `jacobian`, which keeps nothing, gives the same numbers.
- Measured (`the_cost_of_forward_and_backward`, a function Σ (xᵢ² + sin(xᵢ xₙ₊₁₋ᵢ)), milliseconds of the whole run):

  | n | f | gradient backward | forward | Hessian |
  | --- | --- | --- | --- | --- |
  | 10 | 0.11 | 0.10 | 0.18 | 0.20 |
  | 100 | 0.14 | 0.13 | 2.0 | 2.9 |
  | 300 | 0.21 | 0.21 | 12 | 21 |
  | 3000 | 1.1 | 1.2 | 999 | not measured |

- No rule is rewritten in symbols: nothing here needs it, and no symbolic result is promised.

**The derivatives that the engines take by themselves**, all exact:

| Engine | Derivative | Numbers |
| --- | --- | --- |
| argmin: L-BFGS, BFGS, gradient descent, conjugate gradient | the gradient of the objective | `Dual`, one walk per unknown |
| argmin: Newton, trust region | the Hessian | `HyperDual`, one walk per pair |
| argmin: Gauss–Newton | the Jacobian of the residuals | `Dual`, one walk per unknown |
| diffsol: implicit methods | J v of the right side | `Dual`, one walk per product |
| diffsol: sensitivities | ∂f/∂k, and the second derivatives their own Jacobian needs | `Dual`, `HyperDual` |
| the integral of a function | the derivatives through it, with their error | those of the walk |

argmin could read its gradient backward; it keeps its walks, so that no result known until now changes in its last digits.

Tests: `tests/derivatives.rs` and `tests/array_derivatives.rs` (closed forms, identities), `test/MathOracles.spec.js` and
`test/MathDerivatives.spec.js` through `run#MathModel`.

`TtIntegral` (Language.md 8.12) is the model's too: adaptive Gauss–Kronrod quadrature with 7 and 15 points, in Rust
(`quadrature.rs`), the rule and the error estimate of QUADPACK's `qk15`; diffsol integrates with the states an integral
over `t`. Its error is estimated on the value and on each derivative taken through it.

- **Tolerance.** At most `max(tolAbs, tol · |I|)`, from the seed `tol` 1e-10, `tolAbs` 0, `subdivisions` 200. A value that does
  not reach it is `E025`, never a result. What a rule of points cannot see stays unseen: a peak much narrower than the
  interval and away from its points; cut the integral there.
- **Where it needs many intervals**: a singularity at a limit (`√x`, `log x` converge by halving), a corner inside (better as
  two integrals, cut there). An integrand infinite at the upper limit loses digits that `f64` does not hold near it: write it
  with the variable from that end.
- **Sums over whole numbers** (`TtRangeSum`, `TtRangeProd`, Language.md 8.13) are the model's too: the term is computed once for
  each number, so a sum of N terms costs N times its term. `det` is an elimination with partial pivoting, without divisions in
  the last 3 × 3 block and where no pivot is left, so that its derivative is right for a singular matrix too; with n rows it
  costs n³/3 products, n⁴ for what is left without a pivot.
- **An unknown** inside an integral is for argmin and diffsol alone; for the other engines an integral is a number of the data
  (`E013`). `MmsmLibTorch` does not run it.

Tests: `quadrature.rs` (the degrees of the two rules, peaks, singularities), `tests/integrals.rs` (closed forms).

## Pure-Rust In-Process Providers (`crates/math-engines`)

### `MmsmReference`

The reference executor: the DAG in topological order on `f64` (`eval.rs`). The composite operations are expanded
by their recipes in `decomp.rs` (LayerNorm, RMSNorm, SDPA, `standard_mha`, `sinusoidal`, `rotate_half`, as the
groovy-math decompositions). `TtTensorGelu` reads `GeluApproximate` (0, the default: exact `x Φ(x)`; 1: tanh).
`LN(x; elementwiseAffine = 0)` has neither gain nor bias: giving one with it is refused.
SDPA multiplies `Q Kᵀ` by its `scale` (`AttentionScale`), 1/√d_k when it is left out. It takes Q, K and V of one rank, at least 2: the leading axes (batch, heads) are a batch of attentions, with a
mask of rank 2 for each or one mask each. `TtTensorReshape` takes the shape of its result record,
`TtTensorPermute` its `PermuteAxis` parameters (0-based, by `operandIndex`), `TtTensorSplit` the cuts of its
`TensorSlice` (Language.md 8.4); they move elements of any kind, an expression of the unknowns too.
Tests: `tests/reference.rs`, `tests/recipes.rs` (parity 1e-6 with the groovy-math fixtures in
`test/fixtures/groovy-math`: PE at timescale 10000 and 100, RoPE at θ 10000 and 500, the Pre-LN block with MHA
against its float64 golden; the other operations of the decoders with settings far from their defaults, within 1e-5 of
PyTorch's float32). A test checks that every parameter of the seed is read by the engines that run its operation.

**Trees, forests, k-means** (`learn.rs`, cargo feature `learn`, Language.md 8.4). smartcore 0.9.1 (Apache-2.0) divides the nodes,
linfa 0.9 (MIT or Apache-2.0) moves the centres; both are Rust only. Compared with scikit-learn 1.10.0 (`tests/trees.rs`,
`test/fixtures/trees`):

- A tree is node by node that of scikit-learn, thresholds and probabilities included, where each node has one best division. On a tie the two
  may take different ones: on 300 rows, without a limit of depth, all the nodes that differed were ties.
- smartcore keeps its nodes private, so they are read from what it serializes: its version is pinned. It counts the root as a level of
  `max_depth`, `depth` does not. Its probabilities have 32 bits: those of one tree are counted again in 64, those of a forest
  keep about 7 digits.
- linfa counts the old centre among the rows of its cluster, and goes to the same end as Lloyd in other steps; the means of the clusters are taken
  at the end. The centres are those of scikit-learn within 1e-12.

**Filters** (`filters.rs`, cargo feature `signal`, Language.md 8.4). numeris 0.7 (MIT, Rust only) designs the lowpass and the highpass of
Butterworth and of Chebyshev in sections of order 2. Written here, because the crate does not have them or has them for a compiled order only:
the band filters, made from its lowpass by the substitution of z that moves a frequency into two; the finite sums by a window; the response; the
filter there and back. Compared with scipy 1.18.1 (`tests/filters.rs`, `test/fixtures/filters`, 60 filters by sections and 33 finite sums):
response and signals within 1e-9, finite sums within 1e-12; 1e-6 where the filter ends at 1/4000 of the rate.

- The sections are those of the crate, in its order and with its gains: the numbers of a row are not those of scipy's `sos`, the filter is.
- `filtfilt` starts from the state the filter would have if the signal had always been its first value, as scipy.

**Hypothesis tests** (`hypothesis.rs`, cargo feature `hypothesis`, Language.md 8.4). anofox-statistics 0.10 (MIT, Rust only), which is
checked against R, computes the statistics and the p-values. Compared with scipy 1.18.1 (`tests/hypothesis.rs`,
`test/fixtures/hypothesis`): within 1e-9 of the value, also of a p-value of 1e-68; 1e-6 for `shapiro` and `tukey`.

- Two places where the crate is not right are set right before it: the correction of Yates of a 2 × 2 table with counts nearer than half a
  count to the expected ones goes past 0 there, where R and scipy stop; a sample with a width below 1e-10 is a constant for its tests of
  normality, so they are given the sample between 0 and 1.
- What it is given is checked here first, so that a wrong sample is `E014` with its reason.
- It brings statrs 0.18 and nalgebra 0.33 beside the statrs 0.19 of the distributions: two versions in the server.

Operations:
`TtButterworth`, `TtChebyshev1`, `TtFirDesign`, `TtFilterOnce`, `TtFilterBothWays`, `TtFilterResponse`,
`TtTTest`, `TtAnova`, `TtLevene`, `TtKruskalWallis`, `TtMannWhitney`, `TtWilcoxon`, `TtKolmogorovSmirnov`, `TtChiSquareTest`, `TtFisherExact`,
`TtShapiroWilk`, `TtJarqueBera`, `TtNormalTest`, `TtCorrelationTest`, `TtTukey`, `TtTukeyInterval`, `TtTwoWayAnova`, `TtPValueAdjust`,
`TtDecisionTree`, `TtRandomForest`, `TtGradientBoosting`, `TtTreePredict`, `TtTreeProbability`, `TtTreeImportance`, `TtKMeans`,
`TtLossMse`, `TtLossL1`, `TtLossBceWithLogits`, `TtLossCrossEntropy`, `TtDropout`, 
`TtTensorReal`, `TtTensorImag`, `TtTensorArg`, `TtTensorConj`, `TtMatrixAdjoint`,
`TtFourier`, `TtInverseFourier`, `TtRealFourier`, `TtInverseRealFourier`, `TtFrequencies`, `TtTaper`, `TtPowerSpectrum`, `TtConvolution`, `TtAutocorrelation`,
`TtWeightedMean`, `TtWeightedVar`, `TtTensorQuantile`, `TtTensorMoment`, `TtCovariance`, `TtCorrelation`, `TtHistogram`, `TtTensorWindows`,
`TtProbabilityDensity`, `TtCumulativeProbability`, `TtInverseProbability`, `TtRandom`,
`TtTensorAdd`, `TtTensorSub`, `TtTensorMul`, `TtTensorDiv`, `TtTensorNeg`, `TtTensorPow`,
`TtTensorSqrt`, `TtTensorExp`, `TtTensorLog`, `TtTensorCos`, `TtTensorSin`, `TtTensorTanh`, `TtTensorAbs`, `TtTensorConcat`, `TtTensorTan`, `TtTensorSinh`, `TtTensorCosh`, `TtTensorAcos`, `TtTensorAsin`, `TtTensorAtan`, `TtTensorAcosh`, `TtTensorAsinh`, `TtTensorAtanh`, `TtTensorErf`, `TtTensorExpm1`, `TtTensorLog1p`, `TtTensorLog2`, `TtTensorLog10`, `TtTensorCeil`, `TtTensorFloor`, `TtTensorTrunc`, `TtTensorRound`, `TtTensorSign`, `TtTensorReciprocal`, `TtTensorRsqrt`, `TtTensorClamp`, `TtTensorHardTanh`, `TtTensorElu`, `TtTensorLeakyReLu`, `TtTensorAtan2`, `TtTensorFmod`, `TtTensorRemainder`, `TtTensorMaximum`, `TtTensorMinimum`, `TtTensorEq`, `TtTensorNe`, `TtTensorLt`, `TtTensorLe`, `TtTensorGt`, `TtTensorGe`, `TtTensorLogicalAnd`, `TtTensorLogicalOr`, `TtTensorLogicalNot`, `TtTensorLogicalXor`, `TtTensorBitwiseAnd`, `TtTensorBitwiseOr`, `TtTensorBitwiseXor`, `TtTensorBitwiseNot`, `TtTensorWhere`, `TtTensorIsNan`, `TtTensorIsInf`, `TtTensorIndicator`, `TtTensorMean`, `TtTensorProd`, `TtTensorVar`, `TtTensorArgMax`, `TtTensorArgMin`, `TtTensorAny`, `TtTensorCumSum`, `TtTensorSqueeze`, `TtTensorUnsqueeze`, `TtTensorExpand`, `TtTensorRepeat`, `TtTensorFlip`, `TtTensorPad`, `TtTensorReflectionPad`, `TtTensorReplicationPad`, `TtTensorCircularPad`, `TtTensorGather`, `TtTensorIndexSelect`, `TtTensorScatter`, `TtTensorScatterAdd`, `TtTensorScatterReduce`, `TtTensorIndexAdd`, `TtTensorIndexCopy`, `TtTensorIndexFill`, `TtTensorIndexPut`, `TtTensorSelectScatter`, `TtTensorSliceScatter`, `TtTensorDiagonalScatter`, `TtTensorNonzero`, `TtConv1d`, `TtConv2d`, `TtConv3d`, `TtConvTranspose1d`, `TtConvTranspose2d`, `TtConvTranspose3d`, `TtLstm`, `TtGru`, `TtGumbelSoftmax`, `TtGatedDeltaNet`, `TtMaxPool1d`, `TtMaxPool2d`, `TtMaxPool3d`, `TtAvgPool1d`, `TtAvgPool2d`, `TtAvgPool3d`, `TtAdaptiveAvgPool1d`, `TtAdaptiveAvgPool2d`, `TtAdaptiveAvgPool3d`, `TtAdaptiveMaxPool1d`, `TtAdaptiveMaxPool2d`, `TtAdaptiveMaxPool3d`, `TtBatchNorm`, `TtGroupNorm`, `TtInstanceNorm`, `TtUpsample`, `TtGridSample`, `TtUnfold`, `TtFold`, `TtEmbeddingBag`, `TtCdist`, `TtPdist`, `TtSampledValue`, `TtSampledIntegral`, `TtSampledDerivative`, `TtSampledSmooth`, `TtTensorSort`, `TtTensorTopK`, `TtTensorLogSoftmax`,
`TtTensorReLu`, `TtTensorGelu`, `TtTensorSilu`, `TtTensorSigmoid`, `TtTensorSoftmax`, `TtMatrixProduct`, `TtRelationProduct`, `TtRelationClosure`, `TtRelationReflexiveClosure`,
`TtVectorDot`, `TtTensorElement`, `TtTensorMax`, `TtTensorMin`, `TtMatrixTranspose`, `TtTensorSum`, `TtTensorOuter`,
`TtAffine`, `TtNorm`, `TtDiagExtract`, `TtMatrixUpperTriang`, `TtMatrixBandExtract`, `TtBlockMatrixExtr`,
`TtLinearMap`, `TtHomogeneousMap`,
`TtLayerNorm`, `TtRMSNorm`, `TtScaledDotProductAttention`, `TtMultiHeadAttention`, `TtPositionalEncoding`,
`TtRotaryEmbedding`, `TtTensorReshape`, `TtTensorPermute`, `TtTupleSelect`, `TtTupleSum`, `TtFunctionValue`, `TtDerivative`, `TtGradient`, `TtJacobian`, `TtHessian`, `TtJvp`, `TtVjp`, `TtIntegral`, `TtRangeSum`, `TtRangeProd`, `TtRangeMax`, `TtRangeMin`, `TtIntervalMax`, `TtIntervalMin`, `TtMatrixDeterminant`, `TtMatrixTrace`, `TtMatrixIdentity`, `TtVectorCross`, `TtFactorial`, `TtTensorSplit`, `TtTensorSelu`, `TtTensorMish`, `TtTensorHardSigmoid`, `TtTensorPRelu`, `TtTensorSwiGlu`, `TtTensorLogSumExp`, `TtTensorArgSort`, `TtTensorStack`, `TtTensorRoll`, `TtTensorOneHot`, `TtLossNll`, `TtLossHuber`, `TtTensorFull`, `TtTensorArange`, `TtTensorMeshgrid`, `TtTensorToDtype`

### `MmsmFaer`

Method `MmsmDirect`. Dense linear algebra: the decompositions the model states are computed by faer, each with its
`MatrixDecomposition` factors (Language.md 8.4): `TtSvd` and `TtSvdTruncated` (thin SVD; U, Σ, Vᵀ and
`rankApproximation`), `TtLuDecomp` (partial pivoting, the row exchanges in L), `TtQrDecomp` (thin Householder QR),
`TtCholeskyDecomp` (LLᵀ), `TtLDLDecomp` (LDLᵀ without pivoting), `TtEigh` (self-adjoint eigendecomposition,
eigenvalues nondecreasing). It also lends the reference executor its linear algebra: `TtTensorSolve` (`A \ B`:
partial-pivoting LU for a square A, Householder QR least squares for a tall one), `TtMatrixInverse` (LU) and
`TtMatrixPseudoInverse` (thin SVD, numpy's cut-off), and `TtMatrixExp` (`expm`: scaling and squaring of Padé
approximants, Higham 2005, as scipy). `\`, `⁻¹`, `†`, `expm`, `rank`, `cond`, `eigvals`, `eigvecs` and every decomposition
take complex matrices too, with the same methods on complex numbers (Hermitian where the real ones need symmetry; the
estimate of the condition is LAPACK's `zlacon`); checked against scipy 1.18.1 and numpy 2.5.5 in
`tests/matrix_exponential.rs` (`test/fixtures/expm`) and `tests/complex.rs` (`test/fixtures/complex/decompositions.py`). The rest of the DAG is read by the reference executor with the
factors in place of their matrices. A matrix a decomposition cannot take (not symmetric, not positive definite, a zero pivot, not
finite, a singular system, dependent columns of a least-squares system) is `E023`. A decomposition faer does not have
(`TtTensorDecomp`, Tucker) is refused at compile.

`TtQrPivotDecomp` is QR with exchanges of the columns, `TtLDLPivotDecomp` Bunch–Kaufman, for indefinite and singular
matrices. `TtMatrixRank` and `TtMatrixCondition` are read from the singular values. `TtEigenvalues` and `TtEigenvectors`
are of a general real matrix, always complex, in an order and with a phase that do not depend on faer (Language.md 8.4).

A sparse matrix is an array over a set of pairs (Language.md 8.10): `TtTensorSolve` with a `TotIndex` builds its columns
(`src/sparse.rs`, CSC with sorted rows; its transpose is the CSR) and solves with the sparse LU of faer (feature
`sparse-linalg`, no other crate; partial pivoting, columns in COLAMD's order). No array of rows × columns is made. The
condition of every square system, dense or sparse, is estimated from its factors with a few solutions (Hager and
Higham) and is in the messages of the run above 1e10; a factor with a zero pivot is `E023`.

The version is faer 0.24 (MIT, Rust only, MSRV 1.84), the one diffsol brings, so that the server has one. The 0.22 used
before panics when a sparse matrix has a zero pivot. The sparse Cholesky factor serves `MmsmFem`. Not used yet: full-pivoting LU, sparse QR, sparse eigenvalues, iterative solvers.

A principal component analysis is one model here: the mean, the centred data, their covariance, its `eigh` and the
scores. Tests: `faer_*`, `a_matrix_a_decomposition_cannot_take_is_e023` and `a_singular_system_is_e023_*` in
`tests/engines.rs`, and `tests/linear_algebra.rs`, against LAPACK (numpy/scipy) values.

Operations: those of `MmsmReference`, `TtSvd`, `TtSvdTruncated`, `TtLuDecomp`, `TtQrDecomp`, `TtCholeskyDecomp`,
`TtLDLDecomp`, `TtEigh`, `TtTensorSolve`, `TtMatrixInverse`, `TtMatrixPseudoInverse`, `TtQrPivotDecomp`,
`TtLDLPivotDecomp`, `TtMatrixRank`, `TtMatrixCondition`, `TtEigenvalues`, `TtEigenvectors`, `TtMatrixExp`

### `MmsmFem`

Method `MmsmFem`. Weak forms on a mesh (Language.md 8.15), feature `fem`, on by default, which needs `faer`: heat, diffusion with
transport, elasticity, Stokes, on segments, triangles and tetrahedra, with Lagrange elements of degree 1 and 2.

`src/outline.rs` makes the triangles of a polygon or a disk with holes with spade 2.15.1 (MIT or Apache-2.0, Rust only): a constrained Delaunay
triangulation refined until no angle is under 25° and no triangle too large; 100 000 triangles in 0.12 s, 410 000 in 0.33 s. The version is fixed,
since the values of a field are in the order of its points. What spade does not say is checked before and after: lines that touch,
holes outside the domain, the area covered.
`src/mesh.rs` makes the mesh (the grids of a box, or points and cells given), its boundary, the nodes, the rules of Gauss–Jacobi. `src/fem.rs`
reads each integral at the points of many cells in one walk of its DAG, with numbers that are polynomials of the fields at
those points; so the form is whatever the model writes, with any function of the coordinates as a coefficient. Where a condition
(`where(x < 1, …)`) goes different ways at different points, the walk is divided. The system goes to faer: the sparse
Cholesky factor when it is symmetric and positive definite, otherwise the sparse LU of `A \ b`.
A form that is not linear in its fields is solved by Newton's method with a line search (as PETSc SNES): the same walk, with each
field as its value at the step plus a correction whose products are left out, gives the residual and its exact derivative at once.

On the machine of these tests a square of 20 000 triangles with P₂ (40 401 values) takes 1.1 s, one of 80 000 (160 801 values)
7.5 s, nearly all in the factor: assembling is 0.1 s and 0.4 s. The messages of a run say the cells, the values and the
elements of the matrix; a mesh or a matrix beyond `max-tensor-bytes` stops the run.

`src/fem/time.rs` goes through the time: `K₂ ü + K₁ u̇ + K₀ u = b(t)` with Alexander's diagonally implicit Runge–Kutta of order 3 (L-stable, the last
stage is the end of the step), so that each stage is one system of the size of the form, and the factor is the same while the step is.
The integrals without `t` are done once. A step is compared with its two halves, and is halved or doubled inside the interval between two samples, which it meets exactly. diffsol was
not taken for this: here its matrices would be dense. Order 3 is lost where a value given on the boundary changes: a field without a derivative has order 1.

Checked against scikit-fem 12.0.2 on irregular meshes, within 1e-10, and against solutions known by hand (`tests/fem.rs`,
`test/fixtures/fem`). The libraries compared before writing it are in [Decisions.md](Decisions.md) (G10).

Operations: those of `MmsmReference`, `TtEquality`, `TtTensorSolve`, `TtMatrixInverse`, `TtMatrixPseudoInverse`, `TtMatrixRank`,
`TtMatrixCondition`, `TtEigenvalues`, `TtEigenvectors`, `TtMatrixExp`, `TtFunctionSpace`, `TtDomainIntegral`, `TtFieldValue`,
`TtFieldGradient`, `TtTimeDerivative`, `TtBoundaryNormal`, `TtMeshNodes`, `TtMeshCells`

### `MmsmClarabel`

Method `MmsmInteriorPoint`. LP and QP in conic form: the objective and the constraints are read as polynomials of
degree at most 2 in the unknowns, giving `min ½ xᵀPx + qᵀx  s.t.  Ax + s = b`, equalities in the zero cone,
inequalities and bounds in the nonnegative cone. A constraint in a conic form of Language.md 8.5 (`‖E‖ ≤ t`,
`e^{a} ≤ b`, `log(a) ≥ b`, `|c| ≤ a^{α} b^{1−α}`) is read from its records by `src/cones.rs` into a second-order,
exponential or power cone, after the other rows; a constraint with a norm, `e^`, `log` or `|·|` of the unknowns in
no such form is `E024`. A semidefinite constraint (`A ⪰ B`, `TtPsdGreaterEqual`) is not taken (`E013`): Clarabel's
semidefinite cone needs its `sdp` feature, which links a native BLAS and LAPACK (Decisions.md, V5). Settings `ClarabelTolGapAbs`, `ClarabelTolGapRel`,
`ClarabelTolFeas`, `ClarabelMaxIter` from the seed. Status `Solved`, `AlmostSolved`, `Infeasible`, `Unbounded`;
an infeasible or unbounded model is a status without values, not an error. Tests: `clarabel_*` (the cones against
numpy's least squares, e, ln 5 and the weighted geometric mean), `a_constraint_in_no_conic_form_is_e024_…`.

Operations: `TtMinimize`, `TtMaximize`, `TtFind`, `TtEquality`, `TtLessEqual`, `TtGreaterEqual`, `TtAnd`, `TtTensorAdd`,
`TtTensorSub`, `TtTensorMul`, `TtTensorPermute`, `TtMatrixTranspose`, `TtTupleSelect`, `TtTupleSum`, `TtFunctionValue`, `TtDerivative`, `TtGradient`, `TtJacobian`, `TtHessian`, `TtJvp`, `TtVjp`, `TtIntegral`, `TtRangeSum`, `TtRangeProd`, `TtMatrixDeterminant`, `TtMatrixTrace`, `TtMatrixIdentity`, `TtVectorCross`, `TtFactorial`, `TtTensorUnsqueeze`, `TtTensorDiv`, `TtTensorNeg`, `TtTensorPow`, `TtTensorSum`, `TtVectorDot`,
`TtTensorElement`, `TtMatrixProduct`, `TtNorm`, `TtTensorExp`, `TtTensorLog`, `TtTensorAbs`, `TtTensorConcat`

### `MmsmArgmin`

Methods `MmsmQuasiNewton` (the update of the choice `ArgminQuasiNewton`: `Lbfgs`, the default, `Bfgs`, `Dfp`, and
`Sr1`, which runs in a trust region),
`MmsmGradientDescent` (steepest descent), `MmsmConjugateGradient` (nonlinear, Polak–Ribière+ with Powell's restart
`ArgminCgRestart`), each with the line search of the choice `ArgminLineSearch` (`MoreThuente`, the default,
`HagerZhang`, `Backtracking` with the Armijo constant `ArgminArmijo`); `MmsmNewton` (Newton's step with the exact
Hessian, a singular one stops the run) and `MmsmTrustRegion`, whose step inside the region is the choice
`ArgminTrustRegionStep` (`Steihaug`, the default, solved to `ArgminTolGrad`, below which it would give a zero step,
or `Dogleg`, which wants a positive definite Hessian), from the
radius `ArgminTrustRadius` up to `ArgminTrustRadiusMax`; `MmsmGaussNewton` on an objective `min ‖E‖²` (Language.md
8.5; exact Jacobian of E with dual numbers, stops when ‖E‖ changes by less than `ArgminGaussNewtonTol`, 1e-14: a norm, not the squared cost of `ArgminTolCost`); `MmsmParticleSwarm` in the box
of the unknowns' finite bounds (`ArgminSwarmSize` particles, `ArgminSwarmIters` moves, seeded by `EngineSeed`);
`MmsmBrent` on the interval of one scalar unknown (`ArgminBrentTol` absolute, argmin's √ε relative);
`MmsmNelderMead`, `MmsmSimAnn`. The Hessian is exact: one
walk of the objective with hyper-dual numbers per pair of unknowns (`eval::HyperDual`), n(n + 1)/2 walks, no
difference step. Choices are
written by name in `with` (Language.md 8.6). The status is `Solved`
when the method meets its test, `IterationLimit` or `TimeLimit` when a limit stops it first, `Stalled` when its line
search finds no better point; the values are the best found in every case. `MmsmParticleSwarm` and `MmsmSimAnn` have no
test: they are `Solved` after all their moves. Every gradient method stops when the norm of the gradient reaches
`ArgminTolGrad`, L-BFGS and BFGS also on `ArgminTolCost`. DFP keeps its inverse Hessian positive definite only under
the curvature condition, which `Backtracking` (Armijo alone) does not give: with it DFP may stall (on Rosenbrock it
does), so use a Wolfe line search. Unconstrained minimization: the cost is the objective's DAG at the point, the
gradient is exact (one pass with dual numbers per variable). A constraint, or a bounded domain with a method other
than `MmsmSimAnn`, `MmsmParticleSwarm` or `MmsmBrent`, is refused with the method to use instead; these two refuse an
unknown without both bounds, and `MmsmBrent` a model of more than one value to find. Settings `ArgminMaxIters`, `ArgminTolGrad`,
`ArgminTolCost`, `ArgminGaussNewtonTol`, `ArgminLbfgsMemory`, `ArgminQuasiNewton`, `ArgminLineSearch`, `ArgminArmijo`, `ArgminCgRestart`,
`ArgminTrustRegionStep`, `ArgminTrustRadius`, `ArgminTrustRadiusMax`, `ArgminSwarmSize`, `ArgminSwarmIters`,
`ArgminBrentTol`,
`ArgminSimplexStep`, `ArgminSimplexTol`, `ArgminAnnealTemp`, `ArgminAnnealStep`, `EngineSeed`. Tests: `argmin_*`
(Rosenbrock's (1, 1) for each update and line search, for the trust region with each step and for SR1; the minimum
of a quadratic for gradient descent and conjugate gradient, and Newton's single step to it, which only an exact
Hessian gives; Newton on e^, log and √; Gauss–Newton against numpy's least squares and on an exponential through
exact data; particle swarm on Rastrigin's global minimum, the same point on a second run; Brent's ln 2).

Operations:
`TtLossMse`, `TtLossL1`, `TtLossBceWithLogits`, `TtLossCrossEntropy`, 
`TtWeightedMean`, `TtWeightedVar`, `TtTensorQuantile`, `TtTensorMoment`, `TtCovariance`, `TtCorrelation`, `TtHistogram`, `TtTensorWindows`, `TtConvolution`, `TtAutocorrelation`,
`TtProbabilityDensity`, `TtCumulativeProbability`, `TtInverseProbability`, `TtRandom`,
`TtMinimize`, `TtMaximize`, `TtTensorAdd`, `TtTensorSub`, `TtTensorMul`, `TtTensorDiv`, `TtTensorNeg`,
`TtTensorPow`, `TtTensorSqrt`, `TtTensorExp`, `TtTensorLog`, `TtTensorCos`, `TtTensorSin`, `TtTensorTanh`,
`TtTensorAbs`, `TtTensorConcat`, `TtTensorTan`, `TtTensorSinh`, `TtTensorCosh`, `TtTensorAcos`, `TtTensorAsin`, `TtTensorAtan`, `TtTensorAcosh`, `TtTensorAsinh`, `TtTensorAtanh`, `TtTensorErf`, `TtTensorExpm1`, `TtTensorLog1p`, `TtTensorLog2`, `TtTensorLog10`, `TtTensorCeil`, `TtTensorFloor`, `TtTensorTrunc`, `TtTensorRound`, `TtTensorSign`, `TtTensorReciprocal`, `TtTensorRsqrt`, `TtTensorClamp`, `TtTensorHardTanh`, `TtTensorElu`, `TtTensorLeakyReLu`, `TtTensorAtan2`, `TtTensorFmod`, `TtTensorRemainder`, `TtTensorMaximum`, `TtTensorMinimum`, `TtTensorEq`, `TtTensorNe`, `TtTensorLt`, `TtTensorLe`, `TtTensorGt`, `TtTensorGe`, `TtTensorLogicalAnd`, `TtTensorLogicalOr`, `TtTensorLogicalNot`, `TtTensorLogicalXor`, `TtTensorBitwiseAnd`, `TtTensorBitwiseOr`, `TtTensorBitwiseXor`, `TtTensorBitwiseNot`, `TtTensorWhere`, `TtTensorIsNan`, `TtTensorIsInf`, `TtTensorIndicator`, `TtTensorMax`, `TtTensorMin`, `TtTensorMean`, `TtTensorProd`, `TtTensorVar`, `TtTensorArgMax`, `TtTensorArgMin`, `TtTensorAny`, `TtTensorCumSum`, `TtTensorSqueeze`, `TtTensorUnsqueeze`, `TtTensorPermute`, `TtTupleSelect`, `TtTupleSum`, `TtFunctionValue`, `TtDerivative`, `TtGradient`, `TtJacobian`, `TtHessian`, `TtJvp`, `TtVjp`, `TtTensorReLu`, `TtTensorGelu`, `TtTensorSilu`, `TtTensorSigmoid`, `TtIntegral`, `TtRangeSum`, `TtRangeProd`, `TtMatrixDeterminant`, `TtMatrixTrace`, `TtMatrixIdentity`, `TtVectorCross`, `TtFactorial`, `TtTensorExpand`, `TtTensorRepeat`, `TtTensorFlip`, `TtTensorPad`, `TtTensorReflectionPad`, `TtTensorReplicationPad`, `TtTensorCircularPad`, `TtTensorGather`, `TtTensorIndexSelect`, `TtTensorScatter`, `TtTensorScatterAdd`, `TtTensorScatterReduce`, `TtTensorIndexAdd`, `TtTensorIndexCopy`, `TtTensorIndexFill`, `TtTensorIndexPut`, `TtTensorSelectScatter`, `TtTensorSliceScatter`, `TtTensorDiagonalScatter`, `TtTensorNonzero`, `TtConv1d`, `TtConv2d`, `TtConv3d`, `TtConvTranspose1d`, `TtConvTranspose2d`, `TtConvTranspose3d`, `TtLstm`, `TtGru`, `TtGumbelSoftmax`, `TtGatedDeltaNet`, `TtMaxPool1d`, `TtMaxPool2d`, `TtMaxPool3d`, `TtAvgPool1d`, `TtAvgPool2d`, `TtAvgPool3d`, `TtAdaptiveAvgPool1d`, `TtAdaptiveAvgPool2d`, `TtAdaptiveAvgPool3d`, `TtAdaptiveMaxPool1d`, `TtAdaptiveMaxPool2d`, `TtAdaptiveMaxPool3d`, `TtBatchNorm`, `TtGroupNorm`, `TtInstanceNorm`, `TtUpsample`, `TtGridSample`, `TtUnfold`, `TtFold`, `TtEmbeddingBag`, `TtCdist`, `TtPdist`, `TtSampledValue`, `TtSampledIntegral`, `TtSampledDerivative`, `TtSampledSmooth`, `TtTensorSort`, `TtTensorTopK`, `TtTensorLogSoftmax`, `TtTensorSum`, `TtVectorDot`, `TtTensorElement`, `TtMatrixProduct`, `TtNorm`, `TtTensorSelu`, `TtTensorMish`, `TtTensorHardSigmoid`, `TtTensorPRelu`, `TtTensorSwiGlu`, `TtTensorLogSumExp`, `TtTensorArgSort`, `TtTensorStack`, `TtTensorRoll`, `TtTensorOneHot`, `TtLossNll`, `TtLossHuber`, `TtTensorFull`, `TtTensorArange`, `TtTensorMeshgrid`, `TtTensorToDtype`

### `MmsmPumpkin`

Method `MmsmConstraintProgramming`. A CP model over integer unknowns (ℤ, ℕ, 𝔹): constraints with integer
coefficients posted as `≤`, `<`, `=`, `≠`; domains from the bounds and from the constraints on one variable. The
expressions are sums of the unknowns and of terms `|e|` and `e f` (`x²`, an integer power), each such term an
auxiliary integer with Pumpkin's `absolute` or `times`, `max(…)` and `min(…)` one with its `maximum` or `minimum`,
and `c[a]` at an index of the unknowns one with its `element` (given `a − 1`: the text is 1-based, Pumpkin
0-based), bounded by interval arithmetic on the bounds and made once
for a term met twice (Language.md 8.5, integer arithmetic); a power that is not whole, a division by an expression
of the unknowns, or an intermediate bound beyond the 32-bit integers stops the run. A constant objective is a
satisfaction problem, another is a variable optimised (linear SAT-UNSAT). A constraint with `∨`, `¬` or a membership
`a ∈ T` is a formula (Language.md 8.5, clauses and tables): each relation in it a literal of its own, reified (true
exactly when the relation holds), `a ∈ T` Pumpkin's `table` reified, `∨` and `∧` encoded as clauses on the literals,
and the whole posted as a clause of one literal. With `CpAllSolutions = 1` (settings `CpAllSolutions`,
`CpMaxSolutions`, class `PcEnginePumpkin`) a model without an objective lists every solution with Pumpkin's
solution iterator, each unknown with an axis more in front (Decisions.md V6), status `AllSolutions` or
`SomeSolutions`; two solutions that agree on the unknowns (the iterator blocks the auxiliary variables too) are one.
Status
`Satisfiable`, `Unsatisfiable`, `Optimal`, `Unknown`; an unsatisfiable model has no proof (phase 2, F5). The
global constraint `cumulative(start; duration = d, demand = r, capacity = C)` (`TtCumulative`, linked as
`MmdpConstraint`) is Pumpkin's cumulative: the start times an unknown, the rest integer data ≥ 0, as many
durations and demands as tasks (checked before posting). `disjunctive(start; duration = d)` (`TtDisjunctive`) is
Pumpkin's `disjunctive_strict` (a task of duration 0 does not run beside another), checked the same way;
`all_different(x)` (`TtAllDifferent`) is its `all_different` on the variables of the unknown `x`. No other engine
takes them: they refuse the model at compile. Tests: `pumpkin_*` (the weighted assignment against the brute force
over the permutations, three tasks one after another, products and absolute values, the bottleneck assignment
against the brute force, clauses on relations and on 𝔹 against the brute force, tables and their negation),
`cumulative_*`.

Operations: `TtMinimize`, `TtMaximize`, `TtFind`, `TtEquality`, `TtNotEqual`, `TtLessEqual`, `TtLessThan`,
`TtGreaterEqual`, `TtGreaterThan`, `TtAnd`, `TtTensorAdd`, `TtTensorSub`, `TtTensorMul`, `TtTensorPermute`, `TtMatrixTranspose`, `TtTupleSelect`, `TtTupleSum`, `TtFunctionValue`, `TtDerivative`, `TtGradient`, `TtJacobian`, `TtHessian`, `TtJvp`, `TtVjp`, `TtIntegral`, `TtRangeSum`, `TtRangeProd`, `TtMatrixDeterminant`, `TtMatrixTrace`, `TtMatrixIdentity`, `TtVectorCross`, `TtFactorial`, `TtTensorUnsqueeze`, `TtTensorNeg`,
`TtTensorDiv`, `TtTensorPow`, `TtTensorAbs`, `TtTensorConcat`, `TtTensorMax`, `TtTensorMin`, `TtTensorSum`, `TtVectorDot`,
`TtTensorElement`, `TtMatrixProduct`, `TtOr`, `TtNot`, `TtMembership`, `TtCumulative`, `TtAllDifferent`,
`TtDisjunctive`

### `MmsmDiffsol`

Methods `MmsmOdeBdf` (diffsol BDF, dense LU: stiff systems), `MmsmOdeSdirk` (SDIRK, dense LU, with the tableau of
the choice `OdeScheme`: `TrBdf2`, the default, of order 2 and L-stable, or `Esdirk34`, of order 3 with an order-4
error estimate) and `MmsmOdeRungeKutta` (Tsitouras 5(4)); diffsol
0.20 with nalgebra, without DiffSL (D7). The system comes from the equations `ẋ = f(x, t)` (`TpEquation`, left side
`TtTimeDerivative`); a derivative of order k becomes the states `x, ẋ, …`. An equation without a time derivative is
algebraic (Language.md 8.6): its residual left − right is a row of `M ẏ = f(y, t)`, with the algebraic variables
(`MmdpAlgebraicVars`) after the states and the mass M = diag(1, …, 1, 0, …, 0); BDF and SDIRK take it, Runge-Kutta
refuses it, and the algebraic equations must be as many as the algebraic variables. An event `stop when a = b`
(`MmdpEvent`) is a root of a − b given to diffsol's root finding with every method: at the first one the integration
stops, the samples being those of the grid up to its time and the time itself, status `Stopped`. An output `∂y/∂k`
(Language.md 8.6) adds a block of n states per parameter k, `ṡ = J s + ∂f/∂k` from `s(0) = 0`, integrated with the
states: its right side is one pass with dual numbers per block (directions s and k), its Jacobian-vector product one
with hyper-dual numbers and one with duals, the mass and the events extended to the blocks. The right side is the DAG on `f64`, the
Jacobian-vector product is exact (dual numbers). `t` and its interval come from `let t ∈ [t₀, t₁]`; the initial
state from `starting from`. Settings `OdeRelTol`, `OdeAbsTol`, `OdeSampleCount` (samples equally spaced on the
interval), `OdeScheme`, `OdeMaxSteps` (the steps after which an integrator gives up: diffsol's own limit, 5000, is
too few for TR-BDF2 at the seed's tolerances). Outputs `t`, each state, then each integral `J ≔ ∫_a^b e dt`, a
quadrature state `q̇ = e` integrated with the others (its limits are added to the samples, not to the outputs).
Tests: `diffsol_*` (oscillator against its
closed form within 1e-6 with each method, TR-BDF2 within 1e-4 at rtol 1e-7; Robertson against the published values
of `test/fixtures/robertson_reference.json` with BDF and with ESDIRK 3(4), as ODEs and as a DAE with the conservation
law in place of the third equation; ∂x/∂k of a decay against −t e^{−kt}, ∂x/∂ωₙ of the oscillator against the
central difference of its closed form with each method; an event stopping at ln 2; two integrals of a decay
against their closed forms with each method, beside a sensitivity, and cut at an event).

Operations:
`TtLossMse`, `TtLossL1`, `TtLossBceWithLogits`, `TtLossCrossEntropy`, 
`TtWeightedMean`, `TtWeightedVar`, `TtTensorQuantile`, `TtTensorMoment`, `TtCovariance`, `TtCorrelation`, `TtHistogram`, `TtTensorWindows`, `TtConvolution`, `TtAutocorrelation`,
`TtProbabilityDensity`, `TtCumulativeProbability`, `TtInverseProbability`, `TtRandom`,
`TtFunctionValue`, `TtDerivative`, `TtGradient`, `TtJacobian`, `TtHessian`, `TtJvp`, `TtVjp`, `TtTensorReLu`, `TtTensorGelu`, `TtTensorSilu`, `TtTensorSigmoid`, `TtEquality`, `TtTimeDerivative`, `TtTensorAdd`, `TtTensorSub`, `TtTensorMul`, `TtTensorDiv`,
`TtTensorNeg`, `TtTensorPow`, `TtTensorSqrt`, `TtTensorExp`, `TtTensorLog`, `TtTensorCos`, `TtTensorSin`,
`TtTensorTanh`, `TtTensorAbs`, `TtTensorConcat`, `TtTensorTan`, `TtTensorSinh`, `TtTensorCosh`, `TtTensorAcos`, `TtTensorAsin`, `TtTensorAtan`, `TtTensorAcosh`, `TtTensorAsinh`, `TtTensorAtanh`, `TtTensorErf`, `TtTensorExpm1`, `TtTensorLog1p`, `TtTensorLog2`, `TtTensorLog10`, `TtTensorCeil`, `TtTensorFloor`, `TtTensorTrunc`, `TtTensorRound`, `TtTensorSign`, `TtTensorReciprocal`, `TtTensorRsqrt`, `TtTensorClamp`, `TtTensorHardTanh`, `TtTensorElu`, `TtTensorLeakyReLu`, `TtTensorAtan2`, `TtTensorFmod`, `TtTensorRemainder`, `TtTensorMaximum`, `TtTensorMinimum`, `TtTensorEq`, `TtTensorNe`, `TtTensorLt`, `TtTensorLe`, `TtTensorGt`, `TtTensorGe`, `TtTensorLogicalAnd`, `TtTensorLogicalOr`, `TtTensorLogicalNot`, `TtTensorLogicalXor`, `TtTensorBitwiseAnd`, `TtTensorBitwiseOr`, `TtTensorBitwiseXor`, `TtTensorBitwiseNot`, `TtTensorWhere`, `TtTensorIsNan`, `TtTensorIsInf`, `TtTensorIndicator`, `TtTensorSum`, `TtTensorMax`, `TtTensorMin`, `TtTensorMean`, `TtTensorProd`, `TtTensorVar`, `TtTensorArgMax`, `TtTensorArgMin`, `TtTensorAny`, `TtTensorCumSum`, `TtTensorSqueeze`, `TtTensorUnsqueeze`, `TtTensorPermute`, `TtTensorExpand`, `TtTensorRepeat`, `TtTensorFlip`, `TtTensorPad`, `TtTensorReflectionPad`, `TtTensorReplicationPad`, `TtTensorCircularPad`, `TtTensorGather`, `TtTensorIndexSelect`, `TtTensorScatter`, `TtTensorScatterAdd`, `TtTensorScatterReduce`, `TtTensorIndexAdd`, `TtTensorIndexCopy`, `TtTensorIndexFill`, `TtTensorIndexPut`, `TtTensorSelectScatter`, `TtTensorSliceScatter`, `TtTensorDiagonalScatter`, `TtTensorNonzero`, `TtConv1d`, `TtConv2d`, `TtConv3d`, `TtConvTranspose1d`, `TtConvTranspose2d`, `TtConvTranspose3d`, `TtLstm`, `TtGru`, `TtGumbelSoftmax`, `TtGatedDeltaNet`, `TtMaxPool1d`, `TtMaxPool2d`, `TtMaxPool3d`, `TtAvgPool1d`, `TtAvgPool2d`, `TtAvgPool3d`, `TtAdaptiveAvgPool1d`, `TtAdaptiveAvgPool2d`, `TtAdaptiveAvgPool3d`, `TtAdaptiveMaxPool1d`, `TtAdaptiveMaxPool2d`, `TtAdaptiveMaxPool3d`, `TtBatchNorm`, `TtGroupNorm`, `TtInstanceNorm`, `TtUpsample`, `TtGridSample`, `TtUnfold`, `TtFold`, `TtEmbeddingBag`, `TtCdist`, `TtPdist`, `TtSampledValue`, `TtSampledIntegral`, `TtSampledDerivative`, `TtSampledSmooth`, `TtTensorSort`, `TtTensorTopK`, `TtTensorLogSoftmax`, `TtIntegral`, `TtRangeSum`, `TtRangeProd`, `TtMatrixDeterminant`, `TtMatrixTrace`, `TtMatrixIdentity`, `TtVectorCross`, `TtFactorial`, `TtTensorSelu`, `TtTensorMish`, `TtTensorHardSigmoid`, `TtTensorPRelu`, `TtTensorSwiGlu`, `TtTensorLogSumExp`, `TtTensorArgSort`, `TtTensorStack`, `TtTensorRoll`, `TtTensorOneHot`, `TtLossNll`, `TtLossHuber`, `TtTensorFull`, `TtTensorArange`, `TtTensorMeshgrid`, `TtTensorToDtype`

### `MmsmCandle`

Methods `MmsmCandle` (inference) and `MmsmCandleTraining` (autograd and gradient-based training), feature `candle`, on by default, backed by the server's pinned pure-Rust Candle crates (`candle-core` and `candle-nn` 0.11.1). Runs in-process on `cpu` by default (`float64`), or on an explicitly assigned accelerator backend (`cuda`, `metal`, `vulkan`, with `float32` / `bfloat16` / `float16` / `float64` validated per backend); an unavailable backend or unsupported precision fails with `E013` before computation, with no silent fallback to CPU. A `cuda` resource is found by the `uuid` of its `PhysicalDevice` (`GPU-…`, or `MIG-…` for a partition) among the GPUs the CUDA runtime of this process lists, after `CUDA_VISIBLE_DEVICES`: the descriptor's ordinal is not used for it, a GPU hidden or not on the machine is refused with `E013`, and a descriptor without a uuid is refused. The listing through `cuDeviceGetUuid` is written but not verified: it was never built on a machine with CUDA. Metal and Vulkan devices are opened by their ordinal. Complex numbers are refused (`E013`). Composite operations (LayerNorm with `LayerNormAffine`, RMSNorm, scaled dot-product attention with `AttentionScale`, multi-head attention, sinusoidal positional encoding, rotary embedding) and loss reductions follow the reference recipes; index tensors in `gather`, `index_select`, `scatter`, `scatter_add`, `index_add` and element subscripting are 1-based, while `Embedding` token IDs are 0-based (`E019` out of range) and boolean class labels in `cross_entropy` are `{0, 1}`. Every operation of `MmsmLibTorch` runs here too. Where Candle has no kernel, an operation is built from Candle operations (`tan`, `sinh`, `cosh`, `log2`, `log10`, `rsqrt`, `trunc`, `hardtanh`, the logical ones, `topk`, `cdist`, `pdist`, `instance_norm`), or the elements it moves are copied by one `index_select` on a map of places built on the host (the paddings by reflection and by circle, the writes at positions, `scatter_reduce`, the extractions of a matrix, `conv3d`, the poolings of 1 and 3 axes and the adaptive ones, `unfold`, `fold`, `grid_sample`, `embedding_bag`), the derivative going back along the copies. A few compute their values on the host in `f64` and go back to the device of their operand, with their derivative from Candle operations: `asin`, `acos`, `atan`, `asinh`, `acosh`, `atanh`, `expm1`, `log1p`, `atan2` and `prod` (a *host step*: on a GPU a copy there and back, never another engine), and the operations on bits and `nonzero`, whose result has no derivative. In a run in `float32` that does not train, four compositions run as one fused kernel of the fork (`silu_mul`, `topk_softmax`, `hc_mix`, `flash_attn`) and `gated_delta_net` as its own, each named in the messages of the run (Language.md, Fused kernels; ProviderCoverage.md). Training methods classified by `optionValue="training"` optimize the model's unknowns with `Sgd` (with momentum and weight decay), `Adam` or `AdamW`, learning-rate schedules (`Constant`, `Step`, `Exponential`, `Cosine`, `Plateau`, `OneCycle`), gradient clipping (`EngineClipNorm`, `EngineClipValue`) and warm start, reading shared `Engine*` settings (and historical `LibTorch*` aliases) from the model or seed defaults.

Operations: `TtTensorAdd`, `TtTensorSub`, `TtTensorMul`, `TtTensorDiv`, `TtTensorNeg`, `TtFunctionValue`, `TtMinimize`, `TtMaximize`, `TtTensorPow`, `TtTensorSqrt`, `TtTensorExp`, `TtTensorLog`, `TtTensorCos`, `TtTensorSin`, `TtTensorTanh`, `TtTensorAbs`, `TtTensorReLu`, `TtTensorGelu`, `TtTensorSilu`, `TtTensorSigmoid`, `TtTensorSoftmax`, `TtTensorLogSoftmax`, `TtMatrixProduct`, `TtRelationProduct`, `TtRelationClosure`, `TtRelationReflexiveClosure`, `TtVectorDot`, `TtTensorElement`, `TtMatrixTranspose`, `TtTensorSum`, `TtTensorOuter`, `TtAffine`, `TtNorm`, `TtMatrixUpperTriang`, `TtLayerNorm`, `TtRMSNorm`, `TtScaledDotProductAttention`, `TtMultiHeadAttention`, `TtPositionalEncoding`, `TtRotaryEmbedding`, `TtEmbedding`, `TtTensorReshape`, `TtTensorPermute`, `TtTensorSplit`, `TtTensorConcat`, `TtTensorErf`, `TtTensorCeil`, `TtTensorFloor`, `TtTensorRound`, `TtTensorSign`, `TtTensorReciprocal`, `TtTensorClamp`, `TtTensorElu`, `TtTensorLeakyReLu`, `TtTensorMaximum`, `TtTensorMinimum`, `TtTensorEq`, `TtTensorNe`, `TtTensorLt`, `TtTensorLe`, `TtTensorGt`, `TtTensorGe`, `TtTensorWhere`, `TtTensorMean`, `TtTensorVar`, `TtTensorMax`, `TtTensorMin`, `TtTensorArgMax`, `TtTensorArgMin`, `TtTensorCumSum`, `TtTensorSort`, `TtTensorSqueeze`, `TtTensorUnsqueeze`, `TtTensorExpand`, `TtTensorRepeat`, `TtTensorFlip`, `TtTensorPad`, `TtTensorGather`, `TtTensorIndexSelect`, `TtTensorScatter`, `TtTensorScatterAdd`, `TtTensorIndexAdd`, `TtConv1d`, `TtConv2d`, `TtMaxPool2d`, `TtAvgPool2d`, `TtMatrixIdentity`, `TtMatrixLowerTriang`, `TtTensorReplicationPad`, `TtBatchNorm`, `TtGroupNorm`, `TtUpsample`, `TtLossMse`, `TtLossL1`, `TtLossBceWithLogits`, `TtLossCrossEntropy`, `TtDropout`, `TtTensorTan`, `TtTensorSinh`, `TtTensorCosh`, `TtTensorAsin`, `TtTensorAcos`, `TtTensorAtan`, `TtTensorAsinh`, `TtTensorAcosh`, `TtTensorAtanh`, `TtTensorExpm1`, `TtTensorLog1p`, `TtTensorLog2`, `TtTensorLog10`, `TtTensorRsqrt`, `TtTensorTrunc`, `TtTensorHardTanh`, `TtTensorAtan2`, `TtTensorFmod`, `TtTensorRemainder`, `TtTensorLogicalAnd`, `TtTensorLogicalOr`, `TtTensorLogicalXor`, `TtTensorLogicalNot`, `TtTensorIndicator`, `TtTensorIsNan`, `TtTensorIsInf`, `TtTensorBitwiseAnd`, `TtTensorBitwiseOr`, `TtTensorBitwiseXor`, `TtTensorBitwiseNot`, `TtTensorProd`, `TtTensorAny`, `TtTensorTopK`, `TtTensorNonzero`, `TtTensorReflectionPad`, `TtTensorCircularPad`, `TtTensorIndexFill`, `TtTensorIndexCopy`, `TtTensorIndexPut`, `TtTensorScatterReduce`, `TtTensorSelectScatter`, `TtTensorSliceScatter`, `TtTensorDiagonalScatter`, `TtDiagExtract`, `TtMatrixBandExtract`, `TtBlockMatrixExtr`, `TtInstanceNorm`, `TtConv3d`, `TtConvTranspose1d`, `TtConvTranspose2d`, `TtConvTranspose3d`, `TtLstm`, `TtGru`, `TtGumbelSoftmax`, `TtGatedDeltaNet`, `TtMaxPool1d`, `TtMaxPool3d`, `TtAvgPool1d`, `TtAvgPool3d`, `TtAdaptiveAvgPool1d`, `TtAdaptiveAvgPool2d`, `TtAdaptiveAvgPool3d`, `TtAdaptiveMaxPool1d`, `TtAdaptiveMaxPool2d`, `TtAdaptiveMaxPool3d`, `TtUnfold`, `TtFold`, `TtGridSample`, `TtEmbeddingBag`, `TtCdist`, `TtPdist`, `TtTensorSelu`, `TtTensorMish`, `TtTensorHardSigmoid`, `TtTensorPRelu`, `TtTensorSwiGlu`, `TtTensorLogSumExp`, `TtTensorArgSort`, `TtTensorStack`, `TtTensorRoll`, `TtTensorOneHot`, `TtLossNll`, `TtLossHuber`, `TtTensorFull`, `TtTensorArange`, `TtTensorMeshgrid`, `TtTensorToDtype`, `TtRandom`, `TtTensorWindows`, `TtLinearMap`, `TtHomogeneousMap`

#### Host steps

A *host step* is an operation of `MmsmCandle` that reads values of the device on the host while it computes: a value
computed there (`asin`, `acos`, `atan`, `asinh`, `acosh`, `atanh`, `expm1`, `log1p`, `atan2`, `fmod`, `remainder`,
`prod`, the operations on bits, `nonzero`), positions or a number read to build a map of copies (the gathers,
scatters and index operations, `embedding`, `embedding_bag`, `one_hot`, element subscripting, `grid_sample`, the
largest of a window in the poolings of 1 and 3 axes and the adaptive ones, `topk`, `argsort`, a `full` of a known
number), or a check of the values (the classes of `cross_entropy` and `nll`, the whole numbers of a conversion of
type, a `norm` scaled by its largest element, a change of coordinates, whose linear part must be invertible and whose homogeneous form must end with (0 … 0 1) (8.3), `random` and
`gumbel_softmax`, whose draws are made on the host). On the CPU it costs
nothing more; on a GPU each read is a copy to the host and, when the result goes on, one back. The list is
`HOST_STEPS` in `candle_provider.rs`, 47 operations.

- **Named in every run on an accelerator.** A run on `cuda`, `metal` or `vulkan` that read values on the host ends
  with the message `host steps: <transformation> <operation> ×<reads> (<elements> elements), …`, one entry per
  transformation in the order of its first read. A run on the CPU has no such message.
- **Refused when the setting says so.** `candle-host-steps` on the `moqui-math` element of `MoquiConf.xml` is `allow`
  (the default: the run computes and names them) or `refuse`: a model on an accelerator with a transformation whose
  operation is in `HOST_STEPS` is refused with `E013` before any device is opened, naming each one (`y_1
  (TtTensorAsin)`). The check reads the model's transformations, the ones a run may not reach included. The setting
  holds for the default Candle engine and for the one a prepared resource gives (`run#PreparedMathModel`).
- **Not host steps.** The results read at the end of a run, and in a training the loss after each step, the loss of
  each epoch and the norm of the gradients for `EngineClipNorm`: they are the run's own reading of what it computed,
  one number or the outputs.
- **Checked.** Every read of values in the middle of a plan goes through one function of `candle_host` (`read`,
  `read_u32`, or `from_candle`, which records itself), and a test reads the sources to see that no other read is
  there. The test over every operation records the reads of all its runs and requires the operations that read to be
  `HOST_STEPS`, none missing and none listed without a read (`candle_executes_every_declared_operation_against_oracle`,
  `host_steps_are_named_and_refused_on_an_accelerator_g0_3`, `every_read_on_the_host_is_recorded_g0_3`).

## Worker engines

`get#ProviderStatus` lists each engine the worker offers with the library behind it (`HiGHS 1.16.0, highs 2.4.0`)
and its operations, as its `Hello` gave them; a `<method-engine>` row whose engine neither the server nor a worker
can have (`src/conf.rs`, `WORKER_ENGINES`) is a warning in the log at startup and an error at the run.

`MmsmHighs`, `MmsmScip`, `MmsmLibTorch`, `MmsmOnnx` run in the worker process
(`docs/Worker.md`). The server uses one only when the worker's `Hello` offers it; otherwise `run#MathModel` refuses
the method with a message that names the alternatives. All four are built.
Their operations are checked against the code by the worker's own tests (`podman/test-worker.sh`), not by
`tests/providers_doc.rs`, which covers the engines of the server.

### `MmsmLibTorch`

Feature `libtorch` of the worker (LibTorch 2.15.0, CPU, through `tch`). The DAG is walked as the reference
executor walks it (operands by role, parameters by their `ParameterDef`, the seed's defaults, which `Compile`
carries), and each operation is computed by LibTorch (`worker/src/libtorch.rs`). The run's element type is `float32`
when every floating-point `Tensor` record of the model declares `DtFloat32` (`dataTypeEnumId`), else `float64` (a
`float64` tensor among them promotes the run, as LibTorch promotes an operation); every value is held in it and the
outputs are written in `float64`. The parity is 1e-6 in `float64` and 1e-5 in `float32`. Integers and `DtBool` are
data; another type (`DtFloat16`, `DtBFloat16`, …) is `E013`, and so is a `deviceEnumId` other than `DevCpu`: the
worker runs LibTorch on the CPU and never falls back to it silently (T7.7). The composite
operations are written with LibTorch's tensors after the reference's recipes; a shape that does not fit is the
reference's `E014`, an operation it does not run `E013`, never a panic of LibTorch. Tests (in the container): every
operation against the reference executor within 1e-6, `linear_relu` of the corpus, PE, RoPE and the Pre-LN block
with MHA against the groovy-math float64 golden. Beyond the reference: `TtEmbedding` (`W[ids]`, the ids 0-based rows
of `W`, `E019` otherwise), checked against rows picked by hand. The heads of a decoder (`reshape`, `permute`, a
slice, RoPE and SDPA with a mask on `[B, H, T, d]`) are checked against the reference in one model.

**Training** (`MmsmLibTorchTraining`, Language.md 8.14). The loss is walked with the same code, and LibTorch takes its gradient
(`worker/src/training.rs`); the steps are those of its own `Adam`, `AdamW` and `SGD`. An operation here has the gradient that
LibTorch gives it: none for `argmax`, the comparisons and the roundings. What a training starts from is computed by the
reference executor, so a `random` there draws the same numbers as in the server. Settings: `LibTorchOptimizer` (`Adam`, the
default, `AdamW`, `Sgd`), `LibTorchMomentum` (0), `LibTorchShuffle` (1), `LibTorchLrSchedule` (`Constant`, the default, `Step`,
`Exponential`, `Cosine`, `Plateau`, `OneCycle`), `LibTorchLrStepSize` (1), `LibTorchLrGamma` (0.1), `LibTorchLrMin` (0),
`LibTorchLrPatience` (10), `LibTorchLrThreshold` (1e-4), `LibTorchLrCooldown` (0), `LibTorchLrPctStart` (0.3),
`LibTorchLrDivFactor` (25), `LibTorchLrFinalDivFactor` (1e4), `LibTorchCycleMomentum` (1), `LibTorchMaxMomentum` (0.95),
`LibTorchBaseMomentum` (0.85), `LibTorchClipNorm` (0), `LibTorchClipValue` (0), `EngineLearningRate` (0.001), `EngineWeightDecay` (0: in
PyTorch that of AdamW is 0.01), `EngineBeta1`, `EngineBeta2`, `EngineEps`, `EngineEpochs` (10), `EngineBatchSize` (32),
`EngineSeed` (42). Against PyTorch 2.15.0 on the same data, starts and seeds, coefficients and losses agree within 1e-10
(`test/fixtures/training`).

Operations: `TtLossMse`, `TtLossL1`, `TtLossBceWithLogits`, `TtLossCrossEntropy`, `TtDropout`, 
`TtTensorAdd`, `TtTensorSub`, `TtTensorMul`, `TtTensorDiv`, `TtTensorNeg`, `TtFunctionValue`, `TtTensorPow`,
`TtTensorSqrt`, `TtTensorExp`, `TtTensorLog`, `TtTensorCos`, `TtTensorSin`, `TtTensorTanh`, `TtTensorAbs`,
`TtTensorReLu`, `TtTensorGelu`, `TtTensorSilu`, `TtTensorSigmoid`, `TtTensorSoftmax`, `TtMatrixProduct`,
`TtVectorDot`, `TtTensorElement`, `TtMatrixTranspose`, `TtTensorSum`, `TtTensorOuter`, `TtAffine`, `TtNorm`,
`TtDiagExtract`, `TtMatrixUpperTriang`, `TtMatrixBandExtract`, `TtBlockMatrixExtr`, `TtLayerNorm`, `TtRMSNorm`,
`TtScaledDotProductAttention`, `TtMultiHeadAttention`, `TtPositionalEncoding`, `TtRotaryEmbedding`, `TtEmbedding`,
`TtTensorReshape`, `TtTensorPermute`, `TtTensorSplit`, `TtTensorConcat`, `TtTensorTan`, `TtTensorSinh`,
`TtTensorCosh`, `TtTensorAcos`, `TtTensorAsin`, `TtTensorAtan`, `TtTensorAcosh`, `TtTensorAsinh`, `TtTensorAtanh`,
`TtTensorErf`, `TtTensorExpm1`, `TtTensorLog1p`, `TtTensorLog2`, `TtTensorLog10`, `TtTensorCeil`, `TtTensorFloor`,
`TtTensorTrunc`, `TtTensorRound`, `TtTensorSign`, `TtTensorReciprocal`, `TtTensorRsqrt`, `TtTensorClamp`,
`TtTensorHardTanh`, `TtTensorElu`, `TtTensorLeakyReLu`, `TtTensorAtan2`, `TtTensorFmod`, `TtTensorRemainder`,
`TtTensorMaximum`, `TtTensorMinimum`, `TtTensorEq`, `TtTensorNe`, `TtTensorLt`, `TtTensorLe`, `TtTensorGt`, `TtTensorGe`, `TtTensorLogicalAnd`, `TtTensorLogicalOr`, `TtTensorLogicalNot`, `TtTensorLogicalXor`, `TtTensorBitwiseAnd`, `TtTensorBitwiseOr`, `TtTensorBitwiseXor`, `TtTensorBitwiseNot`, `TtTensorWhere`, `TtTensorIsNan`, `TtTensorIsInf`, `TtTensorIndicator`, `TtTensorMax`, `TtTensorMin`, `TtTensorMean`, `TtTensorProd`, `TtTensorVar`, `TtTensorArgMax`, `TtTensorArgMin`, `TtTensorAny`, `TtTensorCumSum`, `TtTensorSqueeze`, `TtTensorUnsqueeze`, `TtTensorExpand`, `TtTensorRepeat`, `TtTensorFlip`, `TtTensorPad`, `TtTensorReflectionPad`, `TtTensorReplicationPad`, `TtTensorCircularPad`, `TtTensorGather`, `TtTensorIndexSelect`, `TtTensorScatter`, `TtTensorScatterAdd`, `TtTensorScatterReduce`, `TtTensorIndexAdd`, `TtTensorIndexCopy`, `TtTensorIndexFill`, `TtTensorIndexPut`, `TtTensorSelectScatter`, `TtTensorSliceScatter`, `TtTensorDiagonalScatter`, `TtTensorNonzero`, `TtConv1d`, `TtConv2d`, `TtConv3d`, `TtConvTranspose1d`, `TtConvTranspose2d`, `TtConvTranspose3d`, `TtLstm`, `TtGru`, `TtGumbelSoftmax`, `TtGatedDeltaNet`, `TtMaxPool1d`, `TtMaxPool2d`, `TtMaxPool3d`, `TtAvgPool1d`, `TtAvgPool2d`, `TtAvgPool3d`, `TtAdaptiveAvgPool1d`, `TtAdaptiveAvgPool2d`, `TtAdaptiveAvgPool3d`, `TtAdaptiveMaxPool1d`, `TtAdaptiveMaxPool2d`, `TtAdaptiveMaxPool3d`, `TtBatchNorm`, `TtGroupNorm`, `TtInstanceNorm`, `TtUpsample`, `TtGridSample`, `TtUnfold`, `TtFold`, `TtEmbeddingBag`, `TtCdist`, `TtPdist`, `TtTensorSort`, `TtTensorTopK`, `TtTensorLogSoftmax`, `TtTensorSelu`, `TtTensorMish`, `TtTensorHardSigmoid`, `TtTensorPRelu`, `TtTensorSwiGlu`, `TtTensorLogSumExp`, `TtTensorArgSort`, `TtTensorStack`, `TtTensorRoll`, `TtTensorOneHot`, `TtLossNll`, `TtLossHuber`, `TtTensorFull`, `TtTensorArange`, `TtTensorMeshgrid`, `TtTensorToDtype`, `TtRandom`, `TtTensorWindows`

### `MmsmOnnx`

Feature `ort` of the worker (ONNX Runtime 1.31.0, CPU, loaded from `ORT_DYLIB_PATH` through `ort`, phase 3 section
3, `worker/src/onnx.rs`). A model whose functions are implemented by ONNX graphs (`f : D → C implemented by
"m.onnx" (Onnx)`, Language.md 8.6): the DAG is evaluated as by the reference executor, and each `TtOpaqueFunction`
runs its graph, its arguments to the graph's inputs in order (converted to `float`, `double`, `int64`, `int32` or
`bool`), its value the graph's first output in `float64`, in the shape of the codomain when it is that shape with axes of size 1 added or removed (another shape `E014`).
The server reads the graph under `data-root`, checks it against the content's `contentHash` (written at the first
run of a stored definition), and gives it to `Compile` as a content file with its sha256; the worker checks it again
and keeps its session with the plan. A call with as many arguments as the graph has not inputs is `E013`, a shape
that does not fit `E014`, a graph not given, unreadable or not ONNX `E020`. Tests (in the container): the classifier
of `test/fixtures/onnx` against the same graph written in `.math` and run by the reference executor (1e-5) and
against ONNX Runtime's output when the fixture was made (1e-6); through the protocol (`worker/tests/onnx_protocol.rs`)
with a graph whose sha256 is wrong refused; `test/MathOnnx.spec.js` through `run#MathModel`.

Operations: those of `MmsmReference`, and `TtOpaqueFunction`.

### `MmsmHighs`

Feature `highs` of the worker (HiGHS 1.16 through `highs` 2.4.0, built from the sources of `highs-sys` 1.16, phase 3
section 4, `worker/src/highs_engine.rs`). Methods `MmsmSimplex` (an LP, or a convex QP, of continuous unknowns),
`MmsmBranchAndBound` (a MILP: the unknowns in `ℤ` and `𝔹` are integer columns, `𝔹` in [0, 1]) and `MmsmHighs`
(either, by the unknowns' domains). The problem is read from the DAG as for `MmsmClarabel` (`src/problem.rs`): the
objective and each constraint are polynomials of degree at most 2 in the unknowns; each constraint element is a row
`lo ≤ a·x ≤ hi` (`=`, `≤`, `≥`; a strict `<` is read as `≤`), each bound a column bound. A quadratic objective is
given to HiGHS as its Hessian, for continuous unknowns only (HiGHS has no MIQP); a constraint of degree above 1, a
`≠`, a global constraint or an operation the polynomials do not take is `E013`. `MmsmSimplex` on a model with integer
unknowns stops the run and names `BranchAndBound`. Settings `HighsMipRelGap`, `HighsFeasTol` and `HighsTimeLimit` (seconds) from the seed; one
thread. Status `Solved` (optimal),
`Infeasible`, `Unbounded`, `InfeasibleOrUnbounded` (HiGHS's presolve could not tell), each of the last three without
values, not an error; `Feasible` when a limit stopped the search with an integer solution, which is given with the
gap in the messages. The outputs are the unknowns, `objective`, and the computed symbols asked for. Tests (in the
container): the 8 corpus models written `solved by Simplex` or `BranchAndBound` against their published or
hand-computed optima (`ampl_multmip1` 420 with its open lanes), Winston's MILP whose integer optimum (40 at (5, 0))
differs from its relaxation's (41.25), the QP `energy_dispatch` (−24 at (4, 2)), infeasible and unbounded models, a
product of unknowns in a constraint (`E013`); through the
protocol (`worker/tests/highs_protocol.rs`); `test/MathHighs.spec.js` runs the corpus models written `solved by
Simplex` or `BranchAndBound` through `run#MathModel`.

Operations: `TtMinimize`, `TtMaximize`, `TtFind`, `TtEquality`, `TtLessEqual`, `TtGreaterEqual`, `TtLessThan`,
`TtGreaterThan`, `TtAnd`, `TtTensorAdd`, `TtTensorSub`, `TtTensorMul`, `TtTensorPermute`, `TtTupleSelect`, `TtTupleSum`, `TtFunctionValue`, `TtDerivative`, `TtIntegral`, `TtTensorUnsqueeze`, `TtTensorDiv`, `TtTensorNeg`, `TtTensorPow`,
`TtTensorSum`, `TtVectorDot`, `TtTensorElement`, `TtMatrixProduct`, `TtMatrixTranspose`, `TtTensorConcat`

### `MmsmScip`

Feature `scip` of the worker (SCIP 10.0.2 with SoPlex 8.0.2 and Ipopt 3.14.19, the build `libscip-linux.zip` of
scipoptsuite-deploy 0.12.0 downloaded by the Containerfile and checked against its sha256, through `russcip` 0.11.0;
phase 3 section 5, `worker/src/scip_engine.rs`). Methods `MmsmCuttingPlane` and `MmsmScip`: LP, MILP and MINLP,
solved to the global optimum also when the problem is not convex. The DAG is evaluated as by the reference executor
on expressions of the unknowns, which become SCIP's expression trees: sums, products, powers, `e^`, `log`, `√`, `sin`,
`cos`, `|·|`. A linear objective gives the variables' costs; another objective is `min t` (or `max t`) with the
constraint `f(x) ≤ t` (`≥`). Each constraint element is `lo ≤ g(x) ≤ hi` (`=`, `≤`, `≥`; a strict `<` is read as
`≤`); unknowns in `ℤ` and `𝔹` are integer variables. A `≠`, a global constraint or a function SCIP has no expression
for is `E013`. Settings `ScipGapLimit`, `ScipFeasTol` and `ScipTimeLimit` (seconds) from the seed. Status `Solved`
(optimal), `Infeasible`, `Unbounded`, `InfeasibleOrUnbounded`, each of the last three without values; `Feasible` when
a limit stopped the search with a solution, given with the gap in the messages. Tests (in the container): the corpus
MILP `ampl_multmip1` and Winston's MILP with HiGHS's optima, `max x y` on integers (16 at (8, 2), a non-convex
objective), `min x² + y²` with `x + y ≥ 3` on integers (5, where the relaxation gives 4.5), `max x` with `e^x ≤ 5`
(ln 5) and `min e^x − 2x` (ln 2) against their closed forms, infeasible and unbounded models; through the protocol
(`worker/tests/scip_protocol.rs`); `test/MathScip.spec.js` through `run#MathModel`.

Operations: `TtMinimize`, `TtMaximize`, `TtFind`, `TtEquality`, `TtLessEqual`, `TtGreaterEqual`, `TtLessThan`,
`TtGreaterThan`, `TtAnd`, `TtTensorAdd`, `TtTensorSub`, `TtTensorMul`, `TtTensorPermute`, `TtTupleSelect`, `TtTupleSum`, `TtFunctionValue`, `TtDerivative`, `TtIntegral`, `TtTensorUnsqueeze`, `TtTensorDiv`, `TtTensorNeg`, `TtTensorPow`,
`TtTensorSqrt`, `TtTensorExp`, `TtTensorLog`, `TtTensorSin`, `TtTensorCos`, `TtTensorAbs`, `TtTensorSum`,
`TtVectorDot`, `TtTensorElement`, `TtMatrixProduct`, `TtMatrixTranspose`, `TtTensorConcat`, `TtNorm`

## Methods without an engine (D13)

Methods not in `<method-engine>` (`MmsmJax`, `MmsmJaxJit`, `MmsmOrTools`, `MmsmPetscTao`, `MmsmJena`,
`MmsmFdm`, …) fail with `no engine for <method>`.

## Libraries tried and not taken (M9, M10)

Each was tried in a program of its own, outside this component, on 2026-12-19. SmartCore was taken two days later for `tree` and
`forest`, its nodes written as the rows of a table (`MmsmReference`); the others are no dependency: nothing in the corpus or
the fixtures needs one yet. The numbers are of the machine of these tests.

| | SmartCore 0.9.1 (trees, clusters) | kiddo 6.4.0 (nearest neighbours) | parry3d-f64 0.31.1 (distances, collisions) |
| --- | --- | --- | --- |
| Licence, least Rust | Apache-2.0, 1.85 | MIT or Apache-2.0, 1.89 | Apache-2.0, none stated |
| Native libraries | none | none without its default features | none |
| Right? | After train, write, new process, read: the same classes. Held-out rows: forest 0.927, tree 0.874 (scikit-learn 1.9.0: 0.925, 0.871). k-means: the inertia of scikit-learn to 14 digits | The distances of an exhaustive search, to the last digit, for 5 to 100 000 points, on a grid with ties and on a plane | 20 000 pairs of turned boxes: within 3e-15 of an exhaustive search over edges and corners, the same answer on every contact; points and meshes within 3e-16 |
| Faster? | No kernel here does this | 8 neighbours of 1000 points: 17 times at 1000 points, 150 at 10 000, 1400 at 100 000; slower at 5 | Boxes 7 times; a mesh of 200 triangles 11 times, of 80 000 170 times |
| What speaks against | The wrong number of columns panics; columns in another order and values that are not numbers give an answer. A model is written as the private fields of the library, 0.9 MB for 50 trees: no data model could read it, and another version may not | The number of axes is fixed when it is compiled. Of points that are equally far, which one it gives is not said | A geometry of its own (shapes, poses), which the entities do not have |
| When to take it | When trees are needed: with the nodes written as records (column, threshold, branches) and the checks of 11.8 of Language.md before it predicts | When a table of more than some 1000 points is searched: up to there `cdist` and `topk` do it | When a machine's shapes are in the entities |
