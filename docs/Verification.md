# Verification

What each requirement of the plan M1–M10 is proved by. A row names the tests that prove it, what they compare, and what
stays open. **PASS**: the tests named ran and passed. **OPEN**: not done yet. **BLOCKED** and **SKIP** say why. A test
that did not run proves nothing.

Commands, from the MR Moqui root with `C=runtime/components/addon/moqui-math`:

```sh
for c in math-ir math-lang math-engines math-worker-proto math-text; do cargo test --release --manifest-path $C/crates/$c/Cargo.toml; done
python3 -m unittest discover -s $C/scripts/tests
python3 -I $C/scripts/rehearse_upgrade.py
./moq build --release --no-gpl-helper && ./moq test moqui-math --release --nobuild
```

Baseline: `7883c89`, two commits after `7187983`: 74 features passed, 12 skipped, none failed. The 12 need the worker
(docs/Worker.md), which this machine does not have: every row about LibTorch, ONNX, HiGHS and SCIP is SKIP here.

## M1 · Reliability and upgrade

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| A definition alone, a second model in another file without the source, a shared definition is not replaced | `MathPersist.spec.js` | Records before and after | PASS |
| A `MathModelData` has one owner | `MathLegacy.spec.js`, `math-ir` `closure.rs` | A direct import with both, with neither | PASS. A link with neither is stored, since a load cannot check it, and no model reads it |
| Renamed ids, two definitions with the same local names | `free_ids.rs`, `math-ir` `arbitrary_ids_…` | Same symbols and results | PASS |
| From the text, from the records, from the database without the source | `MathFromDb.spec.js` | The corpus record by record | PASS |
| After a restart, with no source anywhere: the same canonical records, the PCA of the guide, files of `float16`, `float32`, `float64` and `int64` at ±(2^53 − 1) | `rehearse_upgrade.py`, stage restart | Means (3, 6), covariance, eigenvalues (0, 12.5), the covariance rebuilt from them | PASS. A `bool` file is read in unit tests only |
| The schema and the seed of a database of the version `501b703~1` | `rehearse_upgrade.py`, stages old and upgrade | The NOT NULL refuses a link without a model before, and not after; the SQL twice; the load stores every file | PASS. Before, a second load of the seed skipped `MathSecurityData.xml`, for its grants had no fixed id. The binary is the one of today, with the old entities |
| Conversion of `ApproximatedFunctionDerivative` | `scripts/tests`, `MathLegacy.spec.js` | Values by hand; two loads; every old row in the report | PASS |
| The same from an export made with the old entities, the undo on a database, the load again | `rehearse_upgrade.py` | The records of the fixture by hand; the rows counted in SQL; the old table and the original functions untouched | PASS. Before, every row of a real export was refused: the framework names `ApproximatedFunction` `approxFunctions` there |
| The settings of sampling and of the derivation budget | `MathSampled.spec.js` (default and changed profile), `derivatives.rs`, `conf.rs` | Values by hand, invalid values named | PASS |
| Arrays by columns (`fortran_order`) | `tensor_files.rs` | The bytes `numpy.save` writes of a transpose | PASS. Before, the elements were read in the wrong places without an error |
| `int64` above 2^53 | `tensor_files.rs` | 2^53 − 1, 2^53, 2^53 + 1, + 2, both signs, the extremes | PASS: exact or refused. Before, rounded without an error |
| Truncated files, trailing bytes, sizes that are no number, a product above `usize`, dtypes not implemented | `tensor_files.rs`, `tensor.rs` | Refused | PASS |

## M2 · Composition and repetition

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| One seed on tables of two sizes: centring (MmsmReference), covariance and its eigenvalues (MmsmFaer), weights of least variance (MmsmClarabel) | `MathConnected.spec.js` | numpy, by trying every set of weights above 0: 4 × 3, and 7 × 5 with a weight at its bound, within 1e-6; a covariance that is a multiple of the identity gives equal weights | PASS |
| The same after a restart, from the records only | `rehearse_upgrade.py`, `scripts/upgrade/restart.js` | The same values, in a process that wrote nothing | PASS |
| The values between models are those computed | `MathConnected.spec.js` | The models run one by one by hand: equal digit by digit. A `replace` keeps the connections | PASS |
| Order, a branch that joins again, calls at once | `MathConnected.spec.js`, `src/connected.rs` | (x² + 1) · 2x² for six x at once: each its own value, its own runs; the shared model runs once | PASS |
| Cycle, missing symbol or model, unit, type, size, a value given twice: refused before any computation | The same | The message; no `MathModelRun` written | PASS. Units are compared, never converted. The sizes of an ODE or of a list of solutions are checked by the model that reads them |
| A failure in the middle | The same | Infeasible, and an input missing: the models after it have no run, a result of an earlier call is not used, the call closes as failed | PASS. The models run one after the other, not two branches at once |
| A block `∀` over a set whose members come with the run: one model at any depth | `crates/math-engines/tests/blocks.rs`, `MathBlocks.spec.js` | 1, 2, 17 and 1000 iterations against a loop by hand, equal digit by digit; MmsmReference and MmsmFaer against the same text with the members in its definition: the same symbols and values | PASS. 1000 layers of 5 operations take about 2.5 s |
| Two sets of their own sizes, four depths at once, a decomposition in a block, two values stepped together | The same | By hand | PASS |
| Members none, repeated, not whole, not increasing, not from the start; data of another size or twice; too many records | `blocks.rs`, `test/math/errors/block_of_the_run` | Their codes: `E002`, `E006`, `E007`, `E015`, `E003`, `E030`, `M010` | PASS. The data of a family come from the inputs or a connection, not from a `where` |
| The plan a worker keeps | | Its key has the records after the iterations are written | SKIP: no worker here |

## M3 · Sampled functions

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| The shape of a value after it is written: a list of one, a number, six axes, matrices 2 × 2 and 4 × 4 | `MathSampled.spec.js` | Values by hand | PASS. Before, a list of one was read back as a number |
| `interp`, `integrate`, `differentiate`, `smooth` in `.math` and `Transformation`: values, first to third derivative, values of any shape | `engines.rs` `reference_calculus_on_samples` | x = (0, 0.1, 0.45, 1.2, 2), y = x³: 3x², 6x, 6; spline integral 4, trapezoids; below 1e-10; MmsmReference and MmsmFaer alike | PASS. LibTorch, Clarabel and Pumpkin refuse them (`E013`) |
| The same numbers from the services, the text, the stored model, and its seed loaded again after its samples were deleted | `MathSampled.spec.js` | Equal digit by digit | PASS. The link of a stored model to a function is a record; the text has no form for it |
| The results move with the values, the points and the limits | `engines.rs` `argmin_through_samples`, `diffsol_reads_a_table_at_the_time` | Values by hand | PASS. A solver that steps over a corner of straight lines is not warned of it |
| Contradictions: rows and a tensor, abscissas repeated, partial times, indices missing or outside, matrices between other spaces, a value besides the samples | `MathSampled.spec.js`, `engines.rs` `samples_that_do_not_fit_are_refused` | Refused with their names | PASS. Before, a tensor beside rows was ignored, and an index outside a matrix was read as the next element |
| Nothing written without `persist` or the permission, nor when the third sample fails | `MathSampled.spec.js` | Rows counted | PASS |
| The function a derived one was computed from, as records | `MathSampled.spec.js` | A derivative, then its smoothing: the chain of `Transformation`s run again from the original gives the samples written | PASS. A function made from a measured derivative names it in the description only |
| The symbols of a function a model reads do not hide the model's | `MathSampled.spec.js` | A model on a derived function | PASS |

## M8 · Derivation

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| Order 170 computed, 171 refused, also from records the language did not write | `derivatives.rs`, `test/math/errors/derivative_syntax` | `e^(rate x)` at rates 1/32, 1/2, 16, 32; relative error below 1e-12 | PASS. Before, the 170th derivative of `e^(x/2)` was 0: the Taylor coefficient left the range of `f64` |
| The coefficient budget at its limit and above | `derivatives.rs` | 9 coefficients for `d⁸f/dx⁸`: 9 passes, 8 is refused | PASS |
| Gradient, Jacobian, Hessian, JVP, VJP | Below, *M8 · Derivatives* | | PASS |

## M4 · Statistics and probability

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| 1, 2, 3, 4: mean 2.5, sample variance 5/3, population variance 1.25 | `statistics.rs` `one_to_four` | By hand, also with weights of 1 | PASS |
| Quantiles by eight stated conventions | `statistics.rs` `quantiles_by_every_convention` | numpy 2.5.1 at six parts of eight values; 100 · 0.07, which rounds above 7 | PASS |
| Moments, weights, axes, covariance, correlation, histograms, windows | `statistics.rs`, `MathStatistics.spec.js` | numpy and scipy 1.18.0 within 1e-13; a stored model on tables of three sizes by hand | PASS. The weights count the observations; those of a quantile are whole numbers |
| Constants, weights of 0, one observation, no observation, missing values | `statistics.rs` `constants_single_and_missing_values` | By hand: a variance of exactly 0, not a number where there is no value, nothing left out in silence | PASS |
| Samples that are not equidistant | `statistics.rs` | x² at 0, 1, 3 by hand: 10/3 each once, 3.5 over the abscissa | PASS |
| Φ(0) = 0.5, the quantile 0.975 is 1.959963984540054 | `probability.rs` | 1e-15 | PASS |
| Thirteen distributions: density, its logarithm, both tails, inverse | `probability.rs`, `fixtures/distributions.txt` | scipy: 255 points, from 1e-40 to 1 − 1e-12, parameters up to 50 000; relative error below 1e-9 | PASS. Above 50 000 the error grows and has no test |
| Parameters and probabilities out of range | `probability.rs`, `test/math/errors/distributions` | `E014`, `M006`, `M024` | PASS |
| Replay, order of the operations, two arrays with one seed | `probability.rs`, `MathStatistics.spec.js` | The numbers of ChaCha20 written again in Python from its definition; the same digits from two engines, in three orders, and after the seed is loaded again; one seed and stream twice is refused | PASS |
| The draws follow their distribution (a statistical check, apart) | `probability.rs` `the_draws_follow_their_distribution` | 40 000 of each, distance of Kolmogorov below its 1 in 1000 limit; fixed seed | PASS |
| Tests of Welch, χ² and Fisher (one way, groups of different sizes), interval of the mean, bootstrap of a median | `test/fixtures/statistics/tests.math`, `probability.rs` | scipy and numpy within 1e-11 | PASS. The sizes of the samples are in the definitions |
| Derivatives | `statistics.rs`, `probability.rs` | Central differences; likelihoods with a known maximum | PASS. None through an incomplete gamma or beta function: refused (`E014`) |
| LibTorch, HiGHS, SCIP, ONNX | | These operations are not in their lists: `E013` | SKIP: no worker here |

## M5 · Complex numbers

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| ⅈ² = −1, products, quotients, powers, functions, reductions, shapes, `zᴴ w`, `H Hᴴ` | `complex.rs` `the_operations_are_those_of_numpy`, `test/fixtures/complex/numbers.math` | numpy 2.5.1 within 4e-15 on both engines; ⅈ² exactly | PASS |
| The cuts, a division by 0, moduli of 1e±300 | `complex.rs` `the_unit_the_cuts_and_the_ends_of_the_range` | By hand | PASS |
| Round trip of `DtComplex128` and `DtComplex64` in `.npy`, by rows and by columns | `complex.rs` `files_keep_both_parts` | The same bits; a number that overflows `complex64` is refused | PASS |
| Records, seed, results, files, values of a caller, one model into another | `MathComplex.spec.js`, `complex.rs` | By hand; the records read again | PASS |
| An engine of real numbers refuses | `complex.rs` `an_engine_of_real_numbers_refuses`, `MathComplex.spec.js` | argmin, Clarabel, Pumpkin, diffsol: `E013` before they compute | PASS. LibTorch, ONNX, HiGHS, SCIP: refused by the same function of the server, SKIP here: no worker |
| An operation that takes real numbers only, also of a complex factor of a decomposition (`max(L)` of `L ≔ chol(H)`), while a real factor is real (`max(Λ)` of `eigh`) | `test/math/errors/complex`, `complex.rs` | `M035` at the translation, `E013` from records | PASS |
| Protocol of the worker | `docs/Worker.md` | Real numbers only; a complex file is `BAD_INPUT` | Not extended: no engine there would compute them. The refusal of the file has no test |

## M5 · Signals

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| `fft`, `ifft`, `rfft`, `irfft` for N = 7, 8, 17, three normalizations | `signals.rs` `transforms_windows_and_densities_are_those_of_numpy_and_scipy` | numpy 2.5.1 within 2e-14, on both engines | PASS |
| The transform is its sum; impulse, constant, sine of a known frequency; inverse; Parseval | `signals.rs` `a_transform_is_its_sum` | The sum of N² products, N = 1, 2, 7, 8, 17, 97 | PASS |
| Even and odd length | `signals.rs` `what_does_not_fit_is_an_error_of_the_run_too`, `test/math/errors/signals` | `irfft` always wants `length`; a size that does not fit is `M007`, `E014` | PASS |
| Windows, density of power by segments, spectrogram | The first | scipy 1.18.0 `get_window`, `welch`; numpy for the spectrogram | PASS |
| Convolution and autocorrelation | The first; `a_convolution_is_fitted` | numpy; a filter found again by least squares | PASS |
| Samples at unequal steps | `signals.rs`, `MathSignals.spec.js` | `E026` until the model resamples them with `interp` | PASS. Only where the abscissas are given: a transform alone cannot know |
| A stored model on signals of any length, from its seed | `MathSignals.spec.js` | By hand | PASS |

## M6 · Graphs

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| petgraph as an adapter of `Graph` | `graph.rs`; version 0.8.3, MIT or Apache, Rust only, already used by the server | Identity, direction, weight, parallel edges and isolated vertices are kept beside it: petgraph alone does not say which of two parallel edges a path takes | PASS. Feature `graph` |
| The graph of `test/math/shortest_path.math` costs 8 | `graphs.rs` `the_shortest_path_costs_8`, `MathGraphs.spec.js` | The linear program, by s → b → a → t | PASS |
| Dijkstra, Bellman–Ford | `graphs.rs` `distances_are_those_of_floyd_and_warshall` | 400 random graphs of 1 to 7 vertices, with parallel edges, loops and edges without a direction: Floyd and Warshall written in the test, and the sum of each path | PASS |
| Cycles of negative weight, negative weights for Dijkstra | `negative_weights_and_cycles`, `MathGraphs.spec.js` | By hand; the cycle is named; one of weight 0 and one out of reach are no hindrance | PASS |
| Isolated vertices, equal paths, parallel edges | `ties_parallel_edges_and_isolated_vertices` | By hand | PASS. A* gives a path of the same weight, which can be another |
| Other names, another order | `a_new_name_or_order_changes_no_number` | The same distances, depths and counts | PASS. Which of two equal paths is given follows the ids |
| Breadth and depth first, strong components, order, cycle | `visits`, `orders_and_cycles`, `a_long_chain` | By hand; the edges checked one by one; 200 000 vertices in a row | PASS |
| A* | `a_star_finds_the_paths_of_dijkstra` | Dijkstra on 200 graphs in the plane; an edge shorter than the straight line is refused | PASS |
| Spanning forests | `forests_are_the_lightest_of_all` | Every set of edges of 120 graphs | PASS |
| Adjacency, incidence, degree, Laplacian | `matrices_and_their_identities` | L · 1 = 0, L = D − A, L = B W Bᵀ, symmetry, exactly on whole weights | PASS. Dense |
| Records: validity in time, direction not said or contradictory, weights not declared | `MathGraphs.spec.js` | By hand | PASS |
| Weights and edges without a direction in `.math` | `test/math/road_network`, `test/math/errors/graphs` | A seed written by hand | PASS |

## M7 · Sparse algebra

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| Features of the faer that is resolved | `Cargo.toml`: 0.24.4 with `std`, `linalg`, `sparse-linalg` | The crate's manifest; no native dependency; the same version as diffsol's | PASS. One faer in the server instead of two; no other test changed |
| Indices, duplicates, zeros, CSC and CSR | `linear_algebra.rs` `a_matrix_by_columns_and_by_rows` | By hand; a duplicate and a place outside are refused, a written 0 stays | PASS |
| Sparse systems | `a_sparse_system_has_the_dense_solution` | The dense solution within 1e-12 on 15 random systems of 1 to 40 rows with 1 or 3 right sides; relative residual under 1e-15 | PASS |
| A sparse matrix in a model, its records and seed | `a_model_with_a_sparse_matrix`, `test/math/sparse_grid`, `MathSparse.spec.js` | By hand; the seed from the rules of Language.md, not from the translator | PASS. One form: an array over a set of pairs |
| Memory on a growing tridiagonal | `the_memory_of_a_tridiagonal_system_grows_as_its_rows` | A counting allocator: 253, 265, 253 bytes per row at 1 000, 10 000, 100 000 rows; about 1.4 kB per row for the run of a model with its names | PASS. A matrix whose factors fill takes more |
| Singular apart from ill-conditioned | `singular_is_an_error_and_ill_conditioned_a_message`, `a_model_with_a_sparse_matrix` | Empty rows and columns, equal rows: `E023`; Hilbert of 8 (κ₁ 3.4e10) and diag(1, 1e-12): solved, with the message | PASS. A singular matrix whose pivot the rounding makes tiny and not 0 is solved, with a condition above 1e15 in the message |
| Estimate of the condition | `the_estimate_of_the_condition` | ‖A‖₁ ‖A⁻¹‖₁ computed, on random matrices | PASS. Between a third of it and all of it |
| QR with exchanges, rank, condition, general eigenvalues | `rank_condition_and_eigenvalues_are_those_of_numpy_and_scipy` | numpy 2.5.1, scipy 1.18.0 on 9 matrices of every shape and rank, and 3 with known eigenvalues | PASS |
| Indefinite matrices | `an_indefinite_matrix` | L D Lᵀ = A, the blocks of D, on matrices that `ldl` refuses too | PASS |
| Eigenvectors | `eigenvectors_of_a_general_matrix` | A W = W diag λ, norm 1, phase and order; a defective matrix too | PASS |
| Wrong shapes, wrong sets | `test/math/errors/linear_algebra`, `a_rectangular_set_of_pairs_is_no_system` | By hand | PASS |
| Sparse QR and Cholesky, iterative solvers, sparse eigenvalues | — | — | SKIP: not asked for; `E013` or no notation |

## M8 · Derivatives

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| Dual, hyper-dual numbers and jets stay | `derivatives.rs`, unchanged | Closed forms | PASS |
| The derivatives already inside the solvers | `docs/Providers.md`, Functions and their derivatives | Read in the sources | PASS. All exact, none by differences |
| Gradient, Jacobian, Hessian, J v, Jᵀ w | `array_derivatives.rs` `closed_forms`, `MathDerivatives.spec.js`, `test/math/array_derivatives` | By hand; a Jacobian of a Jacobian too | PASS |
| ⟨J v, w⟩ = ⟨v, Jᵀ w⟩ | `the_products_agree_with_the_jacobian_and_with_each_other` | 23 rules, one for each kind of operation; J v and Jᵀ w also against J | PASS |
| Symmetry of the Hessian at regular points | `a_hessian_is_symmetric_and_the_jacobian_of_the_gradient` | Itself, and the Jacobian of the gradient | PASS. Its two halves are computed apart |
| Chain, integrals, the order a solver adds | `through_an_integral_and_another_derivative`, `an_optimizer_adds_its_order` | By hand | PASS. Forward walks there |
| Pure and mixed orders, 170 and 171, the budget at its limit and beyond, from a seed too | `derivatives.rs` | Closed forms | PASS |
| Reverse mode, many inputs and one output | `the_cost_of_forward_and_backward`, `a_gradient_of_many_variables_is_read_backward` | The forward walk | PASS. Used for `gradient`, `vjp` and `hessian`: 1 ms in place of 1 s at 3000 variables; the tape within `max-tensor-bytes` |
| Rewriting the rule in symbols | — | — | SKIP: nothing computed here needs it |

## M9 · Learning

`test/fixtures/learning/learning.math`: a split of the rows, standardization, linear regression (faer), logistic regression (argmin),
principal components (faer), prediction, metrics. The oracle is `learning.py`, numpy alone, each step by another road.

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| Regression, classifier and principal components on faer and argmin | `MathLearning.spec.js` | Normal equations, Newton's method, singular values: 1e-11, 1e-8, 1e-11 | PASS |
| A split that is the same at every run | `MathLearning.spec.js`, `probability.rs` `draws_for_each_element_of_the_parameters` | Itself; 700 of 1000 rows expected, within four standard deviations | PASS |
| What was learned is apart from the algorithm: results of a run, not a `MathModelDefContent` | `MathLearning.spec.js` | The records | PASS |
| Train, write, restart, predict | `rehearse_upgrade.py`, stages upgrade and restart | The oracle, in a process that trained nothing | PASS |
| What does not fit is refused: other columns or another order, unit, type, shape, a changed model, a run that failed or stopped early, a changed file | `MathLearning.spec.js` | `E031`, and no run is recorded | PASS |
| Metrics on rows kept out of the training | `MathLearning.spec.js` | R², error, accuracy and lost variance of the oracle, on the rows kept out and on the others | PASS |
| SmartCore for trees and clusters | [Providers.md](Providers.md), *Libraries tried and not taken* | scikit-learn 1.9.0 | Tried; taken on 21 December for trees and forests, below |

## M10 · Neighbours, meshes, robots

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| kiddo, parry | [Providers.md](Providers.md), *Libraries tried and not taken* | Exhaustive search | Tried, not taken |
| Poisson on a line and on a square | `poisson.rs`, `test/fixtures/poisson/poisson.math` | A known solution at 8 to 256 and 8 to 64 steps: the error falls with the square of the step (order 2 within 0.05); one node by hand | PASS. Differences on equal steps; the caller gives the nodes and their pairs. Finite elements and volumes: not begun |
| `cavity_flow.math` | `MathFromDb.spec.js`, [Release.md](Release.md) | — | A model that is translated and stored only: no engine runs it |
| Six axes: forward, inverse, forward | `robot.rs`, `MathRobot.spec.js`, `test/fixtures/robot/six_axes.math` | Poses by Denavit and Hartenberg, the joints by the closed solution: `six_axes.py`, numpy alone | PASS |
| More than one solution | `robot.rs` `every_solution_of_the_inverse` | All 28 joint vectors of five poses, each found from a start near it | PASS. Which one is found depends on the start |
| Limits of the joints | The same | The flag of the oracle for each solution | PASS. Checked, not imposed: argmin takes no bounds here |
| Singular places: wrist, elbow, shoulder | `robot.rs` `forward`, `the_inverse_at_singular_places` | Rank 5 of the Jacobian; the pose reached within 1e-10 | PASS by the trust region. Gauss–Newton can stop there with an error |
| A place out of reach | `robot.rs` `a_place_out_of_reach` | The objective is at least the square of the distance that is missing | PASS |
| The inverse in closed form: two axes in a plane, six with a spherical wrist, each of the eight solutions asked for by its shoulder, elbow and wrist | `robot_closed.rs`, `MathRobot.spec.js`, `test/fixtures/robot/{two_axes,wrist}_{forward,inverse}.math` | Two axes by hand; six by the product of the Denavit and Hartenberg matrices, `wrist.py`, numpy alone | PASS. Angles in degrees modulo a turn, before the limits of the joints. Not compared with a controller |

## The pipeline of the release

Samples at unequal times → interpolation at equal steps → spectrum → power in three bands → principal components →
regression, five models joined by `MathModelConnection` records (`test/fixtures/pipeline/vibration.math`,
`test/MathPipeline.spec.js`). The oracle is `vibration.py`, numpy alone, each step by another road: the sum that defines the
transform, the singular values of the centred features, least squares.

| Requirement | Compared with | Result |
| --- | --- | --- |
| Several windows of observation, two lengths: 6 windows of 64 points and 9 of 128, from 96 and 192 samples | The same records for both | PASS |
| Every value between: samples at equal steps, frequencies, power, features, variances, scores | The oracle, 1e-9 of the largest value | PASS |
| The regression on Clarabel: slope, constant, objective | The oracle, 1e-6 | PASS |
| The power of each band | Half the square of the amplitude that the data were made with, 5 %: what straight lines between samples lose | PASS |
| Replay from the seed: the records of `read#MathModel` under other names, for which there never was a text | The same digits | PASS |
| Points that are not equally apart | — | PASS: `E026` before the spectrum |

## Found on the way

| Defect | Proved by | State |
| --- | --- | --- |
| `starting from` was ignored, all of it, when it did not name every unknown | `engines.rs` `argmin_through_samples` | Fixed: an unknown without a start is 0, the others keep theirs |
| An error of the model in the line search of L-BFGS was lost, and the start was returned as `Solved` | The same | Fixed: the model's error |
| argmin said `Solved` also when it stopped at its limit of iterations or of time | `engines.rs` `argmin_says_what_stopped_it` | Fixed: `IterationLimit`, `TimeLimit`, `Stalled`. `TimeLimit` has no test |
| Clarabel and Pumpkin refused `wᵀ C w`, a quadratic form they solve (`TtMatrixTranspose`, `E013`) | `engines.rs` `a_quadratic_form_of_the_unknowns` | Fixed. HiGHS and SCIP still refuse it: the worker cannot be tested here |
| A number computed by `≔` lost the unit of its `let` | `engines.rs` `a_computed_number_keeps_its_unit` | Fixed |
| Reading a text of several models took a time that grew with the square of its records | `blocks.rs`, 1000 iterations | Fixed: one pass; from 11 s to 2.5 s |
| A model with a decomposition, run without naming its outputs, always failed (`E013` for the pair `Λ V`) | `statistics.rs` `the_factors_are_outputs_when_none_is_asked` | Fixed: its factors are the outputs |
| `min` passed over a value that is not a number, `max` one with the sign bit set | `statistics.rs` `constants_single_and_missing_values` | Fixed: the result is not a number, as in torch |
| A function with one sample had the variance 0 | `sampled.rs` | Fixed: not a number |
| A matrix literal with rows of different lengths was stored, with two values at one place | `test/math/errors/matrix_rows` | Fixed: `M004` |
| An element of a matrix literal that is not a number (`[1 x]`) became 0 | `test/math/errors/matrix_elements` | Fixed: `M002` |
| A model without `solved by` could not use most functions of 8.4: faer refused them (`E013`) | `statistics.rs`, every case on both engines | Fixed: faer runs all that the reference executor runs |
| Two edges of a graph with the same ends and label became one record, and one was lost | `test/math/errors/graphs` | Fixed: `M014` |
| An edge or an attribute of a vertex that is not in `V` gave a record that points at nothing | The same | Fixed: `M003` |
| faer 0.22 panics when a sparse matrix has a zero pivot | `linear_algebra.rs` `a_model_with_a_sparse_matrix` | Fixed with 0.24.4 |
| A stored decomposition without its operand ended in an error without a code | `structure.rs` `a_broken_model_ends_in_a_result_or_a_code` | Fixed: `E010` |
| `sigmoid`, `ReLU`, `GELU` and `SiLU` of an unknown or of the variable of a derivative failed, without a code | `array_derivatives.rs` `activations` | Fixed: derived, also far from 0 |
| A set of n members given to a run took a time that grew as n² | `array_derivatives.rs`, 100 000 members | Fixed: from 20 s to less than 1 s |
| `2 · x` and `x · 2` of an array were recorded as a number | `lib.rs` (math-lang) `a_computed_array_is_recorded_with_its_own_shape` | Fixed: the array's shape |
| The results of `interp`, `integrate`, `interpolate`, `grid_sample`, `unfold`, `fold`, `embedding_bag`, `cdist` and `pdist` were recorded with the shape of the first operand | The same | Fixed: by the rule that checks their operands |
| A result with free indices (`F_{wb} ≔ Σ_{k∈K} …`) was recorded as a number, and `F` had no value | `free_indices_are_the_axes_of_the_result` | Fixed: an array over the sets of the indices |
| A formula of real numbers two steps above a complex value (`|S|²` of `S ≔ rfft(x)`) failed with `E014` | `signals.rs` `real_formulas_over_a_spectrum` | Fixed: nothing under a known value is computed again |
| A stored model with a slice (`x[:, 1:3]`) or a `split` lost its `TensorSlice`, and could not be replaced | `MathPipeline.spec.js`, `math-ir` `corpus_closures_cover_every_record` | Fixed |
| A model with a mesh could not be replaced: its vectors were deleted before it | `MathFromDb.spec.js`, every text of the corpus stored, read back and replaced | Fixed: the order of the foreign keys |
| The seed of `read#MathModel` wrote a `MathModel` before its `MathModelDef`: an empty database refused it | `math-ir` `a_seed_is_in_the_order_of_the_foreign_keys`, `MathPipeline.spec.js` | Fixed |
| An array that is declared and then computed is linked to its definition twice, as an input and as an output | `lib.rs` (math-lang) `an_array_declared_then_computed_is_one_output` | Fixed: one record and the output link, with the unit of its `let` |
| `F_{wb} ≔ …` defined `F` for its own line only: later lines did not know `F` | `lib.rs` (math-lang) `free_indices_are_the_axes_of_the_result` | Fixed |
| An element before parentheses, `g_n (a − b)`, was read as a call of a function `g_n` | The same | Fixed: a product, as the rule says |
| A number declared in ℤ and then computed was recorded as a decimal | `engines.rs` `a_computed_number_keeps_its_type` | Fixed |
| A title of a definition longer than 63 characters ends in an error of the database that names another record | `title_too_long.math` | Fixed: `MathModelDef.modelName` is `text-medium` (255 characters, 22 December 2026); `M023` before the database above that |
| Gauss–Newton on residuals that reach 0 goes on at the last digit up to its limit of iterations, when `ArgminTolCost` is the default 1e-20 | `six_axes.math`, `equilibria.math` without a tolerance of their own (`robot.rs`, `MathRobot.spec.js`) | Fixed: its own `ArgminGaussNewtonTol`, 1e-14 on the norm |
| An integral in an integral whose integrand has a factor of the outer variable alone was wrong, without an error: `∫_0^1 ∫_0^1 x² y dy dx` gave 9.1e-6, not 1/6 | `formulas.rs` `what_depends_on_the_outer_variable_is_computed_again_inside` | Fixed: what reads the outer variable inside the inner integral is computed again |
| `P (1 + i)^n` with `P` a number was (P (1 + i))^n: the power took the factor before the parentheses | `formulas.rs` `a_column_by_a_row_…`, `textbook.rs` | Fixed |
| `u vᵀ` of two vectors was their scalar product | The same | Fixed: the matrix of the products |
| `A²` and `\|A\|` of a square matrix were those of the elements, where a book means the matrix product and the determinant | `formulas.rs` `a_square_matrix_has_its_power_its_determinant_and_its_identity` | Fixed: first `M036`, now the power of the matrix and the determinant (21 December 2026) |
| `x_{k+1}` was read as the name `x_k1` | `textbook.rs` | Fixed: the element `x[k+1]` |
| An element of a matrix, `A[i, j]`, ran on the engines and was refused by `run#MathModel` (`E017`, role TotIndex repeated), three formulas of the books among them | `MathCases.spec.js`; every model that a test of the engines translates now goes through the check of the server too (`tests/common.rs` `structured`) | Fixed: one index for each axis |
| `λ^n (a + b)` with `n` a name was λ^(n (a + b)), without an error | `formulas.rs` `parentheses_after_a_power_are_a_factor` | Fixed: the parentheses are a factor, unless the exponent is a declared function |

## Formulas of books (19 December 2026)

Formulas of calculus, geometry, algebra and research papers, written as printed, with the values worked out apart in Python. What was
added to each: the declaration of its symbols, and `≔` where `=` defines. The second and the third group were written before
they were run, and measured once, before any change made for them.

| Group | Formulas | Before the notation of Language.md 2.5 | First run after it | Now |
| --- | --- | --- | --- | --- |
| 1, used to find what was missing | 84 | 20 (24%) | 64 (76%) | 76 (90%) |
| 2, not seen before | 74 | 17 (23%) | 59 (80%) | 71 (96%) |
| 3, not seen before, after the changes for group 2 | 40 | — | 36 (90%) | 39 (98%) |

All in `test/textbook/formulas.txt`, run by `textbook.rs`, but the Kronecker product, which `⊗` gives in another arrangement. Four of
the refusals are `M036`, with the two ways to write the formula. The formulas are of one author, in characters and not in LaTeX: the
share says what the notation covers, not what any book holds.

| Requirement | Test | Result |
| --- | --- | --- |
| Sums and products over whole numbers, nested, in and around integrals, derived forward and backward | `formulas.rs` | PASS |
| Determinant of order 5 against the sum over the permutations, its derivative at a singular matrix against the cofactors | `formulas.rs` | PASS |
| A model is read with the basis, the metric and the origin of its frames; `replace=true` leaves them | `MathFrames.spec.js`, `math-ir` `a_frame_is_read_with_its_basis_metric_origin_and_parent` | PASS |
| A released definition is not replaced, its changes are in the audit log | `MathFrames.spec.js` | PASS |

## The cases of the architecture (19 December 2026)

The models of `docs/Architecture.md`, on the engines and from the database. The reactors are problem M8.3 of a book on process
control; the golden of 69 records and the samples were written before the translator ran on the source.

| Requirement | Test | Result |
| --- | --- | --- |
| The source gives the 69 records written apart | `math-lang` `positive_corpus_matches_goldens` | PASS |
| One definition, two reactors: each model has its own nine coefficients and its poles | `cases.rs` `one_definition_gives_the_poles_of_both_reactors`, `MathCases.spec.js` | PASS |
| The two coefficients that differ, by SQL on the tables | `MathCases.spec.js` | PASS |
| Poles and zero are the same in other coordinates of the state | `cases.rs` `the_poles_and_the_zero_do_not_depend_on_the_coordinates` | PASS |
| The response to a step against a matrix exponential, within 1e-7 | `cases.rs` `the_step_response_…`, `MathCases.spec.js` | PASS |
| Every steady state of both reactors at four jacket temperatures against a bracketing search, with its poles | `cases.rs` `a_steady_state_depends_on_where_the_search_begins` | PASS |
| From both sides of the unstable state the equations in time end at the two stable ones | `cases.rs` `near_the_unstable_state_…` | PASS |
| The matrices and the poles from noisy records against numpy and scipy | `cases.rs` `the_records_of_a_reactor_…` | PASS |
| The laws of a finite operation, the frames, the holes of a figure, a Markov chain, by hand | `cases.rs`, `MathCases.spec.js` | PASS |

## Trainings (20 December 2026)

The oracle is PyTorch 2.15.0 (CPU, float64): `test/fixtures/training/training.py` writes the same losses with the layers and the
losses of `torch.nn` and trains them with `torch.optim`. It does not read moqui-math. Container tests: `podman/test-worker.sh`.

| Requirement | Test | Result |
| --- | --- | --- |
| Coefficients, loss and number of steps as PyTorch's, within 1e-10: Sgd with momentum and weight decay on all the data; Adam on batches in the order of the seed, the last one smaller; AdamW on batches in the order of the data, a loss that is a sum | `libtorch_protocol.rs` `the_trainings_are_those_of_pytorch` | PASS |
| The same seed gives the same numbers, another seed or order gives others; a start can be drawn; a start from 0 is said | `libtorch_protocol.rs` `the_start_and_the_order_of_a_training` | PASS |
| A bound, a whole unknown, a constraint, a loss that is not one number, an unknown without effect, a loss that is not finite are refused with their code | `libtorch_protocol.rs` `what_a_training_refuses` | PASS |
| `over` and `starting from x = s` in the records; `M037` | `math-lang` `a_training_names_its_examples_and_its_start` | PASS |
| A recorded training, its `MathModelPerf`, a model that predicts with it: the loss again from its probabilities | `MathTraining.spec.js` | PASS |
| Ten steps and ten more from the earlier run are twenty | `MathTraining.spec.js` | PASS |
| A formula before the objective names its unknowns, and is an output: argmin and Clarabel against the normal equations | `engines.rs` `a_formula_before_the_objective_names_its_unknowns` | PASS |
| argmin and Pumpkin did not give the computed symbols asked for | the same test | Fixed |
| `starting from x = (1, 2, 3)` was left out without a word, and the search began at 0 | `engines.rs` `an_unknown_starts_from_the_value_of_a_symbol` | Fixed: refused, `M037`; a symbol gives the values |
| The worker did not compile with the crates it is built from, since the image of 17 December | `podman/test-worker.sh`, all its tests | Fixed |
| An error of the worker's engines lost its code on the way to the server | `MathTraining.spec.js`, `E032` in `MathModelRun.errors` | Fixed |

### Losses, dropout, limits of the worker

The oracle of the losses is `torch.nn.functional` 2.15.0 (`test/fixtures/training/losses.py`), value and gradient.

| Requirement | Test | Result |
| --- | --- | --- |
| `mse_loss`, `l1_loss`, `binary_cross_entropy_with_logits`, `cross_entropy` (positions, probabilities, weights, smoothing, a vector, three axes), each with every reduction: value and gradient within 1e-13 | `math-engines` `losses.rs` `the_losses_are_those_of_torch` | PASS |
| LibTorch gives what the reference gives | worker, `libtorch.rs`, `LOSS_OPS` | PASS |
| A loss as the objective of argmin, against its closed form | `losses.rs` `argmin_takes_a_loss_as_its_objective` | PASS |
| A training with dropout, positions and smoothing as PyTorch's, within 1e-10 | `libtorch_protocol.rs` `dropout_is_that_of_pytorch` | PASS |
| Dropout is the operand itself in every other run; argmin refuses it | `losses.rs` `dropout_drops_in_a_training_only` | PASS |
| `N × 1` against `N`, a missing operand, a wrong reduction, a class that is not there | `math-lang` `a_loss_compares_two_operands_of_its_shapes`; `losses.rs` `what_a_loss_refuses_at_the_run` | PASS |
| The same training through the server | `MathTraining.spec.js` | PASS |
| `/etc/passwd`, a TCP connection, a run directory outside of the run root are refused by the kernel | `worker_security.rs` | PASS |
| A run past its time left its container computing: the launcher was killed, the worker in it was not | `worker_supervisor.rs` `a_run_past_its_time_leaves_no_container_that_computes` | Fixed |
| An array past the memory given is an error, one within it runs | `worker_security.rs` `an_array_larger_than_the_memory_given_is_an_error` | PASS |

### The learning rate over the epochs, the curve of a training

The oracle is PyTorch 2.15.0: `training.py` steps `StepLR`, `CosineAnnealingLR` and `ExponentialLR` after each epoch,
`ReduceLROnPlateau` after each epoch with its loss, `OneCycleLR` after each step, clips the gradient by value and by norm
before each step, and computes the loss on all the rows after each epoch.

| Requirement | Test | Result |
| --- | --- | --- |
| Coefficients and loss as PyTorch's within 1e-10 with the rates of `Step` (Sgd, batches), `Cosine` (Adam, all the rows), `Exponential` (AdamW, batches in order) | `libtorch_protocol.rs` `the_trainings_are_those_of_pytorch` | PASS |
| The curve of every training, dropout included: the loss after each epoch within 1e-10, its rate within 1e-13 of it, the last loss the objective | `libtorch_protocol.rs` `same_curve` | PASS |
| An error of one epoch in `Step` is seen | the same test, with `epoch / s` in place of `(epoch − 1) / s` | Seen, 0.25 on `U` |
| Coefficients, loss and curve as PyTorch's within 1e-10 with `Plateau` (Adam; patience, threshold, cooldown and floor all reached: five cuts down to 0.002), `OneCycle` (Adam, its β₁ cycled, 30 steps over 10 epochs) and `OneCycle` with Sgd, its momentum cycled and the gradient held to a norm of 0.25 | `libtorch_protocol.rs` `the_trainings_are_those_of_pytorch` (`plateau`, `onecycle`, `clipped`) | PASS |
| Each element of the gradient held within ±0.05 (Adam) as `clip_grad_value_` | the same test (`clamped`) | PASS |
| The clipping is seen: without it PyTorch ends at another loss (0.6409 for 0.6319 by norm, 0.26743 for 0.26683 by element), far beyond 1e-10 | `training.py` run without `clip_norm` and `clip_value` | Seen |
| The cases of `training.py` before these are the same to the last digit after its loop read the rate before each step | `training.json` before and after, compared | Same |
| The schedule a choice and its numbers within their bounds, `M029` otherwise | `math-lang` `a_training_names_its_examples_and_its_start` | PASS |
| A recorded run keeps its curve as an `ApproximatedFunction` linked by a `MathModelData` of the run; another model reads its losses, rates and epochs | `MathTraining.spec.js` | PASS |
| The curve linked by `MathModelRun.approximatedFunctionId` broke the foreign key to `Trajectory`, and with it the store of every training | `MathTraining.spec.js`, before it was kept | Fixed: linked by `MathModelData`, and the relationship of the field made one to `ApproximatedFunction` |
| The server could not read the curve: built with `arbitrary_precision`, its numbers inside the answer were not `f64` | `math-worker-proto` `a_training_answer_keeps_its_measures_and_its_curve`, with that feature in its tests | Fixed |

## The exponential of a matrix, complex systems (20 December 2026)

The oracle is scipy 1.18.1 and numpy 2.5.5 (`test/fixtures/expm/expm.py`): `expm`, `solve`, `lstsq`, `inv`.

| Requirement | Test | Result |
| --- | --- | --- |
| `expm` as scipy's for the degrees 3, 5, 7, 9 and 13, with and without squarings, real and complex: within 1e-13 of the largest element (2.5e-14 at most) | `math-engines` `matrix_exponential.rs` `the_exponential_is_that_of_scipy` | PASS |
| A wrong coefficient of degree 13 is seen | the same test, with 181 in place of 182 | Seen, 1.1e-12 |
| A rotation is e^{θ J}; e^A e^{−A} = I | `matrix_exponential.rs` `the_exponential_keeps_its_identities` | PASS |
| `A \ B` (square, vector, least squares, real A with complex B) and `A⁻¹` of complex numbers as numpy's, within 1e-13 | `matrix_exponential.rs` `complex_systems_are_those_of_numpy` | PASS |
| `e^A`, `e^{A t} v` as on paper; `exp(A)`, a vector, a matrix that is not square and one over two sets element by element | `formulas.rs` `e_to_a_square_matrix_is_the_exponential_of_the_matrix` | PASS |
| `e^{…}` had the shape of `e`, a number: `e^{A t} v` was a product element by element | the same test | Fixed |
| A matrix that is not square, a singular complex system, e^A past the largest number are refused; `A†` of complex numbers was refused until 22 December 2026, and of a matrix of rank 1 it is now Aᴴ/‖A‖²_F, by hand | `matrix_exponential.rs` `what_they_refuse` | PASS |
| Through the server, by hand: a quarter turn, e^{ⅈπ} = −1, z from A z = y, A⁻¹ | `MathComplex.spec.js` | PASS |

## Trees, forests, boosting and k-means (21 December 2026)

The oracle is scikit-learn 1.10.0 (`test/fixtures/trees/trees.py`), on data where every node has one best division: `unique` there finds
the gains by itself.

| Requirement | Test | Result |
| --- | --- | --- |
| A tree by Gini index, entropy and squared error is node by node that of scikit-learn, its thresholds equal and its probabilities within 1e-15; its predictions on 400 rows it did not see too | `math-engines` `trees.rs` `the_trees_are_those_of_scikit_learn` | PASS |
| A forest of 100 trees, for classes and for numbers, scores on rows it did not see within 4 standard deviations of the mean of 30 forests of scikit-learn; one seed, one forest | `trees.rs` `a_forest_scores_as_those_of_scikit_learn` | PASS |
| k-means from given centres within 1e-12; from drawn ones the least sum of squares, for 5 seeds; the unit of the data and equal rows change nothing | `trees.rs` `the_centres_are_those_of_scikit_learn` | PASS |
| `tree`, `forest`, `predict`, `predict_proba`, `kmeans` in formulas, checked by hand | `trees.rs` `trees_and_centres_are_written_as_formulas` | PASS |
| `y` in ℤ holds classes, in ℝ numbers, a written criterion wins, and the record says which | `trees.rs` `whole_numbers_are_classes` | PASS |
| Classes outside 1 to K, a table that is not a tree, probabilities of numbers: `E014`; shapes: `M007`, `M024` | `trees.rs` `what_cannot_be_learnt_is_an_error`, `test/math/errors/learning.math` | PASS |
| The table of a tree and of a forest stored by a run, read by another model | `MathTrees.spec.js` | PASS |
| Gradient boosting of numbers (30 steps), of two classes (20) and of three (10) against scikit-learn's `GradientBoostingRegressor` and `GradientBoostingClassifier` (`test/fixtures/trees/boost.py`, data where the tree of every step has one best division at each node): start, predictions, probabilities and importances on 400 rows it did not see within 1e-12 | `trees.rs` `boosting_is_that_of_scikit_learn` | PASS |
| The importance of each column of a tree by Gini index, entropy and squared error within 1e-12 of scikit-learn's `feature_importances_`; that of a forest the mean of its trees' and adding up to 1; a division on a column X does not have: `E014` | `trees.rs` `importances_are_those_of_scikit_learn` | PASS |
| `boost`, `importance` in formulas, checked by hand (the table of two steps, its sum, one step of Newton for two classes); the decrease of a division in column 6 of the table | `trees.rs` `boosting_and_importance_are_written_as_formulas`, `trees_and_centres_are_written_as_formulas` | PASS |
| One class, a class without rows, a rate of 0, probabilities of numbers, a start of the wrong class: `E014` | `trees.rs` `what_cannot_be_learnt_is_an_error` | PASS |
| A boosting stored by a run, read by another model: the probabilities and importances of scikit-learn within 1e-12 | `MathTrees.spec.js` | PASS |

## Formulas of four printed books (21 December 2026)

Seventy-eight formulas of a book of analysis, one of linear algebra, one of statistical learning and one of numerical analysis, written as
printed. Two gave a wrong number without a word, and are mended here; what else the language refuses is in `Language.md` 2.5.

| Requirement | Test | Result |
| --- | --- | --- |
| `x_k(1 − x_k)` in a sum is the element times the parentheses. It was the whole vector | `test/textbook/formulas.txt` b01–b03 | PASS |
| `Σ_{i∈N} y_i` with N = {1, 3} takes the positions 1 and 3. It took them all | b04, b05, b07 | PASS |
| The indices of a definition `≔` are checked against the axes as those of a constraint | b06; a free index stays one of the elements defined, `engines.rs` `argmin_and_the_reference_read_data_at_the_tuples` | PASS |
| The seventy-eight formulas are a fixed exam: each as printed, with its value from numpy and scipy, or the refusal the user decided (`lim`, `Σ^∞`, `∬_D`, recurrences, `f_x`, `f⁽ᵏ⁾`, names of a dialect, braces, round brackets) and those still beyond the language (`c_{ij} ≔ …`, `|φ'(t)|` of a vector, an equation for another method, `(A|b)`, `div`) | `test/textbook/formulas.txt` exam | PASS: 53 values, 25 refusals; before 28 values |
| `A²`, `A^{−2}`, `A⁰` of a square matrix are powers of the matrix, `|A|` and `|Σ|^{1/2}` the determinant (they were `M036`) | exam C09, I11; l06, hl16, tl08 (values by hand); n01, n11 | PASS |
| `I`, `I_2`, `λI` beside a square matrix are its identity, `TtMatrixIdentity` | exam C08, D11; n06, n12; `identity_alone.math` | PASS |
| `p ± q` is the vector of both readings, all the signs together | exam D02; n02 | PASS |
| `max_i e`, `min_i e` over the axis read at i; of a computed vector its largest element | exam D03, D14 | PASS |
| `max{f(x) : 0 ≤ x ≤ 1}`, `sup`, `inf` over an interval by 2000 steps and the golden section; over a set by its members | exam F02, F30; n03, n04 | PASS |
| `Π_{j=1, j≠i}^n`, `Σ_{j≠i}` leave out the term at `j = i` | exam D12; n05 | PASS |
| `I(y ≠ ŷ)` is the indicator, `C(n, k)` and `binom(n, k)` the binomial coefficient of a real n | exam I12, F16, F11; n08 | PASS |
| The dots stand for a sum or a product: the general term from two terms and the last one, or an arithmetic progression; otherwise `M036`. The product is one factor: `/k!` divides it | exam F10, I04; n07, n10; `dots_without_term.math` | PASS |
| `R²`, `S²` defined by the definition are names; `x̄`, `ȳ` are means; `n` not declared is the length read by its sums, the same in all | exam I05, D06, I01, I03; n13 | PASS |
| `f_k(x) ≔ …` is a function of k and x, `f_3(2)` its value; of an index over a set it is refused, not a vector of values | exam F01, D09, I10; n09 | PASS |
| `a₁₁a₂₂` of a declared `A`, `t_i` with `let i = 1`, and `β₁x_i` (it was two readings, `x_` a name) are elements and products | exam C07, D12, I13 | PASS |
| `min_{β₀, β₁} …` takes the domains of the `let` that declares them | exam I13 | PASS |
| Forty-five formulas never run before (norms, interpolation, quadrature, least squares, statistics, analysis), written before the run with values from numpy and scipy: 39 right at the first run | `test/textbook/formulas.txt` new | PASS: 44 values, 1 refusal |
| `(f(x + h) − f(x − h))/2h` gave the quotient times h without a word: a number after `/` with a name against it is `M036`, as `1/2πσ` | new Q05 | PASS |
| The argument of `f(x) ≔ …` that no `let` declares is a real number; one that `let x = 1` gives keeps its value outside | new P02, Q01–Q04, A04, A05 | PASS |

## Heat maps and fields in the charts (21 December 2026)

Each specification is checked against the published schema of Vega-Lite v5.23. None has been looked at in a viewer yet.

| Requirement | Test | Result |
| --- | --- | --- |
| A function of two variables over its intervals and over given points, the first variable across | `math-engines` `charts.rs` `a_function_of_two_variables_is_a_heat_map` | PASS |
| A matrix as it is written, with the members of its sets; two hues around 0 for values of both signs | `charts.rs` `a_matrix_is_a_heat_map_as_it_is_written` | PASS |
| A field over an interval, of degree 1 and 2, and in time within the limit of the cells | `charts.rs` `a_field_over_an_interval`, `a_field_in_time_is_drawn_over_time_and_place` | PASS |
| A field over the plane: the triangles cover the domain, in its proportions, with the exact values of a linear field; the last instant | `charts.rs` `a_field_of_the_plane_is_its_triangles` | PASS |
| What has no chart says why | `charts.rs` `what_is_not_drawn_says_why` | PASS |
| The specification of a run and the three columns stored | `MathCharts.spec.js` | PASS |

## Filters (21 December 2026)

The oracle is scipy 1.18.1 (`test/fixtures/filters/filters.py`): `butter`, `cheby1`, `firwin`, `sosfilt`, `sosfiltfilt`, `lfilter`, `filtfilt`, `freqz`.

| Requirement | Test | Result |
| --- | --- | --- |
| 60 filters of Butterworth and Chebyshev, orders 1 to 7, the four kinds: response, signal once and there and back | `math-engines` `filters.rs` `the_filters_are_those_of_scipy` | PASS, within 1e-9; 1e-6 at 1/4000 of the rate |
| 33 finite sums by a window | the same | PASS, within 1e-12 |
| A filter of order 1 at a quarter of the rate, a finite sum over the rows of a matrix, the gain 1/√2 at the frequency | `filters.rs` `small_filters_by_hand` | PASS |
| The kind left out is that of the number of frequencies, and the record says it | `filters.rs` `a_kind_left_out_is_that_of_its_frequencies`, `test/math/signal_filters.math` | PASS |
| A derivative through the filtered signal | `filters.rs` `a_derivative_goes_through_a_filter` | PASS |
| Orders, frequencies, bands, rates and ripples that are none; a signal too short: `E014`; a missing `rate`, `ripple` or end of the band, shapes: `M024`, `M007` | `filters.rs` `what_is_no_filter_is_an_error`, `test/math/errors/filters.math` | PASS |
| The signal of a run through a filter; the filter that a run gave used by another model | `MathFilters.spec.js` | PASS |

## Hypothesis tests (21 December 2026)

The oracle is scipy 1.18.1 (`test/fixtures/hypothesis/hypothesis.py`); Holm, Hochberg and Hommel, which scipy does not have, are written there from their
definitions.

| Requirement | Test | Result |
| --- | --- | --- |
| The fifteen tests with their alternatives, equal values, exact and normal p-values, p-values down to 1e-68 | `math-engines` `hypothesis.rs` `the_tests_are_those_of_scipy` | PASS, within 1e-9 of the value; 1e-6 for `shapiro` and `tukey` |
| `t p ν ≔ t_test(x, y)` gives each name its result, checked by hand; the vector behind them is not a result of the model | `hypothesis.rs` `a_test_gives_its_results_a_name_each`, `test/math/hypothesis_tests.math` | PASS |
| One column with the group of each value gives the same as the samples apart | `hypothesis.rs` `one_column_with_its_groups_is_the_samples` | PASS |
| The correction of Yates never goes past 0; a sample of any unit has the same normality | `the_tests_are_those_of_scipy` (`chi2_even`), `the_unit_of_the_data_changes_no_test_of_shape` | PASS. The crate alone fails both |
| Equal values, samples too small, wrong counts and groups: not a number, or `E014`; shapes `M007`, operands `M024` | `hypothesis.rs` `equal_values_are_no_panic`, `what_cannot_be_tested_is_an_error`, `test/math/errors/tests.math` | PASS |
| Samples from the inputs of a run, with the groups of a column | `MathHypothesis.spec.js` | PASS |
| `anova2` of two factors, unbalanced (3 × 2 levels, 2 to 5 values a pair), by the three types of sums of squares, with and without the interaction, within 1e-9 of an oracle written in numpy by other roads (the effects of a QR decomposition for type 1, Wald tests for types 2 and 3: `test/fixtures/hypothesis/factors.py`); a balanced design whose three types are one and equal to the sums of the textbook; one value a pair without the interaction; type 3 within 1e-9 of anofox-statistics' `two_way_anova` too; names take the rows | `hypothesis.rs` `two_factors_are_those_of_the_oracle` | PASS |
| The intervals of Tukey of four samples at 0.95 and 0.9 within 1e-9 of scipy's `tukey_hsd(…).confidence_interval`, the diagonal included; one column with its groups the same | `hypothesis.rs` `tukey_intervals_are_those_of_scipy` | PASS |
| The quantile of the studentized range found from `ptukey` by halving: `qtukey` alone stops at 1e-4 | the same test, within 1e-9 | PASS |
| A pair of levels without a value, a factor of one level, no degree of freedom left, a level that is not a whole number: `E014` | `hypothesis.rs` `what_two_factors_refuse` | PASS |
| Two factors and the intervals of Tukey through `run#MathModel` | `MathHypothesis.spec.js` | PASS |

## Weak forms on a mesh (21 December 2026)

The oracle is scikit-fem 12.0.2 (`test/fixtures/fem/fem.py`) on the same irregular meshes, with coefficients that are polynomials, so that both
integrate exactly; and solutions known by hand on the meshes the engine makes.

| Requirement | Test | Result |
| --- | --- | --- |
| Heat with transport, reaction, a flux, a Robin condition and a value that varies, P₁ and P₂: the values at every node, a value at a point, an integral, the flux through the boundary | `math-engines` `fem.rs` `a_scalar_field_on_an_irregular_mesh_is_that_of_scikit_fem` | PASS, 1e-10 |
| Elasticity in the plane with one component given, and its energy | `fem.rs` `a_field_of_displacements_is_that_of_scikit_fem` | PASS, 1e-10 |
| Stokes, P₂ and P₁, as one equation and as two | `fem.rs` `a_fluid_and_its_pressure_are_those_of_scikit_fem` | PASS, 1e-10 |
| Tetrahedra with P₁ and P₂, elasticity in space; a line | `fem.rs` `fields_in_space_…`, `a_field_on_a_line_…` | PASS, 1e-10 |
| The error falls as h² with P₁ and h³ with P₂ | `fem.rs` `the_error_falls_with_the_cells_as_it_should` | PASS |
| A polynomial of the space is found to the rounding on each mesh the engine makes, in 1, 2 and 3 dimensions | `fem.rs` `a_polynomial_of_the_space_is_found_exactly` | PASS |
| The rules are exact for the monomials of their degree up to 12; a box is filled once, its boundary closes; the functions are 1 at their node | `mesh.rs`, unit tests | PASS |
| A coefficient that jumps, a field given by another run, vectors of points, `max(u)` | `fem.rs` | PASS |
| Not linear, singular, a term without a test function, an empty part, a flat cell, a point outside: `E023`, `E033` | `fem.rs` `what_is_not_a_linear_form_with_a_solution_is_refused` | PASS |
| What does not fit is `M038`, one message for each | `test/math/errors/weak_forms.math`, `fields.math` | PASS |
| The records are those of 8.15 | `test/math/heated_rod.expected.xml`, written by hand | PASS |
| `t(x, y) ≔ (x, 1)` was taken for a number where it was used | `fem.rs`, the traction of the elastic case | Fixed: only a function whose value is a number is applied element by element |
| Through the server, from the text and from the database, and the field of a run as a datum of another | `MathFem.spec.js` | PASS |
| A field found by a run was refused as a datum of another (`E031 … is not a result`) | `MathFem.spec.js` `a field that a run found is a datum of another model` | Fixed: the fields a weak form finds are results |
| Domains with corners and holes: a polynomial of the space is exact on an L with a round hole and one given by data, with the length and the flux of each line `∂D`, `∂Q` | `fem.rs` `a_domain_with_holes_has_the_exact_solution_and_its_lines` | PASS |
| A ring against ln(r/b)/ln(a/b) and the flux 2π/ln(b/a), with the error in h² | `fem.rs` `a_ring_has_the_solution_of_the_book` | PASS |
| The triangles cover the domain and nothing else, no angle under 25°, none too large, Euler's number, the same mesh each time | `outline.rs` unit tests | PASS |
| Lines that touch, cross or repeat, holes outside, sizes that are not positive, meshes too large | `outline.rs`, `fem.rs` `a_domain_that_cannot_be_is_refused_at_the_run`, `errors/domains.math` | PASS |
| Time: heat with transport and a wave with friction on an irregular mesh against `scipy.linalg.expm` of the matrices of scikit-fem | `fem.rs` `fields_in_time_are_those_of_the_exponential` | PASS: 1e-3 at the tolerance 1e-5, 2e-6 at 1e-8 |
| A source, a value on the boundary and a coefficient that change with the time; outputs at every time | `fem.rs` `a_field_that_follows_its_source_and_its_boundary` | PASS: error 1.8e-5 at 1e-5, under 5e-8 at 1e-8 |
| Stokes in time: the pressure, which has no derivative, is of order 1 in the step (1.6e-3 at 1e-5, 2e-4 at 1e-8) and has a value at the start | `fem.rs` `a_pressure_follows_the_velocity` | PASS |
| A start that is missing, at another time, of what is not a field; three derivatives; a form that is not linear | `fem.rs` `a_start_that_is_missing_…`, `errors/starts.math` | PASS |
| The records of `∂²u/∂t²` and of its two starts | `vibration.math` against the records written by hand | PASS |
| `at` before `t =` was read as `a t` where a symbol `a` is declared | `fem.rs`, Stokes in time | Fixed: the three words are one |
| In time through the server, from the text and from the database | `MathFem.spec.js` | PASS |
| The records of a plate with a hole | `holed_plate.math` against the records written by hand | PASS |

## Decompositions and functions of complex matrices (22 December 2026)

The oracle is numpy and scipy of `localhost/sci-oracle` (`test/fixtures/complex/decompositions.py`, LAPACK): it gives the values
that do not depend on a choice of phases; the factors that do are checked by what they must be.

| Requirement | Test | Result |
| --- | --- | --- |
| `chol`, L and D of `ldl`, Λ of `eigh`, Σ of `svd`, `rank`, `cond`, `A†`, `eigvals`, `eigvecs` (scaled as 8.4 says), `A \ b` of complex matrices as numpy's, within 1e-12 | `math-engines` `complex.rs` `decompositions_of_complex_matrices` | PASS |
| \|R\| of `qr`, the pivots P and \|R\| of `qrp` as LAPACK's | the same test | PASS |
| U Σ Vᴴ = M, L U = A, Q R = M, Qᴴ Q = I, Q R P = M, L D Lᴴ = N with D Hermitian (Bunch–Kaufman of an indefinite N), V Λ Vᴴ = H, Vᴴ V = I, L of `lu` a unit lower triangular matrix in another order with \|lᵢⱼ\| ≤ 1, within 1e-12 | the same test | PASS |
| Σ, Λ, D of `ldl` and P are real records; the others complex | the same test | PASS |
| A matrix that is not Hermitian (also by its diagonal) given to `chol` is `E023` | `complex.rs` `what_complex_decompositions_refuse_and_say` | PASS |
| The condition of a complex system is estimated and said: a Hilbert matrix of order 8 times phases, κ₁ = 3.387e10 (numpy) | the same test | PASS: "3e10" |
| `Vᴴ` as the name of the third result of `svd`, read as one name after it | `complex.rs`, `MathComplex.spec.js` | PASS |
| Through the server, by hand: L of `chol`, the eigenvalues 3 ∓ √5, rank, condition, V Λ Vᴴ = H | `MathComplex.spec.js` | PASS |

## Several symbols on one chart (22 December 2026)

docs/Usage.md, Several symbols on one chart. The values are by hand; each specification is checked against the Vega-Lite
v5.23.0 schema. The categorical palette of the seed (`VizPaletteColorScheme`) passes the checks of the `dataviz` validator on a
white surface (lightness, chroma, separation for colour-blind readers ΔE 11.8 at worst, 20.5 for the others); four colours are
below 3:1 against the surface, which the legend, the tooltips and the stored table make up for.

| Requirement | Test | Result |
| --- | --- | --- |
| Two functions over one interval: a series each in the order written, the palette's first two colours, the names and the unit on the axes, the stored table of three columns | `math-engines` `charts.rs` `several_symbols_are_the_series_of_one_chart` | PASS |
| Two vectors over one set: points named by its members, in the order of the set | the same test | PASS |
| Two states of one unit on one chart, `x, y (m)`; of two units refused, naming the two charts to draw | `charts.rs` `states_share_a_chart_when_their_values_share_a_unit` | PASS |
| A function with a vector, variables of two units, two sets, a heat map, an empty name, 9 symbols, an undeclared one: refused with the two symbols named | `charts.rs` `what_cannot_share_a_chart_says_why` | PASS |
| Through the server: the specification, the stored table `[6,3]` of a recorded run, a refusal | `MathCharts.spec.js` | PASS |

## Weak forms that are not linear (22 December 2026)

Language.md 8.15, Equations that are not linear. The oracle is the solution known by hand: the error must fall as h^{p+1}, as
for a linear form, on r and 2 r cells.

| Requirement | Test | Result |
| --- | --- | --- |
| −((1 + u²) u′)′ = f with u = sin πx: the order of the error is 2 for P₁ and 3 for P₂, within 0.1 | `math-engines` `fem.rs` `a_diffusion_that_grows_with_the_field_has_the_solution_of_the_book` | PASS |
| Scherk's minimal surface (a root and a division of the unknowns): the order of the error is 2 for P₁ and 3 for P₂, within 0.1 | `fem.rs` `a_minimal_surface_is_that_of_scherk` | PASS: 9 steps for P₂ on 32 × 32, the first ones halved |
| A whole Newton step from the values of the boundary and 0 inside made the residual larger and diverged on 16 × 16 | the same test | Fixed: a line search halves the step |
| Not converged within `FemNewtonSteps`, a test function inside a function, a product of two test functions, a form not linear in time, a derivative of 0 at the start | `fem.rs` `what_newton_does_not_finish_is_said`, `what_is_not_a_linear_form_with_a_solution_is_refused` | PASS: `E034`, `E033`, `E033`, `E033`, `E023` |
| `∫ u² v = ∫ v` and `∫ eᵘ v = ∫ v` were refused as not linear | the same tests | Changed: the second is solved (u = 0 within 1e-15), the first is singular at the start u = 0 |
| Through the server: u = x of a conductivity 1 + u², exact at the nodes within 1e-10 | `MathFem.spec.js` | PASS |
| Through the server, the refusal in the user's language took `∫ u² v = ∫ v` as not linear | `MathFem.spec.js` | Changed: `∫ eᵛ = ∫ u v`, not linear in v |

## Charts as a viewer draws them (22 December 2026)

docs/Usage.md, Charts. Until now the specifications were checked against the Vega-Lite schema only. The chart tests now
write each specification to a directory when `MATH_CHART_DUMP` names one; each was compiled by Vega-Lite 6.5.0 and Vega
6.4.3 to SVG and drawn by a headless Chrome, and the 17 pictures were looked at. Four faults were seen that the schema
cannot see, and are fixed with a test each:

| Requirement | Test | Status |
|---|---|---|
| A field equal everywhere up to rounding (2 ± 10⁻¹⁴) is drawn in one colour, from 1 to 3, and not with the rounding spread over the whole hue | `charts.rs` `a_field_of_the_plane_is_its_triangles` | PASS |
| The triangles of a field of the plane have a legend of their colours: fill and stroke alike, which Vega-Lite merges, where a hidden stroke legend hid both | `charts.rs` `a_field_of_the_plane_is_its_triangles` | PASS |
| A heat map has no grid lines over its cells | `charts.rs` `a_matrix_is_a_heat_map_as_it_is_written`, `a_field_of_the_plane_is_its_triangles` | PASS |
| Names and numbers of positions are written across the axis up to 12 characters, slanted at 45 degrees beyond, also for several series | `charts.rs` `the_elements_of_a_vector_by_the_names_of_its_set`, `several_symbols_are_the_series_of_one_chart` | PASS |

## Titles of definitions up to 255 characters (22 December 2026)

`MathModelDef.modelName` is `text-medium`, 255 characters, as Igor approved on 22 December 2026.

| Requirement | Test | Status |
|---|---|---|
| A title of 255 characters is stored and read back whole | `MathFromDb.spec.js` "a title of 255 characters …" | PASS |
| A title of 258 characters is `M023` before the database, with the limit 255 | `test/math/errors/title_too_long.math` | PASS |

## Solids of a domain of the plane along a height (22 December 2026)

Language.md 8.15, `Ω = S × [a, b]` and `tetrahedra(Ω; size = h)`, the scope Igor chose on 22 December 2026 (an extrusion,
not a mesher of any solid). The expected values are by hand: areas and lengths of the plane domain times the height, a
harmonic polynomial, the logarithm between two cylinders.

| Requirement | Test | Status |
|---|---|---|
| The prisms of an L with a hole, cut in three tetrahedra, fill the solid: volume area × height, none flat, and a boundary of the two faces and the sides only (a side cut in two ways by two prisms would leave triangles inside; with the rule removed the test fails) | `outline.rs` `a_domain_of_the_plane_along_a_height_is_filled_by_tetrahedra` | PASS |
| A harmonic polynomial of degree 2 on a plate with a disk and a polygon as holes is found by P₂ (error² < 1e-20); volume, the sides `∂Q`, `∂S`, `∂D` and the top have the measures by hand; the flux through the top is that of ∂g/∂z; the fluxes add up | `fem.rs` `a_plate_with_holes_along_a_height_has_the_exact_solution_and_its_sides` | PASS |
| Between two cylinders at 1 and 0, with no flux through the faces: the error of P₁ falls as h² (order in 1.7–2.3) and the energy is H 2π/ln 4 within 0.5 % | `fem.rs` `a_tube_has_the_solution_of_the_book` | PASS |
| A height from 1 to 0, a mesh over max-tensor-bytes: refused at the run; a rectangle along a height is a box, with its cells | `fem.rs` `a_solid_that_cannot_be_is_refused` | PASS |
| `tetrahedra(Ω; cells = …)` and `triangles(Ω; size = …)` of a solid, a height with a unit: `M038` | `test/math/errors/domains.math` | PASS |
| `S × [0, H]` was read as S times a matrix `[0, H]` | the same | Fixed: after `×` a bracket with a comma is an interval |
| Through the server: u = x + 2y + 3z exact at the nodes within 1e-10, a mesh `MtTetrahedral` whose topology has the height | `MathFem.spec.js` | PASS |

## An outside review checked again (22 December 2026)

An outside review of revision `05dded5` named eleven defects (MM-01 … MM-11). Each was checked again on the code of
22 December 2026; those still there were fixed, each with a test that failed before the fix. The expected values are by
hand.

| Requirement | Test | Status |
|---|---|---|
| MM-01. A member is its name as written: `001`, `01` and `1` are three members, and a run trained on `01, 02, 03` does not take `1, 2, 3`; a member given as a number past 2⁵³ is `E006`; a list of names given to an array is its numbers | `MathLearning.spec.js` "the members of a set are names …" | PASS |
| MM-02. Members given as numbers are checked against those of the run as names are (`1, 2, 3` against `3, 2, 1` is `E031`); an axis whose members one side does not know is `E031`, where it was passed over | the same | PASS |
| MM-03. The `modelHash` of a run is that of its model's closure: a run from the text of two models is taken after the other model changed | the same | PASS |
| MM-04. An observation of weight 0 counts for nothing whatever its value and its place: mean, variance, moments, median, covariance and correlation of (10²⁰, 1, 2) with weights (0, 1, 1) in every order, also with 10²⁰⁰ and the largest number | `statistics.rs` `an_observation_of_weight_zero_counts_for_nothing` | PASS (the variance was 0) |
| MM-05. `softmax`, `log_softmax` and `cross_entropy` of two equal scores are ½, −ln 2 and ln 2 for scores 0, 10¹², 10¹⁶, ±10³⁰⁰ | `losses.rs` `scores_and_norms_far_from_one` | PASS (at 10¹⁶ the probabilities were 1 and 1) |
| MM-06. A `y` in 𝔹 has the classes 0 and 1 for whoever writes and reads them (option a, Igor, 22 December 2026): tree, forest and boosting predict 0 and 1, the columns of the probabilities are 0 and 1, the leaves have the threshold −1, and the tree is the one of the classes 1 and 2 with its values one less; a class out of 0 to N − 1 is `E014` with the classes as written | `trees.rs` `the_classes_of_a_boolean_are_zero_and_one`, `what_cannot_be_learnt_is_an_error` | PASS (it was `E014`) |
| MM-07. ‖(3, −4) s‖ and ‖diag(3, 4) s‖_F are 5 s for s = 10²⁰⁰ and 10⁻²⁰⁰, where the squares are beyond the numbers | `losses.rs` `scores_and_norms_far_from_one` | PASS (they were ∞ and 0) |
| MM-08. The quantiles of (−10³⁰⁸, 10³⁰⁸) are −5·10³⁰⁷, 0 and 5·10³⁰⁷ | `statistics.rs` `a_quantile_between_the_largest_numbers` | PASS (they were ∞) |
| MM-09. The canonical form writes numbers once only in the fields that hold numbers: `enumCode` `007` is not `7`; the table of those fields is the one of entity/MathEntities.xml | `math-ir` `a_code_is_not_a_number`, `the_numeric_fields_are_those_of_the_entities` | PASS |
| MM-10. The status of the solver is the field `MathModelRun.solverStatusEnumId` (option a, Igor, 22 December 2026), of the type `MathSolverStatus`, whose members are the statuses of the engines; a run that only evaluates has none; a run with an objective and no status is not complete | `connected.rs` `the_statuses_are_those_of_the_seed`, `only_an_answer_goes_on`; `MathLearning.spec.js` "a learned value that does not fit …" (`MssIterationLimit`, `MssSolved`, none) | PASS |
| MM-11. A data file beyond `max-tensor-bytes` is refused by its size before it is read, and never more than the limit is read | `contents.rs` `a_file_beyond_the_limit_is_not_read` | PASS |

## Candle provider, training, and `moqui-device` integration (F0–F11, 23 December 2026)

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| F0 / R1. Scaled 2-norm & Frobenius at 1e±200, explicit `NoVec2`/`NoVec1`/`NoVecInf`, `var` with `N - correction <= 0` | `candle.rs` `candle_scaled_norm_variance_and_r10_training_edge_cases` | Analytical values (`5·s`, `7·s`, `4·s`, `NaN`) | PASS |
| F0 / R2. Owned closure isolation (`m_a` float32 vs `m_b` tagged `DevCuda`), no silent GPU→CPU fallback | `candle.rs` `candle_provider_refuses_unavailable_gpu_and_runs_float32_closure_r2` | `E013` on unavailable backends; f32 vs f64 rounding | PASS |
| F0 / R10. Plateau on maximization (cuts LR only after stalling), boolean `cross_entropy` mini-batch `{1, 1}`, SGD `10+10` vs continuous `20` and Adam weights-only warm start | `candle.rs` `candle_scaled_norm_variance_and_r10_training_edge_cases`, `worker/src/training.rs` | Continuous trajectory & curve assertions | PASS |
| F2. Executable coverage manifest (`94 / 94` distinct `MmsmCandle` ops, `115 / 115` IR-representable symbols `verified_cpu`, `27` `blocked_no_dsl_op`, `7` `excluded_inference_only`), 1-to-1 check against dispatcher `match` arms, negative tampered-manifest test | `candle.rs` `candle_executes_every_declared_operation_against_oracle`, `providers_doc.rs` | `ReferenceProvider` (`<= 1e-9`) or analytical oracle | PASS. Physical CUDA/Metal/Vulkan `0 / 115` (`BLOCKED`: CPU-only host) |
| F3. Catalog-driven training classification (`optionValue="training"`) with no hardcoded engine IDs, shared `Engine*` / `LibTorch*` aliases, conflict `M029` / `E022` | `candle.rs` `f3_training_classification_and_setting_aliases_without_hardcoded_ids`, `math-lang` unit tests | Brand-new `MmsmCustomGradTraining` in catalog only | PASS |
| F4–F6. `CandleProvider` & `CandleTraining` parity with PyTorch oracle (`regression`, `classifier`, `cosine`, `exponential`, `plateau`, `clamped`), `net_candle` 50 epochs / 150 steps, single SGD step, minimal causal decoder (0-based embedding, 1-based positional target `E019` on `0`) | `candle.rs` `candle_training_matches_pytorch_oracle_across_optimizers_and_schedules_f5_f6`, `candle_net_fixture_single_sgd_step_and_causal_decoder_f6` | `test/fixtures/training/training.json` (`< 1e-10` loss, `< 1e-13` lr) | PASS |
| F7–F8. Protected `resourceDescriptor` contract (`resource-assignment-service`), post-commit `SECA` synchronization, the device held through `Device.statusId` (`DbsStandstill` → `DbsRun` → back, `DbsErrorStop` after a failed restore until `reconcile#ComputeDevice`) under its `for_update(true)` row lock, `DbsRun` check on `DrtWrite`, `ack_without_update` fault simulation | `moqui-math/src/services.rs`, `moqui-device/src/compute.rs`, `Compute.js`, `ComputeDemo.secas.xml` | Code contract and simulated driver state | PASS |
| F9. Physical GPU execution (CUDA / Metal / Vulkan) | `CandleBackend::to_device()` | Unavailable GPU refused with `E013` | BLOCKED (CPU-only host) |

## A second outside review checked again (23 December 2026)

A review of revisions `b71855f` (moqui-math) and `4acce02` (moqui-device) was checked again on the code of 23 December
2026, after the commits `12d7d59`, `d3868b3`, `846633f` and `7c54dac`. Most of its points those commits had fixed (the
resource reaches Candle, the restore after a failure and its check, the lock of the reservation and its concurrent test,
the tree of rules, the manifest checked against the dispatcher and the tests, the kinds of norm, the correction of the
variance, the training settings from the seed). What was still wrong was fixed, with a test that failed before; the
expected values are by hand.

| Requirement | Test | Status |
|---|---|---|
| A target of `cross_entropy` in 𝔹 holds the classes 0 and 1 in every engine, as a `y` in 𝔹 of a tree (MM-06): the reference executor refused 0, Candle took it, LibTorch refused it | `losses.rs` `the_target_of_a_boolean_is_zero_and_one`; `candle.rs` `candle_reads_a_boolean_target_as_the_reference_executor`; worker `every_operation_matches_the_reference` (`c₇`) | PASS |
| Candle takes `GeluApproximate`, `EluAlpha`, `LeakyReluNegativeSlope`, `SortDescending` and `LayerNormEpsilon` from the seed, as the reference executor, and refuses an operation whose setting has no default; its own numbers were those of the seed, so no value changes | `candle.rs` `candle_executes_every_declared_operation_against_oracle` | PASS |
| The training settings of an engine are told by the seed: an engine trains when one of its methods has the option value `training`, not by a list of engine ids in the compiler | `candle.rs` `f3_training_classification_and_setting_aliases_without_hardcoded_ids` | PASS |
| Every message of Candle and of its training has its Italian row (103 were missing) | the check of `mr-l10n` | PASS |
| The suite runs whole: the Candle fixture `test/fixtures/candle/net.math` defined `Net`, the name of the definition of MathTraining, whose four trainings were then refused (`replace not possible`); it is now `CandleNet` | `MathTraining.spec.js`, `MathCandle.spec.js` in one run | PASS |

## Definitions made of definitions, and a device held by its status (23 December 2026)

A definition is made of other definitions through `MathModelDefComposition`, as a product of its parts through
`ProductAssoc` ([Language.md](Language.md), 11.9); the catalog of patterns is a set of definitions of type
`MmtDesignPattern`. In moqui-device the reservation of a device and the audit of a preparation were two entities that
told again what `Device` holds: they are gone, and a preparation holds the device by its status. The expected values are
by hand.

| Requirement | Test | Status |
|---|---|---|
| The bill of a composed definition lists its parts in order, each occurrence apart (two encoders of one definition), with its path and depth, and goes down through the parts of the parts; a definition that implements a pattern names it | `MathComposition.spec.js` *bill* | PASS |
| Where-used lists the definitions that hold a part, at every level | `MathComposition.spec.js` *where used* | PASS |
| A composition is refused with E035 when it makes a cycle (the cycle named), holds the definition itself, takes a pattern as a part, implements a definition that is not a pattern, repeats a role in one definition, or names a definition that does not exist | `MathComposition.spec.js` *refused* | PASS |
| A composition counts only between `fromDate` and `thruDate` | `MathComposition.spec.js` *dates* | PASS |
| The seed holds the catalog of patterns, each with its title and description, translated | `MathComposition.spec.js` *catalog*; the check of `mr-l10n` | PASS |
| A preparation holds a device by its status: `DbsStandstill` → `DbsRun` with the rule set of the preparation → back to its status and rule set, after a success and after a failure | `ComputePrep.spec.js` (moqui-device), first, third, sixth and seventh features | PASS |
| Of two concurrent claims of one device, one takes it and the other finds it busy (`DEVICE_BUSY`), under the lock of the `Device` row | `ComputePrep.spec.js` *Only one of two concurrent transactions claims a device* | PASS |
| A device whose restore failed stays in `DbsErrorStop`: a claim is refused (`DEVICE_RESTORE_FAILED`), no synchronization reaches it, and only `reconcile#ComputeDevice` with a note puts it back at standstill; a device at standstill is not reconciled | `ComputePrep.spec.js` *A device whose restore failed stays in error stop* | PASS |

## Candle runs every operation of LibTorch (23 December 2026)

Candle ran 94 of the 158 operations of the provider list; LibTorch ran 64 that Candle did not. Each of them now runs in
Candle: with Candle operations where Candle has them, otherwise by a *host step* with its own derivative
([Providers.md](Providers.md), `MmsmCandle`). The oracle is the reference executor, which the worker tests check against
PyTorch; the tolerance is 1e-12.

| Requirement | Test | Status |
|---|---|---|
| Candle runs the 154 operations of LibTorch, and its list of operations and the arms of its dispatcher are one to one | `candle.rs` `candle_executes_every_declared_operation_against_oracle` (operations and arms); `providers_doc.rs` | PASS |
| The elementary and binary functions, the logical and bit operations, the product, `any`, `topk` and `nonzero` give the numbers of the reference executor | `candle.rs` block 8 (40 outputs) | PASS |
| The moves and writes (reflection and circular padding, index fill, copy and put, scatter with each reduction, select, slice and diagonal scatter, diagonal and band extraction, blocks) give the numbers of the reference executor | `candle.rs` block 9 (17 outputs) | PASS |
| The windows (3-D convolution, max, average and adaptive pooling in 1, 2 and 3 dimensions, unfold, fold, grid sample, embedding bag, `cdist`, `pdist`) give the numbers of the reference executor | `candle.rs` block 10 (24 outputs) | PASS |
| The derivative of each host step equals the central differences of its values | `candle_host.rs` tests of `Elementary`, `Atan2` and `Product` | PASS |
| A bit operation on the result of a comparison is logical, in Candle as in the reference executor: the model view tells a boolean also from comparisons, logical operations, `isnan`, `isinf`, and `where` or bit operations of booleans | `candle.rs` block 8 (`bitwise_not` of `A > 0`) | PASS |
| Instance norm, with and without γ and β, runs in Candle with the numbers of the reference executor | `candle.rs` block 10 (`r23`, `r24`) | PASS |
| The coverage documents say 158 of 158 and 154 of 154 | `ProviderCoverage.md`, `provider-coverage.json`, checked by the coverage test | PASS |

## The operators of Candle without a name in the language, first part (23 December 2026)

Thirteen functions of Candle had no operator in `.math`. Twelve are new operators — `selu`, `mish`, `hard_sigmoid`,
`prelu`, `swiglu`, `logsumexp`, `argsort`, `stack`, `roll`, `one_hot`, `nll_loss`, `huber_loss` — and `unfold` of Candle is
the `windows` operator the language had already ([Language.md](Language.md)). Each runs in the reference executor, the
gradient engines, Candle and LibTorch. The values by hand are in `named_ops.rs`; Candle is checked against the reference
executor at 1e-12, and LibTorch against the reference executor by the worker test.

| Requirement | Test | Status |
|---|---|---|
| SELU, Mish and hard sigmoid give the values by hand, with their derivatives, also at ±800 and at the corners of hard sigmoid | `named_ops.rs` `the_activations_and_their_derivatives` | PASS |
| PReLU takes one slope or one per channel, the second axis; swiglu is silu of the first half of the last axis times the second half | `named_ops.rs` `prelu_and_swiglu` | PASS |
| `logsumexp` keeps its digits for large values, gives −∞ when every element is −∞, and its gradient is the softmax | `named_ops.rs` `logsumexp_keeps_its_digits` | PASS |
| `argsort` gives 1-based stable positions, in both orders; `stack` adds an axis; `roll` moves cyclically, with and without `dims`; `one_hot` reads classes from 1, or 0 and 1 in 𝔹 | `named_ops.rs` `argsort_stack_roll_and_one_hot` | PASS |
| `nll_loss` reads positions and weights as `cross_entropy`, and `cross_entropy` equals `nll_loss` of `log_softmax`; `huber_loss` is quadratic within δ and linear outside, with the gradients by hand | `named_ops.rs` `nll_and_huber_losses` | PASS |
| An odd last axis of swiglu (M007), a PReLU weight of the wrong shape or stack operands of different shapes (M004), a target that is not a class (E019) and δ not above 0 (E014) are refused | `named_ops.rs` `what_they_refuse` | PASS |
| Candle runs the thirteen with the numbers of the reference executor | `candle.rs` block 11 (25 outputs) | PASS |
| LibTorch runs the thirteen with the numbers of the reference executor | `worker` `every_operation_matches_the_reference` (named operations) | PASS |
| The coverage documents say 128 functions of Candle verified, 14 still without an operator, 7 for inference only, 167 of 167 operations of LibTorch also in Candle | `ProviderCoverage.md`, `provider-coverage.json`, checked by the coverage test | PASS |

## The operators of Candle without a name in the language, second part (23 December 2026)

Nine more functions of Candle have an operator: `zeros`, `ones` and `full` are `full`; `arange` and `arange_step` are
`arange`; `meshgrid`; `to_dtype`; and `rand` and `randn` are the `random` the language had, which Candle and LibTorch now
run with the draws of the reference executor ([Language.md](Language.md)). The values by hand are in `named_ops.rs`;
Candle is checked against the reference executor at 1e-12, and LibTorch against it by the worker test.

| Requirement | Test | Status |
|---|---|---|
| `zeros`, `ones` and `full` give arrays of the shape written, `full` with its derivative through the number; `arange` counts up, down and by 1, b left out; `meshgrid` gives the grids of `"ij"` and of `"xy"` | `named_ops.rs` `arrays_of_known_numbers_and_grids` | PASS |
| `to_dtype` rounds to F32, F16 and BF16 to the nearest with ties to even, from the value already rounded to F32, with overflow and numbers below the smallest of F16, and toward zero to the integers; the derivative is 1 through a floating type and 0 through an integer type; a value outside U8, or not a number, is `E014` | `named_ops.rs` `to_dtype_rounds_to_each_type`, against roundings computed apart (Python's `struct`, BF16 by hand) | PASS |
| Lengths of 0, an `arange` without numbers or of step 0 (M007), `full` of a vector and `meshgrid` of a matrix (M004), `meshgrid` with one name or with more names than vectors, `to_dtype` without `dtype` (M024, M007) are refused | `named_ops.rs` `what_they_refuse` | PASS |
| Candle runs the four, and `random` with the draws of the reference executor, also with parameters for each element and with a stream; with three vectors `"xy"` swaps only the first two axes, as numpy and torch, where Candle's own `meshgrid` reverses them all | `candle.rs` block 12 | PASS |
| The derivative through a parameter of a draw reaches the training of Candle: the minimum over μ of Σ (μ + zᵢ − 3)² is 3 − mean(z) to 1e-6 | `candle.rs` (`Drawn`) | PASS |
| LibTorch runs the four and `random` with the numbers of the reference executor | `worker` `every_operation_matches_the_reference` (arrays) | PASS |
| The negative check of the coverage manifest finds a symbol claimed verified under an operation that no test executes; before, it changed the first entry, and passed only while that entry was blocked | `candle.rs` (tampered and moved manifests) | PASS |
| The coverage documents say 137 functions of Candle verified, 5 still without an operator, 7 for inference only, 172 of 172 operations of LibTorch also in Candle | `ProviderCoverage.md`, `provider-coverage.json`, checked by the coverage test | PASS |

## The operators of Candle without a name in the language, third part (23 December 2026)

Two more functions of Candle have an operator: `conv_transpose1d` and `conv_transpose2d`, with `conv_transpose3d` beside
them as in LibTorch ([Language.md](Language.md)). Candle's own functions run when they can: no derivative is asked for,
the settings are the same on every axis, and `conv_transpose2d` has one group. In every other case the same table and
product of matrices as `conv3d` runs, which keeps the derivative. The values by hand are in `named_ops.rs`; Candle is
checked against the reference executor at 1e-12, and LibTorch against it by the worker test.

| Requirement | Test | Status |
|---|---|---|
| The transposed convolutions give the values by hand with stride, padding, `output_padding`, dilation, bias, groups and two output channels, in 1, 2 and 3 spatial axes, with the length (L−1)s − 2p + d(K−1) + q + 1; the derivative through the kernel is the sum of the inputs it meets | `named_ops.rs` `transposed_convolutions_by_hand` | PASS |
| A kernel of the wrong rank or for other channels, channels not divided by `groups`, `output_padding` not less than the stride or the dilation, and an output of no elements are refused (M007) | `named_ops.rs` `what_they_refuse` | PASS |
| Candle gives the reference values both through its own functions and through the table, with groups, different settings per axis and three spatial axes | `candle.rs` block 13 | PASS |
| The derivative through a transposed convolution reaches the training of Candle: the kernel that produced the data, [2, −1], is found again to 1e-9 | `candle.rs` (`Fitted`) | PASS |
| LibTorch runs the three with the numbers of the reference executor | `worker` `every_operation_matches_the_reference` (transposed) | PASS |
| The coverage documents say 139 functions of Candle verified, 3 still without an operator, 7 for inference only, 175 of 175 operations of LibTorch also in Candle | `ProviderCoverage.md`, `provider-coverage.json`, checked by the coverage test | PASS |

## The operators of Candle without a name in the language, fourth part (23 December 2026)

The last three functions of Candle have an operator: `lstm` and `gru` are Candle's own `LSTM` and `GRU`, fed with the
weights of the model, and `gumbel_softmax` is softmax((x + g) / τ) with the draws of `random` ([Language.md](Language.md)).
Candle's own `gumbel_softmax` gives only the argmax, from a generator of its own that no run can repeat: the argmax of
`hard = 1` is that sample, with repeatable draws. The values by hand come from a plain Python script of torch's
formulas; Candle is checked against the reference executor at 1e-12, and LibTorch, through its `lstm_cell` and
`gru_cell`, by the worker test.

| Requirement | Test | Status |
|---|---|---|
| `lstm` gives the hidden and, with `output = "cell"`, the cell states of the script, with and without biases and starting states; `gru` too, with `b_U` inside the reset product (the biases swapped give other values) and a batch with a state for each sequence; the derivative through x matches central differences of the script to 1e-8 | `named_ops.rs` `recurrent_layers_by_hand` | PASS |
| `gumbel_softmax` is softmax((x − ln E) / τ) with E the draws of `random(s; distribution = exponential(1))` of the same seed and stream, run apart; `hard = 1` is one-hot at the largest element, and its derivative is the one of the soft value | `named_ops.rs` `gumbel_softmax_from_the_draws_of_random` | PASS |
| A W or a U of another shape, a missing U (M024), `output = "cell"` or a `cell` in `gru`, `temperature = 0` (M007) and a `gumbel_softmax` without seed (M024) are refused | `named_ops.rs` `what_they_refuse` | PASS |
| Candle gives the reference values through its LSTM and GRU, with biases, starting states for a sequence and for a batch, the cell states, and the Gumbel softmax soft and hard along either axis | `candle.rs` block 14 | PASS |
| The derivative reaches the training of Candle through its LSTM (the bias of known states is found again to 1e-6) and through the Gumbel softmax (softmax(θ + g) = q to 1e-6) | `candle.rs` (`Learned`, `Tilted`) | PASS |
| LibTorch runs the three with the numbers of the reference executor | `worker` `every_operation_matches_the_reference` (recurrent) | PASS |
| A plan of Candle runs on a thread with a stack of 256 MiB: a frame of its evaluation is about half a MiB in a build without optimization, and four levels of operands overflowed the 2 MiB of a thread | `candle.rs` `f3_training_classification_and_setting_aliases_without_hardcoded_ids` | PASS |
| The feature `candle` builds alone: it brings `probability`, whose generator `random` and `gumbel_softmax` use | `cargo check --no-default-features --features candle` | PASS |
| The coverage documents say 142 functions of Candle verified, none without an operator, 7 for inference only, 178 of 178 operations of LibTorch also in Candle | `ProviderCoverage.md`, `provider-coverage.json`, checked by the coverage test | PASS |

## The gated delta rule (23 December 2026)

`gated_delta_net` is the one fused kernel of the Candle fork whose rule the language could not write with its other
operators: a recurrence over the tokens that keeps a D×D state for each value head ([Language.md](Language.md), Gated
delta rule). The values by hand come from a plain Python script of the rule; Candle is checked against the reference
executor at 1e-12 in F64, where it builds the rule from its operations, and its fused kernel, used only in an F32 run
with no training and no operand that tracks a derivative, at 2e-5; LibTorch runs the same rule by the worker test.

| Requirement | Test | Status |
|---|---|---|
| `gated_delta_net` gives the outputs and, with `output = "state"`, the final states of the script, with key heads shared by several value heads, a starting state, the sigmoid gate and a given scale; the derivative through q matches central differences to 1e-8 | `named_ops.rs` `gated_delta_rule_by_hand` | PASS |
| Value heads not a multiple of the key heads, a weight of another width, `eps = 0` and `output = "cell"` (M007), and a missing weight (M024) are refused | `named_ops.rs` `what_they_refuse` | PASS |
| Candle in F64 gives the reference values; in F32 it runs the fused kernel `candle_nn::gated_delta_net::gated_delta_net`, names it in the messages of the run, and stays within 2e-5 of the reference | `candle.rs` block 15 | PASS |
| In training the plain rule is used and the derivative reaches the weights: the weight of known outputs is found again to 1e-6 | `candle.rs` (`FittedRule`) | PASS |
| LibTorch runs the rule with the numbers of the reference executor | `worker` `every_operation_matches_the_reference` (recurrent) | PASS |
| The coverage documents say 143 functions of Candle verified, 6 for inference only, 179 of 179 operations of LibTorch also in Candle | `ProviderCoverage.md`, `provider-coverage.json`, checked by the coverage test | PASS |

## The fused kernels of the fork (23 December 2026)

The language writes compositions, never kernels ([Language.md](Language.md), Fused kernels): Candle runs four of them
as one fused kernel of its fork in an F32 run that does not train, and the operations otherwise. The oracle is the
reference executor: Candle in F64 at 1e-12, its fused kernels in F32 within the rounding of 32 bits.

| Requirement | Test | Status |
|---|---|---|
| `SiLU(g) ⊙ u`, written in one expression and through a symbol of its own on the other side, runs as `silu_mul`; `softmax(topk(x; k = 3))` as `topk_softmax`; `mean(X ⊙ σ(G); dim = 2)` as `hc_mix`; `Attention` without a mask, of rank 3 and of rank 2 with a scale, as `flash_attn`; each is named in the messages of the F32 run and is within 2e-6 of the reference | `candle.rs` block 16 | PASS |
| The smallest of `topk` and a mean along another axis are not the kernels' and run as written, within 2e-6 of the reference | `candle.rs` block 16 | PASS |
| An F64 run uses no fused kernel and gives the reference values at 1e-12 | `candle.rs` block 16 (`run_parity`, messages) | PASS |
| The 26 fused kernels of the fork are listed, each with its composition and its use: the operator `gated_delta_net`, four recognized, the others run as written with the reason; 146 functions of Candle verified, 3 for inference only | `ProviderCoverage.md`, `provider-coverage.json` (`fused_kernels`), checked by the coverage test | PASS |

## The accelerators: an NVIDIA driver and runs on a device when one is present (23 December 2026)

A GPU is read and written by the driver its `DeviceRequest`s name in `runServiceName`: `run#ComputeRequest` simulates
one for tests, `run#NvidiaRequest` (moqui-device) drives an NVIDIA GPU through `nvidia-smi`, NVML's own command, found
by the `uuid` of its `PhysicalDevice`. Both share one request flow: a write goes only to a device a preparation holds,
within the power limit bounds the accelerator itself reports. This host has no GPU: the driver is checked against a
fake `nvidia-smi` that answers as the real one does, and the tests on real hardware run only where it is present.

| Requirement | Test | Status |
|---|---|---|
| A reading of `nvidia-smi` gives the power limit, memory in bytes, temperature, use and the power limit bounds; a value the GPU does not report is none, and a query of it is refused with its name | moqui-device `compute::tests::nvidia_smi_readings_are_parsed_with_memory_in_bytes` | PASS |
| Through a fake `nvidia-smi`: the discovery gives the name and ordinal, the reading its values, the bounds those reported, the write sets the limit; the refusal of a write and an unknown GPU come back with the words of `nvidia-smi` | moqui-device `compute::tests::nvidia_gpu_through_a_fake_nvidia_smi` | PASS |
| A call that does not end within `nvidia-smi-timeout-ms` is killed and refused; a missing program is refused | moqui-device `compute::tests::a_command_that_does_not_end_is_killed` | PASS |
| Through the server, an NVIDIA request on a machine without that GPU is an error naming `nvidia-smi`, never the simulated values; a device without a `PhysicalDevice` uuid is refused | `ComputePrep.spec.js` (NVIDIA request) | PASS |
| The simulated driver keeps its flow: preparations, restoration, the refusal of a write to a device not held | `ComputePrep.spec.js` | PASS |
| A first NVIDIA GPU, where present, is read for real | moqui-device `compute::tests::a_real_nvidia_gpu_is_read_when_present` | NOT RUN (no NVIDIA GPU on this host: the test returns without reading) |
| The checks of a model on an accelerator, in inference and in a training against the reference executor, pass on the CPU in F32 | `candle.rs` `candle_runs_on_an_accelerator_when_present` | PASS (CPU) |
| The same model on each accelerator present (CUDA, Metal, Vulkan, as built) | `candle.rs` `candle_runs_on_an_accelerator_when_present` | NOT RUN (no accelerator, and no GPU feature built, on this host) |
| A backend built without its feature is refused with `E013`; one built with it gives its device or `E013`, never the CPU | `candle.rs` `candle_provider_refuses_unavailable_gpu_and_runs_float32_closure_r2` | PASS |
| The Vulkan backend builds only where `glslc` compiles its shaders; this host has none | `cargo check --features candle-vulkan` | BLOCKED (no `glslc`) |

## A third outside review checked (23 December 2026)

An outside review of `616f0b4` (moqui-math) and `e57997f` (moqui-device) reported faults, each checked on the code
before it was changed. The true ones are corrected, each with a test that fails without the correction.

| Requirement | Test | Status |
|---|---|---|
| Two links that make a cycle from tomorrow are refused today; two that never hold at the same time are written; a role is refused when another component holds it at any time the new link holds, and written when the two follow each other; a link whose `thruDate` is not after its `fromDate` is refused (Language.md 11.9 rules 3, 4) | `MathComposition.spec.js` (over every time) | PASS |
| The links from a released definition are not added, ended or moved; a link to it from a draft is written (rule 5) | `MathComposition.spec.js` (released) | PASS |
| A cycle written past the service is refused by the bill with its path, not read without end | `MathComposition.spec.js` (past the service) | PASS |
| A parameter changed by two rules (220 → 180 → 160 W) goes back to 220 W and is verified against 220 W, the value before the first rule, not against 180 W | moqui-device `ComputePrep.spec.js` (two rules) | PASS |
| A rule with `runDevice` N does not call the device; with a model to run the preparation is refused, without one the rule is listed in `skippedRules` | moqui-device `ComputePrep.spec.js` (runDevice N) | PASS |
| `run#PreparedMathModel` runs a `MathModel` instance (`mathModelId`), as `run#MathModel` does: it takes no `mathModelDefId` | moqui-device `ComputeServices.xml` | PASS |
| An integer input of an ONNX graph out of the range of its type, a boolean input other than 0 and 1 and a `float` input that is infinite in 32 bits are refused, never saturated | `worker` `onnx::input_tests::inputs_out_of_their_type_are_refused_not_saturated` | PASS |
| The loss of an epoch in a training of Candle keeps no graph of the derivative | `candle.rs` (trainings, unchanged results) | PASS |
| The checks on real GPUs that did not run are marked NOT RUN, not PASS | this file | PASS |

## The claim of a device, the uuid of a GPU and the memory of the loss of an epoch (23 December 2026)

Igor's answers to the third review: a fencing token on `Device` (option b), the CUDA GPU found by its uuid, the loss
of an epoch left on all the examples with a check of its memory first.

| Requirement | Test | Status |
|---|---|---|
| Each claim and each reconciliation takes the next `Device.claimGeneration`; after A claims, an operator reconciles and B claims, the late release, twin restore, synchronization and device write of A are refused (`DEVICE_CLAIM_STALE`), the device stays held by B and its twin unchanged; a write without a generation is refused | moqui-device `ComputePrep.spec.js` (fencing token) | PASS |
| Requests to one device run one at a time in the driver, and each is checked against the claim right before it goes to the device | moqui-device `compute.rs` `run_with` (per-device lock) | Code contract |
| A CUDA resource is opened at the ordinal of its uuid among the GPUs this process sees: another order of the runtime, two GPUs of the same model, a stale configured ordinal, `CUDA_VISIBLE_DEVICES` showing one GPU, a hidden GPU (refused, naming the visibility), a uuid on no GPU (refused), a partition by its `MIG-` uuid, the old `MIG-GPU-…/gi/ci` form (refused), no uuid (refused) | `candle.rs` `a_cuda_gpu_is_found_by_its_uuid_not_by_its_ordinal` (simulated machines) | PASS |
| The listing of the GPUs by the CUDA runtime (`cuda_visible_gpus`, `cuDeviceGetUuid` of cudarc 0.19.10) | none: no CUDA toolkit or GPU here | NOT VERIFIED: never built or run |
| The resource descriptor carries the uuid of the `PhysicalDevice` the NVIDIA driver configured | moqui-device `Compute.js`, `services.rs` | Code contract |
| A training in batches whose loss of an epoch on all the examples would hold more than `max-tensor-bytes` (estimated from the pass on one batch: 4136 bytes for 64 rows, by hand about 4.1 KiB) is refused before its first step; within the limit it trains | `candle.rs` `a_training_whose_epoch_loss_would_not_fit_is_refused_before_it_starts` | PASS |

## Transformers made of definitions: the proof fixture (P0, 23 December 2026)

The proof of the orchestrator (BERT and GPT-2, two layers, four shared definitions) kept offline in
`crates/math-engines/tests/fixtures/transformers` with its results (`HF-RESULTS.md` there).

| Requirement | Test | Status |
|---|---|---|
| The fixture's expected values agree with Hugging Face Transformers 4.57.1 (BertModel without pooler, GPT2LMHeadModel without cache, `float64`, eager, CPU) within 1e-6 | `check_hf.py`, offline in `hf-oracle:4.57.1` | PASS: 1.6e-15, 2.8e-16 |
| The current translator gives, for the expanded texts, the records of the proof's seed | `examples/compare_translations.rs` with a directory of sources | PASS: same, same |
| Candle runs both models in `float64` within 1e-10 of the 15 values of each | `transformers.rs` `tiny_bert_agrees_with_the_fixture_on_candle`, `tiny_gpt_agrees_with_the_fixture_on_candle` | PASS: 1.0e-15 |
| The attention of BERT looks both ways, that of GPT-2 only back; masking the last key hides it from BERT's prefix | `transformers.rs` `the_attention_of_bert_looks_both_ways_and_that_of_gpt_only_back` | PASS |
| LibTorch runs both models in `float64` within 1e-10 | `worker` `the_transformers_of_the_composition_proof_agree_with_the_fixture` | PASS: 8.9e-16 |
| `W[ids]` on Candle with `ids` of two axes has the shape of `ids` followed by the columns of `W` | the two tests above (they failed before) | PASS |
| The reference engine on these models | — | NOT RUN: no embedding nor attention there |


## Definitions that use definitions: the compiler (P1, 23 December 2026)

Language.md 11.10 implemented: `uses D as o`, bindings `o: x = e`, names `o.y`, the expansion at translation, the
bill, components that use components, the limits of `MoquiConf.xml`. Tests in `crates/math-lang/src/compose.rs`,
`crates/math-engines/tests/transformers.rs` and `test/MathComposition.spec.js`.

| Requirement | Test | Status |
|---|---|---|
| A component used twice has its unbound inputs twice (`p.W`, `q.W`); a bound input is the symbol it is bound to; the bill has one record per occurrence in the order written | `compose.rs` `a_component_used_twice_has_its_inputs_twice` | PASS |
| Weights bound to another occurrence are one record, read by both; `right.W` in a formula is `left.W` | `compose.rs` `weights_bound_to_another_occurrence_are_one_record` | PASS |
| An expression bound to an input is computed once as `o.x` | `compose.rs` `an_expression_bound_to_an_input_is_computed_once` | PASS |
| A component may use components (`b1.inner.W`), each with its bill | `compose.rs` `a_component_may_use_components` | PASS |
| `u_v.W` and `u.v_W` are two records; a Greek occurrence is spelled as any name | `compose.rs` `names_that_would_collide_without_the_dot_stay_apart` | PASS |
| Refused with `M039`, no record written: unknown component, occurrence twice or named as a symbol, input bound twice, an output or an unknown name bound, unknown occurrence, bindings in a circle, a component with an objective, a component that uses itself, each of the three limits | `compose.rs` `the_wrong_texts_are_refused_and_write_nothing` | PASS |
| A text without `uses` is translated as before: the 32 corpus models and the 24 fixtures give the same records as at `1a5a591`, the 85 texts of `test/math/errors` the same diagnostics (the 2 corpus texts with `s` need the units of the other components, absent from the copy at `1a5a591`) | `examples/compare_translations.rs` against the translations of `1a5a591` | PASS: 32/32, 24/24, 85/85 |
| The compact TinyBert and TinyGpt (four blocks and `uses`) translate to the records of the proof's expanded texts, but for the dots of `o.y` and the order of the rows of `MathModelData`; 10 records of the bill each | `transformers.rs` `the_compact_models_translate_as_the_expanded_ones` | PASS: 311 and 304 records |
| The compact models run on Candle to the fixture's values within 1e-10 | `transformers.rs` `the_compact_models_agree_with_the_fixture_on_candle` | PASS: 1.0e-15, 7.8e-16 |
| Through the server: a composite text loaded twice, run from the database as one model and one run, its result against a computation by hand, its bill and the where-used of its component, one copy of `right.y` and none of the shared weights | `MathComposition.spec.js` "a definition that uses components is stored with its bill…" | PASS |
| Derivatives with respect to a shared weight (Language.md 11.10 point 8) | — | NOT RUN: phase P4 of the plan |
| Occurrences over a set (`uses D as block_ℓ, ℓ ∈ L`) | — | NOT IMPLEMENTED: refused with `M039` |


## Parametric definitions and the fixes of the review of P1 (24 December 2026)

Language.md 8.4 (a setting given by a scalar of the definition) and 11.10 (each definition written in full). Tests in
`crates/math-engines/tests/parametric.rs`, `crates/math-engines/tests/transformers.rs`,
`crates/math-lang/src/compose.rs`, the worker's `libtorch.rs` and `test/MathComposition.spec.js`.

| Requirement | Test | Status |
|---|---|---|
| `LN(X; eps = e)` with `let e ∈ ℝ`: the `Parameter` of `LayerNormEpsilon` holds `symbolicValue="e"` and no number; the definition has its `MathModelData` | `parametric.rs` `the_definition_is_stored_with_the_setting_naming_its_scalar` | PASS |
| The value of `e` comes from the caller's inputs, against the layer norm by hand, on the reference engine and Candle | `parametric.rs` `eps_comes_from_the_inputs` | PASS: within 1e-12 |
| The value of `e` comes from the where of the model | `parametric.rs` `eps_comes_from_the_where_of_the_model` | PASS |
| `e` without value at the run is `E015` | `parametric.rs` `eps_without_value_at_the_run_is_refused` | PASS |
| `Heads` (`heads = H`) and `Feed` (`approximate = mode`, 0 and 1) of the proof run on their own with the setting given at the run, equal number by number to the same block with the setting a number of the definition | `parametric.rs` `the_blocks_of_the_proof_run_on_their_own_with_their_settings_given_at_the_run` | PASS: equal |
| The same on LibTorch, and `E015` without the value | worker `a_setting_given_by_a_scalar_of_the_definition_takes_its_value_at_the_run` | PASS |
| A setting that decides a shape given by a scalar without value is `M006` naming the setting (`one_hot(y; classes = C)`), never a default in its place; `dim`, `keepdim`, `k` and the tuples need a number as before | the dump of the probe texts; the role loop of `lower.rs` | PASS |
| A component is written in full (its own `Dense_W`, its `MathModelData`), read only by its own formula; the copies read their own records | `compose.rs` `a_component_used_twice_has_its_inputs_twice` | PASS |
| Through the server: `CmpNorm` loaded alone, its `eps` stored as the name `e`, run from the database with `e` in the inputs against the value by hand; without `e`, `E015` | `MathComposition.spec.js` "a definition whose setting reads a scalar without value…" | see the run of the suite |
| The limit of depth does not depend on the order of the definitions: the same chain in three orders gives the same diagnostics; `C3`, three levels, is refused with the limit 2 and `C2` is not (the test fails on the code of `a47a7b6`) | `compose.rs` `the_limit_of_depth_does_not_depend_on_the_order_of_the_definitions` | PASS |
| The comparison of the transformers tests: shapes axis by axis, as many numbers as the shape, every number finite; negative cases for each | `transformers.rs` `the_comparison_refuses_what_is_not_the_same_array` | PASS |
| The same fault (`zip` that stops at the shorter list, `f64::max` that hides NaN) in the other tests that compare numbers: lengths checked, a NaN fails | `engines.rs`, `filters.rs`, `recipes.rs`, `robot.rs`, `robot_closed.rs`, `matrix_exponential.rs`, the worker's `libtorch.rs` and `onnx.rs` | see the run of the crates |
| The records of the compact models equal those of the expanded texts as multisets, each as many times; removing the dots makes no two names one | `transformers.rs` `the_compact_models_translate_as_the_expanded_ones` | PASS |
| The bill of each compact model is the proof's `bill/*.bill.xml`, record by record and field by field; places 1 to 10; Norm 5, Heads 2, Feed 2, Tokens 1; each component a definition written in full | `transformers.rs` `the_bill_is_the_one_of_the_proof` | PASS |
| The texts of `test` (corpus, fixtures, errors) translate as at `a47a7b6` | the dump of both on the 143 texts | PASS: 141 the same; the 2 others refused at `a47a7b6` only for the units of other components, absent from its copy |
| A user composes only the definitions they may read | Language.md 11.4: the rule of every service, `MATH_MODEL_RUN` | DECIDED (Igor, option a): no rule for each definition |


## The vocabulary from the database and the permissions of the services (P2.0, P2.1, 25 December 2026)

| Requirement | Check | Result |
|---|---|---|
| On the server the vocabulary comes from the database through the entity cache: a `Uom` written while the server runs is known at the next translation (its `parameterUomId` in the records), renamed is known by the new name only, deleted is no longer known | `MathVocabulary.spec.js` "a unit written while the server runs…" | PASS |
| A `ParameterDef` with choices of a new enumeration type, written while the server runs, is known with its choices, in the order of their `sequenceNum`; a choice deleted is no longer offered | `MathVocabulary.spec.js` "an engine setting with choices of a new enumeration type…" | PASS |
| With the seed loaded, every row of the seed files is in the database with the same values, and the database rows the files hold make a vocabulary that answers as that of the files (`SeedVocabulary::canonical`) | `MathVocabulary.spec.js` "with the seed loaded…" through `compare#MathVocabulary` | PASS |
| The offline vocabulary is the same as before: the files read through `seed_rows` and `from_rows` in the order of before | the crates' tests and goldens with the files | PASS |
| A run records the digest of the defaults it was given (`defaultsHash`): another default gives another digest, the default put back gives the first digest again | `MathVocabulary.spec.js` "a run records the digest of the defaults…" | PASS |
| Each service asks for its permission (Language.md 11.4, the table): a user with `MATH_MODEL_RUN` only checks, runs and compares, and is refused `translate#Math` and `load#Math` with `persist`; a user with `MATH_MODEL_EDIT` only translates and is refused the others | `MathVocabulary.spec.js` "each service asks for its permission…" | PASS |
| The seed holds each vocabulary row once: the 57 enumerations of `MathEntities.xml` that `data/MathData.xml` held again (40 the same, 17 without the `enumCode` and `optionValue` of the operand roles) are removed; the later row was the one loaded before too, so nothing loaded changes | `compare#MathVocabulary`, which reports a row held twice with other values | PASS |
| A unit of any name of the vocabulary is written in square brackets (Language.md 2.3, Igor's option a): `[in]` and `[min]` (words of the language) are the inch and the minute; `2 [m]` gives the records of `2 m`; a unit the vocabulary lacks is `M008`; a bracket holding a symbol (`2 [x]`) or an expression (`2 [a + x]`) is a parenthesis as before | `lib.rs` `a_unit_in_square_brackets_is_any_unit_of_the_vocabulary` | PASS |
| A `Uom` of a new name written while the server runs is known in square brackets, and no longer once deleted | `MathVocabulary.spec.js` "a unit of a new name…" | PASS |
| The texts of `test` translate as before the brackets | the dump of both on the 143 texts | PASS: 141 the same; the 2 others differ only because the copy of before has no framework units (`m`, `s`) |


## Components from the database and the life of a composite (P2.2–P2.6, 25 December 2026)

| Requirement | Check | Result |
|---|---|---|
| A text with `uses` only takes its components from the records of the database (Language.md 11.11): TinyBert and TinyGpt give the records of the same text with the blocks written in it, counted with their repetitions | `stored_tests.rs` `a_component_of_the_database_gives_the_records_of_the_text_with_it` | PASS |
| The copy follows the references of the records, not the form of their ids: a component whose ids are numbers is copied the same | `stored_tests.rs` `a_component_with_numbered_ids_is_copied_through_its_references` | PASS |
| A component neither in the text nor in the database is `M039` with its name; one of the text is taken before one of the database; a stored composite used as a component is copied with its copies; Unicode names are copied; the bindings are checked as a text's | `stored_tests.rs` (5 tests) | PASS |
| A component in `component-refused-statuses` is `M039` with its status; one in `component-warned-statuses` is taken with one `W039` for the component; no status, Draft or Approved say nothing; the policy is the setting's | `stored_tests.rs` `a_component_in_a_refused_status_is_refused_…` | PASS |
| On the server, TinyBert and TinyGpt with `uses` only, the blocks stored without the copies of their texts, run on Candle to the 15 values of the fixture within 1e-10, one model and one run each; each bill has 10 rows naming the four blocks; where Norm is used names both | `MathStoredComponents.spec.js` "TinyBert and TinyGpt with `uses` only…" | PASS |
| A missing component and a cancelled one are `M039` and nothing is written; a deprecated one gives `W039` in `diagnostics` | `MathStoredComponents.spec.js` "a component missing or in a refused status…" | PASS |
| `update#MathModelDefStatus` moves only along `MathModelStatusFlow`; entering an approval status needs every component of the bill released, listed with its path and status (`E035`), `Tested → Production` included | `MathStoredComponents.spec.js` "a composite is approved only when…" | PASS |
| A component replaced while a text that uses it is written: the text writes the old version whole, the new whole, or fails with `E036`; what is read back is the closure of the version the write answered with, as read back after that version alone. Before 26 December 2026 the read was compared with the canonical form `load#Math` returns, which also holds the records of the components the text read: that comparison could only pass when the write ended in `E036`, and failed when the write went through (1 run in 4 alone, 1 of the full run) | `MathStoredComponents.spec.js` "a component replaced while…" (two concurrent transactions) | PASS |
| Occurrences over an ordered set fixed in the definition (Language.md 11.10, 4b): three blocks `uses Block as b_ℓ, ℓ ∈ L` with `b_ℓ: x = b_{ℓ−1}.y, ℓ ∈ L ∖ {1}` give the records of the three written out, a weight each and the one mask shared; `ℓ-1` in ASCII reads the same | `indexed.rs` `occurrences_over_a_set_are_the_occurrences_written_out` | PASS |
| A set of one member (`(1,)`) gives one occurrence, an empty one (`()`) none; three occurrences pass a limit of three and are refused at two | `indexed.rs` (2 tests) | PASS |
| An order that is not known is refused: a set without order, without members, members that do not increase; an occurrence without `_ℓ`; a binding without `, ℓ ∈ K`; a member read outside the set; a member left out that is not in it | `indexed.rs` `an_order_that_is_not_known_is_refused` | PASS |
| The texts of `test` translate as before components from the database and occurrences over a set | the dump of both on the 143 texts | PASS: 141 the same; the 2 others differ only because the copy of before has no framework units (`m`, `s`) |
| The records of a composite that copies components come after the records they name, as the database loads them (found by the server spec: a reference to a copy written later broke a foreign key) | `stored_tests.rs` `the_records_of_a_composite_come_after_the_records_they_name`, failing without the ordering | PASS |


## Discovery examples of the Hugging Face plan (G2, 25 December 2026)

The optional XML is `test/fixtures/huggingface/MathHuggingFaceExampleData.xml`, outside the data the server loads; a
spec loads it with the normal loader and takes it away after, so the seed keeps its counts.

| Requirement | Check | Result |
|---|---|---|
| No id of the file is in the database before it is loaded; it brings 23 records: 2 content purposes, 4 draft definitions, 8 documentation links (7 URLs, Flickr8k shared), 9 category memberships; a second load gives the same records; the other definitions do not change | `MathHuggingFaceExamples.spec.js` "the examples load with the normal loader…" | PASS |
| A load with a link to a definition that is not there writes nothing | `MathHuggingFaceExamples.spec.js` "a load with a link to a definition that is not there…" | PASS |
| A curator finds the four references by purpose (`MmCnpHubCard`, `MmCnpTrainSource`) and by category; a reference has nothing to run (`E016`) and is not approved (`E035`, Language.md 11.12: documentation does not promote a definition) | `MathHuggingFaceExamples.spec.js` "a curator finds the four references…" | PASS |
| A documentation link is never read as a binary: the engines read only `MmCntOnnx` contents named by an opaque function | `src/contents.rs` (the selection of contents) | PASS by construction: the selection filters on `MmCntOnnx` |
| The load sends no request: the loader reads the file only, and the URLs stay text | the loader reads `location` only | PASS by construction |

## Host steps: named on an accelerator, refused by a setting (G0.3, 25 December 2026)

What the plans ask (HuggingFacePlan.md G0.3, HigherOrderPlan.md H13 "unreported CPU fallback"): a strict mode that
refuses a model whose operation would go to the CPU in a run on an accelerator, checked before computing, and every
such step named when it is allowed. The rule is in Providers.md, *Host steps*.

| Requirement | Check | Result |
|---|---|---|
| Every read of values in the middle of a Candle plan goes through one recorded function: no other `to_vec*` or `to_scalar` in `candle_provider.rs` than the one in `from_candle`, which records itself, nor in `candle_host.rs` outside `read` and `read_u32` | `tests/candle.rs` `every_read_on_the_host_is_recorded_g0_3` | PASS |
| The operations that read on the host are the table `HOST_STEPS` (45), no more and no less: the test over every operation records the reads of all its runs | `candle_executes_every_declared_operation_against_oracle` | PASS; with the record of `on_host1` taken away, the test names the 9 operations never seen (asin, acos, atan, asinh, acosh, atanh, expm1, log1p, prod) |
| With `candle-host-steps="refuse"`, a model on `cuda`, `metal` or `vulkan` with a host step is refused with `E013` before a device is opened, naming the transformation and its operation; a model without one is not refused by the check; with `allow` the check refuses nothing | `host_steps_are_named_and_refused_on_an_accelerator_g0_3` | PASS; with the check taken away, the test fails at the opening of the device instead |
| On the CPU the same model runs and has no `host steps` message; the recorded read names the transformation, its operation and its 3 elements; a model without host steps records none | `host_steps_are_named_and_refused_on_an_accelerator_g0_3` | PASS |
| A run on an accelerator names its host steps in its messages, one entry per transformation with its reads and elements | `host_steps_note` in `CandlePlan::execute` | NOT RUN: no accelerator on this machine; the message is built from the same record the CPU test reads |
| `candle-host-steps` is `allow` (default, in `MoquiConf.xml`) or `refuse`; another value names the setting; the setting reaches the default Candle engine and the one a prepared resource gives | `src/conf.rs` `host_steps_are_allowed_or_refused_and_nothing_else`; `src/engines.rs` `registry_for`, `src/services.rs` | PASS; the two engines by reading the code |

## Baseline and inventory of Candle's model library (CandleReusePlan R0, G4.0, 25 December 2026)

What the corrective plan asks first (CandleReusePlan.md §2 and R0): the state of the checkout, the dependency graph,
an inventory of the pinned `candle-transformers`, a role for every piece of existing work and the plan documents
brought in line. The findings and decisions are in CandleModels.md.

| Requirement | Check | Result |
|---|---|---|
| The checkout: branch `mr-moqui`, clean, at `37d7a0d`, framework `codex-workbench` at `67717dc6c` | `git status --short --branch`, `git rev-parse HEAD` | PASS |
| The baseline suites at that checkout | the full run of the G0.3 section above, on the same two commits | PASS: crates 528/0 (5 ignored), worker 49/0, server built, moqui-math suite 204 passed and 1 skipped (fake worker), compliance 14/14 |
| One `candle-core` in math-engines' graph; `candle-transformers` not in it | `cargo tree -i candle-core`, `git grep candle-transformers` | PASS; the duplicates `cargo tree -d` lists (approx, darling, equator, getrandom, hashbrown…) are outside Candle |
| The framework's pin compared with moqui-math's | `git log f56391a..726e79f`, `git diff --quiet f56391a 726e79f -- candle-transformers` | PASS: 13 kernel commits, `candle-transformers` identical; moqui-math stays at `f56391a` in this plan |
| The framework's pin compared with moqui-math's, 26 December 2026: moqui-math moves to the framework's `07871cb` | `git log f56391a..07871cb` (15 commits: CUDA, Vulkan, GGUF and CPU kernels, `candle_nn::fused::group_norm` and `sdpa_half`); `git diff --quiet f56391a 07871cb -- candle-transformers`; one `candle-core` in the server's lock file; `tests/candle.rs` 12/12 and math-engines 431/431 with `candle` | PASS: `candle-transformers` unchanged, the inventory holds; `group_norm` recognized (CUDA only, `None` on the CPU, block 16 checks the formula runs there), `sdpa_half` listed as not used |
| Every public model module listed once, from the source of the pinned revision | `python3 -I scripts/candle_inventory.py …/candle-transformers/src` | PASS: 124 modules, all *discovered*; built, run and qualified are NOT RUN until R2 |
| The candidates read in their source: BERT's public boundary and its dropout, the Stable Diffusion constructors and scheduler trait, SDXL's conditioning, GPT-2, DeepSeek V4, Qwen4, FLUX | reading `bert.rs`, `stable_diffusion/`, `mod.rs` | PASS: decisions in CandleModels.md; SDXL's U-Net takes no pooled features or time IDs; no GPT-2, DeepSeek V4 or Qwen4 module |
| A role for every piece of existing work, nothing deleted | the disposition table in CandleModels.md | PASS |
| HuggingFacePlan's G4 superseded, HigherOrderPlan's three complete sources per architecture replaced by three forms per pattern, HuggingFace.md's status of stored components and its indexed notation (§11.10) corrected | the documents | PASS |

## Operations as inputs of a definition, first slice (Language.md 11.13; CompositionPlan P1, HigherOrderPlan D1, 25 December 2026)

What the plans ask first (CompositionPlan.md A1, MC04–MC08; HigherOrderPlan.md D1): `F : ℝ^X → ℝ^X` left open by a
component, bound by each use to a definition, an operation of the language or a function of the composite, with the
values worked by hand, the refusals, one weight for every application and a lone definition that does not run. The
rule is Language.md 11.13. The register of the plan is `composition-verification.csv`.

| Requirement | Check | Result |
|---|---|---|
| `uses Residual(Linear) as r`, `r: x = a, F.W = M`, a = (1, 2), M = diag(2, 3): `r.F.y` = (2, 6), `out` = (3, 8); M the identity: (2, 4); on the reference provider and on Candle (MC04, MC05) | `tests/formals.rs` `a_definition_bound_to_the_formal_gives_the_values_by_hand` | PASS |
| The shorthand, the long binding `F = Linear` and the ports `F = Linear(x ↦ y)` give the same records | `the_long_binding_is_the_shorthand` | PASS |
| `F` bound to `tanh` gives a + tanh(a); bound to a function of the composite `g(z) ≔ M z` gives (3, 8) | `an_operation_of_the_language_and_a_function_of_the_composite_bind_the_formal` | PASS |
| `x` the input of Linear, of Residual and of the composite: no capture, (3, 8) (MC07) | `a_name_of_the_operation_never_meets_one_of_the_composite` | PASS |
| `F` applied twice: copies `r.F_1`, `r.F_2`, one parameter `r.F.w` read by both (MC08) | `an_operation_applied_twice_reads_one_weight` | PASS; with the sharing taken away, this test and the next fail |
| L = ½ (2w + 3w)², one SGD step of 0.01 from w = 1 on Candle training: w = 0.75, that is one update with the gradient 25 = 10 + 15 (MC08) | `a_shared_weight_has_one_gradient_and_one_update` | PASS; separate states with shared weights are not in this slice |
| A model of `Residual` alone is refused before computing with `E015` naming `F` | `a_definition_with_a_formal_alone_does_not_run` (the structure check, every engine) | PASS |
| `M040`: a formal not bound, bound twice, more operations than formals, a binding that is not an operation, a definition that would apply itself, `F.W` on `tanh`, two inputs in the domain without ports, a named port that does not exist, ports on an operation of the language, a language operation between two domains, a declared value with three components where the formal has two (MC06, MC07) | `compose::tests::a_formal_is_bound_once_to_an_operation_of_its_domains` | PASS; units on a signature are not read yet (MC06 PARTIAL) |
| The bill has `r` → Residual and `r.F` → Linear; Residual alone has its `TtOperatorFormal` | `compose::tests::the_operation_of_a_formal_is_in_the_bill` | PASS |
| A component with a formal stored in the database and used from there (11.11) | next section | PASS (26 December 2026) |

## Operations as inputs of a definition, from the database (Language.md 11.13 and 11.11; CompositionPlan P1, 26 December 2026)

A component with a formal written once, stored on its own (`persist=true`), and used by a text that has only the
`uses`: the rule is the bullet "A component of the database (11.11) with a formal…" of Language.md 11.13, 2. The
closure of each component is read as the server reads it after `persist=true` (`math_ir::closure`).

| Requirement | Check | Result |
|---|---|---|
| `Residual` and `Linear` from the database: the records of the text with both written in it, with the bill row `r.F` → Linear and no `TtOperatorFormal` or application left | `stored_tests::a_formal_of_a_component_of_the_database_gives_the_records_of_the_text` | PASS |
| `u ≔ F(x)`, `y ≔ u + F(u)` from the database: the records of the text, `r.F_1` and `r.F_2`, one record `r.F.W` read by both (MC08) | `stored_tests::a_formal_applied_twice_from_the_database_shares_its_weight` | PASS |
| `F(2) + F(3)` with `Scale` from the database, scalars: the records of the text | `stored_tests::a_formal_applied_to_numbers_from_the_database_gives_the_records_of_the_text` | PASS; it showed that a scalar computed by a stored component was read back as an input, fixed in the interface and the copy |
| `F(2 x)` in a component of the database: `M040`, the argument has no name to bind | `stored_tests::a_formal_applied_to_an_expression_in_the_database_is_refused` | PASS |
| `uses Residual(Linear)` and `r: F = Linear(x ↦ y)` name `Linear` among the definitions to read from the database | `stored_tests::the_operations_of_the_uses_are_definitions_the_text_may_not_have` | PASS |
| From the database: (2, 6) and (3, 8), (2, 4) with the identity, a + tanh(a) with `F = tanh`, 7.5 for `F(2) + F(3)` with w = 1.5; reference provider and Candle (MC04, MC05, MC08) | `tests/formals.rs` `a_component_with_a_formal_from_the_database_gives_the_values_by_hand` | PASS |
| Mutation: the applications not rewritten in the copy | the three record tests above | FAIL as expected, then restored |

## Units on the signature of a formal (Language.md 11.13; CompositionPlan P1, MC06, 26 December 2026)

`F : ℝ^X [m] → ℝ^X [N]`: the argument must have the unit of the domain, a declared value the unit of the codomain;
a language operation keeps the unit on both sides; a function's variable must have the unit of the domain. Nothing
is converted; a mismatch is `M040` before any record is written.

| Requirement | Check | Result |
|---|---|---|
| Text: the right units translate; an argument in `s`, a value in `m` where `N` is given, a function whose variable is in `s`, `tanh` on a signature from `m` to `N` are each refused with `M040` | `stored_tests::the_units_of_a_formal_are_those_of_its_operation` | PASS |
| Database: the component read back keeps the units of `F.x` and `F.y` from its links; a wrong unit is refused; the right one gives the records of the text | same test | PASS |
| A component of the database keeps the unit of its output on the output link, as the text does (a defect found here: the copy dropped it) | `stored_tests::a_component_of_the_database_keeps_the_unit_of_its_output` | PASS |
| Mutation: the unit comparison always true | the first test | FAIL as expected, then restored |

## The record of a CategoryObject (docs/CategoryObjects.md; CompositionPlan B2–B3, MC20–MC26, 26 December 2026)

The entities a CategoryObject may refer to, the permission of their reading and the fields a projection reads come from
the MoquiConf.xml of the component that owns each entity (`moqui-math/object-source`), no more from a list in the code.

| Requirement | Check | Result |
|---|---|---|
| The sources are those the confs of moqui-math, mantle-compliance and moqui-device admit, each with its permission and projections; `UserAccount` is not one | `CategoryObjectQuery.spec.js` "the admitted sources come from the confs…" | PASS |
| A source without a name, given twice, or a projection without a name or fields, or given twice, refuses the conf | `objects::tests` (two tests) | PASS |
| `007` reads the Enumeration `007`, not `7`; the key `0` is a key; the record holds only its key; an object of another category is refused (MC20) | "a single key keeps its leading zeros…" | PASS |
| Two keys read the exact article; the body and the title are separate projections; the bare answer holds no text; the keys reversed are not found; one key of two is refused before the read (MC21) | "two keys read the exact article…" | PASS |
| A key of four fields (`LocalizedEntityField`) written as the framework writes it, with `:`, `,`, a quote and Unicode in a value, reads back the record; the text is `pkValue:'CoRes:1,ü'x é',locale:'it'` (MC22) | "a key of four fields…" | PASS |
| A field given twice, unknown, missing, added, a value holding the next separator, an unquoted end, a second value for a key of one field, a rest for a key of two: refused, never "not found"; a bad object of `find#CategoryObjects` says why and does not hide the others (MC23) | "a key given twice, unknown…" | PASS |
| An object with no entity is a role: `abstract`, no record; asking it for a value is refused (MC24) | "a role has no record…" | PASS |
| An entity or a projection not admitted is refused, and the message holds nothing of the record (MC25) | "an entity or a projection not admitted…" | PASS |
| The permission is asked at each call: the reader's membership ended, the next call is refused; a second user without it is refused before and after (MC26) | "the permission of a source is asked at each call…" | PASS |
| The synchronization of compliance still resolves its articles through the registry | mantle-compliance `ApplicabilityMatrixF4.spec.js` | PASS |
| A ProductCategory resolves to the one record: its key and its name, never the products in it (MC30) | "a ProductCategory is the one record…" | PASS |
| Mutation: the permission of the source not asked | MC26 | FAIL as expected, then restored |
| The same article and hooks synchronized into A then B, and into D then C: each category has its own objects, arrows, vertices and edges, every link inside it; the ids of A and B differ. On the code before, B received no object (MC27) | mantle-compliance `CategoryObjectScope.spec.js` "the same article and hooks synchronized into A then B…" | PASS (FAIL before the change) |
| Two categories synchronized at the same time, and one category twice at the same time: no duplicate, no crossing link, the counts of a single run. The second synchronization of one category waits on the category row (MC28) | "two synchronizations at the same time…" | PASS |
| A second and a third synchronization create nothing and keep every id and count; the ids are digests of the category and of what each record stands for, so a restart gives the same ids (MC29) | "a second synchronization keeps every id and count…" | PASS |
| An id found holding another thing (another category, record, vertex or arrow) is a conflict, reported and not rewritten | `CategoryObjectSync.js` `conflict` | by reading; no test writes a conflicting record |
| Mutation: the category left out of the ids | the three features | FAIL as expected, then restored |

## Models joined in one problem before it is solved (Language.md 8.5; NotationPlan N3, 26 December 2026)

Two orders share one unit of a resource: without it they cost 4 and 10. Joined in one objective with the shared
constraint the cost is 4; solved one after the other it is 10 (NotationNotes.md). A problem against its form is
`M045`; before, a second objective replaced the first without a word and an unknown nothing read got any value.

| Requirement | Check | Result |
|---|---|---|
| route_transport.math gives 390 with x = (20, 10, 15, 25) on its routes and a slack of 10 on Supply at P2; the routes listed backwards with their costs give 390 with each value on its route | `crates/math-engines/tests/joint.rs` "route transport gives 390…" | PASS |
| The limit P2→C2 at 14 is the status Infeasible without values | "a limit that leaves no answer…" | PASS |
| Joined: 4 at x = 0, y = 1, the fragments in either order; one after the other: A alone takes x = 1, B gets y ≤ 0, 10; solved apart without the shared constraint both take the resource | "two models joined before solving cost 4…" | PASS |
| Nothing given to either order is 14; equal costs 4 and 4 give 4 with the resource used up, x + y = 1 | "the joint objective reads its fragments…" | PASS |
| The real unknown in [0, 1.5] gives 1.5; Pumpkin refuses the bound 1.5 by name instead of rounding it; on HiGHS the integer unknown gives 1 | `joint.rs` "real and integer unknowns…"; `test/MathJoint.spec.js` (skips without a worker offering MmsmHighs) | PASS |
| shortest_path.math gives 8 by s → b → a → t, and every place balances against an incidence matrix written in the test, +1 where a road leaves and −1 where it arrives | "the shortest path balances every place…" | PASS |
| The joined problem stored and run again from its mathModelId gives 4, and both runs record the same hash of the records they ran | `MathJoint.spec.js` | PASS |
| `M045`, in English and Italian: a second `min` or `max` (also min with max) with the line of the first; an unknown no objective, constraint, formula or shared bound reads; bounds known in the text with the lower above the upper | `test/math/errors/problem_*.math`; `MathJoint.spec.js` | PASS |
| A training is a `min` too: its unknown `q` read by nothing is `M045` before any engine (before, LibTorch refused it with `E032`); read by a formula the loss does not use (`z ≔ 2 q`), the translation lets it through and LibTorch still refuses it with `E032` | `worker/tests/libtorch_protocol.rs` "what a training refuses" | PASS |
| Mutations: each of the three checks of `M045` switched off; the shared constraint loosened to x + y ≤ 2 | the corpus files; `joint.rs` | FAIL as expected, then restored |

Strengthened after the orchestrator's review of 3bcef58 (static findings A, B, C, each first reproduced, then fixed):

| Requirement | Check | Result |
|---|---|---|
| Bounds that leave no value by strictness or integrality are `M045`: `1 < x ≤ 1` keeps only 1, which a strict bound excludes; `x ∈ ℤ, 1.2 ≤ x ≤ 1.8` and `1 < x < 2` hold no integer; 𝔹 with 0.2 ≤ x ≤ 0.8 neither. Bounds that leave values are not: `1 ≤ x ≤ 1`, ℤ with `1.2 ≤ x ≤ 2` and `1 ≤ x < 2`, ℝ with `1 < x < 1.000001` | `test/math/errors/problem_strict.math`, `problem_no_integer.math`; `crates/math-lang/src/lib.rs` "bounds that leave values are accepted" | PASS (both files passed silently at 3bcef58) |
| A declared name with the unknown's prefix is its own symbol: `let x_ref ∈ ℝ` read by the objective does not read the unknown `x`, which is `M045`; `x_i` under `Σ` still reads `x` | `problem_other_name.math`; same unit test | PASS (silent at 3bcef58) |
| A statement the check does not read (a formal `g : ℝ → ℝ`) no longer ends the check: the empty bounds of the same definition are still `M045` | `problem_no_room_formal.math` | PASS (silent at 3bcef58) |
| The joint problem from a reusable component (`uses Fallback as a, b`, `a: c = 4, z = x`) gives 4 at (0, 1); the component's `c (1 − z)` with `c` bound to 4 is the product `4 · (1 − x)` (before, the expansion left `c (…)` as an unknown operation, `M016`) | `joint.rs` "the joint problem from a reusable component…" | PASS |
| The cost as arrows left open, `R ≔ F ∘ G` with `G = miss`, `F = cost4` or `cost10` per use: 4 at (0, 1); the costs bound the other way round: 4 at (1, 0) | `joint.rs` "the joint problem from composed arrows…" | PASS |
| Both components from their records in the database (their closures): the formula, 4; the arrows, `F(G(z))` stored, read after the inner application (`a.G.y`, then `a.F.y`): 4, and 4 at x = 1 swapped (before, `M040`); `F(2 z)` from the database still `M040` | `joint.rs` "…from components of the database…" | PASS |
| Through the services: each component stored alone with `load#Math`, the composite run from a text that does not hold it: Solved, 4 at (0, 1), one new `MathModelRun` for the composite, the bill `MdctComponent` a and b, no `MathModel` of either component | `test/MathJoint.spec.js` "the joint problem from a component stored in the database…" | PASS |

## The oriented incidence of a mesh (Language.md 8.16; NotationPlan N4 6.1, 26 December 2026)

`get#MeshMatrix` gives ∂_k and its transpose δ_{k−1} from `MeshKCell` and `MeshKCellIncidence`: `orientation` Y is
+1, agreement with the orientation the higher cell induces, N is −1, in any dimension. No entity or field is new; the
description of `orientation` now says this.

| Requirement | Check | Result |
|---|---|---|
| ∂₁∂₂ = 0 on a triangle, its ∂₁ by hand; ∂₁∂₂ = 0 and ∂₂∂₃ = 0 on a tetrahedron with two namings of its vertices, so another order of the ids; δ₁δ₀ = 0 and δ₂δ₁ = 0; the element of one pair found by its ids | `crates/math-engines/src/cells.rs` tests | PASS |
| A cell reversed in all its incidences keeps ∂∂ = 0; one incidence reversed alone breaks it | same | PASS |
| Refused with the pair: an empty or other orientation, a lower cell of dimension other than k − 1, a lower cell of another mesh, k = 0; an incidence of another dimension is not read | same; `test/MathMesh.spec.js` (also a group of another mesh, a word not in the list, persist with format elements) | PASS |
| Two cells and three faces, ids shuffled (R before L, faces d, k, y): δ rows (−1, 1, 0) and (1, 0, −1) by hand in the order of the ids, ∂ its transpose, 4 elements as [row, column, value] | `cells.rs`; `MathMesh.spec.js` | PASS |
| Balance r = m + B q − s (Language.md 8.16): q = (2, 2, 2) gives (0, 0); 2.25 on the internal face (0.25, −0.25), sum 0; the column and its flux reversed together the same; the column alone (−4, 4); density 2 by area 3 is 6, and the rate 6 given balances; first cell storage 0.5 and source 0.75 with the flux 2.25: 0 | `crates/math-engines/tests/mesh_balance.rs` (reference engine) | PASS |
| The matrix read back through the service feeds the definition with its rowCells and columnCells as the sets: R −0.25, L 0.25 | `MathMesh.spec.js` | PASS |
| A group keeps its members and the incidences between them: one row (1, −1); persist writes a Matrix of 2 × 3, symbol δ_2 | `MathMesh.spec.js` | PASS |
| A graph read as a mesh of dimension 1 (MeshKCellVertex, MeshKCellEdge, N at the start, Y at the end) has as ∂₁ the incidence of `get#GraphMatrix`, element by element after matching the cells (24 elements, 0 different, with two parallel roads); the shortest path s → b → a → t balances −1 at s, +1 at t, 0 at a and b, cost 8 | `MathMesh.spec.js` | PASS |
| Mutation: N read as +1 | `cells.rs` | FAIL as expected (4 of 5 tests), then restored |
| Not covered: units in the balance (the offline seed has no watt; the formula checks shapes only); a sparse `Matrix` record (`MtSparse` has no reader); the gated 6.3 | | OPEN |

## The weak form against the analytical solution (Language.md 8.15; NotationPlan N4 6.2, 26 December 2026)

−u″ = 2 on [0, 1] with u(0) = u(1) = 0 has u = x (1 − x), the oracle; each value is by hand. The field is read on 401
points that hold the middles of the intervals.

| Requirement | Check | Result |
|---|---|---|
| P1 on two intervals: the node at 1/2 is 1/4 exactly; at 1/4 the element gives 1/8 where the solution is 3/16; the largest error 1/16, everywhere but at the nodes (a midpoint alone does not qualify); on four intervals 1/64 | `crates/math-engines/tests/fem_notation.rs` "linear elements have the error of the book…" | PASS (to 10⁻¹⁴) |
| P2 on 1, 2 and 4 intervals holds x (1 − x): largest error below 10⁻¹³ (rules exact to degree 2p + `FemExtraDegree`) | "quadratic elements find the solution…" | PASS |
| u = x, k = 1, no source, u(0) = 0, the datum on the right as the form reads it, k ∇u·n = 1: u(0) = 0 at the essential end, u(1) = 1, the heat that leaves q = −∫ k ∇u·n = −1; the datum written −1 gives u = −x and q = +1 | "the heat that leaves is minus one…" | PASS |
| Mutation: the source 2.2 in place of 2 | same | FAIL as expected (2 of 3), then restored |
| What the stored records of HeatedPlate keep: the space `TtFunctionSpace` with its degree as the `Parameter` of `FemDegree`; the trial field `u` (`Vector`, `MmdpModelOutputs` on the space) and the test field `v` (`MmdpTestFunction` on the space); the regions as `MeshGroup` (`MgpBoundaryCondition`) and `MmdpRegion`; the normal `TtBoundaryNormal`; the condition `MmdpBcDirichlet` with its `meshGroupId`; derivatives of order one only (`TtFieldGradient`). The quadrature is a setting, not a record of the model: the run records it in `defaultsHash` | `cargo run --example dump` on the text of 8.15 | Checked |

## Numerical comparisons, the settings of a run, one solve (NotationPlan review of b21c3c0, 26 December 2026)

A comparison of results is valid only on the whole result: `zip` stops at the shorter list and `f64::max` skips NaN, so
a fold of the differences gives 0 for an empty, a truncated or a NaN result. The settings a run read are kept by value,
not only by the fingerprint of the defaults (Language.md 8.0).

| Requirement | Check | Result |
|---|---|---|
| One helper for the comparisons of the tests: the lengths (and shapes) must agree, the result must not be empty, every value finite; the naive fold gives 0 on an empty, a NaN and a truncated result where the helper refuses each, an oversized and an infinite one too | `crates/math-engines/src/compare.rs` (3 tests) | PASS |
| The FEM error of the notation tests, the ONNX and LibTorch protocol tests, Candle, FEM, matrix exponential, trees, engines and blocks compare through the helper or check the length first | `fem_notation`, `fem`, `candle`, `engines`, `blocks`, `trees`, `matrix_exponential`; `worker` `cargo check --tests` | PASS |
| The FEM engine reports each setting it read and the degree of its integrals: `FemExtraDegree` 2, `FemBoundaryTolerance`, `quadratureDegree` 4 for P1 | `fem_notation` "the engine reports the settings it read…" | PASS |
| A run keeps `effectiveSettings` and `derivedSettings` in `MathModelRun.parameters` beside `defaultsHash`: run with the seed (2, degree 4), the default changed to 6 (6, degree 8), the first run read back still 2 and 4, its value differs from the second; replayed with `solved by Fem with FemExtraDegree = 2` it gives the first value | `test/MathRunSettings.spec.js` | PASS |
| One call of the solver for a joint problem: Clarabel reports `1 solve, 2 unknowns` for the two models, in each joint test and for the stored components through the service | `tests/joint.rs` (`one_solve`), `test/MathJoint.spec.js` | PASS |
| The ONNX classifier's output (the declared shape [4]) against the reference of ONNX Runtime ([1, 4]): the shape asserted, then the four values compared with their count | `worker/tests/onnx_protocol.rs`, `podman/test-worker.sh` (49 passed) | PASS |
| The settings of the other providers (Candle, LibTorch, ODE, optimization) | reported by FEM only; the others keep `defaultsHash` | NOT RUN |
| `get#MeshMatrix` checks `max-tensor-bytes` on the counts of the records before reading them: 5 cells (120 bytes) over 100 refused; 1 cell and 3 incidences (72 bytes) over 50 refused by the count, where reading them would refuse them as cells of another mesh; 1000 gives the 4 elements | `test/MathMesh.spec.js` "the size is checked from the counts…" | PASS |
| The path to sparse `Matrix` records: what the engines and records have, what each writer and reader lacks, four steps | `docs/Meshes.md` "Towards sparse Matrix records" | documented; steps NOT RUN |

## Subsystems joined by physical laws, the start of a DAE, residuals (Language.md 8.17, 8.6, 11.6; NotationPlan N5, 26 December 2026)

Two conductors at 100 and 40 degrees, 2 and 1 W/K: 2 (100 − T) + (40 − T) = 0, T = 80, flows +40 and −40. A third at
10 degrees and 1 W/K: T = 62.5, flows 75, −22.5, −52.5. `ẋ = −x + z`, `0 = x + z − 3`, x(0) = 1: z = 3 − x,
x = 3/2 − e^{−2t}/2. Every value by hand; no connector word and no new record kind.

| Requirement | Check | Result |
|---|---|---|
| The laws and the balance as equations of one problem: T = 80, Q₁ = 40, Q₂ = −40, one solve of 3 unknowns; the equations reordered and the balance written twice give the same (N31) | `crates/math-engines/tests/physical.rs` "the explicit laws and balance…" | PASS |
| Three ends, one balance: 62.5, 75, −22.5, −52.5; a balance per pair asks T = 80 and T = 25, no values (Clarabel ends at its iteration limit rather than proving it infeasible) (N31) | "three ends have one balance…" | PASS |
| The law written once (`Conductor`, `Q ≔ G (Ta − Tb)`), used twice, the same `T` at an end of each: 80; reversed with its sign 80, without it 160; the uses in the other order 80 (N31) | "reusable laws joined by the balance…" | PASS |
| G₂ = −2: the balance is 120 whatever T is, `Infeasible` | "laws that fix no temperature…" | PASS |
| The algebraic loop solved jointly; a loop of formulas is `M003` at the name read before its formula, with the note to write equations; a component that uses itself through another is `M039` `A1 → B1 → A1` (N32) | "a loop of formulas and a component that uses itself…" | PASS |
| The guess z = 3 of an algebraic variable starts from 2, and the run says so in one message; z = 2 says nothing; x(0) is never moved; x(1) and z(1) by hand, with BDF | "an algebraic guess that the equations move is said" | PASS |
| An equation run alone gives `left − right`: at x = 1, z = 2, `dot(x)` = 1 both are 0; z = 3 gives −1 and −1; without `dot(x)` refused (N33) | "an equation run alone gives its residual" | PASS |
| Mutation: the residual taken as `left + right` | the residual test | FAIL as expected, then restored |
| An input bound to an expression and read twice is one formula: 9 for x + 1 at 2, with one sum record; a random draw read twice is one draw (N11) | `tests/bound_expressions.rs` | PASS |
| A connector word, equations not linear in the unknowns, a consistent start computed for the states | not in this slice (8.17, Not here) | NOT RUN |

## Finite laws with the existing operators (AuditPlan.md R3, 27 December 2026)

The work log is [Audit.md](Audit.md), Delivery C; the statuses are rows R030–R041 of `release-checks.csv`. Values by
hand and by an independent enumeration of every pair and triple.

| Requirement | Check | Result |
|---|---|---|
| Addition mod 3: closed, commutative, associative, identity z0, inverses (z0, z2, z1), no counterexample | `crates/math-engines/tests/finite_laws.rs`, reference and Candle | PASS |
| z1 ⊕ z1 = z0: associativity fails at (z1,z1,z2), (z1,z2,z2), (z2,z1,z1), (z2,z2,z1); closure and commutativity hold | the same | PASS |
| Left projection: associative, not commutative, no two-sided identity | the same | PASS |
| A table result outside the carrier: `E014` before any law, on both engines | the same (Candle gave `E019` before the fix) | PASS |
| F₂²: field, additive group, action laws, unique coordinates; with 0·v = v the scalar distribution fails at 12 of 16 cases, first (k0, k0, v01), and the coordinates fail | the same | PASS |
| One law definition on four carriers (Z3, F₂ addition and multiplication, F₂² addition) | the same | PASS |
| Stored, then each model run from its `mathModelId` without the text; the approved table not written by the broken one | `test/MathFiniteLaws.spec.js` | PASS |
| Two definitions or two models of one name: `M014` with the line of the first | `test/math/errors/duplicate_definition.math`, `duplicate_model.math` | PASS |
| The positions derived from the set: a constant operation on three members (all entries 1) is associative and commutative and not a group | `finite_laws.rs` `a_constant_operation_is_no_group`, the spec | PASS |
| Z3 with its carrier permuted (z2, z0, z1) and table, identity and inverses remapped is a group; its broken table fails at the same four triples by member name, positions (1,1,3), (1,3,3), (3,1,1), (3,3,1); stored and rerun | `finite_laws.rs`, `test/MathFiniteLaws.spec.js` | PASS |
| An entry 4: not closed, every law needing closure false, `open_pairs` (2, 3); an entry 1.5: `E014`, no law computed | `finite_laws.rs` "a table not closed is false…" | PASS |
| A 100-member carrier: with 1 MiB `E013` naming [100, 100, 100] and 8000000 bytes, nothing computed; with 1 GiB a group | `finite_laws.rs` "a cubic table beyond the budget…" | PASS |
| A relation after `≔` is `DtBool`, a difference and `𝟙` are numbers; values by hand at (2, 2) and (2, 3) on both engines; `x + (x ≠ y)` is `M030` | `finite_laws.rs` `a_predicate_and_a_residual_stay_two_types` | PASS |
| A declared shape contradicted by its right side is `M004` | `test/math/errors/declared_shape.math` | PASS |
| `i128::MAX`, whose binary64 value 2¹²⁷ saturates back, refused by the compiler and the run alike | `exact_whole` unit test, the lexer and run tests | PASS |

## The meaning of rows and columns (AuditPlan.md R2 §3.2, 27 December 2026)

The work log is [Audit.md](Audit.md), Delivery B parts 1 and 2; the statuses are rows R014–R021 and R024 of
`release-checks.csv`.

| Requirement | Check | Result |
|---|---|---|
| v, A, B, T, P are `Tensor` records whose `TensorAxis` name their sets; I and K of equal size told apart by their sets; each model's order of J from its group | `crates/math-engines/tests/named_axes.rs` "each array is a tensor…" | PASS |
| A B = [12 7; 45 16] by names in both orders of J; T at (west, flow, high) 121 and every element by the oracle; reference, Candle, Faer | "the meaning of rows and columns comes back…" | PASS |
| A permuted under a fixed B: first row (31, 4), seen by the oracle only | "a table permuted without its labels…" | PASS |
| Stored and run from the `mathModelId` alone: the names from the stored groups give the same values | `test/MathNamedAxes.spec.js` | PASS |
| A connection with the same members runs (2 P); another order of K or other members is `E027` with the first member that differs | the same | PASS |
| A `MathModelData` of two owners, of none, or a result owned by a definition is `E038` by the entity facade, an update and a seed; nothing written; the links of a stored text and a run have one owner | `test/MathDataOwner.spec.js` | PASS |
| A stored result over sets keeps its run's order after the model is written again in another order: by member the two runs agree on all of T and P; equal orders share one frozen group (R020) | `test/MathResultAxes.spec.js` "a stored result keeps the order…" | PASS |
| A frozen order: update and delete `E039`; a member added makes the next run `E039` with nothing stored | "a frozen order is never changed…" | PASS |
| No space from the size: a declared 3 × 3 and a stored 3 × 2 result have none; the matrix of a change of coordinates has its spaces | "a matrix gets no space…", `matrix_decompositions.expected.xml` | PASS |
| A connection answers `named` or `positional` for each axis, in the response and in the call's `parameters` | "a connection says which axes…" | PASS |
| `get#GraphMatrix` refuses another component's matrix (`E044`, nothing changed), keeps one a model links (new matrix, `previousMatrixId`), writes over its own | "get#GraphMatrix never overwrites…" | PASS |
| A stored order with a tie, a member without place or one name under two ids is `E006` before the run | `tests/named_axes.rs` "a stored order that does not say one order…", "a stored order with a member without place…" | PASS |
| The Euclidean groups of the seed have places that a second load keeps and a load gives back (R014–R015) | "the Euclidean groups of the seed…" | PASS |
| In one transaction a good link and a refused one leave nothing; with the entity rules off a bad link is written and its model is refused when read (R021) | `test/MathDataOwner.spec.js` "in one transaction…" | PASS |

## Whole numbers exact or refused (Language.md 2.3; AuditPlan.md R1, 26 December 2026)

The work log is [Audit.md](Audit.md), Delivery A; the statuses are rows R001–R013 of `release-checks.csv`.

| Requirement | Check | Result |
|---|---|---|
| 2⁵³ + 1 is not silently 2⁵³: refused by name as `I64`, decimal, decimal with scale, digit string; 2⁵³, 2⁶⁰, `i64::MIN`, 10²⁰ kept bit for bit; a float or an exponent taken as given | `src/services.rs` `a_whole_number_is_exact_or_refused` | PASS |
| The same in a `.math` text: `M001`, the token kept | `crates/math-lang/src/lexer.rs` `a_whole_number_binary64_cannot_hold_is_refused` | PASS |
| Mutation: the old cast of `I64` | the same test | FAIL as expected, then restored |
| −1 mod 3 = 2, fmod(−1, 3) = −1, 7 mod −3 = −2, A B, A ⊙ A, 2 · A + 1 equal on the reference engine and Candle | `crates/math-engines/tests/numbers.rs` | PASS |

## `find … such that`, a point where the relations hold (Language.md 8.5; NotationPlan N5.1, 26 December 2026)

Values by hand: x + y = 3, x − y = 1 gives (2, 1); 2x + 3y = 12 with x ≥ 1 in 0..5 gives (3, 2), the only one;
a + b ≥ 1, b ≤ c, c = 0 in 𝔹 gives (1, 0, 0); x x = 4 in −5..5 gives 2 or −2; the junction of 8.17, 80 and ±40.

| Requirement | Check | Result |
|---|---|---|
| The record is `<Def>_objective` `TtFind` with no operand; `find … such that` and `find …` + `s.t.` give the same records; `find` stays a name elsewhere | `crates/math-engines/tests/find.rs` "the record keeps find…" | PASS |
| A linear system (2, 1), one Clarabel solve on 2 unknowns, no `objective` output; one equation for two unknowns gives a point where it holds; two that contradict `Infeasible`, no values | "a linear system and an underdetermined one" | PASS |
| Integers (3, 2) and booleans (1, 0, 0) on Pumpkin, status `Satisfiable`; 2x + 2y = 7 `Unsatisfiable` | "integers and booleans…" | PASS |
| x x = 4 in integers gives 2 or −2; x² = 4 over the reals on Clarabel is `E013` before it solves | "an equation with two solutions…" | PASS |
| `find` with a `min` is `M045` (the message names `find`); argmin refuses `find` with `E013`, as a training does | "find is one problem…" | PASS |
| The junctions of 8.17 written with `find`: two and three ends, reusable laws, reversal, order; `min_{…} 0` keeps its objective 0 and the same point | `tests/physical.rs` | PASS |
| Clarabel's iteration limit is the status `IterationLimit` without values, not an error: a balance per pair of three ends | `tests/physical.rs` (structured, no `catch_unwind`) | PASS |
| Stored and run again from its `mathModelId` without the text: `TtFind`, 0 operands, 80 and ±40, no `objective`, the same hash of the records | `test/MathFind.spec.js` | PASS |
| Mutation: `find` lowered as `TtMinimize` | `tests/find.rs` | FAIL as expected (5 of 5), then restored |
| `NumericalError` and `InsufficientProgress` as `Stalled`; `find` on HiGHS and SCIP | mapped in the code; no case found that triggers the first; the worker engines in the full run | NOT RUN |

## A map chosen by its parameters (Language.md 11.18; NotationPlan N2, 26 December 2026)

`Linear(A, c)(z) ≔ A z + c` is read as the function of all its variables, parameters first, as `f_k(x)` is `f(k, x)`
(2.5); `L ≔ Linear(W, b)` as the function `L(z) ≔ Linear(W, b, z)`. No new record kind.

| Requirement | Check | Result |
|---|---|---|
| The curried definition and application give the records of the flat function; the specialization those of `L(z) ≔ Linear(W, b, z)` | `crates/math-lang/tests/notation.rs` "a map chosen by its parameters is one function" | PASS |
| Refused with one `M033` each and the form to write: the parameters with another count, the map with its parameters neither applied nor named; `g(x)(x)` after a function of one group keeps its reading as a product (2.5) | same | PASS |
| By hand, W = diag(2, 3), b = (1, −1), x = (1, 2): the curried, flat and named forms give (3, 5); `x + L(x)` gives (4, 7); the residual block with its formal bound to `L` gives (4, 7), bound to `g(z) ≔ W z` the bias-free (3, 8); on the reference engine and Candle | `crates/math-engines/tests/specialization.rs` | PASS |
| One diagnostic of a code at one place (6.2): the wrong count is no longer also reported as a function given the wrong number of arguments | `notation.rs` same test | PASS |
| Mutation: the specialization line left unrewritten | both tests | FAIL as expected, then restored |

## The meaning of a symbol before a shorter notation (Language.md 2.5, 5; NotationPlan N1, 26 December 2026)

The forms a book prints are checked against their explicit spelling (`crates/math-lang/tests/notation.rs`): the same
records mean the same model. Three cases the compiler accepted without a word are now errors.

| Requirement | Check | Result |
|---|---|---|
| `4ac`, `e^x`, `x + i` (e and i not declared), `a - b`, `x₁`, `x²` give the records of `4 · (a · c)`, `exp(x)`, `x + ⅈ`, `a − b`, `x_1`, `x^2` | `notation.rs` "short forms are their explicit forms" | PASS |
| A declared name is itself: `e`, `i`, `ab`, `x_1` declared are not the constant, the product or the element; `u × v` of two vectors is `TtVectorCross` | "a declared name is always itself" | PASS |
| What the text leaves open is an error: `2 m` with `m` declared is `M031` at the literal (line 3, column 11, no longer the start of the line); `1/2πσ` is `M036` | "what the text leaves open is an error"; `test/math/errors/unit_symbol.expected.txt` | PASS |
| A name defined twice (two `≔`, `let y = 3` and `y ≔`, `f ≔ x` and `f(x) ≔`) is `M014` at the second, with the line of the first; before, both records were written with one id and the second replaced the first at the load. A `let` without value and one `≔`, and a sum inside another with the same index, stay accepted | "a name is defined once" | PASS |
| `=` on a line of its own is a relation (`TtEquality`), never a value; `y = x + 1` with y declared nowhere is one `M003` that gives both readings | "an equation gives no value" | PASS |
| Two arrays element by element over two different sets (`a ∈ ℝ^J`, `b ∈ ℝ^I`) are `M004`; over one set, or with lengths given by numbers, they translate. A scalar bound where a vector was meant (`W s + c`, a matrix over O×I plus a vector over O) is found; before, all three translated | `notation.rs` "arrays over two sets are not paired by position" | PASS |
| Through components: Block adds its input to Dense's output over `O = I`; Net binding a vector over `J` with `I = I` is `M004` naming `J`, with `I = J` it translates | "a set mismatch through a component is found" | PASS |
| The error through components is at Block's line (11:3), where the formula is written, with the note `in the occurrence b1 of Net`; `check#Math` gives the message and the note in English and in Italian, and a name defined twice and an equation without its let in both languages (N1.7) | `notation.rs` same test; `MathNotation.spec.js` | PASS |
| `E[ids] + W[pos]` (two embeddings) is over B×T×D: the shape of `E[ids]` is now that of its record, the axes of `ids` then those of `E` after the first; all 151 `.math` files of the component translate as before | same; a scan of every `.math` under `examples`, `test` and `crates/math-engines/tests` | PASS |
| The corpus keeps its records and diagnostics: every `test/math/*.expected.xml` and every negative file unchanged but the column of `unit_symbol` | `cargo test` of math-lang (65 passed) and math-engines (432 passed) | PASS |
| Mutation: without the check of a second definition, and with the hint on `≠` instead of `=`; then without the check of the sets | the two features each time | FAIL as expected, then restored |

## A record of Moqui as an input (Language.md 11.17; CompositionPlan B5, MC31; NotationFirst.md §9, 26 December 2026)

A role (`let c be an object`), its CategoryObject given by the model (`Parameter.categoryObjectId`) and a projection
(`Factor(c)`, a `ParameterDef` of class `PcObjectProjection`), read at each run through `resolve#CategoryObject` with
the user of the run. No entity and no field was added.

| Requirement | Check | Result |
|---|---|---|
| The role, the object of the model and the projection are records of their own: a `TtObjectProjection` whose operands are the role's `Parameter` and a `Parameter` of the projection's `ParameterDef`; a text projection makes its symbol a `PtTextLong` | `crates/math-lang/tests/objects.rs` (records one by one) | PASS |
| A role in an expression, a text projection inside one, a text symbol used in one, a projection of a number or of two arguments, a number for a role: `M043`; a name declared in the definition stays the definition's | same, second test | PASS |
| `Factor(c) x + Offset(c)` with x = 2 gives 5 and 11 for the two conversions (2·2 + 1, 3·2 + 5 by hand), from the text and from `mathModelId` alone; the closure read back holds the object and the two projections | `MathObjectInput.spec.js` "a projection of the record of a role…" | PASS |
| Order: `Factor(a) − Factor(b)` gives −1, and 1 with the objects swapped, from the database | "two objects in the two places of a subtraction…" | PASS |
| Projection: the title and the body of one article are two projections (`Title`, `Body`); the texts are in the results of the call, not in the run's `results` nor `parameters` | "the title and the body of one article…" | PASS |
| Temporal identity: the factor changed from 2 to 4 between two runs gives 9 and another SHA-256 for `Factor`, the same for `Offset` | "a record changed between two runs…" | PASS |
| Scope: the same conversion as an object of a second category gives 5 and that category's id; reuse: `g(v) ≔ w v` applied to two projections with w = 10 gives 50 | "one record in two categories…" | PASS |
| An object not in the database, a projection not admitted, an object with no record, an input for a role: `E037`, no number, no text of the record | "an object that cannot be read is E037…" | PASS |
| Two articles with the same sequence number in two agreements are two records (N7.2) | `CategoryObjectQuery.spec.js` "two articles with the same sequence number…" | PASS |
| Mutation: each projection reads the object of any role of the model, not of its own | order and shared-weights features | FAIL as expected, then restored |

## The catalog in use: scope, time, approval and typed diagrams (CompositionPlan A2, MC15–MC19, 26 December 2026)

| Requirement | Check | Result |
|---|---|---|
| Browsing the catalog alone (`MATH_CATALOG_VIEW`) gives the roots and the implementations of a pattern, and neither runs, checks, reads nor writes a model: `MATH_MODEL_RUN` and `MATH_MODEL_EDIT` refused, no record written (MC15) | `MathCatalogScope.spec.js` "browsing the catalog alone…" | PASS |
| A link that ends at the millisecond `end` holds at `end − 1` and not at `end`, for where-used and for the implementations of a pattern; a link starting tomorrow is not taken by a use (MC16) | `MathPatternUse.spec.js` "a link that ends at a millisecond…", "two implementations that fit, or none…" | PASS |
| An operation of the harness (`MtGeneral`) bound both to a service and to a transformation is ambiguous: refused with "does not hold a condition", not as a service missing from the catalogue (MC17) | mantle-compliance `ComplianceServices.spec.js` "a category that invents a service is refused" | PASS |
| `G ∘ F` with `F : ℝ² → ℝ³` and `G : ℝ³ → ℝ²` gives (1, 2, 3) then (4, 5) on the reference provider and Candle; `F ∘ G` is refused before anything runs; products and fan-out as in MC04 (MC18) | `tests/formals.rs` `a_diagram_respects_the_source_and_target_of_its_arrows` | PASS |
| Mutation: the order of `∘` reversed in `compose/arrows.rs` | the test above | FAIL as expected, then restored |
| An approved composite keeps its canonical record after its component is relabeled (category member) and replaced (`MdctReplacement` to a new revision); it still runs to (3, 8); its bill and its released component cannot be rewritten (MC19) | `MathPatternUse.spec.js` "an approved composite stays reproducible…" | PASS |

## A design pattern in a use (Language.md 11.16; CompositionPlan A2, MC13–MC14, 26 December 2026)

| Requirement | Check | Result |
|---|---|---|
| The use of `PatternResidualBlock` takes the implementation that fits: one operation, so `ResidualLinear`; the name `g`, so `ResidualGated`; the records are those of the use that names it, the note `W042` names it | `stored_tests::a_design_pattern_in_a_use_takes_the_implementation_that_fits` | PASS |
| Two that fit (`x` alone: `ResidualGated, ResidualTanh`), two operations asked, no implementation: `M042` with the names; a retired one is not taken | same test | PASS |
| On the server: the implementations of a pattern of the database read when the text names it; the run of the use gives (3, 8); the bill names `PatResLinear`, never the pattern; `get#MathModelDefComposition` gives `PatBlock` among the users of the implementation and `get#MathPatternImplementations` the three implementations (MC14) | `MathPatternUse.spec.js` "the use of a pattern takes the implementation that fits it…" | PASS |
| On the server: two that fit, two operations, none: `M042`; a retired one and one whose `MdctImplements` starts tomorrow are not taken | `MathPatternUse.spec.js` "two implementations that fit, or none…" | PASS |
| A pattern is never a component: `store#MathModelDefComposition` refuses `MdctComponent` to it (E035), and a text written with it has no row to the pattern (MC13) | `MathPatternUse.spec.js` "a pattern is never a component…" | PASS |
| Mutation: the number of operations left out of the contract | the first test | FAIL as expected, then restored |

## Routing and recurrence with the operations of the language (Language.md 11.15; CompositionPlan A3, MC08–MC12, 26 December 2026)

The fixtures of HigherOrderPlan.md D2 and D3, worked by hand, written with `argsort`, slices, `gather`, sums and blocks
`∀`: no operator of their own. Reference provider and Candle.

| Requirement | Check | Result |
|---|---|---|
| Qwen (1, 2), (2/3, 1/3), 17/3; DeepSeek (1, 3), 12/7 and 2/7, 82/7; table (2, 3), 1.5 and 0.5, 16 (MC11) | `tests/patterns.rs` `the_policies_of_a_router_give_the_values_by_hand` | PASS |
| The same records choose (3, 2) with 14/19 and 5/19, 189/19, for the scores (0.05, 0.25, 0.70); a tie chooses the first (MC10) | `the_same_router_chooses_other_experts_for_another_token` | PASS |
| The state 2 then 3, the outputs 2 and 6; the state forgotten at step two gives 5 (MC12) | `a_state_carried_over_two_steps_gives_the_values_by_hand` | PASS |
| Two chains of a step, one weight: 2 → 3.5 and 1 → 1.5, one record for the weight (MC08, the state) | `two_uses_share_a_weight_and_keep_their_own_state` | PASS |
| Three blocks over `L = (1, 2, 3)` from the database: the records of the text, `b_1`, `b_2`, `b_3` in the order of `L`, the same at each reading (MC09) | `stored_tests::an_ordered_family_of_a_component_of_the_database_keeps_its_roles_and_order` | PASS |
| Mutation: `argsort` gives its positions reversed | the two router tests | FAIL as expected, then restored |
| A block `∀` inside a component used with `uses` | refused with `M039` (11.10); left for a later slice | NOT RUN |
| The sparse plan that skips the experts not chosen | a task of the provider; the text computes every expert | NOT RUN |

## Arrows composed in a definition, the categorical form (Language.md 11.14; CompositionPlan A1, MC04, 26 December 2026)

The third authoring form of the residual: `R ≔ add ∘ (id × F) ∘ duplicate`, `y ≔ R(x)`. Each application of an arrow
is rewritten into its formula before the expansion (`compose/arrows.rs`), so the diagram has the records of the
formula and every rule of 11.10–11.13 holds for it.

| Requirement | Check | Result |
|---|---|---|
| `Residual` written with arrows, in `Block` with `Linear`: the seed of `y ≔ x + F(x)`, byte for byte; the same through an arrow `S ≔ id × F`; `tanh ∘ add ∘ duplicate` is `tanh(x + x)`, `mul ∘ (exp × id) ∘ duplicate` is `exp(x) ⊙ x` | `compose::arrows::tests::a_composition_of_arrows_gives_the_records_of_its_formula` | PASS |
| The diagram on the reference provider and on Candle: (2, 6) and (3, 8), (2, 4) with the identity (MC04) | `tests/formals.rs` `the_categorical_form_gives_the_values_by_hand` | PASS |
| `c ≔ a × b` of two vectors stays the cross product | `a_product_of_two_values_is_the_cross_product` | PASS |
| `M041`: a pair given to `tanh`, a value given to `add` or to `id × F`, a composition that gives a pair, a value used as an arrow, `R` read without being applied, `R(2 x)`, `R ≔ R ∘ id` | `an_arrow_against_its_rules_is_refused` | PASS |
| Mutation: `∘` applied left first | the two tests above | FAIL as expected, then restored |

## Indexing systems, the reader on records (Language.md 8.3; CoordinateSystemAxisPlan.md A3, 27 December 2026)

The order of an array's axes is the array's `coordinateSystemId`, a `CstIndexed` system with one `CoordinateSystemAxis`
per axis (`crates/math-engines/src/indexing.rs`). Nothing writes it yet: the checks read hand-written records back from
seed XML, with ids that sort against the order of the members.

| Requirement | Check | Result |
|---|---|---|
| Without the `TensorAxis` references, I × K and K × I leave the same records (the case that blocked the old plan) | `crates/math-lang/src/axis_tests.rs` `without_the_axis_references_i_by_k_and_k_by_i_leave_the_same_records` | PASS |
| [[1,2],[3,4]] over I × K and K × I: (a,c) (a,d) (b,c) (b,d) and (c,a) (c,b) (d,a) (d,b) (AX08) | `the_same_numbers_over_i_by_k_and_k_by_i_name_their_places` | PASS |
| Other ids, another record order, no label (AX10, AX13) | `the_ids_and_the_order_of_the_records_do_not_change_the_places` | PASS |
| I × I, and I × 3 × K with its positional axis (AX09) | `a_repeated_set_and_a_positional_axis_between_two_sets_keep_their_places` | PASS |
| A set of a definition, a size by a scalar, a tuple set (AX07, AX14, AX15) | `every_kind_of_axis_is_read_as_its_kind` | PASS |
| An array without a system is positional (CS02); one system read alike by two arrays (CS05) | `an_array_without_a_system_is_positional`, `one_system_is_read_alike_by_two_arrays` | PASS |
| `E045`: a frame without space, an axis missing, past the rank or negative, of no kind, with a field of another kind, a group of another set or not an `EnumGroup`, a set naming nothing, a tuple set that is the array, an indexing system with a space; `E011` for a record not there (CS01, CS03) | `a_system_that_breaks_a_rule_is_refused` | PASS |
| Mutation: members not sorted by `sequenceNum` | the tests above | 3 FAIL as expected, then restored |
| The review of 9009df8: a member without a place, two at one place, one name under two ids are `E006` (P0.1) | `a_group_whose_order_is_not_one_order_is_refused` | PASS |
| A `Vector`, a `Matrix` and a `Tensor` with one id read their own systems (P0.2) | `an_array_is_named_by_its_entity_and_its_id` | PASS |
| A rank missing, not a whole number, negative, past 64, not that of the shape or of the `TensorAxis` is `E045` (P0.3) | `a_rank_that_is_not_read_is_refused` | PASS |
| G in the order (v3, v1, v2), (e2, e1): B = [[1,0],[0,−1],[−1,1]], B·(5,2) = (5,−2,−3), columns sum to 0; an axis over its vertices has no stored order, `E045` (CS06, CS07) | `the_incidence_of_a_graph_in_a_given_order_is_the_one_by_hand` | PASS |
| Records of a role or entity the server does not read, or with no role, are `E045` (CS09) | `records_of_a_collection_the_server_does_not_read_are_refused` | PASS |
| A bare array names one system: in a frame it has no time axis, in an indexing system no frame (CS11) | `an_array_names_one_system_and_a_trajectory_keeps_its_frame_on_its_path` | PASS (the limit holds) |
| I × K and K × I differ only by their indexing systems, whose axes name I, K and K, I in order (AX08) | `without_the_axis_references_i_by_k_and_k_by_i_are_told_apart_by_their_indexing_system` | PASS |
| A stored component copies the systems of the arrays it copies, no other (AX20) | `stored_tests` (9 tests) | PASS |
| 14 goldens: only the new systems and the arrays' `coordinateSystemId` added | `positive_corpus_matches_goldens` | PASS |
| The compiler without the old `TensorAxis` references: every crate test but the goldens passes | per crate, `cargo test --release --locked` | PASS (mutation, then restored) |
| A historical result read from its indexing system: frozen groups, members, set symbols from their types (AX21, AX23) | `test/MathResultAxes.spec.js` | PASS |
| Full verification of A4–A5: crates 641 passed, 0 failed (5 ignored); worker ok; moqui-math 252 passed, 0 failed, 1 skipped; compliance 20/20; ComputePrep 11/13 (the two known failures) | `full3.sh` | PASS, but the moqui-math feature time is 175.7 s over the budget of 165 s: one feature of `MathLearning` (a learned array in a file, a set of 10 000 members) takes 40–77 s since the frozen orders of R020 (0.3 s before), whatever this step does; not raised, to be fixed |
| A trajectory keeps its frame on its `ParametricPath` and its time on its `TrajectoryPoint`: order (c, b, a) by `sequenceNum`, times 0, 500, 1000 ms, value (0.5, 0, 0) at 0.25 s, World points (1, 2, 0), (1, 3, 0), (0, 4, 0), Gram I, frame unchanged (CS11) | `test/MathTrajectoryFrame.spec.js` | PASS; with two base vectors swapped, FAIL as expected |
| Mutations: the old defaults of place and rank, the collection check removed | the tests above | FAIL as expected, then restored |

## The frozen orders removed; a result valid for its model (Language.md 11.1; FrozenRemovalPlan.md B0–B3, B5, 28 December 2026)

| Check | Test | Result |
|---|---|---|
| Before the removal: one run of `learn_scale` over 10 000 members writes 20 002 records for the order of one axis, the feature 40–77 s (F05) | `test/MathLearning.spec.js`, measured on 27–28 December | recorded |
| No `MathSet_` group, no copied member; a result's set axes name the set's type only, no group; a second run writes no `EnumGroup` (F06–F08, F15, F36) | `test/MathResultAxes.spec.js`, feature 1 | PASS |
| A run from text without persist writes no indexing system (F17) | same | PASS |
| `P = A B` read back by member names, its axes naming I and K, the members from the model's groups: east·low 12, east·high 7, west·low 45, west·high 16 (F12) | same | PASS |
| The model written again with J in another order: another `modelHash`, its earlier `P` as an input is `E031 … was changed after the run`, never read in the new order; the new run's `P` read again gives [[24, 14], [90, 32]] (F20, F23, F25, AX24) | same | PASS |
| A `replace` whose definition drops a set that a stored result names is refused by the database key, naming it; the model runs as before (F27) | feature 2 | PASS |
| The model written again without its `where` after a run is not refused (its group is named by no result) | feature 2; `MathRun`, E001–E006 | PASS |
| Members given to the run: the result's axis names the same type, no group (F18) | feature 2 | PASS |
| The feature over 10 000 members (F38) | `test/MathLearning.spec.js` | PASS, 0.28 s |
| The old features, asserting `MathSet_` groups and `E039`, are replaced: they would fail on the new code by construction (no group is a `MathSet_` one, nothing gives `E039`) | — | replaced |
| A description and the name of a definition left out of the computational identity; a size and a set's symbol not (F26) | `the_computational_identity_leaves_out_documentation_only` (math-ir) | PASS |
| The header's text written again: the same `modelHash`, the earlier result read as an input ([4, 8]); a value changed: `E031` (F26) | `test/MathResultAxes.spec.js`, "a description written again…" | PASS |
| An indexing system named by an array outside the model kept, with its axes, by the model's `replace` (CS05, F16) | `test/MathResultAxes.spec.js`, "an indexing system that an array outside the model names…" | PASS |
| Mutation: the protection taken out | same | FAIL as expected (`replaced == null`), then restored |
| A run's `modelHashVersion` 2 reused; 3 and the text "2" refused as not known; the field taken out read as version 1, whose hash differs (F26, orchestrator review of eb48956) | `test/MathResultAxes.spec.js`, "a description written again…"; full3.sh: moqui-math 254 passed, 0 failed, 1 skipped, 155.7 s of feature time | PASS |
| Full suite at the frozen removal, within 165 s (F39) | `full3.sh` at 1e4ee2d: moqui-math 253 passed, 0 failed, 1 skipped, 53.2 s of feature time | PASS |

## Graph matrices invalidated by who changes the graph; TensorAxis of seven fields (Graphs.md, Validity; Language.md 8.3; FrozenRemovalPlan.md B4, B8, 28 December 2026)

| Check | Test | Result |
|---|---|---|
| `invalidate#GraphMatrices` empties the four matrix fields of the Graph, or the ones it is given, and keeps the `Matrix` records (F31, F32) | `test/MathGraphValidity.spec.js` | PASS |
| An unknown word in `matrices` refused with the words it may be | same | PASS |
| A graph that names no matrix is not written | same | PASS |
| `get#GraphMatrix` with `persist`: the lock on the Graph row, the computation and the write in one transaction; a rollback leaves neither the matrix nor the field | same | PASS |
| A vertex or an edge written without the service leaves the field as it was: the contract is the writer's, not an automatism (no EECA) | same | PASS |
| Cost: the invalidation 3 ms; the Laplacian of 2000 vertices computed again in 615 ms | same, logged | recorded |
| No caller of `invalidate#GraphMatrices` outside its spec, mantle-compliance included, before its C4.1 | `grep` over the components | PASS |
| `TensorAxis` has the seven fields; the six retired ones, the two indexes and the relation to `Uom` gone (F42, AX32, AX33) | `entity/MathEntities.xml`; `axis_tests.rs` `no_tensor_axis_carries_a_retired_field` | PASS |
| No writer of the six fields: the compiler, the run's results, the corpus goldens (AX05) | same; the 14 goldens | PASS |
| No reader of the six fields on the production path: sizes, sets, tuples and scalars come from the indexing system (F43, AX36) | `model.rs` `axis_refs`, `stored.rs`, `compose.rs`, `closure.rs` | PASS |
| The worker image built before B8 read the sets from the retired fields: 8 features of MathHighs and MathTraining failed with "the size of … is not given". The image is rebuilt in every full verification from now on | `podman/build-worker.sh`; the 4 specs again | fixed, 27 of 27 |
| Full verification of B4 and B8 | `full3.sh`, the worker image rebuilt: crates 642/0/5; moqui-math 261 passed, 0 failed, 1 skipped, 85.0 s of feature time (budget 165 s); mantle-compliance 20/20; ComputePrep 11/13, the known nvidia-smi and fencing-token failures | PASS |

## The spaces of a matrix and of a map, additive (Language.md 8.3; orchestrator B7A, 28 December 2026)

| Check | Test | Result |
|---|---|---|
| The spaces of a change of coordinates on its `Transformation`, from its two coordinate systems; its matrix with none; the golden changes by that alone (AX34, AX35) | `positive_corpus_matches_goldens` (matrix_decompositions) | PASS |
| Point tables and matrix samples of a sampled function in one `vectorSpaceEnumId`; another space refused ("in another space than the first") | `test/MathSampled.spec.js` | PASS |
| Specs that write matrices by hand (views, frames, transformations, trajectory, result axes) on the new fields | MathViews, MathFrames, MathTransformation, MathTrajectoryFrame, MathResultAxes, MathSampled: 32 features | PASS |
| `Matrix.domainSpaceEnumId` and `codomainSpaceEnumId` kept, deprecated: moqui-math neither writes nor reads them; mantle-compliance, which still writes them, unchanged | mantle-compliance ApplicabilityMath, NormProjectReadiness, CategoryObjectScope, ApplicabilityMatrixF4: 20 of 20 | PASS |
| Full verification | `full3.sh`, worker image rebuilt: crates 642/0/5; moqui-math 261 passed, 0 failed, 1 skipped, 57.0 s of feature time; compliance 20/20; ComputePrep 11/13, the known two | PASS |

## The space of a coordinate system declared (Language.md 8.3, M046; orchestrator §C, 28 December 2026)

| Check | Test | Result |
|---|---|---|
| 2D rotation: systems in `Eng2DEuclideanSpace`, the map `TtLinearMap` with both spaces, the matrix without space | `frame_tests.rs` `a_rotation_of_the_plane_is_a_linear_map_of_r2` | PASS |
| 3D rotation: `Eng3DEuclideanSpace` | `a_rotation_of_space_is_a_linear_map_of_r3` | PASS |
| Homogeneous 4 × 4 between systems in ℝ³: spaces `Eng3DEuclideanSpace`, `TtLinearMap` (linear on homogeneous coordinates) | `a_four_by_four_between_systems_of_r3_is_the_homogeneous_form_of_an_affine_map_of_r3`; `matrix_decompositions` golden | PASS |
| A 4 × 4 that no change of coordinates uses: no coordinate system, no space on any matrix | `a_four_by_four_that_no_change_of_coordinates_uses_has_no_space` | PASS |
| ℝ^n with n = 5: `EngNDEuclideanSpace`; 5 × 5 and 6 × 6 accepted, 4 × 4 `M046` with its size | `r_n_takes_the_n_dimensional_group_and_checks_n` | PASS |
| Systems of two spaces, a matrix of the wrong size, no `in`, a space that is not ℝⁿ: `M046` | four tests in `frame_tests.rs` | PASS |
| A point table without declared space gets none | `test/MathSampled.spec.js` (B7A) | PASS |
| Persisted: the systems' and the map's spaces in the database; read back from the records alone; the text without `in` refused, the stored model unchanged | `test/MathFrames.spec.js`, "the space of two systems is declared…" | PASS |
| Run without the text | — | not possible: no engine runs a change of coordinates (`E013`), before and after this change; OpenWork.md D9 |
| Full verification | `full3.sh`: crates 651/0/5; moqui-math 262 passed, 0 failed, 1 skipped, 51.0 s of feature time; compliance 20/20; ComputePrep 11/13, the known two | PASS |

## Feature time of moqui-math, measured without a build running (orchestrator §D, 28 December 2026)

Three runs of the whole suite at `ff41d7c`, back to back, no compilation, the same database setup: 50.3 s, 48.8 s,
49.1 s of feature time (budget 165 s). The reference `1e4ee2d` measured 53.2 s. The 125–156 s reported before were
taken while crates and the server compiled on the same machine: no regression. No scenario is moved to
`test/acceptance/`. The ten slowest features (median of the three runs):

| Median | Runs | Feature |
|---|---|---|
| 3.35 s | 3.35, 3.89, 3.23 | MathFromDb: every model of the corpus, loaded with persist, reads back from the database |
| 1.80 s | 2.58, 1.80, 1.77 | MathPipeline: every value between, on two observations with windows of different number and length |
| 1.37 s | 1.37, 1.59, 1.15 | MathBlocks: one stored model runs at any depth, also at once |
| 1.19 s | 1.08, 1.19, 1.42 | MathRobot: the closed inverse of a spherical wrist gives every solution |
| 1.13 s | 1.13, 1.00, 1.37 | MathCases: the large reactor has three steady states |
| 0.94 s | 0.94, 0.92, 0.98 | MathStoredComponents: a component replaced while a text that uses it is written |
| 0.82 s | 0.82, 0.69, 0.84 | MathGraphValidity: the cost left to the writer |
| 0.80 s | 0.76, 0.80, 0.93 | MathLearning: what was learned on the rows that train predicts new rows |
| 0.79 s | 0.69, 0.79, 0.81 | MathPipeline: records made from the seed alone give the same digits |
| 0.78 s | 0.70, 0.78, 0.78 | MathLearning: a learned value that does not fit stops the model |

Not done: three runs of `1e4ee2d` (it needs the component checked out at that revision, over an uncommitted change
of the working tree), and the count of database operations (the suite log does not have it).

## B7B, the deprecated spaces of a matrix removed (29 December 2026)

| Check | Test | Result |
|---|---|---|
| mantle-compliance at `bf73307` (C4.1) writes neither `Matrix.domainSpaceEnumId` nor `codomainSpaceEnumId` and guards its reads with `isField`; its applicability matrix is no longer in `Graph.adjacencyMatrixId` | read on GitHub and in the checkout, fast-forwarded | PASS |
| Baseline before the removal: the whole mantle-compliance suite | `suites.sh mantle-compliance`: 110 of 110 | PASS |
| The two fields, their relationships and the index removed; the converter of the old derivative rows and the two legacy fixtures without them | `entity/MathEntities.xml`; `scripts/tests/test_convert_function_derivatives.py` 10/10; `test/MathLegacy.spec.js` | PASS |
| Full verification against the final schema | `full3.sh`: crates 651/0/5; moqui-math 262 passed, 0 failed, 1 skipped (89.6 s of feature time, load of the machine during the run not known); mantle-compliance, the whole suite with the C4.1 specs, 110/110; ComputePrep 11/13, the known two | PASS |

## R6, structural metadata from the entity definitions (29 December 2026)

| Check | Test | Result |
|---|---|---|
| Primary keys from the XML: the same key as the hand-written function on every record of the seeds | temporary comparison over the 6771 records of `data/`, `test/` and the fixtures; then `the_key_of_a_record_is_its_primary_key_from_the_xml` | PASS |
| Numeric fields and defaults from the XML: 308 numeric fields of moqui-math as the list had; 26 computed and 11 literal defaults | `the_numeric_fields_are_those_of_the_entities`, `the_canonical_defaults_are_those_of_the_entities` | PASS |
| What a field names: rule 3 by name, checked against the relationships; only the nine `ct` `…NaturalTransformationId` change (no longer followed as a `Transformation`) | `a_field_names_what_its_relationship_names` | PASS |
| The order of deletion against the foreign keys: five exceptions, each explained | `the_order_of_deletion_follows_the_foreign_keys` | PASS |
| Effective definitions of the server (framework and every component, MR Moqui's `EntityModel`) against the generated ones: 100 entities, same keys, fields and resolved key maps; the extensions of other components only add | `tests/entity_metadata.rs` | PASS |
| The copies of the framework's basic definitions and vocabulary rows equal the originals | `basic_entities_are_the_framework_s`, `the_framework_vocabulary_is_the_framework_s` | PASS |
| XSD: `MathEntities.xml`, `MathViewEntities.xml` and the copy validate against `mr-entity-definition.xsd`; field and relationship types are the XSD's | `xmllint --noout --schema`; `the_base_schema_follows_the_mr_moqui_xsd` | PASS |
| Standalone: the repository alone, outside MR Moqui, `--locked --offline` | math-ir, math-lang, math-text 114/0/1; math-engines 498/0/2; worker 6/0/0 | PASS |
| A field added to `MathEntities.xml` is in the generated metadata at the next build | a probe field `r6ProbeField` in the standalone copy, rebuilt in 1.2 s | PASS |
| Round trip `.math → seed XML → MathIr → seed XML` on the whole corpus | `corpus_round_trips_through_math_ir`, in the checkout and standalone | PASS |
| The worker image, whose build context now carries `entity/MathEntities.xml` | `podman/build-worker.sh`, `podman/test-worker.sh` | PASS |
| Full verification | crates 662/0/5; moqui-math 262 passed, 0 failed, 1 skipped (48.9 s of feature time, with the rebuilt image); mantle-compliance 110/110; ComputePrep 11/13, the known two | PASS |
| Entity lint of the checkout | `moqui lint --entities`: 67 errors in all components, 13 of moqui-math (millisecond fields, a date in a key, an unbounded JSON) and one seed text of moqui-device, all from before R6 | open, M4 in OpenWork.md |

## M4 and D9: microseconds, dated identifications, changes of coordinates that run (final plan §2–§5, 29 December 2026)

| Check | Test | Result |
|---|---|---|
| M4.1 times and durations in whole microseconds (`number-integer`, BIGINT); means and sums of squares in float fields; waypoint times t_i = round(i·D/(N−1)), the gateway's `timeOffsetMs` written as exact text | release-checks TM01–TM17: moqui-device `Device.spec.js` (2, 61, 1001, 2001, 8001 waypoints; refusals), `MathTimeFields.spec.js`, `MathSampled.spec.js`, root `a_duration_is_stored_in_whole_microseconds`, converter 11/11 | PASS |
| M4.2 `MathModelDefIdentification` with a sequenced id per period (K1): seed reload, corrected fromDate, contiguous, future, expired and returning periods, revisions, two registries, audit with its identity, twenty ids at once; round trip and not in a closure | release-checks ID01–ID13: `MathIdentification.spec.js` 3/3; math-ir `an_identification_round_trips_and_stays_out_of_the_closure` | PASS, ID10 PARTIAL |
| M4.3 `TensorElement.indicesJson` removed: no reader; 434 attributes out of goldens and fixtures | every corpus, engine and suite test on the coordinates alone | PASS |
| D9 the type tells ℝ⁴ homogeneous 5 × 5 from ℝ⁵ linear 5 × 5; point, free vector, keyboard form; identity, rotations, translation, composition, inverse; malformed (M046, E046 on Reference, Faer, Candle), singular (E023), incompatible systems; ℝ⁴; reload without source; parity | release-checks D901–D911: `frame_tests.rs` 16, `tests/frames.rs` 9, `tests/candle.rs` (coverage and host steps) | PASS |
| Mutations | the blocks read from the matrix instead of the map: the run accepted a last row (0, 0, 0.5, 1) on Reference (the test failed, then passed with the fix); the arrow rule without the names on both sides: `lim_{k→∞}` of the formulas of books read as a name (the test failed, then passed) | PASS |
| Found on the way | `pub mod frames` placed under `#[cfg(feature = "argmin")]` broke the worker image (its build has no argmin); `matrix_decompositions.math` related two systems of ℝ³ by a 4 × 4 that is no homogeneous form: now declared in ℝ⁴; the device spec's refusals kept the errors of the call before | fixed |
| Full verification | crates 680/0/5; worker image and worker tests; moqui-math 263 of 267 and, after the fix of the three new features, `MathIdentification` 3/3 and `MathTimeFields` 1/1; mantle-compliance 110/110; moqui-device 53 of 61 with 5 ignored, `Device` 9/9 after the fix, ComputePrep the known two | PARTIAL: reruns of the fixed specs alone do not exclude a regression in the others; the whole run on one revision is in the next section (review of 29 December) |
| Entity lint | `moqui lint --entities`: no error on moqui-math; moqui-device `date-in-key` on `DeviceMathModel.fromDate` (its owner's) | PASS for moqui-math |
| Script lint | `moqui lint --scripts`: the new rule `script-lib-copy` in moqui-device `Compute.js`, `DevicesApp.js` and the catalog's `CatalogTime.js`, none written in this block | reported to the owners |

TM16 with the native ONNX planner (debug build with the `onnx` feature, `trajectory_native_test`, ONNX Runtime 1.31): the last
point lands at the asked duration, 1 s by default and 2.5 s, the inference latency measured apart; `Device` 10 passed, the
three OpenVLA features ignored (they need the HTTP fixture). moqui-device `21f4a95`.

## Review of M4 and D9: block A (29 December 2026)

The orchestrator's review of `b291a01`, `2d04fdf` and moqui-device `21f4a95`; every result below is from one revision
of the code, the specs fixed after the whole run were run again whole.

| Check | Test | Result |
|---|---|---|
| A1 the planner numbers its samples 1 … N, as moqui-math (`services.rs`, `sampled.rs`) and the recipe export do; code and name follow (WP0001) | RV01: a trajectory of the native ONNX planner, linked to a DeviceConfig and exported untouched | PASS |
| A2 `breakDuration`, planned/actual pause, latency and jitter in whole microseconds (no reader used them); settling, rise and peak times documented in seconds; the PLC protocol has no pause field (OpenWork D12) | TM18, TM19 `MathTimeFields.spec.js` | PASS |
| A3 waypoint times in whole numbers, floor((2kD + m)/2m) with BigInt; `trajectory-waypoint-max` (100000) before the list | TM20, TM21 `Device.spec.js` | PASS |
| A4 ID10: two simultaneous PostgreSQL transactions (testkit `parallel`, own connections), one committed and one rolled back | `MathIdentification.spec.js` | PASS |
| A5 a change of coordinates needs n and the size known in the text (M046) | D912 `frame_tests.rs` | PASS |
| A6 a dimension is a whole number of 0 or more below 2⁵³ (new `M047`) | D913 `frame_tests.rs` | PASS |
| A7 the linear part of a change of coordinates is invertible: M046 in the text, E046 at the run on three engines; an oblique frame and a singular product stay valid | D914 `frame_tests.rs`, `tests/frames.rs`, math-ir `frames` | PASS |
| A8 the stored D9 example run by id from its records on Reference, Faer and Candle | D915 `MathFrames.spec.js`, `tests/frames.rs` | PASS |
| A9 Language.md 8.3 without the contradiction; the `TtBinaryLin` parent against `TotSingle` left to the catalog review (OpenWork D11) | D916 | PASS (decision recorded) |
| Mutations | the compiler changes of A5–A7 removed: the four new tests fail, and pass with them | PASS |
| Found on the way | applying a linear map read its matrix, not the map, so its check ran only when the run asked for the map itself: it now reads the map (`T⃗_{a→b}` names a linear map too), as D9 did for the homogeneous form | fixed |
| Crates | 689 passed, 0 failed, 5 ignored; `--locked` | PASS |
| Worker | image rebuilt, worker tests | PASS |
| `moqui check` | rc 0 | PASS |
| Entity lint | nothing on moqui-math; moqui-device `date-in-key` on `DeviceMathModel.fromDate` (its owner's) | PASS for moqui-math |
| Script lint | on moqui-math only `CatalogTime.js` (the catalog agent's); moqui-device `Compute.js`, `DevicesApp.js` | reported to the owners |
| moqui-math | 270 features: 270 passed, 0 failed, 0 ignored, 0 skipped (the fake worker built, so `MathWorker` runs) | PASS |
| mantle-compliance | 120 features: 120 passed | PASS |
| moqui-device | 63 features: 55 passed, 2 failed, 6 ignored, 0 skipped. Failed: ComputePrep nvidia-smi without an NVIDIA device, ComputePrep fencing token, the known baseline (OpenWork D8). Ignored: the three OpenVLA features (HTTP fixture), the two native ONNX features, the SFTP export | PASS but the known two |
| moqui-device native ONNX | 15 features: 12 passed, 3 ignored (OpenVLA) | PASS |
| Not ours | every suite reports `mr-boss/data/demo/80Marketing.xml` not loaded (a call ECA of mr-boss), which makes the runner's exit code 1 with no failed feature | noted |

Three of my new specs failed in the first whole run and were fixed before the reruns: the half-rounding case asked 3
waypoints in 1 µs, which the service rightly refuses (now 3 in 3 µs: 0, 2, 3); `list().toArray()` is not in the MR
entity list; an evaluation has no solver status, so `status == "Solved"` was the wrong expectation.

## Review of 6ad12d3: A10–A13, D11, D12 (29 December 2026)

The orchestrator's review of moqui-math `6ad12d3` and moqui-device `9e1a40a`. Every result below is from one run on
one revision of the code (the changes of this section on those two commits); nothing was changed after the run.

| Check | Test | Result |
|---|---|---|
| A10 `trajectory-waypoint-max` from MoquiConf.xml only: missing, not a number, fractional, zero or negative refused; the `\|\| 100000` default removed (with `"bad"` the limit was off: `NaN` compares false) | TM22 `Device.spec.js`, `withConf` | PASS |
| A11 a change of coordinates needs the n of both systems and their equality: `da.or(db)` took the n of one for both, so ℝⁿ without value against ℝ⁵ was a change of ℝ⁵ | D917 `frame_tests.rs`, the six cases | PASS |
| A12 the literal values of a matrix are counted before any list of rows × cols; checked product; the LU at translation up to side 512, above it the run's E046 | D918 `frame_tests.rs` | PASS |
| A13 four answers of the check, each with its message: singular, singular at the working precision, not finite, not square; the matrix divided by its largest entry first | D919 math-ir, math-lang, math-engines | PASS |
| D11 `TtLinearMap`, `TtHomogeneousMap` under `TtUnaryLin`; nothing reads those parents | D920 | PASS |
| D12 a timed pause (`breakDurationMicros` ≠ 0) refused by the recipe export, naming point and duration; protocol unchanged | TM23 `Device.spec.js` | PASS |
| Mutations | A11: the old `lower.rs` translates ℝⁿ unknown against ℝ⁵ (the test fails); A12: the old `literal_last_row` aborts the test process allocating 72 PB | PASS |
| Found on the way | A12 was worse than an allocation: a text declaring the homogeneous form of a map of ℝ^{2⁵²−1} aborted the process that translated it, the server included | fixed |
| Crates | 693 passed, 0 failed, 5 ignored; `--locked` | PASS |
| Worker | fake worker built, image rebuilt, worker tests rc 0 | PASS |
| Server build, `moqui check` | rc 0 | PASS |
| Entity lint | nothing on moqui-math | PASS |
| Script lint | on moqui-math only `CatalogTime.js:5` (`script-lib-copy`, the catalog agent's file): to be resolved before the release by its owner | open, reported |
| moqui-math | features 270: 270 passed, 0 failed, 0 ignored, 0 skipped; runner exit code 1 (below) | PASS (features) |
| mantle-compliance | features 120: 120 passed; runner exit code 1 (below) | PASS (features) |
| moqui-device | features 65: 57 passed, 2 failed, 6 ignored; runner exit code 1. Failed: ComputePrep nvidia-smi without an NVIDIA device and ComputePrep fencing token, the known baseline (OpenWork D8): ComputePrep stays FAIL | FAIL (2 known) |
| moqui-device native ONNX | features 17: 14 passed, 0 failed, 3 ignored (OpenVLA); planner → recipe with the new A10 and D12 features | PASS |

**The runner's exit code.** Every suite ends with exit code 1 and no failed feature of its own (moqui-device has its
two known ones). The cause is the demo data, not a test: `mr-boss/data/demo/80Marketing.xml` is not loaded because
storing `TaxAuthorityParty BOSS_SAL_TAX_RETAIL` calls `CallServices.create#CallLink`, whose pre-service ECA
`CallLinkAtHome` (mr-mantle `service/LinkHousehold.secas.xml`) reads
`component://framework/service/org/moqui/agent/AccountPolicy.js`, and that script is not in the framework checkout.
Reproduced on the baseline: the file is in upstream `moqui/mr-moqui` master and not in `moqui-industrial/mr-moqui`
`codex-workbench` (`a132897d6`, also not at its newer `e704df84c`), while mr-mantle main (`cb5a547bc`) already uses it
(`HouseholdShares.js`, `CalendarServices.xml`). Nothing of moqui-math, mantle-compliance or moqui-device is involved;
no external component was changed. It ends when codex-workbench takes the upstream script.

## Block B1: the empty set, membership and the finite quantifiers (Language.md 8.18)

On 3f9d61d with the B1 changes, everything on one revision. The rule of B0.1 changed four tests that held the old one
("an empty set is an error"): an empty set is now a valid binding, data that do not fit it is `E003` ("c has 2 values
but J is empty"), `E002` is a tuple set without tuples only, and `test/math/errors/empty_set_in_where` is removed.

| Check | Test | Result |
|---|---|---|
| B0.1 `∅`/`{}` a group of the set's type without members; `let J be a set` no group; `where J = ∅` and `J: []` valid; a set not given `E001`; `A·B` with J empty is 0₃ₓ₄ | B101 `empty_sets.rs`, `set_tests.rs`, `MathSets.spec.js` | PASS |
| ∀ ∃ ∃! over finite sets: 21 laws by hand (nested, ∈ ∉, data over a set, over ∅: ∀ true, ∃ ∃! false, Σ 0) on Reference, Faer, Candle, alone and together | B102 `quantifiers.rs` | PASS |
| B0.2 the domain is the set's: Σ_{x∈C} 1/x = 3/2, ∀ x ∈ C: 1/x > 0, ∃ x ∈ C: log x = 0; no 1/0 or log 0 computed | B102 | PASS |
| M048 and M018: nine refusals with code and reason (ℝ, a scalar, several letters, ∃! of several variables, a body without the variable, a model member as a number, ∈ against a set without fixed numbers, bound twice) | B103 `set_tests.rs` | PASS |
| B0.4 renaming the bound variables gives the same records | B104 | PASS |
| Stored and run again from the model id alone; ∃ a `TtTensorAny` read from the records | B105 `MathSets.spec.js` 3/3 | PASS |
| A block over an empty set: no iteration, h⁽ᴸ⁾ = h⁽⁰⁾, y = 1 on three engines; a step value at depth 0 `E005` | B106 `blocks.rs`, `MathBlocks.spec.js` | PASS |
| Found on the way: `broadcast_shape` made [1] against [0] size 1 (index past the data, a panic on Reference and Faer); Candle's `any` refused an empty axis; a division by zero splitting a family over no member | B107 | fixed |
| Mutation | the bound-twice check off: the refusal test fails | PASS |
| R031 | empty and missing cases now explicit | PASS |
| Crates | 701 passed, 0 failed, 5 ignored; `--locked` | PASS |
| Worker | fake worker, image rebuilt, worker tests rc 0 | PASS |
| Server build, `moqui check` | rc 0 | PASS |
| Lints | entities: nothing on moqui-math; scripts: only `CatalogTime.js:5` (catalog agent's file) | open, reported |
| moqui-math | features 273: 273 passed; runner exit code 1 (the AccountPolicy.js demo-data error above) | PASS (features) |
| mantle-compliance | features 120: 120 passed | PASS (features) |
| moqui-device | features 65: 57 passed, 2 failed (ComputePrep nvidia-smi and fencing token, the known baseline), 6 ignored | FAIL (2 known) |
| moqui-device native ONNX | features 17: 14 passed, 3 ignored | PASS |
| Italian messages | the new ones in mr-l10n; untranslated back to the baseline of 20 | PASS |

## Block B2: sets made of sets, and the corrections of B1 (Language.md 8.18)

On 3bc265f with the B2 changes, everything on one revision. The framework under it is codex-workbench at ff4b9cf0a0
(upstream master merged: AccountPolicy.js is there); `Cargo.lock` follows the framework's lock (datamatrix 0.4.1, the
framework crates 0.165.1, quickjs-oxide 590e6d9), nothing else.

| Check | Test | Result |
|---|---|---|
| B2.0.1 synthetic names `ι⟨A⟩`, `χ⟨B,A⟩`: BC/A against C/AB gives p = 1, q = 0; names written `χAB`, `ιA` kept apart | B226 `set_algebra.rs` | PASS |
| B2.0.2 2^53−1 and 2^53 members exact, 2^53+1 `M001`; a member written twice `M014` (a tuple may repeat) | B227, B210 `set_tests.rs` | PASS |
| B2.0.3 letters of any alphabet (θ ∈ Θ, λ ∈ Λ); ∃! of a tuple vs nested ∃! | `set_algebra.rs` | PASS |
| B2.0.4 a body without the variable: the count identities, nothing evaluated over ∅ | `set_algebra.rs` | PASS |
| 20 laws fixed by the text (∪ ∩ ∖, comprehension, ⊆ ⊂ = ≠, another order) on Reference, Faer, Candle, alone and together | B202–B209 | PASS |
| 1024 pairs of subsets of five members on three engines, 32768 triples on the Reference, against BTreeSet | B203–B207, B211–B215, B230 | PASS |
| Subsets computed by the run: Σ_{x∈S} 1/v_x = 1.75, log on members only, the same model run again with S empty | B201, B218–B221, B231–B239 | PASS |
| A set given at the run (`let J be a set`): subsets, a subset of a subset, a cardinality in a later formula, another run with other members and size | B216, B232–B235 | PASS |
| Sizes 31, 32, 33, 63, 64, 65 | B229 | PASS |
| Stored and run again by the model id with other members; a run adds no group; S, T, P, R are `TpSubset`/`DtBool` | B223, B240, B245 `MathSets.spec.js` | PASS |
| A component of the database that computes a subset: records equal those of the text, the subset kept | B224 `stored_tests.rs` | PASS |
| Refusals: two carriers (also two sets of the run), a `let` of data, a computed subset as an axis (B222) | B217, B241, B222 | PASS / PARTIAL |
| Found on the way: `out ≔ S` recursed forever; `v_x` not renamed in a text composition; a copied subset lost its boolean type; a tuple `(1, 1)` refused as a set; a part `{x ∈ ∂Ω : …}` read its region; `3 ∈ E` went to `TtMembership` | | fixed |
| Not yet run | B228 (limits, with BM21), B243 (subsets after a model change), B244 connected models | NOT RUN / PARTIAL |
| Crates | math-engines 521, math-lang 115, root 49, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker | fake worker, image rebuilt, worker tests rc 0 | PASS |
| Server build, `moqui check` | rc 0 | PASS |
| Lints | the merge brings `script-lib-copy`: 7 in moqui-device (separate commit), `CatalogTime.js:5` (catalog agent) | open, reported |
| moqui-math | features 274: 273 passed, then MathSets 4/4 after the B1 spec took the new id `SetLaws_iotau27e8Eu27e9` | PASS (features) |
| mantle-compliance | features 123: 123 passed | PASS (features) |
| moqui-device | features 65: 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored | FAIL (2 known) |
| Runners | exit code 1: the demo data of mr-home (`homePhotos` adapter not registered) and mr-boss (ECA `CallLinkAtHome`), visible now that AccountPolicy.js loads | external, reported |
| Italian messages | the new ones in mr-l10n; untranslated back to the baseline of 20 | PASS |

## BM5 draft 1: the boolean buffer contract

Proposed to mantle-compliance (CB1, CB3) before the engine work, so that both components read the same bytes.
[BooleanBufferContract.md](BooleanBufferContract.md): any rank, the last axis packed LSB0, rows byte-aligned, padding
zero, a JSON manifest with the shape, each axis's member digest and the payload's SHA-256, eight checks with codes
BB001–BB008 in a fixed order. Fixtures written once and frozen in `test/fixtures/boolean/`.

| Check | Test | Result |
|---|---|---|
| 8 fixtures (∅, vectors of 8, 9, 65, matrices 3×5, 4×4, 5×139 with members, two planes 2×3×5): bytes, rows and checksums of `expected.json`; `4D` and `15 06 1F` as in the orchestrator's text | `boolean_contract.rs` (Rust decoder), `MathBooleanContract.spec.js` (the server's JavaScript, another decoder) | PASS, 2 + 2 |
| 13 invalid cases refused with their codes in both: version, rank 0, negative, fractional size, stride, product past 2^53, past the reader's limit, truncated, a byte too many, padding bit, checksum, members of another revision, bit order | same | PASS |
| BM17–BM21 at the level of the contract; the engines' codec comes with BM2 and BM5 | register | PARTIAL |

## BM0 and BM2–BM4: the survey and the boolean kernel

[BooleanAlgebra.md](BooleanAlgebra.md) surveys what the language, the seed and the engines already had for booleans,
sets and relations (every boolean a number 0 or 1, no packed representation), records the choices made and excluded,
and describes the kernel of `crates/math-engines/src/boolean`: `Universe`, `Subset`, `Relation`, `BoolArray`.
[BooleanBenchmarks.md](BooleanBenchmarks.md) fixes the method of BM7; [ContentArchitecture.md](ContentArchitecture.md)
surveys the content entities, `ContentBlob` and `RecordContent` (present in mr-mantle) and states the alternatives of
BM6 without deciding. No entity, seed or language change.

| Check | Test | Result |
|---|---|---|
| Every operation on the 32 × 32 pairs of subsets of a set of five, De Morgan; the laws on the 32³ triples | `boolean_kernel.rs` against `BTreeSet` | PASS |
| Sizes 0 … 513 at the edges of bytes and words: complement, cardinality, quantifiers, padding of the bytes written | same | PASS |
| Different sets of equal size, the same members in another order: refused | same | PASS |
| The boolean product against its definition, rectangular, sizes 0 … 130; identity, (AB)ᵀ = BᵀAᵀ, associativity, distributivity | same | PASS |
| R⁺, R* and reach on ten graphs and a renumbering, against a breadth-first search on adjacency lists | same | PASS |
| Every frozen fixture read by the kernel and written back to the same bytes and manifest; every invalid case refused with its code | same, `test/fixtures/boolean` | PASS |
| Sizes past the machine refused before allocation | same | PASS |
| Contract, a clarification: the axes' sizes and the presence of `memberDigest` where the reader expects members are checked under BB006, after the checksum (the frozen BB008 case changes the shape and not the axes). Both independent readers follow it | `boolean_contract.rs`, `MathBooleanContract.spec.js` | PASS |
| Not yet: the engines evaluate booleans on numbers still; persistence through the server (BM16, BM22), dense against sparse (BM23), the JavaScript writer (BM17) | register | PARTIAL / NOT RUN |
| Standalone: math-engines with no optional feature builds the kernel | `cargo check --no-default-features --lib` | PASS |
| Moving `sha2` to the dependencies of math-engines adds one line to the locks of the root crate and of the worker (`--locked` refused the first run) | `Cargo.lock`, `worker/Cargo.lock` | fixed |
| Crates | math-engines 532, math-lang 115, root 49, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| Lints | `CatalogTime.js:5` (catalog agent), entity names of mr-mantle: as before | open, reported |
| moqui-math | 276 features: 276 passed | PASS |
| mantle-compliance | 123 features: 123 passed | PASS |
| moqui-device | 65 features: 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |
| Italian messages | the kernel's 32 in mr-l10n; untranslated back to the baseline of 20 | PASS |

## BM7 and the kernel in the engines

[BooleanBenchmarks.md](BooleanBenchmarks.md): numbers 0 and 1, the kernel, fixedbitset and roaring on seven sizes and
seven densities, relations to ten thousand vertices (raw lines in `benchmarks/boolean-bench.csv`). The kernel is 13 to
380 times faster than numbers from a thousand members, of the order of fixedbitset; roaring only for very sparse sets.
Converting costs as much as one operation on numbers, so the Reference and Faer engines keep logical operations packed
from one to the next ([BooleanAlgebra.md](BooleanAlgebra.md), section 6). In-place operations added to the kernel.

| Check | Test | Result |
|---|---|---|
| Chains of ∧ ∨ ⊕ ¬ and ∃ on masks of 1 … 1000 elements against their definition, on Reference, Faer and Candle; a scalar and an `any` along an axis stay on numbers; a sum after a packed mask | `packed_logic.rs` | PASS |
| The packed path runs: with its ∨ replaced by ∧ the test fails on the Reference engine | same, by hand | PASS |
| In-place ∪ ∩ ∖ △ on the 32 × 32 pairs | `boolean_kernel.rs` | PASS |
| Every test of math-engines with the packed path | `cargo test --release` (532) | PASS |
| Crates | math-engines 533, math-lang 115, root 49, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| moqui-math, mantle-compliance | 276/276, 123/123 | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |

## BM3 in the language: the product of relations and the closures

[Language.md](Language.md) 8.19, decided on 30 December 2026: `R · S` (or `R S`) of two operands in 𝔹 is the product
of the boolean semiring, the semiring chosen by the declared type; `R⁺` and `R*` (ASCII `R^{+}`, `R^{*}`) are the
transitive and the reflexive transitive closures. Three values of `TransformationType` in the seed
(`TtRelationProduct`, `TtRelationClosure`, `TtRelationReflexiveClosure`); no entity, no field. Reference and Faer
compute them with the kernel, Candle on its tensors ([BooleanAlgebra.md](BooleanAlgebra.md), section 6).

| Check | Test | Result |
|---|---|---|
| The product follows the declared type; a number on one side keeps the product of numbers; ⊙ element-wise; 𝔹 unknowns stay numbers | `relation_tests.rs` | PASS |
| `R⁺`, `R*` and their ASCII forms; `a*b`, `a * b` products, `R^+` the pseudoinverse; `A⁺` of a real matrix and `R⁻¹` refused (M030) | same | PASS |
| B C, R², R⁺, R*, sᵀ R, R s, (R*)ᵀ · R against their definitions (paths by breadth-first search), 1 … 130 members, three densities, on Reference, Faer and Candle; the examples of 8.19 | `relations.rs` | PASS |
| Candle executes every operation it declares, the three new ones included; Providers.md lists them | `candle.rs`, `providers_doc.rs` | PASS |
| Crates | math-engines 535, math-lang 119, root 49, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| Lints | `CatalogTime.js:5` (catalog agent) | open, reported |
| moqui-math, mantle-compliance | 276/276, 123/123 | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |
| Italian messages | the 10 new ones in mr-l10n; untranslated back to the baseline of 20 | PASS |

In a debug build (2 MB test threads) `derivatives.rs`' thirteen nested derivatives overflow the stack, also with the
evaluator as it was before this change; the release build, which the verification uses, passes.

## B3: products of sets, relations by comprehension, quantifiers inside quantifiers

[Language.md](Language.md) 8.18, B3. What B2 refused as "the products of sets" is read as on paper: a quantifier or
an array of two indices inside a quantifier over a computed subset is computed over its carrier with the membership
written in, when the body is defined at every member; a comprehension whose condition has a quantifier is the array of
its condition; `∃! x, y ∈ A` is one pair; `∀ (x, y) ∈ A × B` is nested; `{(x, y) ∈ A × B | P}` is a relation, a
boolean `Tensor` marked `TpSubset`, with `|R|` its number of pairs and `∀ (x, y) ∈ R` over its pairs. A datum declared
in 𝔹 is a boolean where the operation takes booleans (it was refused by `¬`, `∧`, `∨` before) and stays 0/1 in
arithmetic. No entity, no field, no seed value.

| Check | Test | Result |
|---|---|---|
| The examples of 8.18 B3 by hand, two runs of one plan, on Reference, Faer and Candle: S, ∀ ∃, ∃ ∀, ∃! of a pair, the 6 pairs of P, \|P\|, ∀ and ∃! over P, ∀ over A × A, the members reached from X through R* | `products.rs` | PASS |
| A relation is TpSubset, DtBool, \|A\| × \|B\|, no Enumeration; `H_y ≔ ∃ …` is DtBool | `set_tests.rs` | PASS |
| Refused with their reason: a partial body over a computed subset with a second variable, a condition that does not read a variable of the pair, a pair over a non-relation, a wrong arity, a partial body over pairs | `set_tests.rs` | PASS |
| A relation computed by a stored component: records equal the text, still a relation | `stored_tests.rs` | PASS |
| Italian messages | the 9 new ones in mr-l10n, the 2 stale ones removed; untranslated back to the baseline of 20 | PASS |
| Crates | math-engines 536, math-lang 121, root 49, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| Lints | `CatalogTime.js:5` (catalog agent) | open, reported |
| moqui-math, mantle-compliance | 276/276, 123/123 | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |

## BM5: boolean buffers read and written as contents

[Language.md](Language.md) 8.6 and 11.1, [BooleanBufferContract.md](BooleanBufferContract.md) section 7. A `.bits`
file is a boolean array in the contract's form, its manifest `<file>.json` beside it: read by `where in … verified by`
for a symbol of 𝔹, written for a result of 𝔹 above `inline-result-bytes` (8 elements a byte instead of one). Two
seed values, `TCntBoolBitmap` (`TensorContentType`) and `TaeBoolPacked` (`TensorArrayEncoding`); the content
entities stay as they are (BM6).

| Check | Test | Result |
|---|---|---|
| `R ← "r.bits"` translates to `TCntBoolBitmap` and `TaeBoolPacked`; for a symbol of ℝ it is `M028` | `contents.rs` | PASS |
| The buffer is read with its shape and bits; another order of the set's members (same size), a manifest not checked by the directory's, a padding bit, a payload that is not its checksum's are `E020` with the contract's code | same | PASS |
| A boolean result over the limit is `.bits` + `.json`: content record, checksum, shape, stride; over J = {p, q, r} its axis has the digest of p, q, r and (1, 0, 1) is the byte 0x05 | `MathRun.spec.js` | PASS |
| Italian messages | the 8 new ones in mr-l10n; untranslated at the baseline of 20 | PASS |
| Crates | math-engines 536, math-lang 111, root 50, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` (math-lang after rewording two mentions of the manifest's field in Language.md, which its document check read as an entity field) | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| Lints | `CatalogTime.js:5` (catalog agent) | open, reported |
| moqui-math, mantle-compliance | 276/276, 123/123 | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |

## Comparisons in the boolean kernel

[BooleanAlgebra.md](BooleanAlgebra.md) section 6. The evaluator of Reference and Faer gives the bits of a comparison of
two arrays of one shape, or of an array and a number, directly, so a chain that starts with a comparison stays packed
from its first operation; ∃ and ∀ over it are a look at the words. No change to the language, the records or the
values.

| Check | Test | Result |
|---|---|---|
| The six comparisons, ∃ and ∀ over them, a conjunction of two, a matrix against a number: 1 … 1000 elements, three values of the number, on Reference, Faer and Candle, against their definition | `packed_logic.rs` | PASS |
| The packed path is the one used: changing `<` into `≤` in it fails the test on Reference | same, by hand | PASS |
| Crates | math-engines 537, math-lang 121, root 50, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| Lints | `CatalogTime.js:5` (catalog agent) | open, reported |
| moqui-math, mantle-compliance | 276/276, 123/123 | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |

## Counts, sets on both sides, reuse of boolean results, Rust and JavaScript, dense and sparse, the two planes

The orchestrator's review of 60afe6b, steps 1 to 7. [BooleanAlgebra.md](BooleanAlgebra.md) section 6,
[Language.md](Language.md) sections 5, 8.6 and 8.19, [RelationsForConsumers.md](RelationsForConsumers.md).

| Check | Test | Result |
|---|---|---|
| `|S|`, `∃!` and `Σ 𝟙` are the population count of a packed mask: sets of exactly k members, k = 0, 1, 2, 63, 64, 65, 127, 128, 129, 10 000, carriers with and without a partial last word, three engines (BM33) | `packed_logic.rs` | PASS |
| The packed count is the one used: adding 0.5 to it fails the tests on Reference | same, by hand | PASS |
| `∃!` stopping at the second member: considered, left out (one instruction a word) | BooleanAlgebra.md | decided |
| The comparison's `Vec<bool>`: writing bits straight into words measured on 4 000 000 elements, 0.518 s both ways; kept | timing test, removed | decided |
| Comparisons, ∧ ∨ xor, `^`, `atan2`, `where` over two sets of one length (`{a,b,c}`, `{x,y,z}`, `{b,a,c}`) are `M004`, as `+ − ⊙ /` were; from a component of the database as from the text, with its set bound or free (BM34) | `notation.rs`, `stored_tests.rs` | PASS |
| A boolean result kept as `.bits` is the input of another model; its consumer over the members in another order, or its producer changed: `E031` (BM22). Before, such a result went to the `.npy` reader | `MathRun.spec.js` | PASS |
| A writer in JavaScript, in the test only: the bytes and manifests of the 8 fixtures; its buffers read by the compiler and Reference; a run's 3×70 result read in JavaScript with the same bytes and SHA-256 (BM17) | `MathBooleanContract.spec.js` | PASS |
| The kernel against lists of pairs, n 1 to 300 at 0 … 100 %; graphs by their edges against `R*`, `R · R`, `|R*|` on three engines (BM23); no sparse form added | `dense_sparse.rs` | PASS |
| A `.bits` buffer over sets the run's inputs give is checked against them: another order `E020 BB006` (BM35). Before, not compared | `MathBooleanContract.spec.js` | PASS |
| The two planes of 8.19, by hand and on random relations, three engines; run from JavaScript by `mathModelId` with arrays and with the shared buffers of `test/fixtures/two-planes/` (BM36) | `two_planes.rs`, `MathBooleanContract.spec.js` | PASS |
| Italian messages | no new message; untranslated at the baseline of 20 | PASS |
| Crates | math-engines 542, math-lang 123, root 50, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| Lints | `CatalogTime.js:5` (catalog agent) | open, reported |
| moqui-math, mantle-compliance | 281/281, 123/123 | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |

## Sparse records, sets of products and text components, subsets between models

The orchestrator's review of f4c34a6, points 1 to 4 and the first checks of point 5. [Language.md](Language.md)
sections 5, 8.10 (a matrix or a tensor of the database kept sparse), 8.18 and 10 (E047).

| Check | Test | Result |
|---|---|---|
| A `Matrix` of `MtSparse` or a `Tensor` of `TtSparse` gives 0 to the elements it holds no record of, on Reference, Faer and Candle: equal to its dense form, ids in another order, booleans, rank 3, all zero, random products; the M7 grid against a sparse 3×3 record on Faer (BM37) | `sparse_records.rs` | PASS |
| A dense or untyped record missing an element stays `E015`; reading it as 0 is caught by the test | same, by hand | PASS |
| An element given twice, outside, negative or not whole; a `TensorElementIndex` not giving its `linearIndex`; `nnz` wrong; another storage field; a fill value other than 0: `E047` (BM38) | same | PASS |
| A model run over a matrix of the database turned sparse: the same values, its earlier result refused (`E031`); every component deleted: 0; `run#Transformation` writes only the nonzero components of a sparse record and its `nnz` (BM39) | `MathFromDb.spec.js` | PASS |
| `A x`, `A B`, `R · S`, `a · b`, `A \ B` over two sets of one length: `M004`; a text component bound to an argument over another set is refused as a stored one, once per occurrence; `Aᵀ`, `Aᴴ`, `A†` reverse their axes (BM40) | `set_tests.rs`, `MathNotation.spec.js` | PASS |
| `{x ∈ J | b_x}` of a datum in 𝔹 was refused (`M030` on `|T|`): now the subset of its true members | `set_tests.rs` | PASS |
| A subset computed by one model read by another: 2; the producer changed: `E031`; fresh: 3 (B243) | `MathRun.spec.js` | PASS |
| `run#ConnectedMathModels` passes a computed subset to a reader over the same members (n 2, `[1,0,1,0]`); over the members in another order: `E027` (B244) | `MathConnected.spec.js` | PASS |
| A computed subset as an axis: `M048` with the form over the carrier; B222 is a limitation of 0.1.0 (NEXT), its refusal B246 | `set_tests.rs` | PASS |
| The sizes of a run's arrays checked by the service before any engine, the worker's included | `services.rs` | done |
| `find` (R043) and the FEM settings of a run (R048): tests already there | `find.rs`, `physical.rs`, `MathFind.spec.js`, `MathRunSettings.spec.js` | PASS |
| Worker tests on a mismatch of a product: the translator refuses it now and the input binding refuses a wrong shape (`E003`); the two tests take a position outside its axis, known at the run only (`E014`, the transformation named) | `libtorch.rs`, `libtorch_protocol.rs` | PASS |
| Italian messages | 9 new rows; two over 255 characters (`LocalizedMessage.original`) shortened in the source and the row; untranslated at the baseline of 20 | PASS |
| Crates | math-engines 547, math-lang 124, root 50, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests (rerun after the two test changes), server build, check: rc 0 | PASS |
| Lints | `CatalogTime.js:5` (catalog agent) | open, reported |
| moqui-math, mantle-compliance | 283/284 and B244 rerun after its test text was fixed (7/7), 123/123 | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |

## Solver statuses, submissions, ONNX shapes, permissions, transactions, caches, sizes and stops

The orchestrator's review of f4c34a6, point 5: R041, R042, R044, R045, R047, R050, R051, B228.
[Language.md](Language.md) sections 8.5 and 8.6, [Providers.md](Providers.md).

| Check | Test | Result |
|---|---|---|
| Each status of Clarabel, argmin, HiGHS, SCIP and of a Pumpkin enumeration, injected into its mapping, is its own: full, approximate, no solution, limit, stalled (R044) | `status_tests` in the providers; worker tests | PASS |
| HiGHS and SCIP at a limit with no feasible point stopped with an error: now `TimeLimit`, `IterationLimit`, `Stalled` or `Unknown`, without values, as Clarabel; a limit with a feasible point is `Feasible` and says the limit in `messages` | same | PASS |
| A Pumpkin enumeration stopped before its first solution said `SomeSolutions`: now `Unknown` | same | PASS |
| The Clarabel message counts its solve calls (was a fixed "1 solve"); a second solve inserted on purpose fails three joint tests (R045) | `joint.rs`, `find.rs`, `physical.rs` | PASS |
| An ONNX output takes the codomain only in the same shape with axes of size 1 added or removed; `[2,2]` for ℝ⁴, `[0]` for ℝ³ and others are `E014`, before reshaped (R047) | `onnx.rs` | PASS |
| A caller without the permissions: nine services refused before reading, no value of the model in a refusal, no run, the model unchanged (R050) | `MathSecurity.spec.js` | PASS |
| A load rolled back with its caller's transaction leaves nothing, and then commits (R051) | `MathPersist.spec.js` | PASS |
| A model run again after `clearAllCaches`: the same hash and values (R042); a restart of the process is not possible in the harness | same | PARTIAL |
| An array over sets beyond `max-tensor-bytes` refused before computing, on the worker and on Reference (B228) | `MathWorker.spec.js` | PASS |
| argmin stops at the next evaluation of a stopped run, with no value; without the check the test fails (R041) | `stopped.rs` | PASS |
| Italian messages | no new message; untranslated at the baseline of 20 | PASS |
| Crates | math-engines 551, math-lang 124, root 50, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| Lints | `CatalogTime.js:5` (catalog agent) | open, reported |
| moqui-math, mantle-compliance | 288/288, 123/123 | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |


## Integer edges, decimals, keys and booleans, nonfinite values, meshes, vocabulary, inventory, register and freeze

The orchestrator's review of f4c34a6, point 5, the rest of the RELEASE rows: R002, R003, R007–R011, R013, R022–R026,
R032, R053, R055. [Language.md](Language.md) 2.3, 8.18 and the `E006` row, [Meshes.md](Meshes.md),
[EntityInventory.md](EntityInventory.md).

| Check | Test | Result |
|---|---|---|
| From JavaScript, ±(2⁵³ − 1), 2³¹ − 1, −2³¹, 0 and 2⁵³ + 2 come back from a run the same; the digit string 9007199254740993 is refused naming `inputs.a`; −0 comes back as 0 (R007) | `MathNumbers.spec.js` | PASS |
| 0.10 + 0.20 in a text and 0.10 given as a string are their nearest binary64 values, the documented contract (R008) | same | PASS |
| A JS `true` or `false` given to a datum in 𝔹 was refused as not a number: now 1 and 0 in every numeric input; `"Y"`, `"N"`, `"true"`, `""` and null refused by the input name (R009) | same; `services.rs` | PASS |
| `𝟙(b)` and `¬b` of a scalar `let b ∈ 𝔹` were `M030`, as if b were a number: now a boolean where booleans are taken, as a vector in 𝔹 (R009) | `set_tests.rs`; `MathNumbers.spec.js` | PASS |
| Members `00017`, `17`, `0`, `false`, `Y`, `N` are six names, each read by its own (sum 63); a member of no name was taken: now `E006`; a member twice `E006` (R009) | `MathNumbers.spec.js` | PASS |
| `"NaN"` and `"inf"` are passed on, a sum of NaN is NaN, a solve with NaN refused by its own code, `∫_0^∞ e^{−t} dt` = 1 (R010) | same | PASS |
| Units on the server as in the files alone: USD, `[w]`, K known, N `M008` with its reason, C + K `M008`; currencies are the only intended difference (R011, R013) | `MathVocabulary.spec.js` | PASS |
| A persisted mesh matrix says its mesh, group, rows and columns and is a snapshot: a cell replaced afterwards changes the next call only (R022, R025); ∂∂ = 0 on a triangle and a tetrahedron, reversed cells, refusals of no mesh, a skipped dimension, a foreign cell (R023, R024) | `MathMesh.spec.js`; `cells.rs` | PASS |
| A trajectory in a rotated frame over time, a change of coordinates on three engines, a permutation of result axes detected (R026) | `MathTrajectoryFrame.spec.js`, `MathFrames.spec.js`, `MathResultAxes.spec.js` | PASS |
| `find` on Pumpkin: a witness checked apart; an unsatisfiable problem proved by enumerating every pair (R032) | `find.rs` | PASS |
| 96 entities, one extend-entity, 43 views, one EECA, 3 seed files with their readers and writers; 18 entities without either, kept by decision (R003) | `scripts/entity-inventory.py` | PASS |
| A fresh load: every moqui-math seed row loads; the files refused are of other components (R002) | every suite | PASS |

**R053, the register.** Every RELEASE row marked PASS has its observation, command, revision and evidence of this
release; none took its status from the historical columns alone. Every open row has an owner: the six NEXT rows
without one (R027–R029, R046, R049, R052) are now `moqui-math, next release`. Open RELEASE rows after this section:
R005 (the live column types need the database credentials, which are not read), R042 (a restart of the server
process is not possible in the harness); R054, the final run, is the table below.

**R055, the freeze.** Production changes since 10f8785, each against the decision that approved it:

| Change | Decision |
|---|---|
| `CoordinateSystemAxis` added; `CoordinateSystem.vectorSpaceEnumId` optional; `TensorAxis` without `refEntityName`, `refPk*`, `domainMin`, `domainMax`, `uomId` | CoordinateSystemAxis plan and TensorAxis reduction to seven fields |
| `Matrix.vectorSpaceEnumId` added, `domainSpaceEnumId` and `codomainSpaceEnumId` moved to `Transformation` | B7A and B7B, after mantle-compliance C4.1 |
| Milliseconds to microseconds in the trajectory, run and performance entities; `MathModelDefIdentification` with its own id, dated; `TensorElement.indicesJson` removed (the indices are `TensorElementIndex` rows) | M4 and D9 (b291a01), review of the M4 block |
| `MatrixContent` moved next to `Matrix`, no field changed | the user's request (1d17335) |
| The `MathModelData` one-owner EECA | R018–R019, one owner per link (`E038`) |
| Seed: `sequenceNum` on the axes of the Euclidean groups, `TpSubset` | Language.md 8.6 (an order is said), B2 (a computed subset) |
| Grammar: the empty set, membership, quantifiers, comprehensions, products of sets, `R · S`, `R⁺`, `R*` | B1–B3 and BM3, written in Language.md before the code |
| Dependencies: `sha2` in math-engines, already there, now also for the checksums of the boolean contract; `fixedbitset` and `roaring` for the benchmarks only (dev); `quick-xml` at build time for math-ir (R6); `moqui-db` dev only | BM5, BM7, R6 |

No entity, field, enumeration, grammar form or dependency outside these decisions. This section adds no entity, field,
enumeration or grammar form; it adds one refusal (`E006` for a member of no name) and accepts two inputs that were
refused (a JS boolean, a scalar in 𝔹 where booleans are taken).

| Check | Test | Result |
|---|---|---|
| Italian messages | one new row (`E006`, a member of no name); untranslated at the baseline of 20 | PASS |
| Crates | math-engines 552, math-lang 125, root 50, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| Lints | scripts: `CatalogTime.js:5` (catalog agent); entities: the framework's baseline, none of moqui-math's an error | open, reported |
| moqui-math, mantle-compliance | 295/295, 123/123; the data files refused are mr-home `HomeSetupData07MapProfile.xml` (every run) and, in one run on 1 January 2027, mr-boss `56Accounting.xml` (no fiscal period for the date) | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored, with the system ONNX Runtime 1.23.2 | FAIL (2 known) |

## The bare units rad, deg, N, Hz, W and V in the seed

The user's decision after R011: the units the framework lacks are rows of the seed of moqui-math. [Language.md](Language.md) 2.3.

| Check | Test | Result |
|---|---|---|
| `rad`, `deg`, `N`, `Hz`, `W`, `V` translate with the files alone to `ANG_rad`, `ANG_deg`, `FRC_N`, `TF_Hz`, `PW_W`, `ELEC_V`; `W + [w]` is `M008`, as `m + cm` | `lib.rs` `the_bare_units_of_the_seed_are_units` | PASS |
| The same six are units on the server; `[zq]` is `M008` naming it | `MathVocabulary.spec.js` | PASS |
| `TF_Hz`, `ELEC_V`, `UT_ELECTRIC_POTENTIAL` are the rows of mantle-compliance, the same: both components load with them | mantle-compliance 123/123 | PASS |
| Crates | math-engines 552, math-lang 126, root 50, math-ir 26, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| moqui-math, mantle-compliance | 295/295, 123/123; data file refused: mr-home `HomeSetupData07MapProfile.xml` | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |

## The other three registers closed for 0.1.0

`release-checks.csv` was not the only register with rows of class RELEASE: `coordinate-axis-checks.csv` had 35 open,
`composition-verification.csv` 17 and `notation-verification.csv` 9. Each row now names the test that proves it, or
says why it waits for the next release. Most were already proved by tests written for other rows; the rows below
needed a test or a fix of their own.

**A defect found and fixed.** A size given by a scalar (`let n ∈ ℕ`, `let w ∈ ℝ^n`, `where n = 3, w = (1, 2, 3)`)
was read only from the inputs of the run: from the `where` of a stored model it gave "the size of `w` is not given",
and the check of the declared shape turned the size not yet known (`-1` on `TensorAxis`) into 0. At the run the size
is now the value of the scalar, from the inputs or the `where`, a whole number of 0 or more (`E014` otherwise), and
a size still unknown is not compared ([Language.md](Language.md) 8.3, AX07, AX14).

**What two models of one definition share.** The models of a definition share its set types, and a set type's
`Enumeration`s are in the closure of each (11.2, rule 5). A member written by one model is therefore a change of
the other: F24 ("a result of a model not rewritten stays usable") holds for a value changed, not for a member
added. This is the documented closure, not a defect, and the register says so.

| Check | Test | Result |
|---|---|---|
| A size given by a scalar comes from the `where`; values that do not fit it are refused (AX07, AX14) | `parameter_size.rs` (Reference, Faer); `MathNamedAxes.spec.js` (cold read) | PASS |
| After every cache is cleared, the model by id runs on Reference, Faer and Candle with `W = (2, 4, 6)`, `P` by (I, K), `Pᵀ` by (K, I) (AX08, AX39, F13) | `MathNamedAxes.spec.js` | PASS |
| A member substituted and a size changed make a result unusable; a value changed in one model leaves the other's usable; a run not there is refused (F19, F21, F22, F24) | `MathResultAxes.spec.js` | PASS |
| A link of two owners, written around the ECA, is refused when read (AX41) | `closure.rs` `a_link_of_two_owners_is_refused_when_read` | PASS |
| A method whose engine is not there is refused with the alternatives, never run by another (MC49, MC50) | `services.rs` `a_method_whose_engine_is_not_there_is_refused_never_run_by_another` | PASS |
| Two loads of one model in transactions open at once: one whole version or a conflict (MC58, N47) | `MathPersist.spec.js` | PASS |
| The log of a refused projection has the projection and the entity, never the article's text (N45) | the moqui-math suite log, `ObjIn_Art` | PASS |
| Collections of records outside the roles of a graph: composite keys, permissions (CS08, CS09, F33, F34) | not read in 0.1.0 | NEXT |

Counts of class RELEASE after this section: `release-checks.csv` 184 PASS, 2 PARTIAL (R005, the live column types,
which needs the database credentials this work does not read; R042, a restart of the server, which the harness
cannot do: the run from records alone after every cache is cleared stands in); `coordinate-axis-checks.csv` 31 PASS,
4 NEXT; `composition-verification.csv` 17 PASS; `notation-verification.csv` 9 PASS.

| Check | Test | Result |
|---|---|---|
| Italian messages | one new row (`E014`, a dimension that is not a whole number of 0 or more); untranslated at the baseline of 20 | PASS |
| Crates | math-engines 554, math-lang 126, root 51, math-ir 27, worker-proto 2, math-text 1: 0 failed; `--locked` | PASS |
| Worker, server, `moqui check` | fake worker, image rebuilt, worker tests, server build, check: rc 0 | PASS |
| Lints | scripts: `CatalogTime.js:5` (catalog agent); entities: the framework's baseline | open, reported |
| moqui-math, mantle-compliance | 298/298, 123/123; data file refused: mr-home `HomeSetupData07MapProfile.xml` | PASS |
| moqui-device | 57 passed, 2 failed (ComputePrep, the known baseline), 6 ignored; ONNX 14 passed, 3 ignored | FAIL (2 known) |
