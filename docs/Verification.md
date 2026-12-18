# Verification

What each requirement of the plan M1–M8 is proved by. A row names the tests that prove it, what they compare, and what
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

## M3 · Sampled functions

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| The shape of a value after it is written: a list of one, a number, six axes, a matrix | `MathSampled.spec.js` | Values by hand | PASS for 2 × 2; 4 × 4 is OPEN. Before, a list of one was read back as a number |
| The rest of M3: operations in `Transformation` and `.math`, samples in the closure | | | OPEN |

## M8 · Derivation

| Requirement | Proved by | Compared with | State and limit |
| --- | --- | --- | --- |
| Order 170 computed, 171 refused, also from records the language did not write | `derivatives.rs`, `test/math/errors/derivative_syntax` | `e^(rate x)` at rates 1/32, 1/2, 16, 32; relative error below 1e-12 | PASS. Before, the 170th derivative of `e^(x/2)` was 0: the Taylor coefficient left the range of `f64` |
| The coefficient budget at its limit and above | `derivatives.rs` | 9 coefficients for `d⁸f/dx⁸`: 9 passes, 8 is refused | PASS |
| Gradient, Jacobian, Hessian, JVP, VJP | | | OPEN |

M2, M4, M5, M6 and M7 are OPEN.
