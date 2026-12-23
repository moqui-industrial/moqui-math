# Release M1–M10

What this release has, how to install it and to go back, what ran to prove it, and what it does not do. The proof of each
requirement is in [Verification.md](Verification.md).

**State.** M1–M10 and the pipeline are done and proved on the engines of this process. The release is **not complete** on one
point: no test ran on a real worker (LibTorch, ONNX, HiGHS, SCIP), since the machine of these tests has none. Run
`./moq test moqui-math` on a host with the worker ([Worker.md](Worker.md)) before relying on those engines: 12 features that are skipped
here run there.

## What is new since `7187983`

| | |
| --- | --- |
| M1 | Definitions with data of their own, tensor files read exactly or refused, the old derivative rows converted by a tool |
| M2 | Models connected by records (`MathModelConnection`, `run#ConnectedMathModels`), a block over a set that comes with the run |
| M3 | Interpolation, integral, derivative and smoothing of samples in the language and in records |
| M4 | Statistics, probability, random numbers that a seed repeats |
| M5 | Complex numbers; Fourier transforms, windows, power spectrum, convolution, autocorrelation |
| M6 | Algorithms on `Graph` records: paths, components, flows, centrality |
| M7 | Sparse systems, least squares, matrix functions |
| M8 | Gradient, Jacobian, Hessian and their products with a vector |
| M9 | What a run learned as the input of another model, checked (`{mathModelRunId, symbol}`); a split drawn from a seed |
| M10 | Models proved, with no new operation: Poisson on a line and a square, an arm of six axes. Three libraries tried and not taken ([Providers.md](Providers.md)) |

The diff is `git diff 7187983..` on the branch `mr-moqui`.

**Schema.** One new entity, `MathModelConnection`; one new field, `MathModelRun.parentRunId`. No field was removed.

**Schema after the release.** No field was removed; a database takes these by loading the seed:

- `MathModelDef.modelName` is `text-medium`, so a title holds up to 255 characters.
- `MathModelRun.solverStatusEnumId`, the status the solver ended with, from the enumeration `MathSolverStatus`.
- `MathModelDefComposition`, a definition made of definitions ([Language.md](Language.md), 11.9), with the type
  `MathModelDefCompositionType` and the model type `MmtDesignPattern` for the definitions of the catalog of patterns.

## Upgrade

Follow [DefinitionOwnership.md](DefinitionOwnership.md), *Upgrading an existing database*: back up, run
`scripts/upgrade/before_load.sql`, load the seed, read the output of the load to its end. A new database needs only the load.
`python3 -I scripts/rehearse_upgrade.py` rehearses all of it on a database of its own, from the old version to a restart.

Two changes in what a stored model means:

- A seed written by `read#MathModel` before this release can name a record before writing it, and lack the bounds of a
  slice (`TensorSlice`). Write it again from the text.
- The translator records some results with another shape than before (*Found on the way*, in Verification.md). The results of a
  run do not change. Load the texts again with `replace=true` to have the records right.

## Going back

1. Stop the server and put back the earlier binary and component.
2. Restore the backup. It is the only way back that covers everything.
3. Without a backup, only the conversion of the derivative samples can be undone, with the `undo.sql` that the converter
   wrote; that is rehearsed. The earlier version on a database of this one was not tried.

## Engines that ran

| Engine | Library | Here |
| --- | --- | --- |
| `MmsmReference` | this component | ran |
| `MmsmFaer` | faer 0.24.4 | ran |
| `MmsmClarabel` | Clarabel | ran |
| `MmsmArgmin` | argmin | ran |
| `MmsmDiffsol` | diffsol | ran |
| `MmsmFem` | this component, faer 0.24.4, spade 2.15.1 | ran |
| `MmsmPumpkin` | Pumpkin | ran |
| `MmsmLibTorch`, `MmsmOnnx`, `MmsmHighs`, `MmsmScip` | in the worker | **did not run** |

## Limits

- The lists of operations of the worker's engines have none of M3–M8: such a model is refused there (`E013`).
- argmin takes its gradient forward, one pass for each unknown; the backward mode serves `gradient`, `vjp` and `hessian`.
- Units are compared, never converted.
- A graph does not feed a `MathModel` directly: its algorithms are services.
- Connected models run one after the other, not two branches at once.
- A sparse matrix solves systems (LU); it has no QR or eigenvalues of its own.
- Gradient boosting, search of neighbours, collisions and finite volumes are not there; finite elements solve linear stationary problems (Language.md 8.15): `cavity_flow.math` is a model that no engine runs.
