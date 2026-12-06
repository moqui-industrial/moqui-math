# `moqui-math-worker` Architecture, Security & Deployment

**State after point F of the corrections (2026-12-06; M6 done, M7–M8 open; see `docs/Decisions.md`).** The
supervisor (`src/worker_supervisor.rs`) runs a model whose engine only the worker offers: `run#MathModel` sends
`Compile` (engine, model id, IR, run directory) and `Execute` (inputs as `in_<n>.npy` with their sha256), and reads
back the outputs, refusing a wrong sha256, a wrong shape or a file outside the run directory. The worker itself
has **no engine yet**: its features declare no native dependency, so `Hello` offers none and `Execute` answers
`ENGINE_NOT_BUILT`. `worker/src/engines.rs::validate_openfoam_case` checks that every boundary-condition mesh
group has a boundary-condition `MathModelData`, comparing `meshGroupId`s.

## Supervisor (T6.3)

- `worker-processes` processes (default 1), one request at a time each; a run takes a free one.
- A process is started on demand, with an empty environment, and refused unless its `Hello` has protocol
  `PROTOCOL` (2): the message names both versions.
- A crash fails the run (`MmetDiverged`, "il worker è terminato durante la run"); a run that exceeds
  `max-run-seconds` kills the process (`MmetTimeout`). The next run starts a new process after a backoff of
  1, 2, 4 … s, up to 60 s, growing with consecutive failures.
- A process idle for `worker-idle-seconds` is shut down.
- Input sets are not sent to the worker: such a run is refused.

The tests use the fake worker of `examples/fake_worker.rs`, which `cargo test` builds: it speaks the protocol,
computes with the reference executor, offers `MmsmLibTorch`, and misbehaves by model id (`crash`, `hang`, `slow`,
`badsha`, `escape`) or by executable name (`v99`). `tests/worker_supervisor.rs` covers a run, a crash and restart,
a hang killed at the timeout, another protocol version, two parallel processes, tampered outputs and the idle
stop; `test/MathWorker.spec.js` runs a `solved by LibTorch` model through `run#MathModel` and records a crash.

## Isolation Boundary (D6)

All C/C++ backed engines execute in a separate `moqui-math-worker` process, never linked into the `moqui` server binary. Communication uses line-delimited JSON (`crates/math-worker-proto`, `PROTOCOL = 2`) over stdin/stdout; tensor payloads pass via files under `run-root/<mathModelRunId>/` with SHA-256 verification.

## Feature & License Table (T6.6)

| Feature | Engine | Crate | Upstream Library License |
| --- | --- | --- | --- |
| `libtorch` | `MmsmLibTorch` | `tch` | BSD-3-Clause (PyTorch / LibTorch) |
| `ort` | `MmsmOnnx` | `ort` | MIT (ONNX Runtime) |
| `highs` | `MmsmHighs` | `highs` | MIT (HiGHS) |
| `scip` | `MmsmScip` | `russcip` | Apache-2.0 (SCIP >= 9.0) |
| `opencv` | `MmsmOpenCv` | `opencv` | Apache-2.0 (OpenCV) |
| `openfoam` | `MmsmOpenFoam` | CLI subprocess (`blockMesh`, `icoFoam`, `simpleFoam`) | GPL-3.0 (external OpenFOAM CLI, never linked) |

## Building & Installing (T6.7)

Build the worker with the desired features from the `moqui-math` component root:

```bash
./scripts/build-worker.sh               # protocol-only (no C deps, CI default)
./scripts/build-worker.sh "highs,ort"   # with HiGHS + ONNX Runtime
```

Configure `moqui-math@worker-path` (relative to the runtime directory unless absolute) in `MoquiConf.xml` or via environment variable:

```bash
export moqui_conf__moqui_math__worker_path="/path/to/moqui-math-worker"
```

Verify worker licenses and absence of network dependencies:

```bash
cargo deny --manifest-path worker/Cargo.toml check
cargo tree --manifest-path worker/Cargo.toml -e normal
```
