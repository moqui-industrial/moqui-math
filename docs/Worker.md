# `moqui-math-worker` Architecture, Security & Deployment

**State after the review of 2026-12-05 (M6 partial, M7–M8 not started; see `docs/Decisions.md`).** The protocol
(`crates/math-worker-proto`) and the worker's path and sha256 guards are tested. The supervisor starts the worker
and shuts it down without sending `Compile`/`Execute`, and it ignores `worker-path`. The features below declare no
dependency yet: `worker/src/engines.rs` holds only `validate_openfoam_case`, which compares the wrong keys. The
table lists the engines each feature is meant to carry.

## Isolation Boundary (D6)

All C/C++ backed engines execute in a separate `moqui-math-worker` process, never linked into the `moqui` server binary. Communication uses line-delimited JSON (`crates/math-worker-proto`, `PROTOCOL = 1`) over stdin/stdout; tensor payloads pass via files under `run-root/<mathModelRunId>/` with SHA-256 verification.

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

Configure `moqui-math@worker-path` in `MoquiConf.xml` or via environment variable:

```bash
export moqui_conf__moqui_math__worker_path="/path/to/moqui-math-worker"
```

Verify worker licenses and absence of network dependencies:

```bash
cargo deny --manifest-path worker/Cargo.toml check
cargo tree --manifest-path worker/Cargo.toml -e normal
```
