# `moqui-math-worker` Architecture, Security & Deployment

**State at phase 3, section 2 (2026-12-08; M6 done, M7–M8 open; see `docs/Decisions.md`).** The
supervisor (`src/worker_supervisor.rs`) runs a model whose engine only the worker offers: `run#MathModel` sends
`Compile` (engine, model id, IR, the seed's `ParameterDef` defaults, the model's data files as `w_<n>.npy` with their
sha256) when the plan is not resident, and `Execute` (run directory, inputs as `in_<n>.npy` with their sha256), and
reads back the outputs, refusing a wrong sha256, a wrong shape or a file outside
the run directory. The worker links its native libraries (LibTorch, ONNX Runtime, HiGHS, OpenCV) and runs in a
container (below). Its engines so far: `MmsmLibTorch` (feature `libtorch`, `docs/Providers.md`). `Hello` offers an
engine, with its operations as capabilities, only when `Execute` runs it; for the others `Execute` answers
`ENGINE_NOT_BUILT` until each is written (phase 3, sections 3–6). An engine on tensors writes each output as
`out_<n>.npy` in the run directory, `float64`, with its sha256; an error of the engine is `ENGINE_ERROR` with the
transformation it is about. `worker/src/engines.rs::validate_openfoam_case` checks that every boundary-condition mesh
group has a boundary-condition `MathModelData`, comparing `meshGroupId`s.

## Supervisor (T6.3)

- `worker-processes` processes (default 1), one request at a time each; a run takes a free one.
- A process is started on demand, with an empty environment, and refused unless its `Hello` has protocol
  `PROTOCOL` (4): the message names both versions.
- A crash fails the run (`MmetDiverged`, "the worker ended during the run"); a run that exceeds
  `max-run-seconds` kills the process (`MmetTimeout`). The next run starts a new process after a backoff of
  1, 2, 4 … s, up to 60 s, growing with consecutive failures.
- A process idle for `worker-idle-seconds` is shut down.
- Input sets are not sent to the worker: such a run is refused.

## Resident plans (T7.3)

A compiled plan stays in the worker process with its data files (Language.md 8.6) already read, so that the next run
of the same model sends only its inputs:

- The plan's id is its key: `<mathModelId>@<sha256>` of the canonical form, that is the IR as JSON (its maps are
  ordered), the engine, the defaults, and for each data file the run reads (those the inputs do not give) its symbol,
  its `contentLocation`, its `contentKey` (the tensor of a `.safetensors` file) and the sha256 of its manifest. A
  model changed in any record, a file given by the inputs in one run and not in another, or a manifest rewritten for
  new weights is another key, and is compiled again.
- The supervisor knows which plans each process holds. For a key the process holds it sends only `Execute`; the
  server does not read the data files again, and the values used are those read and checked (E020, E021) when the
  plan was compiled. Otherwise the server reads and checks the files, writes them as `w_<n>.npy` in the run's
  directory, and sends `Compile` with them; the worker reads each once, after its sha256, and keeps the values.
- A new key of a model releases the plans of its older keys in that process (`Release`); a process keeps at most
  4 plans, releasing the one used least recently. A process that ends, by the idle stop, a crash or a timeout, takes
  its plans with it.
- `Ping` answers with the plans held (`resident_plans`), the `Compile`s of a plan already held (`cache_hits`), the
  data files read since the start (`weight_files_read`) and the bytes of the values held (`resident_bytes`).

The tests use the fake worker of `examples/fake_worker.rs`, which `cargo test` builds: it speaks the protocol,
computes with the reference executor, offers `MmsmLibTorch`, and misbehaves by model id (`crash`, `hang`, `slow`,
`badsha`, `escape`) or by executable name (`v99`). `tests/worker_supervisor.rs` covers a run, a crash and restart,
a hang killed at the timeout, another protocol version, two parallel processes, tampered outputs, the idle
stop and the resident plans (a second run without `Compile`, a changed model compiled again); `test/MathWorker.spec.js` runs a `solved by LibTorch` model through `run#MathModel` and records a crash.

## Isolation Boundary (D6)

All C/C++ backed engines execute in a separate `moqui-math-worker` process, never linked into the `moqui` server binary. Communication uses line-delimited JSON (`crates/math-worker-proto`, `PROTOCOL = 4`) over stdin/stdout; tensor payloads pass via files under `run-root/<mathModelRunId>/` with SHA-256 verification.

## Feature & License Table (T6.6)

| Feature | Engine | Crate | Library, version in the image | License |
| --- | --- | --- | --- | --- |
| `libtorch` | `MmsmLibTorch` | `tch` 0.27.0 | LibTorch 2.15.0, CPU | BSD-3-Clause |
| `ort` | `MmsmOnnx` | `ort` 2.0.0-rc.15, `load-dynamic` | ONNX Runtime 1.31.0, loaded from `ORT_DYLIB_PATH` | MIT |
| `highs` | `MmsmHighs` | `highs` 2.4.0 | HiGHS, built from the sources of `highs-sys` 1.16 | MIT |
| `opencv` | `MmsmOpenCv` | `opencv` 0.102.0 | OpenCV 4.10 (Debian 13) | Apache-2.0 |
| `openfoam` | `MmsmOpenFoam` | none: `blockMesh`, `icoFoam`, `simpleFoam` run as processes | OpenFOAM v1912 (Debian 13), never linked | GPL-3.0 |
| `scip` | `MmsmScip` | none yet (phase 3, N3) | SCIP ≥ 9.0 when it comes | Apache-2.0 |

`moqui-math-worker --self-test` runs one small computation with each library of its build (a LibTorch sum, the ONNX
Runtime build information, a HiGHS LP, the OpenCV version, the OpenFOAM programs on the `PATH`) and exits with 1
when one fails.

## The worker in a container

The native libraries are in container images built with Podman, as MR Moqui's images are (`podman/`), so the host
needs none of them:

```bash
podman/build-worker.sh              # localhost/moqui-math-worker:native: LibTorch CPU, ONNX Runtime, HiGHS, OpenCV
podman/build-worker.sh --openfoam   # and localhost/moqui-math-worker:openfoam: the same plus OpenFOAM
podman run --rm localhost/moqui-math-worker:native --self-test
```

`podman/Containerfile.worker` builds on Debian 13 with the Rust version MR Moqui pins, checks LibTorch and ONNX
Runtime against their sha256, and compiles the worker with its features. The OpenFOAM image is apart because it is
large and GPL-3.0: like `mr-gpl-helper`, it never enters MR Moqui's images.

The server does not change: `moqui-math@worker-path` names the launcher `podman/moqui-math-worker` (or
`podman/moqui-math-worker-openfoam`, a link to it that picks the OpenFOAM image). The launcher runs the image with
`podman run --rm -i`, the run root mounted at the same path (so the run directories of the protocol are the same
inside), no network, no capabilities, a read-only root, and the user who starts it. The protocol passes through
stdin/stdout as with a worker on the host.

```bash
export moqui_conf__moqui_math__worker_path="$PWD/runtime/components/addon/moqui-math/podman/moqui-math-worker"
```

`tests/worker_supervisor.rs::the_worker_in_its_container_answers_through_the_launcher` checks it through the
supervisor (`cargo test --test worker_supervisor -- --ignored`, with the image built).

The worker's tests need its libraries, so they run in the image `localhost/moqui-math-worker:toolchain` (the Rust
toolchain with LibTorch and ONNX Runtime, built by `podman/build-worker.sh`), with the component mounted read-only:

```bash
podman/test-worker.sh                                  # cargo test --features libtorch,ort,highs,opencv
podman/test-worker.sh libtorch -- --nocapture          # only the LibTorch tests
```

Unlike the worker, the tests run with the network: the crates are downloaded on the first run and kept, with the
build, in the volumes `moqui-math-worker-cargo` and `moqui-math-worker-target`.

## Building & Installing on the host (T6.7)

Without containers, install the libraries on the host (LibTorch with `LIBTORCH` set, ONNX Runtime with
`ORT_DYLIB_PATH`, OpenCV's development package, `cmake` and `libclang` for HiGHS and OpenCV) and build the worker
with the desired features from the `moqui-math` component root:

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
