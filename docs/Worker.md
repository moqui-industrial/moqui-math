# `moqui-math-worker` Architecture, Security & Deployment

**State at phase 3, section 4 (2026-12-12; see `docs/Decisions.md`).** The
supervisor (`src/worker_supervisor.rs`) runs a model whose engine only the worker offers: `run#MathModel` sends
`Compile` (engine, model id, IR, the seed's `ParameterDef` defaults, the model's data files as `w_<n>.npy` with their
sha256, the ONNX graphs of its functions as `c_<n>.onnx` with their sha256) when the plan is not resident, and
`Execute` (run directory, inputs as `in_<n>.npy` with their sha256), and reads back the outputs with the solver's
status (`outcome`, `Solved` when absent) and messages (protocol 6), refusing a wrong sha256, a wrong shape or a file outside
the run directory. The worker links its native libraries (LibTorch, ONNX Runtime, HiGHS) and runs in a
container (below). Its engines: `MmsmLibTorch` (feature `libtorch`), `MmsmOnnx` (feature `ort`), `MmsmHighs` (feature `highs`) and
`MmsmScip` (feature `scip`),
`docs/Providers.md`. `Hello` offers an
engine, with its operations as capabilities, only when `Execute` runs it; for the others `Execute` answers
`ENGINE_NOT_BUILT`. An engine on tensors writes each output as
`out_<n>.npy` in the run directory, `float64`, with its sha256; an error of the engine is its code of Language.md 10, or `ENGINE_ERROR` when it has none, with the
transformation it is about. OpenCV and OpenFOAM were taken out on 2026-12-12 (`docs/Decisions.md`, V10).

## Supervisor (T6.3)

- `worker-processes` processes (default 1), one request at a time each; a run takes a free one.
- A process is started on demand, with an empty environment, and refused unless its `Hello` has protocol
  `PROTOCOL` (9): the message names both versions.
- A crash fails the run (`MmetDiverged`, "the worker ended during the run"); a run that exceeds
  `max-run-seconds` kills the process (`MmetTimeout`). The next run starts a new process after a backoff of
  1, 2, 4 … s, up to 60 s, growing with consecutive failures.
- A process idle for `worker-idle-seconds` is shut down.
- The members of sets and the tuples of tuple sets that a run gives are in its `Execute` (protocol 7); data by member
  name are put in the order of the members by the server and go as arrays.
- `Compile` carries the seed's choices beside its defaults, and an `Ok` may give what the run measured, which the server writes
  in `MathModelPerf` (protocol 8: the trainings of Language.md 8.14). An `Ok` of a training gives its curve, the epoch, the loss
  after it and its learning rate, which the server keeps as an `ApproximatedFunction` of the run (protocol 9).
- The arrays are of real numbers, `<f8`, both ways: the server refuses a model with a complex value before `Compile`
  (`E013`), and the worker a file of complex numbers (`BAD_INPUT`). An engine that takes them needs another protocol, with the
  element type of each array.

## What the worker may do

Native libraries compute in the worker on data that others wrote. Before it reads a request the process gives up what it does not need
(`worker/src/sandbox.rs`), in a container and on the host alike:

- **Files** (Landlock, Linux 5.13). It reads the libraries, its own `/proc/self` and what describes the processors and the memory. In the run
  root, the directory the supervisor starts it in, it reads, creates and writes files. Every other file is closed, also when a
  request names it, and no program can be started.
- **Network** (Landlock, Linux 6.7). No TCP connection, in or out. UDP is not covered: in the container there is no network at all.
- **Memory.** `moqui-math@worker-max-memory-mb` is the most the process may write (`RLIMIT_DATA`), the memory of the machine when it is 0, the
  default. The supervisor gives it as `--max-memory-mb=<n>`. An allocation past it fails: LibTorch answers with an error, and
  a library that cannot go on ends the process, which is a failed run and not a machine without memory.
- **No core file**: it would hold the data of the runs.

The process ends when its standard input is closed, two seconds later when it is computing: a run past `max-run-seconds`, or a server that
died, leaves no container that computes for nobody.

A kernel that does not know Landlock, or another system, leaves files and network open: the worker says so once on its standard error and
goes on. `--self-test` tries a file and a connection and fails when they are not refused. A worker on the host has the rights of the
server's user in everything else: the container stays the recommended way.

## Resident plans (T7.3)

A compiled plan stays in the worker process with its data files (Language.md 8.6) already read, so that the next run
of the same model sends only its inputs:

- The plan's id is its key: `<mathModelId>@<sha256>` of the canonical form, that is the IR as JSON (its maps are
  ordered), the engine, the defaults and the choices, and for each data file the run reads (those the inputs do not give) its symbol,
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

All C/C++ backed engines execute in a separate `moqui-math-worker` process, never linked into the `moqui` server binary. Communication uses line-delimited JSON (`crates/math-worker-proto`, `PROTOCOL = 8`) over stdin/stdout; tensor payloads pass via files under `run-root/<mathModelRunId>/` with SHA-256 verification.

## Feature & License Table (T6.6)

| Feature | Engine | Crate | Library, version in the image | License |
| --- | --- | --- | --- | --- |
| `libtorch` | `MmsmLibTorch` | `tch` 0.27.0 | LibTorch 2.15.0, CPU | BSD-3-Clause |
| `ort` | `MmsmOnnx` | `ort` 2.0.0-rc.15, `load-dynamic` | ONNX Runtime 1.31.0, loaded from `ORT_DYLIB_PATH` | MIT |
| `highs` | `MmsmHighs` | `highs` 2.4.0 | HiGHS, built from the sources of `highs-sys` 1.16 | MIT |
| `scip` | `MmsmScip` | `russcip` 0.11.0 (`scip-sys` 0.1.28, bindgen) | SCIP 10.0.2, SoPlex 8.0.2, Ipopt 3.14.19 (with MUMPS), GCG 4.0.2 unused and not in the `native` image: `libscip-linux.zip` of scipoptsuite-deploy 0.12.0, sha256-checked, in `/opt/scip` | SCIP, SoPlex Apache-2.0; Ipopt EPL-2.0; MUMPS CeCILL-C; GCG Apache-2.0 |

`moqui-math-worker --self-test` runs one small computation with each library of its build (a LibTorch sum, the ONNX
Runtime build information, a HiGHS LP, a SCIP MILP) and exits with 1
when one fails.

## The worker in a container

The native libraries are in container images built with Podman, as MR Moqui's images are (`podman/`), so the host
needs none of them:

```bash
podman/build-worker.sh              # localhost/moqui-math-worker:native: LibTorch CPU, ONNX Runtime, HiGHS
podman run --rm localhost/moqui-math-worker:native --self-test
```

`podman/Containerfile.worker` builds on Debian 13 with the Rust version MR Moqui pins, checks LibTorch and ONNX
Runtime against their sha256, and compiles the worker with its features.

The server does not change: `moqui-math@worker-path` names the launcher `podman/moqui-math-worker`. The launcher runs the image with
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
podman/test-worker.sh                                  # cargo test --features libtorch,ort,highs
podman/test-worker.sh libtorch -- --nocapture          # only the LibTorch tests
```

Unlike the worker, the tests run with the network: the crates are downloaded on the first run and kept, with the
build, in the volumes `moqui-math-worker-cargo` and `moqui-math-worker-target`.

## Building & Installing on the host (T6.7)

Without containers, install the libraries on the host (LibTorch with `LIBTORCH` set, ONNX Runtime with
`ORT_DYLIB_PATH`, `cmake` and `libclang` for HiGHS) and build the worker
with the desired features from the `moqui-math` component root:

```bash
./scripts/build-worker.sh               # protocol-only (no C deps, CI default)
./scripts/build-worker.sh "highs,ort"   # with HiGHS + ONNX Runtime
```

The supervisor starts the worker with an empty environment: on the host, `moqui-math@worker-path` names a script that
sets `LD_LIBRARY_PATH` (LibTorch) and `ORT_DYLIB_PATH` (ONNX Runtime) and runs the worker, as the container's image
sets them for `podman/moqui-math-worker`.

Configure `moqui-math@worker-path` (relative to the runtime directory unless absolute) in `MoquiConf.xml` or via environment variable:

```bash
export moqui_conf__moqui_math__worker_path="/path/to/moqui-math-worker"
```

Verify worker licenses and absence of network dependencies:

```bash
cargo deny --manifest-path worker/Cargo.toml check
cargo tree --manifest-path worker/Cargo.toml -e normal
```
