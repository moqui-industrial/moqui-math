#!/usr/bin/env bash
# Run the worker's tests with its native engines, in localhost/moqui-math-worker:toolchain (podman/build-worker.sh):
#   podman/test-worker.sh                     cargo test with the features libtorch, ort, highs, opencv
#   podman/test-worker.sh <cargo test args>   the same, with arguments for cargo test (a test name, -- --nocapture)
# The component is mounted read-only; the build goes to the volume moqui-math-worker-target and the crates to
# moqui-math-worker-cargo, kept between runs. The crates are downloaded on the first run: unlike the worker, the
# tests run with the network.
set -euo pipefail

component=$(cd "$(dirname "$0")/.." && pwd)
if command -v podman >/dev/null 2>&1; then
    engine=podman
elif command -v docker >/dev/null 2>&1; then
    engine=docker
else
    echo "neither podman nor docker is on PATH" >&2
    exit 1
fi

exec "$engine" run --rm \
    -v "$component:/src:ro" \
    -v moqui-math-worker-target:/target \
    -v moqui-math-worker-cargo:/opt/cargo/registry \
    -w /src/worker \
    localhost/moqui-math-worker:toolchain \
    cargo test --locked --target-dir /target --features libtorch,ort,highs,opencv "$@"
