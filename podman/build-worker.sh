#!/usr/bin/env bash
# Build the worker images from podman/Containerfile.worker (docs/Worker.md, "The worker in a container"):
#   podman/build-worker.sh              localhost/moqui-math-worker:native (LibTorch CPU, ONNX Runtime, HiGHS, OpenCV)
#   podman/build-worker.sh --openfoam   localhost/moqui-math-worker:openfoam too (adds OpenFOAM, GPL-3.0)
# Both build localhost/moqui-math-worker:toolchain, the Rust toolchain with the libraries, where podman/test-worker.sh
# runs the worker's tests with its engines.
# The build context is a staged copy of the sources the worker needs, without target directories. The Rust version
# is the one MR Moqui pins (rust-toolchain.toml). With no podman on PATH, docker is used.
set -euo pipefail

component=$(cd "$(dirname "$0")/.." && pwd)
openfoam=0
for arg in "$@"; do
    case "$arg" in
        --openfoam) openfoam=1 ;;
        *)
            echo "Usage: podman/build-worker.sh [--openfoam]" >&2
            exit 1
            ;;
    esac
done

if command -v podman >/dev/null 2>&1; then
    engine=podman
elif command -v docker >/dev/null 2>&1; then
    engine=docker
else
    echo "neither podman nor docker is on PATH" >&2
    exit 1
fi

toolchain="$component/../../../../rust-toolchain.toml"
rust_version=$(sed -n 's/^channel *= *"\(.*\)"$/\1/p' "$toolchain" 2>/dev/null || true)
if [[ -z "$rust_version" ]]; then
    echo "no Rust version: $toolchain names no channel (the component must be in an MR Moqui checkout)" >&2
    exit 1
fi

context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
mkdir -p "$context/crates"
for dir in crates/math-engines crates/math-ir crates/math-lang crates/math-text crates/math-worker-proto worker; do
    mkdir -p "$context/$dir"
    tar -C "$component/$dir" --exclude=target -cf - . | tar -C "$context/$dir" -xf -
done

build() {
    "$engine" build -f "$component/podman/Containerfile.worker" --target "$1" \
        --build-arg "RUST_VERSION=$rust_version" -t "localhost/moqui-math-worker:$2" "$context"
}
build toolchain toolchain
build worker-native native
if [[ "$openfoam" == 1 ]]; then
    build worker-openfoam openfoam
fi
