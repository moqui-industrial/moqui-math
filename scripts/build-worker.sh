#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FEATURES="${1:-}"
PROFILE="${MOQUI_WORKER_PROFILE:-release}"
TARGET_DIR="${ROOT}/target/moqui-math-worker"

if [[ -n "$FEATURES" ]]; then
  cargo build --manifest-path "${ROOT}/worker/Cargo.toml" --target-dir "${TARGET_DIR}" --profile "${PROFILE}" --features "${FEATURES}"
else
  cargo build --manifest-path "${ROOT}/worker/Cargo.toml" --target-dir "${TARGET_DIR}" --profile "${PROFILE}"
fi

echo "Built worker at ${TARGET_DIR}/${PROFILE}/moqui-math-worker"
