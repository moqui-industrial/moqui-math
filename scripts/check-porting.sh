#!/usr/bin/env bash
set -euo pipefail
GROOVY_MATH="${1:-/home/igor/development/projects/moqui/moqui-industrial/groovy-math}"
PORTING_MD="$(cd "$(dirname "$0")/.." && pwd)/docs/Porting.md"

actual=$(cd "$GROOVY_MATH" && find src/test/groovy -name '*Test.groovy' | sort)
documented=$(grep -oE 'src/test/groovy/[^`]+Test\.groovy' "$PORTING_MD" | sort -u)

diff_out=$(diff -u <(printf '%s\n' "$actual") <(printf '%s\n' "$documented") || true)
if [[ -n "$diff_out" ]]; then
  echo "Porting matrix mismatch:"
  echo "$diff_out"
  exit 1
fi
echo "Porting matrix verified: $(printf '%s\n' "$actual" | wc -l) groovy-math test files mapped 1:1 in docs/Porting.md"
