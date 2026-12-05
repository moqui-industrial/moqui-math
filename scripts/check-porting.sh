#!/usr/bin/env bash
# Checks docs/Porting.md against groovy-math:
#  1. every groovy-math *Test.groovy file has exactly one row, and no row is extra;
#  2. every status starts with `portato`, `da fare (M<n>)` or `abbandonato (D<n>)`;
#  3. every `portato` row cites `<path>::<test name>` that exists in the component:
#     a `fn <name>` marked #[test] in a .rs file, or a `feature("<name>"` in a spec.
# Usage: scripts/check-porting.sh [groovy-math checkout]
set -euo pipefail
GROOVY_MATH="${1:-/home/igor/development/projects/moqui/moqui-industrial/groovy-math}"
COMPONENT="$(cd "$(dirname "$0")/.." && pwd)"
PORTING_MD="$COMPONENT/docs/Porting.md"
fail=0

actual=$(cd "$GROOVY_MATH" && find src/test/groovy -name '*Test.groovy' | sort)
rows=$(grep -E '^\| `src/test/groovy/[^`]+Test\.groovy`' "$PORTING_MD")
documented=$(printf '%s\n' "$rows" | grep -oE 'src/test/groovy/[^`]+Test\.groovy' | sort)

diff_out=$(diff -u <(printf '%s\n' "$actual") <(printf '%s\n' "$documented") || true)
if [[ -n "$diff_out" ]]; then
  echo "Porting matrix mismatch (expected one row per groovy-math test):"
  echo "$diff_out"
  fail=1
fi

ported=0
while IFS= read -r row; do
  test_file=$(printf '%s' "$row" | grep -oE 'src/test/groovy/[^`]+Test\.groovy')
  status=$(printf '%s' "$row" | awk -F' \\| ' '{print $3}' | sed -E 's/ \|$//')
  if [[ "$status" =~ ^portato ]]; then
    ported=$((ported + 1))
    refs=$(printf '%s' "$status" | grep -oE '`[^`]+::[^`]+`' | tr -d '`' || true)
    if [[ -z "$refs" ]]; then
      echo "$test_file: 'portato' without a cited test (\`<path>::<test name>\`)"
      fail=1
      continue
    fi
    while IFS= read -r ref; do
      path="${ref%%::*}"
      name="${ref#*::}"
      file="$COMPONENT/$path"
      if [[ ! -f "$file" ]]; then
        echo "$test_file: cited file $path does not exist"
        fail=1
      elif [[ "$path" == *.rs ]]; then
        if ! grep -B3 -E "fn $name\b" "$file" | grep -q '#\[test\]'; then
          echo "$test_file: $path has no #[test] fn $name"
          fail=1
        fi
      elif [[ "$path" == *.spec.js ]]; then
        if ! grep -qF "feature(\"$name\"" "$file"; then
          echo "$test_file: $path has no feature(\"$name\""
          fail=1
        fi
      else
        echo "$test_file: cited test $path is neither a .rs nor a .spec.js file"
        fail=1
      fi
    done <<<"$refs"
  elif [[ ! "$status" =~ ^da\ fare\ \(M[0-9]+\) && ! "$status" =~ ^abbandonato\ \(D[0-9]+\) ]]; then
    echo "$test_file: status must start with 'portato', 'da fare (M<n>)' or 'abbandonato (D<n>)': $status"
    fail=1
  fi
done <<<"$rows"

if [[ $fail -ne 0 ]]; then
  exit 1
fi
echo "Porting matrix verified: $(printf '%s\n' "$actual" | wc -l) groovy-math test files mapped 1:1; $ported 'portato' rows, each citing an existing test"
