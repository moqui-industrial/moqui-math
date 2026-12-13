#!/usr/bin/env sh
# Build moqui-math.vsix in editor/vscode/build: the extension with a copy of the grammar and of the symbols, which have
# one source each in editor/. @vscode/vsce comes from npm by npx.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
build="$here/build"
rm -rf "$build"
mkdir -p "$build/extension"
cp "$here/package.json" "$here/language-configuration.json" "$here/extension.js" "$here/symbols.js" \
    "$here/../math.tmLanguage.json" "$here/../latex-symbols.json" "$here/../README.md" "$build/extension/"
cd "$build/extension"
npx --yes @vscode/vsce package --allow-missing-repository --skip-license --out "$build/moqui-math.vsix"
