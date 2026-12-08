#!/bin/sh
# Downloads the weights of GPT-2 small (124M parameters, MIT licence, https://huggingface.co/gpt2) at the revision
# the reference was generated from into weights/model.safetensors beside this script, and checks their sha256
# against manifest.json. The file (548 MB) stays out of git (.gitignore); test/acceptance/MathGpt2.spec.js copies it
# under data-root and skips without it.
set -eu
REVISION=607a30d783dfa663caf39e06633721c8d4cfcd7e
SHA256=248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707
here=$(cd "$(dirname "$0")" && pwd)
file="$here/weights/model.safetensors"
mkdir -p "$here/weights"
if [ -f "$file" ] && echo "$SHA256  $file" | sha256sum -c --status; then
    echo "weights already in place: $file"
    exit 0
fi
curl -fL --retry 3 -o "$file.part" "https://huggingface.co/gpt2/resolve/$REVISION/model.safetensors"
echo "$SHA256  $file.part" | sha256sum -c --quiet
mv "$file.part" "$file"
echo "weights in place: $file"
