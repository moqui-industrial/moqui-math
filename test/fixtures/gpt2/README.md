# GPT-2 small reference

The reference of `test/acceptance/MathGpt2.spec.js` (phase 3, T7.5): the logits Hugging Face transformers
gives for one prompt with the published weights of GPT-2 small (124M parameters, MIT licence,
https://huggingface.co/gpt2).

Generated once, on 8 December 2026, in a throwaway container (`python:3.12-slim`, torch 2.15.0+cpu,
transformers 5.27.0, tokenizers 0.23.3, numpy 2.5.5) by `scripts/generate_gpt2_reference.py` of groovy-math, with
the weights at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`; the container is gone, the script is not in
this repository.

| File | What it is |
|---|---|
| `config.json` | What the script wrote: the prompt, its tokens and ids, the dimensions, the sha256 of the weights, every tensor of the checkpoint with its type and shape, the versions |
| `input_ids.npy` | The 13 token ids of the prompt "The capital of France is Paris, and the capital of Italy is", `int64` `[1, 13]` |
| `logits.npy` | The logits transformers gave, `float32` `[1, 13, 50257]` |
| `causal_mask.npy` | The additive causal mask, `float64` `[13, 13]`: 0 on and below the diagonal, -1e9 above (as groovy-math's decoder goldens) |
| `manifest.json` | The sha256 of the files above and of the weights: the manifest of `where in "models/gpt2/" verified by "manifest.json"` |
| `fetch-weights.sh` | Downloads `model.safetensors` (548 MB) at that revision into `weights/` and checks its sha256 |

The weights stay out of git (`weights/` is in `.gitignore`): run `fetch-weights.sh` once; without them the spec
skips.
