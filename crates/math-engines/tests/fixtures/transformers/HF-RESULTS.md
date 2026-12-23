# Results of the proof fixture (P0 of the transformers plan, 23 December 2026)

This directory is the proof `MoquiMath-TransformerProof.zip` as received, unchanged (`sha256sum -c SHA256SUMS`: all
OK), with this file added. The weights are synthetic; no checkpoint is distributed. Python is used only here, to make
and check the oracle: never by the server or by the ordinary build.

| Check | Command | Environment | Result |
| --- | --- | --- | --- |
| Digests | `sha256sum -c SHA256SUMS` | — | all OK |
| The proof's own audit, on a copy | `python3 -E -s verify.py` | Python 3, NumPy 2.5.1, SciPy 1.18.0 | PASS: TinyBert and TinyGpt, 22 nodes, 15 checks, largest difference 8.9e-16; BERT prefix moves by 0.0674 when the last token changes, GPT-2 by 0; the regenerated files are byte for byte those of the archive |
| Hugging Face, directly | `python -E -s check_hf.py`, offline (`--network none`) | image `localhost/hf-oracle:4.57.1` = `torch-oracle` + `transformers==4.57.1`; torch 2.15.0+cpu; eager attention, `eval()`, `float64`, CPU | PASS: BertModel `m2Y` within 1.6e-15, GPT2LMHeadModel `logits` within 2.8e-16 of the fixture (threshold 1e-6) |
| The current translator on the expanded texts | `cargo run --example compare_translations -- <seed> <expanded>` | moqui-math `2800b3a` + this change | `TinyBert: same`, `TinyGpt: same` (canonical records equal to `seed/`) |
| Candle, `float64` | `crates/math-engines/tests/transformers.rs` | CPU | PASS: 15 values each, within 1.0e-15; the attention of BERT looks both ways, that of GPT-2 only back |
| LibTorch, `float64` | `worker` `libtorch::tests::the_transformers_of_the_composition_proof_agree_with_the_fixture` | podman worker image, CPU | PASS: within 8.9e-16 |
| The reference engine | — | — | NOT RUN: it has no `TtEmbedding` nor attention |

Found and corrected on the way: Candle's `W[ids]` refused ids of two axes (`ids ∈ ℤ^{B×T}`); the result now has the
shape of `ids` followed by the columns of `W`, as Language.md 8.4 says.
