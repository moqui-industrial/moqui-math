# Candle's model library · inventory and decisions (G4.0)

What the pinned Candle offers in `candle-transformers`, read from its source, and what Moqui Math does with each candidate
([CandleReusePlan.md](CandleReusePlan.md) G4.0, R0). Read on 25 December 2026 against moqui-math `37d7a0d` and the framework
at `67717dc6c`.

## Revisions

| What | Revision | Note |
|---|---|---|
| moqui-math's `candle-core`, `candle-nn` | [moqui/candle `07871cb`](https://github.com/moqui/candle/tree/07871cb2bf99bc6d5dc79c8dfc10708e378de479) | The framework's revision since 26 December 2026 (it was `f56391a`): one Candle in the build. One copy of `candle-core` in math-engines' graph (`cargo tree -i candle-core`). |
| The framework's `[patch.crates-io]` | `07871cb`, 15 commits after `f56391a` | CUDA, Vulkan, GGUF and CPU kernels, and two fused functions of CUDA (`group_norm`, `sdpa_half`, ProviderCoverage.md). `candle-transformers` is byte-identical at the two revisions (`git diff --quiet f56391a 07871cb -- candle-transformers`), so the table below holds. |
| `candle-transformers` | not linked anywhere yet | The framework's Cargo.toml says so on purpose for `ec.ml` ("its models are references for model scripts, not code we call"). Linking it from moqui-math behind an opt-in feature (G4.1) leaves that decision alone. |

## How the table was made

`python3 -I scripts/candle_inventory.py <checkout>/candle-transformers/src` reads every public module of
`models/mod.rs` once. It counts what the source shows: public structs, `new`/`load` constructors, `forward` methods and
`Module` implementations, a `Config` that deserializes from JSON, quantized weights, a key/value cache, the kind of
dropout, and calls that read tensor values on the host (`to_vec0..3`, `to_scalar`). Nothing in it is built or run, so
every module is **discovered** and no more. Building, running and qualifying are recorded below, by hand, one
capability at a time, and anything not tested is UNKNOWN.

## Candidates

| Candidate | What the pinned source has | Status | Decision |
|---|---|---|---|
| BERT | `BertModel::load(vb, &Config)` and `forward(ids, token_type_ids, Option<mask>)` give the last hidden states, no pooler. `BertEncoder` is public; `BertModel`'s fields (`embeddings`, `encoder`) and `BertLayer`'s are private. `BertForMaskedLM` is public. The module's own `Dropout` returns its input unchanged (`// TODO`). The mask becomes `(1 − m)·f32::MIN` in the model's dtype. | discovered | First native boundary: `BertModel` frozen, evaluation only (Proof 1). Training through it is **refused**: its dropout does nothing, so its train mode is not the upstream one. An experiment that changes attention moves the boundary inward to the existing TinyBert definitions, not into Candle's private layers. |
| Stable Diffusion 1.5 | `StableDiffusionConfig::v1_5(..)`, `build_unet`, `build_vae`, `build_scheduler`; `UNet2DConditionModel::forward(x, timestep: f64, encoder_hidden_states)`; `trait Scheduler { timesteps, add_noise, init_noise_sigma, scale_model_input, step(&mut self, ..) }`; DDIM, DDPM, Euler ancestral and UniPC. The schedulers read values on the host in 12 places, to audit. | discovered | Native U-Net as the denoiser, the loop and the scheduler explicit (Proof 2). The scheduler's mutable state stays inside one run; restart is advertised only with exportable state or deterministic replay. |
| SDXL | `StableDiffusionConfig::sdxl`, `sdxl_turbo`, `ssd1b` exist, but the U-Net has no added conditioning: no pooled text embedding, no `time_ids`, no `text_time` path in `unet_2d.rs`. | discovered, gap | **No parity claim.** SDXL's base needs both conditioning paths; the pinned U-Net cannot take them. Audit only, as the release matrix says; filling the gap is a G4.5 decision with its own evidence. |
| GPT-2 | No `gpt2` module (searched the module list and the sources for gpt2/GPT2). | absent | Keep the existing `.math` fixture (TinyGpt) and the nanogpt example; no native boundary. |
| DeepSeek V4 | `deepseek2` only (MLA attention, MoE). | V4 absent | DeepSeek2 does not qualify V4. Keep the G3bis reduced patterns (router, mixer). |
| Qwen4 MoE | `qwen2_moe`, `qwen3_moe`, `quantized_qwen3_moe`; Qwen4 lives in the framework's `moqui-ml`, not here. | Qwen4 absent | Qwen3 MoE does not qualify Qwen4. Keep the G3bis reduced patterns (routed and shared path, recurrent update). |
| FLUX | `flux` (5 files). | discovered | Deferred: admitted only with a concrete reuse experiment and an approved scope. |

No candidate needs a fork of Candle so far: every boundary chosen above is public.

## What becomes of the work already done

Nothing is deleted. Each piece gets a role.

| Path | Role now | Tested by | Next |
|---|---|---|---|
| `crates/math-engines/src/candle_provider.rs`, `candle_host.rs`, `candle_training.rs` | The one Candle provider; the native bridge joins it (G4.2), no second provider | `tests/candle.rs` (parity with LibTorch, host steps, training against PyTorch trajectories) | Extend capability resolution and the host-step policy to native calls |
| `crates/math-lang/src/compose/` and `src/persist.rs` | Composition, stored components, indexed occurrences: the language side G3bis builds on | `MathComposition.spec.js`, crate tests, records-only reload | §11.13 formal operators (R1) |
| `crates/math-engines/tests/transformers.rs`, `tests/fixtures/transformers/` (TinyBert, TinyGpt) | **Reference**: an independent formula realization with Hugging Face arrays | 15 outputs per model, Candle and LibTorch, ≤ 1e-10 | Stays the oracle for the subpatterns (masked pooling, residuals); no third complete source required |
| `test/math/nanogpt.math`, `test/acceptance/MathGpt2.spec.js`, `test/fixtures/gpt2/` | **Reference** for GPT-2, which Candle lacks | acceptance spec, on request | Unchanged |
| `test/fixtures/huggingface/MathHuggingFaceExampleData.xml` | Discovery cards for four families | loads in the catalog spec | Unchanged; a run's provenance names the artifacts actually used |
| The LibTorch worker | Second provider and independent check | worker suite | Unchanged |

## Generated table

| Module | Files | Lines | Public structs | Constructors | Forwards | Config (serde) | Quantized | Cache | Dropout | Host reads |
|---|---:|---:|---:|---|---:|---|---|---|---|---:|
| `based` | 1 | 588 | 5 | new | 2 | yes | - | yes | - | 0 |
| `beit` | 1 | 411 | 1 | new | 6 | - | - | - | - | 0 |
| `bert` | 1 | 630 | 7 | load | 8 | yes | - | - | no-op | 0 |
| `bigcode` | 1 | 367 | 2 | load | 1 | - | - | yes | - | 0 |
| `blip` | 1 | 317 | 4 | new | 3 | yes | - | yes | - | 0 |
| `blip_text` | 1 | 497 | 3 | new | 6 | yes | - | yes | - | 0 |
| `chatglm` | 1 | 590 | 2 | new | 3 | - | - | yes | - | 0 |
| `chinese_clip` | 3 | 1138 | 9 | new | 9 | - | - | - | candle-nn | 0 |
| `clip` | 3 | 670 | 7 | new | 8 | - | - | - | - | 1 |
| `codegeex4_9b` | 1 | 612 | 2 | new | 3 | yes | - | yes | - | 0 |
| `colpali` | 1 | 47 | 1 | new | 2 | - | - | - | - | 0 |
| `convmixer` | 1 | 89 | 0 | - | 0 | - | - | - | - | 0 |
| `convnext` | 1 | 340 | 1 | - | 0 | - | - | - | - | 0 |
| `csm` | 1 | 533 | 4 | new | 2 | yes | - | yes | - | 0 |
| `dac` | 1 | 381 | 10 | new | 6 | yes | - | - | - | 0 |
| `debertav2` | 1 | 1444 | 18 | load/new | 12 | yes | - | - | candle-nn | 0 |
| `deepseek2` | 1 | 1073 | 5 | new | 2 | yes | - | yes | - | 1 |
| `depth_anything_v2` | 1 | 570 | 6 | new | 4 | - | - | - | - | 0 |
| `dinov2` | 1 | 396 | 1 | new | 6 | - | - | - | - | 0 |
| `dinov2reg4` | 1 | 313 | 1 | new | 6 | - | - | - | - | 0 |
| `distilbert` | 1 | 451 | 5 | load | 7 | yes | - | - | - | 0 |
| `efficientnet` | 1 | 335 | 2 | new | 5 | - | - | - | - | 0 |
| `efficientvit` | 1 | 490 | 1 | - | 0 | - | - | - | - | 0 |
| `encodec` | 1 | 794 | 11 | new | 6 | yes | - | - | - | 0 |
| `eva2` | 1 | 439 | 1 | new | 5 | - | - | - | - | 0 |
| `falcon` | 1 | 500 | 2 | load | 1 | yes | - | yes | - | 0 |
| `fastvit` | 1 | 507 | 1 | - | 0 | yes | - | - | - | 0 |
| `flux` | 5 | 1693 | 14 | new | 13 | - | - | - | - | 0 |
| `gemma` | 1 | 448 | 2 | new | 5 | yes | - | yes | - | 0 |
| `gemma2` | 1 | 455 | 2 | new | 3 | yes | - | yes | - | 0 |
| `gemma3` | 1 | 536 | 2 | new | 3 | yes | - | yes | - | 0 |
| `gemma4` | 6 | 2772 | 11 | new | 14 | yes | - | yes | - | 2 |
| `glm4` | 1 | 633 | 2 | new | 3 | yes | - | yes | - | 0 |
| `glm4_new` | 1 | 383 | 3 | new | 3 | yes | - | yes | - | 0 |
| `granite` | 1 | 461 | 5 | load/new | 1 | yes | - | yes | - | 0 |
| `granitemoehybrid` | 1 | 581 | 5 | load/new | 1 | yes | - | yes | - | 0 |
| `helium` | 1 | 395 | 2 | new | 2 | yes | - | yes | - | 0 |
| `hiera` | 1 | 301 | 1 | - | 0 | yes | - | - | - | 0 |
| `jina_bert` | 1 | 406 | 2 | new | 4 | yes | - | - | - | 0 |
| `lfm2` | 1 | 659 | 4 | new | 1 | yes | - | yes | - | 0 |
| `llama` | 1 | 534 | 5 | load/new | 2 | yes | - | yes | - | 0 |
| `llama2_c` | 1 | 373 | 3 | load/new | 1 | - | - | yes | - | 0 |
| `llama2_c_weights` | 1 | 173 | 1 | - | 0 | - | - | - | - | 0 |
| `llava` | 3 | 725 | 10 | load/new | 4 | yes | - | - | - | 1 |
| `mamba` | 1 | 221 | 5 | new | 2 | yes | - | - | - | 0 |
| `mamba2` | 1 | 647 | 5 | new | 4 | yes | - | - | - | 0 |
| `marian` | 1 | 646 | 4 | new | 2 | yes | - | yes | - | 0 |
| `metavoice` | 1 | 1032 | 0 | new | 8 | yes | - | yes | - | 0 |
| `mimi` | 6 | 2593 | 24 | load/new | 19 | - | - | yes | - | 2 |
| `mistral` | 1 | 467 | 2 | new | 3 | yes | - | yes | - | 0 |
| `mixformer` | 1 | 465 | 2 | new | 5 | yes | - | yes | - | 0 |
| `mixtral` | 1 | 483 | 2 | new | 3 | yes | - | yes | - | 1 |
| `mmdit` | 5 | 1074 | 22 | new | 9 | - | - | - | - | 0 |
| `mobileclip` | 1 | 101 | 2 | new | 1 | - | - | - | - | 0 |
| `mobilenetv4` | 1 | 805 | 1 | - | 0 | - | - | - | - | 0 |
| `mobileone` | 1 | 334 | 1 | - | 0 | - | - | - | - | 0 |
| `modernbert` | 1 | 503 | 10 | load | 7 | yes | - | - | - | 0 |
| `moondream` | 1 | 366 | 5 | new | 8 | yes | - | - | - | 0 |
| `mpt` | 1 | 298 | 2 | new | 2 | - | - | yes | - | 0 |
| `nomic_bert` | 1 | 486 | 2 | load | 2 | yes | - | - | - | 0 |
| `nvembed_v2` | 3 | 545 | 1 | new | 5 | - | - | - | - | 0 |
| `olmo` | 1 | 353 | 2 | new | 2 | yes | - | yes | - | 0 |
| `olmo2` | 1 | 348 | 2 | new | 2 | yes | - | yes | - | 0 |
| `openclip` | 2 | 279 | 3 | new | 4 | - | - | - | - | 1 |
| `paddleocr_vl` | 4 | 3943 | 11 | new | 14 | yes | - | yes | - | 45 |
| `paligemma` | 1 | 170 | 3 | new | 3 | yes | - | yes | - | 0 |
| `parler_tts` | 1 | 473 | 6 | new | 1 | yes | - | yes | - | 0 |
| `persimmon` | 1 | 70 | 1 | - | 0 | yes | - | - | - | 0 |
| `phi` | 1 | 365 | 2 | new | 2 | yes | - | yes | - | 0 |
| `phi3` | 1 | 428 | 4 | new | 2 | yes | - | yes | - | 0 |
| `pixtral` | 3 | 507 | 3 | new | 3 | yes | - | yes | - | 0 |
| `quantized_blip` | 1 | 277 | 2 | new | 3 | - | yes | yes | - | 0 |
| `quantized_blip_text` | 1 | 493 | 2 | new | 6 | - | yes | yes | - | 0 |
| `quantized_gemma3` | 1 | 480 | 1 | - | 2 | - | yes | yes | - | 0 |
| `quantized_glm4` | 1 | 456 | 1 | - | 2 | - | yes | yes | - | 0 |
| `quantized_lfm2` | 1 | 630 | 1 | - | 2 | - | yes | yes | - | 0 |
| `quantized_llama` | 1 | 692 | 1 | - | 3 | - | yes | yes | - | 4 |
| `quantized_llama2_c` | 1 | 260 | 1 | load | 1 | - | yes | yes | - | 0 |
| `quantized_metavoice` | 1 | 259 | 0 | new | 2 | - | yes | yes | - | 0 |
| `quantized_mistral` | 1 | 337 | 1 | new | 2 | - | yes | yes | - | 0 |
| `quantized_mixformer` | 1 | 380 | 1 | new | 5 | - | yes | yes | - | 0 |
| `quantized_moondream` | 1 | 286 | 3 | new | 8 | - | yes | - | - | 0 |
| `quantized_mpt` | 1 | 219 | 1 | new | 2 | - | yes | yes | - | 0 |
| `quantized_phi` | 1 | 303 | 1 | - | 3 | - | yes | yes | - | 0 |
| `quantized_phi3` | 1 | 338 | 1 | - | 3 | - | yes | yes | - | 0 |
| `quantized_qwen2` | 1 | 346 | 1 | - | 2 | - | yes | yes | - | 0 |
| `quantized_qwen3` | 1 | 568 | 3 | new | 2 | - | yes | yes | - | 2 |
| `quantized_qwen3_moe` | 1 | 430 | 2 | new | 3 | - | yes | yes | - | 0 |
| `quantized_recurrent_gemma` | 1 | 429 | 1 | new | 3 | - | yes | yes | - | 0 |
| `quantized_rwkv_v5` | 1 | 303 | 1 | new | 2 | - | yes | - | - | 0 |
| `quantized_rwkv_v6` | 1 | 350 | 1 | new | 2 | - | yes | - | - | 0 |
| `quantized_stable_lm` | 1 | 301 | 1 | new | 2 | - | yes | yes | - | 0 |
| `quantized_t5` | 1 | 799 | 3 | load | 6 | yes | yes | yes | - | 0 |
| `qwen2` | 1 | 402 | 3 | new | 3 | yes | - | yes | - | 0 |
| `qwen2_moe` | 1 | 484 | 2 | new | 4 | yes | - | yes | - | 2 |
| `qwen3` | 1 | 498 | 3 | new | 3 | yes | - | yes | - | 0 |
| `qwen3_moe` | 1 | 353 | 3 | new | 4 | yes | - | yes | - | 2 |
| `qwen3_vl` | 5 | 1398 | 10 | new | 5 | yes | - | yes | - | 6 |
| `recurrent_gemma` | 1 | 660 | 2 | new | 4 | yes | - | yes | - | 0 |
| `repvgg` | 1 | 314 | 1 | - | 0 | - | - | - | - | 0 |
| `resnet` | 1 | 257 | 0 | - | 0 | - | - | - | - | 0 |
| `rwkv_v5` | 1 | 441 | 5 | new | 4 | yes | - | - | - | 0 |
| `rwkv_v6` | 1 | 324 | 1 | new | 2 | - | - | - | - | 0 |
| `rwkv_v7` | 1 | 1027 | 5 | new | 2 | yes | - | - | - | 0 |
| `segformer` | 1 | 721 | 3 | new | 10 | yes | - | - | - | 0 |
| `segment_anything` | 7 | 2380 | 8 | new | 23 | - | - | - | - | 5 |
| `siglip` | 1 | 798 | 7 | new | 9 | yes | - | - | - | 0 |
| `smol` | 3 | 1299 | 6 | new | 4 | yes | yes | yes | - | 2 |
| `snac` | 1 | 814 | 5 | new | 8 | yes | - | - | - | 0 |
| `stable_diffusion` | 14 | 5170 | 44 | new | 24 | - | - | - | - | 12 |
| `stable_lm` | 1 | 433 | 2 | new | 2 | yes | - | yes | - | 0 |
| `starcoder2` | 1 | 351 | 2 | new | 2 | yes | - | yes | - | 0 |
| `stella_en_v5` | 1 | 797 | 5 | new | 5 | yes | - | - | - | 0 |
| `t5` | 1 | 953 | 5 | load | 8 | yes | - | yes | - | 0 |
| `trocr` | 1 | 517 | 5 | new | 3 | yes | - | yes | - | 0 |
| `vgg` | 1 | 267 | 1 | new | 0 | - | - | - | candle-nn | 0 |
| `vit` | 1 | 416 | 4 | new | 9 | yes | - | - | - | 0 |
| `voxtral` | 4 | 1624 | 10 | load/new | 7 | yes | - | yes | candle-nn | 11 |
| `whisper` | 4 | 1195 | 4 | load | 4 | yes | - | yes | - | 0 |
| `with_tracing` | 1 | 195 | 6 | new | 7 | - | yes | - | - | 0 |
| `wuerstchen` | 7 | 1156 | 14 | new | 12 | - | - | - | - | 1 |
| `xlm_roberta` | 1 | 538 | 4 | new | 3 | yes | - | - | - | 0 |
| `yi` | 1 | 364 | 2 | new | 2 | - | - | yes | - | 0 |
| `z_image` | 7 | 2801 | 21 | new | 22 | yes | - | - | - | 2 |

124 modules, 24 quantized, 69 with a cache, 1 with a no-op dropout, 19 reading values on the host.
