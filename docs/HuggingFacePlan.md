# Moqui Math implementation plan · From reusable patterns to native training

**Target branch** `mr-moqui` in [moqui-industrial/moqui-math](https://github.com/moqui-industrial/moqui-math/tree/mr-moqui). This plan consolidates persistence, catalog, categorical composition and the selected Hugging Face ports. Read [the project guide](HuggingFace.md) and [the optional XML](../test/fixtures/huggingface/MathHuggingFaceExampleData.xml) together. The plan describes work to verify or implement. No milestone is certified by this document.

> **G4 superseded 25 December 2026 by [CandleReusePlan.md](CandleReusePlan.md) G4.0–G4.6.** The pinned Candle already implements several of these architectures ([CandleModels.md](CandleModels.md)), so G4 now starts from an inventory, reuses a native boundary where the experiment does not change it, and writes formulas where the scientist changes the mathematics. Two scales of evidence are kept apart: a *pattern* (a block the scientist can inspect and replace, proven in three forms on reduced fixtures) and a *product* (a named architecture with its real checkpoint, proven against the upstream reference). G0–G3 and G5–G7 stay as written.

## Acceptance contract

A scientist receives prepared numeric data, composes a model in two ways and changes one mathematical component without touching a tokenizer or a device driver. A second user can reconstruct the exact run from the database and retained artifacts. Both users can run the supported experiment without Python, Transformers, Diffusers or Accelerate installed.

Deliver four distinct results per family. Track architecture parity on reduced inputs, real checkpoint compatibility, full inference and a repeatable training update separately. Track native raw-input preparation as a fifth result. Never infer one from another. A toy U-Net update does not qualify SDXL fine-tuning.

### Working rules

- Read repository instructions and record the component, framework and provider revisions. Preserve parallel edits. Use isolated PostgreSQL databases, an isolated artifact directory and a baseline without the optional seed.
- Inspect Language §§8 and 11, Verification, Catalog, MathEntities, MathData, MoquiConf and the Rust fixtures. Locate the real service entry points and test commands on the checkout. Rebuild stale binaries. Record the full seed loader result independently of test totals.
- Preserve the existing LibTorch path and the separate framework production API. Use Candle first. Keep hardware inventory and reservations optional. No dependency from moqui-math to moqui-device. No distributed training requirement in this release.
- Put operational defaults and resource limits in MoquiConf. Keep model parameters in versioned data. Keep scientific constants and operator semantics explicit in the mathematical specification. Use localized diagnostics.
- Write a failing test before a correction, apply the smallest fix, rerun the test, then its negative counterpart and adjacent suites. At each gate publish commands, inputs, expected and actual values, first mismatch, logs and commit. Use PASS, FAIL, PARTIAL, BLOCKED or NOT RUN. Continue independent work after a blocked gate.

## G0 · Establish the baseline

1. Run component validation, crate and worker tests, MathVocabulary, MathComposition, MathCatalog and the two Transformer fixtures. Capture canonical emitted records and negative diagnostics for the existing corpus. Record CPU/GPU, precision, features and fallback behavior.
2. Check local parameter binding, shared weight identity, vocabulary loaded through the Entity Engine, definition digests and depth controls. Test an extension-provided enumeration on server and the explicit offline vocabulary separately.
3. Build a capability matrix by operator and backend. Include forward, backward, dtype, device, memory limit and implicit transfers. Require a strict placement mode that rejects an unexpected CPU fallback. A missing GPU is NOT RUN.

**Exit** — A clean baseline is reproducible and unexplained differences are isolated before adding new inputs.

## G1 · Finish persistence and the catalog

### G1a. Persistent components

- Persist Tokens, Norm, Heads and Feed individually. Restart without source files or definition-source copies. Resolve local declarations first and exact database identities second. Reconstruct from records. Read each distinct definition once, remap typed keys per occurrence, preserve shared references and leave the source definitions untouched.
- Compare local and persisted expansion by graph isomorphism with a declared bijection, ownership, occurrence counts, order and reverse usage. Include Unicode and unrelated opaque IDs. Exercise nested components, missing inputs, duplicate aliases, ambiguous symbols and cycles. Check ten direct occurrence roles in each small Transformer.
- Resolve and persist under a consistent snapshot or verified revisions in one transaction. Race a concurrent child update. Accept a coherent revision or a conflict and rollback. Release database locks before long numerical work. Inject failure midway and verify from a second connection. With persist=false check for stray definitions and instances separately from legitimate run logs.
- Enforce service permissions for read/run and edit. Test a configurable approval rule against every transitive component, including future validity, withdrawn, null and direct production transitions. A released plan remains pinned. An experimental plan may resolve drafts under explicit policy.
- Support indexed occurrences over finite ordered sets. Test zero, one, two, maximum and overflow. Reject ambiguous order. Compare explicit and indexed forms with shared masks and distinct weights.

### G1b. Close earlier verification items

| Cases | Required evidence |
|---|---|
| C01, C02 | Reload twice and restart. Upgrade a populated database without losing local classifications. |
| C16, C17 | Classify an approved definition and compare its run before and after. Replacement must not rewrite history. |
| C18, C19 | Two synchronized PostgreSQL transactions attempt duplicate edges and temporal cycles, including future intervals. |
| C20, C21, C24 | Browser tests for curator, reader, denied user and supported visibility filters. Add a seventh axis. Verify navigation, asOf milliseconds and pagination. |
| C22, C23 | Measure 1,000/10,000 and 10,000/100,000 categories/memberships, query counts and memory. Lower depth, path and node limits independently and verify E043. |
| C25, C26 | Roll back an interrupted import. Rebuild and execute the complete component, Rust and worker regression suites. |

Recheck previously green cases against the actual checkout. Preserve the seed-only pattern counts by isolating optional examples. Verify OR within axes and AND across axes.

## G2 · Install discovery examples and prove their limits

1. Place the companion XML outside automatically loaded production data, for example under test fixtures. Use an explicit example profile and the normal Entity Engine loader. Load after MathModelDefCategoryData.xml. Check for ID collisions before merging.
2. Expect two new content-purpose enumerations, four draft definitions, eight documentation links and nine category memberships. Each draft has one model page and one candidate dataset page. Verify seven unique URLs. Flickr8k is shared. Check the existing MmCntDocs, MmtDlModel, MathModelDraft and category references.
3. Verify repeated import, restart, clean rollback on an invalid FK, no outbound requests and no changes to other definitions. Run an offline catalog query by purpose and check reverse links. Confirm that documentation cannot be executed, selected as a binary or promoted by itself.
4. Keep these records as discovery examples. Publish executable ports under separate versioned identities. Retain curated links on those definitions when needed. Never infer training provenance from the existence of a candidate link.

**Exit** — A curator can find all four references and distinguish available artifacts from unimplemented ones. A reader can inspect metadata without a download credential.

## G3 · Make patterns executable at two scales

1. Round-trip a primitive, an opaque ONNX function and a composed model through existing entities. Preserve exact content identity for opaque execution. Test two instances of one definition with different weights. After restart resolve each arrow to the correct instance and query inverse usage. Only propose a new typed association if the existing records cannot express that distinction. Document the failing example first.
2. Catalog CategoryObject contracts, Morphism signatures, concrete realizations and patterns. Include axes, dtype, units, vocabulary identity, state and derivative policy. Keep classification separate from mathematical composition. Search by input, output and capability. Distinguish abstract, identity, atomic, composite and service arrows. Reject an executable atom with simultaneous serviceName and transformationId.
3. Specify syntax and negative diagnostics in Language.md before implementation. Preserve existing service notation. Implement mathematical binding, composition, products, permutations and explicit fan-out. Check domains and codomains before numerical evaluation. Validate identities, associativity and declared equations on pattern realizations. A finite presentation need not enumerate infinitely many paths.
4. Use CmpPair as the first proof. Compare the macro with δ ∘ (f × f), both intermediate vectors, a shared W and c, two occurrence identities and distance 1.3442846367952552 within 1e-12 in CPU FP64. Reject the wrong feature dimension even when a flat element count matches.
5. Compile training compositions into a common differentiable plan. For independent instance orchestration, preserve child run evidence and reject unsupported gradient crossings. Compare two separate, initially equal parameter gradients summed together against the shared gradient. Verify centered finite differences at several step sizes and a single update. Repeat for GPT-2 tied embeddings.
6. Exhibit a pattern with two compatible implementations. Map objects and generating arrows, then check identity, composition and equations. Label a natural transformation only after testing the corresponding commuting squares. Distinguish structural checks, numerical checks and general proofs.

**Exit** — Both forms can be reloaded and compared. The expanded form has one execution context. The orchestrated form reports its actual execution boundaries and derivative support.

## G4 · Prove the architecture with prepared numeric fixtures

*Superseded by CandleReusePlan G4.0–G4.6; kept for its pass conditions, which still apply to the references they name.* Start with local arrays. Keep tokenizers and live downloads off the critical path. For each family deliver macro and categorical sources, canonical emitted seed, reusable definitions, weight map, fixture arrays, numerical oracle and a small negative suite. Generate executable seed from the compiler. Maintain the discovery XML separately.

| Order | Work | Pass condition |
|---|---|---|
| T1 | TinyBert and TinyGpt | Compare all 15 fixture outputs per model, exact shapes, finite values and absolute error at most 1e-10 on Candle CPU FP64. Check both residual branches and both normalization placements. |
| T2 | BERT base uncased and masked-LM head | Check word, position and segment embeddings, attention masks, GELU, epsilon, projection, tied decoder and bias. Verify masked logits and loss. |
| T3 | GPT-2 | Check Conv1D orientation, packed QKV split, causal mask, final normalization and tied output. Compare next-token logits. Test padded batches and full-prefix vs cached execution if cache is offered. |
| D1 | Reduced diffusion | Compare residual and cross-attention blocks, prediction combination and one then two deterministic scheduler steps. Include solver history and fixed per-step noise where needed. |
| D2 | SD 1.5 | Bind prepared CLIP IDs, text encoder, conditioned U-Net and VAE. Compare unconditional and conditional predictions, guidance, every latent and decoded numeric pixels. |
| D3 | SDXL base | Exercise both text paths, intermediate and pooled features, time IDs and crop geometry. Verify the base independently of any refiner. |

For D1–D3 pass a state object through a finite schedule. Reject an unbounded cycle. Verify prediction type, scheduler configuration, initial scale, input scaling and VAE scaling. Register the source of each operation as mathematical definition, provider kernel or opaque boundary. A wrapper around an entire upstream network fails architecture coverage.

## G5 · Resolve real artifacts and train

- Start with authorized, pre-staged local files. Record Hub owner/repository, immutable revision, relative path, byte length, digest, format, config and any tensor key. Validate model_index.json for diffusion, component configs, single and sharded SafeTensors, index coverage, shape, dtype, transposition and aliases. Reject missing shards, duplicate or unaccounted mappings and corrupted bytes. Do not execute downloaded repository code.
- Record dataset revision, config, split, ordered example identifiers, transformations, masking choices, batch digest and preprocessing revision. Capture weights, trainability, optimizer hyperparameters and slots, step, random state, scheduler state and environment. Prove a run-to-artifact lookup after restart. If a link is mutable, preserve the immutable resolved manifest independently.
- Compare score masks and denominators by hand. For GPT shift labels once. For BERT retain only selected targets. For diffusion fix latents, noise and timesteps and match the reference target convention. Freeze declared parameters and assert they remain unchanged. Test a shared weight update exactly once.
- Compare loss, selected gradients, optimizer slots and parameters for one step. Save, restart and compare the next update against an uninterrupted two-step run. Test full precision first. Record justified absolute and relative tolerances before reduced precision trials. Fail on NaN, infinity, wrong shape or zero compared elements.
- Report small-block training, full checkpoint inference and full-model training independently. Preserve full-batch evaluation for objectives that couple samples. Chunk only with a tested equivalent reduction.

## G6 · Integrate native preparation last

The MR Moqui developer implements this stage in Rust and JS. Keep the scientist's sources from G4 unchanged.

| Capability | Integration and verification |
|---|---|
| Hub and storage | Prefer existing approved connectors or a local mirror. If necessary evaluate hf-hub. Keep credentials outside seeds. Test offline cache hits, missing revisions, cancellation and atomic publication. |
| Dataset access | Read the selected format through an existing Rust reader or approved conversion. Support deterministic split selection, bounded batches and reproducible shuffling. Never require Python datasets at runtime. |
| Tokenizers | Use the Rust tokenizers crate with pinned assets, normalizer, special IDs, padding and truncation rules. Test empty input, accented Unicode, punctuation, leading whitespace, long sequences and pairs. Compare IDs and masks exactly. |
| Diffusion inputs | Verify image decode, channel order, resampling, normalization, caption policy and both SDXL tokenizer outputs. Keep trainable modules inside the graph. |
| Other infrastructure | Inventory existing SafeTensors, HTTP, cache, image and Parquet support first. Add dependencies only for demonstrated gaps. Record feature flags, licenses and resource implications. |

Compare the native batch to the frozen oracle and rerun G4 and G5 without changing the model source. Change one tokenizer revision deliberately and require a contract error or explicitly versioned re-preparation. Cache keys must include the preprocessing recipe.

## G7 · Prove independence and publish evidence

1. Create a runtime without Python, pip, Transformers, Diffusers, Accelerate or network access. Run CPU fixtures using Candle without linking LibTorch for this proof. Retain separate LibTorch regression coverage. Keep the optional oracle generator outside the production dependency graph.
2. Test device selection, actual placement, memory limits, precision, checkpoint recovery and clear unsupported-operation errors. Where available, verify GPU identity inside the visible device set. Do not treat single-device success as evidence of distributed capability.
3. Repeat each model through both composition paths on identical prepared inputs. Replace a compatible block, reject an incompatible block and demonstrate a trace back to exact weights, data and preprocessing. Compare at the first divergent intermediate.
4. Publish one row per model, revision, path, provider, device and dtype. Include columns for fixture parity, real weights, inference, gradient, update, resume, native preparation and offline execution. Attach commands and references to retained evidence. Report unknowns explicitly.
5. Update Language.md, Catalog.md, Verification.md and the project guide. Add a quick start with a verified checkout command and a prepared fixture. Do not present proposed grammar as released syntax.

**Release decision** — State exactly which workflows can replace Python. A model with only reduced fixture parity stays experimental. An inference-only port must say so. Defer RoBERTa, Llama, additional diffusion families and distributed execution until the relevant reusable blocks have passed their gates.

