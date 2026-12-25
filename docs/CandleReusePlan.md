# Moqui Math · Corrective plan for Candle reuse and mathematical composition

**Implementation handoff for the agent · 25 December 2026**  
Target repository [moqui-industrial/moqui-math](https://github.com/moqui-industrial/moqui-math/tree/mr-moqui) · branch `mr-moqui`  
Reviewed baseline [37d7a0d](https://github.com/moqui-industrial/moqui-math/commit/37d7a0d822cf5656903bf0f9f8a23964861ab390) · Candle fork [f56391a](https://github.com/moqui/candle/tree/f56391a037a48006af968518fca08551cbb7bbe0)

> **Priorities revised 25 December 2026 by [CompositionPlan.md](CompositionPlan.md):** the language, the catalog of patterns, the resolution of `CategoryObject` and the composition of models run by different engines come first; the Candle work (R2–R6) goes on as an independent provider workstream with the same contracts.

The inventory and the decisions G4.0 asks for are in [CandleModels.md](CandleModels.md).

## 1. Read this before the next change

Continue the higher-order language work. Pause new full-network rewrites until you have tested what the pinned Candle implementation exposes. Preserve all working code, reduced examples, negative tests and independent reference arrays. Do not revert anyone’s commits.

The scientist needs to work at three scales. They may choose a ready-made encoder, replace a block in an architecture, or invent an equation. A port succeeds when the scientist can make the intended change at the chosen scale and reproduce it from Moqui records. Rewriting the internal equations of a fixed production encoder adds no value to an experiment that only changes its classifier. Conversely, an opaque encoder cannot demonstrate a new attention equation.

**First two work items.** Finish the Residual(Linear) slice in Language §11.13 if it is still pending. Independently produce a feature-gated CPU proof that calls the pinned BertModel from math-engines. Join the two paths only after each has a passing reference test. The next integrated example combines a frozen native encoder with a replaceable mathematical head.

### What changes in the existing instructions

This addendum takes precedence for the following work items. Keep unrelated requirements in [HuggingFacePlan.md](HuggingFacePlan.md) and [HigherOrderPlan.md](HigherOrderPlan.md).

| Earlier instruction | New decision | Reason |
|---|---|---|
| G0–G2, rebuild missing functionality | Inspect and regress the current implementation first | The branch has advanced since the original brief |
| G3 and G3bis H01–H14 | Keep language and persistence goals | Native model reuse cannot supply higher-order mathematical notation |
| Three complete sources for every architecture | Require three forms for each representative pattern and the small conformance cases below | Full products multiply maintenance cost and share many identical blocks |
| G4, translate every architecture from upstream | Replace with G4.0–G4.6 in this document | Inspect existing implementations and choose a useful public boundary |
| Whole-model invocation proves a port | Count as native inference coverage only | The scientist may still be unable to inspect or replace the requested sublayer |
| Native forward implies training | Qualify input gradients, parameter gradients, training behavior and optimizer updates separately | Inference-oriented Rust implementations may omit training behavior |
| G5–G7 | Retain artifact checks, training, native preparation and offline release tests per declared capability | The same provenance and portability rules apply to both execution paths |

If work is already in progress, produce a disposition table by source path with owner, completed test, reuse decision and next action. Reclassify an existing handwritten implementation as a reference, a research variant or a fallback with a demonstrated gap. Delete nothing on the strength of a module name. Preserve uncommitted changes and avoid unrelated regeneration.

## 2. Establish what exists now

The following observations come from repository inspection. Repeat them against the actual checkout. They are not local build results.

| Observation | Consequence for the agent |
|---|---|
| [90a727c](https://github.com/moqui-industrial/moqui-math/commit/90a727c06ee607025eeedb36fb32768b33065e0c) added stored component resolution, lifecycle checks and finite indexed occurrences | Regress the records-only path, concurrent digest conflict, release status and indexed names. Keep the existing implementation when green. |
| [Language §§11.10–11.13](https://github.com/moqui-industrial/moqui-math/blob/37d7a0d822cf5656903bf0f9f8a23964861ab390/docs/Language.md) uses ordered members fixed at translation and describes operator inputs as proposed | Distinguish a known list of layers from experts selected after reading a token. The latter remains runtime work. |
| [37d7a0d](https://github.com/moqui-industrial/moqui-math/commit/37d7a0d822cf5656903bf0f9f8a23964861ab390) added accelerator host-step reporting and rejection | Extend this policy to native boundaries. Do not create a second setting with different semantics. |
| [math-engines manifest](https://github.com/moqui-industrial/moqui-math/blob/37d7a0d822cf5656903bf0f9f8a23964861ab390/crates/math-engines/Cargo.toml) directly includes candle-core and candle-nn from moqui/candle | Adding candle-transformers is a new optional integration. Check the entire host dependency graph for existing transitive copies. |
| [Provider registry](https://github.com/moqui-industrial/moqui-math/blob/37d7a0d822cf5656903bf0f9f8a23964861ab390/crates/math-engines/src/lib.rs) already registers CandleProvider | Extend its capability resolution. Avoid a second competing provider for the same Candle tensors. |
| [Pinned module list](https://github.com/moqui/candle/blob/f56391a037a48006af968518fca08551cbb7bbe0/candle-transformers/src/models/mod.rs) includes BERT, Stable Diffusion, FLUX, DeepSeek2, Qwen2/3 variants | A family name alone does not establish a version, weights, precision, API or derivative contract. |

### Baseline evidence

Run from the appropriate repository root. Discover the actual Cargo workspace and lockfile before choosing package flags. A component nested in MR Moqui may use the parent workspace. Use an isolated database. Record exact commands, outputs and failures.

```sh
git status --short --branch
git rev-parse HEAD
git log -5 --oneline
git grep -n -E 'candle-transformers|candle_transformers|candle-host-steps|HOST_STEPS'
git grep -n -E 'M040|E036|component-release-statuses|MdctComponent'
cargo metadata --format-version 1 --manifest-path crates/math-engines/Cargo.toml
cargo tree --manifest-path crates/math-engines/Cargo.toml -d
```

Check the actual runtime binary against framework changes. Run the existing Rust suites, worker and service checks, MathVocabulary, MathComposition, MathCatalog and prior numerical fixtures. Check loader errors separately. Repeat any unresolved catalog cases from G1. Preserve canonical records and diagnostics for legacy sources. Never mark a skipped hardware suite as passed.

## 3. Preserve G3bis and correct the notation

### Slice A · Formal operators

Follow the proposal in the current Language §11.13. This is target syntax until the parser, binder, emitter and readback tests pass.

```text
definition Residual "x + F(x)" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X
  F : ℝ^X → ℝ^X
  y ≔ x + F(x)

definition Linear "W x" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X, W ∈ ℝ^{X×X}
  y ≔ W x

definition Block "a residual layer" : DeepLearningModel, Inference
  let X be a set
  let a ∈ ℝ^X, M ∈ ℝ^{X×X}
  uses Residual(Linear) as r
  r: x = a, F.W = M
  out ≔ r.y
model b ≔ Block solved by Candle
```

1. Bind a = (1,2), M = diag(2,3). Require the inner result (2,6) and final result (3,8). Compare the expanded expression and the diagram add ∘ (id × f) ∘ duplicate.
2. Prove the long binding form and shorthand agree. Test a primitive, a named function, a local definition and a stored definition. Require explicit ports if the inference of input or output is ambiguous. Follow current diagnostics for missing or incompatible bindings.
3. Use F twice. The two applications own different intermediates but read one parameter identity. A weighted loss (2w + 3w)²/2 at w = 1 gives gradient 25 and after one plain SGD step of 0.01 gives 0.75. Count one update. Distinct states must remain distinct even when weights are tied.
4. Save the unbound template, restart and bind it from records. Refuse execution of an unresolved template. Reject wrong units, cycles and incompatible axes before opening a device.

**Why first?** A call to an existing engine should be one possible realization of F. Defining the interface in terms of a specific Rust class would prevent the scientist from substituting a formula later.

### Slice B · Static occurrence and dynamic choice

Use the current §11.10 convention for static repetition. Earlier examples using unordered braces for expansion must be corrected.

```text
let L = (1, 2, 3)
uses TransformerBlock as block_ℓ, ℓ ∈ L
block_1: X = X₀
block_ℓ: X = block_{ℓ−1}.Y, ℓ ∈ L ∖ {1}
```

An ordered list of layer roles can be expanded once. For a routed expert family, compile the available members once and evaluate the router for each input. A macro can emit the dynamic operation. A categorical plan can describe the same operation. Both require index and coefficient correspondence, explicit state and execution support.

Keep H01–H14. Prioritize H01–H03 and H11–H14 on the residual example, then H04–H10 on sparse routing, recurrent state and hybrid scheduling. Test the categorical representation against compatible mathematical contracts. Bind a compiled operator or a fixed instance only if identity and separate state are recoverable after restart. Never treat a MathModelDef as automatically a functor or a bill of materials as proof of naturality.

## 4. Replacement G4 work breakdown

### G4.0 · Inventory the exact dependency

**Reason.** Hugging Face main, the Moqui fork, the installed Cargo tree and ec.ml may expose different versions.

Generate a reproducible inventory from the resolved revision, covering every public model module once. Classify each entry as discovered, buildable, exercised or qualified per capability. Only deep-test the selected entries. Record public constructors, tensor layouts, masks, cache reset, config requirements, weight naming, state, host reads, device/dtype, forward, gradient connectivity, actual training behavior and fixture ownership. Use UNKNOWN for untested properties. Verify public accessibility by compiling from a downstream crate.

| Candidate | First boundary to examine | Decision if unavailable |
|---|---|---|
| BERT | BertModel, BertEncoder and BertForMaskedLM | Use the smallest callable public boundary that preserves the experiment |
| Stable Diffusion 1.5 | Native conditional U-Net predict, Scheduler, CLIP and VAE | Keep orchestration explicit and isolate the missing operation |
| SDXL | Native constructors plus dual conditioning, pooled features and time IDs | Verify the actual forward signature and checkpoint wiring before claiming parity |
| GPT-2 | Existing .math fixture and primitives | No dedicated gpt2 export seen in the reviewed module list. Search aliases and existing paths first. |
| DeepSeek V4 | Router, mixer and attention reference fixtures | DeepSeek2 alone cannot qualify V4 |
| Qwen4 MoE | Routed shared path and recurrent update | Qwen3 MoE alone cannot qualify Qwen4 |
| FLUX | Inventory and defer new port | Admit only after a concrete reuse experiment and approved scope |

**Exit.** Deliver an inventory and one decision per proposed new module. The decision must identify which scientific change would be impossible at the next coarser scale. A private implementation alone is insufficient reason to fork Candle.

### G4.1 · Opt-in Cargo integration

**Reason.** A new default dependency can enlarge the server and introduce duplicate tensor types before anyone needs the model library.

Use the same git source and exact revision as candle-core and candle-nn. If the checkout has advanced, follow the resolved project pin. Do not upgrade or patch the fork in this change. The following is an illustrative fragment to merge into existing sections in crates/math-engines/Cargo.toml.

```toml
[dependencies]
candle-transformers = { git = "https://github.com/moqui/candle", rev = "f56391a037a48006af968518fca08551cbb7bbe0", optional = true, default-features = false }

[features]
candle-models = ["candle", "dep:candle-transformers"]
```

Forward the opt-in flag from the component with `candle-models = ["math-engines/candle-models"]`. Preserve existing feature arrays. Append weak forwarding such as `"candle-transformers?/cuda"` to candle-cuda only where the pinned dependency declares the feature. Check cudnn, metal, vulkan and accelerate individually. Do not invent a cutile flag on candle-transformers. Its reviewed [manifest](https://github.com/moqui/candle/blob/f56391a037a48006af968518fca08551cbb7bbe0/candle-transformers/Cargo.toml) exposes no such flag. The Apple Accelerate backend and Hugging Face Accelerate are unrelated.

From the component root, after confirming workspace conventions, exercise at least the following matrix.

```sh
cargo check --manifest-path crates/math-engines/Cargo.toml --no-default-features
cargo check --manifest-path crates/math-engines/Cargo.toml --no-default-features --features candle
cargo check --manifest-path crates/math-engines/Cargo.toml --no-default-features --features candle-models
cargo test --manifest-path crates/math-engines/Cargo.toml --features candle-models
cargo tree --manifest-path crates/math-engines/Cargo.toml --features candle-models -e features
cargo tree --manifest-path crates/math-engines/Cargo.toml --features candle-models -d
```

Compare against the same no-default baseline before editing. Inspect the host binary with the real production feature set too. Cargo feature unification may already enable the dependency through another component. Distinguish the host’s existing dependency from explicit activation by math-engines. Record release size, build time, shared libraries and cold-start memory before and after the opt-in. Repeat with the approved lockfile in locked mode. Confirm backend-disabled builds never advertise native model availability.

**Exit.** One compatible Candle tensor type across the native bridge. No unexpected default feature activation. Consumer builds and prior tests remain green or existing failures are isolated.

### G4.2 · Expose capabilities through the existing provider

**Reason.** A model name, a native module and an executable mathematical contract are three different facts. A user must know exactly where they can substitute an implementation.

1. Trace registration, capability checks, execution budget, output extraction, host reads and training in `crates/math-engines/src/{lib,candle_provider,candle_host,candle_training}.rs`. Read the existing model-view and artifact-loading code before adding a bridge. Keep ec.ml’s production facade independent. Do not route training tensors through a JS serialization boundary.
2. Start with a closed registry of approved native constructors in compiled Rust. Expose stable semantic capabilities and versions. Do not accept arbitrary Rust symbols, script fragments, remote classes or service names from model metadata. A missing build feature or unsupported contract must yield a clear diagnostic before numerical work.
3. Match a realization on operator semantics, shapes and ordered axes, vocabulary and mask convention, selected weights, parameter identity, device, dtype, train/eval behavior, derivative requirements and state ownership. Require explicitly named ports for nontrivial tuples. A token classifier and a sequence encoder are different signatures.
4. An explicitly requested realization must either run as requested or fail with a reason. Automatic selection can use a semantically qualified alternative only under a declared policy. Report the chosen implementation, version, effective dtype/device, transfer policy and selection reason. Never switch from a custom scientific formula to a standard model by matching names or shape alone.
5. Keep immutable weights scoped to their verified revision and use separate mutable caches for each run or sequence. Test two users and two interleaved sequences. Do not share optimizer state or mutable scheduler instances accidentally. Enforce existing time, tensor-byte and cancellation controls. Check resources before allocations when possible.
6. Apply `candle-host-steps` to nested calls. The current mechanism observes reads routed through instrumented functions. Calls inside a third-party module can bypass those functions. Classify them as unknown until audited. Under strict policy reject an unqualified accelerator path rather than claiming zero transfers. Under permissive policy report what is unknown. A CPU check cannot certify CUDA.
7. For catalog publication distinguish compiled-in, configured, artifact-ready and verified. Keep operational policy in MoquiConf.xml. Store architecture constants with the versioned model. Keep the scientist’s source independent of crate paths and device IDs.

**Exit.** A native output flows directly into an ordinary Candle mathematical operation. Both a missing build flag and a shape mismatch fail predictably. The original source still executes when resolved to the independent mathematical realization under an appropriate policy.

### G4.3 · Import configuration, composition and weights as data

**Reason.** Transformers and Diffusers are valuable specifications of architecture, weight layouts, component responsibilities and reference behavior. Copying their Python class hierarchy into Moqui would tie the language to that hierarchy.

| Upstream source | Capture | Avoid |
|---|---|---|
| Transformers config.json | Explicit variant, model type, layer schedule, dimensions, activation, normalization, tied identities, vocabulary and special token semantics | Blind mapping from a model name to a function |
| Diffusers model_index.json | Declared component roles and their actual component configs | Treating a class list as the complete mathematical pipeline |
| Scheduler config | Prediction type, spacing, scale, history, timesteps and randomness | Assuming two schedulers with matching types produce the same trajectory |
| SafeTensors and shard index | Exact file identity, key, shape, dtype, layout and transformations | Silent reshaping, double transposes, accidentally cloned tied weights |
| Reference Python implementation | Equations, control dependencies, masks, defaults, caches and intermediate outputs | A runtime dependency on Python or arbitrary remote code |

Begin offline with small approved local assets. Resolve any Hub repository to an immutable commit and per-file byte digests before materialization. Check lengths, paths, shard completeness, duplicate keys, limits, missing mandatory components and conflicting declarations. Reject unrecognized behavior-changing options. Report unconsumed metadata separately. Do not execute auto_map or custom pipeline code. An unknown architecture can remain a discovery record.

Use the existing model lifecycle and entity engine. Apply this mapping as a starting hypothesis to be proven by readback.

| Meaning | Existing place to investigate |
|---|---|
| Reusable architecture revision | MathModelDef |
| Structural role or occurrence | MathModelDefComposition with existing role and validity rules |
| Bound instance and facts | MathModel and MathModelData at their existing grain |
| Executable formula | Transformation, TransformationOperand and related records |
| Configuration, documentation or precise opaque artifact | MathModelDefContent with explicit purpose and type |
| Learned values | Parameter, Vector, Matrix, Tensor and existing content references or verified manifests |
| Pattern and mathematical interface | CategoryObject, Morphism and composition records |
| Discovery | MathModelDefCategory, Rollup and Member |

Preserve `Transformation.mathModelDefContentId` for current opaque semantics. Never treat a documentation card as an executable. A compiled Rust capability is not an ONNX file. Do not overload `serviceName` as a mathematical function pointer. Store .math declarations as canonical records under the existing persistence contract. If current fields cannot distinguish two candidate bindings after restart, present the failing example and the smallest typed migration with rollback before changing the schema.

Keep the existing optional four-model training-source seed. Its cards identify possible experiments. Provenance for an executed run must identify the actual artifacts and data used. Keep imports idempotent, isolated from existing production records, transactional and subject to normal permissions. Test malformed data halfway through and observe the rollback from another connection.

**Exit.** A model can be resolved offline after restart without the source text. The reviewer can trace an output to a definition, exact role, effective native implementation, weights and input manifest. Changing a default or replacing a child leaves a released historical run interpretable.

### G4.4 · Deliver two integrated proofs first

#### Proof 1 · Frozen BERT and a mathematical head

Read the pinned [BERT implementation](https://github.com/moqui/candle/blob/f56391a037a48006af968518fca08551cbb7bbe0/candle-transformers/src/models/bert.rs). BertModel exposes token IDs, token-type IDs and an optional attention mask. Several internal structures are private. The reviewed Dropout forward returns a clone. Treat the first integration as evaluation-only. Passing a forward test or detecting an autograd graph does not qualify stochastic training.

1. Use a valid small config with one encoder block, two heads, hidden width eight and explicitly compatible remaining dimensions. Confirm exact config requirements in the pinned source. Use deterministic nonconstant weights, two sequences and distinct padding. Do not use all-zero weights. Supply the same prepared tensors and parameter mapping to all references.
2. Compare upstream evaluation-mode BertModel final hidden states with the direct Rust call and the provider result. Match the same output, excluding any upstream pooling head. Verify token type IDs, padding and intermediate shapes. Change only masked padding token IDs and check valid positions remain invariant.
3. Implement a masked mean followed by a replaceable linear head. This is the intended mathematics, not approved syntax.

```text
H ≔ Encoder(ids, segments, mask)
uᵦ ≔ (∑ₜ maskᵦₜ Hᵦₜ) / (∑ₜ maskᵦₜ)
logitsᵦ ≔ W uᵦ + b
```

For a hand fixture with rows (1,2), (3,4), (99,99) and mask (1,1,0), require u = (2,3). With W = diag(2,−1) and b = (1,1), require logits (5,−2). Define an explicit error or documented policy for an all-zero mask. Repeat the head as an expanded calculation, macro and typed diagram. Keep the native encoder fixed across all three.

4. Replace only the head with a compatible projection. Check identical encoder outputs and different logits. Reject a wrong feature dimension. Train the head for one step and verify a change in its weights and unchanged frozen encoder bytes. Label this result frozen-feature training. Run a separate test for input gradients and true encoder training if claimed. Include train/eval dropout behavior with a nonzero probability.
5. If the experiment changes self-attention, move the boundary inward. Reuse public layers where possible and the existing TinyBert mathematical implementation for the altered region. Document private API obstacles before any custom Rust work.

**Pass signal.** The scientist changes the head in .math without modifying Rust. The system can explain why the frozen native encoder was eligible and why a request for unsupported encoder training was refused.

#### Proof 2 · Native U-Net with a replaceable scheduler

Read the pinned [constructors](https://github.com/moqui/candle/blob/f56391a037a48006af968518fca08551cbb7bbe0/candle-transformers/src/models/stable_diffusion/mod.rs), [U-Net](https://github.com/moqui/candle/blob/f56391a037a48006af968518fca08551cbb7bbe0/candle-transformers/src/models/stable_diffusion/unet_2d.rs) and [scheduler trait](https://github.com/moqui/candle/blob/f56391a037a48006af968518fca08551cbb7bbe0/candle-transformers/src/models/stable_diffusion/schedulers.rs). The trait has a mutable step and an explicit timestep list. A naive increasing integer loop can silently change the algorithm.

Start with fixed conditioning tensors and known latent samples. The following is semantic pseudocode.

```text
τ ≔ scheduler.timesteps
z₀ ≔ scheduler.initialNoiseScale × rawNoise
for each position i in the finite order of τ
    t ≔ τᵢ
    x ≔ scaleModelInput(zᵢ, t)
    pᵤ ≔ Denoiser(x, t, unconditional)
    p꜀ ≔ Denoiser(x, t, conditional)
    p ≔ pᵤ + guidance × (p꜀ − pᵤ)
    (zᵢ₊₁, stateᵢ₊₁) ≔ Step(p, t, zᵢ, stateᵢ)
```

- Distinguish the position in the schedule from the actual noise timestep. Scale raw noise once. Feed the original current latent into the scheduler step and the appropriately scaled input into the denoiser. Keep native internal state encapsulated when the API owns it. Never update the same history twice.
- With pᵤ = (1,2), p꜀ = (3,1) and guidance 2, require (5,0). For a synthetic transition z′ = z − p/10 from (1,1), require (0.5,1) then (0,1) under constant prediction. This tests composition only. It is not a DDIM reference.
- Compare a real pinned scheduler against its own upstream reference on identical predictions. Then add the native U-Net. Compare model input, raw predictions, guided prediction, scheduler states where observable, latent at every step and VAE output. Start deterministic. For stochastic schedulers align actual noise draws or limit the claim to the deterministic subpath.
- Switch to a compatible second scheduler through the binding. Check each scheduler against its own oracle. Equal trajectories between different algorithms are not a pass criterion. Reject incompatible prediction conventions. Test two runs interleaved and repeat from a fresh instance.
- Verify restart with a serializable state or deterministic replay from pinned inputs. The Scheduler trait alone does not promise state export. If neither is possible, advertise resume as unsupported. Add SDXL only after proving both conditioning streams, pooled and size/crop inputs and the concrete forward path.

**Pass signal.** Changing the update rule requires no U-Net rewrite. A new mathematical step can replace a native implementation without hidden state sharing. Record which blocks are replaceable and which remain opaque.

### G4.5 · Implement only demonstrated gaps

Before adding a native implementation, record the missing mathematical contract, existing candidates, smallest failing input and precise incompatibility. Choose the first adequate route.

1. Use a public pinned native block if it meets the requested interface and mode.
2. Compose existing .math definitions or tensor primitives where the scientist needs to vary the equation.
3. Add a reusable general operation if the mathematical language cannot express the pattern or the measured resource budget makes the transparent reference unusable.
4. Consider a narrowly scoped upstream contribution when a private API is the only blocker. Keep it separate from this component change and obtain project approval before changing the fork pin or publishing externally.

Retain these small stress tests from HigherOrderPlan. Do not start a dedicated full-network provider for either family.

| Pattern | Required variation | Numerical witness |
|---|---|---|
| Routed expert family | Replace Qwen normalized softmax selection and gated shared path with DeepSeek corrected selection or table lookup | With post-score values (0.6,0.3,0.1), expert values (2,4,8), k = 2 and shared 6, Qwen half gate gives 17/3. DeepSeek correction (0,0,0.4) and scale 2 gives approximately 82/7. |
| State transition | Exchange full unroll and chunked recurrent evaluation | Scalar k = 1, β = 1/2, initial zero. For (q,v,g) = (1,4,0) then (2,5,log(1/2)), obtain outputs 2 and 6. Resetting at step two incorrectly gives 5. |
| HyperConnection | Bind attention and then a routed block | Check pre/post gates, transpose and one column pass followed by m−1 row/column pairs. Test m = 1, 2, 20. |
| Hybrid stack | Three linear layers then one indexed layer, followed by an explicit alternate schedule | Verify the static occurrence roles change only when the configuration changes. Two tokens may select different experts without recompilation. |

Codesign a reference path and an optimized path. For a finite family, record expert identity alongside each coefficient. At ties compare the declared policy. Verify sparse work by measuring evaluated token-expert assignments, not only the number of kernels. Compare gradients away from discontinuities. A provider optimization must preserve the scientific contract and disclose any unsupported derivative.

### G4.6 · Independent comparison and release

For each test identify the exact claim and the independent source of truth.

| Claim | Minimum evidence |
|---|---|
| Native binding | Direct Rust invocation versus provider, same bytes and outputs |
| Fidelity to the named architecture | Independent upstream reference with matching config, weights, mode, preprocessing and intermediate arrays |
| Linguistic equivalence | Expanded, macro and categorical forms of the selected pattern plus a hand-computed or independent oracle |
| Scientific editability | Change one declared operation from .math, show the expected intermediate difference and reject an incompatible replacement |
| Persistent composition | Generated entity records, isolated import, restart without source, reverse usage and historical revision evidence |
| Gradient support | Named target parameters or input tensors, analytical or finite-difference reference, no unexpected detach |
| Training | Explicit train/eval semantics, controlled randomness, loss, optimizer slots, one update and next update after restart |
| Accelerator execution | Actual device, measured transfers and fallback evidence under permissive and strict settings |
| Offline independence | Run on prepared artifacts without a Python runtime, network access or LibTorch dependency in the Candle-only acceptance build |

**Do not count three front ends calling the same implementation as three independent numerical references.** Use a separate oracle. A synthetic configuration proves only its tested shape and paths. Keep real checkpoint, full-scale inference, training and restart status separate.

Before looking at results, choose tolerances by operation, actual accumulation dtype and reference backend. Check element count, axes, finite values and masks before floating errors. Compare integer IDs exactly after explicit index conversion. Preserve the existing FP64 toy thresholds for their original tests. Record the first divergent intermediate, maximum absolute and relative errors, location and treatment of near-zero values. Never widen a tolerance merely to pass.

## 5. Revised release matrix

| Target | Required now | Later or conditional |
|---|---|---|
| Residual, routing, recurrence, mixer, masked pooling, guidance | Three forms on reduced fixtures, reload and independent arithmetic | Kernel specialization after profiling |
| TinyBert and TinyGPT2 | Keep prior reference coverage and prove the selected reusable subpatterns | No mandatory third complete source where it adds no distinct coverage |
| BERT base | Native encoder plus replaceable scientific head | End-to-end training only after training semantics qualify |
| Stable Diffusion 1.5 | Native denoising boundary and explicit finite pipeline | Real checkpoint and additional scheduler variants under separate evidence |
| SDXL | Audit actual conditioning and component coverage | Full pass after both text paths and latent sequence qualify |
| TinyDeepSeekV4 and TinyQwen4MoE | Representative patterns and reduced architecture checks from G3bis | Full checkpoints, multimodality and large-scale deployment require separate qualification |

Keep the earlier goals for the four checkpoint families. Budget independent milestones rather than conditioning every language change on an expensive checkpoint download. The reduced tests do not retire an open full-checkpoint gate.

## 6. Execution order, regression loop and handoff

| Change | Deliver independently | Stop condition |
|---|---|---|
| R0 | Baseline, inventory, disposition of existing work, corrected docs | Unidentified repository or incompatible dependency resolution |
| R1 | Residual formal, three representations and readback | Lost identity, name capture or incompatible math domains |
| R2 | Opt-in dependency and CPU BERT spike | Type duplication, unexpected defaults or unverified artifact mapping |
| R3 | Provider bridge, capability checks, catalog linkage and frozen-head proof | Silent fallback, ambiguous execution or broken permissions |
| R4 | Native diffusion components and scheduler substitution | Incorrect timestep order, cross-run state leakage or hidden incompatibility |
| R5 | Missing generic language operations and stress fixtures | New primitive with no demonstrated gap |
| R6 | End-to-end parity, regressions, offline run and published evidence | Any unsupported capability advertised as verified |

R1 and R2 can progress independently after R0. G3bis mathematical fixtures can proceed while checkpoint access or hardware remains blocked. Never make an unrelated release depend on access to restricted weights.

For every slice run the following loop.

1. Record the failing example or baseline limitation. If the capability is already working, preserve it and add only the missing regression.
2. Apply the smallest change. Run the positive, negative and boundary cases.
3. Mutate one assumption in the test fixture, such as a mask, timestep order, weight identity, unsupported device or shared cache. Require the intended failure. Restore the fixture.
4. Export, import and reload where persistence is claimed. Repeat from a new connection. Check rollback and absence of orphan records.
5. Rerun prior fixtures, current crate and worker tests, server checks and service regression suites. Check git diff and isolate unrelated edits.
6. Record PASS, FAIL, PARTIAL, BLOCKED or NOT RUN per capability. Report command, checkout, environment, seed, expected, actual and evidence location. No GPU or unavailable checkpoint means no PASS for that path.

### Documentation to reconcile in the repository

- **docs/HuggingFacePlan.md** — supersede the old G4 instructions with these gates and preserve G5–G7. Explain the two scales of evidence, pattern and product.
- **docs/HigherOrderPlan.md** — revise the initial decision, example table, section E and final acceptance criteria together. Remove any requirement for three full implementations of every model. Retain the three forms for the named small patterns.
- **docs/HuggingFace.md** — update obsolete database-component status, distinguish native reuse from formula coverage, and use the accepted §11.10 indexed notation.
- **docs/Language.md** — keep §11.13 proposed until the tests pass. Document exact accepted bindings, defaults, errors, state ownership and derivative contracts. Label illustrative formula fragments clearly.
- **docs/Verification.md and docs/Catalog.md** — publish the capability matrix, source revision, real command lines, fixture locations and explicit unsupported modes. Preserve unresolved prior checks.

### Final response expected from the implementing agent

Report the reviewed commits and dependency tree, preserved work, removed duplication, public native boundaries, formulas still editable by the scientist, validation evidence and remaining gaps. Demonstrate two changes without editing Rust, one scientific head or router and one scheduler or state transition. Show one intentionally rejected substitution and its diagnostic. Identify which results still depend on external weights or hardware.

**Definition of success.** A reviewer can select a reusable mathematical pattern, inspect its concrete realization for a given run, replace a compatible part, reproduce the result offline and tell exactly where the framework delegates numerical work to Candle.
