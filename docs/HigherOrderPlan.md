# G3bis and G4 extension · Higher-order mathematical composition

**Implementation brief for the Moqui Math agent**  
Branch `mr-moqui` · Read with [the expanded project guide](HuggingFace.md) and the existing [plan](HuggingFacePlan.md).

> **Revised 25 December 2026 by [CandleReusePlan.md](CandleReusePlan.md).** Where the two disagree, CandleReusePlan wins. G3bis and H01–H14 stay. Three forms are required for each representative pattern (residual, routing, recurrence, mixer, masked pooling, guidance) and for the small conformance cases, not three complete sources for every architecture. Section E's families are now gated by the release matrix of CandleReusePlan §5, and the native model library is inventoried in [CandleModels.md](CandleModels.md) before anything is ported.

## Decision and handoff

The user wants a scientist to write a new model almost as on paper. Deliver three ways to express a calculation, with one shared meaning. A user may write ordinary formulas, parameterize a definition by another operation, or bind typed categorical roles to catalog entries. Allow mixtures in the same model. Keep the existing simple syntax usable without knowledge of category theory.

Insert G3bis after the original G3 contract work, before broad architecture porting. Start the new small fixtures immediately to drive design. G0–G2 and G5–G7 remain binding. The original four checkpoint targets remain separate from the two new language stress tests. Preserve the existing optional four-model discovery seed. Do not invent Hub checkpoint URLs from the Transformers source directory.

| Workstream | Required output |
|---|---|
| Compiler | Grammar proposal, parser and typed resolution, diagnostics, canonical entity emission and readback |
| Runtime | Reference execution, sparse selection, bounded state transitions, derivatives and backend capability checks |
| Data model | Evidence that the existing entities suffice or one minimal migration with an explicit counterexample |
| Examples | Three forms per representative pattern, generated seed, input manifests, independent expected results and comparison tests |
| Documentation | Accepted grammar, catalog instructions, verified commands, capability matrix and remaining gaps |

**First mergeable slice.** Implement Residual(Linear) all the way through persistence before generalizing the syntax. Then route three constant experts, then carry one scalar state over two steps. These cases isolate substitution, data-dependent selection and recurrence. Do not begin by implementing a full DeepSeek provider.

## A. Inspect the checkout before editing

1. Read local instructions. Record branch, SHA, dirty files, framework build, DB, features and provider versions. Avoid other agents’ files and unrelated generated changes. Use an isolated database and clean artifact directory.
2. Check [Language §§8 and 11](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/docs/Language.md#11-persistence-persist-replace), Verification.md, Catalog.md, MathEntities.xml, MathData.xml and MoquiConf.xml. Locate the compiler and server read/write paths by following an existing `uses` occurrence from source to a reloaded run. Start with [transformers.rs](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/crates/math-engines/tests/transformers.rs).
3. At review time §11.10 documents local components with scalar, array and set inputs. Indexed occurrences are described as future work. §11.11 describes database resolution as proposed. Check the current commit and close existing gaps once. Reuse existing topk, argsort, gather, scatter and reduction capabilities where supported. Verify which backend returns values versus positions and which supports backward.
4. Save canonical outputs and errors for the existing corpus. Run the current component checks, vocabulary, composition and catalog specs, Rust crate and worker suites. Capture any existing failures separately. Verify that every baseline seed file loaded.
5. Freeze upstream code by repository commit before generating expected arrays. Record the precise source, config, generated model, dependency versions, dtype and optional kernels. A blob ID identifies a file, not a checkout. The following GitHub blob IDs identify the reviewed files.

| File | Reviewed blob |
|---|---|
| [DeepSeek V4 model](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py) | e824801f575f97b62e18d362a1f2526c8d993eee |
| [DeepSeek V4 config](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v4/configuration_deepseek_v4.py) | f265683675df02d270947fec0899eef824bbaeea |
| [Qwen4 MoE model](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) | 76400ceb833d459a8341cf3ea68556d2c3c1d1fd |
| [Qwen4 MoE config](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py) | 6b251a72b9257a7e69fd58592b93f8fccd6116a3 |
| [Moqui Math language](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/docs/Language.md) | 60bd5acd8577d886d5d73821822a115c13aa16b2 |

## B. Contract before syntax

Use a typed operator formal F with domain, codomain, shape variables, supported scalar domain, relevant units, state inputs and outputs, and differentiability. Bind a primitive Transformation, a MathModelDef template with its arguments, a fixed MathModel or a catalog Morphism with a unique mathematical realization. Keep the distinction between an operator, a dataset value and an invocation. A name match cannot establish compatibility.

| Author asks for | Compiler action | Evidence retained |
|---|---|---|
| Ordinary expression | Type check and build operations | Typed operands and results |
| Macro with operator parameter | Resolve once and expand hygienically per occurrence | Definition revision, role, binding and shared identities |
| Categorical diagram | Check arrows, products, equations and realization | Domain, codomain, diagram and selected implementations |
| Dynamic family selection | Compile a finite family and an index-producing expression | Family ordering, selected IDs and corresponding coefficients |
| Recurrence | Validate an initial state, finite order and typed transition | Initial state, iteration domain, transition and final state |

### Entity round trip

- Inventory Transformation, TransformationOperand, MathModelDef, MathModelDefComposition, MathModel, MathModelData, CategoryObject, Morphism, MorphismParameterBinding, MorphismComposition and its components. Check actual keys and ownership. Keep MathModelData at its data-fact grain. Keep MathModelDefComposition as the design bill of materials. A design occurrence is distinct from a routed token event.
- Operator formals are typed references. Do not persist a string to evaluate later as Rust, JS, SQL or a service name. Preserve the existing exact content reference for opaque artifacts. Keep Harness service morphisms separate from mathematical operators. Reject an executable atom carrying both implementation mechanisms.
- Try two models of the same definition with distinct parameter snapshots and one shared weight used twice. Round-trip a bound pattern after restart without the source or definition-sources copy. Reconstruct the selected instance, parameter identity, family order and inverse usage. Test opaque IDs with identical prefixes.
- A schema change requires a failing round trip showing two distinct intended plans yielding indistinguishable records. Supply the minimal typed association, migration, rollback, defaults and regression. Avoid one enum per named architecture. Preserve the legacy default behavior of ordinary `uses`.
- Compile from one coherent revision snapshot and commit changes atomically. Inject an error midway and check from another connection. With persist=false verify no new definition or instance. Separate legitimate run logging from model persistence. Resolve permissions and release policy before dispatch. Preserve a historical as-built manifest even after replacement of a child.
- Avoid retaining a database transaction for numerical computation. Save large selections or states as checked array artifacts where appropriate. Store enough information for reproducibility at the configured evidence level. Do not require one database row per token per expert.

## C. H01–H14 acceptance matrix

These are expressiveness requirements. A passing test that uses existing facilities is preferable to a new construct.

| ID | Deliverable and positive test | Failure or boundary test |
|---|---|---|
| H01 | Pass a typed primitive into Residual and apply it once | Wrong codomain, incompatible axes or units |
| H02 | Bind a local and then persisted definition, including nested operators | Missing formal, expansion cycle, name capture |
| H03 | Bind a mathematical arrow to a precise realization | Unresolved role, service conflict or two ambiguous instances |
| H04 | Declare an ordered finite family of operators with one signature | Missing or duplicated family index |
| H05 | Expand two and four indexed blocks with stable roles | Empty-range semantics, limit plus one, unordered recurrence |
| H06 | Restrict a finite domain by a causal predicate depending on t | Future token, empty window, invalid index |
| H07 | Run scalar then rectangular matrix recurrence whole and chunked | Missing initial state, accidental cycle or cross-sequence leakage |
| H08 | Route two tokens to distinct expert lists without recompilation | Invalid k, duplicate indices, tie and nonfinite scores |
| H09 | Specialize layer choices from cases and test runtime predicates separately | Incomplete, overlapping or differently typed branches |
| H10 | Verify indexed weighted sum, outer product and transpose on unequal axes | Accidental broadcasting, unbound index, wrong contraction |
| H11 | Compare expanded, macro and categorical forms after DB restart | Same final value with different parameters must fail identity checks |
| H12 | Compare gradients, tied accumulation and an optimizer update | Unsupported derivative, silent detach or selection discontinuity |
| H13 | Compare optimized kernels against transparent reference formulas | Unreported CPU fallback, hidden dense execution or increased peak memory |
| H14 | Export canonical seed, load clean DB and reconstruct without source | Concurrent revision change, invalid FK, partial write or stale cache |

## D. Implement in small vertical slices

**All .math excerpts below are proposed mathematical notation.** Resolve actual grammar in Language.md. Do not copy these strings into fixtures and mark them runnable before parser, lowering and execution agree. Use the same example names in documentation and tests.

### D1. A residual block in three forms

```text
y ≔ x + W x
```

```text
definition Residual(F : X → X)
    y ≔ x + F(x)

uses Residual(Linear) as r
r: x = x, F.W = W
```

```text
category ResidualPattern
    object X
    f : X → X
    duplicate : X → X × X
    add : X × X → X
    residual ≔ add ∘ (id_X × f) ∘ duplicate
```

Bind f to the same Linear implementation. Set x = (1,2), W = diag(2,3). Require f(x) = (2,6) and y = (3,8). Replace W by identity and require (2,4). Reject a three-component output. Prove capture avoidance using an inner symbol also called x. Compare both ordinary and qualified bindings. The categorical diagram carries its own provenance even when the optimized numerical plan equals the expanded one.

Repeat with two uses of a shared scalar w. Let the loss be half the square of 2w + 3w. At w = 1 expect gradient 25, equal to gradients 10 and 15 on independent copies. A plain SGD step at learning rate 0.01 gives 0.75. Count one update. Test distinct recurrent state with shared weights.

### D2. Expert routing is data-dependent

```text
definition RoutedBlock(Expert, Shared, Router, Gate)
    uses Expert as f_e, e ∈ E          % E an ordered set fixed in the definition (§11.10)
    (I,w) ≔ Router(x, tokenId)
    y ≔ Gate(x) Shared(x) + ∑ⱼ₌₁ᵏ wⱼ f_{Iⱼ}(x)
```

The formal Router returns ordered pairs of index and coefficient. Evaluate it exactly once per input. The categorical implementation must expose the same selection, using a pairing of payload and route followed by dispatch. The expanded reference may explicitly compute all three finite experts on this small fixture. The production sparse path must skip unselected experts.

| Case | Score inputs and choice | Expected using one-based expert positions |
|---|---|---|
| Common | Scores (0.6,0.3,0.1), expert outputs (2,4,8), shared output 6, k = 2 | Feed scores directly for this policy test |
| Qwen | Normalize selected scores, shared gate σ(0) | IDs (1,2), weights (2/3,1/3), result 17/3 |
| Qwen variant | Disable normalization, same gate | Weights (0.6,0.3), result 5.4 |
| DeepSeek | Add (0,0,0.4) for selection only, scale 2, full shared path | IDs {1,3}, associated weights 12/7 and 2/7, result ≈ 82/7 |
| DeepSeek table | Select (2,3) from token lookup, scale 2 | Weights 1.5 and 0.5, result ≈ 16 |

Run a second token with scores (0.05,0.25,0.70). Require a changed choice with the same compiled family. Qwen normalized weights are 14/19 and 5/19 for experts 3 and 2. Require the same output under a permutation of index-weight pairs. Permuting indices alone must change this fixture.

Test raw logits separately. Qwen applies float32 softmax and configurable selected normalization. DeepSeek uses its configured score function, correction only for selection, denominator offset and scaling. The hash path uses a table indexed by token ID. Preserve integer token identity even when embeddings coincide. For unsorted top-k compare index-weight pairs in canonical order. Specify deterministic ties for the reference and do not assume every upstream backend selects the same winners at a tie.

Treat upstream zero-based offsets and .math one-based positions explicitly at the adapter. A vocabulary token ID of zero may be meaningful. Translating an array position must never silently change its semantic ID. Test first and last entries, padding, empty groups, k = 1, k = |E|, k = 0 and k > |E|. Distinguish invalid inputs from an intentionally empty batch.

### D3. Recurrence with explicit state

```text
definition DiscreteSystem(Step, Read)
    S₀ ≔ initial
    Sₜ ≔ Step(Sₜ₋₁, uₜ), t ∈ T
    yₜ ≔ Read(Sₜ, uₜ), t ∈ T
```

Make T a finite ordered domain. Require an initial state. For zero steps return the unchanged initial state and an empty output sequence with known element type. Forbid a self-reference at the same step. Bound expansion and execution separately via MoquiConf. For long streams use a bounded state operation without expanding millions of AST nodes. Distinguish the tensor layout operation named fold in the current language from a recurrence.

Apply the pattern to Qwen’s core after required query/key preparation.

```text
Dₜ ≔ exp(gₜ) Sₜ₋₁
δₜ ≔ βₜ (vₜ − Dₜᵀ kₜ)
Sₜ ≔ Dₜ + kₜ δₜᵀ
yₜ ≔ Sₜᵀ qₜ
```

With S₀ = 0, k = 1 and β = 1/2, step one uses (q,v,g) = (1,4,0). Expect state 2 and output 2. Step two uses (2,5,log(1/2)). Expect decayed state 1, updated state 3 and output 6. Restart between steps. Deliberately reset the second step to zero and require output 5. This control catches missing state transfer.

Repeat with key dimension 2 and value dimension 3. Use zero initial state, prepared q = (2,1), k = (1,0), v = (2,4,6), β = 1/2. Expect state rows (1,2,3) and (0,0,0) and output (2,4,6). Then compare the upstream recurrent and chunk implementations. Include optional L2 normalization, mandatory query scaling, grouped heads, causal convolution and padding. Preserve convolution history separately from the recurrent matrix. Verify gradients through time against a full unroll before offering truncated training.

### D4. Higher-order mixers and hybrid schedules

```text
definition HyperConnection(F, MakeGates)
    (p,q,A) ≔ MakeGates(X)
    M₀ ≔ ColumnNormalize(A, ε)
    Mₜ₊₁ ≔ ColumnNormalize(RowNormalize(Mₜ, ε), ε)
        for t ∈ {0,…,m−2}
    Y ≔ q F(Xᵀ p)ᵀ + M_{m−1}ᵀ X
```

For DeepSeek, test unweighted RMS normalization, learned projection, split sizes, pre sigmoid plus epsilon, post twice sigmoid and row softmax plus epsilon. Apply the first column normalization and exactly m−1 row/column pairs. Test m = 1, 2 and 20. Reject m = 0. Save intermediate matrices. Check transpose with a deliberately nonsymmetric standalone matrix [[1,2],[3,4]] and vector (2,5). Expect (17,24). This test isolates orientation and is independent of the Sinkhorn constraint.

For Qwen, build a second mixer. Verify grouped RMS normalization, low-rank SiLU and sigmoid weights, mean across streams and twice-sigmoid injection. Carry the original residual forward. Test both sites in a decoder. Reuse the contract while keeping the formulas distinct.

```text
Aℓ ≔ cases
    IndexedAttention  if ℓ mod 4 = 0
    GatedDeltaNet     otherwise
uses DecoderBlock(Aℓ, GatedResidual, RoutedBlock) as Bℓ, ℓ ∈ L
Xℓ ≔ Bℓ(Xℓ₋₁), ℓ ∈ L
```

For the ordered list L = (1, 2, 3, 4) of Language §11.10, prove three linear sites followed by one indexed site. Override the schedule explicitly and verify that the resolved graph changes. Compare layer roles, state keys and weight multiplicity. Avoid hard-coding the four-layer test schedule as a compiler rule.

## E. G4 architecture conformance

Revised by CandleReusePlan §5: the three forms are required for the representative patterns listed there; for a family, prove the selected reusable subpatterns and keep the earlier reference coverage, with no mandatory third complete source where it adds no distinct coverage. Where a family gets sources, use a proposed directory such as `test/math/conformance/<family>/` only if it matches the checkout’s discovery rules. Keep proposed fragments outside executable discovery until accepted. Include expanded.math, macro.math, categorical.math, their generated XML records, one input manifest, an upstream config, a mapping from stable mathematical roles to upstream weight keys and expected arrays. Avoid copying large checkpoints into Git. Avoid naming a call to an opaque whole-model provider an expanded source.

| Family | Minimal experiment | Evidence to compare |
|---|---|---|
| TinyBert | Existing fixture, then masked head | Embeddings, masks, residuals, normalization, masked logits |
| TinyGPT2 | Existing fixture with tied embedding | Causal scores, both residuals, logits and shared gradient |
| TinyDeepSeekV4 | Reduced streams, both routers, sliding and compressed sites | Routing pairs, pre/post gates, mixing matrices, compressed selection, sink probabilities, final logits and cache |
| TinyQwen4MoE | Text stack of four heterogeneous layers | Recurrent state, indexed selection, gates, shared and routed contributions, residuals and logits |
| TinyStableDiffusion | Fixed noise, conditioning and two scheduler steps | Predictions, guidance, history, latents and decoded array |
| TinySDXL | Two conditioning paths, pooled and time features | Audit first: the pinned Candle U-Net takes neither pooled features nor time IDs ([CandleModels.md](CandleModels.md)) |

### DeepSeek fixture construction

Use the smallest valid explicit config accepted by the pinned upstream code. Start with two streams and k = 2 from a small expert family. Preserve a shared path and one table-routed and one learned-routed site. Force nontrivial logits and correction bias. Confirm the selected paths by instrumentation. Separate local attention, compressed sparse attention and heavily compressed attention. Force at least two completed groups and one partial group, and a selection budget strictly below the number of eligible groups in at least one query. Compare a full prefix, incremental decode and a chunk boundary inside a group.

Test a future-token perturbation that cannot affect earlier outputs. Check local window boundaries, overlapping groups where used, compression masks, rotation and inverse rotation, shared KV and the learned sink. In an isolated eager case with one key logit zero, sink logit zero and value 8, the output before projections and dropout is 4. A result of 8 reveals removal of the sink before normalization. If a valid small config cannot exercise all paths, split it into named fixtures and report the remaining gaps.

### Qwen fixture construction

Begin with text only and an explicit four-layer schedule. Use small compatible head dimensions and ratio constraints, a sparse expert family and enough tokens to trigger indexing. Prove that the indexer actually discarded a candidate. Compare the recurrent state at each token and the convolution buffer across a split. Include nonuniform gate values, then zero gate logits to recover half the shared branch.

Add an optional PLE fixture on a supported linear layer. Compare n-gram identity, preparation boundaries and learned embedding outputs separately. Verify a disallowed layer assignment. Keep trainable embedding tables in the graph. Defer vision and multimodal assembly to named follow-up cases. Never report full multimodal compatibility from a text-only run.

### Comparison protocol

1. Generate independent numeric fixtures from pinned upstream sources in a separate reference environment. Capture real intermediate tensors using hooks or an instrumented reference. Disable stochasticity or provide identical draws. Record actual precision for operations that promote to float32. Never force truth from shared random seeds across different frameworks.
2. First run the expanded form against upstream, then run macro and categorical forms against both expanded and upstream. Check names via explicit maps, shapes, axis order, dtype, element count, finiteness and values. Compare integer IDs and Boolean masks exactly. Align index-weight pairs before floating comparisons.
3. For each numeric tolerance use an absolute plus relative criterion fixed before measurement. Retain the previous CPU FP64 1e-10 target for the original tiny Transformer fixtures. Use 1e-12 absolute for the scalar checks below unless otherwise stated. Calibrate separate reduced-precision tolerances against independent repeats. Report max error and its coordinate. Never relax a threshold to hide a structural error.
4. For training, check a smooth loss at points away from selection boundaries. Sweep centered differences, verify the winning sets for both perturbations, then compare data gradients, optimizer slots and one update. Exclude discrete index derivatives. Test straight-through approximations only under a separately named contract. Verify restart produces the next uninterrupted update.
5. For performance, count processed token-expert assignments and actual kernel work separately. Require k routed contributions per valid token and one shared contribution in this pattern. Batching may fuse calls. Report active experts, empty experts, peak memory, CPU transfer and timing after warmup. Require bounded growth with sequence length for the isolated state transition. Document memory retained for training.
6. Reload each generated seed into a clean DB, restart without source, resolve the same weights and compare again. Do not require byte-identical XML across different authoring forms. Compare equivalent calculations and preserve distinct provenance. Verify an explicit incompatible substitution is rejected before computation.
7. Run the native acceptance suite with Python and network access absent. Keep tokenizer and Hub resolution in Rust/JS. Keep existing LibTorch comparisons separate. Verify Candle CPU first, then available GPU configurations. An unavailable device is NOT RUN.

## F. Loop, release and report

At every slice run **red → minimal implementation → green → deliberate mutation → restore → regressions → DB restart**. The deliberately broken implementation must fail the intended assertion. Never leave the mutation in the branch. Capture exact commands, commit, test result and artifact locations. Repeat the original G1 catalog cases that touch new definitions. Run the complete component, Rust and worker suites before release.

| Unexpected observation | Action before continuing |
|---|---|
| Two forms produce equal output with different tied weights | Inspect parameter identities and gradients |
| Whole sequence passes and chunked run fails | Bisect the boundary and compare state, masks, position and buffers |
| Router IDs match but output differs | Compare weight association, score correction, normalization and shared gate |
| Reload differs from first run | Diff resolved binding, reference revisions, state and array metadata |
| Optimized backend differs | Reproduce using transparent primitive path, report the first divergent tensor |
| Infrastructure unavailable | Mark BLOCKED or NOT RUN, preserve evidence and continue independent tests |

Submit a capability table with one row per representative pattern or family boundary, authoring form, provider, precision and device. Columns must include parse, binding, persistence, no-source reload, inference, gradient, update, resume, sparse execution, upstream parity, real checkpoint and native offline execution. Distinguish PASS, FAIL, PARTIAL, BLOCKED and NOT RUN. The two new tiny families qualify language mechanisms. Full model weights, generation performance and multimodal coverage require their own evidence.

The final demonstration is a live change by the scientist. Swap the router without editing Rust, switch a residual wrapper to a compatible provider, change a recurrence and rerun. Show the resulting design and resolved run records. Reject an incompatible substitution. The agent must identify every example that still needs a developer to implement an architecture-specific primitive.

## Appendix · Independent arithmetic checks

Save the following single block as checks.mjs and run `node checks.mjs`. It uses only the Node standard library as a development check. Production MR Moqui has no Node dependency from this exercise. IDs are converted to one-based positions at the output boundary. These examples verify arithmetic expectations only. They do not execute the .math parser, Candle, the database or Hugging Face.

```js
import assert from "node:assert/strict";
const near = (x, y) => assert.ok(Number.isFinite(x) && Math.abs(x-y) < 1e-12, [x,y].join(" vs "));
const top = a => a.map((_,i)=>i).sort((i,j)=>a[j]-a[i] || i-j).slice(0,2);
const sum = a => a.reduce((x,y)=>x+y,0);
function route(score, bias, scale, sharedGate, eps = 0, fixed = null) {
  const idx = fixed ?? top(score.map((v,i)=>v+bias[i]));
  const den = sum(idx.map(i=>score[i]))+eps;
  const w = idx.map(i=>scale*score[i]/den);
  const y = sum(idx.map((i,j)=>[2,4,8][i]*w[j])) + sharedGate*6;
  return {ids:idx.map(i=>i+1), w, y};
}
const p = [0.6,0.3,0.1];
const q = route(p,[0,0,0],1,0.5);
assert.deepEqual(q.ids,[1,2]);
near(q.w[0],2/3); near(q.w[1],1/3); near(q.y,17/3);
const d = route(p,[0,0,0.4],2,1,1e-20);
assert.deepEqual(d.ids,[1,3]);
near(d.w[0],12/7); near(d.w[1],2/7); near(d.y,82/7);
const h = route(p,[0,0,0],2,1,1e-20,[1,2]);
near(h.y,16);
function step(s, q, k, v, beta, g) {
  const decayed = Math.exp(g)*s;
  const next = decayed + k*beta*(v-k*decayed);
  return [next,q*next];
}
const a = step(0,1,1,4,0.5,0);
const b = step(a[0],2,1,5,0.5,Math.log(0.5));
near(a[0],2); near(a[1],2); near(b[0],3); near(b[1],6);
const mat = [[1,2],[3,4]];
const x = [2,5];
const mixed = x.map((_,j)=>sum(x.map((v,i)=>mat[i][j]*v)));
assert.deepEqual(mixed,[17,24]);
const loss = w => (w*2 + w*3)**2 / 2;
const grad = (loss(1+1e-5)-loss(1-1e-5))/2e-5;
assert.ok(Math.abs(grad-25)<1e-8);
console.log(JSON.stringify({q,d,h,a,b,mixed,grad}));
```
