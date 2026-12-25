# Moqui Math · From formulas to reusable neural architectures

**Moqui Math project guide · Design and verification scope**

A scientist wants to test a different attention block, train it on selected examples, and compare the result with a published checkpoint. The scientist should be able to do that by changing a mathematical definition and selecting prepared inputs. The developer prepares the data, integrates the engines and makes the experiment repeatable. A reviewer can inspect the resulting model in Moqui after the original author has left.

The long-term goal is to replace Python as the working language for these experiments and progressively express the reusable architecture and pipeline logic of Transformers and Diffusers in `.math`. The initial checkpoint track covers four variants. Two additional reduced architectures, DeepSeek V4 and Qwen4 MoE, test higher-order composition and state. For the new material start at section 9. Full upstream API compatibility, all architectures and all training environments remain outside this first milestone.

## 1. What works today and what this guide proposes

Read this alongside [Language.md](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/docs/Language.md), [MathEntities.xml](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/entity/MathEntities.xml) and the [Transformer fixture tests](https://github.com/moqui-industrial/moqui-math/blob/bd76e5e290c93c43099ef937772ea83698c04b44/crates/math-engines/tests/transformers.rs).

| Capability | How to read the examples |
|---|---|
| Local definitions, `uses`, named occurrences and binding | Existing language. The appendix contains two complete small source texts with external numeric inputs. |
| Model definitions, instances, content, classification, transformations and categorical records | Existing vocabulary. A record by itself offers no guarantee that a provider can execute it. |
| Resolving a missing component from persisted records | Implemented (Language §11.11, commit 90a727c): a `uses` of a definition not in the text is read from the database, with lifecycle and digest checks. |
| Native Candle models (`candle-transformers`) | Inventoried, not yet linked ([CandleModels.md](CandleModels.md)). A native encoder or U-Net is a realization of a block; it is not formula coverage, and the scientist edits only what stays in `.math` ([CandleReusePlan.md](CandleReusePlan.md)). |
| End-to-end typed mathematical composition over registered models | Target design. Equations in this guide specify semantics. They are not parser examples. |
| Full checkpoint import, integrated training and diffusion parity | Acceptance targets. Require separate evidence for each variant, provider and precision. |
| Companion XML | Optional example metadata for discovery. No network access or weights are necessary to load it. |

## 2. Boundaries that keep the language mathematical

| Owner | Owns | Hands to the next layer |
|---|---|---|
| Curator | Source selection, approved revisions, usage conditions, category membership | Reviewed references and allowed uses |
| MR Moqui developer | Rust adapters, JS services, credentials, file transfer, decoding, tokenization, data quality and batching | Named numeric objects with explicit contracts and lineage |
| Scientist | Architecture, axes, trainable quantities, objective, composition, experiment and evaluation | Declarative model and input bindings |
| Compiler and provider | Typed plan, differentiation, device placement, numerical kernels, execution diagnostics | Values, state, metrics and execution evidence |
| Reviewer | Version history, reproducibility, comparison and release | Decision tied to an exact set of artifacts |

A developer may use [Tokenizers](https://github.com/huggingface/tokenizers) directly from Rust and expose a preparation service to JS. The scientist receives token IDs, positions, masks and targets. Referring to a vocabulary size or to a tensor of token IDs is ordinary mathematics. No tokenizer constructor, repository URL, download command, credentials, Python callback or service invocation belongs in a formula.

A learned embedding is part of the mathematical graph. Subword segmentation belongs to preparation. Moving a trainable embedding or text encoder into an invisible preprocessing service would silently cut the gradient. A frozen encoder output can be cached if the experiment explicitly fixes it and records the producing revision.

```mermaid
flowchart TD
  Cards["Model and dataset cards"] --> Review["Review and pin artifacts"]
  Review --> Weights["Validated parameter bindings"]
  Review --> Prep["Rust and JS preparation"]
  Prep --> Batch["Typed numeric batch"]
  Source["Scientist writes .math"] --> Plan["Resolved mathematical plan"]
  Weights --> Plan
  Batch --> Run["Run one experiment"]
  Plan --> Run
  Run --> Evidence["Outputs, state and provenance"]
  Evidence --> Reuse["Publish a reusable operator"]
  Reuse --> Plan
```

The last arrow represents a subsequent design decision. It never schedules an automatic recursive run.

## 3. Discover four starting points

Load [MathHuggingFaceExampleData.xml](#example-seed) only in an example profile after the normal model and category seeds. The sample uses existing entities and adds two purpose values under `MathModelDefContentPurpose`. Stable example IDs make repeat imports testable. Keep these records separate from production definitions and the baseline pattern counts.

| Draft reference | Upstream model | Candidate training input | First experiment |
|---|---|---|---|
| ExHfBert | [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased) | [WikiText](https://huggingface.co/datasets/Salesforce/wikitext), wikitext-2-raw-v1 | Mask selected tokens and score the original IDs |
| ExHfGpt2 | [GPT-2](https://huggingface.co/openai-community/gpt2) | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | Predict the next token in short sequences |
| ExHfSd15 | [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | [Flickr8k](https://huggingface.co/datasets/jxie/flickr8k) | Train a small denoising block with image and caption pairs |
| ExHfSdxl | [SDXL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | [Flickr8k](https://huggingface.co/datasets/jxie/flickr8k) | Compare dual conditioning on the same held-out pairs |

The datasets are candidates for new experiments. These pairings make no claim about original pretraining corpora or permission for a particular use. Check terms, access, splits and actual files before ingestion. Use synthetic fixtures when access is unavailable and label the result accordingly.

Each draft has two `MathModelDefContent` rows of type `MmCntDocs`. The model page uses `MmCnpHubCard`. The dataset page uses `MmCnpTrainSource`. The latter marks a possible source, never evidence that a run consumed any particular sample. Two models may refer to the same dataset. Their prepared batches can differ.

A model page changes over time. Do not write a repository revision into `contentHash`. That field identifies actual bytes. Once authorized, resolve each repository to an immutable commit and record relative paths, lengths and file digests. Store the resulting manifest separately from the discovery links. Keep the weights in appropriate storage and make their identity queryable. Store a selected artifact reference for opaque execution. Choosing the first content row of a definition would now select documentation in this example.

## 4. Prepare a numerical interface

The same model should accept a synthetic batch, a customer dataset or a prepared public dataset when the contracts agree. A shape match alone is insufficient. Two vocabularies of equal cardinality can assign entirely different meanings to index 42.

| Object | Suggested representation | Required meaning |
|---|---|---|
| Sequence length or a fixed scalar | ParameterDef and Parameter | Domain, unit where relevant, bound or value |
| Token or position IDs | Integer matrix indexed by batch and token | Vocabulary identity, index origin and valid range |
| Attention mask | Matrix or tensor | Shape, broadcasting, polarity, additive or binary convention |
| Embedding table | Matrix indexed by vocabulary and feature | Parameter identity, layout and trainability |
| Hidden states | Tensor indexed by batch, token and feature | Ordered axes and dtype |
| Image batch | Tensor indexed by batch, channel, height and width | Color space, crop policy and normalization |
| Diffusion timesteps | Integer vector indexed by batch | Training schedule and valid range |
| Sample weights and loss mask | Vector or matrix | Reduction denominator and missing-value policy |

These are interface contracts. Confirm lossless integer handling in the selected engine and storage path. Report an unsupported combination before execution. Large arrays may use external content and manifests. The run must retain a stable reference to the exact array and its interpretation. Avoid materializing one database row per token when a checked array is available.

### One batch worked by hand

Use a synthetic vocabulary of at least ten entries with padding ID 0. For a GPT training sequence `[4, 7, 9, 0]`, one valid convention prepares inputs `[4, 7, 9]`, labels `[7, 9, 0]` and loss mask `[1, 1, 0]`. The denominator is two. Apply the shift once. A causal mask prevents a prediction from reading later input positions. The loss mask decides which predictions count. They solve different problems.

For masked BERT, keep the same number of positions. Replace index 1 by the configured mask ID, preserve the original target 7 and score only index 1. Keep special tokens and padding out of the selected positions. Persist the sampled indices or the exact reproducible sampling policy. A batch with zero valid targets must trigger a declared skip or error.

For Flickr8k, keep all captions of one image in the same split. A deterministic first fixture chooses `caption_0`. Store the chosen caption key, resize and crop parameters, image normalization, both tokenizer identities for SDXL, and which encoders remain trainable. Never derive test examples from a randomly reshuffled training stream.

## 5. Build the same computation at two scales

### Expand definitions inside a single model

This excerpt from TinyBert uses two occurrences of the same normalization definition.

```text
  uses Heads as a1
  uses Feed as f1
  uses Norm as n1, m1
  a1: X = init.Y, M = M, H = H
  r1 ≔ init.Y + a1.Y
  n1: X = r1, e = 1e-12
  f1: X = n1.Y, mode = 0
  s1 ≔ n1.Y + f1.Y
  m1: X = s1, e = 1e-12
```

The compiler expands occurrences into one computational context. The two normalization sites can have different gains and biases. Sharing the definition permits reuse of a formula. Binding the same parameter identity permits weight tying. Two independent arrays with equal initial values remain independent parameters.

### Compose published operations by type

At a higher scale, let H be a hidden-state space and M a mask space. Let attention A map H × M to H, feed-forward F map H to H and the two normalizations N and N′ map H to H. For fixed mask m the BERT block is

$$
u=N(x+A(x,m)),\qquad y=N'(u+F(u)).
$$

A GPT-2 block places normalization before the corresponding sublayer.

$$
u=x+A(N(x),m),\qquad y=u+F(N'(u)).
$$

The residual path must preserve the original input. In a categorical plan it requires an explicit duplication or fan-out, a branch and an addition. A serial list of four operators loses this information. For variable masks, carry the mask through the product or bind it explicitly. Declare which products and copying operations the chosen category supports.

Use `CategoryObject` for the contracts and `Morphism` for arrows. A mathematical arrow can refer to a `Transformation`. A service arrow belongs to service orchestration. A mathematical pattern can expose an abstract role before a concrete implementation exists. Execution requires one resolved realization for each role. A functor interprets a pattern when it preserves identities, composition and stated equations. A natural transformation needs compatible components and commuting squares. Replacing weights alone proves neither property.

A single model can remain a one-off experiment. Publish a reusable operator only after defining the interface, revision, state, weights and derivative policy. For a parametric operation f with parameters P and inputs X, the map is P × X → Y. Loading weights selects p and gives x ↦ f(p,x). Training updates p and optimizer state. Instantiation can happen before either step.

### Decide where the gradient crosses

Compile differentiable compositions to one shared plan when possible. A plan that calls independently persisted instances can instead exchange materialized outputs and record child runs. Treat each such boundary as a gradient stop unless an explicit derivative contract connects the two sides. Reject a request for end-to-end training if a required derivative is unavailable.

## 6. Diffusion introduces explicit state

For a fixed finite schedule, let the state include latent z, step index, solver history and any required noise. Conditioning c is supplied explicitly. One step evaluates a denoiser and applies the scheduler. With classifier-free guidance the usual prediction combination is

$$
p=p_{u}+w(p_{c}-p_{u}).
$$

Both branches use the same denoiser weights. The scheduler consumes the combined prediction in its configured convention. Check initial noise scaling, model-input scaling and prediction type. Preserve multistep history when the solver requires it.

The macro version expands two explicit steps first. The categorical version composes two state transitions with compatible interfaces. Compare every latent before decoding. A finite repeated step may later be handled by a bounded provider using the same contract. No unbounded procedural loop is required in the language.

For SD 1.5, validate conditioning, U-Net and VAE decoding separately. For SDXL base, preserve both text paths, selected hidden layers, pooled conditioning and size/crop time IDs. Reuse the schedule contract where compatible. A training example samples a timestep and a noise target according to the selected objective. It need not differentiate through a complete image generation trajectory.

## 7. Runtime responsibilities and portability

Use [Candle](https://github.com/huggingface/candle) as the first Rust backend. Keep the existing alternative backend for comparison. [Accelerate](https://huggingface.co/docs/accelerate/en/index) targets the Python training ecosystem. A native single-device pipeline can omit that dependency. Placement, precision, memory limits, optimizer state, checkpoint resume and later distributed synchronization still require explicit owners and tests.

Use [SafeTensors](https://github.com/huggingface/safetensors) for supported weight files and an approved Hub client or pre-staged mirror for access. Use Rust readers for supported dataset formats such as Parquet. The Hub, a file format, a tokenizer and a mathematical architecture solve separate problems. A prepared offline run should require none of the network services.

An independent upstream reference environment may generate small expected arrays. Record the exact upstream revisions and preserve those arrays with provenance. The Moqui run must succeed with Python absent, network disabled and only the approved local inputs available. An opaque call to a full external pipeline can serve as a comparator. It cannot establish that its architecture has been ported.

## 8. What a reviewer should be able to ask

- Which definition, child occurrences, operator implementations and weight revisions produced this output?
- Which dataset split, rows, preprocessing version and stochastic choices formed this batch?
- Did two blocks share a parameter or only its initial value?
- Which operations ran on CPU when a GPU was requested?
- Can the experiment resume from the same optimizer state and reproduce the next update?

Use the design composition to answer what was intended. Use the resolved execution evidence to answer what actually ran. A single mutable link cannot answer both questions.

## 9. Write one calculation three ways

**Proposed language extensions.** All source fragments in sections 9–13 are design examples. The formulas specify the intended behavior. The compiler team must define and test the grammar before promoting any fragment to a runnable example. The two sources in the appendix use the earlier local composition syntax.

Start with a scientist who has trained an operator F and wants to wrap it in a residual connection. For an input in a vector space X, the result is x + F(x). If F maps X to a different space, the addition requires an explicit projection. Equal tensor shapes alone cannot authorize adding temperature and pressure.

| Form | What the author chooses | What the compiler knows |
|---|---|---|
| Expanded formula | The actual operations inside F | Individual expressions and their dependencies |
| Parametric macro | An implementation of F and its parameter bindings | A typed occurrence that can expand into a larger graph |
| Categorical composition | A role with a source and target, then a realization | A diagram that can be checked, queried, specialized and possibly expanded |

For a linear F with weight W, the three descriptions can be as short as the following fragments.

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

Interpret f as the same linear map, duplicate as x ↦ (x,x) and add as vector addition. With x = (1,2) and W = diag(2,3) all three yield (3,8). A person writing the macro need never mention a category. A person examining the catalog can still ask which models fill the f role.

This equivalence requires compatible operations, types, weights and state. A generic category need not support duplication, addition or multiplication by real numbers. Specify a category of appropriate spaces and maps or supply those arrows explicitly. If a realization hides a random or stateful operator, the plan must define how often it runs and whether occurrences share state.

### What higher order means here

A macro can take a registered operator as a formal argument. During expansion, the compiler resolves that argument and substitutes its formulas or a typed provider call. The formal role refers to a mathematical interface. The realization might be a primitive Transformation, a reusable MathModelDef or a specific MathModel with fixed weights. All three require an unambiguous binding.

The distinction between two occurrences of the same template and two uses of the same trained instance matters. In a Siamese model, change the left weight and the right output should change only when the weights are intentionally tied. A third option shares weights and maintains different recurrent states for the two inputs.

### What is decided when?

| Decision | Earliest appropriate stage |
|---|---|
| Four layers and the identity of their attention implementations | Specialization of a fixed architecture |
| Parameter shapes and shared identities | Binding and instantiation |
| Which experts receive this token | Evaluation of the router |
| Which state is passed to the next token | Execution of the recurrence |
| Which backend kernel computes the update | Provider planning under the run policy |

The macro can generate a plan containing a selection. The selected indices are computed later. The same applies to a categorical diagram. With a catalog of 512 experts and ten winners, the intended work per token is ten routed expert evaluations plus the shared path. Evaluating 512 experts and multiplying 502 results by zero is useful as a small reference on finite, well-defined inputs. It defeats the purpose of sparse execution.

## 10. A common pattern for DeepSeek V4 and Qwen4 MoE

Read the upstream [DeepSeek V4 routers and block](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py#L873-L939) and [Qwen4 MoE routers and block](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L700-L739). The architecture-specific choices are small enough to isolate.

Let E be a finite index set. For a single token x, a router returns an ordered list I of k distinct expert indices and a matching list w of k coefficients. Let f be the expert family, g the shared expert and a a scalar gate. Write

$$
y=a(x)g(x)+\sum_{j=1}^{k}w_j f_{I_j}(x).
$$

The j-th coefficient belongs to the j-th selected index. A plain set of experts would lose that correspondence. Inputs may also carry a token ID for table-based selection.

```text
definition RoutedBlock(Expert, Shared, Router, Gate)
    uses Expert as f_e, e ∈ E          % E an ordered set fixed in the definition (§11.10)
    (I,w) ≔ Router(x, tokenId)
    y ≔ Gate(x) Shared(x) + ∑ⱼ₌₁ᵏ wⱼ f_{Iⱼ}(x)
```

The same pattern can be expressed by arrows. Let U contain x and any required token identity. Let Routing contain indices and coefficients. Let Y admit weighted sums.

```text
category RoutedPattern
    route : U → Routing
    payload : U → X
    dispatch : X × Routing → Y
    sharedPath : U → Y
    add : Y × Y → Y
    selected ≔ dispatch ∘ ⟨payload, route⟩
    result ≔ add ∘ ⟨sharedPath, selected⟩
```

The pairing evaluates both branches on the same input. Bind dispatch to the declared family, preserving each member’s identity. The categorical form must make the selected family inspectable. A single opaque full-model operator would hide the very decision the diagram is meant to explain.

| Choice | DeepSeek V4 | Qwen4 MoE |
|---|---|---|
| Scores in the reviewed default | Square root of softplus logits | Softmax in float32 |
| Selection | Top k after adding a correction, or token-to-expert lookup | Top k probabilities |
| Weights | Original selected scores normalized with a small denominator offset and scaled | Selected probabilities, optionally renormalized |
| Shared contribution | Full shared branch | Shared branch multiplied by a learned sigmoid gate |
| Token identity | Required by the table router | Unneeded by the ordinary softmax router |

For example, use scores (0.6, 0.3, 0.1), expert outputs (2, 4, 8), a shared output of 6 and k = 2. Qwen with normalization and a half-open gate gives 17/3. DeepSeek with correction (0, 0, 0.4) selects experts 1 and 3. With scale 2, the output is approximately 82/7. This example starts **after** the score function to isolate the policy difference. A full test must also compare the logits and score functions.

### Training through a hard choice

The selected values can carry gradients. The integer indices represent discrete choices. Away from selection boundaries, check derivatives while the selected indices remain fixed. At ties, compare the documented selection policy. A central difference that changes the chosen experts cannot certify a derivative across the switch. An unselected expert may still change due to optimizer state or weight decay. Inspect the data gradient separately.

## 11. DeepSeek V4 as a higher-order pattern

In [HyperConnection](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py#L746-L790), keep n streams of d features in a matrix X for one token. Normalize the flattened input and project it into two vectors and one square matrix. After the learned scales and offsets, the pre vector p uses sigmoid plus epsilon, the post vector q uses twice sigmoid and the mixing matrix starts with row softmax plus epsilon.

Let R divide each row by its sum plus epsilon and K do the same for columns. For m ≥ 1 iterations the reviewed convention is

$$
M_0=K(A),\qquad M_{t+1}=K(R(M_t)),\quad 0\leq t<m-1.
$$

With m = 20 this means one initial column pass and nineteen pairs. For a feature operator F, including any required sublayer normalization, compute

$$
z=X^T p,\qquad Y=q F(z)^T+M_{m-1}^T X.
$$

The matrix acts with a transpose. The factors p and q have different purposes. A generic Sinkhorn implementation can differ by one pass or by the placement of epsilon. Finite iterations do not promise exactly unit row and column sums.

```text
definition HyperConnection(F, MakeGates)
    (p,q,A) ≔ MakeGates(X)
    M₀ ≔ ColumnNormalize(A, ε)
    Mₜ₊₁ ≔ ColumnNormalize(RowNormalize(Mₜ, ε), ε)
        for t ∈ {0,…,m−2}
    z ≔ Xᵀ p
    Y ≔ q F(z)ᵀ + M_{m−1}ᵀ X
```

Here “for” is a finite index qualifier in a proposal. A recurrence label 0 denotes the initial state. It does not change the existing one-based tensor indexing convention. Bind F to attention at one site and a routed feed-forward block at the next. With caching, thread state explicitly alongside the numerical output.

For compressed attention, keep local positions separate from completed compressed groups. An incomplete future group cannot become visible because the full sequence is present in memory. In the reviewed eager implementation, a learned sink participates in softmax normalization and its probability is then discarded. Dropping the sink before softmax changes every remaining coefficient.

## 12. Qwen4 as a system with finite state

The [recurrent delta rule](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L380-L444) is useful well beyond language models. For one head, use column vectors q and k of length dₖ, a column v of length dᵥ and a state S of shape dₖ × dᵥ. Assume q and k have already received the appropriate normalization and q scaling.

$$
\bar S_t=e^{g_t}S_{t-1},\qquad
\delta_t=\beta_t(v_t-\bar S_t^T k_t),
$$
$$
S_t=\bar S_t+k_t\delta_t^T,\qquad y_t=S_t^Tq_t.
$$

The read uses the updated state. With scalar initial state zero, k = 1 and β = 1/2, first use q = 1, v = 4 and g = 0. The state and output both become 2. Next use q = 2, v = 5 and g = log(1/2). The state decays to 1, updates to 3 and produces 6.

```text
definition DiscreteSystem(Step, Read)
    let T = {1,…,N}
    S₀ ≔ initial
    Sₜ ≔ Step(Sₜ₋₁, uₜ), t ∈ T
    yₜ ≔ Read(Sₜ, uₜ), t ∈ T
```

A categorical version uses a transition S × U → S × Y. Compose through the state output while collecting the Y outputs in token order. A streaming provider can process the same sequence in chunks. It must preserve the state passed across the boundary, including convolution history in the full block. Keeping the last state per model globally would mix unrelated users’ sequences.

### Hybrid decoder

The [configuration](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py#L191-L209) builds a default schedule with three linear layers followed by one indexed layer. An explicit configuration takes priority. The architecture choice is static for that definition. Routing inside each layer remains dynamic.

```text
definition HybridStack
    let L = (1, 2, 3, 4)
    Aℓ ≔ cases
        IndexedAttention  if ℓ mod 4 = 0
        GatedDeltaNet     otherwise
    uses DecoderBlock(Aℓ, GatedResidual, RoutedBlock) as B_ℓ, ℓ ∈ L
    B_1: X = X₀
    B_ℓ: X = B_{ℓ−1}.Y, ℓ ∈ L ∖ {1}
```

*Illustrative.* The ordered list `(1, 2, 3, 4)` and the chained bindings are the indexed occurrences of Language §11.10, which are implemented. Choosing the attention per layer (`Aℓ ≔ cases`) and passing operations as arguments (`DecoderBlock(…)`) are §11.13, still a proposal.

This reduced skeleton leaves out caches and optional per-layer embeddings. In the [actual decoder](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1511-L1592), Qwen uses a gated input mixture and learned residual injection. Copying DeepSeek’s Sinkhorn mixer here would implement a different model. Test optional n-gram features on eligible layers separately. The text-only experiment makes no claim about the vision encoder or multimodal generation.

## 13. When the port is convincing

A scientist should be able to change a gate, substitute a router or replace the transition equation while keeping the scientific input contract. A developer should be able to replace a slow reference operation with an optimized kernel without changing those formulas. A reviewer should be able to determine which experts and weights the experiment selected.

The additional [implementation plan](HigherOrderPlan.md) specifies tests for all three authoring forms. Start with small, inspectable numbers, then compare against fixed upstream fixtures. Keep separate evidence for results, derivatives, persistence, sparse execution and checkpoint compatibility. A small successful instance is evidence for the language feature it exercises.

## Appendix · Two small mathematical sources

Compile each example separately. Supply the numeric fixtures and the qualified weight mapping from the linked Rust tests. The examples demonstrate architectural composition on small shapes. Their inputs and dimensions differ from the public checkpoints.

<details>
<summary>TinyBert.math · four blocks and a root</summary>

```text
definition Tokens : DeepLearningModel
  let B, T, D, N, P be sets
  let ids, pos ∈ ℤ^{B×T}
  let E ∈ ℝ^{N×D}
  let W ∈ ℝ^{P×D}
  Y ≔ E[ids] + W[pos]

definition Norm : DeepLearningModel
  let B, T, D be sets
  let X ∈ ℝ^{B×T×D}
  let g, b ∈ ℝ^D
  let e ∈ ℝ
  Y ≔ LN(X; γ = g, β = b, eps = e)

definition Heads : DeepLearningModel
  let B, T, D be sets
  let H ∈ ℝ
  let X ∈ ℝ^{B×T×D}
  let M ∈ ℝ^{T×T}
  let Wq, Wk, Wv, Wo ∈ ℝ^{D×D}
  let bq, bk, bv, bo ∈ ℝ^D
  Y ≔ MHA(X; W_q = Wq, b_q = bq, W_k = Wk, b_k = bk, W_v = Wv, b_v = bv, W_o = Wo, b_o = bo, mask = M, heads = H)

definition Feed : DeepLearningModel
  let B, T, D, F be sets
  let X ∈ ℝ^{B×T×D}
  let U ∈ ℝ^{D×F}
  let c ∈ ℝ^F
  let V ∈ ℝ^{F×D}
  let d ∈ ℝ^D
  let mode ∈ ℝ
  Y ≔ GELU(X U + c; approximate = mode) V + d

definition TinyBert : DeepLearningModel, Inference
  let B = 1, T = 4, D = 8, H = 2, F = 16, N = 13, P = 8, S = 2
  let ids, pos ∈ ℤ^{B×T}
  let E ∈ ℝ^{N×D}
  let W ∈ ℝ^{P×D}
  let M ∈ ℝ^{T×T}
  uses Tokens as tok
  tok: ids = ids, pos = pos, E = E, W = W
  let seg ∈ ℤ^{B×T}
  let J ∈ ℝ^{S×D}
  emb ≔ tok.Y + J[seg]
  uses Norm as init
  init: X = emb, e = 1e-12
  uses Heads as a1
  uses Feed as f1
  uses Norm as n1, m1
  a1: X = init.Y, M = M, H = H
  r1 ≔ init.Y + a1.Y
  n1: X = r1, e = 1e-12
  f1: X = n1.Y, mode = 0
  s1 ≔ n1.Y + f1.Y
  m1: X = s1, e = 1e-12
  uses Heads as a2
  uses Feed as f2
  uses Norm as n2, m2
  a2: X = m1.Y, M = M, H = H
  r2 ≔ m1.Y + a2.Y
  n2: X = r2, e = 1e-12
  f2: X = n2.Y, mode = 0
  s2 ≔ n2.Y + f2.Y
  m2: X = s2, e = 1e-12
model tinybert ≔ TinyBert solved by Direct
```

</details>

<details>
<summary>TinyGpt.math · four blocks and a root</summary>

```text
definition Tokens : DeepLearningModel
  let B, T, D, N, P be sets
  let ids, pos ∈ ℤ^{B×T}
  let E ∈ ℝ^{N×D}
  let W ∈ ℝ^{P×D}
  Y ≔ E[ids] + W[pos]

definition Norm : DeepLearningModel
  let B, T, D be sets
  let X ∈ ℝ^{B×T×D}
  let g, b ∈ ℝ^D
  let e ∈ ℝ
  Y ≔ LN(X; γ = g, β = b, eps = e)

definition Heads : DeepLearningModel
  let B, T, D be sets
  let H ∈ ℝ
  let X ∈ ℝ^{B×T×D}
  let M ∈ ℝ^{T×T}
  let Wq, Wk, Wv, Wo ∈ ℝ^{D×D}
  let bq, bk, bv, bo ∈ ℝ^D
  Y ≔ MHA(X; W_q = Wq, b_q = bq, W_k = Wk, b_k = bk, W_v = Wv, b_v = bv, W_o = Wo, b_o = bo, mask = M, heads = H)

definition Feed : DeepLearningModel
  let B, T, D, F be sets
  let X ∈ ℝ^{B×T×D}
  let U ∈ ℝ^{D×F}
  let c ∈ ℝ^F
  let V ∈ ℝ^{F×D}
  let d ∈ ℝ^D
  let mode ∈ ℝ
  Y ≔ GELU(X U + c; approximate = mode) V + d

definition TinyGpt : DeepLearningModel, Inference
  let B = 1, T = 4, D = 8, H = 2, F = 16, N = 13, P = 8, S = 2
  let ids, pos ∈ ℤ^{B×T}
  let E ∈ ℝ^{N×D}
  let W ∈ ℝ^{P×D}
  let M ∈ ℝ^{T×T}
  uses Tokens as tok
  tok: ids = ids, pos = pos, E = E, W = W
  uses Heads as a1
  uses Feed as f1
  uses Norm as n1, m1
  n1: X = tok.Y, e = 1e-5
  a1: X = n1.Y, M = M, H = H
  r1 ≔ tok.Y + a1.Y
  m1: X = r1, e = 1e-5
  f1: X = m1.Y, mode = 1
  s1 ≔ r1 + f1.Y
  uses Heads as a2
  uses Feed as f2
  uses Norm as n2, m2
  n2: X = s1, e = 1e-5
  a2: X = n2.Y, M = M, H = H
  r2 ≔ s1 + a2.Y
  m2: X = r2, e = 1e-5
  f2: X = m2.Y, mode = 1
  s2 ≔ r2 + f2.Y
  uses Norm as last
  last: X = s2, e = 1e-5
  logits ≔ last.Y Eᵀ
model tinygpt ≔ TinyGpt solved by Direct
```

</details>


## Example seed

Save this optional example as `MathHuggingFaceExampleData.xml`. These four references remain separate from the two reduced architecture tests.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!-- Optional example. Load after MathModelDefCategoryData.xml in an isolated profile.
     Public discovery links only. No weights, executable definitions or claims of training provenance. -->
<entity-facade-xml type="seed">
    <moqui.basic.Enumeration enumId="MmCnpHubCard" enumTypeId="MathModelDefContentPurpose" description="External model card"/>
    <moqui.basic.Enumeration enumId="MmCnpTrainSource" enumTypeId="MathModelDefContentPurpose" description="Candidate training dataset card"/>

    <moqui.math.MathModelDef mathModelDefId="ExHfBert" modelName="BERT base uncased (reference)" modelTypeEnumId="MmtDlModel" versionNumber="1" releaseStatusId="MathModelDraft" description="Discovery only. No executable implementation or checkpoint attached."/>
    <moqui.math.MathModelDefContent mathModelDefContentId="ExHfBertCard" mathModelDefId="ExHfBert" contentTypeEnumId="MmCntDocs" purposeEnumId="MmCnpHubCard" contentLocation="https://huggingface.co/google-bert/bert-base-uncased" description="Upstream model card for BERT base uncased."/>
    <moqui.math.MathModelDefContent mathModelDefContentId="ExHfBertTrain" mathModelDefId="ExHfBert" contentTypeEnumId="MmCntDocs" purposeEnumId="MmCnpTrainSource" contentLocation="https://huggingface.co/datasets/Salesforce/wikitext" description="Candidate only. WikiText, wikitext-2-raw-v1, train. Masked language modeling. Review rights and pin files before use."/>
    <moqui.math.MathModelDefCategoryMember mathModelDefCategoryMemberId="ExHfBertCat1" mathModelDefCategoryId="MdcTransformer" mathModelDefId="ExHfBert" fromDate="2000-01-01 00:00:00.000"/>
    <moqui.math.MathModelDefCategoryMember mathModelDefCategoryMemberId="ExHfBertCat2" mathModelDefCategoryId="MdcNaturalLanguage" mathModelDefId="ExHfBert" fromDate="2000-01-01 00:00:00.000"/>

    <moqui.math.MathModelDef mathModelDefId="ExHfGpt2" modelName="GPT-2 (reference)" modelTypeEnumId="MmtDlModel" versionNumber="1" releaseStatusId="MathModelDraft" description="Discovery only. No executable implementation or checkpoint attached."/>
    <moqui.math.MathModelDefContent mathModelDefContentId="ExHfGpt2Card" mathModelDefId="ExHfGpt2" contentTypeEnumId="MmCntDocs" purposeEnumId="MmCnpHubCard" contentLocation="https://huggingface.co/openai-community/gpt2" description="Upstream model card for GPT-2."/>
    <moqui.math.MathModelDefContent mathModelDefContentId="ExHfGpt2Train" mathModelDefId="ExHfGpt2" contentTypeEnumId="MmCntDocs" purposeEnumId="MmCnpTrainSource" contentLocation="https://huggingface.co/datasets/roneneldan/TinyStories" description="Candidate only. TinyStories, train. Next-token prediction. Review rights and pin files before use."/>
    <moqui.math.MathModelDefCategoryMember mathModelDefCategoryMemberId="ExHfGpt2Cat1" mathModelDefCategoryId="MdcTransformer" mathModelDefId="ExHfGpt2" fromDate="2000-01-01 00:00:00.000"/>
    <moqui.math.MathModelDefCategoryMember mathModelDefCategoryMemberId="ExHfGpt2Cat2" mathModelDefCategoryId="MdcNaturalLanguage" mathModelDefId="ExHfGpt2" fromDate="2000-01-01 00:00:00.000"/>
    <moqui.math.MathModelDefCategoryMember mathModelDefCategoryMemberId="ExHfGpt2Cat3" mathModelDefCategoryId="MdcGenerateText" mathModelDefId="ExHfGpt2" fromDate="2000-01-01 00:00:00.000"/>

    <moqui.math.MathModelDef mathModelDefId="ExHfSd15" modelName="Stable Diffusion 1.5 (reference)" modelTypeEnumId="MmtDlModel" versionNumber="1" releaseStatusId="MathModelDraft" description="Discovery only. No executable implementation or checkpoint attached."/>
    <moqui.math.MathModelDefContent mathModelDefContentId="ExHfSd15Card" mathModelDefId="ExHfSd15" contentTypeEnumId="MmCntDocs" purposeEnumId="MmCnpHubCard" contentLocation="https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5" description="Upstream model card for Stable Diffusion 1.5."/>
    <moqui.math.MathModelDefContent mathModelDefContentId="ExHfSd15Train" mathModelDefId="ExHfSd15" contentTypeEnumId="MmCntDocs" purposeEnumId="MmCnpTrainSource" contentLocation="https://huggingface.co/datasets/jxie/flickr8k" description="Candidate only. Flickr8k, train. Image and caption pairs for a denoising experiment. Review rights and pin files before use."/>
    <moqui.math.MathModelDefCategoryMember mathModelDefCategoryMemberId="ExHfSd15Cat1" mathModelDefCategoryId="MdcNeural" mathModelDefId="ExHfSd15" fromDate="2000-01-01 00:00:00.000"/>
    <moqui.math.MathModelDefCategoryMember mathModelDefCategoryMemberId="ExHfSd15Cat2" mathModelDefCategoryId="MdcVision" mathModelDefId="ExHfSd15" fromDate="2000-01-01 00:00:00.000"/>

    <moqui.math.MathModelDef mathModelDefId="ExHfSdxl" modelName="SDXL base 1.0 (reference)" modelTypeEnumId="MmtDlModel" versionNumber="1" releaseStatusId="MathModelDraft" description="Discovery only. No executable implementation or checkpoint attached."/>
    <moqui.math.MathModelDefContent mathModelDefContentId="ExHfSdxlCard" mathModelDefId="ExHfSdxl" contentTypeEnumId="MmCntDocs" purposeEnumId="MmCnpHubCard" contentLocation="https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0" description="Upstream model card for SDXL base 1.0."/>
    <moqui.math.MathModelDefContent mathModelDefContentId="ExHfSdxlTrain" mathModelDefId="ExHfSdxl" contentTypeEnumId="MmCntDocs" purposeEnumId="MmCnpTrainSource" contentLocation="https://huggingface.co/datasets/jxie/flickr8k" description="Candidate only. Flickr8k, train. Paired images and captions with dual conditioning. Review rights and pin files before use."/>
    <moqui.math.MathModelDefCategoryMember mathModelDefCategoryMemberId="ExHfSdxlCat1" mathModelDefCategoryId="MdcNeural" mathModelDefId="ExHfSdxl" fromDate="2000-01-01 00:00:00.000"/>
    <moqui.math.MathModelDefCategoryMember mathModelDefCategoryMemberId="ExHfSdxlCat2" mathModelDefCategoryId="MdcVision" mathModelDefId="ExHfSdxl" fromDate="2000-01-01 00:00:00.000"/>
</entity-facade-xml>
```
