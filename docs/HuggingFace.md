# From a Hub model card to a reproducible mathematical model

**Moqui Math project guide · Design and verification scope**

A scientist wants to test a different attention block, train it on selected examples, and compare the result with a published checkpoint. The scientist should be able to do that by changing a mathematical definition and selecting prepared inputs. The developer prepares the data, integrates the engines and makes the experiment repeatable. A reviewer can inspect the resulting model in Moqui after the original author has left.

The long-term goal is to replace Python as the working language for these experiments and progressively express the reusable architecture and pipeline logic of Transformers and Diffusers in `.math`. The first deliverable is reproducible coverage of four named model variants. Full upstream API compatibility, all architectures and all training environments remain outside this first milestone.

## 1. What works today and what this guide proposes

Read this alongside [Language.md](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/docs/Language.md), [MathEntities.xml](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/entity/MathEntities.xml) and the [Transformer fixture tests](https://github.com/moqui-industrial/moqui-math/blob/bd76e5e290c93c43099ef937772ea83698c04b44/crates/math-engines/tests/transformers.rs).

| Capability | How to read the examples |
|---|---|
| Local definitions, `uses`, named occurrences and binding | Existing language. The appendix contains two complete small source texts with external numeric inputs. |
| Model definitions, instances, content, classification, transformations and categorical records | Existing vocabulary. A record by itself offers no guarantee that a provider can execute it. |
| Resolving a missing component from persisted records | The reviewed Language §11.11 labels this a proposal. Verify the checkout before implementing it. |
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

Load [MathHuggingFaceExampleData.xml](../test/fixtures/huggingface/MathHuggingFaceExampleData.xml) only in an example profile after the normal model and category seeds. The sample uses existing entities and adds two purpose values under `MathModelDefContentPurpose`. Stable example IDs make repeat imports testable. Keep these records separate from production definitions and the baseline pattern counts.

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

