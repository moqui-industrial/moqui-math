# Moqui Math · Engine-independent composition and Moqui object integration

**Implementation plan and acceptance contract · 25 December 2026**  
Primary component [moqui-industrial/moqui-math](https://github.com/moqui-industrial/moqui-math/tree/mr-moqui) · Integration example [moqui-industrial/mantle-compliance](https://github.com/moqui-industrial/mantle-compliance/tree/mr-moqui) · Branch `mr-moqui`

The register of its 63 checks, with their results, is [composition-verification.csv](composition-verification.csv).

**Priorities since 26 December 2026.** The [notation plan](NotationPlan.md), read after its [user guide](NotationFirst.md), sets the order of the work: its phases N0–N4 come first, and the checks of this plan stay as regression surfaces or are mapped to its register [notation-verification.csv](notation-verification.csv). Tokenizers (P4 here) move to its phase N6.

**Since the evening of 26 December 2026** the [audit and release plan](AuditPlan.md), read after
[SemanticFoundations.md](SemanticFoundations.md), comes before N6: it audits what the existing types, sets and
records already carry, and its register [release-checks.csv](release-checks.csv) holds the MC and N cases with a
fresh release status next to the historical one.

## 1. Assignment and decision

Give a scientist three ways to describe the same mathematical intent. They can write equations, specialize a parametric definition, or compose typed arrows from a catalog. They can mix these forms. The compiler must preserve that intent when a particular numerical backend is unavailable. The execution planner must explain which realization it selected or exactly why it cannot execute a valid model.

The first useful demonstration starts with an authorized AgreementItem, reads one explicitly approved text projection, tokenizes it, computes an embedding and scores it with an editable mathematical head. The second demonstration passes a field from a physical simulation to a conditioned diffusion model through a declared projection. Both must exercise the same contract and provenance machinery. The first can ship independently of OpenFOAM, GPU access or large checkpoints.

**Immediate instruction.** Continue the higher-order language work. Do not spend the next iteration qualifying all 124 Candle modules. First prove reusable operator roles, object resolution and cross-engine connections on small deterministic examples. Retain all working native adapters and prior regression fixtures.

### 1.1 Precedence over existing plans

Read the checked-in [HuggingFacePlan](HuggingFacePlan.md), [HigherOrderPlan](HigherOrderPlan.md) and [CandleReusePlan](CandleReusePlan.md). This document changes priorities and clarifies the following decisions. Preserve other gates.

| Earlier work | Action now | Motivation |
|---|---|---|
| G0–G2, persistent components, vocabulary, catalog | Regress the checkout. Avoid a second implementation. | The baseline has advanced. |
| G3 and G3bis H01–H14 | Keep active. Implement typed roles and the residual example first. | Scientists need operator substitution across domains. |
| G4.0, inventory | Preserve it and update only for dependency changes. | Discovery is separate from build, execution and training qualification. |
| R2–R6, optional Candle adapters | Continue as an independent provider workstream with the same contracts. | Candle is one numerical engine. Its API must not define the language. |
| Tokenization hidden in Rust/JS | Keep implementation and artifact preparation there. Make tokenization and useful stages selectable mathematical operations. | A scientist may start with prepared arrays or deliberately change segmentation. |
| Three forms per entire network | Require three forms for selected small, meaningful patterns. Keep per-product evidence at the useful boundary. | A complete native network is valuable even if only its head is editable. |
| HF model and dataset discovery | Keep the example seeds and offline policy. | A card identifies a candidate, not an executable or a consumed dataset. |
| New entity proposals | Start with existing records. Demand a counterexample before migration. | The existing category and graph layers already solve much of the identity problem. |

### 1.2 Constraints that apply throughout

- No dependency from moqui-math to Mantle, Compliance, Device or a mandatory OpenFOAM installation. Domain components register their own approved projections and fixtures. Keep existing MR Moqui production APIs distinct from scientific modeling.
- No arbitrary query language, callable service name, JS source, Rust symbol, shell invocation or external URL execution in user formulas. Preserve existing Harness service notation and authorization. A mathematical arrow and a service arrow have different dispatch rules.
- Keep existing textual engine selection such as `solved by Candle` compatible. Treat it as an execution constraint where declared. A provider-neutral expression must still parse, type-check, persist and export when that provider is not installed. Never ignore an explicit engine request.
- No engine-specific surface syntax for ordinary normalization, attention, tokenization, routing or physical fields. Keep operational policy and limits in MoquiConf.xml. Store scientific constants, tokenizer choices and learned parameters with the model or input manifest.
- Preserve MathModelData at its existing fact-table grain. Preserve the existing one-run semantics of macro expansion. Preserve the run tree of connected instances. Avoid duplicating one scheduler for each authoring style.
- Do not require a separate graph for every record, model or token. Materialize a graph only for a documented graph query or a domain requirement.
- Preserve ongoing work by other agents. Keep separate repository commits for generic code, domain integration and optional deployment examples. Identify the owner of each boundary before editing.

## 2. Establish the baseline and correct earlier assumptions

The following observations were checked against the repository sources. They are evidence for inspection, not proof of test runs in the implementing agent’s environment. Record the actual SHAs before editing. The reviewed math baseline is [40ba941](https://github.com/moqui-industrial/moqui-math/commit/40ba9415cbd64a64a5ff2c2a38ef6b5ab4cb5ac7). Resolve and record the compliance branch SHA independently.

| Source | Existing behavior to preserve | Gap to establish |
|---|---|---|
| [Language §§11.7–11.8](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/docs/Language.md) | MathModelConnection maps a destination model and input symbol to a source model and symbol. run#ConnectedMathModels evaluates dependencies. | Current documentation says no textual connection form. Verify supported transport types before extending them. |
| Language §§11.9–11.12 | Design composition, local uses, stored components, fixed ordered families, lifecycle policies | Verify inverse use, revisions, aliasing and concurrency. Keep dynamic selection distinct from static repetition. |
| Language §11.13 | Operator inputs are documented as proposed at review time. | Prove parsing, binding, record emission and reloading before promoting syntax. |
| [Catalog.md](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/docs/Catalog.md) and [MathData.xml](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/data/MathData.xml) | Six axes, 52 categories, 47 rollups, 27 memberships and nine design pattern definitions in the reviewed seed | Classification alone does not establish an executable contract. |
| [Composition.js](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/service/moqui/math/Composition.js) | An abstract design pattern is the target of MdctImplements. It cannot be used as an ordinary component. | Bind a concrete implementation without relaxing this invariant. |
| [MathEntities.xml](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/entity/MathEntities.xml) | CategoryObject references records polymorphically. Morphism has source, target, transformationId and serviceName. | A record identity does not specify a field, access right, immutable snapshot or mathematical type. |
| [CategoryObjectSync.js](https://github.com/moqui-industrial/mantle-compliance/blob/mr-moqui/service/mantle/compliance/CategoryObjectSync.js) | Canonical objects for vocabulary records, GraphVertex concepts and public AgreementItems. The service also projects a category to a graph. | Check multiple categories, duplicate identity, idempotency and authorization before extracting generic logic. |
| [ComplianceEntities.xml](https://github.com/moqui-industrial/mantle-compliance/blob/mr-moqui/entity/ComplianceEntities.xml) | Engineering vertices can link Product and Device directly. | Do not assume both are already direct canonical families in the synchronization script. |
| [Verification.md](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/docs/Verification.md) | The reviewed inventory reports 124 public Candle modules discovered. | A discovery count certifies no runtime capability. |

### Baseline procedure

1. Read local instructions. Run the commands below from each appropriate root. Identify the actual Cargo workspace, release binary, configured providers, seed profiles, database and current parallel edits. Save a clean list of files within scope.
2. Locate an existing formula, stored component, connected model and Compliance applicability example. Trace each from syntax to records, loading, execution and export. Record concrete source paths and owners in the implementation PR.
3. Build a matching server if required. Use isolated PostgreSQL databases for a core-only profile and a profile with domain components. Capture seed errors separately from suite totals. Run the existing suite before changing behavior. Save a canonical text-to-record corpus and diagnostic baseline.
4. For the actual branch, classify each gate as present and verified, partial, missing or blocked. Require a regression before skipping implementation. Reconcile automatically generated files without publishing unrelated changes.

```sh
git status --short --branch
git rev-parse HEAD
git log -5 --oneline
git grep -n -E 'CategoryObject|GraphVertexCategoryObject|MorphismParameterBinding'
git grep -n -E 'MathModelConnection|run#ConnectedMathModels|MdctImplements|MdctComponent'
git grep -n -E 'objectPkRestCombinedValue|objectPkSecondaryValue|EntityAuditLog'
git grep -n -E 'M040|E036|HOST_STEPS|candle-host-steps'
```

From the MR Moqui root verify these commands against the local CLI before using them. Run the full suite as well as the focused specs. Never point a fresh-database test at production.

```sh
./moq check runtime/components/addon/moqui-math
./moq test moqui-math --spec MathCatalog,MathComposition --db fresh
./moq test moqui-math --db fresh
./moq test mantle-compliance --db fresh
```

## 3. Shared semantics from formulas to a run

```mermaid
flowchart TD
    A["Equations"] --> T["Typed mathematical plan"]
    B["Parametric definitions"] --> T
    C["Category diagram"] --> T
    D["Approved record projections"] --> T
    T --> S["Canonical entity records"]
    S --> R["Resolve exact bindings"]
    E["Available provider capabilities"] --> R
    R --> P["Single numerical plan"]
    R --> Q["Connected model runs"]
    P --> H["Run evidence"]
    Q --> H
```

The diagram depicts the logical stages. With persist=false the same record semantics can remain in memory. Persisting a model must not require executing it. Reading from an external record is a separately authorized operation.

### 3.1 Separate five concepts

| Concept | Meaning | Example |
|---|---|---|
| Classification | How a reviewer discovers the artifact | Architecture, discipline, application, task or design pattern |
| Pattern | An abstract arrangement of typed roles and equations | Residual block with F from X to X |
| Realization | A concrete definition or selected instance satisfying the roles | A stored linear layer with a specific weight matrix |
| Design bill | The definition revisions and named occurrences used in the design | Two expert sites using one template |
| As-built evidence | The bindings, versions, execution choices, inputs and outputs used by a run | Two concrete weights, one provider version and the observed routing decisions |

Keep definitions, instantiation, training and execution separate. Loading weights selects a parameter value. Training changes parameters and optimizer state. Neither action alone proves functoriality. A functor must preserve identities, composition and declared equations. A claim of naturality needs compatible components and commuting squares. Do not require such terminology from ordinary macro authors.

### 3.2 Compiler and execution boundary

1. Resolve names in the permitted scope and load declared interfaces. Keep source spans and original occurrence paths for diagnostics. Never infer ownership from a prefix.
2. Type-check independent of the installed engine. Check arity, scalar domain, shape variables, axis roles, units, vocabulary, coordinate frame, state, ordering and derivative needs where relevant. Check only what is decidable at compile time. Record pending constraints explicitly.
3. Expand macros hygienically. Check categorical composition in application order. Lower products, duplication, permutations, fan-out and named outputs into typed operations. Preserve a role-to-operation map even after optimization. Do not duplicate a stochastic or stateful node accidentally.
4. Emit canonical Moqui records. Use the same compiler path for XML export, direct persistence and ephemeral evaluation. Reopen from records with the source unavailable. No runtime dependence on a cached copy of the original .math file.
5. Preflight execution. Resolve approved objects and artifacts, actual dimensions, providers, supported precision, memory limits, state isolation and device policy. Fail before expensive work if an incompatibility is already known. Check newly revealed intermediate shapes before the next consumer.
6. Prefer a single differentiable plan when the graph and backend permit it. Use connected models when separate instances or execution engines must exchange materialized values. Always record the selected boundary and whether gradients cross it.
7. Acquire a coherent definition snapshot with the existing digest/conflict strategy. Release database transactions before numerical or external execution. Record definition and artifact identities, policy, selected realization and final status at the appropriate run boundary.

**Failure classification.** Distinguish invalid mathematical expression, unresolved realization, access denied, unsupported execution mode, incompatible runtime shape, unavailable artifact and incomplete upstream result. Reuse existing error codes only when their semantics match. Add localized diagnostics with source location, role, expected and actual type. Never put protected text or tokens in diagnostic messages.

## 4. Work package A · Higher-order patterns and the catalog

### A1. Complete the smallest vertical slice

Use the current §11.13 proposal as the starting grammar. The following is proposed until the checked-out compiler accepts it.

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
```

- Expanded form computes a + Ma. The macro binds F to Linear. The diagram computes add ∘ (id × f) ∘ duplicate, with explicit vector addition and duplication. Restrict the diagram to contracts supporting those operations.
- With a = (1,2) and M = diag(2,3) require inner (2,6) and final (3,8). Substitute identity and require (2,4). Reject a third output coordinate and incompatible units. Compile and export without Candle installed.
- Accept both shorthand and explicit bindings. Test a primitive, a named unary function, a stored template and then a registered mathematical morphism. An unbound formal may persist in a template. It must not be executable. Require explicit ports where inference is ambiguous. Reject recursive binding, accidental capture and conflicting weights.
- Same template twice may mean separate weights. Explicitly shared parameter identity means a single gradient accumulation and one optimizer update. At w = 1 verify gradient 25 for (2w + 3w)²/2 and w = 0.75 after a plain step of 0.01. Test independent state with shared weights.

### A2. Turn searchable patterns into usable designs

Start with PatternResidualBlock, PatternPipeline, PatternGreyBox and PatternSurrogate. Keep PatternEncoderDecoder, PatternEnsemble, PatternStateEstimator, PatternModelPredictiveControl and PatternIdentification discoverable. Preserve the nine existing definitions.

Use the built-in catalog services in [MathServices.xml](https://github.com/moqui-industrial/moqui-math/blob/mr-moqui/service/moqui/math/MathServices.xml). The curator must be able to navigate from a pattern to implementers, inspect ports and required capabilities, choose a compatible implementation, bind it and inspect reverse usage. The scientist may select a published alias in .math without needing database IDs. Resolve to an immutable identity when freezing a run. Reject ambiguity rather than taking the first row.

| Record | Example | Rule |
|---|---|---|
| MathModelDef of type MmtDesignPattern | PatternResidualBlock | Abstract catalog item |
| Concrete MathModelDef | ResidualLinear | Definition with executable structure |
| MdctImplements | ResidualLinear → PatternResidualBlock | Describes conformance. The target is the pattern. |
| MdctComponent | ExampleClassifier → ResidualLinear, role head | One row per actual structural occurrence |
| Category membership | ResidualLinear in a relevant task or architecture | Discovery metadata. No automatic execution rights. |
| Mathematical morphism | Score from Embedding to Scores | Typed role whose realization must be uniquely bound |

Provide a search by compatible source and target contracts, supported modes and revision status. Preserve existing OR within an axis and AND across axes. Distinguish available to browse, approved to use, executable here, compatible with the request and validated for training. A catalog of mathematical objects and arrows should reuse Category and the existing CT records. Do not duplicate the model taxonomy by default.

Publish optional example seeds for RoutedExperts, StateTransition, DiffusionStep and FieldProjection after checking for existing equivalents. For each provide a role contract, one eligible implementation, a second interchangeable one where possible, and a rejected near-match in tests. Add a new pattern only when there is a reusable structure. A model brand is not a pattern.

### A3. Make static and dynamic composition explicit

The current ordered-set convention is `let L = (1, 2, 3)`. Expand `uses D as block_ℓ, ℓ ∈ L` once for each known member. Never infer a recurrence order from an unordered set. In contrast, a router chooses a list of index and weight pairs after seeing a token. The same compiled family must serve different selections.

Use a scalar fixture to isolate the policy. Start after scoring. Expert outputs are (2,4,8), shared output is 6, scores are (0.6,0.3,0.1) and k is 2. A Qwen-style normalized choice with half the shared branch gives 17/3. A DeepSeek-style correction (0,0,0.4) used only for selection picks 1 and 3. Use original selected scores and scale 2 to obtain approximately 82/7. Switch policies in .math without editing Rust. Compare ordered index-weight pairs, validate tie behavior and prove no hidden evaluation of all experts on the sparse path.

Retain the finite-state example from G3bis. Use two scalar steps with k = 1, β = 1/2, initial zero and (q,v,g) equal to (1,4,0) then (2,5,log(1/2)). Require outputs 2 and 6. Resetting the state at step two produces 5. Keep this failure control in the suite.

## 5. Work package B · Resolve CategoryObject without coupling domains

### B1. Learn from Compliance without copying domain rules

Inspect [NormApplicabilityServices.xml](https://github.com/moqui-industrial/mantle-compliance/blob/mr-moqui/service/mantle/compliance/NormApplicabilityServices.xml), [CategoryObjectSync.js](https://github.com/moqui-industrial/mantle-compliance/blob/mr-moqui/service/mantle/compliance/CategoryObjectSync.js), [Applicability.js](https://github.com/moqui-industrial/mantle-compliance/blob/mr-moqui/service/mantle/compliance/Applicability.js), [ProjectAccess.js](https://github.com/moqui-industrial/mantle-compliance/blob/mr-moqui/service/mantle/compliance/ProjectAccess.js) and ComplianceEntities.xml.

The existing synchronization service builds separate records for the vocabulary concept and its hook. A GraphVertex concept can classify a ProductCategory, ProductFeature, ProductFeatureGroup or Enumeration. The synchronization also creates objects for public AgreementItems using agreementId and agreementItemSeqId. Its graph uses GraphCategory, GraphVertexCategoryObject and GraphEdgeMorphism. Some engineering vertices instead carry productId or deviceId directly.

Preserve three distinctions.

1. A graph concept is distinct from a concrete classification record. A ProductCategory record is distinct from the Product records belonging to it. Do not silently run a membership query.
2. A category object representing an abstract role is distinct from a category object referring to a record. Both may be legitimate. Only the latter is dereferenced. A missing record never turns a broken reference into an abstract type.
3. A reference identifies a record. A projection identifies the approved data extracted from it. A snapshot identifies the actual value consumed at a particular run.

For each family define the owner of the record contract and the admissible projection. The compliance adapter owns the mapping from a norm item to the selected legal text. The generic resolver has no embedded agreement IDs, hook names, vocabulary graph IDs or component-specific package names.

### B2. Write the resolver contract before coding

The following operations describe responsibilities. Reuse existing service names or internal functions when they match. Do not create public endpoints merely because the operations are named here.

| Responsibility | Input | Result | Mandatory failure |
|---|---|---|---|
| Describe | Authorized catalog alias, intended use and context | Visible contract, type, permitted operations and lifecycle state | No visibility or ambiguous alias |
| Validate binding | Role, category object and selected projection | Validated reference metadata and unresolved constraints | Incomplete key, incompatible source or missing projection |
| Resolve | Approved binding under the current execution principal | One authorized record or an explicitly defined collection | Missing, deleted, denied, ambiguous or stale source |
| Project | Resolved data and versioned projection | Typed value or bounded immutable reference, with lineage | Unexpected type, absent required field or exceeded resource limit |
| Freeze | Resolved plan and approved retention policy | Content identity, provenance, run binding and replay policy | A promised reproducible snapshot cannot be retained or reconstructed |

A scientist can name only published references and projections. A developer registers the semantics through deployment-controlled metadata or compiled code. Model editing alone must never authorize an arbitrary entity name, free field path, query, service, content URI or privileged read.

### B3. Resolve polymorphic keys using Moqui metadata

1. Read categoryId, categoryObjectId, objectTypeEnumId, objectEntityName and the key fields through the Entity Engine. Check requested category and purpose. Validate the selected projection against the registered source entity before fetching data.
2. Resolve the canonical entity definition through runtime metadata. Use its primary-key order and actual field codecs. The existing convention uses objectPkPrimaryValue for field one, objectPkSecondaryValue for field two and objectPkRestCombinedValue for the remaining fields in the EntityAuditLog convention.
3. Locate and reuse the framework serializer and parser if available. If there is no public inverse, isolate a compatible implementation tested against actual framework-generated keys. Never split the tail naively on commas or colons. Reject duplicate, unknown, missing, malformed and extra key fields. Preserve meaningful leading zeros and Unicode. Test a genuine key value of zero without truthiness checks.
4. Fetch exactly one record with the normal caller context. Honor entity, service, project, tenant and document restrictions wherever applicable. If policy requires a domain service, let the authorized adapter perform the read. Do not first read the raw record under broader rights.
5. Apply an explicit projection. Confirm returned fields against the declared type. Avoid disclosing whether a denied record exists. Log identifiers only when permitted. Perform no implicit broad query for a missing key.
6. For collections use a separately curated source with deterministic selection, ordering, limits, paging and stable sample identity. A reference to a class is not a request for every instance. Keep query implementation with the data modeler.
7. Batch distinct compatible references when safe. Do not reuse authorization decisions across users. Recheck access after revocation, on delayed jobs and on historical readback. A cached embedding or token stream may expose protected source material.

**First concrete reference.** Select an actual synchronized public article. Read its values from the fixture and render the following illustration with real keys. The placeholders below are descriptive, not an importable seed.

```xml
<moqui.math.ct.CategoryObject
    categoryId="EXAMPLE_CATEGORY"
    categoryObjectId="EXAMPLE_ARTICLE"
    objectEntityName="mantle.party.agreement.AgreementItem"
    objectPkPrimaryValue="ACTUAL_AGREEMENT_ID"
    objectPkSecondaryValue="ACTUAL_ITEM_SEQUENCE"/>
```

Query the existing canonical object by entity and both keys. Compare it with the original item through the authorized domain path. Never substitute itemTitle or objectName for the article body. Verify the canonical field against the actual upstream entity and source service. The reviewed NormSearchServices.xml removes itemText from certain document results when text is not requested. This is a reason to check the source contract. A presentation flag alone is insufficient proof of permission.

### B4. Test category-scoped identities before extracting helpers

The reviewed synchronization derives several primary IDs from a hook ID, vertex ID or agreement key without including categoryId. Its ensure operation accepts an existing row by primary key. This is a concrete collision hypothesis when the same references are materialized for different categories. Establish the behavior with a regression before changing IDs.

- Create categories A and B in an isolated profile. Materialize the same public article and same vocabulary hook into both. Run in orders A→B and B→A, then concurrently using two connections. Assert the intended ownership of category objects, arrows, vertices and endpoints. Follow every link.
- Define explicitly whether the application supports a separate object per category or one canonical category with mappings into other categories. Respect the existing CategoryObject.categoryId ownership. Never accept a record from A as an object owned by B merely because the IDs match.
- If the failure is reproduced, use scope, entity identity, canonical typed key and semantic role where needed in the identity scheme. Use unambiguous tuple serialization. Include the category in dependent graph IDs where required. On an existing PK compare the full expected identity before reuse. Detect conflicting targets rather than rewriting them.
- Preserve legacy IDs when unambiguous. For a required migration, provide a dry-run report, mapping, dependent-reference update in one transaction, duplicate handling, rollback and old-seed compatibility tests. Do not silently regenerate IDs of released graphs.
- Retry synchronization twice and after restart. Simulate a changed display label, missing target and deleted target. A label refresh must not silently retarget an object. Read-only resolution must never trigger synchronization.

### B5. Minimal schema decision

Start with CategoryObject → record, Morphism → source and target, and Morphism.transformationId → operation. The reviewed TransformationOperand has scalar, vector, matrix, tensor, enumeration and transformation references. It has no direct category-object input. The reviewed MorphismParameterBinding describes service input binding. Do not reinterpret it as a mathematical port without analyzing compatibility and migrating its contract.

Prove the following round trips from the database, without the .math source or an in-memory closure.

| Discriminator | Pair of plans that must remain distinct |
|---|---|
| Projection | Same article, extract title in one plan and body in the other |
| Order | Same two records serving opposite input ports in a noncommutative operation |
| Instance | Same definition and signature, different trained checkpoint |
| Temporal identity | Same current PK read at different revisions, with distinguishable provenance |
| Scope | Same external record used in two categories with different roles |
| Reuse | One typed arrow used twice with different actual inputs but shared parameters |

First use typed domain roles, named operations and existing records. An ephemeral typed text value is valid if the persisted recipe can reconstruct the intended snapshot under policy. If the two records are indistinguishable, document both actual record sets, the first lost distinction and why the loss matters. Compare a minimal typed port association against any alternative. Keep a single authoritative binding direction. Avoid adding both operandCategoryObjectId and resultCategoryObjectId by default. A direct new FK needs a stated ownership rule, cardinality, data migration, import order, conflict handling and tests. Do not put keys in descriptions or create Text, Dataset or ExternalObject entities merely for convenience.

## 6. Work package C · Tokenizers as selectable transformations

### C1. Two entry paths with the same mathematical consumer

A developer may supply a fully prepared batch. A scientist may instead select an approved document projection and a published tokenizer. The model consuming tokens must work in either case. The scientist never implements a tokenizer algorithm or performs network access.

```mermaid
flowchart TD
    A["Authorized article"] --> B["Body projection"]
    B --> C["Versioned text"]
    C --> D["Tokenizer realization"]
    D --> E["Token batch contract"]
    F["Prepared numeric batch"] --> E
    E --> G["Encoder"]
    G --> H["Explicit pooling"]
    H --> I["Editable scoring head"]
```

Inventory every tokenizer family actually configured or supported in the deployment. Record algorithm family, assets, public entry points, stages that can be invoked independently, normalizer, special IDs, policy and verified versions. Publish whole-tokenizer transformations for supported realizations. Publish independent stage transformations only if their full input and output contracts can be represented. Keep unqualified entries visible as such. Avoid one enumeration per vocabulary or checkpoint.

| Operation | Domain → result | Verification |
|---|---|---|
| ExtractArticleBody | Authorized reference → text with declared encoding and revision | Matches approved source exactly before normalization |
| Normalize | Text → normalized text plus alignment if promised | Accents, composed/decomposed Unicode and empty text |
| PreTokenize | Text → ordered spans with offset convention | Punctuation, leading space and multibyte offsets |
| Tokenize | Text or spans → IDs and required auxiliary outputs | Exact fixture IDs, special-token policy and vocabulary |
| Pad / Truncate | Token sequence → bounded batch plus masks | Left/right policy, boundary length and overflow behavior |
| Decode | IDs → decoded text under a declared policy | Compare to reference decoding. Lossy normalization need not invert. |
| Encode / Pool | Batch → hidden states → embedding | Axis order, vocabulary, masks and denominator |

Treat these as semantic roles. Use distinct names for text encoding and neural encoding. Reuse compatible existing operations. For BPE, WordPiece and Unigram investigate the actual Rust implementation and pinned assets before advertising support. A model trained with one vocabulary is not interchangeable with another merely because cardinalities agree.

### C2. Example authoring forms

These fragments are proposed semantic sketches. Write the actual grammar in Language.md and include executable fixtures once supported. Preserve service notation. Never treat a free identifier as a service to invoke.

```text
definition ScoreArticle(Extract, Tokenizer, Encoder, Pool, Head)
    text ≔ Extract(document)
    batch ≔ Tokenizer(text)
    hidden ≔ Encoder(batch)
    vector ≔ Pool(hidden, batch.mask)
    score ≔ Head(vector)
```

```text
category NormativeText
    extract : Article → Text
    tokenize : Text → Batch
    encode : Batch → Hidden
    mask : Batch → Mask
    pool : Hidden × Mask → Vector
    head : Vector → Score
    score ≔ head ∘ pool ∘ ⟨encode, mask⟩ ∘ tokenize ∘ extract
```

The pairing is intentional. The pooling step needs the same mask used by the encoder. Tokenize exactly once and fan out the batch. For implementations that require segments, positions or additional masks, provide the full typed batch or explicit individual ports. A simple chain that loses the mask fails this contract.

### C3. Concrete offline test

1. Create a small test-only vocabulary with explicitly assigned PAD=0, UNK=1, CLS=2, SEP=3, pump=4 and stops=5. Specify lowercase normalization, whitespace pre-tokenization, one token per word for the fixture, both special boundaries and right padding to six. For “Pump stops” require IDs [2,4,5,3,0,0], attention mask [1,1,1,1,0,0] and token-type IDs all zero. For “Pump stalls” the second word must become 1. This is a synthetic reference, never a claim about a real BERT tokenizer.
2. Pin one real local tokenizer artifact and its complete recipe. Compare exact outputs against the approved Rust reference using the same inputs. Prove alignment of offset units. Distinguish zero-based vocabulary IDs from one-based mathematical positions. Never add one globally to token IDs.
3. Test pooling separately. For hidden rows (1,2), (3,4), (99,99) and pooling mask (1,1,0), require vector (2,3). With W = diag(2,−1), b = (1,1), require scores (5,−2). An all-zero mask has an explicit error or documented policy. Attention and pooling masks may differ for special tokens.
4. Bind an actual authorized public AgreementItem. Record the real compound key, projected revision, text identity, tokenizer asset and vocabulary identity, token batch digest, encoder revision and pooling policy. Do not embed licensed text in Git. Compare the prepared path with the catalog path on identical arrays through one small encoder. Repeat with a qualified native encoder when available.
5. Replace the tokenizer with an incompatible vocabulary of identical size. Require rejection before the encoder. An explicit matching encoder or validated remapping can restore compatibility. Verify no hidden retokenization of already prepared IDs.
6. Keep decoding, projection and segmentation outside differentiation. The numerical graph begins at its declared trainable parameters. Test a frozen encoder plus a trainable head separately from a trainable encoder. No hidden caching of learned embeddings during end-to-end training.
7. Run with network disabled and no Python runtime. Support native preparation through Rust and service orchestration through MR Moqui. No direct Rust crate or file-path references in the scientist’s source.

## 7. Work package D · Connected models and independent engines

### D1. Reuse the runner already present

`MathModelConnection` identifies the destination by (mathModelId, inputSymbol) and the source by (sourceModelId, sourceSymbol). A destination port has one producer. A source may serve several consumers. This is wiring between stored instances. MathModelDefComposition describes structural membership at definition level. Keep both meanings intact.

Add a concise textual way of expressing a connection between approved instances. Review and document syntax first. For example, the following is a proposal, not accepted source.

```text
connect project.field ← simulation.velocity
connect refine.condition ← project.grid
connect check.field ← refine.output
```

Resolve each local alias to one permitted MathModel and the declared public symbols. Use the existing service and validation path rather than implementing a separate interpreter. Emit one destination binding per connection. Preserve the same producer when multiple consumers reference it. Reconcile existing rows explicitly on reimport. A replacement must never silently connect a different historical value because an ID or symbol was reused.

| Scenario | Expected behavior |
|---|---|
| Inlined macro | One mathematical context, one root numerical run, occurrence-level provenance |
| Inlinable categorical graph | Same computation when eligible, retaining category and realization metadata |
| Independent stored instances | run#ConnectedMathModels with its parent and one child per model executed, including the terminal model |
| Single run#MathModel | Existing standalone behavior, no surprise traversal |
| Earlier run intentionally reused | Explicit historical-input mechanism from §11.8 with retained run identity |
| Source incomplete | Stop downstream work and preserve completed and failed children according to §11.7 |

Regress the existing validation of unit equality, lossless type assignment, compatible shape, previous values, single source and cycles. Use E027, E028 and E029 only for their documented meanings. Keep the existing distinction between an incomplete upstream answer and the terminal model’s own status. Verify a diamond with a counting producer. Ensure there is no open database transaction while a solver is running.

A workflow containing text, mesh references or external files may need a typed projection before a numeric port. First prove an ordinary numerical connection. Do not silently overload the current scalar/array connection fields to carry shell commands, opaque paths or credentials.

### D2. Cross-engine acceptance before OpenFOAM

Choose two actually installed distinct numerical providers. Record the operation each supports and capture actual provider IDs from execution. The smallest suggested producer is a scalar ODE x′=1 starting from x(0)=0. When a supported ODE provider returns a series, use an explicit final-state projection and verify x(2)=2 within a justified solver tolerance. The consumer computes 3x+1 and must yield 7. If this particular combination is unsupported, use another verified two-provider fixture and report the change. A mock proves only the protocol.

Test the same symbols via direct instance connections and a resolved categorical description. Then replace one producer with another compatible realization. Changing the engine must not change the mathematical consumer. Reject a different unit or frame. If a valid model requires an unavailable provider, preserve its checked mathematical definition and report an execution capability error.

Specify exactly where gradients stop. A single shared graph can propagate derivatives where every operation supports them. Passing numeric outputs between isolated solvers normally loses that graph. Require a supported derivative or adjoint contract and a numerical check before advertising cross-engine training. Reject a requested unsupported gradient before starting a costly job when possible.

### D3. Physical simulation and diffusion demonstration

This is a forward-looking integration example. Do not claim that a general image diffusion model can reconstruct fluid dynamics. Use a trained, approved field-conditioned model for any scientific result. A synthetic denoiser validates engineering only.

| Stage | Contract and owner | Acceptance |
|---|---|---|
| Solve | Optional external adapter consumes mesh, physical parameters, units and boundary conditions | Returns bounded fields plus mesh identity, time, solver revision and convergence evidence |
| Project | Explicit interpolation or conservative projection | Converts cell or face data to a stated grid with documented axis order, frame, units and masks |
| Refine | A conditioned numerical model consumes grid, masks, noise and schedule | Output contract states channel semantics, spatial support, scale and stochastic choices |
| Validate | Independent check on compatible physical representation | Reports constraint residual, threshold, treatment of boundaries and status |
| Substitute | Compatible surrogate replaces Solve | Same downstream definition and type checks, distinct as-built evidence |

For a divergence check use an incompressible example and specify the discrete flux convention. A synthetic unit-volume cell with outward face fluxes [−1,1,−2,2] has residual 0. Changing the last value to 2.25 gives residual 0.25 in the chosen units. Under a fixture threshold of 0.1 only the first passes. This tests sign and threshold handling. It does not validate field quality. For compressible flow include mass storage and density as appropriate.

Require three levels of evidence.

1. **Protocol** — test-only field producer, deterministic projection, synthetic refinement and independent residual. Test invalid mesh identity, missing mask, coordinate mismatch and non-converged upstream result.
2. **Real solver** — separately installed, approved OpenFOAM adapter, pinned case and a small authorized calculation. Use controlled arguments and bounded work directories. Enforce timeout, cancellation, exit status, convergence, cleanup and concurrent isolation. No user-supplied command line. A successful process exit alone is insufficient.
3. **Scientific experiment** — independently validated trained refiner, held-out reference fields, reported error metric, physical residual before and after, resolution study and explicit limitations. Never mark this level PASS using synthetic data. Report BLOCKED if required artifacts or hardware are unavailable.

## 8. Work package E · Catalog, lifecycle and evidence

### E1. Deliver concrete artifacts

| Owner | Required artifact |
|---|---|
| moqui-math | Parser and semantic checks, typed composition lowering, existing runner integration, generic authorized resolver interface, pattern search and diagnostic tests |
| mantle-compliance | Domain projection adapter, public article integration test, graph-vs-record cases, multi-category synchronization regression and any proven repair |
| Optional provider module | Native tokenizer adapter and stage inventory with pinned fixtures. Preserve prepared-input operation without this module. |
| Optional simulation integration | External provider contract and isolated protocol fixture. Keep domain adapters optional. |
| Documentation | Accepted grammar in Language.md, catalog navigation and implementation rules in Catalog.md, verification receipts in Verification.md and reconciled prior plans |
| Seeds | Separate optional profile with patterns, implementers, role bindings and approved aliases. Generate executable XML from compiler records. No credential, licensed text, fake production IDs or model weights. |

Include a concrete file list in the implementation handoff. Inspect the active test-discovery conventions before naming new files. Suggested spec names include MathOperatorFormals, MathObjectResolution, MathCategoricalExecution, MathConnectedProviders and ComplianceArticleEncoding. Keep a single authoritative test per behavior and reference it from the matrix.

### E2. Preserve lifecycle and execution evidence

- Distinguish an alias used at design time from the revision used at approval or execution. Freeze the required definition closure and manifest. Verify the existing release statuses and temporal links at a common asOf instant. Include a millisecond-boundary test.
- Exercise the digest conflict path during a concurrent child edit. Require a coherent old/new version or an explicit conflict. No mixed graph. Ensure a category relabel cannot change the approved numerical model.
- Record source object and authorized projection identity, revision or digest, actual input artifact identities, model roles, weight identity, engine build, device, precision, stochastic settings, unit/frame conventions, derivative boundaries and output references. Sensitive source material must follow domain retention and read rules.
- A digest detects divergence but cannot reconstruct missing bytes. Distinguish exact replay from audit-only evidence. If access has expired or a snapshot has been removed, report that explicitly. Never silently rerun using the latest article or weights.
- Compare immutable and mutable mode. Update the source body at the same PK. A new live run must reflect the change. A replay must use the authorized original bytes or stop with an unavailable-snapshot diagnostic.
- Verify ordinary and queued execution with the effective principal. Restrict administrative curation separately from browsing, reading a protected source, running a model and publishing a revised implementation.

## 9. Sequence for the implementing agent

| Increment | Work | Prerequisite | Evidence before merge |
|---|---|---|---|
| P0 | Current baseline and stale documentation corrections | Clean inventory | Baseline commands, failures and source ownership |
| P1 | Higher-order residual, shared weights and stored readback | P0 | Three authoring forms and controlled failure |
| P2 | Catalog lookup and role realization | P1 contracts | Pattern → implementations → resolved role → reverse lookup |
| P3 | Resolver contract, PK and authorization tests | P0 | Core-only fixture, multi-category isolation and no mandatory Mantle dependency |
| P4 | Domain adapter, tokenizer operations and two entry paths | P2, P3 | Public article identity, prepared equivalence and permission checks |
| P5 | Textual connections, categorical lowering and two real providers | P1, P2 | Run tree, stopped source, provider substitution and derivative boundaries |
| P6 | Physical field fixture and optional OpenFOAM integration | P5 | Protocol, real solver and scientific evidence reported separately |
| P7 | Regression, documentation and reproducibility | Completed increments | Fresh install, upgrade, clean restart, test matrix and limitations |

P1 and P3 can advance independently after P0. The optional Candle integration may proceed in parallel under a separate owner. It must not block semantic, catalog or resolver tests. If P6 lacks real hardware, finish the other increments and retain an explicit open gate.

### Verification loop for every increment

1. Write a failing fixture that exposes the missing behavior. If the branch already passes, show the existing evidence and add only uncovered boundary cases.
2. Implement the smallest complete change. Run the positive, negative and boundary cases. Change one input to force a predictable failure, verify the intended assertion and restore the fixture.
3. Compare emitted records, load them on a fresh isolated database and restart without source or source-cache access. Check inverse usage, identities, symbols, ordered multiplicities and actual run history.
4. Trigger a failure during persistence. Observe rollback from another connection. Test persist=false for stray model records separately from legitimate run logs.
5. Run the current Rust, worker, server and service suites. Verify the original example seeds and catalog counts in the baseline profile. Repeat with optional seeds and compare declared deltas. Reopen any previously unresolved C01–C26 catalog cases affected by this change.
6. Capture exact command, source revision, environment, expected result, observed result and evidence locator. Update the companion matrix. PASS requires an executed assertion. Use PARTIAL, FAIL, BLOCKED or NOT RUN truthfully. Do not turn a documented intention into a passing test.

## 10. Acceptance register and final handoff

The companion CSV carries the same case IDs and room for results. All implementation checks start NOT RUN in this handoff. Source inspection is separate from runtime evidence. Keep these cases alongside the original G3bis, Candle reuse and catalog matrices.

| ID | Stage | Verification | Required observation |
|---|---|---|---|
| MC01 | P0 | Core installation without domain addons | Core tests compile and run without Compliance, Device or OpenFOAM |
| MC02 | P0 | Pinned evidence | Record all repository SHAs, feature graph, DB and actual test commands |
| MC03 | P0 | Baseline isolation | Existing catalog counts and legacy record corpus preserved |
| MC04 | P1 | Residual in three forms | Intermediate (2,6) and final (3,8) against independent oracle |
| MC05 | P1 | Identity substitution | Result changes to (2,4) without Rust edits |
| MC06 | P1 | Formal type mismatch | Wrong units or output dimension rejected before numerical execution |
| MC07 | P1 | Formal resolution | Missing, ambiguous, cyclic and captured bindings rejected |
| MC08 | P1 | Shared optimizer update | Gradient 25 and single update to 0.75 with independent states |
| MC09 | P1 | Ordered families | Stable occurrence roles and explicit order after reload |
| MC10 | P1 | Runtime expert selection | Same graph selects different experts across tokens |
| MC11 | P1 | Router coefficients | Qwen 17/3 and DeepSeek approximately 82/7 with correct index association |
| MC12 | P1 | State continuity | Two outputs 2 and 6, deliberate reset produces 5 |
| MC13 | P2 | Pattern integrity | Abstract pattern cannot be installed as a structural part |
| MC14 | P2 | Browse and bind | Select implementation by contract and query its inverse use |
| MC15 | P2 | Catalog scope | Browse permission alone grants neither execution nor source access |
| MC16 | P2 | As-of boundary | Future links and millisecond expiry handled consistently |
| MC17 | P2 | Service versus mathematical arrow | Existing Harness service binding works and ambiguous atomic binding fails |
| MC18 | P2 | Typed diagram | Products, fan-out and composition respect source, target and execution order |
| MC19 | P2 | Approved revision | Replacement and relabeling leave prior approved design reproducible |
| MC20 | P3 | Single key | Resolve an allowed record and preserve leading zeros |
| MC21 | P3 | Two keys | Resolve exact AgreementItem and reject reversed or incomplete keys |
| MC22 | P3 | Three or more keys | Round-trip real framework serialization with punctuation and Unicode |
| MC23 | P3 | Malformed reference | Reject duplicate, unknown, missing and extra fields before data access |
| MC24 | P3 | Abstract versus concrete | Abstract object remains valid as a role and unresolved execution fails |
| MC25 | P3 | Read policy | Unapproved entity or projection denied with no sensitive payload |
| MC26 | P3 | Cross-context cache | Second principal cannot reuse prior access after revocation |
| MC27 | P3 | Synchronization scope | A→B and B→A maintain intended ownership for a common record |
| MC28 | P3 | Concurrent synchronization | No duplicates or links crossing categories after simultaneous writes |
| MC29 | P3 | Reimport | Second load and restart preserve IDs and link counts |
| MC30 | P3 | Record versus concept | ProductCategory does not implicitly enumerate products |
| MC31 | P3 | Binding discriminator | Body and title, distinct ports and two weight versions survive restart |
| MC32 | P4 | Real domain projection | Approved public item body verified against authorized domain path |
| MC33 | P4 | Graph links | Resolve Product and Device only through explicitly supported integration paths |
| MC34 | P4 | Synthetic token batch | Pump stops yields [2,4,5,3,0,0] and mask [1,1,1,1,0,0] |
| MC35 | P4 | Unknown token | Pump stalls uses UNK=1 at the expected position |
| MC36 | P4 | Real tokenizer | Pinned Unicode, offset, truncation, padding and special-ID cases match reference |
| MC37 | P4 | Same-size wrong vocabulary | Reject before encoder execution |
| MC38 | P4 | Prepared versus catalog path | Same batch and same embedding with no duplicate tokenization |
| MC39 | P4 | Pooling and head | Vector (2,3) and scores (5,−2) with masked padding |
| MC40 | P4 | All padding | Explicit defined behavior without NaN |
| MC41 | P4 | Training scope | Head updates while frozen encoder remains unchanged |
| MC42 | P4 | Live versus historical | Content change detected at same PK and historical replay protected |
| MC43 | P5 | Numerical cross-engine execution | Two actual providers recorded and expected numerical output matched |
| MC44 | P5 | Diamond | Shared upstream model evaluated once per connected call |
| MC45 | P5 | Connection errors | Existing E027 and E028 behavior preserved for incompatibility and cycle |
| MC46 | P5 | Incomplete upstream | E029 where required and no downstream execution |
| MC47 | P5 | Run history | Parent and actual children recorded including terminal model |
| MC48 | P5 | External derivative boundary | Unsupported end-to-end gradient refused before expensive work |
| MC49 | P5 | Provider absent | Valid neutral source compiles and persists, unavailable execution explained |
| MC50 | P5 | Explicit provider | No silent fallback under a forced realization |
| MC51 | P6 | Physical protocol | Mesh, axes, time, units and frame validated before refinement |
| MC52 | P6 | Flux arithmetic | Residuals 0 and 0.25 fall on opposite sides of threshold 0.1 |
| MC53 | P6 | External solver | Real approved OpenFOAM case includes convergence evidence |
| MC54 | P6 | Cancellation and isolation | Timeout, non-convergence and simultaneous jobs handled independently |
| MC55 | P6 | Scientific refinement | Held-out trained field model evaluated with independent physical metrics |
| MC56 | P6 | Surrogate replacement | Same downstream contracts and distinct realization history |
| MC57 | P7 | No-source reload | Canonical XML restores mathematical and actual instance bindings |
| MC58 | P7 | Concurrent revision | Coherent snapshot or conflict without mixed graph |
| MC59 | P7 | Write interruption | Second connection proves no partial definitions or dangling links |
| MC60 | P7 | Ephemeral execution | No new persisted model records beyond documented run logging |
| MC61 | P7 | Offline operation | Prepared path works with Python and network unavailable |
| MC62 | P7 | Security regression | Denied article, cached tokens and prior outputs remain inaccessible |
| MC63 | P7 | Release evidence | Actual commands, expected and observed values and artifact locations attached |

### What the implementing agent must return

- Commit and path list by repository, actual baseline differences and any remaining dependency or data-model decisions.
- One worked demonstration from an authorized article to a score. Show the declared projection, both entry paths, a changed operator and a rejected incompatible vocabulary. Use public or synthetic inputs in published evidence.
- One mixed-engine demonstration with the original connected-run history. Label mock, native, external solver and scientifically validated results separately.
- A navigation trace from pattern to implementation, definition revision, instance, bound operator, provider and output. Include the reverse question of which released plans used a particular realization.
- The populated verification register with test names and log locations. For every non-PASS item state the precise missing evidence and what independent work was completed.

**Release criterion.** A scientist can change a mathematical role without touching provider code, a developer can replace a compatible engine without changing the model’s meaning, and a reviewer can reconstruct the authorized input, realized composition and limits of the result.
