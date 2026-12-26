# Moqui Math · Implementation plan for mathematical notation first

**Agent handoff · 26 December 2026 · Branch `mr-moqui`**  
Baseline [b363c71](https://github.com/moqui-industrial/moqui-math/tree/b363c71dcdb6a2fbeb11331c45024ac083137a8f) · [Verification register](notation-verification.csv)

## 0. Required reading before the first edit

**Read the entire [user guide](NotationFirst.md) first.** Then read the checked-out docs/Language.md §§2.5, 5, 8.5–8.15 and 11, docs/CompositionPlan.md, docs/HigherOrderPlan.md, docs/CandleReusePlan.md, docs/Verification.md and docs/Catalog.md. Inspect any local instructions before editing. The user guide states the mathematical intent. Language.md determines which syntax the current release accepts. Resolve disagreements with a failing or passing fixture and update the documentation accordingly.

Before implementation, put a short design note in the work log answering these questions with concrete examples from the guide.

1. Why can two local optima give cost 10 while the same costs assembled into one problem give 4? Which object owns the shared constraint?
2. How can the total CFD flux error vanish while both cells are wrong? Which IDs and orientation convention reconstruct the balance?
3. Why can a categorical expression vanish during translation while a published pattern still needs persistent identity?
4. Which distinctions must survive expansion of Linear(W,b)(x)? What happens if a parameter is tied across occurrences?
5. Which example is already supported verbatim? Which proposed form is ambiguous? What prior service or compiler pass will you reuse?

Provide the answers with the first change. No separate approval is needed for routine implementation. If an artifact is missing, retrieve it from the supplied handoff before inventing a substitute.

### Why there is another plan

The prior plan solved a question of architecture. It separated numerical providers, model composition, object references and storage. The new question is whether a domain expert can write and revise the problem without translating it mentally into software objects. A terse notation can still encode the wrong mathematics. The highest-risk error is a plausible number from the wrong interpretation.

Our first acceptance target is therefore a short mathematical source whose meaning can be explained, inspected, expanded, persisted, solved and independently falsified. A new keyword is justified only by a specific user task that remains awkward or ambiguous. Do not copy the class hierarchy of a numerical library into the language.

### What changes in the backlog

| Prior decision | Current instruction |
|---|---|
| P1 formal operator and residual example previously pending | [eb67864](https://github.com/moqui-industrial/moqui-math/commit/eb6786424a89033261b7b4bc3d802768c8db4b36) and [b363c71](https://github.com/moqui-industrial/moqui-math/commit/b363c71dcdb6a2fbeb11331c45024ac083137a8f) introduced local and stored formals and first arrow notation. Regress before extending. Preserve prior MC04, MC05 and MC08 evidence without overclaiming full coverage. |
| General category orchestration | Keep separate from §11.14 local arrow rewriting. The former needs durable roles and actual realizations. The latter can produce the same records as a formula. |
| Independent models connected by symbols | Keep §11.7 for solved outputs. Add joint assembly of unsolved contributions separately. Never silently turn a model connection into an algebraic equation. |
| CFD example originally focused on a future external solver | Begin with native mesh incidence, a finite-volume residual check and existing FEM support. Preserve the external OpenFOAM proof as a later independent qualification. |
| G3bis, G4 reuse, catalog, CategoryObject and article pipeline | Remain active. Use them as regression surfaces. Preserve earlier MC01–MC63. This register adds notation-specific cases. |
| New notation for every domain | Prioritize a small shared semantic vocabulary. Unsupported domain features remain documented experiments with explicit gates. |

## 1. Baseline, ownership and evidence

Use an isolated PostgreSQL instance and artifact directory. Keep unrelated work and generated files out of the change. Record effective commit, framework revision, binary age, compiler version, Cargo feature tree, DB profile, enabled providers and worker status. Capture errors during seed loading independently of suite totals.

```sh
git status --short --branch
git rev-parse HEAD
git log -5 --oneline
git grep -n -E 'TtOperatorFormal|M040|M041|MmdpTestFunction|TtFieldGradient'
git grep -n -E 'sourceMap|read_math_model|MathModelConnection|MeshKCellIncidence'
git grep -n -E 'MathVocabulary|MATH_MODEL_RUN|MATH_MODEL_EDIT|MATH_CATALOG_'
```

From the MR Moqui root verify the CLI and the spec names installed in that checkout. Capture the exact commands actually used. Do not invoke a fresh-database command against a shared installation.

```sh
./moq check runtime/components/addon/moqui-math
./moq test moqui-math --spec MathComposition,MathCatalog --db fresh
./moq test moqui-math --db fresh
```

Run the Rust language and engine suites through the actual workspace manifests, including formals, fixtures, canonical records and diagnostics. Run worker and server regressions. Use a provider-minimal build and the normal build. Pin locale, numeric formatting and fixture order. Reproduce earlier authorization and concurrency cases if modifying shared paths. An unavailable solver or GPU is NOT RUN for that path.

### 1.1 Map existing compiler passes before changing a grammar rule

| Inspect in [crates/math-lang/src](https://github.com/moqui-industrial/moqui-math/tree/b363c71dcdb6a2fbeb11331c45024ac083137a8f/crates/math-lang/src) | Responsibility and specific question |
|---|---|
| lexer.rs, notation.rs | Preserve Unicode roles and source spans. Follow read before parsing and unfold after parsing. Which visual forms already normalize correctly? |
| ast.rs, parser.rs | Record syntactic distinctions that would otherwise be lost. Does the AST distinguish a function signature from a value and an index from a power? |
| compose.rs and compose/arrows | Reuse hygienic occurrence expansion and arrow application. Can the proposed abbreviation lower here without a new runtime representation? |
| resolve.rs, types.rs, forms.rs | Resolve lexical names, units, domains and field roles. Reuse weak-form handling before inventing new integral nodes. |
| lower.rs, emit.rs, ids.rs | Preserve ownership, shared keys, input roles and deterministic emission. Test readback from records independently. |
| diag.rs, vocab.rs, catalog.rs | Reuse codes, localized notes, database vocabulary and offline tooling. Never duplicate the alias list in a screen. |

Trace one accepted source and one rejected source across the actual call chain. Do not infer the order of every pass from the table. Include a short mapping from changed grammar rule to downstream phase, fixture name and service.

## 2. Use MR Moqui at the proper layer

The service namespace is `moqui.math.MathServices`. Inspect [MathServices.xml](https://github.com/moqui-industrial/moqui-math/blob/b363c71dcdb6a2fbeb11331c45024ac083137a8f/service/moqui/math/MathServices.xml) and actual Rust/JS implementations. Call the existing services through the framework with the effective user. Use internal Rust APIs for pure compiler work. Never issue an entity read per token or recursively call the service layer for each AST node.

| User operation | Existing mechanism | Required reuse |
|---|---|---|
| Check a draft | check#Math | Return valid and localized diagnostics with file, line, column and notes. No persistence or numerical execution. |
| Compare vocabulary | compare#MathVocabulary | Inspect same and differences. Verify extension-supplied aliases in DB and explicit offline vocabulary separately. |
| Inspect translation | translate#Math | Reuse xmlText, sourceMap, defs and models. Keep deterministic XML available even when no computational provider is installed. |
| Dry run the translation | load#Math with persist=false | Inspect canonical form and IDs without writes. Do not assume it solves the model. |
| Store a definition | load#Math with persist=true | Use transaction and supported replace policy. Preserve approved closures and existing permissions. |
| Verify durable meaning | read#MathModel | Compare canonical closure and xmlText to the load result. Use a concrete instance for this service. Test a template alone through a new binding after restart. |
| Select capabilities | get#ProviderStatus | Inspect engines, capabilities, worker and method mapping. Availability is execution metadata. |
| Evaluate | run#MathModel | Compare results, status, engine and diagnostics. Verify ephemeral source versus stored ID behavior. |
| Evaluate one operation | run#Transformation | Reuse only where its current operand contract applies. Check its separate persist semantics. |
| Numerical workflow | run#ConnectedMathModels | Use only for already computed outputs, preserving existing type, unit, source-completion and run-tree checks. |
| Inspect a design | get#MathModelDefComposition, get#MathPatternImplementations | Show actual occurrence roles and implementation relationships at a common asOf. |
| Curate and release | store#MathModelDefComposition, update#MathModelDefStatus | Use lifecycle rules and temporal checks. Avoid direct mutations from UI or imports that evade service rules. |
| Find reusable definitions | get#MathCatalogRoots, get#MathCategoryChildren, find#MathModelDefsByCategory, get#MathModelDefCategories, validate#MathCatalog | Reuse search, pagination, permissions and temporal semantics. Use existing category store/close services for curation. |
| Graph checks | get#GraphStructure, get#GraphMatrix, find#GraphPath | Request incidence and capture the returned vertex and edge order. Compare a shortest path using the same weighted graph and convention. |
| Empirical curves | evaluate#ApproximatedFunction, derive#ApproximatedFunction, integrate#ApproximatedFunction, smooth#ApproximatedFunction | Reuse numerical sample services for sampled data. Keep symbolic rules in Transformation and source expressions. |

### 2.1 Resolve one concrete documentation conflict

At review time the XML description of load#Math mentions reading a stored source from dbresource, while Language §§11.4 and 11.11 describe loading owned entity records. In a disposable database save a template, verify its closure, restart with the source unavailable to the reader and instantiate it. Repeat for a stored formal. Trace actual reads. If the record path works, correct stale prose. If it fails, isolate the missing relation, preserve legacy behavior under an explicit compatibility rule and add a failing regression before changing code. Never remove user source files to perform this test.

### 2.2 One optional extension for notation inspection

First derive the reading view from translate#Math and sourceMap. Where expansion loses binder scope, inferred role or source-to-many-node correspondence, expose an optional compiler explanation through the existing service contract if compatible. Consider a separate read-only service only when existing behavior cannot be kept stable. The following is proposed response content, not a current API.

```json
{
  "symbol": "x",
  "role": "decision",
  "domain": "nonnegative real",
  "axes": ["R"],
  "cardinality": 4,
  "boundBy": "RouteTransport objective",
  "usedBy": ["Supply", "Demand", "Limit"],
  "deferredChecks": []
}
```

Add the actual source span, qualified occurrence, original and normalized notation, parameter identity if applicable, and references to emitted records visible to that user. Never print a restricted value to explain its type. Mark an unresolved dimension unknown. A one-way source map alone cannot recover the author’s exact spelling after expansion. Preserve that distinction between semantic round trip and source preservation.

## 3. N1 · Fix the meaning of symbols before shortening the notation

### Why

Research on identifier disambiguation shows the importance of local structure. In this language the same glyph may identify a declared value, a special constant, an index or an operation. Unchecked inference can silently change a correct numerical program. Most of the notation machinery already exists.

### Steps

1. Build a corpus from existing .math fixtures. For each new shorthand keep a paper statement, explicit source, abbreviated source, expected typed form, canonical records, one hand value and a nearby incorrect source. Label examples by accepted, proposed or intentionally rejected.
2. Describe every new form using a small grammar rule, precedence, scope, permitted shadowing, shape constraints, lowering target, source mapping and counterexample. Compare with Language §2.5 before adding tokens. Keep current valid forms compatible.
3. Classify `≔` definitions, `=` in equations, comparisons, declarations, named settings and instance bindings by grammar context. An equation inside a problem contributes a relation. It does not silently assign a new value or execute a solver. Unknown ambiguity produces a localized diagnostic with explicit alternatives.
4. Exercise Unicode and supported ASCII spellings. Test minus versus hyphen, single identifiers versus implicit multiplication, a declared e or i versus constants, subscript versus identifier, superscript layer versus power and unit exponents. Use the existing lexical convention. Never globally fold mathematical characters before tokenization.
5. Test `×` as a product of sets, a cross product of vectors and a product of arrows. Test `n` as a local name versus a boundary normal, and `2 m` as a unit expression versus a multiplication with an explicit operator. Show the resolved interpretation in the reading view.
6. Retain free and bound index identity. Check nested sums, accidental rebinding, dead constraints from empty neighborhoods and deterministic tuple ordering. Different axes of the same length need an intentional matching rule. Preserve already accepted positional operations, and emit the semantic distinction only where declared or provable.
7. For invalid input preserve the original error location even when a short form expands to many nodes. Include an expansion trace for a nested formal. Test localization with at least the existing English and Italian messages. Keep a single authoritative parser for CLI, service and editor.

**Exit.** Existing sources preserve canonical semantics and errors unless an intentional correction has a documented migration. No alias change can turn an unambiguous old source into a silently different model.

## 4. N2 · Specialization without programming ceremony

### Why

A mathematician distinguishes parameters that select a map from arguments of that map. The compiler already supports operator formals. The goal is to make the readable short form an optional spelling of existing semantics.

1. Re-run the exact residual, stored-component and arrow tests from §§11.13–11.14. Confirm the present restrictions on unary arguments, pair-valued results, use of names or numbers and ambiguous input/output inference. Preserve the M040 and M041 distinctions where defined.
2. Prototype `Linear(W,b)(x)` only when an explicit declaration establishes two parameter groups. Check value, alias and application contexts separately. Desugar the first group to a named specialization with bound parameters and the last group to application. Keep an explicit alias or port binding as the escape hatch. Do not infer currying merely from juxtaposition.
3. Permit `Residual(L)(x)` when L has the required unary signature. Expand through existing bindings and arrow composition. Reject missing formals, multiple matching input ports, incompatible units and recursive definitions. Keep higher-order values at compile time in the first version.
4. If introducing compound arguments into `duplicate`, first bind the argument to one temporary symbol with a stable source span. Use an instrumented expensive operation or a seeded sample to prove a single evaluation. Preserve the current rejection until that proof passes.
5. Distinguish shared template, shared weight and shared mutable state. Test two occurrences of one linear definition with equal but independent values. Then explicitly tie the weights while keeping recurrent states separate. A tied update must be applied once.
6. Retain §11.14 as local notation without compulsory persisted category entities. For a published diagram retain the explicit category, object, arrow and realization records via the previous composition plan. The query “which implementation filled this role?” must remain answerable when requested.

**Checks.** With W = diag(2,3), b = (1,−1), x = (1,2), L(x) = (3,5) and Residual(L)(x) = (4,7). Also retain the original bias-free output (3,8). Compare the explicit form, proposed abbreviation and typed diagram. Test a rejected substitution before device opening.
## 5. N3 · Compose a mathematical problem before solving it

### First proof on real fixtures

Begin with guide §4. Verify route_transport.math from the checked-out tree. Translate it and inspect the actual §8.5 representation including TtMinimize, the DecisionVars, VarBounds and VariableDomain records where applicable, the TpConstraint role and source symbols. Record which fields carry a decision domain versus a supplied parameter. Preserve H14 cases in the current tests where applicable. Do not bind correctness to the spelling of generated IDs.

1. Enumerate R independently of the compiler. Expect four variables, two supply inequalities, three demand equalities and four route limits before presolve. If bounds have been folded, explain the equivalent count. Map the six-cell limit table by key. Deliberately permute the tuple order alongside its data.
2. Assert (20,10,15,25) by key, effective costs (6,8,6,4), total 390 and slack 10 for P2. Reduce only the P2→C2 cap to 14. Demand C1 already consumes 20 of P1's 30. C2 then needs 11 from P1. Require infeasibility or a documented solver limitation. Do not report an optimum from a last iterate.
3. For shortest_path.math compare the restricted sums with a separately built incidence matrix. Inspect get#GraphMatrix, edge IDs, weight selection, vertex ordering and orientation. Adapt an opposite sign convention explicitly. The path s→b→a→t has weight 1+2+5=8. Check flow conservation and objective as well as the chosen arcs. An adjacency matrix is not an incidence matrix.
4. Maximize x under 0 ≤ x ≤ 1.5 over reals and then integers. Require 1.5 and 1 respectively or reject an unsupported integer backend. Separate an unrecognized convex form from a proof of nonconvexity. Do not silently relax integrality.

### Joint assembly contract

Start with two open expressions A(x)=4(1−x) and B(y)=10(1−y). Bind both to the same parent that owns x,y in [0,1], the shared capacity x+y≤1 and the single objective A+B. Get an explicit working source first. A regular macro may already suffice for all expression contributions. Add a constrained fragment only when a test needs reusable local relations.

1. Define exported symbols, formal data and local unknowns. Expand occurrences hygienically in the parent before generating decision columns. Reuse an unknown only through an explicit shared binding. Record each row's occurrence path, local label and original span.
2. Assemble all constraints and the requested objective once. Keep units consistent. Reject conflicting bounds, dangling decisions, two competing root objectives or incompatible objective units with a source-level explanation. Use explicit weights or another declared aggregation for multiple costs. Do not implement a default blend.
3. Compare canonical problem data by named columns and rows before solver presolve. Record signs, constants, units, bounds, domains and sparse coefficients. Substituting x=y=0 must give 14, catching lost constants even when the optimum's position is unchanged.
4. Count solver invocations at the provider boundary. Joint assembly submits one problem. The optimum is (0,1) and 4. A separate greedy workflow gives (1,0) and 10. Two independent solves give (1,1) with infeasible capacity. Test all three. Calling run#ConnectedMathModels is appropriate only for the intentionally sequential scenario.
5. Express the same joint problem using typed interfaces only if they can represent open contributions. A morphism that returns an already solved value cannot serve this role. Keep open interfaces local to the compiler if the final entity records express the entire assembled problem. Document any lost information before proposing a schema extension.

**Exit.** After reload without the original source, the same root problem is solved with the same feasible set, objective and occurrence provenance. Reordering the fragments must not change the result. Add a degenerate case and test feasibility and objective instead of requiring a particular optimal vector.

## 6. N4 · Mesh balance, weak form and CFD

### 6.1 Discrete first

Use two unit cells and three oriented faces. Start with plain matrices and vectors. Then reconstruct the same calculation using MeshKCellIncidence. Read higherCellId, lowerCellId and the orientation encoding from actual records. Verify how the text indicator maps to signs. Document if an adapter is needed. Verify face membership, dimension, incident-cell count for this manifold fixture and boundary labels. Do not impose this fixture's topology on all meshes.

| Input | Expected |
|---|---|
| B rows (−1,1,0) and (0,−1,1), F=(2,2,2) | BF=(0,0) |
| Change only middle F to 2.25 | BF=(0.25,−0.25). Global sum zero |
| Reverse middle column and corresponding flux | Same residuals |
| Reverse only middle column from initial state | (−4,4). The local check must fail |
| Flux density 2, area 3 | Integrated rate 6. Input rate 6 stays 6 |
| First cell storage rate +0.5 and integrated source +0.75 with perturbed flux | First residual 0 using storage + outward flux − source |

Trace face keys through a shuffled mesh. Check dimensional consistency including time step, cell volume, source density and face area. Reject an unknown orientation and a missing boundary assignment when required. Provide the offending face key and the corresponding formula location.

### 6.2 Verify the native weak form independently

Read §8.15 and trace HeatedPlate through forms.rs and the provider. Locate TtFunctionSpace, TtDomainIntegral, TtFieldValue, TtFieldGradient, TtBoundaryNormal, MmdpTestFunction, MmdpBcDirichlet and MmdpRegion where implemented. Identify what the stored closure retains about trial field, test field, space, region, normal and boundary. Check the derivative order and quadrature explicitly.

Use −u″=2 on [0,1] with homogeneous endpoints. The analytical solution x(1−x) is the independent oracle. For linear conforming elements on two equal intervals with exact integration the midpoint is 1/4. The value interpolated at 1/4 is 1/8 versus the exact 3/16. On four intervals the maximum interpolation error drops from 1/16 to 1/64. A conforming quadratic basis with sufficient quadrature reproduces the polynomial up to solver tolerance. Report unsupported element families separately. A correct midpoint alone cannot qualify this test.

Use a separate sign fixture u=x, k=1, zero source and u(0)=0. The right outward heat flux q=−k∇u·n equals −1. A convention specifying k∇u·n takes +1. Derive the weak boundary term and inspect the provider convention before documenting the sign. Include a reversed sign failure. Check test functions vanish on essential boundaries.

### 6.3 Gate larger demonstrations

For Stokes, specify the boundary conditions, admissible velocity-pressure pair, gauge when pressure is free up to a constant, continuity residual and acceptable error on a manufactured solution. Test invariance of the pressure gradient to an additive constant in that case. Reject an unexplained singular solve. For transient problems, separate nonlinear iteration from physical time. Keep this track experimental until a real provider qualifies.

For an external simulation followed by a learned correction, pin mesh, patch labels, coordinate frame, physical time, field association, units, dtype and ordering. Use a named transfer when moving between meshes. Verify a known constant field survives that transfer. Run a small deterministic substitute first. Label it as a contract test. Require executable version, actual case, residual logs and independent conservation evidence before claiming OpenFOAM execution. Block differentiation through an opaque stage without a declared derivative implementation. Training the downstream correction on saved fields remains possible.

## 7. N5 · Physical interconnection and implicit dynamics

A connector states what two physical subsystems must agree on. Either end can be the source of a measurement. A directed dependency is often known only after assembling the equations.

1. Write explicit balances for the guide §6 junction first. Use a common temperature and flows into the node. Verify 2(100−T)+1(40−T)=0 gives T=80 with +40 and −40. Use consistent temperature differences and conductance units.
2. Propose connector syntax only if repeated examples justify it. Group connected endpoints transitively. Emit independent potential equalities and one signed balance per connection set. A three-way connection must avoid pairwise zero-flow equations. Check permutation and duplicate-link invariance.
3. Keep equation incidence separate from the directed graph used for evaluation. A closed physical loop is admissible in an implicit system. A cycle of macro expansion remains an error. Classify structural underdetermination and inconsistency where provable. A square system can still be singular.
4. Evaluate residuals for dx/dt=−x+z and x+z=3. At x=1,z=2,dx/dt=1 both residuals vanish. Changing only z to 3 violates both. Require an explicit initialization or rejection policy. Verify a DAE provider's actual capabilities separately from ODE support. Residual evaluation alone qualifies no time integrator.

## 8. N6 · Same notation across control, statistics and learning

### From prediction to control

Use x₁=x₀+u in three contexts. For known x₀=2,u=−1 return 1. For a decision u with bounds [−1,1] minimize x₁²+u²/2. Require u=−1 and J=1.5. Change only the lower limit to −2 and recover −4/3 and J=4/3. In a repeated solve consume a fresh measured x₀. Keep time indices, optimization iteration and run ID distinct. For y≈ax with observations (1,2),(2,5) require a=2.4 and squared error 0.2. Persist the fitted value for a separate forward evaluation. Check a zero design column yields an identifiability diagnostic or a declared minimum-norm convention.

### From terms to observations

Preserve ordinary multiplication in arithmetic. Under an explicit statistical context expand intercept, a, b and their interaction into named columns. For a=2,b=3 the row (1,2,3,6) gives 38 with coefficients (1,2,3,4). Preserve ordering, reference levels and contrasts. Test an unknown level. For a normal observation one standard deviation from the mean at σ=1 verify full negative log likelihood (1+ln(2π))/2. A second test at σ=2 must retain log σ. Reject σ≤0. A likelihood evaluation must not advance a random stream. A simulation must declare its sampling context.

### From a typed block to a network

1. Test equal-length, different-role axes with Q=I₂ and K rows (1,2),(3,4). Unscaled QKᵀ has first row (1,3). QK gives (1,2). Enforce the declared contraction and softmax axis. Use an asymmetric mask. Preserve scale and reject an undefined all-masked row unless semantics are explicitly defined.
2. Re-run TinyBert and TinyGpt in explicit, reusable and supported arrow forms. Compare intermediate values, final result and shared gradient. For y=wx₁+wx₂ at x₁=2,x₂=3, dy/dw=5. Independent weights yield (2,3). Check finite differences and a single update to the tied parameter. Verify identity survives reload.
3. Give two experts constant outputs 2 and 10. Selecting both with weights 0.75 and 0.25 yields 4. Reorder expert IDs and weights together, then separately. A swapped pairing yields 8. Document tie policy, selection axis and dynamic routing. The static component list stays unchanged across inputs.
4. For a denoising step expose time index, conditioning, latent state and random input. Compare one step before an entire schedule. Keep the chosen schedule visible in the mathematical problem. Test reproducibility with an explicit noise tensor across providers.
5. Use existing registered transformations for tokenization or a prepared tensor supplied by MR Moqui. Pin vocabulary, normalization, mask, padding and special tokens. The author can replace an encoder while keeping preprocessing stable. Preserve both Candle and LibTorch provider paths where available. Do not require a developer's class layout, GPU ordinal or transport protocol in .math.


## 9. N7 · Make the model reviewable and repeatable in MR Moqui

### Catalog, authorization and external objects

1. Reuse the MathCatalog screen and existing category services for discovery. Distinguish a category used for browsing from a mathematical Category. A tag never proves that an implementation satisfies a signature. Search by pattern and discipline, inspect a candidate, substitute it in a copy and compare the signatures before any execution.
2. Follow the CategoryObject associations already installed by moqui-compliance. Inspect the actual extensions and seed examples for Product, ProductCategory, Device and AgreementItem before writing an adapter. Keep references in the dependent component. The base math component must install without those addons. Use the complete key for a composite record. Test two items with the same item sequence in different agreements.
3. For the article example resolve only a registered projection under the effective user. Use the Entity Facade and existing service authorization, including restrictions on linked records. No extra privileged reads to supply previews. A denied source must not appear through an explanation, cache, source map or run log. Check MATH_MODEL_RUN and MATH_MODEL_EDIT separately from MATH_CATALOG_VIEW and MATH_CATALOG_EDIT. Do not silently add an object ACL scheme.
4. Distinguish an operation implemented by a Transformation from a separately authorized service morphism. Do not let an author introduce arbitrary service names, JS, query code or new entity definitions. A stored template uses the same authorization path as an inline composition.
5. Present a single asOf across definitions, links, search and implementations. Test millisecond boundaries and concurrent edits. Retain the selected revision, occurrence, binding and weight identity for a released composition. Confirm how the installed lifecycle treats drafts, replacements and approvals. If it permits a released parent to drift to a draft child, add a release check for the executable closure and a migration report. Keep exploratory drafts usable.

### Persistence and failure

| Case | Expected observation |
|---|---|
| check, translation and load with persist=false | No persistent mathematical artifacts or run. Count by test namespace before and after |
| run from ephemeral text with persistence disabled | No durable model or MathModelRun. Inspect temporary work separately from framework operational logs |
| run from a stored MathModel ID | Confirm documented run recording even when source persistence is off. Distinguish successful and failed runs |
| load a composed model with persistence enabled | Definition closure and bindings complete in one transaction. Failure injected between parent and final child leaves no partial import |
| Reload in a fresh process | Same semantic closure and input identities with source unavailable. No surprise provider selection based on source text |
| Concurrent replacement during resolution | One coherent version or a clear retryable conflict. No mixture of revisions |
| Long-running job | Pin inputs and revision before submission. Capture outcome and cancellation. Avoid holding a database write lock during numerical work |

Use the framework transaction boundary for resolving and writing the closure. Verify actual isolation with two independent connections and a barrier. A transaction at READ COMMITTED alone does not ensure the same snapshot across statements. Use a supported stable read, coordinated locks or explicit version validation with conflict handling. Do not hand-build a second transaction manager.

Where supported, use ServiceJob and ServiceJobParameter for repeatable background runs and record the real service signature in the work log. Reuse existing job retry and status mechanisms. Never let a retry double-apply a training update. Use ECAs for approved side effects only after confirming commit behavior. Keep accelerator preparation in moqui-device. DeviceRuleSet sets desired configuration and run#DeviceRequest handles messages through its existing orchestration. No DeviceRuleRequest bridge or required math-to-device dependency.

### Human review

Add a read-only explanation action to the smallest suitable existing screen. Show formula, role, bound index domain, units, actual instance, source and expansion on demand. Provide a small link from an invalid row to its original equation. Prefer existing localized messages and MoquiConf.xml settings for operational limits. An analyst should be able to answer “why are there four shipments?” without reading Rust.

Run a small counterbalanced pilot with at least two people per principal domain if available. Use equivalent variants of three tasks, rotating explicit and compact forms and which is seen first. Ask participants to predict a result, modify one assumption, catch a planted error and identify what was shared. Avoid giving away the solution first. Record first-attempt correctness, time to valid change, help requests, wrong-but-accepted models and whether the reader can explain the result. Keep anonymized observations. A small pilot is qualitative evidence. Missing participants mean NOT RUN. Treat a silently changed meaning as a blocker. If readers miss the distinction, revise the explanation or retain the explicit form as the default. Do not claim a usability improvement from character count.

## 10. Delivery sequence and verification loop

| Change | Scope | Stop condition |
|---|---|---|
| A · N0 | Reproducible baseline, answers to §0, source-free reload and vocabulary probes | Cannot distinguish checked-out behavior from proposed syntax |
| B · N1 | Reading view and ambiguous notation tests | Legacy input silently changes or diagnostics lose location |
| C · N2 | Specialization and occurrence identity | A weight or state is unintentionally copied or shared |
| D · N3 | Route and network fixtures, joint assembly and workflow comparison | Numbers match only by relaxing or dropping a constraint |
| E · N4 | Two-cell conservation, native weak form and mesh mapping | Only global balance or one node is verified |
| F · N5/N6 | Small physical, control, statistical and neural examples in separate commits | A provider's unsupported operation is reported as successful |
| G · N7 | Permission, lifecycle, catalog, restart, UI and user pilot | Drift, information disclosure, partial writes or unsupported usability claim |

A–E plus the relevant N7 integration tests are the first release candidate. Do not defer permissions or rollback until G. F is a sequence of domain extensions. A Stokes solver, external CFD integration, distributed training and a complete statistical formula language each need independent evidence. These tracks do not block a verified smaller release unless advertised in it.

For each change, work through this loop.

1. Select the register rows and relevant existing MC cases. Record the repository revisions and effective configuration. Run the unmodified witness. For existing working features keep that evidence.
2. Introduce the smallest controlled fault or missing case. Capture the expected failure and its cause. Revert the fault in the disposable workspace. Never leave failing mutations in a shared branch.
3. Make the smallest change that preserves the explicit spelling. Prefer translation into existing records. Add entities only with an example of information the old schema cannot store and retrieve.
4. Compare paper calculation, expanded source, compact source, emitted records and reloaded results. Only normalize documented incidental fields. Preserve identities, multiplicity, orientation, ordering where meaningful and units. Do not use the same generator to produce the expected and actual data.
5. Check numerical tolerances chosen before execution for the provider and dtype. Use absolute plus relative tolerance and separate feasibility, conservation or boundary tolerances. Reject unexpected NaN and infinity. Keep discrete IDs, masks, counts and domains exact.
6. Restart in a clean process for storage changes. Rerun focused specs, previous regressions, component suite, Rust workspace checks and affected integration suites. Rebuild stale binaries. Verify complete seed loading and clean diffs. Repeat from step 2 for each failure.
7. Update Language.md, the appropriate domain examples, Verification.md and the register in the same change. Supply a one-command reproduction or documented fixture setup, anonymized evidence and explicit limitations. Run the guide examples that claim executable status. Keep proposed notation labeled until it passes.

**Status policy.** Start every row at NOT RUN. Use PASS for a complete match on the named path, FAIL for a mismatch, PARTIAL for split evidence and BLOCKED for a known unmet dependency. Split rows per provider or environment when outcomes differ. A contract rejection can pass a negative test but cannot count as numerical support. Preserve the earlier verification register and cross-reference relevant MC cases in Evidence. The new CSV is a work queue, not evidence that these tests ran.

**End product.** Deliver an independently checkable source, seed XML generated by the real translator, inspected record closure, service request and result, and a nearby incorrect example for each released pattern. Include one short scientific explanation of the change in outcome. The user should be able to choose a different implementation or assumption and tell exactly what changed.

