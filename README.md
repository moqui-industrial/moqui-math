# Moqui Math

[![license](https://img.shields.io/badge/license-CC0%201.0%20Universal-blue.svg)](LICENSE.md)

[Architecture, with two reactors from the equations to the records](docs/Architecture.md) · [Release M1–M8](docs/Release.md) · [Definition ownership, sampled curves and upgrade instructions](docs/DefinitionOwnership.md) · [PCA example](test/math/pca.math)

[Project website](https://moqui-industrial.github.io/moqui-math/) · [All `.math` examples](https://moqui-industrial.github.io/moqui-math/examples.html)

**PLM for mathematical models: the model is the product, with a lifecycle, a change history, and proof.**

When AI reshapes a model on the fly — a network topology, a simulation's mesh, a
controller's law — that change is a decision that should be frozen and validated
*before* it becomes real. Today it lands in a data lake, or at best in a workflow
audit log that records the *action* but not the *model*. This is the structured
space for the model itself.

**A structured space for mathematical models, their evolution, and the proof that they do what they claim — not a data lake.**

Moqui Math is a Moqui Framework component: a relational data model for applied
mathematics. It covers the structures used in industrial automation, scientific
computing, and machine-learning pipelines. On Java Moqui it is that data model
only, with no runtime code. On MR-Moqui it also reads models written in the
`.math` language, stores them, and runs them: a compiler and services in Rust,
pure-Rust engines in the server, and LibTorch in a separate worker process
([MR-Moqui runtime](#mr-moqui-runtime)).

But the entity catalogue is not the point. This is.

## A model in three steps (MR-Moqui)

One formulation, one business scenario, one engine: three separate decisions.

```
definition ProductionPlanning "Linear production planning" : LinearProgram, Optimisation

  let J, I be sets                     % products, machines
  let c, u ∈ ℝ^J,  a ∈ ℝ^{I×J},  b ∈ ℝ^I

  max_{x ∈ ℝ^J, 0 ≤ x ≤ u}  Σ_{j∈J} c_j x_j
  s.t.
    capacity:  Σ_{j∈J} a_{ij} x_j ≤ b_i      ∀ i ∈ I

model production_plan ≔ ProductionPlanning solved by InteriorPoint
  where J = {standard, premium},  I = {machineA, machineB},
        c = (40, 30),  u = (40, 50),  a = [2 1; 1 2],  b = (100, 80)
```

The `definition` is the formulation; the `model` is a scenario (its data, with
`where`) and the method that solves it; the conf's method-engine table picks the
engine of the method (`InteriorPoint` → Clarabel). With the services of
`moqui.math.MathServices`:

1. **Check the formulation**: `check#Math` with the text (or its `location`)
   returns its diagnostics, each at its line and column; none here.
2. **Register the model**: `load#Math` with `persist=true` writes the
   definition, its source (with its hash) and the model to the database.
3. **Run the scenario**: `run#MathModel` with `mathModelId=production_plan`
   runs it as the database has it and records the run: x = (40, 20), objective
   2200. Each run keeps the hash of the source it ran, so a result leads back to
   its exact formulation. Another scenario on the same definition is a file with
   only its `model`; a text with several models runs one with `modelName`.

`test/math/` has more models, from linear algebra to ODEs, constraint
programming and a transformer block.

## Why this exists

Today a mathematical model that *acts on the physical world* — a trajectory
planner driving a robot arm, a controller setpoint, a PINN learning a
thermodynamic process, a CFD field validated against a wind tunnel — leaves
almost no governable trace of **what it was, why it changed, and on what proof
it was allowed to run.**

The numbers end up in one of two bad places:

- a **data lake**: unstructured blobs you hope to make sense of *later*, with AI
  generating them faster than anyone can keep up — semantics reconstructed
  after the fact, if ever; or
- an **MLOps registry**: it versions the artefact (the weights, the file) but
  knows nothing about the physical device that executes it, the specification it
  is supposed to approximate, or the evidence that it stays within tolerance.

Neither records the *fact*. Both leave you, ten years later, holding numbers
nobody can explain.

And "ten years" is not rhetorical. Under the **EU AI Act** (Reg. 2024/1689),
providers of high-risk AI systems must keep technical documentation and
automatically generated logs for **ten years**, demonstrating — with verifiable
evidence, not description — that the system meets its requirements throughout its
lifecycle. Industrial machinery, medical, and other regulated domains carry
parallel obligations. A data lake cannot produce that evidence on demand; an
artefact registry does not know the device or the specification. What the
regulation asks for is precisely a *governed fact with proof attached* — which is
what this model is built to hold.

## What it does instead

Moqui Math treats a model the way accounting treats a transaction.

In a warehouse you can record every stock movement, one event at a time, when
you need full traceability — or post a daily or monthly aggregate when you don't.
Either way you record the **movement that changes the ledger**, never the
intermediate arithmetic of a line total. Thermodynamics and motion are no
different: there is always an event that *changes the system*, and that is the
thing worth keeping.

A data lake refuses this discipline. It keeps everything, unstructured, and
defers meaning forever — and with AI now writing into it faster than any human
can audit, "later" never comes. You are left with petabytes no one can read.
A workflow audit log is the opposite failure: it faithfully records *that* an
agent acted — invocation, tool call, rollback — but not the *model* the action
produced, in typed and validatable form. This model is a third stance: not "save
everything" (you drown), not "log only the action" (you keep the gesture, lose
the object), but **save the fact, structured at the moment of writing**, so its
meaning is known *a priori* and never has to be reconstructed.

You don't journal every intermediate multiplication — you journal the **event
that changes the system** and carries consequences. A rotation matrix recomputed
identically every cycle is a calculation; the moment a model *redefines the
dynamics that govern what happens next* is a fact, and a fact deserves an entry:
who, when, from what state to what state, on what evidence.

And the fact is not only the running model. It is the **whole lifecycle of the
model as a product**: its conception, its prototype, each revision of its
discretization or formulation, and the **change management between releases** —
where a human approval gate, and where required the legal or compliance
department, can sit *between one version and the next* before a model is allowed
into production. The AI Act forbids a system from promoting itself into
production without oversight; here that gate is a native, dated, signed
transition, not an afterthought.

The component supplies the **structured space** for all of this. It does not
decide for you which events are salient — that judgement belongs to the domain
expert (the process engineer, the physicist, the field technician). A colour
shift on a curing salami may be exactly the event one producer records, because
it links colour to water activity to a prediction of how the curing will go;
another producer ignores it. The schema does not need to know in advance. It
guarantees only this: **whatever you choose to record is born with known
semantics, instead of having to be reverse-engineered from a blob.**

Granularity is yours: event-by-event when you need fine traceability, aggregated
when you don't. The schema imposes meaning, not frequency.

## One finite model, three complementary readings

Moqui Math is deliberately a **finite and discrete metamodel**. It does not try
to materialize an infinite set, an infinitesimal, or every point of a continuous
function. It stores finite descriptions of mathematical objects, including
objects whose mathematical interpretation may be infinite or continuous. A
formula, a domain, a discretization, a tensor, a proof obligation, and a sampled
approximation are all finite governed records.

The set-theoretic reading comes from the relational foundation itself:
enumerations are finite sets, entity records are elements, and relationships are
finite relations. The categorical reading adds the external, compositional view:
a `CategoryObject` is characterized by the morphisms connecting it to other
objects, while a `Morphism` declares a black-box contract `f : A → B` independently
of its implementation.

Type theory is included without introducing parallel `Type`, `Term`, `Expression`,
or `Equation` entity hierarchies:

- a mathematical **type** is a `CategoryObject` classified as `CotType`;
- a typing **context** is a `CategoryObject` classified as `CotContext`;
- a **proposition-as-type** and a **universe** use `CotProposition` and
  `CotUniverse`;
- a typed **term** is a `Morphism` classified as `MtTerm`, from its context to
  its result type;
- dependent types can be represented by morphisms classified as
  `MtDisplayMap` in a locally Cartesian-closed category (`CtLCCC`);
- a **type constructor** can be represented by a `Functor` classified as
  `FtTypeConstructor`; and
- a **type judgement** is an exact `Transformation` with purpose
  `TpTypeJudgement`.

This is not a claim that set theory, category theory, and type theory are the
same formal system. It is a practical claim about this data model: their useful
finite descriptions share the same records and relationships, so the database
does not need three overlapping vocabularies for the same object.

## The Math–Device duality

`moqui.math` and `moqui.device` are two faces of one problem. **You cannot run a
model without a device** (CPU, GPU, PLC, edge accelerator); **you cannot
meaningfully describe a device without modelling what it computes.**

The binding entity `DeviceMathModel` (in `moqui-device`) connects the two sides,
so the *same* governance machinery — config history, rule evaluation, audit log,
effective dating — serves a PLC moving a servo and a GPU cluster training a
transformer, unchanged. The only knob that differs is the device type.

This is the part no MLOps tool has, because they all come from the software side
and treat the device as a deployment detail. Here it is co-primary.

## Contract, exact realization, numerical approximation, and proof

The separation that makes this a *lifecycle* system, not just a registry:

- a **`Morphism`** is the abstract function or relation — the black-box contract
  `f : A → B`, independent of how it is computed;
- a **`Transformation`** is an exact, symbolic, algebraic, or relational
  realization of that contract. It may also exist independently inside a
  mathematical model;
- an **`ApproximatedFunction`** is the finite numerical evaluation or
  approximation of a quantitative function, when such an approximation is
  relevant;
- a **`ParametricPath`** specializes that numerical approximation for a
  parameterized path; and
- a **`MathModelRun`** produces the evidence — metrics, and the measured error
  of the implementation or approximation against its declared contract and
  constraints.

`Morphism.serviceName` may bind the abstract contract directly to an
implementation in code. In a fully separated execution model an
`FtExecution` functor instead maps a context-aware semantic morphism to a
reusable target morphism that carries `serviceName`. `Morphism.transformationId`
may bind it to an exact mathematical realization. The semantic morphism
therefore remains independent of both the reusable executable service and the
numerical machinery.

`Transformation` keeps its optional result references to vectors, matrices,
tensors, approximated functions, and parameters because it can be evaluated and
used outside a `MathModel`. A numerical result is not assumed: many categorical,
logical, symbolic, and relational transformations have no matrix or tensor
evaluation at all.

A neural trajectory planner can be bound to the classical planner it
approximates, with its maximum relative error recorded as a dated, versioned
proof of conformance. This is the structure regulated domains need: not a
description of the model, but **verifiable evidence that it does what it must,
within a declared tolerance** — retainable, auditable, intelligible years later.

For outputs that are *not* explainable (an opaque network), the schema records
exactly that. "Explainable / not explainable" becomes a tracked attribute with
consequences, rather than a false post-hoc rationalization.

## Graphs and meshes are not minor state

It is tempting to read `Graph` and `Mesh` as bookkeeping — secondary tables
hanging off the real model. They are the opposite. A graph topology and a mesh
discretization *are the decision*: the exact thing an AI will increasingly change
**at runtime, on your behalf**, reshaping the model while it runs.

Consider an SDN network controller. An AI decides, on the fly, how to rewire the
routing graph between routers — adding a path, isolating a node, changing the
topology to absorb a failure or a traffic surge. That new graph is not telemetry.
It is a control decision with consequences, made faster than any operator could
review it. Agent-driven network operations already log *that* the agent acted,
with audit and rollback — but the *candidate graph itself*, frozen and validated
against constraints **before** it goes live (exactly what a network digital twin
needs to simulate the next state before deployment), is a typed model object, not
a workflow event. *Who changed the topology, when, from what graph to what graph,
on what evidence, and under whose authority* is the fact that must survive — the
same way a remesh that changes a simulation's discretization, or a model that
re-selects its own structure mid-run, is a decision and not a side effect.

When the AI changes the graph or the mesh, it is changing the model. This is
where that change becomes a recorded, governable fact instead of an unexplained
reconfiguration.

## Why it is the future of Model Lifecycle Management

With PID control, a historian was enough. With learned models — PINNs, neural
planners that adapt to real evolution — the model itself becomes an object with
state, versions, and proof obligations. It stops being a log line and starts
being a transaction.

MLM today is artefact versioning. What's missing — and what this provides — is
the model as a **governed fact**, joined to the physical device that runs it and
to the evidence that licenses it to run. That space does not exist elsewhere.
Moqui Math is built on a stable, sedimented universal data model (Silverston via
OFBiz/Moqui), so its stability comes from the structure it attaches to, not from
the churn of any release cycle.

It records the fact, and only the fact. Not everything (you drown), not nothing
(the blob you rightly distrust) — the structured space in between.

---

## Contents

| Domain | Entities |
|---|---|
| Parameters / Variables | `ParameterDef`, `Parameter`, `ParameterLog` |
| Linear Algebra | `Vector`, `VectorComponent`, `Matrix`, `MatrixComponent` |
| Tensors | `Tensor`, `TensorAxis`, `TensorElement`, `TensorContent` |
| Tensor operations | `MatrixDecomposition`, `TensorDecomposition`, `TensorDecompositionFactor`, slices, extractions |
| Coordinate Systems | `CoordinateSystem`, `CoordinateSystemBaseVector`, `CoordinateSystemMetric`, `CoordinateSystemTransformation` |
| Transformations | `Transformation`, `TransformationOperand`, `DiagonalExtraction`, `TriangularExtraction`, `BandExtraction`, `BlockMatrixExtraction`, `NormResult` |
| Equations and predicates | Recursive `Transformation` expressions, typed/scalar operands, equality, inequality, membership, constraints, and predicates |
| Approximated Functions | `ApproximatedFunction`, `ApproximatedFunctionSample` ([calculus on samples](docs/SampledFunctions.md)) |
| Mathematical Models | `MathModelDef`, `MathModelDefIdentification`, `MathModelDefContent`, `MathModel`, `MathModelRun`, `MathModelEvent`, `MathModelPerf`, `MathModelData` |
| Graph Theory | `Graph`, `GraphVertex`, `GraphEdge`, `GraphContent` ([algorithms](docs/Graphs.md)) |
| Finite-Element Mesh | `Mesh`, `MeshContent`, `MeshQuality`, `MeshKCell`, `MeshKCellVertex`, `MeshKCellEdge`, `MeshKCellIncidence`, `MeshGroup`, `MeshGroupMember` |
| Trajectories | `ParametricPath`, `ParametricPathPoint`, `ParametricPathContent`, `ParametricPathEvent`, `Trajectory`, `TrajectoryPoint`, `TrajectoryPointRun`, `TrajectoryRun`, `TrajectoryStats` |
| Category Theory | `Category`, `CategoryObject`, `Morphism`, `MorphismComposition`, `MorphismCompositionComponent`, `MorphismParameterBinding`, `Functor`, `FunctorObjectMapping`, `FunctorMorphismMapping`, `NaturalTransformation`, `NaturalTransformationComponent`, `NaturalTransformationComposition` |
| Type Theory | Types and contexts as `CategoryObject`; typed terms as `Morphism`; declarations through `ParameterDef`; judgements and propositions through `Transformation` |

### Equations and finite expression graphs

Equations do not require a separate `Equation` entity. A `Transformation` with
purpose `TpEquation`, `TpConstraint`, or `TpPredicate` represents the root of an
exact expression. `TransformationOperand` can reference vectors, matrices,
tensors, enumerations, parameters, or another `Transformation`. Recursive
transformation operands therefore form a finite expression graph rather than an
opaque formula stored as text. Applications that require a DAG must enforce
acyclicity when creating or validating the graph.

Relational transformation types cover equality, inequality, ordering, and set
or type membership. `resultParameterId` supports scalar, symbolic, enumerative,
or Boolean results alongside the existing vector, matrix, tensor, and numerical
function results.

### Inspection views

The model includes views that expose shared interpretation without adding
storage entities. `ParameterDetail` and `ParameterLogDetail` combine parameter
values with their definitions, while `MorphismDetail`,
`MorphismCompositionComponentDetail`, and `MorphismParameterBindingDetail`
expose executable categorical structures. Linear algebra and tensor views such
as `MatrixAndComponent`, `MatrixTrace`, `TensorAndElement`, and the tensor
reshape/flip views provide queryable projections of stored values.

### Executable categorical pipelines

An executable atomic `Morphism` may bind its abstract arrow directly to a Moqui
service through `serviceName`, or an `FtExecution` functor may map it to a
separate catalog morphism carrying that service binding. The latter distinguishes
a reusable computational capability from each context-aware use of it: two
semantic morphisms with different domains and codomains may share one target
service implementation. A `MorphismComposition` reuses the same `morphismId`
and orders its factors through `MorphismCompositionComponent.sequenceNum`.

A `MorphismCompositionComponent` row is one *occurrence* of a Morphism in that
word, not the Morphism itself. A composite denotes a path in the free category,
which is a list rather than a set, so the same Morphism may legitimately be
traversed at more than one position (`f o g o f`).

An occurrence is identified relative to its composite, so the entity follows the
ordinary Moqui ordered-child shape of `OrderItem` and `ShipmentPackage`:

```text
MorphismCompositionComponent PK = (morphismId, componentSeqId)
```

`componentSeqId` is a secondary sequenced key. `setSequencedIdSecondary()` and
`create#moqui.math.ct.MorphismCompositionComponent` assign it per `morphismId`,
padded to `sequence-secondary-padded-length`, so an author never has to invent
one. It is stable for the life of the occurrence.

`sequenceNum` carries the position and may be renumbered without changing
identity. The unique index `MORPHCOMP_SEQ_UNIQ` on (`morphismId`, `sequenceNum`)
keeps the order of the word total, so no two occurrences can claim the same
position and the compiled word stays deterministic.
Composition components carry no operational purpose: diagnostics, waiting,
effects, and state changes are semantics of the selected morphisms themselves.

For an executable `CotSpecification` or `CotOperationalState`, the state
predicate is not stored in `CategoryObject.description`; that field is human
documentation only. The executable witness is the object's identity Morphism
`id_P : P -> P`. An identity may itself have a `MorphismComposition`, so a
state can be recognized by an ordered, fail-closed composition of pure
diagnostic Morphisms. The harness discovers the unique non-component `MtId`
endomorphism for `P`, evaluates it before or after a business Morphism as
appropriate, and rejects ambiguous or effectful identity implementations.

This operational convention is a finite runtime interpretation, not a claim
that a failing computation is an ordinary total categorical identity. More
formally, the check behaves as a restriction identity: it leaves an admitted
snapshot unchanged and is undefined for a snapshot outside `P`. When the full
categorical construction is needed, `SubobjectClassifier` and
`SubobjectClassification` represent the subobject inclusion, characteristic
Morphism, truth arrow, and pullback witness explicitly. `UniversalConstruction`
represents finite products/pullbacks and other composite refinements without a
second predicate-expression entity hierarchy.

Service input/output definitions are not duplicated in this model. Moqui
`ServiceDefinition`, `EntityDefinition`, view-entity metadata, and XSD remain the
operational type authority. Same-name values flow by convention. Add a
`MorphismParameterBinding` only for a literal, context alias/path, or explicit
output-to-input mapping that violates the convention.

`Parameter` records attached to a morphism are reserved for conventional
execution configuration. The supplied `async` and `distribute` definitions
apply only to independent root morphisms or root compositions; every individual
composition remains strictly sequential.

### Tensor storage

The `Tensor` entity keeps the **semantics** (axes with purpose and unit of
measure, coordinate system, lineage, proof) in the relational model and the
**bytes** in a backend chosen via `storageTypeEnumId` and `TensorContent`:
row-per-element, JSON/BLOB array fields, or external files (NumPy `.npy`, Zarr,
Safetensors, Apache Arrow IPC, HDF5, Parquet, TileDB, PyTorch `.pt`). Sparse
formats include COO, CSR, CSC, BSR, BSC. The opaque payload stays out; the
meaning stays in.

### Mathematical Models

The metamodel separates algorithmic definitions from execution instances and runtime artifacts:

- **`MathModelDef`**: Carries the algorithmic specification, PLM lifecycle (Draft → Approved → Production → Retired), and external-registry identification (Hugging Face ID, OpenAI model name, MLflow registered model ID, etc.).
- **`MathModel`**: Concrete instance of the computational model, bound to optional domain discretization (`Graph`, `Mesh`), parameters, and lifecycle state machines (`statusId`, `statusFlowId`).
- **`MathModelData`**: Data binding table linking the concrete mathematical entities (`Tensor`, `Matrix`, `Vector`, `MeshKCell`, `GraphVertex`, etc.) and the optional transformation or approximated function used by the model.
- **`MathModelRun`**: Tracks training, eval, or inference runs with status flows, metrics, events, and performance records (`MathModelPerf`).

### Java ecosystem: Mathematical DSL & Fluent API Alignment

The relational model is reflected 1:1 into the JVM via **Groovy Math** (`groovy-math`), providing a declarative DSL and type-safe Fluent API that directly correspond to the underlying entity definitions:

| Relational Metamodel Entity | Role / Shape | Declarative DSL / Fluent API | Key Mappings |
| :--- | :--- | :--- | :--- |
| `moqui.math.Matrix` | Linear transformation operator | `matrix('A', rows: 2, cols: 3)` | `domainSpaceEnumId`, `codomainSpaceEnumId`, `componentArray` |
| `moqui.math.Vector` | State or coordinate vector | `vector('x', size: 3)` | `vectorSpaceEnumId`, `coordinateSystemId`, `componentArray` |
| `moqui.math.Tensor` | Multi-dimensional array | `tensor('T', rank: 3, shape: [10, 10, 10])` | `dataTypeEnumId`, `deviceEnumId`, `shape`, `rank` |
| `moqui.math.Transformation` | Root operation / morphism | `transformation('Op') { ... }` | `transformationTypeEnumId`, `resultMatrixId`, `resultVectorId` |
| `moqui.math.TransformationOperand` | Inputs to transformations | `leftMatrix 'A'`, `operandVector 'x'` | `operandTypeEnumId`, `operandMatrixId`, `operandIndex` |
| `moqui.math.MatrixDecomposition` | Satellite entity (shared PK) | `matrixDecomposition('Svd') { ... }` | `leftMatrixId`, `diagMatrixId`, `rightMatrixId`, `rankApproximation` |
| `moqui.math.DiagonalExtraction` | Satellite entity (shared PK) | `diagonalExtraction('Diag') { ... }` | `axis1`, `axis2`, `axisOffset` |
| `moqui.math.TriangularExtraction` | Satellite entity (shared PK) | `triangularExtraction('Tri') { ... }` | `extractionTypeEnumId`, `extractionOffset` |
| `moqui.math.BandExtraction` | Satellite entity (shared PK) | `bandExtraction('Band') { ... }` | `lowerBand`, `upperBand` |
| `moqui.math.BlockMatrixExtraction` | Satellite entity (shared PK) | `blockMatrixExtraction('Block') { ... }` | `startRowBlock`, `endRowBlock`, `startColBlock`, `endColBlock` |
| `moqui.math.NormResult` | Satellite entity (shared PK) | `normResult('Norm') { ... }` | `domainEnumId`, `orderEnumId`, `normValue` |
| `moqui.math.TensorDecomposition` | Satellite entity (shared PK) | `tensorDecomposition('Tucker') { ... }` | `decompositionMethodEnumId`, `coreTensorId`, `sourceTensorId` |
| `moqui.math.CoordinateSystemTransformation` | Satellite entity (shared PK) | `coordinateSystemTransformation('Frame')` | `sourceCoordinateSystemId`, `targetCoordinateSystemId`, `matrixId` |
| `moqui.math.MathModelDef` | Routing template / PLM | `modelDef('PipelineDef') { ... }` | `modelTypeEnumId`, `usageContextEnumId` |
| `moqui.math.MathModel` | Concrete model instance | `model('ModelInstance') { ... }` | `solvingMethodEnumId`, `statusId`, `statusFlowId` |

### Architectural Taxonomy: Code Roles and Category-Theoretic Orchestration

The metamodel explicitly classifies executable logic across three distinct tiers of abstraction, state, and governance:

| Construct / Metamodel Entity | Code Nature & Role | Level of Abstraction | State | Parameterization | Execution Engine |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`MathModelDefContent`** / `TensorContent` | **Macro Models & Complex Systems** (LLM checkpoints, Python/Julia scripts, OpenFOAM CFD meshes, complete pipelines) | **Macro** (entire model or simulation/inference workflow) | Typically **Stateful** (weights resident in native memory, KV caches, geometric meshes) | External configuration, checkpoint URIs, env | External runtimes or native C/C++ libraries (LibTorch, OpenXLA Panama FFM) |
| **`Morphism`** (`serviceName`) | **Enterprise Service Layer & Custom Functions** (Moqui/Java/Kotlin services, category state transitions, microservices, MCP tools) | **Meso** (reusable functional fragments $f: A \to B$, business logic or IO) | **Stateless** / Transactional | `MorphismParameterBinding` (`parameterName`, `contextPath`, `literalValue`, upstream morphism outputs) | Moqui ExecutionContext (`ec.service.sync().name(...).parameters(...).call()`) |
| **`Transformation`** (`transformationTypeEnumId`) | **Standard Mathematical Functions** (universal textbook catalog: `Affine`, `ReLU`, `MatMul`, `LayerNorm`, `SVD`, `FFT`) | **Micro** (elementary algebraic and tensor operators/primitives) | Purely **Stateless** | `TransformationOperand` (`TotSingle`, `TotKernel`, `TotBias`, `TotLeft`, `TotRight`) | High-performance native computational providers (LibTorch, JAX/XLA, BLAS, PETSc) |

#### Unifying Enterprise Business Logic, Native Mathematics, and Streaming Pipelines

1. **Enterprise Services ($f: A \to B$)**: Stateless, transactional, domain-driven (DDD/J2EE), with native logging, tracing, and distributed transactions managed by the Moqui Entity & Service Engine.
2. **Mathematical & ML Models**: Executed directly on high-performance native C/C++ kernels (LibTorch, OpenXLA/JAX) via Project Panama Foreign Function & Memory (FFM), eliminating JNI serialization overhead or Python sockets.
3. **Category-Theoretic Orchestration & Agentic Pipelines**: `MorphismComposition` composes application services and mathematical operators into a single formal categorical graph. Integration patterns (Apache Camel / EIP), event streaming (Apache Kafka), and agentic tool workflows (Model Context Protocol - MCP) are expressed as morphism composition without altering the formal language.
4. **SQL Separation**: Transactional enterprise SQL remains encapsulated in business services (Moqui Entity Engine / JDBC), while data science and analytics SQL remains dedicated to analytical queries.

#### Categorical Microservice Orchestration & End-to-End Processes: The Order-to-Cash Example

Category theory (`moqui.math.ct`) provides a technology-agnostic formal orchestration layer across diverse service implementations (Moqui Services, Spring Boot REST controllers, Quarkus microservices, gRPC):

- **Operational States as Category Objects (`CategoryObject` / `CotOperationalState`)**: Business states (`OtcInputReady`, `OtcCartOpen`, `OtcOrderPlaced`, `OtcOrderApproved`, `OtcShipmentShipped`, `OtcOrderComplete`, `OtcCashSettled`) are typed predicates in the category space rather than arbitrary string flags.
- **Distributed Pre- and Post-Conditions via Diagnostic Probes (`MtEndo`)**: In distributed systems (REST over Spring or Quarkus), state consistency cannot rely on local JVM memory. Pure endomorphic probes (`MtEndo`) query side-effect-free diagnostic endpoints (e.g. `check#ContextValue`, `check#UserPermission`, or `GET /api/probes/...`).
- **Fail-Closed Identity Witnesses ($id_A \in \text{Hom}(A, A)$)**: The categorical identity $id_A$ is implemented as a fail-closed composition (`McNary`) of diagnostic probes. Evaluating $id_A$ guarantees that the runtime context genuinely inhabits object $A$ *before* any mutating business transition is executed.
- **Atomic Transitions & Typed Parameter Binding (`Morphism` & `MorphismParameterBinding`)**: Operational morphisms ($f: A \to B$) map request parameters and context paths via declarative bindings to the target service (`serviceName`).
- **Terminal Conjunctions via Universal Constructions ($A \times B$)**: Conjoint terminal states (e.g. order completed AND cash captured) are expressed as a categorical product (`UcProduct` on `UniversalConstruction`). The runtime validates both projections ($p_1$ and $p_2$) simultaneously, eliminating ad-hoc coupling between fulfillment and accounting.

## State, validity and source of an element

`GraphVertex`, `GraphEdge` and `Parameter` say, when it matters to the application, in what state an element is
(`statusId`, status type `MathElement`: `MesProposed`, `MesValidated`, `MesWithdrawn`, audited on update), when it holds
(`fromDate`, `thruDate`) and where it comes from (`sourceEnumId`, `MathSource`: a person, a document, a deterministic
generator, an agent, a measure). Empty fields say nothing. `Parameter` keeps an audit log of every field: a parameter
with an id that does not change between loads has the history of its value.

## Exporting a graph or a category

`moqui.math.Graph` and `moqui.math.ct.Category` have an entity master `default`, so Tools > Data > Export (or
`ec.entity.makeDataWriter().master('default')`) writes them whole as seed data that loads back:

- a graph with its vertices, edges, parameters and the mappings to categories (`GraphCategory` with its vertex-object
  and edge-morphism mappings);
- a category with its parameters, objects and morphisms, each morphism with its composition, components and parameter
  bindings.

The relationships of the master name their key-map explicitly (`graphId`, `categoryId`): without one the writer emits
no details. The transformations and parameters several morphisms share are not in the category's master: nested
records inherit the same-named fields of their ancestors on load, so they are exported on their own (mantle-compliance
`export#ApplicabilityRules` does it for a norm).

## Dependencies

On Java Moqui, none. On MR-Moqui, the Rust crates of `Cargo.toml` (the engines
are pure Rust, one Cargo feature each) and, only for the LibTorch engine, the
`moqui-math-worker` process with its LibTorch library
([Worker.md](docs/Worker.md)).

## Install

For MR-Moqui, follow the Rust-runtime instructions below. For Java Moqui only:

    ./gradlew getComponent -Pcomponent=moqui-math

## MR-Moqui runtime

See [model migration notes](MIGRATION-STATUS.md) for the model scope and focused
XML/JavaScript regression checks.

On the `mr-moqui` branch this component supplies the entity definitions, the seed data and
the engines that run a model, in Rust and compiled into the server.

**It needs the framework of
[moqui-industrial/mr-moqui](https://github.com/moqui-industrial/mr-moqui), branch
`codex-workbench`.** That branch lets a component run scripts of its own file type, which
`<script location="component://….math"/>` uses (`moqui_core::native::ScriptRunner`). With
[moqui/mr-moqui](https://github.com/moqui/mr-moqui), which does not have it, this component
does not compile.

    git clone -b codex-workbench https://github.com/moqui-industrial/mr-moqui.git
    cd mr-moqui
    git clone -b mr-moqui https://github.com/moqui-industrial/moqui-math.git runtime/components/addon/moqui-math
    ./moq build --release

Then, from the framework root:

    ./moq load types=seed components=moqui-math
    ./moq test moqui-math --db fresh

Fresh schemas use the framework's default `java` physical SQL naming. Set
`entity_sql_name_style=legacy` before opening an existing legacy Rust database,
or migrate that database offline first.

Groovy Math, JVM, JDBC, DJL, JNI and Panama examples above describe integrations
for the Java ecosystem. They are not execution engines bundled by this XML
component or loaded by MR-Moqui. Rust/JavaScript services or configured external
providers execute calculations on MR-Moqui. Apache Camel and Quarkus references
are examples of external implementations, not runtime requirements.

On MR-Moqui the component also runs models. A model is written in the `.math`
language ([Language.md](docs/Language.md)) and the services of
`moqui.math.MathServices` check, translate, store and run it:

- `check#Math` and `translate#Math` read a `.math` text or file and give its
  diagnostics or its records as entity-facade-xml;
- `load#Math` writes the records, with `persist=true` (and `replace=true` to
  rewrite a model already there);
- `run#MathModel` runs a model from its text, or from the database by its
  `mathModelId`: then the records as they are now, also when changed by hand,
  checked before the run (codes `E010`–`E018`);
- `run#Transformation` computes one stored expression by its `transformationId`,
  with no model around it, and with `persist=true` writes its value in the record
  it is computed for;
- `read#MathModel` gives the records of a stored model;
- `get#ProviderStatus` lists the engines and the worker.

The engines of the server process are pure Rust (`crates/math-engines`: the
reference executor, Faer, Clarabel, Argmin, Pumpkin, Diffsol); LibTorch runs in
the separate `moqui-math-worker` process. See [Providers.md](docs/Providers.md)
and [Worker.md](docs/Worker.md).

For ONNX trajectory inference, moqui-device supplies the native tool
`TrajectoryGenerator` (the Rust port of the Groovy class
`org.moqui.device.TrajectoryGenerator`, which used DJL). The service
`moqui.device.TrajectoryPlannerServices.run#RobotArmTrajectoryPlanner` calls it
in-process and writes the waypoints to the entities of this component. Build
MR-Moqui with the `moqui-device/onnx` feature and set `ORT_DYLIB_PATH` to the
ONNX Runtime library to enable it. The `MathModelDefContent` artifact of the
model supplies the model location; the input is the 12 start and goal
coordinates, as with DJL. Inference stays optional: this component's model and
ordinary moqui-device use need neither ONNX Runtime nor Mantle. See
[Trajectory planning on MR-Moqui](https://github.com/moqui/moqui-device/tree/mr-moqui#trajectory-planning-on-mr-moqui).

## `.math` Language & Execution Documentation

- [Architecture & Language Decisions](docs/Decisions.md)
- [`.math` Language Specification](docs/Language.md)
- [Using a `.math` from Moqui, and charts](docs/Usage.md)
- [Execution Providers](docs/Providers.md)
- [`moqui-math-worker` Architecture](docs/Worker.md)
- [Algorithms on graphs](docs/Graphs.md)
- [Calculus on sampled functions](docs/SampledFunctions.md)
- [Boolean buffer contract: the persistent form of sets and boolean matrices](docs/BooleanBufferContract.md)
- [Boolean algebra in the engines: sets, relations and closures as bits](docs/BooleanAlgebra.md)
- [Boolean benchmarks: the method](docs/BooleanBenchmarks.md)
- [Content architecture: where the bytes of an object live](docs/ContentArchitecture.md)
- [Verification: each requirement, its test and its result](docs/Verification.md)
- Plans for neural architectures: [Hugging Face guide](docs/HuggingFace.md), [plan](docs/HuggingFacePlan.md), [higher-order composition](docs/HigherOrderPlan.md), [reuse of Candle's models](docs/CandleReusePlan.md) and [its inventory](docs/CandleModels.md)

The test fixtures taken from groovy-math (`src/test/resources/models/`) are listed with their byte sizes and SHA-256
checksums in [test/fixtures/MANIFEST.json](test/fixtures/MANIFEST.json).
The GPT-2 small reference (transformers' logits for one prompt) is in [test/fixtures/gpt2](test/fixtures/gpt2/README.md)
with its provenance; its weights stay out of git and `test/fixtures/gpt2/fetch-weights.sh` downloads them.
