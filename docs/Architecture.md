# Moqui Math
## Mathematical Model Lifecycle Management for Moqui

Architecture and design rationale · 19 December 2026

**The goal.** `.math` is to data science what SQL is to data: mathematics as it is written on paper, declared and not programmed, with the model and its results as records. What a data scientist does today in Python should be possible here, and what is missing can be added ([where it stands](#what-python-does-today)).

**Start here.** [The two-reactor example](#worked-example-with-two-reactors) follows a textbook problem from the equations to two stored instances, an SQL comparison, a pole calculation, two responses, three steady states and a model identified from records. [The cases](#the-cases-and-their-tests) lists every example with its file and its test.

Five reactors were built to the same design. After commissioning, each needed a different calibration. Two years later an engineer needs to know which coefficients changed, under which operating conditions, which experiment justified the change and which controller used the result. A file containing the latest five matrices answers only a fraction of that question.

**Moqui Math makes mathematical models and their values part of the information an organization can manage over time.** A matrix measured over six months, a trajectory edited by an operator and a network reconstructed from engineering drawings deserve stable identities, relationships and a history for the same reason an invoice and its lines do. People will need to inspect them, reuse them and explain decisions made with them.

This document distinguishes the **baseline**, what the component does now, **design guidance** for applications and **proposals** that require implementation or validation. The reactor and the small structures are models that run, with their tests. The robot, the biomechanical experiment, compliance and orchestration describe how to use the architecture: no complete application of them ships with the component.

## Worked example with two reactors

**Source.** *Process Control Modeling, Design, and Simulation*, Module 8, CSTR, supplied excerpt. Page numbers here count from the first page of the 21-page excerpt. Page 7 defines the variables, page 10 gives the operating point, and pages 11–12 give the state matrices, equations M8.9–M8.10 and Problem M8.3. We solve the open-loop pole and zero problem from the printed matrices. The responses, the steady states and the identification below are additional calculations, made from the same numbers.

**Result.** At the stated operating point the 100 ft³ reactor has two decaying modes. The 5,000 US gal reactor has one growing mode. The same definition handles both. Only two numbers in its instance data change.

| Item | 100 ft³ nominal | 5,000 US gal nominal |
| --- | ---: | ---: |
| Model ID | `cstr100` | `cstr5000` |
| Poles, h⁻¹ | −1.717250 ± 0.780417i | −3.201042 and +0.353342 |
| Finite zero, h⁻¹ | −7.990900 | −7.990900 |
| Largest real part, h⁻¹ | −1.717250 | +0.353342 |
| Local open-loop behavior | Asymptotically stable | Unstable |

This is a local continuous-time analysis around one operating point. It gives no controller settings or operating recommendation. The nonlinear reactor has [other equilibria](#one-jacket-temperature-several-reactors). Closed-loop behavior requires a different model.

### The experiment and its variables

The process is a jacketed continuous stirred-tank reactor producing propylene glycol. The nominal residence time is 15 minutes. Around a concentration of 0.066 lbmol/ft³ and a temperature of 101.1 °F, define deviations

$$
x=\begin{bmatrix}C_A-C_{A,s}\\T-T_s\end{bmatrix},\quad
u=T_j-T_{j,s},\quad y=T-T_s.
$$

Hold feed disturbances at their operating values. With time in **hours** the local model is

$$
\dot{x}=Ax+Bu,\qquad y=Cx+Du,\qquad
A=\begin{bmatrix}a&b\\c&d\end{bmatrix},\quad
B=\begin{bmatrix}0\\q\end{bmatrix},\quad C=[0\ \ 1],\quad D=0.
$$

Pack the four blocks into a single instance input. This is a storage convention for the example. It preserves the row order (concentration rate, temperature rate, temperature output) and column order (concentration deviation, temperature deviation, jacket deviation).

$$
H=\begin{bmatrix}A&B\\C&D\end{bmatrix}=
\begin{bmatrix}
-7.9909 & -0.013674 & 0\\
2922.9 & d & q\\
0 & 1 & 0
\end{bmatrix}.
$$

The upper rows contain rates while the last row contains an output map. Computing eigenvalues of the full 3 × 3 array would solve the wrong problem. The state operator is the upper left block.

### One declaration, two bindings

The complete source is also available as [cstr_m83.math](../test/math/cstr_m83.math). Labels A through D follow control engineering convention. P holds the poles. Z and Q are 1 × 1 blocks so their result records stay matrices.

```text
% Module 8, problem M8.3. Time in hours. H = [A B; C D].
% Specialization: B = [0; Q], C = [0 1], D = 0. Z is the finite zero.
definition CstrModes "CSTR open loop modes" : LinearAlgebra, Inference
  let H ∈ ℝ^{3×3}
  A ≔ H[1:2, 1:2]
  B ≔ H[1:2, 3:3]
  C ≔ H[3:3, 1:2]
  D ≔ H[3:3, 3:3]
  Z ≔ H[1:1, 1:1]
  Q ≔ H[2:2, 3:3]
  P ≔ eigvals(A)

model cstr100 ≔ CstrModes solved by Faer
  where H = [-7.9909 -0.013674 0; 2922.9 4.5564 1.4582; 0 1 0]

model cstr5000 ≔ CstrModes solved by Faer
  where H = [-7.9909 -0.013674 0; 2922.9 5.1432 0.87136; 0 1 0]
```

The input contract fixes the positions of the three structural zeros and the output selector. For this exercise the first element of B is zero, C = [0, 1], D = 0 and bcq ≠ 0. The source declares the shape and the block operations. It does not enforce every structural assumption for arbitrary substitute inputs.

### Why reading one cell gives a zero

With zero initial deviation the transfer function is

$$
G(s)=C(sI-A)^{-1}B+D
=\frac{q(s-a)}{s^2-(a+d)s+ad-bc}.
$$

The numerator vanishes at s = a. At that value the denominator is −bc, nonzero in both instances. The requested zero is therefore H[1,1]. For other input and output directions this rule may fail; [a formula that does not](#an-actual-vector-space-in-the-reactor-example) is below. The poles are the eigenvalues of A because neither pole is cancelled in these two cases.

| Quantity | `cstr100` | `cstr5000` |
| --- | ---: | ---: |
| d | 4.5564 | 5.1432 |
| q | 1.4582 | 0.87136 |
| −trace(A) | 3.4345 | 2.8477 |
| det(A) | 3.55799784 | −1.13106228 |
| Numerator coefficients, descending powers | 1.4582, 11.65233038 | 0.87136, 6.962950624 |

The determinant gives a second way to see the change. The larger reactor has a negative determinant, hence two real eigenvalues of opposite sign. The smaller reactor has a positive determinant and a negative trace, hence both modes decay. The printed transfer functions use slightly different precision. For example, M8.10 prints −1.132 where the displayed matrix yields −1.13106228. Keep the matrix values as a single source of truth for this exercise. The discrepancy does not change the stability conclusion.

For the smaller reactor G(0) ≈ 3.274968 agrees with the book's gain of about 3.275. For the larger reactor evaluating the rational expression at zero gives about −6.156116. A growing mode prevents that value from being the final response to a unit step. [transfer.math](../test/fixtures/cstr/transfer.math) computes these quantities.

### How the computation is stored

```mermaid
erDiagram
    MathModelDef ||--o{ MathModel : instantiates
    MathModelDef o|--o{ MathModelData : owns
    MathModel o|--o{ MathModelData : owns
    MathModel ||--o{ MathModelRun : executes
    MathModelRun o|--o{ MathModelData : generates
    Matrix o|--o{ MathModelData : binds
    Matrix ||--o{ MatrixComponent : contains
    Matrix o|--o{ Matrix : specializes
    MathModelDef {
        string mathModelDefId PK
        int versionNumber
    }
    MathModel {
        string mathModelId PK
        string mathModelDefId FK
        string solvingMethodEnumId
    }
    MathModelData {
        string mathModelDataId PK
        string mathModelDefId FK
        string mathModelId FK
        string matrixId FK
        string generatedByRunId FK
    }
    Matrix {
        string matrixId PK
        string parentMatrixId FK
        string symbol
        int rows
        int cols
    }
    MatrixComponent {
        string matrixComponentId PK
        string matrixId FK
        int rowIndex
        int colIndex
        float realValue
    }
```

The diagrams show selected logical keys and roles. Optional owner links on `MathModelData` are exclusive. A definition link belongs to the definition, an instance link to the instance. The two concrete matrices reference the same declared matrix through `parentMatrixId`. Generated run outputs are absent from this input fixture.

| Record | Identity or binding | Why it matters |
| --- | --- | --- |
| `MathModelDef` | `CstrModes` | Owns the common problem |
| `Matrix` | `CstrModes_H` | Declares the input, without nine default values |
| `MathModel` | `cstr100`, `cstr5000` | Selects the definition and the solver |
| `Matrix` | `cstr100_H`, `cstr5000_H` | Each specializes the input through its parent |
| `MatrixComponent` | Nine rows per instance | Contains the actual coefficients |
| `BlockMatrixExtraction` | Six records | Bounds are zero-based, inclusive in XML |
| `TransformationOperand` | `CstrModes_P` uses `CstrModes_A` | Eigenvalues depend on a previous operation |
| `Tensor` | `CstrModes_P`, shape [2], `DtComplex128` | Either real or complex poles fit the same contract |

```mermaid
flowchart TD
    H["H from the selected instance"] --> A["A = upper left block"]
    H --> B["B and C and D"]
    H --> Z["Z = entry 1,1"]
    H --> Q["Q = entry 2,3"]
    A --> P["P = eigvals of A"]
    P --> R["Pole and zero report"]
    Z --> R
    B --> V["Transfer function"]
    Q --> V
    A --> V
```

The source declares the six blocks and the eigenvalue operation. The transfer function is another definition, with its own models. There is no ready-made operation for it.

### Follow one expression into the seed

For `P ≔ eigvals(A)`, the operand names the operation producing A. The result names a tensor. The two identifiers can share the same spelling in different entities. Their field names establish the meaning.

```xml
    <moqui.math.Transformation transformationId="CstrModes_P" symbol="P" transformationTypeEnumId="TtEigenvalues" resultTensorId="CstrModes_P" />
    <moqui.math.TransformationOperand transformationId="CstrModes_P" operandIndex="0" operandTypeEnumId="TotSingle" operandTransformationId="CstrModes_A" />
```

The [complete reference seed](../test/math/cstr_m83.expected.xml) contains 69 records. It was written from the published rules, before the translator was run on the source, and the translator gives the same 69 records. Loading the XML and loading the source are two ways to the same rows: choose one.

### SQL and .math answer complementary questions

A reviewer asks *Which coefficients changed between the two installed models?* Use the records. [The query](../test/fixtures/cstr/compare.sql) runs on the tables of the entities.

```sql
-- Which coefficients differ between the two reactors of test/math/cstr_m83.math, on the tables of the entities.
-- Positions are stored from 0 and shown from 1. Run by test/MathCases.spec.js.
WITH cells AS (
  SELECT m.math_model_id AS model, v.row_index AS r, v.col_index AS c, v.real_value AS x
  FROM math_model m
  JOIN math_model_data l ON l.math_model_id = m.math_model_id AND l.purpose_enum_id = 'MmdpModelParams'
  JOIN matrix b ON b.matrix_id = l.matrix_id
  JOIN matrix a ON a.matrix_id = b.parent_matrix_id
  JOIN matrix_component v ON v.matrix_id = b.matrix_id
  WHERE m.math_model_def_id = 'CstrModes' AND a.symbol = 'H'
)
SELECT s.r + 1 AS row_of_h, s.c + 1 AS column_of_h, s.x AS small, g.x AS large
FROM cells s JOIN cells g ON s.r = g.r AND s.c = g.c
WHERE s.model = 'cstr100' AND g.model = 'cstr5000' AND s.x <> g.x
ORDER BY s.r, s.c
```

| H row | H column | Small | Large | Large − small |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 2 | 4.5564 | 5.1432 | +0.5868 |
| 2 | 3 | 1.4582 | 0.87136 | −0.58684 |

A model author asks *Which change affects open-loop stability?* The equation `P ≔ eigvals(A)` depends on d in A. The other change is in B. Holding A fixed while varying nonzero q scales the response and leaves its poles unchanged. That distinction is immediately visible in the dependency graph. An SQL implementation could also evaluate this quadratic. The declarative operation generalizes directly to a larger state matrix and delegates the algorithm to a numerical provider.

### From the ideal dynamics to samples

For the additional illustration take a normalized unit step with zero initial deviation. For either plant the exact mathematical output map of the given linear model is

$$
y(t)=C\left(\int_0^t e^{A(t-r)}B\,dr\right)+D,\qquad t\geq0.
$$

In `.math` the same model is its two equations, and the curve is a result ([step.math](../test/fixtures/cstr/step.math)):

```text
definition CstrStep "CSTR step response" : ODEs, Analysis
  let a, b, g, d, q ∈ ℝ                  % A = [a b; g d], B = [0; q]
  let u ∈ ℝ
  let t ∈ [0, 2]
  let c, θ ∈ ℝ
  ċ = a c + b θ
  θ̇ = g c + d θ + q u

model step100 ≔ CstrStep solved by OdeBdf with OdeSampleCount = 81
  where a = -7.9909,  b = -0.013674,  g = 2922.9,  d = 4.5564,  q = 1.4582,  u = 1
  starting from c = 0,  θ = 0
```

The following values are computed, not measured.

| Elapsed hours | Small, normalized output | Large, normalized output |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 0.25 | 0.509917 | 0.332621 |
| 0.50 | 1.131160 | 0.825906 |
| 1.00 | 2.182739 | 2.101711 |
| 1.50 | 2.803839 | 3.682630 |
| 2.00 | 3.101825 | 5.580865 |

At one hour the responses are close. At two hours the larger reactor has already exceeded the smaller reactor's limiting response. A short observation window could hide the instability. The pole calculation and the sampled curve tell the reviewer different things.

[samples.xml](../test/fixtures/cstr/samples.xml) stores two `ApproximatedFunction` records, each with a `sampleTensorId` pointing to a [6, 2] tensor of time and normalized response. Those samples were computed apart, by an augmented matrix exponential, and checked by residues: they are what the integration of `step.math` is tested against, within 10⁻⁷. They carry no run ID, because no run made them, and `modeledTransformationId` stays empty, because the operation P computes poles, not a time response. They are read as any sampled function: `evaluate#ApproximatedFunction` gives the value at one hour ([SampledFunctions.md](SampledFunctions.md)).

### One jacket temperature, several reactors

The linear model describes the neighbourhood of one point. The numbers of the problem say more than that. At the operating point the reaction rate is k₀ = −a − 1/τ = 3.9909 h⁻¹. The activation temperature follows from b and the heat of the reaction from g/k₀, so the balance of heat at any reactor deviation θ is known:

$$
r(\theta,u)=J\,(k(\theta)\,c(\theta)-k_0C_0)-\left(\tfrac1\tau+q\right)\theta+q\,u=0.
$$

This assumes the model of the problem, one first-order reaction with a constant volume and constant properties. [equilibria.math](../test/fixtures/cstr/equilibria.math) looks for the θ that satisfy it. With the jacket at its operating temperature:

| Reactor | θ, °F | Poles, h⁻¹ | Behavior |
| --- | ---: | --- | --- |
| 100 ft³ | 0 | −1.717 ± 0.780i | Stable, and the only one |
| 5,000 US gal | −15.760 | −3.552 and −0.656 | Stable, little conversion |
| 5,000 US gal | 0 | −3.201 and +0.354 | Unstable: the point it was designed for |
| 5,000 US gal | +8.175 | −2.293 and −0.905 | Stable, more conversion |

The relation holds at three temperatures for one jacket, so it is not a function of the jacket. The search gives one of them, which one depends on where it begins, and the place where it begins is a declared value of the model (`start`). The equations in time confirm it: one degree above the operating point the large reactor ends at +8.175 °F, one degree below at −15.760 °F.

### The matrices from the records of a plant

An engineer rarely has the matrices. [identification.math](../test/fixtures/cstr/identification.math) starts from 30 records of the small reactor, one every 6 minutes, and finds x₍ₖ₊₁₎ = F xₖ + G uₖ by least squares:

```text
  before ≔ X[:, 1:30]
  after ≔ X[:, 2:31]
  Z ≔ cat(before, U; dim = 1)
  W ≔ after Z†                           % [F G]
  F ≔ W[:, 1:2]
  G ≔ W[:, 3:3]
  poles ≔ log(eigvals(F)) / step
```

The records are simulated, with the noise of an instrument. The poles come out as −1.720 ± 0.775i, where the matrices that made the records have −1.717 ± 0.780i. In Python this is numpy with a script around it. Here the records, the formula, the result and the run stay together.

### The cases and their tests

| Case | File | What its test compares it with |
| --- | --- | --- |
| Poles and zero of two reactors, one definition | [cstr_m83.math](../test/math/cstr_m83.math) | The 69 records written apart; the poles in closed form |
| Transfer function, and the same reactor in other coordinates | [transfer.math](../test/fixtures/cstr/transfer.math) | Closed form |
| Response to a step | [step.math](../test/fixtures/cstr/step.math) | `samples.xml`, by matrix exponential |
| Steady states, local behavior, and the reactor in time | [equilibria.math](../test/fixtures/cstr/equilibria.math) | `oracle.py`, a bracketing search with scipy |
| Identification from records | [identification.math](../test/fixtures/cstr/identification.math) | `oracle.py`, numpy and scipy |
| The laws of ℤ/3ℤ | [group.math](../test/fixtures/structures/group.math) | By hand |
| Point, displacement and covector in another frame | [frame.math](../test/fixtures/structures/frame.math) | By hand |
| A plate and a hole | [square.math](../test/fixtures/structures/square.math) | By hand |
| Two states of a machine | [machine_states.math](../test/fixtures/structures/machine_states.math) | By hand, step by step |

From the component's directory, `cargo test --release --test cases --manifest-path crates/math-engines/Cargo.toml` runs them on the engines. From the MR-Moqui root, `./moq test moqui-math --release --spec MathCases` runs them from the database, with the SQL comparison. `python3 -I test/fixtures/cstr/oracle.py out.json` computes the oracle again.

## 1. Why a mathematical model needs a lifecycle

We use **MMLM** for **Mathematical Model Lifecycle Management**. The first M matters. A state-space model, a geometric calibration, a finite optimization problem and a trained neural network all qualify. The analogy with Product Lifecycle Management is useful because a model can have a design, concrete variants, supporting evidence, changes, releases and retirement.

| Product lifecycle question | Mathematical counterpart | Where to start in Moqui |
| --- | --- | --- |
| What design was released? | Reusable formulation, version, status and validity | `MathModelDef` |
| What did this installation use? | Instance, method and effective parameters | `MathModel`, `MathModelData`, `Parameter` |
| What are the parts? | Equations, operations, vectors, matrices, meshes and source data | Typed data links and the records they reference |
| Which implementation was used? | Service, external identifier, software revision or content | `MathModelDefIdentification`, `MathModelDefContent` and provider configuration |
| What happened on this occasion? | Run, time, actor, diagnostics and generated values | `MathModelRun`, `MathModelEvent`, `MathModelPerf`, `generatedByRunId` |
| Why was it accepted? | Review, comparison with measurements and approval | Application evidence and existing Moqui approval or project workflows |

A definition can be reused by many instances. Each instance can run many times. A run can produce several values. Keeping those levels separate prevents a new observation from silently becoming a new equation, or a new algorithm release from being confused with a calibration change.

### What the baseline guarantees and what the deployment must supply

`MathModelData` identifies its owner through either `mathModelDefId` or `mathModelId`. A shared definition can own declarations before its first instance exists. Generated outputs can point to the run that produced them. The definition has `versionNumber`, `releaseStatusId`, `fromDate` and `thruDate`. External identifiers can carry an `externalVersion`. A definition from `MathModelApproved` to `MathModelRetired` is released: `replace=true` does not replace it.

A version label alone cannot reproduce a run. The service records a model hash in run parameters and a source hash for text or location runs. A hash can identify a previous representation only if the corresponding records or source remain available. `MathModelDef` and `MathModelDefIdentification` keep an audit log of their changes, as do the `Parameter`s. The components of a vector or of a matrix do not: check the child records before promising a complete change history. For a released result, preserve the effective numerical inputs and the implementation that interpreted them. A pointer to a mutable matrix or a moving Git branch is insufficient.

**Design guidance.** Keep the model implementation in version control. Refer to a fixed revision and the relevant content through the existing records. Route human approval through the host's approval or project process. For an accepted calibration, retain its observations, residuals, units, frame, tolerances and operating regime. Test that the result can still be explained after the next calibration.

## 2. How this differs from ec.ml

MR Moqui exposes `ec.ml` to model scripts. Its native ML core wraps Candle tensors and supplies devices, weight loading, tokenization and operations such as attention, normalization and sampling. MR Moqui also has a catalog and a storage of models. It is for inference: gradients and optimizers are not part of it. The comparison below concerns the responsibility of the facade and the responsibility of Moqui Math.

| Decision | Direct use of `ec.ml` | Moqui Math |
| --- | --- | --- |
| Primary author | Developer writing a model script | Model author composing declared data and operations, supported by developers |
| What the author supplies | Calls, tensors, weights and execution logic | A mathematical definition, concrete inputs and the requested results |
| How the work is described | Script and API calls | Entity records, optionally authored through `.math` |
| Typical scope | Embeddings, inference and tensor computations | Numerical models, optimization, geometry, graphs, sampled functions and ML where supported |
| Execution | Native functions exposed by the framework | A service resolves a model or transformation and delegates to a configured provider |
| What an application can inspect | Whatever the application and ML facilities retain | The declared topology of the computation and its typed data links, plus persisted run records when requested |

A compliance application that needs an embedding for one paragraph can call an ML facility directly. If it must later explain which edition, paragraph, product feature, predicate and approved model led to an applicability decision, those relationships need an explicit representation. An application can combine both approaches.

**LibTorch stays.** Candle does not replace PyTorch, and the goal here needs what PyTorch does, training included. Neural operations at that scale run on `MmsmLibTorch`, in the worker process ([Worker.md](Worker.md)). `ec.ml` is another tool beside it. A developer could still expose a Candle operation through a provider or a service: it needs a working adapter, agreed shapes, data types, device placement, failure handling and tests. A backend can change while the meaning of an identified matrix remains.

## 3. Why there is a .math language

Because the one who knows the problem should be able to state it. SQL lets someone ask for data without writing how the database finds it. `.math` is for someone who writes mathematics: the formula of the paper is the program.

The original authoring format is the ordinary Moqui record model, expressible as `entity-facade-xml` seed data. It is precise and interoperable. Writing all the IDs, links and operand records by hand obscures a short equation.

`.math` gives the model author a compact declarative notation. A developer implements the numerical method. The author states what objects exist, how they relate and which result is wanted. A stored plan can be inspected without reverse-engineering the developer's loops.

### A real example from the component

```text
definition MatrixAlgebra "Matrix algebra transformations" : LinearAlgebra, Inference

  let A ∈ ℝ^{2×3}                 % input, supplied at execution time
  let B = [  7  8
             9 10
            11 12 ]
  C ≔ A B

model matrix_product ≔ MatrixAlgebra
```

The author declares a 2 × 3 input, a fixed 3 × 2 matrix and a product. The output must be 2 × 2. For the input with rows [1, 2, 3] and [4, 5, 6], its rows are [58, 64] and [139, 154]. This is a useful acceptance test across providers.

| Declaration | What survives translation |
| --- | --- |
| `definition MatrixAlgebra` | Reusable `MathModelDef` |
| `A` and `B` | Matrix identities, shapes, supplied components and links to the definition |
| `C ≔ A B` | Product operation, ordered inputs and the result it defines |
| `model matrix_product ≔ MatrixAlgebra` | An instance that uses the definition |

A small operation can also be represented by a `Transformation` and its operands and run through `run#Transformation`. A separate lifecycle for every elementary multiplication would add work with little benefit.

### The SQL analogy and its limits

| Relational work | Mathematical work |
| --- | --- |
| A data modeller publishes tables and views | A developer publishes entities, input contracts and supported operations |
| A query names columns and describes a result | An expression names quantities and describes a computation |
| The database chooses a physical execution strategy | A configured provider implements the requested operation or solving method |
| A view or saved query can be reused | A definition can be instantiated repeatedly with different bindings |
| A stored function may supply a procedural operation | A provider, service or implementation artifact can supply a numerical algorithm |
| A query result may be ephemeral or materialized | A run can return values transiently or preserve them as model data |

The analogy is about declarative authorship. SQL defines relational operations. `.math` must also account for shapes, units, ordering, numerical error and solver assumptions. Two mathematically equivalent expressions can have different floating-point errors. Choosing a provider requires a numerical contract.

<a id="what-python-does-today"></a>
### What Python does today

The measure is simple: which work can a data scientist do here, from the data to the stored result, without a Python script?

| Work, and where it is done in Python | Here | State |
| --- | --- | --- |
| Arrays, linear algebra, decompositions (numpy, scipy) | Language.md 8.4, faer | Runs. The exponential of a matrix, systems and inverses with complex numbers too. Missing: decompositions, rank and condition of complex matrices |
| Tables: selecting, joining, grouping (pandas) | Entities, views and SQL, whose results are the `inputs` | Outside `.math`, by choice: the data already have a language |
| Statistics, distributions, random numbers (scipy.stats, statsmodels) | 8.4 | Runs, with fifteen hypothesis tests, the intervals of Tukey and the analysis of variance of two factors (types 1, 2 and 3) |
| Fourier, spectra, filters and their design (scipy.signal) | 8.4 | Runs: Butterworth, Chebyshev I and windowed finite sums. Missing: elliptic and Chebyshev II filters, wavelets |
| Derivatives, integrals (autograd, scipy.integrate) | 8.11, 8.12 | Runs |
| Optimization and constraints (scipy.optimize, cvxpy, OR-Tools) | 8.5 | Runs; HiGHS and SCIP need the worker. Semidefinite problems have no engine |
| Ordinary and algebraic differential equations (solve_ivp) | 8.6 | Runs |
| Partial differential equations (FEniCS) | 8.15, `MmsmFem` | Runs: linear weak forms, stationary and in time (first and second derivative), on segments, triangles and tetrahedra; polygons and disks with holes in the plane. Missing: equations that are not linear, solids that are not a box |
| Regression, principal components, learning on records (scikit-learn) | Formulas, 11.8 | Runs, with trees, forests, gradient boosting, the importance of the columns and k-means |
| Neural networks, inference (PyTorch) | `MmsmLibTorch`, `MmsmOnnx` | Built, needs the worker |
| Neural networks, training (PyTorch: autograd, SGD, Adam, AdamW, batches) | 8.14, `MmsmLibTorch` | Runs, needs the worker. On the CPU; losses of torch or any formula, dropout, schedules of the learning rate (step, exponential, cosine, on a plateau, one cycle), clipping of the gradient, the curve of the loss. Layers counted by a set are to do |
| Charts (matplotlib) | `run#MathModel` ([Usage.md](Usage.md)) | Runs: lines, points, heat maps, fields on a mesh, several symbols on one chart (`chart:x,v`) |
| An algorithm that nobody has provided | `MathModelDefContent`, ONNX, a provider in Rust | A function from an ONNX file runs. Another kind of function needs a developer |

A row is done when real work goes through it, with its test against the Python library. What is missing comes in by the [extension rule](#11-when-the-architecture-earns-its-cost).

### Separation of responsibilities

- **Data modeller.** Define entities, keys, views and domain constraints in Moqui XML.
- **Developer or numerical specialist.** Implement providers, services, algorithms, validation and controlled data acquisition.
- **Model author.** Bind inputs, compose formulas and select published capabilities.
- **Reviewer or operator.** Inspect the definition, compare runs and approve a release under the application's workflow.

**Design guidance.** Expose a complex query through a reviewed selection service or prepared dataset. A model author can then work with the resulting set, matrix or tensor. Keep arbitrary schema changes, unrestricted SQL and general procedural code outside `.math`. Where a catalog is used, an object can describe the input or output contract and a morphism can name the operation. Always check the deployed service permissions and side effects. Generic invocation of every Moqui service from `.math` is not assumed here.

## 4. What actually executes

**The .math language is optional.** The executable description consists of typed records. An application can load reviewed seed XML with a definition, its transformations and operands, a bound model and its data. It can then call `run#MathModel` by ID without ever opening a source file. The same validation, permissions and provider requirements apply. The diagram shows the MR Moqui service paths.

A scientist can also use the compiler to create those records, or evaluate a file once. Editing source in Git does not silently rewrite a stored revision.

```mermaid
flowchart TD
    A["Optional .math source"] --> B["Translate and validate"]
    B --> C["Model records in memory"]
    D["Seed XML"] --> F["Entity Engine"]
    U["Approved record authoring"] --> F
    C -->|persist| F
    F -->|mathModelId| G["Read definition, bindings and operands"]
    C -->|temporary| H["run#MathModel"]
    G --> H
    H --> I["Configured provider"]
    I --> J["Return results"]
    I -->|recorded run| K["MathModelRun and result links"]
    K --> F
```

### Calling a file from XML Actions

With the component installed, supply A in the action context and read C from that same context. The file fixes B. The script runs without persistence.

```xml
<set field="A" from="[[1, 2, 3], [4, 5, 6]]"/>
<script location="component://moqui-math/test/math/matrix_product.math"/>
<set field="product" from="C"/>
```

The result is `[[58,64],[139,154]]`. An error stops the actions. For solver status use `ec.resource.script(location)` in JavaScript. For an auditable run, use the stored model service. See the [script contract](Usage.md) and [script tests](../test/MathScript.spec.js).

The shared representation is a collection of entity records. `MathIr` can be built from records or seed XML and can emit seed XML. The in-memory path can avoid writing and reparsing a physical XML document. A useful portability test is to export a model, import it into an isolated environment with matching base seeds and compare the resulting records and numerical answers.

| Request | Baseline behavior |
| --- | --- |
| `run#MathModel` from text, persistence off | No model or run rows are written. |
| `load#Math` with `persist=true` | Writes the translated definitions and instances without running them. |
| `run#MathModel` from text with `persist=true` | Persists the translation and run record, then executes. Generated outputs link to the run. |
| `run#MathModel` by `mathModelId` | Reads the stored model and records a new run and its results. |
| `read#MathModel` | Returns the stored model's reachable records as seed XML and in canonical form. |
| `run#Transformation` | Evaluates an individual operation. Its optional persistence writes the target value without a model run. |

Each `definition` produces a `MathModelDef`. A file can contain several definitions or instantiate an existing one. A graph or category alone has no implicit model. `persist=true` governs writing the translation. A universal one-file/one-definition rule would conflict with these cases.

The server keeps an editable copy of the definition text under `definition-sources`. Execution by ID uses the records. `MathModelDefContent` is appropriate for implementation artifacts, such as a file implementing a function. Its role is different from the editable source of a declarative pipeline.

**Reproducibility caveat.** Runtime `inputs` override `where` and are not written back as model inputs. A stored definition alone cannot establish which overrides were used. Preserve effective inputs explicitly for runs that must be reproducible. `replace=true` mutates the applicable definition or instance records. Use a distinct released revision when past definitions must remain independently inspectable.

## 5. From finite sets to algebraic structures

An entity definition describes admissible record shapes, keys and relationships. A record is naturally read as a tuple. The records visible at a given time form a finite population. A view or selection gives another population. For example, the set of products in a particular bill of materials usually depends on the BOM revision, validity date and configuration. It differs from the set of all products.

The analogy with sets is useful when its limits are explicit. A database key identifies a row. Mathematical equality may instead compare values. A query may return duplicate rows. A nullable field needs a defined interpretation. A nested set requires a membership relation or an equivalent representation. The entity XSD describes structure and constraints. It does not prove abstract algebraic laws.

### Finite domains and ordered data

`EnumerationType` and `Enumeration` describe named alternatives. An `EnumGroup` with `EnumGroupMember` rows can select a subset. A model can bind an index set through a `Vector` linked by `MathModelData` with purpose `MmdpIndexSet`. Its `vectorSpaceEnumId` points to the group. The vector can have a dimension and no numeric components.

This is why a field called “space” cannot always be interpreted geometrically. The member order aligns observations with labels. If the order changes while the numbers stay fixed, the resulting model can describe different observations.

### What makes the structure algebraic

An algebraic structure needs a carrier, operations and laws. A vector space also needs a scalar field and an action of that field. `MathData.xml` already classifies many of these concepts through `AlgebraicStructureType`, including `AsModule`, `AsVectorSpace`, `VsEuclideanSpace` and `AsZ3Group`.

Consider addition modulo three. Publish the three residues as a finite domain and supply the operation through a reviewed implementation. Its entire table is small enough to inspect.

| + mod 3 | 0 | 1 | 2 |
| --- | --- | --- | --- |
| 0 | 0 | 1 | 2 |
| 1 | 1 | 2 | 0 |
| 2 | 2 | 0 | 1 |

The laws are counts over the whole set, in [group.math](../test/fixtures/structures/group.math), where M[x, y] is the position of x ∘ y in the table:

```text
  outside ≔ Σ_{x=1}^n Σ_{y=1}^n 𝟙((M[x, y] < 1) ∨ (M[x, y] > n) ∨ (M[x, y] ≠ round(M[x, y])))
  not_associative ≔ Σ_{x=1}^n Σ_{y=1}^n Σ_{z=1}^n 𝟙(M[M[x, y], z] ≠ M[x, M[y, z]])
  not_commutative ≔ Σ_{x=1}^n Σ_{y=1}^n 𝟙(M[x, y] ≠ M[y, x])
  identities ≔ Σ_{o=1}^n Π_{x=1}^n 𝟙((M[o, x] = x) ∧ (M[x, o] = x))
```

| Operation | Outside the set | Triples that are not associative | Pairs that do not commute | Identities |
| --- | ---: | ---: | ---: | ---: |
| Addition modulo 3 | 0 of 9 | 0 of 27 | 0 of 9 | 1 |
| Subtraction modulo 3 | 0 of 9 | 18 of 27 | 6 of 9 | 0 |

All the pairs and the triples are there, so a count of 0 is a proof for this set. Each element of the addition has its inverse, since every row of the table holds the identity: the carrier, the operation and these laws are an abelian group. The enum only names the classification.

For a real vector space, declarations can name addition and scalar multiplication. A provider implements them. A service can check dimensions, units and domain restrictions. Floating-point addition can violate exact associativity, so applications should state the error criterion and the range tested. A finite check of sampled floating-point inputs cannot prove a law over the real numbers.

### An actual vector space in the reactor example

The two reactors share the ordered state coordinates (concentration deviation, temperature deviation). The physical states form an affine description around an operating point. Differences of states belong to a real vector space X. Adding two deviations makes sense once they share a reference, units and order. Adding two absolute temperatures as if they were displacements would change the physical interpretation.

| Mathematical object | Reactor meaning | Moqui representation or convention |
| --- | --- | --- |
| Scalar field K | Real coefficients | `AsReals` describes the intent. The numerical implementation uses finite precision. |
| X | Ordered pairs of deviations | A two-component vector and a documented state basis. In M8.3 this order is encoded by the block contract. |
| U and Y | Input and output deviations | Each has one coordinate. The jacket and reactor sensors are distinct quantities. |
| X × X → X | Addition of compatible deviations | A supported addition operator with compatible operands |
| K × X → X | Scaling a deviation | A supported scalar multiplication |
| A, B | Maps into the space of rates | The first two rows of H, partitioned by input domain |
| C, D | Maps into the output | The last row of H |
| A change of basis | Reordering or scaling the state coordinates | A matrix and, where appropriate, a `CoordinateSystemTransformation` |

The actual fixture stores H and its block definitions. It does not invent a `VectorSpace` entity, a physical Cartesian basis or a categorical object for every array. The compiler's dimension-based enum groups do not document the physical units. A production installation should publish the ordered quantity definitions and units with the calibrated data. A single UOM on H cannot convey all the units of its entries.

```mermaid
erDiagram
    EnumerationType ||--o{ Enumeration : classifies
    Enumeration ||--o{ EnumGroupMember : group
    Enumeration ||--o{ EnumGroupMember : member
    Enumeration o|--o{ Vector : vectorSpaceEnumId
    CoordinateSystem o|--o{ Vector : expresses
    CoordinateSystem ||--o{ CoordinateSystemBaseVector : orders
    Vector ||--o{ CoordinateSystemBaseVector : supplies
    CoordinateSystem ||--o| CoordinateSystemMetric : has
    Matrix ||--o{ CoordinateSystemMetric : gramMatrixId
    Vector ||--o{ VectorComponent : contains
```

The two links from `Enumeration` distinguish the group ID from each member ID. An ordered basis uses `baseIndex`. The metric belongs to the frame. The diagram describes available relationships, including those omitted by a minimal numerical model.

**A test that can fail.** Let S exchange the two states ([transfer.math](../test/fixtures/cstr/transfer.math)). In the new coordinates use A′ = S⁻¹AS, B′ = S⁻¹B and C′ = CS. The poles and transfer function must be unchanged. The fixed extraction of H[1,1] now selects another number: the zero is there only by the order of the states. Read as −(det(A − BC) − det(A))/(CB) it is −7.9909 in both. This demonstrates exactly which parts of an operation belong to the mathematical invariant and which depend on a chosen basis. It also explains why a contract for the state order matters as much as the dimensions.

### Parameter, declaration and type

`ParameterDef` identifies a reusable declaration. `Parameter` carries a value in context. A decimal representation alone cannot tell an application whether 1.2 is a valid probability.

| Question | Existing mechanism |
| --- | --- |
| How can this scalar be represented? | `ParameterDef.parameterTypeEnumId` |
| What mathematical type is expected before a value is supplied? | Optional `ParameterDef.declaredTypeObjectId` |
| Does the current value satisfy 0 ≤ p ≤ 1? | An explicitly evaluated predicate or service check |
| Which record does a catalog object represent? | `CategoryObject.objectEntityName` and its primary-key fields |

These statements differ. A type label does not execute a validator. A predicate can validate the number without publishing a reusable type. Ordinary numerical data should be usable without creating category records.

## 6. Values, coordinates and geometry

### What a vector means

The numbers (3, 4) could be two sensor readings, an offset, a position or a covector. For geometric data, `Vector.purposeEnumId` can record roles such as `VpPosition`, `VpDisplacement` and `VpCotangent`. `coordinateSystemId` locates the frame. `CoordinateSystemBaseVector` orders basis elements. `CoordinateSystemMetric.gramMatrixId` identifies the Gram matrix.

Suppose the new origin has old coordinates t = (1, 2). The new basis is B′ = B S with S = diag(2, 1). The old basis is orthonormal. Write coordinates as columns.

| Interpretation of (3, 4) | Coordinate rule | New coordinates |
| --- | --- | --- |
| Point relative to the origin | S⁻¹(p − t) | (1, 2) |
| Displacement | S⁻¹v | (1.5, 4) |
| Covector | Sᵀa | (6, 4) |

The displacement still has length five. Its new metric is G′ = Sᵀ G S = diag(4, 1), giving 4 × 1.5² + 4² = 25. The pairing a′ᵀv′ is also 25. [frame.math](../test/fixtures/structures/frame.math) computes all of them. A purpose label alone does not implement these operations.

A model is read with the frames it uses: their basis, metric, origin and parent (Language.md 11.2). An operator who exports it can expect the same physical answer on another installation.

### Matrices and tensors

A linear map A from V to W has a domain and a codomain. If their bases change by S and T respectively, its coordinates become T⁻¹ A S. A Gram matrix changes by Sᵀ G S. Their arrays can have identical dimensions. Their transformation rules differ.

`Transformation.domainSpaceEnumId` and `codomainSpaceEnumId` describe the two sides of the map, never the matrix: a matrix has only `vectorSpaceEnumId`, the space of matrices it belongs to, when a declaration says it (never the space of its rows or columns). `Matrix` has no domain or codomain field of its own. `CoordinateSystemTransformation` can identify source and target frames. Only a change of coordinates has spaces, taken from its two coordinate systems, never from the size of its matrix; any other matrix has none, so two 3 × 3 matrices, one relating motor currents and the other mechanical displacements, are never told the same space. Verify the operation's contract before substitution.

A tensor of shape [n, 3, 3] can hold a bilinear form at each of n mesh cells. The first index selects a cell. The remaining two select components. The application must preserve the order of cells and any local frames. A general change-of-basis operation may need explicit variance per geometric index: there are no columns for it yet.

### Graph and mesh

Imagine four vertices at the corners of a square with the four perimeter edges. They could bound a filled face or surround a hole. Neither the coordinates nor the perimeter alone resolve the question. The boundary matrices do ([square.math](../test/fixtures/structures/square.math)): with D from the sides to the corners and F from the faces to the sides,

| | Pieces, 4 − rank D | Holes, 4 − rank D − rank F |
| --- | ---: | ---: |
| With the face | 1 | 0 |
| The perimeter alone | 1 | 1 |

- `GraphVertex` and `GraphEdge` preserve connectivity, direction and the identities of connected objects.
- `MeshKCell` and incidence records describe cells and their boundaries. A mesh can use a graph for its vertices and edges.
- Numeric values can be attached to these objects. Connectivity can remain fixed while the temperature or stress field changes.

A wiring diagram can have the same devices and a different connection. A network drawing can change its layout while preserving all links. An imported P&ID needs application conventions for ports, media, flow direction and equipment identity. A graph provides the structure on which those conventions operate.

### Probability and data-driven models

A finite empirical law combines an outcome set with aligned nonnegative masses summing to one. For the ordered states idle and running, take p = (0.25, 0.75)ᵀ. With transition rows (0.8, 0.2) and (0.1, 0.9), the next column of probabilities is Pᵀp = (0.275, 0.725)ᵀ. Record the row convention and state order to make this calculation repeatable. [machine_states.math](../test/fixtures/structures/machine_states.math) has them with the distribution that stays, (1/3, 2/3), and the one after any number of hours.

The component already has named `DistributionKind` seeds and operations for probability density, cumulative probability and inverse probability. A density integrates to one. Its point values do not generally sum to one. A finite list of masses, a continuous family and a sample of observations need distinct contracts even when the data all fit into vectors.

## 7. Transformation and ApproximatedFunction

The duality is between **a rule that describes a dependency** and **a numerical representation of a function over a domain**. A third object is often just as important, the value returned by one evaluation.

| Scientific question | Suitable representation |
| --- | --- |
| How is position related to time? | A `Transformation` expression with operands, or a declared implementation |
| Where is the robot at 2.5 seconds? | A concrete position vector with frame and units |
| What positions were observed throughout the motion? | An `ApproximatedFunction` with stored samples |
| What was the velocity profile? | A related measured or numerically differentiated curve |
| What is the definite integral of scalar power over a fixed interval? | A scalar result with energy units |
| What is the cumulative energy as a function of the upper bound? | A new dependency or its sampled representation |

### A relation, a function, a representation and one result

A relation R is a subset of X × Y. A function assigns exactly one output to each input in its declared domain. In a reactor with several equilibria, as [the larger one above](#one-jacket-temperature-several-reactors), a fixed jacket temperature corresponds to several steady reactor temperatures. An implicit balance R(u, x) = 0 is an appropriate description. To ask for a single-valued branch, specify a selection rule or a local operating regime. A solver's initial guess can select a branch implicitly. Preserve it when it affects the answer.

The word *duality* here describes two complementary representations. It is not a one-to-one pairing and is unrelated to the algebraic dual of a vector space. One rule can generate many sampled curves with different grids or tolerances. An empirical curve can exist before a rule is identified. A multivalued relation may require several separate branches or a collection of admissible tuples.

```mermaid
erDiagram
    Transformation ||--o{ TransformationOperand : consumes
    Transformation o|--o{ TransformationOperand : suppliesSubexpression
    Matrix o|--o{ TransformationOperand : suppliesMatrix
    Tensor o|--o{ Transformation : resultTensorId
    Transformation o|--o{ ApproximatedFunction : modeledTransformationId
    ApproximatedFunction o|--o{ ApproximatedFunction : parentFunctionId
    ApproximatedFunction ||--o{ ApproximatedFunctionSample : samples
    Tensor o|--o{ ApproximatedFunction : sampleTensorId
    Parameter o|--o{ ApproximatedFunctionSample : scalar
    Vector o|--o{ ApproximatedFunctionSample : vector
    Matrix o|--o{ ApproximatedFunctionSample : matrix
```

The diagram shows alternative sources and storage choices. A single sample should have one payload compatible with its codomain. A bulk sample tensor belongs on the function header. A tensor holding the two poles is an ordinary computed result. A tensor holding the response at six times represents a curve only when its domain, order and interpretation are supplied.

For a concrete distinction, evaluating the smaller reactor at one hour yields approximately 2.182739. The six-point representation can support interpolation within a stated domain. The analytical model can answer a different question about asymptotic stability. Interpolating a finite trace alone cannot establish that property.

### Expressions and numerical execution

`Transformation` and `TransformationOperand` describe operators and their ordered inputs. An expression can be viewed as an abstract syntax tree. Shared intermediates make the execution dependencies a directed acyclic graph. An operand may refer to another operation or a value produced by one. This enables validation, scheduling and reuse.

The word “ideal” describes the intended mathematical dependency. A declared operation may itself be numerical or opaque. A logical relation can also describe several admissible answers. A solver needs enough information to choose or enumerate them.

Use symbolic manipulation when it improves a computation. A derivative can be evaluated by automatic differentiation without storing a second symbolic formula. Numerical differentiation of measured data has different error sources. A numerical method can amplify noise even when the original measurements are accurate. Record the sampling interval and any smoothing or boundary rule needed to reproduce the result.

The component's purpose does not require a general theorem prover or a full computer algebra system. A practical test is whether the expression representation helps compute, verify, explain or reuse a result.

### Samples have their own provenance

A technician can teach a trajectory with a pendant. No analytic expression need precede those points. Conversely, an analytical rule can be evaluated once without ever creating a sampled function.

- `modeledTransformationId` can identify the mathematical rule when one exists.
- `ApproximatedFunctionSample` can reference a scalar, vector or matrix. A rotation matrix at a single time is a natural matrix-valued sample.
- `sampleTensorId` on the function can hold a bulk collection. The axes and sampling convention must remain understandable.
- `parentFunctionId`, `approximatedFunctionTypeEnumId` and `derivativeOrder` distinguish original, measured and numerically differentiated curves. A measured velocity and a velocity estimated from positions should remain distinguishable.
- `ParametricPath` and `Trajectory` specialize the representation for paths and motion. The geometry of a path and the timing of traversal are separate engineering choices.

Stored samples can also become inputs. The language manual describes `MmdpSampleAbscissas` and `MmdpSampleValues` links on `MathModelData`. The text does not express these links yet: they are records, written directly.

## 8. Category theory as an orchestration layer

A `CategoryObject` can represent a concrete record through `objectEntityName`, `objectPkPrimaryValue`, `objectPkSecondaryValue` and, for larger keys, `objectPkRestCombinedValue`. A catalog can therefore refer to a vector, graph, device, product or other record without adding a column to each of those entities.

```xml
<moqui.math.ct.CategoryObject categoryObjectId="BenchMove"
    categoryId="BenchCatalog" objectTypeEnumId="CotGeneric"
    objectEntityName="moqui.math.Vector" objectPkPrimaryValue="Move"/>
```

```mermaid
erDiagram
    Category ||--o{ CategoryObject : contains
    Category ||--o{ Morphism : contains
    CategoryObject ||--o{ Morphism : source
    CategoryObject ||--o{ Morphism : target
    Morphism ||--o| MorphismComposition : composite
    MorphismComposition ||--o{ MorphismCompositionComponent : orders
    Morphism ||--o{ MorphismCompositionComponent : occursIn
    Transformation o|--o{ Morphism : implementation
```

The generic entity reference on `CategoryObject` is intentionally absent from the foreign-key lines. Its target varies with `objectEntityName`. The source and target of a morphism identify its contract. A sequence of occurrences represents composition and can use the same operation twice.

This fragment assumes an existing category and vector. Here the object represents a concrete value. In a category of vector spaces, an object instead represents a whole space V. A vector v can be represented there by the linear map sending a scalar a to av. The meaning depends on the category selected. Wrapping a record does not prove that the value belongs to a particular space.

A `Morphism` has a source and target. A catalog can associate its realization with a `Transformation` or a named service. For a curated catalog, choose one unambiguous executable realization per step. `MorphismCompositionComponent` records occurrences in a sequence. The same operation may legitimately occur more than once. Matching arrows make the intended interfaces visible. They do not prove that a service is pure, authorized or safe to retry.

**Design guidance for moqui-harness.** Publish objects describing states such as “cart ready” and “order placed”. A diagnostic service can check a state. A separate service can change it. The model author selects catalogued operations. The framework executes under the appropriate identity. Define preconditions, effects, failure handling and retry policy. A failed payment call and a failed matrix multiplication have very different consequences.

The categorical layer can also describe how a computation relates to other business objects. A numerical operation needs no artificial catalog entry merely to multiply two arrays.

## 9. Provider selection and implementation artifacts

The component registers `MathToolFactory` in `MoquiConf.xml`. The configuration maps solving methods to engines. Direct methods are mapped to faer, the simplex to HiGHS and the quasi-Newton methods to argmin. A configured route still needs an installed provider that supports the problem and its data.

For a new capability, work through these questions in order.

1. Can an existing operation and configured provider already produce the required answer?
2. Can an authorized service expose a capability already available in MR Moqui, including `ec.ml` where appropriate?
3. Is a reusable numerical provider justified by several models?
4. Is the implementation specific to one model and best delivered as a versioned artifact referenced through `MathModelDefContent`?

For any route, specify supported types, dimensions, units, numerical tolerances and failures. Compare against a reference case. Keep configurable execution defaults in the host or component configuration. Constants intrinsic to a mathematical definition belong to that definition. An algorithm implementation may have its own numerical invariants.

## 10. Four application designs

### Five reactors, one reusable formulation

For a discrete linear model near an operating point, write

$$
x_{k+1}=A x_k+B u_k, \qquad y_k=C x_k+D u_k.
$$

| Matrix | Domain | Codomain |
| --- | --- | --- |
| A | State | Next state |
| B | Input | State increment |
| C | State | Output contribution |
| D | Input | Output contribution |

Keep the state order, input order, sampling period, units, operating point and identification procedure alongside the formulation. Create identifiable calibrations for each reactor and operating regime. Bind each to the appropriate asset through the application's catalog or existing relations. Preserve observations and the measured fit independently of the fitted coefficients.

[The matrices from the records of a plant](#the-matrices-from-the-records-of-a-plant) is the first step of this, for one reactor and one regime. To compare reactor 3 with reactor 5, first select corresponding released instances at the same regime. Match state labels and units before comparing A. Follow the run evidence for each estimate. A changed coefficient might reflect a reordered state vector, a different sampling period or a genuine physical change. A raw array diff cannot distinguish them.

### A robot trajectory edited by a human

Preserve the generated candidate, the operator-edited candidate and the released trajectory as identifiable artifacts. Store the tool and base frames, motion timing, robot configuration and the transformation or implementation used for kinematics. Include observations from actual execution separately.

Forward kinematics computes a pose from joints. Inverse kinematics may have several solutions. A reproducible choice needs the selected configuration, initial state and constraints. A review should be able to locate the first edited waypoint and determine which downstream velocities and accelerations changed. A generated trajectory remains a candidate until it passes the application's independent validation and approval process.

### A biomechanical experiment

Keep the mesh revision, specimen identity, measurement protocol, units and ordered cell association with the field of measured values. Store a large array in suitable content storage when appropriate. Keep the identity, location, interpretation and provenance queryable through the database. A second experiment can reuse the mesh and produce a different field. Comparing two fields requires either matching cells or an explicit transfer operation.

### moqui-compliance and offline applicability

The proposed architecture separates preparation of normative knowledge from retrieval for a real bill of materials.

```mermaid
flowchart TD
    A["Verified editions and clauses"] --> B["Reviewed predicates"]
    C["Published hooks"] --> D["Offline evaluation"]
    B --> D
    D --> E["Versioned subgraphs per hook"]
    E --> F["DataDocument projections"]
    G["Actual BOM and device facts"] --> H["Classification into hooks"]
    H --> I["Retrieve matching projections"]
    F --> I
    I --> J["Evidence and unresolved conditions"]
```

1. Preserve the source document, edition and reviewed text using `Agreement`, `AgreementItem` and related content.
2. Identify hooks such as a product category, feature or device purpose. Link each reviewed rule to its source clause and formal predicate. A morphism can document the mapping. A transformation can represent the Boolean expression.
3. Evaluate the hook-dependent part offline. Store the resulting graph and the versions of the inputs that produced it. Publish a denormalized projection for retrieval.
4. Classify real BOM items into known hooks. A direct lookup suffices for applicability fully determined by the hook. An ML model may suggest a classification. Preserve uncertainty and review decisions.
5. Keep any condition that depends on actual wiring, installation parameters, combinations of components or topology visible as an outstanding check. A per-hook index alone cannot establish those facts.

For example, a device category can retrieve an applicable network-separation requirement. Establishing whether a particular installed device meets it depends on the actual connections and the evidence available. A missing fact must remain visible. Rebuild affected projections when the edition, formalization or hook definition changes. Keep earlier projections identifiable for past assessments.

## 11. When the architecture earns its cost

Use a direct call when a developer needs one computation and its inputs and output already have an adequate home. Use a stored mathematical model when another person must be able to recover the problem, inspect its relationships, change a binding or explain a previous decision.

A release candidate should pass a practical exercise. Give a second engineer the stored model, its declared dependencies and a clean environment with matching base seeds. Ask them to reconstruct a previous result, identify which values were measured, replace one input, explain the change and recover the original evidence. Record any missing dependency before extending the schema.

**Extension rule.** Add a field or entity when a supported operation requires a distinction that the existing records cannot express and preserve unambiguously. Supply a counterexample, an execution test and an export/reload test with the change.

## 12. Dimensional analytics and relational algebra in future releases

A developer prepares closed, reconciled business events. An analyst can then express selection, joins and reductions on approved mathematical domains. For example, existential composition answers whether a customer bought any product in a category. Revenue requires retaining each line and its amount before aggregation. See the [worked example and diagrams](../plans/DimensionalAnalytics.md#5-relational-algebra-and-olap) and the [site walkthrough](https://moqui-industrial.github.io/moqui-math/#analytics).

## Where to look

- [Entities](../entity/MathEntities.xml) and [seed vocabulary](../data/MathData.xml)
- [The language](Language.md), [its use from Moqui](Usage.md), [the engines](Providers.md) and [the worker](Worker.md)
- [Sampled functions](SampledFunctions.md), [graphs](Graphs.md), [who owns a definition](DefinitionOwnership.md)
- [Decisions](Decisions.md), and [what was verified](Verification.md)
