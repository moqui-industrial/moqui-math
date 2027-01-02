# Moqui Math · Mathematical notation first

**A user's guide to writing, combining and checking computational models**  
26 December 2026 · Research and design edition · [Reviewed Moqui Math revision b363c71](https://github.com/moqui-industrial/moqui-math/tree/b363c71dcdb6a2fbeb11331c45024ac083137a8f)

**Required reading for the implementing agent.** Read this guide before opening the [implementation plan](NotationPlan.md). The design decisions in §§2, 4, 6 and 10 explain which apparently convenient shortcuts would change the mathematics.

### How to use this guide

Read §§1–3 for the approach, §§4–9 for examples, and §§10–12 for composition, persistence and research sources. Each example uses one of three labels.

- **Repository** — source or notation in the reviewed checkout. A link identifies the original. Recheck availability in the running installation.
- **Paper** — a mathematical statement, independent of any parser. Symbols may be local to an example.
- **Proposal** — a notation or behavior to test before adding it. Do not copy a proposal into production as an accepted language feature.

All numerical examples outside quoted repository fixtures are illustrative. Small hand calculations give independent checks. They cannot establish accuracy on a real physical system.

## 1. Begin with the question the model should answer

Suppose two plants can deliver goods to three customers. A planner asks how much to send along each existing route. A fluid dynamicist asks whether a velocity field conserves mass in every cell. A data scientist asks how to train a correction to a physical prediction.

On paper, all three might draw a graph. Their arrows mean different things. A shipment is an unknown to determine, a face flux carries a sign, and an arrow between a predictor and a loss may carry a computed value. The drawing alone cannot tell an engine which calculation to perform.

A useful first page of a model answers six questions.

| Question | Transport | Fluid flow | Learning |
|---|---|---|---|
| What exists? | Plants, customers and routes | Cells, oriented faces and boundaries | Examples, features and targets |
| What is given? | Cost, supply and demand | Geometry, properties and boundary data | Observations and a split |
| What is unknown? | Shipment on each allowed route | Velocity, pressure or flux | Trainable parameters |
| What must hold? | Capacity and demand constraints | Conservation and constitutive equations | Declared architecture and constraints |
| What is chosen? | Minimum total cost | Discretization, gauge where needed and tolerances | Objective and estimator |
| What would reveal a mistake? | A forbidden shipment | A non-cancelling internal flux | Leakage or a missed shared gradient |

These are questions to make visible, not six mandatory language sections. A short calculation should remain short. A model becomes more explicit only where the problem needs that information.

## 2. What the research supports

### A blackboard carries context that a file can lose

The field study *Chalk* describes the role of writing, placement, speech and gesture in mathematical work [1]. A study of eight mathematicians working on a proof task found varied uses of diagrams, including exploration and checking [2]. These are observations of mathematical practice, with limited scope. They do not prove that every applied scientist prefers one notation.

A separate study of 27,655 identifier occurrences found that location and nearby formula structure, including modifiers, help distinguish mathematical identifiers within a document [3]. This matters when an engineer writes x₀ as an initial condition, xᵢ as a component and x² as a square. Flattening all three to similar character strings erases information.

**Design consequence.** Preserve local declarations, source locations, binding scope and the distinction between indices, powers and time levels. When two readings remain possible, show both and ask for the smallest explicit disambiguation. A search result from a catalog should never redefine a local symbol silently.

### Applied modeling is an iterative activity

The SIAM/COMAP modeling guidance connects assumptions, formulation, computation, interpretation and revision [4]. Indexed modeling languages such as JuMP show how an optimization author can work in indexed families while the implementation constructs a numerical problem [5–6]. UFL does something related for variational forms [7]. Each community preserves different mathematical information.

**Design consequence.** Keep the scientific definition, the selected instance and the run distinguishable. Make it cheap to replace one assumption and compare the results. A generated matrix or tensor can be inspected without forcing every author to write that representation.

### Three authoring styles, several mathematical meanings

A formula, a parametric macro and a typed diagram are ways of writing. Evaluation, optimization, equation assembly and state evolution are different computational meanings. An author may use any of the three styles to describe part of a larger problem.

| Mathematical construction | What composition does | What must survive compilation |
|---|---|---|
| Function composition | Feeds a value into another function | Application order and type |
| Specialization | Fixes parameters while leaving arguments open | Which parameters are fixed, shared or trainable |
| Indexed family | Repeats a rule over a domain | Index scope, membership and order when relevant |
| Joint optimization | Combines costs and constraints over shared decisions | Variable identity and one objective policy |
| Variational assembly | Adds compatible integral contributions | Trial and test spaces, measures and boundary tags |
| Physical interconnection | Contributes simultaneous equations | Units, orientations, potential equalities and balances |
| State evolution | Passes a state from one step to the next | Initial state, order and update convention |
| Workflow between solved models | Passes materialized outputs | Completion status, conversion, provenance and gradient boundary |

This is the central proposal. **Choose the mathematical meaning before choosing the execution order.**

## 3. What is already possible in Moqui Math

The reviewed [Language.md](https://github.com/moqui-industrial/moqui-math/blob/b363c71dcdb6a2fbeb11331c45024ac083137a8f/docs/Language.md) includes more than a tensor language. It describes units and domains, tuple sets, indexed objectives, ordered unrolling, functions and derivatives, training as minimization, meshes and weak forms, stored compositions, operator formals and the first arrow notation.

**Repository · §11.14.** The following component leaves one operation open.

```text
definition Residual "x + F(x)" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X
  F : ℝ^X → ℝ^X
  R ≔ add ∘ (id × F) ∘ duplicate
  y ≔ R(x)
```

On paper the same rule is $R(F)(x)=x+F(x)$. The longer diagram shows why the original value is available for the residual branch. The current arrow form rewrites to ordinary expressions. It does not by itself create persistent CategoryObject and Morphism records. An author who only needs the calculation can use the shorter formula.

With $x=(1,2)^T$ and $F(x)=\mathrm{diag}(2,3)x$, the intermediate is (2,6) and the result is (3,8). Replacing F by the identity gives (2,4). The repository [verification notes](https://github.com/moqui-industrial/moqui-math/blob/b363c71dcdb6a2fbeb11331c45024ac083137a8f/docs/Verification.md) report these checks for the reference and Candle paths. This guide did not rerun those engines.

### Proposed shorthand, with an explicit escape hatch

```text
Linear(W,b)(x) ≔ W x + b
Residual(F)(x) ≔ x + F(x)
L ≔ Linear(W₀,b₀)
y ≔ Residual(L)(x)
```

The left argument group fixes parameters. The right group takes the input. A user can still choose the explicit form with a formal signature, a named occurrence and bindings. The short form should compile to that existing mechanism when the meaning is unambiguous. It does not license unrestricted runtime closures.

Parameter, observation and decision are roles relative to an experiment. A calibration run may solve for W. An inference run may hold the same W fixed. The same coefficient does not need a new entity class each time its role changes.

## 4. Operations research · Compose before solving

### 4.1 Transport on existing routes

**Paper.** Let $R\subseteq I\times J$ contain the allowed routes. The decision $x_{ij}$ exists only for a pair in R. Minimize total route and handling cost. A supply limit is an inequality. Customer demand is an equality.

$$
\min_{x\geq0}\;\sum_{(i,j)\in R}(c_{ij}+h_i)x_{ij}
$$

$$
\sum_{j:(i,j)\in R}x_{ij}\leq s_i,\qquad
\sum_{i:(i,j)\in R}x_{ij}=d_j,\qquad
x_{ij}\leq u_{ij}.
$$

**Repository · [route_transport.math](https://github.com/moqui-industrial/moqui-math/blob/b363c71dcdb6a2fbeb11331c45024ac083137a8f/test/math/route_transport.math).** This is already close to the paper model.

```text
definition RouteTransport "Transport on the existing routes" : LinearProgram, Optimisation

  let PLANT = {P1, P2},  CUST = {C1, C2, C3}
  let R = {(P1,C1), (P1,C2), (P2,C2), (P2,C3)} ⊆ PLANT × CUST
  let cost ∈ ℝ₊^R,  handling ∈ ℝ₊^PLANT,  limit ∈ ℝ₊^{PLANT×CUST}
  let supply ∈ ℝ₊^PLANT,  demand ∈ ℝ₊^CUST

  min_{x ∈ ℝ₊^R}  Σ_{(i,j) ∈ R} (cost_{ij} + handling_i) x_{ij}
  s.t.
    Supply:  Σ_{j : (i,j) ∈ R} x_{ij} ≤ supply_i   ∀ i ∈ PLANT
    Demand:  Σ_{i : (i,j) ∈ R} x_{ij} = demand_j   ∀ j ∈ CUST
    Limit:   x_{ij} ≤ limit_{ij}                   ∀ (i,j) ∈ R

model route_transport ≔ RouteTransport solved by InteriorPoint
  where cost = (4, 6, 5, 3),  handling = (2, 1),
        limit = [ 20 25  0
                   0 15 25 ],
        supply = (30, 50),  demand = (20, 25, 25)
```

The four shipments in the declared order are (20,10,15,25). Their effective costs are (6,8,6,4). The optimum is 390. The two missing pairs are outside the decision domain. P2 supplies 40 of its available 50, which is valid. Forcing total supply to equal total demand would change this example. In the balanced transportation example that equality is a data condition [5]. Here it would be an erroneous universal rule.

**Try changing one assumption.** Reduce the P2→C2 cap from 15 to 14. P1 would have to provide 31 units, above its limit of 30. The appropriate result is infeasible. A plausible cost printed with a violated balance is worse than a clear diagnosis.

### 4.2 A counterexample to sequential optimization

Two orders each require one unit. Let x and y be the quantities they obtain from the same cheap resource, with $0\leq x,y\leq1$ and $x+y\leq1$. Each remainder uses a private fallback. Order A’s fallback costs 4 per unit. Order B’s costs 10.

$$
\min_{x,y}\;4(1-x)+10(1-y)\quad\text{subject to }x+y\leq1.
$$

Solving A first assigns x = 1. B gets y = 0 and the cost is 10. Solving both orders together gives x = 0, y = 1 and cost 4. Solving both independently and giving both the scarce resource violates capacity. **The difference between 10 and 4 comes entirely from the meaning of composition.**

**Proposal.** Keep an ordinary expression as the first executable target. Permit reusable fragments to contribute expressions and labeled constraints under a single outer solve.

```text
fallback(c,z) ≔ c (1 − z)
min_{x ∈ [0,1], y ∈ [0,1]} fallback(4,x) + fallback(10,y)
s.t.
    Shared: x + y ≤ 1
```

The two local costs have no authority to launch a solver. A future constraint fragment would operate like a family of requirements. The root owns the decision domain and aggregation policy. A separately solved instance can still be an input when the user explicitly intends a sequential policy.

The current higher-order mechanism excludes certain objective-bearing definitions. Preserve that boundary. Do not add two independent objectives just because the two models occur in a bill. Units, priorities and whether the objectives are comparable must be explicit.

### 4.3 Network flow and the same balance in another domain

**Repository · [shortest_path.math](https://github.com/moqui-industrial/moqui-math/blob/b363c71dcdb6a2fbeb11331c45024ac083137a8f/test/math/shortest_path.math).** The shortest path is expressed as unit flow on allowed arcs. The path s → b → a → t costs 1 + 2 + 5 = 8. The divergence at each intermediate vertex is zero.

An oriented incidence matrix B encodes the same relation as the difference of two restricted sums. Use +1 for an outgoing edge and −1 for an incoming edge. Then $Bx=b$. A graph is more than an array of numbers here. It identifies which entries participate, under what orientation and at which vertex. Section 5 uses the same idea for a mesh.

### 4.4 Convexity, integrality and the meaning of success

For $\min_x \|Ax-b\|_2^2 + \lambda\|x\|_1$ with $\lambda\geq0$, each term has a recognizable convex structure. Disciplined convex programming [8] shows how sufficient composition rules can certify classes of problems. Failure to apply such a rule leaves the classification unresolved. It does not establish nonconvexity.

An integer version is a different problem. Maximizing $x$ with $0\leq x\leq1.5$ gives 1.5 over reals and 1 over integers. A solver change cannot silently relax the domain. A feasible incumbent, a certified optimum and a numerical estimate have different meanings. Similarly, an argmin may contain several choices. The value 0 of a constant objective tells you nothing about which feasible point the solver will return.

## 5. CFD and finite elements · Where does the sum live?

### 5.1 Start with a conservation law

**Paper.** Consider transport of a passive scalar φ. Write density ρ, velocity u, diffusivity coefficient Γ and volumetric source s. Specify domain, initial condition, boundary patches and units. One possible continuum model is

$$
\partial_t(\rho\phi)+\nabla\cdot(\rho\mathbf u\phi)
=\nabla\cdot(\Gamma\nabla\phi)+s.
$$

This equation leaves open the numerical method. The applied scientist can write the continuum statement as a description of intent. The executable model also needs a finite domain representation, time levels, discretization and boundary treatment. A mesh refinement can change numerical error without changing the intended physical question.

### 5.2 Finite volume · local balance over faces

For a fixed control volume P, let $Q_P$ be the amount in the cell, $V_P$ its volume, $F_f$ the integrated net flux rate through face f in a chosen global orientation, and $B_{Pf}$ the signed incidence. With a time step Δt and mean source density $s_P$, a backward balance is

$$
\frac{Q_P^{n+1}-Q_P^n}{\Delta t}
+\sum_{f\in\partial P} B_{Pf}F_f^{n+1}=V_Ps_P^{n+1}.
$$

The dimension of every term is amount per time. If a provider supplies flux density, multiply by face area once. If it supplies integrated flux, multiplying again is an error. Reconstructing face values and choosing a time scheme are scientific choices. See the finite-volume treatment [9].

**Proposal · finite index notation.**

```text
balance(P) ≔ (Qnew_P − Qold_P) / Δt
              + Σ_{f ∈ faces(P)} orientation(P,f) F_f
              − volume(P) source_P
balance(P) = 0  ∀ P ∈ Cells
```

With two cells, choose the order left boundary, internal face, right boundary. Set

$$
B=\begin{bmatrix}-1&1&0\\0&-1&1\end{bmatrix},\quad F=(2,2,2)^T.
$$

Then BF = (0,0). Change only the internal flux to 2.25. The balances become (0.25,−0.25). The global sum remains zero. **A check of the total alone misses both local errors.** Reverse an oriented face and its flux together and the balances must be unchanged. The graph-flow language already knows incidence and restricted sums. The geometric binding adds the mesh, owner and neighbor, area and orientation.

### 5.3 FEM · a weak statement over test functions

**Repository · §8.15, excerpt from HeatedPlate.** The symbol v is quantified as a test function. Its trace is zero where u has a prescribed value. A volume source and a boundary term contribute to the same equation.

```text
definition HeatedPlate "Heat in a plate: a source inside, a flux from one side, the others at zero" : PDEs, Analysis

  let r ∈ ℕ,  k, q ∈ ℝ
  let Ω = [0, 1] × [0, 2],  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; cells = (r, 2 r))
  let V = P₂(𝓣),  u ∈ V
  let Γ_q = {(x, y) ∈ ∂Ω : x = 1},  Γ_0 = {(x, y) ∈ ∂Ω : x = 0 ∨ y = 0 ∨ y = 2}
  f(x, y) ≔ 10 sin(π x)

  ∫_Ω k ∇u·∇v = ∫_Ω f v + ∫_{Γ_q} q v   ∀ v ∈ V
  u = 0 on Γ_0

  c ≔ u(0.5, 1)
  X ≔ nodes(V)

model plate ≔ HeatedPlate solved by Fem
  where r = 16, k = 2, q = 5
```

The finite-element author writes a weak form in a chosen space. A compiler can assemble its contributions. This approach has an independent precedent in UFL [7]. It differs from finite-volume face balances even when the underlying differential equation is related. Combining two expressions requires compatible spaces and measures. Merely adding the sampled arrays is not an assembly operation.

**Independent check.** On [0,1] solve −u″ = 2 with zero endpoint values. The exact solution is u(x) = x(1−x). A conforming quadratic space on straight segments can represent that polynomial exactly with adequate quadrature. A linear space on two equal cells has midpoint value 1/4 but gives 1/8 at x = 1/4 instead of 3/16. One matching nodal observation does not validate the field. Measure the error at additional points and under refinement.

### 5.4 Incompressible flow · simultaneous unknowns

**Paper.** For a viscous Stokes problem with a suitable velocity boundary condition, seek velocity u and pressure p satisfying, for all test fields v and q,

$$
\int_\Omega \mu\nabla u:\nabla v
-\int_\Omega p\,\nabla\cdot v
+\int_\Omega q\,\nabla\cdot u
=\int_\Omega f\cdot v.
$$

The two unknowns are coupled. The tests have different roles. If the boundary data leave pressure defined only up to a constant, declare a compatible gauge such as zero mean or a reference pressure. Adding a numerical penalty changes the problem and must be visible. The current language discusses multiple fields and test functions. This particular vector notation and gauge are a paper example, not a claim of parser support.

### 5.5 Simulation followed by a learned correction

A completed CFD field can feed a trained, field-conditioned correction model. This is a different kind of coupling from pressure and velocity in a single solve.

```mermaid
flowchart TD
    G["Geometry and boundary data"] --> P["Physical solver"]
    P --> I["Project field to a grid"]
    I --> D["Conditioned correction"]
    N["Declared noise and schedule"] --> D
    D --> V["Independent physical check"]
    G --> V
    P --> V
```

An explicit projection must preserve or document changes to frame, units, cell/face support, axis order, masks and conservation. A placeholder denoiser proves transport of data. It cannot certify scientific suitability. If the correction must itself satisfy a physical constraint, a final check alone cannot guarantee it. Use a constrained correction, an explicitly specified projection or rejection policy.

## 6. Physical interconnection · when arrows are the wrong first drawing

Two bodies exchange heat through a passive interface. Instead of asking which object calls the other, begin with a shared temperature at an ideal junction and signed flow balance. Modelica’s connection semantics provides a practical precedent for potential equalities and signed flow equations [10].

**Paper.** For two positive conductances $G_1,G_2$ connected to reservoirs at $T_1,T_2$, a junction temperature $T_j$ satisfies

$$
Q_1=G_1(T_1-T_j),\quad Q_2=G_2(T_2-T_j),\quad Q_1+Q_2=0.
$$

With temperatures 100 and 40 degrees and conductances 2 and 1 W/K, the junction is at 80 degrees. The signed heat flows are +40 and −40 W. The components contribute equations to a single solve. If the two conductances sum to zero the inferred division is invalid. The equations may no longer determine a unique temperature.

**Proposal.** A reusable interface may contribute potential equalities and flow balances. Start with explicit equations. Add a connector abbreviation only if its expansion can be inspected. Never reinterpret an existing directed data connection as a joint physical equation. An algebraic cycle inside a declared solve is different from a dependency cycle among independent runs.

### Implicit dynamics

A differential-algebraic model can be written as $F(t,y,\dot y)=0$. Initial values must be consistent with applicable algebraic equations [11]. For example, take $\dot x=-x+z$ and $0=x+z-3$. Starting with x = 1 requires z = 2 and x′ = 1. Substituting z = 2.5 makes the algebraic residual 0.5. A solver may offer consistent initialization. It must report any values it changes.

## 7. Control and identification · an equation can change roles

A discrete-state model $x_{k+1}=Ax_k+Bu_k$ can simulate a known action sequence. In predictive control the very same equation becomes a constraint on unknown future states and controls [12]. In identification the matrices themselves may be the unknowns.

| Question | Given | Chosen or computed |
|---|---|---|
| Simulate | A, B, initial state and controls | State trajectory |
| Identify | Measured states, controls and a chosen error criterion | Estimates of A and B |
| Control | A, B, current state, target and bounds | Feasible action sequence minimizing a cost |
| Compare installed units | Definition revision, experiment IDs and run evidence | Parameter differences under matched operating conditions |

**Paper · one-step control.** With x₀ = 2, x₁ = x₀ + u and −1 ≤ u ≤ 1, minimize $x_1^2+u^2/2$. The free minimum occurs at −4/3. The constrained minimizer is −1, the next state is 1 and the cost is 1.5. Changing the lower limit to −2 changes the solution to −4/3. Receding-horizon operation applies the first move and then uses a new measured state for the next solve.

**Paper · identify a parameter.** Fit y ≈ ax by least squares with x = (1,2) and y = (2,5). Then $\hat a=(x^Ty)/(x^Tx)=12/5$. The fitted values are (2.4,4.8) and the residual sum of squares is 0.2. A downstream controller can bind that estimate as a fixed value. The original model and its identification evidence remain separately queryable.

A comparison among five reactors needs a fixed model structure, compatible units, a regime label and recorded experimental conditions. An unqualified change in a matrix entry is not evidence that the underlying equipment changed.

## 8. Statistics and learning · overloaded symbols need a context

### 8.1 Terms in a statistical model

The statistical formula tradition of Wilkinson and Rogers and the R formula language [13] gives operators special meanings. In an R model formula, `a*b` expands to the main effects of a and b and their interaction. As arithmetic on two numbers, the same spelling gives a product.

For scalar predictors, write the intended model in ordinary mathematical notation first.

$$
\eta_i=\beta_0+\beta_1 a_i+\beta_2 b_i+\beta_3 a_i b_i.
$$

For a = 2, b = 3 and coefficients (1,2,3,4), the design row is (1,2,3,6) and η = 38. Categorical predictors require explicit contrasts and reference levels. Preserve the mapping from terms to columns. A scientific user must be able to inspect it. Do not silently import the statistical meaning of * into general arithmetic.

### 8.2 A probability statement is not a request for a random draw

**Paper.** Let $y_i\mid x_i,\beta,\sigma\sim\mathcal N(x_i^T\beta,\sigma^2)$. This can describe how existing observations contribute a likelihood. Simulating future observations and estimating parameters are separate requests. A posterior also needs priors and an inference procedure. A draw needs a reproducibility policy.

For one observed y = 2 with mean 1 and standard deviation 1 the negative log likelihood is $(1+\log(2\pi))/2$. Dropping a parameter-independent constant may leave a minimizer unchanged but changes a reported absolute likelihood. Record which value a result represents. Keep current explicit random draws distinct from a future distributional relation.

### 8.3 Named axes and neural architectures

Named Tensor Notation [14] illustrates how axis names can make attention, convolution and full network diagrams easier to inspect. Suppose Q has axes (query,feature) and K has axes (key,feature). The scores have axes (query,key). The reduction is over features. A row-wise probability normalization reduces over keys.

$$
S_{ij}=\frac{\sum_d Q_{id}K_{jd}}{\sqrt{D}},\qquad
P_{ij}=\frac{\exp S_{ij}}{\sum_{r\in\mathrm{Keys}}\exp S_{ir}}.
$$

A square matrix can have the correct shape and the wrong semantics. If Q = I and K has rows (1,2) and (3,4), the unscaled product QKᵀ has rows (1,3) and (2,4). Using QK gives the wrong answer without any dimension error. Keep distinct the domain of positions and the semantic role of an axis. A user may intentionally identify two axes through an explicit map.

### 8.4 A family of operators and a state transition

**Paper.** A routed expert block chooses ordered indices and weights from the current input. For a finite family $f_e$, the output can be written

$$
y=a(x)g(x)+\sum_{j=1}^{k}w_j(x)f_{I_j(x)}(x).
$$

The family can be fixed at model construction while the winners change for each token. A macro can generate the selection plan. The selected indices are still runtime data. An equivalent categorical diagram must preserve the pairing between each selected expert and its coefficient.

A recurrent layer may instead take a state and emit a new state plus an output. It is often clearer to write $s_t=F(s_{t-1},u_t)$ and $y_t=G(s_t,u_t)$ than to use a loop. A causal state recurrence, a simultaneous equilibrium and a cyclic dependency between already solved models need distinct semantics. The previous composition plan includes concrete DeepSeek V4 and Qwen4 MoE tests for this distinction.

## 9. External records · make the projection explicit

An article in an agreement has an identity independent of its title, text, translations and associated graph vertices. An authorized CategoryObject can identify the record. A selected projection determines what to read. A snapshot identifies the actual data used. These are three separate facts.

**Proposal.** Start from a named article role, choose an approved body projection and tokenizer, and apply an encoder. The identical encoder should also accept a prepared numeric batch. In a diagram the attention or pooling mask must travel with the tokens. A single chain that discards the mask may be shorter and wrong.

```text
batch ≔ Tokenize(Body(article))
H ≔ Encoder(batch)
z ≔ Pool(H, batch.mask)
score ≔ Head(z)
```

The developer owns credentials, retrieval, decoding and the implementation of the tokenizer. The scientist can choose an available tokenizer or skip the step if compatible tokens already exist. A changed tokenizer may require another embedding table even when the vocabulary has the same cardinality. A learned embedding intended for training must remain connected to its gradient.

## 10. When to choose formulas, macros or categories

A reusable definition can represent a family $f_\theta:X\to Y$. Giving θ specializes the family. Applying the specialized map to x produces a value. A named instance can retain θ, its provenance and revision. An occurrence inside a larger definition can be expanded without creating a standalone run.

| What you want to do | Best starting notation |
|---|---|
| Inspect a new equation | A formula with local names |
| Apply a residual wrapper to several operations | A definition with a typed operator formal |
| Express a stack of known blocks | An ordered indexed family |
| Inspect which path a value follows | A diagram of arrows, with products or pairing when needed |
| Discover models implementing a role | A published pattern and its typed realizations |
| Fit several pieces under shared restrictions | Contributions assembled into one problem |
| Feed a solved result into a different engine | Explicit connections between instances |
| Interconnect dynamic components | State transitions or declared physical coupling equations |

Category theory supplies a useful vocabulary for interfaces and composition. Research on open dynamical systems and wiring diagrams [15] gives a concrete mathematical precedent. A numerical equality for one fixture is a test of the implementation, not a proof of functoriality. The current §11.14 diagram notation can disappear into formulas without needing a new record for every arrow. A deliberately published categorical diagram has a separate requirement for identity, discovery and substitution.

## 11. What should the editor show?

**Proposed reading view.** The equation remains primary. A user can ask for more detail at the selected symbol or expression.

| User selects | Explanation to display |
|---|---|
| x in a transport line | Nonnegative decision on four allowed routes, with the enclosing objective and constraints |
| j in a restricted sum | Locally bound, restricted by the outer plant i and the route set |
| F in Residual | Domain, codomain, actual realization and shared parameter identities |
| p in a flow model | Unknown pressure field, mesh, function space and gauge status |
| An equality | Definition, condition, simultaneous equation, comparison or instance binding, as determined by grammar |
| A run result | Numerical status, selected provider, revision, inputs, tolerances and evidence |

The author should be able to type an accessible text form and see conventional notation without changing the saved meaning. A pretty renderer must never guess a missing operator. For instance, a real exponent, a layer superscript and a unit exponent need distinct interpretations. Local context takes priority over globally registered aliases. The existing `×` overload for a product of arrows and a vector cross product is a good test.

### A practical writing checklist

1. Give each index its domain. Specify the order only when the rule depends on order.
2. Distinguish a known coefficient, an unknown, a test variable and an observation.
3. Identify the operation that combines components. Explain whether it shares values, unknowns, equations, parameters or state.
4. Name an output and a check that would falsify your intended interpretation.
5. Keep the chosen solver and the installed compute engine visible in the run record. Do not let a backend silently change the formulation.
6. When a shorthand is ambiguous, inspect its expansion or use the explicit form. Document the modeling assumption that removes the ambiguity.

## 12. Sources and limits of the evidence

The sources below are grouped by their role in the design. The examples, numerical witnesses and proposed syntax in this guide are original unless labeled as repository excerpts. The design recommendations are inferences to test with users. No multi-domain usability trial was performed for this guide.

1. [Chalk: Materials and Concepts in Mathematics Research](https://doi.org/10.7551/mitpress/9780262525381.003.0006). Observations of mathematical communication and material practice.
2. [On the different ways that mathematicians use diagrams in proof construction](https://doi.org/10.1080/14794802.2012.657438). Task-based research with eight mathematicians. Useful evidence for optional diagram views, with no universal preference claim.
3. [What Is Needed for Intra-document Disambiguation of Math Identifiers?](https://aclanthology.org/2024.lrec-main.1522/). Empirical work on positional and structural evidence in written formulas.
4. [GAIMME, second edition, SIAM and COMAP](https://www.siam.org/media/wwjd5o2k/gaimme-2nd-ed-final-online-viewing-color.pdf). Applied modeling guidance on assumptions, implementation, assessment and revision.
5. [Balanced transportation example](../test/math/plan_transport.math) and [A Modeling Language for Mathematical Programming](https://www.jstor.org/stable/2632268). Indexed decisions and constraints, and separation of data from a general formulation.
6. [JuMP: A Modeling Language for Mathematical Optimization](https://arxiv.org/abs/1508.01982). An alternative design for translating algebraic optimization models into solver operations.
7. [Alnæs et al., Unified Form Language](https://arxiv.org/abs/1211.4047) and [UFL documentation](https://docs.fenicsproject.org/ufl/). Weak forms and finite-element discretization.
8. [Grant, Boyd and Ye, Disciplined Convex Programming](https://web.stanford.edu/~boyd/papers/disc_cvx_prog.html). Sufficient rules for recognizing structure in composed optimization expressions.
9. [CFD Direct, the finite volume concept](https://doc.cfd.direct/notes/cfd-general-principles/the-finite-volume-concept), [advection discretisation](https://doc.cfd.direct/notes/cfd-general-principles/advection-discretisation) and [OpenFOAM discretization schemes](https://doc.openfoam.com/2212/tools/processing/numerics/schemes/). Physical balances and numerical choices.
10. [Modelica 3.6, chapter 9](https://specification.modelica.org/maint/3.6/connectors-and-connections.html). Connection sets, potentials and signed flow equations.
11. [SUNDIALS IDA, mathematical considerations](https://sundials.readthedocs.io/en/latest/ida/Mathematics_link.html). Residual formulation and consistent initialization.
12. [OSQP model predictive control example](https://osqp.org/docs/examples/mpc.html). Receding-horizon quadratic programs with dynamics and bounds.
13. [Wilkinson and Rogers, Symbolic Description of Factorial Models](https://academic.oup.com/jrsssc/article/22/3/392/6882728) and [R statistical model formula semantics](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/formula.html). Domain-specific interaction operators and design terms.
14. [Named Tensor Notation](https://arxiv.org/abs/2102.13196). Named axes, contraction and neural network examples.
15. [Vagner, Spivak and Lerman, Algebras of Open Dynamical Systems on the Operad of Wiring Diagrams](https://arxiv.org/abs/1408.1598). A formal account of assembling open systems.
16. [MIT network flows notes](https://math.mit.edu/~goemans/18310S15/flows.pdf). Directed flow and conservation, supporting the graph example in §4.3.

For implementation, read the [agent plan](NotationPlan.md) and its [verification register](notation-verification.csv).
