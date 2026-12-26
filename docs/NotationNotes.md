# Notation plan · design note and baseline (N0)

*26 December 2026.* The design note that [NotationPlan.md](NotationPlan.md) §0 asks for before the first change, and
the baseline of §1. Read after the [user guide](NotationFirst.md). The register of checks is
[notation-verification.csv](notation-verification.csv).

## The five questions

**1. Two local optima cost 10; one assembled problem costs 4. Who owns the shared constraint?**
Two orders each need one unit; x and y take it from one cheap resource with x + y ≤ 1; each remainder goes to a
private fallback, 4 per unit for A and 10 for B. Solving A first gives it the resource (x = 1); B then pays 10. One
problem, min 4(1 − x) + 10(1 − y) under x + y ≤ 1, gives the resource to B (y = 1) and costs 4. The difference is
only the meaning of composition. The shared constraint belongs to the root that owns the decisions x and y and the one
objective; a fragment may contribute a term or a labelled constraint, never a solve of its own. The guide's text of
§4.2 translates today as written (a function `fallback(c, z)` and one `min` with a `Shared` constraint); running it
and checking 4 is N3.

**2. The total flux error vanishes while both cells are wrong. What reconstructs the balance?**
Two cells, faces in the order left boundary, internal, right boundary, B = [[−1, 1, 0], [0, −1, 1]], F = (2, 2, 2):
BF = (0, 0). With the internal flux 2.25 the balances are (0.25, −0.25): each cell is wrong, the sum is still 0. A
check of the total misses both. What reconstructs the balance is the incidence: the cell, the face, the owner and
neighbour of each face and its sign in a declared global orientation (MeshKCellIncidence and the graph incidence of
get#GraphMatrix), with the face area applied once when a provider gives a flux density. Reversing one face and its
flux together must leave the balances unchanged.

**3. A categorical expression may vanish in translation, while a published pattern keeps its identity. Why both?**
`add ∘ (id × F) ∘ duplicate` (Language.md 11.14) is a way of writing x + F(x): the translation rewrites it to the
records of the formula, and nothing is lost, because the formula is the meaning. A published pattern
(PatternResidualBlock, 11.16) is a claim that other definitions implement a role: it must be found, listed and
substituted later, so it is a MathModelDef with MdctImplements rows, never rewritten away. Writing an arrow does not
publish anything; publishing is a separate act with its own records.

**4. What must survive the expansion of Linear(W, b)(x)? And a parameter tied across occurrences?**
Which arguments are fixed parameters (W, b) and which is the input (x); for each parameter whether it is given,
shared or trained; the occurrence each record comes from, for diagnostics and for the bill of the composite; the
order of application. A parameter tied across two occurrences is one Parameter (or one array) that both expansions
read: one gradient, the sum of both contributions, and one update. MC08 checks it: one weight read by two copies gets
gradient 25 and one SGD step to 0.75, while the states of the copies stay their own. Two untied occurrences are two
records even with equal values.

**5. What is supported verbatim, what is ambiguous, what is reused?**
Supported as written: route_transport.math (§4.1; 390 with the shipments (20, 10, 15, 25)), the shortest path as unit
flow (§4.3), the Residual of §11.14 with (3, 8) and (2, 4), HeatedPlate (§5.3), the fallback problem of §4.2 (it
translates; its value is N3), and since MC31 the article form `t ≔ Body(article)` (11.17). Not accepted:
`Linear(W,b)(x) ≔ W x + b` is M002 today (`expected ≔` after `Linear(W,b)`). Ambiguous if accepted carelessly:
`Linear(W,b)(x)` could read as the product of `Linear(W,b)` and `(x)` (today an undeclared `F(c)` is an unknown
operation, M016, never a product); `×` is a product of sets, of vectors and of arrows; `n` a local name or a boundary normal;
`2 m` a unit or a product. Reused: the occurrence expansion of compose.rs (hygienic names, shared bindings), the
formals of 11.13 (an operation as an argument), the arrow rewriting of 11.14, `uses` from the database (11.11), the
vocabulary of the database (MathVocabulary), and the services check#Math, translate#Math (sourceMap),
load#Math, read#MathModel and run#MathModel.

## Baseline

The plan reviewed b363c71. This component has since moved: the work of 26 December (formals from the database and
their units, arrows, routing and recurrence, patterns in a use, the catalog in use, the record of a CategoryObject,
scoped synchronization, a record of Moqui as an input) is recorded in [Verification.md](Verification.md) and
[composition-verification.csv](composition-verification.csv). Where a notation check is already covered by one of
those, its row in notation-verification.csv names the earlier evidence instead of repeating it.

### The documentation conflict of §2.1

The description of `load#Math` said that a text with only models took its definition from the copy of the source
under `dbresource://math/defs/`. The code reads the definition's records (Language.md 11.4 and 11.11), and two
regression specs prove it: MathPersist.spec.js "a definition can be used before its first model and without its
source" overwrites the copy with an invalid text and instantiates the definition from its records, and
MathStoredComponents.spec.js deletes the copies of the components before composing them. The runs read the records
at each call (Language.md 11.5), so a restart changes nothing of it. The stale description was corrected; no code
changed.
