# Boolean algebra in the engines (BM0, BM2–BM4)

How moqui-math computes with finite sets, predicates and relations as bits, without changing the language. The
mathematician writes sets, quantifiers and relations (Language.md 8.18); the compiler writes the same Transformation
records as before; an engine may choose a packed boolean representation to evaluate them. This document is the
survey of what exists (BM0), the choices made and excluded, and the kernel of `crates/math-engines/src/boolean`.

## 1. The principle

For a finite set U, the subsets of U and the boolean functions on U are the same thing:

  𝒫(U) ≅ 𝔹^U,  S ↦ χ_S,  χ_S(u) = 1 ⇔ u ∈ S.

A relation R ⊆ A × B is a boolean matrix, an n-ary relation a boolean tensor, a graph G = (V, E) a relation on V.
The operations of sets are then operations on bits, many elements at a time:

| Mathematics | Bits | |
|---|---|---|
| S ∪ T, S ∩ T, S ∖ T, S △ T | `a \| b`, `a & b`, `a & !b`, `a ^ b` | a word at a time |
| U ∖ S | `!a`, the bits after the last member cleared | |
| \|S\| | the count of ones | `count_ones`, the POPCNT instruction where the processor has it |
| ∃ u ∈ U: χ(u), ∀, ∃! | some word non-zero, the count equal to \|U\|, the count equal to 1 | |
| S ⊆ T, S ∩ T = ∅ | `a & !b == 0`, `a & b == 0` for every word | |
| (R ⊙ S)ᵢⱼ = ⋁ₖ Rᵢₖ ∧ Sₖⱼ | each row of the result the union of the rows of S that row i of R selects | |
| R⁺, R* = I ∪ R⁺ | Warshall's algorithm on packed rows; a breadth-first search by frontiers | |

**Same set, never same length.** Two characteristic functions combine only when they are drawn from the same set: the
same members in the same order (Language.md 8.18, BM1). Two masks of equal length over different sets, or over the same
members in another order, are refused, never aligned silently. The identity of a set is the digest of its members'
ids, the one the boolean buffer contract writes as `memberDigest` (docs/BooleanBufferContract.md); a set without ids
(the positions 0 … n − 1) equals only another such set of its size.

**The boolean product is not the numeric one.** `TtMatrixProduct` keeps its meaning (sums of products of numbers).
The product of the boolean semiring (∨, ∧), the composition of relations, is another operation; the language will name
it (section 6), never infer it from the element type of its operands.

## 2. What already exists (BM0 survey, at 7a9f801)

### 2.1 In the language and the seed

| Kind | Records |
|---|---|
| Element-wise logic | `TtTensorLogicalAnd`, `…Or`, `…Xor`, `…Not`; `TtTensorBitwiseAnd`, `…Or`, `…Xor`, `…Not` (integers or booleans) |
| Comparison to boolean | `TtTensorEq`, `…Ne`, `…Lt`, `…Le`, `…Gt`, `…Ge`; `TtTensorIsNan`, `TtTensorIsInf` |
| Boolean to number, selection | `TtTensorIndicator` (𝟙), `TtTensorWhere`, `TtTensorNonzero`, `TtTensorIndexSelect`, `TtTensorIndexFill` |
| Reductions | `TtTensorAny` (of all or along an axis); `TtForAll`; ∃! as a count equal to 1 (B1) |
| Sets | `TtMembership`; computed subsets as boolean tensors with purpose `TpSubset` (B2); the quantifiers over finite sets (B1) |
| Constraints | `TtAllDifferent` and the relations of the constraint solvers |
| Element type | `DtBool` (`TensorDataType`) |
| Graphs | `Graph` with its adjacency, incidence and Laplacian matrices (`graph.rs`, `MatrixKind`), searches, components, paths |

### 2.2 In the engines

- **Reference** (`eval.rs`): a boolean is a number 0 or 1 in a `TensorData` of `f64`; the logical operations,
  `TtTensorAny` and the comparisons work element by element on those numbers. A boolean of n elements takes 8n bytes.
  Since BM2 the logical operations go through the kernel (section 6).
- **Faer**: the same `TensorData`, the linear algebra its own.
- **Candle** (`candle_provider.rs`): booleans as tensors of numbers; ∧ as a product, ∨ as a maximum, ¬ as the comparison with zero.
- **Graphs** (`graph.rs`, feature `graph`): searches on adjacency lists (petgraph); matrices as `TensorData`.

No engine had a packed representation: no bitset crate is a dependency, and every boolean is a number in memory.

### 2.3 Around the engines

- Binary contents: `TensorContentType` (Npy, Zarr, Safetensors, ArrowIpc, CBOR, Manifest), `TensorArrayEncoding`
  (JSON, CBOR, MessagePack); `src/contents.rs` reads `.npy` and `.safetensors` checked by SHA-256 (docs/ContentArchitecture.md).
- mantle-compliance packs its yes/no planes into `Uint32` words and writes them as hex strings in the JSON of
  `Matrix.componentArray` (`Applicability.js`): the first consumer of the boolean buffer contract (CB1, CB3).
- Dependencies at hand: `sha2` and `serde_json` (now direct dependencies of math-engines), `petgraph` (optional).

## 3. Choices

| Technique | Decision | Why |
|---|---|---|
| Words of 64 bits, native Rust | **Adopted** (BM2) | the operations above are a line each; no dependency; the compiler vectorizes loops over words |
| `count_ones` for \|S\| and ∃! | **Adopted** | it is POPCNT where the processor has it |
| Row-OR product of the boolean semiring | **Adopted** (BM3) | O(nnz(R) · ⌈\|C\| / 64⌉): sparse rows of R cost little, dense rows of S a word at a time |
| Warshall on packed rows | **Adopted** (BM4) | O(n² · ⌈n / 64⌉), the reference closure; one pass, no allocation per step |
| Breadth-first search by frontiers | **Adopted** (BM4) | the reach of a few vertices without the whole closure |
| GraphBLAS (SuiteSparse) | **Reference, not a dependency** | its semiring formulation is the model of section 1; a C library to build and link is justified only if BM7 shows sparse graphs the kernel cannot serve |
| `fixedbitset`, `bitvec` | **Benchmark only** (BM7) | equivalent to the kernel's words; adopted only if measurably faster |
| `roaring` | **Benchmark only** (BM7) | compressed sparse sets; a candidate for very sparse sets of millions of members |
| Apache Arrow | **Bit order only** | rows use Arrow's LSB0 order; the buffer is not an Arrow array (contract, section 1) |
| SIMD by hand, AVX | **Excluded for now** | the compiler's vectorization first; measured in BM7 before any unsafe code |
| BDDs, tropical semirings (min-plus, max-plus) | **Later** (P2) | the semiring is a parameter of the product to come (section 6); no use yet |

## 4. The kernel (`crates/math-engines/src/boolean`)

| Type | Is | Operations |
|---|---|---|
| `Universe` | a finite set: its size, and the digest of its members' ids when they have ids | `of(members)` (a member twice refused), `indices(n)`, `member_digest()` |
| `Subset` | S ⊆ U as χ_S in words | `empty`, `full`, `of`, `from_bools`; `union`, `intersection`, `difference`, `symmetric_difference`, `complement`, and in place `union_with`, `intersect_with`, `difference_with`, `symmetric_difference_with`; `contains`, `is_subset`, `is_disjoint`; `cardinality`, `any`, `all`, `exactly_one`; `positions` |
| `Relation` | R ⊆ A × B as rows of words | `empty`, `identity`, `of`, `from_bools`; `union`, `intersection`, `difference`, `transpose`; `product` (⊙); `closure` (R⁺), `star` (R*), `reach`; `row`, `cardinality`; `bytes_for` |
| `BoolArray` | χ : A₀ × … × Aₙ₋₁ → 𝔹 of any rank | `from_elements`, `get`, `set`, `to_bools`; `and`, `or`, `xor`, `not`, `any`, `count`; `encode` and `decode` by the boolean buffer contract; to and from `Subset` and `Relation` |

Invariants and refusals:

- The bits after the last member of every row are zero; a complement never creates elements outside the set.
- Operands drawn from different sets are refused with a message; a relation that is not on one set has no closure.
- Sizes are counted with checked arithmetic and memory is reserved before it is used: a size that cannot be counted or
  reserved is a refusal, never an abort. `Relation::bytes_for` gives a caller the bytes to compare with its budget
  (`RunBudget.max_tensor_bytes`) before it builds one.
- `BoolArray::decode` checks a buffer in the contract's order (BB001 … BB008) and allocates nothing for the bits
  before the size is within the reader's limit; the bits are used only after the checksum.

The layout in memory is the kernel's own (words of 64 bits, rows word-aligned); the persistent layout is the
contract's (bytes, rows byte-aligned). `encode` writes the same bytes on every machine (`to_le_bytes`).

## 5. Verification

`crates/math-engines/tests/boolean_kernel.rs` checks the kernel against oracles that share none of its code:

| Check | Oracle |
|---|---|
| Every operation on the 32 × 32 pairs of subsets of a set of five; De Morgan | `BTreeSet` |
| Associativity, distributivity, absorption on the 32³ triples | the laws |
| Sizes 0, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127 … 513: complement, cardinality, padding of the bytes written | counts |
| Different sets of equal size, the same members in another order, positions against members | refusals |
| The boolean product of rectangular relations with sizes 0 … 130, identity, transposition, associativity, distributivity | the product by its definition |
| R⁺, R* and reach on ten graphs (empty, one vertex, a loop, isolated vertices, a path past a word, a cycle, disconnected, directed, undirected, parallel edges) and a renumbering | a breadth-first search on adjacency lists |
| Sizes past the machine | refusals before allocation |
| Every frozen fixture of the contract read, and written back to the same bytes and manifest; every invalid case refused with its code | `test/fixtures/boolean` |

## 6. The kernel in the Reference and Faer engines

The benchmarks (docs/BooleanBenchmarks.md) showed that converting between numbers and bits costs as much as one
operation on numbers: the kernel helps only when booleans stay packed from one transformation to the next. So the
evaluator (`eval.rs`, shared by Reference and Faer) keeps, beside its numbers, the packed values of logical operations:

- `TtTensorLogicalAnd`, `…Or`, `…Xor` on operands of the same shape, and `TtTensorLogicalNot`, are computed by the kernel
  a word at a time; an operand left packed by another logical operation is used as it is, any other is packed once
  (true where it is not zero, as the evaluator always read booleans).
- `TtTensorEq`, `…Ne`, `…Lt`, `…Le`, `…Gt`, `…Ge` of two arrays of one shape, or of an array and a number on either
  side, give their bits directly, element by element, without the numbers 1 and 0: the comparison that starts a chain
  (`(a < b) ∧ (b ≠ 0)`, `∃ x ∈ N: a_x ≥ b_x`) is packed from the start. Equality and order are the ones of the
  evaluator at the point, and a value that is not one at a point is refused as before.
- `TtTensorAny` of all the elements of a packed operand is a look at its words; ∀, which the compiler writes as
  ¬∃¬, is the same look.
- An operation that needs numbers (𝟙, `where`, a sum, an output) gets the numbers 1 and 0, computed once.
- A scalar, operands of different shapes (which the evaluator broadcasts), `any` along an axis, an operand put in place
  of a record: the evaluator computes them on numbers as before.
- What an integral, a function value or a rule computes again at each point forgets its packed values with its numbers.

The values are the same as before, on every engine; `tests/packed_logic.rs` checks chains of ∧ ∨ ⊕ ¬ and ∃ on masks
of 1 to 1000 elements, and the comparisons of arrays and numbers with ∃ and ∀ over them, against their definition
and against Candle, and fails when the packed path computes otherwise (checked by changing `<` into `≤` in it).
Candle keeps its booleans as numbers on its device.

**Relations in the language (Language.md 8.19).** `R · S` of two operands in 𝔹 is `TtRelationProduct`, `R⁺` is
`TtRelationClosure` and `R*` is `TtRelationReflexiveClosure`; the semiring is the declared type's, so a number on
either side keeps `TtMatrixProduct`. The evaluator computes the three always packed, with `Relation::product`,
`closure` (Warshall on packed rows) and `star`; a vector is one row on the left and one column on the right. Candle
computes them on its tensors: the product of 0 and 1 compared with 0, and R⁺ by ⌈log₂ n⌉ squarings, with no value
read back to the host. `tests/relations.rs` checks the product, R², the image and preimage of a subset, R⁺, R*
and `(R*)ᵀ · R` on random relations of 1 to 130 members and three densities against their definitions (paths by
breadth-first search), and the examples of 8.19, on Reference, Faer and Candle.

**Counts.** `𝟙(m)` of a packed operand stays packed until an operation asks for numbers, and a sum of all the
elements of a packed array is the population count of its words: `|S|`, `∃!` (a count equal to 1) and `Σ 𝟙(…)`. A
sum along one axis of a matrix stays on numbers. `tests/packed_logic.rs` checks sets of exactly k members, for k =
0, 1, 2, 63, 64, 65, 127, 128, 129 and 10 000, in carriers with and without a partial last word, against counts made
element by element, and fails when the count is computed otherwise (checked by adding 0.5 to it). An early exit of
`∃!` at the second member was considered and left out: the count of a word is one instruction, and stopping would
save at most the remaining words of one array.

**The comparison's temporary buffer.** `packed_comparison` decides each element into a `Vec<bool>` before writing the
words. Writing each bit straight into its word was measured on 4 000 000 elements (`(a < b) ∧ (b > 0)` and its
count, Reference, best of 5): 0.518 s both ways, the time being in reading the inputs. The buffer was kept.

**Sets on both sides.** The engines see lengths only: the compiler refuses two arrays over two different sets of one
length element by element, the comparisons and ∧ ∨ ⊕ included, from the text and from a component of the database
(Language.md 5, `M004`).

**Dense and sparse (BM23).** `tests/dense_sparse.rs` compares the kernel's rows of words with lists of pairs computed
apart (a product by the union of rows, paths by breadth-first search), for relations up to 300 × 300 at densities
0, 0.1 %, 1 %, 10 %, 50 %, 90 % and 100 %: the pairs, `|R|`, `R · S`, `R²`, `Sᵀ`, `R⁺`, `R*`, ∪, ∩, ∖ and what is
reached from a subset; and graphs given by their edges (directed or not, parallel edges, loops, weights) against
`R*`, `R · R` and `|R*|` of their adjacency matrix on Reference, Faer and Candle. No sparse representation is added:
the measures of docs/BooleanBenchmarks.md do not ask for one. In the database the sparse form of a relation is a
graph's edges; `MatrixComponent` and `TensorElement` of a model need every element (docs/RelationsForConsumers.md).

## 7. Not yet done

- **Persistence** is done (BM5): `.bits` files read by `where in` and written for large boolean results, with the
  seed values `TCntBoolBitmap` and `TaeBoolPacked` (docs/BooleanBufferContract.md, section 7).
- **Benchmarks** through the server (docs/BooleanBenchmarks.md, measure 7).
