# Relations in 𝔹 for another component

How another component of MR Moqui, such as mantle-compliance, uses the boolean semiring of moqui-math (Language.md
8.18 and 8.19) without a second implementation of it. JavaScript orchestrates, the engines compute, `.math` states
the mathematics and the entities of moqui-math keep it. The consumer packs no bit and computes no product.

## 1. What moqui-math gives and what it does not

| moqui-math | The consumer |
|---|---|
| Sets with members in a stated order, relations `R ∈ 𝔹^{A×B}` | What a member, a set and a pair mean |
| `R · S`, `R⁺`, `R*`, `∧`, `∨`, `¬`, `|R|`, `∀`, `∃`, `∃!`, subsets with `≔` | Which formulas to run, and when |
| Buffers of docs/BooleanBufferContract.md, read and written by the engines | Where its classifications come from |
| Runs that record their model's hash and their members (E031 on reuse) | When a result is out of date for its own reasons |

moqui-math holds no concept of the consumer's domain: no hook, rule, region, norm or approval. The two planes below
are relations, and their reading is the consumer's.

## 2. The two planes

Language.md 8.19 has the formulas, a worked example with its values and the reading of each result. In short, with
the occurrences P (one member for each occurrence of a bill of materials, also two of the same product), the
features K and the targets R:

```
definition TwoPlanes : LinearAlgebra
  let P, K, R be sets
  let H ∈ 𝔹^{P×K}
  let Y, N ∈ 𝔹^{K×R}
  C ≔ H · Y
  E ≔ H · N
  both ≔ C ∧ E
  open ≔ ¬C ∧ ¬E
model two_planes ≔ TwoPlanes solved by Direct
```

`solved by Direct` runs on Faer; Reference and Candle give the same values. No solver runs: these are products of
the semiring, computed for every occurrence at once.

The product meets the columns of H and the rows of Y: both are over K, declared once. A relation declared over
another set with as many members, `Y ∈ 𝔹^{F×R}` with F not K, is refused at the translation (`M004`), as it would pair
the i-th feature of H with the i-th member of F whatever they are (Language.md 5).

## 3. Calling it

1. **Once:** `moqui.math.MathServices.load#Math` with the text and `persist: true` (and `replace: true` when it
   changes). The model is then records; the consumer keeps only its `mathModelId`.
2. **Each time:** `moqui.math.MathServices.run#MathModel` with `mathModelId`, the members of the sets and the data
   in `inputs`, and the names wanted in `outputs`:

```javascript
const run = ec.service.sync().name("moqui.math.MathServices.run#MathModel").parameters({
    mathModelId: "two_planes",
    inputs: { P: occurrences, K: features, R: targets, H: h, Y: y, N: n },
    outputs: ["C", "E", "both", "open"]
}).call()
```

   - **Sets:** arrays of member ids, in the order of the rows and columns of the data. The order is part of the
     data: the row i of H is the member i of P.
   - **Data:** nested arrays of 0 and 1 (row-major, a row for each member of the first set), or buffers (section 4).
   - **Results:** below `moqui-math@inline-result-bytes` (64 KiB by default) the results come back as nested arrays of
     0 and 1. Above it a result in 𝔹 is a `.bits` buffer with its manifest; `results.C` then holds `location`,
     `manifest`, `shape`, `dtype: "bool"` and `sha256`, and the run's records point to it (`TensorContent`,
     `TCntBoolBitmap`, `TaeBoolPacked`).

## 4. Buffers instead of arrays

For large classifications the data can be `.bits` files of docs/BooleanBufferContract.md under the data root, listed
with their manifests in a directory manifest, and named in the model:

```
model two_planes_from_buffers ≔ TwoPlanes solved by Direct
  where in "two-planes/" verified by "manifest.json":
    H ← "H.bits",  Y ← "Y.bits",  N ← "N.bits"
```

Each axis over a set carries the `memberDigest` of its members. The engine compares it with the members the run
has, those given in `inputs` or else those of the model, and refuses another order or another revision of the set
(`E020` with `BB006`). Two relations are never paired because they have the same length (Language.md 5: arrays over
two sets of the same size are `M004`).

A consumer that writes buffers outside moqui-math follows the contract alone: rows packed LSB0, rows aligned to the
byte, zero padding, SHA-256 of the payload, the member digest of each axis. With 139 targets a row of a plane is 18
bytes, two planes 36 bytes for each feature.

## 5. Reusing a result

A result of one run can be the input of another (`inputs: { X: { mathModelRunId, symbol: "C" } }`, Language.md
11.8). It is refused with `E031` when the model that computed it changed after the run, or when the members of its
sets, or their order, are not the same now. It is never read in another way. A buffer result is read back by the
checks of its contract.

## 6. Limits today

- A model stored with its data as `MatrixComponent` or `TensorElement` records needs every element, zeros included:
  an element missing is `E015`. These entities are not a sparse form today. The sparse form of a relation in the
  database is a graph's `GraphVertex` and `GraphEdge`; `get#GraphMatrix` gives its adjacency matrix.
- The engines hold relations as rows of 64-bit words. The sparse checks (BM23) compare them with lists of pairs on
  relations up to 300 × 300 at every density, and on graphs given by their edges.
- `R*_{x,y}` written without a name for `R*` is not read yet: `Q ≔ R*`, then `Q_{x,y}`.

## 7. Shared fixtures

`test/fixtures/two-planes/` holds the example of Language.md 8.19 as buffers: `H.bits`, `Y.bits`, `N.bits`, their
manifests, the directory's `manifest.json`, and `expected.json` with the sets and the pairs of `C`, `E`, `both` and
`open`. They were written by the contract alone, outside the engines. `test/MathBooleanContract.spec.js` runs them
from JavaScript, as arrays and as buffers, and checks a reordered set is refused.
`crates/math-engines/tests/two_planes.rs` checks the same values on the three engines.
