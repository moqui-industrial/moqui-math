# Boolean buffer contract (BM5, draft 1)

The persistent form of a boolean array of moqui-math: a characteristic function χ : K → 𝔹 (a subset of a finite set,
Language.md 8.18), a boolean matrix (a relation R ⊆ A × B), a boolean tensor (an n-ary relation). One contract for every
reader and writer, in Rust and in JavaScript, so that two components never exchange bitmaps by a private format.

The contract is general: it says nothing of what the bits mean. A component that gives them a meaning (mantle-compliance's
K3 planes, a graph's adjacency, an applicability matrix) keeps that meaning in its own records and manifests; the buffer
carries only its shape, its axes' identity and its bits.

Status: **draft 1**, proposed by moqui-math for the first consumer, mantle-compliance (CB1, CB3). Fixtures and expected
values are in `test/fixtures/boolean/`; `crates/math-engines/tests/boolean_contract.rs` and
`test/MathBooleanContract.spec.js` check them independently of each other. The implementation in the engines (BM2, BM5)
follows this text; a change of the layout is a new `version`.

## 1. Layout

A buffer is the payload of a boolean array of rank n ≥ 1 and shape `[d₀, …, dₙ₋₁]`.

- **Rows.** The last axis is packed; every index of the leading axes `(i₀, …, iₙ₋₂)` is one row, in row-major order
  (the last leading index varies fastest). A rank-1 array is one row. The number of rows is `d₀ · … · dₙ₋₂` (1 for
  rank 1).
- **Row stride.** Each row takes `rowStrideBytes = ⌈dₙ₋₁ / 8⌉` bytes and starts on a byte: rows are byte-aligned.
- **Bit order LSB0.** Element `j` of a row is bit `j mod 8` of byte `⌊j / 8⌋` of the row, bit 0 being the least
  significant. The vector `(1, 0, 1, 1, 0, 0, 1, 0)` is the byte `0x4D`.
- **Padding.** The `8 · rowStrideBytes − dₙ₋₁` bits after the last element of each row are zero. A reader refuses a
  set padding bit: a complement never creates elements outside the set.
- **Length.** The payload is exactly `rows · rowStrideBytes` bytes. A size 0 gives an empty payload (shape `[0]`,
  `[0, 5]`, `[3, 0]`).
- **No word size.** The layout is in bytes. It depends neither on the machine's endianness nor on `usize`; a reader
  may load the rows into 64-bit words or SIMD registers in memory, which is its own business.
- **No compression** in version 1.

The 3 × 5 matrix

```
1 0 1 0 1
0 1 1 0 0
1 1 1 1 1
```

is the payload `15 06 1F`; the three high bits of each byte are padding, zero.

Within a row the bit order is Apache Arrow's (validity bitmaps number their bits from the least significant). The
buffer is not an Arrow array: its rows are byte-aligned and it has no 64-byte padding. No reader may claim Arrow
compatibility of the whole buffer.

## 2. Manifest

The manifest is JSON, written next to the payload (a `manifestLocation`, or the manifest file of a set of buffers).
Its numbers are JSON numbers, so the contract has no binary metadata and no byte order to agree on.

```json
{
  "version": 1,
  "shape": [5, 139],
  "layout": "row-major",
  "bitOrder": "lsb0",
  "rowStrideBytes": 18,
  "encoding": "packed",
  "axes": [
    {"size": 5, "memberDigest": "sha256:…"},
    {"size": 139, "memberDigest": "sha256:…"}
  ],
  "payloadChecksum": "sha256:…"
}
```

| Field | |
|---|---|
| `version` | 1 |
| `shape` | The sizes, whole numbers from 0 to 2⁵³ − 1, rank ≥ 1 |
| `layout` | `row-major` |
| `bitOrder` | `lsb0` |
| `rowStrideBytes` | `⌈dₙ₋₁ / 8⌉`, written so that a reader checks it against the shape |
| `encoding` | `packed` |
| `axes` | One entry per axis: `size` (equal to the shape's), and `memberDigest` when the axis runs over a set whose members have identities |
| `payloadChecksum` | `sha256:` and the lower-case hex SHA-256 of the payload |

**The identity of an axis.** `memberDigest` is `sha256:` and the SHA-256 of the axis members' ids, in the axis order,
as UTF-8, joined by a line feed (U+000A), with no line feed at the end. Two buffers combine only when their axes have the
same digest: equal lengths are never enough (Language.md 8.18, "two masks are never combined because they have the
same length"). A reader that knows the members it expects compares the digest and refuses another revision of the set.
An axis without `memberDigest` is a size alone (an index 0 … d − 1).

The manifest says nothing of the meaning of the bits, of a norm, of a revision of a model or of a profile. A consumer
keeps those in its own records, beside the buffer's location and checksum (for mantle-compliance: the norm, its revision,
`graphHash`, `rulesHash`, the profile, the validity, the algorithm version).

## 3. Reading

A reader checks, in this order, and stops at the first failure with its code:

| Code | Check |
|---|---|
| `BB001` | `version` is 1 |
| `BB007` | `layout`, `bitOrder`, `encoding` are the ones above |
| `BB002` | `shape` is a list of rank ≥ 1 of whole numbers 0 … 2⁵³ − 1, their product times the row stride is below 2⁵³, `rowStrideBytes` is the shape's |
| `BB008` | the size is within the reader's limit, **before any allocation** |
| `BB003` | the payload has exactly `rows · rowStrideBytes` bytes (truncated or longer: refused) |
| `BB005` | the payload's SHA-256 is `payloadChecksum`, before the bits are used |
| `BB004` | every padding bit is zero |
| `BB006` | `axes`, when present, has one entry for each size, with that `size`; on each axis where the reader expects members, the axis has a `memberDigest` and it is the one of those members: an axis without a digest is a size alone and never stands for a set of members |

A failure is a refusal with its code and the buffer's name, never a buffer read in part.

## 4. Writing

A writer computes the stride from the shape, clears every padding bit, writes the payload, then the checksum of the
bytes written and the manifest. The same bits give the same bytes and the same checksum in every language.

## 5. Two planes in one buffer

A pair of boolean arrays over the same axes, such as the true and false planes of a three-valued logic, is one array
with a leading axis of size 2: shape `[2, H, R]`, plane 0 then plane 1, each `H` rows of `⌈R / 8⌉` bytes. With
R = 139 a row is 18 bytes, the two planes of one H 36 bytes. Which plane means what is the consumer's, in its own
manifest. The fixture `tensor-2x3x5` is such a pair. Two separate buffers with the same axes are equally valid; the
contract does not choose for the consumer.

## 6. Fixtures

`test/fixtures/boolean/`:

| File | Shape | Payload |
|---|---|---|
| `empty.bin` | `[0]` | empty |
| `vector-8.bin` | `[8]` | `4D` |
| `vector-9.bin` | `[9]` | `4D 01` |
| `vector-65.bin` | `[65]` | every third element, 9 bytes |
| `matrix-3x5.bin` | `[3, 5]` | `15 06 1F` |
| `matrix-4x4.bin` | `[4, 4]` | the identity, `01 02 04 08` |
| `matrix-5x139.bin` | `[5, 139]` | `(i + 2j) mod 7 = 0`, 18 bytes a row, axes with members `H1…H5`, `R001…R139` |
| `tensor-2x3x5.bin` | `[2, 3, 5]` | two planes of 3 × 5 |

`manifest.json` has the manifest of each; `expected.json` the bits of each row as text (character `j` is element `j`),
the payload in hex, the members of the axes that have them, the order of the checks, and the invalid cases: each names
a fixture, the change made to its manifest or payload, and the code a reader gives. A case marked `rechecksum` has its
checksum computed again after the change, so that the check it is about is reached.

The fixtures were written once and are frozen; both checks read them and compare them with `expected.json`, each with
its own decoder. A consumer adds its own check of the same files before it relies on its reader.

## 7. In moqui-math (BM5)

- **Where the payload lives.** In the content entities as they are (`VectorContent`, `MatrixContent`, `TensorContent`;
  BM6 decided no change): a `.bits` file has `contentTypeEnumId="TCntBoolBitmap"` and
  `arrayEncodingEnumId="TaeBoolPacked"` (this format, version 1), its manifest the file `<file>.json` beside it.
- **Reading** (Language.md 8.6): `R ← "r.bits"` in a `where in "dir" verified by "manifest"` of a symbol of 𝔹. The
  directory's manifest checks both files; the buffer is then read by the checks of section 3, `BB008` within the
  setting `max-tensor-bytes`. An axis over a set the model knows must carry its members' digest. A failure is `E020`
  with the code of the check.
- **Writing** (Language.md 11.1): a result of 𝔹 above `inline-result-bytes` is a `.bits` file and its `.json`, the
  axes over sets with their members' digest; `MathModelRun.results` gives `location`, `manifest`, `shape`, `dtype`
  `bool` and the payload's `sha256`.

## 8. Open in this draft

- Sparse forms (roaring) and compression: a later `encoding`, after the benchmarks of BM7.
