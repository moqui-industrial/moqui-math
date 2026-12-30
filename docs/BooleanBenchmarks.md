# Boolean benchmarks (BM7)

Status: **method fixed, not run.** The measurements decide whether the kernel of `src/boolean` (docs/BooleanAlgebra.md)
keeps its own words of 64 bits or adopts a crate, and whether very sparse sets need a compressed representation. No
threshold enters the code from here without a measurement; a strategy that depends on size or density becomes a
setting of `MoquiConf.xml` with its standalone default, never a constant.

## Candidates

| Representation | Kind |
|---|---|
| Numbers 0 and 1 in `TensorData` (`Vec<f64>`) | what the Reference engine does today, the baseline |
| `Vec<u64>`, the kernel | dense, packed |
| `fixedbitset` | dense, packed, with its own SIMD paths |
| `roaring` | compressed, sparse or dense by containers of 2¹⁶ |

## Grid

- Sizes of the set: 32, 64, 128, 1 000, 10 000, 100 000, 1 000 000.
- Densities: 0 %, 0.1 %, 1 %, 10 %, 50 %, 90 %, 100 %.
- Relations: square, n = 100, 1 000, 10 000, at densities 0.1 %, 1 %, 10 %; product and closure.

## Measures

Each measured apart, median of repeated runs after warm-up, on the release build, with the machine and the
revision written beside the numbers:

1. building the set from member positions;
2. converting from and to `TensorData`;
3. one operation (∪, ∩, ∖, complement, |S|, ⊆);
4. a thousand operations in a row;
5. memory held;
6. writing and reading the contract's buffer;
7. persistence and reading back through the server (Vector, Matrix, Tensor content).

## Results

None yet. They are written here with the command that produced them when BM7 runs.
