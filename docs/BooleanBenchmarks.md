# Boolean benchmarks (BM7)

Status: **run on 30 December 2026** (sets and relations; the persistence through the server, measure 7, is not run yet). The measurements decide whether the kernel of `src/boolean` (docs/BooleanAlgebra.md)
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

Machine: Intel Core i7-1355U (12 threads, POPCNT, AVX2), release build, one thread. Command:
`cargo run --release --example boolean_bench` in `crates/math-engines`; every line in
[benchmarks/boolean-bench.csv](benchmarks/boolean-bench.csv) (all sizes and densities). Times per operation, density
10 % unless said; every operation returns a new set except where "in place".

**S ∪ T**

| Size | numbers 0/1 (f64) | kernel | fixedbitset | roaring |
|---|---|---|---|---|
| 64 | 21 ns | 15 ns | 16 ns | 54 ns |
| 1 000 | 225 ns | 17 ns | 15 ns | 287 ns |
| 10 000 | 2.4 µs | 56 ns | 56 ns | 3.11 µs |
| 100 000 | 59.3 µs | 215 ns | 320 ns | 23.9 µs |
| 1 000 000 | 1.29 ms | 3.39 µs | 5.31 µs | 17.9 µs |

**U ∖ S**

| Size | numbers 0/1 (f64) | kernel | fixedbitset | roaring |
|---|---|---|---|---|
| 1 000 | 158 ns | 11 ns | 19 ns | 1.13 µs |
| 100 000 | 27 µs | 170 ns | 1.16 µs | 2.71 µs |
| 1 000 000 | 730 µs | 2.96 µs | 4.56 µs | 13.5 µs |

**|S|**

| Size | numbers 0/1 (f64) | kernel | fixedbitset | roaring |
|---|---|---|---|---|
| 1 000 | 110 ns | 10 ns | 22 ns | 1 ns |
| 100 000 | 11.8 µs | 927 ns | 2.1 µs | 1 ns |
| 1 000 000 | 198 µs | 10.9 µs | 9.25 µs | 3 ns |

**A thousand operations in a row** (∪ and ∩ alternated)

| Size | numbers 0/1 (f64) | kernel | kernel in place | fixedbitset | roaring |
|---|---|---|---|---|---|
| 64 | 18.9 µs | 13.7 µs | 4.2 µs | 2.39 µs | 42.6 µs |
| 1 000 | 215 µs | 16.3 µs | 6.21 µs | 4.46 µs | 117 µs |
| 100 000 | 48.9 ms | 219 µs | 207 µs | 206 µs | 4.27 ms |
| 1 000 000 | 1.39 s | 3.6 ms | 3.49 ms | 2.9 ms | 14.4 ms |

**Building from member positions**

| Size, density | numbers 0/1 (f64) | kernel | fixedbitset | roaring |
|---|---|---|---|---|
| 1 000 000, 10 % | 998 µs | 293 µs | 68.6 µs | 1.9 ms |
| 1 000 000, 50 % | 1.18 ms | 1.48 ms | 529 µs | 2.86 ms |

**Memory**: 1 000 000 members take 8 MB as numbers, 125 kB in the kernel or fixedbitset, and in roaring 126 kB at 10 %,
2.2 kB at 0.1 %. **Buffers** of the contract at 1 000 000: written in 188 µs, read in 112 µs, most of it the SHA-256.
**Conversion** between the kernel and numbers at 1 000 000: 0.6 ms to numbers, 2 ms from numbers.

**Relations** (kernel; numbers 0/1 by the definition of the product)

| n, density | product, numbers | product, kernel | closure R⁺, kernel |
|---|---|---|---|
| 100, 1 % | 775 µs | 2.45 µs | 11.3 µs |
| 1 000, 0.1 % | 689 ms | 33.5 µs | 643 µs |
| 1 000, 10 % | 92.9 ms | 733 µs | 3 ms |
| 10 000, 0.1 % | – | 17.2 ms | 6.27 s |
| 10 000, 10 % | – | 760 ms | 7.83 s |

## Conclusions

1. **The kernel against numbers 0 and 1**: from a thousand members, each operation is 13 to 380 times faster and the
   memory 64 times smaller; a thousand operations on a million members take 3.5 ms instead of 1.4 s. The boolean
   product is two to four orders of magnitude faster than its definition on numbers.
2. **fixedbitset** is of the same order: faster to build (2 to 4 times) and in chains of small sets, slower on the
   complement and on single operations of large sets. Not adopted: the kernel keeps its own words, with in-place
   operations (added after this run showed the cost of a new set at every step) and a faster build left to do.
3. **roaring** wins only where it keeps a count (|S| in constant time) and on the memory of very sparse sets; on the
   operations at 10 % and 50 % it is 5 to 100 times slower. Not adopted now; a candidate for very sparse sets of millions
   of members, if a use comes (BM23).
4. **Converting costs as much as one operation on numbers.** Packing the operands of each logical operation and
   unpacking its result would gain nothing; the gain comes when booleans stay packed from one transformation to the next
   and are converted only where a number is needed (𝟙, `where`, a sum). This decides how the kernel enters an engine.
5. **The closure of large graphs costs.** Warshall on packed rows is O(n² · ⌈n / 64⌉): 7 s at ten thousand vertices.
   The reach of a few vertices goes by frontiers; a closure is bounded by the run's budget before it starts.

No threshold of these numbers enters the code.
