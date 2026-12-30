//! BM7, the boolean benchmarks (docs/BooleanBenchmarks.md): numbers 0 and 1 in `f64` (what the Reference engine holds),
//! the kernel's words (`src/boolean`), `fixedbitset` and `roaring`, on the same sets.
//!
//! `cargo run --release --example boolean_bench > bench.csv`; one line for each measure:
//! `representation,size,density,measure,value,unit`. Times are the median of five batches, each long enough to be
//! measured, divided by the operations of the batch.

use std::hint::black_box;
use std::time::{Duration, Instant};

use fixedbitset::FixedBitSet;
use math_engines::boolean::{BoolArray, Relation, Subset, Universe};
use roaring::RoaringBitmap;

const SIZES: [usize; 7] = [32, 64, 128, 1_000, 10_000, 100_000, 1_000_000];
const DENSITIES: [f64; 7] = [0.0, 0.001, 0.01, 0.1, 0.5, 0.9, 1.0];

/// The positions chosen with probability `d`, the same on every machine.
fn positions(n: usize, d: f64, seed: u64) -> Vec<usize> {
    let mut s = seed;
    (0..n)
        .filter(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) < d
        })
        .collect()
}

/// Nanoseconds of one call of `f`: the median of five batches of at least 10 ms.
fn time(mut f: impl FnMut()) -> f64 {
    let mut reps = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        if t.elapsed() >= Duration::from_millis(10) {
            break;
        }
        reps *= 2;
    }
    let mut batches: Vec<f64> = (0..5)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            t.elapsed().as_nanos() as f64 / reps as f64
        })
        .collect();
    batches.sort_by(f64::total_cmp);
    batches[2]
}

fn out(rep: &str, n: usize, d: f64, measure: &str, value: f64, unit: &str) {
    println!("{rep},{n},{d},{measure},{value:.1},{unit}");
}

fn f64_set(n: usize, p: &[usize]) -> Vec<f64> {
    let mut v = vec![0.0; n];
    for &i in p {
        v[i] = 1.0;
    }
    v
}

fn sets(n: usize, d: f64) {
    let (pa, pb) = (positions(n, d, 1), positions(n, d, 2));
    let u = Universe::indices(n);

    // numbers 0 and 1, element by element, as the Reference engine evaluates a logical operation
    let (a, b) = (f64_set(n, &pa), f64_set(n, &pb));
    out(
        "f64",
        n,
        d,
        "build",
        time(|| {
            black_box(f64_set(n, black_box(&pa)));
        }),
        "ns",
    );
    out(
        "f64",
        n,
        d,
        "union",
        time(|| {
            black_box(
                a.iter()
                    .zip(&b)
                    .map(|(x, y)| if *x != 0.0 || *y != 0.0 { 1.0 } else { 0.0 })
                    .collect::<Vec<f64>>(),
            );
        }),
        "ns",
    );
    out(
        "f64",
        n,
        d,
        "intersection",
        time(|| {
            black_box(
                a.iter()
                    .zip(&b)
                    .map(|(x, y)| if *x != 0.0 && *y != 0.0 { 1.0 } else { 0.0 })
                    .collect::<Vec<f64>>(),
            );
        }),
        "ns",
    );
    out(
        "f64",
        n,
        d,
        "difference",
        time(|| {
            black_box(
                a.iter()
                    .zip(&b)
                    .map(|(x, y)| if *x != 0.0 && *y == 0.0 { 1.0 } else { 0.0 })
                    .collect::<Vec<f64>>(),
            );
        }),
        "ns",
    );
    out(
        "f64",
        n,
        d,
        "complement",
        time(|| {
            black_box(
                a.iter()
                    .map(|x| if *x == 0.0 { 1.0 } else { 0.0 })
                    .collect::<Vec<f64>>(),
            );
        }),
        "ns",
    );
    out(
        "f64",
        n,
        d,
        "cardinality",
        time(|| {
            black_box(a.iter().filter(|x| **x != 0.0).count());
        }),
        "ns",
    );
    out(
        "f64",
        n,
        d,
        "subset",
        time(|| {
            black_box(a.iter().zip(&b).all(|(x, y)| *x == 0.0 || *y != 0.0));
        }),
        "ns",
    );
    out(
        "f64",
        n,
        d,
        "chain1000",
        time(|| {
            let mut s = a.clone();
            for k in 0..1000 {
                s = s
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| {
                        if (k % 2 == 0 && (*x != 0.0 || *y != 0.0)) || (k % 2 == 1 && *x != 0.0 && *y != 0.0) {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
            }
            black_box(s);
        }),
        "ns",
    );
    out("f64", n, d, "memory", (n * 8) as f64, "bytes");

    // the kernel
    let (ka, kb) = (
        Subset::of(&u, pa.iter().copied()).unwrap(),
        Subset::of(&u, pb.iter().copied()).unwrap(),
    );
    out(
        "kernel",
        n,
        d,
        "build",
        time(|| {
            black_box(Subset::of(&u, black_box(&pa).iter().copied()).unwrap());
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "union",
        time(|| {
            black_box(ka.union(&kb).unwrap());
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "intersection",
        time(|| {
            black_box(ka.intersection(&kb).unwrap());
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "difference",
        time(|| {
            black_box(ka.difference(&kb).unwrap());
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "complement",
        time(|| {
            black_box(ka.complement());
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "cardinality",
        time(|| {
            black_box(ka.cardinality());
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "subset",
        time(|| {
            black_box(ka.is_subset(&kb).unwrap());
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "chain1000",
        time(|| {
            let mut s = ka.clone();
            for k in 0..1000 {
                s = if k % 2 == 0 {
                    s.union(&kb).unwrap()
                } else {
                    s.intersection(&kb).unwrap()
                };
            }
            black_box(s);
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "chain1000 in place",
        time(|| {
            let mut s = ka.clone();
            for k in 0..1000 {
                if k % 2 == 0 {
                    s.union_with(&kb).unwrap()
                } else {
                    s.intersect_with(&kb).unwrap()
                }
            }
            black_box(s);
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "to f64",
        time(|| {
            black_box(
                ka.to_bools()
                    .iter()
                    .map(|b| if *b { 1.0 } else { 0.0 })
                    .collect::<Vec<f64>>(),
            );
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "from f64",
        time(|| {
            black_box(Subset::from_bools(&u, &a.iter().map(|x| *x != 0.0).collect::<Vec<bool>>()).unwrap());
        }),
        "ns",
    );
    out("kernel", n, d, "memory", (n.div_ceil(64) * 8) as f64, "bytes");
    let arr = BoolArray::from(&ka);
    let (m, bytes) = arr.encode();
    out(
        "kernel",
        n,
        d,
        "write buffer",
        time(|| {
            black_box(arr.encode());
        }),
        "ns",
    );
    out(
        "kernel",
        n,
        d,
        "read buffer",
        time(|| {
            black_box(BoolArray::decode(&m, &bytes, None, u64::MAX).unwrap());
        }),
        "ns",
    );

    // fixedbitset
    let fb = |p: &[usize]| {
        let mut s = FixedBitSet::with_capacity(n);
        for &i in p {
            s.insert(i);
        }
        s
    };
    let (fa, fbb) = (fb(&pa), fb(&pb));
    out(
        "fixedbitset",
        n,
        d,
        "build",
        time(|| {
            black_box(fb(black_box(&pa)));
        }),
        "ns",
    );
    out(
        "fixedbitset",
        n,
        d,
        "union",
        time(|| {
            let mut s = fa.clone();
            s.union_with(&fbb);
            black_box(s);
        }),
        "ns",
    );
    out(
        "fixedbitset",
        n,
        d,
        "intersection",
        time(|| {
            let mut s = fa.clone();
            s.intersect_with(&fbb);
            black_box(s);
        }),
        "ns",
    );
    out(
        "fixedbitset",
        n,
        d,
        "difference",
        time(|| {
            let mut s = fa.clone();
            s.difference_with(&fbb);
            black_box(s);
        }),
        "ns",
    );
    out(
        "fixedbitset",
        n,
        d,
        "complement",
        time(|| {
            let mut s = fa.clone();
            s.toggle_range(..);
            black_box(s);
        }),
        "ns",
    );
    out(
        "fixedbitset",
        n,
        d,
        "cardinality",
        time(|| {
            black_box(fa.count_ones(..));
        }),
        "ns",
    );
    out(
        "fixedbitset",
        n,
        d,
        "subset",
        time(|| {
            black_box(fa.is_subset(&fbb));
        }),
        "ns",
    );
    out(
        "fixedbitset",
        n,
        d,
        "chain1000",
        time(|| {
            let mut s = fa.clone();
            for k in 0..1000 {
                if k % 2 == 0 {
                    s.union_with(&fbb)
                } else {
                    s.intersect_with(&fbb)
                }
            }
            black_box(s);
        }),
        "ns",
    );
    out("fixedbitset", n, d, "memory", (n.div_ceil(32) * 4) as f64, "bytes");

    // roaring
    let rb = |p: &[usize]| p.iter().map(|&i| i as u32).collect::<RoaringBitmap>();
    let (ra, rbb) = (rb(&pa), rb(&pb));
    let full: RoaringBitmap = (0..n as u32).collect();
    out(
        "roaring",
        n,
        d,
        "build",
        time(|| {
            black_box(rb(black_box(&pa)));
        }),
        "ns",
    );
    out(
        "roaring",
        n,
        d,
        "union",
        time(|| {
            black_box(&ra | &rbb);
        }),
        "ns",
    );
    out(
        "roaring",
        n,
        d,
        "intersection",
        time(|| {
            black_box(&ra & &rbb);
        }),
        "ns",
    );
    out(
        "roaring",
        n,
        d,
        "difference",
        time(|| {
            black_box(&ra - &rbb);
        }),
        "ns",
    );
    out(
        "roaring",
        n,
        d,
        "complement",
        time(|| {
            black_box(&full - &ra);
        }),
        "ns",
    );
    out(
        "roaring",
        n,
        d,
        "cardinality",
        time(|| {
            black_box(ra.len());
        }),
        "ns",
    );
    out(
        "roaring",
        n,
        d,
        "subset",
        time(|| {
            black_box(ra.is_subset(&rbb));
        }),
        "ns",
    );
    out(
        "roaring",
        n,
        d,
        "chain1000",
        time(|| {
            let mut s = ra.clone();
            for k in 0..1000 {
                s = if k % 2 == 0 { &s | &rbb } else { &s & &rbb };
            }
            black_box(s);
        }),
        "ns",
    );
    out("roaring", n, d, "memory", ra.serialized_size() as f64, "bytes");
    let mut ser = Vec::new();
    ra.serialize_into(&mut ser).unwrap();
    out(
        "roaring",
        n,
        d,
        "write buffer",
        time(|| {
            let mut v = Vec::new();
            ra.serialize_into(&mut v).unwrap();
            black_box(v);
        }),
        "ns",
    );
    out(
        "roaring",
        n,
        d,
        "read buffer",
        time(|| {
            black_box(RoaringBitmap::deserialize_from(&ser[..]).unwrap());
        }),
        "ns",
    );
}

/// The product by its definition on numbers 0 and 1, as an engine without the kernel would compute it.
fn f64_product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            c[i * n + j] = if (0..n).any(|k| a[i * n + k] != 0.0 && b[k * n + j] != 0.0) {
                1.0
            } else {
                0.0
            };
        }
    }
    c
}

fn relations() {
    for n in [100usize, 1_000, 10_000] {
        for d in [0.001, 0.01, 0.1] {
            let u = Universe::indices(n);
            let pairs = |seed| positions(n * n, d, seed).into_iter().map(|k| (k / n, k % n));
            let (a, b) = (
                Relation::of(&u, &u, pairs(3)).unwrap(),
                Relation::of(&u, &u, pairs(4)).unwrap(),
            );
            let once = |f: &mut dyn FnMut()| {
                let t = Instant::now();
                f();
                t.elapsed().as_nanos() as f64
            };
            let product = if n <= 1_000 {
                time(|| {
                    black_box(a.product(&b).unwrap());
                })
            } else {
                once(&mut || {
                    black_box(a.product(&b).unwrap());
                })
            };
            out("kernel", n, d, "product", product, "ns");
            out(
                "kernel",
                n,
                d,
                "closure",
                once(&mut || {
                    black_box(a.closure().unwrap());
                }),
                "ns",
            );
            if n <= 1_000 {
                let (fa, fb): (Vec<f64>, Vec<f64>) = (
                    a.to_bools().iter().map(|x| if *x { 1.0 } else { 0.0 }).collect(),
                    b.to_bools().iter().map(|x| if *x { 1.0 } else { 0.0 }).collect(),
                );
                out(
                    "f64",
                    n,
                    d,
                    "product",
                    once(&mut || {
                        black_box(f64_product(&fa, &fb, n));
                    }),
                    "ns",
                );
            }
        }
    }
}

fn main() {
    println!("representation,size,density,measure,value,unit");
    for n in SIZES {
        for d in DENSITIES {
            sets(n, d);
        }
    }
    relations();
}
