//! Sparse systems and linear algebra (Language.md 8.4, 8.10, M7), against numpy 2.5.1 and scipy 1.18.0
//! (`tests/fixtures/linear_algebra.txt`), the dense solution, the identities that define a result, or by hand.
#![cfg(feature = "faer")]

mod common;

use common::ir_of;
use math_engines::faer_provider::{linear_algebra, solve_sparse};
use math_engines::sparse::{Sparse, inverse_norm_one};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;

thread_local! {
    /// The bytes this thread holds, and the most it held.
    static HELD: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

/// The system's allocator, which counts what each thread holds.
struct Counted;

fn count(bytes: isize) {
    let _ = HELD.try_with(|h| {
        let now = h.get().0 + bytes;
        h.set((now, h.get().1.max(now)));
    });
}

unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counted = Counted;

/// What `f` gives, and the most bytes it held at once on this thread.
fn peak<T>(f: impl FnOnce() -> T) -> (T, isize) {
    let before = HELD.get().0;
    HELD.set((before, before));
    let out = f();
    (out, HELD.get().1 - before)
}

fn run(src: &str, inputs: &Inputs) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmFaer")
        .unwrap()
        .compile(&ir_of(src), &request)?
        .execute(inputs, &RunBudget::new(60, 1 << 30))
}

fn real(shape: &[usize], data: &[f64]) -> TensorData {
    TensorData::new(shape.to_vec(), data.to_vec()).unwrap()
}

/// The results of the statements `body` on a matrix A.
fn of(a: &TensorData, body: &str) -> Result<Outputs, MathError> {
    let (m, n) = (a.shape[0], a.shape[1]);
    let inputs = Inputs {
        tensors: [("A".to_string(), a.clone())].into(),
        ..Default::default()
    };
    run(
        &format!("definition D : LinearAlgebra, Analysis\n  let A ∈ ℝ^{{{m}×{n}}}\n{body}\nmodel m ≔ D\n"),
        &inputs,
    )
}

/// Pseudorandom numbers in [−1, 1) (a linear congruential generator): the same matrices at every run.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

fn product(a: &TensorData, b: &TensorData) -> TensorData {
    let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
    let at = |i: usize, j: usize| (0..k).map(|l| a.data[i * k + l] * b.data[l * n + j]).sum();
    TensorData::new(vec![m, n], (0..m * n).map(|e| at(e / n, e % n)).collect()).unwrap()
}

fn transposed(a: &TensorData) -> TensorData {
    let (m, n) = (a.shape[0], a.shape[1]);
    TensorData::new(vec![n, m], (0..m * n).map(|e| a.data[(e % m) * n + e / m]).collect()).unwrap()
}

fn near(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tolerance, "{what}: {got:?} ≠ {want:?}");
    }
}

/// ‖K x − b‖∞ / (‖K‖₁ ‖x‖∞ + ‖b‖∞).
fn relative_residual(k: &Sparse, x: &[f64], b: &[f64]) -> f64 {
    let largest = |v: &[f64]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let r: Vec<f64> = k.times(x).iter().zip(b).map(|(a, b)| a - b).collect();
    largest(&r) / (k.norm_one() * largest(x) + largest(b))
}

/// −1, 2, −1 and a term that makes it not symmetric, n × n.
fn tridiagonal(n: usize) -> Vec<(usize, usize, f64)> {
    (0..n)
        .flat_map(|i| [(i, i.wrapping_sub(1), -1.0), (i, i, 2.5), (i, i + 1, -1.25)])
        .filter(|(_, j, _)| *j < n)
        .collect()
}

#[test]
fn a_matrix_by_columns_and_by_rows() {
    // | 1 0 2 |
    // | 0 0 3 |     the 0 at (1, 0) is an element
    let elements = [(1, 2, 3.0), (0, 2, 2.0), (1, 0, 0.0), (0, 0, 1.0)];
    let a = Sparse::new(2, 3, &elements).unwrap();
    assert_eq!(
        (&a.start[..], &a.index[..], &a.value[..]),
        (&[0, 2, 2, 4][..], &[0, 1, 0, 1][..], &[1.0, 0.0, 2.0, 3.0][..])
    );
    let by_rows = a.transposed();
    assert_eq!((by_rows.rows, by_rows.columns), (3, 2));
    assert_eq!(
        (&by_rows.start[..], &by_rows.index[..]),
        (&[0, 2, 4][..], &[0, 2, 0, 2][..])
    );
    assert_eq!(by_rows.value, [1.0, 2.0, 0.0, 3.0]);
    assert_eq!(by_rows.transposed(), a);
    assert_eq!(a.times(&[1.0, 10.0, 100.0]), [201.0, 300.0]);
    assert_eq!((a.norm_one(), by_rows.norm_one()), (5.0, 3.0));
    let refused = |e: &[(usize, usize, f64)]| Sparse::new(2, 3, e).unwrap_err().to_string();
    assert_eq!(
        refused(&[(0, 1, 1.0), (1, 1, 1.0), (0, 1, 2.0)]),
        "the element (0, 1) is given twice"
    );
    assert_eq!(
        refused(&[(2, 0, 1.0)]),
        "the element (2, 0) is outside a matrix of 2 × 3"
    );
}

#[test]
fn a_sparse_system_has_the_dense_solution() {
    let mut random = Numbers(7);
    for n in [1, 2, 5, 12, 40] {
        for p in [0, 1, 3] {
            // about four elements per row besides the diagonal, in no order
            let mut elements: Vec<(usize, usize, f64)> = (0..n).map(|i| (i, i, 3.0 * random.next() + 4.0)).collect();
            for i in 0..n {
                for j in 0..n {
                    if i != j && random.next() > 1.0 - 8.0 / n as f64 {
                        elements.push((i, j, random.next()));
                    }
                }
            }
            elements.reverse();
            let k = Sparse::new(n, n, &elements).unwrap();
            let mut dense = vec![0.0; n * n];
            elements.iter().for_each(|(i, j, v)| dense[i * n + j] = *v);
            let shape = if p == 0 { vec![n] } else { vec![n, p] };
            let b = TensorData::new(shape.clone(), (0..n * p.max(1)).map(|_| random.next()).collect()).unwrap();
            let sparse = solve_sparse(&k, &b).unwrap();
            let full = linear_algebra("TtTensorSolve", &[real(&[n, n], &dense), b.clone()], None).unwrap();
            assert_eq!(sparse.value.shape, shape);
            near(&sparse.value.data, &full.value.data, 1e-12, "sparse and dense");
            let column = |t: &TensorData| t.data.iter().step_by(p.max(1)).copied().collect::<Vec<f64>>();
            assert!(relative_residual(&k, &column(&sparse.value), &column(&b)) < 1e-15);
        }
    }
}

const GRID: &str = "definition Grid : LinearAlgebra, Analysis
  let V be a set
  let E ⊆ V × V
  let K ∈ ℝ^E,  b ∈ ℝ^V
  x ≔ K \\ b
model grid ≔ Grid
";

fn grid(n: usize, elements: &[(usize, usize, f64)], b: &[f64]) -> Inputs {
    let name = |i: usize| format!("n{i}");
    Inputs {
        sets: [("V".to_string(), (0..n).map(name).collect())].into(),
        tuples: [(
            "E".to_string(),
            elements.iter().map(|(i, j, _)| vec![name(*i), name(*j)]).collect(),
        )]
        .into(),
        tensors: [
            (
                "K".to_string(),
                real(&[elements.len()], &elements.iter().map(|e| e.2).collect::<Vec<_>>()),
            ),
            ("b".to_string(), real(&[b.len()], b)),
        ]
        .into(),
        ..Default::default()
    }
}

#[test]
fn a_model_with_a_sparse_matrix() {
    // | 2 −1 0 | |1|   |0|
    // |−1  2 −1| |2| = |0|      by hand; an explicit 0 and another order change nothing
    // | 0 −1 2 | |3|   |4|
    let elements = [
        (2, 2, 2.0),
        (0, 1, -1.0),
        (0, 0, 2.0),
        (1, 0, -1.0),
        (0, 2, 0.0),
        (1, 1, 2.0),
        (2, 1, -1.0),
        (1, 2, -1.0),
    ];
    let out = run(GRID, &grid(3, &elements, &[0.0, 0.0, 4.0])).unwrap();
    near(&out.tensors["x"].data, &[1.0, 2.0, 3.0], 1e-15, "x");
    assert!(
        !out.messages.iter().any(|m| m.contains("ill-conditioned")),
        "{:?}",
        out.messages
    );

    let refused = |elements: &[(usize, usize, f64)]| {
        let e = run(GRID, &grid(3, elements, &[1.0, 1.0, 1.0])).unwrap_err();
        (e.code.unwrap_or_default().to_string(), e.to_string())
    };
    // an empty row, an empty column, two equal rows
    for singular in [
        &[(0, 0, 1.0), (0, 1, 1.0), (1, 2, 1.0)][..],
        &[(0, 0, 1.0), (1, 0, 1.0), (2, 1, 1.0)],
        &[(0, 0, 1.0), (0, 1, 2.0), (1, 0, 1.0), (1, 1, 2.0), (2, 2, 1.0)],
        &[(0, 0, 0.0), (1, 1, 1.0), (2, 2, 1.0)],
    ] {
        assert_eq!(refused(singular).0, "E023", "{singular:?}: {:?}", refused(singular));
    }
    let twice = refused(&[(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0), (0, 0, 1.0)]);
    assert_eq!(twice.0, "E006", "{twice:?}");
    assert_eq!(refused(&[(0, 0, f64::NAN), (1, 1, 1.0), (2, 2, 1.0)]).0, "E023");
}

#[test]
fn a_rectangular_set_of_pairs_is_no_system() {
    let src = "definition G : LinearAlgebra, Analysis
  let I, J be sets
  let E ⊆ I × J
  let K ∈ ℝ^E,  b ∈ ℝ^I
  x ≔ K \\ b
model g ≔ G
  where I = {a, b1}, J = {u, v, w}, E = {(a,u), (b1,v)}, K = (1, 1), b = (1, 1)
";
    let e = run(src, &Inputs::default()).unwrap_err();
    assert_eq!(e.code.as_deref(), Some("E014"), "{e}");
    assert!(e.to_string().contains("A must be square: it is 2 × 3"), "{e}");
}

#[test]
fn the_memory_of_a_tridiagonal_system_grows_as_its_rows() {
    let solve = |n: usize| {
        let elements = tridiagonal(n);
        let b = vec![1.0; n];
        let (x, bytes) = peak(|| solve_sparse(&Sparse::new(n, n, &elements).unwrap(), &real(&[n], &b)).unwrap());
        assert!(relative_residual(&Sparse::new(n, n, &elements).unwrap(), &x.value.data, &b) < 1e-15);
        bytes as f64 / n as f64
    };
    let rows = [1_000, 10_000, 100_000].map(solve);
    println!("sparse LU, bytes per row: {rows:?}");
    // as many bytes per row at every size; a dense matrix of the last one would take 80 GB
    assert!(rows[2] < 1.5 * rows[0] && rows[2] < 4_000.0, "{rows:?}");

    // the whole run of a model, with its sets and tuples by name
    let model = |n: usize| {
        let inputs = grid(n, &tridiagonal(n), &vec![1.0; n]);
        let (out, bytes) = peak(|| run(GRID, &inputs).unwrap());
        assert_eq!(out.tensors["x"].shape, [n]);
        bytes as f64 / n as f64
    };
    let rows = [10_000, 100_000].map(model);
    println!("run of a model, bytes per row: {rows:?}");
    assert!(rows[1] < 1.5 * rows[0] && rows[1] < 20_000.0, "{rows:?}");
}

#[test]
fn the_estimate_of_the_condition() {
    let mut random = Numbers(11);
    for n in [1, 2, 4, 9, 25] {
        let mut a = vec![0.0; n * n];
        a.iter_mut().for_each(|x| *x = random.next());
        let elements: Vec<_> = (0..n * n).map(|e| (e / n, e % n, a[e])).collect();
        let k = Sparse::new(n, n, &elements).unwrap();
        let inverse = linear_algebra("TtMatrixInverse", &[real(&[n, n], &a)], None).unwrap();
        let of_inverse: Vec<_> = (0..n * n).map(|e| (e / n, e % n, inverse.value.data[e])).collect();
        let exact = k.norm_one() * Sparse::new(n, n, &of_inverse).unwrap().norm_one();
        for estimate in [
            inverse.condition.unwrap(),
            solve_sparse(&k, &real(&[n], &vec![1.0; n])).unwrap().condition.unwrap(),
        ] {
            assert!(
                estimate <= exact * (1.0 + 1e-9) && estimate >= exact / 3.0,
                "{n}: {estimate} of {exact}"
            );
        }
    }
    assert_eq!(inverse_norm_one(0, |v| v.to_vec(), |v| v.to_vec()), 0.0);
    assert!(inverse_norm_one(2, |_| vec![f64::INFINITY; 2], |v| v.to_vec()).is_nan());
}

#[test]
fn singular_is_an_error_and_ill_conditioned_a_message() {
    let hilbert = |n: usize| {
        real(
            &[n, n],
            &(0..n * n).map(|e| 1.0 / (e / n + e % n + 1) as f64).collect::<Vec<_>>(),
        )
    };
    let note = |out: &Outputs| out.messages.iter().find(|m| m.contains("ill-conditioned")).cloned();
    // κ₁ of the Hilbert matrix: 943656 for n = 5, 3.387e10 for n = 8 (numpy: `cond(hilbert(n), 1)`)
    let body = |n: usize| format!("  let b ∈ ℝ^{n}\n  x ≔ A \\ b\n");
    let solve = |a: &TensorData| {
        let n = a.shape[0];
        let b = product(a, &real(&[n, 1], &vec![1.0; n])).data;
        let inputs = Inputs {
            tensors: [("A".into(), a.clone()), ("b".into(), real(&[n], &b))].into(),
            ..Default::default()
        };
        let src = format!(
            "definition D : LinearAlgebra, Analysis\n  let A ∈ ℝ^{{{n}×{n}}}\n{}\nmodel m ≔ D\n",
            body(n)
        );
        run(&src, &inputs)
    };
    let five = solve(&hilbert(5)).unwrap();
    assert_eq!(note(&five), None);
    let eight = solve(&hilbert(8)).unwrap();
    near(
        &eight.tensors["x"].data,
        &[1.0; 8],
        1e-5,
        "the solution of the Hilbert system",
    );
    let said = note(&eight).unwrap();
    assert!(said.contains("D_x has the condition 3e10"), "{said}");
    let e = solve(&real(&[2, 2], &[1.0, 2.0, 2.0, 4.0])).unwrap_err();
    assert_eq!(e.code.as_deref(), Some("E023"), "{e}");

    // the same in a sparse system: diag(1, 1e-12), and a singular one
    let ill = run(GRID, &grid(2, &[(0, 0, 1.0), (1, 1, 1e-12)], &[1.0, 1e-12])).unwrap();
    near(&ill.tensors["x"].data, &[1.0, 1.0], 1e-15, "x");
    assert!(
        note(&ill).unwrap().contains("Grid_x has the condition 1e12"),
        "{:?}",
        ill.messages
    );

    // rows that depend on each other, but with factors that are not exact: the message says that no digit is certain
    let out = solve(&real(&[3, 3], &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])).unwrap();
    let said = note(&out).unwrap();
    let k: f64 = said
        .split("condition ")
        .nth(1)
        .unwrap()
        .split(';')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(k >= 1e15, "{said}");
}

#[test]
fn rank_condition_and_eigenvalues_are_those_of_numpy_and_scipy() {
    let floats = |t: &str| t.split_whitespace().map(|x| x.parse().unwrap()).collect::<Vec<f64>>();
    let mut seen = 0;
    for line in include_str!("fixtures/linear_algebra.txt").lines() {
        let [name, shape, data, want] = line.split('|').collect::<Vec<_>>()[..] else {
            panic!("{line}")
        };
        let shape: Vec<usize> = shape.split_whitespace().map(|n| n.parse().unwrap()).collect();
        let (a, want) = (real(&shape, &floats(data)), floats(want));
        let scale = a.data.iter().fold(1.0_f64, |m, x| m.max(x.abs())) * shape[0] as f64;
        let (m, n) = (shape[0], shape[1]);
        match name.trim() {
            "rank" => assert_eq!(of(&a, "  k ≔ rank(A)").unwrap().tensors["k"].data, want, "{line}"),
            "cond" => {
                let got = of(&a, "  c ≔ cond(A)").unwrap().tensors["c"].data[0];
                // the relative error of σ_min is about κ ε
                assert!((got / want[0] - 1.0).abs() < 1e-14 * want[0].max(10.0), "{got} {line}");
            }
            "eigvals" => {
                let got = &of(&a, "  λ ≔ eigvals(A)").unwrap().tensors["λ"];
                near(&got.data, &want[..n], 1e-13 * scale, line);
                near(got.imaginary.as_ref().unwrap(), &want[n..], 1e-13 * scale, line);
            }
            "qrp" => {
                let out = of(&a, "  Q R P ≔ qrp(A)").unwrap().tensors;
                let (q, r, p) = (&out["Q"], &out["R"], &out["P"]);
                let k = m.min(n);
                assert_eq!(
                    (&q.shape[..], &r.shape[..], &p.shape[..]),
                    (&[m, k][..], &[k, n][..], &[n, n][..])
                );
                near(&product(&product(q, r), p).data, &a.data, 1e-14 * scale, "Q R P = A");
                let one = |n: usize| (0..n * n).map(|e| f64::from(e / n == e % n)).collect::<Vec<f64>>();
                near(&product(&transposed(q), q).data, &one(k), 1e-14, "QᵀQ = I");
                assert!(p.data.iter().all(|x| *x == 0.0 || *x == 1.0));
                assert_eq!(product(&transposed(p), p).data, one(n));
                let diagonal: Vec<f64> = (0..k).map(|i| r.data[i * n + i].abs()).collect();
                near(&diagonal, &want[..k], 1e-13 * scale, "|diag R| of LAPACK");
                assert!(
                    diagonal.windows(2).all(|w| w[0] >= w[1] - 1e-13 * scale),
                    "{diagonal:?}"
                );
                assert!((0..k).all(|i| (0..i).all(|j| r.data[i * n + j] == 0.0)), "R is upper");
                if let [_, ..] = want[k..] {
                    let columns: Vec<f64> = (0..n)
                        .map(|i| (0..n).position(|j| p.data[i * n + j] == 1.0).unwrap() as f64)
                        .collect();
                    assert_eq!(columns, want[k..], "{line}");
                }
            }
            other => panic!("{other}"),
        }
        seen += 1;
    }
    assert_eq!(seen, 32);
}

#[test]
fn rank_with_a_tolerance_and_conditions_at_the_limit() {
    let a = real(&[3, 3], &[4.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0]);
    let out = of(
        &a,
        "  k ≔ rank(A)\n  l ≔ rank(A; tol = 0.1)\n  h ≔ rank(A; tol = 4)\n  c ≔ cond(A)",
    )
    .unwrap()
    .tensors;
    assert_eq!((out["k"].data[0], out["l"].data[0], out["h"].data[0]), (2.0, 1.0, 0.0));
    assert_eq!(out["c"].data[0], f64::INFINITY);
}

#[test]
fn an_indefinite_matrix() {
    // a zero diagonal, which `ldl` cannot do without exchanges; a singular one; a definite one
    for a in [
        vec![0.0, 1.0, 1.0, 0.0],
        vec![0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 2.0, 3.0, 0.0],
        vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0],
        vec![4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0],
        vec![
            1.0, 2.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 5.0, 0.0, 0.0, 5.0, 2.0,
        ],
    ] {
        let n = a.len().isqrt();
        let a = real(&[n, n], &a);
        let out = of(&a, "  L D ≔ ldlp(A)").unwrap().tensors;
        let (l, d) = (&out["L"], &out["D"]);
        near(
            &product(&product(l, d), &transposed(l)).data,
            &a.data,
            1e-14 * 9.0,
            "L D Lᵀ = A",
        );
        for (e, x) in d.data.iter().enumerate() {
            let (i, j) = (e / n, e % n);
            assert!(i.abs_diff(j) <= 1 || *x == 0.0, "D is in blocks of 1 and 2: {d:?}");
            assert_eq!(*x, d.data[j * n + i]);
        }
        assert!(
            (1..n.saturating_sub(1)).all(|i| d.data[i * n + i - 1] == 0.0 || d.data[i * n + i + 1] == 0.0),
            "{d:?}"
        );
    }
    let e = of(&real(&[2, 2], &[0.0, 1.0, 1.0, 0.0]), "  L D ≔ ldl(A)").unwrap_err();
    assert_eq!(e.code.as_deref(), Some("E023"), "{e}");
    let e = of(&real(&[2, 2], &[0.0, 1.0, 2.0, 0.0]), "  L D ≔ ldlp(A)").unwrap_err();
    assert!(e.to_string().contains("symmetric"), "{e}");
}

#[test]
fn eigenvectors_of_a_general_matrix() {
    let mut random = Numbers(3);
    let drawn: Vec<f64> = (0..49).map(|_| random.next()).collect();
    for a in [
        vec![0.0, -1.0, 1.0, 0.0],
        vec![2.0, 1.0, 0.0, 2.0],
        vec![3.0],
        vec![0.0; 9],
        vec![5.0, 1.0, 0.0, 0.0, -2.0, 4.0, 0.0, 0.0, 7.0],
        drawn,
    ] {
        let n = a.len().isqrt();
        let a = real(&[n, n], &a);
        let out = of(&a, "  λ ≔ eigvals(A)\n  W ≔ eigvecs(A)").unwrap().tensors;
        let part = |t: &TensorData| (t.data.clone(), t.imaginary.clone().unwrap());
        let ((re, im), (wr, wi)) = (part(&out["λ"]), part(&out["W"]));
        assert_eq!(out["W"].shape, [n, n]);
        assert!(
            (1..n).all(|i| (re[i - 1], im[i - 1]) <= (re[i], im[i])),
            "{re:?} {im:?}"
        );
        for j in 0..n {
            let column = |w: &[f64]| (0..n).map(|i| w[i * n + j]).collect::<Vec<f64>>();
            let (x, y) = (column(&wr), column(&wi));
            for i in 0..n {
                let times = |v: &[f64]| (0..n).map(|k| a.data[i * n + k] * v[k]).sum::<f64>();
                assert!(
                    (times(&x) - (re[j] * x[i] - im[j] * y[i])).abs() < 1e-13 * 10.0,
                    "A W = W diag λ, {a:?}"
                );
                assert!(
                    (times(&y) - (re[j] * y[i] + im[j] * x[i])).abs() < 1e-13 * 10.0,
                    "A W = W diag λ, {a:?}"
                );
            }
            let size: Vec<f64> = x.iter().zip(&y).map(|(a, b)| a.hypot(*b)).collect();
            assert!((size.iter().map(|s| s * s).sum::<f64>() - 1.0).abs() < 1e-14);
            let largest = size.iter().copied().fold(0.0, f64::max);
            let at = size.iter().position(|s| *s >= largest * (1.0 - 1e-14)).unwrap();
            assert!(
                (0..n)
                    .any(|i| size[i] == size[at] || (y[i] == 0.0 && x[i] > 0.0 && size[i] >= largest * (1.0 - 1e-14)))
            );
        }
    }
    let rotation = real(&[2, 2], &[0.0, -1.0, 1.0, 0.0]);
    let l = &of(&rotation, "  λ ≔ eigvals(A)").unwrap().tensors["λ"];
    near(
        &[&l.data[..], l.imaginary.as_ref().unwrap()].concat(),
        &[0.0, 0.0, -1.0, 1.0],
        1e-15,
        "±i",
    );
}

#[test]
fn another_engine_refuses() {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        ..Default::default()
    };
    for body in ["  y ≔ rank(A)", "  y ≔ cond(A)", "  y ≔ eigvals(A)", "  y ≔ eigvecs(A)"] {
        let src = format!("definition D : LinearAlgebra, Analysis\n  let A ∈ ℝ^{{2×2}}\n{body}\nmodel m ≔ D\n");
        let registry = ProviderRegistry::with_builtin_pure_rust();
        let inputs = Inputs {
            tensors: [("A".into(), real(&[2, 2], &[1.0; 4]))].into(),
            ..Default::default()
        };
        let refused = match registry.get("MmsmReference").unwrap().compile(&ir_of(&src), &request) {
            Err(e) => e,
            Ok(mut plan) => plan.execute(&inputs, &RunBudget::new(10, 1 << 20)).unwrap_err(),
        };
        assert_eq!(refused.code.as_deref(), Some("E013"), "{refused}");
    }
}
