//! Complex numbers (Language.md 8.4), against numpy 2.5.1 (`tests/fixtures/complex.txt`) or by hand.

mod common;

use common::ir_of;
use math_engines::tensor::{TensorData, read_npy, write_npy, write_typed_npy};
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

fn run_on(engine: &str, src: &str, inputs: Inputs) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(src), &request)?
        .execute(&inputs, &RunBudget::new(60, 1 << 30))
}

fn real(shape: &[usize], data: &[f64]) -> TensorData {
    TensorData::new(shape.to_vec(), data.to_vec()).unwrap()
}

fn complex(shape: &[usize], parts: &[(f64, f64)]) -> TensorData {
    let (re, im) = parts.iter().copied().unzip();
    TensorData::complex(shape.to_vec(), re, im).unwrap()
}

fn given(items: &[(&str, TensorData)]) -> Inputs {
    Inputs {
        tensors: items.iter().map(|(n, t)| (n.to_string(), t.clone())).collect(),
        ..Default::default()
    }
}

fn numbers() -> Inputs {
    given(&[
        (
            "z",
            complex(&[4], &[(1.0, 2.0), (-3.0, 0.5), (-0.25, -1.0), (2e-3, 3.0)]),
        ),
        ("w", complex(&[4], &[(0.5, -1.0), (2.0, 0.0), (-1.0, 1.0), (3.0, -2.0)])),
        (
            "H",
            complex(
                &[2, 3],
                &[(1.0, 1.0), (2.0, 0.0), (0.0, -3.0), (0.0, 0.5), (-1.0, 2.0), (4.0, 0.0)],
            ),
        ),
        ("x", real(&[4], &[0.5, -1.0, 0.25, 2.0])),
        ("k", complex(&[2], &[(3.0, -4.0), (1.0, 1.0)])),
    ])
}

const NUMBERS: &str = include_str!("../../../test/fixtures/complex/numbers.math");

fn floats(text: &str) -> Vec<f64> {
    text.split_whitespace().map(|x| x.parse().unwrap()).collect()
}

/// Every operation that takes complex numbers, on both engines that do.
#[test]
fn the_operations_are_those_of_numpy() {
    for engine in ["MmsmReference", "MmsmFaer"] {
        let out = run_on(engine, NUMBERS, numbers()).unwrap_or_else(|e| panic!("{engine}: {e:?}"));
        let mut seen = 0;
        for line in include_str!("fixtures/complex.txt").lines() {
            let [name, shape, re, im] = line.split('|').collect::<Vec<_>>()[..] else {
                panic!("{line}")
            };
            let shape: Vec<usize> = shape.split(',').filter_map(|n| n.parse().ok()).collect();
            let got = &out.tensors[name];
            assert_eq!(got.shape, shape, "{name}");
            assert_eq!(got.imaginary.is_none(), im == "real", "{engine} {name}: {got:?}");
            let re = floats(re);
            let im = if im == "real" { vec![0.0; re.len()] } else { floats(im) };
            for (k, (a, b)) in re.iter().zip(&im).enumerate() {
                let g = got.imaginary.as_ref().map_or(0.0, |im| im[k]);
                let size = a.hypot(*b).max(1.0);
                assert!(
                    (got.data[k] - a).hypot(g - b) <= 4e-15 * size,
                    "{engine} {name}[{k}]: {got:?} ≠ {a} + {b}i"
                );
            }
            seen += 1;
        }
        assert_eq!(seen, out.tensors.len(), "every result has its line");
    }
}

/// i² = −1, and where the parts leave the range of a naive formula or lie on a cut.
#[test]
fn the_unit_the_cuts_and_the_ends_of_the_range() {
    let src = "definition D : LinearAlgebra, Analysis\n  let z ∈ ℂ\n  let w ∈ ℂ\n  one ≔ ⅈ ⅈ\n  q ≔ z / w\n  r ≔ √z\n  l ≔ log(z)\n  a ≔ |z|\n  t ≔ tanh(z)\n\nmodel m ≔ D\n";
    let at = |z: (f64, f64), w: (f64, f64), name: &str| {
        let out = run_on(
            "MmsmReference",
            src,
            given(&[("z", complex(&[], &[z])), ("w", complex(&[], &[w]))]),
        )
        .unwrap();
        let t = &out.tensors[name];
        (t.data[0], t.imaginary.as_ref().map_or(0.0, |im| im[0]))
    };
    let w = (1.0, 0.0);
    assert_eq!(at(w, w, "one"), (-1.0, 0.0));
    assert_eq!(at((1e300, 1e300), (1e300, 1e300), "q"), (1.0, 0.0));
    assert_eq!(at((1e-300, 0.0), (0.0, 1e-300), "q"), (0.0, -1.0));
    let (re, im) = at((1.0, 1.0), (0.0, 0.0), "q");
    assert!(re.is_nan() && im.is_nan());
    // the cut is on the side of the angle π; a zero with a sign is the other side
    assert_eq!(at((-4.0, 0.0), w, "r"), (0.0, 2.0));
    assert_eq!(at((-4.0, -0.0), w, "r"), (0.0, -2.0));
    assert_eq!(at((-3.0, 4.0), w, "r"), (1.0, 2.0));
    assert_eq!(at((0.0, 0.0), w, "r"), (0.0, 0.0));
    assert_eq!(at((-1.0, 0.0), w, "l"), (0.0, std::f64::consts::PI));
    // ln √(1 + 1e-16) is 5e-17, where the modulus is already 1
    assert!((at((1.0, 1e-8), w, "l").0 - 5e-17).abs() < 1e-31);
    assert_eq!(at((3e300, 4e300), w, "a").0, 5e300);
    assert_eq!(at((800.0, 1.0), w, "t"), (1.0, 0.0));
}

/// A real value where the symbol is complex is one with no imaginary part; the contrary is refused.
#[test]
fn a_type_is_never_lost() {
    let src = "definition D : LinearAlgebra, Analysis\n  let z ∈ ℂ^2\n  let x ∈ ℝ^2\n  y ≔ z + x\n\nmodel m ≔ D\n  where z = (1 + 2 ⅈ, −ⅈ), x = (1, 2)\n";
    let run = |items: &[(&str, TensorData)]| run_on("MmsmFaer", src, given(items));
    assert_eq!(
        run(&[]).unwrap().tensors["y"],
        complex(&[2], &[(2.0, 2.0), (2.0, -1.0)])
    );
    assert_eq!(
        run(&[("z", real(&[2], &[5.0, 6.0]))]).unwrap().tensors["y"],
        complex(&[2], &[(6.0, 0.0), (8.0, 0.0)])
    );
    // also with imaginary parts of 0
    let e = run(&[("x", complex(&[2], &[(5.0, 0.0), (6.0, 0.0)]))]).unwrap_err();
    assert_eq!(
        (e.code, e.message.as_str()),
        (Some("E021"), "x is given complex numbers, and it is of real ones")
    );
}

/// An engine of real numbers says so before it computes, also when nothing but the data are complex.
#[test]
fn an_engine_of_real_numbers_refuses() {
    let objective = "definition D : Nlp, Optimisation\n  let z ∈ ℂ^2\n\n  min_{x ∈ ℝ}  (x − 1)² + |z|[1]\n";
    for (engine, method) in [
        ("MmsmArgmin", "QuasiNewton"),
        ("MmsmClarabel", "InteriorPoint"),
        ("MmsmPumpkin", "ConstraintProgramming"),
    ] {
        let src = format!("{objective}\nmodel m ≔ D solved by {method}\n");
        let e = run_on(engine, &src, given(&[("z", complex(&[2], &[(3.0, 4.0), (0.0, 0.0)]))])).unwrap_err();
        assert_eq!(e.code, Some("E013"), "{e:?}");
        assert!(e.message.contains("computes with real numbers"), "{engine}: {e}");
    }
    let ode = "definition O : ODEs, Analysis\n  let z ∈ ℂ\n  let t ∈ [0, 1]\n  let x ∈ ℝ\n  ẋ = −x\nmodel o ≔ O solved by OdeRungeKutta\n  where z = 1 + ⅈ\n  starting from x = 1\n";
    let e = run_on("MmsmDiffsol", ode, Inputs::default()).unwrap_err();
    assert!(
        e.code == Some("E013") && e.message.contains("computes with real numbers"),
        "{e:?}"
    );
}

/// Records written by hand, not by the translator: what the translator refuses the run refuses too.
#[test]
fn records_of_the_seed_are_checked_by_the_run() {
    let src = "definition D : LinearAlgebra, Analysis\n  let z ∈ ℂ^2\n  y ≔ exp(z)\n  n ≔ ‖z‖\n\nmodel m ≔ D\n  where z = (1, ⅈ)\n";
    let run = |change: &dyn Fn(&mut math_ir::MathIr)| {
        let mut ir = ir_of(src);
        change(&mut ir);
        ProviderRegistry::with_builtin_pure_rust()
            .get("MmsmFaer")
            .unwrap()
            .compile(&ir, &PlanRequest::default())
            .and_then(|mut p| p.execute(&Inputs::default(), &RunBudget::new(60, 1 << 30)))
    };
    let set = |ir: &mut math_ir::MathIr, entity: &str, id: &str, field: &str, value: &str| {
        let records = ir.entities.get_mut(&format!("moqui.math.{entity}")).unwrap();
        records.get_mut(id).unwrap().insert(field.into(), value.into());
    };
    assert_eq!(run(&|_| ()).unwrap().tensors["n"], real(&[], &[2f64.sqrt()]));
    let e = run(&|ir| set(ir, "Transformation", "D_y", "transformationTypeEnumId", "TtTensorSign")).unwrap_err();
    assert_eq!(
        (e.code, e.message.as_str()),
        (
            Some("E013"),
            "Transformation D_y (TtTensorSign): the operation does not take complex numbers"
        )
    );
    let e = run(&|ir| set(ir, "Tensor", "D_y", "dataTypeEnumId", "DtFloat64")).unwrap_err();
    assert_eq!(
        (e.code, e.message.as_str()),
        (
            Some("E013"),
            "Transformation D_y (TtTensorExp): the complex result has the real record D_y"
        )
    );
    // a number of 32 bits for each part is computed in double precision
    let out = run(&|ir| set(ir, "Tensor", "D_z", "dataTypeEnumId", "DtComplex64")).unwrap();
    assert!((out.tensors["y"].imaginary.as_ref().unwrap()[1] - 1f64.sin()).abs() < 1e-15);
}

/// A `Vector` and a `Matrix` have no type: an `imaginaryValue` of a component is never passed over.
#[test]
fn a_matrix_with_imaginary_components_is_complex() {
    let src = "definition D : LinearAlgebra, Analysis\n  let A = [ 1 2\n            3 4 ]\n  let x ∈ ℝ^2\n  B ≔ A A\n\nmodel m ≔ D\n  where x = (1, 1)\n";
    let mut ir = ir_of(src);
    let components = ir.entities.get_mut("moqui.math.MatrixComponent").unwrap();
    let c = components
        .values_mut()
        .find(|c| c["rowIndex"] == "0" && c["colIndex"] == "1")
        .unwrap();
    c.insert("imaginaryValue".into(), "1".into());
    let of = |engine: &str| {
        ProviderRegistry::with_builtin_pure_rust()
            .get(engine)
            .unwrap()
            .compile(&ir, &PlanRequest::default())
    };
    let out = of("MmsmFaer")
        .unwrap()
        .execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
        .unwrap();
    // [1, 2+i; 3, 4]² = [7+3i, 10+5i; 15, 22+3i]
    assert_eq!(
        out.tensors["B"],
        complex(&[2, 2], &[(7.0, 3.0), (10.0, 5.0), (15.0, 0.0), (22.0, 3.0)])
    );
    let e = of("MmsmArgmin").err().expect("refused");
    assert_eq!(e.code, Some("E013"), "{e}");
}

/// A real decomposition beside complex numbers, and a block over the members of the run.
#[test]
fn complex_numbers_beside_the_rest_of_the_language() {
    let src = "definition D : LinearAlgebra, Analysis\n  let S ∈ ℝ^{2×2}\n  let z ∈ ℂ^2\n  Λ V ≔ eigh(S)\n  y ≔ V z\n  n ≔ ‖y‖\n\nmodel m ≔ D\n";
    let z = complex(&[2], &[(1.0, 2.0), (0.0, -1.0)]);
    let out = run_on(
        "MmsmFaer",
        src,
        given(&[("S", real(&[2, 2], &[2.0, 1.0, 1.0, 2.0])), ("z", z)]),
    )
    .unwrap();
    // an orthogonal matrix keeps the norm
    assert!((out.tensors["n"].data[0] - 6f64.sqrt()).abs() < 1e-15);
    let mut inputs = given(&[(
        "a⁽ˡ⁾",
        complex(
            &[3, 2],
            &[(1.0, 0.0), (0.0, 1.0), (0.0, 1.0), (1.0, 1.0), (2.0, 0.0), (0.0, -1.0)],
        ),
    )]);
    inputs.sets.insert("L".into(), vec!["0".into(), "1".into(), "2".into()]);
    let src = "definition B : LinearAlgebra, Analysis\n  let L be an ordered set\n  let s ∈ ℂ^2\n  let a⁽ˡ⁾ ∈ ℂ^2 ∀ ℓ ∈ L\n  h⁽⁰⁾ ≔ s\n  ∀ ℓ ∈ L:\n    h⁽ˡ⁺¹⁾ ≔ h⁽ˡ⁾ ⊙ a⁽ˡ⁾\n  y ≔ h⁽ᴸ⁾\n\nmodel b ≔ B\n  where s = (1, ⅈ)\n";
    let ir = ir_of(src);
    let un = math_engines::unroll::unroll(&ir, None, &mut inputs, 100_000)
        .unwrap()
        .expect("a block of the run");
    let out = ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmFaer")
        .unwrap()
        .compile(&un.ir, &PlanRequest::default())
        .unwrap()
        .execute(&inputs, &RunBudget::new(60, 1 << 30))
        .unwrap();
    // 1 · 1 · i · 2,  i · i · (1 + i) · −i = −1 (1 + i)(−i) = −1 + i
    assert_eq!(out.tensors["y"], complex(&[2], &[(0.0, 2.0), (-1.0, 1.0)]));
}

/// The two element types, in row and in column order; a writer of real numbers never takes complex ones.
#[test]
fn files_keep_both_parts() {
    let t = complex(
        &[2, 3],
        &[
            (0.1, -2.0),
            (1e300, 0.0),
            (0.0, 3.5),
            (-0.0, 1.0),
            (7.0, 0.25),
            (f64::NAN, 1.0),
        ],
    );
    let (bytes, name) = write_typed_npy(&t, "DtComplex128").unwrap();
    assert_eq!(name, "complex128");
    assert!(String::from_utf8_lossy(&bytes).contains("'descr': '<c16'"));
    let back = read_npy(&bytes).unwrap();
    let bits = |t: &TensorData| {
        t.data
            .iter()
            .chain(t.imaginary.as_ref().unwrap())
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!((back.shape.clone(), bits(&back)), (t.shape.clone(), bits(&t)));
    assert_eq!(write_npy(&t), bytes);

    let half = complex(&[2, 2], &[(0.5, -2.0), (1.0, 0.25), (0.0, 3.5), (-4.0, 1.0)]);
    let (bytes, name) = write_typed_npy(&half, "DtComplex64").unwrap();
    assert_eq!((name, read_npy(&bytes).unwrap()), ("complex64", half.clone()));
    assert!(write_typed_npy(&t, "DtComplex64").unwrap_err().contains("element 1 "));
    assert!(write_typed_npy(&t, "DtFloat64").is_err());
    let (one, _) = write_typed_npy(&real(&[1], &[2.0]), "DtComplex128").unwrap();
    assert_eq!(read_npy(&one).unwrap(), complex(&[1], &[(2.0, 0.0)]));
    let text = String::from_utf8_lossy(&bytes[..128]).into_owned();
    let by_columns = [text.replace("False", "True ").into_bytes(), bytes[128..].to_vec()].concat();
    if text.is_ascii() {
        assert_eq!(
            read_npy(&by_columns).unwrap(),
            complex(&[2, 2], &[(0.5, -2.0), (0.0, 3.5), (1.0, 0.25), (-4.0, 1.0)])
        );
    }
}

type C = num_complex::Complex64;

/// The elements of a value read from its two parts.
fn elements(t: &TensorData) -> Vec<C> {
    let im = t.imaginary.clone().unwrap_or_else(|| vec![0.0; t.data.len()]);
    t.data.iter().zip(&im).map(|(re, im)| C::new(*re, *im)).collect()
}

/// A value of the oracle: [real parts, imaginary parts].
fn of_oracle(v: &serde_json::Value, shape: &[usize]) -> TensorData {
    let part = |k: usize| {
        v[k].as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    TensorData::complex(shape.to_vec(), part(0), part(1)).unwrap()
}

/// a b of matrices of `rows` × `inner` and `inner` × `cols`, either conjugated and transposed first.
fn times(a: &[C], (rows, inner): (usize, usize), b: &[C], cols: usize) -> Vec<C> {
    (0..rows * cols)
        .map(|k| {
            (0..inner)
                .map(|l| a[k / cols * inner + l] * b[l * cols + k % cols])
                .sum()
        })
        .collect()
}

fn adjoint(a: &[C], rows: usize, cols: usize) -> Vec<C> {
    (0..rows * cols)
        .map(|k| a[(k % rows) * cols + k / rows].conj())
        .collect()
}

fn close(got: &[C], want: &[C], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).norm() <= tol, "{what}[{k}]: {g} and {w}");
    }
}

/// The decompositions and functions of a complex matrix against numpy and scipy (`test/fixtures/complex/decompositions.py`),
/// and the factors whose phases are a choice by what they must be (Language.md 8.4, Of a complex matrix).
#[test]
fn decompositions_of_complex_matrices() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/fixtures/complex/decompositions.json");
    let o: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let src = "definition D : LinearAlgebra, Analysis
  let A ∈ ℂ^{3×3},  H ∈ ℂ^{3×3},  N ∈ ℂ^{3×3},  S ∈ ℂ^{3×3},  M ∈ ℂ^{4×3},  b ∈ ℂ^3
  U Σ Vᴴ ≔ svd(M)
  L₁ U₁ ≔ lu(A)
  Q R ≔ qr(M)
  Q₂ R₂ P ≔ qrp(M)
  K ≔ chol(H)
  L₂ D₂ ≔ ldl(H)
  L₃ D₃ ≔ ldlp(N)
  Λ V ≔ eigh(H)
  B ≔ U Σ Vᴴ
  r ≔ rank(S)
  c ≔ cond(M)
  G ≔ S†
  λ ≔ eigvals(A)
  W ≔ eigvecs(A)
  x ≔ A \\ b

model m ≔ D
";
    let inputs = given(&[
        ("A", of_oracle(&o["A"], &[3, 3])),
        ("H", of_oracle(&o["H"], &[3, 3])),
        ("N", of_oracle(&o["N"], &[3, 3])),
        ("S", of_oracle(&o["S"], &[3, 3])),
        ("M", of_oracle(&o["M"], &[4, 3])),
        ("b", of_oracle(&o["b"], &[3])),
    ]);
    let out = run_on("MmsmFaer", src, inputs.clone()).unwrap();
    let get = |n: &str| elements(&out.tensors[n]);
    let given = |n: &str| elements(&inputs.tensors[n]);
    let reals = |v: &serde_json::Value| {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| C::new(x.as_f64().unwrap(), 0.0))
            .collect::<Vec<_>>()
    };
    let oracle = |n: &str, shape: &[usize]| elements(&of_oracle(&o[n], shape));
    let diag = |n: &str| (0..3).map(|i| get(n)[i * 3 + i]).collect::<Vec<_>>();
    let identity: Vec<C> = (0..9)
        .map(|k| C::new(if k % 4 == 0 { 1.0 } else { 0.0 }, 0.0))
        .collect();
    const TOL: f64 = 1e-12;

    // the real factors are real records
    for real in ["Σ", "Λ", "D₂", "P"] {
        assert!(out.tensors[real].imaginary.is_none(), "{real}");
    }
    // unique: the Cholesky factor, L D Lᴴ without pivoting, Λ, Σ, rank, cond, A†, the eigenvalues and eigenvectors, x
    close(&get("K"), &oracle("chol", &[3, 3]), TOL, "chol");
    close(&get("L₂"), &oracle("ldl_L", &[3, 3]), TOL, "ldl L");
    close(&diag("D₂"), &reals(&o["ldl_D"]), TOL, "ldl D");
    close(&diag("Λ"), &reals(&o["eigh"]), TOL, "eigh Λ");
    close(&diag("Σ"), &reals(&o["sigma"]), TOL, "svd Σ");
    assert_eq!(out.tensors["r"], real(&[], &[o["rank"].as_f64().unwrap()]));
    close(&get("c"), &[C::new(o["cond"].as_f64().unwrap(), 0.0)], TOL, "cond");
    close(&get("G"), &oracle("pinv", &[3, 3]), TOL, "pinv");
    close(&get("λ"), &oracle("eigvals", &[3]), TOL, "eigvals");
    close(&get("W"), &oracle("eigvecs", &[3, 3]), TOL, "eigvecs");
    close(&get("x"), &oracle("solve", &[3]), TOL, "solve");
    // up to the phases: |R| of QR, the pivots and |R| of QR with column pivoting
    let modulus = |v: Vec<C>| v.iter().map(|z| C::new(z.norm(), 0.0)).collect::<Vec<_>>();
    close(&modulus(get("R")), &reals(&o["qr_R_abs"]), TOL, "|R|");
    close(&modulus(get("R₂")), &reals(&o["qrp_R_abs"]), TOL, "|R₂|");
    close(&get("P"), &reals(&o["qrp_P"]), 0.0, "P");
    // what the factors must be
    let (a, h, n, m) = (given("A"), given("H"), given("N"), given("M"));
    close(&get("B"), &m, TOL, "U Σ Vᴴ");
    close(&times(&get("L₁"), (3, 3), &get("U₁"), 3), &a, TOL, "L U");
    close(&times(&get("Q"), (4, 3), &get("R"), 3), &m, TOL, "Q R");
    close(
        &times(&adjoint(&get("Q"), 4, 3), (3, 4), &get("Q"), 3),
        &identity,
        TOL,
        "Qᴴ Q",
    );
    close(
        &times(&times(&get("Q₂"), (4, 3), &get("R₂"), 3), (4, 3), &get("P"), 3),
        &m,
        TOL,
        "Q R P",
    );
    let l3 = get("L₃");
    close(
        &times(&times(&l3, (3, 3), &get("D₃"), 3), (3, 3), &adjoint(&l3, 3, 3), 3),
        &n,
        TOL,
        "L D Lᴴ",
    );
    close(&get("D₃"), &adjoint(&get("D₃"), 3, 3), 0.0, "D₃ Hermitian");
    let v = get("V");
    close(
        &times(&times(&v, (3, 3), &get("Λ"), 3), (3, 3), &adjoint(&v, 3, 3), 3),
        &h,
        TOL,
        "V Λ Vᴴ",
    );
    close(&times(&adjoint(&v, 3, 3), (3, 3), &v, 3), &identity, TOL, "Vᴴ V");
    // L of `lu`: the rows of a unit lower triangular matrix in another order, |lᵢⱼ| ≤ 1
    let l1 = get("L₁");
    let mut rows: Vec<usize> = (0..3)
        .map(|i| (0..3).filter(|j| l1[i * 3 + j] != C::new(0.0, 0.0)).count())
        .collect();
    rows.sort();
    assert_eq!(rows, [1, 2, 3], "{l1:?}");
    assert!(l1.iter().all(|z| z.norm() <= 1.0 + TOL), "{l1:?}");
}

/// A complex matrix that is not Hermitian, given to a decomposition that needs one, and the condition of a complex system.
#[test]
fn what_complex_decompositions_refuse_and_say() {
    let src = "definition D : LinearAlgebra, Analysis\n  let A ∈ ℂ^{2×2}\n  K ≔ chol(A)\n\nmodel m ≔ D\n";
    // Hermitian but for a diagonal that is not real
    for (a, hermitian) in [
        (
            complex(&[2, 2], &[(2.0, 0.0), (0.0, 1.0), (0.0, -1.0), (2.0, 0.0)]),
            true,
        ),
        (
            complex(&[2, 2], &[(2.0, 0.0), (0.0, 1.0), (0.0, 1.0), (2.0, 0.0)]),
            false,
        ),
        (
            complex(&[2, 2], &[(2.0, 1e-6), (0.0, 1.0), (0.0, -1.0), (2.0, 0.0)]),
            false,
        ),
    ] {
        match run_on("MmsmFaer", src, given(&[("A", a)])) {
            Ok(out) => assert!(hermitian, "{out:?}"),
            Err(e) => {
                assert!(!hermitian, "{e}");
                assert_eq!(e.code, Some("E023"), "{e}");
                assert!(e.message.contains("the complex matrix is not Hermitian"), "{e}");
            }
        }
    }
    // κ₁ = 3.387e10 (numpy), estimated
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/fixtures/complex/decompositions.json");
    let o: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert!((o["ill_kappa"].as_f64().unwrap() / 3.387e10 - 1.0).abs() < 1e-3);
    let src = "definition D : LinearAlgebra, Analysis\n  let C ∈ ℂ^{8×8},  b ∈ ℂ^8\n  x ≔ C \\ b\n\nmodel m ≔ D\n";
    let out = run_on(
        "MmsmFaer",
        src,
        given(&[
            ("C", of_oracle(&o["ill"], &[8, 8])),
            ("b", of_oracle(&o["ill_b"], &[8])),
        ]),
    )
    .unwrap();
    let said = out
        .messages
        .iter()
        .find(|m| m.contains("ill-conditioned"))
        .expect("the condition is said");
    assert!(said.contains("D_x has the condition 3e10"), "{said}");
    close(
        &elements(&out.tensors["x"]),
        &[C::new(1.0, 0.0); 8],
        1e-5,
        "the solution of the ill-conditioned system",
    );
}
