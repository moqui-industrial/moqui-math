//! The exponential of a matrix and the linear systems of complex numbers (Language.md 8.4), against scipy 1.18.1 and
//! numpy 2.5.5 (`test/fixtures/expm`), and identities checked by hand.
#![cfg(feature = "faer")]

use math_engines::faer_provider::linear_algebra;
use math_engines::tensor::TensorData;
use serde_json::Value;

fn oracle() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/fixtures/expm/expm.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// A list or a list of lists, real or `{"real", "imaginary"}`.
fn tensor(v: &Value) -> TensorData {
    fn flat(v: &Value, shape: &mut Vec<usize>, data: &mut Vec<f64>, depth: usize) {
        match v.as_array() {
            Some(items) => {
                if shape.len() == depth {
                    shape.push(items.len());
                }
                items.iter().for_each(|i| flat(i, shape, data, depth + 1));
            }
            None => data.push(v.as_f64().unwrap()),
        }
    }
    let part = |v: &Value| {
        let (mut shape, mut data) = (Vec::new(), Vec::new());
        flat(v, &mut shape, &mut data, 0);
        (shape, data)
    };
    match v.get("real") {
        Some(re) => {
            let (shape, data) = part(re);
            TensorData {
                shape,
                data,
                imaginary: Some(part(&v["imaginary"]).1),
            }
        }
        None => {
            let (shape, data) = part(v);
            TensorData {
                shape,
                data,
                imaginary: None,
            }
        }
    }
}

/// The largest difference of two values, real and imaginary parts, over the largest modulus of the expected one.
fn relative(got: &TensorData, expected: &TensorData) -> f64 {
    assert_eq!(got.shape, expected.shape);
    let zeros = vec![0.0; expected.data.len()];
    let (gi, ei) = (
        got.imaginary.as_ref().unwrap_or(&zeros),
        expected.imaginary.as_ref().unwrap_or(&zeros),
    );
    let size = expected
        .data
        .iter()
        .zip(ei)
        .map(|(a, b)| a.hypot(*b))
        .fold(0.0, f64::max);
    assert_eq!(got.data.len(), expected.data.len());
    let worst = (0..expected.data.len())
        .map(|k| (got.data[k] - expected.data[k]).hypot(gi[k] - ei[k]))
        .fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) });
    worst / size
}

/// e^A as scipy's `expm` for every degree of the approximant, with and without squarings, real and complex: within
/// 1e-13 of its largest element (2.5e-14 at most, after three squarings).
#[test]
fn the_exponential_is_that_of_scipy() {
    let oracle = oracle();
    for (name, case) in oracle["expm"].as_object().unwrap() {
        let got = linear_algebra("TtMatrixExp", &[tensor(&case["A"])], None)
            .unwrap()
            .value;
        let expected = tensor(&case["expm"]);
        assert_eq!(got.imaginary.is_some(), expected.imaginary.is_some(), "{name}: complex");
        let r = relative(&got, &expected);
        assert!(r < 1e-13, "{name}: relative difference {r:e}");
    }
}

/// The rotation by θ is e^{θ J}, and e^A e^{−A} is I (by hand).
#[test]
fn the_exponential_keeps_its_identities() {
    let theta = 0.7_f64;
    let j = TensorData {
        shape: vec![2, 2],
        data: vec![0.0, -theta, theta, 0.0],
        imaginary: None,
    };
    let r = linear_algebra("TtMatrixExp", &[j], None).unwrap().value;
    let by_hand = [theta.cos(), -theta.sin(), theta.sin(), theta.cos()];
    assert_eq!(r.data.len(), 4);
    assert!(
        r.data.iter().zip(by_hand).all(|(a, b)| (a - b).abs() < 1e-15),
        "{:?}",
        r.data
    );
    let a = TensorData {
        shape: vec![3, 3],
        data: vec![1.0, 2.0, 0.5, -3.0, 0.25, 4.0, 2.0, -1.0, -6.0],
        imaginary: None,
    };
    let minus = TensorData {
        data: a.data.iter().map(|x| -x).collect(),
        ..a.clone()
    };
    let (e, f) = (
        linear_algebra("TtMatrixExp", &[a], None).unwrap().value,
        linear_algebra("TtMatrixExp", &[minus], None).unwrap().value,
    );
    for i in 0..3 {
        for k in 0..3 {
            let p: f64 = (0..3).map(|j| e.data[i * 3 + j] * f.data[j * 3 + k]).sum();
            assert!((p - if i == k { 1.0 } else { 0.0 }).abs() < 1e-12, "({i}, {k}): {p}");
        }
    }
}

/// `A \ B`, least squares and `A⁻¹` of complex numbers as numpy's `solve`, `lstsq` and `inv`.
#[test]
fn complex_systems_are_those_of_numpy() {
    let oracle = oracle();
    for (name, case) in oracle["systems"].as_object().unwrap() {
        let got = match case.get("B") {
            Some(b) => linear_algebra("TtTensorSolve", &[tensor(&case["A"]), tensor(b)], None),
            None => linear_algebra("TtMatrixInverse", &[tensor(&case["A"])], None),
        }
        .unwrap()
        .value;
        let r = relative(&got, &tensor(&case["X"]));
        assert!(r < 1e-13, "{name}: relative difference {r:e}");
    }
}

/// What they refuse: a matrix that is not square, a singular complex system, an exponential too large, a complex
/// operand of an operation of real numbers.
#[test]
fn what_they_refuse() {
    let rect = TensorData {
        shape: vec![2, 3],
        data: vec![1.0; 6],
        imaginary: None,
    };
    assert!(linear_algebra("TtMatrixExp", &[rect], None).is_err());
    let singular = TensorData {
        shape: vec![2, 2],
        data: vec![1.0, 2.0, 2.0, 4.0],
        imaginary: Some(vec![1.0, 1.0, 2.0, 2.0]),
    };
    let b = TensorData {
        shape: vec![2],
        data: vec![1.0, 1.0],
        imaginary: None,
    };
    let (code, _) = linear_algebra("TtTensorSolve", &[singular.clone(), b], None).unwrap_err();
    assert_eq!(code, Some("E023"));
    let huge = TensorData {
        shape: vec![1, 1],
        data: vec![800.0],
        imaginary: None,
    };
    let (code, message) = linear_algebra("TtMatrixExp", &[huge], None).unwrap_err();
    assert_eq!(code, Some("E023"), "{message:?}");
    // taken since 22 December 2026: A of rank 1 has A† = Aᴴ / ‖A‖²_F, ‖A‖²_F = 35, and its rank is 1; its least singular
    // value is the rounding of 0, so its condition is above 1/ε in order, as numpy's
    let p = linear_algebra("TtMatrixPseudoInverse", std::slice::from_ref(&singular), None)
        .unwrap()
        .value;
    let want = [(1.0, -1.0), (2.0, -2.0), (2.0, -1.0), (4.0, -2.0)].map(|(re, im)| (re / 35.0, im / 35.0));
    for (k, (re, im)) in want.iter().enumerate() {
        let im_got = p.imaginary.as_ref().unwrap()[k];
        assert!((p.data[k] - re).abs() < 1e-15 && (im_got - im).abs() < 1e-15, "{p:?}");
    }
    assert_eq!(
        linear_algebra("TtMatrixRank", std::slice::from_ref(&singular), None)
            .unwrap()
            .value
            .data,
        [1.0]
    );
    assert!(
        linear_algebra("TtMatrixCondition", &[singular], None)
            .unwrap()
            .value
            .data[0]
            > 1e15
    );
}
