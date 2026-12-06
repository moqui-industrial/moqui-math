//! The reference executor walks the DAG of a translated `.math` model (T5.2, Correzioni C/D).

mod common;
use common::{corpus, ir_of};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathProvider, PlanRequest, ReferenceProvider, RunBudget};

fn run(src: &str, inputs: Inputs, outputs: &[&str]) -> Result<math_engines::Outputs, math_engines::MathError> {
    let ir = ir_of(src);
    let req = PlanRequest {
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    };
    let mut plan = ReferenceProvider.compile(&ir, &req)?;
    plan.execute(&inputs, &RunBudget::new(60, 1 << 30))
}

#[test]
fn matrix_product_uses_the_callers_a() {
    let mut inputs = Inputs::default();
    inputs.tensors.insert(
        "A".into(),
        TensorData::new(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap(),
    );
    let out = run(&corpus("matrix_product.math"), inputs, &["C"]).unwrap();
    let c = &out.tensors["C"];
    assert_eq!(c.shape, vec![2, 2]);
    // [1 2 3; 4 5 6] [7 8; 9 10; 11 12] by hand
    assert_eq!(c.data, vec![58., 64., 139., 154.]);
}

#[test]
fn a_symbol_without_value_is_an_error_on_its_record() {
    let err = run(&corpus("matrix_product.math"), Inputs::default(), &["C"]).unwrap_err();
    assert!(err.message.contains("`A` senza valore"), "{}", err.message);
    assert_eq!(err.record.as_deref(), Some("MatrixAlgebra_A"));
}

#[test]
fn an_undeclared_input_is_an_error() {
    let mut inputs = Inputs::default();
    inputs
        .tensors
        .insert("Z".into(), TensorData::new(vec![], vec![1.]).unwrap());
    let err = run(&corpus("matrix_product.math"), inputs, &["C"]).unwrap_err();
    assert!(err.message.contains("`Z` non dichiarato"), "{}", err.message);
}

#[test]
fn frobenius_norm_of_a_is_sqrt_70() {
    // the corpus model without the decompositions, which are faer's (the executor refuses the whole model otherwise)
    let text = corpus("matrix_decompositions.math");
    let src: Vec<&str> = text
        .lines()
        .filter(|l| {
            !["svd", "𝒯", "𝒢", "coordinate systems", "T_{world"]
                .iter()
                .any(|k| l.contains(k))
        })
        .collect();
    let out = run(&src.join("\n"), Inputs::default(), &["ν"]).unwrap();
    assert!((out.tensors["ν"].data[0] - 70f64.sqrt()).abs() < 1e-12);
}

#[test]
fn damped_oscillator_closed_form_is_evaluated_from_its_where() {
    // x(t) ≔ A e^{−ζ ωₙ t} cos(ω_d t) at t = 1 with the model's ζ = 0.12, ωₙ = 4, A = 1
    let mut inputs = Inputs::default();
    inputs
        .tensors
        .insert("t".into(), TensorData::new(vec![], vec![1.0]).unwrap());
    let out = run(&corpus("damped_oscillator.math"), inputs, &["x"]).unwrap();
    let (z, w, t) = (0.12f64, 4.0f64, 1.0f64);
    let wd = w * (1.0 - z * z).sqrt();
    let expected = (-z * w * t).exp() * (wd * t).cos();
    assert!(
        (out.tensors["x"].data[0] - expected).abs() < 1e-12,
        "{:?} vs {expected}",
        out.tensors["x"]
    );
}
