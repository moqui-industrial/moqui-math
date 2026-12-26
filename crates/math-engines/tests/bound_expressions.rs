//! Notation plan N11: an input of a component bound to an expression that the component reads twice is computed
//! once (Language.md 11.10). `f ≔ z z` with `z = x + 1` at x = 2 is 9; with `z` a random draw, f is that one draw
//! squared, which two draws would not give.
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, PlanRequest, ProviderRegistry, RunBudget};

fn square_of(bind: &str) -> (Vec<f64>, Vec<f64>, String) {
    let src = format!(
        "definition Sq : LinearAlgebra\n  let z ∈ ℝ\n  f ≔ z z\n\n\
         definition Top : LinearAlgebra\n  let x ∈ ℝ\n  uses Sq as a\n  a: z = {bind}\n  y ≔ a.f\n\n\
         model top ≔ Top solved by Reference\n"
    );
    let t = math_lang::translate(
        &src,
        "t.math",
        &math_lang::vocab::seed::SeedVocabulary::load_from_component_dir(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
        )
        .unwrap(),
        &math_lang::Options::default(),
    )
    .unwrap();
    let ir = ir_of(&src);
    let mut inputs = Inputs::default();
    inputs.tensors.insert("x".into(), TensorData::new(vec![], vec![2.0]).unwrap());
    let req = PlanRequest {
        outputs: vec!["y".into(), "a.z".into()],
        ..Default::default()
    };
    let out = ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmReference")
        .unwrap()
        .compile(&ir, &req)
        .and_then(|mut p| p.execute(&inputs, &RunBudget::new(10, 1 << 20)))
        .unwrap();
    (out.tensors["y"].data.clone(), out.tensors["a.z"].data.clone(), t.xml)
}

#[test]
fn an_expression_read_twice_by_a_component_is_computed_once() {
    let (y, z, xml) = square_of("x + 1");
    assert_eq!((y, z), (vec![9.0], vec![3.0]));
    // one formula `a.z` that `a.f` reads twice, not the sum copied into the product
    assert_eq!(xml.matches("\"TtTensorAdd\"").count(), 1, "{xml}");
    let (y, z, xml) = square_of("random(7; distribution = normal(0, 1))");
    assert_eq!(xml.matches("\"TtRandom\"").count(), 1, "{xml}");
    assert_eq!(y, vec![z[0] * z[0]], "one draw, squared");
}
