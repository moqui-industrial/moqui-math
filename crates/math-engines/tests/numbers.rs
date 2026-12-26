//! Audit plan R1 (R012): the arithmetic that a model writes gives the same numbers on the reference engine and on
//! Candle, written as a formula or folded from constants. Every value by hand: −1 mod 3 = 2 (remainder, the sign of the
//! divisor), fmod(−1, 3) = −1 (the sign of the dividend), 7 mod −3 = −2; A B = [[12, 7], [45, 16]] for
//! A = [[1, 2, 3], [4, 5, 6]] and B = [[10, 0], [1, 2], [0, 1]]; A ⊙ A and 2 · A + 1 elementwise.
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const SRC: &str = "definition Arith \"arithmetic\" : LinearAlgebra, Analysis
  let a, n ∈ ℝ
  let A ∈ ℝ^{2×3}
  let B ∈ ℝ^{3×2}
  r1 ≔ remainder(a, n)
  r2 ≔ a mod n
  r3 ≔ fmod(a, n)
  r4 ≔ remainder(7, −3)
  r5 ≔ fmod(7, −3)
  s ≔ a + n
  P ≔ A B
  E ≔ A ⊙ A
  L ≔ 2 · A + 1

model arith ≔ Arith solved by Direct
  where a = −1, n = 3
";

fn run(engine: &str) -> Outputs {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let mut inputs = Inputs::default();
    inputs.tensors.insert("A".into(), TensorData::new(vec![2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap());
    inputs.tensors.insert("B".into(), TensorData::new(vec![3, 2], vec![10., 0., 1., 2., 0., 1.]).unwrap());
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap_or_else(|| panic!("engine {engine}"))
        .compile(&ir_of(SRC), &request)
        .and_then(|mut p| p.execute(&inputs, &RunBudget::new(60, 1 << 30)))
        .unwrap_or_else(|e| panic!("{engine}: {}", e.message))
}

fn exactly(out: &Outputs, name: &str, shape: &[usize], want: &[f64], engine: &str) {
    let t = out.tensors.get(name).unwrap_or_else(|| panic!("{engine}: no `{name}` in {:?}", out.tensors.keys()));
    assert_eq!(t.shape, shape, "{engine}: shape of {name}");
    assert_eq!(t.data, want, "{engine}: {name}");
}

#[test]
fn the_reference_engine_and_candle_compute_the_same_numbers() {
    for engine in ["MmsmReference", "MmsmCandle"] {
        let out = run(engine);
        exactly(&out, "r1", &[], &[2.0], engine);
        exactly(&out, "r2", &[], &[2.0], engine);
        exactly(&out, "r3", &[], &[-1.0], engine);
        exactly(&out, "r4", &[], &[-2.0], engine);
        exactly(&out, "r5", &[], &[1.0], engine);
        exactly(&out, "s", &[], &[2.0], engine);
        exactly(&out, "P", &[2, 2], &[12., 7., 45., 16.], engine);
        exactly(&out, "E", &[2, 3], &[1., 4., 9., 16., 25., 36.], engine);
        exactly(&out, "L", &[2, 3], &[3., 5., 7., 9., 11., 13.], engine);
    }
}
