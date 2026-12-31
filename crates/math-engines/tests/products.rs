//! B3 (Language.md 8.18): products of sets, relations made by a comprehension over a product, and quantifiers inside
//! quantifiers over computed subsets. Expected by hand:
//! - A = {1, 2, 3, 4}, v = (−1, 2, 0, 3): S ≔ {x ∈ A | v_x > 0} = {2, 4}; ∀ x ∈ S: ∃ y ∈ A: v_x > v_y is true;
//!   ∃ x ∈ S: ∀ y ∈ A: v_x ≥ v_y is true (x = 4); ∃! x, y ∈ A: v_x + v_y = 5 is false ((2, 4) and (4, 2)), and true
//!   with x < y;
//! - P ≔ {(x, y) ∈ A × A | v_x < v_y} has the 6 pairs (1, 2), (1, 3), (1, 4), (2, 4), (3, 2), (3, 4); every pair of P
//!   has x ≠ y; exactly one pair of P has x = 2, (2, 4); ∀ (x, y) ∈ A × A: v_x < v_y ∨ v_y ≤ v_x is true;
//! - edges 1 → 2, 2 → 3, 4 → 4, X ≔ {x ∈ V | x = 1}: {y ∈ V | ∃ x ∈ X: Q_{x,y}} with Q ≔ R* is {1, 2, 3};
//! - the second run, v = (3, 0, 2, −1): S = {1, 3}, ∀ x ∈ S: ∃ y ∈ A: v_x > v_y is true, ∃ x ∈ S: ∀ y: v_x ≥ v_y is
//!   true (x = 1), P has the 6 pairs (2, 1), (2, 3), (3, 1), (4, 1), (4, 2), (4, 3), ∃! x, y with v_x + v_y = 5 and
//!   x < y is true ((1, 3)), and |S| = 2.
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const ENGINES: [&str; 3] = ["MmsmReference", "MmsmFaer", "MmsmCandle"];

fn request() -> &'static PlanRequest {
    static REQUEST: std::sync::OnceLock<PlanRequest> = std::sync::OnceLock::new();
    REQUEST.get_or_init(|| {
        let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
        PlanRequest { defaults: seed.parameter_defaults(), choices: seed.parameter_choices(), ..Default::default() }
    })
}

const TEXT: &str = "definition Products : LinearAlgebra
  let A = {1, 2, 3, 4}
  let V = {1, 2, 3, 4}
  let v ∈ ℝ^A
  let R ∈ 𝔹^{V×V}
  S ≔ {x ∈ A | v_x > 0}
  below ≔ ∀ x ∈ S: ∃ y ∈ A: v_x > v_y
  top ≔ ∃ x ∈ S: ∀ y ∈ A: v_x ≥ v_y
  pair ≔ ∃! x, y ∈ A: v_x + v_y = 5
  ordered ≔ ∃! x, y ∈ A: v_x + v_y = 5 ∧ x < y
  P ≔ {(x, y) ∈ A × A | v_x < v_y}
  pairs ≔ |P|
  apart ≔ ∀ (x, y) ∈ P: x ≠ y
  fromTwo ≔ ∃! (x, y) ∈ P: x = 2
  total ≔ ∀ (x, y) ∈ A × A: v_x < v_y ∨ v_y ≤ v_x
  count ≔ |S|
  Q ≔ R*
  X ≔ {x ∈ V | x = 1}
  N ≔ {y ∈ V | ∃ x ∈ X: Q_{x,y}}
  reached ≔ |N|

model products ≔ Products solved by Direct
";

fn inputs(v: [f64; 4]) -> Inputs {
    let mut inputs = Inputs::default();
    inputs.tensors.insert("v".into(), TensorData::new(vec![4], v.to_vec()).unwrap());
    // edges 1 → 2, 2 → 3, 4 → 4
    let mut r = vec![0.0; 16];
    for (i, j) in [(0, 1), (1, 2), (3, 3)] {
        r[i * 4 + j] = 1.0;
    }
    inputs.tensors.insert("R".into(), TensorData::new(vec![4, 4], r).unwrap());
    inputs
}

fn value(out: &Outputs, name: &str) -> Vec<f64> {
    out.tensors.get(name).unwrap_or_else(|| panic!("no {name}")).data.clone()
}

/// The matrix in 𝔹^{A×A} with these pairs of members (1-based), row-major.
fn pairs(of: &[(usize, usize)]) -> Vec<f64> {
    let mut m = vec![0.0; 16];
    for (x, y) in of {
        m[(x - 1) * 4 + (y - 1)] = 1.0;
    }
    m
}

#[test]
fn products_and_nested_quantifiers_give_the_values_of_the_paper_on_every_engine() {
    let ir = ir_of(TEXT);
    for engine in ENGINES {
        let mut plan = ProviderRegistry::with_builtin_pure_rust()
            .get(engine)
            .unwrap()
            .compile(&ir, request())
            .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        let out = plan.execute(&inputs([-1.0, 2.0, 0.0, 3.0]), &RunBudget::new(60, 1 << 30)).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert_eq!(value(&out, "S"), vec![0.0, 1.0, 0.0, 1.0], "{engine}: S");
        assert_eq!(value(&out, "below"), vec![1.0], "{engine}: ∀ ∃ over S");
        assert_eq!(value(&out, "top"), vec![1.0], "{engine}: ∃ ∀ over S");
        assert_eq!(value(&out, "pair"), vec![0.0], "{engine}: ∃! of a pair, two pairs");
        assert_eq!(value(&out, "ordered"), vec![1.0], "{engine}: ∃! of a pair with x < y");
        assert_eq!(value(&out, "P"), pairs(&[(1, 2), (1, 3), (1, 4), (2, 4), (3, 2), (3, 4)]), "{engine}: P");
        assert_eq!(value(&out, "pairs"), vec![6.0], "{engine}: |P|");
        assert_eq!(value(&out, "apart"), vec![1.0], "{engine}: ∀ over the pairs of P");
        assert_eq!(value(&out, "fromTwo"), vec![1.0], "{engine}: ∃! over the pairs of P");
        assert_eq!(value(&out, "total"), vec![1.0], "{engine}: ∀ over A × A");
        assert_eq!(value(&out, "N"), vec![1.0, 1.0, 1.0, 0.0], "{engine}: reached from X");
        assert_eq!(value(&out, "reached"), vec![3.0], "{engine}: |N|");
        // the same plan, another run: other subsets and relations
        let out = plan.execute(&inputs([3.0, 0.0, 2.0, -1.0]), &RunBudget::new(60, 1 << 30)).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert_eq!(value(&out, "S"), vec![1.0, 0.0, 1.0, 0.0], "{engine}: S, second run");
        assert_eq!(value(&out, "count"), vec![2.0], "{engine}: |S|, second run");
        assert_eq!(value(&out, "below"), vec![1.0], "{engine}: ∀ ∃, second run");
        assert_eq!(value(&out, "top"), vec![1.0], "{engine}: ∃ ∀, second run");
        assert_eq!(value(&out, "ordered"), vec![1.0], "{engine}: ∃! with x < y, second run");
        assert_eq!(value(&out, "P"), pairs(&[(2, 1), (2, 3), (3, 1), (4, 1), (4, 2), (4, 3)]), "{engine}: P, second run");
        assert_eq!(value(&out, "pairs"), vec![6.0], "{engine}: |P|, second run");
    }
}
