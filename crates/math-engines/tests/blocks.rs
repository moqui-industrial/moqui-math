//! Blocks `∀ ℓ ∈ L:` over a set whose members come with the run (Language.md 8.7), against the same text with the
//! members in its definition.

mod common;

use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::unroll::unroll;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const LIMIT: usize = 1_000_000;

fn component() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn residual() -> String {
    std::fs::read_to_string(component().join("test/fixtures/blocks/residual.math")).unwrap()
}

fn run_model(engine: &str, src: &str, model: &str, inputs: &Inputs, outputs: &[&str]) -> Result<Outputs, MathError> {
    let mut inputs = inputs.clone();
    let mut ir = ir_of(src);
    if let Some(u) = unroll(&ir, Some(model), &mut inputs, LIMIT)? {
        ir = u.ir;
    }
    let view = math_engines::model::ModelView::new(&ir, Some(model))?;
    math_engines::check::structure(&view)?;
    let seed = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let request = PlanRequest {
        model_id: Some(model.into()),
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    registry
        .get(engine)
        .unwrap()
        .compile(&ir, &request)?
        .execute(&inputs, &RunBudget::new(60, 1 << 30))
}

/// The text with `n` members in the definition, unrolled by the translator.
fn fixed(n: usize) -> String {
    let members = (0..n).map(|k| k.to_string()).collect::<Vec<_>>().join(", ");
    let digits = |n: usize| {
        n.to_string()
            .chars()
            .map(|c| "⁰¹²³⁴⁵⁶⁷⁸⁹".chars().nth(c as usize - 48).unwrap())
            .collect::<String>()
    };
    residual()
        .replace(
            "let L be an ordered set",
            &format!("let L = ({members}{})", if n == 1 { "," } else { "" }),
        )
        .replace("h⁽ᴸ⁾", &format!("h⁽{}⁾", digits(n)))
        .split("model residual_two")
        .next()
        .unwrap()
        .to_string()
}

/// Weights and steps of `n` layers, no two alike and small enough for any depth.
fn layers(n: usize) -> (Vec<f64>, Vec<f64>) {
    let w = (0..4 * n).map(|k| ((k * 37 % 23) as f64 - 11.0) / 16.0).collect();
    let s = (0..n).map(|k| ((k * 5 % 7) as f64 - 3.0) / (4.0 * n as f64)).collect();
    (w, s)
}

fn array(shape: &[usize], data: &[f64]) -> TensorData {
    TensorData {
        shape: shape.to_vec(),
        data: data.to_vec(),
        imaginary: None,
    }
}

fn inputs_of(n: usize) -> Inputs {
    let (w, s) = layers(n);
    let mut i = Inputs::default();
    i.sets.insert("L".into(), (0..n).map(|k| k.to_string()).collect());
    i.tensors.insert("x".into(), array(&[2], &[1.0, -0.5]));
    i.tensors.insert("W⁽ˡ⁾".into(), array(&[n, 2, 2], &w));
    i.tensors.insert("s⁽ˡ⁾".into(), array(&[n], &s));
    i
}

fn by_hand(n: usize) -> Vec<f64> {
    let (w, s) = layers(n);
    let mut h = [2.0, -1.0];
    for k in 0..n {
        let m = &w[4 * k..4 * k + 4];
        let a = [m[0] * h[0] + m[1] * h[1], m[2] * h[0] + m[3] * h[1]];
        h = [h[0] + s[k] * a[0], h[1] + s[k] * a[1]];
    }
    h.to_vec()
}

#[test]
fn one_block_at_any_depth() {
    for n in [1, 2, 17, 1000] {
        let out = run_model("MmsmReference", &residual(), "residual", &inputs_of(n), &["h⁽ᴸ⁾", "y"]).unwrap();
        let h = by_hand(n);
        assert_eq!(out.tensors["h⁽ᴸ⁾"].data, h, "{n}");
        assert_eq!(out.tensors["y"].data, [h[0] + h[1]], "{n}");
    }
}

/// The same symbols, with the same values digit by digit, as the members written in the definition.
#[test]
fn as_the_members_in_the_definition() {
    for n in [1usize, 2, 17] {
        let (w, s) = layers(n);
        let mut one_by_one = Inputs::default();
        one_by_one.tensors.insert("x".into(), array(&[2], &[1.0, -0.5]));
        let digits = |k: usize| {
            k.to_string()
                .chars()
                .map(|c| "⁰¹²³⁴⁵⁶⁷⁸⁹".chars().nth(c as usize - 48).unwrap())
                .collect::<String>()
        };
        for k in 0..n {
            one_by_one
                .tensors
                .insert(format!("W⁽{}⁾", digits(k)), array(&[2, 2], &w[4 * k..4 * k + 4]));
            one_by_one
                .tensors
                .insert(format!("s⁽{}⁾", digits(k)), array(&[], &s[k..k + 1]));
        }
        for engine in ["MmsmReference", "MmsmFaer"] {
            let in_definition = run_model(engine, &fixed(n), "residual", &one_by_one, &[]).unwrap();
            let mut at_run = run_model(engine, &residual(), "residual", &inputs_of(n), &[]).unwrap();
            let last = at_run.tensors.remove("h⁽ᴸ⁾").expect("the last value");
            assert_eq!(last.data, at_run.tensors[&format!("h⁽{}⁾", digits(n))].data);
            let sorted = |o: &Outputs| {
                let mut v: Vec<_> = o
                    .tensors
                    .iter()
                    .map(|(k, t)| (k.clone(), t.shape.clone(), t.data.clone()))
                    .collect();
                v.sort_by(|a, b| a.0.cmp(&b.0));
                v
            };
            assert_eq!(sorted(&at_run), sorted(&in_definition), "{engine} {n}");
            // the inputs of a family can come one by one too
            let mut separate = one_by_one.clone();
            separate
                .sets
                .insert("L".into(), (0..n).map(|k| k.to_string()).collect());
            let separate = run_model(engine, &residual(), "residual", &separate, &["y"]).unwrap();
            assert_eq!(separate.tensors["y"].data, in_definition.tensors["y"].data);
        }
    }
}

#[test]
fn the_members_of_the_model_and_numbers_as_members() {
    let mut i = inputs_of(2);
    let expected = run_model("MmsmReference", &residual(), "residual", &i, &["y"])
        .unwrap()
        .tensors["y"]
        .data
        .clone();
    i.sets.clear();
    let of_model = run_model("MmsmReference", &residual(), "residual_two", &i, &["y"]).unwrap();
    assert_eq!(of_model.tensors["y"].data, expected);
    // `"L": [0, 1]` from JSON
    i.tensors.insert("L".into(), array(&[2], &[0.0, 1.0]));
    let numbers = run_model("MmsmReference", &residual(), "residual", &i, &["y"]).unwrap();
    assert_eq!(numbers.tensors["y"].data, expected);
}

#[test]
fn members_and_data_that_do_not_fit() {
    let with = |members: &[&str]| {
        let mut i = inputs_of(2);
        i.sets
            .insert("L".into(), members.iter().map(|m| m.to_string()).collect());
        run_model("MmsmReference", &residual(), "residual", &i, &[]).unwrap_err()
    };
    // L empty is a valid binding (Language.md 8.18, B0.1): two layers of data for no member do not fit
    let none = with(&[]);
    assert_eq!(none.code, Some("E003"), "{none:?}");
    assert_eq!(with(&["0", "0"]).code, Some("E006"));
    for members in [["1", "0"], ["a", "b"], ["0", "1.5"]] {
        let e = with(&members);
        assert_eq!(e.code, Some("E007"), "{e:?}");
    }
    // no value at ⁽¹⁾: the members begin after the start
    let e = with(&["1", "2"]);
    assert!(e.code == Some("E015") && e.message.contains("h⁽¹⁾"), "{e:?}");
    let e = with(&["0", "1", "2"]);
    assert!(
        e.code == Some("E003") && e.message.contains("W⁽ˡ⁾") || e.message.contains("s⁽ˡ⁾"),
        "{e:?}"
    );
    let mut none = inputs_of(2);
    none.sets.clear();
    assert_eq!(
        run_model("MmsmReference", &residual(), "residual", &none, &[])
            .unwrap_err()
            .code,
        Some("E001")
    );
    let mut twice = inputs_of(2);
    twice.tensors.insert("s⁽¹⁾".into(), array(&[], &[1.0]));
    assert!(
        run_model("MmsmReference", &residual(), "residual", &twice, &[])
            .unwrap_err()
            .message
            .contains("twice")
    );
    let ir = ir_of(&residual());
    let e = unroll(&ir, Some("residual"), &mut inputs_of(17), 100).unwrap_err();
    assert_eq!(e.code, Some("E030"));
    assert!(e.message.contains("with 17 members"), "{e:?}");
}

/// Two sets of their own sizes in one model, a decomposition in a block, a block that steps two values, and a set with
/// a name of several letters.
#[test]
fn two_sets_and_several_results() {
    let src = "definition Two : LinearAlgebra, Analysis
  let L, Steps be ordered sets
  let A⁽ˡ⁾ ∈ ℝ^{2×2} ∀ ℓ ∈ L
  let c⁽ˡ⁾ ∈ ℝ ∀ ℓ ∈ Steps
  p⁽⁰⁾ ≔ 1
  q⁽⁰⁾ ≔ 1
  ∀ ℓ ∈ L:
    Q⁽ˡ⁾ R⁽ˡ⁾ ≔ qr(A⁽ˡ⁾)
    B⁽ˡ⁾ ≔ Q⁽ˡ⁾ R⁽ˡ⁾
  ∀ ℓ ∈ Steps:
    p⁽ˡ⁺¹⁾ ≔ p⁽ˡ⁾ + q⁽ˡ⁾
    q⁽ˡ⁺¹⁾ ≔ c⁽ˡ⁾ p⁽ˡ⁺¹⁾
  z ≔ p⁽Steps⁾ − q⁽Steps⁾

model two ≔ Two solved by Faer
";
    let mut i = Inputs::default();
    i.sets.insert("L".into(), vec!["0".into(), "1".into()]);
    i.sets.insert("Steps".into(), vec!["0".into(), "1".into(), "2".into()]);
    let a = [2.0, 1.0, 1.0, 3.0, 0.5, -1.0, 4.0, 2.0];
    i.tensors.insert("A⁽ˡ⁾".into(), array(&[2, 2, 2], &a));
    i.tensors.insert("c⁽ˡ⁾".into(), array(&[3], &[2.0, 3.0, 0.5]));
    let out = run_model("MmsmFaer", src, "two", &i, &["B⁽⁰⁾", "B⁽¹⁾", "z", "p⁽³⁾"]).unwrap();
    // p, q: (1, 1) → (2, 4) → (6, 18) → (24, 12)
    assert_eq!(out.tensors["p⁽³⁾"].data, [24.0]);
    assert_eq!(out.tensors["z"].data, [12.0]);
    for (k, name) in ["B⁽⁰⁾", "B⁽¹⁾"].iter().enumerate() {
        assert_eq!(out.tensors[*name].data.len(), 4, "{name}");
        assert!(
            out.tensors[*name]
                .data
                .iter()
                .zip(&a[4 * k..])
                .all(|(x, y)| (x - y).abs() < 1e-12),
            "{name}"
        );
    }
}

/// A block over no member is no iteration: h⁽ᴸ⁾ is the start h⁽⁰⁾ = 2 x = (2, −1), as the composition of no layer
/// is the identity (Language.md 8.18, B0.1).
#[test]
fn a_block_over_no_member_leaves_the_start() {
    for engine in ["MmsmReference", "MmsmFaer", "MmsmCandle"] {
        let out = run_model(engine, &residual(), "residual", &inputs_of(0), &["y", "h⁽ᴸ⁾"]).unwrap_or_else(|e| panic!("{engine}: {e:?}"));
        assert_eq!(out.tensors["h⁽ᴸ⁾"].data, by_hand(0), "{engine}");
        assert_eq!(out.tensors["y"].data, vec![1.0], "{engine}");
    }
}
