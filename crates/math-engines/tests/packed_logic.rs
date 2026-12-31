//! The logical operations held packed by the Reference and Faer engines (docs/BooleanAlgebra.md, section 6): chains of
//! ∧ ∨ ⊕ ¬ on masks of every size at the edges of words, ∃ of a packed mask, a scalar and an `any` along an axis that
//! stay on numbers, and a numeric operation after a packed one. Expected values computed here element by element,
//! and Candle, which holds its booleans as numbers, as a second engine.
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const ENGINES: [&str; 3] = ["MmsmReference", "MmsmFaer", "MmsmCandle"];

const CHAIN: &str = "definition Packed : LinearAlgebra
  let N be a set
  let a, b, c ∈ ℝ^N
  let s ∈ ℝ
  let M, W ∈ ℝ^{3×N}
  p ≔ (a > 0) ∧ (b > 0)
  q ≔ xor(p ∨ ¬(c > 0), a > b)
  r ≔ ¬(p ∧ q)
  t ≔ r ∧ (s > 0)
  anyQ ≔ any(q)
  none ≔ any(p ∧ ¬p)
  count ≔ sum(𝟙(r))
  P ≔ (M > 0) ∨ ¬(W > 0)
  rows ≔ any(P; dim = 2)

model packed ≔ Packed solved by Direct
";

fn request() -> PlanRequest {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    }
}

/// Numbers in −1 … 1, some of them zero, the same on every machine.
fn numbers(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            match (s >> 33) % 7 {
                0 => 0.0,
                k => (k as f64 - 3.5) / 3.5,
            }
        })
        .collect()
}

fn value(out: &Outputs, name: &str) -> Vec<f64> {
    out.tensors
        .get(name)
        .unwrap_or_else(|| panic!("no {name}"))
        .data
        .clone()
}

fn one(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

#[test]
fn chains_of_logical_operations_agree_with_their_definition_on_every_engine() {
    let ir = ir_of(CHAIN);
    let request = request();
    for n in [1usize, 7, 8, 9, 63, 64, 65, 130, 1000] {
        let (a, b, c) = (numbers(n, 1), numbers(n, 2), numbers(n, 3));
        let (m, w) = (numbers(3 * n, 4), numbers(3 * n, 5));
        let p: Vec<bool> = (0..n).map(|i| a[i] > 0.0 && b[i] > 0.0).collect();
        let q: Vec<bool> = (0..n).map(|i| (p[i] || c[i] <= 0.0) != (a[i] > b[i])).collect();
        let r: Vec<bool> = (0..n).map(|i| !(p[i] && q[i])).collect();
        let big_p: Vec<bool> = (0..3 * n).map(|k| m[k] > 0.0 || w[k] <= 0.0).collect();
        for s in [-1.0, 2.0] {
            let mut inputs = Inputs::default();
            for (name, v) in [("a", &a), ("b", &b), ("c", &c)] {
                inputs
                    .tensors
                    .insert(name.into(), TensorData::new(vec![n], v.clone()).unwrap());
            }
            for (name, v) in [("M", &m), ("W", &w)] {
                inputs
                    .tensors
                    .insert(name.into(), TensorData::new(vec![3, n], v.clone()).unwrap());
            }
            inputs
                .tensors
                .insert("s".into(), TensorData::new(vec![], vec![s]).unwrap());
            inputs
                .sets
                .insert("N".into(), (0..n).map(|i| format!("m{i}")).collect());
            for engine in ENGINES {
                let mut plan = ProviderRegistry::with_builtin_pure_rust()
                    .get(engine)
                    .unwrap()
                    .compile(&ir, &request)
                    .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
                let out = plan
                    .execute(&inputs, &RunBudget::new(60, 1 << 30))
                    .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
                let at = format!("{engine}, n = {n}, s = {s}");
                assert_eq!(
                    value(&out, "p"),
                    p.iter().map(|x| one(*x)).collect::<Vec<_>>(),
                    "{at}: p"
                );
                assert_eq!(
                    value(&out, "q"),
                    q.iter().map(|x| one(*x)).collect::<Vec<_>>(),
                    "{at}: q"
                );
                assert_eq!(
                    value(&out, "r"),
                    r.iter().map(|x| one(*x)).collect::<Vec<_>>(),
                    "{at}: r"
                );
                assert_eq!(
                    value(&out, "t"),
                    r.iter().map(|x| one(*x && s > 0.0)).collect::<Vec<_>>(),
                    "{at}: t, with a scalar"
                );
                assert_eq!(
                    value(&out, "anyQ"),
                    vec![one(q.iter().any(|x| *x))],
                    "{at}: ∃ of a packed mask"
                );
                assert_eq!(value(&out, "none"), vec![0.0], "{at}: ∃ of p ∧ ¬p");
                assert_eq!(
                    value(&out, "count"),
                    vec![r.iter().filter(|x| **x).count() as f64],
                    "{at}: Σ 𝟙(r)"
                );
                assert_eq!(
                    value(&out, "P"),
                    big_p.iter().map(|x| one(*x)).collect::<Vec<_>>(),
                    "{at}: P"
                );
                let rows: Vec<f64> = (0..3)
                    .map(|i| one(big_p[i * n..(i + 1) * n].iter().any(|x| *x)))
                    .collect();
                assert_eq!(value(&out, "rows"), rows, "{at}: any along an axis");
            }
        }
    }
}

const COMPARISONS: &str = "definition Compared : LinearAlgebra
  let N be a set
  let a, b ∈ ℝ^N
  let s ∈ ℝ
  let M ∈ ℝ^{3×N}
  lt ≔ a < b
  le ≔ a ≤ b
  gt ≔ a > s
  ge ≔ s ≥ b
  eq ≔ a = b
  ne ≔ a ≠ 0
  some ≔ any(a ≥ b)
  every ≔ ∀ x ∈ N: a_x ≥ −1
  both ≔ (a < b) ∧ (b ≠ 0)
  wide ≔ M > 0

model compared ≔ Compared solved by Direct
";

/// The comparisons packed by the Reference and Faer engines (docs/BooleanAlgebra.md, section 6): of two arrays of one
/// shape, of an array and a number on either side, ∃ and ∀ over them, and of a matrix, against their definition.
#[test]
fn comparisons_agree_with_their_definition_on_every_engine() {
    let ir = ir_of(COMPARISONS);
    let request = request();
    for n in [1usize, 7, 8, 9, 63, 64, 65, 130, 1000] {
        let (a, b, m) = (numbers(n, 11), numbers(n, 12), numbers(3 * n, 13));
        for s in [-0.5, 0.0, 0.5] {
            let mut inputs = Inputs::default();
            for (name, v) in [("a", &a), ("b", &b)] {
                inputs.tensors.insert(name.into(), TensorData::new(vec![n], v.clone()).unwrap());
            }
            inputs.tensors.insert("M".into(), TensorData::new(vec![3, n], m.clone()).unwrap());
            inputs.tensors.insert("s".into(), TensorData::new(vec![], vec![s]).unwrap());
            inputs.sets.insert("N".into(), (0..n).map(|i| format!("m{i}")).collect());
            let each = |f: &dyn Fn(usize) -> bool| (0..n).map(|i| one(f(i))).collect::<Vec<_>>();
            for engine in ENGINES {
                let mut plan = ProviderRegistry::with_builtin_pure_rust()
                    .get(engine)
                    .unwrap()
                    .compile(&ir, &request)
                    .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
                let out = plan.execute(&inputs, &RunBudget::new(60, 1 << 30)).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
                let at = format!("{engine}, n = {n}, s = {s}");
                assert_eq!(value(&out, "lt"), each(&|i| a[i] < b[i]), "{at}: a < b");
                assert_eq!(value(&out, "le"), each(&|i| a[i] <= b[i]), "{at}: a ≤ b");
                assert_eq!(value(&out, "gt"), each(&|i| a[i] > s), "{at}: a > s");
                assert_eq!(value(&out, "ge"), each(&|i| s >= b[i]), "{at}: s ≥ b");
                assert_eq!(value(&out, "eq"), each(&|i| a[i] == b[i]), "{at}: a = b");
                assert_eq!(value(&out, "ne"), each(&|i| a[i] != 0.0), "{at}: a ≠ 0");
                assert_eq!(value(&out, "some"), vec![one((0..n).any(|i| a[i] >= b[i]))], "{at}: ∃");
                assert_eq!(value(&out, "every"), vec![one((0..n).all(|i| a[i] >= -1.0))], "{at}: ∀");
                assert_eq!(value(&out, "both"), each(&|i| a[i] < b[i] && b[i] != 0.0), "{at}: a < b ∧ b ≠ 0");
                assert_eq!(value(&out, "wide"), m.iter().map(|x| one(*x > 0.0)).collect::<Vec<_>>(), "{at}: M > 0");
            }
        }
    }
}

const COUNTS: &str = "definition Counted : LinearAlgebra
  let N be a set
  let v ∈ ℝ^N
  let W ∈ ℝ^{3×N}
  S ≔ {x ∈ N | v_x > 0}
  card ≔ |S|
  unique ≔ ∃! x ∈ N: v_x > 0
  ones ≔ sum(𝟙(v > 0))
  all ≔ sum(𝟙(W > 0))
  rows ≔ sum(𝟙(W > 0); dim = 2)

model counted ≔ Counted solved by Direct
";

/// |S|, ∃! and sums of 𝟙 counted on the words of a packed mask (docs/BooleanAlgebra.md, section 6): sets with exactly
/// k members for k at the edges of words, in carriers with and without a partial last word, against counts made here.
#[test]
fn counts_of_packed_masks_agree_with_their_definition_on_every_engine() {
    let ir = ir_of(COUNTS);
    let request = request();
    for k in [0usize, 1, 2, 63, 64, 65, 127, 128, 129, 10_000] {
        for extra in [0usize, 3, 64] {
            let n = k + extra;
            if n == 0 {
                continue;
            }
            // k positive members spread over the carrier, the others zero or negative
            let mut v: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { -1.0 }).collect();
            let step = if k == 0 { 1 } else { n / k };
            let mut placed = 0;
            let mut i = 0;
            while placed < k {
                if v[i] <= 0.0 {
                    v[i] = 1.0 + i as f64;
                    placed += 1;
                }
                i = (i + step.max(1)) % n;
            }
            let w = numbers(3 * n, 21);
            let mut inputs = Inputs::default();
            inputs.tensors.insert("v".into(), TensorData::new(vec![n], v.clone()).unwrap());
            inputs.tensors.insert("W".into(), TensorData::new(vec![3, n], w.clone()).unwrap());
            inputs.sets.insert("N".into(), (0..n).map(|i| format!("m{i}")).collect());
            let positive = w.iter().filter(|x| **x > 0.0).count() as f64;
            let rows: Vec<f64> = (0..3).map(|r| w[r * n..(r + 1) * n].iter().filter(|x| **x > 0.0).count() as f64).collect();
            for engine in ENGINES {
                let mut plan = ProviderRegistry::with_builtin_pure_rust()
                    .get(engine)
                    .unwrap()
                    .compile(&ir, &request)
                    .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
                let out = plan.execute(&inputs, &RunBudget::new(60, 1 << 30)).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
                let at = format!("{engine}, k = {k}, n = {n}");
                assert_eq!(value(&out, "card"), vec![k as f64], "{at}: |S|");
                assert_eq!(value(&out, "unique"), vec![one(k == 1)], "{at}: ∃!");
                assert_eq!(value(&out, "ones"), vec![k as f64], "{at}: sum 𝟙");
                assert_eq!(value(&out, "all"), vec![positive], "{at}: sum 𝟙 of a matrix");
                assert_eq!(value(&out, "rows"), rows, "{at}: sum 𝟙 along an axis");
            }
        }
    }
}
