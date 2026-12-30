//! The boolean semiring in the language (Language.md 8.19): `R · S` of relations in 𝔹, `R²`, the image `sᵀ R`, `R⁺`
//! and `R*`, on Reference, Faer and Candle, against their definitions computed here element by element (paths by
//! breadth-first search), on random relations of every size at the edges of words and on the examples of 8.19.
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const ENGINES: [&str; 3] = ["MmsmReference", "MmsmFaer", "MmsmCandle"];

const TEXT: &str = "definition Rel : LinearAlgebra
  let V be a set
  let K be a set
  let R ∈ 𝔹^{V×V}
  let B ∈ 𝔹^{V×K}
  let C ∈ 𝔹^{K×V}
  let W ∈ ℝ^{V×V}
  let s ∈ 𝔹^V
  D ≔ B C
  R2 ≔ R²
  P ≔ R⁺
  Q ≔ R*
  img ≔ sᵀ R
  pre ≔ R s
  N ≔ R W
  E ≔ (R*)ᵀ · R

model rel ≔ Rel solved by Direct
";

fn request() -> PlanRequest {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    }
}

/// Booleans with about one true in `k`, the same on every machine.
fn bools(n: usize, seed: u64, k: u64) -> Vec<bool> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) % k == 0
        })
        .collect()
}

fn ones(b: &[bool]) -> Vec<f64> {
    b.iter().map(|x| if *x { 1.0 } else { 0.0 }).collect()
}

fn value(out: &Outputs, name: &str) -> Vec<f64> {
    out.tensors
        .get(name)
        .unwrap_or_else(|| panic!("no {name}"))
        .data
        .clone()
}

/// (A · B)ᵢⱼ = ⋁ₖ Aᵢₖ ∧ Bₖⱼ, by its definition; A is r × m, B is m × c, row-major.
fn product(a: &[bool], b: &[bool], r: usize, m: usize, c: usize) -> Vec<bool> {
    (0..r * c)
        .map(|ij| (0..m).any(|k| a[ij / c * m + k] && b[k * c + ij % c]))
        .collect()
}

/// The pairs joined by a path of one step or more (`star`: zero or more), by a breadth-first search from each vertex.
fn paths(r: &[bool], n: usize, star: bool) -> Vec<bool> {
    let mut out = vec![false; n * n];
    for i in 0..n {
        let mut queue: Vec<usize> = (0..n).filter(|j| r[i * n + j]).collect();
        let mut seen = vec![false; n];
        while let Some(j) = queue.pop() {
            if !seen[j] {
                seen[j] = true;
                queue.extend((0..n).filter(|k| r[j * n + k] && !seen[*k]));
            }
        }
        for j in 0..n {
            out[i * n + j] = seen[j] || (star && i == j);
        }
    }
    out
}

fn transpose(a: &[bool], r: usize, c: usize) -> Vec<bool> {
    (0..r * c).map(|ji| a[(ji % r) * c + ji / r]).collect()
}

fn run(engine: &str, n: usize, m: usize, r: &[bool], b: &[bool], c: &[bool], s: &[bool], w: &[f64]) -> Outputs {
    let mut inputs = Inputs::default();
    for (name, shape, v) in [
        ("R", vec![n, n], ones(r)),
        ("B", vec![n, m], ones(b)),
        ("C", vec![m, n], ones(c)),
        ("s", vec![n], ones(s)),
        ("W", vec![n, n], w.to_vec()),
    ] {
        inputs.tensors.insert(name.into(), TensorData::new(shape, v).unwrap());
    }
    inputs
        .sets
        .insert("V".into(), (0..n).map(|i| format!("v{i}")).collect());
    inputs
        .sets
        .insert("K".into(), (0..m).map(|i| format!("k{i}")).collect());
    let mut plan = ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(TEXT), &request())
        .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
    plan.execute(&inputs, &RunBudget::new(60, 1 << 30))
        .unwrap_or_else(|e| panic!("{engine}: {}", e.message))
}

#[test]
fn products_and_closures_agree_with_their_definition_on_every_engine() {
    for (n, m) in [
        (1usize, 1usize),
        (2, 3),
        (7, 5),
        (8, 8),
        (9, 2),
        (63, 4),
        (64, 65),
        (65, 64),
        (130, 3),
    ] {
        for density in [3u64, 9, 40] {
            let r = bools(n * n, n as u64 * 7 + density, density);
            let b = bools(n * m, n as u64 * 11 + density, density);
            let c = bools(m * n, n as u64 * 13 + density, density);
            let s = bools(n, n as u64 * 17 + density, 2);
            let w: Vec<f64> = (0..n * n).map(|k| (k % 5) as f64 - 2.0).collect();
            let star = paths(&r, n, true);
            let expected = [
                ("D", product(&b, &c, n, m, n)),
                ("R2", product(&r, &r, n, n, n)),
                ("P", paths(&r, n, false)),
                ("Q", star.clone()),
                ("img", product(&s, &r, 1, n, n)),
                ("pre", product(&r, &s, n, n, 1)),
                ("E", product(&transpose(&star, n, n), &r, n, n, n)),
            ];
            let numbers: Vec<f64> = (0..n * n)
                .map(|ij| {
                    (0..n)
                        .map(|k| if r[ij / n * n + k] { w[k * n + ij % n] } else { 0.0 })
                        .sum()
                })
                .collect();
            for engine in ENGINES {
                let out = run(engine, n, m, &r, &b, &c, &s, &w);
                let at = format!("{engine}, n = {n}, m = {m}, 1 in {density}");
                for (name, want) in &expected {
                    assert_eq!(value(&out, name), ones(want), "{at}: {name}");
                }
                for (got, want) in value(&out, "N").iter().zip(&numbers) {
                    assert!(
                        (got - want).abs() < 1e-9,
                        "{at}: N, a number on one side keeps the product of numbers"
                    );
                }
            }
        }
    }
}

/// The examples of Language.md 8.19, with their expected values written by hand.
#[test]
fn the_examples_of_the_language_guide() {
    // V = {1, 2, 3, 4}, edges 1 → 2, 2 → 3, 4 → 4
    let n = 4;
    let mut r = vec![false; 16];
    for (i, j) in [(0, 1), (1, 2), (3, 3)] {
        r[i * n + j] = true;
    }
    let pairs = |e: &[(usize, usize)]| {
        let mut m = vec![false; 16];
        for (i, j) in e {
            m[i * n + j] = true;
        }
        ones(&m)
    };
    // products P = {plc, contactor, supply} × hooks {safety, ethernet, power} and hooks × rules {r1, r2, r3, r4}
    // padded into the square 4 × 4 of the text (a fourth product and a fourth hook without pairs)
    let mut b = vec![false; 16];
    for (p, h) in [(0, 0), (0, 1), (1, 0), (1, 2), (2, 2)] {
        b[p * 4 + h] = true;
    }
    let mut c = vec![false; 16];
    for (h, k) in [(0, 0), (0, 1), (1, 1), (1, 2), (2, 3)] {
        c[h * 4 + k] = true;
    }
    for engine in ENGINES {
        let out = run(engine, n, 4, &r, &b, &c, &[false; 4], &[0.0; 16]);
        assert_eq!(value(&out, "R2"), pairs(&[(0, 2), (3, 3)]), "{engine}: R²");
        assert_eq!(
            value(&out, "P"),
            pairs(&[(0, 1), (0, 2), (1, 2), (3, 3)]),
            "{engine}: R⁺"
        );
        assert_eq!(
            value(&out, "Q"),
            pairs(&[(0, 1), (0, 2), (1, 2), (3, 3), (0, 0), (1, 1), (2, 2)]),
            "{engine}: R*"
        );
        assert_eq!(
            value(&out, "D"),
            pairs(&[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 3), (2, 3)]),
            "{engine}: B · C, the candidate rules of each product"
        );
    }
}
