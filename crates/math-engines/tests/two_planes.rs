//! The two planes of Language.md 8.19 (BM, the example for a consumer such as mantle-compliance): what is known to
//! hold and what is known not to, composed with the classification of the occurrences of a bill of materials by
//! products of the boolean semiring, on Reference, Faer and Candle. The values of the example are written here by
//! hand; random relations are checked against the definitions computed element by element.
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const TEXT: &str = "definition TwoPlanes : LinearAlgebra
  let P, K, R be sets
  let H ∈ 𝔹^{P×K}
  let Y, N ∈ 𝔹^{K×R}
  C ≔ H · Y
  E ≔ H · N
  both ≔ C ∧ E
  open ≔ ¬C ∧ ¬E

model two_planes ≔ TwoPlanes solved by Direct
";

fn run(engine: &str, sets: [&[&str]; 3], h: &[bool], y: &[bool], n: &[bool]) -> Outputs {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let [p, k, r] = sets;
    let ones = |b: &[bool]| b.iter().map(|x| if *x { 1.0 } else { 0.0 }).collect::<Vec<_>>();
    let mut inputs = Inputs::default();
    inputs
        .tensors
        .insert("H".into(), TensorData::new(vec![p.len(), k.len()], ones(h)).unwrap());
    inputs
        .tensors
        .insert("Y".into(), TensorData::new(vec![k.len(), r.len()], ones(y)).unwrap());
    inputs
        .tensors
        .insert("N".into(), TensorData::new(vec![k.len(), r.len()], ones(n)).unwrap());
    for (name, members) in [("P", p), ("K", k), ("R", r)] {
        inputs
            .sets
            .insert(name.into(), members.iter().map(|m| m.to_string()).collect());
    }
    let mut plan = ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(TEXT), &request)
        .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
    plan.execute(&inputs, &RunBudget::new(60, 1 << 30))
        .unwrap_or_else(|e| panic!("{engine}: {}", e.message))
}

/// The pairs of a result as "row → column" over the members.
fn pairs(out: &Outputs, name: &str, rows: &[&str], cols: &[&str]) -> Vec<String> {
    let d = &out.tensors[name].data;
    (0..rows.len() * cols.len())
        .filter(|ij| d[*ij] == 1.0)
        .map(|ij| format!("{} → {}", rows[ij / cols.len()], cols[ij % cols.len()]))
        .collect()
}

fn relation(rows: &[&str], cols: &[&str], pairs: &[(&str, &str)]) -> Vec<bool> {
    let mut b = vec![false; rows.len() * cols.len()];
    for (a, c) in pairs {
        let i = rows.iter().position(|x| x == a).unwrap();
        let j = cols.iter().position(|x| x == c).unwrap();
        b[i * cols.len() + j] = true;
    }
    b
}

#[test]
fn the_example_of_the_two_planes_has_its_values_on_every_engine() {
    // two occurrences of the plc: one row each, the same values
    let p = ["plc", "contactor", "supply", "plc-2"];
    let k = ["safety", "ethernet", "power"];
    let r = ["r1", "r2", "r3", "r4"];
    let h = relation(
        &p,
        &k,
        &[
            ("plc", "safety"),
            ("plc", "ethernet"),
            ("contactor", "safety"),
            ("contactor", "power"),
            ("supply", "power"),
            ("plc-2", "safety"),
            ("plc-2", "ethernet"),
        ],
    );
    let y = relation(
        &k,
        &r,
        &[
            ("safety", "r1"),
            ("safety", "r2"),
            ("ethernet", "r2"),
            ("ethernet", "r3"),
            ("power", "r4"),
        ],
    );
    let n = relation(&k, &r, &[("power", "r1"), ("ethernet", "r4")]);
    for engine in ["MmsmReference", "MmsmFaer", "MmsmCandle"] {
        let out = run(engine, [&p, &k, &r], &h, &y, &n);
        let at = |what: &str| format!("{engine}: {what}");
        assert_eq!(
            pairs(&out, "C", &p, &r),
            [
                "plc → r1",
                "plc → r2",
                "plc → r3",
                "contactor → r1",
                "contactor → r2",
                "contactor → r4",
                "supply → r4",
                "plc-2 → r1",
                "plc-2 → r2",
                "plc-2 → r3"
            ],
            "{}",
            at("C")
        );
        assert_eq!(
            pairs(&out, "E", &p, &r),
            ["plc → r4", "contactor → r1", "supply → r1", "plc-2 → r4"],
            "{}",
            at("E")
        );
        assert_eq!(pairs(&out, "both", &p, &r), ["contactor → r1"], "{}", at("both"));
        assert_eq!(
            pairs(&out, "open", &p, &r),
            ["contactor → r3", "supply → r2", "supply → r3"],
            "{}",
            at("open")
        );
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

#[test]
fn the_two_planes_agree_with_their_definition_on_random_relations() {
    for (np, nk, nr) in [(1usize, 1usize, 1usize), (3, 64, 65), (65, 9, 139), (200, 40, 139)] {
        let names = |prefix: &str, n: usize| (0..n).map(|i| format!("{prefix}{i}")).collect::<Vec<_>>();
        let (p, k, r) = (names("p", np), names("k", nk), names("r", nr));
        let (pv, kv, rv): (Vec<&str>, Vec<&str>, Vec<&str>) = (
            p.iter().map(String::as_str).collect(),
            k.iter().map(String::as_str).collect(),
            r.iter().map(String::as_str).collect(),
        );
        let (h, y, n) = (bools(np * nk, 1, 5), bools(nk * nr, 2, 9), bools(nk * nr, 3, 13));
        let product = |a: &[bool], b: &[bool]| -> Vec<bool> {
            (0..np * nr)
                .map(|ij| (0..nk).any(|x| a[ij / nr * nk + x] && b[x * nr + ij % nr]))
                .collect()
        };
        let (c, e) = (product(&h, &y), product(&h, &n));
        let ones = |b: Vec<bool>| b.into_iter().map(|x| if x { 1.0 } else { 0.0 }).collect::<Vec<_>>();
        for engine in ["MmsmReference", "MmsmFaer", "MmsmCandle"] {
            let out = run(engine, [&pv, &kv, &rv], &h, &y, &n);
            let at = format!("{engine}, {np}×{nk}×{nr}");
            assert_eq!(out.tensors["C"].data, ones(c.clone()), "{at}: C");
            assert_eq!(out.tensors["E"].data, ones(e.clone()), "{at}: E");
            assert_eq!(
                out.tensors["both"].data,
                ones(c.iter().zip(&e).map(|(a, b)| *a && *b).collect()),
                "{at}: both"
            );
            assert_eq!(
                out.tensors["open"].data,
                ones(c.iter().zip(&e).map(|(a, b)| !*a && !*b).collect()),
                "{at}: open"
            );
        }
    }
}
