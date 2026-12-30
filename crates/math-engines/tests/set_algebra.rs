//! B2 (Language.md 8.18): sets made with ∪ ∩ ∖ and comprehensions, their counts and relations, and the domain of a
//! quantifier restricted at the run to the members of a subset that depends on data. Expected by hand:
//! - A = {1, 2, 3, 4}, B = {3, 4, 5}: |A ∩ B| = 2, |A ∪ B| = 5, |A ∖ B| = 2, |∅| = 0, |{x ∈ A | x mod 2 = 0}| = 2;
//!   A ∩ B ⊆ A, ¬(A ⊆ B), A ∩ B ⊂ B, A ∩ B = B ∩ A, A ∪ ∅ = A, A ∩ ∅ = ∅, ∅ ⊆ A, ¬(A ⊂ A), A ≠ B;
//! - A = {1, …, 6}: P ≔ {x ∈ A | x mod 2 = 0} = (0, 1, 0, 1, 0, 1), Q ≔ {x ∈ A | x > 3} = (0, 0, 0, 1, 1, 1),
//!   R ≔ P ∩ Q = (0, 0, 0, 1, 0, 1), |R| = 2, ∀ x ∈ R: x > 0;
//! - v = (−2, 0, 1, 2, 4, −1), S ≔ {x ∈ A | v_x > 0} = {3, 4, 5}: Σ_{x∈S} 1/v_x = 1 + 1/2 + 1/4 = 1.75, never 1/0;
//!   v = (−1, 0, −3, −4, 0, −5): S = ∅, Σ = 0, ∀ true, ∃ false, |S| = 0.
//! - B230: every pair of the 32 subsets of a five-member set against `BTreeSet`, and every triple on the reference.
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use std::collections::BTreeSet;
use std::path::Path;

const ENGINES: [&str; 3] = ["MmsmReference", "MmsmFaer", "MmsmCandle"];

fn request() -> &'static PlanRequest {
    static REQUEST: std::sync::OnceLock<PlanRequest> = std::sync::OnceLock::new();
    REQUEST.get_or_init(|| {
        let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
        PlanRequest { defaults: seed.parameter_defaults(), choices: seed.parameter_choices(), ..Default::default() }
    })
}

fn inputs(tensors: &[(&str, Vec<f64>)]) -> Inputs {
    let mut inputs = Inputs::default();
    for (name, v) in tensors {
        inputs.tensors.insert((*name).into(), TensorData::new(vec![v.len()], v.clone()).unwrap());
    }
    inputs
}

/// The plan of `ir` on `engine`, compiled once and run on each of the inputs.
fn runs(engine: &str, ir: &MathIr, each: &[Vec<(&str, Vec<f64>)>]) -> Vec<Result<Outputs, MathError>> {
    let mut plan = match ProviderRegistry::with_builtin_pure_rust().get(engine).unwrap_or_else(|| panic!("engine {engine}")).compile(ir, request()) {
        Ok(p) => p,
        Err(e) => return each.iter().map(|_| Err(e.clone())).collect(),
    };
    each.iter().map(|t| plan.execute(&inputs(t), &RunBudget::new(60, 1 << 30))).collect()
}

fn run(engine: &str, ir: &MathIr, tensors: &[(&str, Vec<f64>)]) -> Result<Outputs, MathError> {
    runs(engine, ir, &[tensors.to_vec()]).remove(0)
}

fn value(out: &Outputs, name: &str) -> Vec<f64> {
    out.tensors.get(name).unwrap_or_else(|| panic!("no {name}")).data.clone()
}

const FIXED: &[(&str, &str, f64)] = &[
    ("nCap", "|A ∩ B|", 2.0),
    ("nCup", "|A ∪ B|", 5.0),
    ("diff", "|A ∖ B|", 2.0),
    ("nEmpty", "|E|", 0.0),
    ("evens", "|{x ∈ A | x mod 2 = 0}|", 2.0),
    ("interIn", "𝟙(A ∩ B ⊆ A)", 1.0),
    ("notIn", "𝟙(A ⊆ B)", 0.0),
    ("proper", "𝟙(A ∩ B ⊂ B)", 1.0),
    ("commute", "𝟙(A ∩ B = B ∩ A)", 1.0),
    ("unionEmpty", "𝟙(A ∪ E = A)", 1.0),
    ("interEmpty", "𝟙(A ∩ E = E)", 1.0),
    ("emptyIn", "𝟙(E ⊆ A)", 1.0),
    ("notProper", "𝟙(A ⊂ A)", 0.0),
    ("differ", "𝟙(A ≠ B)", 1.0),
    ("sumInter", "Σ_{x ∈ A ∩ B} x", 7.0),
    ("allDiff", "𝟙(∀ x ∈ A ∖ B: x < 3)", 1.0),
    ("someEven", "𝟙(∃ x ∈ {y ∈ A | y mod 2 = 0}: x > 3)", 1.0),
    ("domain", "Σ_{x ∈ {y ∈ F | y ≠ 0}} 1 / x", 1.5),
    ("order", "𝟙({3, 1, 2} = {1, 2, 3})", 1.0),
    ("orderLet", "A = {4, 3, 2, 1}", 1.0),
];

fn fixed_text(laws: &[(&str, &str, f64)]) -> String {
    let lines: String = laws.iter().map(|(n, law, _)| format!("  {n} ≔ {law}\n")).collect();
    format!(
        "definition Fixed : LinearAlgebra\n  let A = {{1, 2, 3, 4}}\n  let B = {{3, 4, 5}}\n  let E = ∅\n  let F = {{0, 1, 2}}\n{lines}\nmodel fixed ≔ Fixed solved by Direct\n"
    )
}

#[test]
fn sets_the_text_fixes_give_the_values_of_the_paper_on_every_engine() {
    for law in FIXED {
        let ir = ir_of(&fixed_text(std::slice::from_ref(law)));
        for engine in ENGINES {
            let out = run(engine, &ir, &[]).unwrap_or_else(|e| panic!("{engine}: {}: {}", law.1, e.message));
            assert_eq!(value(&out, law.0), vec![law.2], "{engine}: {}", law.1);
        }
    }
    let ir = ir_of(&fixed_text(FIXED));
    for engine in ENGINES {
        let out = run(engine, &ir, &[]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        for (name, law, expected) in FIXED {
            assert_eq!(value(&out, name), vec![*expected], "{engine}: {law}, all together");
        }
    }
}

const COMPUTED: &str = "definition Computed : LinearAlgebra
  let A = {1, 2, 3, 4, 5, 6}
  let v ∈ ℝ^A
  P ≔ {x ∈ A | x mod 2 = 0}
  Q ≔ {x ∈ A | x > 3}
  R ≔ P ∩ Q
  n ≔ |R|
  valid ≔ ∀ x ∈ R: x > 0
  S ≔ {x ∈ A | v_x > 0}
  y ≔ Σ_{x ∈ S} 1 / v_x
  all ≔ ∀ x ∈ S: 1 / v_x > 0
  some ≔ ∃ x ∈ S: log(v_x) = 0
  one ≔ ∃! x ∈ S: v_x = 4
  count ≔ |S|
  T ≔ {x ∈ S | log(v_x) > 0}
  big ≔ |T|
  inside ≔ T ⊆ S

model computed ≔ Computed solved by Direct
";

#[test]
fn a_subset_computed_by_the_run_restricts_the_domain_on_every_engine() {
    let ir = ir_of(COMPUTED);
    for engine in ENGINES {
        let out = run(engine, &ir, &[("v", vec![-2.0, 0.0, 1.0, 2.0, 4.0, -1.0])]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert_eq!(value(&out, "P"), vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0], "{engine}: P");
        assert_eq!(value(&out, "Q"), vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], "{engine}: Q");
        assert_eq!(value(&out, "R"), vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0], "{engine}: R");
        assert_eq!(value(&out, "n"), vec![2.0], "{engine}: |R|");
        assert_eq!(value(&out, "valid"), vec![1.0], "{engine}: ∀ x ∈ R");
        assert_eq!(value(&out, "S"), vec![0.0, 0.0, 1.0, 1.0, 1.0, 0.0], "{engine}: S");
        assert_eq!(value(&out, "y"), vec![1.75], "{engine}: Σ 1/v over S");
        assert_eq!(value(&out, "all"), vec![1.0], "{engine}: ∀ over S");
        assert_eq!(value(&out, "some"), vec![1.0], "{engine}: ∃ over S");
        assert_eq!(value(&out, "one"), vec![1.0], "{engine}: ∃! over S");
        assert_eq!(value(&out, "count"), vec![3.0], "{engine}: |S|");
        // log v > 0 on S = {1, 2, 4} (values): 2 and 4; log of the non-members −2, 0, −1 is never taken
        assert_eq!(value(&out, "T"), vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0], "{engine}: T");
        assert_eq!(value(&out, "big"), vec![2.0], "{engine}: |T|");
        assert_eq!(value(&out, "inside"), vec![1.0], "{engine}: T ⊆ S");
        // the same model, another run: the subset is empty
        let out = run(engine, &ir, &[("v", vec![-1.0, 0.0, -3.0, -4.0, 0.0, -5.0])]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert_eq!(value(&out, "y"), vec![0.0], "{engine}: Σ over ∅");
        assert_eq!(value(&out, "all"), vec![1.0], "{engine}: ∀ over ∅");
        assert_eq!(value(&out, "some"), vec![0.0], "{engine}: ∃ over ∅");
        assert_eq!(value(&out, "one"), vec![0.0], "{engine}: ∃! over ∅");
        assert_eq!(value(&out, "count"), vec![0.0], "{engine}: |∅|");
        assert_eq!(value(&out, "big"), vec![0.0], "{engine}: |T| of ∅");
    }
}

/// The subset of {1, …, 5} with these bits.
fn subset(bits: u32) -> BTreeSet<u32> {
    (0..5).filter(|i| bits >> i & 1 == 1).map(|i| i + 1).collect()
}

fn mask(s: &BTreeSet<u32>) -> Vec<f64> {
    (1..=5).map(|m| if s.contains(&m) { 1.0 } else { 0.0 }).collect()
}

const PAIRS: &str = "definition Pairs : LinearAlgebra
  let U = {1, 2, 3, 4, 5}
  let a ∈ ℝ^U
  let b ∈ ℝ^U
  X ≔ {u ∈ U | a_u > 0}
  Y ≔ {u ∈ U | b_u > 0}
  cup ≔ X ∪ Y
  cap ≔ X ∩ Y
  diff ≔ X ∖ Y
  sym ≔ (X ∖ Y) ∪ (Y ∖ X)
  complement ≔ U ∖ X
  nX ≔ |X|
  nUnion ≔ |X ∪ Y|
  sub ≔ X ⊆ Y
  proper ≔ X ⊂ Y
  same ≔ X = Y
  differ ≔ X ≠ Y
  disjoint ≔ |X ∩ Y| = 0
  sumX ≔ Σ_{u ∈ X} u

model pairs ≔ Pairs solved by Direct
";

#[test]
fn every_pair_of_subsets_of_five_members_matches_btreeset_on_every_engine() {
    let ir = ir_of(PAIRS);
    let u: BTreeSet<u32> = (1..=5).collect();
    let b = |v: bool| vec![if v { 1.0 } else { 0.0 }];
    let cases: Vec<(u32, u32)> = (0..32).flat_map(|i| (0..32).map(move |j| (i, j))).collect();
    let each: Vec<Vec<(&str, Vec<f64>)>> = cases.iter().map(|(i, j)| vec![("a", mask(&subset(*i))), ("b", mask(&subset(*j)))]).collect();
    for engine in ENGINES {
        for ((i, j), out) in cases.iter().zip(runs(engine, &ir, &each)) {
            {
                let (x, y) = (subset(*i), subset(*j));
                let out = out.unwrap_or_else(|e| panic!("{engine}: {}", e.message));
                let at = format!("{engine}: X = {x:?}, Y = {y:?}");
                assert_eq!(value(&out, "cup"), mask(&x.union(&y).copied().collect()), "{at}: ∪");
                assert_eq!(value(&out, "cap"), mask(&x.intersection(&y).copied().collect()), "{at}: ∩");
                assert_eq!(value(&out, "diff"), mask(&x.difference(&y).copied().collect()), "{at}: ∖");
                assert_eq!(value(&out, "sym"), mask(&x.symmetric_difference(&y).copied().collect()), "{at}: △");
                assert_eq!(value(&out, "complement"), mask(&u.difference(&x).copied().collect()), "{at}: complement");
                assert_eq!(value(&out, "nX"), vec![x.len() as f64], "{at}: |X|");
                assert_eq!(value(&out, "nUnion"), vec![x.union(&y).count() as f64], "{at}: |X ∪ Y|");
                assert_eq!(value(&out, "sub"), b(x.is_subset(&y)), "{at}: ⊆");
                assert_eq!(value(&out, "proper"), b(x.is_subset(&y) && x != y), "{at}: ⊂");
                assert_eq!(value(&out, "same"), b(x == y), "{at}: =");
                assert_eq!(value(&out, "differ"), b(x != y), "{at}: ≠");
                assert_eq!(value(&out, "disjoint"), b(x.is_disjoint(&y)), "{at}: disjoint");
                assert_eq!(value(&out, "sumX"), vec![f64::from(x.iter().sum::<u32>())], "{at}: Σ over X");
            }
        }
    }
}

const TRIPLES: &str = "definition Triples : LinearAlgebra
  let U = {1, 2, 3, 4, 5}
  let a ∈ ℝ^U
  let b ∈ ℝ^U
  let c ∈ ℝ^U
  X ≔ {u ∈ U | a_u > 0}
  Y ≔ {u ∈ U | b_u > 0}
  Z ≔ {u ∈ U | c_u > 0}
  unionAssociative ≔ (X ∪ Y) ∪ Z = X ∪ (Y ∪ Z)
  interAssociative ≔ (X ∩ Y) ∩ Z = X ∩ (Y ∩ Z)
  distributeInter ≔ X ∩ (Y ∪ Z) = (X ∩ Y) ∪ (X ∩ Z)
  distributeUnion ≔ X ∪ (Y ∩ Z) = (X ∪ Y) ∩ (X ∪ Z)
  deMorganUnion ≔ U ∖ (X ∪ Y) = (U ∖ X) ∩ (U ∖ Y)
  deMorganInter ≔ U ∖ (X ∩ Y) = (U ∖ X) ∪ (U ∖ Y)
  absorb ≔ X ∪ (X ∩ Y) = X
  identity ≔ X ∪ ∅ = X
  W ≔ (X ∩ Y) ∖ Z

model triples ≔ Triples solved by Direct
";

#[test]
fn every_triple_of_subsets_of_five_members_keeps_the_laws_on_the_reference() {
    let ir = ir_of(TRIPLES);
    let cases: Vec<(u32, u32, u32)> = (0..32).flat_map(|i| (0..32).flat_map(move |j| (0..32).map(move |k| (i, j, k)))).collect();
    let each: Vec<Vec<(&str, Vec<f64>)>> = cases.iter().map(|(i, j, k)| vec![("a", mask(&subset(*i))), ("b", mask(&subset(*j))), ("c", mask(&subset(*k)))]).collect();
    for ((i, j, k), out) in cases.iter().zip(runs("MmsmReference", &ir, &each)) {
        {
            {
                let (x, y, z) = (subset(*i), subset(*j), subset(*k));
                let out = out.unwrap_or_else(|e| panic!("{}", e.message));
                let at = format!("X = {x:?}, Y = {y:?}, Z = {z:?}");
                for law in ["unionAssociative", "interAssociative", "distributeInter", "distributeUnion", "deMorganUnion", "deMorganInter", "absorb", "identity"] {
                    assert_eq!(value(&out, law), vec![1.0], "{at}: {law}");
                }
                let w: BTreeSet<u32> = x.intersection(&y).copied().collect::<BTreeSet<u32>>().difference(&z).copied().collect();
                assert_eq!(value(&out, "W"), mask(&w), "{at}: (X ∩ Y) ∖ Z");
            }
        }
    }
}

const CORRECTIONS: &[(&str, &str, f64)] = &[
    // B2.0.1: χ of A over BC and χ of AB over C once shared the name χABC
    ("p", "𝟙(∃ x ∈ BC: x ∈ A)", 1.0),
    ("q", "𝟙(∃ x ∈ C: x ∈ AB)", 0.0),
    ("written", "χAB + ιA", 8.0),
    // B2.0.3: a letter of any alphabet; ∃! nested is computed
    ("theta", "𝟙(∀ θ ∈ Θ: θ > 0)", 1.0),
    ("lambda", "𝟙(∃ λ ∈ Λ: λ = 1)", 1.0),
    ("nested", "𝟙(∃! x ∈ A: ∃! y ∈ A: y = x ∧ x = 1)", 1.0),
    // B2.0.4: a body without the variable
    ("constSome", "𝟙(∃ x ∈ A: 2 > 1)", 1.0),
    ("constAllEmpty", "𝟙(∀ x ∈ E: 1 > 2)", 1.0),
    ("constSomeEmpty", "𝟙(∃ x ∈ E: 2 > 1)", 0.0),
    ("constOne", "𝟙(∃! x ∈ O: 2 > 1)", 1.0),
    ("constOneOfTwo", "𝟙(∃! x ∈ A: 2 > 1)", 0.0),
];

#[test]
fn the_corrections_of_b1_give_the_values_of_the_paper_on_every_engine() {
    let lines: String = CORRECTIONS.iter().map(|(n, law, _)| format!("  {n} ≔ {law}\n")).collect();
    let text = format!(
        "definition Corrections : LinearAlgebra\n  let A = {{1, 2}}\n  let BC = {{2, 3}}\n  let AB = {{7, 8}}\n  let C = {{3, 4}}\n  \
         let Θ = {{1, 2}}\n  let Λ = {{1, 5}}\n  let E = ∅\n  let O = {{5}}\n  let χAB = 5\n  let ιA = 3\n{lines}\nmodel corrections ≔ Corrections solved by Direct\n"
    );
    let ir = ir_of(&text);
    for engine in ENGINES {
        let out = run(engine, &ir, &[]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        for (name, law, expected) in CORRECTIONS {
            assert_eq!(value(&out, name), vec![*expected], "{engine}: {law}");
        }
    }
}

const FREE: &str = "definition Free : LinearAlgebra
  let J be a set
  let v ∈ ℝ^J
  S ≔ {x ∈ J | v_x > 0}
  T ≔ {x ∈ S | v_x < 3}
  R ≔ S ∩ T
  n ≔ |R|
  m ≔ n + |S|
  y ≔ Σ_{x ∈ T} log(v_x)
  all ≔ ∀ x ∈ T: v_x > 0
  some ≔ ∃ x ∈ T: v_x = 2
  one ≔ ∃! x ∈ S: v_x > 2

model free ≔ Free solved by Direct
";

/// B216, B218, B232–B239: a set whose members come with the run, its subsets computed by the run, the same model run
/// twice with other members and another size.
#[test]
fn subsets_of_a_set_given_at_the_run_follow_its_members_on_every_engine() {
    let ir = ir_of(FREE);
    let with = |members: &[&str], v: Vec<f64>| {
        let mut i = inputs(&[("v", v)]);
        i.sets.insert("J".into(), members.iter().map(|m| m.to_string()).collect());
        i
    };
    for engine in ENGINES {
        let go = |i: Inputs| {
            let mut plan = ProviderRegistry::with_builtin_pure_rust().get(engine).unwrap().compile(&ir, request()).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
            plan.execute(&i, &RunBudget::new(60, 1 << 30)).unwrap_or_else(|e| panic!("{engine}: {}", e.message))
        };
        // J = {a, …, e}, v = (−1, 2, 5, 1, 0): S = {b, c, d}, T = {b, d}
        let out = go(with(&["a", "b", "c", "d", "e"], vec![-1.0, 2.0, 5.0, 1.0, 0.0]));
        assert_eq!(value(&out, "S"), vec![0.0, 1.0, 1.0, 1.0, 0.0], "{engine}: S");
        assert_eq!(value(&out, "T"), vec![0.0, 1.0, 0.0, 1.0, 0.0], "{engine}: T ⊆ S");
        assert_eq!(value(&out, "n"), vec![2.0], "{engine}: |S ∩ T|");
        assert_eq!(value(&out, "m"), vec![5.0], "{engine}: |S ∩ T| + |S|");
        let y = value(&out, "y")[0];
        assert!((y - 2f64.ln()).abs() < 1e-12, "{engine}: Σ log v over T = log 2, got {y}");
        assert_eq!(value(&out, "all"), vec![1.0], "{engine}: ∀ over T");
        assert_eq!(value(&out, "some"), vec![1.0], "{engine}: ∃ over T");
        assert_eq!(value(&out, "one"), vec![1.0], "{engine}: ∃! over S");
        // another run, two members, none positive: every subset is empty, no log of a non-member
        let out = go(with(&["p", "q"], vec![-1.0, -2.0]));
        assert_eq!(value(&out, "S"), vec![0.0, 0.0], "{engine}: S empty");
        assert_eq!(value(&out, "n"), vec![0.0], "{engine}: |∅|");
        assert_eq!(value(&out, "m"), vec![0.0], "{engine}: 0 + 0");
        assert_eq!(value(&out, "y"), vec![0.0], "{engine}: Σ over ∅");
        assert_eq!(value(&out, "all"), vec![1.0], "{engine}: ∀ over ∅");
        assert_eq!(value(&out, "some"), vec![0.0], "{engine}: ∃ over ∅");
        assert_eq!(value(&out, "one"), vec![0.0], "{engine}: ∃! over ∅");
    }
}

/// B229: sets of 31 to 65 members, at the edges of a 32- and a 64-bit word.
#[test]
fn sets_at_the_edges_of_a_word_count_right_on_every_engine() {
    for size in [31usize, 32, 33, 63, 64, 65] {
        let members: Vec<String> = (1..=size).map(|i| i.to_string()).collect();
        let src = format!(
            "definition Edge : LinearAlgebra\n  let U = {{{}}}\n  E ≔ {{x ∈ U | x mod 2 = 0}}\n  n ≔ |E|\n  c ≔ |U ∖ E|\n  last ≔ 𝟙({size} ∈ E)\n  all ≔ ∀ x ∈ U: x ≤ {size}\n\nmodel edge ≔ Edge solved by Direct\n",
            members.join(", ")
        );
        let ir = ir_of(&src);
        for engine in ENGINES {
            let out = run(engine, &ir, &[]).unwrap_or_else(|e| panic!("{engine} {size}: {}", e.message));
            assert_eq!(value(&out, "n"), vec![(size / 2) as f64], "{engine} {size}: evens");
            assert_eq!(value(&out, "c"), vec![(size - size / 2) as f64], "{engine} {size}: odds");
            assert_eq!(value(&out, "last"), vec![if size % 2 == 0 { 1.0 } else { 0.0 }], "{engine} {size}: the last member");
            assert_eq!(value(&out, "all"), vec![1.0], "{engine} {size}: ∀");
        }
    }
}
