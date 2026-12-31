//! Components from the database (Language.md 11.11): a definition that uses components the text does not have
//! takes them from their records, and comes out as the same text with the components written in it.

use crate::vocab::seed::SeedVocabulary;
use crate::{Options, StoredDefinition, translate};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

fn component_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixtures() -> PathBuf {
    component_dir().join("crates/math-engines/tests/fixtures/transformers")
}

fn vocab() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&component_dir()).unwrap()
}

type Rec = (String, BTreeMap<String, String>);

fn records(src: &str, file: &str, opts: &Options, vocab: &SeedVocabulary) -> Vec<Rec> {
    let t = translate(src, file, vocab, opts).unwrap_or_else(|d| panic!("{file}: {d:?}"));
    t.records.into_iter().map(|r| (r.entity, r.attrs.into_iter().collect())).collect()
}

/// The definition `def` of a text as the server reads it from the database after `persist=true`: the closure of
/// its `MathModelDef` over the records the text wrote.
fn stored(src: &str, file: &str, def: &str, opts: &Options, vocab: &SeedVocabulary) -> StoredDefinition {
    let t = translate(src, file, vocab, opts).unwrap_or_else(|d| panic!("{file}: {d:?}"));
    let ir = math_ir::MathIr::from_seed_xml(&t.xml).unwrap();
    let closure = math_ir::closure::definition_closure(def, &ir).unwrap().expect("the definition");
    StoredDefinition {
        def: def.to_string(),
        records: closure.entities.into_iter().flat_map(|(e, m)| m.into_values().map(move |a| (e.clone(), a))).collect(),
    }
}

/// A block translated alone, as the database holds it after `persist=true`.
fn stored_block(name: &str, vocab: &SeedVocabulary) -> StoredDefinition {
    let src = std::fs::read_to_string(fixtures().join(format!("blocks/{name}.math"))).unwrap();
    stored(&src, &format!("{name}.math"), name, &Options::default(), vocab)
}

const BLOCKS: [&str; 4] = ["Tokens", "Norm", "Heads", "Feed"];

/// The compact text of a model, and the same text without its blocks: only the `uses` and the bindings.
fn texts(model: &str) -> (String, String) {
    let uses_only = std::fs::read_to_string(fixtures().join(format!("models/{model}.math"))).unwrap();
    let mut compact = String::new();
    for b in BLOCKS {
        compact += &std::fs::read_to_string(fixtures().join(format!("blocks/{b}.math"))).unwrap();
        compact.push('\n');
    }
    (compact + &uses_only, uses_only)
}

fn line(r: &Rec) -> String {
    let fields: Vec<String> = r.1.iter().map(|(k, v)| format!("{k}={v}")).collect();
    format!("{} {}", r.0, fields.join(" "))
}

/// The records as a multiset of lines.
fn multiset(recs: &[Rec]) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for r in recs {
        *m.entry(line(r)).or_insert(0) += 1;
    }
    m
}

/// `a` without the records of `b`, each as many times as `b` has it.
fn minus(a: &BTreeMap<String, usize>, b: &BTreeMap<String, usize>) -> BTreeMap<String, usize> {
    let mut out = BTreeMap::new();
    for (k, n) in a {
        let left = n.saturating_sub(b.get(k).copied().unwrap_or(0));
        if left > 0 {
            out.insert(k.clone(), left);
        }
    }
    out
}

fn differences(a: &BTreeMap<String, usize>, b: &BTreeMap<String, usize>) -> String {
    let only_a = minus(a, b);
    let only_b = minus(b, a);
    let mut s = String::new();
    for (k, n) in only_a.iter().take(400) {
        s += &format!("\n  text only ×{n}: {k}");
    }
    for (k, n) in only_b.iter().take(400) {
        s += &format!("\n  database only ×{n}: {k}");
    }
    s
}

/// The records a model has of its own: those of its translation without those of its blocks.
fn own(model: &str, vocab: &SeedVocabulary) -> BTreeMap<String, usize> {
    let (compact, _) = texts(model);
    let all = multiset(&records(&compact, &format!("{model}.math"), &Options::default(), vocab));
    let mut blocks = BTreeMap::new();
    for b in BLOCKS {
        for (k, n) in multiset(&stored_block(b, vocab).records) {
            *blocks.entry(k).or_insert(0) += n;
        }
    }
    minus(&all, &blocks)
}

#[test]
fn a_component_of_the_database_gives_the_records_of_the_text_with_it() {
    let vocab = vocab();
    let stored: Vec<StoredDefinition> = BLOCKS.iter().map(|b| stored_block(b, &vocab)).collect();
    for (model, count) in [("TinyBert", 311), ("TinyGpt", 304)] {
        let expected = own(model, &vocab);
        let (_, uses_only) = texts(model);
        let opts = Options { stored: stored.clone(), ..Default::default() };
        let got = multiset(&records(&uses_only, &format!("{model}.math"), &opts, &vocab));
        assert_eq!(got, expected, "{model}:{}", differences(&expected, &got));
        // the fixture's seed (the expanded text, without a bill) and the ten occurrences of the bill
        let bill: usize = got.iter().filter(|(k, _)| k.starts_with("moqui.math.MathModelDefComposition ")).map(|(_, n)| n).sum();
        assert_eq!((got.values().sum::<usize>() - bill, bill), (count, 10), "{model}: the records of the fixture");
    }
}

/// The ids of a stored component renamed to sequence numbers, every reference with them: the copy follows the
/// references, not the text of the ids.
fn numbered(st: &StoredDefinition, start: u64) -> (StoredDefinition, HashMap<String, String>) {
    let mut map = HashMap::new();
    let mut next = start;
    for (entity, a) in &st.records {
        let short = entity.rsplit('.').next().unwrap();
        let key = match short {
            "Enumeration" => "enumId".to_string(),
            "EnumerationType" => "enumTypeId".to_string(),
            _ => short[..1].to_ascii_lowercase() + &short[1..] + "Id",
        };
        if let Some(id) = a.get(&key)
            && id != &st.def
            && !map.contains_key(id)
        {
            map.insert(id.clone(), next.to_string());
            next += 1;
        }
    }
    let records = st
        .records
        .iter()
        .map(|(e, a)| {
            let a = a
                .iter()
                .map(|(k, v)| {
                    let refers = math_ir::closure::target_of(e, k).is_some() || k == "refPkPrimaryValue" || k.ends_with("Id");
                    let v = if refers { map.get(v).cloned().unwrap_or_else(|| v.clone()) } else { v.clone() };
                    (k.clone(), v)
                })
                .collect();
            (e.clone(), a)
        })
        .collect();
    (StoredDefinition { def: st.def.clone(), records }, map)
}

#[test]
fn a_component_with_numbered_ids_is_copied_through_its_references() {
    let vocab = vocab();
    let named: Vec<StoredDefinition> = BLOCKS.iter().map(|b| stored_block(b, &vocab)).collect();
    let mut numbered_blocks = Vec::new();
    // the declared bijection: the copy of a numbered record and the copy of the named one it was
    let mut back: Vec<(String, String)> = Vec::new();
    for (i, st) in named.iter().enumerate() {
        let (n, map) = numbered(st, 100_000 * (i as u64 + 1));
        for (old, new) in map {
            let rest = old.strip_prefix(&format!("{}_", st.def)).unwrap_or(&old).to_string();
            back.push((format!(".{new}"), format!(".{rest}")));
        }
        numbered_blocks.push(n);
    }
    // longest first, so that `.1000012` is not read as `.100001`
    back.sort_by_key(|(n, _)| std::cmp::Reverse(n.len()));
    for model in ["TinyBert", "TinyGpt"] {
        let (_, uses_only) = texts(model);
        let file = format!("{model}.math");
        let with_names = multiset(&records(&uses_only, &file, &Options { stored: named.clone(), ..Default::default() }, &vocab));
        let with_numbers = records(&uses_only, &file, &Options { stored: numbered_blocks.clone(), ..Default::default() }, &vocab);
        let mapped: Vec<Rec> = with_numbers
            .into_iter()
            .map(|(e, a)| {
                let a = a
                    .into_iter()
                    .map(|(k, mut v)| {
                        if let Some((n, r)) = back.iter().find(|(n, _)| v.ends_with(n.as_str()) && v[..v.len() - n.len()].contains('_')) {
                            v = format!("{}{r}", &v[..v.len() - n.len()]);
                        }
                        (k, v)
                    })
                    .collect();
                (e, a)
            })
            .collect();
        let mapped = multiset(&mapped);
        assert_eq!(mapped, with_names, "{model}:{}", differences(&with_names, &mapped));
    }
}

#[test]
fn the_text_names_the_components_it_does_not_have() {
    let (_, uses_only) = texts("TinyBert");
    let mut missing = crate::missing_definitions(&uses_only, "TinyBert.math");
    missing.sort();
    assert_eq!(missing, ["Feed", "Heads", "Norm", "Tokens"]);
    let (compact, _) = texts("TinyBert");
    assert!(crate::missing_definitions(&compact, "TinyBert.math").is_empty());
}

#[test]
fn a_component_neither_in_the_text_nor_in_the_database_is_refused() {
    let vocab = vocab();
    let (_, uses_only) = texts("TinyBert");
    let stored: Vec<StoredDefinition> = ["Tokens", "Heads", "Feed"].iter().map(|b| stored_block(b, &vocab)).collect();
    let err = translate(&uses_only, "TinyBert.math", &vocab, &Options { stored, ..Default::default() }).err().expect("refused");
    assert!(err.iter().any(|d| d.code == "M039" && d.message.contains("`Norm`")), "{err:?}");
}

#[test]
fn a_component_of_the_text_is_taken_before_one_of_the_database() {
    let vocab = vocab();
    let (compact, _) = texts("TinyBert");
    // a database whose Norm is another formula: the text's Norm is the one used
    let other = "definition Norm : DeepLearningModel\n  let B, T, D be sets\n  let X ∈ ℝ^{B×T×D}\n  let g, b ∈ ℝ^D\n  let e ∈ ℝ\n  Y ≔ X\n";
    let stored = vec![StoredDefinition {
        def: "Norm".into(),
        records: records(other, "Norm.math", &Options::default(), &vocab),
    }];
    let with = multiset(&records(&compact, "TinyBert.math", &Options { stored, ..Default::default() }, &vocab));
    let without = multiset(&records(&compact, "TinyBert.math", &Options::default(), &vocab));
    assert_eq!(with, without);
}

const NORM: &str = "definition Norm : DeepLearningModel\n  let B, T, D be sets\n  let X ∈ ℝ^{B×T×D}\n  let g, b ∈ ℝ^D\n  let e ∈ ℝ\n  Y ≔ LN(X; γ = g, β = b, eps = e)\n\n";
const PAIR: &str = "definition Pair : DeepLearningModel\n  let B, T, D be sets\n  let X ∈ ℝ^{B×T×D}\n  uses Norm as p, q\n  p: X = X, e = 1e-5\n  q: X = p.Y, e = 1e-5\n\n";
const TOP: &str = "definition Top : DeepLearningModel\n  let B, T, D be sets\n  let X ∈ ℝ^{B×T×D}\n  uses Pair as x\n  x: X = X\n  Z ≔ x.q.Y + X\nmodel top ≔ Top solved by Direct\n";

#[test]
fn a_component_of_the_database_that_uses_components_is_copied_with_its_copies() {
    let vocab = vocab();
    let pair = stored(&format!("{NORM}{PAIR}"), "Pair.math", "Pair", &Options::default(), &vocab);
    let norm = stored(NORM, "Norm.math", "Norm", &Options::default(), &vocab);
    // the Pair of the database holds the copies of its two Norms, not Norm's own records
    assert!(pair.records.iter().any(|(_, a)| a.get("symbol").map(String::as_str) == Some("q.Y")));
    assert!(!pair.records.iter().any(|(_, a)| a.get("mathModelDefId").map(String::as_str) == Some("Norm")));
    let all = multiset(&records(&format!("{NORM}{PAIR}{TOP}"), "Top.math", &Options::default(), &vocab));
    // Pair's own records, its bill with them, are not Top's
    let all: BTreeMap<String, usize> = all.into_iter().filter(|(k, _)| !k.contains(" mathModelDefId=Pair ")).collect();
    let expected = minus(&minus(&all, &multiset(&pair.records)), &multiset(&norm.records));
    let got = multiset(&records(TOP, "Top.math", &Options { stored: vec![pair], ..Default::default() }, &vocab));
    assert_eq!(got, expected, "{}", differences(&expected, &got));
}

#[test]
fn a_component_with_unicode_names_is_copied() {
    let vocab = vocab();
    let block = "definition Norma : DeepLearningModel\n  let B, T, D be sets\n  let X ∈ ℝ^{B×T×D}\n  let γ₁, β ∈ ℝ^D\n  let ε ∈ ℝ\n  Ŷ ≔ LN(X; γ = γ₁, β = β, eps = ε)\n\n";
    let top = "definition Top : DeepLearningModel\n  let B = 1, T = 4, D = 8\n  let X ∈ ℝ^{B×T×D}\n  uses Norma as ν\n  ν: X = X, ε = 1e-5\n  Z ≔ ν.Ŷ + X\nmodel top ≔ Top solved by Direct\n";
    let norma = stored(block, "Norma.math", "Norma", &Options::default(), &vocab);
    let all = multiset(&records(&format!("{block}{top}"), "Top.math", &Options::default(), &vocab));
    let expected = minus(&all, &multiset(&norma.records));
    let got = multiset(&records(top, "Top.math", &Options { stored: vec![norma], ..Default::default() }, &vocab));
    assert_eq!(got, expected, "{}", differences(&expected, &got));
}

#[test]
fn the_bindings_of_a_component_of_the_database_are_checked_as_a_text_s() {
    let vocab = vocab();
    let norm = stored(NORM, "Norm.math", "Norm", &Options::default(), &vocab);
    let opts = Options { stored: vec![norm], ..Default::default() };
    let head = "definition Top : DeepLearningModel\n  let B, T, D be sets\n  let X ∈ ℝ^{B×T×D}\n  uses Norm as n\n";
    for (lines, message) in [
        ("  n: Y = X\n", "is an output of `Norm`"),
        ("  n: W = X\n", "is not a name of `Norm`"),
        ("  n: X = X\n  n: X = X\n", "is bound twice"),
        ("  m: X = X\n", "is not an occurrence"),
        ("  uses Norm as n\n", "is written twice"),
    ] {
        let src = format!("{head}{lines}  Z ≔ n.Y\nmodel top ≔ Top solved by Direct\n");
        let err = translate(&src, "Top.math", &vocab, &opts).err().unwrap_or_else(|| panic!("{lines} is refused"));
        assert!(err.iter().any(|d| d.code == "M039" && d.message.contains(message)), "{lines}: {err:?}");
    }
}

/// The four blocks as stored, the block `name` in the status `status`.
fn blocks_with(name: &str, status: &str, vocab: &SeedVocabulary) -> Vec<StoredDefinition> {
    BLOCKS
        .iter()
        .map(|b| {
            let mut st = stored_block(b, vocab);
            if *b == name {
                for (e, a) in st.records.iter_mut() {
                    if e == "moqui.math.MathModelDef" && a.get("mathModelDefId").map(String::as_str) == Some(name) {
                        a.insert("releaseStatusId".into(), status.into());
                    }
                }
            }
            st
        })
        .collect()
}

#[test]
fn a_component_in_a_refused_status_is_refused_and_one_in_a_warned_status_is_taken_with_a_warning() {
    let vocab = vocab();
    let (_, uses_only) = texts("TinyBert");
    for status in ["MathModelCancelled", "MathModelRetired"] {
        let opts = Options { stored: blocks_with("Norm", status, &vocab), ..Default::default() };
        let err = translate(&uses_only, "TinyBert.math", &vocab, &opts).err().expect("refused");
        assert!(err.iter().any(|d| d.code == "M039" && d.message.contains("`Norm`") && d.message.contains(status)), "{err:?}");
    }
    let opts = Options { stored: blocks_with("Norm", "MathModelDeprecated", &vocab), ..Default::default() };
    let t = translate(&uses_only, "TinyBert.math", &vocab, &opts).expect("taken");
    assert_eq!(t.warnings.len(), 1, "{:?}", t.warnings);
    assert_eq!(t.warnings[0].code, "W039");
    assert!(t.warnings[0].message.contains("`Norm`"));
    // a component in no status, Draft or Approved: taken without a word
    for status in ["", "MathModelDraft", "MathModelApproved"] {
        let opts = Options { stored: blocks_with("Norm", status, &vocab), ..Default::default() };
        let t = translate(&uses_only, "TinyBert.math", &vocab, &opts).expect("taken");
        assert!(t.warnings.is_empty(), "{status}: {:?}", t.warnings);
    }
    // the policy is the setting's: with no refused status, Cancelled is taken
    let policy = math_lang_policy(vec![], vec![]);
    let opts = Options { stored: blocks_with("Norm", "MathModelCancelled", &vocab), component_policy: policy, ..Default::default() };
    assert!(translate(&uses_only, "TinyBert.math", &vocab, &opts).is_ok());
}

fn math_lang_policy(refused: Vec<String>, warned: Vec<String>) -> crate::compose::ComponentPolicy {
    crate::compose::ComponentPolicy { refused, warned }
}

/// Each record of a text that copies components comes after the records it names, as the database loads them.
#[test]
fn the_records_of_a_composite_come_after_the_records_they_name() {
    let vocab = vocab();
    let short = |e: &str| e.rsplit('.').next().unwrap().to_string();
    let key = |e: &str| { let s = short(e); s[..1].to_ascii_lowercase() + &s[1..] + "Id" };
    for model in ["TinyBert", "TinyGpt"] {
        let (_, uses_only) = texts(model);
        let stored: Vec<StoredDefinition> = BLOCKS.iter().map(|b| stored_block(b, &vocab)).collect();
        let recs = records(&uses_only, &format!("{model}.math"), &Options { stored, ..Default::default() }, &vocab);
        let written: std::collections::HashSet<(String, String)> =
            recs.iter().filter_map(|(e, a)| a.get(&key(e)).map(|id| (short(e), id.clone()))).collect();
        let mut seen = std::collections::HashSet::new();
        for (e, a) in &recs {
            let own = a.get(&key(e)).map(|id| (short(e), id.clone()));
            for (k, v) in a {
                let Some(kind) = math_ir::closure::target_of(e, k) else { continue };
                let target = (kind.to_string(), v.clone());
                if written.contains(&target) && Some(&target) != own.as_ref() {
                    assert!(seen.contains(&target), "{model}: {e} names {kind} {v} before it is written");
                }
            }
            seen.extend(own);
        }
    }
}

const RESIDUAL: &str = "definition Residual \"x + F(x)\" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X
  F : ℝ^X → ℝ^X
  y ≔ x + F(x)
";

const TWICE: &str = "definition Twice \"F applied to its input and to a formula\" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X
  F : ℝ^X → ℝ^X
  u ≔ F(x)
  y ≔ u + F(u)
";

const LINEAR: &str = "definition Linear \"W x\" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X, W ∈ ℝ^{X×X}
  y ≔ W x
";

/// The records of `uses_only` with `components` from the database, and those of the same text with them written in it
/// less the records the components have alone.
fn formal_records(components: &[(&str, &str)], uses_only: &str) -> (BTreeMap<String, usize>, BTreeMap<String, usize>) {
    let vocab = vocab();
    let mut compact = String::new();
    let mut alone = BTreeMap::new();
    let mut stored_defs = Vec::new();
    for (name, src) in components {
        compact += src;
        compact.push('\n');
        let st = stored(src, &format!("{name}.math"), name, &Options::default(), &vocab);
        for (k, n) in multiset(&st.records) {
            *alone.entry(k).or_insert(0) += n;
        }
        stored_defs.push(st);
    }
    compact += uses_only;
    let expected = minus(&multiset(&records(&compact, "Block.math", &Options::default(), &vocab)), &alone);
    let opts = Options { stored: stored_defs, ..Default::default() };
    (expected, multiset(&records(uses_only, "Block.math", &opts, &vocab)))
}

#[test]
fn a_formal_of_a_component_of_the_database_gives_the_records_of_the_text() {
    let block = "definition Block : DeepLearningModel\n  let X be a set\n  let a ∈ ℝ^X, M ∈ ℝ^{X×X}\n  uses Residual(Linear) as r\n  r: x = a, F.W = M\n  out ≔ r.y\n";
    let (expected, got) = formal_records(&[("Residual", RESIDUAL), ("Linear", LINEAR)], block);
    assert_eq!(got, expected, "{}", differences(&expected, &got));
    assert!(got.keys().any(|k| k.contains("occurrenceName=r.F ") && k.contains("toMathModelDefId=Linear")), "the bill has r.F");
    assert!(!got.keys().any(|k| k.contains("TtOperatorFormal") || k.contains("TotVariable") || k.contains("TotArgument")), "no formal left");
}

#[test]
fn a_formal_applied_twice_from_the_database_shares_its_weight() {
    let block = "definition Block : DeepLearningModel\n  let X be a set\n  let a ∈ ℝ^X\n  uses Twice(Linear) as r\n  r: x = a\n  out ≔ r.y\n";
    let (expected, got) = formal_records(&[("Twice", TWICE), ("Linear", LINEAR)], block);
    assert_eq!(got, expected, "{}", differences(&expected, &got));
    let w: usize = got.iter().filter(|(k, _)| k.contains("symbol=r.F.W ")).map(|(_, n)| n).sum();
    assert_eq!(w, 1, "one record for r.F.W");
    let reads: usize = got.iter().filter(|(k, _)| k.contains("operandTensorId=Block_r.F.W ")).map(|(_, n)| n).sum();
    assert_eq!(reads, 2, "read by both applications");
}

#[test]
fn a_formal_applied_to_an_expression_in_the_database_is_refused() {
    let vocab = vocab();
    let src = "definition Scaled : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X\n  F : ℝ^X → ℝ^X\n  y ≔ F(2 x)\n";
    let st = stored(src, "Scaled.math", "Scaled", &Options::default(), &vocab);
    let lin = stored(LINEAR, "Linear.math", "Linear", &Options::default(), &vocab);
    let block = "definition Block : DeepLearningModel\n  let X be a set\n  let a ∈ ℝ^X\n  uses Scaled(Linear) as r\n  r: x = a\n  out ≔ r.y\n";
    let opts = Options { stored: vec![st, lin], ..Default::default() };
    let err = translate(block, "Block.math", &vocab, &opts).expect_err("refused");
    assert!(err.iter().any(|d| d.code == "M040" && d.message.contains("expression")), "{err:?}");
}

#[test]
fn a_formal_applied_to_numbers_from_the_database_gives_the_records_of_the_text() {
    let twice = "definition Twice \"F(2) + F(3)\" : DeepLearningModel\n  F : ℝ → ℝ\n  y ≔ F(2) + F(3)\n";
    let scale = "definition Scale \"w s\" : DeepLearningModel\n  let s, w ∈ ℝ\n  v ≔ w s\n";
    let both = "definition Both : DeepLearningModel\n  uses Twice as r\n  r: F = Scale(s ↦ v)\n  out ≔ r.y\n";
    let (expected, got) = formal_records(&[("Twice", twice), ("Scale", scale)], both);
    assert_eq!(got, expected, "{}", differences(&expected, &got));
}

#[test]
fn the_operations_of_the_uses_are_definitions_the_text_may_not_have() {
    let short = "definition B : DeepLearningModel\n  let X be a set\n  let a ∈ ℝ^X\n  uses Residual(Linear) as r\n  r: x = a\n";
    let long = "definition B : DeepLearningModel\n  let X be a set\n  let a ∈ ℝ^X\n  uses Residual as r\n  r: x = a, F = Linear(x ↦ y)\n";
    for src in [short, long] {
        let mut missing = crate::missing_definitions(src, "B.math");
        missing.sort();
        assert_eq!(missing, ["Linear", "Residual"], "{src}");
    }
}

/// `Residual` with `F : ℝ^X [m] → ℝ^X [m]`, used in `Block` with the operation `op` and the text `more`.
fn with_units(op: &str, more: &str) -> String {
    format!(
        "definition Residual : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X [m]\n  F : ℝ^X [m] → ℝ^X [m]\n  y ≔ x + F(x)\n\n{more}\ndefinition Block : DeepLearningModel\n  let X be a set\n  let a ∈ ℝ^X [m]\n{op}  out ≔ r.y\n"
    )
}

#[test]
fn the_units_of_a_formal_are_those_of_its_operation() {
    let vocab = vocab();
    let linear = |x: &str, y: &str| format!("definition Linear : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X [{x}], W ∈ ℝ^{{X×X}}\n  let y ∈ ℝ^X [{y}]\n  y ≔ W x\n");
    let ok = with_units("  uses Residual(Linear) as r\n  r: x = a\n", &linear("m", "m"));
    translate(&ok, "B.math", &vocab, &Options::default()).unwrap_or_else(|d| panic!("{d:?}"));
    for (src, says) in [
        (with_units("  uses Residual(Linear) as r\n  r: x = a\n", &linear("s", "m")), "its argument `x` is in s"),
        (with_units("  uses Residual(Linear) as r\n  r: x = a\n", &linear("m", "s")), "its value `y` is in s"),
        (with_units("  uses Residual(tanh) as r\n  r: x = a\n", "").replace("F : ℝ^X [m] → ℝ^X [m]", "F : ℝ^X [m] → ℝ^X [N]"), "keeps the unit"),
        (with_units("  let z ∈ ℝ^X\n  g(z) ≔ 2 z\n  uses Residual(g) as r\n  r: x = a\n", ""), "the variable of `g` is in no unit"),
    ] {
        let err = translate(&src, "B.math", &vocab, &Options::default()).expect_err("refused");
        assert!(err.iter().any(|d| d.code == "M040" && d.message.contains(says)), "{says}: {err:?}");
    }
    // from the database: the units of the formal are read back from its links
    let residual = with_units("", "").split("\ndefinition Block").next().unwrap().to_string();
    let stored_residual = stored(&residual, "Residual.math", "Residual", &Options::default(), &vocab);
    let stored_linear = stored(&linear("s", "m"), "Linear.math", "Linear", &Options::default(), &vocab);
    let block = "definition Block : DeepLearningModel\n  let X be a set\n  let a ∈ ℝ^X [m]\n  uses Residual(Linear) as r\n  r: x = a\n  out ≔ r.y\n";
    let opts = Options { stored: vec![stored_residual.clone(), stored_linear], ..Default::default() };
    let err = translate(block, "B.math", &vocab, &opts).expect_err("refused from the database");
    assert!(err.iter().any(|d| d.code == "M040" && d.message.contains("its argument `x` is in")), "{err:?}");
    let good = stored(&linear("m", "m"), "Linear.math", "Linear", &Options::default(), &vocab);
    let opts = Options { stored: vec![stored_residual, good], ..Default::default() };
    translate(block, "B.math", &vocab, &opts).unwrap_or_else(|d| panic!("{d:?}"));
    // and the records of the text, units included
    let lm = linear("m", "m");
    let (expected, got) = formal_records(&[("Residual", residual.as_str()), ("Linear", lm.as_str())], block);
    assert_eq!(got, expected, "{}", differences(&expected, &got));
}

#[test]
fn a_component_of_the_database_keeps_the_unit_of_its_output() {
    let lin = "definition Linear : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X [m], W ∈ ℝ^{X×X}\n  let y ∈ ℝ^X [m]\n  y ≔ W x\n";
    let block = "definition Block : DeepLearningModel\n  let X be a set\n  let a ∈ ℝ^X [m]\n  uses Linear as l\n  l: x = a\n  out ≔ l.y\n";
    let (expected, got) = formal_records(&[("Linear", lin)], block);
    assert_eq!(got, expected, "{}", differences(&expected, &got));
}

/// MC09: three blocks over the ordered set `L = (1, 2, 3)`, the block read from the database: the records of the text,
/// the bill included, with the occurrences `b_1`, `b_2`, `b_3` in the order of `L` (`sequenceNum`), the same
/// at each reading.
#[test]
fn an_ordered_family_of_a_component_of_the_database_keeps_its_roles_and_order() {
    let block = "definition Block : DeepLearningModel\n  let D be a set\n  let x ∈ ℝ^D, W ∈ ℝ^{D×D}\n  y ≔ tanh(W x) + x\n";
    let stack = |bindings: &str| {
        format!("definition Stack : DeepLearningModel\n  let D be a set\n  let x₀ ∈ ℝ^D\n  let L = (1, 2, 3)\n  uses Block as b_ℓ, ℓ ∈ L\n{bindings}  out ≔ b_3.y\n")
    };
    let first = stack("  b_1: x = x₀\n  b_ℓ: x = b_{ℓ−1}.y, ℓ ∈ L ∖ {1}\n");
    let (expected, got) = formal_records(&[("Block", block)], &first);
    assert_eq!(got, expected, "{}", differences(&expected, &got));
    let bill: Vec<&String> = got.keys().filter(|k| k.starts_with("moqui.math.MathModelDefComposition ")).collect();
    assert_eq!(bill.len(), 3, "{bill:#?}");
    for (n, o) in ["b_1", "b_2", "b_3"].iter().enumerate() {
        let row = bill.iter().find(|k| k.contains(&format!("occurrenceName={o} "))).unwrap_or_else(|| panic!("no {o} in {bill:#?}"));
        assert!(row.contains(&format!("sequenceNum={} ", n + 1)) || row.ends_with(&format!("sequenceNum={}", n + 1)), "{row}");
    }
    // read again: the same records, the same roles
    let (_, again) = formal_records(&[("Block", block)], &first);
    assert_eq!(again, got, "{}", differences(&got, &again));
}


/// Language.md 11.16: three implementations of `PatternResidualBlock` in the database; the use of the pattern takes
/// the one that fits, and gives the records of the use that names it.
#[test]
fn a_design_pattern_in_a_use_takes_the_implementation_that_fits() {
    let vocab = vocab();
    let defs = [
        ("ResidualLinear", "definition ResidualLinear : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X\n  F : ℝ^X → ℝ^X\n  y ≔ x + F(x)\n"),
        ("ResidualTanh", "definition ResidualTanh : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X\n  y ≔ x + tanh(x)\n"),
        ("ResidualGated", "definition ResidualGated : DeepLearningModel\n  let X be a set\n  let x, g ∈ ℝ^X\n  y ≔ x + g ⊙ tanh(x)\n"),
        ("Linear", "definition Linear : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X, W ∈ ℝ^{X×X}\n  y ≔ W x\n"),
    ];
    let st: Vec<StoredDefinition> = defs.iter().map(|(n, s)| stored(s, &format!("{n}.math"), n, &Options::default(), &vocab)).collect();
    let implementations: Vec<StoredDefinition> = st[..3].to_vec();
    let linear = st[3].clone();
    let block = |uses: &str, binds: &str| {
        format!("definition Block : DeepLearningModel\n  let X be a set\n  let a, c ∈ ℝ^X, M ∈ ℝ^{{X×X}}\n  {uses} as r\n  r: {binds}\n  out ≔ r.y\n")
    };
    let with = |implementations: Vec<StoredDefinition>| Options {
        stored: vec![linear.clone()].into_iter().chain(st[..3].iter().cloned()).collect(),
        patterns: vec![("PatternResidualBlock".to_string(), implementations)],
        ..Default::default()
    };
    let opts = with(implementations.clone());
    let run = |src: &str, opts: &Options| translate(src, "Block.math", &vocab, opts);
    // a formal: only ResidualLinear has one
    let by_pattern = run(&block("uses PatternResidualBlock(Linear)", "x = a, F.W = M"), &opts).unwrap_or_else(|d| panic!("{d:?}"));
    let named = run(&block("uses ResidualLinear(Linear)", "x = a, F.W = M"), &opts).unwrap();
    assert_eq!(by_pattern.xml, named.xml);
    assert!(by_pattern.warnings.iter().any(|w| w.code == "W042" && w.message.contains("ResidualLinear")), "{:?}", by_pattern.warnings);
    assert!(by_pattern.xml.contains("toMathModelDefId=\"ResidualLinear\"") && !by_pattern.xml.contains("toMathModelDefId=\"PatternResidualBlock\""));
    // the name g: only ResidualGated has it
    let gated = run(&block("uses PatternResidualBlock", "x = a, g = c"), &opts).unwrap_or_else(|d| panic!("{d:?}"));
    assert_eq!(gated.xml, run(&block("uses ResidualGated", "x = a, g = c"), &opts).unwrap().xml);
    // x alone: ResidualTanh and ResidualGated both fit
    let both = run(&block("uses PatternResidualBlock", "x = a"), &opts).err().expect("refused");
    assert!(both.iter().any(|d| d.code == "M042" && d.message.contains("ResidualGated, ResidualTanh")), "{both:?}");
    // ResidualGated retired: ResidualTanh alone fits
    let mut retired = implementations.clone();
    for (e, a) in retired[2].records.iter_mut() {
        if e == "moqui.math.MathModelDef" {
            a.insert("releaseStatusId".into(), "MathModelRetired".into());
        }
    }
    let tanh = run(&block("uses PatternResidualBlock", "x = a"), &with(retired)).unwrap_or_else(|d| panic!("{d:?}"));
    assert!(tanh.warnings.iter().any(|w| w.code == "W042" && w.message.contains("ResidualTanh")), "{:?}", tanh.warnings);
    // no implementation
    let none = run(&block("uses PatternResidualBlock", "x = a"), &with(Vec::new())).err().expect("refused");
    assert!(none.iter().any(|d| d.code == "M042" && d.message.contains("no implementation")), "{none:?}");
    // two formals asked: none fits
    let two = run(&block("uses PatternResidualBlock(Linear, Linear)", "x = a"), &opts).err().expect("refused");
    assert!(two.iter().any(|d| d.code == "M042" && d.message.contains("fits this use")), "{two:?}");
}

#[test]
fn a_subset_computed_by_a_component_of_the_database_stays_a_subset() {
    let pos = "definition Pos : DeepLearningModel\n  let A be a set\n  let v ∈ ℝ^A\n  S ≔ {x ∈ A | v_x > 0}\n";
    let block = "definition Block : DeepLearningModel\n  let A be a set\n  let w ∈ ℝ^A\n  uses Pos as p\n  p: v = w\n  P ≔ p.S\n  n ≔ |P|\n  t ≔ Σ_{x ∈ P} 1/w_x\n";
    let (expected, got) = formal_records(&[("Pos", pos)], block);
    assert_eq!(got, expected, "{}", differences(&expected, &got));
    assert!(got.keys().any(|k| k.contains("moqui.math.Tensor") && k.contains("symbol=p.S ") && k.contains("purposeEnumId=TpSubset")), "p.S is a subset");
}


/// B3: a relation computed by a component of the database stays a relation in 𝔹 over its sets: its pairs are counted
/// and quantified over as in the text (Language.md 8.18).
#[test]
fn a_relation_computed_by_a_component_of_the_database_stays_a_relation() {
    let less = "definition Less : DeepLearningModel\n  let A be a set\n  let v ∈ ℝ^A\n  P ≔ {(x, y) ∈ A × A | v_x < v_y}\n";
    let block = "definition Block : DeepLearningModel\n  let A be a set\n  let w ∈ ℝ^A\n  uses Less as l\n  l: v = w\n  L ≔ l.P\n  n ≔ |L|\n  apart ≔ ∀ (x, y) ∈ L: w_x < w_y\n";
    let (expected, got) = formal_records(&[("Less", less)], block);
    assert_eq!(got, expected, "{}", differences(&expected, &got));
    assert!(
        got.keys().any(|k| k.contains("moqui.math.Tensor") && k.contains("symbol=l.P ") && k.contains("purposeEnumId=TpSubset") && k.contains("dataTypeEnumId=DtBool")),
        "l.P is a relation in 𝔹"
    );
}

#[test]
fn a_comparison_inside_a_component_of_the_database_keeps_its_sets() {
    // Above pairs its two inputs over one set; a use that binds them to arrays over two sets of three members is M004
    // from the records, as from the text (Language.md 5)
    let above = "definition Above : DeepLearningModel\n  let A be a set\n  let u, v ∈ ℝ^A\n  m ≔ (u > v) ∧ (v > 0)\n";
    let block = |binding: &str| {
        format!("definition Block : DeepLearningModel\n  let I = {{a, b, c}}\n  let J = {{x, y, z}}\n  let p ∈ ℝ^I\n  let q ∈ ℝ^J\n  let r ∈ ℝ^I\n  uses Above as k\n  k: {binding}\n  out ≔ k.m\nmodel b ≔ Block solved by Direct\n")
    };
    let vocab = vocab();
    let stored_above = || vec![stored(above, "Above.math", "Above", &Options::default(), &vocab)];
    let refused = translate(&block("u = p, v = q, A = I"), "Block.math", &vocab, &Options { stored: stored_above(), ..Default::default() })
        .err()
        .expect("refused");
    assert!(refused.iter().any(|d| d.code == "M004" && d.message.contains("`J`")), "{refused:?}");
    // A left free: the set of the first argument, then q over J is another set
    let free = translate(&block("u = p, v = q"), "Block.math", &vocab, &Options { stored: stored_above(), ..Default::default() })
        .err()
        .expect("refused");
    assert!(free.iter().any(|d| d.code == "M004" && d.message.contains("`J`")), "{free:?}");
    // both over J with A bound to I: the input u is declared over A
    let wrong = translate(&block("u = q, v = q, A = I"), "Block.math", &vocab, &Options { stored: stored_above(), ..Default::default() })
        .err()
        .expect("refused");
    assert!(wrong.iter().any(|d| d.code == "M004"), "{wrong:?}");
    translate(&block("u = p, v = r, A = I"), "Block.math", &vocab, &Options { stored: stored_above(), ..Default::default() })
        .unwrap_or_else(|d| panic!("{d:?}"));
}
