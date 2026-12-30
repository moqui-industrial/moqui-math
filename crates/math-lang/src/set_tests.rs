//! Language.md 8.18 (block B): finite sets, predicates and quantifiers. B1: the empty set is declared, not missing.

use crate::vocab::seed::SeedVocabulary;
use crate::{Options, translate};
use std::path::PathBuf;

fn vocab() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
}

/// The records of a text that translates, as (entity, attributes).
fn records(src: &str) -> Vec<(String, Vec<(String, String)>)> {
    let t = translate(src, "sets.math", &vocab(), &Options::default()).unwrap_or_else(|d| panic!("{d:?}"));
    t.records.iter().map(|r| (r.entity.clone(), r.attrs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect())).collect()
}

fn get<'a>(attrs: &'a [(String, String)], k: &str) -> Option<&'a str> {
    attrs.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
}

/// The groups of the set type `ty`, with their number of members.
fn groups(rs: &[(String, Vec<(String, String)>)], ty: &str) -> Vec<(String, usize)> {
    rs.iter()
        .filter(|(e, a)| e == "moqui.basic.Enumeration" && get(a, "enumTypeId") == Some("EnumGroup") && get(a, "relatedEnumTypeId") == Some(ty))
        .map(|(_, a)| {
            let g = get(a, "enumId").unwrap().to_string();
            let n = rs.iter().filter(|(e, m)| e == "moqui.basic.EnumGroupMember" && get(m, "enumGroupEnumId") == Some(&g)).count();
            (g, n)
        })
        .collect()
}

fn members(rs: &[(String, Vec<(String, String)>)], ty: &str) -> usize {
    rs.iter().filter(|(e, a)| e == "moqui.basic.Enumeration" && get(a, "enumTypeId") == Some(ty)).count()
}

const TY: &str = "Sets_J";

fn text(set: &str, model: &str) -> String {
    format!("definition Sets : LinearAlgebra\n  {set}\n  let v ∈ ℝ^J\n  s ≔ Σ_{{j∈J}} v_j\n\nmodel m ≔ Sets solved by Direct\n{model}")
}

/// B0.1: `∅` and `{}` are a set declared with no members (its group, no member), `let J be a set` has no group, and
/// `where J = ∅` gives the model's group with no members; the vector of the model's set has dimension 0.
#[test]
fn the_empty_set_is_a_group_without_members_and_a_free_set_has_no_group() {
    for set in ["let J = ∅", "let J = {}"] {
        let rs = records(&text(set, ""));
        assert_eq!(members(&rs, TY), 0, "{set}: no member stands for ∅");
        let definition: Vec<_> = groups(&rs, TY).into_iter().filter(|(g, _)| !g.starts_with("m_")).collect();
        assert_eq!(definition.len(), 1, "{set}: one group in the definition, {definition:?}");
        assert_eq!(definition[0].1, 0, "{set}: the group has no member");
    }
    let free = records(&text("let J be a set", "  where J = (a, b)\n"));
    assert!(groups(&free, TY).iter().all(|(g, _)| g.starts_with("m_")), "a free set has no group of its own");
    let bound = records(&text("let J be a set", "  where J = ∅\n"));
    let model: Vec<_> = groups(&bound, TY);
    assert_eq!(model.len(), 1, "the model's group: {model:?}");
    assert_eq!(model[0].1, 0, "where J = ∅ gives no member");
    let vector = bound.iter().find(|(e, a)| e == "moqui.math.Vector" && get(a, "vectorId") == Some(model[0].0.as_str())).unwrap();
    assert_eq!(get(&vector.1, "dimension"), Some("0"));
}

/// `{0}` and `{∅}`-like sets have one member: one is not none.
#[test]
fn a_set_of_one_member_is_not_empty() {
    let rs = records(&text("let J = {0}", ""));
    assert_eq!(members(&rs, TY), 1);
    assert!(groups(&rs, TY).iter().all(|(g, _)| g.starts_with("m_")), "no 'declared empty' group for {{0}}");
}

fn laws(lines: &str) -> String {
    format!(
        "definition Laws : LinearAlgebra\n  let A = {{1, 2, 3, 4}}\n  let B = {{3, 4, 5}}\n  let N = {{a, b}}\n  let F be a set\n  \
         let v ∈ ℝ^A\n  let w ∈ ℝ\n{lines}\nmodel m ≔ Laws solved by Direct\n  where F = (p, q)\n"
    )
}

/// The codes and messages of a text that must not translate.
fn refused(lines: &str) -> Vec<(&'static str, String)> {
    match translate(&laws(lines), "laws.math", &vocab(), &Options::default()) {
        Ok(_) => panic!("{lines} translates"),
        Err(d) => d.into_iter().map(|d| (d.code, d.message)).collect(),
    }
}

/// B1: what a quantifier is not computed over is said, with its code (Language.md 6, M048 and M018).
#[test]
fn a_quantifier_outside_a_finite_set_of_numbers_is_refused_with_its_reason() {
    for (law, code, says) in [
        ("  p ≔ ∀ x ∈ ℝ: x * x ≥ 0", "M048", "not a finite set"),
        ("  p ≔ ∀ x ∈ w: x > 0", "M048", "not a finite set"),
        ("  p ≔ ∀ xy ∈ A: xy > 0", "M048", "one letter"),
        ("  p ≔ ∃! x ∈ A: ∃! y ∈ A: x < y", "M048", "several variables"),
        ("  p ≔ ∃ x ∈ A: w > 0", "M048", "does not depend"),
        ("  p ≔ ∀ x ∈ F: x > 0", "M048", "numbers fixed in the text"),
        ("  p ≔ ∃ x ∈ A: x ∈ N", "M048", "never matched by their names"),
        ("  p ≔ ∀ x ∈ A: ∃ x ∈ A: x = x", "M018", "bound twice"),
        ("  p ≔ ∀ w ∈ A: w > 0", "M018", "bound twice"),
    ] {
        let got = refused(law);
        assert!(got.iter().any(|(c, m)| *c == code && m.contains(says)), "{law}: expected {code} '{says}', got {got:?}");
    }
}

/// B0.4: a bound letter is a name only inside its quantifier, so ∀ x ∈ A: P(x) and ∀ y ∈ A: P(y) are the same records.
#[test]
fn renaming_a_bound_variable_gives_the_same_records() {
    let x = records(&laws("  p ≔ ∀ x ∈ A: ∃ y ∈ B: x + y > 5\n  q ≔ Σ_{x ∈ A} 𝟙(x ∈ B)"));
    let y = records(&laws("  p ≔ ∀ y ∈ A: ∃ z ∈ B: y + z > 5\n  q ≔ Σ_{t ∈ A} 𝟙(t ∈ B)"));
    let plain = |rs: Vec<(String, Vec<(String, String)>)>| -> Vec<(String, Vec<(String, String)>)> {
        // the description of a Transformation repeats the text as written; the rest must be equal
        rs.into_iter().map(|(e, a)| (e, a.into_iter().filter(|(k, _)| k != "description").collect())).collect()
    };
    assert_eq!(plain(x), plain(y));
}
