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
        ("  p ≔ ∃ x ∈ F: w > 0", "M048", "does not depend"),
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

/// The members of the set type `ty`, in order, as written.
fn member_codes(rs: &[(String, Vec<(String, String)>)], ty: &str) -> Vec<String> {
    let mut m: Vec<(i64, String)> = rs
        .iter()
        .filter(|(e, a)| e == "moqui.basic.Enumeration" && get(a, "enumTypeId") == Some(ty))
        .map(|(_, a)| (get(a, "sequenceNum").and_then(|n| n.parse().ok()).unwrap_or(0), get(a, "enumCode").unwrap_or("").to_string()))
        .collect();
    m.sort();
    m.into_iter().map(|(_, c)| c).collect()
}

/// B2: `let` of a set the text fixes is its members by value, in the order of the first operand, as if written.
#[test]
fn a_let_of_sets_the_text_fixes_is_their_members_by_value() {
    let rs = records(&laws(
        "  let C = A ∩ B\n  let D = A ∪ B\n  let G = A ∖ B\n  let H = {x ∈ A | x mod 2 = 0}\n  let K = B ∪ A\n  let Z = A ∩ ∅\n  let Y = {x ∈ A | x ∈ B ∧ x > 3}",
    ));
    for (set, want) in [
        ("Laws_C", vec!["3", "4"]),
        ("Laws_D", vec!["1", "2", "3", "4", "5"]),
        ("Laws_G", vec!["1", "2"]),
        ("Laws_H", vec!["2", "4"]),
        ("Laws_K", vec!["3", "4", "5", "1", "2"]),
        ("Laws_Z", vec![]),
        ("Laws_Y", vec!["4"]),
    ] {
        assert_eq!(member_codes(&rs, set), want, "{set}");
    }
    // the empty one is declared, with a group of no member (B0.1)
    assert_eq!(groups(&rs, "Laws_Z").iter().filter(|(_, n)| *n == 0).count(), groups(&rs, "Laws_Z").len());
    assert!(!groups(&rs, "Laws_Z").is_empty());
}

/// B2: a subset computed by a formula is the characteristic function over its carrier, a `Tensor` of purpose
/// `TpSubset`, and the run makes no `Enumeration` for it (B240, B245).
#[test]
fn a_computed_subset_is_marked_and_makes_no_enumeration() {
    let plain = records(&laws("  b ≔ v > 0"));
    let rs = records(&laws("  S ≔ {x ∈ A | v_x > 0}\n  R ≔ S ∩ {x ∈ A | x > 2}\n  n ≔ |R|"));
    let purpose = |rs: &[(String, Vec<(String, String)>)], sym: &str| -> Option<String> {
        rs.iter().find(|(e, a)| e == "moqui.math.Tensor" && get(a, "symbol") == Some(sym)).and_then(|(_, a)| get(a, "purposeEnumId").map(str::to_string))
    };
    assert_eq!(purpose(&rs, "S").as_deref(), Some("TpSubset"));
    assert_eq!(purpose(&rs, "R").as_deref(), Some("TpSubset"));
    assert_eq!(purpose(&plain, "b"), None, "a vector of booleans is not a subset");
    let enums = |rs: &[(String, Vec<(String, String)>)]| rs.iter().filter(|(e, _)| e == "moqui.basic.Enumeration" || e == "moqui.basic.EnumerationType").count();
    assert_eq!(enums(&rs), enums(&plain), "no Enumeration for a computed subset");
}

/// B243: the subset of a datum declared in 𝔹, `{x ∈ A | b_x}`, is a boolean subset that `|·|`, `∩` and `∀` read.
#[test]
fn the_subset_of_a_boolean_datum_is_a_subset() {
    let rs = records(&laws("  let b ∈ 𝔹^A\n  S ≔ {x ∈ A | b_x}\n  n ≔ |S|\n  m ≔ |S ∩ {x ∈ A | x > 2}|\n  e ≔ ∀ x ∈ S: v_x > 0"));
    let tensor = |sym: &str| rs.iter().find(|(e, a)| e == "moqui.math.Tensor" && get(a, "symbol") == Some(sym)).map(|(_, a)| a.clone());
    let s = tensor("S").expect("S is a tensor");
    assert_eq!(get(&s, "dataTypeEnumId"), Some("DtBool"));
    assert_eq!(get(&s, "purposeEnumId"), Some("TpSubset"));
}

/// R009: a scalar declared in 𝔹 is a boolean where the operation takes booleans, as a vector in 𝔹 is, and a number in
/// arithmetic (Language.md 8.18, data declared in 𝔹).
#[test]
fn a_scalar_declared_in_b_is_a_boolean_where_booleans_are_taken() {
    let rs = records(&laws("  let c ∈ 𝔹\n  y ≔ 𝟙(c)\n  z ≔ ¬c ∧ (w > 0)\n  s ≔ c + w"));
    let value = |sym: &str| rs.iter().any(|(_, a)| get(a, "symbol") == Some(sym));
    assert!(value("y") && value("z") && value("s"), "the three formulas translate");
}

/// B3: a relation made by a comprehension over a product is a boolean matrix over the two sets, a subset of A × B
/// (`TpSubset`), with no `Enumeration` of its pairs; an element-by-element definition with a quantifier is in 𝔹.
#[test]
fn a_relation_over_a_product_is_a_boolean_subset_of_the_two_sets() {
    let plain = records(&laws("  b ≔ v > 0"));
    let rs = records(&laws("  P ≔ {(x, y) ∈ A × B | v_x < y}\n  n ≔ |P|\n  H_y ≔ ∃ x ∈ A: v_x > v_y"));
    let tensor = |sym: &str| rs.iter().find(|(e, a)| e == "moqui.math.Tensor" && get(a, "symbol") == Some(sym)).map(|(_, a)| a.clone()).unwrap_or_else(|| panic!("no {sym}"));
    let p = tensor("P");
    assert_eq!(get(&p, "purposeEnumId"), Some("TpSubset"));
    assert_eq!(get(&p, "dataTypeEnumId"), Some("DtBool"));
    assert_eq!(get(&p, "shape"), Some("[4,3]"), "|A| × |B|");
    assert_eq!(get(&tensor("H"), "dataTypeEnumId"), Some("DtBool"), "a quantifier is a boolean");
    let enums = |rs: &[(String, Vec<(String, String)>)]| rs.iter().filter(|(e, _)| e == "moqui.basic.Enumeration" || e == "moqui.basic.EnumerationType").count();
    assert_eq!(enums(&rs), enums(&plain), "no Enumeration for a relation");
}

/// B2.0.2 and B210: a whole number without an exact binary64 value is refused where it is written (M001, Language.md
/// 2.3), so no two members are ever read as one; 2⁵³ − 1 and 2⁵³ are exact. A member written twice is refused.
#[test]
fn members_that_are_not_exact_or_written_twice_are_refused() {
    let rs = records(&laws("  let X = {9007199254740991, 9007199254740992}"));
    assert_eq!(member_codes(&rs, "Laws_X"), vec!["9007199254740991", "9007199254740992"]);
    for (law, code, says) in [
        ("  let X = {9007199254740993, 9007199254740992}", "M001", "no exact binary64 value"),
        ("  let X = {1, 2, 1}", "M014", "written twice"),
        ("  let X = {a, b, a}", "M014", "written twice"),
    ] {
        let got = refused(law);
        assert!(got.iter().any(|(c, m)| *c == code && m.contains(says)), "{law}: expected {code} '{says}', got {got:?}");
    }
}

/// B2: what a set expression is not computed over is said, with its code.
#[test]
fn a_set_expression_outside_one_carrier_is_refused_with_its_reason() {
    for (law, code, says) in [
        ("  let S = {x ∈ A | v_x > 0}", "M048", "with `S ≔ …`"),
        ("  S ≔ N ∩ A", "M048", "two carriers"),
        ("  S ≔ F ∪ A", "M048", "two carriers"),
        // B241: two sets the run gives, whatever their sizes, are two carriers
        ("  let M be a set\n  S ≔ N ∩ M", "M048", "two carriers"),
        ("  n ≔ |F|", "M048", "comes with the model"),
        // B3: over a computed subset with a second bound variable the body is computed everywhere, so it is total
        ("  S ≔ {x ∈ A | v_x > 0}\n  p ≔ ∀ x ∈ S: ∃ y ∈ A: 1 / v_x > v_y", "M048", "defined at every member"),
        ("  P ≔ {(x, y) ∈ A × A | v_x > 0}", "M048", "depends on each of its variables"),
        ("  p ≔ ∀ (x, y) ∈ v: x < y", "M048", "not a relation in 𝔹"),
        ("  P ≔ {(x, y) ∈ A × A | v_x < v_y}\n  p ≔ ∃ (x, y) ∈ P: log(v_x) > 0", "M048", "over the pairs of `P`"),
        ("  P ≔ {(x, y) ∈ A × A | v_x < v_y}\n  p ≔ ∃ (x, y, z) ∈ P: x < y", "M048", "pairs of 2 members"),
        ("  p ≔ Π_{x ∈ {y ∈ A | v_y > 0}} v_x", "M048", "B5"),
        ("  p ≔ v ⊆ A", "M048", "relation between sets"),
        // B222: a computed subset is not an axis of data
        ("  S ≔ {x ∈ A | v_x > 0}\n  let w ∈ ℝ^S", "M048", "not an axis"),
    ] {
        let got = refused(law);
        assert!(got.iter().any(|(c, m)| *c == code && m.contains(says)), "{law}: expected {code} '{says}', got {got:?}");
    }
}

/// B0.4 for B2: the bound letter of a comprehension changes no record, and the same members are one set.
#[test]
fn renaming_the_letter_of_a_comprehension_gives_the_same_records() {
    let x = records(&laws("  S ≔ {x ∈ A | v_x > 0}\n  p ≔ ∀ x ∈ {y ∈ A | y > 2}: x ∈ B\n  q ≔ Σ_{x ∈ S} v_x"));
    let y = records(&laws("  S ≔ {t ∈ A | v_t > 0}\n  p ≔ ∀ z ∈ {u ∈ A | u > 2}: z ∈ B\n  q ≔ Σ_{k ∈ S} v_k"));
    let plain = |rs: Vec<(String, Vec<(String, String)>)>| -> Vec<(String, Vec<(String, String)>)> {
        rs.into_iter().map(|(e, a)| (e, a.into_iter().filter(|(k, _)| k != "description").collect())).collect()
    };
    assert_eq!(plain(x), plain(y));
}
