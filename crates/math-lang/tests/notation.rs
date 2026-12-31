//! The notation corpus of NotationPlan.md N1: for each form the paper statement, an explicit source, the short
//! source, and a nearby source that must not be read the same way. Equal records mean the same model.

use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use std::collections::BTreeSet;
use std::path::Path;

fn vocab() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).expect("seed")
}

fn src(body: &str) -> String {
    format!("definition N : LinearAlgebra\n{body}")
}

/// The records of a body, each as its entity and sorted attributes.
fn records(body: &str) -> BTreeSet<String> {
    let t = translate(&src(body), "n.math", &vocab(), &Options::default()).unwrap_or_else(|d| panic!("{body}: {d:?}"));
    t.records
        .iter()
        .map(|r| {
            let mut a: Vec<String> = r.attrs.iter().map(|(k, v)| format!("{k}={v}")).collect();
            a.sort();
            format!("{} {}", r.entity, a.join(" "))
        })
        .collect()
}

/// The diagnostics of a body: code, line and column.
fn codes(body: &str) -> Vec<String> {
    match translate(&src(body), "n.math", &vocab(), &Options::default()) {
        Ok(_) => Vec::new(),
        Err(d) => d.iter().map(|d| format!("{} {}:{}", d.code, d.line, d.col)).collect(),
    }
}

/// The type of the transformation of `y`.
fn type_of(body: &str, id: &str) -> String {
    records(body)
        .into_iter()
        .find(|r| r.starts_with("moqui.math.Transformation ") && r.contains(&format!(" transformationId={id} ")))
        .and_then(|r| r.split(' ').find(|a| a.starts_with("transformationTypeEnumId=")).map(|a| a[25..].to_string()))
        .unwrap_or_default()
}

#[test]
fn short_forms_are_their_explicit_forms() {
    // 4ac: a word made of declared names is their product (2.5)
    assert_eq!(records("  let a, c ∈ ℝ\n  y ≔ 4ac"), records("  let a, c ∈ ℝ\n  y ≔ 4 · (a · c)"));
    // e^x and i where the definition does not declare them: e¹ and the imaginary unit
    assert_eq!(records("  let x ∈ ℝ\n  y ≔ e^x"), records("  let x ∈ ℝ\n  y ≔ exp(x)"));
    assert_eq!(records("  let x ∈ ℝ\n  y ≔ x + i"), records("  let x ∈ ℝ\n  y ≔ x + ⅈ"));
    // the ASCII hyphen is the minus
    assert_eq!(records("  let a, b ∈ ℝ\n  y ≔ a - b"), records("  let a, b ∈ ℝ\n  y ≔ a − b"));
    // subscript and superscript: element and power
    assert_eq!(records("  let x ∈ ℝ^3\n  y ≔ x₁"), records("  let x ∈ ℝ^3\n  y ≔ x_1"));
    assert_eq!(records("  let x ∈ ℝ\n  y ≔ x²"), records("  let x ∈ ℝ\n  y ≔ x^2"));
}

#[test]
fn a_declared_name_is_always_itself() {
    // e, i and ab declared: the symbol, not the constant or the product
    assert_eq!(type_of("  let x, e ∈ ℝ\n  y ≔ e^x", "N_y"), "TtTensorPow");
    assert_ne!(records("  let x, i ∈ ℝ\n  y ≔ x + i"), records("  let x ∈ ℝ\n  y ≔ x + ⅈ"));
    assert_eq!(type_of("  let a, b, ab ∈ ℝ\n  y ≔ ab", "N_y"), "TtFunctionValue");
    assert_eq!(type_of("  let a, b ∈ ℝ\n  y ≔ ab", "N_y"), "TtTensorMul");
    // x_1 declared as a name of its own is that name, not the element of x
    assert_eq!(type_of("  let x ∈ ℝ^3\n  let x_1 ∈ ℝ\n  y ≔ x_1", "N_y"), "TtFunctionValue");
    // × of two vectors is the cross product
    assert_eq!(type_of("  let u, v ∈ ℝ^3\n  w ≔ u × v", "N_w"), "TtVectorCross");
}

#[test]
fn what_the_text_leaves_open_is_an_error() {
    // `2 m` with m declared: two meters or twice m (2.3)
    assert_eq!(codes("  let x, m ∈ ℝ\n  y ≔ x + 2 m"), ["M031 3:11"]);
    assert!(codes("  let x, m ∈ ℝ\n  y ≔ x + 2 · m").is_empty());
    // 1/2πσ: is π above or below the line? (2.5)
    assert!(codes("  let σ ∈ ℝ\n  y ≔ 1/2πσ").iter().all(|c| c.starts_with("M036")));
}

#[test]
fn a_name_is_defined_once() {
    // Language.md 5: the second definition would replace the first without a word
    assert_eq!(codes("  let x ∈ ℝ\n  y ≔ x + 1\n  y ≔ x + 2"), ["M014 4:3"]);
    assert_eq!(codes("  let x ∈ ℝ\n  let y = 3\n  y ≔ x + 2"), ["M014 4:3"]);
    assert_eq!(codes("  f(x) ≔ x²\n  f(x) ≔ x³\n  y ≔ f(2)"), ["M014 3:3"]);
    assert_eq!(codes("  let x ∈ ℝ\n  f ≔ x\n  f(x) ≔ x³"), ["M014 4:3"]);
    // a let without value and one ≔ is one definition (8.3)
    assert!(codes("  let x ∈ ℝ^2\n  let v ∈ ℝ^2\n  v ≔ 2 x").is_empty());
    // a sum inside another with the same index: each its own (8.13)
    assert!(codes("  let x ∈ ℝ^{3×3}\n  y ≔ Σ_{i=1}^3 Σ_{i=1}^3 x_{ii}").is_empty());
}

#[test]
fn an_equation_gives_no_value() {
    // = on a line of its own is a relation between declared values
    assert_eq!(type_of("  let x, y ∈ ℝ\n  y = x + 1", "N_equation_1"), "TtEquality");
    // with y declared nowhere: both readings in the message
    let d = translate(&src("  let x ∈ ℝ\n  y = x + 1"), "n.math", &vocab(), &Options::default()).unwrap_err();
    assert_eq!(d.len(), 1, "{d:?}");
    assert_eq!(d[0].code, "M003");
    assert!(d[0].message.contains("y ≔") && d[0].message.contains("let"), "{}", d[0].message);
}

#[test]
fn arrays_over_two_sets_are_not_paired_by_position() {
    // Language.md 5: a member of J is not a member of I
    assert_eq!(codes("  let I, J be sets\n  let a ∈ ℝ^J, b ∈ ℝ^I\n  y ≔ a + b"), ["M004 4:3"]);
    assert!(codes("  let I be sets\n  let a, b ∈ ℝ^I\n  y ≔ a − b").is_empty());
    // lengths given by numbers keep the pairing by position
    assert!(codes("  let a ∈ ℝ^3, b ∈ ℝ^3\n  y ≔ a + b").is_empty());
    // a scalar bound where a vector was meant: W s + c adds a matrix over O×I to a vector over O
    assert_eq!(codes("  let I, O be sets\n  let s ∈ ℝ, W ∈ ℝ^{O×I}, c ∈ ℝ^O\n  y ≔ tanh(W s + c)"), ["M004 4:3"]);
    // E[ids] has the axes of ids, then the rest of E: the sum of two embeddings is over B×T×D
    assert!(codes("  let B, T, D, N, P be sets\n  let ids, pos ∈ ℤ^{B×T}\n  let E ∈ ℝ^{N×D}\n  let W ∈ ℝ^{P×D}\n  Y ≔ E[ids] + W[pos]").is_empty());
}

#[test]
fn comparisons_and_logic_over_two_sets_are_not_paired_by_position() {
    // the rule of Language.md 5 for every operation element by element, also those whose result the engines hold as
    // bits: two sets of three members are not one set, nor are the same members in another order
    let sets = "  let I = {a, b, c}\n  let J = {x, y, z}\n  let K = {b, a, c}\n  let A, C ∈ ℝ^I\n  let B ∈ ℝ^J\n  let P ∈ ℝ^K\n  let n ∈ ℝ^3\n";
    for refused in ["p ≔ A < B", "p ≔ A = B", "p ≔ (A > 0) ∧ (B > 0)", "p ≔ (A > 0) ∨ (P > 0)", "p ≔ xor(A > 0, B > 0)", "p ≔ A^B", "p ≔ atan2(A, B)", "p ≔ where(A > 0, A, B)"] {
        assert_eq!(codes(&format!("{sets}  {refused}")), ["M004 9:3"], "{refused}");
    }
    // one set, a number, or a length given by a number: as before
    for kept in ["p ≔ (A > 0) ∧ (C > 0)", "p ≔ A ≤ C", "p ≔ A > 0", "p ≔ (A > 0) ∧ (n > 0)", "p ≔ max(A, B)"] {
        assert!(codes(&format!("{sets}  {kept}")).is_empty(), "{kept}");
    }
}

#[test]
fn a_set_mismatch_through_a_component_is_found() {
    // Block adds its input to Dense's output over O = I; Net binds a vector over J to that input
    let dense = "definition Dense : DeepLearningModel\n  let I, O be sets\n  let x ∈ ℝ^I, W ∈ ℝ^{O×I}, c ∈ ℝ^O\n  y ≔ tanh(W x + c)\n";
    let net = |binding: &str| {
        format!(
            "{dense}\ndefinition Block : DeepLearningModel\n  let I be sets\n  let x ∈ ℝ^I\n  uses Dense as inner\n  inner: x = x, O = I\n  y ≔ x + inner.y\n\ndefinition Net : DeepLearningModel, Inference\n  let I, J be sets\n  let a ∈ ℝ^J\n  uses Block as b1\n  b1: {binding}\n  out ≔ b1.y\nmodel n ≔ Net solved by Direct\n"
        )
    };
    let refused = translate(&net("x = a, I = I"), "n.math", &vocab(), &Options::default()).unwrap_err();
    let d = refused.iter().find(|d| d.code == "M004" && d.message.contains("`J`")).unwrap_or_else(|| panic!("{refused:?}"));
    // at Block's line, where the formula is written, with the occurrence that led there (Language.md 6.2)
    assert_eq!((d.line, d.col), (11, 3));
    assert_eq!(d.notes.iter().map(|n| n.to_string()).collect::<Vec<_>>(), ["in the occurrence b1 of Net"]);
    // with the set bound as well, the same model translates
    translate(&net("x = a, I = J"), "n.math", &vocab(), &Options::default()).unwrap_or_else(|d| panic!("{d:?}"));
}

const MAP: &str = "  let W, A ∈ ℝ^{2×2},  b, c, x, z ∈ ℝ^2\n  Linear(A, c)(z) ≔ A z + c\n";

#[test]
fn a_map_chosen_by_its_parameters_is_one_function() {
    // Language.md 11.18: the curried form is the function of all its variables, parameters first
    assert_eq!(
        records(&format!("{MAP}  y ≔ Linear(W, b)(x)")),
        records("  let W, A ∈ ℝ^{2×2},  b, c, x, z ∈ ℝ^2\n  Linear(A, c, z) ≔ A z + c\n  y ≔ Linear(W, b, x)")
    );
    // the specialization is the function L(z) ≔ Linear(W, b, z)
    assert_eq!(
        records(&format!("{MAP}  L ≔ Linear(W, b)\n  y ≔ L(x)")),
        records(&format!("{MAP}  L(z) ≔ Linear(W, b, z)\n  y ≔ L(x)"))
    );
    // refused, one diagnostic each, with the form to write
    assert_eq!(codes(&format!("{MAP}  y ≔ Linear(W)(x)")), ["M033 4:7"]);
    assert_eq!(codes(&format!("{MAP}  y ≔ Linear(W, b) + x")), ["M033 4:7"]);
    // two parentheses after a function declared with one keep the reading of 2.5, the product
    assert_eq!(type_of("  let x ∈ ℝ^2\n  g(z) ≔ 2 z\n  y ≔ g(x)(x)", "N_y"), type_of("  let x ∈ ℝ^2\n  g(z) ≔ 2 z\n  y ≔ g(x) (x)", "N_y"));
}
