//! Language.md 8.19 (BM3): the product of relations in 𝔹 follows the declared type, `R⁺` and `R*` are the closures.

use crate::vocab::seed::SeedVocabulary;
use crate::{Options, translate};
use std::path::PathBuf;

fn vocab() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
}

const HEAD: &str = "definition Rel : LinearAlgebra\n  let V = {1, 2, 3, 4}\n  let K = {a, b}\n  let R ∈ 𝔹^{V×V}\n  let B ∈ 𝔹^{V×K}\n  let C ∈ 𝔹^{K×V}\n  let W ∈ ℝ^{V×V}\n  let s ∈ 𝔹^V\n";

/// The type of the transformation of `target` and the data type of its tensor.
fn of(body: &str, target: &str) -> (String, Option<String>) {
    let src = format!("{HEAD}{body}");
    let t = translate(&src, "rel.math", &vocab(), &Options::default()).unwrap_or_else(|d| panic!("{body}: {d:?}"));
    let id = format!("Rel_{target}");
    let get = |e: &str, key: &str, k: &str| {
        t.records
            .iter()
            .find(|r| r.entity == e && r.attrs.iter().any(|(n, v)| *n == key && *v == id))
            .and_then(|r| r.attrs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone()))
    };
    let ttype = get(
        "moqui.math.Transformation",
        "transformationId",
        "transformationTypeEnumId",
    )
    .unwrap_or_else(|| panic!("{body}: no {id}"));
    (ttype, get("moqui.math.Tensor", "tensorId", "dataTypeEnumId"))
}

fn refused(body: &str) -> Vec<(String, String)> {
    let src = format!("{HEAD}{body}");
    match translate(&src, "rel.math", &vocab(), &Options::default()) {
        Ok(_) => Vec::new(),
        Err(ds) => ds.iter().map(|d| (d.code.to_string(), d.message.to_string())).collect(),
    }
}

/// The semiring comes from the declaration: two operands in 𝔹 compose, a number on either side keeps the product of
/// numbers; a boolean the formula computes is a relation; the result is a boolean tensor.
#[test]
fn the_product_follows_the_declared_type() {
    let bool_ = Some("DtBool".to_string());
    for (body, target, want) in [
        ("  D ≔ R · R\n", "D", "TtRelationProduct"),
        ("  D ≔ B C\n", "D", "TtRelationProduct"),
        ("  D ≔ R²\n", "D", "TtRelationProduct"),
        ("  D ≔ (W > 0) R\n", "D", "TtRelationProduct"),
        ("  D ≔ sᵀ R\n", "D", "TtRelationProduct"),
        ("  D ≔ R s\n", "D", "TtRelationProduct"),
        ("  D ≔ Bᵀ R\n", "D", "TtRelationProduct"),
    ] {
        assert_eq!(of(body, target), (want.to_string(), bool_.clone()), "{body}");
    }
    assert_eq!(
        of("  N ≔ R W\n", "N").0,
        "TtMatrixProduct",
        "a number on one side keeps the product of numbers"
    );
    assert_eq!(of("  N ≔ W R\n", "N").0, "TtMatrixProduct");
    assert_eq!(
        of("  N ≔ R ⊙ R\n", "N").0,
        "TtTensorMul",
        "⊙ stays the product of the elements"
    );
}

/// `R⁺`, `R*` and their ASCII forms `R^{+}`, `R^{*}` are the closures of a square relation; `a*b` and `a * b` stay
/// products and `R^+` the pseudoinverse.
#[test]
fn the_closures_and_their_ascii_forms() {
    let bool_ = Some("DtBool".to_string());
    for (body, want) in [
        ("  P ≔ R⁺\n", "TtRelationClosure"),
        ("  P ≔ R^{+}\n", "TtRelationClosure"),
        ("  P ≔ R*\n", "TtRelationReflexiveClosure"),
        ("  P ≔ R^{*}\n", "TtRelationReflexiveClosure"),
        ("  P ≔ (R R)⁺\n", "TtRelationClosure"),
        ("  P ≔ (B C)*\n", "TtRelationReflexiveClosure"),
    ] {
        assert_eq!(of(body, "P"), (want.to_string(), bool_.clone()), "{body}");
    }
    assert_eq!(of("  P ≔ (R*)ᵀ\n", "P").0, "TtMatrixTranspose");
    assert_eq!(
        of("  P ≔ R* R\n", "P").0,
        "TtRelationProduct",
        "R* followed by an operand is a product of the closure"
    );
    for body in [
        "  let a ∈ ℝ\n  let b ∈ ℝ\n  c ≔ a*b\n",
        "  let a ∈ ℝ\n  let b ∈ ℝ\n  c ≔ a * b\n",
        "  let a ∈ ℝ\n  let b ∈ ℝ\n  c ≔ a* b\n",
    ] {
        assert_eq!(of(body, "c").0, "TtTensorMul", "{body}");
    }
    assert_eq!(of("  P ≔ W^+\n", "P").0, "TtMatrixPseudoInverse");
}

/// A closure of what is not a square relation in 𝔹, and the inverse of a relation, are refused with the reading.
#[test]
fn closures_of_what_is_not_a_square_relation_are_refused() {
    for (body, says) in [
        ("  P ≔ W⁺\n", "pseudoinverse of a matrix is `W†`"),
        ("  P ≔ W*\n", "closure of a square relation"),
        ("  P ≔ B⁺\n", "closure of a square relation"),
        ("  P ≔ R⁻¹\n", "its converse is `Rᵀ`"),
    ] {
        let got = refused(body);
        assert!(
            got.iter().any(|(c, m)| c == "M030" && m.contains(says)),
            "{body}: expected M030 '{says}', got {got:?}"
        );
    }
}

/// The unknowns of an optimisation stay numbers (Language.md 8.4): a product of two 𝔹 unknowns is not composed.
#[test]
fn unknowns_in_b_stay_numbers() {
    let src = "definition Opt : LinearAlgebra\n  let V = {1, 2}\n  let c ∈ ℝ^{V×V}\n  min_{X ∈ 𝔹^{V×V}, Y ∈ 𝔹^{V×V}}  Σ_{i∈V} Σ_{j∈V} c_{ij} X_{ij}\n  subject to\n    X Y = X\n";
    if let Ok(t) = translate(src, "opt.math", &vocab(), &Options::default()) {
        assert!(
            !t.records.iter().any(|r| r
                .attrs
                .iter()
                .any(|(n, v)| *n == "transformationTypeEnumId" && v == "TtRelationProduct")),
            "no relation product of unknowns"
        );
    }
}
