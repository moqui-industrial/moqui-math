//! Language.md 8.3, the space of a coordinate system: declared with `in ℝⁿ`, never taken from a matrix; a change of
//! coordinates between two systems of the same space, its matrix n × n (linear) or (n + 1) × (n + 1) (homogeneous).

use crate::vocab::seed::SeedVocabulary;
use crate::{Options, translate};
use std::path::PathBuf;

fn vocab() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
}

fn text(lets: &str, body: &str) -> String {
    format!("definition Frames : LinearAlgebra\n{lets}{body}  y ≔ 2 M\n\nmodel m ≔ Frames solved by Direct\n")
}

/// The attribute `field` of the records of `entity`, by id.
fn attr(src: &str, entity: &str, id: &str, field: &str) -> Option<String> {
    let t = translate(src, "frames.math", &vocab(), &Options::default()).unwrap_or_else(|d| panic!("{d:?}"));
    let r = t.records.iter().find(|r| r.entity == entity && r.attrs.first().map(|(_, v)| v.as_str()) == Some(id)).unwrap_or_else(|| panic!("no {entity} {id}"));
    r.attrs.iter().find(|(k, _)| k == field).map(|(_, v)| v.clone())
}

/// The codes and messages of a text that does not translate.
fn refused(src: &str) -> Vec<(String, String)> {
    match translate(src, "frames.math", &vocab(), &Options::default()) {
        Ok(_) => panic!("translated: {src}"),
        Err(ds) => ds.iter().map(|d| (d.code.to_string(), d.message.clone())).collect(),
    }
}

const T: &str = "Frames_T_a_to_b";

fn change(space_a: &str, space_b: &str, matrix: &str) -> String {
    let lets = if space_a == space_b {
        format!("  let a, b be coordinate systems in {space_a}\n")
    } else {
        format!("  let a be coordinate systems in {space_a}\n  let b be coordinate systems in {space_b}\n")
    };
    text(&format!("{lets}  let M = [1 0; 0 1]\n  let R = {matrix}\n"), "  T_{a→b} ≔ R\n")
}

#[test]
fn a_rotation_of_the_plane_is_a_linear_map_of_r2() {
    let src = change("ℝ²", "ℝ²", "[0 -1; 1 0]");
    assert_eq!(attr(&src, "moqui.math.CoordinateSystem", "Frames_a", "vectorSpaceEnumId").as_deref(), Some("Eng2DEuclideanSpace"));
    assert_eq!(attr(&src, "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtLinearMap"));
    assert_eq!(attr(&src, "moqui.math.Transformation", T, "domainSpaceEnumId").as_deref(), Some("Eng2DEuclideanSpace"));
    assert_eq!(attr(&src, "moqui.math.Transformation", T, "codomainSpaceEnumId").as_deref(), Some("Eng2DEuclideanSpace"));
    assert_eq!(attr(&src, "moqui.math.Matrix", "Frames_R", "vectorSpaceEnumId"), None, "the matrix has no space");
}

#[test]
fn a_rotation_of_space_is_a_linear_map_of_r3() {
    let src = change("ℝ³", "ℝ³", "[0 -1 0; 1 0 0; 0 0 1]");
    assert_eq!(attr(&src, "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtLinearMap"));
    assert_eq!(attr(&src, "moqui.math.Transformation", T, "domainSpaceEnumId").as_deref(), Some("Eng3DEuclideanSpace"));
}

#[test]
fn a_four_by_four_between_systems_of_r3_is_the_homogeneous_form_of_an_affine_map_of_r3() {
    let src = change("ℝ³", "ℝ³", "[1 0 0 5; 0 1 0 0; 0 0 1 2; 0 0 0 1]");
    // linear on the homogeneous coordinates; 4 × 4 against ℝ³ says it is the homogeneous form
    assert_eq!(attr(&src, "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtLinearMap"));
    assert_eq!(attr(&src, "moqui.math.Transformation", T, "domainSpaceEnumId").as_deref(), Some("Eng3DEuclideanSpace"));
    assert_eq!(attr(&src, "moqui.math.CoordinateSystem", "Frames_b", "vectorSpaceEnumId").as_deref(), Some("Eng3DEuclideanSpace"));
}

#[test]
fn a_four_by_four_that_no_change_of_coordinates_uses_has_no_space() {
    let src = text("  let M = [1 0 0 5; 0 1 0 0; 0 0 1 2; 0 0 0 1]\n", "");
    let t = translate(&src, "frames.math", &vocab(), &Options::default()).unwrap();
    assert!(t.records.iter().all(|r| r.entity != "moqui.math.CoordinateSystem"), "no coordinate system");
    for r in t.records.iter().filter(|r| r.entity == "moqui.math.Matrix") {
        assert!(
            r.attrs.iter().all(|(k, _)| !k.ends_with("SpaceEnumId")),
            "the matrix {:?} has no space: {:?}",
            r.attrs.first(),
            r.attrs
        );
    }
}

#[test]
fn r_n_takes_the_n_dimensional_group_and_checks_n() {
    let lets = "  let n = 5\n  let a, b be coordinate systems in ℝ^n\n  let M = [1 0; 0 1]\n";
    let linear = text(&format!("{lets}  let R ∈ ℝ^{{5×5}}\n"), "  T_{a→b} ≔ R\n");
    assert_eq!(attr(&linear, "moqui.math.CoordinateSystem", "Frames_a", "vectorSpaceEnumId").as_deref(), Some("EngNDEuclideanSpace"));
    assert_eq!(attr(&linear, "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtLinearMap"));
    let homogeneous = text(&format!("{lets}  let R ∈ ℝ^{{6×6}}\n"), "  T_{a→b} ≔ R\n");
    assert_eq!(attr(&homogeneous, "moqui.math.Transformation", T, "domainSpaceEnumId").as_deref(), Some("EngNDEuclideanSpace"));
    let wrong = refused(&text(&format!("{lets}  let R ∈ ℝ^{{4×4}}\n"), "  T_{a→b} ≔ R\n"));
    assert!(wrong.iter().any(|(c, m)| c == "M046" && m.contains("4 × 4")), "{wrong:?}");
}

#[test]
fn systems_of_two_spaces_are_refused() {
    let ds = refused(&change("ℝ²", "ℝ³", "[1 0; 0 1]"));
    assert!(ds.iter().any(|(c, m)| c == "M046" && m.contains("ℝ²") && m.contains("ℝ³")), "{ds:?}");
}

#[test]
fn a_matrix_of_the_wrong_size_is_refused_with_its_size() {
    let ds = refused(&change("ℝ³", "ℝ³", "[1 0; 0 1]"));
    assert!(ds.iter().any(|(c, m)| c == "M046" && m.contains("2 × 2") && m.contains("3 × 3") && m.contains("4 × 4")), "{ds:?}");
}

#[test]
fn coordinate_systems_without_their_space_are_refused() {
    let src = text("  let a, b be coordinate systems\n  let M = [1 0; 0 1]\n", "  T_{a→b} ≔ M\n");
    let ds = refused(&src);
    assert!(ds.iter().any(|(c, m)| c == "M046" && m.contains("`a`, `b`") && m.contains("in ℝ³")), "{ds:?}");
}

#[test]
fn a_space_that_is_not_r_n_is_refused() {
    let src = text("  let a, b be coordinate systems in ℤ³\n  let M = [1 0; 0 1]\n", "");
    let ds = refused(&src);
    assert!(ds.iter().any(|(c, _)| c == "M046"), "{ds:?}");
}
