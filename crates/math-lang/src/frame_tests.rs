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
    assert_eq!(attr(&src, "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtHomogeneousMap"));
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


/// D9: the definition of the acceptance example, H = [0 −1 0 10; 1 0 0 20; 0 0 1 30; 0 0 0 1] between systems of ℝ³.
pub(crate) fn applied(body: &str) -> String {
    format!(
        "definition Frames : LinearAlgebra\n  let a, b, c be coordinate systems in ℝ³\n  let H = [0 -1 0 10; 1 0 0 20; 0 0 1 30; 0 0 0 1]\n  \
         let p ∈ ℝ^3\n  let v ∈ ℝ^3\n  let q ∈ ℝ^3\n  let w ∈ ℝ^3\n  T_{{a→b}} ≔ H\n{body}\nmodel m ≔ Frames solved by Direct\n"
    )
}

fn records(src: &str) -> Vec<crate::emit::Record> {
    translate(src, "frames.math", &vocab(), &Options::default()).unwrap_or_else(|d| panic!("{d:?}")).records
}

#[test]
fn the_form_of_a_change_of_coordinates_is_written_so_that_r4_homogeneous_and_r5_linear_differ() {
    // the counterexample of D9: both spaces are EngNDEuclideanSpace and both matrices 5 × 5
    let r4 = text("  let a, b be coordinate systems in ℝ^4\n  let M = [1 0; 0 1]\n  let R ∈ ℝ^{5×5}\n", "  T_{a→b} ≔ R\n");
    let r5 = text("  let a, b be coordinate systems in ℝ^5\n  let M = [1 0; 0 1]\n  let R ∈ ℝ^{5×5}\n", "  T_{a→b} ≔ R\n");
    for src in [&r4, &r5] {
        assert_eq!(attr(src, "moqui.math.Transformation", T, "domainSpaceEnumId").as_deref(), Some("EngNDEuclideanSpace"));
    }
    assert_eq!(attr(&r4, "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtHomogeneousMap"));
    assert_eq!(attr(&r5, "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtLinearMap"));
}

#[test]
fn the_homogeneous_form_is_split_once_into_its_linear_part_and_its_translation() {
    let src = applied("");
    assert_eq!(attr(&src, "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtHomogeneousMap"));
    assert_eq!(attr(&src, "moqui.math.Transformation", "Frames_T_vec_a_to_b", "transformationTypeEnumId").as_deref(), Some("TtBlockMatrixExtr"));
    assert_eq!(attr(&src, "moqui.math.Matrix", "Frames_T_vec_a_to_b", "rows").as_deref(), Some("3"));
    assert_eq!(attr(&src, "moqui.math.Vector", "Frames_t_a_to_b", "dimension").as_deref(), Some("3"));
    let get = |r: &crate::emit::Record, k: &str| r.attrs.iter().find(|(f, _)| f == k).map(|(_, v)| v.clone()).unwrap_or_default();
    let block = |id: &str| records(&src).into_iter().find(|r| r.entity == "moqui.math.BlockMatrixExtraction" && get(r, "transformationId") == id)
        .map(|r| ["startRowBlock", "endRowBlock", "startColBlock", "endColBlock"].map(|k| get(&r, k)).join(","));
    assert_eq!(block("Frames_T_vec_a_to_b").as_deref(), Some("0,2,0,2"));
    assert_eq!(block("Frames_tau_a_to_b").as_deref(), Some("0,2,3,3"));
}

#[test]
fn a_homogeneous_matrix_of_the_text_ends_with_the_row_0_0_0_1() {
    let src = applied("").replace("0 0 0 1]", "0 0 0.5 1]");
    let ds = refused(&src);
    assert!(ds.iter().any(|(c, m)| c == "M046" && m.contains("(0, 0, 0.5, 1)")), "{ds:?}");
}

#[test]
fn a_point_is_moved_and_a_free_vector_is_turned() {
    let src = applied("  q ≔ T_{a→b}(p)\n  w ≔ T⃗_{a→b}(v)\n");
    let recs = records(&src);
    let get = |r: &crate::emit::Record, k: &str| r.attrs.iter().find(|(f, _)| f == k).map(|(_, v)| v.clone()).unwrap_or_default();
    let of = |id: &str| recs.iter().find(|r| r.entity == "moqui.math.Transformation" && get(r, "transformationId") == id).map(|r| get(r, "transformationTypeEnumId"));
    assert_eq!(of("Frames_q").as_deref(), Some("TtAffine"), "the point: T⃗ p + t");
    assert_eq!(of("Frames_w").as_deref(), Some("TtMatrixProduct"), "the vector: T⃗ v");
    // the keyboard form is the same
    let keyboard = applied("  q ≔ T_{a→b}(p)\n  w ≔ lin(T_{a→b})(v)\n");
    let flat = |rs: &[crate::emit::Record]| rs.iter().map(|r| (r.entity.clone(), r.attrs.clone())).collect::<Vec<_>>();
    assert_eq!(flat(&records(&keyboard)), flat(&recs));
}

#[test]
fn inverse_and_composition_chain_their_systems_in_one_form() {
    let ok = applied("  T_{b→a} ≔ T_{a→b}⁻¹\n  T_{b→c} ≔ H\n  T_{a→c} ≔ T_{b→c} T_{a→b}\n  T_{c→a} ≔ T_{a→b}⁻¹ ∘ T_{b→c}⁻¹\n  q ≔ T_{a→c}(p)\n");
    if let Err(d) = translate(&ok, "frames.math", &vocab(), &Options::default()) {
        panic!("{:?}", d.iter().map(|d| (d.line, d.message.clone())).collect::<Vec<_>>());
    }
    assert_eq!(attr(&ok, "moqui.math.Transformation", "Frames_T_b_to_a", "transformationTypeEnumId").as_deref(), Some("TtHomogeneousMap"));
    assert_eq!(attr(&ok, "moqui.math.Transformation", "Frames_M_b_to_a", "transformationTypeEnumId").as_deref(), Some("TtMatrixInverse"));
    assert_eq!(attr(&ok, "moqui.math.CoordinateSystemTransformation", "Frames_T_a_to_c", "matrixId").as_deref(), Some("Frames_M_a_to_c"));
    let wrong = refused(&applied("  T_{b→c} ≔ H\n  T_{a→c} ≔ T_{a→b} T_{b→c}\n"));
    assert!(wrong.iter().any(|(c, m)| c == "M046" && m.contains("starts from")), "{wrong:?}");
    let ends = refused(&applied("  T_{a→c} ≔ T_{a→b}⁻¹\n"));
    assert!(ends.iter().any(|(c, m)| c == "M046" && m.contains("changes `b` into `a`")), "{ends:?}");
    let mixed = refused(&applied("  let L = [0 -1 0; 1 0 0; 0 0 1]\n  T_{b→c} ≔ L\n  T_{a→c} ≔ T_{b→c} T_{a→b}\n"));
    // 3 × 3 against 4 × 4: the shapes already refuse it, before the forms are compared
    assert!(mixed.iter().any(|(c, m)| (c == "M046" && m.contains("do not compose")) || (c == "M004" && m.contains("(3x3) * (4x4)"))), "{mixed:?}");
}

#[test]
fn a_change_of_coordinates_is_applied_to_one_argument() {
    let ds = refused(&applied("  q ≔ T_{a→b}(p, v)\n"));
    assert!(ds.iter().any(|(c, m)| c == "M046" && m.contains("not to 2")), "{ds:?}");
}

/// A5: the same 5 × 5 between systems of ℝⁿ is homogeneous for n = 4, linear for n = 5 and wrong for n = 6; with n
/// or the size not known in the text nothing is guessed.
fn sized(n: &str, matrix: &str) -> String {
    text(&format!("{n}  let a, b be coordinate systems in ℝ^n\n  let M = [1 0; 0 1]\n  let R ∈ {matrix}\n"), "  T_{a→b} ≔ R\n")
}

#[test]
fn the_same_five_by_five_is_homogeneous_linear_or_wrong_by_the_value_of_n() {
    let form = |n: i64| attr(&sized(&format!("  let n = {n}\n"), "ℝ^{5×5}"), "moqui.math.Transformation", T, "transformationTypeEnumId");
    assert_eq!(form(4).as_deref(), Some("TtHomogeneousMap"));
    assert_eq!(form(5).as_deref(), Some("TtLinearMap"));
    let six = refused(&sized("  let n = 6\n", "ℝ^{5×5}"));
    assert!(six.iter().any(|(c, m)| c == "M046" && m.contains("5 × 5") && m.contains("6 × 6")), "{six:?}");
}

#[test]
fn a_change_of_coordinates_between_systems_of_an_n_without_value_is_refused() {
    let ds = refused(&sized("  let n ∈ ℝ\n", "ℝ^{5×5}"));
    assert!(ds.iter().any(|(c, m)| c == "M046" && m.contains("must have a value")), "{ds:?}");
    // the systems alone, with no change of coordinates between them, are fine
    let alone = text("  let n ∈ ℝ\n  let a, b be coordinate systems in ℝ^n\n  let M = [1 0; 0 1]\n", "");
    assert_eq!(attr(&alone, "moqui.math.CoordinateSystem", "Frames_a", "vectorSpaceEnumId").as_deref(), Some("EngNDEuclideanSpace"));
}

/// A11: one n known says nothing of the other; both n must have a value and be equal, though ℝⁿ for n ≥ 4 and an
/// unresolved ℝⁿ are both EngNDEuclideanSpace.
#[test]
fn a_change_of_coordinates_needs_both_n_known_and_equal() {
    let two = |n: &str, space_a: &str, space_b: &str| {
        text(
            &format!("{n}  let a be coordinate systems in {space_a}\n  let b be coordinate systems in {space_b}\n  let M = [1 0; 0 1]\n  let R ∈ ℝ^{{5×5}}\n"),
            "  T_{a→b} ≔ R\n",
        )
    };
    let form = |src: &str| attr(src, "moqui.math.Transformation", T, "transformationTypeEnumId");
    let same = |ds: &[(String, String)]| ds.iter().any(|(c, m)| c == "M046" && m.contains("same space"));
    let unknown = |ds: &[(String, String)], s: &str| ds.iter().any(|(c, m)| c == "M046" && m.contains(&format!("ℝⁿ of `{s}` must have a value")));
    // ℝ⁴ against ℝ⁵: refused
    assert!(same(&refused(&two("", "ℝ^4", "ℝ^5"))));
    // ℝ⁵ against ℝ⁵: a linear map of ℝ⁵
    assert_eq!(form(&two("", "ℝ^5", "ℝ^5")).as_deref(), Some("TtLinearMap"));
    // ℝⁿ without value against ℝ⁵, both ways: refused, the unknown one named
    let ab = refused(&two("  let n ∈ ℝ\n", "ℝ^n", "ℝ^5"));
    assert!(unknown(&ab, "a"), "{ab:?}");
    let ba = refused(&two("  let n ∈ ℝ\n", "ℝ^5", "ℝ^n"));
    assert!(unknown(&ba, "b"), "{ba:?}");
    // ℝⁿ with n = 5 against ℝ⁵: the same space
    assert_eq!(form(&two("  let n = 5\n", "ℝ^n", "ℝ^5")).as_deref(), Some("TtLinearMap"));
    // ℝⁿ with n = 4 against ℝ⁵: refused
    assert!(same(&refused(&two("  let n = 4\n", "ℝ^n", "ℝ^5"))));
}

#[test]
fn a_change_of_coordinates_whose_matrix_size_is_not_known_is_refused() {
    let ds = refused(&sized("  let n = 3\n  let J be a set\n", "ℝ^{J×J}"));
    assert!(ds.iter().any(|(c, m)| c == "M046" && m.contains("size of `R` must be known")), "{ds:?}");
}

/// A7: a change of coordinates can be undone; a singular linear map is no change of coordinates.
#[test]
fn a_change_of_coordinates_with_a_singular_linear_part_is_refused_and_an_oblique_one_is_not() {
    let singular = refused(&change("ℝ²", "ℝ²", "[1 2; 2 4]"));
    assert!(singular.iter().any(|(c, m)| c == "M046" && m.contains("singular")), "{singular:?}");
    // R of the homogeneous form singular: the translation does not save it
    let homogeneous = refused(&change("ℝ²", "ℝ²", "[1 2 5; 2 4 6; 0 0 1]"));
    assert!(homogeneous.iter().any(|(c, m)| c == "M046" && m.contains("singular")), "{homogeneous:?}");
    // an oblique base is a frame: not orthonormal, still invertible
    assert_eq!(attr(&change("ℝ²", "ℝ²", "[1 1; 0 1]"), "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtLinearMap"));
    // the same singular matrix as a plain product stays valid
    let product = "definition P : LinearAlgebra\n  let A = [1 2; 2 4]\n  let x ∈ ℝ^2\n  y ≔ A x\n\nmodel m ≔ P solved by Direct\n";
    assert!(translate(product, "p.math", &vocab(), &Options::default()).is_ok());
}

/// A13: a matrix invertible in exact arithmetic but not at the working precision is refused with its own words, the
/// same at any scale; an ill-conditioned one above n · ε is kept.
#[test]
fn a_change_of_coordinates_singular_at_the_working_precision_is_refused_with_its_own_words() {
    let tiny = refused(&change("ℝ²", "ℝ²", "[1 0; 0 1e-18]"));
    assert!(tiny.iter().any(|(c, m)| c == "M046" && m.contains("working precision")), "{tiny:?}");
    let scaled = refused(&change("ℝ²", "ℝ²", "[1e200 0; 0 1e182]"));
    assert!(scaled.iter().any(|(c, m)| c == "M046" && m.contains("working precision")), "{scaled:?}");
    assert_eq!(attr(&change("ℝ²", "ℝ²", "[1 0; 0 1e-12]"), "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtLinearMap"));
    let dependent = refused(&change("ℝ²", "ℝ²", "[1 2; 2 4]"));
    assert!(dependent.iter().any(|(c, m)| c == "M046" && m.contains("is singular, so")), "{dependent:?}");
}

/// A12: a matrix only declared is described without making its rows × cols values, however large: the homogeneous
/// form of a map of ℝⁿ with n = 2⁵² − 1 used to allocate its last row (2⁵² values) before finding no value in it.
#[test]
fn a_huge_declared_matrix_is_not_allocated_to_be_checked() {
    let src = text(
        "  let n = 4503599627370495\n  let a, b be coordinate systems in ℝ^n\n  let M = [1 0; 0 1]\n  let R ∈ ℝ^{4503599627370496×4503599627370496}\n",
        "  T_{a→b} ≔ R\n",
    );
    assert_eq!(attr(&src, "moqui.math.Transformation", T, "transformationTypeEnumId").as_deref(), Some("TtHomogeneousMap"));
}

/// A6: a dimension is a whole number of 0 or more below 2⁵³, never cut.
#[test]
fn a_dimension_that_is_not_a_whole_number_is_refused_not_cut() {
    for n in ["3.7", "-2", "10000000000000000"] {
        let src = format!("definition D : LinearAlgebra\n  let n = {n}\n  let x ∈ ℝ^n\n  y ≔ 2 x\n\nmodel m ≔ D solved by Direct\n");
        let ds = refused(&src);
        assert!(ds.iter().any(|(c, m)| c == "M047" && m.contains("`n`")), "{n}: {ds:?}");
        let matrix = src.replace("ℝ^n", "ℝ^{n×2}");
        assert!(refused(&matrix).iter().any(|(c, _)| c == "M047"), "{n} in a matrix");
        let space = text(&format!("  let n = {n}\n  let a, b be coordinate systems in ℝ^n\n  let M = [1 0; 0 1]\n"), "");
        assert!(refused(&space).iter().any(|(c, _)| c == "M047" || c == "M046"), "{n} as a coordinate space");
    }
    // 3.0 is the whole number 3
    let three = "definition D : LinearAlgebra\n  let n = 3.0\n  let x ∈ ℝ^n\n  y ≔ 2 x\n\nmodel m ≔ D solved by Direct\n";
    assert_eq!(attr(three, "moqui.math.Vector", "D_x", "dimension").as_deref(), Some("3"));
}

/// A7: applying a linear map reads the map, not its matrix, so its check runs whatever outputs the run asks for.
#[test]
fn applying_a_linear_map_reads_the_map_not_its_matrix() {
    let src = text("  let a, b be coordinate systems in ℝ²\n  let M = [1 0; 0 1]\n  let R = [0 -1; 1 0]\n  let p ∈ ℝ^2\n  let q ∈ ℝ^2\n",
        "  T_{a→b} ≔ R\n  q ≔ T_{a→b}(p)\n");
    let recs = records(&src);
    let get = |r: &crate::emit::Record, k: &str| r.attrs.iter().find(|(f, _)| f == k).map(|(_, v)| v.clone());
    let operands: Vec<_> = recs.iter().filter(|r| r.entity == "moqui.math.TransformationOperand" && get(r, "transformationId").as_deref() == Some("Frames_q")).collect();
    assert!(operands.iter().any(|r| get(r, "operandTransformationId").as_deref() == Some(T)), "{operands:?}");
    assert!(!operands.iter().any(|r| get(r, "operandMatrixId").as_deref() == Some("Frames_R")), "{operands:?}");
}
