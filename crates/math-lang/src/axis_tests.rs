//! TensorAxisPlan.md A2/A3: what the records say about the domain of each axis once the six retiring fields of
//! `TensorAxis` (uomId, domainMin, domainMax, refEntityName, refPkPrimaryValue, refPkSecondaryValue) are gone. An
//! axis `label` and the set symbols written in `Tensor.shape` are display text, never a key (TensorAxisPlan.md §2).

use crate::vocab::seed::SeedVocabulary;
use crate::{Options, translate};
use std::collections::BTreeSet;
use std::path::PathBuf;

const RETIRING: [&str; 6] = ["uomId", "domainMin", "domainMax", "refEntityName", "refPkPrimaryValue", "refPkSecondaryValue"];

fn vocab() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
}

/// The records of a text, one line per record, without the retiring fields, the axis labels and a shape that
/// names sets: what a reader could still use as keys.
fn projected(src: &str) -> BTreeSet<String> {
    let t = translate(src, "axes.math", &vocab(), &Options::default()).unwrap_or_else(|d| panic!("{d:?}"));
    t.records
        .into_iter()
        .map(|r| {
            let attrs: Vec<String> = r
                .attrs
                .iter()
                .filter(|(k, v)| match r.entity.as_str() {
                    "moqui.math.TensorAxis" => !RETIRING.contains(&k.as_str()) && k != "label",
                    "moqui.math.Tensor" => k != "shape" || !v.chars().any(char::is_alphabetic),
                    _ => true,
                })
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            format!("{} {}", r.entity, attrs.join(" "))
        })
        .collect()
}

fn text(axes: &str) -> String {
    format!(
        "definition Swap : LinearAlgebra\n  let I, K be ordered sets\n  let A ∈ ℝ^{{{axes}}}\n  s ≔ A\n\n\
         model m ≔ Swap solved by Direct\n  where I = (a, b), K = (c, d), A = [1 2; 3 4]\n"
    )
}

/// The counterexample of TensorAxisPlan.md §4, closed by the indexing systems (CoordinateSystemAxisPlan.md, AX08):
/// the same 2 × 2 payload declared over I × K and over K × I. Without the retiring fields, the labels and the shape
/// text, the records of the two texts still differ, and only by the axes of the array's indexing system, which name
/// the sets by their records: A[0, 1] is (a, d) in the first and (c, b) in the second.
#[test]
fn without_the_axis_references_i_by_k_and_k_by_i_are_told_apart_by_their_indexing_system() {
    let (ik, ki) = (projected(&text("I×K")), projected(&text("K×I")));
    let differing: BTreeSet<&String> = ik.symmetric_difference(&ki).collect();
    assert!(!differing.is_empty(), "the indexing system tells the two declarations apart");
    assert!(
        differing.iter().all(|r| r.starts_with("moqui.math.CoordinateSystemAxis ")),
        "only the axes differ: {differing:?}"
    );
    let axes = |axes| {
        let t = translate(&text(axes), "axes.math", &vocab(), &Options::default()).unwrap();
        let system = t
            .records
            .iter()
            .find(|r| r.entity == "moqui.math.Tensor" && r.attrs.iter().any(|(k, v)| k == "tensorId" && v == "Swap_A"))
            .and_then(|r| r.attrs.iter().find(|(k, _)| k == "coordinateSystemId").map(|(_, v)| v.clone()))
            .expect("A names an indexing system");
        let field = |r: &crate::emit::Record, f: &str| r.attrs.iter().find(|(k, _)| k == f).map(|(_, v)| v.clone());
        let mut by_axis: Vec<(String, String)> = t
            .records
            .iter()
            .filter(|r| r.entity == "moqui.math.CoordinateSystemAxis" && field(*r, "coordinateSystemId").as_ref() == Some(&system))
            .map(|r| (field(r, "axisIndex").unwrap(), field(r, "indexEnumTypeId").unwrap()))
            .collect();
        by_axis.sort();
        by_axis.into_iter().map(|(_, t)| t).collect::<Vec<_>>()
    };
    assert_eq!(axes("I×K"), ["Swap_I", "Swap_K"]);
    assert_eq!(axes("K×I"), ["Swap_K", "Swap_I"]);
}

/// FrozenRemovalPlan.md B8: the translator writes none of the six retired fields on a `TensorAxis`, over a set, over
/// sizes, in a definition and in its model.
#[test]
fn no_tensor_axis_carries_a_retired_field() {
    let src = "definition Mixed : LinearAlgebra\n  let I, K be ordered sets\n  \
        let A ∈ ℝ^{I×K}\n  let B ∈ ℝ^{4×3×2}\n  s ≔ A\n\n\
        model m ≔ Mixed solved by Direct\n  where I = (a, b), K = (c, d), A = [1 2; 3 4]\n";
    let t = translate(src, "axes.math", &vocab(), &Options::default()).unwrap_or_else(|d| panic!("{d:?}"));
    let axes: Vec<_> = t.records.iter().filter(|r| r.entity == "moqui.math.TensorAxis").collect();
    assert!(!axes.is_empty());
    for r in axes {
        let found: Vec<&str> = r.attrs.iter().map(|(k, _)| k.as_str()).filter(|k| RETIRING.contains(k)).collect();
        assert!(found.is_empty(), "{:?} carries {found:?}", r.attrs);
    }
}
