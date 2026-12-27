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

/// The counterexample of TensorAxisPlan.md §4: the same 2 × 2 payload declared over I × K and over K × I. Today
/// the axes tell them apart only by `refPkPrimaryValue`; without it, and without labels and shape text, the
/// records of the two texts are the same, yet A[0, 1] is (a, d) in the first and (c, b) in the second.
#[test]
fn without_the_axis_references_i_by_k_and_k_by_i_leave_the_same_records() {
    let (ik, ki) = (projected(&text("I×K")), projected(&text("K×I")));
    assert_eq!(ik, ki, "the retained fields would tell the two declarations apart");
    // and with today's fields they differ, by the axis references alone
    let full = |axes| {
        let t = translate(&text(axes), "axes.math", &vocab(), &Options::default()).unwrap();
        t.records
            .into_iter()
            .filter(|r| r.entity == "moqui.math.TensorAxis" && r.attrs.iter().any(|(k, v)| k == "tensorId" && v == "Swap_A"))
            .map(|r| r.attrs.into_iter().find(|(k, _)| k == "refPkPrimaryValue").map(|(_, v)| v))
            .collect::<Vec<_>>()
    };
    assert_eq!(full("I×K"), [Some("Swap_I".to_string()), Some("Swap_K".to_string())]);
    assert_eq!(full("K×I"), [Some("Swap_K".to_string()), Some("Swap_I".to_string())]);
}
