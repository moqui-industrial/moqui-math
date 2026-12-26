//! Notation plan N4, 6.1: a balance over finite volumes as a formula over the coboundary of a mesh (Language.md 8.16).
//! Two cells and three faces, left boundary, internal, right boundary: B rows (−1, 1, 0) and (0, −1, 1). The goldens
//! are by hand, from the plan's table; the matrix of the records is checked against the same rows in
//! `math_engines::cells` and through `get#MeshMatrix` in test/MathMesh.spec.js.

mod common;

use common::ir_of;
use math_engines::cells::{Cell, Incidence, Operator, incidence_matrix};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

/// The text of Language.md 8.16, with a model.
const BALANCE: &str = "definition Balance \"storage + outward flux − source, by cell\" : LinearAlgebra
  let C, F be sets
  let B ∈ ℝ^{C×F}, q ∈ ℝ^F, m ∈ ℝ^C, s ∈ ℝ^C
  r ≔ m + B q − s

model balance ≔ Balance
";

/// The flux from its density and the area of each face (6.1: density 2 and area 3 give 6).
const BY_DENSITY: &str = "definition ByDensity \"the flux of each face from its density\" : LinearAlgebra
  let C, F be sets
  let B ∈ ℝ^{C×F}, j ∈ ℝ^F, A ∈ ℝ^F, m ∈ ℝ^C, s ∈ ℝ^C
  q ≔ j ⊙ A
  r ≔ m + B q − s

model by_density ≔ ByDensity
";

fn array(shape: &[usize], data: &[f64]) -> TensorData {
    TensorData {
        shape: shape.to_vec(),
        data: data.to_vec(),
        imaginary: None,
    }
}

/// The coboundary of the two cells from incidences in a shuffled order, as get#MeshMatrix reads them.
fn coboundary() -> TensorData {
    let cell = |id: &str, dimension| Cell {
        id: id.into(),
        dimension,
    };
    let inc = |h: &str, l: &str, o: &str| Incidence {
        higher: h.into(),
        lower: l.into(),
        orientation: Some(o.into()),
    };
    let cells = [cell("R", 3), cell("f2", 2), cell("L", 3), cell("f0", 2), cell("f1", 2)];
    let incs = [
        inc("R", "f1", "N"),
        inc("L", "f0", "N"),
        inc("R", "f2", "Y"),
        inc("L", "f1", "Y"),
    ];
    incidence_matrix(&cells, &incs, 3, Operator::Coboundary)
        .unwrap()
        .dense()
}

fn run(src: &str, model: &str, inputs: &[(&str, TensorData)], output: &str) -> Vec<f64> {
    let ir = ir_of(src);
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        model_id: Some(model.into()),
        outputs: vec![output.into()],
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let mut given = Inputs::default();
    // the sets are the cells of the rows and of the columns, as get#MeshMatrix gives them in rowCells and columnCells
    given.sets.insert("C".into(), vec!["L".into(), "R".into()]);
    given.sets.insert("F".into(), vec!["f0".into(), "f1".into(), "f2".into()]);
    for (name, value) in inputs {
        given.tensors.insert(name.to_string(), value.clone());
    }
    let out = ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmReference")
        .unwrap()
        .compile(&ir, &request)
        .unwrap()
        .execute(&given, &RunBudget::new(60, 1 << 28))
        .unwrap();
    out.tensors[output].data.clone()
}

fn residuals(b: &TensorData, q: [f64; 3], m: [f64; 2], s: [f64; 2]) -> Vec<f64> {
    run(
        BALANCE,
        "balance",
        &[
            ("B", b.clone()),
            ("q", array(&[3], &q)),
            ("m", array(&[2], &m)),
            ("s", array(&[2], &s)),
        ],
        "r",
    )
}

fn near(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 1e-12),
        "{what}: {got:?}, want {want:?}"
    );
}

#[test]
fn a_constant_flux_balances_and_a_changed_face_is_seen_by_each_cell() {
    let b = coboundary();
    assert_eq!(
        b.data,
        vec![-1.0, 1.0, 0.0, 0.0, -1.0, 1.0],
        "the rows of the plan, from shuffled records"
    );
    near(
        &residuals(&b, [2.0, 2.0, 2.0], [0.0; 2], [0.0; 2]),
        &[0.0, 0.0],
        "constant flux",
    );
    let changed = residuals(&b, [2.0, 2.25, 2.0], [0.0; 2], [0.0; 2]);
    near(&changed, &[0.25, -0.25], "internal face 2.25");
    assert!(
        (changed[0] + changed[1]).abs() <= 1e-12,
        "the sum still balances: only each cell sees it"
    );
}

#[test]
fn reversing_a_face_with_its_flux_changes_nothing_and_the_column_alone_does() {
    let b = coboundary();
    let mut reversed = b.clone();
    for row in 0..2 {
        reversed.data[row * 3 + 1] = -reversed.data[row * 3 + 1];
    }
    near(
        &residuals(&reversed, [2.0, -2.25, 2.0], [0.0; 2], [0.0; 2]),
        &[0.25, -0.25],
        "column and flux together",
    );
    near(
        &residuals(&reversed, [2.0, 2.0, 2.0], [0.0; 2], [0.0; 2]),
        &[-4.0, 4.0],
        "the column alone",
    );
}

#[test]
fn a_flux_from_its_density_and_area_and_a_cell_with_storage_and_source() {
    let b = coboundary();
    let three = |v: f64| array(&[3], &[v, v, v]);
    let q = run(
        BY_DENSITY,
        "by_density",
        &[
            ("B", b.clone()),
            ("j", three(2.0)),
            ("A", three(3.0)),
            ("m", array(&[2], &[0.0; 2])),
            ("s", array(&[2], &[0.0; 2])),
        ],
        "q",
    );
    near(&q, &[6.0, 6.0, 6.0], "density 2 by area 3");
    // the rate given as 6 stays 6: the same residuals as from the density
    near(
        &residuals(&b, [6.0, 6.0, 6.0], [0.0; 2], [0.0; 2]),
        &[0.0, 0.0],
        "rate 6",
    );
    // first cell: storage +0.5 and source +0.75 with the internal flux 2.25: 0.5 + 0.25 − 0.75 = 0
    let r = residuals(&b, [2.0, 2.25, 2.0], [0.5, 0.0], [0.75, 0.0]);
    near(&r[..1], &[0.0], "first cell");
}
