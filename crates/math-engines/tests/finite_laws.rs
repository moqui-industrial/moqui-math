//! Audit plan R3: the laws of a finite operation checked with the operators that exist, no new grammar, no new
//! record (SemanticFoundations.md §5). The carrier is an ordered set of names, z0, z1, z2; the operation is a table
//! of positions, M[a, b] = the position of a ⊕ b; a law is a boolean mask reduced by `¬any(¬m)`, and a counterexample
//! is `nonzero` of the mask.
//!
//! Expected by hand (and by an independent enumeration in Python of all 9 pairs and 27 triples):
//! - addition modulo 3: closed, commutative, associative, z0 a two-sided identity, inverses (z0, z2, z1);
//! - the same with z1 ⊕ z1 = z0: still closed and commutative, associativity fails at 4 of the 27 triples,
//!   (z1, z1, z2), (z1, z2, z2), (z2, z1, z1), (z2, z2, z1); at the first the left side is z2 and the right z1;
//! - the left projection a ⊕ b = a: associative, not commutative (first at (z0, z1)), no two-sided identity.
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

pub const MAGMA_FILE: &str = include_str!("../../../test/math/finite_magma.math");

/// The definition of the file with one model of it, whose data come from the run.
fn magma_alone() -> String {
    let text = &MAGMA_FILE[MAGMA_FILE.find("definition").unwrap()..];
    let definition = text.split("\nmodel ").next().unwrap();
    format!("{definition}\nmodel z3 ≔ FiniteMagma solved by Direct\n")
}

/// The plane F₂² over the field F₂ = {0, 1} (SemanticFoundations.md §5, example B): its tables as positions, the
/// scalar action S[s, v] = the position of s·v. A lookup at a computed pair is one `index_select` in the flattened
/// table at (i − 1)·columns + j. By hand (and by enumeration): with the true action every law holds; with 0·v = v
/// the distribution over scalar addition fails, at 12 of its 16 cases, first (k0, k0, v01), and so do the
/// coordinates, since c·e = e for both scalars makes the four combinations c₁ e₁ + c₂ e₂ one point.
pub const PLANE_FILE: &str = include_str!("../../../test/math/binary_plane.math");

/// The definition of the file with one model of it, whose data come from the run.
fn plane_alone() -> String {
    let text = &PLANE_FILE[PLANE_FILE.find("definition").unwrap()..];
    let definition = text.split("\nmodel ").next().unwrap();
    format!("{definition}\nmodel plane ≔ BinaryPlane solved by Direct\n")
}

fn run(engine: &str, table: &[f64], inverse: &[f64]) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let mut inputs = Inputs::default();
    let n = inverse.len();
    inputs.sets.insert("G".into(), (0..n).map(|k| format!("z{k}")).collect());
    let t = |shape: &[usize], data: &[f64]| TensorData::new(shape.to_vec(), data.to_vec()).unwrap();
    inputs.tensors.insert("M".into(), t(&[n, n], table));
    inputs.tensors.insert("p".into(), t(&[n], &(1..=n).map(|k| k as f64).collect::<Vec<_>>()));
    inputs.tensors.insert("e".into(), t(&[1], &[1.]));
    inputs.tensors.insert("v".into(), t(&[n, 1], inverse));
    inputs.tensors.insert("w".into(), t(&[1, n], inverse));
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap_or_else(|| panic!("engine {engine}"))
        .compile(&ir_of(&magma_alone()), &request)
        .and_then(|mut p| p.execute(&inputs, &RunBudget::new(60, 1 << 30)))
}

fn truth(out: &Outputs, name: &str) -> bool {
    let t = out.tensors.get(name).unwrap_or_else(|| panic!("no `{name}` in {:?}", out.tensors.keys()));
    assert_eq!(t.data.len(), 1, "{name} is one boolean: {t:?}");
    assert!(t.data[0] == 0.0 || t.data[0] == 1.0, "{name} is a boolean: {t:?}");
    t.data[0] == 1.0
}

/// The rows of `counterexamples`: (a, b, c) as positions, 1-based.
fn triples(out: &Outputs) -> Vec<[usize; 3]> {
    let t = &out.tensors["counterexamples"];
    if t.data.is_empty() {
        return Vec::new();
    }
    assert_eq!(t.shape.len(), 2, "{t:?}");
    assert_eq!(t.shape[1], 3, "{t:?}");
    t.data.chunks(3).map(|c| [c[0] as usize, c[1] as usize, c[2] as usize]).collect()
}

const Z3: [f64; 9] = [1., 2., 3., 2., 3., 1., 3., 1., 2.];
const INVERSES: [f64; 3] = [1., 3., 2.];

#[test]
fn addition_modulo_three_is_an_abelian_group() {
    for engine in ["MmsmReference", "MmsmCandle"] {
        let out = run(engine, &Z3, &INVERSES).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        for law in ["closed", "commutative", "associative", "identity", "inverses", "some_identity"] {
            assert!(truth(&out, law), "{engine}: {law}");
        }
        assert!(triples(&out).is_empty(), "{engine}: no counterexample");
    }
}

#[test]
fn one_changed_cell_breaks_associativity_at_four_triples() {
    let mut broken = Z3;
    broken[4] = 1.0; // z1 ⊕ z1 = z0
    for engine in ["MmsmReference", "MmsmCandle"] {
        let out = run(engine, &broken, &INVERSES).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert!(truth(&out, "closed") && truth(&out, "commutative"), "{engine}");
        assert!(!truth(&out, "associative"), "{engine}");
        // z1, z2 are positions 2, 3
        assert_eq!(triples(&out), vec![[2, 2, 3], [2, 3, 3], [3, 2, 2], [3, 3, 2]], "{engine}");
        // at (z1, z1, z2): (z1 ⊕ z1) ⊕ z2 = z0 ⊕ z2 = z2, z1 ⊕ (z1 ⊕ z2) = z1 ⊕ z0 = z1
        let left = |a: usize, b: usize| broken[(a - 1) * 3 + b - 1] as usize;
        assert_eq!((left(left(2, 2), 3), left(2, left(2, 3))), (3, 2));
    }
}

#[test]
fn the_left_projection_is_associative_and_nothing_more() {
    let projection = [1., 1., 1., 2., 2., 2., 3., 3., 3.];
    for engine in ["MmsmReference", "MmsmCandle"] {
        let out = run(engine, &projection, &INVERSES).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert!(truth(&out, "closed") && truth(&out, "associative"), "{engine}");
        assert!(!truth(&out, "commutative"), "{engine}");
        assert!(!truth(&out, "identity") && !truth(&out, "some_identity"), "{engine}: no two-sided identity");
    }
}

#[test]
fn a_result_outside_the_carrier_is_refused_before_it_is_looked_up() {
    let mut open = Z3;
    open[5] = 4.0; // z1 ⊕ z2 = a fourth element
    for engine in ["MmsmReference", "MmsmCandle"] {
        let e = run(engine, &open, &INVERSES).expect_err(engine);
        assert_eq!(e.code.as_deref(), Some("E014"), "{engine}: {}", e.message);
    }
}

const KA: [f64; 4] = [1., 2., 2., 1.];
const KM: [f64; 4] = [1., 1., 1., 2.];
const VA: [f64; 16] = [1., 2., 3., 4., 2., 1., 4., 3., 3., 4., 1., 2., 4., 3., 2., 1.];
const ACTION: [f64; 8] = [1., 1., 1., 1., 1., 2., 3., 4.];

fn plane(engine: &str, action: &[f64]) -> Outputs {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest { defaults: seed.parameter_defaults(), choices: seed.parameter_choices(), ..Default::default() };
    let t = |shape: &[usize], data: &[f64]| TensorData::new(shape.to_vec(), data.to_vec()).unwrap();
    let mut inputs = Inputs::default();
    for (name, shape, data) in [
        ("Ka", &[2, 2][..], &KA[..]),
        ("Km", &[2, 2], &KM),
        ("A", &[4, 4], &VA),
        ("S", &[2, 4], action),
        ("pK", &[2], &[1., 2.]),
        ("pV", &[4], &[1., 2., 3., 4.]),
        ("zero", &[1], &[1.]),
        ("one", &[1], &[2.]),
        ("e1", &[1], &[3.]),
        ("e2", &[1], &[2.]),
    ] {
        inputs.tensors.insert(name.into(), t(shape, data));
    }
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(&plane_alone()), &request)
        .and_then(|mut p| p.execute(&inputs, &RunBudget::new(60, 1 << 30)))
        .unwrap_or_else(|e| panic!("{engine}: {}", e.message))
}

const PLANE_LAWS: [&str; 8] = [
    "vector_distributive",
    "scalar_distributive",
    "compatible",
    "scalar_identity",
    "closed",
    "field_distributive",
    "zero_is_not_one",
    "unique_coordinates",
];

#[test]
fn the_binary_plane_is_a_vector_space_over_two_scalars() {
    for engine in ["MmsmReference", "MmsmCandle"] {
        let out = plane(engine, &ACTION);
        for law in PLANE_LAWS {
            assert!(truth(&out, law), "{engine}: {law}");
        }
        // the additive laws of the field and of the plane: one definition, two carriers
        let field = run(engine, &KA, &[1., 2.]).unwrap();
        let points = run(engine, &VA, &[1., 2., 3., 4.]).unwrap();
        for law in ["closed", "commutative", "associative", "identity", "inverses"] {
            assert!(truth(&field, law) && truth(&points, law), "{engine}: {law}");
        }
        // multiplication in F₂: associative, commutative, 1 its identity (position 2)
        let times = run(engine, &KM, &[1., 2.]).unwrap();
        assert!(truth(&times, "associative") && truth(&times, "commutative") && truth(&times, "some_identity"), "{engine}");
    }
}

#[test]
fn zero_times_v_equal_to_v_breaks_the_scalar_distribution_and_the_coordinates() {
    let defective = [1., 2., 3., 4., 1., 2., 3., 4.];
    for engine in ["MmsmReference", "MmsmCandle"] {
        let out = plane(engine, &defective);
        for law in PLANE_LAWS {
            // c·e = e for both scalars, so the four combinations c₁ e₁ + c₂ e₂ are all e₁ + e₂: the coordinates fail too
            assert_eq!(truth(&out, law), !matches!(law, "scalar_distributive" | "unique_coordinates"), "{engine}: {law}");
        }
        let t = &out.tensors["scalar_counterexamples"];
        assert_eq!(t.shape, vec![12, 3], "{engine}: 12 of the 16 cases");
        assert_eq!(&t.data[..3], &[1., 1., 2.], "{engine}: first (k0, k0, v01)");
    }
}

/// The models of the two files, with the data of their `where`: the records alone carry the tables.
#[test]
fn the_models_of_the_files_carry_their_tables() {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let laws = |file: &str, model: &str| {
        let request = PlanRequest {
            model_id: Some(model.into()),
            defaults: seed.parameter_defaults(),
            choices: seed.parameter_choices(),
            ..Default::default()
        };
        ProviderRegistry::with_builtin_pure_rust()
            .get("MmsmReference")
            .unwrap()
            .compile(&ir_of(file), &request)
            .and_then(|mut p| p.execute(&Inputs::default(), &RunBudget::new(60, 1 << 30)))
            .unwrap_or_else(|e| panic!("{model}: {}", e.message))
    };
    let z3 = laws(MAGMA_FILE, "z3");
    assert!(["closed", "commutative", "associative", "identity", "inverses"].iter().all(|l| truth(&z3, l)));
    let broken = laws(MAGMA_FILE, "z3_broken");
    assert!(!truth(&broken, "associative") && truth(&broken, "commutative"));
    assert_eq!(triples(&broken)[0], [2, 2, 3]);
    let projection = laws(MAGMA_FILE, "left_projection");
    assert!(truth(&projection, "associative") && !truth(&projection, "commutative") && !truth(&projection, "some_identity"));
    let plane = laws(PLANE_FILE, "plane");
    assert!(PLANE_LAWS.iter().all(|l| truth(&plane, l)));
    let defective = laws(PLANE_FILE, "plane_defective");
    assert!(!truth(&defective, "scalar_distributive") && truth(&defective, "compatible"));
}
