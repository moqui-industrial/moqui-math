//! D9 (Language.md 8.3): a change of coordinates is run, not only stored. A point is moved, a free vector only
//! turned, an inverse brings both back, a product composes, and a model read back without its text runs the same.
//!
//! Expected by hand, with H = [0 −1 0 10; 1 0 0 20; 0 0 1 30; 0 0 0 1] (a quarter turn about z, then (10, 20, 30)):
//! - p = (1, 0, 0): T(p) = R p + t = (0, 1, 0) + (10, 20, 30) = (10, 21, 30); T⃗(p) = (0, 1, 0);
//! - the inverse is [Rᵀ −Rᵀt; 0 1] with −Rᵀt = −(20, −10, 30) = (−20, 10, −30): T⁻¹(10, 21, 30) = (1, 0, 0) and
//!   T⃗⁻¹(0, 1, 0) = (1, 0, 0);
//! - T(p + v) = T(p) + T⃗(v) for any p, v: with p = (1, 2, 3), v = (−1, 0, 2): (8, 20, 35) = (8, 21, 33) + (0, −1, 2);
//! - the composition of H with itself is a half turn and (−10, 30, 60): T∘T(1, 0, 0) = (−11, 30, 60);
//! - the identity moves nothing; a rotation of the plane by a quarter turn maps (1, 0) to (0, 1).
mod common;
use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

const H: &str = "[0 -1 0 10; 1 0 0 20; 0 0 1 30; 0 0 0 1]";

fn space(matrix: &str, body: &str) -> String {
    format!(
        "definition Frames : LinearAlgebra\n  let a, b, c be coordinate systems in ℝ³\n  let H = {matrix}\n  let p ∈ ℝ^3\n  let v ∈ ℝ^3\n  \
         let q ∈ ℝ^3\n  let w ∈ ℝ^3\n  let back ∈ ℝ^3\n  let turned ∈ ℝ^3\n  let both ∈ ℝ^3\n  let twice ∈ ℝ^3\n  T_{{a→b}} ≔ H\n{body}\
         \nmodel frames ≔ Frames solved by Direct\n"
    )
}

/// Applications and a composition: every engine of the plan runs them (products, sums, blocks, a reshape).
const APPLIED: &str = "  q ≔ T_{a→b}(p)\n  w ≔ T⃗_{a→b}(v)\n  both ≔ T_{a→b}(p + v)\n  T_{b→c} ≔ H\n  T_{a→c} ≔ T_{b→c} ∘ T_{a→b}\n  \
                       twice ≔ T_{a→c}(p)\n";
/// With the inverse, which a linear-algebra engine computes.
const BODY: &str = "  q ≔ T_{a→b}(p)\n  w ≔ T⃗_{a→b}(v)\n  T_{b→a} ≔ T_{a→b}⁻¹\n  back ≔ T_{b→a}(q)\n  turned ≔ lin(T_{b→a})(w)\n  \
                    both ≔ T_{a→b}(p + v)\n  T_{b→c} ≔ H\n  T_{a→c} ≔ T_{b→c} ∘ T_{a→b}\n  twice ≔ T_{a→c}(p)\n";

fn run_ir(engine: &str, ir: &MathIr, p: [f64; 3], v: [f64; 3]) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest { defaults: seed.parameter_defaults(), choices: seed.parameter_choices(), ..Default::default() };
    let mut inputs = Inputs::default();
    inputs.tensors.insert("p".into(), TensorData::new(vec![3], p.to_vec()).unwrap());
    inputs.tensors.insert("v".into(), TensorData::new(vec![3], v.to_vec()).unwrap());
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap_or_else(|| panic!("engine {engine}"))
        .compile(ir, &request)
        .and_then(|mut plan| plan.execute(&inputs, &RunBudget::new(60, 1 << 30)))
}

fn values(out: &Outputs, name: &str) -> Vec<f64> {
    out.tensors.get(name).unwrap_or_else(|| panic!("no `{name}` in {:?}", out.tensors.keys())).data.clone()
}

fn near(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12)
}

const ENGINES: [&str; 3] = ["MmsmReference", "MmsmFaer", "MmsmCandle"];
const INVERTING: [&str; 1] = ["MmsmFaer"];

#[test]
fn a_point_is_moved_a_vector_turned_and_a_composition_is_the_product() {
    let ir = ir_of(&space(H, APPLIED));
    for engine in ENGINES {
        let out = run_ir(engine, &ir, [1., 0., 0.], [1., 0., 0.]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert!(near(&values(&out, "q"), &[10., 21., 30.]), "{engine}: T(p) {:?}", values(&out, "q"));
        assert!(near(&values(&out, "w"), &[0., 1., 0.]), "{engine}: T⃗(v) {:?}", values(&out, "w"));
        assert!(near(&values(&out, "twice"), &[-11., 30., 60.]), "{engine}: T∘T(p) {:?}", values(&out, "twice"));
    }
}

#[test]
fn the_inverse_brings_the_point_and_the_vector_back() {
    let ir = ir_of(&space(H, BODY));
    for engine in INVERTING {
        let out = run_ir(engine, &ir, [1., 0., 0.], [1., 0., 0.]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert!(near(&values(&out, "back"), &[1., 0., 0.]), "{engine}: T⁻¹(T(p)) {:?}", values(&out, "back"));
        assert!(near(&values(&out, "turned"), &[1., 0., 0.]), "{engine}: T⃗⁻¹(T⃗(v)) {:?}", values(&out, "turned"));
    }
}

#[test]
fn a_point_plus_a_vector_moves_as_the_point_moved_plus_the_vector_turned() {
    let ir = ir_of(&space(H, APPLIED));
    for engine in ENGINES {
        let out = run_ir(engine, &ir, [1., 2., 3.], [-1., 0., 2.]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        let (q, w, both) = (values(&out, "q"), values(&out, "w"), values(&out, "both"));
        assert!(near(&q, &[8., 21., 33.]) && near(&w, &[0., -1., 2.]), "{engine}: {q:?} {w:?}");
        let sum: Vec<f64> = q.iter().zip(&w).map(|(x, y)| x + y).collect();
        assert!(near(&both, &sum) && near(&both, &[8., 20., 35.]), "{engine}: T(p + v) {both:?}, T(p) + T⃗(v) {sum:?}");
    }
}

#[test]
fn the_identity_moves_nothing() {
    let ir = ir_of(&space("[1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]", APPLIED));
    for engine in ENGINES {
        let out = run_ir(engine, &ir, [4., -5., 6.], [1., 2., 3.]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert!(near(&values(&out, "q"), &[4., -5., 6.]) && near(&values(&out, "w"), &[1., 2., 3.]), "{engine}");
        assert!(near(&values(&out, "twice"), &[4., -5., 6.]), "{engine}");
    }
}

#[test]
fn a_linear_change_of_the_plane_moves_points_and_vectors_alike() {
    let src = "definition Plane : LinearAlgebra\n  let a, b be coordinate systems in ℝ²\n  let R = [0 -1; 1 0]\n  let p ∈ ℝ^2\n  \
               let q ∈ ℝ^2\n  let w ∈ ℝ^2\n  T_{a→b} ≔ R\n  q ≔ T_{a→b}(p)\n  w ≔ T⃗_{a→b}(p)\n\nmodel plane ≔ Plane solved by Direct\n";
    let ir = ir_of(src);
    for engine in ENGINES {
        let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
        let request = PlanRequest { defaults: seed.parameter_defaults(), choices: seed.parameter_choices(), ..Default::default() };
        let mut inputs = Inputs::default();
        inputs.tensors.insert("p".into(), TensorData::new(vec![2], vec![1., 0.]).unwrap());
        let out = ProviderRegistry::with_builtin_pure_rust()
            .get(engine)
            .unwrap()
            .compile(&ir, &request)
            .and_then(|mut plan| plan.execute(&inputs, &RunBudget::new(60, 1 << 30)))
            .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert!(near(&values(&out, "q"), &[0., 1.]) && near(&values(&out, "w"), &[0., 1.]), "{engine}");
    }
}

#[test]
fn a_model_read_back_without_its_text_runs_the_same() {
    let ir = ir_of(&space(H, BODY));
    let stored = MathIr::from_seed_xml(&ir.to_seed_xml()).expect("the seed of the records alone");
    for engine in INVERTING {
        let a = run_ir(engine, &ir, [1., 2., 3.], [-1., 0., 2.]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        let b = run_ir(engine, &stored, [1., 2., 3.], [-1., 0., 2.]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        for name in ["q", "w", "back", "turned", "both", "twice"] {
            assert!(near(&values(&a, name), &values(&b, name)), "{engine}: {name}");
        }
    }
}

/// The matrix given by the run, not by the text: the run checks the form before anything uses it.
fn given(engine: &str, h: &[f64]) -> Result<Outputs, MathError> {
    let src = "definition Given : LinearAlgebra\n  let a, b be coordinate systems in ℝ³\n  let H ∈ ℝ^{4×4}\n  let p ∈ ℝ^3\n  \
               let q ∈ ℝ^3\n  T_{a→b} ≔ H\n  q ≔ T_{a→b}(p)\n\nmodel given ≔ Given solved by Direct\n";
    let ir = ir_of(src);
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest { defaults: seed.parameter_defaults(), choices: seed.parameter_choices(), ..Default::default() };
    let mut inputs = Inputs::default();
    inputs.tensors.insert("p".into(), TensorData::new(vec![3], vec![1., 0., 0.]).unwrap());
    inputs.tensors.insert("H".into(), TensorData::new(vec![4, 4], h.to_vec()).unwrap());
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir, &request)
        .and_then(|mut plan| plan.execute(&inputs, &RunBudget::new(60, 1 << 30)))
}

#[test]
fn a_homogeneous_matrix_given_by_the_run_ends_with_0_0_0_1_or_the_run_stops() {
    let good = [0., -1., 0., 10., 1., 0., 0., 20., 0., 0., 1., 30., 0., 0., 0., 1.];
    let mut bad = good;
    bad[14] = 0.5;
    for engine in ["MmsmReference", "MmsmFaer", "MmsmCandle"] {
        let out = given(engine, &good).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert!(near(&values(&out, "q"), &[10., 21., 30.]), "{engine}");
        let e = given(engine, &bad).expect_err(engine);
        assert_eq!(e.code, Some("E046"), "{engine}: {}", e.message);
        assert!(e.message.contains("(0, 0, 0.5, 1)"), "{engine}: {}", e.message);
    }
}

/// A7: a singular matrix given by the run is no change of coordinates: the run stops before anything uses it, on every
/// engine, before an inverse is tried (a singular matrix in the text is `M046`, math-lang frame_tests).
#[test]
fn a_singular_matrix_given_by_the_run_is_no_change_of_coordinates() {
    let src = "definition Singular : LinearAlgebra\n  let a, b be coordinate systems in ℝ²\n  let R ∈ ℝ^{2×2}\n  let p ∈ ℝ^2\n  \
               let q ∈ ℝ^2\n  T_{a→b} ≔ R\n  q ≔ T_{a→b}(p)\n\nmodel singular ≔ Singular solved by Direct\n";
    let ir = ir_of(src);
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest { defaults: seed.parameter_defaults(), choices: seed.parameter_choices(), ..Default::default() };
    let run = |engine: &str, r: [f64; 4]| {
        let mut inputs = Inputs::default();
        inputs.tensors.insert("p".into(), TensorData::new(vec![2], vec![1., 0.]).unwrap());
        inputs.tensors.insert("R".into(), TensorData::new(vec![2, 2], r.to_vec()).unwrap());
        ProviderRegistry::with_builtin_pure_rust()
            .get(engine)
            .unwrap()
            .compile(&ir, &request)
            .and_then(|mut plan| plan.execute(&inputs, &RunBudget::new(60, 1 << 30)))
    };
    for engine in ENGINES {
        let e = run(engine, [1., 2., 2., 4.]).expect_err(engine);
        assert_eq!(e.code, Some("E046"), "{engine}: {}", e.message);
        assert!(e.message.contains("cannot be undone"), "{engine}: {}", e.message);
        // an oblique frame runs: (1, 0) ↦ (1, 0) with R = [1 1; 0 1]
        let out = run(engine, [1., 1., 0., 1.]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert!(near(&values(&out, "q"), &[1., 0.]), "{engine}");
    }
}

/// A8: a model without an inverse, read back from its records alone, runs the same on all three engines.
#[test]
fn a_model_read_back_without_its_text_runs_the_same_on_every_engine() {
    let ir = ir_of(&space(H, APPLIED));
    let stored = MathIr::from_seed_xml(&ir.to_seed_xml()).expect("the seed of the records alone");
    for engine in ENGINES {
        let a = run_ir(engine, &ir, [1., 2., 3.], [-1., 0., 2.]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        let b = run_ir(engine, &stored, [1., 2., 3.], [-1., 0., 2.]).unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        for name in ["q", "w", "both", "twice"] {
            assert!(near(&values(&a, name), &values(&b, name)), "{engine}: {name}");
        }
        assert!(near(&values(&b, "q"), &[8., 21., 33.]), "{engine}: {:?}", values(&b, "q"));
    }
}

#[test]
fn a_change_of_four_dimensional_coordinates_moves_and_turns_in_r4() {
    // a quarter turn in the plane x1 x2 of ℝ⁴ and the translation (1, 2, 3, 4)
    let src = "definition Four : LinearAlgebra\n  let a, b be coordinate systems in ℝ^4\n  \
               let H = [0 -1 0 0 1; 1 0 0 0 2; 0 0 1 0 3; 0 0 0 1 4; 0 0 0 0 1]\n  let p ∈ ℝ^4\n  let q ∈ ℝ^4\n  \
               let w ∈ ℝ^4\n  T_{a→b} ≔ H\n  q ≔ T_{a→b}(p)\n  w ≔ T⃗_{a→b}(p)\n\nmodel four ≔ Four solved by Direct\n";
    let ir = ir_of(src);
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest { defaults: seed.parameter_defaults(), choices: seed.parameter_choices(), ..Default::default() };
    let mut inputs = Inputs::default();
    inputs.tensors.insert("p".into(), TensorData::new(vec![4], vec![1., 0., 0., 1.]).unwrap());
    for engine in ["MmsmReference", "MmsmFaer", "MmsmCandle"] {
        let out = ProviderRegistry::with_builtin_pure_rust()
            .get(engine)
            .unwrap()
            .compile(&ir, &request)
            .and_then(|mut plan| plan.execute(&inputs, &RunBudget::new(60, 1 << 30)))
            .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
        assert!(near(&values(&out, "q"), &[1., 3., 3., 5.]), "{engine}: {:?}", values(&out, "q"));
        assert!(near(&values(&out, "w"), &[0., 1., 0., 1.]), "{engine}: {:?}", values(&out, "w"));
    }
}
