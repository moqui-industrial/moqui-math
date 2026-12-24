//! Arms whose inverse is written in closed form (docs/Verification.md, M10): two axes in a plane, and six axes with a
//! spherical wrist against the Denavit and Hartenberg matrices of `test/fixtures/robot/wrist.py`.

mod common;

use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathProvider, PlanRequest, ReferenceProvider, RunBudget};
use math_ir::MathIr;
use serde_json::Value;
use std::f64::consts::FRAC_PI_2;

const AXES: [&str; 6] = ["q0", "q1", "q2", "q3", "q4", "q5"];
const PLACE: [&str; 12] = ["x", "y", "z", "nx", "ny", "nz", "ox", "oy", "oz", "hx", "hy", "hz"];

/// The values of `outputs` with `given` in place of what the model states.
fn run(ir: &MathIr, given: &[(&str, f64)], outputs: &[&str]) -> Vec<f64> {
    let request = PlanRequest {
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    };
    let mut inputs = Inputs::default();
    for (name, value) in given {
        inputs
            .tensors
            .insert(name.to_string(), TensorData::new(vec![], vec![*value]).unwrap());
    }
    let out = ReferenceProvider
        .compile(ir, &request)
        .unwrap()
        .execute(&inputs, &RunBudget::new(60, 1 << 30))
        .unwrap();
    outputs.iter().map(|o| out.tensors[*o].data[0]).collect()
}

fn far(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) })
}

#[test]
fn two_axes_reach_the_target_with_either_elbow() {
    let forward = ir_of(include_str!("../../../test/fixtures/robot/two_axes_forward.math"));
    let inverse = ir_of(include_str!("../../../test/fixtures/robot/two_axes_inverse.math"));
    // links of 2 and 1 at a right angle: the tip is at (2, 1)
    assert!(far(&run(&forward, &[], &["x", "y"]), &[2.0, 1.0]) < 1e-12);
    // inside, second quadrant, the two radii where the solutions meet, too near and too far
    for (x, y, miss) in [
        (2., 1., 0.),
        (-1., 2., 0.),
        (3., 0., 0.),
        (1., 0., 0.),
        (0.5, 0., 0.5),
        (4., 0., 1.),
    ] {
        for branch in [1.0, -1.0] {
            let found = run(&inverse, &[("x", x), ("y", y), ("branch", branch)], &["q", "r", "miss"]);
            assert!((found[2] - miss).abs() < 1e-12, "({x}, {y}): {found:?}");
            if y != 0.0 {
                // x² + y² = 5 = 2² + 1²: a right angle, to the side that was asked
                assert!((found[1] - branch * FRAC_PI_2).abs() < 1e-12);
            }
            let tip = run(&forward, &[("q", found[0]), ("r", found[1])], &["x", "y"]);
            let error = (tip[0] - x).hypot(tip[1] - y);
            assert!((error - miss).abs() < 1e-12, "({x}, {y}), branch {branch}: {error}");
        }
    }
}

#[test]
fn a_spherical_wrist_is_placed_and_every_branch_puts_it_back() {
    let forward = ir_of(include_str!("../../../test/fixtures/robot/wrist_forward.math"));
    let inverse = ir_of(include_str!("../../../test/fixtures/robot/wrist_inverse.math"));
    let oracle: Value = serde_json::from_str(include_str!("../../../test/fixtures/robot/wrist.json")).unwrap();
    let numbers = |v: &Value| {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let named =
        |names: &[&'static str], values: &[f64]| names.iter().copied().zip(values.iter().copied()).collect::<Vec<_>>();
    let cases = oracle["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        let (q, place) = (numbers(&case["q"]), numbers(&case["place"]));
        let error = far(&run(&forward, &named(&AXES, &q), &PLACE), &place);
        assert!(error < 1e-9, "{q:?}: {error}");
    }
    // the defaults of the inverse are the second case
    assert!(far(&run(&inverse, &[], &AXES), &numbers(&cases[1]["q"])) < 1e-9);
    // a general place, and one where the fourth and the sixth axis are in line
    for (case, in_line) in [(&cases[2], false), (&cases[3], true)] {
        let place = numbers(&case["place"]);
        let mut solutions: Vec<Vec<f64>> = Vec::new();
        let mut aligned = false;
        for branch in 0..8 {
            let mut given = named(&PLACE, &place);
            for (bit, name) in ["shoulder", "elbow", "wrist"].into_iter().enumerate() {
                given.push((name, if branch & (1 << bit) == 0 { 1.0 } else { -1.0 }));
            }
            let mut outputs = AXES.to_vec();
            outputs.extend(["radial", "cosine", "sine"]);
            let found = run(&inverse, &given, &outputs);
            let error = far(&run(&forward, &named(&AXES, &found[..6]), &PLACE), &place);
            assert!(error < 1e-9, "branch {branch}: {error}");
            assert!(
                found[6] >= 0.0 && found[7].abs() <= 1.0,
                "branch {branch} is out of reach: {found:?}"
            );
            // where the axes are in line the fourth joint is put at 0
            if found[8] < 1e-12 {
                assert_eq!(found[3], 0.0);
            }
            // a solution is the joints modulo a full turn
            let turn = |d: f64| (d - (d / 360.0).round() * 360.0).abs();
            if !solutions
                .iter()
                .any(|s| s.iter().zip(&found).all(|(a, b)| turn(a - b) < 1e-6))
            {
                solutions.push(found[..6].to_vec());
            }
            aligned |= found[8] < 1e-12;
        }
        assert_eq!(aligned, in_line);
        if !in_line {
            assert_eq!(solutions.len(), 8);
            let q = numbers(&case["q"]);
            assert!(
                solutions
                    .iter()
                    .any(|s| s.iter().zip(&q).all(|(a, b)| (a - b).abs() < 1e-9)),
                "{solutions:?}"
            );
        }
    }
}
