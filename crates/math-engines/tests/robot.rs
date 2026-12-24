//! An arm of six joints, forward, inverse and forward again (docs/Verification.md, M10), against the closed solution of
//! its geometry: `test/fixtures/robot/six_axes.py`, numpy alone.

#![cfg(all(feature = "faer", feature = "argmin"))]

mod common;

use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use serde_json::Value;
use std::path::Path;

const TEXT: &str = include_str!("../../../test/fixtures/robot/six_axes.math");

fn oracle() -> Value {
    serde_json::from_str(include_str!("../../../test/fixtures/robot/six_axes.json")).unwrap()
}

fn array(v: &Value) -> TensorData {
    let (mut shape, mut at) = (Vec::new(), v);
    while let Some(list) = at.as_array() {
        shape.push(list.len());
        at = &list[0];
    }
    fn flat(v: &Value, out: &mut Vec<f64>) {
        match v.as_array() {
            Some(list) => list.iter().for_each(|v| flat(v, out)),
            None => out.push(v.as_f64().unwrap()),
        }
    }
    let mut data = Vec::new();
    flat(v, &mut data);
    TensorData::new(shape, data).unwrap()
}

struct Arm {
    ir: MathIr,
    request: PlanRequest,
    given: Inputs,
    limits: [TensorData; 2],
}

impl Arm {
    fn new(text: &str) -> Self {
        let seed =
            SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
        let o = oracle();
        let mut given = Inputs::default();
        for (i, screw) in o["screws"].as_array().unwrap().iter().enumerate() {
            given.tensors.insert(format!("S_{}", i + 1), array(screw));
        }
        given.tensors.insert("H".into(), array(&o["home"]));
        let limits = [array(&o["lower"]), array(&o["upper"])];
        let request = PlanRequest {
            defaults: seed.parameter_defaults(),
            choices: seed.parameter_choices(),
            ..Default::default()
        };
        Self {
            ir: ir_of(text),
            request,
            given,
            limits,
        }
    }

    fn run(&self, (model, engine): (&str, &str), given: &[(&str, &TensorData)]) -> Result<Outputs, MathError> {
        let mut inputs = self.given.clone();
        inputs
            .tensors
            .extend(given.iter().map(|(k, v)| (k.to_string(), (*v).clone())));
        let request = PlanRequest {
            model_id: Some(model.into()),
            ..self.request.clone()
        };
        ProviderRegistry::with_builtin_pure_rust()
            .get(engine)
            .unwrap()
            .compile(&self.ir, &request)?
            .execute(&inputs, &RunBudget::new(60, 1 << 30))
    }

    fn forward(&self, q: &TensorData) -> Outputs {
        self.run(
            ("arm_forward", "MmsmFaer"),
            &[("q", q), ("lower", &self.limits[0]), ("upper", &self.limits[1])],
        )
        .unwrap()
    }

    /// The joints for `pose` from `start`, with the objective that is left.
    fn inverse(&self, model: &str, pose: &TensorData, start: &TensorData) -> (TensorData, f64, Outputs) {
        let out = self
            .run((model, "MmsmArgmin"), &[("T", pose), ("start", start)])
            .unwrap();
        let q = start
            .data
            .iter()
            .zip(&out.tensors["p"].data)
            .map(|(a, b)| a + b)
            .collect();
        (
            TensorData::new(vec![6], q).unwrap(),
            out.tensors["objective"].data[0],
            out,
        )
    }
}

/// The joint vectors that reach the pose of `case`, each with 1 when it is within the limits of the joints.
fn solutions(case: &Value) -> Vec<(TensorData, f64)> {
    let inside = array(&case["inside"]).data;
    case["solutions"]
        .as_array()
        .unwrap()
        .iter()
        .map(array)
        .zip(inside)
        .collect()
}

/// A start away from `q` by `by` radians at most.
fn near(q: &TensorData, by: f64) -> TensorData {
    let moved = q.data.iter().enumerate().map(|(i, x)| x + by * [1.0, -1.0, 0.5][i % 3]);
    TensorData::new(vec![6], moved.collect()).unwrap()
}

fn far(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) })
}

#[test]
fn forward() {
    let (o, arm) = (oracle(), Arm::new(TEXT));
    for case in o["cases"].as_array().unwrap() {
        let out = arm.forward(&array(&case["q"]));
        assert!(far(&out.tensors["T"].data, &array(&case["pose"]).data) < 1e-14);
        assert_eq!(out.tensors["r"].data, [6.0]);
        // every joint vector of the closed solution puts the hand in the same place
        for (q, inside) in solutions(case) {
            let out = arm.forward(&q);
            assert!(far(&out.tensors["T"].data, &array(&case["pose"]).data) < 1e-13);
            assert_eq!(out.tensors["inside"].data, [inside], "{q:?}");
        }
    }
    for (name, at) in o["singular"].as_object().unwrap() {
        let out = arm.forward(&array(&at["q"]));
        assert!(far(&out.tensors["T"].data, &array(&at["pose"]).data) < 1e-14, "{name}");
        assert_eq!(out.tensors["r"].data[0], at["rank"].as_f64().unwrap(), "{name}");
    }
}

/// One pose is reached by four or eight joint vectors: the search finds the one it begins near to, each of them.
#[test]
fn every_solution_of_the_inverse() {
    let (o, arm) = (oracle(), Arm::new(TEXT));
    let mut found = 0;
    for case in o["cases"].as_array().unwrap() {
        let pose = array(&case["pose"]);
        for (wanted, inside) in solutions(case) {
            let (q, left, out) = arm.inverse("arm_inverse", &pose, &near(&wanted, 0.1));
            assert_eq!(out.status.as_deref(), Some("Solved"), "{:?}", out.messages);
            assert!(
                left < 1e-20 && far(&q.data, &wanted.data) < 1e-9,
                "{q:?} {wanted:?} {left}"
            );
            let again = arm.forward(&q);
            assert!(far(&again.tensors["T"].data, &pose.data) < 1e-10);
            assert_eq!(again.tensors["inside"].data, [inside]);
            found += 1;
        }
    }
    assert_eq!(found, 28);
}

/// At a singular place the joints are not the only ones, or only just, and the pose is reached all the same.
#[test]
fn the_inverse_at_singular_places() {
    let (o, arm) = (oracle(), Arm::new(TEXT));
    for (name, at) in o["singular"].as_object().unwrap() {
        let (pose, wanted) = (array(&at["pose"]), array(&at["q"]));
        let (q, left, out) = arm.inverse("arm_inverse_near_singular", &pose, &near(&wanted, 0.2));
        assert!(left < 1e-20, "{name}: {left} {:?}", out.messages);
        assert!(far(&arm.forward(&q).tensors["T"].data, &pose.data) < 1e-10, "{name}");
        if name == "wrist" {
            // axes 4 and 6 are one: only the sum of the two joints is known
            assert!(far(&q.data, &wanted.data) > 0.01, "{q:?}");
        }
    }
}

/// A place beyond the arm: the objective keeps the distance, which says that it was not reached.
#[test]
fn a_place_out_of_reach() {
    let (o, arm) = (oracle(), Arm::new(TEXT));
    let (pose, start) = (array(&o["outOfReach"]), array(&o["cases"][0]["q"]));
    let (_, left, out) = arm.inverse("arm_inverse_near_singular", &pose, &start);
    assert!(
        left > (3.0 - o["reach"].as_f64().unwrap()).powi(2),
        "{left} {:?}",
        out.messages
    );
}
