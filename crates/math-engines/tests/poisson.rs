//! Poisson's equation on a line and on a square, by differences on finer and finer steps (docs/Verification.md, M10): the
//! distance from the known solution falls with the square of the step. The models are in `test/fixtures/poisson`.

#![cfg(feature = "faer")]

mod common;

use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, Outputs, PlanRequest, ProviderRegistry, RunBudget};

/// The grid of `n` steps on each of `axes` axes: the model solved on it.
fn solved(model: &str, axes: usize, n: usize) -> Outputs {
    let side = n - 1;
    let count = side.pow(axes as u32);
    let name = |i: usize| format!("n{i}");
    let (mut pairs, mut k) = (Vec::new(), Vec::new());
    for i in 0..count {
        pairs.push(vec![name(i), name(i)]);
        k.push(2.0 * axes as f64);
        let steps = [(i % side, 1), (i / side, side)];
        for (at, stride) in steps.into_iter().take(axes) {
            for other in [(at > 0).then(|| i - stride), (at + 1 < side).then(|| i + stride)]
                .into_iter()
                .flatten()
            {
                pairs.push(vec![name(i), name(other)]);
                k.push(-1.0);
            }
        }
    }
    let h = 1.0 / n as f64;
    let array = |data: Vec<f64>| TensorData {
        shape: vec![data.len()],
        data,
        imaginary: None,
    };
    let mut inputs = Inputs {
        sets: [("V".to_string(), (0..count).map(name).collect())].into(),
        tuples: [("E".to_string(), pairs)].into(),
        ..Default::default()
    };
    inputs.tensors.insert("K".into(), array(k));
    inputs.tensors.insert(
        "h".into(),
        TensorData {
            shape: vec![],
            data: vec![h],
            imaginary: None,
        },
    );
    for (axis, symbol) in ["x", "y"].into_iter().enumerate().take(axes) {
        let at = |i: usize| (i / side.pow(axis as u32) % side + 1) as f64 * h;
        inputs
            .tensors
            .insert(symbol.into(), array((0..count).map(at).collect()));
    }
    let request = PlanRequest {
        model_id: Some(model.to_string()),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmFaer")
        .unwrap()
        .compile(
            &ir_of(include_str!("../../../test/fixtures/poisson/poisson.math")),
            &request,
        )
        .and_then(|mut plan| plan.execute(&inputs, &RunBudget::new(60, 1 << 30)))
        .unwrap_or_else(|e| panic!("{model} {n}: {e}"))
}

fn falls_with_the_square_of_the_step(model: &str, axes: usize, steps: &[usize]) {
    let far: Vec<f64> = steps
        .iter()
        .map(|n| solved(model, axes, *n).tensors["far"].data[0])
        .collect();
    for (at, pair) in far.windows(2).enumerate() {
        let order = (pair[0] / pair[1]).log2();
        assert!(
            (order - 2.0).abs() < 0.05,
            "{model}, {} steps: {far:?}, order {order}",
            steps[at + 1]
        );
    }
}

#[test]
fn on_a_line() {
    // two steps, one node at x = 1/2: 2 u = h² f, by hand
    let u = solved("poisson_line", 1, 2).tensors["u"].data[0];
    assert!((u - 0.25 * 0.5 * 3.5 * 0.5f64.exp() / 2.0).abs() < 1e-15, "{u}");
    falls_with_the_square_of_the_step("poisson_line", 1, &[8, 16, 32, 64, 128, 256]);
}

#[test]
fn on_a_square() {
    falls_with_the_square_of_the_step("poisson_square", 2, &[8, 16, 32, 64]);
}
