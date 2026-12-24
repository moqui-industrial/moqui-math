//! Digital filters (Language.md 8.4) against scipy 1.18.1 (`test/fixtures/filters`), and small cases by hand.
#![cfg(feature = "signal")]

mod common;

use common::ir_of;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use serde_json::Value;
use std::path::Path;

fn oracle() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/fixtures/filters/filters.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        other => vec![other.as_f64().unwrap()],
    }
}

fn run(body: &str, out: &[&str]) -> Result<Outputs, MathError> {
    let text = format!("definition D : LinearAlgebra, Analysis\n  {body}\nmodel d ≔ D\n");
    let ir = ir_of(&text);
    let request = PlanRequest {
        model_id: Some("d".into()),
        outputs: out.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmReference")
        .unwrap()
        .compile(&ir, &request)?
        .execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
}

fn vector(v: &Value) -> String {
    let items: Vec<String> = flat(v).iter().map(|x| format!("{x:?}")).collect();
    format!("({})", items.join(", "))
}

/// The largest distance of two lists, of one length.
fn apart(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| if a == b || (a.is_nan() && b.is_nan()) { 0.0 } else { (a - b).abs() }).fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) })
}

/// The response, the signal once through the filter and there and back, against those of scipy.
#[allow(clippy::neg_cmp_op_on_partial_ord)] // a NaN is not within the tolerance
fn compare(o: &Value, case: &Value, design: &str, tolerance: f64) -> Option<String> {
    let body = format!(
        "let x = {}\n  s ≔ {design}\n  H ≔ freqz(s, {}; rate = {})\n  y ≔ filter(s, x)\n  z ≔ filtfilt(s, x)",
        vector(&o["x"]),
        vector(&o["at"]),
        o["rate"]
    );
    let out = run(&body, &["s", "H", "y", "z"]).unwrap_or_else(|e| panic!("{design}: {e}"));
    let h = &out.tensors["H"];
    let parts: Vec<f64> = h
        .data
        .iter()
        .zip(h.imaginary.as_ref().unwrap())
        .flat_map(|(a, b)| [*a, *b])
        .collect();
    let d = [
        apart(&parts, &flat(&case["response"])),
        apart(&out.tensors["y"].data, &flat(&case["once"])),
        apart(&out.tensors["z"].data, &flat(&case["twice"])),
    ];
    if let Some(n) = case["sections"].as_u64() {
        assert_eq!(out.tensors["s"].shape, [n as usize, 6], "{design}");
    }
    d.iter().any(|d| !(*d <= tolerance)).then(|| format!("{design}: {d:?}"))
}

#[test]
fn the_filters_are_those_of_scipy() {
    let o = oracle();
    let mut wrong = Vec::new();
    for case in o["iir"].as_array().unwrap() {
        let edges = flat(&case["edges"]);
        let shown: Vec<String> = edges.iter().map(f64::to_string).collect();
        let ripple = if case["family"] == "cheby1" {
            ", ripple = 0.8"
        } else {
            ""
        };
        let design = format!(
            "{}({}, {}; rate = {}, kind = {}{ripple})",
            case["family"].as_str().unwrap(),
            case["order"],
            shown.join(", "),
            o["rate"],
            case["kind"]
        );
        // at 1/4000 of the rate the poles stand so near to 1 that scipy too keeps few digits
        wrong.extend(compare(&o, case, &design, if edges[0] < 0.1 { 1e-6 } else { 1e-9 }));
    }
    for case in o["fir"].as_array().unwrap() {
        let shown: Vec<String> = flat(&case["edges"]).iter().map(f64::to_string).collect();
        let design = format!(
            "firwin({}, {}; rate = {}, kind = {}, window = {})",
            case["taps"],
            shown.join(", "),
            o["rate"],
            case["kind"],
            case["window"]
        );
        wrong.extend(compare(&o, case, &design, 1e-12));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn small_filters_by_hand() {
    // Butterworth of order 1 at a quarter of the rate: s = (z − 1)/(z + 1), H = 1/(1 + s) = (1 + z⁻¹)/2
    let out = run(
        "s ≔ butter(1, 25; rate = 100)\n  y ≔ filter(s, (1, 0, 0, 2))\n  h ≔ filter((0.5, 0.25), [4 0 8; 0 4 4])\n  H ≔ freqz(s, 25; rate = 100)\n  g ≔ |H|²",
        &["s", "y", "h", "g"],
    )
    .unwrap();
    assert!(apart(&out.tensors["s"].data, &[0.5, 0.5, 0.0, 1.0, 0.0, 0.0]) < 1e-15);
    assert!(apart(&out.tensors["y"].data, &[0.5, 0.5, 0.0, 1.0]) < 1e-15);
    // each row is a signal
    assert_eq!(out.tensors["h"].shape, [2, 3]);
    assert!(apart(&out.tensors["h"].data, &[2.0, 1.0, 4.0, 0.0, 2.0, 3.0]) < 1e-15);
    assert!((out.tensors["g"].data[0] - 0.5).abs() < 1e-15);
}

#[test]
fn a_kind_left_out_is_that_of_its_frequencies() {
    let of = |design: &str| run(&format!("r ≔ {design}"), &["r"]).unwrap().tensors["r"].data.clone();
    assert_eq!(
        of("butter(3, 10; rate = 100)"),
        of("butter(3, 10; rate = 100, kind = \"lowpass\")")
    );
    assert_eq!(
        of("firwin(9, 10, 20; rate = 100)"),
        of("firwin(9, 10, 20; rate = 100, kind = \"bandpass\")")
    );
}

#[test]
fn a_derivative_goes_through_a_filter() {
    // f(k) = k² ‖filter(s, x)‖², so f'(3) = 6 ‖filter(s, x)‖²
    let body = "let x = (1, 2, −1, 0.5, 3, 1)\n  let k ∈ ℝ\n  s ≔ butter(2, 10; rate = 100)\n  f(k) ≔ ‖filter(s, k x)‖²\n  r ≔ f'(3)\n  \
        q ≔ 6 ‖filter(s, x)‖²";
    let out = run(body, &["r", "q"]).unwrap();
    let (r, q) = (out.tensors["r"].data[0], out.tensors["q"].data[0]);
    assert!((r - q).abs() < 1e-12 * q, "{r} {q}");
}

#[test]
fn what_is_no_filter_is_an_error() {
    for (body, said) in [
        ("butter(25, 10; rate = 100)", "from 1 to 24"),
        ("butter(2.5, 10; rate = 100)", "from 1 to 24"),
        ("butter(2, 50; rate = 100)", "not between 0 and 50"),
        ("butter(2, 0; rate = 100)", "not between 0 and 50"),
        ("butter(2, 10; rate = 0)", "is not a number above 0"),
        ("butter(2, 20, 10; rate = 100)", "the band from 20 to 10 is empty"),
        ("cheby1(2, 10; rate = 100, ripple = 0)", "decibel above 0"),
        ("firwin(10, 10; rate = 100, kind = \"highpass\")", "an even number"),
        ("filtfilt((1, 1), (1, 2, 3, 4, 5, 6))", "takes more than 6"),
        ("filter([1 0 0 2 0 0], (1, 2))", "is not 1"),
    ] {
        let e = run(&format!("r ≔ {body}"), &["r"]).unwrap_err();
        assert_eq!(e.code, Some("E014"), "{body}: {e}");
        assert!(e.to_string().contains(said), "{body}: {e}");
    }
}
