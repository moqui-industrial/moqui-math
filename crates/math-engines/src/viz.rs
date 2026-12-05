//! Minimal Vega-Lite v5 compiler for `ApproximatedFunctionSample` (`T9.5`).

use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChartMark {
    Line,
    Point,
}

/// Emits a deterministic Vega-Lite v5 JSON specification for `(x, y)` samples.
pub fn compile_vegalite_v5(
    title: &str,
    x_label: &str,
    y_label: &str,
    samples: &[(f64, f64)],
    mark: ChartMark,
) -> Value {
    let values: Vec<Value> = samples
        .iter()
        .map(|&(x, y)| json!({ "x": x, "y": y }))
        .collect();
    let mark_str = match mark {
        ChartMark::Line => "line",
        ChartMark::Point => "point",
    };
    json!({
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "title": title,
        "mark": mark_str,
        "data": { "values": values },
        "encoding": {
            "x": { "field": "x", "type": "quantitative", "title": x_label },
            "y": { "field": "y", "type": "quantitative", "title": y_label }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ode_provider::integrate_rk4;

    #[test]
    fn damped_oscillator_vegalite_v5_output() {
        let zeta = 0.12_f64;
        let omega_n = 4.0_f64;
        let trace = integrate_rk4(0.0, 10.0, &[1.0, -zeta * omega_n], 50, |_t, y| {
            vec![y[1], -2.0 * zeta * omega_n * y[1] - omega_n * omega_n * y[0]]
        });
        let pts: Vec<(f64, f64)> = trace.into_iter().map(|(t, y)| (t, y[0])).collect();
        let spec = compile_vegalite_v5(
            "Underdamped Harmonic Oscillator",
            "t (s)",
            "x (m)",
            &pts,
            ChartMark::Line,
        );
        assert_eq!(
            spec["$schema"],
            "https://vega.github.io/schema/vega-lite/v5.json"
        );
        assert_eq!(spec["mark"], "line");
        assert_eq!(spec["data"]["values"].as_array().unwrap().len(), 51);
    }
}
