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
    let values: Vec<Value> = samples.iter().map(|&(x, y)| json!({ "x": x, "y": y })).collect();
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

    #[test]
    fn damped_oscillator_vegalite_v5_output() {
        // 51 points of x(t) = e^{−t} cos 4t on [0, 10]
        let pts: Vec<(f64, f64)> = (0..=50)
            .map(|i| {
                let t = i as f64 / 5.0;
                (t, (-t).exp() * (4.0 * t).cos())
            })
            .collect();
        let spec = compile_vegalite_v5(
            "Underdamped Harmonic Oscillator",
            "t (s)",
            "x (m)",
            &pts,
            ChartMark::Line,
        );
        assert_eq!(spec["$schema"], "https://vega.github.io/schema/vega-lite/v5.json");
        assert_eq!(spec["mark"], "line");
        assert_eq!(spec["data"]["values"].as_array().unwrap().len(), 51);
    }
}
