"""The chart of x(t) = A e^(-z w t) cos(w sqrt(1 - z^2) t), z = 0.12, w = 4, A = 1, from docs/Usage.md (Charts)."""
import json
import math

z, w, a = 0.12, 4.0, 1.0
wd = w * math.sqrt(1 - z * z)
ts = [10 * i / 200 for i in range(201)]
spec = {
    "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
    "title": "Underdamped Harmonic Oscillator",
    "width": 600,
    "height": 400,
    "background": "transparent",
    "data": {"values": [{"x": t, "y": a * math.exp(-z * w * t) * math.cos(wd * t)} for t in ts]},
    "mark": {"type": "line", "tooltip": True, "strokeWidth": 2.0, "opacity": 1.0},
    "encoding": {
        "x": {"field": "x", "type": "quantitative", "title": "t (s)", "axis": {"grid": True, "tickCount": 5}},
        "y": {"field": "y", "type": "quantitative", "title": "x", "axis": {"grid": True, "tickCount": 5}},
    },
}
print(json.dumps(spec))
