# Vega-Lite fixtures

| File | Source |
| --- | --- |
| `v5.23.0.json` | The JSON schema of Vega-Lite 5.23.0, as published at `https://vega.github.io/schema/vega-lite/v5.23.0.json`; sha256 `1aeeda8aa44dcce60f6b6fb7d8b650487e3e389a8284a2040e590be9a4c7610e` |
| `LICENSE` | The license of Vega-Lite (BSD 3-Clause), from its repository at tag `v5.23.0` |
| `damped_oscillator.chart.json` | The chart of `test/math/damped_oscillator.math`, written by `damped_oscillator.py` from the closed form and the rules of `docs/Usage.md`, never from the component |

The schema is read by the tests only (`crates/math-engines/tests/charts.rs`), with no network access.
