//! Charts (docs/Usage.md): what each kind of symbol is drawn as, and the specifications against the Vega-Lite v5 schema.

mod common;
use common::{corpus, ir_of};
use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use math_engines::viz::{Cell, Chart, CurvePlan, Layers, Points, layers_table, table};
use math_engines::{Inputs, MathError, Plan, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::Vocabulary;
use math_lang::vocab::seed::SeedVocabulary;
use serde_json::Value;
use std::path::{Path, PathBuf};

fn component() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> Value {
    let text = std::fs::read_to_string(component().join("test/fixtures/vega-lite").join(name)).expect("fixture");
    serde_json::from_str(&text).expect("json")
}

/// The published schema. Its references hold characters that are not of a URI (`#/definitions/Dict<(string|null)>`):
/// they are percent-encoded here, and resolve to the same definitions.
fn schema() -> jsonschema::Validator {
    fn encode(v: &mut Value) {
        match v {
            Value::Object(m) => m.iter_mut().for_each(|(k, v)| match v {
                Value::String(s) if k == "$ref" => {
                    *s = s
                        .chars()
                        .map(|c| match c {
                            '#' | '/' | '-' | '_' | '.' => c.to_string(),
                            c if c.is_ascii_alphanumeric() => c.to_string(),
                            c => c.to_string().bytes().map(|b| format!("%{b:02X}")).collect(),
                        })
                        .collect();
                }
                _ => encode(v),
            }),
            Value::Array(l) => l.iter_mut().for_each(encode),
            _ => {}
        }
    }
    let mut schema = fixture("v5.23.0.json");
    encode(&mut schema);
    jsonschema::validator_for(&schema).expect("schema")
}

type Given<'a> = &'a [(&'a str, Vec<f64>)];

/// `chart` with each input of six numbers as a matrix 2 × 3.
fn shaped(src: &str, name: &str, given: Given<'_>) -> Result<(Chart, Points, Value), MathError> {
    charted(src, "MmsmReference", name, given, |n| {
        if n == 6 { vec![2, 3] } else { vec![n] }
    })
}

fn chart(src: &str, engine: &str, name: &str, given: Given<'_>) -> Result<(Chart, Points, Value), MathError> {
    charted(src, engine, name, given, |n| vec![n])
}

/// The chart of a symbol with its points and its specification, as `run#MathModel` makes them.
fn charted(
    src: &str,
    engine: &str,
    name: &str,
    given: Given<'_>,
    shape: fn(usize) -> Vec<usize>,
) -> Result<(Chart, Points, Value), MathError> {
    let ir = ir_of(src);
    let seed = SeedVocabulary::load_from_component_dir(&component()).expect("seed vocabulary");
    let mut inputs = Inputs::default();
    for (n, data) in given {
        let t = TensorData::new(shape(data.len()), data.clone()).unwrap();
        inputs.tensors.insert(n.to_string(), t);
    }
    let mut view = ModelView::new(&ir, None)?;
    view.bind_inputs(&inputs)?;
    let chart = Chart::of(&view, name)?;
    let request = PlanRequest {
        outputs: chart.needs(),
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let budget = RunBudget::new(60, 1 << 30);
    let out = match chart.is_function() {
        true => CurvePlan {
            ir: ir.clone(),
            request,
            charts: vec![chart.clone()],
        }
        .execute(&inputs, &budget)?,
        false => ProviderRegistry::with_builtin_pure_rust()
            .get(engine)
            .expect("engine")
            .compile(&ir, &request)?
            .execute(&inputs, &budget)?,
    };
    let points = chart.points(&out)?;
    let unit = |id: &str| (id == "TF_s").then(|| "s".to_string());
    let spec = chart.specification(&points, &unit, &|id| {
        seed.parameter_def(id).and_then(|d| d.default_value.clone())
    });
    let schema = schema();
    let problems: Vec<String> = schema.iter_errors(&spec).map(|e| e.to_string()).collect();
    assert!(problems.is_empty(), "{name}: {problems:?}");
    keep(name, &spec);
    Ok((chart, points, spec))
}

/// With `MATH_CHART_DUMP=<directory>` each specification is written there as `<test>-<symbol>.json`, to be looked at in
/// a Vega-Lite viewer; without it nothing is written.
fn keep(name: &str, spec: &Value) {
    if let Ok(dir) = std::env::var("MATH_CHART_DUMP") {
        let test = std::thread::current().name().unwrap_or("test").replace("::", "-");
        let file = PathBuf::from(dir).join(format!("{test}-{}.json", name.replace([',', ' '], "")));
        std::fs::write(file, serde_json::to_string_pretty(spec).unwrap()).expect("chart file");
    }
}

fn line(points: &Points) -> &[(f64, f64)] {
    match points {
        Points::Line(p) => p,
        _ => panic!("a line: {points:?}"),
    }
}

fn cells(points: &Points) -> &[Cell] {
    match points {
        Points::Cells { cells, .. } => cells,
        _ => panic!("cells: {points:?}"),
    }
}

fn refused(body: &str, name: &str, given: Given<'_>) -> String {
    let src = format!("definition D \"charts\" : LinearAlgebra, Analysis\n{body}\nmodel m ≔ D solved by Direct\n");
    chart(&src, "MmsmReference", name, given)
        .expect_err("refused")
        .to_string()
}

/// `got` equal to `want`, its numbers within 1e-12.
fn same(got: &Value, want: &Value, at: &str) {
    match (got, want) {
        (Value::Number(g), Value::Number(w)) => {
            let (g, w) = (g.as_f64().unwrap(), w.as_f64().unwrap());
            assert!((g - w).abs() <= 1e-12, "{at}: {g} and {w}");
        }
        (Value::Array(g), Value::Array(w)) => {
            assert_eq!(g.len(), w.len(), "{at}");
            g.iter()
                .zip(w)
                .enumerate()
                .for_each(|(i, (g, w))| same(g, w, &format!("{at}[{i}]")));
        }
        (Value::Object(g), Value::Object(w)) => {
            let keys = |m: &serde_json::Map<String, Value>| {
                let mut k: Vec<String> = m.keys().cloned().collect();
                k.sort();
                k
            };
            assert_eq!(keys(g), keys(w), "{at}");
            g.iter().for_each(|(k, v)| same(v, &w[k], &format!("{at}.{k}")));
        }
        _ => assert_eq!(got, want, "{at}"),
    }
}

#[test]
fn the_damped_oscillator_is_the_one_of_the_independent_script() {
    let (_, _, spec) = chart(&corpus("damped_oscillator.math"), "MmsmFaer", "x", &[]).unwrap();
    same(&spec, &fixture("damped_oscillator.chart.json"), "chart");
}

#[test]
fn the_schema_refuses_what_is_not_a_chart() {
    let schema = schema();
    let mut spec = fixture("damped_oscillator.chart.json");
    assert!(schema.is_valid(&spec));
    spec["mark"]["type"] = "lines".into();
    assert!(!schema.is_valid(&spec));
}

#[test]
fn a_function_over_given_points_in_their_order() {
    let src = "definition D \"charts\" : LinearAlgebra, Analysis\n  let x, s ∈ ℝ\n  let a ∈ ℝ\n  g(s) ≔ a s²\n  f(x) ≔ g(x) + ∫_0^x s ds + 1/x\nmodel m ≔ D solved by Direct\n  where a = 2\n";
    let (c, points, spec) = chart(src, "MmsmReference", "f", &[("x", vec![2.0, 0.0, 1.0])]).unwrap();
    // 2 x² + x²/2 + 1/x
    assert_eq!(line(&points)[0], (2.0, 10.5));
    assert_eq!(line(&points)[2], (1.0, 3.5));
    assert!(spec["data"]["values"][1]["y"].is_null());
    assert_eq!(
        (c.x.name.as_str(), spec["encoding"]["x"]["title"].as_str()),
        ("x", Some("x"))
    );
    // the stored table leaves the pole out
    let t = table(&points);
    assert_eq!((t.shape, t.data), (vec![2, 2], vec![2.0, 10.5, 1.0, 3.5]));
}

#[test]
fn a_state_over_the_samples_of_t() {
    let src = "definition D \"Decay\" : ODEs, Analysis\n  let t ∈ [0, 2] s\n  let y ∈ ℝ\n  ẏ = −y\nmodel m ≔ D solved by OdeRungeKutta\n  starting from y = 1\n";
    let (_, points, spec) = chart(src, "MmsmDiffsol", "y", &[]).unwrap();
    assert_eq!(line(&points).len(), 101);
    assert!(line(&points).iter().all(|(t, y)| (y - (-t).exp()).abs() < 1e-6));
    assert_eq!(spec["encoding"]["x"]["title"], "t (s)");
    assert_eq!(spec["mark"]["type"], "line");
}

#[test]
fn the_elements_of_a_vector_by_the_names_of_its_set() {
    let src = "definition D \"Stock\" : LinearAlgebra, Analysis\n  let J = {wood, iron, clay}\n  let c ∈ ℝ^{J}\n  let u ∈ ℝ^{2}\n  d ≔ 2 c\n  w ≔ 3 u\nmodel m ≔ D solved by Direct\n";
    let c = ("c", vec![3.0, 1.0, 2.0]);
    let u = ("u", vec![1.0, 5.0]);
    for (name, want) in [("c", [3.0, 1.0, 2.0]), ("d", [6.0, 2.0, 4.0])] {
        let (_, _, spec) = chart(src, "MmsmReference", name, &[c.clone(), u.clone()]).unwrap();
        let values = spec["data"]["values"].as_array().unwrap();
        let names: Vec<&str> = values.iter().map(|v| v["x"].as_str().unwrap_or("?")).collect();
        assert_eq!(names, ["wood", "iron", "clay"], "{name}");
        assert_eq!(
            values.iter().map(|v| v["y"].as_f64().unwrap()).collect::<Vec<_>>(),
            want
        );
        assert_eq!(
            (&spec["mark"]["type"], &spec["encoding"]["x"]["title"]),
            (&"point".into(), &"J".into())
        );
        assert!(spec["encoding"]["x"]["sort"].is_null());
    }
    let (_, _, spec) = chart(src, "MmsmReference", "w", &[c.clone(), u.clone()]).unwrap();
    assert_eq!(spec["data"]["values"][1]["x"], 2);
    assert_eq!(spec["encoding"]["x"]["type"], "ordinal");
    // names and numbers of at most 12 characters are written across, longer ones slanted (docs/Usage.md)
    assert_eq!(spec["encoding"]["x"]["axis"]["labelAngle"], 0);
    let (_, _, spec) = chart(src, "MmsmReference", "c", &[c, u.clone()]).unwrap();
    assert_eq!(spec["encoding"]["x"]["axis"]["labelAngle"], 0);
    let long = "definition D \"Stock\" : LinearAlgebra, Analysis\n  let J = {stainless_steel, wood}\n  let c ∈ ℝ^{J}\nmodel m ≔ D solved by Direct\n";
    let (_, _, spec) = chart(long, "MmsmReference", "c", &[("c", vec![1.0, 2.0])]).unwrap();
    assert_eq!(spec["encoding"]["x"]["axis"]["labelAngle"], -45);
    assert!(spec["encoding"]["y"]["axis"].get("labelAngle").is_none());
}

#[test]
fn what_is_not_drawn_says_why() {
    let body = "  let x, y ∈ ℝ,  s ∈ [0, 1],  k ∈ ℝ\n  let M ∈ ℝ^{2×2×2}\n  g(x, y) ≔ x + y\n  p(x, y, s) ≔ x + y + s\n  f(x) ≔ x²\n  h(s) ≔ (s, 2 · s)\n  q(s) ≔ 1\n  N ≔ 2 M";
    assert!(refused(body, "p", &[]).contains("have no value, two variables at most"));
    assert!(refused(body, "g", &[]).contains("the interval of `x` is not finite"));
    assert!(refused(body, "f", &[]).contains("the interval of `x` is not finite"));
    assert!(refused(body, "h", &[]).contains("of shape [2]"));
    assert!(refused(body, "q", &[]).contains("every variable has a value"));
    assert!(refused(body, "k", &[]).contains("no chart of `k`"));
    assert!(refused(body, "M", &[]).contains("no chart of `M`"));
    assert!(refused(body, "N", &[]).contains("N"));
    assert!(refused(body, "z", &[]).contains("not declared"));
    let many = vec![0.5; 10_001];
    assert!(refused(body, "f", &[("x", many)]).contains("10001 points, at most 10000"));
}

#[test]
fn a_function_of_two_variables_is_a_heat_map() {
    let src = "definition D \"charts\" : LinearAlgebra, Analysis\n  let y ∈ [0, 1],  x ∈ [−2, 2]\n  let k ∈ ℝ\n  f(x, y) ≔ k x + y\nmodel m ≔ D solved by Direct\n  where k = 10\n";
    let (c, points, spec) = chart(src, "MmsmReference", "f", &[]).unwrap();
    let all = cells(&points);
    // the first variable that the function takes goes across, not the first declared
    assert_eq!((c.x.name.as_str(), c.y.name.as_str()), ("x", "y"));
    assert_eq!(all.len(), 81 * 81);
    assert!(all.iter().all(|c| (c.value - (10.0 * c.at.0 + c.at.1)).abs() < 1e-12));
    let area: f64 = all
        .iter()
        .map(|c| (c.corners[1].0 - c.corners[0].0) * (c.corners[1].1 - c.corners[0].1))
        .sum();
    assert!((area - 4.0).abs() < 1e-12);
    assert_eq!(spec["mark"]["type"], "rect");
    // −20 to 21: as far from 0 on both sides
    assert_eq!(
        spec["encoding"]["color"]["scale"]["domain"],
        serde_json::json!([-21.0, 21.0])
    );
    assert_eq!(spec["encoding"]["color"]["scale"]["scheme"], "blueorange");
    // points given in any order: around 0, 1 and 3 up to half way
    let (_, points, spec) = chart(
        src,
        "MmsmReference",
        "f",
        &[("x", vec![3.0, 0.0, 1.0]), ("y", vec![1.0])],
    )
    .unwrap();
    let got: Vec<(f64, f64, f64)> = cells(&points)
        .iter()
        .map(|c| (c.corners[0].0, c.corners[1].0, c.value))
        .collect();
    assert_eq!(got, [(0.0, 0.5, 1.0), (0.5, 2.0, 11.0), (2.0, 3.0, 31.0)]);
    assert_eq!(
        spec["encoding"]["color"]["scale"],
        serde_json::json!({ "scheme": "blues" })
    );
    assert_eq!(table(&points).shape, [3, 3]);
}

#[test]
fn a_matrix_is_a_heat_map_as_it_is_written() {
    let src = "definition D \"Costs\" : LinearAlgebra, Analysis\n  let I = {rome, turin},  J = {wood, iron, clay}\n  let c ∈ ℝ^{I×J}\n  let A ∈ ℝ^{2×3}\n  d ≔ 2 c\n  B ≔ 3 · A\nmodel m ≔ D solved by Direct\n";
    let ir = ir_of(src);
    assert!(ModelView::new(&ir, None).is_ok());
    let given: Given<'_> = &[
        ("c", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ("A", vec![-1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    ];
    for (name, scale) in [("c", 1.0), ("d", 2.0)] {
        let (_, points, spec) = shaped(src, name, given).unwrap();
        let v = spec["data"]["values"].as_array().unwrap();
        // the third element is that of the first row and the last column
        assert_eq!(
            v[2],
            serde_json::json!({ "x": "clay", "y": "rome", "value": 3.0 * scale }),
            "{name}"
        );
        assert_eq!(
            v[3],
            serde_json::json!({ "x": "wood", "y": "turin", "value": 4.0 * scale }),
            "{name}"
        );
        assert_eq!(
            (&spec["encoding"]["x"]["title"], &spec["encoding"]["y"]["title"]),
            (&"J".into(), &"I".into())
        );
        assert!(spec["encoding"]["y"]["sort"].is_null());
        assert_eq!(table(&points).data[6..9], [3.0, 1.0, 3.0 * scale]);
        // no grid lines over the cells, whatever VizAxesGrid says
        for axis in ["x", "y"] {
            assert_eq!(spec["encoding"][axis]["axis"]["grid"], false, "{name} {axis}");
        }
    }
    let (_, _, spec) = shaped(src, "B", given).unwrap();
    assert_eq!(
        spec["data"]["values"][5],
        serde_json::json!({ "x": 3, "y": 2, "value": 18.0 })
    );
    assert_eq!(spec["encoding"]["x"]["type"], "ordinal");
    assert_eq!(
        spec["encoding"]["color"]["scale"]["domain"],
        serde_json::json!([-18.0, 18.0])
    );
}

/// A form whose solution is known by hand, over the mesh and the space of `body`.
fn field(body: &str) -> (Chart, Points, Value) {
    let src = format!("definition D \"A field\" : PDEs, Analysis\n{body}\nmodel m ≔ D solved by Fem\n");
    chart(&src, "MmsmFem", "u", &[]).unwrap()
}

#[test]
fn a_field_over_an_interval() {
    // −u″ = 2 with u = 0 at both ends: u = x (1 − x), exact at the nodes
    for (space, count) in [("P₁", 5), ("P₂", 9)] {
        let (_, points, spec) = field(&format!(
            "  let Ω = [0, 1],  x ∈ Ω\n  let 𝓣 = segments(Ω; cells = 4)\n  let V = {space}(𝓣),  u ∈ V\n  ∫_Ω ∇u·∇v = ∫_Ω 2 v   ∀ v ∈ V\n  u = 0 on ∂Ω"
        ));
        let p = line(&points);
        assert_eq!(p.len(), count, "{space}");
        assert!(p.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(p.iter().all(|(x, u)| (u - x * (1.0 - x)).abs() < 1e-12), "{p:?}");
        assert_eq!(
            (&spec["mark"]["type"], &spec["encoding"]["x"]["title"]),
            (&"line".into(), &"x".into())
        );
    }
}

#[test]
fn a_field_in_time_is_drawn_over_time_and_place() {
    // ∂u/∂t = 1 from u = 0, with nothing at the ends: u = t everywhere. 601 nodes at 21 instants are more than 10,000: one instant every two
    let (_, points, spec) = field(
        "  let t ∈ [0, 2] s\n  let Ω = [0, 3],  x ∈ Ω\n  let 𝓣 = segments(Ω; cells = 600)\n  let V = P₁(𝓣),  u ∈ V\n  ∫_Ω ∂u/∂t v = ∫_Ω v   ∀ v ∈ V\n  u = 0 at t = 0",
    );
    let all = cells(&points);
    assert!(all.len() <= 10_000 && all.len() == 11 * 601, "{}", all.len());
    assert!(all.iter().all(|c| (c.value - c.at.0).abs() < 1e-6));
    assert_eq!(all.last().unwrap().at, (2.0, 3.0));
    let area: f64 = all
        .iter()
        .map(|c| (c.corners[1].0 - c.corners[0].0) * (c.corners[1].1 - c.corners[0].1))
        .sum();
    assert!((area - 6.0).abs() < 1e-9);
    assert_eq!(
        (&spec["encoding"]["x"]["title"], &spec["encoding"]["y"]["title"]),
        (&"t (s)".into(), &"x".into())
    );
}

#[test]
fn a_field_of_the_plane_is_its_triangles() {
    // a field that is linear on the boundary, without a source, is linear inside: u = x + 2 y
    for (space, count) in [("P₁", 16), ("P₂", 64)] {
        let (_, points, spec) = field(&format!(
            "  let Ω = [0, 4] × [0, 1],  (x, y) ∈ Ω\n  let 𝓣 = triangles(Ω; cells = (4, 2))\n  let V = {space}(𝓣),  u ∈ V\n  ∫_Ω ∇u·∇v = 0   ∀ v ∈ V\n  u = x + 2 y on ∂Ω"
        ));
        let all = cells(&points);
        assert_eq!(all.len(), count, "{space}");
        assert!(all.iter().all(|c| (c.value - (c.at.0 + 2.0 * c.at.1)).abs() < 1e-12));
        let area = |c: &Cell| {
            let [a, b, c] = c.corners[..] else { panic!("a triangle") };
            ((b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1)).abs() / 2.0
        };
        assert!((all.iter().map(area).sum::<f64>() - 4.0).abs() < 1e-12);
        // within 600 × 400, four times as wide as high
        assert_eq!((&spec["width"], &spec["height"]), (&600.into(), &150.into()));
        assert_eq!(spec["data"]["values"].as_array().unwrap().len(), 3 * count);
    }
    // in time: the last instant, with its time
    let (_, points, spec) = field(
        "  let t ∈ [0, 2] s\n  let Ω = [0, 1] × [0, 1]\n  let 𝓣 = triangles(Ω; cells = (2, 2))\n  let V = P₁(𝓣),  u ∈ V\n  ∫_Ω ∂u/∂t v = ∫_Ω v   ∀ v ∈ V\n  u = 0 at t = 0",
    );
    assert!(cells(&points).iter().all(|c| (c.value - 2.0).abs() < 1e-6));
    assert_eq!(spec["title"]["subtitle"], "t = 2 s");
    // 2 everywhere up to rounding: the middle colour, from 1 to 3, not the rounding spread over the hue
    let all = cells(&points);
    let (low, high) = all.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), c| {
        (a.min(c.value), b.max(c.value))
    });
    assert!(high - low <= 1e-12 * 2.0, "{low} {high}");
    let domain: Vec<f64> = spec["encoding"]["fill"]["scale"]["domain"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert!(
        (domain[0] - 1.0).abs() < 1e-12 && (domain[1] - 3.0).abs() < 1e-12,
        "{domain:?}"
    );
    // one legend of the colours: fill and stroke alike, so that Vega-Lite merges them and keeps it
    assert!(spec["encoding"]["fill"].get("legend").is_none());
    assert_eq!(spec["encoding"]["stroke"], spec["encoding"]["fill"]);
    for axis in ["x", "y"] {
        assert_eq!(spec["encoding"][axis]["axis"]["grid"], false);
    }
}

type Series = Vec<Vec<(f64, f64)>>;

/// The chart of several symbols, `chart:<list>`, with its series and its specification, as `run#MathModel` makes them.
fn layered(src: &str, engine: &str, list: &str, given: Given<'_>) -> Result<(Layers, Series, Value), MathError> {
    let ir = ir_of(src);
    let seed = SeedVocabulary::load_from_component_dir(&component()).expect("seed vocabulary");
    let mut inputs = Inputs::default();
    for (n, data) in given {
        inputs
            .tensors
            .insert(n.to_string(), TensorData::new(vec![data.len()], data.clone()).unwrap());
    }
    let mut view = ModelView::new(&ir, None)?;
    view.bind_inputs(&inputs)?;
    let layers = Layers::of(&view, list)?;
    let request = |outputs: Vec<String>| PlanRequest {
        outputs,
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let budget = RunBudget::new(60, 1 << 30);
    let curves: Vec<Chart> = layers.charts.iter().filter(|c| c.is_function()).cloned().collect();
    let mut out = CurvePlan {
        ir: ir.clone(),
        request: request(Vec::new()),
        charts: curves,
    }
    .execute(&inputs, &budget)?;
    if !layers.needs().is_empty() {
        let registry = ProviderRegistry::with_builtin_pure_rust();
        let more = registry
            .get(engine)
            .expect("engine")
            .compile(&ir, &request(layers.needs()))?
            .execute(&inputs, &budget)?;
        out.tensors.extend(more.tensors);
    }
    let series = layers.points(&out)?;
    let unit = |id: &str| {
        (id == "TF_s")
            .then(|| "s".to_string())
            .or((id == "LEN_m").then(|| "m".to_string()))
    };
    let spec = layers.specification(&series, &unit, &|id| {
        seed.parameter_def(id).and_then(|d| d.default_value.clone())
    });
    let problems: Vec<String> = schema().iter_errors(&spec).map(|e| e.to_string()).collect();
    assert!(problems.is_empty(), "{list}: {problems:?}");
    keep(list, &spec);
    Ok((layers, series, spec))
}

/// Two functions over one interval and two vectors over one set: a series each, coloured in the order written by the
/// palette of the seed, the names on the value axis and in the legend (docs/Usage.md, Several symbols on one chart).
#[test]
fn several_symbols_are_the_series_of_one_chart() {
    let src = "definition D \"Two curves\" : LinearAlgebra, Analysis\n  let x ∈ [0, 2] s\n  f(x) ≔ x²\n  g(x) ≔ 2 x\nmodel m ≔ D solved by Direct\n";
    let (layers, series, spec) = layered(src, "MmsmReference", "g, f", &[]).unwrap();
    assert_eq!(layers.name, "g, f");
    assert_eq!(series.len(), 2);
    assert_eq!(series[0].len(), 201);
    // at x = 1, the middle point: g first, as written
    assert_eq!((series[0][100], series[1][100]), ((1.0, 2.0), (1.0, 1.0)));
    assert_eq!(spec["mark"]["type"], "line");
    assert_eq!(spec["title"], "Two curves");
    assert_eq!(spec["encoding"]["x"]["title"], "x (s)");
    assert_eq!(spec["encoding"]["y"]["title"], "g, f");
    let color = &spec["encoding"]["color"];
    assert_eq!(color["field"], "series");
    assert_eq!(color["scale"]["domain"], serde_json::json!(["g", "f"]));
    assert_eq!(color["scale"]["range"][0], "#257de0");
    assert_eq!(color["scale"]["range"][1], "#f47230");
    let values = spec["data"]["values"].as_array().unwrap();
    assert_eq!(values.len(), 402);
    assert_eq!(
        (values[0]["series"].as_str(), values[201]["series"].as_str()),
        (Some("g"), Some("f"))
    );
    // the stored table: the number of the series, the abscissa, the value
    let t = layers_table(&series);
    assert_eq!(t.shape, vec![402, 3]);
    assert_eq!(
        (&t.data[300..303], &t.data[(201 + 100) * 3..][..3]),
        (&[1.0, 1.0, 2.0][..], &[2.0, 1.0, 1.0][..])
    );

    let src = "definition D \"Two vectors\" : LinearAlgebra, Analysis\n  let I = {a, b, c}\n  let u, v ∈ ℝ^I\n  w ≔ u + v\nmodel m ≔ D solved by Direct\n";
    let (_, series, spec) = layered(
        src,
        "MmsmReference",
        "u,w",
        &[("u", vec![1.0, 2.0, 3.0]), ("v", vec![10.0, 20.0, 30.0])],
    )
    .unwrap();
    assert_eq!(
        series,
        vec![
            vec![(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)],
            vec![(1.0, 11.0), (2.0, 22.0), (3.0, 33.0)]
        ]
    );
    assert_eq!(spec["mark"]["type"], "point");
    assert_eq!(
        spec["data"]["values"][4],
        serde_json::json!({ "series": "w", "x": "b", "y": 22.0 })
    );
    assert_eq!(spec["encoding"]["x"]["sort"], Value::Null);
    assert_eq!(spec["encoding"]["x"]["axis"]["labelAngle"], 0);
}

/// What cannot share the axes of one chart says which two symbols do not agree.
#[test]
fn what_cannot_share_a_chart_says_why() {
    let body = "  let x ∈ [0, 1] s,  y ∈ [0, 1],  z ∈ [0, 1] s\n  let I = {a, b},  J = {c, d}\n  let u ∈ ℝ^I,  w ∈ ℝ^J\n  f(x) ≔ x\n  g(y) ≔ y\n  h(z) ≔ z\n  F(x, z) ≔ x z";
    let src = format!("definition D \"charts\" : LinearAlgebra, Analysis\n{body}\nmodel m ≔ D solved by Direct\n");
    let refused = |list: &str| {
        layered(&src, "MmsmReference", list, &[])
            .expect_err("refused")
            .to_string()
    };
    assert!(refused("f, u").contains("`f` and `u` have no common abscissa"));
    assert!(refused("f, g").contains("`f` and `g` are not over one abscissa: `x` and `y` have different units"));
    assert!(refused("u, w").contains("`u` and `w` are over different sets"));
    assert!(refused("f, F").contains("`F` is drawn alone, and not with `f`"));
    assert!(refused("f,").contains("names each of them"));
    assert!(refused("f,h,f,h,f,h,f,h,f").contains("at most 8 symbols: `f,h,f,h,f,h,f,h,f` names 9"));
    assert!(refused("f, q").contains("not declared"));
    // two over one variable unit are one chart
    assert!(layered(&src, "MmsmReference", "f, h", &[]).is_ok());
}

/// The states of a system over the samples of `t`: one chart for one unit, a refusal for two.
#[test]
fn states_share_a_chart_when_their_values_share_a_unit() {
    let src = "definition D \"Fall\" : ODEs, Analysis\n  let t ∈ [0, 1] s\n  let x, y ∈ ℝ m\n  let v ∈ ℝ m/s\n  ẋ = v\n  ẏ = −y / (1 s)\n  v̇ = −v / (1 s)\nmodel m ≔ D solved by OdeRungeKutta\n  starting from x = 0 m, y = 1 m, v = 1 m/s\n";
    let (_, series, spec) = layered(src, "MmsmDiffsol", "x, y", &[]).unwrap();
    // x = 1 − e^{−t} and y = e^{−t}, in m
    assert!(series[0].iter().all(|(t, x)| (x - (1.0 - (-t).exp())).abs() < 1e-6));
    assert!(series[1].iter().all(|(t, y)| (y - (-t).exp()).abs() < 1e-6));
    assert_eq!(spec["encoding"]["y"]["title"], "x, y (m)");
    let e = layered(src, "MmsmDiffsol", "x, v", &[])
        .expect_err("refused")
        .to_string();
    assert!(e.contains("`x` and `v` have values of different units"), "{e}");
    assert!(e.contains("draw `chart:x` and `chart:v`"), "{e}");
}
