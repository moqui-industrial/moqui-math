//! Charts (docs/Usage.md): what each kind of symbol is drawn as, and the specifications against the Vega-Lite v5 schema.

mod common;
use common::{corpus, ir_of};
use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use math_engines::viz::{Chart, CurvePlan, Drawn, table};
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

/// The chart of a symbol with its points and its specification, as `run#MathModel` makes them.
fn chart(src: &str, engine: &str, name: &str, given: Given<'_>) -> Result<(Chart, Vec<(f64, f64)>, Value), MathError> {
    let ir = ir_of(src);
    let seed = SeedVocabulary::load_from_component_dir(&component()).expect("seed vocabulary");
    let mut inputs = Inputs::default();
    for (n, data) in given {
        let t = TensorData::new(vec![data.len()], data.clone()).unwrap();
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
    let out = match chart.drawn {
        Drawn::Curve { .. } => CurvePlan {
            ir: ir.clone(),
            request,
            charts: vec![chart.clone()],
        }
        .execute(&inputs, &budget)?,
        _ => ProviderRegistry::with_builtin_pure_rust()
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
    Ok((chart, points, spec))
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
    assert_eq!(points[0], (2.0, 10.5));
    assert_eq!(points[2], (1.0, 3.5));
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
    assert_eq!(points.len(), 101);
    assert!(points.iter().all(|(t, y)| (y - (-t).exp()).abs() < 1e-6));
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
    let (_, _, spec) = chart(src, "MmsmReference", "w", &[c, u]).unwrap();
    assert_eq!(spec["data"]["values"][1]["x"], 2);
    assert_eq!(spec["encoding"]["x"]["type"], "ordinal");
}

#[test]
fn what_is_not_drawn_says_why() {
    let body = "  let x, y ∈ ℝ,  s ∈ [0, 1],  k ∈ ℝ\n  let M ∈ ℝ^{2×2}\n  g(x, y) ≔ x + y\n  f(x) ≔ x²\n  h(s) ≔ (s, 2 · s)\n  q(s) ≔ 1\n  N ≔ 2 M";
    assert!(refused(body, "g", &[]).contains("`x`, `y` have no value"));
    assert!(refused(body, "f", &[]).contains("the interval of `x` is not finite"));
    assert!(refused(body, "h", &[]).contains("of shape [2]"));
    assert!(refused(body, "q", &[]).contains("every variable has a value"));
    assert!(refused(body, "k", &[]).contains("no chart of `k`"));
    assert!(refused(body, "M", &[]).contains("no chart of `M`"));
    assert!(refused(body, "N", &[("M", vec![1.0; 4])]).contains("N"));
    assert!(refused(body, "z", &[]).contains("not declared"));
    let many = vec![0.5; 10_001];
    assert!(refused(body, "f", &[("x", many)]).contains("10001 points, at most 10000"));
}
