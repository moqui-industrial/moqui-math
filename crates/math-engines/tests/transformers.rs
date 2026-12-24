//! Two transformers written as the composition of four definitions (Language.md 11.10), from the offline fixture of
//! `tests/fixtures/transformers` (the proof of 23 December 2026: BertModel without pooler and GPT2LMHeadModel
//! without cache, two layers, two heads, synthetic weights). The fixture's expected values agree with Hugging Face
//! Transformers 4.57.1 within 1.6e-15 (`check_hf.py`, run offline, see the fixture's HF-RESULTS.md).
//!
//! Here the expanded texts are translated by this translator and run by Candle in `float64` (the reference engine has
//! no embedding nor attention): every one of the 15 values each model is checked on agrees with the fixture.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use math_engines::candle_provider::CandleProvider;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathProvider, PlanRequest, RunBudget};
use math_ir::MathIr;
use math_lang::translate;
use math_lang::vocab::seed::SeedVocabulary;
use serde_json::Value;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/transformers")
}

/// The four blocks of the proof and the model that uses them, as one text (Language.md 11.10).
const BLOCKS: [&str; 4] = ["Tokens", "Norm", "Heads", "Feed"];

fn compact_source(name: &str) -> String {
    let mut src = String::new();
    for b in BLOCKS {
        src.push_str(&std::fs::read_to_string(fixture().join("blocks").join(format!("{b}.math"))).unwrap());
        src.push('\n');
    }
    src + &std::fs::read_to_string(fixture().join("models").join(format!("{name}.math"))).unwrap()
}

fn translation(src: &str, name: &str) -> math_lang::Translation {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vocab = SeedVocabulary::load_from_component_dir(&component).expect("seed vocabulary");
    translate(src, &format!("{name}.math"), &vocab, &Default::default())
        .unwrap_or_else(|ds| panic!("{}", ds.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")))
}

fn compile(name: &str) -> (MathIr, PlanRequest) {
    let src = std::fs::read_to_string(fixture().join("expanded").join(format!("{name}.math"))).unwrap();
    compile_text(&src, name)
}

fn compile_text(src: &str, name: &str) -> (MathIr, PlanRequest) {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vocab = SeedVocabulary::load_from_component_dir(&component).expect("seed vocabulary");
    let tr = translation(src, name);
    let ir = MathIr::from_seed_xml(&tr.xml).expect("parse MathIr");
    let plan = PlanRequest {
        defaults: vocab.parameter_defaults(),
        choices: vocab.parameter_choices(),
        ..Default::default()
    };
    (ir, plan)
}

/// A nested JSON array as a tensor: its shape and its numbers in row-major order.
fn tensor(v: &Value) -> TensorData {
    fn walk(v: &Value, depth: usize, shape: &mut Vec<usize>, data: &mut Vec<f64>) {
        match v {
            Value::Array(items) => {
                if shape.len() == depth {
                    shape.push(items.len());
                }
                assert_eq!(shape[depth], items.len(), "ragged array");
                for item in items {
                    walk(item, depth + 1, shape, data);
                }
            }
            Value::Number(n) => data.push(n.as_f64().unwrap()),
            other => panic!("not a number: {other}"),
        }
    }
    let (mut shape, mut data) = (Vec::new(), Vec::new());
    walk(v, 0, &mut shape, &mut data);
    TensorData::new(shape, data).unwrap()
}

fn read(name: &str) -> (Inputs, BTreeMap<String, TensorData>) {
    let text = std::fs::read_to_string(fixture().join("fixtures").join(format!("{name}.json"))).unwrap();
    let json: Value = serde_json::from_str(&text).unwrap();
    let mut inputs = Inputs::default();
    for (k, v) in json["inputs"].as_object().unwrap() {
        inputs.tensors.insert(k.clone(), tensor(v));
    }
    let expected = json["expected"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), tensor(v))).collect();
    (inputs, expected)
}

fn run(provider: &dyn MathProvider, ir: &MathIr, plan: &PlanRequest, inputs: &Inputs) -> BTreeMap<String, TensorData> {
    provider
        .compile(ir, plan)
        .and_then(|mut p| p.execute(inputs, &RunBudget::new(60, 1 << 28)))
        .unwrap_or_else(|e| panic!("{}: {}", provider.engine(), e.message))
        .tensors
        .into_iter()
        .collect()
}

/// The largest difference between two arrays of one shape: the shapes are the same axis by axis (no axis of 1 is
/// left out), each holds as many numbers as its shape says, and every number is finite. Anything else is the reason.
fn difference(got: &TensorData, want: &TensorData) -> Result<f64, String> {
    if got.shape != want.shape {
        return Err(format!("shape {:?} against {:?}", got.shape, want.shape));
    }
    let n: usize = want.shape.iter().product();
    if got.data.len() != n || want.data.len() != n {
        return Err(format!("{} and {} numbers for the shape {:?}", got.data.len(), want.data.len(), want.shape));
    }
    if let Some(x) = got.data.iter().chain(&want.data).find(|x| !x.is_finite()) {
        return Err(format!("a number that is not finite: {x}"));
    }
    Ok(got.data.iter().zip(&want.data).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max))
}

fn largest(got: &TensorData, want: &TensorData) -> f64 {
    difference(got, want).unwrap_or_else(|why| panic!("{why}"))
}

#[test]
fn the_comparison_refuses_what_is_not_the_same_array() {
    let t = |shape: &[usize], data: Vec<f64>| TensorData { shape: shape.to_vec(), data, imaginary: None };
    let want = t(&[1, 4, 2], (0..8).map(f64::from).collect());
    assert_eq!(difference(&want, &want), Ok(0.0));
    for shape in [[4, 1, 2], [4, 2, 1], [1, 2, 4]] {
        assert!(difference(&t(&shape, want.data.clone()), &want).is_err(), "{shape:?}");
    }
    assert!(difference(&t(&[4, 2], want.data.clone()), &want).is_err(), "an axis of 1 left out");
    assert!(difference(&t(&[1, 4, 2], want.data[..7].to_vec()), &want).is_err(), "a number short");
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut data = want.data.clone();
        data[3] = bad;
        assert!(difference(&t(&[1, 4, 2], data.clone()), &want).is_err(), "{bad} in the result");
        assert!(difference(&want, &t(&[1, 4, 2], data)).is_err(), "{bad} in the expected");
    }
    let mut off = want.data.clone();
    off[5] += 0.5;
    assert_eq!(difference(&t(&[1, 4, 2], off), &want), Ok(0.5));
}

fn check(name: &str) {
    let (ir, plan) = compile(name);
    let (inputs, expected) = read(name);
    assert_eq!(expected.len(), 15);
    for provider in [&CandleProvider::default() as &dyn MathProvider] {
        let got = run(provider, &ir, &plan, &inputs);
        let mut worst = 0.0_f64;
        for (symbol, want) in &expected {
            let value = got.get(symbol).unwrap_or_else(|| panic!("{name}: {symbol} not computed"));
            let d = largest(value, want);
            assert!(d <= 1e-10, "{name} on {}: {symbol} differs by {d:e}", provider.engine());
            worst = worst.max(d);
        }
        eprintln!("{name} on {}: 15 values, largest difference {worst:e}", provider.engine());
    }
}

#[test]
fn tiny_bert_agrees_with_the_fixture_on_candle() {
    check("TinyBert");
}

#[test]
fn tiny_gpt_agrees_with_the_fixture_on_candle() {
    check("TinyGpt");
}

/// Changing the last token changes every position in BERT (attention both ways) and none before it in GPT-2
/// (causal mask); masking the last key of BERT makes its prefix blind to that token.
#[test]
fn the_attention_of_bert_looks_both_ways_and_that_of_gpt_only_back() {
    for (name, key) in [("TinyBert", "m2Y"), ("TinyGpt", "logits")] {
        let (ir, plan) = compile(name);
        let (inputs, _) = read(name);
        let mut changed = inputs.clone();
        let ids = changed.tensors.get_mut("ids").unwrap();
        ids.data[3] = 9.0;
        let a = run(&CandleProvider::default(), &ir, &plan, &inputs)[key].clone();
        let b = run(&CandleProvider::default(), &ir, &plan, &changed)[key].clone();
        let row = a.data.len() / 4;
        let prefix = (0..3 * row).map(|i| (a.data[i] - b.data[i]).abs()).fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) });
        let last = (3 * row..4 * row).map(|i| (a.data[i] - b.data[i]).abs()).fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) });
        assert!(last > 1e-6, "{name}: the last token changes nothing");
        if name == "TinyBert" {
            assert!(prefix > 1e-6, "BERT: the prefix does not see the last token");
            let mask = |given: &Inputs| {
                let mut m = given.clone();
                let mm = m.tensors.get_mut("M").unwrap();
                for r in 0..4 {
                    mm.data[r * 4 + 3] = -10000.0;
                }
                m
            };
            let c = run(&CandleProvider::default(), &ir, &plan, &mask(&inputs))[key].clone();
            let d = run(&CandleProvider::default(), &ir, &plan, &mask(&changed))[key].clone();
            let masked = (0..3 * row).map(|i| (c.data[i] - d.data[i]).abs()).fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) });
            assert!(masked < 1e-12, "BERT with the last key masked: the prefix moves by {masked:e}");
        } else {
            assert!(prefix < 1e-12, "GPT-2: a future token moves the prefix by {prefix:e}");
        }
    }
}

/// The records of the model `name` (its definition and its model, not the blocks'), each as its entity and its
/// fields, with the dots of `o.y` taken away and the rows of `MathModelData` without their order: the compact text
/// written as the expanded one is.
fn records_of(src: &str, name: &str, strip: bool) -> Vec<String> {
    let tr = translation(src, name);
    let ir = MathIr::from_seed_xml(&tr.xml).expect("parse MathIr");
    let fix = |v: &str| if strip && v.parse::<f64>().is_err() { v.replace('.', "") } else { v.to_string() };
    // taking the dots away must not make two names one (`u_v.W` and `u.v_W` would)
    let mut undotted: BTreeMap<String, String> = BTreeMap::new();
    for records in ir.entities.values() {
        for (id, fields) in records {
            for v in std::iter::once(id).chain(fields.values()).filter(|v| v.contains('.') && v.parse::<f64>().is_err()) {
                if let Some(other) = undotted.insert(fix(v), v.clone()) {
                    assert_eq!(&other, v, "{name}: `{other}` and `{v}` are one name without their dots");
                }
            }
        }
    }
    let mut out = Vec::new();
    for (entity, records) in &ir.entities {
        if entity == "moqui.math.MathModelDefComposition" {
            continue;
        }
        // the rows of `MathModelData` follow the order of the declarations, which the expanded text writes first
        let rows = entity == "moqui.math.MathModelData";
        for (id, fields) in records {
            if BLOCKS.iter().any(|b| id == b || id.starts_with(&format!("{b}_"))) {
                continue;
            }
            let mut line = format!("{entity} {}", if rows { "_".to_string() } else { fix(id) });
            for (k, v) in fields {
                if rows && (k == "mathModelDataId" || k == "sequenceNum") {
                    continue;
                }
                line.push_str(&format!(" {k}={}", fix(v)));
            }
            out.push(line);
        }
    }
    out.sort();
    out
}

/// The compact models (four blocks and `uses`) translate to the records of the expanded texts of the proof, but for
/// the dots of the names of the occurrences' symbols and the bill.
#[test]
fn the_compact_models_translate_as_the_expanded_ones() {
    for name in ["TinyBert", "TinyGpt"] {
        let compact = records_of(&compact_source(name), name, true);
        let expanded = records_of(
            &std::fs::read_to_string(fixture().join("expanded").join(format!("{name}.math"))).unwrap(),
            name,
            false,
        );
        let only_c: Vec<_> = compact.iter().filter(|r| !expanded.contains(r)).take(5).collect();
        let only_e: Vec<_> = expanded.iter().filter(|r| !compact.contains(r)).take(5).collect();
        assert!(only_c.is_empty() && only_e.is_empty(), "{name}: only compact {only_c:#?}\nonly expanded {only_e:#?}");
        // as many of each: the same records, each as often
        assert_eq!(compact, expanded, "{name}: the records, each as many times");
        eprintln!("{name}: {} records, the same", compact.len());
    }
}

/// The bill of each compact model is the proof's (bill/*.bill.xml): exactly its ten occurrences, each with its
/// name, its component and its place, no more and no other; each component is a definition of the translation,
/// written in full (Language.md 11.10), and is used as many times as the proof says.
#[test]
fn the_bill_is_the_one_of_the_proof() {
    for (name, uses) in [
        ("TinyBert", [("Tokens", 1), ("Norm", 5), ("Heads", 2), ("Feed", 2)]),
        ("TinyGpt", [("Tokens", 1), ("Norm", 5), ("Heads", 2), ("Feed", 2)]),
    ] {
        let tr = translation(&compact_source(name), name);
        let ir = MathIr::from_seed_xml(&tr.xml).expect("parse MathIr");
        let proof = MathIr::from_seed_xml(&std::fs::read_to_string(fixture().join("bill").join(format!("{name}.bill.xml"))).unwrap())
            .expect("parse the proof's bill");
        let bill = &ir.entities["moqui.math.MathModelDefComposition"];
        let want = &proof.entities["moqui.math.MathModelDefComposition"];
        assert_eq!(want.len(), 10, "{name}: the proof has ten occurrences");
        assert_eq!(bill, want, "{name}: the bill, record by record and field by field");
        let mut seq: Vec<u32> = bill.values().map(|r| r["sequenceNum"].parse().unwrap()).collect();
        seq.sort();
        assert_eq!(seq, (1..=10).collect::<Vec<_>>(), "{name}: the places 1 to 10, each once");
        for (component, n) in uses {
            let count = bill.values().filter(|r| r["toMathModelDefId"] == component).count();
            assert_eq!(count, n, "{name}: {component} used {n} times");
            assert!(ir.entities["moqui.math.MathModelDef"].contains_key(component), "{name}: {component} is a definition");
            let own = ir.entities["moqui.math.MathModelData"]
                .values()
                .filter(|r| r.get("mathModelDefId").map(String::as_str) == Some(component))
                .count();
            assert!(own > 0, "{name}: {component} is written in full, with its links");
        }
    }
}

/// The compact models run on Candle to the fixture's values.
#[test]
fn the_compact_models_agree_with_the_fixture_on_candle() {
    for name in ["TinyBert", "TinyGpt"] {
        let src = compact_source(name);
        let (ir, plan) = compile_text(&src, name);
        let tr = translation(&src, name);
        // the fixture names `n1g` what the compact text names `n1.g`
        let mut dotted = BTreeMap::new();
        for part in tr.xml.split("symbol=\"").skip(1) {
            let sym = &part[..part.find('"').unwrap()];
            dotted.insert(sym.replace('.', ""), sym.to_string());
        }
        let (given, expected) = read(name);
        let mut inputs = Inputs::default();
        for (k, v) in given.tensors {
            inputs.tensors.insert(dotted.get(&k).cloned().unwrap_or(k), v);
        }
        let got = run(&CandleProvider::default(), &ir, &plan, &inputs);
        let mut worst = 0.0_f64;
        for (symbol, want) in &expected {
            let key = dotted.get(symbol).cloned().unwrap_or(symbol.clone());
            let value = got.get(&key).unwrap_or_else(|| panic!("{name}: {key} not computed"));
            let d = largest(value, want);
            assert!(d <= 1e-10, "{name}: {key} differs by {d:e}");
            worst = worst.max(d);
        }
        eprintln!("{name} compact on Candle: 15 values, largest difference {worst:e}");
    }
}
