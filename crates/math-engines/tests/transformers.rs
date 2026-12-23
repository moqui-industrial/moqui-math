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

fn compile(name: &str) -> (MathIr, PlanRequest) {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vocab = SeedVocabulary::load_from_component_dir(&component).expect("seed vocabulary");
    let src = std::fs::read_to_string(fixture().join("expanded").join(format!("{name}.math"))).unwrap();
    let tr = translate(&src, &format!("{name}.math"), &vocab, &Default::default())
        .unwrap_or_else(|ds| panic!("{}", ds.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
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

fn largest(got: &TensorData, want: &TensorData) -> f64 {
    let squeeze = |s: &[usize]| s.iter().copied().filter(|d| *d != 1).collect::<Vec<_>>();
    assert_eq!(squeeze(&got.shape), squeeze(&want.shape), "shape {:?} against {:?}", got.shape, want.shape);
    got.data.iter().zip(&want.data).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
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
        let prefix = (0..3 * row).map(|i| (a.data[i] - b.data[i]).abs()).fold(0.0, f64::max);
        let last = (3 * row..4 * row).map(|i| (a.data[i] - b.data[i]).abs()).fold(0.0, f64::max);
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
            let masked = (0..3 * row).map(|i| (c.data[i] - d.data[i]).abs()).fold(0.0, f64::max);
            assert!(masked < 1e-12, "BERT with the last key masked: the prefix moves by {masked:e}");
        } else {
            assert!(prefix < 1e-12, "GPT-2: a future token moves the prefix by {prefix:e}");
        }
    }
}
