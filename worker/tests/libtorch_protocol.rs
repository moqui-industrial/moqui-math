//! `MmsmLibTorch` through the protocol (T7.4): the worker offers it with its operations, runs `linear_relu` of the
//! corpus from `.npy` files and writes its outputs with their sha256, equal to the reference executor's; an error of
//! the engine names its transformation. Runs with the feature `libtorch` (podman/test-worker.sh).
#![cfg(feature = "libtorch")]

use math_engines::tensor::{TensorData, read_npy, write_npy};
use math_engines::{Inputs, MathProvider, PlanRequest, ReferenceProvider, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use math_worker_proto::{InputRef, PROTOCOL, Request, RequestKind, Response, ResponseKind};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

fn component() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn vocab() -> SeedVocabulary {
    SeedVocabulary::load_from_component_dir(&component()).expect("seed vocabulary")
}

fn ir_of(src: &str) -> MathIr {
    let t = translate(src, "test.math", &vocab(), &Options::default())
        .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
    MathIr::from_seed_xml(&t.xml).expect("seed xml")
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next: u64,
}

impl Worker {
    /// The worker with an empty environment, as the supervisor starts it, but for the library path of LibTorch.
    fn start(run_dir: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_moqui-math-worker"))
            .current_dir(run_dir)
            .env_clear()
            .envs(std::env::vars().filter(|(k, _)| k == "LD_LIBRARY_PATH"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
            next: 1,
        }
    }

    fn rpc(&mut self, kind: RequestKind) -> ResponseKind {
        let req = Request { id: self.next, kind };
        self.next += 1;
        writeln!(self.stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        let resp: Response = serde_json::from_str(&line).unwrap_or_else(|e| panic!("{e}: {line}"));
        assert_eq!(resp.id, req.id);
        resp.kind
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.rpc(RequestKind::Shutdown {});
        let _ = self.child.wait();
    }
}

fn run_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mw-libtorch-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn values(shape: &[usize], seed: usize) -> TensorData {
    let n: usize = shape.iter().product();
    TensorData {
        shape: shape.to_vec(),
        data: (0..n)
            .map(|k| (((k * 37 + seed * 11) % 17) as f64 - 8.0) / 4.0)
            .collect(),
        imaginary: None,
    }
}

/// Writes the inputs as `in_<n>.npy`, as the supervisor does.
fn write_inputs(dir: &Path, given: &[(&str, TensorData)]) -> Vec<InputRef> {
    given
        .iter()
        .enumerate()
        .map(|(n, (symbol, t))| {
            let bytes = write_npy(t);
            let file = format!("in_{n}.npy");
            std::fs::write(dir.join(&file), &bytes).unwrap();
            InputRef {
                symbol: symbol.to_string(),
                file,
                sha256: sha(&bytes),
            }
        })
        .collect()
}

fn compile(w: &mut Worker, plan: &str, ir: MathIr, dir: &Path) {
    let defaults: BTreeMap<String, f64> = vocab().parameter_defaults().into_iter().collect();
    let r = w.rpc(RequestKind::Compile {
        plan_id: plan.into(),
        engine: "MmsmLibTorch".into(),
        model_id: None,
        ir,
        run_dir: dir.to_string_lossy().into_owned(),
        defaults,
        choices: Default::default(),
        weights: vec![],
        contents: vec![],
    });
    assert!(matches!(r, ResponseKind::Ok { .. }), "{r:?}");
}

#[test]
fn hello_offers_libtorch_with_its_operations() {
    let dir = run_dir("hello");
    let mut w = Worker::start(&dir);
    match w.rpc(RequestKind::Hello { protocol: PROTOCOL }) {
        ResponseKind::Hello {
            engines, capabilities, ..
        } => {
            assert!(engines.iter().any(|e| e == "MmsmLibTorch"), "{engines:?}");
            let ops = &capabilities["MmsmLibTorch"];
            assert_eq!(ops.len(), 179, "{ops:?}");
            assert!(ops.iter().any(|o| o == "TtAffine") && ops.iter().any(|o| o == "TtMultiHeadAttention"));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn linear_relu_runs_through_the_protocol_as_the_reference() {
    let dir = run_dir("linear-relu");
    let src = std::fs::read_to_string(component().join("test/math/linear_relu.math")).unwrap();
    let ir = ir_of(&src);
    let given = [
        ("x", values(&[1, 4], 1)),
        ("W", values(&[4, 8], 2)),
        ("b", values(&[8], 3)),
    ];
    let mut w = Worker::start(&dir);
    compile(&mut w, "p1", ir.clone(), &dir);
    let inputs = write_inputs(&dir, &given);
    let outputs = match w.rpc(RequestKind::Execute {
        plan_id: "p1".into(),
        run_dir: dir.to_string_lossy().into_owned(),
        inputs,
        sets: Default::default(),
        tuples: Default::default(),
        outputs: vec!["h".into(), "y".into()],
    }) {
        ResponseKind::Ok { outputs, .. } => outputs,
        other => panic!("{other:?}"),
    };
    let mut reference_inputs = Inputs::default();
    for (s, t) in given {
        reference_inputs.tensors.insert(s.to_string(), t);
    }
    let expected = ReferenceProvider
        .compile(
            &ir,
            &PlanRequest {
                outputs: vec!["h".into(), "y".into()],
                defaults: vocab().parameter_defaults(),
                ..Default::default()
            },
        )
        .and_then(|mut p| p.execute(&reference_inputs, &RunBudget::new(60, 1 << 30)))
        .unwrap()
        .tensors;
    assert_eq!(outputs.len(), 2);
    for o in &outputs {
        assert_eq!(o.dtype, "float64");
        assert!(!o.file.contains('/') && o.file.starts_with("out_"), "{}", o.file);
        let bytes = std::fs::read(dir.join(&o.file)).unwrap();
        assert_eq!(sha(&bytes), o.sha256, "sha256 of {}", o.file);
        let got = read_npy(&bytes).unwrap();
        let e = &expected[&o.symbol];
        assert_eq!((&got.shape, &o.shape), (&e.shape, &e.shape), "{}", o.symbol);
        let worst = got
            .data
            .iter()
            .zip(&e.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-6, "{}: largest difference {worst:e}", o.symbol);
    }
}

#[test]
fn an_engine_error_names_its_transformation() {
    let dir = run_dir("error");
    let src = "definition Bad \"Shapes known at the run\" : DeepLearningModel, Inference\n\n  let I, J, K be sets\n  let A ∈ ℝ^{I×J},  B ∈ ℝ^{K×I}\n\n  C ≔ A B\n\nmodel bad ≔ Bad solved by Direct\n  where I = {p, q},  J = {a, b, c},  K = {x, y, z, w}\n";
    let mut w = Worker::start(&dir);
    compile(&mut w, "bad", ir_of(src), &dir);
    let inputs = write_inputs(&dir, &[("A", values(&[2, 3], 1)), ("B", values(&[4, 2], 2))]);
    match w.rpc(RequestKind::Execute {
        plan_id: "bad".into(),
        run_dir: dir.to_string_lossy().into_owned(),
        inputs,
        sets: Default::default(),
        tuples: Default::default(),
        outputs: vec![],
    }) {
        ResponseKind::Error {
            code,
            message,
            transformation_id,
        } => {
            assert_eq!(code, "E014");
            assert!(message.contains("do not fit the matrix product"), "{message}");
            assert_eq!(transformation_id.as_deref(), Some("Bad_C"));
        }
        other => panic!("{other:?}"),
    }
}

/// The output `y` of one `Execute` of `plan`.
fn run_y(w: &mut Worker, plan: &str, dir: &Path, inputs: Vec<InputRef>) -> Vec<f64> {
    match w.rpc(RequestKind::Execute {
        plan_id: plan.into(),
        run_dir: dir.to_string_lossy().into_owned(),
        inputs,
        sets: Default::default(),
        tuples: Default::default(),
        outputs: vec!["y".into()],
    }) {
        ResponseKind::Ok { outputs, .. } => {
            read_npy(&std::fs::read(dir.join(&outputs[0].file)).unwrap())
                .unwrap()
                .data
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_values_a_plan_holds_are_used_by_each_execute_and_an_input_covers_them_for_its_run_only() {
    let dir = run_dir("resident");
    let src = std::fs::read_to_string(component().join("test/math/linear_relu.math")).unwrap();
    let ir = ir_of(&src);
    // W and b held by the plan, as the data files of a model; x given by each run
    let weights = write_inputs(&dir, &[("W", values(&[4, 8], 2)), ("b", values(&[8], 3))]);
    let weights: Vec<InputRef> = weights
        .into_iter()
        .map(|r| {
            let file = format!("w_{}", r.file);
            std::fs::rename(dir.join(&r.file), dir.join(&file)).unwrap();
            InputRef { file, ..r }
        })
        .collect();
    let mut w = Worker::start(&dir);
    let defaults: BTreeMap<String, f64> = vocab().parameter_defaults().into_iter().collect();
    let r = w.rpc(RequestKind::Compile {
        plan_id: "linear_relu@k".into(),
        engine: "MmsmLibTorch".into(),
        model_id: None,
        ir,
        run_dir: dir.to_string_lossy().into_owned(),
        defaults,
        choices: Default::default(),
        weights,
        contents: vec![],
    });
    assert!(matches!(r, ResponseKind::Ok { .. }), "{r:?}");
    let x = write_inputs(&dir, &[("x", values(&[1, 4], 1))]);
    let first = run_y(&mut w, "linear_relu@k", &dir, x.clone());
    assert_eq!(run_y(&mut w, "linear_relu@k", &dir, x.clone()), first);
    // W given by the run: another result, and the plan's W again at the next run
    let mut covered = x.clone();
    let other_w = write_inputs(&dir, &[("x", values(&[1, 4], 1)), ("W", values(&[4, 8], 5))]);
    covered[0] = other_w[0].clone();
    covered.push(other_w[1].clone());
    assert_ne!(run_y(&mut w, "linear_relu@k", &dir, covered), first);
    let x = write_inputs(&dir, &[("x", values(&[1, 4], 1))]);
    assert_eq!(run_y(&mut w, "linear_relu@k", &dir, x), first);
    match w.rpc(RequestKind::Ping {}) {
        ResponseKind::Pong {
            resident_plans,
            weight_files_read,
            ..
        } => assert_eq!((resident_plans, weight_files_read), (1, 2)),
        other => panic!("{other:?}"),
    }
}

// ---- trainings (Language.md 8.14) ----

/// What PyTorch gives for the models of test/fixtures/training (training.py).
fn trainings() -> serde_json::Value {
    let text = std::fs::read_to_string(component().join("test/fixtures/training/training.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn training_source() -> String {
    std::fs::read_to_string(component().join("test/fixtures/training/training.math")).unwrap()
}

/// A number, a list or a list of lists.
fn tensor(v: &serde_json::Value) -> TensorData {
    fn walk(v: &serde_json::Value, depth: usize, shape: &mut Vec<usize>, data: &mut Vec<f64>) {
        match v.as_array() {
            Some(items) => {
                if shape.len() == depth {
                    shape.push(items.len());
                }
                items.iter().for_each(|i| walk(i, depth + 1, shape, data));
            }
            None => data.push(v.as_f64().unwrap()),
        }
    }
    let (mut shape, mut data) = (Vec::new(), Vec::new());
    walk(v, 0, &mut shape, &mut data);
    TensorData {
        shape,
        data,
        imaginary: None,
    }
}

type Answer = (
    BTreeMap<String, TensorData>,
    Option<String>,
    Vec<String>,
    BTreeMap<String, f64>,
    Vec<[f64; 3]>,
);

/// Model `model` of `src` on the data of `case`, with `outputs` besides the objective; the error's code and message.
fn trained(
    name: &str,
    src: &str,
    model: &str,
    case: &serde_json::Value,
    outputs: &[&str],
) -> Result<Answer, (String, String)> {
    let dir = run_dir(name);
    let names = |prefix: &str, n: usize| (1..=n).map(|k| format!("{prefix}{k}")).collect::<Vec<_>>();
    let mut sets = BTreeMap::from([("N".to_string(), names("n", 10)), ("B".to_string(), names("b", 3))]);
    let mut given = Vec::new();
    for (symbol, key) in [
        ("X", "X"),
        ("y", "y"),
        ("Y", "Y"),
        ("c", "c"),
        ("U₀", "U0"),
        ("V₀", "V0"),
    ] {
        if let Some(v) = case.get(key) {
            given.push((symbol, tensor(v)));
        }
    }
    if case.get("U0").is_some() {
        sets.extend([("H".to_string(), names("h", 5)), ("C".to_string(), names("c", 3))]);
    }
    let vocab = vocab();
    let mut w = Worker::start(&dir);
    let r = w.rpc(RequestKind::Compile {
        plan_id: "t".into(),
        engine: "MmsmLibTorch".into(),
        model_id: Some(model.into()),
        ir: ir_of(src),
        run_dir: dir.to_string_lossy().into_owned(),
        defaults: vocab.parameter_defaults().into_iter().collect(),
        choices: vocab.parameter_choices().into_iter().collect(),
        weights: vec![],
        contents: vec![],
    });
    assert!(matches!(r, ResponseKind::Ok { .. }), "{r:?}");
    let inputs = write_inputs(&dir, &given);
    match w.rpc(RequestKind::Execute {
        plan_id: "t".into(),
        run_dir: dir.to_string_lossy().into_owned(),
        inputs,
        sets,
        tuples: Default::default(),
        outputs: outputs.iter().map(|o| o.to_string()).collect(),
    }) {
        ResponseKind::Ok {
            outputs,
            outcome,
            messages,
            measures,
            curve,
        } => Ok((
            outputs
                .iter()
                .map(|o| {
                    (
                        o.symbol.clone(),
                        read_npy(&std::fs::read(dir.join(&o.file)).unwrap()).unwrap(),
                    )
                })
                .collect(),
            outcome,
            messages,
            measures,
            curve,
        )),
        ResponseKind::Error { code, message, .. } => Err((code, message)),
        other => panic!("{other:?}"),
    }
}

/// The curve of a training is PyTorch's: the epochs, the loss after each within 1e-10 and its learning rate within
/// 1e-13 of it (PyTorch finds it by recurrence, step after step); its last loss is the objective.
fn same_curve(model: &str, got: &[[f64; 3]], expected: &serde_json::Value, objective: f64) {
    let expected = expected["curve"].as_array().unwrap();
    assert_eq!(got.len(), expected.len(), "{model}: epochs");
    for (g, e) in got.iter().zip(expected) {
        let e: Vec<f64> = e.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(g[0], e[0], "{model}: epoch");
        assert!(
            (g[1] - e[1]).abs() < 1e-10,
            "{model}: loss after epoch {}: {} and {}",
            e[0],
            g[1],
            e[1]
        );
        assert!(
            (g[2] - e[2]).abs() <= 1e-13 * e[2].abs(),
            "{model}: rate of epoch {}: {} and {}",
            e[0],
            g[2],
            e[2]
        );
    }
    assert_eq!(
        got.last().unwrap()[1],
        objective,
        "{model}: the last loss is the objective"
    );
}

/// The coefficients, the loss and the steps are PyTorch's: Sgd with momentum and weight decay on all the data, Adam on
/// shuffled batches whose last one is smaller, AdamW on batches in order of a loss that is a sum; with the rate
/// constant, and with the rate of StepLR, CosineAnnealingLR, ExponentialLR, ReduceLROnPlateau and OneCycleLR (which moves
/// the beta1 of Adam and the momentum of Sgd too), and with the gradient clipped by norm and by element.
#[test]
fn the_trainings_are_those_of_pytorch() {
    let oracle = trainings();
    let src = training_source();
    for (model, unknowns, computed) in [
        ("regression", &["w", "b"][..], "r"),
        ("net", &["U", "u", "V", "v"][..], "score"),
        ("classifier", &["w", "b"][..], "z"),
        ("stepped", &["U", "u", "V", "v"][..], "score"),
        ("cosine", &["w", "b"][..], "r"),
        ("exponential", &["w", "b"][..], "z"),
        ("plateau", &["w", "b"][..], "r"),
        ("onecycle", &["U", "u", "V", "v"][..], "score"),
        ("clipped", &["U", "u", "V", "v"][..], "score"),
        ("clamped", &["w", "b"][..], "r"),
    ] {
        let case = &oracle[model];
        let expected = &case["expected"];
        let outputs = [unknowns, &[computed][..]].concat();
        let (got, status, messages, measures, curve) = trained(model, &src, model, case, &outputs).unwrap();
        for name in unknowns.iter().chain(&["objective"]) {
            let (g, e) = (&got[*name], tensor(&expected[*name]));
            assert_eq!(g.shape, e.shape, "{model}.{name}");
            let worst = g
                .data
                .iter()
                .zip(&e.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(worst < 1e-10, "{model}.{name}: largest difference {worst:e}");
        }
        // a computed symbol is that of the trained coefficients, on all the rows
        assert_eq!(got[computed].shape[0], 10, "{model}");
        assert_eq!(status.as_deref(), Some("Solved"));
        let count: usize = unknowns.iter().map(|u| got[*u].data.len()).sum();
        assert_eq!(measures["totalBatches"], expected["steps"].as_f64().unwrap());
        assert_eq!(
            (measures["paramCount"], measures["trainLossFinal"]),
            (count as f64, got["objective"].data[0])
        );
        let before = format!("loss before {:.6e}", expected["before"].as_f64().unwrap());
        assert!(messages.iter().any(|m| m.starts_with(&before)), "{messages:?}");
        same_curve(model, &curve, expected, got["objective"].data[0]);
        let said = messages.iter().any(|m| m.starts_with("learning rate from "));
        assert_eq!(
            said,
            ["stepped", "cosine", "exponential", "plateau", "onecycle", "clipped"].contains(&model),
            "{model}: {messages:?}"
        );
    }
}

/// What a training starts from by default is said, the seed and the order of the examples change what it finds, and a
/// start can be drawn.
#[test]
fn the_start_and_the_order_of_a_training() {
    let oracle = trainings();
    let (src, net) = (training_source(), &oracle["net"]);
    let u = |src: &str| trained("order", src, "net", net, &["U", "score"]).unwrap();
    let first = u(&src);
    assert!(first.2.iter().any(|m| m == "started from 0: u, v"), "{:?}", first.2);
    assert_eq!(u(&src).0["U"], first.0["U"], "the same seed");
    assert_ne!(u(&src.replace("EngineSeed = 7", "EngineSeed = 8")).0["U"], first.0["U"]);
    assert_ne!(
        u(&src.replace("EngineSeed = 7", "EngineSeed = 7, LibTorchShuffle = 0")).0["U"],
        first.0["U"]
    );
    let drawn = src.replace(
        "  let U₀ ∈ ℝ^{B×H},  V₀ ∈ ℝ^{H×C}\n",
        "  let V₀ ∈ ℝ^{H×C}\n  U₀ ≔ random(3; distribution = normal(0, 0.5), shape = (3, 5))\n",
    );
    let mut without = net.clone();
    without.as_object_mut().unwrap().remove("U0");
    // the sets H and C come with U0 in the helper: their members are fixed here
    let drawn = drawn.replace(
        "let N, B, H, C be sets",
        "let N, B be sets\n  let H = {h1, h2, h3, h4, h5},  C = {c1, c2, c3}",
    );
    let (got, ..) = trained("drawn", &drawn, "net", &without, &["U"]).unwrap();
    assert!(
        got["objective"].data[0] < 1.0 && got["U"] != first.0["U"],
        "{:?}",
        got["objective"]
    );
}

/// Dropout draws as torch draws it, only in the steps; the loss before and after and the outputs are without it.
#[test]
fn dropout_is_that_of_pytorch() {
    let oracle = trainings();
    let (src, case) = (training_source(), &oracle["dropped"]);
    let expected = &case["expected"];
    let run = |src: &str| trained("dropped", src, "dropped", case, &["U", "u", "V", "v", "score"]).unwrap();
    let (got, _, messages, _, curve) = run(&src);
    for name in ["U", "u", "V", "v", "objective"] {
        let (g, e) = (&got[name], tensor(&expected[name]));
        let worst = g
            .data
            .iter()
            .zip(&e.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            g.shape == e.shape && worst < 1e-10,
            "{name}: largest difference {worst:e}"
        );
    }
    let before = format!("loss before {:.6e}", expected["before"].as_f64().unwrap());
    assert!(messages.iter().any(|m| m.starts_with(&before)), "{messages:?}");
    // the loss after each epoch is without dropout, and draws nothing that the next epoch would miss
    same_curve("dropped", &curve, expected, got["objective"].data[0]);
    // without it the coefficients are others
    assert_ne!(run(&src.replace("p = 0.3", "p = 0")).0["U"], got["U"]);
}

/// What a training does not take, with its code (Language.md 10).
#[test]
fn what_a_training_refuses() {
    let oracle = trainings();
    let (src, case) = (training_source(), &oracle["regression"]);
    let refused = |from: &str, to: &str| {
        assert!(src.contains(from), "{from}");
        trained("refused", &src.replacen(from, to, 1), "regression", case, &["w"])
            .map(|a| a.0)
            .unwrap_err()
    };
    for (from, to, code, what) in [
        ("b ∈ ℝ}  mean(r", "b ∈ ℝ₊}  mean(r", "E013", "`b` has a bound"),
        ("b ∈ ℝ}  mean(r", "b ∈ ℤ}  mean(r", "E013", "`b` is a whole number"),
        (
            "mean(r ⊙ r)\n",
            "mean(r ⊙ r)\n  s.t.  cap: b ≤ 1\n",
            "E013",
            "takes no constraint",
        ),
        // `q` read by a formula the loss does not use: the translation lets it through (Language.md 8.5), the engine does not
        ("  r ≔ X w + b − y\n  min_{w ∈ ℝ^B, b ∈ ℝ}", "  r ≔ X w + b − y\n  z ≔ 2 q\n  min_{w ∈ ℝ^B, b, q ∈ ℝ}", "E032", "does not depend on `q`"),
        ("mean(r ⊙ r)\n", "r\n", "E014", "not a scalar"),
        (
            "EngineLearningRate = 0.1",
            "EngineLearningRate = 1e200",
            "E032",
            "the loss is not finite at step",
        ),
    ] {
        let (c, message) = refused(from, to);
        assert!(c == code && message.contains(what), "{to}: {c} {message}");
    }
    // `q` read by nothing is refused before any engine (Language.md 8.5)
    let unread = src.replacen("b ∈ ℝ}  mean(r", "b, q ∈ ℝ}  mean(r", 1);
    let d = translate(&unread, "test.math", &vocab(), &Options::default()).map(|_| ()).unwrap_err();
    assert!(d.iter().any(|d| d.code == "M045" && d.message.contains("`q`")), "{d:?}");
}
