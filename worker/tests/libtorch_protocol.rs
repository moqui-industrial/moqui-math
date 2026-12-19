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
            assert_eq!(ops.len(), 149, "{ops:?}");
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
            assert_eq!(code, "ENGINE_ERROR");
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
