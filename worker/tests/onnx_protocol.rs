//! `MmsmOnnx` through the protocol (phase 3, section 3): the worker offers it with its operations, takes the ONNX
//! graph of a `Compile` as a content file checked by sha256, runs the classifier of `test/fixtures/onnx` and writes
//! its output with its sha256; a graph whose sha256 is not the one given is refused. Runs with the feature `ort`
//! (podman/test-worker.sh).
#![cfg(feature = "ort")]

use math_engines::tensor::{read_npy, write_npy};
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

fn ir_of(src: &str) -> MathIr {
    let vocab = SeedVocabulary::load_from_component_dir(&component()).expect("seed vocabulary");
    let t = translate(src, "test.math", &vocab, &Options::default())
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
    /// The worker with an empty environment, as the supervisor starts it, but for the libraries' paths (the image
    /// sets them; the launcher of podman/ runs the image with its environment).
    fn start(run_dir: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_moqui-math-worker"))
            .current_dir(run_dir)
            .env_clear()
            .envs(std::env::vars().filter(|(k, _)| k == "LD_LIBRARY_PATH" || k == "ORT_DYLIB_PATH"))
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
    let d = std::env::temp_dir().join(format!("mw-onnx-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const CLASSIFIER: &str = "definition Classifier : DeepLearningModel, Inference
  let x ∈ ℝ^{1×8}
  f : ℝ^{1×8} → ℝ^{4}   implemented by \"onnx/classifier.onnx\" (Onnx)
  y ≔ f(x)
model classifier ≔ Classifier solved by Onnx
";

/// The graph as the supervisor writes it, `c_0.onnx`, with the sha256 given (the file's when `None`).
fn compile(w: &mut Worker, dir: &Path, plan: &str, claimed: Option<&str>) -> ResponseKind {
    let bytes = std::fs::read(component().join("test/fixtures/onnx/classifier.onnx")).unwrap();
    std::fs::write(dir.join("c_0.onnx"), &bytes).unwrap();
    w.rpc(RequestKind::Compile {
        plan_id: plan.into(),
        engine: "MmsmOnnx".into(),
        model_id: None,
        ir: ir_of(CLASSIFIER),
        run_dir: dir.to_string_lossy().into_owned(),
        defaults: BTreeMap::new(),
        choices: Default::default(),
        weights: vec![],
        contents: vec![InputRef {
            symbol: "Classifier_f".into(),
            file: "c_0.onnx".into(),
            sha256: claimed.map(str::to_string).unwrap_or_else(|| sha(&bytes)),
        }],
    })
}

#[test]
fn the_classifier_runs_through_the_protocol() {
    let dir = run_dir("classifier");
    let mut w = Worker::start(&dir);
    match w.rpc(RequestKind::Hello { protocol: PROTOCOL }) {
        ResponseKind::Hello {
            engines, capabilities, ..
        } => {
            assert!(engines.iter().any(|e| e == "MmsmOnnx"), "{engines:?}");
            let ops = &capabilities["MmsmOnnx"];
            assert!(ops.iter().any(|o| o == "TtOpaqueFunction") && ops.iter().any(|o| o == "TtTensorSoftmax"));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        compile(&mut w, &dir, "classifier@k1", None),
        ResponseKind::Ok { .. }
    ));
    let x = std::fs::read(component().join("test/fixtures/onnx/x.npy")).unwrap();
    let x = write_npy(&read_npy(&x).unwrap());
    std::fs::write(dir.join("in_0.npy"), &x).unwrap();
    let r = w.rpc(RequestKind::Execute {
        plan_id: "classifier@k1".into(),
        run_dir: dir.to_string_lossy().into_owned(),
        inputs: vec![InputRef {
            symbol: "x".into(),
            file: "in_0.npy".into(),
            sha256: sha(&x),
        }],
        sets: Default::default(),
        tuples: Default::default(),
        outputs: vec!["y".into()],
    });
    let ResponseKind::Ok { outputs, .. } = r else {
        panic!("{r:?}")
    };
    assert_eq!(outputs.len(), 1);
    let bytes = std::fs::read(dir.join(&outputs[0].file)).unwrap();
    assert_eq!(sha(&bytes), outputs[0].sha256);
    let y = read_npy(&bytes).unwrap();
    let expected = read_npy(&std::fs::read(component().join("test/fixtures/onnx/y_ort.npy")).unwrap()).unwrap();
    assert_eq!(y.shape, vec![4]);
    // the reference was written by ONNX Runtime as [1, 4]; the worker gives the declared shape (Language.md 8.6), so
    // the values are compared, all four of them
    let gap = math_engines::compare::largest_difference(&y.data, &expected.data).unwrap_or_else(|e| panic!("{e}"));
    assert!(gap < 1e-6, "{:?}", y.data);
}

#[test]
fn a_graph_whose_sha256_is_not_the_one_given_is_refused() {
    let dir = run_dir("sha");
    let mut w = Worker::start(&dir);
    let r = compile(&mut w, &dir, "classifier@k2", Some(&"0".repeat(64)));
    match r {
        ResponseKind::Error { code, message, .. } => {
            assert_eq!(code, "SECURITY_OR_HASH_ERROR");
            assert!(message.contains("c_0.onnx"), "{message}");
        }
        other => panic!("{other:?}"),
    }
}
