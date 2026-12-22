//! `MmsmHighs` through the protocol (phase 3, section 4): the worker offers it with its operations, solves
//! `production_plan` of the corpus with an input over its data, writes the unknowns and the objective with their
//! sha256 and gives the status in `outcome` (protocol 6); an infeasible model is a status without outputs. Runs with
//! the feature `highs` (podman/test-worker.sh).
#![cfg(feature = "highs")]

use math_engines::tensor::{TensorData, read_npy, write_npy};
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
    let d = std::env::temp_dir().join(format!("mw-highs-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn defaults() -> BTreeMap<String, f64> {
    SeedVocabulary::load_from_component_dir(&component())
        .unwrap()
        .parameter_defaults()
        .into_iter()
        .collect()
}

fn compile(w: &mut Worker, dir: &Path, plan: &str, src: &str) -> ResponseKind {
    w.rpc(RequestKind::Compile {
        plan_id: plan.into(),
        engine: "MmsmHighs".into(),
        model_id: None,
        ir: ir_of(src),
        run_dir: dir.to_string_lossy().into_owned(),
        defaults: defaults(),
        choices: Default::default(),
        weights: vec![],
        contents: vec![],
    })
}

#[test]
fn production_plan_is_solved_through_the_protocol() {
    let dir = run_dir("plan");
    let mut w = Worker::start(&dir);
    match w.rpc(RequestKind::Hello { protocol: PROTOCOL }) {
        ResponseKind::Hello {
            engines, capabilities, ..
        } => {
            assert!(engines.iter().any(|e| e == "MmsmHighs"), "{engines:?}");
            assert!(capabilities["MmsmHighs"].iter().any(|o| o == "TtMaximize"));
        }
        other => panic!("{other:?}"),
    }
    let src = std::fs::read_to_string(component().join("test/math/production_plan.math")).unwrap();
    assert!(matches!(
        compile(&mut w, &dir, "plan@k1", &src),
        ResponseKind::Ok { .. }
    ));
    // b = (80, 80): the optimum moves to x = (80/3, 80/3), 40·80/3 + 30·80/3
    let b = write_npy(&TensorData {
        shape: vec![2],
        data: vec![80.0, 80.0],
        imaginary: None,
    });
    std::fs::write(dir.join("in_0.npy"), &b).unwrap();
    let r = w.rpc(RequestKind::Execute {
        plan_id: "plan@k1".into(),
        run_dir: dir.to_string_lossy().into_owned(),
        inputs: vec![InputRef {
            symbol: "b".into(),
            file: "in_0.npy".into(),
            sha256: sha(&b),
        }],
        sets: Default::default(),
        tuples: Default::default(),
        outputs: vec![],
    });
    let ResponseKind::Ok {
        outputs,
        outcome,
        messages,
        ..
    } = r
    else {
        panic!("{r:?}")
    };
    assert_eq!(outcome.as_deref(), Some("Solved"));
    assert!(messages.iter().any(|m| m.starts_with("HiGHS:")), "{messages:?}");
    let mut values = BTreeMap::new();
    for o in &outputs {
        let bytes = std::fs::read(dir.join(&o.file)).unwrap();
        assert_eq!(sha(&bytes), o.sha256);
        values.insert(o.symbol.clone(), read_npy(&bytes).unwrap().data);
    }
    let x = &values["x"];
    assert!(
        (x[0] - 80.0 / 3.0).abs() < 1e-7 && (x[1] - 80.0 / 3.0).abs() < 1e-7,
        "{x:?}"
    );
    assert!((values["objective"][0] - 70.0 * 80.0 / 3.0).abs() < 1e-6);
}

#[test]
fn an_infeasible_model_is_a_status_without_outputs() {
    let dir = run_dir("never");
    let mut w = Worker::start(&dir);
    let src = "definition Never \"never\" : LinearProgram, Optimisation
  max_{x ∈ ℝ}  x
  s.t.
    low:  x ≥ 3
    high: x ≤ 1
model never ≔ Never solved by Simplex
";
    assert!(matches!(
        compile(&mut w, &dir, "never@k1", src),
        ResponseKind::Ok { .. }
    ));
    let r = w.rpc(RequestKind::Execute {
        plan_id: "never@k1".into(),
        run_dir: dir.to_string_lossy().into_owned(),
        inputs: vec![],
        sets: Default::default(),
        tuples: Default::default(),
        outputs: vec![],
    });
    match r {
        ResponseKind::Ok { outputs, outcome, .. } => {
            assert!(outputs.is_empty());
            assert!(
                matches!(outcome.as_deref(), Some("Infeasible" | "InfeasibleOrUnbounded")),
                "{outcome:?}"
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_members_and_the_tuples_of_the_request_replace_those_of_the_model() {
    let dir = run_dir("path");
    let mut w = Worker::start(&dir);
    let src = std::fs::read_to_string(component().join("test/math/shortest_path.math")).unwrap();
    assert!(matches!(
        compile(&mut w, &dir, "path@k1", &src),
        ResponseKind::Ok { .. }
    ));
    let mut given = Vec::new();
    for (n, (symbol, data)) in [("c", vec![9.0, 1.0, 3.0]), ("b", vec![1.0, 0.0, -1.0])]
        .into_iter()
        .enumerate()
    {
        let bytes = write_npy(&TensorData {
            shape: vec![3],
            data,
            imaginary: None,
        });
        let file = format!("in_{n}.npy");
        std::fs::write(dir.join(&file), &bytes).unwrap();
        given.push(InputRef {
            symbol: symbol.into(),
            file,
            sha256: sha(&bytes),
        });
    }
    let name = |s: &str| s.to_string();
    let r = w.rpc(RequestKind::Execute {
        plan_id: "path@k1".into(),
        run_dir: dir.to_string_lossy().into_owned(),
        inputs: given,
        sets: [(name("V"), vec![name("s"), name("a"), name("t")])].into(),
        tuples: [(
            name("E"),
            vec![
                vec![name("s"), name("t")],
                vec![name("s"), name("a")],
                vec![name("a"), name("t")],
            ],
        )]
        .into(),
        outputs: vec![],
    });
    let ResponseKind::Ok { outputs, .. } = r else {
        panic!("{r:?}")
    };
    // s → a → t is 4 long, s → t is 9
    let value = |symbol: &str| {
        let o = outputs.iter().find(|o| o.symbol == symbol).unwrap();
        read_npy(&std::fs::read(dir.join(&o.file)).unwrap()).unwrap().data
    };
    assert!((value("objective")[0] - 4.0).abs() < 1e-9);
    assert_eq!(value("x"), [0.0, 1.0, 1.0]);
}
