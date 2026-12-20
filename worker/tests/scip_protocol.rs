//! `MmsmScip` through the protocol (phase 3, section 5): the worker offers it with its operations, solves a MINLP with
//! an input over its data, writes the unknowns and the objective with their sha256 and gives the status in `outcome`;
//! an infeasible model is a status without outputs. Runs with the feature `scip` (podman/test-worker.sh).
#![cfg(feature = "scip")]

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
    let d = std::env::temp_dir().join(format!("mw-scip-{}-{name}", std::process::id()));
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
        engine: "MmsmScip".into(),
        model_id: None,
        ir: ir_of(src),
        run_dir: dir.to_string_lossy().into_owned(),
        defaults: defaults(),
        choices: Default::default(),
        weights: vec![],
        contents: vec![],
    })
}

const AREA: &str = "definition Area \"integer area\" : MixedIntegerQuadraticProgram, Optimisation
  let L ∈ ℝ₊
  max_{x, y ∈ ℤ}  x y
  s.t.
    side:  x + 3y ≤ L
    c:  x ≥ 0
    d:  y ≥ 0
model area ≔ Area solved by Scip
  where L = 14
";

#[test]
fn a_minlp_is_solved_through_the_protocol() {
    let dir = run_dir("area");
    let mut w = Worker::start(&dir);
    match w.rpc(RequestKind::Hello { protocol: PROTOCOL }) {
        ResponseKind::Hello {
            engines,
            capabilities,
            versions,
            ..
        } => {
            assert!(engines.iter().any(|e| e == "MmsmScip"), "{engines:?}");
            assert!(versions["MmsmScip"].starts_with("SCIP 10.0.2"), "{versions:?}");
            assert!(capabilities["MmsmScip"].iter().any(|o| o == "TtTensorExp"));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        compile(&mut w, &dir, "area@k1", AREA),
        ResponseKind::Ok { .. }
    ));
    // L = 20: y = 1…6 give x = 17, 14, 11, 8, 5, 2 and x y = 17, 28, 33, 32, 25, 12
    let l = write_npy(&TensorData {
        shape: vec![],
        data: vec![20.0],
        imaginary: None,
    });
    std::fs::write(dir.join("in_0.npy"), &l).unwrap();
    let r = w.rpc(RequestKind::Execute {
        plan_id: "area@k1".into(),
        run_dir: dir.to_string_lossy().into_owned(),
        inputs: vec![InputRef {
            symbol: "L".into(),
            file: "in_0.npy".into(),
            sha256: sha(&l),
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
    assert!(messages.iter().any(|m| m.starts_with("SCIP:")), "{messages:?}");
    let mut values = BTreeMap::new();
    for o in &outputs {
        let bytes = std::fs::read(dir.join(&o.file)).unwrap();
        assert_eq!(sha(&bytes), o.sha256);
        values.insert(o.symbol.clone(), read_npy(&bytes).unwrap().data);
    }
    assert_eq!((values["x"][0], values["y"][0]), (11.0, 3.0));
    assert_eq!(values["objective"][0], 33.0);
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
model never ≔ Never solved by Scip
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
