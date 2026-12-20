//! Resident plans (docs/Worker.md, T7.3): a plan's data files are read once at `Compile`, a `Compile` of a plan the
//! worker holds reads nothing, and `Release` gives the memory back.

use math_engines::tensor::{TensorData, write_npy};
use math_ir::MathIr;
use math_worker_proto::{InputRef, PROTOCOL, Request, RequestKind, Response, ResponseKind};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    id: u64,
}

impl Worker {
    fn start(dir: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_moqui-math-worker"))
            .current_dir(dir)
            .env_clear()
            .envs(std::env::vars().filter(|(k, _)| k == "LD_LIBRARY_PATH"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut w = Self {
            child,
            stdin,
            stdout,
            id: 0,
        };
        assert!(matches!(
            w.rpc(RequestKind::Hello { protocol: PROTOCOL }),
            ResponseKind::Hello { .. }
        ));
        w
    }

    fn rpc(&mut self, kind: RequestKind) -> ResponseKind {
        self.id += 1;
        let line = serde_json::to_string(&Request { id: self.id, kind }).unwrap();
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
        let mut answer = String::new();
        self.stdout.read_line(&mut answer).unwrap();
        serde_json::from_str::<Response>(&answer).unwrap().kind
    }

    /// `(resident_plans, cache_hits, weight_files_read, resident_bytes)`.
    fn ping(&mut self) -> (usize, u64, u64, u64) {
        match self.rpc(RequestKind::Ping {}) {
            ResponseKind::Pong {
                resident_plans,
                cache_hits,
                weight_files_read,
                resident_bytes,
            } => (resident_plans, cache_hits, weight_files_read, resident_bytes),
            other => panic!("{other:?}"),
        }
    }

    fn compile(&mut self, plan: &str, dir: &Path, weights: Vec<InputRef>) -> ResponseKind {
        self.rpc(RequestKind::Compile {
            plan_id: plan.into(),
            engine: "MmsmLibTorch".into(),
            model_id: None,
            ir: MathIr::new(),
            run_dir: dir.to_string_lossy().into_owned(),
            defaults: Default::default(),
            choices: Default::default(),
            weights,
            contents: vec![],
        })
    }

    /// The process's resident memory in kB, from `/proc`.
    fn rss_kb(&self) -> u64 {
        let status = std::fs::read_to_string(format!("/proc/{}/status", self.child.id())).unwrap();
        status
            .lines()
            .find_map(|l| l.strip_prefix("VmRSS:"))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok())
            .unwrap()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.rpc(RequestKind::Shutdown {});
        let _ = self.child.wait();
    }
}

fn run_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mw-resident-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A data file of `n` values as `file`, with its reference.
fn weight(dir: &Path, symbol: &str, file: &str, n: usize) -> InputRef {
    let t = TensorData::new(vec![n], (0..n).map(|i| i as f64).collect()).unwrap();
    let bytes = write_npy(&t);
    std::fs::write(dir.join(file), &bytes).unwrap();
    InputRef {
        symbol: symbol.into(),
        file: file.into(),
        sha256: Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect(),
    }
}

#[test]
fn the_data_files_are_read_once_and_a_second_compile_reads_nothing() {
    let dir = run_dir("once");
    let weights = vec![weight(&dir, "W", "w_0.npy", 1000), weight(&dir, "b", "w_1.npy", 10)];
    let mut w = Worker::start(&dir);
    assert_eq!(w.ping(), (0, 0, 0, 0));
    assert!(matches!(
        w.compile("m@k1", &dir, weights.clone()),
        ResponseKind::Ok { .. }
    ));
    assert_eq!(w.ping(), (1, 0, 2, 1010 * 8));
    // the files are gone: a plan the worker holds does not need them
    std::fs::remove_file(dir.join("w_0.npy")).unwrap();
    assert!(matches!(w.compile("m@k1", &dir, weights), ResponseKind::Ok { .. }));
    assert_eq!(w.ping(), (1, 1, 2, 1010 * 8));
    assert!(matches!(
        w.rpc(RequestKind::Release { plan_id: "m@k1".into() }),
        ResponseKind::Ok { .. }
    ));
    assert_eq!(w.ping(), (0, 1, 2, 0));
    drop(w);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_data_file_with_another_sha256_or_outside_the_run_directory_is_refused_and_no_plan_is_kept() {
    let dir = run_dir("refused");
    let mut tampered = weight(&dir, "W", "w_0.npy", 10);
    tampered.sha256 = "0".repeat(64);
    let mut w = Worker::start(&dir);
    for weights in [
        vec![tampered],
        vec![InputRef {
            file: "../w_0.npy".into(),
            ..weight(&dir, "W", "w_0.npy", 10)
        }],
    ] {
        match w.compile("m@k1", &dir, weights) {
            ResponseKind::Error { code, .. } => assert_eq!(code, "SECURITY_OR_HASH_ERROR"),
            other => panic!("{other:?}"),
        }
        assert_eq!(w.ping().0, 0);
    }
    drop(w);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn release_gives_the_memory_back_within_ten_percent() {
    let dir = run_dir("memory");
    // 8 million values: 64 MB held, beyond the noise of the process's own memory
    let weights = vec![weight(&dir, "W", "w_0.npy", 8_000_000)];
    let mut w = Worker::start(&dir);
    w.ping();
    let before = w.rss_kb();
    assert!(matches!(w.compile("m@k1", &dir, weights), ResponseKind::Ok { .. }));
    let held = w.rss_kb();
    assert!(held > before + 60_000, "held {held} kB, before {before} kB");
    assert!(matches!(
        w.rpc(RequestKind::Release { plan_id: "m@k1".into() }),
        ResponseKind::Ok { .. }
    ));
    w.ping();
    let after = w.rss_kb();
    assert!(
        after * 10 <= before * 11,
        "after Release {after} kB, before {before} kB"
    );
    drop(w);
    let _ = std::fs::remove_dir_all(&dir);
}
