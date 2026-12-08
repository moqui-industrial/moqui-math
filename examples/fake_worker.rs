//! A fake `moqui-math-worker` for the supervisor's tests (T6.3): built by `cargo test` as an example, never by the
//! host. It speaks the real protocol and computes with the reference executor, so a run through it has true values.
//! Its misbehaviour is chosen by the run, not by the environment (the supervisor clears it):
//! - a model whose id starts with `crash` exits in the middle of `Execute`;
//! - `hang` never answers `Execute`; `slow` answers after 300 ms;
//! - `badsha` declares a sha256 that is not the file's; `escape` names an output outside the run directory;
//! - an executable whose name contains `v99` answers `Hello` with protocol 99.

use math_engines::tensor::{read_npy, write_npy};
use math_engines::{Inputs, MathProvider, PlanRequest, ReferenceProvider, RunBudget};
use math_ir::MathIr;
use math_worker_proto::{OutputRef, PROTOCOL, Request, RequestKind, Response, ResponseKind};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
use std::path::PathBuf;

struct Plan {
    model_id: Option<String>,
    defaults: HashMap<String, f64>,
    ir: MathIr,
    run_dir: PathBuf,
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn error(code: &str, message: String) -> ResponseKind {
    ResponseKind::Error {
        code: code.into(),
        message,
        transformation_id: None,
    }
}

fn execute(plan: &Plan, inputs: &[math_worker_proto::InputRef], outputs: &[String]) -> ResponseKind {
    let model = plan.model_id.clone().unwrap_or_default();
    if model.starts_with("crash") {
        std::process::exit(3);
    }
    if model.starts_with("hang") {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
    }
    if model.starts_with("slow") {
        std::thread::sleep(std::time::Duration::from_millis(300));
    }
    let mut given = Inputs::default();
    for i in inputs {
        let bytes = match std::fs::read(plan.run_dir.join(&i.file)) {
            Ok(b) => b,
            Err(e) => return error("BAD_INPUT", format!("{}: {e}", i.file)),
        };
        if sha(&bytes) != i.sha256 {
            return error("SECURITY_OR_HASH_ERROR", format!("sha256 of {}", i.file));
        }
        match read_npy(&bytes) {
            Ok(t) => {
                given.tensors.insert(i.symbol.clone(), t);
            }
            Err(e) => return error("BAD_INPUT", e),
        }
    }
    let req = PlanRequest {
        model_id: plan.model_id.clone(),
        outputs: outputs.to_vec(),
        defaults: plan.defaults.clone(),
    };
    let out = ReferenceProvider
        .compile(&plan.ir, &req)
        .and_then(|mut p| p.execute(&given, &RunBudget::new(60, 1 << 30)));
    let out = match out {
        Ok(o) => o,
        Err(e) => {
            return ResponseKind::Error {
                code: "ENGINE_ERROR".into(),
                message: e.message,
                transformation_id: e.record,
            };
        }
    };
    let mut refs = Vec::new();
    let mut names: Vec<&String> = out.tensors.keys().collect();
    names.sort();
    for (n, name) in names.into_iter().enumerate() {
        let t = &out.tensors[name];
        let bytes = write_npy(t);
        let file = format!("out_{n}.npy");
        if let Err(e) = std::fs::write(plan.run_dir.join(&file), &bytes) {
            return error("IO", e.to_string());
        }
        let mut sha256 = sha(&bytes);
        if model.starts_with("badsha") {
            sha256 = "0".repeat(64);
        }
        let file = if model.starts_with("escape") {
            format!("../{file}")
        } else {
            file
        };
        refs.push(OutputRef {
            symbol: name.clone(),
            file,
            shape: t.shape.clone(),
            dtype: "float64".into(),
            sha256,
        });
    }
    ResponseKind::Ok { outputs: refs }
}

fn main() {
    let v99 = std::env::current_exe()
        .ok()
        .is_some_and(|p| p.to_string_lossy().contains("v99"));
    let mut plans: HashMap<String, Plan> = HashMap::new();
    let mut stdout = std::io::stdout();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        // a request it cannot read is answered, as by the real worker: never left waiting
        let req = match serde_json::from_str::<Request>(&line) {
            Ok(r) => r,
            Err(e) => {
                let bad = Response {
                    id: 0,
                    kind: error("BAD_REQUEST", format!("invalid request JSON: {e}")),
                };
                let _ = writeln!(stdout, "{}", serde_json::to_string(&bad).unwrap());
                let _ = stdout.flush();
                continue;
            }
        };
        let mut exit = false;
        let kind = match req.kind {
            RequestKind::Hello { .. } => ResponseKind::Hello {
                protocol: if v99 { 99 } else { PROTOCOL },
                worker_version: "fake".into(),
                engines: vec!["MmsmLibTorch".into()],
                capabilities: BTreeMap::new(),
            },
            RequestKind::Compile {
                plan_id,
                model_id,
                ir,
                run_dir,
                defaults,
                ..
            } => {
                plans.insert(
                    plan_id,
                    Plan {
                        model_id,
                        defaults: defaults.into_iter().collect(),
                        ir,
                        run_dir: PathBuf::from(run_dir),
                    },
                );
                ResponseKind::Ok { outputs: vec![] }
            }
            RequestKind::Execute {
                plan_id,
                inputs,
                outputs,
            } => match plans.get(&plan_id) {
                Some(p) => execute(p, &inputs, &outputs),
                None => error("UNKNOWN_PLAN", plan_id),
            },
            RequestKind::Release { plan_id } => {
                plans.remove(&plan_id);
                ResponseKind::Ok { outputs: vec![] }
            }
            RequestKind::Ping {} => ResponseKind::Pong {
                resident_plans: plans.len(),
                cache_hits: 0,
            },
            RequestKind::Shutdown {} => {
                exit = true;
                ResponseKind::Ok { outputs: vec![] }
            }
        };
        let _ = writeln!(
            stdout,
            "{}",
            serde_json::to_string(&Response { id: req.id, kind }).unwrap()
        );
        let _ = stdout.flush();
        if exit {
            break;
        }
    }
}
