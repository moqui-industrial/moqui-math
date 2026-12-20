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
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

struct Plan {
    model_id: Option<String>,
    defaults: HashMap<String, f64>,
    ir: MathIr,
    /// The values of the model's data files, read at `Compile` (docs/Worker.md, Resident plans).
    weights: HashMap<String, math_engines::tensor::TensorData>,
}

/// A file of the run directory after its sha256.
fn checked(run_dir: &Path, r: &math_worker_proto::InputRef) -> Result<math_engines::tensor::TensorData, ResponseKind> {
    let bytes = std::fs::read(run_dir.join(&r.file)).map_err(|e| error("BAD_INPUT", format!("{}: {e}", r.file)))?;
    if sha(&bytes) != r.sha256 {
        return Err(error("SECURITY_OR_HASH_ERROR", format!("sha256 of {}", r.file)));
    }
    read_npy(&bytes).map_err(|e| error("BAD_INPUT", e))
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

fn execute(
    plan: &Plan,
    run_dir: &Path,
    inputs: &[math_worker_proto::InputRef],
    sets: Inputs,
    outputs: &[String],
) -> ResponseKind {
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
    let mut given = Inputs {
        tensors: plan.weights.clone(),
        ..sets
    };
    for i in inputs {
        match checked(run_dir, i) {
            Ok(t) => {
                given.tensors.insert(i.symbol.clone(), t);
            }
            Err(e) => return e,
        }
    }
    let req = PlanRequest {
        model_id: plan.model_id.clone(),
        outputs: outputs.to_vec(),
        defaults: plan.defaults.clone(),
        ..Default::default()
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
        if let Err(e) = std::fs::write(run_dir.join(&file), &bytes) {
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
    ResponseKind::Ok {
        outputs: refs,
        outcome: None,
        messages: vec![],
        measures: Default::default(),
        curve: Vec::new(),
    }
}

fn main() {
    let v99 = std::env::current_exe()
        .ok()
        .is_some_and(|p| p.to_string_lossy().contains("v99"));
    let mut plans: HashMap<String, Plan> = HashMap::new();
    let (mut cache_hits, mut weight_files_read) = (0u64, 0u64);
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
                versions: BTreeMap::new(),
            },
            RequestKind::Compile {
                plan_id,
                model_id,
                ir,
                run_dir,
                defaults,
                choices: _,
                weights,
                ..
            } => match plans.entry(plan_id) {
                Entry::Occupied(_) => {
                    cache_hits += 1;
                    ResponseKind::Ok {
                        outputs: vec![],
                        outcome: None,
                        messages: vec![],
                        measures: Default::default(),
                        curve: Vec::new(),
                    }
                }
                Entry::Vacant(slot) => {
                    weight_files_read += weights.len() as u64;
                    let read: Result<HashMap<_, _>, _> = weights
                        .iter()
                        .map(|w| checked(&PathBuf::from(&run_dir), w).map(|t| (w.symbol.clone(), t)))
                        .collect();
                    match read {
                        Ok(weights) => {
                            slot.insert(Plan {
                                model_id,
                                defaults: defaults.into_iter().collect(),
                                ir,
                                weights,
                            });
                            ResponseKind::Ok {
                        outputs: vec![],
                        outcome: None,
                        messages: vec![],
                        measures: Default::default(),
                        curve: Vec::new(),
                    }
                        }
                        Err(e) => e,
                    }
                }
            },
            RequestKind::Execute {
                plan_id,
                run_dir,
                inputs,
                sets,
                tuples,
                outputs,
            } => match plans.get(&plan_id) {
                Some(p) => {
                    let given = Inputs {
                        sets: sets.into_iter().collect(),
                        tuples: tuples.into_iter().collect(),
                        ..Default::default()
                    };
                    execute(p, Path::new(&run_dir), &inputs, given, &outputs)
                }
                None => error("UNKNOWN_PLAN", plan_id),
            },
            RequestKind::Release { plan_id } => {
                plans.remove(&plan_id);
                ResponseKind::Ok {
                        outputs: vec![],
                        outcome: None,
                        messages: vec![],
                        measures: Default::default(),
                        curve: Vec::new(),
                    }
            }
            RequestKind::Ping {} => ResponseKind::Pong {
                resident_plans: plans.len(),
                cache_hits,
                weight_files_read,
                resident_bytes: plans
                    .values()
                    .flat_map(|p| p.weights.values())
                    .map(|t| t.data.len() as u64 * 8)
                    .sum(),
            },
            RequestKind::Shutdown {} => {
                exit = true;
                ResponseKind::Ok {
                        outputs: vec![],
                        outcome: None,
                        messages: vec![],
                        measures: Default::default(),
                        curve: Vec::new(),
                    }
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
