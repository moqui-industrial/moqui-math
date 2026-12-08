//! Isolated worker process (`moqui-math-worker`) for C/C++ backed math engines.
//!
//! Speaks line-delimited JSON (`math_worker_proto`) over stdin/stdout, never opens
//! network sockets, and confines all file reads/writes to the active `run_dir`.

mod engines;
mod selftest;

use math_ir::MathIr;
use math_worker_proto::{PROTOCOL, Request, RequestKind, Response, ResponseKind};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
use std::path::{Component, Path, PathBuf};

struct ResidentPlan {
    engine: String,
    model_id: Option<String>,
    ir: MathIr,
    run_dir: PathBuf,
}

/// The engines this build runs. None yet: the features `libtorch`, `ort`, `highs`, `scip`, `opencv`, `openfoam`
/// have no native dependency until M7–M8, and a `Hello` must not offer an engine that `Execute` cannot run.
fn enabled_engines() -> (Vec<String>, BTreeMap<String, Vec<String>>) {
    (Vec::new(), BTreeMap::new())
}

fn verify_path_under(run_dir: &Path, user_file: &str) -> Result<PathBuf, String> {
    let rel = Path::new(user_file);
    if rel.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!("path `{user_file}` escapes run_dir via `..`"));
    }
    let canon_root = std::fs::canonicalize(run_dir).map_err(|e| format!("invalid run_dir: {e}"))?;
    let cand = if rel.is_absolute() {
        rel.to_path_buf()
    } else {
        canon_root.join(rel)
    };
    let canon = std::fs::canonicalize(&cand).map_err(|e| format!("cannot resolve `{user_file}`: {e}"))?;
    if !canon.starts_with(&canon_root) {
        return Err(format!("path `{user_file}` resolves outside run_dir"));
    }
    Ok(canon)
}

fn verify_sha256(path: &Path, expected_hex: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let digest = Sha256::digest(&bytes);
    let actual: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    if actual != expected_hex {
        return Err(format!(
            "sha256 mismatch for {}: expected {expected_hex}, got {actual}",
            path.display()
        ));
    }
    Ok(())
}

/// Runs a compiled plan whose inputs were verified. No engine is built yet (M7–M8): the case of an OpenFOAM model
/// is still validated, so that a case without its boundary conditions is refused before any launch.
fn execute(plan: &ResidentPlan) -> ResponseKind {
    if plan.engine == "MmsmOpenFoam" {
        let model = plan.model_id.clone().unwrap_or_default();
        if let Err(message) = engines::validate_openfoam_case(&plan.ir, &model) {
            return ResponseKind::Error {
                code: "INVALID_CASE".into(),
                message,
                transformation_id: None,
            };
        }
    }
    ResponseKind::Error {
        code: "ENGINE_NOT_BUILT".into(),
        message: format!(
            "engine {} not built in this worker (native dependency missing, M7–M8)",
            plan.engine
        ),
        transformation_id: None,
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--self-test") {
        let checks = selftest::run();
        let mut failed = false;
        for (library, result) in &checks {
            match result {
                Ok(what) => println!("{library}: ok, {what}"),
                Err(why) => {
                    failed = true;
                    println!("{library}: FAILED, {why}");
                }
            }
        }
        if checks.is_empty() {
            println!("no native library in this build");
        }
        std::process::exit(i32::from(failed));
    }
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let mut plans: HashMap<String, ResidentPlan> = HashMap::new();
    let mut cache_hits: u64 = 0;

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        if line.trim().is_empty() {
            continue;
        }
        let req: Request = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                let err = Response {
                    id: 0,
                    kind: ResponseKind::Error {
                        code: "BAD_REQUEST".into(),
                        message: format!("invalid request JSON: {e}"),
                        transformation_id: None,
                    },
                };
                let _ = writeln!(stdout, "{}", serde_json::to_string(&err).unwrap());
                let _ = stdout.flush();
                continue;
            }
        };

        let mut should_exit = false;
        let kind = match req.kind {
            RequestKind::Hello { protocol } => {
                if protocol != PROTOCOL {
                    ResponseKind::Error {
                        code: "PROTOCOL_MISMATCH".into(),
                        message: format!("worker protocol {PROTOCOL} does not match server protocol {protocol}"),
                        transformation_id: None,
                    }
                } else {
                    let (engines, capabilities) = enabled_engines();
                    ResponseKind::Hello {
                        protocol: PROTOCOL,
                        worker_version: env!("CARGO_PKG_VERSION").to_string(),
                        engines,
                        capabilities,
                    }
                }
            }
            RequestKind::Compile {
                plan_id,
                engine,
                model_id,
                ir,
                run_dir,
            } => {
                if plans.contains_key(&plan_id) {
                    cache_hits += 1;
                    ResponseKind::Ok { outputs: vec![] }
                } else {
                    plans.insert(
                        plan_id,
                        ResidentPlan {
                            engine,
                            model_id,
                            ir,
                            run_dir: PathBuf::from(run_dir),
                        },
                    );
                    ResponseKind::Ok { outputs: vec![] }
                }
            }
            RequestKind::Execute {
                plan_id,
                inputs,
                outputs: _,
            } => {
                if let Some(plan) = plans.get(&plan_id) {
                    let mut err_msg = None;
                    for inp in &inputs {
                        match verify_path_under(&plan.run_dir, &inp.file).and_then(|p| verify_sha256(&p, &inp.sha256)) {
                            Ok(()) => {}
                            Err(e) => {
                                err_msg = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(msg) = err_msg {
                        ResponseKind::Error {
                            code: "SECURITY_OR_HASH_ERROR".into(),
                            message: msg,
                            transformation_id: None,
                        }
                    } else {
                        execute(plan)
                    }
                } else {
                    ResponseKind::Error {
                        code: "UNKNOWN_PLAN".into(),
                        message: format!("unknown plan `{plan_id}`"),
                        transformation_id: None,
                    }
                }
            }
            RequestKind::Release { plan_id } => {
                plans.remove(&plan_id);
                ResponseKind::Ok { outputs: vec![] }
            }
            RequestKind::Ping {} => ResponseKind::Pong {
                resident_plans: plans.len(),
                cache_hits,
            },
            RequestKind::Shutdown {} => {
                should_exit = true;
                ResponseKind::Ok { outputs: vec![] }
            }
        };

        let resp = Response { id: req.id, kind };
        let _ = writeln!(stdout, "{}", serde_json::to_string(&resp).unwrap());
        let _ = stdout.flush();
        if should_exit {
            break;
        }
    }
}
