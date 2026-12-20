//! Isolated worker process (`moqui-math-worker`) for C/C++ backed math engines.
//!
//! Speaks line-delimited JSON (`math_worker_proto`) over stdin/stdout, never opens
//! network sockets, and confines all file reads/writes to the active `run_dir`.

#[cfg(feature = "highs")]
mod highs_engine;
#[cfg(feature = "scip")]
mod scip_engine;
#[cfg(feature = "libtorch")]
mod libtorch;
#[cfg(feature = "ort")]
mod onnx;
mod sandbox;
mod selftest;
#[cfg(feature = "libtorch")]
mod training;

use math_ir::MathIr;
use math_worker_proto::{InputRef, OutputRef, PROTOCOL, Request, RequestKind, Response, ResponseKind};
use sha2::{Digest, Sha256};
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
use std::path::{Component, Path, PathBuf};

/// A compiled plan, kept until `Release` with its data files' values (docs/Worker.md, Resident plans).
struct ResidentPlan {
    engine: String,
    #[cfg_attr(not(any(feature = "libtorch", feature = "ort")), allow(dead_code))]
    model_id: Option<String>,
    #[cfg_attr(not(any(feature = "libtorch", feature = "ort")), allow(dead_code))]
    ir: MathIr,
    #[cfg_attr(not(any(feature = "libtorch", feature = "ort")), allow(dead_code))]
    defaults: BTreeMap<String, f64>,
    /// The seed's choice of each choice setting (`LibTorchOptimizer`).
    #[cfg_attr(not(feature = "libtorch"), allow(dead_code))]
    choices: BTreeMap<String, String>,
    /// The values of the model's data files, read once at `Compile`.
    weights: math_engines::Inputs,
    /// The files of the model's contents (ONNX graphs), by content id, read and checked once at `Compile`.
    #[cfg(feature = "ort")]
    graphs: onnx::Graphs,
}

impl ResidentPlan {
    fn bytes(&self) -> u64 {
        let weights: u64 = self.weights.tensors.values().map(|t| t.data.len() as u64 * 8).sum();
        #[cfg(feature = "ort")]
        let weights = weights + self.graphs.bytes.values().map(|b| b.len() as u64).sum::<u64>();
        weights
    }
}

/// The files of a `Compile`'s contents, each read after its path and sha256 are checked.
fn read_contents(run_dir: &Path, contents: &[InputRef]) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut files = BTreeMap::new();
    for c in contents {
        let path = verify_path_under(run_dir, &c.file)?;
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", c.file))?;
        let actual = sha256_hex(&bytes);
        if actual != c.sha256 {
            return Err(format!("sha256 mismatch for {}: expected {}, got {actual}", c.file, c.sha256));
        }
        files.insert(c.symbol.clone(), bytes);
    }
    Ok(files)
}

/// An array of the protocol, which has real numbers only (docs/Worker.md).
fn read_real(bytes: &[u8]) -> Result<math_engines::tensor::TensorData, String> {
    let t = math_engines::tensor::read_npy(bytes)?;
    match t.imaginary {
        Some(_) => Err("complex numbers, and the protocol has real ones".into()),
        None => Ok(t),
    }
}

/// The data files of a `Compile`, each read after its path and sha256 are checked.
fn read_weights(run_dir: &Path, weights: &[InputRef]) -> Result<math_engines::Inputs, String> {
    let mut values = math_engines::Inputs::default();
    for w in weights {
        let path = verify_path_under(run_dir, &w.file)?;
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", w.file))?;
        let actual = sha256_hex(&bytes);
        if actual != w.sha256 {
            return Err(format!(
                "sha256 mismatch for {}: expected {}, got {actual}",
                w.file, w.sha256
            ));
        }
        let t = read_real(&bytes).map_err(|e| format!("{}: {e}", w.file))?;
        values.tensors.insert(w.symbol.clone(), t);
    }
    Ok(values)
}

/// The engines this build runs, with the operations each runs. A `Hello` offers an engine only when `Execute` runs
/// it: `MmsmLibTorch` with the feature `libtorch`, `MmsmOnnx` with `ort`, `MmsmHighs` with `highs`, `MmsmScip` with
/// `scip`.
fn enabled_engines() -> (Vec<String>, BTreeMap<String, Vec<String>>, BTreeMap<String, String>) {
    #[allow(unused_mut)]
    let mut engines: BTreeMap<String, Vec<String>> = BTreeMap::new();
    // the library behind each engine, as the Containerfile installs it (docs/Worker.md)
    #[allow(unused_mut)]
    let mut versions: BTreeMap<String, String> = BTreeMap::new();
    #[cfg(feature = "libtorch")]
    versions.insert("MmsmLibTorch".into(), "LibTorch 2.15.0 (CPU), tch 0.27.0".into());
    #[cfg(feature = "ort")]
    versions.insert("MmsmOnnx".into(), "ONNX Runtime 1.31.0, ort 2.0.0-rc.15".into());
    #[cfg(feature = "highs")]
    versions.insert("MmsmHighs".into(), "HiGHS 1.16.0, highs 2.4.0".into());
    #[cfg(feature = "scip")]
    versions.insert("MmsmScip".into(), "SCIP 10.0.2, russcip 0.11.0".into());
    #[cfg(feature = "libtorch")]
    engines.insert(
        "MmsmLibTorch".into(),
        libtorch::OPERATIONS.iter().map(|o| o.to_string()).collect(),
    );
    #[cfg(feature = "ort")]
    engines.insert("MmsmOnnx".into(), onnx::operations());
    #[cfg(feature = "highs")]
    engines.insert(
        "MmsmHighs".into(),
        highs_engine::OPERATIONS.iter().map(|o| o.to_string()).collect(),
    );
    #[cfg(feature = "scip")]
    engines.insert(
        "MmsmScip".into(),
        scip_engine::OPERATIONS.iter().map(|o| o.to_string()).collect(),
    );
    (engines.keys().cloned().collect(), engines, versions)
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

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn refused(code: &str, message: String, transformation_id: Option<String>) -> ResponseKind {
    ResponseKind::Error {
        code: code.into(),
        message,
        transformation_id,
    }
}

/// What an engine gives: its values by symbol, and the status and messages of a solver (none for a computation).
#[cfg_attr(not(any(feature = "libtorch", feature = "ort", feature = "highs", feature = "scip")), allow(dead_code))]
struct Solved {
    tensors: BTreeMap<String, math_engines::tensor::TensorData>,
    status: Option<String>,
    messages: Vec<String>,
    /// What the run measured, by field of `MathModelPerf`.
    measures: BTreeMap<String, f64>,
    /// The curve of a training.
    curve: Vec<[f64; 3]>,
}

#[cfg_attr(not(feature = "ort"), allow(dead_code))]
fn computed(tensors: BTreeMap<String, math_engines::tensor::TensorData>) -> Solved {
    Solved {
        tensors,
        status: None,
        messages: Vec::new(),
        measures: BTreeMap::new(),
        curve: Vec::new(),
    }
}

/// An engine on tensors: its inputs read from the verified `.npy` files, its outputs written as `out_<n>.npy` in the
/// run directory, each with its sha256 (docs/Worker.md).
#[cfg_attr(not(any(feature = "libtorch", feature = "ort", feature = "highs", feature = "scip")), allow(dead_code))]
fn tensor_engine(
    weights: &mut math_engines::Inputs,
    run_dir: &Path,
    inputs: &[InputRef],
    engine: impl FnOnce(&math_engines::Inputs) -> Result<Solved, math_engines::MathError>,
) -> ResponseKind {
    // the plan's values with the run's inputs over them, given back to the plan after the run
    let mut given = std::mem::take(weights);
    let mut covered = Vec::new();
    let restore =
        |weights: &mut math_engines::Inputs, mut given: math_engines::Inputs, covered: Vec<(String, Option<_>)>| {
            for (symbol, before) in covered {
                match before {
                    Some(t) => given.tensors.insert(symbol, t),
                    None => given.tensors.remove(&symbol),
                };
            }
            *weights = given;
        };
    for i in inputs {
        let read = verify_path_under(run_dir, &i.file)
            .and_then(|p| std::fs::read(&p).map_err(|e| format!("{}: {e}", i.file)))
            .and_then(|bytes| read_real(&bytes).map_err(|e| format!("{}: {e}", i.file)));
        match read {
            Ok(t) => {
                let before = given.tensors.insert(i.symbol.clone(), t);
                covered.push((i.symbol.clone(), before));
            }
            Err(e) => {
                restore(weights, given, covered);
                return refused("BAD_INPUT", e, None);
            }
        }
    }
    let out = engine(&given);
    restore(weights, given, covered);
    let Solved {
        tensors: out,
        status: outcome,
        messages,
        measures,
        curve,
    } = match out {
        Ok(out) => out,
        Err(e) => return refused(e.code.unwrap_or("ENGINE_ERROR"), e.message, e.record),
    };
    let mut refs = Vec::new();
    for (n, (symbol, t)) in out.iter().enumerate() {
        let bytes = math_engines::tensor::write_npy(t);
        let file = format!("out_{n}.npy");
        if let Err(e) = std::fs::write(run_dir.join(&file), &bytes) {
            return refused("IO", format!("{file}: {e}"), None);
        }
        refs.push(OutputRef {
            symbol: symbol.clone(),
            file,
            shape: t.shape.clone(),
            dtype: "float64".into(),
            sha256: sha256_hex(&bytes),
        });
    }
    ResponseKind::Ok {
        outputs: refs,
        outcome,
        messages,
        measures,
        curve,
    }
}

/// Runs a compiled plan whose inputs were verified.
#[allow(unused_variables)]
fn execute(plan: &mut ResidentPlan, run_dir: &Path, inputs: &[InputRef], outputs: &[String]) -> ResponseKind {
    #[cfg(feature = "libtorch")]
    if plan.engine == "MmsmLibTorch" {
        return tensor_engine(&mut plan.weights, run_dir, inputs, |given| {
            libtorch::run(&plan.ir, plan.model_id.as_deref(), &plan.defaults, &plan.choices, given, outputs).map(|r| Solved {
                tensors: r.tensors,
                status: r.status,
                messages: r.messages,
                measures: r.measures,
                curve: r.curve,
            })
        });
    }
    #[cfg(feature = "ort")]
    if plan.engine == "MmsmOnnx" {
        let ResidentPlan {
            weights,
            graphs,
            ir,
            model_id,
            defaults,
            ..
        } = plan;
        return tensor_engine(weights, run_dir, inputs, |given| {
            onnx::run(ir, model_id.as_deref(), defaults, given, outputs, graphs).map(computed)
        });
    }
    #[cfg(feature = "highs")]
    if plan.engine == "MmsmHighs" {
        return tensor_engine(&mut plan.weights, run_dir, inputs, |given| {
            highs_engine::run(&plan.ir, plan.model_id.as_deref(), &plan.defaults, given, outputs).map(|s| Solved {
                tensors: s.tensors,
                status: Some(s.status),
                messages: s.messages,
                measures: BTreeMap::new(),
                curve: Vec::new(),
            })
        });
    }
    #[cfg(feature = "scip")]
    if plan.engine == "MmsmScip" {
        return tensor_engine(&mut plan.weights, run_dir, inputs, |given| {
            scip_engine::run(&plan.ir, plan.model_id.as_deref(), &plan.defaults, given, outputs).map(|s| Solved {
                tensors: s.tensors,
                status: Some(s.status),
                messages: s.messages,
                measures: BTreeMap::new(),
                curve: Vec::new(),
            })
        });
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
        let held = sandbox::enter(None, std::env::args());
        let mut checks = selftest::run();
        checks.push(("memory", held.memory));
        checks.push(("files and network", held.files_and_network.and_then(|_| sandbox::check())));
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
        std::process::exit(i32::from(failed));
    }
    // the supervisor starts the worker in the run root
    let held = sandbox::enter(std::env::current_dir().ok().as_deref(), std::env::args());
    for problem in [held.files_and_network.err(), held.memory.err()].into_iter().flatten() {
        eprintln!("moqui-math-worker: {problem}");
    }
    sandbox::end_with_the_supervisor();
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let mut plans: HashMap<String, ResidentPlan> = HashMap::new();
    let mut cache_hits: u64 = 0;
    let mut weight_files_read: u64 = 0;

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
                    let (engines, capabilities, versions) = enabled_engines();
                    ResponseKind::Hello {
                        protocol: PROTOCOL,
                        worker_version: env!("CARGO_PKG_VERSION").to_string(),
                        engines,
                        capabilities,
                        versions,
                    }
                }
            }
            RequestKind::Compile {
                plan_id,
                engine,
                model_id,
                ir,
                run_dir,
                defaults,
                choices,
                weights,
                contents,
            } => match plans.entry(plan_id) {
                Entry::Occupied(_) => {
                    cache_hits += 1;
                    ResponseKind::Ok {
                        outputs: vec![],
                        outcome: None,
                        messages: vec![],
                        measures: BTreeMap::new(),
                        curve: Vec::new(),
                    }
                }
                Entry::Vacant(slot) => {
                    weight_files_read += weights.len() as u64;
                    let run_dir = PathBuf::from(run_dir);
                    match read_weights(&run_dir, &weights).and_then(|w| Ok((w, read_contents(&run_dir, &contents)?))) {
                        #[cfg_attr(not(feature = "ort"), allow(unused_variables))]
                        Ok((values, files)) => {
                            slot.insert(ResidentPlan {
                                engine,
                                model_id,
                                ir,
                                defaults,
                                choices,
                                weights: values,
                                #[cfg(feature = "ort")]
                                graphs: onnx::Graphs::new(files),
                            });
                            ResponseKind::Ok {
                        outputs: vec![],
                        outcome: None,
                        messages: vec![],
                        measures: BTreeMap::new(),
                        curve: Vec::new(),
                    }
                        }
                        Err(message) => refused("SECURITY_OR_HASH_ERROR", message, None),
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
            } => {
                let run_dir = PathBuf::from(run_dir);
                if let Some(plan) = plans.get_mut(&plan_id) {
                    let mut err_msg = None;
                    for inp in &inputs {
                        match verify_path_under(&run_dir, &inp.file).and_then(|p| verify_sha256(&p, &inp.sha256)) {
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
                        // the run's members and tuples, for this run only
                        plan.weights.sets = sets.into_iter().collect();
                        plan.weights.tuples = tuples.into_iter().collect();
                        execute(plan, &run_dir, &inputs, &outputs)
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
                ResponseKind::Ok {
                        outputs: vec![],
                        outcome: None,
                        messages: vec![],
                        measures: BTreeMap::new(),
                        curve: Vec::new(),
                    }
            }
            RequestKind::Ping {} => ResponseKind::Pong {
                resident_plans: plans.len(),
                cache_hits,
                weight_files_read,
                resident_bytes: plans.values().map(ResidentPlan::bytes).sum(),
            },
            RequestKind::Shutdown {} => {
                should_exit = true;
                ResponseKind::Ok {
                        outputs: vec![],
                        outcome: None,
                        messages: vec![],
                        measures: BTreeMap::new(),
                        curve: Vec::new(),
                    }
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
