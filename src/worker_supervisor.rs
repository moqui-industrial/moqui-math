//! Worker process supervisor (T6.3, T6.4, Correzioni F).
//!
//! A [`Supervisor`] keeps up to `worker-processes` worker processes, started at the first run that needs one, one
//! request at a time each. Every process answers `Hello` with the protocol version before use; a process idle for
//! more than a second is pinged before it is used again, and one idle past `worker-idle-seconds` is stopped. A reply
//! that does not come within the run's time is a timeout: the process is killed. A process that dies is a crash. In
//! both cases the next run starts a new process after a backoff of 1, 2, 4, … up to 60 seconds, counted from the
//! failures in a row. A run writes its inputs as `.npy` files in its run directory with their sha256, sends
//! `Compile` and `Execute`, and reads the outputs back only after checking that each file is under the run directory,
//! has the sha256 the worker gave, and has the shape it declared.

use crate::conf::MathConf;
use math_engines::tensor::{TensorData, read_npy, write_npy};
use math_engines::{Inputs, Outputs};
use math_ir::MathIr;
use math_worker_proto::{InputRef, OutputRef, PROTOCOL, Request, RequestKind, Response, ResponseKind};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// Why a run on the worker did not give outputs.
#[derive(Debug, Clone, PartialEq)]
pub enum WorkerFailure {
    /// No worker to run on: not installed, it would not start, or its protocol is another.
    Unavailable(String),
    /// The process died during the run.
    Crashed(String),
    /// No reply within the run's time: the process was killed.
    Timeout(Duration),
    /// The worker answered with an error.
    Refused {
        code: String,
        message: String,
        transformation_id: Option<String>,
    },
    /// An output file failed its checks (path, sha256, shape).
    BadOutput(String),
}

impl std::fmt::Display for WorkerFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(m) => write!(f, "worker non disponibile: {m}"),
            Self::Crashed(m) => write!(f, "il worker è terminato durante la run: {m}"),
            Self::Timeout(d) => write!(
                f,
                "il worker non ha risposto entro {} ms: processo terminato",
                d.as_millis()
            ),
            Self::Refused { code, message, .. } => write!(f, "il worker ha rifiutato la run ({code}): {message}"),
            Self::BadOutput(m) => write!(f, "output del worker rifiutato: {m}"),
        }
    }
}

/// What a supervisor needs from the conf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupervisorConf {
    pub worker_path: PathBuf,
    pub run_root: PathBuf,
    pub processes: usize,
    pub idle: Duration,
}

/// One process of the worker, with a thread that reads its replies.
struct Client {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    next_id: u64,
    engines: Vec<String>,
    last_used: Instant,
}

impl Client {
    /// Starts the worker with an empty environment in `run_root` and checks its `Hello`.
    fn spawn(conf: &SupervisorConf) -> Result<Self, WorkerFailure> {
        std::fs::create_dir_all(&conf.run_root)
            .map_err(|e| WorkerFailure::Unavailable(format!("run-root {}: {e}", conf.run_root.display())))?;
        let mut child = Command::new(&conf.worker_path)
            .current_dir(&conf.run_root)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| WorkerFailure::Unavailable(format!("avvio di {}: {e}", conf.worker_path.display())))?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut client = Self {
            child,
            stdin,
            lines,
            next_id: 1,
            engines: Vec::new(),
            last_used: Instant::now(),
        };
        let hello = client.request(RequestKind::Hello { protocol: PROTOCOL }, Duration::from_secs(10));
        let refuse = |mut c: Client, why: String| {
            c.kill();
            Err(WorkerFailure::Unavailable(why))
        };
        match hello {
            Ok(ResponseKind::Hello { protocol, engines, .. }) if protocol == PROTOCOL => {
                client.engines = engines;
                Ok(client)
            }
            Ok(ResponseKind::Hello { protocol, .. }) => refuse(
                client,
                format!("protocollo del worker {protocol}, del server {PROTOCOL}: versioni diverse"),
            ),
            Ok(ResponseKind::Error { code, message, .. }) => {
                refuse(client, format!("Hello rifiutato ({code}): {message}"))
            }
            Ok(other) => refuse(client, format!("risposta inattesa a Hello: {other:?}")),
            Err(e) => {
                client.kill();
                Err(WorkerFailure::Unavailable(format!("Hello senza risposta: {e}")))
            }
        }
    }

    /// One request and its reply within `timeout`; past it the process is killed.
    fn request(&mut self, kind: RequestKind, timeout: Duration) -> Result<ResponseKind, WorkerFailure> {
        let id = self.next_id;
        self.next_id += 1;
        let line = serde_json::to_string(&Request { id, kind }).expect("a request serializes");
        if writeln!(self.stdin, "{line}").and_then(|_| self.stdin.flush()).is_err() {
            return Err(WorkerFailure::Crashed(self.exit_status()));
        }
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => {
                    let resp: Response = serde_json::from_str(&line)
                        .map_err(|e| WorkerFailure::Crashed(format!("risposta non leggibile `{line}`: {e}")))?;
                    if resp.id == id || resp.id == 0 {
                        self.last_used = Instant::now();
                        return Ok(resp.kind);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    self.kill();
                    return Err(WorkerFailure::Timeout(timeout));
                }
                Err(RecvTimeoutError::Disconnected) => return Err(WorkerFailure::Crashed(self.exit_status())),
            }
        }
    }

    fn exit_status(&mut self) -> String {
        match self.child.wait() {
            Ok(s) => format!("processo uscito con {s}"),
            Err(e) => format!("processo non più raggiungibile: {e}"),
        }
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn shutdown(mut self) {
        let _ = self.request(RequestKind::Shutdown {}, Duration::from_secs(2));
        self.kill();
    }
}

#[derive(Default)]
struct Slot {
    client: Option<Client>,
    failures: u32,
    retry_at: Option<Instant>,
}

/// The wait before starting a process again after `failures` failures in a row: 1, 2, 4, … 60 seconds.
pub fn backoff(failures: u32) -> Duration {
    if failures == 0 {
        return Duration::ZERO;
    }
    Duration::from_secs(1u64 << (failures - 1).min(6)).min(Duration::from_secs(60))
}

impl Slot {
    /// A live process: the one there (pinged if idle for a while), else a new one after the backoff.
    fn ready(&mut self, conf: &SupervisorConf) -> Result<&mut Client, WorkerFailure> {
        if let Some(c) = self.client.as_mut()
            && c.last_used.elapsed() > Duration::from_secs(1)
            && !matches!(
                c.request(RequestKind::Ping {}, Duration::from_secs(5)),
                Ok(ResponseKind::Pong { .. })
            )
        {
            self.client = None;
        }
        if self.client.is_none() {
            if let Some(at) = self.retry_at {
                let wait = at.saturating_duration_since(Instant::now());
                if !wait.is_zero() {
                    std::thread::sleep(wait);
                }
            }
            match Client::spawn(conf) {
                Ok(c) => self.client = Some(c),
                Err(e) => {
                    self.failed();
                    return Err(e);
                }
            }
        }
        Ok(self.client.as_mut().expect("a client"))
    }

    fn failed(&mut self) {
        if let Some(mut c) = self.client.take() {
            c.kill();
        }
        self.failures += 1;
        self.retry_at = Some(Instant::now() + backoff(self.failures));
    }
}

/// One run for the worker.
pub struct Job<'a> {
    pub plan_id: String,
    pub engine: String,
    pub model_id: Option<String>,
    pub ir: &'a MathIr,
    pub inputs: &'a Inputs,
    pub outputs: &'a [String],
    /// Where the inputs are written and the worker writes its outputs.
    pub run_dir: &'a Path,
}

pub struct Supervisor {
    conf: SupervisorConf,
    slots: Vec<Mutex<Slot>>,
    next: AtomicUsize,
    hello: Mutex<Option<Vec<String>>>,
}

impl Supervisor {
    /// A supervisor with no process yet, and a thread that stops the processes idle past `conf.idle`.
    pub fn new(conf: SupervisorConf) -> Arc<Self> {
        let n = conf.processes.max(1);
        let sup = Arc::new(Self {
            conf,
            slots: (0..n).map(|_| Mutex::new(Slot::default())).collect(),
            next: AtomicUsize::new(0),
            hello: Mutex::new(None),
        });
        let weak: Weak<Self> = Arc::downgrade(&sup);
        let tick = sup.conf.idle.min(Duration::from_secs(1)).max(Duration::from_millis(10));
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(tick);
                let Some(sup) = weak.upgrade() else { break };
                for slot in &sup.slots {
                    if let Ok(mut s) = slot.try_lock()
                        && s.client.as_ref().is_some_and(|c| c.last_used.elapsed() > sup.conf.idle)
                    {
                        s.client.take().expect("a client").shutdown();
                    }
                }
            }
        });
        sup
    }

    /// A free slot, else the next one in turn (waiting for it).
    fn slot(&self) -> std::sync::MutexGuard<'_, Slot> {
        let n = self.slots.len();
        let start = self.next.fetch_add(1, Ordering::Relaxed);
        for k in 0..n {
            if let Ok(g) = self.slots[(start + k) % n].try_lock() {
                return g;
            }
        }
        self.slots[start % n].lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The engines the worker offers, from the `Hello` of one of its processes.
    pub fn engines(&self) -> Result<Vec<String>, WorkerFailure> {
        if let Some(e) = self
            .hello
            .lock()
            .map_err(|e| WorkerFailure::Unavailable(e.to_string()))?
            .clone()
        {
            return Ok(e);
        }
        let mut slot = self.slot();
        let engines = slot.ready(&self.conf)?.engines.clone();
        *self
            .hello
            .lock()
            .map_err(|e| WorkerFailure::Unavailable(e.to_string()))? = Some(engines.clone());
        Ok(engines)
    }

    /// Process ids of the live processes (for the tests and the status).
    pub fn pids(&self) -> Vec<u32> {
        self.slots
            .iter()
            .filter_map(|s| s.lock().ok().and_then(|s| s.client.as_ref().map(|c| c.child.id())))
            .collect()
    }

    /// Runs `job` within `timeout`.
    pub fn run(&self, job: &Job<'_>, timeout: Duration) -> Result<Outputs, WorkerFailure> {
        if !job.inputs.sets.is_empty() || !job.inputs.keyed.is_empty() {
            return Err(WorkerFailure::Unavailable(
                "insiemi o dati per nome di membro in inputs: il worker riceve solo tensori (le liste di membri restano nel server)"
                    .into(),
            ));
        }
        let refs = write_inputs(job)?;
        let started = Instant::now();
        let left = || timeout.saturating_sub(started.elapsed());
        let mut slot = self.slot();
        let client = slot.ready(&self.conf)?;
        *self
            .hello
            .lock()
            .map_err(|e| WorkerFailure::Unavailable(e.to_string()))? = Some(client.engines.clone());
        let result = (|| {
            let compile = RequestKind::Compile {
                plan_id: job.plan_id.clone(),
                engine: job.engine.clone(),
                model_id: job.model_id.clone(),
                ir: job.ir.clone(),
                run_dir: job.run_dir.to_string_lossy().into_owned(),
            };
            refused(client.request(compile, left())?)?;
            let execute = RequestKind::Execute {
                plan_id: job.plan_id.clone(),
                inputs: refs,
                outputs: job.outputs.to_vec(),
            };
            let outputs = refused(client.request(execute, left())?)?;
            let _ = client.request(
                RequestKind::Release {
                    plan_id: job.plan_id.clone(),
                },
                Duration::from_secs(2),
            );
            Ok(outputs)
        })();
        match result {
            Ok(outputs) => {
                slot.failures = 0;
                slot.retry_at = None;
                drop(slot);
                read_outputs(job.run_dir, &outputs)
            }
            Err(e @ (WorkerFailure::Crashed(_) | WorkerFailure::Timeout(_))) => {
                slot.failed();
                Err(e)
            }
            Err(e) => Err(e),
        }
    }
}

/// The outputs of an `Ok`, or the worker's error.
fn refused(kind: ResponseKind) -> Result<Vec<OutputRef>, WorkerFailure> {
    match kind {
        ResponseKind::Ok { outputs } => Ok(outputs),
        ResponseKind::Error {
            code,
            message,
            transformation_id,
        } => Err(WorkerFailure::Refused {
            code,
            message,
            transformation_id,
        }),
        other => Err(WorkerFailure::Crashed(format!("risposta inattesa: {other:?}"))),
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Each input tensor as `in_<n>.npy` in the run directory, with its sha256.
fn write_inputs(job: &Job<'_>) -> Result<Vec<InputRef>, WorkerFailure> {
    std::fs::create_dir_all(job.run_dir)
        .map_err(|e| WorkerFailure::Unavailable(format!("directory della run {}: {e}", job.run_dir.display())))?;
    let mut names: Vec<&String> = job.inputs.tensors.keys().collect();
    names.sort();
    let mut refs = Vec::new();
    for (n, name) in names.into_iter().enumerate() {
        let bytes = write_npy(&job.inputs.tensors[name]);
        let file = format!("in_{n}.npy");
        std::fs::write(job.run_dir.join(&file), &bytes)
            .map_err(|e| WorkerFailure::Unavailable(format!("input {name}: {e}")))?;
        refs.push(InputRef {
            symbol: name.clone(),
            file,
            sha256: sha256_hex(&bytes),
        });
    }
    Ok(refs)
}

/// A file named by the worker, if it is under the run directory.
fn under(run_dir: &Path, file: &str) -> Result<PathBuf, WorkerFailure> {
    let rel = Path::new(file);
    if rel.is_absolute() || rel.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(WorkerFailure::BadOutput(format!(
            "`{file}` non è un percorso dentro la directory della run"
        )));
    }
    let root =
        std::fs::canonicalize(run_dir).map_err(|e| WorkerFailure::BadOutput(format!("directory della run: {e}")))?;
    let path = std::fs::canonicalize(root.join(rel)).map_err(|e| WorkerFailure::BadOutput(format!("`{file}`: {e}")))?;
    if !path.starts_with(&root) {
        return Err(WorkerFailure::BadOutput(format!(
            "`{file}` esce dalla directory della run"
        )));
    }
    Ok(path)
}

/// The outputs, each checked for place, sha256 and shape before it is read.
fn read_outputs(run_dir: &Path, refs: &[OutputRef]) -> Result<Outputs, WorkerFailure> {
    let mut out = Outputs {
        status: Some("Solved".into()),
        ..Default::default()
    };
    for r in refs {
        let bytes = std::fs::read(under(run_dir, &r.file)?)
            .map_err(|e| WorkerFailure::BadOutput(format!("`{}`: {e}", r.file)))?;
        let sha = sha256_hex(&bytes);
        if sha != r.sha256 {
            return Err(WorkerFailure::BadOutput(format!(
                "sha256 di `{}` ({}) diverso da quello dichiarato ({sha} ≠ {})",
                r.file, r.symbol, r.sha256
            )));
        }
        let t: TensorData = read_npy(&bytes).map_err(|e| WorkerFailure::BadOutput(format!("`{}`: {e}", r.file)))?;
        if t.shape != r.shape {
            return Err(WorkerFailure::BadOutput(format!(
                "`{}` ha forma {:?}, il worker ha dichiarato {:?}",
                r.symbol, t.shape, r.shape
            )));
        }
        out.tensors.insert(r.symbol.clone(), t);
    }
    Ok(out)
}

// ── the conf's supervisor ─────────────────────────────────────────────────────────────────────────────────────────

static SUPERVISORS: Mutex<Vec<Arc<Supervisor>>> = Mutex::new(Vec::new());

/// The worker of the conf, or why there is none.
pub fn require_worker_path(conf: &MathConf) -> Result<PathBuf, String> {
    if conf.worker_path.trim().is_empty() {
        return Err("worker non installato (moqui-math@worker-path è vuoto)".to_string());
    }
    let p = PathBuf::from(conf.worker_path.trim());
    if !p.exists() {
        return Err(format!("worker non installato ({} non esiste)", p.display()));
    }
    Ok(p)
}

/// The supervisor of the conf's worker (one per path, run root, processes and idle time).
pub fn supervisor(conf: &MathConf) -> Result<Arc<Supervisor>, String> {
    let sc = SupervisorConf {
        worker_path: require_worker_path(conf)?,
        run_root: conf.run_root.clone(),
        processes: conf.worker_processes,
        idle: Duration::from_secs(conf.worker_idle_seconds),
    };
    let mut all = SUPERVISORS.lock().map_err(|e| e.to_string())?;
    if let Some(s) = all.iter().find(|s| s.conf == sc) {
        return Ok(s.clone());
    }
    let s = Supervisor::new(sc);
    all.push(s.clone());
    Ok(s)
}

/// The engines the worker offers.
pub fn worker_engines(conf: &MathConf) -> Result<Vec<String>, String> {
    supervisor(conf)?.engines().map_err(|e| e.to_string())
}

/// What the supervisor knows of the worker: whether it is installed, and the engines its `Hello` offered.
#[derive(Debug, Clone, Default)]
pub struct WorkerStatus {
    pub status: String,
    pub path: String,
    pub engines: Vec<String>,
}

/// The worker's state for `get#ProviderStatus`.
pub fn status(conf: &MathConf) -> WorkerStatus {
    match worker_engines(conf) {
        Ok(engines) => WorkerStatus {
            status: "installato".into(),
            path: conf.worker_path.clone(),
            engines,
        },
        Err(why) => WorkerStatus {
            status: why,
            path: conf.worker_path.clone(),
            engines: Vec::new(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_doubles_up_to_a_minute() {
        let s: Vec<u64> = (0..9).map(|f| backoff(f).as_secs()).collect();
        assert_eq!(s, vec![0, 1, 2, 4, 8, 16, 32, 60, 60]);
    }
}
