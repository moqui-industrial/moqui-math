//! Worker process supervisor (T6.3, T6.4, Correzioni F).
//!
//! A [`Supervisor`] keeps up to `worker-processes` worker processes, started at the first run that needs one, one
//! request at a time each. Every process answers `Hello` with the protocol version before use; a process idle for
//! more than a second is pinged before it is used again, and one idle past `worker-idle-seconds` is stopped. A reply
//! that does not come within the run's time is a timeout: the process is killed. A process that dies is a crash. In
//! both cases the next run starts a new process after a backoff of 1, 2, 4, … up to 60 seconds, counted from the
//! failures in a row. A run writes its inputs as `.npy` files in its run directory with their sha256, sends
//! `Compile` and `Execute`, and reads the outputs back only after checking that each file is under the run directory,
//! has the sha256 the worker gave, and has the shape it declared. A compiled plan stays in its process with the
//! model's data files (T7.3, docs/Worker.md): a run of a plan the process holds sends only `Execute`.

use crate::conf::MathConf;
use math_engines::tensor::{TensorData, read_npy, write_npy};
use math_engines::{Inputs, Outputs};
use math_ir::MathIr;
use math_text::{Text, text};
use math_worker_proto::{InputRef, OutputRef, PROTOCOL, Request, RequestKind, Response, ResponseKind};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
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
    Unavailable(Text),
    /// The process died during the run.
    Crashed(Text),
    /// No reply within the run's time: the process was killed.
    Timeout(Duration),
    /// The worker answered with an error.
    Refused {
        code: String,
        message: String,
        transformation_id: Option<String>,
    },
    /// An output file failed its checks (path, sha256, shape).
    BadOutput(Text),
    /// The model's data files could not be read for `Compile` (`E020`, `E021`).
    Data {
        code: Option<&'static str>,
        message: Text,
        record: Option<String>,
    },
}

impl WorkerFailure {
    /// The failure as a message (Language.md 6.1).
    pub fn text(&self) -> Text {
        match self {
            Self::Unavailable(m) => text!("worker not available: ${problem}", problem = @m.clone()),
            Self::Crashed(m) => text!("the worker ended during the run: ${problem}", problem = @m.clone()),
            Self::Timeout(d) => text!(
                "the worker did not answer within ${millis} ms: process ended",
                millis = d.as_millis()
            ),
            Self::Refused { code, message, .. } => {
                text!("the worker refused the run (${code}): ${message}", code, message)
            }
            Self::BadOutput(m) => text!("worker output refused: ${problem}", problem = @m.clone()),
            Self::Data { message, .. } => message.clone(),
        }
    }
}

impl std::fmt::Display for WorkerFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.text())
    }
}

/// What a supervisor needs from the conf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupervisorConf {
    pub worker_path: PathBuf,
    pub run_root: PathBuf,
    pub resident_plans: usize,
    pub hello_seconds: Duration,
    pub close_seconds: Duration,
    pub ping_seconds: Duration,
    pub probe_seconds: Duration,
    pub retry_seconds: Duration,
    pub retry_max_seconds: Duration,
    pub poll_ms: Duration,
    pub poll_min_ms: Duration,
    pub processes: usize,
    pub max_memory_mb: u64,
    pub idle: Duration,
}

/// One process of the worker, with a thread that reads its replies.
struct Client {
    close_timeout: Duration,
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    next_id: u64,
    hello: Hello,
    last_used: Instant,
    /// The plans the process holds, the one used last at the end.
    resident: Vec<String>,
}

/// The model of a plan's key `<mathModelId>@<sha256>`.
fn model_of(plan_id: &str) -> &str {
    plan_id.rsplit_once('@').map_or(plan_id, |(m, _)| m)
}

impl Client {
    /// Starts the worker with an empty environment in `run_root` and checks its `Hello`.
    fn spawn(conf: &SupervisorConf) -> Result<Self, WorkerFailure> {
        std::fs::create_dir_all(&conf.run_root).map_err(|e| {
            WorkerFailure::Unavailable(text!(
                "run-root ${path}: ${problem}",
                path = conf.run_root.display(),
                problem = e
            ))
        })?;
        let mut child = Command::new(&conf.worker_path)
            .arg(format!("--max-memory-mb={}", conf.max_memory_mb))
            .current_dir(&conf.run_root)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| {
                WorkerFailure::Unavailable(text!(
                    "start of ${path}: ${problem}",
                    path = conf.worker_path.display(),
                    problem = e
                ))
            })?;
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
            close_timeout: conf.close_seconds,
            child,
            stdin,
            lines,
            next_id: 1,
            hello: Hello::default(),
            last_used: Instant::now(),
            resident: Vec::new(),
        };
        let hello = client.request(RequestKind::Hello { protocol: PROTOCOL }, conf.hello_seconds);
        let refuse = |mut c: Client, why: Text| {
            c.kill();
            Err(WorkerFailure::Unavailable(why))
        };
        match hello {
            Ok(ResponseKind::Hello {
                protocol,
                engines,
                capabilities,
                versions,
                ..
            }) if protocol == PROTOCOL => {
                client.hello = Hello {
                    engines,
                    capabilities,
                    versions,
                };
                Ok(client)
            }
            Ok(ResponseKind::Hello { protocol, .. }) => refuse(
                client,
                text!(
                    "worker protocol ${worker}, server protocol ${server}: different versions",
                    worker = protocol,
                    server = PROTOCOL
                ),
            ),
            Ok(ResponseKind::Error { code, message, .. }) => {
                refuse(client, text!("Hello refused (${code}): ${message}", code, message))
            }
            Ok(other) => refuse(
                client,
                text!("unexpected answer to Hello: ${answer}", answer = format!("{other:?}")),
            ),
            Err(e) => {
                client.kill();
                Err(WorkerFailure::Unavailable(text!(
                    "Hello without an answer: ${problem}",
                    problem = e
                )))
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
                    let resp: Response = serde_json::from_str(&line).map_err(|e| {
                        WorkerFailure::Crashed(text!(
                            "an answer that cannot be read `${line}`: ${problem}",
                            line,
                            problem = e
                        ))
                    })?;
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

    fn exit_status(&mut self) -> Text {
        match self.child.wait() {
            Ok(s) => text!("process exited with ${status}", status = s),
            Err(e) => text!("process no longer reachable: ${problem}", problem = e),
        }
    }

    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    /// Releases a plan the process holds.
    fn release(&mut self, plan_id: &str) {
        self.resident.retain(|p| p != plan_id);
        let _ = self.request(
            RequestKind::Release {
                plan_id: plan_id.to_string(),
            },
            self.close_timeout,
        );
    }

    fn shutdown(mut self) {
        let _ = self.request(RequestKind::Shutdown {}, self.close_timeout);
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
fn backoff(failures: u32, base: Duration, cap: Duration) -> Duration {
    if failures == 0 {
        return Duration::ZERO;
    }
    base.saturating_mul(1u32.checked_shl(failures - 1).unwrap_or(u32::MAX))
        .min(cap)
}

impl Slot {
    /// A live process: the one there (pinged if idle for a while), else a new one after the backoff.
    fn ready(&mut self, conf: &SupervisorConf) -> Result<&mut Client, WorkerFailure> {
        if let Some(c) = self.client.as_mut()
            && c.last_used.elapsed() > conf.probe_seconds
            && !matches!(
                c.request(RequestKind::Ping {}, conf.ping_seconds),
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
                    self.failed(conf);
                    return Err(e);
                }
            }
        }
        Ok(self.client.as_mut().expect("a client"))
    }

    fn failed(&mut self, conf: &SupervisorConf) {
        if let Some(mut c) = self.client.take() {
            c.kill();
        }
        self.failures += 1;
        self.retry_at = Some(Instant::now() + backoff(self.failures, conf.retry_seconds, conf.retry_max_seconds));
    }
}

/// The values of a model's data files by symbol, read when the plan is compiled.
pub type Weights<'a> = &'a dyn Fn() -> Result<std::collections::HashMap<String, TensorData>, WorkerFailure>;

/// One run for the worker.
pub struct Job<'a> {
    /// The plan's key, `<mathModelId>@<sha256 of its canonical form>` (docs/Worker.md, Resident plans).
    pub plan_id: String,
    pub engine: String,
    pub model_id: Option<String>,
    pub ir: &'a MathIr,
    pub inputs: &'a Inputs,
    pub outputs: &'a [String],
    /// The seed's `ParameterDef` defaults (ADR 0007), passed on to the worker's engine.
    pub defaults: &'a std::collections::HashMap<String, f64>,
    /// The seed's choice of each choice setting.
    pub choices: &'a std::collections::HashMap<String, String>,
    /// Where the inputs are written and the worker writes its outputs.
    pub run_dir: &'a Path,
    /// The model's data files, asked for only when the process does not hold the plan.
    pub weights: Weights<'a>,
    /// The files of the model's contents (ONNX graphs), checked, written for a `Compile`.
    pub contents: &'a [crate::contents::Graph],
}

pub struct Supervisor {
    conf: SupervisorConf,
    slots: Vec<Mutex<Slot>>,
    next: AtomicUsize,
    hello: Mutex<Option<Hello>>,
}

/// What a process's `Hello` offered: the engines, the operations of each and the library behind each.
#[derive(Debug, Clone, Default)]
pub struct Hello {
    pub engines: Vec<String>,
    pub capabilities: BTreeMap<String, Vec<String>>,
    pub versions: BTreeMap<String, String>,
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
        let tick = sup.conf.idle.min(sup.conf.poll_ms).max(sup.conf.poll_min_ms);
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
        Ok(self.hello()?.engines)
    }

    /// The `Hello` of one of the worker's processes: its engines, their operations and libraries.
    pub fn hello(&self) -> Result<Hello, WorkerFailure> {
        if let Some(h) = self
            .hello
            .lock()
            .map_err(|e| WorkerFailure::Unavailable(Text::from(e.to_string())))?
            .clone()
        {
            return Ok(h);
        }
        let mut slot = self.slot();
        let hello = slot.ready(&self.conf)?.hello.clone();
        *self
            .hello
            .lock()
            .map_err(|e| WorkerFailure::Unavailable(Text::from(e.to_string())))? = Some(hello.clone());
        Ok(hello)
    }

    /// Process ids of the live processes (for the tests and the status).
    pub fn pids(&self) -> Vec<u32> {
        self.slots
            .iter()
            .filter_map(|s| s.lock().ok().and_then(|s| s.client.as_ref().map(|c| c.child.id())))
            .collect()
    }

    /// What each live process answers to `Ping`: `(resident_plans, cache_hits, weight_files_read, resident_bytes)`.
    pub fn pongs(&self) -> Vec<(usize, u64, u64, u64)> {
        let mut all = Vec::new();
        for slot in &self.slots {
            let Ok(mut s) = slot.lock() else { continue };
            let Some(c) = s.client.as_mut() else { continue };
            if let Ok(ResponseKind::Pong {
                resident_plans,
                cache_hits,
                weight_files_read,
                resident_bytes,
            }) = c.request(RequestKind::Ping {}, self.conf.ping_seconds)
            {
                all.push((resident_plans, cache_hits, weight_files_read, resident_bytes));
            }
        }
        all
    }

    /// Runs `job` within `timeout`.
    pub fn run(&self, job: &Job<'_>, timeout: Duration) -> Result<Outputs, WorkerFailure> {
        // data by member name go to the worker as arrays, in the order of the members
        let resolved;
        let inputs = if job.inputs.keyed.is_empty() {
            job.inputs
        } else {
            resolved = math_engines::model::ModelView::resolved_inputs(job.ir, job.model_id.as_deref(), job.inputs)
                .map_err(|e| WorkerFailure::Data {
                    code: e.code,
                    message: e.text,
                    record: e.record,
                })?;
            &resolved
        };
        let refs = write_tensors(job.run_dir, &inputs.tensors, "in")?;
        let started = Instant::now();
        let left = || timeout.saturating_sub(started.elapsed());
        let mut slot = self.slot();
        let client = slot.ready(&self.conf)?;
        *self
            .hello
            .lock()
            .map_err(|e| WorkerFailure::Unavailable(Text::from(e.to_string())))? = Some(client.hello.clone());
        let result = (|| {
            if let Some(k) = client.resident.iter().position(|p| *p == job.plan_id) {
                let held = client.resident.remove(k);
                client.resident.push(held);
            } else {
                let weights = write_tensors(job.run_dir, &(job.weights)()?, "w")?;
                let contents = write_contents(job.run_dir, job.contents)?;
                // the model's older keys, then the plan used least recently past the limit
                let stale: Vec<String> = client
                    .resident
                    .iter()
                    .filter(|p| model_of(p) == model_of(&job.plan_id))
                    .cloned()
                    .collect();
                for p in stale {
                    client.release(&p);
                }
                while client.resident.len() >= self.conf.resident_plans.max(1) {
                    let oldest = client.resident[0].clone();
                    client.release(&oldest);
                }
                let compile = RequestKind::Compile {
                    plan_id: job.plan_id.clone(),
                    engine: job.engine.clone(),
                    model_id: job.model_id.clone(),
                    ir: job.ir.clone(),
                    run_dir: job.run_dir.to_string_lossy().into_owned(),
                    defaults: job.defaults.iter().map(|(k, v)| (k.clone(), *v)).collect(),
                    choices: job.choices.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
                    weights,
                    contents,
                };
                refused(client.request(compile, left())?)?;
                client.resident.push(job.plan_id.clone());
            }
            let execute = RequestKind::Execute {
                plan_id: job.plan_id.clone(),
                run_dir: job.run_dir.to_string_lossy().into_owned(),
                inputs: refs,
                sets: inputs.sets.clone().into_iter().collect(),
                tuples: inputs.tuples.clone().into_iter().collect(),
                outputs: job.outputs.to_vec(),
            };
            refused(client.request(execute, left())?)
        })();
        match result {
            Ok(Answer {
                outputs,
                outcome,
                messages,
                measures,
                curve,
            }) => {
                slot.failures = 0;
                slot.retry_at = None;
                drop(slot);
                let mut out = read_outputs(job.run_dir, &outputs)?;
                if outcome.is_some() {
                    out.status = outcome;
                }
                out.messages.extend(messages);
                out.measures = measures.into_iter().collect();
                out.curve = curve;
                Ok(out)
            }
            Err(e @ (WorkerFailure::Crashed(_) | WorkerFailure::Timeout(_))) => {
                slot.failed(&self.conf);
                Err(e)
            }
            Err(e) => Err(e),
        }
    }
}

/// What an `Ok` holds.
struct Answer {
    outputs: Vec<OutputRef>,
    outcome: Option<String>,
    messages: Vec<String>,
    measures: std::collections::BTreeMap<String, f64>,
    curve: Vec<[f64; 3]>,
}

/// The outputs of an `Ok` with its status, messages and measures, or the worker's error.
fn refused(kind: ResponseKind) -> Result<Answer, WorkerFailure> {
    match kind {
        ResponseKind::Ok {
            outputs,
            outcome,
            messages,
            measures,
            curve,
        } => Ok(Answer {
            outputs,
            outcome,
            messages,
            measures,
            curve,
        }),
        ResponseKind::Error {
            code,
            message,
            transformation_id,
        } => Err(WorkerFailure::Refused {
            code,
            message,
            transformation_id,
        }),
        other => Err(WorkerFailure::Crashed(text!(
            "unexpected answer: ${answer}",
            answer = format!("{other:?}")
        ))),
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Each tensor as `<prefix>_<n>.npy` in the run directory (`in` the inputs, `w` the data files), with its sha256.
fn write_tensors(
    run_dir: &Path,
    tensors: &std::collections::HashMap<String, TensorData>,
    prefix: &str,
) -> Result<Vec<InputRef>, WorkerFailure> {
    std::fs::create_dir_all(run_dir).map_err(|e| {
        WorkerFailure::Unavailable(text!(
            "run directory ${path}: ${problem}",
            path = run_dir.display(),
            problem = e
        ))
    })?;
    let mut names: Vec<&String> = tensors.keys().collect();
    names.sort();
    let mut refs = Vec::new();
    for (n, name) in names.into_iter().enumerate() {
        let bytes = write_npy(&tensors[name]);
        let file = format!("{prefix}_{n}.npy");
        std::fs::write(run_dir.join(&file), &bytes)
            .map_err(|e| WorkerFailure::Unavailable(text!("input ${name}: ${problem}", name, problem = e)))?;
        refs.push(InputRef {
            symbol: name.clone(),
            file,
            sha256: sha256_hex(&bytes),
        });
    }
    Ok(refs)
}

/// The content files of a `Compile`, as `c_<n>.onnx` in the run directory with their sha256.
fn write_contents(run_dir: &Path, contents: &[crate::contents::Graph]) -> Result<Vec<InputRef>, WorkerFailure> {
    let mut refs = Vec::new();
    for (n, g) in contents.iter().enumerate() {
        let file = format!("c_{n}.onnx");
        std::fs::write(run_dir.join(&file), &g.bytes)
            .map_err(|e| WorkerFailure::Unavailable(text!("content ${name}: ${problem}", name = &g.id, problem = e)))?;
        refs.push(InputRef {
            symbol: g.id.clone(),
            file,
            sha256: g.sha256.clone(),
        });
    }
    Ok(refs)
}

/// A file named by the worker, if it is under the run directory.
fn under(run_dir: &Path, file: &str) -> Result<PathBuf, WorkerFailure> {
    let rel = Path::new(file);
    if rel.is_absolute() || rel.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(WorkerFailure::BadOutput(text!(
            "`${file}` is not a path inside the run directory",
            file
        )));
    }
    let root = std::fs::canonicalize(run_dir)
        .map_err(|e| WorkerFailure::BadOutput(text!("run directory: ${problem}", problem = e)))?;
    let path = std::fs::canonicalize(root.join(rel))
        .map_err(|e| WorkerFailure::BadOutput(text!("`${file}`: ${problem}", file, problem = e)))?;
    if !path.starts_with(&root) {
        return Err(WorkerFailure::BadOutput(text!(
            "`${file}` leaves the run directory",
            file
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
            .map_err(|e| WorkerFailure::BadOutput(text!("`${file}`: ${problem}", file = r.file, problem = e)))?;
        let sha = sha256_hex(&bytes);
        if sha != r.sha256 {
            return Err(WorkerFailure::BadOutput(text!(
                "sha256 of `${file}` (${symbol}) other than the one declared (${found} ≠ ${declared})",
                file = r.file,
                symbol = r.symbol,
                found = sha,
                declared = r.sha256
            )));
        }
        let t: TensorData = read_npy(&bytes)
            .map_err(|e| WorkerFailure::BadOutput(text!("`${file}`: ${problem}", file = r.file, problem = e)))?;
        if t.shape != r.shape {
            return Err(WorkerFailure::BadOutput(text!(
                "`${symbol}` has shape ${shape}, the worker declared ${declared}",
                symbol = r.symbol,
                shape = format!("{:?}", t.shape),
                declared = format!("{:?}", r.shape)
            )));
        }
        out.tensors.insert(r.symbol.clone(), t);
    }
    Ok(out)
}

// ── the conf's supervisor ─────────────────────────────────────────────────────────────────────────────────────────

static SUPERVISORS: Mutex<Vec<Arc<Supervisor>>> = Mutex::new(Vec::new());

/// The worker of the conf, or why there is none.
pub fn require_worker_path(conf: &MathConf) -> Result<PathBuf, Text> {
    if conf.worker_path.trim().is_empty() {
        return Err(text!("worker not installed (moqui-math@worker-path is empty)"));
    }
    let p = PathBuf::from(conf.worker_path.trim());
    if !p.exists() {
        return Err(text!(
            "worker not installed (${path} does not exist)",
            path = p.display()
        ));
    }
    Ok(p)
}

/// The supervisor of the conf's worker (one per path, run root, processes and idle time).
pub fn supervisor(conf: &MathConf) -> Result<Arc<Supervisor>, Text> {
    let sc = SupervisorConf {
        worker_path: require_worker_path(conf)?,
        run_root: conf.run_root.clone(),
        resident_plans: conf.worker_resident_plans,
        hello_seconds: Duration::from_secs(conf.worker_hello_seconds),
        close_seconds: Duration::from_secs(conf.worker_close_seconds),
        ping_seconds: Duration::from_secs(conf.worker_ping_seconds),
        probe_seconds: Duration::from_secs(conf.worker_probe_seconds),
        retry_seconds: Duration::from_secs(conf.worker_retry_seconds),
        retry_max_seconds: Duration::from_secs(conf.worker_retry_max_seconds),
        poll_ms: Duration::from_millis(conf.worker_poll_ms),
        poll_min_ms: Duration::from_millis(conf.worker_poll_min_ms),
        processes: conf.worker_processes,
        max_memory_mb: conf.worker_max_memory_mb,
        idle: Duration::from_secs(conf.worker_idle_seconds),
    };
    let mut all = SUPERVISORS.lock().map_err(|e| Text::from(e.to_string()))?;
    if let Some(s) = all.iter().find(|s| s.conf == sc) {
        return Ok(s.clone());
    }
    let s = Supervisor::new(sc);
    all.push(s.clone());
    Ok(s)
}

/// The engines the worker offers.
pub fn worker_engines(conf: &MathConf) -> Result<Vec<String>, Text> {
    supervisor(conf)?.engines().map_err(|e| e.text())
}

/// What the supervisor knows of the worker: whether it is installed, and what its `Hello` offered.
#[derive(Debug, Clone, Default)]
pub struct WorkerStatus {
    /// `installed`, or why the worker is not available.
    pub status: Text,
    pub path: String,
    pub engines: Vec<String>,
    pub capabilities: BTreeMap<String, Vec<String>>,
    pub versions: BTreeMap<String, String>,
}

/// The worker's state for `get#ProviderStatus`.
pub fn status(conf: &MathConf) -> WorkerStatus {
    match supervisor(conf).and_then(|s| s.hello().map_err(|e| e.text())) {
        Ok(h) => WorkerStatus {
            status: text!("installed"),
            path: conf.worker_path.clone(),
            engines: h.engines,
            capabilities: h.capabilities,
            versions: h.versions,
        },
        Err(why) => WorkerStatus {
            status: why,
            path: conf.worker_path.clone(),
            ..Default::default()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_doubles_up_to_a_minute() {
        let s: Vec<u64> = (0..9)
            .map(|f| backoff(f, Duration::from_secs(1), Duration::from_secs(60)).as_secs())
            .collect();
        assert_eq!(s, vec![0, 1, 2, 4, 8, 16, 32, 60, 60]);
    }
}
