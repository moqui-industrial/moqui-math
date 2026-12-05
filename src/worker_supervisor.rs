//! Worker process supervisor (`T6.3`, `T6.4`): lazy spawn, `Hello` version check,
//! timeout kill, crash recovery, and `"worker non installato"` guard.

use math_worker_proto::{PROTOCOL, Request, RequestKind, Response, ResponseKind};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

pub struct WorkerClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
    pub engines: Vec<String>,
}

impl WorkerClient {
    /// Spawns `moqui-math-worker` with a clean environment in `run_root`, sends `Hello`,
    /// and verifies `PROTOCOL` matches.
    pub fn spawn(worker_path: &Path, run_root: &Path) -> Result<Self, String> {
        if !worker_path.exists() {
            return Err("worker non installato".to_string());
        }
        std::fs::create_dir_all(run_root)
            .map_err(|e| format!("cannot create run_root {}: {e}", run_root.display()))?;

        let mut child = Command::new(worker_path)
            .current_dir(run_root)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("failed to spawn worker {}: {e}", worker_path.display()))?;

        let stdin = child.stdin.take().ok_or("worker missing stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("worker missing stdout")?);
        let mut client = Self {
            child,
            stdin,
            stdout,
            next_id: 1,
            engines: Vec::new(),
        };

        let resp = client.request(
            RequestKind::Hello { protocol: PROTOCOL },
            Duration::from_secs(10),
        )?;
        match resp.kind {
            ResponseKind::Hello {
                protocol, engines, ..
            } => {
                if protocol != PROTOCOL {
                    let _ = client.child.kill();
                    return Err(format!(
                        "worker protocol mismatch: expected {PROTOCOL}, got {protocol}"
                    ));
                }
                client.engines = engines;
                Ok(client)
            }
            ResponseKind::Error { message, .. } => {
                let _ = client.child.kill();
                Err(message)
            }
            other => {
                let _ = client.child.kill();
                Err(format!("unexpected Hello response: {other:?}"))
            }
        }
    }

    pub fn request(
        &mut self,
        kind: RequestKind,
        timeout: Duration,
    ) -> Result<Response, String> {
        let id = self.next_id;
        self.next_id += 1;
        let req = Request { id, kind };
        let line = serde_json::to_string(&req).map_err(|e| format!("serialize: {e}"))?;
        writeln!(self.stdin, "{line}").map_err(|e| format!("worker stdin write: {e}"))?;
        self.stdin
            .flush()
            .map_err(|e| format!("worker stdin flush: {e}"))?;

        let start = Instant::now();
        let mut buf = String::new();
        loop {
            if start.elapsed() > timeout {
                let _ = self.child.kill();
                let _ = self.child.wait();
                return Err(format!("worker timed out after {}s", timeout.as_secs()));
            }
            buf.clear();
            let n = self
                .stdout
                .read_line(&mut buf)
                .map_err(|e| format!("worker stdout read: {e}"))?;
            if n == 0 {
                let _ = self.child.wait();
                return Err("worker exited unexpectedly (EOF)".to_string());
            }
            let resp: Response =
                serde_json::from_str(&buf).map_err(|e| format!("worker JSON error: {e}"))?;
            if resp.id == id || resp.id == 0 {
                return Ok(resp);
            }
        }
    }

    pub fn shutdown(mut self) {
        let _ = self.request(RequestKind::Shutdown {}, Duration::from_secs(2));
        let _ = self.child.wait();
    }
}

/// Checks if a solving method requires the external worker.
pub fn is_worker_method(method: &str) -> bool {
    matches!(
        method,
        "MmsmLibTorch"
            | "MmsmOnnx"
            | "MmsmOpenCv"
            | "MmsmHighs"
            | "MmsmScip"
            | "MmsmSimplex"
            | "MmsmBranchAndBound"
            | "MmsmCuttingPlane"
            | "MmsmFvm"
            | "MmsmOpenFoam"
            | "MmsmOpenFoamIcoFoam"
            | "MmsmOpenFoamSimpleFoam"
    )
}

/// Resolves worker path or returns `"worker non installato"`.
pub fn require_worker_path(configured: &str) -> Result<PathBuf, String> {
    if configured.trim().is_empty() {
        return Err("worker non installato".to_string());
    }
    let p = PathBuf::from(configured);
    if !p.exists() {
        return Err("worker non installato".to_string());
    }
    Ok(p)
}
