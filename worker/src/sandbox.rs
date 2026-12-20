//! What the worker takes from itself before it reads a request (docs/Worker.md, "What the worker may do"): native
//! libraries compute on data that others wrote, so the process keeps only what they need. In a container these limits stand
//! under the container's; on the host they are the only ones.

use std::path::{Path, PathBuf};

/// The argument of the supervisor with the most memory of the process, in megabytes; 0 is the memory of the machine.
const MEMORY: &str = "--max-memory-mb=";

/// What holds, for the self-test and the log.
pub struct Held {
    /// How much of the Landlock rules the kernel enforces.
    pub files_and_network: Result<String, String>,
    pub memory: Result<String, String>,
}

/// Holds the process to `run_root`, the libraries, no TCP and the memory the arguments give. Called before any thread.
pub fn enter(run_root: Option<&Path>, arguments: impl Iterator<Item = String>) -> Held {
    let asked = arguments
        .filter_map(|a| a.strip_prefix(MEMORY).map(str::to_string))
        .last();
    Held {
        memory: memory(asked.as_deref()),
        files_and_network: files_and_network(run_root),
    }
}

/// The directories of the libraries that are loaded while the worker runs, and what they read of the machine.
#[cfg(target_os = "linux")]
fn readable() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = [
        "/usr/lib",
        "/usr/lib64",
        "/usr/local/lib",
        "/lib",
        "/lib64",
        "/etc/ld.so.cache",
        "/proc/self",
        "/proc/cpuinfo",
        "/proc/meminfo",
        "/proc/stat",
        "/sys/devices/system",
        "/sys/fs/cgroup",
        "/dev/null",
        "/dev/urandom",
    ]
    .iter()
    .map(PathBuf::from)
    .collect();
    if let Some(p) = std::env::var_os("LD_LIBRARY_PATH") {
        out.extend(std::env::split_paths(&p));
    }
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
        out.extend(Path::new(&p).parent().map(Path::to_path_buf));
    }
    // a relative entry would open the directory the worker starts in
    out.retain(|p| p.is_absolute() && p.parent().is_some());
    out
}

#[cfg(target_os = "linux")]
fn files_and_network(run_root: Option<&Path>) -> Result<String, String> {
    use landlock::{
        ABI, Access, AccessFs, AccessNet, Ruleset, RulesetAttr, RulesetCreatedAttr, RulesetStatus, Scope,
        path_beneath_rules,
    };
    // every right of this version is taken; on an older kernel those it knows
    let abi = ABI::V6;
    let read = AccessFs::ReadFile | AccessFs::ReadDir;
    let write = read | AccessFs::WriteFile | AccessFs::Truncate | AccessFs::MakeReg;
    // the root of the file system as a run root would open everything
    let run_root = run_root.filter(|p| p.parent().is_some());
    let status = Ruleset::default()
        .handle_access(AccessFs::from_all(abi))
        .and_then(|r| r.handle_access(AccessNet::from_all(abi)))
        .and_then(|r| r.scope(Scope::from_all(abi)))
        .and_then(|r| r.create())
        .and_then(|r| r.add_rules(path_beneath_rules(readable(), read)))
        .and_then(|r| r.add_rules(path_beneath_rules(run_root, write)))
        .and_then(|r| r.restrict_self())
        .map_err(|e| format!("Landlock: {e}"))?;
    match status.ruleset {
        RulesetStatus::FullyEnforced => Ok("files outside the run root closed, no TCP".into()),
        RulesetStatus::PartiallyEnforced => Ok("in part: this kernel does not know every rule".into()),
        RulesetStatus::NotEnforced => Err("this kernel has no Landlock: files and network are open".into()),
    }
}

#[cfg(not(target_os = "linux"))]
fn files_and_network(_: Option<&Path>) -> Result<String, String> {
    Err("no limits of files and network on this system".into())
}

/// The limit is of the memory the process writes (`RLIMIT_DATA`), not of its address space, which threads and libraries
/// reserve without using it. An allocation past it fails. No core file: it would hold the data of the runs.
#[cfg(target_os = "linux")]
fn memory(asked: Option<&str>) -> Result<String, String> {
    use rustix::process::{Resource, Rlimit, setrlimit};
    let limit = |r: Resource, v: u64| {
        let both = Rlimit {
            current: Some(v),
            maximum: Some(v),
        };
        setrlimit(r, both).map_err(|e| format!("{r:?}: {e}"))
    };
    limit(Resource::Core, 0)?;
    let megabytes: u64 = match asked {
        Some(t) => t
            .parse()
            .map_err(|_| format!("{MEMORY}{t} is not a number of megabytes"))?,
        None => 0,
    };
    let bytes = match megabytes {
        0 => machine().ok_or("the memory of the machine is not in /proc/meminfo")?,
        n => n
            .checked_mul(1 << 20)
            .ok_or_else(|| format!("{MEMORY}{n} is too large"))?,
    };
    limit(Resource::Data, bytes)?;
    Ok(format!("{} MB", bytes >> 20))
}

#[cfg(not(target_os = "linux"))]
fn memory(_: Option<&str>) -> Result<String, String> {
    Err("no limit of memory on this system".into())
}

/// The memory of the machine, in bytes.
#[cfg(target_os = "linux")]
fn machine() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
    line.trim()
        .strip_suffix("kB")?
        .trim()
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

/// Whether the limits hold: a file everybody may read and a connection to this machine are both refused.
pub fn check() -> Result<String, String> {
    let denied = |what: &str, r: std::io::Result<()>| match r {
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => Ok(()),
        Err(e) => Err(format!("{what}: {e}, not a refusal")),
        Ok(()) => Err(format!("{what} is open")),
    };
    denied("/etc/passwd", std::fs::File::open("/etc/passwd").map(drop))?;
    denied("TCP", std::net::TcpStream::connect(("127.0.0.1", 9)).map(drop))?;
    Ok("/etc/passwd and TCP are refused".into())
}

/// Ends the process when the one that gave it requests is gone: the supervisor kills the launcher of a run past its time,
/// and the worker in the container would compute on for nobody. The requests it still holds have this long.
#[cfg(target_os = "linux")]
pub fn end_with_the_supervisor() {
    use rustix::event::{PollFd, PollFlags, poll};
    const LAST: std::time::Duration = std::time::Duration::from_secs(2);
    std::thread::spawn(|| {
        let stdin = std::io::stdin();
        loop {
            // no event is asked for: only the end of the other side is told
            let mut watched = [PollFd::new(&stdin, PollFlags::empty())];
            match poll(&mut watched, None) {
                Ok(_) if watched[0].revents().intersects(PollFlags::HUP | PollFlags::ERR) => break,
                Ok(_) | Err(rustix::io::Errno::INTR) => {}
                Err(_) => return,
            }
        }
        std::thread::sleep(LAST);
        eprintln!("moqui-math-worker: the supervisor is gone, the run is left");
        std::process::exit(1);
    });
}

#[cfg(not(target_os = "linux"))]
pub fn end_with_the_supervisor() {}
