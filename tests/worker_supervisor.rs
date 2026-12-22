//! The worker supervisor against the fake worker of `examples/fake_worker.rs` (T6.3, Correzioni F): a run through
//! Compile/Execute with outputs checked by sha256, a crash, a hang killed at the timeout, another protocol version,
//! two runs in parallel on two processes, tampered outputs, the stop of an idle process, and the resident plans
//! (T7.3): a plan held is not compiled again nor are its data files read, a changed model is.

use math_engines::Inputs;
use math_engines::tensor::TensorData;
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use moqui_math::worker_supervisor::{Job, Supervisor, SupervisorConf, Weights, WorkerFailure};
use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The fake worker, an example of this package: `<target>/<profile>/examples/fake_worker`. A plain `cargo test`
/// builds it; `cargo test --test worker_supervisor` alone does not (`cargo build --example fake_worker` first).
fn fake_worker() -> PathBuf {
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).parent().unwrap();
    let p = target
        .join(profile)
        .join("examples")
        .join(format!("fake_worker{}", std::env::consts::EXE_SUFFIX));
    assert!(
        p.exists(),
        "{} not found: `cargo build --example fake_worker`, or `cargo test`, which builds it",
        p.display()
    );
    p
}

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("moqui-math-sup-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const MAX_RESIDENT_PLANS: usize = 4;

fn supervisor(name: &str, worker: PathBuf, processes: usize, idle: Duration) -> Arc<Supervisor> {
    Supervisor::new(SupervisorConf {
        worker_path: worker,
        run_root: temp(name),
        resident_plans: MAX_RESIDENT_PLANS,
        hello_seconds: Duration::from_secs(10),
        close_seconds: Duration::from_secs(2),
        ping_seconds: Duration::from_secs(5),
        probe_seconds: Duration::from_secs(1),
        retry_seconds: Duration::from_secs(1),
        retry_max_seconds: Duration::from_secs(60),
        poll_ms: Duration::from_millis(1000),
        poll_min_ms: Duration::from_millis(10),
        processes,
        max_memory_mb: 0,
        idle,
    })
}

/// `C ≔ A B` with `B` given, as model `model`: the fake worker's behaviour follows the model's id.
fn ir(model: &str) -> MathIr {
    let src = format!(
        "definition MatrixAlgebra : LinearAlgebra, Inference\n  let A ∈ ℝ^{{2×3}}\n  let B = [ 7 8\n            9 10\n            11 12 ]\n  C ≔ A B\nmodel {model} ≔ MatrixAlgebra\n"
    );
    let vocab = SeedVocabulary::load_from_component_dir(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
    let t = translate(&src, "t.math", &vocab, &Options::default()).unwrap_or_else(|d| panic!("{d:?}"));
    MathIr::from_seed_xml(&t.xml).unwrap()
}

fn inputs(a: [f64; 6]) -> Inputs {
    let mut i = Inputs::default();
    i.tensors
        .insert("A".into(), TensorData::new(vec![2, 3], a.to_vec()).unwrap());
    i
}

/// `A B` by hand for `B = [7 8; 9 10; 11 12]`.
fn product(a: [f64; 6]) -> Vec<f64> {
    let b = [7., 8., 9., 10., 11., 12.];
    (0..2)
        .flat_map(|i| (0..2).map(move |j| (0..3).map(|k| a[i * 3 + k] * b[k * 2 + j]).sum::<f64>()))
        .collect()
}

fn run(
    sup: &Supervisor,
    model: &str,
    a: [f64; 6],
    run_dir: &Path,
    timeout: Duration,
) -> Result<math_engines::Outputs, WorkerFailure> {
    let none = || Ok(HashMap::new());
    run_with(
        sup,
        model,
        &format!("{model}@{}", run_dir.display()),
        inputs(a),
        &none,
        run_dir,
        timeout,
    )
}

/// A run of plan `plan_id` whose data files are `weights`.
fn run_with(
    sup: &Supervisor,
    model: &str,
    plan_id: &str,
    inputs: Inputs,
    weights: Weights<'_>,
    run_dir: &Path,
    timeout: Duration,
) -> Result<math_engines::Outputs, WorkerFailure> {
    let ir = ir(model);
    let outputs = vec!["C".to_string()];
    // the seed's defaults, as run#MathModel sends them: numbers inside a tagged request, read by a build of
    // serde_json with arbitrary_precision (this package's)
    let defaults = SeedVocabulary::load_from_component_dir(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
    let (defaults, choices) = (defaults.parameter_defaults(), defaults.parameter_choices());
    let job = Job {
        plan_id: plan_id.to_string(),
        engine: "MmsmLibTorch".into(),
        model_id: Some(model.into()),
        ir: &ir,
        inputs: &inputs,
        outputs: &outputs,
        defaults: &defaults,
        choices: &choices,
        run_dir,
        weights,
        contents: &[],
    };
    sup.run(&job, timeout)
}

const A1: [f64; 6] = [1., 2., 3., 4., 5., 6.];
const A2: [f64; 6] = [6., 5., 4., 3., 2., 1.];

fn alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
        && !std::fs::read_to_string(format!("/proc/{pid}/stat"))
            .unwrap_or_default()
            .contains(") Z ")
}

#[test]
fn a_run_goes_through_compile_and_execute_with_checked_outputs() {
    let sup = supervisor("ok", fake_worker(), 1, Duration::from_secs(60));
    assert_eq!(sup.engines().unwrap(), vec!["MmsmLibTorch".to_string()]);
    let dir = temp("ok-run");
    let out = run(&sup, "plain", A1, &dir, Duration::from_secs(10)).unwrap();
    assert_eq!(out.tensors["C"].shape, vec![2, 2]);
    assert_eq!(out.tensors["C"].data, vec![58., 64., 139., 154.]);
    // the input went as a file with its hash, the output came back as one
    assert!(dir.join("in_0.npy").exists() && dir.join("out_0.npy").exists());
}

#[test]
fn a_crash_fails_the_run_and_the_next_one_restarts_the_worker() {
    let sup = supervisor("crash", fake_worker(), 1, Duration::from_secs(60));
    sup.engines().unwrap();
    let first = sup.pids();
    let err = run(&sup, "crash_m", A1, &temp("crash-1"), Duration::from_secs(10)).unwrap_err();
    assert!(matches!(err, WorkerFailure::Crashed(_)), "{err:?}");
    assert!(sup.pids().is_empty());
    // the next run waits the backoff (1 s after one failure) and starts a new process
    let t = Instant::now();
    let out = run(&sup, "plain", A2, &temp("crash-2"), Duration::from_secs(10)).unwrap();
    assert!(t.elapsed() >= Duration::from_millis(900), "{:?}", t.elapsed());
    assert_eq!(out.tensors["C"].data, product(A2));
    assert_ne!(sup.pids(), first);
}

#[test]
fn a_hang_is_killed_at_the_timeout() {
    let sup = supervisor("hang", fake_worker(), 1, Duration::from_secs(60));
    sup.engines().unwrap();
    let pid = sup.pids()[0];
    let t = Instant::now();
    let err = run(&sup, "hang_m", A1, &temp("hang-1"), Duration::from_millis(300)).unwrap_err();
    assert!(matches!(err, WorkerFailure::Timeout(_)), "{err:?}");
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    assert!(!alive(pid), "the process {pid} is still alive");
    let out = run(&sup, "plain", A1, &temp("hang-2"), Duration::from_secs(10)).unwrap();
    assert_eq!(out.tensors["C"].data, product(A1));
}

#[test]
fn another_protocol_version_is_refused_with_a_message() {
    let dir = temp("v99-bin");
    let v99 = dir.join("fake_worker_v99");
    // copied by a child process: a copy written here would leave its descriptor open in the processes the other
    // tests fork meanwhile, and starting it would fail with "Text file busy"
    let cp = std::process::Command::new("cp")
        .arg(fake_worker())
        .arg(&v99)
        .status()
        .unwrap();
    assert!(cp.success());
    let sup = supervisor("v99", v99, 1, Duration::from_secs(60));
    let err = sup.engines().unwrap_err();
    assert!(
        matches!(&err, WorkerFailure::Unavailable(m) if m.to_string().contains("worker protocol 99") && m.to_string().contains("different versions")),
        "{err:?}"
    );
    assert!(sup.pids().is_empty());
}

#[test]
fn two_runs_in_parallel_on_two_processes_do_not_mix() {
    let sup = supervisor("par", fake_worker(), 2, Duration::from_secs(60));
    let t = Instant::now();
    let (s1, s2) = (sup.clone(), sup.clone());
    let h1 = std::thread::spawn(move || run(&s1, "slow_a", A1, &temp("par-1"), Duration::from_secs(10)));
    let h2 = std::thread::spawn(move || run(&s2, "slow_b", A2, &temp("par-2"), Duration::from_secs(10)));
    let (r1, r2) = (h1.join().unwrap().unwrap(), h2.join().unwrap().unwrap());
    assert_eq!(r1.tensors["C"].data, product(A1));
    assert_eq!(r2.tensors["C"].data, product(A2));
    // each waits 300 ms in its own process: together well under two waits in a row
    assert!(t.elapsed() < Duration::from_millis(1500), "{:?}", t.elapsed());
    let pids = sup.pids();
    assert_eq!(pids.len(), 2);
    assert_ne!(pids[0], pids[1]);
}

#[test]
fn outputs_with_a_wrong_hash_or_outside_the_run_directory_are_refused() {
    let sup = supervisor("bad", fake_worker(), 1, Duration::from_secs(60));
    let err = run(&sup, "badsha_m", A1, &temp("bad-1"), Duration::from_secs(10)).unwrap_err();
    assert!(
        matches!(&err, WorkerFailure::BadOutput(m) if m.to_string().contains("sha256")),
        "{err:?}"
    );
    let err = run(&sup, "escape_m", A1, &temp("bad-2"), Duration::from_secs(10)).unwrap_err();
    assert!(
        matches!(&err, WorkerFailure::BadOutput(m) if m.to_string().contains("run directory")),
        "{err:?}"
    );
}

#[test]
fn an_idle_process_is_stopped() {
    let sup = supervisor("idle", fake_worker(), 1, Duration::from_millis(200));
    run(&sup, "plain", A1, &temp("idle-1"), Duration::from_secs(10)).unwrap();
    let pid = sup.pids()[0];
    std::thread::sleep(Duration::from_millis(1500));
    assert!(sup.pids().is_empty());
    assert!(!alive(pid));
    // and a new run starts one again
    run(&sup, "plain", A2, &temp("idle-2"), Duration::from_secs(10)).unwrap();
}

/// The real worker in its container (podman/moqui-math-worker): `Hello` through the launcher offers LibTorch, and a
/// run `C ≔ A B` reaches the worker through the mounted run root, is computed by LibTorch and read back, each file
/// checked by sha256. Needs the image of `podman/build-worker.sh`; run with `cargo test --test worker_supervisor
/// -- --ignored`.
/// `A` as the model's data file: the values of `a`, counting the reads.
fn data(a: [f64; 6], reads: &Cell<u32>) -> impl Fn() -> Result<HashMap<String, TensorData>, WorkerFailure> + '_ {
    move || {
        reads.set(reads.get() + 1);
        Ok(HashMap::from([(
            "A".to_string(),
            TensorData::new(vec![2, 3], a.to_vec()).unwrap(),
        )]))
    }
}

#[test]
fn a_plan_held_is_not_compiled_again_and_its_data_files_are_not_read_again() {
    let sup = supervisor("resident", fake_worker(), 1, Duration::from_secs(60));
    let t = Duration::from_secs(10);
    let reads = Cell::new(0);
    let first = data(A1, &reads);
    let out = run_with(&sup, "plain", "plain@k1", Inputs::default(), &first, &temp("res-1"), t).unwrap();
    assert_eq!(out.tensors["C"].data, product(A1));
    assert_eq!(sup.pongs(), vec![(1, 0, 1, 6 * 8)]);
    // the same key: no Compile, the data the plan holds (A2 would be read if it were asked for)
    let second = data(A2, &reads);
    let out = run_with(&sup, "plain", "plain@k1", Inputs::default(), &second, &temp("res-2"), t).unwrap();
    assert_eq!(out.tensors["C"].data, product(A1));
    assert_eq!(reads.get(), 1);
    assert_eq!(sup.pongs(), vec![(1, 0, 1, 6 * 8)]);
    // a changed model is another key: compiled again with its files read, the old key released
    let out = run_with(&sup, "plain", "plain@k2", Inputs::default(), &second, &temp("res-3"), t).unwrap();
    assert_eq!(out.tensors["C"].data, product(A2));
    assert_eq!(reads.get(), 2);
    assert_eq!(sup.pongs(), vec![(1, 0, 2, 6 * 8)]);
}

#[test]
fn a_process_keeps_at_most_four_plans_and_a_data_file_that_cannot_be_read_fails_the_run_only() {
    let sup = supervisor("lru", fake_worker(), 1, Duration::from_secs(60));
    let t = Duration::from_secs(10);
    let reads = Cell::new(0);
    for m in 0..MAX_RESIDENT_PLANS + 1 {
        let model = format!("plain{m}");
        let w = data(A1, &reads);
        run_with(
            &sup,
            &model,
            &format!("{model}@k"),
            Inputs::default(),
            &w,
            &temp(&format!("lru-{m}")),
            t,
        )
        .unwrap();
    }
    assert_eq!(sup.pongs()[0].0, MAX_RESIDENT_PLANS);
    let broken = || {
        Err(WorkerFailure::Data {
            code: Some("E020"),
            message: "x".into(),
            record: Some("r".into()),
        })
    };
    let e = run_with(
        &sup,
        "plain9",
        "plain9@k",
        Inputs::default(),
        &broken,
        &temp("lru-broken"),
        t,
    )
    .unwrap_err();
    assert!(matches!(e, WorkerFailure::Data { code: Some("E020"), .. }), "{e:?}");
    // the process is still there, with its plans
    assert_eq!(sup.pongs()[0].0, MAX_RESIDENT_PLANS);
}

#[test]
#[ignore = "needs podman and the image localhost/moqui-math-worker:native (podman/build-worker.sh)"]
fn the_worker_in_its_container_answers_through_the_launcher() {
    let sup = supervisor(
        "container",
        Path::new(env!("CARGO_MANIFEST_DIR")).join("podman/moqui-math-worker"),
        1,
        Duration::from_secs(60),
    );
    // the engines of the image (docs/Worker.md)
    assert_eq!(
        sup.engines().unwrap(),
        ["MmsmHighs", "MmsmLibTorch", "MmsmOnnx", "MmsmScip"]
    );
    // the run directory under the run root, which the launcher mounts
    let run_dir = std::env::temp_dir()
        .join(format!("moqui-math-sup-{}-container", std::process::id()))
        .join("run-1");
    std::fs::create_dir_all(&run_dir).unwrap();
    let out = run(&sup, "plain", A1, &run_dir, Duration::from_secs(30)).unwrap();
    assert!(run_dir.join("in_0.npy").exists() && run_dir.join("out_0.npy").exists());
    let c = &out.tensors["C"];
    assert_eq!(c.shape, vec![2, 2]);
    for (got, expected) in c.data.iter().zip(product(A1)) {
        assert!((got - expected).abs() < 1e-9, "{:?} against {:?}", c.data, product(A1));
    }
}

/// The containers of the worker's image that run.
fn containers() -> std::collections::BTreeSet<String> {
    let out = std::process::Command::new("podman")
        .args(["ps", "-q", "--filter", "ancestor=localhost/moqui-math-worker:native"])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect()
}

/// A training past its time: the launcher is killed, and the container that computes goes with it.
#[test]
#[ignore = "needs podman and the image localhost/moqui-math-worker:native (podman/build-worker.sh)"]
fn a_run_past_its_time_leaves_no_container_that_computes() {
    let before = containers();
    let sup = supervisor(
        "late",
        Path::new(env!("CARGO_MANIFEST_DIR")).join("podman/moqui-math-worker"),
        1,
        Duration::from_secs(60),
    );
    sup.engines().unwrap();
    let vocab = SeedVocabulary::load_from_component_dir(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
    let src = "definition Long : DeepLearningModel, Training\n  let y ∈ ℝ^2\n  min_{w ∈ ℝ^2} mse_loss(w, y)\n\
               model long ≔ Long solved by LibTorchTraining with EngineEpochs = 1000000000\n";
    let t = translate(src, "t.math", &vocab, &Options::default()).unwrap_or_else(|d| panic!("{d:?}"));
    let ir = MathIr::from_seed_xml(&t.xml).unwrap();
    let mut given = Inputs::default();
    given
        .tensors
        .insert("y".into(), TensorData::new(vec![2], vec![1.0, 2.0]).unwrap());
    let run_dir = std::env::temp_dir()
        .join(format!("moqui-math-sup-{}-late", std::process::id()))
        .join("run-1");
    std::fs::create_dir_all(&run_dir).unwrap();
    let (defaults, choices) = (vocab.parameter_defaults(), vocab.parameter_choices());
    let job = Job {
        plan_id: "long@1".into(),
        engine: "MmsmLibTorch".into(),
        model_id: Some("long".into()),
        ir: &ir,
        inputs: &given,
        outputs: &["w".to_string()],
        defaults: &defaults,
        choices: &choices,
        run_dir: &run_dir,
        weights: &|| Ok(HashMap::new()),
        contents: &[],
    };
    let e = sup.run(&job, Duration::from_secs(3)).unwrap_err();
    assert!(matches!(e, WorkerFailure::Timeout(_)), "{e:?}");
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut left: Vec<String>;
    loop {
        left = containers().difference(&before).cloned().collect();
        if left.is_empty() || Instant::now() > deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    for id in &left {
        let _ = std::process::Command::new("podman").args(["kill", id]).output();
    }
    assert!(left.is_empty(), "still computing after the run was given up: {left:?}");
}
