use math_ir::MathIr;
use math_worker_proto::{InputRef, PROTOCOL, Request, RequestKind, Response, ResponseKind};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

fn spawn_worker(run_dir: &std::path::Path) -> std::process::Child {
    let bin = env!("CARGO_BIN_EXE_moqui-math-worker");
    Command::new(bin)
        .current_dir(run_dir)
        .env_clear()
        // the library path of the native libraries, which the image sets (podman/Containerfile.worker)
        .envs(std::env::vars().filter(|(k, _)| k == "LD_LIBRARY_PATH"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap()
}

fn rpc(
    stdin: &mut std::process::ChildStdin,
    stdout: &mut BufReader<std::process::ChildStdout>,
    id: u64,
    kind: RequestKind,
) -> Response {
    let req = Request { id, kind };
    writeln!(stdin, "{}", serde_json::to_string(&req).unwrap()).unwrap();
    stdin.flush().unwrap();
    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    serde_json::from_str(&line).unwrap()
}

#[test]
fn worker_hello_protocol_check_and_security_guards() {
    let tmp = std::env::temp_dir().join(format!("mw-test-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let input_path = tmp.join("a.bin");
    std::fs::write(&input_path, b"hello").unwrap();
    let d = Sha256::digest(b"hello");
    let sha: String = d.iter().map(|b| format!("{b:02x}")).collect();

    let mut child = spawn_worker(&tmp);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    // 1. Mismatched protocol rejected
    let r_bad = rpc(&mut stdin, &mut stdout, 1, RequestKind::Hello { protocol: 999 });
    assert!(matches!(r_bad.kind, ResponseKind::Error { ref code, .. } if code == "PROTOCOL_MISMATCH"));

    // 2. Valid Hello
    let r_ok = rpc(&mut stdin, &mut stdout, 2, RequestKind::Hello { protocol: PROTOCOL });
    assert!(matches!(r_ok.kind, ResponseKind::Hello { protocol: PROTOCOL, .. }));

    // 3. Compile + Execute valid SHA256
    let r_comp = rpc(
        &mut stdin,
        &mut stdout,
        3,
        RequestKind::Compile {
            plan_id: "p1".into(),
            engine: "MmsmLibTorch".into(),
            model_id: None,
            ir: MathIr::new(),
            run_dir: tmp.to_string_lossy().into_owned(),
            defaults: Default::default(),
            choices: Default::default(),
            weights: vec![],
            contents: vec![],
        },
    );
    assert!(matches!(r_comp.kind, ResponseKind::Ok { .. }));

    let r_exec = rpc(
        &mut stdin,
        &mut stdout,
        4,
        RequestKind::Execute {
            plan_id: "p1".into(),
            run_dir: tmp.to_string_lossy().into_owned(),
            inputs: vec![InputRef {
                symbol: "A".into(),
                file: "a.bin".into(),
                sha256: sha,
            }],
            sets: Default::default(),
            tuples: Default::default(),
            outputs: vec![],
        },
    );
    // the input passes the checks: without the feature `libtorch` the engine is not built, and the worker says so;
    // with it, LibTorch reads the input, which is not a `.npy` file
    let expected = if cfg!(feature = "libtorch") {
        "BAD_INPUT"
    } else {
        "ENGINE_NOT_BUILT"
    };
    assert!(
        matches!(r_exec.kind, ResponseKind::Error { ref code, ref message, .. }
            if code == expected && message.contains(if cfg!(feature = "libtorch") { "a.bin" } else { "MmsmLibTorch" })),
        "{:?}",
        r_exec.kind
    );

    // 4. Tampered SHA256 rejected
    let r_tamper = rpc(
        &mut stdin,
        &mut stdout,
        5,
        RequestKind::Execute {
            plan_id: "p1".into(),
            run_dir: tmp.to_string_lossy().into_owned(),
            inputs: vec![InputRef {
                symbol: "A".into(),
                file: "a.bin".into(),
                sha256: "0000".into(),
            }],
            sets: Default::default(),
            tuples: Default::default(),
            outputs: vec![],
        },
    );
    assert!(matches!(r_tamper.kind, ResponseKind::Error { ref code, .. } if code == "SECURITY_OR_HASH_ERROR"));

    // 5. Path traversal rejected
    let r_trav = rpc(
        &mut stdin,
        &mut stdout,
        6,
        RequestKind::Execute {
            plan_id: "p1".into(),
            run_dir: tmp.to_string_lossy().into_owned(),
            inputs: vec![InputRef {
                symbol: "A".into(),
                file: "../etc/passwd".into(),
                sha256: "0000".into(),
            }],
            sets: Default::default(),
            tuples: Default::default(),
            outputs: vec![],
        },
    );
    assert!(matches!(r_trav.kind, ResponseKind::Error { ref code, .. } if code == "SECURITY_OR_HASH_ERROR"));

    // 6. Shutdown cleanly
    let r_shut = rpc(&mut stdin, &mut stdout, 7, RequestKind::Shutdown {});
    assert!(matches!(r_shut.kind, ResponseKind::Ok { .. }));
    let _ = child.wait();
    let _ = std::fs::remove_dir_all(&tmp);
}

/// What the worker takes from itself (docs/Worker.md, "What the worker may do"): files that everybody may read and the
/// network are closed to its process.
#[cfg(target_os = "linux")]
#[test]
fn the_process_closes_the_files_and_the_network_to_itself() {
    let out = Command::new(env!("CARGO_BIN_EXE_moqui-math-worker"))
        .args(["--self-test", "--max-memory-mb=4096"])
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(said.contains("memory: ok, 4096 MB"), "{said}");
    assert!(
        said.contains("files and network: ok, /etc/passwd and TCP are refused"),
        "{said}"
    );
}

/// The run root is the directory the worker starts in: a run directory elsewhere is closed, whatever the request says.
#[cfg(target_os = "linux")]
#[test]
fn a_run_directory_outside_of_the_run_root_is_closed() {
    let base = std::env::temp_dir().join(format!("mw-outside-{}", std::process::id()));
    let (root, other) = (base.join("root"), base.join("other"));
    for d in [&root, &other] {
        std::fs::create_dir_all(d).unwrap();
        std::fs::write(d.join("w.npy"), b"x").unwrap();
    }
    let mut child = spawn_worker(&root);
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let sha: String = Sha256::digest(b"x").iter().map(|b| format!("{b:02x}")).collect();
    let mut compile = |id: u64, dir: &std::path::Path| {
        let weights = vec![InputRef {
            symbol: "w".into(),
            file: "w.npy".into(),
            sha256: sha.clone(),
        }];
        let kind = RequestKind::Compile {
            plan_id: format!("p{id}"),
            engine: "MmsmLibTorch".into(),
            model_id: None,
            ir: MathIr::new(),
            run_dir: dir.to_string_lossy().into_owned(),
            defaults: Default::default(),
            choices: Default::default(),
            weights,
            contents: vec![],
        };
        match rpc(&mut stdin, &mut stdout, id, kind).kind {
            ResponseKind::Error { message, .. } => message,
            other => panic!("{other:?}"),
        }
    };
    // inside, the file is read, and is not an array
    let inside = compile(1, &root);
    assert!(inside.contains("w.npy") && !inside.contains("denied"), "{inside}");
    let outside = compile(2, &other);
    assert!(outside.contains("denied"), "{outside}");
    let _ = rpc(&mut stdin, &mut stdout, 3, RequestKind::Shutdown {});
    let _ = child.wait();
    let _ = std::fs::remove_dir_all(&base);
}

/// An allocation past `--max-memory-mb` fails in the worker, which answers or ends: it does not take the memory of the
/// machine.
#[cfg(all(target_os = "linux", feature = "libtorch"))]
#[test]
fn an_array_larger_than_the_memory_given_is_an_error() {
    use math_lang::vocab::seed::SeedVocabulary;
    let dir = std::env::temp_dir().join(format!("mw-memory-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let component = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let vocab = SeedVocabulary::load_from_component_dir(&component).unwrap();
    let src = |n: usize| {
        format!(
            "definition Large : DeepLearningModel, Inference\n  let u ∈ ℝ^{{1×1}}\n  s ≔ sum(expand(u; shape = ({n}, {n})) + 1)\nmodel large ≔ Large\n"
        )
    };
    let run = |n: usize| {
        let translated = math_lang::translate(&src(n), "large.math", &vocab, &Default::default());
        let ir = MathIr::from_seed_xml(&translated.unwrap_or_else(|d| panic!("{d:?}")).xml).unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_moqui-math-worker"))
            .arg("--max-memory-mb=2048")
            .current_dir(&dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let bytes =
            math_engines::tensor::write_npy(&math_engines::tensor::TensorData::new(vec![1, 1], vec![1.0]).unwrap());
        std::fs::write(dir.join("u.npy"), &bytes).unwrap();
        let sha256: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        let run_dir = dir.to_string_lossy().into_owned();
        let compiled = rpc(
            &mut stdin,
            &mut stdout,
            1,
            RequestKind::Compile {
                plan_id: "l".into(),
                engine: "MmsmLibTorch".into(),
                model_id: Some("large".into()),
                ir: ir.clone(),
                run_dir: run_dir.clone(),
                defaults: vocab.parameter_defaults().into_iter().collect(),
                choices: Default::default(),
                weights: vec![],
                contents: vec![],
            },
        );
        assert!(matches!(compiled.kind, ResponseKind::Ok { .. }), "{compiled:?}");
        let request = Request {
            id: 2,
            kind: RequestKind::Execute {
                plan_id: "l".into(),
                run_dir,
                inputs: vec![InputRef {
                    symbol: "u".into(),
                    file: "u.npy".into(),
                    sha256,
                }],
                sets: Default::default(),
                tuples: Default::default(),
                outputs: vec!["s".into()],
            },
        };
        writeln!(stdin, "{}", serde_json::to_string(&request).unwrap()).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        drop(stdin);
        let _ = child.wait();
        line
    };
    // 7.2 GB for the sum of 30000 × 30000 numbers
    let line = run(30000);
    assert!(line.contains("allocate memory"), "{line}");
    // 72 MB are within the limit
    let line = run(3000);
    assert!(line.contains("out_0.npy"), "{line}");
    let _ = std::fs::remove_dir_all(&dir);
}
