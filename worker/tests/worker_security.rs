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
        },
    );
    assert!(matches!(r_comp.kind, ResponseKind::Ok { .. }));

    let r_exec = rpc(
        &mut stdin,
        &mut stdout,
        4,
        RequestKind::Execute {
            plan_id: "p1".into(),
            inputs: vec![InputRef {
                symbol: "A".into(),
                file: "a.bin".into(),
                sha256: sha,
            }],
            outputs: vec![],
        },
    );
    // the input passes the checks; no engine is built in this worker yet (M7–M8), and it says so
    assert!(
        matches!(r_exec.kind, ResponseKind::Error { ref code, ref message, .. }
            if code == "ENGINE_NOT_BUILT" && message.contains("MmsmLibTorch")),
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
            inputs: vec![InputRef {
                symbol: "A".into(),
                file: "a.bin".into(),
                sha256: "0000".into(),
            }],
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
            inputs: vec![InputRef {
                symbol: "A".into(),
                file: "../etc/passwd".into(),
                sha256: "0000".into(),
            }],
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
