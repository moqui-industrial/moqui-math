//! The fixtures of the boolean buffer contract (docs/BooleanBufferContract.md, BM5): each buffer decoded and compared
//! with the bits written as text in `expected.json`, and each invalid case refused with its code. The decoder here is
//! the test's own; the JavaScript check (`test/MathBooleanContract.spec.js`) has another.

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test/fixtures/boolean")
}

fn json(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixtures().join(name)).unwrap()).unwrap()
}

fn sha256(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    "sha256:".to_string() + &d.iter().map(|b| format!("{b:02x}")).collect::<String>()
}

/// The rows of a buffer as text, or the contract's code of its first failing check (section 3).
fn read(
    manifest: &Map<String, Value>,
    payload: &[u8],
    max_bytes: u64,
    members: Option<&Vec<Vec<String>>>,
) -> Result<Vec<String>, &'static str> {
    if manifest.get("version").and_then(Value::as_i64) != Some(1) {
        return Err("BB001");
    }
    let is = |k: &str, v: &str| manifest.get(k).and_then(Value::as_str) == Some(v);
    if !(is("layout", "row-major") && is("bitOrder", "lsb0") && is("encoding", "packed")) {
        return Err("BB007");
    }
    const LIMIT: f64 = 9_007_199_254_740_992.0; // 2^53
    let shape: Vec<f64> = manifest
        .get("shape")
        .and_then(Value::as_array)
        .ok_or("BB002")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(-1.0))
        .collect();
    if shape.is_empty() || shape.iter().any(|d| *d < 0.0 || d.fract() != 0.0 || *d >= LIMIT) {
        return Err("BB002");
    }
    let last = *shape.last().unwrap();
    let stride = (last / 8.0).ceil();
    let rows: f64 = shape[..shape.len() - 1].iter().product();
    if rows * stride >= LIMIT || manifest.get("rowStrideBytes").and_then(Value::as_f64) != Some(stride) {
        return Err("BB002");
    }
    let (rows, stride, last) = (rows as u64, stride as u64, last as u64);
    if rows * stride > max_bytes {
        return Err("BB008");
    }
    if payload.len() as u64 != rows * stride {
        return Err("BB003");
    }
    if manifest.get("payloadChecksum").and_then(Value::as_str) != Some(sha256(payload).as_str()) {
        return Err("BB005");
    }
    let (rows, stride, last) = (rows as usize, stride as usize, last as usize);
    for r in 0..rows {
        for j in last..stride * 8 {
            if payload[r * stride + j / 8] >> (j % 8) & 1 == 1 {
                return Err("BB004");
            }
        }
    }
    if let Some(axes) = manifest.get("axes") {
        let sizes: Option<Vec<u64>> = axes.as_array().map(|a| {
            a.iter()
                .map(|x| x.get("size").and_then(Value::as_u64).unwrap_or(u64::MAX))
                .collect()
        });
        if sizes
            .as_deref()
            .map(|s| s.iter().map(|d| *d as f64).collect::<Vec<_>>())
            != Some(shape.clone())
        {
            return Err("BB006");
        }
    }
    if let Some(members) = members {
        let axes = manifest.get("axes").and_then(Value::as_array).ok_or("BB006")?;
        for (axis, ms) in axes.iter().zip(members) {
            if axis.get("memberDigest").and_then(Value::as_str) != Some(sha256(ms.join("\n").as_bytes()).as_str()) {
                return Err("BB006");
            }
        }
    }
    Ok((0..rows)
        .map(|r| {
            (0..last)
                .map(|j| {
                    if payload[r * stride + j / 8] >> (j % 8) & 1 == 1 {
                        '1'
                    } else {
                        '0'
                    }
                })
                .collect()
        })
        .collect())
}

fn members_of(e: &Value) -> Option<Vec<Vec<String>>> {
    e.get("members").and_then(Value::as_array).map(|axes| {
        axes.iter()
            .map(|a| {
                a.as_array()
                    .unwrap()
                    .iter()
                    .map(|m| m.as_str().unwrap().to_string())
                    .collect()
            })
            .collect()
    })
}

#[test]
fn every_fixture_has_the_bits_and_the_checksum_of_expected_json() {
    let (manifest, expected) = (json("manifest.json"), json("expected.json"));
    let buffers = manifest["buffers"].as_object().unwrap();
    assert_eq!(buffers.len(), expected["buffers"].as_object().unwrap().len());
    for (name, m) in buffers {
        let e = &expected["buffers"][name];
        let payload = std::fs::read(fixtures().join(m["file"].as_str().unwrap())).unwrap();
        let hex: Vec<String> = payload.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex.join(" "), e["hex"].as_str().unwrap(), "{name}: payload");
        let rows = read(m.as_object().unwrap(), &payload, u64::MAX, members_of(e).as_ref())
            .unwrap_or_else(|c| panic!("{name}: {c}"));
        let want: Vec<String> = e["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_str().unwrap().to_string())
            .collect();
        assert_eq!(rows, want, "{name}: rows");
        assert_eq!(m["shape"], e["shape"], "{name}: shape");
    }
    // the values of the contract's text
    assert_eq!(std::fs::read(fixtures().join("vector-8.bin")).unwrap(), vec![0x4D]);
    assert_eq!(
        std::fs::read(fixtures().join("matrix-3x5.bin")).unwrap(),
        vec![0x15, 0x06, 0x1F]
    );
}

#[test]
fn every_invalid_case_is_refused_with_its_code() {
    let (manifest, expected) = (json("manifest.json"), json("expected.json"));
    for case in expected["invalid"].as_array().unwrap() {
        let from = case["from"].as_str().unwrap();
        let mut m = manifest["buffers"][from].as_object().unwrap().clone();
        let mut payload = std::fs::read(fixtures().join(m["file"].as_str().unwrap())).unwrap();
        let mut members = members_of(&expected["buffers"][from]);
        if let Some(change) = case.get("change").and_then(Value::as_object) {
            for (k, v) in change {
                m.insert(k.clone(), v.clone());
            }
        }
        if let Some(n) = case.get("truncate").and_then(Value::as_u64) {
            payload.truncate(payload.len() - n as usize);
        }
        if let Some(h) = case.get("append").and_then(Value::as_str) {
            payload.push(u8::from_str_radix(h, 16).unwrap());
        }
        if let Some(o) = case.get("orByte") {
            payload[o["at"].as_u64().unwrap() as usize] |= u8::from_str_radix(o["mask"].as_str().unwrap(), 16).unwrap();
        }
        if case.get("rechecksum").and_then(Value::as_bool) == Some(true) {
            m.insert("payloadChecksum".into(), Value::String(sha256(&payload)));
        }
        if let Some(s) = case.get("members") {
            let (axis, swap) = (s["axis"].as_u64().unwrap() as usize, s["swap"].as_array().unwrap());
            members.as_mut().unwrap()[axis]
                .swap(swap[0].as_u64().unwrap() as usize, swap[1].as_u64().unwrap() as usize);
        }
        let max = case.get("readerMaxBytes").and_then(Value::as_u64).unwrap_or(u64::MAX);
        let got = read(&m, &payload, max, members.as_ref());
        assert_eq!(got.err(), Some(case["code"].as_str().unwrap()), "{}", case["case"]);
    }
}
