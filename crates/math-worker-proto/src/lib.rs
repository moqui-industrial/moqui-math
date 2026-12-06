//! Framed line-delimited JSON IPC protocol between `moqui-math` and `moqui-math-worker`.

use math_ir::MathIr;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Shared protocol version checked on `Hello`. 2: `Compile` names the engine and the model.
pub const PROTOCOL: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputRef {
    pub symbol: String,
    pub file: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputRef {
    pub symbol: String,
    pub file: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub id: u64,
    pub kind: RequestKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum RequestKind {
    Hello {
        protocol: u32,
    },
    /// `ir` holds the model's records; the worker runs model `model_id` (the only one when absent) on `engine`.
    Compile {
        plan_id: String,
        engine: String,
        #[serde(default)]
        model_id: Option<String>,
        ir: MathIr,
        run_dir: String,
    },
    Execute {
        plan_id: String,
        inputs: Vec<InputRef>,
        outputs: Vec<String>,
    },
    Release {
        plan_id: String,
    },
    Ping {},
    Shutdown {},
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Response {
    pub id: u64,
    pub kind: ResponseKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", deny_unknown_fields)]
pub enum ResponseKind {
    Hello {
        protocol: u32,
        worker_version: String,
        engines: Vec<String>,
        capabilities: BTreeMap<String, Vec<String>>,
    },
    Ok {
        outputs: Vec<OutputRef>,
    },
    Pong {
        resident_plans: usize,
        cache_hits: u64,
    },
    Error {
        code: String,
        message: String,
        #[serde(default)]
        transformation_id: Option<String>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_every_message_and_reject_unknown_fields() {
        let reqs = vec![
            Request {
                id: 1,
                kind: RequestKind::Hello { protocol: PROTOCOL },
            },
            Request {
                id: 2,
                kind: RequestKind::Compile {
                    plan_id: "p1".into(),
                    engine: "MmsmLibTorch".into(),
                    model_id: Some("m1".into()),
                    ir: MathIr::new(),
                    run_dir: "/tmp/run1".into(),
                },
            },
            Request {
                id: 3,
                kind: RequestKind::Execute {
                    plan_id: "p1".into(),
                    inputs: vec![InputRef {
                        symbol: "A".into(),
                        file: "A.safetensors".into(),
                        sha256: "abc".into(),
                    }],
                    outputs: vec!["C".into()],
                },
            },
            Request {
                id: 4,
                kind: RequestKind::Release { plan_id: "p1".into() },
            },
            Request {
                id: 5,
                kind: RequestKind::Ping {},
            },
            Request {
                id: 6,
                kind: RequestKind::Shutdown {},
            },
        ];
        for r in reqs {
            let json = serde_json::to_string(&r).unwrap();
            let back: Request = serde_json::from_str(&json).unwrap();
            assert_eq!(r, back);
        }

        let bad_unknown = r#"{"id":1,"kind":{"op":"Ping","extra":123}}"#;
        assert!(serde_json::from_str::<Request>(bad_unknown).is_err());

        let bad_missing = r#"{"id":1,"kind":{"op":"Hello"}}"#;
        assert!(serde_json::from_str::<Request>(bad_missing).is_err());
    }
}
