//! Framed line-delimited JSON IPC protocol between `moqui-math` and `moqui-math-worker`.

use math_ir::MathIr;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Shared protocol version checked on `Hello`. 2: `Compile` names the engine and the model. 3: `Compile` carries the
/// seed's `ParameterDef` defaults (ADR 0007), so that the worker's engines read them as the server's do. 4: resident
/// plans (docs/Worker.md, T7.3): `Compile` carries the model's data files, `Execute` its run directory, `Pong` the
/// files read and the bytes held. 7: `Execute` carries the members of the sets and the tuples of the tuple sets that the
/// run gives (Language.md 3.4, 8.10). 8: `Compile` carries the seed's choices, `Ok` what a training measured (Language.md
/// 8.14). 9: `Ok` carries the curve of a training, the loss and the learning rate after each epoch.
pub const PROTOCOL: u32 = 9;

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
    /// `plan_id` is the plan's key: a `Compile` of a plan the worker holds changes nothing.
    Compile {
        plan_id: String,
        engine: String,
        #[serde(default)]
        model_id: Option<String>,
        ir: MathIr,
        run_dir: String,
        /// The seed's defaults by `parameterDefId` (`LayerNormEpsilon`, …), for the parameters a model leaves out.
        #[serde(default, deserialize_with = "numbers")]
        defaults: BTreeMap<String, f64>,
        /// The seed's `defaultEnumId` of each choice setting (`LibTorchOptimizer`), by `parameterDefId`.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        choices: BTreeMap<String, String>,
        /// The model's data files in `run_dir`, read once and kept with the plan.
        #[serde(default)]
        weights: Vec<InputRef>,
        /// The files of the model's contents in `run_dir` (an ONNX graph), by content id as `symbol`, read once and
        /// kept with the plan (protocol 5, phase 3 section 3).
        #[serde(default)]
        contents: Vec<InputRef>,
    },
    Execute {
        plan_id: String,
        /// Where this run's inputs are and its outputs go.
        run_dir: String,
        inputs: Vec<InputRef>,
        /// The members of the sets the run gives, in order.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        sets: BTreeMap<String, Vec<String>>,
        /// The tuples of the tuple sets the run gives, in order.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        tuples: BTreeMap<String, Vec<Vec<String>>>,
        outputs: Vec<String>,
    },
    Release {
        plan_id: String,
    },
    Ping {},
    Shutdown {},
}

/// A map of numbers read through `serde_json::Value`: inside an enum with `#[serde(tag)]` serde buffers the fields,
/// and with serde_json's `arbitrary_precision` (on in the server's build) a buffered number is no longer an `f64`;
/// a `Value` still recognises it.
fn numbers<'de, D: serde::Deserializer<'de>>(d: D) -> Result<BTreeMap<String, f64>, D::Error> {
    let raw = BTreeMap::<String, serde_json::Value>::deserialize(d)?;
    raw.into_iter()
        .map(|(k, v)| match v.as_f64() {
            Some(x) => Ok((k, x)),
            None => Err(serde::de::Error::custom(format!("default {k}: {v} is not a number"))),
        })
        .collect()
}

/// The points of a curve, read through `serde_json::Value` as `numbers` reads its numbers: inside a tagged enum a number
/// of a server built with `arbitrary_precision` would not be an `f64`.
fn points<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<[f64; 3]>, D::Error> {
    let raw = Vec::<Vec<serde_json::Value>>::deserialize(d)?;
    raw.into_iter()
        .map(
            |p| match p.iter().map(serde_json::Value::as_f64).collect::<Option<Vec<f64>>>() {
                Some(v) if v.len() == 3 => Ok([v[0], v[1], v[2]]),
                _ => Err(serde::de::Error::custom(format!(
                    "a point of a curve is three numbers, not {p:?}"
                ))),
            },
        )
        .collect()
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
        /// The library and its version behind each engine (`HiGHS 1.16.0`), for `get#ProviderStatus`.
        #[serde(default)]
        versions: BTreeMap<String, String>,
    },
    Ok {
        outputs: Vec<OutputRef>,
        /// The solver's status (`Solved`, `Infeasible`, …) when the engine solves a problem; `Solved` when absent
        /// (protocol 6, phase 3 section 4).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        outcome: Option<String>,
        /// What the run should record (iterations, the MIP gap).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        messages: Vec<String>,
        /// What the run measured, by field of `MathModelPerf` (`epochs`, `trainLossFinal`).
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty", deserialize_with = "numbers")]
        measures: BTreeMap<String, f64>,
        /// The curve of a training (Language.md 8.14): for each epoch, the epoch, the loss on all the data after it and the
        /// learning rate of its steps.
        #[serde(default, skip_serializing_if = "Vec::is_empty", deserialize_with = "points")]
        curve: Vec<[f64; 3]>,
    },
    Pong {
        resident_plans: usize,
        cache_hits: u64,
        /// The data files read by `Compile` since the process started.
        weight_files_read: u64,
        /// The bytes of the data files' values the plans hold.
        resident_bytes: u64,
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
                    defaults: BTreeMap::from([("LayerNormEpsilon".into(), 1e-5)]),
                    choices: BTreeMap::from([("LibTorchOptimizer".into(), "LtoAdam".into())]),
                    weights: vec![InputRef {
                        symbol: "W".into(),
                        file: "w_0.npy".into(),
                        sha256: "def".into(),
                    }],
                    contents: vec![InputRef {
                        symbol: "M_f".into(),
                        file: "c_0.onnx".into(),
                        sha256: "abc".into(),
                    }],
                },
            },
            Request {
                id: 3,
                kind: RequestKind::Execute {
                    plan_id: "p1".into(),
                    run_dir: "/tmp/run2".into(),
                    inputs: vec![InputRef {
                        symbol: "A".into(),
                        file: "A.safetensors".into(),
                        sha256: "abc".into(),
                    }],
                    sets: BTreeMap::from([("V".into(), vec!["a".into(), "b".into()])]),
                    tuples: BTreeMap::from([("E".into(), vec![vec!["a".into(), "b".into()]])]),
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

    /// What a training measured and its curve come back as they went, with the numbers of `arbitrary_precision`.
    #[test]
    fn a_training_answer_keeps_its_measures_and_its_curve() {
        let answer = Response {
            id: 7,
            kind: ResponseKind::Ok {
                outputs: vec![],
                outcome: Some("Solved".into()),
                messages: vec!["training: 2 steps on all the data".into()],
                measures: BTreeMap::from([("epochs".into(), 2.0), ("trainLossFinal".into(), 0.25)]),
                curve: vec![[1.0, 0.5, 0.1], [2.0, 0.25, 0.05]],
            },
        };
        let json = serde_json::to_string(&answer).unwrap();
        assert_eq!(serde_json::from_str::<Response>(&json).unwrap(), answer);
        let short = json.replace("[2.0,0.25,0.05]", "[2.0,0.25]");
        assert!(serde_json::from_str::<Response>(&short).is_err());
    }
}
