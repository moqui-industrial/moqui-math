//! `MmsmOnnx` (phase 3, section 3): a model whose functions are implemented by ONNX graphs
//! (`f : D → C implemented by "m.onnx" (Onnx)`). The model is evaluated as by the reference executor; each call of
//! such a function runs its graph in ONNX Runtime, loaded from `ORT_DYLIB_PATH` (Language.md 8.6).

use math_engines::eval::Eval;
use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Text};
use math_ir::MathIr;
use ort::environment::Environment;
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, TensorElementType, ValueType};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The operations it runs: those of the reference executor, and the functions implemented by content.
pub fn operations() -> Vec<String> {
    let mut ops: Vec<String> = math_engines::eval::REFERENCE_OPERATIONS
        .iter()
        .map(|o| o.to_string())
        .collect();
    ops.push("TtOpaqueFunction".into());
    ops
}

fn msg(s: String) -> Text {
    Text::from(s)
}

/// The one environment of the process, on the library of `ORT_DYLIB_PATH`.
fn environment() -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| {
        let path = std::env::var("ORT_DYLIB_PATH").map_err(|_| "ORT_DYLIB_PATH is not set".to_string())?;
        ort::init_from(&path)
            .map_err(|e| format!("{path}: {e}"))?
            .with_name("moqui-math")
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// The graphs of a plan, by content id: loaded from their bytes at the first call and kept with the plan.
#[derive(Default)]
pub struct Graphs {
    pub bytes: BTreeMap<String, Vec<u8>>,
    sessions: BTreeMap<String, Session>,
}

impl Graphs {
    pub fn new(bytes: BTreeMap<String, Vec<u8>>) -> Self {
        Self {
            bytes,
            sessions: BTreeMap::new(),
        }
    }

    fn session(&mut self, content: &str, id: &str) -> Result<&mut Session, MathError> {
        if !self.sessions.contains_key(content) {
            let bytes = self.bytes.get(content).ok_or_else(|| {
                MathError::coded(
                    "E020",
                    msg(format!(
                        "Transformation {id}: the graph of content {content} was not given to the worker"
                    )),
                    id,
                )
            })?;
            let fail = |e: String| {
                MathError::coded(
                    "E020",
                    msg(format!(
                        "Transformation {id}: content {content} is not an ONNX graph ONNX Runtime loads: {e}"
                    )),
                    id,
                )
            };
            let env = environment().map_err(fail)?;
            let session = Session::builder(env)
                .map_err(|e| fail(e.to_string()))?
                .commit_from_memory(bytes)
                .map_err(|e| fail(e.to_string()))?;
            self.sessions.insert(content.to_string(), session);
        }
        Ok(self.sessions.get_mut(content).expect("inserted above"))
    }

    /// The value of a call: its arguments to the graph's inputs, in order; its first output, as `float64`.
    pub fn call(
        &mut self,
        content: &str,
        id: &str,
        args: &[TensorData],
        codomain: Option<&[usize]>,
    ) -> Result<TensorData, MathError> {
        let shape_err =
            |m: String| MathError::coded("E014", msg(format!("Transformation {id} (TtOpaqueFunction): {m}")), id);
        let session = self.session(content, id)?;
        let inputs: Vec<(String, ValueType)> = session
            .inputs()
            .iter()
            .map(|o| (o.name().to_string(), o.dtype().clone()))
            .collect();
        if inputs.len() != args.len() {
            return Err(MathError::coded(
                "E013",
                msg(format!(
                    "Transformation {id} (TtOpaqueFunction): the graph of {content} has {} inputs, the call gives {}",
                    inputs.len(),
                    args.len()
                )),
                id,
            ));
        }
        let mut values: Vec<(String, SessionInputValue<'static>)> = Vec::new();
        for ((name, dtype), a) in inputs.iter().zip(args) {
            let (ty, want) = match dtype {
                ValueType::Tensor { ty, shape, .. } => (*ty, shape.to_vec()),
                other => return Err(shape_err(format!("input {name} is a {other}, not a tensor"))),
            };
            let fits =
                want.len() == a.shape.len() && want.iter().zip(&a.shape).all(|(w, g)| *w < 0 || *w as usize == *g);
            if !fits {
                return Err(shape_err(format!(
                    "an argument of shape {:?} for the input {name} of shape {want:?}",
                    a.shape
                )));
            }
            let dims: Vec<i64> = a.shape.iter().map(|d| *d as i64).collect();
            let whole = |name: &str, lo: f64, hi: f64| whole_in(name, &a.data, lo, hi).map_err(shape_err);
            let ort_err = |e: ort::Error| shape_err(e.to_string());
            let value: SessionInputValue<'static> = match ty {
                TensorElementType::Float32 => {
                    single_in(name, &a.data).map_err(shape_err)?;
                    Tensor::from_array((dims, a.data.iter().map(|v| *v as f32).collect::<Vec<_>>()))
                        .map_err(ort_err)?
                        .into()
                }
                TensorElementType::Float64 => Tensor::from_array((dims, a.data.clone())).map_err(ort_err)?.into(),
                TensorElementType::Int64 => {
                    // 2^63 is not an i64: the largest f64 below it is the bound
                    whole(name, I64_LOW, I64_HIGH)?;
                    Tensor::from_array((dims, a.data.iter().map(|v| *v as i64).collect::<Vec<_>>()))
                        .map_err(ort_err)?
                        .into()
                }
                TensorElementType::Int32 => {
                    whole(name, f64::from(i32::MIN), f64::from(i32::MAX))?;
                    Tensor::from_array((dims, a.data.iter().map(|v| *v as i32).collect::<Vec<_>>()))
                        .map_err(ort_err)?
                        .into()
                }
                TensorElementType::Bool => {
                    boolean_in(name, &a.data).map_err(shape_err)?;
                    Tensor::from_array((dims, a.data.iter().map(|v| *v != 0.0).collect::<Vec<_>>()))
                        .map_err(ort_err)?
                        .into()
                }
                other => {
                    return Err(MathError::coded(
                        "E013",
                        msg(format!(
                            "Transformation {id} (TtOpaqueFunction): input {name} of element type {other:?}"
                        )),
                        id,
                    ));
                }
            };
            values.push((name.clone(), value));
        }
        let outputs = session.run(values).map_err(|e| {
            MathError::coded(
                "E013",
                msg(format!("Transformation {id} (TtOpaqueFunction): ONNX Runtime: {e}")),
                id,
            )
        })?;
        let first = &outputs[0];
        let read = |e: ort::Error| shape_err(format!("its first output: {e}"));
        let (shape, data): (Vec<usize>, Vec<f64>) = match first.dtype() {
            ValueType::Tensor {
                ty: TensorElementType::Float32,
                ..
            } => {
                let (s, d) = first.try_extract_tensor::<f32>().map_err(read)?;
                (
                    s.iter().map(|x| *x as usize).collect(),
                    d.iter().map(|x| *x as f64).collect(),
                )
            }
            ValueType::Tensor {
                ty: TensorElementType::Float64,
                ..
            } => {
                let (s, d) = first.try_extract_tensor::<f64>().map_err(read)?;
                (s.iter().map(|x| *x as usize).collect(), d.to_vec())
            }
            ValueType::Tensor {
                ty: TensorElementType::Int64,
                ..
            } => {
                let (s, d) = first.try_extract_tensor::<i64>().map_err(read)?;
                (
                    s.iter().map(|x| *x as usize).collect(),
                    d.iter().map(|x| *x as f64).collect(),
                )
            }
            ValueType::Tensor {
                ty: TensorElementType::Int32,
                ..
            } => {
                let (s, d) = first.try_extract_tensor::<i32>().map_err(read)?;
                (
                    s.iter().map(|x| *x as usize).collect(),
                    d.iter().map(|x| *x as f64).collect(),
                )
            }
            other => {
                return Err(shape_err(format!(
                    "its first output is a {other}, not a tensor of numbers"
                )));
            }
        };
        let shape = fit_output(&shape, codomain).map_err(shape_err)?;
        TensorData::new(shape, data).map_err(|e| shape_err(e.to_string()))
    }
}

/// The shape of a graph's output in the model: the codomain's when it is the same shape with axes of size 1 added or
/// removed (`[1, k]` for `ℝ^{k}`); another shape, even of as many elements, is refused (Language.md 8.6). Without a
/// codomain of known sizes the graph's own shape is kept.
fn fit_output(shape: &[usize], codomain: Option<&[usize]>) -> Result<Vec<usize>, String> {
    let Some(c) = codomain else {
        return Ok(shape.to_vec());
    };
    let core = |s: &[usize]| s.iter().copied().filter(|d| *d != 1).collect::<Vec<_>>();
    if core(shape) == core(c) {
        Ok(c.to_vec())
    } else {
        Err(format!("its first output has the shape {shape:?}, and its codomain {c:?}"))
    }
}

/// The shape a transformation's result is declared with, when every axis has a size.
fn declared_shape(view: &ModelView<'_>, id: &str) -> Option<Vec<usize>> {
    let attrs = view.transformation(id)?;
    let size = |entity: &str, key: &str, field: &str| -> Option<usize> {
        view.ir
            .entities
            .get(entity)?
            .get(key)?
            .get(field)?
            .parse::<i64>()
            .ok()
            .filter(|n| *n >= 0)
            .map(|n| n as usize)
    };
    if let Some(v) = attrs.get("resultVectorId") {
        return Some(vec![size("moqui.math.Vector", v, "dimension")?]);
    }
    if let Some(m) = attrs.get("resultMatrixId") {
        return Some(vec![
            size("moqui.math.Matrix", m, "rows")?,
            size("moqui.math.Matrix", m, "cols")?,
        ]);
    }
    let tensor = attrs.get("resultTensorId")?;
    let axes = view.ir.entities.get("moqui.math.TensorAxis")?;
    let mut sizes: Vec<(usize, i64)> = axes
        .values()
        .filter(|a| a.get("tensorId") == Some(tensor))
        .filter_map(|a| Some((a.get("axisIndex")?.parse().ok()?, a.get("axisSize")?.parse().ok()?)))
        .collect();
    sizes.sort();
    sizes.iter().map(|(_, s)| (*s >= 0).then_some(*s as usize)).collect()
}

/// Runs the model, the functions implemented by content through `graphs`.
pub fn run(
    ir: &MathIr,
    model_id: Option<&str>,
    defaults: &BTreeMap<String, f64>,
    inputs: &Inputs,
    outputs: &[String],
    graphs: &mut Graphs,
) -> Result<BTreeMap<String, TensorData>, MathError> {
    let mut view = ModelView::new(ir, model_id)?;
    view.set_defaults(defaults.iter().map(|(k, v)| (k.clone(), *v)).collect());
    view.bind_inputs(inputs)?;
    let outputs = if outputs.is_empty() {
        math_engines::default_outputs(&view)
    } else {
        outputs.to_vec()
    };
    let view = &view;
    let mut ev: Eval<'_, '_, f64> = Eval::new(view);
    ev.opaque = Some(Box::new(move |content: &str, id: &str, args: &[TensorData]| {
        let codomain = declared_shape(view, id);
        graphs.call(content, id, args, codomain.as_deref())
    }));
    let mut out = BTreeMap::new();
    for name in outputs {
        let value = math_engines::evaluate_symbol(view, &mut ev, &name)?;
        out.insert(name, value);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    //! Parity with the reference executor on the same graph written in `.math` (phase 3, section 3: 1e-5), and the
    //! output ONNX Runtime gave when the fixture was made.
    use super::*;
    use math_engines::{MathProvider, PlanRequest, ReferenceProvider, RunBudget};
    use math_lang::vocab::seed::SeedVocabulary;
    use math_lang::{Options, translate};
    use std::path::{Path, PathBuf};

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../test/fixtures/onnx")
            .join(name)
    }

    fn npy(name: &str) -> TensorData {
        math_engines::tensor::read_npy(&std::fs::read(fixture(name)).unwrap()).unwrap()
    }

    fn vocab() -> SeedVocabulary {
        SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("..")).unwrap()
    }

    fn ir_of(src: &str) -> MathIr {
        let t = translate(src, "test.math", &vocab(), &Options::default())
            .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
        MathIr::from_seed_xml(&t.xml).unwrap()
    }

    fn defaults() -> BTreeMap<String, f64> {
        vocab().parameter_defaults().into_iter().collect()
    }

    fn given(pairs: Vec<(&str, TensorData)>) -> Inputs {
        let mut i = Inputs::default();
        for (n, t) in pairs {
            i.tensors.insert(n.to_string(), t);
        }
        i
    }

    const ONNX: &str = "definition Classifier : DeepLearningModel, Inference
  let x ∈ ℝ^{1×8}
  f : ℝ^{1×8} → ℝ^{4}   implemented by \"onnx/classifier.onnx\" (Onnx)
  y ≔ f(x)
model classifier ≔ Classifier solved by Onnx
";

    fn graphs_of(definition: &str) -> Graphs {
        let bytes = std::fs::read(fixture("classifier.onnx")).unwrap();
        Graphs::new(BTreeMap::from([(format!("{definition}_f"), bytes)]))
    }

    fn graphs() -> Graphs {
        graphs_of("Classifier")
    }

    fn onnx(src: &str, inputs: &Inputs, graphs: &mut Graphs) -> Result<BTreeMap<String, TensorData>, MathError> {
        run(&ir_of(src), None, &defaults(), inputs, &[], graphs)
    }

    fn largest(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(a, b)| if a == b || (a.is_nan() && b.is_nan()) { 0.0 } else { (a - b).abs() }).fold(0.0, |m: f64, d: f64| if m.is_nan() || d.is_nan() { f64::NAN } else { m.max(d) })
    }

    #[test]
    fn the_classifier_matches_the_same_graph_written_in_math() {
        let x = npy("x.npy");
        let y = &onnx(ONNX, &given(vec![("x", x.clone())]), &mut graphs()).unwrap()["y"];
        assert_eq!(y.shape, vec![4], "the shape of the codomain");
        // the same graph, run by the reference executor in float64 on the weights of the fixture
        let src = "definition Written : DeepLearningModel, Inference
  let x ∈ ℝ^{1×8},  W₁ ∈ ℝ^{8×16},  b₁ ∈ ℝ^{16},  W₂ ∈ ℝ^{16×4},  b₂ ∈ ℝ^{4}
  y ≔ softmax(ReLU(x W₁ + b₁) W₂ + b₂)
model written ≔ Written
";
        let inputs = given(vec![
            ("x", x),
            ("W₁", npy("w1.npy")),
            ("b₁", npy("b1.npy")),
            ("W₂", npy("w2.npy")),
            ("b₂", npy("b2.npy")),
        ]);
        let req = PlanRequest {
            defaults: defaults().into_iter().collect(),
            ..Default::default()
        };
        let reference = ReferenceProvider
            .compile(&ir_of(src), &req)
            .and_then(|mut p| p.execute(&inputs, &RunBudget::new(60, 1 << 30)))
            .unwrap();
        let r = &reference.tensors["y"];
        assert!(
            largest(&y.data, &r.data) < 1e-5,
            "ONNX Runtime {:?}, reference {:?}",
            y.data,
            r.data
        );
        // and what ONNX Runtime gave when the fixture was made
        assert!(largest(&y.data, &npy("y_ort.npy").data) < 1e-6, "{:?}", y.data);
    }

    #[test]
    fn a_call_with_the_wrong_arguments_is_refused() {
        let two = "definition Two : DeepLearningModel, Inference
  let x ∈ ℝ^{1×8},  z ∈ ℝ^{1×8}
  f : ℝ^{1×8} → ℝ^{4}   implemented by \"onnx/classifier.onnx\" (Onnx)
  y ≔ f(x, z)
model two ≔ Two solved by Onnx
";
        let x = npy("x.npy");
        let e = onnx(
            two,
            &given(vec![("x", x.clone()), ("z", x.clone())]),
            &mut graphs_of("Two"),
        )
        .unwrap_err();
        assert_eq!(e.code, Some("E013"), "{}", e.message);
        let wide = ONNX.replace("ℝ^{1×8}", "ℝ^{1×9}");
        let e = onnx(
            &wide,
            &given(vec![("x", TensorData::new(vec![1, 9], vec![0.5; 9]).unwrap())]),
            &mut graphs(),
        )
        .unwrap_err();
        assert_eq!(e.code, Some("E014"), "{}", e.message);
    }

    #[test]
    fn a_graph_not_given_or_not_onnx_is_e020() {
        let x = given(vec![("x", npy("x.npy"))]);
        let e = onnx(ONNX, &x, &mut Graphs::default()).unwrap_err();
        assert_eq!(e.code, Some("E020"), "{}", e.message);
        let mut broken = Graphs::new(BTreeMap::from([("Classifier_f".to_string(), b"not a graph".to_vec())]));
        let e = onnx(ONNX, &x, &mut broken).unwrap_err();
        assert_eq!(e.code, Some("E020"), "{}", e.message);
    }

    /// R047: only the codomain's shape, with axes of size 1 added or removed, is taken; any other is refused.
    #[test]
    fn an_output_takes_the_codomain_only_in_its_own_shape() {
        assert_eq!(fit_output(&[1, 4], Some(&[4])), Ok(vec![4]));
        assert_eq!(fit_output(&[4], Some(&[1, 4])), Ok(vec![1, 4]));
        assert_eq!(fit_output(&[2, 1, 3], Some(&[2, 3])), Ok(vec![2, 3]));
        assert_eq!(fit_output(&[2, 3], Some(&[2, 3])), Ok(vec![2, 3]));
        assert_eq!(fit_output(&[1], Some(&[])), Ok(vec![]));
        assert_eq!(fit_output(&[5, 7], None), Ok(vec![5, 7]));
        for (got, want) in [(vec![2, 2], vec![4]), (vec![4], vec![2, 2]), (vec![3, 2], vec![2, 3]), (vec![0], vec![3]), (vec![3], vec![0]), (vec![6], vec![2, 3])] {
            let e = fit_output(&got, Some(&want)).unwrap_err();
            assert!(e.contains(&format!("{got:?}")) && e.contains(&format!("{want:?}")), "{e}");
        }
    }

    #[test]
    fn providers_md_documents_it() {
        let doc = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/Providers.md")).unwrap();
        let section = doc.split("### `MmsmOnnx`").nth(1).expect("a section ### `MmsmOnnx`");
        let section = section.split("\n#").next().unwrap();
        assert!(
            section.contains("Operations: those of `MmsmReference`, and `TtOpaqueFunction`."),
            "{section}"
        );
        assert_eq!(operations().len(), math_engines::eval::REFERENCE_OPERATIONS.len() + 1);
    }
}

/// The bounds of an i64 input: 2^63 is not an i64, and the largest f64 below it is the top.
const I64_LOW: f64 = -9_223_372_036_854_775_808.0;
const I64_HIGH: f64 = 9_223_372_036_854_774_784.0;

/// An integer input takes whole numbers its type holds, from `lo` to `hi`: a value out of range is refused, never
/// saturated by the cast.
fn whole_in(name: &str, data: &[f64], lo: f64, hi: f64) -> Result<(), String> {
    if data.iter().any(|v| v.fract() != 0.0) {
        return Err(format!("the integer input {name} takes whole numbers"));
    }
    match data.iter().find(|v| **v < lo || **v > hi) {
        Some(v) => Err(format!("the integer input {name} takes values from {lo} to {hi}, not {v}")),
        None => Ok(()),
    }
}

/// A 32-bit float input: a finite value that becomes infinite in 32 bits is refused.
fn single_in(name: &str, data: &[f64]) -> Result<(), String> {
    match data.iter().find(|v| v.is_finite() && !(**v as f32).is_finite()) {
        Some(v) => Err(format!("the input {name} in 32 bits does not hold {v}")),
        None => Ok(()),
    }
}

/// A boolean input takes 0 and 1.
fn boolean_in(name: &str, data: &[f64]) -> Result<(), String> {
    match data.iter().find(|v| **v != 0.0 && **v != 1.0) {
        Some(v) => Err(format!("the boolean input {name} takes 0 and 1, not {v}")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod input_tests {
    use super::*;

    #[test]
    fn inputs_out_of_their_type_are_refused_not_saturated() {
        let i32s = |v: &[f64]| whole_in("k", v, f64::from(i32::MIN), f64::from(i32::MAX));
        assert!(i32s(&[-2_147_483_648.0, 0.0, 2_147_483_647.0]).is_ok());
        assert!(i32s(&[2_147_483_648.0]).unwrap_err().contains("not 2147483648"));
        assert!(i32s(&[-2_147_483_649.0]).is_err());
        assert!(i32s(&[1.5]).unwrap_err().contains("whole numbers"));
        assert!(i32s(&[f64::NAN]).is_err() && i32s(&[f64::INFINITY]).is_err());
        let i64s = |v: &[f64]| whole_in("k", v, I64_LOW, I64_HIGH);
        assert!(i64s(&[I64_LOW, I64_HIGH]).is_ok());
        assert_eq!(I64_HIGH as i64, 9_223_372_036_854_774_784);
        assert!(i64s(&[9_223_372_036_854_775_808.0]).is_err());
        assert!(single_in("x", &[3.0e38, -1.0, f64::NAN]).is_ok());
        assert!(single_in("x", &[3.5e38]).is_err());
        assert!(boolean_in("b", &[0.0, 1.0]).is_ok() && boolean_in("b", &[2.0]).is_err());
    }
}
