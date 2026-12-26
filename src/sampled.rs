//! The services on sampled functions (docs/SampledFunctions.md): an `ApproximatedFunction` read from its samples,
//! evaluated, integrated, described, and smoothed or derived into another one linked to it.

use crate::conf::MathConf;
use crate::l10n::fail;
use crate::results::{component, kind_of};
use crate::services::{require_permission, stored_f64, tensor_value, to_f64, writing};
use math_engines::model::ModelView;
use math_engines::sampled::{Interpolation, Local, Sampled};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError};
use math_ir::MathIr;
use math_text::{Text, text};
use moqui_core::context::ExecutionContext;
use moqui_core::entity::{Condition, EntityFacade};
use moqui_core::native::{Parameters, ServiceInfo};
use moqui_core::transaction::TransactionAttribute;
use moqui_lib::error::Error as LibError;
use moqui_lib::object::{Value, ValueMap};
use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

/// The services' locations (MathServices.xml).
pub(crate) const EVALUATE: &str = moqui_core::service_location!(evaluate);
pub(crate) const INTEGRATE: &str = moqui_core::service_location!(integrate);
pub(crate) const STATISTICS: &str = moqui_core::service_location!(statistics);
pub(crate) const SMOOTH: &str = moqui_core::service_location!(smooth);
pub(crate) const DERIVE: &str = moqui_core::service_location!(derive);

const FUNCTION: &str = "moqui.math.ApproximatedFunction";
const SAMPLE: &str = "moqui.math.ApproximatedFunctionSample";

/// The codomain types that tell a list of one from a number.
const VECTOR_VALUED: &str = "AfctVector";
const NUMBER_VALUED: &str = "AfctScalar";

pub(crate) type Row = HashMap<String, Value>;

/// A function as its records have it.
struct Curve {
    id: String,
    header: Row,
    samples: Sampled,
    /// The shape of a value: `[]` a number, `[n]` a vector, `[r, c]` a matrix.
    shape: Vec<usize>,
    /// The spaces of a matrix value, from domain to codomain.
    spaces: Option<(Value, Value)>,
}

pub(crate) fn text_of<'a>(row: &'a Row, field: &str) -> Option<&'a str> {
    row.get(field).and_then(Value::as_str).filter(|s| !s.is_empty())
}

/// The shape of `width` values beside the abscissa: one is a number, or the list of one that a vector-valued function
/// declares (docs/SampledFunctions.md).
fn beside(header: &Row, width: usize) -> Vec<usize> {
    if width == 1 && text_of(header, "codomainTypeEnumId") != Some(VECTOR_VALUED) {
        Vec::new()
    } else {
        vec![width]
    }
}

pub(crate) fn whole(row: &Row, field: &str) -> Option<i64> {
    match row.get(field)? {
        Value::I32(i) => Some(i64::from(*i)),
        Value::I64(i) => Some(*i),
        v => stored_f64(v).filter(|v| v.fract() == 0.0).map(|v| v as i64),
    }
}

/// The rows of `entity` whose `field` is one of `ids`, with the fields asked.
pub(crate) fn rows(
    facade: &EntityFacade,
    batch: usize,
    entity: &str,
    field: &str,
    ids: &[String],
    fields: &[&str],
) -> Result<Vec<Row>, LibError> {
    let mut out = Vec::new();
    for chunk in ids.chunks(batch) {
        let found = facade
            .find(entity)?
            .condition(Condition::is_in(field, chunk.iter().map(Value::string).collect()))
            .use_cache(false)
            .list()?;
        out.extend(found.iter().map(|r| {
            let of = |f: &&str| {
                r.get(f)
                    .filter(|v| !matches!(v, Value::Null))
                    .map(|v| (f.to_string(), v.clone()))
            };
            fields.iter().filter_map(of).collect::<Row>()
        }));
    }
    Ok(out)
}

/// How many records of `entity` have `field` among `ids`, counted in the database: what a caller checks against a
/// memory limit before it reads them with [`rows`].
pub(crate) fn record_count(facade: &EntityFacade, batch: usize, entity: &str, field: &str, ids: &[String]) -> Result<usize, LibError> {
    let mut total = 0usize;
    for chunk in ids.chunks(batch) {
        let n = facade
            .find(entity)?
            .condition(Condition::is_in(field, chunk.iter().map(Value::string).collect()))
            .use_cache(false)
            .count()?;
        total = total.saturating_add(n.max(0) as usize);
    }
    Ok(total)
}

/// The components of each array of `ids`, by its id, in the order of `index`.
fn components(
    facade: &EntityFacade,
    batch: usize,
    (entity, key): (&str, &str),
    index: &[&str],
    ids: &[String],
) -> Result<HashMap<String, Vec<(Vec<i64>, f64)>>, LibError> {
    let mut fields = vec![key, "realValue", "imaginaryValue"];
    fields.extend(index);
    let mut out: HashMap<String, Vec<(Vec<i64>, f64)>> = HashMap::new();
    for r in rows(facade, batch, entity, key, ids, &fields)? {
        let Some(id) = text_of(&r, key) else { continue };
        let place: Option<Vec<i64>> = index.iter().map(|f| whole(&r, f)).collect();
        let (Some(place), Some(value)) = (place, r.get("realValue").and_then(stored_f64)) else {
            return Err(fail(text!("a component of ${record} has no number", record = id)));
        };
        if r.get("imaginaryValue").and_then(stored_f64).is_some_and(|y| y != 0.0) {
            return Err(fail(text!(
                "${record} is complex, and the samples of a function are real numbers",
                record = id
            )));
        }
        out.entry(id.to_string()).or_default().push((place, value));
    }
    for (id, c) in &mut out {
        c.sort_by(|a, b| a.0.cmp(&b.0));
        if c.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(fail(text!(
                "${record} has two components at the same place",
                record = id
            )));
        }
    }
    Ok(out)
}

/// Whether the components are those of an array of these sizes, each at its place, from 0.
fn in_place(components: &[(Vec<i64>, f64)], dims: &[usize]) -> bool {
    let size: usize = dims.iter().product();
    let at = |place: &[i64]| place.iter().zip(dims).fold(0, |n, (i, d)| n * *d as i64 + i);
    components.len() == size
        && components.iter().enumerate().all(|(k, (place, _))| {
            place.iter().zip(dims).all(|(i, d)| (0..*d as i64).contains(i)) && at(place) == k as i64
        })
}

fn read(ec: &ExecutionContext, facade: &EntityFacade, conf: &MathConf, id: &str) -> Result<Curve, LibError> {
    let _authz = ec.disable_authz();
    let one = [id.to_string()];
    let header = rows(
        facade,
        1,
        FUNCTION,
        "approximatedFunctionId",
        &one,
        &[
            "interpolationEnumId",
            "vectorSpaceEnumId",
            "codomainTypeEnumId",
            "parametrizationDegree",
            "parentFunctionId",
            "derivativeOrder",
            "modeledTransformationId",
            "sampleTensorId",
            "name",
        ],
    )?
    .pop()
    .ok_or_else(|| fail(text!("approximatedFunctionId ${id} not found", id)))?;
    if let Some(count) = whole(&header, "parametrizationDegree").filter(|d| *d != 1) {
        return Err(fail(text!(
            "ApproximatedFunction ${id} is of ${count} variables: only one of one variable is computed here",
            id,
            count
        )));
    }
    let refused = |problem: Text| fail(text!("ApproximatedFunction ${id}: ${problem}", id, problem = @problem));
    let batch = conf.query_batch_size;
    let mut samples = rows(
        facade,
        batch,
        SAMPLE,
        "approximatedFunctionId",
        &one,
        &[
            "approximatedFunctionSampleId",
            "sequenceNum",
            "sampleParameterId",
            "sampleVectorId",
            "sampleMatrixId",
        ],
    )?;
    samples.sort_by_key(|s| whole(s, "sequenceNum"));
    if let Some(tensor) = text_of(&header, "sampleTensorId").filter(|_| !samples.is_empty()) {
        return Err(refused(text!(
            "it has sample rows and the Tensor ${id} of samples: which ones are its samples is not said",
            id = tensor
        )));
    }
    let (x, y, shape, spaces) = if samples.is_empty() {
        let tensor = text_of(&header, "sampleTensorId").ok_or_else(|| refused(text!("no samples")))?;
        let (x, y) = table(facade, conf, tensor).map_err(refused)?;
        let shape = beside(&header, y[0].len());
        (x, y, shape, None)
    } else {
        points(facade, batch, &header, &one, &samples, &refused)?
    };
    let samples = Sampled::new(x, y).map_err(refused)?;
    Ok(Curve {
        id: id.to_string(),
        header,
        samples,
        shape,
        spaces,
    })
}

type Points = (Vec<f64>, Vec<Vec<f64>>, Vec<usize>, Option<(Value, Value)>);

/// The abscissa and the value of each sample: the time of a trajectory's points, in seconds, with the whole sample as
/// value, or the first component of the sample's vector with the rest of it, or its matrix, as value.
fn points(
    facade: &EntityFacade,
    batch: usize,
    header: &Row,
    function: &[String],
    samples: &[Row],
    refused: &dyn Fn(Text) -> LibError,
) -> Result<Points, LibError> {
    let times: HashMap<String, f64> = rows(
        facade,
        batch,
        "moqui.math.TrajectoryPoint",
        "approximatedFunctionId",
        function,
        &["approximatedFunctionSampleId", "pointTimeOffsetMillis"],
    )?
    .iter()
    .filter_map(|p| {
        let time = p.get("pointTimeOffsetMillis").and_then(stored_f64)?;
        Some((text_of(p, "approximatedFunctionSampleId")?.to_string(), time / 1000.0))
    })
    .collect();
    let ids = |field: &str| -> Vec<String> {
        samples
            .iter()
            .filter_map(|s| text_of(s, field).map(str::to_string))
            .collect()
    };
    let vectors = components(
        facade,
        batch,
        ("moqui.math.VectorComponent", "vectorId"),
        &["dimensionIndex"],
        &ids("sampleVectorId"),
    )?;
    let matrix_ids = ids("sampleMatrixId");
    let cells = components(
        facade,
        batch,
        ("moqui.math.MatrixComponent", "matrixId"),
        &["rowIndex", "colIndex"],
        &matrix_ids,
    )?;
    let matrices: HashMap<String, Row> = rows(
        facade,
        batch,
        "moqui.math.Matrix",
        "matrixId",
        &matrix_ids,
        &["matrixId", "rows", "cols", "domainSpaceEnumId", "codomainSpaceEnumId"],
    )?
    .into_iter()
    .filter_map(|m| Some((text_of(&m, "matrixId")?.to_string(), m)))
    .collect();
    let numbers: HashMap<String, f64> = rows(
        facade,
        batch,
        "moqui.math.Parameter",
        "parameterId",
        &ids("sampleParameterId"),
        &["parameterId", "numericValue"],
    )?
    .iter()
    .filter_map(|p| {
        Some((
            text_of(p, "parameterId")?.to_string(),
            p.get("numericValue").and_then(stored_f64)?,
        ))
    })
    .collect();

    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    let mut shape: Option<Vec<usize>> = None;
    let mut spaces = None;
    for s in samples {
        let number = whole(s, "sequenceNum").unwrap_or_default();
        let at = |problem: Text| refused(text!("sample ${number}: ${problem}", number, problem = @problem));
        let time = text_of(s, "approximatedFunctionSampleId")
            .and_then(|i| times.get(i))
            .copied();
        if time.is_none() && !times.is_empty() {
            return Err(at(text!("no pointTimeOffsetMillis, which other points have")));
        }
        let vector: Option<Vec<f64>> = match text_of(s, "sampleVectorId") {
            Some(v) => {
                let found = vectors
                    .get(v)
                    .ok_or_else(|| at(text!("the Vector ${id} has no components", id = v)))?;
                if !in_place(found, &[found.len()]) {
                    return Err(at(text!(
                        "the components of the Vector ${id} are not at 0, 1, 2, …",
                        id = v
                    )));
                }
                Some(found.iter().map(|c| c.1).collect())
            }
            None => None,
        };
        let matrix = match text_of(s, "sampleMatrixId") {
            Some(m) => {
                let record = matrices.get(m).ok_or_else(|| at(text!("no Matrix ${id}", id = m)))?;
                let size = |f: &str| whole(record, f).unwrap_or_default().max(0) as usize;
                let dims = vec![size("rows"), size("cols")];
                let found = cells.get(m).map_or(&[][..], Vec::as_slice);
                if found.is_empty() || found.len() != dims[0] * dims[1] {
                    return Err(at(text!(
                        "the Matrix ${id} has ${count} components, not ${rows} × ${cols}",
                        id = m,
                        count = found.len(),
                        rows = dims[0],
                        cols = dims[1]
                    )));
                }
                if !in_place(found, &dims) {
                    return Err(at(text!(
                        "the Matrix ${id} has a component outside its ${rows} × ${cols}",
                        id = m,
                        rows = dims[0],
                        cols = dims[1]
                    )));
                }
                let of = |f: &str| record.get(f).cloned().unwrap_or(Value::Null);
                let own = (of("domainSpaceEnumId"), of("codomainSpaceEnumId"));
                if *spaces.get_or_insert_with(|| own.clone()) != own {
                    return Err(at(text!(
                        "the Matrix ${id} is between other spaces than the first",
                        id = m
                    )));
                }
                Some((dims, found.iter().map(|c| c.1).collect::<Vec<f64>>()))
            }
            None => None,
        };
        let scalar = match text_of(s, "sampleParameterId") {
            Some(p) => Some(
                *numbers
                    .get(p)
                    .ok_or_else(|| at(text!("the Parameter ${id} has no number", id = p)))?,
            ),
            None => None,
        };
        let (x, dims, value) = match (time, vector, matrix, scalar) {
            (Some(t), Some(v), None, None) => (t, vec![v.len()], v),
            (Some(t), None, Some((dims, m)), None) => (t, dims, m),
            (Some(t), None, None, Some(p)) => (t, Vec::new(), vec![p]),
            (None, Some(v), None, None) if v.len() > 1 => (v[0], beside(header, v.len() - 1), v[1..].to_vec()),
            (None, Some(v), Some((dims, m)), None) if v.len() == 1 => (v[0], dims, m),
            (None, Some(v), None, Some(p)) if v.len() == 1 => (v[0], Vec::new(), vec![p]),
            (None, ..) => {
                return Err(at(text!(
                    "no abscissa: a trajectory's point has its pointTimeOffsetMillis, any other sample a vector whose first component is the abscissa"
                )));
            }
            (Some(_), ..) => return Err(at(text!("its value is one of a Vector, a Matrix and a Parameter"))),
        };
        if shape.get_or_insert_with(|| dims.clone()) != &dims {
            return Err(at(text!("a value of another shape than the first")));
        }
        xs.push(x);
        ys.push(value);
    }
    Ok((xs, ys, shape.unwrap_or_default(), spaces))
}

/// The samples kept as one `Tensor` `[N, 1 + D]`: a row per sample, the abscissa first.
fn table(facade: &EntityFacade, conf: &MathConf, tensor: &str) -> Result<(Vec<f64>, Vec<Vec<f64>>), Text> {
    let plain = |e: LibError| text!("${problem}", problem = e);
    let ids = [tensor.to_string()];
    let header = rows(
        facade,
        1,
        "moqui.math.Tensor",
        "tensorId",
        &ids,
        &["shape", "dataTypeEnumId"],
    )
    .map_err(plain)?
    .pop();
    let declared = header.as_ref().and_then(|h| text_of(h, "shape")).unwrap_or_default();
    let shape: Vec<usize> = declared
        .trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .filter_map(|d| d.trim().parse().ok())
        .collect();
    let [n, width] = shape[..] else {
        return Err(text!(
            "the Tensor ${id} of shape ${shape} is not a table of samples",
            id = tensor,
            shape = declared
        ));
    };
    if n == 0 || width < 2 {
        return Err(text!(
            "the Tensor ${id} of shape ${shape} is not a table of samples",
            id = tensor,
            shape = declared
        ));
    }
    let files = rows(
        facade,
        1,
        "moqui.math.TensorContent",
        "tensorId",
        &ids,
        &[
            "tensorContentId",
            "tensorId",
            "contentLocation",
            "manifestLocation",
            "contentTypeEnumId",
            "arrayChecksum",
            "arrayName",
        ],
    )
    .map_err(plain)?;
    let data = if files.is_empty() {
        let elements = components(
            facade,
            1,
            ("moqui.math.TensorElement", "tensorId"),
            &["linearIndex"],
            &ids,
        )
        .map_err(plain)?;
        let elements = elements.into_values().next().unwrap_or_default();
        if elements.len() == n * width && !in_place(&elements, &[n * width]) {
            return Err(text!(
                "the Tensor ${id} has an element outside its shape ${shape}",
                id = tensor,
                shape = declared
            ));
        }
        elements.into_iter().map(|e| e.1).collect()
    } else {
        // read as the file of a model's tensor: under data-root, with its checksum and its element type
        let attrs = |row: &Row| -> BTreeMap<String, String> {
            row.iter()
                .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
                .collect()
        };
        let mut record = header.as_ref().map(&attrs).unwrap_or_default();
        record.extend([
            ("tensorId".to_string(), tensor.to_string()),
            ("symbol".to_string(), "samples".to_string()),
        ]);
        let link = [
            ("mathModelDataId", "samples"),
            ("mathModelId", "samples"),
            ("tensorId", tensor),
        ];
        let link = link.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let mut records = vec![
            ("moqui.math.Tensor".to_string(), record),
            ("moqui.math.MathModelData".to_string(), link),
        ];
        records.extend(files.iter().map(|f| ("moqui.math.TensorContent".to_string(), attrs(f))));
        let ir = MathIr::from_records(records);
        let loaded = crate::contents::load(
            &ir,
            "samples",
            &Inputs::default(),
            &conf.data_root,
            conf.max_tensor_bytes,
        );
        let loaded = loaded.map_err(|e: MathError| e.text)?;
        let loaded = loaded.tensors.into_iter().next().map(|(_, t)| t);
        if loaded.as_ref().is_some_and(|t| t.imaginary.is_some()) {
            return Err(text!(
                "${record} is complex, and the samples of a function are real numbers",
                record = tensor
            ));
        }
        loaded.map(|t| t.data).unwrap_or_default()
    };
    if data.len() != n * width {
        return Err(text!(
            "the Tensor ${id} has ${count} elements, not those of its shape ${shape}",
            id = tensor,
            count = data.len(),
            shape = declared
        ));
    }
    Ok(data.chunks(width).map(|row| (row[0], row[1..].to_vec())).unzip())
}

/// How the function is read between its samples: the parameter, else the function's own, else the conf's.
fn interpolation(parameters: &Parameters, curve: &Curve, conf: &MathConf) -> Result<Interpolation, LibError> {
    let given = parameters
        .get("interpolationEnumId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let id = given
        .or(text_of(&curve.header, "interpolationEnumId"))
        .unwrap_or(&conf.default_interpolation);
    Interpolation::of(id).ok_or_else(|| {
        fail(text!(
            "interpolation ${interpolation} is not computed here: give interpolationEnumId as AfiPiecewise, AfiInterpCubicSplinesPath or AfiCatmullRomSpline",
            interpolation = id
        ))
    })
}

/// A whole number of the call, at least `least`.
fn count(parameters: &Parameters, name: &str, least: usize) -> Result<Option<usize>, LibError> {
    match parameters.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match to_f64(v, name).transpose().map_err(fail)? {
            Some(x) if x.fract() == 0.0 && x >= least as f64 && x < 1e9 => Ok(Some(x as usize)),
            _ => Err(fail(text!(
                "${name} must be a whole number, ${least} at least",
                name,
                least
            ))),
        },
    }
}

fn number(parameters: &Parameters, name: &str) -> Result<Option<f64>, LibError> {
    match parameters.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => to_f64(v, name)
            .transpose()
            .map_err(fail)?
            .filter(|x| x.is_finite())
            .map(Some)
            .ok_or_else(|| fail(text!("${name} must be a number", name))),
    }
}

/// What a model takes of a sampled function: its abscissas, `[N]`, or its values, `[N, …]` (Language.md 8.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Abscissas,
    Values,
}

/// The samples of a function as an array of a run.
pub(crate) fn array(ec: &ExecutionContext, conf: &MathConf, id: &str, part: Part) -> Result<TensorData, LibError> {
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let curve = read(ec, &facade, conf, id)?;
    let count = curve.samples.x().len();
    let (shape, data) = match part {
        Part::Abscissas => (vec![count], curve.samples.x().to_vec()),
        Part::Values => (
            std::iter::once(count).chain(curve.shape.iter().copied()).collect(),
            curve.samples.y().concat(),
        ),
    };
    TensorData::new(shape, data).map_err(|problem| curve.refused(text!("${problem}", problem)))
}

/// The symbols of a stored model that its `MathModelData` fill with the samples of a function: the symbol, the
/// function and what of it.
pub(crate) fn links(view: &ModelView<'_>) -> Vec<(String, String, Part)> {
    view.model_data()
        .into_iter()
        .filter_map(|link| {
            let part = match link.get("purposeEnumId").map(String::as_str) {
                Some("MmdpSampleAbscissas") => Part::Abscissas,
                Some("MmdpSampleValues") => Part::Values,
                _ => return None,
            };
            let object = ["vectorId", "matrixId", "tensorId"].iter().find_map(|f| link.get(*f))?;
            Some((
                view.symbol_of_record(object)?.name.clone(),
                link.get("approximatedFunctionId")?.clone(),
                part,
            ))
        })
        .collect()
}

/// The function that a call names, with the conf.
fn open(ec: &ExecutionContext, parameters: &Parameters) -> Result<(EntityFacade, MathConf, Curve), LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let id = parameters
        .get("approximatedFunctionId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| LibError::new("approximatedFunctionId is required"))?;
    let conf = MathConf::load(ec).map_err(fail)?;
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let curve = read(ec, &facade, &conf, id)?;
    Ok((facade, conf, curve))
}

impl Curve {
    /// A value in its shape: a number, a list or the rows of a matrix.
    fn shaped(&self, value: &[f64]) -> Value {
        TensorData::new(self.shape.clone(), value.to_vec()).map_or(Value::Null, |t| tensor_value(&t))
    }

    fn refused(&self, problem: Text) -> LibError {
        fail(text!("ApproximatedFunction ${id}: ${problem}", id = &self.id, problem = @problem))
    }
}

pub fn evaluate(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let (_, conf, curve) = open(ec, parameters)?;
    let Some(Value::List(points)) = parameters.get("points") else {
        return Err(LibError::new("points is required"));
    };
    let points: Option<Vec<f64>> = points.iter().map(|p| to_f64(p, "points")).collect::<Option<Result<_, _>>>().transpose().map_err(fail)?;
    let points = points.ok_or_else(|| fail(text!("points must be numbers")))?;
    let order = count(parameters, "derivativeOrder", 0)?.unwrap_or(0);
    let how = interpolation(parameters, &curve, &conf)?;
    let values = curve
        .samples
        .evaluate(&points, order, how)
        .map_err(|e| curve.refused(e))?;
    let mut out = Parameters::new();
    out.insert(
        "values".into(),
        Value::List(values.iter().map(|v| curve.shaped(v)).collect()),
    );
    Ok(out)
}

pub fn integrate(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let (_, conf, curve) = open(ec, parameters)?;
    let x = curve.samples.x();
    let from = number(parameters, "from")?.unwrap_or(x[0]);
    let to = number(parameters, "to")?.unwrap_or(x[x.len() - 1]);
    let how = interpolation(parameters, &curve, &conf)?;
    let value = curve.samples.integrate(from, to, how).map_err(|e| curve.refused(e))?;
    let mut out = Parameters::new();
    out.insert("value".into(), curve.shaped(&value));
    out.insert("from".into(), Value::F64(from));
    out.insert("to".into(), Value::F64(to));
    Ok(out)
}

pub fn statistics(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let (_, _, curve) = open(ec, parameters)?;
    let all = curve.samples.statistics();
    let x = curve.samples.x();
    let each = |f: fn(&math_engines::sampled::Statistics) -> f64| curve.shaped(&all.iter().map(f).collect::<Vec<_>>());
    let mut out = Parameters::new();
    out.insert("count".into(), Value::I64(x.len() as i64));
    out.insert("from".into(), Value::F64(x[0]));
    out.insert("to".into(), Value::F64(x[x.len() - 1]));
    out.insert("minimum".into(), each(|s| s.minimum));
    out.insert("maximum".into(), each(|s| s.maximum));
    out.insert("mean".into(), each(|s| s.mean));
    out.insert("median".into(), each(|s| s.median));
    out.insert("variance".into(), each(|s| s.variance));
    out.insert("standardDeviation".into(), each(|s| s.standard_deviation));
    out.insert("rootMeanSquare".into(), each(|s| s.root_mean_square));
    out.insert("weightedMean".into(), each(|s| s.weighted_mean));
    Ok(out)
}

pub fn smooth(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let (persist, _) = writing(parameters)?;
    let (facade, conf, curve) = open(ec, parameters)?;
    let window = count(parameters, "window", 2)?.unwrap_or(conf.smoothing_window);
    let degree = count(parameters, "degree", 0)?.unwrap_or(conf.smoothing_degree);
    let made = curve
        .samples
        .local(0, Local { window, degree })
        .map_err(|e| curve.refused(e))?;
    made_from(ec, &facade, &conf, &curve, &made, (0, window, degree), persist)
}

pub fn derive(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let (persist, _) = writing(parameters)?;
    let (facade, conf, curve) = open(ec, parameters)?;
    let order = count(parameters, "derivativeOrder", 1)?.unwrap_or(conf.derivation_order);
    let local = Local::derivative(
        order,
        count(parameters, "window", 2)?,
        count(parameters, "degree", 0)?,
        conf.derivation_extra_samples,
        curve.samples.x().len(),
    );
    let made = curve.samples.local(order, local).map_err(|e| curve.refused(e))?;
    made_from(
        ec,
        &facade,
        &conf,
        &curve,
        &made,
        (order, local.window, local.degree),
        persist,
    )
}

/// The answer with the samples of the function computed from `curve`, which `persist` writes as a function linked to
/// the original one, its order absolute; `how` is the order, the window and the degree.
fn made_from(
    ec: &ExecutionContext,
    facade: &EntityFacade,
    conf: &MathConf,
    curve: &Curve,
    made: &Sampled,
    how: (usize, usize, usize),
    persist: bool,
) -> Result<Parameters, LibError> {
    let absolute = whole(&curve.header, "derivativeOrder").unwrap_or(0) + how.0 as i64;
    let mut out = Parameters::new();
    let samples = made.x().iter().zip(made.y()).map(|(x, y)| {
        Value::Map(ValueMap::from_iter([
            ("at".into(), Value::F64(*x)),
            ("value".into(), curve.shaped(y)),
        ]))
    });
    out.insert("samples".into(), Value::List(samples.collect()));
    out.insert("derivativeOrder".into(), Value::I64(absolute));
    if persist {
        let _authz = ec.disable_authz();
        let limit = Duration::from_secs(conf.transformation_write_seconds);
        let id = facade
            .default_transactions()?
            .run(TransactionAttribute::UseOrBegin, Some(limit), || {
                write(facade, curve, made, how, absolute)
            })?;
        out.insert("derivedFunctionId".into(), Value::string(id));
    }
    Ok(out)
}

type Create<'a> = &'a dyn Fn(&str, Vec<(&str, Value)>, Option<&str>) -> Result<String, LibError>;

/// The operations of the calculus on samples that make a function.
const MAKERS: [&str; 2] = ["TtSampledDerivative", "TtSampledSmooth"];

/// Writes the `Transformation` that makes a function from `curve`, the one its `modeledTransformationId` names. Its
/// values are the `Transformation` that made `curve`, when it was made so, else the array `y` of the original's samples:
/// with `x` and `y` given, it computes the function again.
fn made_by(
    facade: &EntityFacade,
    create: Create<'_>,
    curve: &Curve,
    (order, window, degree): (usize, usize, usize),
) -> Result<String, LibError> {
    let whole_number = |n: usize| Value::I64(n as i64);
    let before = match text_of(&curve.header, "modeledTransformationId") {
        Some(t) => {
            let one = [t.to_string()];
            let kind = rows(
                facade,
                1,
                "moqui.math.Transformation",
                "transformationId",
                &one,
                &["transformationTypeEnumId"],
            )?;
            let sampled = kind
                .first()
                .and_then(|k| text_of(k, "transformationTypeEnumId"))
                .is_some_and(|k| MAKERS.contains(&k));
            let fields = ["operandTypeEnumId", "operandVectorId"];
            let operands = match sampled {
                true => rows(
                    facade,
                    1,
                    "moqui.math.TransformationOperand",
                    "transformationId",
                    &one,
                    &fields,
                )?,
                false => Vec::new(),
            };
            operands
                .iter()
                .find(|o| text_of(o, "operandTypeEnumId") == Some("TotSingle"))
                .and_then(|o| text_of(o, "operandVectorId"))
                .map(|x| (t.to_string(), x.to_string()))
        }
        None => None,
    };
    let (x, values) = match before {
        Some((t, x)) => (x, ("operandTransformationId", t)),
        None => {
            let count = curve.samples.x().len();
            let dimension = |symbol: &str| vec![("dimension", whole_number(count)), ("symbol", Value::string(symbol))];
            let x = create("moqui.math.Vector", dimension("x"), Some("vectorId"))?;
            let values = match curve.shape[..] {
                [] => (
                    "operandVectorId",
                    create("moqui.math.Vector", dimension("y"), Some("vectorId"))?,
                ),
                [width] => {
                    let space = curve.header.get("vectorSpaceEnumId").cloned().unwrap_or(Value::Null);
                    let record = vec![
                        ("rows", whole_number(count)),
                        ("cols", whole_number(width)),
                        ("symbol", Value::string("y")),
                        ("domainSpaceEnumId", space.clone()),
                        ("codomainSpaceEnumId", space),
                    ];
                    (
                        "operandMatrixId",
                        create("moqui.math.Matrix", record, Some("matrixId"))?,
                    )
                }
                _ => {
                    let shape: Vec<usize> = std::iter::once(count).chain(curve.shape.iter().copied()).collect();
                    let sizes = shape.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
                    let record = vec![
                        ("rank", whole_number(shape.len())),
                        ("shape", Value::string(format!("[{sizes}]"))),
                        ("size", whole_number(shape.iter().product())),
                        ("symbol", Value::string("y")),
                        ("dataTypeEnumId", Value::string("DtFloat64")),
                    ];
                    (
                        "operandTensorId",
                        create("moqui.math.Tensor", record, Some("tensorId"))?,
                    )
                }
            };
            (x, values)
        }
    };
    let (kind, settings) = if order == 0 {
        (
            "TtSampledSmooth",
            vec![("SampledSmoothWindow", window), ("SampledSmoothDegree", degree)],
        )
    } else {
        (
            "TtSampledDerivative",
            vec![
                ("SampledDerivativeOrder", order),
                ("SampledDerivativeWindow", window),
                ("SampledDerivativeDegree", degree),
            ],
        )
    };
    let made = create(
        "moqui.math.Transformation",
        vec![("transformationTypeEnumId", Value::string(kind))],
        Some("transformationId"),
    )?;
    let mut operands = vec![("TotSingle", "operandVectorId", x), ("TotRight", values.0, values.1)];
    for (def, value) in settings {
        let record = vec![
            ("parameterDefId", Value::string(def)),
            ("numericValue", whole_number(value)),
        ];
        operands.push((
            "TotParameter",
            "operandParameterId",
            create("moqui.math.Parameter", record, Some("parameterId"))?,
        ));
    }
    for (i, (role, field, id)) in operands.into_iter().enumerate() {
        let mut row = facade.make_value("moqui.math.TransformationOperand")?;
        row.set("transformationId", Value::string(&made));
        row.set("operandIndex", whole_number(i));
        row.set("operandTypeEnumId", Value::string(role));
        row.set(field, Value::string(id));
        row.create(facade)?;
    }
    Ok(made)
}

fn write(
    facade: &EntityFacade,
    curve: &Curve,
    made: &Sampled,
    (order, window, degree): (usize, usize, usize),
    absolute: i64,
) -> Result<String, LibError> {
    let create = |entity: &str, fields: Vec<(&str, Value)>, key: Option<&str>| -> Result<String, LibError> {
        let mut row = facade.make_value(entity)?;
        for (f, v) in fields {
            row.set(f, v);
        }
        match key {
            Some("approximatedFunctionSampleId") => row.set_sequenced_id_secondary(facade)?,
            _ => row.set_sequenced_id_primary(facade)?,
        }
        row.create(facade)?;
        Ok(key
            .and_then(|k| row.get(k))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string())
    };
    let whole_number = |n: usize| Value::I64(n as i64);
    let of = |field: &str| curve.header.get(field).cloned().unwrap_or(Value::Null);
    let parent = text_of(&curve.header, "parentFunctionId").unwrap_or(&curve.id);
    let kind = if order == 0 {
        "AftSmoothed"
    } else {
        "AftNumericalDerivative"
    };
    // beside the abscissa a list of one and a number are stored alike: the codomain tells them apart
    let codomain = match curve.shape[..] {
        [1] => Value::string(VECTOR_VALUED),
        [] => Value::string(NUMBER_VALUED),
        _ => of("codomainTypeEnumId"),
    };
    // stored, so in English (Language.md 6.1)
    let made_with = format!("From {}: polynomial of degree {degree} on {window} samples", curve.id);
    let made_by = made_by(facade, &create, curve, (order, window, degree))?;
    let id = create(
        FUNCTION,
        vec![
            ("interpolationEnumId", of("interpolationEnumId")),
            ("purposeEnumId", Value::string("AfpNumericalFunction")),
            ("vectorSpaceEnumId", of("vectorSpaceEnumId")),
            ("codomainTypeEnumId", codomain),
            ("parametrizationDegree", Value::I64(1)),
            ("dataStorageEnumId", Value::string("AfdsPointTable")),
            ("parentFunctionId", Value::string(parent)),
            ("modeledTransformationId", Value::string(made_by)),
            ("approximatedFunctionTypeEnumId", Value::string(kind)),
            ("derivativeOrder", Value::I64(absolute)),
            ("name", of("name")),
            ("description", Value::string(made_with)),
        ],
        Some("approximatedFunctionId"),
    )?;
    let vector = |values: &[f64]| -> Result<String, LibError> {
        let of = kind_of("moqui.math.Vector");
        let vector = create(
            of.entity,
            vec![("dimension", whole_number(values.len()))],
            Some("vectorId"),
        )?;
        let value = TensorData {
            shape: vec![values.len()],
            data: values.to_vec(),
            imaginary: None,
        };
        for i in 0..values.len() {
            create("moqui.math.VectorComponent", component(of, &vector, &value, i), None)?;
        }
        Ok(vector)
    };
    for (i, (x, y)) in made.x().iter().zip(made.y()).enumerate() {
        let mut fields = vec![
            ("approximatedFunctionId", Value::string(&id)),
            ("sampleTypeEnumId", Value::string("AfstCalculatedPoint")),
            ("sampleCode", Value::string(format!("S{:06}", i + 1))),
            ("sequenceNum", whole_number(i + 1)),
        ];
        if let [rows, cols] = curve.shape[..] {
            let of = kind_of("moqui.math.Matrix");
            let (domain, codomain) = curve.spaces.clone().unwrap_or((Value::Null, Value::Null));
            let record = vec![
                ("rows", whole_number(rows)),
                ("cols", whole_number(cols)),
                ("domainSpaceEnumId", domain),
                ("codomainSpaceEnumId", codomain),
            ];
            let matrix = create(of.entity, record, Some("matrixId"))?;
            let value = TensorData {
                shape: curve.shape.clone(),
                data: y.to_vec(),
                imaginary: None,
            };
            for k in 0..value.numel() {
                create("moqui.math.MatrixComponent", component(of, &matrix, &value, k), None)?;
            }
            fields.push(("sampleVectorId", Value::string(vector(&[*x])?)));
            fields.push(("sampleMatrixId", Value::string(matrix)));
        } else {
            let values: Vec<f64> = std::iter::once(*x).chain(y.iter().copied()).collect();
            fields.push(("sampleVectorId", Value::string(vector(&values)?)));
        }
        create(SAMPLE, fields, Some("approximatedFunctionSampleId"))?;
    }
    Ok(id)
}
