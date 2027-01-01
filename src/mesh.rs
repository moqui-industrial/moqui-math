//! `get#MeshMatrix` (Language.md 8.16, docs/Meshes.md): the boundary or coboundary matrix of a mesh from its
//! `MeshKCell` and `MeshKCellIncidence` records. The topology alone: no boundary condition is asked for here, since a
//! matrix of the mesh holds before any physical problem is posed on it.

use crate::conf::MathConf;
use crate::l10n::fail;
use crate::results::{Declared, component, kind_of};
use crate::sampled::{Row, record_count, rows, text_of};
use crate::services::{require_permission, stored_f64, tensor_value, to_f64, writing};
use math_engines::cells::{Cell, CellMatrix, Incidence, Operator, incidence_matrix};
use math_engines::tensor::TensorData;
use math_text::{Text, text};
use moqui_core::context::ExecutionContext;
use moqui_core::entity::EntityFacade;
use moqui_core::native::{Parameters, ServiceInfo};
use moqui_core::transaction::TransactionAttribute;
use moqui_lib::error::Error as LibError;
use moqui_lib::object::Value;
use std::collections::HashSet;
use std::time::Duration;

/// The service's location (MathServices.xml).
pub(crate) const MATRIX: &str = moqui_core::service_location!(matrix);

/// The incidences are read by their higher cells, so many at a time.
const BATCH: usize = 500;

/// The bytes one element (row, column, value) takes, and the least a cell or an incidence read takes: the counts are
/// checked with it against `max-tensor-bytes` before the records are read, so nothing proportional to the mesh is
/// built over the limit.
const ELEMENT_BYTES: usize = 24;

fn refused(id: &str, problem: Text) -> LibError {
    fail(text!("Mesh ${id}: ${problem}", id, problem = @problem))
}

fn string<'a>(parameters: &'a Parameters, name: &str) -> Option<&'a str> {
    parameters.get(name).and_then(Value::as_str).filter(|s| !s.is_empty())
}

pub fn matrix(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let (persist, _) = writing(parameters)?;
    require_permission("MATH_MODEL_RUN")?;
    let id = string(parameters, "meshId").ok_or_else(|| LibError::new("meshId is required"))?;
    let k = parameters
        .get("higherDimension")
        .and_then(|v| to_f64(v, "higherDimension"))
        .transpose()
        .map_err(|t| refused(id, t))?
        .filter(|k| k.fract() == 0.0)
        .ok_or_else(|| refused(id, text!("higherDimension is required, a whole number")))? as i64;
    let operator = match string(parameters, "matrix").unwrap_or("boundary") {
        "boundary" => Operator::Boundary,
        "coboundary" => Operator::Coboundary,
        other => {
            return Err(fail(text!(
                "matrix is ${value}: it must be one of boundary, coboundary",
                value = other
            )));
        }
    };
    let dense = match string(parameters, "format").unwrap_or("dense") {
        "dense" => true,
        "elements" => false,
        other => {
            return Err(fail(text!(
                "format is ${value}: it must be one of dense, elements",
                value = other
            )));
        }
    };
    if persist && !dense {
        return Err(refused(
            id,
            text!("persist=true writes the dense Matrix: ask for format dense"),
        ));
    }
    let conf = MathConf::load(ec).map_err(fail)?;
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let authz = ec.disable_authz();
    let one = [id.to_string()];
    if rows(&facade, 1, "moqui.math.Mesh", "meshId", &one, &["meshId"])?.is_empty() {
        return Err(fail(text!("meshId ${id} not found", id)));
    }
    let cell_count = record_count(&facade, 1, "moqui.math.MeshKCell", "meshId", &one)?;
    if cell_count.saturating_mul(ELEMENT_BYTES) > conf.max_tensor_bytes {
        return Err(refused(
            id,
            text!(
                "its ${count} cells take at least ${bytes} bytes, over the ${limit} of max-tensor-bytes",
                count = cell_count,
                bytes = cell_count.saturating_mul(ELEMENT_BYTES),
                limit = conf.max_tensor_bytes
            ),
        ));
    }
    let all = rows(
        &facade,
        1,
        "moqui.math.MeshKCell",
        "meshId",
        &one,
        &["meshKCellId", "dimension"],
    )?;
    let of_mesh: HashSet<&str> = all.iter().filter_map(|c| text_of(c, "meshKCellId")).collect();
    // a group keeps its members, and the incidences between two of them
    let kept: Option<HashSet<String>> = match string(parameters, "meshGroupId") {
        Some(group) => {
            let g = [group.to_string()];
            let header = rows(
                &facade,
                1,
                "moqui.math.MeshGroup",
                "meshGroupId",
                &g,
                &["meshGroupId", "meshId"],
            )?;
            match header.first().and_then(|h| text_of(h, "meshId")) {
                None => return Err(fail(text!("meshGroupId ${group} not found", group))),
                Some(m) if m != id => {
                    return Err(refused(
                        id,
                        text!("the group ${group} is of the mesh ${other}", group, other = m),
                    ));
                }
                Some(_) => {}
            }
            let members = rows(
                &facade,
                1,
                "moqui.math.MeshGroupMember",
                "meshGroupId",
                &g,
                &["meshKCellId"],
            )?;
            Some(
                members
                    .iter()
                    .filter_map(|m| text_of(m, "meshKCellId"))
                    .map(str::to_string)
                    .collect(),
            )
        }
        None => None,
    };
    let within = |c: &str| kept.as_ref().is_none_or(|k| k.contains(c));
    let cells: Vec<Cell> = all
        .iter()
        .filter_map(|c| {
            let cell_id = text_of(c, "meshKCellId")?;
            let dimension = c.get("dimension").and_then(stored_f64)? as i64;
            within(cell_id).then(|| Cell {
                id: cell_id.to_string(),
                dimension,
            })
        })
        .collect();
    let higher: Vec<String> = cells
        .iter()
        .filter(|c| c.dimension == k)
        .map(|c| c.id.clone())
        .collect();
    // each incidence gives at most one element: counted before any is read
    let incidence_count = record_count(&facade, BATCH, "moqui.math.MeshKCellIncidence", "higherCellId", &higher)?;
    let element_bytes = incidence_count.saturating_mul(ELEMENT_BYTES);
    if element_bytes > conf.max_tensor_bytes {
        return Err(refused(
            id,
            text!(
                "its ${count} elements take ${bytes} bytes, over the ${limit} of max-tensor-bytes",
                count = incidence_count,
                bytes = element_bytes,
                limit = conf.max_tensor_bytes
            ),
        ));
    }
    let found: Vec<Row> = rows(
        &facade,
        BATCH,
        "moqui.math.MeshKCellIncidence",
        "higherCellId",
        &higher,
        &["higherCellId", "lowerCellId", "orientation"],
    )?;
    let incidences: Vec<Incidence> = found
        .iter()
        .filter_map(|r| {
            let lower = text_of(r, "lowerCellId")?;
            // a lower cell of the mesh outside the group is left out; one of no mesh, or of another, is refused below
            (!of_mesh.contains(lower) || within(lower)).then(|| Incidence {
                higher: text_of(r, "higherCellId").unwrap_or_default().to_string(),
                lower: lower.to_string(),
                orientation: text_of(r, "orientation").map(str::to_string),
            })
        })
        .collect();
    drop(authz);
    drop(found);
    let m = incidence_matrix(&cells, &incidences, k, operator).map_err(|t| refused(id, t))?;
    let mut out = Parameters::new();
    out.insert(
        "rowCells".into(),
        Value::List(m.rows.iter().map(Value::string).collect()),
    );
    out.insert(
        "columnCells".into(),
        Value::List(m.columns.iter().map(Value::string).collect()),
    );
    out.insert("elementCount".into(), Value::I64(m.elements.len() as i64));
    if dense {
        // never the dense matrix before its size is known to fit
        if m.dense_bytes() > conf.max_tensor_bytes {
            return Err(refused(
                id,
                text!(
                    "the dense matrix takes ${bytes} bytes, over the ${limit} of max-tensor-bytes: ask for format elements",
                    bytes = m.dense_bytes(),
                    limit = conf.max_tensor_bytes
                ),
            ));
        }
        let value = m.dense();
        out.insert("values".into(), tensor_value(&value));
        if persist {
            if value.data.is_empty() {
                return Err(refused(
                    id,
                    text!("the matrix has no elements, and a Matrix has at least one"),
                ));
            }
            let _authz = ec.disable_authz();
            let limit = Duration::from_secs(conf.transformation_write_seconds);
            let symbol = match operator {
                Operator::Boundary => format!("∂_{k}"),
                Operator::Coboundary => format!("δ_{}", k - 1),
            };
            // where it comes from, as the answer says it: a later change of the mesh is a later Matrix (R025)
            let described = format!(
                "{symbol} of the mesh {id}{group}; rows {rows}; columns {columns}",
                group = string(parameters, "meshGroupId").map(|g| format!(", group {g}")).unwrap_or_default(),
                rows = m.rows.join(", "),
                columns = m.columns.join(", ")
            );
            let matrix_id =
                facade
                    .default_transactions()?
                    .run(TransactionAttribute::UseOrBegin, Some(limit), || {
                        write(&facade, &symbol, &described, &value)
                    })?;
            out.insert("matrixId".into(), Value::string(matrix_id));
        }
    } else {
        out.insert("elements".into(), elements(&m));
    }
    Ok(out)
}

/// The elements as `[row, column, value]`, from 0, in the order of the rows, then of the columns.
fn elements(m: &CellMatrix) -> Value {
    let one =
        |&(i, j, v): &(usize, usize, f64)| Value::List(vec![Value::I64(i as i64), Value::I64(j as i64), Value::F64(v)]);
    Value::List(m.elements.iter().map(one).collect())
}

/// Writes the matrix as a new `Matrix` with all its components: the mesh has no field that names it.
fn write(facade: &EntityFacade, symbol: &str, description: &str, value: &TensorData) -> Result<String, LibError> {
    let kind = kind_of("moqui.math.Matrix");
    let Some((components, _)) = kind.components else {
        return Ok(String::new());
    };
    let mut row = facade.make_value(kind.entity)?;
    for (f, v) in Declared::default().record("", symbol, value) {
        row.set(f, v);
    }
    row.set("description", Value::string(description));
    row.set_sequenced_id_primary(facade)?;
    let id = row.get(kind.id).and_then(Value::as_str).unwrap_or_default().to_string();
    row.create(facade)?;
    for i in 0..value.numel() {
        let mut c = facade.make_value(components)?;
        for (f, v) in component(kind, &id, value, i) {
            c.set(f, v);
        }
        c.set_sequenced_id_primary(facade)?;
        c.create(facade)?;
    }
    Ok(id)
}
