//! The services on graphs (docs/Graphs.md): a `Graph` read from its vertices and edges, its structure, its visits, its
//! shortest paths, its forests and its matrices.

use crate::conf::MathConf;
use crate::l10n::fail;
use crate::results::{Declared, component, kind_of};
use crate::sampled::{Row, rows, text_of, whole};
use crate::services::{require_permission, stored_f64, tensor_value, to_f64, writing};
use math_engines::graph::{Edge, MatrixKind, Network, Reached, Search};
use math_engines::tensor::TensorData;
use math_text::{Text, text};
use moqui_core::context::ExecutionContext;
use moqui_core::entity::{Condition, EntityFacade};
use moqui_core::native::{Parameters, ServiceInfo};
use moqui_core::transaction::TransactionAttribute;
use moqui_lib::error::Error as LibError;
use moqui_lib::object::{Value, ValueMap, compare_obj};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

/// The services' locations (MathServices.xml).
pub(crate) const STRUCTURE: &str = moqui_core::service_location!(structure);
pub(crate) const VISIT: &str = moqui_core::service_location!(visit);
pub(crate) const PATH: &str = moqui_core::service_location!(path);
pub(crate) const DISTANCES: &str = moqui_core::service_location!(distances);
pub(crate) const FOREST: &str = moqui_core::service_location!(forest);
pub(crate) const MATRIX: &str = moqui_core::service_location!(matrix);
pub(crate) const INVALIDATE: &str = moqui_core::service_location!(invalidate);

const GRAPH: &str = "moqui.math.Graph";
const WITHDRAWN: &str = "MesWithdrawn";
/// What each edge counts.
const WEIGHTS: [&str; 3] = ["weight", "length", "edges"];

/// A graph as its records have it.
struct Stored {
    id: String,
    header: Row,
    network: Network,
    /// The field that gives the weights.
    weight_by: &'static str,
    /// The `positionVectorId` of each vertex.
    positions: Vec<Option<String>>,
}

impl Stored {
    fn refused(&self, problem: Text) -> LibError {
        refused(&self.id, problem)
    }

    /// The place of the vertex that the parameter names.
    fn vertex(&self, parameters: &Parameters, name: &str) -> Result<usize, LibError> {
        let id = string(parameters, name).ok_or_else(|| LibError::new(format!("{name} is required")))?;
        let found = self.network.vertices().iter().position(|v| v == id);
        found.ok_or_else(|| self.refused(text!("it has no vertex ${id}", id)))
    }

    fn vertex_id(&self, v: usize) -> Value {
        Value::string(&self.network.vertices()[v])
    }

    fn edge_id(&self, e: usize) -> Value {
        Value::string(&self.network.edges()[e].id)
    }

    /// A vertex reached, with the edge and the vertex before it.
    fn reached(&self, r: &Reached, distance: bool) -> Value {
        let mut out = vec![
            ("graphVertexId", self.vertex_id(r.vertex)),
            ("depth", number_of(r.depth)),
        ];
        if distance {
            out.push(("distance", Value::F64(r.distance)));
        }
        if let Some((edge, before)) = r.by {
            out.push(("graphEdgeId", self.edge_id(edge)));
            out.push(("previousVertexId", self.vertex_id(before)));
        }
        map(out)
    }

    /// The edges of a path, each from the vertex where the one before ends.
    fn steps(&self, from: usize, path: &[usize]) -> Value {
        let mut at = from;
        let step = |e: &usize| {
            let edge = &self.network.edges()[*e];
            let to = if edge.from == at { edge.to } else { edge.from };
            let from = std::mem::replace(&mut at, to);
            map(vec![
                ("graphEdgeId", self.edge_id(*e)),
                ("fromVertexId", self.vertex_id(from)),
                ("toVertexId", self.vertex_id(to)),
                ("weight", Value::F64(edge.weight)),
            ])
        };
        Value::List(path.iter().map(step).collect())
    }
}

fn refused(id: &str, problem: Text) -> LibError {
    fail(text!("Graph ${id}: ${problem}", id, problem = @problem))
}

fn map(fields: Vec<(&str, Value)>) -> Value {
    Value::Map(ValueMap::from_iter(fields.into_iter().map(|(k, v)| (k.into(), v))))
}

fn number_of(n: usize) -> Value {
    Value::I64(n as i64)
}

fn string<'a>(parameters: &'a Parameters, name: &str) -> Option<&'a str> {
    parameters.get(name).and_then(Value::as_str).filter(|s| !s.is_empty())
}

/// The value of a parameter that is one of a few words, the first without it.
fn word<T: Copy>(parameters: &Parameters, name: &str, words: &[(&str, T)]) -> Result<T, LibError> {
    let Some(given) = string(parameters, name) else {
        return Ok(words[0].1);
    };
    let found = words.iter().find(|(w, _)| *w == given);
    found.map(|(_, v)| *v).ok_or_else(|| {
        let values = words.iter().map(|(w, _)| *w).collect::<Vec<_>>().join(", ");
        fail(text!(
            "${name} is ${value}: it must be one of ${values}",
            name,
            value = given,
            values
        ))
    })
}

/// Whether the type of the graph gives its edges a direction; `None` when it does not say.
fn directed_by_type(facade: &EntityFacade, header: &Row) -> Result<Option<bool>, LibError> {
    let mut kind = text_of(header, "graphTypeEnumId").map(str::to_string);
    // a type is below one of the general ones, at most a few levels up
    for _ in 0..8 {
        match kind.as_deref() {
            Some("GtDirected") => return Ok(Some(true)),
            Some("GtUndirected") => return Ok(Some(false)),
            None => return Ok(None),
            Some(k) => {
                let one = [k.to_string()];
                let found = rows(facade, 1, "moqui.basic.Enumeration", "enumId", &one, &["parentEnumId"])?;
                kind = found
                    .first()
                    .and_then(|r| text_of(r, "parentEnumId"))
                    .map(str::to_string);
            }
        }
    }
    Ok(None)
}

/// Whether the edge has a direction, from all that says it, which must agree.
fn direction(edge: &Row, by_type: Option<bool>) -> Result<bool, Text> {
    let id = text_of(edge, "graphEdgeId").unwrap_or_default();
    let flag = match text_of(edge, "isDirected") {
        Some("Y") => Some(true),
        Some("N") => Some(false),
        _ => None,
    };
    let kind = match text_of(edge, "edgeTypeEnumId") {
        Some("GetDirected") => Some(true),
        Some("GetUndirected") => Some(false),
        _ => None,
    };
    let said: Vec<bool> = [flag, kind, by_type].into_iter().flatten().collect();
    match said[..] {
        [] => Err(text!("nothing says whether the edge ${id} has a direction", id)),
        [first, ..] if said.iter().any(|d| *d != first) => Err(text!(
            "isDirected and the type of the edge ${id}, and the type of the graph, do not agree on its direction",
            id
        )),
        [first, ..] => Ok(first),
    }
}

/// Whether a record holds at a time and is not withdrawn.
fn holds(row: &Row, at: &Value) -> bool {
    let order = |field: &str| row.get(field).and_then(|v| compare_obj(v, at).ok());
    text_of(row, "statusId") != Some(WITHDRAWN)
        && order("fromDate").is_none_or(|o| o != Ordering::Greater)
        && order("thruDate").is_none_or(|o| o == Ordering::Greater)
}

/// The graph that a call names, with the conf.
fn open(ec: &ExecutionContext, parameters: &Parameters) -> Result<(EntityFacade, MathConf, Stored), LibError> {
    require_permission("MATH_MODEL_RUN")?;
    let id = string(parameters, "graphId").ok_or_else(|| LibError::new("graphId is required"))?;
    let conf = MathConf::load(ec).map_err(fail)?;
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let _authz = ec.disable_authz();
    let one = [id.to_string()];
    let fields = [
        "graphTypeEnumId",
        "isWeighted",
        "name",
        "adjacencyMatrixId",
        "incidenceMatrixId",
        "degreeMatrixId",
        "laplacianMatrixId",
    ];
    let header = rows(&facade, 1, GRAPH, "graphId", &one, &fields)?
        .pop()
        .ok_or_else(|| fail(text!("graphId ${id} not found", id)))?;
    if text_of(&header, "graphTypeEnumId") == Some("GtHypergraph") {
        return Err(refused(
            id,
            text!("it is a hypergraph: only edges of two ends are computed here"),
        ));
    }
    let at = match parameters.get("validDate") {
        Some(v) if !matches!(v, Value::Null) => v.clone(),
        _ => Value::Timestamp(jiff::Timestamp::now()),
    };
    let common = ["statusId", "fromDate", "thruDate"];
    let of = |entity: &str, own: &[&str]| -> Result<Vec<Row>, LibError> {
        let fields: Vec<&str> = own.iter().chain(&common).copied().collect();
        let mut found = rows(&facade, 1, entity, "graphId", &one, &fields)?;
        found.retain(|r| holds(r, &at));
        // a graph has no order of its own: that of the ids, so that the same graph gives the same answer
        found.sort_by(|a, b| text_of(a, own[0]).cmp(&text_of(b, own[0])));
        Ok(found)
    };
    let vertices = of("moqui.math.GraphVertex", &["graphVertexId", "positionVectorId"])?;
    let edges = of(
        "moqui.math.GraphEdge",
        &[
            "graphEdgeId",
            "fromVertexId",
            "toVertexId",
            "isDirected",
            "edgeTypeEnumId",
            "weight",
            "length",
        ],
    )?;
    let weight_by = match string(parameters, "weightBy") {
        Some(_) => word(parameters, "weightBy", &WEIGHTS.map(|w| (w, w)))?,
        None if text_of(&header, "isWeighted") == Some("Y") => "weight",
        // a weight that is there and not used would be a wrong answer in silence
        None if edges.iter().any(|e| e.contains_key("weight")) => {
            return Err(refused(
                id,
                text!("its edges have weights and isWeighted is not Y: say weightBy, weight or edges"),
            ));
        }
        None => "edges",
    };
    let by_type = directed_by_type(&facade, &header)?;
    let place: HashMap<&str, usize> = vertices
        .iter()
        .enumerate()
        .filter_map(|(i, v)| Some((text_of(v, "graphVertexId")?, i)))
        .collect();
    let mut kept = Vec::with_capacity(edges.len());
    for e in &edges {
        // an edge of a vertex left out is left out with it
        let end = |field: &str| text_of(e, field).and_then(|v| place.get(v).copied());
        let (Some(from), Some(to)) = (end("fromVertexId"), end("toVertexId")) else {
            continue;
        };
        let edge_id = text_of(e, "graphEdgeId").unwrap_or_default().to_string();
        let weight = match weight_by {
            "edges" => 1.0,
            field => e
                .get(field)
                .and_then(|v| to_f64(v, field))
                .transpose()
                .map_err(|t| refused(id, t))?
                .ok_or_else(|| refused(id, text!("the edge ${id} has no ${field}", id = &edge_id, field)))?,
        };
        let directed = direction(e, by_type).map_err(|t| refused(id, t))?;
        kept.push(Edge {
            id: edge_id,
            from,
            to,
            directed,
            weight,
        });
    }
    let ids = vertices
        .iter()
        .filter_map(|v| text_of(v, "graphVertexId"))
        .map(str::to_string)
        .collect();
    let positions = vertices
        .iter()
        .map(|v| text_of(v, "positionVectorId").map(str::to_string))
        .collect();
    let network = Network::new(ids, kept).map_err(|t| refused(id, t))?;
    drop(_authz);
    Ok((
        facade,
        conf,
        Stored {
            id: id.to_string(),
            header,
            network,
            weight_by,
            positions,
        },
    ))
}

pub fn structure(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    // what is asked here does not depend on the weights
    let mut counted = parameters.clone();
    counted.insert("weightBy".into(), Value::string("edges"));
    let (_, _, graph) = open(ec, &counted)?;
    let network = &graph.network;
    let (components, strong) = (network.components(), network.strong_components());
    let count = |labels: &[usize]| labels.iter().max().map_or(0, |m| m + 1);
    let vertices = network.degrees().into_iter().enumerate().map(|(v, d)| {
        map(vec![
            ("graphVertexId", graph.vertex_id(v)),
            ("degree", number_of(d.total)),
            ("inDegree", number_of(d.entering)),
            ("outDegree", number_of(d.leaving)),
            ("component", number_of(components[v])),
            ("strongComponent", number_of(strong[v])),
        ])
    });
    let mut out = Parameters::new();
    out.insert("vertices".into(), Value::List(vertices.collect()));
    out.insert("order".into(), number_of(components.len()));
    out.insert("size".into(), number_of(network.edges().len()));
    out.insert("componentCount".into(), number_of(count(&components)));
    out.insert("strongComponentCount".into(), number_of(count(&strong)));
    out.insert("isConnected".into(), Value::Bool(count(&components) == 1));
    if network.edges().iter().all(|e| e.directed) {
        match network.order().map_err(|t| graph.refused(t))? {
            Ok(order) => {
                let order = order.into_iter().map(|v| graph.vertex_id(v)).collect();
                out.insert("topologicalOrder".into(), Value::List(order))
            }
            Err(cycle) => {
                let edges = cycle.into_iter().map(|e| graph.edge_id(e)).collect();
                out.insert("cycleEdges".into(), Value::List(edges))
            }
        };
    }
    Ok(out)
}

pub fn visit(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let mut counted = parameters.clone();
    counted.insert("weightBy".into(), Value::string("edges"));
    let (_, _, graph) = open(ec, &counted)?;
    let from = graph.vertex(parameters, "fromVertexId")?;
    let depth_first = word(
        parameters,
        "visitOrder",
        &[("breadth_first", false), ("depth_first", true)],
    )?;
    let reached = if depth_first {
        graph.network.depth_first(from)
    } else {
        graph.network.breadth_first(from)
    };
    let mut out = Parameters::new();
    let reached = reached.iter().map(|r| graph.reached(r, false)).collect();
    out.insert("vertices".into(), Value::List(reached));
    Ok(out)
}

/// The search of the shortest paths that a call names; `None` is A*.
fn search(parameters: &Parameters, words: &[(&str, Option<Search>)]) -> Result<Option<Search>, LibError> {
    word(parameters, "algorithm", words)
}

const SEARCHES: [(&str, Option<Search>); 3] = [
    ("dijkstra", Some(Search::Dijkstra)),
    ("bellman_ford", Some(Search::BellmanFord)),
    ("a_star", None),
];

/// The points of the vertices, from their `positionVectorId`.
fn positions(
    ec: &ExecutionContext,
    facade: &EntityFacade,
    conf: &MathConf,
    graph: &Stored,
) -> Result<Vec<Vec<f64>>, LibError> {
    let _authz = ec.disable_authz();
    let missing = |v: usize| {
        graph.refused(text!(
            "the vertex ${id} has no position",
            id = &graph.network.vertices()[v]
        ))
    };
    let mut ids = Vec::new();
    for (v, p) in graph.positions.iter().enumerate() {
        ids.push(p.clone().ok_or_else(|| missing(v))?);
    }
    let mut points: HashMap<String, BTreeMap<i64, f64>> = HashMap::new();
    let fields = ["vectorId", "dimensionIndex", "realValue"];
    for c in rows(
        facade,
        conf.query_batch_size,
        "moqui.math.VectorComponent",
        "vectorId",
        &ids,
        &fields,
    )? {
        let (Some(id), Some(i), Some(x)) = (
            text_of(&c, "vectorId"),
            whole(&c, "dimensionIndex"),
            c.get("realValue").and_then(stored_f64),
        ) else {
            continue;
        };
        points.entry(id.to_string()).or_default().insert(i, x);
    }
    ids.iter()
        .enumerate()
        .map(|(v, id)| {
            let point = points.get(id).ok_or_else(|| missing(v))?;
            // the components are at 0, 1, 2, … without a gap
            match point.keys().copied().eq(0..point.len() as i64) {
                true => Ok(point.values().copied().collect()),
                false => Err(missing(v)),
            }
        })
        .collect()
}

pub fn path(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let (facade, conf, graph) = open(ec, parameters)?;
    let (from, to) = (
        graph.vertex(parameters, "fromVertexId")?,
        graph.vertex(parameters, "toVertexId")?,
    );
    let found = match search(parameters, &SEARCHES)? {
        Some(search) => graph.network.path(from, to, search),
        None => graph
            .network
            .path_by_position(from, to, &positions(ec, &facade, &conf, &graph)?),
    };
    let found = found.map_err(|t| graph.refused(t))?;
    let mut out = Parameters::new();
    out.insert("isReachable".into(), Value::Bool(found.is_some()));
    out.insert("weightBy".into(), Value::string(graph.weight_by));
    if let Some(path) = found {
        out.insert("distance".into(), Value::F64(graph.network.weight(&path)));
        out.insert("steps".into(), graph.steps(from, &path));
    }
    Ok(out)
}

pub fn distances(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let (_, _, graph) = open(ec, parameters)?;
    let from = graph.vertex(parameters, "fromVertexId")?;
    let search = search(parameters, &SEARCHES[..2])?.unwrap_or(Search::Dijkstra);
    let reached = graph.network.distances(from, search).map_err(|t| graph.refused(t))?;
    let mut out = Parameters::new();
    out.insert(
        "vertices".into(),
        Value::List(reached.iter().map(|r| graph.reached(r, true)).collect()),
    );
    out.insert("weightBy".into(), Value::string(graph.weight_by));
    Ok(out)
}

pub fn forest(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let (_, _, graph) = open(ec, parameters)?;
    let forest = graph.network.forest().map_err(|t| graph.refused(t))?;
    let mut out = Parameters::new();
    out.insert("weight".into(), Value::F64(graph.network.weight(&forest)));
    out.insert(
        "treeCount".into(),
        number_of(graph.network.vertices().len() - forest.len()),
    );
    out.insert(
        "edges".into(),
        Value::List(forest.into_iter().map(|e| graph.edge_id(e)).collect()),
    );
    out.insert("weightBy".into(), Value::string(graph.weight_by));
    Ok(out)
}

pub fn matrix(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    let (persist, _) = writing(parameters)?;
    if !persist {
        return graph_matrix(ec, parameters, false);
    }
    // a write reads the graph and names its matrix under a lock on the graph row: an invalidate#GraphMatrices meanwhile
    // waits for it, and two writes of the same graph do not cross (docs/Graphs.md, Validity)
    require_permission("MATH_MODEL_RUN")?;
    let conf = MathConf::load(ec).map_err(fail)?;
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let id = string(parameters, "graphId").ok_or_else(|| LibError::new("graphId is required"))?;
    let limit = Duration::from_secs(conf.transformation_write_seconds);
    facade
        .default_transactions()?
        .run(TransactionAttribute::UseOrBegin, Some(limit), || {
            let _authz = ec.disable_authz();
            facade
                .find(GRAPH)?
                .condition(Condition::equals("graphId", Value::string(id)))
                .for_update(true)
                .use_cache(false)
                .list()?;
            drop(_authz);
            graph_matrix(ec, parameters, true)
        })
}

/// A matrix of the graph, and with `persist` its record, inside the caller's transaction.
fn graph_matrix(ec: &ExecutionContext, parameters: &Parameters, persist: bool) -> Result<Parameters, LibError> {
    let (facade, conf, graph) = open(ec, parameters)?;
    let words = [
        ("adjacency", (MatrixKind::Adjacency, "adjacencyMatrixId", "A")),
        ("incidence", (MatrixKind::Incidence, "incidenceMatrixId", "B")),
        ("degree", (MatrixKind::Degree, "degreeMatrixId", "D")),
        ("laplacian", (MatrixKind::Laplacian, "laplacianMatrixId", "L")),
    ];
    let (kind, field, symbol) = word(parameters, "matrix", &words)?;
    let columns = if kind == MatrixKind::Incidence {
        graph.network.edges().len()
    } else {
        graph.network.vertices().len()
    };
    let bytes = graph.network.vertices().len().saturating_mul(columns).saturating_mul(8);
    if bytes > conf.max_tensor_bytes {
        return Err(graph.refused(text!(
            "the matrix takes ${bytes} bytes, over the ${limit} of max-tensor-bytes",
            bytes,
            limit = conf.max_tensor_bytes
        )));
    }
    let value = graph.network.matrix(kind).map_err(|t| graph.refused(t))?;
    let mut out = Parameters::new();
    out.insert("values".into(), tensor_value(&value));
    out.insert(
        "rowVertices".into(),
        Value::List((0..value.shape[0]).map(|v| graph.vertex_id(v)).collect()),
    );
    let columns = |of: &dyn Fn(usize) -> Value| Value::List((0..value.shape[1]).map(of).collect());
    if kind == MatrixKind::Incidence {
        out.insert("columnEdges".into(), columns(&|e| graph.edge_id(e)));
    } else {
        out.insert("columnVertices".into(), columns(&|v| graph.vertex_id(v)));
    }
    out.insert("weightBy".into(), Value::string(graph.weight_by));
    if persist {
        if value.data.is_empty() {
            return Err(graph.refused(text!("the matrix has no elements, and a Matrix has at least one")));
        }
        let _authz = ec.disable_authz();
        let (id, previous) = write(&facade, &graph, (kind, field, symbol), &value)?;
        out.insert("matrixId".into(), Value::string(id));
        if let Some(previous) = previous {
            out.insert("previousMatrixId".into(), Value::string(previous));
        }
    }
    Ok(out)
}

/// Writes a matrix of the graph (docs/Graphs.md, Matrices): over the one its record names when that is this matrix and
/// nothing else uses it, else as a new one, keeping the record that a `MathModelData` links (the second value). A
/// record that is not this matrix is refused with `E044`, nothing written.
fn write(
    facade: &EntityFacade,
    graph: &Stored,
    (matrix, field, symbol): (MatrixKind, &str, &str),
    value: &TensorData,
) -> Result<(String, Option<String>), LibError> {
    let kind = kind_of("moqui.math.Matrix");
    let (Some((components, _)), Some((content, _))) = (kind.components, kind.content) else {
        return Ok((String::new(), None));
    };
    let before = text_of(&graph.header, field);
    let of_record = |entity: &str, id: &str| -> Result<_, LibError> {
        Ok(facade
            .find(entity)?
            .condition(Condition::equals(kind.id, Value::string(id)))
            .use_cache(false))
    };
    // the record the graph names: this matrix, history that stays, or another component's that is refused
    let mut previous = None;
    let mut over = None;
    if let Some(id) = before {
        if let Some(found) = of_record(kind.entity, id)?.list()?.into_values().into_iter().next() {
            let text = |f: &str| found.get(f).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
            let number = |f: &str| found.get(f).and_then(|v| crate::services::stored_f64(v));
            let word = match matrix {
                MatrixKind::Adjacency => text!("adjacency"),
                MatrixKind::Incidence => text!("incidence"),
                MatrixKind::Degree => text!("degree"),
                MatrixKind::Laplacian => text!("Laplacian"),
            };
            let reason = if text("symbol").as_deref() != Some(symbol) {
                Some(text!("it has no symbol ${symbol}", symbol))
            } else if text("matrixTypeEnumId").is_some_and(|t| t != "MtDense") {
                Some(text!("it is not dense"))
            } else if text("componentArray").is_some() || !of_record(content, id)?.list()?.is_empty() {
                Some(text!("its values are not components"))
            } else if matrix != MatrixKind::Incidence && number("rows") != number("cols") {
                Some(text!("it is not square"))
            } else {
                None
            };
            if let Some(reason) = reason {
                return Err(fail(crate::services::coded(&math_engines::MathError::coded_free(
                    "E044",
                    text!(
                        "Graph ${graph}: its ${field} names the Matrix ${id}, which is not its ${matrix}: ${reason}",
                        graph = &graph.id,
                        field,
                        id,
                        matrix = @word,
                        reason = @reason
                    ),
                ))));
            }
            let linked = facade
                .find("moqui.math.MathModelData")?
                .condition(Condition::equals("matrixId", Value::string(id)))
                .use_cache(false)
                .list()?;
            if linked.is_empty() {
                over = Some(id.to_string());
            } else {
                previous = Some(id.to_string());
            }
        } else {
            over = Some(id.to_string());
        }
    }
    let mut row = facade.make_value(kind.entity)?;
    for (f, v) in Declared::default().record(over.as_deref().unwrap_or_default(), symbol, value) {
        row.set(f, v);
    }
    let id = if let Some(id) = over {
        of_record(components, &id)?.delete_all()?;
        id
    } else {
        row.set_sequenced_id_primary(facade)?;
        row.get(kind.id).and_then(Value::as_str).unwrap_or_default().to_string()
    };
    row.create_or_update(facade)?;
    let mut header = facade.make_value(GRAPH)?;
    header.set("graphId", Value::string(&graph.id));
    header.set(field, Value::string(&id));
    header.create_or_update(facade)?;
    for i in 0..value.numel() {
        let mut row = facade.make_value(components)?;
        for (f, v) in component(kind, &id, value, i) {
            row.set(f, v);
        }
        row.set_sequenced_id_primary(facade)?;
        row.create(facade)?;
    }
    Ok((id, previous))
}

/// Takes the graph's matrices away from it (docs/Graphs.md, Validity): the service or the model that changes the
/// vertices or edges of a graph calls it, for the matrices it names or all four. The `Matrix` records stay; a graph
/// that names none of them is not written. Under the same lock as `get#GraphMatrix` with `persist`.
pub fn invalidate(ec: &ExecutionContext, _: &ServiceInfo<'_>, parameters: &Parameters) -> Result<Parameters, LibError> {
    require_permission("MATH_MODEL_EDIT")?;
    let id = string(parameters, "graphId").ok_or_else(|| LibError::new("graphId is required"))?;
    let fields = ["adjacencyMatrixId", "incidenceMatrixId", "degreeMatrixId", "laplacianMatrixId"];
    let asked: Vec<&str> = match parameters.get("matrices") {
        Some(Value::List(words)) if !words.is_empty() => {
            let mut asked = Vec::new();
            for w in words {
                let word = w.as_str().unwrap_or_default();
                let at = ["adjacency", "incidence", "degree", "laplacian"].iter().position(|k| *k == word);
                let Some(at) = at else {
                    return Err(fail(text!(
                        "${name} is ${value}: it must be one of ${values}",
                        name = "matrices",
                        value = word,
                        values = "adjacency, incidence, degree, laplacian"
                    )));
                };
                asked.push(fields[at]);
            }
            asked
        }
        _ => fields.to_vec(),
    };
    let conf = MathConf::load(ec).map_err(fail)?;
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let limit = Duration::from_secs(conf.transformation_write_seconds);
    let cleared = facade
        .default_transactions()?
        .run(TransactionAttribute::UseOrBegin, Some(limit), || {
            let _authz = ec.disable_authz();
            let found = facade
                .find(GRAPH)?
                .condition(Condition::equals("graphId", Value::string(id)))
                .for_update(true)
                .use_cache(false)
                .list()?;
            let Some(graph) = found.into_values().into_iter().next() else {
                return Err(fail(text!("graphId ${id} not found", id)));
            };
            let named: Vec<&str> = asked
                .iter()
                .copied()
                .filter(|f| graph.get(*f).and_then(Value::as_str).is_some_and(|s| !s.is_empty()))
                .collect();
            if !named.is_empty() {
                let mut header = facade.make_value(GRAPH)?;
                header.set("graphId", Value::string(id));
                for f in &named {
                    header.set(*f, Value::Null);
                }
                header.update(&facade)?;
            }
            Ok(named)
        })?;
    let mut out = Parameters::new();
    out.insert(
        "cleared".into(),
        Value::List(cleared.into_iter().map(Value::string).collect()),
    );
    Ok(out)
}
