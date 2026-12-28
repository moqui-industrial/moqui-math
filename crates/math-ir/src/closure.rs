//! The closure of a model (Language.md 11.2): the records reached from its `MathModel`, read through
//! [`RecordSource`] from the database or from an IR in memory.

use crate::MathIr;
use std::collections::{BTreeMap, BTreeSet};

pub type Attrs = BTreeMap<String, String>;

/// Where the closure reads records: the entity facade in the component, an IR in tests.
pub trait RecordSource {
    /// The records of `entity` whose `field` is `value`.
    fn find(&self, entity: &str, field: &str, value: &str) -> Result<Vec<Attrs>, String>;
    /// The records of `entity` whose `field` is one of `values`.
    fn find_in(&self, entity: &str, field: &str, values: &[String]) -> Result<Vec<Attrs>, String> {
        let mut out = Vec::new();
        for v in values {
            out.extend(self.find(entity, field, v)?);
        }
        Ok(out)
    }
    /// A record of the component's seed: never part of a closure.
    fn is_seed(&self, entity: &str, id: &str) -> bool;
}

/// The full entity name of a short one.
fn full(short: &str) -> String {
    match short {
        "Enumeration" | "EnumerationType" | "EnumGroupMember" => format!("moqui.basic.{short}"),
        _ => format!("moqui.math.{short}"),
    }
}

/// The field that holds a record's own id (`matrixId` for `Matrix`).
fn own_field(short: &str) -> String {
    match short {
        "Enumeration" => "enumId".into(),
        "EnumerationType" => "enumTypeId".into(),
        _ => {
            let mut s = short.to_string();
            if let Some(f) = s.get_mut(0..1) {
                f.make_ascii_lowercase();
            }
            s + "Id"
        }
    }
}

/// The kind of record a field names (rule 3).
pub fn target_of(field: &str) -> Option<&'static str> {
    let is = |suffix: &str| field == suffix || field.ends_with(&capitalized(suffix));
    Some(if field == "indexEnumTypeId" {
        "EnumerationType"
    } else if is("vectorId") {
        "Vector"
    } else if is("matrixId") {
        "Matrix"
    } else if is("tensorId") {
        "Tensor"
    } else if is("transformationId") || field == "transformationToParentSystemId" {
        "Transformation"
    } else if is("parameterId") {
        "Parameter"
    } else if field == "parameterDefId" {
        "ParameterDef"
    } else if field == "meshId" || field == "parentMeshId" {
        "Mesh"
    } else if field == "meshGroupId" {
        "MeshGroup"
    } else if field == "graphId" || field == "parentGraphId" {
        "Graph"
    } else if field == "graphVertexId" || field == "fromVertexId" || field == "toVertexId" {
        "GraphVertex"
    } else if field == "graphEdgeId" {
        "GraphEdge"
    } else if matches!(field, "approximatedFunctionId" | "parentFunctionId" | "parentPathId") {
        "ApproximatedFunction"
    } else if is("coordinateSystemId") || field == "parentSystemId" {
        "CoordinateSystem"
    } else if field == "mathModelDefId" {
        "MathModelDef"
    } else if field == "mathModelDefContentId" {
        "MathModelDefContent"
    } else {
        return None;
    })
}

fn capitalized(s: &str) -> String {
    let mut c = s.to_string();
    if let Some(f) = c.get_mut(0..1) {
        f.make_ascii_uppercase();
    }
    c
}

/// The kind of record that a field names when records are loaded: [`target_of`], and the fields that the closure follows
/// by itself.
fn loaded_before(field: &str) -> Option<&'static str> {
    target_of(field).or_else(|| {
        if field == "mathModelId" {
            Some("MathModel")
        } else if field == "enumTypeId" || field.ends_with("EnumTypeId") {
            Some("EnumerationType")
        } else if field == "enumId" || field.ends_with("EnumId") {
            Some("Enumeration")
        } else {
            None
        }
    })
}

/// The records of `ir` in an order in which an empty database takes them: each after the ones it names. The rest of the
/// order is by entity and key.
pub fn load_order(ir: &MathIr) -> Vec<(&str, &Attrs)> {
    let mut out = Vec::new();
    let mut seen: BTreeSet<(&str, &str)> = BTreeSet::new();
    let named = |entity: &str, attrs: &Attrs| -> Vec<(&str, &str)> {
        attrs
            .iter()
            // no foreign key: what a system names by these names the system, and comes after it
            .filter(|(field, _)| !matches!(field.as_str(), "originVectorId" | "transformationToParentSystemId"))
            .filter_map(|(field, id)| {
                let (found, records) = ir.entities.get_key_value(&full(loaded_before(field)?))?;
                let (key, _) = records.get_key_value(id)?;
                (found != entity || *field != own_field(entity.rsplit('.').next()?))
                    .then_some((found.as_str(), key.as_str()))
            })
            .collect()
    };
    for (entity, records) in &ir.entities {
        for key in records.keys() {
            // without recursion: a chain of records of any length. Two records that name each other stay in the order met
            let mut path: Vec<((&str, &str), Vec<(&str, &str)>)> = Vec::new();
            let mut next = Some((entity.as_str(), key.as_str()));
            loop {
                if let Some(record) = next.take()
                    && seen.insert(record)
                {
                    path.push((record, named(record.0, &ir.entities[record.0][record.1])));
                }
                let Some((record, left)) = path.last_mut() else { break };
                match left.pop() {
                    Some(first) => next = Some(first),
                    None => {
                        out.push((record.0, &ir.entities[record.0][record.1]));
                        path.pop();
                    }
                }
            }
        }
    }
    out
}

/// The records that belong to one of kind `short` (rule 4), as (kind, field that points back).
pub fn children(short: &str) -> &'static [(&'static str, &'static str)] {
    match short {
        "MathModelDef" => &[("MathModelDefContent", "mathModelDefId")],
        "Vector" => &[("VectorComponent", "vectorId"), ("VectorContent", "vectorId")],
        "Matrix" => &[("MatrixComponent", "matrixId"), ("MatrixContent", "matrixId")],
        "Tensor" => &[
            ("TensorAxis", "tensorId"),
            ("TensorElement", "tensorId"),
            ("TensorContent", "tensorId"),
        ],
        "TensorElement" => &[("TensorElementIndex", "tensorElementId")],
        "Transformation" => &[
            ("TransformationOperand", "transformationId"),
            ("Transformation", "parentTransformationId"),
            ("MatrixDecomposition", "transformationId"),
            ("TensorDecomposition", "transformationId"),
            ("TensorDecompositionFactor", "transformationId"),
            ("DiagonalExtraction", "transformationId"),
            ("TriangularExtraction", "transformationId"),
            ("BandExtraction", "transformationId"),
            ("BlockMatrixExtraction", "transformationId"),
            ("TensorSlice", "transformationId"),
            ("CoordinateSystemTransformation", "transformationId"),
            ("ApproximatedFunction", "modeledTransformationId"),
        ],
        "ApproximatedFunction" => &[
            ("ApproximatedFunctionSample", "approximatedFunctionId"),
            ("ParametricPath", "approximatedFunctionId"),
            ("Trajectory", "approximatedFunctionId"),
            ("ParametricPathPoint", "approximatedFunctionId"),
            ("TrajectoryPoint", "approximatedFunctionId"),
        ],
        "CoordinateSystem" => &[
            ("CoordinateSystemBaseVector", "coordinateSystemId"),
            ("CoordinateSystemMetric", "coordinateSystemId"),
            ("CoordinateSystemAxis", "coordinateSystemId"),
        ],
        "Mesh" => &[("MeshGroup", "meshId")],
        "Graph" => &[("GraphVertex", "graphId"), ("GraphEdge", "graphId")],
        "EnumerationType" => &[("Enumeration", "enumTypeId")],
        _ => &[],
    }
}

/// What to keep of the records a request finds.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Keep {
    All,
    /// a `MathModelData` that is not a run's result
    NotGenerated,
    /// an `Enumeration` that is a group
    Groups,
    /// a `CoordinateSystem` that is an indexing system (Language.md 8.3): the array's own, not a frame it is in
    Indexing,
}

type Requests = BTreeMap<(&'static str, String, Keep), BTreeSet<String>>;

/// The closure of model `model_id`, as an IR: every record keyed as [`MathIr::from_seed_xml`] keys it; `None` when
/// there is no `MathModel` with that id. Read level by level, with one request per entity and field at each level.
pub fn closure(model_id: &str, src: &dyn RecordSource) -> Result<Option<MathIr>, String> {
    reached("MathModel", model_id, src, true)
}

/// The closure of a model without what it only reads: what goes away with the model (Language.md 11.3). Samples were
/// measured or computed elsewhere, and a coordinate system is shared: other models may read them.
pub fn owned_closure(model_id: &str, src: &dyn RecordSource) -> Result<Option<MathIr>, String> {
    reached("MathModel", model_id, src, false)
}

/// [`definition_closure`] without what the definition only reads, as [`owned_closure`] is for a model.
pub fn owned_definition_closure(id: &str, src: &dyn RecordSource) -> Result<Option<MathIr>, String> {
    reached("MathModelDef", id, src, false)
}

/// Only records reached from a definition, even before its first instance.
pub fn definition_closure(id: &str, src: &dyn RecordSource) -> Result<Option<MathIr>, String> {
    reached("MathModelDef", id, src, true)
}

/// What the `Transformation` `id` reads (Language.md 11.6), as [`closure`] gives a model: `parentTransformationId` is not
/// followed upwards. `None` when there is no `Transformation` with that id.
pub fn transformation_closure(id: &str, src: &dyn RecordSource) -> Result<Option<MathIr>, String> {
    reached("Transformation", id, src, true)
}

/// The records reached from the one of kind `root` with this id. Without `all_read`, only those it owns: not the sampled
/// functions a `MathModelData` names, nor a coordinate system that something is expressed in. The two systems of a
/// transformation are its own, but not their geometry.
fn reached(root: &'static str, id: &str, src: &dyn RecordSource, all_read: bool) -> Result<Option<MathIr>, String> {
    let mut ir = MathIr::new();
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
    let first = src.find(&full(root), &own_field(root), id)?;
    if first.is_empty() {
        return Ok(None);
    }
    let mut level: Vec<(&'static str, Attrs)> = first.into_iter().map(|r| (root, r)).collect();
    while !level.is_empty() {
        let mut req: Requests = BTreeMap::new();
        let mut next: Vec<(&'static str, Attrs)> = Vec::new();
        for (short, attrs) in level {
            let entity = full(short);
            if short == "MathModelData" && attrs.contains_key("mathModelId") == attrs.contains_key("mathModelDefId") {
                return Err(format!(
                    "MathModelData {:?}: exactly one owner required",
                    attrs.get("mathModelDataId")
                ));
            }
            let key = crate::primary_id_for(&entity, &attrs);
            if !seen.insert((entity.clone(), key.clone())) {
                continue;
            }
            let mut by_id = |kind: &'static str, id: &str, keep: Keep| {
                if !src.is_seed(&full(kind), id) {
                    req.entry((kind, own_field(kind), keep))
                        .or_default()
                        .insert(id.to_string());
                }
            };
            let own = own_field(short);
            // rule 3: the fields that name a record of the model's kinds
            for (field, value) in &attrs {
                if *field != own
                    && !value.is_empty()
                    && (root != "Transformation" || field != "parentTransformationId")
                    && (all_read || short != "MathModelData" || field != "approximatedFunctionId")
                    && let Some(kind) = target_of(field)
                    && (all_read
                        || short != "CoordinateSystem"
                            && (kind != "CoordinateSystem" || short == "CoordinateSystemTransformation"))
                {
                    by_id(kind, value, Keep::All);
                }
            }
            // the indexing system of an array is its own even when a frame is not (Language.md 8.3)
            if !all_read
                && matches!(short, "Vector" | "Matrix" | "Tensor")
                && let Some(cs) = attrs.get("coordinateSystemId").filter(|v| !v.is_empty())
            {
                by_id("CoordinateSystem", cs, Keep::Indexing);
            }
            // rule 5
            match short {
                "CoordinateSystemAxis" => {
                    if let Some(g) = attrs.get("indexEnumGroupId").filter(|v| !v.is_empty()) {
                        by_id("Enumeration", g, Keep::All);
                    }
                }
                "TensorAxis" => match (
                    attrs.get("refEntityName").map(String::as_str),
                    attrs.get("refPkPrimaryValue"),
                ) {
                    (Some("moqui.basic.EnumerationType"), Some(id)) => by_id("EnumerationType", id, Keep::All),
                    (Some("moqui.basic.Enumeration"), Some(id)) => by_id("Enumeration", id, Keep::All),
                    (Some("moqui.math.Parameter"), Some(id)) => by_id("Parameter", id, Keep::All),
                    (Some("moqui.math.Tensor"), Some(id)) => by_id("Tensor", id, Keep::All),
                    _ => {}
                },
                "Vector" => {
                    if let Some(g) = attrs.get("vectorSpaceEnumId") {
                        by_id("Enumeration", g, Keep::Groups);
                    }
                }
                "TransformationOperand" if attrs.get("operandTypeEnumId").map(String::as_str) == Some("TotIndex") => {
                    if let Some(m) = attrs.get("operandEnumId") {
                        by_id("Enumeration", m, Keep::All);
                    }
                }
                "Enumeration" => match attrs.get("enumTypeId").map(String::as_str) {
                    Some("EnumGroup") => {
                        if let Some(t) = attrs.get("relatedEnumTypeId") {
                            by_id("EnumerationType", t, Keep::All);
                        }
                    }
                    Some(t) => by_id("EnumerationType", t, Keep::All),
                    None => {}
                },
                "EnumGroupMember" => {
                    if let Some(m) = attrs.get("enumId") {
                        by_id("Enumeration", m, Keep::All);
                    }
                }
                _ => {}
            }
            let mut by_field = |kind: &'static str, field: &str, keep: Keep| {
                req.entry((kind, field.to_string(), keep))
                    .or_default()
                    .insert(key.clone());
            };
            // rule 4: what belongs to it
            for (kind, field) in children(short) {
                // the functions that approximate a transformation are not among what it reads
                if root == "Transformation" && *kind == "ApproximatedFunction" {
                    continue;
                }
                // a frame's geometry is shared; an indexing system and its axes are the array's own
                if short == "CoordinateSystem"
                    && !all_read
                    && (attrs.get("coordinateSystemTypeEnumId").map(String::as_str) != Some("CstIndexed")
                        || *kind != "CoordinateSystemAxis")
                {
                    continue;
                }
                by_field(kind, field, Keep::All);
            }
            // rules 1, 2 and 5
            match short {
                "MathModel" => {
                    by_field("MathModelData", "mathModelId", Keep::NotGenerated);
                    by_field("Parameter", "mathModelId", Keep::All);
                    by_field("MeshGroup", "mathModelId", Keep::All);
                }
                "MathModelDef" => by_field("MathModelData", "mathModelDefId", Keep::NotGenerated),
                "Enumeration" if attrs.get("enumTypeId").map(String::as_str) == Some("EnumGroup") => {
                    by_field("EnumGroupMember", "enumGroupEnumId", Keep::All);
                }
                _ => {}
            }
            ir.insert_record(entity, key, attrs);
        }
        for ((kind, field, keep), values) in req {
            let values: Vec<String> = values.into_iter().collect();
            for a in src.find_in(&full(kind), &field, &values)? {
                let kept = match keep {
                    Keep::All => true,
                    Keep::NotGenerated => !a.contains_key("generatedByRunId"),
                    Keep::Groups => a.get("enumTypeId").map(String::as_str) == Some("EnumGroup"),
                    Keep::Indexing => a.get("coordinateSystemTypeEnumId").map(String::as_str) == Some("CstIndexed"),
                };
                if kept {
                    next.push((kind, a));
                }
            }
        }
        level = next;
    }
    Ok(Some(ir))
}

impl RecordSource for MathIr {
    fn find(&self, entity: &str, field: &str, value: &str) -> Result<Vec<Attrs>, String> {
        Ok(self
            .entities
            .get(entity)
            .into_iter()
            .flat_map(|m| m.values())
            .filter(|a| a.get(field).map(String::as_str) == Some(value))
            .cloned()
            .collect())
    }

    /// One pass over the records for all the values, in the order of the values.
    fn find_in(&self, entity: &str, field: &str, values: &[String]) -> Result<Vec<Attrs>, String> {
        let mut found: BTreeMap<&String, Vec<&Attrs>> = values.iter().map(|v| (v, Vec::new())).collect();
        for a in self.entities.get(entity).into_iter().flat_map(|m| m.values()) {
            if let Some(list) = a.get(field).and_then(|v| found.get_mut(v)) {
                list.push(a);
            }
        }
        Ok(values
            .iter()
            .filter_map(|v| found.remove(v))
            .flatten()
            .cloned()
            .collect())
    }

    fn is_seed(&self, _entity: &str, _id: &str) -> bool {
        false
    }
}
