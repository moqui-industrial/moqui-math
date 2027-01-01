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

/// The full entity name of a short one (`Matrix` → `moqui.math.Matrix`, `Enumeration` → `moqui.basic.Enumeration`),
/// from the entities of the XML, whose short names are unique.
pub fn entity_name(short: &str) -> String {
    crate::entity_meta::ENTITIES
        .iter()
        .find(|e| e.name.rsplit('.').next() == Some(short))
        .map_or_else(|| format!("moqui.math.{short}"), |e| e.name.to_string())
}

/// The field that holds a record's own id (`matrixId` for `Matrix`, `enumId` for `Enumeration`): its single primary
/// key in the XML.
pub fn own_field(short: &str) -> String {
    crate::entity_meta::entity(&entity_name(short))
        .filter(|e| e.pk.len() == 1)
        .map_or_else(|| format!("{}{}Id", short[..1].to_ascii_lowercase(), &short[1..]), |e| e.pk[0].to_string())
}

/// The field of a record of `entity` (full name) that holds an id of its own: its single primary key, unless that key
/// is the one of the record it extends (`MatrixDecomposition.transformationId`) or the key is composite
/// (`TensorAxis`). An entity outside the base schema: the entity facade's naming convention, `<entity>Id`.
pub fn own_id_field(entity: &str) -> Option<String> {
    let Some(e) = crate::entity_meta::entity(entity) else {
        let short = entity.rsplit('.').next()?;
        return Some(format!("{}{}Id", short[..1].to_ascii_lowercase(), &short[1..]));
    };
    let [pk] = e.pk else { return None };
    let extends = e.relationships.iter().any(|r| r.kind == "one" && r.keys.is_some_and(|k| k.len() == 1 && k[0].0 == *pk));
    (!extends).then(|| pk.to_string())
}

/// The kind of record that the field `field` of a record of `entity` names, the ones a closure follows (Language.md
/// 11.2, rule 3). Which fields those are is the language's rule, by their names ([`named_kind`]); what a field names is
/// the XML's ([`crate::entity_meta`]): when a relationship of the entity on that single field names another kind, the
/// field is not followed (`Monad.unitNaturalTransformationId` names a `ct.NaturalTransformation`, not a
/// `Transformation`). An entity that shares its key with the one it specializes is that kind (`Trajectory` →
/// `ParametricPath` → `ApproximatedFunction`), also through its own key. A field without such a relationship (one
/// field of a composite key) keeps the kind of its name.
pub fn target_of(entity: &str, field: &str) -> Option<&'static str> {
    use crate::entity_meta::{Entity, entity as meta};
    let kind = named_kind(field)?;
    let Some(this) = meta(entity) else { return Some(kind) };
    let single = |e: &Entity| (e.pk.len() == 1).then(|| e.pk[0]);
    let to = |e: &Entity, field: &str, of: &[&str]| {
        e.relationships
            .iter()
            .filter(|r| of.contains(&r.kind))
            .find(|r| r.keys.is_some_and(|k| k.len() == 1 && k[0].0 == field))
            .map(|r| r.related)
    };
    let mut related = if single(this) == Some(field) {
        this.name
    } else {
        match to(this, field, &["one"]).or_else(|| to(this, field, &["one-nofk"])) {
            Some(related) => related,
            None => return Some(kind),
        }
    };
    // the base of a specialization: the one-relationship on its own single key
    while let Some(e) = meta(related)
        && let Some(pk) = single(e)
        && let Some(base) = to(e, pk, &["one"])
    {
        related = base;
    }
    (related == entity_name(kind)).then_some(kind)
}

/// The kind of record a field names by its name (rule 3).
fn named_kind(field: &str) -> Option<&'static str> {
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
fn loaded_before(entity: &str, field: &str) -> Option<&'static str> {
    target_of(entity, field).or_else(|| {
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
                let (found, records) = ir.entities.get_key_value(&entity_name(loaded_before(entity, field)?))?;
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
    let first = src.find(&entity_name(root), &own_field(root), id)?;
    if first.is_empty() {
        return Ok(None);
    }
    let mut level: Vec<(&'static str, Attrs)> = first.into_iter().map(|r| (root, r)).collect();
    while !level.is_empty() {
        let mut req: Requests = BTreeMap::new();
        let mut next: Vec<(&'static str, Attrs)> = Vec::new();
        for (short, attrs) in level {
            let entity = entity_name(short);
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
                if !src.is_seed(&entity_name(kind), id) {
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
                    && let Some(kind) = target_of(&entity, field)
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
            for a in src.find_in(&entity_name(kind), &field, &values)? {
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

#[cfg(test)]
mod target_tests {
    use super::*;

    /// Rule 3 by the names, checked against the XML (R6): every field of every entity names the kind its name says,
    /// except the nine `…NaturalTransformationId` and `parentTransformationId` of moqui.math.ct, which name a
    /// `ct.NaturalTransformation` and that a closure does not follow.
    #[test]
    fn a_field_names_what_its_relationship_names() {
        let mut differ = Vec::new();
        for e in crate::entity_meta::ENTITIES {
            for f in e.fields {
                if target_of(e.name, f.name) != named_kind(f.name) {
                    assert_eq!(target_of(e.name, f.name), None, "{}.{}", e.name, f.name);
                    differ.push(format!("{}.{}", e.name.rsplit('.').next().unwrap(), f.name));
                }
            }
        }
        assert_eq!(differ.len(), 9, "{differ:?}");
        assert!(differ.iter().all(|f| f.contains("Transformation") && !f.starts_with("Transformation")));
        assert_eq!(target_of("moqui.math.Trajectory", "approximatedFunctionId"), Some("ApproximatedFunction"));
        assert_eq!(target_of("moqui.math.TrajectoryPoint", "approximatedFunctionId"), Some("ApproximatedFunction"));
        assert_eq!(target_of("moqui.math.TensorDecompositionFactor", "transformationId"), Some("Transformation"));
        assert_eq!(target_of("moqui.math.MathModelDef", "parentModelDefId"), None, "rule 3 does not follow it");
        assert_eq!(entity_name("Enumeration"), "moqui.basic.Enumeration");
        assert_eq!(entity_name("Monad"), "moqui.math.ct.Monad");
        assert_eq!(own_field("Enumeration"), "enumId");
        assert_eq!(own_field("Matrix"), "matrixId");
        assert_eq!(own_id_field("moqui.math.Matrix").as_deref(), Some("matrixId"));
        assert_eq!(own_id_field("moqui.math.MatrixDecomposition"), None, "it extends a Transformation");
        assert_eq!(own_id_field("moqui.math.TensorAxis"), None, "a composite key");
        assert_eq!(own_id_field("moqui.basic.EnumerationType").as_deref(), Some("enumTypeId"));
        assert_eq!(own_id_field("moqui.security.UserPermission").as_deref(), Some("userPermissionId"));
    }
}

#[cfg(test)]
mod identification_tests {
    use super::*;

    /// AX41: a `MathModelData` of two owners, written past the EECA that refuses it, is refused by the reader
    /// too, naming the record: a model is never read with a link it does not own alone.
    #[test]
    fn a_link_of_two_owners_is_refused_when_read() {
        let seed = |owners: &str| {
            format!(
                r#"<entity-facade-xml type="seed">
    <moqui.math.MathModelDef mathModelDefId="D" modelName="d" modelTypeEnumId="MmtDlFeedforward" versionNumber="1"/>
    <moqui.math.MathModel mathModelId="M" mathModelDefId="D"/>
    <moqui.math.MathModelData mathModelDataId="L" {owners} purposeEnumId="MmdpModelInputs" dataTypeEnumId="MmdtParameter"/>
</entity-facade-xml>"#
            )
        };
        let ir = MathIr::from_seed_xml(&seed(r#"mathModelId="M""#)).unwrap();
        assert!(closure("M", &ir).unwrap().is_some(), "one owner is read");
        let both = MathIr::from_seed_xml(&seed(r#"mathModelId="M" mathModelDefId="D""#)).unwrap();
        let e = closure("M", &both).unwrap_err();
        assert!(e.contains("\"L\"") && e.contains("exactly one owner required"), "{e}");
    }

    /// ID12, ID13 (M4.2): an identification in an external registry goes through the IR as it is, and it is not part
    /// of a model's closure, so adding or correcting one leaves the model's computational identity as it was.
    #[test]
    fn an_identification_round_trips_and_stays_out_of_the_closure() {
        let seed = |thru: &str| {
            format!(
                r#"<entity-facade-xml type="seed">
    <moqui.math.MathModelDef mathModelDefId="D" modelName="d" modelTypeEnumId="MmtDlFeedforward" versionNumber="1"/>
    <moqui.math.MathModel mathModelId="M" mathModelDefId="D"/>
    <moqui.math.MathModelDefIdentification mathModelDefIdentificationId="I1" mathModelDefId="D" externalSystemEnumId="MmesHfHub"
        fromDate="2026-01-01 00:00:00" thruDate="{thru}" externalId="org/model" externalVersion="a1b2"/>
</entity-facade-xml>"#
            )
        };
        let ir = MathIr::from_seed_xml(&seed("2026-07-01 00:00:00")).unwrap();
        let again = MathIr::from_seed_xml(&ir.to_seed_xml()).unwrap();
        assert_eq!(ir.canonical_json(), again.canonical_json());
        let row = &again.entities["moqui.math.MathModelDefIdentification"];
        assert_eq!(row.len(), 1);
        let row = row.values().next().unwrap();
        assert_eq!(row.get("mathModelDefIdentificationId").map(String::as_str), Some("I1"));
        assert_eq!(row.get("externalVersion").map(String::as_str), Some("a1b2"));

        let closed = closure("M", &ir).unwrap().unwrap();
        assert!(!closed.entities.contains_key("moqui.math.MathModelDefIdentification"));
        let moved = MathIr::from_seed_xml(&seed("2026-08-01 00:00:00")).unwrap();
        let closed_moved = closure("M", &moved).unwrap().unwrap();
        assert_eq!(closed.computational_json(), closed_moved.computational_json());
    }
}
