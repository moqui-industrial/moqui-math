//! Writing a translation to the database (Language.md 11): `persist`, `replace`, and the closure of a model read
//! back from the database.

use crate::l10n::fail;
use math_ir::MathIr;
use math_ir::closure::{
    Attrs, RecordSource, closure, definition_closure, owned_closure, owned_definition_closure, transformation_closure,
};
use math_lang::{StoredDefinition, Translation};
use math_text::text;
use moqui_core::entity::{Condition, EntityFacade};
use moqui_core::transaction::TransactionAttribute;
use moqui_lib::error::Error as LibError;
use moqui_lib::object::{Value, to_plain_string};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Duration;

/// The records of the component's seed, as (entity, key): never part of a closure (Language.md 11.2).
pub fn seed_keys(component_dir: &Path) -> Result<BTreeSet<(String, String)>, LibError> {
    let xml = std::fs::read_to_string(component_dir.join("data/MathData.xml"))
        .map_err(|e| LibError::new(format!("data/MathData.xml: {e}")))?;
    let ir = MathIr::from_seed_xml(&xml).map_err(LibError::new)?;
    Ok(ir
        .entities
        .iter()
        .flat_map(|(e, recs)| recs.keys().map(|k| (e.clone(), k.clone())))
        .collect())
}

/// The database as a [`RecordSource`].
struct DbSource<'a> {
    batch: usize,
    facade: &'a EntityFacade,
    seed: &'a BTreeSet<(String, String)>,
}

impl DbSource<'_> {
    fn list(&self, entity: &str, condition: Condition) -> Result<Vec<Attrs>, String> {
        let found = self
            .facade
            .find(entity)
            .and_then(|f| f.condition(condition).use_cache(false).list())
            .map_err(|e| format!("{entity}: {e}"))?;
        let mut out = Vec::new();
        for v in found.into_values() {
            let attrs: Attrs = v
                .fields()
                .iter()
                .filter(|(_, x)| !matches!(x, Value::Null))
                .map(|(k, x)| (k.to_string(), to_plain_string(x)))
                .collect();
            out.push(attrs);
        }
        Ok(out)
    }
}

impl RecordSource for DbSource<'_> {
    fn find(&self, entity: &str, field: &str, value: &str) -> Result<Vec<Attrs>, String> {
        self.list(entity, Condition::equals(field, Value::string(value)))
    }

    fn find_in(&self, entity: &str, field: &str, values: &[String]) -> Result<Vec<Attrs>, String> {
        let mut out = Vec::new();
        // a bounded IN list per query
        for chunk in values.chunks(self.batch) {
            out.extend(self.list(
                entity,
                Condition::is_in(field, chunk.iter().map(Value::string).collect()),
            )?);
        }
        Ok(out)
    }

    fn is_seed(&self, entity: &str, id: &str) -> bool {
        self.seed.contains(&(entity.to_string(), id.to_string()))
    }
}

/// A stored model as the database has it (Language.md 11.5): its closure (11.2), read now; `None` when there is no
/// `MathModel` with that id.
pub fn read_model(
    facade: &EntityFacade,
    conf: &crate::conf::MathConf,
    component_dir: &Path,
    model_id: &str,
) -> Result<Option<MathIr>, LibError> {
    let seed = seed_keys(component_dir)?;
    let src = DbSource {
        facade,
        seed: &seed,
        batch: conf.query_batch_size,
    };
    closure(model_id, &src).map_err(LibError::new)
}

/// What a stored `Transformation` reads (Language.md 11.6), read now; `None` when there is none with that id.
pub fn read_transformation(
    facade: &EntityFacade,
    conf: &crate::conf::MathConf,
    component_dir: &Path,
    id: &str,
) -> Result<Option<MathIr>, LibError> {
    let seed = seed_keys(component_dir)?;
    let src = DbSource {
        facade,
        seed: &seed,
        batch: conf.query_batch_size,
    };
    transformation_closure(id, &src).map_err(LibError::new)
}

/// Whether the database has the `MathModelDef` `def`.
pub fn definition_exists(facade: &EntityFacade, def: &str) -> Result<bool, LibError> {
    let found = facade
        .find("moqui.math.MathModelDef")?
        .condition(Condition::equals("mathModelDefId", Value::string(def)))
        .use_cache(false)
        .one()?;
    Ok(found.is_some())
}

/// The definitions that implement the design pattern `def` now (an `MdctImplements` row to it whose `fromDate` is
/// not after now and whose `thruDate`, if any, is after now), when `def` is a pattern; `None` when it is not one
/// (Language.md 11.16).
pub fn pattern_implementations(facade: &EntityFacade, def: &str) -> Result<Option<Vec<String>>, LibError> {
    let found = facade
        .find("moqui.math.MathModelDef")?
        .condition(Condition::equals("mathModelDefId", Value::string(def)))
        .use_cache(false)
        .one()?;
    if found.as_ref().and_then(|d| d.get("modelTypeEnumId")).and_then(Value::as_str) != Some("MmtDesignPattern") {
        return Ok(None);
    }
    let now = Value::Timestamp(jiff::Timestamp::now());
    let holds = |row: &moqui_core::entity::EntityValue, field: &str, want: &[std::cmp::Ordering]| {
        row.get(field)
            .filter(|v| !matches!(v, Value::Null))
            .is_none_or(|v| moqui_lib::object::compare_obj(v, &now).is_ok_and(|o| want.contains(&o)))
    };
    let mut ids: Vec<String> = facade
        .find("moqui.math.MathModelDefComposition")?
        .condition(Condition::equals("toMathModelDefId", Value::string(def)))
        .condition(Condition::equals("compositionTypeEnumId", Value::string("MdctImplements")))
        .use_cache(false)
        .list()?
        .iter()
        .filter(|r| holds(r, "fromDate", &[std::cmp::Ordering::Less, std::cmp::Ordering::Equal]) && holds(r, "thruDate", &[std::cmp::Ordering::Greater]))
        .filter_map(|r| r.get("mathModelDefId").and_then(Value::as_str).map(str::to_string))
        .collect();
    ids.sort();
    ids.dedup();
    Ok(Some(ids))
}

/// Load the definition independently of any instance.
pub fn read_definition(
    facade: &EntityFacade,
    conf: &crate::conf::MathConf,
    component_dir: &Path,
    def: &str,
) -> Result<StoredDefinition, LibError> {
    let seed = seed_keys(component_dir)?;
    let src = DbSource {
        facade,
        seed: &seed,
        batch: conf.query_batch_size,
    };
    let Some(ir) = definition_closure(def, &src).map_err(LibError::new)? else {
        return Err(fail(text!(
            "definition ${definition} not found: neither in the text nor in the database",
            definition = def
        )));
    };
    if !ir.entities.contains_key("moqui.math.MathModelData") {
        return Err(fail(text!(
            "definition ${definition} has no owned data links: reload the definition or migrate its links",
            definition = def
        )));
    }
    let records = ir
        .entities
        .into_iter()
        .flat_map(|(e, m)| m.into_values().map(move |a| (e.clone(), a)))
        .collect();
    Ok(StoredDefinition {
        def: def.to_string(),
        records,
    })
}

/// The digest of a definition read from the database: sha256 of its records, each a line of its entity and its
/// fields in order, the lines in order (Language.md 11.11, one coherent revision).
pub fn digest(st: &StoredDefinition) -> String {
    use sha2::{Digest, Sha256};
    let mut lines: Vec<String> = st
        .records
        .iter()
        .map(|(e, a)| {
            let mut f: Vec<(&String, &String)> = a.iter().collect();
            f.sort();
            let mut l = e.clone();
            for (k, v) in f {
                l.push('\u{1f}');
                l.push_str(k);
                l.push('=');
                l.push_str(v);
            }
            l
        })
        .collect();
    lines.sort();
    let mut h = Sha256::new();
    for l in &lines {
        h.update(l.as_bytes());
        h.update(b"\n");
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// The definitions of the database a translation used, each with the digest of what it read.
pub fn used_definitions(stored: &[StoredDefinition]) -> Vec<(String, String)> {
    stored.iter().map(|s| (s.def.clone(), digest(s))).collect()
}

/// In the current transaction: lock the `MathModelDef` rows of the definitions `used` in the order of their ids, read
/// them again and compare each with the digest the translation read; a difference is E036 (Language.md 11.11).
pub fn verify_used(
    facade: &EntityFacade,
    conf: &crate::conf::MathConf,
    component_dir: &Path,
    used: &[(String, String)],
) -> Result<(), LibError> {
    let mut sorted: Vec<&(String, String)> = used.iter().collect();
    sorted.sort();
    for (def, _) in &sorted {
        facade
            .find("moqui.math.MathModelDef")?
            .condition(Condition::equals("mathModelDefId", Value::string(def)))
            .for_update(true)
            .use_cache(false)
            .one()?;
    }
    for (def, read) in sorted {
        let now = read_definition(facade, conf, component_dir, def).ok().map(|s| digest(&s));
        if now.as_deref() != Some(read.as_str()) {
            return Err(fail(text!(
                "E036 the definition ${definition} changed while the text that uses it was translated: translate it again (Language.md 11.11)",
                definition = def
            )));
        }
    }
    Ok(())
}

/// The same check in a short transaction of its own, before the numerical work of a run that writes nothing.
pub fn verify_used_alone(
    facade: &EntityFacade,
    conf: &crate::conf::MathConf,
    component_dir: &Path,
    used: &[(String, String)],
) -> Result<(), LibError> {
    if used.is_empty() {
        return Ok(());
    }
    let tx = facade.default_transactions()?;
    tx.run(TransactionAttribute::ForceNew, Some(Duration::from_secs(conf.definition_write_seconds)), || {
        verify_used(facade, conf, component_dir, used)
    })
}

/// The order in which a closure is deleted: what points at a record goes before it.
const DELETE_ORDER: [&str; 36] = [
    "moqui.math.TransformationOperand",
    "moqui.math.MatrixDecomposition",
    "moqui.math.TensorDecompositionFactor",
    "moqui.math.TensorDecomposition",
    "moqui.math.DiagonalExtraction",
    "moqui.math.TriangularExtraction",
    "moqui.math.BandExtraction",
    "moqui.math.BlockMatrixExtraction",
    "moqui.math.TensorSlice",
    "moqui.math.CoordinateSystemTransformation",
    "moqui.basic.EnumGroupMember",
    "moqui.math.MathModelData",
    "moqui.math.VectorComponent",
    "moqui.math.VectorContent",
    "moqui.math.MatrixComponent",
    "moqui.math.MatrixContent",
    "moqui.math.TensorElementIndex",
    "moqui.math.TensorElement",
    "moqui.math.TensorContent",
    "moqui.math.TensorAxis",
    // before the arrays, scalars and tuple sets its axes name, and before its system
    "moqui.math.CoordinateSystemAxis",
    "moqui.math.Transformation",
    "moqui.math.Tensor",
    "moqui.math.Parameter",
    "moqui.math.GraphEdge",
    "moqui.math.ParameterDef",
    "moqui.math.MeshGroup",
    "moqui.math.Mesh",
    "moqui.math.GraphVertex",
    "moqui.math.Vector",
    "moqui.math.Graph",
    "moqui.math.Matrix",
    "moqui.math.CoordinateSystem",
    "moqui.math.ApproximatedFunction",
    "moqui.basic.Enumeration",
    "moqui.basic.EnumerationType",
];

/// The keys of one entity's records in waves, those that point at another of them first (a model's copy before
/// the definition's tensor, a child transformation before its parent).
fn dependents_first(records: &BTreeMap<String, Attrs>) -> Vec<Vec<&String>> {
    let mut left: Vec<&String> = records.keys().collect();
    let mut waves = Vec::new();
    while !left.is_empty() {
        let pointed: BTreeSet<&String> = left
            .iter()
            .flat_map(|k| records[*k].values().filter(move |v| *v != *k))
            .filter(|v| left.contains(v))
            .collect();
        let (free, rest): (Vec<&String>, Vec<&String>) = left.iter().partition(|k| !pointed.contains(*k));
        if free.is_empty() {
            waves.push(rest);
            break;
        }
        waves.push(free);
        left = rest;
    }
    waves
}

/// `matrixId` for `moqui.math.Matrix`.
/// The field a record is deleted by: the first field of its primary key in entity/MathEntities.xml, its own id or
/// the record it belongs to (`transformationId` of an operand: all the operands of a transformation of the closure
/// are in it).
fn delete_field(entity: &str) -> String {
    math_ir::entity_meta::entity(entity).map_or_else(|| "id".into(), |e| e.pk[0].to_string())
}

fn ids_of(facade: &EntityFacade, entity: &str, field: &str, ids: &[String]) -> Result<Vec<String>, LibError> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let found = facade
        .find(entity)?
        .condition(Condition::is_in(field, ids.iter().map(Value::string).collect()))
        .use_cache(false)
        .list()?;
    Ok(found
        .iter()
        .filter_map(|v| v.get(field).and_then(Value::as_str).map(str::to_string))
        .collect())
}

/// What a persisting call writes: the translation (and, through `then`, the run record) in one transaction
/// (Language.md 11.3). The text's definitions and models already in the database are an error, unless `replace`,
/// which deletes the closure of each of its models first, but for their `MathModel` and `MathModelDef` records.
pub fn write_translation<T>(
    facade: &EntityFacade,
    conf: &crate::conf::MathConf,
    component_dir: &Path,
    src: &str,
    tr: &Translation,
    label: &str,
    replace: bool,
    used: &[(String, String)],
    then: impl FnOnce() -> Result<T, LibError>,
) -> Result<T, LibError> {
    let seed = seed_keys(component_dir)?;
    let (defs, models) = (&tr.defs, &tr.models);
    let tx = facade.default_transactions()?;
    tx.run(TransactionAttribute::UseOrBegin, Some(Duration::from_secs(conf.definition_write_seconds)), || {
        // a replace holds its own rows first, so a text that uses them waits for it (Language.md 11.11)
        if replace {
            let mut own: Vec<&String> = defs.iter().collect();
            own.sort();
            for def in own {
                facade
                    .find("moqui.math.MathModelDef")?
                    .condition(Condition::equals("mathModelDefId", Value::string(def)))
                    .for_update(true)
                    .use_cache(false)
                    .one()?;
            }
        }
        let own: Vec<(String, String)> = used.iter().filter(|(d, _)| !defs.contains(d)).cloned().collect();
        verify_used(facade, conf, component_dir, &own)?;
        let found_defs = ids_of(facade, "moqui.math.MathModelDef", "mathModelDefId", defs)?;
        let found_models = ids_of(facade, "moqui.math.MathModel", "mathModelId", models)?;
        if !replace && !(found_defs.is_empty() && found_models.is_empty()) {
            let mut there: Vec<String> = found_defs.iter().map(|d| format!("MathModelDef {d}")).collect();
            there.extend(found_models.iter().map(|m| format!("MathModel {m}")));
            return Err(fail(text!(
                "${records} already exists: use replace=true to replace it",
                records = there.join(", ")
            )));
        }
        if replace {
            let released: Vec<String> = facade
                .find("moqui.math.MathModelDef")?
                .condition(Condition::is_in("mathModelDefId", found_defs.iter().map(Value::string).collect()))
                .condition(Condition::is_in("releaseStatusId", conf.released_statuses.iter().map(Value::string).collect()))
                .use_cache(false)
                .list()?
                .iter()
                .filter_map(|v| v.get("mathModelDefId").and_then(Value::as_str).map(str::to_string))
                .collect();
            if !found_defs.is_empty() && !released.is_empty() {
                return Err(fail(text!(
                    "replace not possible: the definition ${definitions} is released; write the change as a definition with another name",
                    definitions = released.join(", ")
                )));
            }
            // a definition used by a model the text does not define stays as it is
            let users = facade
                .find("moqui.math.MathModel")?
                .condition(Condition::is_in(
                    "mathModelDefId",
                    found_defs.iter().map(Value::string).collect(),
                ))
                .use_cache(false)
                .list()?;
            let others: Vec<String> = users
                .iter()
                .filter_map(|v| v.get("mathModelId").and_then(Value::as_str))
                .filter(|m| !models.iter().any(|x| x == m))
                .map(|m| m.to_string())
                .collect();
            if !found_defs.is_empty() && !others.is_empty() {
                return Err(fail(text!(
                    "replace not possible: the definition ${definitions} is also used by MathModel ${models}, which the text does not define",
                    definitions = found_defs.join(", "),
                    models = others.join(", ")
                )));
            }
            let rewritten = MathIr::from_records(tr.records.iter().map(|r| (r.entity.clone(), r.attrs.clone())));
            // the records of a definition from the database stay (Language.md 11.4)
            let stored = MathIr::from_records(
                tr.stored_records.iter().flatten().map(|r| (r.entity.clone(), r.attrs.clone())),
            );
            delete_closures(conf, facade, &seed, &found_defs, &found_models, &rewritten, &stored)?;
        }
        moqui_core::entity::load_feed::load_entity_xml_text(
            facade,
            label,
            &tr.xml,
            &moqui_core::entity::load_feed::LoadOptions::default(),
        )?;
        // a copy of each definition's text to edit again, which nothing reads (Language.md 11.4)
        for def in &tr.defs {
            let location = format!("{}{def}.math", conf.definition_sources);
            facade.write_db_resource_noted(&location, src.as_bytes(), Some(&format!("da {label}")))?;
        }
        then()
    })
}

/// The indexing systems of the closures `all` that an array outside them names (Language.md 8.3, CS05), with their
/// axes, as (entity, key): a system is shared, and a `replace` deletes only what nothing else reads.
fn indexing_systems_named_outside(facade: &EntityFacade, all: &MathIr) -> Result<Vec<(String, String)>, LibError> {
    let Some(systems) = all.entities.get("moqui.math.CoordinateSystem") else { return Ok(Vec::new()) };
    let indexed: Vec<String> = systems
        .iter()
        .filter(|(_, a)| a.get("coordinateSystemTypeEnumId").map(String::as_str) == Some("CstIndexed"))
        .map(|(id, _)| id.clone())
        .collect();
    if indexed.is_empty() {
        return Ok(Vec::new());
    }
    let mut shared = BTreeSet::new();
    for (entity, key) in [("moqui.math.Vector", "vectorId"), ("moqui.math.Matrix", "matrixId"), ("moqui.math.Tensor", "tensorId")] {
        let own = all.entities.get(entity);
        let found = facade
            .find(entity)?
            .condition(Condition::is_in("coordinateSystemId", indexed.iter().map(Value::string).collect()))
            .use_cache(false)
            .list()?;
        for row in found.iter() {
            let text = |f: &str| row.get(f).and_then(Value::as_str).unwrap_or_default().to_string();
            if !own.is_some_and(|r| r.contains_key(&text(key))) {
                shared.insert(text("coordinateSystemId"));
            }
        }
    }
    let mut kept: Vec<(String, String)> =
        shared.iter().map(|cs| ("moqui.math.CoordinateSystem".to_string(), cs.clone())).collect();
    if let Some(axes) = all.entities.get("moqui.math.CoordinateSystemAxis") {
        kept.extend(
            axes.iter()
                .filter(|(_, a)| a.get("coordinateSystemId").is_some_and(|cs| shared.contains(cs)))
                .map(|(k, _)| ("moqui.math.CoordinateSystemAxis".to_string(), k.clone())),
        );
    }
    Ok(kept)
}

/// The coordinate systems of `frames` that have what no text writes (an origin, a parent, base vectors, a metric), as
/// (entity, key): they are not the text's to delete (Language.md 11.3).
fn frames_with_geometry(
    facade: &EntityFacade,
    frames: Option<&BTreeMap<String, Attrs>>,
) -> Result<Vec<(String, String)>, LibError> {
    let Some(frames) = frames else { return Ok(Vec::new()) };
    let ids: Vec<String> = frames.keys().cloned().collect();
    let mut kept: Vec<String> = frames
        .iter()
        .filter(|(_, a)| {
            ["originVectorId", "parentSystemId", "transformationToParentSystemId"]
                .iter()
                .any(|f| a.contains_key(*f))
        })
        .map(|(id, _)| id.clone())
        .collect();
    for entity in [
        "moqui.math.CoordinateSystemBaseVector",
        "moqui.math.CoordinateSystemMetric",
    ] {
        kept.extend(ids_of(facade, entity, "coordinateSystemId", &ids)?);
    }
    Ok(kept
        .into_iter()
        .map(|id| ("moqui.math.CoordinateSystem".to_string(), id))
        .collect())
}

/// Deletes the closure of each model, but for its `MathModel` and `MathModelDef` records and the enumerations and
/// coordinate systems that `rewritten`, the new translation, writes again (Language.md 11.3).
fn delete_closures(
    conf: &crate::conf::MathConf,
    facade: &EntityFacade,
    seed: &BTreeSet<(String, String)>,
    defs: &[String],
    models: &[String],
    rewritten: &MathIr,
    stored: &MathIr,
) -> Result<(), LibError> {
    let src = DbSource {
        facade,
        seed,
        batch: conf.query_batch_size,
    };
    // When an instance is rebound, its previous definition can still have other users.
    let mut protected = BTreeSet::new();
    let mut all = MathIr::new();
    for (m, is_def) in defs.iter().map(|d| (d, true)).chain(models.iter().map(|m| (m, false))) {
        let read = if is_def {
            owned_definition_closure(m, &src)
        } else {
            owned_closure(m, &src)
        };
        let Some(c) = read.map_err(LibError::new)? else {
            return Err(fail(text!("mathModelId ${id} not found", id = m)));
        };
        if !is_def
            && let Some(old) = &c.math_model_def_id
            && !defs.contains(old)
            && !stored
                .entities
                .get("moqui.math.MathModelDef")
                .is_some_and(|r| r.contains_key(old))
        {
            let Some(previous) = definition_closure(old, &src).map_err(LibError::new)? else {
                return Err(fail(text!(
                    "definition ${definition} not found: neither in the text nor in the database",
                    definition = old
                )));
            };
            if !previous.entities.contains_key("moqui.math.MathModelData") {
                return Err(fail(text!(
                    "definition ${definition} has no owned data links: reload the definition or migrate its links",
                    definition = old
                )));
            }
            for (e, rows) in previous.entities {
                protected.extend(rows.into_keys().map(|k| (e.clone(), k)));
            }
        }
        for (entity, recs) in c.entities {
            for (key, attrs) in recs {
                all.insert_record(entity.clone(), key, attrs);
            }
        }
    }
    protected.extend(frames_with_geometry(
        facade,
        all.entities.get("moqui.math.CoordinateSystem"),
    )?);
    protected.extend(indexing_systems_named_outside(facade, &all)?);
    for entity in DELETE_ORDER.iter().chain(["moqui.math.MathModelDefContent"].iter()) {
        let Some(recs) = all.entities.get(*entity) else {
            continue;
        };
        let field = delete_field(entity);
        let again = |k: &String| {
            protected.contains(&(entity.to_string(), k.clone()))
                || stored.entities.get(*entity).is_some_and(|r| r.contains_key(k))
                || (entity.starts_with("moqui.basic.Enumeration") || *entity == "moqui.math.CoordinateSystem")
                    && rewritten.entities.get(*entity).is_some_and(|r| r.contains_key(k))
        };
        for wave in dependents_first(recs) {
            let ids: BTreeSet<&String> = wave
                .iter()
                .filter(|k| !again(k))
                .filter_map(|k| recs[*k].get(&field))
                .collect();
            if ids.is_empty() {
                continue;
            }
            let deleted = facade.find(entity).and_then(|f| {
                f.condition(Condition::is_in(
                    field.as_str(),
                    ids.iter().map(|i| Value::string(*i)).collect(),
                ))
                .delete_all()
            });
            deleted.map_err(|e| {
                let ids: Vec<&str> = ids.iter().map(|i| i.as_str()).collect();
                fail(text!(
                    "replace not possible: ${entity} ${ids} cannot be deleted: ${problem}",
                    entity,
                    ids = ids.join(", "),
                    problem = e
                ))
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The order of deletion is the model's, not the XML's: the foreign keys of these entities make cycles
    /// (`Transformation.resultFunctionId` and `ApproximatedFunction.modeledTransformationId`). Checked against the
    /// XML (R6): a record is deleted before what its foreign keys point at, except a function, which a `replace`
    /// leaves (Language.md 11.3), and a content, whose enumerations are the seed's.
    #[test]
    fn the_order_of_deletion_follows_the_foreign_keys() {
        let order: Vec<&str> = DELETE_ORDER.iter().chain(["moqui.math.MathModelDefContent"].iter()).copied().collect();
        let mut against = Vec::new();
        for (i, a) in order.iter().enumerate() {
            for b in &order[..i] {
                for r in math_ir::entity_meta::entity(a).unwrap().relationships.iter() {
                    if r.kind == "one" && r.related == *b {
                        against.push(format!("{}.{}", a.rsplit('.').next().unwrap(), r.keys.unwrap()[0].0));
                    }
                }
            }
        }
        assert_eq!(
            against,
            [
                "ApproximatedFunction.modeledTransformationId",
                "ApproximatedFunction.sampleTensorId",
                "ApproximatedFunction.errorMatrixId",
                "MathModelDefContent.contentTypeEnumId",
                "MathModelDefContent.purposeEnumId",
            ]
        );
        assert_eq!(delete_field("moqui.math.TransformationOperand"), "transformationId");
        assert_eq!(delete_field("moqui.basic.EnumGroupMember"), "enumGroupEnumId");
        assert_eq!(delete_field("moqui.math.Matrix"), "matrixId");
    }
}
