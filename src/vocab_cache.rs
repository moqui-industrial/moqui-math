//! The vocabulary of the server, read from the database (Language.md 8.0): the `Enumeration`, `EnumGroupMember`,
//! `ParameterDef` and `Uom` rows the translator knows, through the entity cache, so that a row written by another
//! component or by a user is known at the next translation, without a restart, and a row deleted is no longer known.
//! The seed files give only the order of the rows they hold, which the database does not keep; the rows themselves
//! come from the database.

use crate::conf::MathConf;
use math_lang::vocab::seed::{SeedVocabulary, seed_rows};
use moqui_core::context::ExecutionContext;
use moqui_core::entity::{Condition, EntityFacade};
use moqui_lib::error::Error as LibError;
use moqui_lib::object::{Value, to_plain_string};
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::OnceLock;

type Row = (String, HashMap<String, String>);

/// The rows of the seed files, read once: their order by (entity, key), and the enumeration types they hold.
struct SeedOrder {
    index: HashMap<(String, String), usize>,
    enum_types: BTreeSet<String>,
}

static SEED_ORDER: OnceLock<Result<SeedOrder, String>> = OnceLock::new();

fn seed_order(component_dir: &Path) -> Result<&'static SeedOrder, LibError> {
    SEED_ORDER
        .get_or_init(|| {
            let rows = seed_rows(component_dir)?;
            let mut index = HashMap::new();
            let mut enum_types = BTreeSet::new();
            for (at, (entity, attrs)) in rows.iter().enumerate() {
                index.entry((entity.clone(), key(entity, attrs))).or_insert(at);
                if entity == "moqui.basic.Enumeration"
                    && let Some(t) = attrs.get("enumTypeId")
                {
                    enum_types.insert(t.clone());
                }
            }
            Ok(SeedOrder { index, enum_types })
        })
        .as_ref()
        .map_err(|e| LibError::new(e.clone()))
}

/// The key of a vocabulary row, as its entity's primary key.
fn key(entity: &str, attrs: &HashMap<String, String>) -> String {
    let field = |f: &str| attrs.get(f).cloned().unwrap_or_default();
    match entity {
        "moqui.basic.Enumeration" => field("enumId"),
        "moqui.basic.EnumGroupMember" => format!("{}|{}", field("enumGroupEnumId"), field("enumId")),
        "moqui.math.ParameterDef" => field("parameterDefId"),
        _ => field("uomId"),
    }
}

/// The rows of `entity` that satisfy `condition`, through the entity cache.
fn rows(facade: &EntityFacade, entity: &str, condition: Option<Condition>) -> Result<Vec<Row>, LibError> {
    let mut find = facade.find(entity).map_err(|e| LibError::new(format!("{entity}: {e}")))?.use_cache(true);
    if let Some(c) = condition {
        find = find.condition(c);
    }
    let found = find.list().map_err(|e| LibError::new(format!("{entity}: {e}")))?;
    Ok(found
        .into_values()
        .into_iter()
        .map(|v| {
            let attrs = v
                .fields()
                .iter()
                .filter(|(_, x)| !matches!(x, Value::Null))
                .map(|(k, x)| (k.to_string(), to_plain_string(x)))
                .collect();
            (entity.to_string(), attrs)
        })
        .collect())
}

/// An `IN` condition, by chunks the database accepts.
fn rows_in(facade: &EntityFacade, entity: &str, field: &str, values: &BTreeSet<String>) -> Result<Vec<Row>, LibError> {
    let values: Vec<&String> = values.iter().collect();
    let mut out = Vec::new();
    for chunk in values.chunks(500) {
        out.extend(rows(facade, entity, Some(Condition::is_in(field, chunk.iter().map(|v| Value::string(*v)).collect())))?);
    }
    Ok(out)
}

/// The vocabulary rows of the database, in the order of the seed files for the rows they hold and after them, by
/// `sequenceNum` and key, the others. Read are: every `ParameterDef` and `Uom`; the `Enumeration`s of the types of the
/// seed, of `UomType` and of the types of the `defaultEnumId`s of the `ParameterDef`s; the `EnumGroupMember`s of the
/// groups among those enumerations. The other enumerations of the database are not read.
pub fn database_rows(facade: &EntityFacade, component_dir: &Path) -> Result<Vec<Row>, LibError> {
    let order = seed_order(component_dir)?;
    let param_defs = rows(facade, "moqui.math.ParameterDef", None)?;
    let defaults: BTreeSet<String> =
        param_defs.iter().filter_map(|(_, a)| a.get("defaultEnumId").cloned()).collect();
    let mut types = order.enum_types.clone();
    types.insert("UomType".to_string());
    for (_, a) in rows_in(facade, "moqui.basic.Enumeration", "enumId", &defaults)? {
        types.extend(a.get("enumTypeId").cloned());
    }
    let enums = rows_in(facade, "moqui.basic.Enumeration", "enumTypeId", &types)?;
    let groups: BTreeSet<String> = enums.iter().filter_map(|(_, a)| a.get("enumId").cloned()).collect();
    let members = rows_in(facade, "moqui.basic.EnumGroupMember", "enumGroupEnumId", &groups)?;
    let uoms = rows(facade, "moqui.basic.Uom", None)?;
    let mut all: Vec<Row> = enums.into_iter().chain(members).chain(param_defs).chain(uoms).collect();
    all.sort_by_cached_key(|(entity, attrs)| {
        let k = key(entity, attrs);
        match order.index.get(&(entity.clone(), k.clone())) {
            Some(at) => (0, *at, String::new(), 0, k),
            None => {
                let seq = attrs.get("sequenceNum").and_then(|s| s.parse::<i64>().ok()).unwrap_or(i64::MAX);
                (1, 0, entity.clone(), seq, k)
            }
        }
    });
    Ok(all)
}

/// The vocabulary of a translation or a run on the server: the rows of the database ([`database_rows`]) and the
/// solving methods of `MoquiConf.xml` (Language.md 8.0, 8.6).
pub fn database_vocabulary(ec: &ExecutionContext, conf: &MathConf) -> Result<SeedVocabulary, LibError> {
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let rows = database_rows(&facade, &crate::services::component_dir(ec))?;
    let mut vocab = SeedVocabulary::from_rows(rows.iter().map(|(e, a)| (e.as_str(), a)));
    vocab.configure_methods(&conf.default_method, &conf.method_engine);
    Ok(vocab)
}

/// Whether two field values are the same: equal texts, or equal numbers (the database gives `1.0E-8` for `1e-8`).
fn same_value(a: &str, b: &str) -> bool {
    a == b || matches!((a.trim().parse::<f64>(), b.trim().parse::<f64>()), (Ok(x), Ok(y)) if x == y)
}

/// What differs between the vocabulary of the database and that of the seed files (Language.md 8.0): a row of the files
/// missing in the database or with another value of a field, and whether the vocabulary made of the database rows the
/// files hold, in the order of the database vocabulary, answers as the vocabulary of the files. Empty: the same.
pub fn differences_with_files(ec: &ExecutionContext, conf: &MathConf) -> Result<Vec<String>, LibError> {
    let _authz = ec.disable_authz();
    let facade = ec.factory().entity().ok_or_else(|| LibError::new("no entity facade"))?;
    let dir = crate::services::component_dir(ec);
    let files = seed_rows(&dir).map_err(LibError::new)?;
    let database = database_rows(&facade, &dir)?;
    let by_key: HashMap<(String, String), &HashMap<String, String>> =
        database.iter().map(|(e, a)| ((e.clone(), key(e, a)), a)).collect();
    let mut out = Vec::new();
    // a row the files hold twice: the later one is the one loaded, by the database and by the files alike
    let mut last: HashMap<(String, String), &HashMap<String, String>> = HashMap::new();
    for (entity, attrs) in &files {
        let k = (entity.clone(), key(entity, attrs));
        if let Some(before) = last.insert(k.clone(), attrs)
            && before != attrs
        {
            out.push(format!("{} {}: held twice in the files, with other values", k.0, k.1));
        }
    }
    let mut keys: Vec<&(String, String)> = last.keys().collect();
    keys.sort();
    for k in keys {
        let attrs = last[k];
        match by_key.get(k) {
            None => out.push(format!("{} {}: not in the database", k.0, k.1)),
            Some(db) => {
                let mut fields: Vec<&String> = attrs.keys().collect();
                fields.sort();
                for f in fields {
                    let (want, got) = (&attrs[f], db.get(f).map(String::as_str).unwrap_or(""));
                    if !same_value(want, got) {
                        out.push(format!("{} {}: {f} is {got:?} in the database, {want:?} in the files", k.0, k.1));
                    }
                }
            }
        }
    }
    let held: std::collections::HashSet<(String, String)> = last.keys().cloned().collect();
    let kept: Vec<&Row> = database.iter().filter(|(e, a)| held.contains(&(e.clone(), key(e, a)))).collect();
    let mut from_db = SeedVocabulary::from_rows(kept.iter().map(|(e, a)| (e.as_str(), a)));
    from_db.configure_methods(&conf.default_method, &conf.method_engine);
    let mut from_files = SeedVocabulary::from_rows(files.iter().map(|(e, a)| (e.as_str(), a)));
    from_files.configure_methods(&conf.default_method, &conf.method_engine);
    if out.is_empty() && from_db.canonical() != from_files.canonical() {
        out.push("the vocabulary of the database rows the files hold does not answer as that of the files".to_string());
    }
    Ok(out)
}
