//! Generates the structural metadata of the entities math-ir writes, from their XML definitions: the component's
//! entity/MathEntities.xml and meta/BasicEntities.xml, the four `moqui.basic` entities copied from the framework
//! (docs/MetadataReusePlan.md §6). Each entity gets its primary key, its fields with their type, default and
//! not-null, and its relationships with the key map resolved as the entity facade resolves it. An `extend-entity`
//! of these files is applied; one in another component is not: the integrated server reads those from its entity
//! facade. The mathematical rules (what a record owns, the operand contracts) stay in Rust.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use quick_xml::events::{BytesStart, Event};
use quick_xml::reader::Reader;

#[derive(Default)]
struct Field {
    name: String,
    kind: String,
    is_pk: bool,
    default: Option<String>,
    not_null: bool,
}

struct Relationship {
    kind: String,
    title: Option<String>,
    related: String,
    keys: Vec<(String, Option<String>)>,
}

#[derive(Default)]
struct Entity {
    fields: Vec<Field>,
    relationships: Vec<Relationship>,
}

fn attr(e: &BytesStart, name: &str) -> Option<String> {
    e.try_get_attribute(name)
        .ok()
        .flatten()
        .map(|a| a.normalized_value(quick_xml::XmlVersion::Implicit1_0).map(|v| v.into_owned()).unwrap_or_default())
}

fn read(path: &Path, entities: &mut BTreeMap<String, Entity>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut reader = Reader::from_str(&text);
    let mut current: Option<String> = None;
    let mut extending = false;
    loop {
        let event = reader.read_event().unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (e, empty) = match &event {
            Event::Start(e) => (e, false),
            Event::Empty(e) => (e, true),
            Event::End(e) => {
                if matches!(e.name().as_ref(), "entity" | "extend-entity") {
                    current = None;
                }
                continue;
            }
            Event::Eof => break,
            _ => continue,
        };
        match e.name().as_ref() {
            tag @ ("entity" | "extend-entity") => {
                let name = format!(
                    "{}.{}",
                    attr(e, "package").expect("package"),
                    attr(e, "entity-name").expect("entity-name")
                );
                extending = tag == "extend-entity";
                if extending {
                    assert!(entities.contains_key(&name), "{}: extend-entity of {name}, not defined before", path.display());
                } else {
                    assert!(!entities.contains_key(&name), "{}: {name} defined twice", path.display());
                    entities.insert(name.clone(), Entity::default());
                }
                current = (!empty).then_some(name);
            }
            "field" => {
                let Some(name) = &current else { continue };
                let entity = entities.get_mut(name).unwrap();
                let field = Field {
                    name: attr(e, "name").expect("field name"),
                    kind: attr(e, "type").expect("field type"),
                    is_pk: attr(e, "is-pk").as_deref() == Some("true"),
                    default: attr(e, "default"),
                    not_null: attr(e, "not-null").as_deref() == Some("true"),
                };
                match entity.fields.iter_mut().find(|f| f.name == field.name) {
                    // an extend-entity may redefine a field: the last definition counts, as in the entity facade
                    Some(old) if extending => *old = field,
                    Some(_) => panic!("{}: {name}.{} defined twice", path.display(), field.name),
                    None => entity.fields.push(field),
                }
            }
            "relationship" => {
                let Some(name) = &current else { continue };
                entities.get_mut(name).unwrap().relationships.push(Relationship {
                    kind: attr(e, "type").expect("relationship type"),
                    title: attr(e, "title"),
                    related: attr(e, "related").expect("related"),
                    keys: Vec::new(),
                });
            }
            "key-map" => {
                let Some(name) = &current else { continue };
                let rel = entities.get_mut(name).unwrap().relationships.last_mut().expect("key-map outside a relationship");
                rel.keys.push((attr(e, "field-name").expect("field-name"), attr(e, "related")));
            }
            _ => {}
        }
    }
}

fn pk(entity: &Entity) -> Vec<&str> {
    entity.fields.iter().filter(|f| f.is_pk).map(|f| f.name.as_str()).collect()
}

/// The key map of a relationship as the entity facade resolves it (MR Moqui's `moqui_db::model::expand_key_map`,
/// Java's `getRelationshipExpandedKeyMapInternal`): no `key-map` on a `one` relationship maps the related primary key
/// by the same names; one `key-map` without `related` maps to the related single primary key on a `one`
/// relationship, otherwise to the same name; with several, a `related` that is not a related field falls back to the
/// related single primary key on a `one` relationship. The test `the_effective_definitions_extend_the_base_one` of
/// the component compares them with the entity facade's.
fn keys(rel: &Relationship, entities: &BTreeMap<String, Entity>) -> Option<Vec<(String, String)>> {
    let related = entities.get(&rel.related)?;
    let pks = pk(related);
    let one = rel.kind.starts_with("one");
    let one_pk = match pks.as_slice() {
        [pk] if one => Some(pk.to_string()),
        _ => None,
    };
    Some(match rel.keys.as_slice() {
        [] if one => pks.iter().map(|k| (k.to_string(), k.to_string())).collect(),
        [(field, to)] => {
            let to = to.clone().filter(|t| !t.is_empty()).or_else(|| one_pk.clone()).unwrap_or_else(|| field.clone());
            vec![(field.clone(), to)]
        }
        maps => maps
            .iter()
            .map(|(field, to)| {
                let mut to = to.clone().filter(|t| !t.is_empty()).unwrap_or_else(|| field.clone());
                if let Some(pk) = one_pk.as_ref().filter(|_| !related.fields.iter().any(|f| f.name == to)) {
                    to = pk.clone();
                }
                (field.clone(), to)
            })
            .collect(),
    })
}

fn lit(s: &str) -> String {
    format!("{s:?}")
}

fn opt(s: &Option<String>) -> String {
    s.as_deref().map_or("None".into(), |v| format!("Some({v:?})"))
}

fn main() {
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let sources = [dir.join("meta/BasicEntities.xml"), dir.join("../../entity/MathEntities.xml")];
    let mut entities = BTreeMap::new();
    for path in &sources {
        println!("cargo:rerun-if-changed={}", path.display());
        read(path, &mut entities);
    }
    let mut out = String::from("// Generated by build.rs from meta/BasicEntities.xml and entity/MathEntities.xml: do not edit.\n\n");
    writeln!(out, "pub static ENTITIES: &[Entity] = &[").unwrap();
    for (name, entity) in &entities {
        writeln!(out, "    Entity {{ name: {}, pk: &[{}], fields: &[", lit(name), pk(entity).iter().map(|k| lit(k)).collect::<Vec<_>>().join(", ")).unwrap();
        for f in &entity.fields {
            writeln!(
                out,
                "        Field {{ name: {}, kind: {}, is_pk: {}, default: {}, not_null: {} }},",
                lit(&f.name),
                lit(&f.kind),
                f.is_pk,
                opt(&f.default),
                f.not_null
            )
            .unwrap();
        }
        writeln!(out, "    ], relationships: &[").unwrap();
        for r in &entity.relationships {
            // a relationship to an entity of another component (moqui.basic.StatusFlow, mantle.…) keeps its name but
            // no key map: math-ir writes no record of those
            let keys = keys(r, &entities)
                .map(|k| format!("Some(&[{}])", k.iter().map(|(a, b)| format!("({}, {})", lit(a), lit(b))).collect::<Vec<_>>().join(", ")))
                .unwrap_or_else(|| "None".into());
            writeln!(
                out,
                "        Relationship {{ kind: {}, title: {}, related: {}, keys: {keys} }},",
                lit(&r.kind),
                opt(&r.title),
                lit(&r.related)
            )
            .unwrap();
        }
        writeln!(out, "    ] }},").unwrap();
    }
    writeln!(out, "];").unwrap();
    let path = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("entity_meta.rs");
    std::fs::write(path, out).unwrap();
}
