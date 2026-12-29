//! R6 (docs/MetadataReusePlan.md §6): the structural metadata that math-ir generates from entity/MathEntities.xml and
//! meta/BasicEntities.xml, the base schema the standalone tools see, against the effective definitions the server's
//! entity facade loads, with MR Moqui's own reader, from the framework and every component. The effective ones may
//! only add: fields and relationships of an `extend-entity` of another component (mantle-compliance, moqui-device,
//! mr-mantle), which the base schema leaves out on purpose. Every base primary key, field and resolved key map must be
//! the same.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use math_ir::entity_meta::ENTITIES;
use moqui_db::model::{EntityModel, entity_definition_paths};
use moqui_lib::node::MNode;

fn components() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn effective_model() -> EntityModel {
    let framework = components().join("base/framework");
    let conf = MNode::parse_file(framework.join("conf/MoquiDefaultConf.xml")).expect("MoquiDefaultConf.xml");
    let mut paths = entity_definition_paths(&framework.join("entity")).expect("framework entities");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(components())
        .unwrap()
        .flatten()
        .flat_map(|group| std::fs::read_dir(group.path()).into_iter().flatten().flatten())
        .map(|c| c.path().join("entity"))
        .filter(|d| d.is_dir() && !d.starts_with(&framework))
        .collect();
    dirs.sort();
    for dir in dirs {
        paths.extend(entity_definition_paths(&dir).expect("component entities"));
    }
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    EntityModel::load_paths(&conf, &refs).expect("the entity model")
}

#[test]
fn the_effective_definitions_extend_the_base_one() {
    let model = effective_model();
    let mut added = BTreeSet::new();
    for base in ENTITIES {
        let eff = model.entity_full(base.name).unwrap_or_else(|| panic!("{} is not in the effective model", base.name));
        assert_eq!(eff.pk_field_names(), base.pk, "{}: primary key", base.name);
        for f in base.fields {
            let e = eff.field(f.name).unwrap_or_else(|| panic!("{}.{}", base.name, f.name));
            assert_eq!(
                (e.field_type.as_str(), e.is_pk, e.default_value.as_deref(), e.not_null),
                (f.kind, f.is_pk, f.default, f.not_null),
                "{}.{}",
                base.name,
                f.name
            );
        }
        for name in eff.field_names() {
            if base.field(name).is_none() {
                added.insert(format!("{}.{name}", base.name));
            }
        }
        for r in base.relationships {
            let found = eff.relationships.iter().find(|e| {
                e.relationship_type == r.kind && e.title.as_deref() == r.title && e.related == r.related
            });
            let found = found.unwrap_or_else(|| panic!("{}: relationship {:?} {}", base.name, r.title, r.related));
            if let Some(keys) = r.keys {
                let pairs: Vec<(&str, &str)> = found.key_pairs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
                assert_eq!(pairs, keys, "{}: key map of {:?} {}", base.name, r.title, r.related);
            }
        }
    }
    // the extensions of other components, which only the integrated server sees
    for f in ["moqui.math.GraphVertex.agreementItemSeqId", "moqui.basic.Enumeration.thruDate"] {
        assert!(added.contains(f), "{f} of an extend-entity of another component: {added:?}");
    }
}

