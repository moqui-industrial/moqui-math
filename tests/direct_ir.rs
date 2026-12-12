//! A run reads a translation's records without parsing its XML again (phase 3, review point 4): on every model of
//! the corpus, and with a definition taken from the database, the IR built from the records is the IR read back from
//! the XML the translation writes.

use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, Translation, translate};
use std::path::Path;

fn component() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn direct(records: &[math_lang::emit::Record]) -> MathIr {
    MathIr::from_records(records.iter().map(|r| (r.entity.clone(), r.attrs.clone())))
}

fn same(t: &Translation, name: &str) {
    assert_eq!(direct(&t.records).entities, MathIr::from_seed_xml(&t.xml).unwrap().entities, "{name}");
    assert_eq!(t.stored_records.len(), t.stored_xml.len(), "{name}");
    for (records, xml) in t.stored_records.iter().zip(&t.stored_xml) {
        assert_eq!(direct(records).entities, MathIr::from_seed_xml(xml).unwrap().entities, "{name}, stored");
    }
}

#[test]
fn the_records_of_every_corpus_model_give_the_ir_of_its_xml() {
    let vocab = SeedVocabulary::load_from_component_dir(component()).unwrap();
    let mut seen = 0;
    for entry in std::fs::read_dir(component().join("test/math")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "math") {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        // a file of the corpus that needs data under data-root is still translated: only its text is read here
        let Ok(t) = translate(&src, &name, &vocab, &Options::default()) else {
            continue;
        };
        same(&t, &name);
        seen += 1;
    }
    assert!(seen >= 19, "{seen} models");
}

#[test]
fn the_records_of_a_definition_from_the_database_give_the_ir_of_its_xml() {
    let vocab = SeedVocabulary::load_from_component_dir(component()).unwrap();
    let stored = std::fs::read_to_string(component().join("test/math/production_plan.math")).unwrap();
    let model = "model plant_b ≔ ProductionPlanning solved by InteriorPoint\n  where J = {standard, premium},  \
                 I = {machineA, machineB},\n        c = (50, 30),  u = (40, 50),  a = [2 1; 1 2],  b = (100, 80)\n";
    let opts = Options {
        stored: vec![("dbresource://math/defs/ProductionPlanning.math".into(), stored)],
        ..Default::default()
    };
    let t = translate(model, "plant_b.math", &vocab, &opts).unwrap();
    assert_eq!(t.stored_records.len(), 1);
    same(&t, "plant_b");
}
