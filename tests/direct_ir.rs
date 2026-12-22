//! A run reads a translation's records without parsing its XML again (phase 3, review point 4): on every model of
//! the corpus, and with a definition taken from the database, the IR built from the records is the IR read back from
//! the XML the translation writes.

use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, StoredDefinition, Translation, translate};
use std::path::Path;

fn component() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn direct(records: &[math_lang::emit::Record]) -> MathIr {
    MathIr::from_records(records.iter().map(|r| (r.entity.clone(), r.attrs.clone())))
}

fn same(t: &Translation, name: &str) {
    assert_eq!(
        direct(&t.records).entities,
        MathIr::from_seed_xml(&t.xml).unwrap().entities,
        "{name}"
    );
    assert_eq!(t.stored_records.len(), t.stored_xml.len(), "{name}");
    for (records, xml) in t.stored_records.iter().zip(&t.stored_xml) {
        assert_eq!(
            direct(records).entities,
            MathIr::from_seed_xml(xml).unwrap().entities,
            "{name}, stored"
        );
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

/// The definition of `ir`'s model `model`, as the server reads it from the database (Language.md 11.4).
fn stored(ir: &MathIr, model: &str) -> StoredDefinition {
    let def = ir.entities["moqui.math.MathModel"][model]["mathModelDefId"].clone();
    let closure = math_ir::closure::definition_closure(&def, ir).unwrap().unwrap();
    let records = closure
        .entities
        .into_iter()
        .flat_map(|(e, m)| m.into_values().map(move |a| (e.clone(), a)))
        .collect();
    StoredDefinition { def, records }
}

/// The records of a text whose definitions come from the database, with those of the definitions, as one IR.
fn both(t: &Translation) -> MathIr {
    MathIr::from_records(
        t.records
            .iter()
            .chain(t.stored_records.iter().flatten())
            .map(|r| (r.entity.clone(), r.attrs.clone())),
    )
}

/// The models of every file of the corpus, written again without their definition, which is read from the records of
/// the first of them: the same records, to the last field.
#[test]
fn a_model_on_a_definition_read_from_its_records_is_the_model_of_the_whole_text() {
    let vocab = SeedVocabulary::load_from_component_dir(component()).unwrap();
    let (mut seen, mut differ) = (0, Vec::new());
    for entry in std::fs::read_dir(component().join("test/math")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "math") {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let Ok(whole) = translate(&src, &name, &vocab, &Options::default()) else {
            continue;
        };
        if whole.models.is_empty() {
            continue;
        }
        let ir = direct(&whole.records);
        // the text from each `model` to the next definition
        let mut models = String::new();
        let mut inside = false;
        for line in src.lines() {
            if !line.starts_with([' ', '%']) && !line.is_empty() {
                inside = line.starts_with("model ");
            }
            if inside {
                models.push_str(line);
                models.push('\n');
            }
        }
        let mut definitions: Vec<StoredDefinition> = Vec::new();
        for m in &whole.models {
            let s = stored(&ir, m);
            if definitions.iter().all(|d| d.def != s.def) {
                definitions.push(s);
            }
        }
        let t = translate(
            &models,
            &name,
            &vocab,
            &Options {
                stored: definitions,
                ..Default::default()
            },
        )
        .unwrap_or_else(|d| panic!("{name}: {d:?}"));
        assert!(
            t.defs.is_empty() && !t.xml.contains("<moqui.math.Transformation "),
            "{name}"
        );
        let got = both(&t);
        for (entity, want) in &ir.entities {
            let none = Default::default();
            let have = got.entities.get(entity).unwrap_or(&none);
            for key in want.keys().chain(have.keys()) {
                if want.get(key) != have.get(key) {
                    differ.push(format!(
                        "{name} {entity} {key}: {:?} / {:?}",
                        want.get(key),
                        have.get(key)
                    ));
                }
            }
        }
        seen += 1;
    }
    assert!(
        differ.is_empty(),
        "{} differ:\n{}",
        differ.len(),
        differ[..differ.len().min(25)].join("\n")
    );
    assert!(seen >= 19, "{seen} files");
}

/// Another model of a definition from the database: the one the two in one text make, also when the records have ids
/// the translator did not make (Language.md 11.5).
#[test]
fn another_model_stands_on_a_definition_of_the_database() {
    let vocab = SeedVocabulary::load_from_component_dir(component()).unwrap();
    let text = std::fs::read_to_string(component().join("test/math/production_plan.math")).unwrap();
    let model = "model plant_b ≔ ProductionPlanning solved by InteriorPoint\n  where J = {standard, deluxe},  \
                 I = {machineA, machineB},\n        c = (50, 30),  u = (40, 50),  a = [2 1; 1 2],  b = (100, 80)\n";
    let first = direct(&translate(&text, "a.math", &vocab, &Options::default()).unwrap().records);
    let def = stored(&first, "production_plan");
    let t = translate(
        model,
        "plant_b.math",
        &vocab,
        &Options {
            stored: vec![def.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(t.models, ["plant_b"]);
    same(&t, "plant_b");
    // no record of the model the definition is read from
    assert!(!t.stored_xml[0].contains("production_plan"), "{}", t.stored_xml[0]);
    let alone = translate(
        &format!("{}{model}", text.split("model production_plan").next().unwrap()),
        "b.math",
        &vocab,
        &Options::default(),
    );
    let alone = direct(&alone.unwrap().records);
    let got = both(&t);
    for (entity, want) in &alone.entities {
        for (key, a) in want {
            assert_eq!(got.entities[entity].get(key), Some(a), "{entity} {key}");
        }
    }
    // other ids on the definition: the model points at them, with its own values
    let mut other = def;
    for (_, a) in &mut other.records {
        for (k, v) in a.iter_mut() {
            if (k.ends_with("Id") || k == "refPkPrimaryValue") && v.starts_with("ProductionPlanning_") {
                *v = v.replace("ProductionPlanning_", "Free.");
            }
        }
    }
    let free = translate(
        model,
        "plant_b.math",
        &vocab,
        &Options {
            stored: vec![other],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!free.xml.contains("ProductionPlanning_"), "{}", free.xml);
    assert!(free.xml.contains("parentTensorId=\"Free.c\""), "{}", free.xml);
    // without the definition the model stands on nothing
    assert!(translate(model, "plant_b.math", &vocab, &Options::default()).is_err());
}

#[test]
fn the_first_instance_needs_only_definition_records() {
    let vocab = SeedVocabulary::load_from_component_dir(component()).unwrap();
    let text = std::fs::read_to_string(component().join("test/math/production_plan.math")).unwrap();
    let (definition, rest) = text.split_once("model production_plan").unwrap();
    let tr = translate(definition, "definition.math", &vocab, &Options::default()).unwrap();
    assert!(tr.models.is_empty());
    let ir = direct(&tr.records);
    let id = "ProductionPlanning";
    let c = math_ir::closure::definition_closure(id, &ir).unwrap().unwrap();
    assert_eq!(c.entities, ir.entities);
    let records = c
        .entities
        .into_iter()
        .flat_map(|(e, m)| m.into_values().map(move |a| (e.clone(), a)))
        .collect();
    let options = Options {
        stored: vec![StoredDefinition {
            def: id.into(),
            records,
        }],
        ..Default::default()
    };
    for name in ["z_first", "a_second"] {
        let model = format!("model {name}{rest}");
        let got = translate(&model, "model.math", &vocab, &options).unwrap();
        let whole = translate(
            &format!("{definition}{model}"),
            "both.math",
            &vocab,
            &Options::default(),
        )
        .unwrap();
        assert_eq!(both(&got).entities, direct(&whole.records).entities);
    }
}
