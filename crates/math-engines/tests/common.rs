//! Shared by the engine tests: a `.math` text translated with the component's seed vocabulary.

use math_engines::check::structure;
use math_engines::model::ModelView;
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use std::path::Path;

#[allow(dead_code)]
pub fn ir_of(src: &str) -> MathIr {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vocab = SeedVocabulary::load_from_component_dir(&component).expect("seed vocabulary");
    let t = translate(src, "test.math", &vocab, &Options::default())
        .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
    let ir = MathIr::from_seed_xml(&t.xml).expect("seed xml");
    structured(&ir).unwrap_or_else(|e| panic!("{e}"));
    ir
}

/// What the server checks before it runs a model: without it a test on an engine passes where `run#MathModel` refuses.
pub fn structured(ir: &MathIr) -> Result<(), String> {
    for model in ir
        .entities
        .get("moqui.math.MathModel")
        .into_iter()
        .flat_map(|m| m.keys())
    {
        let view = ModelView::new(ir, Some(model)).map_err(|e| format!("{model}: {e}"))?;
        structure(&view).map_err(|e| format!("{model}: {e}"))?;
    }
    Ok(())
}

#[allow(dead_code)]
pub fn corpus(name: &str) -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/math").join(name))
        .expect("corpus file")
}
