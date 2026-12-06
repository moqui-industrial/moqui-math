//! Shared by the engine tests: a `.math` text translated with the component's seed vocabulary.

use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use std::path::Path;

pub fn ir_of(src: &str) -> MathIr {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vocab = SeedVocabulary::load_from_component_dir(&component).expect("seed vocabulary");
    let t = translate(src, "test.math", &vocab, &Options::default())
        .unwrap_or_else(|d| panic!("{}", d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("\n")));
    MathIr::from_seed_xml(&t.xml).expect("seed xml")
}

#[allow(dead_code)]
pub fn corpus(name: &str) -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/math").join(name))
        .expect("corpus file")
}
