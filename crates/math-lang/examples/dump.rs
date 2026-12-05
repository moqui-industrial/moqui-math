//! Prints the seed XML that `translate` produces for one `.math` file.
//! Usage: cargo run --example dump -- <file.math>

use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use std::path::Path;

fn main() {
    let path = std::env::args().nth(1).expect("usage: dump <file.math>");
    let src = std::fs::read_to_string(&path).expect("cannot read the .math file");
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vocab = SeedVocabulary::load_from_component_dir(&component).expect("seed vocabulary");
    let file = Path::new(&path).file_name().unwrap().to_string_lossy();
    match translate(&src, &file, &vocab, &Options::default()) {
        Ok(t) => print!("{}", t.xml),
        Err(diags) => {
            for d in diags {
                eprintln!("{}:{}:{} {} {}", d.file, d.line, d.col, d.code, d.message);
            }
            std::process::exit(1);
        }
    }
}
