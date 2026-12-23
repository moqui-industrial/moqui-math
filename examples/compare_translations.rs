//! The final cross-check with a second LLM (phase 3): Codex writes, from Language.md and the seed only, the records
//! of each model of the corpus as `<name>.xml`; this program translates `test/math/<name>.math` with the translator
//! and compares the two in canonical form (`MathIr::canonical_json`), record by record.
//!
//!     cargo run --example compare_translations -- <directory of Codex's XML files> [<directory of the .math files>]
//!
//! The `.math` files are those of `test/math` unless a second directory is given.
//!
//! For each file it prints `same`, or the records only one side has and the fields that differ. Exit 1 when one
//! file differs.

use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

type Records = BTreeMap<String, BTreeMap<String, BTreeMap<String, String>>>;

fn canonical(ir: &MathIr) -> Records {
    serde_json::from_str(&ir.canonical_json()).expect("canonical json")
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: compare_translations <directory of Codex's XML files>");
    let component = Path::new(env!("CARGO_MANIFEST_DIR"));
    let vocab = SeedVocabulary::load_from_component_dir(component).expect("seed vocabulary");
    let sources = std::env::args().nth(2).map(std::path::PathBuf::from).unwrap_or_else(|| component.join("test/math"));
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "xml"))
        .collect();
    files.sort();
    let mut differing = 0;
    for path in files {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let source = sources.join(format!("{name}.math"));
        let Ok(src) = std::fs::read_to_string(&source) else {
            println!("{name}: no {name}.math in {}", sources.display());
            differing += 1;
            continue;
        };
        let ours = match translate(&src, &format!("{name}.math"), &vocab, &Options::default()) {
            Ok(t) => MathIr::from_seed_xml(&t.xml).expect("our xml"),
            Err(d) => {
                println!("{name}: the translator refuses it: {}", d[0].message);
                differing += 1;
                continue;
            }
        };
        let theirs = match MathIr::from_seed_xml(&std::fs::read_to_string(&path).expect("codex xml")) {
            Ok(ir) => ir,
            Err(e) => {
                println!("{name}: Codex's XML cannot be read: {e}");
                differing += 1;
                continue;
            }
        };
        let (a, b) = (canonical(&ours), canonical(&theirs));
        if a == b {
            println!("{name}: same");
            continue;
        }
        differing += 1;
        println!("{name}: different");
        let entities: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
        let empty = BTreeMap::new();
        for entity in entities {
            let (ra, rb) = (a.get(entity).unwrap_or(&empty), b.get(entity).unwrap_or(&empty));
            for key in ra.keys().chain(rb.keys()).collect::<BTreeSet<_>>() {
                match (ra.get(key), rb.get(key)) {
                    (Some(_), None) => println!("  only ours:  {entity} {key}"),
                    (None, Some(_)) => println!("  only Codex: {entity} {key}"),
                    (Some(x), Some(y)) if x != y => {
                        for field in x.keys().chain(y.keys()).collect::<BTreeSet<_>>() {
                            if x.get(field) != y.get(field) {
                                println!(
                                    "  {entity} {key} {field}: ours {:?}, Codex {:?}",
                                    x.get(field),
                                    y.get(field)
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    std::process::exit(i32::from(differing > 0));
}
