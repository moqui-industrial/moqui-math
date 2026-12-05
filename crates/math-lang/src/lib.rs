//! `math-lang`: pure-Rust `.math` parser, type-checker, and Moqui seed XML translator.

pub mod ast;
pub mod catalog;
pub mod diag;
pub mod emit;
pub mod ids;
pub mod lexer;
pub mod lower;
pub mod parser;
pub mod resolve;
pub mod types;
pub mod vocab;

pub use diag::{Diagnostic, Span};
pub use emit::SourceMap;
pub use vocab::{ParamDef, Role, TransformationInfo, Vocabulary};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Options {
    pub data_root: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Translation {
    pub xml: String,
    pub source_map: SourceMap,
    pub defs: Vec<String>,
    pub models: Vec<String>,
}

/// Lexes, parses, and type-checks a `.math` source string.
pub fn check(src: &str, file: &str, vocab: &dyn Vocabulary) -> Vec<Diagnostic> {
    let (tokens, mut diags) = lexer::lex(src, file);
    let (ast, p_diags) = parser::parse(&tokens, file);
    diags.extend(p_diags);
    diags.extend(resolve::check_file(&ast, file, vocab));
    diags
}

/// Translates a `.math` source string into deterministic `entity-facade-xml`.
pub fn translate(
    src: &str,
    file: &str,
    vocab: &dyn Vocabulary,
    _opts: &Options,
) -> Result<Translation, Vec<Diagnostic>> {
    let (tokens, mut diags) = lexer::lex(src, file);
    let (ast, p_diags) = parser::parse(&tokens, file);
    diags.extend(p_diags);
    diags.extend(resolve::check_file(&ast, file, vocab));
    if !diags.is_empty() {
        return Err(diags);
    }
    let ir = lower::lower_file(&ast, file, vocab)?;
    let (xml, source_map) = emit::emit_xml(&ir, file);
    Ok(Translation {
        xml,
        source_map,
        defs: ir.defs,
        models: ir.models,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vocab::seed::SeedVocabulary;
    use std::fs;
    use std::path::PathBuf;

    fn component_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
    }

    #[test]
    fn translates_all_positive_corpus_deterministically() {
        let dir = component_dir();
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let math_dir = dir.join("test/math");
        for entry in fs::read_dir(&math_dir).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("math") {
                let src = fs::read_to_string(&p).unwrap();
                let fname = p.file_name().unwrap().to_string_lossy().to_string();
                let t1 = translate(&src, &fname, &vocab, &Options::default())
                    .unwrap_or_else(|d| panic!("{fname} failed: {d:?}"));
                let t2 = translate(&src, &fname, &vocab, &Options::default()).unwrap();
                assert_eq!(t1.xml, t2.xml, "{fname} translation not deterministic");
                assert!(!t1.source_map.entries.is_empty(), "{fname} empty source_map");
            }
        }
    }

    #[test]
    fn negative_corpus_matches_expected_diagnostics() {
        let dir = component_dir();
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let err_dir = dir.join("test/math/errors");
        for entry in fs::read_dir(&err_dir).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("math") {
                let src = fs::read_to_string(&p).unwrap();
                let fname = p.file_name().unwrap().to_string_lossy().to_string();
                let expected = fs::read_to_string(p.with_extension("expected.txt"))
                    .unwrap()
                    .trim()
                    .to_string();
                let diags = check(&src, &fname, &vocab);
                assert!(!diags.is_empty(), "{fname}: expected error `{expected}`, got none");
                let actual = diags[0].to_string();
                assert_eq!(actual, expected, "{fname}: diagnostic mismatch");
            }
        }
    }

    #[test]
    #[ignore = "T3.8 performance benchmark: 10,000-line .math file in release < 1s"]
    fn bench_10k_lines_under_one_second() {
        let dir = component_dir();
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let mut src = String::from("definition BigModel : LinearAlgebra, Inference\n  let x ∈ ℝ^{2×2}\n");
        for i in 0..9998 {
            src.push_str(&format!("  y_{i} ≔ x\n"));
        }
        let start = std::time::Instant::now();
        let res = translate(&src, "bench10k.math", &vocab, &Options::default()).unwrap();
        let elapsed = start.elapsed();
        assert!(!res.xml.is_empty());
        assert!(elapsed.as_secs_f64() < 1.0, "took {:?}", elapsed);
    }
}
