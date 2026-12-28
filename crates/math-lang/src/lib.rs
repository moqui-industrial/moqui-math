//! `math-lang`: pure-Rust `.math` parser, type-checker, and Moqui seed XML translator.

// Lints of taste, left as they are: the number of arguments, the size of the errors and of the variants, written-out types.
#![allow(clippy::type_complexity, clippy::too_many_arguments, clippy::large_enum_variant, clippy::result_large_err, clippy::manual_map)]

pub mod ast;
pub mod catalog;
pub mod compose;
pub mod derivative;
pub mod diag;
pub mod emit;
pub mod forms;
pub mod ids;
pub mod lexer;
pub mod lower;
pub mod notation;
pub mod parser;
pub mod resolve;
pub mod types;
pub mod vocab;

pub use diag::{Diagnostic, Span};
pub use emit::SourceMap;
pub use lower::StoredDefinition;
pub use vocab::{ParamDef, Role, TransformationInfo, Vocabulary};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Options {
    pub data_root: Option<String>,
    /// The definitions the text's models name and the text does not have, as the database has them (Language.md
    /// 11.4).
    #[serde(default)]
    pub stored: Vec<StoredDefinition>,
    /// The limits of the expansion of components (Language.md 11.10).
    #[serde(default)]
    pub composition: compose::Limits,
    /// Which statuses of a component of the database are refused or warned of (Language.md 11.12).
    #[serde(default)]
    pub component_policy: compose::ComponentPolicy,
    /// The design patterns of the database the text names in a `uses`, each with the definitions that implement it
    /// now (Language.md 11.16).
    #[serde(default)]
    pub patterns: Vec<(String, Vec<StoredDefinition>)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Translation {
    pub xml: String,
    pub source_map: SourceMap,
    pub defs: Vec<String>,
    pub models: Vec<String>,
    /// The records of the definitions taken from the database (Language.md 11.4), with their source map: what the
    /// models of the text stand on, not to be written again.
    #[serde(default)]
    pub stored_xml: Vec<String>,
    #[serde(default)]
    pub stored_map: SourceMap,
    /// The records `xml` holds and those of `stored_xml`, with their final ids: what a run reads, without parsing
    /// the XML again.
    #[serde(skip)]
    pub records: Vec<emit::Record>,
    #[serde(skip)]
    pub stored_records: Vec<Vec<emit::Record>>,
    /// What the translation warns of without refusing the text (Language.md 11.12).
    #[serde(skip)]
    pub warnings: Vec<Diagnostic>,
}

/// The binary64 value of the whole number `n` when it holds `n` exactly, `None` otherwise (Language.md 2.3). The test
/// compares in the float range too: a cast back to `i128` saturates, so `i128::MAX`, which becomes 2¹²⁷, would compare
/// equal to itself without it.
pub fn exact_whole(n: i128) -> Option<f64> {
    let x = n as f64;
    // 2¹²⁷ is past `i128::MAX`: no `i128` is it
    (x < 170_141_183_460_469_231_731_687_303_715_884_105_728.0 && x as i128 == n).then_some(x)
}

/// The definitions the models of `src` name and `src` does not have (Language.md 11.4), the components its
/// definitions use and it does not have (11.11), and the operations their uses bind to formals that may be
/// definitions of the database (11.13); empty if it does not parse.
pub fn missing_definitions(src: &str, file: &str) -> Vec<String> {
    let (tokens, _) = lexer::lex(src, file);
    let (ast, _) = parser::parse(&tokens, file);
    // a definition of the text, or a model of the text that another model stands on (`model B ≔ A`)
    let have: Vec<&String> = ast
        .items
        .iter()
        .filter_map(|i| match i {
            ast::TopItem::Definition(d) => Some(&d.name),
            ast::TopItem::Model(m) => Some(&m.name),
            _ => None,
        })
        .collect();
    let mut out: Vec<String> = Vec::new();
    for i in &ast.items {
        if let ast::TopItem::Model(m) = i
            && !have.contains(&&m.target)
            && !out.contains(&m.target)
        {
            out.push(m.target.clone());
        }
        // a component a definition uses and the text does not have (Language.md 11.11)
        if let ast::TopItem::Definition(d) = i {
            let stmts: Vec<&ast::StmtAst> = d
                .body
                .iter()
                .flat_map(|b| match b {
                    ast::DefBodyItem::Section { stmts, .. } => stmts.iter().collect::<Vec<_>>(),
                    ast::DefBodyItem::Stmt(s) => vec![s],
                })
                .collect();
            {
                let add = |name: &String, out: &mut Vec<String>| {
                    if !have.contains(&name) && !out.contains(name) {
                        out.push(name.clone());
                    }
                };
                for s in &stmts {
                    if let ast::StmtAst::Uses { component, operations, .. } = s {
                        add(component, &mut out);
                        // `uses Residual(Linear) as r`: an operation that may be a definition (Language.md 11.13)
                        for op in operations {
                            add(op, &mut out);
                        }
                    }
                }
                // `r: F = Linear`, `r: F = Linear(x ↦ y)`: a value that names no symbol of the definition
                let declared = declared_names(&stmts);
                for s in &stmts {
                    if let ast::StmtAst::Bind { bindings, .. } = s {
                        for (_, e) in bindings {
                            match e {
                                ast::ExprAst::Ident { name, .. } if !declared.contains(name) && !name.contains('.') => add(name, &mut out),
                                ast::ExprAst::Call { callee, data_args, .. }
                                    if data_args.len() == 1 && data_args[0].name.is_some() && !declared.contains(callee) =>
                                {
                                    add(callee, &mut out)
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// The names a definition's statements declare or compute.
fn declared_names(stmts: &[&ast::StmtAst]) -> Vec<String> {
    let mut out = Vec::new();
    for s in stmts {
        match s {
            ast::StmtAst::Let { decls, .. } => {
                for d in decls {
                    match d {
                        ast::DeclAst::Domain { names, aliases, .. } => out.extend(names.iter().chain(aliases).cloned()),
                        ast::DeclAst::Value { name, .. } => out.push(name.clone()),
                        ast::DeclAst::Tuples { .. } => {}
                    }
                }
            }
            ast::StmtAst::LetBe { names, .. } => out.extend(names.iter().cloned()),
            ast::StmtAst::Define { lhs: ast::DefineLhs::Single(n), .. } => out.push(n.clone()),
            ast::StmtAst::Define { lhs: ast::DefineLhs::Multi(ns), .. } => out.extend(ns.iter().cloned()),
            ast::StmtAst::Define { lhs: ast::DefineLhs::Function { name, .. }, .. } => out.push(name.clone()),
            ast::StmtAst::Opaque { name, .. } => out.push(name.clone()),
            _ => {}
        }
    }
    out
}

/// The components the definitions of `src` use and `src` does not have (Language.md 11.11): those of
/// [`missing_definitions`] that no model of the text stands on.
pub fn missing_components(src: &str, file: &str) -> Vec<String> {
    let (tokens, _) = lexer::lex(src, file);
    let (ast, _) = parser::parse(&tokens, file);
    let targets: Vec<&String> = ast
        .items
        .iter()
        .filter_map(|i| match i {
            ast::TopItem::Model(m) => Some(&m.target),
            _ => None,
        })
        .collect();
    missing_definitions(src, file).into_iter().filter(|d| !targets.contains(&d)).collect()
}

/// Lexes, parses, and type-checks a `.math` source string.
pub fn check(src: &str, file: &str, vocab: &dyn Vocabulary) -> Vec<Diagnostic> {
    // the whole translation: a model is valid exactly when it translates (lowering finds errors too)
    translate(src, file, vocab, &Options::default()).err().unwrap_or_default()
}

/// Translates a `.math` source string into deterministic `entity-facade-xml`.
pub fn translate(
    src: &str,
    file: &str,
    vocab: &dyn Vocabulary,
    opts: &Options,
) -> Result<Translation, Vec<Diagnostic>> {
    let (tokens, mut diags) = lexer::lex(src, file);
    let (tokens, n_diags) = notation::read(tokens, src, file, vocab);
    diags.extend(n_diags);
    let (mut ast, p_diags) = parser::parse(&tokens, file);
    diags.extend(p_diags);
    // the definitions the text names and does not have, from the database: models' (11.4) and components' (11.11)
    let missing = missing_definitions(src, file);
    let mut stored: Vec<StoredDefinition> = opts.stored.iter().filter(|s| missing.contains(&s.def)).cloned().collect();
    // a design pattern in a use: the implementation that fits it takes its place (Language.md 11.16)
    let (p_diags, mut p_notes, chosen) = compose::patterns::choose(&mut ast, file, &opts.patterns, &opts.component_policy);
    diags.extend(p_diags);
    stored.extend(chosen.into_iter().filter(|c| !stored.iter().any(|s| s.def == c.def)).collect::<Vec<_>>());
    // the arrows composed in a definition become formulas before anything reads them (Language.md 11.14)
    diags.extend(compose::arrows::unfold(&mut ast, file));
    let unit_id = |u: &str| vocab.uom_by_abbreviation(&vocab::unit_abbreviation(u)).map_or_else(|| u.to_string(), |x| x.uom_id.clone());
    let (c_diags, mut warnings) = compose::expand(&mut ast, file, &opts.composition, &stored, &opts.component_policy, &unit_id);
    diags.extend(c_diags);
    p_notes.append(&mut warnings);
    let warnings = p_notes;
    diags.extend(notation::unfold(&mut ast, file));
    diags.extend(forms::resolve(&mut ast, file));
    diags.extend(derivative::resolve(&mut ast, file));
    diags.extend(resolve::check_file(&ast, file, vocab));
    if !diags.is_empty() {
        // one diagnostic of a code at one place: a second there is a consequence of the first (Language.md 6.2)
        let mut seen = std::collections::HashSet::new();
        diags.retain(|d| seen.insert((d.code, d.line, d.col)));
        return Err(diags);
    }
    let mut ir = lower::lower_file(&ast, file, vocab, &stored)?;
    let (mut stored_xml, mut stored_map, mut stored_records) = (Vec::new(), SourceMap::default(), Vec::new());
    for (_, records) in std::mem::take(&mut ir.stored) {
        let part = lower::IrFile {
            records,
            defs: Vec::new(),
            models: Vec::new(),
            stored: Vec::new(),
        };
        let (records, _) = emit::finalize(&part, file)?;
        // no place in a text: the record itself
        stored_map.entries.extend(part.records.iter().filter(|r| !r.id.contains('#')).map(|r| (r.id.clone(), r.id.clone())));
        stored_xml.push(emit::write_xml(&records));
        stored_records.push(records);
    }
    let (records, source_map) = emit::finalize(&ir, file)?;
    Ok(Translation {
        xml: emit::write_xml(&records),
        source_map,
        defs: ir.defs,
        models: ir.models,
        stored_xml,
        stored_map,
        records,
        stored_records,
        warnings,
    })
}

#[cfg(test)]
mod stored_tests;

#[cfg(test)]
mod axis_tests;

#[cfg(test)]
mod frame_tests;

#[cfg(test)]
mod tests {
    /// The saturating cast back to i128 makes i128::MAX look exact; it is not (Language.md 2.3).
    #[test]
    fn a_whole_number_is_exact_only_when_binary64_holds_it() {
        assert_eq!(super::exact_whole(i128::MAX), None);
        assert_eq!(super::exact_whole(i128::MIN), Some(-(2f64.powi(127))));
        assert_eq!(super::exact_whole((1 << 53) + 1), None);
        assert_eq!(super::exact_whole(1 << 53), Some(9_007_199_254_740_992.0));
        assert_eq!(super::exact_whole(-7), Some(-7.0));
    }

    use super::*;
    use crate::vocab::seed::SeedVocabulary;
    use std::fs;
    use std::path::PathBuf;

    fn component_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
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

    /// A unit in square brackets (Language.md 2.3): any `Uom` of the vocabulary, `in` and `min` too; the same records
    /// as the bare form; a bracket that holds a symbol or an expression is a parenthesis as before.
    #[test]
    fn a_unit_in_square_brackets_is_any_unit_of_the_vocabulary() {
        let vocab = SeedVocabulary::load_from_component_dir(&component_dir()).unwrap();
        let tr = |body: &str| translate(&format!("definition U : CFD, Analysis\n{body}\n"), "u.math", &vocab, &Options::default());
        let xml = |body: &str| tr(body).unwrap_or_else(|d| panic!("{body}: {d:?}")).xml;
        // the inch and the minute: names the bare form does not know, `in` and `min` words of the language
        let both = xml("  let x ∈ ℝ₊ [in]\n  let t ∈ ℝ₊ [min]\n  y ≔ 3 [in] + x");
        assert!(both.contains(r#"parameterUomId="LEN_in""#) && both.contains(r#"parameterUomId="TF_min""#), "{both}");
        // bracketed or bare: the same records
        assert_eq!(
            xml("  let h ∈ ℝ₊ [m]\n  let v ∈ ℝ₊ [m/s]\n  y ≔ 2 [m] + h"),
            xml("  let h ∈ ℝ₊ m\n  let v ∈ ℝ₊ m/s\n  y ≔ 2 m + h")
        );
        // a unit the vocabulary does not have
        let missing = tr("  let x ∈ ℝ₊ [km/h]\n  y ≔ x").unwrap_err();
        assert!(missing.iter().any(|d| d.code == "M008" && d.message.contains("km/h")), "{missing:?}");
        // a symbol in the brackets: the parenthesis of a printed formula, 2·x, as before
        let product = xml("  let x ∈ ℝ₊ m\n  y ≔ 2 [x] + x");
        assert_eq!(product, xml("  let x ∈ ℝ₊ m\n  y ≔ 2 · x + x"));
        // an expression in the brackets: a parenthesis
        assert_eq!(xml("  let x, a ∈ ℝ₊\n  y ≔ 2 [a + x]"), xml("  let x, a ∈ ℝ₊\n  y ≔ 2 (a + x)"));
    }

    /// Bounds that leave values are not M045 (Language.md 8.5): equal non-strict bounds, an integer inside, an
    /// unknown read through its index notation beside a declared name with its prefix.
    #[test]
    fn bounds_that_leave_values_are_accepted() {
        let vocab = SeedVocabulary::load_from_component_dir(&component_dir()).unwrap();
        for (head, objective) in [
            ("", "min_{x ∈ ℝ, 1 ≤ x ≤ 1}  4 (1 − x)"),
            ("", "min_{x ∈ ℤ, 1.2 ≤ x ≤ 2}  4 (1 − x)"),
            ("", "min_{x ∈ ℤ, 1 ≤ x < 2}  4 (1 − x)"),
            ("", "min_{x ∈ ℝ, 1 < x < 1.000001}  4 (1 − x)"),
            ("  let I be a set\n  let x_ref ∈ ℝ\n", "min_{x ∈ ℝ₊^I}  Σ_{i∈I} x_i + x_ref"),
        ] {
            let src = format!("definition Fine : LinearProgram, Optimisation\n{head}  {objective}\n");
            let diags = check(&src, "fine.math", &vocab);
            assert!(diags.iter().all(|d| d.code != "M045"), "{objective}: {diags:?}");
        }
        for (objective, told) in [
            ("min_{x ∈ ℤ, 1 < x < 2}  4 (1 − x)", "no integer between 1 and 2"),
            ("min_{x ∈ ℝ, 1 ≤ x < 1}  4 (1 − x)", "keep only 1"),
            ("min_{x ∈ 𝔹, 0.2 ≤ x ≤ 0.8}  4 (1 − x)", "no integer"),
        ] {
            let src = format!("definition Empty : LinearProgram, Optimisation\n  {objective}\n");
            let diags = check(&src, "empty.math", &vocab);
            assert!(diags.iter().any(|d| d.code == "M045" && d.to_string().contains(told)), "{objective}: {diags:?}");
        }
    }

    #[test]
    fn negative_corpus_matches_expected_diagnostics() {
        let dir = component_dir();
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let err_dir = dir.join("test/math/errors");
        let mut count = 0;
        for entry in fs::read_dir(&err_dir).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("math") {
                let src = fs::read_to_string(&p).unwrap();
                let fname = p.file_name().unwrap().to_string_lossy().to_string();
                let expected = fs::read_to_string(p.with_extension("expected.txt"))
                    .unwrap()
                    .trim()
                    .to_string();
                // every diagnostic, one per line: exactly the expected error and no other
                let diags = check(&src, &fname, &vocab);
                assert!(!diags.is_empty(), "{fname}: expected error `{expected}`, got none");
                let actual: Vec<String> = diags.iter().map(|d| d.to_string()).collect();
                assert_eq!(actual.join("\n"), expected, "{fname}: diagnostic mismatch");
                count += 1;
            }
        }
        // T2.4 and phase 2, section 1.5: at least 17 negative files
        assert!(count >= 17, "{count} negative files");
    }

    /// A seed file as a set of records in canonical form: entity plus sorted attributes. Order of
    /// records and attributes, and comments, do not count.
    fn canonical(xml: &str) -> std::collections::BTreeSet<String> {
        use quick_xml::Reader;
        use quick_xml::events::Event;
        let mut out = std::collections::BTreeSet::new();
        let mut reader = Reader::from_str(xml);
        let mut buf = Vec::new();
        loop {
            match reader.read_event_into(&mut buf).expect("well-formed XML") {
                Event::Empty(e) | Event::Start(e) => {
                    let name = e.name().as_ref().to_string();
                    if name == "entity-facade-xml" {
                        continue;
                    }
                    let mut attrs: Vec<String> = e
                        .attributes()
                        .flatten()
                        .map(|a| {
                            let v = a
                                .normalized_value(quick_xml::XmlVersion::Implicit1_0)
                                .expect("attribute")
                                .into_owned();
                            format!("{}={v:?}", a.key.as_ref())
                        })
                        .collect();
                    attrs.sort();
                    out.insert(format!("{name} {}", attrs.join(" ")));
                }
                Event::Eof => break,
                _ => {}
            }
            buf.clear();
        }
        out
    }

    /// Each positive corpus file translates to the records of its hand-written golden (Correzioni B).
    #[test]
    fn positive_corpus_matches_goldens() {
        let dir = component_dir();
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let math_dir = dir.join("test/math");
        let mut names: Vec<_> = fs::read_dir(&math_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("math"))
            .collect();
        names.sort();
        let only = std::env::var("GOLDEN").ok();
        let mut failures = Vec::new();
        for p in names {
            let fname = p.file_name().unwrap().to_string_lossy().to_string();
            if only.as_deref().is_some_and(|o| !fname.starts_with(o)) {
                continue;
            }
            let golden = p.with_extension("expected.xml");
            let expected = canonical(&fs::read_to_string(&golden).unwrap_or_else(|_| panic!("{fname}: no golden")));
            let src = fs::read_to_string(&p).unwrap();
            let actual = match translate(&src, &fname, &vocab, &Options::default()) {
                Ok(t) => canonical(&t.xml),
                Err(d) => {
                    failures.push(format!("{fname}: {d:?}"));
                    continue;
                }
            };
            if actual != expected {
                let missing: Vec<_> = expected.difference(&actual).collect();
                let extra: Vec<_> = actual.difference(&expected).collect();
                let mut msg = format!("{fname}: {} missing, {} unexpected", missing.len(), extra.len());
                for m in missing.iter().take(40) {
                    msg.push_str(&format!("\n  - {m}"));
                }
                for x in extra.iter().take(40) {
                    msg.push_str(&format!("\n  + {x}"));
                }
                failures.push(msg);
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// Fields that point to another record of the same file, which must come earlier (seed load
    /// order).
    const REFERENCES: &[(&str, &str)] = &[
        ("parentTransformationId", "moqui.math.Transformation"),
        ("operandTransformationId", "moqui.math.Transformation"),
        ("operandParameterId", "moqui.math.Parameter"),
        ("operandMatrixId", "moqui.math.Matrix"),
        ("operandVectorId", "moqui.math.Vector"),
        ("operandTensorId", "moqui.math.Tensor"),
        ("resultMatrixId", "moqui.math.Matrix"),
        ("resultVectorId", "moqui.math.Vector"),
        ("resultTensorId", "moqui.math.Tensor"),
        ("resultParameterId", "moqui.math.Parameter"),
        ("resultFunctionId", "moqui.math.ApproximatedFunction"),
        ("modeledTransformationId", "moqui.math.Transformation"),
        ("parentMatrixId", "moqui.math.Matrix"),
        ("parentVectorId", "moqui.math.Vector"),
        ("parentTensorId", "moqui.math.Tensor"),
        ("matrixId", "moqui.math.Matrix"),
        ("vectorId", "moqui.math.Vector"),
        ("tensorId", "moqui.math.Tensor"),
        ("transformationId", "moqui.math.Transformation"),
        ("parameterDefId", "moqui.math.ParameterDef"),
        ("mathModelDefId", "moqui.math.MathModelDef"),
        ("mathModelId", "moqui.math.MathModel"),
        ("mathModelDefContentId", "moqui.math.MathModelDefContent"),
        ("meshId", "moqui.math.Mesh"),
        ("meshGroupId", "moqui.math.MeshGroup"),
        ("graphId", "moqui.math.Graph"),
        ("graphVertexId", "moqui.math.GraphVertex"),
        ("enumTypeId", "moqui.basic.EnumerationType"),
        ("categoryId", "moqui.math.ct.Category"),
        ("functorId", "moqui.math.ct.Functor"),
        ("morphismId", "moqui.math.ct.Morphism"),
        ("componentMorphismId", "moqui.math.ct.Morphism"),
        ("sourceObjectId", "moqui.math.ct.CategoryObject"),
        ("targetObjectId", "moqui.math.ct.CategoryObject"),
        ("boundingBoxMinVectorId", "moqui.math.Vector"),
        ("boundingBoxMaxVectorId", "moqui.math.Vector"),
        ("leftMatrixId", "moqui.math.Matrix"),
        ("diagMatrixId", "moqui.math.Matrix"),
        ("rightMatrixId", "moqui.math.Matrix"),
        ("coreTensorId", "moqui.math.Tensor"),
        ("sourceTensorId", "moqui.math.Tensor"),
        ("factorMatrixId", "moqui.math.Matrix"),
        ("sourceCoordinateSystemId", "moqui.math.CoordinateSystem"),
        ("targetCoordinateSystemId", "moqui.math.CoordinateSystem"),
    ];

    /// The output is the same twice, and every record comes after the records it points to.
    #[test]
    fn output_is_deterministic_and_parents_come_first() {
        let dir = component_dir();
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        for entry in fs::read_dir(dir.join("test/math")).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("math") {
                continue;
            }
            let fname = p.file_name().unwrap().to_string_lossy().to_string();
            let src = fs::read_to_string(&p).unwrap();
            let mut ast = {
                let (tokens, _) = lexer::lex(&src, &fname);
                parser::parse(&tokens, &fname).0
            };
            forms::resolve(&mut ast, &fname);
            derivative::resolve(&mut ast, &fname);
            let ir = lower::lower_file(&ast, &fname, &vocab, &[]).unwrap();
            let again = lower::lower_file(&ast, &fname, &vocab, &[]).unwrap();
            let line = |r: &lower::IrRecord| format!("{} {:?}", r.entity, r.attrs);
            assert_eq!(
                ir.records.iter().map(line).collect::<Vec<_>>(),
                again.records.iter().map(line).collect::<Vec<_>>(),
                "{fname}: not deterministic"
            );
            // primary key field of each record -> position
            let pk = |r: &lower::IrRecord| r.attrs.first().map(|(_, v)| v.clone()).unwrap_or_default();
            let mut defined: std::collections::HashMap<(String, String), usize> = Default::default();
            for (i, r) in ir.records.iter().enumerate() {
                defined.entry((r.entity.clone(), pk(r))).or_insert(i);
            }
            for (i, r) in ir.records.iter().enumerate() {
                for (k, v) in r.attrs.iter().skip(1) {
                    let Some((_, target)) = REFERENCES.iter().find(|(f, _)| f == k) else {
                        continue;
                    };
                    if let Some(at) = defined.get(&(target.to_string(), v.clone())) {
                        assert!(
                            *at < i,
                            "{fname}: {} {k}={v} comes before the record it points to",
                            r.entity
                        );
                    }
                }
            }
        }
    }

    fn one_definition(body: &str) -> String {
        let dir = component_dir();
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let src = format!("definition Rel : LinearProgram, Optimisation\n{body}\n");
        translate(&src, "rel.math", &vocab, &Options::default())
            .unwrap_or_else(|d| panic!("{d:?}"))
            .xml
    }

    /// Each relation keeps its own enumeration (defect 3 of the corrections).
    #[test]
    fn relations_keep_their_own_enum() {
        for (op, enum_id) in [
            ("=", "TtEquality"),
            ("≤", "TtLessEqual"),
            ("≥", "TtGreaterEqual"),
            ("<", "TtLessThan"),
            (">", "TtGreaterThan"),
            ("≠", "TtNotEqual"),
        ] {
            let xml = one_definition(&format!("  max_{{x ∈ ℝ}}  x\n  s.t.\n    c:  x {op} 1"));
            assert!(
                xml.contains(&format!(
                    "transformationId=\"Rel_c\" symbol=\"c\" purposeEnumId=\"TpConstraint\" transformationTypeEnumId=\"{enum_id}\""
                )),
                "{op}: {xml}"
            );
        }
        let xml = one_definition("  max_{x ∈ ℝ}  x\n  s.t.\n    c:  0 ≤ x ≤ 1");
        assert!(xml.contains(
            "transformationId=\"Rel_c\" symbol=\"c\" purposeEnumId=\"TpConstraint\" transformationTypeEnumId=\"TtAnd\""
        ));
        assert!(xml.contains(
            "transformationId=\"Rel_c_Op_0\" parentTransformationId=\"Rel_c\" transformationTypeEnumId=\"TtLessEqual\""
        ));
    }

    /// `A ⪰ B` is `TtPsdGreaterEqual` with A on the left; `B ⪯ A` and `B <<= A` the same record with the operands
    /// swapped (Language.md 8.4).
    #[test]
    fn psd_relations_put_the_larger_side_left() {
        for c in ["c:  Y ⪰ X", "c:  X ⪯ Y", "c:  X <<= Y", "c:  Y >>= X"] {
            let xml = one_definition(&format!(
                "  let X ∈ ℝ^{{2×2}},  Y ∈ ℝ^{{2×2}}\n  min_{{t ∈ ℝ}}  t\n  s.t.\n    {c}"
            ));
            assert!(xml.contains("transformationTypeEnumId=\"TtPsdGreaterEqual\""), "{c}: {xml}");
            assert!(
                xml.contains("operandTypeEnumId=\"TotLeftMatrix\" operandMatrixId=\"Rel_Y\"")
                    && xml.contains("operandTypeEnumId=\"TotRightMatrix\" operandMatrixId=\"Rel_X\""),
                "{c}: {xml}"
            );
        }
    }

    /// The operands of a loss, their shapes and its reduction (Language.md 8.4).
    #[test]
    fn a_loss_compares_two_operands_of_its_shapes() {
        let vocab = SeedVocabulary::load_from_component_dir(&component_dir()).unwrap();
        let xml = |s: &str| translate(s, "loss.math", &vocab, &Options::default()).map(|t| t.xml);
        let got = |body: &str| xml(&format!("definition D : LinearAlgebra, Analysis\n  let N, C be sets\n  let a ∈ ℝ^{{4×1}},  b ∈ ℝ^4,  z ∈ ℝ^{{4×3}},  w ∈ ℝ^2\n  let s ∈ ℝ^{{N×C}},  k ∈ ℝ^N\n  {body}\n"));
        let ok = got("l ≔ cross_entropy(s, k; reduction = \"sum\")").unwrap();
        assert!(ok.contains("transformationTypeEnumId=\"TtLossCrossEntropy\"") && ok.contains("\"LrSum\""), "{ok}");
        // each term, one for each example: it adds to a vector over them
        got("l ≔ cross_entropy(s, k; reduction = \"none\") + k").unwrap();
        got("l ≔ cross_entropy(z, b) + mse_loss(b, b) + l1_loss(z, z)").unwrap();
        for (body, code, what) in [
            ("l ≔ mse_loss(a, b)", "M004", "shapes (4, 1) and (4) are not the same"),
            ("l ≔ cross_entropy(z, w)", "M004", "a target of shape (2) for scores of shape (4, 3)"),
            ("l ≔ cross_entropy(z, b; weights = w)", "M004", "weights of shape (2) for 3 classes"),
            ("l ≔ mse_loss(b)", "M024", "takes two operands"),
            ("l ≔ mse_loss(b, b; reduction = \"max\")", "M006", "\"mean\", \"sum\" or \"none\""),
            ("l ≔ mse_loss(b, b; label_smoothing = 0.1)", "M006", "label_smoothing"),
        ] {
            let d = got(body).unwrap_err();
            assert!(d.iter().any(|d| d.code == code && d.message.to_string().contains(what)), "{body}: {d:?}");
        }
    }

    /// A training (Language.md 8.14): the set of the examples is a link of the model, a start by name is the symbol of its
    /// component, the optimizer a setting; and what `over` refuses.
    #[test]
    fn a_training_names_its_examples_and_its_start() {
        let vocab = SeedVocabulary::load_from_component_dir(&component_dir()).unwrap();
        let src = |solved: &str, rest: &str| {
            format!(
                "definition Line : NonlinearProgram, Optimisation\n  let N, B, C be sets\n  let X ∈ ℝ^{{N×B}},  y ∈ ℝ^N,  w₀ ∈ ℝ^B\n  \
                 min_{{w ∈ ℝ^B, b ∈ ℝ}}  mean((X w + b − y) ⊙ (X w + b − y))\n\
                 model line ≔ Line solved by {solved}\n  starting from w = w₀\n{rest}"
            )
        };
        let xml = |s: &str| translate(s, "line.math", &vocab, &Options::default()).map(|t| t.xml);
        let training = "LibTorchTraining over N with LibTorchOptimizer = Sgd, EngineEpochs = 3";
        let got = xml(&src(training, "")).unwrap_or_else(|d| panic!("{d:?}"));
        assert!(got.contains("solvingMethodEnumId=\"MmsmLibTorchTraining\""), "{got}");
        assert!(got.contains("parameterDefId=\"LibTorchOptimizer\" mathModelId=\"line\" parameterEnumId=\"LtoSgd\""), "{got}");
        assert!(got.contains("dimensionIndex=\"0\" componentTypeEnumId=\"VctSymbolic\" symbolicValue=\"w₀\""), "{got}");
        // the examples are the training's: a copy solved by another method has none
        let copied = src("LibTorchTraining over N", "model direct ≔ line solved by QuasiNewton\n");
        let got = xml(&copied).unwrap_or_else(|d| panic!("{d:?}"));
        let links: Vec<&str> = got.lines().filter(|l| l.contains("MmdpTrainingData")).collect();
        assert!(links.len() == 1 && links[0].contains("mathModelId=\"line\"") && links[0].contains("indexEnumTypeId="), "{links:?}");
        for solved in [
            "QuasiNewton over N",
            "LibTorchTraining over w",
            "LibTorchTraining over C",
            "LibTorchTraining over B",
        ] {
            let d = xml(&src(solved, "")).unwrap_err();
            assert!(d.iter().any(|d| d.code == "M037"), "{solved}: {d:?}");
        }
        let d = xml(&src("LibTorchTraining over N with LibTorchOptimizer = Rms", "")).unwrap_err();
        assert!(d.iter().any(|d| d.code == "M029" && d.message.contains("Adam, AdamW, Sgd")), "{d:?}");
        // the schedule of the learning rate is a choice, its numbers are numbers within their bounds
        let scheduled = "LibTorchTraining over N with LibTorchLrSchedule = Cosine, LibTorchLrMin = 0.001, LibTorchLrStepSize = 2";
        let got = xml(&src(scheduled, "")).unwrap_or_else(|d| panic!("{d:?}"));
        assert!(got.contains("parameterDefId=\"LibTorchLrSchedule\" mathModelId=\"line\" parameterEnumId=\"LtsCosine\""), "{got}");
        let d = xml(&src("LibTorchTraining over N with LibTorchLrSchedule = Cyclic", "")).unwrap_err();
        assert!(
            d.iter().any(|d| d.code == "M029" && d.message.contains("Constant, Step, Exponential, Cosine, Plateau, OneCycle")),
            "{d:?}"
        );
        let d = xml(&src("LibTorchTraining over N with LibTorchLrPctStart = 1.5", "")).unwrap_err();
        assert!(d.iter().any(|d| d.code == "M029" && d.message.contains("above its maximum 1")), "{d:?}");
        let d = xml(&src("LibTorchTraining over N with LibTorchLrStepSize = 0", "")).unwrap_err();
        assert!(d.iter().any(|d| d.code == "M029" && d.message.contains("below its minimum 1")), "{d:?}");
    }

    /// `ẋ = …` is an equation on the time derivative of `x`; `starting from` gives the states in the order of the
    /// equations; `·` between scalars is a product (Language.md 8.4, 8.6).
    #[test]
    fn ode_equations_give_derivatives_and_ordered_initial_state() {
        let dir = component_dir();
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let src = "definition Osc : ODEs, Analysis\n  let k ∈ ℝ₊\n  let x, v ∈ ℝ\n  v̇ = −k · x\n  ẋ = v\n\
                   model osc ≔ Osc solved by OdeRungeKutta\n  where k = 4\n  starting from x = 1, v = 0.5\n";
        let xml = translate(src, "osc.math", &vocab, &Options::default()).unwrap_or_else(|d| panic!("{d:?}")).xml;
        assert!(xml.contains(
            "transformationId=\"Osc_equation_1_Op_0\" parentTransformationId=\"Osc_equation_1\" transformationTypeEnumId=\"TtTimeDerivative\""
        ), "{xml}");
        assert!(xml.contains("transformationId=\"Osc_equation_1_Op_0\" operandIndex=\"0\" operandTypeEnumId=\"TotSingle\" operandParameterId=\"Osc_v\""), "{xml}");
        // v first (its equation comes first), then x
        assert!(xml.contains("vectorComponentId=\"osc_InitialPoint_0\" vectorId=\"osc_InitialPoint\" dimensionIndex=\"0\" componentTypeEnumId=\"VctCanonical\" realValue=\"0.5\""), "{xml}");
        assert!(xml.contains("vectorComponentId=\"osc_InitialPoint_1\" vectorId=\"osc_InitialPoint\" dimensionIndex=\"1\" componentTypeEnumId=\"VctCanonical\" realValue=\"1\""), "{xml}");
        assert!(!xml.contains("TtVectorDot"), "{xml}");
    }

    /// A run of superscript digits is one exponent, and arithmetic of numbers is a number where a number is
    /// expected: `[0, 10¹¹]` is the interval up to 10^11 (it was 10^1^1, and a bound that was not a literal was lost).
    #[test]
    fn superscript_exponents_and_constant_bounds() {
        let dir = component_dir();
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let src = "definition R : ODEs, Analysis\n  let t ∈ [0, 10¹¹]\n  let u ∈ [−1/2, 3·10⁷]\n  let x ∈ ℝ\n  ẋ = −x\n\
                   model r ≔ R solved by OdeBdf\n  starting from x = 1\n";
        let xml = translate(src, "r.math", &vocab, &Options::default()).unwrap_or_else(|d| panic!("{d:?}")).xml;
        assert!(xml.contains("parameterCode=\"t\" parameterName=\"t\" minValue=\"0\" maxValue=\"100000000000\""), "{xml}");
        assert!(xml.contains("parameterCode=\"u\" parameterName=\"u\" minValue=\"-0.5\" maxValue=\"30000000\""), "{xml}");
    }

    /// A model on another model of the same text does not look for a definition in the database (Language.md 11.4):
    /// `cavity_flow.math` has `model CavityCoarse ≔ CavityTransient`.
    #[test]
    fn a_model_on_a_model_of_the_text_misses_no_definition() {
        let src = std::fs::read_to_string(component_dir().join("test/math/cavity_flow.math")).unwrap();
        assert!(missing_definitions(&src, "cavity_flow.math").is_empty());
        assert_eq!(missing_definitions("model b ≔ A\nmodel c ≔ b\n", "x.math"), vec!["A".to_string()]);
    }

    /// A named argument before the `;` of a call is an error, not a value dropped into a second `TotSingle`.
    #[test]
    fn a_named_argument_before_the_semicolon_is_an_error() {
        let dir = component_dir();
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let src = "definition E : DeepLearningModel, Inference\n  let x ∈ ℝ^{2×6×16}\n  p ≔ PE(x, maxTimescale = 100)\n\
                   model e ≔ E solved by Direct\n";
        let diags = translate(src, "e.math", &vocab, &Options::default()).expect_err("an error");
        assert!(diags.iter().any(|d| d.to_string().contains("M006") && d.to_string().contains("PE(…; maxTimescale = …)")), "{diags:?}");
        let ok = src.replace("PE(x, maxTimescale = 100)", "PE(x; maxTimescale = 100)");
        let xml = translate(&ok, "e.math", &vocab, &Options::default()).unwrap_or_else(|d| panic!("{d:?}")).xml;
        assert!(xml.contains("parameterDefId=\"PositionalEncodingMaxTimescale\" numericValue=\"100\""), "{xml}");
    }

    /// What `a ≔ f(x, …)` records has the shape of the result, not of the first operand (Language.md 8.4). The
    /// shapes are worked out by hand.
    #[test]
    fn a_computed_array_is_recorded_with_its_own_shape() {
        let cases = [
            ("interp(t, x, p)", "rows=\"3\" cols=\"2\""),
            ("interp(t, t, p)", "dimension=\"3\""),
            ("integrate(t, x)", "dimension=\"2\""),
            ("integrate(t, x, 0, 1)", "dimension=\"2\""),
            ("differentiate(t, x; order = 1)", "rows=\"5\" cols=\"2\""),
            ("smooth(t, x; window = 3)", "rows=\"5\" cols=\"2\""),
            ("interpolate(X; size = (16,), mode = \"linear\")", "shape=\"[2,3,16]\""),
            ("interpolate(X; scale_factor = 1.5)", "shape=\"[2,3,12]\""),
            ("grid_sample(I; grid = g)", "shape=\"[2,3,5,6]\""),
            ("unfold(I; kernel_size = 2)", "shape=\"[2,12,9]\""),
            ("fold(U; output_size = (4, 4), kernel_size = 2)", "shape=\"[2,3,4,4]\""),
            ("embedding_bag(J; weight = A)", "rows=\"7\" cols=\"3\""),
            ("cdist(A, B)", "rows=\"4\" cols=\"6\""),
            ("pdist(A)", "dimension=\"6\""),
            ("2 · A", "rows=\"4\" cols=\"3\""),
            ("A · 2", "rows=\"4\" cols=\"3\""),
            ("random(1; distribution = normal(A, 1))", "rows=\"4\" cols=\"3\""),
            ("random(1; distribution = binomial(1, t))", "dimension=\"5\""),
        ];
        for (text, shape) in cases {
            let xml = one_definition(&format!(
                "  let t ∈ ℝ^5,  x ∈ ℝ^{{5×2}},  p ∈ ℝ^3\n  let X ∈ ℝ^{{2×3×8}},  I ∈ ℝ^{{2×3×4×4}},  g ∈ ℝ^{{2×5×6×2}}\n  \
                 let U ∈ ℝ^{{2×12×9}},  J ∈ ℝ^{{7×2}},  A ∈ ℝ^{{4×3}},  B ∈ ℝ^{{6×3}}\n  out ≔ {text}"
            ));
            let line = xml.lines().find(|l| l.contains(" symbol=\"out\"") && !l.contains("Transformation ")).unwrap_or("no array");
            assert!(line.contains(shape), "{text}: {line}");
        }
    }

    /// An array declared by a `let` and computed by a `≔` is one output: one record, one link, with the unit of
    /// its `let` (Language.md 8.3).
    #[test]
    fn an_array_declared_then_computed_is_one_output() {
        for (decl, value, record, unit) in [
            ("let v ∈ ℝ^2", "A b", "<moqui.math.Vector vectorId=\"Rel_v\"", None),
            ("let v ∈ ℝ^2 m", "A b", "<moqui.math.Vector vectorId=\"Rel_v\"", Some("uomId=\"LEN_m\"")),
            ("let v ∈ ℝ^{2×2}", "A A", "<moqui.math.Matrix matrixId=\"Rel_v\"", None),
        ] {
            let xml = one_definition(&format!("  let A = [1 2; 3 4]\n  let b = (1, 1)\n  {decl}\n  v ≔ {value}"));
            let records = xml.lines().filter(|l| l.contains(record)).count();
            assert_eq!(records, 1, "{decl}: {xml}");
            let links: Vec<&str> = xml
                .lines()
                .filter(|l| l.contains("<moqui.math.MathModelData ") && !l.contains("MmdtTransformation"))
                .filter(|l| l.contains("Id=\"Rel_v\""))
                .collect();
            assert_eq!(links.len(), 1, "{decl}: {links:?}");
            assert!(links[0].contains("purposeEnumId=\"MmdpModelOutputs\""), "{decl}: {}", links[0]);
            if let Some(unit) = unit {
                assert!(links[0].contains(unit), "{decl}: {}", links[0]);
            }
        }
    }

    /// `F_{ij} ≔ …` and `F ≔ …` with free indices on the right define an array over the sets of those indices
    /// (Language.md 8.4).
    #[test]
    fn free_indices_are_the_axes_of_the_result() {
        let of = |line: &str| {
            format!(
                "definition D : LinearAlgebra, Analysis\n  let W, B, K be sets\n  let P ∈ ℝ^{{W×K}}\n  let G ∈ ℝ^{{K×B}}\n  let a ∈ ℝ^W\n  {line}\n"
            )
        };
        let vocab = SeedVocabulary::load_from_component_dir(&component_dir()).unwrap();
        let run = |line: &str| translate(&of(line), "d.math", &vocab, &Options::default());
        for (line, id, shape) in [
            ("F_{wb} ≔ Σ_{k∈K} P_{wk} G_{kb}", "D_F", "shape=\"[W,B]\""),
            ("F ≔ Σ_{k∈K} P_{wk} G_{kb}", "D_F", "shape=\"[W,B]\""),
            ("let F ∈ ℝ^{W×B}\n  F_{wb} ≔ Σ_{k∈K} P_{wk} G_{kb}", "D_F", "shape=\"[W,B]\""),
            ("s_w ≔ Σ_{k∈K} P_{wk}", "D_s", "shape=\"[W]\""),
            ("H_{wk} ≔ a_w P_{wk}", "D_H", "shape=\"[W,K]\""),
            ("H_{wk} ≔ a_w P_{wk}\n  u ≔ H† a", "D_H", "shape=\"[W,K]\""),
            ("H_w ≔ a_w (a_w + Σ_{k∈K} P_{wk} (P_{wk} − 1))", "D_H", "shape=\"[W]\""),
        ] {
            let xml = run(line).unwrap_or_else(|d| panic!("{line}: {d:?}")).xml;
            assert!(xml.contains(&format!("resultTensorId=\"{id}\"")), "{line}: {xml}");
            let tensors = xml.lines().filter(|l| l.contains(&format!("Tensor tensorId=\"{id}\""))).collect::<Vec<_>>();
            assert!(tensors.iter().all(|l| l.contains(shape)) && !tensors.is_empty(), "{line}: {tensors:?}");
            assert!(!xml.contains(&format!("parameterId=\"{id}\"")), "{line}: {xml}");
        }
        // a name with a subscript stays one, and a number stays a number
        let xml = run("a_max ≔ amax(a)\n  a_m ≔ mean(a)").unwrap_or_else(|d| panic!("{d:?}")).xml;
        assert!(xml.contains("resultParameterId=\"D_a_max\"") && xml.contains("resultParameterId=\"D_a_m\""), "{xml}");
        for (line, code, told) in [
            ("F_{bw} ≔ Σ_{k∈K} P_{wk} G_{kb}", "M017", "b, w"),
            ("let F ∈ ℝ^{W×B}\n  F_{wb} ≔ a_w", "M017", "w, b"),
            ("let F ∈ ℝ^{B×W}\n  F ≔ Σ_{k∈K} P_{wk} G_{kb}", "M004", "F"),
        ] {
            let errors = run(line).err().unwrap_or_else(|| panic!("{line}: no error"));
            assert!(errors.len() == 1 && errors[0].code == code && errors[0].to_string().contains(told), "{line}: {errors:?}");
        }
    }

    /// T2.5: every field that docs/Language.md sections 7–8 name in backticks (`numericValue`,
    /// `Parameter.numericValue`) exists in the entities of moqui-math or of the framework.
    #[test]
    fn language_doc_cites_only_existing_fields() {
        use quick_xml::Reader;
        use quick_xml::events::Event;
        let dir = component_dir();
        let mut entities: std::collections::HashSet<String> = Default::default();
        let mut fields: std::collections::HashSet<String> = Default::default();
        for f in [
            dir.join("entity/MathEntities.xml"),
            dir.join("../../base/framework/entity/BasicEntities.xml"),
        ] {
            let text = fs::read_to_string(&f).unwrap();
            let mut reader = Reader::from_str(&text);
            let mut buf = Vec::new();
            loop {
                match reader.read_event_into(&mut buf).unwrap() {
                    Event::Start(e) | Event::Empty(e) => {
                        let name = e.name().as_ref().to_string();
                        for a in e.attributes().flatten() {
                            let v = a
                                .normalized_value(quick_xml::XmlVersion::Implicit1_0)
                                .unwrap()
                                .into_owned();
                            match (name.as_str(), a.key.as_ref()) {
                                ("entity", "entity-name") | ("view-entity", "entity-name") => {
                                    entities.insert(v);
                                }
                                ("field", "name") | ("alias", "name") => {
                                    fields.insert(v);
                                }
                                _ => {}
                            }
                        }
                    }
                    Event::Eof => break,
                    _ => {}
                }
                buf.clear();
            }
        }
        let doc = fs::read_to_string(dir.join("docs/Language.md")).unwrap();
        let start = doc.find("## 7.").expect("section 7");
        let end = doc.find("## 9.").expect("section 9");
        let mut bad = Vec::new();
        for (i, chunk) in doc[start..end].split('`').enumerate() {
            // only a backticked identifier: `parameterUomId`, `Parameter.numericValue`
            if i % 2 == 0 || chunk.is_empty() || !chunk.chars().all(|c| c.is_ascii_alphanumeric() || c == '.') {
                continue;
            }
            // file names and transliterated ids (`calM` for 𝓜) are not fields
            if [".xml", ".math", ".npy", ".json"].iter().any(|x| chunk.ends_with(x))
                || (chunk.starts_with("cal") && chunk.len() == 4)
            {
                continue;
            }
            if let Some(full) = chunk.strip_prefix("moqui.") {
                // a full entity name: `moqui.math.Matrix`
                let e = full.rsplit('.').next().unwrap_or(full);
                if !entities.contains(e) {
                    bad.push(format!("entity `{chunk}`"));
                }
                continue;
            }
            let lower = |s: &str| s.starts_with(|c: char| c.is_ascii_lowercase());
            let upper = |s: &str| s.starts_with(|c: char| c.is_ascii_uppercase());
            match chunk.split_once('.') {
                // `Parameter.numericValue`
                Some((e, f)) if upper(e) && lower(f) && !f.contains('.') => {
                    if !entities.contains(e) {
                        bad.push(format!("entity `{chunk}`"));
                    }
                    if !fields.contains(f) {
                        bad.push(format!("field `{chunk}`"));
                    }
                }
                // `parameterUomId`
                None if lower(chunk) && chunk.chars().any(|c| c.is_ascii_uppercase()) && !fields.contains(chunk) => {
                    bad.push(format!("field `{chunk}`"));
                }
                _ => {}
            }
        }
        bad.sort();
        bad.dedup();
        assert!(
            bad.is_empty(),
            "Language.md 7–8 cites names that do not exist:\n{}",
            bad.join("\n")
        );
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
