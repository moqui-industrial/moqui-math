//! `docs/Providers.md` states each engine's operations; they are the engine's `capabilities()` (Correzioni D).

use math_engines::ProviderRegistry;
use std::collections::BTreeSet;
use std::path::Path;

/// The `Operations:` paragraph under `### \`<engine>\``, as a set of `Tt…` names.
fn documented(doc: &str, engine: &str) -> Option<BTreeSet<String>> {
    let heading = format!("### `{engine}`");
    let section = doc.split(&heading).nth(1)?;
    let section = section
        .split("\n### ")
        .next()
        .unwrap_or(section)
        .split("\n## ")
        .next()
        .unwrap_or(section);
    // the paragraph that starts with `Operations:`, up to the next blank line
    let start = section.find("\nOperations:")?;
    let para = section[start + 1..].split("\n\n").next()?;
    Some(para.split('`').skip(1).step_by(2).map(str::to_string).collect())
}

#[test]
fn every_engine_documents_exactly_its_capabilities() {
    let doc = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/Providers.md")).unwrap();
    let reg = ProviderRegistry::with_builtin_pure_rust();
    let mut problems = Vec::new();
    for p in reg.providers() {
        let code: BTreeSet<String> = p.capabilities().iter().map(|s| s.to_string()).collect();
        match documented(&doc, p.engine()) {
            None => problems.push(format!(
                "{}: no section with `Operations:` in docs/Providers.md",
                p.engine()
            )),
            Some(d) if d != code => problems.push(format!(
                "{}: only in the code {:?}, only in the document {:?}",
                p.engine(),
                code.difference(&d).collect::<Vec<_>>(),
                d.difference(&code).collect::<Vec<_>>()
            )),
            Some(_) => {}
        }
    }
    // and no section for an engine that is not registered (the worker's engines have their own test)
    let server = doc.split("\n## Worker engines").next().unwrap_or(&doc);
    for heading in server
        .lines()
        .filter_map(|l| l.strip_prefix("### `"))
        .filter_map(|l| l.split('`').next())
    {
        if heading.starts_with("Mmsm") && reg.get(heading).is_none() {
            problems.push(format!("{heading}: documented but not registered"));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
#[ignore]
fn print_capabilities() {
    for p in ProviderRegistry::with_builtin_pure_rust().providers() {
        println!(
            "{}: {}",
            p.engine(),
            p.capabilities()
                .iter()
                .map(|c| format!("`{c}`"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
}
