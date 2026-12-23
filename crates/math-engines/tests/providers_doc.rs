//! `docs/Providers.md` states each engine's operations; they are the engine's `capabilities()` (Correzioni D).

use math_engines::ProviderRegistry;
use std::collections::BTreeSet;
use std::path::Path;

/// The `Operations:` paragraph under `### \`<engine>\``, as a set of `Tt…` names; the name of an
/// engine there stands for its operations.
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
    let mut out = BTreeSet::new();
    for name in para.split('`').skip(1).step_by(2) {
        // "those of `MmsmReference`"
        match name.starts_with("Mmsm") {
            true => out.extend(documented(doc, name)?),
            false => drop(out.insert(name.to_string())),
        }
    }
    Some(out)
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

/// An operation without its `Enumeration` runs from text but cannot be stored: the foreign key of `Transformation`
/// refuses it.
#[test]
fn every_operation_of_an_engine_is_in_the_seed() {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let seed: String = ["entity/MathEntities.xml", "data/MathData.xml"]
        .iter()
        .map(|f| std::fs::read_to_string(component.join(f)).unwrap())
        .collect();
    let reg = ProviderRegistry::with_builtin_pure_rust();
    let missing: BTreeSet<&str> = reg
        .providers()
        .flat_map(|p| p.capabilities().iter().copied())
        .filter(|op| !seed.contains(&format!("enumId=\"{op}\"")))
        .collect();
    assert!(missing.is_empty(), "{missing:?}");
}

/// The value of `name` in an XML start tag.
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    tag.split_once(&format!(" {name}=\""))?.1.split('"').next()
}

/// A setting of an operation that no code reads would be ignored in silence, as `AttentionScale` once was: each
/// `ParameterDef` of the seed is named in the sources of the engines that run its operation.
#[test]
fn every_parameter_of_an_operation_is_read_by_the_engines_that_run_it() {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read = |paths: &[&str]| -> String {
        let text = |p: &&str| std::fs::read_to_string(component.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
        paths.iter().map(text).collect()
    };
    let seed = read(&["data/MathData.xml"]);
    let tags = |entity: &str| -> Vec<String> {
        let open = format!("<{entity} ");
        seed.split(&open)
            .skip(1)
            .map(|t| format!(" {}", t.split('>').next().unwrap_or(t)).replace('\n', " "))
            .collect()
    };
    // the class of an operation's parameters -> the operation
    let classes: std::collections::HashMap<String, String> = tags("moqui.basic.Enumeration")
        .iter()
        .filter_map(|t| {
            Some((
                attribute(t, "enumId")?.to_string(),
                attribute(t, "relatedEnumId")?.to_string(),
            ))
        })
        .filter(|(c, o)| c.starts_with("Pc") && o.starts_with("Tt"))
        .collect();
    assert!(classes.len() > 30, "{} classes", classes.len());
    let server = read(&[
        "crates/math-engines/src/eval.rs",
        "crates/math-engines/src/faer_provider.rs",
        "crates/math-engines/src/pumpkin_provider.rs",
        "crates/math-engines/src/ode_provider.rs",
    ]);
    let candle = read(&["crates/math-engines/src/candle_provider.rs"]);
    let worker = read(&["worker/src/libtorch.rs", "worker/src/onnx.rs"]);
    let mut unread = Vec::new();
    for def in tags("moqui.math.ParameterDef") {
        let (Some(id), Some(class)) = (attribute(&def, "parameterDefId"), attribute(&def, "classEnumId")) else {
            continue;
        };
        let Some(operation) = classes.get(class) else { continue };
        for (engines, source) in [("server", &server), ("candle", &candle), ("worker", &worker)] {
            if source.contains(&format!("\"{operation}\"")) && !source.contains(&format!("\"{id}\"")) {
                unread.push(format!("{id} of {operation}, {engines}"));
            }
        }
    }
    assert!(unread.is_empty(), "{unread:?}");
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
