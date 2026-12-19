//! Formulas written as a book prints them, each with a value worked out apart (`test/textbook/formulas.txt`). What a
//! formula may need besides itself is its declarations, and `≔` for the `=` that defines.

mod common;

use math_engines::{Inputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use std::path::Path;

fn run(body: &[&str], engine: &str, vocab: &SeedVocabulary) -> Result<Vec<f64>, String> {
    let (given, body): (Vec<&str>, Vec<&str>) = body.iter().partition(|l| l.starts_with("where "));
    let [body, given] = [body, given].map(|ls| ls.iter().map(|l| format!("  {l}\n")).collect::<String>());
    let method = if engine == "MmsmFaer" {
        "Direct"
    } else {
        "InteriorPoint"
    };
    let src = format!(
        "definition D \"a formula\" : LinearAlgebra, Analysis\n{body}\nmodel m ≔ D solved by {method}\n{given}"
    );
    let t = translate(&src, "t.math", vocab, &Options::default())
        .map_err(|d| d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("; "))?;
    let req = PlanRequest {
        outputs: vec!["r".into()],
        defaults: vocab.parameter_defaults().into_iter().collect(),
        choices: vocab.parameter_choices(),
        ..Default::default()
    };
    let ir = MathIr::from_seed_xml(&t.xml)?;
    common::structured(&ir)?;
    let registry = ProviderRegistry::with_builtin_pure_rust();
    let mut plan = registry
        .get(engine)
        .ok_or("no engine")?
        .compile(&ir, &req)
        .map_err(|e| e.to_string())?;
    let out = plan
        .execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
        .map_err(|e| e.to_string())?;
    Ok(out.tensors.get("r").ok_or("no r")?.data.clone())
}

#[test]
fn formulas_as_a_book_prints_them() {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vocab = SeedVocabulary::load_from_component_dir(&component).unwrap();
    let file = std::env::var("TEXTBOOK")
        .map(Into::into)
        .unwrap_or_else(|_| component.join("test/textbook/formulas.txt"));
    let text = std::fs::read_to_string(file).unwrap();
    let text: String = text
        .lines()
        .filter(|l| !l.starts_with('%'))
        .map(|l| format!("{l}\n"))
        .collect();
    let (mut ok, mut wrong) = (0, Vec::new());
    for case in text
        .split("\n#")
        .map(|c| c.trim_start_matches('#'))
        .filter(|c| !c.trim().is_empty())
    {
        let mut lines = case.lines();
        let head = lines.next().unwrap();
        let (name, want) = head.split_once(" | ").unwrap();
        let refused = want.strip_prefix("error ");
        let want: Vec<f64> = want.split_whitespace().filter_map(|v| v.parse().ok()).collect();
        let body: Vec<&str> = lines.filter(|l| !l.trim().is_empty()).collect();
        let engine = if body.iter().any(|l| l.starts_with("min_") || l.starts_with("max_")) {
            "MmsmClarabel"
        } else {
            "MmsmFaer"
        };
        let near = |got: &[f64]| {
            got.len() == want.len()
                && got
                    .iter()
                    .zip(&want)
                    .all(|(g, w)| (g - w).abs() <= 1e-6 * w.abs().max(1.0))
        };
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&body, engine, &vocab)));
        match found {
            Ok(Err(e)) if refused.is_some_and(|r| e.contains(r)) => ok += 1,
            Ok(Ok(got)) if refused.is_none() && near(&got) => ok += 1,
            Ok(Ok(got)) => wrong.push(format!("WRONG {name}: {got:?}, not {want:?}")),
            Ok(Err(e)) => wrong.push(format!("ERROR {name}: {e}")),
            Err(_) => wrong.push(format!("PANIC {name}")),
        }
    }
    assert!(ok + wrong.len() > 100, "the file of the formulas is not read");
    assert!(
        wrong.is_empty(),
        "{ok} right, {} not:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
