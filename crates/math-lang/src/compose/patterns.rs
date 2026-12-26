//! A design pattern in a use (Language.md 11.16): `uses PatternResidualBlock(Linear) as r` names a pattern of the
//! catalog; of the implementations the database gives for it, the one that fits the use takes its place, before the
//! expansion reads the use. None, or more than one, is `M042` with their names.

use super::{ComponentPolicy, body_stmts, interface, release_status};
use crate::StoredDefinition;
use crate::ast::{DeclAst, DefBodyItem, FileAst, StmtAst, TopItem};
use crate::diag::{Diagnostic, codes};
use math_text::text;
use std::collections::BTreeSet;

/// What a candidate offers a use: its inputs and sets, and its formals in their order.
struct Ports {
    inputs: BTreeSet<String>,
    formals: Vec<String>,
}

fn ports(st: &StoredDefinition) -> Ports {
    let body = interface(st);
    let (mut inputs, mut computed, mut formals) = (BTreeSet::new(), BTreeSet::new(), Vec::new());
    for s in &body {
        match s {
            StmtAst::Let { decls, .. } => {
                for d in decls {
                    if let DeclAst::Domain { names, aliases, .. } = d {
                        inputs.extend(names.iter().cloned());
                        inputs.extend(aliases.iter().cloned());
                    }
                }
            }
            StmtAst::LetBe { names, .. } => inputs.extend(names.iter().cloned()),
            StmtAst::Opaque { name, formal: true, .. } => formals.push(name.clone()),
            StmtAst::Stored { outputs, .. } => computed.extend(outputs.iter().map(|(n, _)| n.clone())),
            _ => {}
        }
    }
    inputs.retain(|n| !computed.contains(n));
    Ports { inputs, formals }
}

/// The names a use binds: `x` of `o: x = …`, and `F` of `o: F.W = …`; for occurrences over a set, those of every
/// binding of the family.
fn bound(stmts: &[StmtAst], occurrences: &[String], over: bool) -> BTreeSet<String> {
    let family: Vec<String> = if over {
        occurrences.iter().map(|o| o.split('_').next().unwrap_or(o).to_string() + "_").collect()
    } else {
        Vec::new()
    };
    let mut out = BTreeSet::new();
    for s in stmts {
        if let StmtAst::Bind { occurrence, bindings, .. } = s
            && (occurrences.contains(occurrence) || family.iter().any(|f| occurrence.starts_with(f.as_str())))
        {
            out.extend(bindings.iter().map(|(n, _)| n.split('.').next().unwrap_or(n).to_string()));
        }
    }
    out
}

/// Chooses, for each use of a pattern of `patterns`, the implementation that fits it, and writes its name in the use.
/// Returns the errors, the notes of what was chosen, and the implementations chosen, for the expansion.
pub(crate) fn choose(
    ast: &mut FileAst,
    file: &str,
    patterns: &[(String, Vec<StoredDefinition>)],
    policy: &ComponentPolicy,
) -> (Vec<Diagnostic>, Vec<Diagnostic>, Vec<StoredDefinition>) {
    let (mut errors, mut notes, mut chosen) = (Vec::new(), Vec::new(), Vec::<StoredDefinition>::new());
    if patterns.is_empty() {
        return (errors, notes, chosen);
    }
    let texts: BTreeSet<String> = ast
        .items
        .iter()
        .filter_map(|i| match i {
            TopItem::Definition(d) => Some(d.name.clone()),
            _ => None,
        })
        .collect();
    for item in ast.items.iter_mut() {
        let TopItem::Definition(def) = item else { continue };
        let stmts: Vec<StmtAst> = body_stmts(&def.body).cloned().collect();
        let all = def.body.iter_mut().flat_map(|b| match b {
            DefBodyItem::Section { stmts, .. } => stmts.iter_mut().collect::<Vec<_>>(),
            DefBodyItem::Stmt(s) => vec![s],
        });
        for s in all {
            let StmtAst::Uses {
                component,
                occurrences,
                over,
                operations,
                span,
            } = s
            else {
                continue;
            };
            if texts.contains(component.as_str()) {
                continue;
            }
            let Some((pattern, candidates)) = patterns.iter().find(|(p, _)| p == component) else { continue };
            let names = bound(&stmts, occurrences, over.is_some());
            let mut fits: Vec<&StoredDefinition> = candidates
                .iter()
                .filter(|st| {
                    let refused = release_status(st).is_some_and(|s| policy.refused.iter().any(|r| *r == s));
                    let p = ports(st);
                    !refused && p.formals.len() == operations.len() && names.iter().all(|n| p.inputs.contains(n) || p.formals.contains(n))
                })
                .collect();
            fits.sort_by(|a, b| a.def.cmp(&b.def));
            match fits.as_slice() {
                [one] => {
                    notes.push(Diagnostic::new(
                        codes::PATTERN_CHOSEN,
                        file,
                        *span,
                        text!("`${pattern}` is realized by `${implementation}`, the implementation that fits this use (Language.md 11.16)", pattern = pattern.as_str(), implementation = one.def.as_str()),
                    ));
                    if !chosen.iter().any(|c| c.def == one.def) {
                        chosen.push((*one).clone());
                    }
                    *component = one.def.clone();
                }
                [] if candidates.is_empty() => errors.push(Diagnostic::new(
                    codes::PATTERN,
                    file,
                    *span,
                    text!("`${pattern}` is a design pattern with no implementation: a use names a definition that implements it (Language.md 11.16)", pattern = pattern.as_str()),
                )),
                [] => {
                    let mut all: Vec<&str> = candidates.iter().map(|c| c.def.as_str()).collect();
                    all.sort();
                    errors.push(Diagnostic::new(
                        codes::PATTERN,
                        file,
                        *span,
                        text!("no implementation of the design pattern `${pattern}` fits this use (its operations and the names it binds): ${implementations} (Language.md 11.16)", pattern = pattern.as_str(), implementations = all.join(", ")),
                    ));
                }
                many => {
                    let names: Vec<&str> = many.iter().map(|c| c.def.as_str()).collect();
                    errors.push(Diagnostic::new(
                        codes::PATTERN,
                        file,
                        *span,
                        text!("more than one implementation of the design pattern `${pattern}` fits this use: ${implementations}; name the one wanted (Language.md 11.16)", pattern = pattern.as_str(), implementations = names.join(", ")),
                    ));
                }
            }
        }
    }
    (errors, notes, chosen)
}
