//! Occurrences over a set (Language.md 11.10, 4b): `uses D as o_ℓ, ℓ ∈ L` and `o_ℓ: x = e, ℓ ∈ K` written out as
//! the occurrences `o_m` of each member `m` of `L` and their bindings, before the expansion.

use super::*;

/// The members of a set the definition declares, or why its occurrences cannot be ordered.
fn members_of(stmts: &[&StmtAst]) -> HashMap<String, Result<Vec<i64>, Text>> {
    let mut out = HashMap::new();
    for s in stmts {
        match s {
            StmtAst::Let { decls, .. } => {
                for d in decls {
                    let DeclAst::Value { name, expr, .. } = d else { continue };
                    let found = match expr {
                        ExprAst::Tuple { items, .. } | ExprAst::OrderedLit { items, .. } => {
                            let whole: Option<Vec<i64>> = items
                                .iter()
                                .map(|i| match i {
                                    ExprAst::Number { value, unit: None, .. } if value.fract() == 0.0 => Some(*value as i64),
                                    _ => None,
                                })
                                .collect();
                            match whole {
                                Some(m) if m.windows(2).all(|w| w[0] < w[1]) => Ok(m),
                                _ => Err(text!("the members of `${set}` are not whole numbers that increase", set = name)),
                            }
                        }
                        ExprAst::SetLit { .. } => Err(text!("`${set}` has no order: write it `(…)`", set = name)),
                        _ => Err(text!("`${set}` is not a set", set = name)),
                    };
                    out.insert(name.clone(), found);
                }
            }
            StmtAst::LetBe { names, kind, .. } if kind.contains("set") => {
                for n in names {
                    out.insert(n.clone(), Err(text!("`${set}` has no members in the definition", set = n)));
                }
            }
            _ => {}
        }
    }
    out
}

/// The members of `K`: `L`, or `L ∖ {a, b}` with members of `L`; with the name of `L`.
fn members_over(k: &ExprAst, sets: &HashMap<String, Result<Vec<i64>, Text>>) -> Result<(String, Vec<i64>), Text> {
    let of = |name: &str| -> Result<Vec<i64>, Text> {
        sets.get(name).cloned().unwrap_or_else(|| Err(text!("`${set}` is not a set of the definition", set = name)))
    };
    match k {
        ExprAst::Ident { name, .. } => Ok((name.clone(), of(name)?)),
        ExprAst::Binary { op: BinOp::SetDiff, left, right, .. } => {
            let (name, all) = members_over(left, sets)?;
            let ExprAst::SetLit { items, .. } = right.as_ref() else {
                return Err(text!("write the members left out of `${set}` as `{a, b}`", set = name));
            };
            let mut out = all.clone();
            for i in items {
                let m = match i {
                    ExprAst::Number { value, .. } if value.fract() == 0.0 => *value as i64,
                    _ => return Err(text!("write the members left out of `${set}` as `{a, b}`", set = name)),
                };
                if !all.contains(&m) {
                    return Err(text!("${member} is not a member of `${set}`", member = m.to_string(), set = name));
                }
                out.retain(|x| *x != m);
            }
            Ok((name, out))
        }
        _ => Err(text!("write the members as `L` or `L ∖ {a, b}`")),
    }
}

/// The name with the member `m` in place of the index `i`: `o_ℓ.y`, `o_{ℓ−1}.y`; the member it names, if any.
fn with_member(name: &str, i: &str, m: i64) -> (String, Option<i64>) {
    let (occ, rest) = match name.find('.') {
        Some(d) => (&name[..d], &name[d..]),
        None => (name, ""),
    };
    if let Some(p) = occ.strip_suffix(&format!("_{i}")) {
        return (format!("{p}_{m}{rest}"), Some(m));
    }
    if let Some(start) = occ.find("_{")
        && occ.ends_with('}')
    {
        let inner: String = occ[start + 2..occ.len() - 1].chars().filter(|c| !c.is_whitespace()).collect();
        if let Some(off) = inner.strip_prefix(i) {
            let off = off.replace('−', "-");
            let k = if off.is_empty() { Some(0) } else { off.strip_prefix('+').unwrap_or(&off).parse::<i64>().ok() };
            if let Some(k) = k {
                let n = m + k;
                return (format!("{}_{n}{rest}", &occ[..start]), Some(n));
            }
        }
    }
    (name.to_string(), None)
}

/// `occ` without its index, when it ends with `_i`.
fn pattern<'a>(occ: &'a str, i: &str) -> Option<&'a str> {
    occ.strip_suffix(&format!("_{i}")).filter(|p| !p.is_empty())
}

impl Composer<'_> {
    /// Writes out the occurrences over a set of `def` and their bindings (Language.md 11.10, 4b).
    pub(super) fn unroll(&mut self, def: &mut DefinitionAst) {
        let all: Vec<StmtAst> = body_stmts(&def.body).cloned().collect();
        if !all.iter().any(|s| matches!(s, StmtAst::Uses { over: Some(_), .. } | StmtAst::Bind { over: Some(_), .. })) {
            return;
        }
        let refs: Vec<&StmtAst> = all.iter().collect();
        let sets = members_of(&refs);
        // the occurrences over a set: their name without the index, and the set
        let mut indexed: HashMap<String, (String, String)> = HashMap::new();
        for s in &all {
            if let StmtAst::Uses { occurrences, over: Some((i, set)), .. } = s {
                for o in occurrences {
                    indexed.insert(o.clone(), (i.clone(), set.clone()));
                }
            }
        }
        let mut each = |s: &StmtAst| -> Vec<StmtAst> {
            match s {
                StmtAst::Uses { component, occurrences, over: Some((i, set)), operations, span } => {
                    let members = match sets.get(set).cloned().unwrap_or_else(|| Err(text!("`${set}` is not a set of the definition", set))) {
                        Ok(m) => m,
                        Err(why) => {
                            self.error(*span, text!("occurrences over `${set}` need an ordered set whose members the definition fixes: ${why} (Language.md 11.10)", set, why = @why));
                            return Vec::new();
                        }
                    };
                    let mut out = Vec::new();
                    for o in occurrences {
                        let Some(p) = pattern(o, i) else {
                            self.error(*span, text!("the occurrence `${o}` over `${set}` ends with `_${index}` (Language.md 11.10)", o, set, index = i));
                            continue;
                        };
                        out.extend(members.iter().map(|m| format!("{p}_{m}")));
                    }
                    vec![StmtAst::Uses { component: component.clone(), occurrences: out, over: None, operations: operations.clone(), span: *span }]
                }
                StmtAst::Bind { occurrence, bindings, over: Some((i, k)), span } => {
                    let (set, members) = match members_over(k, &sets) {
                        Ok(x) => x,
                        Err(why) => {
                            self.error(*span, text!("the bindings of `${o}`: ${why} (Language.md 11.10)", o = occurrence, why = @why));
                            return Vec::new();
                        }
                    };
                    let Some(p) = pattern(occurrence, i) else {
                        self.error(*span, text!("bindings over a set are of an occurrence `o_${index}` (Language.md 11.10)", index = i));
                        return Vec::new();
                    };
                    let all_members = sets.get(&set).cloned().and_then(Result::ok).unwrap_or_default();
                    let mut out = Vec::new();
                    for m in members {
                        let mut bound = Vec::new();
                        for (x, e) in bindings {
                            let mut e = e.clone();
                            let mut outside = None;
                            walk_expr(&mut e, &mut |x| {
                                if let ExprAst::Ident { name, .. } = x {
                                    let (n, member) = with_member(name, i, m);
                                    if let Some(member) = member
                                        && !all_members.contains(&member)
                                    {
                                        outside.get_or_insert((name.clone(), member));
                                    }
                                    *name = n;
                                }
                            });
                            if let Some((name, member)) = outside {
                                self.error(
                                    *span,
                                    text!("`${name}` with ${index} = ${m} names the member ${member}, which is not in `${set}` (Language.md 11.10)",
                                        name, index = i, m = m.to_string(), member = member.to_string(), set),
                                );
                                return Vec::new();
                            }
                            bound.push((x.clone(), e));
                        }
                        out.push(StmtAst::Bind { occurrence: format!("{p}_{m}"), bindings: bound, over: None, span: *span });
                    }
                    out
                }
                StmtAst::Bind { occurrence, over: None, span, .. } if indexed.contains_key(occurrence) => {
                    let (i, set) = &indexed[occurrence];
                    self.error(*span, text!("the bindings of `${o}` say over which members: `, ${index} ∈ ${set}` (Language.md 11.10)", o = occurrence, index = i, set));
                    Vec::new()
                }
                other => vec![other.clone()],
            }
        };
        let mut body = Vec::new();
        for item in std::mem::take(&mut def.body) {
            match item {
                DefBodyItem::Section { heading, stmts, span } => {
                    let mut out = Vec::new();
                    for st in &stmts {
                        out.extend(each(st));
                    }
                    body.push(DefBodyItem::Section { heading, stmts: out, span });
                }
                DefBodyItem::Stmt(st) => body.extend(each(&st).into_iter().map(DefBodyItem::Stmt)),
            }
        }
        def.body = body;
    }
}

#[cfg(test)]
mod tests {
    use crate::vocab::seed::SeedVocabulary;
    use crate::{Options, translate};
    use std::path::PathBuf;

    const BLOCK: &str = "definition Block : DeepLearningModel\n  let D be a set\n  let x ∈ ℝ^D, W ∈ ℝ^{D×D}, M ∈ ℝ^{D×D}\n  y ≔ tanh((W ⊙ M) x) + x\n";

    fn run(src: &str, opts: &Options) -> Result<String, Vec<String>> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        translate(src, "s.math", &vocab, opts)
            .map(|t| t.xml)
            .map_err(|ds| ds.iter().map(|d| format!("{} {}", d.code, d.message)).collect())
    }

    fn stack(body: &str) -> String {
        format!("{BLOCK}\ndefinition Stack : DeepLearningModel, Inference\n  let D be a set\n  let x₀ ∈ ℝ^D, M ∈ ℝ^{{D×D}}\n{body}\nmodel s ≔ Stack solved by Direct\n")
    }

    fn refused(src: &str, words: &str) {
        let errors = run(src, &Options::default()).err().unwrap_or_else(|| panic!("translated:\n{src}"));
        assert!(errors.iter().any(|e| e.starts_with("M039") && e.contains(words)), "no M039 with `{words}` in {errors:#?}");
    }

    /// Three blocks over a set give the records of the three written out: one mask for all, a weight each.
    #[test]
    fn occurrences_over_a_set_are_the_occurrences_written_out() {
        let explicit = stack(
            "  let L = (1, 2, 3)\n  uses Block as b_1, b_2, b_3\n  b_1: x = x₀, M = M\n  b_2: x = b_1.y, M = M\n  b_3: x = b_2.y, M = M\n  out ≔ b_3.y",
        );
        let indexed = stack(
            "  let L = (1, 2, 3)\n  uses Block as b_ℓ, ℓ ∈ L\n  b_1: x = x₀, M = M\n  b_ℓ: x = b_{ℓ−1}.y, M = M, ℓ ∈ L ∖ {1}\n  out ≔ b_3.y",
        );
        let (a, b) = (run(&explicit, &Options::default()).unwrap(), run(&indexed, &Options::default()).unwrap());
        assert_eq!(a, b);
        for id in ["Stack_b_1.W", "Stack_b_2.W", "Stack_b_3.W"] {
            assert!(b.contains(&format!("tensorId=\"{id}\"")), "no {id}");
        }
        assert!(!b.contains("tensorId=\"Stack_b_2.M\""), "the mask is the composite's, shared");
        // `ℓ - 1` in ASCII and `ℓ+1` read the same members
        let ascii = indexed.replace("b_{ℓ−1}.y", "b_{ℓ-1}.y");
        assert_eq!(run(&ascii, &Options::default()).unwrap(), b);
    }

    #[test]
    fn a_set_of_one_member_or_none_gives_one_occurrence_or_none() {
        let one = run(&stack("  let L = (1,)\n  uses Block as b_ℓ, ℓ ∈ L\n  b_ℓ: x = x₀, M = M, ℓ ∈ L\n  out ≔ b_1.y"), &Options::default()).unwrap();
        assert!(one.contains("occurrenceName=\"b_1\"") && !one.contains("occurrenceName=\"b_2\""));
        let none = run(&stack("  let L = ()\n  uses Block as b_ℓ, ℓ ∈ L\n  b_ℓ: x = x₀, M = M, ℓ ∈ L\n  out ≔ x₀"), &Options::default()).unwrap();
        assert!(!none.contains("occurrenceName=\"b_"));
    }

    #[test]
    fn the_members_decide_the_limit_of_occurrences() {
        let src = stack("  let L = (1, 2, 3)\n  uses Block as b_ℓ, ℓ ∈ L\n  b_ℓ: x = x₀, M = M, ℓ ∈ L\n  out ≔ b_3.y");
        let at = Options { composition: super::super::Limits { depth: 8, occurrences: 3, statements: 100_000 }, ..Default::default() };
        assert!(run(&src, &at).is_ok(), "three occurrences at a limit of three");
        let over = Options { composition: super::super::Limits { depth: 8, occurrences: 2, statements: 100_000 }, ..Default::default() };
        let errors = run(&src, &over).err().expect("refused");
        assert!(errors.iter().any(|e| e.contains("composition-max-occurrences")), "{errors:?}");
    }

    #[test]
    fn an_order_that_is_not_known_is_refused() {
        refused(&stack("  let L = {1, 2}\n  uses Block as b_ℓ, ℓ ∈ L\n  out ≔ x₀"), "has no order");
        refused(&stack("  let L be an ordered set\n  uses Block as b_ℓ, ℓ ∈ L\n  out ≔ x₀"), "has no members");
        refused(&stack("  let L = (2, 1)\n  uses Block as b_ℓ, ℓ ∈ L\n  out ≔ x₀"), "whole numbers that increase");
        refused(&stack("  let L = (1, 2)\n  uses Block as b, ℓ ∈ L\n  out ≔ x₀"), "ends with `_ℓ`");
        refused(&stack("  let L = (1, 2)\n  uses Block as b_ℓ, ℓ ∈ L\n  b_ℓ: x = x₀\n  out ≔ x₀"), "say over which members");
        refused(&stack("  let L = (1, 2)\n  uses Block as b_ℓ, ℓ ∈ L\n  b_ℓ: x = b_{ℓ−1}.y, ℓ ∈ L\n  out ≔ x₀"), "not in `L`");
        refused(&stack("  let L = (1, 2)\n  uses Block as b_ℓ, ℓ ∈ L\n  b_ℓ: x = x₀, ℓ ∈ L ∖ {5}\n  out ≔ x₀"), "not a member of `L`");
    }
}
