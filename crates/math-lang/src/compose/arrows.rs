//! Arrows composed in a definition (Language.md 11.14): `R ≔ add ∘ (id × F) ∘ duplicate` defines the arrow `R`, and
//! each `R(x)` is rewritten into the formula with its argument, `x + F(x)`, before the expansion of the components.
//! A diagram has no records of its own: the records are those of the formula it becomes.

use super::walk_stmt;
use crate::ast::*;
use crate::diag::{Diagnostic, Span, codes};
use math_text::{Text, text};
use std::collections::{HashMap, HashSet};

/// What an arrow takes or gives: one value, or a pair.
#[derive(Clone)]
enum Flow {
    One(ExprAst),
    Pair(Box<Flow>, Box<Flow>),
}

/// The arrows of the language inside a composition (Language.md 11.14, 1).
const OWN: [&str; 5] = ["id", "duplicate", "add", "sub", "mul"];

/// Rewrites the applications of the arrows of each definition, and takes the arrows' formulas away.
pub(crate) fn unfold(ast: &mut FileAst, file: &str) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for item in &mut ast.items {
        if let TopItem::Definition(d) = item {
            unfold_definition(d, file, &mut diags);
        }
    }
    diags
}

fn stmts_of(d: &mut DefinitionAst) -> Vec<&mut StmtAst> {
    d.body
        .iter_mut()
        .flat_map(|b| match b {
            DefBodyItem::Section { stmts, .. } => stmts.iter_mut().collect::<Vec<_>>(),
            DefBodyItem::Stmt(s) => vec![s],
        })
        .collect()
}

/// A formula that defines an arrow: a composition, or a product of two sides that are not values (Language.md 11.14).
fn is_arrow_formula(s: &StmtAst, values: &HashSet<String>) -> bool {
    let StmtAst::Define { lhs: DefineLhs::Single(name), expr, .. } = s else { return false };
    // `T_{a→c} ≔ T_{b→c} ∘ T_{a→b}` composes changes of coordinates: the product of their matrices (Language.md 8.3)
    if crate::parser::is_frame_application(name) {
        return false;
    }
    fn arrowish(e: &ExprAst, values: &HashSet<String>) -> bool {
        match e {
            ExprAst::Ident { name, .. } => !values.contains(name),
            ExprAst::Binary { op: BinOp::Compose | BinOp::Cross, left, right, .. } => arrowish(left, values) && arrowish(right, values),
            ExprAst::Tuple { items, .. } => items.len() == 1 && arrowish(&items[0], values),
            _ => false,
        }
    }
    match expr {
        ExprAst::Binary { op: BinOp::Compose, .. } => true,
        ExprAst::Binary { op: BinOp::Cross, .. } => arrowish(expr, values),
        _ => false,
    }
}

/// The values a definition declares, and the formulas that are not compositions or products.
fn values_of(d: &mut DefinitionAst) -> HashSet<String> {
    let mut values = HashSet::new();
    for s in stmts_of(d) {
        match &*s {
            StmtAst::Let { decls, .. } => {
                for decl in decls {
                    match decl {
                        DeclAst::Domain { names, aliases, .. } => values.extend(names.iter().chain(aliases).cloned()),
                        DeclAst::Value { name, .. } => {
                            values.insert(name.clone());
                        }
                        DeclAst::Tuples { .. } => {}
                    }
                }
            }
            StmtAst::LetBe { names, .. } => values.extend(names.iter().cloned()),
            StmtAst::Define { lhs: DefineLhs::Single(n), expr, .. }
                if !matches!(expr, ExprAst::Binary { op: BinOp::Compose | BinOp::Cross, .. })
                    || crate::parser::is_frame_application(n) =>
            {
                values.insert(n.clone());
            }
            StmtAst::Define { lhs: DefineLhs::Multi(ns), .. } => values.extend(ns.iter().cloned()),
            _ => {}
        }
    }
    values
}

fn unfold_definition(d: &mut DefinitionAst, file: &str, diags: &mut Vec<Diagnostic>) {
    let mut values = values_of(d);
    let mut arrows: HashMap<String, (ExprAst, Span)> = HashMap::new();
    for s in stmts_of(d) {
        if is_arrow_formula(s, &values)
            && let StmtAst::Define { lhs: DefineLhs::Single(r), expr, span, .. } = &*s
        {
            arrows.insert(r.clone(), (expr.clone(), *span));
        }
    }
    // a product of two values is a formula, and its name a value
    for s in stmts_of(d) {
        if let StmtAst::Define { lhs: DefineLhs::Single(n), expr: ExprAst::Binary { op: BinOp::Cross, .. }, .. } = &*s
            && !arrows.contains_key(n)
        {
            values.insert(n.clone());
        }
    }
    if arrows.is_empty() {
        return;
    }
    // a function with a rule is applied, never a value, even with its variable declared
    for s in stmts_of(d) {
        if let StmtAst::Define { lhs: DefineLhs::Function { name, .. }, .. } = &*s {
            values.remove(name);
        }
    }
    let ctx = Ctx { arrows: &arrows, values: &values, file };
    for b in &mut d.body {
        let stmts = match b {
            DefBodyItem::Section { stmts, .. } => stmts,
            DefBodyItem::Stmt(_) => continue,
        };
        stmts.retain(|s| !defines_arrow(s, &arrows));
    }
    d.body.retain(|b| !matches!(b, DefBodyItem::Stmt(s) if defines_arrow(s, &arrows)));
    for s in stmts_of(d) {
        walk_stmt(s, &mut |e| ctx.rewrite(e, diags));
    }
}

fn defines_arrow(s: &StmtAst, arrows: &HashMap<String, (ExprAst, Span)>) -> bool {
    matches!(s, StmtAst::Define { lhs: DefineLhs::Single(r), .. } if arrows.contains_key(r))
}

struct Ctx<'a> {
    arrows: &'a HashMap<String, (ExprAst, Span)>,
    values: &'a HashSet<String>,
    file: &'a str,
}

impl Ctx<'_> {
    fn error(&self, diags: &mut Vec<Diagnostic>, span: Span, message: Text) {
        diags.push(Diagnostic::new(codes::ARROW, self.file, span, message));
    }

    /// `R(x)` in place of its formula; `R` read alone is refused.
    fn rewrite(&self, e: &mut ExprAst, diags: &mut Vec<Diagnostic>) {
        match e {
            ExprAst::Call { callee, data_args, role_args, span, .. } if self.arrows.contains_key(callee.as_str()) => {
                let (r, span) = (callee.clone(), *span);
                let simple = matches!(data_args.first().map(|a| &a.value), Some(ExprAst::Ident { .. } | ExprAst::Number { .. }));
                if data_args.len() != 1 || !role_args.is_empty() || data_args[0].name.is_some() || !simple {
                    self.error(
                        diags,
                        span,
                        text!("the arrow `${r}` is applied to one argument, a name or a number, as `${r}(x)` (Language.md 11.14)", r = r.as_str()),
                    );
                    return;
                }
                let arg = data_args[0].value.clone();
                let mut stack = vec![r.clone()];
                match self.apply(&self.arrows[&r].0, Flow::One(arg), &mut stack, span, diags) {
                    Some(Flow::One(v)) => *e = v,
                    Some(Flow::Pair(..)) => self.error(
                        diags,
                        span,
                        text!("the arrow `${r}` gives a pair, and a formula has one value (Language.md 11.14)", r = r.as_str()),
                    ),
                    None => {}
                }
            }
            ExprAst::Ident { name, span } if self.arrows.contains_key(name.as_str()) => {
                let (r, span) = (name.clone(), *span);
                self.error(diags, span, text!("the arrow `${r}` is read only applied, as `${r}(x)` (Language.md 11.14)", r = r.as_str()));
            }
            _ => {}
        }
    }

    fn apply(&self, arrow: &ExprAst, v: Flow, stack: &mut Vec<String>, span: Span, diags: &mut Vec<Diagnostic>) -> Option<Flow> {
        match arrow {
            ExprAst::Binary { op: BinOp::Compose, left, right, .. } => {
                let inner = self.apply(right, v, stack, span, diags)?;
                self.apply(left, inner, stack, span, diags)
            }
            ExprAst::Binary { op: BinOp::Cross, left, right, .. } => match v {
                Flow::Pair(p, q) => {
                    let a = self.apply(left, *p, stack, span, diags)?;
                    let b = self.apply(right, *q, stack, span, diags)?;
                    Some(Flow::Pair(Box::new(a), Box::new(b)))
                }
                Flow::One(_) => {
                    self.error(diags, span, text!("`A × B` takes a pair, and is given one value (Language.md 11.14)"));
                    None
                }
            },
            ExprAst::Tuple { items, .. } if items.len() == 1 => self.apply(&items[0], v, stack, span, diags),
            ExprAst::Ident { name, .. } => self.named(name, v, stack, span, diags),
            _ => {
                self.error(diags, span, text!("a composition is made of arrows, `∘` and `×` (Language.md 11.14)"));
                None
            }
        }
    }

    fn named(&self, name: &str, v: Flow, stack: &mut Vec<String>, span: Span, diags: &mut Vec<Diagnostic>) -> Option<Flow> {
        if let Some((arrow, _)) = self.arrows.get(name) {
            if stack.iter().any(|s| s == name) {
                self.error(diags, span, text!("the arrow `${name}` is defined through itself (Language.md 11.14)", name));
                return None;
            }
            stack.push(name.to_string());
            let out = self.apply(arrow, v, stack, span, diags);
            stack.pop();
            return out;
        }
        if self.values.contains(name) {
            self.error(diags, span, text!("`${name}` is a value of the definition, not an arrow (Language.md 11.14)", name));
            return None;
        }
        let binary = |op: BinOp, p: ExprAst, q: ExprAst| ExprAst::Binary { op, left: Box::new(p), right: Box::new(q), span };
        match (name, v) {
            ("id", v) => Some(v),
            ("duplicate", Flow::One(e)) => Some(Flow::Pair(Box::new(Flow::One(e.clone())), Box::new(Flow::One(e)))),
            ("add" | "sub" | "mul", Flow::Pair(p, q)) => match (*p, *q) {
                (Flow::One(p), Flow::One(q)) => {
                    let op = match name {
                        "add" => BinOp::Add,
                        "sub" => BinOp::Sub,
                        _ => BinOp::Hadamard,
                    };
                    Some(Flow::One(binary(op, p, q)))
                }
                _ => {
                    self.error(diags, span, text!("`${name}` takes a pair of values, and is given a pair of pairs (Language.md 11.14)", name));
                    None
                }
            },
            ("add" | "sub" | "mul", Flow::One(_)) => {
                self.error(diags, span, text!("`${name}` takes a pair, and is given one value (Language.md 11.14)", name));
                None
            }
            (n, Flow::Pair(..)) => {
                self.error(diags, span, text!("`${name}` takes one value, and is given a pair (Language.md 11.14)", name = n));
                None
            }
            (n, Flow::One(e)) if !OWN.contains(&n) => Some(Flow::One(ExprAst::Call {
                callee: n.to_string(),
                subscript: None,
                data_args: vec![CallArg { name: None, value: e, span }],
                role_args: Vec::new(),
                span,
            })),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::vocab::seed::SeedVocabulary;
    use crate::{Options, translate};
    use std::path::PathBuf;

    fn vocab() -> SeedVocabulary {
        SeedVocabulary::load_from_component_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
    }

    fn xml(src: &str) -> String {
        translate(src, "t.math", &vocab(), &Options::default()).unwrap_or_else(|d| panic!("{d:?}")).xml
    }

    fn refused(src: &str) -> Vec<crate::diag::Diagnostic> {
        translate(src, "t.math", &vocab(), &Options::default()).expect_err("refused")
    }

    const LINEAR_BLOCK: &str = "definition Linear \"W x\" : DeepLearningModel
  let X be a set
  let x ∈ ℝ^X, W ∈ ℝ^{X×X}
  y ≔ W x

definition Block : DeepLearningModel
  let X be a set
  let a ∈ ℝ^X, M ∈ ℝ^{X×X}
  uses Residual(Linear) as r
  r: x = a, F.W = M
  out ≔ r.y
";

    fn residual(body: &str) -> String {
        format!("definition Residual \"x + F(x)\" : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X\n  F : ℝ^X → ℝ^X\n{body}\n{LINEAR_BLOCK}")
    }

    #[test]
    fn a_composition_of_arrows_gives_the_records_of_its_formula() {
        let formula = xml(&residual("  y ≔ x + F(x)"));
        let diagram = xml(&residual("  R ≔ add ∘ (id × F) ∘ duplicate\n  y ≔ R(x)"));
        assert_eq!(diagram, formula);
        // an arrow through another, and an operation of the language
        let inner = xml(&residual("  S ≔ id × F\n  R ≔ add ∘ S ∘ duplicate\n  y ≔ R(x)"));
        assert_eq!(inner, formula);
        let tanh = "definition T : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X\n";
        assert_eq!(xml(&format!("{tanh}  R ≔ tanh ∘ add ∘ duplicate\n  y ≔ R(x)\n")), xml(&format!("{tanh}  y ≔ tanh(x + x)\n")));
        assert_eq!(xml(&format!("{tanh}  R ≔ mul ∘ (exp × id) ∘ duplicate\n  y ≔ R(x)\n")), xml(&format!("{tanh}  y ≔ exp(x) ⊙ x\n")));
    }

    #[test]
    fn a_product_of_two_values_is_the_cross_product() {
        let src = "definition C : DeepLearningModel\n  let a, b ∈ ℝ^3\n  c ≔ a × b\n";
        let out = xml(src);
        assert!(out.contains("TtCrossProduct") || out.contains("Cross"), "{out}");
    }

    #[test]
    fn an_arrow_against_its_rules_is_refused() {
        let head = "definition T : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X\n  F : ℝ^X → ℝ^X\n";
        for (body, says) in [
            ("  R ≔ tanh ∘ duplicate\n  y ≔ R(x)", "is given a pair"),
            ("  R ≔ add ∘ id\n  y ≔ R(x)", "takes a pair"),
            ("  R ≔ duplicate ∘ id\n  y ≔ R(x)", "gives a pair"),
            ("  R ≔ x ∘ id\n  y ≔ R(x)", "not an arrow"),
            ("  R ≔ tanh ∘ id\n  y ≔ R", "only applied"),
            ("  R ≔ tanh ∘ id\n  y ≔ R(2 x)", "a name or a number"),
            ("  R ≔ R ∘ id\n  y ≔ R(x)", "through itself"),
            ("  R ≔ (id × F) ∘ id\n  y ≔ R(x)", "takes a pair"),
        ] {
            let err = refused(&format!("{head}{body}\n"));
            assert!(err.iter().any(|d| d.code == "M041" && d.message.contains(says)), "{body}: {err:?}");
        }
    }
}
