//! Semantic resolution, type/shape/unit checking, and role validation.

use crate::ast::*;
use crate::catalog::resolve_named_or_homonymous;
use crate::diag::{Diagnostic, Span, Text, codes, text};
use crate::lower::print_expr;
use crate::types::{Dim, MathType, check_matmul, units_compatible};
use crate::vocab::Vocabulary;
use std::collections::HashMap;

/// The longest title of a definition: `MathModelDef.modelName` is `text-medium` (Language.md 3).
const MAX_TITLE: usize = 255;

#[derive(Debug, Default)]
pub struct Scope {
    pub symbols: HashMap<String, MathType>,
    pub sets: HashMap<String, (bool, Vec<String>)>,
    /// An objective without subscript (M012): its undeclared symbols are those unknowns, not further errors.
    pub unknowns_missing: bool,
    /// The line each name is declared at, for the notes of a juxtaposition (Language.md 6.2).
    pub lines: HashMap<String, u32>,
    /// Where each name was given its value (Language.md 5: one definition for a name).
    pub defined: HashMap<String, Span>,
    /// The line of every formula (`≔`) of the definition, known before the walk: a name read before its formula is
    /// a loop of formulas or an order to change (Language.md 8.17).
    pub formulas: HashMap<String, u32>,
}

/// A name given its value at `span`: a second time is M014, with the place of the first.
fn define_once(name: &str, span: Span, scope: &mut Scope, file: &str, diags: &mut Vec<Diagnostic>) {
    if let Some(first) = scope.defined.get(name) {
        diags.push(Diagnostic::new(
            codes::DUPLICATE_SYMBOL,
            file,
            span,
            text!(
                "`${name}` already has its value from line ${line}: a name is defined once in a definition; give the second one another name",
                name,
                line = first.line
            ),
        ));
    } else {
        scope.defined.insert(name.to_string(), span);
    }
}

pub fn check_file(ast: &FileAst, file: &str, vocab: &dyn Vocabulary) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    let mut defs: HashMap<String, Scope> = HashMap::new();

    for item in &ast.items {
        match item {
            TopItem::Definition(def) => {
                if def.name.chars().count() > crate::ids::MAX_DEFINITION_NAME {
                    diags.push(Diagnostic::new(
                        codes::DEFINITION_NAME_TOO_LONG,
                        file,
                        def.span,
                        text!(
                            "definition name `${name}` too long (${length} characters, at most ${limit}): exceeds the Moqui id width",
                            name = def.name,
                            length = def.name.chars().count(),
                            limit = crate::ids::MAX_DEFINITION_NAME
                        ),
                    ));
                }
                // the title is the record's `modelName`, a text of 255 characters
                if let Some(title) = &def.label
                    && title.chars().count() > MAX_TITLE
                {
                    diags.push(Diagnostic::new(
                        codes::DEFINITION_NAME_TOO_LONG,
                        file,
                        def.span,
                        text!(
                            "the title of `${name}` has ${length} characters, at most ${limit}: the record keeps no more",
                            name = def.name,
                            length = title.chars().count(),
                            limit = MAX_TITLE
                        ),
                    ));
                }
                let mut scope = Scope::default();
                for st in def.body.iter().flat_map(|b| match b {
                    DefBodyItem::Section { stmts, .. } => stmts.iter().collect::<Vec<_>>(),
                    DefBodyItem::Stmt(st) => vec![st],
                }) {
                    if let StmtAst::Define { lhs, span, .. } = st {
                        let names: Vec<&String> = match lhs {
                            DefineLhs::Single(n) | DefineLhs::Function { name: n, .. } => vec![n],
                            DefineLhs::Multi(ns) => ns.iter().collect(),
                            DefineLhs::Tucker { .. } => Vec::new(),
                        };
                        for n in names {
                            scope.formulas.entry(n.clone()).or_insert(span.line);
                        }
                    }
                }
                for body_item in &def.body {
                    match body_item {
                        DefBodyItem::Section { stmts, .. } => {
                            for st in stmts {
                                unknowns_before(&def.body, st, &mut scope);
                                check_stmt(st, &mut scope, file, vocab, &mut diags);
                            }
                        }
                        DefBodyItem::Stmt(st) => {
                            unknowns_before(&def.body, st, &mut scope);
                            check_stmt(st, &mut scope, file, vocab, &mut diags);
                        }
                    }
                }
                problem_form(&def.body, file, &mut diags);
                defs.insert(def.name.clone(), scope);
            }
            TopItem::Model(m) => {
                if !defs.contains_key(&m.target) {
                    // May reference another model; check lazily
                }
            }
            TopItem::Graph(_) | TopItem::Category(_) => {}
        }
    }
    diags
}

/// The statements of a body, those of its sections and of its `∀` blocks.
fn statements(body: &[DefBodyItem]) -> Vec<&StmtAst> {
    fn walk<'a>(s: &'a StmtAst, out: &mut Vec<&'a StmtAst>) {
        out.push(s);
        if let StmtAst::Forall { body, .. } = s {
            body.iter().for_each(|b| walk(b, out));
        }
    }
    let mut out = Vec::new();
    for item in body {
        match item {
            DefBodyItem::Section { stmts, .. } => stmts.iter().for_each(|s| walk(s, &mut out)),
            DefBodyItem::Stmt(s) => walk(s, &mut out),
        }
    }
    out
}

/// The names an expression reads.
fn reads(e: &ExprAst) -> Vec<String> {
    let mut out = Vec::new();
    crate::lower::idents_of(e, &mut out);
    out
}

/// Whether a name read is the unknown `u`: itself, or an element of it in index notation (`x_i`, `x_{ij}`). A name
/// the definition declares is that symbol, as the translator reads it: `x_ref` declared is not an element of `x`.
fn reads_unknown(read: &str, u: &str, declared: &std::collections::HashSet<&str>) -> bool {
    read == u || !declared.contains(read) && read.strip_prefix(u).is_some_and(|rest| rest.starts_with('_'))
}

/// The names a definition declares: its sets, symbols, formulas, formals and unknowns.
fn declared_names<'a>(stmts: &[&'a StmtAst]) -> std::collections::HashSet<&'a str> {
    let mut out = std::collections::HashSet::new();
    for s in stmts {
        match s {
            StmtAst::Let { decls, .. } => decls.iter().for_each(|d| match d {
                DeclAst::Domain { names, .. } | DeclAst::Tuples { names, .. } => out.extend(names.iter().map(String::as_str)),
                DeclAst::Value { name, .. } => {
                    out.insert(name.as_str());
                }
            }),
            StmtAst::LetBe { names, .. } => out.extend(names.iter().map(String::as_str)),
            StmtAst::Define { lhs, .. } => match lhs {
                DefineLhs::Single(n) | DefineLhs::Function { name: n, .. } => {
                    out.insert(n.as_str());
                }
                DefineLhs::Multi(ns) => out.extend(ns.iter().map(String::as_str)),
                DefineLhs::Tucker { core, factors } => {
                    out.insert(core.as_str());
                    out.extend(factors.iter().map(String::as_str));
                }
            },
            StmtAst::Objective { unknowns, .. } => out.extend(unknowns.iter().flat_map(|u| u.names.iter().map(String::as_str))),
            StmtAst::Opaque { name, .. } => {
                out.insert(name.as_str());
            }
            _ => {}
        }
    }
    out
}

/// The values a scalar unknown can take by the bounds the text gives as numbers, empty or not (Language.md 8.5).
struct KnownBounds {
    lo: f64,
    hi: f64,
    lo_strict: bool,
    hi_strict: bool,
    integer: bool,
    written: Vec<String>,
}

/// The bounds of an unknown that the text gives as numbers: its domain's, then each `a ≤ x`, `x ≤ b`, `x ≥ a`.
fn known_bounds(name: &str, u: &UnknownAst) -> KnownBounds {
    let (mut lo, mut hi, mut written) = (f64::NEG_INFINITY, f64::INFINITY, Vec::new());
    let (mut lo_strict, mut hi_strict) = (false, false);
    let integer = matches!(u.domain.kind, DomainKind::Int | DomainKind::Nat | DomainKind::Bool);
    match &u.domain.kind {
        DomainKind::RealPos | DomainKind::Nat => lo = 0.0,
        DomainKind::Bool => (lo, hi) = (0.0, 1.0),
        DomainKind::Interval(a, b) => {
            if let Some(a) = crate::lower::const_num(a) {
                lo = a;
            }
            if let Some(b) = crate::lower::const_num(b) {
                hi = b;
            }
        }
        _ => {}
    }
    if lo.is_finite() || hi.is_finite() {
        written.push(crate::lower::print_domain(&u.domain));
    }
    fn relations<'a>(e: &'a ExprAst, out: &mut Vec<(BinOp, &'a ExprAst, &'a ExprAst)>) {
        if let ExprAst::Binary { op, left, right, .. } = e
            && matches!(op, BinOp::Le | BinOp::Ge | BinOp::Lt | BinOp::Gt)
        {
            // a chain `a ≤ x ≤ b`: its two relations
            if let ExprAst::Binary { op: lop, right: mid, .. } = left.as_ref()
                && matches!(lop, BinOp::Le | BinOp::Ge | BinOp::Lt | BinOp::Gt)
            {
                relations(left, out);
                out.push((*op, mid, right));
            } else {
                out.push((*op, left, right));
            }
        }
    }
    for b in &u.bounds {
        let mut rels = Vec::new();
        relations(b, &mut rels);
        for (op, l, r) in rels {
            let is = |e: &ExprAst| matches!(e, ExprAst::Ident { name: n, .. } if n == name);
            let upper = matches!(op, BinOp::Le | BinOp::Lt);
            let strict = matches!(op, BinOp::Lt | BinOp::Gt);
            let (bound, below) = match (is(l), is(r)) {
                (true, false) => (crate::lower::const_num(r), upper),
                (false, true) => (crate::lower::const_num(l), !upper),
                _ => (None, false),
            };
            if let Some(v) = bound {
                written.push(print_expr(b));
                // the tighter bound wins; at the same number a strict bound is the tighter
                if below {
                    if v < hi || v == hi && strict {
                        hi_strict = strict;
                    }
                    hi = hi.min(v);
                } else {
                    if v > lo || v == lo && strict {
                        lo_strict = strict;
                    }
                    lo = lo.max(v);
                }
            }
        }
    }
    written.dedup();
    KnownBounds { lo, hi, lo_strict, hi_strict, integer, written }
}

/// One problem, one objective; every unknown read; bounds that leave something (Language.md 8.5, M045).
fn problem_form(body: &[DefBodyItem], file: &str, diags: &mut Vec<Diagnostic>) {
    let stmts = statements(body);
    let declared = declared_names(&stmts);
    let objectives: Vec<&StmtAst> = stmts.iter().copied().filter(|s| matches!(s, StmtAst::Objective { .. })).collect();
    if let [first, rest @ ..] = objectives.as_slice() {
        let StmtAst::Objective { span: at, .. } = first else { return };
        for second in rest {
            if let StmtAst::Objective { span, .. } = second {
                diags.push(Diagnostic::new(
                    codes::PROBLEM_FORM,
                    file,
                    *span,
                    text!(
                        "a second objective: the definition has its `find`, `min` or `max` at line ${line}; add the costs in the one objective, with their weights, or write two definitions and connect their models",
                        line = at.line,
                    ),
                ));
            }
        }
    }
    for objective in &objectives {
        let StmtAst::Objective { unknowns, expr, .. } = objective else { continue };
        let names: Vec<&String> = unknowns.iter().flat_map(|u| &u.names).collect();
        // what the problem reads: the objective, the constraints, the formulas, the bounds of two unknowns; a statement
        // this check does not read leaves the unknowns unjudged, and the bounds still checked
        let mut read = reads(expr);
        let mut all_read = true;
        for s in &stmts {
            match s {
                StmtAst::Define { expr, .. } => read.extend(reads(expr)),
                StmtAst::Constraints { items, .. } => items.iter().for_each(|c| read.extend(reads(&c.relation))),
                StmtAst::Equation { relations, .. } => relations.iter().for_each(|r| read.extend(reads(r))),
                StmtAst::Let { decls, .. } => decls.iter().for_each(|d| {
                    if let DeclAst::Value { expr, .. } = d {
                        read.extend(reads(expr));
                    }
                }),
                StmtAst::Objective { .. } | StmtAst::LetBe { .. } | StmtAst::Forall { .. } => {}
                _ => all_read = false,
            }
        }
        for u in unknowns {
            for b in &u.bounds {
                let r = reads(b);
                if names.iter().filter(|n| r.iter().any(|x| reads_unknown(x, n, &declared))).count() > 1 {
                    read.extend(r);
                }
            }
        }
        for u in unknowns {
            for n in &u.names {
                if all_read && !read.iter().any(|r| reads_unknown(r, n, &declared)) {
                    diags.push(Diagnostic::new(
                        codes::PROBLEM_FORM,
                        file,
                        u.span,
                        text!(
                            "the unknown `${name}` is read by no objective, constraint or formula: any value of its domain would be an answer; remove it or use it",
                            name = n.as_str()
                        ),
                    ));
                }
                if u.domain.shape.is_empty() {
                    let k = known_bounds(n, u);
                    let bounds = k.written.join(", ");
                    let (first, last) = (if k.lo_strict { k.lo.floor() + 1.0 } else { k.lo.ceil() }, if k.hi_strict { k.hi.ceil() - 1.0 } else { k.hi.floor() });
                    let empty = if k.lo > k.hi {
                        Some(text!(
                            "the bounds of `${name}` leave no value: ${bounds} give a lower bound ${lower} above the upper bound ${upper}",
                            name = n.as_str(),
                            bounds = bounds.as_str(),
                            lower = crate::lower::fmt_num(k.lo),
                            upper = crate::lower::fmt_num(k.hi)
                        ))
                    } else if k.lo == k.hi && (k.lo_strict || k.hi_strict) {
                        Some(text!(
                            "the bounds of `${name}` leave no value: ${bounds} keep only ${value}, which a strict bound excludes",
                            name = n.as_str(),
                            bounds = bounds.as_str(),
                            value = crate::lower::fmt_num(k.lo)
                        ))
                    } else if k.integer && first > last {
                        Some(text!(
                            "the bounds of `${name}` leave no value: ${bounds} hold no integer between ${lower} and ${upper}",
                            name = n.as_str(),
                            bounds = bounds.as_str(),
                            lower = crate::lower::fmt_num(k.lo),
                            upper = crate::lower::fmt_num(k.hi)
                        ))
                    } else {
                        None
                    };
                    if let Some(message) = empty {
                        diags.push(Diagnostic::new(codes::PROBLEM_FORM, file, u.span, message));
                    }
                }
            }
        }
    }
}

fn declare_unknowns(unknowns: &[UnknownAst], scope: &mut Scope) {
    for u in unknowns {
        let ty = domain_to_type(&u.domain, None, scope);
        for n in &u.names {
            scope.symbols.insert(n.clone(), ty.clone());
            scope.lines.insert(n.clone(), u.span.line);
        }
    }
}

/// The unknowns of the objective before a formula that names them (Language.md 8.5).
fn unknowns_before(body: &[DefBodyItem], stmt: &StmtAst, scope: &mut Scope) {
    if let Some((_, unknowns)) = crate::lower::unknowns_of(body, stmt, &|n| scope.symbols.contains_key(n)) {
        declare_unknowns(unknowns, scope);
    }
}

fn check_stmt(stmt: &StmtAst, scope: &mut Scope, file: &str, vocab: &dyn Vocabulary, diags: &mut Vec<Diagnostic>) {
    match stmt {
        StmtAst::Let { decls, .. } => {
            for d in decls {
                match d {
                    DeclAst::Domain {
                        names,
                        domain,
                        unit,
                        span,
                        ..
                    } => {
                        let ty = domain_to_type(domain, unit.clone(), scope);
                        for n in names {
                            scope.lines.insert(n.clone(), span.line);
                            scope.symbols.insert(n.clone(), ty.clone());
                        }
                    }
                    DeclAst::Tuples { names, .. } => {
                        for n in names {
                            scope.symbols.insert(n.clone(), MathType::Unknown);
                        }
                    }
                    DeclAst::Value { name, expr, span } => {
                        scope.lines.insert(name.clone(), span.line);
                        if !name.starts_with('∂') {
                            define_once(name, *span, scope, file, diags);
                        }
                        if name.starts_with('∂') {
                            collect_patch_idents(expr, scope);
                            scope.symbols.insert(name.clone(), MathType::Unknown);
                            continue;
                        }
                        let ty = infer_expr(expr, scope, file, vocab, diags);
                        if let ExprAst::SetLit { items, .. } = expr {
                            let elems: Vec<String> = items
                                .iter()
                                .filter_map(|e| match e {
                                    ExprAst::Ident { name, .. } => Some(name.clone()),
                                    ExprAst::Number { value, .. } => Some(value.to_string()),
                                    _ => None,
                                })
                                .collect();
                            scope.sets.insert(name.clone(), (false, elems.clone()));
                            scope.symbols.insert(
                                name.clone(),
                                MathType::Set {
                                    ordered: false,
                                    items: elems,
                                },
                            );
                        } else if let ExprAst::Tuple { items, .. } = expr {
                            let elems: Vec<String> = items
                                .iter()
                                .filter_map(|e| match e {
                                    ExprAst::Ident { name, .. } => Some(name.clone()),
                                    ExprAst::Number { value, .. } => Some(value.to_string()),
                                    _ => None,
                                })
                                .collect();
                            scope.sets.insert(name.clone(), (true, elems.clone()));
                            scope.symbols.insert(
                                name.clone(),
                                MathType::Set {
                                    ordered: true,
                                    items: elems,
                                },
                            );
                        } else if is_set_expression(expr, scope) {
                            // `let C = A ∩ B`, `let C = {x ∈ A | P(x)}` (Language.md 8.18, B2): a set; its members are
                            // the lowering's
                            scope.sets.insert(name.clone(), (false, Vec::new()));
                            scope.symbols.insert(name.clone(), MathType::Set { ordered: false, items: Vec::new() });
                        } else {
                            scope.symbols.insert(name.clone(), ty);
                        }
                    }
                }
            }
        }
        StmtAst::LetBe { names, kind, span, .. } => match BeKind::of(kind) {
            Some(BeKind::Coordinates) => {
                for n in names {
                    scope.symbols.insert(n.clone(), MathType::CoordSys);
                }
            }
            // members from the model's where or the run's inputs (Language.md 3.1)
            Some(BeKind::Set { ordered }) => {
                for n in names {
                    scope.sets.insert(n.clone(), (ordered, Vec::new()));
                    scope.symbols.insert(
                        n.clone(),
                        MathType::Set {
                            ordered,
                            items: Vec::new(),
                        },
                    );
                }
            }
            // the record is read at the run (Language.md 11.17)
            Some(BeKind::Object) => {
                for n in names {
                    scope.symbols.insert(n.clone(), MathType::Unknown);
                }
            }
            None => diags.push(Diagnostic::new(
                codes::SYNTAX_ERROR,
                file,
                *span,
                text!(
                    "`let ${names} be ${kind}`: after `be` come `sets`, `an ordered set`, `an object` or `coordinate systems`",
                    names = names.join(", "),
                    kind
                ),
            )),
        },
        StmtAst::Define { lhs, expr, span, .. } => {
            match lhs {
                DefineLhs::Function { name, args } => {
                    define_once(name, *span, scope, file, diags);
                    scope.lines.insert(name.clone(), span.line);
                    for a in args {
                        scope
                            .symbols
                            .entry(a.clone())
                            .or_insert(MathType::Scalar { unit: None });
                    }
                    scope.symbols.insert(name.clone(), MathType::Function);
                }
                DefineLhs::Single(s) => {
                    define_once(s, *span, scope, file, diags);
                    let ty = infer_expr(expr, scope, file, vocab, diags);
                    scope.symbols.insert(s.clone(), ty.clone());
                    scope.lines.insert(s.clone(), span.line);
                    let base = crate::catalog::homonymy_base(s);
                    if base != *s {
                        scope.symbols.insert(base, ty);
                    }
                    // `F_{ij} ≔ …` with i and j on the right defines `F` too: the lowering says which of the two it is
                    if let Some(base) = array_of_elements(s, expr) {
                        scope.symbols.entry(base).or_insert(MathType::Unknown);
                    }
                    return;
                }
                DefineLhs::Multi(names) => {
                    for n in names {
                        define_once(n, *span, scope, file, diags);
                        scope.symbols.insert(n.clone(), MathType::Unknown);
                    }
                }
                DefineLhs::Tucker { core, factors } => {
                    scope.symbols.insert(core.clone(), MathType::Unknown);
                    for f in factors {
                        scope.symbols.insert(f.clone(), MathType::Unknown);
                    }
                }
            }
            infer_expr(expr, scope, file, vocab, diags);
        }
        StmtAst::Objective { unknowns, expr, .. } => {
            if unknowns.is_empty() {
                scope.unknowns_missing = true;
            }
            declare_unknowns(unknowns, scope);
            infer_expr(expr, scope, file, vocab, diags);
        }
        StmtAst::Constraints { items, .. } => {
            for c in items {
                if let Some(q) = &c.quantifier {
                    for v in std::iter::once(&q.var).chain(&q.tuple).filter(|v| !v.is_empty()) {
                        scope.symbols.insert(v.clone(), MathType::Scalar { unit: None });
                    }
                }
                infer_expr(&c.relation, scope, file, vocab, diags);
            }
        }
        StmtAst::Forall {
            var,
            set_name,
            body,
            span,
        } => {
            if let Some((ordered, _)) = scope.sets.get(set_name)
                && !ordered
            {
                diags.push(Diagnostic::new(
                    codes::UNORDERED_FORALL,
                    file,
                    *span,
                    format!("`∀` loop requires an ordered set, but `{set_name}` is unordered"),
                ));
            }
            scope.symbols.insert(var.clone(), MathType::Scalar { unit: None });
            for st in body {
                check_stmt(st, scope, file, vocab, diags);
            }
        }
        StmtAst::Equation { relations, quantifier, .. } => {
            // the test functions of a weak form (Language.md 8.15)
            for q in quantifier.iter().flat_map(|q| q.binders()) {
                scope.symbols.insert(q.var.clone(), MathType::Unknown);
            }
            for r in relations {
                // `y = x + 1` with y declared nowhere: a definition written with `=`, or an equation missing its let
                if let ExprAst::Binary { op: BinOp::Eq, left, .. } = r
                    && let ExprAst::Ident { name, span } = left.as_ref()
                    && !scope.symbols.contains_key(name)
                    && !scope.unknowns_missing
                {
                    diags.push(Diagnostic::new(
                        codes::UNDECLARED_SYMBOL,
                        file,
                        *span,
                        text!(
                            "undeclared symbol `${name}`: `=` states an equation between declared values; write `${name} ≔ …` to define it, or declare it with `let` to keep the equation",
                            name
                        ),
                    ));
                    scope.symbols.insert(name.clone(), MathType::Unknown);
                }
                infer_expr(r, scope, file, vocab, diags);
            }
        }
        StmtAst::Event { relation, .. } => {
            infer_expr(relation, scope, file, vocab, diags);
        }
        StmtAst::PatchConditions { conditions, .. } => {
            for c in conditions {
                if let Some(r) = &c.relation {
                    infer_expr(r, scope, file, vocab, diags);
                }
            }
        }
        StmtAst::Opaque { name, span, .. } => {
            scope.symbols.insert(name.clone(), MathType::Function);
            scope.lines.insert(name.clone(), span.line);
        }
        // taken away by the expansion of the components (Language.md 11.10)
        StmtAst::Stored { outputs, span, .. } => {
            // the computed symbols of a component of the database (Language.md 11.11)
            for (n, domain) in outputs {
                let ty = domain_to_type(domain, None, scope);
                scope.lines.insert(n.clone(), span.line);
                scope.symbols.insert(n.clone(), ty);
            }
        }
        StmtAst::Uses { .. } | StmtAst::Bind { .. } => {}
    }
}

fn domain_to_type(domain: &DomainAst, unit: Option<String>, scope: &Scope) -> MathType {
    let to_dim = |s: &str| -> Dim {
        if let Ok(n) = s.parse::<usize>() {
            Dim::Known(n)
        } else if let Some((_, items)) = scope.sets.get(s)
            && !items.is_empty()
        {
            Dim::Known(items.len())
        } else {
            Dim::Named(s.to_string())
        }
    };
    match domain.shape.len() {
        0 => MathType::Scalar { unit },
        1 => MathType::Vector {
            len: to_dim(&domain.shape[0]),
            unit,
        },
        2 => MathType::Matrix {
            rows: to_dim(&domain.shape[0]),
            cols: to_dim(&domain.shape[1]),
            unit,
        },
        _ => MathType::Tensor {
            dims: domain.shape.iter().map(|s| to_dim(s)).collect(),
        },
    }
}

/// The type of `Aᵀ`: rows and columns swapped, the axes of a tensor reversed.
fn transposed(ty: MathType) -> MathType {
    match ty {
        MathType::Matrix { rows, cols, unit } => MathType::Matrix {
            rows: cols,
            cols: rows,
            unit,
        },
        MathType::Tensor { mut dims } => {
            dims.reverse();
            MathType::Tensor { dims }
        }
        other => other,
    }
}

/// `x (W)` and `x (W)ᵀ` with `x` a declared value: the parser reads an application, the language a product, the
/// postfix on the factor in parentheses (section 5).
fn as_product(expr: &ExprAst, scope: &Scope, vocab: &dyn Vocabulary) -> Option<(String, ExprAst)> {
    if let ExprAst::Postfix { op, expr, span } = expr {
        let (name, product) = as_product(expr, scope, vocab)?;
        let ExprAst::Binary { left, right, .. } = product else {
            return None;
        };
        let right = Box::new(ExprAst::Postfix {
            op: *op,
            expr: right,
            span: *span,
        });
        let product = ExprAst::Binary {
            op: BinOp::Mul,
            left,
            right,
            span: *span,
        };
        return Some((name, product));
    }
    let ExprAst::Call {
        callee,
        subscript,
        data_args,
        role_args,
        span,
    } = expr
    else {
        return None;
    };
    let [only] = data_args.as_slice() else { return None };
    if !role_args.is_empty() || only.name.is_some() || vocab.transformation(callee).is_some() || crate::parser::is_frame_application(callee) {
        return None;
    }
    let name = match subscript {
        Some(s) => format!("{callee}_{s}"),
        None => callee.clone(),
    };
    let value = matches!(
        scope.symbols.get(&name),
        Some(MathType::Scalar { .. } | MathType::Vector { .. } | MathType::Matrix { .. } | MathType::Tensor { .. })
    ) || matches!(name.as_str(), "ⅈ" | "im") && !scope.symbols.contains_key(&name);
    value.then(|| {
        let product = ExprAst::Binary {
            op: BinOp::Mul,
            left: Box::new(ExprAst::Ident {
                name: name.clone(),
                span: *span,
            }),
            right: Box::new(only.value.clone()),
            span: *span,
        };
        (name, product)
    })
}

/// A factor in the notes of a juxtaposition: its text, its shape and the line of its declaration.
fn factor(e: &ExprAst, ty: &MathType, scope: &Scope) -> Text {
    let expr = crate::lower::print_expr(e);
    let shape = crate::types::shape_str(ty);
    match scope.lines.get(&expr) {
        Some(line) => text!("`${expr}` (${shape}, declared at line ${line})", expr, shape, line),
        None => text!("`${expr}` (${shape})", expr, shape),
    }
}

/// Why two factors side by side are a matrix product, and the product of their elements when there is one
/// (Language.md 6.2).
fn matrix_notes(left: (&ExprAst, &MathType), right: (&ExprAst, &MathType), scope: &Scope) -> Vec<Text> {
    let mut notes = vec![text!(
        "read as a matrix product: ${left} and ${right}",
        left = @factor(left.0, left.1, scope),
        right = @factor(right.0, right.1, scope),
    )];
    if crate::types::shape_str(left.1) == crate::types::shape_str(right.1) {
        let product = format!(
            "{} ⊙ {}",
            crate::lower::print_expr(left.0),
            crate::lower::print_expr(right.0)
        );
        notes.push(text!("for the product of the elements write `${product}`", product));
    }
    notes
}

fn infer_expr(
    expr: &ExprAst,
    scope: &Scope,
    file: &str,
    vocab: &dyn Vocabulary,
    diags: &mut Vec<Diagnostic>,
) -> MathType {
    if let Some((name, product)) = as_product(expr, scope, vocab) {
        let before = diags.len();
        let ty = infer_expr(&product, scope, file, vocab, diags);
        for d in diags[before..].iter_mut().filter(|d| d.notes.is_empty()) {
            d.notes = match scope.lines.get(&name) {
                Some(line) => vec![
                    text!(
                        "read as a product: `${name}` is the value declared at line ${line}, not a function",
                        name,
                        line
                    ),
                    text!(
                        "for a function write `${name}(…) ≔ …` in the place of its declaration",
                        name
                    ),
                ],
                None => vec![text!("read as a product: `${name}` is a value, not a function", name)],
            };
        }
        return ty;
    }
    match expr {
        ExprAst::Number { unit, .. } => MathType::Scalar { unit: unit.clone() },
        ExprAst::StringLit { .. } => MathType::Unknown,
        ExprAst::Ident { name, span } => {
            // Allow constants like `e`, `pi`, or declared symbols (including base-stripped)
            if matches!(name.as_str(), "e" | "π" | "pi") {
                return MathType::Unknown;
            }
            if let Some(ty) = scope.symbols.get(name) {
                return ty.clone();
            }
            let base = crate::catalog::homonymy_base(name);
            if let Some(ty) = scope.symbols.get(&base) {
                return ty.clone();
            }
            // Indexed access via subscript: e.g. cost_j, amt_ij, n_min_i, or transpose W_teᵀ
            let stripped = name.trim_end_matches('ᵀ');
            if stripped != name
                && let Some(ty) = scope.symbols.get(stripped)
            {
                return transposed(ty.clone());
            }
            if let Some(pos) = name.rfind('_')
                && pos > 0
                && let Some(ty) = scope.symbols.get(&name[..pos])
            {
                return MathType::Scalar {
                    unit: ty.unit().map(|u| u.to_string()),
                };
            }
            // the constant π (Language.md 4), when the definition does not declare the name; the limits `+∞`, `−∞` (8.12)
            if matches!(name.as_str(), "π" | "pi" | "ⅈ" | "im" | "+∞" | "−∞") {
                return MathType::Scalar { unit: None };
            }
            // the identity, whose shape the translator takes from the square matrix beside it (Language.md 2.5)
            if name == "I" || name.starts_with("I_") && !scope.symbols.contains_key("I") {
                return MathType::Unknown;
            }
            if matches!(name.as_str(), "Σ" | "Π") {
                diags.push(Diagnostic::new(
                    codes::AMBIGUOUS_SUM,
                    file,
                    *span,
                    text!("`${name}` without an index: a sum is `${name}_{j∈J} …`; `${name}` alone is a symbol to declare", name),
                ));
                return MathType::Unknown;
            }
            if !scope.unknowns_missing {
                let mut d = Diagnostic::new(codes::UNDECLARED_SYMBOL, file, *span, format!("undeclared symbol `{name}`"));
                // read before its formula: formulas define in order, and laws that read each other are equations
                if let Some(line) = scope.formulas.get(name).filter(|l| **l > span.line) {
                    d.notes = vec![
                        text!(
                            "`${name}` is given by its formula at line ${line}, after this one: a formula defines its name from names already there",
                            name,
                            line = *line
                        ),
                        text!(
                            "laws that read each other are equations of unknowns, solved together: declare the names as unknowns and write the laws with `=` (Language.md 8.17)"
                        ),
                    ];
                }
                diags.push(d);
            }
            MathType::Unknown
        }
        ExprAst::MatrixLit { rows, .. } => MathType::Matrix {
            rows: Dim::Known(rows.len()),
            cols: Dim::Known(rows.first().map(|r| r.len()).unwrap_or(0)),
            unit: None,
        },
        ExprAst::Tuple { items, .. } => MathType::Vector {
            len: Dim::Known(items.len()),
            unit: None,
        },
        ExprAst::Interval { low, high, .. } => {
            infer_expr(low, scope, file, vocab, diags);
            infer_expr(high, scope, file, vocab, diags);
            MathType::Unknown
        }
        ExprAst::SetLit { .. } | ExprAst::OrderedLit { .. } => MathType::Unknown,
        ExprAst::Index { target, indices, span } => {
            for idx in indices {
                check_one_based_index(&idx.start, file, diags);
                if let Some(end) = &idx.end {
                    check_one_based_index(end, file, diags);
                }
            }
            let _ = infer_expr(target, scope, file, vocab, diags);
            let _ = span;
            MathType::Unknown
        }
        ExprAst::Call {
            callee,
            data_args,
            role_args,
            span,
            ..
        } => {
            let before = diags.len();
            // `∫_Ω e` is a number, `{(x, y) ∈ ∂Ω : c}` a region (Language.md 8.15)
            // `{x ∈ A | P(x)}`, `{x ∈ A : P(x)}`: x is bound in the condition (Language.md 8.18, B2)
            if callee == crate::forms::COMPREHENSION
                || (callee == crate::forms::PART && matches!(data_args[0].value, ExprAst::Ident { .. }))
            {
                if let ExprAst::Ident { name, .. } = &data_args[0].value {
                    let mut inner = Scope {
                        symbols: scope.symbols.clone(),
                        sets: scope.sets.clone(),
                        unknowns_missing: scope.unknowns_missing,
                        lines: scope.lines.clone(),
                        defined: HashMap::new(),
                        formulas: scope.formulas.clone(),
                    };
                    inner.symbols.insert(name.clone(), MathType::Scalar { unit: None });
                    // the domain of a part is a region, `∂Ω`, which the lowering reads (8.15)
                    if callee == crate::forms::COMPREHENSION {
                        infer_expr(&data_args[1].value, scope, file, vocab, diags);
                    }
                    infer_expr(&data_args[2].value, &inner, file, vocab, diags);
                }
                return MathType::Unknown;
            }
            if callee == crate::forms::SUBSET_EQ || callee == crate::forms::PROPER_SUBSET {
                for a in data_args {
                    infer_expr(&a.value, scope, file, vocab, diags);
                }
                return MathType::Unknown;
            }
            if callee == crate::forms::OVER || callee == crate::forms::PART {
                infer_expr(&data_args[if callee == crate::forms::OVER { 0 } else { 2 }].value, scope, file, vocab, diags);
                return if callee == crate::forms::OVER { MathType::Scalar { unit: None } } else { MathType::Unknown };
            }
            let types: Vec<MathType> = data_args
                .iter()
                .map(|a| infer_expr(&a.value, scope, file, vocab, diags))
                .collect();
            // `T_{a→b}(p)`, `T⃗_{a→b}(v)`: a point or a vector of the same space; the lowering checks the rest (8.3)
            if crate::parser::is_frame_application(callee) {
                return match types.as_slice() {
                    [one] => one.clone(),
                    _ => MathType::Unknown,
                };
            }
            // `integral(e, x, a, b)`: a limit has the unit of the variable (Language.md 8.12)
            if let ("integral", [_, variable, limits @ ..]) = (callee.as_str(), types.as_slice()) {
                for (a, limit) in data_args[2..].iter().zip(limits) {
                    if let (Some(v), Some(l)) = (variable.unit(), limit.unit())
                        && !units_compatible(Some(v), Some(l))
                    {
                        diags.push(Diagnostic::new(
                            codes::INCOMPATIBLE_UNIT,
                            file,
                            a.value.span(),
                            text!(
                                "the limit `${limit}` is in `${given}`, the variable `${variable}` of the integral in `${wanted}`",
                                limit = print_expr(&a.value),
                                given = l,
                                variable = print_expr(&data_args[1].value),
                                wanted = v
                            ),
                        ));
                    }
                }
                return MathType::Scalar { unit: None };
            }
            if scope.symbols.get(callee) == Some(&MathType::Function)
                && let Some(line) = scope.lines.get(callee)
            {
                for d in diags[before..].iter_mut().filter(|d| d.notes.is_empty()) {
                    d.notes = vec![text!(
                        "read as the value of `${name}`, the function declared at line ${line}",
                        name = callee,
                        line
                    )];
                }
            }
            // If callee is a declared function (e.g. x(t), f(x)), skip catalog role check
            if scope.symbols.get(callee) == Some(&MathType::Function) {
                return MathType::Unknown;
            }
            if let Some(info) = vocab.transformation(callee) {
                for ra in role_args {
                    // `distribution = normal(μ, σ)` is read by the lowering (Language.md 8.4, M4): here its parameters
                    if ra.name.as_deref() == Some("distribution")
                        && crate::lower::DISTRIBUTED.contains(&info.enum_id.as_str())
                    {
                        if let ExprAst::Call { data_args, .. } = &ra.value {
                            for p in data_args {
                                infer_expr(&p.value, scope, file, vocab, diags);
                            }
                        }
                        continue;
                    }
                    infer_expr(&ra.value, scope, file, vocab, diags);
                    // `reduce = "amax"` is an enumeration operand, read by the lowering (Language.md 8.4, 2-bis d)
                    if crate::lower::STRING_CHOICES
                        .iter()
                        .any(|(t, c, _)| *t == info.enum_id && ra.name.as_deref() == Some(*c))
                    {
                        continue;
                    }
                    let arg_sym = match &ra.value {
                        ExprAst::Ident { name, .. } => Some(name.as_str()),
                        _ => None,
                    };
                    if let Err(d) =
                        resolve_named_or_homonymous(vocab, &info.enum_id, ra.name.as_deref(), arg_sym, file, ra.span)
                    {
                        diags.push(d);
                    }
                }
            } else {
                for ra in role_args {
                    infer_expr(&ra.value, scope, file, vocab, diags);
                }
                let _ = span;
            }
            MathType::Unknown
        }
        ExprAst::Binary { op, left, right, span } => {
            let lt = infer_expr(left, scope, file, vocab, diags);
            let rt = infer_expr(right, scope, file, vocab, diags);
            match op {
                BinOp::Mul => match check_matmul(&lt, &rt) {
                    Ok(t) => t,
                    Err(msg) => {
                        let notes = matrix_notes((left.as_ref(), &lt), (right.as_ref(), &rt), scope);
                        diags.push(Diagnostic::new(codes::SHAPE_MISMATCH, file, *span, msg).with_notes(notes));
                        MathType::Unknown
                    }
                },
                BinOp::Solve => match crate::types::check_solve(&lt, &rt) {
                    Ok(t) => t,
                    Err(msg) => {
                        diags.push(Diagnostic::new(codes::SHAPE_MISMATCH, file, *span, msg));
                        MathType::Unknown
                    }
                },
                BinOp::PsdGe | BinOp::PsdLe => match crate::types::check_psd(&lt, &rt) {
                    Ok(()) => MathType::Unknown,
                    Err(msg) => {
                        diags.push(Diagnostic::new(codes::SHAPE_MISMATCH, file, *span, msg));
                        MathType::Unknown
                    }
                },
                BinOp::Add | BinOp::Sub => {
                    if !units_compatible(lt.unit(), rt.unit()) {
                        let op_str = if *op == BinOp::Add { "+" } else { "−" };
                        diags.push(Diagnostic::new(
                            codes::INCOMPATIBLE_UNIT,
                            file,
                            *span,
                            format!(
                                "incompatible physical units for `{op_str}`: `{}` vs `{}`",
                                lt.unit().unwrap_or(""),
                                rt.unit().unwrap_or("")
                            ),
                        ));
                    }
                    lt
                }
                _ => lt,
            }
        }
        ExprAst::Postfix {
            op: PostfixOp::Transpose | PostfixOp::Adjoint,
            expr,
            ..
        } => transposed(infer_expr(expr, scope, file, vocab, diags)),
        ExprAst::Unary { expr, .. }
        | ExprAst::Postfix { expr, .. }
        | ExprAst::Norm { expr, .. }
        | ExprAst::Abs { expr, .. }
        | ExprAst::Sqrt { expr, .. } => infer_expr(expr, scope, file, vocab, diags),
        ExprAst::BigOp {
            op, var, tuple, set, body, ..
        } => {
            let mut inner = Scope {
                symbols: scope.symbols.clone(),
                sets: scope.sets.clone(),
                unknowns_missing: scope.unknowns_missing,
                lines: scope.lines.clone(),
                defined: HashMap::new(),
                formulas: scope.formulas.clone(),
            };
            for v in std::iter::once(var).chain(tuple).filter(|v| !v.is_empty()) {
                inner.symbols.insert(v.clone(), MathType::Scalar { unit: None });
            }
            // `∀ x ∈ ℝ`: a number set, not a symbol; the translator says why it is not computed (M048, Language.md 8.18)
            let number_set = op.is_quantifier() && matches!(set.as_ref(), ExprAst::Ident { name, .. } if matches!(name.as_str(), "ℝ" | "ℤ" | "ℕ" | "ℚ" | "ℂ"));
            if !number_set {
                infer_expr(set, &inner, file, vocab, diags);
            }
            infer_expr(body, &inner, file, vocab, diags)
        }
        ExprAst::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            infer_expr(cond, scope, file, vocab, diags);
            let t = infer_expr(then_branch, scope, file, vocab, diags);
            infer_expr(else_branch, scope, file, vocab, diags);
            t
        }
    }
}

/// Whether an expression is a set made of sets: `∪ ∩ ∖` of sets, a comprehension over one (Language.md 8.18, B2).
fn is_set_expression(e: &ExprAst, scope: &Scope) -> bool {
    match e {
        ExprAst::Ident { name, .. } => scope.sets.contains_key(name),
        ExprAst::SetLit { items, .. } => items.iter().all(|i| matches!(i, ExprAst::Number { .. })),
        ExprAst::Binary { op: BinOp::Union | BinOp::Inter | BinOp::SetDiff, left, right, .. } => {
            is_set_expression(left, scope) && is_set_expression(right, scope)
        }
        ExprAst::Call { callee, data_args, .. } if callee == crate::forms::COMPREHENSION || callee == crate::forms::PART => {
            data_args.get(1).is_some_and(|d| is_set_expression(&d.value, scope))
        }
        _ => false,
    }
}

fn collect_patch_idents(expr: &ExprAst, scope: &mut Scope) {
    match expr {
        ExprAst::Ident { name, .. } => {
            scope.symbols.insert(name.clone(), MathType::Unknown);
        }
        ExprAst::Binary { left, right, .. } => {
            collect_patch_idents(left, scope);
            collect_patch_idents(right, scope);
        }
        _ => {}
    }
}

fn check_one_based_index(expr: &ExprAst, file: &str, diags: &mut Vec<Diagnostic>) {
    if let ExprAst::Number { value, span, .. } = expr
        && (*value - 0.0).abs() < 1e-12
    {
        diags.push(Diagnostic::new(
            codes::INVALID_INDEX,
            file,
            *span,
            "index 0 is invalid: .math uses 1-based indexing",
        ));
    }
}

/// `F` of `F_{ij}` when `e` is written with the indices `i` and `j` (Language.md 5).
fn array_of_elements(name: &str, e: &ExprAst) -> Option<String> {
    let letters = |n: &str| -> Option<(String, Vec<char>)> {
        let (base, suffix) = n.rsplit_once('_')?;
        let letters: Vec<char> = suffix.chars().filter(|c| !matches!(c, '{' | '}' | ',')).collect();
        (!base.is_empty() && !letters.is_empty() && letters.iter().all(|c| c.is_alphabetic()))
            .then(|| (base.to_string(), letters))
    };
    let (base, indices) = letters(name)?;
    let mut names = Vec::new();
    crate::lower::idents_of(e, &mut names);
    let used: Vec<char> = names.iter().filter_map(|n| letters(n)).flat_map(|(_, l)| l).collect();
    indices.iter().all(|i| used.contains(i)).then_some(base)
}
