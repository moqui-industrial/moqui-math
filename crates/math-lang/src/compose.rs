//! The expansion of the components (Language.md 11.10): `uses D as o` copies the declarations and formulas of `D`
//! into the definition that uses it, with the inputs of `o` bound and the rest named `o.x`, before any other pass
//! reads the definition. A definition is one `MathModel` and one run whatever components it is made of.

use crate::ast::*;
use crate::diag::{Diagnostic, Span, codes};
use crate::lower::StoredDefinition;

mod indexed;
use math_text::{Text, text};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The limits of the expansion (Language.md 11.10, `MoquiConf.xml` `composition-max-*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// The deepest chain of components that use components.
    pub depth: usize,
    /// The occurrences of one definition, those of its components counted.
    pub occurrences: usize,
    /// The statements of one definition after the expansion.
    pub statements: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            depth: 8,
            occurrences: 1000,
            statements: 100_000,
        }
    }
}

/// Which statuses of a component of the database are refused and which are taken with a warning (Language.md 11.12,
/// `MoquiConf.xml` `component-refused-statuses`, `component-warned-statuses`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComponentPolicy {
    pub refused: Vec<String>,
    pub warned: Vec<String>,
}

impl Default for ComponentPolicy {
    fn default() -> Self {
        ComponentPolicy {
            refused: vec!["MathModelCancelled".into(), "MathModelRetired".into()],
            warned: vec!["MathModelDeprecated".into()],
        }
    }
}

/// What a name of a component becomes in the definition that uses it.
#[derive(Clone)]
enum Subst {
    Name(String),
    Expr(ExprAst),
}

/// The statements of a definition with its components expanded, and the occurrences its formulas count.
struct Expanded {
    def: DefinitionAst,
    /// `None` after an error.
    occurrences: Option<usize>,
}

struct Composer<'a> {
    file: &'a str,
    limits: Limits,
    defs: HashMap<String, DefinitionAst>,
    /// The components of the database (Language.md 11.11), as the declarations of their interface and one
    /// `StmtAst::Stored` for their formulas.
    stored: HashMap<String, Vec<StmtAst>>,
    /// The `releaseStatusId` of each component of the database, and what its statuses decide.
    statuses: HashMap<String, Option<String>>,
    policy: ComponentPolicy,
    warnings: Vec<Diagnostic>,
    warned: std::collections::HashSet<String>,
    done: HashMap<String, Expanded>,
    diags: Vec<Diagnostic>,
}

/// Expands the components of every definition of `ast` that uses one; writes each definition's bill into its
/// `composition`. A definition without `uses` is not changed.
/// Returns the errors, and the warnings (W039) that do not refuse the text.
pub fn expand(
    ast: &mut FileAst,
    file: &str,
    limits: &Limits,
    stored: &[StoredDefinition],
    policy: &ComponentPolicy,
) -> (Vec<Diagnostic>, Vec<Diagnostic>) {
    let uses_any = ast.items.iter().any(|i| matches!(i, TopItem::Definition(d) if has_composition(d)));
    if !uses_any {
        return (Vec::new(), Vec::new());
    }
    let mut c = Composer {
        file,
        limits: *limits,
        defs: HashMap::new(),
        stored: stored.iter().map(|s| (s.def.clone(), interface(s))).collect(),
        statuses: stored.iter().map(|s| (s.def.clone(), release_status(s))).collect(),
        policy: policy.clone(),
        warnings: Vec::new(),
        warned: Default::default(),
        done: HashMap::new(),
        diags: Vec::new(),
    };
    // occurrences over a set, written out (Language.md 11.10, 4b)
    for item in &mut ast.items {
        if let TopItem::Definition(d) = item
            && has_composition(d)
        {
            c.unroll(d);
        }
    }
    for item in &ast.items {
        if let TopItem::Definition(d) = item {
            c.defs.entry(d.name.clone()).or_insert_with(|| d.clone());
        }
    }
    // the depth of each definition's tree of components, from its `uses` alone: a tree deeper than the limit is
    // refused on its definition, whatever the order the definitions are expanded in
    let mut heights = HashMap::new();
    for name in c.defs.keys() {
        height(name, &c.defs, &mut heights, &mut Vec::new());
    }
    for item in &mut ast.items {
        if let TopItem::Definition(d) = item
            && has_composition(d)
        {
            let name = d.name.clone();
            if heights.get(&name).copied().unwrap_or(0) > c.limits.depth {
                c.error(
                    d.span,
                    text!(
                        "the components of `${name}` are more than ${depth} deep (composition-max-depth, Language.md 11.10)",
                        name = name.as_str(),
                        depth = c.limits.depth
                    ),
                );
                continue;
            }
            c.flat(&name, &mut Vec::new(), d.span);
            if let Some(e) = c.done.get(&name) {
                *d = e.def.clone();
            }
        }
    }
    (c.diags, c.warnings)
}

/// How many levels of components `name` has below it: 0 without `uses`. A component that is not a definition of the
/// text, or one that goes round, counts 0 here; `flat` refuses it.
fn height(name: &str, defs: &HashMap<String, DefinitionAst>, memo: &mut HashMap<String, usize>, path: &mut Vec<String>) -> usize {
    if let Some(h) = memo.get(name) {
        return *h;
    }
    let Some(def) = defs.get(name) else {
        return 0;
    };
    if path.iter().any(|p| p == name) {
        return 0;
    }
    path.push(name.to_string());
    let components: Vec<String> = body_stmts(&def.body)
        .filter_map(|s| match s {
            StmtAst::Uses { component, .. } => Some(component.clone()),
            _ => None,
        })
        .collect();
    let h = components.iter().map(|c| 1 + height(c, defs, memo, path)).max().unwrap_or(0);
    path.pop();
    memo.insert(name.to_string(), h);
    h
}

fn has_composition(d: &DefinitionAst) -> bool {
    body_stmts(&d.body).any(|s| matches!(s, StmtAst::Uses { .. } | StmtAst::Bind { .. }))
}

fn body_stmts(body: &[DefBodyItem]) -> impl Iterator<Item = &StmtAst> {
    body.iter().flat_map(|b| match b {
        DefBodyItem::Section { stmts, .. } => stmts.iter().collect::<Vec<_>>(),
        DefBodyItem::Stmt(s) => vec![s],
    })
}

/// The names a definition declares or computes, before its components are expanded.
fn own_names(stmts: &[&StmtAst]) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for s in stmts {
        match s {
            StmtAst::Let { decls, .. } => {
                for d in decls {
                    match d {
                        DeclAst::Domain { names: ns, aliases, .. } => {
                            names.extend(ns.iter().cloned());
                            names.extend(aliases.iter().cloned());
                        }
                        DeclAst::Value { name, .. } => {
                            names.insert(name.clone());
                        }
                        DeclAst::Tuples { names: ns, .. } => names.extend(ns.iter().cloned()),
                    }
                }
            }
            StmtAst::LetBe { names: ns, .. } => names.extend(ns.iter().cloned()),
            StmtAst::Define { lhs, .. } => names.extend(lhs_names(lhs)),
            StmtAst::Opaque { name, .. } => {
                names.insert(name.clone());
            }
            _ => {}
        }
    }
    names
}

fn lhs_names(lhs: &DefineLhs) -> Vec<String> {
    match lhs {
        DefineLhs::Single(n) => vec![n.clone()],
        DefineLhs::Function { name, .. } => vec![name.clone()],
        DefineLhs::Multi(ns) => ns.clone(),
        DefineLhs::Tucker { core, factors } => std::iter::once(core.clone()).chain(factors.iter().cloned()).collect(),
    }
}

fn stmt_span(s: &StmtAst) -> Span {
    match s {
        StmtAst::Let { span, .. }
        | StmtAst::LetBe { span, .. }
        | StmtAst::Define { span, .. }
        | StmtAst::Objective { span, .. }
        | StmtAst::Constraints { span, .. }
        | StmtAst::Forall { span, .. }
        | StmtAst::Equation { span, .. }
        | StmtAst::Event { span, .. }
        | StmtAst::PatchConditions { span, .. }
        | StmtAst::Opaque { span, .. }
        | StmtAst::Uses { span, .. }
        | StmtAst::Bind { span, .. }
        | StmtAst::Stored { span, .. } => *span,
    }
}

/// One occurrence as the definition writes it.
struct Occ {
    component: String,
    span: Span,
    bindings: Vec<(String, ExprAst, Span)>,
    /// The index, among the definition's statements, of the last one that names it.
    at: usize,
}

impl Composer<'_> {
    fn error(&mut self, span: Span, message: Text) {
        self.diags.push(Diagnostic::new(codes::COMPOSITION, self.file, span, message));
    }

    /// The statements of `name` with its components expanded, flat, and the occurrences they count; `None` after
    /// an error. Each definition is expanded once.
    fn flat(&mut self, name: &str, stack: &mut Vec<String>, at: Span) -> Option<(Vec<StmtAst>, usize)> {
        if stack.iter().any(|s| s == name) {
            let chain = stack.iter().chain(std::iter::once(&name.to_string())).cloned().collect::<Vec<_>>();
            self.error(at, text!("`${name}` uses itself: ${chain} (Language.md 11.10)", name, chain = chain.join(" → ")));
            return None;
        }
        if let Some(e) = self.done.get(name) {
            let stmts = body_stmts(&e.def.body).cloned().collect();
            return e.occurrences.map(|n| (stmts, n));
        }
        let Some(mut def) = self.defs.get(name).cloned() else {
            // a component of the database: its formulas are copied as records by the lowering (Language.md 11.11)
            if let Some(body) = self.stored.get(name).cloned() {
                let status = self.statuses.get(name).cloned().flatten();
                if let Some(s) = status.as_deref().filter(|s| self.policy.refused.iter().any(|r| r == s)) {
                    self.error(
                        at,
                        text!("the component `${name}` is ${status}: a component in component-refused-statuses is not used (Language.md 11.12)", name, status = s),
                    );
                    return None;
                }
                let warned_before = !self.warned.insert(name.to_string());
                if let Some(s) = status.as_deref().filter(|s| !warned_before && self.policy.warned.iter().any(|w| w == s)) {
                    self.warnings.push(Diagnostic::new(
                        codes::COMPONENT_WARNED,
                        self.file,
                        at,
                        text!("the component `${name}` is ${status}: it is used, and a composite that uses it may need review (Language.md 11.12)", name, status = s),
                    ));
                }
                return Some((body, 0));
            }
            self.error(
                at,
                text!("`${name}` is neither a definition of this text nor one of the database (Language.md 11.10, 11.11)", name),
            );
            return None;
        };
        stack.push(name.to_string());
        let occurrences = if has_composition(&def) { self.definition_body(&mut def, stack) } else { Some(0) };
        stack.pop();
        let stmts: Vec<StmtAst> = body_stmts(&def.body).cloned().collect();
        self.done.insert(name.to_string(), Expanded { def, occurrences });
        occurrences.map(|n| (stmts, n))
    }

    /// Expands the components of `def` in place and writes its bill; the occurrences it counts, or `None` after an
    /// error (the `uses` and bindings are taken away in either case).
    fn definition_body(&mut self, def: &mut DefinitionAst, stack: &mut Vec<String>) -> Option<usize> {
        let errors_before = self.diags.len();
        let stmts: Vec<StmtAst> = body_stmts(&def.body).cloned().collect();
        let refs: Vec<&StmtAst> = stmts.iter().collect();
        let names = own_names(&refs);

        // the occurrences and their bindings, in the order written
        let mut occs: BTreeMap<String, Occ> = BTreeMap::new();
        let mut order: Vec<String> = Vec::new();
        for (i, s) in stmts.iter().enumerate() {
            if let StmtAst::Uses {
                component,
                occurrences,
                span,
                ..
            } = s
            {
                for o in occurrences {
                    if occs.contains_key(o) {
                        self.error(*span, text!("the occurrence `${o}` is written twice (Language.md 11.10)", o));
                        continue;
                    }
                    if names.contains(o) {
                        self.error(
                            *span,
                            text!("the occurrence `${o}` has the name of a symbol of `${def}` (Language.md 11.10)", o, def = def.name),
                        );
                        continue;
                    }
                    if o.contains('.') {
                        self.error(*span, text!("the occurrence `${o}` has a dot in its name (Language.md 11.10)", o));
                        continue;
                    }
                    order.push(o.clone());
                    occs.insert(
                        o.clone(),
                        Occ {
                            component: component.clone(),
                            span: *span,
                            bindings: Vec::new(),
                            at: i,
                        },
                    );
                }
            }
        }
        for (i, s) in stmts.iter().enumerate() {
            if let StmtAst::Bind {
                occurrence,
                bindings,
                span,
                ..
            } = s
            {
                let Some(occ) = occs.get_mut(occurrence) else {
                    self.error(
                        *span,
                        text!("`${o}` is not an occurrence of `${def}`: no `uses … as ${o}` (Language.md 11.10)", o = occurrence, def = def.name),
                    );
                    continue;
                };
                occ.at = occ.at.max(i);
                let mut twice = Vec::new();
                for (x, e) in bindings {
                    if occ.bindings.iter().any(|(y, _, _)| y == x) {
                        twice.push(x.clone());
                    } else {
                        occ.bindings.push((x.clone(), e.clone(), *span));
                    }
                }
                for x in twice {
                    self.error(*span, text!("`${o}: ${x}` is bound twice (Language.md 11.10)", o = occurrence, x));
                }
            }
        }

        // what each bound name of an occurrence stands for, in the definition: a name, a number, or itself when an
        // expression is computed for it
        let mut alias: HashMap<String, Subst> = HashMap::new();
        for o in &order {
            for (x, e, _) in &occs[o].bindings {
                let q = format!("{o}.{x}");
                match e {
                    ExprAst::Ident { name, .. } => {
                        alias.insert(q, Subst::Name(name.clone()));
                    }
                    ExprAst::Number { .. } => {
                        alias.insert(q, Subst::Expr(e.clone()));
                    }
                    _ => {}
                }
            }
        }
        let resolve = |name: &str, alias: &HashMap<String, Subst>| -> Result<Subst, Vec<String>> {
            let mut seen = vec![name.to_string()];
            let mut cur = Subst::Name(name.to_string());
            while let Subst::Name(n) = &cur {
                match alias.get(n) {
                    Some(next) => {
                        if let Subst::Name(m) = next
                            && seen.contains(m)
                        {
                            seen.push(m.clone());
                            return Err(seen);
                        }
                        if let Subst::Name(m) = next {
                            seen.push(m.clone());
                        }
                        cur = next.clone();
                    }
                    None => break,
                }
            }
            Ok(cur)
        };
        let mut resolved: HashMap<String, Subst> = HashMap::new();
        let keys: Vec<String> = alias.keys().cloned().collect();
        for k in keys {
            match resolve(&k, &alias) {
                Ok(s) => {
                    resolved.insert(k, s);
                }
                Err(chain) => {
                    let span = occs.get(k.split('.').next().unwrap_or("")).map(|o| o.span).unwrap_or(def.span);
                    self.error(span, text!("the bindings go round: ${chain} (Language.md 11.10)", chain = chain.join(" → ")));
                }
            }
        }

        // the statements of each occurrence, at the place of the last statement that names it
        let mut total = order.len();
        let mut inserts: BTreeMap<usize, Vec<StmtAst>> = BTreeMap::new();
        let mut declared_sets: BTreeSet<String> = names.clone();
        for o in &order {
            let occ = &occs[o];
            let (component, span, at) = (occ.component.clone(), occ.span, occ.at);
            let bindings = occ.bindings.clone();
            let Some((body, inner)) = self.flat(&component, stack, span) else {
                continue;
            };
            total += inner;
            if total > self.limits.occurrences {
                self.error(
                    span,
                    text!(
                        "`${def}` has more than ${n} occurrences (composition-max-occurrences, Language.md 11.10)",
                        def = def.name,
                        n = self.limits.occurrences
                    ),
                );
                break;
            }
            if let Some(out) = self.occurrence(o, &component, span, &body, &bindings, &resolved, &mut declared_sets) {
                inserts.entry(at).or_default().extend(out);
            }
        }

        // the definition rebuilt: no `uses` nor bindings, the occurrences in their places, the names of bound inputs
        // read through what they are bound to
        let rename_alias = |e: &mut ExprAst| rename_qualified(e, &resolved);
        let mut index = 0usize;
        let mut count = 0usize;
        let mut rebuild = |list: Vec<StmtAst>, out: &mut Vec<StmtAst>| {
            for mut s in list {
                let i = index;
                index += 1;
                if !matches!(s, StmtAst::Uses { .. } | StmtAst::Bind { .. }) {
                    walk_stmt(&mut s, &mut |e| rename_alias(e));
                    rename_unknowns(&mut s, &resolved);
                    out.push(s);
                }
                if let Some(extra) = inserts.remove(&i) {
                    out.extend(extra);
                }
            }
            count += out.len();
        };
        let body = std::mem::take(&mut def.body);
        for item in body {
            match item {
                DefBodyItem::Section { heading, stmts, span } => {
                    let mut out = Vec::new();
                    rebuild(stmts, &mut out);
                    def.body.push(DefBodyItem::Section {
                        heading,
                        stmts: out,
                        span,
                    });
                }
                DefBodyItem::Stmt(s) => {
                    let mut out = Vec::new();
                    rebuild(vec![s], &mut out);
                    def.body.extend(out.into_iter().map(DefBodyItem::Stmt));
                }
            }
        }
        if count > self.limits.statements {
            self.error(
                def.span,
                text!(
                    "`${def}` has more than ${n} statements after the expansion (composition-max-statements, Language.md 11.10)",
                    def = def.name,
                    n = self.limits.statements
                ),
            );
        }
        def.composition = order
            .iter()
            .map(|o| CompositionAst {
                occurrence: o.clone(),
                component: occs[o].component.clone(),
                span: occs[o].span,
            })
            .collect();
        (self.diags.len() == errors_before).then_some(total)
    }

    /// The statements of the occurrence `o` of `component`, whose expanded statements are `body`.
    #[allow(clippy::too_many_arguments)]
    fn occurrence(
        &mut self,
        o: &str,
        component: &str,
        span: Span,
        body: &[StmtAst],
        bindings: &[(String, ExprAst, Span)],
        resolved: &HashMap<String, Subst>,
        declared: &mut BTreeSet<String>,
    ) -> Option<Vec<StmtAst>> {
        let before = self.diags.len();
        // what the component has: inputs (sets and the rest), constants, computed symbols
        let mut sets: Vec<String> = Vec::new();
        let mut inputs: Vec<String> = Vec::new();
        let mut constants: Vec<String> = Vec::new();
        let mut computed: Vec<String> = Vec::new();
        for s in body {
            match s {
                StmtAst::Let { decls, quantifier, span } => {
                    if quantifier.is_some() {
                        self.refuse(*span, o, component, text!("a declaration over `∀`"));
                    }
                    for d in decls {
                        match d {
                            DeclAst::Domain { names, aliases, .. } => {
                                inputs.extend(names.iter().cloned());
                                inputs.extend(aliases.iter().cloned());
                            }
                            DeclAst::Value { name, .. } => constants.push(name.clone()),
                            DeclAst::Tuples { span, .. } => self.refuse(*span, o, component, text!("a set of tuples")),
                        }
                    }
                }
                StmtAst::LetBe { names, .. } => sets.extend(names.iter().cloned()),
                StmtAst::Define { lhs, span, expr, .. } => {
                    match lhs {
                        DefineLhs::Single(_) | DefineLhs::Multi(_) => {}
                        _ => self.refuse(*span, o, component, text!("a formula of a function")),
                    }
                    if has_index(expr) {
                        self.refuse(*span, o, component, text!("a sum, a product or a name indexed over its own index"));
                    }
                    computed.extend(lhs_names(lhs));
                }
                StmtAst::Objective { span, .. } => self.refuse(*span, o, component, text!("an objective")),
                StmtAst::Constraints { span, .. } => self.refuse(*span, o, component, text!("constraints")),
                StmtAst::Forall { span, .. } => self.refuse(*span, o, component, text!("a statement over `∀`")),
                StmtAst::Equation { span, .. } => self.refuse(*span, o, component, text!("equations")),
                StmtAst::Event { span, .. } => self.refuse(*span, o, component, text!("an event")),
                StmtAst::PatchConditions { span, .. } => self.refuse(*span, o, component, text!("conditions on a boundary")),
                StmtAst::Opaque { span, .. } => self.refuse(*span, o, component, text!("an opaque function")),
                StmtAst::Stored { outputs, .. } => computed.extend(outputs.iter().map(|(n, _)| n.clone())),
                StmtAst::Uses { .. } | StmtAst::Bind { .. } => {}
            }
        }
        inputs.retain(|n| !computed.contains(n));
        sets.retain(|n| !computed.contains(n));

        // the name each symbol of the component takes
        let mut map: HashMap<String, Subst> = HashMap::new();
        let mut out: Vec<StmtAst> = Vec::new();
        let q = |x: &str| format!("{o}.{x}");
        let through = |name: &str| -> Subst { resolved.get(name).cloned().unwrap_or_else(|| Subst::Name(name.to_string())) };
        for (x, e, bspan) in bindings {
            let is_input = inputs.contains(x) || sets.contains(x);
            if !is_input {
                let message = if computed.contains(x) {
                    text!("`${o}: ${x}`: `${x}` is an output of `${component}`, not one of its inputs (Language.md 11.10)", o, x, component)
                } else if constants.contains(x) {
                    text!("`${o}: ${x}`: `${x}` is a constant of `${component}`, not one of its inputs (Language.md 11.10)", o, x, component)
                } else {
                    text!("`${o}: ${x}`: `${x}` is not a name of `${component}`, not one of its inputs (Language.md 11.10)", o, x, component)
                };
                self.error(*bspan, message);
                continue;
            }
            match e {
                ExprAst::Ident { name, .. } => {
                    map.insert(x.clone(), through(name));
                }
                ExprAst::Number { .. } => {
                    map.insert(x.clone(), Subst::Expr(e.clone()));
                }
                _ => {
                    // an expression: computed once in the definition, as `o.x`
                    let mut e = e.clone();
                    walk_expr(&mut e, &mut |n| rename_qualified(n, resolved));
                    out.push(StmtAst::Define {
                        lhs: DefineLhs::Single(q(x)),
                        expr: e,
                        label: None,
                        span: *bspan,
                    });
                    map.insert(x.clone(), Subst::Name(q(x)));
                }
            }
        }
        for x in &sets {
            if map.contains_key(x) {
                continue;
            }
            if declared.contains(x) {
                map.insert(x.clone(), Subst::Name(x.clone()));
            } else {
                map.insert(x.clone(), Subst::Name(q(x)));
            }
        }
        for x in inputs.iter().chain(constants.iter()).chain(computed.iter()) {
            map.entry(x.clone()).or_insert_with(|| Subst::Name(q(x)));
        }
        // a name of the component that a bound variable of its formulas also takes would change meaning
        let targets: BTreeSet<String> = map
            .values()
            .filter_map(|s| match s {
                Subst::Name(n) => Some(n.clone()),
                Subst::Expr(_) => None,
            })
            .collect();

        for s in body {
            match s {
                StmtAst::LetBe { names, kind, span } => {
                    let new: Vec<String> = names
                        .iter()
                        .filter_map(|n| match &map[n] {
                            Subst::Name(m) if m == &q(n) => Some(m.clone()),
                            _ => None,
                        })
                        .collect();
                    if !new.is_empty() {
                        declared.extend(new.iter().cloned());
                        out.push(StmtAst::LetBe {
                            names: new,
                            kind: kind.clone(),
                            span: *span,
                        });
                    }
                }
                StmtAst::Let { decls, span, .. } => {
                    let mut new = Vec::new();
                    for d in decls {
                        match d {
                            DeclAst::Domain {
                                names,
                                domain,
                                unit,
                                aliases,
                                span: dspan,
                            } => {
                                let keep: Vec<String> = names
                                    .iter()
                                    .filter_map(|n| match &map[n] {
                                        Subst::Name(m) if m == &q(n) => Some(m.clone()),
                                        _ => None,
                                    })
                                    .collect();
                                if keep.is_empty() {
                                    continue;
                                }
                                let mut domain = domain.clone();
                                rename_domain(&mut domain, &map);
                                new.push(DeclAst::Domain {
                                    names: keep,
                                    domain,
                                    unit: unit.clone(),
                                    aliases: aliases.iter().map(|a| q(a)).collect(),
                                    span: *dspan,
                                });
                            }
                            DeclAst::Value { name, expr, span: vspan } => {
                                let mut expr = expr.clone();
                                walk_expr(&mut expr, &mut |e| rename(e, &map));
                                new.push(DeclAst::Value {
                                    name: q(name),
                                    expr,
                                    span: *vspan,
                                });
                            }
                            DeclAst::Tuples { .. } => {}
                        }
                    }
                    if !new.is_empty() {
                        out.push(StmtAst::Let {
                            decls: new,
                            quantifier: None,
                            span: *span,
                        });
                    }
                }
                StmtAst::Define { lhs, expr, label, span } => {
                    let mut expr = expr.clone();
                    if let Some(v) = bound_capture(&expr, &targets) {
                        self.refuse(*span, o, component, text!("a variable `${v}` that a binding also names", v));
                        continue;
                    }
                    walk_expr(&mut expr, &mut |e| rename(e, &map));
                    let lhs = match lhs {
                        DefineLhs::Single(n) => DefineLhs::Single(q(n)),
                        DefineLhs::Multi(ns) => DefineLhs::Multi(ns.iter().map(|n| q(n)).collect()),
                        other => other.clone(),
                    };
                    out.push(StmtAst::Define {
                        lhs,
                        expr,
                        label: label.clone(),
                        span: *span,
                    });
                }
                StmtAst::Stored {
                    component: stored,
                    occurrence,
                    names,
                    outputs,
                    ..
                } => {
                    let names = names
                        .iter()
                        .map(|(n, e)| {
                            let mut e = e.clone();
                            walk_expr(&mut e, &mut |x| rename(x, &map));
                            (n.clone(), e)
                        })
                        .collect();
                    let outputs = outputs
                        .iter()
                        .map(|(n, d)| {
                            let mut d = d.clone();
                            rename_domain(&mut d, &map);
                            let n = match map.get(n) {
                                Some(Subst::Name(m)) => m.clone(),
                                _ => q(n),
                            };
                            (n, d)
                        })
                        .collect();
                    out.push(StmtAst::Stored {
                        component: stored.clone(),
                        occurrence: if occurrence.is_empty() { o.to_string() } else { q(occurrence) },
                        names,
                        outputs,
                        span,
                    });
                }
                _ => {}
            }
        }
        (self.diags.len() == before).then_some(out)
    }

    fn refuse(&mut self, span: Span, o: &str, component: &str, what: impl Into<Text>) {
        let what: Text = what.into();
        self.error(
            span,
            text!("`${component}`, used as `${o}`, has ${what}: a component has only declarations and formulas (Language.md 11.10)", component, o, what = @what),
        );
    }
}

/// True when `e` has a sum or a product over an index, or a name with a subscript.
fn has_index(e: &ExprAst) -> bool {
    let mut found = false;
    visit(e, &mut |x| {
        if matches!(x, ExprAst::BigOp { .. }) {
            found = true;
        }
    });
    found
}

/// A variable bound in `e` (by `Σ`, `Π`) that is also a name the bindings give: none in phase one, since sums are
/// refused, but kept so that the refusal is said if they come.
fn bound_capture(e: &ExprAst, targets: &BTreeSet<String>) -> Option<String> {
    let mut hit = None;
    visit(e, &mut |x| {
        if let ExprAst::BigOp { var, tuple, .. } = x {
            for v in std::iter::once(var).chain(tuple.iter()) {
                if targets.contains(v) && hit.is_none() {
                    hit = Some(v.clone());
                }
            }
        }
    });
    hit
}

/// Renames the names of a component in one expression node (the walk goes to the children).
fn rename(e: &mut ExprAst, map: &HashMap<String, Subst>) {
    match e {
        ExprAst::Ident { name, span } => match map.get(name.as_str()) {
            Some(Subst::Name(n)) => *name = n.clone(),
            Some(Subst::Expr(x)) => {
                let mut x = x.clone();
                set_span(&mut x, *span);
                *e = x;
            }
            None => {}
        },
        ExprAst::Call { callee, .. } => {
            if let Some(Subst::Name(n)) = map.get(callee.as_str()) {
                *callee = n.clone();
            }
        }
        _ => {}
    }
}

fn set_span(e: &mut ExprAst, at: Span) {
    if let ExprAst::Number { span, .. } = e {
        *span = at;
    }
}

/// Reads a qualified name of a bound input as what it is bound to (`right.W` is `left.W`).
fn rename_qualified(e: &mut ExprAst, resolved: &HashMap<String, Subst>) {
    if let ExprAst::Ident { name, span } = e
        && name.contains('.')
    {
        match resolved.get(name.as_str()) {
            Some(Subst::Name(n)) => *name = n.clone(),
            Some(Subst::Expr(x)) => {
                let mut x = x.clone();
                set_span(&mut x, *span);
                *e = x;
            }
            None => {}
        }
    }
}

fn rename_unknowns(s: &mut StmtAst, resolved: &HashMap<String, Subst>) {
    if let StmtAst::Objective { unknowns, .. } = s {
        for u in unknowns {
            for n in &mut u.names {
                if let Some(Subst::Name(m)) = resolved.get(n.as_str()) {
                    *n = m.clone();
                }
            }
        }
    }
}

fn rename_domain(d: &mut DomainAst, map: &HashMap<String, Subst>) {
    for s in &mut d.shape {
        match map.get(s.as_str()) {
            Some(Subst::Name(n)) => *s = n.clone(),
            Some(Subst::Expr(ExprAst::Number { value, .. })) => *s = format!("{value}"),
            _ => {}
        }
    }
    match &mut d.kind {
        DomainKind::Interval(a, b) => {
            walk_expr(a, &mut |e| rename(e, map));
            walk_expr(b, &mut |e| rename(e, map));
        }
        DomainKind::Product(ds) => ds.iter_mut().for_each(|x| rename_domain(x, map)),
        DomainKind::SetExpr(e) => walk_expr(e, &mut |x| rename(x, map)),
        _ => {}
    }
}

/// Applies `f` to every node of `e`, children first.
fn walk_expr(e: &mut ExprAst, f: &mut dyn FnMut(&mut ExprAst)) {
    match e {
        ExprAst::Tuple { items, .. } | ExprAst::SetLit { items, .. } | ExprAst::OrderedLit { items, .. } => {
            items.iter_mut().for_each(|x| walk_expr(x, f))
        }
        ExprAst::MatrixLit { rows, .. } => rows.iter_mut().flatten().for_each(|x| walk_expr(x, f)),
        ExprAst::Interval { low, high, .. } => {
            walk_expr(low, f);
            walk_expr(high, f);
        }
        ExprAst::Call { data_args, role_args, .. } => {
            data_args.iter_mut().chain(role_args.iter_mut()).for_each(|a| walk_expr(&mut a.value, f))
        }
        ExprAst::Index { target, indices, .. } => {
            walk_expr(target, f);
            for i in indices {
                walk_expr(&mut i.start, f);
                if let Some(end) = &mut i.end {
                    walk_expr(end, f);
                }
            }
        }
        ExprAst::Norm { expr, .. }
        | ExprAst::Abs { expr, .. }
        | ExprAst::Sqrt { expr, .. }
        | ExprAst::Unary { expr, .. }
        | ExprAst::Postfix { expr, .. } => walk_expr(expr, f),
        ExprAst::BigOp { set, body, .. } => {
            walk_expr(set, f);
            walk_expr(body, f);
        }
        ExprAst::Binary { left, right, .. } => {
            walk_expr(left, f);
            walk_expr(right, f);
        }
        ExprAst::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            walk_expr(cond, f);
            walk_expr(then_branch, f);
            walk_expr(else_branch, f);
        }
        ExprAst::Number { .. } | ExprAst::Ident { .. } | ExprAst::StringLit { .. } => {}
    }
    f(e);
}

fn visit(e: &ExprAst, f: &mut dyn FnMut(&ExprAst)) {
    let mut c = e.clone();
    walk_expr(&mut c, &mut |x| f(x));
}

/// Applies `f` to the expressions of a statement of the definition that uses components.
fn walk_stmt(s: &mut StmtAst, f: &mut dyn FnMut(&mut ExprAst)) {
    match s {
        StmtAst::Let { decls, quantifier, .. } => {
            for d in decls {
                match d {
                    DeclAst::Value { expr, .. } => walk_expr(expr, f),
                    DeclAst::Tuples { members: Some(m), .. } => walk_expr(m, f),
                    _ => {}
                }
            }
            if let Some(q) = quantifier {
                walk_expr(&mut q.set, f);
            }
        }
        StmtAst::Define { expr, .. } => walk_expr(expr, f),
        StmtAst::Objective { expr, unknowns, .. } => {
            walk_expr(expr, f);
            for u in unknowns {
                u.bounds.iter_mut().for_each(|b| walk_expr(b, f));
            }
        }
        StmtAst::Constraints { items, .. } => {
            for c in items {
                walk_expr(&mut c.relation, f);
                if let Some(q) = &mut c.quantifier {
                    walk_expr(&mut q.set, f);
                }
            }
        }
        StmtAst::Forall { body, .. } => body.iter_mut().for_each(|b| walk_stmt(b, f)),
        StmtAst::Equation { relations, domain, .. } => {
            relations.iter_mut().for_each(|r| walk_expr(r, f));
            if let Some(d) = domain {
                walk_expr(d, f);
            }
        }
        StmtAst::Event { relation, .. } => walk_expr(relation, f),
        StmtAst::PatchConditions { conditions, .. } => {
            conditions
                .iter_mut()
                .filter_map(|c| c.relation.as_mut())
                .for_each(|r| walk_expr(r, f));
        }
        StmtAst::Stored { names, .. } => {
            for (_, e) in names {
                walk_expr(e, f);
            }
        }
        StmtAst::LetBe { .. } | StmtAst::Opaque { .. } | StmtAst::Uses { .. } | StmtAst::Bind { .. } => {}
    }
}

#[allow(dead_code)]
fn first_span(stmts: &[StmtAst]) -> Option<Span> {
    stmts.first().map(stmt_span)
}

#[cfg(test)]
mod tests {
    use crate::vocab::seed::SeedVocabulary;
    use crate::{Options, Translation, translate};
    use std::path::PathBuf;

    const DENSE: &str = "definition Dense \"One layer\" : DeepLearningModel\n  let I, O be sets\n  let x ∈ ℝ^I, W ∈ ℝ^{O×I}, c ∈ ℝ^O\n  y ≔ tanh(W x + c)\n";

    fn run(src: &str, opts: &Options) -> Result<Translation, Vec<String>> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        translate(src, "c.math", &vocab, opts).map_err(|ds| ds.iter().map(|d| format!("{} {}", d.code, d.message)).collect())
    }

    fn ok(src: &str) -> String {
        run(src, &Options::default()).unwrap_or_else(|e| panic!("{}", e.join("\n"))).xml
    }

    fn refused(src: &str, opts: &Options, words: &str) {
        let errors = run(src, opts).err().unwrap_or_else(|| panic!("translated:\n{src}"));
        assert!(
            errors.iter().any(|e| e.starts_with("M039") && e.contains(words)),
            "no M039 with `{words}` in {errors:#?}"
        );
    }

    fn two(body: &str) -> String {
        format!("{DENSE}\ndefinition Two : DeepLearningModel, Inference\n  let I, O be sets\n  let a ∈ ℝ^I, b ∈ ℝ^I\n{body}\nmodel t ≔ Two solved by Direct\n")
    }

    #[test]
    fn a_component_used_twice_has_its_inputs_twice() {
        let xml = ok(&two("  uses Dense as p, q\n  p: x = a\n  q: x = b\n  s ≔ p.y + q.y"));
        for id in ["Two_p.W", "Two_q.W", "Two_p.c", "Two_q.c", "Two_p.y", "Two_q.y"] {
            assert!(xml.contains(&format!("tensorId=\"{id}\"")), "no {id}");
        }
        assert!(!xml.contains("tensorId=\"Two_p.x\""), "a bound input is the symbol it is bound to");
        assert!(xml.contains("operandTensorId=\"Two_a\"") && xml.contains("operandTensorId=\"Two_b\""));
        // the bill, in the order written; Dense, used only as a component, is written in full as any definition
        assert!(xml.contains("mathModelDefCompositionId=\"Two_p\" mathModelDefId=\"Two\" toMathModelDefId=\"Dense\" compositionTypeEnumId=\"MdctComponent\" occurrenceName=\"p\" sequenceNum=\"1\""));
        assert!(xml.contains("mathModelDefCompositionId=\"Two_q\"") && xml.contains("occurrenceName=\"q\" sequenceNum=\"2\""));
        assert!(xml.contains("<moqui.math.MathModelDef mathModelDefId=\"Dense\""));
        // its own records, readable from the database on their own (Language.md 11.10): the copies do not read them
        assert!(xml.contains("tensorId=\"Dense_W\"") && xml.contains("mathModelDefId=\"Dense\" sequenceNum="));
        assert_eq!(xml.matches("operandTensorId=\"Dense_W\"").count(), 1, "only Dense's own formula reads Dense_W");
    }

    #[test]
    fn weights_bound_to_another_occurrence_are_one_record() {
        let xml = ok(&two("  uses Dense as left, right\n  left: x = a\n  right: x = b, W = left.W, c = left.c\n  d ≔ ‖left.y − right.y‖²"));
        assert!(!xml.contains("tensorId=\"Two_right.W\"") && !xml.contains("tensorId=\"Two_right.c\""));
        assert_eq!(xml.matches("operandTensorId=\"Two_left.W\"").count(), 2, "both occurrences read left.W");
        // `right.W` written in a formula of the composite is `left.W`
        let xml = ok(&two("  uses Dense as left, right\n  left: x = a\n  right: x = b, W = left.W, c = left.c\n  d ≔ ‖right.W‖"));
        assert!(xml.contains("operandTensorId=\"Two_left.W\""));
    }

    #[test]
    fn an_expression_bound_to_an_input_is_computed_once() {
        let xml = ok(&two("  uses Dense as p\n  p: x = a + b\n  s ≔ p.y"));
        assert!(xml.contains("transformationId=\"Two_p.x\""), "the expression is the symbol p.x");
        assert!(xml.contains("operandTensorId=\"Two_p.x\"") || xml.contains("operandTransformationId=\"Two_p.x\""));
    }

    #[test]
    fn a_component_may_use_components() {
        let src = format!(
            "{DENSE}\ndefinition Block : DeepLearningModel\n  let I be sets\n  let x ∈ ℝ^I\n  uses Dense as inner\n  inner: x = x, O = I\n  y ≔ x + inner.y\n\ndefinition Net : DeepLearningModel, Inference\n  let I be sets\n  let a ∈ ℝ^I\n  uses Block as b1, b2\n  b1: x = a\n  b2: x = b1.y\n  out ≔ b2.y\nmodel n ≔ Net solved by Direct\n"
        );
        let xml = ok(&src);
        for id in ["Net_b1.inner.W", "Net_b2.inner.W", "Net_b1.y", "Net_b2.inner.y"] {
            assert!(xml.contains(&format!("tensorId=\"{id}\"")), "no {id}");
        }
        assert!(xml.contains("mathModelDefCompositionId=\"Block_inner\""));
        assert!(xml.contains("mathModelDefCompositionId=\"Net_b1\""));
    }

    #[test]
    fn names_that_would_collide_without_the_dot_stay_apart() {
        // `u_v.W` and `u.v_W` are both `u_v_W` without their dots
        let src = "definition C : DeepLearningModel\n  let I be sets\n  let W ∈ ℝ^I, v_W ∈ ℝ^I\n  y ≔ W + v_W\n\ndefinition Two : DeepLearningModel, Inference\n  let I be sets\n  uses C as u_v, u\n  s ≔ u_v.y + u.y\nmodel t ≔ Two solved by Direct\n";
        let xml = ok(src);
        assert!(xml.contains("tensorId=\"Two_u_v.W\"") && xml.contains("tensorId=\"Two_u.v_W\""));
        let xml = ok(&two("  uses Dense as α\n  α: x = a\n  s ≔ α.y"));
        assert!(xml.contains("tensorId=\"Two_alpha.W\""), "a Greek occurrence is spelled as any name");
    }

    #[test]
    fn the_wrong_texts_are_refused_and_write_nothing() {
        let o = Options::default();
        refused(&two("  uses Nothing as p\n  s ≔ p.y"), &o, "neither a definition of this text nor one of the database");
        refused(&two("  uses Dense as p, p\n  p: x = a\n  s ≔ p.y"), &o, "written twice");
        refused(&two("  uses Dense as a\n  s ≔ a.y"), &o, "the name of a symbol");
        refused(&two("  uses Dense as p\n  p: x = a, x = b\n  s ≔ p.y"), &o, "bound twice");
        refused(&two("  uses Dense as p\n  p: y = a\n  s ≔ p.y"), &o, "an output of");
        refused(&two("  uses Dense as p\n  p: z = a\n  s ≔ p.y"), &o, "not a name of");
        refused(&two("  uses Dense as p\n  q: x = a\n  s ≔ p.y"), &o, "not an occurrence");
        refused(&two("  uses Dense as p, q\n  p: x = a, W = q.W\n  q: x = b, W = p.W\n  s ≔ p.y"), &o, "go round");
        let with_min = DENSE.replace("  y ≔ tanh(W x + c)\n", "  y ≔ tanh(W x + c)\n  min_{W ∈ ℝ^{O×I}} ‖y‖\n");
        refused(&format!("{with_min}\ndefinition Two : DeepLearningModel, Inference\n  let I, O be sets\n  let a ∈ ℝ^I\n  uses Dense as p\n  p: x = a\n  s ≔ p.y\nmodel t ≔ Two solved by Direct\n"), &o, "an objective");
        let selfish = "definition A : DeepLearningModel\n  let I be sets\n  let x ∈ ℝ^I\n  uses B as b\n  y ≔ b.y\n\ndefinition B : DeepLearningModel\n  let I be sets\n  let x ∈ ℝ^I\n  uses A as a\n  y ≔ a.y\n";
        refused(selfish, &o, "uses itself");
        refused(&two("  let L = {1, 2}\n  uses Dense as p_ℓ, ℓ ∈ L\n  s ≔ a"), &o, "has no order");
        let limits = Options { composition: super::Limits { depth: 8, occurrences: 1, statements: 100_000 }, ..Default::default() };
        refused(&two("  uses Dense as p, q\n  p: x = a\n  q: x = b\n  s ≔ p.y + q.y"), &limits, "composition-max-occurrences");
        let limits = Options { composition: super::Limits { depth: 8, occurrences: 1000, statements: 5 }, ..Default::default() };
        refused(&two("  uses Dense as p, q\n  p: x = a\n  q: x = b\n  s ≔ p.y + q.y"), &limits, "composition-max-statements");
    }

    /// The depth of a tree of components is that of its `uses`, whatever the order the definitions come in: a
    /// definition expanded first, as a component of another, does not let a deeper tree through.
    #[test]
    fn the_limit_of_depth_does_not_depend_on_the_order_of_the_definitions() {
        let leaf = "definition D : DeepLearningModel\n  let I be sets\n  let x ∈ ℝ^I\n  y ≔ tanh(x)\n";
        let level = |k: usize| {
            let below = if k == 1 { "D".to_string() } else { format!("C{}", k - 1) };
            format!("definition C{k} : DeepLearningModel\n  let I be sets\n  let x ∈ ℝ^I\n  uses {below} as u\n  u: x = x\n  y ≔ u.y\n")
        };
        let opts = Options { composition: super::Limits { depth: 2, occurrences: 1000, statements: 100_000 }, ..Default::default() };
        let orders: [Vec<String>; 3] = [
            vec![leaf.into(), level(1), level(2), level(3)],
            vec![level(3), level(2), level(1), leaf.into()],
            vec![level(1), level(2), leaf.into(), level(3)],
        ];
        let mut seen: Option<Vec<String>> = None;
        for order in orders {
            let mut errors = run(&order.join("\n"), &opts).err().expect("C3 is three levels deep");
            errors.sort();
            assert!(errors.iter().any(|e| e.starts_with("M039") && e.contains("`C3` are more than 2 deep")), "{errors:#?}");
            assert!(!errors.iter().any(|e| e.contains("`C2`")), "C2 is two levels deep: {errors:#?}");
            if let Some(first) = &seen {
                assert_eq!(first, &errors, "the same diagnostics in any order");
            }
            seen = Some(errors);
        }
        // within the limit in any order
        let fine = Options { composition: super::Limits { depth: 3, occurrences: 1000, statements: 100_000 }, ..Default::default() };
        assert!(run(&[level(3), level(2), level(1), leaf.into()].join("\n"), &fine).is_ok());
    }

    #[test]
    fn a_text_without_components_is_not_changed() {
        let src = "definition A : DeepLearningModel, Inference\n  let I be sets\n  let x ∈ ℝ^I\n  y ≔ tanh(x)\nmodel a ≔ A solved by Direct\n";
        let xml = ok(src);
        assert!(!xml.contains("MathModelDefComposition"));
    }
}

/// The interface of a component of the database (Language.md 11.11), read from its `MathModelData`: `let … be sets`
/// for its sets, a declaration for each input and constant, and one `StmtAst::Stored` with its computed symbols.
/// The names of the component map to themselves; the expansion renames them as it renames a text's.
fn interface(st: &StoredDefinition) -> Vec<StmtAst> {
    type Fields = std::collections::BTreeMap<String, String>;
    let span = Span::default();
    let get = |a: &Fields, f: &str| a.get(f).filter(|v| !v.is_empty()).cloned();
    let one = |entity: &str, field: &str, id: &str| -> Option<&Fields> {
        st.records.iter().find(|(e, a)| e == entity && a.get(field).map(String::as_str) == Some(id)).map(|(_, a)| a)
    };
    let int = |a: &Fields, f: &str| get(a, f).and_then(|v| v.parse::<f64>().ok()).map(|v| v as i64);
    let elem = |a: &Fields| match get(a, "dataTypeEnumId").as_deref() {
        Some("DtInt64") => DomainKind::Int,
        Some("DtBool") => DomainKind::Bool,
        Some("DtComplex128" | "DtComplex64") => DomainKind::Complex,
        _ => DomainKind::Real,
    };
    // the domain of an array record: its element and its axes by the set they run over or their size
    let domain = |entity: &str, id: &str| -> Option<DomainAst> {
        let short = entity.rsplit('.').next()?;
        let key = short[..1].to_ascii_lowercase() + &short[1..] + "Id";
        let a = one(entity, &key, id)?;
        let shape = match short {
            "Tensor" => {
                let mut axes: Vec<&Fields> = st
                    .records
                    .iter()
                    .filter(|(e, x)| e == "moqui.math.TensorAxis" && x.get("tensorId").map(String::as_str) == Some(id))
                    .map(|(_, x)| x)
                    .collect();
                axes.sort_by_key(|x| int(x, "axisIndex").unwrap_or(0));
                axes.iter()
                    .map(|x| match (get(x, "refEntityName").as_deref(), get(x, "label")) {
                        (Some("moqui.basic.EnumerationType"), Some(l)) => l,
                        _ => int(x, "axisSize").unwrap_or(-1).to_string(),
                    })
                    .collect()
            }
            "Vector" => vec![int(a, "dimension").unwrap_or(-1).to_string()],
            "Matrix" => vec![int(a, "rows").unwrap_or(-1).to_string(), int(a, "cols").unwrap_or(-1).to_string()],
            _ => Vec::new(),
        };
        Some(DomainAst { kind: elem(a), shape, span })
    };
    let mut links: Vec<&Fields> = st
        .records
        .iter()
        .filter(|(e, a)| e == "moqui.math.MathModelData" && a.get("mathModelDefId") == Some(&st.def))
        .map(|(_, a)| a)
        .collect();
    links.sort_by_key(|a| int(a, "sequenceNum").unwrap_or(0));
    let array = |a: &Fields| -> Option<(&'static str, String)> {
        [("moqui.math.Tensor", "tensorId"), ("moqui.math.Matrix", "matrixId"), ("moqui.math.Vector", "vectorId")]
            .into_iter()
            .find_map(|(e, f)| get(a, f).map(|id| (e, id)))
    };
    let (mut sets, mut stmts, mut names) = (Vec::new(), Vec::new(), Vec::new());
    let name = |n: &str, names: &mut Vec<(String, ExprAst)>| {
        names.push((n.to_string(), ExprAst::Ident { name: n.to_string(), span }));
    };
    for l in &links {
        match (get(l, "dataTypeEnumId").as_deref(), get(l, "purposeEnumId").as_deref()) {
            (Some("MmdtIndexType"), _) => {
                if let Some(n) = get(l, "indexEnumTypeId")
                    .and_then(|id| one("moqui.basic.EnumerationType", "enumTypeId", &id).and_then(|t| get(t, "description")))
                {
                    name(&n, &mut names);
                    sets.push(n);
                }
            }
            (Some("MmdtParameter"), _) => {
                let Some(p) = get(l, "parameterId").and_then(|id| one("moqui.math.Parameter", "parameterId", &id)) else {
                    continue;
                };
                let Some(alias) = get(p, "parameterAlias") else { continue };
                name(&alias, &mut names);
                match get(p, "numericValue").and_then(|v| v.parse::<f64>().ok()) {
                    Some(v) => stmts.push(StmtAst::Let {
                        decls: vec![DeclAst::Value {
                            name: alias,
                            expr: ExprAst::Number { value: v, unit: None, span },
                            span,
                        }],
                        quantifier: None,
                        span,
                    }),
                    None => {
                        let integer = get(p, "parameterDefId")
                            .and_then(|d| one("moqui.math.ParameterDef", "parameterDefId", &d).and_then(|x| get(x, "parameterTypeEnumId")))
                            .is_some_and(|t| t == "PtNumberInteger");
                        let kind = if integer { DomainKind::Int } else { DomainKind::Real };
                        stmts.push(StmtAst::Let {
                            decls: vec![DeclAst::Domain {
                                names: vec![alias],
                                domain: DomainAst { kind, shape: Vec::new(), span },
                                unit: get(p, "parameterUomId"),
                                aliases: Vec::new(),
                                span,
                            }],
                            quantifier: None,
                            span,
                        });
                    }
                }
            }
            (_, Some("MmdpModelInputs")) => {
                let Some((entity, id)) = array(l) else { continue };
                let (Some(sym), Some(d)) = (one(entity, &format!("{}Id", short_key(entity)), &id).and_then(|a| get(a, "symbol")), domain(entity, &id))
                else {
                    continue;
                };
                name(&sym, &mut names);
                stmts.push(StmtAst::Let {
                    decls: vec![DeclAst::Domain {
                        names: vec![sym],
                        domain: d,
                        unit: get(l, "uomId"),
                        aliases: Vec::new(),
                        span,
                    }],
                    quantifier: None,
                    span,
                });
            }
            (Some("MmdtTransformation"), None) => {
                let Some(t) = get(l, "transformationId").and_then(|id| one("moqui.math.Transformation", "transformationId", &id)) else {
                    continue;
                };
                let Some(sym) = get(t, "symbol") else { continue };
                let result = [("moqui.math.Tensor", "resultTensorId"), ("moqui.math.Matrix", "resultMatrixId"), ("moqui.math.Vector", "resultVectorId")]
                    .into_iter()
                    .find_map(|(e, f)| get(t, f).map(|id| (e, id)));
                let d = match result {
                    Some((e, id)) => domain(e, &id),
                    None => Some(DomainAst { kind: DomainKind::Real, shape: Vec::new(), span }),
                };
                if let Some(d) = d {
                    name(&sym, &mut names);
                    // one statement for each computed symbol, in the component's order among its inputs: the
                    // definition's links come in the order of the text with the component written in it
                    stmts.push(StmtAst::Stored {
                        component: st.def.clone(),
                        occurrence: String::new(),
                        names: Vec::new(),
                        outputs: vec![(sym, d)],
                        span,
                    });
                }
            }
            _ => {}
        }
    }
    let mut body = Vec::new();
    if !sets.is_empty() {
        body.push(StmtAst::LetBe { names: sets, kind: "sets".to_string(), span });
    }
    for mut s in stmts {
        if let StmtAst::Stored { names: n, .. } = &mut s {
            n.clone_from(&names);
        }
        body.push(s);
    }
    body
}

/// `moqui.math.Tensor` → `tensor`: the start of the record's key field.
fn short_key(entity: &str) -> String {
    let short = entity.rsplit('.').next().unwrap_or_default();
    short[..1].to_ascii_lowercase() + &short[1..]
}

/// The `releaseStatusId` of a component of the database, from its `MathModelDef` record.
fn release_status(st: &StoredDefinition) -> Option<String> {
    st.records
        .iter()
        .find(|(e, a)| e == "moqui.math.MathModelDef" && a.get("mathModelDefId") == Some(&st.def))
        .and_then(|(_, a)| a.get("releaseStatusId"))
        .filter(|s| !s.is_empty())
        .cloned()
}
