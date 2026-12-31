//! The expansion of the components (Language.md 11.10): `uses D as o` copies the declarations and formulas of `D`
//! into the definition that uses it, with the inputs of `o` bound and the rest named `o.x`, before any other pass
//! reads the definition. A definition is one `MathModel` and one run whatever components it is made of.

use crate::ast::*;
use crate::diag::{Diagnostic, Span, codes};
use crate::lower::StoredDefinition;

pub(crate) mod arrows;
mod indexed;
pub(crate) mod patterns;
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
    /// The `uomId` of a unit as a text writes it (`m`) or as the database holds it (`LEN_m`): units are compared by it.
    unit_id: &'a dyn Fn(&str) -> String,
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
    /// For each occurrence of the definition being expanded, its inputs bound to a symbol and its free sets.
    bound: HashMap<String, (Vec<BoundInputAst>, Vec<String>)>,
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
    unit_id: &dyn Fn(&str) -> String,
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
        unit_id,
        warnings: Vec::new(),
        warned: Default::default(),
        done: HashMap::new(),
        diags: Vec::new(),
        bound: HashMap::new(),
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
    /// `uses D(A, B) as o`: the operations of the formals of `D`, in their order (Language.md 11.13).
    operations: Vec<String>,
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
                operations,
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
                            operations: operations.clone(),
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
        // each function of the composite with a rule, and the unit of its variable (Language.md 11.13)
        let functions: BTreeMap<String, Option<String>> = refs
            .iter()
            .filter_map(|s| match s {
                StmtAst::Define { lhs: DefineLhs::Function { name, args }, .. } => {
                    let owned: Vec<StmtAst> = refs.iter().map(|s| (*s).clone()).collect();
                    Some((name.clone(), args.first().and_then(|a| unit_of(&owned, a).flatten())))
                }
                _ => None,
            })
            .collect();
        let mut bill_extra: Vec<CompositionAst> = Vec::new();
        for o in &order {
            let occ = &occs[o];
            let (component, span, at) = (occ.component.clone(), occ.span, occ.at);
            let mut bindings = occ.bindings.clone();
            let operations = occ.operations.clone();
            let Some((body, inner)) = self.flat(&component, stack, span) else {
                continue;
            };
            let ops = self.operations(o, &component, span, &body, &mut bindings, &operations, &functions, &def.name, stack);
            for (f, op) in &ops {
                if let Operation::Definition { name, .. } = op {
                    bill_extra.push(CompositionAst {
                        occurrence: format!("{o}.{f}"),
                        component: name.clone(),
                        span,
                        bound: Vec::new(),
                        free: Vec::new(),
                    });
                }
            }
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
            if let Some(out) = self.occurrence(o, &component, span, &body, &bindings, &resolved, &mut declared_sets, &ops) {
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
            .map(|o| {
                let (bound, free) = self.bound.remove(o).unwrap_or_default();
                CompositionAst {
                    occurrence: o.clone(),
                    component: occs[o].component.clone(),
                    span: occs[o].span,
                    bound,
                    free,
                }
            })
            .chain(bill_extra)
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
        ops: &HashMap<String, Operation>,
    ) -> Option<Vec<StmtAst>> {
        let before = self.diags.len();
        let formals: Vec<String> = body
            .iter()
            .filter_map(|s| match s {
                StmtAst::Opaque { name, formal: true, .. } => Some(name.clone()),
                _ => None,
            })
            .collect();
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
                StmtAst::Opaque { formal: true, .. } => {}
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
        // `o: F.W = M`: an input of the operation bound to the formal `F` (Language.md 11.13)
        let mut inner: HashMap<String, Vec<(String, ExprAst, Span)>> = HashMap::new();
        for (x, e, bspan) in bindings {
            if formals.contains(x) {
                continue;
            }
            if let Some((f, w)) = x.split_once('.').filter(|(f, _)| formals.iter().any(|g| g == f)) {
                match ops.get(f) {
                    Some(Operation::Definition { .. }) => inner.entry(f.to_string()).or_default().push((w.to_string(), e.clone(), *bspan)),
                    Some(Operation::Named(n)) => self.formal_error(
                        *bspan,
                        text!("`${o}: ${x}`: `${f}` is bound to `${n}`, which has no input `${w}` (Language.md 11.13)", o, x, f, n, w),
                    ),
                    None => {}
                }
                continue;
            }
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
        // the inputs bound to a symbol, with the axes of their declaration renamed: the translation, which knows the
        // symbol's sets, checks them (Language.md 5)
        let mut bound_inputs = Vec::new();
        for (x, e, bspan) in bindings {
            let (ExprAst::Ident { .. }, Some(Subst::Name(argument))) = (e, map.get(x)) else { continue };
            if !inputs.contains(x) || argument == &q(x) {
                continue;
            }
            let declared = body.iter().find_map(|s| match s {
                StmtAst::Let { decls, .. } => decls.iter().find_map(|d| match d {
                    DeclAst::Domain { names, domain, .. } if names.contains(x) => Some(domain.clone()),
                    _ => None,
                }),
                _ => None,
            });
            if let Some(mut domain) = declared {
                rename_domain(&mut domain, &map);
                bound_inputs.push(BoundInputAst { input: x.clone(), argument: argument.clone(), axes: domain.shape, span: *bspan });
            }
        }
        let free: Vec<String> = sets.iter().filter(|x| matches!(&map[*x], Subst::Name(m) if m == &q(x))).map(|x| q(x)).collect();
        self.bound.insert(o.to_string(), (bound_inputs, free));
        // a name of the component that a bound variable of its formulas also takes would change meaning
        let targets: BTreeSet<String> = map
            .values()
            .filter_map(|s| match s {
                Subst::Name(n) => Some(n.clone()),
                Subst::Expr(_) => None,
            })
            .collect();

        // how many times each formal is applied: once, its copy is `o.F`; more, `o.F_1`, `o.F_2` (Language.md 11.13)
        let mut counts: HashMap<String, usize> = HashMap::new();
        for s in body {
            if let StmtAst::Stored { applications, .. } = s {
                for (_, f, _) in applications.iter().filter(|(_, f, _)| formals.contains(f)) {
                    *counts.entry(f.clone()).or_default() += 1;
                }
            }
            if let StmtAst::Define { expr, .. } = s {
                visit(expr, &mut |e| {
                    if let ExprAst::Call { callee, .. } = e
                        && formals.contains(callee)
                    {
                        *counts.entry(callee.clone()).or_default() += 1;
                    }
                });
            }
        }
        let mut applied: HashMap<String, usize> = HashMap::new();
        for s in body {
            match s {
                StmtAst::LetBe { names, kind, space, span } => {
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
                            space: space.clone(),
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
                    if !formals.is_empty() {
                        let ctx = Applications { o, map: &map, resolved, ops, inner: &inner, counts: &counts, span: *span };
                        let mut done = std::mem::take(&mut applied);
                        let pre = self.apply_formals(&mut expr, &ctx, &mut done, declared);
                        applied = done;
                        out.extend(pre);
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
                    applications,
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
                    // each application of a formal of a component of the database: copied as the text copies
                    // `F(a)`, and the application reads the value of the copy (Language.md 11.13)
                    let (mut values, mut pre) = (Vec::new(), Vec::new());
                    // an application whose argument is another application comes after it (`F(G(z))`: `G` first)
                    let mut pending: Vec<&(String, String, String)> = applications.iter().collect();
                    let mut ordered = Vec::new();
                    while !pending.is_empty() {
                        let ready = |a: &&(String, String, String)| {
                            a.2.strip_prefix('@').is_none_or(|inner| !pending.iter().any(|p| p.0 == inner))
                        };
                        let (now, later): (Vec<_>, Vec<_>) = pending.iter().copied().partition(|a| ready(a));
                        if now.is_empty() {
                            ordered.extend(later);
                            break;
                        }
                        ordered.extend(now);
                        pending = later;
                    }
                    for (tid, f, argument) in ordered {
                        if f.is_empty() {
                            // the application of a component inside this one, bound by its own use already: its
                            // value is named as this occurrence names it
                            let v = match map.get(argument) {
                                Some(Subst::Name(m)) => m.clone(),
                                _ => q(argument),
                            };
                            values.push((tid.clone(), String::new(), v));
                            continue;
                        }
                        if !formals.contains(f) {
                            continue;
                        }
                        if argument.is_empty() {
                            self.formal_error(
                                span,
                                text!(
                                    "`${o}`: `${f}` of `${component}`, a component of the database, is applied to an expression, which has no name to bind; write the expression as a formula of `${component}` and apply `${f}` to it (Language.md 11.13)",
                                    o,
                                    f = f.as_str(),
                                    component
                                ),
                            );
                            continue;
                        }
                        let arg = if let Some(inner) = argument.strip_prefix('@') {
                            // the value the inner application was given: already a name of the definition
                            match values.iter().find(|(t, ..): &&(String, String, String)| t == inner) {
                                Some((_, _, v)) => ExprAst::Ident { name: v.clone(), span },
                                None => {
                                    self.formal_error(
                                        span,
                                        text!(
                                            "`${o}`: `${f}` of `${component}`, a component of the database, is applied to an expression, which has no name to bind; write the expression as a formula of `${component}` and apply `${f}` to it (Language.md 11.13)",
                                            o,
                                            f = f.as_str(),
                                            component
                                        ),
                                    );
                                    continue;
                                }
                            }
                        } else {
                            match argument.strip_prefix('=').and_then(|v| v.parse::<f64>().ok()) {
                                Some(value) => ExprAst::Number { value, unit: None, span },
                                None => ExprAst::Ident { name: argument.clone(), span },
                            }
                        };
                        let mut e = ExprAst::Call {
                            callee: f.clone(),
                            subscript: None,
                            data_args: vec![CallArg { name: None, value: arg, span }],
                            role_args: Vec::new(),
                            span,
                        };
                        let ctx = Applications { o, map: &map, resolved, ops, inner: &inner, counts: &counts, span };
                        let mut done = std::mem::take(&mut applied);
                        pre.extend(self.apply_formals(&mut e, &ctx, &mut done, declared));
                        applied = done;
                        let value = match e {
                            ExprAst::Ident { name, .. } => name,
                            mut named => {
                                // an operation of the language or a function: the formula `o.F.y ≔ A(a)`
                                let k = {
                                    let k = applied.entry(f.clone()).or_default();
                                    *k += 1;
                                    *k
                                };
                                let sub = if counts.get(f).copied().unwrap_or(1) > 1 { format!("{o}.{f}_{k}") } else { format!("{o}.{f}") };
                                walk_expr(&mut named, &mut |x| rename(x, &map));
                                let value = format!("{sub}.y");
                                pre.push(StmtAst::Define {
                                    lhs: DefineLhs::Single(value.clone()),
                                    expr: named,
                                    label: None,
                                    span,
                                });
                                value
                            }
                        };
                        values.push((tid.clone(), String::new(), value));
                    }
                    out.extend(pre);
                    out.push(StmtAst::Stored {
                        component: stored.clone(),
                        occurrence: if occurrence.is_empty() { o.to_string() } else { q(occurrence) },
                        names,
                        outputs,
                        applications: values,
                        span,
                    });
                }
                _ => {}
            }
        }
        (self.diags.len() == before).then_some(out)
    }

    fn formal_error(&mut self, span: Span, message: Text) {
        self.diags.push(Diagnostic::new(codes::FORMAL, self.file, span, message));
    }

    /// What each formal of the occurrence `o` of `component` is bound to (Language.md 11.13): the shorthand
    /// `uses D(A) as o` is added to `bindings` as `o: F = A`; a formal not bound, or bound to what is not an operation,
    /// is refused.
    #[allow(clippy::too_many_arguments)]
    fn operations(
        &mut self,
        o: &str,
        component: &str,
        span: Span,
        body: &[StmtAst],
        bindings: &mut Vec<(String, ExprAst, Span)>,
        shorthand: &[String],
        functions: &BTreeMap<String, Option<String>>,
        composite: &str,
        stack: &mut Vec<String>,
    ) -> HashMap<String, Operation> {
        let formals: Vec<(String, DomainAst, DomainAst, (Option<String>, Option<String>))> = body
            .iter()
            .filter_map(|s| match s {
                StmtAst::Opaque { name, domain, codomain, formal: true, units, .. } => {
                    Some((name.clone(), domain.clone(), codomain.clone(), units.clone()))
                }
                _ => None,
            })
            .collect();
        let shown = |u: &Option<String>| u.clone().unwrap_or_else(|| "no unit".to_string());
        let unit_id = self.unit_id;
        let same = |a: &Option<String>, b: &Option<String>| a.as_deref().map(unit_id) == b.as_deref().map(unit_id);
        if shorthand.len() > formals.len() {
            self.formal_error(
                span,
                text!(
                    "`uses ${component}(…) as ${o}` gives ${n} operations, and `${component}` has ${m} formals (Language.md 11.13)",
                    component,
                    o,
                    n = shorthand.len(),
                    m = formals.len()
                ),
            );
        }
        for ((f, ..), a) in formals.iter().zip(shorthand) {
            if bindings.iter().any(|(x, _, _)| x == f) {
                self.formal_error(span, text!("`${o}: ${f}` is bound twice: in `uses ${component}(…)` and in a binding (Language.md 11.13)", o, f, component));
            } else {
                bindings.push((f.clone(), ExprAst::Ident { name: a.clone(), span }, span));
            }
        }
        let mut ops = HashMap::new();
        for (f, domain, codomain, units) in &formals {
            let Some((_, e, at)) = bindings.iter().find(|(x, _, _)| x == f).cloned() else {
                self.formal_error(span, text!("the formal `${f}` of `${component}`, used as `${o}`, is not bound: `${o}: ${f} = …` (Language.md 11.13)", f, component, o));
                continue;
            };
            let (name, ports) = match &e {
                ExprAst::Ident { name, .. } => (name.clone(), None),
                ExprAst::Call { callee, data_args, .. } if data_args.len() == 1 => match (&data_args[0].name, &data_args[0].value) {
                    (Some(a), ExprAst::Ident { name: v, .. }) => (callee.clone(), Some((a.clone(), v.clone()))),
                    _ => (String::new(), None),
                },
                _ => (String::new(), None),
            };
            if name.is_empty() {
                self.formal_error(at, text!("`${o}: ${f}` is bound to an operation: a name, or a definition with its argument and value, `L(x ↦ y)` (Language.md 11.13)", o, f));
                continue;
            }
            if name == composite || name == component || stack.iter().any(|s| s == &name) {
                self.formal_error(at, text!("`${o}: ${f} = ${name}` would make `${name}` apply itself through its formals (Language.md 11.13)", o, f, name));
                continue;
            }
            if self.defs.contains_key(&name) || self.stored.contains_key(&name) {
                let Some((lbody, _)) = self.flat(&name, stack, at) else { continue };
                match ports_of(&lbody, domain, codomain, ports.as_ref()) {
                    Ok((argument, value, sets)) => {
                        // the units of the argument and of a declared value are those of the formal, never converted
                        let given = unit_of(&lbody, &argument).flatten();
                        if !same(&given, &units.0) {
                            self.formal_error(
                                at,
                                text!(
                                    "`${o}: ${f} = ${name}`: its argument `${a}` is in ${u}, and `${f}` takes ${w} (Language.md 11.13)",
                                    o,
                                    f,
                                    name,
                                    a = argument.as_str(),
                                    u = shown(&given),
                                    w = shown(&units.0)
                                ),
                            );
                            continue;
                        }
                        if let Some(declared) = unit_of(&lbody, &value)
                            && !same(&declared, &units.1)
                        {
                            self.formal_error(
                                at,
                                text!(
                                    "`${o}: ${f} = ${name}`: its value `${v}` is in ${u}, and `${f}` gives ${w} (Language.md 11.13)",
                                    o,
                                    f,
                                    name,
                                    v = value.as_str(),
                                    u = shown(&declared),
                                    w = shown(&units.1)
                                ),
                            );
                            continue;
                        }
                        ops.insert(f.clone(), Operation::Definition { name, body: lbody, argument, value, sets });
                    }
                    Err(why) => self.formal_error(at, text!("`${o}: ${f} = ${name}`: ${why} (Language.md 11.13)", o, f, name, why = @why)),
                }
            } else if ports.is_some() {
                self.formal_error(at, text!("`${o}: ${f} = ${name}(…)`: `${name}` is not a definition, and only a definition has an argument and a value to name (Language.md 11.13)", o, f, name));
            } else if let Some(u) = functions.get(&name) {
                if !same(u, &units.0) {
                    self.formal_error(
                        at,
                        text!(
                            "`${o}: ${f} = ${name}`: the variable of `${name}` is in ${u}, and `${f}` takes ${w} (Language.md 11.13)",
                            o,
                            f,
                            name,
                            u = shown(u),
                            w = shown(&units.0)
                        ),
                    );
                    continue;
                }
                ops.insert(f.clone(), Operation::Named(name));
            } else if domain.kind == codomain.kind && domain.shape == codomain.shape {
                if !same(&units.0, &units.1) {
                    self.formal_error(
                        at,
                        text!(
                            "`${o}: ${f} = ${name}`: an operation of the language keeps the unit, and `${f}` goes from ${u} to ${w} (Language.md 11.13)",
                            o,
                            f,
                            name,
                            u = shown(&units.0),
                            w = shown(&units.1)
                        ),
                    );
                    continue;
                }
                ops.insert(f.clone(), Operation::Named(name));
            } else {
                self.formal_error(
                    at,
                    text!("`${o}: ${f} = ${name}`: an operation of the language binds a formal only from a domain to the same domain, and `${f}` goes from one to another (Language.md 11.13)", o, f, name),
                );
            }
        }
        ops
    }

    /// Puts in the place of each `F(e)` of `expr` what the formal `F` is bound to: `A(e)` for an operation or a function,
    /// the name of the value of a copy of the definition otherwise; returns the statements of the copies.
    fn apply_formals(&mut self, expr: &mut ExprAst, ctx: &Applications, applied: &mut HashMap<String, usize>, declared: &mut BTreeSet<String>) -> Vec<StmtAst> {
        let mut pre = Vec::new();
        // children first: in `F(F(x))` the inner application is a name when the outer one is copied
        walk_expr(expr, &mut |e| {
            let ExprAst::Call { callee: f, data_args, role_args, span, .. } = &*e else { return };
            let Some(op) = ctx.ops.get(f) else { return };
            let (f, span) = (f.clone(), *span);
            match op {
                Operation::Named(n) => {
                    if let ExprAst::Call { callee, .. } = e {
                        *callee = n.clone();
                    }
                }
                Operation::Definition { name, body, argument, value, sets } => {
                    if data_args.len() != 1 || !role_args.is_empty() {
                        self.formal_error(span, text!("`${f}` is applied to one argument, as `${f}(x)` (Language.md 11.13)", f));
                        return;
                    }
                    let k = {
                        let k = applied.entry(f.clone()).or_default();
                        *k += 1;
                        *k
                    };
                    let several = ctx.counts.get(&f).copied().unwrap_or(1) > 1;
                    let sub = if several { format!("{}.{f}_{k}", ctx.o) } else { format!("{}.{f}", ctx.o) };
                    let shared = format!("{}.{f}", ctx.o);
                    let set_name = |s: &str| match ctx.map.get(s) {
                        Some(Subst::Name(n)) => n.clone(),
                        _ => s.to_string(),
                    };
                    let set_binds: Vec<(String, ExprAst, Span)> =
                        sets.iter().map(|(l, s)| (l.clone(), ExprAst::Ident { name: set_name(s), span }, span)).collect();
                    let mut binds = set_binds.clone();
                    let mut arg = data_args[0].value.clone();
                    walk_expr(&mut arg, &mut |x| rename(x, ctx.map));
                    binds.push((argument.clone(), arg, span));
                    let given: Vec<(String, ExprAst, Span)> = ctx.inner.get(&f).cloned().unwrap_or_default();
                    binds.extend(given.iter().cloned());
                    if several {
                        // the other inputs of the operation are one record for every application: `o.F.W`
                        let others: Vec<String> = inputs_of(body)
                            .into_iter()
                            .filter(|n| n != argument && !sets.iter().any(|(l, _)| l == n) && !given.iter().any(|(w, _, _)| w == n))
                            .collect();
                        if k == 1 && !others.is_empty() {
                            let decls = declarations_of(body, &others);
                            if let Some(d) = self.occurrence(&shared, name, span, &decls, &set_binds, ctx.resolved, declared, &HashMap::new()) {
                                pre.extend(d);
                            }
                        }
                        for w in &others {
                            binds.push((w.clone(), ExprAst::Ident { name: format!("{shared}.{w}"), span }, span));
                        }
                    }
                    if let Some(stmts) = self.occurrence(&sub, name, span, body, &binds, ctx.resolved, declared, &HashMap::new()) {
                        pre.extend(stmts);
                    }
                    *e = ExprAst::Ident { name: format!("{sub}.{value}"), span };
                }
            }
        });
        pre
    }

    fn refuse(&mut self, span: Span, o: &str, component: &str, what: impl Into<Text>) {
        let what: Text = what.into();
        self.error(
            span,
            text!("`${component}`, used as `${o}`, has ${what}: a component has only declarations and formulas (Language.md 11.10)", component, o, what = @what),
        );
    }
}

/// What a formal of an occurrence is bound to (Language.md 11.13).
#[derive(Clone)]
enum Operation {
    /// An operation of the language or a function of the composite: `F(e)` is `A(e)`.
    Named(String),
    /// A definition: its formulas are copied at each application, its argument bound to `e`, and `F(e)` is its value.
    Definition {
        name: String,
        body: Vec<StmtAst>,
        argument: String,
        value: String,
        /// Each set of the definition in the domains of the formal, and the set of the component it is.
        sets: Vec<(String, String)>,
    },
}

/// What the copies of the applications of the formals of one occurrence need.
struct Applications<'a> {
    o: &'a str,
    map: &'a HashMap<String, Subst>,
    resolved: &'a HashMap<String, Subst>,
    ops: &'a HashMap<String, Operation>,
    inner: &'a HashMap<String, Vec<(String, ExprAst, Span)>>,
    counts: &'a HashMap<String, usize>,
    #[allow(dead_code)]
    span: Span,
}

/// The unit a statement of `body` declares for `name`: `Some(unit)` when a `let` declares it, `None` when none does.
fn unit_of(body: &[StmtAst], name: &str) -> Option<Option<String>> {
    body.iter().find_map(|s| match s {
        StmtAst::Let { decls, .. } => decls.iter().find_map(|d| match d {
            DeclAst::Domain { names, unit, .. } if names.iter().any(|n| n == name) => Some(unit.clone()),
            _ => None,
        }),
        _ => None,
    })
}

/// The inputs of a definition's expanded statements: declared and not computed, sets left out.
fn inputs_of(body: &[StmtAst]) -> Vec<String> {
    let computed = computed_of(body);
    let mut out = Vec::new();
    for s in body {
        if let StmtAst::Let { decls, .. } = s {
            for d in decls {
                if let DeclAst::Domain { names, .. } = d {
                    out.extend(names.iter().filter(|n| !computed.contains(*n)).cloned());
                }
            }
        }
    }
    out
}

fn computed_of(body: &[StmtAst]) -> Vec<String> {
    let mut out = Vec::new();
    for s in body {
        match s {
            StmtAst::Define { lhs, .. } => out.extend(lhs_names(lhs)),
            StmtAst::Stored { outputs, .. } => out.extend(outputs.iter().map(|(n, _)| n.clone())),
            _ => {}
        }
    }
    out
}

/// The sets of `body` and the declarations of `names` alone: what declares the inputs an operation shares.
fn declarations_of(body: &[StmtAst], names: &[String]) -> Vec<StmtAst> {
    let mut out: Vec<StmtAst> = body.iter().filter(|s| matches!(s, StmtAst::LetBe { .. })).cloned().collect();
    for s in body {
        if let StmtAst::Let { decls, span, .. } = s {
            let keep: Vec<DeclAst> = decls
                .iter()
                .filter_map(|d| match d {
                    DeclAst::Domain { names: ns, domain, unit, span: dspan, .. } => {
                        let ns: Vec<String> = ns.iter().filter(|n| names.contains(n)).cloned().collect();
                        (!ns.is_empty()).then(|| DeclAst::Domain {
                            names: ns,
                            domain: domain.clone(),
                            unit: unit.clone(),
                            aliases: Vec::new(),
                            span: *dspan,
                        })
                    }
                    _ => None,
                })
                .collect();
            if !keep.is_empty() {
                out.push(StmtAst::Let { decls: keep, quantifier: None, span: *span });
            }
        }
    }
    out
}

/// The sets of `l` matched in order to those of `f`, when `l` is `f` with its own sets: `None` when the two are not
/// of one kind and rank, or when a set of `l` that is not one of its inputs would have to be another.
fn match_domain(l: &DomainAst, f: &DomainAst, sets: &[String]) -> Option<Vec<(String, String)>> {
    if l.kind != f.kind || l.shape.len() != f.shape.len() {
        return None;
    }
    let mut pairs: Vec<(String, String)> = Vec::new();
    for (a, b) in l.shape.iter().zip(&f.shape) {
        if sets.contains(a) {
            match pairs.iter().find(|(x, _)| x == a) {
                Some((_, y)) if y != b => return None,
                Some(_) => {}
                None => pairs.push((a.clone(), b.clone())),
            }
        } else if !(a == b && a.parse::<f64>().is_ok()) {
            return None;
        }
    }
    Some(pairs)
}

/// The argument and the value of the definition `body` as the operation of a formal from `domain` to `codomain`,
/// with its sets matched (Language.md 11.13): the domains decide, or the use names them (`L(x ↦ y)`).
fn ports_of(body: &[StmtAst], domain: &DomainAst, codomain: &DomainAst, ports: Option<&(String, String)>) -> Result<(String, String, Vec<(String, String)>), Text> {
    let sets: Vec<String> = body
        .iter()
        .flat_map(|s| match s {
            StmtAst::LetBe { names, .. } => names.clone(),
            _ => Vec::new(),
        })
        .collect();
    let computed = computed_of(body);
    let mut declared: Vec<(String, DomainAst)> = Vec::new();
    for s in body {
        if let StmtAst::Let { decls, .. } = s {
            for d in decls {
                if let DeclAst::Domain { names, domain, .. } = d {
                    declared.extend(names.iter().map(|n| (n.clone(), domain.clone())));
                }
            }
        }
    }
    let inputs: Vec<&(String, DomainAst)> = declared.iter().filter(|(n, _)| !computed.contains(n)).collect();
    let (argument, mut pairs) = match ports {
        Some((a, _)) => {
            let Some((_, d)) = inputs.iter().find(|(n, _)| n == a) else {
                return Err(text!("`${a}` is not one of its inputs", a));
            };
            let Some(p) = match_domain(d, domain, &sets) else {
                return Err(text!("its input `${a}` is not in the domain of the formal", a));
            };
            (a.clone(), p)
        }
        None => {
            let fit: Vec<(String, Vec<(String, String)>)> =
                inputs.iter().filter_map(|(n, d)| match_domain(d, domain, &sets).map(|p| (n.clone(), p))).collect();
            match fit.len() {
                1 => fit.into_iter().next().expect("one input"),
                0 => return Err(text!("none of its inputs is in the domain of the formal")),
                _ => {
                    let names = fit.iter().map(|(n, _)| format!("`{n}`")).collect::<Vec<_>>().join(", ");
                    return Err(text!("its inputs ${names} are all in the domain of the formal: name the argument and the value, as `L(x ↦ y)`", names));
                }
            }
        }
    };
    let value = match ports {
        Some((_, v)) => {
            if !computed.contains(v) {
                return Err(text!("`${v}` is not one of its outputs", v));
            }
            v.clone()
        }
        None => {
            // the one output that no other formula of the definition reads
            let mut read: BTreeSet<String> = BTreeSet::new();
            for s in body {
                if let StmtAst::Define { expr, .. } = s {
                    visit(expr, &mut |e| {
                        if let ExprAst::Ident { name, .. } = e {
                            read.insert(name.clone());
                        }
                    });
                }
            }
            let last: Vec<&String> = computed.iter().filter(|c| !read.contains(*c)).collect();
            match last.len() {
                1 => last[0].clone(),
                0 => return Err(text!("it has no output")),
                _ => {
                    let names = last.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
                    return Err(text!("its outputs ${names} could each be the value: name the argument and the value, as `L(x ↦ y)`", names));
                }
            }
        }
    };
    // a value whose domain is declared is matched to the codomain with the same sets
    if let Some((_, d)) = declared.iter().find(|(n, _)| n == &value) {
        let Some(p) = match_domain(d, codomain, &sets) else {
            return Err(text!("its value `${value}` is not in the codomain of the formal", value));
        };
        for (a, b) in p {
            match pairs.iter().find(|(x, _)| x == &a) {
                Some((_, y)) if y != &b => return Err(text!("its value `${value}` is not in the codomain of the formal", value)),
                Some(_) => {}
                None => pairs.push((a, b)),
            }
        }
    }
    Ok((argument, value, pairs))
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
            // `v_x`, the value of `v` at the member `x` of a quantifier or a comprehension (Language.md 8.18): the
            // renamed `v` at the same member
            None => {
                if let Some((base, at)) = name.split_once('_') {
                    let to = match map.get(base) {
                        Some(Subst::Name(n)) => Some(n.clone()),
                        Some(Subst::Expr(ExprAst::Ident { name: n, .. })) => Some(n.clone()),
                        _ => None,
                    };
                    if let Some(n) = to {
                        *name = format!("{n}_{at}");
                    }
                }
            }
        },
        ExprAst::Call {
            callee,
            subscript,
            data_args,
            role_args,
            span,
        } => match map.get(callee.as_str()) {
            Some(Subst::Name(n)) => *callee = n.clone(),
            // `c (1 − z)` with the input `c` bound to an expression: the product the lowering reads for a declared
            // value (Language.md §5), written out, since the bound expression has no name to be read by
            Some(Subst::Expr(x)) if subscript.is_none() && role_args.is_empty() && data_args.len() == 1 && data_args[0].name.is_none() => {
                let mut x = x.clone();
                set_span(&mut x, *span);
                *e = ExprAst::Binary {
                    op: BinOp::Mul,
                    left: Box::new(x),
                    right: Box::new(data_args[0].value.clone()),
                    span: *span,
                };
            }
            _ => {}
        },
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

    const RESIDUAL: &str = "definition Residual : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X\n  F : ℝ^X → ℝ^X\n  y ≔ x + F(x)\n\ndefinition Linear : DeepLearningModel\n  let X be a set\n  let x ∈ ℝ^X, W ∈ ℝ^{X×X}\n  y ≔ W x\n";

    fn block(extra: &str, body: &str) -> String {
        format!("{RESIDUAL}{extra}\ndefinition Block : DeepLearningModel, Inference\n  let X be a set\n  let a ∈ ℝ^X, M ∈ ℝ^{{X×X}}\n{body}\n  out ≔ r.y\nmodel b ≔ Block solved by Direct\n")
    }

    fn formal_refused(src: &str, words: &str) {
        let errors = run(src, &Options::default()).err().unwrap_or_else(|| panic!("translated:\n{src}"));
        assert!(errors.iter().any(|e| e.contains(words)), "no error with `{words}` in {errors:#?}");
    }

    /// Operations as inputs of a definition (Language.md 11.13): what a use of a formal may not do.
    #[test]
    fn a_formal_is_bound_once_to_an_operation_of_its_domains() {
        formal_refused(&block("", "  uses Residual as r\n  r: x = a"), "M040 the formal `F` of `Residual`, used as `r`, is not bound");
        formal_refused(&block("", "  uses Residual(Linear, Linear) as r\n  r: x = a"), "gives 2 operations");
        formal_refused(&block("", "  uses Residual(Linear) as r\n  r: x = a, F = Linear"), "bound twice");
        formal_refused(&block("", "  uses Residual(Block) as r\n  r: x = a"), "would make `Block` apply itself");
        formal_refused(&block("", "  uses Residual(Residual) as r\n  r: x = a"), "would make `Residual` apply itself");
        formal_refused(&block("", "  uses Residual(tanh) as r\n  r: x = a, F.W = M"), "`F` is bound to `tanh`, which has no input `W`");
        formal_refused(&block("", "  uses Residual as r\n  r: x = a, F = a + M"), "is bound to an operation");
        let two_inputs = "\ndefinition Plus : DeepLearningModel\n  let X be a set\n  let x, u ∈ ℝ^X, W ∈ ℝ^{X×X}\n  y ≔ W x + u\n";
        formal_refused(&block(two_inputs, "  uses Residual(Plus) as r\n  r: x = a"), "name the argument and the value");
        assert!(run(&block(two_inputs, "  uses Residual as r\n  r: x = a, F = Plus(x ↦ y)"), &Options::default()).is_ok());
        formal_refused(&block(two_inputs, "  uses Residual as r\n  r: x = a, F = Plus(z ↦ y)"), "`z` is not one of its inputs");
        formal_refused(&block(two_inputs, "  uses Residual as r\n  r: x = a, F = Plus(x ↦ W)"), "`W` is not one of its outputs");
        formal_refused(&block("", "  uses Residual as r\n  r: x = a, F = tanh(x ↦ y)"), "only a definition has an argument and a value");
        let other = "\ndefinition Map : DeepLearningModel\n  let X, Y be sets\n  let x ∈ ℝ^X\n  F : ℝ^X → ℝ^Y\n  y ≔ F(x)\n";
        formal_refused(
            &format!("{RESIDUAL}{other}\ndefinition Use : DeepLearningModel, Inference\n  let X, Y be sets\n  let a ∈ ℝ^X\n  uses Map(tanh) as m\n  m: x = a\n  out ≔ m.y\nmodel u ≔ Use solved by Direct\n"),
            "binds a formal only from a domain to the same domain",
        );
        // a value with three components where the formal gives two: the set `Z` of the operation is not an input
        let three = "\ndefinition Three : DeepLearningModel\n  let X be a set\n  let Z = {p, q, s}\n  let x ∈ ℝ^X, W ∈ ℝ^{Z×X}\n  let y ∈ ℝ^Z\n  y ≔ W x\n";
        formal_refused(&block(three, "  uses Residual(Three) as r\n  r: x = a"), "is not in the codomain of the formal");
    }

    /// The bill of a use with a formal: one row for the occurrence and one for the operation that fills the formal.
    #[test]
    fn the_operation_of_a_formal_is_in_the_bill() {
        let xml = ok(&block("", "  uses Residual(Linear) as r\n  r: x = a, F.W = M"));
        assert!(xml.contains("occurrenceName=\"r\"") && xml.contains("toMathModelDefId=\"Residual\""), "{xml}");
        assert!(xml.contains("mathModelDefCompositionId=\"Block_r.F\"") && xml.contains("occurrenceName=\"r.F\"") && xml.contains("toMathModelDefId=\"Linear\""), "{xml}");
        assert!(xml.contains("transformationTypeEnumId=\"TtOperatorFormal\""), "the formal of Residual alone:\n{xml}");
        assert!(!xml.contains("Block_r.F_"), "one application, one copy `r.F`:\n{xml}");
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
pub(crate) fn interface(st: &StoredDefinition) -> Vec<StmtAst> {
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
            // the sets of an indexing system by their records, each named by its EnumerationType (Language.md 8.3)
            "Tensor" if get(a, "coordinateSystemId").is_some_and(|cs| {
                one("moqui.math.CoordinateSystem", "coordinateSystemId", &cs)
                    .is_some_and(|c| get(c, "coordinateSystemTypeEnumId").as_deref() == Some("CstIndexed"))
            }) =>
            {
                let cs = get(a, "coordinateSystemId").unwrap_or_default();
                let of = |entity: &str, field: &str, value: &str| -> Vec<&Fields> {
                    let mut v: Vec<&Fields> = st
                        .records
                        .iter()
                        .filter(|(e, x)| e == entity && x.get(field).map(String::as_str) == Some(value))
                        .map(|(_, x)| x)
                        .collect();
                    v.sort_by_key(|x| int(x, "axisIndex").unwrap_or(0));
                    v
                };
                let sizes = of("moqui.math.TensorAxis", "tensorId", id);
                of("moqui.math.CoordinateSystemAxis", "coordinateSystemId", &cs)
                    .iter()
                    .enumerate()
                    .map(|(k, x)| match (get(x, "axisTypeEnumId").as_deref(), get(x, "indexEnumTypeId")) {
                        (Some("CsatSet"), Some(t)) => one("moqui.basic.EnumerationType", "enumTypeId", &t)
                            .and_then(|r| get(r, "description"))
                            .unwrap_or(t),
                        _ => sizes.get(k).and_then(|s| int(s, "axisSize")).unwrap_or(-1).to_string(),
                    })
                    .collect()
            }
            "Tensor" => {
                let mut axes: Vec<&Fields> = st
                    .records
                    .iter()
                    .filter(|(e, x)| e == "moqui.math.TensorAxis" && x.get("tensorId").map(String::as_str) == Some(id))
                    .map(|(_, x)| x)
                    .collect();
                axes.sort_by_key(|x| int(x, "axisIndex").unwrap_or(0));
                // without an indexing system every axis has its size alone (8.3)
                axes.iter().map(|x| int(x, "axisSize").unwrap_or(-1).to_string()).collect()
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
    let operands_of = |tid: &str| -> Vec<&Fields> {
        st.records
            .iter()
            .filter(|(e, a)| e == "moqui.math.TransformationOperand" && a.get("transformationId").map(String::as_str) == Some(tid))
            .map(|(_, a)| a)
            .collect()
    };
    let operand_of = |a: &Fields| -> Option<(&'static str, String)> {
        [
            ("moqui.math.Tensor", "operandTensorId"),
            ("moqui.math.Matrix", "operandMatrixId"),
            ("moqui.math.Vector", "operandVectorId"),
            ("moqui.math.Parameter", "operandParameterId"),
            ("moqui.math.Transformation", "operandTransformationId"),
        ]
        .into_iter()
        .find_map(|(e, f)| get(a, f).map(|id| (e, id)))
    };
    let result_of = |t: &Fields| -> Option<(&'static str, String)> {
        [
            ("moqui.math.Tensor", "resultTensorId"),
            ("moqui.math.Matrix", "resultMatrixId"),
            ("moqui.math.Vector", "resultVectorId"),
            ("moqui.math.Parameter", "resultParameterId"),
        ]
        .into_iter()
        .find_map(|(e, f)| get(t, f).map(|id| (e, id)))
    };
    let of_type = |kind: &str| -> Vec<&Fields> {
        st.records
            .iter()
            .filter(|(e, a)| e == "moqui.math.Transformation" && a.get("transformationTypeEnumId").map(String::as_str) == Some(kind))
            .map(|(_, a)| a)
            .collect()
    };
    // the formals (Language.md 11.13): each `TtOperatorFormal` with its variable `F.x` and its value `F.y`
    let formals: Vec<(String, String, Option<(&str, String)>, Option<(&str, String)>)> = of_type("TtOperatorFormal")
        .into_iter()
        .filter_map(|t| {
            let id = get(t, "transformationId")?;
            let variable = operands_of(&id)
                .into_iter()
                .find(|o| get(o, "operandTypeEnumId").as_deref() == Some("TotFormalVariable"))
                .and_then(operand_of);
            Some((id, get(t, "symbol")?, variable, result_of(t)))
        })
        .collect();
    let formal_records: std::collections::HashSet<String> =
        formals.iter().flat_map(|(_, _, v, r)| [v, r].into_iter().flatten().map(|(_, id)| id.clone())).collect();
    // the name of each input and of each computed symbol by the ids of its records: an application's argument
    let mut named: HashMap<String, String> = HashMap::new();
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
                // the variable of a formal, or the value of a formula of the component: not an input
                let computed = |id: &String| {
                    st.records.iter().any(|(e, a)| e == "moqui.math.Transformation" && a.get("resultParameterId") == Some(id))
                };
                if get(l, "parameterId").is_some_and(|id| formal_records.contains(&id) || computed(&id)) {
                    continue;
                }
                if let Some(id) = get(l, "parameterId") {
                    named.insert(id, alias.clone());
                }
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
                if formal_records.contains(&id) {
                    continue;
                }
                let (Some(sym), Some(d)) = (one(entity, &format!("{}Id", short_key(entity)), &id).and_then(|a| get(a, "symbol")), domain(entity, &id))
                else {
                    continue;
                };
                named.insert(id, sym.clone());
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
                if let Some((_, _, variable, value)) = formals.iter().find(|(id, ..)| Some(id) == get(l, "transformationId").as_ref()) {
                    // a formal: an operation each use binds, of the domains of its variable and its value
                    let of = |r: &Option<(&str, String)>| r.as_ref().and_then(|(e, id)| domain(e, id));
                    // the units of its variable and its value, on their links
                    let unit = |r: &Option<(&str, String)>| {
                        let id = r.as_ref()?.1.clone();
                        links
                            .iter()
                            .find(|l| ["tensorId", "matrixId", "vectorId", "parameterId"].iter().any(|f| get(l, f).as_deref() == Some(id.as_str())))
                            .and_then(|l| get(l, "uomId"))
                    };
                    if let (Some(d), Some(c)) = (of(variable), of(value)) {
                        stmts.push(StmtAst::Opaque {
                            name: sym,
                            domain: d,
                            codomain: c,
                            location: String::new(),
                            content_type: None,
                            formal: true,
                            units: (unit(variable), unit(value)),
                            span,
                        });
                    }
                    continue;
                }
                if let Some(id) = get(l, "transformationId") {
                    named.insert(id, sym.clone());
                }
                if let Some((_, r)) = result_of(t) {
                    named.insert(r, sym.clone());
                }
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
                        applications: Vec::new(),
                        span,
                    });
                }
            }
            _ => {}
        }
    }
    // each application of a formal goes with the formula it is in, whose copy comes after it, as in the text
    let root = |tid: &str| -> (i64, String) {
        let mut t = tid.to_string();
        while let Some(p) = one("moqui.math.Transformation", "transformationId", &t).and_then(|a| get(a, "parentTransformationId")) {
            t = p;
        }
        let seq = links.iter().find(|l| get(l, "transformationId").as_deref() == Some(t.as_str())).and_then(|l| int(l, "sequenceNum"));
        let sym = one("moqui.math.Transformation", "transformationId", &t).and_then(|a| get(a, "symbol")).unwrap_or_default();
        (seq.unwrap_or(i64::MAX), sym)
    };
    let mut applications: Vec<((i64, String), Vec<String>, String, String, String)> = Vec::new();
    for t in of_type("TtFunctionValue") {
        let Some(tid) = get(t, "transformationId") else { continue };
        let ops = operands_of(&tid);
        let role = |r: &str| ops.iter().find(|o| get(o, "operandTypeEnumId").as_deref() == Some(r)).and_then(|o| operand_of(o));
        let Some((_, f)) = role("TotSingle") else { continue };
        let Some((_, sym, ..)) = formals.iter().find(|(id, ..)| *id == f) else { continue };
        // the argument by its name, a number as `=2`, or the application of a formal as `@` and its id (`F(G(z))`,
        // Language.md 11.13)
        let applies_formal = |id: &str| {
            one("moqui.math.Transformation", "transformationId", id).and_then(|a| get(a, "transformationTypeEnumId")).as_deref() == Some("TtFunctionValue")
                && operands_of(id).iter().any(|o| {
                    get(o, "operandTypeEnumId").as_deref() == Some("TotSingle")
                        && operand_of(o).is_some_and(|(_, f)| formals.iter().any(|(fid, ..)| *fid == f))
                })
        };
        let argument = role("TotArgument")
            .and_then(|(e, id)| {
                named.get(&id).cloned().or_else(|| {
                    if e == "moqui.math.Transformation" && applies_formal(&id) {
                        return Some(format!("@{id}"));
                    }
                    let p = (e == "moqui.math.Parameter").then(|| one(e, "parameterId", &id)).flatten()?;
                    get(p, "parameterAlias").is_none().then(|| get(p, "numericValue")).flatten().map(|v| format!("={v}"))
                })
            })
            .unwrap_or_default();
        applications.push((root(&tid), natural(&tid), tid, sym.clone(), argument));
    }
    applications.sort();
    for ((_, formula), _, tid, f, argument) in applications {
        let at = stmts.iter().position(|s| matches!(s, StmtAst::Stored { outputs, .. } if outputs.iter().any(|(n, _)| *n == formula)));
        if let Some(StmtAst::Stored { applications, .. }) = at.map(|i| &mut stmts[i]) {
            applications.push((tid, f, argument));
        }
    }
    let mut body = Vec::new();
    if !sets.is_empty() {
        body.push(StmtAst::LetBe { names: sets, kind: "sets".to_string(), space: None, span });
    }
    for mut s in stmts {
        if let StmtAst::Stored { names: n, .. } = &mut s {
            n.clone_from(&names);
        }
        body.push(s);
    }
    body
}

/// An id as text and numbers, so that `y_Op_2` comes before `y_Op_10`.
fn natural(id: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    for c in id.chars() {
        if !cur.is_empty() && cur.chars().last().is_some_and(|l| l.is_ascii_digit()) != c.is_ascii_digit() {
            parts.push(std::mem::take(&mut cur));
        }
        cur.push(c);
    }
    parts.push(cur);
    parts.into_iter().map(|p| if p.chars().all(|c| c.is_ascii_digit()) { format!("{p:0>20}") } else { p }).collect()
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
