//! Weak forms on a mesh (Language.md 8.15). What `u`, `f`, `∇u` and `n` mean under `∫_Ω` depends on what is declared, so
//! the parser leaves them as it reads them and [`resolve`], after it, puts in their place the value and the gradient of
//! a field at the point of integration, `TtFieldValue(u)` and `TtFieldGradient(u)`, the value of a function of the
//! coordinates, `f(x, y)`, and the normal of a boundary. A function of a field, `ε(w) ≔ …`, is written out where it is used.

use crate::ast::*;
use crate::derivative::children;
use crate::diag::{Diagnostic, Span, Text, codes, text};
use crate::lower::{const_num, print_expr};
use crate::parser::call_of;
use std::collections::{HashMap, HashSet};

/// `∫_Ω e`: the call `TtDomainIntegral(e, Ω)`.
pub(crate) const OVER: &str = "TtDomainIntegral";
/// `{(x, y) ∈ ∂Ω : c}`: the call `boundary_part((x, y), ∂Ω, c)`.
pub(crate) const PART: &str = "boundary_part";
/// `{x ∈ A | P(x)}`, a set by comprehension (Language.md 8.18, B2): the variable, its domain and the condition.
pub(crate) const COMPREHENSION: &str = "{∣}";
/// `S ⊆ T` and `S ⊂ T` between sets (Language.md 8.18, B2).
pub(crate) const SUBSET_EQ: &str = "⊆";
pub(crate) const PROPER_SUBSET: &str = "⊂";
/// `A : B`.
pub(crate) const DOUBLE_DOT: &str = "double_dot";
/// `u` at a point: of the integral, or the one of its further arguments.
pub(crate) const VALUE: &str = "TtFieldValue";
pub(crate) const GRADIENT: &str = "TtFieldGradient";
pub(crate) const NORMAL: &str = "TtBoundaryNormal";
/// The generators of a mesh of this section; `hex` is that of 8.8.
pub(crate) const MESHES: [&str; 4] = ["segments", "triangles", "tetrahedra", "mesh"];

/// The shapes of a domain in the plane.
pub(crate) const SHAPES: [&str; 2] = ["polygon", "disk"];

/// The deepest use of functions of fields in one another.
const MAX_DEPTH: usize = 32;

/// `P₂(𝓣)`, `P₂(𝓣)^3`: the degree, the components and the mesh.
pub(crate) fn space_of(e: &ExprAst) -> Option<(usize, Option<usize>, &str)> {
    match e {
        ExprAst::Binary {
            op: BinOp::Pow,
            left,
            right,
            ..
        } => {
            let (degree, None, mesh) = space_of(left)? else {
                return None;
            };
            let count = const_num(right).filter(|c| c.fract() == 0.0 && *c >= 1.0)?;
            Some((degree, Some(count as usize), mesh))
        }
        ExprAst::Call {
            callee,
            data_args,
            role_args,
            ..
        } if role_args.is_empty() => {
            let digit = callee.strip_prefix("P_").or_else(|| callee.strip_prefix('P'))?;
            let degree = match digit {
                "1" | "₁" => 1,
                "2" | "₂" => 2,
                _ => return None,
            };
            let [
                CallArg {
                    value: ExprAst::Ident { name, .. },
                    ..
                },
            ] = data_args.as_slice()
            else {
                return None;
            };
            Some((degree, None, name))
        }
        _ => None,
    }
}

/// `u₂` or `u_2`: the name and the number.
fn numbered(name: &str) -> Option<(&str, usize)> {
    let digit = |c: char| {
        c.to_digit(10)
            .or_else(|| "₀₁₂₃₄₅₆₇₈₉".chars().position(|s| s == c).map(|d| d as u32))
    };
    let last = name.chars().last()?;
    let base = name[..name.len() - last.len_utf8()].trim_end_matches('_');
    (!base.is_empty()).then_some(())?;
    Some((base, digit(last)? as usize))
}

fn ident(name: &str, span: Span) -> ExprAst {
    ExprAst::Ident {
        name: name.to_string(),
        span,
    }
}

/// `∂u/∂t` or `u̇`: the name of u.
pub(crate) fn rate_of(e: &ExprAst) -> Option<&str> {
    match e {
        ExprAst::Call { callee, data_args, .. } => match (callee.as_str(), data_args.as_slice()) {
            ("TtTimeDerivative", [u]) => Some(&u.value),
            ("partial", [u, t]) if print_expr(&t.value) == "t" => Some(&u.value),
            _ => None,
        },
        _ => None,
    }
    .and_then(|u| match u {
        ExprAst::Ident { name, .. } => Some(name.as_str()),
        _ => None,
    })
}

/// Whether `e` has an integral over a region in it.
fn has_integral(e: &ExprAst) -> bool {
    let mut e = e.clone();
    matches!(&e, ExprAst::Call { callee, .. } if callee == OVER)
        || children(&mut e).into_iter().any(|c| has_integral(c))
}

/// Whether `e` has a field, its gradient or the normal at the point of an integral.
fn at_the_point(e: &ExprAst) -> bool {
    let mut e = e.clone();
    matches!(&e, ExprAst::Call { callee, .. } if [VALUE, GRADIENT, NORMAL].contains(&callee.as_str()))
        || children(&mut e).into_iter().any(|c| at_the_point(c))
}

struct Pass<'a> {
    file: &'a str,
    /// The domains and the meshes.
    regions: HashSet<String>,
    /// The components of the fields of each space, and of each field.
    spaces: HashMap<String, Option<usize>>,
    fields: HashMap<String, Option<usize>>,
    coordinates: Vec<String>,
    /// The variables of each function of numbers.
    functions: HashMap<String, Vec<String>>,
    /// The variables and the rule of each function of fields.
    of_fields: HashMap<String, (Vec<String>, ExprAst)>,
    names: HashSet<String>,
    diags: Vec<Diagnostic>,
}

pub fn resolve(ast: &mut FileAst, file: &str) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for item in &mut ast.items {
        let TopItem::Definition(def) = item else { continue };
        let mut pass = Pass {
            file,
            regions: HashSet::new(),
            spaces: HashMap::new(),
            fields: HashMap::new(),
            coordinates: Vec::new(),
            functions: HashMap::new(),
            of_fields: HashMap::new(),
            names: HashSet::new(),
            diags: Vec::new(),
        };
        for b in std::mem::take(&mut def.body) {
            match b {
                DefBodyItem::Section { heading, stmts, span } => {
                    let stmts = stmts.into_iter().flat_map(|s| pass.stmt(s)).collect();
                    def.body.push(DefBodyItem::Section { heading, stmts, span });
                }
                DefBodyItem::Stmt(s) => def.body.extend(pass.stmt(s).into_iter().map(DefBodyItem::Stmt)),
            }
        }
        diags.append(&mut pass.diags);
    }
    diags
}

impl Pass<'_> {
    fn error(&mut self, span: Span, msg: Text) {
        self.diags.push(Diagnostic::new(codes::WEAK_FORM, self.file, span, msg));
    }

    fn stmt(&mut self, mut s: StmtAst) -> Vec<StmtAst> {
        let mut before = Vec::new();
        match &mut s {
            StmtAst::Let { decls, .. } => {
                for d in decls {
                    before.extend(self.decl(d));
                }
            }
            StmtAst::LetBe { names, .. } => self.names.extend(names.iter().cloned()),
            StmtAst::Define { lhs, expr, .. } => match lhs {
                DefineLhs::Function { name, args } if args.iter().any(|a| self.fields.contains_key(a)) => {
                    self.names.insert(name.clone());
                    self.of_fields.insert(name.clone(), (args.clone(), expr.clone()));
                    return Vec::new();
                }
                DefineLhs::Function { name, args } => {
                    self.outside(expr, 0);
                    self.names.insert(name.clone());
                    self.functions.insert(name.clone(), args.clone());
                }
                DefineLhs::Single(name) => {
                    self.outside(expr, 0);
                    self.names.insert(name.clone());
                }
                _ => self.outside(expr, 0),
            },
            StmtAst::Objective { expr, .. } => self.outside(expr, 0),
            StmtAst::Constraints { items, .. } => items.iter_mut().for_each(|c| self.outside(&mut c.relation, 0)),
            StmtAst::Forall { body, .. } => {
                *body = std::mem::take(body).into_iter().flat_map(|s| self.stmt(s)).collect();
            }
            StmtAst::Equation {
                relations,
                quantifier,
                span,
                ..
            } => self.equation(relations, quantifier.as_ref(), *span),
            StmtAst::Event { relation, .. } => self.outside(relation, 0),
            StmtAst::PatchConditions { conditions, .. } => conditions.iter_mut().for_each(|c| self.condition(c)),
            StmtAst::Opaque { name, .. } => {
                self.names.insert(name.clone());
            }
            // taken away by the expansion of the components (Language.md 11.10)
            StmtAst::Uses { .. } | StmtAst::Bind { .. } | StmtAst::Stored { .. } => {}
        }
        before.push(s);
        before
    }

    /// A declaration; the statement to put before it, the coordinates that a part of the boundary names first.
    fn decl(&mut self, d: &mut DeclAst) -> Option<StmtAst> {
        let mut before = None;
        match d {
            DeclAst::Domain {
                names, domain, span, ..
            } => {
                self.names.extend(names.iter().cloned());
                let (of, point) = match &domain.kind {
                    DomainKind::SetExpr(e) => match e.as_ref() {
                        ExprAst::Ident { name, .. } => (name.clone(), false),
                        _ => return None,
                    },
                    DomainKind::Point(region) => (region.clone(), true),
                    _ => return None,
                };
                if let Some(components) = self.spaces.get(&of).copied().filter(|_| !point) {
                    self.fields.extend(names.iter().map(|n| (n.clone(), components)));
                } else if self.regions.contains(&of) {
                    self.point(names, *span);
                    domain.kind = DomainKind::Point(of);
                } else if point {
                    self.error(*span, text!("`${region}` is not a domain: the coordinates of a point are of an interval, a box or a mesh", region = of));
                }
            }
            DeclAst::Value { name, expr, span } => {
                let interval = !matches!(&*expr, ExprAst::Ident { .. }) && self.is_domain(expr)
                    || matches!(&*expr, ExprAst::Binary { op: BinOp::Cross, .. });
                let mesh = matches!(&*expr, ExprAst::Call { callee, .. } if callee == "hex" || MESHES.contains(&callee.as_str()));
                if interval || mesh {
                    self.regions.insert(name.clone());
                } else if let Some((_, components, mesh)) = space_of(expr) {
                    if !self.regions.contains(mesh) {
                        let msg = text!("`${mesh}` is not a mesh: a space of functions is on one, `P₁(𝓣)`", mesh);
                        self.error(*span, msg);
                    }
                    self.spaces.insert(name.clone(), components);
                } else if let ExprAst::Call { callee, data_args, .. } = expr
                    && callee == PART
                {
                    before = self.part(data_args, *span);
                } else {
                    self.outside(expr, 0);
                }
                self.names.insert(name.clone());
            }
            DeclAst::Tuples { names, .. } => self.names.extend(names.iter().cloned()),
        }
        before
    }

    /// A domain written with shapes, `[0, 4] × [0, 1] ∖ D`: `I ∖ J` of two sets of indices is not one.
    fn is_domain(&self, e: &ExprAst) -> bool {
        match e {
            ExprAst::Interval { .. } => true,
            ExprAst::Binary {
                op: BinOp::Cross,
                left,
                right,
                ..
            } => self.is_domain(left) && self.is_domain(right),
            ExprAst::Binary {
                op: BinOp::SetDiff | BinOp::Union,
                left,
                right,
                ..
            } => self.is_domain(left) && self.is_domain(right),
            ExprAst::Call { callee, .. } => SHAPES.contains(&callee.as_str()),
            ExprAst::Ident { name, .. } => self.regions.contains(name),
            _ => false,
        }
    }

    fn point(&mut self, names: &[String], span: Span) {
        if !self.coordinates.is_empty() && self.coordinates != names {
            let msg = text!(
                "the coordinates are already `${names}`: a definition has one name for each",
                names = self.coordinates.join(", ")
            );
            return self.error(span, msg);
        }
        self.coordinates = names.to_vec();
        self.names.extend(names.iter().cloned());
    }

    /// `{(x, y) ∈ ∂Ω : c}`.
    fn part(&mut self, args: &mut [CallArg], span: Span) -> Option<StmtAst> {
        let names: Option<Vec<String>> = match &args[0].value {
            ExprAst::Tuple { items, .. } => items
                .iter()
                .map(|i| {
                    if let ExprAst::Ident { name, .. } = i {
                        Some(name.clone())
                    } else {
                        None
                    }
                })
                .collect(),
            ExprAst::Ident { name, .. } => Some(vec![name.clone()]),
            _ => None,
        };
        let region = print_expr(&args[1].value);
        let of = region
            .strip_prefix('∂')
            .filter(|r| self.regions.contains(*r))
            .map(str::to_string);
        let (Some(names), Some(of)) = (names, of) else {
            self.error(
                span,
                text!("a part of a boundary is written `{(x, y) ∈ ∂Ω : x = 0}`, with Ω a domain"),
            );
            return None;
        };
        let new = self.coordinates.is_empty();
        self.point(&names, span);
        self.inside(&mut args[2].value, false, 0);
        new.then(|| StmtAst::Let {
            decls: vec![DeclAst::Domain {
                names,
                domain: DomainAst {
                    kind: DomainKind::Point(of),
                    shape: Vec::new(),
                    span,
                },
                unit: None,
                aliases: Vec::new(),
                span,
            }],
            quantifier: None,
            span,
        })
    }

    fn equation(&mut self, relations: &mut [ExprAst], quantifier: Option<&QuantifierAst>, span: Span) {
        let mut tests = Vec::new();
        for q in quantifier.iter().flat_map(|q| q.binders()) {
            let space = print_expr(&q.set);
            match self.spaces.get(&space).copied() {
                Some(components) if q.tuple.is_empty() => tests.push((q.var.clone(), components)),
                _ => {
                    // a test function all the same: one error is enough
                    tests.push((q.var.clone(), None));
                    self.error(q.span, text!("`${space}` is not a space of functions on a mesh: a weak form holds `∀ v ∈ V`, with `V = P₁(𝓣)`", space));
                }
            }
        }
        let around = self.fields.clone();
        self.fields.extend(tests.iter().cloned());
        for r in relations.iter_mut() {
            let weak = has_integral(r);
            if weak && quantifier.is_none() {
                self.error(
                    span,
                    text!("a weak form holds for every test function: `… = … ∀ v ∈ V`"),
                );
                *r = ExprAst::Number {
                    value: 0.0,
                    unit: None,
                    span,
                };
                continue;
            }
            self.outside(r, 0);
            if !weak && quantifier.is_some() {
                self.error(
                    span,
                    text!("`∀` after an equation is for a weak form, with an integral over a domain"),
                );
            } else if weak && !matches!(r, ExprAst::Binary { op: BinOp::Eq, .. }) {
                self.error(span, text!("a weak form is an equality, `… = … ∀ v ∈ V`"));
            }
        }
        self.fields = around;
    }

    /// `u = g on Γ`, `u₁ = 0 on Γ` of a field; the others are those of 8.8.
    fn condition(&mut self, c: &mut PatchConditionAst) {
        let Some(ExprAst::Binary {
            op: BinOp::Eq,
            left,
            right,
            ..
        }) = &mut c.relation
        else {
            return;
        };
        if let ExprAst::Ident { name, span } = left.as_ref()
            && !self.fields.contains_key(name)
            && let Some((base, k)) = numbered(name)
            && self.fields.contains_key(base)
        {
            let start = ExprAst::Number {
                value: k as f64,
                unit: None,
                span: *span,
            };
            **left = ExprAst::Index {
                target: Box::new(ident(base, *span)),
                indices: vec![IndexSlice {
                    start,
                    end: None,
                    whole: false,
                }],
                span: *span,
            };
        }
        let field = match left.as_ref() {
            ExprAst::Ident { name, .. } => name,
            // `∂u/∂t = w at t = 0`
            ExprAst::Call { .. } if c.time.is_some() => match rate_of(left) {
                Some(name) => {
                    let (name, span) = (name.to_string(), left.span());
                    let value = call_of(VALUE, vec![ident(&name, span)], span);
                    **left = call_of("TtTimeDerivative", vec![value], span);
                    return self.inside(right, false, 0);
                }
                None => return,
            },
            ExprAst::Index { target, indices, .. } if indices.len() == 1 => match target.as_ref() {
                ExprAst::Ident { name, .. } => name,
                _ => return,
            },
            _ => return,
        };
        if self.fields.contains_key(field) {
            self.inside(right, false, 0);
        }
    }

    /// An expression that is not under an integral over a region.
    fn outside(&mut self, e: &mut ExprAst, depth: usize) {
        if let Some(written) = self.written_out(e, depth) {
            *e = written;
            return self.outside(e, depth + 1);
        }
        if let ExprAst::Call {
            callee,
            data_args,
            span,
            ..
        } = e
        {
            if callee == OVER {
                let region = print_expr(&data_args[1].value);
                let boundary = region.strip_prefix('∂').is_some_and(|r| self.regions.contains(r));
                // a part of the boundary is a name declared with `{… ∈ ∂Ω : …}` or `∂Ω = Γ_a ∪ Γ_b`
                let known = boundary || self.names.contains(&region);
                if !known || self.fields.contains_key(&region) {
                    let msg = text!(
                        "`${region}` is not a domain nor a part of its boundary: an integral is over `Ω`, `∂Ω` or `Γ = {(x, y) ∈ ∂Ω : …}`",
                        region
                    );
                    return self.error(*span, msg);
                }
                let on_boundary = !self.regions.contains(&region);
                return self.inside(&mut data_args[0].value, on_boundary, depth);
            }
            if self.fields.contains_key(callee) {
                data_args.iter_mut().for_each(|a| self.outside(&mut a.value, depth));
                return self.at_a_point(e);
            }
        }
        children(e).into_iter().for_each(|c| self.outside(c, depth));
    }

    /// `u(a, b)`: `TtFieldValue(u, a, b)`.
    fn at_a_point(&mut self, e: &mut ExprAst) {
        let ExprAst::Call {
            callee,
            data_args,
            span,
            ..
        } = e
        else {
            return;
        };
        let mut args = vec![ident(callee, *span)];
        args.extend(data_args.iter().map(|a| a.value.clone()));
        *e = call_of(VALUE, args, *span);
    }

    /// The rule of a function of fields with its arguments in the place of its variables.
    fn written_out(&mut self, e: &ExprAst, depth: usize) -> Option<ExprAst> {
        let ExprAst::Call {
            callee,
            subscript,
            data_args,
            span,
            ..
        } = e
        else {
            return None;
        };
        let name = match subscript {
            Some(s) => format!("{callee}_{s}"),
            None => callee.clone(),
        };
        let (variables, rule) = self.of_fields.get(&name)?.clone();
        if variables.len() != data_args.len() || depth > MAX_DEPTH {
            let msg = text!(
                "`${function}` has ${count} variables, `${variables}`, and is given ${given}",
                function = name,
                count = variables.len(),
                variables = variables.join(", "),
                given = data_args.len()
            );
            self.error(*span, msg);
            return Some(ExprAst::Number {
                value: 0.0,
                unit: None,
                span: *span,
            });
        }
        let values: HashMap<&String, &ExprAst> = variables.iter().zip(data_args.iter().map(|a| &a.value)).collect();
        fn put(e: &mut ExprAst, values: &HashMap<&String, &ExprAst>) {
            if let ExprAst::Ident { name, span } = e {
                if let Some(v) = values.get(name) {
                    *e = (*v).clone();
                } else if let Some(v) = name.strip_suffix('ᵀ').and_then(|n| values.get(&n.to_string())) {
                    *e = ExprAst::Postfix {
                        op: PostfixOp::Transpose,
                        expr: Box::new((*v).clone()),
                        span: *span,
                    };
                }
                return;
            }
            children(e).into_iter().for_each(|c| put(c, values));
        }
        let mut out = rule;
        put(&mut out, &values);
        Some(out)
    }

    /// An expression at a point of a region.
    fn inside(&mut self, e: &mut ExprAst, boundary: bool, depth: usize) {
        if let Some(written) = self.written_out(e, depth) {
            *e = written;
            return self.inside(e, boundary, depth + 1);
        }
        let new = match e {
            ExprAst::Ident { name, span } => {
                if self.fields.contains_key(name) {
                    call_of(VALUE, vec![ident(name, *span)], *span)
                } else if let Some(base) = name.strip_suffix('ᵀ').filter(|b| self.fields.contains_key(*b)) {
                    let value = call_of(VALUE, vec![ident(base, *span)], *span);
                    ExprAst::Postfix {
                        op: PostfixOp::Transpose,
                        expr: Box::new(value),
                        span: *span,
                    }
                } else if let Some((base, k)) =
                    numbered(name).filter(|(b, _)| !self.names.contains(name) && self.fields.contains_key(*b))
                {
                    let start = ExprAst::Number {
                        value: k as f64,
                        unit: None,
                        span: *span,
                    };
                    ExprAst::Index {
                        target: Box::new(call_of(VALUE, vec![ident(base, *span)], *span)),
                        indices: vec![IndexSlice {
                            start,
                            end: None,
                            whole: false,
                        }],
                        span: *span,
                    }
                } else if boundary && name == "n" && !self.names.contains(name) {
                    call_of(NORMAL, Vec::new(), *span)
                } else if let Some(variables) = self.functions.get(name) {
                    // `f(x, y, t) ≔ …` is f at the point and at the time
                    let time =
                        variables.len() == self.coordinates.len() + 1 && variables.last().is_some_and(|v| v == "t");
                    if variables.len() != self.coordinates.len() && !time {
                        let msg = text!(
                            "`${function}` alone is its value at the point, and the coordinates are `${coordinates}`: write `let (x, y) ∈ Ω` and `${function}(x, y) ≔ …`",
                            function = name,
                            coordinates = self.coordinates.join(", ")
                        );
                        return self.error(*span, msg);
                    }
                    let at = self.coordinates.iter().map(String::as_str).chain(time.then_some("t"));
                    call_of(name, at.map(|c| ident(c, *span)).collect(), *span)
                } else {
                    return;
                }
            }
            ExprAst::Unary {
                op: UnOp::Nabla,
                expr,
                span,
            } => match self.gradient(expr, depth) {
                Some(g) => g,
                None => {
                    let msg = text!(
                        "`∇` under an integral is of a field, a function of a space such as `u ∈ P₁(𝓣)`: `${expression}` is not one",
                        expression = print_expr(expr)
                    );
                    return self.error(*span, msg);
                }
            },
            ExprAst::Unary {
                op: UnOp::Laplacian,
                expr,
                span,
            } => {
                let msg = text!(
                    "`∇²${field}` is not a value of a function made of polynomials on each cell: integrate by parts, `−∫_Ω ∇²u v = ∫_Ω ∇u·∇v − ∫_{∂Ω} ∇u·n v`",
                    field = print_expr(expr)
                );
                return self.error(*span, msg);
            }
            ExprAst::Call {
                callee,
                data_args,
                span,
                ..
            } => match callee.as_str() {
                "div" => match self.gradient(&data_args[0].value, depth) {
                    Some(g) => call_of("tr", vec![g], *span),
                    None => {
                        let msg = text!(
                            "`∇·` under an integral is of a field with components: `${expression}` is not one",
                            expression = print_expr(&data_args[0].value)
                        );
                        return self.error(*span, msg);
                    }
                },
                // `∂u/∂t`, `∂²u/∂t²`
                "partial" if data_args.len() > 1 && data_args[1..].iter().all(|a| print_expr(&a.value) == "t") => {
                    self.inside(&mut data_args[0].value, boundary, depth);
                    let rate = |e: ExprAst, _: &CallArg| call_of("TtTimeDerivative", vec![e], *span);
                    data_args[1..].iter().fold(data_args[0].value.clone(), rate)
                }
                "partial" if data_args.len() == 2 => {
                    let along = print_expr(&data_args[1].value);
                    let axis = self.coordinates.iter().position(|c| *c == along);
                    match (axis, self.gradient(&data_args[0].value, depth)) {
                        (Some(k), Some(g)) => ExprAst::Index {
                            target: Box::new(g),
                            indices: vec![IndexSlice {
                                start: ExprAst::Number {
                                    value: (k + 1) as f64,
                                    unit: None,
                                    span: *span,
                                },
                                end: None,
                                whole: false,
                            }],
                            span: *span,
                        },
                        _ => return,
                    }
                }
                DOUBLE_DOT => {
                    data_args
                        .iter_mut()
                        .for_each(|a| self.inside(&mut a.value, boundary, depth));
                    let product = ExprAst::Binary {
                        op: BinOp::Hadamard,
                        left: Box::new(data_args[0].value.clone()),
                        right: Box::new(data_args[1].value.clone()),
                        span: *span,
                    };
                    call_of("sum", vec![product], *span)
                }
                OVER => return self.error(*span, text!("an integral over a domain inside another one")),
                name if self.fields.contains_key(name) => {
                    data_args
                        .iter_mut()
                        .for_each(|a| self.inside(&mut a.value, boundary, depth));
                    // `p (∇·v)`: a product, which has a field in its other factor, and not the value of p at a point
                    if let [CallArg { value, .. }] = data_args.as_slice()
                        && (self.coordinates.len() > 1 || at_the_point(value))
                    {
                        *e = ExprAst::Binary {
                            op: BinOp::Mul,
                            left: Box::new(call_of(VALUE, vec![ident(name, *span)], *span)),
                            right: Box::new(value.clone()),
                            span: *span,
                        };
                        return;
                    }
                    return self.at_a_point(e);
                }
                _ => {
                    data_args
                        .iter_mut()
                        .for_each(|a| self.inside(&mut a.value, boundary, depth));
                    return;
                }
            },
            _ => {
                children(e).into_iter().for_each(|c| self.inside(c, boundary, depth));
                return;
            }
        };
        *e = new;
    }

    /// `∇e` of a field, or of a sum of fields times numbers.
    fn gradient(&mut self, e: &ExprAst, depth: usize) -> Option<ExprAst> {
        if let Some(written) = self.written_out(e, depth) {
            return self.gradient(&written, depth + 1);
        }
        let transposed = |g: ExprAst, span: Span| ExprAst::Postfix {
            op: PostfixOp::Transpose,
            expr: Box::new(g),
            span,
        };
        Some(match e {
            ExprAst::Ident { name, span } if self.fields.contains_key(name) => {
                call_of(GRADIENT, vec![e.clone()], *span)
            }
            // `∇wᵀ` is the transpose of the gradient, as a book writes it
            ExprAst::Ident { name, span } => {
                transposed(self.gradient(&ident(name.strip_suffix('ᵀ')?, *span), depth)?, *span)
            }
            ExprAst::Postfix {
                op: PostfixOp::Transpose,
                expr,
                span,
            } => transposed(self.gradient(expr, depth)?, *span),
            ExprAst::Unary {
                op: UnOp::Neg,
                expr,
                span,
            } => ExprAst::Unary {
                op: UnOp::Neg,
                expr: Box::new(self.gradient(expr, depth)?),
                span: *span,
            },
            ExprAst::Binary {
                op: op @ (BinOp::Add | BinOp::Sub),
                left,
                right,
                span,
            } => ExprAst::Binary {
                op: *op,
                left: Box::new(self.gradient(left, depth)?),
                right: Box::new(self.gradient(right, depth)?),
                span: *span,
            },
            ExprAst::Binary {
                op: op @ (BinOp::Mul | BinOp::Dot),
                left,
                right,
                span,
            } if const_num(left).is_some() => ExprAst::Binary {
                op: *op,
                left: left.clone(),
                right: Box::new(self.gradient(right, depth)?),
                span: *span,
            },
            _ => return None,
        })
    }
}
