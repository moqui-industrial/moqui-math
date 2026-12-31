//! Sets made of sets (Language.md 8.18, B2): `∪`, `∩`, `∖`, the comprehension `{x ∈ A | P(x)}`, `|S|`, `⊆`, `⊂`,
//! `=` between sets, and the quantifiers over them. A subset of a carrier K is its characteristic function χ : K → 𝔹
//! (𝒫(K) ≅ 𝔹^K). What the text fixes is folded to members by value (a `let`, or a set written inline as a domain);
//! what depends on data is a boolean array over K computed by the run, and a quantifier over it is evaluated on the
//! positions of its members only (`nonzero`, then `index_select`), so the body is never read outside the subset.

use super::*;

/// A set read over a carrier: the whole carrier, no member, or a boolean array over the carrier.
pub(super) enum Chi {
    All,
    None,
    Expr(ExprAst),
}

/// The number that is the value of a member, or the boolean 1/0, of a condition made of numbers fixed in the text.
fn fixed_value(e: &ExprAst, var: &str, x: f64, sets: &dyn Fn(&ExprAst) -> Option<Vec<f64>>) -> Option<f64> {
    let b = |v: bool| if v { 1.0 } else { 0.0 };
    Some(match e {
        ExprAst::Number { value, .. } => *value,
        ExprAst::Ident { name, .. } if name == var => x,
        ExprAst::Ident { name, .. } if is_pi_constant(name) => std::f64::consts::PI,
        ExprAst::SetLit { items, .. } if items.len() == 1 => fixed_value(&items[0], var, x, sets)?,
        ExprAst::Unary { op: UnOp::Neg, expr, .. } => -fixed_value(expr, var, x, sets)?,
        ExprAst::Unary { op: UnOp::Not, expr, .. } => b(fixed_value(expr, var, x, sets)? == 0.0),
        ExprAst::Abs { expr, .. } => fixed_value(expr, var, x, sets)?.abs(),
        ExprAst::Binary { op: op @ (BinOp::In | BinOp::NotIn), left, right, .. } => {
            let v = fixed_value(left, var, x, sets)?;
            let inside = sets(right)?.contains(&v);
            b(inside == (*op == BinOp::In))
        }
        ExprAst::Binary { op, left, right, .. } => {
            let (l, r) = (fixed_value(left, var, x, sets)?, fixed_value(right, var, x, sets)?);
            match op {
                BinOp::Add => l + r,
                BinOp::Sub => l - r,
                BinOp::Mul | BinOp::Dot => l * r,
                BinOp::Div if r != 0.0 => l / r,
                BinOp::Pow => l.powf(r),
                BinOp::Eq => b(l == r),
                BinOp::Ne => b(l != r),
                BinOp::Lt => b(l < r),
                BinOp::Le => b(l <= r),
                BinOp::Gt => b(l > r),
                BinOp::Ge => b(l >= r),
                BinOp::And => b(l != 0.0 && r != 0.0),
                BinOp::Or => b(l != 0.0 || r != 0.0),
                _ => return None,
            }
        }
        ExprAst::Call { callee, data_args, role_args, .. } if callee == "remainder" && data_args.len() == 2 && role_args.is_empty() => {
            let (a, n) = (fixed_value(&data_args[0].value, var, x, sets)?, fixed_value(&data_args[1].value, var, x, sets)?);
            if n == 0.0 {
                return None;
            }
            a - n * (a / n).floor()
        }
        _ => return None,
    })
}

/// The variable, the domain and the condition of `{x ∈ D | P}` (or `{x ∈ D : P}`).
fn comprehension(e: &ExprAst) -> Option<(&str, &ExprAst, &ExprAst)> {
    match e {
        ExprAst::Call { callee, data_args, role_args, .. }
            if (callee == crate::forms::COMPREHENSION || callee == crate::forms::PART) && data_args.len() == 3 && role_args.is_empty() =>
        {
            match &data_args[0].value {
                ExprAst::Ident { name, .. } => Some((name.as_str(), &data_args[1].value, &data_args[2].value)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn ident(name: &str, span: Span) -> ExprAst {
    ExprAst::Ident { name: name.to_string(), span }
}

fn number(value: f64, span: Span) -> ExprAst {
    ExprAst::Number { value, unit: None, span }
}

fn binary(op: BinOp, left: ExprAst, right: ExprAst, span: Span) -> ExprAst {
    ExprAst::Binary { op, left: Box::new(left), right: Box::new(right), span }
}

fn not(e: ExprAst, span: Span) -> ExprAst {
    ExprAst::Unary { op: UnOp::Not, expr: Box::new(e), span }
}

fn call(callee: &str, data: Vec<ExprAst>, roles: Vec<(&str, ExprAst)>, span: Span) -> ExprAst {
    ExprAst::Call {
        callee: callee.to_string(),
        subscript: None,
        data_args: data.into_iter().map(|value| CallArg { name: None, value, span }).collect(),
        role_args: roles.into_iter().map(|(n, value)| CallArg { name: Some(n.to_string()), value, span }).collect(),
        span,
    }
}

/// `𝟙(e)`, the numbers 1 and 0 of a boolean.
fn indicator(e: ExprAst, span: Span) -> ExprAst {
    call("𝟙", vec![e], Vec::new(), span)
}

/// The members in order, each once.
fn union_of(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = a.to_vec();
    out.extend(b.iter().filter(|x| !a.contains(x)));
    out
}

impl Lowerer<'_> {
    /// Whether `e` is a set: a set of the definition, a subset computed by a formula, `∪ ∩ ∖` of sets, a
    /// comprehension over one, or `{…}` of numbers.
    pub(super) fn is_set_expr(&self, e: &ExprAst) -> bool {
        match e {
            ExprAst::Ident { name, .. } => {
                matches!(self.d().syms.get(name).map(|s| &s.kind), Some(Kind::Set { .. })) || self.d().subsets.contains_key(name)
            }
            ExprAst::SetLit { items, .. } => items.iter().all(|i| const_num(i).is_some()),
            ExprAst::Binary { op: BinOp::Union | BinOp::Inter | BinOp::SetDiff, left, right, .. } => {
                self.is_set_expr(left) && self.is_set_expr(right)
            }
            _ => comprehension(e).is_some_and(|(_, domain, _)| self.is_set_expr(domain)),
        }
    }

    /// The members of a set that the text fixes, as numbers, matched by value; `None` when one depends on data or on
    /// the model.
    pub(super) fn fold(&self, e: &ExprAst) -> Option<Vec<f64>> {
        match e {
            ExprAst::Ident { name, .. } => self.member_values(name),
            ExprAst::SetLit { items, .. } => Some(items.iter().map(const_num).collect::<Option<Vec<f64>>>()?.iter().fold(Vec::new(), |acc, x| union_of(&acc, &[*x]))),
            ExprAst::Binary { op, left, right, .. } => {
                let (l, r) = (self.fold(left)?, self.fold(right)?);
                match op {
                    BinOp::Union => Some(union_of(&l, &r)),
                    BinOp::Inter => Some(l.into_iter().filter(|x| r.contains(x)).collect()),
                    BinOp::SetDiff => Some(l.into_iter().filter(|x| !r.contains(x)).collect()),
                    _ => None,
                }
            }
            _ => {
                let (var, domain, condition) = comprehension(e)?;
                let members = self.fold(domain)?;
                let sets = |s: &ExprAst| if self.is_set_expr(s) { self.fold(s) } else { None };
                let mut kept = Vec::new();
                for x in members {
                    if fixed_value(condition, var, x, &sets)? != 0.0 {
                        kept.push(x);
                    }
                }
                Some(kept)
            }
        }
    }

    /// The set of these members, declared once under its members as name (`{3, 4}`): the same members give the same
    /// records whatever the text and its bound names.
    pub(super) fn fixed_set(&mut self, members: &[f64]) -> String {
        let span = self.span;
        let lit = ExprAst::SetLit { items: members.iter().map(|m| number(*m, span)).collect(), span };
        let name = print_expr(&lit);
        if !self.d().syms.contains_key(&name) {
            self.value_decl(&name, &lit, "");
        }
        name
    }

    /// The carrier of a set expression: the one set every part is a subset of, or, for sets of fixed numbers, their
    /// union by value. `None` when the parts are over two carriers.
    pub(super) fn carrier(&mut self, e: &ExprAst) -> Option<String> {
        match e {
            ExprAst::Ident { name, .. } => match self.d().subsets.get(name) {
                Some(k) => Some(k.clone()),
                None => Some(name.clone()),
            },
            ExprAst::SetLit { .. } => {
                let members = self.fold(e)?;
                Some(self.fixed_set(&members))
            }
            ExprAst::Binary { left, right, .. } => {
                let (a, b) = (self.carrier(left)?, self.carrier(right)?);
                if a == b {
                    return Some(a);
                }
                let (va, vb) = (self.member_values(&a)?, self.member_values(&b)?);
                if vb.iter().all(|x| va.contains(x)) {
                    Some(a)
                } else if va.iter().all(|x| vb.contains(x)) {
                    Some(b)
                } else {
                    Some(self.fixed_set(&union_of(&va, &vb)))
                }
            }
            _ => {
                let (_, domain, _) = comprehension(e)?;
                self.carrier(domain)
            }
        }
    }

    /// The boolean array over `k` that is true on the members of `e`, or the whole carrier, or no member.
    pub(super) fn chi(&mut self, e: &ExprAst, k: &str) -> Result<Chi, Text> {
        let span = self.span;
        let two = |name: &str| {
            text!(
                "${set} and ${carrier} are two carriers: the parts of a set expression are subsets of one set, or sets of numbers fixed in the text (Language.md 8.18)",
                set = name,
                carrier = k
            )
        };
        match e {
            ExprAst::Ident { name, .. } if name == k => Ok(Chi::All),
            ExprAst::Ident { name, .. } if self.d().subsets.contains_key(name) => {
                if self.d().subsets[name] == k {
                    Ok(Chi::Expr(e.clone()))
                } else {
                    Err(two(name))
                }
            }
            ExprAst::Binary { op, left, right, .. } if matches!(op, BinOp::Union | BinOp::Inter | BinOp::SetDiff) => {
                let (l, r) = (self.chi(left, k)?, self.chi(right, k)?);
                Ok(match (op, l, r) {
                    (BinOp::Union, Chi::All, _) | (BinOp::Union, _, Chi::All) => Chi::All,
                    (BinOp::Union, Chi::None, x) | (BinOp::Union, x, Chi::None) => x,
                    (BinOp::Union, Chi::Expr(a), Chi::Expr(b)) => Chi::Expr(binary(BinOp::Or, a, b, span)),
                    (BinOp::Inter, Chi::None, _) | (BinOp::Inter, _, Chi::None) => Chi::None,
                    (BinOp::Inter, Chi::All, x) | (BinOp::Inter, x, Chi::All) => x,
                    (BinOp::Inter, Chi::Expr(a), Chi::Expr(b)) => Chi::Expr(binary(BinOp::And, a, b, span)),
                    (_, Chi::None, _) | (_, _, Chi::All) => Chi::None,
                    (_, x, Chi::None) => x,
                    (_, Chi::All, Chi::Expr(b)) => Chi::Expr(not(b, span)),
                    (_, Chi::Expr(a), Chi::Expr(b)) => Chi::Expr(binary(BinOp::And, a, not(b, span), span)),
                })
            }
            _ if comprehension(e).is_some() => {
                let (var, domain, condition) = comprehension(e).expect("a comprehension");
                let (var, condition) = (var.to_string(), condition.clone());
                match self.chi(domain, k)? {
                    Chi::None => Ok(Chi::None),
                    Chi::All => match self.over_carrier(&condition, &var, k, None) {
                        Ok(p) => Ok(Chi::Expr(self.spread(p, k)?)),
                        // a quantifier or an array of two indices in the condition: its array over K (B3)
                        Err(t) => self.condition_array(&var, k, &condition).map(Chi::Expr).ok_or(t),
                    },
                    Chi::Expr(d) if matches!(domain, ExprAst::Ident { .. }) && self.over_carrier(&condition, &var, k, None).is_err() => {
                        // over a named subset: the membership written in, the condition defined everywhere (B3)
                        let ExprAst::Ident { name, .. } = domain else { unreachable!("matched above") };
                        let both = binary(BinOp::And, ident(&format!("{name}_{var}"), span), condition.clone(), span);
                        let fallback = self.over_carrier(&condition, &var, k, None).err().unwrap_or_default();
                        let _ = d;
                        match self.is_total(&condition) {
                            true => self.condition_array(&var, k, &both).map(Chi::Expr).ok_or(fallback),
                            false => Err(fallback),
                        }
                    }
                    Chi::Expr(d) => {
                        // Q only on the members of the domain, written back over K
                        let at = self.positions(&d);
                        let q = self.over_carrier(&condition, &var, k, Some(&at))?;
                        let zeros = binary(BinOp::Mul, number(0.0, span), indicator(d, span), span);
                        let back = call("index_copy", vec![zeros], vec![("dim", number(1.0, span)), ("index", at), ("src", indicator(q, span))], span);
                        Ok(Chi::Expr(binary(BinOp::Ne, back, number(0.0, span), span)))
                    }
                }
            }
            _ if self.fold(e).is_some_and(|m| m.is_empty()) => Ok(Chi::None),
            _ => {
                // a set of fixed numbers inside the carrier, matched by value
                let (Some(of), Some(on)) = (self.fold(e), self.member_values(k)) else {
                    return Err(two(&print_expr(e)));
                };
                if on.iter().all(|x| of.contains(x)) {
                    return Ok(Chi::All);
                }
                if !on.iter().any(|x| of.contains(x)) {
                    return Ok(Chi::None);
                }
                let label = match e {
                    ExprAst::Ident { name, .. } => name.clone(),
                    _ => self.fixed_set(&of),
                };
                let name = format!("χ⟨{label},{k}⟩");
                if !self.d().syms.contains_key(&name) {
                    let dim = self.set_dim(k).expect("a set");
                    let values = on.iter().map(|x| if of.contains(x) { 1.0 } else { 0.0 }).collect();
                    self.array_decl(&name, vec![dim], Elem::Real, Some(vec![values]), None, None, false);
                }
                Ok(Chi::Expr(binary(BinOp::Ne, ident(&name, span), number(0.0, span), span)))
            }
        }
    }

    /// A boolean array over `k` true everywhere, from the members of `k` when the text fixes them.
    fn everywhere(&mut self, k: &str) -> Result<ExprAst, Text> {
        let span = self.span;
        let Some(on) = self.member_values(k) else {
            return Err(text!(
                "the whole of ${set}, whose members come with the model, is not an array of this version: write ${set} itself (Language.md 8.18)",
                set = k
            ));
        };
        let name = format!("χ⟨{k},{k}⟩");
        if !self.d().syms.contains_key(&name) {
            let dim = self.set_dim(k).expect("a set");
            self.array_decl(&name, vec![dim], Elem::Real, Some(vec![vec![1.0; on.len()]]), None, None, false);
        }
        Ok(binary(BinOp::Ne, ident(&name, span), number(0.0, span), span))
    }

    /// The array of a set over its carrier, the whole carrier and no member included.
    pub(super) fn as_array(&mut self, c: Chi, k: &str) -> Result<ExprAst, Text> {
        let span = self.span;
        match c {
            // a datum declared in 𝔹 (`{x ∈ K | b_x}` is `b`) is a number in arithmetic: its subset is `b ≠ 0`
            Chi::Expr(ExprAst::Ident { ref name, .. })
                if self.d().syms.get(name).is_some_and(|s| s.trans.is_none() && matches!(s.elem, Elem::Bool)) =>
            {
                let Chi::Expr(e) = c else { unreachable!("matched above") };
                Ok(binary(BinOp::Ne, e, number(0.0, span), span))
            }
            Chi::Expr(e) => Ok(e),
            Chi::All => self.everywhere(k),
            Chi::None => Ok(not(self.everywhere(k)?, span)),
        }
    }

    /// A condition over K that may not depend on its member, as an array over K.
    fn spread(&mut self, p: ExprAst, k: &str) -> Result<ExprAst, Text> {
        if self.shape_of(&p).is_empty() {
            let all = self.everywhere(k)?;
            return Ok(binary(BinOp::And, p, all, self.span));
        }
        Ok(p)
    }

    /// The 1-based positions of the members of a subset, computed by the run: `squeeze(nonzero(χ); dim = 2)`.
    pub(super) fn positions(&self, chi: &ExprAst) -> ExprAst {
        let span = self.span;
        call("squeeze", vec![call("nonzero", vec![chi.clone()], Vec::new(), span)], vec![("dim", number(2.0, span))], span)
    }

    /// `p`, a condition or a term of the member `var` of `k`, as a whole array over `k` (or over the positions `at`
    /// only): `v_x` is `v`, `x` is `ι⟨K⟩`, `x ∈ S` is the array of S; at the positions, each array is taken there by
    /// `index_select`, so nothing is read outside them.
    pub(super) fn over_carrier(&mut self, p: &ExprAst, var: &str, k: &str, at: Option<&ExprAst>) -> Result<ExprAst, Text> {
        let span = self.span;
        let take = |e: ExprAst, at: Option<&ExprAst>| match at {
            Some(at) => call("index_select", vec![e], vec![("dim", number(1.0, span)), ("index", at.clone())], span),
            None => e,
        };
        let deeper = || {
            text!(
                "`${var}`: a quantifier, a sum or an array of several indices in the body over a subset of ${set} is computed on all of ${set}, so the body must be defined at every member (Language.md 8.18, B3); with `${var}` alone it is computed at the members only",
                var = var,
                set = k
            )
        };
        match p {
            ExprAst::Ident { name, .. } if name == var => {
                if self.member_values(k).is_none() {
                    return Err(text!(
                        "`${var}` is a member of ${set}, which is a number only when the members of ${set} are numbers fixed in the text",
                        var = var,
                        set = k
                    ));
                }
                let iota = self.inclusion(k);
                Ok(take(ident(&iota, span), at))
            }
            ExprAst::Ident { name, .. } => {
                let Some((base, axes)) = self.index_notation(name) else {
                    return Ok(p.clone());
                };
                if !axes.iter().flatten().any(|i| i == var) {
                    return Ok(p.clone());
                }
                let over_k = match self.d().syms.get(&base).map(|s| s.shape.as_slice()) {
                    Some([Dim::S { label, .. }]) => label == k,
                    _ => false,
                };
                if axes.len() != 1 || !over_k {
                    return Err(deeper());
                }
                let value = ident(&base, span);
                // a boolean is taken as its numbers, then read again as a boolean
                if self.d().subsets.contains_key(&base) && at.is_some() {
                    return Ok(binary(BinOp::Ne, take(indicator(value, span), at), number(0.0, span), span));
                }
                Ok(take(value, at))
            }
            ExprAst::Binary { op: op @ (BinOp::In | BinOp::NotIn), left, right, .. }
                if matches!(left.as_ref(), ExprAst::Ident { name, .. } if name == var) && self.is_set_expr(right) =>
            {
                let c = self.chi(right, k)?;
                let a = self.as_array(c, k)?;
                let a = match at {
                    Some(at) => binary(BinOp::Ne, take(indicator(a, span), Some(at)), number(0.0, span), span),
                    None => a,
                };
                Ok(if *op == BinOp::NotIn { not(a, span) } else { a })
            }
            ExprAst::BigOp { .. } => {
                let mut names = Vec::new();
                idents_of(p, &mut names);
                if names.iter().any(|n| n == var || self.index_notation(n).is_some_and(|(_, ax)| ax.iter().flatten().any(|i| i == var))) {
                    Err(deeper())
                } else {
                    Ok(p.clone())
                }
            }
            _ => {
                let mut out = p.clone();
                for c in crate::derivative::children(&mut out) {
                    *c = self.over_carrier(c, var, k, at)?;
                }
                Ok(out)
            }
        }
    }

    /// `∃`, `∀`, `∃!`, `Σ` of `body` over a set expression that the text does not fix: on the positions of its members,
    /// computed by the run. A body without the variable is read with the count of the members.
    pub(super) fn quantify_computed(&mut self, op: BigOpKind, var: &str, set: &ExprAst, body: &ExprAst) -> Result<ExprAst, Text> {
        let span = self.span;
        let Some(k) = self.carrier(set) else {
            return Err(text!("the parts of ${set} are over two carriers (Language.md 8.18)", set = print_expr(set)));
        };
        let d = self.chi(set, &k)?;
        let d = self.as_array(d, &k)?;
        let at = self.positions(&d);
        let b = self.over_carrier(body, var, &k, Some(&at))?;
        if self.shape_of(&b).is_empty() {
            let count = call("sum", vec![indicator(d, span)], Vec::new(), span);
            return Ok(match op {
                BigOpKind::Exists => binary(BinOp::And, binary(BinOp::Gt, count, number(0.0, span), span), b, span),
                BigOpKind::Forall => binary(BinOp::Or, binary(BinOp::Eq, count, number(0.0, span), span), b, span),
                BigOpKind::ExistsOne => binary(BinOp::And, binary(BinOp::Eq, count, number(1.0, span), span), b, span),
                _ => binary(BinOp::Mul, count, b, span),
            });
        }
        Ok(match op {
            BigOpKind::Exists => call("any", vec![b], Vec::new(), span),
            BigOpKind::Forall => not(call("any", vec![not(b, span)], Vec::new(), span), span),
            BigOpKind::ExistsOne => binary(BinOp::Eq, call("sum", vec![indicator(b, span)], Vec::new(), span), number(1.0, span), span),
            BigOpKind::Sum => call("sum", vec![b], Vec::new(), span),
            BigOpKind::Prod => {
                return Err(text!("`Π` over a subset comes with the indexed products (Language.md 8.18, B5)"));
            }
        })
    }

    /// `|S|`: the number of members, fixed by the text or counted by the run.
    pub(super) fn cardinality(&mut self, s: &ExprAst) -> Result<ExprAst, Text> {
        let span = self.span;
        if let Some(members) = self.fold(s) {
            return Ok(number(members.len() as f64, span));
        }
        let Some(k) = self.carrier(s) else {
            return Err(text!("the parts of ${set} are over two carriers (Language.md 8.18)", set = print_expr(s)));
        };
        match self.chi(s, &k)? {
            Chi::None => Ok(number(0.0, span)),
            Chi::All => Err(text!(
                "|${set}|: the number of members of ${set} comes with the model, and is not a value of this version (Language.md 8.18)",
                set = k
            )),
            Chi::Expr(d) => Ok(call("sum", vec![indicator(d, span)], Vec::new(), span)),
        }
    }

    /// `S ⊆ T`, `S ⊂ T`, `S = T`, `S ≠ T` between sets, booleans of the run over their carrier.
    pub(super) fn set_relation(&mut self, relation: &str, s: &ExprAst, t: &ExprAst) -> Result<ExprAst, Text> {
        let span = self.span;
        let both = binary(BinOp::Union, s.clone(), t.clone(), span);
        let Some(k) = self.carrier(&both) else {
            return Err(text!("${s} and ${t} are subsets of two carriers (Language.md 8.18)", s = print_expr(s), t = print_expr(t)));
        };
        let (cs, ct) = (self.chi(s, &k)?, self.chi(t, &k)?);
        let (a, b) = (self.as_array(cs, &k)?, self.as_array(ct, &k)?);
        let any = |e: ExprAst| call("any", vec![e], Vec::new(), span);
        let subset = |a: &ExprAst, b: &ExprAst| not(any(binary(BinOp::And, a.clone(), not(b.clone(), span), span)), span);
        Ok(match relation {
            "⊆" => subset(&a, &b),
            "⊂" => binary(BinOp::And, subset(&a, &b), any(binary(BinOp::And, b.clone(), not(a.clone(), span), span)), span),
            "=" => binary(BinOp::And, subset(&a, &b), subset(&b, &a), span),
            _ => not(binary(BinOp::And, subset(&a, &b), subset(&b, &a), span), span),
        })
    }

    /// Whether `e` is defined at every member of the sets it ranges over (Language.md 8.18, B3): no division, `log`, `√`,
    /// inverse, power that is not a whole number of 0 or more, or function of the text.
    pub(super) fn is_total(&self, e: &ExprAst) -> bool {
        if self.application(e).is_some() {
            return false;
        }
        match e {
            ExprAst::Binary { op: BinOp::Div | BinOp::Solve, .. } | ExprAst::Sqrt { .. } => false,
            ExprAst::Binary { op: BinOp::Pow, left, right, .. } => {
                let exponent = match right.as_ref() {
                    ExprAst::SetLit { items, .. } if items.len() == 1 => &items[0],
                    other => other,
                };
                const_num(exponent).is_some_and(|p| p >= 0.0 && p.fract() == 0.0) && self.is_total(left)
            }
            ExprAst::Postfix { op: PostfixOp::Inverse | PostfixOp::PseudoInv, .. } => false,
            ExprAst::Call { callee, .. }
                if matches!(
                    callee.as_str(),
                    "log" | "ln" | "log2" | "log10" | "log1p" | "sqrt" | "rsqrt" | "reciprocal" | "acos" | "asin" | "acosh" | "atanh" | "tan" | "fmod" | "remainder" | "solve" | "inv"
                ) =>
            {
                false
            }
            _ => {
                let mut copy = e.clone();
                crate::derivative::children(&mut copy).into_iter().all(|c| self.is_total(c))
            }
        }
    }

    /// The array over `k` of a condition of the member `var` that has a quantifier or an array of two indices, defined
    /// by the translation as `χ_x ≔ P` (Language.md 8.18, B3); `None` when the condition does not depend on `var`.
    pub(super) fn condition_array(&mut self, var: &str, k: &str, condition: &ExprAst) -> Option<ExprAst> {
        let span = self.span;
        let mut p = condition.clone();
        self.bind_member(&mut p, var, k);
        let applied = self.apply_quantifiers(&p);
        if self.axes_of(&applied) != [var.to_string()] {
            return None;
        }
        let name = format!("χ⟨{}⟩", self.out.len());
        let purpose = self.purpose_now.clone();
        self.define_value(&DefineLhs::Single(name.clone()), &p, None, &purpose);
        Some(ident(&name, span))
    }

    /// `{(x, y) ∈ A × B | P}`: the variables, the sets and the condition (Language.md 8.18, B3).
    pub(super) fn product_comprehension(&self, e: &ExprAst) -> Option<(Vec<String>, Vec<String>, ExprAst)> {
        let ExprAst::Call { callee, data_args, role_args, .. } = e else { return None };
        if !(callee == crate::forms::COMPREHENSION || callee == crate::forms::PART) || data_args.len() != 3 || !role_args.is_empty() {
            return None;
        }
        let ExprAst::Tuple { items, .. } = &data_args[0].value else { return None };
        let vars: Vec<String> = items
            .iter()
            .map(|i| match i {
                ExprAst::Ident { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect::<Option<_>>()?;
        let mut factors = Vec::new();
        cross_factors(&data_args[1].value, &mut factors);
        let sets: Vec<String> = factors
            .iter()
            .map(|f| match f {
                ExprAst::Ident { name, .. } if matches!(self.d().syms.get(name).map(|s| &s.kind), Some(Kind::Set { .. })) => Some(name.clone()),
                _ => None,
            })
            .collect::<Option<_>>()?;
        (sets.len() == vars.len()).then(|| (vars, sets, data_args[2].value.clone()))
    }

    /// `R ≔ {(x, y) ∈ A × B | P}`: the matrix `R_{x,y} ≔ P` in 𝔹, marked as a subset of A × B (Language.md 8.18, B3).
    pub(super) fn define_relation(&mut self, name: &str, vars: &[String], sets: &[String], condition: &ExprAst, label: Option<&str>, purpose: &str) {
        let span = self.span;
        for v in vars {
            if v.chars().count() != 1 || self.d().syms.contains_key(v) {
                self.error(
                    codes::QUANTIFIER,
                    text!("`${var}`: a variable of the pair is one letter that is not a name of the definition", var = v),
                );
                return;
            }
        }
        let mut p = condition.clone();
        for (v, k) in vars.iter().zip(sets) {
            self.bind_member(&mut p, v, k);
        }
        let applied = self.apply_quantifiers(&p);
        let axes = self.axes_of(&applied);
        let reversed: Vec<String> = vars.iter().rev().cloned().collect();
        if axes == vars {
            self.define_value(&DefineLhs::Single(name.to_string()), &p, label, purpose);
        } else if vars.len() == 2 && axes == reversed {
            let hidden = format!("{name}⟨ᵀ⟩");
            self.define_value(&DefineLhs::Single(hidden.clone()), &p, None, purpose);
            let t = ExprAst::Postfix { op: PostfixOp::Transpose, expr: Box::new(ident(&hidden, span)), span };
            self.define_value(&DefineLhs::Single(name.to_string()), &t, label, purpose);
        } else {
            self.error(
                codes::QUANTIFIER,
                text!(
                    "the condition of the relation `${name}` depends on each of its variables ${vars}: one that it does not read gives the same rows for all its members, write it with the other variables only",
                    name = name,
                    vars = vars.join(", ")
                ),
            );
            return;
        }
        self.mark_relation(name, sets);
    }

    /// `name` is a relation over `sets`: its boolean `Tensor` is a subset of their product (Language.md 8.18, B3).
    pub(super) fn mark_relation(&mut self, name: &str, sets: &[String]) {
        let id = self.obj_id(name);
        for i in 0..self.out.len() {
            let r = &self.out[i];
            if r.entity == "moqui.math.Tensor" && r.id == id {
                self.set_attr(i, "purposeEnumId", "TpSubset".into());
                self.set_attr(i, "dataTypeEnumId", "DtBool".into());
            }
        }
        if let Some(mut sym) = self.d().syms.get(name).cloned() {
            sym.elem = Elem::Bool;
            self.add_sym(name, sym);
        }
        self.dm().relations.insert(name.to_string(), sets.to_vec());
    }

    /// `∃ x ∈ S: P` over a computed subset S when P has a quantifier or an array of two indices: over the carrier K,
    /// with the membership written in, if P is total (Language.md 8.18, B3).
    pub(super) fn quantify_masked(&mut self, op: BigOpKind, var: &str, set: &ExprAst, body: &ExprAst) -> Option<ExprAst> {
        let span = self.span;
        if !self.is_total(body) {
            return None;
        }
        let k = self.carrier(set)?;
        let member = match set {
            ExprAst::Ident { name, .. } if self.d().subsets.contains_key(name) => name.clone(),
            _ => {
                let name = format!("S⟨{}⟩", self.out.len());
                let purpose = self.purpose_now.clone();
                let before = self.diags.len();
                self.define(&DefineLhs::Single(name.clone()), set, None, &purpose);
                if self.diags.len() > before || !self.d().subsets.contains_key(&name) {
                    return None;
                }
                name
            }
        };
        let m = ident(&format!("{member}_{var}"), span);
        let over = |op: BigOpKind, body: ExprAst| ExprAst::BigOp {
            op,
            var: var.to_string(),
            tuple: Vec::new(),
            summed: Vec::new(),
            set: Box::new(ident(&k, span)),
            body: Box::new(body),
            span,
        };
        Some(match op {
            BigOpKind::Forall => over(op, binary(BinOp::Or, not(m, span), body.clone(), span)),
            BigOpKind::Sum => over(op, binary(BinOp::Mul, indicator(m, span), body.clone(), span)),
            BigOpKind::Prod => return None,
            _ => over(op, binary(BinOp::And, m, body.clone(), span)),
        })
    }

    /// `∀ (x, y) ∈ R: P` over a relation in 𝔹: `∀ x ∈ A: ∀ y ∈ B: ¬R_{x,y} ∨ P`, `∃` with `∧`, `∃!` the count of the
    /// pairs (Language.md 8.18, B3); P total.
    pub(super) fn quantify_pairs(&mut self, op: BigOpKind, vars: &[String], relation: &str, body: Option<&ExprAst>) -> Result<ExprAst, Text> {
        let span = self.span;
        let sets = match self.d().relations.get(relation) {
            Some(s) => s.clone(),
            None => match self.d().syms.get(relation) {
                Some(s) if matches!(s.elem, Elem::Bool) && s.shape.iter().all(|d| matches!(d, Dim::S { .. })) => {
                    s.shape.iter().map(|d| match d { Dim::S { label, .. } => label.clone(), _ => unreachable!("sets only") }).collect()
                }
                _ => {
                    return Err(text!(
                        "`${set}` is not a relation in 𝔹 over sets of the definition: a pair ranges over `A × B` or over such a relation (Language.md 8.18, B3)",
                        set = relation
                    ));
                }
            },
        };
        if sets.len() != vars.len() {
            return Err(text!(
                "the relation `${set}` has pairs of ${want} members, not ${given}",
                set = relation,
                want = sets.len(),
                given = vars.len()
            ));
        }
        if body.is_some_and(|b| !self.is_total(b)) {
            return Err(text!(
                "over the pairs of `${set}` the body is computed at every pair of its sets, so it must be defined everywhere: no division, `log`, `√`, inverse or power that is not a whole number of 0 or more (Language.md 8.18, B3)",
                set = relation
            ));
        }
        let m = ident(&format!("{relation}_{{{}}}", vars.join(",")), span);
        let nest = |op: BigOpKind, inner: ExprAst| {
            vars.iter().zip(&sets).rev().fold(inner, |acc, (v, k)| ExprAst::BigOp {
                op,
                var: v.clone(),
                tuple: Vec::new(),
                summed: Vec::new(),
                set: Box::new(ident(k, span)),
                body: Box::new(acc),
                span,
            })
        };
        let and = |m: ExprAst| match body {
            Some(b) => binary(BinOp::And, m, b.clone(), span),
            None => m,
        };
        Ok(match op {
            BigOpKind::Forall => nest(op, match body {
                Some(b) => binary(BinOp::Or, not(m, span), b.clone(), span),
                None => m,
            }),
            BigOpKind::ExistsOne => binary(BinOp::Eq, nest(BigOpKind::Sum, indicator(and(m), span)), number(1.0, span), span),
            BigOpKind::Sum => nest(op, indicator(and(m), span)),
            _ => nest(op, and(m)),
        })
    }
}

/// The factors of `A × B × C`, in order; a single set is one factor.
fn cross_factors(e: &ExprAst, out: &mut Vec<ExprAst>) {
    match e {
        ExprAst::Binary { op: BinOp::Cross, left, right, .. } => {
            cross_factors(left, out);
            cross_factors(right, out);
        }
        _ => out.push(e.clone()),
    }
}
