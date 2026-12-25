//! Functions and their derivatives (Language.md 8.11): what `df/dx`, `f'(x)`, `∂²g/∂x∂y` and `ẋ(0)` mean depends on
//! what is declared, so the parser leaves them as it reads them (a quotient, a call of `f'`, a call of `partial`) and
//! [`resolve`], after it, puts in their place `TtDerivative(f, x, …)`, the derivative at the function's own variables,
//! and `TtFunctionValue(TtDerivative(f, x), a)`, the derivative at a point. The same for the derivatives with respect to
//! an array: `gradient(f, x)` and `∇f` are `TtGradient(f, x)`, `jvp(f, x, v)` is `TtJvp(f, x, v)`.

use crate::ast::*;
use crate::diag::{Diagnostic, Span, Text, codes, text};
use crate::lower::print_expr;
use crate::parser::{call_of, split_time_derivative};
use std::collections::HashMap;

/// A declared function.
#[derive(Debug, Clone)]
struct Function {
    variables: Vec<String>,
    /// The highest order of derivation in its rule, the functions it uses included.
    order: usize,
    /// `implemented by` a content: there is no rule.
    opaque: bool,
}

use math_ir::MAX_DERIVATIVE_ORDER as MAX_ORDER;

/// The derivatives with respect to an array: the name, the operation, its order, whether an array follows the variable.
pub(crate) const OF_ARRAYS: [(&str, &str, usize, bool); 5] = [
    ("gradient", "TtGradient", 1, false),
    ("jacobian", "TtJacobian", 1, false),
    ("hessian", "TtHessian", 2, false),
    ("jvp", "TtJvp", 1, true),
    ("vjp", "TtVjp", 1, true),
];

struct Pass<'a> {
    file: &'a str,
    functions: HashMap<String, Function>,
    /// The line of each declared name.
    lines: HashMap<String, u32>,
    /// The names declared with axes.
    arrays: std::collections::HashSet<String>,
    /// The highest order of derivation met in the rule being read.
    order: usize,
    /// The variables of the function being defined and of the integrals around the expression being read (8.12).
    bound: Vec<String>,
    diags: Vec<Diagnostic>,
}

pub fn resolve(ast: &mut FileAst, file: &str) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for item in &mut ast.items {
        let TopItem::Definition(def) = item else { continue };
        let mut pass = Pass {
            file,
            functions: HashMap::new(),
            lines: HashMap::new(),
            arrays: Default::default(),
            order: 0,
            bound: Vec::new(),
            diags: Vec::new(),
        };
        for b in &mut def.body {
            match b {
                DefBodyItem::Section { stmts, .. } => stmts.iter_mut().for_each(|s| pass.stmt(s)),
                DefBodyItem::Stmt(s) => pass.stmt(s),
            }
        }
        diags.append(&mut pass.diags);
    }
    diags
}

impl Pass<'_> {
    fn error(&mut self, span: Span, msg: Text) {
        self.diags.push(Diagnostic::new(codes::FUNCTION, self.file, span, msg));
    }

    fn declare(&mut self, name: &str, span: Span) {
        self.lines.insert(name.to_string(), span.line);
        // a name declared again as a value is no more the function
        self.functions.remove(name);
    }

    fn quantifier(&mut self, q: &mut Option<QuantifierAst>) {
        for q in q.iter_mut() {
            self.expr(&mut q.set);
            q.also.iter_mut().for_each(|q| self.expr(&mut q.set));
        }
    }

    fn stmt(&mut self, stmt: &mut StmtAst) {
        match stmt {
            StmtAst::Let { decls, quantifier, .. } => {
                self.quantifier(quantifier);
                for d in decls {
                    match d {
                        DeclAst::Domain {
                            names, domain, span, ..
                        } => {
                            names.iter().for_each(|n| self.declare(n, *span));
                            if !domain.shape.is_empty() {
                                self.arrays.extend(names.iter().cloned());
                            }
                        }
                        DeclAst::Value { name, expr, span } => {
                            self.expr(expr);
                            self.declare(name, *span);
                        }
                        DeclAst::Tuples { names, span, .. } => names.iter().for_each(|n| self.declare(n, *span)),
                    }
                }
            }
            StmtAst::LetBe { names, span, .. } => names.iter().for_each(|n| self.declare(n, *span)),
            StmtAst::Define { lhs, expr, span, .. } => {
                self.order = 0;
                self.named_derivative(lhs, expr);
                if let DefineLhs::Function { args, .. } = &*lhs {
                    self.bound.clone_from(args);
                }
                self.expr(expr);
                self.bound.clear();
                match lhs {
                    DefineLhs::Single(n) => self.declare(n, *span),
                    DefineLhs::Function { name, args } => {
                        self.declare(name, *span);
                        let f = Function {
                            variables: args.clone(),
                            order: self.order,
                            opaque: false,
                        };
                        self.functions.insert(name.clone(), f);
                    }
                    DefineLhs::Multi(names) => names.iter().for_each(|n| self.declare(n, *span)),
                    DefineLhs::Tucker { core, factors } => {
                        self.declare(core, *span);
                        factors.iter().for_each(|n| self.declare(n, *span));
                    }
                }
            }
            StmtAst::Objective { unknowns, expr, .. } => {
                for u in unknowns {
                    u.bounds.iter_mut().for_each(|b| self.expr(b));
                    u.names.iter().for_each(|n| self.declare(n, u.span));
                }
                self.expr(expr);
            }
            StmtAst::Constraints { items, .. } => {
                for c in items {
                    self.quantifier(&mut c.quantifier);
                    self.expr(&mut c.relation);
                }
            }
            StmtAst::Forall { body, .. } => body.iter_mut().for_each(|s| self.stmt(s)),
            StmtAst::Equation { relations, .. } => relations.iter_mut().for_each(|r| self.expr(r)),
            StmtAst::Event { relation, .. } => self.expr(relation),
            StmtAst::PatchConditions { conditions, .. } => {
                for c in conditions {
                    c.relation.iter_mut().for_each(|r| self.expr(r));
                }
            }
            StmtAst::Opaque { name, span, .. } => {
                self.declare(name, *span);
                let f = Function {
                    variables: Vec::new(),
                    order: 0,
                    opaque: true,
                };
                self.functions.insert(name.clone(), f);
            }
            // taken away by the expansion of the components (Language.md 11.10)
            StmtAst::Uses { .. } | StmtAst::Bind { .. } | StmtAst::Stored { .. } => {}
        }
    }

    /// `h ≔ f'`: the function `h` with the variables of `f`.
    fn named_derivative(&mut self, lhs: &mut DefineLhs, expr: &mut ExprAst) {
        let DefineLhs::Single(h) = lhs else { return };
        let Some((f, order, span)) = primed(expr) else { return };
        let Some(function) = self.functions.get(&f).filter(|f| !f.opaque).cloned() else {
            return;
        };
        if let Some(d) = self.of_one_variable(&f, order, span) {
            *lhs = DefineLhs::Function {
                name: h.clone(),
                args: function.variables,
            };
            *expr = d;
        }
    }

    fn expr(&mut self, e: &mut ExprAst) {
        // `A'(B)ᵀ`, with `A` a value, is `Aᵀ Bᵀ`, as `x (W)ᵀ` is `x Wᵀ` (section 5)
        if let ExprAst::Postfix { op, expr, span } = e
            && let Some((a, arg)) = self.transposed_before(expr)
        {
            let right = ExprAst::Postfix {
                op: *op,
                expr: Box::new(arg),
                span: *span,
            };
            *e = product(a, right, *span);
        }
        if let Some((f, _, span)) = primed(e)
            && let Some(function) = self.functions.get(&f)
        {
            let msg = text!(
                "`${function}'` needs its point: `${function}'(${variables})`; the transpose of its value is written with `ᵀ`",
                function = f,
                variables = function.variables.join(", ")
            );
            self.error(span, msg);
            return;
        }
        if let ExprAst::Ident { name, span } = e
            && name == "∞"
        {
            let msg = text!("`∞` is only a limit of an integral, `∫_0^∞ … dx`");
            self.diags.push(Diagnostic::new(codes::INTEGRAL, self.file, *span, msg));
            // read on as a number, for no second error on it
            *e = zero(*span);
            return;
        }
        if let ExprAst::Call { callee, data_args, .. } = e
            && callee == "integral"
            && let [body, variable, limits @ ..] = data_args.as_mut_slice()
        {
            limits.iter_mut().for_each(|l| self.expr(&mut l.value));
            return self.integral(&mut body.value, &variable.value);
        }
        children(e).into_iter().for_each(|c| self.expr(c));
        let new = match e {
            ExprAst::Binary {
                op: BinOp::Div,
                left,
                right,
                ..
            } => self.quotient(left, right),
            ExprAst::Call {
                callee,
                subscript,
                data_args,
                role_args,
                span,
            } if role_args.is_empty() => {
                let name = match subscript {
                    Some(s) => format!("{callee}_{s}"),
                    None => callee.clone(),
                };
                let args: Vec<ExprAst> = data_args.iter().map(|a| a.value.clone()).collect();
                self.call(&name, args, *span)
            }
            ExprAst::Unary {
                op: UnOp::Nabla,
                expr,
                span,
            } => self.nabla(expr, *span),
            // `∂f/∂x(1, 2)`: at a point, one value for each variable
            ExprAst::Binary {
                op: BinOp::Mul,
                left,
                right,
                span,
            } => match (&**left, &**right) {
                (ExprAst::Call { callee, data_args, .. }, ExprAst::Tuple { items, .. })
                    if callee == "TtDerivative"
                        && matches!(&data_args[0].value, ExprAst::Ident { name, .. }
                            if self.functions.get(name).is_some_and(|f| f.variables.len() == items.len())) =>
                {
                    Some(call_of(
                        "TtFunctionValue",
                        [vec![(**left).clone()], items.clone()].concat(),
                        *span,
                    ))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(new) = new {
            *e = new;
        }
    }

    /// The integrand `body` over `variable` (Language.md 8.12): the variable is bound once, and it is the one of the
    /// integrand.
    fn integral(&mut self, body: &mut ExprAst, variable: &ExprAst) {
        let ExprAst::Ident { name, span } = variable else {
            return;
        };
        let error = |s: &mut Self, msg| s.diags.push(Diagnostic::new(codes::INTEGRAL, s.file, *span, msg));
        if self.bound.contains(name) {
            let msg = text!(
                "`d${variable}`: `${variable}` is already the variable of an integral around this one or of the function being defined; give one of them another name",
                variable = name
            );
            error(self, msg);
        }
        self.bound.push(name.clone());
        self.expr(body);
        self.bound.pop();
        let mut read = Vec::new();
        let mut open = None;
        self.variables_read(body, &mut read, &mut open);
        if !read.contains(name)
            && let Some((function, own)) = open
        {
            let msg = text!(
                "`d${variable}` is not the differential of `${function}(${own})`: write `d${own}`, or `${function}(${variable})`",
                variable = name,
                function,
                own
            );
            error(self, msg);
        }
    }

    /// The names that `e` reads, and the first function at its own variable that nothing around it binds.
    fn variables_read(&self, e: &mut ExprAst, read: &mut Vec<String>, open: &mut Option<(String, String)>) {
        match e {
            ExprAst::Ident { name, .. } => read.push(name.clone()),
            ExprAst::Call {
                callee,
                subscript,
                data_args,
                ..
            } => {
                let name = match (callee.as_str(), subscript, data_args.first().map(|a| &a.value)) {
                    (ty, _, Some(ExprAst::Ident { name, .. }))
                        if ty == "TtDerivative" || OF_ARRAYS.iter().any(|(_, t, ..)| *t == ty) =>
                    {
                        name.clone()
                    }
                    (_, Some(s), _) => format!("{callee}_{s}"),
                    _ => callee.clone(),
                };
                if let Some(f) = self.functions.get(&name)
                    && let [own] = f.variables.as_slice()
                    && !self.bound.contains(own)
                    && data_args
                        .iter()
                        .any(|a| matches!(&a.value, ExprAst::Ident { name, .. } if name == own))
                {
                    open.get_or_insert((name, own.clone()));
                }
            }
            _ => {}
        }
        children(e).into_iter().for_each(|c| self.variables_read(c, read, open));
    }

    /// `A'(B)` with `A` not a function: `Aᵀ` and `B`.
    fn transposed_before(&self, e: &ExprAst) -> Option<(ExprAst, ExprAst)> {
        let ExprAst::Call {
            callee,
            data_args,
            role_args,
            span,
            ..
        } = e
        else {
            return None;
        };
        let name = callee.trim_end_matches('\'');
        let [only] = data_args.as_slice() else { return None };
        if name == callee || !role_args.is_empty() || self.functions.contains_key(name) {
            return None;
        }
        let a = (name.len()..callee.len()).fold(
            ExprAst::Ident {
                name: name.to_string(),
                span: *span,
            },
            |a, _| ExprAst::Postfix {
                op: PostfixOp::Transpose,
                expr: Box::new(a),
                span: *span,
            },
        );
        Some((a, only.value.clone()))
    }

    fn call(&mut self, name: &str, args: Vec<ExprAst>, span: Span) -> Option<ExprAst> {
        if let Some(f) = self.functions.get(name).cloned() {
            if f.opaque {
                return None;
            }
            self.order = self.order.max(f.order);
            self.takes(name, &f, args.len(), span);
            return None;
        }
        // `f'(x)`, `ẋ(0)`
        let primes = name.len() - name.trim_end_matches('\'').len();
        let derived = match split_time_derivative(name) {
            Some((order, base)) if self.functions.contains_key(&base) => Some((base, order)),
            _ if primes > 0 => Some((name[..name.len() - primes].to_string(), primes)),
            _ => None,
        };
        if let Some((f, order)) = derived {
            let Some(function) = self.functions.get(&f).cloned() else {
                let e = call_of(name, args, span);
                return self.transposed_before(&e).map(|(a, b)| product(a, b, span));
            };
            let d = self.of_one_variable(&f, order, span)?;
            if !self.takes(&f, &function, args.len(), span) {
                return None;
            }
            let own = matches!(args.as_slice(), [ExprAst::Ident { name, .. }] if *name == function.variables[0]);
            return Some(if own {
                d
            } else {
                call_of("TtFunctionValue", [vec![d], args].concat(), span)
            });
        }
        match name {
            // `ẋ` of a function is its derivative; of an unknown of an equation it stays the time derivative
            "TtTimeDerivative" => match args.as_slice() {
                [ExprAst::Ident { name, .. }] if self.functions.contains_key(name) => {
                    self.of_one_variable(&name.clone(), 1, span)
                }
                // `ẍ`: the derivative of the derivative just read
                [ExprAst::Call { callee, data_args, .. }] if callee == "TtDerivative" => {
                    let f = print_expr(&data_args[0].value);
                    self.of_one_variable(&f, data_args.len(), span)
                }
                _ => None,
            },
            "partial" => self.partial(args, span),
            _ => {
                let of = OF_ARRAYS.iter().find(|(n, ..)| *n == name)?;
                self.of_array(*of, args, span)
            }
        }
    }

    /// `gradient(f, x)`, `jvp(f, x, v)`, …
    fn of_array(
        &mut self,
        (name, ty, order, array): (&str, &str, usize, bool),
        args: Vec<ExprAst>,
        span: Span,
    ) -> Option<ExprAst> {
        let form = if array {
            format!("{name}(f, x, v)")
        } else {
            format!("{name}(f, x)")
        };
        let names = match &args[..] {
            [
                ExprAst::Ident { name: f, .. },
                ExprAst::Ident { name: x, .. },
                rest @ ..,
            ] if rest.len() == usize::from(array) => Some((f.clone(), x.clone())),
            _ => None,
        };
        let Some((f, x)) = names else {
            let msg = text!(
                "`${operation}` is written `${form}`, with the names of a function and of its variable",
                operation = name,
                form
            );
            self.error(span, msg);
            return None;
        };
        let Some(function) = self.functions.get(&f).cloned() else {
            let msg = text!(
                "`${operation}`: `${function}` is not a declared function",
                operation = name,
                function = f
            );
            self.error(span, msg);
            return None;
        };
        self.derivative(&f, vec![x; order], span)?;
        self.order = self.order.max(function.order + order);
        Some(call_of(ty, args, span))
    }

    /// `∇f`, `∇f(x)` and `∇f(p)` of a function of one variable; of anything else the operator of an equation.
    fn nabla(&mut self, of: &ExprAst, span: Span) -> Option<ExprAst> {
        let (name, at) = match of {
            ExprAst::Ident { name, .. } => (name.clone(), None),
            ExprAst::Call {
                callee,
                subscript: None,
                data_args,
                role_args,
                ..
            } if role_args.is_empty() => (callee.clone(), Some(data_args)),
            _ => return None,
        };
        let function = self.functions.get(&name)?.clone();
        let [own] = function.variables.as_slice() else {
            if function.variables.iter().any(|v| self.arrays.contains(v)) {
                let msg = text!(
                    "`∇${function}` is for a function of one variable: write `gradient(${function}, ${variable})`",
                    function = name,
                    variable = function.variables.first().map_or("x", String::as_str)
                );
                self.error(span, msg);
                return None;
            }
            // of several numbers: the vector of its partial derivatives
            let point: Option<Vec<ExprAst>> = at.map(|args| args.iter().map(|a| a.value.clone()).collect());
            if let Some(point) = &point
                && !self.takes(&name, &function, point.len(), span)
            {
                return None;
            }
            let mut items = Vec::new();
            for v in &function.variables {
                let d = self.derivative(&name, vec![v.clone()], span)?;
                items.push(match &point {
                    Some(point) => call_of("TtFunctionValue", [vec![d], point.clone()].concat(), span),
                    None => d,
                });
            }
            return Some(ExprAst::Tuple { items, span });
        };
        let ident = |name: &String| ExprAst::Ident {
            name: name.clone(),
            span,
        };
        let gradient = self.of_array(OF_ARRAYS[0], vec![ident(&name), ident(own)], span)?;
        Some(match at {
            Some(args) if !matches!(&args[..], [a] if matches!(&a.value, ExprAst::Ident { name, .. } if name == own)) =>
            {
                let args = args.iter().map(|a| a.value.clone()).collect();
                call_of("TtFunctionValue", [vec![gradient], args].concat(), span)
            }
            _ => gradient,
        })
    }

    /// Whether `f` is given as many arguments as it has variables.
    fn takes(&mut self, name: &str, f: &Function, given: usize, span: Span) -> bool {
        if f.variables.len() != given {
            let msg = text!(
                "`${function}(${variables})` takes ${count} argument(s), not ${given}",
                function = name,
                variables = f.variables.join(", "),
                count = f.variables.len(),
                given
            );
            self.error(span, msg);
            return false;
        }
        true
    }

    /// `∂…/∂…`: the function, or what is derived, and the variables.
    fn partial(&mut self, mut args: Vec<ExprAst>, span: Span) -> Option<ExprAst> {
        let variables: Vec<String> = args
            .iter()
            .skip(1)
            .filter_map(|a| match a {
                ExprAst::Ident { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect();
        if args.is_empty() || variables.len() + 1 != args.len() || variables.is_empty() {
            return None;
        }
        let what = args.swap_remove(0);
        // `∂f/∂x` and `∂f(x, y)/∂x`
        let f = match &what {
            ExprAst::Ident { name, .. } => name.clone(),
            ExprAst::Call { callee, data_args, .. }
                if self.functions.get(callee).is_some_and(|f| {
                    f.variables.len() == data_args.len()
                        && f.variables
                            .iter()
                            .zip(data_args)
                            .all(|(v, a)| matches!(&a.value, ExprAst::Ident { name, .. } if name == v))
                }) =>
            {
                callee.clone()
            }
            _ => String::new(),
        };
        if self.functions.contains_key(&f) {
            return self.derivative(&f, variables, span);
        }
        // the time derivative of an unknown of an equation
        if variables == ["t"] {
            return Some(call_of("TtTimeDerivative", vec![what], span));
        }
        let msg = text!(
            "`${expression}` is not a declared function of `${variable}`: only a function has a derivative, and an unknown of an equation its `∂…/∂t`",
            expression = print_expr(&what),
            variable = variables[0]
        );
        self.error(span, msg);
        None
    }

    /// The derivative of order `order` of a function of one variable.
    fn of_one_variable(&mut self, f: &str, order: usize, span: Span) -> Option<ExprAst> {
        let function = self.functions.get(f)?.clone();
        if !function.opaque && function.variables.len() != 1 {
            let msg = text!(
                "`${function}(${variables})` has not one variable: its derivatives are partial, `∂${function}/∂${variable}`",
                function = f,
                variables = function.variables.join(", "),
                variable = function.variables.first().map_or("x", String::as_str)
            );
            self.error(span, msg);
            return None;
        }
        if !self.order_within(f, &function, order, span) {
            return None;
        }
        let variables = function.variables.first().map(|v| vec![v.clone(); order]);
        self.derivative(f, variables.unwrap_or_default(), span)
    }

    /// Whether `order` more derivations of `f` stay within the highest order.
    fn order_within(&mut self, name: &str, f: &Function, order: usize, span: Span) -> bool {
        let total = f.order.saturating_add(order);
        if total > MAX_ORDER {
            let msg = text!(
                "a derivative of order ${order} of `${function}`: the order is at most ${limit}, the derivatives in its rule included",
                order = total,
                function = name,
                limit = MAX_ORDER
            );
            self.error(span, msg);
            return false;
        }
        true
    }

    /// `TtDerivative(f, x, …)`.
    fn derivative(&mut self, f: &str, variables: Vec<String>, span: Span) -> Option<ExprAst> {
        let function = self.functions.get(f)?.clone();
        if function.opaque {
            let msg = text!(
                "`${function}` is implemented by a content: it has no rule to derive",
                function = f
            );
            self.error(span, msg);
            return None;
        }
        if let Some(v) = variables.iter().find(|v| !function.variables.contains(v)) {
            let msg = text!(
                "`${variable}` is not a variable of `${function}(${variables})`",
                variable = v,
                function = f,
                variables = function.variables.join(", ")
            );
            self.error(span, msg);
            return None;
        }
        if !self.order_within(f, &function, variables.len(), span) {
            return None;
        }
        self.order = self.order.max(function.order + variables.len());
        let ident = |name: &String| ExprAst::Ident {
            name: name.clone(),
            span,
        };
        let mut args = vec![ident(&f.to_string())];
        args.extend(variables.iter().map(ident));
        Some(call_of("TtDerivative", args, span))
    }

    /// `df/dx` and `d²f/dx²`, which the parser reads as a quotient, with what multiplies them: `3 df/dx` is
    /// `(3 df)/dx`.
    fn quotient(&mut self, left: &ExprAst, right: &ExprAst) -> Option<ExprAst> {
        let (x, below) = match right {
            ExprAst::Ident { name, .. } => (name.strip_prefix('d')?, 1),
            // `df/dx(2)`: at a point
            ExprAst::Call {
                callee,
                subscript: None,
                data_args,
                role_args,
                span,
            } if role_args.is_empty() && !self.functions.contains_key(callee) => {
                let below = ExprAst::Ident {
                    name: callee.clone(),
                    span: *span,
                };
                let d = self.quotient(left, &below)?;
                let point: Vec<ExprAst> = data_args.iter().map(|a| a.value.clone()).collect();
                return Some(match &d {
                    ExprAst::Call { callee, .. } if callee == "TtDerivative" => {
                        call_of("TtFunctionValue", [vec![d], point].concat(), *span)
                    }
                    _ => d,
                });
            }
            ExprAst::Binary {
                op: BinOp::Pow,
                left,
                right,
                ..
            } => match (left.as_ref(), right.as_ref()) {
                (ExprAst::Ident { name, .. }, ExprAst::Number { value, .. }) => {
                    (name.strip_prefix('d')?, *value as usize)
                }
                _ => return None,
            },
            _ => return None,
        };
        let (factor, f, above, span) = numerator(left)?;
        let whole = |name: &str| format!("d{name}");
        // an ordinary quotient of two declared names
        if x.is_empty() || f.is_empty() || self.lines.contains_key(&whole(x)) {
            return None;
        }
        if above == 1 && self.lines.contains_key(&whole(&f)) {
            return None;
        }
        let written = match above {
            1 if below == 1 => format!("d{f}/d{x}"),
            _ => format!("d{0}{f}/d{x}{1}", superscript(above), superscript(below)),
        };
        if !self.functions.contains_key(&f) {
            // `dc/dx` of a declared value; of a name not declared, `dc` is an undeclared symbol like another
            let line = *self.lines.get(&f)?;
            let msg = text!(
                "`${written}`: `${name}` is the value declared at line ${line}, not a function: it has no derivative",
                written,
                name = f,
                line
            );
            self.error(span, msg);
            return Some(zero(span));
        }
        if let Some(line) = self.lines.get("d").copied() {
            let msg = text!(
                "`${written}`: `d` is also the symbol declared at line ${line}; write `∂${function}/∂${variable}` or `${function}'(${variable})`",
                written,
                line,
                function = f,
                variable = x
            );
            self.error(span, msg);
            return Some(zero(span));
        }
        if above != below {
            let msg = text!(
                "a derivative of order ${above} above the line and ${below} below it: write `∂f/∂x`, `∂²f/∂x²` or `∂²f/∂x∂y`",
                above,
                below
            );
            self.error(span, msg);
            return Some(zero(span));
        }
        let one = self.functions[&f].opaque || self.functions[&f].variables.len() == 1;
        let d = if one {
            let function = self.functions[&f].clone();
            match self.order_within(&f, &function, above, span) {
                true => self.derivative(&f, vec![x.to_string(); above], span),
                false => None,
            }
        } else {
            self.of_one_variable(&f, above, span)
        };
        Some(match d {
            Some(d) => factor(d),
            None => zero(span),
        })
    }
}

/// What puts a derivative back among the factors it was read with.
type Factor = Box<dyn FnOnce(ExprAst) -> ExprAst>;

/// The numerator of a derivative: the factors before it, the function, the order, its place.
fn numerator(e: &ExprAst) -> Option<(Factor, String, usize, Span)> {
    let d_power = |e: &ExprAst| match e {
        ExprAst::Binary {
            op: BinOp::Pow,
            left,
            right,
            ..
        } => match (left.as_ref(), right.as_ref()) {
            (ExprAst::Ident { name, span }, ExprAst::Number { value, .. }) if name == "d" => {
                Some((*value as usize, *span))
            }
            _ => None,
        },
        _ => None,
    };
    match e {
        ExprAst::Ident { name, span } => Some((Box::new(|d| d), name.strip_prefix('d')?.to_string(), 1, *span)),
        ExprAst::Unary {
            op: UnOp::Neg,
            expr,
            span,
        } => {
            let (factor, f, order, at) = numerator(expr)?;
            let span = *span;
            let negated = move |d| ExprAst::Unary {
                op: UnOp::Neg,
                expr: Box::new(factor(d)),
                span,
            };
            Some((Box::new(negated), f, order, at))
        }
        ExprAst::Binary {
            op: op @ (BinOp::Mul | BinOp::Dot),
            left,
            right,
            span,
        } => {
            let (op, span) = (*op, *span);
            let before = |left: ExprAst| -> Factor {
                Box::new(move |d| ExprAst::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(d),
                    span,
                })
            };
            let ExprAst::Ident { name, span: at } = right.as_ref() else {
                return None;
            };
            // `d² f`, alone or after other factors
            if let Some((k, at)) = d_power(left) {
                return Some((Box::new(|d| d), name.clone(), k, at));
            }
            if let ExprAst::Binary {
                op: BinOp::Mul | BinOp::Dot,
                left: rest,
                right: d,
                ..
            } = left.as_ref()
                && let Some((k, at)) = d_power(d)
            {
                return Some((before(rest.as_ref().clone()), name.clone(), k, at));
            }
            Some((
                before(left.as_ref().clone()),
                name.strip_prefix('d')?.to_string(),
                1,
                *at,
            ))
        }
        _ => None,
    }
}

/// `f'`, `f''` without its point: the name, how many apostrophes, the place.
fn primed(e: &ExprAst) -> Option<(String, usize, Span)> {
    let mut order = 0;
    let mut e = e;
    while let ExprAst::Postfix {
        op: PostfixOp::Transpose,
        expr,
        ..
    } = e
    {
        order += 1;
        e = expr;
    }
    match e {
        ExprAst::Ident { name, span } if order > 0 => Some((name.clone(), order, *span)),
        _ => None,
    }
}

fn product(left: ExprAst, right: ExprAst, span: Span) -> ExprAst {
    ExprAst::Binary {
        op: BinOp::Mul,
        left: Box::new(left),
        right: Box::new(right),
        span,
    }
}

/// In the place of a derivative already refused, so that its names are not reported again.
fn zero(span: Span) -> ExprAst {
    ExprAst::Number {
        value: 0.0,
        unit: None,
        span,
    }
}

pub(crate) fn superscript(n: usize) -> String {
    match n {
        1 => String::new(),
        n => n
            .to_string()
            .chars()
            .map(|c| "⁰¹²³⁴⁵⁶⁷⁸⁹".chars().nth(c as usize - '0' as usize).unwrap_or(c))
            .collect(),
    }
}

/// The expressions directly inside one.
pub(crate) fn children(e: &mut ExprAst) -> Vec<&mut ExprAst> {
    match e {
        ExprAst::Number { .. } | ExprAst::Ident { .. } | ExprAst::StringLit { .. } => Vec::new(),
        ExprAst::Tuple { items, .. } | ExprAst::SetLit { items, .. } | ExprAst::OrderedLit { items, .. } => {
            items.iter_mut().collect()
        }
        ExprAst::MatrixLit { rows, .. } => rows.iter_mut().flatten().collect(),
        ExprAst::Interval { low, high, .. } => vec![low.as_mut(), high.as_mut()],
        ExprAst::Call {
            data_args, role_args, ..
        } => data_args.iter_mut().chain(role_args).map(|a| &mut a.value).collect(),
        ExprAst::Index { target, indices, .. } => std::iter::once(target.as_mut())
            .chain(
                indices
                    .iter_mut()
                    .flat_map(|i| std::iter::once(&mut i.start).chain(i.end.as_mut())),
            )
            .collect(),
        ExprAst::Norm { expr, .. }
        | ExprAst::Abs { expr, .. }
        | ExprAst::Sqrt { expr, .. }
        | ExprAst::Unary { expr, .. }
        | ExprAst::Postfix { expr, .. } => vec![expr.as_mut()],
        ExprAst::BigOp { set, body, .. } => vec![set.as_mut(), body.as_mut()],
        ExprAst::Binary { left, right, .. } => vec![left.as_mut(), right.as_mut()],
        ExprAst::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => vec![cond.as_mut(), then_branch.as_mut(), else_branch.as_mut()],
    }
}
