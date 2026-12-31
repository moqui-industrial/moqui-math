//! Recursive-descent + Pratt parser for `.math` with error recovery.

use crate::ast::*;
use crate::diag::{Diagnostic, Span, codes, text};
use crate::lexer::{Token, TokenKind};

pub fn parse(tokens: &[Token], file: &str) -> (FileAst, Vec<Diagnostic>) {
    let mut p = Parser {
        tokens,
        pos: 0,
        file,
        diags: Vec::new(),
        integrands: 0,
        measure: None,
        forms: 0,
        bars: 0,
        norms: 0,
        excluded: None,
        pending: Vec::new(),
    };
    let ast = p.parse_file();
    (ast, p.diags)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    file: &'a str,
    diags: Vec<Diagnostic>,
    /// Integrands being parsed: a word `dX` then ends the juxtaposition (`∫_0^T y dt`).
    integrands: usize,
    /// The condition of `Σ_{j=1, j≠i}^n`, `Π_{j≠i}` being parsed (Language.md 2.5).
    excluded: Option<ExprAst>,
    /// Where the measure of the integral over a region being parsed is.
    measure: Option<usize>,
    /// The integrals over a region around this place, inside the innermost square brackets.
    forms: usize,
    /// The bars `|` and `‖` open around this place, inside the innermost brackets: one after a factor then closes.
    bars: usize,
    norms: usize,
    /// Statements a statement read before its own: the relations of `find … such that` (Language.md 8.5), placed
    /// right after it.
    pending: Vec<StmtAst>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_n(&self, n: usize) -> Option<&Token> {
        self.tokens.get(self.pos + n)
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn at(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.at(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, msg: &str) {
        if !self.eat(kind) {
            self.diags
                .push(Diagnostic::new(codes::SYNTAX_ERROR, self.file, self.peek().span, msg));
        }
    }

    /// A word `dX` at the end of an integrand: `d` and a name, followed by no other factor than the differentials of the
    /// integrals around this one. Of `v dx dt` both words are differentials in two integrals, `dt` alone in one.
    fn is_differential(&self, word: &str) -> bool {
        let is_word = |w: &str| w.starts_with('d') && w.chars().count() > 1;
        let words = 1 + (1..)
            .take_while(|n| matches!(self.peek_n(*n).map(|t| &t.kind), Some(TokenKind::Ident(w)) if is_word(w)))
            .count();
        is_word(word)
            && words <= self.integrands
            && !matches!(
                self.peek_n(words).map(|t| &t.kind),
                Some(
                    TokenKind::Ident(_)
                        | TokenKind::LParen
                        | TokenKind::Number(..)
                        | TokenKind::Sqrt
                        | TokenKind::Sum
                        | TokenKind::Prod
                        | TokenKind::Integral
                        | TokenKind::Nabla
                        | TokenKind::Partial
                )
            )
    }

    fn skip_newlines(&mut self) {
        while self.eat(&TokenKind::Newline) {}
    }

    fn expect_ident(&mut self, msg: &str) -> Option<String> {
        match &self.peek().kind {
            TokenKind::Ident(s) => {
                let s = s.clone();
                self.advance();
                Some(s)
            }
            // Allow some keywords that can appear as type/enum/identifier names
            TokenKind::In => {
                self.advance();
                Some("in".to_string())
            }
            TokenKind::On => {
                self.advance();
                Some("on".to_string())
            }
            // the letters of a covariance matrix or of a projection
            TokenKind::Sum | TokenKind::Prod if self.peek_n(1).is_none_or(|t| t.kind != TokenKind::Underscore) => {
                Some(if self.advance().kind == TokenKind::Sum { "Σ" } else { "Π" }.to_string())
            }
            TokenKind::Partial => {
                self.advance();
                if let TokenKind::Ident(s) = &self.peek().kind {
                    let s = s.clone();
                    self.advance();
                    Some(format!("∂{s}"))
                } else {
                    Some("∂".to_string())
                }
            }
            _ => {
                let sp = self.peek().span;
                self.diags
                    .push(Diagnostic::new(codes::SYNTAX_ERROR, self.file, sp, msg));
                None
            }
        }
    }

    /// The end of a statement: what is left on its line is an error, unless the line already has one (recovery).
    fn sync_to_newline(&mut self) {
        let at = self.peek();
        if !matches!(at.kind, TokenKind::Newline | TokenKind::Dedent | TokenKind::Eof)
            && !self.diags.iter().any(|d| d.line == at.span.line)
        {
            let span = at.span;
            self.diags.push(Diagnostic::new(
                codes::SYNTAX_ERROR,
                self.file,
                span,
                text!("the statement ends before this: the rest of the line has no place in it"),
            ));
        }
        while !matches!(
            self.peek().kind,
            TokenKind::Newline | TokenKind::Dedent | TokenKind::Eof
        ) {
            self.advance();
        }
        self.eat(&TokenKind::Newline);
    }

    fn parse_file(&mut self) -> FileAst {
        let mut items = Vec::new();
        self.skip_newlines();
        while !self.at(&TokenKind::Eof) {
            let before = self.pos;
            match &self.peek().kind {
                TokenKind::Definition => {
                    if let Some(d) = self.parse_definition() {
                        items.push(TopItem::Definition(d));
                    }
                }
                TokenKind::Model => {
                    if let Some(m) = self.parse_model() {
                        items.push(TopItem::Model(m));
                    }
                }
                TokenKind::Graph => {
                    if let Some(g) = self.parse_graph() {
                        items.push(TopItem::Graph(g));
                    }
                }
                TokenKind::Category => {
                    if let Some(c) = self.parse_category() {
                        items.push(TopItem::Category(c));
                    }
                }
                _ => {
                    let sp = self.peek().span;
                    self.diags.push(Diagnostic::new(
                        codes::SYNTAX_ERROR,
                        self.file,
                        sp,
                        "expected `definition`, `model`, `graph`, or `category`",
                    ));
                    self.sync_to_newline();
                }
            }
            self.skip_newlines();
            if self.pos == before {
                self.advance();
            }
        }
        FileAst { items }
    }

    fn parse_definition(&mut self) -> Option<DefinitionAst> {
        let sp = self.advance().span; // "definition"
        let name = self.expect_ident("expected definition name")?;
        let label = if let TokenKind::StringLit(s) = &self.peek().kind {
            let s = s.clone();
            self.advance();
            Some(s)
        } else {
            None
        };
        if !self.eat(&TokenKind::Colon) {
            self.diags.push(Diagnostic::new(
                codes::SYNTAX_ERROR,
                self.file,
                self.peek().span,
                "expected `:` before model type",
            ));
        }
        let model_type = self.expect_ident("expected modelTypeEnumId").unwrap_or_default();
        // the use may be left out, as a component does (Language.md 11.10): then the definition has none
        let usage_context = if self.eat(&TokenKind::Comma) {
            self.expect_ident("expected usageContextEnumId").unwrap_or_default()
        } else if matches!(self.peek().kind, TokenKind::Newline | TokenKind::Eof | TokenKind::Indent) {
            String::new()
        } else {
            self.diags.push(Diagnostic::new(
                codes::SYNTAX_ERROR,
                self.file,
                self.peek().span,
                "expected `,` before usageContext",
            ));
            self.expect_ident("expected usageContextEnumId").unwrap_or_default()
        };
        self.sync_to_newline();

        let mut body = Vec::new();
        if self.eat(&TokenKind::Indent) {
            while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                self.skip_newlines();
                if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                    break;
                }
                let before = self.pos;
                if self.looks_like_section_heading() {
                    if let Some(sec) = self.parse_section() {
                        body.push(sec);
                    }
                } else if let Some(st) = self.parse_stmt() {
                    body.push(DefBodyItem::Stmt(st));
                    body.extend(self.pending.drain(..).map(DefBodyItem::Stmt));
                }
                if self.pos == before {
                    self.advance();
                }
            }
            self.eat(&TokenKind::Dedent);
        }

        Some(DefinitionAst {
            name,
            label,
            model_type,
            usage_context,
            body,
            span: sp,
            composition: Vec::new(),
        })
    }

    fn looks_like_section_heading(&self) -> bool {
        let mut i = 0;
        while let Some(tok) = self.peek_n(i) {
            match &tok.kind {
                TokenKind::Ident(_) => i += 1,
                TokenKind::Period => {
                    return i > 0
                        && matches!(
                            self.peek_n(i + 1).map(|t| &t.kind),
                            Some(TokenKind::Newline | TokenKind::Eof)
                        );
                }
                _ => return false,
            }
        }
        false
    }

    fn parse_section(&mut self) -> Option<DefBodyItem> {
        let sp = self.peek().span;
        let mut words = Vec::new();
        while let TokenKind::Ident(w) = &self.peek().kind {
            words.push(w.clone());
            self.advance();
        }
        self.eat(&TokenKind::Period);
        self.sync_to_newline();
        let mut stmts = Vec::new();
        if self.eat(&TokenKind::Indent) {
            while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                self.skip_newlines();
                if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                    break;
                }
                let before = self.pos;
                if let Some(st) = self.parse_stmt() {
                    stmts.push(st);
                    stmts.extend(self.pending.drain(..));
                }
                if self.pos == before {
                    self.advance();
                }
            }
            self.eat(&TokenKind::Dedent);
        }
        Some(DefBodyItem::Section {
            heading: words.join(" "),
            stmts,
            span: sp,
        })
    }

    fn parse_model(&mut self) -> Option<ModelAst> {
        let sp = self.advance().span; // "model"
        let name = self.expect_ident("expected model name")?;
        if !self.eat(&TokenKind::DefAssign) {
            self.diags.push(Diagnostic::new(
                codes::SYNTAX_ERROR,
                self.file,
                self.peek().span,
                "expected `≔` or `:=` after model name",
            ));
        }
        let target = self
            .expect_ident("expected definition or parent model name")
            .unwrap_or_default();
        let solving_method = if self.eat(&TokenKind::Solved) {
            self.eat(&TokenKind::By);
            self.expect_ident("expected solving method")
        } else {
            None
        };
        let mut over = None;
        if solving_method.is_some() && matches!(&self.peek().kind, TokenKind::Ident(w) if w == "over") {
            self.advance();
            let sp = self.peek().span;
            over = self.expect_ident("expected the set of the examples after `over`").map(|set| (set, sp));
        }
        let mut settings = Vec::new();
        if solving_method.is_some() && matches!(&self.peek().kind, TokenKind::Ident(w) if w == "with") {
            self.advance();
            loop {
                let sp = self.peek().span;
                let Some(name) = self.expect_ident("expected an engine setting after `with`") else {
                    break;
                };
                if !self.eat(&TokenKind::Eq) {
                    self.diags.push(Diagnostic::new(
                        codes::SYNTAX_ERROR,
                        self.file,
                        self.peek().span,
                        "expected `=` after an engine setting",
                    ));
                    break;
                }
                let negative = self.eat(&TokenKind::Minus);
                match self.peek().kind.clone() {
                    TokenKind::Number(v, _) => {
                        self.advance();
                        settings.push((name, SettingValue::Number(if negative { -v } else { v }), sp));
                    }
                    TokenKind::Ident(choice) if !negative => {
                        self.advance();
                        settings.push((name, SettingValue::Name(choice), sp));
                    }
                    _ => {
                        self.diags.push(Diagnostic::new(
                            codes::SETTING,
                            self.file,
                            self.peek().span,
                            text!("the engine setting `${name}` takes a number or a name", name),
                        ));
                        break;
                    }
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }
        self.sync_to_newline();

        let mut instances = Vec::new();
        if self.eat(&TokenKind::Indent) {
            while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                self.skip_newlines();
                if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                    break;
                }
                let before = self.pos;
                if let Some(inst) = self.parse_instance() {
                    instances.push(inst);
                } else {
                    self.sync_to_newline();
                }
                if self.pos == before {
                    self.advance();
                }
            }
            self.eat(&TokenKind::Dedent);
        }

        Some(ModelAst {
            name,
            target,
            solving_method,
            over,
            settings,
            instances,
            span: sp,
        })
    }

    fn parse_instance(&mut self) -> Option<InstanceAst> {
        let sp = self.peek().span;
        if self.eat(&TokenKind::Where) {
            if self.eat(&TokenKind::In) {
                let dir = match &self.peek().kind {
                    TokenKind::StringLit(s) => {
                        let s = s.clone();
                        self.advance();
                        s
                    }
                    _ => {
                        self.diags.push(Diagnostic::new(
                            codes::SYNTAX_ERROR,
                            self.file,
                            self.peek().span,
                            "expected directory string after `where in`",
                        ));
                        String::new()
                    }
                };
                let verified_by = if self.eat(&TokenKind::Verified) {
                    self.eat(&TokenKind::By);
                    if let TokenKind::StringLit(s) = &self.peek().kind {
                        let s = s.clone();
                        self.advance();
                        Some(s)
                    } else {
                        None
                    }
                } else {
                    None
                };
                self.eat(&TokenKind::Colon);
                self.sync_to_newline();
                let mut loads = Vec::new();
                if self.eat(&TokenKind::Indent) {
                    while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                        self.skip_newlines();
                        if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                            break;
                        }
                        loads.push(self.parse_load_line());
                    }
                    self.eat(&TokenKind::Dedent);
                }
                return Some(InstanceAst::WhereIn {
                    dir,
                    verified_by,
                    loads,
                    span: sp,
                });
            }
            let mut bindings = self.parse_binding_list();
            while self.eat(&TokenKind::Indent) {
                while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                    self.skip_newlines();
                    if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                        break;
                    }
                    bindings.extend(self.parse_binding_list());
                    self.sync_to_newline();
                }
                self.eat(&TokenKind::Dedent);
            }
            return Some(InstanceAst::Where { bindings, span: sp });
        }
        if self.eat(&TokenKind::Starting) {
            self.eat(&TokenKind::From);
            let bindings = self.parse_binding_list();
            self.sync_to_newline();
            return Some(InstanceAst::StartingFrom { bindings, span: sp });
        }
        self.diags.push(Diagnostic::new(
            codes::SYNTAX_ERROR,
            self.file,
            sp,
            "expected `where` or `starting from` inside `model`",
        ));
        None
    }

    fn parse_binding_list(&mut self) -> Vec<BindingAst> {
        let mut out = Vec::new();
        let mut indents = 0usize;
        loop {
            while matches!(self.peek().kind, TokenKind::Newline | TokenKind::Indent) {
                if self.advance().kind == TokenKind::Indent {
                    indents += 1;
                }
            }
            if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                break;
            }
            let sp = self.peek().span;
            let targets = if self.eat(&TokenKind::LParen) {
                let mut ts = Vec::new();
                while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                    if let Some(t) = self.expect_ident("expected target name") {
                        ts.push(t);
                    }
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.eat(&TokenKind::RParen);
                ts
            } else if let Some(t) = self.expect_ident("expected binding target") {
                vec![t]
            } else {
                break;
            };
            if !self.eat(&TokenKind::Eq) {
                self.diags.push(Diagnostic::new(
                    codes::SYNTAX_ERROR,
                    self.file,
                    self.peek().span,
                    "expected `=` in binding",
                ));
                break;
            }
            let mut value = self.parse_expr_or_domain_value();
            // `Ω = [0, 0.1] × [0, 0.1] m`: the unit after a box belongs to every bound
            if let Some(unit) = self.try_parse_unit() {
                apply_unit(&mut value, &unit);
            }
            out.push(BindingAst {
                targets,
                value,
                span: sp,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
            self.skip_newlines();
        }
        self.sync_to_newline();
        while indents > 0 && self.eat(&TokenKind::Dedent) {
            indents -= 1;
        }
        out
    }

    fn parse_load_line(&mut self) -> LoadLineAst {
        let sp = self.peek().span;
        let mut loads = Vec::new();
        let mut load_indents = 0usize;
        loop {
            while matches!(self.peek().kind, TokenKind::Newline | TokenKind::Indent) {
                if self.advance().kind == TokenKind::Indent {
                    load_indents += 1;
                }
            }
            if matches!(self.peek().kind, TokenKind::Forall | TokenKind::Dedent | TokenKind::Eof) {
                break;
            }
            let Some(target) = self.expect_ident("expected tensor target") else {
                break;
            };
            self.eat(&TokenKind::LeftArrow);
            let file_pat = match &self.peek().kind {
                TokenKind::StringLit(s) => {
                    let s = s.clone();
                    self.advance();
                    s
                }
                _ => {
                    self.diags.push(Diagnostic::new(
                        codes::SYNTAX_ERROR,
                        self.file,
                        self.peek().span,
                        "expected file path string after `←`",
                    ));
                    String::new()
                }
            };
            // `["name"]`: a tensor of a `.safetensors` file
            let mut name = None;
            if self.eat(&TokenKind::LBracket) {
                match &self.peek().kind {
                    TokenKind::StringLit(s) => {
                        name = Some(s.clone());
                        self.advance();
                    }
                    _ => self.diags.push(Diagnostic::new(
                        codes::SYNTAX_ERROR,
                        self.file,
                        self.peek().span,
                        "expected the name of a tensor in quotes after `[`",
                    )),
                }
                self.eat(&TokenKind::RBracket);
            }
            loads.push((target, file_pat, name));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let quantifier = self.try_parse_quantifier();
        self.sync_to_newline();
        while load_indents > 0 && self.eat(&TokenKind::Dedent) {
            load_indents -= 1;
        }
        LoadLineAst {
            loads,
            quantifier,
            span: sp,
        }
    }

    fn parse_stmt(&mut self) -> Option<StmtAst> {
        let sp = self.peek().span;
        // Detect forbidden imperative statements (`for`, `while`) -> M013
        if let TokenKind::Ident(kw) = &self.peek().kind
            && matches!(kw.as_str(), "for" | "while")
        {
            let kw = kw.clone();
            self.diags.push(Diagnostic::new(
                codes::IMPERATIVE_FORBIDDEN,
                self.file,
                sp,
                format!("imperative `{kw}` statement is forbidden in declarative .math"),
            ));
            self.sync_to_newline();
            if self.eat(&TokenKind::Indent) {
                while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                    self.advance();
                }
                self.eat(&TokenKind::Dedent);
            }
            return None;
        }

        match &self.peek().kind {
            TokenKind::Let => self.parse_let(),
            TokenKind::Max | TokenKind::Min => self.parse_objective(),
            // `find x ∈ X such that …` (Language.md 8.5): `find` is a word of this statement only
            TokenKind::Ident(s) if s == "find" && self.find_starts() => self.parse_find(),
            TokenKind::SubjectTo => self.parse_constraints(),
            TokenKind::Ident(s) if s == "subject" => {
                self.advance();
                self.expect_ident("expected `to` after `subject`");
                self.parse_constraints_body(sp)
            }
            TokenKind::Forall => self.parse_forall(),
            // `uses D as o₁, o₂` (Language.md 11.10): `uses` and `as` are words of this statement only
            TokenKind::Ident(s)
                if s == "uses"
                    && matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::Ident(_)))
                    && (matches!(self.peek_n(2).map(|t| &t.kind), Some(TokenKind::As)) || self.uses_with_operations()) =>
            {
                self.parse_uses()
            }
            // `o: x = e, …` (Language.md 11.10); an opaque function is `f : D → C`, with no `=` after the name
            TokenKind::Ident(_)
                if matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::Colon))
                    && matches!(self.peek_n(2).map(|t| &t.kind), Some(TokenKind::Ident(_)))
                    && matches!(self.peek_n(3).map(|t| &t.kind), Some(TokenKind::Eq)) =>
            {
                self.parse_bind()
            }
            // `stop when a = b` (Language.md 8.5): `stop` and `when` are words of this statement only
            TokenKind::Ident(s)
                if s == "stop" && matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::Ident(w)) if w == "when") =>
            {
                self.advance();
                self.advance();
                let relation = self.parse_expr(0);
                self.sync_to_newline();
                Some(StmtAst::Event { relation, span: sp })
            }
            _ => self.parse_define_or_equation_or_opaque(),
        }
    }

    /// `uses D(A, B) as`: the tokens after `uses D` are `(`, names and commas, `)` and `as` (Language.md 11.13).
    fn uses_with_operations(&self) -> bool {
        if !matches!(self.peek_n(2).map(|t| &t.kind), Some(TokenKind::LParen)) {
            return false;
        }
        let mut k = 3;
        loop {
            match self.peek_n(k).map(|t| &t.kind) {
                Some(TokenKind::Ident(_)) | Some(TokenKind::Comma) => k += 1,
                Some(TokenKind::RParen) => return matches!(self.peek_n(k + 1).map(|t| &t.kind), Some(TokenKind::As)),
                _ => return false,
            }
        }
    }

    fn parse_uses(&mut self) -> Option<StmtAst> {
        let sp = self.advance().span; // "uses"
        let component = self.expect_ident("expected the definition after `uses`")?;
        // `uses D(A, B) as o`: the operations of the formals of `D`, in their order (Language.md 11.13)
        let mut operations = Vec::new();
        if self.eat(&TokenKind::LParen) {
            while let TokenKind::Ident(a) = &self.peek().kind {
                operations.push(a.clone());
                self.advance();
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            if !self.eat(&TokenKind::RParen) {
                self.diags.push(Diagnostic::new(
                    codes::FORMAL,
                    self.file,
                    self.peek().span,
                    text!("expected `)` after the operations of `uses ${component}(…)` (Language.md 11.13)", component),
                ));
            }
        }
        self.advance(); // "as"
        let mut occurrences = Vec::new();
        while let TokenKind::Ident(o) = &self.peek().kind {
            occurrences.push(o.clone());
            self.advance();
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        if occurrences.is_empty() {
            self.diags.push(Diagnostic::new(
                codes::COMPOSITION,
                self.file,
                sp,
                text!("`uses ${component} as` names no occurrence (Language.md 11.10)", component),
            ));
        }
        // `uses D as o_ℓ, ℓ ∈ L` (Language.md 11.10, 4b): the last name is the index
        let mut over = None;
        if matches!(self.peek().kind, TokenKind::Elem | TokenKind::In) && occurrences.len() > 1 {
            let index = occurrences.pop().expect("an index");
            self.advance();
            match self.peek().kind.clone() {
                TokenKind::Ident(set) => {
                    self.advance();
                    over = Some((index, set));
                }
                _ => self.diags.push(Diagnostic::new(
                    codes::COMPOSITION,
                    self.file,
                    self.peek().span,
                    text!("expected the ordered set after `${index} ∈` (Language.md 11.10)", index),
                )),
            }
        }
        self.sync_to_newline();
        Some(StmtAst::Uses { component, occurrences, over, operations, span: sp })
    }

    /// `L(x ↦ y)`, an operation bound to a formal with its argument and value named (Language.md 11.13): a call of `L`
    /// with the argument `x` named and the value `y` as its value.
    fn operation_with_ports(&mut self) -> Option<ExprAst> {
        let is = |p: &Self, n: usize, k: &TokenKind| p.peek_n(n).is_some_and(|t| &t.kind == k);
        let ident = |p: &Self, n: usize| p.peek_n(n).and_then(|t| match &t.kind {
            TokenKind::Ident(s) => Some(s.clone()),
            _ => None,
        });
        let TokenKind::Ident(callee) = self.peek().kind.clone() else { return None };
        if !(is(self, 1, &TokenKind::LParen) && is(self, 3, &TokenKind::MapsTo) && is(self, 5, &TokenKind::RParen)) {
            return None;
        }
        let (argument, value) = (ident(self, 2)?, ident(self, 4)?);
        let span = self.peek().span;
        for _ in 0..6 {
            self.advance();
        }
        Some(ExprAst::Call {
            callee,
            subscript: None,
            data_args: vec![CallArg { name: Some(argument), value: ExprAst::Ident { name: value, span }, span }],
            role_args: Vec::new(),
            span,
        })
    }

    fn parse_bind(&mut self) -> Option<StmtAst> {
        let sp = self.peek().span;
        let occurrence = self.expect_ident("expected an occurrence")?;
        self.advance(); // ":"
        let mut bindings = Vec::new();
        let mut over = None;
        while let TokenKind::Ident(x) = &self.peek().kind {
            let x = x.clone();
            self.advance();
            // `, ℓ ∈ K` ends the bindings of occurrences over a set (Language.md 11.10, 4b)
            if !bindings.is_empty() && matches!(self.peek().kind, TokenKind::Elem | TokenKind::In) {
                self.advance();
                over = Some((x, self.parse_expr(0)));
                break;
            }
            if !self.eat(&TokenKind::Eq) {
                self.diags.push(Diagnostic::new(
                    codes::COMPOSITION,
                    self.file,
                    self.peek().span,
                    text!("expected `=` after `${x}` in the bindings of `${o}` (Language.md 11.10)", x, o = occurrence),
                ));
                break;
            }
            let e = self.operation_with_ports().unwrap_or_else(|| self.parse_expr(0));
            bindings.push((x, e));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.sync_to_newline();
        Some(StmtAst::Bind { occurrence, bindings, over, span: sp })
    }

    fn parse_let(&mut self) -> Option<StmtAst> {
        let sp = self.advance().span; // "let"
        // Check `let world, tcp be coordinate systems`
        let save = self.pos;
        let mut names = Vec::new();
        while let TokenKind::Ident(n) = &self.peek().kind {
            names.push(n.clone());
            self.advance();
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        if !names.is_empty() && self.eat(&TokenKind::Be) {
            let mut words = Vec::new();
            loop {
                match &self.peek().kind {
                    TokenKind::Ident(w) => words.push(w.clone()),
                    // `let a, b be objects` (Language.md 11.17): the keyword of a category's objects
                    TokenKind::Objects => words.push("objects".to_string()),
                    _ => break,
                }
                self.advance();
            }
            // `be coordinate systems in ℝ³`: the space of the systems (Language.md 8.3)
            let space = self.eat(&TokenKind::In).then(|| self.parse_domain());
            self.sync_to_newline();
            return Some(StmtAst::LetBe {
                names,
                kind: words.join(" "),
                space,
                span: sp,
            });
        }
        self.pos = save;

        let mut decls = Vec::new();
        let mut let_indents = 0usize;
        loop {
            while matches!(self.peek().kind, TokenKind::Newline | TokenKind::Indent) {
                if self.advance().kind == TokenKind::Indent {
                    let_indents += 1;
                }
            }
            let dsp = self.peek().span;
            // `(x, y) ∈ Ω`: the coordinates of a point (Language.md 8.15)
            if self.at(&TokenKind::LParen) {
                let names = self.parse_index_tuple();
                self.expect(&TokenKind::Elem, "expected `∈` after the coordinates of a point");
                let region = self.expect_ident("expected the name of a domain").unwrap_or_default();
                decls.push(DeclAst::Domain {
                    names,
                    domain: DomainAst { kind: DomainKind::Point(region), shape: Vec::new(), span: dsp },
                    unit: None,
                    aliases: Vec::new(),
                    span: dsp,
                });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
                continue;
            }
            let mut idents = Vec::new();
            while let Some(id) = self.expect_ident("expected identifier in `let`") {
                idents.push(id);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            if self.eat(&TokenKind::Elem) || self.eat(&TokenKind::In) {
                let domain = self.parse_domain();
                let unit = self.try_parse_unit();
                let aliases = if self.eat(&TokenKind::As) {
                    // one code per declared name: `Δt, t_end ∈ ℝ₊ s as deltaT, endTime`
                    let mut al = Vec::new();
                    while let Some(a) = self.expect_ident("expected parameterCode after `as`") {
                        al.push(a);
                        if al.len() == idents.len() || !self.at(&TokenKind::Comma) {
                            break;
                        }
                        self.advance();
                    }
                    al
                } else {
                    Vec::new()
                };
                decls.push(DeclAst::Domain {
                    names: idents,
                    domain,
                    unit,
                    aliases,
                    span: dsp,
                });
            } else if self.eat(&TokenKind::Eq) {
                let name = idents.into_iter().next().unwrap_or_default();
                let expr = self.parse_expr_or_domain_value();
                decls.push(if self.eat_subset() {
                    DeclAst::Tuples {
                        names: vec![name],
                        over: self.parse_set_product(),
                        members: Some(expr),
                        span: dsp,
                    }
                } else {
                    DeclAst::Value { name, expr, span: dsp }
                });
            } else if self.eat_subset() {
                decls.push(DeclAst::Tuples {
                    names: idents,
                    over: self.parse_set_product(),
                    members: None,
                    span: dsp,
                });
            } else {
                self.diags.push(Diagnostic::new(
                    codes::SYNTAX_ERROR,
                    self.file,
                    self.peek().span,
                    "expected `∈`, `⊆` or `=` in `let` declaration",
                ));
                break;
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let quantifier = self.try_parse_quantifier();
        self.sync_to_newline();
        while let_indents > 0 && self.eat(&TokenKind::Dedent) {
            let_indents -= 1;
        }
        Some(StmtAst::Let {
            decls,
            quantifier,
            span: sp,
        })
    }

    fn parse_objective(&mut self) -> Option<StmtAst> {
        let tok = self.advance();
        let sp = tok.span;
        let maximize = tok.kind == TokenKind::Max;
        // M012: the unknowns are declared in the subscript, `max_{x, y ∈ ℝ}`; without it there are none
        let subscript = self.eat(&TokenKind::Underscore);
        if !subscript {
            let word = if maximize { "max" } else { "min" };
            self.diags.push(Diagnostic::new(
                codes::UNKNOWN_OUTSIDE_OBJ,
                self.file,
                sp,
                text!("`${word}` without unknowns: declare them in the subscript, as `${word}_{x, y ∈ ℝ} …`", word),
            ));
        }
        self.eat(&TokenKind::LBrace);
        let mut unknowns = Vec::new();
        while subscript && !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            let usp = self.peek().span;
            let mut names = Vec::new();
            while let Some(n) = self.expect_ident("expected decision variable name") {
                names.push(n);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            // `min_{β₀, β₁} …` of unknowns declared before, as a book writes it (Language.md 2.5)
            if self.at(&TokenKind::RBrace) && !names.is_empty() {
                let before = ExprAst::Ident { name: String::new(), span: usp };
                let domain = DomainAst { kind: DomainKind::SetExpr(Box::new(before)), shape: Vec::new(), span: usp };
                unknowns.push(UnknownAst { names, domain, bounds: Vec::new(), span: usp });
                break;
            }
            self.eat(&TokenKind::Elem);
            self.eat(&TokenKind::In);
            let domain = self.parse_domain();
            let mut bounds = Vec::new();
            while self.at(&TokenKind::Comma) && !self.looks_like_unknown_start(1) {
                self.advance();
                bounds.push(self.parse_expr(0));
            }
            unknowns.push(UnknownAst {
                names,
                domain,
                bounds,
                span: usp,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.eat(&TokenKind::RBrace);
        let expr = self.parse_expr(0);
        self.sync_to_newline();
        Some(StmtAst::Objective {
            maximize,
            find: false,
            unknowns,
            expr,
            span: sp,
        })
    }

    /// `find` then names and `∈`, or names declared before and the end of the line or `such that`.
    fn find_starts(&self) -> bool {
        if self.looks_like_unknown_start(1) {
            return true;
        }
        let mut k = 1;
        loop {
            match self.peek_n(k).map(|t| &t.kind) {
                Some(TokenKind::Ident(_)) => k += 1,
                _ => return false,
            }
            match self.peek_n(k).map(|t| &t.kind) {
                Some(TokenKind::Comma) => k += 1,
                Some(TokenKind::Newline | TokenKind::Eof) => return true,
                Some(TokenKind::Ident(w)) => return w == "such",
                _ => return false,
            }
        }
    }

    fn at_word(&self, offset: usize, word: &str) -> bool {
        matches!(self.peek_n(offset).map(|t| &t.kind), Some(TokenKind::Ident(w)) if w == word)
    }

    /// `find x, y ∈ ℝ, 0 ≤ x such that` + the relations indented, or `find …` and `s.t.` after it (Language.md 8.5).
    fn parse_find(&mut self) -> Option<StmtAst> {
        let sp = self.advance().span;
        let mut unknowns = Vec::new();
        loop {
            let usp = self.peek().span;
            let mut names = Vec::new();
            while !self.at_word(0, "such") && let Some(n) = self.expect_ident("expected the name of an unknown") {
                names.push(n);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            // names declared before, as `min_{β₀, β₁}` takes them
            if !names.is_empty() && (matches!(self.peek().kind, TokenKind::Newline | TokenKind::Eof) || self.at_word(0, "such")) {
                let before = ExprAst::Ident { name: String::new(), span: usp };
                let domain = DomainAst { kind: DomainKind::SetExpr(Box::new(before)), shape: Vec::new(), span: usp };
                unknowns.push(UnknownAst { names, domain, bounds: Vec::new(), span: usp });
                break;
            }
            self.eat(&TokenKind::Elem);
            self.eat(&TokenKind::In);
            let domain = self.parse_domain();
            let mut bounds = Vec::new();
            while self.at(&TokenKind::Comma) && !self.looks_like_unknown_start(1) {
                self.advance();
                bounds.push(self.parse_expr(0));
            }
            unknowns.push(UnknownAst { names, domain, bounds, span: usp });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        if self.at_word(0, "such") && self.at_word(1, "that") {
            self.advance();
            self.advance();
            if let Some(c) = self.parse_constraints_body(sp) {
                self.pending.push(c);
            }
        } else {
            self.sync_to_newline();
        }
        Some(StmtAst::Objective {
            maximize: false,
            find: true,
            unknowns,
            expr: ExprAst::Number { value: 0.0, unit: None, span: sp },
            span: sp,
        })
    }

    fn looks_like_unknown_start(&self, mut offset: usize) -> bool {
        while let Some(tok) = self.peek_n(offset) {
            match tok.kind {
                TokenKind::Ident(_) => {
                    offset += 1;
                    if matches!(self.peek_n(offset).map(|t| &t.kind), Some(TokenKind::Comma)) {
                        offset += 1;
                        continue;
                    }
                    return matches!(
                        self.peek_n(offset).map(|t| &t.kind),
                        Some(TokenKind::Elem | TokenKind::In)
                    );
                }
                _ => return false,
            }
        }
        false
    }

    fn parse_constraints(&mut self) -> Option<StmtAst> {
        let sp = self.advance().span;
        // `s.t. A x = b` on one line, as a book writes it
        if !matches!(self.peek().kind, TokenKind::Newline | TokenKind::Eof) {
            let mut items = vec![self.parse_constraint()];
            while self.eat(&TokenKind::Comma) {
                items.push(self.parse_constraint());
            }
            self.sync_to_newline();
            return Some(StmtAst::Constraints { items, span: sp });
        }
        self.parse_constraints_body(sp)
    }

    fn parse_constraint(&mut self) -> ConstraintAst {
        let span = self.peek().span;
        let label = if matches!(self.peek().kind, TokenKind::Ident(_)) && self.peek_n(1).is_some_and(|t| t.kind == TokenKind::Colon) {
            let l = self.expect_ident("expected constraint label");
            self.eat(&TokenKind::Colon);
            l
        } else {
            None
        };
        let relation = self.parse_expr(0);
        let quantifier = self.try_parse_quantifier();
        ConstraintAst { label, relation, quantifier, span }
    }

    fn parse_constraints_body(&mut self, sp: Span) -> Option<StmtAst> {
        self.sync_to_newline();
        let mut items = Vec::new();
        if self.eat(&TokenKind::Indent) {
            while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                self.skip_newlines();
                if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                    break;
                }
                let constraint = self.parse_constraint();
                self.sync_to_newline();
                items.push(constraint);
            }
            self.eat(&TokenKind::Dedent);
        }
        Some(StmtAst::Constraints { items, span: sp })
    }

    fn parse_forall(&mut self) -> Option<StmtAst> {
        let sp = self.advance().span; // "∀"
        let var = self
            .expect_ident("expected loop variable after `∀`")
            .unwrap_or_default();
        if !self.eat(&TokenKind::Elem) {
            self.eat(&TokenKind::In);
        }
        let set_name = self.expect_ident("expected set name after `∈`").unwrap_or_default();
        self.eat(&TokenKind::Colon);
        self.sync_to_newline();
        let mut body = Vec::new();
        if self.eat(&TokenKind::Indent) {
            while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                self.skip_newlines();
                if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                    break;
                }
                let before = self.pos;
                if let Some(st) = self.parse_stmt() {
                    body.push(st);
                    body.extend(self.pending.drain(..));
                }
                if self.pos == before {
                    self.advance();
                }
            }
            self.eat(&TokenKind::Dedent);
        }
        Some(StmtAst::Forall {
            var,
            set_name,
            body,
            span: sp,
        })
    }

    fn parse_define_or_equation_or_opaque(&mut self) -> Option<StmtAst> {
        let sp = self.peek().span;
        // `W ← "file"` loads data: only in a model's `where in "dir"`, never in a definition
        if matches!(self.peek().kind, TokenKind::Ident(_))
            && self.peek_n(1).is_some_and(|t| t.kind == TokenKind::LeftArrow)
        {
            let at = self.peek_n(1).map(|t| t.span).unwrap_or(sp);
            self.diags.push(Diagnostic::new(
                codes::SYNTAX_ERROR,
                self.file,
                at,
                "`←` loads a file only in the `where in \"dir\"` of a model, not in a definition",
            ));
            self.sync_to_newline();
            return None;
        }
        // 1) Check `f : domain -> domain implemented by "..." (Type)`
        if matches!(self.peek().kind, TokenKind::Ident(_)) && self.peek_n(1).is_some_and(|t| t.kind == TokenKind::Colon)
        {
            let name = self.expect_ident("expected function name")?;
            self.eat(&TokenKind::Colon);
            let domain = self.parse_domain();
            let domain_unit = self.try_parse_unit();
            self.eat(&TokenKind::RightArrow);
            let codomain = self.parse_domain();
            let codomain_unit = self.try_parse_unit();
            // without `implemented by` it is a formal, which each use binds (Language.md 11.13)
            let formal = !matches!(self.peek().kind, TokenKind::Implemented);
            self.eat(&TokenKind::Implemented);
            self.eat(&TokenKind::By);
            let location = match &self.peek().kind {
                TokenKind::StringLit(s) => {
                    let s = s.clone();
                    self.advance();
                    s
                }
                _ => String::new(),
            };
            let content_type = if self.eat(&TokenKind::LParen) {
                let ct = self.expect_ident("expected content type");
                self.eat(&TokenKind::RParen);
                ct
            } else {
                None
            };
            self.sync_to_newline();
            return Some(StmtAst::Opaque {
                name,
                domain,
                codomain,
                location,
                content_type,
                formal,
                units: (domain_unit, codomain_unit),
                span: sp,
            });
        }

        // 2) `Γ_fb empty` alone on its line
        if matches!(self.peek().kind, TokenKind::Ident(_)) && self.peek_n(1).is_some_and(|t| t.kind == TokenKind::Empty)
        {
            let conditions = self.parse_patch_conditions(Vec::new());
            return Some(StmtAst::PatchConditions { conditions, span: sp });
        }

        // 3) Check if there is a `≔` on this line before Newline/Eof -> Define!
        if self.line_has_def_assign() {
            let lhs = self.parse_define_lhs();
            if !self.eat(&TokenKind::DefAssign) {
                self.diags.push(Diagnostic::new(
                    codes::SYNTAX_ERROR,
                    self.file,
                    self.peek().span,
                    "expected `≔`",
                ));
            }
            let expr = self.parse_expr(0);
            let label = if let TokenKind::StringLit(s) = &self.peek().kind {
                let s = s.clone();
                self.advance();
                Some(s)
            } else {
                None
            };
            self.sync_to_newline();
            return Some(StmtAst::Define {
                lhs,
                expr,
                label,
                span: sp,
            });
        }

        // 4) Equations `rel1, rel2 [in D]`, or conditions `rel on Γ, rel on Γ, Γ empty`
        let mut relations = Vec::new();
        loop {
            let rsp = self.peek().span;
            let rel = self.parse_expr(0);
            if self.eat(&TokenKind::On) {
                let patch = self.expect_ident("expected patch name").unwrap_or_default();
                let first = PatchConditionAst {
                    relation: Some(rel),
                    patch,
                    time: None,
                    span: rsp,
                };
                let mut conditions = vec![first];
                if self.eat(&TokenKind::Comma) {
                    conditions = self.parse_patch_conditions(conditions);
                }
                self.sync_to_newline();
                return Some(StmtAst::PatchConditions { conditions, span: sp });
            }
            // `u = g at t = 0`: the start of a field (Language.md 8.15)
            if self.at_a_time() {
                self.advance();
                self.advance();
                self.advance();
                let time = Some(self.parse_expr(0));
                self.sync_to_newline();
                let start = PatchConditionAst { relation: Some(rel), patch: String::new(), time, span: rsp };
                return Some(StmtAst::PatchConditions { conditions: vec![start], span: sp });
            }
            relations.push(rel);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let domain = if self.eat(&TokenKind::In) {
            Some(self.parse_product_set())
        } else {
            None
        };
        let quantifier = self.try_parse_quantifier();
        self.sync_to_newline();
        Some(StmtAst::Equation {
            relations,
            domain,
            quantifier,
            span: sp,
        })
    }

    /// The rest of a condition list after `rel on Γ,`: more `rel on Γ` or `Γ empty`, comma separated.
    fn parse_patch_conditions(&mut self, mut conditions: Vec<PatchConditionAst>) -> Vec<PatchConditionAst> {
        loop {
            let csp = self.peek().span;
            if let TokenKind::Ident(p) = &self.peek().kind
                && self.peek_n(1).is_some_and(|t| t.kind == TokenKind::Empty)
            {
                let patch = p.clone();
                self.advance();
                self.advance();
                conditions.push(PatchConditionAst {
                    relation: None,
                    patch,
                    time: None,
                    span: csp,
                });
            } else {
                let rel = self.parse_expr(0);
                if !self.eat(&TokenKind::On) {
                    self.diags.push(Diagnostic::new(
                        codes::SYNTAX_ERROR,
                        self.file,
                        self.peek().span,
                        "expected `on <patch>` after a boundary condition",
                    ));
                    break;
                }
                let patch = self.expect_ident("expected patch name").unwrap_or_default();
                conditions.push(PatchConditionAst {
                    relation: Some(rel),
                    patch,
                    time: None,
                    span: csp,
                });
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.sync_to_newline();
        conditions
    }

    /// `Ω × (0, t_end]`: a product of sets, each a name or an interval with open or closed ends.
    fn parse_product_set(&mut self) -> ExprAst {
        let sp = self.peek().span;
        let mut expr = self.parse_set_factor();
        while self.eat(&TokenKind::Cross) {
            let next = self.parse_set_factor();
            expr = ExprAst::Binary {
                op: BinOp::Cross,
                left: Box::new(expr),
                right: Box::new(next),
                span: sp,
            };
        }
        expr
    }

    fn parse_set_factor(&mut self) -> ExprAst {
        if matches!(self.peek().kind, TokenKind::LBracket | TokenKind::LParen) {
            return self.parse_interval_expr_single();
        }
        self.parse_expr(13)
    }

    fn parse_interval_expr_single(&mut self) -> ExprAst {
        let sp = self.peek().span;
        let low_closed = self.advance().kind == TokenKind::LBracket;
        let low = self.parse_expr(0);
        self.eat(&TokenKind::Comma);
        let high = self.parse_expr(0);
        let high_closed = matches!(self.peek().kind, TokenKind::RBracket);
        if matches!(self.peek().kind, TokenKind::RBracket | TokenKind::RParen) {
            self.advance();
        }
        ExprAst::Interval {
            low: Box::new(low),
            high: Box::new(high),
            low_closed,
            high_closed,
            span: sp,
        }
    }

    fn line_has_def_assign(&self) -> bool {
        let mut i = 0;
        while let Some(tok) = self.peek_n(i) {
            match tok.kind {
                TokenKind::DefAssign => return true,
                TokenKind::Newline | TokenKind::Dedent | TokenKind::Eof => return false,
                _ => i += 1,
            }
        }
        false
    }

    fn parse_define_lhs(&mut self) -> DefineLhs {
        if self.eat(&TokenKind::LParen) {
            let core = self.expect_ident("expected core symbol").unwrap_or_default();
            self.eat(&TokenKind::Semicolon);
            let mut factors = Vec::new();
            while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                if let Some(f) = self.expect_ident("expected factor symbol") {
                    factors.push(f);
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.eat(&TokenKind::RParen);
            return DefineLhs::Tucker { core, factors };
        }
        let first = self.parse_target_name();
        if self.eat(&TokenKind::LParen) {
            let mut args = Vec::new();
            while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                if let Some(a) = self.expect_ident("expected argument name") {
                    args.push(a);
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.eat(&TokenKind::RParen);
            return DefineLhs::Function { name: first, args };
        }
        if !self.at(&TokenKind::DefAssign) {
            let mut targets = vec![first];
            while !matches!(
                self.peek().kind,
                TokenKind::DefAssign | TokenKind::Newline | TokenKind::Eof
            ) {
                targets.push(self.parse_target_name());
            }
            return DefineLhs::Multi(targets);
        }
        DefineLhs::Single(first)
    }

    fn parse_target_name(&mut self) -> String {
        let mut name = match &self.peek().kind {
            TokenKind::Ident(s) => {
                let s = s.clone();
                self.advance();
                s
            }
            TokenKind::Sum => {
                self.advance();
                "Σ".to_string()
            }
            TokenKind::Prod => {
                self.advance();
                "Π".to_string()
            }
            _ => {
                self.diags.push(Diagnostic::new(
                    codes::SYNTAX_ERROR,
                    self.file,
                    self.peek().span,
                    "expected LHS target identifier",
                ));
                self.advance();
                String::new()
            }
        };
        if self.eat(&TokenKind::Underscore) && self.eat(&TokenKind::LBrace) {
            name.push_str("_{");
            while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                let tok = self.advance();
                match tok.kind {
                    TokenKind::Ident(s) => name.push_str(&s),
                    TokenKind::RightArrow => name.push('→'),
                    _ => {}
                }
            }
            self.eat(&TokenKind::RBrace);
            name.push('}');
        }
        if self.eat(&TokenKind::Transpose) || self.eat(&TokenKind::Prime) {
            name.push('ᵀ');
        } else if self.eat(&TokenKind::Adjoint) {
            name.push('ᴴ');
        }
        name
    }

    fn parse_graph(&mut self) -> Option<GraphAst> {
        let sp = self.advance().span; // "graph"
        let name = self.expect_ident("expected graph name")?;
        let label = if let TokenKind::StringLit(s) = &self.peek().kind {
            let s = s.clone();
            self.advance();
            Some(s)
        } else {
            None
        };
        self.sync_to_newline();
        let mut vertices = Vec::new();
        let mut edges = Vec::new();
        let mut attributes = Vec::new();
        if self.eat(&TokenKind::Indent) {
            while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                self.skip_newlines();
                if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                    break;
                }
                if matches!(&self.peek().kind, TokenKind::Ident(s) if s == "V")
                    && self.peek_n(1).is_some_and(|t| t.kind == TokenKind::Eq)
                {
                    self.advance();
                    self.advance();
                    self.eat(&TokenKind::LBrace);
                    let mut v_indents = 0usize;
                    while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                        while matches!(
                            self.peek().kind,
                            TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent
                        ) {
                            match self.advance().kind {
                                TokenKind::Indent => v_indents += 1,
                                TokenKind::Dedent => v_indents = v_indents.saturating_sub(1),
                                _ => {}
                            }
                        }
                        if matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                            break;
                        }
                        let vsp = self.peek().span;
                        if let Some(vid) = self.expect_ident("expected vertex id") {
                            let vlabel = if let TokenKind::StringLit(s) = &self.peek().kind {
                                let s = s.clone();
                                self.advance();
                                Some(s)
                            } else {
                                None
                            };
                            vertices.push((vid, vlabel, vsp));
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.eat(&TokenKind::RBrace);
                    while v_indents > 0 && self.eat(&TokenKind::Dedent) {
                        v_indents -= 1;
                    }
                    self.sync_to_newline();
                } else if self.peek_n(1).is_some_and(|t| t.kind == TokenKind::LParen) {
                    // attribute: f(v) = val
                    loop {
                        let asp = self.peek().span;
                        let attr_name = self.expect_ident("expected attribute name").unwrap_or_default();
                        self.eat(&TokenKind::LParen);
                        let vertex = self.expect_ident("expected vertex name").unwrap_or_default();
                        self.eat(&TokenKind::RParen);
                        self.eat(&TokenKind::Eq);
                        let val = self.parse_expr(0);
                        attributes.push((attr_name, vertex, val, asp));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.sync_to_newline();
                } else {
                    // edge_line: u —r→ v [—r2→ w], ...
                    loop {
                        let esp = self.peek().span;
                        let mut from = self.expect_ident("expected source vertex").unwrap_or_default();
                        while let TokenKind::Arrow(rel) | TokenKind::Link(rel) = &self.peek().kind {
                            let directed = matches!(self.peek().kind, TokenKind::Arrow(_));
                            let (label, weight) = label_and_weight(rel);
                            self.advance();
                            let to = self.expect_ident("expected target vertex").unwrap_or_default();
                            edges.push(EdgeAst { from, label, to: to.clone(), weight, directed, span: esp });
                            from = to;
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.sync_to_newline();
                }
            }
            self.eat(&TokenKind::Dedent);
        }
        Some(GraphAst {
            name,
            label,
            vertices,
            edges,
            attributes,
            span: sp,
        })
    }

    fn parse_category(&mut self) -> Option<CategoryAst> {
        let sp = self.advance().span; // "category"
        let name = self.expect_ident("expected category name")?;
        let label = if let TokenKind::StringLit(s) = &self.peek().kind {
            let s = s.clone();
            self.advance();
            Some(s)
        } else {
            None
        };
        self.eat(&TokenKind::Colon);
        let cat_type = self.expect_ident("expected categoryTypeEnumId").unwrap_or_default();
        self.sync_to_newline();
        let mut objects = Vec::new();
        let mut products = Vec::new();
        let mut morphisms = Vec::new();
        let mut compositions = Vec::new();
        if self.eat(&TokenKind::Indent) {
            while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                self.skip_newlines();
                if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                    break;
                }
                let csp = self.peek().span;
                if self.eat(&TokenKind::Objects) {
                    let mut obj_indents = 0usize;
                    while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                        while matches!(self.peek().kind, TokenKind::Newline | TokenKind::Indent) {
                            if self.advance().kind == TokenKind::Indent {
                                obj_indents += 1;
                            }
                        }
                        if matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
                            break;
                        }
                        let osp = self.peek().span;
                        if let Some(oid) = self.expect_ident("expected object id") {
                            let olabel = if let TokenKind::StringLit(s) = &self.peek().kind {
                                let s = s.clone();
                                self.advance();
                                Some(s)
                            } else {
                                None
                            };
                            objects.push((oid, olabel, osp));
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.sync_to_newline();
                    while obj_indents > 0 && self.eat(&TokenKind::Dedent) {
                        obj_indents -= 1;
                    }
                } else {
                    let lhs = self.parse_target_name();
                    if self.eat(&TokenKind::Colon) {
                        let dom = self.expect_ident("expected domain object").unwrap_or_default();
                        self.eat(&TokenKind::RightArrow);
                        let cod = self.expect_ident("expected codomain object").unwrap_or_default();
                        let svc = if self.eat(&TokenKind::MapsTo) {
                            Some(self.parse_qualified_name())
                        } else {
                            None
                        };
                        morphisms.push((lhs, dom, cod, svc, csp));
                        self.sync_to_newline();
                    } else if self.eat(&TokenKind::Eq) {
                        let first = self.expect_ident("expected object or morphism").unwrap_or_default();
                        if self.at(&TokenKind::Cross) {
                            let mut parts = vec![first];
                            while self.eat(&TokenKind::Cross) {
                                if let Some(p) = self.expect_ident("expected product factor") {
                                    parts.push(p);
                                }
                            }
                            products.push((lhs, parts, csp));
                        } else {
                            let mut parts = vec![first];
                            while self.eat(&TokenKind::Compose) {
                                if let Some(p) = self.expect_ident("expected morphism") {
                                    parts.push(p);
                                }
                            }
                            compositions.push((lhs, parts, csp));
                        }
                        self.sync_to_newline();
                    } else {
                        self.sync_to_newline();
                    }
                }
            }
            self.eat(&TokenKind::Dedent);
        }
        Some(CategoryAst {
            name,
            label,
            cat_type,
            objects,
            products,
            morphisms,
            compositions,
            span: sp,
        })
    }

    fn parse_qualified_name(&mut self) -> String {
        let mut s = String::new();
        loop {
            match &self.peek().kind {
                TokenKind::Ident(part) => {
                    s.push_str(part);
                    self.advance();
                }
                TokenKind::Period => {
                    s.push('.');
                    self.advance();
                }
                _ => break,
            }
        }
        s
    }

    /// `⊆`, or `subset` in ASCII (Language.md 8.10).
    fn eat_subset(&mut self) -> bool {
        self.eat(&TokenKind::Subset) || self.eat(&TokenKind::Ident("subset".into()))
    }

    /// `I × J × …`: the sets of a tuple set, `I x J` in ASCII.
    fn parse_set_product(&mut self) -> Vec<String> {
        let mut over = Vec::new();
        while let Some(s) = self.expect_ident("expected a set name: a tuple set is `E ⊆ I × J`") {
            over.push(s);
            if !self.eat(&TokenKind::Cross) && !self.eat(&TokenKind::Ident("x".into())) {
                break;
            }
        }
        if over.len() == 1 {
            self.diags.push(Diagnostic::new(
                codes::SYNTAX_ERROR,
                self.file,
                self.peek().span,
                "a tuple set is over two sets or more: `E ⊆ I × J`",
            ));
        }
        over
    }

    /// `(i, j)` before `∈ E` (Language.md 8.10).
    fn parse_index_tuple(&mut self) -> Vec<String> {
        self.expect(&TokenKind::LParen, "expected `(` before the indices of a tuple");
        let mut tuple = Vec::new();
        while let Some(i) = self.expect_ident("expected an index of the tuple") {
            tuple.push(i);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "expected `)` after the indices of a tuple");
        tuple
    }

    /// One binder of a `∀`: `i ∈ I` or `(i, j) ∈ E`.
    fn parse_binder(&mut self) -> QuantifierAst {
        let span = self.peek().span;
        let (var, tuple) = if self.at(&TokenKind::LParen) {
            (String::new(), self.parse_index_tuple())
        } else {
            (self.expect_ident("expected quantifier variable").unwrap_or_default(), Vec::new())
        };
        if !self.eat(&TokenKind::Elem) {
            self.eat(&TokenKind::In);
        }
        QuantifierAst {
            var,
            tuple,
            set: self.parse_expr_or_domain_value(),
            span,
            also: Vec::new(),
        }
    }

    fn try_parse_quantifier(&mut self) -> Option<QuantifierAst> {
        if !self.eat(&TokenKind::Forall) {
            return None;
        }
        let mut first = self.parse_binder();
        // `∀ i ∈ I, (j, k) ∈ E`: more binders after a comma, each with `∈`
        while self.at(&TokenKind::Comma)
            && (matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::LParen))
                || matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::Ident(_)))
                    && matches!(self.peek_n(2).map(|t| &t.kind), Some(TokenKind::Elem | TokenKind::In)))
        {
            self.advance();
            let next = self.parse_binder();
            first.also.push(next);
        }
        Some(first)
    }

    fn parse_domain(&mut self) -> DomainAst {
        let sp = self.peek().span;
        if matches!(self.peek().kind, TokenKind::LBracket | TokenKind::LParen) {
            let first = self.parse_interval_domain();
            if self.at(&TokenKind::Cross) {
                let mut parts = vec![first];
                while self.eat(&TokenKind::Cross) {
                    parts.push(self.parse_interval_domain());
                }
                return DomainAst {
                    kind: DomainKind::Product(parts),
                    shape: Vec::new(),
                    span: sp,
                };
            }
            return first;
        }
        let kind = match &self.peek().kind {
            TokenKind::Ident(s) => match s.as_str() {
                "ℝ" | "R" => {
                    self.advance();
                    DomainKind::Real
                }
                "ℝ₊" => {
                    self.advance();
                    DomainKind::RealPos
                }
                "ℤ" | "Z" => {
                    self.advance();
                    DomainKind::Int
                }
                // ℤ₊ = {0, 1, 2, …} = ℕ (ℕ includes 0, Language.md 8.3)
                "ℕ" | "N" | "ℤ₊" => {
                    self.advance();
                    DomainKind::Nat
                }
                "𝔹" | "B" => {
                    self.advance();
                    DomainKind::Bool
                }
                "ℂ" => {
                    self.advance();
                    DomainKind::Complex
                }
                _ => DomainKind::SetExpr(Box::new(self.parse_expr(0))),
            },
            _ => DomainKind::SetExpr(Box::new(self.parse_expr(0))),
        };
        let mut shape = Vec::new();
        if self.eat(&TokenKind::Caret) {
            if self.eat(&TokenKind::LBrace) {
                while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                    let before = self.pos;
                    shape.push(self.parse_dim());
                    if !self.eat(&TokenKind::Cross) && !matches!(&self.peek().kind, TokenKind::Ident(x) if x == "x") {
                        break;
                    }
                    if matches!(&self.peek().kind, TokenKind::Ident(x) if x == "x") {
                        self.advance();
                    }
                    if self.pos == before {
                        self.advance();
                    }
                }
                self.eat(&TokenKind::RBrace);
            } else {
                shape.push(self.parse_dim());
            }
        }
        DomainAst { kind, shape, span: sp }
    }

    fn parse_interval_domain(&mut self) -> DomainAst {
        let sp = self.peek().span;
        self.advance(); // [ or (
        let low = self.parse_expr(0);
        self.eat(&TokenKind::Comma);
        let high = self.parse_expr(0);
        if matches!(self.peek().kind, TokenKind::RBracket | TokenKind::RParen) {
            self.advance();
        }
        DomainAst {
            kind: DomainKind::Interval(Box::new(low), Box::new(high)),
            shape: Vec::new(),
            span: sp,
        }
    }

    fn parse_dim(&mut self) -> String {
        match &self.peek().kind {
            TokenKind::Number(_, raw) => {
                let s = raw.clone();
                self.advance();
                s
            }
            TokenKind::Ident(s) => {
                let s = s.clone();
                self.advance();
                s
            }
            _ => String::new(),
        }
    }

    /// A unit after a number or a domain: `m`, `rad/s`, `m²/s`, `kg/m³`, written back as `m^2/s`, `kg/m^3`.
    /// Only known unit heads start one, so `3x` stays the product `3 x`.
    fn try_parse_unit(&mut self) -> Option<String> {
        // `[h]`, `[km/h]`: any unit of the vocabulary; the brackets are only how it is written (Language.md 2.3)
        if self.at(&TokenKind::LBracket) && self.bracketed_unit_len().is_some() {
            let mut unit = String::new();
            self.advance();
            while self.pos < self.tokens.len() && !self.at(&TokenKind::RBracket) {
                let tok = self.advance().kind.clone();
                match tok {
                    TokenKind::Slash => unit.push('/'),
                    TokenKind::Dot => unit.push('·'),
                    other => {
                        unit.push_str(&unit_word(&other).unwrap_or_default());
                        self.parse_unit_power(&mut unit);
                    }
                }
            }
            self.advance();
            return Some(unit);
        }
        let TokenKind::Ident(u) = &self.peek().kind else {
            return None;
        };
        if !is_known_unit_head(u) {
            return None;
        }
        let mut unit = u.clone();
        self.advance();
        self.parse_unit_power(&mut unit);
        while matches!(self.peek().kind, TokenKind::Slash | TokenKind::Dot)
            && matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::Ident(n)) if is_known_unit_head(n))
        {
            let op = if self.advance().kind == TokenKind::Slash {
                '/'
            } else {
                '·'
            };
            unit.push(op);
            if let TokenKind::Ident(next) = &self.peek().kind {
                unit.push_str(next);
                self.advance();
            }
            self.parse_unit_power(&mut unit);
        }
        Some(unit)
    }

    /// When the tokens ahead are `[` unit words `]` (Language.md 2.3), how many they are, the brackets with them.
    fn bracketed_unit_len(&self) -> Option<usize> {
        let word = |i: usize| self.peek_n(i).and_then(|t| unit_word(&t.kind));
        let power = |i: usize| {
            matches!(self.peek_n(i).map(|t| &t.kind), Some(TokenKind::Caret))
                && matches!(self.peek_n(i + 1).map(|t| &t.kind), Some(TokenKind::Number(..)))
        };
        let mut i = 1;
        loop {
            word(i)?;
            i += 1;
            if power(i) {
                i += 2;
            }
            match self.peek_n(i).map(|t| &t.kind) {
                Some(TokenKind::Slash | TokenKind::Dot) => i += 1,
                Some(TokenKind::RBracket) => return Some(i + 1),
                _ => return None,
            }
        }
    }

    fn parse_unit_power(&mut self, unit: &mut String) {
        if self.at(&TokenKind::Caret)
            && let Some(TokenKind::Number(_, r)) = self.peek_n(1).map(|t| &t.kind)
        {
            let r = r.clone();
            self.advance();
            self.advance();
            unit.push('^');
            unit.push_str(&r);
        }
    }

    fn parse_expr_or_domain_value(&mut self) -> ExprAst {
        if self.at(&TokenKind::LBracket) {
            // Could be interval `[0, 0.1] × ...` or matrix_lit `[2 1; 1 2]`
            if self.looks_like_interval() {
                return self.parse_interval_expr();
            }
            return self.parse_matrix_lit();
        }
        if self.at(&TokenKind::LBrace) {
            return self.parse_set_lit();
        }
        self.parse_expr(0)
    }

    fn looks_like_interval(&self) -> bool {
        let mut i = 1;
        while let Some(tok) = self.peek_n(i) {
            match tok.kind {
                TokenKind::Comma => return true,
                TokenKind::RBracket | TokenKind::Semicolon | TokenKind::Newline | TokenKind::Eof => {
                    return false;
                }
                _ => i += 1,
            }
        }
        false
    }

    fn parse_interval_expr(&mut self) -> ExprAst {
        let sp = self.peek().span;
        let mut expr = self.parse_box();
        // `[0, 4] × [0, 1] ∖ D`: a rectangle with holes (Language.md 8.15)
        while self.eat(&TokenKind::SetDiff) {
            let hole = self.parse_expr(10);
            expr = ExprAst::Binary { op: BinOp::SetDiff, left: Box::new(expr), right: Box::new(hole), span: sp };
        }
        expr
    }

    /// `[a, b] × [c, d] × …`
    fn parse_box(&mut self) -> ExprAst {
        let sp = self.peek().span;
        let low_closed = self.advance().kind == TokenKind::LBracket;
        let low = self.parse_expr(0);
        self.eat(&TokenKind::Comma);
        let high = self.parse_expr(0);
        let high_closed = matches!(self.peek().kind, TokenKind::RBracket);
        if matches!(self.peek().kind, TokenKind::RBracket | TokenKind::RParen) {
            self.advance();
        }
        let mut expr = ExprAst::Interval {
            low: Box::new(low),
            high: Box::new(high),
            low_closed,
            high_closed,
            span: sp,
        };
        while self.eat(&TokenKind::Cross) {
            let interval = self.at(&TokenKind::LBracket) && self.looks_like_interval();
            let next = if interval { self.parse_box() } else { self.parse_expr_or_domain_value() };
            expr = ExprAst::Binary {
                op: BinOp::Cross,
                left: Box::new(expr),
                right: Box::new(next),
                span: sp,
            };
        }
        expr
    }

    /// `{f(x) : 0 ≤ x ≤ 1}`, `{f(x) : x ∈ [a, b]}`, `{f(x) : x ∈ {1, 2}}` after `max`, `min`, `sup` or `inf`: the call
    /// `interval_max(f(x), x, a, b)`, or `interval_max(f(x), x, {1, 2})` that `notation::unfold` writes out.
    fn parse_extremum(&mut self, largest: bool, sp: Span) -> ExprAst {
        self.advance(); // {
        let body = self.parse_expr(0);
        self.expect(&TokenKind::Colon, "expected `:` and the condition, as in `max{f(x) : 0 ≤ x ≤ 1}`");
        let callee = if largest { "interval_max" } else { "interval_min" };
        // `x ∈ [a, b]`: an interval, not a matrix
        if let Some(TokenKind::Ident(x)) = self.peek_n(0).map(|t| t.kind.clone())
            && self.peek_n(1).is_some_and(|t| t.kind == TokenKind::Elem)
            && self.peek_n(2).is_some_and(|t| t.kind == TokenKind::LBracket)
        {
            let at = self.peek().span;
            (0..3).for_each(|_| {
                self.advance();
            });
            let low = self.parse_expr(0);
            self.expect(&TokenKind::Comma, "expected `,` between the ends of the interval");
            let high = self.parse_expr(0);
            self.expect(&TokenKind::RBracket, "expected `]` after the interval");
            self.expect(&TokenKind::RBrace, "expected `}` after the condition");
            return call_of(callee, vec![body, ExprAst::Ident { name: x, span: at }, low, high], sp);
        }
        let condition = self.parse_expr(0);
        self.expect(&TokenKind::RBrace, "expected `}` after the condition");
        let compare = |op: &BinOp| matches!(op, BinOp::Le | BinOp::Lt);
        let args = match condition {
            ExprAst::Binary { op: BinOp::In, left, right, .. } => match *right {
                ExprAst::Interval { low, high, .. } => Some(vec![*left, *low, *high]),
                set @ ExprAst::SetLit { .. } => Some(vec![*left, set]),
                _ => None,
            },
            // `a ≤ x ≤ b`, read as `(a ≤ x) ≤ b`
            ExprAst::Binary { op, left, right: high, .. } if compare(&op) => match *left {
                ExprAst::Binary { op, left: low, right: x, .. } if compare(&op) => Some(vec![*x, *low, *high]),
                _ => None,
            },
            _ => None,
        };
        match args {
            Some(args) if matches!(args[0], ExprAst::Ident { .. }) => {
                call_of(callee, std::iter::once(body).chain(args).collect(), sp)
            }
            _ => {
                self.diags.push(Diagnostic::new(
                    codes::SYNTAX_ERROR,
                    self.file,
                    sp,
                    text!("the condition of `max{…}` is `a ≤ x ≤ b`, `x ∈ [a, b]` or `x ∈ {…}` of one variable"),
                ));
                ExprAst::Number { value: 0.0, unit: None, span: sp }
            }
        }
    }

    /// `{(x, y) ∈ A × B | P}` (or `: P`): a relation by comprehension (Language.md 8.18, B3), as a comprehension whose
    /// variable is the tuple. The colon form over another domain is a part of a boundary (8.15), read as before.
    fn product_comprehension(&mut self) -> Option<ExprAst> {
        if !matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::LParen)) {
            return None;
        }
        // look ahead: `{ ( x , y , … ) ∈`
        let mut k = 2;
        loop {
            match self.peek_n(k).map(|t| t.kind.clone()) {
                Some(TokenKind::Ident(_)) => k += 1,
                _ => return None,
            }
            match self.peek_n(k).map(|t| t.kind.clone()) {
                Some(TokenKind::Comma) => k += 1,
                Some(TokenKind::RParen) => break,
                _ => return None,
            }
        }
        if !matches!(self.peek_n(k + 1).map(|t| &t.kind), Some(TokenKind::Elem | TokenKind::In)) {
            return None;
        }
        let save = self.pos;
        let sp = self.advance().span; // {
        self.advance(); // (
        let mut items = Vec::new();
        while let TokenKind::Ident(x) = self.peek().kind.clone() {
            let at = self.advance().span;
            items.push(ExprAst::Ident { name: x, span: at });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.advance(); // )
        self.advance(); // ∈
        self.bars += 1;
        let domain = self.parse_expr(0);
        self.bars -= 1;
        let mut factors = Vec::new();
        cross_factors(&domain, &mut factors);
        let product = factors.len() == items.len() && items.len() > 1;
        let form = if self.at(&TokenKind::Pipe) {
            crate::forms::COMPREHENSION
        } else if self.at(&TokenKind::Colon) && product {
            crate::forms::PART
        } else {
            // not a relation: read again as before
            self.pos = save;
            return None;
        };
        self.advance();
        let condition = self.parse_expr(0);
        self.expect(&TokenKind::RBrace, "expected `}` after the condition of the set");
        let tuple = ExprAst::Tuple { items, span: sp };
        Some(call_of(form, vec![tuple, domain, condition], sp))
    }

    /// `∀ x ∈ A: P` and its kin (Language.md 8.18): the bound variables, each with its set (`x, y ∈ A` share one),
    /// then `:` and the body to the end of the expression; the innermost variable is the last.
    fn parse_quantifier(&mut self, sp: Span) -> ExprAst {
        let op = if self.advance().kind == TokenKind::Forall {
            BigOpKind::Forall
        } else if self.eat(&TokenKind::Bang) {
            BigOpKind::ExistsOne
        } else {
            BigOpKind::Exists
        };
        let mut bound: Vec<(String, ExprAst)> = Vec::new();
        // `∀ (x, y) ∈ A × B` is `∀ x ∈ A, y ∈ B`; `∀ (x, y) ∈ R` over a relation keeps the pair (Language.md 8.18, B3)
        let mut pair: Option<(Vec<String>, ExprAst)> = None;
        loop {
            if self.at(&TokenKind::LParen) {
                self.advance();
                let mut names = vec![self.expect_ident("expected the variables of the pair, as in `∀ (x, y) ∈ A × B: P`").unwrap_or_default()];
                while self.eat(&TokenKind::Comma) {
                    names.push(self.expect_ident("expected a variable of the pair").unwrap_or_default());
                }
                self.expect(&TokenKind::RParen, "expected `)` after the variables of the pair");
                if !self.eat(&TokenKind::Elem) {
                    self.expect(&TokenKind::In, "expected `∈` after the pair, as in `∀ (x, y) ∈ A × B: P`");
                }
                let set = self.parse_expr(9);
                let mut factors = Vec::new();
                cross_factors(&set, &mut factors);
                if factors.len() == names.len() {
                    bound.extend(names.into_iter().zip(factors));
                } else {
                    pair = Some((names, set));
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
                continue;
            }
            let mut names = vec![self.expect_ident("expected the variable of the quantifier, as in `∀ x ∈ A: P`").unwrap_or_default()];
            while self.eat(&TokenKind::Comma) {
                names.push(self.expect_ident("expected a variable of the quantifier").unwrap_or_default());
            }
            if !self.eat(&TokenKind::Elem) {
                self.expect(&TokenKind::In, "expected `∈` after the variable of the quantifier, as in `∀ x ∈ A: P`");
            }
            let set = self.parse_expr(9);
            bound.extend(names.into_iter().map(|n| (n, set.clone())));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::Colon, "expected `:` before the body of the quantifier, as in `∀ x ∈ A: P`");
        let mut body = self.parse_expr(0);
        if let Some((tuple, set)) = pair {
            // the pair over a relation, the variables bound before it outside it
            body = ExprAst::BigOp {
                op,
                var: tuple[0].clone(),
                tuple,
                summed: Vec::new(),
                set: Box::new(set),
                body: Box::new(body),
                span: sp,
            };
            if op == BigOpKind::ExistsOne && !bound.is_empty() {
                self.diags.push(Diagnostic::new(
                    codes::QUANTIFIER,
                    self.file,
                    sp,
                    text!("`∃!` of a pair over a relation is written alone, as in `∃! (x, y) ∈ R: P`"),
                ));
            }
        }
        // `∃! x, y ∈ A` is one pair, not one x with one y: the count of the pairs where P holds is 1 (Language.md 8.18,
        // B3); `∃! x ∈ A: ∃! y ∈ A: P`, written nested, is nested
        if op == BigOpKind::ExistsOne && bound.len() > 1 {
            let mut count = ExprAst::Call {
                callee: "𝟙".into(),
                subscript: None,
                data_args: vec![CallArg { name: None, value: body, span: sp }],
                role_args: Vec::new(),
                span: sp,
            };
            for (var, set) in bound.into_iter().rev() {
                count = ExprAst::BigOp {
                    op: BigOpKind::Sum,
                    var,
                    tuple: Vec::new(),
                    summed: Vec::new(),
                    set: Box::new(set),
                    body: Box::new(count),
                    span: sp,
                };
            }
            let one = ExprAst::Number { value: 1.0, unit: None, span: sp };
            return ExprAst::Binary { op: BinOp::Eq, left: Box::new(count), right: Box::new(one), span: sp };
        }
        for (var, set) in bound.into_iter().rev() {
            body = ExprAst::BigOp { op, var, tuple: Vec::new(), summed: Vec::new(), set: Box::new(set), body: Box::new(body), span: sp };
        }
        body
    }

    fn parse_set_lit(&mut self) -> ExprAst {
        if let Some(e) = self.product_comprehension() {
            return e;
        }
        let sp = self.advance().span; // {
        let mut items = Vec::new();
        // `{x ∈ A | P(x)}` and `{x ∈ A : P(x)}`: a set by comprehension (Language.md 8.18, B2); the domain is read
        // with the bars closed, so that `|` ends it
        if let TokenKind::Ident(x) = self.peek().kind.clone()
            && self.peek_n(1).is_some_and(|t| matches!(t.kind, TokenKind::Elem | TokenKind::In))
        {
            let at = self.advance().span;
            self.advance();
            self.bars += 1;
            let domain = self.parse_expr(0);
            self.bars -= 1;
            let var = ExprAst::Ident { name: x, span: at };
            if self.eat(&TokenKind::Pipe) {
                let condition = self.parse_expr(0);
                self.expect(&TokenKind::RBrace, "expected `}` after the condition of the set");
                return call_of(crate::forms::COMPREHENSION, vec![var, domain, condition], sp);
            }
            if self.eat(&TokenKind::Colon) {
                let condition = self.parse_expr(0);
                self.expect(&TokenKind::RBrace, "expected `}` after the condition of the set");
                return call_of(crate::forms::PART, vec![var, domain, condition], sp);
            }
            items.push(ExprAst::Binary { op: BinOp::In, left: Box::new(var), right: Box::new(domain), span: at });
            self.eat(&TokenKind::Comma);
        }
        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
            items.push(self.parse_expr(0));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        // `{(x, y) ∈ ∂Ω : x = 0}`: a part of a boundary (Language.md 8.15)
        if let [ExprAst::Binary { op: BinOp::In, left, right, .. }] = items.as_slice()
            && self.at(&TokenKind::Colon)
        {
            let (point, region) = ((**left).clone(), (**right).clone());
            self.advance();
            let condition = self.parse_expr(0);
            self.expect(&TokenKind::RBrace, "expected `}` after the condition of a part of the boundary");
            return call_of(crate::forms::PART, vec![point, region, condition], sp);
        }
        self.eat(&TokenKind::RBrace);
        ExprAst::SetLit { items, span: sp }
    }

    /// Whether the last token is a number with `ⅈ` against it, as in `3ⅈ`.
    fn imaginary_unit_follows(&self) -> bool {
        let (Some(last), next) = (self.pos.checked_sub(1).and_then(|p| self.tokens.get(p)), self.peek()) else { return false };
        let TokenKind::Number(_, raw) = &last.kind else { return false };
        matches!(&next.kind, TokenKind::Ident(n) if n == "ⅈ" || n == "im")
            && next.span == Span::new(last.span.line, last.span.col + raw.chars().count() as u32)
    }

    fn parse_matrix_lit(&mut self) -> ExprAst {
        let sp = self.advance().span; // [
        let mut rows = Vec::new();
        let mut current = Vec::new();
        while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
            if matches!(self.peek().kind, TokenKind::Semicolon | TokenKind::Newline) {
                self.advance();
                if !current.is_empty() {
                    rows.push(std::mem::take(&mut current));
                }
                continue;
            }
            let before = self.pos;
            // an element is a prefix expression: in `1 −4 1` the minus is the sign of 4
            let start = self.peek().span;
            let mut element = self.parse_expr(13);
            if self.imaginary_unit_follows() {
                let unit = self.parse_prefix();
                element = ExprAst::Binary { op: BinOp::Mul, left: Box::new(element), right: Box::new(unit), span: start };
            }
            current.push(element);
            if self.pos == before {
                self.advance();
            }
        }
        if !current.is_empty() {
            rows.push(current);
        }
        if let Some(row) = rows.iter().position(|r| r.len() != rows[0].len()) {
            self.diags.push(Diagnostic::new(
                codes::SHAPE_MISMATCH,
                self.file,
                sp,
                text!(
                    "row ${row} of the matrix has ${given} elements and the first has ${want}: a space separates two elements, and a sum stands in parentheses",
                    row = row + 1,
                    given = rows[row].len(),
                    want = rows[0].len()
                ),
            ));
        }
        self.eat(&TokenKind::RBracket);
        ExprAst::MatrixLit { rows, span: sp }
    }

    /// Pratt parser implementing Appendix A precedences.
    fn parse_expr(&mut self, min_bp: u8) -> ExprAst {
        let mut lhs = self.parse_prefix();
        loop {
            // Postfix operators: ᵀ, ⁻¹, †, !, [idx]
            match &self.peek().kind {
                TokenKind::Transpose | TokenKind::Prime => {
                    let sp = self.advance().span;
                    lhs = ExprAst::Postfix {
                        op: PostfixOp::Transpose,
                        expr: Box::new(lhs),
                        span: sp,
                    };
                    continue;
                }
                TokenKind::Adjoint => {
                    let sp = self.advance().span;
                    lhs = ExprAst::Postfix {
                        op: PostfixOp::Adjoint,
                        expr: Box::new(lhs),
                        span: sp,
                    };
                    continue;
                }
                TokenKind::Inverse => {
                    let sp = self.advance().span;
                    lhs = ExprAst::Postfix {
                        op: PostfixOp::Inverse,
                        expr: Box::new(lhs),
                        span: sp,
                    };
                    continue;
                }
                TokenKind::Closure | TokenKind::ReflexiveClosure => {
                    let op = match self.peek().kind {
                        TokenKind::Closure => PostfixOp::Closure,
                        _ => PostfixOp::ReflexiveClosure,
                    };
                    let sp = self.advance().span;
                    lhs = ExprAst::Postfix { op, expr: Box::new(lhs), span: sp };
                    continue;
                }
                TokenKind::PseudoInv => {
                    let sp = self.advance().span;
                    lhs = ExprAst::Postfix {
                        op: PostfixOp::PseudoInv,
                        expr: Box::new(lhs),
                        span: sp,
                    };
                    continue;
                }
                TokenKind::Bang => {
                    let sp = self.advance().span;
                    lhs = ExprAst::Postfix {
                        op: PostfixOp::Factorial,
                        expr: Box::new(lhs),
                        span: sp,
                    };
                    continue;
                }
                TokenKind::LBracket => {
                    let sp = self.advance().span;
                    let forms = std::mem::take(&mut self.forms);
                    let mut indices = Vec::new();
                    while !matches!(self.peek().kind, TokenKind::RBracket | TokenKind::Eof) {
                        // `:` alone, the whole axis of a tensor slice
                        if matches!(self.peek().kind, TokenKind::Colon) {
                            let colon = self.advance().span;
                            indices.push(IndexSlice {
                                start: ExprAst::Number {
                                    value: 1.0,
                                    unit: None,
                                    span: colon,
                                },
                                end: None,
                                whole: true,
                            });
                        } else {
                            let start = self.parse_expr(0);
                            let end = if self.eat(&TokenKind::Colon) {
                                Some(self.parse_expr(0))
                            } else {
                                None
                            };
                            indices.push(IndexSlice {
                                start,
                                end,
                                whole: false,
                            });
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.eat(&TokenKind::RBracket);
                    self.forms = forms;
                    lhs = ExprAst::Index {
                        target: Box::new(lhs),
                        indices,
                        span: sp,
                    };
                    continue;
                }
                _ => {}
            }

            // `S ⊆ T`, `S ⊂ T` between sets (Language.md 8.18, B2), relations as `=`
            if (self.at(&TokenKind::Subset) || self.at(&TokenKind::ProperSubset) || self.at_word(0, "subset")) && 7 >= min_bp {
                let proper = self.at(&TokenKind::ProperSubset);
                let sp = self.advance().span;
                let right = self.parse_expr(8);
                let callee = if proper { crate::forms::PROPER_SUBSET } else { crate::forms::SUBSET_EQ };
                lhs = call_of(callee, vec![lhs, right], sp);
                continue;
            }
            // `a mod n`, the remainder with the sign of n
            if matches!(&self.peek().kind, TokenKind::Ident(w) if w == "mod") && 11 >= min_bp {
                let sp = self.advance().span;
                let n = self.parse_expr(12);
                lhs = call_of("remainder", vec![lhs, n], sp);
                continue;
            }
            // `A : B` under an integral over a region (Language.md 8.15)
            if self.forms > 0 && self.at(&TokenKind::Colon) && 11 >= min_bp {
                let sp = self.advance().span;
                let right = self.parse_expr(12);
                lhs = call_of(crate::forms::DOUBLE_DOT, vec![lhs, right], sp);
                continue;
            }
            // Infix / juxtaposition
            let Some((op, l_bp, r_bp, consume)) = self.infix_op() else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            let sp = self.peek().span;
            if consume {
                self.advance();
            }
            // `S × [0, H]`: a domain of the plane along a height (Language.md 8.15)
            let rhs = match op == BinOp::Cross && self.at(&TokenKind::LBracket) && self.looks_like_interval() {
                true => self.parse_interval_expr_single(),
                false => self.parse_expr(r_bp),
            };
            lhs = ExprAst::Binary {
                op,
                left: Box::new(lhs),
                right: Box::new(rhs),
                span: sp,
            };
        }
        lhs
    }

    /// Whether `at t =` is here, which ends the relation before it.
    fn at_a_time(&self) -> bool {
        let word = |n: usize, w: &str| self.peek_n(n).is_some_and(|t| matches!(&t.kind, TokenKind::Ident(i) if i == w));
        word(0, "at") && word(1, "t") && self.peek_n(2).is_some_and(|t| t.kind == TokenKind::Eq)
    }

    fn infix_op(&self) -> Option<(BinOp, u8, u8, bool)> {
        if self.at_a_time() {
            return None;
        }
        let op = match &self.peek().kind {
            TokenKind::Or => (BinOp::Or, 1, 2, true),
            TokenKind::And => (BinOp::And, 3, 4, true),
            TokenKind::Eq => (BinOp::Eq, 7, 8, true),
            TokenKind::Le => (BinOp::Le, 7, 8, true),
            TokenKind::Ge => (BinOp::Ge, 7, 8, true),
            TokenKind::PsdGe => (BinOp::PsdGe, 7, 8, true),
            TokenKind::PsdLe => (BinOp::PsdLe, 7, 8, true),
            TokenKind::Elem => (BinOp::In, 7, 8, true),
            TokenKind::NotElem => (BinOp::NotIn, 7, 8, true),
            TokenKind::Lt => (BinOp::Lt, 7, 8, true),
            TokenKind::Gt => (BinOp::Gt, 7, 8, true),
            TokenKind::Ne => (BinOp::Ne, 7, 8, true),
            TokenKind::Plus => (BinOp::Add, 9, 10, true),
            TokenKind::Minus => (BinOp::Sub, 9, 10, true),
            TokenKind::Union => (BinOp::Union, 9, 10, true),
            TokenKind::SetDiff => (BinOp::SetDiff, 9, 10, true),
            TokenKind::Star => (BinOp::Mul, 11, 12, true),
            TokenKind::Slash => (BinOp::Div, 11, 12, true),
            TokenKind::Backslash => (BinOp::Solve, 11, 12, true),
            TokenKind::Dot => (BinOp::Dot, 11, 12, true),
            TokenKind::Cross => (BinOp::Cross, 11, 12, true),
            TokenKind::Outer => (BinOp::Outer, 11, 12, true),
            TokenKind::Hadamard => (BinOp::Hadamard, 11, 12, true),
            TokenKind::Conv => (BinOp::Conv, 11, 12, true),
            TokenKind::Inter => (BinOp::Inter, 11, 12, true),
            TokenKind::Compose => (BinOp::Compose, 11, 12, true),
            TokenKind::Caret => (BinOp::Pow, 15, 14, true), // right-associative
            // the measure that ends the integrand of `∫_Ω` (Language.md 8.15)
            TokenKind::Ident(_) if self.measure == Some(self.pos) => return None,
            // Juxtaposition multiplication: `3x`, `A B`, `ωₙ √(1 − ζ²)`, `e^{...} cos(...)`
            TokenKind::Ident(s) if self.integrands > 0 && self.is_differential(s) => return None,
            // `such that` ends the unknowns of `find` (Language.md 8.5)
            TokenKind::Ident(s) if s == "such" && self.at_word(1, "that") => return None,
            TokenKind::Ident(_)
            | TokenKind::LParen
            | TokenKind::Sqrt
            | TokenKind::Sum
            | TokenKind::Prod
            | TokenKind::Integral
            | TokenKind::Nabla
            | TokenKind::Partial => (BinOp::Mul, 11, 12, false),
            // `1/2 |x|`, `λ ‖w‖` (Language.md 2.5)
            TokenKind::Pipe if self.bars == 0 => (BinOp::Mul, 11, 12, false),
            TokenKind::NormBar if self.norms == 0 => (BinOp::Mul, 11, 12, false),
            _ => return None,
        };
        Some(op)
    }

    /// What `read` reads inside brackets, where the bars around them do not close.
    fn bracketed<R>(&mut self, read: impl FnOnce(&mut Self) -> R) -> R {
        let around = (std::mem::take(&mut self.bars), std::mem::take(&mut self.norms));
        let out = read(self);
        (self.bars, self.norms) = around;
        out
    }

    /// The limits after `Σ_{k = `, as the interval of the whole numbers of the sum (Language.md 8.13).
    fn parse_sum_limits(&mut self, sp: Span) -> ExprAst {
        let mut low = self.parse_expr(0);
        if self.eat(&TokenKind::Comma) {
            self.excluded = Some(self.parse_expr(0));
        }
        self.expect(&TokenKind::RBrace, "expected `}` after the lower limit of the sum");
        // `^T` is a transpose elsewhere
        let mut high = if self.at(&TokenKind::Transpose) {
            let span = self.advance().span;
            ExprAst::Ident { name: "T".into(), span }
        } else {
            self.expect(&TokenKind::Caret, "expected `^` and the upper limit after the lower limit");
            self.parse_limit()
        };
        for limit in [&mut low, &mut high] {
            if let ExprAst::Ident { name, span } = limit
                && name.ends_with('∞')
            {
                let span = *span;
                self.diags.push(Diagnostic::new(
                    codes::INTEGRAL,
                    self.file,
                    span,
                    text!("a sum has a finite number of terms: write the last one in place of `∞`, and judge the rest"),
                ));
                *limit = ExprAst::Number { value: 0.0, unit: None, span };
            }
        }
        ExprAst::Interval { low: Box::new(low), high: Box::new(high), low_closed: true, high_closed: true, span: sp }
    }

    /// Whether the subscript in braces that begins here is computed: `x_{k+1}`, not `x_{ij}` or `x_{-1,1}`.
    fn computed_subscript(&self) -> bool {
        let mut first = true;
        for t in (2..).map_while(|n| self.peek_n(n)) {
            match t.kind {
                TokenKind::RBrace | TokenKind::Newline | TokenKind::Eof => return false,
                TokenKind::Plus => return true,
                TokenKind::Minus if !first => return true,
                _ => {}
            }
            // a sign begins an element of `_{−1,1}`
            first = t.kind == TokenKind::Comma;
        }
        false
    }

    /// A limit of an integral: `0`, `T`, `{e}`, or the infinity `∞`, `+∞`, `−∞` (`inf`, `-inf`), the names `+∞` and
    /// `−∞` (Language.md 8.12).
    fn parse_limit(&mut self) -> ExprAst {
        let braces = self.eat(&TokenKind::LBrace);
        let sp = self.peek().span;
        let sign = matches!(self.peek().kind, TokenKind::Plus | TokenKind::Minus) as usize;
        let infinite = matches!(self.peek_n(sign).map(|t| &t.kind), Some(TokenKind::Ident(s)) if s == "∞" || s == "inf");
        let limit = if infinite {
            let name = if self.at(&TokenKind::Minus) { "−∞" } else { "+∞" };
            (0..=sign).for_each(|_| {
                self.advance();
            });
            ExprAst::Ident {
                name: name.into(),
                span: sp,
            }
        } else if braces {
            self.parse_expr(0)
        } else if let TokenKind::Number(value, _) = self.peek().kind {
            // without a unit: in `∫_0^2 m dm` the word after the limit is the integrand
            self.advance();
            ExprAst::Number {
                value,
                unit: None,
                span: sp,
            }
        } else {
            self.parse_expr(16)
        };
        if braces {
            self.expect(&TokenKind::RBrace, "expected `}` after the limit of the integral");
        }
        limit
    }

    /// `∫_a^b e dt; tol = …`: the call `integral(e, t, a, b; tol = …)` (Language.md 8.12).
    fn parse_integral(&mut self, sp: Span) -> ExprAst {
        self.advance();
        if let Some(region) = self.eat_region() {
            return self.parse_integral_over(region, sp);
        }
        let limits = if self.eat(&TokenKind::Underscore) {
            let lower = self.parse_limit();
            self.expect(&TokenKind::Caret, "expected `^` and the upper limit after the lower limit");
            Some((lower, self.parse_limit()))
        } else {
            self.diags.push(Diagnostic::new(
                codes::INTEGRAL,
                self.file,
                sp,
                text!("an integral without limits: only definite integrals are computed, `∫_a^b … dx`"),
            ));
            None
        };
        self.integrands += 1;
        let mut body = self.parse_expr(0);
        let var = match &self.peek().kind {
            TokenKind::Ident(s) if self.is_differential(s) => {
                let v: String = s.chars().skip(1).collect();
                let vsp = self.advance().span;
                self.integrands -= 1;
                ExprAst::Ident { name: v, span: vsp }
            }
            _ => {
                self.integrands -= 1;
                self.diags.push(Diagnostic::new(
                    codes::SYNTAX_ERROR,
                    self.file,
                    self.peek().span,
                    "expected the differential of the integral, such as `dt`",
                ));
                return body;
            }
        };
        let Some((lower, upper)) = limits else { return body };
        // `; tol = …, subdivisions = …`: these names only, so that `;` keeps its meaning around the integral
        let mut options = Vec::new();
        while self.at(&if options.is_empty() { TokenKind::Semicolon } else { TokenKind::Comma })
            && matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::Ident(s)) if INTEGRAL_OPTIONS.contains(&s.as_str()))
            && self.peek_n(2).is_some_and(|t| t.kind == TokenKind::Eq)
        {
            self.advance();
            let span = self.peek().span;
            let name = self.expect_ident("expected arg name");
            self.advance();
            options.push(CallArg {
                name,
                value: self.parse_expr(0),
                span,
            });
        }
        pass_options(&mut body, &options);
        let arg = |value: ExprAst| CallArg {
            name: None,
            value,
            span: sp,
        };
        ExprAst::Call {
            callee: "integral".to_string(),
            subscript: None,
            data_args: vec![arg(body), arg(var), arg(lower), arg(upper)],
            role_args: options,
            span: sp,
        }
    }

    /// `_Ω`, `_Γ_N`, `_∂Ω`, `_{∂Ω}` after an `∫`, without an upper limit: the region of the integral (Language.md 8.15).
    fn eat_region(&mut self) -> Option<ExprAst> {
        let kind = |n: usize| self.peek_n(n).map(|t| &t.kind);
        if kind(0) != Some(&TokenKind::Underscore) {
            return None;
        }
        let braces = usize::from(kind(1) == Some(&TokenKind::LBrace));
        let boundary = usize::from(kind(1 + braces) == Some(&TokenKind::Partial));
        let end = 2 + braces + boundary;
        if !matches!(kind(1 + braces + boundary), Some(TokenKind::Ident(_)))
            || braces == 1 && kind(end) != Some(&TokenKind::RBrace)
            || matches!(kind(end + braces), Some(TokenKind::Caret | TokenKind::Transpose))
        {
            return None;
        }
        (0..=braces).for_each(|_| {
            self.advance();
        });
        let span = self.peek().span;
        let name = self.expect_ident("expected the region of the integral")?;
        (0..braces).for_each(|_| {
            self.advance();
        });
        Some(ExprAst::Ident { name, span })
    }

    /// The integrand of `∫_Ω`: up to its measure when there is one, sums included; else a product.
    fn parse_integral_over(&mut self, region: ExprAst, sp: Span) -> ExprAst {
        let mut depth = 0i32;
        let measure = (0..).map_while(|n| self.peek_n(n).map(|t| (n, &t.kind))).find_map(|(n, k)| {
            match k {
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => depth -= 1,
                _ => {}
            }
            match k {
                TokenKind::Newline | TokenKind::Eof | TokenKind::Eq | TokenKind::Integral | TokenKind::Forall => Some(None),
                _ if depth < 0 => Some(None),
                TokenKind::Ident(w) if depth == 0 && n > 0 && MEASURES.contains(&w.as_str()) => Some(Some(self.pos + n)),
                _ => None,
            }
        });
        let around = std::mem::replace(&mut self.measure, measure.flatten());
        self.forms += 1;
        let body = self.parse_expr(if self.measure.is_some() { 0 } else { 11 });
        self.forms -= 1;
        if self.measure == Some(self.pos) {
            self.advance();
        }
        self.measure = around;
        call_of(crate::forms::OVER, vec![body, region], sp)
    }

    /// The arguments of a call after its `(`, to its `)`: the data ones, then the roles and parameters after `;`.
    fn parse_call_args(&mut self) -> (Vec<CallArg>, Vec<CallArg>) {
        self.bracketed(Self::parse_call_args_inside)
    }

    fn parse_call_args_inside(&mut self) -> (Vec<CallArg>, Vec<CallArg>) {
        let mut data_args = Vec::new();
        let mut role_args = Vec::new();
        let mut in_roles = false;
        while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
            let asp = self.peek().span;
            let arg = if matches!(self.peek().kind, TokenKind::Ident(_))
                && self.peek_n(1).is_some_and(|t| t.kind == TokenKind::Eq)
            {
                let aname = self.expect_ident("expected arg name");
                self.eat(&TokenKind::Eq);
                let val = self.parse_expr(0);
                CallArg {
                    name: aname,
                    value: val,
                    span: asp,
                }
            } else {
                CallArg {
                    name: None,
                    value: self.parse_expr(0),
                    span: asp,
                }
            };
            if in_roles {
                role_args.push(arg);
            } else {
                data_args.push(arg);
            }
            if self.eat(&TokenKind::Semicolon) {
                in_roles = true;
            } else if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.eat(&TokenKind::RParen);
        (data_args, role_args)
    }

    /// After `∂`: `∂f/∂x`, `∂²f/∂x²`, `∂²f/∂x∂y`, the call `partial(f, x, …)` with one variable per order, which
    /// `derivative::resolve` reads (Language.md 8.11).
    fn parse_partial(&mut self, sp: Span) -> ExprAst {
        self.advance();
        let order = self.eat_superscript().unwrap_or(1);
        // `∂Ω` alone, the boundary of a domain
        if order == 1
            && let TokenKind::Ident(domain) = &self.peek().kind
            && domain.chars().next().is_some_and(char::is_uppercase)
            && self.peek_n(1).is_none_or(|t| !matches!(t.kind, TokenKind::Slash | TokenKind::LParen | TokenKind::Caret))
        {
            let name = format!("∂{domain}");
            self.advance();
            return ExprAst::Ident { name, span: sp };
        }
        let mut args = vec![self.parse_expr(13)];
        if self.eat(&TokenKind::Slash) {
            while args.len() <= order && self.eat(&TokenKind::Partial) {
                let vsp = self.peek().span;
                let name = self
                    .expect_ident("expected differentiation variable")
                    .unwrap_or_default();
                let times = if order > 1 { self.eat_superscript().unwrap_or(1) } else { 1 };
                // an order without meaning is refused later, not built
                args.extend((0..times.min(1000)).map(|_| ExprAst::Ident {
                    name: name.clone(),
                    span: vsp,
                }));
            }
        }
        if args.len() != order + 1 {
            self.diags.push(Diagnostic::new(
                codes::FUNCTION,
                self.file,
                sp,
                text!(
                    "a derivative of order ${above} above the line and ${below} below it: write `∂f/∂x`, `∂²f/∂x²` or `∂²f/∂x∂y`",
                    above = order,
                    below = args.len() - 1
                ),
            ));
        }
        call_of("partial", args, sp)
    }

    /// `²` and the like: a whole number after a `^` of the lexer.
    fn eat_superscript(&mut self) -> Option<usize> {
        if self.peek().kind != TokenKind::Caret {
            return None;
        }
        match self.peek_n(1).map(|t| &t.kind) {
            Some(TokenKind::Number(v, _)) if v.fract() == 0.0 && *v > 0.0 => {
                let k = *v as usize;
                self.advance();
                self.advance();
                Some(k)
            }
            _ => None,
        }
    }

    fn parse_prefix(&mut self) -> ExprAst {
        let sp = self.peek().span;
        let kind = match self.peek().kind.clone() {
            // `where(c, a, b)` is a function (Language.md 8.4); the word alone opens the values of a model
            TokenKind::Where if matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::LParen)) => {
                TokenKind::Ident("where".into())
            }
            k => k,
        };
        match kind {
            TokenKind::Minus => {
                self.advance();
                let expr = self.parse_expr(13);
                ExprAst::Unary {
                    op: UnOp::Neg,
                    expr: Box::new(expr),
                    span: sp,
                }
            }
            TokenKind::Not => {
                self.advance();
                let expr = self.parse_expr(5);
                ExprAst::Unary {
                    op: UnOp::Not,
                    expr: Box::new(expr),
                    span: sp,
                }
            }
            TokenKind::Nabla => {
                self.advance();
                if self.eat(&TokenKind::Dot) {
                    let expr = self.parse_expr(13);
                    ExprAst::Call {
                        callee: "div".to_string(),
                        subscript: None,
                        data_args: vec![CallArg {
                            name: None,
                            value: expr,
                            span: sp,
                        }],
                        role_args: Vec::new(),
                        span: sp,
                    }
                } else if self.eat(&TokenKind::Caret) {
                    // ∇²u
                    self.advance(); // 2
                    let expr = self.parse_expr(13);
                    ExprAst::Unary {
                        op: UnOp::Laplacian,
                        expr: Box::new(expr),
                        span: sp,
                    }
                } else {
                    let expr = self.parse_expr(13);
                    ExprAst::Unary {
                        op: UnOp::Nabla,
                        expr: Box::new(expr),
                        span: sp,
                    }
                }
            }
            TokenKind::Partial => {
                self.parse_partial(sp)
            }
            TokenKind::Sqrt => {
                self.advance();
                let expr = self.parse_prefix();
                ExprAst::Sqrt {
                    expr: Box::new(expr),
                    span: sp,
                }
            }
            TokenKind::NormBar => {
                self.advance();
                self.norms += 1;
                let expr = self.parse_expr(0);
                self.norms -= 1;
                self.eat(&TokenKind::NormBar);
                let kind = if self.eat(&TokenKind::Underscore) {
                    if let TokenKind::Number(_, raw) = &self.peek().kind {
                        let raw = raw.clone();
                        self.advance();
                        Some(raw)
                    } else {
                        self.expect_ident("expected norm subscript")
                    }
                } else {
                    None
                };
                ExprAst::Norm {
                    expr: Box::new(expr),
                    kind,
                    span: sp,
                }
            }
            TokenKind::Pipe => {
                self.advance();
                self.bars += 1;
                let expr = self.parse_expr(0);
                self.bars -= 1;
                self.eat(&TokenKind::Pipe);
                ExprAst::Abs {
                    expr: Box::new(expr),
                    span: sp,
                }
            }
            TokenKind::If => {
                self.advance();
                let cond = self.parse_expr(0);
                self.eat(&TokenKind::Then);
                let then_branch = self.parse_expr(0);
                self.eat(&TokenKind::Else);
                let else_branch = self.parse_expr(0);
                ExprAst::If {
                    cond: Box::new(cond),
                    then_branch: Box::new(then_branch),
                    else_branch: Box::new(else_branch),
                    span: sp,
                }
            }
            // `∀ x ∈ A: P`, `∃ x, y ∈ A, z ∈ B: P`, `∃! x ∈ A: P`: a boolean, one BigOp per bound variable (8.18)
            TokenKind::Forall | TokenKind::Exists => self.parse_quantifier(sp),
            TokenKind::Sum | TokenKind::Prod => {
                let op = if self.advance().kind == TokenKind::Sum {
                    BigOpKind::Sum
                } else {
                    BigOpKind::Prod
                };
                if self.eat(&TokenKind::Underscore) {
                    let braces = self.eat(&TokenKind::LBrace);
                    // `i ∈ I`, `(i, j) ∈ E` or `j, k : (i, j, k) ∈ E` (Language.md 8.10)
                    let mut names = Vec::new();
                    if !self.at(&TokenKind::LParen) {
                        names.push(self.expect_ident("expected summation index").unwrap_or_default());
                        while self.eat(&TokenKind::Comma) {
                            names.push(self.expect_ident("expected summation index").unwrap_or_default());
                        }
                    }
                    let by_tuple = names.is_empty() || names.len() > 1 || self.at(&TokenKind::Colon);
                    let (var, tuple, summed) = if by_tuple {
                        if !names.is_empty() {
                            self.expect(&TokenKind::Colon, "expected `:` after the summed indices, as in `Σ_{j, k : (i, j, k) ∈ E}`");
                        }
                        (String::new(), self.parse_index_tuple(), names)
                    } else {
                        (names.remove(0), Vec::new(), Vec::new())
                    };
                    // `Σ_i p_i`: over all the positions of what `i` indexes, found by `notation::unfold`
                    let outer = self.excluded.take();
                    // `Σ_{j≠i}`: over all the positions but one
                    if !by_tuple && braces && self.at(&TokenKind::Ne) {
                        let at = self.advance().span;
                        let other = self.parse_expr(0);
                        let var = ExprAst::Ident { name: var.clone(), span: at };
                        self.excluded = Some(ExprAst::Binary { op: BinOp::Ne, left: Box::new(var), right: Box::new(other), span: at });
                    }
                    let set = if !by_tuple && !matches!(self.peek().kind, TokenKind::Elem | TokenKind::In | TokenKind::Eq) {
                        if braces {
                            self.expect(&TokenKind::RBrace, "expected `∈`, `=` or `}` after the index of the sum");
                        }
                        ExprAst::Ident { name: String::new(), span: sp }
                    } else if tuple.is_empty() && self.eat(&TokenKind::Eq) {
                        self.parse_sum_limits(sp)
                    } else {
                        if !self.eat(&TokenKind::Elem) {
                            self.eat(&TokenKind::In);
                        }
                        let set = self.parse_expr(0);
                        self.eat(&TokenKind::RBrace);
                        set
                    };
                    let excluded = std::mem::replace(&mut self.excluded, outer);
                    let mut body = self.parse_expr(11);
                    if let Some(condition) = excluded {
                        let neutral = ExprAst::Number { value: if op == BigOpKind::Sum { 0.0 } else { 1.0 }, unit: None, span: sp };
                        body = call_of("where", vec![condition, body, neutral], sp);
                    }
                    ExprAst::BigOp {
                        op,
                        var,
                        tuple,
                        summed,
                        set: Box::new(set),
                        body: Box::new(body),
                        span: sp,
                    }
                } else {
                    ExprAst::Ident {
                        name: if op == BigOpKind::Sum { "Σ" } else { "Π" }.to_string(),
                        span: sp,
                    }
                }
            }
            TokenKind::Integral => self.parse_integral(sp),
            TokenKind::Number(v, _) => {
                self.advance();
                let unit = self.try_parse_unit();
                ExprAst::Number {
                    value: v,
                    unit,
                    span: sp,
                }
            }
            TokenKind::StringLit(s) => {
                self.advance();
                ExprAst::StringLit { value: s, span: sp }
            }
            TokenKind::LBracket => self.bracketed(Self::parse_matrix_lit),
            TokenKind::LBrace => self.parse_set_lit(),
            // `max(x)`, `min(a, b, …)` in an expression; `max_` and `min_` begin the objective (Language.md 8.4)
            // `max{f(x) : 0 ≤ x ≤ 1}`, `sup{…}`: over an interval or the members of a set (Language.md 2.5)
            TokenKind::Max | TokenKind::Min if self.peek_n(1).is_some_and(|t| t.kind == TokenKind::LBrace) => {
                let largest = self.advance().kind == TokenKind::Max;
                self.parse_extremum(largest, sp)
            }
            TokenKind::Ident(ref w)
                if matches!(w.as_str(), "sup" | "inf") && self.peek_n(1).is_some_and(|t| t.kind == TokenKind::LBrace) =>
            {
                let largest = w == "sup";
                self.advance();
                self.parse_extremum(largest, sp)
            }
            // `max_i e`: the largest of `e` for each i, as `Σ_i e` (Language.md 2.5)
            TokenKind::Ident(ref w)
                if let Some((which, var)) = w.split_once('_')
                    && matches!(which, "max" | "min")
                    && var.chars().count() == 1
                    && var.chars().all(char::is_alphabetic)
                    && self.peek_n(1).is_some_and(|t| {
                        matches!(
                            t.kind,
                            TokenKind::Ident(_)
                                | TokenKind::Number(..)
                                | TokenKind::LParen
                                | TokenKind::Pipe
                                | TokenKind::NormBar
                                | TokenKind::Sum
                                | TokenKind::Prod
                                | TokenKind::Sqrt
                        )
                    }) =>
            {
                let (callee, var) = (format!("range_{which}"), var.to_string());
                self.advance();
                let body = self.parse_expr(11);
                call_of(&callee, vec![body, ExprAst::Ident { name: var, span: sp }], sp)
            }
            TokenKind::Max | TokenKind::Min if self.peek_n(1).is_some_and(|t| t.kind == TokenKind::LParen) => {
                let callee = if self.advance().kind == TokenKind::Max { "max" } else { "min" };
                self.advance();
                // `max(x; dim = k)`: the parameters of a reduction after `;` (Language.md 8.4, 2-bis c)
                let (data_args, role_args) = self.parse_call_args();
                ExprAst::Call {
                    callee: callee.to_string(),
                    subscript: None,
                    data_args,
                    role_args,
                    span: sp,
                }
            }
            // `()`: an ordered set without members (Language.md 11.10, 4b)
            TokenKind::LParen if matches!(self.peek_n(1).map(|t| &t.kind), Some(TokenKind::RParen)) => {
                self.advance();
                self.advance();
                ExprAst::Tuple { items: Vec::new(), span: sp }
            }
            TokenKind::LParen => {
                self.advance();
                let around = (std::mem::take(&mut self.bars), std::mem::take(&mut self.norms));
                let first = self.parse_expr(0);
                let out = if self.eat(&TokenKind::Comma) {
                    let mut items = vec![first];
                    while !matches!(self.peek().kind, TokenKind::RParen | TokenKind::Eof) {
                        items.push(self.parse_expr(0));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.eat(&TokenKind::RParen);
                    ExprAst::Tuple { items, span: sp }
                } else {
                    self.eat(&TokenKind::RParen);
                    first
                };
                (self.bars, self.norms) = around;
                out
            }
            // `⟨u, v⟩`, the scalar product
            TokenKind::Ident(name) if name == "⟨" => {
                self.advance();
                self.expect(&TokenKind::LParen, "expected `⟨u, v⟩`");
                let (args, _) = self.parse_call_args();
                let values: Vec<ExprAst> = args.into_iter().map(|a| a.value).collect();
                let Ok([left, right]) = <[ExprAst; 2]>::try_from(values) else {
                    self.diags.push(Diagnostic::new(codes::SYNTAX_ERROR, self.file, sp, text!("a scalar product is written `⟨u, v⟩`")));
                    return ExprAst::Number { value: 0.0, unit: None, span: sp };
                };
                ExprAst::Binary { op: BinOp::Dot, left: Box::new(left), right: Box::new(right), span: sp }
            }
            // ∛x = sgn(x) |x|^{1/3}, real also for x < 0
            TokenKind::Ident(name) if name == "∛" => {
                self.advance();
                let x = self.parse_prefix();
                let third = ExprAst::Number { value: 1.0 / 3.0, unit: None, span: sp };
                let size = ExprAst::Abs { expr: Box::new(x.clone()), span: sp };
                let root = ExprAst::Binary { op: BinOp::Pow, left: Box::new(size), right: Box::new(third), span: sp };
                ExprAst::Binary {
                    op: BinOp::Hadamard,
                    left: Box::new(call_of("sign", vec![x], sp)),
                    right: Box::new(root),
                    span: sp,
                }
            }
            TokenKind::Ident(name) => {
                self.advance();
                // `x_{k+1}` is the element `x[k+1]` (Language.md 8.13)
                if self.at(&TokenKind::Underscore)
                    && self.peek_n(1).is_some_and(|t| t.kind == TokenKind::LBrace)
                    && self.computed_subscript()
                {
                    self.advance();
                    self.advance();
                    let mut indices = Vec::new();
                    while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                        let start = self.bracketed(|p| p.parse_expr(0));
                        indices.push(IndexSlice { start, end: None, whole: false });
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RBrace, "expected `}` after the subscript");
                    return ExprAst::Index { target: Box::new(ExprAst::Ident { name, span: sp }), indices, span: sp };
                }
                let subscript = if self.eat(&TokenKind::Underscore) {
                    if self.eat(&TokenKind::LBrace) {
                        let mut sub = String::new();
                        while !matches!(self.peek().kind, TokenKind::RBrace | TokenKind::Eof) {
                            let tok = self.advance();
                            match tok.kind {
                                TokenKind::Ident(s) => sub.push_str(&s),
                                TokenKind::Number(_, r) => sub.push_str(&r),
                                TokenKind::Minus => sub.push('-'),
                                TokenKind::Comma => sub.push(','),
                                TokenKind::RightArrow => sub.push('→'),
                                _ => {}
                            }
                        }
                        self.eat(&TokenKind::RBrace);
                        Some(sub)
                    } else {
                        Some(self.parse_dim())
                    }
                } else {
                    None
                };

                // `f'(x)`: a derivative when `f` is a function, read by `derivative::resolve` (Language.md 8.11)
                let primes = (0..)
                    .take_while(|k| self.peek_n(*k).is_some_and(|t| t.kind == TokenKind::Prime))
                    .count();
                if primes > 0 && self.peek_n(primes).is_some_and(|t| t.kind == TokenKind::LParen) {
                    for _ in 0..=primes {
                        self.advance();
                    }
                    let (data_args, role_args) = self.parse_call_args();
                    let name = match &subscript {
                        Some(sub) => format!("{name}_{sub}"),
                        None => name,
                    };
                    return ExprAst::Call {
                        callee: name + &"'".repeat(primes),
                        subscript: None,
                        data_args,
                        role_args,
                        span: sp,
                    };
                }
                // `T_{a→b}`, `T⃗_{a→b}`: a change of coordinates is one name, as declared (Language.md 8.3)
                let (name, subscript) = match subscript {
                    Some(sub) if systems_subscript(&sub) => (format!("{name}_{{{sub}}}"), None),
                    other => (name, other),
                };
                if self.eat(&TokenKind::LParen) {
                    let (data_args, role_args) = self.parse_call_args();
                    // `lin(T_{a→b})(v)`: the keyboard form of `T⃗_{a→b}(v)`, the linear part applied to v
                    if name == "lin"
                        && subscript.is_none()
                        && role_args.is_empty()
                        && let [CallArg { value: ExprAst::Ident { name: map, .. }, .. }] = data_args.as_slice()
                        && let Some(arrow) = linear_part_name(map)
                        && self.eat(&TokenKind::LParen)
                    {
                        let (data_args, role_args) = self.parse_call_args();
                        return ExprAst::Call { callee: arrow, subscript: None, data_args, role_args, span: sp };
                    }
                    ExprAst::Call {
                        callee: name,
                        subscript,
                        data_args,
                        role_args,
                        span: sp,
                    }
                } else {
                    let full_name = if let Some(sub) = subscript {
                        format!("{name}_{sub}")
                    } else {
                        name
                    };
                    ident_or_derivative(full_name, sp)
                }
            }
            _ => {
                // Handle exponentiated braces like e^{−ζ ωₙ t}
                if self.eat(&TokenKind::LBrace) {
                    let inner = self.bracketed(|p| p.parse_expr(0));
                    self.eat(&TokenKind::RBrace);
                    return inner;
                }
                self.diags.push(Diagnostic::new(
                    codes::SYNTAX_ERROR,
                    self.file,
                    sp,
                    format!("unexpected token `{:?}` in expression", self.peek().kind),
                ));
                self.advance();
                ExprAst::Number {
                    value: 0.0,
                    unit: None,
                    span: sp,
                }
            }
        }
    }
}

/// The call of `callee` with these arguments.
pub(crate) fn call_of(callee: &str, args: Vec<ExprAst>, span: Span) -> ExprAst {
    ExprAst::Call {
        callee: callee.to_string(),
        subscript: None,
        data_args: args
            .into_iter()
            .map(|value| CallArg {
                name: None,
                span: value.span(),
                value,
            })
            .collect(),
        role_args: Vec::new(),
        span,
    }
}

/// `a→b`, two names of coordinate systems: the subscript of a change of coordinates, not `k→∞` of a limit.
fn systems_subscript(sub: &str) -> bool {
    let name = |s: &str| s.chars().next().is_some_and(char::is_alphabetic) && s.chars().all(|c| c.is_alphanumeric() || c == '_');
    sub.split_once('→').is_some_and(|(a, b)| name(a) && name(b))
}

/// `T_{a→b}` or `T⃗_{a→b}` applied to a point or a vector: a change of coordinates, never a product (Language.md 8.3).
pub(crate) fn is_frame_application(callee: &str) -> bool {
    callee.split_once("_{").is_some_and(|(_, systems)| systems.contains('→'))
}

/// `T_{a→b}` → `T⃗_{a→b}`: the name of the linear part of a change of coordinates, the arrow (U+20D7) above its letter.
pub(crate) fn linear_part_name(map: &str) -> Option<String> {
    let (letter, systems) = map.split_once("_{")?;
    (systems.contains('→') && !letter.contains('\u{20D7}')).then(|| format!("{letter}\u{20D7}_{{{systems}"))
}

/// `ẋ`, `ẏ₁`, `ẍ` (precomposed, or a letter with a combining dot above U+0307 or diaeresis U+0308): the time
/// derivative of the symbol without the mark, `ẍ` twice (Language.md 8.4). Any other name is an identifier.
fn ident_or_derivative(name: String, span: Span) -> ExprAst {
    match split_time_derivative(&name) {
        Some((order, base)) => (0..order).fold(ExprAst::Ident { name: base, span }, |inner, _| ExprAst::Call {
            callee: "TtTimeDerivative".to_string(),
            subscript: None,
            data_args: vec![CallArg {
                name: None,
                value: inner,
                span,
            }],
            role_args: Vec::new(),
            span,
        }),
        None => ExprAst::Ident { name, span },
    }
}

/// The order of a time derivative written with a dot above its first letter, and the name without the dot.
pub(crate) fn split_time_derivative(name: &str) -> Option<(usize, String)> {
    let mut chars = name.chars();
    let first = chars.next()?;
    let rest: String = chars.collect();
    let precomposed = match first {
        '\u{0227}' => Some(('a', 1)),
        '\u{1E03}' => Some(('b', 1)),
        '\u{010B}' => Some(('c', 1)),
        '\u{1E0B}' => Some(('d', 1)),
        '\u{0117}' => Some(('e', 1)),
        '\u{1E1F}' => Some(('f', 1)),
        '\u{0121}' => Some(('g', 1)),
        '\u{1E23}' => Some(('h', 1)),
        '\u{1E41}' => Some(('m', 1)),
        '\u{1E45}' => Some(('n', 1)),
        '\u{022F}' => Some(('o', 1)),
        '\u{1E57}' => Some(('p', 1)),
        '\u{1E59}' => Some(('r', 1)),
        '\u{1E61}' => Some(('s', 1)),
        '\u{1E6B}' => Some(('t', 1)),
        '\u{1E87}' => Some(('w', 1)),
        '\u{1E8B}' => Some(('x', 1)),
        '\u{1E8F}' => Some(('y', 1)),
        '\u{017C}' => Some(('z', 1)),
        '\u{1E8D}' => Some(('x', 2)),
        _ => None,
    };
    if let Some((base, order)) = precomposed {
        return Some((order, format!("{base}{rest}")));
    }
    let mut tail = rest.chars();
    let order = match tail.next()? {
        '\u{0307}' => 1,
        '\u{0308}' => 2,
        _ => return None,
    };
    Some((order, format!("{first}{}", tail.as_str())))
}

/// Gives `unit` to every number of an interval or a product of intervals that has none.
fn apply_unit(expr: &mut ExprAst, unit: &str) {
    match expr {
        ExprAst::Number { unit: u, .. } if u.is_none() => *u = Some(unit.to_string()),
        ExprAst::Interval { low, high, .. } => {
            apply_unit(low, unit);
            apply_unit(high, unit);
        }
        ExprAst::Binary {
            op: BinOp::Cross,
            left,
            right,
            ..
        } => {
            apply_unit(left, unit);
            apply_unit(right, unit);
        }
        _ => {}
    }
}

/// A word of a unit in square brackets: a name, or a keyword that is also a unit (`in` the inch, `min` the minute).
fn unit_word(kind: &TokenKind) -> Option<String> {
    match kind {
        TokenKind::Ident(s) => Some(s.clone()),
        TokenKind::In => Some("in".to_string()),
        TokenKind::Min => Some("min".to_string()),
        _ => None,
    }
}

fn is_known_unit_head(s: &str) -> bool {
    matches!(
        s,
        "m" | "m²"
            | "m³"
            | "cm"
            | "mm"
            | "km"
            | "s"
            | "ms"
            | "rad"
            | "deg"
            | "kg"
            | "g"
            | "N"
            | "Pa"
            | "J"
            | "W"
            | "Hz"
            | "K"
            | "V"
            | "A"
            | "mol"
            | "USD"
            | "EUR"
    )
}

/// The measures that end an integrand over a region (Language.md 8.15).
const MEASURES: [&str; 8] = ["dx", "dA", "dV", "dΩ", "ds", "dS", "dΓ", "dσ"];

/// What sets the quadrature of an integral: the `parameterCode`s of `PcIntegral` in the seed (Language.md 8.12).
const INTEGRAL_OPTIONS: [&str; 3] = ["tol", "tolAbs", "subdivisions"];

/// The options of an integral hold for the integral directly inside it, where it has none of its own.
fn pass_options(body: &mut ExprAst, options: &[CallArg]) {
    if let ExprAst::Call {
        callee,
        data_args,
        role_args,
        ..
    } = body
        && callee == "integral"
        && role_args.is_empty()
    {
        *role_args = options.to_vec();
        if let Some(inner) = data_args.first_mut() {
            pass_options(&mut inner.value, options);
        }
    }
}

/// What is written on an edge (Language.md 8.9): its label and, after the last `:`, a number, its weight.
fn label_and_weight(written: &str) -> (String, Option<f64>) {
    let number = |text: &str| {
        let digits = text.strip_prefix(['-', '−']).unwrap_or(text);
        let value: f64 = digits.parse().ok().filter(|v: &f64| v.is_finite())?;
        digits.starts_with(|c: char| c.is_ascii_digit()).then_some(if digits == text { value } else { -value })
    };
    match written.rsplit_once(':').map(|(label, text)| (label, number(text))) {
        Some((label, Some(weight))) if !label.is_empty() => (label.to_string(), Some(weight)),
        _ => (written.to_string(), None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::lex;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn parses_all_positive_corpus_files_without_errors() {
        let math_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("test/math");
        let mut count = 0;
        for entry in fs::read_dir(&math_dir).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("math") {
                let src = fs::read_to_string(&p).unwrap();
                let fname = p.file_name().unwrap().to_string_lossy().to_string();
                let (toks, ldiags) = lex(&src, &fname);
                assert!(ldiags.is_empty(), "{fname}: lexer errors: {ldiags:?}");
                let (ast, pdiags) = parse(&toks, &fname);
                assert!(pdiags.is_empty(), "{fname}: parser errors: {pdiags:?}");
                assert!(!ast.items.is_empty(), "{fname}: empty AST");
                count += 1;
            }
        }
        assert!(count >= 17, "expected >= 17 corpus files, found {count}");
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
