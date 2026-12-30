//! Unicode-aware lexer for `.math` with indentation tokens, ASCII alias
//! normalization, superscript/subscript handling, and char-based spans.

use crate::diag::{Diagnostic, Span, codes, text};
use serde::{Deserialize, Serialize};
use unicode_ident::{is_xid_continue, is_xid_start};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TokenKind {
    // Layout
    Newline,
    Indent,
    Dedent,
    Eof,

    // Identifiers & Literals
    Ident(String),
    Number(f64, String), // parsed value + raw text
    StringLit(String),
    Arrow(String), // —label→ or -label->
    Link(String),  // —label—

    // Keywords
    Definition,
    Model,
    Solved,
    By,
    Where,
    In,
    Verified,
    Starting,
    From,
    Let,
    Be,
    As,
    SubjectTo, // "s.t." or "subject to"
    Max,       // max_ or max
    Min,       // min_ or min
    On,
    Empty,
    Implemented,
    Graph,
    Category,
    Objects,
    If,
    Then,
    Else,
    Or,
    And,
    Not,

    // Math operators & delimiters
    DefAssign,  // ≔ / :=
    Eq,         // =
    Le,         // ≤ / <=
    Ge,         // ≥ / >=
    PsdGe,      // ⪰ / >>=
    PsdLe,      // ⪯ / <<=
    Lt,         // <
    Gt,         // >
    Ne,         // ≠ / !=
    Elem,       // ∈ / in
    NotElem,    // ∉ / notin
    Subset,     // ⊆ (`subset` in ASCII)
    ProperSubset, // ⊂ (Language.md 8.18, B2)
    Forall,     // ∀ / forall
    Exists,     // ∃ / exists (∃! is ∃ then `!`, Language.md 8.18)
    Sum,        // Σ / sum
    Prod,       // Π / prod
    Integral,   // ∫ / integral
    LeftArrow,  // ← / <-
    RightArrow, // →
    MapsTo,     // ↦ / |->
    Plus,       // +
    PlusMinus,  // ± (Language.md 2.5)
    MinusPlus,  // ∓
    Ellipsis,   // ⋯ / … / ...
    Minus,      // − / -
    Star,       // *
    Slash,      // /
    Caret,      // ^
    Underscore, // _
    Dot,        // · / dot
    Cross,      // ×
    Outer,      // ⊗ / outer
    Hadamard,   // ⊙ / hadamard
    Conv,       // ∗
    Compose,    // ∘
    Union,      // ∪
    Inter,      // ∩
    SetDiff,    // ∖
    Transpose,  // ᵀ / '
    Adjoint,    // ᴴ
    Inverse,    // ⁻¹
    Backslash,  // \ (left division, `A \ b`)
    PseudoInv,  // †
    /// `R⁺`, ASCII `R^{+}`: the transitive closure of a relation (Language.md 8.19).
    Closure,
    /// `R*`, ASCII `R^{*}`: the reflexive and transitive closure of a relation (Language.md 8.19).
    ReflexiveClosure,
    Bang,       // !
    Sqrt,       // √
    NormBar,    // ‖
    Pipe,       // |
    Nabla,      // ∇
    Partial,    // ∂
    Prime,      // ' : the transpose, or a derivative before `(` (Language.md 8.11)

    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Colon,
    Semicolon,
    Comma,
    Period,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub fn lex(src: &str, file: &str) -> (Vec<Token>, Vec<Diagnostic>) {
    let mut lexer = Lexer::new(src, file);
    lexer.run();
    (lexer.tokens, lexer.diags)
}

struct Lexer<'a> {
    chars: Vec<char>,
    pos: usize,
    line: u32,
    col: u32,
    file: &'a str,
    tokens: Vec<Token>,
    diags: Vec<Diagnostic>,
    indent_stack: Vec<usize>,
    bracket_depth: usize,
    at_line_start: bool,
}

impl<'a> Lexer<'a> {
    fn new(src: &str, file: &'a str) -> Self {
        Self {
            chars: src.chars().collect(),
            pos: 0,
            line: 1,
            col: 1,
            file,
            tokens: Vec::new(),
            diags: Vec::new(),
            indent_stack: vec![0],
            bracket_depth: 0,
            at_line_start: true,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_n(&self, n: usize) -> Option<char> {
        self.chars.get(self.pos + n).copied()
    }

    fn advance(&mut self) -> Option<char> {
        let ch = self.chars.get(self.pos).copied()?;
        self.pos += 1;
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn span(&self) -> Span {
        Span::new(self.line, self.col)
    }

    /// Whether the `*` at the cursor is the closure `R*` (Language.md 8.19): it follows an operand with no space, and
    /// the line ends after it, or a closing bracket, a comma, a semicolon or a subscript follows, or a space and no
    /// operand. `a*b` and `a * b` stay products.
    fn star_is_closure(&self) -> bool {
        let tight = self.pos > 0 && !self.chars[self.pos - 1].is_whitespace();
        let after_operand = matches!(
            self.tokens.last().map(|t| &t.kind),
            Some(
                TokenKind::Ident(_)
                    | TokenKind::RParen
                    | TokenKind::RBracket
                    | TokenKind::RBrace
                    | TokenKind::Transpose
                    | TokenKind::Prime
                    | TokenKind::Closure
                    | TokenKind::ReflexiveClosure
            )
        );
        if !tight || !after_operand {
            return false;
        }
        match self.peek_n(1) {
            None | Some('\n' | '\r' | ')' | ']' | '}' | ',' | ';' | '_' | 'ᵀ' | '\'') => true,
            Some(c) if c.is_whitespace() => {
                let next = self.chars[self.pos + 1..].iter().find(|c| !matches!(c, ' ' | '\t'));
                !next.is_some_and(|c| c.is_alphanumeric() || matches!(c, '(' | '[' | '{' | '√' | '∑' | 'Σ' | 'Π' | '∫' | '-' | '−' | '‖' | '|' | '⟨' | '∂' | '∇' | '𝟙'))
            }
            _ => false,
        }
    }

    fn emit(&mut self, kind: TokenKind, span: Span) {
        self.tokens.push(Token { kind, span });
    }

    fn run(&mut self) {
        while self.pos < self.chars.len() {
            if self.at_line_start {
                let mut spaces = 0usize;
                while let Some(c) = self.peek() {
                    if c == ' ' {
                        spaces += 1;
                        self.advance();
                    } else if c == '\t' {
                        spaces += 2;
                        self.advance();
                    } else if c == '\r' {
                        self.advance();
                    } else {
                        break;
                    }
                }
                match self.peek() {
                    None => break,
                    Some('\n') => {
                        self.advance();
                        continue;
                    }
                    Some('%') => {
                        self.skip_comment();
                        continue;
                    }
                    _ => {}
                }
                self.at_line_start = false;
                if self.bracket_depth == 0 {
                    let top = *self.indent_stack.last().unwrap_or(&0);
                    let sp = self.span();
                    if spaces > top {
                        self.indent_stack.push(spaces);
                        self.emit(TokenKind::Indent, sp);
                    } else {
                        while spaces < *self.indent_stack.last().unwrap_or(&0) {
                            self.indent_stack.pop();
                            self.emit(TokenKind::Dedent, sp);
                        }
                    }
                }
            }

            let Some(ch) = self.peek() else {
                break;
            };
            match ch {
                ' ' | '\t' | '\r' => {
                    self.advance();
                }
                '\n' => {
                    let sp = self.span();
                    self.advance();
                    if self.bracket_depth == 0 {
                        if !matches!(
                            self.tokens.last().map(|t| &t.kind),
                            Some(TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent) | None
                        ) {
                            self.emit(TokenKind::Newline, sp);
                        }
                        self.at_line_start = true;
                    } else if !self.tokens.is_empty()
                        && !matches!(
                            self.tokens.last().map(|t| &t.kind),
                            Some(TokenKind::Newline | TokenKind::LBracket | TokenKind::Semicolon)
                        )
                    {
                        // Inside matrix_lit `[ ... \n ... ]`, newline separates rows
                        self.emit(TokenKind::Newline, sp);
                    }
                }
                '%' => {
                    self.skip_comment();
                }
                '"' => {
                    self.lex_string();
                }
                '(' => {
                    let sp = self.span();
                    self.advance();
                    self.bracket_depth += 1;
                    self.emit(TokenKind::LParen, sp);
                }
                ')' => {
                    let sp = self.span();
                    self.advance();
                    self.bracket_depth = self.bracket_depth.saturating_sub(1);
                    self.emit(TokenKind::RParen, sp);
                }
                '[' => {
                    let sp = self.span();
                    self.advance();
                    self.bracket_depth += 1;
                    self.emit(TokenKind::LBracket, sp);
                }
                ']' => {
                    let sp = self.span();
                    self.advance();
                    self.bracket_depth = self.bracket_depth.saturating_sub(1);
                    self.emit(TokenKind::RBracket, sp);
                }
                '{' => {
                    let sp = self.span();
                    self.advance();
                    self.bracket_depth += 1;
                    self.emit(TokenKind::LBrace, sp);
                }
                '}' => {
                    let sp = self.span();
                    self.advance();
                    self.bracket_depth = self.bracket_depth.saturating_sub(1);
                    self.emit(TokenKind::RBrace, sp);
                }
                ',' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Comma, sp);
                }
                ';' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Semicolon, sp);
                }
                '.' if self.peek_n(1) == Some('.') && self.peek_n(2) == Some('.') => {
                    let sp = self.span();
                    (0..3).for_each(|_| {
                        self.advance();
                    });
                    self.emit(TokenKind::Ellipsis, sp);
                }
                '.' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Period, sp);
                }
                '±' | '∓' | '⋯' | '…' => {
                    let sp = self.span();
                    let kind = match self.advance() {
                        Some('±') => TokenKind::PlusMinus,
                        Some('∓') => TokenKind::MinusPlus,
                        _ => TokenKind::Ellipsis,
                    };
                    self.emit(kind, sp);
                }
                ':' => {
                    let sp = self.span();
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        self.emit(TokenKind::DefAssign, sp);
                    } else {
                        self.emit(TokenKind::Colon, sp);
                    }
                }
                '≔' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::DefAssign, sp);
                }
                '=' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Eq, sp);
                }
                '<' => {
                    let sp = self.span();
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        self.emit(TokenKind::Le, sp);
                    } else if self.peek() == Some('<') && self.peek_n(1) == Some('=') {
                        self.advance();
                        self.advance();
                        self.emit(TokenKind::PsdLe, sp);
                    } else if self.peek() == Some('-') {
                        self.advance();
                        self.emit(TokenKind::LeftArrow, sp);
                    } else {
                        self.emit(TokenKind::Lt, sp);
                    }
                }
                '>' => {
                    let sp = self.span();
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        self.emit(TokenKind::Ge, sp);
                    } else if self.peek() == Some('>') && self.peek_n(1) == Some('=') {
                        self.advance();
                        self.advance();
                        self.emit(TokenKind::PsdGe, sp);
                    } else {
                        self.emit(TokenKind::Gt, sp);
                    }
                }
                '!' => {
                    let sp = self.span();
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        self.emit(TokenKind::Ne, sp);
                    } else {
                        self.emit(TokenKind::Bang, sp);
                    }
                }
                '≤' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Le, sp);
                }
                '≥' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Ge, sp);
                }
                '⪰' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::PsdGe, sp);
                }
                '⪯' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::PsdLe, sp);
                }
                '≠' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Ne, sp);
                }
                '∈' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Elem, sp);
                }
                '∉' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::NotElem, sp);
                }
                '⊆' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Subset, sp);
                }
                '⊂' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::ProperSubset, sp);
                }
                '∀' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Forall, sp);
                }
                '∃' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Exists, sp);
                }
                'Σ' | '∑' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Sum, sp);
                }
                'Π' | '∏' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Prod, sp);
                }
                '∫' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Integral, sp);
                }
                // only the limit of an integral takes it (Language.md 8.12)
                '∞' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Ident("∞".into()), sp);
                }
                '←' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::LeftArrow, sp);
                }
                '→' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::RightArrow, sp);
                }
                '↦' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::MapsTo, sp);
                }
                '|' => {
                    let sp = self.span();
                    self.advance();
                    if self.peek() == Some('-') && self.peek_n(1) == Some('>') {
                        self.advance();
                        self.advance();
                        self.emit(TokenKind::MapsTo, sp);
                    } else {
                        self.emit(TokenKind::Pipe, sp);
                    }
                }
                '‖' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::NormBar, sp);
                }
                '+' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Plus, sp);
                }
                '−' | '–' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Minus, sp);
                }
                '—' => {
                    // Graph labeled arrow: —label→
                    if !self.try_lex_labeled_arrow() {
                        let sp = self.span();
                        self.advance();
                        self.emit(TokenKind::Minus, sp);
                    }
                }
                '-' => {
                    // Check for ASCII -label->
                    if !self.try_lex_ascii_arrow() {
                        let sp = self.span();
                        self.advance();
                        self.emit(TokenKind::Minus, sp);
                    }
                }
                '*' => {
                    let sp = self.span();
                    let closure = self.star_is_closure();
                    self.advance();
                    self.emit(if closure { TokenKind::ReflexiveClosure } else { TokenKind::Star }, sp);
                }
                '∗' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Conv, sp);
                }
                '/' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Slash, sp);
                }
                '\\' => {
                    let sp = self.span();
                    self.advance();
                    if !self.editor_command(sp) {
                        self.emit(TokenKind::Backslash, sp);
                    }
                }
                '^' => {
                    let sp = self.span();
                    self.advance();
                    // `ℤ^T` is a power of a number set over a set named T, not a transpose
                    let after_number_set = matches!(
                        self.tokens.last().map(|t| &t.kind),
                        Some(TokenKind::Ident(n)) if n.starts_with(['ℝ', 'ℤ', 'ℕ', '𝔹', 'ℂ'])
                    );
                    if self.peek() == Some('T')
                        && !after_number_set
                        && !self.peek_n(1).is_some_and(is_ident_continue_char)
                    {
                        self.advance();
                        self.emit(TokenKind::Transpose, sp);
                    } else if self.peek() == Some('-') && self.peek_n(1) == Some('1') {
                        self.advance();
                        self.advance();
                        self.emit(TokenKind::Inverse, sp);
                    } else if self.peek() == Some('{')
                        && matches!(self.peek_n(1), Some('+' | '*'))
                        && self.peek_n(2) == Some('}')
                    {
                        // `R^{+}`, `R^{*}`: the closures of a relation in ASCII (Language.md 8.19)
                        self.advance();
                        let star = self.advance() == Some('*');
                        self.advance();
                        self.emit(if star { TokenKind::ReflexiveClosure } else { TokenKind::Closure }, sp);
                    } else if self.peek() == Some('+') {
                        self.advance();
                        self.emit(TokenKind::PseudoInv, sp);
                    } else {
                        self.emit(TokenKind::Caret, sp);
                    }
                }
                '_' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Underscore, sp);
                }
                '·' | '⋅' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Dot, sp);
                }
                '×' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Cross, sp);
                }
                '⊗' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Outer, sp);
                }
                '⊙' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Hadamard, sp);
                }
                '∘' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Compose, sp);
                }
                '∪' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Union, sp);
                }
                '∩' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Inter, sp);
                }
                '∖' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::SetDiff, sp);
                }
                'ᵀ' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Transpose, sp);
                }
                'ᴴ' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Adjoint, sp);
                }
                '\'' | '′' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Prime, sp);
                }
                '⁻' if self.peek_n(1) == Some('¹') => {
                    let sp = self.span();
                    self.advance();
                    self.advance();
                    self.emit(TokenKind::Inverse, sp);
                }
                '†' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::PseudoInv, sp);
                }
                '√' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Sqrt, sp);
                }
                // `R⁺`: the transitive closure of a relation (Language.md 8.19), a `⁺` that no exponent follows
                '⁺' if !self.peek_n(1).is_some_and(superscript_char) => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Closure, sp);
                }
                // `xⁿ`, `x²ⁿ⁺¹`: an exponent printed above the line
                c if superscript_letter(c).is_some() => {
                    let sp = self.span();
                    self.emit(TokenKind::Caret, sp);
                    self.emit(TokenKind::LBrace, sp);
                    self.superscript_run();
                    self.emit(TokenKind::RBrace, sp);
                }
                '⟨' => {
                    let sp = self.span();
                    self.advance();
                    self.bracket_depth += 1;
                    self.emit(TokenKind::Ident("⟨".into()), sp);
                    self.emit(TokenKind::LParen, sp);
                }
                '⟩' => {
                    let sp = self.span();
                    self.advance();
                    self.bracket_depth = self.bracket_depth.saturating_sub(1);
                    self.emit(TokenKind::RParen, sp);
                }
                // `‖x‖₁`, `‖x‖₂`
                '₀'..='₉' if self.tokens.last().is_some_and(|t| t.kind == TokenKind::NormBar) => {
                    let sp = self.span();
                    self.advance();
                    let digit = ch as u32 - '₀' as u32;
                    self.emit(TokenKind::Underscore, sp);
                    self.emit(TokenKind::Number(digit.into(), digit.to_string()), sp);
                }
                // the fractions of a printed page
                '½' | '¼' | '¾' | '⅓' | '⅔' => {
                    let sp = self.span();
                    self.advance();
                    let value = match ch {
                        '½' => 0.5,
                        '¼' => 0.25,
                        '¾' => 0.75,
                        '⅓' => 1.0 / 3.0,
                        _ => 2.0 / 3.0,
                    };
                    self.emit(TokenKind::Number(value, value.to_string()), sp);
                }
                // read by the parser, as `√`
                '∛' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Ident("∛".into()), sp);
                }
                '∇' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Nabla, sp);
                }
                '∂' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Partial, sp);
                }
                '∨' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Or, sp);
                }
                '∧' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::And, sp);
                }
                '¬' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::Not, sp);
                }
                // ∅ is the set literal with no members, `{}` (Language.md 8.18): wherever a set literal goes
                '∅' => {
                    let sp = self.span();
                    self.advance();
                    self.emit(TokenKind::LBrace, sp);
                    self.emit(TokenKind::RBrace, sp);
                }
                '²' | '³' | '⁰' | '¹' | '⁴'..='⁹' => {
                    // Superscript exponent after an expression: emit Caret + Number; a run of digits is one
                    // number (`10¹¹` is 10^11, not 10^1^1)
                    let sp = self.span();
                    let run = (0..).map_while(|n| self.peek_n(n)).take_while(|c| superscript_char(*c));
                    if run.into_iter().any(|c| superscript_letter(c).is_some()) {
                        self.emit(TokenKind::Caret, sp);
                        self.emit(TokenKind::LBrace, sp);
                        self.superscript_run();
                        self.emit(TokenKind::RBrace, sp);
                        continue;
                    }
                    let mut val = 0.0;
                    while let Some(d) = self.peek_n(0).and_then(superscript_digit_value) {
                        val = val * 10.0 + d as f64;
                        self.advance();
                    }
                    self.emit(TokenKind::Caret, sp);
                    self.emit(TokenKind::Number(val, val.to_string()), sp);
                }
                '0'..='9' => {
                    self.lex_number();
                }
                c if is_ident_start_char(c) => {
                    self.lex_ident_or_keyword();
                }
                other => {
                    let sp = self.span();
                    self.advance();
                    self.diags.push(Diagnostic::new(
                        codes::LEX_ERROR,
                        self.file,
                        sp,
                        format!("unexpected character `{other}`"),
                    ));
                }
            }
        }

        let sp = self.span();
        if !matches!(
            self.tokens.last().map(|t| &t.kind),
            Some(TokenKind::Newline | TokenKind::Dedent) | None
        ) {
            self.emit(TokenKind::Newline, sp);
        }
        while self.indent_stack.len() > 1 {
            self.indent_stack.pop();
            self.emit(TokenKind::Dedent, sp);
        }
        self.emit(TokenKind::Eof, sp);
    }

    /// The formula of an exponent printed above the line: `2n+1` of `x²ⁿ⁺¹`.
    fn superscript_run(&mut self) {
        while let Some(c) = self.peek().filter(|c| superscript_char(*c)) {
            let sp = self.span();
            if superscript_digit_value(c).is_some() {
                let mut value = 0.0;
                while let Some(d) = self.peek().and_then(superscript_digit_value) {
                    value = value * 10.0 + f64::from(d);
                    self.advance();
                }
                self.emit(TokenKind::Number(value, value.to_string()), sp);
                continue;
            }
            self.advance();
            self.emit(
                match c {
                    '⁺' => TokenKind::Plus,
                    '⁻' => TokenKind::Minus,
                    _ => TokenKind::Ident(superscript_letter(c).unwrap_or(c).to_string()),
                },
                sp,
            );
        }
    }

    fn skip_comment(&mut self) {
        while let Some(c) = self.peek() {
            if c == '\n' {
                break;
            }
            self.advance();
        }
    }

    fn lex_string(&mut self) {
        let sp = self.span();
        self.advance(); // opening "
        let mut s = String::new();
        let mut closed = false;
        while let Some(c) = self.advance() {
            match c {
                '"' => {
                    closed = true;
                    break;
                }
                '\\' => {
                    if let Some(esc) = self.advance() {
                        match esc {
                            'n' => s.push('\n'),
                            't' => s.push('\t'),
                            '"' => s.push('"'),
                            '\\' => s.push('\\'),
                            other => s.push(other),
                        }
                    }
                }
                '\n' => {
                    self.diags.push(Diagnostic::new(
                        codes::LEX_ERROR,
                        self.file,
                        sp,
                        "unterminated string literal",
                    ));
                    return;
                }
                other => s.push(other),
            }
        }
        if !closed {
            self.diags.push(Diagnostic::new(
                codes::LEX_ERROR,
                self.file,
                sp,
                "unterminated string literal",
            ));
        } else {
            self.emit(TokenKind::StringLit(s), sp);
        }
    }

    fn try_lex_labeled_arrow(&mut self) -> bool {
        let save = (self.pos, self.line, self.col);
        let sp = self.span();
        if self.advance() != Some('—') {
            return false;
        }
        let mut label = String::new();
        while let Some(c) = self.peek() {
            if matches!(c, '→' | '—') {
                self.advance();
                if !label.is_empty() {
                    self.emit(
                        if c == '→' {
                            TokenKind::Arrow(label)
                        } else {
                            TokenKind::Link(label)
                        },
                        sp,
                    );
                    return true;
                }
                break;
            }
            if c == '\n' || c == ' ' {
                break;
            }
            label.push(c);
            self.advance();
        }
        self.pos = save.0;
        self.line = save.1;
        self.col = save.2;
        false
    }

    fn try_lex_ascii_arrow(&mut self) -> bool {
        let save = (self.pos, self.line, self.col);
        let sp = self.span();
        if self.advance() != Some('-') {
            return false;
        }
        let mut label = String::new();
        while let Some(c) = self.peek() {
            if c == '-' && self.peek_n(1) == Some('>') {
                self.advance();
                self.advance();
                if !label.is_empty() {
                    self.emit(TokenKind::Arrow(label), sp);
                    return true;
                }
                break;
            }
            if !is_ident_continue_char(c) {
                break;
            }
            label.push(c);
            self.advance();
        }
        self.pos = save.0;
        self.line = save.1;
        self.col = save.2;
        false
    }

    fn lex_number(&mut self) {
        let sp = self.span();
        let mut raw = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                raw.push(c);
                self.advance();
            } else {
                break;
            }
        }
        if self.peek() == Some('.') && self.peek_n(1).is_some_and(|c| c.is_ascii_digit()) {
            raw.push('.');
            self.advance();
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    raw.push(c);
                    self.advance();
                } else {
                    break;
                }
            }
        }
        // Standard scientific notation: e-5, E+3
        if matches!(self.peek(), Some('e' | 'E'))
            && (self.peek_n(1).is_some_and(|c| c.is_ascii_digit())
                || (matches!(self.peek_n(1), Some('+' | '-')) && self.peek_n(2).is_some_and(|c| c.is_ascii_digit())))
        {
            raw.push(self.advance().unwrap());
            if matches!(self.peek(), Some('+' | '-')) {
                raw.push(self.advance().unwrap());
            }
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    raw.push(c);
                    self.advance();
                } else {
                    break;
                }
            }
        } else if matches!(self.peek(), Some('⁻' | '⁺'))
            && self.peek_n(1).is_some_and(|c| superscript_digit_value(c).is_some())
        {
            // Unicode superscript exponent: e.g. 10⁻⁵ = 10^(-5) = 1e-5
            let neg = self.advance() == Some('⁻');
            let mut exp_str = String::new();
            while let Some(c) = self.peek() {
                if let Some(d) = superscript_digit_value(c) {
                    exp_str.push((b'0' + d) as char);
                    self.advance();
                } else {
                    break;
                }
            }
            if let (Ok(base), Ok(exp)) = (raw.parse::<f64>(), exp_str.parse::<i32>()) {
                let signed_exp = if neg { -exp } else { exp };
                let val = base.powi(signed_exp);
                self.emit(TokenKind::Number(val, format!("{raw}^{signed_exp}")), sp);
                return;
            }
        }

        match raw.parse::<f64>() {
            // a whole number in digits is exact or refused (Language.md 2.3): past 2⁵³ binary64 holds only some, and
            // the others would become a neighbour
            Ok(v) if !raw.contains(['e', 'E'])
                && raw.split_once('.').is_none_or(|(_, f)| f.bytes().all(|b| b == b'0'))
                && raw.split('.').next().and_then(|i| i.parse::<i128>().ok()).is_none_or(|n| crate::exact_whole(n).is_none()) =>
            {
                self.diags.push(Diagnostic::new(
                    codes::LEX_ERROR,
                    self.file,
                    sp,
                    format!(
                        "the whole number `{raw}` has no exact binary64 value, the numbers of the engines, and would become {v:e}: write it with an exponent, as {v:e}, to accept the nearest value (Language.md 2.3)"
                    ),
                ));
                // the token stays, so that the rest of the text is read and checked
                self.emit(TokenKind::Number(v, raw), sp);
            }
            Ok(v) => self.emit(TokenKind::Number(v, raw), sp),
            Err(_) => self.diags.push(Diagnostic::new(
                codes::LEX_ERROR,
                self.file,
                sp,
                format!("invalid numeric literal `{raw}`"),
            )),
        }
    }

    /// After a `\`: a command of the editor, `\in`, `\^2`, left in the text (Language.md 2.4) is an error that says the
    /// character to write. After an operand `\` is the operator of `A \ B`, unless the command is an infix operator.
    fn editor_command(&mut self, sp: Span) -> bool {
        let first = self.peek();
        let letters = first.is_some_and(|c| c.is_ascii_alphabetic());
        let word: String = match first {
            Some('^' | '_') => first.into_iter().chain(self.peek_n(1)).collect(),
            _ => (0..)
                .map_while(|n| self.peek_n(n).filter(char::is_ascii_alphabetic))
                .collect(),
        };
        let Some(symbol) = editor_symbol(&word) else {
            return false;
        };
        let after_operand = matches!(
            self.tokens.last().map(|t| &t.kind),
            Some(
                TokenKind::Ident(_)
                    | TokenKind::Number(..)
                    | TokenKind::RParen
                    | TokenKind::RBracket
                    | TokenKind::RBrace
                    | TokenKind::Prime
                    | TokenKind::Transpose
                    | TokenKind::Adjoint
            )
        );
        let infix = "∈∉⊆≤≥≠⪯⪰≔←→↦∘×·∗⊙⊗∪∩∖∧∨".contains(symbol);
        if letters && after_operand && !infix {
            return false;
        }
        // the reading goes on as if the character were there, so one command is one error
        (1..word.chars().count()).for_each(|_| {
            self.advance();
        });
        self.chars.splice(self.pos..=self.pos, symbol.chars());
        self.diags.push(Diagnostic::new(
            codes::LEX_ERROR,
            self.file,
            sp,
            text!(
                "`\\${command}` is a command of the editor, not a character of `.math`: write `${symbol}` (in VS Code `\\${command}` and Tab)",
                command = word,
                symbol
            ),
        ));
        true
    }

    /// At the `_` of `integral_0^1`: a limit and `^`. Elsewhere `integral_total` is a name.
    fn limit_follows(&self) -> bool {
        let end = (1..).find(|n| {
            !self
                .peek_n(*n)
                .is_some_and(|c| is_ident_continue_char(c) || c.is_ascii_digit() || c == '.')
        });
        end.is_some_and(|n| n > 1 && self.peek_n(n) == Some('^'))
    }

    /// One name of letters and simple subscripts, appended to `raw`.
    fn lex_ident_segment(&mut self, raw: &mut String) {
        while let Some(c) = self.peek() {
            if is_ident_continue_char(c) {
                raw.push(c);
                self.advance();
            } else if c == '_'
                && self
                    .peek_n(1)
                    .is_some_and(|n| is_ident_continue_char(n) || n.is_ascii_digit() || n == '{')
                && !matches!(raw.as_str(), "Σ" | "Π" | "sum" | "prod")
                && !(raw == "integral" && self.limit_follows())
            {
                // Keep simple subscripted identifiers like W_q, b_1, n_x, x_min, max_load together; `max_{`,
                // `min_{` stop at the brace below and are the operator (Language.md 2.1)
                if self.peek_n(1) == Some('{') {
                    break;
                }
                raw.push('_');
                self.advance();
                while let Some(sc) = self.peek() {
                    if is_ident_continue_char(sc) || sc.is_ascii_digit() {
                        raw.push(sc);
                        self.advance();
                    } else {
                        break;
                    }
                }
            } else {
                break;
            }
        }

    }

    fn lex_ident_or_keyword(&mut self) {
        let sp = self.span();
        let mut raw = String::new();
        self.lex_ident_segment(&mut raw);
        // Handle "s.t."
        if raw == "s" && self.peek() == Some('.') && self.peek_n(1) == Some('t') && self.peek_n(2) == Some('.') {
            self.advance();
            self.advance();
            self.advance();
            self.emit(TokenKind::SubjectTo, sp);
            return;
        }

        // `o_{ℓ−1}.y`: the occurrence of another member of a set (Language.md 11.10, 4b), one name when a dot follows
        if self.peek() == Some('_') && self.peek_n(1) == Some('{') && !matches!(raw.as_str(), "Σ" | "Π" | "sum" | "prod" | "max" | "min") {
            let mut k = 2;
            let mut inner = String::new();
            let mut fits = true;
            while let Some(c) = self.peek_n(k) {
                if c == '}' {
                    break;
                }
                if !(is_ident_continue_char(c) || c.is_ascii_digit() || matches!(c, '+' | '−' | '-')) || k > 40 {
                    fits = false;
                    break;
                }
                inner.push(c);
                k += 1;
            }
            if fits
                && self.peek_n(k) == Some('}')
                && self.peek_n(k + 1) == Some('.')
                && self.peek_n(k + 2).is_some_and(is_ident_start_char)
                && inner.chars().any(|c| !c.is_ascii_digit() && !matches!(c, '+' | '−' | '-'))
            {
                for _ in 0..=k {
                    if let Some(c) = self.peek() {
                        raw.push(c);
                    }
                    self.advance();
                }
            }
        }

        // `o.y`: a symbol of an occurrence (Language.md 11.10), one name with no space around the dot
        while self.peek() == Some('.')
            && self.peek_n(1).is_some_and(is_ident_start_char)
            && !raw.is_empty()
            && raw != "s"
        {
            raw.push('.');
            self.advance();
            self.lex_ident_segment(&mut raw);
        }

        // Normalize Unicode subscripts/superscripts inside identifiers: e.g. x₁ -> x_1, γ₁ -> γ_1
        // Keep superscript groups like ⁽ˡ⁾ or ⁽⁰⁾ attached as part of target/ident if present
        while self.peek() == Some('⁽') {
            raw.push(self.advance().unwrap());
            while let Some(c) = self.advance() {
                raw.push(c);
                if c == '⁾' {
                    break;
                }
            }
        }

        // Map keywords & ASCII aliases
        let kind = match raw.as_str() {
            "definition" => TokenKind::Definition,
            "model" => TokenKind::Model,
            "solved" => TokenKind::Solved,
            "by" => TokenKind::By,
            "where" => TokenKind::Where,
            "notin" => TokenKind::NotElem,
            "in" => {
                // Disambiguate `in` as Elem vs `in Ω` vs `where in "..."`
                // Keep Keyword `In` and let parser accept both `Elem` and `In` in `∈` positions!
                TokenKind::In
            }
            "verified" => TokenKind::Verified,
            "starting" => TokenKind::Starting,
            "from" => TokenKind::From,
            "let" => TokenKind::Let,
            "be" => TokenKind::Be,
            "as" => TokenKind::As,
            "max" => TokenKind::Max,
            "min" => TokenKind::Min,
            "on" => TokenKind::On,
            "empty" => TokenKind::Empty,
            "implemented" => TokenKind::Implemented,
            "graph" => TokenKind::Graph,
            "category" => TokenKind::Category,
            "objects" => TokenKind::Objects,
            "if" => TokenKind::If,
            "then" => TokenKind::Then,
            "else" => TokenKind::Else,
            "or" => TokenKind::Or,
            "and" => TokenKind::And,
            "not" => TokenKind::Not,
            "forall" => TokenKind::Forall,
            "exists" => TokenKind::Exists,
            // `sum(x)`, `prod(x)` are the reductions (Language.md 8.4, 2-bis c), `sum_{j∈J}` the operator
            "sum" | "prod" if self.peek() == Some('(') => TokenKind::Ident(raw.clone()),
            "sum" => TokenKind::Sum,
            "prod" => TokenKind::Prod,
            "integral" => TokenKind::Integral,
            "outer" => TokenKind::Outer,
            "hadamard" => TokenKind::Hadamard,
            "dot" => {
                if self.peek() == Some('(') {
                    TokenKind::Ident("dot".to_string())
                } else {
                    TokenKind::Dot
                }
            }
            "union" => TokenKind::Union,
            "inter" => TokenKind::Inter,
            "minus" => TokenKind::SetDiff,
            "R+" => TokenKind::Ident("ℝ₊".to_string()),
            "Real" => TokenKind::Ident("ℝ".to_string()),
            "Int" => TokenKind::Ident("ℤ".to_string()),
            "Nat" => TokenKind::Ident("ℕ".to_string()),
            "Bool" => TokenKind::Ident("𝔹".to_string()),
            "Complex" => TokenKind::Ident("ℂ".to_string()),
            "subject" => TokenKind::Ident(raw), // parser handles `subject to`
            _ => TokenKind::Ident(raw),
        };
        self.emit(kind, sp);
    }
}

/// The commands of the editor and their characters, one per line: the one table of the extension, the documentation
/// and the lexer's hint.
const EDITOR_SYMBOLS: &str = include_str!("../../../editor/latex-symbols.json");

/// The character of a command without its `\`: `in` → `∈`, `^2` → `²`.
fn editor_symbol(command: &str) -> Option<&'static str> {
    editor_symbols().find(|(c, _)| *c == command).map(|(_, s)| s)
}

fn editor_symbols() -> impl Iterator<Item = (&'static str, &'static str)> {
    EDITOR_SYMBOLS.lines().filter_map(|l| {
        let (command, symbol) = l.trim().trim_end_matches(',').split_once(": ")?;
        Some((
            command.trim_matches('"').strip_prefix("\\\\")?,
            symbol.trim_matches('"'),
        ))
    })
}

fn is_ident_start_char(c: char) -> bool {
    c != 'ᴴ' && c != 'ᵀ' && superscript_letter(c).is_none() && is_xid_start(c)
        || matches!(c, 'ℝ' | 'ℤ' | 'ℕ' | '𝔹' | 'ℂ' | '𝒢' | '𝒯' | '𝓜' | 'ℓ' | 'ẋ' | 'ẍ' | '𝟙')
}

fn is_ident_continue_char(c: char) -> bool {
    (!matches!(c, '_' | '·' | 'ᴴ' | 'ᵀ') && superscript_letter(c).is_none() && is_xid_continue(c))
        || matches!(
            c,
            '#' | '₀'..='₉' | 'ᵢ' | 'ⱼ' | 'ₙ' | 'ₗ' | 'ᵤ' | 'ℓ' | '₊' | '̃' | '̂' | '̄' | '̇' | '̈'
        )
}

/// The letter of an exponent printed above the line; `ᵀ` and `ᴴ` are operators.
fn superscript_letter(c: char) -> Option<char> {
    const LETTERS: &str = "ᵃaᵇbᶜcᵈdᵉeᶠfᵍgʰhⁱiʲjᵏkˡlᵐmⁿnᵒoᵖpʳrˢsᵗtᵘuᵛvʷwˣxʸyᶻz";
    let letters: Vec<char> = LETTERS.chars().collect();
    letters.chunks(2).find(|p| p[0] == c).map(|p| p[1])
}

fn superscript_char(c: char) -> bool {
    superscript_digit_value(c).is_some() || superscript_letter(c).is_some() || matches!(c, '⁺' | '⁻')
}

fn superscript_digit_value(c: char) -> Option<u8> {
    match c {
        '⁰' => Some(0),
        '¹' => Some(1),
        '²' => Some(2),
        '³' => Some(3),
        '⁴' => Some(4),
        '⁵' => Some(5),
        '⁶' => Some(6),
        '⁷' => Some(7),
        '⁸' => Some(8),
        '⁹' => Some(9),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Language.md 2.4: the extension writes no character that the lexer refuses.
    #[test]
    fn every_character_of_the_editor_is_one_of_the_language() {
        let lines = EDITOR_SYMBOLS.lines().filter(|l| l.contains(':')).count();
        assert_eq!(editor_symbols().count(), lines, "one command per line");
        for (command, symbol) in editor_symbols() {
            let text = match symbol {
                "—" => "a —r→ b".to_string(),
                "¬" => "¬a".to_string(),
                "⁺" | "⁻" | "⁽" | "⁾" => "U⁽⁺¹⁾ 10⁻²".to_string(),
                _ => format!("a{symbol}b"),
            };
            let (_, diags) = lex(&format!("{text}\n"), "test.math");
            assert!(diags.is_empty(), "\\{command}: {text}: {diags:?}");
        }
    }

    /// Language.md 2.3: a whole number in digits is exact or M001; an exponent accepts the nearest binary64 value.
    #[test]
    fn a_whole_number_binary64_cannot_hold_is_refused() {
        let refused = |src: &str| lex(&format!("{src}\n"), "t.math").1.iter().any(|d| d.code == "M001");
        for exact in ["9007199254740992", "9007199254740991", "100000000000000000000", "0.1", "2.50", "9.007199254740993e15", "0"] {
            assert!(!refused(exact), "{exact} is kept");
        }
        for inexact in ["9007199254740993", "9007199254740993.0", "18446744073709551615", "1234567890123456789012345678901234567890123", "170141183460469231731687303715884105727"] {
            assert!(refused(inexact), "{inexact} is refused");
        }
        let (tokens, diags) = lex("9007199254740993\n", "t.math");
        assert!(diags[0].to_string().contains("would become 9.007199254740992e15"), "{diags:?}");
        assert!(tokens.iter().any(|t| matches!(t.kind, TokenKind::Number(..))), "the token stays");
    }

    #[test]
    fn a_command_left_in_the_text_names_its_character() {
        let messages = |src: &str| -> Vec<String> { lex(src, "t.math").1.iter().map(|d| d.to_string()).collect() };
        let hint = |at: &str, c: &str, s: &str| {
            format!(
                "M001 {at} `\\{c}` is a command of the editor, not a character of `.math`: write `{s}` (in VS Code `\\{c}` and Tab)"
            )
        };
        assert_eq!(messages("i \\in I\n"), [hint("1:3", "in", "∈")]);
        assert_eq!(messages("\\forall i\n"), [hint("1:1", "forall", "∀")]);
        assert_eq!(messages("x ≔ \\alpha\n"), [hint("1:5", "alpha", "α")]);
        assert_eq!(messages("x\\^2\n"), [hint("1:2", "^2", "²")]);
        // the solution of a system, also of names that are commands
        for solve in [
            "x ≔ A \\ B\n",
            "x ≔ A \\B\n",
            "x ≔ A \\beta\n",
            "x ≔ A' \\b\n",
            "x ≔ A \\ in\n",
        ] {
            assert!(messages(solve).is_empty(), "{solve}");
        }
    }

    #[test]
    fn integral_is_the_operator_before_its_limits_only() {
        let first = |src: &str| lex(src, "test.math").0[0].kind.clone();
        for operator in [
            "integral_0^1 x dx",
            "integral_a^b x dx",
            "integral_{a + 1}^b x dx",
            "integral_0.5^1 x dx",
        ] {
            assert_eq!(first(operator), TokenKind::Integral, "{operator}");
        }
        assert_eq!(first("integral_total + 1"), TokenKind::Ident("integral_total".into()));
    }

    #[test]
    fn lexes_superscript_exponents_and_ascii_aliases() {
        let (toks, diags) = lex("let eps = 10⁻⁵\nx := A'\n", "test.math");
        assert!(diags.is_empty(), "{diags:?}");
        assert!(
            toks.iter()
                .any(|t| matches!(&t.kind, TokenKind::Number(v, _) if (*v - 1e-5).abs() < 1e-12))
        );
        assert!(toks.iter().any(|t| t.kind == TokenKind::DefAssign));
        assert!(toks.iter().any(|t| t.kind == TokenKind::Prime));
    }

    proptest! {
        #[test]
        fn lexer_never_panics_on_arbitrary_input(s in ".*") {
            let (toks, diags) = lex(&s, "fuzz.math");
            for t in &toks {
                prop_assert!(t.span.line >= 1);
                prop_assert!(t.span.col >= 1);
            }
            for d in &diags {
                prop_assert!(d.line >= 1);
                prop_assert!(d.col >= 1);
            }
        }
    }
}
