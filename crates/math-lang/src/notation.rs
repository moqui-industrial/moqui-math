//! Formulas as a book prints them (Language.md 2.5): [`read`] rewrites the words of a definition before the parser, names
//! written together, functions without parentheses, `e` and `i`; [`unfold`] rewrites the tree after it, sums over whole
//! numbers, vectors and matrices written out. What can be read in two ways is an error, never a choice.

use crate::ast::*;
use crate::diag::{Diagnostic, Span, Text, codes, text};
use crate::lexer::{Token, TokenKind as T};
use crate::vocab::Vocabulary;
use std::collections::{HashMap, HashSet};

/// The functions a book writes without parentheses.
const BARE: &[&str] = &[
    "sin",
    "cos",
    "tan",
    "sinh",
    "cosh",
    "tanh",
    "arcsin",
    "arccos",
    "arctan",
    "asin",
    "acos",
    "atan",
    "arsinh",
    "arcosh",
    "artanh",
    "exp",
    "ln",
    "log",
    "lg",
    "log2",
    "log10",
    "log_2",
    "log_10",
    "log₂",
    "log₁₀",
    "det",
    "tr",
];

/// `sin⁻¹` is the inverse function.
const INVERSES: &[(&str, &str)] = &[
    ("sin", "arcsin"),
    ("cos", "arccos"),
    ("tan", "arctan"),
    ("sinh", "arsinh"),
    ("cosh", "arcosh"),
    ("tanh", "artanh"),
];

/// What a definition declares.
#[derive(Default)]
struct Names {
    all: HashSet<String>,
    functions: HashSet<String>,
}

impl Names {
    fn of(lines: &[&[Token]]) -> Self {
        let mut names = Self::default();
        for line in lines {
            let is_let = matches!(line.first().map(|t| &t.kind), Some(T::Let));
            if let Some(end) = line.iter().position(|t| t.kind == T::DefAssign) {
                names
                    .all
                    .extend(line[..end].iter().filter_map(ident).map(str::to_string));
                if let (Some(name), Some(T::LParen)) = (line.first().and_then(ident), line.get(1).map(|t| &t.kind)) {
                    names.functions.insert(name.to_string());
                }
            }
            for (i, t) in line.iter().enumerate() {
                let Some(name) = ident(t) else { continue };
                let mut j = i + 1;
                while matches!(kind(line, j), Some(T::Comma)) && line.get(j + 1).and_then(ident).is_some() {
                    j += 2;
                }
                // `(i, j) ∈ E`
                if matches!(kind(line, j), Some(T::RParen)) && matches!(kind(line, j + 1), Some(T::Elem)) {
                    j += 1;
                }
                let bound = match kind(line, j) {
                    Some(T::Elem | T::In | T::Subset | T::Be) => true,
                    Some(T::Eq) => is_let || i >= 3 && is_big(&line[i - 3].kind) && line[i - 1].kind == T::LBrace,
                    // `f : D → C implemented by …`
                    Some(T::Colon) if i == 0 && line.iter().any(|t| t.kind == T::Implemented) => {
                        names.functions.insert(name.to_string());
                        true
                    }
                    _ => false,
                };
                if bound {
                    names.all.insert(name.to_string());
                }
            }
        }
        names
    }

    fn has(&self, name: &str) -> bool {
        // `a₁₂`, `a_{ij}`: an element, of the matrix `A` where `a` is not declared
        let element = |base: &str| {
            !base.is_empty() && (self.has(base) || base.to_lowercase() == base && self.all.contains(&base.to_uppercase()))
        };
        // `x_` is no name: `β₁x_i` is β₁ x_i
        if name.ends_with('_') {
            return false;
        }
        let below = name.trim_end_matches(|c| ('₀'..='₉').contains(&c));
        if below.len() < name.len() && self.all.contains(&plain(name)) {
            return true;
        }
        self.all.contains(name)
            || self.all.contains(&crate::catalog::homonymy_base(name))
            || name.rsplit_once('_').is_some_and(|(base, sub)| !sub.is_empty() && element(base))
            || below.len() < name.len() && element(below)
    }

    /// The one way to read `word` as names written together.
    fn split(&self, word: &str) -> Option<Vec<String>> {
        let chars: Vec<char> = word.chars().collect();
        // of each beginning of the word: in how many ways it is names, and the last name of one of them
        let mut ways: Vec<(usize, usize)> = vec![(1, 0)];
        for end in 1..=chars.len() {
            let mut found = (0usize, 0);
            for start in 0..end {
                if ways[start].0 == 0 {
                    continue;
                }
                let piece: String = chars[start..end].iter().collect();
                // `e` at the end of the word: e^x, or e
                // `λI`: the identity, where the definition does not declare `I` (Language.md 2.5)
                let single = end - start == 1
                    && (matches!(chars[start], 'π' | 'i')
                        || chars[start] == 'e' && end == chars.len()
                        || chars[start] == 'I' && !self.has("I"));
                if single || self.has(&piece) {
                    found = (found.0 + ways[start].0, start);
                }
            }
            ways.push(found);
        }
        if ways[chars.len()].0 != 1 {
            return None;
        }
        let (mut out, mut end) = (Vec::new(), chars.len());
        while end > 0 {
            let start = ways[end].1;
            out.push(chars[start..end].iter().collect::<String>());
            end = start;
        }
        out.reverse();
        (out.len() > 1).then_some(out)
    }
}

fn kind(line: &[Token], i: usize) -> Option<&T> {
    line.get(i).map(|t| &t.kind)
}

fn ident(t: &Token) -> Option<&str> {
    match &t.kind {
        T::Ident(s) => Some(s),
        _ => None,
    }
}

fn is_big(k: &T) -> bool {
    matches!(k, T::Sum | T::Prod)
}

/// The position after the bracket that closes the one at `i`.
fn closed(line: &[Token], i: usize) -> usize {
    let mut depth = 0usize;
    for (j, t) in line.iter().enumerate().skip(i) {
        match t.kind {
            T::LParen | T::LBracket | T::LBrace => depth += 1,
            T::RParen | T::RBracket | T::RBrace => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return j + 1;
                }
            }
            _ => {}
        }
    }
    line.len()
}

pub fn read(tokens: Vec<Token>, src: &str, file: &str, vocab: &dyn Vocabulary) -> (Vec<Token>, Vec<Diagnostic>) {
    let text: Vec<Vec<char>> = src.split('\n').map(|l| l.chars().collect()).collect();
    let (mut out, mut diags) = (Vec::with_capacity(tokens.len()), Vec::new());
    let mut from = 0;
    while from < tokens.len() {
        let top = |t: &Token| matches!(t.kind, T::Definition | T::Model | T::Graph | T::Category) && t.span.col == 1;
        let to = (from + 1..tokens.len())
            .find(|i| top(&tokens[*i]))
            .unwrap_or(tokens.len());
        let item = &tokens[from..to];
        from = to;
        if item[0].kind != T::Definition {
            out.extend_from_slice(item);
            continue;
        }
        let end_of_line = |t: &Token| matches!(t.kind, T::Newline | T::Indent | T::Dedent | T::Eof);
        let item = curried(spelled(item, file, &mut diags), file, &mut diags);
        let lines: Vec<&[Token]> = item.split_inclusive(end_of_line).collect();
        let names = Names::of(&lines);
        for (i, line) in lines.iter().enumerate() {
            // `uses D as o` and `o: x = e, …` (Language.md 11.10): the names bound are the component's, not this
            // definition's (an `e` there is a name, not Euler's number); only the expressions are read
            if i > 0 && ident(&line[0]) == Some("uses") && kind(line, 2) == Some(&T::As) {
                out.extend_from_slice(line);
                continue;
            }
            let bind_at = |k: usize| matches!((kind(line, k), kind(line, k + 1)), (Some(T::Ident(_)), Some(T::Eq)));
            if i > 0 && matches!(line[0].kind, T::Ident(_)) && kind(line, 1) == Some(&T::Colon) && bind_at(2) {
                out.extend_from_slice(&line[..2]);
                let mut k = 2;
                loop {
                    out.extend_from_slice(&line[k..k + 2]);
                    k += 2;
                    let mut depth = 0i32;
                    let mut j = k;
                    while j < line.len() && !end_of_line(&line[j]) {
                        match line[j].kind {
                            T::LParen | T::LBracket | T::LBrace => depth += 1,
                            T::RParen | T::RBracket | T::RBrace => depth -= 1,
                            T::Comma if depth == 0 => break,
                            _ => {}
                        }
                        j += 1;
                    }
                    let rhs = book_forms(&line[k..j], &names, file, &mut diags);
                    let mut reader = Reader {
                        names: &names,
                        vocab,
                        text: &text,
                        file,
                        integral: false,
                        out: Vec::new(),
                        diags: &mut diags,
                    };
                    reader.run(&rhs, Place::default());
                    out.append(&mut reader.out);
                    if j < line.len() && line[j].kind == T::Comma && bind_at(j + 1) {
                        out.push(line[j].clone());
                        k = j + 1;
                    } else {
                        out.extend_from_slice(&line[j..]);
                        break;
                    }
                }
                continue;
            }
            // a signature, `F : ℝ^X [m] → ℝ^X [m]` with or without `implemented by`: domains and units, no formula
            let signature = matches!((&line[0].kind, kind(line, 1)), (T::Ident(_), Some(T::Colon)))
                && line.iter().any(|t| t.kind == T::RightArrow)
                && !line.iter().any(|t| t.kind == T::DefAssign);
            let skipped = i == 0 || line[0].kind == T::Let || signature || line.iter().any(|t| t.kind == T::Implemented);
            let start = match skipped {
                true => line.len(),
                // the label of a constraint
                false if matches!((&line[0].kind, kind(line, 1)), (T::Ident(_), Some(T::Colon))) => 2,
                false => line.iter().position(|t| t.kind == T::DefAssign).map_or(0, |p| p + 1),
            };
            for (k, t) in line[..start].iter().enumerate() {
                // `let z = 1 + 2i`
                let unit = ident(t) == Some("i")
                    && line[0].kind == T::Let
                    && !names.has("i")
                    && matches!(
                        line[k - 1].kind,
                        T::Number(..) | T::Plus | T::Minus | T::Star | T::Dot | T::Eq
                    );
                let kind = if unit { T::Ident("ⅈ".into()) } else { t.kind.clone() };
                out.push(Token { kind, span: t.span });
            }
            let rhs = book_forms(&line[start..], &names, file, &mut diags);
            let mut reader = Reader {
                names: &names,
                vocab,
                text: &text,
                file,
                integral: line.iter().any(|t| t.kind == T::Integral),
                out: Vec::new(),
                diags: &mut diags,
            };
            reader.run(&rhs, Place::default());
            out.append(&mut reader.out);
        }
    }
    (out, diags)
}

/// The names of a definition as a book writes them (Language.md 2.5): `R² ≔ …` defines the name `R²` where `R` is
/// nothing else, `f_k(x) ≔ …` the function `f(k, x)`, and `f_3(2)` is `f(3, 2)`.
fn spelled(item: &[Token], file: &str, diags: &mut Vec<Diagnostic>) -> Vec<Token> {
    let end_of_line = |t: &Token| matches!(t.kind, T::Newline | T::Indent | T::Dedent | T::Eof);
    let lines: Vec<&[Token]> = item.split_inclusive(end_of_line).collect();
    let power = |line: &[Token], at: usize| match (kind(line, at), kind(line, at + 1), kind(line, at + 2)) {
        (Some(T::Ident(x)), Some(T::Caret), Some(T::Number(k, _))) if k.fract() == 0.0 && (2.0..=9.0).contains(k) => {
            let digit = ['²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][*k as usize - 2];
            Some((x.clone(), format!("{x}{digit}")))
        }
        _ => None,
    };
    // `let k ∈ {1, 2}`, `k ∈ K`: an index over a set, whose function is a value for each member
    let over_set = |name: &str| {
        lines.iter().filter(|l| matches!(l.first().map(|t| &t.kind), Some(T::Let))).any(|l| {
            l.iter().enumerate().any(|(i, t)| {
                ident(t) == Some(name)
                    && matches!(kind(l, i + 1), Some(T::Elem))
                    && match kind(l, i + 2) {
                        Some(T::LBrace) => true,
                        Some(T::Ident(set)) => !matches!(set.as_str(), "ℝ" | "ℤ" | "ℕ" | "ℂ" | "𝔹"),
                        _ => false,
                    }
            })
        })
    };
    let (mut powers, mut functions) = (HashMap::new(), HashSet::new());
    let mut plain = HashSet::new();
    for line in &lines {
        let Some(end) = line.iter().position(|t| t.kind == T::DefAssign) else {
            if matches!(line.first().map(|t| &t.kind), Some(T::Let)) {
                plain.extend(line.iter().filter_map(ident).map(str::to_string));
            }
            continue;
        };
        match power(line, 0) {
            Some((x, name)) if end == 3 => {
                powers.insert(x, name);
            }
            _ => {
                if let (Some(name), Some(T::LParen)) = (line.first().and_then(ident), kind(line, 1))
                    && let Some((base, sub)) = name.rsplit_once('_')
                    && !base.is_empty()
                    && !sub.is_empty()
                {
                    functions.insert(base.to_string());
                    if over_set(sub) {
                        diags.push(Diagnostic::new(
                            codes::AMBIGUOUS_NOTATION,
                            file,
                            line[0].span,
                            text!(
                                "`${function}(…)`: `${index}` is an index over a set, and `${base}` would have a value for each member; declare `${index} ∈ ℤ` for a function of a whole number, or write `${base}(…)` without the subscript",
                                function = name,
                                index = sub,
                                base
                            ),
                        ));
                    }
                }
                plain.extend(line[..end].iter().filter_map(ident).map(str::to_string));
            }
        }
    }
    powers.retain(|x, _| !plain.contains(x));
    let mut out = Vec::with_capacity(item.len());
    let mut i = 0;
    while i < item.len() {
        let t = &item[i];
        if let Some((x, name)) = power(item, i)
            && powers.get(&x) == Some(&name)
        {
            out.push(Token { kind: T::Ident(name), span: t.span });
            i += 3;
            continue;
        }
        if let (Some(name), Some(T::LParen)) = (ident(t), kind(item, i + 1))
            && let Some((base, sub)) = name.rsplit_once('_')
            && functions.contains(base)
            && !sub.is_empty()
        {
            let first = match sub.parse::<f64>() {
                Ok(v) => T::Number(v, sub.to_string()),
                Err(_) => T::Ident(sub.to_string()),
            };
            for kind in [T::Ident(base.to_string()), T::LParen, first, T::Comma] {
                out.push(Token { kind, span: t.span });
            }
            i += 2;
            continue;
        }
        out.push(t.clone());
        i += 1;
    }
    out
}

/// The parentheses opening at `open`: the index of the one that closes them and how many items they hold.
fn group(t: &[Token], open: usize) -> Option<(usize, usize)> {
    let (mut depth, mut commas, mut empty) = (0usize, 0usize, true);
    for (i, tok) in t.iter().enumerate().skip(open) {
        match tok.kind {
            T::LParen | T::LBracket | T::LBrace => depth += 1,
            T::RParen | T::RBracket | T::RBrace => {
                depth -= 1;
                if depth == 0 {
                    return Some((i, if empty { 0 } else { commas + 1 }));
                }
            }
            T::Comma if depth == 1 => commas += 1,
            T::Newline | T::Eof => return None,
            _ => {}
        }
        if i > open && depth >= 1 && !matches!(tok.kind, T::RParen) {
            empty = false;
        }
    }
    None
}

/// `Linear(A, c)(z) ≔ e`, its applications `Linear(W, b)(x)` and its specializations `L ≔ Linear(W, b)` (Language.md
/// 11.18): one function of all its variables, parameters first, as `f_k(x)` is `f(k, x)`.
fn curried(item: Vec<Token>, file: &str, diags: &mut Vec<Diagnostic>) -> Vec<Token> {
    let end_of_line = |k: Option<&T>| matches!(k, None | Some(T::Newline | T::Indent | T::Dedent | T::Eof));
    // the declarations: a name at the start of a line, two groups, `≔`
    let mut maps: HashMap<String, (usize, Vec<Token>)> = HashMap::new();
    for i in 0..item.len() {
        let starts = i == 0 || end_of_line(kind(&item, i - 1));
        if let (true, Some(name), Some(T::LParen)) = (starts, ident(&item[i]), kind(&item, i + 1))
            && let Some((c1, k)) = group(&item, i + 1)
            && kind(&item, c1 + 1) == Some(&T::LParen)
            && let Some((c2, _)) = group(&item, c1 + 1)
            && kind(&item, c2 + 1) == Some(&T::DefAssign)
        {
            maps.insert(name.to_string(), (k, item[c1 + 2..c2].to_vec()));
        }
    }
    if maps.is_empty() {
        return item;
    }
    let refuse = |diags: &mut Vec<Diagnostic>, at: Span, message: Text| {
        diags.push(Diagnostic::new(codes::FUNCTION, file, at, message));
    };
    let mut out = Vec::with_capacity(item.len());
    let mut i = 0;
    while i < item.len() {
        let t = &item[i];
        // `L ≔ Linear(W, b)`: the function `L(z) ≔ Linear(W, b, z)`
        if (i == 0 || end_of_line(kind(&item, i - 1)))
            && let (Some(_), Some(T::DefAssign)) = (ident(t), kind(&item, i + 1))
            && let Some(name) = item.get(i + 2).and_then(ident)
            && let Some((k, args)) = maps.get(name)
            && kind(&item, i + 3) == Some(&T::LParen)
            && let Some((c, n)) = group(&item, i + 3)
            && n == *k
            && end_of_line(kind(&item, c + 1))
        {
            out.push(t.clone());
            out.push(Token { kind: T::LParen, span: t.span });
            out.extend(args.iter().cloned());
            out.push(Token { kind: T::RParen, span: t.span });
            out.push(item[i + 1].clone());
            out.extend_from_slice(&item[i + 2..c]);
            out.push(Token { kind: T::Comma, span: item[c].span });
            out.extend(args.iter().cloned());
            out.push(item[c].clone());
            i = c + 1;
            continue;
        }
        if let (Some(name), Some(T::LParen)) = (ident(t), kind(&item, i + 1))
            && let Some((k, args)) = maps.get(name)
            && let Some((c1, n1)) = group(&item, i + 1)
        {
            let arity = args.iter().filter(|a| a.kind == T::Comma).count() + 1;
            if kind(&item, c1 + 1) == Some(&T::LParen)
                && let Some((c2, _)) = group(&item, c1 + 1)
            {
                // `Linear(W, b)(x)`: `Linear(W, b, x)`
                if n1 != *k {
                    refuse(
                        diags,
                        t.span,
                        text!(
                            "`${name}` is chosen by ${count} parameters, then applied: `${name}(…)(…)` with ${count} items in the first parentheses (Language.md 11.18)",
                            name,
                            count = *k
                        ),
                    );
                }
                out.extend_from_slice(&item[i..c1]);
                out.push(Token { kind: T::Comma, span: item[c1 + 1].span });
                out.extend_from_slice(&item[c1 + 2..=c2]);
                i = c2 + 1;
                continue;
            }
            if n1 != k + arity {
                // the parameters alone, neither applied nor named
                refuse(
                    diags,
                    t.span,
                    text!(
                        "`${name}(…)` with its parameters alone is a map: apply it, `${name}(…)(x)`, or name it on a line of its own, `L ≔ ${name}(…)` (Language.md 11.18)",
                        name
                    ),
                );
            }
        }
        out.push(t.clone());
        i += 1;
    }
    out
}

/// The dots and the signs `±`, `∓` of the formula on the right of `≔` (Language.md 2.5).
fn book_forms(line: &[Token], names: &Names, file: &str, diags: &mut Vec<Diagnostic>) -> Vec<Token> {
    let mut line = line.to_vec();
    for _ in 0..8 {
        let Some(at) = line.iter().position(|t| t.kind == T::Ellipsis) else { break };
        match dots(&line, at, names) {
            Some(written) => line = written,
            None => {
                diags.push(Diagnostic::new(
                    codes::AMBIGUOUS_NOTATION,
                    file,
                    line[at].span,
                    text!(
                        "the terms around `⋯` do not give the general term: two terms before the dots that differ only in a number growing by one and the last term after them, or three terms in an arithmetic progression; or write `Σ_{k=1}^n …`, `Π_{k=1}^n …`"
                    ),
                ));
                // the dots and the sign after them, without a second error
                line.remove(at);
                if matches!(line.get(at).map(|t| &t.kind), Some(T::Plus | T::Star | T::Dot)) {
                    line.remove(at);
                }
                break;
            }
        }
    }
    if !line.iter().any(|t| matches!(t.kind, T::PlusMinus | T::MinusPlus)) {
        return line;
    }
    // `p ± q` is `(p + q, p − q)`: all the signs change together
    let end = line.iter().rposition(|t| !matches!(t.kind, T::Newline | T::Indent | T::Dedent | T::Eof)).map_or(0, |e| e + 1);
    let span = line[0].span;
    let signed = |upper: bool| {
        line[..end].iter().map(move |t| {
            let kind = match (&t.kind, upper) {
                (T::PlusMinus, true) | (T::MinusPlus, false) => T::Plus,
                (T::PlusMinus, false) | (T::MinusPlus, true) => T::Minus,
                (k, _) => k.clone(),
            };
            Token { kind, span: t.span }
        })
    };
    let mut out = vec![Token { kind: T::Ident("vector".into()), span }, Token { kind: T::LParen, span }];
    out.extend(signed(true));
    out.push(Token { kind: T::Comma, span });
    out.extend(signed(false));
    out.push(Token { kind: T::RParen, span });
    out.extend_from_slice(&line[end..]);
    out
}

/// A linear combination of names and a number (the name ""), read from the tokens of a term.
type Linear = std::collections::BTreeMap<String, f64>;

fn linear(tokens: &[Token]) -> Option<Linear> {
    fn sum(t: &[Token], i: &mut usize) -> Option<Linear> {
        let mut total = product(t, i)?;
        while let Some(sign) = t.get(*i).and_then(|t| match t.kind {
            T::Plus => Some(1.0),
            T::Minus => Some(-1.0),
            _ => None,
        }) {
            *i += 1;
            for (k, v) in product(t, i)? {
                *total.entry(k).or_default() += sign * v;
            }
        }
        Some(total)
    }
    fn product(t: &[Token], i: &mut usize) -> Option<Linear> {
        let mut total = factor(t, i)?;
        while matches!(t.get(*i).map(|t| &t.kind), Some(T::Star | T::Dot | T::Number(..) | T::Ident(_) | T::LParen)) {
            if matches!(t[*i].kind, T::Star | T::Dot) {
                *i += 1;
            }
            let other = factor(t, i)?;
            let number = |l: &Linear| l.keys().all(String::is_empty).then(|| l.get("").copied().unwrap_or(0.0));
            total = match (number(&total), number(&other)) {
                (Some(c), _) => other.into_iter().map(|(k, v)| (k, c * v)).collect(),
                (_, Some(c)) => total.into_iter().map(|(k, v)| (k, c * v)).collect(),
                _ => return None,
            };
        }
        Some(total)
    }
    fn factor(t: &[Token], i: &mut usize) -> Option<Linear> {
        let token = t.get(*i)?;
        *i += 1;
        match &token.kind {
            T::Number(v, _) => Some(Linear::from([(String::new(), *v)])),
            T::Ident(n) if !matches!(t.get(*i).map(|t| &t.kind), Some(T::LParen | T::Caret | T::Underscore)) => {
                Some(Linear::from([(n.clone(), 1.0)]))
            }
            T::Minus => Some(factor(t, i)?.into_iter().map(|(k, v)| (k, -v)).collect()),
            T::LParen => {
                let inside = sum(t, i)?;
                (t.get(*i)?.kind == T::RParen).then(|| *i += 1)?;
                Some(inside)
            }
            _ => None,
        }
    }
    let mut i = 0;
    let found = sum(tokens, &mut i)?;
    (i == tokens.len()).then_some(found)
}

/// The tokens of a linear combination, `k − 1`.
fn linear_tokens(l: &Linear, span: Span) -> Vec<Token> {
    let mut out = Vec::new();
    let number = |v: f64| T::Number(v, format!("{v}"));
    for (name, v) in l.iter().filter(|(_, v)| **v != 0.0) {
        if *v < 0.0 || !out.is_empty() {
            out.push(Token { kind: if *v < 0.0 { T::Minus } else { T::Plus }, span });
        }
        if name.is_empty() || v.abs() != 1.0 {
            out.push(Token { kind: number(v.abs()), span });
        }
        if !name.is_empty() {
            if v.abs() != 1.0 {
                out.push(Token { kind: T::Star, span });
            }
            out.push(Token { kind: T::Ident(name.clone()), span });
        }
    }
    if out.is_empty() {
        out.push(Token { kind: number(0.0), span });
    }
    out
}

/// The formula with the sum or the product that the dots at `at` stand for, where the terms show the general term.
fn dots(line: &[Token], at: usize, names: &Names) -> Option<Vec<Token>> {
    let opens = |k: &T| matches!(k, T::LParen | T::LBracket | T::LBrace);
    let shuts = |k: &T| matches!(k, T::RParen | T::RBracket | T::RBrace);
    let last = line.iter().rposition(|t| !matches!(t.kind, T::Newline | T::Indent | T::Dedent | T::Eof))? + 1;
    // the innermost group around the dots
    let (mut start, mut depth) = (0, 0i32);
    for i in (0..at).rev() {
        depth += i32::from(shuts(&line[i].kind)) - i32::from(opens(&line[i].kind));
        if depth < 0 {
            start = i + 1;
            break;
        }
    }
    let (mut end, mut depth) = (last, 0i32);
    for (i, t) in line.iter().enumerate().take(last).skip(at + 1) {
        depth += i32::from(opens(&t.kind)) - i32::from(shuts(&t.kind));
        if depth < 0 {
            end = i;
            break;
        }
    }
    // the separators of the terms of a sum, outside any bracket
    let top = |from: usize, to: usize| -> Vec<usize> {
        let mut depth = 0i32;
        (from..to)
            .filter(|&i| {
                depth += i32::from(opens(&line[i].kind)) - i32::from(shuts(&line[i].kind));
                depth == 0 && matches!(line[i].kind, T::Plus | T::Minus) && i > from
            })
            .collect()
    };
    let factor_before = |e: usize| -> Option<usize> {
        match line.get(e.checked_sub(1)?)?.kind {
            T::RParen => {
                let mut depth = 0i32;
                (start..e).rev().find(|&i| {
                    depth += i32::from(shuts(&line[i].kind)) - i32::from(opens(&line[i].kind));
                    depth == 0
                })
            }
            T::Ident(_) | T::Number(..) => Some(e - 1),
            _ => None,
        }
    };
    let sum = kind(line, at.wrapping_sub(1)) == Some(&T::Plus) && kind(line, at + 1) == Some(&T::Plus);
    let (first, second, after) = if sum {
        let before = top(start, at - 1);
        let (&s2, rest) = before.split_last()?;
        (line[s2].kind == T::Plus).then_some(())?;
        let s1 = rest.last().map_or(start, |s| s + 1);
        let after_end = top(at + 2, end).first().copied().unwrap_or(end);
        (s1..s2, s2 + 1..at - 1, at + 2..after_end)
    } else {
        let s2 = factor_before(at)?;
        let gap = usize::from(matches!(kind(line, s2.wrapping_sub(1)), Some(T::Star | T::Dot)));
        let s1 = factor_before(s2 - gap)?;
        let from = at + 1 + usize::from(matches!(kind(line, at + 1), Some(T::Star | T::Dot)));
        let to = match kind(line, from)? {
            T::LParen => closed(line, from),
            T::Ident(_) | T::Number(..) => from + 1,
            _ => return None,
        };
        (s1..s2 - gap, s2..at, from..to)
    };
    if first.is_empty() || second.is_empty() || after.is_empty() {
        return None;
    }
    let span = line[at].span;
    let used: HashSet<&str> = line.iter().filter_map(ident).collect();
    let var = ["k", "j", "i", "m", "l", "p", "q"].into_iter().find(|v| !names.has(v) && !used.contains(v))?.to_string();
    let tok = |kind: T| Token { kind, span };
    let num = |v: f64| tok(T::Number(v, format!("{v}")));
    let big = tok(if sum { T::Sum } else { T::Prod });
    let (t1, t2, tn) = (&line[first.clone()], &line[second], &line[after.clone()]);
    let mut written: Vec<Token> = Vec::new();
    // three terms in an arithmetic progression: Σ_{k=0}^{m} (t₁ + d k)
    if let (Some(l1), Some(l2), Some(ln)) = (linear(t1), linear(t2), linear(tn)) {
        let minus = |a: &Linear, b: &Linear| -> Linear {
            let mut out = a.clone();
            for (k, v) in b {
                *out.entry(k.clone()).or_default() -= v;
            }
            out.retain(|_, v| *v != 0.0);
            out
        };
        let step = minus(&l2, &l1);
        if let ([(name, d)], Some(m)) = (step.iter().collect::<Vec<_>>().as_slice(), Some(minus(&ln, &l1)))
            && name.is_empty()
        {
            let d = **d;
            let count: Linear = m.into_iter().map(|(k, v)| (k, v / d)).collect();
            written.extend([big.clone(), tok(T::Underscore), tok(T::LBrace), tok(T::Ident(var.clone())), tok(T::Eq), num(0.0)]);
            written.extend([tok(T::RBrace), tok(T::Caret), tok(T::LBrace)]);
            written.extend(linear_tokens(&count, span));
            written.extend([tok(T::RBrace), tok(T::LParen), tok(T::LParen)]);
            written.extend_from_slice(t1);
            written.extend([tok(T::RParen), tok(if d < 0.0 { T::Minus } else { T::Plus }), num(d.abs()), tok(T::Star)]);
            written.extend([tok(T::Ident(var.clone())), tok(T::RParen)]);
        }
    }
    // two terms that differ in a number growing by one, and the last one: Σ_{k=a}^{n} t(k)
    if written.is_empty() {
        if t1.len() != t2.len() || t1.len() != tn.len() {
            return None;
        }
        let (mut term, mut limits) = (Vec::new(), None::<(f64, T)>);
        let digits = |s: &str| (!s.is_empty() && s.chars().all(|c| c.is_ascii_digit())).then(|| s.parse::<f64>().ok()).flatten();
        for ((a, b), c) in t1.iter().zip(t2).zip(tn) {
            if a.kind == b.kind && b.kind == c.kind {
                term.push(a.clone());
                continue;
            }
            let (low, upper, kind) = match (&a.kind, &b.kind, &c.kind) {
                (T::Number(x, _), T::Number(y, _), last) if *y == x + 1.0 && matches!(last, T::Number(..) | T::Ident(_)) => {
                    (*x, last.clone(), T::Ident(var.clone()))
                }
                (T::Ident(x), T::Ident(y), T::Ident(z)) => {
                    let (x, y, z) = (&plain(x), &plain(y), &plain(z));
                    let common = x.chars().zip(y.chars()).take_while(|(p, q)| p == q).count();
                    let prefix: String = x.chars().take(common).collect();
                    let (sx, sy) = (&x[prefix.len()..], &y[prefix.len()..]);
                    let sz = z.strip_prefix(prefix.as_str())?;
                    let (lx, ly) = (digits(sx)?, digits(sy)?);
                    if ly != lx + 1.0 || !prefix.ends_with('_') || sz.is_empty() {
                        return None;
                    }
                    let upper = match digits(sz) {
                        Some(v) => T::Number(v, sz.to_string()),
                        None => T::Ident(sz.to_string()),
                    };
                    (lx, upper, T::Ident(format!("{prefix}{var}")))
                }
                _ => return None,
            };
            if limits.as_ref().is_some_and(|(l, u)| *l != low || *u != upper) {
                return None;
            }
            limits = Some((low, upper));
            term.push(Token { kind, span: a.span });
        }
        let (low, upper) = limits?;
        written.extend([big, tok(T::Underscore), tok(T::LBrace), tok(T::Ident(var.clone())), tok(T::Eq), num(low)]);
        written.extend([tok(T::RBrace), tok(T::Caret), tok(T::LBrace), tok(upper), tok(T::RBrace), tok(T::LParen)]);
        written.extend(term);
        written.push(tok(T::RParen));
    }
    // the sum is one factor: `α(α − 1)⋯(α − k + 1)/k!` divides the product
    let mut out = line[..first.start].to_vec();
    out.push(tok(T::LParen));
    out.extend(written);
    out.push(tok(T::RParen));
    out.extend_from_slice(&line[after.end..]);
    Some(out)
}

/// `e₁` as `e_1`: the digits below the line after an underscore.
fn plain(s: &str) -> String {
    let cut = s.trim_end_matches(|c| ('₀'..='₉').contains(&c));
    let sub: String = s[cut.len()..].chars().map(|c| char::from(b'0' + (c as u32 - '₀' as u32) as u8)).collect();
    if sub.is_empty() { s.to_string() } else { format!("{cut}_{sub}") }
}

/// `x` of `x̄`, `y` of `ȳ`: the name under a bar.
fn barred(word: &str) -> Option<String> {
    if let Some(base) = word.strip_suffix('\u{304}') {
        return Some(base.to_string());
    }
    let mut chars = word.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else { return None };
    let at = "āēīōūȳĀĒĪŌŪȲ".chars().position(|b| b == c)?;
    "aeiouyAEIOUY".chars().nth(at).map(String::from)
}

/// Where the words being read are.
#[derive(Clone, Copy, Default)]
struct Place {
    /// in the parentheses of a call, where `name = …` is a role
    call: bool,
    /// in a matrix, where a space separates two elements
    matrix: bool,
}

struct Reader<'a> {
    names: &'a Names,
    vocab: &'a dyn Vocabulary,
    text: &'a [Vec<char>],
    file: &'a str,
    /// an integral in the line: `dx` is its differential
    integral: bool,
    out: Vec<Token>,
    diags: &'a mut Vec<Diagnostic>,
}

impl Reader<'_> {
    fn push(&mut self, kind: T, span: Span) {
        self.out.push(Token { kind, span });
    }

    /// Whether a space, or the beginning of the line, is before the token.
    fn spaced(&self, t: &Token) -> bool {
        let before = (t.span.col as usize).checked_sub(2);
        before.is_none_or(|c| {
            self.text
                .get(t.span.line as usize - 1)
                .and_then(|l| l.get(c))
                .is_none_or(|c| c.is_whitespace())
        })
    }

    fn ambiguous(&mut self, span: Span, msg: Text) {
        self.diags
            .push(Diagnostic::new(codes::AMBIGUOUS_NOTATION, self.file, span, msg));
    }

    /// What is printed from `from` up to `to`.
    fn printed(&self, from: &Token, to: &Token) -> String {
        let Some(line) = self.text.get(from.span.line as usize - 1) else {
            return String::new();
        };
        let end = if to.span.line == from.span.line {
            to.span.col as usize - 1
        } else {
            line.len()
        };
        line.get(from.span.col as usize - 1..end.min(line.len()))
            .unwrap_or_default()
            .iter()
            .collect::<String>()
            .trim()
            .to_string()
    }

    fn is_differential(&self, word: &str) -> bool {
        self.integral && word.strip_prefix('d').is_some_and(|v| self.names.has(v))
    }

    fn known(&self, name: &str) -> bool {
        self.names.has(name)
            || self.vocab.transformation(name).is_some()
            || matches!(
                name,
                "e" | "i" | "π" | "pi" | "ⅈ" | "im" | "∞" | "inf" | "integral" | "∛" | "⟨" | "mod"
            )
            || self.is_differential(name)
    }

    /// The end of what belongs to the factor before `i`: subscripts, powers, transposes, indices.
    fn postfix(&self, line: &[Token], mut i: usize) -> usize {
        loop {
            i = match kind(line, i) {
                Some(T::Caret | T::Underscore) => match kind(line, i + 1) {
                    Some(T::LBrace | T::LParen) => closed(line, i + 1),
                    Some(T::Minus) => i + 3,
                    Some(_) => i + 2,
                    None => return i,
                },
                Some(T::Transpose | T::Adjoint | T::Inverse | T::PseudoInv | T::Prime | T::Bang) => i + 1,
                Some(T::LBracket) if !self.spaced(&line[i]) => closed(line, i),
                _ => return i.min(line.len()),
            };
        }
    }

    /// Whether what was written last is the upper limit of an integral or of a sum.
    fn after_limit(&self) -> bool {
        let mut i = self.out.len();
        let back = |i: usize| -> Option<usize> {
            let k = &self.out.get(i.checked_sub(1)?)?.kind;
            if *k != T::RBrace {
                return Some(i - 1);
            }
            let mut depth = 0usize;
            (0..i).rev().find(|j| {
                match self.out[*j].kind {
                    T::RBrace => depth += 1,
                    T::LBrace => depth -= 1,
                    _ => {}
                }
                depth == 0
            })
        };
        for sign in [T::Caret, T::Underscore] {
            let Some(limit) = back(i) else { return false };
            let signed = limit > 0 && matches!(self.out[limit - 1].kind, T::Minus | T::Plus);
            let at = limit - usize::from(signed);
            if at == 0 || self.out[at - 1].kind != sign {
                return false;
            }
            i = at - 1;
        }
        i > 0 && matches!(self.out[i - 1].kind, T::Integral | T::Sum | T::Prod)
    }

    /// Whether what was written last is a declared name, not a function, as an exponent: `λ^n (a + b)` is a product.
    fn after_power(&self) -> bool {
        let (name, before) = match self.out.as_slice() {
            [.., a, b, Token { kind: T::Ident(n), .. }] if b.kind == T::Minus => (n, a),
            [.., a, Token { kind: T::Ident(n), .. }] => (n, a),
            _ => return false,
        };
        before.kind == T::Caret && self.names.has(name) && !self.names.functions.contains(name)
    }

    /// The sign of the product before a parenthesis that this reading adds, where a name would take it as its argument.
    fn times(&mut self, place: Place, span: Span) {
        let factor = matches!(
            self.out.last().map(|t| &t.kind),
            Some(
                T::Ident(_)
                    | T::Number(..)
                    | T::RParen
                    | T::RBracket
                    | T::Transpose
                    | T::Adjoint
                    | T::Inverse
                    | T::PseudoInv
                    | T::Prime
                    | T::Bang
            )
        );
        if !factor || place.matrix {
            return;
        }
        if !self.after_limit() {
            self.push(T::Star, span);
        } else if let Some(Token {
            kind: T::Ident(_),
            span,
        }) = self.out.last().cloned()
        {
            let limit = self.out.pop().expect("a limit");
            self.push(T::LBrace, span);
            self.out.push(limit);
            self.push(T::RBrace, span);
        }
    }

    fn run(&mut self, line: &[Token], place: Place) {
        let mut i = 0;
        while i < line.len() {
            i = self.step(line, i, place);
        }
    }

    fn step(&mut self, line: &[Token], i: usize, place: Place) -> usize {
        let t = &line[i];
        match &t.kind {
            // the subscripts of names and the binder of a sum are read as they are, the limits of an integral are formulas
            T::Underscore if matches!(kind(line, i + 1), Some(T::LBrace)) => {
                let end = closed(line, i + 1);
                if i > 0 && matches!(line[i - 1].kind, T::Integral) {
                    self.out.extend_from_slice(&line[i..i + 2]);
                    self.run(&line[i + 2..end], place);
                } else {
                    self.out.extend_from_slice(&line[i..end]);
                }
                end
            }
            T::Underscore => {
                let end = (i + 2).min(line.len());
                self.out.extend_from_slice(&line[i..end]);
                end
            }
            T::LParen => {
                // the limit of a sum before a parenthesis is not a function
                if self.after_limit() {
                    self.times(place, t.span);
                } else if self.after_power() {
                    self.push(T::Star, t.span);
                }
                let end = closed(line, i);
                self.out.push(t.clone());
                let call = matches!(i.checked_sub(1).map(|p| &line[p].kind), Some(T::Ident(_)));
                self.run(&line[i + 1..end], Place { call, matrix: false });
                end
            }
            T::LBracket => {
                let end = closed(line, i);
                // `2 [h]`, `3 [km/h]`: a unit after a number, its names no symbols (Language.md 2.3)
                if i > 0 && matches!(line[i - 1].kind, T::Number(..)) && self.unit_in_brackets(&line[i + 1..end]) {
                    self.out.extend_from_slice(&line[i..end]);
                    return end;
                }
                let literal =
                    i == 0 || self.spaced(t) || !matches!(line[i - 1].kind, T::Ident(_) | T::RParen | T::RBracket);
                if literal && end > i + 1 && line[end - 1].kind == T::RBracket {
                    self.bracket(line, i, end, place);
                } else {
                    self.out.push(t.clone());
                    self.run(&line[i + 1..end], Place::default());
                }
                end
            }
            // `/2h`: is h above or below the line?
            T::Number(..)
                if i > 0
                    && line[i - 1].kind == T::Slash
                    && matches!(kind(line, i + 1), Some(T::Ident(w)) if !BARE.contains(&w.as_str()))
                    && !self.spaced(&line[i + 1]) =>
            {
                let (number, factors) = (self.printed(t, &line[i + 1]), self.printed(&line[i + 1], line.get(i + 2).unwrap_or(&line[i + 1])));
                let factors = if factors.is_empty() { ident(&line[i + 1]).unwrap_or_default().to_string() } else { factors };
                self.ambiguous(
                    t.span,
                    text!(
                        "`/${number}${factors}` can be read in two ways: write `/(${number} ${factors})` below the line, or `/${number} · ${factors}` above it",
                        number,
                        factors
                    ),
                );
                self.out.push(t.clone());
                i + 1
            }
            T::Ident(word) => {
                if place.call && matches!(kind(line, i + 1), Some(T::Eq)) {
                    self.out.push(t.clone());
                    return i + 1;
                }
                self.word(line, i, word, place)
            }
            _ => {
                self.out.push(t.clone());
                i + 1
            }
        }
    }

    /// `[…]` that is not an index: a matrix, whose elements a space separates, or the parentheses of a book around one
    /// formula, `1/2 [(a − b)² + c]`. A sign with a space on both sides is of a difference.
    /// Whether `inside` (a bracket's tokens and its `]`) is a unit: names, none a symbol of the definition, joined by
    /// `/` or `·`, each with a power (Language.md 2.3).
    fn unit_in_brackets(&self, inside: &[Token]) -> bool {
        let Some((last, words)) = inside.split_last() else { return false };
        if last.kind != T::RBracket || words.is_empty() {
            return false;
        }
        let mut k = 0;
        loop {
            match words.get(k).map(|t| &t.kind) {
                Some(T::Ident(n)) if !self.names.has(n) => {}
                Some(T::In | T::Min) => {}
                _ => return false,
            }
            k += 1;
            if matches!(words.get(k).map(|t| &t.kind), Some(T::Caret))
                && matches!(words.get(k + 1).map(|t| &t.kind), Some(T::Number(..)))
            {
                k += 2;
            }
            match words.get(k).map(|t| &t.kind) {
                None => return true,
                Some(T::Slash | T::Dot) => k += 1,
                _ => return false,
            }
        }
    }

    fn bracket(&mut self, line: &[Token], i: usize, end: usize, place: Place) {
        let inside = &line[i + 1..end - 1];
        let binary = |k: &T| {
            matches!(
                k,
                T::Plus | T::Minus | T::Star | T::Slash | T::Dot | T::Cross | T::Hadamard
            )
        };
        let (mut elements, mut first, mut depth, mut rows, mut plain) = (Vec::new(), 0, 0usize, false, true);
        for (k, t) in inside.iter().enumerate() {
            let before = k.checked_sub(1).map(|p| &inside[p].kind);
            if depth == 0 && k > first {
                let after_space = inside.get(k + 1).is_none_or(|n| self.spaced(n));
                let joined = before.is_some_and(|b| binary(b) || matches!(b, T::Caret | T::Underscore | T::Sqrt))
                    || before
                        .is_some_and(|b| matches!(b, T::Ident(f) if BARE.contains(&f.as_str()) && !self.names.has(f)))
                    || k >= 2
                        && matches!(before, Some(T::Number(..) | T::Inverse))
                        && matches!(&inside[k - 2].kind, T::Caret)
                        && matches!(k.checked_sub(3).map(|p| &inside[p].kind), Some(T::Ident(f)) if BARE.contains(&f.as_str()));
                let separates = matches!(t.kind, T::Semicolon | T::Newline);
                if separates || self.spaced(t) && !joined && !(binary(&t.kind) && after_space) {
                    elements.push(first..k);
                    first = k + usize::from(separates);
                    rows |= separates;
                }
            }
            match t.kind {
                T::LParen | T::LBracket | T::LBrace => depth += 1,
                T::RParen | T::RBracket | T::RBrace => depth = depth.saturating_sub(1),
                T::Comma | T::Colon if depth == 0 => plain = false,
                _ => {}
            }
        }
        elements.push(first..inside.len());
        elements.retain(|e| !e.is_empty());
        let span = line[i].span;
        let after = i > 0 && !binary(&line[i - 1].kind);
        let one = elements.len() == 1 && !rows && inside.iter().any(|t| matches!(t.kind, T::Ident(_)));
        // a set, an interval, or an index after a space
        if !plain || after && elements.len() == 1 && !one {
            self.out.push(line[i].clone());
            self.run(inside, Place::default());
            self.out.push(line[end - 1].clone());
            return;
        }
        self.times(place, span);
        if one {
            self.push(T::LParen, span);
            self.run(inside, Place::default());
            self.push(T::RParen, span);
            return;
        }
        self.out.push(line[i].clone());
        let mut from = 0;
        for e in elements {
            // the ends of the rows
            self.out.extend_from_slice(&inside[from..e.start]);
            from = e.end;
            let element = &inside[e];
            let (mut depth, mut sum) = (0usize, false);
            for (k, t) in element.iter().enumerate() {
                match &t.kind {
                    T::LParen | T::LBracket | T::LBrace => depth += 1,
                    T::RParen | T::RBracket | T::RBrace => depth = depth.saturating_sub(1),
                    k2 if depth == 0 && k > 0 && binary(k2) && !matches!(element[k - 1].kind, T::Caret) => sum = true,
                    _ => {}
                }
            }
            if sum {
                self.push(T::LParen, element[0].span);
                self.run(element, Place::default());
                self.push(T::RParen, element[0].span);
            } else {
                self.run(
                    element,
                    Place {
                        call: false,
                        matrix: true,
                    },
                );
            }
        }
        self.out.extend_from_slice(&inside[from..]);
        self.out.push(line[end - 1].clone());
    }

    fn word(&mut self, line: &[Token], i: usize, word: &str, place: Place) -> usize {
        let t = &line[i];
        let next = kind(line, i + 1);
        // `u = g at t = 0` (Language.md 8.15), whatever `a` is
        if word == "at" && matches!(next, Some(T::Ident(n)) if n == "t") && kind(line, i + 2) == Some(&T::Eq) {
            self.push(t.kind.clone(), t.span);
            return i + 1;
        }
        // `x̄` is the mean of `x`, where the definition does not declare it
        if let Some(base) = barred(word)
            && !self.names.has(word)
            && self.names.has(&base)
        {
            self.times(place, t.span);
            for kind in [T::LParen, T::Ident("mean".into()), T::LParen, T::Ident(base.clone()), T::RParen, T::RParen] {
                self.push(kind, t.span);
            }
            return self.before_parenthesis(line, i + 1, place);
        }
        // `I(y ≠ ŷ)` is the indicator, `C(n, k)` the binomial coefficient, where the definition does not declare them
        if next == Some(&T::LParen) && !self.names.has(word) {
            let instead = match word {
                "I" => Some("𝟙"),
                "C" => Some("binom"),
                _ => None,
            };
            if let Some(instead) = instead {
                self.push(T::Ident(instead.into()), t.span);
                return i + 1;
            }
        }
        if !self.names.has(word) {
            if BARE.contains(&word) {
                return self.function(line, i, word, place);
            }
            match word {
                "e" if next != Some(&T::Caret) => {
                    self.times(place, t.span);
                    for k in [
                        T::LParen,
                        T::Ident("exp".into()),
                        T::LParen,
                        T::Number(1.0, "1".into()),
                        T::RParen,
                        T::RParen,
                    ] {
                        self.push(k, t.span);
                    }
                    return self.before_parenthesis(line, i + 1, place);
                }
                "i" => {
                    self.push(T::Ident("ⅈ".into()), t.span);
                    return self.before_parenthesis(line, i + 1, place);
                }
                "π" => {
                    self.out.push(t.clone());
                    return self.before_parenthesis(line, i + 1, place);
                }
                _ => {}
            }
        }
        if !self.known(word) {
            // `∫ x dx` printed without its space
            if self.integral {
                let cut = word.char_indices().skip(1).find(|(at, _)| {
                    let (head, tail) = word.split_at(*at);
                    self.is_differential(tail) && (self.names.has(head) || self.names.split(head).is_some())
                });
                if let Some((at, _)) = cut {
                    let (head, tail) = word.split_at(at);
                    let (head, tail) = (head.to_string(), tail.to_string());
                    match self.names.split(&head) {
                        Some(names) => {
                            self.together(&names, &[], t.span, place);
                        }
                        None => self.push(T::Ident(head), t.span),
                    }
                    self.push(T::Ident(tail), t.span);
                    return i + 1;
                }
            }
            // `df/dx` is a derivative, also where `d` is declared: `derivative::resolve` says what is wrong with it
            let slash = |k: Option<&T>| k == Some(&T::Slash);
            let quotient = word.strip_prefix('d').is_some_and(|v| self.names.has(v))
                && (slash(next) || slash(i.checked_sub(1).and_then(|p| kind(line, p))));
            if !quotient && let Some(names) = self.names.split(word) {
                return self.product(line, i, &names, place);
            }
        }
        self.out.push(t.clone());
        i + 1
    }

    /// A constant before a parenthesis is a factor, not a function.
    fn before_parenthesis(&mut self, line: &[Token], i: usize, place: Place) -> usize {
        if matches!(kind(line, i), Some(T::LParen)) && !place.matrix {
            self.push(T::Star, line[i].span);
        }
        i
    }

    /// The names written together at `i`, with what belongs to the last one.
    fn product(&mut self, line: &[Token], i: usize, names: &[String], place: Place) -> usize {
        let t = &line[i];
        let mut end = self.postfix(line, i + 1);
        // `4/3πr³`, `1/2πσ`: above or below the line?
        if i >= 2 && matches!(line[i - 1].kind, T::Number(..)) && line[i - 2].kind == T::Slash && !self.spaced(t) {
            let (number, all) = (
                self.printed(&line[i - 1], t),
                self.printed(t, line.get(end).unwrap_or(t)),
            );
            let word = names.concat();
            let all = if all.is_empty() { word } else { all };
            self.ambiguous(
                line[i - 1].span,
                text!(
                    "`/${number}${factors}` can be read in two ways: write `/(${number} ${factors})` below the line, or `/${number} · ${factors}` above it",
                    number,
                    factors = all
                ),
            );
        }
        let last = names.last().expect("two names or more");
        // `kf(x)`: the function takes its argument
        if matches!(kind(line, end), Some(T::LParen))
            && (self.names.functions.contains(last) || self.vocab.transformation(last).is_some())
        {
            end = self.postfix(line, closed(line, end));
        }
        self.together(names, &line[i + 1..end], t.span, place);
        self.before_parenthesis(line, end, place)
    }

    fn together(&mut self, names: &[String], rest: &[Token], span: Span, place: Place) {
        self.times(place, span);
        self.push(T::LParen, span);
        for (k, n) in names.iter().enumerate() {
            if k > 0 {
                self.push(T::Star, span);
            }
            if n == "e" && !self.names.has("e") && !matches!(rest.first().map(|t| &t.kind), Some(T::Caret)) {
                for k in [T::Ident("exp".into()), T::LParen, T::Number(1.0, "1".into()), T::RParen] {
                    self.push(k, span);
                }
                continue;
            }
            let name = if n == "i" && !self.names.has("i") { "ⅈ" } else { n };
            self.push(T::Ident(name.to_string()), span);
        }
        self.run(rest, Place::default());
        self.push(T::RParen, span);
    }

    /// `sin x`, `sin² x`, `sin⁻¹ x`, `ln n`: the function with its argument in parentheses.
    fn function(&mut self, line: &[Token], i: usize, name: &str, place: Place) -> usize {
        let t = &line[i];
        let (mut name, mut at) = (name, i + 1);
        let mut power: &[Token] = &[];
        if matches!(kind(line, at), Some(T::Inverse))
            && let Some((_, inverse)) = INVERSES.iter().find(|(f, _)| *f == name)
        {
            (name, at) = (inverse, at + 1);
        }
        if matches!(kind(line, at), Some(T::Caret)) && matches!(kind(line, at + 1), Some(T::Number(..))) {
            (power, at) = (&line[at..at + 2], at + 2);
        }
        let name_token = |r: &mut Self| r.push(T::Ident(name.to_string()), t.span);
        if matches!(kind(line, at), Some(T::LParen)) {
            let end = closed(line, at);
            name_token(self);
            self.run(&line[at..end], place);
            self.out.extend_from_slice(power);
            return end;
        }
        let Some((end, several)) = self.argument(line, at) else {
            self.out.push(t.clone());
            return i + 1;
        };
        // what follows could belong to the argument
        let follows = match kind(line, end) {
            Some(T::Ident(w)) => {
                !place.matrix
                    && !self.is_differential(w)
                    && (self.names.has(w) || !BARE.contains(&w.as_str()))
                    && self.vocab.transformation(w).is_none()
                    && !(w == "e" && matches!(kind(line, end + 1), Some(T::Caret)))
            }
            Some(T::Slash) => several,
            _ => false,
        };
        if follows && let Some(t_end) = line.get(end) {
            let argument = self.printed(&line[at], t_end);
            let stop = self.postfix(line, end + 1 + usize::from(t_end.kind == T::Slash));
            let rest = self.printed(t_end, line.get(stop).unwrap_or(t_end));
            let rest = if rest.is_empty() {
                self.printed(t_end, line.last().unwrap_or(t_end))
            } else {
                rest
            };
            self.ambiguous(
                t.span,
                text!(
                    "`${function} ${argument} ${rest}` can be read in two ways: write `${function}(${argument} ${rest})` or `${function}(${argument}) ${rest}`",
                    function = name,
                    argument,
                    rest
                ),
            );
        }
        name_token(self);
        self.push(T::LParen, t.span);
        self.run(&line[at..end], Place::default());
        self.push(T::RParen, t.span);
        self.out.extend_from_slice(power);
        end
    }

    /// The end of the argument of a function without parentheses, what is written together from `i`, and whether it is
    /// more than one factor.
    fn argument(&self, line: &[Token], i: usize) -> Option<(usize, bool)> {
        let (mut k, mut factors) = (i, 0);
        while let Some(t) = line.get(k) {
            if factors > 0 && self.spaced(t) {
                break;
            }
            let mut end = match &t.kind {
                T::Number(..) => k + 1,
                T::Ident(w) if self.names.has(w) || !BARE.contains(&w.as_str()) => {
                    factors += usize::from(!self.known(w));
                    k + 1
                }
                T::Sqrt => {
                    k += 1;
                    continue;
                }
                T::Ident(w) if w == "∛" => {
                    k += 1;
                    continue;
                }
                T::Pipe if factors == 0 => line
                    .iter()
                    .skip(k + 1)
                    .position(|t| t.kind == T::Pipe)
                    .map(|p| k + p + 2)?,
                T::LParen if k > i && line[k - 1].kind == T::Sqrt => closed(line, k),
                // `det [a b; c d]`
                T::LBracket if k == i => closed(line, k),
                _ => break,
            };
            end = self.postfix(line, end);
            if let T::Ident(w) = &t.kind
                && matches!(kind(line, end), Some(T::LParen))
                && (self.names.functions.contains(w) || self.vocab.transformation(w).is_some())
            {
                end = closed(line, end);
            }
            k = end;
            factors += 1;
        }
        (factors > 0).then_some((k, factors > 1))
    }
}

/// Sums over whole numbers (Language.md 8.13), vectors and matrices written out (2.5).
pub fn unfold(ast: &mut FileAst, file: &str) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for item in &mut ast.items {
        let TopItem::Definition(def) = item else { continue };
        let mut u = Unfold {
            file,
            ..Default::default()
        };
        let stmts = |def: &DefinitionAst| -> Vec<StmtAst> {
            def.body
                .iter()
                .flat_map(|b| match b {
                    DefBodyItem::Section { stmts, .. } => stmts.clone(),
                    DefBodyItem::Stmt(s) => vec![s.clone()],
                })
                .collect()
        };
        stmts(def).iter().for_each(|s| u.look(s));
        let mut body = Vec::new();
        for b in std::mem::take(&mut def.body) {
            match b {
                DefBodyItem::Section { heading, stmts, span } => {
                    let stmts = stmts.into_iter().flat_map(|s| u.stmt(s)).collect();
                    body.push(DefBodyItem::Section { heading, stmts, span });
                }
                DefBodyItem::Stmt(s) => body.extend(u.stmt(s).into_iter().map(DefBodyItem::Stmt)),
            }
        }
        def.body = body;
        diags.append(&mut u.diags);
    }
    diags
}

/// The domain of the unknowns of `min_{β₀, β₁}` that a `let` declares before.
fn before(d: &DomainAst) -> bool {
    matches!(&d.kind, DomainKind::SetExpr(e) if matches!(&**e, ExprAst::Ident { name, .. } if name.is_empty()))
}

/// The variable of the product that a binomial coefficient is: no name of a book.
const BINOMIAL_INDEX: &str = "ȷ";

fn interval(low: ExprAst, high: ExprAst, span: Span) -> ExprAst {
    ExprAst::Interval {
        low: Box::new(low),
        high: Box::new(high),
        low_closed: true,
        high_closed: true,
        span,
    }
}

#[derive(Default)]
struct Unfold<'a> {
    file: &'a str,
    /// The names declared as values, whatever their shape, and the sets and indices over sets.
    values: HashSet<String>,
    sets: HashSet<String>,
    /// The names an expression reads.
    read: HashSet<String>,
    /// The variables of the sums around the expression being read.
    over: Vec<String>,
    /// The variables that a sum has declared.
    declared: HashSet<String>,
    /// The matrices of numbers inside formulas, `matrix_1` first.
    matrices: Vec<Vec<Vec<f64>>>,
    /// The lengths of the axes of each name, as declared.
    shapes: HashMap<String, Vec<String>>,
    /// The sets of whole numbers, with their members.
    positions: HashMap<String, Vec<f64>>,
    /// The domains of the names declared by `let`, and the unknowns of an objective that a `let` declares.
    domains: HashMap<String, DomainAst>,
    declared_before: HashSet<String>,
    /// The names that `let x = …` gives a value.
    lets: HashSet<String>,
    before: Vec<StmtAst>,
    diags: Vec<Diagnostic>,
}

impl Unfold<'_> {
    fn error(&mut self, code: &'static str, span: Span, msg: Text) {
        self.diags.push(Diagnostic::new(code, self.file, span, msg));
    }

    /// What the definition declares, before any of it is rewritten.
    fn look(&mut self, s: &StmtAst) {
        fn expr(u: &mut Unfold<'_>, e: &ExprAst) {
            match e {
                ExprAst::Ident { name, .. } => {
                    u.read.insert(name.clone());
                    u.read.insert(crate::catalog::homonymy_base(name));
                    if let Some((base, _)) = name.rsplit_once('_') {
                        u.read.insert(base.to_string());
                    }
                }
                ExprAst::Call { callee, .. } => {
                    u.read.insert(callee.clone());
                }
                ExprAst::BigOp { var, tuple, set, .. }
                    if !matches!(**set, ExprAst::Interval { .. })
                        && !matches!(&**set, ExprAst::Ident { name, .. } if name.is_empty()) =>
                {
                    u.sets.insert(var.clone());
                    u.sets.extend(tuple.iter().cloned());
                    in_set(u, set);
                    if let ExprAst::BigOp { body, .. } = e {
                        expr(u, body);
                    }
                    return;
                }
                ExprAst::Binary {
                    op: BinOp::In | BinOp::NotIn,
                    left,
                    right,
                    ..
                } => {
                    expr(u, left);
                    in_set(u, right);
                    return;
                }
                _ => {}
            }
            let mut e = e.clone();
            for c in crate::derivative::children(&mut e) {
                expr(u, c);
            }
        }
        fn in_set(u: &mut Unfold<'_>, e: &ExprAst) {
            if let ExprAst::Ident { name, .. } = e {
                u.sets.insert(name.clone());
            }
            let mut e = e.clone();
            crate::derivative::children(&mut e)
                .into_iter()
                .for_each(|c| in_set(u, c));
        }
        fn domain(u: &mut Unfold<'_>, d: &DomainAst) {
            u.sets.extend(d.shape.iter().cloned());
            match &d.kind {
                DomainKind::SetExpr(e) => in_set(u, e),
                DomainKind::Product(ds) => ds.iter().for_each(|d| domain(u, d)),
                _ => {}
            }
        }
        let quantified = |u: &mut Self, q: &Option<QuantifierAst>| {
            for q in q.iter().flat_map(|q| std::iter::once(q).chain(&q.also)) {
                u.sets.insert(q.var.clone());
                u.sets.extend(q.tuple.iter().cloned());
                in_set(u, &q.set);
            }
        };
        match s {
            StmtAst::Let { decls, quantifier, .. } => {
                quantified(self, quantifier);
                for d in decls {
                    match d {
                        DeclAst::Domain { names, domain: d, .. } => {
                            self.domains.extend(names.iter().map(|n| (n.clone(), d.clone())));
                            self.values.extend(names.iter().cloned());
                            self.shapes.extend(names.iter().map(|n| (n.clone(), d.shape.clone())));
                            domain(self, d);
                        }
                        DeclAst::Value { name, expr: e, .. } => {
                            self.lets.insert(name.clone());
                            let shape = match e {
                                ExprAst::Tuple { items, .. } => vec![items.len()],
                                ExprAst::MatrixLit { rows, .. } => vec![rows.len(), rows.first().map_or(0, Vec::len)],
                                _ => Vec::new(),
                            };
                            self.shapes
                                .insert(name.clone(), shape.iter().map(usize::to_string).collect());
                            self.values.insert(name.clone());
                            if let ExprAst::SetLit { items, .. } = e
                                && let Some(at) = items.iter().map(crate::lower::const_num).collect::<Option<Vec<_>>>()
                                && at.iter().all(|k| k.fract() == 0.0)
                            {
                                self.positions.insert(name.clone(), at);
                            }
                            expr(self, e);
                        }
                        DeclAst::Tuples { names, over, .. } => self.sets.extend(names.iter().chain(over).cloned()),
                    }
                }
            }
            StmtAst::LetBe { names, .. } => self.sets.extend(names.iter().cloned()),
            StmtAst::Define { lhs, expr: e, .. } => {
                match lhs {
                    DefineLhs::Single(n) => self.values.extend([n.clone()]),
                    DefineLhs::Function { name, args } => self.values.extend(args.iter().chain([name]).cloned()),
                    DefineLhs::Multi(n) => self.values.extend(n.iter().cloned()),
                    DefineLhs::Tucker { core, factors } => self.values.extend(factors.iter().chain([core]).cloned()),
                }
                expr(self, e);
            }
            StmtAst::Objective { unknowns, expr: e, .. } => {
                for x in unknowns.iter().filter(|x| before(&x.domain)) {
                    self.declared_before.extend(x.names.iter().cloned());
                }
                for x in unknowns {
                    self.values.extend(x.names.iter().cloned());
                    domain(self, &x.domain);
                    x.bounds.iter().for_each(|b| expr(self, b));
                }
                expr(self, e);
            }
            StmtAst::Constraints { items, .. } => {
                for c in items {
                    quantified(self, &c.quantifier);
                    expr(self, &c.relation);
                }
            }
            StmtAst::Forall {
                var, set_name, body, ..
            } => {
                self.sets.extend([var.clone(), set_name.clone()]);
                body.iter().for_each(|s| self.look(s));
            }
            StmtAst::Equation { relations, .. } => relations.iter().for_each(|r| expr(self, r)),
            StmtAst::Event { relation, .. } => expr(self, relation),
            StmtAst::PatchConditions { conditions, .. } => {
                conditions
                    .iter()
                    .filter_map(|c| c.relation.as_ref())
                    .for_each(|r| expr(self, r));
            }
            StmtAst::Opaque { .. } => {}
            // taken away by the expansion of the components (Language.md 11.10)
            StmtAst::Uses { .. } | StmtAst::Bind { .. } | StmtAst::Stored { .. } => {}
        }
    }

    fn stmt(&mut self, mut s: StmtAst) -> Vec<StmtAst> {
        let mut instead = None;
        // `let β₀, β₁ ∈ ℝ` then `min_{β₀, β₁} …`: the unknowns have the domain of the `let`, which declares them no more
        match &mut s {
            StmtAst::Let { decls, .. } if !self.declared_before.is_empty() => {
                for d in decls.iter_mut() {
                    if let DeclAst::Domain { names, .. } = d {
                        names.retain(|n| !self.declared_before.contains(n));
                    }
                }
                decls.retain(|d| !matches!(d, DeclAst::Domain { names, .. } if names.is_empty()));
                if decls.is_empty() {
                    return Vec::new();
                }
            }
            StmtAst::Objective { unknowns, .. } => {
                let mut split = Vec::new();
                for x in std::mem::take(unknowns) {
                    if !before(&x.domain) {
                        split.push(x);
                        continue;
                    }
                    for n in &x.names {
                        let Some(domain) = self.domains.get(n).cloned() else {
                            let msg = text!("`${name}` is an unknown of the objective, and no `let` declares it: write `${name} ∈ ℝ` in the subscript", name = n.clone());
                            self.error(codes::UNDECLARED_SYMBOL, x.span, msg);
                            continue;
                        };
                        split.push(UnknownAst { names: vec![n.clone()], domain, bounds: Vec::new(), span: x.span });
                    }
                }
                *unknowns = split;
            }
            _ => {}
        }
        match &mut s {
            StmtAst::Define { expr, .. } | StmtAst::Objective { expr, .. } => self.understood(expr),
            _ => {}
        }
        match &mut s {
            StmtAst::Let { decls, .. } => {
                for d in decls {
                    // a vector given by its values: `L` in `∀ ℓ ∈ L` stays the set
                    if let DeclAst::Value { name, expr, .. } = d
                        && let ExprAst::Tuple { items, span } = expr
                        && self.read.contains(name)
                        && !self.sets.contains(name)
                        && items.iter().all(|i| crate::lower::const_num(i).is_some())
                    {
                        *expr = crate::parser::call_of("vector", std::mem::take(items), *span);
                    }
                }
            }
            StmtAst::Define { lhs, expr, span, .. } => {
                let constant =
                    |rows: &[Vec<ExprAst>]| rows.iter().flatten().all(|e| crate::lower::const_num(e).is_some());
                match (&*lhs, &*expr) {
                    (DefineLhs::Single(name), ExprAst::MatrixLit { rows, .. }) if constant(rows) => {
                        let decls = vec![DeclAst::Value {
                            name: name.clone(),
                            expr: expr.clone(),
                            span: *span,
                        }];
                        instead = Some(StmtAst::Let {
                            decls,
                            quantifier: None,
                            span: *span,
                        });
                    }
                    // its elements in order, with the shape the matrix is written in
                    (DefineLhs::Single(name), ExprAst::MatrixLit { rows, span: at }) => {
                        let shape = vec![rows.len().to_string(), rows.first().map_or(0, Vec::len).to_string()];
                        let domain = DomainAst {
                            kind: DomainKind::Real,
                            shape,
                            span: *span,
                        };
                        let decls = vec![DeclAst::Domain {
                            names: vec![name.clone()],
                            domain,
                            unit: None,
                            aliases: Vec::new(),
                            span: *span,
                        }];
                        self.before.push(StmtAst::Let {
                            decls,
                            quantifier: None,
                            span: *span,
                        });
                        let items = rows.iter().flatten().cloned().collect();
                        *expr = crate::parser::call_of("reshape", vec![ExprAst::Tuple { items, span: *at }], *at);
                        self.expr(expr);
                    }
                    _ => self.expr(expr),
                }
                // `f(x) ≔ x²`: an argument that no `let` declares is a real number
                if let DefineLhs::Function { args, .. } = &*lhs {
                    for a in args.clone() {
                        let declared = self.domains.contains_key(&a) || self.lets.contains(&a) || self.sets.contains(&a);
                        if !declared && self.declared.insert(a.clone()) {
                            let domain = DomainAst { kind: DomainKind::Real, shape: Vec::new(), span: *span };
                            let decls = vec![DeclAst::Domain { names: vec![a], domain, unit: None, aliases: Vec::new(), span: *span }];
                            self.before.push(StmtAst::Let { decls, quantifier: None, span: *span });
                        }
                    }
                }
            }
            StmtAst::Objective { unknowns, expr, .. } => {
                unknowns
                    .iter_mut()
                    .flat_map(|u| &mut u.bounds)
                    .for_each(|b| self.expr(b));
                self.expr(expr);
            }
            StmtAst::Constraints { items, .. } => items.iter_mut().for_each(|c| self.expr(&mut c.relation)),
            StmtAst::Forall { body, .. } => {
                *body = std::mem::take(body).into_iter().flat_map(|s| self.stmt(s)).collect();
            }
            StmtAst::Equation { relations, .. } => relations.iter_mut().for_each(|r| self.expr(r)),
            StmtAst::Event { relation, .. } => self.expr(relation),
            StmtAst::PatchConditions { conditions, .. } => {
                conditions
                    .iter_mut()
                    .filter_map(|c| c.relation.as_mut())
                    .for_each(|r| self.expr(r));
            }
            StmtAst::LetBe { .. } | StmtAst::Opaque { .. } => {}
            // taken away by the expansion of the components (Language.md 11.10)
            StmtAst::Uses { .. } | StmtAst::Bind { .. } | StmtAst::Stored { .. } => {}
        }
        let mut out = std::mem::take(&mut self.before);
        out.push(instead.unwrap_or(s));
        out
    }

    /// `n` that the definition does not declare, in `Σ_{i=1}^n x_i` and `1/n`: the length of the arrays read at the index
    /// of the sums that end at `n`, the same in all of them (Language.md 2.5).
    fn understood(&mut self, e: &mut ExprAst) {
        const N: &str = "n";
        if self.values.contains(N) || self.sets.contains(N) || self.shapes.values().flatten().any(|l| l == N) {
            return;
        }
        fn ends(u: &Unfold<'_>, e: &ExprAst, found: &mut Vec<(Option<String>, Span)>) {
            if let ExprAst::BigOp { var, set, body, span, .. } = e
                && let ExprAst::Interval { high, .. } = &**set
                && matches!(&**high, ExprAst::Ident { name, .. } if name == N)
            {
                found.push((u.axis_of(var, &mut (**body).clone()), *span));
            }
            let mut e = e.clone();
            for c in crate::derivative::children(&mut e) {
                ends(u, c, found);
            }
        }
        let mut found = Vec::new();
        ends(self, e, &mut found);
        let Some((Some(length), _)) = found.first().cloned() else { return };
        if let Some((other, span)) = found.iter().find(|(l, _)| l.as_ref() != Some(&length)) {
            let msg = text!(
                "`n` is not declared, and the sums that end at it read arrays of different lengths, ${first} and ${other}: declare `n`",
                first = length,
                other = other.clone().unwrap_or_else(|| "?".into())
            );
            self.error(codes::AMBIGUOUS_NOTATION, *span, msg);
            return;
        }
        fn put(e: &mut ExprAst, length: &str) {
            match e {
                ExprAst::Ident { name, span } if name == N => {
                    *e = match length.parse::<f64>() {
                        Ok(value) => ExprAst::Number { value, unit: None, span: *span },
                        Err(_) => ExprAst::Ident { name: length.to_string(), span: *span },
                    }
                }
                _ => crate::derivative::children(e).into_iter().for_each(|c| put(c, length)),
            }
        }
        put(e, &length);
    }

    /// `x_1`, `x₁`, `A_{12}` of an array declared with numbers as lengths: the element at that position.
    fn numbered(&self, name: &str, span: Span) -> Option<ExprAst> {
        let digit = |c: char| {
            c.to_digit(10)
                .or_else(|| ('₀'..='₉').position(|s| s == c).map(|d| d as u32))
        };
        let cut = name.trim_end_matches(|c| digit(c).is_some() || c == ',');
        let sub = &name[cut.len()..];
        let base = cut.strip_suffix('_').unwrap_or(cut);
        // `a₁₂` of the matrix `A`, where `a` is nothing else
        let upper = base.to_uppercase();
        let base = match self.shapes.contains_key(base) || self.values.contains(base) {
            true => base,
            false if self.shapes.get(&upper).is_some_and(|s| s.len() > 1) => upper.as_str(),
            false => base,
        };
        let shape = self
            .shapes
            .get(base)
            .filter(|s| !s.is_empty() && s.iter().all(|n| n.parse::<u32>().is_ok()))?;
        let number = |s: &str| s.chars().filter_map(digit).fold(0, |n, d| n * 10 + d);
        let at: Vec<u32> = match shape.len() {
            1 => vec![number(sub)],
            _ if sub.contains(',') => sub.split(',').map(number).collect(),
            _ => sub.chars().filter_map(digit).collect(),
        };
        let inside = at.len() == shape.len()
            && at
                .iter()
                .zip(shape)
                .all(|(k, n)| *k > 0 && n.parse().is_ok_and(|n| *k <= n));
        inside.then(|| ExprAst::Index {
            target: Box::new(ExprAst::Ident {
                name: base.to_string(),
                span,
            }),
            indices: at
                .into_iter()
                .map(|k| IndexSlice {
                    start: ExprAst::Number {
                        value: k.into(),
                        unit: None,
                        span,
                    },
                    end: None,
                    whole: false,
                })
                .collect(),
            span,
        })
    }

    /// The letters of `sub` when each is the variable of a sum around or a declared scalar.
    fn indices(&self, sub: &str, span: Span) -> Option<Vec<IndexSlice>> {
        let letters: Vec<String> = match self.over.iter().any(|v| v == sub) {
            true => vec![sub.to_string()],
            false => sub.chars().filter(|c| *c != ',').map(String::from).collect(),
        };
        // the variable of a sum around, or a declared scalar: `t_i` with `let i = 1`
        let index = |l: &String| self.over.contains(l) || self.values.contains(l) && self.shapes.get(l).is_some_and(Vec::is_empty);
        let all = !letters.is_empty() && letters.iter().all(index);
        all.then(|| {
            letters
                .into_iter()
                .map(|name| IndexSlice {
                    start: ExprAst::Ident { name, span },
                    end: None,
                    whole: false,
                })
                .collect()
        })
    }

    /// The length of the axis that `index` reads in `e`, the first one found: `n` for `x_i` with `x ∈ ℝ^n`.
    fn axis_of(&self, index: &str, e: &mut ExprAst) -> Option<String> {
        let found = match e {
            ExprAst::Ident { name, .. } => name.rsplit_once('_').and_then(|(base, sub)| {
                // `a_{ij}` of the matrix `A`, where `a` is nothing else
                let shape = self.shapes.get(base).or_else(|| match self.values.contains(base) {
                    false => self.shapes.get(&base.to_uppercase()).filter(|s| s.len() > 1),
                    true => None,
                })?;
                let letters: Vec<String> = match sub == index {
                    true => vec![sub.to_string()],
                    false => sub.chars().filter(|c| *c != ',').map(String::from).collect(),
                };
                let at = letters.iter().position(|l| l == index)?;
                (letters.len() == shape.len()).then(|| shape[at].clone())
            }),
            ExprAst::Index { target, indices, .. } => {
                let at = indices
                    .iter()
                    .position(|i| matches!(&i.start, ExprAst::Ident { name, .. } if name == index));
                match (&**target, at) {
                    (ExprAst::Ident { name, .. }, Some(at)) => self.shapes.get(name).and_then(|s| s.get(at)).cloned(),
                    _ => None,
                }
            }
            _ => None,
        };
        found.or_else(|| {
            crate::derivative::children(e)
                .into_iter()
                .find_map(|c| self.axis_of(index, c))
        })
    }

    /// `x_k(1 − x_k)`: the element, and the parentheses with the power and the postfix that follow them.
    fn factors(&self, e: &ExprAst) -> Option<(ExprAst, ExprAst)> {
        match e {
            ExprAst::Call {
                callee,
                subscript,
                data_args,
                role_args,
                span,
            } if role_args.is_empty() => {
                let name = match subscript {
                    Some(sub) => format!("{callee}_{sub}"),
                    None => callee.clone(),
                };
                let (base, sub) = name.rsplit_once('_')?;
                self.shapes.get(base).filter(|s| !s.is_empty())?;
                let [only] = data_args.as_slice() else { return None };
                if only.name.is_some() || self.values.contains(&name) {
                    return None;
                }
                let element = self.numbered(&name, *span).or_else(|| {
                    let indices = self.indices(sub, *span)?;
                    let target = Box::new(ExprAst::Ident {
                        name: base.to_string(),
                        span: *span,
                    });
                    Some(ExprAst::Index {
                        target,
                        indices,
                        span: *span,
                    })
                })?;
                Some((element, only.value.clone()))
            }
            ExprAst::Binary {
                op: BinOp::Pow,
                left,
                right,
                span,
            } => self.factors(left).map(|(element, rest)| {
                let power = ExprAst::Binary {
                    op: BinOp::Pow,
                    left: Box::new(rest),
                    right: right.clone(),
                    span: *span,
                };
                (element, power)
            }),
            ExprAst::Postfix { op, expr, span } => self.factors(expr).map(|(element, rest)| {
                let after = ExprAst::Postfix {
                    op: *op,
                    expr: Box::new(rest),
                    span: *span,
                };
                (element, after)
            }),
            _ => None,
        }
    }

    /// The variable `var` by the expression `by`.
    fn put(e: &mut ExprAst, var: &str, by: &ExprAst) {
        match e {
            ExprAst::Ident { name, .. } if name == var => *e = by.clone(),
            _ => crate::derivative::children(e)
                .into_iter()
                .for_each(|c| Self::put(c, var, by)),
        }
    }

    /// The variable `var` of a sum by the number of a position.
    fn at_position(e: &mut ExprAst, var: &str, value: f64) {
        match e {
            ExprAst::Ident { name, span } if name == var => {
                *e = ExprAst::Number {
                    value,
                    unit: None,
                    span: *span,
                }
            }
            _ => crate::derivative::children(e)
                .into_iter()
                .for_each(|c| Self::at_position(c, var, value)),
        }
    }

    fn expr(&mut self, e: &mut ExprAst) {
        // `binom(n, k)`: n(n − 1)⋯(n − k + 1)/k!, `Π_{ȷ=1}^k (n − k + ȷ)/ȷ` (Language.md 2.5)
        if let ExprAst::Call { callee, data_args, role_args, span, .. } = e
            && callee == "binom"
            && !self.values.contains(callee)
            && role_args.is_empty()
            && let [n, k] = data_args.as_slice()
        {
            let (n, k, span) = (n.value.clone(), k.value.clone(), *span);
            let var = || ExprAst::Ident { name: BINOMIAL_INDEX.into(), span };
            let bin = |op, left, right| ExprAst::Binary { op, left: Box::new(left), right: Box::new(right), span };
            let one = ExprAst::Number { value: 1.0, unit: None, span };
            let body = bin(BinOp::Div, bin(BinOp::Add, bin(BinOp::Sub, n, k.clone()), var()), var());
            *e = ExprAst::BigOp {
                op: BigOpKind::Prod,
                var: BINOMIAL_INDEX.into(),
                tuple: Vec::new(),
                summed: Vec::new(),
                set: Box::new(interval(one, k, span)),
                body: Box::new(body),
                span,
            };
            return self.expr(e);
        }
        // `max_i e`: over the positions that `i` reads, as `Σ_i e`; of a computed vector, its largest element
        if let ExprAst::Call { callee, data_args, span, .. } = e
            && matches!(callee.as_str(), "range_max" | "range_min")
            && let [body, var] = data_args.as_slice()
            && let ExprAst::Ident { name: var, .. } = &var.value
        {
            let (largest, var, span) = (callee == "range_max", var.clone(), *span);
            let mut body = body.value.clone();
            if self.axis_of(&var, &mut body.clone()).is_some() {
                *e = ExprAst::BigOp {
                    op: BigOpKind::Sum,
                    var,
                    tuple: Vec::new(),
                    summed: Vec::new(),
                    set: Box::new(ExprAst::Ident { name: String::new(), span }),
                    body: Box::new(body),
                    span,
                };
                self.expr(e);
                if let ExprAst::Call { callee, .. } = e {
                    *callee = if largest { "range_max" } else { "range_min" }.into();
                }
                return;
            }
            fn whole(e: &mut ExprAst, var: &str) {
                match e {
                    ExprAst::Ident { name, .. } if name.strip_suffix(var).is_some_and(|b| b.ends_with('_') && b.len() > 1) => {
                        name.truncate(name.len() - var.len() - 1);
                    }
                    _ => crate::derivative::children(e).into_iter().for_each(|c| whole(c, var)),
                }
            }
            whole(&mut body, &var);
            self.expr(&mut body);
            *e = crate::parser::call_of(if largest { "max" } else { "min" }, vec![body], span);
            return;
        }
        // `max{f(x) : x ∈ {1, 2, 5}}`: the largest of its values at the members
        if let ExprAst::Call { callee, data_args, span, .. } = e
            && matches!(callee.as_str(), "interval_max" | "interval_min")
            && let [body, var, set] = data_args.as_slice()
            && let (ExprAst::Ident { name: var, .. }, ExprAst::SetLit { items, .. }) = (&var.value, &set.value)
        {
            let callee = if callee == "interval_max" { "max" } else { "min" };
            let terms = items
                .iter()
                .map(|m| {
                    let mut term = body.value.clone();
                    Self::put(&mut term, var, m);
                    term
                })
                .collect();
            *e = crate::parser::call_of(callee, terms, *span);
            return self.expr(e);
        }
        if let Some((left, right)) = self.factors(e) {
            *e = ExprAst::Binary {
                op: BinOp::Mul,
                span: left.span(),
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        match e {
            ExprAst::Ident { name, span } => {
                if self.values.contains(name) {
                    return;
                }
                if let Some(element) = self.numbered(name, *span) {
                    *e = element;
                } else if let Some((base, sub)) = name.rsplit_once('_')
                    && let Some(indices) = self.indices(sub, *span)
                {
                    // `a_{ij}` is the element of the matrix `A` where `a` is nothing else
                    let upper = base.to_uppercase();
                    let matrix = indices.len() > 1 && self.shapes.get(&upper).is_some_and(|s| s.len() == indices.len());
                    let base = match self.values.contains(base) {
                        true => base.to_string(),
                        false if matrix => upper,
                        false => return,
                    };
                    let target = Box::new(ExprAst::Ident {
                        name: base,
                        span: *span,
                    });
                    *e = ExprAst::Index {
                        target,
                        indices,
                        span: *span,
                    };
                }
                return;
            }
            // `Vᵀ` and `Vᴴ` are names where the definition gives them: `U Σ Vᵀ ≔ svd(A)`
            ExprAst::Postfix {
                op: op @ (PostfixOp::Transpose | PostfixOp::Adjoint),
                expr,
                ..
            } => {
                if let ExprAst::Ident { name, span } = &**expr
                    && let name = format!("{name}{}", if *op == PostfixOp::Transpose { 'ᵀ' } else { 'ᴴ' })
                    && self.values.contains(&name)
                {
                    *e = ExprAst::Ident { name, span: *span };
                    return;
                }
            }
            // a matrix of numbers inside a formula has a name of its own
            ExprAst::MatrixLit { rows, span } => {
                let values: Option<Vec<Vec<f64>>> = rows
                    .iter()
                    .map(|r| r.iter().map(crate::lower::const_num).collect())
                    .collect();
                if let Some(values) = values.filter(|_| self.over.is_empty()) {
                    let span = *span;
                    let known = self.matrices.iter().position(|m| *m == values);
                    let name = format!("matrix_{}", known.unwrap_or(self.matrices.len()) + 1);
                    if known.is_none() {
                        self.matrices.push(values);
                        self.values.insert(name.clone());
                        let decls = vec![DeclAst::Value {
                            name: name.clone(),
                            expr: e.clone(),
                            span,
                        }];
                        self.before.push(StmtAst::Let {
                            decls,
                            quantifier: None,
                            span,
                        });
                    }
                    *e = ExprAst::Ident { name, span };
                    return;
                }
                // of computed elements: its rows one above the other
                let span = *span;
                let dim = |k: f64| CallArg {
                    name: Some("dim".into()),
                    value: ExprAst::Number {
                        value: k,
                        unit: None,
                        span,
                    },
                    span,
                };
                let call = |callee: &str, args: Vec<ExprAst>| match crate::parser::call_of(callee, args, span) {
                    ExprAst::Call {
                        callee,
                        subscript,
                        data_args,
                        span,
                        ..
                    } => ExprAst::Call {
                        callee,
                        subscript,
                        data_args,
                        role_args: vec![dim(1.0)],
                        span,
                    },
                    other => other,
                };
                let rows = std::mem::take(rows)
                    .into_iter()
                    .map(|items| call("unsqueeze", vec![ExprAst::Tuple { items, span }]))
                    .collect();
                *e = call("cat", rows);
            }
            ExprAst::BigOp {
                var, set, body, span, ..
            } if matches!(&**set, ExprAst::Ident { name, .. } if name.is_empty()) => {
                let (var, span) = (var.clone(), *span);
                match self.axis_of(&var, body) {
                    Some(length) => {
                        let ident = |name: String| ExprAst::Ident { name, span };
                        let number = |value: f64| ExprAst::Number {
                            value,
                            unit: None,
                            span,
                        };
                        **set = match length.parse::<f64>() {
                            Ok(n) => interval(number(1.0), number(n), span),
                            _ if self.values.contains(&length) => interval(number(1.0), ident(length), span),
                            _ => ident(length),
                        };
                    }
                    None => {
                        let msg = text!(
                            "`Σ_${index}` without its limits: no declared vector or matrix is read at `${index}` in the sum; write `Σ_{${index}=1}^n` or `Σ_{${index} ∈ I}`",
                            index = var
                        );
                        self.error(codes::SYNTAX_ERROR, span, msg);
                        **set = interval(
                            ExprAst::Number {
                                value: 1.0,
                                unit: None,
                                span,
                            },
                            ExprAst::Number {
                                value: 1.0,
                                unit: None,
                                span,
                            },
                            span,
                        );
                    }
                }
                return self.expr(e);
            }
            // `Σ_{i ∈ N} y_i` with `N = {1, 3}` and y ∈ ℝ^5: the terms at those positions
            ExprAst::BigOp {
                op,
                var,
                tuple,
                set,
                body,
                span,
                ..
            } if tuple.is_empty()
                && !op.is_quantifier()
                && matches!(&**set, ExprAst::Ident { name, .. } if self.positions.contains_key(name))
                && self
                    .axis_of(var, &mut (**body).clone())
                    .is_some_and(|length| length.parse::<f64>().is_ok()) =>
            {
                let ExprAst::Ident { name, .. } = &**set else { return };
                let (positions, var, span) = (self.positions[name].clone(), var.clone(), *span);
                let join = if *op == BigOpKind::Sum { BinOp::Add } else { BinOp::Mul };
                self.over.push(var.clone());
                self.expr(body);
                self.over.pop();
                let term = |k: f64| {
                    let mut term = (**body).clone();
                    Self::at_position(&mut term, &var, k);
                    term
                };
                let whole = positions.into_iter().map(term).reduce(|a, b| ExprAst::Binary {
                    op: join,
                    left: Box::new(a),
                    right: Box::new(b),
                    span,
                });
                if let Some(whole) = whole {
                    *e = whole;
                }
                return;
            }
            ExprAst::BigOp {
                op,
                var,
                set,
                body,
                span,
                ..
            } if !var.is_empty() && !op.is_quantifier() && matches!(**set, ExprAst::Interval { .. }) => {
                let ExprAst::Interval { low, high, .. } = &mut **set else {
                    return;
                };
                self.expr(low);
                self.expr(high);
                let (op, var, at) = (*op, var.clone(), *span);
                if self.sets.contains(&var) {
                    let msg = text!(
                        "`${variable}` is the variable of a sum over whole numbers, and also a set or an index over a set: give one of them another name",
                        variable = var
                    );
                    self.error(codes::INDEX_BOUND_TWICE, at, msg);
                }
                if !self.values.contains(&var) && self.declared.insert(var.clone()) {
                    let domain = DomainAst {
                        kind: DomainKind::Int,
                        shape: Vec::new(),
                        span: at,
                    };
                    let decls = vec![DeclAst::Domain {
                        names: vec![var.clone()],
                        domain,
                        unit: None,
                        aliases: Vec::new(),
                        span: at,
                    }];
                    self.before.push(StmtAst::Let {
                        decls,
                        quantifier: None,
                        span: at,
                    });
                }
                self.over.push(var.clone());
                self.expr(body);
                self.over.pop();
                let name = if op == BigOpKind::Sum {
                    "range_sum"
                } else {
                    "range_prod"
                };
                let args = vec![
                    (**body).clone(),
                    ExprAst::Ident { name: var, span: at },
                    (**low).clone(),
                    (**high).clone(),
                ];
                *e = crate::parser::call_of(name, args, at);
                return;
            }
            _ => {}
        }
        for c in crate::derivative::children(e) {
            self.expr(c);
        }
    }
}
