//! Catalog resolution and role/parameter matching (no positional fallback after `;`).

use crate::diag::{Diagnostic, Span, codes};
use crate::vocab::{ParamDef, Role, Vocabulary};

#[derive(Debug, Clone, PartialEq)]
pub enum RoleOrParamMatch {
    Role(Role),
    Param(ParamDef),
}

/// Strips trailing superscripts and numeric/subscript indices from a symbol
/// to obtain its homonymy base (e.g. `W_q⁽ˡ⁾` -> `W_q`, `γ₁⁽ˡ⁾` -> `γ`).
pub fn homonymy_base(sym: &str) -> String {
    let mut s = sym.to_string();
    // Strip trailing superscript groups like ^(l), ⁽ˡ⁾, ¹, ², etc.
    while let Some(pos) = s.rfind('⁽').or_else(|| s.rfind('^')) {
        if pos > 0 {
            s.truncate(pos);
        } else {
            break;
        }
    }
    // Strip trailing Unicode subscript digits (₁, ₂, ...)
    while s.ends_with(|c: char| ('₀'..='₉').contains(&c)) {
        s.pop();
    }
    // Also strip _1, _2 numeric suffixes if present
    if let Some(idx) = s.rfind('_')
        && idx > 0
        && s[idx + 1..].chars().all(|c| c.is_ascii_digit())
    {
        s.truncate(idx);
    }
    s
}

/// Resolves an argument after `;` by explicit `name = ...` or by symbol homonymy.
/// Never falls back to positional matching (ADR 0005).
pub fn resolve_named_or_homonymous(
    vocab: &dyn Vocabulary,
    transformation_type: &str,
    explicit_name: Option<&str>,
    arg_symbol: Option<&str>,
    file: &str,
    span: Span,
) -> Result<RoleOrParamMatch, Diagnostic> {
    let roles = vocab.roles(transformation_type);
    let params = vocab.parameter_defs(transformation_type);
    // `indices = (I, J)` of index_put is the role `index`, one operand per axis (Language.md 8.4, 2-bis d)
    let explicit_name = explicit_name.map(|n| if n == "indices" { "index" } else { n });

    if let Some(name) = explicit_name {
        // a parameter of this operation before a role of the catalog: `pad(x; …, value = 9)` is PadValue, not the
        // attention's TotValueTensor (2-bis d)
        if let Some(p) = unique_by_name(params, name, |p| (&p.code, None)) {
            return Ok(RoleOrParamMatch::Param(p.clone()));
        }
        if let Some(r) = unique_by_name(&roles, name, |r| (&r.enum_code, Some(&r.symbol))) {
            return Ok(RoleOrParamMatch::Role(r.clone()));
        }
        // a name its kinds share (`weight` of TotKernel, TotKernelMatrix, …): the role above them (2-bis e)
        let general: Vec<Role> = roles
            .iter()
            .filter(|r| vocab.enum_info(&r.enum_id).is_some_and(|e| e.parent_enum_id.is_none()))
            .cloned()
            .collect();
        if let Some(r) = unique_by_name(&general, name, |r| (&r.enum_code, Some(&r.symbol))) {
            return Ok(RoleOrParamMatch::Role(r.clone()));
        }
        return Err(Diagnostic::new(
            codes::UNKNOWN_ROLE,
            file,
            span,
            format!("unknown role or parameter `{name}` for `{transformation_type}`"),
        ));
    }

    if let Some(sym) = arg_symbol {
        let base = homonymy_base(sym);
        let prefix_base = base.split('_').next().unwrap_or(&base);
        // the whole symbol first (`W_q` -> TotQueryKernel), then its first part (`γ_f` -> γ)
        if let Some(r) = roles
            .iter()
            .find(|r| r.symbol == base || r.enum_code == base)
            .or_else(|| roles.iter().find(|r| r.symbol == prefix_base))
        {
            return Ok(RoleOrParamMatch::Role(r.clone()));
        }
        if let Some(p) = params.iter().find(|p| p.code == base) {
            return Ok(RoleOrParamMatch::Param(p.clone()));
        }
        return Err(Diagnostic::new(
            codes::POSITIONAL_ROLE,
            file,
            span,
            format!("positional argument `{sym}` after `;` does not match any role or parameter symbol"),
        ));
    }

    Err(Diagnostic::new(
        codes::POSITIONAL_ROLE,
        file,
        span,
        "positional argument after `;` is not permitted without role name or homonymous symbol",
    ))
}

/// The last word of a camelCase code, lower-cased: `attnMask` -> `mask`, `numHeads` -> `heads`.
pub fn last_code_word(code: &str) -> String {
    let start = code
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_uppercase())
        .map_or(0, |(i, _)| i);
    code[start..].to_lowercase()
}

/// A role or parameter named in a call (`mask = M`, `heads = H`): its code, its symbol, or the last
/// word of its code, at the first of these rules that matches exactly one entry.
fn unique_by_name<'a, T>(items: &'a [T], name: &str, key: impl Fn(&T) -> (&String, Option<&String>)) -> Option<&'a T> {
    let rules: [&dyn Fn(&T) -> bool; 3] = [&|t| key(t).0 == name, &|t| key(t).1.is_some_and(|s| s == name), &|t| {
        last_code_word(key(t).0) == name
    }];
    for rule in rules {
        let hits: Vec<&T> = items.iter().filter(|t| rule(t)).collect();
        if hits.len() == 1 {
            return Some(hits[0]);
        }
        if hits.len() > 1 {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn homonymy_base_strips_superscripts_and_digit_subscripts() {
        assert_eq!(homonymy_base("W_q⁽ˡ⁾"), "W_q");
        assert_eq!(homonymy_base("γ₁⁽ˡ⁾"), "γ");
        assert_eq!(homonymy_base("β_2^(l)"), "β");
    }
}
