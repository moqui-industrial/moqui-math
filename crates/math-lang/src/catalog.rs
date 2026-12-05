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

    if let Some(name) = explicit_name {
        let canonical = match name {
            "mask" => "attnMask",
            "heads" => "numHeads",
            other => other,
        };
        if let Some(r) = roles
            .iter()
            .find(|r| r.enum_code == canonical || r.symbol == canonical)
        {
            return Ok(RoleOrParamMatch::Role(r.clone()));
        }
        if let Some(p) = params.iter().find(|p| p.code == canonical) {
            return Ok(RoleOrParamMatch::Param(p.clone()));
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
        if let Some(r) = roles
            .iter()
            .find(|r| r.symbol == base || r.enum_code == base || r.symbol == prefix_base)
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
