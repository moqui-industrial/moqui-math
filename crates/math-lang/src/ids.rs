//! Deterministic identifier generation (ADR 0008).
//!
//! Moqui `id` columns are `VARCHAR(40)`. Identifiers longer than 40 ASCII bytes
//! truncate to `<first 31 chars>_<8 hex chars of sha256(full_id)>`.

use crate::diag::{Diagnostic, Span, codes};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// Transliterates a mathematical symbol (Greek, subscripts, superscripts, primes)
/// into a deterministic ASCII identifier segment.
pub fn transliterate_ascii(sym: &str) -> String {
    let mut out = String::with_capacity(sym.len() + 8);
    for ch in sym.chars() {
        match ch {
            'α' => out.push_str("alpha"),
            'β' => out.push_str("beta"),
            'γ' => out.push_str("gamma"),
            'δ' => out.push_str("delta"),
            'ε' | 'ϵ' => out.push_str("eps"),
            'ζ' => out.push_str("zeta"),
            'η' => out.push_str("eta"),
            'θ' => out.push_str("theta"),
            'λ' => out.push_str("lambda"),
            'μ' => out.push_str("mu"),
            'ν' => out.push_str("nu"),
            'ξ' => out.push_str("xi"),
            'π' => out.push_str("pi"),
            'ρ' => out.push_str("rho"),
            'σ' => out.push_str("sigma"),
            'τ' => out.push_str("tau"),
            'φ' => out.push_str("phi"),
            'χ' => out.push_str("chi"),
            'ψ' => out.push_str("psi"),
            'ω' => out.push_str("omega"),
            'Γ' => out.push_str("Gamma"),
            'Δ' => out.push_str("Delta"),
            'Θ' => out.push_str("Theta"),
            'Λ' => out.push_str("Lambda"),
            'Σ' => out.push_str("Sigma"),
            'Π' => out.push_str("Pi"),
            'Ω' => out.push_str("Omega"),
            '𝒢' => out.push('G'),
            '𝒯' => out.push('T'),
            '𝓜' => out.push('M'),
            'ℓ' => out.push('l'),
            '₀'..='₉' => out.push((b'0' + (ch as u32 - '₀' as u32) as u8) as char),
            '⁰' => out.push('0'),
            '¹' => out.push('1'),
            '²' => out.push('2'),
            '³' => out.push('3'),
            '⁴'..='⁹' => out.push((b'0' + (ch as u32 - '⁴' as u32 + 4) as u8) as char),
            'ᵢ' => out.push_str("_i"),
            'ⱼ' => out.push_str("_j"),
            'ₙ' => out.push_str("_n"),
            'ₗ' | 'ˡ' => out.push_str("_l"),
            'ᵤ' => out.push_str("_u"),
            'ᵀ' | '\'' => out.push_str("_T"),
            '⁽' | '⁾' | '{' | '}' => {}
            '→' => out.push_str("_to_"),
            'a'..='z' | 'A'..='Z' | '0'..='9' | '_' => out.push(ch),
            '-' | '.' | ' ' => out.push('_'),
            _ => {
                // Stable hex fallback for any other Unicode scalar
                use std::fmt::Write;
                let _ = write!(out, "u{:x}", ch as u32);
            }
        }
    }
    if out.is_empty() {
        out.push_str("sym");
    }
    out
}

/// Enforces Moqui's 40-character `id` limit deterministically.
pub fn fit_moqui_id(full_id: &str) -> String {
    if full_id.len() <= 40 {
        return full_id.to_string();
    }
    let mut hasher = Sha256::new();
    hasher.update(full_id.as_bytes());
    let digest = hasher.finalize();
    let hex8 = format!(
        "{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );
    let prefix: String = full_id.chars().take(31).collect();
    format!("{prefix}_{hex8}")
}

/// Tracks generated IDs to detect hash/truncation collisions (`M015`).
#[derive(Debug, Default)]
pub struct IdRegistry {
    seen: HashMap<String, (String, Span)>,
}

impl IdRegistry {
    pub fn register(
        &mut self,
        full_id: &str,
        file: &str,
        span: Span,
    ) -> Result<String, Diagnostic> {
        let short = fit_moqui_id(full_id);
        if let Some((prev_full, prev_span)) = self.seen.get(&short)
            && prev_full != full_id
        {
            return Err(Diagnostic::new(
                codes::ID_COLLISION,
                file,
                span,
                format!(
                    "deterministic ID `{short}` collides between `{prev_full}` (at {}:{}) and `{full_id}`",
                    prev_span.line, prev_span.col
                ),
            ));
        }
        self.seen.insert(short.clone(), (full_id.to_string(), span));
        Ok(short)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_id_truncates_to_40_deterministically() {
        let long = "VeryLongDefinitionName_VeryLongMathematicalSymbolName_Block_12345";
        let id1 = fit_moqui_id(long);
        let id2 = fit_moqui_id(long);
        assert_eq!(id1, id2);
        assert_eq!(id1.len(), 40);
        assert_eq!(&id1[31..32], "_");
    }

    #[test]
    fn transliterates_greek_and_subscripts() {
        assert_eq!(transliterate_ascii("W_q"), "W_q");
        assert_eq!(transliterate_ascii("ζ"), "zeta");
        assert_eq!(transliterate_ascii("γ₁⁽ˡ⁾"), "gamma1_l");
    }
}
