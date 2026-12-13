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
    // true right after a multi-letter name (`Delta`, `calM`): a following letter gets `_`.
    let mut after_name = false;
    for ch in sym.chars() {
        if let Some(name) = letter_name(ch) {
            if after_name {
                out.push('_');
            }
            out.push_str(name);
            after_name = true;
            continue;
        }
        if let Some((base, mark)) = marked_letter(ch) {
            if after_name {
                out.push('_');
            }
            out.push(base);
            out.push_str(mark);
            after_name = true;
            continue;
        }
        let was_after_name = after_name;
        after_name = false;
        match ch {
            '\u{0303}' => out.push_str("_tilde"),
            '\u{0302}' => out.push_str("_hat"),
            '\u{0304}' | '\u{0305}' => out.push_str("_bar"),
            '\u{0307}' => out.push_str("_dot"),
            '\u{0308}' => out.push_str("_ddot"),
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
            'ₐ' => out.push_str("_a"),
            'ₑ' => out.push_str("_e"),
            'ₒ' => out.push_str("_o"),
            'ₓ' => out.push_str("_x"),
            'ₕ' => out.push_str("_h"),
            'ₖ' => out.push_str("_k"),
            'ₘ' => out.push_str("_m"),
            'ₚ' => out.push_str("_p"),
            'ₛ' => out.push_str("_s"),
            'ₜ' => out.push_str("_t"),
            'ᵣ' => out.push_str("_r"),
            'ᵥ' => out.push_str("_v"),
            'ᵦ' => out.push_str("_beta"),
            'ᵧ' => out.push_str("_gamma"),
            'ᵨ' => out.push_str("_rho"),
            'ᵩ' => out.push_str("_phi"),
            'ᵪ' => out.push_str("_chi"),
            'ᵀ' | '\'' => out.push_str("_T"),
            '⁽' | '⁾' | '{' | '}' => {}
            '→' => out.push_str("_to_"),
            'a'..='z' | 'A'..='Z' => {
                if was_after_name {
                    out.push('_');
                }
                out.push(ch);
            }
            '0'..='9' | '_' => out.push(ch),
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

/// Greek letters by name; script letters keep the prefix `cal` so they never meet the plain letter.
fn letter_name(ch: char) -> Option<&'static str> {
    Some(match ch {
        'α' => "alpha",
        'β' => "beta",
        'γ' => "gamma",
        'δ' => "delta",
        'ε' | 'ϵ' => "eps",
        'ζ' => "zeta",
        'η' => "eta",
        'θ' => "theta",
        'ι' => "iota",
        'κ' => "kappa",
        'λ' => "lambda",
        'μ' => "mu",
        'ν' => "nu",
        'ξ' => "xi",
        'π' => "pi",
        'ρ' => "rho",
        'σ' => "sigma",
        'τ' => "tau",
        'υ' => "upsilon",
        'φ' | 'ϕ' => "phi",
        'χ' => "chi",
        'ψ' => "psi",
        'ω' => "omega",
        'Γ' => "Gamma",
        'Δ' => "Delta",
        'Θ' => "Theta",
        'Λ' => "Lambda",
        'Ξ' => "Xi",
        'Σ' => "Sigma",
        'Υ' => "Upsilon",
        'Π' => "Pi",
        'Φ' => "Phi",
        'Ψ' => "Psi",
        'Ω' => "Omega",
        'ℓ' => "l",
        '𝒜' => "calA",
        'ℬ' => "calB",
        '𝒞' => "calC",
        '𝒟' => "calD",
        'ℰ' => "calE",
        'ℱ' => "calF",
        '𝒢' => "calG",
        'ℋ' => "calH",
        'ℐ' => "calI",
        '𝒥' => "calJ",
        '𝒦' => "calK",
        'ℒ' => "calL",
        'ℳ' | '𝓜' => "calM",
        '𝒩' => "calN",
        '𝒪' => "calO",
        '𝒫' => "calP",
        '𝒬' => "calQ",
        'ℛ' => "calR",
        '𝒮' => "calS",
        '𝒯' => "calT",
        '𝒰' => "calU",
        '𝒱' => "calV",
        '𝒲' => "calW",
        '𝒳' => "calX",
        '𝒴' => "calY",
        '𝒵' => "calZ",
        _ => return None,
    })
}

/// A precomposed letter with tilde, hat, bar or dot: `Ĩ` -> (`I`, `_tilde`).
fn marked_letter(ch: char) -> Option<(char, &'static str)> {
    const TILDE: &[(char, char)] = &[
        ('Ã', 'A'),
        ('Ẽ', 'E'),
        ('Ĩ', 'I'),
        ('Ñ', 'N'),
        ('Õ', 'O'),
        ('Ũ', 'U'),
        ('Ỹ', 'Y'),
        ('ã', 'a'),
        ('ẽ', 'e'),
        ('ĩ', 'i'),
        ('ñ', 'n'),
        ('õ', 'o'),
        ('ũ', 'u'),
        ('ỹ', 'y'),
    ];
    const HAT: &[(char, char)] = &[
        ('Â', 'A'),
        ('Ê', 'E'),
        ('Î', 'I'),
        ('Ô', 'O'),
        ('Û', 'U'),
        ('Ŵ', 'W'),
        ('Ŷ', 'Y'),
        ('â', 'a'),
        ('ê', 'e'),
        ('î', 'i'),
        ('ô', 'o'),
        ('û', 'u'),
        ('ŵ', 'w'),
        ('ŷ', 'y'),
    ];
    const BAR: &[(char, char)] = &[
        ('Ā', 'A'),
        ('Ē', 'E'),
        ('Ī', 'I'),
        ('Ō', 'O'),
        ('Ū', 'U'),
        ('Ȳ', 'Y'),
        ('ā', 'a'),
        ('ē', 'e'),
        ('ī', 'i'),
        ('ō', 'o'),
        ('ū', 'u'),
        ('ȳ', 'y'),
    ];
    const DOT: &[(char, char)] = &[
        ('Ċ', 'C'),
        ('Ė', 'E'),
        ('Ġ', 'G'),
        ('İ', 'I'),
        ('Ẋ', 'X'),
        ('Ẏ', 'Y'),
        ('Ż', 'Z'),
        ('ċ', 'c'),
        ('ė', 'e'),
        ('ġ', 'g'),
        ('ẋ', 'x'),
        ('ẏ', 'y'),
        ('ż', 'z'),
    ];
    for (table, mark) in [(TILDE, "_tilde"), (HAT, "_hat"), (BAR, "_bar"), (DOT, "_dot")] {
        if let Some((_, base)) = table.iter().find(|(m, _)| *m == ch) {
            return Some((*base, mark));
        }
    }
    None
}

/// Enforces Moqui's 40-character `id` limit deterministically.
pub fn fit_moqui_id(full_id: &str) -> String {
    if full_id.len() <= 40 {
        return full_id.to_string();
    }
    let mut hasher = Sha256::new();
    hasher.update(full_id.as_bytes());
    let digest = hasher.finalize();
    let hex8 = format!("{:02x}{:02x}{:02x}{:02x}", digest[0], digest[1], digest[2], digest[3]);
    let prefix: String = full_id.chars().take(31).collect();
    format!("{prefix}_{hex8}")
}

/// The longest name of a definition: the fitted ids of its symbols keep `<name>_` (Language.md 11.2, `M023`).
pub const MAX_DEFINITION_NAME: usize = 30;

/// The ids a constant or parameter of definition `def_id` with alias `alias` can have (Language.md 11.2): the plain
/// one and, for a member of a family `x⁽k⁾`, the family's one.
pub fn own_parameter_ids(def_id: &str, alias: &str) -> Vec<String> {
    let mut ids = vec![fit_moqui_id(&format!("{def_id}_{}", transliterate_ascii(alias)))];
    if let Some(open) = alias.find('⁽')
        && alias.ends_with('⁾')
    {
        let base = &alias[..open];
        let inner = &alias[open + '⁽'.len_utf8()..alias.len() - '⁾'.len_utf8()];
        ids.push(fit_moqui_id(&format!(
            "{def_id}_{}_{}",
            transliterate_ascii(base),
            transliterate_ascii(inner)
        )));
    }
    ids
}

/// Tracks generated IDs to detect hash/truncation collisions (`M015`).
#[derive(Debug, Default)]
pub struct IdRegistry {
    seen: HashMap<String, (String, Span)>,
}

impl IdRegistry {
    pub fn register(&mut self, full_id: &str, file: &str, span: Span) -> Result<String, Diagnostic> {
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
        assert_eq!(transliterate_ascii("ω_d"), "omega_d");
        assert_eq!(transliterate_ascii("ωₙ"), "omega_n");
        assert_eq!(transliterate_ascii("Δt"), "Delta_t");
        assert_eq!(transliterate_ascii("𝒯"), "calT");
        assert_eq!(transliterate_ascii("𝓜"), "calM");
        assert_eq!(transliterate_ascii("Ĩ"), "I_tilde");
        assert_eq!(transliterate_ascii("Aᵤ"), "A_u");
        assert_eq!(transliterate_ascii("gₓ"), "g_x");
        assert_eq!(transliterate_ascii("υₘₐₓ"), "upsilon_m_a_x");
        assert_eq!(transliterate_ascii("Vᵀ"), "V_T");
        assert_eq!(transliterate_ascii("T_{world→tcp}"), "T_world_to_tcp");
    }
}
