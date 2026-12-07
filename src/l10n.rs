//! The component's messages in the user's locale (Language.md 6.1): an English [`Text`] whose template is the
//! `original` of a `moqui.basic.LocalizedMessage`, its places filled after. What is stored stays in English.

use math_text::Text;
use moqui_lib::error::Error as LibError;

/// `text` in the session locale; a template without a translation reads in English.
pub fn localized(text: &Text) -> String {
    text.render(&|template| moqui_core::l10n::localize(template).unwrap_or_else(|_| template.to_string()))
}

/// A service error with `text` in the session locale.
pub fn fail(text: impl Into<Text>) -> LibError {
    LibError::new(localized(&text.into()))
}
