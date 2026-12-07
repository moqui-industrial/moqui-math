//! A message of moqui-math (Language.md 6.1): an English template whose varying parts are places `${name}`, and the
//! value of each place. The template is the `original` of a `moqui.basic.LocalizedMessage`; the component's services
//! put the localized template in its place and then fill the places ([`Text::render`]). Without a translation the
//! message reads in English ([`std::fmt::Display`]).

use serde::{Deserialize, Serialize};
use std::fmt;

/// The value of a place: a name, a number or a shape as it is, or a phrase of its own, translated as a message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Value {
    Plain(String),
    Text(Text),
    /// Phrases, each translated, joined by the separator.
    Texts(Vec<Text>, String),
}

/// An English template and the values of its places.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Text {
    pub template: String,
    pub values: Vec<(String, Value)>,
}

impl Text {
    /// A message with no places, or one whose places are given by [`Text::with`].
    pub fn new(template: impl Into<String>) -> Self {
        Self {
            template: template.into(),
            values: Vec::new(),
        }
    }

    /// The value of place `name`, as it is.
    #[must_use]
    pub fn with(mut self, name: &str, value: impl fmt::Display) -> Self {
        self.values.push((name.to_string(), Value::Plain(value.to_string())));
        self
    }

    /// The value of place `name`: a phrase, translated as a message of its own.
    #[must_use]
    pub fn with_text(mut self, name: &str, value: Text) -> Self {
        self.values.push((name.to_string(), Value::Text(value)));
        self
    }

    /// The value of place `name`: phrases, each translated, joined by `separator`.
    #[must_use]
    pub fn with_texts(mut self, name: &str, value: Vec<Text>, separator: &str) -> Self {
        self.values
            .push((name.to_string(), Value::Texts(value, separator.to_string())));
        self
    }

    /// The message with `localize` applied to its template and to the templates of its phrases, then the places
    /// filled. `localize` gives a template back as it is when it has no translation.
    pub fn render(&self, localize: &dyn Fn(&str) -> String) -> String {
        let mut out = localize(&self.template);
        for (name, value) in &self.values {
            let value = match value {
                Value::Plain(v) => v.clone(),
                Value::Text(t) => t.render(localize),
                Value::Texts(ts, separator) => ts
                    .iter()
                    .map(|t| t.render(localize))
                    .collect::<Vec<_>>()
                    .join(separator),
            };
            out = out.replace(&format!("${{{name}}}"), &value);
        }
        out
    }

    /// Every template of the message: its own and those of its phrases.
    pub fn templates(&self) -> Vec<&str> {
        let mut out = vec![self.template.as_str()];
        for (_, value) in &self.values {
            match value {
                Value::Plain(_) => {}
                Value::Text(t) => out.extend(t.templates()),
                Value::Texts(ts, _) => ts.iter().for_each(|t| out.extend(t.templates())),
            }
        }
        out
    }
}

impl fmt::Display for Text {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render(&|t| t.to_string()))
    }
}

impl From<&str> for Text {
    fn from(template: &str) -> Self {
        Self::new(template)
    }
}

impl From<String> for Text {
    fn from(template: String) -> Self {
        Self::new(template)
    }
}

/// A [`Text`] from a template and its places: `text!("${set}: ${member} repeated", set = s, member = m)`. A place
/// written `name = @phrase` takes a [`Text`], translated as a message of its own.
#[macro_export]
macro_rules! text {
    ($template:expr $(,)?) => {
        $crate::Text::new($template)
    };
    ($template:expr, $($rest:tt)+) => {
        $crate::text!(@places $crate::Text::new($template), $($rest)+)
    };
    (@places $t:expr, $name:ident = @ $value:expr $(, $($rest:tt)*)?) => {
        $crate::text!(@places $t.with_text(stringify!($name), $value), $($($rest)*)?)
    };
    (@places $t:expr, $name:ident = $value:expr $(, $($rest:tt)*)?) => {
        $crate::text!(@places $t.with(stringify!($name), &$value), $($($rest)*)?)
    };
    (@places $t:expr, $name:ident $(, $($rest:tt)*)?) => {
        $crate::text!(@places $t.with(stringify!($name), &$name), $($($rest)*)?)
    };
    (@places $t:expr $(,)?) => {
        $t
    };
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_message_reads_in_english_and_in_a_localized_template() {
        let set = "J";
        let t = text!(
            "${element}: ${member} is not a member of ${set} ${where}",
            element = "x_{premium}",
            member = "premium",
            set,
            where = @text!("in the objective"),
        );
        assert_eq!(
            t.to_string(),
            "x_{premium}: premium is not a member of J in the objective"
        );
        // a pseudo-locale: each template upper-cased, its places kept
        let loud = |s: &str| {
            s.to_uppercase()
                .replace("${ELEMENT}", "${element}")
                .replace("${MEMBER}", "${member}")
                .replace("${SET}", "${set}")
                .replace("${WHERE}", "${where}")
        };
        assert_eq!(
            t.render(&loud),
            "x_{premium}: premium IS NOT A MEMBER OF J IN THE OBJECTIVE"
        );
        assert_eq!(
            t.templates(),
            vec![
                "${element}: ${member} is not a member of ${set} ${where}",
                "in the objective"
            ]
        );
    }
}
