//! Diagnostic types and error codes (`M0xx`) for `.math`.

pub use math_text::{Text, text};
use serde::{Deserialize, Serialize};
use std::fmt;

/// A character-indexed span within a `.math` source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Span {
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number (in Unicode scalar values, not bytes).
    pub col: u32,
}

impl Span {
    pub const fn new(line: u32, col: u32) -> Self {
        Self { line, col }
    }
}

/// A compiler diagnostic emitted during lexing, parsing, type-checking, or lowering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub code: &'static str,
    pub file: String,
    pub line: u32,
    pub col: u32,
    /// The message in English.
    pub message: String,
    /// The message as a template and its places, for the user's locale (Language.md 6.1).
    #[serde(skip)]
    pub text: Text,
    /// What explains the message, a line each: how a juxtaposition was read (Language.md 6.2).
    #[serde(default)]
    pub notes: Vec<Text>,
}

impl Diagnostic {
    pub fn new(code: &'static str, file: impl Into<String>, span: Span, message: impl Into<Text>) -> Self {
        let text = message.into();
        Self {
            code,
            file: file.into(),
            line: span.line,
            col: span.col,
            message: text.to_string(),
            text,
            notes: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_notes(mut self, notes: Vec<Text>) -> Self {
        self.notes = notes;
        self
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}:{} {}", self.code, self.line, self.col, self.message)?;
        self.notes.iter().try_for_each(|n| write!(f, "\n  {n}"))
    }
}

/// Standard diagnostic codes.
pub mod codes {
    pub const LEX_ERROR: &str = "M001";
    pub const SYNTAX_ERROR: &str = "M002";
    pub const UNDECLARED_SYMBOL: &str = "M003";
    pub const SHAPE_MISMATCH: &str = "M004";
    pub const POSITIONAL_ROLE: &str = "M005";
    pub const UNKNOWN_ROLE: &str = "M006";
    pub const INVALID_INDEX: &str = "M007";
    pub const INCOMPATIBLE_UNIT: &str = "M008";
    pub const PATH_OUTSIDE_ROOT: &str = "M009";
    pub const UNORDERED_FORALL: &str = "M010";
    pub const AMBIGUOUS_SUM: &str = "M011";
    pub const UNKNOWN_OUTSIDE_OBJ: &str = "M012";
    pub const IMPERATIVE_FORBIDDEN: &str = "M013";
    pub const DUPLICATE_SYMBOL: &str = "M014";
    pub const ID_COLLISION: &str = "M015";
    pub const UNKNOWN_OPERATION: &str = "M016";
    pub const FREE_INDEX: &str = "M017";
    pub const WEAK_FORM: &str = "M038";
    pub const INDEX_BOUND_TWICE: &str = "M018";
    pub const INDEX_AXIS_MISMATCH: &str = "M019";
    pub const CP_UNBOUNDED: &str = "M020";
    pub const SET_WITHOUT_MEMBERS: &str = "M021";
    pub const FIXED_SET_REDEFINED: &str = "M022";
    pub const DEFINITION_NAME_TOO_LONG: &str = "M023";
    pub const SECOND_DATA_ARGUMENT: &str = "M024";
    pub const RESHAPE_TARGET: &str = "M025";
    pub const PERMUTE_AXES: &str = "M026";
    pub const SLICE_BOUND: &str = "M027";
    pub const SAFETENSORS_NAME: &str = "M028";
    pub const SETTING: &str = "M029";
    pub const BOOLEAN_TYPE: &str = "M030";
    pub const UNIT_IS_SYMBOL: &str = "M031";
    pub const TUPLE_SET: &str = "M032";
    pub const FUNCTION: &str = "M033";
    /// An integral against its form (Language.md 8.12).
    pub const INTEGRAL: &str = "M034";
    /// A complex number where a real one is wanted (Language.md 8.4).
    pub const COMPLEX_TYPE: &str = "M035";
    /// A formula of a book that can be read in two ways (Language.md 2.5).
    pub const AMBIGUOUS_NOTATION: &str = "M036";
    /// A training, or a start, against its form (Language.md 8.14).
    pub const TRAINING: &str = "M037";
    /// A definition used as a component against its rules (Language.md 11.10).
    pub const COMPOSITION: &str = "M039";
    /// A warning: a component of the database in a status of `component-warned-statuses` (Language.md 11.12).
    pub const COMPONENT_WARNED: &str = "W039";
    /// An operation left open by a definition (a formal) against its rules (Language.md 11.13).
    pub const FORMAL: &str = "M040";
    /// Arrows composed in a definition against their rules (Language.md 11.14).
    pub const ARROW: &str = "M041";
    /// A design pattern in a use that no implementation fits, or more than one (Language.md 11.16).
    pub const PATTERN: &str = "M042";
    /// A note: the implementation a design pattern in a use was realized by (Language.md 11.16).
    pub const PATTERN_CHOSEN: &str = "W042";
    /// A record of Moqui as an input against its rules (Language.md 11.17).
    pub const OBJECT_INPUT: &str = "M043";
    /// An optimisation problem against its form (Language.md 8.5).
    pub const PROBLEM_FORM: &str = "M045";
    /// A coordinate system without its space, or a change of coordinates against the spaces of its systems
    /// (Language.md 8.3).
    pub const COORDINATE_SPACE: &str = "M046";
    /// A dimension that is not a whole number of 0 or more below 2⁵³ (Language.md 8.3): never cut to one.
    pub const DIMENSION: &str = "M047";
    /// A quantifier against its rules (Language.md 8.18): over what is not a finite set of the definition, a bound
    /// variable that is not one letter or that hides another, a member used as a number where it is none.
    pub const QUANTIFIER: &str = "M048";
}
