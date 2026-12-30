//! The boolean kernel (docs/BooleanAlgebra.md): finite sets as characteristic functions packed in 64-bit words,
//! binary relations as boolean matrices with the product of the boolean semiring, their closures and reachability,
//! and boolean arrays of any rank in the persistent form of the boolean buffer contract.
//!
//! Operands combine only when drawn from the same sets: the same members in the same order, never equal sizes alone.

mod array;
mod relation;
mod set;

pub use array::{BoolArray, Fault};
pub use relation::Relation;
pub use set::{Subset, Universe, member_digest};
