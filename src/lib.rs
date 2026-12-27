//! Native MR-Moqui component for `moqui-math`: `.math` language services,
//! execution orchestration, and `MathToolFactory`.

// Lints of taste, left as they are: the number of arguments, the size of the errors and of the variants, written-out types.
#![allow(clippy::type_complexity, clippy::too_many_arguments, clippy::large_enum_variant, clippy::result_large_err)]

pub mod binding;
pub mod conf;
mod connected;
pub mod contents;
pub mod engines;
#[cfg(feature = "graph")]
mod frozen;
mod graph;
mod mesh;
pub mod l10n;
mod objects;
mod learned;
pub mod path_guard;
pub mod persist;
mod results;
mod sampled;
pub mod services;
pub mod tool;
pub mod transformation;
pub mod vocab_cache;
pub mod worker_supervisor;

use moqui_core::context::Error;
use moqui_core::native::{NativeComponent, NativeRegistry, submit_component};

submit_component! {
    NativeComponent { name: "moqui-math", register }
}

fn register(registry: &mut NativeRegistry) -> Result<(), Error> {
    services::register(registry)?;
    tool::register(registry)
}
