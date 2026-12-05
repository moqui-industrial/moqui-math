//! The engines of the server process, as `get#ProviderStatus` and `run#MathModel` see them.

use math_engines::ProviderRegistry;

/// Every engine linked in the server.
pub fn registry() -> ProviderRegistry {
    ProviderRegistry::with_builtin_pure_rust()
}
