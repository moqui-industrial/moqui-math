//! The engines of the server process, as `get#ProviderStatus` and `run#MathModel` see them.

use math_engines::ProviderRegistry;

/// Every engine linked in the server.
pub fn registry() -> ProviderRegistry {
    ProviderRegistry::with_builtin_pure_rust()
}

/// [`registry`] with the settings of MoquiConf.xml that an engine reads: `candle-host-steps` for Candle.
pub fn registry_for(conf: &crate::conf::MathConf) -> ProviderRegistry {
    #[allow(unused_mut)]
    let mut registry = registry();
    #[cfg(feature = "candle")]
    use math_engines::candle_provider::HostSteps;
    #[cfg(feature = "candle")]
    registry.register(std::sync::Arc::new(math_engines::candle_provider::CandleProvider {
        host_steps: if conf.candle_refuse_host_steps { HostSteps::Refuse } else { HostSteps::Allow },
        ..Default::default()
    }));
    #[cfg(not(feature = "candle"))]
    let _ = conf;
    registry
}
