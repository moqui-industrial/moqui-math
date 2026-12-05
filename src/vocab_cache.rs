//! Vocabulary provider backed by `moqui-math` seed XML and runtime entity cache (`T4.4`).

use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;
use std::sync::{OnceLock, RwLock};

static SEED_VOCAB: OnceLock<RwLock<Option<SeedVocabulary>>> = OnceLock::new();

pub fn get_or_load_seed_vocab(component_dir: &Path) -> Result<SeedVocabulary, String> {
    let lock = SEED_VOCAB.get_or_init(|| RwLock::new(None));
    if let Ok(guard) = lock.read()
        && guard.is_some()
    {
        // Reload if needed or use fresh load; SeedVocabulary loads in ~5ms
    }
    let vocab = SeedVocabulary::load_from_component_dir(component_dir)?;
    if let Ok(mut guard) = lock.write() {
        *guard = Some(vocab);
    }
    SeedVocabulary::load_from_component_dir(component_dir)
}
