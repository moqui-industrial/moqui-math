//! Vocabulary abstraction decoupled from MR-Moqui runtime.
//!
//! `SeedVocabulary` loads directly from `entity/MathEntities.xml` and `data/*.xml`;
//! runtime services in `moqui-math` implement `Vocabulary` over the entity cache.

pub mod seed;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformationInfo {
    pub enum_id: String,
    pub description: String,
    pub parent_enum_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Role {
    pub enum_id: String,
    pub enum_code: String,
    pub symbol: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamDef {
    pub parameter_def_id: String,
    pub code: String,
    pub param_type_enum_id: String,
    pub default_value: Option<String>,
    pub min_value: Option<f64>,
    pub max_value: Option<f64>,
    /// Its `classEnumId` (`PcEngineClarabel` for an engine setting).
    #[serde(default)]
    pub class_enum_id: Option<String>,
    /// Its `defaultEnumId`: the default of a `PtEnumeration` setting, whose type gives the choices.
    #[serde(default)]
    pub default_enum_id: Option<String>,
}

/// One `moqui.basic.Enumeration` of the seed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumInfo {
    pub enum_id: String,
    pub enum_type_id: String,
    pub enum_code: Option<String>,
    pub description: Option<String>,
    pub parent_enum_id: Option<String>,
    pub option_value: Option<String>,
}

/// One `moqui.basic.Uom` of the seed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UomInfo {
    pub uom_id: String,
    pub uom_type_enum_id: String,
    pub abbreviation: String,
}

pub trait Vocabulary {
    /// The enumeration with this id, of any type.
    fn enum_info(&self, _enum_id: &str) -> Option<&EnumInfo> {
        None
    }
    /// The enumerations of one type, in seed order.
    fn enums_of_type(&self, _enum_type_id: &str) -> Vec<&EnumInfo> {
        Vec::new()
    }
    /// The unit whose abbreviation is exactly this (`m2/s`, `kg/m3`).
    fn uom_by_abbreviation(&self, _abbreviation: &str) -> Option<&UomInfo> {
        None
    }
    /// The seed `ParameterDef` with this id.
    fn parameter_def(&self, _parameter_def_id: &str) -> Option<&ParamDef> {
        None
    }
    fn default_method(&self) -> Option<&str> {
        None
    }
    /// The engine of a solving method in the component's `<method-engine>` table.
    fn engine_of_method(&self, _method: &str) -> Option<&str> {
        None
    }
    /// Whether `engine` runs a training method: one whose enumeration has the option value `training` (Language.md 8.14).
    fn engine_trains(&self, _engine: &str) -> bool {
        false
    }
    fn transformation(&self, name: &str) -> Option<&TransformationInfo>;
    fn roles(&self, transformation_type: &str) -> Vec<Role>;
    fn parameter_defs(&self, class_enum_id: &str) -> &[ParamDef];
    fn enum_exists(&self, enum_type_id: &str, enum_id: &str) -> bool;
    fn suggest_transformations(&self, name: &str, k: usize) -> Vec<String>;
}

/// Resolves a name that stands for an enumeration of `enum_type_id` (Language.md 8.2): the
/// `enumId`; the `enumCode`; the description without its parenthesis, spaces and punctuation; a
/// suffix of the `enumId` that starts with a capital letter. The first rule that matches exactly one
/// enumeration decides. `Err` carries the candidates of an ambiguous rule (empty when none matched).
pub fn resolve_enum_name(vocab: &dyn Vocabulary, enum_type_id: &str, name: &str) -> Result<String, Vec<String>> {
    let all = vocab.enums_of_type(enum_type_id);
    let rules: [&dyn Fn(&EnumInfo) -> bool; 4] = [
        &|e| e.enum_id == name,
        &|e| e.enum_code.as_deref() == Some(name),
        &|e| e.description.as_deref().map(normalize_description).as_deref() == Some(name),
        &|e| name.starts_with(|c: char| c.is_uppercase()) && e.enum_id.len() > name.len() && e.enum_id.ends_with(name),
    ];
    for rule in rules {
        let hits: Vec<&EnumInfo> = all.iter().copied().filter(|e| rule(e)).collect();
        match hits.len() {
            0 => continue,
            1 => return Ok(hits[0].enum_id.clone()),
            _ => return Err(hits.iter().map(|e| e.enum_id.clone()).collect()),
        }
    }
    Err(Vec::new())
}

/// Shared `Engine*` training hyperparameters and their historical `LibTorch*` aliases (F3 / P1).
pub const TRAINING_SETTING_ALIASES: &[(&str, &str)] = &[
    ("EngineOptimizer", "LibTorchOptimizer"),
    ("EngineMomentum", "LibTorchMomentum"),
    ("EngineShuffle", "LibTorchShuffle"),
    ("EngineLrSchedule", "LibTorchLrSchedule"),
    ("EngineLrStepSize", "LibTorchLrStepSize"),
    ("EngineLrGamma", "LibTorchLrGamma"),
    ("EngineLrMin", "LibTorchLrMin"),
    ("EngineLrPatience", "LibTorchLrPatience"),
    ("EngineLrThreshold", "LibTorchLrThreshold"),
    ("EngineLrCooldown", "LibTorchLrCooldown"),
    ("EngineLrPctStart", "LibTorchLrPctStart"),
    ("EngineLrDivFactor", "LibTorchLrDivFactor"),
    ("EngineLrFinalDivFactor", "LibTorchLrFinalDivFactor"),
    ("EngineCycleMomentum", "LibTorchCycleMomentum"),
    ("EngineMaxMomentum", "LibTorchMaxMomentum"),
    ("EngineBaseMomentum", "LibTorchBaseMomentum"),
    ("EngineClipNorm", "LibTorchClipNorm"),
    ("EngineClipValue", "LibTorchClipValue"),
];

/// If `def_id` is a historical `LibTorch*` alias of a shared `Engine*` training setting, returns the canonical `Engine*` id.
pub fn canonical_training_setting(def_id: &str) -> Option<&'static str> {
    TRAINING_SETTING_ALIASES
        .iter()
        .find_map(|(primary, alias)| (*alias == def_id).then_some(*primary))
}

/// If `def_id` is a shared `Engine*` training setting with a historical `LibTorch*` alias, returns that alias.
pub fn training_setting_alias(def_id: &str) -> Option<&'static str> {
    TRAINING_SETTING_ALIASES
        .iter()
        .find_map(|(primary, alias)| (*primary == def_id).then_some(*alias))
}

/// The engine an engine setting belongs to (Language.md 8.6): `Some(None)` for a `ParameterDef` of class `PcEngine`
/// (any engine), `Some(Some("MmsmClarabel"))` for one of `PcEngineClarabel`, `None` when it is not an engine setting.
pub fn setting_engine(vocab: &dyn Vocabulary, def: &ParamDef) -> Option<Option<String>> {
    let class = def.class_enum_id.as_deref()?;
    if class == "PcEngine" {
        return Some(None);
    }
    let parent = vocab.enum_info(class)?.parent_enum_id.as_deref()?;
    (parent == "PcEngine").then(|| class.strip_prefix("PcEngine").map(|e| format!("Mmsm{e}")))
}

/// `Linear Program (LP)` -> `LinearProgram`, `Deep‑Learning Model` -> `DeepLearningModel`.
pub fn normalize_description(description: &str) -> String {
    let base = match description.find('(') {
        Some(i) => &description[..i],
        None => description,
    };
    base.chars().filter(|c| c.is_alphanumeric()).collect()
}

/// `.math` unit text to a seed `Uom` abbreviation: `m^2/s`, `m²/s` -> `m2/s`.
pub fn unit_abbreviation(unit: &str) -> String {
    unit.chars()
        .filter(|c| *c != '^' && !c.is_whitespace())
        .map(|c| match c {
            '⁰' => '0',
            '¹' => '1',
            '²' => '2',
            '³' => '3',
            '⁴' => '4',
            '⁵' => '5',
            '⁶' => '6',
            '⁷' => '7',
            '⁸' => '8',
            '⁹' => '9',
            '·' => '*',
            other => other,
        })
        .collect()
}
