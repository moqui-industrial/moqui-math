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
}

pub trait Vocabulary {
    fn transformation(&self, name: &str) -> Option<&TransformationInfo>;
    fn roles(&self, transformation_type: &str) -> Vec<Role>;
    fn parameter_defs(&self, class_enum_id: &str) -> &[ParamDef];
    fn enum_exists(&self, enum_type_id: &str, enum_id: &str) -> bool;
    fn suggest_transformations(&self, name: &str, k: usize) -> Vec<String>;
}
