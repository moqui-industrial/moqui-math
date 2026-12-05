//! Canonical, deterministically ordered in-memory IR (`MathIr`) for `moqui-math`.
//!
//! Can be constructed from `entity-facade-xml` (`list()` / `SeedVocabulary`) or
//! from live Moqui entity records (`RecordInput`).

use quick_xml::Reader;
use quick_xml::events::Event;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MathIr {
    pub math_model_id: Option<String>,
    pub math_model_def_id: Option<String>,
    pub solving_method_enum_id: Option<String>,
    /// Entity type -> sorted map of recordId -> sorted attributes
    pub entities: BTreeMap<String, BTreeMap<String, BTreeMap<String, String>>>,
}

impl MathIr {
    pub fn new() -> Self {
        Self {
            math_model_id: None,
            math_model_def_id: None,
            solving_method_enum_id: None,
            entities: BTreeMap::new(),
        }
    }

    pub fn insert_record(
        &mut self,
        entity: impl Into<String>,
        id: impl Into<String>,
        attrs: BTreeMap<String, String>,
    ) {
        let entity = entity.into();
        let id = id.into();
        if entity == "moqui.math.MathModel" {
            self.math_model_id = Some(id.clone());
            self.math_model_def_id = attrs.get("mathModelDefId").cloned();
            self.solving_method_enum_id = attrs.get("solvingMethodEnumId").cloned();
        } else if entity == "moqui.math.MathModelDef" && self.math_model_def_id.is_none() {
            self.math_model_def_id = Some(id.clone());
        }
        self.entities.entry(entity).or_default().insert(id, attrs);
    }

    /// Builds `MathIr` from an `entity-facade-xml` string (e.g. `math_lang::translate` output).
    pub fn from_seed_xml(xml: &str) -> Result<Self, String> {
        let mut ir = Self::new();
        let mut reader = Reader::from_str(xml);
        let mut buf = Vec::new();
        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Empty(e)) | Ok(Event::Start(e)) => {
                    let entity = e.name().as_ref().to_string();
                    if entity == "entity-facade-xml" {
                        buf.clear();
                        continue;
                    }
                    let mut attrs = BTreeMap::new();
                    for attr in e.attributes().flatten() {
                        let k = attr.key.as_ref().to_string();
                        let v = attr
                            .normalized_value(quick_xml::XmlVersion::Implicit1_0)
                            .map(|s| s.into_owned())
                            .unwrap_or_default();
                        attrs.insert(k, v);
                    }
                    let id = primary_id_for(&entity, &attrs);
                    ir.insert_record(entity, id, attrs);
                }
                Ok(Event::Eof) => break,
                Err(e) => return Err(format!("XML error: {e}")),
                _ => {}
            }
            buf.clear();
        }
        Ok(ir)
    }

    /// Deterministic canonical JSON representation for parity checks (DB vs RAM).
    pub fn canonical_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

impl Default for MathIr {
    fn default() -> Self {
        Self::new()
    }
}

fn primary_id_for(entity: &str, attrs: &BTreeMap<String, String>) -> String {
    let key_order = [
        "mathModelId",
        "mathModelDefId",
        "matrixId",
        "matrixComponentId",
        "vectorId",
        "tensorId",
        "transformationId",
        "graphId",
        "graphVertexId",
        "categoryId",
    ];
    for k in key_order {
        if let Some(v) = attrs.get(k) {
            return v.clone();
        }
    }
    format!("{entity}:{}", attrs.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use math_lang::{Options, translate, vocab::seed::SeedVocabulary};
    use std::path::PathBuf;

    #[test]
    fn canonical_ir_from_translated_corpus_is_stable() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let src = std::fs::read_to_string(dir.join("test/math/matrix_product.math")).unwrap();
        let t1 = translate(&src, "matrix_product.math", &vocab, &Options::default()).unwrap();
        let ir1 = MathIr::from_seed_xml(&t1.xml).unwrap();
        let ir2 = MathIr::from_seed_xml(&t1.xml).unwrap();
        assert_eq!(ir1.canonical_json(), ir2.canonical_json());
        assert_eq!(ir1.math_model_id.as_deref(), Some("matrix_product"));
    }
}
