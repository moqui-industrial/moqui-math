//! Canonical, deterministically ordered in-memory IR (`MathIr`) for `moqui-math`.
//!
//! Can be constructed from `entity-facade-xml` (`list()` / `SeedVocabulary`) or
//! from live Moqui entity records (`RecordInput`).

pub mod closure;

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

/// The key of a record: its own id field (`matrixComponentId` for `MatrixComponent`), else the fields
/// of its composite primary key, else every attribute. No two records of one entity share a key, so
/// the IR keeps every record of the seed.
pub fn primary_id_for(entity: &str, attrs: &BTreeMap<String, String>) -> String {
    let short = entity.rsplit('.').next().unwrap_or(entity);
    let mut own = short.to_string();
    if let Some(first) = own.get_mut(0..1) {
        first.make_ascii_lowercase();
    }
    own.push_str("Id");
    if let Some(v) = attrs.get(&own) {
        return v.clone();
    }
    let composite: &[&str] = match short {
        "TransformationOperand" => &["transformationId", "operandIndex"],
        "TensorAxis" => &["tensorId", "axisIndex"],
        "TensorDecompositionFactor" => &["transformationId", "modeIndex"],
        "FunctorObjectMapping" => &["functorId", "sourceObjectId"],
        "MorphismCompositionComponent" => &["morphismId", "componentSeqId"],
        "MatrixDecomposition"
        | "TensorDecomposition"
        | "DiagonalExtraction"
        | "TriangularExtraction"
        | "BandExtraction"
        | "BlockMatrixExtraction"
        | "CoordinateSystemTransformation" => &["transformationId"],
        "MorphismComposition" => &["morphismId"],
        "Enumeration" => &["enumId"],
        "EnumGroupMember" => &["enumGroupEnumId", "enumId"],
        "EnumerationType" => &["enumTypeId"],
        _ => &[],
    };
    if !composite.is_empty() && composite.iter().all(|k| attrs.contains_key(*k)) {
        return composite
            .iter()
            .map(|k| attrs[*k].as_str())
            .collect::<Vec<_>>()
            .join("|");
    }
    attrs
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(";")
}

impl MathIr {
    /// Writes the IR back as `entity-facade-xml` (records sorted by entity and key).
    pub fn to_seed_xml(&self) -> String {
        let mut xml = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<entity-facade-xml type=\"seed\">\n");
        for (entity, records) in &self.entities {
            for attrs in records.values() {
                xml.push_str("    <");
                xml.push_str(entity);
                for (k, v) in attrs {
                    xml.push(' ');
                    xml.push_str(k);
                    xml.push_str("=\"");
                    for ch in v.chars() {
                        match ch {
                            '&' => xml.push_str("&amp;"),
                            '<' => xml.push_str("&lt;"),
                            '>' => xml.push_str("&gt;"),
                            '"' => xml.push_str("&quot;"),
                            _ => xml.push(ch),
                        }
                    }
                    xml.push('"');
                }
                xml.push_str("/>\n");
            }
        }
        xml.push_str("</entity-facade-xml>\n");
        xml
    }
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

    /// The records of a seed, as `entity attr=value …` lines with sorted attributes.
    fn record_set(xml: &str) -> std::collections::BTreeSet<String> {
        let ir = MathIr::from_seed_xml(xml).unwrap();
        let mut out = std::collections::BTreeSet::new();
        for (entity, records) in &ir.entities {
            for attrs in records.values() {
                let a: Vec<String> = attrs.iter().map(|(k, v)| format!("{k}={v:?}")).collect();
                out.insert(format!("{entity} {}", a.join(" ")));
            }
        }
        out
    }

    fn count_records(xml: &str) -> usize {
        xml.lines().filter(|l| l.trim_start().starts_with("<moqui.")).count()
    }

    /// seed -> MathIr -> seed keeps every record unchanged, for the whole positive corpus (Correzioni B).
    #[test]
    fn corpus_round_trips_through_math_ir() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let mut n = 0;
        for entry in std::fs::read_dir(dir.join("test/math")).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("math") {
                continue;
            }
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            let src = std::fs::read_to_string(&p).unwrap();
            let xml = translate(&src, &name, &vocab, &Options::default()).unwrap().xml;
            let ir = MathIr::from_seed_xml(&xml).unwrap();
            let back = ir.to_seed_xml();
            assert_eq!(count_records(&back), count_records(&xml), "{name}: records lost in MathIr");
            assert_eq!(record_set(&back), record_set(&xml), "{name}: round trip changed records");
            assert_eq!(MathIr::from_seed_xml(&back).unwrap().entities, ir.entities, "{name}: IR not stable");
            n += 1;
        }
        assert_eq!(n, 19);
    }

    /// Every record of a translated file with models is in the closure of one of its models (Language.md 11.2).
    #[test]
    fn corpus_closures_cover_every_record() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let mut failures = Vec::new();
        for entry in std::fs::read_dir(dir.join("test/math")).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("math") {
                continue;
            }
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            let src = std::fs::read_to_string(&p).unwrap();
            let ir = MathIr::from_seed_xml(&translate(&src, &name, &vocab, &Options::default()).unwrap().xml).unwrap();
            let Some(models) = ir.entities.get("moqui.math.MathModel") else {
                continue;
            };
            let mut covered = std::collections::BTreeSet::new();
            for id in models.keys() {
                let c = closure::closure(id, &ir, &math_lang::ids::own_parameter_ids).unwrap();
                for (e, recs) in &c.entities {
                    for (k, a) in recs {
                        if let Some(m) = a.get("mathModelId").filter(|m| *m != id) {
                            failures.push(format!("{name}: closure of {id} reaches {e} {k} of {m}"));
                        }
                    }
                }
                for (e, recs) in &c.entities {
                    for k in recs.keys() {
                        covered.insert((e.clone(), k.clone()));
                    }
                }
            }
            for (e, recs) in &ir.entities {
                for k in recs.keys() {
                    if !covered.contains(&(e.clone(), k.clone())) {
                        failures.push(format!("{name}: {e} {k}"));
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "records outside every closure:\n{}",
            failures.join("\n")
        );
    }

    /// `Plan_B_k` begins with `Plan_` but is not a parameter of `Plan` (Language.md 11.2, rule 1).
    #[test]
    fn a_definition_does_not_take_the_parameters_of_another_with_its_prefix() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let text = |def: &str, model: &str, k: u32| {
            format!(
                "definition {def} : LinearProgram, Optimisation\n  let k = {k}\n  max_{{x ∈ ℝ₊}}  x\n  s.t.\n    \
                 cap:  x ≤ k\n\nmodel {model} ≔ {def} solved by InteriorPoint\n"
            )
        };
        let mut ir = MathIr::new();
        for (def, model, k) in [("Plan", "plan_a", 2), ("Plan_B", "plan_b", 3)] {
            let xml = translate(&text(def, model, k), "plan.math", &vocab, &Options::default()).unwrap().xml;
            for (e, recs) in MathIr::from_seed_xml(&xml).unwrap().entities {
                for (key, attrs) in recs {
                    ir.insert_record(e.clone(), key, attrs);
                }
            }
        }
        let params = |model: &str| -> Vec<String> {
            let c = closure::closure(model, &ir, &math_lang::ids::own_parameter_ids).unwrap();
            c.entities.get("moqui.math.Parameter").map(|m| m.keys().cloned().collect()).unwrap_or_default()
        };
        let a = params("plan_a");
        assert!(a.contains(&"Plan_k".to_string()), "{a:?}");
        assert!(!a.iter().any(|p| p.starts_with("Plan_B")), "{a:?}");
        assert!(params("plan_b").contains(&"Plan_B_k".to_string()));
    }
}
