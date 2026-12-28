//! Canonical, deterministically ordered in-memory IR (`MathIr`) for `moqui-math`.
//!
//! Can be constructed from `entity-facade-xml` (`list()` / `SeedVocabulary`) or
//! from live Moqui entity records (`RecordInput`).

// Lints of taste, left as they are: the number of arguments, the size of the errors and of the variants, written-out types.
#![allow(clippy::type_complexity, clippy::too_many_arguments, clippy::large_enum_variant, clippy::result_large_err)]

pub mod closure;
pub mod complex;
pub mod numeric_fields;

use quick_xml::Reader;
use quick_xml::events::Event;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The highest order of derivation, the same for the language and the engines: 171! is not an `f64`. A limit of the
/// numbers, so no setting changes it; how many coefficients a derivation may carry is `moqui-math@derivative-coefficients`.
pub const MAX_DERIVATIVE_ORDER: usize = 170;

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
    /// The IR of records given as entity and fields (a translation's, without its XML): the same records as
    /// [`MathIr::from_seed_xml`] reads from that XML.
    pub fn from_records<I, A>(records: I) -> Self
    where
        I: IntoIterator<Item = (String, A)>,
        A: IntoIterator<Item = (String, String)>,
    {
        let mut ir = Self::new();
        for (entity, attrs) in records {
            let attrs: BTreeMap<String, String> = attrs.into_iter().collect();
            let id = primary_id_for(&entity, &attrs);
            ir.insert_record(entity, id, attrs);
        }
        ir
    }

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

    /// The records as one JSON, the same for two IRs that mean the same (Language.md 11.5): a translation and the
    /// closure read back from the database. It normalizes what the database adds or keeps in its own way, and
    /// nothing else:
    /// - the entity facade's `lastUpdatedStamp` and `createdStamp`, left out;
    /// - the fields whose default the database fills at the write ([`DB_FILLED`]: `userId`, `contentDate`,
    ///   `fromDate`, `startTime`, `eventTimestamp`, `observedDate`), left out;
    /// - a field equal to its entity's literal default ([`LITERAL_DEFAULTS`]), left out as if absent;
    /// - numbers written once, in the fields that hold numbers ([`numeric_fields::NUMERIC_FIELDS`]): `7`, `7.0` and
    ///   `7.000` are `7`; a name or a code (`Enumeration.enumCode` `007`) stays as it is written;
    /// - the order of records and fields, which the maps keep sorted; a record without an id of its own is keyed
    ///   again on its normalized fields.
    ///
    /// The header fields (`math_model_id`, …) are not part of it: they follow from the records.
    pub fn canonical_json(&self) -> String {
        self.canonical_without(&[])
    }

    /// The computational identity of the records (Language.md 11.2, `modelHashVersion` 2): [`Self::canonical_json`]
    /// without the fields that are documentation only ([`DOCUMENTARY`]), so that a description changed, written
    /// better or translated, leaves a run's results usable, and anything the computation reads changes it.
    pub fn computational_json(&self) -> String {
        self.canonical_without(&DOCUMENTARY)
    }

    fn canonical_without(&self, documentary: &[(&str, &str)]) -> String {
        let mut entities: BTreeMap<&str, BTreeMap<String, BTreeMap<String, String>>> = BTreeMap::new();
        for (entity, records) in &self.entities {
            let out = entities.entry(entity.as_str()).or_default();
            for attrs in records.values() {
                let kept: BTreeMap<String, String> = attrs
                    .iter()
                    .filter(|(k, v)| !left_out(entity, k, v))
                    .filter(|(k, _)| !documentary.iter().any(|(e, f)| e == entity && f == k))
                    // a number only in a field that holds numbers: a name or a code (`007`) stays as it is written
                    .map(|(k, v)| match numeric_fields::NUMERIC_FIELDS.binary_search(&(entity.as_str(), k.as_str())) {
                        Ok(_) => (k.clone(), canonical_number(v).unwrap_or_else(|| v.clone())),
                        Err(_) => (k.clone(), v.clone()),
                    })
                    .collect();
                let key = primary_id_for(entity, &kept);
                out.insert(key, kept);
            }
        }
        serde_json::to_string(&entities).unwrap_or_default()
    }
}

/// The fields that are documentation only, by entity, left out of the computational identity
/// ([`MathIr::computational_json`]): each `description` of an entity of moqui-math that no reader of the language or of
/// an engine reads, and the name of a definition (`MathModelDef.modelName`, the quoted text of its header), which only
/// titles a chart. Not `moqui.basic.EnumerationType.description`, the symbol of a set, nor
/// `moqui.basic.Enumeration.description`, a member's name when it has no `enumCode`: both are read.
pub const DOCUMENTARY: [(&str, &str); 40] = [
    ("moqui.math.ApproximatedFunction", "description"),
    ("moqui.math.CoordinateSystem", "description"),
    ("moqui.math.Graph", "description"),
    ("moqui.math.GraphContent", "description"),
    ("moqui.math.MathModel", "description"),
    ("moqui.math.MathModelDef", "description"),
    ("moqui.math.MathModelDef", "modelName"),
    ("moqui.math.MathModelDefCategory", "description"),
    ("moqui.math.MathModelDefComposition", "description"),
    ("moqui.math.MathModelDefContent", "description"),
    ("moqui.math.MathModelDefIdentification", "description"),
    ("moqui.math.Matrix", "description"),
    ("moqui.math.MatrixContent", "description"),
    ("moqui.math.Mesh", "description"),
    ("moqui.math.MeshContent", "description"),
    ("moqui.math.MeshGroup", "description"),
    ("moqui.math.MeshGroupMember", "description"),
    ("moqui.math.MeshKCell", "description"),
    ("moqui.math.MeshKCellQuality", "description"),
    ("moqui.math.MeshQuality", "description"),
    ("moqui.math.ParameterDef", "description"),
    ("moqui.math.ParametricPathContent", "description"),
    ("moqui.math.Tensor", "description"),
    ("moqui.math.TensorContent", "description"),
    ("moqui.math.TensorDecomposition", "description"),
    ("moqui.math.TrajectoryStats", "description"),
    ("moqui.math.Transformation", "description"),
    ("moqui.math.Vector", "description"),
    ("moqui.math.VectorContent", "description"),
    ("moqui.math.ct.Adjunction", "description"),
    ("moqui.math.ct.Category", "description"),
    ("moqui.math.ct.CategoryConstruction", "description"),
    ("moqui.math.ct.CategoryObject", "description"),
    ("moqui.math.ct.Functor", "description"),
    ("moqui.math.ct.Morphism", "description"),
    ("moqui.math.ct.MorphismCompositionComponent", "description"),
    ("moqui.math.ct.MorphismEquation", "description"),
    ("moqui.math.ct.MorphismParameterBinding", "description"),
    ("moqui.math.ct.NaturalTransformation", "description"),
    ("moqui.math.ct.UniversalConstruction", "description"),
];

/// Fields the database fills at the write (`default="ec.user.…"` in entity/MathEntities.xml), by entity; `*` for
/// the stamps the entity facade writes on every entity.
pub const DB_FILLED: [(&str, &str); 27] = [
    ("*", "lastUpdatedStamp"),
    ("*", "createdStamp"),
    ("moqui.math.ParameterDef", "userId"),
    ("moqui.math.ParameterLog", "observedDate"),
    ("moqui.math.VectorContent", "contentDate"),
    ("moqui.math.VectorContent", "userId"),
    ("moqui.math.MatrixContent", "contentDate"),
    ("moqui.math.MatrixContent", "userId"),
    ("moqui.math.TensorContent", "contentDate"),
    ("moqui.math.TensorContent", "userId"),
    ("moqui.math.MathModelDefIdentification", "fromDate"),
    ("moqui.math.MathModelDefContent", "contentDate"),
    ("moqui.math.MathModelDefContent", "userId"),
    ("moqui.math.MathModelRun", "startTime"),
    ("moqui.math.MathModelRun", "userId"),
    ("moqui.math.MathModelEvent", "eventTimestamp"),
    ("moqui.math.MathModelData", "fromDate"),
    ("moqui.math.MathModelDefComposition", "fromDate"),
    ("moqui.math.MathModelDefCategory", "pseudoId"),
    ("moqui.math.MathModelDefCategoryRollup", "fromDate"),
    ("moqui.math.MathModelDefCategoryMember", "fromDate"),
    ("moqui.math.GraphContent", "contentDate"),
    ("moqui.math.GraphContent", "userId"),
    ("moqui.math.MeshContent", "contentDate"),
    ("moqui.math.MeshContent", "userId"),
    ("moqui.math.ParametricPathContent", "contentDate"),
    ("moqui.math.ParametricPathContent", "userId"),
];

/// Literal defaults of entity/MathEntities.xml (`default="0"`, `default="'N'"`), by entity and field.
pub const LITERAL_DEFAULTS: [(&str, &str, &str); 11] = [
    ("moqui.math.DiagonalExtraction", "axis1", "0"),
    ("moqui.math.DiagonalExtraction", "axis2", "1"),
    ("moqui.math.DiagonalExtraction", "axisOffset", "0"),
    ("moqui.math.TriangularExtraction", "extractionOffset", "0"),
    ("moqui.math.BandExtraction", "lowerBand", "0"),
    ("moqui.math.BandExtraction", "upperBand", "0"),
    ("moqui.math.NormResult", "keepDimensions", "N"),
    ("moqui.math.GraphVertex", "isCutVertex", "N"),
    ("moqui.math.GraphVertex", "notBelongToEdge", "N"),
    ("moqui.math.MeshKCellVertex", "sequenceNum", "1"),
    ("moqui.math.MeshKCellVertex", "isUniqueReference", "N"),
];

fn left_out(entity: &str, field: &str, value: &str) -> bool {
    DB_FILLED.iter().any(|(e, f)| (*e == "*" || *e == entity) && *f == field)
        || LITERAL_DEFAULTS.iter().any(|(e, f, d)| {
            *e == entity && *f == field && (value == *d || canonical_number(value).is_some_and(|v| v == *d))
        })
}

/// A number written once (`7.0` and `007` → `7`), or `None` for a value that is not a number. A decimal is
/// normalized as text, so that two different numbers never become the same (no `f64`, which would round past 2^53);
/// only a number with an exponent goes through `f64`.
fn canonical_number(v: &str) -> Option<String> {
    let (negative, unsigned) = match v.as_bytes().first()? {
        b'-' => (true, &v[1..]),
        b'+' => (false, &v[1..]),
        _ => (false, v),
    };
    if unsigned.contains(['e', 'E']) {
        let plain = unsigned.bytes().all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E'));
        return plain.then(|| v.parse::<f64>().ok()).flatten().filter(|x| x.is_finite()).map(|x| x.to_string());
    }
    let (whole, fraction) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    let digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    if whole.is_empty() && fraction.is_empty() || !digits(whole) || !digits(fraction) {
        return None;
    }
    let whole = match whole.trim_start_matches('0') {
        "" => "0",
        w => w,
    };
    let fraction = fraction.trim_end_matches('0');
    let n = if fraction.is_empty() { whole.to_string() } else { format!("{whole}.{fraction}") };
    Some(if negative && n != "0" { format!("-{n}") } else { n })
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
    // a sample's id is its own only within its function: two functions may each have a P1
    let of_function: &[&str] = match short {
        "ApproximatedFunctionSample" | "ParametricPathPoint" | "TrajectoryPoint" => {
            &["approximatedFunctionId", "approximatedFunctionSampleId"]
        }
        "ParametricPath" | "Trajectory" => &["approximatedFunctionId"],
        _ => &[],
    };
    if !of_function.is_empty() && of_function.iter().all(|k| attrs.contains_key(*k)) {
        return of_function.iter().map(|k| attrs[*k].as_str()).collect::<Vec<_>>().join("|");
    }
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
        "CoordinateSystemAxis" => &["coordinateSystemId", "axisIndex"],
        "TensorElementIndex" => &["tensorElementId", "axisIndex"],
        "TensorDecompositionFactor" => &["transformationId", "modeIndex"],
        "FunctorObjectMapping" => &["functorId", "sourceObjectId"],
        "MorphismCompositionComponent" => &["morphismId", "componentSeqId"],
        "MatrixDecomposition"
        | "TensorDecomposition"
        | "DiagonalExtraction"
        | "TriangularExtraction"
        | "BandExtraction"
        | "BlockMatrixExtraction"
        | "TensorSlice"
        | "CoordinateSystemTransformation" => &["transformationId"],
        "CoordinateSystemBaseVector" => &["coordinateSystemId", "vectorId"],
        "CoordinateSystemMetric" => &["coordinateSystemId"],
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
    /// Writes the IR back as `entity-facade-xml`, each record after the ones it names, so that a database without any
    /// of them loads it.
    pub fn to_seed_xml(&self) -> String {
        let mut xml = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<entity-facade-xml type=\"seed\">\n");
        for (entity, attrs) in closure::load_order(self) {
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

    /// [`numeric_fields::NUMERIC_FIELDS`] are the fields of entity/MathEntities.xml that hold numbers, all of them,
    /// in the order that a binary search takes.
    #[test]
    fn the_numeric_fields_are_those_of_the_entities() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let xml = std::fs::read_to_string(dir.join("entity/MathEntities.xml")).unwrap();
        let mut found = Vec::new();
        let mut entity = String::new();
        for part in xml.split('<') {
            let attr = |name: &str| {
                part.split(&format!(" {name}=\"")).nth(1).and_then(|r| r.split('"').next()).map(str::to_string)
            };
            if part.starts_with("entity ") || part.starts_with("extend-entity ") {
                entity = format!("{}.{}", attr("package").unwrap(), attr("entity-name").unwrap());
            } else if part.starts_with("field ") && attr("type").is_some_and(|t| t.starts_with("number-")) {
                found.push((entity.clone(), attr("name").unwrap()));
            }
        }
        found.sort();
        found.dedup();
        let table: Vec<(String, String)> =
            numeric_fields::NUMERIC_FIELDS.iter().map(|(e, f)| (e.to_string(), f.to_string())).collect();
        assert_eq!(table, found);
        assert!(numeric_fields::NUMERIC_FIELDS.windows(2).all(|w| w[0] < w[1]));
    }

    /// A number is written once in a field that holds numbers, and a code that reads as a number is a code.
    #[test]
    fn a_code_is_not_a_number() {
        let one = |code: &str, value: &str| {
            let mut ir = MathIr::new();
            let fields = |pairs: &[(&str, &str)]| pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            ir.insert_record("moqui.basic.Enumeration", "E1", fields(&[("enumId", "E1"), ("enumCode", code)]));
            ir.insert_record("moqui.math.Parameter", "p", fields(&[("parameterId", "p"), ("numericValue", value)]));
            ir.canonical_json()
        };
        assert_eq!(one("007", "7.0"), one("007", "7"));
        assert_ne!(one("007", "7"), one("7", "7"));
        assert_ne!(one("1.50", "7"), one("1.5", "7"));
    }

    /// [`DB_FILLED`] and [`LITERAL_DEFAULTS`] are the defaults of entity/MathEntities.xml, all of them (but
    /// `TrajectoryRun.lastSuccessfulTrajectoryPointId`, whose default is another field).
    #[test]
    fn the_canonical_defaults_are_those_of_the_entities() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let xml = std::fs::read_to_string(dir.join("entity/MathEntities.xml")).unwrap();
        let mut found = std::collections::BTreeSet::new();
        let mut entity = String::new();
        for part in xml.split('<') {
            let attr = |name: &str| {
                part.split(&format!("{name}=\"")).nth(1).and_then(|r| r.split('"').next()).map(str::to_string)
            };
            if part.starts_with("entity ") {
                entity = format!("{}.{}", attr("package").unwrap(), attr("entity-name").unwrap());
            } else if part.starts_with("field ")
                && let Some(d) = attr("default")
                && entity != "moqui.math.TrajectoryRun"
            {
                found.insert(format!("{entity} {} {}", attr("name").unwrap(), d.trim_matches('\'')));
            }
        }
        let mut tables = std::collections::BTreeSet::new();
        for (e, f) in DB_FILLED.iter().filter(|(e, _)| *e != "*") {
            // a pseudo id is the record's own id until one is given (`default="mathModelDefCategoryId"`)
            let own_id = |e: &str| {
                let name = e.rsplit('.').next().unwrap();
                format!("{}{}Id", name[..1].to_lowercase(), &name[1..])
            };
            let d = match *f {
                f if f.ends_with("userId") => "ec.user.userId".to_string(),
                "pseudoId" => own_id(e),
                _ => "ec.user.nowTimestamp".to_string(),
            };
            tables.insert(format!("{e} {f} {d}"));
        }
        for (e, f, d) in LITERAL_DEFAULTS {
            tables.insert(format!("{e} {f} {d}"));
        }
        assert_eq!(tables, found);
    }

    #[test]
    fn the_computational_identity_leaves_out_documentation_only() {
        let ir = |matrix: &str, rows: &str, set: &str| {
            MathIr::from_seed_xml(&format!(
                r#"<entity-facade-xml><moqui.math.MathModelDef mathModelDefId="D" description="{matrix}"/>
                <moqui.math.Matrix matrixId="D_A" rows="{rows}" cols="3" description="{matrix}"/>
                <moqui.basic.EnumerationType enumTypeId="D_J" description="{set}"/></entity-facade-xml>"#
            ))
            .unwrap()
        };
        let reactor = ir("Reactor dynamics", "3", "J");
        // a description written better: the same computation, another record
        let chemical = ir("Dynamics of the chemical reactor", "3", "J");
        assert_eq!(reactor.computational_json(), chemical.computational_json());
        assert_ne!(reactor.canonical_json(), chemical.canonical_json());
        // a size: another computation
        assert_ne!(reactor.computational_json(), ir("Reactor dynamics", "4", "J").computational_json());
        // the symbol of a set is read: never left out
        assert_ne!(reactor.computational_json(), ir("Reactor dynamics", "3", "K").computational_json());
    }

    #[test]
    fn the_canonical_form_leaves_out_what_the_database_adds() {
        let a = MathIr::from_seed_xml(
            r#"<entity-facade-xml><moqui.math.Parameter parameterId="P_k" numericValue="7"/>
            <moqui.math.DiagonalExtraction transformationId="T" axis1="0" axisOffset="2"/>
            <moqui.math.MathModelData mathModelDataId="m_Data_1" mathModelId="m" sequenceNum="1"/></entity-facade-xml>"#,
        )
        .unwrap();
        let b = MathIr::from_seed_xml(
            r#"<entity-facade-xml><moqui.math.Parameter parameterId="P_k" numericValue="7.000000" lastUpdatedStamp="2026-12-07 10:00:00"/>
            <moqui.math.DiagonalExtraction transformationId="T" axisOffset="2.0" axis2="1"/>
            <moqui.math.MathModelData mathModelDataId="m_Data_1" mathModelId="m" sequenceNum="1" fromDate="2026-12-07 10:00:00"/></entity-facade-xml>"#,
        )
        .unwrap();
        assert_eq!(a.canonical_json(), b.canonical_json());
        let c = MathIr::from_seed_xml(
            r#"<entity-facade-xml><moqui.math.Parameter parameterId="P_k" numericValue="7.5"/></entity-facade-xml>"#,
        )
        .unwrap();
        assert_ne!(a.canonical_json(), c.canonical_json());
    }

    #[test]
    fn a_canonical_number_is_written_once_and_never_rounded() {
        for (v, n) in [
            ("7", "7"),
            ("7.000", "7"),
            ("007.50", "7.5"),
            ("-0.0", "0"),
            ("+3", "3"),
            (".5", "0.5"),
            ("1e-9", "0.000000001"),
            ("9007199254740993", "9007199254740993"),
        ] {
            assert_eq!(canonical_number(v).as_deref(), Some(n), "{v}");
        }
        for v in ["", "-", ".", "1.2.3", "abc", "1-2", "0x10"] {
            assert_eq!(canonical_number(v), None, "{v}");
        }
        // two ids that read as the same number stay two records
        let ir = MathIr::from_seed_xml(
            r#"<entity-facade-xml><moqui.math.Parameter parameterId="01" numericValue="1"/>
            <moqui.math.Parameter parameterId="1" numericValue="1"/></entity-facade-xml>"#,
        )
        .unwrap();
        let c: serde_json::Value = serde_json::from_str(&ir.canonical_json()).unwrap();
        assert_eq!(c["moqui.math.Parameter"].as_object().unwrap().len(), 2);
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
        assert!(n >= 25, "only {n} corpus files tested");
    }

    /// The texts of the corpus and of the pipelines of the tests.
    fn texts() -> Vec<PathBuf> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        ["test/math", "test/fixtures/pipeline"]
            .iter()
            .flat_map(|d| std::fs::read_dir(dir.join(d)).unwrap().flatten().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("math"))
            .collect()
    }

    /// A seed names a record only after it has written it, by the foreign keys of entity/MathEntities.xml: an empty
    /// database loads it.
    #[test]
    fn a_seed_is_in_the_order_of_the_foreign_keys() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let entities = std::fs::read_to_string(dir.join("entity/MathEntities.xml")).unwrap();
        // entity -> the fields of its key; the keys it names: the entity and, for each field here, the one there
        let mut keys: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut named: BTreeMap<String, Vec<(String, Vec<(String, String)>)>> = BTreeMap::new();
        for (id, field) in [("EnumerationType", "enumTypeId"), ("Enumeration", "enumId")] {
            keys.insert(format!("moqui.basic.{id}"), vec![field.into()]);
        }
        named.insert("moqui.basic.Enumeration".into(), vec![("moqui.basic.EnumerationType".into(), vec![])]);
        let mut entity = String::new();
        let mut open = false;
        for part in entities.split('<') {
            let attr =
                |name: &str| part.split(&format!(" {name}=\"")).nth(1).and_then(|r| r.split('"').next()).map(str::to_string);
            if part.starts_with("entity ") || part.starts_with("extend-entity ") {
                entity = format!("{}.{}", attr("package").unwrap(), attr("entity-name").unwrap());
            } else if part.starts_with("field ") && attr("is-pk").as_deref() == Some("true") {
                keys.entry(entity.clone()).or_default().push(attr("name").unwrap());
            } else if part.starts_with("relationship ") {
                open = attr("type").as_deref() == Some("one");
                if open {
                    named.entry(entity.clone()).or_default().push((attr("related").unwrap(), vec![]));
                }
            } else if part.starts_with("key-map ") && open {
                let here = attr("field-name").unwrap();
                let there = attr("related").unwrap_or_default();
                named.get_mut(&entity).unwrap().last_mut().unwrap().1.push((here, there));
            }
        }
        let mut checked = 0;
        for p in texts() {
            let src = std::fs::read_to_string(&p).unwrap();
            let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
            let ir = MathIr::from_seed_xml(&translate(&src, "t.math", &vocab, &Options::default()).unwrap().xml).unwrap();
            let order = closure::load_order(&ir);
            assert_eq!(order.len(), ir.entities.values().map(BTreeMap::len).sum::<usize>(), "{p:?}");
            let written = |e: &str, attrs: &BTreeMap<String, String>| {
                keys.get(e).map(|k| (e.to_string(), k.iter().map(|f| attrs.get(f).cloned()).collect::<Vec<_>>()))
            };
            let all: std::collections::BTreeSet<_> = order.iter().filter_map(|(e, a)| written(e, a)).collect();
            let mut before = std::collections::BTreeSet::new();
            for (e, attrs) in order {
                for (there, fields) in named.get(e).into_iter().flatten() {
                    let Some(key) = keys.get(there) else { continue };
                    let of = |k: &String| match fields.iter().find(|(_, t)| t == k || t.is_empty() && fields.len() == 1) {
                        Some((here, _)) => attrs.get(here).cloned(),
                        None => attrs.get(k).cloned(),
                    };
                    let target = (there.clone(), key.iter().map(of).collect::<Vec<_>>());
                    if all.contains(&target) && Some(&target) != written(e, attrs).as_ref() {
                        assert!(before.contains(&target), "{p:?}: {e} {attrs:?} is before {target:?}");
                        checked += 1;
                    }
                }
                before.extend(written(e, attrs));
            }
        }
        assert!(checked > 3000, "only {checked} references checked");
    }

    /// Every record of a translated file with models is in the closure of one of its models (Language.md 11.2).
    #[test]
    fn corpus_closures_cover_every_record() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let vocab = SeedVocabulary::load_from_component_dir(&dir).unwrap();
        let mut failures = Vec::new();
        for p in texts() {
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            let src = std::fs::read_to_string(&p).unwrap();
            let ir = MathIr::from_seed_xml(&translate(&src, &name, &vocab, &Options::default()).unwrap().xml).unwrap();
            let Some(models) = ir.entities.get("moqui.math.MathModel") else {
                continue;
            };
            let mut covered = std::collections::BTreeSet::new();
            for id in models.keys() {
                let c = closure::closure(id, &ir).unwrap().unwrap();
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
            let c = closure::closure(model, &ir).unwrap().unwrap();
            c.entities.get("moqui.math.Parameter").map(|m| m.keys().cloned().collect()).unwrap_or_default()
        };
        let a = params("plan_a");
        assert!(a.contains(&"Plan_k".to_string()), "{a:?}");
        assert!(!a.iter().any(|p| p.starts_with("Plan_B")), "{a:?}");
        assert!(params("plan_b").contains(&"Plan_B_k".to_string()));
    }

    /// A vector in a frame that is oblique, has its origin elsewhere and hangs from a parent, with a transformation
    /// between the two (Language.md 11.2, rule 4, and 11.3).
    const FRAMES: &str = r#"<entity-facade-xml type="seed">
        <moqui.math.MathModelDef mathModelDefId="D"/>
        <moqui.math.MathModel mathModelId="m" mathModelDefId="D"/>
        <moqui.math.MathModelData mathModelDataId="1" mathModelDefId="D" vectorId="p"/>
        <moqui.math.Vector vectorId="p" symbol="p" coordinateSystemId="tool"/>
        <moqui.math.CoordinateSystem coordinateSystemId="tool" parentSystemId="base" originVectorId="o" transformationToParentSystemId="T"/>
        <moqui.math.CoordinateSystem coordinateSystemId="base"/>
        <moqui.math.Vector vectorId="o" symbol="o" coordinateSystemId="base"/>
        <moqui.math.VectorComponent vectorComponentId="o1" vectorId="o" componentIndex="0" realValue="1"/>
        <moqui.math.CoordinateSystemBaseVector coordinateSystemId="tool" vectorId="e1" baseIndex="0"/>
        <moqui.math.CoordinateSystemBaseVector coordinateSystemId="tool" vectorId="e2" baseIndex="1"/>
        <moqui.math.Vector vectorId="e1" symbol="i" coordinateSystemId="tool"/>
        <moqui.math.Vector vectorId="e2" symbol="j"/>
        <moqui.math.CoordinateSystemMetric coordinateSystemId="tool" gramMatrixId="G"/>
        <moqui.math.Matrix matrixId="G" symbol="G"/>
        <moqui.math.MatrixComponent matrixComponentId="G11" matrixId="G" rowIndex="0" columnIndex="0" realValue="4"/>
        <moqui.math.Transformation transformationId="T"/>
        <moqui.math.CoordinateSystemTransformation transformationId="T" sourceCoordinateSystemId="tool" targetCoordinateSystemId="base" matrixId="A"/>
        <moqui.math.Matrix matrixId="A"/>
        <moqui.math.CoordinateSystem coordinateSystemId="other"/>
        <moqui.math.CoordinateSystemBaseVector coordinateSystemId="other" vectorId="x1" baseIndex="0"/>
        <moqui.math.Vector vectorId="x1"/>
    </entity-facade-xml>"#;

    #[test]
    fn a_frame_is_read_with_its_basis_metric_origin_and_parent() {
        let ir = MathIr::from_seed_xml(FRAMES).unwrap();
        let all: usize = ir.entities.values().map(BTreeMap::len).sum();
        let size = |c: &MathIr| c.entities.values().map(BTreeMap::len).sum::<usize>();
        let c = closure::closure("m", &ir).unwrap().unwrap();
        assert_eq!(size(&c), all - 3, "all but the frame nothing names: {:?}", c.entities);
        assert_eq!(c.entities["moqui.math.CoordinateSystemBaseVector"].len(), 2);
        assert!(!c.entities["moqui.math.CoordinateSystem"].contains_key("other"));
        let d = closure::definition_closure("D", &ir).unwrap().unwrap();
        assert_eq!(size(&d), all - 4);
        let t = closure::transformation_closure("T", &ir).unwrap().unwrap();
        assert!(t.entities.contains_key("moqui.math.CoordinateSystemMetric"));
        // the seed it is exported as reads back the same, and no record comes before a frame it has a foreign key to
        let again = MathIr::from_seed_xml(&c.to_seed_xml()).unwrap();
        assert_eq!(again.canonical_json(), c.canonical_json());
        let order = closure::load_order(&c);
        let at = |entity: &str, field: &str, id: &str| {
            order.iter().position(|(e, a)| *e == entity && a.get(field).is_some_and(|v| v == id)).unwrap()
        };
        let frame = at("moqui.math.CoordinateSystem", "coordinateSystemId", "base");
        assert!(frame < at("moqui.math.Vector", "vectorId", "o"));
        let tool = at("moqui.math.CoordinateSystem", "coordinateSystemId", "tool");
        assert!(frame < tool && tool < at("moqui.math.Vector", "vectorId", "e1"));
        assert!(tool < at("moqui.math.CoordinateSystemTransformation", "transformationId", "T"));
    }

    #[test]
    fn what_goes_with_a_model_leaves_the_frames_it_reads() {
        let ir = MathIr::from_seed_xml(FRAMES).unwrap();
        for c in [closure::owned_closure("m", &ir), closure::owned_definition_closure("D", &ir)] {
            let c = c.unwrap().unwrap();
            assert!(c.entities["moqui.math.Vector"].keys().eq(["p"]), "{:?}", c.entities);
            for gone in ["CoordinateSystem", "CoordinateSystemBaseVector", "CoordinateSystemMetric", "Matrix"] {
                assert!(!c.entities.contains_key(&format!("moqui.math.{gone}")), "{gone}");
            }
        }
        // the frames of a transformation of its own are the model's, without their geometry
        let own = FRAMES.replace("vectorId=\"p\"/>\n        <moqui.math.Vector", "transformationId=\"T\"/>\n        <moqui.math.Vector");
        let c = closure::owned_definition_closure("D", &MathIr::from_seed_xml(&own).unwrap()).unwrap().unwrap();
        assert_eq!(c.entities["moqui.math.CoordinateSystem"].len(), 2);
        assert!(!c.entities.contains_key("moqui.math.CoordinateSystemMetric"));
        assert!(!c.entities.contains_key("moqui.math.Vector"));
    }

    #[test]
    fn arbitrary_ids_and_even_unused_parameters_follow_explicit_ownership() {
        let xml = r#"<entity-facade-xml type="seed">
            <moqui.math.MathModelDef mathModelDefId="Plan"/>
            <moqui.math.MathModelData mathModelDataId="98" mathModelDefId="Plan" parameterId="47"/>
            <moqui.math.Parameter parameterId="47" parameterAlias="rate"/>
            <moqui.math.Parameter parameterId="Plan_rate" parameterAlias="rate"/>
        </entity-facade-xml>"#;
        let ir = MathIr::from_seed_xml(xml).unwrap();
        let c = closure::definition_closure("Plan",&ir).unwrap().unwrap();
        let p = &c.entities["moqui.math.Parameter"];
        assert!(p.contains_key("47") && !p.contains_key("Plan_rate"));
        let invalid = xml.replace("parameterId=\"47\"/>","mathModelId=\"instance\" parameterId=\"47\"/>");
        assert!(closure::definition_closure("Plan",&MathIr::from_seed_xml(&invalid).unwrap()).is_err());
    }
}
