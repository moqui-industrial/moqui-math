//! The data files of a model (Language.md 8.6, T7.2): each content record of the model whose object the caller's
//! `inputs` do not give is read under `data-root`, checked by sha256 against its manifest and its `arrayChecksum`
//! (`E020`) and by element type against its object's kind (`E021`), and becomes the input of its symbol.

use math_engines::tensor::{TensorData, npy_element, read_npy, read_safetensors_tensor, safetensors_element};
use math_engines::{Inputs, MathError};
use math_ir::MathIr;
use math_text::text;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// A content entity: its key field, the field of its object, the object's entity and the object's parent field.
struct Kind {
    entity: &'static str,
    key: &'static str,
    object: &'static str,
    object_entity: &'static str,
    parent: &'static str,
}

const KINDS: [Kind; 3] = [
    Kind {
        entity: "moqui.math.TensorContent",
        key: "tensorContentId",
        object: "tensorId",
        object_entity: "moqui.math.Tensor",
        parent: "parentTensorId",
    },
    Kind {
        entity: "moqui.math.MatrixContent",
        key: "matrixContentId",
        object: "matrixId",
        object_entity: "moqui.math.Matrix",
        parent: "parentMatrixId",
    },
    Kind {
        entity: "moqui.math.VectorContent",
        key: "vectorContentId",
        object: "vectorId",
        object_entity: "moqui.math.Vector",
        parent: "parentVectorId",
    },
];

/// A checksum to write on a content record that had none: its `arrayChecksum`, or the `contentHash` of a definition's
/// content.
#[derive(Debug, Clone, PartialEq)]
pub struct Checksum {
    pub entity: &'static str,
    pub key: &'static str,
    pub field: &'static str,
    pub id: String,
    pub value: String,
}

/// The file of a function implemented by content (Language.md 8.6, phase 3 section 3), read and checked.
#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    /// The `mathModelDefContentId`.
    pub id: String,
    pub bytes: Vec<u8>,
    pub sha256: String,
    /// The `contentHash` to write when the record had none.
    pub checksum: Option<Checksum>,
}

/// The ONNX graphs the model's calls name (`TtOpaqueFunction` with a `MmCntOnnx` content), each read under
/// `data_root` and checked against its record's `contentHash` when it has one (`E020` otherwise).
pub fn graphs(ir: &MathIr, data_root: &Path, max_bytes: usize) -> Result<Vec<Graph>, MathError> {
    let contents = ir.entities.get("moqui.math.MathModelDefContent");
    let mut named: Vec<&String> = ir
        .entities
        .get("moqui.math.Transformation")
        .into_iter()
        .flatten()
        .filter(|(_, a)| a.get("transformationTypeEnumId").map(String::as_str) == Some("TtOpaqueFunction"))
        .filter_map(|(_, a)| a.get("mathModelDefContentId"))
        .collect();
    named.sort();
    named.dedup();
    let mut out = Vec::new();
    for id in named {
        let Some(record) = contents.and_then(|c| c.get(id)) else {
            continue;
        };
        if record.get("contentTypeEnumId").map(String::as_str) != Some("MmCntOnnx") {
            continue;
        }
        let Some(location) = record.get("contentLocation") else {
            continue;
        };
        let bytes = read_under(data_root, id, location, max_bytes)?;
        let sha = sha256_hex(&bytes);
        let checksum = match record.get("contentHash").filter(|c| !c.is_empty()) {
            Some(recorded) => {
                let expected = recorded.trim_start_matches("sha256:").to_lowercase();
                if expected != sha {
                    return Err(MathError::coded(
                        "E020",
                        text!(
                            "${record}: ${location} has sha256 ${found}, its contentHash says ${expected}",
                            record = id,
                            location,
                            found = sha,
                            expected
                        ),
                        id,
                    ));
                }
                None
            }
            None => Some(Checksum {
                entity: "moqui.math.MathModelDefContent",
                key: "mathModelDefContentId",
                field: "contentHash",
                id: id.clone(),
                value: format!("sha256:{sha}"),
            }),
        };
        out.push(Graph {
            id: id.clone(),
            bytes,
            sha256: sha,
            checksum,
        });
    }
    Ok(out)
}

/// What the model's files give to the run.
#[derive(Debug, Default)]
pub struct Loaded {
    pub tensors: Vec<(String, TensorData)>,
    pub checksums: Vec<Checksum>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// The element kind and width a declared object holds: a `Matrix` or a `Vector` is ℝ in `float64`.
fn declared(data_type: Option<&str>) -> (char, usize) {
    match data_type.unwrap_or("DtFloat64") {
        "DtFloat32" => ('f', 4),
        "DtFloat16" | "DtBFloat16" => ('f', 2),
        "DtInt64" => ('i', 8),
        "DtInt32" => ('i', 4),
        "DtInt8" => ('i', 1),
        "DtUInt8" => ('u', 1),
        "DtBool" => ('b', 1),
        "DtComplex64" => ('c', 8),
        "DtComplex128" => ('c', 16),
        _ => ('f', 8),
    }
}

/// Whether a file of `file` element type may hold an object of `decl`: the same kind, never narrower.
fn fits(file: (char, usize), decl: (char, usize)) -> bool {
    match (file.0, decl.0) {
        (f, d) if f == d => file.1 <= decl.1,
        // an unsigned file in a wider signed integer
        ('u', 'i') => file.1 < decl.1,
        // real numbers in a complex type, whose parts are half of it
        ('f', 'c') => 2 * file.1 <= decl.1,
        _ => false,
    }
}

fn type_name((kind, width): (char, usize)) -> String {
    match kind {
        'f' => format!("float{}", width * 8),
        'i' => format!("int{}", width * 8),
        'u' => format!("uint{}", width * 8),
        'b' => "bool".to_string(),
        'c' => format!("complex{}", width * 8),
        k => format!("{k}{width}"),
    }
}

/// The manifest's sha256 by file name: `{"file": "<hex>"}` or that object as the member `checksums`.
fn manifest(bytes: &[u8]) -> Option<HashMap<String, String>> {
    let json: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let map = match json.get("checksums") {
        Some(serde_json::Value::Object(m)) => m,
        _ => json.as_object()?,
    };
    Some(
        map.iter()
            .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_lowercase())))
            .collect(),
    )
}

/// A content record of the model to read: the object's symbol is not in the inputs.
struct Pending<'a> {
    kind: &'static Kind,
    id: &'a String,
    record: &'a BTreeMap<String, String>,
    object: &'a String,
    attrs: Option<&'a BTreeMap<String, String>>,
    symbol: &'a String,
    location: &'a String,
}

/// The symbols of model `model_id` whose values are in a data file.
pub fn symbols<'a>(ir: &'a MathIr, model_id: &str) -> Vec<&'a str> {
    pending(ir, model_id, &Inputs::default())
        .into_iter()
        .map(|p| p.symbol.as_str())
        .collect()
}

/// The content records of model `model_id` in `ir` whose symbols `given` does not have.
fn pending<'a>(ir: &'a MathIr, model_id: &str, given: &Inputs) -> Vec<Pending<'a>> {
    let records = |entity: &str| ir.entities.get(entity).into_iter().flat_map(|m| m.iter());
    // the model's objects: those that its own MathModelData name, and those of its definition that it gives no value for
    let def = ir
        .entities
        .get("moqui.math.MathModel")
        .and_then(|m| m.get(model_id))
        .and_then(|m| m.get("mathModelDefId"));
    let links = |owner: &str, id: &str| -> Vec<(&Kind, &'a String)> {
        records("moqui.math.MathModelData")
            .filter(|(_, a)| a.get(owner).map(String::as_str) == Some(id) && !a.contains_key("generatedByRunId"))
            .flat_map(|(_, a)| KINDS.iter().filter_map(|k| Some((k, a.get(k.object)?))))
            .collect()
    };
    let mut objects: HashMap<&str, std::collections::HashSet<&str>> = HashMap::new();
    let mut given_by_model: std::collections::HashSet<(&str, &str)> = std::collections::HashSet::new();
    for (k, id) in links("mathModelId", model_id) {
        objects.entry(k.object_entity).or_default().insert(id);
        if let Some(parent) = ir
            .entities
            .get(k.object_entity)
            .and_then(|m| m.get(id))
            .and_then(|o| o.get(k.parent))
        {
            given_by_model.insert((k.object_entity, parent));
        }
    }
    for (k, id) in def.map(|d| links("mathModelDefId", d)).unwrap_or_default() {
        if !given_by_model.contains(&(k.object_entity, id.as_str())) {
            objects.entry(k.object_entity).or_default().insert(id);
        }
    }
    let mut all = Vec::new();
    for kind in &KINDS {
        for (id, record) in records(kind.entity) {
            let Some(object) = record.get(kind.object) else {
                continue;
            };
            if !objects
                .get(kind.object_entity)
                .is_some_and(|o| o.contains(object.as_str()))
            {
                continue;
            }
            let attrs = ir.entities.get(kind.object_entity).and_then(|m| m.get(object));
            // the symbol is the definition object's, the model object's parent
            let symbol = attrs.and_then(|o| {
                o.get("symbol").or_else(|| {
                    o.get(kind.parent)
                        .and_then(|p| ir.entities.get(kind.object_entity)?.get(p)?.get("symbol"))
                })
            });
            let Some(symbol) = symbol else { continue };
            if given.tensors.contains_key(symbol) || given.keyed.contains_key(symbol) {
                continue;
            }
            let Some(location) = record.get("contentLocation") else {
                continue;
            };
            all.push(Pending {
                kind,
                id,
                record,
                object,
                attrs,
                symbol,
                location,
            });
        }
    }
    all
}

/// The bytes of `path` under `data_root`, for the content record of `object` (`E020` when it cannot be read).
fn read_under(data_root: &Path, object: &str, path: &str, max_bytes: usize) -> Result<Vec<u8>, MathError> {
    let unreadable = |problem: String| {
        MathError::coded(
            "E020",
            text!(
                "${record}: ${location} cannot be read under data-root: ${problem}",
                record = object,
                location = path,
                problem
            ),
            object,
        )
    };
    let file = crate::path_guard::resolve_under_root(data_root, path).map_err(|e| unreadable(e.to_string()))?;
    read_at_most(&file, max_bytes)
        .map_err(|e| unreadable(e.to_string()))?
        .map_err(|size| {
            MathError::new(text!(
                "${record}: ${location}: ${bytes} bytes beyond max-tensor-bytes (${limit})",
                record = object,
                location = path,
                bytes = size,
                limit = max_bytes
            ))
        })
}

/// The bytes of a file of at most `limit` bytes, or the size it has beyond: the size first, and never more than the
/// limit read, if the file grows in between.
pub(crate) fn read_at_most(file: &Path, limit: usize) -> std::io::Result<Result<Vec<u8>, u64>> {
    use std::io::Read;
    let size = std::fs::metadata(file)?.len();
    if size > limit as u64 {
        return Ok(Err(size));
    }
    let mut bytes = Vec::with_capacity(size as usize);
    std::fs::File::open(file)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    Ok(if bytes.len() > limit {
        Err(bytes.len() as u64)
    } else {
        Ok(bytes)
    })
}

/// What the data files add to the key of a resident plan (docs/Worker.md): for each file the run reads, its symbol,
/// its location, the tensor named in it and the sha256 of its manifest. The files themselves are not read.
pub fn key_material(
    ir: &MathIr,
    model_id: &str,
    given: &Inputs,
    data_root: &Path,
    max_bytes: usize,
) -> Result<String, MathError> {
    let mut manifests: BTreeMap<&String, String> = BTreeMap::new();
    let mut material = String::new();
    for p in pending(ir, model_id, given) {
        let manifest = match p.record.get("manifestLocation").filter(|k| !k.is_empty()) {
            Some(key) => match manifests.get(key) {
                Some(sha) => sha.clone(),
                None => {
                    let sha = sha256_hex(&read_under(data_root, p.object, key, max_bytes)?);
                    manifests.insert(key, sha.clone());
                    sha
                }
            },
            None => String::new(),
        };
        let name = p.record.get("contentKey").map(String::as_str).unwrap_or_default();
        material.push_str(&format!("{}\u{0}{}\u{0}{name}\u{0}{manifest}\n", p.symbol, p.location));
    }
    Ok(material)
}

/// The files of model `model_id` in `ir` whose symbols `given` does not have, read and checked.
pub fn load(
    ir: &MathIr,
    model_id: &str,
    given: &Inputs,
    data_root: &Path,
    max_bytes: usize,
) -> Result<Loaded, MathError> {
    let mut manifests: BTreeMap<String, HashMap<String, String>> = BTreeMap::new();
    // a .safetensors file is read once for all its tensors of the run
    let mut containers: HashMap<String, (std::rc::Rc<Vec<u8>>, String)> = HashMap::new();
    let mut loaded = Loaded::default();
    // the members of a set the run's inputs give, by the set's type: they are the ones the run uses
    let view = math_engines::model::ModelView::new(ir, Some(model_id)).ok();
    let given_members = |type_id: &str| view.as_ref().and_then(|v| given.sets.get(&v.set_name(type_id)).cloned());
    for p in pending(ir, model_id, given) {
        let Pending {
            kind: k,
            id,
            record: a,
            object,
            attrs,
            symbol,
            location,
        } = p;
        {
            let untrusted = |message: math_text::Text| MathError::coded("E020", message, object);
            let read = |path: &str| read_under(data_root, object, path, max_bytes);
            // the tensor named in a .safetensors file
            let tensor = a
                .get("contentKey")
                .filter(|_| a.get("contentTypeEnumId").map(String::as_str) == Some("TCntSafTen"));
            let (bytes, sha) = match (tensor, containers.get(location)) {
                (Some(_), Some((bytes, sha))) => (bytes.clone(), sha.clone()),
                _ => {
                    let bytes = std::rc::Rc::new(read(location)?);
                    let sha = sha256_hex(&bytes);
                    if tensor.is_some() {
                        containers.insert(location.clone(), (bytes.clone(), sha.clone()));
                    }
                    (bytes, sha)
                }
            };
            if let Some(key) = a.get("manifestLocation").filter(|k| !k.is_empty()) {
                if !manifests.contains_key(key) {
                    let m = manifest(&read(key)?).ok_or_else(|| {
                        untrusted(text!(
                            "${record}: ${manifest} is not a JSON object of sha256 by file name",
                            record = object,
                            manifest = key
                        ))
                    })?;
                    manifests.insert(key.clone(), m);
                }
                let dir = Path::new(key).parent().unwrap_or(Path::new(""));
                let name = Path::new(location).strip_prefix(dir).unwrap_or(Path::new(location));
                match manifests[key].get(&name.to_string_lossy().to_string()) {
                    None => {
                        return Err(untrusted(text!(
                            "${record}: ${location} is not in its manifest ${manifest}",
                            record = object,
                            location,
                            manifest = key
                        )));
                    }
                    Some(expected) if *expected != sha => {
                        return Err(untrusted(text!(
                            "${record}: ${location} has sha256 ${found}, its manifest ${manifest} says ${expected}",
                            record = object,
                            location,
                            found = sha,
                            manifest = key,
                            expected
                        )));
                    }
                    Some(_) => {}
                }
            }
            match a.get("arrayChecksum").filter(|c| !c.is_empty()) {
                Some(recorded) => {
                    let expected = recorded.trim_start_matches("sha256:").to_lowercase();
                    if expected != sha {
                        return Err(untrusted(text!(
                            "${record}: ${location} has sha256 ${found}, its arrayChecksum says ${expected}",
                            record = object,
                            location,
                            found = sha,
                            expected
                        )));
                    }
                }
                None => loaded.checksums.push(Checksum {
                    entity: k.entity,
                    key: k.key,
                    field: "arrayChecksum",
                    id: id.clone(),
                    value: format!("sha256:{sha}"),
                }),
            }
            // a boolean buffer of docs/BooleanBufferContract.md, with its manifest beside it (BM5)
            if a.get("contentTypeEnumId").map(String::as_str) == Some("TCntBoolBitmap") {
                let value = bits(ir, k, object, attrs, symbol, location, &bytes, a.get("manifestLocation"), &manifests, &read, max_bytes, &given_members)?;
                loaded.tensors.push((symbol.clone(), value));
                continue;
            }
            let decl = declared(attrs.and_then(|o| o.get("dataTypeEnumId")).map(String::as_str));
            let element = match tensor {
                Some(name) => match safetensors_element(&bytes, name) {
                    Ok(Some(element)) => Ok(element),
                    Ok(None) => {
                        return Err(untrusted(text!(
                            "${record}: ${location} has no tensor ${name}",
                            record = object,
                            location,
                            name
                        )));
                    }
                    Err(problem) => Err(problem),
                },
                None => npy_element(&bytes),
            };
            let element = element.map_err(|problem| {
                MathError::coded(
                    "E021",
                    text!(
                        "${record}: ${location} holds an element type that is not read: ${problem}",
                        record = object,
                        location,
                        problem
                    ),
                    object,
                )
            })?;
            if !fits(element, decl) {
                return Err(MathError::coded(
                    "E021",
                    text!(
                        "${record}: ${location} holds ${file}, ${symbol} is ${declared}",
                        record = object,
                        location,
                        file = type_name(element),
                        symbol,
                        declared = type_name(decl)
                    ),
                    object,
                ));
            }
            let value = match tensor {
                Some(name) => read_safetensors_tensor(&bytes, name).map_err(|problem| {
                    untrusted(text!(
                        "${record}: ${location} is not a .safetensors file that can be read: ${problem}",
                        record = object,
                        location,
                        problem
                    ))
                }),
                None => read_npy(&bytes).map_err(|problem| {
                    untrusted(text!(
                        "${record}: ${location} is not a .npy file that can be read: ${problem}",
                        record = object,
                        location,
                        problem
                    ))
                }),
            }?;
            loaded.tensors.push((symbol.clone(), value));
        }
    }
    Ok(loaded)
}

/// A `.bits` file (Language.md 8.6, BM5): its manifest `<file>.json` checked by the directory's manifest, the buffer
/// read by the checks of the contract (`E020` with their code), its axes over known sets with their members' digest.
#[allow(clippy::too_many_arguments)]
fn bits(
    ir: &MathIr,
    k: &Kind,
    object: &str,
    attrs: Option<&BTreeMap<String, String>>,
    symbol: &str,
    location: &str,
    bytes: &[u8],
    manifest_location: Option<&String>,
    manifests: &BTreeMap<String, HashMap<String, String>>,
    read: &dyn Fn(&str) -> Result<Vec<u8>, MathError>,
    max_bytes: usize,
    given_members: &dyn Fn(&str) -> Option<Vec<String>>,
) -> Result<TensorData, MathError> {
    use math_engines::boolean::{BoolArray, Universe};
    let untrusted = |message: math_text::Text| MathError::coded("E020", message, object);
    let decl = declared(attrs.and_then(|o| o.get("dataTypeEnumId")).map(String::as_str));
    if decl.0 != 'b' {
        return Err(MathError::coded(
            "E021",
            text!(
                "${record}: ${location} is a boolean buffer, ${symbol} is ${declared}",
                record = object,
                location,
                symbol,
                declared = type_name(decl)
            ),
            object,
        ));
    }
    let Some(key) = manifest_location.filter(|k| !k.is_empty()) else {
        return Err(untrusted(text!(
            "${record}: ${location} is a boolean buffer without a directory manifest that checks it and its manifest",
            record = object,
            location
        )));
    };
    let side = format!("{location}.json");
    let side_bytes = read(&side)?;
    let dir = Path::new(key).parent().unwrap_or(Path::new(""));
    let name = Path::new(&side).strip_prefix(dir).unwrap_or(Path::new(&side)).to_string_lossy().to_string();
    let found = sha256_hex(&side_bytes);
    match manifests.get(key).and_then(|m| m.get(&name)) {
        None => {
            return Err(untrusted(text!("${record}: ${location} is not in its manifest ${manifest}", record = object, location = side, manifest = key)));
        }
        Some(expected) if *expected != found => {
            return Err(untrusted(text!(
                "${record}: ${location} has sha256 ${found}, its manifest ${manifest} says ${expected}",
                record = object,
                location = side,
                found,
                manifest = key,
                expected
            )));
        }
        Some(_) => {}
    }
    let manifest: serde_json::Value = serde_json::from_slice(&side_bytes)
        .map_err(|problem| untrusted(text!("${record}: ${location} is not JSON: ${problem}", record = object, location = side, problem)))?;
    let array = BoolArray::decode(&manifest, bytes, None, max_bytes as u64).map_err(|f| {
        untrusted(text!("${record}: ${location}: ${code} ${reason}", record = object, location, code = f.code, reason = f.reason))
    })?;
    // the axes over sets whose members the model knows carry their digest: another revision of a set is refused
    let id = object.to_string();
    let parent = ir.entities.get(k.object_entity).and_then(|m| m.get(&id)).and_then(|o| o.get(k.parent)).cloned();
    let domains = match math_engines::indexing::axes(ir, k.object_entity, &id)? {
        Some(d) => Some(d),
        None => match &parent {
            Some(p) => math_engines::indexing::axes(ir, k.object_entity, p)?,
            None => None,
        },
    };
    for (axis, domain) in domains.iter().flatten().enumerate() {
        // the members the run's inputs give, else those of the model
        let given = match domain {
            math_engines::indexing::Domain::Set { type_id: Some(t), .. } => given_members(t),
            _ => None,
        };
        let Some(members) = (match given {
            Some(m) => Some(m),
            None => math_engines::indexing::members(ir, domain)?,
        }) else {
            continue;
        };
        let want = Universe::of(&members).map_err(|reason| untrusted(reason))?;
        let given = array.axes().get(axis);
        if given.map(Universe::size) != Some(want.size()) || given.and_then(Universe::member_digest) != want.member_digest() {
            return Err(untrusted(text!(
                "${record}: ${location}: BB006 axis ${axis} runs over other members than ${symbol}'s set, or has no member digest",
                record = object,
                location,
                axis,
                symbol
            )));
        }
    }
    let shape = array.shape();
    let data = array.to_bools().into_iter().map(|b| if b { 1.0 } else { 0.0 }).collect();
    TensorData::new(shape, data).map_err(|problem| untrusted(text!("${record}: ${location}: ${problem}", record = object, location, problem)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_may_be_wider_in_the_declaration_never_narrower_nor_of_another_kind() {
        assert!(fits(('f', 4), ('f', 8)));
        assert!(fits(('f', 4), ('f', 4)));
        assert!(!fits(('f', 8), ('f', 4)));
        assert!(fits(('i', 4), ('i', 8)));
        assert!(fits(('u', 1), ('i', 8)));
        assert!(!fits(('u', 8), ('i', 8)));
        assert!(!fits(('f', 8), ('i', 8)));
        assert!(fits(('c', 8), ('c', 16)) && fits(('f', 8), ('c', 16)) && fits(('f', 4), ('c', 8)));
        assert!(!fits(('c', 16), ('c', 8)) && !fits(('f', 8), ('c', 8)) && !fits(('c', 8), ('f', 8)));
        assert!(!fits(('i', 8), ('f', 8)));
        assert!(fits(('b', 1), ('b', 1)));
    }

    /// A `.npy` v1 of `descr` and `shape` holding `data`.
    fn npy(descr: &str, shape: &str, data: &[u8]) -> Vec<u8> {
        let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    /// A model `m` whose matrix `A` (2×2) and tensor `n` (`DtInt64`, 2) come from `d/a.npy` and `d/n.npy`.
    fn ir(checksum: &str) -> MathIr {
        MathIr::from_seed_xml(&format!(
            r#"<entity-facade-xml type="seed">
            <moqui.math.Matrix matrixId="D_A" rows="2" cols="2" symbol="A"/>
            <moqui.math.Tensor tensorId="D_n" symbol="n" rank="1" shape="[2]" dataTypeEnumId="DtInt64"/>
            <moqui.math.Matrix matrixId="m_A" rows="2" cols="2" parentMatrixId="D_A"/>
            <moqui.math.MatrixContent matrixContentId="m_A" matrixId="m_A" contentLocation="d/a.npy" manifestLocation="d/manifest.json" contentTypeEnumId="TCntNpy" {checksum}/>
            <moqui.math.Tensor tensorId="m_n" parentTensorId="D_n" rank="1" shape="[2]" dataTypeEnumId="DtInt64"/>
            <moqui.math.TensorContent tensorContentId="m_n" tensorId="m_n" contentLocation="d/n.npy" manifestLocation="d/manifest.json" contentTypeEnumId="TCntNpy"/>
            <moqui.math.MathModelData mathModelDataId="m_Data_1" mathModelId="m" sequenceNum="1" matrixId="m_A"/>
            <moqui.math.MathModelData mathModelDataId="m_Data_2" mathModelId="m" sequenceNum="2" tensorId="m_n"/>
            </entity-facade-xml>"#
        ))
        .unwrap()
    }

    /// A file of an array that the definition owns serves its models, but not one that gives the array a value itself.
    #[test]
    fn a_file_of_the_definition_serves_the_models_without_a_value_of_their_own() {
        let of = |own: &str| {
            let xml = format!(
                r#"<entity-facade-xml type="seed">
                <moqui.math.MathModelDef mathModelDefId="D"/>
                <moqui.math.MathModel mathModelId="m" mathModelDefId="D"/>
                <moqui.math.Matrix matrixId="D_A" rows="2" cols="2" symbol="A"/>
                <moqui.math.MatrixContent matrixContentId="D_A" matrixId="D_A" contentLocation="d/a.npy"/>
                <moqui.math.MathModelData mathModelDataId="1" mathModelDefId="D" sequenceNum="1" matrixId="D_A"/>{own}
                </entity-facade-xml>"#
            );
            let ir = MathIr::from_seed_xml(&xml).unwrap();
            let found = pending(&ir, "m", &Inputs::default());
            found
                .iter()
                .map(|p| (p.symbol.to_string(), p.object.to_string()))
                .collect::<Vec<_>>()
        };
        assert_eq!(of(""), [("A".to_string(), "D_A".to_string())]);
        let own = r#"<moqui.math.Matrix matrixId="m_A" rows="2" cols="2" parentMatrixId="D_A"/>
            <moqui.math.MathModelData mathModelDataId="2" mathModelId="m" sequenceNum="1" matrixId="m_A"/>"#;
        assert!(of(own).is_empty());
    }

    /// A data root with `a.npy` (`<f4`) and `n.npy` (as given) and their manifest.
    fn root(name: &str, n: &[u8]) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("moqui-math-contents-{}-{name}", std::process::id()));
        let dir = root.join("d");
        std::fs::create_dir_all(&dir).unwrap();
        let a = npy(
            "<f4",
            "(2, 2)",
            &[1f32, 2., 3., 4.]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        std::fs::write(dir.join("a.npy"), &a).unwrap();
        std::fs::write(dir.join("n.npy"), n).unwrap();
        let manifest = serde_json::json!({ "checksums": { "a.npy": sha256_hex(&a), "n.npy": sha256_hex(n) } });
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
        root
    }

    fn ints() -> Vec<u8> {
        npy(
            "<i8",
            "(2,)",
            &[0i64, 1].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        )
    }

    #[test]
    fn a_file_beyond_the_limit_is_not_read() {
        let root = root("limit", &ints());
        let file = root.join("d/a.npy");
        let size = std::fs::metadata(&file).unwrap().len();
        let whole = read_at_most(&file, size as usize).unwrap().unwrap();
        assert_eq!(whole, std::fs::read(&file).unwrap());
        assert_eq!(read_at_most(&file, size as usize - 1).unwrap(), Err(size));
        assert!(read_at_most(&root.join("d/none.npy"), 10).is_err());
    }

    #[test]
    fn the_files_of_the_model_become_its_inputs_with_the_checksums_to_write() {
        let root = root("ok", &ints());
        let loaded = load(&ir(""), "m", &Inputs::default(), &root, 1 << 20).unwrap();
        let by: HashMap<_, _> = loaded.tensors.into_iter().collect();
        assert_eq!(by["A"].data, vec![1., 2., 3., 4.]);
        assert_eq!(by["n"].data, vec![0., 1.]);
        let a = std::fs::read(root.join("d/a.npy")).unwrap();
        assert!(
            loaded
                .checksums
                .iter()
                .any(|c| c.id == "m_A" && c.value == format!("sha256:{}", sha256_hex(&a)))
        );
        // the inputs win: a symbol they give is not read
        let mut given = Inputs::default();
        given
            .tensors
            .insert("A".into(), TensorData::new(vec![2, 2], vec![0.; 4]).unwrap());
        let loaded = load(&ir(""), "m", &given, &root, 1 << 20).unwrap();
        assert_eq!(
            loaded.tensors.iter().map(|(s, _)| s.as_str()).collect::<Vec<_>>(),
            ["n"]
        );
        // a recorded arrayChecksum that is not the file's
        let e = load(
            &ir(r#"arrayChecksum="sha256:00""#),
            "m",
            &Inputs::default(),
            &root,
            1 << 20,
        )
        .unwrap_err();
        assert_eq!(e.code, Some("E020"));
        assert!(
            e.message.to_string().contains("its arrayChecksum says 00"),
            "{}",
            e.message
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_file_changed_or_not_in_the_manifest_or_outside_the_root_is_e020() {
        let root = root("e020", &ints());
        std::fs::write(root.join("d/a.npy"), npy("<f4", "(2, 2)", &[0u8; 16])).unwrap();
        let e = load(&ir(""), "m", &Inputs::default(), &root, 1 << 20).unwrap_err();
        assert_eq!((e.code, e.record.as_deref()), (Some("E020"), Some("m_A")));
        assert!(e.message.to_string().contains("d/a.npy has sha256"), "{}", e.message);
        std::fs::write(root.join("d/manifest.json"), "{}").unwrap();
        let e = load(&ir(""), "m", &Inputs::default(), &root, 1 << 20).unwrap_err();
        assert!(
            e.message
                .to_string()
                .contains(".npy is not in its manifest d/manifest.json"),
            "{}",
            e.message
        );
        let outside = MathIr::from_seed_xml(
            r#"<entity-facade-xml type="seed">
            <moqui.math.Matrix matrixId="m_A" rows="2" cols="2" symbol="A"/>
            <moqui.math.MatrixContent matrixContentId="m_A" matrixId="m_A" contentLocation="../a.npy" contentTypeEnumId="TCntNpy"/>
            <moqui.math.MathModelData mathModelDataId="m_Data_1" mathModelId="m" sequenceNum="1" matrixId="m_A"/>
            </entity-facade-xml>"#,
        )
        .unwrap();
        let e = load(&outside, "m", &Inputs::default(), &root, 1 << 20).unwrap_err();
        assert_eq!(e.code, Some("E020"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_float_file_for_an_integer_object_is_e021() {
        let root = root("e021", &npy("<f8", "(2,)", &[0u8; 16]));
        let e = load(&ir(""), "m", &Inputs::default(), &root, 1 << 20).unwrap_err();
        assert_eq!((e.code, e.record.as_deref()), (Some("E021"), Some("m_n")));
        assert!(
            e.message.to_string().contains("d/n.npy holds float64, n is int64"),
            "{}",
            e.message
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_manifest_is_an_object_of_sha256_or_has_it_as_checksums() {
        let flat = manifest(br#"{"a.npy": "AB"}"#).unwrap();
        assert_eq!(flat["a.npy"], "ab");
        let nested = manifest(br#"{"D": 16, "checksums": {"a.npy": "cd"}}"#).unwrap();
        assert_eq!(nested["a.npy"], "cd");
        assert!(manifest(b"[1]").is_none());
    }

    /// A `.safetensors` file of `(name, dtype, shape, bytes)`.
    fn safetensors(tensors: &[(&str, &str, &[usize], Vec<u8>)]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                name.to_string(),
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, data.len()] }),
            );
        }
        let header = serde_json::Value::Object(header).to_string();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend(data);
        out
    }

    /// A model `m` whose matrix `W` (2×2) is the tensor `name` of `d/w.safetensors`.
    fn safe_ir(name: &str) -> MathIr {
        MathIr::from_seed_xml(&format!(
            r#"<entity-facade-xml type="seed">
            <moqui.math.Matrix matrixId="D_W" rows="2" cols="2" symbol="W"/>
            <moqui.math.Vector vectorId="D_b" dimension="2" symbol="b"/>
            <moqui.math.Matrix matrixId="m_W" rows="2" cols="2" parentMatrixId="D_W"/>
            <moqui.math.MatrixContent matrixContentId="m_W" matrixId="m_W" contentLocation="d/w.safetensors" contentKey="{name}" manifestLocation="d/manifest.json" contentTypeEnumId="TCntSafTen"/>
            <moqui.math.Vector vectorId="m_b" dimension="2" parentVectorId="D_b"/>
            <moqui.math.VectorContent vectorContentId="m_b" vectorId="m_b" contentLocation="d/w.safetensors" contentKey="b" manifestLocation="d/manifest.json" contentTypeEnumId="TCntSafTen"/>
            <moqui.math.MathModelData mathModelDataId="m_Data_1" mathModelId="m" sequenceNum="1" matrixId="m_W"/>
            <moqui.math.MathModelData mathModelDataId="m_Data_2" mathModelId="m" sequenceNum="2" vectorId="m_b"/>
            </entity-facade-xml>"#
        ))
        .unwrap()
    }

    #[test]
    fn a_tensor_of_a_safetensors_file_is_read_by_its_name_the_file_checked_as_a_whole() {
        let root = std::env::temp_dir().join(format!("moqui-math-contents-{}-safe", std::process::id()));
        std::fs::create_dir_all(root.join("d")).unwrap();
        let f32s = |xs: &[f32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let file = safetensors(&[
            ("w", "F32", &[2, 2], f32s(&[1., 2., 3., 4.])),
            // float16: 0.5 is 0x3800, -2 is 0xC000
            ("b", "F16", &[2], vec![0x00, 0x38, 0x00, 0xC0]),
            ("q", "I8", &[2, 2], vec![1, 2, 3, 4]),
        ]);
        std::fs::write(root.join("d/w.safetensors"), &file).unwrap();
        let sha = sha256_hex(&file);
        std::fs::write(
            root.join("d/manifest.json"),
            serde_json::json!({ "w.safetensors": sha }).to_string(),
        )
        .unwrap();
        let loaded = load(&safe_ir("w"), "m", &Inputs::default(), &root, 1 << 20).unwrap();
        let by: HashMap<_, _> = loaded.tensors.into_iter().collect();
        assert_eq!(by["W"].data, vec![1., 2., 3., 4.]);
        assert_eq!(by["b"].data, vec![0.5, -2.0]);
        // the arrayChecksum of each tensor is the file's
        assert_eq!(loaded.checksums.len(), 2);
        assert!(loaded.checksums.iter().all(|c| c.value == format!("sha256:{sha}")));
        // a name the file does not have
        let e = load(&safe_ir("x"), "m", &Inputs::default(), &root, 1 << 20).unwrap_err();
        assert_eq!((e.code, e.record.as_deref()), (Some("E020"), Some("m_W")));
        assert!(e.message.to_string().contains("has no tensor x"), "{}", e.message);
        // an element type the server does not read
        let e = load(&safe_ir("q"), "m", &Inputs::default(), &root, 1 << 20).unwrap_err();
        assert_eq!(e.code, Some("E021"));
        // the file changed: its sha256 is not the manifest's
        let mut changed = file.clone();
        *changed.last_mut().unwrap() ^= 1;
        std::fs::write(root.join("d/w.safetensors"), &changed).unwrap();
        let e = load(&safe_ir("w"), "m", &Inputs::default(), &root, 1 << 20).unwrap_err();
        assert_eq!(e.code, Some("E020"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A definition whose `y ≔ f(x)` calls `f` implemented by `g/m.onnx`, with the content hash given.
    fn graph_ir(hash: &str) -> MathIr {
        MathIr::from_seed_xml(&format!(
            r#"<entity-facade-xml type="seed">
            <moqui.math.MathModelDefContent mathModelDefContentId="D_f" mathModelDefId="D" contentTypeEnumId="MmCntOnnx" contentLocation="g/m.onnx" {hash}/>
            <moqui.math.Transformation transformationId="D_y" transformationTypeEnumId="TtOpaqueFunction" mathModelDefContentId="D_f"/>
            </entity-facade-xml>"#
        ))
        .unwrap()
    }

    fn graph_root(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("moqui-math-graphs-{}-{name}", std::process::id()));
        std::fs::create_dir_all(root.join("g")).unwrap();
        std::fs::write(root.join("g/m.onnx"), b"graph bytes").unwrap();
        root
    }

    #[test]
    fn a_graph_is_read_under_data_root_and_gets_its_content_hash() {
        let root = graph_root("first");
        let sha = sha256_hex(b"graph bytes");
        let g = graphs(&graph_ir(""), &root, 1 << 20).unwrap();
        assert_eq!(g.len(), 1, "only the ONNX content a call names");
        assert_eq!(
            (g[0].id.as_str(), g[0].bytes.as_slice(), g[0].sha256.as_str()),
            ("D_f", &b"graph bytes"[..], sha.as_str())
        );
        let c = g[0].checksum.as_ref().expect("a content hash to write");
        assert_eq!(
            (c.entity, c.key, c.field, c.value.clone()),
            (
                "moqui.math.MathModelDefContent",
                "mathModelDefContentId",
                "contentHash",
                format!("sha256:{sha}")
            )
        );
        // with its hash: nothing to write
        let g = graphs(&graph_ir(&format!(r#"contentHash="sha256:{sha}""#)), &root, 1 << 20).unwrap();
        assert!(g[0].checksum.is_none());
    }

    #[test]
    fn a_graph_that_differs_from_its_hash_or_cannot_be_read_is_e020() {
        let root = graph_root("bad");
        let e = graphs(
            &graph_ir(&format!(r#"contentHash="sha256:{}""#, "0".repeat(64))),
            &root,
            1 << 20,
        )
        .unwrap_err();
        assert_eq!(e.code, Some("E020"), "{}", e.message);
        assert!(e.message.to_string().contains("contentHash"), "{}", e.message);
        std::fs::remove_file(root.join("g/m.onnx")).unwrap();
        let e = graphs(&graph_ir(""), &root, 1 << 20).unwrap_err();
        assert_eq!(e.code, Some("E020"), "{}", e.message);
        let outside = MathIr::from_seed_xml(&graph_ir("").to_seed_xml().replace("g/m.onnx", "../m.onnx")).unwrap();
        let e = graphs(&outside, &root, 1 << 20).unwrap_err();
        assert_eq!(e.code, Some("E020"), "{}", e.message);
    }

    /// BM5: `R ← "r.bits"` of a symbol of 𝔹 over sets is read by the contract's checks, its manifest checked by the
    /// directory's manifest, its axes by the digest of the set's members (Language.md 8.6).
    #[test]
    fn a_boolean_buffer_is_read_by_the_checks_of_its_contract() {
        use math_engines::boolean::{BoolArray, Universe};
        use math_lang::vocab::seed::SeedVocabulary;
        let vocab = SeedVocabulary::load_from_component_dir(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
        let text = |file: &str, elem: &str| {
            format!(
                "definition Reach : LinearAlgebra\n  let A = {{a, b, c}}\n  let R ∈ {elem}^{{A×A}}\n  n ≔ Σ_{{x ∈ A}} Σ_{{y ∈ A}} R_{{x,y}}\n\n\
                 model m ≔ Reach solved by Direct\n  where in \"d/\" verified by \"manifest.json\":\n    R ← \"{file}\"\n"
            )
        };
        let ir_of = |src: &str| match math_lang::translate(src, "r.math", &vocab, &math_lang::Options::default()) {
            Ok(t) => Ok(MathIr::from_seed_xml(&t.xml).unwrap()),
            Err(d) => Err(d),
        };
        // 1 → 2, 2 → 3 over A = {a, b, c}
        let write = |name: &str, members: &[&str], corrupt: Option<&dyn Fn(&mut serde_json::Value, &mut Vec<u8>)>, listed: bool| {
            let root = std::env::temp_dir().join(format!("moqui-math-bits-{}-{name}", std::process::id()));
            let dir = root.join("d");
            std::fs::create_dir_all(&dir).unwrap();
            let u = Universe::of(members).unwrap();
            let mut bits = vec![false; 9];
            bits[1] = true;
            bits[5] = true;
            let (mut manifest, mut payload) = BoolArray::from_elements(vec![u.clone(), u], bits).unwrap().encode();
            if let Some(f) = corrupt {
                f(&mut manifest, &mut payload);
            }
            let side = manifest.to_string();
            std::fs::write(dir.join("r.bits"), &payload).unwrap();
            std::fs::write(dir.join("r.bits.json"), &side).unwrap();
            let mut checksums = serde_json::json!({ "r.bits": sha256_hex(&payload) });
            if listed {
                checksums["r.bits.json"] = serde_json::Value::String(sha256_hex(side.as_bytes()));
            }
            std::fs::write(dir.join("manifest.json"), serde_json::json!({ "checksums": checksums }).to_string()).unwrap();
            root
        };
        let ir = ir_of(&text("r.bits", "𝔹")).unwrap_or_else(|d| panic!("{d:?}"));
        let content = ir.entities["moqui.math.TensorContent"].values().next().unwrap();
        assert_eq!(content.get("contentTypeEnumId").map(String::as_str), Some("TCntBoolBitmap"));
        assert_eq!(content.get("arrayEncodingEnumId").map(String::as_str), Some("TaeBoolPacked"));
        let root = write("ok", &["a", "b", "c"], None, true);
        let loaded = load(&ir, "m", &Inputs::default(), &root, 1 << 20).unwrap_or_else(|e| panic!("{}", e.message));
        let by: HashMap<_, _> = loaded.tensors.into_iter().collect();
        assert_eq!(by["R"].shape, vec![3, 3]);
        assert_eq!(by["R"].data, vec![0., 1., 0., 0., 0., 1., 0., 0., 0.]);
        let refused = |root: &Path, says: &str| {
            let e = load(&ir, "m", &Inputs::default(), root, 1 << 20).unwrap_err();
            assert_eq!(e.code, Some("E020"), "{says}: {}", e.message);
            assert!(e.message.to_string().contains(says), "{says}: {}", e.message);
            let _ = std::fs::remove_dir_all(root);
        };
        // another revision of the set: same size, other members
        refused(&write("digest", &["a", "c", "b"], None, true), "BB006");
        // the manifest beside it is not checked by the directory's manifest
        refused(&write("listed", &["a", "b", "c"], None, false), "r.bits.json is not in its manifest");
        // a padding bit set, its checksum written again so that the padding is reached
        let pad = |m: &mut serde_json::Value, p: &mut Vec<u8>| {
            p[0] |= 0x80;
            m["payloadChecksum"] = serde_json::Value::String(format!("sha256:{}", sha256_hex(p)));
        };
        refused(&write("pad", &["a", "b", "c"], Some(&pad), true), "BB004");
        // a payload that is not its checksum's
        let flip = |_: &mut serde_json::Value, p: &mut Vec<u8>| p[1] ^= 1;
        refused(&write("sum", &["a", "b", "c"], Some(&flip), true), "BB005");
        // a .bits file for a symbol of ℝ
        let d = ir_of(&text("r.bits", "ℝ")).unwrap_err();
        assert!(d.iter().any(|d| d.code == "M028" && d.message.contains("boolean buffer")), "{d:?}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
