//! Rebuild a definition directly from its owned records.

use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A definition and its closure.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StoredDefinition {
    pub def: String,
    /// Each record, as its entity and its fields.
    pub records: Vec<(String, BTreeMap<String, String>)>,
}

type Fields = BTreeMap<String, String>;

/// The records of one closure, with the ways a definition is read from them.
struct Reader<'a> {
    records: &'a [(String, Fields)],
}

fn get<'a>(a: &'a Fields, field: &str) -> Option<&'a str> {
    a.get(field).map(String::as_str).filter(|v| !v.is_empty())
}

/// An integer of the database, where it may read `2.0`.
fn int(a: &Fields, field: &str) -> Option<i64> {
    get(a, field).and_then(|v| v.parse::<f64>().ok()).map(|v| v as i64)
}

impl<'a> Reader<'a> {
    fn all(&self, entity: &str) -> impl Iterator<Item = &'a Fields> + use<'a> {
        let entity = entity.to_string();
        self.records.iter().filter(move |(e, _)| *e == entity).map(|(_, a)| a)
    }

    /// The records of `entity` whose `field` is `id`, in the order of `by`.
    fn of(&self, entity: &str, field: &str, id: &str, by: &str) -> Vec<&'a Fields> {
        let mut out: Vec<&Fields> = self.all(entity).filter(|a| get(a, field) == Some(id)).collect();
        out.sort_by_key(|a| int(a, by).unwrap_or(0));
        out
    }

    fn one(&self, entity: &str, field: &str, id: &str) -> Option<&'a Fields> {
        self.all(entity).find(|a| get(a, field) == Some(id))
    }

    /// The axes of a tensor from its indexing system (Language.md 8.3): each set by its record, its symbol from the
    /// set's `EnumerationType`, never from a label; `None` when the tensor has no indexing system.
    fn indexed_shape(&self, tensor: &str) -> Option<Vec<Dim>> {
        let cs = self.one("moqui.math.Tensor", "tensorId", tensor).and_then(|t| get(t, "coordinateSystemId"))?;
        self.one("moqui.math.CoordinateSystem", "coordinateSystemId", cs)
            .filter(|c| get(c, "coordinateSystemTypeEnumId") == Some("CstIndexed"))?;
        let sizes: Vec<i64> = self
            .of("moqui.math.TensorAxis", "tensorId", tensor, "axisIndex")
            .into_iter()
            .map(|x| int(x, "axisSize").unwrap_or(-1))
            .collect();
        let axes = self.of("moqui.math.CoordinateSystemAxis", "coordinateSystemId", cs, "axisIndex");
        Some(
            axes.into_iter()
                .enumerate()
                .map(|(k, x)| {
                    let size = sizes.get(k).copied().unwrap_or(-1);
                    match get(x, "axisTypeEnumId") {
                        Some("CsatSet") => {
                            let type_id = get(x, "indexEnumTypeId").unwrap_or_default().to_string();
                            let label = self
                                .one("moqui.basic.EnumerationType", "enumTypeId", &type_id)
                                .and_then(|t| get(t, "description"))
                                .unwrap_or(&type_id)
                                .to_string();
                            Dim::S { label, type_id, size, group: get(x, "indexEnumGroupId").map(str::to_string) }
                        }
                        Some("CsatTuples") => {
                            let id = get(x, "tupleTensorId").unwrap_or_default().to_string();
                            let t = self.one("moqui.math.Tensor", "tensorId", &id);
                            Dim::T {
                                label: t.and_then(|t| get(t, "symbol")).unwrap_or(&id).to_string(),
                                arity: t.and_then(|t| int(t, "rank")).unwrap_or(1) as usize,
                                tensor_id: id,
                                size,
                            }
                        }
                        Some("CsatParameter") => {
                            let id = get(x, "parameterId").unwrap_or_default().to_string();
                            let label = self
                                .one("moqui.math.Parameter", "parameterId", &id)
                                .and_then(|p| get(p, "parameterAlias"))
                                .unwrap_or(&id)
                                .to_string();
                            Dim::P { param_id: id, label }
                        }
                        _ => Dim::N(size),
                    }
                })
                .collect(),
        )
    }

    fn shape(&self, tensor: &str) -> Vec<Dim> {
        if let Some(dims) = self.indexed_shape(tensor) {
            return dims;
        }
        let mut out = Vec::new();
        for x in self.of("moqui.math.TensorAxis", "tensorId", tensor, "axisIndex") {
            let size = int(x, "axisSize").unwrap_or(-1);
            let label = get(x, "label").unwrap_or_default().to_string();
            let id = get(x, "refPkPrimaryValue").unwrap_or_default().to_string();
            out.push(match get(x, "refEntityName") {
                Some("moqui.basic.EnumerationType") => Dim::S {
                    label,
                    type_id: id,
                    size,
                    group: None,
                },
                Some("moqui.math.Tensor") => Dim::T {
                    label,
                    arity: self
                        .one("moqui.math.Tensor", "tensorId", &id)
                        .and_then(|t| int(t, "rank"))
                        .unwrap_or(1) as usize,
                    tensor_id: id,
                    size,
                },
                Some("moqui.math.Parameter") => Dim::P { param_id: id, label },
                _ => Dim::N(size),
            });
        }
        out
    }

    /// The texts of a vector's components, in order: the symbol or the number.
    fn components(&self, vector: &str) -> Vec<String> {
        self.of("moqui.math.VectorComponent", "vectorId", vector, "dimensionIndex")
            .into_iter()
            .filter_map(|c| get(c, "symbolicValue").or(get(c, "realValue")).map(str::to_string))
            .collect()
    }

    /// `ẋ = …`: the record whose time derivative is the left side of an equation, and the order of the derivative.
    fn derivative_of(&self, equation: &str) -> Option<(&'a str, usize)> {
        let transformation = |id: &str| self.one("moqui.math.Transformation", "transformationId", id);
        let first = |id: &str| {
            self.of(
                "moqui.math.TransformationOperand",
                "transformationId",
                id,
                "operandIndex",
            )
            .into_iter()
            .next()
        };
        if get(transformation(equation)?, "transformationTypeEnumId") != Some("TtEquality") {
            return None;
        }
        let (mut at, mut order) = (first(equation)?, 0);
        while let Some(t) = get(at, "operandTransformationId") {
            // an acyclic closure: more derivatives than operands would be a cycle (E012 at the run)
            if get(transformation(t)?, "transformationTypeEnumId") != Some("TtTimeDerivative")
                || order > self.records.len()
            {
                return None;
            }
            order += 1;
            at = first(t)?;
        }
        let fields = [
            "operandParameterId",
            "operandVectorId",
            "operandMatrixId",
            "operandTensorId",
        ];
        let id = fields.iter().find_map(|f| get(at, f))?;
        (order > 0).then_some((id, order))
    }
}

pub(super) fn read(stored: &StoredDefinition) -> (DefInfo, Vec<IrRecord>) {
    let mut info = DefInfo {
        id: stored.def.clone(),
        ..Default::default()
    };
    let records = stored.records.clone();
    let d = Reader { records: &records };
    let links = d.of("moqui.math.MathModelData", "mathModelDefId", &stored.def, "sequenceNum");
    let sets: Vec<&str> = links
        .iter()
        .filter_map(|l| {
            if let Some(id) = get(l, "indexEnumTypeId") {
                return get(d.one("moqui.basic.EnumerationType", "enumTypeId", id)?, "description");
            }
            let t = d.one("moqui.math.Tensor", "tensorId", get(l, "tensorId")?)?;
            if get(t, "purposeEnumId") == Some("TpTupleSet") {
                get(t, "symbol")
            } else {
                None
            }
        })
        .collect();
    let mut syms: Vec<(String, Sym)> = Vec::new();
    for t in d.all("moqui.basic.EnumerationType") {
        let (Some(id), Some(name)) = (get(t, "enumTypeId"), get(t, "description")) else {
            continue;
        };
        let of_type: Vec<&Fields> = d.of("moqui.basic.Enumeration", "enumTypeId", id, "sequenceNum");
        for m in &of_type {
            if let (Some(e), Some(code)) = (get(m, "enumId"), get(m, "enumCode").or(get(m, "description"))) {
                info.member_ids
                    .insert((id.to_string(), code.to_string()), e.to_string());
            }
        }
        // a fixed member has its place; one without was only named by the definition or by a model (8.3)
        let members: Vec<String> = of_type
            .iter()
            .filter(|m| get(m, "sequenceNum").is_some())
            .filter_map(|m| get(m, "enumCode").or(get(m, "description")).map(str::to_string))
            .collect();
        let kind = Kind::Set {
            type_id: id.to_string(),
            free: members.is_empty(),
            members,
            ordered: true,
        };
        syms.push((name.to_string(), Sym::new(kind, id.to_string())));
    }
    for p in d.all("moqui.math.Parameter") {
        let (Some(id), Some(name)) = (get(p, "parameterId"), get(p, "parameterAlias")) else {
            continue;
        };
        let mut sym = Sym::new(Kind::Scalar, id.to_string());
        let def = get(p, "parameterDefId").unwrap_or_default();
        sym.def_id = Some(def.to_string());
        let code = d
            .one("moqui.math.ParameterDef", "parameterDefId", def)
            .and_then(|x| get(x, "parameterCode"));
        sym.code = Some(code.map_or_else(|| transliterate_ascii(name), str::to_string));
        sym.uom = get(p, "parameterUomId").map(str::to_string);
        sym.value = get(p, "numericValue").and_then(|v| v.parse().ok());
        syms.push((name.to_string(), sym));
    }
    for (entity, field) in [
        ("moqui.math.Vector", "vectorId"),
        ("moqui.math.Matrix", "matrixId"),
        ("moqui.math.Tensor", "tensorId"),
    ] {
        for a in d.all(entity) {
            let (Some(id), Some(name)) = (get(a, field), get(a, "symbol")) else {
                continue;
            };
            let size = |f: &str| Dim::N(int(a, f).unwrap_or(0));
            let (kind, shape) = match field {
                "vectorId" => (Kind::Vector, vec![size("dimension")]),
                "matrixId" => (Kind::Matrix, vec![size("rows"), size("cols")]),
                _ if get(a, "purposeEnumId") == Some("TpTupleSet") => (tuples(&d, id, &syms), Vec::new()),
                _ => (Kind::Tensor, d.shape(id)),
            };
            let mut sym = Sym::new(kind, id.to_string());
            sym.shape = shape;
            sym.elem = match get(a, "dataTypeEnumId") {
                Some("DtInt64") => Elem::Int,
                Some("DtBool") => Elem::Bool,
                Some("DtComplex128" | "DtComplex64") => Elem::Complex,
                _ => Elem::Real,
            };
            syms.push((name.to_string(), sym));
        }
    }
    // the box `[a, b] × …` of a mesh: the vectors of its corners
    for a in d.all("moqui.math.Vector") {
        let corner = |a: &Fields, end: &str| get(a, "name").and_then(|n| n.strip_suffix(end)).map(str::to_string);
        if let (Some(name), Some(low)) = (corner(a, " min"), get(a, "vectorId"))
            && let Some(high) = d
                .all("moqui.math.Vector")
                .find(|b| corner(b, " max").as_ref() == Some(&name))
            && let Some(high) = get(high, "vectorId")
        {
            let kind = Kind::Box {
                low: d.components(low),
                high: d.components(high),
            };
            syms.push((name, Sym::new(kind, low.to_string())));
        }
    }
    for (entity, id, name, kind) in [
        ("moqui.math.MeshGroup", "meshGroupId", "groupName", Kind::Patch),
        ("moqui.math.Mesh", "meshId", "name", Kind::Mesh),
        (
            "moqui.math.Transformation",
            "transformationId",
            "symbol",
            Kind::Function,
        ),
    ] {
        for a in d.all(entity) {
            if let (Some(id), Some(name)) = (get(a, id), get(a, name)) {
                syms.push((name.to_string(), Sym::new(kind.clone(), id.to_string())));
            }
        }
    }
    syms.sort_by_key(|(n, _)| sets.iter().position(|s| s == n).unwrap_or(sets.len()));
    for (name, sym) in syms {
        // the object of a symbol goes before the transformation that computes it
        if !info.syms.contains_key(&name) {
            info.order.push(name.clone());
            info.syms.insert(name, sym);
        }
    }

    let name_of = |id: &str| info.order.iter().find(|n| info.syms[*n].id == id).cloned();
    for l in links {
        match (get(l, "purposeEnumId"), get(l, "vectorId"), get(l, "transformationId")) {
            (Some("MmdpDecisionVars"), Some(v), _) => info.unknowns = d.components(v),
            (None, _, Some(t)) => {
                if let Some((base, order)) = d.derivative_of(t)
                    && let Some(base) = name_of(base)
                {
                    for k in 0..order {
                        if !info.states.contains(&(base.clone(), k)) {
                            info.states.push((base.clone(), k));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let records = records
        .into_iter()
        .map(|(entity, a)| {
            let key = entity.rsplit('.').next().unwrap_or_default();
            let id = match key {
                "Enumeration" => "enumId".to_string(),
                "EnumerationType" => "enumTypeId".to_string(),
                _ => key[..1].to_ascii_lowercase() + &key[1..] + "Id",
            };
            IrRecord {
                id: get(&a, &id).map_or_else(|| "#".to_string(), str::to_string),
                attrs: a.into_iter().collect(),
                entity,
                span: Span::default(),
            }
        })
        .collect();
    (info, records)
}

/// A tuple set (Language.md 8.10): its sets, and its tuples in their order when the definition has them.
fn tuples(d: &Reader<'_>, id: &str, syms: &[(String, Sym)]) -> Kind {
    let axes = d.shape(id);
    let over: Vec<String> = axes
        .iter()
        .filter_map(|x| match x {
            Dim::S { label, .. } => Some(label.clone()),
            _ => None,
        })
        .collect();
    let members: Vec<&[String]> = over
        .iter()
        .map(|s| {
            syms.iter()
                .find(|(n, _)| n == s)
                .map_or(&[][..], |(_, s)| match &s.kind {
                    Kind::Set { members, .. } => members.as_slice(),
                    _ => &[],
                })
        })
        .collect();
    let tuples: Vec<Vec<String>> = d
        .of("moqui.math.TensorElement", "tensorId", id, "realValue")
        .into_iter()
        .filter_map(|e| {
            let at = d.of(
                "moqui.math.TensorElementIndex",
                "tensorElementId",
                get(e, "tensorElementId")?,
                "axisIndex",
            );
            at.iter()
                .zip(&members)
                .map(|(x, m)| m.get(int(x, "dimensionValue")? as usize).cloned())
                .collect()
        })
        .collect();
    Kind::Tuples {
        over,
        free: tuples.is_empty(),
        tuples,
    }
}
