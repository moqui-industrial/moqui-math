//! Indexing systems (Language.md 8.3, CoordinateSystemAxisPlan.md): which set, tuple set, scalar or records stand on
//! each axis of an array, read from the array's `coordinateSystemId`, a `CoordinateSystem` of type `CstIndexed`, and
//! its `CoordinateSystemAxis` records. Never from a label, a symbol, a shape or the text of an id.

use crate::MathError;
use crate::model::Attrs;
use math_ir::MathIr;
use math_text::text;

/// What stands on one axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Domain {
    /// Positions 0 … n − 1.
    Positional,
    /// An ordered set: its type, and the group of members in their order once they are known.
    Set { type_id: Option<String>, group: Option<String> },
    /// A tuple set, its `Tensor`.
    Tuples(String),
    /// A size given by a scalar, its `Parameter`.
    Parameter(String),
    /// Records of an entity, the primary key split as `CategoryObject` splits it, and the role.
    Records { entity: String, pk: [Option<String>; 3], role: Option<String> },
}

const ARRAYS: [&str; 3] = ["moqui.math.Vector", "moqui.math.Matrix", "moqui.math.Tensor"];

fn record<'a>(ir: &'a MathIr, entity: &str, id: &str) -> Option<&'a Attrs> {
    ir.entities.get(entity).and_then(|m| m.get(id))
}

fn field<'a>(a: &'a Attrs, name: &str) -> Option<&'a String> {
    a.get(name).filter(|v| !v.is_empty())
}

fn bad(system: &str, problem: math_text::Text) -> MathError {
    MathError::coded(
        "E045",
        text!("CoordinateSystem ${system}: ${problem}", system = system, problem = problem),
        system,
    )
}

fn missing(entity: &str, id: &str, by: &str) -> MathError {
    MathError::coded(
        "E011",
        text!("CoordinateSystem ${by}: the ${entity} ${id} does not exist", by = by, entity = entity, id = id),
        by,
    )
}

/// The most axes an array may have: a rank past it is no rank, refused before anything is sized by it.
const MAX_RANK: usize = 64;

fn bad_rank(entity: &str, id: &str, problem: math_text::Text) -> MathError {
    MathError::coded("E045", text!("${entity} ${id}: ${problem}", entity = entity, id = id, problem = problem), id)
}

/// The rank of an array record: 1 for a vector, 2 for a matrix, a tensor's `rank` read and checked against its shape
/// and its `TensorAxis` rows, never a default.
fn rank(ir: &MathIr, entity: &str, id: &str, a: &Attrs) -> Result<usize, MathError> {
    match entity {
        "moqui.math.Vector" => return Ok(1),
        "moqui.math.Matrix" => return Ok(2),
        _ => {}
    }
    let written = a.get("rank").map(String::as_str).unwrap_or_default();
    let r = written
        .parse::<usize>()
        .ok()
        .filter(|r| *r <= MAX_RANK)
        .ok_or_else(|| bad_rank(entity, id, text!("it has no rank: `${rank}`", rank = written)))?;
    if let Some(shape) = field(a, "shape") {
        let inner = shape.trim().trim_start_matches('[').trim_end_matches(']').trim();
        let sizes = if inner.is_empty() { 0 } else { inner.split(',').count() };
        if sizes != r {
            return Err(bad_rank(entity, id, text!("its rank is ${rank} but its shape has ${sizes} sizes", rank = r, sizes = sizes)));
        }
    }
    let structural = ir
        .entities
        .get("moqui.math.TensorAxis")
        .into_iter()
        .flat_map(|m| m.values())
        .filter(|x| x.get("tensorId").map(String::as_str) == Some(id))
        .count();
    if structural != 0 && structural != r {
        return Err(bad_rank(entity, id, text!("its rank is ${rank} but it has ${count} TensorAxis", rank = r, count = structural)));
    }
    Ok(r)
}

/// The axes of the array `id` of `entity` (`moqui.math.Vector`, `Matrix` or `Tensor`: the three may share an id), by
/// its indexing system; `None` when it names no system, or a frame of a space (whose axes are its base vectors, not
/// sets). An error when the array or its system breaks a rule of 8.3.
pub fn axes(ir: &MathIr, entity: &str, id: &str) -> Result<Option<Vec<Domain>>, MathError> {
    if !ARRAYS.contains(&entity) {
        return Ok(None);
    }
    let Some(a) = record(ir, entity, id) else {
        return Ok(None);
    };
    let Some(system) = field(a, "coordinateSystemId") else {
        return Ok(None);
    };
    let cs = record(ir, "moqui.math.CoordinateSystem", system).ok_or_else(|| missing("CoordinateSystem", system, id))?;
    if field(cs, "coordinateSystemTypeEnumId").map(String::as_str) != Some("CstIndexed") {
        check_frame(system, cs)?;
        return Ok(None);
    }
    let r = rank(ir, entity, id, a)?;
    system_axes(ir, system, Some((id, r))).map(Some)
}

/// A system that is not an indexing system is a frame of a space, and names it.
pub fn check_frame(system: &str, cs: &Attrs) -> Result<(), MathError> {
    if field(cs, "coordinateSystemTypeEnumId").map(String::as_str) != Some("CstIndexed") && field(cs, "vectorSpaceEnumId").is_none() {
        return Err(bad(system, text!("it is not an indexing system and names no vectorSpaceEnumId")));
    }
    Ok(())
}

/// The axes of the indexing system `system`, checked; `array` is the array that names it, with its rank.
pub fn system_axes(ir: &MathIr, system: &str, array: Option<(&str, usize)>) -> Result<Vec<Domain>, MathError> {
    let cs = record(ir, "moqui.math.CoordinateSystem", system).ok_or_else(|| missing("CoordinateSystem", system, system))?;
    if field(cs, "coordinateSystemTypeEnumId").map(String::as_str) != Some("CstIndexed") {
        return Err(bad(system, text!("it is not an indexing system (CstIndexed)")));
    }
    if field(cs, "vectorSpaceEnumId").is_some() {
        return Err(bad(system, text!("an indexing system is no frame of a space and names no vectorSpaceEnumId")));
    }
    let mut rows: Vec<(i64, &Attrs)> = ir
        .entities
        .get("moqui.math.CoordinateSystemAxis")
        .into_iter()
        .flat_map(|m| m.values())
        .filter(|a| a.get("coordinateSystemId").map(String::as_str) == Some(system))
        .map(|a| (a.get("axisIndex").and_then(|v| v.parse().ok()).unwrap_or(-1), a))
        .collect();
    rows.sort_by_key(|(k, _)| *k);
    let rank = array.map_or(rows.len(), |(_, r)| r);
    let of = |array: Option<(&str, usize)>| array.map(|(a, _)| a.to_string()).unwrap_or_default();
    let mut out = Vec::with_capacity(rank);
    for (k, (index, a)) in rows.iter().enumerate() {
        if *index < 0 || *index as usize >= rank {
            return Err(bad(
                system,
                text!("axis ${axis} is past the rank ${rank} of the array ${array}", axis = index, rank = rank, array = of(array)),
            ));
        }
        if *index as usize != k {
            return Err(bad(system, text!("axis ${axis} is missing", axis = k)));
        }
        out.push(domain(ir, system, *index, a)?);
    }
    if out.len() < rank {
        return Err(bad(
            system,
            text!("axis ${axis} is missing; the array ${array} has rank ${rank}", axis = out.len(), array = of(array), rank = rank),
        ));
    }
    if let Some((id, _)) = array
        && out.iter().any(|d| matches!(d, Domain::Tuples(t) if t == id))
    {
        return Err(bad(system, text!("the tuple set of an axis is the array ${array} itself", array = id)));
    }
    Ok(out)
}

/// The collections of records an axis may stand on: the entity and the role that says which of its records, read by
/// code of the server and never by a query of the records (CoordinateSystemAxisPlan.md §4).
const COLLECTIONS: [(&str, &str); 2] = [("moqui.math.Graph", "CsapGraphVertices"), ("moqui.math.Graph", "CsapGraphEdges")];

/// The fields each kind takes.
const KINDS: [(&str, &[&str]); 5] = [
    ("CsatPositional", &[]),
    ("CsatSet", &["indexEnumTypeId", "indexEnumGroupId"]),
    ("CsatTuples", &["tupleTensorId"]),
    ("CsatParameter", &["parameterId"]),
    ("CsatRecords", &["refEntityName", "refPkPrimaryValue", "refPkSecondaryValue", "refPkRestCombinedValue", "purposeEnumId"]),
];

fn domain(ir: &MathIr, system: &str, index: i64, a: &Attrs) -> Result<Domain, MathError> {
    let kind = field(a, "axisTypeEnumId").map(String::as_str).unwrap_or_default();
    let Some((_, own)) = KINDS.iter().find(|(k, _)| *k == kind) else {
        return Err(bad(system, text!("axis ${axis} is of no kind of axis: ${kind}", axis = index, kind = kind)));
    };
    if let Some(other) = KINDS
        .iter()
        .flat_map(|(_, f)| f.iter())
        .find(|f| !own.contains(f) && field(a, f).is_some())
    {
        return Err(bad(
            system,
            text!("axis ${axis} is ${kind} and has ${field}, a field of another kind", axis = index, kind = kind, field = *other),
        ));
    }
    Ok(match kind {
        "CsatPositional" => Domain::Positional,
        "CsatSet" => {
            let type_id = field(a, "indexEnumTypeId").cloned();
            let group = field(a, "indexEnumGroupId").cloned();
            if type_id.is_none() && group.is_none() {
                return Err(bad(system, text!("axis ${axis} is a set and names neither its type nor its group", axis = index)));
            }
            if let Some(t) = &type_id
                && record(ir, "moqui.basic.EnumerationType", t).is_none()
            {
                return Err(missing("EnumerationType", t, system));
            }
            if let Some(g) = &group {
                let ga = record(ir, "moqui.basic.Enumeration", g).ok_or_else(|| missing("Enumeration", g, system))?;
                let related = field(ga, "relatedEnumTypeId");
                if field(ga, "enumTypeId").map(String::as_str) != Some("EnumGroup") || related.is_none() {
                    return Err(bad(system, text!("the group ${group} of axis ${axis} is not a group of members (EnumGroup)", group = g, axis = index)));
                }
                if let (Some(t), Some(r)) = (&type_id, related)
                    && t != r
                {
                    return Err(bad(
                        system,
                        text!("the group ${group} of axis ${axis} is of the set ${other}, not of ${set}", group = g, axis = index, other = r, set = t),
                    ));
                }
            }
            Domain::Set { type_id, group }
        }
        "CsatTuples" => {
            let t = field(a, "tupleTensorId").ok_or_else(|| bad(system, text!("axis ${axis} is a tuple set and names no tupleTensorId", axis = index)))?;
            record(ir, "moqui.math.Tensor", t).ok_or_else(|| missing("Tensor", t, system))?;
            Domain::Tuples(t.clone())
        }
        "CsatParameter" => {
            let p = field(a, "parameterId").ok_or_else(|| bad(system, text!("axis ${axis} is a size by a scalar and names no parameterId", axis = index)))?;
            record(ir, "moqui.math.Parameter", p).ok_or_else(|| missing("Parameter", p, system))?;
            Domain::Parameter(p.clone())
        }
        _ => {
            let (Some(entity), Some(first)) = (field(a, "refEntityName"), field(a, "refPkPrimaryValue")) else {
                return Err(bad(system, text!("axis ${axis} is of records and names no entity or key", axis = index)));
            };
            let role = field(a, "purposeEnumId");
            if !COLLECTIONS.iter().any(|(e, r)| e == entity && Some(*r) == role.map(String::as_str)) {
                return Err(bad(
                    system,
                    text!(
                        "axis ${axis}: the records of ${entity} as ${role} are no collection the server reads",
                        axis = index,
                        entity = entity.as_str(),
                        role = role.map(String::as_str).unwrap_or("-")
                    ),
                ));
            }
            Domain::Records {
                entity: entity.clone(),
                pk: [Some(first.clone()), field(a, "refPkSecondaryValue").cloned(), field(a, "refPkRestCombinedValue").cloned()],
                role: field(a, "purposeEnumId").cloned(),
            }
        }
    })
}

/// The members of a set axis in their order (`enumCode` of each member of the group), `None` while not known; for an
/// axis over records, `E045` while no order of them is stored (CS07). The
/// order is the members' `sequenceNum`: a member without one or with one that is not a whole number, two at one
/// place, or one name under two ids is `E006` (8.6), never a place made up by a default or by the names.
pub fn members(ir: &MathIr, domain: &Domain) -> Result<Option<Vec<String>>, MathError> {
    if let Domain::Records { entity, pk, role } = domain {
        let key = pk.iter().flatten().cloned().collect::<Vec<_>>().join(", ");
        return Err(MathError::coded(
            "E045",
            text!(
                "the order of the ${role} of ${entity} ${key} is not stored: an axis over them cannot be run",
                role = role.as_deref().unwrap_or("-"),
                entity = entity.as_str(),
                key = key.as_str()
            ),
            pk[0].as_deref().unwrap_or_default(),
        ));
    }
    let Domain::Set { group: Some(g), .. } = domain else {
        return Ok(None);
    };
    let order = |problem: math_text::Text| MathError::coded("E006", text!("${set}: ${problem}", set = g.as_str(), problem = problem), g);
    let mut m: Vec<(i64, String, String)> = Vec::new();
    for a in ir.entities.get("moqui.basic.EnumGroupMember").into_iter().flat_map(|x| x.values()) {
        if a.get("enumGroupEnumId") != Some(g) {
            continue;
        }
        let e = a.get("enumId").cloned().unwrap_or_default();
        let code = record(ir, "moqui.basic.Enumeration", &e).and_then(|x| field(x, "enumCode")).cloned().unwrap_or_else(|| e.clone());
        let place = a
            .get("sequenceNum")
            .and_then(|s| s.parse::<i64>().ok())
            .ok_or_else(|| order(text!("${member} has no place in the stored order", member = code.as_str())))?;
        m.push((place, code, e));
    }
    m.sort();
    for w in m.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(order(text!("${a} and ${b} are both at place ${n}", a = w[0].1.as_str(), b = w[1].1.as_str(), n = w[0].0)));
        }
    }
    let mut by_code: Vec<&(i64, String, String)> = m.iter().collect();
    by_code.sort_by(|x, y| (&x.1, &x.2).cmp(&(&y.1, &y.2)));
    for w in by_code.windows(2) {
        if w[0].1 == w[1].1 {
            return Err(order(text!("${member} repeated, as ${a} and ${b}", member = w[0].1.as_str(), a = w[0].2.as_str(), b = w[1].2.as_str())));
        }
    }
    Ok(Some(m.into_iter().map(|(_, c, _)| c).collect()))
}

#[cfg(test)]
mod tests;
