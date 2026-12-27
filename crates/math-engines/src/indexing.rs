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

/// The entity and the rank of an array record.
fn array<'a>(ir: &'a MathIr, id: &str) -> Option<(&'static str, &'a Attrs, usize)> {
    ARRAYS.iter().find_map(|e| {
        let a = record(ir, e, id)?;
        let rank = match *e {
            "moqui.math.Vector" => 1,
            "moqui.math.Matrix" => 2,
            _ => a.get("rank").and_then(|r| r.parse().ok()).unwrap_or(0),
        };
        Some((*e, a, rank))
    })
}

/// The axes of the array `id`, by its indexing system; `None` when it names no system, or a frame of a space (whose
/// axes are its base vectors, not sets). An error when the system breaks a rule of 8.3.
pub fn axes(ir: &MathIr, id: &str) -> Result<Option<Vec<Domain>>, MathError> {
    let Some((_, a, rank)) = array(ir, id) else {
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
    system_axes(ir, system, Some((id, rank))).map(Some)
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
            Domain::Records {
                entity: entity.clone(),
                pk: [Some(first.clone()), field(a, "refPkSecondaryValue").cloned(), field(a, "refPkRestCombinedValue").cloned()],
                role: field(a, "purposeEnumId").cloned(),
            }
        }
    })
}

/// The members of a set axis in their order (`enumCode` of each member of the group), `None` while not known.
pub fn members(ir: &MathIr, domain: &Domain) -> Option<Vec<String>> {
    let Domain::Set { group: Some(g), .. } = domain else {
        return None;
    };
    let mut m: Vec<(i64, String)> = ir
        .entities
        .get("moqui.basic.EnumGroupMember")?
        .values()
        .filter(|a| a.get("enumGroupEnumId") == Some(g))
        .map(|a| {
            let e = a.get("enumId").cloned().unwrap_or_default();
            let code = record(ir, "moqui.basic.Enumeration", &e).and_then(|x| field(x, "enumCode")).cloned().unwrap_or(e);
            (a.get("sequenceNum").and_then(|s| s.parse().ok()).unwrap_or(0), code)
        })
        .collect();
    m.sort();
    Some(m.into_iter().map(|(_, c)| c).collect())
}

#[cfg(test)]
mod tests;
