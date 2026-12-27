//! The frozen order of the members of a set that a run's result is over (Language.md 11.1): an `EnumGroup` whose id is
//! a digest of the set's type and of its members in order, so that runs with the same order share it and a result keeps
//! the meaning of its rows and columns whatever its model becomes.

use crate::l10n::fail;
use crate::services::{coded, sha256_hex};
use math_engines::MathError;
use math_text::text;
use moqui_core::entity::{Condition, EntityFacade};
use moqui_lib::error::Error as LibError;
use moqui_lib::object::Value;

/// The prefix of the id of a frozen order; `MathModelData.eecas.xml`'s rule on `EnumGroupMember` keys on it.
pub(crate) const PREFIX: &str = "MathSet_";

/// The id of the frozen order of `members` of the set whose type is `set_type`: the first 20 hex digits of the SHA-256
/// of the JSON array of the type and of the member codes in order (`["NamedAxes_J","pressure","temperature","flow"]`).
pub(crate) fn order_id(set_type: &str, members: &[String]) -> String {
    let text = serde_json::json!(std::iter::once(set_type).chain(members.iter().map(String::as_str)).collect::<Vec<_>>());
    format!("{PREFIX}{}", &sha256_hex(text.to_string().as_bytes())[..20])
}

/// The frozen order of `members` of the set `label` (its type `set_type`): found when a run wrote it already, after
/// checking that it still has these members in this order, else written with them. The order has members of its own,
/// under an `EnumerationType` of its own id: none of its records points at the definition, whose set can change or go
/// with a `replace` (Language.md 11.3), and nothing is added to the definition, whose hash stays the same. The set's
/// type is kept as text, in the group's `enumCode`.
///
/// # Errors
///
/// `E039` when the order found has other members, and the errors of the database.
pub(crate) fn order(facade: &EntityFacade, set_type: &str, label: &str, members: &[String]) -> Result<String, LibError> {
    let id = order_id(set_type, members);
    let find = |entity: &str, field: &str, value: &str| -> Result<_, LibError> {
        Ok(facade.find(entity)?.condition(Condition::equals(field, Value::string(value))).use_cache(false).list()?)
    };
    let text_of = |row: &moqui_core::entity::EntityValue, field: &str| {
        row.get(field).and_then(Value::as_str).map(str::to_string).unwrap_or_default()
    };
    if !find("moqui.basic.Enumeration", "enumId", &id)?.is_empty() {
        let mut found: Vec<(i64, String)> = Vec::new();
        for m in find("moqui.basic.EnumGroupMember", "enumGroupEnumId", &id)?.iter() {
            let n = match m.get("sequenceNum") {
                Some(Value::I32(i)) => i64::from(*i),
                Some(Value::I64(i)) => *i,
                Some(v) => crate::services::stored_f64(v).filter(|v| v.fract() == 0.0).map_or(0, |v| v as i64),
                None => 0,
            };
            let code = find("moqui.basic.Enumeration", "enumId", &text_of(m, "enumId"))?
                .iter()
                .next()
                .map(|e| text_of(e, "enumCode"))
                .unwrap_or_default();
            found.push((n, code));
        }
        found.sort();
        let same = found.len() == members.len()
            && found.iter().zip(members).enumerate().all(|(k, ((n, code), m))| *n == k as i64 + 1 && code == m);
        if !same {
            return Err(fail(coded(&MathError::coded_free(
                "E039",
                text!(
                    "${id}: it is the order of ${set} that results were stored with, and it has other members now",
                    id = &id,
                    set = label
                ),
            ))));
        }
        return Ok(id);
    }
    let mut listed = members.join(", ");
    if listed.chars().count() > 200 {
        listed = listed.chars().take(200).collect::<String>() + "…";
    }
    // stored, so in English (Language.md 6.1)
    let mut kind = facade.make_value("moqui.basic.EnumerationType")?;
    kind.set("enumTypeId", Value::string(&id));
    kind.set("description", Value::string(format!("Members of the order of {label} kept by run results")));
    kind.create(facade)?;
    let mut group = facade.make_value("moqui.basic.Enumeration")?;
    group.set("enumId", Value::string(&id));
    group.set("enumTypeId", Value::string("EnumGroup"));
    group.set("relatedEnumTypeId", Value::string(&id));
    group.set("enumCode", Value::string(set_type));
    group.set("description", Value::string(format!("Order of {label} kept by run results: {listed}")));
    group.create(facade)?;
    for (k, m) in members.iter().enumerate() {
        let member = format!("{id}_{}", k + 1);
        let mut row = facade.make_value("moqui.basic.Enumeration")?;
        row.set("enumId", Value::string(&member));
        row.set("enumTypeId", Value::string(&id));
        row.set("enumCode", Value::string(m));
        row.set("description", Value::string(m));
        row.set("sequenceNum", Value::I64(k as i64 + 1));
        row.create(facade)?;
        let mut row = facade.make_value("moqui.basic.EnumGroupMember")?;
        row.set("enumGroupEnumId", Value::string(&id));
        row.set("enumId", Value::string(&member));
        row.set("sequenceNum", Value::I64(k as i64 + 1));
        row.create(facade)?;
    }
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_id_follows_the_type_and_the_order() {
        let m = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let a = order_id("NamedAxes_J", &m(&["pressure", "temperature", "flow"]));
        assert!(a.starts_with(PREFIX) && a.len() == PREFIX.len() + 20);
        assert_eq!(a, order_id("NamedAxes_J", &m(&["pressure", "temperature", "flow"])));
        assert_ne!(a, order_id("NamedAxes_J", &m(&["flow", "pressure", "temperature"])));
        assert_ne!(a, order_id("NamedAxes_K", &m(&["pressure", "temperature", "flow"])));
        // a code with a line in it cannot pass for two members
        assert_ne!(order_id("T", &m(&["a\nb"])), order_id("T", &m(&["a", "b"])));
    }
}
