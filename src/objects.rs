//! The records a CategoryObject may refer to, and what may be read of them (docs/CategoryObjects.md). Each component
//! that owns an entity admits it in its own MoquiConf.xml, under `moqui-math`:
//!
//! ```xml
//! <moqui-math>
//!     <object-source name="mantle.party.agreement.AgreementItem" permission="MATH_MODEL_RUN">
//!         <projection name="title" fields="itemTitle"/>
//!         <projection name="body" fields="itemText"/>
//!     </object-source>
//! </moqui-math>
//! ```
//!
//! The confs of the components are merged by the name of each `object-source`, so a component never edits another's
//! file and an entity of a component that is not installed is never admitted. moqui-math names no entity of another
//! component in its code.

use math_text::{Text, text};
use moqui_core::context::ExecutionContext;
use moqui_core::native::{Parameters, ServiceInfo};
use moqui_lib::error::Error as LibError;
use moqui_lib::node::MNode;
use moqui_lib::object::{Value, ValueMap};

pub(crate) const SOURCES: &str = moqui_core::service_location!(get_category_object_sources);

/// An entity a CategoryObject may refer to, the permission its caller needs, and its projections in conf order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub entity: String,
    pub permission: Option<String>,
    pub projections: Vec<(String, Vec<String>)>,
}

/// The `object-source` children of `moqui-math` in the merged conf. A source with no name, a projection with no name
/// or no field, or a name given twice is a mistake of the conf and refuses them all.
pub fn parse_sources(conf_text: &str) -> Result<Vec<Source>, Text> {
    let root = MNode::parse_text_raw("conf", conf_text).map_err(|e| text!("the conf cannot be read: ${problem}", problem = e))?;
    let mut out: Vec<Source> = Vec::new();
    let Some(mm) = root.children_named("moqui-math").into_iter().next() else {
        return Ok(out);
    };
    for node in mm.children_named("object-source") {
        let entity = node.attribute("name").unwrap_or_default().trim().to_string();
        if entity.is_empty() {
            return Err(text!("setting moqui-math/object-source has no name: the name is the entity it admits"));
        }
        if out.iter().any(|s| s.entity == entity) {
            return Err(text!("setting moqui-math/object-source ${entity} is given twice", entity = entity.clone()));
        }
        let permission = node.attribute("permission").map(|p| p.trim().to_string()).filter(|p| !p.is_empty());
        let mut projections: Vec<(String, Vec<String>)> = Vec::new();
        for p in node.children_named("projection") {
            let name = p.attribute("name").unwrap_or_default().trim().to_string();
            let fields: Vec<String> = p
                .attribute("fields")
                .unwrap_or_default()
                .split(',')
                .map(|f| f.trim().to_string())
                .filter(|f| !f.is_empty())
                .collect();
            if name.is_empty() || fields.is_empty() {
                return Err(text!(
                    "setting moqui-math/object-source ${entity}: a projection needs a name and its fields",
                    entity = entity.clone()
                ));
            }
            if projections.iter().any(|(n, _)| *n == name) {
                return Err(text!(
                    "setting moqui-math/object-source ${entity}: the projection ${name} is given twice",
                    entity = entity.clone(),
                    name
                ));
            }
            projections.push((name, fields));
        }
        out.push(Source { entity, permission, projections });
    }
    Ok(out)
}

/// `get#CategoryObjectSources`: the admitted entities, each with its permission and its projections.
pub fn get_category_object_sources(
    ec: &ExecutionContext,
    _service: &ServiceInfo<'_>,
    _parameters: &Parameters,
) -> Result<Parameters, LibError> {
    let sources = parse_sources(&ec.factory().conf_text()).map_err(crate::l10n::fail)?;
    let list = sources
        .into_iter()
        .map(|s| {
            let mut m = ValueMap::default();
            m.insert("entity".to_string(), Value::String(s.entity));
            m.insert("permission".to_string(), s.permission.map(Value::String).unwrap_or(Value::Null));
            let mut projections = ValueMap::default();
            for (name, fields) in s.projections {
                projections.insert(name, Value::List(fields.into_iter().map(Value::String).collect()));
            }
            m.insert("projections".to_string(), Value::Map(projections));
            Value::Map(m)
        })
        .collect();
    let mut out = Parameters::new();
    out.insert("sources".to_string(), Value::List(list));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conf(body: &str) -> String {
        format!("<moqui-conf><moqui-math>{body}</moqui-math></moqui-conf>")
    }

    #[test]
    fn sources_are_read_with_their_permission_and_projections_in_order() {
        let s = parse_sources(&conf(
            r#"<method-engine method="A" engine="B"/>
            <object-source name="moqui.basic.Enumeration"><projection name="description" fields="description"/></object-source>
            <object-source name="x.Item" permission="P"><projection name="body" fields="text"/><projection name="pair" fields="a, b"/></object-source>"#,
        ))
        .unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].entity, "moqui.basic.Enumeration");
        assert_eq!(s[0].permission, None);
        assert_eq!(s[1].permission.as_deref(), Some("P"));
        assert_eq!(s[1].projections, vec![("body".into(), vec!["text".into()]), ("pair".into(), vec!["a".into(), "b".into()])]);
        assert!(parse_sources("<moqui-conf/>").unwrap().is_empty());
    }

    #[test]
    fn a_source_without_a_name_or_given_twice_and_an_empty_projection_are_refused() {
        for (body, says) in [
            (r#"<object-source/>"#, "has no name"),
            (r#"<object-source name="a.B"/><object-source name="a.B"/>"#, "given twice"),
            (r#"<object-source name="a.B"><projection name="p"/></object-source>"#, "needs a name and its fields"),
            (r#"<object-source name="a.B"><projection fields="f"/></object-source>"#, "needs a name and its fields"),
            (
                r#"<object-source name="a.B"><projection name="p" fields="f"/><projection name="p" fields="g"/></object-source>"#,
                "the projection p is given twice",
            ),
        ] {
            let err = parse_sources(&conf(body)).unwrap_err().to_string();
            assert!(err.contains(says), "{body}: {err}");
        }
    }
}
