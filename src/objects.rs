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

/// What the projections of a run read (Language.md 11.17): the model the engine runs, with each numeric projection
/// in the place of its value, the texts by symbol, and for the run's `parameters` one entry per projection.
pub(crate) struct Projected {
    pub ir: math_ir::MathIr,
    pub texts: Vec<(String, String)>,
    pub objects: Vec<serde_json::Value>,
}

const TRANSFORMATION: &str = "moqui.math.Transformation";
const OPERAND: &str = "moqui.math.TransformationOperand";
const PARAMETER: &str = "moqui.math.Parameter";
const DATA: &str = "moqui.math.MathModelData";

/// Reads the projections of the model `model_id` of `ir` through `resolve#CategoryObject`, with the user of the run
/// (Language.md 11.17). A projection that cannot be read is `E037`, which never names the value. The roles, their
/// objects and the projections' own records are taken out of the model the engine runs.
pub(crate) fn read_projections(
    ir: &math_ir::MathIr,
    model_id: &str,
    vocab: &dyn math_lang::vocab::Vocabulary,
    given: &[String],
) -> Result<Projected, LibError> {
    let mut ir = ir.clone();
    let get = |ir: &math_ir::MathIr, entity: &str, id: &str| ir.entities.get(entity).and_then(|m| m.get(id)).cloned();
    let projections: Vec<String> = ir
        .entities
        .get(TRANSFORMATION)
        .map(|m| {
            m.iter()
                .filter(|(_, a)| a.get("transformationTypeEnumId").map(String::as_str) == Some("TtObjectProjection"))
                .map(|(id, _)| id.clone())
                .collect()
        })
        .unwrap_or_default();
    let roles: Vec<String> = ir
        .entities
        .get(PARAMETER)
        .map(|m| {
            m.iter()
                .filter(|(_, a)| a.contains_key("parameterAlias") && !a.contains_key("mathModelId"))
                .filter(|(_, a)| {
                    let def = a.get("parameterDefId").cloned().unwrap_or_default();
                    ir.entities
                        .get("moqui.math.ParameterDef")
                        .and_then(|d| d.get(&def))
                        .and_then(|d| d.get("parameterTypeEnumId"))
                        .map(String::as_str)
                        == Some("PtCategoryObject")
                })
                .map(|(id, _)| id.clone())
                .collect()
        })
        .unwrap_or_default();
    if projections.is_empty() && roles.is_empty() {
        return Ok(Projected { ir, texts: Vec::new(), objects: Vec::new() });
    }
    // the runs do not give objects yet
    for role in &roles {
        let alias = get(&ir, PARAMETER, role).and_then(|a| a.get("parameterAlias").cloned()).unwrap_or_default();
        if given.contains(&alias) {
            return Err(refused(&alias, &alias, "?", text!("an input of the run cannot give the object of a role: the model gives it")));
        }
    }
    let mut texts = Vec::new();
    let mut objects = Vec::new();
    let mut dropped: Vec<(&'static str, String)> = Vec::new();
    for t in &projections {
        let operand = |i: usize| get(&ir, OPERAND, &format!("{t}|{i}")).and_then(|o| o.get("operandParameterId").cloned());
        let (Some(role_id), Some(named_id)) = (operand(0), operand(1)) else {
            return Err(refused(t, "?", "?", text!("the projection has not the role and the projection as its operands")));
        };
        let role = get(&ir, PARAMETER, &role_id).unwrap_or_default();
        let alias = role.get("parameterAlias").cloned().unwrap_or_else(|| role_id.clone());
        let role_def = role.get("parameterDefId").cloned().unwrap_or_default();
        let projection_def = get(&ir, PARAMETER, &named_id).and_then(|p| p.get("parameterDefId").cloned()).unwrap_or_default();
        let symbol = get(&ir, TRANSFORMATION, t).and_then(|a| a.get("symbol").cloned());
        let place = symbol.clone().unwrap_or_else(|| t.clone());
        let Some(def) = vocab.parameter_def(&projection_def).filter(|d| d.class_enum_id.as_deref() == Some("PcObjectProjection")) else {
            return Err(refused(&place, &alias, "?", text!("${def} is not a projection (class PcObjectProjection)", def = &projection_def)));
        };
        let object = ir
            .entities
            .get(PARAMETER)
            .and_then(|m| {
                m.values().find(|a| {
                    a.get("mathModelId").map(String::as_str) == Some(model_id)
                        && a.get("parameterDefId") == Some(&role_def)
                })
            })
            .and_then(|a| a.get("categoryObjectId").cloned());
        let Some(object) = object else {
            return Err(refused(&place, &alias, "?", text!("model ${model} gives no object to the role", model = model_id)));
        };
        let read = resolve(&object, &def.code).map_err(|problem| {
            refused(&place, &alias, &object, text!("it cannot be read through ${projection}: ${problem}", projection = &projection_def, problem = problem))
        })?;
        let value = match read.get("value") {
            Some(Value::Map(m)) if m.len() == 1 => m.values().next().cloned().unwrap_or(Value::Null),
            _ => {
                return Err(refused(&place, &alias, &object, text!("the projection ${projection} gives other than one field", projection = &def.code)));
            }
        };
        let text = projection_text(&def.param_type_enum_id, vocab);
        let shown = match &value {
            Value::Null => String::new(),
            v => moqui_lib::object::to_plain_string(v),
        };
        let mut entry = serde_json::json!({
            "role": alias,
            "categoryObjectId": object,
            "projection": projection_def,
            "sha256": crate::services::sha256_hex(shown.as_bytes()),
        });
        if let Some(Value::Map(co)) = read.get("categoryObject") {
            for (field, key) in [("categoryId", "categoryId"), ("objectEntityName", "entity")] {
                if let Some(v) = co.get(field).and_then(Value::as_str) {
                    entry[key] = serde_json::Value::String(v.to_string());
                }
            }
        }
        objects.push(entry);
        if text {
            let Some(symbol) = symbol else {
                return Err(refused(&place, &alias, &object, text!("a text projection is the whole right side of a symbol")));
            };
            if value.is_null() {
                return Err(refused(&place, &alias, &object, text!("the record has no ${projection}", projection = &def.code)));
            }
            texts.push((symbol.clone(), shown));
            // the symbol and its records go to the results without the engine
            dropped.push((TRANSFORMATION, t.clone()));
            for i in 0..2 {
                dropped.push((OPERAND, format!("{t}|{i}")));
            }
            if let Some(result) = get(&ir, TRANSFORMATION, t).and_then(|a| a.get("resultParameterId").cloned()) {
                dropped.push((PARAMETER, result));
            }
        } else {
            let number = match &value {
                Value::I32(_) | Value::I64(_) | Value::F64(_) | Value::Decimal(_) => crate::services::to_f64(&value, &def.code),
                _ => None,
            }
            .transpose()
            .map_err(|e| refused(&place, &alias, &object, e))?
            .filter(|v| v.is_finite());
            let Some(number) = number else {
                return Err(refused(&place, &alias, &object, text!("the projection ${projection} does not give a finite number", projection = &def.code)));
            };
            // a constant in the place of the projection, as `k ≔ 3` (TtFunctionValue of a Parameter)
            let value_id = format!("{t}_Value");
            ir.entities.entry(PARAMETER.to_string()).or_default().insert(
                value_id.clone(),
                [
                    ("parameterId", value_id.clone()),
                    ("parameterDefId", "PdGenericDecimal".to_string()),
                    ("numericValue", number.to_string()),
                ]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
            );
            if let Some(a) = ir.entities.get_mut(TRANSFORMATION).and_then(|m| m.get_mut(t)) {
                a.insert("transformationTypeEnumId".into(), "TtFunctionValue".into());
            }
            if let Some(o) = ir.entities.get_mut(OPERAND).and_then(|m| m.get_mut(&format!("{t}|0"))) {
                o.insert("operandParameterId".into(), value_id);
            }
            dropped.push((OPERAND, format!("{t}|1")));
        }
        dropped.push((PARAMETER, named_id));
    }
    // the roles and their objects are no symbols of the engine
    for role in &roles {
        dropped.push((PARAMETER, role.clone()));
        let def = get(&ir, PARAMETER, role).and_then(|a| a.get("parameterDefId").cloned()).unwrap_or_default();
        let objects_of: Vec<String> = ir
            .entities
            .get(PARAMETER)
            .map(|m| m.iter().filter(|(_, a)| a.contains_key("mathModelId") && a.get("parameterDefId") == Some(&def)).map(|(id, _)| id.clone()).collect())
            .unwrap_or_default();
        dropped.extend(objects_of.into_iter().map(|id| (PARAMETER, id)));
    }
    let gone: std::collections::HashSet<(String, String)> =
        dropped.iter().map(|(e, id)| (e.to_string(), id.clone())).collect();
    for (entity, id) in &dropped {
        if let Some(m) = ir.entities.get_mut(*entity) {
            m.remove(id);
        }
    }
    // and no MathModelData links what was taken out
    if let Some(data) = ir.entities.get_mut(DATA) {
        data.retain(|_, a| {
            !a.get("parameterId").is_some_and(|p| gone.contains(&(PARAMETER.to_string(), p.clone())))
                && !a.get("transformationId").is_some_and(|p| gone.contains(&(TRANSFORMATION.to_string(), p.clone())))
        });
    }
    Ok(Projected { ir, texts, objects })
}

/// Whether a projection's `ParameterType` is a text: `PtText` or under it.
fn projection_text(ty: &str, vocab: &dyn math_lang::vocab::Vocabulary) -> bool {
    let mut at = Some(ty.to_string());
    for _ in 0..8 {
        let Some(t) = at else { break };
        if t == "PtText" {
            return true;
        }
        match vocab.enum_info(&t) {
            Some(info) => at = info.parent_enum_id.clone(),
            None => return t.starts_with("PtText"),
        }
    }
    false
}

/// `E037` for the projection at `place` of the role `role`, played by `object`.
fn refused(place: &str, role: &str, object: &str, problem: Text) -> LibError {
    let text = text!(
        "${place} (role ${role}, CategoryObject ${object}): ${problem}",
        place = place,
        role = role,
        object = object,
        problem = @problem
    );
    crate::l10n::fail(crate::services::coded(&math_engines::MathError::coded_free("E037", text)))
}

/// `resolve#CategoryObject` with the user of the run; its refusal as a text, out of the message facade.
fn resolve(object: &str, projection: &str) -> Result<ValueMap, Text> {
    let parameters = std::collections::BTreeMap::from([
        ("categoryObjectId".to_string(), Value::string(object)),
        ("projection".to_string(), Value::string(projection)),
    ]);
    let clean = ExecutionContext::with_current(|ec| ec.message().errors().is_empty()).unwrap_or(false);
    let out = moqui_core::service::call::sync_checked(
        "moqui.math.CategoryServices.resolve#CategoryObject",
        &parameters,
        &moqui_core::service::call::CallOptions::default(),
    );
    match out {
        Ok(out) => Ok(out.into_iter().collect()),
        Err(e) => {
            // the refusal is told once, by E037
            if clean {
                ExecutionContext::with_current(|ec| ec.message().clear_errors());
            }
            Err(Text::from(e.to_string()))
        }
    }
}
