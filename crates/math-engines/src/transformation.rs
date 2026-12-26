//! A `Transformation` run alone (Language.md 11.6): its records in memory with a model that links it only, so that
//! the engines read it as they read any model. Nothing of that model is in the database.

use crate::model::ModelView;
use crate::{Inputs, MathError, text};
use math_ir::MathIr;
use std::collections::{BTreeMap, BTreeSet};

const TRANSFORMATION: &str = "moqui.math.Transformation";
const OPERAND: &str = "moqui.math.TransformationOperand";
const PARAMETER: &str = "moqui.math.Parameter";

/// The fields that name the record a transformation computes.
const RESULT_FIELDS: [(&str, &str); 4] = [
    ("resultParameterId", "moqui.math.Parameter"),
    ("resultVectorId", "moqui.math.Vector"),
    ("resultMatrixId", "moqui.math.Matrix"),
    ("resultTensorId", "moqui.math.Tensor"),
];

/// The factors of a matrix decomposition.
const FACTOR_FIELDS: [&str; 3] = ["leftMatrixId", "diagMatrixId", "rightMatrixId"];

/// The records that hold an array's data file, with the fields that name the array.
const FILED: [(&str, &str, &str, &str); 3] = [
    (
        "moqui.math.VectorContent",
        "vectorId",
        "moqui.math.Vector",
        "MmdtVector",
    ),
    (
        "moqui.math.MatrixContent",
        "matrixId",
        "moqui.math.Matrix",
        "MmdtMatrix",
    ),
    (
        "moqui.math.TensorContent",
        "tensorId",
        "moqui.math.Tensor",
        "MmdtTensor",
    ),
];

/// What the transformation computes.
#[derive(Debug, Clone, PartialEq)]
pub struct Computed {
    /// Its name in the results.
    pub symbol: String,
    /// The entity and the id of the record it is the value of; `None` for a transformation that names none.
    pub record: Option<(String, String)>,
}

/// The records of a transformation with the model that runs it, in memory.
#[derive(Debug, Clone)]
pub struct Alone {
    pub ir: MathIr,
    /// The transformation's id, which is also that of its model.
    pub id: String,
    pub computed: Vec<Computed>,
}

/// Run alone, the time derivative of a state has no integration to come from: `ẋ` is a value given as `dot(x)`
/// (Language.md 11.6). Each operand that reads `TtTimeDerivative` of a parameter reads instead a parameter of that
/// name, in this copy of the records only.
fn derivatives_as_values(ir: &mut MathIr) {
    let derivatives: Vec<(String, String)> = ir
        .entities
        .get(TRANSFORMATION)
        .into_iter()
        .flat_map(|m| m.iter())
        .filter(|(_, t)| t.get("transformationTypeEnumId").map(String::as_str) == Some("TtTimeDerivative"))
        .filter_map(|(id, _)| {
            let operand = ir.entities.get(OPERAND)?.values().find(|o| o.get("transformationId") == Some(id))?;
            Some((id.clone(), operand.get("operandParameterId")?.clone()))
        })
        .collect();
    for (derivative, state) in derivatives {
        let Some(mut parameter) = ir.entities.get(PARAMETER).and_then(|m| m.get(&state)).cloned() else {
            continue;
        };
        let alias = parameter.get("parameterAlias").cloned().unwrap_or_else(|| state.clone());
        let id = format!("{state}_dot");
        parameter.insert("parameterId".into(), id.clone());
        parameter.insert("parameterAlias".into(), format!("dot({alias})"));
        ir.insert_record(PARAMETER, &id, parameter);
        if let Some(operands) = ir.entities.get_mut(OPERAND) {
            for o in operands.values_mut() {
                if o.get("operandTransformationId") == Some(&derivative) {
                    o.remove("operandTransformationId");
                    o.insert("operandParameterId".into(), id.clone());
                }
            }
        }
    }
}

impl Alone {
    /// `ir` holds what the transformation `id` reads (`math_ir::closure::transformation_closure`).
    pub fn new(mut ir: MathIr, id: &str) -> Result<Self, MathError> {
        let mut root = ir
            .entities
            .get(TRANSFORMATION)
            .and_then(|m| m.get(id))
            .cloned()
            .ok_or_else(|| MathError::at(text!("${id} not found", id), id))?;
        // an objective, a constraint or an equation is here the expression it is written with
        root.remove("purposeEnumId");
        // an equation gives its residual, left − right: 0 where it holds (Language.md 11.6)
        if root.get("transformationTypeEnumId").map(String::as_str) == Some("TtEquality") {
            root.insert("transformationTypeEnumId".into(), "TtTensorSub".into());
        }
        derivatives_as_values(&mut ir);
        let factors: Vec<String> = ir
            .entities
            .get("moqui.math.MatrixDecomposition")
            .and_then(|m| m.get(id))
            .map(|d| FACTOR_FIELDS.iter().filter_map(|f| d.get(*f).cloned()).collect())
            .unwrap_or_default();
        let mut computed = Vec::new();
        if factors.is_empty() {
            let record = RESULT_FIELDS.iter().find_map(|(f, entity)| {
                root.get(*f)
                    .filter(|r| !r.is_empty())
                    .map(|r| (entity.to_string(), r.clone()))
            });
            let of_record = record.as_ref().and_then(|(entity, r)| {
                let a = ir.entities.get(entity)?.get(r)?;
                a.get("symbol").or_else(|| a.get("parameterAlias")).cloned()
            });
            let symbol = root
                .get("symbol")
                .cloned()
                .or(of_record)
                .unwrap_or_else(|| id.to_string());
            root.insert("symbol".into(), symbol.clone());
            computed.push(Computed { symbol, record });
        } else {
            for factor in factors {
                let entity = "moqui.math.Matrix";
                computed.push(Computed {
                    symbol: named(&mut ir, entity, &factor),
                    record: Some((entity.into(), factor)),
                });
            }
        }
        ir.insert_record(TRANSFORMATION, id, root);

        let attrs = |fields: &[(&str, &str)]| -> BTreeMap<String, String> {
            fields.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
        };
        ir.insert_record(
            "moqui.math.MathModel",
            id,
            attrs(&[("mathModelId", id), ("mathModelDefId", id)]),
        );
        let mut links = vec![("MmdtTransformation", "transformationId", id.to_string())];
        // the arrays whose values are in a data file
        for (content, field, entity, ty) in FILED {
            let arrays: BTreeSet<String> = ir
                .entities
                .get(content)
                .into_iter()
                .flat_map(|m| m.values())
                .filter_map(|a| a.get(field).cloned())
                .collect();
            for array in arrays {
                named(&mut ir, entity, &array);
                links.push((ty, field, array));
            }
        }
        for (n, (ty, field, record)) in links.into_iter().enumerate() {
            let (link, sequence) = (format!("{id}_Data_{}", n + 1), (n + 1).to_string());
            ir.insert_record(
                "moqui.math.MathModelData",
                link.clone(),
                attrs(&[
                    ("mathModelDataId", &link),
                    ("mathModelId", id),
                    ("sequenceNum", &sequence),
                    ("dataTypeEnumId", ty),
                    (field, &record),
                ]),
            );
        }
        Ok(Self {
            ir,
            id: id.to_string(),
            computed,
        })
    }

    /// Outside a definition nothing keeps symbols apart: an error for one that is given or computed here and that
    /// several records have.
    pub fn check_symbols(&self, view: &ModelView<'_>, inputs: &Inputs) -> Result<(), MathError> {
        let several = |name: &str, ids: &BTreeSet<String>| {
            MathError::new(text!(
                "symbol `${name}` is of several records, ${records}: give each its own symbol",
                name,
                records = ids.iter().map(String::as_str).collect::<Vec<_>>().join(", ")
            ))
        };
        let given = inputs
            .tensors
            .keys()
            .chain(inputs.sets.keys())
            .chain(inputs.tuples.keys())
            .chain(inputs.keyed.keys());
        for name in given.collect::<BTreeSet<_>>() {
            let ids = self.records_named(name);
            if ids.len() > 1 {
                return Err(several(name, &ids));
            }
        }
        for c in &self.computed {
            let record = view.symbol(&c.symbol).map(|s| s.record.as_str()).unwrap_or_default();
            if record != self.id && c.record.as_ref().is_none_or(|(_, r)| r != record) {
                let mut ids = self.records_named(&c.symbol);
                ids.insert(c.record.as_ref().map_or(&self.id, |(_, r)| r).clone());
                return Err(several(&c.symbol, &ids));
            }
        }
        Ok(())
    }

    /// The parameters, arrays and sets with this symbol.
    fn records_named(&self, name: &str) -> BTreeSet<String> {
        let kinds = [
            ("moqui.math.Parameter", "parameterAlias", "mathModelId"),
            ("moqui.math.Vector", "symbol", "parentVectorId"),
            ("moqui.math.Matrix", "symbol", "parentMatrixId"),
            ("moqui.math.Tensor", "symbol", "parentTensorId"),
            ("moqui.basic.EnumerationType", "description", ""),
        ];
        kinds
            .iter()
            .flat_map(|(entity, field, of_model)| {
                self.ir
                    .entities
                    .get(*entity)
                    .into_iter()
                    .flat_map(|m| m.iter())
                    .filter(move |(_, a)| a.get(*field).map(String::as_str) == Some(name) && !a.contains_key(*of_model))
                    .map(|(id, _)| id.clone())
            })
            .collect()
    }
}

/// The symbol of an array, given its id when it has none.
fn named(ir: &mut MathIr, entity: &str, id: &str) -> String {
    let Some(a) = ir.entities.get_mut(entity).and_then(|m| m.get_mut(id)) else {
        return id.to_string();
    };
    a.entry("symbol".into()).or_insert_with(|| id.to_string()).clone()
}
