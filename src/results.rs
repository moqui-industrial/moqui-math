//! What a result is in the database (Language.md 11.1): a number a `Parameter`, and an array a `Vector`, a `Matrix` or
//! a `Tensor`, with its components or its data file.

use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use moqui_lib::object::Value;

/// The records of one kind of result.
#[derive(Debug, PartialEq)]
pub(crate) struct Kind {
    pub entity: &'static str,
    /// The field of its id, also in the records that point at it.
    pub id: &'static str,
    /// The `dataTypeEnumId` of the `MathModelData` that links it.
    pub link: &'static str,
    /// The entity of its components and the field of their id; a `Parameter` has none.
    pub components: Option<(&'static str, &'static str)>,
    /// The entity of its data file and the field of its id.
    pub content: Option<(&'static str, &'static str)>,
}

const PARAMETER: Kind = Kind {
    entity: "moqui.math.Parameter",
    id: "parameterId",
    link: "MmdtParameter",
    components: None,
    content: None,
};
const VECTOR: Kind = Kind {
    entity: "moqui.math.Vector",
    id: "vectorId",
    link: "MmdtVector",
    components: Some(("moqui.math.VectorComponent", "vectorComponentId")),
    content: Some(("moqui.math.VectorContent", "vectorContentId")),
};
const MATRIX: Kind = Kind {
    entity: "moqui.math.Matrix",
    id: "matrixId",
    link: "MmdtMatrix",
    components: Some(("moqui.math.MatrixComponent", "matrixComponentId")),
    content: Some(("moqui.math.MatrixContent", "matrixContentId")),
};
const TENSOR: Kind = Kind {
    entity: "moqui.math.Tensor",
    id: "tensorId",
    link: "MmdtTensor",
    components: Some(("moqui.math.TensorElement", "tensorElementId")),
    content: Some(("moqui.math.TensorContent", "tensorContentId")),
};

/// The kind whose records are `entity`.
pub(crate) fn kind_of(entity: &str) -> &'static Kind {
    match entity {
        "moqui.math.Parameter" => &PARAMETER,
        "moqui.math.Vector" => &VECTOR,
        "moqui.math.Matrix" => &MATRIX,
        _ => &TENSOR,
    }
}

/// What the model says of an output.
#[derive(Debug, Clone, Default)]
pub(crate) struct Declared {
    /// A `Tensor` of the model: on sets, boolean, or of more than two axes.
    tensor: bool,
    element: Option<String>,
    uom: Option<String>,
    /// The `Tensor` that declares it. Not the result's `parentTensorId`: a key on a record of the definition would stop
    /// a `replace` (Language.md 11.1, 11.3); the result names it by its symbol and its model.
    pub parent: Option<String>,
    /// Each declared axis: its set and the members the run has, or none for a positional axis.
    pub axes: Vec<Option<SetAxis>>,
}

/// An axis over a set, as the run has it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SetAxis {
    /// The set's `EnumerationType`.
    pub set_type: String,
    /// The set's symbol, the axis' `label`.
    pub label: String,
    pub members: Vec<String>,
}

impl Declared {
    /// Nothing for what the model does not declare (`objective`).
    pub fn of(view: &ModelView<'_>, symbol: &str) -> Self {
        let Some(s) = view.symbol(symbol) else {
            return Self::default();
        };
        let field = |name: &str| view.record(&s.entity, &s.record).and_then(|a| a.get(name)).cloned();
        let tensor = s.entity == TENSOR.entity;
        // an axis over a set of members (not a set of tuples), whose members the run knows
        let axis = |set: String| {
            view.record("moqui.basic.EnumerationType", &set)?;
            Some(SetAxis { label: view.set_name(&set), members: view.set_members(&set)?, set_type: set })
        };
        Self {
            tensor,
            element: tensor.then(|| field("dataTypeEnumId")).flatten(),
            uom: field("parameterUomId"),
            parent: tensor.then(|| s.record.clone()),
            axes: if tensor { view.axis_sets(&s.record).into_iter().map(|a| a.and_then(axis)).collect() } else { Vec::new() },
        }
    }

    /// The set of axis `k` of `value`, when the run's array has as many places on it as the set has members: an axis
    /// that the run added (the time) or whose length is another is positional.
    pub fn set_axis(&self, value: &TensorData, k: usize) -> Option<&SetAxis> {
        let axis = self.axes.get(k)?.as_ref()?;
        (value.shape.len() == self.axes.len() && value.shape.get(k) == Some(&axis.members.len())).then_some(axis)
    }

    /// The points of a chart, a table.
    pub fn table() -> Self {
        Self {
            tensor: true,
            ..Self::default()
        }
    }

    /// The kind of a value: what the model declares as a `Tensor` is one, the others follow their axes. A scalar or a
    /// vector over time has one more than its record.
    pub fn kind(&self, value: &TensorData) -> &'static Kind {
        match value.shape.len() {
            _ if self.tensor => &TENSOR,
            0 => &PARAMETER,
            1 => &VECTOR,
            2 => &MATRIX,
            _ => &TENSOR,
        }
    }

    /// The logical type is independent of the storage threshold.
    pub fn element_type(&self, value: &TensorData) -> &str {
        let default = if value.imaginary.is_some() {
            "DtComplex128"
        } else {
            "DtFloat64"
        };
        self.element.as_deref().unwrap_or(default)
    }

    pub fn record(&self, id: &str, symbol: &str, value: &TensorData) -> Vec<(&'static str, Value)> {
        let kind = self.kind(value);
        let size = |n: usize| Value::I64(n as i64);
        let mut fields = vec![(kind.id, Value::string(id))];
        if *kind == PARAMETER {
            // a definition of the seed: the model's own can be replaced, a result stays
            fields.push(("parameterDefId", Value::string("PdGenericDecimal")));
            fields.push(("parameterAlias", Value::string(symbol)));
            fields.push(("numericValue", Value::F64(value.data[0])));
            fields.extend(self.uom.as_ref().map(|u| ("parameterUomId", Value::string(u))));
            return fields;
        }
        fields.push(("symbol", Value::string(symbol)));
        if *kind == VECTOR {
            fields.push(("dimension", size(value.shape[0])));
        } else if *kind == MATRIX {
            // no space from the size (Language.md 8.3): a result's rows are not a Euclidean space because there are 3
            fields.push(("rows", size(value.shape[0])));
            fields.push(("cols", size(value.shape[1])));
            fields.push(("matrixTypeEnumId", Value::string("MtDense")));
        } else {
            let axes: Vec<String> = value.shape.iter().map(ToString::to_string).collect();
            let element = self.element_type(value);
            fields.push(("rank", size(value.shape.len())));
            fields.push(("shape", Value::string(format!("[{}]", axes.join(",")))));
            fields.push(("dataTypeEnumId", Value::string(element)));
        }
        fields
    }
}

/// The fields of the `i`-th component, in row order, of `value`, the array `id`, but for its own id.
pub(crate) fn component(kind: &Kind, id: &str, value: &TensorData, i: usize) -> Vec<(&'static str, Value)> {
    let at = |n: usize| Value::I64(n as i64);
    let shape = &value.shape;
    let mut fields = vec![(kind.id, Value::string(id)), ("realValue", Value::F64(value.data[i]))];
    fields.extend(value.imaginary.as_ref().map(|im| ("imaginaryValue", Value::F64(im[i]))));
    if *kind == VECTOR {
        fields.push(("componentTypeEnumId", Value::string("VctCanonical")));
        fields.push(("dimensionIndex", at(i)));
    } else if *kind == MATRIX {
        fields.push(("componentTypeEnumId", Value::string("MctCanonical")));
        fields.push(("rowIndex", at(i / shape[1])));
        fields.push(("colIndex", at(i % shape[1])));
    } else {
        fields.push(("elementTypeEnumId", Value::string("TctDense")));
        fields.push(("linearIndex", at(i)));
    }
    fields
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(shape: &[usize]) -> TensorData {
        TensorData::new(shape.to_vec(), vec![1.0; shape.iter().product()]).unwrap()
    }

    #[test]
    fn a_value_is_stored_as_what_it_is() {
        let declared = Declared::default();
        let links = |d: &Declared| [&[][..], &[3], &[2, 3], &[2, 2, 2]].map(|s| d.kind(&value(s)).link);
        assert_eq!(
            links(&declared),
            ["MmdtParameter", "MmdtVector", "MmdtMatrix", "MmdtTensor"]
        );
        // a boolean, data on sets and a chart's table are tensors whatever their axes
        assert_eq!(links(&Declared::table()), ["MmdtTensor"; 4]);
    }

    #[test]
    fn an_axis_is_over_its_set_only_when_the_run_has_as_many_places_as_members() {
        let axis = SetAxis { set_type: "D_J".into(), label: "J".into(), members: vec!["a".into(), "b".into(), "c".into()] };
        let d = Declared { tensor: true, axes: vec![None, Some(axis.clone())], ..Declared::default() };
        assert_eq!(d.set_axis(&value(&[2, 3]), 1), Some(&axis));
        assert_eq!(d.set_axis(&value(&[2, 3]), 0), None);
        // another length, or an axis the run added (the time), is positional
        assert_eq!(d.set_axis(&value(&[2, 4]), 1), None);
        assert_eq!(d.set_axis(&value(&[5, 2, 3]), 1), None);
    }

    #[test]
    fn a_boolean_keeps_its_element_type() {
        let d = Declared {
            tensor: true,
            element: Some("DtBool".into()),
            ..Declared::default()
        };
        let fields = d.record("r", "p", &value(&[8193]));
        let element = fields.into_iter().find(|(f, _)| *f == "dataTypeEnumId").unwrap().1;
        assert_eq!(element.as_str(), Some("DtBool"));
        assert_eq!(d.element_type(&value(&[1])), "DtBool");
    }

    #[test]
    fn a_complex_number_keeps_both_parts() {
        let t = TensorData::complex(vec![2], vec![1.0, 2.0], vec![0.0, -3.0]).unwrap();
        assert_eq!(Declared::default().element_type(&t), "DtComplex128");
        let part = |i, n: &str| {
            component(&TENSOR, "t", &t, i)
                .into_iter()
                .find(|(k, _)| *k == n)
                .map(|(_, v)| v)
        };
        assert_eq!(part(1, "realValue"), Some(Value::F64(2.0)));
        assert_eq!(part(1, "imaginaryValue"), Some(Value::F64(-3.0)));
        assert_eq!(part(0, "imaginaryValue"), Some(Value::F64(0.0)));
        assert!(
            component(&TENSOR, "t", &value(&[2]), 0)
                .iter()
                .all(|(k, _)| *k != "imaginaryValue")
        );
    }

    #[test]
    fn the_components_of_a_matrix_are_in_row_order() {
        let at: Vec<(i64, i64)> = (0..6)
            .map(|i| {
                let f = component(&MATRIX, "m", &value(&[2, 3]), i);
                let get = |n: &str| match f.iter().find(|(k, _)| *k == n).unwrap().1 {
                    Value::I64(v) => v,
                    _ => -1,
                };
                (get("rowIndex"), get("colIndex"))
            })
            .collect();
        assert_eq!(at, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]);
    }
}
