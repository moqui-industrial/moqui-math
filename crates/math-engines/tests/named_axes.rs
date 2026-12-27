//! Audit plan R2 §3.2 (R016–R018): what the rows and columns of an array mean, read back from the records alone.
//! `test/math/named_axes.math` has one definition over I = (east, west), J and K = (low, high), and two models that
//! give J in two orders, A and B in that order.
//!
//! By hand: A B = [12 7; 45 16] by (I, K) in both models; T[i, j, k] = 100 i + 10 j + k with i, j, k the zero-based
//! places in the first order, so T at (west, flow, high) is 121 in both. With only A permuted under a fixed B (a
//! dishonest table whose labels did not change) the first row is (31, 4): no software can see that from the labels,
//! the independent oracle does.
mod common;
use common::ir_of;
use math_engines::model::ModelView;
use math_engines::{Inputs, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::collections::HashMap;
use std::path::Path;

const FILE: &str = include_str!("../../../test/math/named_axes.math");

fn run(src: &str, model: &str, engine: &str) -> Outputs {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        model_id: Some(model.into()),
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(src), &request)
        .and_then(|mut p| p.execute(&Inputs::default(), &RunBudget::new(60, 1 << 20)))
        .unwrap_or_else(|e| panic!("{model} on {engine}: {}", e.message))
}

/// The values of `symbol` by the names of the members of its axes, as the records of `model` give them: the axes of
/// the definition's record (`TensorAxis` → the set), the members of the model's group in their `sequenceNum` order.
fn by_names(src: &str, model: &str, symbol: &str, out: &Outputs) -> HashMap<Vec<String>, f64> {
    let ir = ir_of(src);
    let view = ModelView::new(&ir, Some(model)).unwrap();
    let s = view.symbol(symbol).unwrap();
    let axes: Vec<Vec<String>> = view
        .axis_sets(&s.record)
        .into_iter()
        .map(|set| view.set_members(&set.expect("an axis over a set")).expect("members of the model"))
        .collect();
    let t = &out.tensors[symbol];
    assert_eq!(t.shape, axes.iter().map(Vec::len).collect::<Vec<_>>(), "{symbol} of {model}");
    let mut values = HashMap::new();
    for (i, x) in t.data.iter().enumerate() {
        let mut rest = i;
        let mut key = vec![String::new(); axes.len()];
        for (a, members) in axes.iter().enumerate().rev() {
            key[a] = members[rest % members.len()].clone();
            rest /= members.len();
        }
        values.insert(key, *x);
    }
    values
}

fn key(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| n.to_string()).collect()
}

#[test]
fn the_meaning_of_rows_and_columns_comes_back_from_the_records() {
    for engine in ["MmsmReference", "MmsmCandle", "MmsmFaer"] {
        let mut products = Vec::new();
        for model in ["first_order", "second_order"] {
            let out = run(FILE, model, engine);
            let p = by_names(FILE, model, "P", &out);
            assert_eq!(p[&key(&["east", "low"])], 12.0, "{model} on {engine}");
            assert_eq!(p[&key(&["east", "high"])], 7.0);
            assert_eq!(p[&key(&["west", "low"])], 45.0);
            assert_eq!(p[&key(&["west", "high"])], 16.0);
            let t = by_names(FILE, model, "T", &out);
            assert_eq!(t[&key(&["west", "flow", "high"])], 121.0, "{model} on {engine}");
            // every element by the zero-based places of the first order
            let place = |m: &str, of: &[&str]| of.iter().position(|x| *x == m).unwrap() as f64;
            for (names, value) in &t {
                let want = 100.0 * place(&names[0], &["east", "west"])
                    + 10.0 * place(&names[1], &["pressure", "temperature", "flow"])
                    + place(&names[2], &["low", "high"]);
                assert_eq!(*value, want, "{names:?} of {model}");
            }
            products.push(p);
        }
        assert_eq!(products[0], products[1], "the order of J changes no element by name, on {engine}");
    }
}

#[test]
fn a_table_permuted_without_its_labels_is_another_table() {
    // A of the second order with B of the first: the labels say nothing wrong, the oracle sees (31, 4)
    let dishonest = FILE.replace("B = [0 1; 10 0; 1 2]", "B = [10 0; 1 2; 0 1]");
    assert_ne!(dishonest, FILE);
    let out = run(&dishonest, "second_order", "MmsmReference");
    let p = by_names(&dishonest, "second_order", "P", &out);
    assert_eq!((p[&key(&["east", "low"])], p[&key(&["east", "high"])]), (31.0, 4.0));
    assert_ne!(p[&key(&["east", "low"])], 12.0, "the independent oracle tells the corruption");
}

/// R016: the record of each array of the text, and where the sets of its axes come from.
#[test]
fn each_array_is_a_tensor_whose_axes_name_their_sets() {
    let ir = ir_of(FILE);
    let field = |entity: &str, id: &str, f: &str| ir.entities[&format!("moqui.math.{entity}")][id].get(f).cloned();
    for (id, shape) in [("NamedAxes_v", "[I]"), ("NamedAxes_A", "[I,J]"), ("NamedAxes_B", "[J,K]"), ("NamedAxes_T", "[I,J,K]")] {
        assert_eq!(field("Tensor", id, "shape").as_deref(), Some(shape), "{id}");
    }
    assert!(!ir.entities.get("moqui.math.Matrix").is_some_and(|m| m.contains_key("NamedAxes_A")), "A is no Matrix");
    let view = ModelView::new(&ir, Some("second_order")).unwrap();
    // I and K have two members each: their axes are told apart by their sets, not by their size
    let sets = view.axis_sets("NamedAxes_P");
    assert_eq!(sets, vec![Some("NamedAxes_I".to_string()), Some("NamedAxes_K".to_string())]);
    assert_eq!(view.set_members("NamedAxes_J").unwrap(), ["flow", "pressure", "temperature"]);
    let first = ModelView::new(&ir, Some("first_order")).unwrap();
    assert_eq!(first.set_members("NamedAxes_J").unwrap(), ["pressure", "temperature", "flow"]);
}

/// The stored order of a set is what its records say (Language.md 8.6, `E006`): a member of the model's group at the
/// place of another, without a place, or one name under two ids is refused before the run, never ordered by code.
#[test]
fn a_stored_order_that_does_not_say_one_order_is_refused() {
    let ir = ir_of(FILE);
    let group = "first_order_J";
    let member = |ir: &math_ir::MathIr, enum_id: &str| {
        ir.entities["moqui.basic.EnumGroupMember"]
            .iter()
            .find(|(_, a)| a.get("enumGroupEnumId").map(String::as_str) == Some(group) && a.get("enumId").map(String::as_str) == Some(enum_id))
            .map(|(k, _)| k.clone())
            .unwrap_or_else(|| panic!("{enum_id} in {group}"))
    };
    let refused = |ir: &math_ir::MathIr| {
        let view = ModelView::new(ir, Some("first_order")).unwrap();
        math_engines::check::structure(&view).err().map(|e| format!("{} {}", e.code.unwrap_or_default(), e.message))
    };
    assert_eq!(refused(&ir), None);
    let flow = member(&ir, "NamedAxes_J_flow");
    let mut tie = ir.clone();
    tie.entities.get_mut("moqui.basic.EnumGroupMember").unwrap().get_mut(&flow).unwrap().insert("sequenceNum".into(), "2".into());
    let message = refused(&tie).unwrap();
    assert!(message.starts_with("E006") && message.contains("flow and temperature are both at place 2"), "{message}");
    let mut none = ir.clone();
    none.entities.get_mut("moqui.basic.EnumGroupMember").unwrap().get_mut(&flow).unwrap().remove("sequenceNum");
    let message = refused(&none).unwrap();
    assert!(message.contains("flow has no place in the stored order"), "{message}");
    let mut twice = ir.clone();
    twice.entities.get_mut("moqui.basic.Enumeration").unwrap().insert(
        "NamedAxes_J_flow_again".into(),
        [("enumId", "NamedAxes_J_flow_again"), ("enumTypeId", "NamedAxes_J"), ("enumCode", "flow")]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
    );
    twice.entities.get_mut("moqui.basic.EnumGroupMember").unwrap().insert(
        "again".into(),
        [("enumGroupEnumId", group), ("enumId", "NamedAxes_J_flow_again"), ("sequenceNum", "4")]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
    );
    let message = refused(&twice).unwrap();
    assert!(message.contains("flow repeated, as NamedAxes_J_flow_again and NamedAxes_J_flow"), "{message}");
}
