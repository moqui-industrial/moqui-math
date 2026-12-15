//! A `Transformation` run alone, from its records (Language.md 11.6): no `MathModel` and no `MathModelDef`.

use math_engines::model::ModelView;
use math_engines::tensor::TensorData;
use math_engines::transformation::Alone;
use math_engines::{Inputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use math_ir::closure::transformation_closure;
use std::collections::HashMap;

const EXPR: &str = include_str!("fixtures/transformation_alone.xml");

fn alone(xml: &str, id: &str) -> Alone {
    let all = MathIr::from_seed_xml(xml).unwrap();
    let ir = transformation_closure(id, &all, &|_, _| Vec::new())
        .unwrap()
        .expect("the transformation");
    Alone::new(ir, id).unwrap()
}

fn inputs(values: &[(&str, &[usize], &[f64])]) -> Inputs {
    let mut out = Inputs::default();
    for (name, shape, data) in values {
        out.tensors.insert(
            name.to_string(),
            TensorData::new(shape.to_vec(), data.to_vec()).unwrap(),
        );
    }
    out
}

fn run(a: &Alone, engine: &str, inputs: &Inputs) -> Result<HashMap<String, TensorData>, String> {
    let text = |e: math_engines::MathError| e.to_string();
    let mut view = ModelView::new(&a.ir, Some(&a.id)).map_err(text)?;
    math_engines::check::structure(&view).map_err(text)?;
    a.check_symbols(&view, inputs).map_err(text)?;
    view.bind_inputs(inputs).map_err(text)?;
    let request = PlanRequest {
        model_id: Some(a.id.clone()),
        outputs: a.computed.iter().map(|c| c.symbol.clone()).collect(),
        ..PlanRequest::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    let mut plan = registry.get(engine).unwrap().compile(&a.ir, &request).map_err(text)?;
    Ok(plan
        .execute(inputs, &RunBudget::new(10, 1 << 20))
        .map_err(text)?
        .tensors)
}

#[test]
fn an_expression_of_three_operations_is_evaluated_from_its_root() {
    // y = A x + b, with A = [1 2; 3 4], x = (5, 6), b = (1, 1)
    let a = alone(EXPR, "700");
    assert_eq!(a.computed.len(), 1);
    assert_eq!(a.computed[0].symbol, "y");
    assert_eq!(
        a.computed[0].record,
        Some(("moqui.math.Vector".to_string(), "604".to_string()))
    );
    for engine in ["MmsmReference", "MmsmFaer"] {
        let out = run(&a, engine, &Inputs::default()).unwrap();
        assert_eq!(out["y"].data, [18.0, 40.0], "{engine}");
        let out = run(&a, engine, &inputs(&[("x", &[2], &[1.0, 0.0])])).unwrap();
        assert_eq!(out["y"].data, [2.0, 4.0], "{engine}");
    }
}

#[test]
fn a_part_of_an_expression_runs_without_the_rest() {
    let a = alone(EXPR, "701");
    // no symbol and no result record: its id is its name; the sum above it is not read
    assert_eq!(a.computed[0].symbol, "701");
    assert_eq!(a.computed[0].record, None);
    assert!(!a.ir.entities["moqui.math.Transformation"].contains_key("700"));
    assert_eq!(
        run(&a, "MmsmReference", &Inputs::default()).unwrap()["701"].data,
        [17.0, 39.0]
    );
}

#[test]
fn a_decomposition_gives_its_factors() {
    // S = [2 1; 1 2]: eigenvalues 1 and 3
    let a = alone(EXPR, "710");
    let names: Vec<&str> = a.computed.iter().map(|c| c.symbol.as_str()).collect();
    assert_eq!(names, ["V", "612"]);
    let out = run(&a, "MmsmFaer", &Inputs::default()).unwrap();
    let d = &out["612"];
    let diagonal: Vec<f64> = match d.shape.as_slice() {
        [n, m] => (0..*n).map(|i| d.data[i * m + i]).collect(),
        _ => d.data.clone(),
    };
    assert!(
        (diagonal[0] - 1.0).abs() < 1e-12 && (diagonal[1] - 3.0).abs() < 1e-12,
        "{diagonal:?}"
    );
}

#[test]
fn a_symbol_of_two_records_cannot_be_given() {
    // b is renamed x: two records with the symbol x
    let a = alone(&EXPR.replace(r#"symbol="b""#, r#"symbol="x""#), "700");
    assert_eq!(
        run(&a, "MmsmReference", &Inputs::default()).unwrap()["y"].data,
        [18.0, 40.0]
    );
    let e = run(&a, "MmsmReference", &inputs(&[("x", &[2], &[1.0, 0.0])])).unwrap_err();
    assert!(e.contains("symbol `x` is of several records, 602, 603"), "{e}");
}

#[test]
fn an_unknown_transformation_has_no_closure() {
    let all = MathIr::from_seed_xml(EXPR).unwrap();
    assert!(
        transformation_closure("999", &all, &|_, _| Vec::new())
            .unwrap()
            .is_none()
    );
}
