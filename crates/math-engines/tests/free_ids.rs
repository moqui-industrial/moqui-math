//! The ids of a model's records are free (Language.md 11.5): every model of the corpus, with another id on each of
//! its records and in another order, has the same symbols and the same results on every engine.

mod common;
use common::{corpus, ir_of};
use math_engines::model::ModelView;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The fields that hold a record's own id, in the entities of a model that have one.
const OWN_IDS: [(&str, &str); 14] = [
    ("moqui.math.MathModelDef", "mathModelDefId"),
    ("moqui.math.MathModel", "mathModelId"),
    ("moqui.math.MathModelData", "mathModelDataId"),
    ("moqui.math.ParameterDef", "parameterDefId"),
    ("moqui.math.Parameter", "parameterId"),
    ("moqui.math.Vector", "vectorId"),
    ("moqui.math.Matrix", "matrixId"),
    ("moqui.math.Tensor", "tensorId"),
    ("moqui.math.TensorElement", "tensorElementId"),
    ("moqui.math.Transformation", "transformationId"),
    ("moqui.math.ApproximatedFunction", "approximatedFunctionId"),
    ("moqui.math.CoordinateSystem", "coordinateSystemId"),
    ("moqui.basic.EnumerationType", "enumTypeId"),
    ("moqui.basic.Enumeration", "enumId"),
];

/// The same records with an id that says nothing, and in another order.
fn renamed(ir: &MathIr) -> MathIr {
    let ids: BTreeSet<&String> = OWN_IDS
        .iter()
        .flat_map(|(entity, field)| {
            ir.entities
                .get(*entity)
                .into_iter()
                .flat_map(|m| m.values())
                .filter_map(|a| a.get(*field))
        })
        .collect();
    let n = ids.len();
    let other: BTreeMap<&String, String> = ids
        .into_iter()
        .enumerate()
        .map(|(i, id)| (id, format!("{:05}", (i * 7919 + 13) % 100_003 + n)))
        .collect();
    MathIr::from_records(ir.entities.iter().flat_map(|(entity, records)| {
        let other = &other;
        records.values().map(move |attrs| {
            let attrs: Vec<(String, String)> = attrs
                .iter()
                .map(|(k, v)| match k.ends_with("Id") || k == "refPkPrimaryValue" {
                    true => (k.clone(), other.get(v).unwrap_or(v).clone()),
                    false => (k.clone(), v.clone()),
                })
                .collect();
            (entity.clone(), attrs)
        })
    }))
}

fn run(engine: &str, ir: &MathIr) -> Result<Outputs, MathError> {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let seed = SeedVocabulary::load_from_component_dir(&component).expect("seed vocabulary");
    let request = PlanRequest {
        defaults: seed.parameter_defaults().into_iter().collect(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    registry
        .get(engine)
        .expect("engine")
        .compile(ir, &request)?
        .execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
}

fn symbols(ir: &MathIr) -> Vec<(String, String, String)> {
    let view = ModelView::new(ir, None).unwrap();
    view.symbols()
        .map(|s| (s.name.clone(), format!("{:?}", s.kind), s.entity.clone()))
        .collect()
}

#[test]
fn a_model_with_other_ids_has_the_same_symbols_and_results() {
    let mut ran = BTreeSet::new();
    let mut differ = Vec::new();
    for name in [
        "ampl_diet",
        "ampl_multmip1",
        "ampl_steel",
        "ampl_transport",
        "damped_oscillator",
        "derivatives",
        "energy_dispatch",
        "integrals",
        "linear_relu",
        "load_limit",
        "matrix_decompositions",
        "matrix_product",
        "nanogpt",
        "ortools_lp",
        "premium_floor",
        "production_plan",
        "route_transport",
        "shift_assignment",
        "shortest_path",
    ] {
        let ir = ir_of(&corpus(&format!("{name}.math")));
        let free = renamed(&ir);
        assert_eq!(symbols(&ir), symbols(&free), "{name}");
        // a set is a set, not the vector of its space in the model
        for set in ir
            .entities
            .get("moqui.basic.EnumerationType")
            .into_iter()
            .flat_map(|m| m.values())
        {
            let kind = symbols(&free)
                .into_iter()
                .find(|s| s.0 == set["description"])
                .map(|s| s.1);
            assert_eq!(kind.as_deref(), Some("Set"), "{name} {set:?}");
        }
        for engine in [
            "MmsmReference",
            "MmsmFaer",
            "MmsmClarabel",
            "MmsmArgmin",
            "MmsmPumpkin",
            "MmsmDiffsol",
        ] {
            match (run(engine, &ir), run(engine, &free)) {
                (Ok(a), Ok(b)) => {
                    ran.insert(name);
                    let names = |o: &Outputs| o.tensors.keys().cloned().collect::<BTreeSet<_>>();
                    assert_eq!(names(&a), names(&b), "{name}, {engine}");
                    for (k, x) in &a.tensors {
                        let y = &b.tensors[k];
                        let near = |(p, q): (&f64, &f64)| p == q || (p - q).abs() <= 1e-6 * p.abs().max(1.0);
                        if x.shape != y.shape || !x.data.iter().zip(&y.data).all(near) {
                            differ.push(format!("{name}, {engine}, {k}: {:?} / {:?}", x.data, y.data));
                        }
                    }
                }
                (Err(a), Err(b)) if a.code == b.code => {}
                (a, b) => differ.push(format!(
                    "{name}, {engine}: {:?} / {:?}",
                    a.map(|_| ()).map_err(|e| e.to_string()),
                    b.map(|_| ()).map_err(|e| e.to_string())
                )),
            }
        }
    }
    assert!(differ.is_empty(), "{}", differ.join("\n"));
    println!("ran: {ran:?}");
    assert!(ran.len() >= 12, "only {ran:?} ran");
}

#[test]
fn multiple_definitions_with_arbitrary_ids_keep_their_own_symbols() {
    let ir = renamed(&ir_of(
        "definition First : LinearAlgebra, Analysis
  let k = 1
  let unused = 3
  y ≔ 2 k
model first ≔ First
definition Second : LinearAlgebra, Analysis
  let b = 4
  t ≔ 3 b
model second ≔ Second
",
    ));
    let mut found = Vec::new();
    for id in ir.entities["moqui.math.MathModel"].keys() {
        let v = ModelView::new(&ir, Some(id)).unwrap();
        found.push(v.symbols().map(|s| s.name.clone()).collect::<Vec<_>>().join(","));
    }
    found.sort();
    assert_eq!(found, ["b,t", "k,unused,y"]);
}
