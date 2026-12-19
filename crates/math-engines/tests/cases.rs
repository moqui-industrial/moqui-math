//! The cases of docs/Architecture.md: the two reactors of problem M8.3 (`test/fixtures/cstr`, the oracle `oracle.py`) and
//! small structures whose answer is worked out by hand (`test/fixtures/structures`). The definition of the reactors with its
//! 69 records is `test/math/cstr_m83.math`.

mod common;

use common::{corpus, ir_of};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::{MathIr, closure};
use math_lang::vocab::seed::SeedVocabulary;
use serde_json::Value;
use std::path::{Path, PathBuf};

fn component() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> String {
    std::fs::read_to_string(component().join("test/fixtures").join(name)).unwrap()
}

fn oracle() -> Value {
    serde_json::from_str(&fixture("cstr/cstr.json")).unwrap()
}

/// One model of a text, run from its own records alone.
fn run(src: &str, model: &str, engine: &str, given: &[(&str, f64)], outputs: &[&str]) -> Outputs {
    let ir = closure::closure(model, &ir_of(src)).unwrap().unwrap();
    let ir = MathIr::from_seed_xml(&ir.to_seed_xml()).unwrap();
    let seed = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let request = PlanRequest {
        outputs: outputs.iter().map(|s| s.to_string()).collect(),
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let mut inputs = Inputs::default();
    for (name, value) in given {
        inputs
            .tensors
            .insert(name.to_string(), TensorData::new(vec![], vec![*value]).unwrap());
    }
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir, &request)
        .unwrap_or_else(|e| panic!("{model}: {e:?}"))
        .execute(&inputs, &RunBudget::new(60, 1 << 30))
        .unwrap_or_else(|e| panic!("{model}: {e:?}"))
}

fn number(out: &Outputs, name: &str) -> f64 {
    let t = &out.tensors[name];
    assert_eq!(t.data.len(), 1, "{name}: {t:?}");
    t.data[0]
}

fn near(got: f64, expected: f64, tolerance: f64, what: &str) {
    assert!((got - expected).abs() <= tolerance, "{what}: {got} and not {expected}");
}

/// The eigenvalues are in order of their real part, then of the imaginary one: in the oracle too.
fn same_poles(out: &Outputs, name: &str, expected: &[(f64, f64)], tolerance: f64) {
    let got = &out.tensors[name];
    let im = got.imaginary.clone().unwrap_or(vec![0.0; got.data.len()]);
    assert_eq!(got.data.len(), expected.len());
    let mut got: Vec<(f64, f64)> = got.data.iter().copied().zip(im).collect();
    // a pair has one real part, but for the last digit
    if (got[0].0 - got[1].0).abs() < 1e-9 {
        got.sort_by(|a, b| a.1.total_cmp(&b.1));
    }
    for (g, e) in got.iter().zip(expected) {
        assert!(
            (g.0 - e.0).hypot(g.1 - e.1) <= tolerance,
            "{name}: {got:?} and not {expected:?}"
        );
    }
}

fn poles(v: &Value) -> Vec<(f64, f64)> {
    let part = |p: &str| {
        v[p].as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    part("real").into_iter().zip(part("imaginary")).collect()
}

const PAIR: [(f64, f64); 2] = [(-1.71725, -0.7804167332265491), (-1.71725, 0.7804167332265491)];
const SADDLE: [(f64, f64); 2] = [(-3.2010419149320937, 0.0), (0.35334191493209377, 0.0)];

#[test]
fn one_definition_gives_the_poles_of_both_reactors() {
    let text = corpus("cstr_m83.math");
    let ir = ir_of(&text);
    for (model, other, expected) in [("cstr100", "cstr5000", PAIR), ("cstr5000", "cstr100", SADDLE)] {
        let own = closure::closure(model, &ir).unwrap().unwrap();
        let matrices = &own.entities["moqui.math.Matrix"];
        assert!(matrices.contains_key(&format!("{model}_H")) && !matrices.contains_key(&format!("{other}_H")));
        assert_eq!(own.entities["moqui.math.MatrixComponent"].len(), 9);
        let out = run(&text, model, "MmsmFaer", &[], &["P", "Z"]);
        same_poles(&out, "P", &expected, 1e-9);
        assert_eq!(number(&out, "Z"), -7.9909);
    }
}

#[test]
fn the_poles_and_the_zero_do_not_depend_on_the_coordinates() {
    let text = fixture("cstr/transfer.math");
    for (model, expected, gain, m) in [
        ("transfer100", PAIR, 3.2749683681651707, 11.65233038),
        ("transfer5000", SADDLE, -6.156116022187557, 6.962950624),
    ] {
        let out = run(&text, model, "MmsmFaer", &[], &[]);
        same_poles(&out, "poles", &expected, 1e-9);
        same_poles(&out, "moved_poles", &expected, 1e-9);
        near(number(&out, "gain"), gain, 1e-10, "gain");
        near(number(&out, "m"), m, 1e-9, "m");
        near(number(&out, "zero"), -7.9909, 1e-10, "zero");
        near(number(&out, "moved_zero"), -7.9909, 1e-10, "moved zero");
        assert!((number(&out, "cell") + 7.9909).abs() > 1.0);
    }
}

#[test]
fn the_step_response_is_that_of_the_samples_computed_apart() {
    let samples = MathIr::from_seed_xml(&fixture("cstr/samples.xml")).unwrap();
    let text = fixture("cstr/step.math");
    for (model, tensor) in [("step100", "cstr100_response"), ("step5000", "cstr5000_response")] {
        let out = run(&text, model, "MmsmDiffsol", &[], &["t", "θ"]);
        let (t, y) = (&out.tensors["t"].data, &out.tensors["θ"].data);
        let mut seen = 0;
        for k in 0..6 {
            let cell = |column: usize| -> f64 {
                let id = format!("{tensor}_{}", 2 * k + column);
                let record = &samples.entities["moqui.math.TensorElement"][&id];
                record["realValue"].parse().unwrap()
            };
            let at = t
                .iter()
                .position(|x| (x - cell(0)).abs() < 1e-12)
                .expect("a sample at that time");
            near(y[at], cell(1), 1e-7, model);
            seen += 1;
        }
        assert_eq!(seen, 6);
    }
}

#[test]
fn a_steady_state_depends_on_where_the_search_begins() {
    let oracle = oracle();
    let text = fixture("cstr/equilibria.math");
    let mut found = 0;
    for size in ["100", "5000"] {
        for (u, states) in oracle["steady"][format!("cstr{size}")].as_object().unwrap() {
            let u: f64 = u.parse().unwrap();
            for state in states.as_array().unwrap() {
                let (theta, c) = (state["theta"].as_f64().unwrap(), state["c"].as_f64().unwrap());
                let start = theta + 0.5;
                let given = [("u", u), ("start", start)];
                let out = run(&text, &format!("equilibrium{size}"), "MmsmArgmin", &given, &[]);
                near(
                    start + number(&out, "p"),
                    theta,
                    1e-8,
                    &format!("cstr{size} at u = {u}"),
                );
                let local = run(&text, &format!("local{size}"), "MmsmFaer", &[("θ", theta)], &[]);
                near(number(&local, "c"), c, 1e-12, "concentration");
                let expected = poles(&state["poles"]);
                same_poles(&local, "poles", &expected, 1e-8);
                assert_eq!(number(&local, "stable") == 1.0, expected.iter().all(|p| p.0 < 0.0));
                found += 1;
            }
        }
    }
    // one state for each jacket, but three for the large reactor at the operating point
    assert_eq!(found, 10);
}

#[test]
fn near_the_unstable_state_the_large_reactor_goes_to_one_of_the_others() {
    let oracle = oracle();
    let states = &oracle["steady"]["cstr5000"]["0"];
    let text = fixture("cstr/equilibria.math");
    for (model, end) in [("colder5000", 0), ("warmer5000", 2)] {
        let out = run(&text, model, "MmsmDiffsol", &[], &["x", "θ"]);
        near(
            *out.tensors["θ"].data.last().unwrap(),
            states[end]["theta"].as_f64().unwrap(),
            1e-5,
            model,
        );
        near(
            *out.tensors["x"].data.last().unwrap(),
            states[end]["c"].as_f64().unwrap(),
            1e-7,
            model,
        );
    }
}

#[test]
fn the_records_of_a_reactor_give_its_matrices_and_poles() {
    let oracle = &oracle()["identification"];
    let out = run(
        &fixture("cstr/identification.math"),
        "identified100",
        "MmsmFaer",
        &[],
        &[],
    );
    let table = |v: &Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
            .collect()
    };
    for (g, e) in out.tensors["W"].data.iter().zip(table(&oracle["W"])) {
        near(*g, e, 1e-9 * e.abs().max(1e-3), "W");
    }
    same_poles(&out, "poles", &poles(&oracle["poles"]), 1e-8);
    // near those of the matrices the records were made with
    same_poles(&out, "poles", &PAIR, 0.01);
}

#[test]
fn the_laws_of_a_group_are_counted_over_every_triple() {
    let text = fixture("structures/group.math");
    let laws = ["outside", "not_associative", "not_commutative", "identities"];
    // x − (y − z) = (x − y) − z only where 2 z = 0, that is z = 0: 18 of 27 fail; x − y = y − x only where x = y
    for (model, expected) in [
        ("addition_modulo_3", [0.0, 0.0, 0.0, 1.0]),
        ("subtraction_modulo_3", [0.0, 18.0, 6.0, 0.0]),
    ] {
        let out = run(&text, model, "MmsmFaer", &[], &laws);
        assert_eq!(laws.map(|l| number(&out, l)), expected, "{model}");
    }
}

#[test]
fn small_structures_have_the_answers_worked_out_by_hand() {
    let all = |out: &Outputs, name: &str, expected: &[f64]| {
        let t = &out.tensors[name];
        assert_eq!(t.data.len(), expected.len(), "{name}");
        t.data.iter().zip(expected).for_each(|(g, e)| near(*g, *e, 1e-12, name));
    };
    let out = run(&fixture("structures/frame.math"), "frame_change", "MmsmFaer", &[], &[]);
    all(&out, "point", &[1.0, 2.0]);
    all(&out, "displacement", &[1.5, 4.0]);
    all(&out, "covector", &[6.0, 4.0]);
    all(&out, "N", &[4.0, 0.0, 0.0, 1.0]);
    for invariant in ["square_before", "square_after", "value_before", "value_after"] {
        all(&out, invariant, &[25.0]);
    }
    for (model, holes) in [("plate", 0.0), ("hole", 1.0)] {
        let out = run(&fixture("structures/square.math"), model, "MmsmFaer", &[], &[]);
        assert_eq!(
            ["closed", "pieces", "holes"].map(|n| number(&out, n)),
            [0.0, 1.0, holes],
            "{model}"
        );
    }
    let out = run(
        &fixture("structures/machine_states.math"),
        "idle_running",
        "MmsmFaer",
        &[],
        &[],
    );
    all(&out, "rows", &[1.0, 1.0]);
    all(&out, "next", &[0.275, 0.725]);
    all(&out, "steady", &[1.0 / 3.0, 2.0 / 3.0]);
    // five steps of Pᵀ, one after the other
    let mut p = [0.25, 0.75];
    for _ in 0..5 {
        p = [0.8 * p[0] + 0.1 * p[1], 0.2 * p[0] + 0.9 * p[1]];
    }
    all(&out, "later", &p);
}
