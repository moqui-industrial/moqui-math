//! Trees, forests and k-means (Language.md 8.4) against scikit-learn 1.10.0 (`test/fixtures/trees`), and small cases by hand.
#![cfg(feature = "learn")]

mod common;

use common::ir_of;
use math_engines::learn::{Boosting, COLUMNS, Draws, Growth, Rows, boost, centres, grow, importance, predict};
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use serde_json::Value;
use std::path::Path;

fn fixture(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../test/fixtures/trees")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn oracle() -> Value {
    fixture("trees.json")
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        other => vec![other.as_f64().unwrap()],
    }
}

/// The elements of a list of rows with their width.
fn matrix(v: &Value) -> (Vec<f64>, usize) {
    (flat(v), v[0].as_array().unwrap().len())
}

fn rows((data, width): &(Vec<f64>, usize)) -> Rows<'_> {
    Rows {
        count: data.len() / width,
        width: *width,
        data,
    }
}

const GROWTH: Growth = Growth {
    depth: Some(3),
    leaf: 5,
    split: 12,
};
const FREE: Growth = Growth {
    depth: None,
    leaf: 1,
    split: 2,
};

/// Walks a table and the nodes of scikit-learn together from their roots: the number of nodes, all the same.
fn same(table: Rows<'_>, i: usize, nodes: &Value, j: usize) -> usize {
    let row = &table.data[i * table.width..(i + 1) * table.width];
    let node = &nodes[j];
    let number = |k: usize| node[k].as_f64().unwrap();
    if number(2) < 0.0 {
        assert_eq!(row[1..5], [0.0; 4], "a leaf at {}", i + 1);
        let said = flat(&node[4]);
        if table.width == COLUMNS {
            assert!((row[5] - said[0]).abs() < 1e-12, "{} {}", row[5], said[0]);
        } else {
            assert_eq!(row[COLUMNS..].len(), said.len());
            for (a, b) in row[COLUMNS..].iter().zip(&said) {
                assert!((a - b).abs() < 1e-15, "{row:?} {said:?}");
            }
        }
        return 1;
    }
    assert_eq!(
        (row[1], row[2]),
        (number(0) + 1.0, number(1)),
        "the division at {}",
        i + 1
    );
    1 + same(table, row[3] as usize - 1, nodes, number(2) as usize)
        + same(table, row[4] as usize - 1, nodes, number(3) as usize)
}

#[test]
fn the_trees_are_those_of_scikit_learn() {
    let o = oracle();
    let (x, z) = (matrix(&o["x"]), matrix(&o["z"]));
    for (code, name, y) in [
        ("TcGini", "gini", "classes"),
        ("TcEntropy", "entropy", "classes"),
        ("TcSquaredError", "squared_error", "y"),
    ] {
        let want = &o["trees"][name];
        let (width, data) = grow(rows(&x), &flat(&o[y]), code, GROWTH, None).unwrap();
        let table = (data, width);
        let nodes = want["nodes"].as_array().unwrap().len();
        assert_eq!(rows(&table).count, nodes, "{name}");
        assert_eq!(same(rows(&table), 0, &want["nodes"], 0), nodes, "{name}");
        let said = predict(rows(&table), rows(&z), false).unwrap();
        for (a, b) in said.iter().zip(flat(&want["predict"])) {
            assert!((a - b).abs() < 1e-12, "{name}: {a} {b}");
        }
        if width > COLUMNS {
            let said = predict(rows(&table), rows(&z), true).unwrap();
            let want = flat(&want["proba"]);
            assert_eq!(said.len(), want.len());
            assert!(said.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-15), "{name}");
        }
    }
}

/// A forest draws its rows, so no tree is that of scikit-learn: its score on rows it never saw is within four standard
/// deviations of the mean of 30 forests there, and the same seed gives the same forest.
#[test]
fn a_forest_scores_as_those_of_scikit_learn() {
    let o = oracle();
    let (x, z) = (matrix(&o["x"]), matrix(&o["z"]));
    let draws = |seed| {
        Some(Draws {
            trees: 100,
            features: None,
            seed,
        })
    };
    let within = |score: f64, band: &Value| {
        let band = flat(band);
        assert!((score - band[0]).abs() < 4.0 * band[1], "{score} for {band:?}");
    };
    for seed in [0, 1] {
        let (width, data) = grow(rows(&x), &flat(&o["classes"]), "TcGini", FREE, draws(seed)).unwrap();
        assert_eq!(data[data.len() - width], 100.0, "the last row is of the last tree");
        let table = (data, width);
        let said = predict(rows(&table), rows(&z), false).unwrap();
        let truth = flat(&o["z_classes"]);
        let right = said.iter().zip(&truth).filter(|(a, b)| a == b).count();
        within(right as f64 / truth.len() as f64, &o["forest"]["accuracy"]);
        for parts in predict(rows(&table), rows(&z), true).unwrap().chunks(3) {
            assert!((parts.iter().sum::<f64>() - 1.0).abs() < 1e-6, "{parts:?}");
        }

        let (width, data) = grow(rows(&x), &flat(&o["y"]), "TcSquaredError", FREE, draws(seed)).unwrap();
        let again = grow(rows(&x), &flat(&o["y"]), "TcSquaredError", FREE, draws(seed)).unwrap();
        assert!(again.1 == data, "two forests of one seed");
        let table = (data, width);
        let said = predict(rows(&table), rows(&z), false).unwrap();
        let truth = flat(&o["z_y"]);
        let mean = truth.iter().sum::<f64>() / truth.len() as f64;
        let left: f64 = said.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum();
        within(
            1.0 - left / truth.iter().map(|b| (b - mean).powi(2)).sum::<f64>(),
            &o["forest"]["r2"],
        );
    }
}

/// Gradient boosting of numbers, of two classes and of three, against scikit-learn: its start, what it says of rows it
/// never saw and the importance of each column; the trees of a stage learn what the stages before left.
#[test]
fn boosting_is_that_of_scikit_learn() {
    let o = fixture("boost.json");
    let (x, z) = (matrix(&o["x"]), matrix(&o["z"]));
    let rate = o["learning_rate"].as_f64().unwrap();
    for (name, loss, y) in [
        ("regression", "BlSquaredError", "y"),
        ("binary", "BlLogLoss", "binary"),
        ("classes", "BlLogLoss", "classes"),
    ] {
        let want = &o["boost"][name];
        let trees = o["stages"][name].as_u64().unwrap() as usize;
        let (width, data) = boost(rows(&x), &flat(&o[y]), loss, GROWTH, Boosting { trees, rate }).unwrap();
        assert_eq!(width, COLUMNS + 1, "{name}");
        let table = (data, width);
        // the start: one row for numbers, one for each class, the first at 0 for two classes
        let start: Vec<&[f64]> = table.0.chunks(width).take_while(|r| r[0] == 0.0).collect();
        let mut said: Vec<f64> = start.iter().map(|r| r[5]).collect();
        if name == "binary" {
            assert_eq!(said[0], 0.0, "{name}");
            said.remove(0);
        }
        let start_want = flat(&want["start"]);
        assert_eq!(said.len(), start_want.len(), "{name}");
        for (a, b) in said.iter().zip(&start_want) {
            assert!((a - b).abs() < 1e-12, "{name} start: {a} {b}");
        }
        let got = predict(rows(&table), rows(&z), false).unwrap();
        assert_eq!(got.len(), flat(&want["predict"]).len(), "{name}");
        for (a, b) in got.iter().zip(flat(&want["predict"])) {
            assert!((a - b).abs() < 1e-12, "{name}: {a} {b}");
        }
        if name != "regression" {
            let got = predict(rows(&table), rows(&z), true).unwrap();
            let want = flat(&want["proba"]);
            assert_eq!(got.len(), want.len(), "{name}");
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-12, "{name} proba: {a} {b}");
            }
        }
        let got = importance(rows(&table), 4).unwrap();
        assert_eq!(got.len(), 4);
        for (a, b) in got.iter().zip(flat(&want["importance"])) {
            assert!((a - b).abs() < 1e-12, "{name} importance: {a} {b}");
        }
    }
}

/// The importance of each column of a tree is the share of the impurity its divisions take away, as scikit-learn's
/// `feature_importances_`; for a forest the mean of the shares of its trees.
#[test]
fn importances_are_those_of_scikit_learn() {
    let o = fixture("boost.json");
    let x = matrix(&o["x"]);
    for (code, name, y) in [
        ("TcGini", "gini", "classes"),
        ("TcEntropy", "entropy", "classes"),
        ("TcSquaredError", "squared_error", "y"),
    ] {
        let (width, data) = grow(rows(&x), &flat(&o[y]), code, GROWTH, None).unwrap();
        let got = importance(rows(&(data, width)), 4).unwrap();
        for (a, b) in got.iter().zip(flat(&o["importance"][name])) {
            assert!((a - b).abs() < 1e-12, "{name}: {a} {b}");
        }
    }
    // a forest draws its rows: its shares add up to one, and are the mean of those of its trees
    let draws = Some(Draws {
        trees: 7,
        features: None,
        seed: 0,
    });
    let (width, data) = grow(rows(&x), &flat(&o["y"]), "TcSquaredError", GROWTH, draws).unwrap();
    let got = importance(rows(&(data.clone(), width)), 4).unwrap();
    assert!((got.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{got:?}");
    let mut mean = [0.0; 4];
    for t in 1..=7 {
        let one: Vec<f64> = data
            .chunks(width)
            .filter(|r| r[0] == t as f64)
            .flatten()
            .copied()
            .collect();
        let share = importance(rows(&(one, width)), 4).unwrap();
        mean.iter_mut().zip(&share).for_each(|(m, s)| *m += s / 7.0);
    }
    for (a, b) in got.iter().zip(&mean) {
        assert!((a - b).abs() < 1e-12, "{got:?} {mean:?}");
    }
    // a column the table reads beyond those given
    let e = importance(
        rows(&(
            vec![
                1.0, 3.0, 0.5, 2.0, 3.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0,
            ],
            6,
        )),
        2,
    );
    assert!(e.unwrap_err().to_string().contains("column 3"));
}

#[test]
fn the_centres_are_those_of_scikit_learn() {
    let o = &oracle()["kmeans"];
    let (x, start) = (matrix(&o["x"]), matrix(&o["start"]));
    let got = centres(rows(&x), 3, Some(rows(&start)), 10, 0).unwrap();
    for (a, b) in got.iter().zip(flat(&o["centres"])) {
        assert!((a - b).abs() < 1e-12, "{a} {b}");
    }
    // from drawn centres, in whatever order: the least sum of squares
    let squares = |centres: &[f64]| -> f64 {
        x.0.chunks(2)
            .map(|p| {
                let far = |c: &[f64]| (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2);
                centres.chunks(2).map(far).fold(f64::INFINITY, f64::min)
            })
            .sum()
    };
    let best = o["best"].as_f64().unwrap();
    for seed in 0..5 {
        let got = squares(&centres(rows(&x), 3, None, 10, seed).unwrap());
        assert!((got - best).abs() < 1e-9 * best, "seed {seed}: {got} {best}");
    }
    // the unit of the data changes nothing
    let small = (x.0.iter().map(|v| v * 1e-9).collect::<Vec<_>>(), 2);
    let first = (start.0.iter().map(|v| v * 1e-9).collect::<Vec<_>>(), 2);
    let scaled = centres(rows(&small), 3, Some(rows(&first)), 1, 0).unwrap();
    assert!(!got.is_empty() && scaled.len() == got.len(), "{scaled:?}");
    assert!(
        scaled.iter().zip(&got).all(|(a, b)| (a * 1e9 - b).abs() < 1e-9),
        "{scaled:?}"
    );
    // fewer different rows than clusters: no failure, the rows are their centres
    let twice = (vec![1.0, 1.0, 1.0, 2.0], 1);
    let mut got = centres(rows(&twice), 3, None, 1, 0).unwrap();
    got.sort_by(f64::total_cmp);
    assert_eq!((got[0], got[2]), (1.0, 2.0), "{got:?}");
}

fn run(body: &[&str]) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let src = format!(
        "definition D : LinearAlgebra, Analysis\n  {}\nmodel d ≔ D\n",
        body.join("\n  ")
    );
    ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmReference")
        .unwrap()
        .compile(&ir_of(&src), &request)?
        .execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
}

fn value<'a>(out: &'a Outputs, name: &str) -> &'a [f64] {
    &out.tensors
        .get(name)
        .unwrap_or_else(|| panic!("{name}: {:?}", out.tensors.keys()))
        .data
}

/// Written as in Language.md, with numbers that a hand can check.
#[test]
fn trees_and_centres_are_written_as_formulas() {
    let data = "let X = [1 5; 2 5; 3 5; 10 5; 11 5; 12 5]";
    let out = run(&[
        data,
        "let y = (1, 1, 1, 7, 7, 7)",
        "let c = (1, 1, 2, 3, 3, 3)",
        "let Z = [0 0; 6.4 0; 6.6 0; 2.4 9; 2.6 9]",
        "T ≔ tree(X, y; depth = 1)",
        "ŷ ≔ predict(T, Z)",
        "U ≔ tree(X, c; criterion = \"gini\")",
        "ĉ ≔ predict(U, Z)",
        "p ≔ predict_proba(U, Z)",
        "V ≔ tree(X, c; criterion = \"entropy\", depth = 1)",
        "q ≔ predict_proba(V, Z)",
        "F ≔ forest(X, y; trees = 5, seed = 3, max_features = 2)",
        "f ≔ predict(F, Z)",
        "μ ≔ kmeans(X; k = 2, start = [0 0; 9 9])",
        "g ≔ argmin(cdist(X, μ); dim = 2)",
        "e ≔ mean(predict(T, X) − y)",
    ])
    .unwrap();
    // one question: is the first column at most (3 + 10)/2; its rows are the second and the third of the table; it
    // takes 6 · 9 from the squares of y about their mean, 9 the variance of the six values
    assert_eq!(
        value(&out, "T"),
        [
            1.0, 1.0, 6.5, 2.0, 3.0, 54.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 7.0
        ]
    );
    assert_eq!(out.tensors["T"].shape, [3, 6]);
    assert_eq!(value(&out, "ŷ"), [1.0, 1.0, 7.0, 1.0, 1.0]);
    assert_eq!(value(&out, "ĉ"), [1.0, 2.0, 3.0, 1.0, 2.0]);
    assert_eq!(out.tensors["p"].shape, [5, 3]);
    assert_eq!(value(&out, "p")[3..9], [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        value(&out, "q")[..6],
        [2.0 / 3.0, 1.0 / 3.0, 0.0, 2.0 / 3.0, 1.0 / 3.0, 0.0]
    );
    assert!(value(&out, "f").iter().all(|v| (1.0..=7.0).contains(v)));
    assert_eq!(value(&out, "μ"), [2.0, 5.0, 11.0, 5.0]);
    assert_eq!(value(&out, "g"), [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
    assert_eq!(value(&out, "e"), [0.0]);
}

/// Boosting and importance written as in Language.md, with numbers that a hand can check: the mean 4, residuals ±3 whose
/// leaves are halved, then ±1.5; for two classes one step of Newton, −1.5 / (6 · ¼ / 2) = −2, halved.
#[test]
fn boosting_and_importance_are_written_as_formulas() {
    let out = run(&[
        "let X = [1 5; 2 5; 3 5; 10 5; 11 5; 12 5]",
        "let y = (1, 1, 1, 7, 7, 7)",
        "let c = (1, 1, 1, 2, 2, 2)",
        "let Z = [0 0; 6.4 0; 6.6 0]",
        "G ≔ boost(X, y; trees = 2, learning_rate = 0.5, depth = 1)",
        "ŷ ≔ predict(G, Z)",
        "w ≔ importance(G, X)",
        "H ≔ boost(X, c; loss = \"log_loss\", trees = 1, learning_rate = 0.5)",
        "ĉ ≔ predict(H, Z)",
        "p ≔ predict_proba(H, Z)",
        "T ≔ tree(X, y)",
        "v ≔ importance(T, X)",
    ])
    .unwrap();
    assert_eq!(out.tensors["G"].shape, [7, 7]);
    assert_eq!(
        value(&out, "G"),
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, //
            1.0, 1.0, 6.5, 3.0, 4.0, 54.0, 0.0, //
            1.0, 0.0, 0.0, 0.0, 0.0, -1.5, 0.0, //
            1.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, //
            2.0, 1.0, 6.5, 6.0, 7.0, 13.5, 0.0, //
            2.0, 0.0, 0.0, 0.0, 0.0, -0.75, 0.0, //
            2.0, 0.0, 0.0, 0.0, 0.0, 0.75, 0.0,
        ]
    );
    assert_eq!(value(&out, "ŷ"), [1.75, 1.75, 6.25]);
    assert_eq!(value(&out, "w"), [1.0, 0.0]);
    assert_eq!(value(&out, "v"), [1.0, 0.0]);
    assert_eq!(value(&out, "ĉ"), [1.0, 1.0, 2.0]);
    assert_eq!(out.tensors["p"].shape, [3, 2]);
    assert_eq!(out.tensors["w"].shape, [2]);
    let near = 1.0 / (1.0 + (-1.0f64).exp());
    let p = value(&out, "p");
    for (a, b) in p.iter().zip([near, 1.0 - near, near, 1.0 - near, 1.0 - near, near]) {
        assert!((a - b).abs() < 1e-15, "{p:?}");
    }
}

#[test]
fn what_cannot_be_learnt_is_an_error() {
    let refused = |body: &[&str], code: &str, part: &str| {
        let e = run(body).unwrap_err();
        assert_eq!(e.code, Some(code), "{e}");
        assert!(e.to_string().contains(part), "{e}");
    };
    let x = "let X = [1; 2; 3]";
    refused(
        &[x, "let y = (−1, 1, 1)", "T ≔ tree(X, y; criterion = \"gini\")"],
        "E014",
        "the class -1 is not a whole number from 1 to 3",
    );
    // from 0 the classes go to N − 1
    refused(
        &[x, "let y = (0, 1, 3)", "T ≔ tree(X, y; criterion = \"gini\")"],
        "E014",
        "the class 3 is not a whole number from 0 to 2",
    );
    refused(
        &[x, "let y = (1, 1.5, 1)", "T ≔ tree(X, y; criterion = \"gini\")"],
        "E014",
        "the class 1.5",
    );
    refused(
        &[x, "let y = (1, 2, 4)", "T ≔ tree(X, y; criterion = \"gini\")"],
        "E014",
        "the class 4",
    );
    refused(
        &[x, "let y = (1, 2, 3)", "p ≔ predict_proba(tree(X, y), X)"],
        "E014",
        "no probabilities",
    );
    refused(
        &[
            x,
            "let Z = [1 2]",
            "let y = (1, 2, 3)",
            "F ≔ forest(X, y; trees = 2, max_features = 2)",
        ],
        "E014",
        "max_features is 2",
    );
    refused(
        &[x, "let y = (1, 1, 1)", "G ≔ boost(X, y; loss = \"log_loss\")"],
        "E014",
        "two classes or more",
    );
    refused(
        &[x, "let y = (1, 3, 3)", "G ≔ boost(X, y; loss = \"log_loss\")"],
        "E014",
        "the class 2 has no rows",
    );
    refused(
        &[x, "let y = (1, 2, 3)", "G ≔ boost(X, y; learning_rate = 0)"],
        "E014",
        "the learning rate is 0",
    );
    refused(
        &[x, "let y = (1, 2, 3)", "p ≔ predict_proba(boost(X, y), X)"],
        "E014",
        "no probabilities",
    );
    refused(
        &[x, "let G = [0 0 0 0 0 0 2; 1 0 0 0 0 1 2]", "p ≔ predict(G, X)"],
        "E014",
        "the start is of the class 2",
    );
    refused(&[x, "let T = [1 1 0 1 1 0]", "p ≔ predict(T, X)"], "E014", "go round");
    refused(
        &[x, "let T = [1 1 0 2 5 0; 1 0 0 0 0 4]", "p ≔ predict(T, X)"],
        "E014",
        "goes to the row 5",
    );
    refused(
        &[x, "let T = [1 3 0 2 2 0; 1 0 0 0 0 4]", "p ≔ predict(T, X)"],
        "E014",
        "reads the column 3",
    );
}

/// Classes or numbers by the declared set of `y`, unless the criterion is written; the record says which.
#[test]
fn whole_numbers_are_classes() {
    let criterion = |y: &str, rest: &str| {
        let src = format!(
            "definition D : LinearAlgebra, Analysis\n  let X ∈ ℝ^{{6×2}}\n  let y ∈ {y}\n  T ≔ tree(X, y{rest})\nmodel d ≔ D\n"
        );
        let ir = ir_of(&src);
        let operands = &ir.entities["moqui.math.TransformationOperand"];
        let of: Vec<String> = operands
            .values()
            .filter_map(|o| o.get("operandEnumId").cloned())
            .collect();
        assert_eq!(of.len(), 1, "{of:?}");
        of[0].clone()
    };
    assert_eq!(criterion("ℤ^6", ""), "TcGini");
    assert_eq!(criterion("ℝ^6", ""), "TcSquaredError");
    assert_eq!(criterion("ℤ^6", "; criterion = \"squared_error\""), "TcSquaredError");
    assert_eq!(criterion("ℝ^6", "; criterion = \"entropy\""), "TcEntropy");
}

/// The classes of a `y` in 𝔹 are 0 and 1 for whoever writes and reads them (Language.md 8.4), by hand: three rows of
/// each, far apart, so that every tree, forest and boosting puts 0.5 and 2.6 with the first and 10.5 with the second.
#[test]
fn the_classes_of_a_boolean_are_zero_and_one() {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let src = "definition D : LinearAlgebra, Analysis
  let b ∈ 𝔹^6
  let X = [1 5; 2 5; 3 5; 10 5; 11 5; 12 5]
  let Z = [0.5 5; 2.6 5; 10.5 5]
  T ≔ tree(X, b)
  t ≔ predict(T, Z)
  p ≔ predict_proba(T, Z)
  F ≔ forest(X, b; trees = 5, seed = 3)
  f ≔ predict(F, Z)
  G ≔ boost(X, b; trees = 3, learning_rate = 0.5)
  g ≔ predict(G, Z)
  q ≔ predict_proba(G, Z)
model d ≔ D
";
    let mut inputs = Inputs::default();
    inputs.tensors.insert(
        "b".into(),
        math_engines::tensor::TensorData::new(vec![6], vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap(),
    );
    let out = ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmReference")
        .unwrap()
        .compile(&ir_of(src), &request)
        .unwrap()
        .execute(&inputs, &RunBudget::new(60, 1 << 30))
        .unwrap();
    for name in ["t", "f", "g"] {
        assert_eq!(value(&out, name), [0.0, 0.0, 1.0], "{name}");
    }
    // the columns of the probabilities are the classes 0 and 1, in order
    assert_eq!(value(&out, "p"), [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    let q = value(&out, "q");
    assert!(q[0] > 0.5 && q[2] > 0.5 && q[5] > 0.5, "{q:?}");
    // the leaves say that the classes count from 0, and a leaf's value is its class as written
    let tree = value(&out, "T");
    let leaves: Vec<&[f64]> = tree.chunks(COLUMNS + 2).filter(|r| r[1] == 0.0).collect();
    assert!(
        leaves.iter().all(|r| r[2] == -1.0 && (r[5] == 0.0 || r[5] == 1.0)),
        "{tree:?}"
    );
    // the classes 1 and 2 give the same tree, one more in its values and with the threshold 0 in its leaves
    let shifted = grow(
        rows(&(vec![1., 5., 2., 5., 3., 5., 10., 5., 11., 5., 12., 5.], 2)),
        &[1., 1., 1., 2., 2., 2.],
        "TcGini",
        FREE,
        None,
    )
    .unwrap()
    .1;
    for (a, b) in tree.chunks(COLUMNS + 2).zip(shifted.chunks(COLUMNS + 2)) {
        if a[1] == 0.0 {
            assert_eq!((a[2], a[5] + 1.0, &a[6..]), (b[2] - 1.0, b[5], &b[6..]));
        } else {
            assert_eq!(a, b);
        }
    }
    // a class of 𝔹 that is not 0 or 1 says so with the classes as written
    let e = grow(rows(&(vec![1., 2., 3.], 1)), &[0., 1., 5.], "TcGini", FREE, None).unwrap_err();
    assert!(
        e.to_string().contains("the class 5 is not a whole number from 0 to 2"),
        "{e}"
    );
}
