//! Hypothesis tests (Language.md 8.4) against scipy 1.18.1 (`test/fixtures/hypothesis`), and small cases by hand.
#![cfg(feature = "hypothesis")]

mod common;

use common::ir_of;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use serde_json::Value;
use std::path::Path;

fn oracle() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/fixtures/hypothesis/hypothesis.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        Value::String(s) => vec![if s == "inf" { f64::INFINITY } else { f64::NEG_INFINITY }],
        other => vec![other.as_f64().unwrap()],
    }
}

fn run(body: &str, out: &[&str]) -> Result<Outputs, MathError> {
    let text = format!("definition D : LinearAlgebra, Analysis\n  {body}\nmodel d ≔ D\n");
    let ir = ir_of(&text);
    let request = PlanRequest {
        model_id: Some("d".into()),
        outputs: out.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get("MmsmReference")
        .unwrap()
        .compile(&ir, &request)?
        .execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
}

fn value(body: &str) -> Vec<f64> {
    run(body, &["r"]).unwrap_or_else(|e| panic!("{body}: {e}")).tensors["r"]
        .data
        .clone()
}

/// The relative distance, that of a p-value far in the tail too.
fn near(what: &str, got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (a, b) in got.iter().zip(want) {
        let same = a == b || (a - b).abs() <= tolerance * b.abs().max(1e-300);
        assert!(same, "{what}: {got:?}, scipy {want:?}");
    }
}

fn vector(v: &Value) -> String {
    let items: Vec<String> = flat(v).iter().map(|x| format!("{x:?}")).collect();
    format!("({})", items.join(", "))
}

#[test]
fn the_tests_are_those_of_scipy() {
    let o = oracle();
    let v = |k: &str| vector(&o[k]);
    let mut wrong = Vec::new();
    let mut check = |body: String, key: &str, tolerance: f64| {
        let (got, want) = (value(&format!("r ≔ {body}")), flat(&o["results"][key]));
        let far = got.len() != want.len()
            || got
                .iter()
                .zip(&want)
                .any(|(a, b)| a != b && (a - b).abs() > tolerance * b.abs().max(1e-300));
        if far {
            wrong.push(format!("{key}: {got:?}, scipy {want:?}"));
        }
    };
    let (x, y, z, pair, far) = (v("x"), v("y"), v("z"), v("pair"), v("far"));
    let (tx, ty, tp, big, big2) = (v("tx"), v("ty"), v("tp"), v("big"), v("big2"));
    for a in ["two-sided", "less", "greater"] {
        let alt = format!("alternative = \"{a}\"");
        check(format!("t_test({x}; mean = 9.5, {alt})"), &format!("t_one_{a}"), 1e-10);
        check(format!("t_test({x}, {y}; {alt})"), &format!("t_equal_{a}"), 1e-10);
        check(
            format!("t_test({x}, {y}; equal_var = 0, level = 0.9, {alt})"),
            &format!("t_welch_{a}"),
            1e-10,
        );
        check(
            format!("t_test({x}, {pair}; paired = 1, {alt})"),
            &format!("t_pair_{a}"),
            1e-10,
        );
        check(format!("mann_whitney({x}, {y}; {alt})"), &format!("mw_{a}"), 1e-10);
        check(
            format!("mann_whitney({tx}, {ty}; {alt})"),
            &format!("mw_ties_{a}"),
            1e-10,
        );
        check(
            format!("mann_whitney({big}, {big2}; {alt})"),
            &format!("mw_big_{a}"),
            1e-10,
        );
        check(format!("wilcoxon({x}, {pair}; {alt})"), &format!("wx_{a}"), 1e-10);
        check(format!("wilcoxon({tx}, {tp}; {alt})"), &format!("wx_ties_{a}"), 1e-10);
        check(format!("ks_test({x}, {y}; {alt})"), &format!("ks_{a}"), 1e-10);
        check(format!("ks_test({big}, {big2}; {alt})"), &format!("ks_big_{a}"), 1e-9);
        check(
            format!("fisher_exact([8 2; 1 7]; {alt})"),
            &format!("fisher_{a}"),
            1e-10,
        );
    }
    check(format!("t_test({x}, {far})"), "t_far", 1e-9);
    check(format!("mann_whitney({x}, {far})"), "mw_far", 1e-9);
    check(format!("anova({x}, {y}, {z})"), "anova", 1e-10);
    check(format!("anova({x}, {far}, {z})"), "anova_far", 1e-9);
    check(format!("anova({x}, {y}, {z}; equal_var = 0)"), "anova_welch", 1e-10);
    check(format!("levene({x}, {y}, {z})"), "levene", 1e-10);
    check(format!("kruskal({x}, {y}, {z})"), "kruskal", 1e-10);
    check(format!("kruskal({tx}, {ty}, {tp})"), "kruskal_ties", 1e-10);
    check("chi2_test([12 5 9; 7 14 3])".into(), "chi2", 1e-10);
    check("chi2_test([8 2; 1 7])".into(), "chi2_yates", 1e-10);
    check("chi2_test([8 2; 1 7]; correction = 0)".into(), "chi2_plain", 1e-10);
    check("chi2_test([10 11; 11 11])".into(), "chi2_even", 1e-10);
    check(format!("chi2_test({}; expected = {})", v("o"), v("e")), "fit", 1e-10);
    check(format!("chi2_test({})", v("o")), "fit_equal", 1e-10);
    for (n, s) in [("x", &x), ("tx", &tx), ("big", &big)] {
        check(format!("shapiro({s})"), &format!("shapiro_{n}"), 1e-6);
        check(format!("jarque_bera({s})"), &format!("jb_{n}"), 1e-10);
    }
    check(format!("normal_test({big})"), "normal_big", 1e-10);
    check(format!("normal_test({y})"), "normal_y", 1e-10);
    check(format!("corr_test({x}, {pair})"), "pearson", 1e-10);
    check(
        format!("corr_test({x}, {pair}; method = \"spearman\")"),
        "spearman",
        1e-10,
    );
    check(
        format!("corr_test({tx}, {tp}; method = \"spearman\")"),
        "spearman_ties",
        1e-10,
    );
    check(
        format!("corr_test({x}, {pair}; method = \"kendall\")"),
        "kendall",
        1e-10,
    );
    check(
        format!("corr_test({tx}, {tp}; method = \"kendall\")"),
        "kendall_ties",
        1e-10,
    );
    check(format!("tukey({x}, {y}, {z})"), "tukey", 1e-6);
    let ps = v("ps");
    check(format!("p_adjust({ps})"), "holm", 1e-12);
    for m in ["bonferroni", "hochberg", "hommel", "fdr_bh", "fdr_by"] {
        check(format!("p_adjust({ps}; method = \"{m}\")"), m, 1e-12);
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_test_gives_its_results_a_name_each() {
    // by hand: x̄ = 2, ȳ = 4, both variances 1, t = −2 / √(1/3 + 1/3) = −√6, ν = 4
    let body = "let x = (1, 2, 3), y = (3, 4, 5)\n  t p ν ≔ t_test(x, y)\n  half ≔ p / 2\n  q ≔ t_test(x, y)";
    let out = run(body, &["t", "p", "ν", "half", "q"]).unwrap();
    let get = |k: &str| out.tensors[k].data[0];
    near("t", &[get("t"), get("ν")], &[-(6f64.sqrt()), 4.0], 1e-14);
    // F(t) of a Student with 4 degrees: 1/2 + u (3 − u²) / 4, u = t/√(4 + t²)
    let u = 6f64.sqrt() / 10f64.sqrt();
    near("p", &[get("p")], &[1.0 - u * (3.0 - u * u) / 2.0], 1e-13);
    assert_eq!(get("half"), get("p") / 2.0);
    assert_eq!(out.tensors["q"].shape, [5]);
    // the names are the results of the model, the vector behind them is not
    let all = run("let x = (1, 2, 3), y = (3, 4, 5)\n  t p ≔ t_test(x, y)", &[]).unwrap();
    let mut names: Vec<&String> = all.tensors.keys().collect();
    names.sort();
    assert_eq!(names, ["p", "t"]);
}

#[test]
fn one_column_with_its_groups_is_the_samples() {
    let apart = "(1, 2, 4), (3, 5, 9, 1), (2, 2.5)";
    let column = "(3, 1, 2, 2, 5, 4, 9, 2.5, 1); groups = (2, 1, 1, 3, 2, 1, 2, 3, 2)";
    for f in ["anova", "levene", "kruskal", "tukey"] {
        let (a, b) = (
            value(&format!("r ≔ {f}({apart})")),
            value(&format!("r ≔ {f}({column})")),
        );
        near(f, &a, &b, 1e-12);
    }
}

#[test]
fn the_unit_of_the_data_changes_no_test_of_shape() {
    let x = [2.0, 3.5, 3.0, 4.75, 5.0, 8.5, 6.0, 6.25, 7.0];
    let of = |f: &str, unit: f64| {
        let items: Vec<String> = x.iter().map(|v| format!("{:?}", v * unit)).collect();
        value(&format!("r ≔ {f}(({}))", items.join(", ")))
    };
    for f in ["shapiro", "jarque_bera", "normal_test"] {
        near(f, &of(f, 2f64.powi(-60)), &of(f, 1.0), 1e-9);
    }
}

#[test]
fn equal_values_are_no_panic() {
    let c = "(3, 3, 3, 3, 3, 3, 3, 3)";
    for f in ["shapiro", "jarque_bera", "normal_test", "t_test"] {
        value(&format!(
            "r ≔ {f}({c}{})",
            if f == "t_test" { "; mean = 3" } else { "" }
        ));
    }
    for f in [
        "t_test",
        "mann_whitney",
        "wilcoxon",
        "ks_test",
        "corr_test",
        "anova",
        "levene",
        "kruskal",
        "tukey",
    ] {
        let r = value(&format!("r ≔ {f}({c}, {c})"));
        assert!(
            r.iter().all(|v| !v.is_infinite()) || f == "anova" || f == "levene",
            "{f}: {r:?}"
        );
        value(&format!("r ≔ {f}({c}, (4, 4, 4, 4, 4, 4, 4, 4))"));
    }
    for f in ["t_test", "anova"] {
        value(&format!("r ≔ {f}({c}, {c}; equal_var = 0)"));
        value(&format!("r ≔ {f}({c}, (4, 4, 4, 4, 4, 4, 4, 4); equal_var = 0)"));
    }
    assert!(value(&format!("r ≔ shapiro({c})"))[1].is_nan());
}

#[test]
fn what_cannot_be_tested_is_an_error() {
    for (body, said) in [
        (
            "t_test(random(1; distribution = normal(0, 1), shape = (1)))",
            "a sample of 1 values, where the test takes at least 2",
        ),
        ("t_test((1, 2, 3), (1, 2); paired = 1)", "in pairs"),
        ("t_test((1, 2, 3); level = 1)", "not between 0 and 1"),
        ("anova((1, 2, 3); groups = (1, 1, 3))", "no value of the group 2"),
        (
            "anova((1, 2, 3); groups = (1, 1.5, 2))",
            "the group 1.5 is not a whole number",
        ),
        (
            "anova((1, 2, 3); groups = (0, 1, 2))",
            "the group 0 is not a whole number",
        ),
        ("chi2_test([1 2.5; 3 4])", "the count 2.5"),
        ("chi2_test([1 0; 3 0])", "only zeros"),
        ("chi2_test((1, 2, 3); expected = (1, 2, 4))", "sum to 7"),
        ("fisher_exact([1 −2; 3 4])", "the count -2"),
        ("shapiro((1, 2))", "at least 3"),
        ("normal_test((1, 2, 3, 4, 5, 6, 7))", "at least 8"),
        ("p_adjust((0.1, 1.2))", "the p-value 1.2"),
        ("ks_test((1, 2), (1, 1 / 0))", "not a finite number"),
    ] {
        let e = run(&format!("r ≔ {body}"), &["r"]).unwrap_err();
        assert_eq!(e.code.as_deref(), Some("E014"), "{body}: {e}");
        assert!(e.to_string().contains(said), "{body}: {e}");
    }
}
