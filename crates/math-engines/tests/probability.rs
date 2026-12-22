//! Distributions and random numbers (Language.md 8.4, M4). The distributions are compared with scipy 1.18.0
//! (`fixtures/distributions.txt`), the generator with ChaCha20 written again from its definition in Python.
#![cfg(feature = "probability")]

mod common;

use common::ir_of;
use math_engines::probability::{Draws, Kind, Law};
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

fn run_on(engine: &str, src: &str) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(src), &request)?
        .execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
}

fn model(lines: &[&str]) -> String {
    format!(
        "definition D : LinearAlgebra, Analysis\n  {}\nmodel d ≔ D\n",
        lines.join("\n  ")
    )
}

fn law(written: &str) -> Law<f64> {
    let (name, rest) = written.split_once('(').unwrap();
    let kind = Kind::of(match name {
        "normal" => "DkNormal",
        "lognormal" => "DkLognormal",
        "uniform" => "DkUniform",
        "exponential" => "DkExponential",
        "gamma" => "DkGamma",
        "weibull" => "DkWeibull",
        "beta" => "DkBeta",
        "chi_squared" => "DkChiSquared",
        "student" => "DkStudent",
        "fisher" => "DkFisher",
        "binomial" => "DkBinomial",
        "poisson" => "DkPoisson",
        "uniform_integer" => "DkUniformInteger",
        other => panic!("{other}"),
    })
    .unwrap();
    let parameters: Vec<f64> = rest
        .trim_end_matches(')')
        .split(',')
        .map(|p| p.parse().unwrap())
        .collect();
    Law::new(kind, &parameters).unwrap()
}

#[test]
fn every_distribution_in_both_tails() {
    let text = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/distributions.txt"))
        .unwrap();
    let near = |got: f64, want: f64, tolerance: f64| {
        got == want || want.is_nan() || (got - want).abs() <= tolerance * want.abs() || want.abs() < 1e-300
    };
    let (mut wrong, mut lines) = (Vec::new(), 0);
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        lines += 1;
        let words: Vec<&str> = line.split(' ').collect();
        let number = |i: usize| words[i].parse::<f64>().unwrap();
        if words[0] == "i" {
            let (l, p) = (law(words[1]), number(2));
            for (upper, want) in [(false, number(3)), (true, number(4))] {
                let got = l.inverse(&p, upper).unwrap();
                if !near(got, want, 1e-9) && (got - want).abs() > 1e-12 {
                    wrong.push(format!("{line}\n    inverse, upper {upper}: {got:e}"));
                }
            }
            continue;
        }
        let (l, x) = (law(words[0]), number(1));
        for (what, got, want) in [
            ("density", l.density(&x, false).unwrap(), number(2)),
            ("its logarithm", l.density(&x, true).unwrap(), number(3)),
            ("lower", l.cumulative(&x, false).unwrap(), number(4)),
            ("upper", l.cumulative(&x, true).unwrap(), number(5)),
        ] {
            // the error of a logarithm is that of its density
            let log = what == "its logarithm" && (got - want).abs() <= 1e-9;
            if !near(got, want, 1e-9) && !log {
                wrong.push(format!("{line}\n    {what}: {got:e}"));
            }
        }
    }
    assert!(
        lines > 250 && wrong.is_empty(),
        "{} of {lines}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn the_figures_of_the_plan_and_the_ends() {
    let out = run_on(
        "MmsmFaer",
        &model(&[
            "half ≔ cdf(0; distribution = normal(0, 1))",
            "z ≔ icdf(0.975; distribution = normal(0, 1))",
            "far ≔ cdf(10; distribution = normal(0, 1), upper = 1)",
            "least ≔ icdf(0; distribution = normal(0, 1))",
            "most ≔ icdf(0; distribution = gamma(2, 3), upper = 1)",
            "below ≔ cdf(−1; distribution = gamma(2, 3))",
            "above ≔ cdf(2; distribution = beta(2, 3))",
            "none ≔ pdf(0.5; distribution = poisson(3))",
            "v ≔ cdf((0, 1, 2); distribution = normal((0, 1, 2), 5))",
            "w ≔ pdf(0; distribution = exponential((1, 2)))",
        ]),
    )
    .unwrap();
    let one = |n: &str| out.tensors[n].data[0];
    assert_eq!(one("half"), 0.5);
    assert!((one("z") - 1.959963984540054).abs() < 1e-15, "{}", one("z"));
    assert!(
        (one("far") / 7.619853024160527e-24 - 1.0).abs() < 1e-12,
        "{:e}",
        one("far")
    );
    assert_eq!((one("least"), one("most")), (f64::NEG_INFINITY, f64::INFINITY));
    assert_eq!((one("below"), one("above"), one("none")), (0.0, 1.0, 0.0));
    assert_eq!(out.tensors["v"].data, [0.5; 3]);
    assert_eq!(
        (&out.tensors["w"].shape, &out.tensors["w"].data),
        (&vec![2], &vec![1.0, 2.0])
    );
}

#[test]
fn the_inverse_gives_back_its_probability() {
    for written in [
        "normal(2,3)",
        "student(2.5)",
        "fisher(3,7)",
        "beta(0.4,0.6)",
        "gamma(0.2,5)",
        "chi_squared(900)",
    ] {
        let l = law(written);
        for p in [1e-50, 1e-9, 0.02, 0.4999, 0.5, 0.7] {
            for upper in [false, true] {
                let x = l.inverse(&p, upper).unwrap();
                if 1.0 - x < 1e-9 && written.starts_with("beta") {
                    // the numbers next to 1 are too far apart for these digits
                    continue;
                }
                let back = l.cumulative(&x, upper).unwrap();
                assert!(
                    (back / p - 1.0).abs() < 1e-11,
                    "{written} {p:e} {upper}: {x:e} gives {back:e}"
                );
            }
        }
    }
}

#[test]
fn a_distribution_that_is_not_one_is_refused() {
    for (line, code) in [
        ("cdf(0; distribution = normal(0, 0))", "E014"),
        ("pdf(0; distribution = student(−1))", "E014"),
        ("cdf(0; distribution = uniform(2, 2))", "E014"),
        ("cdf(0; distribution = binomial(2.5, 0.5))", "E014"),
        ("cdf(0; distribution = binomial(2, 1.5))", "E014"),
        ("cdf(0; distribution = normal((1, 2), (1, −1)))", "E014"),
        ("icdf(1.5; distribution = normal(0, 1))", "E014"),
        ("random(1.5; distribution = normal(0, 1))", "E014"),
        ("random(1; distribution = normal(0, 1), stream = −1)", "E014"),
        ("random(1; distribution = normal((1, 2, 3), 1), shape = 2)", "E014"),
    ] {
        let e = run_on("MmsmReference", &model(&[&format!("r ≔ {line}")])).unwrap_err();
        assert_eq!(e.code, Some(code), "{line}: {e:?}");
    }
    let e = run_on("MmsmClarabel", &model(&["r ≔ cdf(0; distribution = normal(0, 1))"])).unwrap_err();
    assert_eq!(e.code, Some("E013"), "{e:?}");
}

/// The numbers of ChaCha20 with the key (42, 0, 0, 0) by its definition: a library that changes them fails here.
#[test]
fn the_numbers_of_a_seed() {
    let uniform = law("uniform(0,1)");
    let draw = |seed, stream, n| {
        let mut d = Draws::new(seed, stream);
        (0..n).map(|_| d.draw(&uniform).unwrap()).collect::<Vec<f64>>()
    };
    let want = [
        0.4175268600582933,
        0.7067184060256698,
        0.7013200069324483,
        0.15000394847416665,
        0.8469400073302089,
        0.37515308593929975,
        0.1590213829061089,
        0.7560220467090283,
        0.9769321786762626,
        0.35985318314853787,
    ];
    assert_eq!(draw(42, 0, 10), want);
    assert_eq!(
        draw(42, 7, 3),
        [0.7073348495643987, 0.17753967422936434, 0.7494896159878336]
    );
    assert_eq!(draw(1 << 53, (1 << 40) + 1, 2), [0.8591951240444093, 0.866026342350035]);
}

/// The same numbers again, from another engine, and in any order of the operations; the run says what drew them.
#[test]
fn a_run_is_played_again_whatever_the_order() {
    let lines = [
        "a ≔ random(7; distribution = normal(0, 1), shape = (2, 3), stream = 1)",
        "b ≔ random(7; distribution = gamma(2, 1), shape = 4, stream = 2)",
        "c ≔ random(7; distribution = binomial(20, 0.3), shape = 4, stream = 3)",
    ];
    let first = run_on("MmsmReference", &model(&lines)).unwrap();
    let again = run_on("MmsmFaer", &model(&lines)).unwrap();
    let turned = run_on("MmsmReference", &model(&[lines[2], lines[0], lines[1]])).unwrap();
    let alone = run_on("MmsmReference", &model(&[lines[1]])).unwrap();
    for n in ["a", "b", "c"] {
        assert_eq!(first.tensors[n], again.tensors[n]);
        assert_eq!(first.tensors[n], turned.tensors[n]);
    }
    assert_eq!(first.tensors["b"], alone.tensors["b"]);
    assert_eq!(first.tensors["a"].shape, [2, 3]);
    let note = first.messages.iter().find(|m| m.starts_with("random numbers")).unwrap();
    assert!(
        note.contains("ChaCha20 (rand_chacha 0.9), draws of rand_distr 0.5"),
        "{note}"
    );
    assert!(
        note.contains("seed 7 stream 1") && note.contains("seed 7 stream 3"),
        "{note}"
    );

    let twice = model(&[lines[0], "d ≔ random(7; distribution = uniform(0, 1), stream = 1)"]);
    let e = run_on("MmsmReference", &twice).unwrap_err();
    assert_eq!(e.code, Some("E014"), "{e:?}");
    assert!(e.message.contains("the same numbers"), "{e:?}");
}

/// Without `shape`, a draw for each element of the parameters: a certain and an impossible event by hand, and for equal
/// parameters the draws of the same `shape`.
#[test]
fn draws_for_each_element_of_the_parameters() {
    let out = run_on(
        "MmsmReference",
        &model(&[
            "a ≔ random(7; distribution = binomial(1, (1, 0, 1, 1, 0)))",
            "b ≔ random(7; distribution = normal((0, 0, 0), 1), stream = 1)",
            "m ≔ unsqueeze((0, 1000); dim = 2)",
            "c ≔ random(7; distribution = normal(m, (1, 1, 1)), stream = 2)",
            "d ≔ random(7; distribution = normal(0, 1), stream = 3)",
        ]),
    )
    .unwrap();
    assert_eq!(out.tensors["a"].data, [1.0, 0.0, 1.0, 1.0, 0.0]);
    let alone = run_on(
        "MmsmFaer",
        &model(&["b ≔ random(7; distribution = normal(0, 1), shape = 3, stream = 1)"]),
    )
    .unwrap();
    assert_eq!(out.tensors["b"], alone.tensors["b"]);
    assert!(out.tensors["d"].shape.is_empty());
    let c = &out.tensors["c"];
    assert_eq!(c.shape, [2, 3]);
    assert!(
        c.data[..3].iter().all(|x| x.abs() < 10.0) && c.data[3..].iter().all(|x| (x - 1000.0).abs() < 10.0),
        "{c:?}"
    );
}

/// A statistical check, apart from the exact ones: 40 000 draws of each distribution, by the distance of Kolmogorov
/// between their frequencies and the `cdf`. Its limit 1.95 / √N is passed once in a thousand by true draws; the seed is
/// fixed, so the answer is too.
#[test]
fn the_draws_follow_their_distribution() {
    const N: usize = 40_000;
    for (stream, written) in [
        "normal(1.5,2)",
        "lognormal(0.2,0.7)",
        "uniform(-1,3)",
        "exponential(2.5)",
        "gamma(2.5,0.5)",
        "weibull(1.7,2)",
        "beta(2.5,4)",
        "chi_squared(7)",
        "student(3)",
        "fisher(4,11)",
        "binomial(40,0.3)",
        "poisson(6.5)",
        "uniform_integer(2,9)",
    ]
    .iter()
    .enumerate()
    {
        let (l, mut d) = (law(written), Draws::new(2026, stream as u64));
        let mut x: Vec<f64> = (0..N).map(|_| d.draw(&l).unwrap()).collect();
        x.sort_by(f64::total_cmp);
        let mut distance = 0.0f64;
        for i in 0..N {
            // the last of equal draws: the frequency up to there
            if i + 1 < N && x[i + 1] == x[i] {
                continue;
            }
            distance = distance.max(((i + 1) as f64 / N as f64 - l.cumulative(&x[i], false).unwrap()).abs());
        }
        assert!(distance < 1.95 / (N as f64).sqrt(), "{written}: {distance}");
    }
}

/// The derivatives by x and by the parameters through argmin: a likelihood and a chance constraint with known answers.
#[test]
fn argmin_through_distributions() {
    for (objective, start, want) in [
        // the mean of the observations is the most likely one
        ("−sum(pdf((1, 2, 6); distribution = normal(x, 1.5), log = 1))", 1.0, 3.0),
        // the rate: 1 over the mean; e^x stays in its range at every step
        (
            "−sum(pdf((1, 2, 6); distribution = exponential(e^{x}), log = 1))",
            0.0,
            -(3f64.ln()),
        ),
        (
            "−sum(pdf((1, 2, 6); distribution = poisson(e^{x}), log = 1))",
            0.5,
            3f64.ln(),
        ),
        (
            "(cdf(x; distribution = normal(1, 2)) − 0.975)²",
            3.0,
            1.0 + 2.0 * 1.959963984540054,
        ),
        (
            "(cdf(1; distribution = weibull(2, e^{x}), upper = 1) − 0.5)²",
            0.3,
            -0.5 * std::f64::consts::LN_2.ln(),
        ),
        // the mode of a gamma: (k − 1) θ
        ("−pdf(x; distribution = gamma(3, 2), log = 1)", 2.0, 4.0),
        // the mean of draws that stay the same, moved by μ
        (
            "(mean(random(5; distribution = normal(x, 1), shape = 9)) − mean(random(5; distribution = normal(0, 1), shape = 9, stream = 1)))²",
            0.0,
            f64::NAN,
        ),
    ] {
        let src = format!(
            "definition Fit : Nlp, Optimisation\n\n  min_{{x ∈ ℝ}}  {objective}\n\nmodel fit ≔ Fit solved by QuasiNewton\n  starting from x = {start}\n"
        );
        let out = run_on("MmsmArgmin", &src).unwrap_or_else(|e| panic!("{objective}: {e:?}"));
        let x = out.tensors["x"].data[0];
        match want.is_nan() {
            true => assert!(out.tensors["objective"].data[0] < 1e-12, "{:?}", out.tensors),
            false => assert!((x - want).abs() < 2e-4, "{objective}: {x}"),
        }
    }
    let src = "definition Fit : Nlp, Optimisation\n\n  min_{x ∈ ℝ}  (cdf(x; distribution = student(4)) − 0.9)²\n\nmodel fit ≔ Fit solved by QuasiNewton\n  starting from x = 1\n";
    let e = run_on("MmsmArgmin", src).unwrap_err();
    assert_eq!(e.code, Some("E014"), "{e:?}");
}

/// The models of `test/fixtures/statistics`, against scipy; the bootstrap against numpy on the numbers of ChaCha20
/// computed apart.
#[test]
fn tests_of_hypotheses() {
    let component = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let src = std::fs::read_to_string(component.join("test/fixtures/statistics/tests.math")).unwrap();
    let seed = SeedVocabulary::load_from_component_dir(&component).unwrap();
    let ir = ir_of(&src);
    let run = |name: &str, given: &[(&str, &[usize], &[f64])]| {
        let request = PlanRequest {
            model_id: Some(name.into()),
            defaults: seed.parameter_defaults(),
            choices: seed.parameter_choices(),
            ..Default::default()
        };
        let mut inputs = Inputs::default();
        for (n, shape, data) in given {
            let t = math_engines::tensor::TensorData::new(shape.to_vec(), data.to_vec()).unwrap();
            inputs.tensors.insert(n.to_string(), t);
        }
        let registry = ProviderRegistry::with_builtin_pure_rust();
        let mut plan = registry.get("MmsmReference").unwrap().compile(&ir, &request).unwrap();
        plan.execute(&inputs, &RunBudget::new(60, 1 << 30))
            .unwrap_or_else(|e| panic!("{name}: {e:?}"))
    };
    let check = |out: &Outputs, want: &[(&str, f64)]| {
        for (n, w) in want {
            let got = out.tensors[*n].data[0];
            assert!((got / w - 1.0).abs() < 1e-11, "{n}: {got} ≠ {w}");
        }
    };
    let x: (&str, &[usize], &[f64]) = ("x", &[8], &[5.1, 4.9, 6.2, 5.8, 6.0, 5.5, 5.3, 6.7]);
    let out = run("welch_test", &[x, ("y", &[6], &[4.1, 5.0, 4.4, 4.8, 3.9, 4.6])]);
    check(
        &out,
        &[
            ("t", 4.469054490247127),
            ("ν", 11.965258360944983),
            ("p", 0.0007723428727106803),
        ],
    );
    let out = run("mean_interval", &[x, ("α", &[], &[0.05])]);
    check(&out, &[("low", 5.183034180847863), ("high", 6.191965819152137)]);
    let out = run(
        "chi_square_test",
        &[("O", &[2, 3], &[12.0, 30.0, 18.0, 25.0, 20.0, 15.0])],
    );
    check(&out, &[("χ", 6.84029484029484), ("p", 0.03270761282248593)]);
    let g = [
        6.0, 8.0, 4.0, 5.0, 3.0, 8.0, 12.0, 9.0, 11.0, 0.0, 13.0, 9.0, 11.0, 8.0, 7.0,
    ];
    let mut w = [1.0; 15];
    w[9] = 0.0;
    let out = run("analysis_of_variance", &[("G", &[3, 5], &g), ("W", &[3, 5], &w)]);
    check(&out, &[("F", 7.758928571428567), ("p", 0.00791039958243351)]);
    let out = run("bootstrap_median", &[x, ("seed", &[], &[2026.0])]);
    check(&out, &[("low", 5.1), ("high", 6.2)]);
}
