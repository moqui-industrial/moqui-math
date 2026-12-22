//! Statistics of observations (Language.md 8.4, M4), against numpy 2.5.1 and scipy 1.18.0 or by hand.

mod common;

use common::ir_of;
use math_engines::eval::{Dual, Tens};
use math_engines::statistics::{self, Quantile, Statistic};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::Path;

fn run_on(engine: &str, src: &str, inputs: Inputs) -> Result<Outputs, MathError> {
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
        .execute(&inputs, &RunBudget::new(60, 1 << 30))
}

fn inputs(items: &[(&str, &[usize], &[f64])]) -> Inputs {
    let mut out = Inputs::default();
    for (name, shape, data) in items {
        out.tensors.insert(
            name.to_string(),
            TensorData::new(shape.to_vec(), data.to_vec()).unwrap(),
        );
    }
    out
}

/// Each result on the reference executor and on faer, the engine of a model without `solved by`.
fn gives(src: &str, given: &[(&str, &[usize], &[f64])], expected: &[(&str, &[usize], &[f64])]) {
    for engine in ["MmsmReference", "MmsmFaer"] {
        let out = run_on(engine, src, inputs(given)).unwrap_or_else(|e| panic!("{engine}: {e:?}"));
        for (name, shape, want) in expected {
            let got = &out.tensors[*name];
            let same = |g: &f64, w: &f64| g.is_nan() && w.is_nan() || (g - w).abs() <= 1e-13 * w.abs().max(1.0);
            assert!(
                got.shape == *shape && got.data.iter().zip(*want).all(|(g, w)| same(g, w)),
                "{engine} {name}: {got:?} ≠ {shape:?} {want:?}"
            );
        }
    }
}

const X: &[f64] = &[2.0, 9.0, 4.0, 4.0, 7.0, 1.0, 12.0, 5.0];
const W: &[f64] = &[1.0, 0.0, 2.0, 3.0, 1.0, 1.0, 2.0, 1.0];
/// One observation per row.
const M: &[f64] = &[
    1.0, 2.0, 7.0, 2.0, 1.0, 3.0, 4.0, 5.0, 5.0, 3.0, 9.0, 1.0, 6.0, 7.0, 0.0,
];
const NAN: f64 = f64::NAN;

/// The figures of the plan: 1, 2, 3, 4.
#[test]
fn one_to_four() {
    gives(
        "definition D : LinearAlgebra, Analysis
  let x ∈ ℝ^4
  let one ∈ ℝ^4
  m ≔ mean(x)
  s ≔ var(x)
  p ≔ var(x; correction = 0)
  mw ≔ mean(x; weights = one)
  sw ≔ var(x; weights = one)
  pw ≔ var(x; weights = one, correction = 0)
  q ≔ median(x)
model d ≔ D
",
        &[("x", &[4], &[1.0, 2.0, 3.0, 4.0]), ("one", &[4], &[1.0; 4])],
        &[
            ("m", &[], &[2.5]),
            ("s", &[], &[5.0 / 3.0]),
            ("p", &[], &[1.25]),
            ("mw", &[], &[2.5]),
            ("sw", &[], &[5.0 / 3.0]),
            ("pw", &[], &[1.25]),
            ("q", &[], &[2.5]),
        ],
    );
}

#[test]
fn quantiles_by_every_convention() {
    let parts = [0.0, 0.1, 0.35, 0.5, 0.9, 1.0];
    let cases: &[(&str, [f64; 6])] = &[
        ("linear", [1.0, 1.7, 4.0, 4.5, 9.9, 12.0]),
        ("hazen", [1.0, 1.3, 4.0, 4.5, 11.1, 12.0]),
        ("weibull", [1.0, 1.0, 4.0, 4.5, 12.0, 12.0]),
        ("median_unbiased", [1.0, 7.0 / 6.0, 4.0, 4.5, 11.5, 12.0]),
        ("lower", [1.0, 1.0, 4.0, 4.0, 9.0, 12.0]),
        ("higher", [1.0, 2.0, 4.0, 5.0, 12.0, 12.0]),
        ("midpoint", [1.0, 1.5, 4.0, 4.5, 10.5, 12.0]),
        ("inverted_cdf", [1.0, 1.0, 4.0, 4.0, 12.0, 12.0]),
    ];
    for (method, want) in cases {
        for (p, want) in parts.iter().zip(want) {
            gives(
                &format!(
                    "definition D : LinearAlgebra, Analysis\n  let x ∈ ℝ^8\n  q ≔ quantile(x; q = {p}, method = \"{method}\")\nmodel d ≔ D\n"
                ),
                &[("x", &[8], X)],
                &[("q", &[], &[*want])],
            );
        }
    }
    // 100 · 0.07 is 7.000000000000001: the 7th observation, not the 8th
    let hundred: Vec<f64> = (1..=100).map(f64::from).collect();
    let x = Tens {
        shape: vec![100],
        data: hundred,
    };
    let what = Statistic::Quantile {
        p: 0.07,
        how: Quantile::InvertedCdf,
    };
    assert_eq!(statistics::reduce(&x, None, None, false, what).unwrap().data, [7.0]);
}

#[test]
fn weights_moments_and_axes() {
    gives(
        "definition D : LinearAlgebra, Analysis
  let x, w ∈ ℝ^8
  let M ∈ ℝ^{5×3}
  let v ∈ ℝ^5
  mw ≔ mean(x; weights = w)
  vw ≔ var(x; weights = w)
  v0 ≔ var(x; weights = w, correction = 0)
  q5 ≔ median(x; weights = w)
  q3 ≔ quantile(x; q = 0.3, weights = w)
  m1 ≔ moment(x; order = 1)
  m3 ≔ moment(x; order = 3)
  sk ≔ moment(x; order = 3, standardized = 1)
  ku ≔ moment(x; order = 4, standardized = 1)
  sw ≔ moment(x; order = 3, standardized = 1, weights = w)
  mr ≔ mean(M; weights = v, dim = 1)
  vr ≔ var(M; weights = v, dim = 1)
  qc ≔ median(M; dim = 2, keepdim = 1)
model d ≔ D
",
        &[
            ("x", &[8], X),
            ("w", &[8], W),
            ("M", &[5, 3], M),
            ("v", &[5], &[1.0, 2.0, 1.0, 3.0, 1.0]),
        ],
        &[
            ("mw", &[], &[5.363636363636363]),
            ("vw", &[], &[13.054545454545455]),
            ("v0", &[], &[11.867768595041321]),
            ("q5", &[], &[4.0]),
            ("q3", &[], &[4.0]),
            ("m1", &[], &[0.0]),
            ("m3", &[], &[22.5]),
            ("sk", &[], &[0.5586318823323622]),
            ("ku", &[], &[2.2729741964689905]),
            ("sw", &[], &[1.0118597533696163]),
            ("mr", &[3], &[3.0, 5.375, 2.625]),
            ("vr", &[3], &[2.2857142857142856, 13.125, 5.696428571428571]),
            ("qc", &[5, 1], &[2.0, 2.0, 5.0, 3.0, 6.0]),
        ],
    );
}

#[test]
fn covariance_and_correlation() {
    gives(
        "definition D : LinearAlgebra, Analysis
  let M ∈ ℝ^{5×3}
  let v ∈ ℝ^5
  C ≔ cov(M)
  C₀ ≔ cov(M; correction = 0)
  Cw ≔ cov(M; weights = v)
  Ct ≔ cov(Mᵀ; dim = 2)
  R ≔ corr(M)
  Cr ≔ cov(M; dim = 2)
model d ≔ D
",
        &[("M", &[5, 3], M), ("v", &[5], &[1.0, 2.0, 1.0, 3.0, 1.0])],
        &[
            ("C", &[3, 3], &[3.7, 4.05, -3.8, 4.05, 11.2, -6.45, -3.8, -6.45, 8.2]),
            (
                "C₀",
                &[3, 3],
                &[2.96, 3.24, -3.04, 3.24, 8.96, -5.16, -3.04, -5.16, 6.56],
            ),
            (
                "Cw",
                &[3, 3],
                &[
                    2.2857142857142856,
                    2.857142857142857,
                    -2.142857142857143,
                    2.857142857142857,
                    13.125,
                    -5.839285714285714,
                    -2.142857142857143,
                    -5.839285714285714,
                    5.696428571428571,
                ],
            ),
            ("Ct", &[3, 3], &[3.7, 4.05, -3.8, 4.05, 11.2, -6.45, -3.8, -6.45, 8.2]),
            (
                "R",
                &[3, 3],
                &[
                    1.0,
                    0.6291368880762149,
                    -0.6898835800250173,
                    0.6291368880762149,
                    1.0,
                    -0.6730444960983064,
                    -0.6898835800250173,
                    -0.6730444960983064,
                    1.0,
                ],
            ),
            (
                "Cr",
                &[5, 5],
                &[
                    31.0 / 3.0,
                    2.5,
                    7.0 / 6.0,
                    -23.0 / 3.0,
                    -35.0 / 3.0,
                    2.5,
                    1.0,
                    0.0,
                    -4.0,
                    -3.5,
                    7.0 / 6.0,
                    0.0,
                    1.0 / 3.0,
                    2.0 / 3.0,
                    -5.0 / 6.0,
                    -23.0 / 3.0,
                    -4.0,
                    2.0 / 3.0,
                    52.0 / 3.0,
                    37.0 / 3.0,
                    -35.0 / 3.0,
                    -3.5,
                    -5.0 / 6.0,
                    37.0 / 3.0,
                    43.0 / 3.0,
                ],
            ),
        ],
    );
}

/// A model with a decomposition and no outputs asked: its factors, not the pair that has no value.
#[test]
fn the_factors_are_outputs_when_none_is_asked() {
    let src = "definition D : LinearAlgebra, Analysis\n  let M ∈ ℝ^{5×3}\n  Λ V ≔ eigh(cov(M))\nmodel d ≔ D\n";
    let out = run_on("MmsmFaer", src, inputs(&[("M", &[5, 3], M)])).unwrap();
    let mut names: Vec<&String> = out.tensors.keys().collect();
    names.sort();
    assert_eq!(names, ["V", "Λ"]);
    // the trace of the covariance
    let values = &out.tensors["Λ"].data;
    assert!((values[0] + values[4] + values[8] - 23.1).abs() < 1e-12, "{values:?}");
}

#[test]
fn histograms_and_windows() {
    gives(
        "definition D : LinearAlgebra, Analysis
  let x, w ∈ ℝ^8
  let M ∈ ℝ^{5×3}
  h ≔ histogram(x; edges = (1, 4, 5, 12))
  hw ≔ histogram(x; edges = (1, 4, 5, 12), weights = w)
  hd ≔ histogram(x; edges = (2, 4, 5, 10), density = 1)
  W ≔ windows(M; length = 2, step = 3, dim = 1)
  a ≔ mean(windows(x; length = 3, step = 2); dim = −1)
model d ≔ D
",
        &[("x", &[8], X), ("w", &[8], W), ("M", &[5, 3], M)],
        &[
            ("h", &[3], &[2.0, 2.0, 4.0]),
            ("hw", &[3], &[2.0, 5.0, 4.0]),
            ("hd", &[3], &[1.0 / 12.0, 1.0 / 3.0, 0.1]),
            (
                "W",
                &[2, 3, 2],
                &[1.0, 2.0, 2.0, 1.0, 7.0, 3.0, 3.0, 6.0, 9.0, 7.0, 1.0, 0.0],
            ),
            ("a", &[3], &[5.0, 5.0, 20.0 / 3.0]),
        ],
    );
}

/// A constant, one observation, none, a value that is not a number: not a number where there is no value, the others
/// untouched.
#[test]
fn constants_single_and_missing_values() {
    let src = "definition D : LinearAlgebra, Analysis
  let c, x, w, o ∈ ℝ^3
  let s ∈ ℝ^1
  vc ≔ var(c)
  vw ≔ var(c; weights = w)
  sc ≔ moment(c; order = 3, standardized = 1)
  m1 ≔ mean(s; weights = s)
  v1 ≔ var(s)
  v2 ≔ var(s; weights = s)
  vp ≔ var(s; correction = 0)
  m0 ≔ mean(c; weights = o)
  q0 ≔ median(c; weights = o)
  mx ≔ mean(x)
  mk ≔ mean(x; weights = 𝟙(¬isnan(x)))
  vk ≔ var(x; weights = 𝟙(¬isnan(x)))
  qx ≔ median(x)
  qk ≔ median(x; weights = 𝟙(¬isnan(x)))
  hk ≔ histogram(x; edges = (0, 3, 9), weights = 𝟙(¬isnan(x)))
  hi ≔ max(x)
  lo ≔ min(x)
  l2 ≔ min(x, 2)
  at ≔ argmax(x)
  up ≔ sort(x)
model d ≔ D
";
    for nan in [NAN, -NAN] {
        gives(
            src,
            &[
                ("c", &[3], &[0.1, 0.1, 0.1]),
                ("x", &[3], &[5.0, nan, 1.0]),
                ("w", &[3], &[1.0, 2.0, 1.0]),
                ("o", &[3], &[0.0; 3]),
                ("s", &[1], &[1.0]),
            ],
            &[
                ("vc", &[], &[0.0]),
                ("vw", &[], &[0.0]),
                ("sc", &[], &[NAN]),
                ("m1", &[], &[1.0]),
                ("v1", &[], &[NAN]),
                ("v2", &[], &[NAN]),
                ("vp", &[], &[0.0]),
                ("m0", &[], &[NAN]),
                ("q0", &[], &[NAN]),
                ("mx", &[], &[NAN]),
                ("mk", &[], &[3.0]),
                ("vk", &[], &[8.0]),
                ("qx", &[], &[NAN]),
                ("qk", &[], &[3.0]),
                ("hk", &[2], &[1.0, 1.0]),
                ("hi", &[], &[NAN]),
                ("lo", &[], &[NAN]),
                ("l2", &[], &[NAN]),
                ("at", &[], &[2.0]),
                ("up", &[3], &[1.0, 5.0, NAN]),
            ],
        );
    }
    // an observation of weight 0 goes whole, the others keep their variables
    let x = Tens {
        shape: vec![4, 2],
        data: vec![1.0, 2.0, NAN, 50.0, 3.0, 6.0, 5.0, 4.0],
    };
    let w = Tens {
        shape: vec![4],
        data: vec![1.0, 0.0, 1.0, 1.0],
    };
    assert_eq!(
        statistics::covariance(&x, Some(&w), 0, Some(1.0)).unwrap().data,
        [4.0, 2.0, 2.0, 4.0]
    );
    let all = statistics::covariance(&x, None, 0, Some(0.0)).unwrap().data;
    assert!(all[..3].iter().all(|c| c.is_nan()) && all[3].is_finite(), "{all:?}");
}

#[test]
fn what_does_not_fit_is_refused() {
    let one = |line: &str, given: &[(&str, &[usize], &[f64])]| {
        let src = format!("definition D : LinearAlgebra, Analysis\n  let x, w ∈ ℝ^3\n  r ≔ {line}\nmodel d ≔ D\n");
        run_on("MmsmReference", &src, inputs(given)).unwrap_err()
    };
    let x: (&str, &[usize], &[f64]) = ("x", &[3], &[1.0, NAN, 2.0]);
    for (line, w) in [
        ("mean(x; weights = w)", [1.0, -1.0, 1.0]),
        ("var(x; weights = w)", [1.0, f64::INFINITY, 1.0]),
        ("median(x; weights = w)", [0.5, 1.0, 1.0]),
        ("histogram(x; edges = (0, 1), weights = w)", [1.0, 1.0, 1.0]),
        ("histogram(x; edges = w)", [0.0, 2.0, 2.0]),
    ] {
        let e = one(line, &[x, ("w", &[3], &w)]);
        assert_eq!(e.code, Some("E014"), "{line}: {e:?}");
    }
    // the engines without these operations say so
    for engine in ["MmsmClarabel", "MmsmPumpkin"] {
        let src = "definition D : LinearAlgebra, Analysis\n  let x, w ∈ ℝ^3\n  r ≔ mean(x; weights = w)\nmodel d ≔ D\n";
        let e = run_on(engine, src, inputs(&[x, ("w", &[3], &[1.0; 3])])).unwrap_err();
        assert_eq!(e.code, Some("E013"), "{e:?}");
    }
}

/// The samples of x² at 0, 1, 3: 10/3 each once; over the abscissa the trapezoids give (0.5 + 10)/3 = 3.5, and so do
/// the widths as weights.
#[test]
fn the_mean_of_samples_that_are_not_equidistant() {
    gives(
        "definition D : LinearAlgebra, Analysis
  let x, y ∈ ℝ^3
  let h ∈ ℝ^3
  each ≔ mean(y)
  over ≔ integrate(x, y) / (x[3] − x[1])
  wide ≔ mean(y; weights = h)
model d ≔ D
",
        &[
            ("x", &[3], &[0.0, 1.0, 3.0]),
            ("y", &[3], &[0.0, 1.0, 9.0]),
            ("h", &[3], &[0.5, 1.5, 1.0]),
        ],
        &[
            ("each", &[], &[10.0 / 3.0]),
            ("over", &[], &[3.5]),
            ("wide", &[], &[3.5]),
        ],
    );
}

/// The derivative with respect to each element and each weight, against central differences.
#[test]
fn derivatives_of_every_statistic() {
    type Case = Box<dyn Fn(&Tens<Dual>, &Tens<Dual>) -> Tens<Dual>>;
    let reduced =
        |what: Statistic| -> Case { Box::new(move |x, w| statistics::reduce(x, Some(w), None, false, what).unwrap()) };
    let rows = |w: &Tens<Dual>| Tens {
        shape: vec![4],
        data: w.data[..4].to_vec(),
    };
    let cases: Vec<(&str, Case)> = vec![
        ("mean", reduced(Statistic::Mean)),
        ("var", reduced(Statistic::Variance { correction: 1.0 })),
        (
            "moment",
            reduced(Statistic::Moment {
                order: 4,
                standardized: true,
            }),
        ),
        (
            "cov",
            Box::new(move |x, w| statistics::covariance(x, Some(&rows(w)), 0, Some(1.0)).unwrap()),
        ),
        (
            "corr",
            Box::new(move |x, w| statistics::covariance(x, Some(&rows(w)), 0, None).unwrap()),
        ),
    ];
    let x = [1.0, 2.5, 3.0, 0.5, 4.0, 2.0, 6.0, 7.0];
    let w = [1.0, 2.0, 0.5, 1.5, 1.0, 3.0, 1.0, 2.0];
    for (name, f) in &cases {
        for k in 0..16 {
            let at = |step: f64, d: f64| {
                let part = |from: usize, v: &[f64; 8], shape: Vec<usize>| Tens {
                    shape,
                    data: (0..8)
                        .map(|i| {
                            let hit = f64::from(u8::from(from + i == k));
                            Dual {
                                v: v[i] + hit * step,
                                d: hit * d,
                            }
                        })
                        .collect(),
                };
                f(&part(0, &x, vec![4, 2]), &part(8, &w, vec![4, 2])).data
            };
            let (exact, up, down) = (at(0.0, 1.0), at(1e-5, 0.0), at(-1e-5, 0.0));
            for ((e, u), d) in exact.iter().zip(&up).zip(&down) {
                let by_steps = (u.v - d.v) / 2e-5;
                assert!(
                    (e.d - by_steps).abs() < 1e-8,
                    "{name}, variable {k}: {} ≠ {by_steps}",
                    e.d
                );
            }
        }
    }
}

/// Through a solver: the weight that gives a mean, and the observation that gives a median.
#[test]
fn argmin_through_statistics() {
    for (objective, start, want) in [
        // (x + 4) / (x + 1) = 2 at x = 2
        ("(mean((1, 4); weights = (x, 1)) − 2)²", 1.0, 2.0),
        // the median of x, 50, x + 2 is x + 2 while x < 48
        ("(median((x, 50, x + 2)) − 4)²", 1.0, 2.0),
    ] {
        let src = format!(
            "definition Fit : Nlp, Optimisation\n\n  min_{{x ∈ ℝ}}  {objective}\n\nmodel fit ≔ Fit solved by QuasiNewton\n  starting from x = {start}\n"
        );
        let out = run_on("MmsmArgmin", &src, Inputs::default()).unwrap();
        assert!(
            (out.tensors["x"].data[0] - want).abs() < 1e-5,
            "{objective}: {:?} {:?}",
            out.status,
            out.tensors
        );
    }
}

/// An observation of weight 0 counts for nothing, whatever its value and its place (Language.md 8.4): x = (1, 2) by
/// hand has the mean 3/2, the variance 1/4 (correction 0) and 1/2, the third central moment 0, the median 3/2.
#[test]
fn an_observation_of_weight_zero_counts_for_nothing() {
    let t = |d: &[f64]| Tens {
        shape: vec![d.len()],
        data: d.to_vec(),
    };
    for far in [1e20, -1e20, 1e200, f64::MAX] {
        for (x, w) in [
            (vec![far, 1.0, 2.0], vec![0.0, 1.0, 1.0]),
            (vec![1.0, far, 2.0], vec![1.0, 0.0, 1.0]),
            (vec![1.0, 2.0, far], vec![1.0, 1.0, 0.0]),
        ] {
            let of = |what| {
                statistics::reduce(&t(&x), Some(&t(&w)), None, false, what)
                    .unwrap()
                    .data[0]
            };
            let said = [
                of(Statistic::Mean),
                of(Statistic::Variance { correction: 0.0 }),
                of(Statistic::Variance { correction: 1.0 }),
                of(Statistic::Moment {
                    order: 3,
                    standardized: false,
                }),
                of(Statistic::Quantile {
                    p: 0.5,
                    how: Quantile::of("QmLinear").unwrap(),
                }),
            ];
            assert_eq!(said, [1.5, 0.25, 0.5, 0.0, 1.5], "{x:?} {w:?}");
        }
        // the covariance of (1, 2) and (2, 4) is 1/2 (correction 1); the correlation 1
        let rows = Tens {
            shape: vec![3, 2],
            data: vec![far, far, 1.0, 2.0, 2.0, 4.0],
        };
        let w = t(&[0.0, 1.0, 1.0]);
        let c = statistics::covariance(&rows, Some(&w), 0, Some(1.0)).unwrap();
        assert_eq!(c.data, [0.5, 1.0, 1.0, 2.0], "{far}");
        let r = statistics::covariance(&rows, Some(&w), 0, None).unwrap();
        assert_eq!(r.data, [1.0; 4], "{far}");
    }
}

/// The straight line between two elements of opposite signs does not pass beyond the largest number: the median of
/// (−M, M) is 0 and its quartiles ∓M/2, M = 10³⁰⁸ (by hand).
#[test]
fn a_quantile_between_the_largest_numbers() {
    let m = 1e308;
    let x = Tens {
        shape: vec![2],
        data: vec![-m, m],
    };
    let at = |p| {
        statistics::reduce(
            &x,
            None,
            None,
            false,
            Statistic::Quantile {
                p,
                how: Quantile::of("QmLinear").unwrap(),
            },
        )
        .unwrap()
        .data[0]
    };
    assert_eq!([at(0.25), at(0.5), at(0.75)], [-m / 2.0, 0.0, m / 2.0]);
    let y = Tens {
        shape: vec![2],
        data: vec![f64::MAX, f64::MAX],
    };
    let median = statistics::reduce(
        &y,
        None,
        None,
        false,
        Statistic::Quantile {
            p: 0.5,
            how: Quantile::Midpoint,
        },
    )
    .unwrap();
    assert_eq!(median.data[0], f64::MAX);
}
