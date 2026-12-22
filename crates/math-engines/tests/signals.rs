//! Signals (Language.md 8.4), against numpy 2.5.1 and scipy 1.18.0 (`tests/fixtures/signals.txt`), the sums that define
//! the transforms, or by hand.
#![cfg(feature = "signal")]

mod common;

use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::path::Path;

const X: [f64; 17] = [
    0.5, -1.25, 2.0, 0.75, -3.0, 1.5, 0.25, -0.5, 4.0, -2.0, 1.0, 0.125, -1.75, 2.5, -0.375, 3.25, -2.25,
];
const ENGINES: [&str; 2] = ["MmsmReference", "MmsmFaer"];

fn run_on(engine: &str, src: &str, inputs: &[(&str, TensorData)]) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let inputs = Inputs {
        tensors: inputs.iter().map(|(n, t)| (n.to_string(), t.clone())).collect(),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(src), &request)?
        .execute(&inputs, &RunBudget::new(60, 1 << 30))
}

/// The results of the statements `body` on a signal `x` of n elements.
fn of(engine: &str, n: usize, body: &str, inputs: &[(&str, TensorData)]) -> Result<Outputs, MathError> {
    run_on(
        engine,
        &format!("definition D : LinearAlgebra, Analysis\n  let x ∈ ℝ^{n}\n{body}\nmodel m ≔ D\n"),
        inputs,
    )
}

fn vector(data: &[f64]) -> TensorData {
    TensorData::new(vec![data.len()], data.to_vec()).unwrap()
}

fn oracle() -> HashMap<String, TensorData> {
    let floats = |t: &str| t.split_whitespace().map(|x| x.parse().unwrap()).collect::<Vec<f64>>();
    include_str!("fixtures/signals.txt")
        .lines()
        .map(|line| {
            let [name, shape, re, im] = line.split('|').collect::<Vec<_>>()[..] else {
                panic!("{line}")
            };
            let shape = shape.split(',').map(|n| n.parse().unwrap()).collect();
            let value = match im {
                "real" => TensorData::new(shape, floats(re)),
                _ => TensorData::complex(shape, floats(re), floats(im)),
            };
            (name.to_string(), value.unwrap())
        })
        .collect()
}

fn near(got: &TensorData, want: &TensorData, tolerance: f64, name: &str) {
    assert_eq!(got.shape, want.shape, "{name}");
    assert_eq!(got.imaginary.is_some(), want.imaginary.is_some(), "{name}");
    let parts = |t: &TensorData| {
        t.data
            .iter()
            .chain(t.imaginary.iter().flatten())
            .copied()
            .collect::<Vec<f64>>()
    };
    for (g, w) in parts(got).iter().zip(parts(want)) {
        assert!((g - w).abs() <= tolerance, "{name}: {got:?} ≠ {want:?}");
    }
}

#[test]
fn transforms_windows_and_densities_are_those_of_numpy_and_scipy() {
    let want = oracle();
    for engine in ENGINES {
        for n in [7, 8, 17] {
            let mut body = format!(
                "  let t ∈ ℝ^{n}\n  let o ∈ ℝ^{n}\n  fft{n} ≔ fft(x)\n  rfft{n} ≔ rfft(x; at = t)\n  ortho{n} ≔ rfft(x; norm = \"ortho\")\n  forward{n} ≔ fft(x; norm = \"forward\")\n  inverse{n} ≔ ifft(fft(x))\n  back{n} ≔ irfft(rfft(x); length = {n})\n  freq{n} ≔ frequencies(t)\n  psd{n} ≔ psd(x; step = 0.25, window = \"boxcar\")\n"
            );
            for w in ["boxcar", "hann", "hamming", "blackman"] {
                body += &format!(
                    "  {w}{n} ≔ taper(o; window = \"{w}\")\n  {w}{n}_sym ≔ taper(o; window = \"{w}\", periodic = 0)\n"
                );
            }
            let t: Vec<f64> = (0..n).map(|i| 3.0 + 0.25 * i as f64).collect();
            let given = [("x", vector(&X[..n])), ("t", vector(&t)), ("o", vector(&vec![1.0; n]))];
            let out = of(engine, n, &body, &given).unwrap_or_else(|e| panic!("{engine} {n}: {e}"));
            assert_eq!(out.tensors.len(), 16);
            for (name, got) in &out.tensors {
                near(got, &want[name], 2e-14, name);
            }
        }
        let body = "  let y ∈ ℝ^4\n  let z ∈ ℝ^7
  welch_even ≔ psd(x; step = 0.25, length = 8, overlap = 4)
  welch_odd ≔ psd(x; step = 0.25, length = 5, overlap = 2, window = \"hamming\", detrend = 1)
  stft ≔ rfft(taper(windows(x; length = 8, step = 3); window = \"hann\"))
  conv_full ≔ convolve(x, y)
  conv_same ≔ convolve(x, y; mode = \"same\")
  conv_valid ≔ convolve(x, y; mode = \"valid\")
  conv_full_rev ≔ convolve(y, z)
  conv_same_rev ≔ convolve(y, z; mode = \"same\")
  conv_valid_rev ≔ convolve(y, z; mode = \"valid\")
  acf ≔ autocorr(x; lags = 5)\n";
        let given = [
            ("x", vector(&X)),
            ("y", vector(&[1.0, -0.5, 0.25, 2.0])),
            ("z", vector(&X[..7])),
        ];
        let out = of(engine, 17, body, &given).unwrap_or_else(|e| panic!("{engine}: {e}"));
        assert_eq!(out.tensors.len(), 10);
        for (name, got) in &out.tensors {
            near(got, &want[name], 2e-14, name);
        }
    }
}

/// An impulse, a constant and a sine of a known frequency; the sum as it is defined; Parseval and the inverse.
#[test]
fn a_transform_is_its_sum() {
    for n in [1usize, 2, 7, 8, 17, 97] {
        let at = |f: &dyn Fn(usize) -> f64| (0..n).map(f).collect::<Vec<f64>>();
        let k0 = n / 3;
        let signals = [
            at(&|t| f64::from(t == 0)),
            at(&|_| 1.5),
            at(&|t| (TAU * (k0 * t) as f64 / n as f64).sin()),
            at(&|t| (t as f64 * 1.7).sin() + 0.3 * t as f64),
        ];
        for (which, x) in signals.iter().enumerate() {
            let body = format!(
                "  X ≔ fft(x)\n  H ≔ rfft(x)\n  b ≔ irfft(H; length = {n})\n  P ≔ psd(x; step = 0.5, window = \"boxcar\")\n"
            );
            let out = of("MmsmFaer", n, &body, &[("x", vector(x))]).unwrap();
            let big = &out.tensors["X"];
            let im = big.imaginary.as_ref().unwrap();
            let size: f64 = x.iter().map(|v| v.abs()).sum::<f64>().max(1.0);
            for k in 0..n {
                let angle = |t: usize| -TAU * ((k * t) % n) as f64 / n as f64;
                let re: f64 = x.iter().enumerate().map(|(t, v)| v * angle(t).cos()).sum();
                let ii: f64 = x.iter().enumerate().map(|(t, v)| v * angle(t).sin()).sum();
                assert!((big.data[k] - re).hypot(im[k] - ii) <= 1e-13 * size, "{n} {which} {k}");
                match which {
                    0 => assert!((big.data[k] - 1.0).hypot(im[k]) < 1e-14),
                    1 if k > 0 => assert!(big.data[k].hypot(im[k]) < 1e-13 * size),
                    2 if k0 > 0 && 2 * k0 != n => {
                        let peak = if k == k0 || k == n - k0 { n as f64 / 2.0 } else { 0.0 };
                        assert!((big.data[k].hypot(im[k]) - peak).abs() < 1e-13 * size, "{n} {k}");
                    }
                    _ => {}
                }
            }
            let energy: f64 = x.iter().map(|v| v * v).sum();
            let transformed: f64 = big.data.iter().zip(im).map(|(a, b)| a * a + b * b).sum();
            assert!((transformed / n as f64 - energy).abs() <= 1e-13 * energy.max(1.0));
            // the density over the frequencies, 1/(n Δ) apart, is the mean square
            let power: f64 = out.tensors["P"].data.iter().sum::<f64>() / (n as f64 * 0.5);
            assert!(
                (power - energy / n as f64).abs() <= 1e-13 * energy.max(1.0),
                "{n} {which}"
            );
            near(&out.tensors["b"], &vector(x), 1e-13 * size, "back");
        }
    }
}

/// Along an axis that is not the last, and of complex numbers.
#[test]
fn the_axis_is_the_one_asked() {
    let src = "definition D : LinearAlgebra, Analysis\n  let A ∈ ℝ^{4×2}\n  let z ∈ ℂ^4\n  F ≔ rfft(A; dim = 1)\n  B ≔ irfft(F; length = 4, dim = 1)\n  G ≔ taper(A; window = \"hann\", dim = 1)\n  Z ≔ fft(z)\n  w ≔ ifft(Z)\n  c ≔ convolve(z, z; mode = \"valid\")\n\nmodel m ≔ D\n";
    let a = TensorData::new(vec![4, 2], vec![1.0, 0.0, 2.0, 1.0, 3.0, 0.0, 4.0, -1.0]).unwrap();
    let z = TensorData::complex(vec![4], vec![0.0, 1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0, 0.0]).unwrap();
    let out = run_on("MmsmReference", src, &[("A", a.clone()), ("z", z.clone())]).unwrap();
    // 1 2 3 4: 10, −2 + 2i, −2;  0 1 0 −1: 0, −2i, 0
    let want = TensorData::complex(
        vec![3, 2],
        vec![10.0, 0.0, -2.0, 0.0, -2.0, 0.0],
        vec![0.0, 0.0, 2.0, -2.0, 0.0, 0.0],
    );
    near(&out.tensors["F"], &want.unwrap(), 1e-15, "F");
    near(&out.tensors["B"], &a, 1e-15, "B");
    near(
        &out.tensors["G"],
        &TensorData::new(vec![4, 2], vec![0.0, 0.0, 1.0, 0.5, 3.0, 0.0, 2.0, -0.5]).unwrap(),
        1e-15,
        "G",
    );
    // i + e^{−πik/2}
    near(
        &out.tensors["Z"],
        &TensorData::complex(vec![4], vec![1.0, 0.0, -1.0, 0.0], vec![1.0, 0.0, 1.0, 2.0]).unwrap(),
        1e-15,
        "Z",
    );
    near(&out.tensors["w"], &z, 1e-15, "w");
    // z₀z₃ + z₁z₂ + z₂z₁ + z₃z₀
    near(
        &out.tensors["c"],
        &TensorData::complex(vec![1], vec![0.0], vec![0.0]).unwrap(),
        0.0,
        "c",
    );
}

#[test]
fn samples_at_unequal_steps_are_refused_until_the_model_resamples_them() {
    let even: Vec<f64> = (0..8).map(|i| 0.1 * f64::from(i)).collect();
    let mut uneven = even.clone();
    uneven[3] += 0.01;
    let x = vector(&X[..8]);
    let body = |op: &str| format!("  let t ∈ ℝ^8\n  y ≔ {op}\n");
    let at = |op: &str, t: &[f64]| of("MmsmFaer", 8, &body(op), &[("x", x.clone()), ("t", vector(t))]);
    for op in [
        "frequencies(t)",
        "rfft(x; at = t)",
        "fft(x; at = t)",
        "psd(x; at = t)",
        "autocorr(x; at = t, lags = 2)",
    ] {
        assert!(at(op, &even).is_ok(), "{op}");
        let e = at(op, &uneven).unwrap_err();
        assert!(
            e.code == Some("E026") && e.message.contains("the abscissa 4, 0.31"),
            "{op}: {e}"
        );
        assert!(at(op, &even.iter().rev().copied().collect::<Vec<_>>()).is_err(), "{op}");
    }
    // the rounding of an abscissa far from 0 is not a step of another length
    let far: Vec<f64> = (0..8).map(|i| 1.7e9 + 1e-3 * f64::from(i)).collect();
    let out = at("frequencies(t)", &far).unwrap();
    assert!((out.tensors["y"].data[1] - 125.0).abs() < 1e-3);
    // a line is the same line at equal steps
    let line: Vec<f64> = uneven.iter().map(|t| 2.0 * t + 1.0).collect();
    let body = "  let t, p ∈ ℝ^8\n  e ≔ interp(t, x, p)\n  y ≔ rfft(e; at = p)\n  z ≔ rfft(x)\n";
    let out = of(
        "MmsmFaer",
        8,
        body,
        &[("x", vector(&line)), ("t", vector(&uneven)), ("p", vector(&even))],
    )
    .unwrap();
    let want: f64 = even.iter().map(|t| 2.0 * t + 1.0).sum();
    assert!((out.tensors["y"].data[0] - want).abs() < 1e-13);
}

#[test]
fn what_does_not_fit_is_an_error_of_the_run_too() {
    let src = "definition D : LinearAlgebra, Analysis\n  let N be an ordered set\n  let x ∈ ℝ^N\n  let z ∈ ℂ^N\n  y ≔ OP\n\nmodel m ≔ D\n";
    let run = |op: &str, n: usize, z: TensorData| {
        let seed =
            SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
        let request = PlanRequest {
            defaults: seed.parameter_defaults(),
            choices: seed.parameter_choices(),
            ..Default::default()
        };
        let mut inputs = Inputs::default();
        inputs.tensors.insert("x".into(), vector(&X[..n]));
        inputs.tensors.insert("z".into(), z);
        inputs.sets.insert("N".into(), (0..n).map(|i| i.to_string()).collect());
        ProviderRegistry::with_builtin_pure_rust()
            .get("MmsmFaer")
            .unwrap()
            .compile(&ir_of(&src.replace("OP", op)), &request)?
            .execute(&inputs, &RunBudget::new(60, 1 << 30))
    };
    let z = |im: &[f64]| TensorData::complex(vec![im.len()], vec![1.0; im.len()], im.to_vec()).unwrap();
    let ok = z(&[0.0, 2.0, 0.0]);
    // 3 elements are the transform of 4 samples, or of 5
    assert_eq!(
        run("irfft(z; length = 4)", 3, ok.clone()).unwrap().tensors["y"].shape,
        [4]
    );
    assert_eq!(
        run("irfft(z; length = 5)", 3, ok.clone()).unwrap().tensors["y"].shape,
        [5]
    );
    for (op, z, says) in [
        ("irfft(z; length = 6)", ok.clone(), "has a transform of 4, not of 3"),
        (
            "irfft(z; length = 4)",
            z(&[0.0, 2.0, 0.5]),
            "its element 3 has the imaginary part 0.5",
        ),
        (
            "irfft(z; length = 5)",
            z(&[0.5, 2.0, 0.5]),
            "its element 1 has the imaginary part 0.5",
        ),
        ("psd(x; step = 1, length = 4)", ok.clone(), "segments of 4 elements"),
        ("psd(x; step = 0)", ok.clone(), "is not a number above 0"),
        ("autocorr(x; lags = 3)", ok.clone(), "3 lags of a signal of 3 elements"),
    ] {
        let e = run(op, 3, z).unwrap_err();
        assert!(e.code == Some("E014") && e.message.contains(says), "{op}: {e}");
    }
    // a constant has no autocorrelation
    let out = of(
        "MmsmFaer",
        3,
        "  y ≔ autocorr(x; lags = 1)\n",
        &[("x", vector(&[0.1, 0.1, 0.1]))],
    )
    .unwrap();
    assert!(out.tensors["y"].data.iter().all(|v| v.is_nan()));
}

/// The filter that gave a signal, found by least squares: a derivative goes through a convolution.
#[test]
#[cfg(feature = "argmin")]
fn a_convolution_is_fitted() {
    let y = [1.0, 2.0, 0.5, -1.0, 0.25];
    let (a, b) = (0.75, -2.0);
    let full: Vec<f64> = (0..6)
        .map(|i| a * y.get(i).copied().unwrap_or(0.0) + b * i.checked_sub(1).map_or(0.0, |j| y[j]))
        .collect();
    let src = "definition D : Nlp, Optimisation\n  let y ∈ ℝ^5\n  let c ∈ ℝ^6\n\n  min_{h ∈ ℝ^2}  ‖convolve(y, h) − c‖²\n\nmodel m ≔ D solved by QuasiNewton\n";
    let out = run_on("MmsmArgmin", src, &[("y", vector(&y)), ("c", vector(&full))]).unwrap();
    near(&out.tensors["h"], &vector(&[a, b]), 1e-6, "h");
    // a transform gives complex numbers, which this engine refuses
    let src = "definition D : Nlp, Optimisation\n  let y ∈ ℝ^2\n\n  min_{h ∈ ℝ^2}  ‖rfft(h) − y‖²\n\nmodel m ≔ D solved by QuasiNewton\n";
    let e = run_on("MmsmArgmin", src, &[("y", vector(&[1.0, 2.0]))]).unwrap_err();
    assert_eq!(e.code, Some("E013"), "{e}");
}

/// A formula of real numbers over a complex value, at any depth: what reads `|S|` is real, what `|S|` reads is not.
#[test]
fn real_formulas_over_a_spectrum() {
    let body = "  S ≔ rfft(x; norm = \"forward\")\n  a ≔ |S|²\n  b ≔ 2 · |S|²\n  c ≔ 2 · |S|² + |S|\n  d ≔ √(real(S) ⊙ real(S) + imag(S) ⊙ imag(S))\n  e ≔ sum(2 · |S|²; dim = 1)\n";
    let x = &X[..6];
    for engine in ENGINES {
        for asked in ["a", "b", "c", "d", "e", "S"] {
            let src = format!("definition D : LinearAlgebra, Analysis\n  let x ∈ ℝ^6\n{body}\nmodel m ≔ D\n");
            let seed =
                SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
            let request = PlanRequest {
                defaults: seed.parameter_defaults(),
                choices: seed.parameter_choices(),
                outputs: vec![asked.into()],
                ..Default::default()
            };
            let mut inputs = Inputs::default();
            inputs.tensors.insert("x".into(), vector(x));
            let out = ProviderRegistry::with_builtin_pure_rust()
                .get(engine)
                .unwrap()
                .compile(&ir_of(&src), &request)
                .unwrap()
                .execute(&inputs, &RunBudget::new(60, 1 << 30))
                .unwrap_or_else(|e| panic!("{engine} {asked}: {e:?}"));
            let size: Vec<f64> = (0..4)
                .map(|k| {
                    let part = |f: fn(f64) -> f64| {
                        x.iter()
                            .enumerate()
                            .map(|(t, v)| v * f(TAU * (k * t) as f64 / 6.0))
                            .sum::<f64>()
                            / 6.0
                    };
                    part(f64::cos).hypot(part(f64::sin))
                })
                .collect();
            let each = |f: fn(f64) -> f64| size.iter().map(|s| f(*s)).collect::<Vec<_>>();
            let want = match asked {
                "a" => each(|s| s * s),
                "b" => each(|s| 2.0 * s * s),
                "c" => each(|s| 2.0 * s * s + s),
                "d" => size,
                "e" => vec![each(|s| 2.0 * s * s).iter().sum()],
                _ => continue,
            };
            let got = &out.tensors[asked];
            assert!(
                got.data.len() == want.len() && got.data.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-14),
                "{engine} {asked}: {got:?}"
            );
        }
    }
}
