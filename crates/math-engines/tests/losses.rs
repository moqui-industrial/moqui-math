//! The losses and dropout (Language.md 8.4), against torch.nn.functional (`test/fixtures/training/losses.py`) and by hand.

mod common;

use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::path::{Path, PathBuf};

fn component() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run_on(engine: &str, src: &str, inputs: &Inputs) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let request = PlanRequest {
        model_id: Some("d".to_string()),
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(src), &request)?
        .execute(inputs, &RunBudget::new(60, 1 << 30))
}

/// A number, a list or a list of lists.
fn tensor(v: &serde_json::Value) -> TensorData {
    fn walk(v: &serde_json::Value, depth: usize, shape: &mut Vec<usize>, data: &mut Vec<f64>) {
        match v.as_array() {
            Some(items) => {
                if shape.len() == depth {
                    shape.push(items.len());
                }
                items.iter().for_each(|i| walk(i, depth + 1, shape, data));
            }
            None => data.push(v.as_f64().unwrap()),
        }
    }
    let (mut shape, mut data) = (Vec::new(), Vec::new());
    walk(v, 0, &mut shape, &mut data);
    TensorData::new(shape, data).unwrap()
}

fn close(what: &str, got: &TensorData, want: &serde_json::Value) {
    let want = tensor(want);
    assert_eq!(got.shape, want.shape, "{what}");
    for (g, w) in got.data.iter().zip(&want.data) {
        assert!((g - w).abs() <= 1e-13 * w.abs().max(1.0), "{what}: {g} ≠ {w}");
    }
}

/// Each loss with each reduction: its value and its gradient with respect to the scores.
#[test]
fn the_losses_are_those_of_torch() {
    let text = std::fs::read_to_string(component().join("test/fixtures/training/losses.json")).unwrap();
    let oracle: serde_json::Value = serde_json::from_str(&text).unwrap();
    let given = |pairs: &[(&str, serde_json::Value)]| {
        let mut out = Inputs::default();
        for (n, v) in pairs {
            out.tensors.insert(n.to_string(), tensor(v));
        }
        out
    };
    let (z, p, k, w) = (&oracle["Z"], &oracle["P"], &oracle["k"], &oracle["w"]);
    let weights = ("w", w.clone());
    let elements = "let x, y ∈ ℝ^5";
    let rows = "let x ∈ ℝ^{4×3},  y ∈ ℝ^4,  w ∈ ℝ^3";
    let shares = "let x, y ∈ ℝ^{4×3},  w ∈ ℝ^3";
    let mut seen = 0;
    for (name, call, declared, x, y) in [
        ("mse", "mse_loss(x, y", elements, &oracle["X"], &oracle["Y"]),
        ("mse", "MSE(x, y", elements, &oracle["X"], &oracle["Y"]),
        ("l1", "l1_loss(x, y", elements, &oracle["X"], &oracle["Y"]),
        ("l1", "MAE(x, y", elements, &oracle["X"], &oracle["Y"]),
        (
            "bce",
            "binary_cross_entropy_with_logits(x, y",
            elements,
            &oracle["X"],
            &oracle["Y"],
        ),
        ("bce", "bce_with_logits(x, y", elements, &oracle["X"], &oracle["Y"]),
        ("class", "cross_entropy(x, y", rows, z, k),
        ("class_weights", "cross_entropy(x, y; weights = w", rows, z, k),
        (
            "class_smooth",
            "cross_entropy(x, y; weights = w, label_smoothing = 0.2",
            rows,
            z,
            k,
        ),
        ("probability", "cross_entropy(x, y", shares, z, p),
        (
            "probability_smooth",
            "cross_entropy(x, y; weights = w, label_smoothing = 0.2",
            shares,
            z,
            p,
        ),
        ("vector", "cross_entropy(x, y", "let x ∈ ℝ^3,  y ∈ ℝ", &z[0], &k[0]),
        (
            "vector_probability",
            "cross_entropy(x, y",
            "let x, y ∈ ℝ^3",
            &z[0],
            &p[0],
        ),
        (
            "places",
            "cross_entropy(x, y",
            "let x ∈ ℝ^{2×3×2},  y ∈ ℝ^{2×2}",
            &oracle["Z3"],
            &oracle["k3"],
        ),
    ] {
        let mut data = vec![("x", x.clone()), ("y", y.clone())];
        if declared.contains("w ∈") {
            data.push(weights.clone());
        }
        let separator = if call.contains(';') { "," } else { ";" };
        for reduction in ["mean", "sum", "none", ""] {
            let (chosen, case) = match reduction {
                "" => (String::new(), "mean"),
                r => (format!("{separator} reduction = \"{r}\""), r),
            };
            let src = format!(
                "definition D : LinearAlgebra, Analysis\n  {declared}\n  l ≔ {call}{chosen})\n  s(x) ≔ sum({call}{chosen}))\n  g ≔ gradient(s, x)\nmodel d ≔ D\n"
            );
            let want = &oracle["cases"][format!("{name}_{case}")];
            for engine in ["MmsmReference", "MmsmFaer"] {
                let out = run_on(engine, &src, &given(&data)).unwrap_or_else(|e| panic!("{engine} {src}: {e:?}"));
                close(
                    &format!("{engine} {name} {reduction}"),
                    &out.tensors["l"],
                    &want["value"],
                );
                close(
                    &format!("{engine} {name} {reduction} gradient"),
                    &out.tensors["g"],
                    &want["gradient"],
                );
            }
            seen += 1;
        }
    }
    assert_eq!(seen, 14 * 4);
}

/// At the least cross entropy the model says the probabilities of the target, and the loss is their entropy; at the least
/// mean of the squares it says the mean.
#[test]
fn argmin_takes_a_loss_as_its_objective() {
    let mut given = Inputs::default();
    given
        .tensors
        .insert("p".into(), TensorData::new(vec![3], vec![0.2, 0.3, 0.5]).unwrap());
    let src = "definition D : NonlinearProgram, Optimisation
  let p ∈ ℝ^3
  min_{z ∈ ℝ^3} cross_entropy(z, p)
model d ≔ D solved by QuasiNewton
";
    let out = run_on("MmsmArgmin", src, &given).unwrap();
    let entropy: f64 = [0.2f64, 0.3, 0.5].iter().map(|p| -p * p.ln()).sum();
    assert!(
        (out.tensors["objective"].data[0] - entropy).abs() < 1e-10,
        "{:?}",
        out.tensors["objective"]
    );

    let mut given = Inputs::default();
    given
        .tensors
        .insert("y".into(), TensorData::new(vec![4], vec![1.0, 2.0, 4.0, 9.0]).unwrap());
    let src = "definition D : NonlinearProgram, Optimisation
  let y, one ∈ ℝ^4
  min_{m ∈ ℝ} mse_loss(m one, y)
model d ≔ D solved by QuasiNewton
  where one = (1, 1, 1, 1)
";
    let out = run_on("MmsmArgmin", src, &given).unwrap();
    assert!((out.tensors["m"].data[0] - 4.0).abs() < 1e-6, "{:?}", out.tensors["m"]);
}

/// Dropout outside of a training: the operand itself, and no engine that would leave it out of a loss in silence.
#[test]
fn dropout_drops_in_a_training_only() {
    let mut given = Inputs::default();
    given
        .tensors
        .insert("x".into(), TensorData::new(vec![3], vec![1.0, -2.0, 3.0]).unwrap());
    let src =
        |p: &str| format!("definition D : LinearAlgebra, Analysis\n  let x ∈ ℝ^3\n  d ≔ Dropout(x{p})\nmodel d ≔ D\n");
    for p in ["", "; p = 0", "; p = 0.9", "; p = 1"] {
        let out = run_on("MmsmReference", &src(p), &given).unwrap();
        assert_eq!(out.tensors["d"].data, [1.0, -2.0, 3.0], "{p}");
    }
    let e = run_on("MmsmReference", &src("; p = 1.5"), &given).unwrap_err();
    assert!(
        e.code == Some("E014") && e.message.to_string().contains("not from 0 to 1"),
        "{e:?}"
    );

    let src = "definition D : NonlinearProgram, Optimisation\n  let x ∈ ℝ^3\n  min_{w ∈ ℝ^3} mse_loss(Dropout(w), x)\nmodel d ≔ D solved by QuasiNewton\n";
    let e = run_on("MmsmArgmin", src, &given).unwrap_err();
    assert!(
        e.code == Some("E013") && e.message.to_string().contains("TtDropout"),
        "{e:?}"
    );
}

/// What is known only at the run: a class that is not there, a smoothing out of its range, a size of a set.
#[test]
fn what_a_loss_refuses_at_the_run() {
    let refused = |declared: &str, call: &str, y: &[f64]| {
        let mut given = Inputs::default();
        given
            .tensors
            .insert("x".into(), TensorData::new(vec![2, 3], vec![0.0; 6]).unwrap());
        given
            .tensors
            .insert("y".into(), TensorData::new(vec![y.len()], y.to_vec()).unwrap());
        let src = format!("definition D : LinearAlgebra, Analysis\n  {declared}\n  l ≔ {call}\nmodel d ≔ D\n");
        let e = run_on("MmsmReference", &src, &given).unwrap_err();
        (e.code.unwrap_or_default(), e.message.to_string())
    };
    let sized = "let x ∈ ℝ^{2×3},  y ∈ ℝ^2";
    for (y, bad) in [
        ([0.0, 1.0], "target 0 "),
        ([1.0, 4.0], "target 4 "),
        ([1.5, 1.0], "target 1.5 "),
    ] {
        let (code, message) = refused(sized, "cross_entropy(x, y)", &y);
        assert!(
            code == "E019" && message.contains(bad) && message.contains("from 1 to 3"),
            "{code} {message}"
        );
    }
    let (code, message) = refused(sized, "cross_entropy(x, y; label_smoothing = 2)", &[1.0, 2.0]);
    assert!(
        code == "E014" && message.contains("`label_smoothing` is 2"),
        "{code} {message}"
    );
}

/// Scores far from 0 and norms near the ends of the numbers (by hand): two equal scores have the probabilities 1/2
/// and 1/2 and the cross entropy ln 2, whatever the scores; ‖(3, 4) s‖ = 5 s for s = 10²⁰⁰ and 10⁻²⁰⁰, where the
/// squares are beyond the numbers.
#[test]
fn scores_and_norms_far_from_one() {
    let src = "definition Far : LinearAlgebra, Analysis
  let x ∈ ℝ^2
  let y ∈ ℝ
  let v ∈ ℝ^2
  let A ∈ ℝ^{2×2}
  p ≔ softmax(x)
  l ≔ log_softmax(x)
  c ≔ cross_entropy(x, y)
  n ≔ ‖v‖
  f ≔ ‖A‖_F
model d ≔ Far
";
    let half = std::f64::consts::LN_2;
    for score in [0.0, 1e12, 1e16, -1e300, 1e300] {
        for s in [1.0, 1e200, 1e-200] {
            let mut given = Inputs::default();
            for (name, shape, data) in [
                ("x", vec![2], vec![score, score]),
                ("y", vec![], vec![1.0]),
                ("v", vec![2], vec![3.0 * s, -4.0 * s]),
                ("A", vec![2, 2], vec![3.0 * s, 0.0, 0.0, 4.0 * s]),
            ] {
                given
                    .tensors
                    .insert(name.to_string(), TensorData::new(shape, data).unwrap());
            }
            for engine in ["MmsmReference", "MmsmFaer"] {
                let out = run_on(engine, src, &given).unwrap_or_else(|e| panic!("{engine}: {e:?}"));
                let what = format!("{engine} {score} {s}");
                assert_eq!(out.tensors["p"].data, [0.5, 0.5], "{what}");
                assert_eq!(out.tensors["l"].data, [-half, -half], "{what}");
                assert_eq!(out.tensors["c"].data, [half], "{what}");
                for name in ["n", "f"] {
                    let got = out.tensors[name].data[0];
                    assert!(
                        (got - 5.0 * s).abs() <= 4.0 * f64::EPSILON * 5.0 * s,
                        "{what} {name}: {got}"
                    );
                }
            }
        }
    }
}

/// A target in 𝔹 holds the classes 0 and 1, the first and the second (by hand): the scores (0, 0), (0, ln 3) and
/// (ln 3, 0) with the targets false, true, false give ln 2, ln 4/3 and ln 4/3; 2 is no class of two.
#[test]
fn the_target_of_a_boolean_is_zero_and_one() {
    let src = "definition D : LinearAlgebra, Analysis
  let x ∈ ℝ^{3×2},  y ∈ 𝔹^3
  l ≔ cross_entropy(x, y; reduction = \"none\")
model d ≔ D
";
    let three = 3f64.ln();
    let given = |y: Vec<f64>| {
        let mut given = Inputs::default();
        given.tensors.insert(
            "x".into(),
            TensorData::new(vec![3, 2], vec![0.0, 0.0, 0.0, three, three, 0.0]).unwrap(),
        );
        given.tensors.insert("y".into(), TensorData::new(vec![3], y).unwrap());
        given
    };
    let out = run_on("MmsmReference", src, &given(vec![0.0, 1.0, 0.0])).unwrap();
    let want = [std::f64::consts::LN_2, (4.0f64 / 3.0).ln(), (4.0f64 / 3.0).ln()];
    for (g, w) in out.tensors["l"].data.iter().zip(want) {
        assert!((g - w).abs() <= 4.0 * f64::EPSILON, "{g} ≠ {w}");
    }
    let e = run_on("MmsmReference", src, &given(vec![0.0, 2.0, 0.0])).unwrap_err();
    assert!(
        e.code == Some("E019") && e.message.to_string().contains("from 0 to 1"),
        "{e:?}"
    );
}
