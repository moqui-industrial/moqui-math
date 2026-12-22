//! Sums over whole numbers, determinants and the other operations of the formulas of a book (Language.md 2.5, 8.4, 8.13):
//! against closed forms, and their derivatives against the rules of calculus.

mod common;

use math_engines::{Inputs, PlanRequest, ProviderRegistry, RunBudget};
use math_ir::MathIr;
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use std::path::Path;

fn run(body: &str) -> Result<Vec<f64>, String> {
    let vocab = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    let src =
        format!("definition D \"a formula\" : LinearAlgebra, Analysis\n  {body}\n\nmodel m ≔ D solved by Direct\n");
    let t = translate(&src, "t.math", &vocab, &Options::default())
        .map_err(|d| d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("; "))?;
    let req = PlanRequest {
        outputs: vec!["r".into()],
        defaults: vocab.parameter_defaults().into_iter().collect(),
        choices: vocab.parameter_choices(),
        ..Default::default()
    };
    let ir = MathIr::from_seed_xml(&t.xml)?;
    common::structured(&ir)?;
    let registry = ProviderRegistry::with_builtin_pure_rust();
    let mut plan = registry
        .get("MmsmFaer")
        .unwrap()
        .compile(&ir, &req)
        .map_err(|e| e.to_string())?;
    let out = plan
        .execute(&Inputs::default(), &RunBudget::new(60, 1 << 30))
        .map_err(|e| e.to_string())?;
    Ok(out.tensors.get("r").ok_or("no r")?.data.clone())
}

fn value(body: &str) -> Vec<f64> {
    run(body).unwrap_or_else(|e| panic!("{body}: {e}"))
}

fn check_err(body: &str) -> String {
    run(body).expect_err(body)
}

fn near(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?} {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-9 * w.abs().max(1.0), "{got:?} {want:?}");
    }
}

#[test]
fn what_depends_on_the_outer_variable_is_computed_again_inside() {
    // ∫₀¹∫₀¹ x² y dy dx = 1/3 · 1/2; the inner integral kept x² of the first point
    near(&value("let x, y ∈ ℝ\n  r ≔ ∫_0^1 ∫_0^1 x² y dy dx"), &[1.0 / 6.0]);
    near(
        &value("let x, y, z ∈ ℝ\n  r ≔ ∫_0^1 ∫_0^1 ∫_0^1 x² e^y z³ dz dy dx"),
        &[(1f64.exp() - 1.0) / 12.0],
    );
    // Σᵢ Σⱼ i² j = 14 · 6, and an integral in a sum: Σₖ ∫₀¹ k² x dx = 14/2
    near(&value("r ≔ Σ_{i=1}^3 Σ_{j=1}^3 i² j"), &[84.0]);
    near(&value("let x ∈ ℝ\n  r ≔ Σ_{k=1}^3 ∫_0^1 k² x dx"), &[7.0]);
    // a sum in an integral: ∫₀¹ Σₖ x^k dx = 1/2 + 1/3
    near(&value("let x ∈ ℝ\n  r ≔ ∫_0^1 Σ_{k=1}^2 x^k dx"), &[5.0 / 6.0]);
}

#[test]
fn the_limits_of_a_sum() {
    near(&value("r ≔ Σ_{k=3}^2 k"), &[0.0]);
    near(&value("r ≔ Π_{k=3}^2 k"), &[1.0]);
    near(&value("r ≔ Σ_{k=−2}^2 k³"), &[0.0]);
    // a symbol with the name of the variable keeps its value outside
    near(&value("let k = 10\n  r ≔ Σ_{k=1}^3 k + k"), &[16.0]);
    assert!(check_err("r ≔ Σ_{k=1}^{2.5} k").contains("whole numbers"));
    assert!(check_err("r ≔ Σ_{k=1}^∞ 1/k²").contains("M034"));
    // vectors, term by term
    near(&value("let v = (1, 2)\n  r ≔ Σ_{k=1}^3 k v"), &[6.0, 12.0]);
}

#[test]
fn sums_and_determinants_derive() {
    // d/dx Σₖ x^k/k = Σₖ x^{k−1}; at x = 2, k to 4: 15
    near(&value("let x ∈ ℝ\n  f(x) ≔ Σ_{k=1}^4 x^k/k\n  r ≔ f'(2)"), &[15.0]);
    // d/dx Πₖ (x + k) at 1 = 2·3·4 (1/2 + 1/3 + 1/4)
    near(&value("let x ∈ ℝ\n  f(x) ≔ Π_{k=1}^3 (x + k)\n  r ≔ f'(1)"), &[26.0]);
    // ∂/∂x Σᵢ xᵢ² = 2x, through a backward walk
    near(
        &value("let x ∈ ℝ^3\n  f(x) ≔ Σ_{i=1}^3 x_i²\n  G(x) ≔ gradient(f, x)\n  r ≔ G((1, 2, 3))"),
        &[2.0, 4.0, 6.0],
    );
    // Jacobi: ∂ det A/∂A = cofactors; A singular, where an elimination finds no pivot
    near(
        &value("let A ∈ ℝ^{2×2}\n  let S = [1 2; 2 4]\n  f(A) ≔ det(A)\n  G(A) ≔ gradient(f, A)\n  r ≔ G(S)"),
        &[4.0, -2.0, -2.0, 1.0],
    );
}

#[test]
fn determinants_of_any_order() {
    // a zero first pivot; the oracle is the sum over the permutations
    let a = "[0 2 1 0 1; 1 0 0 2 0; 0 1 0 0 3; 2 0 1 0 0; 0 0 2 1 0]";
    let exact = det_by_permutations(&[
        [0., 2., 1., 0., 1.],
        [1., 0., 0., 2., 0.],
        [0., 1., 0., 0., 3.],
        [2., 0., 1., 0., 0.],
        [0., 0., 2., 1., 0.],
    ]);
    near(&value(&format!("let A = {a}\n  r ≔ det A")), &[exact]);
    near(
        &value("let A = [1 2 3 4; 2 4 6 8; 0 1 0 1; 1 0 0 1]\n  r ≔ det A"),
        &[0.0],
    );
    near(&value("let A = [1 2; 3 4]\n  r ≔ tr A + tr(AA)"), &[5.0 + 29.0]);
    assert!(check_err("let A = [1 2 3; 3 4 5]\n  r ≔ det A").contains("square"));
    assert!(check_err("let u = (1, 2)\n  let v = (3, 4)\n  r ≔ u × v").contains("3 elements"));
    assert!(check_err("r ≔ 2.5!").contains("factorial"));
}

fn det_by_permutations(a: &[[f64; 5]; 5]) -> f64 {
    fn go(a: &[[f64; 5]; 5], row: usize, used: u32) -> f64 {
        if row == 5 {
            return 1.0;
        }
        (0..5)
            .filter(|j| used & (1 << j) == 0)
            .map(|j| {
                // the sign of the columns already used that are on the right
                let inversions = (j + 1..5).filter(|k| used & (1 << k) != 0).count();
                let sign = if inversions % 2 == 0 { 1.0 } else { -1.0 };
                sign * a[row][j] * go(a, row + 1, used | (1 << j))
            })
            .sum()
    }
    go(a, 0, 0)
}

#[test]
fn a_column_by_a_row_is_a_matrix_and_a_row_by_a_column_a_number() {
    let data = "let u = (1, 2)\n  let v = (3, 5)\n  let A = [1 1; 0 1]\n  ";
    near(&value(&format!("{data}r ≔ uvᵀ")), &[3.0, 5.0, 6.0, 10.0]);
    near(&value(&format!("{data}r ≔ uᵀv")), &[13.0]);
    near(&value(&format!("{data}r ≔ Au(vᵀA)")), &[9.0, 24.0, 6.0, 16.0]);
    // the power of the parentheses alone
    near(&value("let P = 3\n  r ≔ P(1 + 1)²"), &[12.0]);
}

#[test]
fn parentheses_after_a_power_are_a_factor() {
    let data = "let a = 2\n  let n = 3\n  let b = 5\n  ";
    for (formula, expected) in [
        ("a^n (b − 1)", 32.0),
        ("a^n(b − 1)", 32.0),
        ("a^−n (b − 1)", 0.5),
        ("b + a^n (b − 1)", 37.0),
        ("a^{n (b − 3)}", 64.0),
        ("Σ_{k=1}^n (k + b)", 21.0),
        ("Σ_{k=1}^n a^k (b − 1)", 56.0),
    ] {
        near(&value(&format!("{data}r ≔ {formula}")), &[expected]);
    }
    // a function keeps its argument
    near(&value("let a = 2\n  let x ∈ ℝ\n  f(x) ≔ x + 1\n  r ≔ a^f(2)"), &[8.0]);
    near(&value("let a = 2\n  r ≔ a^abs(−3)"), &[8.0]);
}

#[test]
fn norms_by_their_subscript() {
    near(
        &value("let x = (1, −2, 2)\n  r ≔ (‖x‖, ‖x‖₂, ‖x‖₁, ‖x‖_∞, ‖x‖²)"),
        &[3.0, 3.0, 5.0, 2.0, 9.0],
    );
    near(&value("let A = [1 −2; 3 4]\n  r ≔ (‖A‖₁, ‖A‖_∞)"), &[6.0, 7.0]);
}

#[test]
fn what_can_be_read_in_two_ways_is_an_error() {
    for (formula, writings) in [
        ("r ≔ 1/2πx", ["/(2 πx)", "/2 · πx"]),
        ("r ≔ sin x y", ["sin(x y)", "sin(x) y"]),
        ("r ≔ cos 2x/y", ["cos(2x /y)", "cos(2x) /y"]),
    ] {
        let e = check_err(&format!("let x = 1\n  let y = 2\n  let A = [1 2; 3 4]\n  {formula}"));
        assert!(
            e.contains("M036") && writings.iter().all(|w| e.contains(w)),
            "{formula}: {e}"
        );
    }
}

/// `A²` of a square matrix is `A A`, `|A|` its determinant and `I` beside it its identity, as in a book (Language.md 2.5);
/// of an array that is not a square matrix they stay element by element. Values by hand.
#[test]
fn a_square_matrix_has_its_power_its_determinant_and_its_identity() {
    let a = "let A = [1 2; 3 4]\n  ";
    near(&value(&format!("{a}r ≔ A²")), &[7.0, 10.0, 15.0, 22.0]);
    near(&value(&format!("{a}r ≔ A³")), &[37.0, 54.0, 81.0, 118.0]);
    near(&value(&format!("{a}r ≔ A^{{−2}} A²")), &[1.0, 0.0, 0.0, 1.0]);
    near(&value(&format!("{a}r ≔ |A|")), &[-2.0]);
    near(&value(&format!("{a}r ≔ abs(A − 2I)")), &[1.0, 2.0, 3.0, 2.0]);
    near(&value(&format!("{a}r ≔ A ⊙ A")), &[1.0, 4.0, 9.0, 16.0]);
    near(
        &value("let B = [1 2 3; 4 5 6]\n  r ≔ B²"),
        &[1.0, 4.0, 9.0, 16.0, 25.0, 36.0],
    );
    near(
        &value("let B = [1 −2 3; 4 5 −6]\n  r ≔ |B|"),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
}

/// `e^A` of a square matrix is the exponential of the matrix, `exp(A)` that of its elements (Language.md 2.5): a quarter turn,
/// by hand; and an array that is not a square matrix keeps the exponential of its elements.
#[test]
fn e_to_a_square_matrix_is_the_exponential_of_the_matrix() {
    let e = std::f64::consts::E;
    let turn = "let J = [0 1; −1 0]\n  let v = (1, 0)\n  t ≔ π/2\n  ";
    near(&value(&format!("{turn}r ≔ e^{{J t}}")), &[0.0, 1.0, -1.0, 0.0]);
    // a factor of a product: a matrix by a vector, not element by element
    near(&value(&format!("{turn}r ≔ e^{{J t}} v")), &[0.0, -1.0]);
    near(
        &value(&format!("{turn}r ≔ e^{{−J t}} e^{{J t}}")),
        &[1.0, 0.0, 0.0, 1.0],
    );
    near(&value("let J = [0 1; 0 0]\n  r ≔ e^J"), &[1.0, 1.0, 0.0, 1.0]);
    near(&value("let J = [0 1; 0 0]\n  r ≔ expm(J)"), &[1.0, 1.0, 0.0, 1.0]);
    near(&value("let J = [0 1; 0 0]\n  r ≔ exp(J)"), &[1.0, e, 1.0, 1.0]);
    near(&value("let B = [0 1 0; 0 0 1]\n  r ≔ e^B"), &[1.0, e, 1.0, 1.0, 1.0, e]);
    near(&value("let v = (0, 1)\n  r ≔ e^v"), &[1.0, e]);
    // two sets with as many members are two axes
    let vocab = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let operation = |axes: &str| {
        let src = format!(
            "definition D : LinearAlgebra, Analysis\n  let I = {{a, b}},  K = {{c, d}}\n  let M ∈ ℝ^{{{axes}}}\n  r ≔ e^M\n"
        );
        let xml = translate(&src, "t.math", &vocab, &Options::default())
            .unwrap_or_else(|d| panic!("{d:?}"))
            .xml;
        (xml.contains("\"TtMatrixExp\""), xml.contains("\"TtTensorExp\""))
    };
    assert_eq!(operation("I×I"), (true, false));
    assert_eq!(operation("I×K"), (false, true));
}
