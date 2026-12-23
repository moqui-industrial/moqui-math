//! The activations, reductions, shapes, classes, losses, arrays and grids that Candle has and the language gained (Language.md 8.4):
//! values and derivatives against closed forms written here, and what each refuses.

mod common;

use common::ir_of;
use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use math_lang::{Options, translate};
use std::path::{Path, PathBuf};

fn component() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run_on(engine: &str, src: &str, given: &[(&str, TensorData)]) -> Result<Outputs, MathError> {
    let seed = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    let request = PlanRequest {
        model_id: Some("d".to_string()),
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let mut inputs = Inputs::default();
    for (name, t) in given {
        inputs.tensors.insert(name.to_string(), t.clone());
    }
    ProviderRegistry::with_builtin_pure_rust()
        .get(engine)
        .unwrap()
        .compile(&ir_of(src), &request)?
        .execute(&inputs, &RunBudget::new(60, 1 << 30))
}

fn t(shape: &[usize], data: &[f64]) -> TensorData {
    TensorData::new(shape.to_vec(), data.to_vec()).unwrap()
}

fn close(what: &str, got: &TensorData, shape: &[usize], want: &[f64]) {
    assert_eq!(got.shape, shape, "{what}: shape");
    for (k, (g, w)) in got.data.iter().zip(want).enumerate() {
        let same = g == w || (g - w).abs() <= 1e-13 * w.abs().max(1.0);
        assert!(same, "{what}[{k}]: {g} ≠ {w}");
    }
}

/// The codes the translation gives a text.
fn refused_in_text(src: &str) -> Vec<String> {
    let vocab = SeedVocabulary::load_from_component_dir(&component()).unwrap();
    match translate(src, "test.math", &vocab, &Options::default()) {
        Ok(_) => Vec::new(),
        Err(d) => d.iter().map(|d| d.code.to_string()).collect(),
    }
}

const LAMBDA: f64 = 1.0507009873554804934193349852946;
const ALPHA: f64 = 1.6732632423543772848170429916717;

/// SELU, Mish and the hard sigmoid at points on both sides, at the corners and where eˣ leaves the numbers, with their
/// derivatives; in the reference executor and in argmin's walk (the faer engine runs the reference operations).
#[test]
fn the_activations_and_their_derivatives() {
    let points = [-800.0, -50.0, -3.0, -0.5, 0.0, 0.75, 2.0, 50.0, 800.0];
    let selu = |x: f64| if x > 0.0 { LAMBDA * x } else { LAMBDA * ALPHA * x.exp_m1() };
    let selu_d = |x: f64| if x > 0.0 { LAMBDA } else { LAMBDA * ALPHA * x.exp() };
    // ln(1 + eˣ) and its derivative σ(x), each in the form that keeps its digits
    let softplus = |x: f64| if x > 0.0 { x + (-x).exp().ln_1p() } else { x.exp().ln_1p() };
    let sigma = |x: f64| if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { x.exp() / (1.0 + x.exp()) };
    let mish = |x: f64| x * softplus(x).tanh();
    let mish_d = |x: f64| {
        let th = softplus(x).tanh();
        th + x * (1.0 - th * th) * sigma(x)
    };
    let hard = |x: f64| (x / 6.0 + 0.5).clamp(0.0, 1.0);
    let hard_d = |x: f64| if x > -3.0 && x < 3.0 { 1.0 / 6.0 } else { 0.0 };
    for (call, f, d) in [
        ("selu", &selu as &dyn Fn(f64) -> f64, &selu_d as &dyn Fn(f64) -> f64),
        ("mish", &mish, &mish_d),
        ("hard_sigmoid", &hard, &hard_d),
    ] {
        let src = format!(
            "definition D : LinearAlgebra, Analysis\n  let x ∈ ℝ^9\n  y ≔ {call}(x)\n  s(x) ≔ sum({call}(x))\n  g ≔ gradient(s, x)\nmodel d ≔ D\n"
        );
        let out = run_on("MmsmReference", &src, &[("x", t(&[9], &points))]).unwrap_or_else(|e| panic!("{call}: {e:?}"));
        let values: Vec<f64> = points.iter().map(|&x| f(x)).collect();
        close(call, &out.tensors["y"], &[9], &values);
        // at the corners of the hard sigmoid (±3) the side is a choice: those two are left out
        let slopes: Vec<f64> = points.iter().map(|&x| d(x)).collect();
        for (k, &x) in points.iter().enumerate() {
            if call == "hard_sigmoid" && x.abs() == 3.0 {
                continue;
            }
            let g = out.tensors["g"].data[k];
            assert!((g - slopes[k]).abs() <= 1e-12 * slopes[k].abs().max(1.0), "{call}′({x}): {g} ≠ {}", slopes[k]);
        }
    }
}

/// PReLU with a slope for each channel and with one for all, and its derivative with respect to the slopes: Σ of the
/// negative elements of each channel; SwiGLU of a row, by hand.
#[test]
fn prelu_and_swiglu() {
    let src = "definition D : LinearAlgebra, Analysis
  let x ∈ ℝ^{2×2×2},  a ∈ ℝ^2,  c ∈ ℝ,  m ∈ ℝ^{1×4}
  p ≔ prelu(x; weight = a)
  q ≔ PReLU(x; weight = c)
  s(a) ≔ sum(prelu(x; weight = a))
  g ≔ gradient(s, a)
  w ≔ swiglu(m)
model d ≔ D
";
    let x = [1.0, -2.0, -3.0, 4.0, -5.0, 6.0, 7.0, -8.0];
    let out = run_on(
        "MmsmReference",
        src,
        &[("x", t(&[2, 2, 2], &x)), ("a", t(&[2], &[0.1, 0.5])), ("c", t(&[], &[0.25])), ("m", t(&[1, 4], &[1.0, -2.0, 3.0, 0.5]))],
    )
    .unwrap();
    // channel 1 is x[:, 1, :] = (1, −2) and (−5, 6); channel 2 is (−3, 4) and (7, −8)
    close("prelu", &out.tensors["p"], &[2, 2, 2], &[1.0, -0.2, -1.5, 4.0, -0.5, 6.0, 7.0, -4.0]);
    close("PReLU", &out.tensors["q"], &[2, 2, 2], &[1.0, -0.5, -0.75, 4.0, -1.25, 6.0, 7.0, -2.0]);
    close("prelu′", &out.tensors["g"], &[2], &[-7.0, -11.0]);
    let silu = |v: f64| v / (1.0 + (-v).exp());
    close("swiglu", &out.tensors["w"], &[1, 2], &[silu(1.0) * 3.0, silu(-2.0) * 0.5]);
}

/// logsumexp of all, along an axis, of values far apart, of −∞ and of +∞, and its derivative, the softmax.
#[test]
fn logsumexp_keeps_its_digits() {
    let src = "definition D : LinearAlgebra, Analysis
  let x ∈ ℝ^{2×3},  u ∈ ℝ^3,  v ∈ ℝ^2
  a ≔ logsumexp(x)
  b ≔ logsumexp(x; dim = 2)
  c ≔ logsumexp(u)
  e ≔ logsumexp(v)
  s(x) ≔ logsumexp(x)
  g ≔ gradient(s, x)
model d ≔ D
";
    let x = [1.0, 2.0, 3.0, 1000.0, 1000.0, -1000.0];
    let inf = f64::INFINITY;
    let out = run_on(
        "MmsmReference",
        src,
        &[("x", t(&[2, 3], &x)), ("u", t(&[3], &[-inf, -inf, -inf])), ("v", t(&[2], &[inf, 1.0]))],
    )
    .unwrap();
    let row1 = 3.0 + ((-2.0f64).exp() + (-1.0f64).exp() + 1.0).ln();
    let row2 = 1000.0 + 2f64.ln();
    close("logsumexp(x)", &out.tensors["a"], &[], &[row2]);
    close("logsumexp(x; dim = 2)", &out.tensors["b"], &[2], &[row1, row2]);
    close("logsumexp(−∞)", &out.tensors["c"], &[], &[-inf]);
    close("logsumexp(+∞)", &out.tensors["e"], &[], &[inf]);
    close("logsumexp′", &out.tensors["g"], &[2, 3], &[0.0, 0.0, 0.0, 0.5, 0.5, 0.0]);
}

/// argsort keeps the order of equal elements; stack, roll and one_hot by hand.
#[test]
fn argsort_stack_roll_and_one_hot() {
    let src = "definition D : LinearAlgebra, Analysis
  let z ∈ ℝ^{2×4},  p, q ∈ ℝ^{2},  r ∈ ℝ^{2×3},  y ∈ ℤ^3,  k ∈ 𝔹^3
  i ≔ argsort(z)
  j ≔ argsort(z; descending = 1)
  h ≔ argsort(z; dim = 1)
  s ≔ stack(p, q)
  t ≔ stack(p, q; dim = 2)
  o ≔ roll(r; shifts = 1, dims = 2)
  n ≔ roll(r; shifts = (−1, 1), dims = (1, 2))
  f ≔ roll(r; shifts = 2)
  e ≔ one_hot(y; classes = 3)
  b ≔ one_hot(k; classes = 2)
model d ≔ D
";
    let out = run_on(
        "MmsmReference",
        src,
        &[
            ("z", t(&[2, 4], &[2.0, 1.0, 2.0, 0.0, -1.0, 5.0, 5.0, -1.0])),
            ("p", t(&[2], &[1.0, 2.0])),
            ("q", t(&[2], &[3.0, 4.0])),
            ("r", t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            ("y", t(&[3], &[2.0, 1.0, 3.0])),
            ("k", t(&[3], &[1.0, 0.0, 1.0])),
        ],
    )
    .unwrap();
    close("argsort", &out.tensors["i"], &[2, 4], &[4.0, 2.0, 1.0, 3.0, 1.0, 4.0, 2.0, 3.0]);
    close("argsort descending", &out.tensors["j"], &[2, 4], &[1.0, 3.0, 2.0, 4.0, 2.0, 3.0, 1.0, 4.0]);
    close("argsort dim = 1", &out.tensors["h"], &[2, 4], &[2.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0]);
    close("stack", &out.tensors["s"], &[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    close("stack dim = 2", &out.tensors["t"], &[2, 2], &[1.0, 3.0, 2.0, 4.0]);
    close("roll", &out.tensors["o"], &[2, 3], &[3.0, 1.0, 2.0, 6.0, 4.0, 5.0]);
    close("roll two axes", &out.tensors["n"], &[2, 3], &[6.0, 4.0, 5.0, 3.0, 1.0, 2.0]);
    close("roll without dims", &out.tensors["f"], &[2, 3], &[5.0, 6.0, 1.0, 2.0, 3.0, 4.0]);
    close("one_hot", &out.tensors["e"], &[3, 3], &[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    close("one_hot of 𝔹", &out.tensors["b"], &[3, 2], &[0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
}

/// nll_loss with weights, its mean over the weights picked; huber_loss inside and outside δ, with its derivative.
#[test]
fn nll_and_huber_losses() {
    let src = "definition D : LinearAlgebra, Analysis
  let z ∈ ℝ^{3×2},  y ∈ ℤ^3,  w ∈ ℝ^2,  p, q ∈ ℝ^4
  n ≔ nll_loss(z, y; weights = w)
  m ≔ nll_loss(z, y; reduction = \"none\")
  c ≔ cross_entropy(z, y)
  l ≔ nll_loss(log_softmax(z; dim = 2), y)
  h ≔ huber_loss(p, q; delta = 1.5, reduction = \"none\")
  s(p) ≔ huber_loss(p, q; delta = 1.5, reduction = \"sum\")
  g ≔ gradient(s, p)
model d ≔ D
";
    let out = run_on(
        "MmsmReference",
        src,
        &[
            ("z", t(&[3, 2], &[-0.5, -1.0, -2.0, -0.25, -0.75, -3.0])),
            ("y", t(&[3], &[1.0, 2.0, 2.0])),
            ("w", t(&[2], &[2.0, 0.5])),
            ("p", t(&[4], &[0.0, 1.0, 4.0, -3.0])),
            ("q", t(&[4], &[0.0, 0.0, 1.0, 0.0])),
        ],
    )
    .unwrap();
    // −(2·−0.5 + 0.5·−0.25 + 0.5·−3) / (2 + 0.5 + 0.5)
    close("nll_loss weighted", &out.tensors["n"], &[], &[2.625 / 3.0]);
    close("nll_loss none", &out.tensors["m"], &[3], &[0.5, 0.25, 3.0]);
    close("cross_entropy = nll_loss of log_softmax", &out.tensors["l"], &[], &out.tensors["c"].data);
    // d = 0, 1, 3, −3: ½d² inside 1.5, 1.5(|d| − 0.75) outside
    close("huber_loss", &out.tensors["h"], &[4], &[0.0, 0.5, 3.375, 3.375]);
    close("huber_loss′", &out.tensors["g"], &[4], &[0.0, 1.0, 1.5, -1.5]);
}

/// What the text refuses (M004, M007) and what the run refuses (E014, E019).
/// `zeros`, `ones`, `full` with its derivative through the number it fills with, `arange` up and down, and the grids of
/// `meshgrid` in both indexings, by hand.
#[test]
fn arrays_of_known_numbers_and_grids() {
    let src = "definition D : LinearAlgebra, Analysis
  let x ∈ ℝ^3,  y ∈ ℝ^2,  c ∈ ℝ
  Z ≔ zeros(2, 3)
  O ≔ ones(4)
  F ≔ full(c; shape = (2, 2))
  r ≔ arange(0, 1; step = 0.25)
  q ≔ arange(5, 0; step = -2)
  n ≔ arange(3, 6)
  X Y ≔ meshgrid(x, y)
  U V ≔ meshgrid(x, y; indexing = \"xy\")
  f(c) ≔ sum(full(c; shape = (2, 3)))
  g ≔ gradient(f, c)
model d ≔ D
";
    let out = run_on(
        "MmsmReference",
        src,
        &[("x", t(&[3], &[1.0, 2.0, 3.0])), ("y", t(&[2], &[10.0, 20.0])), ("c", t(&[], &[2.5]))],
    )
    .unwrap();
    close("zeros", &out.tensors["Z"], &[2, 3], &[0.0; 6]);
    close("ones", &out.tensors["O"], &[4], &[1.0; 4]);
    close("full", &out.tensors["F"], &[2, 2], &[2.5; 4]);
    close("arange up", &out.tensors["r"], &[4], &[0.0, 0.25, 0.5, 0.75]);
    close("arange down", &out.tensors["q"], &[3], &[5.0, 3.0, 1.0]);
    close("arange of step 1", &out.tensors["n"], &[3], &[3.0, 4.0, 5.0]);
    close("meshgrid ij, x", &out.tensors["X"], &[3, 2], &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
    close("meshgrid ij, y", &out.tensors["Y"], &[3, 2], &[10.0, 20.0, 10.0, 20.0, 10.0, 20.0]);
    close("meshgrid xy, x", &out.tensors["U"], &[2, 3], &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    close("meshgrid xy, y", &out.tensors["V"], &[2, 3], &[10.0, 10.0, 10.0, 20.0, 20.0, 20.0]);
    close("full′", &out.tensors["g"], &[], &[6.0]);
}

/// `to_dtype` to each type, against roundings computed apart (Python's `struct`, and the bits of BF16 rounded by hand):
/// ties to even, overflow, numbers below the smallest of F16, toward zero for integers; the derivative 1 through a
/// floating type and 0 through an integer type; a value outside an integer type refused.
#[test]
fn to_dtype_rounds_to_each_type() {
    let x = [1.0 / 3.0, 65519.0, 65520.0, 1e-8, -2.7, 300.5, 1.00390625, 1.01171875];
    let inf = f64::INFINITY;
    let want: [(&str, [f64; 8]); 4] = [
        ("F32", [0.3333333432674408, 65519.0, 65520.0, 9.99999993922529e-09, -2.700000047683716, 300.5, 1.00390625, 1.01171875]),
        ("F16", [0.333251953125, 65504.0, inf, 0.0, -2.69921875, 300.5, 1.00390625, 1.01171875]),
        ("BF16", [0.333984375, 65536.0, 65536.0, 1.0011717677116394e-08, -2.703125, 300.0, 1.0, 1.015625]),
        ("I64", [0.0, 65519.0, 65520.0, 0.0, -2.0, 300.0, 1.0, 1.0]),
    ];
    for (dtype, values) in want {
        let src = format!(
            "definition D : LinearAlgebra, Analysis\n  let x ∈ ℝ^8\n  y ≔ to_dtype(x; dtype = \"{dtype}\")\n  s(x) ≔ sum(to_dtype(x; dtype = \"{dtype}\"))\n  g ≔ gradient(s, x)\nmodel d ≔ D\n"
        );
        let out = run_on("MmsmReference", &src, &[("x", t(&[8], &x))]).unwrap_or_else(|e| panic!("{dtype}: {e:?}"));
        close(dtype, &out.tensors["y"], &[8], &values);
        let slope = if dtype == "I64" { 0.0 } else { 1.0 };
        close(&format!("{dtype}′"), &out.tensors["g"], &[8], &[slope; 8]);
    }
    let src = "definition D : LinearAlgebra, Analysis\n  let x ∈ ℝ^3\n  y ≔ to_dtype(x; dtype = \"U8\")\nmodel d ≔ D\n";
    let out = run_on("MmsmReference", src, &[("x", t(&[3], &[-0.5, 255.9, 7.0]))]).unwrap();
    close("U8", &out.tensors["y"], &[3], &[0.0, 255.0, 7.0]);
    for bad in [256.0, -1.0, f64::NAN] {
        let e = run_on("MmsmReference", src, &[("x", t(&[3], &[0.0, bad, 1.0]))]).unwrap_err();
        assert!(e.code.as_deref() == Some("E014") && e.message.to_string().contains("is not a value of U8"), "{bad}: {e:?}");
    }
}

/// The transposed convolutions by hand: each element of x spreads the kernel over the output, s apart; padding cuts
/// both ends, output_padding adds at the end, dilation spaces the taps; a bias, groups, several output channels, 2-D
/// and 3-D; the derivative with respect to x is the sum of the kernel each element spreads.
#[test]
fn transposed_convolutions_by_hand() {
    let src = "definition D : LinearAlgebra, Analysis
  let x ∈ ℝ^{1×3},  W ∈ ℝ^{1×1×2},  b ∈ ℝ^1,  G ∈ ℝ^{2×1×1},  z ∈ ℝ^{2×2},  V ∈ ℝ^{1×2×1},  q ∈ ℝ^{1×2×2},  K ∈ ℝ^{1×1×2×2},  r ∈ ℝ^{1×1×1×2},  L ∈ ℝ^{1×1×1×1×2}
  y1 ≔ conv_transpose1d(x; weight = W, stride = 2)
  y2 ≔ conv_transpose1d(x; weight = W)
  y3 ≔ conv_transpose1d(x; weight = W, padding = 1)
  y4 ≔ conv_transpose1d(x; weight = W, stride = 2, output_padding = 1)
  y5 ≔ conv_transpose1d(x; weight = W, dilation = 2)
  y6 ≔ conv_transpose1d(x; weight = W, bias = b, stride = 2)
  y7 ≔ conv_transpose1d(z; weight = G, groups = 2)
  y8 ≔ conv_transpose1d(x[:, 1:2]; weight = V)
  y9 ≔ conv_transpose2d(q; weight = K)
  y10 ≔ conv_transpose3d(r; weight = L)
  f(x) ≔ sum(conv_transpose1d(x; weight = W, stride = 2))
  g ≔ gradient(f, x)
model d ≔ D
";
    let out = run_on(
        "MmsmReference",
        src,
        &[
            ("x", t(&[1, 3], &[1.0, 2.0, 3.0])),
            ("W", t(&[1, 1, 2], &[1.0, 10.0])),
            ("b", t(&[1], &[0.5])),
            ("G", t(&[2, 1, 1], &[2.0, 3.0])),
            ("z", t(&[2, 2], &[1.0, 2.0, 3.0, 4.0])),
            ("V", t(&[1, 2, 1], &[2.0, 5.0])),
            ("q", t(&[1, 2, 2], &[1.0, 2.0, 3.0, 4.0])),
            ("K", t(&[1, 1, 2, 2], &[1.0, 1.0, 1.0, 1.0])),
            ("r", t(&[1, 1, 1, 2], &[1.0, 2.0])),
            ("L", t(&[1, 1, 1, 1, 2], &[1.0, -1.0])),
        ],
    )
    .unwrap();
    close("stride 2", &out.tensors["y1"], &[1, 6], &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0]);
    close("stride 1", &out.tensors["y2"], &[1, 4], &[1.0, 12.0, 23.0, 30.0]);
    close("padding 1", &out.tensors["y3"], &[1, 2], &[12.0, 23.0]);
    close("output padding 1", &out.tensors["y4"], &[1, 7], &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 0.0]);
    close("dilation 2", &out.tensors["y5"], &[1, 5], &[1.0, 2.0, 13.0, 20.0, 30.0]);
    close("bias", &out.tensors["y6"], &[1, 6], &[1.5, 10.5, 2.5, 20.5, 3.5, 30.5]);
    close("groups 2", &out.tensors["y7"], &[2, 2], &[2.0, 4.0, 9.0, 12.0]);
    close("two output channels", &out.tensors["y8"], &[2, 2], &[2.0, 4.0, 5.0, 10.0]);
    close("2-D", &out.tensors["y9"], &[1, 3, 3], &[1.0, 3.0, 2.0, 4.0, 10.0, 6.0, 3.0, 7.0, 4.0]);
    close("3-D", &out.tensors["y10"], &[1, 1, 1, 3], &[1.0, 1.0, -2.0]);
    close("derivative", &out.tensors["g"], &[1, 3], &[11.0, 11.0, 11.0]);
}

/// `lstm` and `gru` against the formulas of torch evaluated apart (a plain Python script of the steps), with and without
/// biases and starting states, the cell states, a batch, `b_U` inside the reset product of `gru`, and the derivative
/// through x against central differences of the same script.
#[test]
fn recurrent_layers_by_hand() {
    let src = "definition D : LinearAlgebra, Analysis
  let x ∈ ℝ^{2×2},  W ∈ ℝ^{4×2},  U ∈ ℝ^{4×1},  b ∈ ℝ^4,  b_U ∈ ℝ^4,  h₀ ∈ ℝ^1,  c₀ ∈ ℝ^1
  let V ∈ ℝ^{3×2},  R ∈ ℝ^{3×1},  a ∈ ℝ^3,  a_U ∈ ℝ^3,  z ∈ ℝ^{2×1×2},  s ∈ ℝ^{2×1}
  y1 ≔ lstm(x; W, U, b, b_U)
  y2 ≔ lstm(x; W, U, b, b_U, output = \"cell\")
  y3 ≔ lstm(x; weight = W, recurrent = U, hidden = h₀, cell = c₀)
  y4 ≔ gru(x; weight = V, recurrent = R, bias = a, recurrent_bias = a_U)
  y5 ≔ gru(x; weight = V, recurrent = R, bias = a_U, recurrent_bias = a)
  y6 ≔ gru(z; weight = V, recurrent = R, bias = a, recurrent_bias = a_U, hidden = s)
  f(x) ≔ sum(lstm(x; W, U, b, b_U))
  g ≔ gradient(f, x)
model d ≔ D
";
    let out = run_on(
        "MmsmReference",
        src,
        &[
            ("x", t(&[2, 2], &[1.0, -1.0, 0.5, 2.0])),
            ("W", t(&[4, 2], &[0.1, 0.2, 0.3, -0.1, 0.5, 0.4, -0.2, 0.3])),
            ("U", t(&[4, 1], &[0.6, -0.4, 0.2, 0.1])),
            ("b", t(&[4], &[0.1, 0.0, -0.2, 0.2])),
            ("b_U", t(&[4], &[0.05, 0.1, 0.0, -0.05])),
            ("h₀", t(&[1], &[0.5])),
            ("c₀", t(&[1], &[-0.3])),
            ("V", t(&[3, 2], &[0.2, -0.1, 0.4, 0.3, -0.3, 0.5])),
            ("R", t(&[3, 1], &[0.5, -0.2, 0.7])),
            ("a", t(&[3], &[0.1, -0.1, 0.2])),
            ("a_U", t(&[3], &[0.0, 0.05, -0.3])),
            ("z", t(&[2, 1, 2], &[1.0, -1.0, 0.5, 2.0])),
            ("s", t(&[2, 1], &[0.2, -0.4])),
        ],
    )
    .unwrap();
    close("lstm", &out.tensors["y1"], &[2, 1], &[-0.02109705856346487, 0.25864991947205945]);
    close("lstm cells", &out.tensors["y2"], &[2, 1], &[-0.05107958775809215, 0.41648154032897966]);
    close("lstm from h₀ and c₀", &out.tensors["y3"], &[2, 1], &[-0.021946992227250245, 0.2604916277411625]);
    close("gru", &out.tensors["y4"], &[2, 1], &[-0.31808602693582444, -0.014851073805369014]);
    close("gru, biases swapped", &out.tensors["y5"], &[2, 1], &[-0.3671769684487758, -0.10849711559251946]);
    close("gru batch", &out.tensors["y6"], &[2, 1, 1], &[-0.20004458634935027, -0.07880802611903695]);
    let differences = [0.18855078314783388, 0.14235770022935634, 0.08254710034127921, 0.11983650299030034];
    let g = &out.tensors["g"];
    assert_eq!(g.shape, [2, 2]);
    for (k, (got, want)) in g.data.iter().zip(differences).enumerate() {
        assert!((got - want).abs() <= 1e-8, "derivative [{k}]: {got} ≠ {want}");
    }
}

/// `gumbel_softmax` is softmax((x − ln E) / τ) with E the draws of `random` of the same seed and stream, run apart;
/// `hard = 1` is one-hot at its largest element with the derivative of the soft value.
#[test]
fn gumbel_softmax_from_the_draws_of_random() {
    let x = [0.5, -1.0, 2.0, 0.0, 1.0, 1.5];
    let draws = run_on(
        "MmsmReference",
        "definition D : LinearAlgebra, Analysis
  E ≔ random(7; distribution = exponential(1), shape = (2, 3), stream = 4)
model d ≔ D
",
        &[],
    )
    .unwrap();
    let e = &draws.tensors["E"].data;
    let src = "definition D : LinearAlgebra, Analysis
  let x ∈ ℝ^{2×3},  c ∈ ℝ^{2×3}
  y ≔ gumbel_softmax(x; seed = 7, temperature = 0.5, stream = 4)
model d ≔ D
";
    let out = run_on("MmsmReference", src, &[("x", t(&[2, 3], &x))]).unwrap();
    let mut want = Vec::new();
    for row in 0..2 {
        let z: Vec<f64> = (0..3).map(|k| (x[row * 3 + k] - e[row * 3 + k].ln()) / 0.5).collect();
        let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = z.iter().map(|v| (v - m).exp()).sum();
        want.extend(z.iter().map(|v| (v - m).exp() / total));
    }
    let y = &out.tensors["y"];
    assert_eq!(y.shape, [2, 3]);
    for (k, (got, w)) in y.data.iter().zip(&want).enumerate() {
        assert!((got - w).abs() <= 1e-14, "soft [{k}]: {got} ≠ {w}");
    }
    // one-hot at the largest soft value; its derivative is the one of the soft value
    let src = "definition D : LinearAlgebra, Analysis
  let x ∈ ℝ^{2×3},  c ∈ ℝ^{2×3}
  y ≔ gumbel_softmax(x; seed = 7, temperature = 0.5, stream = 4, hard = 1)
  f(x) ≔ sum(c ⊙ gumbel_softmax(x; seed = 7, temperature = 0.5, stream = 5, hard = 1))
  gf ≔ gradient(f, x)
model d ≔ D
";
    let c = [1.0, 2.0, 3.0, -1.0, 0.5, 4.0];
    let out = run_on("MmsmReference", src, &[("x", t(&[2, 3], &x)), ("c", t(&[2, 3], &c))]).unwrap();
    for row in 0..2 {
        let lane = &want[row * 3..row * 3 + 3];
        let top = (0..3).fold(0, |b, k| if lane[k] > lane[b] { k } else { b });
        let got = &out.tensors["y"].data[row * 3..row * 3 + 3];
        let one_hot: Vec<f64> = (0..3).map(|k| if k == top { 1.0 } else { 0.0 }).collect();
        assert_eq!(got, one_hot.as_slice(), "hard row {row}");
    }
    let soft = "definition D : LinearAlgebra, Analysis
  let x ∈ ℝ^{2×3},  c ∈ ℝ^{2×3}
  f(x) ≔ sum(c ⊙ gumbel_softmax(x; seed = 7, temperature = 0.5, stream = 5))
  gf ≔ gradient(f, x)
model d ≔ D
";
    let through = run_on("MmsmReference", soft, &[("x", t(&[2, 3], &x)), ("c", t(&[2, 3], &c))]).unwrap();
    close("derivative of the one-hot value", &out.tensors["gf"], &[2, 3], &through.tensors["gf"].data);
    assert!(through.tensors["gf"].data.iter().any(|v| v.abs() > 1e-3), "a derivative that is not zero");
}

/// `gated_delta_net` against the rule evaluated apart (a plain Python script of it): two value heads reading one key
/// head, with and without a starting state, ε, scale and the sigmoid gate, the state after the last token, and the
/// derivative through q against central differences of the same script.
#[test]
fn gated_delta_rule_by_hand() {
    let src = "definition D : LinearAlgebra, Analysis
  let q ∈ ℝ^{3×1×2},  k ∈ ℝ^{3×1×2},  v ∈ ℝ^{3×2×2},  b ∈ ℝ^{3×2},  a ∈ ℝ^{3×2},  d ∈ ℝ^2,  A ∈ ℝ^2,  z ∈ ℝ^{3×2×2},  w ∈ ℝ^2,  S₀ ∈ ℝ^{2×2×2}
  o1 ≔ gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w)
  s1 ≔ gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w, output = \"state\")
  o2 ≔ gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w, state = S₀, eps = 0.001, scale = 0.5, gate_activation = \"sigmoid\")
  s2 ≔ gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w, state = S₀, eps = 0.001, scale = 0.5, gate_activation = \"sigmoid\", output = \"state\")
  f(q) ≔ sum(gated_delta_net(q; key = k, value = v, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w))
  g ≔ gradient(f, q)
model d ≔ D
";
    let out = run_on(
        "MmsmReference",
        src,
        &[
            ("q", t(&[3, 1, 2], &[0.5, -0.2, 0.1, 0.9, -0.7, 0.3])),
            ("k", t(&[3, 1, 2], &[0.3, 0.4, -0.6, 0.2, 0.8, -0.1])),
            ("v", t(&[3, 2, 2], &[1.0, -0.5, 0.2, 0.3, 0.4, 0.6, -0.9, 0.1, -0.3, 0.7, 0.5, -0.2])),
            ("b", t(&[3, 2], &[0.2, -0.4, 1.0, 0.3, -0.5, 0.8])),
            ("a", t(&[3, 2], &[0.1, -0.3, 0.4, 0.2, -0.2, 0.6])),
            ("d", t(&[2], &[0.05, -0.1])),
            ("A", t(&[2], &[-0.5, -1.2])),
            ("z", t(&[3, 2, 2], &[0.3, -0.6, 1.1, 0.2, -0.4, 0.9, 0.5, -0.7, 0.8, 0.1, -0.2, 0.4])),
            ("w", t(&[2], &[1.2, 0.8])),
            ("S₀", t(&[2, 2, 2], &[0.1, -0.2, 0.3, 0.05, -0.1, 0.2, 0.0, 0.4])),
        ],
    )
    .unwrap();
    close(
        "outputs",
        &out.tensors["o1"],
        &[3, 2, 2],
        &[
            0.26156224884872853, 0.10756275948301584, 0.7757934957414212, 0.10337206224673834, -0.2684811897458433,
            -0.12259416346965768, -0.42947200159075505, -0.15286603129396342, 0.9147060880458657, -0.012799338666628888,
            0.1434755160312189, 0.09314865123008897,
        ],
    );
    close(
        "state",
        &out.tensors["s1"],
        &[2, 2, 2],
        &[
            -0.16665069563459622, 0.04012323671231688, 0.294770400901125, -0.057246093652518974, 0.3890158763882533,
            -0.13866466598753174, -0.07107749729601635, 0.03480789170559187,
        ],
    );
    close(
        "outputs from a state, sigmoid gate",
        &out.tensors["o2"],
        &[3, 2, 2],
        &[
            0.4044702252700421, -0.3335702989075653, -0.3409116763457128, 0.17057480853718368, 0.6635373278778764,
            -0.08654940830212023, -0.50135174333287, 0.26140853965299876, 1.1007073591889125, -0.09516809139296463,
            -0.698469638423676, 0.23347802260700642,
        ],
    );
    close(
        "state from a state",
        &out.tensors["s2"],
        &[2, 2, 2],
        &[
            -0.15697619982999786, 0.03253170654656273, 0.3431880033040563, -0.04502243539864526, 0.38803937364324526,
            -0.13505564147523433, -0.07103150241462869, 0.053011953804639106,
        ],
    );
    let differences = [0.006496251092613647, 0.016240584432836158, -0.6857669724302795, 0.07619632991229253, 0.006342504077494482, 0.014799176439872497];
    let g = &out.tensors["g"];
    assert_eq!(g.shape, [3, 1, 2]);
    for (k, (got, want)) in g.data.iter().zip(differences).enumerate() {
        assert!((got - want).abs() <= 1e-8, "derivative [{k}]: {got} ≠ {want}");
    }
}

#[test]
fn what_they_refuse() {
    let text = |body: &str| refused_in_text(&format!("definition D : LinearAlgebra, Analysis\n{body}\nmodel d ≔ D\n"));
    assert_eq!(text("  let m ∈ ℝ^{2×3}\n  w ≔ swiglu(m)"), ["M007"]);
    assert_eq!(text("  let x ∈ ℝ^{2×3},  a ∈ ℝ^2\n  p ≔ prelu(x; weight = a)"), ["M004"]);
    assert_eq!(text("  let x ∈ ℝ^{2×3}\n  r ≔ roll(x; shifts = (1, 2), dims = 1)"), ["M007"]);
    assert_eq!(text("  let a ∈ ℝ^2,  b ∈ ℝ^3\n  s ≔ stack(a, b)"), ["M004"]);
    assert_eq!(text("  let y ∈ ℤ^2\n  e ≔ one_hot(y)"), ["M007"]);
    assert_eq!(text("  let z ∈ ℝ^{2×3},  y ∈ ℝ^{2×3}\n  n ≔ nll_loss(z, y)"), ["M004"]);
    assert_eq!(text("  Z ≔ zeros(2, 0)"), ["M007"]);
    assert_eq!(text("  a ≔ arange(1, 1)"), ["M007"]);
    assert_eq!(text("  a ≔ arange(0, 5; step = 0)"), ["M007"]);
    assert_eq!(text("  let x ∈ ℝ^3\n  f ≔ full(x; shape = 2)"), ["M004"]);
    assert_eq!(text("  let x ∈ ℝ^3,  y ∈ ℝ^2\n  X ≔ meshgrid(x, y)"), ["M024"]);
    assert_eq!(text("  let x ∈ ℝ^3,  y ∈ ℝ^2\n  X Y Z ≔ meshgrid(x, y)"), ["M007"]);
    assert_eq!(text("  let m ∈ ℝ^{2×2}\n  X Y ≔ meshgrid(m, m)"), ["M004"]);
    assert_eq!(text("  let x ∈ ℝ^3\n  y ≔ to_dtype(x)"), ["M024"]);
    assert_eq!(text("  let x ∈ ℝ^{1×3},  W ∈ ℝ^{1×1×2}\n  y ≔ conv_transpose1d(x; weight = W, stride = 2, output_padding = 2)"), ["M007"]);
    assert_eq!(text("  let x ∈ ℝ^{2×3},  W ∈ ℝ^{1×1×2}\n  y ≔ conv_transpose1d(x; weight = W)"), ["M007"]);
    assert_eq!(text("  let x ∈ ℝ^{1×3},  W ∈ ℝ^{1×1×2}\n  y ≔ conv_transpose1d(x; weight = W, padding = 3)"), ["M007"]);
    let rnn = "  let x ∈ ℝ^{2×2},  W ∈ ℝ^{4×2},  U ∈ ℝ^{4×1},  V ∈ ℝ^{3×2},  R ∈ ℝ^{3×1},  c ∈ ℝ^1,  B ∈ ℝ^{4×3}\n";
    assert_eq!(text(&format!("{rnn}  y ≔ lstm(x; weight = B, recurrent = U)")), ["M007"]);
    assert_eq!(text(&format!("{rnn}  y ≔ lstm(x; weight = W, recurrent = R)")), ["M007"]);
    assert_eq!(text(&format!("{rnn}  y ≔ lstm(x; weight = W)")), ["M024"]);
    assert_eq!(text(&format!("{rnn}  y ≔ gru(x; weight = V, recurrent = R, output = \"cell\")")), ["M007"]);
    assert_eq!(text(&format!("{rnn}  y ≔ gru(x; weight = V, recurrent = R, cell = c)")), ["M007"]);
    assert_eq!(text(&format!("{rnn}  y ≔ gumbel_softmax(x; seed = 1, temperature = 0)")), ["M007"]);
    assert_eq!(text(&format!("{rnn}  y ≔ gumbel_softmax(x)")), ["M024"]);
    let gdn = "  let q ∈ ℝ^{3×2×2},  k ∈ ℝ^{3×2×2},  v ∈ ℝ^{3×3×2},  u ∈ ℝ^{3×4×2},  b ∈ ℝ^{3×4},  a ∈ ℝ^{3×4},  d ∈ ℝ^4,  A ∈ ℝ^4,  z ∈ ℝ^{3×4×2},  w ∈ ℝ^2,  r ∈ ℝ^3\n";
    let roles = "beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = w";
    assert_eq!(text(&format!("{gdn}  o ≔ gated_delta_net(q; key = k, value = u, {roles})")), Vec::<String>::new());
    assert_eq!(text(&format!("{gdn}  o ≔ gated_delta_net(q; key = k, value = v, {roles})")), ["M007"]);
    assert_eq!(text(&format!("{gdn}  o ≔ gated_delta_net(q; key = k, value = u, beta = b, alpha = a, dt_bias = d, decay = A, gate = z, weight = r)")), ["M007"]);
    assert_eq!(text(&format!("{gdn}  o ≔ gated_delta_net(q; key = k, value = u, beta = b, alpha = a, dt_bias = d, decay = A, gate = z)")), ["M024"]);
    assert_eq!(text(&format!("{gdn}  o ≔ gated_delta_net(q; key = k, value = u, {roles}, eps = 0)")), ["M007"]);
    assert_eq!(text(&format!("{gdn}  o ≔ gated_delta_net(q; key = k, value = u, {roles}, output = \"cell\")")), ["M007"]);
    let run = |body: &str, given: &[(&str, TensorData)]| {
        let src = format!("definition D : LinearAlgebra, Analysis\n{body}\nmodel d ≔ D\n");
        let e = run_on("MmsmReference", &src, given).unwrap_err();
        (e.code.unwrap_or_default(), e.message.to_string())
    };
    let (code, message) = run("  let y ∈ ℤ^2\n  e ≔ one_hot(y; classes = 3)", &[("y", t(&[2], &[1.0, 4.0]))]);
    assert!(code == "E019" && message.contains("4 is not a class, from 1 to 3"), "{code} {message}");
    let (code, message) = run(
        "  let z ∈ ℝ^{2×3},  y ∈ ℤ^2\n  n ≔ nll_loss(z, y)",
        &[("z", t(&[2, 3], &[0.0; 6])), ("y", t(&[2], &[0.0, 1.0]))],
    );
    assert!(code == "E019" && message.contains("TtLossNll") && message.contains("from 1 to 3"), "{code} {message}");
    let (code, message) = run(
        "  let p, q ∈ ℝ^2\n  h ≔ huber_loss(p, q; delta = 0)",
        &[("p", t(&[2], &[0.0, 1.0])), ("q", t(&[2], &[0.0, 0.0]))],
    );
    assert!(code == "E014" && message.contains("`delta` of `huber_loss` is 0"), "{code} {message}");
}
