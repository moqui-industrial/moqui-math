//! Weak forms on a mesh (Language.md 8.15). The expected values are those of scikit-fem on the same irregular meshes
//! (`test/fixtures/fem/fem.py`), and solutions known by hand on the meshes the engine makes.
#![cfg(feature = "fem")]

mod common;

use math_engines::tensor::TensorData;
use math_engines::{Inputs, MathError, Outputs, PlanRequest, ProviderRegistry, RunBudget};
use serde_json::Value;

const DEFAULTS: [(&str, f64); 6] = [
    ("FemExtraDegree", 2.0),
    ("FemBoundaryTolerance", 1e-8),
    ("FemTimeTolerance", 1e-5),
    ("FemSampleCount", 21.0),
    ("FemNewtonTolerance", 1e-10),
    ("FemNewtonSteps", 50.0),
];

fn run(src: &str, inputs: &Inputs, outputs: &[&str]) -> Result<Outputs, MathError> {
    run_with(src, inputs, outputs, &[])
}

/// A run with other settings than those of the seed.
fn run_with(src: &str, inputs: &Inputs, outputs: &[&str], set: &[(&str, f64)]) -> Result<Outputs, MathError> {
    let ir = common::ir_of(src);
    let request = PlanRequest {
        outputs: outputs.iter().map(|o| o.to_string()).collect(),
        defaults: DEFAULTS.iter().chain(set).map(|(k, v)| (k.to_string(), *v)).collect(),
        ..Default::default()
    };
    let registry = ProviderRegistry::with_builtin_pure_rust();
    let fem = registry.get("MmsmFem").expect("the engine");
    fem.compile(&ir, &request)?
        .execute(inputs, &RunBudget::new(60, 1 << 28))
}

fn error(src: &str, inputs: &Inputs) -> String {
    run(src, inputs, &[])
        .err()
        .unwrap_or_else(|| panic!("no error:\n{src}"))
        .to_string()
}

fn oracle() -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../test/fixtures/fem/fem.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("the oracle")).expect("json")
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("a list")
        .iter()
        .map(|x| x.as_f64().expect("a number"))
        .collect()
}

fn matrix(v: &Value) -> TensorData {
    let rows: Vec<Vec<f64>> = v.as_array().expect("rows").iter().map(numbers).collect();
    TensorData {
        shape: vec![rows.len(), rows[0].len()],
        data: rows.concat(),
        imaginary: None,
    }
}

fn mesh_of(v: &Value) -> Inputs {
    let mut inputs = Inputs::default();
    inputs.tensors.insert("X".into(), matrix(&v["X"]));
    inputs.tensors.insert("C".into(), matrix(&v["C"]));
    inputs
}

/// The values of a field against `[[coordinates], [components]]` of the oracle, whatever the order of the nodes.
fn same_field(out: &Outputs, field: &str, nodes: &str, expected: &Value, components: usize) {
    near_field(out, field, nodes, expected, components, 1e-10);
}

fn near_field(out: &Outputs, field: &str, nodes: &str, expected: &Value, components: usize, tolerance: f64) {
    let (u, x) = (&out.tensors[field], &out.tensors[nodes]);
    let expected = expected.as_array().expect("nodes");
    let d = x.shape[1];
    assert_eq!(x.shape[0], expected.len());
    assert_eq!(u.data.len(), expected.len() * components);
    let largest = u.data.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for e in expected {
        let (at, values) = (numbers(&e[0]), numbers(&e[1]));
        let near = |n: &usize| (0..d).all(|k| (x.data[n * d + k] - at[k]).abs() < 1e-9);
        let node = (0..expected.len())
            .find(near)
            .unwrap_or_else(|| panic!("no node at {at:?}"));
        for (c, v) in values.iter().enumerate() {
            let own = u.data[node * components + c];
            assert!(
                (own - v).abs() <= tolerance * largest,
                "{field} at {at:?}: {own}, expected {v}"
            );
        }
    }
}

fn close(out: &Outputs, name: &str, expected: f64, tolerance: f64) {
    let v = out.tensors[name].data[0];
    assert!(
        (v - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{name}: {v}, expected {expected}"
    );
}

const PLANE: &str = "
  let N, M ∈ ℕ
  let X ∈ ℝ^{N×2},  C ∈ ℤ^{M×3}
  let Ω = mesh(X, C),  (x, y) ∈ Ω
";

fn heat(degree: &str) -> String {
    format!(
        "definition Heat \"Heat\" : PDEs, Analysis
{PLANE}
  let V = {degree}(Ω),  u ∈ V
  let Γ_a = {{(x, y) ∈ ∂Ω : x = 0 ∨ y = 0}},  Γ_b = {{(x, y) ∈ ∂Ω : x = 1}},  Γ_c = {{(x, y) ∈ ∂Ω : y = 1}}
  let b = (2, −1)
  g(x, y) ≔ 1 + x^2
  k(x, y) ≔ 1 + x

  ∫_Ω k ∇u·∇v + ∫_Ω (b·∇u) v dA + 2 ∫_Ω u v + ∫_{{Γ_c}} u v = ∫_Ω x y v + ∫_{{Γ_b}} 3 y v ds   ∀ v ∈ V
  u = g on Γ_a

  c ≔ u(0.31, 0.62)
  s ≔ ∫_Ω u^2
  Φ ≔ ∫_{{∂Ω}} k ∇u·n
  P ≔ nodes(V)

model heat ≔ Heat solved by Fem
"
    )
}

#[test]
fn a_scalar_field_on_an_irregular_mesh_is_that_of_scikit_fem() {
    let o = oracle();
    for (degree, name) in [("P₁", "heat_p1"), ("P₂", "heat_p2"), ("P_2", "heat_p2")] {
        let out = run(&heat(degree), &mesh_of(&o["tri"]), &[]).unwrap_or_else(|e| panic!("{e}"));
        same_field(&out, "u", "P", &o[name]["u"], 1);
        close(&out, "c", o[name]["at"][0].as_f64().unwrap(), 1e-10);
        close(&out, "s", o[name]["square"].as_f64().unwrap(), 1e-10);
        close(&out, "Φ", o[name]["flux"].as_f64().unwrap(), 1e-10);
    }
}

fn elastic() -> String {
    format!(
        "definition Elastic \"Elasticity\" : PDEs, Analysis
{PLANE}
  let μ, λ ∈ ℝ
  let V = P₂(Ω)^2,  u, w ∈ V
  let Γ_a = {{(x, y) ∈ ∂Ω : x = 0}},  Γ_b = {{(x, y) ∈ ∂Ω : x = 1}},  Γ_c = {{(x, y) ∈ ∂Ω : y = 1}}
  t(x, y) ≔ (x, 0.5)
  let b = (0, −2)
  ε(w) ≔ (∇w + ∇wᵀ)/2

  ∫_Ω (2 μ ε(u) : ε(v) + λ (∇·u) (∇·v)) = ∫_Ω b·v + ∫_{{Γ_c}} t·v   ∀ v ∈ V
  u₁ = 0.01 on Γ_b
  u = 0 on Γ_a

  E ≔ ½ ∫_Ω (2 μ ε(u) : ε(u) + λ (∇·u)^2)
  P ≔ nodes(V)

model elastic ≔ Elastic solved by Fem
  where μ = 3, λ = 5
"
    )
}

#[test]
fn a_field_of_displacements_is_that_of_scikit_fem() {
    let o = oracle();
    let out = run(&elastic(), &mesh_of(&o["tri"]), &[]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(out.tensors["u"].shape[1], 2);
    same_field(&out, "u", "P", &o["elastic"]["u"], 2);
    close(&out, "E", o["elastic"]["energy"].as_f64().unwrap(), 1e-10);
}

/// A fluid with its pressure: two unknowns and two test functions, as one equation and as two.
#[test]
fn a_fluid_and_its_pressure_are_those_of_scikit_fem() {
    let o = oracle();
    let joined = "∫_Ω (2 ∇u : ∇v − p (∇·v) − q (∇·u)) = 0   ∀ v ∈ V, q ∈ Q";
    let two = "∫_Ω 2 ∇u : ∇v − ∫_Ω p (∇·v) = 0   ∀ v ∈ V\n  ∫_Ω q (∇·u) = 0   ∀ q ∈ Q";
    for equations in [joined, two] {
        let src = format!(
            "definition Stokes \"Stokes\" : PDEs, Analysis
{PLANE}
  let V = P₂(Ω)^2,  Q = P₁(Ω),  u ∈ V,  p ∈ Q
  let Γ_in = {{(x, y) ∈ ∂Ω : x = 0}},  Γ_w = {{(x, y) ∈ ∂Ω : y = 0 ∨ y = 1}}
  g(x, y) ≔ (4 y (1 − y), 0)

  {equations}
  u = g on Γ_in
  u = 0 on Γ_w

  P ≔ nodes(V)
  R ≔ nodes(Q)

model stokes ≔ Stokes solved by Fem
"
        );
        let out = run(&src, &mesh_of(&o["tri"]), &[]).unwrap_or_else(|e| panic!("{e}"));
        same_field(&out, "u", "P", &o["stokes"]["u"], 2);
        same_field(&out, "p", "R", &o["stokes"]["p"], 1);
    }
}

#[test]
fn fields_in_space_are_those_of_scikit_fem() {
    let o = oracle();
    let space = "
  let N, M ∈ ℕ
  let X ∈ ℝ^{N×3},  C ∈ ℤ^{M×4}
  let Ω = mesh(X, C),  (x, y, z) ∈ Ω";
    for (degree, name) in [("P₁", "space_p1"), ("P₂", "space_p2")] {
        let src = format!(
            "definition Space \"Space\" : PDEs, Analysis
{space}
  let V = {degree}(Ω),  u ∈ V
  let Γ_a = {{(x, y, z) ∈ ∂Ω : z = 0}},  Γ_b = {{(x, y, z) ∈ ∂Ω : z = 1}}
  g(x, y, z) ≔ x y

  ∫_Ω (1 + y) ∇u·∇v dV = ∫_Ω z v dV + ∫_{{Γ_b}} x v dS   ∀ v ∈ V
  u = g on Γ_a
  P ≔ nodes(V)

model space ≔ Space solved by Fem
"
        );
        let out = run(&src, &mesh_of(&o["tet"]), &[]).unwrap_or_else(|e| panic!("{e}"));
        same_field(&out, "u", "P", &o[name]["u"], 1);
    }
    let src = format!(
        "definition Beam \"Beam\" : PDEs, Analysis
{space}
  let V = P₁(Ω)^3,  u, w ∈ V
  let Γ_a = {{(x, y, z) ∈ ∂Ω : x = 0}}
  ε(w) ≔ (∇w + (∇w)ᵀ)/2

  ∫_Ω (2·3 ε(u) : ε(v) + 5 (∇·u) (∇·v)) = −∫_Ω v₃   ∀ v ∈ V
  u = 0 on Γ_a
  P ≔ nodes(V)

model beam ≔ Beam solved by Fem
"
    );
    let out = run(&src, &mesh_of(&o["tet"]), &[]).unwrap_or_else(|e| panic!("{e}"));
    same_field(&out, "u", "P", &o["beam"]["u"], 3);
}

#[test]
fn a_field_on_a_line_is_that_of_scikit_fem() {
    let o = oracle();
    let src = "definition Rod \"Rod\" : PDEs, Analysis
  let N, M ∈ ℕ
  let X ∈ ℝ^{N×1},  C ∈ ℤ^{M×2}
  let Ω = mesh(X, C),  x ∈ Ω
  let V = P₂(Ω),  u ∈ V
  let Γ_a = {x ∈ ∂Ω : x = 0},  Γ_b = {x ∈ ∂Ω : x > 1}

  ∫_Ω (1 + x) (∂u/∂x) (∂v/∂x) = ∫_Ω x^2 v + 0.5 ∫_{Γ_b} v   ∀ v ∈ V
  u = 2 on Γ_a
  P ≔ nodes(V)

model rod ≔ Rod solved by Fem
";
    let out = run(src, &mesh_of(&o["line"]), &[]).unwrap_or_else(|e| panic!("{e}"));
    same_field(&out, "u", "P", &o["line"]["u"], 1);
}

/// −∇²u = 2π² sin(πx) sin(πy) on the square: u = sin(πx) sin(πy), and the error falls as h^{p+1}.
#[test]
fn the_error_falls_with_the_cells_as_it_should() {
    let error = |degree: usize, cells: usize| {
        let src = format!(
            "definition Square \"Square\" : PDEs, Analysis
  let r ∈ ℕ
  let Ω = [0, 1] × [0, 1],  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; cells = (r, r))
  let V = P_{degree}(𝓣),  u ∈ V
  f(x, y) ≔ 2 π^2 sin(π x) sin(π y)
  g(x, y) ≔ sin(π x) sin(π y)
  ∫_Ω ∇u·∇v = ∫_Ω f v   ∀ v ∈ V
  u = 0 on ∂Ω
  e ≔ √(∫_Ω (u − g)^2)
model square ≔ Square solved by Fem
  where r = {cells}
"
        );
        run(&src, &Inputs::default(), &["e"])
            .unwrap_or_else(|e| panic!("{e}"))
            .tensors["e"]
            .data[0]
    };
    for degree in [1, 2] {
        let (a, b) = (error(degree, 8), error(degree, 16));
        let order = (a / b).log2();
        assert!(
            (order - (degree + 1) as f64).abs() < 0.1,
            "P{degree}: {a} {b}, order {order}"
        );
    }
    assert!(error(2, 16) < 1e-4);
}

/// A solution that is in the space is found but for the rounding, on every mesh the engine makes.
#[test]
fn a_polynomial_of_the_space_is_found_exactly() {
    let cases = [
        ("[−1, L]", "x", "segments(Ω; cells = 2 r)", "x^2 − 3 x", "−2", 2),
        (
            "[0, L] × [−2, 1]",
            "(x, y)",
            "triangles(Ω; cells = (r, 4))",
            "x^2 + 2 x y − y^2 + 1",
            "0",
            2,
        ),
        (
            "[0, 1] × [0, L] × [−1, 1]",
            "(x, y, z)",
            "tetrahedra(Ω; cells = (r, 2, 2))",
            "x^2 + y z + z^2",
            "−4",
            2,
        ),
        (
            "[0, 1] × [0, L] × [−1, 1]",
            "(x, y, z)",
            "tetrahedra(Ω; cells = (r, 2, 2))",
            "x − 2 y + 3 z",
            "0",
            1,
        ),
    ];
    for (domain, point, mesh, solution, source, degree) in cases {
        let names = point.trim_matches(['(', ')']);
        let src = format!(
            "definition Exact \"Exact\" : PDEs, Analysis
  let r ∈ ℕ,  L ∈ ℝ
  let Ω = {domain},  {point} ∈ Ω
  let 𝓣 = {mesh}
  let V = P_{degree}(𝓣),  u ∈ V
  g({names}) ≔ {solution}
  ∫_Ω ∇u·∇v = ∫_Ω {source} v   ∀ v ∈ V
  u = g on ∂Ω
  e ≔ ∫_Ω (u − g)^2
  W ≔ ∫_Ω 1
  T ≔ cells(𝓣)
model exact ≔ Exact solved by Fem
  where r = 3, L = 1.5
"
        );
        let out = run(&src, &Inputs::default(), &[]).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let e = out.tensors["e"].data[0];
        assert!((0.0..1e-26).contains(&e), "{domain}: {e}");
        let dimension = 1 + point.matches(',').count();
        close(&out, "W", [2.5, 4.5, 3.0][dimension - 1], 1e-13);
        assert_eq!(out.tensors["T"].shape, [[6, 24, 72][dimension - 1], dimension + 1]);
    }
}

/// The example of the book of the language: what leaves is what enters, whatever the mesh, when the flux is that of the form.
#[test]
fn the_plate_of_the_guide() {
    let src = include_str!("../../../test/fixtures/fem/heated_plate.math");
    let out = run(src, &Inputs::default(), &[]).unwrap_or_else(|e| panic!("{e}"));
    let u = &out.tensors["u"];
    assert_eq!(u.shape, [33 * 65]);
    // the flux −Φ that leaves by the cold sides: ∫_Ω f + 2 q = 2·20/π + 10
    let entered = 40.0 / std::f64::consts::PI + 10.0;
    let left = -out.tensors["Φ"].data[0];
    assert!((left - entered).abs() < 0.03 * entered, "{left} {entered}");
    assert_eq!(out.tensors["X"].shape, [33 * 65, 2]);
}

/// A conductivity that jumps where the cells meet, written with a condition: the points of a walk divide.
#[test]
fn a_coefficient_with_a_condition_changes_from_cell_to_cell() {
    let src = "definition Wall \"Wall\" : PDEs, Analysis
  let Ω = [0, 2],  x ∈ Ω
  let 𝓣 = segments(Ω; cells = 400)
  let V = P₁(𝓣),  u ∈ V
  let Γ_a = {x ∈ ∂Ω : x = 0},  Γ_b = {x ∈ ∂Ω : x = 2}
  k(x) ≔ where(x < 1, 1, 3)
  ∫_Ω k ∇u·∇v = 0   ∀ v ∈ V
  u = 0 on Γ_a
  u = 4 on Γ_b
  m ≔ u(1)
  let s ∈ ℝ^3
  w ≔ u(s)
  z ≔ max(u)
model wall ≔ Wall solved by Fem
  where s = (0.5, 1, 1.5)
";
    // the flux is the same in the two halves: 1·u(1) = 3 (4 − u(1))
    let out = run(src, &Inputs::default(), &[]).unwrap_or_else(|e| panic!("{e}"));
    close(&out, "m", 3.0, 1e-10);
    for (own, expected) in out.tensors["w"].data.iter().zip([1.5, 3.0, 3.5]) {
        assert!((own - expected).abs() < 1e-10);
    }
    close(&out, "z", 4.0, 1e-12);
}

/// The field of a run given to another one: a datum of the second form.
#[test]
fn a_given_field_is_not_an_unknown() {
    let src = "definition Chain \"Chain\" : PDEs, Analysis
  let Ω = [0, 1],  x ∈ Ω
  let 𝓣 = segments(Ω; cells = 4)
  let V = P₂(𝓣),  w, u ∈ V
  let Γ_a = {x ∈ ∂Ω : x = 0}
  ∫_Ω ∇u·∇v = ∫_Ω w v + ∫_Ω ∇w·∇v   ∀ v ∈ V
  u = 0 on Γ_a
  s ≔ ∫_Ω w
model chain ≔ Chain solved by Fem
";
    let mut inputs = Inputs::default();
    // w = x at the nodes: the vertices, then the midpoints; u = x + (x − x²/2) where u'(1) = 1, so u(1) = 3/2
    let w: Vec<f64> = (0..5)
        .map(|i| i as f64 / 4.0)
        .chain((0..4).map(|i| (i as f64 + 0.5) / 4.0))
        .collect();
    inputs.tensors.insert(
        "w".into(),
        TensorData {
            shape: vec![9],
            data: w,
            imaginary: None,
        },
    );
    let out = run(src, &inputs, &[]).unwrap_or_else(|e| panic!("{e}"));
    close(&out, "s", 0.5, 1e-14);
    // −u″ = x with u′(1) = w′(1) = 1: u = x + x/2 − x³/6
    let u = |x: f64| 1.5 * x - x * x * x / 6.0;
    for (i, x) in (0..5).map(|i| (i, i as f64 / 4.0)) {
        assert!((out.tensors["u"].data[i] - u(x)).abs() < 1e-13, "{x}");
    }
    inputs.tensors.insert(
        "w".into(),
        TensorData {
            shape: vec![4],
            data: vec![0.0; 4],
            imaginary: None,
        },
    );
    assert!(error(src, &inputs).contains("E014: `w` is given with the shape [4], and the space has 9 nodes"));
}

#[test]
fn what_is_not_a_linear_form_with_a_solution_is_refused() {
    let form = |parts: &str, equation: &str, after: &str| {
        format!(
            "definition Bad \"Bad\" : PDEs, Analysis
  let Ω = [0, 1] × [0, 1],  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; cells = (2, 2))
  let V = P₁(𝓣),  u ∈ V
  {parts}
  {equation}
  {after}
model bad ≔ Bad solved by Fem
"
        )
    };
    let left = "let Γ = {(x, y) ∈ ∂Ω : x = 0}";
    let given = "u = 0 on Γ";
    let cases = [
        (
            form("", "∫_Ω ∇u·∇v = ∫_Ω v   ∀ v ∈ V", ""),
            "E023: the system of the weak form is singular",
        ),
        // not linear: Newton's method starts from u = 0, where the derivative of u² is 0
        (
            form(left, "∫_Ω u^2 v = ∫_Ω v   ∀ v ∈ V", given),
            "E023: the system of the weak form is singular",
        ),
        (
            form(left, "∫_Ω exp(v) = ∫_Ω u v   ∀ v ∈ V", given),
            "E033: the weak form is not linear in its test functions",
        ),
        (
            form(left, "∫_Ω ∇u·∇v = ∫_Ω x   ∀ v ∈ V", given),
            "E033: a term of the weak form has no test function",
        ),
        (
            form(left, "∫_Ω ∇u·∇v = ∫_Ω (v + u)   ∀ v ∈ V", given),
            "E033: a term of the weak form has no test function",
        ),
        (
            form(left, "∫_Ω v^2 = ∫_Ω u v   ∀ v ∈ V", given),
            "E033: the weak form is not linear",
        ),
        (
            form("let Γ = {(x, y) ∈ ∂Ω : x = 3}", "∫_Ω ∇u·∇v = ∫_Ω v   ∀ v ∈ V", given),
            "E033: no side of the mesh is in the part `Γ` of the boundary",
        ),
        (
            form(left, "∫_Ω ∇u·∇v = ∫_Ω v   ∀ v ∈ V", "u = 0 on Γ\n  c ≔ u(1, 1.5)"),
            "E033: the point (1, 1.5) is outside the mesh of `u`",
        ),
        (
            form(
                "let Γ = {(x, y) ∈ ∂Ω : x = 0},  q ∈ V",
                "∫_Ω ∇u·∇v = ∫_Ω q v   ∀ v ∈ V",
                given,
            ),
            "E033: the unknown `q` has no test function of its space",
        ),
    ];
    for (src, expected) in cases {
        let e = error(&src, &Inputs::default());
        assert!(e.starts_with(expected), "{e}\nexpected {expected}\n{src}");
    }
    // a mesh of data that is not one
    let o = oracle();
    let mut inputs = mesh_of(&o["tri"]);
    inputs.tensors.get_mut("C").unwrap().data[4] = 99.0;
    assert!(error(&heat("P₁"), &inputs).starts_with("E033: the cell 2 has the point 99, and the mesh has 20 points"));
    inputs.tensors.get_mut("C").unwrap().data[4] = 0.0;
    assert!(error(&heat("P₁"), &inputs).starts_with("E033: the cell 2 has the point 0: the points are counted from 1"));
    let flat = inputs.tensors.get_mut("C").unwrap();
    flat.data[4] = flat.data[3];
    assert!(error(&heat("P₁"), &inputs).starts_with("E033: the cell 2 is flat"));
}

/// Four cells of a triangle with corners on two parts: a side whose ends are on them, and whose middle is not, is on neither.
#[test]
fn a_side_belongs_to_a_part_with_its_middle() {
    let src = "definition Slab \"Slab\" : PDEs, Analysis
  let Ω = [0, 1] × [0, 1],  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; cells = (1, 1))
  let V = P₁(𝓣),  u ∈ V
  let Γ = {(x, y) ∈ ∂Ω : x = 0 ∨ x = 1}
  ∫_Ω u v = ∫_Ω v   ∀ v ∈ V
  w ≔ ∫_{Γ} 1
model slab ≔ Slab solved by Fem
";
    let out = run(src, &Inputs::default(), &[]).unwrap_or_else(|e| panic!("{e}"));
    close(&out, "w", 2.0, 1e-14);
}

/// A polynomial of the space on an L with a round hole and a hole given by data: exact whatever the triangles, with the
/// flux of each line by the divergence theorem.
#[test]
fn a_domain_with_holes_has_the_exact_solution_and_its_lines() {
    let src = "definition Holed \"Holed\" : PDEs, Analysis
  let h, L, R ∈ ℝ,  X ∈ ℝ^{4×2}
  let D = disk((L − 1, 0.5), R),  Q = polygon((0, 0), (L, 0), (L, 1), (1, 1), (1, L), (0, L))
  let S = polygon(X)
  let Ω = Q ∖ (D ∪ S),  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; size = h)
  let V = P₂(𝓣),  u ∈ V
  g(x, y) ≔ x^2 + x y + 2 y
  ∫_Ω ∇u·∇v = −2 ∫_Ω v   ∀ v ∈ V
  u = g on ∂Ω
  e ≔ ∫_Ω (u − g)^2
  W ≔ ∫_Ω 1
  a ≔ ∫_{∂Q} 1
  b ≔ ∫_{∂S} 1
  c ≔ ∫_{∂S} ∇u·n
  d ≔ ∫_{∂Ω} ∇u·n − ∫_{∂Q} ∇u·n − ∫_{∂D} ∇u·n − ∫_{∂S} ∇u·n
model holed ≔ Holed solved by Fem
  where h = 0.2, L = 3, R = 0.25, X = [0.3 1.5; 0.3 2; 0.7 2; 0.7 1.5]
";
    // a centre is a number or a scalar: `L − 1` is neither
    let src = src
        .replace("L − 1", "M")
        .replace("let h, L, R", "let h, L, M, R")
        .replace("L = 3,", "L = 3, M = 2,");
    let out = run(&src, &Inputs::default(), &[]).unwrap_or_else(|e| panic!("{e}"));
    assert!(out.tensors["e"].data[0].abs() < 1e-22, "{}", out.tensors["e"].data[0]);
    let circle = 8.0 * 0.0625 * (std::f64::consts::PI / 8.0).sin();
    close(&out, "W", 5.0 - circle - 0.2, 1e-12);
    close(&out, "a", 12.0, 1e-12);
    close(&out, "b", 1.8, 1e-12);
    // the normal goes into the hole: −∇²u times its area
    close(&out, "c", -2.0 * 0.2, 1e-10);
    close(&out, "d", 0.0, 1e-10);
}

/// Between two circles, one at 1 and the other at 0: u = ln(r/b)/ln(a/b), and the flux 2π/ln(b/a).
#[test]
fn a_ring_has_the_solution_of_the_book() {
    let at = |h: f64| {
        let src = format!(
            "definition Ring \"Ring\" : PDEs, Analysis
  let A = disk((0, 0), 0.5),  B = disk((0, 0), 2)
  let Ω = B ∖ A,  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; size = {h})
  let V = P₁(𝓣),  u ∈ V
  g(x, y) ≔ log(√(x^2 + y^2) / 2) / log(0.25)
  ∫_Ω ∇u·∇v = 0   ∀ v ∈ V
  u = 1 on ∂A
  u = 0 on ∂B
  e ≔ √(∫_Ω (u − g)^2)
  E ≔ ∫_Ω ∇u·∇u
model ring ≔ Ring solved by Fem
"
        );
        let out = run(&src, &Inputs::default(), &[]).unwrap_or_else(|e| panic!("{e}"));
        (out.tensors["e"].data[0], out.tensors["E"].data[0])
    };
    let (a, b) = (at(0.1), at(0.05));
    let order = (a.0 / b.0).log2();
    assert!((1.7..2.3).contains(&order), "{a:?} {b:?}, order {order}");
    let flux = 2.0 * std::f64::consts::PI / 4f64.ln();
    assert!((b.1 - flux).abs() < 2e-3 * flux, "{} {flux}", b.1);
}

#[test]
fn a_domain_that_cannot_be_is_refused_at_the_run() {
    let src = |domain: &str, size: &str| {
        format!(
            "definition Bad \"Bad\" : PDEs, Analysis
  let R, h ∈ ℝ
  let D = disk((1, 0.5), R)
  let Ω = {domain}
  let 𝓣 = triangles(Ω; size = h)
  let V = P₁(𝓣),  u ∈ V
  ∫_Ω ∇u·∇v = ∫_Ω v   ∀ v ∈ V
  u = 0 on ∂Ω
model bad ≔ Bad solved by Fem
  where R = 0.5, h = {size}
"
        )
    };
    let said = |domain: &str, size: &str| error(&src(domain, size), &Inputs::default());
    assert!(said("[0, 4] × [0, 1] ∖ D", "0.1").contains("∂D and the boundary touch or cross"));
    assert!(said("[2, 4] × [0, 1] ∖ D", "0.1").contains("∂D is not a hole"));
    assert!(said("[0, 4] × [0, 3]", "0").contains("a number above 0, not 0"));
    assert!(said("[4, 0] × [0, 3]", "0.1").contains("the domain of the mesh is empty"));
    assert!(said("[0, 4] × [0, 3]", "0.0001").contains("max-tensor-bytes"));
}

/// The last of the times of the outputs that have them.
fn at_the_end(out: &Outputs, field: &str) -> Outputs {
    let mut last = Outputs::default();
    let count = out.tensors["t"].data.len();
    for (name, v) in &out.tensors {
        let v = if name == field {
            let size = v.data.len() / count;
            TensorData {
                shape: v.shape[1..].to_vec(),
                data: v.data[size * (count - 1)..].to_vec(),
                imaginary: None,
            }
        } else {
            v.clone()
        };
        last.tensors.insert(name.clone(), v);
    }
    last
}

/// Heat with transport and a wave with friction on an irregular mesh, against the exponential of the matrices that
/// scikit-fem makes.
#[test]
fn fields_in_time_are_those_of_the_exponential() {
    let oracle = oracle();
    let inputs = mesh_of(&oracle["tri"]);
    let heat = format!(
        "definition Warm \"Warm\" : PDEs, Analysis
{PLANE}
  let t ∈ [0, 0.2]
  let V = P₂(Ω),  u ∈ V
  let Γ = {{(x, y) ∈ ∂Ω : x = 0}}
  ∫_Ω (1 + x) (∂u/∂t) v + ∫_Ω ∇u·∇v + 3 ∫_Ω (∂u/∂x) v = 5 ∫_Ω y v   ∀ v ∈ V
  u = 0 on Γ
  u = x y at t = 0
  X_u ≔ nodes(V)
model warm ≔ Warm solved by Fem
"
    );
    let wave = format!(
        "definition Drum \"Drum\" : PDEs, Analysis
{PLANE}
  let t ∈ [0, 1]
  let V = P₂(Ω),  u ∈ V
  ∫_Ω (∂²u/∂t²) v + 0.5 ∫_Ω (∂u/∂t) v + ∫_Ω 2 ∇u·∇v = 0   ∀ v ∈ V
  u = 0 on ∂Ω
  u = sin(π x) sin(π y) at t = 0
  ∂u/∂t = x (1 − x) y (1 − y) at t = 0
  X_u ≔ nodes(V)
model drum ≔ Drum solved by Fem
"
    );
    for (src, name) in [(heat, "time"), (wave, "wave")] {
        for (tolerance, wanted) in [(1e-5, 1e-3), (1e-8, 2e-6)] {
            let set = [("FemTimeTolerance", tolerance), ("FemSampleCount", 5.0)];
            let out = run_with(&src, &inputs, &[], &set).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(out.tensors["t"].shape, [5]);
            assert_eq!(out.tensors["u"].shape, [5, 63]);
            eprintln!("{name} {tolerance}: {}", out.messages[0]);
            near_field(&at_the_end(&out, "u"), "u", "X_u", &oracle[name]["u"], 1, wanted);
        }
    }
}

/// A solution that is in the space at every time, with a source, a value on the boundary and a coefficient that change: what
/// is left is the error of the steps.
#[test]
fn a_field_that_follows_its_source_and_its_boundary() {
    let src = "definition Follow \"Follow\" : PDEs, Analysis
  let t ∈ [1, 3],  h ∈ ℝ
  let Ω = [0, 1] × [0, 1],  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; size = h)
  let V = P₂(𝓣),  u ∈ V
  g(x, y, t) ≔ (x^2 + x y) sin(t)
  f(x, y, t) ≔ (x^2 + x y) cos(t) − 2 t sin(t)
  ∫_Ω (∂u/∂t) v + t ∫_Ω ∇u·∇v = ∫_Ω f v   ∀ v ∈ V
  u = g on ∂Ω
  u = g at t = 1
  e ≔ √(∫_Ω (u − g)^2)
  c ≔ u(0.5, 0.5)
  A ≔ ∫_Ω 1
  s ≔ 2 t
model follow ≔ Follow solved by Fem
  where h = 0.3
";
    let at = |tolerance: f64| {
        let out = run_with(src, &Inputs::default(), &[], &[("FemTimeTolerance", tolerance)])
            .unwrap_or_else(|e| panic!("{e}"));
        let worst = out.tensors["e"].data.iter().fold(0.0f64, |m, e| m.max(*e));
        (out, worst)
    };
    // the tolerance is of a step: the errors of the steps add up, and fall with it
    let ((out, loose), (_, tight)) = (at(1e-5), at(1e-8));
    assert!(loose < 5e-5 && tight < 5e-8, "{loose} {tight}");
    let t = &out.tensors["t"].data;
    assert_eq!((t.len(), t[0], t[20]), (21, 1.0, 3.0));
    for (t, c) in t.iter().zip(&out.tensors["c"].data) {
        assert!((c - 0.5 * t.sin()).abs() < 5e-5, "{t}: {c}");
    }
    assert_eq!(out.tensors["A"].shape, [0usize; 0]);
    assert_eq!(out.tensors["s"].data.len(), t.len());
    assert!(out.tensors["s"].data.iter().zip(t).all(|(s, t)| *s == 2.0 * t));
}

/// A fluid that slows down: the velocity has a derivative and the pressure has none.
#[test]
fn a_pressure_follows_the_velocity() {
    let src = "definition Slow \"Slow\" : PDEs, Analysis
  let t ∈ [0, 1]
  let Ω = [0, 1] × [0, 1],  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; cells = (3, 3))
  let V = P₂(𝓣)^2,  Q = P₁(𝓣),  u ∈ V,  p ∈ Q
  g(x, y, t) ≔ (cos(t) y^2, cos(t) x^2)
  f(x, y, t) ≔ (1 − sin(t) y^2 − 2 cos(t), −sin(t) x^2 − 2 cos(t))
  ∫_Ω (∂u/∂t)·v + ∫_Ω ∇u : ∇v − ∫_Ω p (∇·v) + ∫_Ω q (∇·u) + 10^(−9) ∫_Ω p q = ∫_Ω f·v   ∀ v ∈ V, q ∈ Q
  u = g on ∂Ω
  u = g at t = 0
  a ≔ u(0.5, 0.25)
  b ≔ p(1, 0.5) − p(0, 0.5)
model slow ≔ Slow solved by Fem
";
    // the largest error of the pressure, whose difference between two sides is 1, since ∇p = (1, 0)
    let pressure = |tolerance: f64| {
        let out = run_with(src, &Inputs::default(), &[], &[("FemTimeTolerance", tolerance)])
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            (&out.tensors["u"].shape[..], &out.tensors["a"].shape[..]),
            (&[21, 49, 2][..], &[21, 2][..])
        );
        for (k, t) in out.tensors["t"].data.iter().enumerate() {
            let a = &out.tensors["a"].data[2 * k..2 * k + 2];
            assert!(
                (a[0] - t.cos() / 16.0).abs() < tolerance && (a[1] - t.cos() / 4.0).abs() < tolerance,
                "{t}: {a:?}"
            );
        }
        let b = &out.tensors["b"].data;
        eprintln!("{tolerance}: {} {b:?}", out.messages[0]);
        b.iter().fold(0.0f64, |m, b| m.max((b - 1.0).abs()))
    };
    // it is of order 1 in the step, and the steps are 8 times as many
    let (loose, tight) = (pressure(1e-5), pressure(1e-8));
    assert!(loose < 5e-3 && tight < loose / 7.0, "{loose} {tight}");
}

#[test]
fn a_start_that_is_missing_or_a_form_that_is_not_one_is_refused() {
    let src = |form: &str, start: &str| {
        format!(
            "definition Bad \"Bad\" : PDEs, Analysis
  let t ∈ [0, 1]
  let Ω = [0, 1],  x ∈ Ω
  let 𝓣 = segments(Ω; cells = 4)
  let V = P₁(𝓣),  u ∈ V
  {form} + ∫_Ω ∇u·∇v = 0   ∀ v ∈ V
{start}  u = 0 on ∂Ω
model bad ≔ Bad solved by Fem
"
        )
    };
    let said = |form: &str, start: &str| error(&src(form, start), &Inputs::default());
    let start = "  u = 1 at t = 0\n";
    assert!(said("∫_Ω (∂u/∂t) v", "").contains("the field `u` has no value at the start: write `u = … at t = 0`"));
    assert!(said("∫_Ω (∂²u/∂t²) v", start).contains("write `∂u/∂t = … at t = 0`"));
    assert!(said("∫_Ω (∂³u/∂t³) v", start).contains("two derivatives with respect to the time at most"));
    assert!(said("∫_Ω (∂u/∂t) u v", start).contains("E033"));
}

/// The error of a field found by Newton's method, against the solution known by hand, on r cells and on 2 r.
fn errors(src: &dyn Fn(usize) -> String, cells: usize) -> (f64, f64, String) {
    let one = |r: usize| {
        let out = run(&src(r), &Inputs::default(), &["e"]).unwrap_or_else(|e| panic!("{e}\n{}", src(r)));
        let said = out.messages.iter().find(|m| m.contains("Newton")).cloned().unwrap_or_default();
        (out.tensors["e"].data[0], said)
    };
    let ((a, _), (b, said)) = (one(cells), one(2 * cells));
    (a, b, said)
}

/// −((1 + u²) u′)′ = f on [0, 1] with u = sin πx: f = π² sin πx (1 + sin² πx) − 2π² sin πx cos² πx, by hand. The error falls
/// as h^{p+1}, as for a linear form (Language.md 8.15, Equations that are not linear).
#[test]
fn a_diffusion_that_grows_with_the_field_has_the_solution_of_the_book() {
    for degree in [1, 2] {
        let src = |r: usize| {
            format!(
                "definition Rod \"Rod\" : PDEs, Analysis
  let r ∈ ℕ
  let Ω = [0, 1],  x ∈ Ω
  let 𝓣 = segments(Ω; cells = r)
  let V = P_{degree}(𝓣),  u ∈ V
  f(x) ≔ π^2 sin(π x) (1 + sin(π x)^2) − 2 π^2 sin(π x) cos(π x)^2
  g(x) ≔ sin(π x)
  ∫_Ω (1 + u^2) ∇u·∇v = ∫_Ω f v   ∀ v ∈ V
  u = 0 on ∂Ω
  e ≔ √(∫_Ω (u − g)^2)
model rod ≔ Rod solved by Fem
  where r = {r}
"
            )
        };
        let (a, b, said) = errors(&src, 16);
        let order = (a / b).log2();
        assert!((order - (degree + 1) as f64).abs() < 0.1, "P{degree}: {a} {b}, order {order}");
        assert!(said.contains("Newton's method in"), "{said}");
    }
}

/// Scherk's minimal surface u = ln(cos y / cos x) on [−1, 1]²: ∇·(∇u / √(1 + |∇u|²)) = 0, with u given on the boundary.
/// A root and a division of the unknowns. From the values of the boundary and 0 inside, the first steps are halved.
#[test]
fn a_minimal_surface_is_that_of_scherk() {
    for degree in [1, 2] {
        let src = |r: usize| {
            format!(
                "definition Scherk \"Scherk\" : PDEs, Analysis
  let r ∈ ℕ
  let Ω = [−1, 1] × [−1, 1],  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; cells = (r, r))
  let V = P_{degree}(𝓣),  u ∈ V
  g(x, y) ≔ log(cos(y) / cos(x))
  ∫_Ω ∇u·∇v / √(1 + ∇u·∇u) = 0   ∀ v ∈ V
  u = g on ∂Ω
  e ≔ √(∫_Ω (u − g)^2)
model scherk ≔ Scherk solved by Fem
  where r = {r}
"
            )
        };
        let (a, b, said) = errors(&src, 16);
        let order = (a / b).log2();
        assert!((order - (degree + 1) as f64).abs() < 0.1, "P{degree}: {a} {b}, order {order}");
        assert!(said.contains("Newton's method in"), "{said}");
    }
}

/// What Newton's method does not finish, and a form that is not linear in time.
#[test]
fn what_newton_does_not_finish_is_said() {
    let src = "definition Scherk \"Scherk\" : PDEs, Analysis
  let Ω = [−1, 1] × [−1, 1],  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; cells = (8, 8))
  let V = P₁(𝓣),  u ∈ V
  g(x, y) ≔ log(cos(y) / cos(x))
  ∫_Ω ∇u·∇v / √(1 + ∇u·∇u) = 0   ∀ v ∈ V
  u = g on ∂Ω
model scherk ≔ Scherk solved by Fem
";
    let e = run_with(src, &Inputs::default(), &["u"], &[("FemNewtonSteps", 1.0)]).unwrap_err().to_string();
    assert!(e.starts_with("E034: Newton's method did not converge in 1 steps: the last correction is "), "{e}");
    // e^u = 1: u = 0 but for the rounding of the sums
    let src = "definition Flat \"Flat\" : PDEs, Analysis
  let Ω = [0, 1] × [0, 1],  (x, y) ∈ Ω
  let 𝓣 = triangles(Ω; cells = (2, 2))
  let V = P₁(𝓣),  u ∈ V
  let Γ = {(x, y) ∈ ∂Ω : x = 0}
  ∫_Ω exp(u) v = ∫_Ω v   ∀ v ∈ V
  u = 0 on Γ
model flat ≔ Flat solved by Fem
";
    let out = run(src, &Inputs::default(), &["u"]).unwrap();
    assert!(out.tensors["u"].data.iter().all(|x| x.abs() < 1e-15), "{:?}", out.tensors["u"]);
    let in_time = "definition Hot \"Hot\" : PDEs, Analysis
  let t ∈ [0, 1]
  let Ω = [0, 1],  x ∈ Ω
  let 𝓣 = segments(Ω; cells = 4)
  let V = P₁(𝓣),  u ∈ V
  ∫_Ω (∂u/∂t) v + ∫_Ω (1 + u^2) ∇u·∇v = 0   ∀ v ∈ V
  u = 0 on ∂Ω
  u = x at t = 0
model hot ≔ Hot solved by Fem
";
    assert!(error(in_time, &Inputs::default()).starts_with("E033: the weak form is not linear in the unknowns"));
}


/// A plate with holes along a height (Language.md 8.15): a harmonic polynomial of degree 2 is found exactly by P₂, the
/// sides and the faces have the measures of the plane domain times the height, and the fluxes add up.
#[test]
fn a_plate_with_holes_along_a_height_has_the_exact_solution_and_its_sides() {
    let src = "definition Plate \"Plate\" : PDEs, Analysis
  let h, L, M, R, H ∈ ℝ,  X ∈ ℝ^{4×2}
  let D = disk((M, 0.5), R),  Q = polygon((0, 0), (L, 0), (L, 1), (1, 1), (1, L), (0, L))
  let S = polygon(X)
  let P = Q ∖ (D ∪ S)
  let Ω = P × [0, H],  (x, y, z) ∈ Ω
  let 𝓣 = tetrahedra(Ω; size = h)
  let V = P₂(𝓣),  u ∈ V
  let T = {(x, y, z) ∈ ∂Ω : z = H},  B = {(x, y, z) ∈ ∂Ω : z = 0}
  g(x, y, z) ≔ x^2 + x y + 2 y + 3 z − z^2
  ∫_Ω ∇u·∇v = 0   ∀ v ∈ V
  u = g on ∂Ω
  e ≔ ∫_Ω (u − g)^2
  W ≔ ∫_Ω 1
  a ≔ ∫_{∂Q} 1
  b ≔ ∫_{∂S} 1
  c ≔ ∫_{∂D} 1
  t ≔ ∫_T 1
  f ≔ ∫_T ∇u·n
  d ≔ ∫_{∂Ω} ∇u·n − ∫_{∂Q} ∇u·n − ∫_{∂D} ∇u·n − ∫_{∂S} ∇u·n − ∫_T ∇u·n − ∫_B ∇u·n
model plate ≔ Plate solved by Fem
  where h = 0.25, L = 3, M = 2, R = 0.25, H = 1.5, X = [0.3 1.5; 0.3 2; 0.7 2; 0.7 1.5]
";
    let out = run(src, &Inputs::default(), &[]).unwrap_or_else(|e| panic!("{e}"));
    assert!(out.tensors["e"].data[0].abs() < 1e-20, "{}", out.tensors["e"].data[0]);
    // the circle is the polygon of 16 corners on it, as in the plane
    let (sixteen, h) = (16.0, 1.5);
    let circle_area = sixteen / 2.0 * 0.0625 * (2.0 * std::f64::consts::PI / sixteen).sin();
    let circle_side = sixteen * 2.0 * 0.25 * (std::f64::consts::PI / sixteen).sin();
    let plane = 5.0 - circle_area - 0.2;
    close(&out, "W", plane * h, 1e-12);
    close(&out, "a", 12.0 * h, 1e-12);
    close(&out, "b", 1.8 * h, 1e-12);
    close(&out, "c", circle_side * h, 1e-12);
    close(&out, "t", plane, 1e-12);
    // through the top, ∂g/∂z = 3 − 2 z at z = H, over the plane domain
    close(&out, "f", (3.0 - 2.0 * h) * plane, 1e-10);
    close(&out, "d", 0.0, 1e-10);
}

/// Between two cylinders, one at 1 and the other at 0, with no flux through the faces: u = ln(r/b)/ln(a/b) at every
/// height, and the energy H 2π/ln(b/a); the error falls as h² with P₁.
#[test]
fn a_tube_has_the_solution_of_the_book() {
    let at = |h: f64| {
        let src = format!(
            "definition Tube \"Tube\" : PDEs, Analysis
  let A = disk((0, 0), 0.5),  B = disk((0, 0), 2)
  let Ω = (B ∖ A) × [0, 0.5],  (x, y, z) ∈ Ω
  let 𝓣 = tetrahedra(Ω; size = {h})
  let V = P₁(𝓣),  u ∈ V
  g(x, y, z) ≔ log(√(x^2 + y^2) / 2) / log(0.25)
  ∫_Ω ∇u·∇v = 0   ∀ v ∈ V
  u = 1 on ∂A
  u = 0 on ∂B
  e ≔ √(∫_Ω (u − g)^2)
  E ≔ ∫_Ω ∇u·∇u
model tube ≔ Tube solved by Fem
"
        );
        let out = run(&src, &Inputs::default(), &[]).unwrap_or_else(|e| panic!("{e}"));
        (out.tensors["e"].data[0], out.tensors["E"].data[0])
    };
    let (a, b) = (at(0.2), at(0.1));
    let order = (a.0 / b.0).log2();
    assert!((1.7..2.3).contains(&order), "{a:?} {b:?}, order {order}");
    let energy = 0.5 * 2.0 * std::f64::consts::PI / 4f64.ln();
    assert!((b.1 - energy).abs() < 5e-3 * energy, "{} {energy}", b.1);
}

#[test]
fn a_solid_that_cannot_be_is_refused() {
    let src = |domain: &str, mesh: &str| {
        format!(
            "definition Bad \"Bad\" : PDEs, Analysis
  let H ∈ ℝ
  let D = disk((1, 0.5), 0.25)
  let P = [0, 4] × [0, 1] ∖ D
  let Ω = {domain}
  let 𝓣 = {mesh}
  let V = P₁(𝓣),  u ∈ V
  ∫_Ω ∇u·∇v = ∫_Ω v   ∀ v ∈ V
  u = 0 on ∂Ω
model bad ≔ Bad solved by Fem
  where H = 1
"
        )
    };
    let said = |domain: &str, mesh: &str| error(&src(domain, mesh), &Inputs::default());
    // what the translator refuses is in test/math/errors/domains.math; at the run, the values
    assert!(said("P × [H, 0]", "tetrahedra(Ω; size = 0.2)").contains("its height goes from 1 to 0"));
    assert!(said("P × [0, H]", "tetrahedra(Ω; size = 0.0005)").contains("max-tensor-bytes"));
    // a rectangle along a height is a box, with its cells
    let boxed = "definition Boxed \"Boxed\" : PDEs, Analysis
  let R = [0, 2] × [0, 1]
  let Ω = R × [0, 1],  (x, y, z) ∈ Ω
  let 𝓣 = tetrahedra(Ω; cells = (2, 1, 1))
  let V = P₁(𝓣),  u ∈ V
  ∫_Ω ∇u·∇v = 0   ∀ v ∈ V
  u = x + y + z on ∂Ω
  W ≔ ∫_Ω 1
model boxed ≔ Boxed solved by Fem
";
    let out = run(boxed, &Inputs::default(), &[]).unwrap_or_else(|e| panic!("{e}"));
    close(&out, "W", 2.0, 1e-12);
}
