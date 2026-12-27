//! `faer` dense linear algebra provider (`MmsmFaer`, T5.4).

use crate::tensor::TensorData;
use faer::Mat;
use crate::eval::Solved;
use faer::linalg::solvers::Solve;
use std::collections::HashMap;
use std::sync::LazyLock;

#[derive(Debug, Clone)]
pub struct SvdOutput {
    pub u: TensorData,
    pub s: Vec<f64>,
    pub vt: TensorData,
}

#[derive(Debug, Clone)]
pub struct QrOutput {
    pub q: TensorData,
    pub r: TensorData,
}

pub fn to_faer_mat(t: &TensorData) -> Result<Mat<f64>, String> {
    if t.shape.len() != 2 {
        return Err(format!("faer expects 2D matrix, got {:?}", t.shape));
    }
    let (r, c) = (t.shape[0], t.shape[1]);
    Ok(Mat::from_fn(r, c, |i, j| t.data[i * c + j]))
}

pub fn from_faer_mat(m: &Mat<f64>) -> TensorData {
    let r = m.nrows();
    let c = m.ncols();
    let mut data = Vec::with_capacity(r * c);
    for i in 0..r {
        for j in 0..c {
            data.push(m[(i, j)]);
        }
    }
    TensorData {
        shape: vec![r, c],
        data,
        imaginary: None,
    }
}

/// √(Σ xᵢ²) by hypot, whose squares stay within the numbers.
pub fn frobenius_norm(t: &TensorData) -> f64 {
    t.data.iter().fold(0.0, |n, x| n.hypot(*x))
}

pub fn svd(t: &TensorData, rank: Option<usize>) -> Result<SvdOutput, String> {
    let m = to_faer_mat(t)?;
    let svd = m.thin_svd().map_err(|e| format!("faer thin_svd failed: {e:?}"))?;
    let u_full = from_faer_mat(&svd.U().to_owned());
    let v_full = from_faer_mat(&svd.V().to_owned());
    let s_all: Vec<f64> = svd.S().column_vector().iter().copied().collect();
    let k = rank.unwrap_or(s_all.len()).min(s_all.len());

    let (rows, cols) = (t.shape[0], t.shape[1]);
    let mut u_k = vec![0.0; rows * k];
    for i in 0..rows {
        for j in 0..k {
            u_k[i * k + j] = u_full.data[i * s_all.len() + j];
        }
    }
    let mut vt_k = vec![0.0; k * cols];
    for j in 0..k {
        for c in 0..cols {
            vt_k[j * cols + c] = v_full.data[c * s_all.len() + j];
        }
    }
    Ok(SvdOutput {
        u: TensorData::new(vec![rows, k], u_k)?,
        s: s_all[..k].to_vec(),
        vt: TensorData::new(vec![k, cols], vt_k)?,
    })
}

pub fn qr(t: &TensorData) -> Result<QrOutput, String> {
    let m = to_faer_mat(t)?;
    let qr = m.qr();
    let q = from_faer_mat(&qr.compute_Q());
    let r = from_faer_mat(&qr.R().to_owned());
    Ok(QrOutput { q, r })
}

pub fn cholesky_lower(t: &TensorData) -> Result<TensorData, String> {
    let m = to_faer_mat(t)?;
    let llt = m
        .llt(faer::Side::Lower)
        .map_err(|e| format!("faer LLT failed: {e:?}"))?;
    Ok(from_faer_mat(&llt.L().to_owned()))
}

pub fn solve_linear(a: &TensorData, b: &TensorData) -> Result<TensorData, String> {
    let ma = to_faer_mat(a)?;
    let mb = to_faer_mat(b)?;
    let lu = ma.partial_piv_lu();
    let x = lu.solve(&mb);
    Ok(from_faer_mat(&x))
}

pub fn unsupported_decomposition(name: &str) -> Result<(), String> {
    Err(format!("decomposition `{name}` not supported by faer"))
}

/// Why a matrix cannot be decomposed as asked (`E023`, Language.md 8.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotDecomposable {
    NotFinite,
    NotSymmetric,
    NotHermitian,
    NotPositiveDefinite,
    ZeroPivot,
    Singular,
    DependentColumns,
}

impl NotDecomposable {
    pub fn text(self) -> crate::Text {
        match self {
            Self::NotFinite => crate::text!("the matrix has a value that is not finite"),
            Self::NotSymmetric => crate::text!("the matrix is not symmetric"),
            Self::NotHermitian => crate::text!("the complex matrix is not Hermitian"),
            Self::NotPositiveDefinite => crate::text!("the matrix is not positive definite"),
            Self::ZeroPivot => crate::text!("a zero pivot: the matrix has no LDLᵀ without pivoting"),
            Self::Singular => crate::text!("the matrix is singular"),
            Self::DependentColumns => {
                crate::text!("the columns of the matrix are dependent: no unique least-squares solution")
            }
        }
    }
}

fn diagonal(values: &[f64]) -> TensorData {
    let n = values.len();
    let mut data = vec![0.0; n * n];
    for (i, v) in values.iter().enumerate() {
        data[i * n + i] = *v;
    }
    TensorData {
        shape: vec![n, n],
        data,
        imaginary: None,
    }
}

fn scalar(x: f64) -> TensorData {
    TensorData { shape: Vec::new(), data: vec![x], imaginary: None }
}

/// |aᵢⱼ − aⱼᵢ| ≤ 1e-12 · max |aᵢⱼ| (Language.md 8.4).
fn symmetric(t: &TensorData) -> bool {
    let n = t.shape[0];
    let scale = t.data.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    (0..n).all(|i| (0..i).all(|j| (t.data[i * n + j] - t.data[j * n + i]).abs() <= 1e-12 * scale))
}

/// The linear algebra that faer lends to the walk of the DAG (Language.md 8.4, 8.10).
pub const LINEAR_ALGEBRA: crate::eval::LinAlg = crate::eval::LinAlg { dense: linear_algebra, sparse: solve_sparse };

type Refusal = (Option<&'static str>, crate::Text);

/// The order of κ₁ = ‖A‖₁ ‖A⁻¹‖₁ of a system that was factored, from its solutions; singular when one is not finite.
fn condition<D: faer::linalg::solvers::Solve<f64>>(factors: &D, n: usize, norm: f64) -> Result<f64, NotDecomposable> {
    let column = |v: &[f64]| Mat::from_fn(n, 1, |i, _| v[i]);
    let values = |m: Mat<f64>| (0..n).map(|i| m[(i, 0)]).collect::<Vec<f64>>();
    let inverse = crate::sparse::inverse_norm_one(
        n,
        |v| values(factors.solve(column(v))),
        |v| values(factors.solve_transpose(column(v))),
    );
    let condition = norm * inverse;
    if condition.is_finite() { Ok(condition) } else { Err(NotDecomposable::Singular) }
}

/// `K \ B` with K over a set of pairs (Language.md 8.10): sparse LU with partial pivoting, the columns in the order that
/// keeps it sparse. Nothing here is of the size of the dense matrix.
pub fn solve_sparse(a: &crate::sparse::Sparse, b: &TensorData) -> Result<Solved, Refusal> {
    use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef, linalg::LuError};
    let e023 = |why: NotDecomposable| (Some("E023"), why.text());
    if a.value.iter().chain(&b.data).any(|x| !x.is_finite()) {
        return Err(e023(NotDecomposable::NotFinite));
    }
    let n = a.rows;
    let p = b.data.len() / n.max(1);
    let pattern = SymbolicSparseColMatRef::new_checked(n, n, &a.start, None, &a.index);
    let lu = SparseColMatRef::new(pattern, &a.value).sp_lu().map_err(|e| match e {
        LuError::SymbolicSingular { .. } => e023(NotDecomposable::Singular),
        LuError::Generic(e) => (None, crate::text!("the factors of the sparse matrix: ${problem}", problem = e.to_string())),
    })?;
    let condition = condition(&lu, n, a.norm_one()).map_err(e023)?;
    let x = lu.solve(Mat::from_fn(n, p, |i, j| b.data[i * p + j]));
    let data: Vec<f64> = (0..n * p).map(|k| x[(k / p, k % p)]).collect();
    if data.iter().any(|x| !x.is_finite()) {
        return Err(e023(NotDecomposable::Singular));
    }
    Ok(Solved { value: TensorData { shape: b.shape.clone(), data, imaginary: None }, condition: Some(condition) })
}

/// The factor of a sparse matrix, for one right side after another: L Lᵀ in an order that keeps it sparse when the matrix is
/// symmetric and positive definite, which is far faster, otherwise L U.
pub struct Factor {
    kind: FactorKind,
    /// The estimate of the condition number.
    pub condition: f64,
}

enum FactorKind {
    Positive(faer::sparse::linalg::solvers::Llt<usize, f64>),
    General(faer::sparse::linalg::solvers::Lu<usize, f64>),
}

impl Factor {
    pub fn of(a: &crate::sparse::Sparse) -> Result<Self, Refusal> {
        use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef, linalg::LuError};
        // symmetric but for the rounding of the sums that made it
        const ROUNDING: f64 = 1e-13;
        let e023 = |why: NotDecomposable| (Some("E023"), why.text());
        if a.value.iter().any(|x| !x.is_finite()) {
            return Err(e023(NotDecomposable::NotFinite));
        }
        let n = a.rows;
        let pattern = || SymbolicSparseColMatRef::new_checked(n, n, &a.start, None, &a.index);
        let t = a.transposed();
        let largest = a.value.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let symmetric = (&t.start, &t.index) == (&a.start, &a.index)
            && a.value.iter().zip(&t.value).all(|(x, y)| (x - y).abs() <= ROUNDING * largest);
        if symmetric
            && let Ok(factor) = SparseColMatRef::new(pattern(), &a.value).sp_cholesky(faer::Side::Lower)
            && let Ok(condition) = condition(&factor, n, a.norm_one())
        {
            return Ok(Self { kind: FactorKind::Positive(factor), condition });
        }
        let factor = SparseColMatRef::new(pattern(), &a.value).sp_lu().map_err(|e| match e {
            LuError::SymbolicSingular { .. } => e023(NotDecomposable::Singular),
            LuError::Generic(e) => (None, crate::text!("the factors of the sparse matrix: ${problem}", problem = e.to_string())),
        })?;
        let condition = condition(&factor, n, a.norm_one()).map_err(e023)?;
        Ok(Self { kind: FactorKind::General(factor), condition })
    }

    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let b = Mat::from_fn(b.len(), 1, |i, _| b[i]);
        let x = match &self.kind {
            FactorKind::Positive(f) => f.solve(b),
            FactorKind::General(f) => f.solve(b),
        };
        (0..x.nrows()).map(|k| x[(k, 0)]).collect()
    }
}

/// The eigenvalues of `a`, by their real part and then by the imaginary one, and the eigenvectors in the columns, of
/// norm 2 equal to 1 and with the element of largest modulus above 0.
fn eigen(a: &Mat<f64>) -> Result<(TensorData, TensorData), NotDecomposable> {
    eigen_of(a.nrows(), faer::linalg::solvers::Eigen::new_from_real(a.as_ref()).map_err(|_| NotDecomposable::NotFinite)?)
}

/// [`eigen`] of a complex matrix.
fn complex_eigen(a: &Mat<faer::c64>) -> Result<(TensorData, TensorData), NotDecomposable> {
    eigen_of(a.nrows(), faer::linalg::solvers::Eigen::new(a.as_ref()).map_err(|_| NotDecomposable::NotFinite)?)
}

fn eigen_of(n: usize, e: faer::linalg::solvers::Eigen<f64>) -> Result<(TensorData, TensorData), NotDecomposable> {
    let values: Vec<_> = e.S().column_vector().iter().copied().collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|i, j| values[*i].re.total_cmp(&values[*j].re).then(values[*i].im.total_cmp(&values[*j].im)));
    let mut vectors = (vec![0.0; n * n], vec![0.0; n * n]);
    for (column, j) in order.iter().enumerate() {
        let v: Vec<_> = (0..n).map(|i| e.U()[(i, *j)]).collect();
        let size = |z: &num_complex::Complex64| z.re.hypot(z.im);
        let largest = v.iter().copied().fold(v[0], |m, z| if size(&z) > size(&m) { z } else { m });
        let norm = v.iter().map(|z| size(z).powi(2)).sum::<f64>().sqrt();
        // divided by the phase of its largest element, whose own imaginary part is then 0
        let turn = largest.conj() / (size(&largest) * norm);
        for (i, z) in v.iter().enumerate() {
            let w = z * turn;
            (vectors.0[i * n + column], vectors.1[i * n + column]) = (w.re, if *z == largest { 0.0 } else { w.im });
        }
    }
    let of = |shape: Vec<usize>, re: Vec<f64>, im: Vec<f64>| TensorData { shape, data: re, imaginary: Some(im) };
    let sorted = |part: fn(&num_complex::Complex64) -> f64| order.iter().map(|i| part(&values[*i])).collect::<Vec<f64>>();
    Ok((of(vec![n], sorted(|z| z.re), sorted(|z| z.im)), of(vec![n, n], vectors.0, vectors.1)))
}

/// The coefficients b₀ … b_m of the diagonal Padé approximant of degree m to eˣ (Higham 2005, table 2.3).
fn pade_coefficients(m: usize) -> &'static [f64] {
    match m {
        3 => &[120.0, 60.0, 12.0, 1.0],
        5 => &[30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0],
        7 => &[17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0],
        9 => &[17643225600.0, 8821612800.0, 2075673600.0, 302702400.0, 30270240.0, 2162160.0, 110880.0, 3960.0, 90.0, 1.0],
        _ => &[
            64764752532480000.0,
            32382376266240000.0,
            7771770303897600.0,
            1187353796428800.0,
            129060195264000.0,
            10559470521600.0,
            670442572800.0,
            33522128640.0,
            1323241920.0,
            40840800.0,
            960960.0,
            16380.0,
            182.0,
            1.0,
        ],
    }
}

/// The largest 1-norm of A for which the approximant of degree 3, 5, 7, 9 is accurate to the unit roundoff, and θ₁₃
/// (Higham 2005, table 2.3, as scipy's `expm`).
const PADE_THETA: [(usize, f64); 4] =
    [(3, 1.495585217958292e-2), (5, 2.539398330063230e-1), (7, 9.504178996162932e-1), (9, 2.097847961257068)];
const PADE_THETA_13: f64 = 5.371920351148152;

/// e^A of a square A by scaling and squaring (Language.md 8.4, `expm`), for the real and the complex numbers.
macro_rules! exponential {
    ($name:ident, $t:ty, $modulus:expr, $of:expr) => {
        fn $name(a: &Mat<$t>) -> Mat<$t> {
            let n = a.nrows();
            let norm = (0..n).map(|j| (0..n).map(|i| $modulus(a[(i, j)])).sum::<f64>()).fold(0.0, f64::max);
            let times = |m: &Mat<$t>, c: f64| Mat::from_fn(n, n, |i, j| m[(i, j)] * $of(c));
            let identity = Mat::<$t>::identity(n, n);
            let (u, v, squarings) = match PADE_THETA.iter().find(|(_, theta)| norm <= *theta) {
                Some((m, _)) => {
                    let b = pade_coefficients(*m);
                    let a2 = a * a;
                    // I, A², A⁴, … up to A^{m−1}
                    let mut even = vec![identity.clone()];
                    for k in 1..=(m - 1) / 2 {
                        let next = &even[k - 1] * &a2;
                        even.push(next);
                    }
                    let (mut odd, mut v) = (Mat::<$t>::zeros(n, n), Mat::<$t>::zeros(n, n));
                    for (k, power) in even.iter().enumerate() {
                        odd += times(power, b[2 * k + 1]);
                        v += times(power, b[2 * k]);
                    }
                    (a * &odd, v, 0)
                }
                None => {
                    // A / 2ˢ, exact: a power of 2
                    let s = (norm / PADE_THETA_13).log2().ceil().max(0.0) as i32;
                    let a = times(a, 0.5f64.powi(s));
                    let b = pade_coefficients(13);
                    let a2 = &a * &a;
                    let a4 = &a2 * &a2;
                    let a6 = &a4 * &a2;
                    let inner = &a6 * (times(&a6, b[13]) + times(&a4, b[11]) + times(&a2, b[9]))
                        + times(&a6, b[7])
                        + times(&a4, b[5])
                        + times(&a2, b[3])
                        + times(&identity, b[1]);
                    let v = &a6 * (times(&a6, b[12]) + times(&a4, b[10]) + times(&a2, b[8]))
                        + times(&a6, b[6])
                        + times(&a4, b[4])
                        + times(&a2, b[2])
                        + times(&identity, b[0]);
                    (&a * &inner, v, s)
                }
            };
            // r = (V − U)⁻¹ (V + U), squared s times
            let mut r = (&v - &u).partial_piv_lu().solve(&v + &u);
            for _ in 0..squarings {
                r = &r * &r;
            }
            r
        }
    };
}
exponential!(real_exponential, f64, f64::abs, |c: f64| c);
exponential!(complex_exponential, faer::c64, |z: faer::c64| z.norm(), |c: f64| faer::c64::new(c, 0.0));

/// The order of κ₁ = ‖A‖₁ ‖A⁻¹‖₁ of a complex A that was factored: the estimate of [`crate::sparse::inverse_norm_one`] with
/// the phases yᵢ/|yᵢ| in place of the signs and Aᴴ in place of Aᵀ (Higham 1988, LAPACK's `zlacon`).
fn complex_condition(lu: &faer::linalg::solvers::PartialPivLu<faer::c64>, a: &Mat<faer::c64>) -> Result<f64, NotDecomposable> {
    let n = a.nrows();
    let zero = faer::c64::new(0.0, 0.0);
    let column = |v: &[faer::c64]| Mat::from_fn(n, 1, |i, _| v[i]);
    let solve = |v: &[faer::c64]| {
        let x = lu.solve(column(v));
        (0..n).map(|i| x[(i, 0)]).collect::<Vec<_>>()
    };
    // A⁻ᴴ v = conj(A⁻ᵀ conj(v))
    let solve_adjoint = |v: &[faer::c64]| {
        let conj: Vec<_> = v.iter().map(|z| z.conj()).collect();
        let x = lu.solve_transpose(column(&conj));
        (0..n).map(|i| x[(i, 0)].conj()).collect::<Vec<_>>()
    };
    let size = |v: &[faer::c64]| v.iter().map(|z| z.norm()).sum::<f64>();
    let norm = (0..n).map(|j| (0..n).map(|i| a[(i, j)].norm()).sum::<f64>()).fold(0.0, f64::max);
    if n == 0 {
        return Ok(0.0);
    }
    let mut x = vec![faer::c64::new(1.0 / n as f64, 0.0); n];
    let mut best = 0.0;
    for round in 0..5 {
        let y = solve(&x);
        let s = size(&y);
        if !s.is_finite() {
            return Err(NotDecomposable::Singular);
        }
        if round > 0 && s <= best {
            break;
        }
        best = s;
        let phases: Vec<_> = y.iter().map(|z| if *z == zero { faer::c64::new(1.0, 0.0) } else { z / z.norm() }).collect();
        let z = solve_adjoint(&phases);
        let at = (0..n).fold(0, |m, i| if z[i].norm() > z[m].norm() { i } else { m });
        if z[at].norm() <= z.iter().zip(&x).map(|(a, b)| (a.conj() * b).re).sum::<f64>() {
            break;
        }
        x = vec![zero; n];
        x[at] = faer::c64::new(1.0, 0.0);
    }
    let last = (n - 1).max(1) as f64;
    let alternate: Vec<_> =
        (0..n).map(|i| faer::c64::new((if i % 2 == 0 { 1.0 } else { -1.0 }) * (1.0 + i as f64 / last), 0.0)).collect();
    let other = 2.0 * size(&solve(&alternate)) / (3.0 * n as f64);
    let condition = norm * best.max(other);
    if condition.is_finite() { Ok(condition) } else { Err(NotDecomposable::Singular) }
}

/// `A \ B`, `A⁻¹`, `A†`, e^A, rank, condition and eigenvalues when A or B is complex (Language.md 8.4): as for real
/// numbers.
fn complex_linear_algebra(ty: &str, args: &[TensorData], parameter: Option<f64>) -> Result<Solved, Refusal> {
    let e023 = |why: NotDecomposable| (Some("E023"), why.text());
    let of = |t: &TensorData, rows: usize, cols: usize| {
        let im = t.imaginary.clone().unwrap_or_else(|| vec![0.0; t.data.len()]);
        Mat::from_fn(rows, cols, |i, j| faer::c64::new(t.data[i * cols + j], im[i * cols + j]))
    };
    let back = |m: &Mat<faer::c64>, shape: Vec<usize>| {
        let (r, c) = (m.nrows(), m.ncols());
        let mut out = TensorData { shape, data: Vec::with_capacity(r * c), imaginary: Some(Vec::with_capacity(r * c)) };
        for i in 0..r {
            for j in 0..c {
                out.data.push(m[(i, j)].re);
                out.imaginary.as_mut().expect("complex").push(m[(i, j)].im);
            }
        }
        out
    };
    let a = &args[0];
    let (m, n) = (a.shape[0], a.shape[1]);
    let ma = of(a, m, n);
    let mut condition_of = None;
    let mut lu_of = || {
        let lu = ma.partial_piv_lu();
        let u = lu.U();
        if (0..n).any(|i| u[(i, i)] == faer::c64::new(0.0, 0.0)) {
            return Err(e023(NotDecomposable::Singular));
        }
        condition_of = Some(complex_condition(&lu, &ma).map_err(e023)?);
        Ok(lu)
    };
    let singular_values = || -> Result<Vec<f64>, Refusal> { ma.singular_values().map_err(|_| e023(NotDecomposable::NotFinite)) };
    let real = |x: f64| TensorData { shape: Vec::new(), data: vec![x], imaginary: None };
    let out = match ty {
        "TtMatrixInverse" => back(&lu_of()?.solve(Mat::<faer::c64>::identity(n, n)), vec![n, n]),
        "TtMatrixPseudoInverse" => {
            let svd = ma.thin_svd().map_err(|_| e023(NotDecomposable::NotFinite))?;
            let s: Vec<f64> = svd.S().column_vector().iter().map(|z| z.re).collect();
            let tol = m.max(n) as f64 * f64::EPSILON * s.iter().fold(0.0_f64, |x, y| x.max(*y));
            let (u, v) = (svd.U(), svd.V());
            // A† = V Σ⁺ Uᴴ, n × m
            let p = Mat::from_fn(n, m, |i, j| {
                (0..s.len()).filter(|&k| s[k] > tol).fold(faer::c64::new(0.0, 0.0), |acc, k| acc + v[(i, k)] * u[(j, k)].conj() / s[k])
            });
            back(&p, vec![n, m])
        }
        "TtMatrixRank" => {
            let s = singular_values()?;
            let tol = parameter.unwrap_or(m.max(n) as f64 * f64::EPSILON * s.iter().fold(0.0_f64, |x, y| x.max(*y)));
            return Ok(Solved { value: real(s.iter().filter(|x| **x > tol).count() as f64), condition: None });
        }
        "TtMatrixCondition" => {
            let s = singular_values()?;
            let (largest, least) = s.iter().fold((0.0_f64, f64::INFINITY), |(x, y), v| (x.max(*v), y.min(*v)));
            return Ok(Solved { value: real(if least == 0.0 { f64::INFINITY } else { largest / least }), condition: None });
        }
        "TtEigenvalues" | "TtEigenvectors" => {
            if m != n {
                return Err((None, crate::text!("A must be square: it is ${rows} × ${cols}", rows = m, cols = n)));
            }
            let (values, vectors) = complex_eigen(&ma).map_err(e023)?;
            if ty == "TtEigenvalues" { values } else { vectors }
        }
        "TtMatrixExp" => back(&complex_exponential(&ma), vec![n, n]),
        "TtTensorSolve" => {
            let b = &args[1];
            let p = b.shape.get(1).copied().unwrap_or(1);
            let mb = of(b, m, p);
            let x = if m == n {
                lu_of()?.solve(&mb)
            } else {
                let qr = ma.qr();
                let r = qr.thin_R();
                let rmax = (0..n).fold(0.0_f64, |x, i| x.max(r[(i, i)].norm()));
                if (0..n).any(|i| r[(i, i)].norm() <= m.max(n) as f64 * f64::EPSILON * rmax) {
                    return Err(e023(NotDecomposable::DependentColumns));
                }
                faer::linalg::solvers::SolveLstsq::solve_lstsq(&qr, &mb)
            };
            back(&x, if b.shape.len() == 1 { vec![n] } else { vec![n, p] })
        }
        _ => return Err((Some("E013"), crate::text!("the operation does not take complex numbers"))),
    };
    let finite = |v: &Vec<f64>| v.iter().all(|x| x.is_finite());
    if !finite(&out.data) || !out.imaginary.as_ref().is_some_and(finite) {
        return Err(match ty {
            "TtMatrixExp" => (Some("E023"), crate::text!("e^A is too large for numbers of 64 bits")),
            _ => e023(NotDecomposable::Singular),
        });
    }
    Ok(Solved { value: out, condition: condition_of })
}

/// `A \ B`, `A⁻¹`, `A†` for the walk of the DAG ([`crate::eval::LinAlg`], Language.md 8.4): LU for a square A, QR
/// least squares for a tall one, the thin SVD for the pseudoinverse.
pub fn linear_algebra(ty: &str, args: &[TensorData], parameter: Option<f64>) -> Result<Solved, Refusal> {
    let e023 = |why: NotDecomposable| (Some("E023"), why.text());
    let parts = |t: &TensorData| t.data.iter().chain(t.imaginary.iter().flatten()).any(|x| !x.is_finite());
    if args.iter().any(parts) {
        return Err(e023(NotDecomposable::NotFinite));
    }
    let a = &args[0];
    if a.shape.len() != 2 {
        return Err((
            None,
            crate::text!(
                "A must be a matrix: its shape is ${shape}",
                shape = format!("{:?}", a.shape)
            ),
        ));
    }
    let (m, n) = (a.shape[0], a.shape[1]);
    let square = || match m == n {
        true => Ok(()),
        false => Err((None, crate::text!("A must be square: it is ${rows} × ${cols}", rows = m, cols = n))),
    };
    if ty == "TtMatrixExp" {
        square()?;
    }
    if args.iter().any(|t| t.imaginary.is_some()) {
        if ty == "TtTensorSolve" {
            let b = &args[1];
            if b.shape.len() > 2 || b.shape.first() != Some(&m) || m < n {
                // the same checks as for real numbers, on the parts
                let parts: Vec<TensorData> =
                    args.iter().map(|t| TensorData { imaginary: None, ..t.clone() }).collect();
                return linear_algebra(ty, &parts, parameter).and(Err((None, crate::text!("the operation does not take complex numbers"))));
            }
        } else if ty == "TtMatrixInverse" {
            square()?;
        }
        return complex_linear_algebra(ty, args, parameter);
    }
    let ma = to_faer_mat(a).map_err(|_| e023(NotDecomposable::NotFinite))?;
    let mut condition_of = None;
    let mut lu_of = || -> Result<faer::linalg::solvers::PartialPivLu<f64>, Refusal> {
        square()?;
        let lu = ma.partial_piv_lu();
        let u = lu.U();
        if (0..n).any(|i| u[(i, i)] == 0.0) {
            return Err(e023(NotDecomposable::Singular));
        }
        let norm = (0..n).map(|j| (0..n).map(|i| a.data[i * n + j].abs()).sum()).fold(0.0, f64::max);
        condition_of = Some(condition(&lu, n, norm).map_err(e023)?);
        Ok(lu)
    };
    let singular_values = || -> Result<Vec<f64>, Refusal> {
        ma.singular_values().map_err(|_| e023(NotDecomposable::NotFinite))
    };
    let out = match ty {
        "TtMatrixInverse" => from_faer_mat(&lu_of()?.solve(Mat::<f64>::identity(n, n))),
        "TtMatrixPseudoInverse" => {
            let svd = ma.thin_svd().map_err(|_| e023(NotDecomposable::NotFinite))?;
            let s: Vec<f64> = svd.S().column_vector().iter().copied().collect();
            let smax = s.iter().fold(0.0_f64, |x, y| x.max(*y));
            // numpy's pinv: singular values up to max(m, n) · ε · σ_max count as 0
            let tol = m.max(n) as f64 * f64::EPSILON * smax;
            let (u, v) = (svd.U(), svd.V());
            // A† = V Σ⁺ Uᵀ, n × m
            let p = Mat::from_fn(n, m, |i, j| {
                (0..s.len())
                    .filter(|&k| s[k] > tol)
                    .map(|k| v[(i, k)] * u[(j, k)] / s[k])
                    .sum()
            });
            from_faer_mat(&p)
        }
        "TtTensorSolve" => {
            let b = &args[1];
            let (b_rows, b_cols) = match b.shape.as_slice() {
                [r] => (*r, None),
                [r, c] => (*r, Some(*c)),
                other => {
                    return Err((
                        None,
                        crate::text!(
                            "B must be a vector or a matrix: its shape is ${shape}",
                            shape = format!("{other:?}")
                        ),
                    ));
                }
            };
            if b_rows != m {
                return Err((
                    None,
                    crate::text!(
                        "`\\` needs as many rows on both sides: A has ${rows}, B ${b_rows}",
                        rows = m,
                        b_rows
                    ),
                ));
            }
            if m < n {
                return Err((
                    None,
                    crate::text!(
                        "`\\` with fewer equations than unknowns: A is ${rows} × ${cols}",
                        rows = m,
                        cols = n
                    ),
                ));
            }
            let p = b_cols.unwrap_or(1);
            let mb = Mat::from_fn(m, p, |i, j| b.data[i * p + j]);
            let x = if m == n {
                lu_of()?.solve(&mb)
            } else {
                let qr = ma.qr();
                let r = qr.thin_R();
                // numpy's matrix_rank: |rᵢᵢ| up to max(m, n) · ε · max |rⱼⱼ| counts as 0
                let rmax = (0..n).fold(0.0_f64, |x, i| x.max(r[(i, i)].abs()));
                if (0..n).any(|i| r[(i, i)].abs() <= m.max(n) as f64 * f64::EPSILON * rmax) {
                    return Err(e023(NotDecomposable::DependentColumns));
                }
                faer::linalg::solvers::SolveLstsq::solve_lstsq(&qr, &mb)
            };
            let mut x = from_faer_mat(&x);
            if b_cols.is_none() {
                x.shape = vec![n];
            }
            x
        }
        "TtMatrixRank" => {
            let s = singular_values()?;
            let largest = s.iter().fold(0.0_f64, |x, y| x.max(*y));
            // numpy's matrix_rank
            let tol = parameter.unwrap_or(m.max(n) as f64 * f64::EPSILON * largest);
            scalar(s.iter().filter(|x| **x > tol).count() as f64)
        }
        "TtMatrixCondition" => {
            let s = singular_values()?;
            let (largest, least) = s.iter().fold((0.0_f64, f64::INFINITY), |(x, y), v| (x.max(*v), y.min(*v)));
            let condition = if least == 0.0 { f64::INFINITY } else { largest / least };
            return Ok(Solved { value: scalar(condition), condition: None });
        }
        "TtEigenvalues" | "TtEigenvectors" => {
            square()?;
            let (values, vectors) = eigen(&ma).map_err(e023)?;
            if ty == "TtEigenvalues" { values } else { vectors }
        }
        "TtMatrixExp" => {
            let e = from_faer_mat(&real_exponential(&ma));
            if e.data.iter().any(|x| !x.is_finite()) {
                return Err((Some("E023"), crate::text!("e^A is too large for numbers of 64 bits")));
            }
            e
        }
        _ => {
            return Err((
                None,
                crate::text!("${operation} is not linear algebra", operation = ty.to_string()),
            ));
        }
    };
    if out.data.iter().any(|x| !x.is_finite()) {
        return Err(e023(NotDecomposable::Singular));
    }
    Ok(Solved { value: out, condition: condition_of })
}

/// A complex matrix of faer from its parts.
fn complex_mat(t: &TensorData) -> Mat<faer::c64> {
    let (r, c) = (t.shape[0], t.shape[1]);
    let im = t.imaginary.clone().unwrap_or_else(|| vec![0.0; t.data.len()]);
    Mat::from_fn(r, c, |i, j| faer::c64::new(t.data[i * c + j], im[i * c + j]))
}

/// The parts of a complex matrix of faer.
fn from_complex_mat(m: faer::MatRef<'_, faer::c64>) -> TensorData {
    let (r, c) = (m.nrows(), m.ncols());
    let at = |k: usize| m[(k / c, k % c)];
    TensorData {
        shape: vec![r, c],
        data: (0..r * c).map(|k| at(k).re).collect(),
        imaginary: Some((0..r * c).map(|k| at(k).im).collect()),
    }
}

/// |aᵢⱼ − āⱼᵢ| ≤ 1e-12 · max |aᵢⱼ|, and so |Im aᵢᵢ| (Language.md 8.4, Of a complex matrix).
fn hermitian(t: &TensorData) -> bool {
    let a = complex_mat(t);
    let n = a.nrows();
    let scale = (0..n * n).fold(0.0_f64, |m, k| m.max(a[(k / n, k % n)].norm()));
    (0..n).all(|i| (0..=i).all(|j| (a[(i, j)] - a[(j, i)].conj()).norm() <= 1e-12 * scale))
}

/// The factors of the decomposition `ty` of a complex `a` (Language.md 8.4, Of a complex matrix): conjugate transposes in
/// place of the transposes, Σ, Λ, D of `ldl` and P real.
fn complex_decompose(
    ty: &str,
    a: &TensorData,
    rank: Option<usize>,
) -> Result<Vec<(&'static str, TensorData)>, NotDecomposable> {
    let m = complex_mat(a);
    let (rows, cols) = (m.nrows(), m.ncols());
    let real = |values: Vec<f64>| diagonal(&values);
    Ok(match ty {
        "TtSvd" | "TtSvdTruncated" => {
            let svd = m.thin_svd().map_err(|_| NotDecomposable::NotFinite)?;
            let s: Vec<f64> = svd.S().column_vector().iter().map(|z| z.re).collect();
            let k = rank.unwrap_or(s.len()).min(s.len());
            let (u, v) = (svd.U(), svd.V());
            // A = U Σ Vᴴ: the factor on the right is Vᴴ
            let vh = Mat::from_fn(k, cols, |i, j| v[(j, i)].conj());
            vec![
                ("leftMatrixId", from_complex_mat(u.subcols(0, k))),
                ("diagMatrixId", real(s[..k].to_vec())),
                ("rightMatrixId", from_complex_mat(vh.as_ref())),
            ]
        }
        "TtLuDecomp" => {
            let lu = m.partial_piv_lu();
            let l = lu.P().inverse() * lu.L();
            vec![("leftMatrixId", from_complex_mat(l.as_ref())), ("rightMatrixId", from_complex_mat(lu.U()))]
        }
        "TtQrDecomp" => {
            let qr = m.qr();
            vec![
                ("leftMatrixId", from_complex_mat(qr.compute_thin_Q().as_ref())),
                ("rightMatrixId", from_complex_mat(qr.thin_R())),
            ]
        }
        "TtQrPivotDecomp" => {
            let qr = m.col_piv_qr();
            let p = qr.P() * Mat::<f64>::identity(cols, cols);
            vec![
                ("leftMatrixId", from_complex_mat(qr.compute_thin_Q().as_ref())),
                ("diagMatrixId", from_complex_mat(qr.thin_R())),
                ("rightMatrixId", from_faer_mat(&p)),
            ]
        }
        "TtLDLPivotDecomp" => {
            let f = m.lblt(faer::Side::Lower);
            let l = f.P().inverse() * f.L();
            let (diag, sub) = (f.B_diag().column_vector(), f.B_subdiag().column_vector());
            // D is Hermitian: its upper side is the conjugate of the lower one
            let d = Mat::from_fn(rows, rows, |i, j| match (i as isize) - (j as isize) {
                0 => faer::c64::new(diag[i].re, 0.0),
                1 => sub[j],
                -1 => sub[i].conj(),
                _ => faer::c64::new(0.0, 0.0),
            });
            vec![("leftMatrixId", from_complex_mat(l.as_ref())), ("diagMatrixId", from_complex_mat(d.as_ref()))]
        }
        "TtCholeskyDecomp" => {
            let llt = m.llt(faer::Side::Lower).map_err(|_| NotDecomposable::NotPositiveDefinite)?;
            vec![("leftMatrixId", from_complex_mat(llt.L()))]
        }
        "TtLDLDecomp" => {
            let ldl = m.ldlt(faer::Side::Lower).map_err(|_| NotDecomposable::ZeroPivot)?;
            let d: Vec<f64> = ldl.D().column_vector().iter().map(|z| z.re).collect();
            vec![("leftMatrixId", from_complex_mat(ldl.L())), ("diagMatrixId", real(d))]
        }
        "TtEigh" => {
            let e = m.self_adjoint_eigen(faer::Side::Lower).map_err(|_| NotDecomposable::NotFinite)?;
            let w: Vec<f64> = e.S().column_vector().iter().map(|z| z.re).collect();
            vec![("diagMatrixId", real(w)), ("leftMatrixId", from_complex_mat(e.U()))]
        }
        _ => return Err(NotDecomposable::NotFinite),
    })
}

/// The factors of a decomposition of `a`, by their `MatrixDecomposition` field (Language.md 8.4); `None` for a type
/// faer does not decompose.
#[allow(clippy::type_complexity)]
pub fn decompose(
    ty: &str,
    a: &TensorData,
    rank: Option<usize>,
) -> Option<Result<Vec<(&'static str, TensorData)>, NotDecomposable>> {
    if !DECOMPOSITIONS.contains(&ty) {
        return None;
    }
    if a.data.iter().chain(a.imaginary.iter().flatten()).any(|x| !x.is_finite()) {
        return Some(Err(NotDecomposable::NotFinite));
    }
    let needs_symmetry = matches!(ty, "TtCholeskyDecomp" | "TtLDLDecomp" | "TtLDLPivotDecomp" | "TtEigh");
    if a.imaginary.is_some() {
        if needs_symmetry && !hermitian(a) {
            return Some(Err(NotDecomposable::NotHermitian));
        }
        return Some(complex_decompose(ty, a, rank));
    }
    if needs_symmetry && !symmetric(a) {
        return Some(Err(NotDecomposable::NotSymmetric));
    }
    let m = to_faer_mat(a).ok()?;
    Some(match ty {
        "TtSvd" | "TtSvdTruncated" => svd(a, rank).map_err(|_| NotDecomposable::NotFinite).map(|out| {
            let sigma = diagonal(&out.s);
            vec![
                ("leftMatrixId", out.u),
                ("diagMatrixId", sigma),
                ("rightMatrixId", out.vt),
            ]
        }),
        "TtLuDecomp" => {
            let lu = m.partial_piv_lu();
            // P A = L₀ U: the row exchanges go into L, so that A = (Pᵀ L₀) U
            let l = lu.P().inverse() * lu.L();
            Ok(vec![
                ("leftMatrixId", from_faer_mat(&l)),
                ("rightMatrixId", from_faer_mat(&lu.U().to_owned())),
            ])
        }
        "TtQrDecomp" => {
            let qr = m.qr();
            Ok(vec![
                ("leftMatrixId", from_faer_mat(&qr.compute_thin_Q())),
                ("rightMatrixId", from_faer_mat(&qr.thin_R().to_owned())),
            ])
        }
        "TtQrPivotDecomp" => {
            let qr = m.col_piv_qr();
            let n = m.ncols();
            // A P₀ᵀ = Q R: the factor on the right is P₀
            let p = qr.P() * Mat::<f64>::identity(n, n);
            Ok(vec![
                ("leftMatrixId", from_faer_mat(&qr.compute_thin_Q())),
                ("diagMatrixId", from_faer_mat(&qr.thin_R().to_owned())),
                ("rightMatrixId", from_faer_mat(&p)),
            ])
        }
        "TtLDLPivotDecomp" => {
            let f = m.lblt(faer::Side::Lower);
            let n = m.nrows();
            // P A Pᵀ = L₀ D L₀ᵀ: the exchanges go into L, as for `lu`
            let l = f.P().inverse() * f.L();
            let d = Mat::from_fn(n, n, |i, j| match i.abs_diff(j) {
                0 => f.B_diag().column_vector()[i],
                1 => f.B_subdiag().column_vector()[i.min(j)],
                _ => 0.0,
            });
            Ok(vec![("leftMatrixId", from_faer_mat(&l)), ("diagMatrixId", from_faer_mat(&d))])
        }
        "TtCholeskyDecomp" => m
            .llt(faer::Side::Lower)
            .map(|llt| vec![("leftMatrixId", from_faer_mat(&llt.L().to_owned()))])
            .map_err(|_| NotDecomposable::NotPositiveDefinite),
        "TtLDLDecomp" => m
            .ldlt(faer::Side::Lower)
            .map(|ldl| {
                let d: Vec<f64> = ldl.D().column_vector().iter().copied().collect();
                vec![
                    ("leftMatrixId", from_faer_mat(&ldl.L().to_owned())),
                    ("diagMatrixId", diagonal(&d)),
                ]
            })
            .map_err(|_| NotDecomposable::ZeroPivot),
        "TtEigh" => m
            .self_adjoint_eigen(faer::Side::Lower)
            .map(|e| {
                let w: Vec<f64> = e.S().column_vector().iter().copied().collect();
                vec![
                    ("diagMatrixId", diagonal(&w)),
                    ("leftMatrixId", from_faer_mat(&e.U().to_owned())),
                ]
            })
            .map_err(|_| NotDecomposable::NotFinite),
        _ => return None,
    })
}

/// `MmsmFaer`: dense linear algebra. The decompositions the model states (`TtSvd`, `TtSvdTruncated`, `TtLuDecomp`,
/// `TtQrDecomp`, `TtCholeskyDecomp`, `TtLDLDecomp`, `TtEigh`, with their `MatrixDecomposition` factors) are computed
/// by faer; the rest of the DAG is read by [`crate::eval::Eval`] with
/// the factors in place of their matrices. A decomposition faer does not have is an error that names it.
pub struct FaerProvider;

/// Decompositions faer computes; any other `Tt…Decomp` is refused at compile time.
const DECOMPOSITIONS: &[&str] = &[
    "TtSvd",
    "TtSvdTruncated",
    "TtLuDecomp",
    "TtQrDecomp",
    "TtCholeskyDecomp",
    "TtLDLDecomp",
    "TtQrPivotDecomp",
    "TtLDLPivotDecomp",
    "TtEigh",
];

impl crate::MathProvider for FaerProvider {
    fn engine(&self) -> &'static str {
        "MmsmFaer"
    }

    fn version(&self) -> &'static str {
        "faer 0.22"
    }

    fn capabilities(&self) -> &[&'static str] {
        &FAER_OPERATIONS
    }

    fn complex(&self) -> bool {
        true
    }

    fn compile(
        &self,
        ir: &math_ir::MathIr,
        plan: &crate::PlanRequest,
    ) -> Result<Box<dyn crate::Plan>, crate::MathError> {
        let view = crate::model::ModelView::new(ir, plan.model_id.as_deref())?;
        crate::require_capabilities(&view, self)?;
        Ok(Box::new(FaerPlan {
            ir: ir.clone(),
            request: plan.clone(),
        }))
    }
}

/// Every operation of the reference executor, which reads the model with the factors in the place of their matrices,
/// and faer's own.
static FAER_OPERATIONS: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    let own = [
        "TtSvd",
        "TtSvdTruncated",
        "TtLuDecomp",
        "TtQrDecomp",
        "TtCholeskyDecomp",
        "TtLDLDecomp",
        "TtQrPivotDecomp",
        "TtLDLPivotDecomp",
        "TtEigh",
        "TtTensorSolve",
        "TtMatrixInverse",
        "TtMatrixPseudoInverse",
        "TtMatrixRank",
        "TtMatrixCondition",
        "TtEigenvalues",
        "TtEigenvectors",
        "TtMatrixExp",
    ];
    [crate::eval::REFERENCE_OPERATIONS, &own].concat()
});

struct FaerPlan {
    ir: math_ir::MathIr,
    request: crate::PlanRequest,
}

impl crate::Plan for FaerPlan {
    fn execute(
        &mut self,
        inputs: &crate::Inputs,
        budget: &crate::RunBudget,
    ) -> Result<crate::Outputs, crate::MathError> {
        use crate::MathError;
        use crate::eval::Eval;
        use crate::model::{ModelView, SymbolKind};
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.set_request(&self.request);
        view.bind_inputs(inputs)?;
        view.check_sizes(budget.max_tensor_bytes, &self.request.outputs)?;
        let outputs = if self.request.outputs.is_empty() {
            crate::default_outputs(&view)
        } else {
            self.request.outputs.clone()
        };
        let mut ev: Eval<'_, '_, f64> = Eval::new(&view);
        ev.stop = Some(budget.stop.clone());
        ev.max_bytes = budget.max_tensor_bytes;
        ev.linalg = Some(LINEAR_ALGEBRA);
        let mut factors: HashMap<String, TensorData> = HashMap::new();
        let types = crate::complex::Types::of(&view)?;
        let mut walk = crate::complex::Walk::new(&mut ev, types);
        for t in view.linked_transformations() {
            let ty = view
                .transformation(&t)
                .and_then(|a| a.get("transformationTypeEnumId"))
                .cloned()
                .unwrap_or_default();
            if !DECOMPOSITIONS.contains(&ty.as_str()) {
                // another decomposition is refused below if an output needs it
                continue;
            }
            let d = view.record("moqui.math.MatrixDecomposition", &t).ok_or_else(|| {
                MathError::at(
                    crate::text!("${operation} without a MatrixDecomposition", operation = ty.clone()),
                    &t,
                )
            })?;
            let op = view.operands(&t).first().cloned().ok_or_else(|| {
                MathError::at(
                    crate::text!("${operation} without an operand", operation = ty.clone()),
                    &t,
                )
            })?;
            let a = match walk.is_complex(&t) {
                true => walk.complex_operand(&op)?,
                false => walk
                    .real_operand(&op)?
                    .to_f64()
                    .ok_or_else(|| MathError::at("an operand that is not numeric", &t))?,
            };
            if a.shape.len() != 2 {
                return Err(MathError::at(
                    crate::text!("${operation} of an array that is not a matrix", operation = ty.clone()),
                    &t,
                ));
            }
            let rank = d.get("rankApproximation").and_then(|v| v.parse::<usize>().ok());
            let parts = match decompose(&ty, &a, rank) {
                Some(Ok(parts)) => parts,
                Some(Err(why)) => {
                    return Err(MathError::coded(
                        "E023",
                        crate::text!("${operation}: ${problem}", operation = ty.clone(), problem = @why.text()),
                        &t,
                    ));
                }
                None => continue,
            };
            for (field, value) in parts {
                if let Some(m) = d.get(field) {
                    walk.put(m, &value)?;
                    factors.insert(m.clone(), value);
                }
            }
        }
        let mut out = crate::Outputs::default();
        for name in outputs {
            budget.check()?;
            let sym = view.symbol(&name).ok_or_else(|| {
                MathError::at(
                    crate::text!(
                        "output `${name}` not declared in ${definition}",
                        name,
                        definition = &view.def_id
                    ),
                    &view.def_id,
                )
            })?;
            if let Some(v) = factors.get(&sym.record) {
                out.tensors.insert(name, v.clone());
                continue;
            }
            if sym.kind == SymbolKind::Array
                && let Some((t, ty)) = self.decomposition_of(&view, &sym.record)
            {
                return Err(MathError::at(
                    crate::text!(
                        "decomposition ${operation} not supported by faer (`${name}`)",
                        operation = ty,
                        name
                    ),
                    &t,
                ));
            }
            let value = walk.symbol(&name)?;
            out.tensors.insert(name, value);
        }
        out.messages
            .push("faer: decompositions with faer, the rest of the DAG with the reference executor".into());
        out.messages.extend(view.draws_note());
        out.messages.extend(view.conditions_note());
        Ok(out)
    }
}

impl FaerPlan {
    /// The decomposition that produces array `record`, as (transformation, type).
    fn decomposition_of(&self, view: &crate::model::ModelView<'_>, record: &str) -> Option<(String, String)> {
        let factor_of = |entity: &str, fields: &[&str]| -> Option<String> {
            view.ir.entities.get(entity)?.iter().find_map(|(_, a)| {
                fields
                    .iter()
                    .any(|f| a.get(*f).map(String::as_str) == Some(record))
                    .then(|| a.get("transformationId").cloned())?
            })
        };
        let t = factor_of("moqui.math.TensorDecomposition", &["coreTensorId"])
            .or_else(|| factor_of("moqui.math.TensorDecompositionFactor", &["factorMatrixId"]))
            .or_else(|| {
                factor_of(
                    "moqui.math.MatrixDecomposition",
                    &["leftMatrixId", "diagMatrixId", "rightMatrixId"],
                )
            })?;
        let ty = view
            .transformation(&t)
            .and_then(|a| a.get("transformationTypeEnumId"))
            .cloned()
            .unwrap_or_default();
        Some((t, ty))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::matmul_2d;

    #[test]
    fn matrix_decomposition_plan_oracles() {
        let a = TensorData::new(
            vec![4, 4],
            vec![
                4.0, 1.0, 0.0, 0.0, 1.0, 4.0, 1.0, 0.0, 0.0, 1.0, 4.0, 1.0, 0.0, 0.0, 1.0, 4.0,
            ],
        )
        .unwrap();
        // Oracle: ||A||_F = sqrt(4*16 + 6*1) = sqrt(70)
        assert!((frobenius_norm(&a) - 70.0_f64.sqrt()).abs() < 1e-12);

        // SVD reconstruction ||U Sigma V^T - A||_F < 1e-12
        let svd_out = svd(&a, Some(4)).unwrap();
        let mut sigma = TensorData::zeros(vec![4, 4]);
        for i in 0..4 {
            sigma.data[i * 4 + i] = svd_out.s[i];
        }
        let us = matmul_2d(&svd_out.u, &sigma).unwrap();
        let rec = matmul_2d(&us, &svd_out.vt).unwrap();
        let diff: f64 = rec
            .data
            .iter()
            .zip(a.data.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(diff < 1e-12, "SVD reconstruction error {diff}");

        // QR orthogonality & reconstruction
        let qr_out = qr(&a).unwrap();
        let qt = TensorData::new(
            vec![4, 4],
            (0..16).map(|idx| qr_out.q.data[(idx % 4) * 4 + (idx / 4)]).collect(),
        )
        .unwrap();
        let qtq = matmul_2d(&qt, &qr_out.q).unwrap();
        for i in 0..4 {
            for j in 0..4 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((qtq.data[i * 4 + j] - target).abs() < 1e-12);
            }
        }
        let qr_rec = matmul_2d(&qr_out.q, &qr_out.r).unwrap();
        let qr_diff: f64 = qr_rec
            .data
            .iter()
            .zip(a.data.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(qr_diff < 1e-12);

        // Cholesky LL^T = A
        let l = cholesky_lower(&a).unwrap();
        let lt = TensorData::new(
            vec![4, 4],
            (0..16).map(|idx| l.data[(idx % 4) * 4 + (idx / 4)]).collect(),
        )
        .unwrap();
        let llt = matmul_2d(&l, &lt).unwrap();
        let llt_diff: f64 = llt
            .data
            .iter()
            .zip(a.data.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(llt_diff < 1e-12);

        // Explicit error for unsupported decomposition
        assert!(
            unsupported_decomposition("Jordan")
                .unwrap_err()
                .contains("not supported by faer")
        );
    }
}
