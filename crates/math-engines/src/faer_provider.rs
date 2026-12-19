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

pub fn frobenius_norm(t: &TensorData) -> f64 {
    t.data.iter().map(|x| x * x).sum::<f64>().sqrt()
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

/// The eigenvalues of `a`, by their real part and then by the imaginary one, and the eigenvectors in the columns, of
/// norm 2 equal to 1 and with the element of largest modulus above 0.
fn eigen(a: &Mat<f64>) -> Result<(TensorData, TensorData), NotDecomposable> {
    let n = a.nrows();
    let e = faer::linalg::solvers::Eigen::new_from_real(a.as_ref()).map_err(|_| NotDecomposable::NotFinite)?;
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

/// `A \ B`, `A⁻¹`, `A†` for the walk of the DAG ([`crate::eval::LinAlg`], Language.md 8.4): LU for a square A, QR
/// least squares for a tall one, the thin SVD for the pseudoinverse.
pub fn linear_algebra(ty: &str, args: &[TensorData], parameter: Option<f64>) -> Result<Solved, Refusal> {
    let e023 = |why: NotDecomposable| (Some("E023"), why.text());
    if args.iter().any(|t| t.data.iter().any(|x| !x.is_finite())) {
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
    let ma = to_faer_mat(a).map_err(|_| e023(NotDecomposable::NotFinite))?;
    let square = || match m == n {
        true => Ok(()),
        false => Err((None, crate::text!("A must be square: it is ${rows} × ${cols}", rows = m, cols = n))),
    };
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
    if a.data.iter().any(|x| !x.is_finite()) {
        return Some(Err(NotDecomposable::NotFinite));
    }
    let needs_symmetry = matches!(ty, "TtCholeskyDecomp" | "TtLDLDecomp" | "TtLDLPivotDecomp" | "TtEigh");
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
        use crate::eval::{Eval, Tens};
        use crate::model::{ModelView, SymbolKind};
        let mut view = ModelView::new(&self.ir, self.request.model_id.as_deref())?;
        view.set_request(&self.request);
        view.bind_inputs(inputs)?;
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
            let a = ev
                .operand(&op)?
                .to_f64()
                .ok_or_else(|| MathError::at("an operand that is not numeric", &t))?;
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
                    ev.overrides.insert(m.clone(), Tens::from_f64(&value));
                    factors.insert(m.clone(), value);
                }
            }
        }
        let types = crate::complex::Types::of(&view)?;
        let mut walk = crate::complex::Walk::new(&mut ev, types);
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
