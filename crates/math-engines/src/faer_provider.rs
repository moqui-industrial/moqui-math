//! `faer` dense linear algebra provider (`MmsmFaer`, T5.4).

use crate::tensor::TensorData;
use faer::Mat;
use faer::linalg::solvers::Solve;
use std::collections::HashMap;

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

/// `MmsmFaer`: dense linear algebra. The decompositions the model states (`TtSvdTruncated`, with its
/// `MatrixDecomposition` factors) are computed by faer; the rest of the DAG is read by [`crate::eval::Eval`] with
/// the factors in place of their matrices. A decomposition faer does not have is an error that names it.
pub struct FaerProvider;

/// Decompositions faer computes; any other `Tt…Decomp` is refused at compile time.
const DECOMPOSITIONS: &[&str] = &["TtSvdTruncated"];

impl crate::MathProvider for FaerProvider {
    fn engine(&self) -> &'static str {
        "MmsmFaer"
    }

    fn version(&self) -> &'static str {
        "faer 0.22"
    }

    fn capabilities(&self) -> &[&'static str] {
        FAER_OPERATIONS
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

/// The reference operations and faer's decompositions, in the order of docs/Providers.md.
pub const FAER_OPERATIONS: &[&str] = &[
    "TtTensorAdd",
    "TtTensorSub",
    "TtTensorMul",
    "TtTensorDiv",
    "TtTensorNeg",
    "TtTensorPow",
    "TtTensorSqrt",
    "TtTensorExp",
    "TtTensorLog",
    "TtTensorCos",
    "TtTensorSin",
    "TtTensorTanh",
    "TtTensorAbs",
    "TtMatrixProduct",
    "TtVectorDot",
    "TtTensorElement",
    "TtMatrixTranspose",
    "TtTensorSum",
    "TtTensorOuter",
    "TtAffine",
    "TtNorm",
    "TtDiagExtract",
    "TtMatrixUpperTriang",
    "TtMatrixBandExtract",
    "TtBlockMatrixExtr",
    "TtSvdTruncated",
];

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
        view.set_defaults(self.request.defaults.clone());
        view.bind_inputs(inputs)?;
        let outputs = if self.request.outputs.is_empty() {
            crate::default_outputs(&view)
        } else {
            self.request.outputs.clone()
        };
        let mut ev: Eval<'_, '_, f64> = Eval::new(&view);
        ev.stop = Some(budget.stop.clone());
        let mut factors: HashMap<String, TensorData> = HashMap::new();
        for t in view.linked_transformations() {
            let ty = view
                .transformation(&t)
                .and_then(|a| a.get("transformationTypeEnumId"))
                .cloned()
                .unwrap_or_default();
            if ty.ends_with("Decomp") && !DECOMPOSITIONS.contains(&ty.as_str()) {
                // computed only if an output needs it: checked below
                continue;
            }
            if ty != "TtSvdTruncated" {
                continue;
            }
            let d = view
                .record("moqui.math.MatrixDecomposition", &t)
                .ok_or_else(|| MathError::at("TtSvdTruncated without a MatrixDecomposition", &t))?;
            let op = view
                .operands(&t)
                .first()
                .cloned()
                .ok_or_else(|| MathError::at("TtSvdTruncated without an operand", &t))?;
            let a = ev
                .operand(&op)?
                .to_f64()
                .ok_or_else(|| MathError::at("an operand that is not numeric", &t))?;
            let rank = d.get("rankApproximation").and_then(|v| v.parse::<usize>().ok());
            let out = svd(&a, rank).map_err(|m| MathError::at(m, &t))?;
            let k = out.s.len();
            let mut sigma = vec![0.0; k * k];
            for (i, v) in out.s.iter().enumerate() {
                sigma[i * k + i] = *v;
            }
            for (field, value) in [
                ("leftMatrixId", out.u),
                (
                    "diagMatrixId",
                    TensorData {
                        shape: vec![k, k],
                        data: sigma,
                    },
                ),
                ("rightMatrixId", out.vt),
            ] {
                if let Some(m) = d.get(field) {
                    ev.overrides.insert(m.clone(), Tens::from_f64(&value));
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
            let value = crate::evaluate_symbol(&view, &mut ev, &name)?;
            out.tensors.insert(name, value);
        }
        out.messages
            .push("faer: decompositions with faer, the rest of the DAG with the reference executor".into());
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
