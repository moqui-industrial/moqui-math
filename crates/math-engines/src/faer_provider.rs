//! `faer` dense linear algebra provider (`MmsmFaer`, T5.4).

use crate::tensor::TensorData;
use faer::Mat;
use faer::linalg::solvers::Solve;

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
    let svd = m
        .thin_svd()
        .map_err(|e| format!("faer thin_svd failed: {e:?}"))?;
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
    Err(format!("decomposizione `{name}` non supportato da faer"))
}

/// `MmsmFaer`: the model's DAG evaluated with the reference operations (dense linear algebra in `f64`).
pub struct FaerProvider;

impl crate::MathProvider for FaerProvider {
    fn engine(&self) -> &'static str {
        "MmsmFaer"
    }

    fn version(&self) -> &'static str {
        "faer 0.22"
    }

    fn capabilities(&self) -> &[&'static str] {
        crate::eval::REFERENCE_OPERATIONS
    }

    fn compile(
        &self,
        ir: &math_ir::MathIr,
        plan: &crate::PlanRequest,
    ) -> Result<Box<dyn crate::Plan>, crate::MathError> {
        crate::model::ModelView::new(ir, plan.model_id.as_deref())?;
        Ok(Box::new(crate::EvalPlan { ir: ir.clone(), request: plan.clone() }))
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
                4.0, 1.0, 0.0, 0.0,
                1.0, 4.0, 1.0, 0.0,
                0.0, 1.0, 4.0, 1.0,
                0.0, 0.0, 1.0, 4.0,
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
            (0..16)
                .map(|idx| qr_out.q.data[(idx % 4) * 4 + (idx / 4)])
                .collect(),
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
                .contains("non supportato da faer")
        );
    }
}
