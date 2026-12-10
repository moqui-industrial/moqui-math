//! Type, shape, domain, and SI unit checking for `.math`.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dim {
    Known(usize),
    Named(String),
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MathType {
    Scalar { unit: Option<String> },
    Vector { len: Dim, unit: Option<String> },
    Matrix { rows: Dim, cols: Dim, unit: Option<String> },
    Tensor { dims: Vec<Dim> },
    Set { ordered: bool, items: Vec<String> },
    Function,
    CoordSys,
    Unknown,
}

impl MathType {
    pub fn unit(&self) -> Option<&str> {
        match self {
            MathType::Scalar { unit } | MathType::Vector { unit, .. } | MathType::Matrix { unit, .. } => {
                unit.as_deref()
            }
            _ => None,
        }
    }
}

/// Checks if two optional physical units are compatible for addition/subtraction/comparison.
pub fn units_compatible(a: Option<&str>, b: Option<&str>) -> bool {
    match (a, b) {
        (Some(ua), Some(ub)) => normalize_unit(ua) == normalize_unit(ub),
        _ => true,
    }
}

fn normalize_unit(u: &str) -> &str {
    u.trim()
}

/// Checks matrix multiplication shape compatibility `(m x k) * (k' x n)`.
pub fn check_matmul(lhs: &MathType, rhs: &MathType) -> Result<MathType, String> {
    match (lhs, rhs) {
        (
            MathType::Matrix {
                rows: r1,
                cols: c1,
                unit: u1,
            },
            MathType::Matrix {
                rows: r2,
                cols: c2,
                unit: u2,
            },
        ) => {
            if let (Dim::Known(k1), Dim::Known(k2)) = (c1, r2)
                && k1 != k2
            {
                return Err(format!(
                    "incompatible shapes for matrix product: ({}x{}) * ({}x{})",
                    dim_str(r1),
                    k1,
                    k2,
                    dim_str(c2)
                ));
            }
            Ok(MathType::Matrix {
                rows: r1.clone(),
                cols: c2.clone(),
                unit: u1.clone().or_else(|| u2.clone()),
            })
        }
        (MathType::Matrix { rows, cols, unit: u1 }, MathType::Vector { len, unit: u2 }) => {
            if let (Dim::Known(c), Dim::Known(l)) = (cols, len)
                && c != l
            {
                return Err(format!(
                    "incompatible shapes for matrix-vector product: ({}x{}) * ({})",
                    dim_str(rows),
                    c,
                    l
                ));
            }
            Ok(MathType::Vector {
                len: rows.clone(),
                unit: u1.clone().or_else(|| u2.clone()),
            })
        }
        (MathType::Vector { len, unit: u1 }, MathType::Matrix { rows, cols, unit: u2 }) => {
            if let (Dim::Known(l), Dim::Known(r)) = (len, rows)
                && l != r
            {
                return Err(format!(
                    "incompatible shapes for vector-matrix product: ({}) * ({}x{})",
                    l,
                    r,
                    dim_str(cols)
                ));
            }
            Ok(MathType::Vector {
                len: cols.clone(),
                unit: u1.clone().or_else(|| u2.clone()),
            })
        }
        (MathType::Scalar { .. }, other) | (other, MathType::Scalar { .. }) => Ok(other.clone()),
        _ => Ok(MathType::Unknown),
    }
}

/// `A \ B` (Language.md 8.4): B a vector or a matrix of A's rows, A with no fewer rows than columns; the result has
/// A's columns as rows, and B's columns.
pub fn check_solve(lhs: &MathType, rhs: &MathType) -> Result<MathType, crate::diag::Text> {
    let MathType::Matrix { rows, cols, .. } = lhs else {
        return Ok(MathType::Unknown);
    };
    let (b_rows, out) = match rhs {
        MathType::Vector { len, .. } => (
            len,
            MathType::Vector {
                len: cols.clone(),
                unit: None,
            },
        ),
        MathType::Matrix { rows: r, cols: c, .. } => (
            r,
            MathType::Matrix {
                rows: cols.clone(),
                cols: c.clone(),
                unit: None,
            },
        ),
        _ => return Ok(MathType::Unknown),
    };
    if let (Dim::Known(m), Dim::Known(b)) = (rows, b_rows)
        && m != b
    {
        return Err(crate::diag::text!(
            "`\\` needs as many rows on both sides: A has ${rows}, B ${b_rows}",
            rows = *m,
            b_rows = *b
        ));
    }
    if let (Dim::Known(m), Dim::Known(n)) = (rows, cols)
        && m < n
    {
        return Err(crate::diag::text!(
            "`\\` with fewer equations than unknowns: A is ${rows} × ${cols}",
            rows = *m,
            cols = *n
        ));
    }
    Ok(out)
}

/// `A ⪰ B`, `A ⪯ B` (Language.md 8.4): square matrices of one order; a side of a type not known is let through.
pub fn check_psd(lhs: &MathType, rhs: &MathType) -> Result<(), crate::diag::Text> {
    let side = |t: &MathType| match t {
        MathType::Matrix { rows, cols, .. } => Ok(Some((rows.clone(), cols.clone()))),
        MathType::Unknown | MathType::Tensor { .. } => Ok(None),
        _ => Err(crate::diag::text!(
            "`⪰` and `⪯` take square matrices: a side is not a matrix"
        )),
    };
    let order = |rc: &(Dim, Dim)| match rc {
        (Dim::Known(r), Dim::Known(c)) if r != c => Err(crate::diag::text!(
            "`⪰` and `⪯` take square matrices: a side is ${rows} × ${cols}",
            rows = *r,
            cols = *c
        )),
        (r, _) => Ok(r.clone()),
    };
    if let (Some(l), Some(r)) = (side(lhs)?, side(rhs)?) {
        if let (Dim::Known(a), Dim::Known(b)) = (order(&l)?, order(&r)?)
            && a != b
        {
            return Err(crate::diag::text!(
                "`⪰` and `⪯` take square matrices of one order: ${left} and ${right}",
                left = a,
                right = b
            ));
        }
    } else {
        for t in [lhs, rhs] {
            if let Some(rc) = side(t)? {
                order(&rc)?;
            }
        }
    }
    Ok(())
}

fn dim_str(d: &Dim) -> String {
    match d {
        Dim::Known(n) => n.to_string(),
        Dim::Named(s) => s.clone(),
        Dim::Unknown => "?".to_string(),
    }
}
