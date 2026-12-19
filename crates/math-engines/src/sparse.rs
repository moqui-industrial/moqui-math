//! Sparse matrices (Language.md 8.10): the values of an array over a set of pairs, by columns, and the linear systems
//! they give. Nothing here is of the size rows × columns.

use crate::{Text, text};

/// A matrix by columns (CSC): the rows of column j are `index[start[j]..start[j + 1]]`, increasing, with their `value`s.
/// An element that is not there is 0; one that is there and is 0 stays.
#[derive(Debug, Clone, PartialEq)]
pub struct Sparse {
    pub rows: usize,
    pub columns: usize,
    pub start: Vec<usize>,
    pub index: Vec<usize>,
    pub value: Vec<f64>,
}

impl Sparse {
    /// The matrix with these elements, as (row, column, value) in any order, each place at most once.
    pub fn new(rows: usize, columns: usize, elements: &[(usize, usize, f64)]) -> Result<Self, Text> {
        let mut start = vec![0; columns + 1];
        for &(i, j, _) in elements {
            if i >= rows || j >= columns {
                return Err(text!(
                    "the element (${row}, ${column}) is outside a matrix of ${rows} × ${columns}",
                    row = i,
                    column = j,
                    rows,
                    columns
                ));
            }
            start[j + 1] += 1;
        }
        for j in 0..columns {
            start[j + 1] += start[j];
        }
        // in the order of the rows, then each to its column: the rows of a column come out in order
        let mut by_row: Vec<usize> = (0..elements.len()).collect();
        by_row.sort_by_key(|k| elements[*k].0);
        let mut next = start.clone();
        let (mut index, mut value) = (vec![0; elements.len()], vec![0.0; elements.len()]);
        for k in by_row {
            let (i, j, v) = elements[k];
            let at = next[j];
            if at > start[j] && index[at - 1] == i {
                return Err(text!(
                    "the element (${row}, ${column}) is given twice",
                    row = i,
                    column = j
                ));
            }
            (index[at], value[at]) = (i, v);
            next[j] += 1;
        }
        Ok(Self {
            rows,
            columns,
            start,
            index,
            value,
        })
    }

    /// The elements as (row, column, value), column by column.
    pub fn elements(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        (0..self.columns)
            .flat_map(move |j| (self.start[j]..self.start[j + 1]).map(move |k| (self.index[k], j, self.value[k])))
    }

    /// The transpose by columns, which is this matrix by rows (CSR).
    pub fn transposed(&self) -> Self {
        let mut start = vec![0; self.rows + 1];
        for i in &self.index {
            start[i + 1] += 1;
        }
        for i in 0..self.rows {
            start[i + 1] += start[i];
        }
        let mut next = start.clone();
        let (mut index, mut value) = (vec![0; self.index.len()], vec![0.0; self.index.len()]);
        for (i, j, v) in self.elements() {
            (index[next[i]], value[next[i]]) = (j, v);
            next[i] += 1;
        }
        Self {
            rows: self.columns,
            columns: self.rows,
            start,
            index,
            value,
        }
    }

    /// A x.
    pub fn times(&self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.rows];
        for (i, j, v) in self.elements() {
            out[i] += v * x[j];
        }
        out
    }

    /// The greatest sum of the moduli of a column.
    pub fn norm_one(&self) -> f64 {
        (0..self.columns)
            .map(|j| {
                self.value[self.start[j]..self.start[j + 1]]
                    .iter()
                    .map(|v| v.abs())
                    .sum()
            })
            .fold(0.0, f64::max)
    }
}

/// An estimate of ‖A⁻¹‖₁ from the solutions of a few systems of A and of Aᵀ, never above it but for rounding, and
/// seldom below a third of it (Hager 1984; Higham, Accuracy and Stability of Numerical Algorithms, 15.1). Not a number
/// when a solution is not.
pub fn inverse_norm_one(
    n: usize,
    solve: impl Fn(&[f64]) -> Vec<f64>,
    solve_transposed: impl Fn(&[f64]) -> Vec<f64>,
) -> f64 {
    let norm = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
    if n == 0 {
        return 0.0;
    }
    let mut x = vec![1.0 / n as f64; n];
    let mut best = 0.0;
    for round in 0..5 {
        let y = solve(&x);
        let size = norm(&y);
        if !size.is_finite() {
            return f64::NAN;
        }
        if round > 0 && size <= best {
            break;
        }
        best = size;
        let signs: Vec<f64> = y.iter().map(|v| 1f64.copysign(*v)).collect();
        let z = solve_transposed(&signs);
        let at = (0..n).fold(0, |m, i| if z[i].abs() > z[m].abs() { i } else { m });
        if z[at].abs() <= z.iter().zip(&x).map(|(a, b)| a * b).sum() {
            break;
        }
        x = vec![0.0; n];
        x[at] = 1.0;
    }
    // a vector on which the rounds above are known to fail does not deceive this one
    let last = (n - 1).max(1) as f64;
    let alternate: Vec<f64> = (0..n)
        .map(|i| (if i % 2 == 0 { 1.0 } else { -1.0 }) * (1.0 + i as f64 / last))
        .collect();
    let other = 2.0 * norm(&solve(&alternate)) / (3.0 * n as f64);
    if other.is_finite() { best.max(other) } else { f64::NAN }
}
