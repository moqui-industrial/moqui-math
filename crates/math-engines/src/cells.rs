//! The oriented incidence of the cells of a mesh (Language.md 8.16): the boundary matrix ∂_k from the k-cells to the
//! (k−1)-cells and its transpose, the coboundary. Each `MeshKCellIncidence` gives one element, +1 when the lower cell
//! agrees with the orientation the higher cell induces on it (`orientation` Y) and −1 when it disagrees (N). The
//! matrix is kept as its elements: a mesh of a million cells has a few million of them, never rows × columns.

use crate::tensor::TensorData;
use crate::{Text, text};
use std::collections::HashMap;

/// A cell of the mesh: its id and its dimension.
#[derive(Debug, Clone)]
pub struct Cell {
    pub id: String,
    pub dimension: i64,
}

/// One `MeshKCellIncidence`: the higher cell, the lower one, and the orientation as written (`Y`, `N`, or none).
#[derive(Debug, Clone)]
pub struct Incidence {
    pub higher: String,
    pub lower: String,
    pub orientation: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Operator {
    /// ∂_k: rows the (k−1)-cells, columns the k-cells.
    Boundary,
    /// δ = ∂_kᵀ: rows the k-cells, columns the (k−1)-cells.
    Coboundary,
}

/// A matrix of the mesh: the id of the cell of each row and of each column, in the order of the ids, and its elements
/// (row, column, ±1) in the order of the rows, then of the columns.
#[derive(Debug, Clone, PartialEq)]
pub struct CellMatrix {
    pub rows: Vec<String>,
    pub columns: Vec<String>,
    pub elements: Vec<(usize, usize, f64)>,
}

impl CellMatrix {
    /// The bytes of the dense matrix, rows × columns numbers of 8 bytes: what a caller checks before `dense`.
    pub fn dense_bytes(&self) -> usize {
        self.rows.len().saturating_mul(self.columns.len()).saturating_mul(8)
    }

    /// The dense matrix, row-major.
    pub fn dense(&self) -> TensorData {
        let (m, n) = (self.rows.len(), self.columns.len());
        let mut data = vec![0.0; m * n];
        for &(i, j, v) in &self.elements {
            data[i * n + j] = v;
        }
        TensorData {
            shape: vec![m, n],
            data,
            imaginary: None,
        }
    }
}

/// The boundary or coboundary matrix between the k-cells and the (k−1)-cells of `cells`, from the incidences whose
/// higher cell is a k-cell. Refused: k below 1; an incidence whose lower cell is not among `cells` (another mesh, or no
/// cell), whose dimension is not k − 1, or whose orientation is not Y or N.
pub fn incidence_matrix(
    cells: &[Cell],
    incidences: &[Incidence],
    k: i64,
    operator: Operator,
) -> Result<CellMatrix, Text> {
    if k < 1 {
        return Err(text!(
            "the higher dimension is ${k}: a k-cell has a boundary from k = 1",
            k
        ));
    }
    let dimension: HashMap<&str, i64> = cells.iter().map(|c| (c.id.as_str(), c.dimension)).collect();
    let of = |d: i64| {
        let mut ids: Vec<String> = cells
            .iter()
            .filter(|c| c.dimension == d)
            .map(|c| c.id.clone())
            .collect();
        ids.sort();
        ids
    };
    let (higher, lower) = (of(k), of(k - 1));
    let place =
        |ids: &[String]| -> HashMap<String, usize> { ids.iter().enumerate().map(|(i, id)| (id.clone(), i)).collect() };
    let (at_higher, at_lower) = (place(&higher), place(&lower));
    let mut elements = Vec::new();
    for inc in incidences {
        let Some(&j) = at_higher.get(&inc.higher) else { continue };
        let Some(&d) = dimension.get(inc.lower.as_str()) else {
            return Err(text!(
                "the incidence ${higher} → ${lower} names a lower cell that is not a cell of this mesh",
                higher = inc.higher.as_str(),
                lower = inc.lower.as_str()
            ));
        };
        if d != k - 1 {
            return Err(text!(
                "the incidence ${higher} → ${lower} joins a cell of dimension ${k} to one of dimension ${d}: the lower cell has dimension ${expected}",
                higher = inc.higher.as_str(),
                lower = inc.lower.as_str(),
                k,
                d,
                expected = k - 1
            ));
        }
        let sign = match inc.orientation.as_deref() {
            Some("Y") => 1.0,
            Some("N") => -1.0,
            other => {
                return Err(text!(
                    "the incidence ${higher} → ${lower} has the orientation ${orientation}: an oriented matrix needs Y (agrees with the orientation the higher cell induces) or N (disagrees)",
                    higher = inc.higher.as_str(),
                    lower = inc.lower.as_str(),
                    orientation = other.unwrap_or("(none)")
                ));
            }
        };
        let i = at_lower[&inc.lower];
        elements.push(match operator {
            Operator::Boundary => (i, j, sign),
            Operator::Coboundary => (j, i, sign),
        });
    }
    elements.sort_by_key(|&(i, j, _)| (i, j));
    let (rows, columns) = match operator {
        Operator::Boundary => (lower, higher),
        Operator::Coboundary => (higher, lower),
    };
    Ok(CellMatrix {
        rows,
        columns,
        elements,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(id: &str, dimension: i64) -> Cell {
        Cell {
            id: id.into(),
            dimension,
        }
    }

    fn inc(higher: &str, lower: &str, orientation: &str) -> Incidence {
        Incidence {
            higher: higher.into(),
            lower: lower.into(),
            orientation: (!orientation.is_empty()).then(|| orientation.into()),
        }
    }

    /// A · B of two dense matrices.
    fn product(a: &TensorData, b: &TensorData) -> Vec<f64> {
        let (m, n, p) = (a.shape[0], a.shape[1], b.shape[1]);
        assert_eq!(n, b.shape[0], "inner sizes");
        let mut out = vec![0.0; m * p];
        for i in 0..m {
            for k in 0..n {
                for j in 0..p {
                    out[i * p + j] += a.data[i * n + k] * b.data[k * p + j];
                }
            }
        }
        out
    }

    fn zero(v: &[f64]) -> bool {
        v.iter().all(|x| *x == 0.0)
    }

    /// The tetrahedron [0123] with vertices named by `name`: edges i → j for i < j, faces [ijk] for i < j < k, each
    /// boundary the alternating sum, ∂[v₀…v_k] = Σ (−1)^i [… v̂_i …], written as Y and N.
    fn tetrahedron(name: &dyn Fn(usize) -> String) -> (Vec<Cell>, Vec<Incidence>) {
        let mut cells: Vec<Cell> = (0..4).map(|i| cell(&format!("v{}", name(i)), 0)).collect();
        let mut incs = Vec::new();
        let simplex = |vs: &[usize]| vs.iter().map(|v| name(*v)).collect::<Vec<_>>().join("");
        let mut add = |vs: &[usize], prefix: &str, lower: &str| {
            let id = format!("{prefix}{}", simplex(vs));
            cells.push(cell(&id, vs.len() as i64 - 1));
            for (i, _) in vs.iter().enumerate() {
                let face: Vec<usize> = vs
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, v)| *v)
                    .collect();
                let sign = if i % 2 == 0 { "Y" } else { "N" };
                incs.push(inc(&id, &format!("{lower}{}", simplex(&face)), sign));
            }
        };
        for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            add(&[i, j], "e", "v");
        }
        for (i, j, k) in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)] {
            add(&[i, j, k], "f", "e");
        }
        add(&[0, 1, 2, 3], "t", "f");
        (cells, incs)
    }

    #[test]
    fn the_boundary_of_a_boundary_is_zero_for_a_triangle() {
        // ∂[a,b] = b − a; ∂[abc] = [ab] + [bc] + [ca], with [ca] the edge c → a
        let cells = ["a", "b", "c"]
            .map(|v| cell(v, 0))
            .into_iter()
            .chain(["ab", "bc", "ca"].map(|e| cell(e, 1)))
            .chain([cell("abc", 2)])
            .collect::<Vec<_>>();
        let incs = vec![
            inc("ab", "a", "N"),
            inc("ab", "b", "Y"),
            inc("bc", "b", "N"),
            inc("bc", "c", "Y"),
            inc("ca", "c", "N"),
            inc("ca", "a", "Y"),
            inc("abc", "ab", "Y"),
            inc("abc", "bc", "Y"),
            inc("abc", "ca", "Y"),
        ];
        let d1 = incidence_matrix(&cells, &incs, 1, Operator::Boundary).unwrap();
        let d2 = incidence_matrix(&cells, &incs, 2, Operator::Boundary).unwrap();
        assert_eq!(d1.rows, ["a", "b", "c"]);
        assert_eq!(d1.columns, ["ab", "bc", "ca"]);
        // by hand: columns ab, bc, ca; rows a, b, c
        assert_eq!(d1.dense().data, vec![-1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0]);
        assert_eq!(d2.dense().data, vec![1.0, 1.0, 1.0]);
        assert!(zero(&product(&d1.dense(), &d2.dense())), "∂₁∂₂ = 0");
        // the coboundaries: δ₁ δ₀ = 0, the discrete rot grad = 0
        let c0 = incidence_matrix(&cells, &incs, 1, Operator::Coboundary).unwrap();
        let c1 = incidence_matrix(&cells, &incs, 2, Operator::Coboundary).unwrap();
        assert_eq!(c0.rows, d1.columns);
        assert!(zero(&product(&c1.dense(), &c0.dense())), "δ₁δ₀ = 0");
        // one incidence reversed alone breaks it
        let mut broken = incs.clone();
        broken[6].orientation = Some("N".into());
        let d2 = incidence_matrix(&cells, &broken, 2, Operator::Boundary).unwrap();
        assert!(!zero(&product(&d1.dense(), &d2.dense())), "a lone reversal is seen");
    }

    #[test]
    fn the_boundary_of_a_boundary_is_zero_for_a_tetrahedron_whatever_the_ids() {
        for name in [&(|i: usize| i.to_string()) as &dyn Fn(usize) -> String, &|i: usize| {
            ["q", "c", "z", "a"][i].to_string()
        }] {
            let (cells, incs) = tetrahedron(name);
            let d = |k| incidence_matrix(&cells, &incs, k, Operator::Boundary).unwrap().dense();
            let (d1, d2, d3) = (d(1), d(2), d(3));
            assert_eq!(
                (d1.shape.clone(), d2.shape.clone(), d3.shape.clone()),
                (vec![4, 6], vec![6, 4], vec![4, 1])
            );
            assert!(zero(&product(&d1, &d2)), "∂₁∂₂ = 0");
            assert!(zero(&product(&d2, &d3)), "∂₂∂₃ = 0");
            let c = |k| {
                incidence_matrix(&cells, &incs, k, Operator::Coboundary)
                    .unwrap()
                    .dense()
            };
            assert!(zero(&product(&c(2), &c(1))), "δ₁δ₀ = 0");
            assert!(zero(&product(&c(3), &c(2))), "δ₂δ₁ = 0, the discrete div rot = 0");
            // every column of ∂_k has k + 1 elements, each ±1
            assert!(d3.data.iter().all(|x| x.abs() == 1.0));
        }
        // the element of one pair by its ids, whatever their order: ∂[v0 v1 v2] has −[v0 v2], the middle face
        let (cells, incs) = tetrahedron(&|i| ["q", "c", "z", "a"][i].to_string());
        let d2 = incidence_matrix(&cells, &incs, 2, Operator::Boundary).unwrap();
        let (i, j) = (
            d2.rows.iter().position(|r| r == "eqz").unwrap(),
            d2.columns.iter().position(|c| c == "fqcz").unwrap(),
        );
        assert_eq!(d2.dense().data[i * d2.columns.len() + j], -1.0);
    }

    #[test]
    fn a_cell_reversed_in_all_its_incidences_keeps_the_boundary_of_a_boundary_zero() {
        let (cells, mut incs) = tetrahedron(&|i| i.to_string());
        // the edge e01 taken the other way: −1 everywhere it appears, as a higher cell and as a lower one
        for i in &mut incs {
            if i.higher == "e01" || i.lower == "e01" {
                i.orientation = Some(
                    if i.orientation.as_deref() == Some("Y") {
                        "N"
                    } else {
                        "Y"
                    }
                    .into(),
                );
            }
        }
        let d = |k| incidence_matrix(&cells, &incs, k, Operator::Boundary).unwrap().dense();
        assert!(zero(&product(&d(1), &d(2))));
    }

    #[test]
    fn what_cannot_be_an_oriented_matrix_is_refused_with_the_pair() {
        let cells = vec![cell("c", 3), cell("f", 2), cell("e", 1)];
        let refused = |incs: Vec<Incidence>, k: i64| {
            incidence_matrix(&cells, &incs, k, Operator::Boundary)
                .unwrap_err()
                .to_string()
        };
        let none = refused(vec![inc("c", "f", "")], 3);
        assert!(none.contains("c → f") && none.contains("(none)"), "{none}");
        let other = refused(vec![inc("c", "f", "X")], 3);
        assert!(other.contains("orientation X"), "{other}");
        let skip = refused(vec![inc("c", "e", "Y")], 3);
        assert!(skip.contains("c → e") && skip.contains("dimension 1"), "{skip}");
        let foreign = refused(vec![inc("c", "elsewhere", "Y")], 3);
        assert!(foreign.contains("not a cell of this mesh"), "{foreign}");
        assert!(refused(vec![], 0).contains("k = 1"));
        // an incidence of another dimension is not read for this one
        assert!(incidence_matrix(&cells, &[inc("f", "e", "")], 3, Operator::Boundary).is_ok());
    }

    #[test]
    fn two_cells_and_three_faces_balance_by_hand() {
        // NotationPlan 6.1: faces left boundary, internal, right boundary; rows L and R of δ: (−1, 1, 0), (0, −1, 1)
        let cells = vec![cell("L", 3), cell("R", 3), cell("f0", 2), cell("f1", 2), cell("f2", 2)];
        let incs = vec![
            inc("R", "f2", "Y"),
            inc("L", "f1", "Y"),
            inc("R", "f1", "N"),
            inc("L", "f0", "N"),
        ];
        let b = incidence_matrix(&cells, &incs, 3, Operator::Coboundary).unwrap();
        assert_eq!(b.rows, ["L", "R"]);
        assert_eq!(b.columns, ["f0", "f1", "f2"]);
        assert_eq!(b.dense().data, vec![-1.0, 1.0, 0.0, 0.0, -1.0, 1.0]);
        assert_eq!(b.elements.len(), 4);
        let flux = |f: [f64; 3]| {
            product(
                &b.dense(),
                &TensorData {
                    shape: vec![3, 1],
                    data: f.to_vec(),
                    imaginary: None,
                },
            )
        };
        assert_eq!(flux([2.0, 2.0, 2.0]), vec![0.0, 0.0]);
        assert_eq!(flux([2.0, 2.25, 2.0]), vec![0.25, -0.25]);
    }
}
