//! Meshes of segments, triangles and tetrahedra (Language.md 8.15): their points and cells, the sides on the boundary, the
//! nodes of Lagrange elements of degree 1 and 2, and the rules of Gauss–Jacobi on a cell and on a side.
//!
//! Everything on a cell is a function of the barycentric coordinates λ₀ … λ_d of a point: the functions of a space
//! are polynomials of them, and their gradients are constant on the cell.

use crate::{Text, text};
use std::collections::HashMap;

/// A point in barycentric coordinates; those after λ_d are 0.
pub type Bary = [f64; 4];

#[derive(Debug, Clone)]
pub struct Mesh {
    pub dimension: usize,
    /// The coordinates of each point, one after another.
    pub points: Vec<f64>,
    /// The points of each cell, `dimension + 1` each, from 0.
    pub cells: Vec<usize>,
}

/// A side of one cell only: the cell and which of its vertices is opposite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Side {
    pub cell: usize,
    pub opposite: usize,
}

/// The measure of a cell and the gradient of each λ on it.
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    pub measure: f64,
    pub gradient: [[f64; 3]; 4],
}

impl Mesh {
    /// Equal cells of the box between `low` and `high`: each part of the grid is cut along the diagonal from its lowest
    /// corner to its highest, one simplex for each order in which the axes are gone through.
    pub fn of_box(low: &[f64], high: &[f64], counts: &[usize]) -> Self {
        let dimension = counts.len();
        let sizes: Vec<usize> = counts.iter().map(|n| n + 1).collect();
        let stride: Vec<usize> = (0..dimension).map(|k| sizes[..k].iter().product()).collect();
        let total: usize = sizes.iter().product();
        let mut points = Vec::with_capacity(total * dimension);
        for p in 0..total {
            for k in 0..dimension {
                let i = p / stride[k] % sizes[k];
                // both ends exactly as given
                points.push(if i == counts[k] {
                    high[k]
                } else {
                    low[k] + (high[k] - low[k]) * i as f64 / counts[k] as f64
                });
            }
        }
        let orders: &[&[usize]] = match dimension {
            1 => &[&[0]],
            2 => &[&[0, 1], &[1, 0]],
            _ => &[&[0, 1, 2], &[0, 2, 1], &[1, 0, 2], &[1, 2, 0], &[2, 0, 1], &[2, 1, 0]],
        };
        let mut cells = Vec::new();
        for p in 0..total {
            if (0..dimension).any(|k| p / stride[k] % sizes[k] == counts[k]) {
                continue;
            }
            for order in orders {
                let mut at = p;
                cells.push(at);
                for k in *order {
                    at += stride[*k];
                    cells.push(at);
                }
            }
        }
        Self {
            dimension,
            points,
            cells,
        }
    }

    /// The mesh of these points and cells, checked: every index is of a point, no cell is flat.
    pub fn of_data(dimension: usize, points: Vec<f64>, cells: Vec<usize>) -> Result<Self, Text> {
        let count = points.len() / dimension;
        if let Some(k) = cells.iter().position(|c| *c >= count) {
            return Err(text!(
                "the cell ${cell} has the point ${point}, and the mesh has ${count} points",
                cell = k / (dimension + 1) + 1,
                point = cells[k] + 1,
                count
            ));
        }
        let mesh = Self {
            dimension,
            points,
            cells,
        };
        for c in 0..mesh.count() {
            mesh.geometry(c)?;
        }
        Ok(mesh)
    }

    /// The solid of the triangles of `base` from height `low` to `high`, in `layers` equal layers (Language.md 8.15): the
    /// points of the base layer after layer, and each prism cut in three tetrahedra. Each side of a prism has the diagonal
    /// from its vertex numbered first, so that two prisms cut the side they share alike.
    pub fn extrude(base: &Mesh, low: f64, high: f64, layers: usize) -> Self {
        let count = base.points.len() / 2;
        let mut points = Vec::with_capacity(count * (layers + 1) * 3);
        for k in 0..=layers {
            // both ends exactly as given
            let z = if k == layers {
                high
            } else {
                low + (high - low) * k as f64 / layers as f64
            };
            for p in base.points.chunks_exact(2) {
                points.extend([p[0], p[1], z]);
            }
        }
        let mut cells = Vec::with_capacity(base.count() * layers * 12);
        for t in 0..base.count() {
            let mut v = [base.cell(t)[0], base.cell(t)[1], base.cell(t)[2]];
            v.sort_unstable();
            let [a, b, c] = v;
            for k in 0..layers {
                let (below, above) = (k * count, (k + 1) * count);
                // the diagonals a–b′, a–c′ and b–c′: from the vertex of each side that is numbered first
                cells.extend([a + below, b + below, c + below, c + above]);
                cells.extend([a + below, b + below, c + above, b + above]);
                cells.extend([a + below, b + above, c + above, a + above]);
            }
        }
        Self {
            dimension: 3,
            points,
            cells,
        }
    }

    /// The number of cells.
    pub fn count(&self) -> usize {
        self.cells.len() / (self.dimension + 1)
    }

    pub fn cell(&self, c: usize) -> &[usize] {
        &self.cells[c * (self.dimension + 1)..(c + 1) * (self.dimension + 1)]
    }

    pub fn point(&self, p: usize) -> &[f64] {
        &self.points[p * self.dimension..(p + 1) * self.dimension]
    }

    /// The point of the cell with these barycentric coordinates.
    pub fn at(&self, cell: usize, bary: &Bary) -> Vec<f64> {
        let vertices = self.cell(cell);
        (0..self.dimension)
            .map(|k| vertices.iter().zip(bary).map(|(v, l)| self.point(*v)[k] * l).sum())
            .collect()
    }

    /// The largest side of the box around the mesh.
    pub fn size(&self) -> f64 {
        (0..self.dimension)
            .map(|k| {
                let along = self.points.iter().skip(k).step_by(self.dimension);
                let (low, high) = along.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| (l.min(*x), h.max(*x)));
                high - low
            })
            .fold(0.0, f64::max)
    }

    pub fn geometry(&self, c: usize) -> Result<Geometry, Text> {
        let d = self.dimension;
        let cell = self.cell(c);
        // the edges from the first vertex, a row each
        let mut e = [[0.0f64; 3]; 3];
        let mut longest = 0.0f64;
        for i in 0..d {
            for k in 0..d {
                e[i][k] = self.point(cell[i + 1])[k] - self.point(cell[0])[k];
            }
            longest = longest.max(e[i].iter().map(|x| x * x).sum::<f64>().sqrt());
        }
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        // the columns of the inverse, times the determinant
        let (columns, factorial) = match d {
            1 => ([[1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]], 1.0),
            2 => ([[e[1][1], -e[1][0], 0.0], [-e[0][1], e[0][0], 0.0], [0.0; 3]], 2.0),
            _ => ([cross(e[1], e[2]), cross(e[2], e[0]), cross(e[0], e[1])], 6.0),
        };
        let determinant: f64 = (0..d).map(|k| e[0][k] * columns[0][k]).sum();
        // `!(… > …)`: a point that is not a number makes no cell
        if !(determinant.abs() > 1e-14 * longest.powi(d as i32)) {
            return Err(text!(
                "the cell ${cell} is flat: its vertices do not enclose anything",
                cell = c + 1
            ));
        }
        let mut gradient = [[0.0; 3]; 4];
        for i in 0..d {
            for k in 0..d {
                gradient[i + 1][k] = columns[i][k] / determinant;
                gradient[0][k] -= gradient[i + 1][k];
            }
        }
        Ok(Geometry {
            measure: determinant.abs() / factorial,
            gradient,
        })
    }

    /// The sides of one cell only, in the order of the cells.
    pub fn boundary(&self) -> Vec<Side> {
        let mut seen: HashMap<Vec<usize>, usize> = HashMap::new();
        let sides = |c: usize| {
            (0..=self.dimension).map(move |opposite| {
                let mut key: Vec<usize> = self
                    .cell(c)
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != opposite)
                    .map(|(_, v)| *v)
                    .collect();
                key.sort_unstable();
                (Side { cell: c, opposite }, key)
            })
        };
        for c in 0..self.count() {
            sides(c).for_each(|(_, key)| *seen.entry(key).or_default() += 1);
        }
        (0..self.count())
            .flat_map(|c| {
                sides(c)
                    .filter(|(_, key)| seen[key] == 1)
                    .map(|(s, _)| s)
                    .collect::<Vec<_>>()
            })
            .collect()
    }
}

/// The two vertices of each edge of a cell.
fn edges(dimension: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..=dimension).flat_map(move |i| (i + 1..=dimension).map(move |j| (i, j)))
}

/// The nodes of the continuous functions of degree 1 or 2 on a mesh.
#[derive(Debug, Clone)]
pub struct Nodes {
    pub degree: usize,
    /// How many each cell has.
    pub local: usize,
    /// The nodes of each cell: its vertices, then the midpoints of its edges.
    pub of_cell: Vec<usize>,
    /// The coordinates: the points of the mesh, then the midpoints.
    pub points: Vec<f64>,
}

impl Nodes {
    pub fn new(mesh: &Mesh, degree: usize) -> Self {
        let d = mesh.dimension;
        let mut points = mesh.points.clone();
        let local = if degree == 1 { d + 1 } else { (d + 1) * (d + 2) / 2 };
        let mut of_cell = Vec::with_capacity(mesh.count() * local);
        let mut middle: HashMap<(usize, usize), usize> = HashMap::new();
        for c in 0..mesh.count() {
            let cell = mesh.cell(c);
            of_cell.extend_from_slice(cell);
            if degree == 1 {
                continue;
            }
            for (i, j) in edges(d) {
                let (a, b) = (cell[i].min(cell[j]), cell[i].max(cell[j]));
                let next = points.len() / d;
                let node = *middle.entry((a, b)).or_insert(next);
                if node == next {
                    points.extend((0..d).map(|k| 0.5 * (mesh.point(a)[k] + mesh.point(b)[k])));
                }
                of_cell.push(node);
            }
        }
        Self {
            degree,
            local,
            of_cell,
            points,
        }
    }

    pub fn cell(&self, c: usize) -> &[usize] {
        &self.of_cell[c * self.local..(c + 1) * self.local]
    }

    /// The nodes on a side.
    pub fn on(&self, dimension: usize, side: Side) -> Vec<usize> {
        let cell = self.cell(side.cell);
        let mut out: Vec<usize> = (0..=dimension)
            .filter(|i| *i != side.opposite)
            .map(|i| cell[i])
            .collect();
        if self.degree == 2 {
            let at = edges(dimension)
                .enumerate()
                .filter(|(_, (i, j))| *i != side.opposite && *j != side.opposite);
            out.extend(at.map(|(k, _)| cell[dimension + 1 + k]));
        }
        out
    }

    /// The value of each function of a cell at a point.
    pub fn values(&self, dimension: usize, l: &Bary) -> Vec<f64> {
        if self.degree == 1 {
            return l[..=dimension].to_vec();
        }
        let vertices = (0..=dimension).map(|i| l[i] * (2.0 * l[i] - 1.0));
        vertices
            .chain(edges(dimension).map(|(i, j)| 4.0 * l[i] * l[j]))
            .collect()
    }

    /// The derivative of each function of a cell with respect to each λ, at a point: the same on every cell.
    pub fn slopes(&self, dimension: usize, l: &Bary) -> Vec<[f64; 4]> {
        let unit = |i: usize, v: f64| -> [f64; 4] { std::array::from_fn(|k| if k == i { v } else { 0.0 }) };
        if self.degree == 1 {
            return (0..=dimension).map(|i| unit(i, 1.0)).collect();
        }
        let vertices = (0..=dimension).map(|i| unit(i, 4.0 * l[i] - 1.0));
        let middles = edges(dimension).map(|(i, j)| {
            let mut out = unit(i, 4.0 * l[j]);
            out[j] = 4.0 * l[i];
            out
        });
        vertices.chain(middles).collect()
    }
}

impl Geometry {
    /// The gradient of a function on the cell, from its derivatives with respect to the λ.
    pub fn slope(&self, by: &[f64; 4]) -> [f64; 3] {
        std::array::from_fn(|k| (0..4).map(|i| by[i] * self.gradient[i][k]).sum())
    }
}

/// The roots of the Jacobi polynomial P_n^(α, 0) and the weights of ∫₀¹ (1 − t)^α f(t) dt, on [0, 1].
fn gauss_jacobi(n: usize, alpha: f64) -> Vec<(f64, f64)> {
    // P_n and its derivative at z by the recurrence of three terms, with β = 0
    let polynomial = |z: f64| {
        let (mut p0, mut d0) = (1.0, 0.0);
        let (mut p1, mut d1) = (0.5 * (alpha + (alpha + 2.0) * z), 0.5 * (alpha + 2.0));
        for k in 2..=n {
            let k = k as f64;
            let s = 2.0 * k + alpha;
            let a = 2.0 * k * (k + alpha) * (s - 2.0);
            let (b, c) = ((s - 1.0) * s * (s - 2.0), (s - 1.0) * alpha * alpha);
            let e = 2.0 * (k + alpha - 1.0) * (k - 1.0) * s;
            let p2 = ((b * z + c) * p1 - e * p0) / a;
            let d2 = (b * p1 + (b * z + c) * d1 - e * d0) / a;
            (p0, d0, p1, d1) = (p1, d1, p2, d2);
        }
        (p1, d1)
    };
    let mut roots: Vec<f64> = Vec::new();
    for i in 0..n {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        // Newton with the roots found divided out, which finds a new one each time
        for _ in 0..100 {
            let (p, d) = polynomial(z);
            let known: f64 = roots.iter().map(|r| 1.0 / (z - r)).sum();
            let step = p / (d - p * known);
            z -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        roots.push(z);
    }
    let raw: Vec<f64> = roots
        .iter()
        .map(|z| 1.0 / ((1.0 - z * z) * polynomial(*z).1.powi(2)))
        .collect();
    let total: f64 = raw.iter().sum::<f64>() * (alpha + 1.0);
    let mut out: Vec<(f64, f64)> = roots
        .iter()
        .zip(raw)
        .map(|(z, w)| (0.5 * (1.0 + z), w / total))
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// Points and weights exact for polynomials of `degree` on a cell of `dimension`; the weights add up to 1.
pub fn rule(dimension: usize, degree: usize) -> Vec<(Bary, f64)> {
    if dimension == 0 {
        return vec![([1.0, 0.0, 0.0, 0.0], 1.0)];
    }
    let n = degree / 2 + 1;
    // the cell as a cube folded onto it: λ₁ = t₁, λ₂ = t₂ (1 − t₁), …, whose measure is (1 − t₁)^(d−1) (1 − t₂)^(d−2) …
    let mut out = vec![([1.0, 0.0, 0.0, 0.0], 1.0)];
    for k in 1..=dimension {
        let alpha = (dimension - k) as f64;
        let line = gauss_jacobi(n, alpha);
        out = out
            .iter()
            .flat_map(|(l, w)| {
                line.iter().map(move |(t, v)| {
                    let mut l = *l;
                    l[k] = t * l[0];
                    l[0] *= 1.0 - t;
                    (l, w * v * (alpha + 1.0))
                })
            })
            .collect();
    }
    out
}

/// A point of a side, from its coordinates on it.
pub fn on_side(dimension: usize, opposite: usize, l: &Bary) -> Bary {
    let mut out = [0.0; 4];
    for (k, i) in (0..=dimension).filter(|i| *i != opposite).enumerate() {
        out[i] = l[k];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ∫ λ₀^a λ₁^b λ₂^c λ₃^e over a cell of measure 1 is a! b! c! e! d! / (a + b + c + e + d)!.
    #[test]
    fn rules_are_exact_for_their_degree() {
        let factorial = |n: usize| (1..=n).map(|k| k as f64).product::<f64>();
        for d in 1..=3 {
            for degree in 0..=12 {
                let rule = rule(d, degree);
                assert_eq!(rule.len(), (degree / 2 + 1).pow(d as u32));
                for a in 0..=degree {
                    for b in 0..=degree - a {
                        for c in 0..=if d > 1 { degree - a - b } else { 0 } {
                            let e = if d > 2 { degree - a - b - c } else { 0 };
                            let sum: f64 = rule
                                .iter()
                                .map(|(l, w)| {
                                    w * l[0].powi(a as i32)
                                        * l[1].powi(b as i32)
                                        * l[2].powi(c as i32)
                                        * l[3].powi(e as i32)
                                })
                                .sum();
                            let exact = factorial(a) * factorial(b) * factorial(c) * factorial(e) * factorial(d)
                                / factorial(a + b + c + e + d);
                            assert!(
                                (sum - exact).abs() < 1e-14,
                                "{d} {degree} {a} {b} {c} {e}: {sum} {exact}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_box_is_filled_once_and_its_boundary_is_its_sides() {
        let counts = [3, 2, 4];
        for d in 1..=3 {
            let (low, high) = ([-1.0, 0.0, 2.0], [2.0, 1.0, 2.5]);
            let mesh = Mesh::of_box(&low[..d], &high[..d], &counts[..d]);
            let volume: f64 = (0..mesh.count()).map(|c| mesh.geometry(c).unwrap().measure).sum();
            let exact: f64 = (0..d).map(|k| high[k] - low[k]).product();
            assert!((volume - exact).abs() < 1e-14);
            // the area of the sides, and the integral of the normal over a closed boundary, which is 0
            let (mut area, mut normal) = (0.0, [0.0; 3]);
            for s in mesh.boundary() {
                let g = mesh.geometry(s.cell).unwrap();
                let of = g.gradient[s.opposite];
                let length = of.iter().map(|x| x * x).sum::<f64>().sqrt();
                area += d as f64 * g.measure * length;
                (0..3).for_each(|k| normal[k] -= d as f64 * g.measure * of[k]);
            }
            let sides: f64 = (0..d).map(|k| 2.0 * exact / (high[k] - low[k])).sum();
            assert!((area - sides).abs() < 1e-13, "{d}: {area} {sides}");
            assert!(normal.iter().all(|x| x.abs() < 1e-14), "{normal:?}");
        }
    }

    #[test]
    fn functions_of_a_cell_are_one_at_their_node_and_add_up_to_one() {
        let mesh = Mesh::of_data(
            3,
            vec![0.0, 0.0, 0.0, 2.0, 0.1, 0.0, 0.3, 1.5, 0.2, 0.1, 0.4, 1.1],
            vec![0, 1, 2, 3],
        )
        .unwrap();
        let g = mesh.geometry(0).unwrap();
        for degree in [1, 2] {
            let nodes = Nodes::new(&mesh, degree);
            let corner = |i: usize| -> Bary { std::array::from_fn(|k| f64::from(u8::from(k == i))) };
            let mut at: Vec<Bary> = (0..4).map(corner).collect();
            if degree == 2 {
                at.extend(edges(3).map(|(i, j)| std::array::from_fn(|k| 0.5 * (corner(i)[k] + corner(j)[k]))));
            }
            for (i, l) in at.iter().enumerate() {
                for (j, v) in nodes.values(3, l).iter().enumerate() {
                    assert!((v - f64::from(u8::from(i == j))).abs() < 1e-15);
                }
                let place = mesh.at(0, l);
                assert!((0..3).all(|k| (place[k] - nodes.points[3 * nodes.cell(0)[i] + k]).abs() < 1e-15));
            }
            // the gradients against differences of the values
            let l = [0.1, 0.2, 0.3, 0.4];
            for k in 0..3 {
                let h = 1e-6;
                let moved = |s: f64| -> Bary { std::array::from_fn(|i| l[i] + s * h * g.gradient[i][k]) };
                let (a, b) = (nodes.values(3, &moved(1.0)), nodes.values(3, &moved(-1.0)));
                for (i, exact) in nodes.slopes(3, &l).iter().map(|s| g.slope(s)).enumerate() {
                    assert!(((a[i] - b[i]) / (2.0 * h) - exact[k]).abs() < 1e-8);
                }
            }
        }
    }
}
