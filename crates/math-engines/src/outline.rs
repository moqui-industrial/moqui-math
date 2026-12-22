//! Meshes of triangles of a domain with a boundary of straight lines and circles, and with holes (Language.md 8.15): a
//! constrained Delaunay triangulation refined by spade. The same domain gives the same mesh, point by point.

use crate::mesh::{Mesh, Side, on_side};
use crate::{Text, text};
use spade::{AngleLimit, ConstrainedDelaunayTriangulation, Point2, RefinementParameters, Triangulation};
use std::collections::HashMap;
use std::f64::consts::PI;

/// The fewest sides of the polygon that stands for a circle.
const LEAST_SIDES: f64 = 16.0;
/// No angle of a triangle is smaller, but where the boundary itself makes one: Ruppert's refinement ends well below 30°.
const SMALLEST_ANGLE: f64 = 25.0;
/// Within this part of the size of the domain two boundaries touch.
const TOUCH: f64 = 1e-9;

/// A closed line: its corners in order, the last joined to the first.
#[derive(Debug, Clone)]
pub struct Loop {
    /// The name of the shape it bounds, for `∂D`; empty when it has none.
    pub name: String,
    pub points: Vec<[f64; 2]>,
}

impl Loop {
    pub fn polygon(name: &str, points: Vec<[f64; 2]>) -> Self {
        Self {
            name: name.to_string(),
            points,
        }
    }

    /// The polygon with its corners on the circle and sides not longer than `size`.
    pub fn disk(name: &str, centre: [f64; 2], radius: f64, size: f64) -> Self {
        let count = (2.0 * PI * radius / size).ceil().max(LEAST_SIDES) as usize;
        let at = |k: usize| {
            let (sin, cos) = (2.0 * PI * k as f64 / count as f64).sin_cos();
            [centre[0] + radius * cos, centre[1] + radius * sin]
        };
        Self {
            name: name.to_string(),
            points: (0..count).map(at).collect(),
        }
    }

    fn sides(&self) -> impl Iterator<Item = ([f64; 2], [f64; 2])> + '_ {
        let n = self.points.len();
        (0..n).map(move |i| (self.points[i], self.points[(i + 1) % n]))
    }

    pub fn area(&self) -> f64 {
        0.5 * self.sides().map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum::<f64>().abs()
    }

    pub fn length(&self) -> f64 {
        self.sides().map(|(a, b)| (b[0] - a[0]).hypot(b[1] - a[1])).sum()
    }

    /// The distance of a point from the line.
    fn distance(&self, p: [f64; 2]) -> f64 {
        let to = |(a, b): ([f64; 2], [f64; 2])| {
            let (d, r) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
            let t = ((r[0] * d[0] + r[1] * d[1]) / (d[0] * d[0] + d[1] * d[1])).clamp(0.0, 1.0);
            (r[0] - t * d[0]).hypot(r[1] - t * d[1])
        };
        self.sides().map(to).fold(f64::INFINITY, f64::min)
    }

    /// Whether a point that is not on the line is inside it.
    fn holds(&self, p: [f64; 2]) -> bool {
        let crosses = |(a, b): &([f64; 2], [f64; 2])| {
            (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        };
        self.sides().filter(crosses).count() % 2 == 1
    }

    /// How the line is called in a message.
    fn called(&self) -> Text {
        match self.name.is_empty() {
            true => text!("the boundary"),
            false => format!("∂{}", self.name).into(),
        }
    }

    fn check(&self) -> Result<(), Text> {
        if self.points.len() < 3
            || self.points.iter().flatten().any(|v| !v.is_finite())
            || !(self.area() > 1e-14 * self.length().powi(2))
        {
            return Err(
                text!("${part} does not enclose anything: a polygon has three corners or more, not on a line", part = @self.called()),
            );
        }
        Ok(())
    }
}

/// The area between the outer line and the holes.
pub fn area(outer: &Loop, holes: &[Loop]) -> f64 {
    outer.area() - holes.iter().map(Loop::area).sum::<f64>()
}

/// About how many triangles there will be, to refuse a mesh too large before making it.
pub fn estimate(outer: &Loop, holes: &[Loop], size: f64) -> f64 {
    let sides = holes
        .iter()
        .chain([outer])
        .map(|l| (l.length() / size).max(l.points.len() as f64))
        .sum::<f64>();
    2.0 * area(outer, holes) / equilateral(size) + sides
}

fn equilateral(size: f64) -> f64 {
    3f64.sqrt() / 4.0 * size * size
}

/// Triangles inside `outer` and outside each of `holes`, none larger than an equilateral one of side `size`, and at most
/// about `most` of them.
pub fn triangles(outer: &Loop, holes: &[Loop], size: f64, most: usize) -> Result<Mesh, Text> {
    outer.check()?;
    holes.iter().try_for_each(Loop::check)?;
    let reach = TOUCH * outer.length();
    for (k, hole) in holes.iter().enumerate() {
        for other in holes[..k].iter().chain([outer]) {
            let apart = |a: &Loop, b: &Loop| a.points.iter().all(|p| b.distance(*p) > reach);
            if !apart(hole, other) || !apart(other, hole) {
                return Err(
                    text!("${part} and ${other} touch or cross: a hole is inside the domain, apart from its boundary and from the other holes", part = @hole.called(), other = @other.called()),
                );
            }
        }
        if !outer.holds(hole.points[0])
            || holes[..k]
                .iter()
                .any(|h| h.holds(hole.points[0]) || hole.holds(h.points[0]))
        {
            return Err(
                text!("${part} is not a hole of the domain: a hole is inside it, and outside the other holes", part = @hole.called()),
            );
        }
    }
    // each side in equal parts not longer than the size: the refinement splits further where it has to
    let mut mesh = ConstrainedDelaunayTriangulation::<Point2<f64>>::new();
    for l in [outer].into_iter().chain(holes) {
        let mut line = Vec::new();
        for (a, b) in l.sides() {
            let parts = ((b[0] - a[0]).hypot(b[1] - a[1]) / size * (1.0 - 1e-12))
                .ceil()
                .max(1.0) as usize;
            for i in 0..parts {
                let t = i as f64 / parts as f64;
                let before = mesh.num_vertices();
                let point = Point2::new(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]));
                let vertex = mesh
                    .insert(point)
                    .map_err(|e| text!("the domain has no mesh: ${reason}", reason = e.to_string()))?;
                if mesh.num_vertices() == before {
                    return Err(
                        text!("${part} goes twice through the point (${x}, ${y})", part = @l.called(), x = point.x, y = point.y),
                    );
                }
                line.push(vertex);
            }
        }
        for i in 0..line.len() {
            if mesh.try_add_constraint(line[i], line[(i + 1) % line.len()]).is_empty() {
                return Err(text!("${part} crosses itself or another boundary", part = @l.called()));
            }
        }
    }
    let parameters = RefinementParameters::<f64>::new()
        .exclude_outer_faces(true)
        .with_angle_limit(AngleLimit::from_deg(SMALLEST_ANGLE))
        .with_max_allowed_area(equilateral(size))
        // a triangulation has about two triangles for each point
        .with_max_additional_vertices(most / 2);
    let refined = mesh.refine(parameters);
    if !refined.refinement_complete {
        return Err(text!(
            "the mesh takes more than ${count} triangles: give it a larger size, or a domain without corners that are so narrow",
            count = most
        ));
    }
    let outside: std::collections::HashSet<_> = refined.excluded_faces.into_iter().collect();
    let faces: Vec<[usize; 3]> = mesh
        .inner_faces()
        .filter(|f| !outside.contains(&f.fix()))
        .map(|f| f.vertices().map(|v| v.fix().index()))
        .collect();
    // the points of the triangles that are left, in the order in which they were made
    let mut used = vec![false; mesh.num_vertices()];
    faces.iter().flatten().for_each(|v| used[*v] = true);
    let mut number = HashMap::new();
    let mut points = Vec::new();
    for v in mesh.vertices().filter(|v| used[v.fix().index()]) {
        number.insert(v.fix().index(), number.len());
        points.extend([v.position().x, v.position().y]);
    }
    let made = Mesh::of_data(2, points, faces.iter().flatten().map(|v| number[v]).collect())?;
    let mut covered = 0.0;
    for c in 0..made.count() {
        covered += made.geometry(c)?.measure;
    }
    // what a line that overlaps itself would leave out or cover twice
    let wanted = area(outer, holes);
    if (covered - wanted).abs() > 1e-9 * outer.area() {
        return Err(text!(
            "the triangles cover ${covered} and the domain is ${wanted}: its boundary goes over itself",
            covered,
            wanted
        ));
    }
    Ok(made)
}

/// The sides of the mesh that are on the line `name` and not on another.
pub fn on_loop(mesh: &Mesh, loops: &[Loop], name: &str, sides: &[Side]) -> Vec<Side> {
    let d = mesh.dimension;
    // of a solid along a height, the sides along it: not the bottom or the top, whose vertices are at one height
    let upright = |s: &Side| {
        let heights = (0..=d)
            .filter(|i| *i != s.opposite)
            .map(|i| mesh.point(mesh.cell(s.cell)[i])[d - 1]);
        let (low, high) = heights.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), z| (a.min(z), b.max(z)));
        d == 2 || high > low
    };
    let nearest = |s: &Side| {
        let centre = mesh.at(s.cell, &on_side(d, s.opposite, &[1.0 / d as f64; 4]));
        let apart = loops.iter().map(|l| l.distance([centre[0], centre[1]]));
        let least = apart.enumerate().min_by(|a, b| a.1.total_cmp(&b.1));
        least.is_some_and(|(k, _)| loops[k].name == name)
    };
    sides.iter().filter(|s| upright(s) && nearest(s)).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(name: &str, low: f64, high: f64) -> Loop {
        Loop::polygon(name, vec![[low, low], [high, low], [high, high], [low, high]])
    }

    fn measure(mesh: &Mesh) -> f64 {
        (0..mesh.count()).map(|c| mesh.geometry(c).unwrap().measure).sum()
    }

    /// The smallest angle of the mesh, in degrees.
    fn smallest(mesh: &Mesh) -> f64 {
        let mut least = 180.0f64;
        for c in 0..mesh.count() {
            let p: Vec<&[f64]> = mesh.cell(c).iter().map(|v| mesh.point(*v)).collect();
            for i in 0..3 {
                let (a, b) = (p[(i + 1) % 3], p[(i + 2) % 3]);
                let (u, v) = ([a[0] - p[i][0], a[1] - p[i][1]], [b[0] - p[i][0], b[1] - p[i][1]]);
                let cos = (u[0] * v[0] + u[1] * v[1]) / (u[0].hypot(u[1]) * v[0].hypot(v[1]));
                least = least.min(cos.acos().to_degrees());
            }
        }
        least
    }

    /// The area of a side of a cell of a solid.
    fn face(mesh: &Mesh, side: &Side) -> f64 {
        let p: Vec<&[f64]> = (0..4)
            .filter(|i| *i != side.opposite)
            .map(|i| mesh.point(mesh.cell(side.cell)[i]))
            .collect();
        let (u, v) = (
            [0, 1, 2].map(|k| p[1][k] - p[0][k]),
            [0, 1, 2].map(|k| p[2][k] - p[0][k]),
        );
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        n.iter().map(|x| x * x).sum::<f64>().sqrt() / 2.0
    }

    #[test]
    fn a_domain_of_the_plane_along_a_height_is_filled_by_tetrahedra() {
        // an L with a round hole, from 0.5 to 2: its volume, and a boundary of the two faces and the sides only; a side
        // of two prisms cut in two ways would leave the triangles of both on the boundary, inside the solid
        let outer = Loop::polygon(
            "Q",
            vec![[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [1.0, 1.0], [1.0, 3.0], [0.0, 3.0]],
        );
        let holes = [Loop::disk("D", [0.5, 0.5], 0.25, 0.2)];
        let base = triangles(&outer, &holes, 0.2, 100_000).unwrap();
        let plane = measure(&base);
        let around: f64 = base
            .boundary()
            .iter()
            .map(|s| {
                let p: Vec<&[f64]> = (0..3)
                    .filter(|i| *i != s.opposite)
                    .map(|i| base.point(base.cell(s.cell)[i]))
                    .collect();
                (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1])
            })
            .sum();
        let layers = 4;
        let solid = Mesh::extrude(&base, 0.5, 2.0, layers);
        assert_eq!(solid.count(), 3 * layers * base.count());
        assert_eq!(solid.points.len(), 3 * (layers + 1) * base.points.len() / 2);
        // no flat tetrahedron, and their volumes fill the solid
        assert!((0..solid.count()).all(|c| solid.geometry(c).is_ok()));
        assert!(
            (measure(&solid) - 1.5 * plane).abs() < 1e-12 * plane,
            "{} {}",
            measure(&solid),
            1.5 * plane
        );
        let boundary = solid.boundary();
        let total: f64 = boundary.iter().map(|s| face(&solid, s)).sum();
        assert!(
            (total - (2.0 * plane + 1.5 * around)).abs() < 1e-11 * total,
            "{total} {}",
            2.0 * plane + 1.5 * around
        );
        // two triangles for each side of the base in each layer, one for each triangle of each face
        assert_eq!(boundary.len(), 2 * base.count() + 2 * layers * base.boundary().len());
        // the ends exactly as given
        let heights: Vec<f64> = solid.points.iter().skip(2).step_by(3).copied().collect();
        assert!(heights.iter().all(|z| *z >= 0.5 && *z <= 2.0) && heights.contains(&2.0) && heights.contains(&0.5));
    }

    #[test]
    fn a_domain_with_holes_is_covered_by_good_triangles_and_nothing_else() {
        // an L, with a round hole and a square one
        let outer = Loop::polygon(
            "",
            vec![[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [1.0, 1.0], [1.0, 3.0], [0.0, 3.0]],
        );
        let holes = [
            Loop::disk("D", [2.0, 0.5], 0.25, 0.2),
            Loop::polygon("S", vec![[0.3, 1.5], [0.3, 2.0], [0.7, 2.0], [0.7, 1.5]]),
        ];
        let mesh = triangles(&outer, &holes, 0.2, 10_000).unwrap();
        // 5 − 16 · ½ r² sin(2π/16) − 0.4 · 0.5
        let expected = 5.0 - 8.0 * 0.0625 * (PI / 8.0).sin() - 0.2;
        assert!((measure(&mesh) - expected).abs() < 1e-12, "{}", measure(&mesh));
        assert!(smallest(&mesh) >= SMALLEST_ANGLE - 1e-9, "{}", smallest(&mesh));
        let largest = (0..mesh.count())
            .map(|c| mesh.geometry(c).unwrap().measure)
            .fold(0.0, f64::max);
        assert!(largest <= equilateral(0.2) * (1.0 + 1e-12));
        assert!(
            (mesh.count() as f64) < estimate(&outer, &holes, 0.2) * 1.5,
            "{}",
            mesh.count()
        );
        // Euler, with a hole more each time: V − E + F = 1 − holes; the sides of the boundary are on one line each
        let sides = mesh.boundary();
        let edges = (3 * mesh.count() + sides.len()) / 2;
        assert_eq!((mesh.points.len() / 2 + mesh.count()) as i64 - edges as i64, 1 - 2);
        let loops = [holes[0].clone(), holes[1].clone(), outer];
        let length = |sides: &[Side]| -> f64 {
            let one = |s: &Side| {
                let p: Vec<&[f64]> = mesh
                    .cell(s.cell)
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != s.opposite)
                    .map(|(_, v)| mesh.point(*v))
                    .collect();
                (p[1][0] - p[0][0]).hypot(p[1][1] - p[0][1])
            };
            sides.iter().map(one).sum()
        };
        for l in &loops {
            assert!((length(&on_loop(&mesh, &loops, &l.name, &sides)) - l.length()).abs() < 1e-12);
        }
        // the same domain, the same mesh
        let again = triangles(&loops[2], &holes, 0.2, 10_000).unwrap();
        assert_eq!((again.points, again.cells), (mesh.points, mesh.cells));
    }

    #[test]
    fn what_is_not_a_domain_is_refused() {
        let outer = square("", 0.0, 1.0);
        let said = |outer: &Loop, holes: &[Loop], size: f64, most: usize| {
            triangles(outer, holes, size, most).unwrap_err().to_string()
        };
        let polygon = |points: &[[f64; 2]]| Loop::polygon("", points.to_vec());
        assert!(said(&outer, &[square("D", 0.5, 1.5)], 0.2, 1000).contains("∂D crosses itself or another"));
        assert!(said(&outer, &[square("D", 0.0, 0.5)], 0.2, 1000).contains("touch or cross"));
        assert!(said(&outer, &[square("D", 2.0, 3.0)], 0.2, 1000).contains("∂D is not a hole"));
        assert!(said(&outer, &[square("D", -1.0, 3.0)], 0.2, 1000).contains("∂D is not a hole"));
        assert!(said(&outer, &[square("D", 0.2, 0.8), square("E", 0.4, 0.6)], 0.2, 1000).contains("∂E is not a hole"));
        assert!(said(&outer, &[square("E", 0.4, 0.6), square("D", 0.2, 0.8)], 0.2, 1000).contains("∂D is not a hole"));
        assert!(said(&polygon(&[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]), &[], 0.2, 1000).contains("does not enclose"));
        assert!(
            said(
                &polygon(&[[0.0, 0.0], [2.0, 1.0], [2.0, 0.0], [0.0, 3.0]]),
                &[],
                0.2,
                1000
            )
            .contains("crosses itself")
        );
        assert!(
            said(
                &polygon(&[[0.0, 0.0], [2.0, 0.0], [1.0, 1.0], [2.0, 2.0], [0.0, 2.0], [1.0, 1.0]]),
                &[],
                5.0,
                1000
            )
            .contains("twice through")
        );
        assert!(said(&outer, &[], 0.01, 1000).contains("more than 1000 triangles"));
    }
}
