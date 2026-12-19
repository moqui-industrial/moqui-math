//! Graphs (docs/Graphs.md): the algorithms on the vertices and the edges of a `moqui.math.Graph`. petgraph holds the
//! arcs and finds shortest paths, strong components, orders and forests; what it does not say (which of two parallel
//! edges a path takes, which of two equal paths is given) is said here.

use crate::tensor::TensorData;
use math_text::{Text, text};
use petgraph::algo::{
    FloatMeasure, astar, bellman_ford, dijkstra, find_negative_cycle, kosaraju_scc, min_spanning_tree, toposort,
};
use petgraph::data::Element;
use petgraph::graph::{DiGraph, NodeIndex, UnGraph};
use petgraph::unionfind::UnionFind;
use petgraph::visit::EdgeRef;
use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};
use std::ops::Add;

/// An edge between two vertices, given by their places.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub id: String,
    pub from: usize,
    pub to: usize,
    pub directed: bool,
    pub weight: f64,
}

/// A way through an edge in one direction. An edge without a direction has two.
#[derive(Debug, Clone, Copy)]
struct Arc {
    edge: usize,
    cost: Cost,
}

/// The length of a path: its weight, then the number of its edges. Every edge makes it greater, also one of weight 0,
/// so the edges that keep the distances never close a cycle.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Cost {
    weight: f64,
    edges: usize,
}

impl PartialOrd for Cost {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        let weight = self.weight.partial_cmp(&other.weight)?;
        Some(weight.then(self.edges.cmp(&other.edges)))
    }
}

impl Add for Cost {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            weight: self.weight + other.weight,
            edges: self.edges.saturating_add(other.edges),
        }
    }
}

impl FloatMeasure for Cost {
    fn zero() -> Self {
        Self::default()
    }
    fn infinite() -> Self {
        Self {
            weight: f64::INFINITY,
            edges: usize::MAX,
        }
    }
    fn from_f32(val: f32) -> Self {
        Self::from_f64(f64::from(val))
    }
    fn from_f64(val: f64) -> Self {
        Self { weight: val, edges: 0 }
    }
}

/// How the shortest paths are found. None is replaced by another one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Search {
    Dijkstra,
    BellmanFord,
}

/// A vertex reached: the edge by which and the vertex from which, none for the start.
#[derive(Debug, Clone, PartialEq)]
pub struct Reached {
    pub vertex: usize,
    pub by: Option<(usize, usize)>,
    /// The edges from the start.
    pub depth: usize,
    /// The sum of the weights from the start; in a visit the edges from the start.
    pub distance: f64,
}

/// The matrices of a graph, whose rows are its vertices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixKind {
    Adjacency,
    Incidence,
    Degree,
    Laplacian,
}

/// The edges incident to a vertex: without a direction, entering and leaving. A loop without a direction counts two.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Degree {
    pub total: usize,
    pub entering: usize,
    pub leaving: usize,
}

pub struct Network {
    vertices: Vec<String>,
    edges: Vec<Edge>,
    arcs: DiGraph<(), Arc>,
}

fn node(i: usize) -> NodeIndex {
    NodeIndex::new(i)
}

impl Network {
    /// The graph of these vertices and edges, in their order.
    pub fn new(vertices: Vec<String>, edges: Vec<Edge>) -> Result<Self, Text> {
        let n = vertices.len();
        if n >= u32::MAX as usize || edges.len() >= (u32::MAX / 2) as usize {
            return Err(text!("too many vertices or edges"));
        }
        for e in &edges {
            if e.from >= n || e.to >= n {
                return Err(text!(
                    "the edge ${id} has an end that is not a vertex of the graph",
                    id = &e.id
                ));
            }
            if !e.weight.is_finite() {
                return Err(text!("the weight of the edge ${id} is not a finite number", id = &e.id));
            }
        }
        let mut arcs = DiGraph::with_capacity(n, edges.len());
        for _ in 0..n {
            arcs.add_node(());
        }
        // petgraph gives the arcs of a vertex from the last added: in reverse, they come in the order of the edges
        for (i, e) in edges.iter().enumerate().rev() {
            let arc = Arc {
                edge: i,
                cost: Cost {
                    weight: e.weight,
                    edges: 1,
                },
            };
            if !e.directed && e.from != e.to {
                arcs.add_edge(node(e.to), node(e.from), arc);
            }
            arcs.add_edge(node(e.from), node(e.to), arc);
        }
        Ok(Self { vertices, edges, arcs })
    }

    pub fn vertices(&self) -> &[String] {
        &self.vertices
    }

    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    /// The edges by which `v` is left, each with the vertex it leads to.
    fn leaving(&self, v: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.arcs.edges(node(v)).map(|a| (a.weight().edge, a.target().index()))
    }

    pub fn degrees(&self) -> Vec<Degree> {
        let mut out = vec![Degree::default(); self.vertices.len()];
        for e in &self.edges {
            out[e.from].total += 1;
            out[e.to].total += 1;
            if e.directed {
                out[e.from].leaving += 1;
                out[e.to].entering += 1;
            }
        }
        out
    }

    /// The component of each vertex, whatever the direction of the edges, numbered from 0 in the order of the vertices.
    pub fn components(&self) -> Vec<usize> {
        let mut sets = UnionFind::new(self.vertices.len());
        for e in &self.edges {
            sets.union(e.from, e.to);
        }
        numbered(&sets.into_labeling())
    }

    /// The strong component of each vertex: two are in one when each is reached from the other.
    pub fn strong_components(&self) -> Vec<usize> {
        let mut label = vec![0; self.vertices.len()];
        for (i, members) in kosaraju_scc(&self.arcs).into_iter().enumerate() {
            for v in members {
                label[v.index()] = i;
            }
        }
        numbered(&label)
    }

    /// An order of the vertices in which every edge goes forward or, where there is none, the edges of a cycle. The
    /// edges must all have a direction.
    pub fn order(&self) -> Result<Result<Vec<usize>, Vec<usize>>, Text> {
        if let Some(e) = self.edges.iter().find(|e| !e.directed) {
            return Err(text!(
                "the edge ${id} has no direction: only directed edges put the vertices in an order",
                id = &e.id
            ));
        }
        match toposort(&self.arcs, None) {
            Ok(order) => Ok(Ok(order.into_iter().map(NodeIndex::index).collect())),
            Err(cycle) => Ok(Err(self.cycle_through(cycle.node_id().index()))),
        }
    }

    /// The edges of a shortest cycle through `v`, which is on one.
    fn cycle_through(&self, v: usize) -> Vec<usize> {
        let reached = self.breadth_first(v);
        let at: BTreeMap<usize, &Reached> = reached.iter().map(|r| (r.vertex, r)).collect();
        for r in &reached {
            if let Some((last, _)) = self.leaving(r.vertex).find(|(_, to)| *to == v) {
                let mut edges = back(&at, r.vertex);
                edges.push(last);
                return edges;
            }
        }
        Vec::new()
    }

    /// The vertices reached from one, the nearest first.
    pub fn breadth_first(&self, from: usize) -> Vec<Reached> {
        let mut seen = vec![false; self.vertices.len()];
        seen[from] = true;
        let mut out = Vec::new();
        let mut next = VecDeque::from([Reached {
            vertex: from,
            by: None,
            depth: 0,
            distance: 0.0,
        }]);
        while let Some(at) = next.pop_front() {
            for (edge, to) in self.leaving(at.vertex) {
                if !std::mem::replace(&mut seen[to], true) {
                    next.push_back(further(&at, edge, to));
                }
            }
            out.push(at);
        }
        out
    }

    /// The vertices reached from one, each branch to its end before the next.
    pub fn depth_first(&self, from: usize) -> Vec<Reached> {
        let mut seen = vec![false; self.vertices.len()];
        seen[from] = true;
        let mut out = vec![Reached {
            vertex: from,
            by: None,
            depth: 0,
            distance: 0.0,
        }];
        let mut open = vec![(0, self.arcs.edges(node(from)))];
        while let Some((at, arcs)) = open.last_mut() {
            let at = *at;
            let Some(arc) = arcs.next() else {
                open.pop();
                continue;
            };
            let to = arc.target().index();
            if !std::mem::replace(&mut seen[to], true) {
                out.push(further(&out[at], arc.weight().edge, to));
                open.push((out.len() - 1, self.arcs.edges(node(to))));
            }
        }
        out
    }

    /// The distance of every vertex reached from one, in the order of the vertices. Of two paths of the same weight the
    /// one of fewer edges is kept, and of two of as many the one whose last edge comes first.
    pub fn distances(&self, from: usize, search: Search) -> Result<Vec<Reached>, Text> {
        let mut cost: Vec<Option<Cost>> = vec![None; self.vertices.len()];
        match search {
            Search::Dijkstra => {
                self.no_negative_weight()?;
                for (v, c) in dijkstra(&self.arcs, node(from), None, |a| a.weight().cost) {
                    cost[v.index()] = Some(c);
                }
            }
            Search::BellmanFord => {
                let costs = self.arcs.map(|_, ()| (), |_, a| a.cost);
                let Ok(paths) = bellman_ford(&costs, node(from)) else {
                    let cycle = find_negative_cycle(&costs, node(from)).unwrap_or_default();
                    let names: Vec<&str> = cycle.iter().map(|v| self.vertices[v.index()].as_str()).collect();
                    return Err(text!(
                        "a cycle of negative weight is reached, so there is no shortest path: ${vertices}",
                        vertices = names.join(", ")
                    ));
                };
                for (v, c) in paths.distances.into_iter().enumerate() {
                    cost[v] = (c.edges != usize::MAX).then_some(c);
                }
            }
        }
        // the last edge of each path: the first edge that gives the distance
        let mut by: Vec<Option<(usize, usize)>> = vec![None; self.vertices.len()];
        for (u, at) in cost.iter().enumerate() {
            let Some(at) = at else { continue };
            for arc in self.arcs.edges(node(u)) {
                let to = arc.target().index();
                let edge = arc.weight().edge;
                if to != from && cost[to] == Some(*at + arc.weight().cost) && by[to].is_none_or(|b| edge < b.0) {
                    by[to] = Some((edge, u));
                }
            }
        }
        let reached = cost.iter().enumerate().filter_map(|(vertex, c)| c.map(|c| (vertex, c)));
        reached
            .map(|(vertex, c)| match c.weight.is_finite() {
                true => Ok(Reached {
                    vertex,
                    by: by[vertex],
                    depth: c.edges,
                    distance: c.weight,
                }),
                false => Err(text!(
                    "the distance of ${id} is over the numbers of a float",
                    id = &self.vertices[vertex]
                )),
            })
            .collect()
    }

    /// The edges of the shortest path from one vertex to another; `None` when there is no path.
    pub fn path(&self, from: usize, to: usize, search: Search) -> Result<Option<Vec<usize>>, Text> {
        let reached = self.distances(from, search)?;
        let at: BTreeMap<usize, &Reached> = reached.iter().map(|r| (r.vertex, r)).collect();
        Ok(at.contains_key(&to).then(|| back(&at, to)))
    }

    /// The same by A*, which goes first towards the target: `positions` are the points of the vertices. The straight
    /// line must never be longer than an edge, or the path found could be another one.
    pub fn path_by_position(&self, from: usize, to: usize, positions: &[Vec<f64>]) -> Result<Option<Vec<usize>>, Text> {
        self.no_negative_weight()?;
        let width = positions.first().map_or(0, Vec::len);
        let fits = |p: &Vec<f64>| p.len() == width && p.iter().all(|x| x.is_finite());
        if positions.len() != self.vertices.len() || width == 0 || !positions.iter().all(fits) {
            return Err(text!("the positions of the vertices must be points of one space"));
        }
        let line = |a: usize, b: usize| {
            let squares = positions[a].iter().zip(&positions[b]).map(|(x, y)| (x - y) * (x - y));
            squares.sum::<f64>().sqrt()
        };
        for e in &self.edges {
            // the length of a line has its own rounding: an edge along the line is not shorter than it
            if e.weight < line(e.from, e.to) * (1.0 - 8.0 * f64::EPSILON) {
                return Err(text!(
                    "the weight of the edge ${id} is less than the distance of its ends, so the positions cannot lead the search",
                    id = &e.id
                ));
            }
        }
        let ahead = |v: NodeIndex| Cost {
            weight: line(v.index(), to),
            edges: 0,
        };
        let found = astar(&self.arcs, node(from), |v| v == node(to), |a| a.weight().cost, ahead);
        Ok(found.map(|(_, path)| {
            let step = |w: &[NodeIndex]| {
                let between = self.arcs.edges_connecting(w[0], w[1]).map(|a| a.weight().edge);
                between.min_by(|a, b| self.lighter(*a, *b)).unwrap_or_default()
            };
            path.windows(2).map(step).collect()
        }))
    }

    /// The sum of the weights of these edges, from the first.
    pub fn weight(&self, edges: &[usize]) -> f64 {
        edges.iter().fold(0.0, |sum, e| sum + self.edges[*e].weight)
    }

    fn lighter(&self, a: usize, b: usize) -> Ordering {
        self.edges[a].weight.total_cmp(&self.edges[b].weight).then(a.cmp(&b))
    }

    fn no_negative_weight(&self) -> Result<(), Text> {
        match self.edges.iter().find(|e| e.weight < 0.0) {
            Some(e) => Err(text!(
                "the edge ${id} has the negative weight ${weight}: only bellman_ford takes it",
                id = &e.id,
                weight = e.weight
            )),
            None => Ok(()),
        }
    }

    /// The edges that join each component with the least weight, in their order. Of two edges of the same weight the
    /// first is taken. No edge may have a direction.
    pub fn forest(&self) -> Result<Vec<usize>, Text> {
        if let Some(e) = self.edges.iter().find(|e| e.directed) {
            return Err(text!(
                "the edge ${id} has a direction: a spanning forest is of edges without one",
                id = &e.id
            ));
        }
        // + 0.0: a weight of −0 is 0
        let edges = self
            .edges
            .iter()
            .enumerate()
            .map(|(i, e)| (e.from as u32, e.to as u32, (e.weight + 0.0, i)));
        let mut all: UnGraph<(), (f64, usize)> = UnGraph::default();
        for _ in &self.vertices {
            all.add_node(());
        }
        all.extend_with_edges(edges);
        let mut out: Vec<usize> = min_spanning_tree(&all)
            .filter_map(|e| match e {
                Element::Edge { weight, .. } => Some(weight.1),
                Element::Node { .. } => None,
            })
            .collect();
        out.sort_unstable();
        Ok(out)
    }

    /// A matrix of the graph, with a row for each vertex. The sum of every row of the Laplacian is 0.
    pub fn matrix(&self, kind: MatrixKind) -> Result<TensorData, Text> {
        let n = self.vertices.len();
        let columns = if kind == MatrixKind::Incidence {
            self.edges.len()
        } else {
            n
        };
        let mut data = vec![0.0; n * columns];
        let mut add = |row: usize, column: usize, value: f64| data[row * columns + column] += value;
        for (i, e) in self.edges.iter().enumerate() {
            let (u, v, w) = (e.from, e.to, e.weight);
            match kind {
                // the ends of an edge, whatever its weight
                MatrixKind::Incidence if e.directed => {
                    add(u, i, -1.0);
                    add(v, i, 1.0);
                }
                MatrixKind::Incidence => {
                    add(u, i, 1.0);
                    add(v, i, 1.0);
                }
                MatrixKind::Adjacency => {
                    add(u, v, w);
                    if !e.directed {
                        add(v, u, w);
                    }
                }
                MatrixKind::Degree => {
                    add(u, u, w);
                    if !e.directed {
                        add(v, v, w);
                    }
                }
                // a loop is in the degree and in the adjacency, and leaves nothing here
                MatrixKind::Laplacian if u == v => {}
                MatrixKind::Laplacian => {
                    add(u, u, w);
                    add(u, v, -w);
                    if !e.directed {
                        add(v, v, w);
                        add(v, u, -w);
                    }
                }
            }
        }
        TensorData::new(vec![n, columns], data).map_err(|e| text!("${problem}", problem = e.to_string()))
    }
}

/// The labels numbered from 0 in the order in which they are met.
fn numbered(labels: &[usize]) -> Vec<usize> {
    let mut numbers = BTreeMap::new();
    labels
        .iter()
        .map(|l| {
            let next = numbers.len();
            *numbers.entry(*l).or_insert(next)
        })
        .collect()
}

fn further(at: &Reached, edge: usize, to: usize) -> Reached {
    let depth = at.depth + 1;
    Reached {
        vertex: to,
        by: Some((edge, at.vertex)),
        depth,
        distance: depth as f64,
    }
}

/// The edges from the start to `to`.
fn back(at: &BTreeMap<usize, &Reached>, to: usize) -> Vec<usize> {
    let mut edges = Vec::new();
    let mut v = to;
    while let Some((edge, before)) = at.get(&v).and_then(|r| r.by) {
        edges.push(edge);
        v = before;
    }
    edges.reverse();
    edges
}
