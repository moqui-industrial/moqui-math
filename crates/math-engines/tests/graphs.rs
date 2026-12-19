//! The algorithms on graphs, against what is computed here without petgraph: every path of small graphs, Floyd and
//! Warshall, and identities.

use math_engines::graph::{Degree, Edge, MatrixKind, Network, Search};

fn edge(id: &str, from: usize, to: usize, directed: bool, weight: f64) -> Edge {
    Edge {
        id: id.into(),
        from,
        to,
        directed,
        weight,
    }
}

fn network(vertices: &str, edges: Vec<Edge>) -> Network {
    Network::new(vertices.split(' ').map(str::to_string).collect(), edges).unwrap()
}

/// test/math/shortest_path.math as a graph: 8 by s → b → a → t.
fn small_town() -> Network {
    network(
        "a b s t",
        vec![
            edge("sa", 2, 0, true, 4.0),
            edge("sb", 2, 1, true, 1.0),
            edge("ba", 1, 0, true, 2.0),
            edge("at", 0, 3, true, 5.0),
            edge("bt", 1, 3, true, 8.0),
        ],
    )
}

/// Whole numbers that look random, the same at every run.
struct Numbers(u64);

impl Numbers {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }
}

fn some_graph(numbers: &mut Numbers, n: usize, directed: Option<bool>, least: i32) -> Network {
    let edges = (0..numbers.below(3 * n))
        .map(|i| {
            let directed = directed.unwrap_or_else(|| numbers.below(2) == 0);
            let (from, to) = (numbers.below(n), numbers.below(n));
            edge(
                &format!("e{i}"),
                from,
                to,
                directed,
                f64::from(numbers.below(9) as i32 + least),
            )
        })
        .collect();
    Network::new((0..n).map(|i| format!("v{i}")).collect(), edges).unwrap()
}

/// The distances between all the vertices by Floyd and Warshall; `None` with a cycle of negative weight.
fn all_distances(g: &Network) -> Option<Vec<Vec<f64>>> {
    let n = g.vertices().len();
    let mut d = vec![vec![f64::INFINITY; n]; n];
    for (i, row) in d.iter_mut().enumerate() {
        row[i] = 0.0;
    }
    for e in g.edges() {
        d[e.from][e.to] = d[e.from][e.to].min(e.weight);
        if !e.directed {
            d[e.to][e.from] = d[e.to][e.from].min(e.weight);
        }
    }
    for k in 0..n {
        for i in 0..n {
            for j in 0..n {
                d[i][j] = d[i][j].min(d[i][k] + d[k][j]);
            }
        }
    }
    (0..n).all(|i| d[i][i] >= 0.0).then_some(d)
}

/// That the edges lead from one vertex to the other, each in a direction it has.
fn leads(g: &Network, from: usize, to: usize, path: &[usize]) -> bool {
    let end = path.iter().try_fold(from, |at, e| {
        let e = &g.edges()[*e];
        match at {
            _ if at == e.from => Some(e.to),
            _ if at == e.to && !e.directed => Some(e.from),
            _ => None,
        }
    });
    end == Some(to)
}

#[test]
fn the_shortest_path_costs_8() {
    let g = small_town();
    for search in [Search::Dijkstra, Search::BellmanFord] {
        let path = g.path(2, 3, search).unwrap().unwrap();
        assert_eq!(path, [1, 2, 3]);
        assert_eq!(g.weight(&path), 8.0);
        let all: Vec<f64> = g.distances(2, search).unwrap().iter().map(|r| r.distance).collect();
        assert_eq!(all, [3.0, 1.0, 0.0, 8.0]);
        assert_eq!(g.path(3, 2, search).unwrap(), None);
        assert_eq!(g.path(2, 2, search).unwrap(), Some(vec![]));
    }
}

#[test]
fn distances_are_those_of_floyd_and_warshall() {
    let mut numbers = Numbers(1);
    let (mut solved, mut refused) = (0, 0);
    for round in 0..400 {
        let least = if round % 2 == 0 { 0 } else { -2 };
        let g = some_graph(
            &mut numbers,
            1 + round % 7,
            if round % 3 == 0 { None } else { Some(true) },
            least,
        );
        let expected = all_distances(&g);
        for from in 0..g.vertices().len() {
            let negative = g.edges().iter().any(|e| e.weight < 0.0);
            assert_eq!(g.distances(from, Search::Dijkstra).is_err(), negative);
            let Some(expected) = &expected else {
                refused += usize::from(g.distances(from, Search::BellmanFord).is_err());
                continue;
            };
            let found = g.distances(from, Search::BellmanFord).unwrap();
            if !negative {
                assert_eq!(found, g.distances(from, Search::Dijkstra).unwrap());
            }
            let mut d = vec![f64::INFINITY; g.vertices().len()];
            for r in &found {
                d[r.vertex] = r.distance;
                let path = g.path(from, r.vertex, Search::BellmanFord).unwrap().unwrap();
                assert!(leads(&g, from, r.vertex, &path));
                assert_eq!((g.weight(&path), path.len()), (r.distance, r.depth));
            }
            assert_eq!(d, expected[from]);
            solved += 1;
        }
    }
    assert!(solved > 800 && refused > 100, "{solved} {refused}");
}

#[test]
fn negative_weights_and_cycles() {
    let triangle = |last: f64| {
        network(
            "a b c d",
            vec![
                edge("ab", 0, 1, true, 1.0),
                edge("bc", 1, 2, true, -3.0),
                edge("ca", 2, 0, true, last),
            ],
        )
    };
    let refused = triangle(2.0).distances(0, Search::Dijkstra).unwrap_err().to_string();
    assert!(refused.contains("bc") && refused.contains("bellman_ford"), "{refused}");
    // a cycle of weight 0 is no hindrance, one below 0 is named
    let zero: Vec<f64> = triangle(2.0)
        .distances(0, Search::BellmanFord)
        .unwrap()
        .iter()
        .map(|r| r.distance)
        .collect();
    assert_eq!(zero, [0.0, 1.0, -2.0]);
    let negative = triangle(1.0).distances(0, Search::BellmanFord).unwrap_err().to_string();
    assert!(
        ["a", "b", "c"]
            .iter()
            .all(|v| negative.split(": ").last().unwrap().contains(v)),
        "{negative}"
    );
    // one that the start does not reach changes nothing
    assert_eq!(triangle(1.0).distances(3, Search::BellmanFord).unwrap().len(), 1);
    // an edge without a direction can be gone forth and back; a loop, round
    let both_ways = network("a b", vec![edge("ab", 0, 1, false, -1.0)]);
    assert!(both_ways.distances(0, Search::BellmanFord).is_err());
    assert!(
        network("a", vec![edge("aa", 0, 0, true, -1.0)])
            .distances(0, Search::BellmanFord)
            .is_err()
    );
}

#[test]
fn ties_parallel_edges_and_isolated_vertices() {
    // a → d: by b or by c, 2 each; straight, also 2, with one edge, twice
    let mut edges = vec![
        edge("ab", 0, 1, true, 1.0),
        edge("ac", 0, 2, true, 1.0),
        edge("cd", 2, 3, true, 1.0),
        edge("bd", 1, 3, true, 1.0),
    ];
    let of = |edges: &[Edge]| {
        let g = network("a b c d alone", edges.to_vec());
        let path = g.path(0, 3, Search::Dijkstra).unwrap().unwrap();
        path.iter().map(|e| g.edges()[*e].id.clone()).collect::<Vec<_>>()
    };
    // the last edge that comes first
    assert_eq!(of(&edges), ["ac", "cd"]);
    edges.push(edge("heavy", 0, 3, true, 3.0));
    edges.push(edge("first", 0, 3, true, 2.0));
    edges.push(edge("second", 0, 3, true, 2.0));
    assert_eq!(of(&edges), ["first"]);
    let g = network("a b c d alone", edges);
    assert_eq!(g.distances(0, Search::Dijkstra).unwrap().len(), 4);
    assert_eq!(g.path(0, 4, Search::BellmanFord).unwrap(), None);
    assert_eq!(g.components(), [0, 0, 0, 0, 1]);
    assert_eq!(
        g.degrees()[0],
        Degree {
            total: 5,
            entering: 0,
            leaving: 5
        }
    );
    assert_eq!(g.degrees()[4], Degree::default());
    // three parallel edges: three columns of the incidence, and their sum in the adjacency
    let adjacency = g.matrix(MatrixKind::Adjacency).unwrap();
    assert_eq!((adjacency.data[3], adjacency.shape.clone()), (7.0, vec![5, 5]));
    assert_eq!(g.matrix(MatrixKind::Incidence).unwrap().shape, [5, 7]);
    let empty = Network::new(vec![], vec![]).unwrap();
    assert_eq!((empty.components(), empty.order().unwrap()), (vec![], Ok(vec![])));
    assert_eq!(empty.matrix(MatrixKind::Laplacian).unwrap().shape, [0, 0]);
}

#[test]
fn a_new_name_or_order_changes_no_number() {
    let mut numbers = Numbers(7);
    for _ in 0..50 {
        let g = some_graph(&mut numbers, 6, None, 0);
        // vertex v is now at 5 − v, and the edges are in reverse
        let edges = g.edges().iter().rev().map(|e| Edge {
            from: 5 - e.from,
            to: 5 - e.to,
            id: format!("x{}", e.id),
            ..e.clone()
        });
        let renamed = Network::new((0..6).map(|i| format!("w{i}")).collect(), edges.collect()).unwrap();
        for from in 0..6 {
            let numbers_of = |g: &Network, from: usize, place: fn(usize) -> usize| {
                let mut d = vec![None; 6];
                for r in g.distances(from, Search::Dijkstra).unwrap() {
                    d[place(r.vertex)] = Some((r.distance, r.depth));
                }
                let mut depths = vec![None; 6];
                for r in g.breadth_first(from) {
                    depths[place(r.vertex)] = Some(r.depth);
                }
                (d, depths)
            };
            assert_eq!(numbers_of(&g, from, |v| v), numbers_of(&renamed, 5 - from, |v| 5 - v));
        }
        let count = |g: &Network| {
            let most = |c: Vec<usize>| c.into_iter().max();
            (most(g.components()), most(g.strong_components()))
        };
        assert_eq!(count(&g), count(&renamed));
    }
}

#[test]
fn visits() {
    // a → b, a → c, b → d, c → d, d → a; e enters only
    let g = network(
        "a b c d e",
        vec![
            edge("ab", 0, 1, true, 1.0),
            edge("ac", 0, 2, true, 1.0),
            edge("bd", 1, 3, true, 1.0),
            edge("cd", 2, 3, true, 1.0),
            edge("da", 3, 0, true, 1.0),
            edge("ea", 4, 0, true, 1.0),
        ],
    );
    let of = |v: Vec<math_engines::graph::Reached>| v.iter().map(|r| (r.vertex, r.depth, r.by)).collect::<Vec<_>>();
    assert_eq!(
        of(g.breadth_first(0)),
        [
            (0, 0, None),
            (1, 1, Some((0, 0))),
            (2, 1, Some((1, 0))),
            (3, 2, Some((2, 1)))
        ]
    );
    assert_eq!(
        of(g.depth_first(0)),
        [
            (0, 0, None),
            (1, 1, Some((0, 0))),
            (3, 2, Some((2, 1))),
            (2, 1, Some((1, 0)))
        ]
    );
    assert_eq!(g.strong_components(), [0, 0, 0, 0, 1]);
    assert_eq!(g.components(), [0; 5]);
    // without a direction every edge is gone both ways
    let chain = network(
        "a b c",
        vec![edge("ab", 0, 1, false, 1.0), edge("cb", 2, 1, false, 1.0)],
    );
    assert_eq!(
        chain.breadth_first(0).iter().map(|r| r.depth).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(chain.strong_components(), [0; 3]);
}

#[test]
fn orders_and_cycles() {
    let mut numbers = Numbers(3);
    let (mut ordered, mut cyclic) = (0, 0);
    for round in 0..300 {
        let g = some_graph(&mut numbers, 2 + round % 6, Some(true), 1);
        match g.order().unwrap() {
            Ok(order) => {
                let mut place = vec![usize::MAX; order.len()];
                for (i, v) in order.iter().enumerate() {
                    place[*v] = i;
                }
                assert!(place.iter().all(|p| *p != usize::MAX));
                assert!(g.edges().iter().all(|e| place[e.from] < place[e.to]));
                ordered += 1;
            }
            Err(cycle) => {
                let start = g.edges()[cycle[0]].from;
                assert!(leads(&g, start, start, &cycle));
                cyclic += 1;
            }
        }
    }
    assert!(ordered > 30 && cyclic > 30, "{ordered} {cyclic}");
    let none = network("a b", vec![edge("ab", 0, 1, false, 1.0)])
        .order()
        .unwrap_err()
        .to_string();
    assert!(none.contains("ab"), "{none}");
}

#[test]
fn matrices_and_their_identities() {
    let mut numbers = Numbers(5);
    let product = |a: &[f64], (n, k): (usize, usize), f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        let cell = |i: usize, j: usize| (0..k).map(|c| a[i * k + c] * f(c, j)).sum();
        (0..n * n).map(|x| cell(x / n, x % n)).collect()
    };
    for round in 0..60 {
        let g = some_graph(&mut numbers, 5, Some(false), if round % 2 == 0 { 0 } else { -3 });
        let of = |k| g.matrix(k).unwrap().data;
        let (a, d, l) = (
            of(MatrixKind::Adjacency),
            of(MatrixKind::Degree),
            of(MatrixKind::Laplacian),
        );
        for i in 0..5 {
            assert_eq!(l[i * 5..(i + 1) * 5].iter().sum::<f64>(), 0.0);
            assert_eq!(a[i * 5..(i + 1) * 5].iter().sum::<f64>(), d[i * 6]);
            assert!((0..5).all(|j| l[i * 5 + j] == l[j * 5 + i] && l[i * 5 + j] == d[i * 5 + j] - a[i * 5 + j]));
        }
        // L = B W Bᵀ, each edge with any direction
        let oriented = Network::new(
            g.vertices().to_vec(),
            g.edges()
                .iter()
                .map(|e| Edge {
                    directed: true,
                    ..e.clone()
                })
                .collect(),
        );
        let b = oriented.unwrap().matrix(MatrixKind::Incidence).unwrap();
        let m = g.edges().len();
        assert_eq!(
            product(&b.data, (5, m), &|c, j| b.data[j * m + c] * g.edges()[c].weight),
            l
        );
    }
    // directed: the rows are the vertices left
    let g = small_town();
    let l = g.matrix(MatrixKind::Laplacian).unwrap().data;
    assert_eq!(
        l,
        [
            5.0, 0.0, 0.0, -5.0, -2.0, 10.0, 0.0, -8.0, -4.0, -1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ]
    );
    let b = g.matrix(MatrixKind::Incidence).unwrap().data;
    assert_eq!(b[..5], [1.0, 0.0, 1.0, -1.0, 0.0]);
    // a loop without a direction counts two, in the degree and in the adjacency
    let loops = network("a", vec![edge("aa", 0, 0, false, 3.0)]);
    let of = |k| loops.matrix(k).unwrap().data[0];
    assert_eq!(
        [
            of(MatrixKind::Adjacency),
            of(MatrixKind::Degree),
            of(MatrixKind::Laplacian),
            of(MatrixKind::Incidence)
        ],
        [6.0, 6.0, 0.0, 2.0]
    );
    assert_eq!(loops.degrees()[0].total, 2);
}

#[test]
fn forests_are_the_lightest_of_all() {
    let mut numbers = Numbers(11);
    for round in 0..120 {
        let g = some_graph(&mut numbers, 2 + round % 4, Some(false), -3);
        let (n, m) = (g.vertices().len(), g.edges().len());
        let joins = |set: &[usize]| {
            let edges = set.iter().map(|e| g.edges()[*e].clone()).collect();
            Network::new(g.vertices().to_vec(), edges).unwrap().components()
        };
        let trees = 1 + g.components().into_iter().max().unwrap();
        // every set of n − trees edges that keeps the components
        let least = (0u32..1 << m)
            .filter(|s| s.count_ones() as usize == n - trees)
            .map(|s| (0..m).filter(|e| s >> e & 1 == 1).collect::<Vec<_>>())
            .filter(|s| joins(s) == g.components())
            .map(|s| g.weight(&s))
            .fold(f64::INFINITY, f64::min);
        let forest = g.forest().unwrap();
        assert_eq!(forest.len(), n - trees);
        assert_eq!(joins(&forest), g.components());
        assert_eq!(g.weight(&forest), least);
    }
    let refused = small_town().forest().unwrap_err().to_string();
    assert!(refused.contains("sa"), "{refused}");
}

#[test]
fn a_star_finds_the_paths_of_dijkstra() {
    let mut numbers = Numbers(13);
    for _ in 0..200 {
        let points: Vec<Vec<f64>> = (0..8)
            .map(|_| vec![numbers.below(10) as f64, numbers.below(10) as f64])
            .collect();
        let line = |a: usize, b: usize| (points[a][0] - points[b][0]).hypot(points[a][1] - points[b][1]);
        let edges = (0..16).map(|i| {
            let (from, to) = (numbers.below(8), numbers.below(8));
            edge(
                &format!("e{i}"),
                from,
                to,
                numbers.below(2) == 0,
                line(from, to) + numbers.below(3) as f64,
            )
        });
        let g = network("a b c d e f g h", edges.collect());
        let (by_position, shortest) = (
            g.path_by_position(0, 7, &points).unwrap(),
            g.path(0, 7, Search::Dijkstra).unwrap(),
        );
        assert_eq!(by_position.is_some(), shortest.is_some());
        if let (Some(a), Some(b)) = (by_position, shortest) {
            assert!(leads(&g, 0, 7, &a));
            assert!((g.weight(&a) - g.weight(&b)).abs() < 1e-12);
        }
    }
    let far = vec![vec![0.0], vec![9.0], vec![1.0], vec![2.0]];
    let refused = small_town().path_by_position(2, 3, &far).unwrap_err().to_string();
    assert!(refused.contains("sb"), "{refused}");
    assert!(small_town().path_by_position(2, 3, &far[..3]).is_err());
}

#[test]
fn what_is_not_a_graph_is_refused() {
    let one = |e: Edge| {
        Network::new(vec!["a".into(), "b".into()], vec![e])
            .err()
            .map(|t| t.to_string())
    };
    assert!(one(edge("out", 0, 2, true, 1.0)).unwrap().contains("out"));
    assert!(one(edge("none", 0, 1, true, f64::NAN)).unwrap().contains("none"));
    assert!(one(edge("fine", 0, 1, true, 0.0)).is_none());
    let huge = network(
        "a b c",
        vec![edge("ab", 0, 1, true, f64::MAX), edge("bc", 1, 2, true, f64::MAX)],
    );
    assert!(
        huge.distances(0, Search::Dijkstra)
            .unwrap_err()
            .to_string()
            .contains('c')
    );
}

/// A chain of 200 000 vertices: no algorithm calls itself once per vertex.
#[test]
fn a_long_chain() {
    let n = 200_000;
    let edges = (1..n).map(|i| edge(&format!("e{i}"), i - 1, i, true, 1.0)).collect();
    let g = Network::new((0..n).map(|i| format!("v{i}")).collect(), edges).unwrap();
    assert_eq!(g.depth_first(0).last().unwrap().depth, n - 1);
    assert_eq!(g.breadth_first(0).len(), n);
    assert_eq!(g.strong_components().last(), Some(&(n - 1)));
    assert_eq!(g.order().unwrap().unwrap().len(), n);
    assert_eq!(g.path(0, n - 1, Search::Dijkstra).unwrap().unwrap().len(), n - 1);
}
