//! BM23, dense against sparse (docs/BooleanAlgebra.md): the same relation held as words of bits by the kernel and the
//! engines, and as lists of the pairs it holds, the form of the edges of a graph (GraphVertex and GraphEdge). The sparse
//! side is computed here, by lists only (a product by the union of rows, paths by breadth-first search), and every
//! operation gives the same pairs on both, from an empty relation to a full one. No representation is added to
//! moqui-math for this: the choice of one stays inside the engines.
mod common;
use common::ir_of;
use math_engines::boolean::{Relation, Subset, Universe};
use math_engines::graph::{Edge, MatrixKind, Network};
use math_engines::tensor::TensorData;
use math_engines::{Inputs, PlanRequest, ProviderRegistry, RunBudget};
use math_lang::vocab::seed::SeedVocabulary;
use std::collections::BTreeSet;
use std::path::Path;

/// A relation as the lists of the columns of each row, sorted, without repeats.
type Lists = Vec<Vec<usize>>;

/// Pairs (i, j) of an r × c relation with about `per_mille`/1000 of the pairs, the same on every machine.
fn pairs(r: usize, c: usize, per_mille: u64, seed: u64) -> Vec<(usize, usize)> {
    let mut s = seed;
    let mut out = Vec::new();
    for i in 0..r {
        for j in 0..c {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if (s >> 33) % 1000 < per_mille {
                out.push((i, j));
            }
        }
    }
    out
}

fn lists(r: usize, pairs: &[(usize, usize)]) -> Lists {
    let mut l = vec![BTreeSet::new(); r];
    for (i, j) in pairs {
        l[*i].insert(*j);
    }
    l.into_iter().map(|s| s.into_iter().collect()).collect()
}

fn sparse_product(a: &Lists, b: &Lists) -> Lists {
    a.iter()
        .map(|row| {
            row.iter()
                .flat_map(|k| b[*k].iter().copied())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        })
        .collect()
}

fn sparse_transpose(a: &Lists, c: usize) -> Lists {
    let mut t = vec![Vec::new(); c];
    for (i, row) in a.iter().enumerate() {
        for j in row {
            t[*j].push(i);
        }
    }
    t
}

/// What a breadth-first search from `from` reaches in one step or more.
fn reached(a: &Lists, from: impl IntoIterator<Item = usize>) -> BTreeSet<usize> {
    let mut seen = BTreeSet::new();
    let mut queue: Vec<usize> = from.into_iter().flat_map(|v| a[v].iter().copied()).collect();
    while let Some(v) = queue.pop() {
        if seen.insert(v) {
            queue.extend(a[v].iter().copied().filter(|w| !seen.contains(w)));
        }
    }
    seen
}

fn sparse_closure(a: &Lists, star: bool) -> Lists {
    (0..a.len())
        .map(|i| {
            let mut s = reached(a, [i]);
            if star {
                s.insert(i);
            }
            s.into_iter().collect()
        })
        .collect()
}

fn lists_of(rel: &Relation) -> Lists {
    let (r, c) = (rel.rows().size(), rel.cols().size());
    let bits = rel.to_bools();
    (0..r).map(|i| (0..c).filter(|j| bits[i * c + j]).collect()).collect()
}

fn set_op(a: &Lists, b: &Lists, f: impl Fn(bool, bool) -> bool, c: usize) -> Lists {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            (0..c)
                .filter(|j| f(x.binary_search(j).is_ok(), y.binary_search(j).is_ok()))
                .collect()
        })
        .collect()
}

const DENSITIES: [u64; 7] = [0, 1, 10, 100, 500, 900, 1000];

#[test]
fn the_kernel_and_lists_of_pairs_give_the_same_relations() {
    for n in [1usize, 2, 63, 64, 65, 130, 300] {
        for (d, per_mille) in DENSITIES.into_iter().enumerate() {
            let m = n / 2 + 1;
            let (u, k) = (Universe::indices(n), Universe::indices(m));
            let (pr, ps, pq) = (
                pairs(n, n, per_mille, 3 + d as u64),
                pairs(n, m, per_mille, 7 + d as u64),
                pairs(n, n, 500, 11),
            );
            let (r, s, q) = (
                Relation::of(&u, &u, pr.clone()).unwrap(),
                Relation::of(&u, &k, ps.clone()).unwrap(),
                Relation::of(&u, &u, pq.clone()).unwrap(),
            );
            let (lr, ls, lq) = (lists(n, &pr), lists(n, &ps), lists(n, &pq));
            let at = format!("n = {n}, {per_mille}‰");
            assert_eq!(lists_of(&r), lr, "{at}: the pairs");
            assert_eq!(r.cardinality(), pr.len(), "{at}: |R|");
            assert_eq!(
                lists_of(&r.product(&s).unwrap()),
                sparse_product(&lr, &ls),
                "{at}: R · S"
            );
            assert_eq!(lists_of(&r.product(&r).unwrap()), sparse_product(&lr, &lr), "{at}: R²");
            assert_eq!(lists_of(&s.transpose().unwrap()), sparse_transpose(&ls, m), "{at}: Sᵀ");
            assert_eq!(lists_of(&r.closure().unwrap()), sparse_closure(&lr, false), "{at}: R⁺");
            assert_eq!(lists_of(&r.star().unwrap()), sparse_closure(&lr, true), "{at}: R*");
            assert_eq!(
                lists_of(&r.union(&q).unwrap()),
                set_op(&lr, &lq, |a, b| a || b, n),
                "{at}: R ∪ Q"
            );
            assert_eq!(
                lists_of(&r.intersection(&q).unwrap()),
                set_op(&lr, &lq, |a, b| a && b, n),
                "{at}: R ∩ Q"
            );
            assert_eq!(
                lists_of(&r.difference(&q).unwrap()),
                set_op(&lr, &lq, |a, b| a && !b, n),
                "{at}: R ∖ Q"
            );
            // what is reached from the first third of the vertices
            let from: Vec<usize> = (0..n.div_ceil(3)).collect();
            let start = Subset::of(&u, from.iter().copied()).unwrap();
            let got = r.reach(&start).unwrap();
            let want: BTreeSet<usize> = reached(&lr, from.iter().copied())
                .union(&from.iter().copied().collect())
                .copied()
                .collect();
            let got: Vec<usize> = got
                .to_bools()
                .iter()
                .enumerate()
                .filter(|(_, b)| **b)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(got, want.into_iter().collect::<Vec<_>>(), "{at}: reach");
        }
    }
}

const PATHS: &str = "definition Paths : LinearAlgebra
  let V be a set
  let R ∈ 𝔹^{V×V}
  Q ≔ R*
  P ≔ R · R
  L ≔ {(x, y) ∈ V × V | Q_{x,y}}
  n ≔ |L|

model paths ≔ Paths solved by Direct
";

/// A graph as its edges, as GraphEdge holds them: directed or not, some parallel, some loops, weights other than 1.
fn edges(n: usize, count: usize, seed: u64) -> Vec<Edge> {
    let mut s = seed;
    let mut next = |k: usize| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as usize) % k.max(1)
    };
    (0..count)
        .map(|i| {
            let (from, to) = (next(n), next(n));
            Edge {
                id: format!("e{i}"),
                from,
                to,
                directed: next(3) != 0,
                weight: 1.0 + next(4) as f64,
            }
        })
        .collect()
}

#[test]
fn paths_of_a_graph_by_its_edges_are_those_of_its_matrix_on_every_engine() {
    let seed = SeedVocabulary::load_from_component_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
    let request = PlanRequest {
        defaults: seed.parameter_defaults(),
        choices: seed.parameter_choices(),
        ..Default::default()
    };
    let ir = ir_of(PATHS);
    for (n, count) in [
        (1usize, 0usize),
        (1, 2),
        (5, 0),
        (9, 12),
        (64, 40),
        (65, 400),
        (200, 300),
    ] {
        let es = edges(n, count, n as u64 * 31 + count as u64);
        let g = Network::new((0..n).map(|i| format!("v{i}")).collect(), es.clone()).unwrap();
        // the dense side: the adjacency matrix of the graph, an edge of any weight a pair of the relation
        let adjacency = g.matrix(MatrixKind::Adjacency).unwrap();
        let bits: Vec<f64> = adjacency
            .data
            .iter()
            .map(|w| if *w != 0.0 { 1.0 } else { 0.0 })
            .collect();
        // the sparse side: the lists of the edges alone
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for e in &es {
            pairs.push((e.from, e.to));
            if !e.directed {
                pairs.push((e.to, e.from));
            }
        }
        let l = lists(n, &pairs);
        let star = sparse_closure(&l, true);
        let square = sparse_product(&l, &l);
        let dense = |x: &Lists| -> Vec<f64> {
            (0..n * n)
                .map(|ij| {
                    if x[ij / n].binary_search(&(ij % n)).is_ok() {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect()
        };
        let mut inputs = Inputs::default();
        inputs
            .tensors
            .insert("R".into(), TensorData::new(vec![n, n], bits).unwrap());
        inputs
            .sets
            .insert("V".into(), (0..n).map(|i| format!("v{i}")).collect());
        for engine in ["MmsmReference", "MmsmFaer", "MmsmCandle"] {
            let mut plan = ProviderRegistry::with_builtin_pure_rust()
                .get(engine)
                .unwrap()
                .compile(&ir, &request)
                .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
            let out = plan
                .execute(&inputs, &RunBudget::new(60, 1 << 30))
                .unwrap_or_else(|e| panic!("{engine}: {}", e.message));
            let at = format!("{engine}, {n} vertices, {count} edges");
            assert_eq!(out.tensors["Q"].data, dense(&star), "{at}: R*");
            assert_eq!(out.tensors["P"].data, dense(&square), "{at}: R · R");
            assert_eq!(
                out.tensors["n"].data,
                vec![star.iter().map(Vec::len).sum::<usize>() as f64],
                "{at}: |R*|"
            );
        }
    }
}
