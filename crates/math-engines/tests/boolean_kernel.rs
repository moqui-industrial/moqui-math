//! The boolean kernel (src/boolean, docs/BooleanAlgebra.md) against oracles that share none of its code: sets as
//! `BTreeSet`s, relations as matrices of `bool` with the product by its definition, reachability by a breadth-first
//! search on adjacency lists, and the frozen fixtures of the boolean buffer contract.

use std::collections::{BTreeSet, VecDeque};
use std::path::PathBuf;

use math_engines::boolean::{BoolArray, Relation, Subset, Universe};
use serde_json::Value;

/// The 32 subsets of a set of five, by the bits of their number.
fn power_set_of_five() -> (Universe, Vec<(Subset, BTreeSet<usize>)>) {
    let u = Universe::of(&["a", "b", "c", "d", "e"]).unwrap();
    let all = (0u32..32)
        .map(|n| {
            let o: BTreeSet<usize> = (0..5).filter(|i| n >> i & 1 == 1).collect();
            (Subset::of(&u, o.iter().copied()).unwrap(), o)
        })
        .collect();
    (u, all)
}

fn as_set(s: &Subset) -> BTreeSet<usize> {
    s.positions().collect()
}

/// BM01, BM02, BM03, B230: every operation on every pair of subsets of a set of five, against `BTreeSet`.
#[test]
fn every_pair_of_subsets_of_five_agrees_with_btreeset() {
    let (u, all) = power_set_of_five();
    let full: BTreeSet<usize> = (0..5).collect();
    for (s, so) in &all {
        assert_eq!(s.cardinality(), so.len());
        assert_eq!(as_set(&s.complement()), &full - so);
        assert_eq!(s.any(), !so.is_empty());
        assert_eq!(s.all(), so.len() == 5);
        assert_eq!(s.exactly_one(), so.len() == 1);
        for i in 0..5 {
            assert_eq!(s.contains(i).unwrap(), so.contains(&i));
        }
        for (t, to) in &all {
            assert_eq!(as_set(&s.union(t).unwrap()), so | to);
            assert_eq!(as_set(&s.intersection(t).unwrap()), so & to);
            assert_eq!(as_set(&s.difference(t).unwrap()), so - to);
            assert_eq!(as_set(&s.symmetric_difference(t).unwrap()), so ^ to);
            for (f, want) in [
                (Subset::union_with as fn(&mut Subset, &Subset) -> Result<(), _>, so | to),
                (Subset::intersect_with, so & to),
                (Subset::difference_with, so - to),
                (Subset::symmetric_difference_with, so ^ to),
            ] {
                let mut x = s.clone();
                f(&mut x, t).unwrap();
                assert_eq!(as_set(&x), want);
            }
            assert_eq!(s.is_subset(t).unwrap(), so.is_subset(to));
            assert_eq!(s.is_disjoint(t).unwrap(), so.is_disjoint(to));
            // BM04, De Morgan with respect to the set they are drawn from
            assert_eq!(
                s.union(t).unwrap().complement(),
                s.complement().intersection(&t.complement()).unwrap()
            );
            assert_eq!(
                s.intersection(t).unwrap().complement(),
                s.complement().union(&t.complement()).unwrap()
            );
        }
    }
    assert_eq!(Subset::full(&u).unwrap().cardinality(), 5);
}

/// BM11, B211–B215: the laws of three subsets, on all 32³ triples.
#[test]
fn the_laws_of_three_subsets_hold_on_every_triple() {
    let (_, all) = power_set_of_five();
    for (a, _) in &all {
        for (b, _) in &all {
            let (ab, a_b) = (a.union(b).unwrap(), a.intersection(b).unwrap());
            assert_eq!(a.union(&a_b).unwrap(), *a, "absorption");
            assert_eq!(a.intersection(&ab).unwrap(), *a, "absorption");
            for (c, _) in &all {
                assert_eq!(ab.union(c).unwrap(), a.union(&b.union(c).unwrap()).unwrap());
                assert_eq!(
                    a_b.intersection(c).unwrap(),
                    a.intersection(&b.intersection(c).unwrap()).unwrap()
                );
                let bc = b.union(c).unwrap();
                assert_eq!(
                    a.intersection(&bc).unwrap(),
                    a_b.union(&a.intersection(c).unwrap()).unwrap()
                );
                let b_c = b.intersection(c).unwrap();
                assert_eq!(a.union(&b_c).unwrap(), ab.intersection(&a.union(c).unwrap()).unwrap());
            }
        }
    }
}

const EDGES: [usize; 20] = [
    0, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
];

/// BM06, B229: at the edges of bytes and words, a complement never creates elements past the last member, and the
/// persistent form keeps the padding zero.
#[test]
fn the_edges_of_words_keep_the_padding_clear() {
    for n in EDGES {
        let u = Universe::indices(n);
        let empty = Subset::empty(&u).unwrap();
        let full = empty.complement();
        assert_eq!(full.cardinality(), n, "{n}");
        assert_eq!(full.complement(), empty, "{n}");
        assert!(full.all(), "{n}");
        assert_eq!(empty.all(), n == 0, "{n}");
        assert_eq!(full.exactly_one(), n == 1, "{n}");
        if n > 0 {
            let last = Subset::of(&u, [n - 1]).unwrap();
            assert_eq!(last.complement().cardinality(), n - 1, "{n}");
            assert!(last.exactly_one());
            assert_eq!(last.positions().collect::<Vec<_>>(), vec![n - 1]);
        }
        let (manifest, payload) = BoolArray::from(&full).encode();
        assert_eq!(payload.len(), n.div_ceil(8), "{n}");
        if n % 8 != 0 {
            assert_eq!(payload.last().unwrap() >> (n % 8), 0, "{n}: padding");
        }
        let back =
            Subset::try_from(BoolArray::decode(&manifest, &payload, Some(std::slice::from_ref(&u)), u64::MAX).unwrap())
                .unwrap();
        assert_eq!(back, full, "{n}");
        assert!(Subset::of(&u, [n]).is_err(), "{n}: past the last member");
    }
}

/// BM07, BM08, B217, B241, B242: equal sizes are never enough.
#[test]
fn subsets_of_different_sets_do_not_combine() {
    let abc = Universe::of(&["a", "b", "c"]).unwrap();
    let xyz = Universe::of(&["x", "y", "z"]).unwrap();
    let cba = Universe::of(&["c", "b", "a"]).unwrap();
    let three = Universe::indices(3);
    let s = Subset::of(&abc, [0]).unwrap();
    for other in [&xyz, &cba, &three] {
        let t = Subset::of(other, [0]).unwrap();
        assert!(s.union(&t).is_err());
        assert!(s.is_subset(&t).is_err());
        assert!(s.is_disjoint(&t).is_err());
    }
    assert_eq!(Universe::of(&["a", "b", "c"]).unwrap(), abc);
    assert_eq!(Universe::indices(3), three);
    assert!(Universe::of(&["a", "a"]).is_err(), "a member twice");
    let r = Relation::empty(&abc, &xyz).unwrap();
    assert!(r.product(&r).is_err(), "A × X then A × X does not compose");
    assert!(r.closure().is_err(), "not a relation on one set");
}

/// A generator of the same relations on every machine.
struct Lcg(u64);
impl Lcg {
    fn bit(&mut self, density: u64) -> bool {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % 100 < density
    }
    fn bools(&mut self, n: usize, density: u64) -> Vec<bool> {
        (0..n).map(|_| self.bit(density)).collect()
    }
}

/// (A ⊙ B)ᵢⱼ = ⋁ₖ Aᵢₖ ∧ Bₖⱼ by its definition.
fn product_by_definition(a: &[bool], b: &[bool], r: usize, k: usize, c: usize) -> Vec<bool> {
    let mut out = vec![false; r * c];
    for i in 0..r {
        for j in 0..c {
            out[i * c + j] = (0..k).any(|m| a[i * k + m] && b[m * c + j]);
        }
    }
    out
}

/// BM09, BM10, BM12, BM13: the product of the boolean semiring against its definition, rectangular and with sizes
/// zero, at the edges of words.
#[test]
fn the_boolean_product_is_its_definition() {
    let mut g = Lcg(7);
    let sizes = [0usize, 1, 3, 63, 64, 65, 130];
    for &r in &sizes {
        for &k in &sizes {
            for &c in &[0usize, 5, 64, 129] {
                let (ur, uk, uc) = (Universe::indices(r), Universe::indices(k), Universe::indices(c));
                let (ab, bb) = (g.bools(r * k, 20), g.bools(k * c, 20));
                let a = Relation::from_bools(&ur, &uk, &ab).unwrap();
                let b = Relation::from_bools(&uk, &uc, &bb).unwrap();
                let p = a.product(&b).unwrap();
                assert_eq!(
                    p.to_bools(),
                    product_by_definition(&ab, &bb, r, k, c),
                    "{r}×{k}·{k}×{c}"
                );
                assert_eq!(Relation::identity(&ur).unwrap().product(&a).unwrap(), a, "I ⊙ A");
                assert_eq!(a.product(&Relation::identity(&uk).unwrap()).unwrap(), a, "A ⊙ I");
                assert_eq!(a.transpose().unwrap().transpose().unwrap(), a);
                assert_eq!(
                    p.transpose().unwrap(),
                    b.transpose().unwrap().product(&a.transpose().unwrap()).unwrap(),
                    "(AB)ᵀ = BᵀAᵀ"
                );
            }
        }
    }
    // associativity
    let (u2, u3, u4, u5) = (
        Universe::indices(2),
        Universe::indices(70),
        Universe::indices(4),
        Universe::indices(66),
    );
    let a = Relation::from_bools(&u2, &u3, &g.bools(2 * 70, 10)).unwrap();
    let b = Relation::from_bools(&u3, &u4, &g.bools(70 * 4, 10)).unwrap();
    let c = Relation::from_bools(&u4, &u5, &g.bools(4 * 66, 30)).unwrap();
    assert_eq!(
        a.product(&b).unwrap().product(&c).unwrap(),
        a.product(&b.product(&c).unwrap()).unwrap()
    );
    // distributivity over ∪
    let b2 = Relation::from_bools(&u3, &u4, &g.bools(70 * 4, 10)).unwrap();
    assert_eq!(
        a.product(&b.union(&b2).unwrap()).unwrap(),
        a.product(&b).unwrap().union(&a.product(&b2).unwrap()).unwrap()
    );
}

/// The vertices reachable from one, by a breadth-first search on adjacency lists.
fn bfs(n: usize, edges: &[(usize, usize)], from: usize) -> BTreeSet<usize> {
    let mut adj = vec![Vec::new(); n];
    for (a, b) in edges {
        adj[*a].push(*b);
    }
    let mut seen = BTreeSet::from([from]);
    let mut queue = VecDeque::from([from]);
    while let Some(v) = queue.pop_front() {
        for w in &adj[v] {
            if seen.insert(*w) {
                queue.push_back(*w);
            }
        }
    }
    seen
}

/// BM14, BM15, BM4's ten graphs: closure and reachability against a breadth-first search.
#[test]
fn reachability_and_closure_agree_with_a_breadth_first_search() {
    let path: Vec<(usize, usize)> = (0..69).map(|i| (i, i + 1)).collect();
    let cycle: Vec<(usize, usize)> = (0..5).map(|i| (i, (i + 1) % 5)).collect();
    let undirected: Vec<(usize, usize)> = [(0, 1), (1, 2), (3, 4)]
        .iter()
        .flat_map(|&(a, b)| [(a, b), (b, a)])
        .collect();
    type Graph = (&'static str, usize, Vec<(usize, usize)>);
    let graphs: Vec<Graph> = vec![
        ("empty", 0, vec![]),
        ("one vertex", 1, vec![]),
        ("one vertex with a loop", 1, vec![(0, 0)]),
        ("isolated vertices", 4, vec![(0, 1)]),
        ("path past a word", 70, path),
        ("cycle", 5, cycle),
        ("disconnected", 6, vec![(0, 1), (1, 0), (3, 4), (4, 5)]),
        ("directed", 4, vec![(0, 1), (2, 1), (1, 3)]),
        ("undirected", 5, undirected),
        ("parallel edges", 3, vec![(0, 1), (0, 1), (1, 2), (1, 2)]),
    ];
    for (name, n, edges) in graphs {
        let u = Universe::indices(n);
        let a = Relation::of(&u, &u, edges.iter().copied()).unwrap();
        let plus = a.closure().unwrap();
        let star = a.star().unwrap();
        for v in 0..n {
            let want = bfs(n, &edges, v);
            let got: BTreeSet<usize> = a.reach(&Subset::of(&u, [v]).unwrap()).unwrap().positions().collect();
            assert_eq!(got, want, "{name}: reach from {v}");
            assert_eq!(as_set(&star.row(v).unwrap()), want, "{name}: R* row {v}");
            // R⁺: one step or more
            let one_or_more: BTreeSet<usize> = edges
                .iter()
                .filter(|e| e.0 == v)
                .flat_map(|e| bfs(n, &edges, e.1))
                .collect();
            assert_eq!(as_set(&plus.row(v).unwrap()), one_or_more, "{name}: R⁺ row {v}");
        }
        assert_eq!(plus.closure().unwrap(), plus, "{name}: the closure is closed");
    }
    // the order of the vertices: the closure of a renumbered graph is the renumbered closure
    let (n, edges) = (6, vec![(0, 1), (1, 2), (3, 4), (4, 5), (5, 3)]);
    let perm = [4usize, 2, 0, 5, 1, 3];
    let u = Universe::indices(n);
    let plus = Relation::of(&u, &u, edges.iter().copied()).unwrap().closure().unwrap();
    let renumbered = Relation::of(&u, &u, edges.iter().map(|&(a, b)| (perm[a], perm[b])))
        .unwrap()
        .closure()
        .unwrap();
    for i in 0..n {
        for j in 0..n {
            assert_eq!(renumbered.get(perm[i], perm[j]).unwrap(), plus.get(i, j).unwrap());
        }
    }
}

/// BM21, B228: sizes that cannot be counted are refused before any allocation.
#[test]
fn sizes_past_the_machine_are_refused_before_allocation() {
    let huge = Universe::indices(usize::MAX);
    assert!(Relation::bytes_for(usize::MAX, usize::MAX).is_none());
    assert!(Relation::empty(&huge, &huge).is_err());
    assert!(BoolArray::new(vec![huge.clone(), huge.clone(), Universe::indices(2)]).is_err());
    assert!(BoolArray::new(vec![]).is_err());
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test/fixtures/boolean")
}

fn json(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(fixtures().join(name)).unwrap()).unwrap()
}

fn universes(shape: &Value, members: Option<&Value>) -> Vec<Universe> {
    shape
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(k, d)| match members.and_then(|m| m.get(k)) {
            Some(ms) => {
                let ms: Vec<&str> = ms.as_array().unwrap().iter().map(|m| m.as_str().unwrap()).collect();
                Universe::of(&ms).unwrap()
            }
            None => Universe::indices(d.as_u64().unwrap() as usize),
        })
        .collect()
}

/// BM16, BM17: the kernel's reader gives the rows of expected.json for every frozen fixture, and its writer gives
/// back the same bytes and the same manifest.
#[test]
fn the_kernel_reads_and_writes_every_frozen_fixture() {
    let (manifest, expected) = (json("manifest.json"), json("expected.json"));
    for (name, m) in manifest["buffers"].as_object().unwrap() {
        let e = &expected["buffers"][name];
        let payload = std::fs::read(fixtures().join(m["file"].as_str().unwrap())).unwrap();
        let axes = universes(&e["shape"], e.get("members"));
        let a = BoolArray::decode(m, &payload, Some(&axes), u64::MAX).unwrap_or_else(|f| panic!("{name}: {}", f.code));
        let last = *a.shape().last().unwrap();
        let bits: String = a.to_bools().iter().map(|b| if *b { '1' } else { '0' }).collect();
        let want: String = e["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r.as_str().unwrap())
            .collect();
        assert_eq!(bits, want, "{name}: bits");
        assert_eq!(a.axes(), axes.as_slice(), "{name}: axes");
        let (written, bytes) = a.encode();
        assert_eq!(bytes, payload, "{name}: the same bytes");
        for k in [
            "version",
            "shape",
            "layout",
            "bitOrder",
            "rowStrideBytes",
            "encoding",
            "axes",
            "payloadChecksum",
        ] {
            assert_eq!(written[k], m[k], "{name}: {k}");
        }
        if last > 0 && a.shape().len() == 2 {
            let r = Relation::try_from(a).unwrap();
            assert_eq!(
                Relation::try_from(BoolArray::decode(&written, &bytes, None, u64::MAX).unwrap()).unwrap(),
                r
            );
        }
    }
}

/// BM18, BM19, BM20: every invalid case of expected.json is refused by the kernel with its code.
#[test]
fn the_kernel_refuses_every_invalid_case_with_its_code() {
    let (manifest, expected) = (json("manifest.json"), json("expected.json"));
    for case in expected["invalid"].as_array().unwrap() {
        let from = case["from"].as_str().unwrap();
        let mut m = manifest["buffers"][from].clone();
        let mut payload = std::fs::read(fixtures().join(m["file"].as_str().unwrap())).unwrap();
        let e = &expected["buffers"][from];
        let mut members = e.get("members").cloned();
        if let Some(change) = case.get("change").and_then(Value::as_object) {
            for (k, v) in change {
                m[k] = v.clone();
            }
        }
        if let Some(n) = case.get("truncate").and_then(Value::as_u64) {
            payload.truncate(payload.len() - n as usize);
        }
        if let Some(h) = case.get("append").and_then(Value::as_str) {
            payload.push(u8::from_str_radix(h, 16).unwrap());
        }
        if let Some(o) = case.get("orByte") {
            payload[o["at"].as_u64().unwrap() as usize] |= u8::from_str_radix(o["mask"].as_str().unwrap(), 16).unwrap();
        }
        if case.get("rechecksum").and_then(Value::as_bool) == Some(true) {
            use sha2::Digest;
            let d: String = sha2::Sha256::digest(&payload)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            m["payloadChecksum"] = Value::String(format!("sha256:{d}"));
        }
        if let Some(s) = case.get("members") {
            let (axis, swap) = (s["axis"].as_u64().unwrap() as usize, s["swap"].as_array().unwrap());
            members.as_mut().unwrap()[axis]
                .as_array_mut()
                .unwrap()
                .swap(swap[0].as_u64().unwrap() as usize, swap[1].as_u64().unwrap() as usize);
        }
        let axes = universes(&e["shape"], members.as_ref());
        let max = case.get("readerMaxBytes").and_then(Value::as_u64).unwrap_or(u64::MAX);
        let got = BoolArray::decode(&m, &payload, Some(&axes), max);
        assert_eq!(
            got.err().map(|f| f.code),
            Some(case["code"].as_str().unwrap()),
            "{}",
            case["case"]
        );
    }
}
