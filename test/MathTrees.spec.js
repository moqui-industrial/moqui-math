/*
 * Trees, forests, boosting and k-means (Language.md 8.4) through run#MathModel: a recorded run keeps the table of a tree,
 * and another model predicts with it. The oracle is scikit-learn (test/fixtures/trees/trees.py and boost.py).
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."
const DATA = JSON.parse(ec.resource.getLocationText("component://moqui-math/test/fixtures/trees/trees.json", false))
const BOOST = JSON.parse(ec.resource.getLocationText("component://moqui-math/test/fixtures/trees/boost.json", false))
const named = (prefix, n) => Array.from({ length: n }, (_, i) => prefix + (i + 1))
const N = named("n", DATA.x.length), B = named("b", 4), M = named("m", DATA.z.length), K = ["k1", "k2", "k3"]
const load = (text) => call(S + "load#Math", { persist: true, replace: true, text })
const run = (mathModelId, inputs, outputs) => call(S + "run#MathModel", { mathModelId, inputs, outputs })
const apart = (a, b) => {
    const x = [a].flat(Infinity), y = [b].flat(Infinity)
    return x.length != y.length ? Infinity : Math.max(...x.map((v, i) => Math.abs(v - y[i])))
}

feature("a tree and a forest that a run learnt are stored, and another model predicts with it", {
    when() {
        login("john.doe")
        load("definition TreeLearns : LinearAlgebra, Analysis\n  let N, B be sets\n  let X ∈ ℝ^{N×B}\n  let c ∈ ℤ^N\n" +
            "  T ≔ tree(X, c; depth = 3, min_samples_leaf = 5, min_samples_split = 12)\n  F ≔ forest(X, c; trees = 20)\n" +
            "model tree_learns ≔ TreeLearns\n")
        load("definition TreeSays : LinearAlgebra, Analysis\n  let M, B, R, C, Q be sets\n  let Z ∈ ℝ^{M×B}\n  let T ∈ ℝ^{R×C}\n" +
            "  let F ∈ ℝ^{Q×C}\n  s ≔ predict(T, Z)\n  p ≔ predict_proba(T, Z)\n  f ≔ predict(F, Z)\nmodel tree_says ≔ TreeSays\n")
        const learnt = run("tree_learns", { N, B, X: DATA.x, c: DATA.classes }, ["T", "F"])
        const { T, F } = learnt.results
        const of = (symbol) => ({ mathModelRunId: learnt.mathModelRunId, symbol })
        const said = run("tree_says", { M, B, R: named("r", T.length), Q: named("q", F.shape[0]), C: named("c", T[0].length), Z: DATA.z,
            T: of("T"), F: of("F") }, ["s", "p", "f"]).results
        return { T, F, said, expected: DATA.trees.gini }
    },
    then({ T, F, said, expected }) {
        T.length == expected.nodes.length
        T.every((row) => row.length == 9)
        apart(said.s, expected.predict) == 0
        apart(said.p, expected.proba) < 1e-15
        // a table this long is kept in a file, and read from there
        F.location.endsWith(".npy")
        F.shape[1] == 9
        said.f.filter((v, i) => v == DATA.z_classes[i]).length / said.f.length > 0.6
    }
})

feature("a boosting that a run learnt is stored, and another model gives the probabilities of scikit-learn with it", {
    when() {
        login("john.doe")
        load("definition BoostLearns : LinearAlgebra, Analysis\n  let N, B be sets\n  let X ∈ ℝ^{N×B}\n  let c ∈ ℤ^N\n" +
            "  G ≔ boost(X, c; trees = 20, depth = 3, min_samples_leaf = 5, min_samples_split = 12)\n  w ≔ importance(G, X)\n" +
            "model boost_learns ≔ BoostLearns\n")
        load("definition BoostSays : LinearAlgebra, Analysis\n  let M, B, R, C be sets\n  let Z ∈ ℝ^{M×B}\n  let G ∈ ℝ^{R×C}\n" +
            "  p ≔ predict_proba(G, Z)\nmodel boost_says ≔ BoostSays\n")
        const learnt = run("boost_learns", { N: named("n", BOOST.x.length), B, X: BOOST.x, c: BOOST.binary }, ["G", "w"])
        const { G, w } = learnt.results
        const rows = G.shape ? G.shape[0] : G.length
        const said = run("boost_says", { M: named("m", BOOST.z.length), B, R: named("r", rows), C: named("c", 7), Z: BOOST.z,
            G: { mathModelRunId: learnt.mathModelRunId, symbol: "G" } }, ["p"]).results
        return { w, said }
    },
    then({ w, said }) {
        apart(w, BOOST.boost.binary.importance) < 1e-12
        apart(said.p, BOOST.boost.binary.proba) < 1e-12
    }
})

feature("k-means from given centres is that of scikit-learn, and each row has its cluster", {
    when() {
        login("john.doe")
        const { x, start } = DATA.kmeans
        load("definition Clusters : LinearAlgebra, Analysis\n  let N, B, K be sets\n  let X ∈ ℝ^{N×B}\n  let S ∈ ℝ^{K×B}\n" +
            "  μ ≔ kmeans(X; k = 3, start = S)\n  g ≔ argmin(cdist(X, μ); dim = 2)\n  J ≔ sum(amin(cdist(X, μ); dim = 2)²)\nmodel clusters ≔ Clusters\n")
        return run("clusters", { N: named("n", x.length), B: ["b1", "b2"], K, X: x, S: start }, ["μ", "g", "J"]).results
    },
    then(r) {
        apart(r["μ"], DATA.kmeans.centres) < 1e-12
        apart(r.g, DATA.kmeans.labels) == 0
        Math.abs(r.J - DATA.kmeans.inertia) < 1e-9
    }
})
