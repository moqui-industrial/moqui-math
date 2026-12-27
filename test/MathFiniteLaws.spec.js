/*
 * Audit plan R3 (SemanticFoundations.md §5): the laws of a finite operation, stored and run again from the records
 * alone. test/math/finite_magma.math is loaded with persist; each model is then run from its mathModelId, without the
 * text. By hand (and by enumeration of the 9 pairs and 27 triples): addition modulo 3 is closed, commutative,
 * associative, with z0 its identity and inverses (z0, z2, z1); with z1 ⊕ z1 = z0 associativity fails, first at
 * (z1, z1, z2), positions (2, 2, 3), at 4 triples in all; the left projection is associative and not commutative,
 * with no two-sided identity. The approved table is not touched by the broken one: they are two models.
 * The same Z3 with its carrier permuted, G = (z2, z0, z1) and the table, identity and inverses remapped, is a group,
 * and its broken table fails at the same four triples by member name, (z1, z1, z2), (z1, z2, z2), (z2, z1, z1),
 * (z2, z2, z1), which in its positions are (3, 3, 1), (3, 1, 1), (1, 3, 3), (1, 1, 3). A constant operation on three
 * members is associative and commutative and no group: the positions are derived from the set, never given.
 * The engines are checked value by value in crates/math-engines/tests/finite_laws.rs.
 */
const S = 'moqui.math.MathServices.'

spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const TEXT = ec.resource.getLocationText("component://moqui-math/test/math/finite_magma.math", false)
const yes = v => Number(v) === 1

feature("the laws of three tables, stored and run again from their records", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        const run = id => call(S + "run#MathModel", { mathModelId: id })
        const z3Before = ec.entity.find("moqui.math.Parameter").condition("mathModelId", "z3").useCache(false).count()
        return { z3: run("z3"), broken: run("z3_broken"), projection: run("left_projection"), z3Before,
            permuted: run("z3_permuted"), permutedBroken: run("z3_permuted_broken"), constant: run("constant"),
            z3After: ec.entity.find("moqui.math.Parameter").condition("mathModelId", "z3").useCache(false).count(),
            again: run("z3") }
    },
    then({ z3, broken, projection, z3Before, z3After, again, permuted, permutedBroken, constant }) {
        z3.engine == "MmsmFaer"
        yes(z3.results.closed) && yes(z3.results.commutative) && yes(z3.results.associative)
        yes(z3.results.identity) && yes(z3.results.inverses)
        yes(broken.results.closed) && yes(broken.results.commutative)
        !yes(broken.results.associative)
        JSON.stringify(broken.results.counterexamples) == JSON.stringify([[2, 2, 3], [2, 3, 3], [3, 2, 2], [3, 3, 2]])
        yes(projection.results.associative) && !yes(projection.results.commutative)
        !yes(projection.results.some_identity)
        z3Before == z3After
        yes(again.results.associative)
        yes(z3.results.group) && yes(permuted.results.group) && yes(permuted.results.commutative)
        !yes(permutedBroken.results.associative)
        JSON.stringify(permutedBroken.results.counterexamples) == JSON.stringify([[1, 1, 3], [1, 3, 3], [3, 1, 1], [3, 3, 1]])
        yes(constant.results.associative) && yes(constant.results.commutative) && !yes(constant.results.group)
    }
})
