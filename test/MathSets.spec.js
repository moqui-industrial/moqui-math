/*
 * Finite sets and quantifiers (Language.md 8.18, B1): the empty set is declared, not missing; ∀, ∃, ∃! over sets are
 * stored as records and run again from the model id alone, without the text.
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

function failure(fn) {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}

const load = t => call(S + "load#Math", { text: t, persist: true, replace: true })
const one = (entity, field, id) => ec.entity.find(entity).condition(field, id).useCache(false).one()
const count = (entity, field, id) => ec.entity.find(entity).condition(field, id).useCache(false).count()

// by hand: A = {1, 2, 3, 4}, B = {3, 4, 5}, C = {1, 2}, E = ∅
const LAWS = [
    "definition SetLaws : LinearAlgebra",
    "  let A = {1, 2, 3, 4}",
    "  let B = {3, 4, 5}",
    "  let C = {1, 2}",
    "  let E = ∅",
    "  allPositive ≔ ∀ x ∈ A: x > 0",
    "  oneBig ≔ ∃! x ∈ A: x > 2",
    "  someOut ≔ ∃ x ∈ A: x ∉ B",
    "  pairs ≔ ∀ x ∈ A: ∃ y ∈ A: x + y = 5",
    "  emptyAll ≔ ∀ x ∈ E: 1 / x > 0",
    "  emptySome ≔ ∃ x ∈ E: x > 0",
    "  harmonic ≔ Σ_{x ∈ C} 1 / x",
    "  common ≔ Σ_{x ∈ A} 𝟙(x ∈ B)",
    "model set_laws ≔ SetLaws solved by Direct",
    ""
].join("\n")

const EXPECTED = { allPositive: 1, oneBig: 0, someOut: 1, pairs: 1, emptyAll: 1, emptySome: 0, harmonic: 1.5, common: 2 }

const scalar = v => Number(Array.isArray(v) ? v[0] : v)

feature("the laws of finite sets are stored and give the values of the paper when run again from the model id", {
    when() {
        login("john.doe")
        load(LAWS)
        // the text is not read again: the run is by id, on the records in the database
        const run = call(S + "run#MathModel", { mathModelId: "set_laws", outputs: Object.keys(EXPECTED) })
        const got = Object.fromEntries(Object.keys(EXPECTED).map(k => [k, scalar(run.results[k])]))
        // ∅: groups of the set's type, no member; the member values of ∅, an array with an axis of size 0
        const group = ec.entity.find("moqui.basic.Enumeration").condition("enumTypeId", "EnumGroup")
            .condition("relatedEnumTypeId", "SetLaws_E").useCache(false).list()
        // the definition's group (declared, no member) and the model's own group of E, empty too
        const members = Array.from({ length: group.size() }, (_, i) => count("moqui.basic.EnumGroupMember", "enumGroupEnumId", group.get(i).enumId))
        const axis = one("moqui.math.TensorAxis", "tensorId", "SetLaws_iotau27e8Eu27e9")
        const law = one("moqui.math.Transformation", "transformationId", "SetLaws_emptySome")
        return { got, groups: group.size(), members, size: axis ? axis.axisSize : null, law }
    },
    then({ got, groups, members, size, law }) {
        JSON.stringify(got) == JSON.stringify(EXPECTED)
        groups == 2
        members.join(",") == "0,0"
        size == 0
        // ∃ is an `any` along the axis of the variable, read from the records without the text
        law.transformationTypeEnumId == "TtTensorAny"
    }
})

const FREE = [
    "definition FreeSet : LinearAlgebra",
    "  let J be a set",
    "  let v ∈ ℝ^J",
    "  s ≔ Σ_{j ∈ J} v_j",
    "  p ≔ ∀ j ∈ J: v_j > 0",
    "  q ≔ ∃ j ∈ J: v_j > 0",
    "model free_set ≔ FreeSet solved by Direct",
    ""
].join("\n")

feature("a set given empty is a valid binding and a set not given is an error", {
    when() {
        login("john.doe")
        load(FREE)
        const run = given => call(S + "run#MathModel", { mathModelId: "free_set", inputs: given, outputs: ["s", "p", "q"] }).results
        const empty = run({ J: [], v: [] })
        const two = run({ J: ["a", "b"], v: [2, -1] })
        const missing = failure(() => run({ v: [] }))
        return { empty: ["s", "p", "q"].map(k => scalar(empty[k])), two: ["s", "p", "q"].map(k => scalar(two[k])), missing }
    },
    then({ empty, two, missing }) {
        // over ∅: the sum is 0, ∀ true, ∃ false
        empty.join(",") == "0,1,0"
        two.join(",") == "1,0,1"
        missing != null && missing.includes("E001")
    }
})

feature("a model whose set is ∅ in its where runs from its id with the values over the empty set", {
    when() {
        login("john.doe")
        load(FREE.replace("solved by Direct", "solved by Direct\n  where J = ∅"))
        const results = call(S + "run#MathModel", { mathModelId: "free_set", inputs: { v: [] }, outputs: ["s", "p", "q"] }).results
        return { values: ["s", "p", "q"].map(k => scalar(results[k])) }
    },
    then({ values }) {
        values.join(",") == "0,1,0"
    }
})

// B2: sets made of sets. P, Q, R fixed by the text; S and T computed by the run from v (Language.md 8.18)
const SUBSETS = [
    "definition Subsets : LinearAlgebra",
    "  let A = {1, 2, 3, 4, 5, 6}",
    "  let J be a set",
    "  let v ∈ ℝ^J",
    "  P ≔ {x ∈ A | x mod 2 = 0}",
    "  Q ≔ {x ∈ A | x > 3}",
    "  R ≔ P ∩ Q",
    "  n ≔ |R|",
    "  S ≔ {j ∈ J | v_j > 0}",
    "  T ≔ {j ∈ S | v_j < 3}",
    "  y ≔ Σ_{j ∈ S} 1 / v_j",
    "  m ≔ |T|",
    "  inside ≔ T ⊆ S",
    "model subsets ≔ Subsets solved by Direct",
    ""
].join("\n")

feature("subsets are stored as characteristic functions and run again from the model id with other members", {
    when() {
        login("john.doe")
        const groupsBefore = ec.entity.find("moqui.basic.Enumeration").condition("enumTypeId", "EnumGroup").useCache(false).count()
        load(SUBSETS)
        const groupsLoaded = ec.entity.find("moqui.basic.Enumeration").condition("enumTypeId", "EnumGroup").useCache(false).count()
        const outputs = ["n", "y", "m", "inside", "S"]
        const run = given => call(S + "run#MathModel", { mathModelId: "subsets", inputs: given, outputs }).results
        const first = run({ J: ["a", "b", "c", "d", "e"], v: [-2, 0, 1, 2, 4] })
        const second = run({ J: ["p", "q"], v: [-1, -3] })
        const groupsRun = ec.entity.find("moqui.basic.Enumeration").condition("enumTypeId", "EnumGroup").useCache(false).count()
        const marked = ["Subsets_P", "Subsets_R", "Subsets_S", "Subsets_T"].map(id => {
            const t = one("moqui.math.Tensor", "tensorId", id)
            return t ? `${t.purposeEnumId}/${t.dataTypeEnumId}` : "none"
        })
        return {
            first: ["n", "y", "m", "inside"].map(k => scalar(first[k])),
            members: Array.from(first.S).map(Number),
            second: ["n", "y", "m", "inside"].map(k => scalar(second[k])),
            runsAdd: groupsRun - groupsLoaded,
            loaded: groupsLoaded - groupsBefore,
            marked
        }
    },
    then({ first, members, second, runsAdd, marked }) {
        // R = {4, 6}; S = {c, d, e} (v = 1, 2, 4): y = 1 + 1/2 + 1/4; T = {c, d}
        first.join(",") == "2,1.75,2,1"
        members.join(",") == "0,0,1,1,1"
        // the other run: S empty, no 1/v of a non-member
        second.join(",") == "2,0,0,1"
        // a run makes no Enumeration of its subsets (B245)
        runsAdd == 0
        marked.every(m => m == "TpSubset/DtBool")
    }
})
