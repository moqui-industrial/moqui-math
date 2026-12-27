/*
 * Audit plan R2 §3.2, item 5 (R021): a MathModelData link has exactly one owner (Language.md 8.6), checked where it is
 * written: through the entity facade and through a seed loaded with its rules on. Both owners, none, or a run's result
 * owned by a definition is E038, and nothing is written; a link of one owner is written.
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

const TEXT = ec.resource.getLocationText("component://moqui-math/test/math/named_axes.math", false)

const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}
const there = (id) => ec.entity.find("moqui.math.MathModelData").condition("mathModelDataId", id).useCache(false).one() != null
const create = (fields) => failure(() => ec.entity.makeValue("moqui.math.MathModelData")
    .setAll(Object.assign({ dataTypeEnumId: "MmdtIndexType", indexEnumTypeId: "NamedAxes_I" }, fields)).create())

feature("a link of two owners, of none, or a result of a definition is E038 and is not written", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        const both = create({ mathModelDataId: "owner_both", mathModelDefId: "NamedAxes", mathModelId: "first_order" })
        const none = create({ mathModelDataId: "owner_none" })
        const run = ec.entity.find("moqui.math.MathModelRun").useCache(false).list()[0]
        const result = create({ mathModelDataId: "owner_result", mathModelDefId: "NamedAxes",
            generatedByRunId: run ? run.mathModelRunId : "no_run" })
        const fine = create({ mathModelDataId: "owner_fine", mathModelDefId: "NamedAxes" })
        const seed = failure(() => ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed">
            <moqui.math.MathModelData mathModelDataId="owner_seed" mathModelDefId="NamedAxes" mathModelId="second_order"
                dataTypeEnumId="MmdtIndexType" indexEnumTypeId="NamedAxes_J"/></entity-facade-xml>`).load())
        const moved = failure(() => ec.entity.find("moqui.math.MathModelData").condition("mathModelDataId", "owner_fine")
            .useCache(false).one().set("mathModelId", "first_order").update())
        const written = ["owner_both", "owner_none", "owner_result", "owner_seed"].filter(there)
        ec.entity.find("moqui.math.MathModelData").condition("mathModelDataId", "owner_fine").deleteAll()
        return { both, none, result, fine, seed, moved, written }
    },
    then({ both, none, result, fine, seed, moved, written }) {
        String(both).includes("E038") && String(both).includes("both mathModelDefId NamedAxes and mathModelId first_order")
        String(none).includes("E038") && String(none).includes("neither mathModelDefId nor mathModelId")
        String(result).includes("E038") && String(result).includes("a result belongs to a model")
        fine == null
        String(seed).includes("E038")
        String(moved).includes("E038")
        written.length == 0
    }
})

feature("the links a stored text writes have one owner each, and a run writes its results", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        const run = call(S + "run#MathModel", { mathModelId: "first_order" })
        const bad = ec.entity.find("moqui.math.MathModelData").useCache(false).list()
            .filter((d) => (d.mathModelDefId != null) == (d.mathModelId != null)
                || (d.generatedByRunId != null && d.mathModelId == null))
        return { run, bad: bad.length }
    },
    then({ run, bad }) {
        run.results.P != null
        bad == 0
    }
})
