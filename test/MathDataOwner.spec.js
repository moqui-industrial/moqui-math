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

feature("in one transaction a link of one owner and a refused one leave nothing; with the entity rules off a link of two owners is written, and its model is refused when read", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT, persist: true, replace: true })
        const make = (fields) => ec.entity.makeValue("moqui.math.MathModelData")
            .setAll(Object.assign({ dataTypeEnumId: "MmdtIndexType", indexEnumTypeId: "NamedAxes_I" }, fields)).create()
        // MathModelData is use="nontransactional", which names a use, not a datasource: its rows go with the transaction
        const together = failure(() => ec.transaction.runRequireNew(10, "a good link and a bad one", () => {
            make({ mathModelDataId: "owner_tx_good", mathModelDefId: "NamedAxes" })
            make({ mathModelDataId: "owner_tx_bad", mathModelDefId: "NamedAxes", mathModelId: "first_order" })
        }))
        const afterRollback = ["owner_tx_good", "owner_tx_bad"].filter(there)
        // the rule runs in the entity rules: code that turns them off is not stopped where it writes
        const wasOff = ec.artifactExecution.disableEntityEca()
        let written
        try {
            make({ mathModelDataId: "owner_off", mathModelDefId: "NamedAxes", mathModelId: "first_order" })
            written = there("owner_off")
        } finally {
            if (!wasOff) ec.artifactExecution.enableEntityEca()
        }
        // the reading of the model is the second guard
        const read = failure(() => call(S + "run#MathModel", { mathModelId: "first_order", outputs: ["P"] }))
        ec.entity.find("moqui.math.MathModelData").condition("mathModelDataId", "owner_off").deleteAll()
        const again = call(S + "run#MathModel", { mathModelId: "first_order", outputs: ["P"] })
        return { together, afterRollback, written, read, again }
    },
    then({ together, afterRollback, written, read, again }) {
        String(together).includes("E038")
        afterRollback.length == 0
        written == true
        String(read).includes("owner_off") && String(read).includes("exactly one owner")
        again.results.P != null
    }
})
