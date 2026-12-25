/*
 * The discovery examples of the Hugging Face plan (docs/HuggingFacePlan.md, G2): test/fixtures/huggingface/
 * MathHuggingFaceExampleData.xml is loaded by the normal loader in this spec only, after the seed's categories, and
 * taken away after, so the seed keeps its own counts. Each case checks what the plan asks: the records it brings,
 * a load twice, a failed load that writes nothing, the other definitions untouched, the query by purpose and that
 * documentation is neither run nor promoted.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
        remove()
    },
    cleanup() {
        remove()
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."
const FILE = "component://moqui-math/test/fixtures/huggingface/MathHuggingFaceExampleData.xml"
const DEFS = ["ExHfBert", "ExHfGpt2", "ExHfSd15", "ExHfSdxl"]
const ENUMS = ["MmCnpHubCard", "MmCnpTrainSource"]

function remove() {
    ec.entity.find("moqui.math.MathModelDefCategoryMember").condition("mathModelDefId", "in", DEFS).deleteAll()
    ec.entity.find("moqui.math.MathModelDefContent").condition("mathModelDefId", "in", DEFS).deleteAll()
    ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", "in", DEFS).deleteAll()
    ec.entity.find("moqui.basic.Enumeration").condition("enumId", "in", ENUMS).deleteAll()
}
const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    const errors = ec.message.hasError() ? ec.message.getErrorsString() : null
    ec.message.clearErrors()
    return errors
}
const counts = () => ({
    defs: ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", "in", DEFS).useCache(false).count(),
    contents: ec.entity.find("moqui.math.MathModelDefContent").condition("mathModelDefId", "in", DEFS).useCache(false).count(),
    members: ec.entity.find("moqui.math.MathModelDefCategoryMember").condition("mathModelDefId", "in", DEFS).useCache(false).count(),
    enums: ec.entity.find("moqui.basic.Enumeration").condition("enumId", "in", ENUMS).useCache(false).count()
})
// the other definitions, as a text to compare
const others = () => ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", "not-in", DEFS)
    .orderBy("mathModelDefId").useCache(false).list().map(d => [d.mathModelDefId, d.modelName, d.releaseStatusId, d.lastUpdatedStamp].join("|")).join("\n")

feature("the examples load with the normal loader, twice to the same records, and leave the other definitions as they are", {
    when() {
        const listed = ec.entity.makeDataLoader().location(FILE).list()
        // no id of the file is in the database before it is loaded
        const collisions = listed.filter(v => {
            const name = v.getEntityName(), pk = v.getPrimaryKeys()
            let find = ec.entity.find(name).useCache(false)
            for (const [k, x] of Object.entries(pk)) find = find.condition(k, x)
            return find.one() != null
        }).length
        const before = others()
        const messages = [], failures = []
        const first = ec.entity.makeDataLoader().location(FILE).load(messages, failures)
        const once = counts()
        const second = ec.entity.makeDataLoader().location(FILE).load([], [])
        const twice = counts()
        const urls = new Set(ec.entity.find("moqui.math.MathModelDefContent").condition("mathModelDefId", "in", DEFS)
            .useCache(false).list().map(c => c.contentLocation))
        const drafts = ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", "in", DEFS)
            .condition("releaseStatusId", "MathModelDraft").useCache(false).count()
        return { listed: listed.length, collisions, first, second, once, twice, failures, urls: urls.size,
            flickr: [...urls].filter(u => u.includes("flickr8k")).length, drafts, same: before == others() }
    },
    then({ listed, collisions, first, second, once, twice, failures, urls, flickr, drafts, same }) {
        listed == 23
        collisions == 0
        failures.length == 0
        first == 23
        second == 23
        once.defs == 4
        once.contents == 8
        once.members == 9
        once.enums == 2
        JSON.stringify(once) == JSON.stringify(twice)
        urls == 7
        flickr == 1
        drafts == 4
        same
    }
})

feature("a load with a link to a definition that is not there writes nothing", {
    when() {
        remove()
        const text = ec.resource.getLocationText(FILE, false).replace("</entity-facade-xml>",
            '<moqui.math.MathModelDefContent mathModelDefContentId="ExHfNopeCard" mathModelDefId="ExHfNope" contentTypeEnumId="MmCntDocs" contentLocation="https://huggingface.co/x"/>\n</entity-facade-xml>')
        const error = failure(() => ec.entity.makeDataLoader().xmlText(text).load([], []))
        return { error, after: counts() }
    },
    then({ error, after }) {
        error != null
        after.defs == 0
        after.contents == 0
        after.members == 0
        after.enums == 0
    }
})

feature("a curator finds the four references by purpose and by category; documentation is neither run nor promoted", {
    when() {
        ec.entity.makeDataLoader().location(FILE).load([], [])
        const cards = ec.entity.find("moqui.math.MathModelDefContent").condition("purposeEnumId", "MmCnpHubCard")
            .useCache(false).list().map(c => c.mathModelDefId).sort().join(",")
        const sources = ec.entity.find("moqui.math.MathModelDefContent").condition("purposeEnumId", "MmCnpTrainSource")
            .useCache(false).count()
        const transformers = ec.entity.find("moqui.math.MathModelDefCategoryMember").condition("mathModelDefCategoryId", "MdcTransformer")
            .condition("mathModelDefId", "in", DEFS).useCache(false).list().map(m => m.mathModelDefId).sort().join(",")
        const vision = ec.entity.find("moqui.math.MathModelDefCategoryMember").condition("mathModelDefCategoryId", "MdcVision")
            .condition("mathModelDefId", "in", DEFS).useCache(false).list().map(m => m.mathModelDefId).sort().join(",")
        const nothingToRun = ec.entity.find("moqui.math.MathModelData").condition("mathModelDefId", "in", DEFS).useCache(false).count()
        login("john.doe")
        const run = failure(() => call(S + "run#MathModel", { mathModelId: "ExHfBert", inputs: {} }))
        const tested = failure(() => call(S + "update#MathModelDefStatus", { mathModelDefId: "ExHfBert", releaseStatusId: "MathModelTested" }))
        const approved = failure(() => call(S + "update#MathModelDefStatus", { mathModelDefId: "ExHfBert", releaseStatusId: "MathModelApproved" }))
        const status = ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", "ExHfBert").useCache(false).one().releaseStatusId
        return { cards, sources, transformers, vision, nothingToRun, run, tested, approved, status }
    },
    then({ cards, sources, transformers, vision, nothingToRun, run, tested, approved, status }) {
        cards == "ExHfBert,ExHfGpt2,ExHfSd15,ExHfSdxl"
        sources == 4
        transformers == "ExHfBert,ExHfGpt2"
        vision == "ExHfSd15,ExHfSdxl"
        nothingToRun == 0
        String(run).includes("E016")
        tested == null
        String(approved).includes("E035")
        String(approved).includes("nothing to compute")
        status == "MathModelTested"
    }
})
