/*
 * Components taken from the database (Language.md 11.11) and the life of a composite (11.12): the TinyBert and TinyGpt
 * of the orchestrator's proof, written with `uses` only, take the four blocks the database holds, without their
 * texts, and agree with the fixture of Hugging Face 4.57.1 on Candle; a status of a component refuses or warns; a
 * composite is approved only when its components are; a component changed while a text that uses it is written
 * gives the old version whole, the new version whole, or E036.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        reset()
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."
const DIR = "component://moqui-math/crates/math-engines/tests/fixtures/transformers/"
const BLOCKS = ["Tokens", "Norm", "Heads", "Feed"]
const text = (path) => ec.resource.getLocationText(DIR + path, false)
// the models of the proof say `solved by Direct`; here they run on Candle
const model = (name) => text("models/" + name + ".math").replace("solved by Direct", "solved by Candle")
// another version of Norm, with the same inputs and outputs
const NORM_OTHER = text("blocks/Norm.math").replace("γ = g, β = b", "γ = b, β = g")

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
const def = (id) => ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", id).useCache(false).one()
const setStatus = (id, status) => {
    const d = def(id)
    if (d) { d.set("releaseStatusId", status); d.update() }
}
// the blocks in the database with no status, from their own texts, and no copy of those texts to edit
function reset() {
    for (const id of BLOCKS.concat(["TinyBert", "TinyGpt"])) setStatus(id, null)
    for (const b of BLOCKS) call(S + "load#Math", { text: text("blocks/" + b + ".math"), persist: true, replace: true })
    const sources = ec.factory.getConfValue("moqui-math@definition-sources")
    for (const b of BLOCKS) {
        const ref = ec.resource.getLocationReference(sources + b + ".math")
        if (ref.exists) ref.delete()
    }
}

// the fixture names `n1g` what the text names `n1.g`
function dotted(name, key) {
    const occurrences = []
    for (const m of model(name).matchAll(/uses \w+ as ([\w, ]+)/g)) occurrences.push(...m[1].split(",").map(s => s.trim()))
    occurrences.sort((a, b) => b.length - a.length)
    const o = occurrences.find(o => key.startsWith(o) && key.length > o.length)
    return o ? o + "." + key.slice(o.length) : key
}
const flat = (v) => JSON.stringify(v).replace(/[\[\]]/g, "").split(",").map(Number)
function largest(got, want) {
    const g = flat(got), w = flat(want)
    if (g.length !== w.length || !g.every(Number.isFinite)) return Infinity
    return g.reduce((m, v, i) => Math.max(m, Math.abs(v - w[i])), 0)
}

function runFromDatabase(name) {
    const fixture = JSON.parse(text("fixtures/" + name + ".json"))
    const inputs = {}
    for (const [k, v] of Object.entries(fixture.inputs)) inputs[dotted(name, k)] = v
    const outputs = Object.keys(fixture.expected).map(k => dotted(name, k))
    const id = name.toLowerCase()
    const runs = () => ec.entity.find("moqui.math.MathModelRun").condition("mathModelId", id).useCache(false).count()
    const before = runs()
    const r = call(S + "run#MathModel", { text: model(name), persist: true, replace: true, inputs, outputs })
    let worst = 0
    for (const [k, want] of Object.entries(fixture.expected)) worst = Math.max(worst, largest(r.results[dotted(name, k)], want))
    const bill = ec.entity.find("moqui.math.MathModelDefComposition").condition("mathModelDefId", name).useCache(false).list()
    return { r, worst, runs: runs() - before, bill: bill.length, targets: [...new Set(bill.map(l => l.toMathModelDefId))].sort().join(",") }
}

feature("TinyBert and TinyGpt with `uses` only take the four blocks of the database and agree with Hugging Face on Candle", {
    when() {
        login("john.doe")
        reset()
        const bert = runFromDatabase("TinyBert"), gpt = runFromDatabase("TinyGpt")
        const usedBy = call(S + "get#MathModelDefComposition", { toMathModelDefId: "Norm" }).usedBy.map(u => u.mathModelDefId)
        const models = ec.entity.find("moqui.math.MathModel").condition("mathModelId", "in", ["tinybert", "tinygpt"]).useCache(false).count()
        return { bert, gpt, usedBy, models }
    },
    then({ bert, gpt, usedBy, models }) {
        bert.r.engine == "MmsmCandle"
        bert.worst <= 1e-10
        gpt.worst <= 1e-10
        bert.runs == 1
        gpt.runs == 1
        models == 2
        bert.bill == 10
        gpt.bill == 10
        bert.targets == "Feed,Heads,Norm,Tokens"
        gpt.targets == "Feed,Heads,Norm,Tokens"
        usedBy.includes("TinyBert")
        usedBy.includes("TinyGpt")
    }
})

feature("a component missing or in a refused status is M039 and nothing is written; one deprecated is taken with W039", {
    when() {
        login("john.doe")
        reset()
        ec.entity.find("moqui.math.MathModelDefComposition").condition("mathModelDefId", "TinyGptX").deleteAll()
        const missing = failure(() => call(S + "load#Math", {
            text: model("TinyGpt").replace(/TinyGpt/g, "TinyGptX").replace(/tinygpt/g, "tinygptx").replace("uses Feed as f1", "uses Fed as f1"),
            persist: true }))
        setStatus("Norm", "MathModelCancelled")
        const cancelled = failure(() => call(S + "load#Math", {
            text: model("TinyGpt").replace(/TinyGpt/g, "TinyGptX").replace(/tinygpt/g, "tinygptx"), persist: true }))
        setStatus("Norm", "MathModelDeprecated")
        const deprecated = call(S + "check#Math", { text: model("TinyBert") })
        setStatus("Norm", null)
        return { missing, cancelled, deprecated, written: def("TinyGptX") }
    },
    then({ missing, cancelled, deprecated, written }) {
        String(missing).includes("M039")
        String(missing).includes("Fed")
        String(cancelled).includes("M039")
        String(cancelled).includes("MathModelCancelled")
        deprecated.valid == true
        deprecated.diagnostics.length == 1
        JSON.stringify(deprecated.diagnostics).includes("W039")
        written == null
    }
})

feature("a composite is approved only when every component of its bill is released; a status moves only along the flow", {
    when() {
        login("john.doe")
        reset()
        call(S + "load#Math", { text: model("TinyBert"), persist: true, replace: true })
        const status = (id, releaseStatusId) => failure(() => call(S + "update#MathModelDefStatus", { mathModelDefId: id, releaseStatusId }))
        setStatus("TinyBert", "MathModelDraft")
        for (const b of BLOCKS) setStatus(b, "MathModelDraft")
        const skip = status("TinyBert", "MathModelProduction")
        const tested = status("TinyBert", "MathModelTested")
        const early = status("TinyBert", "MathModelApproved")
        const direct = status("TinyBert", "MathModelProduction")
        for (const b of BLOCKS) { status(b, "MathModelTested"); status(b, "MathModelApproved") }
        const approved = status("TinyBert", "MathModelApproved")
        const after = def("TinyBert").releaseStatusId
        return { skip, tested, early, direct, approved, after }
    },
    then({ skip, tested, early, direct, approved, after }) {
        String(skip).includes("E035")
        tested == null
        String(early).includes("E035")
        String(early).includes("init:Norm (MathModelDraft)")
        String(direct).includes("E035")
        approved == null
        after == "MathModelApproved"
    }
})

feature("a component replaced while a text that uses it is written: the old version whole, the new whole, or E036", {
    when() {
        login("john.doe")
        reset()
        const canonical = () => call(S + "load#Math", { text: model("TinyBert") }).canonical
        // what read#MathModel gives back after each version alone: the closure of tinybert, without the records of the
        // components the text read (compositions are not in a closure, Language.md 11.2)
        const storedAfter = () => {
            call(S + "load#Math", { text: model("TinyBert"), persist: true, replace: true })
            return call(S + "read#MathModel", { mathModelId: "tinybert" }).canonical
        }
        const old = canonical()
        const oldStored = storedAfter()
        call(S + "load#Math", { text: NORM_OTHER, persist: true, replace: true })
        const other = canonical()
        const otherStored = storedAfter()
        call(S + "load#Math", { text: text("blocks/Norm.math"), persist: true, replace: true })
        const outcomes = parallel(2, (n, a) => {
            login("john.doe")
            ec.artifactExecution.disableAuthz()
            try {
                const out = ec.service.sync().name("moqui.math.MathServices.load#Math")
                    .parameters(n === 0 ? { text: a.norm, persist: true, replace: true } : { text: a.bert, persist: true, replace: true }).call()
                const error = ec.message.hasError() ? ec.message.getErrorsString() : null
                return error ? { error } : { canonical: n === 0 ? null : out.canonical }
            } catch (e) {
                return { error: String(e) + ec.message.getErrorsString() }
            } finally {
                ec.message.clearErrors()
            }
        }, { norm: NORM_OTHER, bert: model("TinyBert") }, { transaction: false })
        const stored = outcomes[1].canonical ? call(S + "read#MathModel", { mathModelId: "tinybert" }).canonical : null
        return { old, other, oldStored, otherStored, outcomes, stored }
    },
    then({ old, other, oldStored, otherStored, outcomes, stored }) {
        old != other
        oldStored != otherStored
        outcomes[0].error == null
        outcomes[1].error == null ? (outcomes[1].canonical == old || outcomes[1].canonical == other) : String(outcomes[1].error).includes("E036")
        // what was stored is the closure of the same version the write answered with, whole
        outcomes[1].error == null ? stored == (outcomes[1].canonical == old ? oldStored : otherStored) : true
    }
})
