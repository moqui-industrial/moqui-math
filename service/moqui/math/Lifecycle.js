/*
 * The life of a definition and of its components (Language.md 11.12): a status changes along MathModelStatusFlow, and
 * entering an approval status needs every component of the bill, at every depth, in a release status.
 */

const FLOW = "MathModelStatusFlow"
const COMPONENT = "MdctComponent"

const { millis } = ec.resource.script("component://moqui-math/service/moqui/math/CatalogTime.js")

// An error with its code, its message localized with the values of its ${names}.
function refuse(code, template, values) {
    let text = ec.l10n.localize(template)
    for (const [name, value] of Object.entries(values)) text = text.split("${" + name + "}").join(String(value))
    return new Error(code + " " + text)
}

// The StatusItem ids of a setting of the moqui-math element, comma-separated.
function statuses(name) {
    const raw = ec.factory.getConfValue("moqui-math@" + name)
    return raw == null ? [] : String(raw).split(",").map(s => s.trim()).filter(s => s)
}

function definition(id, lock) {
    return ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", id).useCache(false)
        .forUpdate(lock === true).one()
}

// The components of a definition that have not ended at `now`, those that start later included.
function components(defId, now) {
    return ec.entity.find("moqui.math.MathModelDefComposition").condition("mathModelDefId", defId)
        .condition("compositionTypeEnumId", COMPONENT).orderBy("sequenceNum").orderBy("mathModelDefCompositionId")
        .useCache(false).list().filter(l => { const thru = millis(l.thruDate); return thru == null || thru > now })
}

// Each component of the bill, at every depth, whose status is not in `allowed`: its path and its status. A cycle is
// not walked twice.
function unreleased(id, allowed, now) {
    const out = [], seen = new Set([id])
    function walk(defId, path) {
        for (const l of components(defId, now)) {
            const to = l.toMathModelDefId
            const at = path.concat([l.occurrenceName ? l.occurrenceName + ":" + to : to])
            const def = definition(to)
            const status = def ? def.releaseStatusId || null : null
            if (!allowed.includes(status)) out.push({path: at.join(" → "), status: status ?? "no status"})
            if (!seen.has(to)) { seen.add(to); walk(to, at) }
        }
    }
    walk(id, [id])
    return out
}

function update(p) {
    if (!ec.user.hasPermission("MATH_MODEL_EDIT"))
        throw refuse("E035", "the permission MATH_MODEL_EDIT is needed to change the status of a definition", {})
    const def = definition(p.mathModelDefId, true)
    if (!def) throw refuse("E035", "the definition ${definition} is not there", {definition: p.mathModelDefId})
    const from = def.releaseStatusId || null, to = p.releaseStatusId
    if (from === to) return from
    const transitions = ec.entity.find("moqui.basic.StatusFlowTransition").condition("statusFlowId", FLOW)
        .useCache(false).list()
    const ok = from == null
        ? transitions.some(t => t.statusId === to || t.toStatusId === to)
        : transitions.some(t => t.statusId === from && t.toStatusId === to)
    if (!ok) throw refuse("E035", "the definition ${definition} does not go from ${from} to ${to}: MathModelStatusFlow has no such transition",
        {definition: p.mathModelDefId, from: from ?? "no status", to})
    if (statuses("approval-statuses").includes(to)) {
        const own = ec.entity.find("moqui.math.MathModelData").condition("mathModelDefId", p.mathModelDefId).useCache(false).count()
        if (own === 0) throw refuse("E035", "the definition ${definition} has nothing to compute (no MathModelData of its own): documentation does not promote it to ${to}",
            {definition: p.mathModelDefId, to})
        const missing = unreleased(p.mathModelDefId, statuses("component-release-statuses"), millis(ec.user.nowTimestamp))
        if (missing.length) throw refuse("E035", "the definition ${definition} cannot be ${to}: these components are not released: ${components}",
            {definition: p.mathModelDefId, to, components: missing.map(m => m.path + " (" + m.status + ")").join("; ")})
    }
    def.set("releaseStatusId", to)
    def.update()
    return from
}

;({update})
