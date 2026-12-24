/*
 * Definitions made of definitions (Language.md 11.9): the rules of a MathModelDefComposition, the bill of a definition
 * and where it is used.
 */

const PATTERN = "MmtDesignPattern"
// The statuses of a released definition, whose links do not change (Language.md 11.3, 11.9 rule 5)
const RELEASED = ["MathModelApproved", "MathModelProduction", "MathModelDeprecated", "MathModelRetired"]
const COMPONENT = "MdctComponent"
const IMPLEMENTS = "MdctImplements"

// An E035 error, its message localized with the values of its ${names}.
function refuse(template, values) {
    let text = ec.l10n.localize(template)
    for (const [name, value] of Object.entries(values)) text = text.split("${" + name + "}").join(String(value))
    return new Error("E035 " + text)
}

function millis(ts) {
    if (ts == null) return null
    if (typeof ts === "number") return ts
    if (typeof ts === "string") {
        const s = ts.trim()
        if (!s) return null
        if (/^-?\d+(\.\d+)?$/.test(s)) return Number(s)
        const iso = s.includes("T") ? s : s.replace(" ", "T")
        const parsed = Date.parse(iso.endsWith("Z") || /[+-]\d\d:\d\d$/.test(iso) ? iso : iso + "Z")
        if (Number.isFinite(parsed)) return parsed
    }
    return Number(ec.user.timestampMillis(ts))
}

// Whether a link holds at `now`.
function holds(link, now) {
    const from = millis(link.fromDate), thru = millis(link.thruDate)
    return (from == null || from <= now) && (thru == null || thru > now)
}

function definition(id) {
    return ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", id).useCache(false).one()
}

// The times a link holds, [from, thru) in milliseconds; an open end is infinite.
function span(link) {
    const from = millis(link.fromDate), thru = millis(link.thruDate)
    return [from == null ? -Infinity : from, thru == null ? Infinity : thru]
}

// The common part of two spans, or null when they never hold at the same time.
function meet(a, b) {
    const lo = Math.max(a[0], b[0]), hi = Math.min(a[1], b[1])
    return lo < hi ? [lo, hi] : null
}

// Every link from a definition (`field` mathModelDefId) or to it, whenever it holds.
function allLinks(field, id, type) {
    let find = ec.entity.find("moqui.math.MathModelDefComposition").condition(field, id)
    if (type) find = find.condition("compositionTypeEnumId", type)
    return find.orderBy("sequenceNum,mathModelDefCompositionId").useCache(false).list()
}

// The links that hold now, from a definition (`field` mathModelDefId) or to it (`field` toMathModelDefId).
function links(field, id, now, type) {
    let find = ec.entity.find("moqui.math.MathModelDefComposition").condition(field, id)
    if (type) find = find.condition("compositionTypeEnumId", type)
    return find.orderBy("sequenceNum,mathModelDefCompositionId").useCache(false).list().filter(l => holds(l, now))
}

// The path of components from `from` that comes back to `to` at some time within `within`, or null: each link of the
// path holds over a part of the times all the others hold, the future ones too (Language.md 11.9 rule 3). `skip` is
// the link being rewritten, whose old times do not count.
function pathBack(from, to, within, skip) {
    function walk(id, path, times, onPath) {
        if (id === to) return path
        if (onPath.has(id)) return null
        for (const l of allLinks("mathModelDefId", id, COMPONENT)) {
            if (l.mathModelDefCompositionId === skip) continue
            const common = meet(times, span(l))
            if (!common) continue
            const found = walk(l.toMathModelDefId, path.concat([l.toMathModelDefId]), common, new Set([...onPath, id]))
            if (found) return found
        }
        return null
    }
    return walk(from, [from], within, new Set())
}

function store(p) {
    const now = millis(ec.user.nowTimestamp)
    const type = p.compositionTypeEnumId
    const types = ec.entity.find("moqui.basic.Enumeration").condition("enumTypeId", "MathModelDefCompositionType")
        .useCache(false).list().map(e => e.enumId)
    if (!types.includes(type))
        throw refuse("${type} is not a type of MathModelDefComposition", {type})
    const from = definition(p.mathModelDefId), to = definition(p.toMathModelDefId)
    for (const [id, def] of [[p.mathModelDefId, from], [p.toMathModelDefId, to]])
        if (!def) throw refuse("the definition ${definition} is not there", {definition: id})
    const existing = p.mathModelDefCompositionId ? ec.entity.find("moqui.math.MathModelDefComposition")
        .condition("mathModelDefCompositionId", p.mathModelDefCompositionId).useCache(false).one() : null
    for (const owner of [from, existing ? definition(existing.mathModelDefId) : null])
        if (owner && RELEASED.includes(owner.releaseStatusId))
            throw refuse("the definition ${definition} is released (${status}): its links do not change; write a new definition with another name and link it with MdctReplacement",
                {definition: owner.mathModelDefId, status: owner.releaseStatusId})
    if (p.mathModelDefId === p.toMathModelDefId)
        throw refuse("the definition ${definition} cannot be linked to itself", {definition: p.mathModelDefId})
    const pattern = d => d.modelTypeEnumId === PATTERN
    if (type === IMPLEMENTS && !pattern(to))
        throw refuse("${definition} is not a design pattern: only a pattern is implemented", {definition: to.mathModelDefId})
    if (type !== IMPLEMENTS && pattern(to))
        throw refuse("the design pattern ${definition} is only the target of MdctImplements", {definition: to.mathModelDefId})
    if (type === IMPLEMENTS && pattern(from))
        throw refuse("the design pattern ${definition} does not implement another pattern", {definition: from.mathModelDefId})
    if (type === COMPONENT) {
        // the times the new link holds: from its fromDate (now when left out, or the one it keeps) to its thruDate
        const fromDate = p.fromDate || existing?.fromDate
        const times = [fromDate ? millis(fromDate) : now, p.thruDate ? millis(p.thruDate) : Infinity]
        if (!(times[0] < times[1]))
            throw refuse("the link holds at no time: its thruDate is not after its fromDate", {})
        const back = pathBack(p.toMathModelDefId, p.mathModelDefId, times, p.mathModelDefCompositionId)
        if (back) throw refuse("cycle of definitions: ${path}", {path: [p.mathModelDefId].concat(back).join(" → ")})
        const role = p.occurrenceName || null
        const twice = allLinks("mathModelDefId", p.mathModelDefId, COMPONENT).find(l =>
            (l.occurrenceName || null) === role && l.mathModelDefCompositionId !== p.mathModelDefCompositionId
            && meet(times, span(l)))
        if (twice) throw refuse("the definition ${definition} already has a component in the role ${role}",
            {definition: p.mathModelDefId, role: role ?? "(none)"})
    }
    const row = {
        mathModelDefCompositionId: p.mathModelDefCompositionId ||
            ec.entity.sequencedIdPrimary("moqui.math.MathModelDefComposition", null, null),
        mathModelDefId: p.mathModelDefId, toMathModelDefId: p.toMathModelDefId, compositionTypeEnumId: type,
        occurrenceName: p.occurrenceName || null, sequenceNum: p.sequenceNum ?? null, description: p.description || null,
        thruDate: p.thruDate || null
    }
    if (p.fromDate) row.fromDate = p.fromDate
    ec.entity.makeValue("moqui.math.MathModelDefComposition").setAll(row).createOrUpdate()
    return row.mathModelDefCompositionId
}

// The bill of a definition: each component with its depth, role, path of roles and type, through every level. A cycle
// written by other means than store is refused with its path, not walked without end.
function bill(id, now) {
    const out = []
    function walk(defId, depth, path, defs) {
        for (const l of links("mathModelDefId", defId, now, COMPONENT)) {
            if (defs.includes(l.toMathModelDefId))
                throw refuse("cycle of definitions: ${path}", {path: defs.concat([l.toMathModelDefId]).join(" → ")})
            const role = l.occurrenceName || l.toMathModelDefId
            const at = path.concat([role])
            out.push({mathModelDefCompositionId: l.mathModelDefCompositionId, mathModelDefId: l.toMathModelDefId,
                parentMathModelDefId: defId, occurrenceName: l.occurrenceName || null, depth, path: at.join("/"),
                compositionTypeEnumId: l.compositionTypeEnumId})
            walk(l.toMathModelDefId, depth + 1, at, defs.concat([l.toMathModelDefId]))
        }
    }
    walk(id, 1, [id], [id])
    return out
}

// Where a definition is used: every definition that contains it at any depth, and every one that implements it.
function whereUsed(id, now) {
    const out = [], seen = new Set()
    function walk(defId, depth) {
        for (const l of links("toMathModelDefId", defId, now)) {
            out.push({mathModelDefCompositionId: l.mathModelDefCompositionId, mathModelDefId: l.mathModelDefId,
                toMathModelDefId: defId, depth, occurrenceName: l.occurrenceName || null,
                compositionTypeEnumId: l.compositionTypeEnumId})
            if (l.compositionTypeEnumId === COMPONENT && !seen.has(l.mathModelDefId)) {
                seen.add(l.mathModelDefId)
                walk(l.mathModelDefId, depth + 1)
            }
        }
    }
    walk(id, 1)
    return out
}

function get(p) {
    const hasAsOf = p.asOf != null && String(p.asOf).trim() !== ""
    const now = hasAsOf ? millis(p.asOf) : millis(ec.user.nowTimestamp)
    if (!Number.isFinite(now)) {
        throw refuse("invalid asOf timestamp: ${asOf}", {asOf: p.asOf})
    }
    const id = p.mathModelDefId || p.toMathModelDefId
    if (!id || (p.mathModelDefId && p.toMathModelDefId))
        throw refuse("give mathModelDefId for the bill or toMathModelDefId for where it is used", {})
    if (!definition(id)) throw refuse("the definition ${definition} is not there", {definition: id})
    if (p.toMathModelDefId) return {usedBy: whereUsed(id, now)}
    return {
        components: bill(id, now),
        patterns: links("mathModelDefId", id, now, IMPLEMENTS).map(l => l.toMathModelDefId)
    }
}

;({store, get})
