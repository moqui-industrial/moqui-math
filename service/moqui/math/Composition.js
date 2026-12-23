/*
 * Definitions made of definitions (Language.md 11.9): the rules of a MathModelDefComposition, the bill of a definition
 * and where it is used.
 */

const PATTERN = "MmtDesignPattern"
const COMPONENT = "MdctComponent"
const IMPLEMENTS = "MdctImplements"

// An E035 error, its message localized with the values of its ${names}.
function refuse(template, values) {
    let text = ec.l10n.localize(template)
    for (const [name, value] of Object.entries(values)) text = text.split("${" + name + "}").join(String(value))
    return new Error("E035 " + text)
}

function millis(ts) {
    return ts == null ? null : Number(ec.user.timestampMillis(ts))
}

// Whether a link holds at `now`.
function holds(link, now) {
    const from = millis(link.fromDate), thru = millis(link.thruDate)
    return (from == null || from <= now) && (thru == null || thru > now)
}

function definition(id) {
    return ec.entity.find("moqui.math.MathModelDef").condition("mathModelDefId", id).useCache(false).one()
}

// The links that hold now, from a definition (`field` mathModelDefId) or to it (`field` toMathModelDefId).
function links(field, id, now, type) {
    let find = ec.entity.find("moqui.math.MathModelDefComposition").condition(field, id)
    if (type) find = find.condition("compositionTypeEnumId", type)
    return find.orderBy("sequenceNum,mathModelDefCompositionId").useCache(false).list().filter(l => holds(l, now))
}

// The path of components from `from` that comes back to `to`, or null.
function pathBack(from, to, now) {
    const seen = new Set()
    function walk(id, path) {
        if (id === to) return path
        if (seen.has(id)) return null
        seen.add(id)
        for (const l of links("mathModelDefId", id, now, COMPONENT)) {
            const found = walk(l.toMathModelDefId, path.concat([l.toMathModelDefId]))
            if (found) return found
        }
        return null
    }
    return walk(from, [from])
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
        const back = pathBack(p.toMathModelDefId, p.mathModelDefId, now)
        if (back) throw refuse("cycle of definitions: ${path}", {path: [p.mathModelDefId].concat(back).join(" → ")})
        const role = p.occurrenceName || null
        const twice = links("mathModelDefId", p.mathModelDefId, now, COMPONENT).find(l =>
            (l.occurrenceName || null) === role && l.mathModelDefCompositionId !== p.mathModelDefCompositionId)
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

// The bill of a definition: each component with its depth, role, path of roles and type, through every level.
function bill(id, now) {
    const out = []
    function walk(defId, depth, path) {
        for (const l of links("mathModelDefId", defId, now, COMPONENT)) {
            const role = l.occurrenceName || l.toMathModelDefId
            const at = path.concat([role])
            out.push({mathModelDefCompositionId: l.mathModelDefCompositionId, mathModelDefId: l.toMathModelDefId,
                parentMathModelDefId: defId, occurrenceName: l.occurrenceName || null, depth, path: at.join("/"),
                compositionTypeEnumId: l.compositionTypeEnumId})
            walk(l.toMathModelDefId, depth + 1, at)
        }
    }
    walk(id, 1, [id])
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
    const now = millis(ec.user.nowTimestamp)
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
