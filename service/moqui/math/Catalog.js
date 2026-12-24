/*
 * Navigable catalog of MathModelDef records (categories, DAG rollups, memberships).
 * Enforces [fromDate, thruDate) temporal semantics, axis-level locking for concurrency,
 * temporal cycle detection (including future intervals and diamonds), and server-side authz.
 * Membership never confers model type, execution semantics, roles, or permissions.
 */

const CATEGORY_TYPE_ENUM_TYPE = "MathModelDefCategoryType"
const PATTERN_TYPE = "MmtDesignPattern"
const IMPLEMENTS_TYPE = "MdctImplements"
const PERM_VIEW = "MATH_CATALOG_VIEW"
const PERM_EDIT = "MATH_CATALOG_EDIT"

const E_INPUT = "E040"
const E_RULE = "E041"
const E_CYCLE = "E042"
const E_LIMIT = "E043"

function catalogError(code, template, values) {
    let text = ec.l10n.localize(template)
    if (values) {
        for (const [k, v] of Object.entries(values)) {
            text = text.split("${" + k + "}").join(String(v))
        }
    }
    return new Error(code + " " + text)
}

function confInt(name) {
    const key = "moqui-math@" + name
    const raw = ec.factory.getConfValue(key)
    if (raw == null || String(raw).trim() === "") {
        throw catalogError(E_INPUT, "Missing required configuration ${key} in MoquiConf.xml", { key })
    }
    const n = Number(raw)
    if (!Number.isFinite(n) || n <= 0 || Math.floor(n) !== n) {
        throw catalogError(E_INPUT, "Configuration ${key} must be a positive integer, got ${raw}", { key, raw })
    }
    return n
}

function limits() {
    return {
        pageSize: confInt("catalog-page-size"),
        maxPageSize: confInt("catalog-max-page-size"),
        maxNodes: confInt("catalog-max-nodes"),
        maxPaths: confInt("catalog-max-paths"),
        maxDepth: confInt("catalog-max-depth")
    }
}

function requirePerm(perm) {
    if (!ec.user.hasPermission(perm)) {
        throw catalogError(E_INPUT, "Missing permission ${perm} for math catalog operation", { perm })
    }
}

const { millis } = ec.resource.script("component://moqui-math/service/moqui/math/CatalogTime.js")

function span(row) {
    const from = millis(row.fromDate)
    const thru = millis(row.thruDate)
    return [from == null ? -Infinity : from, thru == null ? Infinity : thru]
}

function isValidSpan(sp) {
    return Number.isFinite(sp[0]) && sp[0] < sp[1]
}

function meet(a, b) {
    const lo = Math.max(a[0], b[0])
    const hi = Math.min(a[1], b[1])
    return lo < hi ? [lo, hi] : null
}

function covers(outer, inner) {
    return outer[0] <= inner[0] && outer[1] >= inner[1]
}

function activeAt(row, asOfMs) {
    const sp = span(row)
    return sp[0] <= asOfMs && asOfMs < sp[1]
}

function fmtSpan(sp) {
    const lo = Number.isFinite(sp[0]) ? new Date(sp[0]).toISOString() : "-inf"
    const hi = Number.isFinite(sp[1]) ? new Date(sp[1]).toISOString() : "+inf"
    return "[" + lo + ", " + hi + ")"
}

function resolveAsOf(val) {
    if (val != null && String(val).trim() !== "") {
        const ms = millis(val)
        if (!Number.isFinite(ms)) {
            throw catalogError(E_INPUT, "Invalid asOf timestamp: ${val}", { val })
        }
        return ms
    }
    return millis(ec.user.nowTimestamp)
}

// Convert epoch ms back to a full-precision Timestamp (milliseconds preserved, no truncation to seconds).
function asOfTimestamp(asOfMs) {
    return new Date(asOfMs).toISOString()
}

// Apply [fromDate, thruDate) temporal validity to a MathModelDef EntityFind query.
function applyDefValidity(find, asOfTs) {
    const ef = ec.entity.conditionFactory
    return find
        .condition(ef.makeCondition([
            ef.makeCondition("fromDate", "equals", null),
            ef.makeCondition("fromDate", "less-equals", asOfTs)
        ], "or"))
        .condition(ef.makeCondition([
            ef.makeCondition("thruDate", "equals", null),
            ef.makeCondition("thruDate", "greater", asOfTs)
        ], "or"))
}

function getCategory(id) {
    return ec.entity.find("moqui.math.MathModelDefCategory")
        .condition("mathModelDefCategoryId", id).useCache(false).one()
}

function getDef(id) {
    return ec.entity.find("moqui.math.MathModelDef")
        .condition("mathModelDefId", id).useCache(false).one()
}

function getValidAxisEnum(typeId) {
    if (!typeId || String(typeId).trim() === "") return null
    return ec.entity.find("moqui.basic.Enumeration")
        .condition("enumId", String(typeId).trim())
        .condition("enumTypeId", CATEGORY_TYPE_ENUM_TYPE)
        .useCache(false).one()
}

// Serialize concurrent mutations on the same classification axis via a DB row lock
// on the axis Enumeration record (prevents disjoint-edge cycles in C18/C19).
function lockAxis(typeId) {
    const row = ec.entity.find("moqui.basic.Enumeration")
        .condition("enumId", typeId)
        .condition("enumTypeId", CATEGORY_TYPE_ENUM_TYPE)
        .forUpdate(true)
        .useCache(false)
        .one()
    if (!row) {
        throw catalogError(E_RULE, "${typeId} is not a MathModelDefCategoryType enumeration", { typeId })
    }
    return row
}

function compareCategories(a, b) {
    const sa = a.sequenceNum == null ? Infinity : Number(a.sequenceNum)
    const sb = b.sequenceNum == null ? Infinity : Number(b.sequenceNum)
    if (sa !== sb) return sa - sb
    const na = String(a.categoryName || "")
    const nb = String(b.categoryName || "")
    if (na !== nb) return na < nb ? -1 : 1
    const ia = String(a.mathModelDefCategoryId || "")
    const ib = String(b.mathModelDefCategoryId || "")
    return ia < ib ? -1 : (ia > ib ? 1 : 0)
}

function compareDefs(a, b) {
    const na = String(a.modelName || "")
    const nb = String(b.modelName || "")
    if (na !== nb) return na < nb ? -1 : 1
    const ia = String(a.mathModelDefId || "")
    const ib = String(b.mathModelDefId || "")
    return ia < ib ? -1 : (ia > ib ? 1 : 0)
}

// Load all rollup edges for an axis (optionally filtered by activeAt).
function loadAxisRollups(typeId) {
    const cats = ec.entity.find("moqui.math.MathModelDefCategory")
        .condition("categoryTypeEnumId", typeId).useCache(false).list()
    const catMap = {}
    const catIds = []
    for (const c of cats) {
        catMap[c.mathModelDefCategoryId] = c
        catIds.push(c.mathModelDefCategoryId)
    }
    if (catIds.length === 0) return { catMap, childrenOf: {}, parentsOf: {}, edges: [] }
    const edges = ec.entity.find("moqui.math.MathModelDefCategoryRollup")
        .condition("parentCategoryId", "in", catIds).useCache(false).list()
    const childrenOf = {}
    const parentsOf = {}
    for (const e of edges) {
        if (!childrenOf[e.parentCategoryId]) childrenOf[e.parentCategoryId] = []
        childrenOf[e.parentCategoryId].push(e)
        if (!parentsOf[e.mathModelDefCategoryId]) parentsOf[e.mathModelDefCategoryId] = []
        parentsOf[e.mathModelDefCategoryId].push(e)
    }
    return { catMap, childrenOf, parentsOf, edges }
}

// Temporal cycle search: starting at `startId` (the proposed child), follow outgoing edges
// toward children propagating interval intersection. Prune only when the node has already been
// explored with a covering interval (never with a plain global visited set, which could miss a
// cycle reachable over a different future interval — C06, C08).
function findTemporalCycle(childrenOf, startId, targetId, proposedSpan, skipRollupId) {
    const explored = {} // nodeId -> Array<[lo, hi]>
    function isCovered(nodeId, sp) {
        const list = explored[nodeId]
        if (!list) return false
        return list.some(prev => covers(prev, sp))
    }
    function markExplored(nodeId, sp) {
        if (!explored[nodeId]) explored[nodeId] = []
        explored[nodeId].push(sp)
    }
    function walk(nodeId, sp, path, onPath) {
        if (nodeId === targetId) return { path, span: sp }
        if (onPath.has(nodeId)) return null
        if (isCovered(nodeId, sp)) return null
        markExplored(nodeId, sp)
        const nextOnPath = new Set(onPath)
        nextOnPath.add(nodeId)
        for (const edge of (childrenOf[nodeId] || [])) {
            if (skipRollupId && edge.mathModelDefCategoryRollupId === skipRollupId) continue
            const common = meet(sp, span(edge))
            if (!common) continue
            const found = walk(edge.mathModelDefCategoryId, common, path.concat([edge.mathModelDefCategoryId]), nextOnPath)
            if (found) return found
        }
        return null
    }
    return walk(startId, proposedSpan, [startId], new Set())
}

// ===== Mutation Services (Phase C) =====

function storeCategory(p) {
    requirePerm(PERM_EDIT)
    const id = p.mathModelDefCategoryId ? String(p.mathModelDefCategoryId).trim() : null
    const name = p.categoryName != null ? String(p.categoryName).trim() : ""
    if (!name) {
        throw catalogError(E_INPUT, "categoryName must not be empty", {})
    }
    const existing = id ? getCategory(id) : null
    if (existing) {
        if (p.categoryTypeEnumId && p.categoryTypeEnumId !== existing.categoryTypeEnumId) {
            throw catalogError(E_RULE, "Category ${id} type cannot be changed after creation", { id })
        }
        const upd = {
            mathModelDefCategoryId: id,
            categoryName: name,
            description: p.description !== undefined ? p.description : existing.description,
            pseudoId: p.pseudoId != null && String(p.pseudoId).trim() !== "" ? String(p.pseudoId).trim() : existing.pseudoId
        }
        ec.entity.makeValue("moqui.math.MathModelDefCategory").setAll(upd).update()
        return { mathModelDefCategoryId: id }
    }
    const typeId = p.categoryTypeEnumId ? String(p.categoryTypeEnumId).trim() : ""
    if (!getValidAxisEnum(typeId)) {
        throw catalogError(E_RULE, "${typeId} is not a MathModelDefCategoryType enumeration", { typeId })
    }
    const newId = id || ec.entity.sequencedIdPrimary("moqui.math.MathModelDefCategory", null, null)
    const pseudoId = p.pseudoId != null && String(p.pseudoId).trim() !== "" ? String(p.pseudoId).trim() : newId
    ec.entity.makeValue("moqui.math.MathModelDefCategory").setAll({
        mathModelDefCategoryId: newId,
        pseudoId: pseudoId,
        categoryTypeEnumId: typeId,
        categoryName: name,
        description: p.description || null
    }).create()
    return { mathModelDefCategoryId: newId }
}

function storeRollup(p) {
    requirePerm(PERM_EDIT)
    const parentId = p.parentCategoryId ? String(p.parentCategoryId).trim() : ""
    const childId = p.mathModelDefCategoryId ? String(p.mathModelDefCategoryId).trim() : ""
    if (!parentId || !childId) {
        throw catalogError(E_INPUT, "parentCategoryId and mathModelDefCategoryId are required", {})
    }
    if (parentId === childId) {
        throw catalogError(E_RULE, "A category cannot be its own parent: ${id}", { id: parentId })
    }
    const parent = getCategory(parentId)
    const child = getCategory(childId)
    if (!parent) throw catalogError(E_RULE, "Parent category ${id} not found", { id: parentId })
    if (!child) throw catalogError(E_RULE, "Child category ${id} not found", { id: childId })
    if (parent.categoryTypeEnumId !== child.categoryTypeEnumId) {
        throw catalogError(E_RULE, "Cannot link categories of different axes: ${pType} and ${cType}", {
            pType: parent.categoryTypeEnumId, cType: child.categoryTypeEnumId
        })
    }

    // Serialize all rollup mutations on this axis before checking overlaps/cycles
    lockAxis(parent.categoryTypeEnumId)

    const existingId = p.mathModelDefCategoryRollupId ? String(p.mathModelDefCategoryRollupId).trim() : null
    const existing = existingId ? ec.entity.find("moqui.math.MathModelDefCategoryRollup")
        .condition("mathModelDefCategoryRollupId", existingId).useCache(false).one() : null

    if (existing) {
        if (existing.parentCategoryId !== parentId || existing.mathModelDefCategoryId !== childId) {
            throw catalogError(E_RULE, "Rollup endpoints are immutable; close and recreate instead", {})
        }
        if (p.fromDate != null && millis(p.fromDate) !== millis(existing.fromDate)) {
            throw catalogError(E_RULE, "Rollup fromDate is immutable; close and recreate instead", {})
        }
    }

    const fromTs = existing ? existing.fromDate : (p.fromDate || ec.user.nowTimestamp)
    const thruTs = p.thruDate !== undefined ? p.thruDate : (existing ? existing.thruDate : null)
    const proposed = [millis(fromTs), thruTs != null ? millis(thruTs) : Infinity]
    if (!isValidSpan(proposed)) {
        throw catalogError(E_RULE, "Invalid interval ${span}: thruDate must be after fromDate", { span: fmtSpan(proposed) })
    }

    const { childrenOf } = loadAxisRollups(parent.categoryTypeEnumId)

    // Overlap check for identical (parent, child) pair (adjacent intervals are allowed)
    for (const edge of (childrenOf[parentId] || [])) {
        if (existing && edge.mathModelDefCategoryRollupId === existing.mathModelDefCategoryRollupId) continue
        if (edge.mathModelDefCategoryId !== childId) continue
        const overlap = meet(proposed, span(edge))
        if (overlap) {
            throw catalogError(E_RULE, "Overlapping rollup between ${parentId} and ${childId} on ${span}", {
                parentId, childId, span: fmtSpan(overlap)
            })
        }
    }

    // Temporal cycle check over the full proposed interval (past, present, future)
    const cycle = findTemporalCycle(childrenOf, childId, parentId, proposed, existing ? existing.mathModelDefCategoryRollupId : null)
    if (cycle) {
        throw catalogError(E_CYCLE, "Temporal cycle detected: ${path} on ${span}", {
            path: [parentId].concat(cycle.path).join(" -> "),
            span: fmtSpan(cycle.span)
        })
    }

    const rollupId = existing ? existing.mathModelDefCategoryRollupId :
        (existingId || ec.entity.sequencedIdPrimary("moqui.math.MathModelDefCategoryRollup", null, null))
    const row = {
        mathModelDefCategoryRollupId: rollupId,
        mathModelDefCategoryId: childId,
        parentCategoryId: parentId,
        fromDate: fromTs,
        thruDate: thruTs || null,
        sequenceNum: p.sequenceNum !== undefined ? p.sequenceNum : (existing ? existing.sequenceNum : null)
    }
    if (existing) {
        ec.entity.makeValue("moqui.math.MathModelDefCategoryRollup").setAll(row).update()
    } else {
        ec.entity.makeValue("moqui.math.MathModelDefCategoryRollup").setAll(row).create()
    }
    return { mathModelDefCategoryRollupId: rollupId }
}

function closeRollup(p) {
    requirePerm(PERM_EDIT)
    const id = p.mathModelDefCategoryRollupId ? String(p.mathModelDefCategoryRollupId).trim() : ""
    if (!id) throw catalogError(E_INPUT, "mathModelDefCategoryRollupId is required", {})
    const existing = ec.entity.find("moqui.math.MathModelDefCategoryRollup")
        .condition("mathModelDefCategoryRollupId", id).useCache(false).one()
    if (!existing) throw catalogError(E_RULE, "Rollup ${id} not found", { id })
    const parent = getCategory(existing.parentCategoryId)
    if (parent) lockAxis(parent.categoryTypeEnumId)
    const locked = ec.entity.find("moqui.math.MathModelDefCategoryRollup")
        .condition("mathModelDefCategoryRollupId", id).forUpdate(true).useCache(false).one()
    if (locked.thruDate != null) {
        throw catalogError(E_RULE, "Rollup ${id} is already closed", { id })
    }
    const endTs = p.thruDate || ec.user.nowTimestamp
    const endMs = millis(endTs)
    const startMs = millis(locked.fromDate)
    if (!(startMs < endMs)) {
        throw catalogError(E_RULE, "Close thruDate must be after fromDate on rollup ${id}", { id })
    }
    ec.entity.makeValue("moqui.math.MathModelDefCategoryRollup").setAll({
        mathModelDefCategoryRollupId: id,
        thruDate: endTs
    }).update()
    return { mathModelDefCategoryRollupId: id, thruDate: endTs }
}

function storeMember(p) {
    requirePerm(PERM_EDIT)
    const catId = p.mathModelDefCategoryId ? String(p.mathModelDefCategoryId).trim() : ""
    const defId = p.mathModelDefId ? String(p.mathModelDefId).trim() : ""
    if (!catId || !defId) {
        throw catalogError(E_INPUT, "mathModelDefCategoryId and mathModelDefId are required", {})
    }
    const cat = getCategory(catId)
    if (!cat) throw catalogError(E_RULE, "Category ${id} not found", { id: catId })
    const def = getDef(defId)
    if (!def) throw catalogError(E_RULE, "MathModelDef ${id} not found", { id: defId })

    lockAxis(cat.categoryTypeEnumId)

    const existingId = p.mathModelDefCategoryMemberId ? String(p.mathModelDefCategoryMemberId).trim() : null
    const existing = existingId ? ec.entity.find("moqui.math.MathModelDefCategoryMember")
        .condition("mathModelDefCategoryMemberId", existingId).useCache(false).one() : null

    if (existing) {
        if (existing.mathModelDefCategoryId !== catId || existing.mathModelDefId !== defId) {
            throw catalogError(E_RULE, "Membership endpoints are immutable; close and recreate instead", {})
        }
        if (p.fromDate != null && millis(p.fromDate) !== millis(existing.fromDate)) {
            throw catalogError(E_RULE, "Membership fromDate is immutable; close and recreate instead", {})
        }
    }

    const fromTs = existing ? existing.fromDate : (p.fromDate || ec.user.nowTimestamp)
    const thruTs = p.thruDate !== undefined ? p.thruDate : (existing ? existing.thruDate : null)
    const proposed = [millis(fromTs), thruTs != null ? millis(thruTs) : Infinity]
    if (!isValidSpan(proposed)) {
        throw catalogError(E_RULE, "Invalid interval ${span}: thruDate must be after fromDate", { span: fmtSpan(proposed) })
    }

    const peers = ec.entity.find("moqui.math.MathModelDefCategoryMember")
        .condition("mathModelDefCategoryId", catId)
        .condition("mathModelDefId", defId)
        .useCache(false).list()
    for (const peer of peers) {
        if (existing && peer.mathModelDefCategoryMemberId === existing.mathModelDefCategoryMemberId) continue
        const overlap = meet(proposed, span(peer))
        if (overlap) {
            throw catalogError(E_RULE, "Overlapping membership for ${defId} in ${catId} on ${span}", {
                defId, catId, span: fmtSpan(overlap)
            })
        }
    }

    const memberId = existing ? existing.mathModelDefCategoryMemberId :
        (existingId || ec.entity.sequencedIdPrimary("moqui.math.MathModelDefCategoryMember", null, null))
    const row = {
        mathModelDefCategoryMemberId: memberId,
        mathModelDefCategoryId: catId,
        mathModelDefId: defId,
        fromDate: fromTs,
        thruDate: thruTs || null,
        sequenceNum: p.sequenceNum !== undefined ? p.sequenceNum : (existing ? existing.sequenceNum : null),
        comments: p.comments !== undefined ? p.comments : (existing ? existing.comments : null)
    }
    if (existing) {
        ec.entity.makeValue("moqui.math.MathModelDefCategoryMember").setAll(row).update()
    } else {
        ec.entity.makeValue("moqui.math.MathModelDefCategoryMember").setAll(row).create()
    }
    return { mathModelDefCategoryMemberId: memberId }
}

function closeMember(p) {
    requirePerm(PERM_EDIT)
    const id = p.mathModelDefCategoryMemberId ? String(p.mathModelDefCategoryMemberId).trim() : ""
    if (!id) throw catalogError(E_INPUT, "mathModelDefCategoryMemberId is required", {})
    const existing = ec.entity.find("moqui.math.MathModelDefCategoryMember")
        .condition("mathModelDefCategoryMemberId", id).useCache(false).one()
    if (!existing) throw catalogError(E_RULE, "Membership ${id} not found", { id })
    const cat = getCategory(existing.mathModelDefCategoryId)
    if (cat) lockAxis(cat.categoryTypeEnumId)
    const locked = ec.entity.find("moqui.math.MathModelDefCategoryMember")
        .condition("mathModelDefCategoryMemberId", id).forUpdate(true).useCache(false).one()
    if (locked.thruDate != null) {
        throw catalogError(E_RULE, "Membership ${id} is already closed", { id })
    }
    const endTs = p.thruDate || ec.user.nowTimestamp
    if (!(millis(locked.fromDate) < millis(endTs))) {
        throw catalogError(E_RULE, "Close thruDate must be after fromDate on membership ${id}", { id })
    }
    ec.entity.makeValue("moqui.math.MathModelDefCategoryMember").setAll({
        mathModelDefCategoryMemberId: id,
        thruDate: endTs
    }).update()
    return { mathModelDefCategoryMemberId: id, thruDate: endTs }
}

function validateCatalog(_p) {
    requirePerm(PERM_VIEW)
    const errors = []
    const validTypes = new Set(
        ec.entity.find("moqui.basic.Enumeration")
            .condition("enumTypeId", CATEGORY_TYPE_ENUM_TYPE)
            .useCache(false).list().map(e => e.enumId)
    )
    const cats = ec.entity.find("moqui.math.MathModelDefCategory").useCache(false).list()
    const catMap = {}
    for (const c of cats) {
        catMap[c.mathModelDefCategoryId] = c
        if (!c.categoryName || String(c.categoryName).trim() === "") {
            errors.push({ code: E_RULE, entity: "MathModelDefCategory", id: c.mathModelDefCategoryId, message: "Empty categoryName" })
        }
        if (!validTypes.has(c.categoryTypeEnumId)) {
            errors.push({ code: E_RULE, entity: "MathModelDefCategory", id: c.mathModelDefCategoryId, message: "Invalid categoryTypeEnumId: " + c.categoryTypeEnumId })
        }
    }

    const rollups = ec.entity.find("moqui.math.MathModelDefCategoryRollup").useCache(false).list()
    const rollupsByPair = {}
    const childrenByAxis = {}
    for (const r of rollups) {
        const rid = r.mathModelDefCategoryRollupId
        const p = catMap[r.parentCategoryId]
        const c = catMap[r.mathModelDefCategoryId]
        if (!p || !c) {
            errors.push({ code: E_RULE, entity: "MathModelDefCategoryRollup", id: rid, message: "Missing parent or child category" })
            continue
        }
        if (r.parentCategoryId === r.mathModelDefCategoryId) {
            errors.push({ code: E_RULE, entity: "MathModelDefCategoryRollup", id: rid, message: "Self-loop on " + r.parentCategoryId })
            continue
        }
        if (p.categoryTypeEnumId !== c.categoryTypeEnumId) {
            errors.push({ code: E_RULE, entity: "MathModelDefCategoryRollup", id: rid, message: "Cross-axis edge " + r.parentCategoryId + " -> " + r.mathModelDefCategoryId })
            continue
        }
        const sp = span(r)
        if (!isValidSpan(sp)) {
            errors.push({ code: E_RULE, entity: "MathModelDefCategoryRollup", id: rid, message: "Invalid interval " + fmtSpan(sp) })
            continue
        }
        const pairKey = r.parentCategoryId + "\0" + r.mathModelDefCategoryId
        if (!rollupsByPair[pairKey]) rollupsByPair[pairKey] = []
        rollupsByPair[pairKey].push({ id: rid, sp })

        const axis = p.categoryTypeEnumId
        if (!childrenByAxis[axis]) childrenByAxis[axis] = {}
        if (!childrenByAxis[axis][r.parentCategoryId]) childrenByAxis[axis][r.parentCategoryId] = []
        childrenByAxis[axis][r.parentCategoryId].push(r)
    }

    for (const [pairKey, list] of Object.entries(rollupsByPair)) {
        for (let i = 0; i < list.length; i++) {
            for (let j = i + 1; j < list.length; j++) {
                const ov = meet(list[i].sp, list[j].sp)
                if (ov) {
                    errors.push({
                        code: E_RULE, entity: "MathModelDefCategoryRollup", id: list[j].id,
                        message: "Overlapping rollup pair " + pairKey.replace("\0", " -> ") + " on " + fmtSpan(ov)
                    })
                }
            }
        }
    }

    const reportedCycles = new Set()
    for (const [axis, childrenOf] of Object.entries(childrenByAxis)) {
        for (const [parentId, edges] of Object.entries(childrenOf)) {
            for (const edge of edges) {
                const sp = span(edge)
                if (!isValidSpan(sp)) continue
                const cycle = findTemporalCycle(childrenOf, edge.mathModelDefCategoryId, parentId, sp, edge.mathModelDefCategoryRollupId)
                if (cycle) {
                    const sig = axis + ":" + [parentId].concat(cycle.path).sort().join(",") + ":" + fmtSpan(cycle.span)
                    if (!reportedCycles.has(sig)) {
                        reportedCycles.add(sig)
                        errors.push({
                            code: E_CYCLE, entity: "MathModelDefCategoryRollup", id: edge.mathModelDefCategoryRollupId,
                            message: "Temporal cycle on axis " + axis + ": " + [parentId].concat(cycle.path).join(" -> ") + " on " + fmtSpan(cycle.span)
                        })
                    }
                }
            }
        }
    }

    const members = ec.entity.find("moqui.math.MathModelDefCategoryMember").useCache(false).list()
    const membersByPair = {}
    for (const m of members) {
        const mid = m.mathModelDefCategoryMemberId
        if (!catMap[m.mathModelDefCategoryId]) {
            errors.push({ code: E_RULE, entity: "MathModelDefCategoryMember", id: mid, message: "Missing category " + m.mathModelDefCategoryId })
            continue
        }
        if (!getDef(m.mathModelDefId)) {
            errors.push({ code: E_RULE, entity: "MathModelDefCategoryMember", id: mid, message: "Missing MathModelDef " + m.mathModelDefId })
            continue
        }
        const sp = span(m)
        if (!isValidSpan(sp)) {
            errors.push({ code: E_RULE, entity: "MathModelDefCategoryMember", id: mid, message: "Invalid interval " + fmtSpan(sp) })
            continue
        }
        const pairKey = m.mathModelDefCategoryId + "\0" + m.mathModelDefId
        if (!membersByPair[pairKey]) membersByPair[pairKey] = []
        membersByPair[pairKey].push({ id: mid, sp })
    }
    for (const [pairKey, list] of Object.entries(membersByPair)) {
        for (let i = 0; i < list.length; i++) {
            for (let j = i + 1; j < list.length; j++) {
                const ov = meet(list[i].sp, list[j].sp)
                if (ov) {
                    errors.push({
                        code: E_RULE, entity: "MathModelDefCategoryMember", id: list[j].id,
                        message: "Overlapping membership pair " + pairKey.replace("\0", " -> ") + " on " + fmtSpan(ov)
                    })
                }
            }
        }
    }

    return { valid: errors.length === 0, errorCount: errors.length, errors }
}

// ===== Read / Navigation / Search Services (Phase E) =====

function getRoots(p) {
    requirePerm(PERM_VIEW)
    const asOfMs = resolveAsOf(p.asOf)
    let find = ec.entity.find("moqui.math.MathModelDefCategory").useCache(false)
    if (p.categoryTypeEnumId) find = find.condition("categoryTypeEnumId", p.categoryTypeEnumId)
    const cats = find.list()
    if (cats.length === 0) return { roots: [] }
    const catMap = {}
    const catIds = []
    for (const c of cats) {
        catMap[c.mathModelDefCategoryId] = c
        catIds.push(c.mathModelDefCategoryId)
    }
    const incoming = ec.entity.find("moqui.math.MathModelDefCategoryRollup")
        .condition("mathModelDefCategoryId", "in", catIds).useCache(false).list()
    const hasActiveParent = new Set()
    for (const r of incoming) {
        if (!activeAt(r, asOfMs)) continue
        const parent = catMap[r.parentCategoryId]
        if (parent && parent.categoryTypeEnumId === catMap[r.mathModelDefCategoryId].categoryTypeEnumId) {
            hasActiveParent.add(r.mathModelDefCategoryId)
        }
    }
    const roots = cats
        .filter(c => !hasActiveParent.has(c.mathModelDefCategoryId))
        .map(c => ({
            mathModelDefCategoryId: c.mathModelDefCategoryId,
            pseudoId: c.pseudoId,
            categoryTypeEnumId: c.categoryTypeEnumId,
            categoryName: c.categoryName,
            description: c.description || null
        }))
        .sort(compareCategories)
    return { roots }
}

function getChildren(p) {
    requirePerm(PERM_VIEW)
    const parentId = p.parentCategoryId ? String(p.parentCategoryId).trim() : ""
    if (!parentId) throw catalogError(E_INPUT, "parentCategoryId is required", {})
    const parent = getCategory(parentId)
    if (!parent) throw catalogError(E_RULE, "Category ${id} not found", { id: parentId })
    const asOfMs = resolveAsOf(p.asOf)

    const edges = ec.entity.find("moqui.math.MathModelDefCategoryRollup")
        .condition("parentCategoryId", parentId).useCache(false).list()
        .filter(e => activeAt(e, asOfMs))
    if (edges.length === 0) return { children: [] }

    const childIds = Array.from(new Set(edges.map(e => e.mathModelDefCategoryId)))
    const childCats = ec.entity.find("moqui.math.MathModelDefCategory")
        .condition("mathModelDefCategoryId", "in", childIds).useCache(false).list()
    const childMap = {}
    for (const c of childCats) childMap[c.mathModelDefCategoryId] = c

    // Single batch query to compute hasChildren for all direct children
    const grandEdges = ec.entity.find("moqui.math.MathModelDefCategoryRollup")
        .condition("parentCategoryId", "in", childIds).useCache(false).list()
    const hasGrand = new Set()
    for (const g of grandEdges) {
        if (activeAt(g, asOfMs)) hasGrand.add(g.parentCategoryId)
    }

    const out = []
    for (const e of edges) {
        const c = childMap[e.mathModelDefCategoryId]
        if (!c || c.categoryTypeEnumId !== parent.categoryTypeEnumId) continue
        out.push({
            mathModelDefCategoryRollupId: e.mathModelDefCategoryRollupId,
            mathModelDefCategoryId: c.mathModelDefCategoryId,
            parentCategoryId: parentId,
            categoryTypeEnumId: c.categoryTypeEnumId,
            categoryName: c.categoryName,
            description: c.description || null,
            sequenceNum: e.sequenceNum != null ? Number(e.sequenceNum) : null,
            fromDate: e.fromDate,
            thruDate: e.thruDate || null,
            hasChildren: hasGrand.has(c.mathModelDefCategoryId)
        })
    }
    out.sort(compareCategories)
    return { children: out }
}

// Frontier BFS to expand selected categories to all active descendants without N+1 queries.
// Detects any DB-injected cycle (self-loop, 2-cycle, n-cycle) AND exact DAG longest-path depth
// via Kahn's topological sort with index-pointer queue: d(v) = max(d(v), d(u) + 1) in O(|V|+|E|).
// Handles shortcut edges (e.g., A->B->C->D with A->C and maxDepth=2 => E043) and diamonds cleanly.
function expandDescendants(seedIds, asOfMs, lim) {
    const visited = new Set(seedIds)
    let frontier = Array.from(new Set(seedIds))
    const subgraphEdges = []
    while (frontier.length > 0) {
        if (visited.size > lim.maxNodes) {
            throw catalogError(E_LIMIT, "Catalog traversal exceeded max nodes limit (${max})", { max: lim.maxNodes })
        }
        const edges = ec.entity.find("moqui.math.MathModelDefCategoryRollup")
            .condition("parentCategoryId", "in", frontier).useCache(false).list()
            .filter(e => activeAt(e, asOfMs))
        if (edges.length === 0) break
        const nextFrontier = []
        const seenNext = new Set()
        for (const e of edges) {
            const parentId = e.parentCategoryId
            const childId = e.mathModelDefCategoryId
            if (parentId === childId) {
                throw catalogError(E_CYCLE, "Cycle detected in catalog at ${id}", { id: childId })
            }
            subgraphEdges.push([parentId, childId])
            if (!visited.has(childId)) {
                visited.add(childId)
                if (visited.size > lim.maxNodes) {
                    throw catalogError(E_LIMIT, "Catalog traversal exceeded max nodes limit (${max})", { max: lim.maxNodes })
                }
                if (!seenNext.has(childId)) {
                    seenNext.add(childId)
                    nextFrontier.push(childId)
                }
            }
        }
        frontier = nextFrontier
    }
    if (subgraphEdges.length > 0) {
        const inDegree = {}
        const adj = {}
        const dist = {}
        for (const node of visited) {
            inDegree[node] = 0
            adj[node] = []
            dist[node] = 0
        }
        for (const [u, v] of subgraphEdges) {
            adj[u].push(v)
            inDegree[v] = (inDegree[v] || 0) + 1
        }
        const queue = []
        for (const node of visited) {
            if (inDegree[node] === 0) queue.push(node)
        }
        let head = 0
        let maxDist = 0
        while (head < queue.length) {
            const u = queue[head++]
            const du = dist[u]
            for (const v of adj[u]) {
                const cand = du + 1
                if (cand > dist[v]) dist[v] = cand
                if (dist[v] > maxDist) maxDist = dist[v]
                inDegree[v]--
                if (inDegree[v] === 0) queue.push(v)
            }
        }
        if (head < visited.size) {
            throw catalogError(E_CYCLE, "Cycle detected in catalog subgraph reachable from ${id}", { id: seedIds.join(", ") })
        }
        if (maxDist > lim.maxDepth) {
            throw catalogError(E_LIMIT, "Catalog traversal exceeded max depth limit (${max})", { max: lim.maxDepth })
        }
    }
    return Array.from(visited)
}

function getModelDefCategories(p) {
    requirePerm(PERM_VIEW)
    const defId = p.mathModelDefId ? String(p.mathModelDefId).trim() : ""
    if (!defId) throw catalogError(E_INPUT, "mathModelDefId is required", {})
    if (!getDef(defId)) throw catalogError(E_RULE, "MathModelDef ${id} not found", { id: defId })
    const asOfMs = resolveAsOf(p.asOf)
    const includeAncestors = p.includeAncestors === true || p.includeAncestors === "true" || p.includeAncestors === "Y"
    const lim = limits()

    const members = ec.entity.find("moqui.math.MathModelDefCategoryMember")
        .condition("mathModelDefId", defId).useCache(false).list()
        .filter(m => activeAt(m, asOfMs))
    if (members.length === 0) return { categories: [], paths: [] }

    const directIds = Array.from(new Set(members.map(m => m.mathModelDefCategoryId)))
    const directCats = ec.entity.find("moqui.math.MathModelDefCategory")
        .condition("mathModelDefCategoryId", "in", directIds).useCache(false).list()
    const catMap = {}
    for (const c of directCats) catMap[c.mathModelDefCategoryId] = c

    const categories = members
        .map(m => {
            const c = catMap[m.mathModelDefCategoryId]
            return c ? {
                mathModelDefCategoryMemberId: m.mathModelDefCategoryMemberId,
                mathModelDefCategoryId: c.mathModelDefCategoryId,
                categoryTypeEnumId: c.categoryTypeEnumId,
                categoryName: c.categoryName,
                direct: true,
                sequenceNum: m.sequenceNum != null ? Number(m.sequenceNum) : null,
                fromDate: m.fromDate,
                thruDate: m.thruDate || null,
                comments: m.comments || null
            } : null
        })
        .filter(Boolean)
        .sort(compareCategories)

    if (!includeAncestors) return { categories, paths: [] }

    // Fetch all needed ancestors by frontier batch.
    // maxDepth is the maximum number of rollup edges traversed (0 = direct membership only).
    const parentsOf = {}
    let frontier = directIds.slice()
    const seenNodes = new Set(frontier)
    let depth = 0
    while (frontier.length > 0) {
        const edges = ec.entity.find("moqui.math.MathModelDefCategoryRollup")
            .condition("mathModelDefCategoryId", "in", frontier).useCache(false).list()
            .filter(e => activeAt(e, asOfMs))
        if (edges.length === 0) break
        depth++
        if (depth > lim.maxDepth) {
            throw catalogError(E_LIMIT, "Ancestor traversal exceeded max depth limit (${max})", { max: lim.maxDepth })
        }
        const nextIds = new Set()
        for (const e of edges) {
            if (!parentsOf[e.mathModelDefCategoryId]) parentsOf[e.mathModelDefCategoryId] = []
            parentsOf[e.mathModelDefCategoryId].push(e.parentCategoryId)
            if (!seenNodes.has(e.parentCategoryId)) {
                seenNodes.add(e.parentCategoryId)
                nextIds.add(e.parentCategoryId)
                if (seenNodes.size > lim.maxNodes) {
                    throw catalogError(E_LIMIT, "Ancestor traversal exceeded max nodes limit (${max})", { max: lim.maxNodes })
                }
            }
        }
        frontier = Array.from(nextIds)
    }

    const allCats = ec.entity.find("moqui.math.MathModelDefCategory")
        .condition("mathModelDefCategoryId", "in", Array.from(seenNodes)).useCache(false).list()
    for (const c of allCats) catMap[c.mathModelDefCategoryId] = c

    // Enumerate all separate root-to-category paths (exposing diamond paths cleanly)
    const paths = []
    function climb(nodeId, tail, onPath) {
        if (tail.length - 1 > lim.maxDepth) {
            throw catalogError(E_LIMIT, "Ancestor path exceeded max depth limit (${max})", { max: lim.maxDepth })
        }
        if (paths.length >= lim.maxPaths) {
            throw catalogError(E_LIMIT, "Ancestor path enumeration exceeded max paths limit (${max})", { max: lim.maxPaths })
        }
        const parents = (parentsOf[nodeId] || []).filter(pid => {
            const pc = catMap[pid], cc = catMap[nodeId]
            return pc && cc && pc.categoryTypeEnumId === cc.categoryTypeEnumId
        })
        if (parents.length === 0) {
            paths.push({
                categoryTypeEnumId: catMap[nodeId] ? catMap[nodeId].categoryTypeEnumId : null,
                nodeIds: tail.slice().reverse(),
                labels: tail.slice().reverse().map(id => catMap[id] ? catMap[id].categoryName : id)
            })
            return
        }
        for (const pid of parents) {
            if (onPath.has(pid)) {
                throw catalogError(E_CYCLE, "Cycle detected in ancestor paths: ${path}", {
                    path: tail.concat([pid]).reverse().join(" -> ")
                })
            }
            const nextOnPath = new Set(onPath)
            nextOnPath.add(pid)
            climb(pid, tail.concat([pid]), nextOnPath)
        }
    }
    for (const id of directIds) {
        climb(id, [id], new Set([id]))
    }

    return { categories, paths }
}

function findByCategory(p) {
    requirePerm(PERM_VIEW)
    const asOfMs = resolveAsOf(p.asOf)
    const lim = limits()
    const includeDescendants = p.includeDescendants !== false && p.includeDescendants !== "false" && p.includeDescendants !== "N"

    const pageIndex = Math.max(0, Number(p.pageIndex || 0))
    const reqPageSize = p.pageSize != null ? Number(p.pageSize) : lim.pageSize
    const pageSize = Math.max(1, Math.min(reqPageSize, lim.maxPageSize))

    // Accept either categoryIds (List or comma-separated string) or single mathModelDefCategoryId
    const selectedIds = []
    if (Array.isArray(p.categoryIds)) {
        for (const cid of p.categoryIds) {
            if (cid && String(cid).trim() !== "") selectedIds.push(String(cid).trim())
        }
    } else if (typeof p.categoryIds === "string" && p.categoryIds.trim() !== "") {
        for (const cid of p.categoryIds.split(",")) {
            if (cid && cid.trim() !== "") selectedIds.push(cid.trim())
        }
    } else if (p.mathModelDefCategoryId && String(p.mathModelDefCategoryId).trim() !== "") {
        selectedIds.push(String(p.mathModelDefCategoryId).trim())
    }

    let matchedDefIds = null
    const directMatchesByDef = {}

    if (selectedIds.length > 0) {
        const selCats = ec.entity.find("moqui.math.MathModelDefCategory")
            .condition("mathModelDefCategoryId", "in", selectedIds).useCache(false).list()
        const byAxis = {}
        for (const c of selCats) {
            if (!byAxis[c.categoryTypeEnumId]) byAxis[c.categoryTypeEnumId] = []
            byAxis[c.categoryTypeEnumId].push(c.mathModelDefCategoryId)
        }
        // If any selected category doesn't exist, return empty immediately (never widen query!)
        if (selCats.length !== new Set(selectedIds).size) {
            return { results: [], totalCount: 0, pageIndex, pageSize }
        }

        const directSelectedSet = new Set(selectedIds)
        for (const [_axis, axisCatIds] of Object.entries(byAxis)) {
            // Union within an axis (including descendants if enabled)
            const expanded = includeDescendants ? expandDescendants(axisCatIds, asOfMs, lim) : axisCatIds
            const members = ec.entity.find("moqui.math.MathModelDefCategoryMember")
                .condition("mathModelDefCategoryId", "in", expanded).useCache(false).list()
                .filter(m => activeAt(m, asOfMs))
            const axisDefSet = new Set()
            for (const m of members) {
                axisDefSet.add(m.mathModelDefId)
                if (directSelectedSet.has(m.mathModelDefCategoryId)) {
                    if (!directMatchesByDef[m.mathModelDefId]) directMatchesByDef[m.mathModelDefId] = new Set()
                    directMatchesByDef[m.mathModelDefId].add(m.mathModelDefCategoryId)
                }
            }
            // Intersection across distinct axes
            if (matchedDefIds === null) {
                matchedDefIds = axisDefSet
            } else {
                const next = new Set()
                for (const id of matchedDefIds) {
                    if (axisDefSet.has(id)) next.add(id)
                }
                matchedDefIds = next
            }
            if (matchedDefIds.size === 0) {
                return { results: [], totalCount: 0, pageIndex, pageSize }
            }
        }
    }

    const asOfTs = asOfTimestamp(asOfMs)
    const ef = ec.entity.conditionFactory
    function buildDefFind() {
        let f = ec.entity.find("moqui.math.MathModelDef").useCache(false)
        if (matchedDefIds !== null) {
            f = f.condition("mathModelDefId", "in", Array.from(matchedDefIds))
        }
        if (p.modelTypeEnumId && String(p.modelTypeEnumId).trim() !== "") {
            f = f.condition("modelTypeEnumId", String(p.modelTypeEnumId).trim())
        }
        if (p.releaseStatusId && String(p.releaseStatusId).trim() !== "") {
            f = f.condition("releaseStatusId", String(p.releaseStatusId).trim())
        }
        f = applyDefValidity(f, asOfTs)
        const needle = p.searchText ? String(p.searchText).trim() : ""
        if (needle) {
            const pattern = "%" + needle.toLowerCase() + "%"
            f = f.condition(ef.makeCondition([
                ef.makeCondition("mathModelDefId", "like", pattern).ignoreCase(),
                ef.makeCondition("modelName", "like", pattern).ignoreCase()
            ], "or"))
        }
        return f
    }

    const totalCount = Number(buildDefFind().count())
    const start = pageIndex * pageSize
    const page = buildDefFind()
        .orderBy("modelName,mathModelDefId")
        .offset(start)
        .limit(pageSize)
        .list()

    const results = page.map(d => ({
        mathModelDefId: d.mathModelDefId,
        modelName: d.modelName || d.mathModelDefId,
        modelTypeEnumId: d.modelTypeEnumId || null,
        releaseStatusId: d.releaseStatusId || null,
        description: d.description || null,
        isDesignPattern: d.modelTypeEnumId === PATTERN_TYPE,
        directCategoryIds: directMatchesByDef[d.mathModelDefId] ? Array.from(directMatchesByDef[d.mathModelDefId]) : []
    }))

    return { results, totalCount, pageIndex, pageSize }
}

function getPatternImplementations(p) {
    requirePerm(PERM_VIEW)
    const patternId = p.mathModelDefId ? String(p.mathModelDefId).trim() : ""
    if (!patternId) throw catalogError(E_INPUT, "mathModelDefId is required", {})
    const def = getDef(patternId)
    if (!def) throw catalogError(E_RULE, "MathModelDef ${id} not found", { id: patternId })
    if (def.modelTypeEnumId !== PATTERN_TYPE) {
        throw catalogError(E_RULE, "${id} is not a design pattern (MmtDesignPattern)", { id: patternId })
    }
    const asOfMs = resolveAsOf(p.asOf)
    const links = ec.entity.find("moqui.math.MathModelDefComposition")
        .condition("toMathModelDefId", patternId)
        .condition("compositionTypeEnumId", IMPLEMENTS_TYPE)
        .useCache(false).list()
        .filter(l => activeAt(l, asOfMs))
    if (links.length === 0) return { patternId, implementations: [] }

    const implIds = Array.from(new Set(links.map(l => l.mathModelDefId)))
    const asOfTs = asOfTimestamp(asOfMs)
    const defs = applyDefValidity(
        ec.entity.find("moqui.math.MathModelDef")
            .condition("mathModelDefId", "in", implIds).useCache(false),
        asOfTs
    ).list()
    defs.sort(compareDefs)
    const implementations = defs.map(d => ({
        mathModelDefId: d.mathModelDefId,
        modelName: d.modelName || d.mathModelDefId,
        modelTypeEnumId: d.modelTypeEnumId || null,
        releaseStatusId: d.releaseStatusId || null,
        directImplements: true
    }))
    return { patternId, implementations }
}

;({
    storeCategory,
    storeRollup,
    closeRollup,
    storeMember,
    closeMember,
    validateCatalog,
    getRoots,
    getChildren,
    getModelDefCategories,
    findByCategory,
    getPatternImplementations,
    expandDescendants
})
