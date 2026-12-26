/*
 * This software is in the public domain under CC0 1.0 Universal plus a
 * Grant of Patent License.
 *
 * To the extent possible under law, the author(s) have dedicated all
 * copyright and related and neighboring rights to this software to the
 * public domain worldwide. This software is distributed without any
 * warranty.
 *
 * You should have received a copy of the CC0 Public Domain Dedication
 * along with this software (see the LICENSE.md file). If not, see
 * <http://creativecommons.org/publicdomain/zero/1.0/>.
 */

/* Generic bulk-read, tuple resolution, projection and morphism navigation for moqui.math.ct.CategoryObject
 * (docs/CategoryObjects.md). The entities an object may refer to, the permission their reading needs and the fields
 * that may be read of them are not named here: each component admits its own in its MoquiConf.xml
 * (moqui-math/object-source), read through get#CategoryObjectSources. */

function sources(ec) {
    const out = ec.service.sync().name('moqui.math.CategoryServices.get#CategoryObjectSources').call()
    const map = new Map()
    for (const s of (out.sources || [])) map.set(s.entity, s)
    return map
}

const present = v => v != null && v !== ''

/* The fields after the second of a key, as the framework writes them (EntityAuditLog pkRestCombinedValue):
 * name:'value',name2:'value2' in the order of the key, quotes not escaped. Each name is found where the entity says the
 * next begins; a value holding the separator of the next field, a field missing, unknown, given twice or added is
 * refused, never guessed. */
function parseRestPk(rest, names) {
    if (!present(rest)) throw new Error(`The key fields ${names.join(', ')} are missing from objectPkRestCombinedValue`)
    let left = String(rest)
    const out = {}
    names.forEach((name, at) => {
        const head = name + ":'"
        if (!left.startsWith(head)) throw new Error(`objectPkRestCombinedValue does not give the key field ${name} where the key has it: ${rest}`)
        left = left.substring(head.length)
        const next = names[at + 1]
        let part
        if (next != null) {
            const sep = "'," + next + ":'"
            const i = left.indexOf(sep)
            if (i < 0) throw new Error(`objectPkRestCombinedValue does not give the key field ${next} after ${name}: ${rest}`)
            if (left.indexOf(sep, i + 1) >= 0) throw new Error(`objectPkRestCombinedValue is ambiguous: the value of ${name} holds the separator of ${next}`)
            part = left.substring(0, i)
            left = left.substring(i + 2)
        } else {
            if (!left.endsWith("'")) throw new Error(`objectPkRestCombinedValue does not end the value of ${name} with a quote: ${rest}`)
            part = left.substring(0, left.length - 1)
            if (/',[A-Za-z0-9_]+:'/.test(part)) throw new Error(`objectPkRestCombinedValue gives more fields than the key, or a value of ${name} that holds a separator: ${rest}`)
            left = ''
        }
        out[name] = part
    })
    return out
}

/* The text the framework writes for the fields after the second of a key: the inverse of parseRestPk. */
function restPkOf(names, values) {
    return names.map(n => `${n}:'${values[n] == null ? 'null' : String(values[n])}'`).join(',')
}

/* The key of the record an object refers to, from the key order of the entity; checked before any data is read. */
function buildPkMap(ec, obj, admitted) {
    const entityName = obj.objectEntityName
    if (!present(entityName)) return null
    const src = (admitted || sources(ec)).get(entityName)
    if (!src) throw new Error(`Entity ${entityName} is not admitted as the record of a CategoryObject (moqui-math/object-source)`)
    const ed = ec.entity.getEntityDefinition(entityName)
    if (!ed) throw new Error(`Unknown entity ${entityName}`)
    const pkFields = Array.from(ed.getPkFieldNames())
    if (!pkFields.length) throw new Error(`Entity ${entityName} has no primary key fields`)
    const id = obj.categoryObjectId
    if (!present(obj.objectPkPrimaryValue)) throw new Error(`CategoryObject ${id} has no value for the key field ${pkFields[0]} of ${entityName}`)
    const pkMap = {[pkFields[0]]: String(obj.objectPkPrimaryValue)}
    if (pkFields.length >= 2) {
        if (!present(obj.objectPkSecondaryValue)) throw new Error(`CategoryObject ${id} has no value for the key field ${pkFields[1]} of ${entityName}`)
        pkMap[pkFields[1]] = String(obj.objectPkSecondaryValue)
    } else if (present(obj.objectPkSecondaryValue)) {
        throw new Error(`CategoryObject ${id} gives a second key value, and ${entityName} has a key of one field`)
    }
    if (pkFields.length >= 3) Object.assign(pkMap, parseRestPk(obj.objectPkRestCombinedValue, pkFields.slice(2)))
    else if (present(obj.objectPkRestCombinedValue)) throw new Error(`CategoryObject ${id} gives more key values than the key of ${entityName}`)
    return pkMap
}

function provenanceOf(ec, categoryObjectId, categoryId) {
    const params = ec.entity.find('moqui.math.Parameter').condition({categoryObjectId, categoryId}).list()
        .map(p => ({parameterId: p.parameterId, parameterDefId: p.parameterDefId, parameterAlias: p.parameterAlias,
            agreementId: p.agreementId, agreementItemSeqId: p.agreementItemSeqId,
            symbolicValue: p.symbolicValue, numericValue: p.numericValue, parameterEnumId: p.parameterEnumId, textValue: p.textValue}))
    const vertices = ec.entity.find('moqui.math.GraphVertexCategoryObject').condition('categoryObjectId', categoryObjectId).list()
        .map(v => ({graphCategoryId: v.graphCategoryId, graphVertexId: v.graphVertexId}))
    return [...params, ...vertices]
}

function findObjects(ec, filters) {
    const cond = {categoryId: filters.categoryId}
    for (const k of ['objectTypeEnumId', 'objectEntityName', 'objectPkPrimaryValue', 'objectPkSecondaryValue', 'objectPkRestCombinedValue']) {
        if (filters[k] != null && filters[k] !== '') cond[k] = filters[k]
    }
    const admitted = sources(ec)
    const rows = ec.entity.find('moqui.math.ct.CategoryObject').condition(cond).orderBy('categoryObjectId').list()
    return rows.map(o => {
        let pkMap = null, problem = null
        if (present(o.objectEntityName)) {
            try { pkMap = buildPkMap(ec, o, admitted) } catch (e) { problem = String(e.message || e) }
        }
        return {categoryObject: o.getMap(), pkMap, problem, provenance: provenanceOf(ec, o.categoryObjectId, o.categoryId)}
    })
}

/* The record an object refers to, under the caller's own rights: the object of the category asked, an admitted
 * entity, the permission of its source held now (never remembered from an earlier call), a key checked before the
 * read. The record gives only its key; the other fields come through a projection the source admits. An object with
 * no entity is a role: it is valid, and it has no record to project. */
function resolveObject(ec, categoryObjectId, options) {
    const {categoryId, projection} = options || {}
    const obj = ec.entity.find('moqui.math.ct.CategoryObject').condition('categoryObjectId', categoryObjectId).one()
    if (!obj) throw new Error(`CategoryObject ${categoryObjectId} not found`)
    if (present(categoryId) && obj.categoryId !== categoryId)
        throw new Error(`CategoryObject ${categoryObjectId} is not an object of the category ${categoryId}`)
    const base = {categoryObject: obj.getMap(), provenance: provenanceOf(ec, obj.categoryObjectId, obj.categoryId)}
    if (!present(obj.objectEntityName)) {
        if (present(projection)) throw new Error(`CategoryObject ${categoryObjectId} is a role with no record, and has nothing to project`)
        return Object.assign(base, {abstract: true, pkMap: null, record: null, value: null})
    }
    const admitted = sources(ec)
    const src = admitted.get(obj.objectEntityName)
    if (!src) throw new Error(`Entity ${obj.objectEntityName} is not admitted as the record of a CategoryObject (moqui-math/object-source)`)
    if (present(src.permission) && !ec.user.hasPermission(src.permission))
        throw new Error(`Reading the records of ${obj.objectEntityName} needs the permission ${src.permission}`)
    let fields = null
    if (present(projection)) {
        fields = (src.projections || {})[projection]
        if (!fields) throw new Error(`The projection ${projection} is not admitted for ${obj.objectEntityName}`)
        const ed = ec.entity.getEntityDefinition(obj.objectEntityName)
        for (const f of fields) if (!ed.isField(f)) throw new Error(`The projection ${projection} of ${obj.objectEntityName} names ${f}, which is not a field of it`)
    }
    const pkMap = buildPkMap(ec, obj, admitted)
    const found = ec.entity.find(obj.objectEntityName).condition(pkMap).useCache(false).one()
    if (!found) throw new Error(`The ${obj.objectEntityName} record of CategoryObject ${categoryObjectId} is not found`)
    const record = {}
    for (const k of Object.keys(pkMap)) record[k] = found.get(k)
    let value = null
    if (fields) {
        value = {}
        for (const f of fields) value[f] = found.get(f)
    }
    return Object.assign(base, {abstract: false, pkMap, record, value,
        source: {entity: obj.objectEntityName, projection: present(projection) ? projection : null}})
}

function navigateMorphisms(ec, {categoryId, sourceObjectId, morphismTypeEnumId}) {
    const cond = {categoryId, sourceObjectId}
    if (morphismTypeEnumId) cond.morphismTypeEnumId = morphismTypeEnumId
    const ms = ec.entity.find('moqui.math.ct.Morphism').condition(cond).orderBy('morphismId').list()
    const targetIds = [...new Set(ms.map(m => m.targetObjectId).filter(Boolean))]
    const targets = new Map()
    if (targetIds.length) {
        for (const t of ec.entity.find('moqui.math.ct.CategoryObject').condition('categoryObjectId', 'in', targetIds).list())
            targets.set(t.categoryObjectId, t.getMap())
    }
    const mIds = ms.map(m => m.morphismId)
    const edgesByM = new Map()
    if (mIds.length) {
        for (const gem of ec.entity.find('moqui.math.GraphEdgeMorphism').condition('morphismId', 'in', mIds).list()) {
            if (!edgesByM.has(gem.morphismId)) edgesByM.set(gem.morphismId, [])
            edgesByM.get(gem.morphismId).push(gem.getMap())
        }
    }
    return ms.map(m => ({
        morphism: m.getMap(),
        targetObject: targets.get(m.targetObjectId) || null,
        graphEdges: edgesByM.get(m.morphismId) || []
    }))
}

;({findObjects, resolveObject, navigateMorphisms, parseRestPk, restPkOf, buildPkMap})
