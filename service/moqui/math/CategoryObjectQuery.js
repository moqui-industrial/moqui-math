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

/* Generic bulk-read, tuple resolution, and morphism navigation for moqui.math.ct.CategoryObject. */
const ALLOWED_ENTITIES = new Set([
    'mantle.party.agreement.AgreementItem',
    'mantle.party.agreement.Agreement',
    'mantle.product.Product',
    'mantle.product.category.ProductCategory',
    'mantle.product.feature.ProductFeature',
    'mantle.product.feature.ProductFeatureGroup',
    'moqui.basic.Enumeration',
    'moqui.device.Device',
    'mantle.product.asset.Asset',
    'mantle.work.effort.WorkEffort',
    'mantle.request.requirement.Requirement',
    'moqui.math.GraphVertex',
    'moqui.math.GraphEdge',
    'moqui.math.ct.CategoryObject'
])

function parseRestPk(rest) {
    const out = {}
    if (!rest) return out
    const re = /([A-Za-z0-9_]+):'((?:\\.|[^'])*)'/g
    let m
    while ((m = re.exec(rest)) !== null) {
        out[m[1]] = m[2].replace(/\\'/g, "'").replace(/\\\\/g, '\\')
    }
    if (Object.keys(out).length === 0) throw new Error(`Invalid objectPkRestCombinedValue format: ${rest}`)
    return out
}

function buildPkMap(ec, obj) {
    const entityName = obj.objectEntityName
    if (!entityName) return null
    if (!ALLOWED_ENTITIES.has(entityName))
        throw new Error(`Entity ${entityName} is not in the allowed CategoryObject target list`)
    const ed = ec.entity.getEntityDefinition(entityName)
    if (!ed) throw new Error(`Unknown entity ${entityName}`)
    const pkFields = Array.from(ed.getPkFieldNames())
    if (!pkFields.length) throw new Error(`Entity ${entityName} has no primary key fields`)
    const pkMap = {}
    if (obj.objectPkPrimaryValue == null)
        throw new Error(`CategoryObject ${obj.categoryObjectId} missing primary key value for ${entityName}`)
    pkMap[pkFields[0]] = obj.objectPkPrimaryValue
    if (pkFields.length >= 2) {
        if (obj.objectPkSecondaryValue == null)
            throw new Error(`CategoryObject ${obj.categoryObjectId} missing secondary key value for ${entityName}`)
        pkMap[pkFields[1]] = obj.objectPkSecondaryValue
    }
    if (pkFields.length >= 3) {
        const rest = parseRestPk(obj.objectPkRestCombinedValue)
        for (let i = 2; i < pkFields.length; i++) {
            const k = pkFields[i]
            if (rest[k] == null)
                throw new Error(`CategoryObject ${obj.categoryObjectId} missing key field ${k} in objectPkRestCombinedValue`)
            pkMap[k] = rest[k]
        }
    }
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
    const rows = ec.entity.find('moqui.math.ct.CategoryObject').condition(cond).orderBy('categoryObjectId').list()
    return rows.map(o => ({
        categoryObject: o.getMap(),
        pkMap: o.objectEntityName && ALLOWED_ENTITIES.has(o.objectEntityName) ? buildPkMap(ec, o) : null,
        provenance: provenanceOf(ec, o.categoryObjectId, o.categoryId)
    }))
}

function resolveObject(ec, categoryObjectId) {
    const obj = ec.entity.find('moqui.math.ct.CategoryObject').condition('categoryObjectId', categoryObjectId).one()
    if (!obj) throw new Error(`CategoryObject ${categoryObjectId} not found`)
    const pkMap = buildPkMap(ec, obj)
    let record = null
    if (pkMap) {
        const found = ec.entity.find(obj.objectEntityName).condition(pkMap).one()
        if (!found) throw new Error(`Referenced ${obj.objectEntityName} record not found for ${categoryObjectId}`)
        record = found.getMap()
    }
    return {
        categoryObject: obj.getMap(),
        pkMap,
        record,
        provenance: provenanceOf(ec, obj.categoryObjectId, obj.categoryId)
    }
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

;({findObjects, resolveObject, navigateMorphisms, parseRestPk, buildPkMap})
