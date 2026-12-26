/*
 * Reading the record a CategoryObject refers to (docs/CategoryObjects.md; CompositionPlan B2-B3, MC20-MC26): the
 * entities and projections the components admit in their MoquiConf.xml, the key read as the framework writes it, the
 * permission of the source held at each call.
 */
const S = 'moqui.math.CategoryServices.'
const CAT = 'MATH_CAT_QUERY_SPEC'
const READER = 'CoRes_Reader'
const OTHER = 'CoRes_Other'
const GROUP = 'CoRes_Readers'

const failure = fn => {
    try { fn() } catch (e) { ec.message.clearErrors(); return String(e.message || e) }
    const errors = ec.message.hasError() ? ec.message.getErrorsString() : null
    ec.message.clearErrors()
    return errors
}
const put = (entity, fields) => ec.entity.makeValue(entity).setAll(fields).createOrUpdate()
const object = (id, fields) => put('moqui.math.ct.CategoryObject', {categoryId: CAT, categoryObjectId: id,
    objectTypeEnumId: 'CmpCotApplicability', objectEntityName: null, objectPkPrimaryValue: null,
    objectPkSecondaryValue: null, objectPkRestCombinedValue: null, ...fields})
const resolve = (id, more) => call(S + 'resolve#CategoryObject', {categoryObjectId: id, ...(more || {})})
const as = (user, fn) => {
    ec.user.internalLoginUser(user)
    try { return fn() } finally { ec.user.logoutLocal() }
}

function ensureUsers() {
    put('moqui.security.UserGroup', {userGroupId: GROUP, description: 'Category object readers'})
    put('moqui.security.UserGroupPermission', {userGroupPermissionId: 'CoRes_UGP', userGroupId: GROUP,
        userPermissionId: 'MATH_MODEL_RUN', fromDate: 0, thruDate: null})
    for (const [userId, username] of [['CoRes_U', READER], ['CoRes_O', OTHER]])
        put('moqui.security.UserAccount', {userId, username, userFullName: username, disabled: 'N'})
    membership(null)
}

/* The one membership of the reader in the group, ended at thru or open; written once, then only its end changes. */
function membership(thru) {
    const row = ec.entity.find('moqui.security.UserGroupMember').condition({userGroupId: GROUP, userId: 'CoRes_U'}).useCache(false).one()
    if (!row) ec.entity.makeValue('moqui.security.UserGroupMember').setAll({userGroupId: GROUP, userId: 'CoRes_U', fromDate: 0, thruDate: thru}).create()
    else if (String(row.thruDate) !== String(thru)) { row.set('thruDate', thru); row.update() }
}

/* The records every feature reads, written again before each so that the features do not depend on their order. */
function fixtures() {
    ensureUsers()
    put('moqui.math.ct.Category', {categoryId: CAT, categoryTypeEnumId: 'CtSmall', categoryName: 'Query spec'})
    put('moqui.basic.EnumerationType', {enumTypeId: 'CoResType', description: 'Resolver spec'})
    put('moqui.basic.Enumeration', {enumId: '007', enumTypeId: 'CoResType', description: 'seven with zeros'})
    put('moqui.basic.Enumeration', {enumId: '7', enumTypeId: 'CoResType', description: 'seven'})
    put('moqui.basic.Enumeration', {enumId: '0', enumTypeId: 'CoResType', description: 'zero'})
    object('CoRes_007', {objectEntityName: 'moqui.basic.Enumeration', objectPkPrimaryValue: '007'})
    put('mantle.party.agreement.Agreement', {agreementId: 'MATH_AGR_SPEC', description: 'Spec agreement'})
    put('mantle.party.agreement.AgreementItem', {agreementId: 'MATH_AGR_SPEC', agreementItemSeqId: '01',
        itemTitle: 'Article 1', itemText: 'The body of article 1'})
    put('mantle.party.agreement.AgreementItem', {agreementId: 'MATH_AGR_SPEC', agreementItemSeqId: '02',
        itemTitle: 'Article 2', itemText: 'The body of article 2'})
    object('CoRes_Art', {objectEntityName: 'mantle.party.agreement.AgreementItem',
        objectPkPrimaryValue: 'MATH_AGR_SPEC', objectPkSecondaryValue: '01'})
}

spec({
    setup() { ec.artifactExecution.disableAuthz(); fixtures() },
    cleanup() { ec.artifactExecution.enableAuthz() }
})

feature('the admitted sources come from the confs of the components, each with its permission and projections', {
    when() {
        const sources = call(S + 'get#CategoryObjectSources', {}).sources
        return {byEntity: Object.fromEntries(sources.map(s => [s.entity, s]))}
    },
    then({byEntity}) {
        byEntity['moqui.basic.Enumeration'].permission === 'MATH_MODEL_RUN'
        byEntity['moqui.basic.Enumeration'].projections.description[0] === 'description'
        // admitted by mantle-compliance and moqui-device, in their own MoquiConf.xml
        byEntity['mantle.party.agreement.AgreementItem'].projections.body[0] === 'itemText'
        byEntity['moqui.device.Device'] != null
        byEntity['moqui.security.UserAccount'] == null
    }
})

feature('a single key keeps its leading zeros, and the key 0 is a key (MC20)', {
    when() {
        object('CoRes_0', {objectEntityName: 'moqui.basic.Enumeration', objectPkPrimaryValue: '0'})
        return as(READER, () => ({
            zeros: resolve('CoRes_007', {projection: 'description'}),
            zero: resolve('CoRes_0', {projection: 'description', categoryId: CAT}),
            wrongCategory: failure(() => resolve('CoRes_007', {categoryId: 'MATH_CAT_OTHER'}))
        }))
    },
    then({zeros, zero, wrongCategory}) {
        zeros.record.enumId === '007' && zeros.value.description === 'seven with zeros'
        Object.keys(zeros.record).length === 1
        zeros.source.entity === 'moqui.basic.Enumeration' && zeros.source.projection === 'description'
        zero.record.enumId === '0' && zero.value.description === 'zero'
        wrongCategory.includes('not an object of the category MATH_CAT_OTHER')
    }
})

feature('two keys read the exact article, and a reversed or incomplete key is refused (MC21)', {
    when() {
        object('CoRes_ArtReversed', {objectEntityName: 'mantle.party.agreement.AgreementItem',
            objectPkPrimaryValue: '01', objectPkSecondaryValue: 'MATH_AGR_SPEC'})
        object('CoRes_ArtHalf', {objectEntityName: 'mantle.party.agreement.AgreementItem', objectPkPrimaryValue: 'MATH_AGR_SPEC'})
        return as(READER, () => ({
            body: resolve('CoRes_Art', {projection: 'body'}),
            title: resolve('CoRes_Art', {projection: 'title'}),
            bare: resolve('CoRes_Art'),
            reversed: failure(() => resolve('CoRes_ArtReversed', {projection: 'body'})),
            half: failure(() => resolve('CoRes_ArtHalf'))
        }))
    },
    then({body, title, bare, reversed, half}) {
        body.record.agreementId === 'MATH_AGR_SPEC' && body.record.agreementItemSeqId === '01'
        body.value.itemText === 'The body of article 1' && body.value.itemTitle === undefined
        title.value.itemTitle === 'Article 1' && title.value.itemText === undefined
        bare.value == null && bare.record.itemText === undefined && bare.record.itemTitle === undefined
        reversed.includes('is not found')
        half.includes('no value for the key field agreementItemSeqId')
    }
})

feature('two articles with the same sequence number in two agreements are two records (MC21, NotationPlan N7.2)', {
    when() {
        put('mantle.party.agreement.Agreement', {agreementId: 'MATH_AGR_SPEC2', description: 'Second spec agreement'})
        put('mantle.party.agreement.AgreementItem', {agreementId: 'MATH_AGR_SPEC2', agreementItemSeqId: '01',
            itemTitle: 'Article 1 of the second agreement', itemText: 'Another body'})
        object('CoRes_Art2', {objectEntityName: 'mantle.party.agreement.AgreementItem',
            objectPkPrimaryValue: 'MATH_AGR_SPEC2', objectPkSecondaryValue: '01'})
        return as(READER, () => ({
            first: resolve('CoRes_Art', {projection: 'title'}),
            second: resolve('CoRes_Art2', {projection: 'title'})
        }))
    },
    then({first, second}) {
        first.record.agreementId === 'MATH_AGR_SPEC' && second.record.agreementId === 'MATH_AGR_SPEC2'
        first.record.agreementItemSeqId === '01' && second.record.agreementItemSeqId === '01'
        first.value.itemTitle === 'Article 1'
        second.value.itemTitle === 'Article 1 of the second agreement'
    }
})

feature('a key of four fields reads back punctuation, quotes and Unicode written as the framework writes them (MC22)', {
    when() {
        const q = ec.resource.script('component://moqui-math/service/moqui/math/CategoryObjectQuery.js')
        const names = Array.from(ec.entity.getEntityDefinition('moqui.basic.LocalizedEntityField').getPkFieldNames())
        const key = {entityName: 'moqui.basic.Enumeration', fieldName: 'description', pkValue: "CoRes:1,ü'x é", locale: 'it'}
        put('moqui.basic.LocalizedEntityField', {...key, localized: 'sette, con apostrofo'})
        const rest = q.restPkOf(names.slice(2), key)
        object('CoRes_Lef', {objectEntityName: 'moqui.basic.LocalizedEntityField', objectPkPrimaryValue: key.entityName,
            objectPkSecondaryValue: key.fieldName, objectPkRestCombinedValue: rest})
        const read = as(READER, () => resolve('CoRes_Lef', {projection: 'localized'}))
        return {names, rest, read, parsed: q.parseRestPk(rest, names.slice(2))}
    },
    then({names, rest, read, parsed}) {
        names.join(',') === 'entityName,fieldName,pkValue,locale'
        rest === "pkValue:'CoRes:1,ü'x é',locale:'it'"
        parsed.pkValue === "CoRes:1,ü'x é" && parsed.locale === 'it'
        read.record.pkValue === "CoRes:1,ü'x é" && read.record.locale === 'it'
        read.value.localized === 'sette, con apostrofo'
    }
})

feature('a key given twice, unknown, missing, added or ambiguous is refused before any record is read (MC23)', {
    when() {
        const q = ec.resource.script('component://moqui-math/service/moqui/math/CategoryObjectQuery.js')
        const names = ['pkValue', 'locale']
        const bad = {
            twice: "pkValue:'a',pkValue:'b'",
            unknown: "pkVal:'a',locale:'it'",
            missing: "pkValue:'a'",
            added: "pkValue:'a',locale:'it',extra:'1'",
            ambiguous: "pkValue:'a',locale:'b',locale:'it'",
            unquoted: "pkValue:'a',locale:'it"
        }
        const parse = Object.fromEntries(Object.entries(bad).map(([k, v]) => [k, failure(() => q.parseRestPk(v, names))]))
        // records that would exist if read: the refusal is of the key, never "not found"
        object('CoRes_Lef2', {objectEntityName: 'moqui.basic.LocalizedEntityField', objectPkPrimaryValue: 'moqui.basic.Enumeration',
            objectPkSecondaryValue: 'description', objectPkRestCombinedValue: bad.added})
        object('CoRes_EnumTwo', {objectEntityName: 'moqui.basic.Enumeration', objectPkPrimaryValue: '007', objectPkSecondaryValue: 'x'})
        object('CoRes_EnumRest', {objectEntityName: 'mantle.party.agreement.AgreementItem', objectPkPrimaryValue: 'MATH_AGR_SPEC',
            objectPkSecondaryValue: '01', objectPkRestCombinedValue: "x:'1'"})
        return as(READER, () => ({
            parse,
            added: failure(() => resolve('CoRes_Lef2')),
            secondOfOne: failure(() => resolve('CoRes_EnumTwo')),
            restOfTwo: failure(() => resolve('CoRes_EnumRest')),
            found: call(S + 'find#CategoryObjects', {categoryId: CAT}).objects
        }))
    },
    then({parse, added, secondOfOne, restOfTwo, found}) {
        parse.twice.includes('does not give the key field locale')
        parse.unknown.includes('does not give the key field pkValue')
        parse.missing.includes('does not give the key field locale')
        parse.added.includes('more fields than the key')
        parse.ambiguous.includes('ambiguous')
        parse.unquoted.includes('with a quote')
        added.includes('more fields than the key') && !added.includes('not found')
        secondOfOne.includes('a key of one field')
        restOfTwo.includes('more key values than the key')
        // one bad object does not hide the others
        found.find(o => o.categoryObject.categoryObjectId === 'CoRes_EnumTwo').problem.includes('a key of one field')
        found.find(o => o.categoryObject.categoryObjectId === 'CoRes_007').pkMap.enumId === '007'
    }
})

feature('a role has no record: it is valid, and asking it for a value is refused (MC24)', {
    when() {
        object('CoRes_Role', {objectName: 'An input of a model'})
        return as(READER, () => ({
            role: resolve('CoRes_Role', {categoryId: CAT}),
            value: failure(() => resolve('CoRes_Role', {projection: 'description'}))
        }))
    },
    then({role, value}) {
        role.abstract === true && role.record == null && role.value == null
        value.includes('is a role with no record')
    }
})

feature('an entity or a projection not admitted is refused, and the refusal holds nothing of the record (MC25)', {
    when() {
        object('CoRes_User', {objectEntityName: 'moqui.security.UserAccount', objectPkPrimaryValue: 'CoRes_U'})
        return as(READER, () => ({
            entity: failure(() => resolve('CoRes_User')),
            projection: failure(() => resolve('CoRes_Art', {projection: 'secret'}))
        }))
    },
    then({entity, projection}) {
        entity.includes('moqui.security.UserAccount is not admitted') && !entity.includes(READER)
        projection.includes('The projection secret is not admitted') && !projection.includes('The body of article 1')
    }
})

feature('the permission of a source is asked at each call: taken away, it is refused for this user and the next (MC26)', {
    when() {
        const before = as(READER, () => resolve('CoRes_Art', {projection: 'body'}))
        const other = as(OTHER, () => failure(() => resolve('CoRes_Art', {projection: 'body'})))
        membership(ec.user.nowTimestamp)
        const after = as(READER, () => failure(() => resolve('CoRes_Art', {projection: 'body'})))
        const otherAfter = as(OTHER, () => failure(() => resolve('CoRes_Art', {projection: 'body'})))
        membership(null)
        return {before, other, after, otherAfter}
    },
    then({before, other, after, otherAfter}) {
        before.value.itemText === 'The body of article 1'
        other.includes('needs the permission MATH_MODEL_RUN') && !other.includes('The body of article 1')
        after.includes('needs the permission MATH_MODEL_RUN')
        otherAfter.includes('needs the permission MATH_MODEL_RUN')
    }
})

feature('morphisms are navigated from an object to their targets and edges', {
    when() {
        put('mantle.product.category.ProductCategory', {productCategoryId: 'MATH_PC_SPEC', categoryName: 'Spec category'})
        object('CoRes_Cat', {objectEntityName: 'mantle.product.category.ProductCategory', objectPkPrimaryValue: 'MATH_PC_SPEC'})
        put('moqui.math.ct.Morphism', {morphismId: 'MATH_M_SPEC', categoryId: CAT, morphismTypeEnumId: 'MtGeneral',
            morphismName: 'Links to item', sourceObjectId: 'CoRes_Cat', targetObjectId: 'CoRes_Art'})
        return {nav: call(S + 'navigate#CategoryMorphisms', {categoryId: CAT, sourceObjectId: 'CoRes_Cat'})}
    },
    then({nav}) {
        nav.morphisms.length === 1 && nav.morphisms[0].targetObject.categoryObjectId === 'CoRes_Art'
    }
})

feature('a ProductCategory is the one record, never the products in it (MC30)', {
    when() {
        put('mantle.product.category.ProductCategory', {productCategoryId: 'MATH_PC_SPEC', categoryName: 'Spec category'})
        put('mantle.product.Product', {productId: 'MATH_PROD_SPEC', productTypeEnumId: 'PtAsset', productName: 'Spec prod'})
        if (!ec.entity.find('mantle.product.category.ProductCategoryMember').condition({productCategoryId: 'MATH_PC_SPEC', productId: 'MATH_PROD_SPEC'}).useCache(false).list().length)
            put('mantle.product.category.ProductCategoryMember', {productCategoryId: 'MATH_PC_SPEC', productId: 'MATH_PROD_SPEC', fromDate: '2026-01-01 00:00:00'})
        object('CoRes_Cat', {objectEntityName: 'mantle.product.category.ProductCategory', objectPkPrimaryValue: 'MATH_PC_SPEC'})
        return as(READER, () => ({read: resolve('CoRes_Cat', {projection: 'name'})}))
    },
    then({read}) {
        Object.keys(read.record).join(',') === 'productCategoryId' && read.record.productCategoryId === 'MATH_PC_SPEC'
        Object.keys(read.value).join(',') === 'categoryName' && read.value.categoryName === 'Spec category'
        JSON.stringify(read).includes('MATH_PROD_SPEC') === false
    }
})
