const S = 'moqui.math.CategoryServices.'
const failure = fn => {
    try { fn(); return null }
    catch (e) { ec.message.clearErrors(); return String(e.message || e) }
}

spec({
    setup() { ec.artifactExecution.disableAuthz(); login('john.doe') },
    cleanup() { ec.artifactExecution.enableAuthz() }
})

feature('CategoryServices bulk-read, tuple resolution (1, 2, 3+ keys with separators), and allowlist', {
    when() {
        const create = (entity, fields) => ec.entity.makeValue(entity).setAll(fields).create()
        const catId = 'MATH_CAT_QUERY_SPEC'
        create('moqui.math.ct.Category', {categoryId: catId, categoryTypeEnumId: 'CtSmall', categoryName: 'Query spec'})
        create('mantle.product.category.ProductCategory', {productCategoryId: 'MATH_PC_SPEC', categoryName: 'Spec category'})
        create('mantle.party.agreement.Agreement', {agreementId: 'MATH_AGR_SPEC', description: 'Spec agreement'})
        create('mantle.party.agreement.AgreementItem', {agreementId: 'MATH_AGR_SPEC', agreementItemSeqId: '01', itemTitle: 'Item 1'})
        create('mantle.product.Product', {productId: 'MATH_PROD_SPEC', productTypeEnumId: 'PtAsset', productName: 'Spec prod'})
        create('mantle.product.category.ProductCategoryMember', {productCategoryId: 'MATH_PC_SPEC', productId: 'MATH_PROD_SPEC', fromDate: '2026-01-01 00:00:00'})
        // 3rd key entity with separator inside value: ProductAssoc (productId, toProductId, productAssocTypeEnumId, fromDate)
        create('mantle.product.Product', {productId: 'MATH_PROD_B:1', productTypeEnumId: 'PtAsset', productName: 'B'})
        // Enumeration (1-key), AgreementItem (2-key), PartyRole (2-key) and GraphVertex (1-key)
        create('moqui.math.ct.CategoryObject', {categoryId: catId, categoryObjectId: 'OBJ_1KEY', objectTypeEnumId: 'CmpCotApplicability',
            objectEntityName: 'mantle.product.category.ProductCategory', objectPkPrimaryValue: 'MATH_PC_SPEC'})
        create('moqui.math.ct.CategoryObject', {categoryId: catId, categoryObjectId: 'OBJ_2KEY', objectTypeEnumId: 'CmpCotApplicability',
            objectEntityName: 'mantle.party.agreement.AgreementItem', objectPkPrimaryValue: 'MATH_AGR_SPEC', objectPkSecondaryValue: '01'})
        create('moqui.math.ct.CategoryObject', {categoryId: catId, categoryObjectId: 'OBJ_3KEY', objectTypeEnumId: 'CmpCotApplicability',
            objectEntityName: 'mantle.product.Product', objectPkPrimaryValue: 'MATH_PROD_B:1'})
        create('moqui.math.ct.CategoryObject', {categoryId: catId, categoryObjectId: 'OBJ_MISSING', objectTypeEnumId: 'CmpCotApplicability',
            objectEntityName: 'mantle.product.Product', objectPkPrimaryValue: 'NO_SUCH_PRODUCT'})
        create('moqui.math.ct.CategoryObject', {categoryId: catId, categoryObjectId: 'OBJ_DISALLOWED', objectTypeEnumId: 'CmpCotApplicability',
            objectEntityName: 'moqui.security.UserAccount', objectPkPrimaryValue: 'EX_JOHN_DOE'})
        create('moqui.math.ct.Morphism', {morphismId: 'MATH_M_SPEC', categoryId: catId, morphismTypeEnumId: 'MtGeneral',
            morphismName: 'Links to item', sourceObjectId: 'OBJ_1KEY', targetObjectId: 'OBJ_2KEY'})

        const found = call(S + 'find#CategoryObjects', {categoryId: catId})
        const res1 = call(S + 'resolve#CategoryObject', {categoryObjectId: 'OBJ_1KEY'})
        const res2 = call(S + 'resolve#CategoryObject', {categoryObjectId: 'OBJ_2KEY'})
        const res3 = call(S + 'resolve#CategoryObject', {categoryObjectId: 'OBJ_3KEY'})
        const nav = call(S + 'navigate#CategoryMorphisms', {categoryId: catId, sourceObjectId: 'OBJ_1KEY'})
        const missingErr = failure(() => call(S + 'resolve#CategoryObject', {categoryObjectId: 'OBJ_MISSING'}))
        const disallowedErr = failure(() => call(S + 'resolve#CategoryObject', {categoryObjectId: 'OBJ_DISALLOWED'}))

        // 3rd key parsing with separators via parseRestPk
        const q = ec.resource.script('component://moqui-math/service/moqui/math/CategoryObjectQuery.js')
        const parsedRest = q.parseRestPk("productAssocTypeEnumId:'Pat:Sub,1',fromDate:'2026-01-01 00:00:00'")

        ec.artifactExecution.enableAuthz()
        ec.user.logoutUser()
        const authErr = failure(() => call(S + 'resolve#CategoryObject', {categoryObjectId: 'OBJ_1KEY'}))
        ec.message.clearErrors()
        login('john.doe')
        ec.artifactExecution.disableAuthz()

        return {found, res1, res2, res3, nav, missingErr, disallowedErr, parsedRest, authErr}
    },
    then({found, res1, res2, res3, nav, missingErr, disallowedErr, parsedRest, authErr}) {
        found.objects.length === 5
        res1.record.productCategoryId === 'MATH_PC_SPEC'
        res2.record.agreementId === 'MATH_AGR_SPEC' && res2.record.agreementItemSeqId === '01'
        res3.record.productId === 'MATH_PROD_B:1'
        nav.morphisms.length === 1 && nav.morphisms[0].targetObject.categoryObjectId === 'OBJ_2KEY'
        missingErr != null
        disallowedErr != null
        parsedRest.productAssocTypeEnumId === 'Pat:Sub,1'
        authErr != null
    }
})
