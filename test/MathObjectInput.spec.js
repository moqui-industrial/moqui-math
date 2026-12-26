/*
 * A record of Moqui as an input (Language.md 11.17; CompositionPlan B5, MC31): a role declared by `let c be an
 * object`, its CategoryObject given by the model, a projection read at each run with the user of the run. The pairs of
 * B5 stay apart when the models are read back from the database alone.
 */
const S = 'moqui.math.MathServices.'
const CAT = 'MATH_OBJ_IN_SPEC'
const CAT_B = 'MATH_OBJ_IN_SPEC_B'

const failure = fn => {
    try { fn() } catch (e) { ec.message.clearErrors(); return String(e.message || e) }
    const errors = ec.message.hasError() ? ec.message.getErrorsString() : null
    ec.message.clearErrors()
    return errors
}
const put = (entity, fields) => ec.entity.makeValue(entity).setAll(fields).createOrUpdate()
const object = (id, category, entity, pk1, pk2) => put('moqui.math.ct.CategoryObject', {categoryId: category,
    categoryObjectId: id, objectTypeEnumId: 'CmpCotApplicability', objectEntityName: entity,
    objectPkPrimaryValue: pk1, objectPkSecondaryValue: pk2 || null, objectPkRestCombinedValue: null})
const conversion = (id, factor, offset) => put('moqui.basic.UomConversion', {uomConversionId: id, uomId: 'LEN_in',
    toUomId: 'LEN_cm', conversionFactor: factor, conversionOffset: offset})
const runOf = id => ec.entity.find('moqui.math.MathModelRun').condition('mathModelRunId', id).useCache(false).one()
const objectsOf = r => JSON.parse(runOf(r.mathModelRunId).parameters).objects

/* The records every feature reads, written again before each so that the features do not depend on their order. */
function fixtures() {
    for (const [id, name] of [[CAT, 'Object input spec'], [CAT_B, 'Object input spec, second category']])
        put('moqui.math.ct.Category', {categoryId: id, categoryTypeEnumId: 'CtSmall', categoryName: name})
    conversion('MATH_OBJ_IN_A', 2, 1)
    conversion('MATH_OBJ_IN_B', 3, 5)
    object('ObjIn_A', CAT, 'moqui.basic.UomConversion', 'MATH_OBJ_IN_A')
    object('ObjIn_B', CAT, 'moqui.basic.UomConversion', 'MATH_OBJ_IN_B')
    // the same record in a second category, as its own object
    object('ObjIn_A_InB', CAT_B, 'moqui.basic.UomConversion', 'MATH_OBJ_IN_A')
    object('ObjIn_Role', CAT, null, null)
    put('mantle.party.agreement.Agreement', {agreementId: 'MATH_OBJ_IN_AGR', description: 'Object input agreement'})
    put('mantle.party.agreement.AgreementItem', {agreementId: 'MATH_OBJ_IN_AGR', agreementItemSeqId: '01',
        itemTitle: 'Article 1', itemText: 'The body of article 1'})
    object('ObjIn_Art', CAT, 'mantle.party.agreement.AgreementItem', 'MATH_OBJ_IN_AGR', '01')
}

spec({
    setup() { ec.artifactExecution.disableAuthz(); fixtures() },
    cleanup() { ec.artifactExecution.enableAuthz() }
})

const CONVERTED = `definition ObjInConverted "A length through a conversion of the database" : LinearAlgebra
  let c be an object
  let x ∈ ℝ
  y ≔ Factor(c) x + Offset(c)

model obj_in_first ≔ ObjInConverted
  where c = "ObjIn_A", x = 2

model obj_in_second ≔ ObjInConverted
  where c = "ObjIn_B", x = 2

model obj_in_scoped ≔ ObjInConverted
  where c = "ObjIn_A_InB", x = 2
`

feature('a projection of the record of a role is a number of the model, from the text and from the database alone', {
    when() {
        login('john.doe')
        const fromText = call(S + 'run#MathModel', {text: CONVERTED, modelName: 'obj_in_first', outputs: ['y']})
        const loaded = call(S + 'load#Math', {text: CONVERTED, persist: true, replace: true})
        const first = call(S + 'run#MathModel', {mathModelId: 'obj_in_first', outputs: ['y']})
        const second = call(S + 'run#MathModel', {mathModelId: 'obj_in_second', outputs: ['y']})
        const closure = JSON.parse(call(S + 'read#MathModel', {mathModelId: 'obj_in_second'}).canonical)
        return {fromText, loaded, first, second, closure, objects: objectsOf(first)}
    },
    then({fromText, loaded, first, second, closure, objects}) {
        // 2·2 + 1 and 3·2 + 5, by hand
        Number(fromText.results.y) == 5
        Number(first.results.y) == 5
        Number(second.results.y) == 11
        loaded.mathModelIds.length == 3
        // the object is a Parameter of the model, the projection a Parameter of the ParameterDef Factor
        closure['moqui.math.Parameter']['obj_in_second.c'].categoryObjectId == 'ObjIn_B'
        Object.values(closure['moqui.math.Parameter']).some(p => p.parameterDefId == 'Factor')
        Object.values(closure['moqui.math.Transformation']).filter(t => t.transformationTypeEnumId == 'TtObjectProjection').length == 2
        // what each projection read, without its value
        objects.length == 2
        objects.every(o => o.role == 'c' && o.categoryObjectId == 'ObjIn_A' && o.categoryId == CAT)
        objects.every(o => o.entity == 'moqui.basic.UomConversion' && /^[0-9a-f]{64}$/.test(o.sha256))
        objects.map(o => o.projection).sort().join() == 'Factor,Offset'
    }
})

feature('two objects in the two places of a subtraction stay in their order', {
    when() {
        login('john.doe')
        const text = `definition ObjInOrder : LinearAlgebra
  let a, b be objects
  d ≔ Factor(a) − Factor(b)

model obj_in_ab ≔ ObjInOrder
  where a = "ObjIn_A", b = "ObjIn_B"

model obj_in_ba ≔ ObjInOrder
  where a = "ObjIn_B", b = "ObjIn_A"
`
        call(S + 'load#Math', {text, persist: true, replace: true})
        return {
            ab: call(S + 'run#MathModel', {mathModelId: 'obj_in_ab', outputs: ['d']}),
            ba: call(S + 'run#MathModel', {mathModelId: 'obj_in_ba', outputs: ['d']})
        }
    },
    then({ab, ba}) {
        Number(ab.results.d) == -1
        Number(ba.results.d) == 1
    }
})

feature('the title and the body of one article are two projections, and the texts go to the results, not to the run', {
    when() {
        login('john.doe')
        const text = `definition ObjInArticle : LinearAlgebra
  let article be an object
  t ≔ Title(article)
  u ≔ Body(article)

model obj_in_article ≔ ObjInArticle
  where article = "ObjIn_Art"
`
        call(S + 'load#Math', {text, persist: true, replace: true})
        const r = call(S + 'run#MathModel', {mathModelId: 'obj_in_article'})
        const closure = JSON.parse(call(S + 'read#MathModel', {mathModelId: 'obj_in_article'}).canonical)
        const named = Object.values(closure['moqui.math.Parameter']).map(p => p.parameterDefId)
        return {r, run: runOf(r.mathModelRunId), named, objects: objectsOf(r)}
    },
    then({r, run, named, objects}) {
        r.results.t == 'Article 1'
        r.results.u == 'The body of article 1'
        named.includes('Title')
        named.includes('Body')
        // the run keeps a digest of each text, never the text
        !String(run.results || '').includes('article 1')
        !String(run.parameters).includes('article 1')
        objects.map(o => o.projection).sort().join() == 'Body,Title'
        objects.every(o => o.entity == 'mantle.party.agreement.AgreementItem')
    }
})

feature('a record changed between two runs gives another number and another digest', {
    when() {
        login('john.doe')
        call(S + 'load#Math', {text: CONVERTED, persist: true, replace: true})
        const before = call(S + 'run#MathModel', {mathModelId: 'obj_in_first', outputs: ['y']})
        conversion('MATH_OBJ_IN_A', 4, 1)
        let after
        try { after = call(S + 'run#MathModel', {mathModelId: 'obj_in_first', outputs: ['y']}) }
        finally { conversion('MATH_OBJ_IN_A', 2, 1) }
        const factor = r => objectsOf(r).find(o => o.projection == 'Factor').sha256
        const offset = r => objectsOf(r).find(o => o.projection == 'Offset').sha256
        return {before, after, factors: [factor(before), factor(after)], offsets: [offset(before), offset(after)]}
    },
    then({before, after, factors, offsets}) {
        Number(before.results.y) == 5
        // 4·2 + 1
        Number(after.results.y) == 9
        factors[0] != factors[1]
        offsets[0] == offsets[1]
    }
})

feature('one record in two categories is two objects; one function of shared weights applied to two projections', {
    when() {
        login('john.doe')
        call(S + 'load#Math', {text: CONVERTED, persist: true, replace: true})
        const scoped = call(S + 'run#MathModel', {mathModelId: 'obj_in_scoped', outputs: ['y']})
        const text = `definition ObjInShared : LinearAlgebra
  let a, b be objects
  let w ∈ ℝ
  g(v) ≔ w v
  y ≔ g(Factor(a)) + g(Factor(b))

model obj_in_shared ≔ ObjInShared
  where a = "ObjIn_A", b = "ObjIn_B", w = 10
`
        const shared = call(S + 'run#MathModel', {text, outputs: ['y']})
        return {scoped, shared, categories: objectsOf(scoped).map(o => o.categoryId)}
    },
    then({scoped, shared, categories}) {
        Number(scoped.results.y) == 5
        categories.every(c => c == CAT_B)
        // 10·2 + 10·3
        Number(shared.results.y) == 50
    }
})

feature('an object that cannot be read is E037 and gives no number; a role, a text or a number in the wrong place is M043', {
    when() {
        login('john.doe')
        const model = (object, projection) => `definition ObjInBad : LinearAlgebra
  let c be an object
  y ≔ ${projection}(c) + 1

model obj_in_bad ≔ ObjInBad
  where c = "${object}"
`
        const run = (object, projection) => failure(() => call(S + 'run#MathModel', {text: model(object, projection), outputs: ['y']}))
        const check = text => {
            const r = call(S + 'check#Math', {text})
            return (r.diagnostics || []).map(d => d.code).join()
        }
        return {
            missing: run('ObjIn_None', 'Factor'),
            notAdmitted: run('ObjIn_Art', 'Factor'),
            role: run('ObjIn_Role', 'Factor'),
            textual: failure(() => call(S + 'run#MathModel', {text: CONVERTED,
                modelName: 'obj_in_first', inputs: {c: 'ObjIn_B'}, outputs: ['y']})),
            roleInExpression: check(`definition ObjInM1 : LinearAlgebra
  let c be an object
  y ≔ c + 1
`),
            textInExpression: check(`definition ObjInM2 : LinearAlgebra
  let c be an object
  y ≔ Body(c) + 1
`),
            ofNumber: check(`definition ObjInM3 : LinearAlgebra
  let x ∈ ℝ
  y ≔ Factor(x)
`)
        }
    },
    then({missing, notAdmitted, role, textual, roleInExpression, textInExpression, ofNumber}) {
        missing.includes('E037') && missing.includes('ObjIn_None')
        // an article admits no factor, and its text is never told
        notAdmitted.includes('E037') && !notAdmitted.includes('article 1')
        role.includes('E037')
        // a run's input does not give the object of a role
        textual.includes('E037')
        roleInExpression.includes('M043')
        textInExpression.includes('M043')
        ofNumber.includes('M043')
    }
})
