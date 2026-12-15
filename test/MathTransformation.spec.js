/*
 * Models written as records only, with ids that say nothing: no .math, no translator (Language.md 11.5, 11.6).
 * A model runs by its mathModelId; a Transformation runs alone, with no MathModel and no MathModelDef.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

function failure(fn) {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}

const near = (a, b) => Math.abs(a - b) < 1e-9
const load = xml => ec.entity.makeDataLoader().xmlText(xml).load()
const alone = (transformationId, extra) =>
    call("moqui.math.MathServices.run#Transformation", Object.assign({ transformationId }, extra || {}))

// y = A x + b, A = [1 2; 3 4], x = (5, 6), b = (1, 1): y = (18, 40)
const EXPRESSION = `<entity-facade-xml type="seed">
    <moqui.math.Matrix matrixId="88601" symbol="A" rows="2" cols="2" matrixTypeEnumId="MtDense"
        domainSpaceEnumId="Eng2DEuclideanSpace" codomainSpaceEnumId="Eng2DEuclideanSpace"/>
    <moqui.math.MatrixComponent matrixComponentId="88001" matrixId="88601" rowIndex="0" colIndex="0" realValue="1"/>
    <moqui.math.MatrixComponent matrixComponentId="88002" matrixId="88601" rowIndex="0" colIndex="1" realValue="2"/>
    <moqui.math.MatrixComponent matrixComponentId="88003" matrixId="88601" rowIndex="1" colIndex="0" realValue="3"/>
    <moqui.math.MatrixComponent matrixComponentId="88004" matrixId="88601" rowIndex="1" colIndex="1" realValue="4"/>
    <moqui.math.Vector vectorId="88602" symbol="x" dimension="2"/>
    <moqui.math.VectorComponent vectorComponentId="88001" vectorId="88602" dimensionIndex="0" realValue="5"/>
    <moqui.math.VectorComponent vectorComponentId="88002" vectorId="88602" dimensionIndex="1" realValue="6"/>
    <moqui.math.Vector vectorId="88603" symbol="b" dimension="2"/>
    <moqui.math.VectorComponent vectorComponentId="88003" vectorId="88603" dimensionIndex="0" realValue="1"/>
    <moqui.math.VectorComponent vectorComponentId="88004" vectorId="88603" dimensionIndex="1" realValue="1"/>
    <moqui.math.Vector vectorId="88604" symbol="y" dimension="2"/>
    <moqui.math.Transformation transformationId="88700" symbol="y" transformationTypeEnumId="TtTensorAdd" resultVectorId="88604"/>
    <moqui.math.Transformation transformationId="88701" parentTransformationId="88700" transformationTypeEnumId="TtMatrixProduct"/>
    <moqui.math.TransformationOperand transformationId="88700" operandIndex="0" operandTypeEnumId="TotLeftTensor" operandTransformationId="88701"/>
    <moqui.math.TransformationOperand transformationId="88700" operandIndex="1" operandTypeEnumId="TotRightTensor" operandVectorId="88603"/>
    <moqui.math.TransformationOperand transformationId="88701" operandIndex="0" operandTypeEnumId="TotLeftMatrix" operandMatrixId="88601"/>
    <moqui.math.TransformationOperand transformationId="88701" operandIndex="1" operandTypeEnumId="TotRightVector" operandVectorId="88602"/>
</entity-facade-xml>`

// the same expression as the definition of a model
const MODEL = `<entity-facade-xml type="seed">
    <moqui.math.MathModelDef mathModelDefId="88800" modelName="An expression as records" modelTypeEnumId="MmtLinearAlgebra"/>
    <moqui.math.MathModel mathModelId="88900" mathModelDefId="88800"/>
    <moqui.math.MathModelData mathModelDataId="88001" mathModelId="88900" sequenceNum="1" dataTypeEnumId="MmdtTransformation" transformationId="88700"/>
</entity-facade-xml>`

// the eigenvalues of S = [2 1; 1 2] are 1 and 3
const EIGEN = `<entity-facade-xml type="seed">
    <moqui.math.Matrix matrixId="88610" symbol="S" rows="2" cols="2" matrixTypeEnumId="MtDense"
        domainSpaceEnumId="Eng2DEuclideanSpace" codomainSpaceEnumId="Eng2DEuclideanSpace"/>
    <moqui.math.MatrixComponent matrixComponentId="88011" matrixId="88610" rowIndex="0" colIndex="0" realValue="2"/>
    <moqui.math.MatrixComponent matrixComponentId="88012" matrixId="88610" rowIndex="0" colIndex="1" realValue="1"/>
    <moqui.math.MatrixComponent matrixComponentId="88013" matrixId="88610" rowIndex="1" colIndex="0" realValue="1"/>
    <moqui.math.MatrixComponent matrixComponentId="88014" matrixId="88610" rowIndex="1" colIndex="1" realValue="2"/>
    <moqui.math.Matrix matrixId="88611" symbol="V" rows="2" cols="2" matrixTypeEnumId="MtDense"
        domainSpaceEnumId="Eng2DEuclideanSpace" codomainSpaceEnumId="Eng2DEuclideanSpace"/>
    <moqui.math.Matrix matrixId="88612" symbol="L" rows="2" cols="2" matrixTypeEnumId="MtDense"
        domainSpaceEnumId="Eng2DEuclideanSpace" codomainSpaceEnumId="Eng2DEuclideanSpace"/>
    <moqui.math.Transformation transformationId="88710" transformationTypeEnumId="TtEigh"/>
    <moqui.math.TransformationOperand transformationId="88710" operandIndex="0" operandTypeEnumId="TotSingle" operandMatrixId="88610"/>
    <moqui.math.MatrixDecomposition transformationId="88710" leftMatrixId="88611" diagMatrixId="88612"/>
</entity-facade-xml>`

const components = id => ec.entity.find("moqui.math.VectorComponent").condition("vectorId", id)
    .orderBy("dimensionIndex").useCache(false).list().map(c => Number(c.realValue))

feature("a Transformation of the database runs alone, with its values or with the caller's, and writes nothing", {
    when() {
        login("john.doe")
        load(EXPRESSION)
        const runs = ec.entity.find("moqui.math.MathModelRun").count()
        const own = alone("88700")
        const given = alone("88700", { inputs: { x: [1, 0] } })
        const part = alone("88701")
        const reference = alone("88700", { solvingMethodEnumId: "MmsmReference" })
        return { own, given, part, reference, written: components("88604"),
            runs: ec.entity.find("moqui.math.MathModelRun").count() - runs }
    },
    then({ own, given, part, reference, written, runs }) {
        JSON.stringify(own.results) == JSON.stringify({ y: [18, 40] })
        own.engine == "MmsmFaer"
        JSON.stringify(given.results.y) == JSON.stringify([2, 4])
        // no symbol and no result record: its id is its name
        JSON.stringify(part.results) == JSON.stringify({ "88701": [17, 39] })
        reference.engine == "MmsmReference"
        JSON.stringify(reference.results) == JSON.stringify(own.results)
        written.length == 0
        runs == 0
    }
})

feature("persist=true writes the value in the record the Transformation names, in place of the one it had", {
    when() {
        login("john.doe")
        load(EXPRESSION)
        alone("88700", { persist: true, inputs: { x: [1, 0] } })
        const first = components("88604")
        alone("88700", { persist: true })
        const second = components("88604")
        load(EIGEN)
        const eigen = alone("88710", { persist: true })
        const diagonal = ec.entity.find("moqui.math.MatrixComponent").condition("matrixId", "88612").useCache(false).list()
            .filter(c => Number(c.rowIndex) == Number(c.colIndex)).map(c => Number(c.realValue)).sort()
        return { first, second, eigen, diagonal }
    },
    then({ first, second, eigen, diagonal }) {
        JSON.stringify(first) == JSON.stringify([2, 4])
        JSON.stringify(second) == JSON.stringify([18, 40])
        Object.keys(eigen.results).sort().join() == "L,V"
        diagonal.length == 2
        near(diagonal[0], 1)
        near(diagonal[1], 3)
    }
})

feature("a model written as seed XML only, with free ids, runs from the database", {
    when() {
        login("john.doe")
        load(EXPRESSION)
        load(MODEL)
        const r = call("moqui.math.MathServices.run#MathModel", { mathModelId: "88900" })
        const given = call("moqui.math.MathServices.run#MathModel", { mathModelId: "88900", inputs: { b: [0, 0] } })
        return { r, given }
    },
    then({ r, given }) {
        JSON.stringify(r.results) == JSON.stringify({ y: [18, 40] })
        JSON.stringify(given.results.y) == JSON.stringify([17, 39])
        r.mathModelRunId != null
    }
})

feature("what cannot run or be written is an error that says why, and the stored value stays", {
    when() {
        login("john.doe")
        load(EXPRESSION)
        alone("88700", { persist: true })
        const unknown = failure(() => alone("no_such_one"))
        const nowhere = failure(() => alone("88701", { persist: true }))
        const undeclared = failure(() => alone("88700", { inputs: { z: 1 } }))
        const y = ec.entity.find("moqui.math.Vector").condition("vectorId", "88604").useCache(false).one()
        y.dimension = 3
        y.update()
        const size = failure(() => alone("88700", { persist: true, inputs: { x: [1, 0] } }))
        y.dimension = 2
        y.update()
        const kept = components("88604")
        login("joe@public.com")
        const refused = failure(() => alone("88700"))
        return { unknown, nowhere, undeclared, size, kept, refused }
    },
    then({ unknown, nowhere, undeclared, size, kept, refused }) {
        unknown.includes("E016: transformationId no_such_one not found")
        nowhere.includes("the Transformation 88701 names no record for its result `88701`")
        undeclared.includes("symbol `z` not declared")
        size.includes("its shape is [2], the record's is [3]")
        JSON.stringify(kept) == JSON.stringify([18, 40])
        refused.includes("MATH_MODEL_RUN")
    }
})
