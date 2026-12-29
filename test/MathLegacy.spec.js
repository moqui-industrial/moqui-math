/*
 * The rows of the removed entity ApproximatedFunctionDerivative, converted by scripts/convert_function_derivatives.py
 * (docs/DefinitionOwnership.md, Samples): the seed it wrote loads here, twice, and gives the values of the old rows.
 */
const LEGACY = "component://moqui-math/test/fixtures/legacy/"
const S = "moqui.math.MathServices."
const near = (a, b) => Array.isArray(b) ? a.length == b.length && b.every((x, i) => near(a[i], x)) : Math.abs(Number(a) - b) < 1e-9
const text = name => ec.resource.getLocationText(LEGACY + name, false)
const load = xml => ec.entity.makeDataLoader().xmlText(xml).load()
const count = (entity, like, prefix) => ec.entity.find("moqui.math." + entity).condition(like, "like", prefix + "%").count()
const derived = (parentFunctionId, derivativeOrder) => ec.entity.find("moqui.math.ApproximatedFunction")
    .condition({ parentFunctionId, derivativeOrder })
    .condition("approximatedFunctionId", "like", "AFD%").useCache(false).list()[0]
const values = (f, points) => call(S + "evaluate#ApproximatedFunction", { approximatedFunctionId: f.approximatedFunctionId, points }).values

spec({
    setup() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
        // an upgraded database: the old records, without the rows of the entity that is gone
        load(text("function_derivatives.xml").replace(/<moqui\.math\.ApproximatedFunctionDerivative [^>]*>/g, "")
            .replace(/pointTimeOffsetMillis="(\d+)"/g, (_, ms) => `pointTimeOffsetMicros="${ms * 1000}"`))
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

feature("converted derivatives load twice without duplicates and keep abscissa, shape, order and errors", {
    when() {
        const rows = () => [count("ApproximatedFunction", "approximatedFunctionId", "AFD"), count("ApproximatedFunctionSample", "approximatedFunctionId", "AFD"),
            count("VectorComponent", "vectorComponentId", "AFV"), count("MatrixComponent", "matrixComponentId", "AFE")].join()
        load(text("function_derivatives_converted.xml"))
        const first = rows()
        load(text("function_derivatives_converted.xml"))
        const speed = derived("LEG_JOINTS", 1), tangent = derived("LEG_POSE", 1), third = derived("LEG_JOINTS", 3)
        return {
            first, second: rows(), kinds: [speed, third].map(f => f.approximatedFunctionTypeEnumId).join(),
            speed: values(speed, [0, 0.1, 0.3]), tangent: values(tangent, [0, 1, 2]), third: values(third, [0, 1]),
            error: ec.entity.find("moqui.math.MatrixComponent").condition({ matrixId: speed.errorMatrixId, rowIndex: 2, colIndex: 0 }).one().realValue,
            // the old derivative of the original is the one the services compute
            computed: call(S + "derive#ApproximatedFunction", { approximatedFunctionId: "LEG_JOINTS" }).samples.map(s => s.value)
        }
    },
    then({ first, second, kinds, speed, tangent, third, error, computed }) {
        first == "3,8,16,6"
        second == first
        kinds == "AftNumericalDerivative,AftMeasuredDerivative"
        near(speed, [[0, -1], [0.2, -1], [0.6, -1]])
        near(computed, speed)
        near(tangent, [[[1, 0], [0, 0]], [[1, 2], [0, 0]], [[1, 4], [0, 0]]])
        near(third, [[8], [9]])
        near(error, 0.003)
    }
})

feature("a MathModelData has one owner, the model or the definition: a link of both or of neither is refused when it is written (E038, Language.md 8.6)", {
    when() {
        const link = owners => `<entity-facade-xml type="seed">
            <moqui.math.MathModelDef mathModelDefId="OWN_DEF" modelName="OWN_DEF"/>
            <moqui.math.MathModel mathModelId="OWN_MODEL" mathModelDefId="OWN_DEF"/>
            <moqui.math.MathModelData mathModelDataId="OWN_LINK" ${owners} fromDate="2026-01-01 00:00:00"/></entity-facade-xml>`
        const outcome = owners => {
            try {
                load(link(owners))
                call(S + "read#MathModel", { mathModelId: "OWN_MODEL" })
                return "read"
            } catch (e) {
                ec.message.clearErrors()
                return String(e)
            }
        }
        const both = outcome('mathModelId="OWN_MODEL" mathModelDefId="OWN_DEF"')
        ec.entity.find("moqui.math.MathModelData").condition("mathModelDataId", "OWN_LINK").deleteAll()
        const neither = outcome("")
        return { both, neither, definition: outcome('mathModelDefId="OWN_DEF"') }
    },
    then({ both, neither, definition }) {
        both.includes("E038") && both.includes("exactly one owner")
        neither.includes("E038") && neither.includes("exactly one owner")
        definition == "read"
    }
})
