/*
 * Calculus on sampled functions (docs/SampledFunctions.md). The samples are those of polynomials, so that every
 * expected value is computed by hand; the comparison with NumPy and SciPy is in crates/math-engines/tests/sampled.rs.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
        ec.entity.makeDataLoader().xmlText(DATA).load()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const header = (id, codomain, extra) => `<moqui.math.ApproximatedFunction approximatedFunctionId="${id}"
    vectorSpaceEnumId="Eng2DEuclideanSpace" codomainTypeEnumId="${codomain}" dataStorageEnumId="AfdsPointTable" ${extra || ""}/>`
const vector = (id, values) => `<moqui.math.Vector vectorId="${id}" dimension="${values.length}"/>` + values.map((v, i) =>
    `<moqui.math.VectorComponent vectorComponentId="${id}_${i}" vectorId="${id}" dimensionIndex="${i}" realValue="${v}"/>`).join("")
const sample = (id, n, values, extra) => vector(`${id}_${n}`, values) + `<moqui.math.ApproximatedFunctionSample
    approximatedFunctionId="${id}" approximatedFunctionSampleId="P${n}" sampleCode="P${n}" sequenceNum="${n}"
    sampleVectorId="${id}_${n}" ${extra || ""}/>`
const curve = (id, rows, extra) => header(id, "AfctScalar", extra) + rows.map((r, i) => sample(id, i + 1, r)).join("")
const matrix = (id, values) => `<moqui.math.Matrix matrixId="${id}" rows="2" cols="2" matrixTypeEnumId="MtDense"
    domainSpaceEnumId="Eng2DEuclideanSpace" codomainSpaceEnumId="Eng2DEuclideanSpace"/>` + values.map((v, i) =>
    `<moqui.math.MatrixComponent matrixComponentId="${id}_${i}" matrixId="${id}" rowIndex="${Math.floor(i / 2)}" colIndex="${i % 2}" realValue="${v}"/>`).join("")

// two joints of a trajectory, at times that are not equidistant: t² and 1 − t
const TIMES = [0, 100, 300, 600]
const DATA = `<entity-facade-xml type="seed">
${curve("SF_SQUARE", [[0, 0], [1, 1], [3, 9], [4, 16]])}
${curve("SF_NURBS", [[0, 0], [1, 1]], 'interpolationEnumId="AfiNurbsPath"')}
${curve("SF_BACK", [[0, 0], [2, 1], [1, 9]])}
${curve("SF_ORDER", [[5], [6]])}
${header("SF_JOINTS", "AfctVector")}
<moqui.math.ParametricPath approximatedFunctionId="SF_JOINTS"/><moqui.math.Trajectory approximatedFunctionId="SF_JOINTS"/>
${TIMES.map((ms, i) => sample("SF_JOINTS", i + 1, [ms * ms / 1e6, 1 - ms / 1000]) + `
<moqui.math.ParametricPathPoint approximatedFunctionId="SF_JOINTS" approximatedFunctionSampleId="P${i + 1}"/>
<moqui.math.TrajectoryPoint approximatedFunctionId="SF_JOINTS" approximatedFunctionSampleId="P${i + 1}" pointTimeOffsetMillis="${ms}"/>`).join("")}
${header("SF_POSE", "AfctMatrix")}
${[0, 1, 2].map((x, i) => matrix(`SF_POSE_M${i + 1}`, [x, x * x, 1, 0]) + sample("SF_POSE", i + 1, [x], `sampleMatrixId="SF_POSE_M${i + 1}"`)).join("")}
<moqui.math.Tensor tensorId="SF_TABLE_T" rank="2" shape="[3,2]" size="6"/>
${[0, 5, 1, 7, 2, 9].map((v, i) => `<moqui.math.TensorElement tensorElementId="SF_TABLE_${i}" tensorId="SF_TABLE_T" linearIndex="${i}" realValue="${v}"/>`).join("")}
${header("SF_TABLE", "AfctScalar", 'sampleTensorId="SF_TABLE_T"')}
</entity-facade-xml>`

const S = "moqui.math.MathServices."
const near = (a, b) => Array.isArray(b) ? a.length == b.length && b.every((x, i) => near(a[i], x)) : Math.abs(Number(a) - b) < 1e-9
const on = (service, approximatedFunctionId, extra) => call(S + service, Object.assign({ approximatedFunctionId }, extra || {}))
const values = out => out.samples.map(s => s.value)
const refusal = fn => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return ""
}
const record = id => ec.entity.find("moqui.math.ApproximatedFunction").condition("approximatedFunctionId", id).useCache(false).one()

feature("a sampled function is read between its samples and integrated", {
    when() {
        const spline = { interpolationEnumId: "AfiInterpCubicSplinesPath" }
        return {
            straight: on("evaluate#ApproximatedFunction", "SF_SQUARE", { points: [0, 2, 4] }).values,
            spline: on("evaluate#ApproximatedFunction", "SF_SQUARE", Object.assign({ points: [2, 3.5] }, spline)).values,
            slope: on("evaluate#ApproximatedFunction", "SF_SQUARE", Object.assign({ points: [2], derivativeOrder: 1 }, spline)).values,
            trapezoid: on("integrate#ApproximatedFunction", "SF_SQUARE"),
            area: on("integrate#ApproximatedFunction", "SF_SQUARE", Object.assign({ from: 1, to: 3 }, spline)).value,
            table: on("evaluate#ApproximatedFunction", "SF_TABLE", { points: [0.5] }).values
        }
    },
    then({ straight, spline, slope, trapezoid, area, table }) {
        near(straight, [0, 5, 16])
        near(spline, [4, 12.25])
        near(slope, [4])
        near(trapezoid.value, 23)
        trapezoid.from == 0 && trapezoid.to == 4
        near(area, 26 / 3)
        near(table, [6])
    }
})

feature("the statistics count each sample once, and the weighted mean follows the abscissa", {
    when() {
        return on("get#ApproximatedFunctionStatistics", "SF_SQUARE")
    },
    then(s) {
        s.count == 4
        s.minimum == 0 && s.maximum == 16
        near(s.mean, 6.5)
        near(s.median, 5)
        near(s.variance, 169 / 3)
        near(s.weightedMean, 5.75)
    }
})

feature("a trajectory is derived by its time in seconds, and the speed is a function linked to it", {
    when() {
        const speed = on("derive#ApproximatedFunction", "SF_JOINTS", { persist: true })
        const again = on("derive#ApproximatedFunction", speed.derivedFunctionId, { persist: true })
        const unsaved = on("derive#ApproximatedFunction", "SF_JOINTS", { derivativeOrder: 2, window: 4, degree: 2 })
        return { speed, again, unsaved, record: record(speed.derivedFunctionId), second: record(again.derivedFunctionId) }
    },
    then({ speed, again, unsaved, record, second }) {
        near(speed.samples.map(s => s.at), [0, 0.1, 0.3, 0.6])
        near(values(speed), [[0, -1], [0.2, -1], [0.6, -1], [1.2, -1]])
        record.parentFunctionId == "SF_JOINTS"
        record.approximatedFunctionTypeEnumId == "AftNumericalDerivative"
        record.derivativeOrder == 1
        near(values(again), [[2, 0], [2, 0], [2, 0], [2, 0]])
        second.parentFunctionId == "SF_JOINTS"
        second.derivativeOrder == 2 && again.derivativeOrder == 2
        second.description == `From ${record.approximatedFunctionId}: polynomial of degree 2 on 3 samples`
        near(values(unsaved), [[2, 0], [2, 0], [2, 0], [2, 0]])
        unsaved.derivedFunctionId == null
    }
})

feature("a matrix is derived element by element, and what is written reads back", {
    when() {
        const out = on("derive#ApproximatedFunction", "SF_POSE", { persist: true })
        return { out, back: on("evaluate#ApproximatedFunction", out.derivedFunctionId, { points: [0, 1, 2] }).values }
    },
    then({ out, back }) {
        near(values(out), [[[1, 0], [0, 0]], [[1, 2], [0, 0]], [[1, 4], [0, 0]]])
        near(back, values(out))
    }
})

feature("smoothing keeps a parabola and levels what is not one", {
    when() {
        const kept = on("smooth#ApproximatedFunction", "SF_SQUARE", { window: 4, persist: true })
        // the line nearest to (0,0) (1,1) (3,9) (4,16) has slope 40 / 10 through (2, 6.5): 4 x − 1.5
        const line = on("smooth#ApproximatedFunction", "SF_SQUARE", { window: 4, degree: 1 })
        return { kept, line, record: record(kept.derivedFunctionId) }
    },
    then({ kept, line, record }) {
        near(values(kept), [0, 1, 9, 16])
        near(values(line), [-1.5, 2.5, 10.5, 14.5])
        record.approximatedFunctionTypeEnumId == "AftSmoothed"
        record.derivativeOrder == 0
    }
})

feature("what the samples do not say is refused", {
    when() {
        const evaluate = (id, extra) => refusal(() => on("evaluate#ApproximatedFunction", id, Object.assign({ points: [0.5] }, extra)))
        const out = {
            outside: evaluate("SF_SQUARE", { points: [4.5] }),
            nurbs: evaluate("SF_NURBS"),
            back: evaluate("SF_BACK"),
            order: evaluate("SF_ORDER"),
            absent: evaluate("SF_NONE"),
            wide: refusal(() => on("derive#ApproximatedFunction", "SF_SQUARE", { window: 9 }))
        }
        logout()
        out.anonymous = evaluate("SF_SQUARE")
        login("john.doe")
        return out
    },
    then({ outside, nurbs, back, order, absent, wide, anonymous }) {
        outside.includes("not extrapolated")
        nurbs.includes("AfiNurbsPath is not computed here")
        back.includes("the abscissas must increase")
        order.includes("sample 1: no abscissa")
        absent.includes("SF_NONE not found")
        wide.includes("a window of 9 samples on 4")
        anonymous.includes("MATH_MODEL_RUN")
    }
})
