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
// a point of a trajectory: the time in its own record, the sample is the whole value
const point = (id, n, ms, value, reference) => value + `<moqui.math.ApproximatedFunctionSample approximatedFunctionId="${id}"
    approximatedFunctionSampleId="P${n}" sampleCode="P${n}" sequenceNum="${n}" ${reference}/>
    <moqui.math.ParametricPathPoint approximatedFunctionId="${id}" approximatedFunctionSampleId="P${n}"/>
    <moqui.math.TrajectoryPoint approximatedFunctionId="${id}" approximatedFunctionSampleId="P${n}" pointTimeOffsetMillis="${ms}"/>`
const matrix = (id, values) => `<moqui.math.Matrix matrixId="${id}" rows="2" cols="2" matrixTypeEnumId="MtDense"
    domainSpaceEnumId="Eng2DEuclideanSpace" codomainSpaceEnumId="Eng2DEuclideanSpace"/>` + values.map((v, i) =>
    `<moqui.math.MatrixComponent matrixComponentId="${id}_${i}" matrixId="${id}" rowIndex="${Math.floor(i / 2)}" colIndex="${i % 2}" realValue="${v}"/>`).join("")

const square = (id, n, values, space) => `<moqui.math.Matrix matrixId="${id}" rows="${n}" cols="${n}" matrixTypeEnumId="MtDense"
    domainSpaceEnumId="${space}" codomainSpaceEnumId="${space}"/>` + values.map((v, i) =>
    `<moqui.math.MatrixComponent matrixComponentId="${id}_${i}" matrixId="${id}" rowIndex="${Math.floor(i / n)}" colIndex="${i % n}" realValue="${v}"/>`).join("")
// x³ at spacings that differ, alone and in each element of a 4 × 4 matrix, (k + 1) x³
const CUBE = [0, 0.1, 0.45, 1.2, 2]
const ELEMENTS = [...Array(16).keys()]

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
${["SF_ONE", "SF_NUMBER"].map(id => `${header(id, "AfctVector")}
<moqui.math.ParametricPath approximatedFunctionId="${id}"/><moqui.math.Trajectory approximatedFunctionId="${id}"/>`).join("")}
${TIMES.map((ms, i) => point("SF_ONE", i + 1, ms, vector(`SF_ONE_${i + 1}`, [ms * ms / 1e6]), `sampleVectorId="SF_ONE_${i + 1}"`) +
    point("SF_NUMBER", i + 1, ms, `<moqui.math.Parameter parameterDefId="PdGenericDecimal" parameterId="SF_NUMBER_${i + 1}" numericValue="${ms * ms / 1e6}"/>`,
        `sampleParameterId="SF_NUMBER_${i + 1}"`)).join("")}
${header("SF_AXES", "AfctVector")}
<moqui.math.ParametricPath approximatedFunctionId="SF_AXES"/><moqui.math.Trajectory approximatedFunctionId="SF_AXES"/>
${TIMES.map((ms, i) => point("SF_AXES", i + 1, ms, vector(`SF_AXES_${i + 1}`, [1, 2, 3, 4, 5, 6].map(k => k * ms / 1000)),
    `sampleVectorId="SF_AXES_${i + 1}"`)).join("")}
${header("SF_POSE", "AfctMatrix")}
${[0, 1, 2].map((x, i) => matrix(`SF_POSE_M${i + 1}`, [x, x * x, 1, 0]) + sample("SF_POSE", i + 1, [x], `sampleMatrixId="SF_POSE_M${i + 1}"`)).join("")}
<moqui.math.Tensor tensorId="SF_TABLE_T" rank="2" shape="[3,2]" size="6"/>
${[0, 5, 1, 7, 2, 9].map((v, i) => `<moqui.math.TensorElement tensorElementId="SF_TABLE_${i}" tensorId="SF_TABLE_T" linearIndex="${i}" realValue="${v}"/>`).join("")}
${header("SF_TABLE", "AfctScalar", 'sampleTensorId="SF_TABLE_T"')}
${curve("SF_CUBE", CUBE.map(x => [x, x ** 3]))}
${header("SF_POSE4", "AfctMatrix")}
${CUBE.map((x, i) => square(`SF_POSE4_M${i + 1}`, 4, ELEMENTS.map(k => (k + 1) * x ** 3), "EuclideanSpace3D") +
    sample("SF_POSE4", i + 1, [x], `sampleMatrixId="SF_POSE4_M${i + 1}"`)).join("")}
${curve("SF_BOTH", [[0, 0], [1, 1]], 'sampleTensorId="SF_TABLE_T"')}
${curve("SF_TWICE", [[0, 0], [1, 1], [1, 2]])}
${header("SF_PARTIAL", "AfctVector")}
<moqui.math.ParametricPath approximatedFunctionId="SF_PARTIAL"/><moqui.math.Trajectory approximatedFunctionId="SF_PARTIAL"/>
${point("SF_PARTIAL", 1, 0, vector("SF_PARTIAL_1", [1]), 'sampleVectorId="SF_PARTIAL_1"')}${sample("SF_PARTIAL", 2, [1, 2])}
${header("SF_SPACES", "AfctMatrix")}
${["Eng2DEuclideanSpace", "EuclideanSpace2D"].map((space, i) => square(`SF_SPACES_M${i + 1}`, 2, [1, 2, 3, 4], space) +
    sample("SF_SPACES", i + 1, [i], `sampleMatrixId="SF_SPACES_M${i + 1}"`)).join("")}
${["SF_OUT", "SF_MISSING"].map(id => header(id, "AfctMatrix")).join("")}
${square("SF_OUT_M", 2, [1, 2, 3, 4], "Eng2DEuclideanSpace").replace('rowIndex="1" colIndex="1"', 'rowIndex="5" colIndex="1"')}
${sample("SF_OUT", 1, [0], 'sampleMatrixId="SF_OUT_M"')}
${square("SF_MISSING_M", 2, [1, 2, 3], "Eng2DEuclideanSpace")}${sample("SF_MISSING", 1, [0], 'sampleMatrixId="SF_MISSING_M"')}
${header("SF_GAP", "AfctScalar")}${sample("SF_GAP", 1, [0, 1]).replace('dimensionIndex="1"', 'dimensionIndex="2"')}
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

feature("a value is read back in the shape it was computed in: a list of one, a number, six axes", {
    when() {
        const there = id => {
            const out = on("derive#ApproximatedFunction", id, { persist: true })
            const back = on("evaluate#ApproximatedFunction", out.derivedFunctionId, { points: [0, 0.1, 0.3, 0.6] }).values
            return { made: values(out), back, codomain: record(out.derivedFunctionId).codomainTypeEnumId }
        }
        return { one: there("SF_ONE"), number: there("SF_NUMBER"), axes: there("SF_AXES"), square: there("SF_SQUARE") }
    },
    then({ one, number, axes, square }) {
        near(one.made, [[0], [0.2], [0.6], [1.2]])
        near(one.back, [[0], [0.2], [0.6], [1.2]])
        one.codomain == "AfctVector"
        !Array.isArray(number.made[1]) && !Array.isArray(number.back[1])
        near(number.back, [0, 0.2, 0.6, 1.2])
        number.codomain == "AfctScalar" && square.codomain == "AfctScalar"
        near(axes.back, [0, 1, 2, 3].map(() => [1, 2, 3, 4, 5, 6]))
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

feature("the settings say how to read, smooth and derive where the call and the function do not", {
    when() {
        const under = (settings, fn) => Object.entries(settings).reduce((run, [name, value]) =>
            () => withConf("moqui-math@" + name, value, run), fn)()
        const half = (id, extra) => on("evaluate#ApproximatedFunction", id, Object.assign({ points: [2] }, extra)).values[0]
        const spline = { "default-interpolation": "AfiInterpCubicSplinesPath" }
        // through (0,0) (1,1) (3,9) the smallest window gives 1, the slope of the parabola at each sample
        const derive = extra => values(on("derive#ApproximatedFunction", "SF_SQUARE", extra))
        return {
            own: half("SF_SQUARE"), set: under(spline, () => half("SF_SQUARE")),
            call: under(spline, () => half("SF_SQUARE", { interpolationEnumId: "AfiPiecewise" })),
            function: under(spline, () => refusal(() => half("SF_NURBS"))),
            line: under({ "smoothing-window": "4", "smoothing-degree": "1" }, () => values(on("smooth#ApproximatedFunction", "SF_SQUARE"))),
            second: under({ "derivation-order": "2" }, () => derive()), first: under({ "derivation-order": "2" }, () => derive({ derivativeOrder: 1 })),
            wide: under({ "derivation-extra-samples": "9" }, () => derive()),
            refused: [["smoothing-window", "0"], ["smoothing-degree", "5"], ["derivation-extra-samples", "0"], ["derivative-coefficients", "many"],
                ["default-interpolation", "AfiNurbsPath"]].filter(([name, value]) =>
                    !under({ [name]: value }, () => refusal(() => half("SF_SQUARE"))).includes("moqui-math@" + name))
        }
    },
    then({ own, set, call, function: nurbs, line, second, first, wide, refused }) {
        near(own, 5) && near(set, 4) && near(call, 5)
        nurbs.includes("AfiNurbsPath is not computed here")
        near(line, [-1.5, 2.5, 10.5, 14.5])
        near(second, [2, 2, 2, 2])
        near(first, [0, 2, 6, 8])
        near(wide, [0, 2, 6, 8])
        refused.length == 0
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

const AXIS = `definition SampledAxis : LinearAlgebra, Analysis

  let x, y ∈ ℝ^5

  d ≔ differentiate(x, y; window = 5, degree = 3)
  dd ≔ differentiate(x, y; order = 2, window = 5, degree = 3)
  s ≔ smooth(x, y; window = 5, degree = 3)
  v ≔ interp(x, y, 1.5; mode = "cubic_spline")
  area ≔ integrate(x, y; mode = "cubic_spline")
  flat ≔ integrate(x, y)

model sampledAxis ≔ SampledAxis
`
const run = extra => call(S + "run#MathModel", extra).results
const part = (approximatedFunctionId, part) => ({ approximatedFunctionId, part })
const numbers = v => JSON.parse(JSON.stringify(v))

feature("a service, the text and the stored model without its text give the same numbers on the same samples", {
    when() {
        const local = { window: 5, degree: 3 }
        const spline = { interpolationEnumId: "AfiInterpCubicSplinesPath" }
        const service = {
            d: values(on("derive#ApproximatedFunction", "SF_CUBE", local)),
            dd: values(on("derive#ApproximatedFunction", "SF_CUBE", Object.assign({ derivativeOrder: 2 }, local))),
            s: values(on("smooth#ApproximatedFunction", "SF_CUBE", local)),
            v: on("evaluate#ApproximatedFunction", "SF_CUBE", Object.assign({ points: [1.5] }, spline)).values[0],
            area: on("integrate#ApproximatedFunction", "SF_CUBE", spline).value,
            flat: on("integrate#ApproximatedFunction", "SF_CUBE").value
        }
        const samples = { x: part("SF_CUBE", "abscissas"), y: part("SF_CUBE", "values") }
        const text = run({ text: AXIS, inputs: samples })
        const literal = run({ text: AXIS, inputs: { x: CUBE, y: CUBE.map(x => x ** 3) } })
        call(S + "load#Math", { text: AXIS, persist: true, replace: true })
        // the link of the stored model to the function: records, with no text
        const link = (id, symbol, purpose) => `<moqui.math.MathModelData mathModelDataId="${id}" mathModelId="sampledAxis"
            dataTypeEnumId="MmdtApproxFunc" vectorId="SampledAxis_${symbol}" approximatedFunctionId="SF_CUBE" purposeEnumId="${purpose}"/>`
        ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed">${link("SF_LINK_X", "x", "MmdpSampleAbscissas")}
            ${link("SF_LINK_Y", "y", "MmdpSampleValues")}</entity-facade-xml>`).load()
        const stored = run({ mathModelId: "sampledAxis" })
        const given = run({ mathModelId: "sampledAxis", inputs: { y: [0, 0, 0, 0, 0] } })
        const seed = call(S + "read#MathModel", { mathModelId: "sampledAxis" }).xmlText
        // replacing the model leaves the samples, which it only reads, and drops the link
        call(S + "load#Math", { text: AXIS, persist: true, replace: true })
        const kept = on("integrate#ApproximatedFunction", "SF_CUBE").value
        const unlinked = refusal(() => run({ mathModelId: "sampledAxis" }))
        // the seed alone gives all of it back: the function is taken away first
        const rows = (entity, field, value) => ec.entity.find("moqui.math." + entity).condition(field, value).useCache(false).list()
        rows("ApproximatedFunctionSample", "approximatedFunctionId", "SF_CUBE").forEach(r => r.delete())
        for (let n = 1; n <= 5; n++) rows("VectorComponent", "vectorId", "SF_CUBE_" + n).forEach(r => r.delete())
        const emptied = refusal(() => on("integrate#ApproximatedFunction", "SF_CUBE"))
        ec.entity.makeDataLoader().xmlText(seed).load()
        return { service, text, literal, stored, given, kept, unlinked, emptied, again: run({ mathModelId: "sampledAxis" }) }
    },
    then({ service, text, literal, stored, given, kept, unlinked, emptied, again }) {
        near(service.d, CUBE.map(x => 3 * x * x))
        near(service.dd, CUBE.map(x => 6 * x))
        near(service.s, CUBE.map(x => x ** 3))
        near(service.v, 3.375)
        near(service.area, 4)
        JSON.stringify(Object.keys(service).sort()) == JSON.stringify(Object.keys(numbers(text)).filter(k => k in service).sort())
        Object.keys(service).every(k => JSON.stringify(numbers(text[k])) == JSON.stringify(numbers(service[k])))
        Object.keys(service).every(k => JSON.stringify(numbers(literal[k])) == JSON.stringify(numbers(service[k])))
        Object.keys(service).every(k => JSON.stringify(numbers(stored[k])) == JSON.stringify(numbers(service[k])))
        Object.keys(service).every(k => JSON.stringify(numbers(again[k])) == JSON.stringify(numbers(service[k])))
        near(given.area, 0)
        near(kept, service.flat)
        unlinked.includes("E015")
        emptied.includes("no samples")
    }
})

feature("a 4 × 4 matrix is derived, written, read back and taken by a model with its shape", {
    when() {
        const out = on("derive#ApproximatedFunction", "SF_POSE4", { window: 5, degree: 3, persist: true })
        const id = out.derivedFunctionId
        const text = `definition Pose : LinearAlgebra, Analysis

  let x ∈ ℝ^5
  let M ∈ ℝ^{5×4×4}

  D ≔ differentiate(x, M; window = 5, degree = 3)

model pose ≔ Pose
`
        const D = run({ text, inputs: { x: part("SF_POSE4", "abscissas"), M: part("SF_POSE4", "values") } }).D
        return { made: values(out), back: on("evaluate#ApproximatedFunction", id, { points: CUBE }).values, D }
    },
    then({ made, back, D }) {
        const want = CUBE.map(x => [0, 1, 2, 3].map(r => [0, 1, 2, 3].map(c => (4 * r + c + 1) * 3 * x * x)))
        near(made, want)
        near(back, want)
        near(D, want)
    }
})

feature("samples that contradict each other are refused, none is chosen or completed", {
    when() {
        const read = id => refusal(() => on("integrate#ApproximatedFunction", id))
        const text = AXIS.replace("model sampledAxis ≔ SampledAxis", "model sampledAxis ≔ SampledAxis\n  where x = [0; 1; 2; 3; 4]")
        call(S + "load#Math", { text, persist: true, replace: true })
        ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed"><moqui.math.MathModelData mathModelDataId="SF_LINK_X"
            mathModelId="sampledAxis" vectorId="SampledAxis_x" approximatedFunctionId="SF_CUBE" purposeEnumId="MmdpSampleAbscissas"/></entity-facade-xml>`).load()
        return {
            both: read("SF_BOTH"), twice: read("SF_TWICE"), partial: read("SF_PARTIAL"), spaces: read("SF_SPACES"),
            out: read("SF_OUT"), missing: read("SF_MISSING"), gap: read("SF_GAP"),
            value: refusal(() => run({ mathModelId: "sampledAxis", inputs: { y: [0, 0, 0, 0, 0] } })),
            part: refusal(() => run({ text: AXIS, inputs: { x: part("SF_CUBE", "times") } })),
            size: refusal(() => run({ text: AXIS, inputs: { x: part("SF_SQUARE", "abscissas"), y: part("SF_SQUARE", "values") } }))
        }
    },
    then({ both, twice, partial, spaces, out, missing, gap, value, part, size }) {
        both.includes("which ones are its samples is not said")
        twice.includes("the abscissas must increase")
        partial.includes("no pointTimeOffsetMillis")
        spaces.includes("between other spaces than the first")
        out.includes("a component outside its 2 × 2")
        missing.includes("has 3 components, not 2 × 2")
        gap.includes("are not at 0, 1, 2")
        value.includes("`x` has a value of its own and the samples")
        part.includes("part is")
        size.includes("x") && size.includes("5") && !size.includes("E013")
    }
})

feature("nothing is written without persist, without the permission to edit, or when a sample fails half way", {
    when() {
        const count = () => ["ApproximatedFunction", "ApproximatedFunctionSample", "Vector", "VectorComponent"].map(e =>
            Number(ec.entity.find("moqui.math." + e).useCache(false).count())).join()
        const derive = extra => on("derive#ApproximatedFunction", "SF_CUBE", extra)
        const before = count()
        derive({})
        const unsaved = count()
        // the third sample breaks a rule of the table: the function and the first two must go too
        const sql = text => ec.entity.runSqlStatement("transactional", text, 1)
        sql("ALTER TABLE APPROXIMATED_FUNCTION_SAMPLE ADD CONSTRAINT SF_HALF_WAY CHECK (SEQUENCE_NUM < 3 OR SAMPLE_CODE NOT LIKE 'S0%') NOT VALID")
        let half
        try {
            half = refusal(() => derive({ persist: true }))
        } finally {
            sql("ALTER TABLE APPROXIMATED_FUNCTION_SAMPLE DROP CONSTRAINT SF_HALF_WAY")
        }
        const after = count()
        logout()
        const anonymous = refusal(() => derive({ persist: true }))
        login("john.doe")
        const whole = derive({ persist: true }).derivedFunctionId
        return { before, unsaved, half, after, anonymous, denied: count(), whole }
    },
    then({ before, unsaved, half, after, anonymous, whole }) {
        unsaved == before
        half != ""
        after == before
        anonymous.includes("MATH_MODEL_")
        whole != null
    }
})

feature("what made a function is in the records: a derivative, then its smoothing, computed again from the original", {
    when() {
        const local = { window: 5, degree: 3, persist: true }
        const steps = id => {
            const first = on("derive#ApproximatedFunction", id, local)
            const second = on("smooth#ApproximatedFunction", first.derivedFunctionId, { window: 5, degree: 1, persist: true })
            const [made, before] = [record(second.derivedFunctionId), record(first.derivedFunctionId)]
            const transformationId = made.modeledTransformationId
            const inputs = { x: part(id, "abscissas"), y: part(id, "values") }
            const link = ec.entity.find("moqui.math.TransformationOperand").condition("transformationId", transformationId)
                .condition("operandTypeEnumId", "TotRight").useCache(false).one()
            const results = call(S + "run#Transformation", { transformationId, inputs }).results
            return { written: values(second), again: results[transformationId], parent: made.parentFunctionId,
                linked: link.operandTransformationId == before.modeledTransformationId, last: second.derivedFunctionId }
        }
        const cube = steps("SF_CUBE"), joints = steps("SF_POSE4")
        // a model whose x and y are those of the derived function, not those the function was made with
        call(S + "load#Math", { text: AXIS, persist: true, replace: true })
        const link = (id, symbol, purpose) => `<moqui.math.MathModelData mathModelDataId="${id}" mathModelId="sampledAxis"
            vectorId="SampledAxis_${symbol}" approximatedFunctionId="${cube.last}" purposeEnumId="${purpose}"/>`
        ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed">${link("SF_LINK_X", "x", "MmdpSampleAbscissas")}
            ${link("SF_LINK_Y", "y", "MmdpSampleValues")}</entity-facade-xml>`).load()
        return { cube, joints, flat: run({ mathModelId: "sampledAxis" }).flat,
            service: on("integrate#ApproximatedFunction", cube.last).value }
    },
    then({ cube, joints, flat, service }) {
        cube.linked && joints.linked
        cube.parent == "SF_CUBE" && joints.parent == "SF_POSE4"
        near(cube.again, cube.written)
        near(joints.again, joints.written)
        // the line nearest to 3x² on all five samples, not the curve itself
        !near(cube.written, CUBE.map(x => 3 * x * x))
        near(flat, service)
    }
})
