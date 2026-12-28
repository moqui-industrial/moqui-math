/*
 * CoordinateSystemAxisPlan.md CS11: a time series of points in a rotated frame. The records a trajectory already has
 * keep the frame and the time apart: the frame on its ParametricPath (with origin, basis and metric), the order on its
 * samples, the time on its TrajectoryPoint. No array has to carry both, and nothing new is needed.
 *
 * By hand: the frame R is World turned 90° about z, at the origin o = (1, 2, 0), so e1 = (0, 1, 0), e2 = (−1, 0, 0),
 * e3 = (0, 0, 1) and the Gram matrix is I. The points (0, 0, 0), (1, 0, 0), (2, 1, 0) in R at 0, 0.5 and 1 s are, in
 * World, o + p1 e1 + p2 e2 + p3 e3 = (1, 2, 0), (1, 3, 0), (0, 4, 0). The sample ids sort against their order.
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

const vector = (id, values, frame) => `<moqui.math.Vector vectorId="${id}" dimension="${values.length}" coordinateSystemId="${frame}"/>` +
    values.map((v, i) => `<moqui.math.VectorComponent vectorComponentId="${id}_${i}" vectorId="${id}" dimensionIndex="${i}" realValue="${v}"/>`).join("")
const SAMPLES = [["TF_c", 1, 0, [0, 0, 0]], ["TF_b", 2, 500, [1, 0, 0]], ["TF_a", 3, 1000, [2, 1, 0]]]
const DATA = `<entity-facade-xml type="seed">
<moqui.math.CoordinateSystem coordinateSystemId="TF_WORLD" coordinateSystemTypeEnumId="CstCartesian" vectorSpaceEnumId="Eng3DEuclideanSpace" name="world"/>
${vector("TF_O", [1, 2, 0], "TF_WORLD")}
${vector("TF_E1", [0, 1, 0], "TF_WORLD")}${vector("TF_E2", [-1, 0, 0], "TF_WORLD")}${vector("TF_E3", [0, 0, 1], "TF_WORLD")}
<moqui.math.CoordinateSystem coordinateSystemId="TF_ROBOT" coordinateSystemTypeEnumId="CstCartesian" vectorSpaceEnumId="Eng3DEuclideanSpace"
    name="robot base, turned 90° about z" parentSystemId="TF_WORLD" originVectorId="TF_O"/>
${[["TF_E1", 0], ["TF_E2", 1], ["TF_E3", 2]].map(([v, k]) =>
    `<moqui.math.CoordinateSystemBaseVector coordinateSystemId="TF_ROBOT" vectorId="${v}" baseIndex="${k}"/>`).join("")}
<moqui.math.Matrix matrixId="TF_G" rows="3" cols="3" matrixTypeEnumId="MtDense" domainSpaceEnumId="Eng3DEuclideanSpace" codomainSpaceEnumId="Eng3DEuclideanSpace"/>
${[0, 1, 2].map(i => `<moqui.math.MatrixComponent matrixComponentId="TF_G_${i}" matrixId="TF_G" rowIndex="${i}" colIndex="${i}" realValue="1"/>`).join("")}
<moqui.math.CoordinateSystemMetric coordinateSystemId="TF_ROBOT" gramMatrixId="TF_G"/>
${vector("TF_OTHER", [5, 6, 7], "TF_ROBOT")}
<moqui.math.ApproximatedFunction approximatedFunctionId="TF_PATH" vectorSpaceEnumId="Eng3DEuclideanSpace" codomainTypeEnumId="AfctVector" dataStorageEnumId="AfdsPointTable"/>
<moqui.math.ParametricPath approximatedFunctionId="TF_PATH" coordinateSystemId="TF_ROBOT"/>
<moqui.math.Trajectory approximatedFunctionId="TF_PATH"/>
${SAMPLES.map(([id, n, ms, p]) => vector(id + "_v", p, "TF_ROBOT") + `
<moqui.math.ApproximatedFunctionSample approximatedFunctionId="TF_PATH" approximatedFunctionSampleId="${id}" sampleCode="${id}" sequenceNum="${n}" sampleVectorId="${id}_v"/>
<moqui.math.ParametricPathPoint approximatedFunctionId="TF_PATH" approximatedFunctionSampleId="${id}"/>
<moqui.math.TrajectoryPoint approximatedFunctionId="TF_PATH" approximatedFunctionSampleId="${id}" pointTimeOffsetMillis="${ms}"/>`).join("")}
</entity-facade-xml>`

const S = "moqui.math.MathServices."
const near = (a, b) => Array.isArray(b) ? a.length == b.length && b.every((x, i) => near(a[i], x)) : Math.abs(Number(a) - b) < 1e-9
const find = (entity, field, id) => ec.entity.find("moqui.math." + entity).condition(field, id).useCache(false)
const one = (entity, field, id) => find(entity, field, id).one()
const components = id => find("VectorComponent", "vectorId", id).orderBy("dimensionIndex").list().map(c => Number(c.realValue))
const frameRecords = () => [
    find("CoordinateSystem", "coordinateSystemId", "TF_ROBOT").count(),
    find("CoordinateSystemBaseVector", "coordinateSystemId", "TF_ROBOT").count(),
    find("CoordinateSystemMetric", "coordinateSystemId", "TF_ROBOT").count(),
    components("TF_O").join(","), components("TF_OTHER").join(",")
].join("|")

/** World coordinates of a point given in a frame, from the frame's records alone: o + Σ p_k e_k. */
function toParent(frameId, p) {
    const frame = one("CoordinateSystem", "coordinateSystemId", frameId)
    const basis = find("CoordinateSystemBaseVector", "coordinateSystemId", frameId).orderBy("baseIndex").list()
        .map(b => components(b.vectorId))
    const o = components(frame.originVectorId)
    return o.map((x, i) => x + basis.reduce((s, e, k) => s + p[k] * e[i], 0))
}

feature("a trajectory keeps its time on its points and its frame on its path, and both are read back", {
    when() {
        const before = frameRecords()
        const path = one("ParametricPath", "approximatedFunctionId", "TF_PATH")
        const order = find("ApproximatedFunctionSample", "approximatedFunctionId", "TF_PATH").orderBy("sequenceNum").list()
        const times = order.map(s => Number(one("TrajectoryPoint", "approximatedFunctionSampleId", s.approximatedFunctionSampleId).pointTimeOffsetMillis))
        const inFrame = order.map(s => components(s.sampleVectorId))
        const evaluated = call(S + "evaluate#ApproximatedFunction", { approximatedFunctionId: "TF_PATH", points: [0, 0.25, 0.5, 1] }).values
        const basis = find("CoordinateSystemBaseVector", "coordinateSystemId", path.coordinateSystemId).orderBy("baseIndex").list()
            .map(b => components(b.vectorId))
        const gram = basis.map(a => basis.map(b => a.reduce((s, x, i) => s + x * b[i], 0)))
        const metric = find("MatrixComponent", "matrixId", one("CoordinateSystemMetric", "coordinateSystemId", path.coordinateSystemId).gramMatrixId).list()
        return {
            path, frame: one("CoordinateSystem", "coordinateSystemId", path.coordinateSystemId),
            order: order.map(s => s.approximatedFunctionSampleId), times, inFrame, evaluated,
            world: inFrame.map(p => toParent(path.coordinateSystemId, p)), gram, metric, before, after: frameRecords()
        }
    },
    then({ path, frame, order, times, inFrame, evaluated, world, gram, metric, before, after }) {
        path.coordinateSystemId == "TF_ROBOT"
        frame.parentSystemId == "TF_WORLD" && frame.vectorSpaceEnumId == "Eng3DEuclideanSpace"
        order.join(",") == "TF_c,TF_b,TF_a"
        times.join(",") == "0,500,1000"
        near(inFrame.flat(), [0, 0, 0, 1, 0, 0, 2, 1, 0])
        near(evaluated.flat(), [0, 0, 0, 0.5, 0, 0, 1, 0, 0, 2, 1, 0])
        near(world.flat(), [1, 2, 0, 1, 3, 0, 0, 4, 0])
        near(gram.flat(), [1, 0, 0, 0, 1, 0, 0, 0, 1])
        metric.length == 3 && metric.every(c => c.rowIndex == c.colIndex && Number(c.realValue) == 1)
        before == after
    }
})
