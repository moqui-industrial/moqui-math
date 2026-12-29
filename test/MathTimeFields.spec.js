/*
 * Times and durations of the trajectory records are whole microseconds in BIGINT fields (M4.1): a signed deviation keeps
 * its sign, a mean of whole microseconds keeps its fraction in a float field, a sum of squares is in µs², and a value
 * past the BIGINT range is refused, not cut. Checks TM08–TM12 of docs/release-checks.csv.
 */
const P = "moqui.math."
const load = xml => ec.entity.makeDataLoader().xmlText(xml).load()
const one = (entity, field, id) => ec.entity.find(P + entity).condition(field, id).useCache(false).one()
const failure = run => {
    try {
        run()
        return ec.message.hasError() ? String(ec.message.getErrorsString()) : null
    } catch (error) {
        return String(error && error.message ? error.message : error)
    } finally {
        ec.message.clearErrors()
    }
}
const SEED = `<entity-facade-xml type="seed">
<moqui.math.ApproximatedFunction approximatedFunctionId="TMF_PATH" vectorSpaceEnumId="Eng3DEuclideanSpace" codomainTypeEnumId="AfctVector" dataStorageEnumId="AfdsPointTable"/>
<moqui.math.ParametricPath approximatedFunctionId="TMF_PATH"/>
<moqui.math.Trajectory approximatedFunctionId="TMF_PATH"/>
<moqui.math.ApproximatedFunctionSample approximatedFunctionId="TMF_PATH" approximatedFunctionSampleId="TMF_S1" sampleCode="TMF_S1" sequenceNum="1"/>
<moqui.math.ParametricPathPoint approximatedFunctionId="TMF_PATH" approximatedFunctionSampleId="TMF_S1"/>
<moqui.math.TrajectoryPoint approximatedFunctionId="TMF_PATH" approximatedFunctionSampleId="TMF_S1" pointTimeOffsetMicros="1000500"/>
</entity-facade-xml>`

// with moqui-device the trajectory runs belong to a device (its extend-entity), without it they do not
const devices = () => ec.entity.getEntityDefinition(P + "TrajectoryRun").isField("deviceId")
const device = fields => devices() ? Object.assign({ deviceId: "TMF_ROBOT" }, fields) : fields

const clean = () => {
    for (const e of ["TrajectoryPointRun", "TrajectoryRun", "TrajectoryStats", "TrajectoryPoint", "ParametricPathPoint",
        "ApproximatedFunctionSample", "Trajectory", "ParametricPath", "ApproximatedFunction"]) {
        ec.entity.find(P + e).condition("approximatedFunctionId", "TMF_PATH").deleteAll()
    }
    if (devices()) ec.entity.find("moqui.device.Device").condition("deviceId", "TMF_ROBOT").deleteAll()
}

spec({
    setup() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
        clean()
        if (devices()) load(`<entity-facade-xml type="seed"><moqui.device.Device deviceId="TMF_ROBOT" deviceTypeEnumId="DgtControl"/></entity-facade-xml>`)
        load(SEED)
    },
    cleanup() {
        clean()
        ec.artifactExecution.enableAuthz()
    }
})

feature("times are whole microseconds, signed, with a mean and a sum of squares in float fields", {
    allowMessageErrors: true,
    when() {
        // TM08 a point reached 250 µs early: the deviation keeps its sign
        ec.entity.makeValue(P + "TrajectoryPointRun").setAll(device({ trajectoryPointRunId: "TMF_PR1", approximatedFunctionId: "TMF_PATH",
            approximatedFunctionSampleId: "TMF_S1", estimatedTimeOffsetMicros: 1000500, actualTimeOffsetMicros: 1000250,
            timeDeviationMicros: -250 })).create()
        // TM09, TM10 two runs of 1 µs and 2 µs: mean 1.5 µs, sum of squares 5 µs²; TM12 a run of more than 2³¹ µs
        ec.entity.makeValue(P + "TrajectoryStats").setAll({ trajectoryStatsId: "TMF_ST1", approximatedFunctionId: "TMF_PATH",
            minDurationMicros: 1, maxDurationMicros: 2, avgDurationMicros: 1.5, sumSquaredDurationMicros2: 5 }).create()
        ec.entity.makeValue(P + "TrajectoryRun").setAll(device({ trajectoryRunId: "TMF_R1", approximatedFunctionId: "TMF_PATH",
            estimatedDurationMicros: 3000000000, allowedDurationMicros: 3600000000 })).create()
        // TM11 past the BIGINT range: refused, nothing stored
        const beyond = failure(() => ec.entity.makeValue(P + "TrajectoryRun").setAll(device({ trajectoryRunId: "TMF_R2",
            approximatedFunctionId: "TMF_PATH", estimatedDurationMicros: "9223372036854775808" })).create())
        const pr = one("TrajectoryPointRun", "trajectoryPointRunId", "TMF_PR1")
        const st = one("TrajectoryStats", "trajectoryStatsId", "TMF_ST1")
        const run = one("TrajectoryRun", "trajectoryRunId", "TMF_R1")
        const point = one("TrajectoryPoint", "approximatedFunctionSampleId", "TMF_S1")
        return {
            deviation: Number(pr.timeDeviationMicros), actual: Number(pr.actualTimeOffsetMicros),
            mean: Number(st.avgDurationMicros), squares: Number(st.sumSquaredDurationMicros2),
            spread: Number(st.maxDurationMicros) - Number(st.minDurationMicros),
            long: String(run.estimatedDurationMicros), allowed: String(run.allowedDurationMicros),
            point: String(point.pointTimeOffsetMicros), beyond,
            stray: ec.entity.find(P + "TrajectoryRun").condition("trajectoryRunId", "TMF_R2").count()
        }
    },
    then(out) {
        out.deviation == -250 && out.actual == 1000250
        out.mean == 1.5 && out.squares == 5 && out.spread == 1
        out.long == "3000000000" && out.allowed == "3600000000"
        out.point == "1000500"
        out.beyond != null && out.stray == 0
    }
})

feature("pauses, latencies and jitter are whole microseconds too, their means and squares in float fields", {
    when() {
        // TM18 the pause of a point and the planned and actual pause of a run, with a signed deviation
        ec.entity.find(P + "TrajectoryPoint").condition("approximatedFunctionId", "TMF_PATH")
            .condition("approximatedFunctionSampleId", "TMF_S1").one().set("breakDurationMicros", 2500000).update()
        ec.entity.makeValue(P + "TrajectoryPointRun").setAll(device({ trajectoryPointRunId: "TMF_PR2", approximatedFunctionId: "TMF_PATH",
            approximatedFunctionSampleId: "TMF_S1", plannedBreakDurationMicros: 2500000, actualBreakDurationMicros: 2499000,
            breakDeviationMicros: -1000 })).create()
        // TM19 latencies of 1 µs and 2 µs: mean 1.5, squares 5 µs²; jitter the same way
        ec.entity.makeValue(P + "TrajectoryStats").setAll({ trajectoryStatsId: "TMF_ST2", approximatedFunctionId: "TMF_PATH",
            minLatencyMicros: 1, maxLatencyMicros: 2, avgLatencyMicros: 1.5, sumSquaredLatencyMicros2: 5,
            minJitterMicros: 3, maxJitterMicros: 4, avgJitterMicros: 3.5 }).create()
        const point = one("TrajectoryPoint", "approximatedFunctionSampleId", "TMF_S1")
        const pr = one("TrajectoryPointRun", "trajectoryPointRunId", "TMF_PR2")
        const st = one("TrajectoryStats", "trajectoryStatsId", "TMF_ST2")
        const has = (entity, field) => ec.entity.getEntityDefinition(P + entity).isField(field)
        return {
            pause: String(point.breakDurationMicros), planned: String(pr.plannedBreakDurationMicros),
            deviation: Number(pr.breakDeviationMicros),
            latency: [st.minLatencyMicros, st.maxLatencyMicros, st.avgLatencyMicros, st.sumSquaredLatencyMicros2].map(Number),
            jitter: [st.minJitterMicros, st.maxJitterMicros, st.avgJitterMicros].map(Number),
            // the fields of no unit are gone
            gone: [["TrajectoryPoint", "breakDuration"], ["TrajectoryPointRun", "plannedBreakDuration"],
                ["TrajectoryPointRun", "breakDeviation"], ["TrajectoryStats", "minLatency"], ["TrajectoryStats", "avgJitter"]]
                .every(([e, f]) => !has(e, f))
        }
    },
    then(out) {
        out.pause == "2500000" && out.planned == "2500000" && out.deviation == -1000
        out.latency.join(",") == "1,2,1.5,5"
        out.jitter.join(",") == "3,4,3.5"
        out.gone
    }
})
