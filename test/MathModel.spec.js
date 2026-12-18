/*
This software is in the public domain under CC0 1.0 Universal plus a
Grant of Patent License.

To the extent possible under law, the author(s) have dedicated all
copyright and related and neighboring rights to this software to the
public domain worldwide. This software is distributed without any
warranty.

You should have received a copy of the CC0 Public Domain Dedication
along with this software (see the LICENSE.md file). If not, see
<http://creativecommons.org/publicdomain/zero/1.0/>.
*/
const created = []

function create(entity, fields) {
    const value = ec.entity.makeValue(entity)
    value.setFields(fields, true, null, null)
    value.create()
    created.push(value)
    return value
}

spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        try {
            while (created.length) created.pop().delete()
        } finally {
            ec.artifactExecution.enableAuthz()
        }
    }
})

feature("path events use the shared approximated function key in both directions", {
    when() {
        const paths = ["MATH_MODEL_PATH_A", "MATH_MODEL_PATH_B"].map(approximatedFunctionId => {
            create("moqui.math.ApproximatedFunction", {
                approximatedFunctionId,
                vectorSpaceEnumId: "EuclideanSpace2D",
                codomainTypeEnumId: "AfctVector",
                dataStorageEnumId: "AfdsPointTable"
            })
            return create("moqui.math.ParametricPath", {approximatedFunctionId})
        })
        const events = paths.map((path, index) =>
            create("moqui.math.ParametricPathEvent", {
                parametricPathEventId: `MATH_MODEL_EVENT_${index}`,
                approximatedFunctionId: path.approximatedFunctionId,
                eventTypeEnumId: "PpetStart"
            })
        )
        return {
            events: Array.from(paths[0].findRelated("events", null, null, false)),
            parent: events[0].findRelatedOne("parametricPath", false)
        }
    },
    then({events, parent}) {
        events.length == 1
        events[0].parametricPathEventId == "MATH_MODEL_EVENT_0"
        parent.approximatedFunctionId == "MATH_MODEL_PATH_A"
    }
})

feature("the points reached by two runs of one trajectory are told apart", {
    when() {
        // moqui-device asks for the device of every run
        const devices = ec.entity.getEntityDefinition("moqui.math.TrajectoryRun").isField("deviceId")
        const device = devices ? 'deviceId="TwoRunsRobot"' : ""
        if (devices) {
            ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed">
    <moqui.device.Device deviceId="TwoRunsRobot" deviceTypeEnumId="DgtControl"/></entity-facade-xml>`).load()
        }
        ec.entity.makeDataLoader().xmlText(`<entity-facade-xml type="seed">
    <moqui.math.ApproximatedFunction approximatedFunctionId="TwoRuns" vectorSpaceEnumId="Eng2DEuclideanSpace"
        codomainTypeEnumId="AfctVector" dataStorageEnumId="AfdsPointTable"/>
    <moqui.math.ParametricPath approximatedFunctionId="TwoRuns"/>
    <moqui.math.Trajectory approximatedFunctionId="TwoRuns"/>
    <moqui.math.ApproximatedFunctionSample approximatedFunctionId="TwoRuns" approximatedFunctionSampleId="P1" sampleCode="P1" sequenceNum="1"/>
    <moqui.math.ParametricPathPoint approximatedFunctionId="TwoRuns" approximatedFunctionSampleId="P1"/>
    <moqui.math.TrajectoryPoint approximatedFunctionId="TwoRuns" approximatedFunctionSampleId="P1" pointTimeOffsetMillis="0"/>
    <moqui.math.TrajectoryRun trajectoryRunId="TwoRuns_1" approximatedFunctionId="TwoRuns" ${device}/>
    <moqui.math.TrajectoryRun trajectoryRunId="TwoRuns_2" approximatedFunctionId="TwoRuns" ${device}/>
    <moqui.math.TrajectoryPointRun trajectoryPointRunId="TwoRuns_1_P1" trajectoryRunId="TwoRuns_1" approximatedFunctionId="TwoRuns"
        approximatedFunctionSampleId="P1" ${device} positionError="0.1"/>
    <moqui.math.TrajectoryPointRun trajectoryPointRunId="TwoRuns_2_P1" trajectoryRunId="TwoRuns_2" approximatedFunctionId="TwoRuns"
        approximatedFunctionSampleId="P1" ${device} positionError="0.2"/>
</entity-facade-xml>`).load()
        const errors = run => ec.entity.find("moqui.math.TrajectoryPointRun").condition("trajectoryRunId", run).list()
            .map(p => Number(p.positionError))
        return { first: errors("TwoRuns_1"), second: errors("TwoRuns_2") }
    },
    then({ first, second }) {
        JSON.stringify(first) == "[0.1]"
        JSON.stringify(second) == "[0.2]"
    }
})
