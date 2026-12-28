/*
 * Coordinate systems (Language.md 11.2, rule 4, and 11.3): a model is read with the basis, the metric and the origin of
 * the systems its vectors are in; a replace leaves them; a released definition is not replaced.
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

function count(entity, field, id) {
    return ec.entity.find("moqui.math." + entity).condition(field, id).useCache(false).count()
}

function text(def, model, frames) {
    return [
        "definition " + def + " \"A displacement in an oblique frame\" : LinearAlgebra, Analysis",
        "  let v = (3, 4)",
        "  let A = [1 0; 0 1]",
        frames ? "  let world, tcp be coordinate systems in ℝ²" : "",
        frames ? "  T_{world→tcp} ≔ A" : "",
        "  y ≔ 2 v",
        "model " + model + " ≔ " + def + " solved by Direct",
        ""
    ].join("\n")
}

const load = t => call("moqui.math.MathServices.load#Math", { text: t, persist: true, replace: true })

function store(entity, fields) {
    ec.entity.makeValue("moqui.math." + entity).setAll(fields).createOrUpdate()
}

// basis (2, 0), (0, 1) with origin (1, 2): G = diag(4, 1)
function geometry(frame) {
    store("Vector", { vectorId: "FrameTestO", symbol: "o", dimension: 2 })
    store("Vector", { vectorId: "FrameTestE1", symbol: "v", dimension: 2 })
    store("Vector", { vectorId: "FrameTestE2", symbol: "y", dimension: 2 })
    store("Matrix", { matrixId: "FrameTestG", symbol: "A", rows: 2, cols: 2 })
    store("MatrixComponent", { matrixComponentId: "FrameTestG11", matrixId: "FrameTestG", rowIndex: 0, colIndex: 0, realValue: 4 })
    store("MatrixComponent", { matrixComponentId: "FrameTestG22", matrixId: "FrameTestG", rowIndex: 1, colIndex: 1, realValue: 1 })
    store("CoordinateSystem", { coordinateSystemId: frame, name: frame, vectorSpaceEnumId: "EngNDEuclideanSpace", originVectorId: "FrameTestO" })
    store("CoordinateSystemBaseVector", { coordinateSystemId: frame, vectorId: "FrameTestE1", baseIndex: 0 })
    store("CoordinateSystemBaseVector", { coordinateSystemId: frame, vectorId: "FrameTestE2", baseIndex: 1 })
    store("CoordinateSystemMetric", { coordinateSystemId: frame, gramMatrixId: "FrameTestG" })
}

const whole = frame => [count("CoordinateSystem", "coordinateSystemId", frame),
    count("CoordinateSystemBaseVector", "coordinateSystemId", frame), count("CoordinateSystemMetric", "coordinateSystemId", frame),
    count("MatrixComponent", "matrixId", "FrameTestG"), count("Vector", "vectorId", "FrameTestO")].join(",")

feature("a model is read with the basis, metric and origin of a shared frame, runs the same, and a replace leaves the frame", {
    when() {
        login("john.doe")
        load(text("FramePlan", "frame_plan", false))
        geometry("FrameTestShared")
        store("Vector", { vectorId: "FramePlan_v", coordinateSystemId: "FrameTestShared" })
        const read = () => JSON.parse(call("moqui.math.MathServices.read#MathModel", { mathModelId: "frame_plan" }).canonical)
        const go = () => call("moqui.math.MathServices.run#MathModel", { mathModelId: "frame_plan", outputs: ["y"] })
        const hash = r => JSON.parse(ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId)
            .useCache(false).one().parameters).modelHash
        const stored = read()
        const first = go()
        store("MatrixComponent", { matrixComponentId: "FrameTestG11", matrixId: "FrameTestG", rowIndex: 0, colIndex: 0, realValue: 9 })
        const second = go()
        load(text("FramePlan", "frame_plan", false))
        return { stored, y: first.results.y, hashes: [hash(first), hash(second)], left: whole("FrameTestShared"), after: read() }
    },
    then({ stored, y, hashes, left, after }) {
        Object.keys(stored["moqui.math.CoordinateSystemBaseVector"]).length == 2
        Object.keys(stored["moqui.math.CoordinateSystemMetric"]).length == 1
        stored["moqui.math.MatrixComponent"].FrameTestG11.realValue == "4"
        Boolean(stored["moqui.math.Vector"].FrameTestO)
        // the frame's vectors have the symbols v and y too: they are not the model's
        y.join(",") == "6,8"
        // another metric is another model
        hashes[0] != hashes[1]
        left == "1,2,1,2,1"
        // the new text has no frame
        after["moqui.math.CoordinateSystem"] == null
    }
})

feature("a replace deletes the frames the text no longer has, but not one that was given a geometry", {
    when() {
        login("john.doe")
        load(text("FrameOwn", "frame_own", true))
        const before = [count("CoordinateSystem", "coordinateSystemId", "FrameOwn_world"), count("CoordinateSystem", "coordinateSystemId", "FrameOwn_tcp")]
        geometry("FrameOwn_tcp")
        // the same text again: the frame keeps its geometry
        load(text("FrameOwn", "frame_own", true))
        const again = whole("FrameOwn_tcp")
        load(text("FrameOwn", "frame_own", false))
        const after = [count("CoordinateSystem", "coordinateSystemId", "FrameOwn_world"), whole("FrameOwn_tcp"),
            count("CoordinateSystemTransformation", "sourceCoordinateSystemId", "FrameOwn_world")]
        return { before, again, after }
    },
    then({ before, again, after }) {
        before.join(",") == "1,1"
        again == "1,2,1,2,1"
        after.join(" ") == "0 1,2,1,2,1 0"
    }
})

feature("the space of two systems is declared, stays in the records, and is read back from them without its text", {
    when() {
        login("john.doe")
        load(text("FrameSpace", "frame_space", true))
        const one = (entity, field, id) => ec.entity.find("moqui.math." + entity).condition(field, id).useCache(false).one()
        const systems = ["FrameSpace_world", "FrameSpace_tcp"].map(id => one("CoordinateSystem", "coordinateSystemId", id).vectorSpaceEnumId)
        const map = one("Transformation", "transformationId", "FrameSpace_T_world_to_tcp")
        const matrix = one("Matrix", "matrixId", "FrameSpace_A")
        // from the records alone: the model's id, no text. No engine runs a change of coordinates (TtLinearMap,
        // OpenWork.md), so the model is read back, not run
        const canonical = JSON.parse(call("moqui.math.MathServices.read#MathModel", { mathModelId: "frame_space" }).canonical)
        const without = failure(() => load(text("FrameSpace", "frame_space", true).replace(" in ℝ²", "")))
        return { systems, map, matrix, canonical, without }
    },
    then({ systems, map, matrix, canonical, without }) {
        systems.join(",") == "Eng2DEuclideanSpace,Eng2DEuclideanSpace"
        map.domainSpaceEnumId == "Eng2DEuclideanSpace"
        map.codomainSpaceEnumId == "Eng2DEuclideanSpace"
        map.transformationTypeEnumId == "TtLinearMap"
        // the matrix has no space of its own, new or deprecated
        matrix.vectorSpaceEnumId == null
        matrix.domainSpaceEnumId == null
        canonical["moqui.math.Transformation"].FrameSpace_T_world_to_tcp.domainSpaceEnumId == "Eng2DEuclideanSpace"
        canonical["moqui.math.CoordinateSystem"].FrameSpace_world.vectorSpaceEnumId == "Eng2DEuclideanSpace"
        // no space, no system: the text is refused and the stored model is as it was
        without.includes("M046")
        without.includes("in ℝ³")
    }
})

feature("a released definition is not replaced, and its changes are in the audit log", {
    when() {
        login("john.doe")
        const status = s => store("MathModelDef", { mathModelDefId: "FrameReleased", releaseStatusId: s })
        if (count("MathModelDef", "mathModelDefId", "FrameReleased") > 0) status("MathModelDraft")
        load(text("FrameReleased", "frame_released", false))
        const refused = ["MathModelApproved", "MathModelProduction", "MathModelDeprecated", "MathModelRetired"].map(s => {
            status(s)
            return failure(() => load(text("FrameReleased", "frame_released", false)))
        })
        status("MathModelTested")
        const tested = failure(() => load(text("FrameReleased", "frame_released", false)))
        const log = ec.entity.find("moqui.entity.EntityAuditLog").condition("changedEntityName", "moqui.math.MathModelDef")
            .condition("pkPrimaryValue", "FrameReleased").condition("newValueText", "MathModelProduction").useCache(false).count()
        return { refused, tested, log }
    },
    then({ refused, tested, log }) {
        refused.filter(m => String(m).includes("the definition FrameReleased is released")).length == 4
        tested == null
        log > 0
    }
})
