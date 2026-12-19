/*
 * The arm of test/fixtures/robot/six_axes.math from its records: forward, inverse and forward again. Every solution, the
 * singular places and the limits are in crates/math-engines/tests/robot.rs; the oracle is six_axes.py, numpy alone.
 * The arms with the inverse in closed form: crates/math-engines/tests/robot_closed.rs, the oracle wrist.py.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const S = "moqui.math.MathServices."
const HOME = "component://moqui-math/test/fixtures/robot/six_axes"

feature("the joints of a place put the hand there again, each model run from the database", {
    when() {
        login("john.doe")
        const arm = JSON.parse(ec.resource.getLocationText(HOME + ".json", false))
        call(S + "load#Math", { location: HOME + ".math", persist: true, replace: true })
        const run = (mathModelId, inputs, outputs) => call(S + "run#MathModel", { mathModelId, outputs,
            inputs: Object.assign(Object.fromEntries(arm.screws.map((s, i) => ["S_" + (i + 1), s])), { H: arm.home }, inputs) })
        const forward = (q) => run("arm_forward", { q, lower: arm.lower, upper: arm.upper }, ["T", "r", "inside"])
        const far = (a, b) => Math.max(...a.flat().map((x, i) => Math.abs(x - b.flat()[i])))
        const { q, pose } = arm.cases[0]
        const first = forward(q)
        const start = q.map((x, i) => x + (i % 2 ? 0.1 : -0.1))
        const back = run("arm_inverse", { start, T: { mathModelRunId: first.mathModelRunId } }, ["p"])
        const joints = start.map((x, i) => x + back.results.p[i])
        const again = forward(joints)
        return { first: far(first.results.T, pose), status: back.status, joints: far(joints, q), again: far(again.results.T, pose),
            rank: first.results.r, inside: first.results.inside }
    },
    then({ first, status, joints, again, rank, inside }) {
        first < 1e-13
        status == "Solved"
        joints < 1e-9
        again < 1e-10
        Number(rank) == 6
        Number(inside) == 1
    }
})

feature("the closed inverse of a spherical wrist gives every solution, each model run from the database", {
    when() {
        login("john.doe")
        const ROBOT = "component://moqui-math/test/fixtures/robot/"
        for (const name of ["two_axes_forward", "two_axes_inverse", "wrist_forward", "wrist_inverse"])
            call(S + "load#Math", { location: ROBOT + name + ".math", persist: true, replace: true })
        const run = (mathModelId, outputs, inputs) => {
            const results = call(S + "run#MathModel", { mathModelId, outputs, inputs: inputs || {} }).results
            return outputs.map(o => Number(results[o]))
        }
        const named = (names, values) => Object.fromEntries(names.map((n, i) => [n, values[i]]))
        const far = (a, b) => Math.max(...a.map((x, i) => Math.abs(x - b[i])))
        const oracle = JSON.parse(ec.resource.getLocationText(ROBOT + "wrist.json", false))
        const AXES = ["q0", "q1", "q2", "q3", "q4", "q5"]
        const { q, place } = oracle.cases[2]
        const forward = far(run("wrist_forward", oracle.pose, named(AXES, q)), place)
        const errors = []
        for (const shoulder of [1, -1]) for (const elbow of [1, -1]) for (const wrist of [1, -1]) {
            const joints = run("wrist_inverse", AXES, Object.assign(named(oracle.pose, place), { shoulder, elbow, wrist }))
            errors.push(far(run("wrist_forward", oracle.pose, named(AXES, joints)), place))
        }
        return { forward, solutions: errors.length, back: Math.max(...errors), tip: far(run("two_axes_forward", ["x", "y"]), [2, 1]),
            elbow: far(run("two_axes_inverse", ["q", "r", "miss"]), [0, Math.PI / 2, 0]) }
    },
    then({ forward, solutions, back, tip, elbow }) {
        forward < 1e-9
        solutions == 8
        back < 1e-9
        tip < 1e-12
        elbow < 1e-12
    }
})
