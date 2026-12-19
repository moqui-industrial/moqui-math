/*
 * The arm of test/fixtures/robot/six_axes.math from its records: forward, inverse and forward again. Every solution, the
 * singular places and the limits are in crates/math-engines/tests/robot.rs; the oracle is six_axes.py, numpy alone.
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
