/* Stage 3 of rehearse_upgrade.py: a process that wrote nothing runs by id what the one before stored. */
const EXCHANGE = "@EXCHANGE@/"
const S = "moqui.math.MathServices."
const near = (a, b) => Array.isArray(b) ? a.length == b.length && b.every((x, i) => near(a[i], x)) : Math.abs(Number(a) - b) < 1e-9
const run = (mathModelId, outputs) => call(S + "run#MathModel", { mathModelId, outputs }).results
const failure = fn => { try { fn(); return null } catch (e) { ec.message.clearErrors(); return String(e) } }

feature("after a restart the models run by id without a source, with their files and the converted series", {
    when() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
        const speed = ec.entity.find("moqui.math.ApproximatedFunction").condition({ parentFunctionId: "LEG_JOINTS", derivativeOrder: 1 })
            .condition("approximatedFunctionId", "like", "AFD%").one()
        return {
            canonical: call(S + "read#MathModel", { mathModelId: "upgrade_pca" }).canonical,
            written: ec.resource.getLocationText(EXCHANGE + "canonical.json", false),
            pca: run("upgrade_pca", ["μ", "C", "Λ", "R"]),
            halves: ["f16", "f32", "f64"].map(n => run("upgrade_" + n, ["B"]).B),
            integers: failure(() => run("upgrade_i64", ["A"])) || run("upgrade_i64", ["A"]).A,
            speed: call(S + "evaluate#ApproximatedFunction", { approximatedFunctionId: speed.approximatedFunctionId, points: [0, 0.1, 0.3] }).values
        }
    },
    then({ canonical, written, pca, halves, integers, speed }) {
        canonical == written
        // by hand: the rows are on the line y = 2 x; the rebuilt covariance does not depend on the sign of the eigenvectors
        near(pca["μ"], [[3, 6]])
        near(pca.C, [[2.5, 5], [5, 10]])
        near(pca["Λ"], [[0, 0], [0, 12.5]])
        near(pca.R, [[2.5, 5], [5, 10]])
        JSON.stringify(halves) == JSON.stringify(Array(3).fill([[3, -4.5], [1, 2048]]))
        JSON.stringify(integers) == "[[9007199254740991,-9007199254740991],[3,-4]]"
        near(speed, [[0, -1], [0.2, -1], [0.6, -1]])
    }
})
