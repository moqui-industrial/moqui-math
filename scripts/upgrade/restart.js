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

feature("after a restart connected models run from their records, on tables of two sizes", {
    when() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
        const weights = R => {
            const N = R.map((_, i) => "day" + i), K = R[0].map((_, i) => "asset" + i)
            return call(S + "run#ConnectedMathModels", { mathModelId: "minimum_variance", outputs: ["w"], inputs: {
                centered_returns: { N, K, R }, return_covariance: { N, K, n: R.length }, minimum_variance: { K } } }).results.w
        }
        return {
            three: weights([[2, 9, 4], [4, 3, 8], [6, 5, 1], [8, 7, 7]]),
            two: weights([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        }
    },
    then({ three, two }) {
        // numpy, as in MathConnected.spec.js; a covariance that is a multiple of the identity gives equal weights
        three.every((x, i) => Math.abs(x - [0.33606557377049184, 0.41803278688524587, 0.24590163934426226][i]) < 1e-6)
        near(two, [0.5, 0.5])
    }
})

feature("after a restart a model predicts with what runs of the process before learned", {
    when() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
        const { given, expected, columns: B } = JSON.parse(ec.resource.getLocationText("component://moqui-math/test/fixtures/learning/learning.json", false))
        const { scale, value, chance } = JSON.parse(ec.resource.getLocationText(EXCHANGE + "trained.json", false))
        const from = (mathModelRunId, symbol) => ({ mathModelRunId, symbol })
        const inputs = B => ({ M: given.new.map((_, i) => "m" + i), B, X: given.new, "μ": from(scale), "σ": from(scale),
            w: from(value), b: from(value), v: from(chance, "w"), a: from(chance, "b") })
        const predict = B => call(S + "run#MathModel", { mathModelId: "predict_rows", inputs: inputs(B), outputs: ["value", "chance"] }).results
        return { said: predict(B), expected, turned: failure(() => predict(B.slice().reverse())) }
    },
    then({ said, expected, turned }) {
        // numpy, test/fixtures/learning/learning.py
        said.value.every((x, i) => Math.abs(x - expected.value[i]) < 1e-7)
        said.chance.every((x, i) => Math.abs(x - expected.chance[i]) < 1e-7)
        // the columns in another order are refused, not exchanged
        String(turned).includes("E031")
    }
})
