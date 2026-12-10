/*
 * Phase 3, 2-ter a (Language.md 8.6): `solved by <Engine>` runs the engine named as the method with its default
 * solver; `with` gives the model's engine settings, which replace the seed defaults for that model (a Parameter
 * with mathModelId); a setting of another engine is M029 when translating.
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

const ROSEN = n => "definition Rosen : Nlp, Optimisation\n" +
    "\n" +
    "  min_{x, y ∈ ℝ}  (1 − x)² + 100 (y − x²)²\n" +
    "\n" +
    "model rosen_settings ≔ Rosen solved by " + n + "\n" +
    "  starting from x = −1.2, y = 1\n"

feature("solved by an engine with a setting of the model: the engine runs with it, and a setting of another engine is M029", {
    when() {
        login("john.doe")
        const r = call("moqui.math.MathServices.run#MathModel",
            { text: ROSEN("Argmin with ArgminMaxIters = 3"), persist: true, replace: true, outputs: ["x", "y"] })
        const run = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId).one()
        const setting = ec.entity.find("moqui.math.Parameter").condition("parameterId", "rosen_settings.ArgminMaxIters").one()
        const foreign = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: ROSEN("QuasiNewton with ClarabelMaxIter = 400") }))
        return { r, run, setting, foreign }
    },
    then({ r, run, setting, foreign }) {
        r.engine == "MmsmArgmin"
        run.messages.includes("L-BFGS")
        run.messages.includes(", 3 iterations")
        Math.abs(r.results.x - 1) > 1e-3
        setting.mathModelId == "rosen_settings"
        setting.numericValue == 3
        foreign.includes("M029")
        foreign.includes("`ClarabelMaxIter` is a setting of MmsmClarabel, the method MmsmQuasiNewton runs on MmsmArgmin")
    }
})

/*
 * Phase 3, 2-ter e (Language.md 8.6, choice settings): a setting of type PtEnumeration takes the enumCode of one of
 * its choices; it is the Parameter with parameterEnumId, read back from the database for a run by mathModelId.
 */
feature("a choice setting is stored as its enum and runs the solver it names from the database", {
    when() {
        login("john.doe")
        call("moqui.math.MathServices.run#MathModel", {
            text: ROSEN("QuasiNewton with ArgminQuasiNewton = Bfgs, ArgminLineSearch = HagerZhang"),
            persist: true, replace: true, outputs: ["x"]
        })
        const r = call("moqui.math.MathServices.run#MathModel", { mathModelId: "rosen_settings", outputs: ["x", "y"] })
        const run = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId).one()
        const update = ec.entity.find("moqui.math.Parameter").condition("parameterId", "rosen_settings.ArgminQuasiNewton").one()
        const wrong = failure(() => call("moqui.math.MathServices.run#MathModel",
            { text: ROSEN("QuasiNewton with ArgminLineSearch = Wolfe") }))
        return { r, run, update, wrong }
    },
    then({ r, run, update, wrong }) {
        run.messages.includes("argmin: BFGS, Hager-Zhang line search")
        Math.abs(r.results.x - 1) < 1e-6
        Math.abs(r.results.y - 1) < 1e-6
        update.parameterEnumId == "AqnBfgs"
        update.numericValue == null
        wrong.includes("M029")
        wrong.includes("takes one of MoreThuente, HagerZhang, Backtracking: given Wolfe")
    }
})
