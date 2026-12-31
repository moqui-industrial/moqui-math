/*
 * A caller without the permissions of moqui-math (R050): every service that computes, translates or writes refuses
 * him before it reads anything, a model run before by someone who may (its values cached) included; no refusal tells
 * a value of the model, no MathModelRun is made, and the model is not changed.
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
const SECRET = 7319.25
const TEXT = (k) => "definition Guarded : LinearAlgebra\n  let x ∈ ℝ^{2}\n  let k ∈ ℝ\n  y ≔ k * x\n\n" +
    "model guarded ≔ Guarded solved by Reference\n  where x = (1, 2),  k = " + k + "\n"

function failure(fn) {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}

const runs = () => ec.entity.find("moqui.math.MathModelRun").useCache(false).count()

feature("a caller without MATH_MODEL_RUN or MATH_MODEL_EDIT gets no value, no run and no change (R050)", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: TEXT(SECRET), persist: true, replace: true })
        const before = call(S + "run#MathModel", { mathModelId: "guarded", outputs: ["y"] }).results.y
        const y = ec.entity.find("moqui.math.Transformation").condition("transformationId", "Guarded_y").one()
        const counted = runs()
        login("joe@public.com")
        const tried = {
            check: failure(() => call(S + "check#Math", { text: TEXT(1) })),
            translate: failure(() => call(S + "translate#Math", { text: TEXT(1) })),
            load: failure(() => call(S + "load#Math", { text: TEXT(1) })),
            replace: failure(() => call(S + "load#Math", { text: TEXT(1), persist: true, replace: true })),
            byId: failure(() => call(S + "run#MathModel", { mathModelId: "guarded", outputs: ["y"] })),
            byText: failure(() => call(S + "run#MathModel", { text: TEXT(SECRET), outputs: ["y"] })),
            transformation: failure(() => call(S + "run#Transformation", { transformationId: y.transformationId })),
            written: failure(() => call(S + "run#Transformation", { transformationId: y.transformationId, persist: true })),
            connected: failure(() => call(S + "run#ConnectedMathModels", { mathModelId: "guarded", outputs: ["y"] }))
        }
        const recorded = runs() - counted
        login("john.doe")
        const after = call(S + "run#MathModel", { mathModelId: "guarded", outputs: ["y"] }).results.y
        return { before, after, tried, recorded }
    },
    then({ before, after, tried, recorded }) {
        JSON.stringify(before) == JSON.stringify([SECRET, 2 * SECRET])
        Object.values(tried).every(e => e != null && (e.includes("MATH_MODEL_RUN") || e.includes("MATH_MODEL_EDIT")))
        Object.values(tried).every(e => !e.includes("7319") && !e.includes("14638"))
        recorded == 0
        JSON.stringify(after) == JSON.stringify(before)
    }
})
