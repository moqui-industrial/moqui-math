/*
 * A .math as a script (docs/Usage.md): ec.resource.script, which <script location="….math"/> compiles to.
 */
const PRODUCT = "component://moqui-math/test/math/matrix_product.math"
const MIX = "component://moqui-math/test/fixtures/script/mix.math"

const thrown = fn => {
    try {
        fn()
        return ""
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
}
const run = (location, names) => {
    ec.context.push()
    try {
        ec.context.putAll(names)
        const value = ec.resource.script(location)
        return { value, C: ec.context.C, x: ec.context.x, B: ec.context.B }
    } finally {
        ec.context.pop()
    }
}

spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

feature("a .math script reads the names of the context and writes its symbols, as run#MathModel", {
    when() {
        login("john.doe")
        const A = [[1, 2, 3], [4, 5, 6]]
        const service = ec.service.sync().name("moqui.math.MathServices.run#MathModel")
            .parameters({ location: PRODUCT, inputs: { A } }).call()
        // B has its value in the file: the context's is not read, and stays
        const script = run(PRODUCT, { A, B: "mine" })
        const missing = thrown(() => run(PRODUCT, { B: 1 }))
        return { service, script, missing }
    },
    then({ service, script, missing }) {
        // by hand, as in MathRun
        JSON.stringify(script.C) == JSON.stringify([[58, 64], [139, 154]])
        JSON.stringify(script.value.results) == JSON.stringify(service.results)
        script.value.engine == service.engine
        script.value.mathModelRunId == null
        script.B == "mine"
        missing.includes("matrix_product.math:3:")
        missing.includes("symbol `A` has no value")
    }
})

feature("a set and its data come from the context, a value of the file wins, and no solution leaves null", {
    when() {
        login("john.doe")
        const data = { J: ["a", "b"], p: { b: 2, a: 3 }, low: 2 }
        const solved = run(MIX, { ...data, cap: 4 })
        // x has a value of an earlier run
        const infeasible = run(MIX, { ...data, cap: 1, x: [3, 1] })
        return { solved, infeasible }
    },
    then({ solved, infeasible }) {
        // by hand: one of each (low = 1 in the file), the rest of the capacity to a; 3·3 + 2·1
        Math.abs(solved.x[0] - 3) < 1e-6
        Math.abs(solved.x[1] - 1) < 1e-6
        Math.abs(solved.value.results.objective - 11) < 1e-6
        infeasible.value.status == "Infeasible"
        infeasible.x === null
    }
})

feature("a .math script needs MATH_MODEL_RUN", {
    when() {
        login("joe@public.com")
        return { refused: thrown(() => run(PRODUCT, { A: [[1, 2, 3], [4, 5, 6]] })) }
    },
    then({ refused }) {
        refused.includes("MATH_MODEL_RUN")
    }
})
