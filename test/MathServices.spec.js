/*
 * M4 verification spec: native services (check#Math, translate#Math, load#Math,
 * run#MathModel, get#ProviderStatus), permissions, path guard, and MathTool.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

feature("check#Math, translate#Math, load#Math, and get#ProviderStatus succeed for ADMIN", {
    when() {
        login("john.doe")
        const src = "definition MatrixAlgebra : LinearAlgebra, Inference\n  let A ∈ ℝ^{2×2}\n  C ≔ A A\nmodel m1 ≔ MatrixAlgebra solved by Direct\n"
        const chk = call("moqui.math.MathServices.check#Math", { text: src })
        const tr = call("moqui.math.MathServices.translate#Math", { text: src })
        const ld = call("moqui.math.MathServices.load#Math", { text: src, persist: false })
        const st = call("moqui.math.MathServices.get#ProviderStatus", {})
        return { chk, tr, ld, st }
    },
    then({ chk, tr, ld, st }) {
        chk.valid == true
        chk.diagnostics.length == 0
        tr.xmlText.includes("MatrixAlgebra")
        tr.defs.includes("MatrixAlgebra")
        ld.mathModelIds.includes("m1")
        st.engines.some(e => e.engine == "MmsmReference" && e.capabilities.includes("TtMatrixProduct"))
    }
})

// Language.md 6.2
feature("an error of a juxtaposition says how it was read: notes of check#Math, in parentheses in a service error", {
    when() {
        login("john.doe")
        const text = "definition D : LinearAlgebra, Inference\n  let A ∈ ℝ^{2×3},  x ∈ ℝ\n  M ≔ A A\n  y ≔ x(q)\n"
        const chk = call("moqui.math.MathServices.check#Math", { text })
        let err = null
        try {
            call("moqui.math.MathServices.translate#Math", { text })
        } catch (e) {
            err = String(e)
            ec.message.clearErrors()
        }
        return { d: chk.diagnostics, err }
    },
    then({ d, err }) {
        d.length == 2
        d[0].code == "M004"
        d[0].notes[0] == "read as a matrix product: `A` (2×3, declared at line 2) and `A` (2×3, declared at line 2)"
        d[0].notes[1] == "for the product of the elements write `A ⊙ A`"
        d[1].notes[0] == "read as a product: `x` is the value declared at line 2, not a function"
        err.includes("M004 3:9 incompatible shapes for matrix product: (2x3) * (2x3) (read as a matrix product:")
    }
})

feature("services reject callers without MATH_MODEL_RUN and reject path traversal", {
    when() {
        login("joe@public.com")
        let permErr = null
        try {
            call("moqui.math.MathServices.check#Math", { text: "definition D : LinearAlgebra, Inference\n  let x ∈ ℝ^{2}\n" })
        } catch (e) {
            permErr = String(e)
            ec.message.clearErrors()
        }
        login("john.doe")
        let pathErr = null
        try {
            call("moqui.math.MathServices.check#Math", { location: "../etc/passwd" })
        } catch (e) {
            pathErr = String(e)
            ec.message.clearErrors()
        }
        let xorErr = null
        try {
            call("moqui.math.MathServices.check#Math", { text: "x", location: "a.math" })
        } catch (e) {
            xorErr = String(e)
            ec.message.clearErrors()
        }
        return { permErr, pathErr, xorErr }
    },
    then({ permErr, pathErr, xorErr }) {
        permErr != null
        pathErr != null
        pathErr.includes("..")
        xorErr != null
    }
})

feature("MathTool is accessible via ec.factory.getTool('Math')", {
    when() {
        login("john.doe")
        const tool = ec.factory.getTool("Math")
        const chk = tool.check("definition D : LinearAlgebra, Inference\n  let x ∈ ℝ^{2}\n")
        const st = tool.status()
        return { chk, st }
    },
    then({ chk, st }) {
        chk.valid == true
        st.engines.length > 0
    }
})

feature("a .math runs the same from the service builder, inside the caller's transaction, and from the Math tool", {
    when() {
        login("john.doe")
        const request = { location: "component://moqui-math/test/math/matrix_product.math",
            inputs: { A: [[1, 2, 3], [4, 5, 6]] }, outputs: ["C"] }
        // what <service-call in-map out-map> compiles to (docs/Usage.md)
        const before = ec.transaction.isTransactionInPlace()
        const began = ec.transaction.begin(null)
        const service = ec.service.sync().name("moqui.math.MathServices.run#MathModel").parameters(request).call()
        const during = ec.transaction.isTransactionInPlace()
        const active = ec.transaction.getStatus() == 0
        ec.transaction.commit(began)
        const tool = ec.factory.getTool("Math").run(request)
        const text = ec.resource.getLocationText(request.location, false)
        const short = ec.factory.getTool("Math").run(text, request.inputs)
        return { before, began, during, active, service, tool, short }
    },
    then({ before, began, during, active, service, tool, short }) {
        // by hand, as in MathRun
        const C = JSON.stringify([[58, 64], [139, 154]])
        JSON.stringify(service.results.C) == C
        JSON.stringify(tool.results.C) == C
        JSON.stringify(short.results.C) == C
        tool.engine == service.engine
        before || began
        during == true
        active == true
    }
})

feature("a location is a .math file of a component; the Math tool refuses a parameter it does not have", {
    when() {
        login("john.doe")
        const failure = fn => {
            try {
                fn()
                return ""
            } catch (e) {
                ec.message.clearErrors()
                return String(e)
            }
        }
        const check = location => failure(() => call("moqui.math.MathServices.run#MathModel", { location }))
        return {
            other: check("component://moqui-math/MoquiConf.xml"),
            unknown: check("component://no-such-app/math/plan.math"),
            parent: check("component://moqui-math/../moqui-math/test/math/matrix_product.math"),
            // the directory of another component is looked up: the file is not there
            absent: check("component://mr-mantle/math/no_such_plan.math"),
            name: failure(() => ec.factory.getTool("Math").run({ location: "a.math", input: {} }))
        }
    },
    then({ other, unknown, parent, absent, name }) {
        other.includes("is not a `.math` file")
        unknown.includes("no component no-such-app")
        parent.includes("..")
        absent.includes("cannot resolve path `math/no_such_plan.math`")
        name.includes("has no parameter `input`")
    }
})
