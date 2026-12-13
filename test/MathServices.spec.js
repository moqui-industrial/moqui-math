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

