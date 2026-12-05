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

feature("run#MathModel rejects unbacked solvingMethod MmsmJax explicitly", {
    when() {
        login("john.doe")
        const src = "definition D1 : DeepLearningModel, Inference\n  let x ∈ ℝ^{2}\n  y ≔ ReLU(x)\nmodel jax_m ≔ D1 solved by Jax\n"
        let err = null
        try {
            call("moqui.math.MathServices.run#MathModel", { text: src })
        } catch (e) {
            err = String(e)
            ec.message.clearErrors()
        }
        return { err }
    },
    then({ err }) {
        err != null
        err.includes("nessuna engine per MmsmJax")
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

feature("run#MathModel on MmsmLibTorch without installed worker reports 'worker non installato'", {
    when() {
        login("john.doe")
        const src = "definition D1 : DeepLearningModel, Inference\n  let x ∈ ℝ^{2}\n  y ≔ ReLU(x)\nmodel torch_m ≔ D1 solved by LibTorch\n"
        let err = null
        try {
            call("moqui.math.MathServices.run#MathModel", { text: src })
        } catch (e) {
            err = String(e)
            ec.message.clearErrors()
        }
        return { err }
    },
    then({ err }) {
        err != null
        err.includes("worker non installato")
    }
})
