/*
 * Phase 3, section 5: MmsmScip. With a worker at moqui-math@worker-path that offers MmsmScip (the launcher
 * podman/moqui-math-worker, docs/Worker.md), the corpus MILP ampl_multmip1 written `solved by CuttingPlane` gives
 * HiGHS's optimum, a MINLP with a non-convex objective and one with e^x reach their optima computed by hand, through
 * run#MathModel; an infeasible model is a status without values. Without such a worker each feature skips, never
 * passes.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

function requireScip() {
    const st = call("moqui.math.MathServices.get#ProviderStatus", {})
    if (!st.workerStatus.engines.includes("MmsmScip")) {
        skip("no worker offering MmsmScip at moqui-math@worker-path (podman/moqui-math-worker, docs/Worker.md)")
    }
}

function close(a, b, tol) {
    return Math.abs(a - b) <= tol * (1 + Math.abs(b))
}

function run(lines) {
    return call("moqui.math.MathServices.run#MathModel", { text: lines.join("\n") + "\n" })
}

feature("the corpus MILP solved by CuttingPlane gives HiGHS's optimum on SCIP", {
    when() {
        login("john.doe")
        requireScip()
        const text = ec.resource.getLocationText("component://moqui-math/test/math/ampl_multmip1.math", false)
        return call("moqui.math.MathServices.run#MathModel", { text: text.replace("solved by BranchAndBound", "solved by CuttingPlane") })
    },
    then(r) {
        // O1→D1 and O2→D2: 20·4 + 30·4 + 100 + 120
        r.engine == "MmsmScip"
        r.status == "Solved"
        close(r.results.objective, 420, 1e-9)
        JSON.stringify(r.results.Use) == JSON.stringify([[1, 0], [0, 1]])
    }
})

feature("MINLPs reach their optima on SCIP", {
    when() {
        login("john.doe")
        requireScip()
        return {
            area: run([
                "definition ScipArea \"integer area\" : MixedIntegerQuadraticProgram, Optimisation",
                "  max_{x, y ∈ ℤ}  x y",
                "  s.t.",
                "    side:  x + 3y ≤ 14",
                "    c:  x ≥ 0",
                "    d:  y ≥ 0",
                "model scip_area ≔ ScipArea solved by Scip"
            ]),
            grow: run([
                "definition ScipGrow \"growth\" : NonlinearProgram, Optimisation",
                "  max_{x ∈ ℝ}  x",
                "  s.t.",
                "    cap:  e^{x} ≤ 5",
                "model scip_grow ≔ ScipGrow solved by Scip"
            ])
        }
    },
    then(r) {
        // max x y with x + 3y ≤ 14: y = 1…4 give 11, 16, 15, 8; max x with e^x ≤ 5: ln 5
        r.area.engine == "MmsmScip"
        r.area.results.x == 8 && r.area.results.y == 2
        close(r.area.results.objective, 16, 1e-9)
        close(r.grow.results.x, Math.log(5), 1e-6)
    }
})

feature("an infeasible model is a status without values on SCIP", {
    when() {
        login("john.doe")
        requireScip()
        return run([
            "definition ScipNever \"never\" : MixedIntegerLinearProgram, Optimisation",
            "  max_{x ∈ ℤ}  x",
            "  s.t.",
            "    low:  2x ≥ 3",
            "    high: 2x ≤ 3.5",
            "model scip_never ≔ ScipNever solved by Scip"
        ])
    },
    then(r) {
        r.engine == "MmsmScip"
        r.status == "Infeasible" || r.status == "InfeasibleOrUnbounded"
        r.results.x === undefined
    }
})
