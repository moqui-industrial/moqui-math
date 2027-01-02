/*
 * Phase 3, section 4: MmsmHighs. With a worker at moqui-math@worker-path that offers MmsmHighs (the launcher
 * podman/moqui-math-worker, docs/Worker.md), the corpus models written `solved by Simplex` or `BranchAndBound` run as
 * written through run#MathModel and reach their published or hand-computed optima; a MILP stored and run again from
 * its mathModelId gives the same plan; an infeasible model is a status without values. Without such a worker each
 * feature skips, never passes.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

function requireHighs() {
    const st = call("moqui.math.MathServices.get#ProviderStatus", {})
    if (!st.workerStatus.engines.includes("MmsmHighs")) {
        skip("no worker offering MmsmHighs at moqui-math@worker-path (podman/moqui-math-worker, docs/Worker.md)")
    }
}

function corpus(name) {
    return ec.resource.getLocationText("component://moqui-math/test/math/" + name + ".math", false)
}

function close(a, b, tol) {
    return Math.abs(a - b) <= tol * (1 + Math.abs(b))
}

// the objective of each model: ortools-lp at the vertex x + 2y = 14, x − y = 2; production-plan at
// 2x₁ + x₂ = 100, x₁ + 2x₂ = 80; transport, steel and diet as published (Fourer, Gay and Kernighan, ch. 1–3); load-limit at its
// bound; premium-floor at its upper bounds; multmip1 O1→D1 and O2→D2: 20·4 + 30·4 + 100 + 120; shortest-path by
// s → b → a → t and shift-assignment by enumeration (the sources of the corpus files)
const OPTIMA = {
    ortools_lp: 34, production_plan: 2200, plan_transport: 196200, plan_steel: 192000, load_limit: 12,
    premium_floor: 3100, plan_diet: 88.2, plan_multmip1: 420, shortest_path: 8, shift_assignment: 21
}

feature("the corpus models solved by Simplex or BranchAndBound reach their optima on HiGHS", {
    when() {
        login("john.doe")
        requireHighs()
        const out = {}
        for (const name of Object.keys(OPTIMA)) {
            out[name] = call("moqui.math.MathServices.run#MathModel", { text: corpus(name) })
        }
        return out
    },
    then(out) {
        Object.keys(OPTIMA).every(name => out[name].engine == "MmsmHighs" && out[name].status == "Solved")
        Object.keys(OPTIMA).every(name => close(out[name].results.objective, OPTIMA[name], 1e-9))
        // plan_steel: Make = (6000, 1400); multmip1 opens O1→D1 and O2→D2 only
        close(out.plan_steel.results.Make[0], 6000, 1e-9) && close(out.plan_steel.results.Make[1], 1400, 1e-9)
        JSON.stringify(out.plan_multmip1.results.Use) == JSON.stringify([[1, 0], [0, 1]])
    }
})

feature("a MILP stored and run again from its mathModelId gives the same plan", {
    when() {
        login("john.doe")
        requireHighs()
        const fromText = call("moqui.math.MathServices.run#MathModel", { text: corpus("plan_multmip1"), persist: true, replace: true })
        const model = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", fromText.mathModelRunId)
            .useCache(false).one().mathModelId
        return { fromText, fromDb: call("moqui.math.MathServices.run#MathModel", { mathModelId: model }) }
    },
    then(r) {
        const fromText = r.fromText, fromDb = r.fromDb
        fromText.status == "Solved"
        fromDb.status == "Solved"
        close(fromDb.results.objective, 420, 1e-9)
        JSON.stringify(fromDb.results.Trans) == JSON.stringify(fromText.results.Trans)
    }
})

feature("sets, tuples and data by member name given by the run reach the worker", {
    when() {
        login("john.doe")
        requireHighs()
        // the roads (s, a) and (b, t) closed, (s, t) opened with length 7: s → b → a → t is 8 long, s → t 7
        return call("moqui.math.MathServices.run#MathModel", {
            text: corpus("shortest_path"),
            inputs: {
                V: ["t", "s", "a", "b"],
                E: [["s", "b"], ["b", "a"], ["a", "t"], ["s", "t"]],
                c: { s: { b: 1, t: 7 }, b: { a: 2 }, a: { t: 5 } },
                b: { s: 1, a: 0, b: 0, t: -1 }
            }
        })
    },
    then(r) {
        r.engine == "MmsmHighs"
        close(r.results.objective, 7, 1e-9)
        JSON.stringify(r.results.x) == JSON.stringify([0, 0, 0, 1])
    }
})

feature("an infeasible model is a status without values on HiGHS", {
    when() {
        login("john.doe")
        requireHighs()
        return call("moqui.math.MathServices.run#MathModel", { text: [
            "definition HighsNever \"never\" : LinearProgram, Optimisation",
            "  max_{x ∈ ℝ}  x",
            "  s.t.",
            "    low:  x ≥ 3",
            "    high: x ≤ 1",
            "model highs_never ≔ HighsNever solved by Simplex",
            ""
        ].join("\n") })
    },
    then(r) {
        r.engine == "MmsmHighs"
        r.status == "Infeasible" || r.status == "InfeasibleOrUnbounded"
        r.results.x === undefined
    }
})

feature("get#ProviderStatus lists the worker's engines with their libraries and operations", {
    when() {
        login("john.doe")
        requireHighs()
        return call("moqui.math.MathServices.get#ProviderStatus", {})
    },
    then(st) {
        const highs = st.engines.find(e => e.engine == "MmsmHighs")
        highs.process == "worker"
        highs.version.startsWith("HiGHS 1.16.0")
        highs.capabilities.includes("TtMaximize")
        st.methods.some(m => m.method == "MmsmSimplex" && m.engine == "MmsmHighs" && m.available == true)
        st.methods.some(m => m.method == "MmsmCuttingPlane" && m.engine == "MmsmScip" && m.available == st.workerStatus.engines.includes("MmsmScip"))
    }
})
