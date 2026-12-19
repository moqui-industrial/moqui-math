/*
 * The cases of docs/Architecture.md from the database: one definition with two reactors, what differs between them by SQL
 * and what follows from it by the model, the curve and where it came from. The numbers are those of problem M8.3 and of
 * test/fixtures/cstr/oracle.py; every case with its oracle is in crates/math-engines/tests/cases.rs.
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
const FIXTURES = "component://moqui-math/test/fixtures/"
const load = location => call(S + "load#Math", { location, persist: true, replace: true }).mathModelIds
const near = (a, b, tolerance) => Math.abs(Number(a) - b) <= tolerance

feature("two reactors on one definition: SQL says what differs, the model what follows", {
    when() {
        login("john.doe")
        const models = load("component://moqui-math/test/math/cstr_m83.math")
        const compared = ec.entity.runSqlStatement("transactional", ec.resource.getLocationText(FIXTURES + "cstr/compare.sql", false), 10)
        const run = mathModelId => call(S + "run#MathModel", { mathModelId, outputs: ["P", "Z"] })
        const small = run("cstr100"), large = run("cstr5000")
        // the run wrote its poles and its zero, and what it read is untouched
        const written = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", large.mathModelRunId).count()
        const seed = call(S + "read#MathModel", { mathModelId: "cstr5000" }).canonical
        return { models, rows: compared.records.map(r => r.map(Number)), small: small.results, large: large.results, written,
            sibling: seed.includes("cstr100_H") }
    },
    then({ models, rows, small, large, written, sibling }) {
        models.join() == "cstr100,cstr5000"
        JSON.stringify(rows) == "[[2,2,4.5564,5.1432],[2,3,1.4582,0.87136]]"
        small.P.real.every(x => near(x, -1.71725, 1e-9))
        small.P.imaginary.every(x => near(Math.abs(x), 0.7804167332265491, 1e-9))
        near(large.P.real[0], -3.2010419149320937, 1e-9)
        near(large.P.real[1], 0.35334191493209377, 1e-9)
        near(small.Z, -7.9909, 1e-12)
        near(large.Z, -7.9909, 1e-12)
        written == 2
        sibling == false
    }
})

feature("the curve of a reactor is computed from its equations, and the samples made apart are read as a function", {
    when() {
        login("john.doe")
        load(FIXTURES + "cstr/step.math")
        const run = call(S + "run#MathModel", { mathModelId: "step5000", outputs: ["t", "θ"] }).results
        ec.entity.makeDataLoader().xmlText(ec.resource.getLocationText(FIXTURES + "cstr/samples.xml", false)).load()
        const at = [0.25, 0.5, 1, 1.5, 2]
        const samples = call(S + "evaluate#ApproximatedFunction", { approximatedFunctionId: "cstr5000_step", points: at }).values
        return { far: at.map((x, i) => Math.abs(run["θ"][run.t.findIndex(t => Math.abs(t - x) < 1e-9)] - Number(samples[i]))), samples }
    },
    then({ far, samples }) {
        far.length == 5
        far.every(d => d < 1e-7)
        near(samples[2], 2.10171049428, 1e-11)
    }
})

feature("the large reactor has three steady states, and the one it was designed for is not stable", {
    when() {
        login("john.doe")
        load(FIXTURES + "cstr/equilibria.math")
        return { states: [-15, 1, 10].map(start => {
            const p = call(S + "run#MathModel", { mathModelId: "equilibrium5000", inputs: { start }, outputs: ["p"] }).results.p
            const local = call(S + "run#MathModel", { mathModelId: "local5000", inputs: { "θ": start + Number(p) }, outputs: ["stable"] })
            return [start + Number(p), Number(local.results.stable)]
        }) }
    },
    then({ states }) {
        near(states[0][0], -15.7598, 1e-3)
        near(states[1][0], 0, 1e-6)
        near(states[2][0], 8.1753, 1e-3)
        states.map(s => s[1]).join() == "1,0,1"
    }
})

feature("the other cases run from their records alone", {
    when() {
        login("john.doe")
        for (const name of ["cstr/transfer", "cstr/identification", "structures/group", "structures/frame", "structures/square",
            "structures/machine_states"]) load(FIXTURES + name + ".math")
        const run = (mathModelId, outputs) => {
            const results = call(S + "run#MathModel", { mathModelId, outputs }).results
            return outputs.map(o => results[o])
        }
        const laws = ["outside", "not_associative", "not_commutative", "identities"]
        return { transfer: run("transfer100", ["gain", "moved_zero"]), poles: run("identified100", ["poles"])[0],
            group: run("addition_modulo_3", laws).map(Number).join(), other: run("subtraction_modulo_3", laws).map(Number).join(),
            covector: run("frame_change", ["covector"])[0].map(Number).join(), plate: Number(run("plate", ["holes"])[0]),
            hole: Number(run("hole", ["holes"])[0]), next: run("idle_running", ["next"])[0] }
    },
    then({ transfer, poles, group, other, covector, plate, hole, next }) {
        near(transfer[0], 3.2749683681651707, 1e-10)
        near(transfer[1], -7.9909, 1e-10)
        poles.real.every(x => near(x, -1.71996372, 1e-7))
        group == "0,0,0,1"
        other == "0,18,6,0"
        covector == "6,4"
        plate == 0
        hole == 1
        near(next[0], 0.275, 1e-12)
        near(next[1], 0.725, 1e-12)
    }
})
