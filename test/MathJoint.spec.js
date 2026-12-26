/*
 * Models composed into one problem before it is solved (NotationPlan N3, Language.md 8.5), as the services give it:
 * the two orders that share one unit of a resource cost 4 solved together, and the same plan comes back when the
 * model is stored and run again from its mathModelId, with the same hash of its records; a problem against its form (a second objective, an unknown
 * nothing reads, bounds that leave no value) is M045 in English and Italian. With a worker offering MmsmHighs, the
 * integer unknown in [0, 1.5] gives 1 where the real one gives 1.5. The same 4 comes when the cost of an order is a
 * component stored on its own and read back from the database (Language.md 11.10, 11.11), as a formula or as two arrows
 * left open (11.13, 11.14): one model, one run, one solve. The engines are checked value by value in
 * crates/math-engines/tests/joint.rs.
 */
const S = 'moqui.math.MathServices.'

spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const JOINT = `definition JointOrders "two orders, one scarce resource" : LinearProgram, Optimisation
  fallback(c, z) ≔ c (1 − z)
  min_{x ∈ [0, 1], y ∈ [0, 1]}  fallback(4, x) + fallback(10, y)
  s.t.
    Shared:  x + y ≤ 1

model joint_orders ≔ JointOrders solved by InteriorPoint
`

const TWO = `definition JointTwo : LinearProgram, Optimisation
  min_{x ∈ [0, 1]}  4 (1 − x)
  min_{y ∈ [0, 1]}  10 (1 − y)
`

const DANGLING = `definition JointDangling : LinearProgram, Optimisation
  min_{x ∈ [0, 1], y ∈ [0, 1]}  4 (1 − x)
`

const NO_ROOM = `definition JointNoRoom : LinearProgram, Optimisation
  min_{x ∈ [0, 1], 2 ≤ x ≤ 3}  4 (1 − x)
`

function integer(kind, method) {
    return `definition Joint${kind} : ${kind == "Int" ? "MixedIntegerLinearProgram" : "LinearProgram"}, Optimisation
  max_{x ∈ ${kind == "Int" ? "ℤ" : "ℝ"}, 0 ≤ x ≤ 1.5}  x

model joint_${kind.toLowerCase()} ≔ Joint${kind} solved by ${method}
`
}

function close(a, b) {
    return Math.abs(a - b) <= 1e-7 * (1 + Math.abs(b))
}

function diagnostics(text) {
    return (call(S + 'check#Math', { text }).diagnostics || [])
}

const FALLBACK = `definition JointFallback "what an order costs without the resource" : LinearProgram
  let c, z ∈ ℝ
  f ≔ c (1 − z)
`

const SHORTFALL = `definition JointShortfall "an order's cost by what it misses" : LinearProgram
  let z ∈ ℝ
  F : ℝ → ℝ
  G : ℝ → ℝ
  R ≔ F ∘ G
  f ≔ R(z)
`

const BY_FALLBACK = `definition JointByFallback "two orders, one scarce resource" : LinearProgram, Optimisation
  uses JointFallback as a, b
  a: c = 4, z = x
  b: c = 10, z = y
  min_{x ∈ [0, 1], y ∈ [0, 1]}  a.f + b.f
  s.t.
    Shared:  x + y ≤ 1

model joint_by_fallback ≔ JointByFallback solved by InteriorPoint
`

const BY_ARROWS = `definition JointByArrows "two orders, one scarce resource" : LinearProgram, Optimisation
  miss(t) ≔ 1 − t
  cost4(q) ≔ 4 q
  cost10(q) ≔ 10 q
  uses JointShortfall as a, b
  a: F = cost4, G = miss, z = x
  b: F = cost10, G = miss, z = y
  min_{x ∈ [0, 1], y ∈ [0, 1]}  a.f + b.f
  s.t.
    Shared:  x + y ≤ 1

model joint_by_arrows ≔ JointByArrows solved by InteriorPoint
`

/** Stores the component alone, then runs the composite whose text does not hold it: the component comes from the database. */
function fromStored(component, composite, def, model) {
    call(S + "load#Math", { text: component, persist: true, replace: true })
    const runs = () => ec.entity.find("moqui.math.MathModelRun").condition("mathModelId", model).useCache(false).count()
    const before = runs()
    const r = call(S + "run#MathModel", { text: composite, persist: true, replace: true })
    const bill = ec.entity.find("moqui.math.MathModelDefComposition").condition("mathModelDefId", def).useCache(false).list()
    const messages = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", r.mathModelRunId).useCache(false).one().messages
    return { r, newRuns: runs() - before, messages,
        bill: bill.map(b => b.compositionTypeEnumId + ":" + b.toMathModelDefId + ":" + b.occurrenceName).sort() }
}

feature("the joint problem from a component stored in the database is one problem, one run, cost 4", {
    when() {
        login("john.doe")
        const byFormula = fromStored(FALLBACK, BY_FALLBACK, "JointByFallback", "joint_by_fallback")
        const byArrows = fromStored(SHORTFALL, BY_ARROWS, "JointByArrows", "joint_by_arrows")
        const componentModels = ec.entity.find("moqui.math.MathModel").condition("mathModelDefId", "in", ["JointFallback", "JointShortfall"])
            .useCache(false).count()
        return { byFormula, byArrows, componentModels }
    },
    then({ byFormula, byArrows, componentModels }) {
        byFormula.r.status == "Solved"
        close(byFormula.r.results.objective, 4)
        close(byFormula.r.results.x, 0) && close(byFormula.r.results.y, 1)
        byFormula.newRuns == 1
        // one call of the solver on one space of two unknowns, not one per component
        (byFormula.messages.match(/Clarabel: 1 solve, 2 unknowns,/g) || []).length == 1
        JSON.stringify(byFormula.bill) == JSON.stringify(["MdctComponent:JointFallback:a", "MdctComponent:JointFallback:b"])
        byArrows.r.status == "Solved"
        close(byArrows.r.results.objective, 4)
        close(byArrows.r.results.x, 0) && close(byArrows.r.results.y, 1)
        byArrows.newRuns == 1
        (byArrows.messages.match(/Clarabel: 1 solve, 2 unknowns,/g) || []).length == 1
        JSON.stringify(byArrows.bill) == JSON.stringify(["MdctComponent:JointShortfall:a", "MdctComponent:JointShortfall:b"])
        // the components are definitions only: nothing of them ran on its own
        componentModels == 0
    }
})

feature("two orders joined in one problem cost 4, also when run again from the stored model", {
    when() {
        login("john.doe")
        const fromText = call(S + "run#MathModel", { text: JOINT, persist: true, replace: true })
        const model = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", fromText.mathModelRunId)
            .useCache(false).one().mathModelId
        const fromDb = call(S + "run#MathModel", { mathModelId: model })
        const hash = id => JSON.parse(ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", id)
            .useCache(false).one().parameters).modelHash
        return { fromText, fromDb, hashes: [hash(fromText.mathModelRunId), hash(fromDb.mathModelRunId)] }
    },
    then({ fromText, fromDb, hashes }) {
        // the same records ran: the hash of the records of the run from the text and of the one from the database
        Boolean(/^sha256:[0-9a-f]{64}$/.test(hashes[0]))
        hashes[0] == hashes[1]
        fromText.status == "Solved"
        close(fromText.results.objective, 4)
        close(fromText.results.x, 0) && close(fromText.results.y, 1)
        fromDb.status == "Solved"
        close(fromDb.results.objective, 4)
        close(fromDb.results.y, 1)
    }
})

feature("a problem against its form is M045, in English and Italian", {
    when() {
        login("john.doe")
        const read = () => ({ two: diagnostics(TWO), dangling: diagnostics(DANGLING), noRoom: diagnostics(NO_ROOM) })
        const en = read()
        ec.user.setLocale("it")
        let it
        try {
            it = read()
        } finally {
            ec.user.setLocale("en")
        }
        return { en, it }
    },
    then({ en, it }) {
        en.two.length == 1 && en.two[0].code == "M045" && en.two[0].line == 3
        en.two[0].message.includes("a second objective") && en.two[0].message.includes("at line 2")
        en.dangling.length == 1 && en.dangling[0].code == "M045"
        en.dangling[0].message.includes("the unknown `y` is read by no objective")
        en.noRoom.length == 1 && en.noRoom[0].code == "M045"
        en.noRoom[0].message.includes("a lower bound 2 above the upper bound 1")
        it.two[0].code == "M045" && it.two[0].message.includes("un secondo obiettivo") && it.two[0].message.includes("riga 2")
        it.dangling[0].message.includes("l'incognita `y` non è letta")
        it.noRoom[0].message.includes("un limite inferiore 2 sopra il limite superiore 1")
    }
})

feature("an integer unknown in [0, 1.5] gives 1 on HiGHS where the real one gives 1.5", {
    when() {
        login("john.doe")
        const st = call(S + "get#ProviderStatus", {})
        if (!st.workerStatus.engines.includes("MmsmHighs")) {
            skip("no worker offering MmsmHighs at moqui-math@worker-path (podman/moqui-math-worker, docs/Worker.md)")
        }
        return {
            int: call(S + "run#MathModel", { text: integer("Int", "BranchAndBound") }),
            real: call(S + "run#MathModel", { text: integer("Real", "Simplex") })
        }
    },
    then({ int, real }) {
        int.engine == "MmsmHighs" && int.status == "Solved"
        close(int.results.objective, 1) && close(int.results.x, 1)
        real.status == "Solved"
        close(real.results.objective, 1.5)
    }
})
