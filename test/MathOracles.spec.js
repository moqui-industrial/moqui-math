/*
 * Correzioni E: one spec per oracle, each from .math text through run#MathModel, with the engine of its method in
 * the conf. The values by hand or from their published source are in the comment of each feature. Each oracle's run
 * is made twice (Language.md 11.5): from its text with persist=true, then from its mathModelId, with the same results.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

function counts() {
    const n = e => ec.entity.find(e).useCache(false).count()
    return [n("moqui.math.MathModelDef"), n("moqui.math.MathModel"), n("moqui.math.MathModelRun")].join(",")
}

// a run from text without persist writes nothing (Language.md 11.1): the runs that are not twice() check it
function run(text, extra) {
    login("john.doe")
    const before = counts()
    const r = call("moqui.math.MathServices.run#MathModel", Object.assign({ text: text }, extra || {}))
    if (counts() != before) throw new Error("run#MathModel without persist wrote to the database")
    return r
}

// the numbers of a run's results in order, without the places of large ones (a run's own directory)
function numbers(v, out) {
    if (typeof v === "number") out.push(v)
    else if (Array.isArray(v)) v.forEach(x => numbers(x, out))
    else if (v && typeof v === "object") Object.keys(v).sort().filter(k => k != "location").forEach(k => numbers(v[k], out))
    return out
}

// the same run from its text with persist=true and from its mathModelId (Language.md 11.5): the same results, to
// 1e-9, stricter than every oracle's tolerance; the run from text is the one the feature checks
function twice(text, extra) {
    login("john.doe")
    const fromText = call("moqui.math.MathServices.run#MathModel", Object.assign({ text, persist: true, replace: true }, extra || {}))
    const model = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", fromText.mathModelRunId)
        .useCache(false).one().mathModelId
    const fromDb = call("moqui.math.MathServices.run#MathModel", Object.assign({ mathModelId: model }, extra || {}))
    const a = numbers(fromText.results, []), b = numbers(fromDb.results, [])
    const same = fromText.status == fromDb.status && a.length == b.length &&
        Object.keys(fromText.results).sort().join() == Object.keys(fromDb.results).sort().join() &&
        a.every((x, i) => Math.abs(x - b[i]) <= 1e-9 * (1 + Math.abs(x)))
    if (!same) throw new Error(model + ": from the text " + JSON.stringify(fromText.results) + ", from the database " + JSON.stringify(fromDb.results))
    return fromText
}

function close(a, b, tol) {
    return Math.abs(a - b) <= tol * (1 + Math.abs(b))
}

// test/math/ortools_lp.math with `solved by InteriorPoint`: the corpus says Simplex, which is HiGHS in the worker
const ORTOOLS_LP = [
    "definition LpModel \"OR-Tools Linear Programming Example\" : LinearProgram, Optimisation",
    "",
    "  max_{x, y ∈ ℝ₊}  3x + 4y",
    "  s.t.",
    "    c₀:  x + 2y ≤ 14",
    "    c₁:  3x − y ≥ 0",
    "    c₂:  x − y ≤ 2",
    "",
    "model ortools_lp ≔ LpModel solved by InteriorPoint",
    ""
].join("\n")

feature("ortools-lp: max 3x + 4y is 34 at (6, 4)", {
    when() {
        return twice(ORTOOLS_LP)
    },
    then(r) {
        // vertex of c₀ and c₂: x + 2y = 14, x − y = 2 → y = 4, x = 6; 3·6 + 4·4 = 34
        r.engine == "MmsmClarabel"
        r.status == "Solved"
        close(r.results.x, 6, 1e-7)
        close(r.results.y, 4, 1e-7)
        close(r.results.objective, 34, 1e-7)
    }
})

const PRODUCTION_SCALAR = [
    "definition Production2 \"Two products\" : LinearProgram, Optimisation",
    "",
    "  max_{x₁ ∈ [0, 40], x₂ ∈ [0, 50]}  40 x₁ + 30 x₂",
    "  s.t.",
    "    machineA:  2 x₁ + x₂ ≤ 100",
    "    machineB:  x₁ + 2 x₂ ≤ 80",
    "",
    "model production2 ≔ Production2 solved by InteriorPoint",
    ""
].join("\n")

// test/math/production_plan.math (phase 2, section 3): J and I are sets without members, the where gives them
const PRODUCTION_INDEXED = [
    "definition ProductionPlanning \"Linear production planning\" : LinearProgram, Optimisation",
    "",
    "  let J, I be sets",
    "  let c, u ∈ ℝ^J,  a ∈ ℝ^{I×J},  b ∈ ℝ^I",
    "",
    "  max_{x ∈ ℝ^J, 0 ≤ x ≤ u}  Σ_{j∈J} c_j x_j",
    "  s.t.",
    "    capacity:  Σ_{j∈J} a_{ij} x_j ≤ b_i      ∀ i ∈ I",
    "",
    "model production_plan ≔ ProductionPlanning solved by InteriorPoint",
    "  where J = {standard, premium},  I = {machineA, machineB},",
    "        c = (40, 30),  u = (40, 50),  a = [2 1; 1 2],  b = (100, 80)",
    ""
].join("\n")

feature("production-plan: 2200 at (40, 20), scalar, indexed with the sets of the where, and with I and J from inputs", {
    when() {
        const scalar = twice(PRODUCTION_SCALAR)
        const indexed = run(PRODUCTION_INDEXED)
        // J in the other order, the data with it: the solution must follow the caller's members
        const reordered = run(PRODUCTION_INDEXED, {
            inputs: {
                J: ["premium", "standard"],
                I: ["machineA", "machineB"],
                c: [30, 40],
                u: [50, 40],
                a: [[1, 2], [2, 1]],
                b: [100, 80]
            }
        })
        return { scalar, indexed, reordered }
    },
    then({ scalar, indexed, reordered }) {
        // x₁ = 40 at its bound, machineB: 40 + 2x₂ = 80 → x₂ = 20; 40·40 + 30·20 = 2200 (machineA: 100 ≤ 100)
        close(scalar.results["x₁"], 40, 1e-6)
        close(scalar.results["x₂"], 20, 1e-6)
        close(scalar.results.objective, 2200, 1e-7)
        close(indexed.results.x[0], 40, 1e-6)
        close(indexed.results.x[1], 20, 1e-6)
        close(indexed.results.objective, 2200, 1e-7)
        // the same plan, premium first
        close(reordered.results.x[0], 20, 1e-6)
        close(reordered.results.x[1], 40, 1e-6)
        close(reordered.results.objective, 2200, 1e-7)
    }
})

feature("production-plan: a third product deluxe from inputs is 2650 at (10, 20, 30), as a list and by member name", {
    when() {
        const list = twice(PRODUCTION_INDEXED, {
            inputs: {
                J: ["standard", "premium", "deluxe"],
                c: [40, 30, 55],
                u: [40, 50, 30],
                a: [[2, 1, 2], [1, 2, 1]]
            }
        })
        // by member name, the members in reverse order: the data do not depend on the order of the keys
        const byName = run(PRODUCTION_INDEXED, {
            inputs: {
                J: ["deluxe", "premium", "standard"],
                c: { standard: 40, premium: 30, deluxe: 55 },
                u: { standard: 40, premium: 50, deluxe: 30 },
                a: {
                    machineA: { standard: 2, premium: 1, deluxe: 2 },
                    machineB: { standard: 1, premium: 2, deluxe: 1 }
                }
            }
        })
        return { list, byName }
    },
    then({ list, byName }) {
        // deluxe at its bound 30 leaves machineA 100 − 2·30 = 40 and machineB 80 − 30 = 50: 2s + p = 40,
        // s + 2p = 50 → s = 10, p = 20. Machine duals from 2yA + yB = 40, yA + 2yB = 30: yA = 50/3, yB = 20/3;
        // deluxe gains 55 − (2·50/3 + 20/3) = 15 per unit, so it stays at its bound.
        // 40·10 + 30·20 + 55·30 = 2650 (scipy linprog: 2650 at (10, 20, 30))
        close(list.results.x[0], 10, 1e-6)
        close(list.results.x[1], 20, 1e-6)
        close(list.results.x[2], 30, 1e-6)
        close(list.results.objective, 2650, 1e-7)
        // the members of the run, deluxe first
        close(byName.results.x[0], 30, 1e-6)
        close(byName.results.x[1], 20, 1e-6)
        close(byName.results.x[2], 10, 1e-6)
        close(byName.results.objective, 2650, 1e-7)
    }
})

feature("production-plan with x_{premium} ≥ 30 is 1700 at (20, 30)", {
    when() {
        return twice(PRODUCTION_INDEXED.replace("∀ i ∈ I\n", "∀ i ∈ I\n    premium:   x_{premium} ≥ 30\n"))
    },
    then(r) {
        // p = 30: machineB s + 60 ≤ 80 → s ≤ 20 (machineA s ≤ 35, u 40); along s + 2p = 80 the objective falls by
        // 50 per unit of p, so p stays at 30: 40·20 + 30·30 = 1700 (scipy linprog: 1700 at (20, 30))
        r.status == "Solved"
        close(r.results.x[0], 20, 1e-6)
        close(r.results.x[1], 30, 1e-6)
        close(r.results.objective, 1700, 1e-7)
    }
})

// test/math/energy_dispatch.math
const ENERGY_DISPATCH = [
    "definition QuadraticEnergyDispatch \"Bounded quadratic energy dispatch\" : QuadraticProgram, Optimisation",
    "",
    "  min_{p ∈ [0, 5], e ∈ [0, 3]}  p² + 2e² − 8p − 8e",
    "",
    "model energy_dispatch ≔ QuadraticEnergyDispatch solved by InteriorPoint",
    "  starting from p = 1, e = 1",
    ""
].join("\n")

feature("energy-dispatch: p = 4, e = 2, objective −24", {
    when() {
        return twice(ENERGY_DISPATCH)
    },
    then(r) {
        // ∂/∂p: 2p − 8 = 0, ∂/∂e: 4e − 8 = 0, both inside the bounds; 16 + 8 − 32 − 16 = −24
        r.engine == "MmsmClarabel"
        close(r.results.p, 4, 1e-6)
        close(r.results.e, 2, 1e-6)
        close(r.results.objective, -24, 1e-7)
    }
})

const FROBENIUS = [
    "definition Frobenius \"Frobenius norm\" : LinearAlgebra, Analysis",
    "",
    "  let A = [ 4 1 0 0",
    "            1 4 1 0",
    "            0 1 4 1",
    "            0 0 1 4 ]",
    "  ν ≔ ‖A‖_F",
    "",
    "model frobenius ≔ Frobenius",
    ""
].join("\n")

feature("‖A‖_F of the tridiagonal 4, 1 matrix is √70", {
    when() {
        return twice(FROBENIUS, { outputs: ["ν"] })
    },
    then(r) {
        // four 4² and six 1²: 64 + 6 = 70
        r.engine == "MmsmFaer"
        Math.abs(r.results["ν"] - Math.sqrt(70)) < 1e-12
    }
})

function rosenbrock(method) {
    return [
        "definition Rosenbrock \"Rosenbrock\" : Nlp, Optimisation",
        "",
        "  min_{x, y ∈ ℝ}  (1 − x)² + 100 (y − x²)²",
        "",
        "model rosen ≔ Rosenbrock solved by " + method,
        "  starting from x = −1.2, y = 1",
        ""
    ].join("\n")
}

feature("Rosenbrock: (1, 1) within 1e-6 with L-BFGS and 1e-4 with Nelder-Mead", {
    when() {
        return { lbfgs: twice(rosenbrock("QuasiNewton")), nm: twice(rosenbrock("NelderMead")) }
    },
    then({ lbfgs, nm }) {
        lbfgs.engine == "MmsmArgmin"
        Math.abs(lbfgs.results.x - 1) < 1e-6
        Math.abs(lbfgs.results.y - 1) < 1e-6
        Math.abs(nm.results.x - 1) < 1e-4
        Math.abs(nm.results.y - 1) < 1e-4
    }
})

// n queens, one per column: qᵢ is the row of the queen of column i
function queens(n) {
    const sub = i => String(i).split("").map(d => String.fromCharCode(0x2080 + Number(d))).join("")
    const q = []
    for (let i = 1; i <= n; i++) q.push("q" + sub(i))
    const lines = ["definition Queens" + n + " \"" + n + " queens\" : Cp, Optimisation", "",
        "  min_{" + q.join(", ") + " ∈ ℤ}  0", "  s.t."]
    for (const v of q) lines.push("    1 ≤ " + v + " ≤ " + n)
    for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
            lines.push("    " + q[i] + " ≠ " + q[j])
            lines.push("    " + q[i] + " − " + q[j] + " ≠ " + (j - i))
            lines.push("    " + q[j] + " − " + q[i] + " ≠ " + (j - i))
        }
    }
    lines.push("", "model queens" + n + " ≔ Queens" + n + " solved by ConstraintProgramming", "")
    return { text: lines.join("\n"), names: q }
}

feature("8 queens is satisfiable with a valid placement, 3 queens is unsatisfiable", {
    when() {
        const eight = queens(8)
        const r8 = twice(eight.text)
        const r3 = run(queens(3).text)
        return { r8, rows: eight.names.map(n => r8.results[n]), r3 }
    },
    then({ r8, rows, r3 }) {
        r8.engine == "MmsmPumpkin"
        r8.status == "Satisfiable"
        rows.length == 8
        rows.every(r => r >= 1 && r <= 8)
        rows.every((r, i) => rows.every((s, j) => i == j || (r != s && Math.abs(r - s) != Math.abs(i - j))))
        r3.status == "Unsatisfiable"
        Object.keys(r3.results).length == 0
    }
})

// phase 2, section 2: four tasks on one resource of capacity 2. Area 3·1 + 2·1 + 2·2 + 1·1 = 10, capacity 2, so
// M ≥ 5; C in [0, 2), A in [2, 5), B in [2, 4), D in [4, 5) reaches it: the optimum is M = 5. The horizon
// H = Σ durations = 8 bounds the domains (Pumpkin takes finite domains only).
const SCHEDULE = [
    "definition Scheduling \"Four tasks on one resource of capacity 2\" : Cp, Optimisation",
    "",
    "  let T = {A, B, C, D}",
    "  let dur, dem ∈ ℤ₊^T,  cap ∈ ℤ₊,  H ∈ ℤ₊",
    "",
    "  min_{start ∈ ℤ^T, 0 ≤ start ≤ H, M ∈ ℤ, 0 ≤ M ≤ H}  M",
    "  s.t.",
    "    ends:      start_t + dur_t ≤ M        ∀ t ∈ T",
    "    resource:  cumulative(start; duration = dur, demand = dem, capacity = cap)",
    "",
    "model schedule ≔ Scheduling solved by ConstraintProgramming",
    "  where dur = (3, 2, 2, 1),  dem = (1, 1, 2, 1),  cap = 2,  H = 8",
    ""].join("\n")

feature("cumulative: four tasks on capacity 2 end at 5, and the plan never exceeds the capacity", {
    when() {
        const r = twice(SCHEDULE, { outputs: ["start", "M"] })
        const dur = [3, 2, 2, 1], dem = [1, 1, 2, 1], start = r.results.start
        // checked here, not by the solver: the demand of the running tasks at each unit of time
        const load = [0, 1, 2, 3, 4].map(t => [0, 1, 2, 3]
            .filter(k => start[k] <= t && t < start[k] + dur[k]).reduce((sum, k) => sum + dem[k], 0))
        return { r, start, dur, load }
    },
    then({ r, start, dur, load }) {
        r.engine == "MmsmPumpkin"
        r.status == "Optimal"
        r.results.objective == 5
        r.results.M == 5
        start.every((s, k) => s >= 0 && s + dur[k] <= 5)
        load.every(l => l <= 2)
    }
})

// test/math/damped_oscillator.math as a first-order system for the integrator
const OSCILLATOR = [
    "definition Oscillator \"Damped oscillator\" : ODEs, Analysis",
    "",
    "  let ζ ∈ [0, 1],  ωₙ ∈ ℝ₊",
    "  let t ∈ [0, 10]",
    "  let x, v ∈ ℝ",
    "",
    "  ẋ = v",
    "  v̇ = −2 ζ ωₙ v − ωₙ² x",
    "",
    "model osc ≔ Oscillator solved by OdeRungeKutta",
    "  where ζ = 0.12,  ωₙ = 4",
    "  starting from x = 1, v = 0",
    ""
].join("\n")

feature("damped oscillator: x(t) within 1e-6 of the closed form on [0, 10]", {
    when() {
        return twice(OSCILLATOR)
    },
    then(r) {
        // x(0) = 1, ẋ(0) = 0: x = e^{−ζωt} (cos ω_d t + ζω/ω_d sin ω_d t), ω_d = ω √(1 − ζ²)
        const z = 0.12, w = 4, wd = w * Math.sqrt(1 - z * z)
        const exact = t => Math.exp(-z * w * t) * (Math.cos(wd * t) + z * w / wd * Math.sin(wd * t))
        r.engine == "MmsmDiffsol"
        r.results.t.length == 101
        r.results.t[100] == 10
        r.results.t.every((t, i) => Math.abs(r.results.x[i] - exact(t)) < 1e-6)
    }
})

const ROBERTSON = [
    "definition Robertson \"Robertson chemical kinetics\" : ODEs, Analysis",
    "",
    "  let t ∈ [0, 10¹¹]",
    "  let y₁, y₂, y₃ ∈ ℝ",
    "",
    "  ẏ₁ = −0.04 y₁ + 10⁴ y₂ y₃",
    "  ẏ₂ = 0.04 y₁ − 10⁴ y₂ y₃ − 3·10⁷ y₂²",
    "  ẏ₃ = 3·10⁷ y₂²",
    "",
    "model robertson ≔ Robertson solved by OdeBdf",
    "  starting from y₁ = 1, y₂ = 0, y₃ = 0",
    ""
].join("\n")

feature("Robertson: y(10¹¹) within 1e-4 of the Bari Test Set reference", {
    when() {
        return twice(ROBERTSON, { outputs: ["y₁", "y₂", "y₃"] })
    },
    then(r) {
        // test/fixtures/robertson_reference.json: Test Set for IVP Solvers, ROBER, Table II.10.3
        const ref = [0.2083340149701255e-7, 0.8333360770334713e-13, 0.9999999791665050]
        const last = ["y₁", "y₂", "y₃"].map(n => r.results[n][r.results[n].length - 1])
        r.engine == "MmsmDiffsol"
        last.every((y, i) => Math.abs(y - ref[i]) / ref[i] < 1e-4)
    }
})

// test/math/derivatives.math with the oscillator of damped_oscillator.math: the closed forms of Language.md 8.11
const DERIVATIVES = [
    "definition DerivativeOracles \"Functions and their derivatives\" : ODEs, Analysis",
    "  let x, y, t ∈ ℝ",
    "  let ζ, ωₙ, A ∈ ℝ₊",
    "  f(x) ≔ x² sin(x)",
    "  g(x, y) ≔ x² y + e^{x y}",
    "  ω_d ≔ ωₙ √(1 − ζ²)",
    "  u(t) ≔ A e^{−ζ ωₙ t} cos(ω_d t)",
    "  g₁(x, y) ≔ ∂g/∂x",
    "  g₂(x, y) ≔ ∂²g/∂x∂y",
    "  a ≔ f'(1)",
    "  b ≔ f''(1)",
    "  c ≔ g₁(1, 2)",
    "  h ≔ g₂(1, 2)",
    "  v ≔ u̇(0)",
    "  k ≔ f'''(1)",
    "  g₃(x, y) ≔ ∂³g/∂x²∂y",
    "  m ≔ g₃(1, 2)",
    "model derivative_oracles ≔ DerivativeOracles solved by Direct",
    "  where ζ = 0.12, ωₙ = 4, A = 1",
    ""
].join("\n")

feature("derivatives: f'(1), f''(1), ∂g/∂x, ∂²g/∂x∂y and the speed of an oscillator at 0, and of order 3, exact", {
    when() {
        return twice(DERIVATIVES)
    },
    then(r) {
        // 2 sin 1 + cos 1;  sin 1 + 4 cos 1;  4 + 2 e²;  2 + 3 e²;  −ζ ωₙ A;  5 cos 1 − 6 sin 1;  2 + 8 e²
        Object.keys(r.results).sort().join() == "a,b,c,h,k,m,v,ω_d"
        Math.abs(r.results.a - 2.223244275483933) < 1e-12
        Math.abs(r.results.b - 3.002680208280456) < 1e-12
        Math.abs(r.results.c - 18.778112197861300) < 1e-12
        Math.abs(r.results.h - 24.167168296791950) < 1e-12
        Math.abs(r.results.v + 0.48) < 1e-12
        Math.abs(r.results.k + 2.34731437950668) < 1e-12
        Math.abs(r.results.m - 61.1124487914452) < 1e-11
    }
})

feature("a derivative of what is not a function, and one above order 170, are M033 at their place", {
    when() {
        login("john.doe")
        const errors = text => {
            try {
                call("moqui.math.MathServices.run#MathModel", { text })
                return ""
            } catch (e) {
                ec.message.clearErrors()
                return String(e)
            }
        }
        const head = "definition D \"d\" : LinearAlgebra, Analysis\n  let x, c ∈ ℝ\n  f(x) ≔ x²\n"
        const model = "\nmodel m ≔ D solved by Direct\n"
        return { value: errors(head + "  a ≔ ∂c/∂x" + model), order: errors(head + "  a(x) ≔ ∂¹⁷¹f/∂x¹⁷¹" + model) }
    },
    then(r) {
        r.value.includes("M033 4:7")
        r.order.includes("M033 4:10")
    }
})

// test/math/integrals.math: the closed forms of Language.md 8.12, and the same oscillator integrated by diffsol
const INTEGRALS = [
    "definition IntegralOracles \"Definite integrals\" : ODEs, Analysis",
    "  let x, y, t ∈ ℝ",
    "  let ζ, ωₙ, A ∈ ℝ₊",
    "  ω_d ≔ ωₙ √(1 − ζ²)",
    "  q(t) ≔ A e^{−ζ ωₙ t} cos(ω_d t)",
    "  a ≔ ∫_0^π sin(x) dx",
    "  b ≔ ∫_0^1 x² dx",
    "  c ≔ ∫_0^1 ∫_0^1 x y dx dy",
    "  k ≔ ∫_0^1 ∫_0^y 1 dx dy",
    "  g ≔ ∫_0^∞ e^{−x²} dx",
    "  h ≔ ∫_0^10 q(t) dt",
    "model integral_oracles ≔ IntegralOracles solved by Direct",
    "  where ζ = 0.12, ωₙ = 4, A = 1",
    ""
].join("\n")

// ∫_0^T e^{−a t} cos(b t) dt from its primitive, with a = ζ ωₙ and b = ω_d
function oscillatorArea(T) {
    const a = 0.12 * 4, b = 4 * Math.sqrt(1 - 0.12 * 0.12)
    const primitive = t => Math.exp(-a * t) * (b * Math.sin(b * t) - a * Math.cos(b * t)) / (a * a + b * b)
    return primitive(T) - primitive(0)
}

feature("integrals: an interval, iterated, up to ∞ and of an oscillator, against their closed forms", {
    when() {
        return twice(INTEGRALS)
    },
    then(r) {
        Math.abs(r.results.a - 2) < 1e-12
        Math.abs(r.results.b - 1 / 3) < 1e-14
        Math.abs(r.results.c - 1 / 4) < 1e-12
        Math.abs(r.results.k - 1 / 2) < 1e-12
        Math.abs(r.results.g - Math.sqrt(Math.PI) / 2) < 1e-10
        Math.abs(r.results.h - oscillatorArea(10)) < 1e-8
    }
})

feature("an integral of the solution of an equation, with the states of diffsol", {
    when() {
        // ẍ + 2ζω ẋ + ω² x = 0 from (A, −ζω A): x(t) = A e^{−ζωt} cos(ω_d t), the function q above
        return twice([
            "definition OscillatorArea \"The area under an oscillation\" : ODEs, Analysis",
            "  let t ∈ [0, 10]",
            "  let ζ, ω ∈ ℝ₊",
            "  let x, v ∈ ℝ",
            "  ẋ = v",
            "  v̇ = −2 ζ ω v − ω² x",
            "  J ≔ ∫_0^10 x dt",
            "model oscillator_area ≔ OscillatorArea solved by OdeBdf",
            "  where ζ = 0.12, ω = 4",
            "  starting from x = 1, v = −0.48",
            ""
        ].join("\n"))
    },
    then(r) {
        r.engine == "MmsmDiffsol"
        Math.abs(r.results.J - oscillatorArea(10)) < 1e-6
    }
})

feature("an integral that does not converge is E025 with the error it reached, never a value", {
    when() {
        login("john.doe")
        try {
            const r = call("moqui.math.MathServices.run#MathModel", { text: [
                "definition D \"d\" : LinearAlgebra, Analysis",
                "  let x ∈ ℝ",
                "  a ≔ ∫_0^1 √x dx; tol = 10⁻¹⁵, subdivisions = 1",
                "model m ≔ D solved by Direct",
                ""
            ].join("\n") })
            return { error: "", results: r.results }
        } catch (e) {
            ec.message.clearErrors()
            return { error: String(e), results: null }
        }
    },
    then(r) {
        r.error.includes("3:3: E025")
        r.error.includes("estimated error of")
        r.results == null
    }
})
