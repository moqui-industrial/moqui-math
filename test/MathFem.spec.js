/*
 * Weak forms on a mesh (Language.md 8.15) through run#MathModel: from the text and from the database, and the field that a
 * run found as a datum of another model. The expected values are by hand; scikit-fem is in crates/math-engines/tests/fem.rs.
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
const failure = (fn) => {
    try {
        fn()
    } catch (e) {
        ec.message.clearErrors()
        return String(e)
    }
    return null
}
const near = (a, b, tolerance) => a.length === b.length && a.every((x, i) => Math.abs(x - b[i]) <= (tolerance || 1e-12))
const load = (text) => call(S + "load#Math", { text, persist: true, replace: true })
const run = (mathModelId, inputs, outputs) => call(S + "run#MathModel", { mathModelId, persist: true, inputs: inputs || {}, outputs })
const file = (path) => ec.resource.getLocationText("component://moqui-math/test/" + path, false)

feature("a rod with a source: the solution is a parabola, exact at the nodes, from the text and from its records", {
    when() {
        login("john.doe")
        const text = file("math/heated_rod.math")
        const direct = call(S + "run#MathModel", { text })
        load(text)
        const stored = run("rod")
        ec.entity.makeDataLoader().xmlText(call(S + "read#MathModel", { mathModelId: "rod" }).xmlText).load()
        const again = run("rod", { r: 2 })
        return { direct: direct.results, stored: stored.results, again: again.results,
            messages: String(ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", stored.mathModelRunId).useCache(false).one().messages) }
    },
    then({ direct, stored, again, messages }) {
        // −2 u″ = 1, u(0) = 0, 2 u′(1) = 1: u = x − x²/4
        near(direct.u, Array.from({ length: 9 }, (_, i) => i / 8 - (i / 8) ** 2 / 4))
        near(stored.u, direct.u, 0)
        Math.abs(stored.c - 0.4375) < 1e-12
        near(again.u, [0, 0.234375, 0.4375, 0.609375, 0.75])
        messages.includes("finite elements: 8 cells, 9 values, 8 of them unknown")
    }
})

feature("the plate of the guide: what enters leaves", {
    when() {
        login("john.doe")
        load(file("fixtures/fem/heated_plate.math"))
        return run("plate", { r: 8 }, ["Φ", "c", "X"]).results
    },
    then(r) {
        // the source gives ∫ f = 40/π and the hot side 2 q = 10
        Math.abs(-r["Φ"] - 40 / Math.PI - 10) < 0.05 * 22.7
        r.X.length == 17 * 33
        near(r.X[17 * 0 + 1], [0.125, 0])
    }
})

feature("a field that a run found is a datum of another model", {
    when() {
        login("john.doe")
        const line = "  let Ω = [0, 1],  x ∈ Ω\n  let 𝓣 = segments(Ω; cells = 4)\n  let V = P₂(𝓣),  "
        load(`definition FemHeat : PDEs, Analysis\n${line}u ∈ V\n  let Γ = {x ∈ ∂Ω : x = 0}\n` +
            "  ∫_Ω ∇u·∇v = 2 ∫_Ω v   ∀ v ∈ V\n  u = 0 on Γ\nmodel fem_heat ≔ FemHeat solved by Fem\n")
        load(`definition FemStrain : PDEs, Analysis\n${line}T, w ∈ V\n  let Γ = {x ∈ ∂Ω : x = 0}\n` +
            "  ∫_Ω (∇w·∇v − T (∂v/∂x)) = 0   ∀ v ∈ V\n  w = 0 on Γ\n  e ≔ w(1)\nmodel fem_strain ≔ FemStrain solved by Fem\n")
        const heat = run("fem_heat")
        const strain = run("fem_strain", { T: { mathModelRunId: heat.mathModelRunId, symbol: "u" } })
        return { heat: heat.results, strain: strain.results }
    },
    then({ heat, strain }) {
        // u = 2 x − x²; w′ = u, whose integral over the rod is 1 − 1/3
        near(heat.u.slice(0, 5), [0, 0.4375, 0.75, 0.9375, 1])
        Math.abs(strain.e - 2 / 3) < 1e-12
        !("T" in strain)
    }
})

feature("a plate with a hole, from the text and from its records, in triangles that are always the same", {
    when() {
        login("john.doe")
        const text = "definition FemHole : PDEs, Analysis\n  let R, h ∈ ℝ\n  let D = disk((1, 0.5), R)\n  let Ω = [0, 4] × [0, 1] ∖ D,  (x, y) ∈ Ω\n" +
            "  let 𝓣 = triangles(Ω; size = h)\n  let V = P₂(𝓣),  u ∈ V\n  g(x, y) ≔ x^2 − y^2\n  ∫_Ω ∇u·∇v = 0   ∀ v ∈ V\n  u = g on ∂Ω\n" +
            "  e ≔ ∫_Ω (u − g)^2\n  A ≔ ∫_Ω 1\n  c ≔ ∫_{∂D} 1\nmodel fem_hole ≔ FemHole solved by Fem\n  where R = 0.25, h = 0.2\n"
        const direct = call(S + "run#MathModel", { text }).results
        load(text)
        return { direct, stored: run("fem_hole").results }
    },
    then({ direct, stored }) {
        // x² − y² is harmonic; the hole is the polygon of 16 sides
        near(stored.u, direct.u, 0)
        Math.abs(direct.e) < 1e-22
        Math.abs(direct.A - (4 - 8 * 0.0625 * Math.sin(Math.PI / 8))) < 1e-12
        Math.abs(direct.c - 32 * 0.25 * Math.sin(Math.PI / 16)) < 1e-12
    }
})

feature("a field that changes with the time: its values at each time, from the text and from its records", {
    when() {
        login("john.doe")
        const text = "definition FemCool : PDEs, Analysis\n  let k ∈ ℝ\n  let t ∈ [0, 1]\n  let Ω = [0, 1],  x ∈ Ω\n  let 𝓣 = segments(Ω; cells = 20)\n" +
            "  let V = P₂(𝓣),  u ∈ V\n  ∫_Ω (∂u/∂t) v + k ∫_Ω ∇u·∇v = 0   ∀ v ∈ V\n  u = 0 on ∂Ω\n  u = sin(π x) at t = 0\n" +
            "  c ≔ u(0.5)\nmodel fem_cool ≔ FemCool solved by Fem\n  where k = 0.1\n"
        const direct = call(S + "run#MathModel", { text }).results
        load(text)
        const stored = run("fem_cool")
        const kept = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", stored.mathModelRunId).useCache(false).one()
        return { direct, stored: stored.results, messages: String(kept.messages) }
    },
    then({ direct, stored, messages }) {
        direct.t.length == 21 && direct.t[20] == 1
        direct.u.length == 21 && direct.u.every(row => row.length == 41)
        // u = sin(π x) e^{−k π² t}
        near(direct.c, direct.t.map(t => Math.exp(-0.1 * Math.PI ** 2 * t)), 2e-5)
        near(stored.u.flat(), direct.u.flat(), 0)
        messages.includes("steps in time")
    }
})

feature("what has no solution or does not fit is said, in the user's language", {
    when() {
        login("john.doe")
        const form = (equation, more) => `definition FemBad : PDEs, Analysis\n  let Ω = [0, 1],  x ∈ Ω\n  let 𝓣 = segments(Ω; cells = 4)\n` +
            `  let V = P₁(𝓣),  u ∈ V\n  ${equation}\n${more || ""}model fem_bad ≔ FemBad solved by Fem\n`
        const said = (text) => failure(() => call(S + "run#MathModel", { text }))
        const free = said(form("∫_Ω ∇u·∇v = ∫_Ω v   ∀ v ∈ V"))
        // since 22 December 2026 a form not linear in u is solved; one not linear in v is not
        const curved = said(form("∫_Ω exp(v) = ∫_Ω u v   ∀ v ∈ V"))
        const untested = said(form("∫_Ω ∇u·∇u = 0"))
        ec.user.setLocale("it")
        const italian = said(form("∫_Ω ∇u·∇v = ∫_Ω v   ∀ v ∈ V"))
        ec.user.setLocale("en")
        return { free, curved, untested, italian }
    },
    then({ free, curved, untested, italian }) {
        free.includes("E023: the system of the weak form is singular")
        curved.includes("E033: the weak form is not linear in its test functions")
        untested.includes("M038: a weak form holds for every test function") || untested.includes("M038")
        italian.includes("il sistema della forma debole è singolare")
    }
})

// −((1 + u²) u′)′ = −2x with u(0) = 0, u(1) = 1 has u = x, by hand: a field of the space, found by Newton's method at every
// node within its tolerance (Language.md 8.15, Equations that are not linear)
const NONLINEAR = `definition Stiffening "A rod whose conductivity grows with its temperature" : PDEs, Analysis
  let Ω = [0, 1],  x ∈ Ω
  let 𝓣 = segments(Ω; cells = 8)
  let V = P₁(𝓣),  u ∈ V
  let Γ₀ = {x ∈ ∂Ω : x = 0},  Γ₁ = {x ∈ ∂Ω : x = 1}
  f(x) ≔ −2 x
  ∫_Ω (1 + u^2) ∇u·∇v = ∫_Ω f v   ∀ v ∈ V
  u = 0 on Γ₀
  u = 1 on Γ₁
  X ≔ nodes(V)

model stiffening ≔ Stiffening solved by Fem
`

feature("a form that is not linear is solved by Newton's method", {
    when() {
        login("john.doe")
        load(NONLINEAR)
        const r = run("stiffening", {}, ["u", "X"])
        return { u: r.results.u, x: r.results.X, messages: String(ec.entity.find("moqui.math.MathModelRun")
            .condition("mathModelRunId", r.mathModelRunId).useCache(false).one().messages) }
    },
    then({ u, x, messages }) {
        near(u, x.map(row => row[0]), 1e-10)
        messages.includes("Newton's method in")
    }
})

const PLATE = `definition HoledBar "A bar of a section with a hole, along a height" : PDEs, Analysis
  let D = disk((1, 0.5), 0.25)
  let P = [0, 2] × [0, 1] ∖ D
  let Ω = P × [0, 1],  (x, y, z) ∈ Ω
  let 𝓣 = tetrahedra(Ω; size = 0.25)
  let V = P₁(𝓣),  u ∈ V
  ∫_Ω ∇u·∇v = 0   ∀ v ∈ V
  u = x + 2 y + 3 z on ∂Ω
  X ≔ nodes(V)

model holed_bar ≔ HoledBar solved by Fem
`

feature("a domain of the plane along a height is a solid of tetrahedra: a linear field is exact at the nodes", {
    when() {
        login("john.doe")
        load(PLATE)
        const mesh = ec.entity.find("moqui.math.Mesh").condition("meshId", "HoledBar_u1d4e3").useCache(false).one()
        const r = run("holed_bar", {}, ["u", "X"])
        return { u: r.results.u, x: r.results.X, mesh }
    },
    then({ u, x, mesh }) {
        x[0].length == 3
        x.some(row => row[2] == 1) && x.some(row => row[2] == 0)
        near(u, x.map(row => row[0] + 2 * row[1] + 3 * row[2]), 1e-10)
        mesh.meshTypeEnumId == "MtTetrahedral"
        JSON.parse(mesh.topology).height.join() == "0,1"
    }
})
