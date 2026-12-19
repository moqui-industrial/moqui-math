/*
 * Derivatives with respect to an array (Language.md 8.11, M8) in a stored model. By hand, with f(x) = x₁² x₂; the other
 * checks are in crates/math-engines/tests/array_derivatives.rs.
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
const near = (a, b) => a.length === b.length && a.every((x, i) => Math.abs(x - b[i]) <= 1e-12)

const MODEL = `definition DvArray : LinearAlgebra, Analysis
  let x, v ∈ ℝ^2
  let w ∈ ℝ
  f(x) ≔ x[1]² x[2]
  g ≔ ∇f
  p ≔ ∇f(v)
  J ≔ jacobian(f, x)
  H ≔ hessian(f, x)
  a ≔ jvp(f, x, v)
  b ≔ vjp(f, x, w)

model dv_array ≔ DvArray
`

feature("gradient, Jacobian, Hessian and their products of a stored function, again from its seed", {
    when() {
        login("john.doe")
        call(S + "load#Math", { text: MODEL, persist: true, replace: true })
        const run = () => call(S + "run#MathModel", { mathModelId: "dv_array", persist: true,
            inputs: { x: [3, 2], v: [1, -1], w: 2 } }).results
        const first = run()
        ec.entity.makeDataLoader().xmlText(call(S + "read#MathModel", { mathModelId: "dv_array" }).xmlText).load()
        return { first, again: run(), types: ["g", "J", "H", "a", "b"].map((s) => ec.entity.find("moqui.math.Transformation")
            .condition("transformationId", "DvArray_" + s).useCache(false).one().transformationTypeEnumId) }
    },
    then({ first, again, types }) {
        near(first.g, [12, 9])
        near(first.p, [-2, 1])
        near(first.J, [12, 9])
        near(first.H.flat(), [4, 6, 6, 0])
        Math.abs(first.a - 3) < 1e-12
        near(first.b, [24, 18])
        // the two ways through: ⟨J v, w⟩ = ⟨v, Jᵀ w⟩
        Math.abs(first.a * 2 - (first.b[0] - first.b[1])) < 1e-12
        JSON.stringify(again) == JSON.stringify(first)
        types.join(",") == "TtGradient,TtJacobian,TtHessian,TtJvp,TtVjp"
    }
})
