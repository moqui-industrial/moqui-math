/*
 * The meaning of a symbol before a shorter notation (NotationPlan N1, Language.md 5 and 6.2), as the services give it:
 * an error in a formula copied from a component is at the component's line and says which occurrence led there, in
 * English and in Italian; a name defined twice and an equation without its let say the same in both languages.
 * The forms themselves are checked record by record in crates/math-lang/tests/notation.rs.
 */
const S = 'moqui.math.MathServices.'

const NESTED = `definition NotDense : DeepLearningModel
  let I, O be sets
  let x ∈ ℝ^I, W ∈ ℝ^{O×I}, c ∈ ℝ^O
  y ≔ tanh(W x + c)

definition NotBlock : DeepLearningModel
  let I be sets
  let x ∈ ℝ^I
  uses NotDense as inner
  inner: x = x, O = I
  y ≔ x + inner.y

definition NotNet : DeepLearningModel, Inference
  let I, J be sets
  let a ∈ ℝ^J
  uses NotBlock as b1
  b1: x = a, I = I
  out ≔ b1.y
model not_net ≔ NotNet solved by Direct
`

const TWICE = `definition NotTwice : LinearAlgebra
  let x ∈ ℝ
  y ≔ x + 1
  y ≔ x + 2
`

const EQUATION = `definition NotEquation : LinearAlgebra
  let x ∈ ℝ
  y = x + 1
`

function diagnostics(text) {
    return (call(S + 'check#Math', {text}).diagnostics || [])
}

feature("an error in a copied formula is at the component's line with its occurrence, in English and Italian", {
    when() {
        login("john.doe")
        const en = { nested: diagnostics(NESTED), twice: diagnostics(TWICE), equation: diagnostics(EQUATION) }
        ec.user.setLocale("it")
        let it
        try {
            it = { nested: diagnostics(NESTED), twice: diagnostics(TWICE), equation: diagnostics(EQUATION) }
        } finally {
            ec.user.setLocale("en")
        }
        return { en, it }
    },
    then({ en, it }) {
        en.nested.length == 1
        en.nested[0].code == "M004"
        en.nested[0].line == 11 && en.nested[0].col == 3
        en.nested[0].message.includes("a member of `J` is not a member of `I`")
        JSON.stringify(en.nested[0].notes) == JSON.stringify(["in the occurrence b1 of NotNet"])
        it.nested[0].code == "M004"
        it.nested[0].message.includes("un membro di `J` non è un membro di `I`")
        JSON.stringify(it.nested[0].notes) == JSON.stringify(["nell'occorrenza b1 di NotNet"])
        en.twice.map(d => d.code + " " + d.line).join() == "M044 4"
        en.twice[0].message.includes("already has its value from line 3")
        it.twice[0].message.includes("ha già il suo valore dalla riga 3")
        en.equation.map(d => d.code).join() == "M003"
        en.equation[0].message.includes("write `y ≔ …` to define it")
        it.equation[0].message.includes("scrivere `y ≔ …` per definirlo")
    }
})
