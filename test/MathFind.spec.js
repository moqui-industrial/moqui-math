/*
 * `find … such that` (Language.md 8.5, NotationPlan N5.1) through the services: the junction of two conductors at 100
 * and 40 degrees, 2 and 1 W/K, is at 80 with flows +40 and −40 (by hand). The stored objective is a TtFind with no
 * operand, and the model run again from its mathModelId, without the text, gives the same point and the same hash of
 * its records, with no objective in its results. The engines are checked value by value in
 * crates/math-engines/tests/find.rs and physical.rs.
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

const close = (a, b) => Math.abs(Number(a) - b) < 1e-6

const JUNCTION = `definition FindJunction "two bodies and a junction" : LinearProgram, Optimisation
  let T₁, T₂, G₁, G₂ ∈ ℝ
  find T, Q₁, Q₂ ∈ ℝ such that
    Q₁ = G₁ (T₁ − T)
    Q₂ = G₂ (T₂ − T)
    Q₁ + Q₂ = 0

model find_junction ≔ FindJunction solved by InteriorPoint
  where T₁ = 100, T₂ = 40, G₁ = 2, G₂ = 1
`

feature("find keeps its meaning in the database and gives the junction again without the text", {
    when() {
        login("john.doe")
        const fromText = call(S + "run#MathModel", { text: JUNCTION, persist: true, replace: true })
        const model = ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", fromText.mathModelRunId)
            .useCache(false).one().mathModelId
        const objective = ec.entity.find("moqui.math.Transformation").condition("transformationId", "FindJunction_objective")
            .useCache(false).one()
        const operands = ec.entity.find("moqui.math.TransformationOperand").condition("transformationId", "FindJunction_objective")
            .useCache(false).count()
        const fromDb = call(S + "run#MathModel", { mathModelId: model })
        const hash = id => JSON.parse(ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", id)
            .useCache(false).one().parameters).modelHash
        return { fromText, fromDb, type: objective.transformationTypeEnumId, operands,
            hashes: [hash(fromText.mathModelRunId), hash(fromDb.mathModelRunId)] }
    },
    then({ fromText, fromDb, type, operands, hashes }) {
        type == "TtFind"
        operands == 0
        fromText.status == "Solved"
        close(fromText.results["T"], 80) && close(fromText.results["Q₁"], 40) && close(fromText.results["Q₂"], -40)
        fromText.results.objective === undefined
        fromDb.status == "Solved"
        close(fromDb.results["T"], 80) && close(fromDb.results["Q₂"], -40)
        fromDb.results.objective === undefined
        hashes[0] == hashes[1]
    }
})
