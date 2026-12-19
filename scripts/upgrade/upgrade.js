/* Stage 2 of rehearse_upgrade.py: this version on the tables of the old one. */
const EXCHANGE = "@EXCHANGE@/"
const S = "moqui.math.MathServices."
const text = name => ec.resource.getLocationText(EXCHANGE + name, false)
const load = xml => ec.entity.makeDataLoader().xmlText(xml).load()
const sql = statement => ec.entity.runSqlStatement("transactional", statement, 5)
const near = (a, b) => Array.isArray(b) ? a.length == b.length && b.every((x, i) => near(a[i], x)) : Math.abs(Number(a) - b) < 1e-9
const count = (table, column, prefix) => sql(`SELECT COUNT(*) FROM ${table} WHERE ${column} LIKE '${prefix}%'`).records[0][0]
const rows = () => [["approximated_function", "approximated_function_id", "AFD"], ["approximated_function_sample", "approximated_function_id", "AFD"],
    ["vector_component", "vector_component_id", "AFV"], ["matrix_component", "matrix_component_id", "AFE"]].map(x => count(...x)).join()
// the original functions and the table nothing reads any more: never touched
const originals = () => [count("approximated_function", "approximated_function_id", "LEG"),
    count("approximated_function_sample", "approximated_function_id", "LEG"), count("approximated_function_derivative", "approximated_function_id", "LEG")].join()

// docs/DefinitionOwnership.md, with the source only here: the third process has no text to read
const DEFINITION = "definition UpgradePca : LinearAlgebra, Analysis\n  let X ∈ ℝ^{5×2}\n  μ ≔ mean(X; dim = 1, keepdim = 1)\n" +
    "  Z ≔ X − μ\n  C ≔ (Zᵀ Z) / 4\n  Λ V ≔ eigh(C)\n  R ≔ V Λ Vᵀ\n"
const INSTANCE = "model upgrade_pca ≔ UpgradePca solved by Faer\n  where X = [1 2; 2 4; 3 6; 4 8; 5 10]\n"
const FILES = [["f16", "ℝ"], ["f32", "ℝ"], ["f64", "ℝ"], ["i64", "ℤ"]].map(([name, kind]) =>
    `definition Upgrade_${name} : LinearAlgebra, Inference\n  let A ∈ ${kind}^{2×2}\n  B ≔ A + A\n` +
    `model upgrade_${name} ≔ Upgrade_${name}\n  where in "upgrade/" verified by "manifest.json":\n    A ← "${name}.npy"\n`)

spec({
    setup() {
        ec.artifactExecution.disableAuthz()
        login("john.doe")
    }
})

let had, first
// a feature per step: the rows a load holds in its transaction are not those that SQL deletes
feature("the conversion loads on the upgraded tables", {
    when() {
        had = originals()
        load(text("converted.xml"))
        first = rows()
    },
    then() {
        first == "3,8,16,6"
    }
})

feature("undo.sql takes away what the conversion wrote, and only that", {
    when() {
        text("undo.sql").split("\n").filter(x => x.startsWith("DELETE ")).forEach(x => sql(x))
        return { undone: rows(), kept: originals() }
    },
    then({ undone, kept }) {
        undone == "0,0,0,0"
        kept == had
    }
})

feature("the conversion is loaded again, twice, with the same rows", {
    when() {
        load(text("converted.xml"))
        load(text("converted.xml"))
        return { again: rows(), kept: originals() }
    },
    then({ again, kept }) {
        again == first
        kept == had
    }
})

feature("this version stores a definition without a model, its instance in another text, and models with files", {
    when() {
        const persist = source => call(S + "load#Math", { text: source, persist: true })
        persist(DEFINITION)
        persist(INSTANCE)
        FILES.forEach(persist)
        // three models and the connections between them (Language.md 11.7), run by the third process only
        call(S + "load#Math", { location: "component://moqui-math/test/fixtures/pipeline/minimum_variance.math", persist: true })
        const connection = (mathModelId, inputSymbol, sourceModelId, sourceSymbol) =>
            ec.entity.makeValue("moqui.math.MathModelConnection").setAll({ mathModelId, inputSymbol, sourceModelId, sourceSymbol }).create()
        connection("return_covariance", "Z", "centered_returns", "Z")
        connection("minimum_variance", "C", "return_covariance", "P")
        const run = call(S + "run#MathModel", { mathModelId: "upgrade_pca", outputs: ["μ", "Λ"] })
        ec.resource.getLocationReference(EXCHANGE + "canonical.json").putText(
            call(S + "read#MathModel", { mathModelId: "upgrade_pca" }).canonical)
        return { run }
    },
    then({ run }) {
        near(run.results["μ"], [[3, 6]])
        near(run.results["Λ"], [[0, 0], [0, 12.5]])
    }
})

feature("a training is recorded for the third process, which predicts with what it learned", {
    when() {
        const home = "component://moqui-math/test/fixtures/learning/learning"
        const { given, columns: B, lambda } = JSON.parse(ec.resource.getLocationText(home + ".json", false))
        call(S + "load#Math", { location: home + ".math", persist: true })
        const N = given.y.map((_, i) => "n" + (i + 1)), g = given.g
        const run = (mathModelId, inputs, outputs) => call(S + "run#MathModel", { mathModelId, inputs, outputs }).mathModelRunId
        const scale = run("learn_scale", { N, B, X: given.X, g }, ["μ", "σ", "Z"]), Z = { mathModelRunId: scale }
        const value = run("learn_value", { N, B, Z, y: given.y, g }, ["b", "w"])
        const chance = run("learn_class", { N, B, Z, c: given.c, g, "λ": lambda }, ["w", "b"])
        ec.resource.getLocationReference(EXCHANGE + "trained.json").putText(JSON.stringify({ scale, value, chance }))
        return { scale, value, chance }
    },
    then({ scale, value, chance }) {
        scale && value && chance
    }
})
