/*
 * The settings a run used (Language.md 8.0): the digest of the defaults tells that two runs had other ones, the
 * effectiveSettings say which, and the derivedSettings what came of them. A rod of finite elements whose coefficient is
 * not a polynomial, so that the degree of the integrals changes the numbers: run, change the default FemExtraDegree,
 * run again, read the first run back, and replay it by writing the old value with `with`.
 */
const S = "moqui.math.MathServices."

spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const ROD = `definition RsRod "a rod whose conductivity is not a polynomial" : PDEs, Analysis
  let Ω = [0, 1],  x ∈ Ω
  let 𝓣 = segments(Ω; cells = 3)
  let V = P_1(𝓣),  u ∈ V
  ∫_Ω exp(3 x) (∂u/∂x) (∂v/∂x) = ∫_Ω v   ∀ v ∈ V
  u = 0 on ∂Ω
  c ≔ u(0.5)

model rs_rod ≔ RsRod solved by Fem
`

const settingsOf = id => {
    const p = JSON.parse(ec.entity.find("moqui.math.MathModelRun").condition("mathModelRunId", id).useCache(false).one().parameters)
    return { effective: p.effectiveSettings, derived: p.derivedSettings, hash: p.defaultsHash }
}

feature("a run keeps the settings it used, also after the default changed, and is replayed with them", {
    when() {
        login("john.doe")
        const def = () => ec.entity.find("moqui.math.ParameterDef").condition("parameterDefId", "FemExtraDegree").one()
        const was = def().defaultTextValue
        const first = call(S + "run#MathModel", { text: ROD, outputs: ["c"], persist: true, replace: true })
        let changed, replay, firstAfter
        try {
            def().set("defaultTextValue", "6").update()
            changed = call(S + "run#MathModel", { text: ROD, outputs: ["c"], persist: true, replace: true })
            firstAfter = settingsOf(first.mathModelRunId)
            replay = call(S + "run#MathModel", { text: ROD.replace("solved by Fem", "solved by Fem with FemExtraDegree = " +
                firstAfter.effective.FemExtraDegree), outputs: ["c"], persist: true, replace: true })
        } finally {
            def().set("defaultTextValue", was).update()
        }
        return { was, first, changed, replay, firstAfter, settings: [first, changed, replay].map(r => settingsOf(r.mathModelRunId)) }
    },
    then({ was, first, changed, replay, firstAfter, settings }) {
        was == "2"
        // the first run: the default 2, and P1 integrals exact to degree 2·1 + 2
        settings[0].effective.FemExtraDegree == 2
        settings[0].effective.FemBoundaryTolerance > 0
        settings[0].derived.quadratureDegree == 4
        // after the default changed: the other run says 6 and 8, the first still says 2 and 4
        settings[1].effective.FemExtraDegree == 6
        settings[1].derived.quadratureDegree == 8
        settings[1].hash != settings[0].hash
        firstAfter.effective.FemExtraDegree == 2 && firstAfter.derived.quadratureDegree == 4
        // the degree of the integrals changes the numbers of this rod
        first.results.c != changed.results.c
        // the replay with the recorded value, written with `with`, gives the first run's number exactly
        settings[2].effective.FemExtraDegree == 2
        replay.results.c == first.results.c
    }
})
