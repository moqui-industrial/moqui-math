/*
 * `chart:NAME` among the outputs of run#MathModel (docs/Usage.md, Charts): the specification returned, what a recorded
 * run stores, and the errors. What each kind of symbol is drawn as, and the Vega-Lite schema, are in
 * crates/math-engines/tests/charts.rs.
 */
spec({
    setup() {
        ec.artifactExecution.disableAuthz()
    },
    cleanup() {
        ec.artifactExecution.enableAuthz()
    }
})

const run = parameters => call("moqui.math.MathServices.run#MathModel", parameters)

feature("chart-visualization: the damped oscillator is the chart of the independent script", {
    when() {
        login("john.doe")
        const r = run({ location: "component://moqui-math/test/math/damped_oscillator.math", outputs: ["chart:x"] })
        const want = JSON.parse(ec.resource.getLocationText(
            "component://moqui-math/test/fixtures/vega-lite/damped_oscillator.chart.json", false))
        return { r, got: JSON.parse(JSON.stringify(r.results["chart:x"])), want }
    },
    then({ r, got, want }) {
        Object.keys(r.results).join() == "chart:x"
        r.mathModelRunId == null
        got.data.values.length == 201
        got.data.values.every((v, i) => Math.abs(v.x - want.data.values[i].x) < 1e-12 &&
            Math.abs(v.y - want.data.values[i].y) < 1e-12)
        got.encoding.x.title == "t (s)"
        got.title == want.title
        got.width == 600
        got.mark.type == "line"
    }
})

feature("a recorded run stores the points of its charts, beside the other outputs", {
    when() {
        login("john.doe")
        const text = ec.resource.getLocationText("component://moqui-math/test/math/ampl_diet.math", false)
            .replace("solved by Simplex", "solved by InteriorPoint").replaceAll("AmplDiet", "ChartDiet")
            .replace("model ampl_diet", "model chart_diet")
        const r = run({ text, persist: true, replace: true,
            outputs: ["Buy", "chart:Buy"] })
        const data = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", r.mathModelRunId).list()
        const tensors = data.filter(d => d.tensorId != null)
            .map(d => ec.entity.find("moqui.math.Tensor").condition("tensorId", d.tensorId).one())
        const objective = data.filter(d => d.parameterId != null)
            .map(d => ec.entity.find("moqui.math.Parameter").condition("parameterId", d.parameterId).one())
        const drawn = tensors.find(t => t.symbol == "chart:Buy")
        const table = ec.entity.find("moqui.math.TensorElement").condition("tensorId", drawn.tensorId)
            .orderBy("linearIndex").list().map(e => Number(e.realValue))
        return { buy: r.results.Buy, spec: JSON.parse(JSON.stringify(r.results["chart:Buy"])),
            symbols: tensors.map(t => t.symbol).concat(objective.map(p => p.parameterAlias)).sort().join(), shape: drawn.shape, table }
    },
    then({ buy, spec, symbols, shape, table }) {
        symbols == "Buy,chart:Buy,objective"
        spec.mark.type == "point"
        spec.encoding.x.title == "FOOD"
        spec.encoding.x.type == "nominal"
        spec.data.values.length == buy.length
        spec.data.values.every((v, i) => v.y == buy[i] && typeof v.x == "string")
        shape == "[" + buy.length + ",2]"
        buy.every((b, i) => table[2 * i] == i + 1 && Math.abs(table[2 * i + 1] - b) < 1e-9)
    }
})

feature("a symbol that has no chart is an error at its line, and an undeclared one too", {
    when() {
        login("john.doe")
        const text = "definition D \"d\" : LinearAlgebra, Analysis\n  let x ∈ ℝ\n  let k ∈ ℝ\n  f(x) ≔ k x²\n" +
            "model m ≔ D solved by Direct\n  where k = 2\n"
        const failure = (output, inputs) => {
            try {
                run({ text, outputs: [output], inputs })
                return ""
            } catch (e) {
                ec.message.clearErrors()
                return String(e)
            }
        }
        return { open: failure("chart:f"), scalar: failure("chart:k"), none: failure("chart:g"),
            ok: failure("chart:f", { x: [0, 1, 2] }) }
    },
    then({ open, scalar, none, ok }) {
        open.includes("<inline>.math:4:3")
        open.includes("the interval of `x` is not finite")
        scalar.includes("<inline>.math:3:7")
        scalar.includes("no chart of `k`")
        none.includes("output `g` not declared in D")
        ok == ""
    }
})
