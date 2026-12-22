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

feature("heat-map: a recorded run draws a matrix and a field on a mesh, and stores three columns for each", {
    when() {
        login("john.doe")
        const chart = (text, output, inputs) => {
            const r = run({ text, persist: true, replace: true, outputs: [output], inputs })
            const data = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", r.mathModelRunId).list()
            const tensors = data.filter(d => d.tensorId != null)
                .map(d => ec.entity.find("moqui.math.Tensor").condition("tensorId", d.tensorId).one())
            return { names: Object.keys(r.results).join(), spec: JSON.parse(JSON.stringify(r.results[output])),
                stored: tensors.map(t => t.symbol + t.shape).join() }
        }
        return {
            matrix: chart("definition DrawnTable : LinearAlgebra, Analysis\n  let A ∈ ℝ^{2×3}\n  B ≔ 2 · A\n" +
                "model drawn_table ≔ DrawnTable solved by Direct\n", "chart:B", { A: [[1, 2, 3], [4, 5, 6]] }),
            field: chart("definition DrawnField : PDEs, Analysis\n  let Ω = [0, 2] × [0, 1],  (x, y) ∈ Ω\n" +
                "  let 𝓣 = triangles(Ω; cells = (2, 2))\n  let V = P₁(𝓣),  u ∈ V\n  ∫_Ω ∇u·∇v = 0   ∀ v ∈ V\n  u = x on ∂Ω\n" +
                "model drawn_field ≔ DrawnField solved by Fem\n", "chart:u")
        }
    },
    then({ matrix, field }) {
        matrix.names == "chart:B"
        matrix.stored == "chart:B[6,3]"
        matrix.spec.mark.type == "rect"
        matrix.spec.data.values[2].x == 3
        matrix.spec.data.values[2].y == 1
        matrix.spec.data.values[2].value == 6
        matrix.spec.encoding.color.scale.scheme == "blues"
        field.names == "chart:u"
        field.stored == "chart:u[8,3]"
        field.spec.data.values.length == 24
        field.spec.height == 300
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

feature("layers: several symbols on one chart, one colour each in the order written, stored as three columns", {
    when() {
        login("john.doe")
        const text = "definition Layered : LinearAlgebra, Analysis\n  let I = {a, b, c},  J = {c, d}\n  let u, v ∈ ℝ^I,  s ∈ ℝ^J\n" +
            "  w ≔ u + v\nmodel layered ≔ Layered solved by Direct\n"
        const inputs = { u: [1, 2, 3], v: [10, 20, 30], s: [1, 2] }
        const r = run({ text, persist: true, replace: true, outputs: ["chart:u, w"], inputs })
        const data = ec.entity.find("moqui.math.MathModelData").condition("generatedByRunId", r.mathModelRunId).list()
        const tensors = data.filter(d => d.tensorId != null)
            .map(d => ec.entity.find("moqui.math.Tensor").condition("tensorId", d.tensorId).one())
        const curves = run({ text: "definition Curves : LinearAlgebra, Analysis\n  let x ∈ [0, 2]\n  f(x) ≔ x²\n  g(x) ≔ 2 x\n" +
            "model curves ≔ Curves solved by Direct\n", outputs: ["chart:f,g"] })
        let sets = ""
        try {
            run({ text, outputs: ["chart:u,s"], inputs })
        } catch (e) {
            ec.message.clearErrors()
            sets = String(e)
        }
        return { names: Object.keys(r.results).join(),
            stored: tensors.map(t => t.symbol + t.shape).join(), curves: JSON.parse(JSON.stringify(curves.results["chart:f,g"])), sets }
    },
    then({ names, stored, curves, sets }) {
        names == "chart:u, w"
        stored == "chart:u, w[6,3]"
        curves.mark.type == "line"
        curves.data.values.length == 402
        curves.encoding.y.title == "f, g"
        curves.encoding.color.scale.domain.join() == "f,g"
        curves.encoding.color.scale.range[0] == "#257de0"
        // x = 1, the middle point of each curve
        curves.data.values[100].series == "f" && curves.data.values[100].y == 1
        curves.data.values[301].series == "g" && curves.data.values[301].y == 2
        sets.includes("`u` and `s` are over different sets")
    }
})
