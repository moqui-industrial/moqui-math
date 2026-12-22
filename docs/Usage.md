# Using a `.math` from Moqui

A `.math` file runs through `run#MathModel`, from XML actions and from JavaScript. Every form below gives the same
results and the same errors, and needs the permission `MATH_MODEL_RUN`.

## The file

`location` names the `.math` file:

| Location | File |
| --- | --- |
| `component://my-app/math/plan.math` | A file of a component. Only a `.math` file, inside the component's directory |
| `plans/plan.math` | A file under `moqui-math@data-root` (default `runtime/math/data`) |

A path with `..`, or one that leaves its directory through a link, is refused. In place of `location`, `text` is the
source itself and `mathModelId` a model stored in the database (`docs/Language.md` 11.5).

## XML actions

```xml
<service-call name="moqui.math.MathServices.run#MathModel" out-map="r"
    in-map="[location: 'component://moqui-math/test/math/matrix_product.math', inputs: [A: A], outputs: ['C']]"/>
<set field="product" from="r.results.C"/>
```

An error in the model, such as a wrong line of the `.math` or a missing input, is an error of the service: the actions stop
there, with the message and its `file:line:col`.

The service does not touch the caller's transaction: it neither suspends nor closes it. A run that is recorded
(`persist`, `mathModelId`) writes its records as `docs/Language.md` 11.1 says.

An expression stored in the database runs without a model (`docs/Language.md` 11.6). Here `88700` is a `Transformation`
with the symbol `y`; `persist` writes the value in the `Vector` it names as its result:

```xml
<service-call name="moqui.math.MathServices.run#Transformation" out-map="r"
    in-map="[transformationId: '88700', inputs: [x: [1, 0]], persist: true]"/>
<set field="y" from="r.results.y"/>
```

The samples of an `ApproximatedFunction` are interpolated, derived, integrated and smoothed by their own services
(`docs/SampledFunctions.md`).

## JavaScript

```js
const r = ec.service.sync().name("moqui.math.MathServices.run#MathModel")
    .parameters({ location: "component://my-app/math/plan.math", inputs: { A: [[1, 2, 3], [4, 5, 6]] } }).call()

const s = ec.factory.getTool("Math").run({
    location: "component://my-app/math/plan.math",
    inputs: { A: [[1, 2, 3], [4, 5, 6]] },
    outputs: ["C"]
})
s.results.C
```

The tool's `run` takes the in-parameters of the service, `text`, `location`, `mathModelId`, `modelName`, `inputs`,
`outputs`, `persist` and `replace`; another name is an error. `run(text, inputs)` is the short form for a source in a
string. `check(text)`, `translate(text)` and `status()` are the other methods. `moqui types` writes their types to
`tools.d.ts`, so that an editor or `tsc` reports a method or a parameter that does not exist. The tool throws its errors,
while the service leaves them in `ec.message`.

## `<script location="….math"/>`

```xml
<set field="A" from="[[1, 2, 3], [4, 5, 6]]"/>
<script location="component://moqui-math/test/math/matrix_product.math"/>
<set field="product" from="C"/>
```

The file runs as a script: its symbols are names of the context. It is the same run as `run#MathModel` with that `location`,
with the same results, permission and errors, and nothing is recorded.

- **Read**: a symbol without a value in the file (a scalar, an array, a set, a set of tuples) takes the value of the context
  variable of the same name, in the forms the `inputs` take. A symbol that has a value in the file, in the definition, in
  the `where` or in a data file, keeps it: a variable of the same name in the context does not change the model. A symbol
  with no value in either place is the error of any run, at its line of the `.math`.
- **Written**: the outputs of a run that names none, each under its symbol. When the solver finds no solution they are
  `null`, so that no value of an earlier run is left there.
- An error is thrown: the actions stop there.

`ec.resource.script(location)` is the same from JavaScript, and its value is what `run#MathModel` returns, with the solver's
`status`. A service with `type="script"` can have a `.math` as its `location`: its in-parameters are the context, its
out-parameters the symbols.

Use `run#MathModel` to choose the outputs, to run one model of a text that has several, to replace a value the file has,
for a chart, or to record the run. The `script-runner` of `MoquiConf.xml` is what gives `.math` files to this component; it
needs an MR-Moqui with `NativeRegistry::script_runner`.

## Charts

```js
const r = ec.factory.getTool("Math").run({
    location: "component://moqui-math/test/math/damped_oscillator.math", outputs: ["chart:x"] })
r.results["chart:x"]    // a Vega-Lite v5 specification, with its data
```

`chart:NAME` among the `outputs` gives the chart of a symbol as a [Vega-Lite](https://vega.github.io/vega-lite/) v5
specification: a map to hand to a Vega-Lite viewer, with nothing to fetch. Nothing in the `.math` changes. What is drawn
depends on the symbol:

| Symbol | Chart |
| --- | --- |
| A function with one variable that has no value, `x(t) ≔ …` | A line, over 201 equally spaced points of the variable's interval (`let t ∈ [0, 10]`), its ends included |
| A function whose variable is given as a list in the `inputs` | A line through those points, in their order |
| A state of a system `ẋ = …` | A line over the samples of `t` |
| A vector, given, computed or found by a solver | A point for each element, in order, named by the members of its set, or numbered from 1 |
| A function with two variables that have no value, `f(x, y) ≔ …` | A heat map over 81 × 81 points of their intervals, the first variable across; a list in the `inputs` gives the points of a variable, taken in growing order |
| A matrix, given, computed or found by a solver | A heat map as the matrix is written, the first row at the top, with the members of its sets, or numbers from 1 |
| A field on a mesh of an interval, `u ∈ P₁(𝓣)` | A line through its nodes |
| The same field in time, `∂u/∂t` | A heat map, the time across and the interval up |
| A field on a mesh of a domain of the plane | The triangles of the mesh, each with the colour of the mean of its corners, in the true proportions of the domain; in time, at the last instant, which the subtitle says |

Anything else is an error that says why: a scalar, an array of three axes or more, a function of three variables without a
value, a variable whose interval is not finite (give its points in the `inputs`), a field in a solid, more than 10,000 points or cells.

- **Several symbols on one chart.** `chart:x,v` (names separated by commas, spaces allowed after them) draws each symbol
  as a series of one chart, in the order written, each with its own points: a line for a function, a state or a field over an
  interval, points for a vector. Up to 8 series, with at most 10,000 points in all; their colours are the categorical palette in that order, never repeated
  (`VizPaletteColorScheme`: the colours separated by commas, or the name of a Vega scheme), and a legend names them. The
  series share both axes, so they must agree:
  - all lines or all points: a function over its interval and a vector over the positions of its set have no common
    abscissa;
  - lines over the same variable, by its unit (`t` in s and `x` in m are not one axis);
  - values of one unit, or all without one: a chart has one value axis, never two scales; `x` in m and `v` in m/s are two
    charts, `chart:x` and `chart:v`;
  - points over the same set, or all numbered from 1 when none has one;
  - no heat map: a matrix, a function of two variables, a field of the plane or in time is drawn alone.
  What does not agree is an error that names the two symbols. The value axis is titled with the names, then the unit:
  `x, y (m)`. The title is the definition's name, as for one symbol. A recorded run stores the series as a table of three
  columns: the number of the series in the order written, from 1, the abscissa and the value. The result is named as asked,
  `chart:x,v`.
- The colours of a heat map are one hue from the least value to the largest; where the values have both signs they are two hues with the
  neutral one at 0, equally far from it on both sides. Values that differ by no more than rounding, by at most 10⁻¹² of the
  largest in size, are one value: they are drawn in the middle colour of the hue, from half that value to one and a half
  times it, and not spread over the whole hue as if the field varied. A legend gives the colours of the values, also for the
  triangles of a field of the plane. A heat map has no grid lines: its cells cover the plane.
- The names or numbers of the positions on the horizontal axis are written across when none is longer than 12
  characters, and slanted at 45 degrees when one is.
- A cell of degree 2 is drawn as the smaller ones that its nodes make: two intervals, four triangles. A field of vectors is drawn by its length.
- A field in time over an interval with more than 10,000 values is drawn at fewer instants, at equal steps and with the last one.

- A function is computed point by point by the reference executor, whatever the model's method: it may not read the unknowns
  of a solver. Each chart has its own points. The other outputs of the run are computed as always, and a list given to the
  variable of a chart is of no use to them.
- The title is the definition's name and an axis is titled with its symbol, followed by the unit it is declared with:
  `t (s)`. The symbol of a definition `≔` declares no unit, so its axis has none. The values are in the model's units.
- A value that is not a finite number (`1/x` at 0) is `null`, which leaves a gap.
- Size, background, grid, ticks and marks are the `Viz…` defaults of the seed (`data/MathData.xml`).
- A recorded run stores what was drawn, as the result `chart:NAME`: a table of two columns, abscissa and value, or of three for a
  heat map, the place of each cell across and up (the column and the row of a matrix, the middle of a triangle) and its value,
  without the values that are not finite numbers. The specification is not stored.
