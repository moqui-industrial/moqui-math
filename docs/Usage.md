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

Not available: MR-Moqui has no way for a component to register a script runner. Until it has one, `run#MathModel` is the
only entry point.
