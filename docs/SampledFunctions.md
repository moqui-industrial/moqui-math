# Calculus on sampled functions

An `ApproximatedFunction` is a function known at points: a recorded trajectory, a measured curve, the values of a
solver. The services here compute on its samples: interpolation, derivation, integration, smoothing and statistics.
A function given by a rule, a `Transformation`, has no need of them: its derivatives are exact, of any order up to 170
(`Language.md` 8.11), and its integrals are computed from the rule.

The services are in `moqui.math.MathServices`, need the permission `MATH_MODEL_RUN`, and write only with
`persist=true`, which needs `MATH_MODEL_EDIT`.

| Service | Gives |
| --- | --- |
| `evaluate#ApproximatedFunction` | The value, or a derivative of the interpolating curve, at `points` |
| `integrate#ApproximatedFunction` | The integral from `from` to `to` |
| `get#ApproximatedFunctionStatistics` | Count, extremes, means, median, variance, root mean square |
| `smooth#ApproximatedFunction` | The samples with their noise reduced |
| `derive#ApproximatedFunction` | The derivative at each sample |

```js
const speed = ec.service.sync().name("moqui.math.MathServices.derive#ApproximatedFunction")
    .parameters({ approximatedFunctionId: "AXIS_1", persist: true }).call()
speed.samples            // [{at: 0, value: 0.2}, …]
speed.derivedFunctionId  // the function written, linked to AXIS_1
```

## Abscissa and value of a sample

The function must be of one variable (`parametrizationDegree` 1 or empty). Its samples are read in the order of
`sequenceNum`, and their abscissas must increase. They need not be equidistant. `sequenceNum` is only an order and is
never used as an abscissa.

| The samples | Abscissa | Value |
| --- | --- | --- |
| Points of a trajectory, with `TrajectoryPoint.pointTimeOffsetMillis` | That time, **in seconds** | The whole sample: its `Vector`, `Matrix` or `Parameter` |
| A `Vector` of two components or more | Its first component | The other components |
| A `Vector` of one component, with a `Matrix` or a `Parameter` | That component | The `Matrix` or the `Parameter` |
| No sample rows, and a `sampleTensorId` of shape `[N, 1 + D]` | The first column | The other columns |

A function has its samples in one form: rows and a `sampleTensorId` together are refused. Components are indexed from 0
without gaps, and the matrices of a function are all between the same spaces.

If one point of a trajectory has its time, all must have it. A `Vector` is a list and a `Matrix` is the list of its rows.

One value beside the abscissa, in a `Vector` of two components or in a table `[N, 2]`, is a number, or a list of one if the
function declares that its values are vectors (`codomainTypeEnumId` `AfctVector`). The `Vector` of one component of a
trajectory's point is a list in any case, and a `Parameter` is a number in any case. A function written here declares
what its values are, so that they are read back in the same shape.

Anything else is refused, with the number of the sample.

## In a model

The same calculus is in the language and in a `Transformation` (`Language.md` 8.4): `interp`, `integrate`,
`differentiate` and `smooth`. It runs the code of the services on arrays, so it composes with the rest of a model:

```text
definition Axis : LinearAlgebra, Analysis
  let x, y ∈ ℝ^5
  speed ≔ differentiate(x, y)
  length ≔ integrate(x, y; mode = "cubic_spline")
model axis ≔ Axis
```

The arrays are data of the model, or the samples of a stored function:

```js
const samples = part => ({ approximatedFunctionId: "AXIS_1", part })
ec.service.sync().name("moqui.math.MathServices.run#MathModel")
    .parameters({ mathModelId: "axis", inputs: { x: samples("abscissas"), y: samples("values") } }).call()
```

For a stored model the link is a record, and the seed of the model (`read#MathModel`) holds the samples too:

```xml
<moqui.math.MathModelData mathModelDataId="axis_x" mathModelId="axis" vectorId="Axis_x"
    approximatedFunctionId="AXIS_1" purposeEnumId="MmdpSampleAbscissas"/>
```

The defaults of the language are fixed, and the settings below are for the services only: a model gives the same numbers
on every server. The unit of an array is the one its symbol declares; times are in seconds.

## Between the samples

`interpolationEnumId` of the call, else of the function, else the setting `default-interpolation`, which is straight lines:

| Interpolation | Curve |
| --- | --- |
| `AfiPiecewise`, `AfiLinearPath` | Straight from a sample to the next |
| `AfiInterpCubicSplinesPath` | Cubic spline, continuous up to the second derivative, not-a-knot at the ends |
| `AfiCatmullRomSpline` | Cubics with the slope of the neighbours at each sample, continuous first derivative |

Another interpolation is refused, and never replaced by one of these. The integral is the exact one of the curve: with
straight lines it is the trapezoidal rule. Nothing is extrapolated: a point outside the samples is an error.

`derivativeOrder` of `evaluate` derives the interpolating curve. From order 4, and from order 2 with straight lines, it
is 0 everywhere. At a sample where the curve has a corner the derivative is the one on the right, and at the last sample
the one on the left. This is a property of the curve, not of the function that was sampled. For the derivative of the
function use `derive`.

## Derivation and smoothing

Both fit a polynomial by least squares on a window of samples around each sample, and take its value (`smooth`) or its
derivative (`derive`) there. At the ends the first and the last whole window are used.

| | `window` | `degree` |
| --- | --- | --- |
| `smooth` | 5 | 2 |
| `derive` of order n | The smallest odd number from n + 2 on, or all the samples if fewer | `window` − 1 |
| `derive` with another `window` | As given | n + 1 |

These are the settings of `MoquiConf.xml`, for a call that does not say otherwise: `smoothing-window` 5,
`smoothing-degree` 2, `derivation-order` 1, and `derivation-extra-samples` 2, the samples beyond n of the window of
`derive`. With 1 the window is the least that has the derivative, n + 1, made odd.

With `degree` = `window` − 1 the polynomial goes through the samples: these are the finite differences, exact for
polynomials of that degree. A derivative amplifies noise, the more the higher its order. For measured data give a wider
`window`: on equidistant samples it is the Savitzky–Golay filter, and it holds for any spacing.

A `Matrix` is derived element by element. For a pose this gives the derivative of the matrix, not the angular velocity.

## What is written

`persist=true` writes another `ApproximatedFunction` and leaves the samples of the first untouched:

| Field | Value |
| --- | --- |
| `approximatedFunctionTypeEnumId` | `AftNumericalDerivative`, or `AftSmoothed` |
| `parentFunctionId` | The original function, also when a derived one is derived again |
| `modeledTransformationId` | The `Transformation` that made it, with its order, window and degree |
| `derivativeOrder` | The order with respect to the original: speed 1, acceleration 2, jerk 3 |
| `codomainTypeEnumId` | That of the original, or `AfctVector` and `AfctScalar` where the values are lists of one and numbers |
| `description` | The function it was computed from, with window and degree |
| Samples | `AfstCalculatedPoint`, a `Vector` of the abscissa and the value, or of the abscissa alone with a `Matrix` |

The values of that `Transformation` are the one that made the function before it, so a derivative smoothed afterwards
is `smooth(x, differentiate(x, y))`, step by step in the records. `run#Transformation` computes it again from the
samples of the original as `x` and `y`. A function that was not made here has no such record: what is made from a measured
derivative names it in the `description` only, and the original in `parentFunctionId`.

Each call writes a new function. A derivative that was measured, not computed, is recorded in the same way with the type
`AftMeasuredDerivative`.

## Statistics

`mean`, `median`, `variance` (with n − 1) and `rootMeanSquare` count each sample once. `weightedMean` is the mean over
the abscissa, ∫ y dx / (b − a), which is the one to use when the samples are not equidistant. One sample has no variance:
the value is not a number. Quantiles, weights, covariances and histograms are in the language (`Language.md` 8.4).
