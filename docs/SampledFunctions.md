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

If one point of a trajectory has its time, all must have it. A value of one component is given as a number, unless it is
the `Vector` of a trajectory point, which stays a list. A `Vector` is a list and a `Matrix` is the list of its rows.
Anything else is refused, with the number of the sample.

## Between the samples

`interpolationEnumId` of the call, else of the function, else straight lines:

| Interpolation | Curve |
| --- | --- |
| `AfiPiecewise`, `AfiLinearPath` | Straight from a sample to the next |
| `AfiInterpCubicSplinesPath` | Cubic spline, continuous up to the second derivative, not-a-knot at the ends |
| `AfiCatmullRomSpline` | Cubics with the slope of the neighbours at each sample, continuous first derivative |

Another interpolation is refused, and never replaced by one of these. The integral is the exact one of the curve: with
straight lines it is the trapezoidal rule. Nothing is extrapolated: a point outside the samples is an error.

`derivativeOrder` of `evaluate` derives the interpolating curve. From order 4, and from order 2 with straight lines, it
is 0 everywhere. This is a property of the curve, not of the function that was sampled. For the derivative of the
function use `derive`.

## Derivation and smoothing

Both fit a polynomial by least squares on a window of samples around each sample, and take its value (`smooth`) or its
derivative (`derive`) there. At the ends the first and the last whole window are used.

| | `window` | `degree` |
| --- | --- | --- |
| `smooth` | 5 | 2 |
| `derive` of order n | n + 2 if n is odd, n + 3 if it is even, or all the samples if fewer | `window` − 1 |
| `derive` with another `window` | As given | n + 1 |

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
| `derivativeOrder` | The order with respect to the original: speed 1, acceleration 2, jerk 3 |
| `description` | The function it was computed from, with window and degree |
| Samples | `AfstCalculatedPoint`, a `Vector` of the abscissa and the value, or of the abscissa alone with a `Matrix` |

Each call writes a new function. A derivative that was measured, not computed, is recorded in the same way with the type
`AftMeasuredDerivative`.

## Statistics

`mean`, `median`, `variance` (with n − 1) and `rootMeanSquare` count each sample once. `weightedMean` is the mean over
the abscissa, ∫ y dx / (b − a), which is the one to use when the samples are not equidistant.
