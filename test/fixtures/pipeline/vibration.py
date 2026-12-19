"""The oracle of vibration.math: the data of two observations and what each model computes from them, with numpy alone.

    python3 -I vibration.py > vibration.json

The signal of a window is a sum of three sinusoids, one in each band, read at times that are not equally apart. The
windows of the second observation are twice as long. numpy does here what the models do, each step by another road:
the spectrum is the sum of its definition, the components come from the singular values of the centred features, the
severity from least squares.
"""

import json
import sys

import numpy as np

STEP = 0.01
TONES = np.array([3.125, 6.25, 9.375])  # Hz: whole numbers of periods in both windows
LOW, HIGH = np.array([1.0, 5.0, 8.0]), np.array([5.0, 8.0, 15.0])


def observation(rng, windows, points):
    """`windows` windows of `points` equal steps, sampled 1.5 times as densely at unequal times."""
    end = (points - 1) * STEP
    n = points * 3 // 2
    t = np.linspace(0, end, n)
    t[1:-1] += rng.uniform(-0.3, 0.3, n - 2) * (t[1] - t[0])
    wear = np.sort(rng.uniform(0.2, 1.0, windows))
    amplitude = np.outer(wear, [1.0, 0.6, 0.3]) + rng.uniform(0, 0.15, (windows, 3))
    phase = rng.uniform(0, 2 * np.pi, (windows, 3))
    t = np.round(t, 6)
    x = (amplitude * np.sin(2 * np.pi * t[:, None, None] * TONES + phase)).sum(axis=2)
    y = 10 * wear**2 + rng.normal(0, 0.2, windows)
    return t, np.round(x, 6), np.round(np.arange(points) * STEP, 2), np.round(y, 3), amplitude


def oracle(t, x, p, y):
    m = len(p)
    u = np.column_stack([np.interp(p, t, c) for c in x.T])
    k = np.arange(m // 2 + 1)
    f = k / (m * STEP)
    spectrum = np.exp(-2j * np.pi * np.outer(k, np.arange(m)) / m) @ u / m
    power = 2 * np.abs(spectrum.T) ** 2
    features = np.column_stack([power[:, (f >= a) & (f < b)].sum(axis=1) for a, b in zip(LOW, HIGH)])
    centred = features - features.mean(axis=0)
    _, s, axes = np.linalg.svd(centred, full_matrices=False)
    first = axes[0] * np.sign(axes[0].sum())
    q = centred @ first
    (a, c), rest, *_ = np.linalg.lstsq(np.column_stack([q, np.ones_like(q)]), y, rcond=None)
    return {"u": u, "f": f, "P": power, "F": features, "r": s**2 / (len(y) - 1), "q": q, "a": a, "c": c, "objective": rest[0]}


def plain(value):
    return [plain(v) for v in value] if np.ndim(value) else float(f"{value:.13g}")


rng = np.random.default_rng(20261219)
cases = []
for windows, points in [(6, 64), (9, 128)]:
    t, x, p, y, amplitude = observation(rng, windows, points)
    given = {"t": t, "x": x, "p": p, "low": LOW, "high": HIGH, "y": y}
    expected = oracle(t, x, p, y)
    expected["truth"] = amplitude**2 / 2
    cases.append({part: {k: plain(v) for k, v in of.items()} for part, of in (("given", given), ("expected", expected))})
json.dump({"numpy": np.__version__, "cases": cases}, sys.stdout, separators=(",", ":"))
print()
