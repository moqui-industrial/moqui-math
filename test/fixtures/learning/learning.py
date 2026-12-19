"""The oracle of learning.math: records, the rows that train, and what each model is to learn and to say, with numpy alone.

    python3 -I learning.py > learning.json

Each step takes another road than the models: the rows kept out are left out of the arrays and not given the weight 0,
the regression is the normal equations, the classifier is Newton's method to the last digit, the plane comes from the
singular values of the columns.
"""

import json
import sys

import numpy as np

COLUMNS = ["load", "speed", "temperature", "wear"]
LAMBDA = 0.5


def records(rng, n):
    hidden = rng.normal(size=(n, 2))
    x = hidden @ np.array([[2.0, 1.0, 0.5, 0.1], [0.3, -1.0, 2.0, 0.4]]) + rng.normal(0, 0.3, (n, 4))
    x = np.round(x * [10, 100, 5, 0.01] + [50, 1500, 60, 0.2], 4)
    z = (x - [50, 1500, 60, 0.2]) / [20, 140, 10, 0.005]
    y = np.round(3 + z @ [1.5, -2.0, 0.5, 1.0] + rng.normal(0, 0.3, n), 4)
    c = (z @ [2.0, 1.0, -1.5, 0.5] + rng.normal(0, 0.8, n) > 0).astype(float)
    return x, y, c


def logistic(z, c):
    a = np.column_stack([z, np.ones(len(z))])
    cost = np.diag([LAMBDA] * z.shape[1] + [0.0])
    w = np.zeros(a.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-a @ w))
        step = np.linalg.solve(a.T @ (a * (p * (1 - p))[:, None]) + cost, a.T @ (p - c) + cost @ w)
        w -= step
    assert np.abs(step).max() < 1e-13
    s = a @ w
    return w[:-1], w[-1], (np.log1p(np.exp(s)) - c * s).sum() + LAMBDA / 2 * (w[:-1] ** 2).sum()


rng = np.random.default_rng(20261219)
X, y, c = records(rng, 60)
g = np.ones(60)
g[rng.permutation(60)[:18]] = 0
new = records(rng, 5)[0]
train, out = g == 1, g == 0

mu, sigma = X[train].mean(axis=0), X[train].std(axis=0, ddof=1)
Z = (X - mu) / sigma
b = y[train].mean()
w = np.linalg.solve(Z[train].T @ Z[train], Z[train].T @ (y[train] - b))
v, a, objective = logistic(Z[train], c[train])
axes = np.linalg.svd(Z[train], full_matrices=False)[2][:2]
P = axes.T @ axes


def says(x):
    z = (x - mu) / sigma
    return z @ w + b, 1 / (1 + np.exp(-(z @ v + a)))


def metrics(rows):
    value, chance = says(X[rows])
    rest = Z[rows] - Z[rows] @ P
    return {
        "count": rows.sum(),
        "rmse": np.sqrt(((y[rows] - value) ** 2).mean()),
        "r2": 1 - ((y[rows] - value) ** 2).sum() / ((y[rows] - y[rows].mean()) ** 2).sum(),
        "accuracy": ((chance > 0.5) == (c[rows] == 1)).mean(),
        "lost": (rest**2).sum() / (Z[rows] ** 2).sum(),
    }


def plain(value):
    return [plain(u) for u in value] if np.ndim(value) else float(f"{value:.13g}")


value, chance = says(new)
given = {"X": X, "y": y, "c": c, "g": g, "new": new}
expected = {"mu": mu, "sigma": sigma, "b": b, "w": w, "v": v, "a": a, "objective": objective, "P": P}
expected |= {"value": value, "chance": chance}
result = {"numpy": np.__version__, "columns": COLUMNS, "lambda": LAMBDA}
result |= {"given": {k: plain(u) for k, u in given.items()}, "expected": {k: plain(u) for k, u in expected.items()}}
result["expected"]["heldOut"] = {k: plain(u) for k, u in metrics(out).items()}
result["expected"]["trained"] = {k: plain(u) for k, u in metrics(train).items()}
json.dump(result, sys.stdout, separators=(",", ":"))
print()
