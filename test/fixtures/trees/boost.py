"""Gradient boosting and the importance of the columns in scikit-learn 1.10.0 (numpy 2.5.5), the oracle of
crates/math-engines/tests/trees.rs.

    podman run --rm --network=none -v "$PWD/test/fixtures/trees:/w:ro" localhost/sci-oracle python -I /w/boost.py > boost.json

As in trees.py, the data are of a seed where every node of every tree has one best division, here the trees of every
stage, which learn what the stages before left: `unique` finds the gains by itself on those values.
"""

import json
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

LIMITS = dict(max_depth=3, min_samples_leaf=5, min_samples_split=12)
STAGES = dict(regression=30, binary=20, classes=10)


def data(n, r):
    x = np.round(r.normal(size=(n, 4)) * 65536) / 65536
    s = x[:, 0] * x[:, 1] + np.sin(2 * x[:, 2])
    return x, np.where(s > 0.5, 3, np.where(s > -0.4, 2, 1)), np.round((s + 0.1 * r.normal(size=n)) * 65536) / 65536


def impurity(y, kind):
    if kind == "squared_error":
        return ((y - y.mean()) ** 2).sum()
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return len(y) * (1 - (p**2).sum() if kind == "gini" else -(p * np.log(p)).sum())


def unique(x, y, kind, depth):
    """Whether every node down to `depth` has one best division, by a margin that rounding cannot fill."""
    if depth == 0 or len(y) < LIMITS["min_samples_split"] or impurity(y, kind) < 1e-9:
        return True
    left = []
    for j in range(x.shape[1]):
        v = np.unique(x[:, j])
        for t in (v[1:] + v[:-1]) / 2:
            a = x[:, j] <= t
            if min(a.sum(), (~a).sum()) >= LIMITS["min_samples_leaf"]:
                left.append((impurity(y[a], kind) + impurity(y[~a], kind), j, t))
    if not left:
        return True
    left.sort()
    if len(left) > 1 and left[1][0] - left[0][0] < 1e-6:
        return False
    a = x[:, left[0][1]] <= left[0][2]
    return unique(x[a], y[a], kind, depth - 1) and unique(x[~a], y[~a], kind, depth - 1)


def softmax(raw):
    e = np.exp(raw - raw.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def stages_unique(model, x, target):
    """Whether the tree of every stage, and of every class in it, had one best division at each node."""
    raw = model._raw_predict_init(x)
    for stage, after in zip(model.estimators_, model._staged_raw_predict(x)):
        if isinstance(model, GradientBoostingRegressor):
            left = [target - raw[:, 0]]
        elif raw.shape[1] == 1:
            left = [(target == 2) - 1 / (1 + np.exp(-raw[:, 0]))]
        else:
            p = softmax(raw)
            left = [(target == k + 1) - p[:, k] for k in range(raw.shape[1])]
        if not all(unique(x, r, "squared_error", LIMITS["max_depth"]) for r in left):
            return False
        raw = after.reshape(len(x), -1)
    return True


def fit(seed):
    r = np.random.default_rng(seed)
    x, c, y = data(150, r)
    b = np.where(c == 3, 2, 1)
    models = dict(
        regression=GradientBoostingRegressor(n_estimators=STAGES["regression"], random_state=0, **LIMITS).fit(x, y),
        binary=GradientBoostingClassifier(n_estimators=STAGES["binary"], random_state=0, **LIMITS).fit(x, b),
        classes=GradientBoostingClassifier(n_estimators=STAGES["classes"], random_state=0, **LIMITS).fit(x, c),
    )
    targets = dict(regression=y, binary=b, classes=c)
    if not all(stages_unique(m, x, targets[k]) for k, m in models.items()):
        return None
    if not all(unique(x, t, k, 3) for t, k in ((c, "gini"), (c, "entropy"), (y, "squared_error"))):
        return None
    return r, x, c, b, y, models


for seed in range(400):
    found = fit(seed)
    if found:
        break
else:
    sys.exit("no seed with one best division everywhere")
print("seed", seed, file=sys.stderr)
r, x, c, b, y, models = found
z, cz, yz = data(400, r)
out = dict(x=x.tolist(), classes=c.tolist(), binary=b.tolist(), y=y.tolist(), z=z.tolist(), stages=STAGES,
           learning_rate=0.1, boost={}, importance={})
for name, m in models.items():
    one = dict(predict=m.predict(z).tolist(), importance=m.feature_importances_.tolist(),
               start=m._raw_predict_init(x[:1]).ravel().tolist())
    if name != "regression":
        one["proba"] = m.predict_proba(z).tolist()
    out["boost"][name] = one
for kind in ("gini", "entropy"):
    m = DecisionTreeClassifier(criterion=kind, random_state=0, **LIMITS).fit(x, c)
    out["importance"][kind] = m.feature_importances_.tolist()
m = DecisionTreeRegressor(random_state=0, **LIMITS).fit(x, y)
out["importance"]["squared_error"] = m.feature_importances_.tolist()
json.dump(out, sys.stdout)
