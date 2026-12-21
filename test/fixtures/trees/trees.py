"""Trees, forests and k-means of scikit-learn 1.10.0 (numpy 2.5.5), the oracle of crates/math-engines/tests/trees.rs.

    podman run --rm --network=none -v "$PWD/test/fixtures/trees:/w:ro" localhost/sci-oracle python -I /w/trees.py > trees.json

scikit-learn draws among divisions with the same gain, so the data are of a seed where every node has one best division:
`unique` finds the gains by itself. The elements are multiples of 2^-16, exact in the 32 bits that scikit-learn reads.
"""

import json
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

LIMITS = dict(max_depth=3, min_samples_leaf=5, min_samples_split=12)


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
    left.sort()
    if len(left) > 1 and left[1][0] - left[0][0] < 1e-6:
        return False
    a = x[:, left[0][1]] <= left[0][2]
    return unique(x[a], y[a], kind, depth - 1) and unique(x[~a], y[~a], kind, depth - 1)


def table(model):
    """The nodes as a list of [column, threshold, left, right, value or parts], from 0 and -1 as scikit-learn."""
    t = model.tree_
    return [
        [int(t.feature[i]), float(t.threshold[i]), int(t.children_left[i]), int(t.children_right[i]), t.value[i].ravel().tolist()]
        for i in range(t.node_count)
    ]


for seed in range(1000):
    r = np.random.default_rng(seed)
    x, c, y = data(150, r)
    if all(unique(x, t, k, 3) for t, k in ((c, "gini"), (c, "entropy"), (y, "squared_error"))):
        break
print("seed", seed, file=sys.stderr)
z, cz, yz = data(400, r)
out = dict(x=x.tolist(), classes=c.tolist(), y=y.tolist(), z=z.tolist(), z_classes=cz.tolist(), z_y=yz.tolist(), trees={})
for kind in ("gini", "entropy"):
    m = DecisionTreeClassifier(criterion=kind, random_state=0, **LIMITS).fit(x, c)
    out["trees"][kind] = dict(nodes=table(m), predict=m.predict(z).tolist(), proba=m.predict_proba(z).tolist())
m = DecisionTreeRegressor(random_state=0, **LIMITS).fit(x, y)
out["trees"]["squared_error"] = dict(nodes=table(m), predict=m.predict(z).tolist())
# a forest draws: the score of 30 seeds, whose spread a forest of another program is held to
score = [RandomForestClassifier(100, random_state=i).fit(x, c).score(z, cz) for i in range(30)]
fit = [RandomForestRegressor(100, random_state=i).fit(x, y).score(z, yz) for i in range(30)]
out["forest"] = dict(accuracy=[np.mean(score), np.std(score)], r2=[np.mean(fit), np.std(fit)])
print("forest", out["forest"], file=sys.stderr)
points = np.vstack([r.normal(m, 1.0, size=(60, 2)) for m in ((0, 0), (4, 1), (1, 5))])
start = points[:3]
given = KMeans(3, init=start, n_init=1, tol=0, max_iter=1000, algorithm="lloyd").fit(points)
best = KMeans(3, n_init=50, tol=0, max_iter=1000, random_state=0).fit(points)
out["kmeans"] = dict(x=points.tolist(), start=start.tolist(), centres=given.cluster_centers_.tolist(),
                     inertia=given.inertia_, labels=(given.labels_ + 1).tolist(), best=best.inertia_)
print("kmeans", given.inertia_, best.inertia_, given.n_iter_, file=sys.stderr)
json.dump(out, sys.stdout)
