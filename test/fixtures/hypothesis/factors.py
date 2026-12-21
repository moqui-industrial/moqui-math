"""Two factors and the intervals of Tukey, for crates/math-engines/tests/hypothesis.rs (Language.md 8.4).

    podman run --rm --network=none -v "$PWD:/w:ro" localhost/sci-oracle python -I /w/factors.py > factors.json

The intervals are scipy 1.18.1's `tukey_hsd(...).confidence_interval(level)`. The image has no statsmodels, so the analysis of
variance of two factors is written here in numpy, by other roads than a comparison of fitted models: type 1 from the effects
of a QR decomposition (as statsmodels' typ=1), types 2 and 3 as Wald tests of the coefficients of an effect (as its typ=2 and
typ=3), the levels coded to add up to 0; in a design where every pair of levels has as many values, by the sums of squares of
the textbook. Each row is F, p, nu, nu_res, SS; the residual's F, p and nu_res are null.
"""

import json

import numpy as np
from scipy import stats

rng = np.random.default_rng(11)


def coded(levels, count):
    """The columns of a factor whose levels add up to 0: level i < count is the column i, the last is -1 in all."""
    out = np.zeros((len(levels), count - 1))
    for r, v in enumerate(levels):
        if v < count - 1:
            out[r, v] = 1.0
        else:
            out[r, :] = -1.0
    return out


def design(a, b, na, nb, interaction):
    A, B = coded(a, na), coded(b, nb)
    blocks = {"1": np.ones((len(a), 1)), "A": A, "B": B}
    if interaction:
        blocks["AB"] = np.column_stack([A[:, i] * B[:, j] for i in range(na - 1) for j in range(nb - 1)])
    return blocks


def residual(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return beta, float(r @ r)


def wald(blocks, names, effect, y):
    """The SS of `effect` in the model of `names` by the Wald statistic of its coefficients: b' (L (X'X)^-1 L')^-1 b."""
    X = np.column_stack([blocks[n] for n in names])
    beta, _ = residual(X, y)
    start = sum(blocks[n].shape[1] for n in names[: names.index(effect)])
    width = blocks[effect].shape[1]
    L = np.zeros((width, X.shape[1]))
    L[:, start : start + width] = np.eye(width)
    b = L @ beta
    return float(b @ np.linalg.solve(L @ np.linalg.inv(X.T @ X) @ L.T, b))


def table(y, a, b, kind, interaction=True):
    na, nb = a.max() + 1, b.max() + 1
    blocks = design(a, b, na, nb, interaction)
    effects = ["A", "B", "AB"] if interaction else ["A", "B"]
    full = ["1"] + effects
    X = np.column_stack([blocks[n] for n in full])
    _, rss = residual(X, y)
    nu_res = len(y) - X.shape[1]
    if kind == 1:
        q, r = np.linalg.qr(X)
        effect = q.T @ y
        ss, at = {}, 1
        for n in effects:
            w = blocks[n].shape[1]
            ss[n] = float(effect[at : at + w] @ effect[at : at + w])
            at += w
    elif kind == 2:
        ss = {n: wald(blocks, ["1", "A", "B"], n, y) for n in ("A", "B")}
        if interaction:
            ss["AB"] = wald(blocks, full, "AB", y)
    else:
        ss = {n: wald(blocks, full, n, y) for n in effects}
    rows = []
    for n in effects:
        nu = blocks[n].shape[1]
        f = (ss[n] / nu) / (rss / nu_res)
        rows.append([f, float(stats.f.sf(f, nu, nu_res)), nu, nu_res, ss[n]])
    rows.append([None, None, nu_res, None, rss])
    return rows


def textbook(y, a, b):
    """A design with n values in every pair: the sums of squares of the means."""
    na, nb = a.max() + 1, b.max() + 1
    n = len(y) // (na * nb)
    m = y.mean()
    ma = np.array([y[a == i].mean() for i in range(na)])
    mb = np.array([y[b == j].mean() for j in range(nb)])
    mab = np.array([[y[(a == i) & (b == j)].mean() for j in range(nb)] for i in range(na)])
    ss_a = nb * n * ((ma - m) ** 2).sum()
    ss_b = na * n * ((mb - m) ** 2).sum()
    ss_ab = n * ((mab - ma[:, None] - mb[None, :] + m) ** 2).sum()
    ss_res = sum(((y[(a == i) & (b == j)] - mab[i, j]) ** 2).sum() for i in range(na) for j in range(nb))
    return [ss_a, ss_b, ss_ab, ss_res]


# three levels of A, two of B, from 2 to 5 values in a pair
sizes = [[3, 5], [2, 4], [4, 3]]
y, a, b = [], [], []
for i, row in enumerate(sizes):
    for j, count in enumerate(row):
        y.extend(np.round(rng.normal(10 + 1.5 * i - j + 0.8 * i * j, 1.2, count), 3))
        a.extend([i] * count)
        b.extend([j] * count)
y, a, b = np.array(y), np.array(a), np.array(b)
# a design of 3 values in each of 3 x 3 pairs, and one value in each pair, without the interaction
by, ba, bb = np.round(rng.normal(5, 1, 27), 3), np.repeat(np.arange(3), 9), np.tile(np.repeat(np.arange(3), 3), 3)
oy, oa, ob = np.round(rng.normal(5, 1, 12), 3), np.repeat(np.arange(4), 3), np.tile(np.arange(3), 4)

out = dict(
    y=y.tolist(), a=(a + 1).tolist(), b=(b + 1).tolist(),
    anova={str(k): table(y, a, b, k) for k in (1, 2, 3)},
    additive={str(k): table(y, a, b, k, interaction=False) for k in (1, 2, 3)},
    balanced=dict(y=by.tolist(), a=(ba + 1).tolist(), b=(bb + 1).tolist(), table=table(by, ba, bb, 2),
                  textbook=textbook(by, ba, bb)),
    single=dict(y=oy.tolist(), a=(oa + 1).tolist(), b=(ob + 1).tolist(), table=table(oy, oa, ob, 2, interaction=False)),
)
# the three types are one in the balanced design
for k in (1, 3):
    for r1, r2 in zip(table(by, ba, bb, k), out["balanced"]["table"]):
        assert abs(r1[4] - r2[4]) < 1e-9, (k, r1, r2)
for got, want in zip(out["balanced"]["table"], out["balanced"]["textbook"]):
    assert abs(got[4] - want) < 1e-9, (got, want)

x1 = np.round(rng.normal(10, 2, 9), 3)
x2 = np.round(rng.normal(12, 2, 12), 3)
x3 = np.round(rng.normal(9.5, 2, 7), 3)
x4 = np.round(rng.normal(11, 2, 10), 3)
res = stats.tukey_hsd(x1, x2, x3, x4)
out["tukey"] = dict(samples=[x1.tolist(), x2.tolist(), x3.tolist(), x4.tolist()], pvalue=res.pvalue.tolist(), intervals={})
for level in (0.95, 0.9):
    ci = res.confidence_interval(level)
    out["tukey"]["intervals"][str(level)] = [ci.low.tolist(), ci.high.tolist()]
json.dump(out, __import__("sys").stdout)
