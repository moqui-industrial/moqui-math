"""Hypothesis tests by scipy 1.18.1, for crates/math-engines/tests/hypothesis.rs. Written as [statistic, p, ...] in the order of
Language.md 8.4. Run: podman run --rm --network=none -v "$PWD:/w:ro" localhost/sci-oracle python -I /w/hypothesis.py > hypothesis.json"""
import json
import numpy as np
from scipy import stats

rng = np.random.default_rng(7)
x = np.round(rng.normal(10, 2, 18), 4)
y = np.round(rng.normal(11.5, 3, 23), 4)
z = np.round(rng.normal(9, 2, 15), 4)
pair = np.round(x + rng.normal(0.8, 1, 18), 4)
# many equal values
tx = np.array([1, 2, 2, 3, 3, 3, 4, 5, 5, 6, 0.0, 7])
ty = np.array([2, 3, 4, 4, 5, 5, 6, 7, 7, 8, 9, 3.0, 5])
tp = np.array([2, 2, 1, 5, 3, 4, 4, 7, 5, 9, 2, 8.0])
# far tail
far = np.round(rng.normal(30, 2, 60), 4)
big = np.round(rng.normal(10, 2, 150), 4)
big2 = np.round(rng.normal(10.6, 2, 130), 4)
O = np.array([[12, 5, 9], [7, 14, 3]])
O2 = np.array([[8, 2], [1, 7]])
even = np.array([[10, 11], [11, 11]])
o = np.array([18, 22, 29, 31])
e = np.array([20, 25, 25, 30])
ps = np.array([0.01, 0.04, 0.03, 0.005, 0.2, 0.011, 0.9])

ALT = ["two-sided", "less", "greater"]
out = {k: np.asarray(v).tolist() for k, v in dict(x=x, y=y, z=z, pair=pair, tx=tx, ty=ty, tp=tp, far=far, big=big, big2=big2,
                                                  O=O, O2=O2, even=even, o=o, e=e, ps=ps).items()}


def num(v):
    v = float(v)
    return v if np.isfinite(v) else ("inf" if v > 0 else "-inf")


def t(r, level=0.95):
    c = r.confidence_interval(level)
    return [num(v) for v in (r.statistic, r.pvalue, r.df, c.low, c.high)]


R = {}
for a in ALT:
    R["t_one_" + a] = t(stats.ttest_1samp(x, 9.5, alternative=a))
    R["t_equal_" + a] = t(stats.ttest_ind(x, y, alternative=a))
    R["t_welch_" + a] = t(stats.ttest_ind(x, y, equal_var=False, alternative=a), 0.9)
    R["t_pair_" + a] = t(stats.ttest_rel(x, pair, alternative=a))
    R["mw_" + a] = list(map(num, stats.mannwhitneyu(x, y, alternative=a, method="exact")))
    R["mw_ties_" + a] = list(map(num, stats.mannwhitneyu(tx, ty, alternative=a, method="asymptotic")))
    R["mw_big_" + a] = list(map(num, stats.mannwhitneyu(big, big2, alternative=a, method="asymptotic")))
    d = x - pair
    w = stats.wilcoxon(d, alternative=a, method="exact")
    plus = float(stats.rankdata(np.abs(d))[d > 0].sum())
    R["wx_" + a] = [plus, num(w.pvalue)]
    d = tx - tp
    d = d[d != 0]
    w = stats.wilcoxon(d, alternative=a, method="asymptotic", correction=True)
    R["wx_ties_" + a] = [float(stats.rankdata(np.abs(d))[d > 0].sum()), num(w.pvalue)]
    k = stats.ks_2samp(x, y, alternative=a, method="exact")
    R["ks_" + a] = [num(k.statistic), num(k.pvalue)]
    k = stats.ks_2samp(big, big2, alternative=a, method="exact")
    R["ks_big_" + a] = [num(k.statistic), num(k.pvalue)]
    R["fisher_" + a] = list(map(num, stats.fisher_exact(O2, alternative=a)))
R["t_far"] = t(stats.ttest_ind(x, far))
R["mw_far"] = list(map(num, stats.mannwhitneyu(x, far, method="exact")))
f = stats.f_oneway(x, y, z)
R["anova"] = [num(f.statistic), num(f.pvalue), 2.0, float(len(x) + len(y) + len(z) - 3)]
f = stats.f_oneway(x, far, z)
R["anova_far"] = [num(f.statistic), num(f.pvalue), 2.0, float(len(x) + len(far) + len(z) - 3)]
f = stats.f_oneway(x, y, z, equal_var=False)
g = [x, y, z]
w = np.array([len(v) / v.var(ddof=1) for v in g])
lam = sum((1 - w / w.sum()) ** 2 / (np.array([len(v) for v in g]) - 1))
R["anova_welch"] = [num(f.statistic), num(f.pvalue), 2.0, float((3 ** 2 - 1) / (3 * lam))]
f = stats.levene(x, y, z)
R["levene"] = [num(f.statistic), num(f.pvalue), 2.0, float(len(x) + len(y) + len(z) - 3)]
f = stats.kruskal(x, y, z)
R["kruskal"] = [num(f.statistic), num(f.pvalue), 2.0]
f = stats.kruskal(tx, ty, tp)
R["kruskal_ties"] = [num(f.statistic), num(f.pvalue), 2.0]
for name, table, c in [("chi2", O, True), ("chi2_yates", O2, True), ("chi2_plain", O2, False), ("chi2_even", even, True)]:
    f = stats.chi2_contingency(table, correction=c)
    R[name] = [num(f.statistic), num(f.pvalue), num(f.dof)]
f = stats.chisquare(o, e)
R["fit"] = [num(f.statistic), num(f.pvalue), 3.0]
f = stats.chisquare(o)
R["fit_equal"] = [num(f.statistic), num(f.pvalue), 3.0]
for n, v in [("x", x), ("tx", tx), ("big", big)]:
    R["shapiro_" + n] = list(map(num, stats.shapiro(v)))
    R["jb_" + n] = list(map(num, stats.jarque_bera(v)))
    if len(v) >= 20:
        R["normal_" + n] = list(map(num, stats.normaltest(v)))
R["normal_y"] = list(map(num, stats.normaltest(y)))
R["pearson"] = list(map(num, stats.pearsonr(x, pair)))
R["spearman"] = list(map(num, stats.spearmanr(x, pair)))
R["kendall"] = list(map(num, stats.kendalltau(x, pair, method="asymptotic")))
R["kendall_ties"] = list(map(num, stats.kendalltau(tx, tp, method="asymptotic")))
R["spearman_ties"] = list(map(num, stats.spearmanr(tx, tp)))
R["tukey"] = [list(map(num, r)) for r in stats.tukey_hsd(x, y, z).pvalue]
R["fdr_bh"] = list(map(num, stats.false_discovery_control(ps, method="bh")))
R["fdr_by"] = list(map(num, stats.false_discovery_control(ps, method="by")))
n = len(ps)
order = np.argsort(ps)
R["bonferroni"] = [num(min(1, n * p)) for p in ps]
holm = np.empty(n)
run = 0.0
for k, i in enumerate(order):
    run = max(run, min(1, (n - k) * ps[i]))
    holm[i] = run
R["holm"] = holm.tolist()
hoch = np.empty(n)
run = 1.0
for k in range(n - 1, -1, -1):
    run = min(run, (n - k) * ps[order[k]])
    hoch[order[k]] = run
R["hochberg"] = hoch.tolist()


def simes(q):
    q = np.sort(q)
    return min(len(q) * q / np.arange(1, len(q) + 1))


# Hommel by its definition: the largest p of Simes among all the sets of hypotheses that hold this one
R["hommel"] = [num(max(simes(ps[[j for j in range(n) if s >> j & 1]]) for s in range(1, 2 ** n) if s >> i & 1)) for i in range(n)]
out["results"] = R
print(json.dumps(out))
