//! Hypothesis tests (Language.md 8.4) by anofox-statistics. What it is given is checked here, so that a wrong sample is
//! an error with its reason and never a panic or a number without a meaning.

use crate::{Text, text};
use anofox_statistics as st;
pub use st::Alternative;
use st::{AnovaKind, KendallVariant, PAdjustMethod, TTestKind};

/// Above this many pairs of values the p-value of `ks_test` is that of the limit distribution.
const EXACT_PAIRS: f64 = 1e8;

/// The settings of a test, those that it does not read left as they are.
#[derive(Clone, Copy, Debug)]
pub struct How {
    pub alternative: Alternative,
    pub mean: f64,
    pub level: f64,
    pub equal_var: bool,
    pub paired: bool,
    pub correction: bool,
}

/// A member of `TestAlternative`.
pub fn alternative(enum_id: &str) -> Option<Alternative> {
    Some(match enum_id {
        "TaTwoSided" => Alternative::TwoSided,
        "TaLess" => Alternative::Less,
        "TaGreater" => Alternative::Greater,
        _ => return None,
    })
}

/// What the crate itself refuses.
fn refused(e: st::StatError) -> Text {
    text!("the test cannot be made: ${reason}", reason = e.to_string())
}

fn at_least(x: &[f64], least: usize) -> Result<(), Text> {
    match x.len() < least {
        true => Err(text!(
            "a sample of ${count} values, where the test takes at least ${least}",
            count = x.len(),
            least
        )),
        false => Ok(()),
    }
}

/// The values of a column by their group, the groups from 1 to K.
pub fn by_group(y: &[f64], g: &[f64]) -> Result<Vec<Vec<f64>>, Text> {
    if y.len() != g.len() {
        return Err(text!(
            "${values} values with the group of ${groups}: one group for each value",
            values = y.len(),
            groups = g.len()
        ));
    }
    let mut out: Vec<Vec<f64>> = Vec::new();
    for (v, k) in y.iter().zip(g) {
        if k.fract() != 0.0 || *k < 1.0 || *k > y.len() as f64 {
            return Err(text!(
                "the group ${group} is not a whole number from 1 to the number of the groups",
                group = k
            ));
        }
        let k = *k as usize;
        out.resize_with(out.len().max(k), Vec::new);
        out[k - 1].push(*v);
    }
    match out.iter().position(Vec::is_empty) {
        Some(k) => Err(text!("no value of the group ${group}", group = k + 1)),
        None => Ok(out),
    }
}

/// The tests of two or more samples: `TtAnova`, `TtLevene`, `TtKruskalWallis`.
pub fn of_groups(ttype: &str, groups: &[Vec<f64>], how: &How) -> Result<Vec<f64>, Text> {
    if groups.len() < 2 {
        return Err(text!(
            "${count} samples, where the test takes at least ${least}",
            count = groups.len(),
            least = 2
        ));
    }
    for g in groups {
        at_least(g, if ttype == "TtKruskalWallis" { 1 } else { 2 })?;
    }
    let views: Vec<&[f64]> = groups.iter().map(Vec::as_slice).collect();
    Ok(match ttype {
        "TtAnova" => {
            let kind = if how.equal_var {
                AnovaKind::Fisher
            } else {
                AnovaKind::Welch
            };
            let r = st::one_way_anova(&views, kind).map_err(refused)?;
            vec![r.statistic, r.p_value, r.df_between, r.df_within]
        }
        "TtLevene" => {
            let r = st::brown_forsythe(&views).map_err(refused)?;
            vec![r.statistic, r.p_value, r.df1, r.df2]
        }
        _ => {
            let r = st::kruskal_wallis(&views).map_err(refused)?;
            vec![r.statistic, r.p_value, r.df]
        }
    })
}

/// `tukey`: the p-value of each pair of samples, K × K, 1 on the diagonal.
pub fn tukey(groups: &[Vec<f64>]) -> Result<Vec<f64>, Text> {
    let k = groups.len();
    if k < 2 {
        return Err(text!(
            "${count} samples, where the test takes at least ${least}",
            count = k,
            least = 2
        ));
    }
    let labels: Vec<usize> = (0..k).flat_map(|i| std::iter::repeat_n(i, groups[i].len())).collect();
    if labels.len() < k + 2 {
        return Err(text!(
            "a sample of ${count} values, where the test takes at least ${least}",
            count = labels.len(),
            least = k + 2
        ));
    }
    let r = st::tukey_hsd(&groups.concat(), &labels, 0.95).map_err(refused)?;
    let mut out = vec![1.0; k * k];
    for c in &r.comparisons {
        out[c.group1 * k + c.group2] = c.p_value;
        out[c.group2 * k + c.group1] = c.p_value;
    }
    Ok(out)
}

/// `tukey_interval`: for each pair the interval of the mean of i less that of j, all the pairs together at `level`
/// (Tukey–Kramer, scipy's `tukey_hsd(…).confidence_interval(level)`): the lower ends, K × K, then the upper ones. The
/// quantile of the studentized range is found from its distribution to the last digits, where `qtukey` stops at 1e-4.
pub fn tukey_interval(groups: &[Vec<f64>], level: f64) -> Result<Vec<f64>, Text> {
    let k = groups.len();
    if k < 2 {
        return Err(text!(
            "${count} samples, where the test takes at least ${least}",
            count = k,
            least = 2
        ));
    }
    if !(level > 0.0 && level < 1.0) {
        return Err(text!("the level is ${level}: it is between 0 and 1", level));
    }
    let total: usize = groups.iter().map(Vec::len).sum();
    if groups.iter().any(Vec::is_empty) || total < k + 2 {
        return Err(text!(
            "a sample of ${count} values, where the test takes at least ${least}",
            count = total,
            least = k + 2
        ));
    }
    let means: Vec<f64> = groups.iter().map(|g| g.iter().sum::<f64>() / g.len() as f64).collect();
    let within: f64 = groups
        .iter()
        .zip(&means)
        .map(|(g, m)| g.iter().map(|v| (v - m) * (v - m)).sum::<f64>())
        .sum();
    let df = (total - k) as f64;
    let square = within / df;
    let q = studentized_range_quantile(level, k as f64, df)?;
    let mut lower = vec![0.0; k * k];
    let mut upper = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            let size = 1.0 / groups[i].len() as f64 + 1.0 / groups[j].len() as f64;
            let half = q * (square / 2.0 * size).sqrt();
            let difference = means[i] - means[j];
            lower[i * k + j] = difference - half;
            upper[i * k + j] = difference + half;
        }
    }
    lower.extend(upper);
    Ok(lower)
}

/// The q with P(Q ≤ q) = p for the range of `means` means over a deviation of `df` degrees of freedom, by halving the
/// interval where the distribution of `ptukey` crosses p.
fn studentized_range_quantile(p: f64, means: f64, df: f64) -> Result<f64, Text> {
    let below = |q: f64| st::ptukey(q, means, df, 1.0, true);
    let start = st::qtukey(p, means, df, 1.0, true);
    if !start.is_finite() {
        return Err(text!(
            "the studentized range has no quantile ${level} for ${means} means and ${df} degrees of freedom",
            level = p,
            means,
            df
        ));
    }
    let (mut lo, mut hi) = ((start - 1.0).max(0.0), start + 1.0);
    while below(hi) < p {
        hi *= 2.0;
        if hi > 1e6 {
            return Err(text!(
                "the studentized range has no quantile ${level} for ${means} means and ${df} degrees of freedom",
                level = p,
                means,
                df
            ));
        }
    }
    while lo > 0.0 && below(lo) > p {
        lo /= 2.0;
    }
    for _ in 0..200 {
        let mid = (lo + hi) / 2.0;
        if mid <= lo || mid >= hi {
            break;
        }
        if below(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok((lo + hi) / 2.0)
}

/// The levels of a factor, whole numbers from 1, as positions from 0, and their number.
fn levels(of: &[f64], values: usize, which: &str) -> Result<(Vec<usize>, usize), Text> {
    if of.len() != values {
        return Err(text!(
            "${values} values with the level of ${levels}: one level of each factor for each value",
            values,
            levels = of.len()
        ));
    }
    let mut out = Vec::with_capacity(of.len());
    for v in of {
        if v.fract() != 0.0 || *v < 1.0 || *v > values as f64 {
            return Err(text!(
                "the level ${level} of factor ${factor} is not a whole number from 1 to the number of its levels",
                level = v,
                factor = which
            ));
        }
        out.push(*v as usize - 1);
    }
    let count = out.iter().max().map_or(0, |m| m + 1);
    if count < 2 {
        return Err(text!(
            "factor ${factor} has ${count} level: it takes two at least",
            factor = which,
            count
        ));
    }
    Ok((out, count))
}

/// The squares left by the least-squares fit of `y` on `columns`, by Householder's reflections.
fn left_over(columns: &[&Vec<f64>], y: &[f64]) -> f64 {
    let n = y.len();
    let mut a: Vec<Vec<f64>> = columns.iter().map(|c| (*c).clone()).collect();
    let mut r = y.to_vec();
    let mut rank = 0;
    for k in 0..a.len() {
        if rank >= n {
            break;
        }
        let norm = a[k][rank..].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if a[k][rank] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = a[k][rank..].to_vec();
        v[0] -= alpha;
        let length: f64 = v.iter().map(|x| x * x).sum();
        if length == 0.0 {
            continue;
        }
        let reflect = |c: &mut [f64]| {
            let dot: f64 = v.iter().zip(c.iter()).map(|(x, y)| x * y).sum();
            let f = 2.0 * dot / length;
            c.iter_mut().zip(&v).for_each(|(c, x)| *c -= f * x);
        };
        for column in a.iter_mut().skip(k) {
            reflect(&mut column[rank..]);
        }
        reflect(&mut r[rank..]);
        rank += 1;
    }
    r[rank..].iter().map(|v| v * v).sum()
}

/// `anova2`: two factors (Language.md 8.4). A row for A, for B, for A × B with `interaction`, and for the residual, each
/// F, p, ν, ν_res, SS; the residual's F, p and ν_res are not numbers. The levels are coded to add up to 0 and an effect's SS
/// is what the fit loses without it, after the effects that `kind` 1, 2 or 3 puts before it.
pub fn two_way(y: &[f64], a: &[f64], b: &[f64], interaction: bool, kind: f64) -> Result<Vec<f64>, Text> {
    use statrs::distribution::{ContinuousCDF, FisherSnedecor};
    if ![1.0, 2.0, 3.0].contains(&kind) {
        return Err(text!("the type of the sums of squares is ${kind}: 1, 2 or 3", kind));
    }
    let n = y.len();
    let (a, na) = levels(a, n, "A")?;
    let (b, nb) = levels(b, n, "B")?;
    let mut seen = vec![false; na * nb];
    for (i, j) in a.iter().zip(&b) {
        seen[i * nb + j] = true;
    }
    if let Some(at) = seen.iter().position(|s| !s) {
        return Err(text!(
            "no value with the level ${a} of A and the level ${b} of B: every pair of levels needs one",
            a = at / nb + 1,
            b = at % nb + 1
        ));
    }
    // a level i below the last is its own column, the last is −1 in all
    let coded = |levels: &[usize], count: usize| -> Vec<Vec<f64>> {
        (0..count - 1)
            .map(|c| {
                levels
                    .iter()
                    .map(|l| {
                        if *l == c {
                            1.0
                        } else if *l == count - 1 {
                            -1.0
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect()
    };
    let one = vec![vec![1.0; n]];
    let ca = coded(&a, na);
    let cb = coded(&b, nb);
    let cab: Vec<Vec<f64>> = ca
        .iter()
        .flat_map(|x| cb.iter().map(move |z| x.iter().zip(z).map(|(p, q)| p * q).collect()))
        .collect();
    let fit = |blocks: &[&Vec<Vec<f64>>]| {
        let columns: Vec<&Vec<f64>> = blocks.iter().flat_map(|b| b.iter()).collect();
        left_over(&columns, y)
    };
    let full: Vec<&Vec<Vec<f64>>> = if interaction {
        vec![&one, &ca, &cb, &cab]
    } else {
        vec![&one, &ca, &cb]
    };
    let width: usize = full.iter().map(|b| b.len()).sum();
    if n <= width {
        return Err(text!(
            "${values} values for ${coefficients} coefficients: the residual has no degree of freedom",
            values = n,
            coefficients = width
        ));
    }
    let residual = fit(&full);
    let main = fit(&[&one, &ca, &cb]);
    let mut effects = match kind as u8 {
        1 => vec![
            (fit(&[&one]) - fit(&[&one, &ca]), ca.len()),
            (fit(&[&one, &ca]) - main, cb.len()),
        ],
        2 => vec![
            (fit(&[&one, &cb]) - main, ca.len()),
            (fit(&[&one, &ca]) - main, cb.len()),
        ],
        _ if interaction => vec![
            (fit(&[&one, &cb, &cab]) - residual, ca.len()),
            (fit(&[&one, &ca, &cab]) - residual, cb.len()),
        ],
        _ => vec![
            (fit(&[&one, &cb]) - main, ca.len()),
            (fit(&[&one, &ca]) - main, cb.len()),
        ],
    };
    if interaction {
        effects.push((main - residual, cab.len()));
    }
    let nu_res = (n - width) as f64;
    let mut out = Vec::with_capacity(5 * (effects.len() + 1));
    for (ss, nu) in effects {
        let nu = nu as f64;
        let f = (ss / nu) / (residual / nu_res);
        let p = FisherSnedecor::new(nu, nu_res).map(|d| d.sf(f)).unwrap_or(f64::NAN);
        out.extend([f, p, nu, nu_res, ss]);
    }
    out.extend([f64::NAN, f64::NAN, nu_res, f64::NAN, residual]);
    Ok(out)
}

/// The tests of one sample, or of two.
pub fn of_samples(ttype: &str, x: &[f64], y: Option<&[f64]>, how: &How) -> Result<Vec<f64>, Text> {
    let second = || y.ok_or_else(|| text!("the test takes two samples"));
    let same = |y: &[f64]| match x.len() == y.len() {
        true => Ok(()),
        false => Err(text!(
            "samples of ${first} and of ${second} values: the test takes them in pairs",
            first = x.len(),
            second = y.len()
        )),
    };
    Ok(match ttype {
        "TtTTest" => {
            if !(how.level > 0.0 && how.level < 1.0) {
                return Err(text!(
                    "the level ${level} of an interval is not between 0 and 1",
                    level = how.level
                ));
            }
            at_least(x, 2)?;
            let (a, m, level) = (how.alternative, how.mean, Some(how.level));
            let r = match y {
                None => st::t_test_one_sample(x, a, m, level),
                Some(y) => {
                    at_least(y, 2)?;
                    let kind = match (how.paired, how.equal_var) {
                        (true, _) => TTestKind::Paired,
                        (_, true) => TTestKind::Student,
                        _ => TTestKind::Welch,
                    };
                    if how.paired {
                        same(y)?;
                    }
                    st::t_test(x, y, kind, a, m, level)
                }
            }
            .map_err(refused)?;
            let (low, high) = r.conf_int.map_or((f64::NAN, f64::NAN), |c| (c.lower, c.upper));
            vec![r.statistic, r.p_value, r.df, low, high]
        }
        "TtMannWhitney" => {
            let y = second()?;
            at_least(x, 1)?;
            at_least(y, 1)?;
            let r = st::mann_whitney_u(x, y, how.alternative, how.correction, true, None, None).map_err(refused)?;
            vec![r.statistic, r.p_value]
        }
        "TtWilcoxon" => {
            at_least(x, 1)?;
            let zeros = vec![0.0; x.len()];
            let y = y.unwrap_or(&zeros);
            same(y)?;
            let r =
                st::wilcoxon_signed_rank(x, y, how.alternative, how.correction, true, None, None).map_err(refused)?;
            vec![r.statistic, r.p_value]
        }
        "TtKolmogorovSmirnov" => {
            let y = second()?;
            at_least(x, 1)?;
            at_least(y, 1)?;
            let exact = x.len() as f64 * y.len() as f64 <= EXACT_PAIRS;
            let r = st::ks_test_2sample(x, y, how.alternative, Some(exact)).map_err(refused)?;
            vec![r.statistic, r.p_value]
        }
        "TtShapiroWilk" | "TtJarqueBera" | "TtNormalTest" => {
            at_least(x, if ttype == "TtNormalTest" { 8 } else { 3 })?;
            if ttype == "TtShapiroWilk" && x.len() > 5000 {
                return Err(text!(
                    "a sample of ${count} values: the test takes at most ${most}",
                    count = x.len(),
                    most = 5000
                ));
            }
            // the test does not see place and unit, but the crate takes a narrow sample for a constant one
            let (low, high) = x
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
            if low == high {
                return Ok(vec![f64::NAN; 2]);
            }
            let unit: Vec<f64> = x.iter().map(|v| (v - low) / (high - low)).collect();
            let (statistic, p) = match ttype {
                "TtShapiroWilk" => st::shapiro_wilk(&unit).map(|r| (r.statistic, r.p_value)),
                "TtJarqueBera" => st::jarque_bera(&unit).map(|r| (r.statistic, r.p_value)),
                _ => st::dagostino_k_squared(&unit).map(|r| (r.statistic, r.p_value)),
            }
            .map_err(refused)?;
            vec![statistic, p]
        }
        _ => return Err(text!("${operation} is not a test", operation = ttype)),
    })
}

/// `corr_test`, by a member of `CorrelationMethod`.
pub fn correlation(x: &[f64], y: &[f64], method: &str) -> Result<Vec<f64>, Text> {
    at_least(x, 3)?;
    if x.len() != y.len() {
        return Err(text!(
            "samples of ${first} and of ${second} values: the test takes them in pairs",
            first = x.len(),
            second = y.len()
        ));
    }
    let r = match method {
        "CmtPearson" => st::pearson(x, y, None),
        "CmtSpearman" => st::spearman(x, y, None),
        "CmtKendall" => st::kendall(x, y, KendallVariant::TauB),
        _ => return Err(text!("${method} is not a correlation", method)),
    }
    .map_err(refused)?;
    Ok(vec![r.estimate, r.p_value])
}

/// Counts of a table, whole numbers.
fn counts(o: &[f64]) -> Result<Vec<usize>, Text> {
    o.iter()
        .map(|v| match v.fract() == 0.0 && *v >= 0.0 && *v < 1e15 {
            true => Ok(*v as usize),
            false => Err(text!("the count ${count} is not a whole number from 0", count = v)),
        })
        .collect()
}

/// The table `rows` × `columns` by rows, where every row and column holds something.
fn table(o: &[f64], rows: usize, columns: usize) -> Result<Vec<Vec<usize>>, Text> {
    if rows < 2 || columns < 2 {
        return Err(text!(
            "a table ${rows} × ${columns} of counts, where the test takes at least 2 × 2",
            rows,
            columns
        ));
    }
    let table: Vec<Vec<usize>> = counts(o)?.chunks(columns).map(<[usize]>::to_vec).collect();
    if table.iter().any(|r| r.iter().all(|v| *v == 0)) || (0..columns).any(|c| table.iter().all(|r| r[c] == 0)) {
        return Err(text!("a row or a column of the table of counts holds only zeros"));
    }
    Ok(table)
}

/// `chi2_test` of a table: independence of its rows and columns.
pub fn independence(o: &[f64], rows: usize, columns: usize, correction: bool) -> Result<Vec<f64>, Text> {
    let t = table(o, rows, columns)?;
    let plain = st::chisq_test(&t, false).map_err(refused)?;
    if !correction || (rows, columns) != (2, 2) {
        return Ok(vec![plain.statistic, plain.p_value, plain.df]);
    }
    // the four distances of a 2 × 2 table are one: the correction takes away at most the whole of it, as R and scipy,
    // where the crate goes past 0 and gives a statistic
    let distance = (t[0][0] as f64 - plain.expected[0][0]).abs();
    if distance <= 0.5 {
        return Ok(vec![0.0, 1.0, plain.df]);
    }
    let r = st::chisq_test(&t, true).map_err(refused)?;
    Ok(vec![r.statistic, r.p_value, r.df])
}

/// `chi2_test` of a vector: its counts come from the expected ones, or are all equal.
pub fn fit(o: &[f64], expected: Option<&[f64]>) -> Result<Vec<f64>, Text> {
    let observed = counts(o)?;
    at_least(o, 2)?;
    let total: f64 = o.iter().sum();
    if total == 0.0 {
        return Err(text!("the counts are all 0"));
    }
    let parts = match expected {
        None => None,
        Some(e) => {
            if e.len() != o.len() {
                return Err(text!(
                    "${expected} expected counts for ${observed} observed ones",
                    expected = e.len(),
                    observed = o.len()
                ));
            }
            if let Some(v) = e.iter().find(|v| **v <= 0.0) {
                return Err(text!("the expected count ${count} is not above 0", count = v));
            }
            let sum: f64 = e.iter().sum();
            if (sum - total).abs() > 1e-8 * total {
                return Err(text!(
                    "the expected counts sum to ${expected} and the observed ones to ${observed}",
                    expected = sum,
                    observed = total
                ));
            }
            Some(e.iter().map(|v| v / sum).collect::<Vec<f64>>())
        }
    };
    let r = st::chisq_goodness_of_fit(&observed, parts.as_deref()).map_err(refused)?;
    Ok(vec![r.statistic, r.p_value, r.df])
}

/// `fisher_exact` of a 2 × 2 table.
pub fn fisher(o: &[f64], rows: usize, columns: usize, how: &How) -> Result<Vec<f64>, Text> {
    if (rows, columns) != (2, 2) {
        return Err(text!(
            "a table ${rows} × ${columns} of counts, where the test takes 2 × 2",
            rows,
            columns
        ));
    }
    let t = table(o, rows, columns)?;
    let r = st::fisher_exact(&[[t[0][0], t[0][1]], [t[1][0], t[1][1]]], how.alternative).map_err(refused)?;
    Ok(vec![r.odds_ratio, r.p_value])
}

/// `p_adjust`, by a member of `PValueMethod`.
pub fn adjust(p: &[f64], method: &str) -> Result<Vec<f64>, Text> {
    if let Some(v) = p.iter().find(|v| !(0.0..=1.0).contains(*v)) {
        return Err(text!("the p-value ${value} is not from 0 to 1", value = v));
    }
    let method = match method {
        "PamHolm" => PAdjustMethod::Holm,
        "PamBonferroni" => PAdjustMethod::Bonferroni,
        "PamHochberg" => PAdjustMethod::Hochberg,
        "PamHommel" => PAdjustMethod::Hommel,
        "PamFdrBh" => PAdjustMethod::BH,
        "PamFdrBy" => PAdjustMethod::BY,
        _ => return Err(text!("${method} is not a correction of p-values", method)),
    };
    Ok(st::p_adjust(p, method))
}
