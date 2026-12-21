//! Trees, forests and clusters learnt from the rows of a matrix (Language.md 8.4): smartcore divides the nodes, linfa
//! moves the centres. A tree is a table of numbers with one row per node, which `predict` reads by itself.

use crate::{Text, text};
use linfa::DatasetBase;
use linfa::traits::Fit;
use linfa_clustering::{KMeans, KMeansInit};
use ndarray::ArrayView2;
use rand_xoshiro::Xoshiro256Plus;
use rand_xoshiro::rand_core::SeedableRng;
use serde_json::Value;
use smartcore::ensemble::max_features::MaxFeatures;
use smartcore::ensemble::random_forest_classifier::{RandomForestClassifier, RandomForestClassifierParameters};
use smartcore::ensemble::random_forest_regressor::{RandomForestRegressor, RandomForestRegressorParameters};
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore::tree::decision_tree_classifier::{
    DecisionTreeClassifier, DecisionTreeClassifierParameters, SplitCriterion,
};
use smartcore::tree::decision_tree_regressor::{DecisionTreeRegressor, DecisionTreeRegressorParameters};

/// The columns of a table before the parts of the classes: tree, column, threshold, the two next rows, value.
pub const COLUMNS: usize = 6;
const COLUMN: usize = 1;
const THRESHOLD: usize = 2;
const NEXT: usize = 3;
const VALUE: usize = 5;

/// A matrix in row-major order.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub count: usize,
    pub width: usize,
    pub data: &'a [f64],
}

impl<'a> Rows<'a> {
    fn row(&self, i: usize) -> &'a [f64] {
        &self.data[i * self.width..(i + 1) * self.width]
    }

    fn finite(&self, what: &str) -> Result<(), Text> {
        if self.count == 0 || self.width == 0 {
            return Err(text!("${what} has no rows or no columns", what));
        }
        match self.data.iter().find(|v| !v.is_finite()) {
            Some(v) => Err(text!(
                "${what} holds ${value}, which is not a finite number",
                what,
                value = v
            )),
            None => Ok(()),
        }
    }
}

/// How far a tree grows.
#[derive(Clone, Copy, Debug)]
pub struct Growth {
    pub depth: Option<usize>,
    pub leaf: usize,
    pub split: usize,
}

/// What a forest draws.
#[derive(Clone, Copy, Debug)]
pub struct Draws {
    pub trees: usize,
    pub features: Option<usize>,
    pub seed: u64,
}

/// The table of the tree, or of the forest with `draws`, that tells `y` from the rows of `x`: its width and its elements.
pub fn grow(
    x: Rows<'_>,
    y: &[f64],
    criterion: &str,
    growth: Growth,
    draws: Option<Draws>,
) -> Result<(usize, Vec<f64>), Text> {
    x.finite("X")?;
    if y.len() != x.count {
        return Err(text!(
            "${values} values for ${rows} rows",
            values = y.len(),
            rows = x.count
        ));
    }
    if let Some(v) = y.iter().find(|v| !v.is_finite()) {
        return Err(text!(
            "${what} holds ${value}, which is not a finite number",
            what = "y",
            value = v
        ));
    }
    if let Some(m) = draws.and_then(|d| d.features).filter(|m| *m > x.width) {
        return Err(text!(
            "max_features is ${given}, of ${count} columns",
            given = m,
            count = x.width
        ));
    }
    let matrix = DenseMatrix::new(x.count, x.width, x.data.to_vec(), false).map_err(|e| failed(&e.to_string()))?;
    // smartcore counts the root as a level
    let depth = growth.depth.map(|d| d.min(usize::from(u16::MAX) - 1) as u16 + 1);
    let split = match criterion {
        "TcGini" => Some(SplitCriterion::Gini),
        "TcEntropy" => Some(SplitCriterion::Entropy),
        "TcSquaredError" => None,
        other => return Err(text!("${method} is not a criterion of trees", method = other)),
    };
    let Some(split) = split else {
        let values = y.to_vec();
        let json = match draws {
            None => {
                let p = DecisionTreeRegressorParameters {
                    max_depth: depth,
                    min_samples_leaf: growth.leaf,
                    min_samples_split: growth.split,
                    seed: Some(0),
                };
                json(DecisionTreeRegressor::fit(&matrix, &values, p))?
            }
            Some(d) => {
                let p = RandomForestRegressorParameters {
                    max_depth: depth,
                    min_samples_leaf: growth.leaf,
                    min_samples_split: growth.split,
                    n_trees: d.trees,
                    m: d.features.map_or(MaxFeatures::All, MaxFeatures::Count),
                    oob_score: false,
                    seed: Some(d.seed),
                };
                json(RandomForestRegressor::fit(&matrix, &values, p))?
            }
        };
        return Ok((COLUMNS, table(&json, &[], 0)?));
    };
    // the classes are 1 to K, and those that no row has are columns of zeros
    let mut present: Vec<i64> = Vec::new();
    for v in y {
        if v.fract() != 0.0 || *v < 1.0 || *v > x.count as f64 {
            return Err(text!(
                "the class ${value} is not a whole number from 1 to ${count}, the number of rows",
                value = v,
                count = x.count
            ));
        }
        present.push(*v as i64);
    }
    let labels = present.clone();
    present.sort_unstable();
    present.dedup();
    let classes = present.last().copied().unwrap_or(0) as usize;
    let json = match draws {
        None => {
            let p = DecisionTreeClassifierParameters {
                criterion: split,
                max_depth: depth,
                min_samples_leaf: growth.leaf,
                min_samples_split: growth.split,
                seed: Some(0),
            };
            json(DecisionTreeClassifier::fit(&matrix, &labels, p))?
        }
        Some(d) => {
            let p = RandomForestClassifierParameters {
                criterion: split,
                max_depth: depth,
                min_samples_leaf: growth.leaf,
                min_samples_split: growth.split,
                n_trees: u16::try_from(d.trees).map_err(|_| {
                    text!(
                        "a forest of ${given} trees: at most ${most}",
                        given = d.trees,
                        most = u16::MAX
                    )
                })?,
                m: d.features.map_or(MaxFeatures::Sqrt, MaxFeatures::Count),
                oob_score: false,
                seed: Some(d.seed),
            };
            json(RandomForestClassifier::fit(&matrix, &labels, p))?
        }
    };
    let mut cells = table(&json, &present, classes)?;
    if draws.is_none() {
        exact_parts(&mut cells, x, &labels, classes)?;
    }
    Ok((COLUMNS + classes, cells))
}

fn failed(problem: &str) -> Text {
    text!("smartcore: ${problem}", problem)
}

fn json<M: serde::Serialize>(model: Result<M, smartcore::error::Failed>) -> Result<Value, Text> {
    let model = model.map_err(|e| failed(&e.to_string()))?;
    serde_json::to_value(&model).map_err(|e| failed(&e.to_string()))
}

/// The trees of a model in their order: its nodes are private, and what it writes of itself is read.
fn trees<'v>(v: &'v Value, out: &mut Vec<&'v serde_json::Map<String, Value>>) {
    match v {
        Value::Object(m) if m.get("nodes").is_some_and(Value::is_array) => out.push(m),
        Value::Object(m) => m.values().for_each(|v| trees(v, out)),
        Value::Array(a) => a.iter().for_each(|v| trees(v, out)),
        _ => {}
    }
}

/// The rows of a table from the trees of smartcore; without `present`, the classes of the rows, a leaf holds a number.
fn table(model: &Value, present: &[i64], classes: usize) -> Result<Vec<f64>, Text> {
    let unread = || failed("its tree is not as version 0.9.1 writes it");
    let mut found = Vec::new();
    trees(model, &mut found);
    let width = COLUMNS + classes;
    let mut cells = Vec::new();
    for (t, tree) in found.iter().enumerate() {
        let first = cells.len() / width;
        let nodes = tree["nodes"].as_array().ok_or_else(unread)?;
        for node in nodes {
            let mut row = vec![0.0; width];
            row[0] = t as f64 + 1.0;
            if let Some(n) = node.get("Inner") {
                let next = n["true_child"].as_u64().ok_or_else(unread)? as usize;
                row[COLUMN] = n["split_feature"].as_u64().ok_or_else(unread)? as f64 + 1.0;
                row[THRESHOLD] = n["split_value"].as_f64().ok_or_else(unread)?;
                row[NEXT] = (first + next + 1) as f64;
                row[NEXT + 1] = (first + next + 2) as f64;
            } else {
                let output = &node["Leaf"]["output"];
                if present.is_empty() {
                    row[VALUE] = output.as_f64().ok_or_else(unread)?;
                } else {
                    let at = output["slot"].as_u64().ok_or_else(unread)? as usize * present.len();
                    let parts = tree["leaf_probabilities"]
                        .as_array()
                        .and_then(|p| p.get(at..at + present.len()));
                    for (class, part) in present.iter().zip(parts.ok_or_else(unread)?) {
                        // numbers of 32 bits, whichever way serde_json holds them
                        row[COLUMNS + *class as usize - 1] = f64::from(part.as_f64().ok_or_else(unread)? as f32);
                    }
                    row[VALUE] = largest(&row[COLUMNS..]);
                }
            }
            cells.extend(row);
        }
    }
    if cells.is_empty() { Err(unread()) } else { Ok(cells) }
}

/// The position of the largest, from 1, the first on a tie.
fn largest(parts: &[f64]) -> f64 {
    let mut at = 0;
    for (i, p) in parts.iter().enumerate() {
        if *p > parts[at] {
            at = i;
        }
    }
    at as f64 + 1.0
}

/// The parts of the classes in the leaves of one tree, counted from its rows: smartcore keeps them in 32 bits.
fn exact_parts(cells: &mut [f64], x: Rows<'_>, labels: &[i64], classes: usize) -> Result<(), Text> {
    let width = COLUMNS + classes;
    let mut counts = vec![0.0; cells.len()];
    for (i, label) in labels.iter().enumerate() {
        let leaf = descend(cells, width, 0, x.row(i))?;
        counts[leaf * width + COLUMNS + *label as usize - 1] += 1.0;
    }
    for (row, count) in cells.chunks_mut(width).zip(counts.chunks(width)) {
        let total: f64 = count.iter().sum();
        if total > 0.0 {
            for (cell, n) in row[COLUMNS..].iter_mut().zip(&count[COLUMNS..]) {
                *cell = n / total;
            }
            row[VALUE] = largest(&row[COLUMNS..]);
        }
    }
    Ok(())
}

/// The leaf where a row of the data ends, from the node at the row `node` of the table.
fn descend(cells: &[f64], width: usize, mut node: usize, x: &[f64]) -> Result<usize, Text> {
    let rows = cells.len() / width;
    let whole = |v: f64, most: usize| v.fract() == 0.0 && v >= 1.0 && v <= most as f64;
    for _ in 0..rows {
        let row = &cells[node * width..(node + 1) * width];
        if row[COLUMN] == 0.0 {
            return Ok(node);
        }
        if !whole(row[COLUMN], x.len()) {
            return Err(text!(
                "the row ${row} of the tree reads the column ${column}, of ${count}",
                row = node + 1,
                column = row[COLUMN],
                count = x.len()
            ));
        }
        let next = row[if x[row[COLUMN] as usize - 1] <= row[THRESHOLD] {
            NEXT
        } else {
            NEXT + 1
        }];
        if !whole(next, rows) {
            return Err(text!(
                "the row ${row} of the tree goes to the row ${next}, of ${count}",
                row = node + 1,
                next,
                count = rows
            ));
        }
        node = next as usize - 1;
    }
    Err(text!("the tree has no leaf for a row: its rows go round"))
}

/// What the trees of a table say of the rows of `x`: with `parts` the probability of each class, else the value or the
/// class.
pub fn predict(tree: Rows<'_>, x: Rows<'_>, parts: bool) -> Result<Vec<f64>, Text> {
    if tree.count == 0 || tree.width < COLUMNS {
        return Err(text!(
            "a table of ${rows} rows and ${columns} columns is not a tree",
            rows = tree.count,
            columns = tree.width
        ));
    }
    if let Some(v) = x.data.iter().find(|v| !v.is_finite()) {
        return Err(text!(
            "${what} holds ${value}, which is not a finite number",
            what = "Z",
            value = v
        ));
    }
    let classes = tree.width - COLUMNS;
    if parts && classes == 0 {
        return Err(text!("the tree gives numbers, not classes: it has no probabilities"));
    }
    let roots: Vec<usize> = (0..tree.count)
        .filter(|i| *i == 0 || tree.row(*i)[0] != tree.row(*i - 1)[0])
        .collect();
    let mut out = Vec::with_capacity(x.count * if parts { classes } else { 1 });
    for i in 0..x.count {
        let mut sum = vec![0.0; classes.max(1)];
        for root in &roots {
            let leaf = tree.row(descend(tree.data, tree.width, *root, x.row(i))?);
            let said = if classes == 0 {
                &leaf[VALUE..=VALUE]
            } else {
                &leaf[COLUMNS..]
            };
            sum.iter_mut().zip(said).for_each(|(s, v)| *s += v);
        }
        if classes > 0 && !parts {
            out.push(largest(&sum));
        } else {
            out.extend(sum.iter().map(|s| s / roots.len() as f64));
        }
    }
    Ok(out)
}

/// The centre nearest to a row, the first on a tie.
fn nearest(centres: &[f64], row: &[f64]) -> usize {
    let far = |c: &[f64]| c.iter().zip(row).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
    let mut best = (0, f64::INFINITY);
    for (j, c) in centres.chunks(row.len()).enumerate() {
        let d = far(c);
        if d < best.1 {
            best = (j, d);
        }
    }
    best.0
}

/// The rows as linfa reads them.
fn view(r: Rows<'_>) -> Result<ArrayView2<'_, f64>, Text> {
    ArrayView2::from_shape((r.count, r.width), r.data).map_err(|e| text!("linfa: ${problem}", problem = e.to_string()))
}

/// The iterations of one start: linfa's end when the centres stop, and this is not reached by data of this size.
const MOST_ITERATIONS: u64 = 10_000;

/// The `k` centres of the rows of `x`.
pub fn centres(x: Rows<'_>, k: usize, start: Option<Rows<'_>>, runs: usize, seed: u64) -> Result<Vec<f64>, Text> {
    x.finite("X")?;
    if k == 0 || k > x.count {
        return Err(text!(
            "${clusters} clusters of ${rows} rows",
            clusters = k,
            rows = x.count
        ));
    }
    let init = match start {
        Some(s) => {
            s.finite("start")?;
            if (s.count, s.width) != (k, x.width) {
                return Err(text!(
                    "the first centres are ${rows} × ${columns}, not ${clusters} × ${width}",
                    rows = s.count,
                    columns = s.width,
                    clusters = k,
                    width = x.width
                ));
            }
            KMeansInit::Precomputed(view(s)?.to_owned())
        }
        None => KMeansInit::KMeansPlusPlus,
    };
    // the centres stand when they move by less than a billionth of the spread of the data
    let n = x.count as f64;
    let spread: f64 = (0..x.width)
        .map(|j| {
            let mean = (0..x.count).map(|i| x.row(i)[j]).sum::<f64>() / n;
            (0..x.count).map(|i| (x.row(i)[j] - mean).powi(2)).sum::<f64>() / n
        })
        .sum();
    let tolerance = if spread > 0.0 { spread.sqrt() * 1e-9 } else { 1e-9 };
    let fitted = KMeans::params_with_rng(k, Xoshiro256Plus::seed_from_u64(seed))
        .init_method(init)
        .n_runs(if start.is_some() { 1 } else { runs })
        .max_n_iterations(MOST_ITERATIONS)
        .tolerance(tolerance)
        .fit(&DatasetBase::from(view(x)?))
        .map_err(|e| text!("linfa: ${problem}", problem = e.to_string()))?;
    let mut centres: Vec<f64> = fitted.centroids().iter().copied().collect();
    // linfa counts the old centre among the rows of its cluster: the mean of the rows is the end that it goes to
    let mut sums = vec![0.0; k * x.width];
    let mut counts = vec![0.0; k];
    for i in 0..x.count {
        let j = nearest(&centres, x.row(i));
        counts[j] += 1.0;
        sums[j * x.width..(j + 1) * x.width]
            .iter_mut()
            .zip(x.row(i))
            .for_each(|(s, v)| *s += v);
    }
    for (j, count) in counts.iter().enumerate().filter(|(_, c)| **c > 0.0) {
        for c in j * x.width..(j + 1) * x.width {
            centres[c] = sums[c] / count;
        }
    }
    Ok(centres)
}
