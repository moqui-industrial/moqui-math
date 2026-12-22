//! Trees, forests, gradient boosting and clusters learnt from the rows of a matrix (Language.md 8.4): smartcore divides
//! the nodes, linfa moves the centres. A tree is a table of numbers with one row per node, which `predict` reads by
//! itself.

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
/// The column of a boosted table after the first six: the class whose score the tree adds, 0 for numbers.
const CLASS: usize = COLUMNS;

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
    learnable(x, y)?;
    if let Some(m) = draws.and_then(|d| d.features).filter(|m| *m > x.width) {
        return Err(text!(
            "max_features is ${given}, of ${count} columns",
            given = m,
            count = x.width
        ));
    }
    let matrix = dense(x)?;
    let depth = levels(growth);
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
    // the classes are 1 to K inside, and those that no row has are columns of zeros; classes written from 0 (as 𝔹)
    // are one more inside, and the leaves say so
    let (y, lowest) = &counted_from(y);
    let labels = classes_of(y, x.count, *lowest)?;
    let mut present = labels.clone();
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
    mark_leaves(&mut cells, COLUMNS + classes, *lowest, true);
    Ok((COLUMNS + classes, cells))
}

/// What `grow` and `boost` check of the rows and their values.
fn learnable(x: Rows<'_>, y: &[f64]) -> Result<(), Text> {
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
    Ok(())
}

/// The classes counted from 1, and the lowest class as written: 0 when a row has the class 0 (𝔹), else 1.
fn counted_from(y: &[f64]) -> (Vec<f64>, f64) {
    if y.contains(&0.0) {
        (y.iter().map(|v| v + 1.0).collect(), 0.0)
    } else {
        (y.to_vec(), 1.0)
    }
}

/// Every leaf of a table of classes has as its threshold the lowest class less 1: 0 for classes from 1, −1 for classes
/// from 0; with `value`, a leaf's value is its class as written.
fn mark_leaves(cells: &mut [f64], width: usize, lowest: f64, value: bool) {
    for row in cells.chunks_mut(width).filter(|r| r[COLUMN] == 0.0) {
        row[THRESHOLD] = lowest - 1.0;
        if value {
            row[VALUE] += lowest - 1.0;
        }
    }
}

/// What a table adds to the position of a class to give the class as written: −1 when its leaves say that its classes
/// count from 0.
fn written(tree: Rows<'_>) -> f64 {
    let leaf = (0..tree.count).map(|i| tree.row(i)).find(|r| r[COLUMN] == 0.0);
    if leaf.is_some_and(|r| r[THRESHOLD] == -1.0) {
        -1.0
    } else {
        0.0
    }
}

/// The classes of the rows counted from 1 (`counted_from`), whole numbers up to the number of rows; `lowest` is the
/// lowest class as written, for the message.
fn classes_of(y: &[f64], rows: usize, lowest: f64) -> Result<Vec<i64>, Text> {
    y.iter()
        .map(|v| {
            if v.fract() != 0.0 || *v < 1.0 || *v > rows as f64 {
                Err(text!(
                    "the class ${value} is not a whole number from ${lowest} to ${most}: there are as many classes as rows at most",
                    value = v - 1.0 + lowest,
                    lowest,
                    most = rows as f64 - 1.0 + lowest
                ))
            } else {
                Ok(*v as i64)
            }
        })
        .collect()
}

fn dense(x: Rows<'_>) -> Result<DenseMatrix<f64>, Text> {
    DenseMatrix::new(x.count, x.width, x.data.to_vec(), false).map_err(|e| failed(&e.to_string()))
}

/// The depth as smartcore takes it: it counts the root as a level.
fn levels(growth: Growth) -> Option<u16> {
    growth.depth.map(|d| d.min(usize::from(u16::MAX) - 1) as u16 + 1)
}

/// How many trees a boosting adds, and how much of each.
#[derive(Clone, Copy, Debug)]
pub struct Boosting {
    pub trees: usize,
    pub rate: f64,
}

/// The table of the gradient boosting that tells `y` from the rows of `x` (Language.md 8.4), as scikit-learn's
/// `GradientBoostingRegressor` and `GradientBoostingClassifier` with all the rows and all the columns at each stage: its
/// width and its elements. Each tree learns, from the squares of its residuals, what the trees before left: for numbers
/// `y` less the sum so far, for classes the indicator of the class less its probability; the leaves of a tree for
/// classes are one step of Newton on the log-loss. The rows of tree 0 are the start, the leaves hold their part already
/// multiplied by the rate.
pub fn boost(
    x: Rows<'_>,
    y: &[f64],
    loss: &str,
    growth: Growth,
    boosting: Boosting,
) -> Result<(usize, Vec<f64>), Text> {
    learnable(x, y)?;
    if !(boosting.rate > 0.0 && boosting.rate.is_finite()) {
        return Err(text!(
            "the learning rate is ${rate}: it is above 0",
            rate = boosting.rate
        ));
    }
    if boosting.trees == 0 {
        return Err(text!("a boosting of no trees"));
    }
    let matrix = dense(x)?;
    let parameters = DecisionTreeRegressorParameters {
        max_depth: levels(growth),
        min_samples_leaf: growth.leaf,
        min_samples_split: growth.split,
        seed: Some(0),
    };
    let width = COLUMNS + 1;
    let n = x.count;
    let mut cells = Vec::new();
    let start_row = |cells: &mut Vec<f64>, value: f64, class: usize| {
        let mut row = vec![0.0; width];
        row[VALUE] = value;
        row[CLASS] = class as f64;
        cells.extend(row);
    };
    // one tree on `target`, its leaves set by `leaf` from the rows that end there, added to the table and to `raw`
    let mut number = 0;
    let mut add = |cells: &mut Vec<f64>,
                   target: &[f64],
                   class: usize,
                   leaf: &dyn Fn(&[usize]) -> Option<f64>,
                   raw: &mut dyn FnMut(usize, f64)|
     -> Result<(), Text> {
        let tree = table(
            &json(DecisionTreeRegressor::fit(
                &matrix,
                &target.to_vec(),
                parameters.clone(),
            ))?,
            &[],
            0,
        )?;
        let mut ends = vec![Vec::new(); tree.len() / COLUMNS];
        for i in 0..n {
            ends[descend(&tree, COLUMNS, 0, x.row(i))?].push(i);
        }
        number += 1;
        let first = cells.len() / width;
        for (node, row) in tree.chunks(COLUMNS).enumerate() {
            let mut out = vec![0.0; width];
            out[..COLUMNS].copy_from_slice(row);
            out[0] = number as f64;
            out[CLASS] = class as f64;
            if row[COLUMN] == 0.0 {
                let value = leaf(&ends[node]).unwrap_or(row[VALUE]);
                for i in &ends[node] {
                    raw(*i, boosting.rate * value);
                }
                out[VALUE] = boosting.rate * value;
            } else {
                out[NEXT] += first as f64;
                out[NEXT + 1] += first as f64;
            }
            cells.extend(out);
        }
        Ok(())
    };
    match loss {
        "BlSquaredError" => {
            let start = y.iter().sum::<f64>() / n as f64;
            start_row(&mut cells, start, 0);
            let mut raw = vec![start; n];
            for _ in 0..boosting.trees {
                let left: Vec<f64> = y.iter().zip(&raw).map(|(v, r)| v - r).collect();
                add(&mut cells, &left, 0, &|_| None, &mut |i, d| raw[i] += d)?;
            }
        }
        "BlLogLoss" => {
            let (y, lowest) = &counted_from(y);
            let labels = classes_of(y, n, *lowest)?;
            let classes = labels.iter().copied().max().unwrap_or(0) as usize;
            if classes < 2 {
                return Err(text!("boosting tells two classes or more, and the rows have one"));
            }
            let mut counts = vec![0.0; classes];
            labels.iter().for_each(|c| counts[*c as usize - 1] += 1.0);
            if let Some(k) = counts.iter().position(|c| *c == 0.0) {
                return Err(text!(
                    "the class ${class} has no rows: boosting tells only the classes that rows have",
                    class = k as f64 + lowest
                ));
            }
            // as scikit-learn, the parts of the classes kept from 0 and 1 by the precision of the numbers
            let part = |c: f64| (c / n as f64).clamp(f64::EPSILON, 1.0 - f64::EPSILON);
            if classes == 2 {
                // one score, of the second class against the first
                let p = part(counts[1]);
                let start = (p / (1.0 - p)).ln();
                start_row(&mut cells, 0.0, 1);
                start_row(&mut cells, start, 2);
                let second: Vec<f64> = labels.iter().map(|c| if *c == 2 { 1.0 } else { 0.0 }).collect();
                let mut raw = vec![start; n];
                for _ in 0..boosting.trees {
                    let left: Vec<f64> = second
                        .iter()
                        .zip(&raw)
                        .map(|(v, r)| v - 1.0 / (1.0 + (-r).exp()))
                        .collect();
                    let leaf = |rows: &[usize]| newton(rows, &left, &|i| second[i], 1.0);
                    add(&mut cells, &left, 2, &leaf, &mut |i, d| raw[i] += d)?;
                }
            } else {
                let logs: Vec<f64> = counts.iter().map(|c| part(*c).ln()).collect();
                let mean = logs.iter().sum::<f64>() / classes as f64;
                let mut raw = Vec::with_capacity(n * classes);
                for _ in 0..n {
                    raw.extend(logs.iter().map(|l| l - mean));
                }
                for (k, l) in logs.iter().enumerate() {
                    start_row(&mut cells, l - mean, k + 1);
                }
                let factor = (classes - 1) as f64 / classes as f64;
                for _ in 0..boosting.trees {
                    // the residuals of every class from the scores at the start of the stage
                    let mut left = vec![0.0; n * classes];
                    for i in 0..n {
                        let scores = &raw[i * classes..(i + 1) * classes];
                        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let e: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                        let sum: f64 = e.iter().sum();
                        for k in 0..classes {
                            let is = if labels[i] as usize == k + 1 { 1.0 } else { 0.0 };
                            left[k * n + i] = is - e[k] / sum;
                        }
                    }
                    for k in 0..classes {
                        let of_class = &left[k * n..(k + 1) * n];
                        let is = |i: usize| if labels[i] as usize == k + 1 { 1.0 } else { 0.0 };
                        let leaf = |rows: &[usize]| newton(rows, of_class, &is, factor);
                        add(&mut cells, of_class, k + 1, &leaf, &mut |i, d| {
                            raw[i * classes + k] += d
                        })?;
                    }
                }
            }
        }
        other => return Err(text!("${loss} is not a loss of boosting", loss = other)),
    }
    if loss == "BlLogLoss" && y.contains(&0.0) {
        mark_leaves(&mut cells, width, 0.0, false);
    }
    Ok((width, cells))
}

/// One step of Newton on the log-loss for the rows of a leaf, as scikit-learn: the sum of the residuals, times `factor`,
/// over the sum of p (1 − p), p the probability that the residual was taken from; 0 where that sum is nothing.
fn newton(rows: &[usize], left: &[f64], is: &dyn Fn(usize) -> f64, factor: f64) -> Option<f64> {
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for i in rows {
        numerator += left[*i];
        let p = is(*i) - left[*i];
        denominator += p * (1.0 - p);
    }
    numerator *= factor;
    Some(if denominator.abs() > 1e-150 {
        numerator / denominator
    } else {
        0.0
    })
}

/// The share of each of `columns` columns in what the divisions of the trees of a table take from the impurity, as
/// scikit-learn's `feature_importances_`: for a forest the mean of the shares of its trees, for a boosting the share of
/// all its divisions together. Trees of one leaf have no share; with no division at all, every share is 0.
pub fn importance(tree: Rows<'_>, columns: usize) -> Result<Vec<f64>, Text> {
    if tree.count == 0 || tree.width < COLUMNS {
        return Err(text!(
            "a table of ${rows} rows and ${columns} columns is not a tree",
            rows = tree.count,
            columns = tree.width
        ));
    }
    let boosted = tree.row(0)[0] == 0.0;
    let mut shares: Vec<Vec<f64>> = Vec::new();
    let mut current: Option<f64> = None;
    for i in 0..tree.count {
        let row = tree.row(i);
        if boosted && row[0] == 0.0 {
            continue;
        }
        if current != Some(row[0]) {
            current = Some(row[0]);
            shares.push(vec![0.0; columns]);
        }
        if row[COLUMN] == 0.0 {
            continue;
        }
        let column = row[COLUMN];
        if column.fract() != 0.0 || column < 1.0 || column > columns as f64 {
            return Err(text!(
                "the row ${row} of the tree reads the column ${column}, of ${count}",
                row = i + 1,
                column,
                count = columns
            ));
        }
        if let Some(share) = shares.last_mut() {
            share[column as usize - 1] += row[VALUE];
        }
    }
    let normal = |v: &mut Vec<f64>| {
        let sum: f64 = v.iter().sum();
        if sum > 0.0 {
            v.iter_mut().for_each(|s| *s /= sum);
        }
    };
    let divided: Vec<Vec<f64>> = shares.into_iter().filter(|s| s.iter().any(|v| *v != 0.0)).collect();
    let mut out = vec![0.0; columns];
    for mut share in divided {
        if !boosted {
            normal(&mut share);
        }
        out.iter_mut().zip(&share).for_each(|(o, s)| *o += s);
    }
    normal(&mut out);
    Ok(out)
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
                // what the division takes from the impurity of the node, weighted by its rows
                row[VALUE] = n["split_score"].as_f64().ok_or_else(unread)?;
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
    if tree.row(0)[0] == 0.0 {
        return predict_boosted(tree, x, parts);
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
            out.push(largest(&sum) + written(tree));
        } else {
            out.extend(sum.iter().map(|s| s / roots.len() as f64));
        }
    }
    Ok(out)
}

/// What a boosted table says of the rows of `x`: the sum of its trees, for classes a score each, whose softmax is the
/// probability of each class and whose largest the class.
fn predict_boosted(tree: Rows<'_>, x: Rows<'_>, parts: bool) -> Result<Vec<f64>, Text> {
    if tree.width != COLUMNS + 1 {
        return Err(text!(
            "a boosted table has ${width} columns, not ${columns}",
            width = COLUMNS + 1,
            columns = tree.width
        ));
    }
    let starts = (0..tree.count).take_while(|i| tree.row(*i)[0] == 0.0).count();
    let numbers = starts == 1 && tree.row(0)[CLASS] == 0.0;
    for i in 0..starts {
        if !numbers && tree.row(i)[CLASS] != (i + 1) as f64 {
            return Err(text!(
                "the row ${row} of the start is of the class ${class}, not ${expected}",
                row = i + 1,
                class = tree.row(i)[CLASS],
                expected = i + 1
            ));
        }
    }
    if parts && numbers {
        return Err(text!("the tree gives numbers, not classes: it has no probabilities"));
    }
    let roots: Vec<usize> = (starts..tree.count)
        .filter(|i| *i == starts || tree.row(*i)[0] != tree.row(*i - 1)[0])
        .collect();
    let mut out = Vec::with_capacity(x.count * if parts { starts } else { 1 });
    for i in 0..x.count {
        let mut scores: Vec<f64> = (0..starts).map(|s| tree.row(s)[VALUE]).collect();
        for root in &roots {
            let leaf = tree.row(descend(tree.data, tree.width, *root, x.row(i))?);
            let class = if numbers { 1.0 } else { leaf[CLASS] };
            if class.fract() != 0.0 || class < 1.0 || class > starts as f64 {
                return Err(text!(
                    "a tree of the table adds to the class ${class}, of ${count}",
                    class,
                    count = starts
                ));
            }
            scores[class as usize - 1] += leaf[VALUE];
        }
        if numbers {
            out.push(scores[0]);
        } else if parts {
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let sum: f64 = e.iter().sum();
            out.extend(e.iter().map(|v| v / sum));
        } else {
            out.push(largest(&scores) + written(tree));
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
