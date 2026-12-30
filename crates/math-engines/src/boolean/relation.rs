//! A binary relation R ⊆ A × B as a boolean matrix: row `i` the subset of B related to aᵢ, packed in words.
//! The boolean semiring (∨, ∧) gives its product, the composition of relations; the numeric matrix product is
//! another operation and is not changed by this one.

use math_text::{Text, text};

use super::set::{Subset, Universe, WORD, same, tail, words, zeros};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Relation {
    rows: Universe,
    cols: Universe,
    /// Words of a row.
    stride: usize,
    words: Vec<u64>,
}

impl Relation {
    /// The bytes the words of a relation between sets of these sizes take, or `None` when they cannot be counted:
    /// what a caller compares with its budget before building one.
    pub fn bytes_for(rows: usize, cols: usize) -> Option<usize> {
        rows.checked_mul(words(cols))?.checked_mul(WORD / 8)
    }

    /// The empty relation.
    pub fn empty(rows: &Universe, cols: &Universe) -> Result<Self, Text> {
        let stride = words(cols.size());
        Ok(Self {
            words: zeros(rows.size().checked_mul(stride))?,
            rows: rows.clone(),
            cols: cols.clone(),
            stride,
        })
    }

    /// The identity on a set, the relation of equality.
    pub fn identity(set: &Universe) -> Result<Self, Text> {
        let mut r = Self::empty(set, set)?;
        for i in 0..set.size() {
            r.words[i * r.stride + i / WORD] |= 1u64 << (i % WORD);
        }
        Ok(r)
    }

    /// The pairs (i, j) of positions.
    pub fn of(rows: &Universe, cols: &Universe, pairs: impl IntoIterator<Item = (usize, usize)>) -> Result<Self, Text> {
        let mut r = Self::empty(rows, cols)?;
        for (i, j) in pairs {
            r.set(i, j, true)?;
        }
        Ok(r)
    }

    /// The matrix as booleans in row-major order.
    pub fn from_bools(rows: &Universe, cols: &Universe, bits: &[bool]) -> Result<Self, Text> {
        let n = rows.size().checked_mul(cols.size());
        if n != Some(bits.len()) {
            return Err(text!(
                "${given} truth values for a relation of ${rows} by ${cols}",
                given = bits.len(),
                rows = rows.size(),
                cols = cols.size()
            ));
        }
        let c = cols.size();
        Self::of(
            rows,
            cols,
            bits.iter()
                .enumerate()
                .filter(|(_, b)| **b)
                .map(|(k, _)| (k / c, k % c)),
        )
    }

    /// The words of the rows one after the other, checked.
    pub(crate) fn from_words(rows: &Universe, cols: &Universe, words: Vec<u64>) -> Result<Self, Text> {
        let stride = self::words(cols.size());
        if rows.size().checked_mul(stride) != Some(words.len()) {
            return Err(text!(
                "${given} words for a relation of ${rows} by ${cols}",
                given = words.len(),
                rows = rows.size(),
                cols = cols.size()
            ));
        }
        let mask = tail(cols.size());
        if stride > 0 && words.chunks(stride).any(|r| r[stride - 1] & !mask != 0) {
            return Err(text!("a relation with elements past the last member of its set"));
        }
        Ok(Self {
            rows: rows.clone(),
            cols: cols.clone(),
            stride,
            words,
        })
    }

    pub fn rows(&self) -> &Universe {
        &self.rows
    }

    pub fn cols(&self) -> &Universe {
        &self.cols
    }

    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    fn at(&self, i: usize, j: usize) -> Result<(usize, u64), Text> {
        if i >= self.rows.size() || j >= self.cols.size() {
            return Err(text!(
                "position (${i}, ${j}) outside a relation of ${rows} by ${cols}",
                i,
                j,
                rows = self.rows.size(),
                cols = self.cols.size()
            ));
        }
        Ok((i * self.stride + j / WORD, 1u64 << (j % WORD)))
    }

    /// (aᵢ, bⱼ) ∈ R.
    pub fn get(&self, i: usize, j: usize) -> Result<bool, Text> {
        let (w, b) = self.at(i, j)?;
        Ok(self.words[w] & b != 0)
    }

    pub fn set(&mut self, i: usize, j: usize, value: bool) -> Result<(), Text> {
        let (w, b) = self.at(i, j)?;
        if value {
            self.words[w] |= b;
        } else {
            self.words[w] &= !b;
        }
        Ok(())
    }

    fn row_words(&self, i: usize) -> &[u64] {
        &self.words[i * self.stride..(i + 1) * self.stride]
    }

    /// R(aᵢ) = {b | (aᵢ, b) ∈ R}.
    pub fn row(&self, i: usize) -> Result<Subset, Text> {
        if i >= self.rows.size() {
            return Err(text!(
                "row ${i} past the ${rows} rows of the relation",
                i,
                rows = self.rows.size()
            ));
        }
        Subset::from_words(&self.cols, self.row_words(i).to_vec())
    }

    fn zip(&self, o: &Self, f: impl Fn(u64, u64) -> u64) -> Result<Self, Text> {
        same(&self.rows, &o.rows)?;
        same(&self.cols, &o.cols)?;
        let words = self.words.iter().zip(&o.words).map(|(a, b)| f(*a, *b)).collect();
        Ok(Self {
            words,
            ..self.clone_shape()
        })
    }

    fn clone_shape(&self) -> Self {
        Self {
            rows: self.rows.clone(),
            cols: self.cols.clone(),
            stride: self.stride,
            words: Vec::new(),
        }
    }

    /// R ∪ S, element by element.
    pub fn union(&self, o: &Self) -> Result<Self, Text> {
        self.zip(o, |a, b| a | b)
    }

    /// R ∩ S, element by element: the Hadamard product of the boolean semiring.
    pub fn intersection(&self, o: &Self) -> Result<Self, Text> {
        self.zip(o, |a, b| a & b)
    }

    /// R ∖ S.
    pub fn difference(&self, o: &Self) -> Result<Self, Text> {
        self.zip(o, |a, b| a & !b)
    }

    /// Rᵀ ⊆ B × A.
    pub fn transpose(&self) -> Result<Self, Text> {
        let mut t = Self::empty(&self.cols, &self.rows)?;
        for i in 0..self.rows.size() {
            for j in Subset::from_words(&self.cols, self.row_words(i).to_vec())?.positions() {
                t.words[j * t.stride + i / WORD] |= 1u64 << (i % WORD);
            }
        }
        Ok(t)
    }

    /// (R ⊙ S)ᵢⱼ = ⋁ₖ Rᵢₖ ∧ Sₖⱼ: the composition of R ⊆ A × K and S ⊆ K × C. Each row of the result is the union of
    /// the rows of S its row of R selects, a word at a time.
    pub fn product(&self, o: &Self) -> Result<Self, Text> {
        same(&self.cols, &o.rows)?;
        let mut c = Self::empty(&self.rows, &o.cols)?;
        for i in 0..self.rows.size() {
            for k in Subset::from_words(&self.cols, self.row_words(i).to_vec())?.positions() {
                let (src, dst) = (k * o.stride, i * c.stride);
                for w in 0..c.stride {
                    c.words[dst + w] |= o.words[src + w];
                }
            }
        }
        Ok(c)
    }

    fn square(&self) -> Result<(), Text> {
        same(&self.rows, &self.cols).map_err(|_| {
            text!(
                "a relation of ${rows} by ${cols} between two sets is not a relation on one set",
                rows = self.rows.size(),
                cols = self.cols.size()
            )
        })
    }

    /// R⁺, the transitive closure, by Warshall's algorithm on packed rows: for each k, every row that reaches k
    /// takes the row of k.
    pub fn closure(&self) -> Result<Self, Text> {
        self.square()?;
        let mut r = self.clone();
        let (n, s) = (self.rows.size(), self.stride);
        let mut rk = vec![0u64; s];
        for k in 0..n {
            rk.copy_from_slice(&r.words[k * s..(k + 1) * s]);
            let (w, b) = (k / WORD, 1u64 << (k % WORD));
            for i in 0..n {
                if r.words[i * s + w] & b != 0 {
                    for (x, y) in r.words[i * s..(i + 1) * s].iter_mut().zip(&rk) {
                        *x |= y;
                    }
                }
            }
        }
        Ok(r)
    }

    /// R* = I ∪ R⁺, the reflexive and transitive closure.
    pub fn star(&self) -> Result<Self, Text> {
        self.closure()?.union(&Self::identity(&self.rows)?)
    }

    /// The members reachable from `from` in zero or more steps, by frontiers of a breadth-first search.
    pub fn reach(&self, from: &Subset) -> Result<Subset, Text> {
        self.square()?;
        same(&self.rows, from.universe())?;
        let mut seen = from.clone();
        let mut frontier = from.clone();
        while frontier.any() {
            let mut next = Subset::empty(&self.cols)?;
            for v in frontier.positions() {
                next = next.union(&Subset::from_words(&self.cols, self.row_words(v).to_vec())?)?;
            }
            frontier = next.difference(&seen)?;
            seen = seen.union(&frontier)?;
        }
        Ok(seen)
    }

    /// |R|, the number of related pairs.
    pub fn cardinality(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn to_bools(&self) -> Vec<bool> {
        let (r, c) = (self.rows.size(), self.cols.size());
        let mut out = vec![false; r * c];
        for i in 0..r {
            for j in 0..c {
                out[i * c + j] = self.words[i * self.stride + j / WORD] & (1u64 << (j % WORD)) != 0;
            }
        }
        out
    }
}
