//! A finite set and its subsets: each subset a characteristic function χ : U → 𝔹, 64 elements to a word.

use std::collections::HashSet;

use math_text::{Text, text};
use sha2::{Digest, Sha256};

/// Elements in a word of the kernel. The persistent layout is in bytes (docs/BooleanBufferContract.md).
pub(crate) const WORD: usize = 64;

/// Words of a row of `bits` elements.
pub(crate) fn words(bits: usize) -> usize {
    bits.div_ceil(WORD)
}

/// The bits that a row of `bits` elements uses in its last word.
pub(crate) fn tail(bits: usize) -> u64 {
    match bits % WORD {
        0 => u64::MAX,
        r => (1u64 << r) - 1,
    }
}

/// `n` zero words, refused before any allocation when `n` cannot be counted or reserved.
pub(crate) fn zeros(n: Option<usize>) -> Result<Vec<u64>, Text> {
    let n = n.ok_or_else(|| text!("a boolean array too large to count its elements"))?;
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| text!("no memory for a boolean array of ${words} words", words = n))?;
    v.resize(n, 0);
    Ok(v)
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 of the members' ids in their order, joined by a line feed: the identity of a set (the contract's
/// `memberDigest`, without its `sha256:` prefix).
pub fn member_digest<S: AsRef<str>>(members: &[S]) -> [u8; 32] {
    let mut h = Sha256::new();
    for (i, m) in members.iter().enumerate() {
        if i > 0 {
            h.update(b"\n");
        }
        h.update(m.as_ref().as_bytes());
    }
    let mut d = [0u8; 32];
    d.copy_from_slice(&h.finalize());
    d
}

/// The finite set that subsets are drawn from: its size, and the identity of its members in their order when they
/// have ids. Two universes are the same only when both have the same members in the same order, or when neither has
/// ids and both have the same size (the positions 0 … n − 1). Equal sizes are never enough otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Universe {
    size: usize,
    digest: Option<[u8; 32]>,
}

impl Universe {
    /// The set of these members, in this order; a member written twice is refused.
    pub fn of<S: AsRef<str>>(members: &[S]) -> Result<Self, Text> {
        let mut seen = HashSet::with_capacity(members.len());
        for m in members {
            if !seen.insert(m.as_ref()) {
                return Err(text!(
                    "${member} is twice among the members of a set",
                    member = m.as_ref()
                ));
            }
        }
        Ok(Self {
            size: members.len(),
            digest: Some(member_digest(members)),
        })
    }

    /// The positions 0 … size − 1, without member ids.
    pub fn indices(size: usize) -> Self {
        Self { size, digest: None }
    }

    pub(crate) fn with_digest(size: usize, digest: Option<[u8; 32]>) -> Self {
        Self { size, digest }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// `sha256:` and the hex digest of the members, when they have ids.
    pub fn member_digest(&self) -> Option<String> {
        self.digest.map(|d| format!("sha256:{}", hex(&d)))
    }

    pub(crate) fn digest(&self) -> Option<[u8; 32]> {
        self.digest
    }
}

/// Refuses two operands drawn from different sets.
pub(crate) fn same(a: &Universe, b: &Universe) -> Result<(), Text> {
    if a == b {
        return Ok(());
    }
    Err(text!(
        "a subset of a set of ${left} members and one of another set of ${right} members: they combine only when \
         drawn from the same set, with the same members in the same order",
        left = a.size,
        right = b.size
    ))
}

/// A subset S ⊆ U, as its characteristic function: bit `i` of the words is χ(uᵢ). The bits after the last element
/// are always zero, so a complement never creates elements outside U.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subset {
    universe: Universe,
    words: Vec<u64>,
}

impl Subset {
    /// ∅ ⊆ U.
    pub fn empty(universe: &Universe) -> Result<Self, Text> {
        Ok(Self {
            words: zeros(Some(words(universe.size)))?,
            universe: universe.clone(),
        })
    }

    /// U itself.
    pub fn full(universe: &Universe) -> Result<Self, Text> {
        Ok(Self::empty(universe)?.complement())
    }

    /// The members at these positions.
    pub fn of(universe: &Universe, positions: impl IntoIterator<Item = usize>) -> Result<Self, Text> {
        let mut s = Self::empty(universe)?;
        for i in positions {
            s.insert(i)?;
        }
        Ok(s)
    }

    /// χ as booleans, one for each member in order.
    pub fn from_bools(universe: &Universe, bits: &[bool]) -> Result<Self, Text> {
        if bits.len() != universe.size {
            return Err(text!(
                "${given} truth values for a set of ${size} members",
                given = bits.len(),
                size = universe.size
            ));
        }
        Self::of(universe, bits.iter().enumerate().filter(|(_, b)| **b).map(|(i, _)| i))
    }

    /// The words of χ, checked: as many as the set needs, no bit after its last member.
    pub(crate) fn from_words(universe: &Universe, words: Vec<u64>) -> Result<Self, Text> {
        if words.len() != self::words(universe.size) {
            return Err(text!(
                "${given} words for a set of ${size} members",
                given = words.len(),
                size = universe.size
            ));
        }
        if let Some(last) = words.last()
            && last & !tail(universe.size) != 0
        {
            return Err(text!("a subset with elements past the last member of its set"));
        }
        Ok(Self {
            universe: universe.clone(),
            words,
        })
    }

    pub fn universe(&self) -> &Universe {
        &self.universe
    }

    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    fn position(&self, i: usize) -> Result<(usize, u64), Text> {
        if i >= self.universe.size {
            return Err(text!(
                "position ${position} past the ${size} members of the set",
                position = i,
                size = self.universe.size
            ));
        }
        Ok((i / WORD, 1u64 << (i % WORD)))
    }

    /// uᵢ ∈ S.
    pub fn contains(&self, i: usize) -> Result<bool, Text> {
        let (w, b) = self.position(i)?;
        Ok(self.words[w] & b != 0)
    }

    pub fn insert(&mut self, i: usize) -> Result<(), Text> {
        let (w, b) = self.position(i)?;
        self.words[w] |= b;
        Ok(())
    }

    pub fn remove(&mut self, i: usize) -> Result<(), Text> {
        let (w, b) = self.position(i)?;
        self.words[w] &= !b;
        Ok(())
    }

    fn zip(&self, o: &Self, f: impl Fn(u64, u64) -> u64) -> Result<Self, Text> {
        same(&self.universe, &o.universe)?;
        let words = self.words.iter().zip(&o.words).map(|(a, b)| f(*a, *b)).collect();
        Ok(Self {
            universe: self.universe.clone(),
            words,
        })
    }

    fn zip_in(&mut self, o: &Self, f: impl Fn(&mut u64, u64)) -> Result<(), Text> {
        same(&self.universe, &o.universe)?;
        self.words.iter_mut().zip(&o.words).for_each(|(a, b)| f(a, *b));
        Ok(())
    }

    /// S ← S ∪ T, without a new subset.
    pub fn union_with(&mut self, o: &Self) -> Result<(), Text> {
        self.zip_in(o, |a, b| *a |= b)
    }

    /// S ← S ∩ T.
    pub fn intersect_with(&mut self, o: &Self) -> Result<(), Text> {
        self.zip_in(o, |a, b| *a &= b)
    }

    /// S ← S ∖ T.
    pub fn difference_with(&mut self, o: &Self) -> Result<(), Text> {
        self.zip_in(o, |a, b| *a &= !b)
    }

    /// S ← S △ T.
    pub fn symmetric_difference_with(&mut self, o: &Self) -> Result<(), Text> {
        self.zip_in(o, |a, b| *a ^= b)
    }

    /// S ∪ T.
    pub fn union(&self, o: &Self) -> Result<Self, Text> {
        self.zip(o, |a, b| a | b)
    }

    /// S ∩ T.
    pub fn intersection(&self, o: &Self) -> Result<Self, Text> {
        self.zip(o, |a, b| a & b)
    }

    /// S ∖ T.
    pub fn difference(&self, o: &Self) -> Result<Self, Text> {
        self.zip(o, |a, b| a & !b)
    }

    /// S △ T.
    pub fn symmetric_difference(&self, o: &Self) -> Result<Self, Text> {
        self.zip(o, |a, b| a ^ b)
    }

    /// U ∖ S, the bits after the last member kept zero.
    pub fn complement(&self) -> Self {
        let mut words: Vec<u64> = self.words.iter().map(|w| !w).collect();
        if let Some(last) = words.last_mut() {
            *last &= tail(self.universe.size);
        }
        Self {
            universe: self.universe.clone(),
            words,
        }
    }

    /// S ⊆ T.
    pub fn is_subset(&self, o: &Self) -> Result<bool, Text> {
        same(&self.universe, &o.universe)?;
        Ok(self.words.iter().zip(&o.words).all(|(a, b)| a & !b == 0))
    }

    /// S ∩ T = ∅.
    pub fn is_disjoint(&self, o: &Self) -> Result<bool, Text> {
        same(&self.universe, &o.universe)?;
        Ok(self.words.iter().zip(&o.words).all(|(a, b)| a & b == 0))
    }

    /// |S|.
    pub fn cardinality(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// ∃ u ∈ U: χ(u), false on ∅.
    pub fn any(&self) -> bool {
        self.words.iter().any(|w| *w != 0)
    }

    /// ∀ u ∈ U: χ(u), true on an empty U.
    pub fn all(&self) -> bool {
        self.cardinality() == self.universe.size
    }

    /// ∃! u ∈ U: χ(u).
    pub fn exactly_one(&self) -> bool {
        let mut seen = 0u32;
        for w in &self.words {
            seen += w.count_ones();
            if seen > 1 {
                return false;
            }
        }
        seen == 1
    }

    /// The positions of the members of S, in order.
    pub fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(w, word)| {
            let mut bits = *word;
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(w * WORD + b)
            })
        })
    }

    pub fn to_bools(&self) -> Vec<bool> {
        let mut out = vec![false; self.universe.size];
        for i in self.positions() {
            out[i] = true;
        }
        out
    }
}
