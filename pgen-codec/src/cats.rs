//! One record's genotype categories (0 hom-ref, 1 het, 2 hom-alt, 3 missing), sparse or dense.
use crate::{PgenError, Result, genovec::Genovec};

pub enum Cats {
    /// Every sample is `base` except the listed ones; see [`SparseCats`].
    Sparse(SparseCats),
    Dense(Genovec),
}

/// Sparse genotype categories: every sample is `base` except `ids` (strictly ascending, all
/// `< n`), whose categories are `cats[i] != base`.
///
/// The fields are private so the invariants cannot be broken from outside the crate:
/// [`SparseCats::new`] validates, and the in-crate decoders use [`SparseCats::from_parts`]
/// after validating while parsing.
pub struct SparseCats {
    n: u32,
    base: u8,
    ids: Vec<u32>,
    cats: Vec<u8>,
}

impl SparseCats {
    /// Checked constructor: `base < 4`, `ids.len() == cats.len()`, `ids` strictly ascending and
    /// `< n`, every `cats[i] < 4` and `!= base`.
    pub fn new(n: u32, base: u8, ids: Vec<u32>, cats: Vec<u8>) -> Result<Self> {
        let bad = |detail: String| PgenError::Invalid {
            what: "sparse categories",
            detail,
        };
        if base > 3 {
            return Err(bad(format!("base {base} > 3")));
        }
        if ids.len() != cats.len() {
            return Err(bad(format!(
                "{} ids but {} categories",
                ids.len(),
                cats.len()
            )));
        }
        if let Some(&last) = ids.last()
            && last >= n
        {
            return Err(bad(format!("sample id {last} >= N={n}")));
        }
        if !ids.windows(2).all(|w| w[0] < w[1]) {
            return Err(bad("sample ids not strictly increasing".into()));
        }
        if let Some(&c) = cats.iter().find(|&&c| c > 3 || c == base) {
            return Err(bad(format!("category {c} is invalid or equals the base")));
        }
        Ok(Self { n, base, ids, cats })
    }

    /// For decoders that have already validated the invariants of [`SparseCats::new`] while
    /// parsing; re-checked in debug builds.
    #[inline]
    pub(crate) fn from_parts(n: u32, base: u8, ids: Vec<u32>, cats: Vec<u8>) -> Self {
        debug_assert!(
            Self::new(n, base, ids.clone(), cats.clone()).is_ok(),
            "decoder produced invalid sparse categories"
        );
        Self { n, base, ids, cats }
    }

    pub fn n(&self) -> u32 {
        self.n
    }

    pub fn base(&self) -> u8 {
        self.base
    }

    /// Samples that differ from `base`, strictly ascending.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Categories of [`Self::ids`], parallel and never equal to `base`.
    pub fn cats(&self) -> &[u8] {
        &self.cats
    }

    /// Consumes the categories, returning the (non-empty) buffers for reuse.
    pub(crate) fn into_bufs(self) -> (Vec<u32>, Vec<u8>) {
        (self.ids, self.cats)
    }

    /// Empties the buffers (keeping capacity) and returns them for reuse.
    #[inline]
    pub(crate) fn take_bufs(&mut self) -> (Vec<u32>, Vec<u8>) {
        let (mut i, mut c) = (
            std::mem::take(&mut self.ids),
            std::mem::take(&mut self.cats),
        );
        i.clear();
        c.clear();
        (i, c)
    }
}

/// See [`Cats::ascending`].
pub struct AscCats<'a> {
    cats: &'a Cats,
    j: usize,
}

impl AscCats<'_> {
    /// Category of `s`; successive calls must pass non-decreasing `s`.
    #[inline]
    pub fn get(&mut self, s: u32) -> u8 {
        match self.cats {
            Cats::Sparse(sp) => {
                while self.j < sp.ids.len() && sp.ids[self.j] < s {
                    self.j += 1;
                }
                if self.j < sp.ids.len() && sp.ids[self.j] == s {
                    sp.cats[self.j]
                } else {
                    sp.base
                }
            }
            Cats::Dense(g) => g.get(s),
        }
    }
}

impl Cats {
    pub fn n(&self) -> u32 {
        match self {
            Cats::Sparse(sp) => sp.n,
            Cats::Dense(g) => g.n(),
        }
    }

    pub fn get(&self, s: u32) -> u8 {
        match self {
            Cats::Sparse(SparseCats {
                base, ids, cats, ..
            }) => match ids.binary_search(&s) {
                Ok(i) => cats[i],
                Err(_) => *base,
            },
            Cats::Dense(g) => g.get(s),
        }
    }

    /// Cursor for [`AscCats::get`] over ascending sample ids: O(1) amortised instead of a
    /// binary search per lookup.
    pub fn ascending(&self) -> AscCats<'_> {
        AscCats { cats: self, j: 0 }
    }

    pub fn count(&self, cat: u8) -> u32 {
        match self {
            Cats::Sparse(SparseCats { n, base, ids, cats }) => {
                if cat == *base {
                    n - ids.len() as u32
                } else {
                    cats.iter().filter(|&&c| c == cat).count() as u32
                }
            }
            Cats::Dense(g) => g.count(cat),
        }
    }

    /// Replaces `out` with the samples in category `cat`, ascending.
    pub fn samples_in(&self, cat: u8, out: &mut Vec<u32>) {
        out.clear();
        match self {
            Cats::Sparse(SparseCats { n, base, ids, cats }) => {
                if cat == *base {
                    let mut next = 0u32;
                    for &id in ids {
                        out.extend(next..id);
                        next = id + 1;
                    }
                    out.extend(next..*n);
                } else {
                    out.extend(
                        ids.iter()
                            .zip(cats)
                            .filter(|&(_, &c)| c == cat)
                            .map(|(&i, _)| i),
                    );
                }
            }
            Cats::Dense(g) => g.for_each_eq(cat, |s| out.push(s)),
        }
    }

    /// Calls `f(sample, category)` ascending for every sample with category ≠ 0.
    pub fn for_each_nonref(&self, mut f: impl FnMut(u32, u8)) {
        match self {
            Cats::Sparse(SparseCats { n, base, ids, cats }) => {
                if *base == 0 {
                    ids.iter().zip(cats).for_each(|(&i, &c)| f(i, c));
                } else {
                    let mut next = 0u32;
                    for (&id, &c) in ids.iter().zip(cats) {
                        (next..id).for_each(|s| f(s, *base));
                        if c != 0 {
                            f(id, c);
                        }
                        next = id + 1;
                    }
                    (next..*n).for_each(|s| f(s, *base));
                }
            }
            Cats::Dense(g) => g.for_each_not(0, f),
        }
    }

    pub fn to_genovec(&self) -> Genovec {
        match self {
            Cats::Sparse(SparseCats { n, base, ids, cats }) => {
                let mut g = Genovec::new_filled(*n, *base);
                ids.iter().zip(cats).for_each(|(&i, &c)| g.set(i, c));
                g
            }
            Cats::Dense(g) => Genovec::from_packed(&words_to_bytes(g), g.n())
                .expect("a valid Genovec round-trips"),
        }
    }
}

fn words_to_bytes(g: &Genovec) -> Vec<u8> {
    let mut b: Vec<u8> = g.words().iter().flat_map(|w| w.to_le_bytes()).collect();
    b.truncate((g.n() as usize).div_ceil(4));
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sparse() -> Cats {
        // n=10, base 2, samples 1 and 4 differ.
        Cats::Sparse(SparseCats::new(10, 2, vec![1, 4], vec![0, 3]).unwrap())
    }

    fn dense_of(c: &Cats) -> Cats {
        Cats::Dense(c.to_genovec())
    }

    #[test]
    fn sparse_and_dense_agree() {
        let sp = sparse();
        let de = dense_of(&sp);
        assert_eq!(sp.n(), 10);
        for s in 0..10 {
            assert_eq!(sp.get(s), de.get(s), "sample {s}");
        }
        assert_eq!(sp.get(1), 0);
        assert_eq!(sp.get(4), 3);
        assert_eq!(sp.get(0), 2);
        for c in 0..4 {
            assert_eq!(sp.count(c), de.count(c), "cat {c}");
            let (mut a, mut b) = (vec![9], vec![]);
            sp.samples_in(c, &mut a);
            de.samples_in(c, &mut b);
            assert_eq!(a, b, "samples_in {c}");
        }
        assert_eq!(sp.count(2), 8);
        let (mut a, mut b) = (vec![], vec![]);
        sp.for_each_nonref(|s, c| a.push((s, c)));
        de.for_each_nonref(|s, c| b.push((s, c)));
        assert_eq!(a, b);
        assert_eq!(a.len(), 9);
        assert_eq!(a[0], (0, 2));
        assert_eq!(a[1], (2, 2));
    }

    #[test]
    fn sparse_base_zero() {
        let sp = Cats::Sparse(SparseCats::new(6, 0, vec![2, 5], vec![1, 3]).unwrap());
        let mut v = vec![];
        sp.for_each_nonref(|s, c| v.push((s, c)));
        assert_eq!(v, [(2, 1), (5, 3)]);
        assert_eq!(sp.count(0), 4);
        assert_eq!(sp.to_genovec().get(5), 3);
    }

    #[test]
    fn checked_constructor_rejects_invalid_parts() {
        let ok = |n, base, ids: &[u32], cats: &[u8]| {
            SparseCats::new(n, base, ids.to_vec(), cats.to_vec()).is_ok()
        };
        assert!(ok(4, 0, &[0, 3], &[1, 2]));
        assert!(ok(0, 0, &[], &[]));
        assert!(!ok(4, 0, &[4], &[1]), "id == n");
        assert!(!ok(4, 0, &[1000], &[1]), "id >> n");
        assert!(!ok(4, 0, &[2, 1], &[1, 1]), "descending");
        assert!(!ok(4, 0, &[1, 1], &[1, 1]), "duplicate");
        assert!(!ok(4, 0, &[1], &[]), "length mismatch");
        assert!(!ok(4, 0, &[1], &[0]), "category == base");
        assert!(!ok(4, 0, &[1], &[4]), "category > 3");
        assert!(!ok(4, 4, &[], &[]), "base > 3");
        let sp = SparseCats::new(4, 1, vec![2], vec![3]).unwrap();
        assert_eq!(
            (sp.n(), sp.base(), sp.ids(), sp.cats()),
            (4, 1, &[2][..], &[3][..])
        );
    }
}
