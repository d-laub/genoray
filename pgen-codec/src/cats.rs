//! One record's genotype categories (0 hom-ref, 1 het, 2 hom-alt, 3 missing), sparse or dense.
use crate::genovec::Genovec;

pub enum Cats {
    /// Every sample is `base` except `ids` (strictly ascending), whose categories are `cats[i] != base`.
    Sparse {
        n: u32,
        base: u8,
        ids: Vec<u32>,
        cats: Vec<u8>,
    },
    Dense(Genovec),
}

impl Cats {
    pub fn n(&self) -> u32 {
        match self {
            Cats::Sparse { n, .. } => *n,
            Cats::Dense(g) => g.n(),
        }
    }

    pub fn get(&self, s: u32) -> u8 {
        match self {
            Cats::Sparse {
                base, ids, cats, ..
            } => match ids.binary_search(&s) {
                Ok(i) => cats[i],
                Err(_) => *base,
            },
            Cats::Dense(g) => g.get(s),
        }
    }

    pub fn count(&self, cat: u8) -> u32 {
        match self {
            Cats::Sparse { n, base, ids, cats } => {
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
            Cats::Sparse { n, base, ids, cats } => {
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
            Cats::Sparse { n, base, ids, cats } => {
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
            Cats::Sparse { n, base, ids, cats } => {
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
        Cats::Sparse {
            n: 10,
            base: 2,
            ids: vec![1, 4],
            cats: vec![0, 3],
        }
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
        let sp = Cats::Sparse {
            n: 6,
            base: 0,
            ids: vec![2, 5],
            cats: vec![1, 3],
        };
        let mut v = vec![];
        sp.for_each_nonref(|s, c| v.push((s, c)));
        assert_eq!(v, [(2, 1), (5, 3)]);
        assert_eq!(sp.count(0), 4);
        assert_eq!(sp.to_genovec().get(5), 3);
    }
}
