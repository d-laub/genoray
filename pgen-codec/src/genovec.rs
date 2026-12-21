//! 2-bit category vectors, 32 per `u64`, little-endian (sample `i` at bits `2*(i%32)` of word `i/32`).
//!
//! Invariant: all lanes at or beyond `n` are zero.
use crate::{PgenError, Result};

/// Low bit of every 2-bit lane.
const LO: u64 = 0x5555_5555_5555_5555;

/// Spreads bit `i` of `x` to bit `2i` of the result.
fn spread(x: u32) -> u64 {
    let mut x = u64::from(x);
    x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & LO
}

pub struct Genovec {
    words: Vec<u64>,
    n: u32,
}

impl Genovec {
    fn n_words(n: u32) -> usize {
        (n as usize).div_ceil(32)
    }

    /// Mask of the valid bits of word `i`.
    fn valid_bits(&self, i: usize) -> u64 {
        if i + 1 < self.words.len() {
            return !0;
        }
        match 2 * (self.n as usize - 32 * i) {
            64 => !0,
            used => (1u64 << used) - 1,
        }
    }

    fn clean_tail(&mut self) {
        if let Some(last) = self.words.len().checked_sub(1) {
            self.words[last] &= self.valid_bits(last);
        }
    }

    pub fn new_filled(n: u32, cat: u8) -> Self {
        debug_assert!(cat < 4);
        let mut g = Self {
            words: vec![u64::from(cat & 3) * LO; Self::n_words(n)],
            n,
        };
        g.clean_tail();
        g
    }

    /// `bytes` is the spec's LE byte packing: `ceil(n/4)` bytes with zero padding bits.
    pub fn from_packed(bytes: &[u8], n: u32) -> Result<Self> {
        let mut g = Self {
            words: Vec::new(),
            n: 0,
        };
        g.refill_from_packed(bytes, n)?;
        Ok(g)
    }

    /// Like [`Genovec::from_packed`] but reuses this vector's word buffer. On error the
    /// contents are unspecified (but valid) and `n` is unchanged-or-zero.
    pub fn refill_from_packed(&mut self, bytes: &[u8], n: u32) -> Result<()> {
        self.words.clear();
        self.n = 0;
        if bytes.len() != (n as usize).div_ceil(4) {
            return Err(PgenError::Invalid {
                what: "genotype vector",
                detail: format!("{} bytes for {n} samples", bytes.len()),
            });
        }
        let mut chunks = bytes.chunks_exact(8);
        self.words.extend(
            chunks
                .by_ref()
                .map(|c| u64::from_le_bytes(c.try_into().expect("chunk of 8"))),
        );
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut w = [0u8; 8];
            w[..rem.len()].copy_from_slice(rem);
            self.words.push(u64::from_le_bytes(w));
        }
        self.n = n;
        if let Some(last) = self.words.len().checked_sub(1)
            && self.words[last] & !self.valid_bits(last) != 0
        {
            self.words.clear();
            self.n = 0;
            return Err(PgenError::Invalid {
                what: "genotype vector",
                detail: "nonzero padding bits".into(),
            });
        }
        Ok(())
    }

    pub fn n(&self) -> u32 {
        self.n
    }

    /// Becomes a copy of `o`, reusing this vector's buffer.
    pub(crate) fn copy_from(&mut self, o: &Genovec) {
        self.words.clear();
        self.words.extend_from_slice(&o.words);
        self.n = o.n;
    }

    /// 1-bit representation (spec 2.3.3): sample `i` is `hi` where bit `i` of `bits` is set,
    /// else `lo`. `bits` holds `ceil(n/8)` bytes whose unused tail bits are zero.
    pub(crate) fn fill_one_bit(&mut self, n: u32, bits: &[u8], lo: u8, hi: u8) {
        let (flo, fhi) = (LO * u64::from(lo & 3), LO * u64::from(hi & 3));
        self.words.clear();
        self.n = n;
        let spread_word = |x: u32| {
            let m = spread(x) * 3;
            (flo & !m) | (fhi & m)
        };
        let mut chunks = bits.chunks_exact(4);
        self.words.extend(
            chunks
                .by_ref()
                .map(|c| spread_word(u32::from_le_bytes(c.try_into().expect("chunk of 4")))),
        );
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut w = [0u8; 4];
            w[..rem.len()].copy_from_slice(rem);
            self.words.push(spread_word(u32::from_le_bytes(w)));
        }
        self.clean_tail();
    }

    pub fn get(&self, s: u32) -> u8 {
        debug_assert!(s < self.n);
        ((self.words[(s / 32) as usize] >> (2 * (s % 32))) & 3) as u8
    }

    pub fn set(&mut self, s: u32, c: u8) {
        debug_assert!(s < self.n && c < 4);
        let sh = 2 * (s % 32);
        let w = &mut self.words[(s / 32) as usize];
        *w = (*w & !(3u64 << sh)) | (u64::from(c) << sh);
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Number of samples in category `cat`.
    pub fn count(&self, cat: u8) -> u32 {
        let pat = u64::from(cat & 3) * LO;
        self.words
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let x = w ^ pat;
                let differs = (x | (x >> 1)) & LO;
                (!differs & LO & self.valid_bits(i)).count_ones()
            })
            .sum()
    }

    /// Swaps categories 0 and 2 (hom-ref ↔ hom-alt) in every lane.
    pub fn swap_0_2(&mut self) {
        for w in &mut self.words {
            // Category bit 1 flips exactly where bit 0 is clear (00↔10, 01 and 11 fixed).
            *w ^= (!*w & LO) << 1;
        }
        self.clean_tail();
    }

    /// Calls `f(sample, category)` ascending for every sample whose category is not `base`.
    pub fn for_each_not(&self, base: u8, f: impl FnMut(u32, u8)) {
        self.each_lane(base, false, f);
    }

    /// Calls `f(sample, cat)` ascending for every sample whose category is `cat`.
    pub fn for_each_eq(&self, cat: u8, mut f: impl FnMut(u32)) {
        self.each_lane(cat, true, |s, _| f(s));
    }

    fn each_lane(&self, cat: u8, equal: bool, mut f: impl FnMut(u32, u8)) {
        let pat = u64::from(cat & 3) * LO;
        for (i, &w) in self.words.iter().enumerate() {
            let x = w ^ pat;
            let differs = (x | (x >> 1)) & LO;
            let mut m = if equal { !differs } else { differs } & LO & self.valid_bits(i);
            while m != 0 {
                let tz = m.trailing_zeros();
                f((i as u32) * 32 + tz / 2, ((w >> tz) & 3) as u8);
                m &= m - 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn for_each_not_n70() {
        let mut g = Genovec::new_filled(70, 0);
        g.set(3, 1);
        g.set(32, 2);
        g.set(69, 3);
        let mut seen = vec![];
        g.for_each_not(0, |s, c| seen.push((s, c)));
        assert_eq!(seen, [(3, 1), (32, 2), (69, 3)]);
        // Non-zero base: tail lanes must not leak.
        let mut g = Genovec::new_filled(70, 2);
        g.set(0, 0);
        g.set(69, 1);
        let mut seen = vec![];
        g.for_each_not(2, |s, c| seen.push((s, c)));
        assert_eq!(seen, [(0, 0), (69, 1)]);
    }

    #[test]
    fn from_packed_rejects_nonzero_tail() {
        // n=5 → 2 bytes, 10 bits used.
        assert!(Genovec::from_packed(&[0xff, 0x03], 5).is_ok());
        assert!(matches!(
            Genovec::from_packed(&[0xff, 0x07], 5),
            Err(PgenError::Invalid { .. })
        ));
        assert!(matches!(
            Genovec::from_packed(&[0xff], 5),
            Err(PgenError::Invalid { .. })
        ));
        assert!(matches!(
            Genovec::from_packed(&[0xff, 0, 0], 5),
            Err(PgenError::Invalid { .. })
        ));
        assert_eq!(Genovec::from_packed(&[], 0).unwrap().n(), 0);
    }

    #[test]
    fn refill_reuses_and_validates() {
        let mut g = Genovec::from_packed(&[0xff; 20], 80).unwrap();
        let cap = g.words.capacity();
        g.refill_from_packed(&[0b10, 0b01], 6).unwrap();
        assert_eq!((g.n(), g.words().len()), (6, 1));
        assert_eq!((g.get(0), g.get(1), g.get(4)), (2, 0, 1));
        assert_eq!(g.words.capacity(), cap);
        assert!(g.refill_from_packed(&[0xff, 0x0f], 5).is_err());
        assert!(g.refill_from_packed(&[0xff], 5).is_err());
        g.refill_from_packed(&[0xff; 9], 36).unwrap();
        assert_eq!(g.count(3), 36);
        g.refill_from_packed(&[], 0).unwrap();
        assert_eq!(g.n(), 0);
    }

    #[test]
    fn layout_is_le_bytes() {
        let mut bytes = vec![0u8; 9]; // n = 33 → 9 bytes
        bytes[0] = 0b1110_0100; // samples 0..4 = 0,1,2,3
        bytes[8] = 0b10; // sample 32 = 2
        let g = Genovec::from_packed(&bytes, 33).unwrap();
        assert_eq!((0..4).map(|s| g.get(s)).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(g.get(32), 2);
        assert_eq!(g.words().len(), 2);
        assert_eq!(g.words()[0] & 0xff, 0b1110_0100);
        assert_eq!(g.words()[1], 0b10);
    }

    #[test]
    fn count_and_swap() {
        let n = 70;
        let mut g = Genovec::new_filled(n, 0);
        let mut want = vec![0u8; n as usize];
        for s in (0..n).step_by(3) {
            let c = (s % 4) as u8;
            g.set(s, c);
            want[s as usize] = c;
        }
        for c in 0..4u8 {
            assert_eq!(
                g.count(c),
                want.iter().filter(|&&x| x == c).count() as u32,
                "cat {c}"
            );
        }
        g.swap_0_2();
        for s in 0..n {
            let w = match want[s as usize] {
                0 => 2,
                2 => 0,
                x => x,
            };
            assert_eq!(g.get(s), w);
        }
        // Tail stays clean after swap.
        assert_eq!(g.count(0) + g.count(1) + g.count(2) + g.count(3), n);
    }

    #[test]
    fn new_filled_counts() {
        for n in [0u32, 1, 31, 32, 33, 64, 70] {
            for c in 0..4u8 {
                let g = Genovec::new_filled(n, c);
                assert_eq!(g.count(c), n);
                assert_eq!(g.count((c + 1) % 4), 0);
            }
        }
    }
}
