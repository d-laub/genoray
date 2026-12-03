//! Fixed-width frame-of-reference (FOR) bit-packing for SVAR3 chunk columns.
//!
//! Values are stored as `v - base` in `width` bits each, LSB-first, packed
//! contiguously into little-endian u64 words. A value may straddle two words.
//! No varints, no zstd: every element is addressable in O(1) (GPU-decodable).
//!
//! Serialized layout (little-endian, total a multiple of 8 bytes):
//! `base u32, width u8, pad[3], len u32, pad[4]`, then `ceil(len*width/64)` words.

const HEADER: usize = 16;

/// An owned FOR-packed column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Packed {
    pub base: u32,
    pub width: u8,
    pub len: u32,
    pub words: Vec<u64>,
}

/// Zero-copy view over a serialized packed column. Words are read from the
/// byte slice with `from_le_bytes`, so no alignment of `bytes` is required.
#[derive(Debug, Clone, Copy)]
pub struct PackedView<'a> {
    base: u32,
    width: u8,
    pub len: u32,
    words: &'a [u8],
}

#[inline]
fn n_words(len: u32, width: u8) -> usize {
    (len as usize * width as usize).div_ceil(64)
}

/// Pack `values` with base = min and width = bits(max - min) (0 allowed).
pub fn pack_for(values: &[u32]) -> Packed {
    let len = values.len() as u32;
    let (Some(&min), Some(&max)) = (values.iter().min(), values.iter().max()) else {
        return Packed {
            base: 0,
            width: 0,
            len: 0,
            words: Vec::new(),
        };
    };
    let width = (32 - (max - min).leading_zeros()) as u8;
    let mut words = vec![0u64; n_words(len, width)];
    if width > 0 {
        for (i, &v) in values.iter().enumerate() {
            let d = (v - min) as u64;
            let bit = i * width as usize;
            let (w, off) = (bit >> 6, bit & 63);
            words[w] |= d << off;
            if off + width as usize > 64 {
                words[w + 1] |= d >> (64 - off);
            }
        }
    }
    Packed {
        base: min,
        width,
        len,
        words,
    }
}

impl<'a> PackedView<'a> {
    #[inline(always)]
    fn word(&self, w: usize) -> u64 {
        u64::from_le_bytes(self.words[w * 8..w * 8 + 8].try_into().unwrap())
    }

    /// Element `i` (must be `< len`).
    #[inline]
    pub fn get(&self, i: u32) -> u32 {
        debug_assert!(i < self.len);
        if self.width == 0 {
            return self.base;
        }
        let width = self.width as usize;
        let bit = i as usize * width;
        let (w, off) = (bit >> 6, bit & 63);
        let mut v = self.word(w) >> off;
        if off + width > 64 {
            v |= self.word(w + 1) << (64 - off);
        }
        let mask = (1u64 << width) - 1;
        self.base.wrapping_add((v & mask) as u32)
    }

    /// First index whose value is `>= x`; the column must be sorted ascending.
    pub fn lower_bound(&self, x: u32) -> u32 {
        let (mut lo, mut hi) = (0u32, self.len);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.get(mid) < x {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Append elements `lo..hi` to `out`.
    pub fn decode_into(&self, lo: u32, hi: u32, out: &mut Vec<u32>) {
        out.extend((lo..hi).map(|i| self.get(i)));
    }
}

/// Zero-pad `buf` to a multiple of 8 bytes.
pub fn align8(buf: &mut Vec<u8>) {
    let n = buf.len().next_multiple_of(8);
    buf.resize(n, 0);
}

/// Append the serialized column to `buf`. Stays 8-aligned if `buf` started so.
pub fn write_packed(buf: &mut Vec<u8>, p: &Packed) {
    buf.extend_from_slice(&p.base.to_le_bytes());
    buf.push(p.width);
    buf.extend_from_slice(&[0; 3]);
    buf.extend_from_slice(&p.len.to_le_bytes());
    buf.extend_from_slice(&[0; 4]);
    for w in &p.words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
}

/// Read a column written by [`write_packed`] at byte offset `at`. Returns the
/// view and the offset of the next section (8-aligned when `at` is).
pub fn read_packed(bytes: &[u8], at: usize) -> (PackedView<'_>, usize) {
    let h = &bytes[at..at + HEADER];
    let base = u32::from_le_bytes(h[0..4].try_into().unwrap());
    let width = h[4];
    let len = u32::from_le_bytes(h[8..12].try_into().unwrap());
    let start = at + HEADER;
    let end = start + n_words(len, width) * 8;
    (
        PackedView {
            base,
            width,
            len,
            words: &bytes[start..end],
        },
        end,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn roundtrip(v: &[u32]) -> (Vec<u8>, usize) {
        let mut buf = Vec::new();
        write_packed(&mut buf, &pack_for(v));
        let (view, next) = read_packed(&buf, 0);
        assert_eq!(view.len, v.len() as u32);
        for (i, &x) in v.iter().enumerate() {
            assert_eq!(view.get(i as u32), x);
        }
        (buf, next)
    }

    proptest! {
        #[test]
        fn roundtrip_any(v in proptest::collection::vec(any::<u32>(), 0..300)) {
            let (buf, next) = roundtrip(&v);
            prop_assert_eq!(next % 8, 0);
            prop_assert_eq!(next, buf.len());
        }

        #[test]
        fn lower_bound_matches_slice(
            mut v in proptest::collection::vec(any::<u32>(), 0..200),
            x in any::<u32>(),
        ) {
            v.sort_unstable();
            let mut buf = Vec::new();
            write_packed(&mut buf, &pack_for(&v));
            let (view, _) = read_packed(&buf, 0);
            prop_assert_eq!(view.lower_bound(x), v.partition_point(|&y| y < x) as u32);
        }

        #[test]
        fn decode_into_matches(
            v in proptest::collection::vec(0u32..5000, 1..200),
            a in 0usize..200, b in 0usize..200,
        ) {
            let (lo, hi) = (a.min(b).min(v.len()), a.max(b).min(v.len()));
            let mut buf = Vec::new();
            write_packed(&mut buf, &pack_for(&v));
            let (view, _) = read_packed(&buf, 0);
            let mut out = vec![99];
            view.decode_into(lo as u32, hi as u32, &mut out);
            prop_assert_eq!(&out[1..], &v[lo..hi]);
        }
    }

    #[test]
    fn width_zero_for_constant() {
        let p = pack_for(&[7, 7, 7]);
        assert_eq!(p.width, 0);
        let (buf, _) = roundtrip(&[7, 7, 7]);
        let (view, _) = read_packed(&buf, 0);
        assert_eq!(view.get(2), 7);
    }

    #[test]
    fn width_20_for_tile_offsets() {
        assert_eq!(pack_for(&[0, 999_999]).width, 20);
    }

    #[test]
    fn straddles_word_boundary() {
        let v: Vec<u32> = (0..100u32).map(|i| (i * 83) % 8192).collect();
        assert_eq!(pack_for(&v).width, 13);
        roundtrip(&v);
    }

    #[test]
    fn read_at_offset_after_align() {
        let mut buf = vec![1u8, 2, 3];
        align8(&mut buf);
        assert_eq!(buf.len(), 8);
        write_packed(&mut buf, &pack_for(&[5, 9, 1000]));
        let (view, next) = read_packed(&buf, 8);
        assert_eq!(view.get(1), 9);
        assert_eq!(next, buf.len());
    }
}
