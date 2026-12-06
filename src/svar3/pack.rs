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
    pub(super) width: u8,
    pub len: u32,
    /// Bit position of element 0 in `words` (0 for serialized columns).
    bit0: usize,
    words: &'a [u8],
}

/// Number of u64 words holding `len` values of `width` bits.
#[inline]
pub fn n_words(len: u32, width: u8) -> usize {
    (len as usize * width as usize).div_ceil(64)
}

/// Pack `values` with base = min and width = bits(max - min) (0 allowed).
pub fn pack_for(values: &[u32]) -> Packed {
    let (Some(&min), Some(&max)) = (values.iter().min(), values.iter().max()) else {
        return Packed {
            base: 0,
            width: 0,
            len: 0,
            words: Vec::new(),
        };
    };
    let width = (32 - (max - min).leading_zeros()) as u8;
    pack_fixed(values, min, width)
}

/// Pack `values` at a caller-chosen `base` and `width`. Every `v - base` must
/// fit in `width` bits (`width <= 32`).
pub fn pack_fixed(values: &[u32], base: u32, width: u8) -> Packed {
    assert!(width <= 32, "pack width {width} > 32");
    let len = values.len() as u32;
    let mut words = vec![0u64; n_words(len, width)];
    if width > 0 {
        for (i, &v) in values.iter().enumerate() {
            let d = (v - base) as u64;
            debug_assert!(width == 32 || d >> width == 0);
            let bit = i * width as usize;
            let (w, off) = (bit >> 6, bit & 63);
            words[w] |= d << off;
            if off + width as usize > 64 {
                words[w + 1] |= d >> (64 - off);
            }
        }
    }
    Packed {
        base,
        width,
        len,
        words,
    }
}

impl<'a> PackedView<'a> {
    /// Address of the packed bytes: identifies the column (used as a cache
    /// key; never dereferenced).
    #[inline]
    pub(super) fn addr(&self) -> usize {
        self.words.as_ptr() as usize
    }

    /// View over raw packed words (no serialized header). Returns `None` if
    /// `width > 32` or `words` is shorter than `len` values need.
    pub fn from_raw(base: u32, width: u8, len: u32, words: &'a [u8]) -> Option<Self> {
        Self::from_bits(base, width, len, words, 0)
    }

    /// View over `len` values of `width` bits starting at bit `bit0` of
    /// `words` (a slice of whole LE u64 words, e.g. a bit-packed section).
    /// Returns `None` if `width > 32`, `words` is not whole words, or the
    /// values do not fit in it.
    pub fn from_bits(base: u32, width: u8, len: u32, words: &'a [u8], bit0: usize) -> Option<Self> {
        let end = (len as usize)
            .checked_mul(width as usize)
            .and_then(|b| b.checked_add(bit0))?;
        (width <= 32 && words.len().is_multiple_of(8) && end <= words.len() * 8).then_some(
            PackedView {
                base,
                width,
                len,
                bit0,
                words,
            },
        )
    }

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
        let bit = self.bit0 + i as usize * width;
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

/// Appends values of any width (<= 64 bits) to an LSB-first bitstream of LE
/// u64 words, with no padding between values.
#[derive(Debug, Default)]
pub struct BitWriter {
    pub words: Vec<u64>,
    /// Bits written so far.
    pub n_bits: usize,
}

impl BitWriter {
    /// Append the low `width` bits of `v` (`width <= 64`; higher bits of `v`
    /// must be zero).
    #[inline]
    pub fn push(&mut self, v: u64, width: usize) {
        debug_assert!(width <= 64 && (width == 64 || v >> width == 0));
        if width == 0 {
            return;
        }
        let off = self.n_bits & 63;
        if off == 0 {
            self.words.push(v);
        } else {
            *self.words.last_mut().unwrap() |= v << off;
            if off + width > 64 {
                self.words.push(v >> (64 - off));
            }
        }
        self.n_bits += width;
    }

    /// Append the first `n_bits` bits of the LSB-first bitset `words`.
    pub fn push_bits(&mut self, words: &[u64], n_bits: usize) {
        for (w, &x) in words.iter().enumerate() {
            let take = n_bits.saturating_sub(w * 64).min(64);
            if take == 0 {
                break;
            }
            self.push(x & low_mask64(take), take);
        }
    }
}

#[inline]
fn low_mask64(n: usize) -> u64 {
    if n >= 64 { !0 } else { (1u64 << n) - 1 }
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
            bit0: 0,
            words: &bytes[start..end],
        },
        end,
    )
}

/// Checked [`read_packed`]: returns `None` instead of panicking if the column
/// header or its words do not fit in `bytes`, or if its width exceeds 32.
pub fn try_read_packed(bytes: &[u8], at: usize) -> Option<(PackedView<'_>, usize)> {
    let h = bytes.get(at..at.checked_add(HEADER)?)?;
    let width = h[4];
    let len = u32::from_le_bytes(h[8..12].try_into().unwrap());
    if width > 32 {
        return None;
    }
    let end = (at + HEADER).checked_add(n_words(len, width) * 8)?;
    if end > bytes.len() {
        return None;
    }
    Some(read_packed(bytes, at))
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
    fn try_read_packed_rejects_truncation() {
        let mut buf = Vec::new();
        write_packed(&mut buf, &pack_for(&[5, 9, 1000]));
        for n in 0..buf.len() {
            assert!(try_read_packed(&buf[..n], 0).is_none(), "prefix {n}");
        }
        let (v, next) = try_read_packed(&buf, 0).unwrap();
        assert_eq!((v.get(2), next), (1000, buf.len()));
        let mut bad = buf.clone();
        bad[4] = 33;
        assert!(try_read_packed(&bad, 0).is_none());
    }

    #[test]
    fn pack_fixed_and_from_raw() {
        let p = pack_fixed(&[0, 3, 7, 1], 0, 5);
        let bytes: Vec<u8> = p.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let v = PackedView::from_raw(0, 5, 4, &bytes).unwrap();
        assert_eq!((0..4).map(|i| v.get(i)).collect::<Vec<_>>(), [0, 3, 7, 1]);
        assert!(PackedView::from_raw(0, 5, 13, &bytes).is_none());
        assert!(PackedView::from_raw(0, 33, 0, &bytes).is_none());
    }

    proptest! {
        /// Values of mixed widths written back to back read back through
        /// bit-offset views, at any offset.
        #[test]
        fn bitwriter_roundtrip_from_bits(
            runs in proptest::collection::vec(
                (0u8..=32, proptest::collection::vec(any::<u32>(), 0..20)),
                0..12,
            ),
        ) {
            let mut w = BitWriter::default();
            let mut at = vec![];
            for (width, vals) in &runs {
                at.push(w.n_bits);
                for &v in vals {
                    let v = if *width == 32 { v } else { v & ((1u32 << width) - 1) };
                    w.push(v as u64, *width as usize);
                }
            }
            prop_assert_eq!(w.words.len(), w.n_bits.div_ceil(64));
            let bytes: Vec<u8> = w.words.iter().flat_map(|x| x.to_le_bytes()).collect();
            for ((width, vals), &bit0) in runs.iter().zip(&at) {
                let v = PackedView::from_bits(0, *width, vals.len() as u32, &bytes, bit0).unwrap();
                for (i, &x) in vals.iter().enumerate() {
                    let x = if *width == 32 { x } else { x & ((1u32 << width) - 1) };
                    prop_assert_eq!(v.get(i as u32), x);
                }
            }
        }
    }

    #[test]
    fn from_bits_rejects_overrun() {
        let bytes = [0u8; 16];
        assert!(PackedView::from_bits(0, 8, 16, &bytes, 0).is_some());
        assert!(PackedView::from_bits(0, 8, 16, &bytes, 1).is_none());
        assert!(PackedView::from_bits(0, 8, 15, &bytes, 8).is_some());
        assert!(PackedView::from_bits(0, 1, 1, &bytes[..7], 0).is_none());
        assert!(PackedView::from_bits(0, 32, u32::MAX, &bytes, usize::MAX).is_none());
    }

    #[test]
    fn bitwriter_push_bits_truncates() {
        let mut w = BitWriter::default();
        w.push(1, 3);
        w.push_bits(&[!0u64, !0u64], 70);
        assert_eq!(w.n_bits, 73);
        assert_eq!(w.words, vec![!0u64 << 3 | 1, 0x1FF]);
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
