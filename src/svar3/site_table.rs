//! Site table (row-major records) and 16 kb sub-index (with the dense flags)
//! of an SVAR3 chunk, plus the bitset and bounds-checked cursor helpers the
//! chunk codec shares. The byte layout of both sections is documented in
//! [`super::chunk`].

use std::ops::Range;

use super::chunk::{ChunkError, Class, SUBBLOCK_SHIFT, SiteIn, SiteOut};
use super::pack::{BitWriter, PackedView, pack_for, try_read_packed, write_packed};

/// Mask of a sub-block-relative position.
const SB_MASK: u32 = (1 << SUBBLOCK_SHIFT) - 1;
/// Largest `n_sb` any u32 `pos_off` can need.
const MAX_SB: u32 = (u32::MAX >> SUBBLOCK_SHIFT) + 1;

// ---------------------------------------------------------------- bit helpers

#[inline]
pub(super) fn rd_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// u64 word `w` of an LE bitset; 0 past the end.
#[inline]
pub(super) fn word_at(bits: &[u8], w: usize) -> u64 {
    bits.get(w * 8..w * 8 + 8)
        .map_or(0, |s| u64::from_le_bytes(s.try_into().unwrap()))
}

/// Bit `i` of an LE, LSB-first bitset; `false` past the end.
#[inline]
pub(super) fn bit_at(bits: &[u8], i: usize) -> bool {
    bits.get(i >> 3).is_some_and(|b| (b >> (i & 7)) & 1 == 1)
}

/// Mask keeping bits `< lim` of a word (`lim` may exceed 64).
#[inline]
pub(super) fn low_mask(lim: usize) -> u64 {
    if lim >= 64 { !0 } else { (1u64 << lim) - 1 }
}

/// Set bits of `bits` in `[a, b)`.
pub(super) fn popcount_range(bits: &[u8], a: usize, b: usize) -> u32 {
    if a >= b {
        return 0;
    }
    let (wa, wb) = (a >> 6, (b - 1) >> 6);
    (wa..=wb)
        .map(|w| {
            let mut x = word_at(bits, w) & low_mask(b - w * 64);
            if w == wa {
                x &= !0u64 << (a & 63);
            }
            x.count_ones()
        })
        .sum()
}

pub(super) fn push_words(buf: &mut Vec<u8>, words: &[u64]) {
    for w in words {
        buf.extend_from_slice(&w.to_le_bytes());
    }
}

/// Bounds-checked sequential reader over one section (`bytes` ends at the
/// section end).
pub(super) struct Cursor<'a> {
    pub bytes: &'a [u8],
    pub at: usize,
    pub what: &'static str,
}

impl<'a> Cursor<'a> {
    pub fn packed(&mut self, want_len: Option<u32>) -> Result<PackedView<'a>, ChunkError> {
        let (v, next) =
            try_read_packed(self.bytes, self.at).ok_or(ChunkError::Corrupt(self.what))?;
        if want_len.is_some_and(|w| w != v.len) {
            return Err(ChunkError::Corrupt(self.what));
        }
        self.at = next;
        Ok(v)
    }

    pub fn words(&mut self, n_words: usize) -> Result<&'a [u8], ChunkError> {
        let end = n_words
            .checked_mul(8)
            .and_then(|b| b.checked_add(self.at))
            .ok_or(ChunkError::Corrupt(self.what))?;
        let s = self
            .bytes
            .get(self.at..end)
            .ok_or(ChunkError::Corrupt(self.what))?;
        self.at = end;
        Ok(s)
    }

    pub fn finish(&self) -> Result<(), ChunkError> {
        (self.at == self.bytes.len())
            .then_some(())
            .ok_or(ChunkError::Corrupt(self.what))
    }
}

// ------------------------------------------------------------ record layout

/// Fields of a site record, in record (bit) order. `pos` is the
/// sub-block-relative position `pos_off & SB_MASK`; the sub-block comes from
/// the sub-index.
const F_POS: usize = 0;
const F_KEY: usize = 1;
const F_DEL: usize = 2;
const F_NC: usize = 3;
const F_NM: usize = 4;
/// Ordinal of the site among the callset list's rows with the same
/// `(pos, key)` (0 unless the callset holds duplicate atoms). No FOR base:
/// its width is head byte 6 and its base is 0.
const F_DUP: usize = 5;
/// Fields with a stored FOR base.
const N_BASED: usize = 5;
const N_FIELDS: usize = 6;
/// Bytes of a class head: 5 field widths, the `cont` column width, the
/// `dup` width, one zero byte, `n_cont` (u32), and the 5 FOR bases (u32).
pub(super) const CLASS_HEAD: usize = 32;
/// Marks a flag kind with no dense sites (its bitset is omitted).
const ABSENT: usize = usize::MAX;

/// A site's stored record fields, before the FOR base is subtracted.
/// Continuation rows have `pos_off` 0 and store 0 counts.
/// `counts` is the site's (carrier, missing) counts when `s` does not hold
/// its calls (the hap-major encoder), else they are taken from `s`.
fn record_fields(s: &SiteIn, counts: Option<[u32; 2]>) -> [u32; N_FIELDS] {
    let (nc, nm) = match (s.cont_start, counts) {
        (Some(_), _) => (0, 0),
        (None, Some([c, m])) => (c, m),
        (None, None) => (s.carriers.len() as u32, s.missing.len() as u32),
    };
    [s.pos_off & SB_MASK, s.key, s.del_len, nc, nm, s.dup]
}

/// Bits needed for `v`.
fn bit_width(v: u32) -> u8 {
    (32 - v.leading_zeros()) as u8
}

// -------------------------------------------------------------------- writers

/// Append one class sub-table: its head (widths, `n_cont`, FOR bases), one
/// record per site (LSB-first, no padding between records), then the
/// `-cont_start` column of the leading `n_cont` continuation rows.
fn write_class(buf: &mut Vec<u8>, sites: &[SiteIn], counts: Option<&[[u32; 2]]>) {
    let n_cont = sites.partition_point(|s| s.cont_start.is_some());
    debug_assert!(sites[n_cont..].iter().all(|s| s.cont_start.is_none()));
    let recs: Vec<[u32; N_FIELDS]> = sites
        .iter()
        .enumerate()
        .map(|(i, s)| record_fields(s, counts.map(|c| c[i])))
        .collect();
    let mut base = [0u32; N_FIELDS];
    let mut width = [0u8; N_FIELDS];
    if !recs.is_empty() {
        for f in 0..N_FIELDS {
            let (min, max) = recs
                .iter()
                .fold((u32::MAX, 0u32), |(lo, hi), r| (lo.min(r[f]), hi.max(r[f])));
            // `dup` has no stored base.
            base[f] = if f == F_DUP { 0 } else { min };
            width[f] = bit_width(max - base[f]);
        }
    }
    let cont: Vec<u32> = sites[..n_cont]
        .iter()
        .map(|s| s.cont_start.unwrap().unsigned_abs())
        .collect();
    let cw = cont.iter().copied().max().map_or(0, bit_width);
    buf.extend_from_slice(&width[..N_BASED]);
    buf.extend_from_slice(&[cw, width[F_DUP], 0]);
    buf.extend_from_slice(&(n_cont as u32).to_le_bytes());
    for b in &base[..N_BASED] {
        buf.extend_from_slice(&b.to_le_bytes());
    }
    let mut w = BitWriter::default();
    for r in &recs {
        for f in 0..N_FIELDS {
            w.push((r[f] - base[f]) as u64, width[f] as usize);
        }
    }
    push_words(buf, &w.words);
    let mut w = BitWriter::default();
    for &x in &cont {
        w.push(x as u64, cw as usize);
    }
    push_words(buf, &w.words);
}

/// Append the `site_table` section: the SNP sub-table, then the indel one.
///
/// `counts` (one `[n_carrier, n_missing]` per site, SNP rows then indel rows)
/// replaces the sites' own call lists when they are empty.
pub(super) fn write_site_table(
    buf: &mut Vec<u8>,
    snp: &[SiteIn],
    indel: &[SiteIn],
    counts: Option<&[[u32; 2]]>,
) {
    let (cs, ci) = match counts {
        Some(c) => {
            let (a, b) = c.split_at(snp.len());
            (Some(a), Some(b))
        }
        None => (None, None),
    };
    write_class(buf, snp, cs);
    write_class(buf, indel, ci);
}

/// Number of sub-index entries covering every site's `pos_off`.
pub(super) fn n_subblocks(snp: &[SiteIn], indel: &[SiteIn]) -> u32 {
    snp.iter()
        .chain(indel)
        .map(|s| (s.pos_off >> SUBBLOCK_SHIFT) + 1)
        .max()
        .unwrap_or(0)
}

/// Append the `site_subidx` section: per class, the `first` column and the
/// rank column of each present flag kind (`n_dense[k] > 0`), packed, with
/// `n_sb + 1` entries each; then the flags of the present kinds over all
/// sites: word-interleaved if both are present (word `2w + k` holds kind
/// `k`'s flags of sites `64w..64w + 64`), else the one present bitset, else
/// nothing.
pub(super) fn write_subidx(
    buf: &mut Vec<u8>,
    snp: &[SiteIn],
    indel: &[SiteIn],
    flags: &[Vec<u64>; 2],
    n_dense: [u32; 2],
    n_sb: u32,
) {
    let present: Vec<usize> = (0..2).filter(|&k| n_dense[k] > 0).collect();
    let flag_bytes = flags.each_ref().map(|f| {
        let mut b = Vec::with_capacity(f.len() * 8);
        push_words(&mut b, f);
        b
    });
    let mut class_off = 0usize;
    for class in [snp, indel] {
        let first: Vec<u32> = (0..=n_sb)
            .map(|sb| {
                (class_off + class.partition_point(|s| (s.pos_off >> SUBBLOCK_SHIFT) < sb)) as u32
            })
            .collect();
        write_packed(buf, &pack_for(&first));
        for &k in &present {
            let ranks: Vec<u32> = first
                .iter()
                .map(|&i| popcount_range(&flag_bytes[k], 0, i as usize))
                .collect();
            write_packed(buf, &pack_for(&ranks));
        }
        class_off += class.len();
    }
    match present[..] {
        [_, _] => {
            let inter: Vec<u64> = flags[0]
                .iter()
                .zip(&flags[1])
                .flat_map(|(&c, &m)| [c, m])
                .collect();
            push_words(buf, &inter);
        }
        [k] => push_words(buf, &flags[k]),
        _ => {}
    }
}

// --------------------------------------------------------------------- reader

/// Read `width` bits at bit `bit` of an LE word stream (0 past the end).
#[inline]
fn bits_at(words: &[u8], bit: usize, width: usize) -> u64 {
    if width == 0 {
        return 0;
    }
    let (wi, off) = (bit >> 6, bit & 63);
    let mut v = word_at(words, wi) >> off;
    if off + width > 64 {
        v |= word_at(words, wi + 1) << (64 - off);
    }
    v & low_mask(width)
}

/// One class sub-table: fixed-width records of `stride` bits, plus the
/// `cont_start` column of its first `n_cont` records.
#[derive(Debug, Clone, Copy)]
struct ClassRecs<'a> {
    /// The record words (exactly as many as the class's records need).
    words: &'a [u8],
    width: [u8; N_FIELDS],
    base: [u32; N_FIELDS],
    /// Bit offset of each field in a record.
    at: [usize; N_FIELDS],
    stride: usize,
    /// Leading continuation rows (indel class only).
    n_cont: u32,
    /// Their `-cont_start`, `cw` bits each.
    cont: &'a [u8],
    cw: usize,
}

impl<'a> ClassRecs<'a> {
    /// Read a class head, its `n` records and its continuation column,
    /// checking the widths (each at most 32; `pos` at most 14, its base
    /// below `SUBBLOCK_BP`), `n_cont <= n`, that SNP rows have no
    /// continuation rows or `del_len`, and the exact sizes.
    fn parse(cur: &mut Cursor<'a>, n: u32, snp: bool) -> Result<Self, ChunkError> {
        let err = ChunkError::Corrupt("site_table");
        let head = cur.words(CLASS_HEAD / 8)?;
        let mut width = [0u8; N_FIELDS];
        width[..N_BASED].copy_from_slice(&head[..N_BASED]);
        width[F_DUP] = head[6];
        let cw = head[N_BASED];
        let n_cont = rd_u32(head, 8);
        let mut base = [0u32; N_FIELDS];
        for (f, b) in base[..N_BASED].iter_mut().enumerate() {
            *b = rd_u32(head, 12 + 4 * f);
        }
        if head[7] != 0
            || width.iter().any(|&w| w > 32)
            || cw > 32
            || n_cont > n
            || (n_cont == 0 && cw != 0)
            || width[F_POS] as u32 > SUBBLOCK_SHIFT
            || base[F_POS] > SB_MASK
        {
            return Err(err);
        }
        if snp && (n_cont != 0 || width[F_DEL] != 0 || base[F_DEL] != 0) {
            return Err(err);
        }
        let mut at = [0usize; N_FIELDS];
        let mut stride = 0usize;
        for f in 0..N_FIELDS {
            at[f] = stride;
            stride += width[f] as usize;
        }
        let words = cur.words((n as usize * stride).div_ceil(64))?;
        let cont = cur.words((n_cont as usize * cw as usize).div_ceil(64))?;
        Ok(ClassRecs {
            words,
            width,
            base,
            at,
            stride,
            n_cont,
            cont,
            cw: cw as usize,
        })
    }

    /// Field `f` of record `i` (in bounds after parse; never panics: bits
    /// past the records read as 0).
    #[inline]
    fn field(&self, i: u32, f: usize) -> u32 {
        let bit = i as usize * self.stride + self.at[f];
        let v = bits_at(self.words, bit, self.width[f] as usize);
        self.base[f].wrapping_add(v as u32)
    }

    /// Every field of record `i`, from one 128-bit window when the record
    /// fits (`stride <= 64`, or `<= 128` minus the bit offset), else field
    /// by field. Same values as [`Self::field`].
    #[inline]
    fn record(&self, i: u32) -> [u32; N_FIELDS] {
        let bit = i as usize * self.stride;
        let (wi, off) = (bit >> 6, bit & 63);
        if off + self.stride > 128 {
            return std::array::from_fn(|f| self.field(i, f));
        }
        let lo = word_at(self.words, wi) as u128;
        let hi = if off + self.stride > 64 {
            word_at(self.words, wi + 1) as u128
        } else {
            0
        };
        let win = (lo | (hi << 64)) >> off;
        std::array::from_fn(|f| {
            let w = self.width[f] as u32;
            let v = (win >> self.at[f]) as u64 & low_mask(w as usize);
            self.base[f].wrapping_add(v as u32)
        })
    }

    /// `cont_start` of record `i` (`None` unless it is a continuation row).
    #[inline]
    fn cont_start(&self, i: u32) -> Option<i32> {
        (i < self.n_cont).then(|| {
            let v = bits_at(self.cont, i as usize * self.cw, self.cw);
            (v as u32 as i32).wrapping_neg()
        })
    }

    /// Sub-block-relative position of record `i` (0 on continuation rows).
    #[inline]
    fn rel(&self, i: u32) -> u32 {
        if i < self.n_cont {
            0
        } else {
            self.field(i, F_POS) & SB_MASK
        }
    }
}

/// The `dense_c` / `dense_m` flag bitsets of the present kinds (0 =
/// carrier, 1 = missing): word-interleaved when both are present. An
/// absent kind (no dense sites) reads as all zero, as do reads past the end.
#[derive(Debug, Clone, Copy)]
pub(super) struct Flags<'a> {
    bytes: &'a [u8],
    /// Words per 64 sites (the number of present kinds).
    stride: usize,
    /// Word slot of each kind within a stride, or [`ABSENT`].
    slot: [usize; 2],
}

impl Flags<'_> {
    /// Kind `k`'s flag word `w` (sites `64w..64w + 64`).
    #[inline]
    pub fn word(&self, k: usize, w: usize) -> u64 {
        match self.slot[k] {
            ABSENT => 0,
            s => word_at(self.bytes, self.stride * w + s),
        }
    }

    /// Kind `k`'s flag of site `i`.
    #[inline]
    pub fn get(&self, k: usize, i: usize) -> bool {
        (self.word(k, i >> 6) >> (i & 63)) & 1 == 1
    }

    /// Kind `k`'s set flags in `[a, b)`.
    pub fn popcount(&self, k: usize, a: usize, b: usize) -> u32 {
        if a >= b || self.slot[k] == ABSENT {
            return 0;
        }
        let (wa, wb) = (a >> 6, (b - 1) >> 6);
        (wa..=wb)
            .map(|w| {
                let mut x = self.word(k, w) & low_mask(b - w * 64);
                if w == wa {
                    x &= !0u64 << (a & 63);
                }
                x.count_ones()
            })
            .sum()
    }
}

#[derive(Debug, Clone, Copy)]
struct SubCols<'a> {
    first: PackedView<'a>,
    /// Dense rank at `first`, per call kind (carrier, missing); `None` for
    /// a kind with no dense sites (rank 0).
    rank: [Option<PackedView<'a>>; 2],
}

impl SubCols<'_> {
    #[inline]
    fn rank(&self, k: usize, sb: u32) -> u32 {
        self.rank[k].map_or(0, |r| r.get(sb))
    }
}

/// Sub-blocks an [`SbCursor`] steps forward through before searching.
const SB_FORWARD_STEPS: u32 = 4;

/// The sub-block a [`SiteTable::row_at`] call last found, with its site
/// range `[lo, hi)`. Keyed by the address of the class's `first` column, so
/// a cursor carried to another chunk or class just misses. The default
/// matches nothing.
///
/// A cursor must not outlive the view it was used with: it holds no
/// borrow, so once that view's bytes are unmapped another chunk mapped at
/// the same address would match it (and get wrong sub-blocks). Keep one
/// per view, in the scope that holds the view.
#[derive(Debug, Clone, Copy)]
pub struct SbCursor {
    col: usize,
    sb: u32,
    lo: u32,
    hi: u32,
}

impl Default for SbCursor {
    fn default() -> Self {
        SbCursor {
            col: usize::MAX,
            sb: 0,
            lo: 0,
            hi: 0,
        }
    }
}

/// Parsed, validated site table + sub-index of one chunk.
#[derive(Debug, Clone, Copy)]
pub(super) struct SiteTable<'a> {
    n_snp: u32,
    n_indel: u32,
    n_sb: u32,
    n_dense: [u32; 2],
    recs: [ClassRecs<'a>; 2],
    /// Dense flags over all sites.
    pub flags: Flags<'a>,
    sub: [SubCols<'a>; 2],
}

impl<'a> SiteTable<'a> {
    /// Parse `bytes[st]` (site_table) and `bytes[sub]` (site_subidx),
    /// checking every head and size against the header counts, and in O(1)
    /// that each class's `first` column spans exactly its class and that
    /// `n_sb` is minimal (some class has a site in sub-block `n_sb - 1`).
    /// `check_ranks` adds the O(sites / 64) checks that `first` is
    /// nondecreasing and the dense flags and sub-index ranks agree; skip
    /// them only for bytes that already passed them.
    #[allow(clippy::too_many_arguments)]
    pub fn parse(
        bytes: &'a [u8],
        st: Range<usize>,
        sub: Range<usize>,
        n_snp: u32,
        n_indel: u32,
        n_sb: u32,
        n_dense: [u32; 2],
        check_ranks: bool,
    ) -> Result<Self, ChunkError> {
        let n = n_snp + n_indel;
        let mut cur = Cursor {
            bytes: &bytes[..st.end],
            at: st.start,
            what: "site_table",
        };
        let recs = [
            ClassRecs::parse(&mut cur, n_snp, true)?,
            ClassRecs::parse(&mut cur, n_indel, false)?,
        ];
        cur.finish()?;

        // n_sb is 0 iff the chunk is empty, and at most what a u32 pos_off
        // needs. This bounds the validation loop below, since width-0
        // packed columns cost 16 bytes whatever their length.
        let err = ChunkError::Corrupt("site_subidx");
        if (n == 0) != (n_sb == 0) || n_sb > MAX_SB || n_dense.iter().any(|&d| d > n) {
            return Err(err);
        }
        let mut cur = Cursor {
            bytes: &bytes[..sub.end],
            at: sub.start,
            what: "site_subidx",
        };
        let mut sub_cols = || -> Result<SubCols<'a>, ChunkError> {
            let first = cur.packed(Some(n_sb + 1))?;
            let mut rank = [None, None];
            for (k, r) in rank.iter_mut().enumerate() {
                if n_dense[k] > 0 {
                    *r = Some(cur.packed(Some(n_sb + 1))?);
                }
            }
            Ok(SubCols { first, rank })
        };
        let sub = [sub_cols()?, sub_cols()?];
        let mut slot = [ABSENT; 2];
        let mut stride = 0;
        for k in 0..2 {
            if n_dense[k] > 0 {
                slot[k] = stride;
                stride += 1;
            }
        }
        let flags = Flags {
            bytes: cur.words(stride * (n as usize).div_ceil(64))?,
            stride,
            slot,
        };
        cur.finish()?;
        let classes = [0..n_snp, n_snp..n];
        if n > 0 {
            let f = |k: usize, sb: u32| sub[k].first.get(sb);
            if (0..2).any(|k| f(k, 0) != classes[k].start || f(k, n_sb) != classes[k].end)
                || (0..2).all(|k| f(k, n_sb - 1) >= f(k, n_sb))
            {
                return Err(err);
            }
        }
        if check_ranks {
            for (k, &nd) in n_dense.iter().enumerate() {
                if flags.popcount(k, 0, n as usize) != nd {
                    return Err(err);
                }
            }
            for (k, cr) in classes.into_iter().enumerate() {
                check_sub_ranks(&sub[k], &flags, cr, n_sb)?;
            }
        }

        Ok(SiteTable {
            n_snp,
            n_indel,
            n_sb,
            n_dense,
            recs,
            flags,
            sub,
        })
    }

    fn n_total(&self) -> u32 {
        self.n_snp + self.n_indel
    }

    pub fn class_range(&self, c: Class) -> Range<u32> {
        match c {
            Class::Snp => 0..self.n_snp,
            Class::Indel => self.n_snp..self.n_total(),
        }
    }

    /// (class, class-local index) of global site `i`.
    fn locate(&self, i: u32) -> (Class, u32) {
        if i < self.n_snp {
            (Class::Snp, i)
        } else {
            (Class::Indel, i - self.n_snp)
        }
    }

    /// Sub-block of global site `i` of class `k`: the last `sb < n_sb` with
    /// `first[sb] <= i` (0 if none). Needs `n_sb >= 1`.
    ///
    /// Sites are near-uniform along a tile, so the guess
    /// `(i - first[0]) * n_sb / (first[n_sb] - first[0])` is usually right or
    /// one off: gallop from it to bracket the answer, then bisect the
    /// bracket. That is about 2 reads instead of `log2(n_sb)`. On corrupt
    /// (unchecked) `first` values it still returns some `sb < n_sb`.
    #[inline]
    fn sb_of(&self, k: usize, i: u32) -> u32 {
        let f = &self.sub[k].first;
        let n = self.n_sb;
        if n <= 1 {
            return 0;
        }
        let (cs, ce) = (f.get(0), f.get(n));
        let span = ce.saturating_sub(cs) as u64;
        let g = (i.saturating_sub(cs) as u64 * n as u64)
            .checked_div(span)
            .map_or(0, |q| q.min(n as u64 - 1) as u32);
        // Invariant after galloping: `lo < hi`, `lo == 0 || first[lo] <= i`,
        // and `hi == n || first[hi] > i`.
        let (mut lo, mut hi);
        if f.get(g) <= i {
            lo = g;
            hi = n;
            let mut step = 1u32;
            while let Some(p) = lo.checked_add(step).filter(|&p| p < n) {
                if f.get(p) <= i {
                    lo = p;
                    step = step.saturating_mul(2);
                } else {
                    hi = p;
                    break;
                }
            }
        } else {
            hi = g;
            lo = 0;
            let mut step = 1u32;
            while let Some(p) = hi.checked_sub(step) {
                if f.get(p) <= i {
                    lo = p;
                    break;
                }
                hi = p;
                step = step.saturating_mul(2);
            }
            if hi == 0 {
                return 0;
            }
        }
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if f.get(mid) <= i {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Row `idx`; `idx` must be `< n_snp + n_indel`.
    pub fn row(&self, idx: u32) -> SiteOut {
        self.row_at(idx, &mut SbCursor::default())
    }

    /// [`Self::row`], reusing `cur`'s sub-block when `idx` falls in the one
    /// it last found. Callers that decode rows in (mostly) ascending order
    /// keep one cursor per chunk view, so most rows skip [`Self::sb_of`].
    #[inline]
    pub fn row_at(&self, idx: u32, cur: &mut SbCursor) -> SiteOut {
        let (class, local) = self.locate(idx);
        let k = class as usize;
        let rc = &self.recs[k];
        let r = rc.record(local);
        let cont_start = rc.cont_start(local);
        let pos_off = match cont_start {
            Some(_) => 0,
            // `sb < n_sb <= MAX_SB` (checked in parse), so this cannot
            // overflow; the mask only matters for corrupt bases.
            None => (self.sb_cached(k, idx, cur) << SUBBLOCK_SHIFT) | (r[F_POS] & SB_MASK),
        };
        SiteOut {
            pos_off,
            key: r[F_KEY],
            cont_start,
            del_len: r[F_DEL],
            class,
            n_carrier: r[F_NC],
            n_missing: r[F_NM],
            dup: r[F_DUP],
        }
    }

    /// [`Self::sb_of`] through `cur`: the sub-block whose site range
    /// `[first[sb], first[sb + 1])` holds `idx` is the answer for every
    /// index in that range (`first` is nondecreasing), so it is cached.
    ///
    /// An ascending sweep that leaves the cached range steps forward from
    /// it: `cur.hi` is `first[cur.sb + 1]`, so sub-block `cur.sb + 1` (or
    /// the next non-empty one) costs one read of `first`, not a search.
    /// Past [`SB_FORWARD_STEPS`] sub-blocks it falls back to the search.
    #[inline]
    fn sb_cached(&self, k: usize, idx: u32, cur: &mut SbCursor) -> u32 {
        let f = &self.sub[k].first;
        if cur.col == f.addr() {
            if cur.lo <= idx && idx < cur.hi {
                return cur.sb;
            }
            if idx >= cur.hi {
                let (mut sb, mut lo) = (cur.sb, cur.hi);
                for _ in 0..SB_FORWARD_STEPS {
                    sb += 1;
                    if sb >= self.n_sb {
                        break;
                    }
                    // `first[sb] == lo <= idx`; with `first` nondecreasing,
                    // `idx < first[sb + 1]` makes `sb` the last such.
                    let hi = f.get(sb + 1);
                    if idx < hi {
                        *cur = SbCursor {
                            col: f.addr(),
                            sb,
                            lo,
                            hi,
                        };
                        return sb;
                    }
                    lo = hi;
                }
            }
        }
        let sb = self.sb_of(k, idx);
        *cur = SbCursor {
            col: f.addr(),
            sb,
            lo: f.get(sb),
            hi: f.get(sb + 1),
        };
        sb
    }

    /// The sites of class `c` in the sub-blocks holding offsets of
    /// `[lo_off, hi_off)`: a superset of [`Self::first_ge`]`(lo_off)..
    /// first_ge(hi_off)` read from the sub-index alone (no record is
    /// touched). For prefetch planning.
    pub fn coarse_range(&self, c: Class, lo_off: u32, hi_off: u32) -> Range<u32> {
        let cr = self.class_range(c);
        let sb_lo = lo_off >> SUBBLOCK_SHIFT;
        if hi_off <= lo_off || sb_lo >= self.n_sb {
            return cr.start..cr.start;
        }
        let sb_hi = ((hi_off - 1) >> SUBBLOCK_SHIFT).min(self.n_sb - 1);
        let s = &self.sub[c as usize];
        let lo = s.first.get(sb_lo).clamp(cr.start, cr.end);
        let hi = s.first.get(sb_hi + 1).clamp(lo, cr.end);
        lo..hi
    }

    /// Byte ranges (as addresses) holding class `c`'s head and the records of
    /// the class-global sites `r` (plus the continuation column when `r`
    /// reaches it), pushed to `out`. For prefetch planning.
    pub fn record_spans(&self, c: Class, r: Range<u32>, out: &mut Vec<Range<usize>>) {
        let recs = &self.recs[c as usize];
        let base = recs.words.as_ptr() as usize;
        out.push(base - CLASS_HEAD..base);
        let cs = self.class_range(c).start;
        if r.is_empty() {
            return;
        }
        let (a, b) = (r.start - cs, r.end - cs);
        let (bit_a, bit_b) = (a as usize * recs.stride, b as usize * recs.stride);
        out.push(base + bit_a / 8..base + bit_b.div_ceil(8));
        if a < recs.n_cont {
            let cb = recs.cont.as_ptr() as usize;
            out.push(cb..cb + recs.cont.len());
        }
    }

    /// Address range of the bytes holding class-global record `i` of class
    /// `c` (test hook for prefetch coverage).
    #[cfg(test)]
    pub fn record_addrs(&self, c: Class, i: u32) -> Range<usize> {
        let recs = &self.recs[c as usize];
        let base = recs.words.as_ptr() as usize;
        let bit = (i - self.class_range(c).start) as usize * recs.stride;
        base + bit / 8..base + (bit + recs.stride).div_ceil(8)
    }

    /// First global site index of class `c` with `pos_off >= p`.
    pub fn first_ge(&self, c: Class, p: u32) -> u32 {
        self.first_ge_cur(c, p, &mut SbCursor::default())
    }

    /// [`Self::first_ge`], also pointing `cur` at the answer's sub-block
    /// when the answer lies inside the sub-block it searched (left
    /// unchanged otherwise), so the first row decode or dense rank there
    /// skips [`Self::sb_of`].
    pub fn first_ge_cur(&self, c: Class, p: u32, cur: &mut SbCursor) -> u32 {
        let cr = self.class_range(c);
        let sb = p >> SUBBLOCK_SHIFT;
        if sb >= self.n_sb {
            return cr.end;
        }
        let s = &self.sub[c as usize];
        let (f0, f1) = (s.first.get(sb), s.first.get(sb + 1));
        let lo = f0.clamp(cr.start, cr.end);
        let hi = f1.clamp(lo, cr.end);
        let r = &self.recs[c as usize];
        // Every row in [lo, hi) is in sub-block `sb`: compare relative positions.
        let rel = p & SB_MASK;
        let (mut a, mut b) = (lo - cr.start, hi - cr.start);
        while a < b {
            let mid = a + (b - a) / 2;
            if r.rel(mid) < rel {
                a = mid + 1;
            } else {
                b = mid;
            }
        }
        let i = a + cr.start;
        // `i` in [first[sb], first[sb + 1]) means `sb_of(i) == sb`.
        if f0 <= i && i < f1 {
            *cur = SbCursor {
                col: s.first.addr(),
                sb,
                lo: f0,
                hi: f1,
            };
        }
        i
    }

    /// Number of `kind`-dense sites (0 = carrier, 1 = missing) before global
    /// site `i`: sub-index rank + popcount of the flags since the sub-block's
    /// first site. The sub-block is found through `cur` (see
    /// [`Self::row_at`]); any cursor gives the same answer.
    #[inline]
    pub fn dense_rank_at(&self, kind: usize, i: u32, cur: &mut SbCursor) -> u32 {
        if i >= self.n_total() {
            return self.n_dense[kind];
        }
        if self.n_dense[kind] == 0 {
            return 0;
        }
        let k = self.locate(i).0 as usize;
        let sb = self.sb_cached(k, i, cur);
        let s = &self.sub[k];
        let first = s.first.get(sb).min(i);
        s.rank(kind, sb) + self.flags.popcount(kind, first as usize, i as usize)
    }
}

/// Each rank must be exactly the dense flags set before `first`, so a
/// dense rank derived from it stays below `n_dense`; `first` must be
/// nondecreasing inside the class range `cr` and end at its end. Counts
/// incrementally (O(n / 64)).
fn check_sub_ranks(
    s: &SubCols,
    flags: &Flags,
    cr: Range<u32>,
    n_sb: u32,
) -> Result<(), ChunkError> {
    let err = ChunkError::Corrupt("site_subidx");
    let mut last = cr.start;
    let mut want = [0, 1].map(|k| flags.popcount(k, 0, last as usize));
    for sb in 0..=n_sb {
        let f = s.first.get(sb);
        if f < last || f > cr.end {
            return Err(err);
        }
        for (k, w) in want.iter_mut().enumerate() {
            *w += flags.popcount(k, last as usize, f as usize);
            if s.rank(k, sb) != *w {
                return Err(err);
            }
        }
        last = f;
    }
    if last != cr.end {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::svar3::chunk::{ChunkIn, ChunkView, encode_chunk};
    use proptest::prelude::*;

    /// A class sub-table written by hand: `widths` (record order, `dup`
    /// last), FOR `bases` of the first 5 fields, and per record the stored
    /// deltas (each below `2^width`).
    fn class_bytes(
        widths: [u8; N_FIELDS],
        bases: [u32; N_BASED],
        deltas: &[[u64; N_FIELDS]],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&widths[..N_BASED]);
        buf.extend_from_slice(&[0, widths[F_DUP], 0]);
        buf.extend_from_slice(&0u32.to_le_bytes());
        for b in bases {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        let mut w = BitWriter::default();
        for d in deltas {
            for f in 0..N_FIELDS {
                w.push(d[f], widths[f] as usize);
            }
        }
        push_words(&mut buf, &w.words);
        buf
    }

    fn arb_class() -> impl Strategy<Value = ([u8; N_FIELDS], [u32; N_BASED], Vec<[u64; N_FIELDS]>)>
    {
        let widths = (0u8..=14, 0u8..=32, 0u8..=32, 0u8..=32, 0u8..=32, 0u8..=32)
            .prop_map(|(a, b, c, d, e, f)| [a, b, c, d, e, f]);
        // Bases: pos below a sub-block; the others anywhere, often near
        // u32::MAX so base + delta wraps.
        let near_max = prop_oneof![any::<u32>(), (0u32..64).prop_map(|x| u32::MAX - x)];
        let bases = (
            0u32..(1 << SUBBLOCK_SHIFT),
            near_max.clone(),
            near_max.clone(),
            near_max.clone(),
            near_max,
        )
            .prop_map(|(a, b, c, d, e)| [a, b, c, d, e]);
        (widths, bases, 0usize..40).prop_flat_map(|(w, b, n)| {
            let rec = w.map(|wi| (0u64..=low_mask(wi as usize)).boxed());
            let rec = (
                rec[0].clone(),
                rec[1].clone(),
                rec[2].clone(),
                rec[3].clone(),
                rec[4].clone(),
                rec[5].clone(),
            )
                .prop_map(|(a, b, c, d, e, f)| [a, b, c, d, e, f]);
            (Just(w), Just(b), proptest::collection::vec(rec, n))
        })
    }

    proptest! {
        /// Every field of every record reads back as base + delta (wrapping),
        /// through both the one-window and the field-by-field (stride > 128
        /// bits) decode.
        #[test]
        fn record_fields_roundtrip((widths, bases, deltas) in arb_class()) {
            let bytes = class_bytes(widths, bases, &deltas);
            let n = deltas.len() as u32;
            let mut cur = Cursor { bytes: &bytes, at: 0, what: "site_table" };
            let rc = ClassRecs::parse(&mut cur, n, false).unwrap();
            cur.finish().unwrap();
            for (i, d) in deltas.iter().enumerate() {
                let want: [u32; N_FIELDS] = std::array::from_fn(|f| {
                    let base = if f == F_DUP { 0 } else { bases[f] };
                    base.wrapping_add(d[f] as u32)
                });
                prop_assert_eq!(rc.record(i as u32), want, "record {}", i);
                for (f, &w) in want.iter().enumerate() {
                    prop_assert_eq!(rc.field(i as u32, f), w);
                }
                prop_assert_eq!(rc.rel(i as u32), want[F_POS] & SB_MASK);
            }
        }
    }

    #[test]
    fn wide_records_use_field_fallback() {
        // stride 14 + 5 * 32 = 174 bits > 128.
        let widths = [14, 32, 32, 32, 32, 32];
        let bases = [7, u32::MAX, u32::MAX - 1, 0, 1];
        let deltas: Vec<[u64; N_FIELDS]> = (0..9u64)
            .map(|i| [i * 1000 % 16384, i, u32::MAX as u64 - i, i << 28, 3 * i, i])
            .collect();
        let bytes = class_bytes(widths, bases, &deltas);
        let mut cur = Cursor {
            bytes: &bytes,
            at: 0,
            what: "site_table",
        };
        let rc = ClassRecs::parse(&mut cur, 9, false).unwrap();
        assert_eq!(rc.stride, 174);
        for (i, d) in deltas.iter().enumerate() {
            let r = rc.record(i as u32);
            assert_eq!(r[F_KEY], u32::MAX.wrapping_add(d[1] as u32));
            assert_eq!(r[F_DEL], (u32::MAX - 1).wrapping_add(d[2] as u32));
            assert_eq!(r[F_NC], d[3] as u32);
            assert_eq!(r[F_DUP], d[5] as u32);
        }
    }

    fn site(pos_off: u32, cont_start: Option<i32>, carriers: Vec<u32>) -> SiteIn {
        SiteIn {
            pos_off,
            key: 0,
            cont_start,
            del_len: 5,
            carriers,
            missing: vec![],
            dup: 0,
        }
    }

    /// Sites at sub-block edges (16383 | 16384, 32768) and past an empty
    /// interior sub-block (3): positions, `first_ge` and candidate ranges.
    #[test]
    fn subblock_edges_and_empty_interior() {
        let pos = [0u32, 16383, 16384, 32768, 4 * 16384 + 5];
        let c = ChunkIn {
            n_haps: 2,
            ploidy: 2,
            snp: pos
                .iter()
                .map(|&p| SiteIn {
                    del_len: 0,
                    ..site(p, None, vec![0])
                })
                .collect(),
            indel: vec![],
            format: vec![],
        };
        let bytes = encode_chunk(&c);
        let v = ChunkView::parse(&bytes).unwrap();
        for (i, &p) in pos.iter().enumerate() {
            assert_eq!(v.site(i as u32).pos_off, p, "site {i}");
        }
        // Descending order through one cursor gives the same rows.
        let mut cur = SbCursor::default();
        for i in (0..pos.len() as u32).rev() {
            assert_eq!(v.site_at(i, &mut cur).pos_off, pos[i as usize]);
        }
        let ge = |p| v.candidate_range(Class::Snp, p, p + 1).start;
        assert_eq!(ge(16383), 1);
        assert_eq!(ge(16384), 2);
        assert_eq!(ge(16385), 3);
        assert_eq!(ge(32768), 3);
        assert_eq!(ge(32769), 4);
        // Inside the empty sub-block 3: the next site is in sub-block 4.
        assert_eq!(ge(3 * 16384 + 7), 4);
        assert_eq!(v.candidate_range(Class::Snp, 3 * 16384, 4 * 16384), 4..4);
        assert_eq!(v.candidate_range(Class::Snp, 16383, 32769), 1..4);
    }

    /// Ascending sweeps through one cursor, seeded by a candidate range and
    /// skipping rows by several strides, cross sub-blocks forward
    /// (including runs of empty ones and jumps past any forward-step
    /// limit) and give the same rows and dense slots as fresh lookups.
    #[test]
    fn forward_sweeps_through_one_cursor() {
        use crate::svar3::chunk::CallKind;
        // Sub-blocks 0-2 hold 5 sites each, 3-9 are empty, then 10, 11, 30.
        let mut pos: Vec<u32> = (0..3u32)
            .flat_map(|sb| (0..5).map(move |j| sb * 16384 + 1000 * j))
            .collect();
        pos.extend([10 * 16384 + 3, 11 * 16384, 11 * 16384 + 9, 30 * 16384 + 1]);
        let c = ChunkIn {
            n_haps: 2,
            ploidy: 2,
            snp: pos
                .iter()
                .enumerate()
                .map(|(i, &p)| SiteIn {
                    del_len: 0,
                    ..site(p, None, if i % 2 == 0 { vec![0, 1] } else { vec![1] })
                })
                .collect(),
            indel: vec![],
            format: vec![],
        };
        let bytes = encode_chunk(&c);
        let v = ChunkView::parse(&bytes).unwrap();
        let n = pos.len() as u32;
        for start in [0u32, 1, 4, 5, 14, 15, 16] {
            for stride in [1usize, 2, 3, 6] {
                let mut cur = SbCursor::default();
                let p = pos[start as usize];
                let r = v.candidate_range_cur(Class::Snp, p, u32::MAX, &mut cur);
                assert_eq!(r.start, start);
                for i in (start..n).step_by(stride) {
                    let got = v.site_at(i, &mut cur).pos_off;
                    assert_eq!(got, pos[i as usize], "{start} {stride} {i}");
                    let fresh = v.dense_slot_at(CallKind::Carrier, i, &mut SbCursor::default());
                    assert_eq!(v.dense_slot_at(CallKind::Carrier, i, &mut cur), fresh);
                }
            }
        }
    }

    /// A chunk holding only continuation rows (a long deletion's later
    /// tile): every row is at `pos_off` 0 with its `cont_start`, and counts 0.
    #[test]
    fn continuation_only_chunk() {
        let c = ChunkIn {
            n_haps: 4,
            ploidy: 2,
            snp: vec![],
            indel: vec![site(0, Some(-30), vec![1]), site(0, Some(-7), vec![0, 3])],
            format: vec![],
        };
        let bytes = encode_chunk(&c);
        let v = ChunkView::parse(&bytes).unwrap();
        assert_eq!(v.n_sites(Class::Snp), 0);
        assert_eq!(v.n_sites(Class::Indel), 2);
        for (i, cs) in [(0u32, -30), (1, -7)] {
            let s = v.site(i);
            assert_eq!((s.pos_off, s.cont_start, s.n_carrier), (0, Some(cs), 0));
            assert_eq!(s.del_len, 5);
        }
        assert_eq!(v.candidate_range(Class::Indel, 0, 100), 0..2);
    }
}
