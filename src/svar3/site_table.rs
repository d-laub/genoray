//! Site table (row-major records) and 16 kb sub-index (with the dense flags)
//! of an SVAR3 chunk, plus the bitset and bounds-checked cursor helpers the
//! chunk codec shares. The byte layout of both sections is documented in
//! [`super::chunk`].

use std::ops::Range;

use super::chunk::{ChunkError, Class, SUBBLOCK_SHIFT, SiteIn, SiteOut};
use super::pack::{BitWriter, PackedView, pack_for, try_read_packed, write_packed};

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

/// Fields of a site record, in record (bit) order.
const F_POS: usize = 0;
const F_CONT: usize = 1;
const F_KEY: usize = 2;
const F_CS: usize = 3;
const F_DEL: usize = 4;
const F_NC: usize = 5;
const F_NM: usize = 6;
const N_FIELDS: usize = 7;
/// Bytes of a class head: 7 field widths, a zero byte, and the FOR bases
/// of every field but `cont` (6 × u32).
pub(super) const CLASS_HEAD: usize = 32;

/// A site's stored record fields, before the FOR base is subtracted. A
/// continuation row stores `-cont_start` in the `pos_off` field (its
/// `pos_off` is 0 by definition) and 0 counts.
fn record_fields(s: &SiteIn) -> [u32; N_FIELDS] {
    let (pos, cont, nc, nm) = match s.cont_start {
        Some(x) => (x.unsigned_abs(), 1, 0, 0),
        None => (
            s.pos_off,
            0,
            s.carriers.len() as u32,
            s.missing.len() as u32,
        ),
    };
    [pos, cont, s.key, s.cs_row, s.del_len, nc, nm]
}

// -------------------------------------------------------------------- writers

/// Append one class sub-table: its head (widths, FOR bases), then one
/// record per site, LSB-first, no padding between records.
fn write_class(buf: &mut Vec<u8>, sites: &[SiteIn]) {
    let recs: Vec<[u32; N_FIELDS]> = sites.iter().map(record_fields).collect();
    let mut base = [0u32; N_FIELDS];
    let mut width = [0u8; N_FIELDS];
    if !recs.is_empty() {
        for f in 0..N_FIELDS {
            let (min, max) = recs
                .iter()
                .fold((u32::MAX, 0u32), |(lo, hi), r| (lo.min(r[f]), hi.max(r[f])));
            // `cont` is a plain bit (base 0): 1 bit wide iff the class has
            // a continuation row.
            if f != F_CONT {
                base[f] = min;
            }
            width[f] = (32 - (max - base[f]).leading_zeros()) as u8;
        }
    }
    buf.extend_from_slice(&width);
    buf.push(0);
    for (f, &b) in base.iter().enumerate() {
        if f != F_CONT {
            buf.extend_from_slice(&b.to_le_bytes());
        }
    }
    let mut w = BitWriter::default();
    for r in &recs {
        for f in 0..N_FIELDS {
            w.push((r[f] - base[f]) as u64, width[f] as usize);
        }
    }
    push_words(buf, &w.words);
}

/// Append the `site_table` section: the SNP sub-table, then the indel one.
pub(super) fn write_site_table(buf: &mut Vec<u8>, snp: &[SiteIn], indel: &[SiteIn]) {
    write_class(buf, snp);
    write_class(buf, indel);
}

/// Number of sub-index entries covering every site's `pos_off`.
pub(super) fn n_subblocks(snp: &[SiteIn], indel: &[SiteIn]) -> u32 {
    snp.iter()
        .chain(indel)
        .map(|s| (s.pos_off >> SUBBLOCK_SHIFT) + 1)
        .max()
        .unwrap_or(0)
}

/// Append the `site_subidx` section: 6 packed columns of `n_sb + 1`
/// entries, then the `dense_c` / `dense_m` flags of all sites, word-
/// interleaved (word `2w + k` holds kind `k`'s flags of sites
/// `64w..64w + 64`).
pub(super) fn write_subidx(
    buf: &mut Vec<u8>,
    snp: &[SiteIn],
    indel: &[SiteIn],
    flags: &[Vec<u64>; 2],
    n_sb: u32,
) {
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
        for fb in &flag_bytes {
            let ranks: Vec<u32> = first
                .iter()
                .map(|&i| popcount_range(fb, 0, i as usize))
                .collect();
            write_packed(buf, &pack_for(&ranks));
        }
        class_off += class.len();
    }
    let inter: Vec<u64> = flags[0]
        .iter()
        .zip(&flags[1])
        .flat_map(|(&c, &m)| [c, m])
        .collect();
    push_words(buf, &inter);
}

// --------------------------------------------------------------------- reader

/// One class sub-table: fixed-width records of `stride` bits.
#[derive(Debug, Clone, Copy)]
struct ClassRecs<'a> {
    /// The record words (exactly as many as the class's records need).
    words: &'a [u8],
    width: [u8; N_FIELDS],
    base: [u32; N_FIELDS],
    /// Bit offset of each field in a record.
    at: [usize; N_FIELDS],
    stride: usize,
}

impl<'a> ClassRecs<'a> {
    /// Read a class head and its `n` records, checking the widths (each at
    /// most 32, `cont` at most 1; SNP rows have neither `cont` nor a
    /// `del_len`) and the exact record size.
    fn parse(cur: &mut Cursor<'a>, n: u32, snp: bool) -> Result<Self, ChunkError> {
        let err = ChunkError::Corrupt("site_table");
        let head = cur.words(CLASS_HEAD / 8)?;
        let mut width = [0u8; N_FIELDS];
        width.copy_from_slice(&head[..N_FIELDS]);
        if head[N_FIELDS] != 0 || width.iter().any(|&w| w > 32) || width[F_CONT] > 1 {
            return Err(err);
        }
        let mut base = [0u32; N_FIELDS];
        let mut slot = 0;
        for (f, b) in base.iter_mut().enumerate() {
            if f != F_CONT {
                *b = rd_u32(head, 8 + 4 * slot);
                slot += 1;
            }
        }
        if snp && (width[F_CONT] != 0 || width[F_DEL] != 0 || base[F_DEL] != 0) {
            return Err(err);
        }
        let mut at = [0usize; N_FIELDS];
        let mut stride = 0usize;
        for f in 0..N_FIELDS {
            at[f] = stride;
            stride += width[f] as usize;
        }
        let words = cur.words((n as usize * stride).div_ceil(64))?;
        Ok(ClassRecs {
            words,
            width,
            base,
            at,
            stride,
        })
    }

    /// Field `f` of record `i` (in bounds after parse; never panics: bits
    /// past the records read as 0).
    #[inline]
    fn field(&self, i: u32, f: usize) -> u32 {
        let w = self.width[f] as usize;
        if w == 0 {
            return self.base[f];
        }
        let bit = i as usize * self.stride + self.at[f];
        let (wi, off) = (bit >> 6, bit & 63);
        let mut v = word_at(self.words, wi) >> off;
        if off + w > 64 {
            v |= word_at(self.words, wi + 1) << (64 - off);
        }
        self.base[f].wrapping_add((v & low_mask(w)) as u32)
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

    #[inline]
    fn is_cont(&self, i: u32) -> bool {
        self.width[F_CONT] != 0 && self.field(i, F_CONT) != 0
    }

    /// `pos_off` of record `i` (0 on continuation rows).
    #[inline]
    fn pos(&self, i: u32) -> u32 {
        if self.is_cont(i) {
            0
        } else {
            self.field(i, F_POS)
        }
    }
}

/// The `dense_c` / `dense_m` flag bitsets, word-interleaved: word `2w + k`
/// holds kind `k`'s flags of sites `64w..64w + 64` (0 = carrier,
/// 1 = missing). Reads past the end are 0.
#[derive(Debug, Clone, Copy)]
pub(super) struct Flags<'a> {
    bytes: &'a [u8],
}

impl Flags<'_> {
    /// Kind `k`'s flag word `w` (sites `64w..64w + 64`).
    #[inline]
    pub fn word(&self, k: usize, w: usize) -> u64 {
        word_at(self.bytes, 2 * w + k)
    }

    /// Kind `k`'s flag of site `i`.
    #[inline]
    pub fn get(&self, k: usize, i: usize) -> bool {
        (self.word(k, i >> 6) >> (i & 63)) & 1 == 1
    }

    /// Kind `k`'s set flags in `[a, b)`.
    pub fn popcount(&self, k: usize, a: usize, b: usize) -> u32 {
        if a >= b {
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
    /// Dense rank at `first`, per call kind (carrier, missing).
    rank: [PackedView<'a>; 2],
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
    /// checking every head and size against the header counts.
    /// `check_ranks` adds the O(sites / 64) checks that the dense flags
    /// and sub-index ranks agree; skip them only for bytes that already
    /// passed them.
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

        // n_sb must be exactly what the writer derives from the last (largest)
        // pos_off of each class: 0 for an empty chunk, else at most
        // (u32::MAX >> 14) + 1. This bounds the validation loop below, since
        // width-0 packed columns cost 16 bytes whatever their length.
        let want_sb = [(n_snp, &recs[0]), (n_indel, &recs[1])]
            .iter()
            .filter(|(nk, _)| *nk > 0)
            .map(|(nk, r)| (r.pos(nk - 1) >> SUBBLOCK_SHIFT) + 1)
            .max()
            .unwrap_or(0);
        if n_sb != want_sb {
            return Err(ChunkError::Corrupt("site_subidx"));
        }
        let mut cur = Cursor {
            bytes: &bytes[..sub.end],
            at: sub.start,
            what: "site_subidx",
        };
        let mut sub_cols = || -> Result<SubCols<'a>, ChunkError> {
            let first = cur.packed(Some(n_sb + 1))?;
            let rank = [cur.packed(Some(n_sb + 1))?, cur.packed(Some(n_sb + 1))?];
            Ok(SubCols { first, rank })
        };
        let sub = [sub_cols()?, sub_cols()?];
        let flags = Flags {
            bytes: cur.words(2 * (n as usize).div_ceil(64))?,
        };
        cur.finish()?;
        if check_ranks {
            for (k, &nd) in n_dense.iter().enumerate() {
                if flags.popcount(k, 0, n as usize) != nd {
                    return Err(ChunkError::Corrupt("site_subidx"));
                }
            }
            check_sub_ranks(&sub[0], &flags, 0..n_snp, n_sb)?;
            check_sub_ranks(&sub[1], &flags, n_snp..n, n_sb)?;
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

    /// Row `idx`; `idx` must be `< n_snp + n_indel`.
    pub fn row(&self, idx: u32) -> SiteOut {
        let (class, local) = self.locate(idx);
        let r = self.recs[class as usize].record(local);
        let pos = r[F_POS];
        // `cont` has no base and width <= 1: nonzero only on a cont row.
        let cont = r[F_CONT] != 0;
        SiteOut {
            pos_off: if cont { 0 } else { pos },
            key: r[F_KEY],
            cs_row: r[F_CS],
            cont_start: cont.then(|| (pos as i32).wrapping_neg()),
            del_len: r[F_DEL],
            class,
            n_carrier: r[F_NC],
            n_missing: r[F_NM],
        }
    }

    /// First global site index of class `c` with `pos_off >= p`.
    pub fn first_ge(&self, c: Class, p: u32) -> u32 {
        let cr = self.class_range(c);
        let sb = p >> SUBBLOCK_SHIFT;
        if sb >= self.n_sb {
            return cr.end;
        }
        let s = &self.sub[c as usize];
        let lo = s.first.get(sb).clamp(cr.start, cr.end);
        let hi = s.first.get(sb + 1).clamp(lo, cr.end);
        let r = &self.recs[c as usize];
        let (mut a, mut b) = (lo - cr.start, hi - cr.start);
        while a < b {
            let mid = a + (b - a) / 2;
            if r.pos(mid) < p {
                a = mid + 1;
            } else {
                b = mid;
            }
        }
        a + cr.start
    }

    /// Number of `kind`-dense sites (0 = carrier, 1 = missing) before global
    /// site `i`: sub-index rank + popcount of the flags since the sub-block's
    /// first site.
    pub fn dense_rank(&self, kind: usize, i: u32) -> u32 {
        if i >= self.n_total() {
            return self.n_dense[kind];
        }
        let (class, local) = self.locate(i);
        let k = class as usize;
        let sb = (self.recs[k].pos(local) >> SUBBLOCK_SHIFT).min(self.n_sb - 1);
        let s = &self.sub[k];
        let first = s.first.get(sb).min(i);
        s.rank[kind].get(sb) + self.flags.popcount(kind, first as usize, i as usize)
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
            if s.rank[k].get(sb) != *w {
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
