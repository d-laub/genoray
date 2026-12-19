//! Per-window shared haplotype pattern dictionary for SVAR3 chunks
//! (hap-dictionary spec §4, §5.2, §5.3).
//!
//! A chunk's sites (SNP class, then indel class) are cut into windows of
//! `S = 1 << log2_s` consecutive site indices. Per window, each haplotype's
//! (carrier set, missing set) is a *pattern*; the empty pattern is id 0 and not
//! stored, other distinct patterns get ids `1..=U_k` by first appearance.
//!
//! The layout is **window-major**: the `hap_runs` slot holds one
//! self-contained, byte-aligned block per window (head, the id column of every
//! haplotype, pattern index, patterns), and the `hap_index` slot holds only a
//! `u32` byte-offset table of the blocks. A (region, hap) read touches the
//! offset entries and, per window, one block. The dictionary's scalars live in
//! the SV3C header's `n_dense_c` / `n_dense_m` words; see [`DictHead`].

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use super::chunk::{CallKind, ChunkError, SiteIn};
use super::pack::BitWriter;
use super::route::site_index_width;
use super::site_table::{rd_u32, word_at};

/// Required chunk flag bit 0.
pub const FLAG_HAP_DICT: u16 = 1;
/// Window sizes (log2) the writer considers. Measured on a 5 Mb 1kGP slice:
/// adding 16 and 32 sites shrinks the carrier+missing payload by 0.3% and
/// costs 1.1x conversion CPU, so the set starts at 64.
pub const DICT_LOG2_S: [u8; 3] = [6, 7, 8];

/// A dictionary is chosen only when its exact cost is at most
/// `(1000 - DICT_MARGIN_PERMILLE) / 1000` of the legacy cost: a small saving
/// does not pay for the dictionary's slower reads.
pub const DICT_MARGIN_PERMILLE: u64 = 50;

/// Smallest and largest window size (log2) the format allows; the writer
/// considers only [`DICT_LOG2_S`].
pub const MIN_LOG2_S: u8 = 3;
pub const MAX_LOG2_S: u8 = 9;
/// Offset-table entry: the block's start, a `u32` byte offset in the data.
const TABLE_ENTRY: usize = 4;
/// A non-empty block starts with `w_ix` (6 bits), `w_k` (6 bits), then `U_k`
/// (`w_k` bits).
const HEAD_FIXED_BITS: usize = 12;

#[inline]
fn bw(x: u32) -> usize {
    site_index_width(x) as usize
}

/// `ceil(log2(x + 1))`: bits to hold values `0..=x`.
#[inline]
fn bit_len(x: u64) -> usize {
    64 - x.leading_zeros() as usize
}

#[inline]
fn low_mask(n: usize) -> u64 {
    if n >= 64 { !0 } else { (1u64 << n) - 1 }
}

/// `width` (up to 64) bits at bit `bit` of an LSB-first bitstream; bits past
/// the end read as 0. A field of at most 57 bits with 8 bytes after its first
/// byte is one unaligned load.
#[inline]
fn bits_at(bytes: &[u8], bit: usize, width: usize) -> u64 {
    if width <= 57
        && let Some(s) = bytes.get(bit >> 3..(bit >> 3) + 8)
    {
        let v = u64::from_le_bytes(s.try_into().unwrap());
        return (v >> (bit & 7)) & ((1u64 << width) - 1);
    }
    if width == 0 {
        return 0;
    }
    let (wi, off) = (bit >> 6, bit & 63);
    let mut v = word_at(bytes, wi) >> off;
    if off + width > 64 {
        v |= word_at(bytes, wi + 1) << (64 - off);
    }
    v & low_mask(width)
}

fn set_bits(words: &[u64]) -> impl Iterator<Item = u32> + '_ {
    words.iter().enumerate().flat_map(|(w, &x)| {
        let mut x = x;
        std::iter::from_fn(move || {
            (x != 0).then(|| {
                let i = x.trailing_zeros();
                x &= x - 1;
                w as u32 * 64 + i
            })
        })
    })
}

// ------------------------------------------------------------------- planning

/// One distinct non-empty pattern: bit rows over the window's local sites.
struct Pat<'a> {
    carriers: &'a [u64],
    missing: &'a [u64],
    c_dense: bool,
    m_dense: bool,
    bits: usize,
}

struct Window<'a> {
    n_k: u32,
    /// Pattern id per haplotype.
    ids: Vec<u32>,
    pats: Vec<Pat<'a>>,
}

impl Window<'_> {
    fn w_k(&self) -> usize {
        if self.pats.is_empty() {
            0
        } else {
            bit_len(self.pats.len() as u64)
        }
    }

    fn pat_bits(&self) -> usize {
        self.pats.iter().map(|p| p.bits).sum()
    }

    /// Width of the pattern-index entries (each pattern's end offset, the
    /// largest being the patterns' total).
    fn w_ix(&self) -> usize {
        if self.pats.is_empty() {
            0
        } else {
            bit_len(self.pat_bits() as u64).max(1)
        }
    }

    /// Bits of the block, before byte alignment; 0 for a window with no
    /// patterns (an empty block).
    fn block_bits(&self, n_haps: u32) -> usize {
        if self.pats.is_empty() {
            return 0;
        }
        let w_k = self.w_k();
        HEAD_FIXED_BITS
            + w_k
            + n_haps as usize * w_k
            + self.pats.len() * self.w_ix()
            + self.pat_bits()
    }
}

fn pat_cost(carriers: &[u64], missing: &[u64], n_k: u32) -> (bool, bool, usize) {
    let b = bw(n_k);
    let c = set_bits(carriers).count();
    let m = set_bits(missing).count();
    let c_sparse = bw(n_k + 1) + c * b;
    let m_sparse = m * b;
    let c_dense = (n_k as usize) < c_sparse;
    let m_dense = (n_k as usize) < m_sparse;
    let c_bits = if c_dense { n_k as usize } else { c_sparse };
    let m_bits = if m_dense { n_k as usize } else { m_sparse };
    (c_dense, m_dense, 2 + c_bits + m_bits)
}

/// Build window `k`'s pattern table. `rows` is scratch of
/// `n_haps * 2 * nw` words (zeroed on entry, zeroed again on exit).
fn plan_window<'a>(
    sites: &[&SiteIn],
    n_haps: u32,
    k: usize,
    s: usize,
    rows: &'a mut [u64],
) -> Window<'a> {
    let lo = k * s;
    let hi = (lo + s).min(sites.len());
    let n_k = (hi - lo) as u32;
    let nw = (n_k as usize).div_ceil(64);
    for (i, site) in sites[lo..hi].iter().enumerate() {
        for &h in &site.carriers {
            rows[h as usize * 2 * nw + i / 64] |= 1 << (i % 64);
        }
        for &h in &site.missing {
            rows[(h as usize * 2 + 1) * nw + i / 64] |= 1 << (i % 64);
        }
    }
    let rows: &'a [u64] = rows;
    let mut seen: HashMap<(&[u64], &[u64]), u32> = HashMap::new();
    let mut pats = Vec::new();
    let mut ids = Vec::with_capacity(n_haps as usize);
    for h in 0..n_haps as usize {
        let (c, m) = rows[h * 2 * nw..(h * 2 + 2) * nw].split_at(nw);
        if c.iter().chain(m).all(|&x| x == 0) {
            ids.push(0);
            continue;
        }
        let id = *seen.entry((c, m)).or_insert_with(|| {
            let (c_dense, m_dense, bits) = pat_cost(c, m, n_k);
            pats.push(Pat {
                carriers: c,
                missing: m,
                c_dense,
                m_dense,
                bits,
            });
            pats.len() as u32
        });
        ids.push(id);
    }
    Window { n_k, ids, pats }
}

/// Run `f` over every window's plan, in order. Scratch is reused; the plan
/// borrows it, so windows are visited one at a time.
fn for_each_window(sites: &[&SiteIn], n_haps: u32, log2_s: u8, mut f: impl FnMut(&Window<'_>)) {
    let s = 1usize << log2_s;
    let n_win = sites.len().div_ceil(s);
    let mut scratch = vec![0u64; n_haps as usize * 2 * (s / 64).max(1)];
    for k in 0..n_win {
        let n_k = (sites.len() - k * s).min(s);
        let used = n_haps as usize * 2 * n_k.div_ceil(64);
        let rows = &mut scratch[..used];
        f(&plan_window(sites, n_haps, k, s, rows));
        rows.fill(0);
    }
}

fn table_bytes(n_win: usize) -> usize {
    (TABLE_ENTRY * n_win).next_multiple_of(8)
}

/// Exact bytes of the offset table and data (blocks byte-aligned, the data
/// padded to 8 bytes), in bits.
pub fn dict_cost_bits(sites: &[&SiteIn], n_haps: u32, log2_s: u8) -> u64 {
    let n_win = sites.len().div_ceil(1usize << log2_s);
    let mut data_bytes = 0u64;
    for_each_window(sites, n_haps, log2_s, |w| {
        data_bytes += w.block_bits(n_haps).div_ceil(8) as u64;
    });
    8 * (table_bytes(n_win) as u64 + data_bytes.next_multiple_of(8))
}

/// The dictionary's scalars, stored in the chunk header's `n_dense_c` and
/// `n_dense_m` words (both 0 in a dictionary chunk otherwise): `c` is
/// `(log2_s - 3) << 28` (the low 28 bits are zero), `m` is the exact byte
/// length of the data before padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictHead {
    pub c: u32,
    pub m: u32,
}

impl DictHead {
    fn new(log2_s: u8, data_bytes: u32) -> Self {
        Self {
            c: ((log2_s - MIN_LOG2_S) as u32) << 28,
            m: data_bytes,
        }
    }
}

/// Encode the dictionary: `(head, offset table, data)`, the sections padded
/// to 8 bytes. Data is one byte-aligned block per window with patterns (an
/// empty window has a zero-length block):
///
/// | bits | content |
/// |---|---|
/// | 6 | `w_ix`, width of a pattern-index entry |
/// | 6 | `w_k = bit_len(U_k)`, width of a pattern id |
/// | `w_k` | `U_k`, the distinct non-empty patterns |
/// | `n_haps * w_k` | the id column: hap `h`'s id at `h * w_k` |
/// | `U_k * w_ix` | pattern index: entry `p - 1` is the end of pattern `p` in the patterns (pattern 1 starts at 0) |
/// | rest | the patterns, as in the spec's §5.3 |
pub fn encode_dict(sites: &[&SiteIn], n_haps: u32, log2_s: u8) -> (DictHead, Vec<u8>, Vec<u8>) {
    try_encode_dict(sites, n_haps, log2_s).expect("dictionary data fits u32 offsets")
}

/// [`encode_dict`], erroring (not panicking) when the data outgrows
/// `MAX_HOT` bytes: a hot chunk over `MAX_HOT` is corrupt by construction
/// (compress never H-encodes one), and the cap keeps every u32 offset
/// (table entries, `seal`'s section offsets) in range.
pub fn try_encode_dict(
    sites: &[&SiteIn],
    n_haps: u32,
    log2_s: u8,
) -> Result<(DictHead, Vec<u8>, Vec<u8>), ChunkError> {
    try_encode_dict_capped(sites, n_haps, log2_s, 8 * super::cold::MAX_HOT)
}

/// [`try_encode_dict`] with the data cap (in bits) as a parameter; stops
/// writing once a window starts past it, so the output stays within one
/// window of `cap_bits`.
fn try_encode_dict_capped(
    sites: &[&SiteIn],
    n_haps: u32,
    log2_s: u8,
    cap_bits: u64,
) -> Result<(DictHead, Vec<u8>, Vec<u8>), ChunkError> {
    assert!((MIN_LOG2_S..=MAX_LOG2_S).contains(&log2_s));
    let mut overflow = false;
    let n_win = sites.len().div_ceil(1usize << log2_s);
    let mut table = Vec::with_capacity(table_bytes(n_win));
    let mut data = BitWriter::default();
    for_each_window(sites, n_haps, log2_s, |w| {
        debug_assert_eq!(data.n_bits % 8, 0);
        if overflow || data.n_bits as u64 > cap_bits {
            overflow = true;
            return;
        }
        let at = u32::try_from(data.n_bits / 8).expect("cap keeps offsets in u32");
        table.extend_from_slice(&at.to_le_bytes());
        if w.pats.is_empty() {
            return;
        }
        let (w_k, w_ix) = (w.w_k(), w.w_ix());
        data.push(w_ix as u64, 6);
        data.push(w_k as u64, 6);
        data.push(w.pats.len() as u64, w_k);
        for &id in &w.ids {
            data.push(id as u64, w_k);
        }
        let mut end = 0u64;
        for p in &w.pats {
            end += p.bits as u64;
            data.push(end, w_ix);
        }
        let b = bw(w.n_k);
        for p in &w.pats {
            data.push(p.c_dense as u64, 1);
            data.push(p.m_dense as u64, 1);
            if p.c_dense {
                data.push_bits(p.carriers, w.n_k as usize);
            } else {
                data.push(set_bits(p.carriers).count() as u64, bw(w.n_k + 1));
                set_bits(p.carriers).for_each(|i| data.push(i as u64, b));
            }
            if p.m_dense {
                data.push_bits(p.missing, w.n_k as usize);
            } else {
                set_bits(p.missing).for_each(|i| data.push(i as u64, b));
            }
        }
        data.push(0, data.n_bits.next_multiple_of(8) - data.n_bits);
    });
    table.resize(table_bytes(n_win), 0);
    if overflow || data.n_bits as u64 > cap_bits {
        return Err(ChunkError::Corrupt("dictionary data too large"));
    }
    let data_bytes = u32::try_from(data.n_bits / 8).expect("cap keeps offsets in u32");
    let head = DictHead::new(log2_s, data_bytes);
    let data = data.words.iter().flat_map(|w| w.to_le_bytes()).collect();
    Ok((head, table, data))
}

// --------------------------------------------------------------------- reader

/// Zero-copy view over an offset table + data pair.
#[derive(Debug, Clone, Copy)]
pub struct DictView<'a> {
    table: &'a [u8],
    data: &'a [u8],
    n_sites: u32,
    n_haps: u32,
    log2_s: u8,
    n_win: u32,
    /// Exact bytes of the blocks (the last block's end).
    data_bytes: u32,
}

/// One window's block, its head decoded and checked against the block's
/// length.
#[derive(Debug, Clone, Copy)]
pub struct Win<'a> {
    data: &'a [u8],
    n_k: u32,
    /// Distinct non-empty patterns (0: an empty block, every id is 0).
    u: u32,
    w_k: u8,
    /// Absolute bit offsets in `data`.
    ids_at: usize,
    ix_at: usize,
    w_ix: u8,
    pats_at: usize,
    /// Bits of the patterns.
    pat_bits: usize,
    /// Width of a sparse local index, `bw(n_k)`, and of a carrier count,
    /// `bw(n_k + 1)`.
    b: u8,
    cw: u8,
    /// Sparse indices per 57-bit load, `57 / b`.
    per_load: u8,
}

/// A located pattern: bit positions of each part in the data section.
pub struct Located<'a> {
    data: &'a [u8],
    n_k: u32,
    c_dense: bool,
    c_pos: usize,
    /// Sparse carrier count (0 when dense).
    c_n: u32,
    m_dense: bool,
    m_pos: usize,
    /// Sparse missing count (0 when dense).
    m_n: u32,
}

impl<'a> Located<'a> {
    fn part(&self, kind: CallKind) -> (bool, usize, u32) {
        match kind {
            CallKind::Carrier => (self.c_dense, self.c_pos, self.c_n),
            CallKind::Missing => (self.m_dense, self.m_pos, self.m_n),
        }
    }

    /// Call `f` with each window-local site index of the `kind` part,
    /// ascending. A sparse part's entries are checked (in range, strictly
    /// ascending).
    pub fn for_each(&self, kind: CallKind, mut f: impl FnMut(u32)) -> Result<(), ChunkError> {
        let (dense, pos, n) = self.part(kind);
        if dense {
            // Word at a time, set bits by trailing zeros.
            let mut i = 0u32;
            while i < self.n_k {
                let take = (self.n_k - i).min(64);
                let mut w = bits_at(self.data, pos + i as usize, take as usize);
                while w != 0 {
                    f(i + w.trailing_zeros());
                    w &= w - 1;
                }
                i += take;
            }
            return Ok(());
        }
        let b = bw(self.n_k);
        let mut prev: Option<u32> = None;
        for j in 0..n as usize {
            let i = bits_at(self.data, pos + j * b, b) as u32;
            if i >= self.n_k || prev.is_some_and(|p| i <= p) {
                return Err(ChunkError::Corrupt("hap_runs"));
            }
            prev = Some(i);
            f(i);
        }
        Ok(())
    }

    /// Number of `kind` calls.
    pub fn count(&self, kind: CallKind) -> u32 {
        let (dense, pos, n) = self.part(kind);
        if !dense {
            return n;
        }
        let mut total = 0;
        let mut i = 0usize;
        while i < self.n_k as usize {
            let take = (self.n_k as usize - i).min(64);
            total += bits_at(self.data, pos + i, take).count_ones();
            i += take;
        }
        total
    }
}

impl<'a> Win<'a> {
    /// Distinct non-empty patterns `U_k`.
    #[inline]
    pub fn n_patterns(&self) -> u32 {
        self.u
    }

    /// Pattern id of haplotype `hap` (0 = empty pattern).
    #[inline]
    pub fn id(&self, hap: u32) -> u32 {
        bits_at(
            self.data,
            self.ids_at + hap as usize * self.w_k as usize,
            self.w_k as usize,
        ) as u32
    }

    /// Bit range of pattern `pid` (`1..=U_k`) within the patterns, from the
    /// pattern index (unchecked against the block: see [`Self::walk`]).
    #[inline(always)]
    fn span(&self, pid: u32) -> Result<(usize, usize), ChunkError> {
        if pid == 0 || pid > self.u {
            return Err(ChunkError::Corrupt("hap_runs"));
        }
        let w = self.w_ix as usize;
        Ok(if pid == 1 {
            (0, bits_at(self.data, self.ix_at, w) as usize)
        } else {
            // Entries `pid - 2` and `pid - 1` are adjacent: one read.
            let v = bits_at(self.data, self.ix_at + (pid - 2) as usize * w, 2 * w);
            ((v & low_mask(w)) as usize, (v >> w) as usize)
        })
    }

    /// Decode the pattern at bits `start..end` of the patterns into `m`
    /// (zeroed on entry): its local carrier bit set, then its missing bit
    /// set, `NW` words each (`64 * NW >= n_k`, else indices wrap). Checked
    /// as [`Self::locate`] and [`Located::for_each`] check it.
    #[inline(always)]
    fn decode_span<const NW: usize>(
        &self,
        start: usize,
        end: usize,
        m: &mut [[u64; NW]; 2],
    ) -> Result<(), ChunkError> {
        let err = ChunkError::Corrupt("hap_runs");
        if start + 2 > end || end > self.pat_bits {
            return Err(err);
        }
        let (start, end) = (self.pats_at + start, self.pats_at + end);
        let n_k = self.n_k as usize;
        let cw = self.cw as usize;
        // Modes and a sparse carrier count: one read.
        let head = bits_at(self.data, start, 2 + cw);
        let mut pos = start + 2;
        if head & 1 == 1 {
            if pos + n_k > end {
                return Err(err);
            }
            self.dense_into(pos, &mut m[0]);
            pos += n_k;
        } else {
            let c_n = (head >> 2) as usize;
            pos += cw;
            let stop = pos + c_n * self.b as usize;
            if stop > end {
                return Err(err);
            }
            self.sparse_into(pos, c_n, &mut m[0])?;
            pos = stop;
        }
        if head & 2 == 2 {
            if pos + n_k != end {
                return Err(err);
            }
            self.dense_into(pos, &mut m[1]);
        } else if pos != end {
            let (rem, b) = ((end - pos) as u32, self.b as u32);
            if rem % b != 0 {
                return Err(err);
            }
            self.sparse_into(pos, (rem / b) as usize, &mut m[1])?;
        }
        Ok(())
    }

    /// A dense part (`n_k` bits at `pos`) into `m`.
    #[inline(always)]
    fn dense_into<const NW: usize>(&self, pos: usize, m: &mut [u64; NW]) {
        let n_k = self.n_k as usize;
        for (wi, w) in m.iter_mut().enumerate() {
            *w = bits_at(
                self.data,
                pos + wi * 64,
                n_k.saturating_sub(wi * 64).min(64),
            );
        }
    }

    /// A sparse part (`n` ascending local indices of `b` bits at `pos`) into
    /// `m`, checked (each index below `n_k`, strictly ascending). Reads up
    /// to `57 / b` indices per load.
    #[inline(always)]
    fn sparse_into<const NW: usize>(
        &self,
        mut pos: usize,
        mut n: usize,
        m: &mut [u64; NW],
    ) -> Result<(), ChunkError> {
        let (b, per, n_k) = (self.b as usize, self.per_load as usize, self.n_k as usize);
        let bm = (1u64 << b) - 1;
        let mut next = 0usize;
        while n > 0 {
            let k = n.min(per);
            let mut v = bits_at(self.data, pos, k * b);
            for _ in 0..k {
                let i = (v & bm) as usize;
                v >>= b;
                // Strictly ascending; the last (largest) is checked below.
                if i < next {
                    return Err(ChunkError::Corrupt("hap_runs"));
                }
                next = i + 1;
                m[(i >> 6) & (NW - 1)] |= 1 << (i & 63);
            }
            pos += k * b;
            n -= k;
        }
        if next > n_k {
            return Err(ChunkError::Corrupt("hap_runs"));
        }
        Ok(())
    }

    /// Pattern `pid` (`1..=U_k`), checked: its local carrier and missing
    /// bit sets, `NW` (a power of two, `64 * NW >= n_k`) words each.
    #[inline(always)]
    pub fn decode<const NW: usize>(&self, pid: u32) -> Result<[[u64; NW]; 2], ChunkError> {
        debug_assert!(NW.is_power_of_two() && 64 * NW >= self.n_k as usize);
        let mut m = [[0; NW]; 2];
        let (start, end) = self.span(pid)?;
        self.decode_span(start, end, &mut m)?;
        Ok(m)
    }

    /// Every pattern of the window, checked, into `out` (`U_k * 2 * NW`
    /// words): pattern `p` at `(p - 1) * 2 * NW`, as [`Self::decode`]
    /// gives it (carriers, then missing).
    pub fn decode_all<const NW: usize>(&self, out: &mut [u64]) -> Result<(), ChunkError> {
        assert_eq!(out.len(), self.u as usize * 2 * NW);
        let w = self.w_ix as usize;
        let mut start = 0;
        for (p, o) in out.chunks_exact_mut(2 * NW).enumerate() {
            let end = bits_at(self.data, self.ix_at + p * w, w) as usize;
            let mut m = [[0; NW]; 2];
            self.decode_span(start, end, &mut m)?;
            o.copy_from_slice(m.as_flattened());
            start = end;
        }
        Ok(())
    }

    /// Pattern `pid` (`1..=U_k`) located and checked against the block.
    #[inline]
    pub fn locate(&self, pid: u32) -> Result<Located<'a>, ChunkError> {
        let err = ChunkError::Corrupt("hap_runs");
        if pid == 0 || pid > self.u {
            return Err(err);
        }
        let w = self.w_ix as usize;
        let end = bits_at(self.data, self.ix_at + (pid - 1) as usize * w, w) as usize;
        let start = if pid == 1 {
            0
        } else {
            bits_at(self.data, self.ix_at + (pid - 2) as usize * w, w) as usize
        };
        if start + 2 > end || end > self.pat_bits {
            return Err(err);
        }
        let (start, end) = (self.pats_at + start, self.pats_at + end);
        let n_k = self.n_k;
        let b = bw(n_k);
        let modes = bits_at(self.data, start, 2);
        let (c_dense, m_dense) = (modes & 1 == 1, modes & 2 == 2);
        let mut pos = start + 2;
        let (c_pos, c_n);
        if c_dense {
            (c_pos, c_n) = (pos, 0);
            pos += n_k as usize;
        } else {
            let cw = bw(n_k + 1);
            c_n = bits_at(self.data, pos, cw) as u32;
            c_pos = pos + cw;
            pos = c_pos + c_n as usize * b;
        }
        if pos > end {
            return Err(err);
        }
        let m_pos = pos;
        let m_n = if m_dense {
            if pos + n_k as usize != end {
                return Err(err);
            }
            0
        } else {
            let rem = end - pos;
            if rem % b != 0 {
                return Err(err);
            }
            (rem / b) as u32
        };
        Ok(Located {
            data: self.data,
            n_k,
            c_dense,
            c_pos,
            c_n,
            m_dense,
            m_pos,
            m_n,
        })
    }
}

impl<'a> DictView<'a> {
    /// Validate the offset table against `n_sites` and the section lengths.
    /// Blocks are checked when first read ([`Self::win`]), so opening a
    /// chunk touches only the table.
    pub fn parse(
        head: DictHead,
        table: &'a [u8],
        data: &'a [u8],
        n_sites: u32,
        n_haps: u32,
    ) -> Result<Self, ChunkError> {
        let err = ChunkError::Corrupt("hap_index");
        let log2_s = MIN_LOG2_S + (head.c >> 28) as u8;
        if head.c & ((1 << 28) - 1) != 0 || !(MIN_LOG2_S..=MAX_LOG2_S).contains(&log2_s) {
            return Err(ChunkError::Corrupt("header"));
        }
        let data_bytes = head.m;
        let n_win = (n_sites as usize).div_ceil(1usize << log2_s) as u32;
        if table.len() != table_bytes(n_win as usize) {
            return Err(err);
        }
        if data.len() != (data_bytes as usize).next_multiple_of(8) {
            return Err(ChunkError::Corrupt("hap_runs"));
        }
        let mut prev = 0u32;
        for k in 0..n_win as usize {
            let o = rd_u32(table, k * TABLE_ENTRY);
            if o < prev || o > data_bytes {
                return Err(err);
            }
            prev = o;
        }
        if n_win > 0 && rd_u32(table, 0) != 0 {
            return Err(err);
        }
        Ok(Self {
            table,
            data,
            n_sites,
            n_haps,
            log2_s,
            n_win,
            data_bytes,
        })
    }

    pub fn log2_s(&self) -> u8 {
        self.log2_s
    }

    pub fn n_win(&self) -> u32 {
        self.n_win
    }

    /// Words of the bitset [`Self::check_hap`] marks validated patterns in.
    pub fn valid_words(&self) -> usize {
        (self.n_win as usize * self.n_haps as usize).div_ceil(64)
    }

    /// Sites of the chunk (SNP class, then indel class).
    pub fn n_sites(&self) -> u32 {
        self.n_sites
    }

    #[inline]
    fn n_k(&self, win: u32) -> u32 {
        let s = 1u32 << self.log2_s;
        (self.n_sites - win * s).min(s)
    }

    /// Byte range (in the data section) of the blocks of windows
    /// `first..=last` (clamped to the dictionary), and the offset table's
    /// byte range. For prefetch planning.
    pub fn win_span(&self, first: u32, last: u32) -> Option<std::ops::Range<usize>> {
        let last = last.min(self.n_win.checked_sub(1)?);
        if first > last {
            return None;
        }
        let start = rd_u32(self.table, first as usize * TABLE_ENTRY) as usize;
        let end = if last + 1 < self.n_win {
            rd_u32(self.table, (last + 1) as usize * TABLE_ENTRY)
        } else {
            self.data_bytes
        } as usize;
        Some(start..end)
    }

    /// Window `win`'s block, its head checked against the block's length.
    #[inline(always)]
    pub fn win(&self, win: u32) -> Result<Win<'a>, ChunkError> {
        let err = ChunkError::Corrupt("hap_runs");
        if win >= self.n_win {
            return Err(err);
        }
        let k = win as usize;
        let start = rd_u32(self.table, k * TABLE_ENTRY) as usize;
        let end = if win + 1 < self.n_win {
            rd_u32(self.table, (k + 1) * TABLE_ENTRY)
        } else {
            self.data_bytes
        } as usize;
        let n_k = self.n_k(win);
        if start == end {
            return Ok(Win {
                data: self.data,
                n_k,
                u: 0,
                w_k: 0,
                ids_at: 0,
                ix_at: 0,
                w_ix: 0,
                pats_at: 0,
                pat_bits: 0,
                b: bw(n_k) as u8,
                cw: bw(n_k + 1) as u8,
                per_load: (57 / bw(n_k)) as u8,
            });
        }
        let at = start * 8;
        // The head is at most 44 bits: one read.
        let head = bits_at(self.data, at, HEAD_FIXED_BITS + 32);
        let (w_ix, w_k) = ((head & 63) as usize, (head >> 6 & 63) as usize);
        if !(1..=32).contains(&w_ix) || !(1..=32).contains(&w_k) {
            return Err(err);
        }
        let u = (head >> HEAD_FIXED_BITS & low_mask(w_k)) as u32;
        if u == 0 || u > self.n_haps || bit_len(u as u64) != w_k {
            return Err(err);
        }
        let ids_at = at + HEAD_FIXED_BITS + w_k;
        let ix_at = ids_at + self.n_haps as usize * w_k;
        let pats_at = ix_at + u as usize * w_ix;
        let pat_bits = bits_at(self.data, pats_at - w_ix, w_ix) as usize;
        if (pats_at + pat_bits).div_ceil(8) != start + (end - start) {
            return Err(err);
        }
        Ok(Win {
            data: self.data,
            n_k,
            u,
            w_k: w_k as u8,
            ids_at,
            ix_at,
            w_ix: w_ix as u8,
            pats_at,
            pat_bits,
            b: bw(n_k) as u8,
            cw: bw(n_k + 1) as u8,
            per_load: (57 / bw(n_k)) as u8,
        })
    }

    /// Validate every pattern of haplotype `hap` (both kinds): each window's
    /// id is at most `U_k` and each pattern's parts are well-formed. A
    /// pattern is validated once per `valid` (a zeroed bitset of
    /// [`Self::valid_words`] words shared by every haplotype of the chunk),
    /// so haplotypes sharing patterns validate them together. Racing
    /// threads may both validate a pattern: harmless.
    pub fn check_hap(&self, hap: u32, valid: &[AtomicU64]) -> Result<(), ChunkError> {
        for win in 0..self.n_win {
            let w = self.win(win)?;
            let pid = w.id(hap);
            if pid == 0 {
                continue;
            }
            if pid > w.u {
                return Err(ChunkError::Corrupt("hap_runs"));
            }
            let bit = win as usize * self.n_haps as usize + (pid - 1) as usize;
            let (wi, m) = (bit >> 6, 1u64 << (bit & 63));
            if valid[wi].load(Ordering::Relaxed) & m != 0 {
                continue;
            }
            let l = w.locate(pid)?;
            for kind in [CallKind::Carrier, CallKind::Missing] {
                l.for_each(kind, |_| {})?;
            }
            valid[wi].fetch_or(m, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Pattern id of haplotype `hap` in window `win` (0 = empty pattern).
    #[inline]
    pub fn pattern_id(&self, hap: u32, win: u32) -> Result<u32, ChunkError> {
        Ok(self.win(win)?.id(hap))
    }

    /// Call `f` with each window-local site index of pattern `pid` of window
    /// `win` for `kind`, ascending.
    pub fn for_each_local(
        &self,
        win: u32,
        pid: u32,
        kind: CallKind,
        f: impl FnMut(u32),
    ) -> Result<(), ChunkError> {
        let w = self.win(win)?;
        if pid == 0 {
            return Ok(());
        }
        w.locate(pid)?.for_each(kind, f)
    }

    /// [`Self::for_each_local`] for haplotype `hap`'s pattern of window `win`.
    pub fn for_each_hap(
        &self,
        win: u32,
        hap: u32,
        kind: CallKind,
        f: impl FnMut(u32),
    ) -> Result<(), ChunkError> {
        let w = self.win(win)?;
        match w.id(hap) {
            0 => Ok(()),
            pid => w.locate(pid)?.for_each(kind, f),
        }
    }

    /// Number of `kind` calls in pattern `pid` of window `win`.
    pub fn count(&self, win: u32, pid: u32, kind: CallKind) -> Result<u32, ChunkError> {
        let w = self.win(win)?;
        if pid == 0 {
            return Ok(0);
        }
        Ok(w.locate(pid)?.count(kind))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(carriers: Vec<u32>, missing: Vec<u32>) -> SiteIn {
        SiteIn {
            pos_off: 0,
            key: 0,
            cont_start: None,
            del_len: 0,
            carriers,
            missing,
            dup: 0,
        }
    }

    /// Per-hap membership tables from a view, as `(carrier, missing)[hap][site]`.
    fn decode_all(v: &DictView<'_>, n_sites: u32, n_haps: u32) -> Vec<(Vec<bool>, Vec<bool>)> {
        let s = 1u32 << v.log2_s();
        (0..n_haps)
            .map(|h| {
                let mut c = vec![false; n_sites as usize];
                let mut m = vec![false; n_sites as usize];
                for k in 0..v.n_win() {
                    let pid = v.pattern_id(h, k).unwrap();
                    v.for_each_local(k, pid, CallKind::Carrier, |i| {
                        c[(k * s + i) as usize] = true
                    })
                    .unwrap();
                    v.for_each_local(k, pid, CallKind::Missing, |i| {
                        m[(k * s + i) as usize] = true
                    })
                    .unwrap();
                    let nc = v.count(k, pid, CallKind::Carrier).unwrap();
                    let nm = v.count(k, pid, CallKind::Missing).unwrap();
                    let lo = (k * s) as usize;
                    let hi = ((k + 1) * s).min(n_sites) as usize;
                    assert_eq!(nc as usize, c[lo..hi].iter().filter(|&&x| x).count());
                    assert_eq!(nm as usize, m[lo..hi].iter().filter(|&&x| x).count());
                }
                (c, m)
            })
            .collect()
    }

    /// Sites from per-hap founder copies: hap h copies founder h % 4.
    fn founder_sites(n_sites: usize, n_haps: u32) -> Vec<SiteIn> {
        let mut x = 0x9e3779b97f4a7c15u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        (0..n_sites)
            .map(|j| {
                // state per founder: 0 ref, 1 carrier, 2 missing
                let st: Vec<u8> = (0..4)
                    .map(|_| match rnd() % 10 {
                        0..=2 => 1,
                        3 if j % 7 == 0 => 2,
                        _ => 0,
                    })
                    .collect();
                let pick = |want: u8| {
                    (0..n_haps)
                        .filter(|h| st[(h % 4) as usize] == want)
                        .collect()
                };
                site(pick(1), pick(2))
            })
            .collect()
    }

    #[test]
    fn roundtrip_every_window_size() {
        let n_haps = 64;
        let owned = founder_sites(300, n_haps);
        let sites: Vec<&SiteIn> = owned.iter().collect();
        for log2_s in DICT_LOG2_S {
            let (head, dir, data) = encode_dict(&sites, n_haps, log2_s);
            assert_eq!(dir.len() % 8, 0);
            assert_eq!(data.len() % 8, 0);
            let v = DictView::parse(head, &dir, &data, 300, n_haps).unwrap();
            assert_eq!(v.log2_s(), log2_s);
            let got = decode_all(&v, 300, n_haps);
            for (j, s) in owned.iter().enumerate() {
                for h in 0..n_haps {
                    assert_eq!(
                        got[h as usize].0[j],
                        s.carriers.contains(&h),
                        "c {log2_s} {j} {h}"
                    );
                    assert_eq!(
                        got[h as usize].1[j],
                        s.missing.contains(&h),
                        "m {log2_s} {j} {h}"
                    );
                }
            }
        }
    }

    #[test]
    fn hap_iteration_matches_pattern_iteration() {
        let n_haps = 64;
        let owned = founder_sites(300, n_haps);
        let sites: Vec<&SiteIn> = owned.iter().collect();
        for log2_s in DICT_LOG2_S {
            let (head, dir, data) = encode_dict(&sites, n_haps, log2_s);
            let v = DictView::parse(head, &dir, &data, 300, n_haps).unwrap();
            for h in 0..n_haps {
                for win in 0..v.n_win() {
                    for kind in [CallKind::Carrier, CallKind::Missing] {
                        let (mut a, mut b) = (vec![], vec![]);
                        v.for_each_hap(win, h, kind, |i| a.push(i)).unwrap();
                        let pid = v.pattern_id(h, win).unwrap();
                        v.for_each_local(win, pid, kind, |i| b.push(i)).unwrap();
                        assert_eq!(a, b);
                    }
                }
            }
        }
    }

    #[test]
    fn data_past_the_cap_errors() {
        let owned = founder_sites(300, 64);
        let sites: Vec<&SiteIn> = owned.iter().collect();
        let (head, _, data) = try_encode_dict_capped(&sites, 64, 6, u64::MAX).unwrap();
        let bits = 8 * head.m as u64;
        assert!(try_encode_dict_capped(&sites, 64, 6, bits).is_ok());
        // Past the cap the encoder stops early and errs, never finishing.
        let e = try_encode_dict_capped(&sites, 64, 6, bits / 4).unwrap_err();
        assert!(format!("{e:?}").contains("too large"), "{e:?}");
        assert!(data.len() as u64 * 8 >= bits);
    }

    #[test]
    fn ids_follow_first_appearance() {
        // haps: A, B, A, empty, C over 3 sites.
        let owned = [
            site(vec![0, 2], vec![]),
            site(vec![1], vec![4]),
            site(vec![0, 2, 4], vec![]),
        ];
        let sites: Vec<&SiteIn> = owned.iter().collect();
        let (head, dir, data) = encode_dict(&sites, 5, 5);
        let v = DictView::parse(head, &dir, &data, 3, 5).unwrap();
        let ids: Vec<u32> = (0..5).map(|h| v.pattern_id(h, 0).unwrap()).collect();
        assert_eq!(ids, [1, 2, 1, 0, 3]);
    }

    #[test]
    fn cost_matches_encoded_len() {
        let owned = founder_sites(300, 64);
        let sites: Vec<&SiteIn> = owned.iter().collect();
        for log2_s in DICT_LOG2_S {
            let (_head, dir, data) = encode_dict(&sites, 64, log2_s);
            assert_eq!(
                dict_cost_bits(&sites, 64, log2_s),
                8 * (dir.len() + data.len()) as u64,
                "log2_s {log2_s}"
            );
        }
    }

    #[test]
    fn encode_window_with_no_patterns() {
        let owned = [site(vec![], vec![]), site(vec![], vec![])];
        let sites: Vec<&SiteIn> = owned.iter().collect();
        let (head, dir, data) = encode_dict(&sites, 6, 5);
        assert!(data.is_empty());
        assert_eq!(head.m, 0, "an empty window has a zero-length block");
        let v = DictView::parse(head, &dir, &data, 2, 6).unwrap();
        assert!((0..6).all(|h| v.pattern_id(h, 0) == Ok(0)));
    }

    #[test]
    fn part_mode_ties_go_sparse() {
        // n_k = 8 sites -> bw(9) = 4, bw(8) = 3. One carrier costs 4 + 3 = 7 <
        // 8 dense; two carriers cost 4 + 6 = 10 > 8 dense; find a tie with
        // n_k = 7: bw(8) = 3, bw(7) = 3; one carrier = 6, dense 7; two = 9.
        // n_k = 10: bw(11) = 4, bw(10) = 4; one carrier = 8 < 10, two = 12.
        // n_k = 12: bw(13)=4, bw(12)=4; carriers c: 4 + 4c; c=2 -> 12 = n_k.
        let owned: Vec<SiteIn> = (0..12)
            .map(|j| site(if j < 2 { vec![0] } else { vec![] }, vec![]))
            .collect();
        let sites: Vec<&SiteIn> = owned.iter().collect();
        let (head, dir, data) = encode_dict(&sites, 1, 5);
        let v = DictView::parse(head, &dir, &data, 12, 1).unwrap();
        let l = v.win(0).unwrap().locate(1).unwrap();
        assert!(!l.c_dense, "tie must be sparse");
        assert_eq!(l.c_n, 2);
        // Three carriers (16 > 12) go dense.
        let owned: Vec<SiteIn> = (0..12)
            .map(|j| site(if j < 3 { vec![0] } else { vec![] }, vec![]))
            .collect();
        let sites: Vec<&SiteIn> = owned.iter().collect();
        let (head, dir, data) = encode_dict(&sites, 1, 5);
        let v = DictView::parse(head, &dir, &data, 12, 1).unwrap();
        assert!(v.win(0).unwrap().locate(1).unwrap().c_dense);
    }
}
