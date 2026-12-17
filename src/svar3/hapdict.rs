//! Per-window shared haplotype pattern dictionary for SVAR3 chunks
//! (hap-dictionary spec §4, §5.2, §5.3).
//!
//! A chunk's sites (SNP class, then indel class) are cut into windows of
//! `S = 1 << log2_s` consecutive site indices. Per window, each haplotype's
//! (carrier set, missing set) is a *pattern*; the empty pattern is id 0 and not
//! stored, other distinct patterns get ids `1..=U_k` by first appearance.
//!
//! Layout deviation from the spec text: the 4 zero bytes at directory offset 12
//! hold `data_bits` (exact bit length of the data section before padding).
//! The last pattern of the last window may end in a sparse missing list whose
//! count is implied by the pattern's end, so the end must be exact.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use super::chunk::{CallKind, ChunkError, SiteIn};
use super::pack::BitWriter;
use super::route::site_index_width;
use super::site_table::{rd_u32, word_at};

/// Required chunk flag bit 0.
pub const FLAG_HAP_DICT: u16 = 1;
/// Window sizes (log2) the writer considers.
pub const DICT_LOG2_S: [u8; 4] = [5, 6, 7, 8];

const MIN_LOG2_S: u8 = 5;
const MAX_LOG2_S: u8 = 9;
const DIR_HEADER: usize = 16;
const DIR_ENTRY: usize = 16;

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

#[inline]
fn bits_at(bytes: &[u8], bit: usize, width: usize) -> u64 {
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

    /// Width of the pattern-index entries (largest start offset).
    fn w_ix(&self) -> usize {
        if self.pats.is_empty() {
            0
        } else {
            bit_len((self.pat_bits() - self.pats.last().unwrap().bits) as u64).max(1)
        }
    }

    fn bits(&self) -> usize {
        self.pats.len() * self.w_ix() + self.pat_bits()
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

fn dir_bytes(n_win: usize) -> usize {
    (DIR_HEADER + DIR_ENTRY * n_win).next_multiple_of(8)
}

/// Exact bits of directory + id rows + data, padding included.
pub fn dict_cost_bits(sites: &[&SiteIn], n_haps: u32, log2_s: u8) -> u64 {
    let n_win = sites.len().div_ceil(1usize << log2_s);
    let (mut row_bits, mut data_bits) = (0u64, 0u64);
    for_each_window(sites, n_haps, log2_s, |w| {
        row_bits += w.w_k() as u64;
        data_bits += w.bits() as u64;
    });
    8 * dir_bytes(n_win) as u64
        + (row_bits * n_haps as u64).div_ceil(64) * 64
        + data_bits.div_ceil(64) * 64
}

/// Encode the dictionary: `(directory section, data section)`, each padded to
/// 8 bytes. The directory section includes the pattern-id rows.
pub fn encode_dict(sites: &[&SiteIn], n_haps: u32, log2_s: u8) -> (Vec<u8>, Vec<u8>) {
    assert!((MIN_LOG2_S..=MAX_LOG2_S).contains(&log2_s));
    let n_win = sites.len().div_ceil(1usize << log2_s);
    let mut entries = Vec::with_capacity(n_win * DIR_ENTRY);
    let mut ids: Vec<(Vec<u32>, usize)> = Vec::with_capacity(n_win);
    let mut data = BitWriter::default();
    let mut row_off = 0u32;
    for_each_window(sites, n_haps, log2_s, |w| {
        let (w_k, w_ix) = (w.w_k(), w.w_ix());
        entries.extend_from_slice(&u32::try_from(data.n_bits).unwrap().to_le_bytes());
        entries.extend_from_slice(&row_off.to_le_bytes());
        entries.extend_from_slice(&(w.pats.len() as u32).to_le_bytes());
        entries.extend_from_slice(&[w_k as u8, w_ix as u8, 0, 0]);
        row_off += w_k as u32;
        let mut start = 0u64;
        for p in &w.pats {
            data.push(start, w_ix);
            start += p.bits as u64;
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
        ids.push((w.ids.clone(), w_k));
        // pad each window to its exact length only (no padding between windows)
    });
    let row_bits = row_off;
    let mut rows = BitWriter::default();
    for h in 0..n_haps as usize {
        for (win_ids, w_k) in &ids {
            rows.push(win_ids[h] as u64, *w_k);
        }
    }
    let mut dir = Vec::with_capacity(dir_bytes(n_win));
    dir.push(log2_s);
    dir.extend_from_slice(&[0; 3]);
    dir.extend_from_slice(&(n_win as u32).to_le_bytes());
    dir.extend_from_slice(&row_bits.to_le_bytes());
    dir.extend_from_slice(&u32::try_from(data.n_bits).unwrap().to_le_bytes());
    dir.extend_from_slice(&entries);
    dir.resize(dir_bytes(n_win), 0);
    for w in &rows.words {
        dir.extend_from_slice(&w.to_le_bytes());
    }
    let data_bytes = data.words.iter().flat_map(|w| w.to_le_bytes()).collect();
    (dir, data_bytes)
}

// --------------------------------------------------------------------- reader

/// Zero-copy view over a dictionary directory + data pair.
#[derive(Debug, Clone, Copy)]
pub struct DictView<'a> {
    dir: &'a [u8],
    data: &'a [u8],
    n_sites: u32,
    n_haps: u32,
    log2_s: u8,
    n_win: u32,
    row_bits: u32,
    data_bits: u32,
    /// Byte offset of the pattern-id rows in `dir`.
    rows_at: usize,
}

/// A located pattern: bit positions of each part in the data section.
struct Located {
    n_k: u32,
    c_dense: bool,
    c_pos: usize,
    /// Sparse carrier count (unused when dense).
    c_n: u32,
    m_dense: bool,
    m_pos: usize,
    /// Sparse missing count (unused when dense).
    m_n: u32,
}

impl<'a> DictView<'a> {
    /// Validate the directory against `n_sites` / `n_haps` and the section
    /// lengths.
    pub fn parse(
        dir: &'a [u8],
        data: &'a [u8],
        n_sites: u32,
        n_haps: u32,
    ) -> Result<Self, ChunkError> {
        let err = ChunkError::Corrupt("hap_index");
        if dir.len() < DIR_HEADER {
            return Err(err);
        }
        let log2_s = dir[0];
        if !(MIN_LOG2_S..=MAX_LOG2_S).contains(&log2_s) || dir[1..4] != [0; 3] {
            return Err(err);
        }
        let n_win = rd_u32(dir, 4);
        let row_bits = rd_u32(dir, 8);
        let data_bits = rd_u32(dir, 12);
        if n_win as usize != (n_sites as usize).div_ceil(1usize << log2_s) {
            return Err(err);
        }
        let rows_at = dir_bytes(n_win as usize);
        let row_words = (row_bits as u64 * n_haps as u64).div_ceil(64);
        if dir.len() as u64 != rows_at as u64 + row_words * 8 {
            return Err(err);
        }
        if data.len() as u64 != (data_bits as u64).div_ceil(64) * 8 {
            return Err(ChunkError::Corrupt("hap_runs"));
        }
        let (mut row_off, mut data_off) = (0u32, 0u32);
        for k in 0..n_win as usize {
            let e = &dir[DIR_HEADER + k * DIR_ENTRY..][..DIR_ENTRY];
            let (d, r, u) = (rd_u32(e, 0), rd_u32(e, 4), rd_u32(e, 8));
            let (w_k, w_ix) = (e[12] as usize, e[13] as usize);
            let want_w = if u == 0 { 0 } else { bit_len(u as u64) };
            if d != data_off || r != row_off || u > n_haps || w_k != want_w || e[14..16] != [0; 2] {
                return Err(err);
            }
            if (u == 0) != (w_ix == 0) || w_ix > 32 {
                return Err(err);
            }
            let next = if k + 1 < n_win as usize {
                rd_u32(dir, DIR_HEADER + (k + 1) * DIR_ENTRY)
            } else {
                data_bits
            };
            // Window must at least hold its index.
            if (next as u64) < d as u64 + u as u64 * w_ix as u64 {
                return Err(err);
            }
            data_off = next;
            row_off += w_k as u32;
        }
        if row_off != row_bits {
            return Err(err);
        }
        Ok(Self {
            dir,
            data,
            n_sites,
            n_haps,
            log2_s,
            n_win,
            row_bits,
            data_bits,
            rows_at,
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

    /// Validate every pattern of haplotype `hap` (both kinds): each window's
    /// id is at most `U_k` and each pattern's parts are well-formed. A
    /// pattern is validated once per `valid` (a zeroed bitset of
    /// [`Self::valid_words`] words shared by every haplotype of the chunk),
    /// so haplotypes sharing patterns validate them together. Racing
    /// threads may both validate a pattern: harmless.
    pub fn check_hap(&self, hap: u32, valid: &[AtomicU64]) -> Result<(), ChunkError> {
        for win in 0..self.n_win {
            let pid = self.pattern_id(hap, win);
            if pid == 0 {
                continue;
            }
            if pid > rd_u32(self.entry(win), 8) {
                return Err(ChunkError::Corrupt("hap_runs"));
            }
            let bit = win as usize * self.n_haps as usize + (pid - 1) as usize;
            let (w, m) = (bit >> 6, 1u64 << (bit & 63));
            if valid[w].load(Ordering::Relaxed) & m != 0 {
                continue;
            }
            for kind in [CallKind::Carrier, CallKind::Missing] {
                self.for_each_local(win, pid, kind, |_| {})?;
            }
            valid[w].fetch_or(m, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Sites of the chunk (SNP class, then indel class).
    pub fn n_sites(&self) -> u32 {
        self.n_sites
    }

    #[inline]
    fn entry(&self, win: u32) -> &'a [u8] {
        &self.dir[DIR_HEADER + win as usize * DIR_ENTRY..][..DIR_ENTRY]
    }

    #[inline]
    fn n_k(&self, win: u32) -> u32 {
        let s = 1u32 << self.log2_s;
        (self.n_sites - win * s).min(s)
    }

    /// Pattern id of haplotype `hap` in window `win` (0 = empty pattern).
    #[inline]
    pub fn pattern_id(&self, hap: u32, win: u32) -> u32 {
        let e = self.entry(win);
        let w_k = e[12] as usize;
        let bit = hap as usize * self.row_bits as usize + rd_u32(e, 4) as usize;
        bits_at(&self.dir[self.rows_at..], bit, w_k) as u32
    }

    fn locate(&self, win: u32, pid: u32) -> Result<Located, ChunkError> {
        let err = ChunkError::Corrupt("hap_runs");
        let e = self.entry(win);
        let (d, u, w_ix) = (rd_u32(e, 0) as usize, rd_u32(e, 8), e[13] as usize);
        if pid == 0 || pid > u {
            return Err(err);
        }
        let end_win = if win + 1 < self.n_win {
            rd_u32(self.entry(win + 1), 0) as usize
        } else {
            self.data_bits as usize
        };
        let base = d + u as usize * w_ix;
        let at = |p: u32| base + bits_at(self.data, d + (p - 1) as usize * w_ix, w_ix) as usize;
        let start = at(pid);
        let end = if pid < u { at(pid + 1) } else { end_win };
        if start < base || start + 2 > end || end > end_win {
            return Err(err);
        }
        let n_k = self.n_k(win);
        let b = bw(n_k);
        let c_dense = bits_at(self.data, start, 1) == 1;
        let m_dense = bits_at(self.data, start + 1, 1) == 1;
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
            n_k,
            c_dense,
            c_pos,
            c_n,
            m_dense,
            m_pos,
            m_n,
        })
    }

    /// Call `f` with each window-local site index of pattern `pid` of window
    /// `win` for `kind`, ascending.
    pub fn for_each_local(
        &self,
        win: u32,
        pid: u32,
        kind: CallKind,
        mut f: impl FnMut(u32),
    ) -> Result<(), ChunkError> {
        if pid == 0 {
            return Ok(());
        }
        let l = self.locate(win, pid)?;
        let (dense, pos, n) = match kind {
            CallKind::Carrier => (l.c_dense, l.c_pos, l.c_n),
            CallKind::Missing => (l.m_dense, l.m_pos, l.m_n),
        };
        if dense {
            // Word at a time, set bits by trailing zeros.
            let mut i = 0u32;
            while i < l.n_k {
                let take = (l.n_k - i).min(64);
                let mut w = bits_at(self.data, pos + i as usize, take as usize);
                while w != 0 {
                    f(i + w.trailing_zeros());
                    w &= w - 1;
                }
                i += take;
            }
            return Ok(());
        }
        let b = bw(l.n_k);
        let mut prev: Option<u32> = None;
        for j in 0..n as usize {
            let i = bits_at(self.data, pos + j * b, b) as u32;
            if i >= l.n_k || prev.is_some_and(|p| i <= p) {
                return Err(ChunkError::Corrupt("hap_runs"));
            }
            prev = Some(i);
            f(i);
        }
        Ok(())
    }

    /// Number of `kind` calls in pattern `pid` of window `win`.
    pub fn count(&self, win: u32, pid: u32, kind: CallKind) -> Result<u32, ChunkError> {
        if pid == 0 {
            return Ok(0);
        }
        let l = self.locate(win, pid)?;
        let (dense, pos, n) = match kind {
            CallKind::Carrier => (l.c_dense, l.c_pos, l.c_n),
            CallKind::Missing => (l.m_dense, l.m_pos, l.m_n),
        };
        if !dense {
            return Ok(n);
        }
        let mut total = 0;
        let mut i = 0usize;
        while i < l.n_k as usize {
            let take = (l.n_k as usize - i).min(64);
            total += bits_at(self.data, pos + i, take).count_ones();
            i += take;
        }
        Ok(total)
    }
}

/// A per-call memo of decoded (window, pattern, kind) membership masks
/// (hap-dictionary spec §5.4): a probe of site `idx` for haplotype `h` decodes
/// the pattern of `h` in `idx`'s window once, as a bitmask over the window's
/// local sites, and every other probe of that (window, pattern, kind), by `h`
/// or by any haplotype with the same id, is a bit test. Only for runs already
/// validated in full (a malformed pattern reads as empty here).
///
/// Create one per chunk and call (the tables are chunk-local, sized from the
/// first dictionary probed); call [`Self::next_hap`] between haplotypes.
#[derive(Default)]
pub struct DictMemo {
    /// Prefix sums of the windows' pattern counts (`n_win + 1` entries): the
    /// table index of (window, id) is `base[window] + id - 1`.
    base: Vec<u32>,
    /// Per window: bit offset of its id in a row, and the id width.
    row_off: Vec<u32>,
    w_k: Vec<u8>,
    /// Per kind, per (window, id): mask index + 1, 0 = not decoded yet.
    slots: [Vec<u32>; 2],
    masks: Vec<[u64; 8]>,
    /// Per kind: (window, mask index + 1 or 0 for the empty pattern) of the
    /// current haplotype's last probe.
    cur: [Option<(u32, u32)>; 2],
}

impl DictMemo {
    /// Forget the current haplotype's window (the shared masks stay).
    #[inline]
    pub fn next_hap(&mut self) {
        self.cur = [None; 2];
    }

    fn init(&mut self, d: &DictView<'_>) {
        let mut acc = 0u32;
        self.base.reserve(d.n_win as usize + 1);
        for w in 0..d.n_win {
            self.base.push(acc);
            let e = d.entry(w);
            self.row_off.push(rd_u32(e, 4));
            self.w_k.push(e[12]);
            acc += rd_u32(e, 8);
        }
        self.base.push(acc);
        self.slots = [vec![0; acc as usize], vec![0; acc as usize]];
    }

    /// Whether haplotype `hap` has a `kind` call at site `idx`.
    #[inline]
    pub fn has(&mut self, d: &DictView<'_>, hap: u32, kind: CallKind, idx: u32) -> bool {
        if idx >= d.n_sites {
            return false;
        }
        let k = kind as usize;
        let s = d.log2_s;
        let (win, local) = (idx >> s, (idx & ((1 << s) - 1)) as usize);
        let slot = match self.cur[k] {
            Some((w, slot)) if w == win => slot,
            _ => {
                let slot = self.slot(d, hap, kind, win);
                self.cur[k] = Some((win, slot));
                slot
            }
        };
        slot != 0 && self.masks[slot as usize - 1][local >> 6] >> (local & 63) & 1 == 1
    }

    /// Mask index + 1 of `hap`'s pattern in `win` for `kind`, 0 if empty.
    fn slot(&mut self, d: &DictView<'_>, hap: u32, kind: CallKind, win: u32) -> u32 {
        if self.base.is_empty() {
            self.init(d);
        }
        let bit = hap as usize * d.row_bits as usize + self.row_off[win as usize] as usize;
        let pid = bits_at(&d.dir[d.rows_at..], bit, self.w_k[win as usize] as usize) as u32;
        if pid == 0 {
            return 0;
        }
        let at = (self.base[win as usize] + pid - 1) as usize;
        // An id past `U_k` (corrupt, or a probe without a prior check) reads
        // as empty.
        if at >= self.base[win as usize + 1] as usize {
            return 0;
        }
        let k = kind as usize;
        if self.slots[k][at] != 0 {
            return self.slots[k][at];
        }
        let mut m = [0u64; 8];
        // Validated in full before: an error leaves a partial mask.
        let _ = d.for_each_local(win, pid, kind, |i| m[(i >> 6) as usize] |= 1 << (i & 63));
        self.masks.push(m);
        self.slots[k][at] = self.masks.len() as u32;
        self.masks.len() as u32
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
                    let pid = v.pattern_id(h, k);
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
            let (dir, data) = encode_dict(&sites, n_haps, log2_s);
            assert_eq!(dir.len() % 8, 0);
            assert_eq!(data.len() % 8, 0);
            let v = DictView::parse(&dir, &data, 300, n_haps).unwrap();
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
    fn memo_matches_decode() {
        let n_haps = 64;
        let owned = founder_sites(300, n_haps);
        let sites: Vec<&SiteIn> = owned.iter().collect();
        for log2_s in DICT_LOG2_S {
            let (dir, data) = encode_dict(&sites, n_haps, log2_s);
            let v = DictView::parse(&dir, &data, 300, n_haps).unwrap();
            let want = decode_all(&v, 300, n_haps);
            let mut memo = DictMemo::default();
            for h in 0..n_haps {
                memo.next_hap();
                // ascending probes, then past the end
                for j in 0..=300u32 {
                    let (c, m) = (
                        memo.has(&v, h, CallKind::Carrier, j),
                        memo.has(&v, h, CallKind::Missing, j),
                    );
                    let w = want[h as usize].clone();
                    assert_eq!(c, j < 300 && w.0[j as usize], "c {log2_s} {h} {j}");
                    assert_eq!(m, j < 300 && w.1[j as usize], "m {log2_s} {h} {j}");
                }
            }
        }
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
        let (dir, data) = encode_dict(&sites, 5, 5);
        let v = DictView::parse(&dir, &data, 3, 5).unwrap();
        let ids: Vec<u32> = (0..5).map(|h| v.pattern_id(h, 0)).collect();
        assert_eq!(ids, [1, 2, 1, 0, 3]);
    }

    #[test]
    fn cost_matches_encoded_len() {
        let owned = founder_sites(300, 64);
        let sites: Vec<&SiteIn> = owned.iter().collect();
        for log2_s in DICT_LOG2_S {
            let (dir, data) = encode_dict(&sites, 64, log2_s);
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
        let (dir, data) = encode_dict(&sites, 6, 5);
        assert!(data.is_empty());
        assert_eq!(rd_u32(&dir, 8), 0, "row_bits");
        assert_eq!(rd_u32(&dir, DIR_HEADER + 8), 0, "U_k");
        assert_eq!(dir[DIR_HEADER + 12], 0, "w_k");
        let v = DictView::parse(&dir, &data, 2, 6).unwrap();
        assert!((0..6).all(|h| v.pattern_id(h, 0) == 0));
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
        let (dir, data) = encode_dict(&sites, 1, 5);
        let v = DictView::parse(&dir, &data, 12, 1).unwrap();
        let l = v.locate(0, 1).unwrap();
        assert!(!l.c_dense, "tie must be sparse");
        assert_eq!(l.c_n, 2);
        // Three carriers (16 > 12) go dense.
        let owned: Vec<SiteIn> = (0..12)
            .map(|j| site(if j < 3 { vec![0] } else { vec![] }, vec![]))
            .collect();
        let sites: Vec<&SiteIn> = owned.iter().collect();
        let (dir, data) = encode_dict(&sites, 1, 5);
        let v = DictView::parse(&dir, &data, 12, 1).unwrap();
        assert!(v.locate(0, 1).unwrap().c_dense);
    }
}
