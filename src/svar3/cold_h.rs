//! Cold codec H: hap-major call lists (cold design §5.2).
//!
//! # Step 0 audit: what the callset site list determines
//!
//! The writer builds each hot row at `write.rs::encode_block` from a tile
//! site `s`: `pos_off = s.pos - tile_start`, `key`, `cont_start`, `del_len`,
//! `dup`, then the carrier/missing calls. For a chunk row that is the
//! original site at callset-list row `r` (or the original of a continuation
//! row):
//!
//! - `pos`, `key`: `pos_at(r)`, `key_at(r)`. `pos_off = pos - tile_start`.
//! - `dup`: `r - first_row_of(pos, key)` (the list keeps duplicates in order).
//! - `cont_start` (continuation rows only): `pos_at(r) - tile_start`, and the
//!   row's `pos_off` is 0.
//! - `del_len`: NOT in the list. The tiler sets it to
//!   `svar2_codec::deletion_len(key)` for indels (0 for SNPs); continuation
//!   rows copy their original's. It is a function of `key`, but only by the
//!   tiler's convention, so H stores the exceptions (rows whose `del_len`
//!   differs from that rule) as an extras column. On real stores it is empty
//!   (zero bytes), and H stays a bijection for any hot chunk.
//! - Routing, counts, sub-index, `max_del`, `cont_reach`: rebuilt by the hot
//!   encoder.
//!
//! The chunk's rows are therefore stored as site-list row numbers; the calls,
//! missing calls and FORMAT values are the only content.
//!
//! # Stored layout
//!
//! `flags u8` (bit 0: a missing column follows; bit 1: the hot chunk is a
//! hap-dictionary chunk, with window `log2_s = MIN_LOG2_S + bits 2..5`; bits
//! 5..8 are reserved: the encoder writes them as 0 and the decoder returns a
//! corruption error if any is set), then LEB128 `n_haps`,
//! `n_snp`, `n_orig` (non-continuation indel rows), `n_cont`, `n_fields`,
//! then each column's raw and stored byte lengths, then the columns back to
//! back. Columns, in order: sites, calls, missing (iff flagged), one per
//! FORMAT field, extras. Each is zstd of its raw bytes; length 0 means an
//! empty column (no zstd frame). Sites, calls, missing and extras are LEB128
//! streams. A field column (empty iff the chunk has no carrier calls) holds
//! one staged value per carrier call, in calls-column order, in one of two
//! codings, whichever compresses smaller ([`field_column`]): plain (int as
//! zigzag LEB128, float as its 4 little-endian bytes) or a dictionary of the
//! distinct values plus a fixed-width index per call. A dictionary wins where
//! few values repeat (GDC's VAF: about 700 distinct per chunk), and it
//! decodes without inflating 4 bytes a call.

use super::chunk::{
    CallKind, ChunkError, ChunkView, Class, HapCalls, HapCoding, SiteIn, encode_hap_major,
};
use super::cold::MAX_HOT;
use super::hapdict::{MAX_LOG2_S, MIN_LOG2_S};
use super::sitelist::SiteList;

/// Rows `base..base + rows.len()` of a site list as plain `(pos, key)`:
/// the part of a list the decoder may read without touching the compact
/// form. A row outside the window is read from the compact list.
#[derive(Debug, Clone, Copy)]
pub struct PlainWindow<'a> {
    pub base: usize,
    pub rows: &'a [(u32, u32)],
}

impl<'a> PlainWindow<'a> {
    /// A whole list.
    pub fn whole(rows: &'a [(u32, u32)]) -> Self {
        PlainWindow { base: 0, rows }
    }

    /// Row `row`, if in the window.
    fn get(&self, row: usize) -> Option<(u32, u32)> {
        self.rows.get(row.checked_sub(self.base)?).copied()
    }
}

/// Per-chunk context H needs from the store: the chunk's callset site lists
/// and what the caller knows about the chunk.
pub struct HCtx<'a> {
    pub snp: SiteList<'a>,
    pub indel: SiteList<'a>,
    /// The lists as plain rows when the decoder may use them.
    pub snp_rows: Option<PlainWindow<'a>>,
    pub indel_rows: Option<PlainWindow<'a>>,
    pub tile_start: u32,
    pub ploidy: u8,
    pub format_is_float: &'a [bool],
}

/// Limits on a stored chunk's header (untrusted input), far above any real
/// chunk: haps in a block, sites in a chunk, FORMAT fields, and the total
/// decoded bytes of all columns.
const MAX_HAPS: u32 = 1 << 22;
const MAX_SITES: u32 = 1 << 22;
const MAX_FIELDS: usize = 64;
/// Bound on `n_sites * (n_fields + 1)`: the per-site vectors `h_decode` builds.
const MAX_SITE_VECS: u64 = 1 << 24;
const MAX_RAW_TOTAL: u64 = 1 << 28;
/// Cap on a field column's raw bytes: `FIELD_CAP_PER_CALL` per possible call
/// (a dictionary entry of up to 5 bytes plus a 4-byte index) and a head.
const FIELD_CAP_PER_CALL: u64 = 9;
const FIELD_CAP_HEAD: u64 = 6;
/// Field column codings (first raw byte of a non-empty field column).
const FIELD_PLAIN: u8 = 0;
const FIELD_DICT: u8 = 1;

fn bad(what: &'static str) -> ChunkError {
    ChunkError::Corrupt(what)
}

fn put(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            buf.push(b);
            return;
        }
        buf.push(b | 0x80);
    }
}

/// LEB128 reader over one decoded column. Refuses non-canonical (padded)
/// varints: every column is written by [`put`], which emits the shortest form.
struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Rd<'a> {
    fn new(b: &'a [u8]) -> Self {
        Rd { b, at: 0 }
    }

    fn u64(&mut self) -> Result<u64, ChunkError> {
        let mut v = 0u64;
        for shift in (0..70).step_by(7) {
            let &b = self.b.get(self.at).ok_or(bad("h: truncated column"))?;
            self.at += 1;
            let part = (b & 0x7f) as u64;
            if shift == 63 && part > 1 || shift > 63 {
                return Err(bad("h: varint overflow"));
            }
            v |= part << shift;
            if b & 0x80 == 0 {
                // The writer ([`put`]) never emits a final group of 0 after
                // a continuation, so a padded varint is a corrupt column.
                if b == 0 && shift > 0 {
                    return Err(bad("h: non-canonical varint"));
                }
                return Ok(v);
            }
        }
        Err(bad("h: varint overflow"))
    }

    fn u32(&mut self) -> Result<u32, ChunkError> {
        u32::try_from(self.u64()?).map_err(|_| bad("h: value exceeds u32"))
    }

    fn done(&self) -> Result<(), ChunkError> {
        (self.at == self.b.len())
            .then_some(())
            .ok_or(bad("h: trailing bytes"))
    }
}

fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

fn unzigzag(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

fn zip(raw: &[u8], level: i32) -> Result<Vec<u8>, ChunkError> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    zstd::bulk::compress(raw, level).map_err(|_| bad("h: zstd"))
}

/// Decompress to exactly `raw_len` bytes (declared in the header and capped
/// by the caller), so a bomb cannot allocate more than that.
fn unzip(stored: &[u8], raw_len: usize) -> Result<Vec<u8>, ChunkError> {
    if stored.is_empty() || raw_len == 0 {
        return (stored.is_empty() && raw_len == 0)
            .then(Vec::new)
            .ok_or(bad("h: empty column mismatch"));
    }
    let out = zstd::bulk::decompress(stored, raw_len).map_err(|_| bad("h: zstd"))?;
    (out.len() == raw_len)
        .then_some(out)
        .ok_or(bad("h: column length mismatch"))
}

/// The decoded columns of a stored H chunk.
#[derive(Debug, Default)]
struct Raw {
    n_haps: u32,
    n_snp: u32,
    n_orig: u32,
    n_cont: u32,
    sites: Vec<u8>,
    calls: Vec<u8>,
    /// `Some` iff the chunk has missing calls (the flag bit).
    missing: Option<Vec<u8>>,
    fields: Vec<Vec<u8>>,
    extras: Vec<u8>,
    /// The hot chunk's haplotype coding, rebuilt verbatim by `h_decode`.
    coding: HapCoding,
}

/// Whether the H-stored chunk `stored` was a hap-dictionary chunk (flag bit
/// 1), without parsing it.
pub fn stored_is_dict(stored: &[u8]) -> bool {
    stored.first().is_some_and(|f| f & 2 != 0)
}

impl Raw {
    fn pack(&self, level: i32) -> Result<Vec<u8>, ChunkError> {
        let mut cols = vec![zip(&self.sites, level)?, zip(&self.calls, level)?];
        if let Some(m) = &self.missing {
            cols.push(zip(m, level)?);
        }
        for f in &self.fields {
            cols.push(zip(f, level)?);
        }
        cols.push(zip(&self.extras, level)?);
        let raws: Vec<&[u8]> = [&self.sites[..], &self.calls[..]]
            .into_iter()
            .chain(self.missing.as_deref())
            .chain(self.fields.iter().map(|f| &f[..]))
            .chain([&self.extras[..]])
            .collect();
        let coding_bits = match self.coding {
            HapCoding::Legacy => 0,
            HapCoding::Dict { log2_s } => 2 | ((log2_s - MIN_LOG2_S) << 2),
        };
        let mut out = vec![self.missing.is_some() as u8 | coding_bits];
        for v in [
            self.n_haps,
            self.n_snp,
            self.n_orig,
            self.n_cont,
            self.fields.len() as u32,
        ] {
            put(&mut out, v as u64);
        }
        for (c, raw) in cols.iter().zip(&raws) {
            put(&mut out, raw.len() as u64);
            put(&mut out, c.len() as u64);
        }
        for c in &cols {
            out.extend_from_slice(c);
        }
        Ok(out)
    }

    fn parse(stored: &[u8]) -> Result<Self, ChunkError> {
        let (&flags, rest) = stored.split_first().ok_or(bad("h: empty"))?;
        // Bit 1 marks a hap-dictionary chunk, bits 2..5 its window size;
        // bits 5..8 are reserved.
        let coding = match flags >> 1 {
            0 => HapCoding::Legacy,
            f if f & 1 == 1 && f >> 1 <= MAX_LOG2_S - MIN_LOG2_S => HapCoding::Dict {
                log2_s: MIN_LOG2_S + (f >> 1),
            },
            _ => return Err(bad("h: reserved flag bits set")),
        };
        let has_missing = flags & 1 == 1;
        let mut r = Rd::new(rest);
        let mut raw = Raw {
            n_haps: r.u32()?,
            n_snp: r.u32()?,
            n_orig: r.u32()?,
            n_cont: r.u32()?,
            coding,
            ..Raw::default()
        };
        let n_fields = r.u32()? as usize;
        if n_fields > 0 && matches!(coding, HapCoding::Dict { .. }) {
            return Err(bad("h: dictionary chunk with FORMAT fields"));
        }
        let n_sites = (raw.n_snp as u64) + raw.n_orig as u64 + raw.n_cont as u64;
        if raw.n_haps > MAX_HAPS
            || n_sites > MAX_SITES as u64
            || n_fields > MAX_FIELDS
            || n_sites * (n_fields as u64 + 1) > MAX_SITE_VECS
        {
            return Err(bad("h: header counts"));
        }
        if let HapCoding::Dict { log2_s } = coding {
            // Re-encoding costs O(windows x haps) even for empty windows, and
            // the header alone sizes it. A real dictionary chunk has at least
            // one call per window (sites without calls are not stored), and
            // every non-empty window spends >= 1 id bit per hap, so
            // windows x haps is at most the hot chunk's bits, 8 * MAX_HOT.
            // Worst case left: n_haps = 2^22, log2_s = 9 allows about 2^35
            // word ops and about 512 MB of `for_each_window` scratch.
            let n_win = n_sites.div_ceil(1u64 << log2_s);
            if n_win * raw.n_haps as u64 > 8 * MAX_HOT {
                return Err(bad("h: dictionary window count"));
            }
        }
        // Tight cap per column: a varint is at most 5 bytes.
        let calls = n_sites * raw.n_haps as u64;
        let caps: Vec<u64> = [5 * n_sites, 5 * (calls + raw.n_haps as u64)]
            .into_iter()
            .chain(has_missing.then_some(5 * (calls + raw.n_haps as u64)))
            .chain((0..n_fields).map(|_| FIELD_CAP_PER_CALL * calls + FIELD_CAP_HEAD))
            .chain([10 * n_sites])
            .collect();
        let mut total = 0u64;
        let lens = caps
            .iter()
            .map(|&cap| {
                let (raw_len, len) = (r.u64()?, r.u64()?);
                total += raw_len.min(MAX_RAW_TOTAL + 1);
                if raw_len > cap || total > MAX_RAW_TOTAL {
                    return Err(bad("h: column size"));
                }
                Ok((raw_len as usize, len))
            })
            .collect::<Result<Vec<_>, ChunkError>>()?;
        let mut at = r.at;
        let mut cols = lens.into_iter().map(|(raw_len, l)| {
            let end = usize::try_from(l)
                .ok()
                .and_then(|l| at.checked_add(l))
                .filter(|&e| e <= rest.len())
                .ok_or(bad("h: column past end"))?;
            let c = unzip(&rest[at..end], raw_len);
            at = end;
            c
        });
        let mut next = || cols.next().unwrap();
        raw.sites = next()?;
        raw.calls = next()?;
        raw.missing = has_missing.then(&mut next).transpose()?;
        raw.fields = (0..n_fields).map(|_| next()).collect::<Result<_, _>>()?;
        raw.extras = next()?;
        drop(cols);
        (at == rest.len())
            .then_some(raw)
            .ok_or(bad("h: trailing bytes"))
    }
}

/// `(pos, key, dup)` of site-list row `row`. Duplicate (pos, key) rows are
/// adjacent, so `dup` is 0 unless the previous row repeats this one; only then
/// is the run's start searched for. `plain` (a window of the list as
/// `(pos, key)` rows) saves the compact list's several cache lines per row,
/// which dominate chunk decode; a row outside it is read compact. A window
/// starts at a position boundary, so a run never straddles its start.
fn row_site(
    list: &SiteList,
    plain: Option<PlainWindow>,
    row: u32,
) -> Result<(u32, u32, u32), ChunkError> {
    let row = row as usize;
    if row >= list.n_rows() {
        return Err(bad("h: row past site list"));
    }
    if let Some((w, (pos, key))) = plain.and_then(|w| Some((w, w.get(row)?))) {
        // Equal rows are adjacent in a sorted list: `dup` is the offset into
        // the run, found by bisection only when the previous row repeats.
        let at = row - w.base;
        let dup = if at > 0 && w.rows[at - 1] == (pos, key) {
            at.checked_sub(w.rows[..at].partition_point(|x| *x < (pos, key)))
                .ok_or(bad("h: site list"))?
        } else {
            0
        };
        return Ok((pos, key, dup as u32));
    }
    let (pos, key) = (list.pos_at(row), list.key_at(row));
    let dup = if row > 0 && (list.pos_at(row - 1), list.key_at(row - 1)) == (pos, key) {
        row.checked_sub(list.row_of(pos, key, 0).ok_or(bad("h: site list"))?)
            .ok_or(bad("h: site list"))?
    } else {
        0
    };
    Ok((pos, key, dup as u32))
}

/// `del_len` the tiler gives a site of `class` with `key`.
fn rule_del_len(class: Class, key: u32) -> u32 {
    match class {
        Class::Snp => 0,
        Class::Indel => svar2_codec::deletion_len(key),
    }
}

/// Staged FORMAT value of `f`'s call as the u32 the hot encoder takes.
fn staged(is_float: bool, x: f64) -> u32 {
    if is_float {
        (x as f32).to_bits()
    } else {
        x as i32 as u32
    }
}

pub fn h_encode(hot: &[u8], ctx: &HCtx, level: i32) -> Result<Vec<u8>, ChunkError> {
    let v = ChunkView::parse(hot)?;
    let (n_snp, n_indel) = (v.n_sites(Class::Snp), v.n_sites(Class::Indel));
    let n_sites = n_snp + n_indel;
    let mut raw = Raw {
        n_haps: v.n_haps(),
        n_snp,
        coding: v.hap_coding(),
        ..Raw::default()
    };

    // Sites (column 1) and extras (del_len off the tiler's rule).
    let mut cont_rows = Vec::new();
    let mut prev_extra = 0u32;
    for (class, list, range) in [
        (Class::Snp, &ctx.snp, 0..n_snp),
        (Class::Indel, &ctx.indel, n_snp..n_sites),
    ] {
        let (mut prev, mut seen_orig) = (0u32, false);
        for i in range {
            let s = v.site(i);
            let pos = match s.cont_start {
                Some(cs) if class == Class::Indel && !seen_orig => {
                    u32::try_from(ctx.tile_start as i64 + cs as i64)
                        .map_err(|_| bad("h: continuation start"))?
                }
                Some(_) => return Err(bad("h: continuation order")),
                None => ctx
                    .tile_start
                    .checked_add(s.pos_off)
                    .ok_or(bad("h: position overflow"))?,
            };
            let row = list
                .row_of(pos, s.key, s.dup)
                .and_then(|r| u32::try_from(r).ok())
                .ok_or(bad("h: site not in list"))?;
            if s.cont_start.is_some() {
                put(&mut cont_rows, row as u64);
                raw.n_cont += 1;
            } else {
                seen_orig = true;
                let d = row.checked_sub(prev).ok_or(bad("h: rows not ascending"))?;
                put(&mut raw.sites, d as u64);
                prev = row;
                raw.n_orig += (class == Class::Indel) as u32;
            }
            if s.del_len != rule_del_len(class, s.key) {
                put(&mut raw.extras, (i - prev_extra) as u64);
                put(&mut raw.extras, s.del_len as u64);
                prev_extra = i;
            }
        }
    }
    raw.sites.extend_from_slice(&cont_rows);
    // The snp class has no continuation rows, but `n_orig` counted indels
    // only: n_snp originals + n_orig originals + n_cont = all rows.

    // Calls (columns 2 and 3) and FORMAT values (column 4+, call order).
    let cols = v.format_cols()?;
    let n_fields = cols.as_ref().map_or(0, |c| c.n_fields() as usize);
    if n_fields != ctx.format_is_float.len()
        || (0..n_fields).any(|f| {
            cols.as_ref()
                .is_some_and(|c| c.is_float(f as u32) != ctx.format_is_float[f])
        })
    {
        return Err(bad("h: FORMAT fields differ from the store's"));
    }
    let mut vals: Vec<Vec<u32>> = vec![Vec::new(); n_fields];
    let mut missing = Vec::new();
    let mut any_missing = false;
    for h in 0..raw.n_haps {
        let run = v.hap_run(h)?;
        if let Some(c) = &cols {
            c.check_run(&run)?;
        }
        let mut calls = Vec::new();
        v.run_calls_at(&run, 0..n_sites, CallKind::Carrier, |i, loc| {
            calls.push((i, loc))
        })?;
        put(&mut raw.calls, calls.len() as u64);
        let mut prev = 0;
        for &(i, loc) in &calls {
            put(&mut raw.calls, (i - prev) as u64);
            prev = i;
            if let Some(c) = &cols {
                for (f, col) in vals.iter_mut().enumerate() {
                    let x = c.value(f as u32, h, loc).ok_or(bad("h: FORMAT value"))?;
                    col.push(staged(ctx.format_is_float[f], x));
                }
            }
        }
        let mut n = 0u64;
        let mut body = Vec::new();
        let mut prev = 0;
        v.run_calls(&run, 0..n_sites, CallKind::Missing, |i| {
            put(&mut body, (i - prev) as u64);
            prev = i;
            n += 1;
        })?;
        any_missing |= n > 0;
        put(&mut missing, n);
        missing.extend_from_slice(&body);
    }
    raw.missing = any_missing.then_some(missing);
    raw.fields = vals
        .iter()
        .zip(ctx.format_is_float)
        .map(|(v, &is_float)| field_column(v, is_float, level))
        .collect::<Result<_, _>>()?;

    let stored = raw.pack(level)?;
    // H is only valid for chunks it rebuilds exactly; callers fall back to
    // another codec on this error.
    match h_decode(&stored, ctx) {
        Ok(back) if back == hot => Ok(stored),
        _ => Err(bad("h: not a bijection")),
    }
}

/// Bit width of indices below `n` (0 for `n <= 1`).
fn index_width(n: usize) -> u32 {
    usize::BITS - n.saturating_sub(1).leading_zeros()
}

/// A field's raw column: empty when there are no calls, else a coding byte
/// and the values (one staged u32 per call, in call order), in whichever
/// coding compresses smaller (ties: plain).
///
/// - Plain (0): floats as 4 little-endian bytes, ints as zigzag LEB128.
/// - Dictionary (1): LEB128 `n_dict`, the distinct staged values ascending
///   as LEB128 deltas (first absolute), then each call's index into them,
///   `index_width(n_dict)` bits, LSB-first, zero-padded to a byte.
fn field_column(vals: &[u32], is_float: bool, level: i32) -> Result<Vec<u8>, ChunkError> {
    if vals.is_empty() {
        return Ok(Vec::new());
    }
    let (plain, coded) = (plain_field(vals, is_float), dict_field(vals));
    Ok(if zip(&coded, level)?.len() < zip(&plain, level)?.len() {
        coded
    } else {
        plain
    })
}

/// The plain coding of [`field_column`].
fn plain_field(vals: &[u32], is_float: bool) -> Vec<u8> {
    let mut plain = vec![FIELD_PLAIN];
    for &v in vals {
        if is_float {
            plain.extend_from_slice(&v.to_le_bytes());
        } else {
            put(&mut plain, zigzag(v as i32) as u64);
        }
    }
    plain
}

/// The dictionary coding of [`field_column`].
fn dict_field(vals: &[u32]) -> Vec<u8> {
    let mut dict: Vec<u32> = vals.to_vec();
    dict.sort_unstable();
    dict.dedup();
    let mut coded = vec![FIELD_DICT];
    put(&mut coded, dict.len() as u64);
    let mut prev = 0u32;
    for &v in &dict {
        put(&mut coded, (v - prev) as u64);
        prev = v;
    }
    let w = index_width(dict.len());
    let mut acc = 0u64;
    let mut n_acc = 0u32;
    for v in vals {
        let i = dict.binary_search(v).expect("value is in its dictionary") as u64;
        acc |= i << n_acc;
        n_acc += w;
        while n_acc >= 8 {
            coded.push(acc as u8);
            acc >>= 8;
            n_acc -= 8;
        }
    }
    if n_acc > 0 {
        coded.push(acc as u8);
    }
    coded
}

/// Inverse of [`field_column`] for `n_calls` calls.
fn read_field(col: &[u8], is_float: bool, n_calls: usize) -> Result<Vec<u32>, ChunkError> {
    let Some((&coding, body)) = col.split_first() else {
        return if n_calls == 0 {
            Ok(Vec::new())
        } else {
            Err(bad("h: field column empty"))
        };
    };
    if n_calls == 0 {
        return Err(bad("h: field column without calls"));
    }
    match coding {
        FIELD_PLAIN if is_float => {
            if body.len() as u64 != 4 * n_calls as u64 {
                return Err(bad("h: field column length"));
            }
            Ok(body
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect())
        }
        FIELD_PLAIN => {
            let mut r = Rd::new(body);
            let v = (0..n_calls)
                .map(|_| Ok(unzigzag(r.u32()?) as u32))
                .collect::<Result<_, ChunkError>>()?;
            r.done()?;
            Ok(v)
        }
        FIELD_DICT => {
            let mut r = Rd::new(body);
            let n_dict = r.u64()?;
            // Each entry takes >= 1 byte, so `body` bounds the allocation.
            if n_dict == 0 || n_dict > n_calls as u64 || n_dict > body.len() as u64 {
                return Err(bad("h: field dictionary size"));
            }
            let mut dict = Vec::with_capacity(n_dict as usize);
            let mut at = 0u32;
            for j in 0..n_dict {
                let d = r.u32()?;
                if j > 0 && d == 0 {
                    return Err(bad("h: field dictionary order"));
                }
                at = at.checked_add(d).ok_or(bad("h: field dictionary value"))?;
                dict.push(at);
            }
            let w = index_width(dict.len());
            let packed = &body[r.at..];
            if packed.len() as u64 != (n_calls as u64 * w as u64).div_ceil(8) {
                return Err(bad("h: field index length"));
            }
            let mask = (1u64 << w) - 1;
            let mut out = Vec::with_capacity(n_calls);
            let (mut acc, mut n_acc, mut next) = (0u64, 0u32, 0usize);
            for _ in 0..n_calls {
                while n_acc < w {
                    acc |= (packed[next] as u64) << n_acc;
                    next += 1;
                    n_acc += 8;
                }
                let i = (acc & mask) as usize;
                acc >>= w;
                n_acc -= w;
                out.push(*dict.get(i).ok_or(bad("h: field index past dictionary"))?);
            }
            // The last byte's padding bits are zero.
            if acc != 0 {
                return Err(bad("h: field index padding"));
            }
            Ok(out)
        }
        _ => Err(bad("h: unknown field coding")),
    }
}

/// Read one call list column (`n_haps` lists of site indices below
/// `n_sites`), giving `f(hap, site)` for each call in (hap, site) order.
fn read_calls(
    col: &[u8],
    n_haps: u32,
    n_sites: u32,
    mut f: impl FnMut(u32, u32) -> Result<(), ChunkError>,
) -> Result<(), ChunkError> {
    let mut r = Rd::new(col);
    for h in 0..n_haps {
        let n = r.u32()?;
        if n > n_sites {
            return Err(bad("h: more calls than sites"));
        }
        let mut at = 0u32;
        for j in 0..n {
            let d = r.u32()?;
            at = if j == 0 {
                d
            } else if d == 0 {
                return Err(bad("h: repeated call"));
            } else {
                at.checked_add(d).ok_or(bad("h: call index"))?
            };
            if at >= n_sites {
                return Err(bad("h: call index past sites"));
            }
            f(h, at)?;
        }
    }
    r.done()
}

pub fn h_decode(stored: &[u8], ctx: &HCtx) -> Result<Vec<u8>, ChunkError> {
    let raw = Raw::parse(stored)?;
    let n_fields = raw.fields.len();
    if n_fields != ctx.format_is_float.len() {
        return Err(bad("h: FORMAT fields differ from the store's"));
    }
    let ploidy = (ctx.ploidy as u32).max(1);
    if n_fields > 0 && !raw.n_haps.is_multiple_of(ploidy) {
        return Err(bad("h: ploidy does not divide n_haps"));
    }
    let n_sites = raw
        .n_snp
        .checked_add(raw.n_orig)
        .and_then(|n| n.checked_add(raw.n_cont))
        .filter(|&n| n as usize <= raw.sites.len())
        .ok_or(bad("h: site counts"))?;
    if raw.n_haps as usize > raw.calls.len() {
        return Err(bad("h: n_haps"));
    }
    let new = |dup: u32, pos_off, key, cont_start, del_len| SiteIn {
        pos_off,
        key,
        cont_start,
        del_len,
        carriers: Vec::new(),
        missing: Vec::new(),
        dup,
    };

    // Sites. Column 1 holds SNP rows, indel originals, then continuation rows.
    let mut r = Rd::new(&raw.sites);
    let originals = |r: &mut Rd,
                     list: &SiteList,
                     plain: Option<PlainWindow>,
                     n: u32|
     -> Result<Vec<SiteIn>, ChunkError> {
        let mut row = 0u32;
        (0..n)
            .map(|_| {
                row = row.checked_add(r.u32()?).ok_or(bad("h: row"))?;
                let (pos, key, dup) = row_site(list, plain, row)?;
                let off = pos
                    .checked_sub(ctx.tile_start)
                    .ok_or(bad("h: site before tile"))?;
                Ok(new(dup, off, key, None, 0))
            })
            .collect()
    };
    let snp = originals(&mut r, &ctx.snp, ctx.snp_rows, raw.n_snp)?;
    let orig = originals(&mut r, &ctx.indel, ctx.indel_rows, raw.n_orig)?;
    let mut indel: Vec<SiteIn> = (0..raw.n_cont)
        .map(|_| {
            let (pos, key, dup) = row_site(&ctx.indel, ctx.indel_rows, r.u32()?)?;
            let off = i32::try_from(pos as i64 - ctx.tile_start as i64)
                .ok()
                .filter(|&o| o < 0)
                .ok_or(bad("h: continuation start"))?;
            Ok(new(dup, 0, key, Some(off), 0))
        })
        .collect::<Result<_, ChunkError>>()?;
    r.done()?;
    indel.extend(orig);
    for s in &mut indel {
        s.del_len = rule_del_len(Class::Indel, s.key);
    }
    let n_snp = snp.len();

    // Extras.
    let mut r = Rd::new(&raw.extras);
    let mut at = 0u32;
    while r.at < raw.extras.len() {
        at = at.checked_add(r.u32()?).ok_or(bad("h: extras"))?;
        let del_len = r.u32()?;
        let i = at as usize;
        if i < n_snp || i >= n_sites as usize {
            return Err(bad("h: extras index"));
        }
        indel[i - n_snp].del_len = del_len;
    }

    // Calls, hap-major, then each field's values in call order; all go
    // straight into the hot encoder.
    let (mut car, mut mis) = (HapCalls::default(), HapCalls::default());
    read_calls(&raw.calls, raw.n_haps, n_sites, |h, i| {
        while car.start.len() <= h as usize {
            car.start.push(car.site.len() as u32);
        }
        car.site.push(i);
        Ok(())
    })?;
    let n_calls = car.site.len();
    // A dictionary column can hold a value per call in 0 bits, so bound the
    // values decoded here (and the call sites) as the plain coding's >= 1
    // byte per value would.
    if n_calls as u64 * (n_fields as u64 + 1) > MAX_RAW_TOTAL {
        return Err(bad("h: too many calls x fields"));
    }
    let values: Vec<Vec<u32>> = raw
        .fields
        .iter()
        .zip(ctx.format_is_float)
        .map(|(c, &is_float)| read_field(c, is_float, n_calls))
        .collect::<Result<_, _>>()?;
    if let Some(m) = &raw.missing {
        read_calls(m, raw.n_haps, n_sites, |h, i| {
            while mis.start.len() <= h as usize {
                mis.start.push(mis.site.len() as u32);
            }
            mis.site.push(i);
            Ok(())
        })?;
    }
    for hc in [&mut car, &mut mis] {
        while hc.start.len() <= raw.n_haps as usize {
            hc.start.push(hc.site.len() as u32);
        }
    }
    if snp.iter().any(|s| s.del_len != 0) {
        return Err(bad("h: SNP del_len"));
    }
    let fields: Vec<(bool, &[u32])> = ctx
        .format_is_float
        .iter()
        .zip(&values)
        .map(|(&is_float, v)| (is_float, v.as_slice()))
        .collect();
    encode_hap_major(
        &snp, &indel, raw.n_haps, ploidy, &car, &mis, &fields, raw.coding,
    )
}

#[cfg(test)]
mod tests {
    use super::super::chunk::tests::{gen_chunk, gen_chunk_with_fields};
    use super::super::chunk::{
        ChunkIn, FormatIn, choose_coding, chunk_uses_hap_dict, encode_chunk, encode_chunk_with,
    };
    use super::super::sitelist::{self, SiteListLayout};
    use super::*;
    use proptest::prelude::*;

    const TILE: u32 = 1_000_000;

    /// A chunk made consistent with site lists built from it.
    struct Fixture {
        chunk: ChunkIn,
        snp: Vec<u8>,
        indel: Vec<u8>,
    }

    /// (pos, key) of each site, original position for continuation rows.
    fn site_pos(s: &SiteIn) -> (u32, u32) {
        let p = match s.cont_start {
            Some(cs) => (TILE as i64 + cs as i64) as u32,
            None => TILE + s.pos_off,
        };
        (p, s.key)
    }

    fn list_bytes(rows: &[(u32, u32)]) -> Vec<u8> {
        let mut rows = rows.to_vec();
        rows.sort_unstable();
        let (p, k): (Vec<u32>, Vec<u32>) = rows.into_iter().unzip();
        sitelist::encode(&p, &k)
    }

    /// Sort originals by (pos, key), give equal (pos, key) ordinal `dup`s and
    /// build site lists holding every chunk site plus filler rows.
    fn fixture(mut c: ChunkIn) -> Fixture {
        let n_snp = c.snp.len();
        let n_all = n_snp + c.indel.len();
        // Permutation of global site indices (new -> old).
        let mut perm: Vec<usize> = Vec::with_capacity(n_all);
        for (class, base) in [(0usize, 0usize), (1, n_snp)] {
            let sites = if class == 0 { &c.snp } else { &c.indel };
            let n_cont = sites.iter().take_while(|s| s.cont_start.is_some()).count();
            let mut idx: Vec<usize> = (0..sites.len()).collect();
            idx[n_cont..].sort_by_key(|&i| (sites[i].pos_off, sites[i].key));
            perm.extend(idx.into_iter().map(|i| base + i));
        }
        let old = |i: usize| {
            if i < n_snp {
                c.snp[i].clone()
            } else {
                c.indel[i - n_snp].clone()
            }
        };
        let sites: Vec<SiteIn> = perm.iter().map(|&i| old(i)).collect();
        for f in &mut c.format {
            f.values = perm.iter().map(|&i| f.values[i].clone()).collect();
        }
        c.snp = sites[..n_snp].to_vec();
        c.indel = sites[n_snp..].to_vec();
        let mut lists = [vec![], vec![]];
        for (k, class) in [&mut c.snp, &mut c.indel].into_iter().enumerate() {
            let mut seen = std::collections::HashMap::new();
            for s in class.iter_mut() {
                let at = site_pos(s);
                let n = seen.entry(at).or_insert(0u32);
                s.dup = *n;
                *n += 1;
                lists[k].push(at);
            }
            // Filler rows: unreferenced neighbours and a duplicate tail.
            for (i, &(p, key)) in lists[k].clone().iter().enumerate() {
                if i % 3 == 0 {
                    lists[k].push((p + 3, key ^ 1));
                }
                if i % 5 == 0 {
                    lists[k].push((p, key));
                }
            }
        }
        Fixture {
            snp: list_bytes(&lists[0]),
            indel: list_bytes(&lists[1]),
            chunk: c,
        }
    }

    /// Run `f` with a ctx over the fixture's lists: first reading the compact
    /// lists, then (the path the reader takes) from plain rows; returns the
    /// second run's result.
    fn with_ctx<R>(fx: &Fixture, f: impl Fn(&HCtx) -> R) -> R {
        let is_float: Vec<bool> = fx
            .chunk
            .format
            .iter()
            .map(|x: &FormatIn| x.is_float)
            .collect();
        let sl = SiteListLayout::parse(&fx.snp).unwrap();
        let il = SiteListLayout::parse(&fx.indel).unwrap();
        let (sv, iv) = (sl.view(&fx.snp), il.view(&fx.indel));
        let ctx = |snp_rows, indel_rows| HCtx {
            snp_rows,
            indel_rows,
            snp: sv,
            indel: iv,
            tile_start: TILE,
            ploidy: fx.chunk.ploidy as u8,
            format_is_float: &is_float,
        };
        let (sp, ip) = (sv.decode_pairs(), iv.decode_pairs());
        f(&ctx(None, None));
        f(&ctx(
            Some(PlainWindow::whole(&sp)),
            Some(PlainWindow::whole(&ip)),
        ))
    }

    #[test]
    fn plain_and_compact_rows_agree_on_duplicates() {
        let pos = [5, 5, 5, 5, 9, 9, 12];
        let key = [1, 1, 1, 2, 3, 3, 3];
        let b = sitelist::encode(&pos, &key);
        let l = SiteListLayout::parse(&b).unwrap();
        let v = l.view(&b);
        let (p, k) = v.decode_all();
        let plain: Vec<(u32, u32)> = p.into_iter().zip(k).collect();
        for row in 0..pos.len() as u32 {
            assert_eq!(
                row_site(&v, Some(PlainWindow::whole(&plain)), row).unwrap(),
                row_site(&v, None, row).unwrap()
            );
        }
        assert!(row_site(&v, Some(PlainWindow::whole(&plain)), 7).is_err());
        // Every position-aligned window answers like the compact list, rows
        // outside it included (they fall back).
        for lo in (0..=pos.len()).filter(|&i| i == 0 || i == pos.len() || pos[i - 1] != pos[i]) {
            for hi in lo..=pos.len() {
                let w = PlainWindow {
                    base: lo,
                    rows: &plain[lo..hi],
                };
                for row in 0..pos.len() as u32 {
                    assert_eq!(
                        row_site(&v, Some(w), row).unwrap(),
                        row_site(&v, None, row).unwrap(),
                        "window {lo}..{hi} row {row}"
                    );
                }
            }
        }
        // An unsorted plain list (as long as the compact one, so it is used)
        // errs or answers; it never underflows or hangs.
        let bad_plain = vec![(5, 1), (3, 1), (5, 1), (5, 1), (9, 3), (1, 1), (1, 1)];
        assert_eq!(bad_plain.len(), v.n_rows());
        for row in 0..bad_plain.len() as u32 {
            let _ = row_site(&v, Some(PlainWindow::whole(&bad_plain)), row);
        }
    }

    fn roundtrip(c: ChunkIn) {
        let fx = fixture(c);
        let hot = encode_chunk(&fx.chunk);
        with_ctx(&fx, |ctx| {
            let stored = h_encode(&hot, ctx, 3).unwrap();
            assert_eq!(h_decode(&stored, ctx).unwrap(), hot);
        });
    }

    fn row(pos_off: u32, key: u32, carriers: Vec<u32>, missing: Vec<u32>) -> SiteIn {
        SiteIn {
            pos_off,
            key,
            cont_start: None,
            del_len: 0,
            carriers,
            missing,
            dup: 0,
        }
    }

    fn del_key(n: u32) -> u32 {
        (-(n as i32) << 1) as u32
    }

    fn base(n_haps: u32, snp: Vec<SiteIn>, indel: Vec<SiteIn>) -> ChunkIn {
        ChunkIn {
            n_haps,
            ploidy: 2,
            snp,
            indel,
            format: vec![],
        }
    }

    proptest! {
        #[test]
        fn h_roundtrip_matches_hot_bytes(
            seed in any::<u64>(),
            n_haps in 1u32..40,
            n_snp in 0usize..30,
            n_indel in 0usize..30,
            fields in any::<bool>(),
            few_values in any::<bool>(),
        ) {
            let mut c = if fields {
                gen_chunk_with_fields(seed, n_haps, n_snp, n_indel)
            } else {
                gen_chunk(seed, n_haps, n_snp, n_indel)
            };
            // Few distinct values, so the dictionary coding wins.
            if few_values {
                for f in &mut c.format {
                    for v in f.values.iter_mut().flatten() {
                        *v %= 3;
                    }
                }
            }
            roundtrip(c);
        }

        /// Indel rows crowded onto a few (pos, key) pairs: long runs of
        /// duplicate rows, with and without FORMAT fields.
        #[test]
        fn h_roundtrip_many_duplicate_indel_rows(
            seed in any::<u64>(),
            n_haps in 1u32..30,
            n_indel in 1usize..40,
            fields in any::<bool>(),
        ) {
            let mut c = if fields {
                gen_chunk_with_fields(seed, n_haps, 4, n_indel)
            } else {
                gen_chunk(seed, n_haps, 4, n_indel)
            };
            for s in c.indel.iter_mut().filter(|s| s.cont_start.is_none()) {
                s.pos_off %= 3;
                s.key = del_key(1 + s.key % 2);
            }
            roundtrip(c);
        }

        #[test]
        fn field_codings_roundtrip(
            vals in proptest::collection::vec(any::<u32>(), 1..300),
            alphabet in 1u32..70,
            wide in any::<bool>(),
            is_float in any::<bool>(),
        ) {
            // Small alphabets (index widths 0..7) or full-range values (up to 32).
            let vals: Vec<u32> = if wide {
                vals
            } else {
                vals.iter().map(|v| v % alphabet).collect()
            };
            for col in [plain_field(&vals, is_float), dict_field(&vals)] {
                prop_assert_eq!(read_field(&col, is_float, vals.len()).unwrap(), vals.clone());
            }
            // The plain coding pins the call count (a dictionary's padding
            // need not; h_decode takes the count from the calls column).
            prop_assert!(read_field(&plain_field(&vals, is_float), is_float, vals.len() + 1).is_err());
            prop_assert_eq!(
                read_field(&field_column(&vals, is_float, 3).unwrap(), is_float, vals.len()).unwrap(),
                vals
            );
        }
    }

    #[test]
    fn field_dictionary_wins_on_repeated_values() {
        let vals: Vec<u32> = (0..4000u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 29).wrapping_mul(0x3c00_1234))
            .collect();
        assert_eq!(field_column(&vals, true, 3).unwrap()[0], FIELD_DICT);
        // Distinct random values: the dictionary costs more than it saves.
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let vals: Vec<u32> = (0..4000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 32) as u32
            })
            .collect();
        assert_eq!(field_column(&vals, true, 3).unwrap()[0], FIELD_PLAIN);
        assert!(field_column(&[], false, 3).unwrap().is_empty());
    }

    #[test]
    fn h_dictionary_field_roundtrip() {
        let mut c = gen_chunk_with_fields(7, 40, 30, 30);
        for v in c
            .format
            .iter_mut()
            .flat_map(|f| f.values.iter_mut().flatten())
        {
            *v %= 3;
        }
        let fx = fixture(c);
        let hot = encode_chunk(&fx.chunk);
        with_ctx(&fx, |ctx| {
            let stored = h_encode(&hot, ctx, 3).unwrap();
            let raw = Raw::parse(&stored).unwrap();
            assert!(raw.fields.iter().all(|f| f[0] == FIELD_DICT));
            assert_eq!(h_decode(&stored, ctx).unwrap(), hot);
        });
    }

    #[test]
    fn field_corrupt_is_error() {
        let err = |col: &[u8], n: usize| {
            assert!(
                matches!(read_field(col, false, n), Err(ChunkError::Corrupt(_))),
                "{col:?} with {n} calls"
            )
        };
        // Dictionary [10, 11, 12] (width 2), indices 0, 2, 1.
        let dict3 = |idx: u8| vec![FIELD_DICT, 3, 10, 1, 1, idx];
        assert_eq!(dict_field(&[10, 12, 11]), dict3(0b01_10_00));
        assert_eq!(
            read_field(&dict3(0b01_10_00), false, 3).unwrap(),
            vec![10, 12, 11]
        );
        err(&dict3(0b01_10_11), 3); // index 3 past the dictionary
        err(&dict3(0b1_01_10_00), 3); // padding bit set
        err(&[FIELD_DICT, 3, 10, 1, 1], 3); // indices missing
        err(&[FIELD_DICT, 3, 10, 1, 1, 0, 0], 3); // trailing byte
        err(&[FIELD_DICT, 0], 2); // empty dictionary
        err(&[FIELD_DICT, 3, 10, 1, 1, 0], 2); // dictionary larger than the calls
        err(&[FIELD_DICT, 2, 10, 0, 0], 2); // repeated dictionary value
        err(&[FIELD_DICT, 2, 0xff, 0xff, 0xff, 0xff, 0x0f, 1, 0], 2); // value overflow
        err(&[2, 0], 1); // unknown coding
        err(&[], 1); // no column for a call
        err(&[FIELD_PLAIN, 0], 0); // a column without calls
        err(&[FIELD_PLAIN, 0, 0, 0], 1); // float length is checked below
        assert!(read_field(&[FIELD_PLAIN, 0, 0, 0], true, 1).is_err());
        assert!(read_field(&[FIELD_PLAIN, 0, 0, 0, 0], true, 1).is_ok());
    }

    /// Biobank-scale block: 2^20 haps with 9 FORMAT fields decodes (no cap
    /// on haps x fields; review round 3, minor 1).
    #[test]
    fn h_many_haps_times_fields() {
        let fx = fixture(base(2, vec![], vec![]));
        let is_float = vec![false; 9];
        let sl = SiteListLayout::parse(&fx.snp).unwrap();
        let il = SiteListLayout::parse(&fx.indel).unwrap();
        let ctx = HCtx {
            snp: sl.view(&fx.snp),
            indel: il.view(&fx.indel),
            snp_rows: None,
            indel_rows: None,
            tile_start: TILE,
            ploidy: 2,
            format_is_float: &is_float,
        };
        let raw = Raw {
            n_haps: 1 << 20,
            calls: vec![0; 1 << 20],
            fields: vec![Vec::new(); 9],
            ..Raw::default()
        };
        h_decode(&raw.pack(3).unwrap(), &ctx).unwrap();
    }

    /// A few-KB chunk whose fields are all 1-entry (0-bit) dictionaries
    /// cannot make the decoder materialise calls x fields values past the
    /// raw-size cap: 2^22 calls x (64 + 1) is refused (2^22 x 64 is exactly
    /// the cap, which the old calls x fields bound let through).
    #[test]
    fn h_zero_bit_dictionary_is_bounded() {
        let n_haps = MAX_HAPS;
        let fx = fixture(base(
            n_haps,
            vec![row(5, 1, (0..n_haps).collect(), vec![])],
            vec![],
        ));
        let hot = encode_chunk_with(&fx.chunk, HapCoding::Legacy);
        let sl = SiteListLayout::parse(&fx.snp).unwrap();
        let il = SiteListLayout::parse(&fx.indel).unwrap();
        let ctx = |is_float| HCtx {
            snp: sl.view(&fx.snp),
            indel: il.view(&fx.indel),
            snp_rows: None,
            indel_rows: None,
            tile_start: TILE,
            ploidy: 2,
            format_is_float: is_float,
        };
        let mut raw = Raw::parse(&h_encode(&hot, &ctx(&[]), 3).unwrap()).unwrap();
        let is_float = vec![false; MAX_FIELDS];
        raw.fields = vec![vec![FIELD_DICT, 1, 0]; is_float.len()];
        let stored = raw.pack(3).unwrap();
        assert!(
            stored.len() < 64 << 10,
            "hostile chunk is {} B",
            stored.len()
        );
        let e = h_decode(&stored, &ctx(&is_float)).unwrap_err();
        assert!(format!("{e:?}").contains("too many calls"), "{e:?}");
    }

    /// A chunk the router sends to the hap dictionary.
    fn dict_routed() -> ChunkIn {
        let n_haps = 512;
        let snp = (0..300u32)
            .map(|i| {
                let carriers = (0..n_haps)
                    .filter(|h| (i * 7 + (h % 4) * 3) % 5 == 0)
                    .collect();
                row(i * 10, 1, carriers, vec![])
            })
            .collect();
        base(n_haps, snp, vec![])
    }

    /// Dictionary chunks (shared haplotypes) round-trip too: H stores calls
    /// and the hot coding, and decodes to the exact hot bytes.
    #[test]
    fn h_hapdict_chunk() {
        let c = dict_routed();
        assert!(matches!(choose_coding(&c), HapCoding::Dict { .. }));
        assert!(chunk_uses_hap_dict(&encode_chunk(&c)));
        roundtrip(c);
    }

    /// `stored_uses_hap_dict` reads the dictionary bit from the hot header,
    /// the H flags byte and the head of a Z frame, for dictionary and legacy
    /// chunks alike.
    #[test]
    fn stored_uses_hap_dict_per_codec() {
        use super::super::cold::{Codec, stored_uses_hap_dict, z_encode};
        for want in [true, false] {
            let mut c = if want {
                dict_routed()
            } else {
                base(8, vec![row(0, 1, vec![1, 2, 3], vec![])], vec![])
            };
            if !want {
                // FORMAT fields force legacy.
                c.format = vec![FormatIn {
                    is_float: false,
                    values: c.snp.iter().map(|s| vec![0; s.carriers.len()]).collect(),
                }];
            }
            let fx = fixture(c);
            let hot = encode_chunk(&fx.chunk);
            assert_eq!(chunk_uses_hap_dict(&hot), want);
            assert_eq!(stored_uses_hap_dict(Codec::Hot, &hot), Ok(want));
            assert_eq!(stored_uses_hap_dict(Codec::Z, &z_encode(&hot, 3)), Ok(want));
            with_ctx(&fx, |ctx| {
                let h = h_encode(&hot, ctx, 3).unwrap();
                assert_eq!(stored_uses_hap_dict(Codec::H, &h), Ok(want));
            });
        }
        assert!(stored_uses_hap_dict(Codec::Z, b"not zstd").is_err());
    }

    /// H stores the hot coding, so it is a bijection whatever `choose_coding`
    /// would pick today: legacy for a chunk the router sends to the
    /// dictionary, and every supported dictionary window.
    #[test]
    fn h_keeps_the_hot_coding() {
        let fx = fixture(dict_routed());
        let codings = [HapCoding::Legacy]
            .into_iter()
            .chain((MIN_LOG2_S..=MAX_LOG2_S).map(|log2_s| HapCoding::Dict { log2_s }));
        for coding in codings {
            let hot = encode_chunk_with(&fx.chunk, coding);
            with_ctx(&fx, |ctx| {
                let stored = h_encode(&hot, ctx, 3).unwrap();
                assert_eq!(h_decode(&stored, ctx).unwrap(), hot, "{coding:?}");
            });
        }
    }

    #[test]
    fn h_continuation_rows() {
        let mut cont = row(0, del_key(300), vec![0, 3], vec![1]);
        cont.cont_start = Some(-40);
        cont.del_len = 300;
        let mut cont2 = row(0, del_key(9), vec![2], vec![]);
        cont2.cont_start = Some(-7);
        cont2.del_len = 9;
        let c = base(
            4,
            vec![row(5, 1, vec![0], vec![])],
            vec![cont, cont2, row(10, del_key(2), vec![1], vec![])],
        );
        let mut c = c;
        c.indel[2].del_len = 2;
        roundtrip(c);
    }

    #[test]
    fn h_duplicate_pos_key() {
        let mut snp: Vec<SiteIn> = (0..4).map(|_| row(7, 2, vec![0, 1], vec![])).collect();
        snp[1].carriers = vec![2];
        snp[3].missing = vec![3];
        let c = base(
            4,
            snp,
            vec![
                row(7, del_key(1), vec![0], vec![]),
                row(7, del_key(1), vec![1], vec![]),
            ],
        );
        roundtrip(c);
    }

    #[test]
    fn h_reserved_flag_bits_are_corruption() {
        let fx = fixture(base(6, vec![row(1, 0, vec![0, 5], vec![])], vec![]));
        let hot = encode_chunk_with(&fx.chunk, HapCoding::Legacy);
        with_ctx(&fx, |ctx| {
            let stored = h_encode(&hot, ctx, 3).unwrap();
            assert_eq!(stored[0] & !1, 0, "encoder writes a legacy chunk as 0");
            for bit in 5..8 {
                let mut bad = stored.clone();
                bad[0] |= 1 << bit;
                assert!(h_decode(&bad, ctx).is_err(), "bit {bit}");
            }
            // Bit 1 (with window bits 2..5) names a hap dictionary: a valid
            // stored chunk, but not the legacy hot bytes.
            let mut dict = stored.clone();
            dict[0] |= 2 | (3 << 2);
            assert_ne!(h_decode(&dict, ctx).ok(), Some(hot.clone()));
            // A window past the supported range is corruption.
            let mut bad = stored.clone();
            bad[0] |= 2 | (7 << 2);
            assert!(h_decode(&bad, ctx).is_err());
        });
    }

    #[test]
    fn h_dict_header_cannot_demand_unbounded_work() {
        // A few bytes claiming 2^22 haps x 2^22 sites at window 8: the dict
        // re-encode would walk 2^19 windows x 2^22 haps. Refused from the
        // header alone, before any allocation.
        let fx = fixture(base(6, vec![row(1, 0, vec![0, 5], vec![])], vec![]));
        with_ctx(&fx, |ctx| {
            for (log2_s, n) in [(3u8, 1u64 << 22), (8, 1 << 22)] {
                let mut bad = vec![2 | ((log2_s - MIN_LOG2_S) << 2)];
                for v in [1u64 << 22, n, 0, 0, 0] {
                    put(&mut bad, v);
                }
                let t = std::time::Instant::now();
                let e = h_decode(&bad, ctx).unwrap_err();
                assert!(format!("{e:?}").contains("window count"), "{e:?}");
                assert!(t.elapsed().as_secs() < 1);
            }
        });
    }

    #[test]
    fn h_missing_absent_flag() {
        let c = base(
            6,
            vec![row(1, 0, vec![0, 5], vec![]), row(9, 3, vec![2], vec![])],
            vec![],
        );
        let fx = fixture(c);
        let hot = encode_chunk(&fx.chunk);
        with_ctx(&fx, |ctx| {
            let stored = h_encode(&hot, ctx, 3).unwrap();
            assert_eq!(stored[0] & 1, 0, "missing flag clear");
            assert_eq!(h_decode(&stored, ctx).unwrap(), hot);
        });
        let mut c = fx.chunk.clone();
        c.snp[0].missing = vec![1];
        let fx = fixture(c);
        let hot = encode_chunk(&fx.chunk);
        with_ctx(&fx, |ctx| {
            assert_eq!(h_encode(&hot, ctx, 3).unwrap()[0] & 1, 1);
        });
    }

    #[test]
    fn h_format_float_and_int() {
        let mut c = base(
            4,
            vec![
                row(1, 0, vec![0, 1, 3], vec![2]),
                row(4, 1, vec![2], vec![]),
            ],
            vec![row(8, del_key(3), vec![0, 2], vec![])],
        );
        c.indel[0].del_len = 3;
        c.format = vec![
            FormatIn {
                is_float: false,
                values: vec![
                    vec![5, i32::MIN as u32, (-3i32) as u32],
                    vec![70_000],
                    vec![0, 9],
                ],
            },
            FormatIn {
                is_float: true,
                values: vec![
                    vec![1.5f32.to_bits(), f32::NAN.to_bits(), (-0.0f32).to_bits()],
                    vec![f32::INFINITY.to_bits()],
                    vec![3.25f32.to_bits(), 0],
                ],
            },
        ];
        roundtrip(c);
    }

    /// A signaling NaN goes through the staged f64 path (`f32 as f64 as f32`
    /// quiets it). H must then refuse the chunk (the caller keeps the hot or Z
    /// bytes), never decode it to different bytes; quiet and negative NaNs
    /// round trip.
    #[test]
    fn h_signaling_nan_is_refused_or_exact() {
        let float_chunk = |bits: Vec<u32>| {
            let mut c = base(
                4,
                vec![
                    row(1, 0, vec![0, 1, 3], vec![2]),
                    row(4, 1, vec![2], vec![]),
                ],
                vec![],
            );
            c.format = vec![FormatIn {
                is_float: true,
                values: vec![bits[..3].to_vec(), bits[3..].to_vec()],
            }];
            c
        };
        roundtrip(float_chunk(vec![
            0x7fc0_0000,
            0xffc0_0001,
            0x7fc0_1234,
            0xffff_ffff,
        ]));
        let snan = [0x7fa0_0001u32, 0xffa0_0002, 0x7f80_0001, 0xff80_0001];
        assert!(snan.iter().all(|&b| f32::from_bits(b).is_nan()));
        for b in snan {
            let fx = fixture(float_chunk(vec![1, 2, b, 3]));
            let hot = encode_chunk(&fx.chunk);
            with_ctx(&fx, |ctx| match h_encode(&hot, ctx, 3) {
                Ok(stored) => assert_eq!(h_decode(&stored, ctx).unwrap(), hot, "{b:#x}"),
                Err(e) => assert!(matches!(e, ChunkError::Corrupt(_)), "{b:#x}"),
            });
        }
    }

    #[test]
    fn non_canonical_varints_are_refused() {
        assert_eq!(Rd::new(&[0x81, 0x01]).u64().unwrap(), 129);
        assert_eq!(Rd::new(&[0x00]).u64().unwrap(), 0);
        // 1 written with a padding group; the same value, but not what
        // `put` writes.
        for padded in [&[0x81u8, 0x00][..], &[0x80, 0x80, 0x00]] {
            assert!(matches!(Rd::new(padded).u64(), Err(ChunkError::Corrupt(_))));
        }
    }

    #[test]
    fn h_empty_chunk_and_no_extras() {
        roundtrip(base(8, vec![], vec![]));
        // del_len following the key's rule costs no extras column bytes.
        let mut c = base(2, vec![], vec![row(3, del_key(4), vec![0], vec![])]);
        c.indel[0].del_len = 4;
        let fx = fixture(c);
        let hot = encode_chunk(&fx.chunk);
        with_ctx(&fx, |ctx| {
            let a = h_encode(&hot, ctx, 3).unwrap();
            let mut fx2 = fixture(fx.chunk.clone());
            fx2.chunk.indel[0].del_len = 5;
            let hot2 = encode_chunk(&fx2.chunk);
            let b = h_encode(&hot2, ctx, 3).unwrap();
            assert!(b.len() > a.len(), "an off-rule del_len is stored");
            assert_eq!(h_decode(&b, ctx).unwrap(), hot2);
        });
    }

    #[test]
    fn h_corrupt_is_error() {
        let fx = fixture(gen_chunk_with_fields(7, 12, 20, 20));
        let hot = encode_chunk(&fx.chunk);
        with_ctx(&fx, |ctx| {
            let stored = h_encode(&hot, ctx, 3).unwrap();
            for n in 0..stored.len() {
                assert!(
                    matches!(h_decode(&stored[..n], ctx), Err(ChunkError::Corrupt(_))),
                    "truncated to {n}"
                );
            }
            // Bit flips never panic.
            for i in 0..stored.len() {
                let mut b = stored.clone();
                b[i] ^= 0x5a;
                let _ = h_decode(&b, ctx);
            }
            // A call index past n_sites.
            let mut raw = Raw::parse(&stored).unwrap();
            let n_sites = fx.chunk.snp.len() + fx.chunk.indel.len();
            raw.calls = vec![1];
            put(&mut raw.calls, n_sites as u64); // hap 0: one call, index past the sites
            raw.calls
                .extend(std::iter::repeat_n(0, raw.n_haps as usize - 1));
            raw.missing = None;
            assert!(matches!(
                h_decode(&raw.pack(3).unwrap(), ctx),
                Err(ChunkError::Corrupt(_))
            ));
        });
    }

    #[test]
    fn h_hostile_headers_and_payloads_are_errors() {
        let mut cont = row(0, del_key(300), vec![0, 3], vec![1]);
        cont.cont_start = Some(-40);
        cont.del_len = 300;
        let mut cont2 = row(0, del_key(9), vec![2], vec![]);
        cont2.cont_start = Some(-7);
        cont2.del_len = 9;
        let fx = fixture(base(
            4,
            vec![row(5, 1, vec![0], vec![])],
            vec![cont, cont2, row(10, del_key(2), vec![1], vec![])],
        ));
        let hot = encode_chunk(&fx.chunk);
        with_ctx(&fx, |ctx| {
            let stored = h_encode(&hot, ctx, 3).unwrap();
            // del_len u32::MAX on an indel row: an error, not a panic.
            let mut raw = Raw::parse(&stored).unwrap();
            raw.extras.clear();
            put(&mut raw.extras, 1);
            put(&mut raw.extras, u32::MAX as u64);
            // A valid writer may store any u32 `del_len` for an indel row
            // (it is an arbitrary per-row value, not derived from the
            // key), so this is a chunk like any other: it must decode.
            assert!(h_decode(&raw.pack(3).unwrap(), ctx).is_ok());
            // Same on an SNP row (rejected).
            raw.extras.clear();
            put(&mut raw.extras, 0);
            put(&mut raw.extras, u32::MAX as u64);
            assert!(matches!(
                h_decode(&raw.pack(3).unwrap(), ctx),
                Err(ChunkError::Corrupt(_))
            ));
            // Continuation rows in a different order are a valid chunk
            // (the tiler orders them by key, not by row): they decode.
            let mut raw = Raw::parse(&stored).unwrap();
            let n = raw.sites.len();
            raw.sites.swap(n - 1, n - 2);
            assert!(h_decode(&raw.pack(3).unwrap(), ctx).is_ok());
            // A zstd bomb whose declared size exceeds the header's counts.
            let mut raw = Raw::parse(&stored).unwrap();
            raw.sites = vec![0; 1 << 22];
            assert!(matches!(
                h_decode(&raw.pack(3).unwrap(), ctx),
                Err(ChunkError::Corrupt(_))
            ));
            // Huge header counts.
            let mut raw = Raw::parse(&stored).unwrap();
            raw.n_haps = u32::MAX;
            assert!(matches!(
                h_decode(&raw.pack(3).unwrap(), ctx),
                Err(ChunkError::Corrupt(_))
            ));
            let mut raw = Raw::parse(&stored).unwrap();
            raw.n_snp = u32::MAX;
            assert!(matches!(
                h_decode(&raw.pack(3).unwrap(), ctx),
                Err(ChunkError::Corrupt(_))
            ));
        });
    }
}
