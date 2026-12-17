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
//! hap-dictionary chunk, with window `log2_s = DICT_LOG2_S[0] + bits 2..4`;
//! bits 4..8 zero), then LEB128 `n_haps`,
//! `n_snp`, `n_orig` (non-continuation indel rows), `n_cont`, `n_fields`,
//! then the stored byte length of each column, then the columns back to back.
//! Columns, in order: sites, calls, missing (iff flagged), one per FORMAT
//! field, extras. Each is zstd of a LEB128 stream; length 0 means an empty
//! column (no zstd frame). Int FORMAT values are zigzag LEB128 of the staged
//! i32; float values are the staged f32 bits as 4 little-endian bytes (LEB128
//! would cost 5 bytes for most floats).

use super::chunk::{
    CallKind, ChunkError, ChunkIn, ChunkView, Class, FormatIn, HapCoding, SiteIn, encode_chunk_with,
};
use super::hapdict::DICT_LOG2_S;
use super::sitelist::SiteList;

/// Per-chunk context H needs from the store: the chunk's callset site lists
/// and what the caller knows about the chunk.
pub struct HCtx<'a> {
    pub snp: SiteList<'a>,
    pub indel: SiteList<'a>,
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

/// LEB128 reader over one decoded column.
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
                return Ok(v);
            }
        }
        Err(bad("h: varint overflow"))
    }

    fn u32(&mut self) -> Result<u32, ChunkError> {
        u32::try_from(self.u64()?).map_err(|_| bad("h: value exceeds u32"))
    }

    fn f32_bits(&mut self) -> Result<u32, ChunkError> {
        let s = self
            .b
            .get(self.at..self.at + 4)
            .ok_or(bad("h: truncated column"))?;
        self.at += 4;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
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
            HapCoding::Dict { log2_s } => 2 | ((log2_s - DICT_LOG2_S[0]) << 2),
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
        let coding = match flags >> 1 {
            0 => HapCoding::Legacy,
            f if f & 1 == 1 && f >> 1 < DICT_LOG2_S.len() as u8 => HapCoding::Dict {
                log2_s: DICT_LOG2_S[0] + (f >> 1),
            },
            _ => return Err(bad("h: flags")),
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
        let n_sites = (raw.n_snp as u64) + raw.n_orig as u64 + raw.n_cont as u64;
        if raw.n_haps > MAX_HAPS
            || n_sites > MAX_SITES as u64
            || n_fields > MAX_FIELDS
            || n_sites * (n_fields as u64 + 1) > MAX_SITE_VECS
        {
            return Err(bad("h: header counts"));
        }
        if n_fields > 0 && matches!(coding, HapCoding::Dict { .. }) {
            return Err(bad("h: dictionary chunk with FORMAT fields"));
        }
        // Tight cap per column: a varint is at most 5 bytes.
        let calls = n_sites * raw.n_haps as u64;
        let caps: Vec<u64> = [5 * n_sites, 5 * (calls + raw.n_haps as u64)]
            .into_iter()
            .chain(has_missing.then_some(5 * (calls + raw.n_haps as u64)))
            .chain((0..n_fields).map(|_| 5 * calls))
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

/// `(pos, key, dup)` of site-list row `row`.
fn row_site(list: &SiteList, row: u32) -> Result<(u32, u32, u32), ChunkError> {
    let row = row as usize;
    if row >= list.n_rows() {
        return Err(bad("h: row past site list"));
    }
    let (pos, key) = (list.pos_at(row), list.key_at(row));
    let first = list.row_of(pos, key, 0).ok_or(bad("h: site list"))?;
    Ok((pos, key, (row - first) as u32))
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
    raw.fields = vec![Vec::new(); n_fields];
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
                for (f, col) in raw.fields.iter_mut().enumerate() {
                    let x = c.value(f as u32, h, loc).ok_or(bad("h: FORMAT value"))?;
                    let bits = staged(ctx.format_is_float[f], x);
                    if ctx.format_is_float[f] {
                        col.extend_from_slice(&bits.to_le_bytes());
                    } else {
                        put(col, zigzag(bits as i32) as u64);
                    }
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

    let stored = raw.pack(level)?;
    // H is only valid for chunks it rebuilds exactly; callers fall back to
    // another codec on this error.
    match h_decode(&stored, ctx) {
        Ok(back) if back == hot => Ok(stored),
        _ => Err(bad("h: not a bijection")),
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
    let originals = |r: &mut Rd, list: &SiteList, n: u32| -> Result<Vec<SiteIn>, ChunkError> {
        let mut row = 0u32;
        (0..n)
            .map(|_| {
                row = row.checked_add(r.u32()?).ok_or(bad("h: row"))?;
                let (pos, key, dup) = row_site(list, row)?;
                let off = pos
                    .checked_sub(ctx.tile_start)
                    .ok_or(bad("h: site before tile"))?;
                Ok(new(dup, off, key, None, 0))
            })
            .collect()
    };
    let mut snp = originals(&mut r, &ctx.snp, raw.n_snp)?;
    let orig = originals(&mut r, &ctx.indel, raw.n_orig)?;
    let mut indel: Vec<SiteIn> = (0..raw.n_cont)
        .map(|_| {
            let (pos, key, dup) = row_site(&ctx.indel, r.u32()?)?;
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

    // Calls and FORMAT values.
    let mut values: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); n_sites as usize]; n_fields];
    let mut rds: Vec<Rd> = raw.fields.iter().map(|c| Rd::new(c)).collect();
    read_calls(&raw.calls, raw.n_haps, n_sites, |h, i| {
        let s = if (i as usize) < n_snp {
            &mut snp[i as usize]
        } else {
            &mut indel[i as usize - n_snp]
        };
        s.carriers.push(h);
        for (f, rd) in rds.iter_mut().enumerate() {
            values[f][i as usize].push(if ctx.format_is_float[f] {
                rd.f32_bits()?
            } else {
                unzigzag(rd.u32()?) as u32
            });
        }
        Ok(())
    })?;
    rds.iter().try_for_each(Rd::done)?;
    if let Some(m) = &raw.missing {
        read_calls(m, raw.n_haps, n_sites, |h, i| {
            let s = if (i as usize) < n_snp {
                &mut snp[i as usize]
            } else {
                &mut indel[i as usize - n_snp]
            };
            s.missing.push(h);
            Ok(())
        })?;
    }
    for s in snp.iter().chain(&indel) {
        if s.carriers
            .iter()
            .any(|h| s.missing.binary_search(h).is_ok())
        {
            return Err(bad("h: carrier and missing call coincide"));
        }
    }
    if snp.iter().any(|s| s.del_len != 0) {
        return Err(bad("h: SNP del_len"));
    }

    Ok(encode_chunk_with(
        &ChunkIn {
            n_haps: raw.n_haps,
            ploidy,
            snp,
            indel,
            format: ctx
                .format_is_float
                .iter()
                .zip(values)
                .map(|(&is_float, values)| FormatIn { is_float, values })
                .collect(),
        },
        raw.coding,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::chunk::tests::{gen_chunk, gen_chunk_with_fields};
    use super::super::chunk::{choose_coding, chunk_uses_hap_dict, encode_chunk};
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

    /// Run `f` with a ctx over the fixture's lists.
    fn with_ctx<R>(fx: &Fixture, f: impl FnOnce(&HCtx) -> R) -> R {
        let is_float: Vec<bool> = fx
            .chunk
            .format
            .iter()
            .map(|x: &FormatIn| x.is_float)
            .collect();
        let sl = SiteListLayout::parse(&fx.snp).unwrap();
        let il = SiteListLayout::parse(&fx.indel).unwrap();
        f(&HCtx {
            snp: sl.view(&fx.snp),
            indel: il.view(&fx.indel),
            tile_start: TILE,
            ploidy: fx.chunk.ploidy as u8,
            format_is_float: &is_float,
        })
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
        ) {
            roundtrip(if fields {
                gen_chunk_with_fields(seed, n_haps, n_snp, n_indel)
            } else {
                gen_chunk(seed, n_haps, n_snp, n_indel)
            });
        }
    }

    /// Dictionary chunks (shared haplotypes) round-trip too: H stores calls,
    /// and the hot encoder re-routes the same input to the same coding.
    #[test]
    fn h_hapdict_chunk() {
        let n_haps = 512;
        let snp = (0..300u32)
            .map(|i| {
                let carriers = (0..n_haps)
                    .filter(|h| (i * 7 + (h % 4) * 3) % 5 == 0)
                    .collect();
                row(i * 10, 1, carriers, vec![])
            })
            .collect();
        let c = base(n_haps, snp, vec![]);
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
        let n_haps = 512;
        let dict_snp = (0..300u32)
            .map(|i| {
                let carriers = (0..n_haps)
                    .filter(|h| (i * 7 + (h % 4) * 3) % 5 == 0)
                    .collect();
                row(i * 10, 1, carriers, vec![])
            })
            .collect();
        let legacy_snp = vec![row(0, 1, vec![1, 2, 3], vec![])];
        for (n_haps, snp, want) in [(n_haps, dict_snp, true), (8, legacy_snp, false)] {
            let fx = fixture(base(n_haps, snp, vec![]));
            let hot = encode_chunk(&fx.chunk);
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
    /// would pick today: a forced-Legacy chunk the router sends to the
    /// dictionary, and a forced `Dict` window other than the router's.
    #[test]
    fn h_keeps_the_hot_coding() {
        let n_haps = 512;
        let snp = (0..300u32)
            .map(|i| {
                let carriers = (0..n_haps)
                    .filter(|h| (i * 7 + (h % 4) * 3) % 5 == 0)
                    .collect();
                row(i * 10, 1, carriers, vec![])
            })
            .collect();
        let fx = fixture(base(n_haps, snp, vec![]));
        let HapCoding::Dict { log2_s: picked } = choose_coding(&fx.chunk) else {
            panic!("fixture must route to the dictionary");
        };
        let other = DICT_LOG2_S.into_iter().find(|&s| s != picked).unwrap();
        for coding in [HapCoding::Legacy, HapCoding::Dict { log2_s: other }] {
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
            let _ = h_decode(&raw.pack(3).unwrap(), ctx);
            // Same on an SNP row (rejected).
            raw.extras.clear();
            put(&mut raw.extras, 0);
            put(&mut raw.extras, u32::MAX as u64);
            assert!(matches!(
                h_decode(&raw.pack(3).unwrap(), ctx),
                Err(ChunkError::Corrupt(_))
            ));
            // Continuation rows in a different order are a valid chunk
            // (the tiler orders them by key, not by row), never a panic.
            let mut raw = Raw::parse(&stored).unwrap();
            let n = raw.sites.len();
            raw.sites.swap(n - 1, n - 2);
            let _ = h_decode(&raw.pack(3).unwrap(), ctx);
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
