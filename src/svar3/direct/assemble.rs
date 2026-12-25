//! Assemble one block's chunks of a band from its gathered var_key calls, its
//! dense bits and the cohort-wide [`BandAtoms`], and encode them.
//!
//! A chunk's sites are the ones its block carries: the var_key calls mapped to
//! records, the dense columns any of its haps has set, and the deletions
//! reaching the tile. SNP sites are numbered in the order of a bitmap over
//! `pos_off << 2 | code`, indel sites by sorting their keys. Each hap's calls
//! are then the set bits of a bitmap over the site ids, so a site it reaches
//! twice counts once; it keeps the smallest [`Prov`], a var_key call over a
//! dense row.
//!
//! The mapped pages of the calls are not released here.

use std::ops::Range;

use crate::field_finalize::ScanStats;
use crate::query::sidecar::{DenseView, as_bytes, as_u32};
use crate::svar2_record_source::{Prov as FieldRow, sub_idx, to_f64};
use crate::svar3::chunk::{EncodeScratch, HapCalls, HapCoding, SiteIn, encode_calls};
use crate::svar3::direct::columns::{RELEASE_HAPS, release_dense_rows};
use crate::svar3::direct::types::{
    BandAtoms, BlockCalls, CarryDel, Class, DirectSrc, Prov, Rec, Schedule, TileAtoms,
};

/// The [`Prov`] bit of a dense row.
const DENSE: u32 = 1 << 31;
/// Set in the sort key of an original indel site; continuation rows come first.
const ORIGINAL: u128 = 1 << 127;

/// A dense row read for the current tile and class.
#[derive(Clone, Copy)]
struct Col {
    row: u32,
    pos: u32,
    key2: u32,
    key3: u32,
    dup: u32,
}

/// One hap's deletion reaching past its start tile.
#[derive(Clone, Copy)]
struct Crossing {
    /// Local to the block.
    hap: u32,
    pos: u32,
    key3: u32,
    dup: u32,
    prov: u32,
    /// Last tile (from the contig start) the deletion covers.
    last_tile: u64,
}

/// One indel call or continuation of a hap in the current tile.
#[derive(Clone, Copy)]
struct Event {
    prov: u32,
    ilen: i64,
}

/// The dense bits of the block over the current columns. Bit `b` of a hap's
/// words is row `first_row + b`.
#[derive(Default)]
struct DenseBits {
    cols: Vec<Col>,
    first_row: u32,
    /// Words per hap.
    nw: usize,
    /// The columns' rows.
    mask: Vec<u64>,
    /// `[hap * nw + word]`.
    rows: Vec<u64>,
    /// OR over haps.
    any: Vec<u64>,
    /// Site id per bit of `any`.
    id: Vec<u32>,
    /// Columns out of site order, set by [`Self::find_odd`].
    odd: Vec<u64>,
    /// The non-zero words of `odd`.
    odd_words: Vec<u32>,
}

impl DenseBits {
    /// Read the bits of haps `lo..hi` over `cols`' rows, which must be sorted.
    fn read(&mut self, src: &DirectSrc, table: Option<&DenseView>, lo: usize, hi: usize) {
        self.mask.clear();
        self.rows.clear();
        self.any.clear();
        self.id.clear();
        self.nw = 0;
        let (Some(table), Some(first), Some(last)) = (table, self.cols.first(), self.cols.last())
        else {
            return;
        };
        self.first_row = first.row;
        let r0 = first.row as usize;
        let nw = (last.row as usize + 1 - r0).div_ceil(64);
        self.nw = nw;
        self.mask.resize(nw, 0);
        self.any.resize(nw, 0);
        self.id.resize(64 * nw, 0);
        for c in &self.cols {
            let at = c.row as usize - r0;
            self.mask[at / 64] |= 1 << (at % 64);
        }
        let genotypes = as_bytes(&table.genotypes);
        let n = table.n_dense_variants;
        self.rows.reserve((hi - lo) * nw);
        for haps in src.orig_haps[lo..hi].chunks(RELEASE_HAPS) {
            for &hap in haps {
                let start = hap as usize * n + r0;
                for (w, (&mask, any)) in self.mask.iter().zip(&mut self.any).enumerate() {
                    let x = read64(genotypes, start + 64 * w) & mask;
                    self.rows.push(x);
                    *any |= x;
                }
            }
            release_dense_rows(table, haps);
        }
    }

    /// Whether any hap of the block carries column `c`, and `c`'s bit.
    #[inline]
    fn carried(&self, c: &Col) -> (bool, usize) {
        let at = (c.row - self.first_row) as usize;
        (self.any[at / 64] >> (at % 64) & 1 == 1, at)
    }

    /// Call `f(site id, row)` for each column hap `h` carries.
    #[inline]
    fn for_each_of(&self, h: usize, mut f: impl FnMut(u32, u32)) {
        for (w, &word) in self.rows[h * self.nw..(h + 1) * self.nw].iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let at = 64 * w + x.trailing_zeros() as usize;
                x &= x - 1;
                f(self.id[at], self.first_row + at as u32);
            }
        }
    }

    /// Find the carried columns whose site id does not exceed every earlier
    /// one's: rows that repeat a site or list the sites of a position out of
    /// order. The other columns of a hap then list its sites in order.
    fn find_odd(&mut self) {
        self.odd.clear();
        self.odd_words.clear();
        let mut next = 0;
        for (w, &word) in self.any.iter().enumerate() {
            let (mut x, mut odd) = (word, 0);
            while x != 0 {
                let bit = x.trailing_zeros();
                x &= x - 1;
                let id = self.id[64 * w + bit as usize];
                if id < next {
                    odd |= 1 << bit;
                } else {
                    next = id + 1;
                }
            }
            self.odd.push(odd);
            if odd != 0 {
                self.odd_words.push(w as u32);
            }
        }
    }

    /// Add the sites of hap `h`'s odd columns to `out`.
    #[inline]
    fn push_odd(&self, h: usize, out: &mut Vec<u32>) {
        for &w in &self.odd_words {
            let w = w as usize;
            let mut x = self.rows[h * self.nw + w] & self.odd[w];
            while x != 0 {
                out.push(self.id[64 * w + x.trailing_zeros() as usize]);
                x &= x - 1;
            }
        }
    }

    /// Write the union of hap `h`'s columns that are not odd and `calls` to
    /// `out[at..]` in ascending order and count each site; returns the end.
    /// `calls` must be sorted and may repeat.
    fn merge(
        &self,
        h: usize,
        calls: &[u32],
        out: &mut Vec<u32>,
        mut at: usize,
        counts: &mut [[u32; 2]],
    ) -> usize {
        let room = at + 64 * (self.nw + 1) + calls.len();
        if out.len() < room {
            out.resize(room.max(out.len() * 2), 0);
        }
        let mut next = calls.first().copied().unwrap_or(u32::MAX);
        let mut calls = calls.iter().copied().peekable();
        // Put the calls below `end` first.
        let mut below = |end: u32, at: &mut usize, out: &mut [u32], counts: &mut [[u32; 2]]| {
            while let Some(c) = calls.next_if(|&c| c < end) {
                // Skip the repeats, here and at `end`.
                while calls.next_if_eq(&c).is_some() {}
                out[*at] = c;
                *at += 1;
                counts[c as usize][0] += 1;
            }
            while calls.next_if_eq(&end).is_some() {}
            calls.peek().copied().unwrap_or(u32::MAX)
        };
        let rows = &self.rows[h * self.nw..(h + 1) * self.nw];
        let words = rows.iter().zip(&self.odd).map(|(&x, &odd)| x & !odd);
        for (word, ids) in words.zip(self.id.as_chunks::<64>().0) {
            if word == 0 {
                continue;
            }
            let mut x = word;
            if next > ids[63 - word.leading_zeros() as usize] {
                let run = out[at..].first_chunk_mut::<64>().expect("reserved above");
                let mut n = 0;
                while x != 0 {
                    let id = ids[x.trailing_zeros() as usize];
                    x &= x - 1;
                    run[n % 64] = id;
                    n += 1;
                    counts[id as usize][0] += 1;
                }
                at += n;
                continue;
            }
            while x != 0 {
                let id = ids[x.trailing_zeros() as usize];
                x &= x - 1;
                if next <= id {
                    next = below(id, &mut at, out, counts);
                }
                out[at] = id;
                at += 1;
                counts[id as usize][0] += 1;
            }
        }
        below(u32::MAX, &mut at, out, counts);
        at
    }
}

/// The 64 bits from `bit` (LSB first), zero past the end of `bytes`.
#[inline]
pub(super) fn read64(bytes: &[u8], bit: usize) -> u64 {
    let (at, shift) = (bit >> 3, bit & 7);
    let word = |b: &[u8]| {
        let low = u64::from_le_bytes(b[..8].try_into().expect("8 bytes"));
        if shift == 0 {
            low
        } else {
            low >> shift | u64::from(b[8]) << (64 - shift)
        }
    };
    match bytes.get(at..at + 9) {
        Some(b) => word(b),
        None => {
            let mut tail = [0u8; 9];
            let rest = bytes.get(at..).unwrap_or_default();
            tail[..rest.len()].copy_from_slice(rest);
            word(&tail)
        }
    }
}

/// The SNP site numbering of one tile. `bits` is zero between tiles.
///
/// Ids come from a rank per word, not a table per code: at 1 Mb tiles that is
/// 0.8 MB instead of 16 MB, so the lookups stay in cache.
#[derive(Default)]
struct SnpSites {
    /// One bit per `pos_off << 2 | code` with a `dup` 0 site.
    bits: Vec<u64>,
    /// One bit per non-zero word of `bits`.
    summary: Vec<u64>,
    /// Set bits before each non-zero word of `bits`; stale elsewhere.
    rank: Vec<u32>,
    /// `(code, dup)` of the sites with `dup > 0`, sorted.
    extra: Vec<(u32, u32)>,
    extra_id: Vec<u32>,
}

impl SnpSites {
    fn reset(&mut self, n_codes: usize) {
        let n_words = n_codes.div_ceil(64);
        if self.bits.len() != n_words {
            self.rank.clear();
            self.rank.resize(n_words, 0);
            self.bits.clear();
            self.bits.resize(n_words, 0);
            self.summary.clear();
            self.summary.resize(n_codes.div_ceil(64 * 64), 0);
        }
        self.extra.clear();
        self.extra_id.clear();
    }

    #[inline]
    fn insert(&mut self, code: u32, dup: u32) {
        if dup == 0 {
            let w = code as usize / 64;
            self.bits[w] |= 1 << (code % 64);
            self.summary[w / 64] |= 1 << (w % 64);
        } else {
            self.extra.push((code, dup));
        }
    }

    /// Zero `bits` for the next tile.
    fn clear(&mut self) {
        for (s, summary) in self.summary.iter_mut().enumerate() {
            let mut words = std::mem::take(summary);
            while words != 0 {
                self.bits[s * 64 + words.trailing_zeros() as usize] = 0;
                words &= words - 1;
            }
        }
    }

    /// Number the sites, calling `f(code, dup)` for each in order; returns
    /// their count.
    fn number(&mut self, mut f: impl FnMut(u32, u32)) -> u32 {
        self.extra.sort_unstable();
        self.extra.dedup();
        let (mut n, mut next) = (0u32, 0);
        for (s, &summary) in self.summary.iter().enumerate() {
            let mut words = summary;
            while words != 0 {
                let w = s * 64 + words.trailing_zeros() as usize;
                words &= words - 1;
                let mut x = self.bits[w];
                self.rank[w] = n - next as u32;
                while x != 0 {
                    let code = w as u32 * 64 + x.trailing_zeros();
                    x &= x - 1;
                    while next < self.extra.len() && self.extra[next].0 < code {
                        f(self.extra[next].0, self.extra[next].1);
                        self.extra_id.push(n);
                        (next, n) = (next + 1, n + 1);
                    }
                    // Extras of `code` itself follow its `dup` 0 site.
                    f(code, 0);
                    n += 1;
                }
            }
        }
        for &(code, dup) in &self.extra[next..] {
            f(code, dup);
            self.extra_id.push(n);
            n += 1;
        }
        n
    }

    /// The id of an inserted site.
    #[inline]
    fn id(&self, code: u32, dup: u32) -> u32 {
        if dup == 0 {
            let w = code as usize / 64;
            let below = self.bits[w] & ((1 << (code % 64)) - 1);
            let id = self.rank[w] + below.count_ones();
            if self.extra.is_empty() {
                id
            } else {
                id + self.extra.partition_point(|e| e.0 < code) as u32
            }
        } else {
            let at = self.extra.binary_search(&(code, dup));
            self.extra_id[at.expect("the site was inserted")]
        }
    }
}

/// Buffers [`encode_run`] reuses from run to run.
#[derive(Default)]
pub(crate) struct AsmScratch {
    /// Special `(tile, class, pos)` of the run, sorted.
    special: Vec<(u32, Class, u32)>,
    /// Positions of the tile's special SNPs and indels, one bit per offset.
    special_bits: [Vec<u64>; 2],
    /// Each hap's next call in the block's SNP and indel arrays.
    snp_at: Vec<u32>,
    indel_at: Vec<u32>,
    crossing: Vec<Crossing>,
    snp_bits: DenseBits,
    indel_bits: DenseBits,
    snp: SnpSites,
    /// `(hap, code, dup, prov)` of the tile's special SNP calls, by hap.
    special_calls: Vec<(u32, u32, u32, u32)>,
    events: Vec<Event>,
    /// Events of hap `h` are `event_start[h]..event_start[h + 1]`.
    event_start: Vec<u32>,
    /// `(site key, event or DENSE | column)`.
    entries: Vec<(u128, u32)>,
    event_id: Vec<u32>,
    /// `ilen` per indel site.
    site_ilen: Vec<i64>,
    /// One bit per site id the current hap carries; zero between haps.
    hap_bits: Vec<u64>,
    /// The current hap's [`Prov`] per site it carries.
    hap_prov: Vec<u32>,
    /// Site ids of the current hap's calls of one class.
    hap_ids: Vec<u32>,
    car: HapCalls,
    mis: HapCalls,
    snp_sites: Vec<SiteIn>,
    indel_sites: Vec<SiteIn>,
    counts: Vec<[u32; 2]>,
    /// Staged value per carrier call, per FORMAT field.
    vals: Vec<Vec<u32>>,
    /// Per site, the last sample (+1) that carried it and that call.
    stamp: Vec<u32>,
    val_at: Vec<u32>,
    ilen: Vec<i64>,
    enc: EncodeScratch,
}

/// One encoded (tile, block).
#[derive(Debug)]
pub(crate) struct TileOut {
    /// Bytes and CRC-32 (0 when checksums are off); `None` for an empty chunk.
    pub chunk: Option<(Vec<u8>, u32)>,
    pub uses_dict: bool,
    /// Per hap of the block; `None` when all zero or off.
    pub ilen: Option<Vec<i64>>,
    /// Per FORMAT field.
    pub stats: Vec<ScanStats>,
}

pub(crate) struct AsmOpts {
    pub checksum: bool,
    pub ilen_prefix: bool,
    pub coding: Option<HapCoding>,
}

/// Encode tiles `tiles` (band-relative) of one block, in order.
pub(crate) fn encode_run(
    src: &DirectSrc,
    atoms: &BandAtoms,
    calls: &BlockCalls,
    carry: &[CarryDel],
    tiles: Range<u32>,
    opt: &AsmOpts,
    s: &mut AsmScratch,
) -> Vec<TileOut> {
    let band = atoms.band;
    let ts = u64::from(band.tile_size);
    let band_start = u64::from(band.first_tile) * ts;
    let nh = (calls.hi - calls.lo) as usize;

    s.special.clear();
    s.special
        .extend(atoms.schedules.keys().filter_map(|&(class, pos)| {
            let t = u32::try_from((u64::from(pos).checked_sub(band_start)?) / ts).ok()?;
            tiles.contains(&t).then_some((t, class, pos))
        }));
    s.special.sort_unstable();
    for bits in &mut s.special_bits {
        bits.clear();
        bits.resize((band.tile_size as usize).div_ceil(64), 0);
    }
    collect_crossing(
        src,
        atoms,
        calls,
        carry,
        u64::from(band.first_tile + tiles.start),
        &mut s.crossing,
    );

    // Each hap's first call at or after the run.
    let start = u64::from(tiles.start) * ts;
    s.snp_at.clear();
    s.indel_at.clear();
    for h in 0..nh {
        let (a, b) = (calls.snp_start[h] as usize, calls.snp_start[h + 1] as usize);
        let at = calls.snp[a..b].partition_point(|&v| u64::from(v >> 2) < start);
        s.snp_at.push((a + at) as u32);
        let (a, b) = (
            calls.indel_start[h] as usize,
            calls.indel_start[h + 1] as usize,
        );
        let at = calls.indel_pos[a..b].partition_point(|&p| u64::from(p) < band_start + start);
        s.indel_at.push((a + at) as u32);
    }

    let mut special = 0;
    tiles
        .map(|t| {
            let from = special;
            while special < s.special.len() && s.special[special].0 == t {
                special += 1;
            }
            encode_tile(src, atoms, calls, t, from..special, opt, s)
        })
        .collect()
}

/// The source key of dense indel `row`.
fn dense_indel_key(table: &DenseView, row: u32) -> u32 {
    as_u32(&table.keys)[row as usize]
}

/// The dense columns of one tile and class: the live rows of `regular` plus the
/// scheduled rows of its special positions.
fn dense_cols(
    src: &DirectSrc,
    atoms: &BandAtoms,
    tile: &TileAtoms,
    class: Class,
    special: &[(u32, Class, u32)],
    cols: &mut Vec<Col>,
) {
    cols.clear();
    let table = match class {
        Class::Snp => src.reader.dense_snp.as_ref(),
        Class::Indel => src.reader.dense_indel.as_ref(),
    };
    let Some(table) = table else { return };
    let regular = match class {
        Class::Snp => &tile.dense_snp,
        Class::Indel => &tile.dense_indel,
    };
    cols.extend(regular.iter().map(|d| Col {
        row: d.row,
        pos: d.pos,
        key2: match class {
            Class::Snp => d.key3,
            Class::Indel => dense_indel_key(table, d.row),
        },
        key3: d.key3,
        dup: 0,
    }));
    for &(_, c, pos) in special {
        if c != class {
            continue;
        }
        let sched = &atoms.schedules[&(class, pos)];
        cols.extend(sched.dense.iter().map(|&(row, rec)| {
            let r = sched.recs[rec as usize];
            Col {
                row,
                pos,
                key2: r.key2,
                key3: r.key3,
                dup: r.dup,
            }
        }));
    }
    cols.sort_unstable_by_key(|c| c.row);
}

/// The record of the `idx`-th call of output hap `hap` at a special position.
fn scheduled(sched: &Schedule, hap: u32, idx: u32) -> (u32, u32) {
    let at = sched
        .vk
        .binary_search_by_key(&(hap, idx), |e| (e.0, e.1))
        .expect("resolve schedules every call at a special position");
    let r = sched.recs[sched.vk[at].2 as usize];
    (r.key3, r.dup)
}

/// The `ilen` of source key `key2`.
fn ilen_of(src: &DirectSrc, key2: u32) -> i64 {
    if key2 & 1 == 1 {
        let offsets = src
            .reader
            .lut
            .as_ref()
            .expect("a lookup key has a long-allele table")
            .offsets();
        let row = (key2 >> 1) as usize;
        (offsets[row + 1] - offsets[row]) as i64 - 1
    } else if (key2 as i32) < 0 {
        i64::from((key2 as i32) >> 1)
    } else {
        // Inline insertion: the top bits hold `alt_len - 1`.
        i64::from(key2 >> 27)
    }
}

/// Mark `id` as carried by the current hap, keeping its smallest [`Prov`].
#[inline]
fn set_min(bits: &mut [u64], provs: &mut [u32], need_prov: bool, id: u32, prov: u32) {
    let (w, bit) = (id as usize / 64, 1 << (id % 64));
    if need_prov && (bits[w] & bit == 0 || prov < provs[id as usize]) {
        provs[id as usize] = prov;
    }
    bits[w] |= bit;
}

fn push_event(
    events: &mut Vec<Event>,
    entries: &mut Vec<(u128, u32)>,
    key: u128,
    prov: u32,
    ilen: i64,
) {
    entries.push((key, events.len() as u32));
    events.push(Event { prov, ilen });
}

fn encode_tile(
    src: &DirectSrc,
    atoms: &BandAtoms,
    calls: &BlockCalls,
    t: u32,
    special: Range<usize>,
    opt: &AsmOpts,
    s: &mut AsmScratch,
) -> TileOut {
    let AsmScratch {
        special: all_special,
        special_bits,
        snp_at,
        indel_at,
        crossing,
        snp_bits,
        indel_bits,
        snp,
        special_calls,
        events,
        event_start,
        entries,
        event_id,
        site_ilen,
        hap_bits,
        hap_prov,
        hap_ids,
        car,
        mis,
        snp_sites,
        indel_sites,
        counts,
        vals,
        stamp,
        val_at,
        ilen,
        enc,
    } = s;
    let band = atoms.band;
    let ts = u64::from(band.tile_size);
    let abs_tile = u64::from(band.first_tile + t);
    let tile_start = abs_tile * ts;
    let tile_end = tile_start + ts;
    let special = &all_special[special];
    let tile = &atoms.tiles[t as usize];
    let (lo, hi) = (calls.lo as usize, calls.hi as usize);
    let nh = hi - lo;
    let need_prov = !src.format.is_empty();
    let is_special = |bits: &[u64], off: u32| bits[off as usize / 64] >> (off % 64) & 1 == 1;
    for &(_, class, pos) in special {
        let off = (u64::from(pos) - tile_start) as usize;
        special_bits[class as usize][off / 64] |= 1 << (off % 64);
    }
    let has_special = [Class::Snp, Class::Indel].map(|c| special.iter().any(|e| e.1 == c));

    dense_cols(src, atoms, tile, Class::Snp, special, &mut snp_bits.cols);
    snp_bits.read(src, src.reader.dense_snp.as_ref(), lo, hi);
    dense_cols(
        src,
        atoms,
        tile,
        Class::Indel,
        special,
        &mut indel_bits.cols,
    );
    indel_bits.read(src, src.reader.dense_indel.as_ref(), lo, hi);

    // SNP sites.
    let base = ((u64::from(t) * ts) << 2) as u32;
    let bound = ((u64::from(t) + 1) * ts) << 2;
    let off = |pos: u32| (u64::from(pos) - tile_start) as u32;
    snp.reset(4 * band.tile_size as usize);
    special_calls.clear();
    for h in 0..nh {
        let first = calls.snp_start[h] as usize;
        let end = calls.snp_start[h + 1] as usize;
        let mut i = snp_at[h] as usize;
        while i < end && u64::from(calls.snp[i]) < bound {
            let code = calls.snp[i] - base;
            if has_special[0] && is_special(&special_bits[0], code >> 2) {
                let pos = calls.snp[i] >> 2;
                let idx = calls.snp[first..i]
                    .iter()
                    .rev()
                    .take_while(|&&v| v >> 2 == pos)
                    .count() as u32;
                let sched = &atoms.schedules[&(Class::Snp, (tile_start as u32) + (code >> 2))];
                let (key3, dup) = scheduled(sched, (lo + h) as u32, idx);
                let code = code & !3 | key3;
                snp.insert(code, dup);
                let prov = if need_prov { calls.snp_idx[i] } else { 0 };
                special_calls.push((h as u32, code, dup, prov));
            } else {
                snp.insert(code, 0);
            }
            i += 1;
        }
    }
    let col_code = |c: &Col| off(c.pos) << 2 | c.key3;
    for c in &snp_bits.cols {
        if snp_bits.carried(c).0 {
            snp.insert(col_code(c), c.dup);
        }
    }
    snp_sites.clear();
    let n_snp = snp.number(|code, dup| {
        snp_sites.push(SiteIn {
            pos_off: code >> 2,
            key: code & 3,
            cont_start: None,
            del_len: 0,
            carriers: Vec::new(),
            missing: Vec::new(),
            dup,
        });
    });
    for i in 0..snp_bits.cols.len() {
        let col = snp_bits.cols[i];
        let (carried, at) = snp_bits.carried(&col);
        if carried {
            snp_bits.id[at] = snp.id(col_code(&col), col.dup);
        }
    }

    // Indel events (calls and continuations), hap by hap, then the dense columns.
    events.clear();
    event_start.clear();
    event_start.push(0);
    entries.clear();
    let original = |pos_off: u32, key3: u32, dup: u32| {
        ORIGINAL | u128::from(pos_off) << 64 | u128::from(key3) << 32 | u128::from(dup)
    };
    let continuation = |pos: u32, key3: u32, dup: u32| {
        u128::from(key3) << 64 | u128::from(pos) << 32 | u128::from(dup)
    };
    let mut next_crossing = 0;
    for h in 0..nh {
        while let Some(x) = crossing.get(next_crossing).filter(|x| x.hap as usize == h) {
            next_crossing += 1;
            if u64::from(x.pos) < tile_start && x.last_tile >= abs_tile {
                push_event(
                    events,
                    entries,
                    continuation(x.pos, x.key3, x.dup),
                    x.prov,
                    0,
                );
            }
        }
        for d in &tile.dense_cont {
            let table = src
                .reader
                .dense_indel
                .as_ref()
                .expect("a dense deletion has a dense table");
            if table.carried(src.orig_haps[lo + h] as usize, d.row as usize) {
                push_event(
                    events,
                    entries,
                    continuation(d.pos, d.key3, 0),
                    DENSE | d.row,
                    0,
                );
            }
        }
        let first = calls.indel_start[h] as usize;
        let end = calls.indel_start[h + 1] as usize;
        let mut i = indel_at[h] as usize;
        while i < end && u64::from(calls.indel_pos[i]) < tile_end {
            let (pos, key2) = (calls.indel_pos[i], calls.indel_key2[i]);
            let (key3, dup) = if has_special[1] && is_special(&special_bits[1], off(pos)) {
                let idx = calls.indel_pos[first..i]
                    .iter()
                    .rev()
                    .take_while(|&&p| p == pos)
                    .count() as u32;
                scheduled(&atoms.schedules[&(Class::Indel, pos)], (lo + h) as u32, idx)
            } else if key2 & 1 == 1 {
                (atoms.lut[&(pos, key2)], 0)
            } else {
                (key2, 0)
            };
            let prov = if need_prov { calls.indel_idx[i] } else { 0 };
            let ilen = if opt.ilen_prefix {
                ilen_of(src, key2)
            } else {
                0
            };
            push_event(events, entries, original(off(pos), key3, dup), prov, ilen);
            i += 1;
        }
        indel_at[h] = i as u32;
        event_start.push(events.len() as u32);
        if ((h + 1) % RELEASE_HAPS == 0 || h + 1 == nh)
            && !tile.dense_cont.is_empty()
            && let Some(table) = &src.reader.dense_indel
        {
            release_dense_rows(table, &src.orig_haps[lo + h - h % RELEASE_HAPS..=lo + h]);
        }
    }
    for (c, col) in indel_bits.cols.iter().enumerate() {
        if indel_bits.carried(col).0 {
            entries.push((original(off(col.pos), col.key3, col.dup), DENSE | c as u32));
        }
    }
    entries.sort_unstable_by_key(|e| e.0);
    event_id.clear();
    event_id.resize(events.len(), 0);
    indel_sites.clear();
    site_ilen.clear();
    let (mut n_cont, mut last) = (0u32, None);
    for &(key, slot) in entries.iter() {
        if last != Some(key) {
            last = Some(key);
            let cont = key & ORIGINAL == 0;
            let key3 = if cont {
                (key >> 64) as u32
            } else {
                (key >> 32) as u32
            };
            let (pos_off, cont_start) = if cont {
                n_cont += 1;
                let origin = i64::from((key >> 32) as u32);
                (0, Some((origin - tile_start as i64) as i32))
            } else {
                ((key >> 64) as u32, None)
            };
            indel_sites.push(SiteIn {
                pos_off,
                key: key3,
                cont_start,
                del_len: svar2_codec::deletion_len(key3),
                carriers: Vec::new(),
                missing: Vec::new(),
                dup: key as u32,
            });
            site_ilen.push(0);
        }
        let id = n_snp + indel_sites.len() as u32 - 1;
        let value = if slot & DENSE == 0 {
            event_id[slot as usize] = id;
            events[slot as usize].ilen
        } else {
            let col = indel_bits.cols[(slot & !DENSE) as usize];
            let at = indel_bits.carried(&col).1;
            indel_bits.id[at] = id;
            if opt.ilen_prefix && key & ORIGINAL != 0 {
                ilen_of(src, col.key2)
            } else {
                0
            }
        };
        site_ilen[(id - n_snp) as usize] = value;
    }

    let n = n_snp as usize + indel_sites.len();
    let clear = |special_bits: &mut [Vec<u64>; 2]| {
        for &(_, class, pos) in special {
            let off = (u64::from(pos) - tile_start) as usize;
            special_bits[class as usize][off / 64] = 0;
        }
    };
    let n_format = src.format.len();
    let mut stats = vec![ScanStats::empty(); n_format];
    if n == 0 {
        clear(special_bits);
        return TileOut {
            chunk: None,
            uses_dict: false,
            ilen: None,
            stats,
        };
    }

    // Per hap: merge the sources, drop repeats, and read what the calls need.
    car.start.clear();
    car.start.push(0);
    // Not cleared: `merge` overwrites it, and it is cut to size below.
    let mut n_car = 0;
    counts.clear();
    counts.resize(n, [0, 0]);
    vals.resize_with(n_format, Vec::new);
    vals.iter_mut().for_each(Vec::clear);
    if n_format > 0 {
        stamp.clear();
        stamp.resize(n, 0);
        val_at.clear();
        val_at.resize(n, 0);
    }
    ilen.clear();
    ilen.resize(if opt.ilen_prefix { nh } else { 0 }, 0);
    let cont_ids = n_snp..n_snp + n_cont;
    hap_bits.clear();
    hap_bits.resize(n.div_ceil(64), 0);
    hap_prov.resize(if need_prov { n } else { 0 }, 0);
    let per_call = need_prov || opt.ilen_prefix;
    let mut next_special = 0;
    // Only FORMAT fields need each call's provenance, and so the bitmap.
    let direct = !need_prov;
    if direct {
        snp_bits.find_odd();
        indel_bits.find_odd();
    }
    for h in 0..nh {
        if direct {
            let end = calls.snp_start[h + 1] as usize;
            let mut i = snp_at[h] as usize;
            hap_ids.clear();
            while i < end && u64::from(calls.snp[i]) < bound {
                let code = calls.snp[i] - base;
                if !(has_special[0] && is_special(&special_bits[0], code >> 2)) {
                    hap_ids.push(snp.id(code, 0));
                }
                i += 1;
            }
            snp_at[h] = i as u32;
            while let Some(&(_, code, dup, _)) = special_calls
                .get(next_special)
                .filter(|c| c.0 as usize == h)
            {
                next_special += 1;
                hap_ids.push(snp.id(code, dup));
            }
            snp_bits.push_odd(h, hap_ids);
            hap_ids.sort_unstable();
            n_car = snp_bits.merge(h, hap_ids, &mut car.site, n_car, counts);
            let from = n_car;
            hap_ids.clear();
            hap_ids.extend(&event_id[event_start[h] as usize..event_start[h + 1] as usize]);
            indel_bits.push_odd(h, hap_ids);
            hap_ids.sort_unstable();
            n_car = indel_bits.merge(h, hap_ids, &mut car.site, n_car, counts);
            car.start.push(n_car as u32);
            if opt.ilen_prefix {
                ilen[h] = car.site[from..n_car]
                    .iter()
                    .map(|&id| site_ilen[(id - n_snp) as usize])
                    .sum();
            }
            continue;
        }
        if h == 0 {
            car.site.clear();
        }
        // Dense rows first, so a var_key call's provenance replaces theirs.
        // Two rows of one record can both be a hap's: the lower one counts.
        for bits in [&*snp_bits, &*indel_bits] {
            bits.for_each_of(h, |id, row| {
                set_min(hap_bits, hap_prov, need_prov, id, DENSE | row);
            });
        }
        let end = calls.snp_start[h + 1] as usize;
        let mut i = snp_at[h] as usize;
        while i < end && u64::from(calls.snp[i]) < bound {
            let code = calls.snp[i] - base;
            if !(has_special[0] && is_special(&special_bits[0], code >> 2)) {
                let id = snp.id(code, 0);
                hap_bits[id as usize / 64] |= 1 << (id % 64);
                if need_prov {
                    hap_prov[id as usize] = calls.snp_idx[i];
                }
            }
            i += 1;
        }
        snp_at[h] = i as u32;
        while let Some(&(_, code, dup, prov)) = special_calls
            .get(next_special)
            .filter(|c| c.0 as usize == h)
        {
            next_special += 1;
            set_min(hap_bits, hap_prov, need_prov, snp.id(code, dup), prov);
        }
        for e in event_start[h] as usize..event_start[h + 1] as usize {
            set_min(hap_bits, hap_prov, need_prov, event_id[e], events[e].prov);
        }

        let from = car.site.len();
        for (w, word) in hap_bits.iter_mut().enumerate() {
            let mut x = std::mem::take(word);
            while x != 0 {
                car.site.push(w as u32 * 64 + x.trailing_zeros());
                x &= x - 1;
            }
        }
        for &id in &car.site[from..] {
            counts[id as usize][0] += 1;
        }
        car.start.push(car.site.len() as u32);
        if !per_call {
            continue;
        }
        for (at, &id) in car.site.iter().enumerate().skip(from) {
            if opt.ilen_prefix && id >= n_snp {
                ilen[h] += site_ilen[(id - n_snp) as usize];
            }
            if !need_prov {
                continue;
            }
            let prov = hap_prov[id as usize];
            let cont = cont_ids.contains(&id);
            // A sample's value is its first carrying hap's.
            let sample = ((lo + h) / src.ploidy) as u32 + 1;
            if stamp[id as usize] == sample {
                let from = val_at[id as usize] as usize;
                for v in vals.iter_mut() {
                    v.push(v[from]);
                }
                continue;
            }
            stamp[id as usize] = sample;
            val_at[id as usize] = at as u32;
            let class = u8::from(id >= n_snp);
            let orig_hap = src.orig_haps[lo + h] as usize;
            for ((field, v), stats) in src.format.iter().zip(vals.iter_mut()).zip(&mut stats) {
                let value = if prov & DENSE != 0 {
                    let row = (prov & !DENSE) as usize;
                    field.views[sub_idx(class, FieldRow::Dense(row))]
                        .format_at(row, src.orig_samples[(lo + h) / src.ploidy] as usize)
                } else {
                    let column = if class == 0 {
                        &src.reader.vk_snp
                    } else {
                        &src.reader.vk_indel
                    };
                    let call = column.column(orig_hap).start + prov as usize;
                    field.views[sub_idx(class, FieldRow::Vk(call))].value_at(call)
                };
                let bits = field.spec.staged_bits(to_f64(value, &field.spec));
                if !cont {
                    stats.observe_staged(&field.spec, bits);
                }
                v.push(bits);
            }
        }
    }
    if direct {
        car.site.truncate(n_car);
    }
    clear(special_bits);
    snp.clear();

    mis.start.clear();
    mis.start.resize(nh + 1, 0);
    mis.site.clear();
    let fields: Vec<(bool, &[u32])> = src
        .format
        .iter()
        .zip(vals.iter())
        .map(|(f, v)| (f.spec.stage_is_float(), v.as_slice()))
        .collect();
    let (mut bytes, uses_dict) = encode_calls(
        snp_sites,
        indel_sites,
        nh as u32,
        src.ploidy as u32,
        car,
        mis,
        &fields,
        counts,
        opt.coding,
        enc,
    )
    .expect("assembled calls satisfy the codec's input contract");
    // A whole group of chunks is held until it is written, and `bytes` grew
    // by appends: give back the spare capacity the memory model does not count.
    bytes.shrink_to_fit();
    let crc = if opt.checksum {
        crc32fast::hash(&bytes)
    } else {
        0
    };
    TileOut {
        chunk: Some((bytes, crc)),
        uses_dict,
        ilen: ilen.iter().any(|&x| x != 0).then(|| ilen.clone()),
        stats,
    }
}

/// The block's deletions that leave their start tile and reach tile `min_reach`
/// or beyond, except regular dense ones (the atoms
/// list those). Sorted by hap; a hap holds each site once, with its smallest
/// [`Prov`].
fn collect_crossing(
    src: &DirectSrc,
    atoms: &BandAtoms,
    calls: &BlockCalls,
    carry: &[CarryDel],
    min_reach: u64,
    out: &mut Vec<Crossing>,
) {
    let ts = u64::from(atoms.band.tile_size);
    let last_tile =
        |pos: u32, key3: u32| (u64::from(pos) + u64::from(svar2_codec::deletion_len(key3))) / ts;
    out.clear();
    let mut push = |hap: u32, pos: u32, key3: u32, dup: u32, prov: u32| {
        let last_tile = last_tile(pos, key3);
        if last_tile >= min_reach && last_tile > u64::from(pos) / ts {
            out.push(Crossing {
                hap,
                pos,
                key3,
                dup,
                prov,
                last_tile,
            });
        }
    };
    for c in carry {
        push(c.hap, c.pos, c.key3, c.dup, c.prov.0);
    }
    let (lo, hi) = (calls.lo as usize, calls.hi as usize);
    for h in 0..hi - lo {
        let first = calls.indel_start[h] as usize;
        for i in first..calls.indel_start[h + 1] as usize {
            let (pos, key2) = (calls.indel_pos[i], calls.indel_key2[i]);
            // A deletion's key is the same in the source and the output.
            if svar2_codec::deletion_len(key2) == 0 || last_tile(pos, key2) < min_reach {
                continue;
            }
            let (key3, dup) = match atoms.schedules.get(&(Class::Indel, pos)) {
                Some(sched) => {
                    let idx = calls.indel_pos[first..i]
                        .iter()
                        .rev()
                        .take_while(|&&p| p == pos)
                        .count() as u32;
                    scheduled(sched, (lo + h) as u32, idx)
                }
                None => (key2, 0),
            };
            let prov = calls.indel_idx.get(i).copied().unwrap_or(0);
            push(h as u32, pos, key3, dup, prov);
        }
    }
    // The scheduled dense deletions that reach far enough: (pos, record, row).
    let rows: Vec<(u32, Rec, u32)> = atoms
        .schedules
        .iter()
        .filter(|&(&(class, _), _)| class == Class::Indel)
        .flat_map(|(&(_, pos), sched)| {
            sched
                .dense
                .iter()
                .map(move |&(row, rec)| (pos, sched.recs[rec as usize], row))
        })
        .filter(|&(pos, r, _)| {
            svar2_codec::deletion_len(r.key3) != 0 && last_tile(pos, r.key3) >= min_reach
        })
        .collect();
    if let (false, Some(table)) = (rows.is_empty(), src.reader.dense_indel.as_ref()) {
        for (c, haps) in src.orig_haps[lo..hi].chunks(RELEASE_HAPS).enumerate() {
            for (j, &hap) in haps.iter().enumerate() {
                let h = (c * RELEASE_HAPS + j) as u32;
                for &(pos, r, row) in &rows {
                    if table.carried(hap as usize, row as usize) {
                        push(h, pos, r.key3, r.dup, DENSE | row);
                    }
                }
            }
            release_dense_rows(table, haps);
        }
    }
    out.sort_unstable_by_key(|c| (c.hap, c.pos, c.key3, c.dup, c.prov));
    out.dedup_by_key(|c| (c.hap, c.pos, c.key3, c.dup));
}

/// Deletions of this block that reach past the band, old and new.
pub(crate) fn carry_out(
    src: &DirectSrc,
    atoms: &BandAtoms,
    calls: &BlockCalls,
    carry: &[CarryDel],
) -> Vec<CarryDel> {
    let band = atoms.band;
    let mut crossing = Vec::new();
    collect_crossing(
        src,
        atoms,
        calls,
        carry,
        u64::from(band.first_tile + band.n_tiles),
        &mut crossing,
    );
    crossing
        .into_iter()
        .map(|c| CarryDel {
            hap: c.hap,
            pos: c.pos,
            key3: c.key3,
            dup: c.dup,
            prov: Prov(c.prov),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    //! Every chunk is compared with the old path (`Svar2RecordSource` ->
    //! `ChunkAssembler` -> `Tiler` -> `encode_block`, run by `convert`) on small
    //! SVAR2 contigs written straight to sidecar files, so each case chains the
    //! real gather, resolve and assemble steps.

    use std::fs;
    use std::path::Path;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Mutex};

    use proptest::prelude::*;

    use super::*;
    use crate::field::{FieldCategory, FieldSpec, HtslibType, StorageDtype};
    use crate::layout::{self, ContigPaths, FieldSub};
    use crate::logging::EventSink;
    use crate::nrvk::LongAlleleTableWriter;
    use crate::orchestrator::{ReaderCtx, SourceSpec, spawn_reader};
    use crate::record_source::resolve_scalar;
    use crate::rvk::{VarKey, classify_variant};
    use crate::svar2_record_source::to_f64;
    use crate::svar3::direct::atoms::{LutState, resolve_band};
    use crate::svar3::direct::columns::{Cursors, gather_band};
    use crate::svar3::direct::types::Band;
    use crate::svar3::layout::Paths3;
    use crate::svar3::meta::{Meta3, Missingness};
    use crate::svar3::tile::{CallsetSites, Tile, Tiler};
    use crate::svar3::write::{WriteParams, convert};

    // ------------------------------------------------------------- stores

    const CHR: &str = "chr1";
    /// Long ALT alleles of the source LUT. Two rows hold the same bytes.
    const LONG: [&[u8]; 4] = [
        b"ACGTACGTACGTACG",
        b"TTTTTTTTTTTTTTTTTTTT",
        b"AC",
        b"ACGTACGTACGTACG",
    ];
    /// Deletion lengths in [`indel_key`]; the longest.
    const MAX_DEL: u32 = 25;

    /// The indel key pool: deletions of several lengths, inline and long
    /// insertions.
    fn indel_key(i: u32) -> u32 {
        match i % 10 {
            0 => svar2_codec::encode_pure_del(-1),
            1 => svar2_codec::encode_pure_del(-3),
            2 => svar2_codec::encode_pure_del(-9),
            3 => svar2_codec::encode_pure_del(-(MAX_DEL as i32)),
            4 | 5 => {
                let alt: &[u8] = if i % 10 == 4 { b"AC" } else { b"GTG" };
                let (tx, _rx) = crossbeam_channel::unbounded();
                match classify_variant(
                    alt.len() as i32 - 1,
                    alt,
                    &mut LongAlleleTableWriter::new(tx, 1 << 16),
                ) {
                    VarKey::Indel(k) => k,
                    VarKey::Snp(_) => unreachable!(),
                }
            }
            x => svar2_codec::encode_lookup(x - 6),
        }
    }

    /// One SVAR2 contig in memory. Columns are sorted by position; the key
    /// order within a position is as given.
    #[derive(Clone, Debug, Default)]
    struct Contig {
        n_samples: usize,
        ploidy: usize,
        /// Per original hap, `(pos, code)`.
        vk_snp: Vec<Vec<(u32, u32)>>,
        /// Per original hap, `(pos, key)`.
        vk_indel: Vec<Vec<(u32, u32)>>,
        /// `(pos, key, carrier haps)` rows.
        dense_snp: Vec<(u32, u32, Vec<usize>)>,
        dense_indel: Vec<(u32, u32, Vec<usize>)>,
        /// Seeds the field values.
        seed: u64,
    }

    impl Contig {
        fn new(n_samples: usize) -> Self {
            Self {
                n_samples,
                ploidy: 2,
                vk_snp: vec![Vec::new(); 2 * n_samples],
                vk_indel: vec![Vec::new(); 2 * n_samples],
                ..Default::default()
            }
        }

        fn positions(&self) -> impl Iterator<Item = u32> + '_ {
            let vk = self
                .vk_snp
                .iter()
                .chain(&self.vk_indel)
                .flatten()
                .map(|c| c.0);
            let dense = self.dense_snp.iter().chain(&self.dense_indel).map(|c| c.0);
            vk.chain(dense)
        }

        fn min_pos(&self) -> u32 {
            self.positions().min().unwrap_or(0)
        }

        fn shift(&mut self, by: u32) {
            let vk = self.vk_snp.iter_mut().chain(&mut self.vk_indel);
            vk.flatten().for_each(|c| c.0 += by);
            let dense = self.dense_snp.iter_mut().chain(&mut self.dense_indel);
            dense.for_each(|r| r.0 += by);
        }

        fn max_pos(&self) -> u32 {
            self.positions().max().unwrap_or(0)
        }

        fn write(&self, dir: &Path, fields: &[FieldSpec]) {
            let paths = ContigPaths::new(dir.to_str().unwrap(), CHR);
            let n_haps = self.n_samples * self.ploidy;
            let pack = |codes: &[u32]| {
                let mut out = vec![0u8; codes.len().div_ceil(4)];
                for (i, &c) in codes.iter().enumerate() {
                    out[i >> 2] |= (c as u8) << ((i & 3) * 2);
                }
                out
            };
            let keys = |k: Vec<u32>, snp: bool| {
                if snp {
                    pack(&k)
                } else {
                    bytemuck::cast_slice(&k).to_vec()
                }
            };
            fs::create_dir_all(dir.join(CHR)).unwrap();
            let mut n_calls = [0; 2];
            for (class, cols, sub) in [
                (0, &self.vk_snp, paths.var_key_snp_dir()),
                (1, &self.vk_indel, paths.var_key_indel_dir()),
            ] {
                fs::create_dir_all(&sub).unwrap();
                let mut offsets = vec![0u64];
                for c in cols {
                    offsets.push(offsets.last().unwrap() + c.len() as u64);
                }
                let all = cols.concat();
                n_calls[class] = all.len();
                let pos: Vec<u32> = all.iter().map(|c| c.0).collect();
                fs::write(layout::positions(&sub), bytemuck::cast_slice(&pos)).unwrap();
                let k = all.iter().map(|c| c.1).collect();
                fs::write(layout::alleles(&sub), keys(k, class == 0)).unwrap();
                ndarray_npy::write_npy(layout::offsets(&sub), &ndarray::Array1::from(offsets))
                    .unwrap();
            }
            let mut n_rows = [0; 2];
            for (class, rows, sub) in [
                (0, &self.dense_snp, paths.dense_snp_dir()),
                (1, &self.dense_indel, paths.dense_indel_dir()),
            ] {
                n_rows[class] = rows.len();
                if rows.is_empty() {
                    continue;
                }
                fs::create_dir_all(&sub).unwrap();
                let pos: Vec<u32> = rows.iter().map(|r| r.0).collect();
                fs::write(layout::positions(&sub), bytemuck::cast_slice(&pos)).unwrap();
                let k = rows.iter().map(|r| r.1).collect();
                fs::write(layout::alleles(&sub), keys(k, class == 0)).unwrap();
                let mut genos = vec![0u8; (n_haps * rows.len()).div_ceil(8)];
                for (row, r) in rows.iter().enumerate() {
                    for &h in &r.2 {
                        crate::bits::set_bit(&mut genos, h * rows.len() + row);
                    }
                }
                fs::write(layout::genotypes(&sub), genos).unwrap();
            }
            // The source LUT.
            fs::create_dir_all(paths.long_alleles_bin().parent().unwrap()).unwrap();
            fs::write(paths.long_alleles_bin(), LONG.concat()).unwrap();
            let mut offsets = vec![0u64];
            for a in LONG {
                offsets.push(offsets.last().unwrap() + a.len() as u64);
            }
            ndarray_npy::write_npy(paths.long_allele_offsets(), &ndarray::Array1::from(offsets))
                .unwrap();

            for (f, spec) in fields.iter().enumerate() {
                let format = spec.category == FieldCategory::Format;
                let cat = if format { "format" } else { "info" };
                for (i, (sub, n)) in [
                    (FieldSub::VkSnp, n_calls[0]),
                    (FieldSub::VkIndel, n_calls[1]),
                    (FieldSub::DenseSnp, n_rows[0]),
                    (FieldSub::DenseIndel, n_rows[1]),
                ]
                .into_iter()
                .enumerate()
                {
                    let n = if format && i >= 2 {
                        n * self.n_samples
                    } else {
                        n
                    };
                    let mut bytes = Vec::new();
                    for v in 0..n {
                        let x = (self.seed ^ ((f * 4 + i) as u64) << 32 ^ v as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            >> 40;
                        match spec.dtype {
                            StorageDtype::F32 => {
                                let v = if x.is_multiple_of(11) {
                                    f32::NAN
                                } else {
                                    x as f32 / 64.0
                                };
                                bytes.extend(v.to_le_bytes());
                            }
                            StorageDtype::I16 => {
                                let v = if x.is_multiple_of(7) {
                                    i16::MIN
                                } else {
                                    x as i16
                                };
                                bytes.extend(v.to_le_bytes());
                            }
                            _ => bytes.extend((x as i32).to_le_bytes()),
                        }
                    }
                    let path = paths.field_values(cat, &spec.name, sub);
                    fs::create_dir_all(path.parent().unwrap()).unwrap();
                    fs::write(path, bytes).unwrap();
                }
            }
        }
    }

    fn fields() -> Vec<FieldSpec> {
        let f = |name: &str, category, htype, dtype, default| FieldSpec {
            name: name.into(),
            category,
            htype,
            dtype,
            default,
        };
        use FieldCategory::{Format, Info};
        vec![
            f("DP", Info, HtslibType::Int, StorageDtype::I32, None),
            f("DS", Format, HtslibType::Float, StorageDtype::F32, None),
            f("AF", Info, HtslibType::Float, StorageDtype::F32, Some(0.5)),
            f("AD", Format, HtslibType::Int, StorageDtype::I16, None),
        ]
    }

    // ------------------------------------------------------------- driver

    #[derive(Clone, Debug)]
    struct Cfg {
        sample_idx: Vec<usize>,
        regions: Vec<(u32, u32)>,
        fields: Vec<FieldSpec>,
        tile_size: u32,
        block_size: u32,
        band_len: u32,
        run_len: u32,
        coding: Option<HapCoding>,
    }

    impl Cfg {
        fn all(c: &Contig) -> Self {
            Cfg {
                sample_idx: (0..c.n_samples).collect(),
                regions: Vec::new(),
                fields: Vec::new(),
                tile_size: 100,
                block_size: (c.n_samples * c.ploidy) as u32,
                band_len: u32::MAX,
                run_len: u32::MAX,
                coding: None,
            }
        }

        fn blocks(&self, ploidy: usize) -> Vec<(u32, u32)> {
            let n = (self.sample_idx.len() * ploidy) as u32;
            (0..n)
                .step_by(self.block_size as usize)
                .map(|lo| (lo, (lo + self.block_size).min(n)))
                .collect()
        }
    }

    /// `[block][tile]`.
    type Grid<T> = Vec<Vec<T>>;

    struct New {
        chunks: Grid<Option<(Vec<u8>, u32)>>,
        ilen: Grid<Option<Vec<i64>>>,
        /// Per tile, per FORMAT field, over all blocks.
        stats: Vec<Vec<ScanStats>>,
        /// Per INFO field: staged values of the SNP rows, then the indel rows.
        info: [Vec<Vec<u32>>; 2],
        /// The new long alleles and each one's end offset.
        lut: (Vec<u8>, Vec<u64>),
    }

    fn run_new(c: &Contig, store: &Path, cfg: &Cfg, n_tiles: u32) -> New {
        let src = DirectSrc::open(
            store.to_str().unwrap(),
            CHR,
            c.n_samples,
            c.ploidy,
            &cfg.sample_idx,
            &cfg.fields,
            cfg.regions.clone(),
        )
        .unwrap();
        let blocks = cfg.blocks(c.ploidy);
        let want_idx = !cfg.fields.is_empty();
        let want_info = !src.info.is_empty();
        let n_format = src.format.len();
        let mut out = New {
            lut: Default::default(),
            chunks: vec![Vec::new(); blocks.len()],
            ilen: vec![Vec::new(); blocks.len()],
            stats: Vec::new(),
            info: [
                vec![Vec::new(); src.info.len()],
                vec![Vec::new(); src.info.len()],
            ],
        };
        let mut cur = Cursors::new(&src);
        let mut carried = Vec::new();
        let mut lut = LutState::default();
        let mut carry: Vec<Vec<CarryDel>> = vec![Vec::new(); blocks.len()];
        let opt = AsmOpts {
            checksum: true,
            ilen_prefix: true,
            coding: cfg.coding,
        };
        // One scratch for everything, to catch state left behind.
        let mut s = AsmScratch::default();
        // A store far along its contig starts there: nothing is before it.
        let mut tile = c.min_pos() / cfg.tile_size;
        for _ in 0..tile {
            out.chunks.iter_mut().for_each(|b| b.push(None));
            out.ilen.iter_mut().for_each(|b| b.push(None));
            out.stats.push(vec![ScanStats::empty(); n_format]);
        }
        while tile < n_tiles {
            let band = Band {
                first_tile: tile,
                n_tiles: cfg.band_len.min(n_tiles - tile),
                tile_size: cfg.tile_size,
            };
            let calls = gather_band(&src, band, &blocks, &mut cur, want_idx, u64::MAX).unwrap();
            let atoms = resolve_band(&src, band, &calls, &mut carried, &mut lut, want_info);
            out.lut.0.append(&mut lut.bytes);
            out.lut.1.append(&mut lut.ends);
            let mut stats = vec![vec![ScanStats::empty(); n_format]; band.n_tiles as usize];
            for (b, calls) in calls.iter().enumerate() {
                let mut t = 0;
                while t < band.n_tiles {
                    let run = t..band.n_tiles.min(t.saturating_add(cfg.run_len));
                    t = run.end;
                    let got = encode_run(&src, &atoms, calls, &carry[b], run.clone(), &opt, &mut s);
                    assert_eq!(got.len(), run.len());
                    for (t, o) in run.zip(got) {
                        assert_eq!(o.stats.len(), n_format);
                        for (a, b) in stats[t as usize].iter_mut().zip(&o.stats) {
                            a.merge(*b);
                        }
                        let dict = o
                            .chunk
                            .as_ref()
                            .is_some_and(|c| crate::svar3::chunk::chunk_uses_hap_dict(&c.0));
                        assert_eq!(o.uses_dict, dict);
                        out.chunks[b].push(o.chunk);
                        out.ilen[b].push(o.ilen);
                    }
                }
                carry[b] = carry_out(&src, &atoms, calls, &carry[b]);
            }
            out.stats.extend(stats);
            // What the driver does with `info_first`.
            for tile in &atoms.tiles {
                for (i, first) in tile.info_first.iter().enumerate() {
                    let v = first.load(Relaxed);
                    assert_ne!(v, u64::MAX, "a listed site no block saw");
                    let (hap, prov) = ((v >> 32) as usize, v as u32);
                    let class = usize::from(i >= tile.snp.len());
                    for (f, field) in src.info.iter().enumerate() {
                        let dense = prov >> 31 == 1;
                        let view = &field.views[2 * usize::from(dense) + class];
                        let at = if dense {
                            (prov & !(1 << 31)) as usize
                        } else {
                            let vk = [&src.reader.vk_snp, &src.reader.vk_indel][class];
                            vk.column(src.orig_haps[hap] as usize).start + prov as usize
                        };
                        let x = to_f64(view.value_at(at), &field.spec);
                        out.info[class][f].push(field.spec.staged_bits(resolve_scalar(
                            Some(&[x]),
                            1,
                            &field.spec,
                        )));
                    }
                }
            }
            tile += band.n_tiles;
        }
        out
    }

    /// The old path's tiles and callset site list.
    fn run_tiler(c: &Contig, store: &Path, cfg: &Cfg) -> (Vec<Tile>, CallsetSites) {
        let samples: Vec<String> = cfg.sample_idx.iter().map(|s| format!("s{s}")).collect();
        let (tx, rx) = crossbeam_channel::unbounded();
        let reader = spawn_reader(
            SourceSpec::Svar2 {
                store: store.to_str().unwrap().into(),
                n_samples: c.n_samples,
                sample_idx: cfg.sample_idx.clone(),
                regions: cfg.regions.clone(),
            },
            ReaderCtx {
                fasta: None,
                chrom: CHR.into(),
                samples,
                chunk_size: 3,
                ploidy: c.ploidy,
                skip_out_of_scope: false,
                check_ref: crate::normalize::CheckRef::Error,
                processing_threads: 1,
                fields: cfg.fields.clone(),
                shard_worker_tids: Arc::new(Mutex::new(Vec::new())),
                pending_gauge: Arc::new(crate::monitor::PendingGauge::default()),
                track_missing: false,
                presence: crate::types::Presence::Sparse,
                phase: Default::default(),
            },
            tx,
        );
        let of = |cat| cfg.fields.iter().filter(move |f| f.category == cat);
        let (lut_tx, _lut_rx) = crossbeam_channel::unbounded();
        let mut tiler = Tiler::new(
            cfg.tile_size,
            (cfg.sample_idx.len() * c.ploidy) as u32,
            LongAlleleTableWriter::new(lut_tx, 1 << 16),
        )
        .with_fields(
            of(FieldCategory::Info).count(),
            of(FieldCategory::Format).count(),
        )
        .with_format_specs(of(FieldCategory::Format).cloned().collect())
        .with_missing_unknown();
        let mut tiles = Vec::new();
        for chunk in rx.iter() {
            tiles.extend(tiler.push(&chunk));
        }
        reader.join().unwrap().unwrap();
        let (rest, sites, _) = tiler.finish();
        tiles.extend(rest);
        (tiles, sites)
    }

    /// Row `t` of `ilen_prefix` for block `b`.
    fn ilen_row(dir: &[u8], data: &[u8], row: usize, n: usize) -> Vec<i32> {
        let e = &dir[16 * row..16 * row + 16];
        let off = u64::from_le_bytes(e[..8].try_into().unwrap()) as usize;
        let base = i32::from_le_bytes(e[8..12].try_into().unwrap());
        let width = e[12] as usize;
        (0..n)
            .map(|j| {
                let d = (0..width).fold(0u32, |d, k| {
                    d | u32::from(crate::bits::get_bit(&data[off..], j * width + k)) << k
                });
                base.wrapping_add(d as i32)
            })
            .collect()
    }

    /// Run both paths on `c` under `cfg` and compare every chunk, its CRC, the
    /// FORMAT stats, the INFO values and the `ilen` sums. Returns the chunks.
    fn check(c: &Contig, cfg: &Cfg) -> Grid<Option<(Vec<u8>, u32)>> {
        let tmp = tempfile::tempdir().unwrap();
        let svar2 = tmp.path().join("in");
        c.write(&svar2, &cfg.fields);
        let n_tiles = (c.max_pos() + MAX_DEL) / cfg.tile_size + 2;
        let new = run_new(c, &svar2, cfg, n_tiles);

        let svar3 = tmp.path().join("out");
        let mut meta = Meta3::new(
            c.ploidy as u32,
            cfg.tile_size,
            cfg.block_size,
            Missingness::Unknown,
        );
        meta.ilen_prefix = true;
        let source = SourceSpec::Svar2 {
            store: svar2.to_str().unwrap().into(),
            n_samples: c.n_samples,
            sample_idx: cfg.sample_idx.clone(),
            regions: cfg.regions.clone(),
        };
        convert(
            vec![(CHR.into(), source)],
            &svar3,
            &mut meta,
            WriteParams {
                samples: cfg.sample_idx.iter().map(|s| format!("s{s}")).collect(),
                sources: vec!["in".into()],
                fasta: None,
                chunk_size: 3,
                skip_out_of_scope: false,
                check_ref: crate::normalize::CheckRef::Error,
                processing_threads: 1,
                dense_cap: 2,
                long_allele_capacity: 1 << 16,
                concurrent_contigs: 1,
                encode_threads: 1,
                fields: cfg.fields.clone(),
                hap_coding: cfg.coding,
            },
            &EventSink::disabled(),
        )
        .unwrap();

        let p = Paths3::new(&svar3, CHR);
        let read = |f| fs::read(f).unwrap_or_default();
        let u32s = |f| bytemuck::pod_collect_to_vec::<u8, u32>(&read(f));
        let (ntiles, lens, crcs) = (
            u32s(p.block_ntiles_bin()),
            u32s(p.chunk_len_bin()),
            u32s(p.chunk_crc32_bin()),
        );
        let (offs, data) = (read(p.chunk_offset_bin()), read(p.chunks_bin()));
        let (dir, ilen_data) = (read(p.ilen_prefix_dir_bin()), read(p.ilen_prefix_bin()));
        let blocks = cfg.blocks(c.ploidy);
        let (mut row, mut ilen_at) = (0, 0);
        for (b, &(lo, hi)) in blocks.iter().enumerate() {
            let old_tiles = ntiles[b] as usize;
            assert!(old_tiles <= n_tiles as usize);
            let mut sum = vec![0i64; (hi - lo) as usize];
            for t in 0..n_tiles as usize {
                let old = (t < old_tiles && lens[row + t] > 0).then(|| {
                    let at = &offs[8 * (row + t)..8 * (row + t) + 8];
                    let off = u64::from_le_bytes(at.try_into().unwrap()) as usize;
                    (
                        data[off..off + lens[row + t] as usize].to_vec(),
                        crcs[row + t],
                    )
                });
                assert_eq!(new.chunks[b][t], old, "block {b} tile {t}, {cfg:?}");
                if t <= old_tiles {
                    let want: Vec<i32> = sum.iter().map(|&s| s as i32).collect();
                    assert_eq!(
                        ilen_row(&dir, &ilen_data, ilen_at + t, sum.len()),
                        want,
                        "ilen_prefix of block {b} tile {t}, {cfg:?}"
                    );
                }
                if let Some(x) = &new.ilen[b][t] {
                    assert!(x.iter().any(|&x| x != 0), "all-zero ilen must be None");
                    sum.iter_mut().zip(x).for_each(|(a, x)| *a += x);
                }
            }
            row += old_tiles;
            ilen_at += old_tiles + 1;
        }

        let (tiles, sites) = run_tiler(c, &svar2, cfg);
        let format: Vec<&FieldSpec> = cfg
            .fields
            .iter()
            .filter(|f| f.category == FieldCategory::Format)
            .collect();
        for t in 0..n_tiles {
            let mut old = vec![ScanStats::empty(); format.len()];
            for s in tiles
                .iter()
                .filter(|x| x.index == t)
                .flat_map(|x| &x.sites)
                .filter(|s| s.cont_start.is_none())
            {
                for (f, spec) in format.iter().enumerate() {
                    for &x in &s.format.vals[f] {
                        old[f].observe_staged(spec, x);
                    }
                }
            }
            assert_eq!(
                format!("{:?}", new.stats[t as usize]),
                format!("{old:?}"),
                "stats of tile {t}, {cfg:?}"
            );
        }
        assert_eq!(new.info[0], sites.snp_info, "SNP INFO, {cfg:?}");
        assert_eq!(new.info[1], sites.indel_info, "indel INFO, {cfg:?}");
        assert_eq!(
            new.lut.0,
            read(p.long_alleles_bin()),
            "long alleles, {cfg:?}"
        );
        let ends: Vec<u64> =
            bytemuck::pod_collect_to_vec::<u8, u64>(&read(p.long_allele_offsets_bin()))
                .into_iter()
                .skip(1)
                .collect();
        assert_eq!(new.lut.1, ends, "long allele offsets, {cfg:?}");
        new.chunks
    }

    fn del(n: i32) -> u32 {
        svar2_codec::encode_pure_del(-n)
    }

    /// Every listed case under one tile, block and band layout each.
    fn check_layouts(c: &Contig) {
        for fields in [Vec::new(), fields()] {
            for (tile_size, block_size, band_len) in
                [(100, 0, u32::MAX), (10, 2, 1), (4, 4, 2), (7, 2, 3)]
            {
                let mut cfg = Cfg::all(c);
                cfg.fields = fields.clone();
                cfg.tile_size = tile_size;
                if block_size > 0 {
                    cfg.block_size = block_size;
                }
                cfg.band_len = band_len;
                check(c, &cfg);
                // A reordered subset, one tile per run.
                cfg.sample_idx = (0..c.n_samples).rev().step_by(2).collect();
                cfg.run_len = 1;
                check(c, &cfg);
            }
        }
    }

    // -------------------------------------------------------- listed cases

    #[test]
    fn snps_only() {
        let mut c = Contig::new(3);
        c.vk_snp = vec![
            vec![(1, 0), (5, 2), (33, 1)],
            vec![(1, 0)],
            vec![],
            vec![(2, 3), (5, 2)],
            vec![(34, 0)],
            vec![(1, 1)],
        ];
        // Row 2 has no carrier: no site.
        c.dense_snp = vec![
            (3, 1, vec![0, 1, 2, 3, 4, 5]),
            (8, 0, vec![1, 4]),
            (9, 0, vec![]),
            (30, 2, vec![5]),
        ];
        check_layouts(&c);
    }

    #[test]
    fn indels_including_long_insertions() {
        let mut c = Contig::new(2);
        let (ins, long0, long1) = (indel_key(4), indel_key(6), indel_key(7));
        c.vk_indel = vec![
            vec![(2, ins), (8, long1), (20, del(3))],
            vec![(2, ins), (12, long0)],
            vec![(8, long1)],
            vec![(3, del(1)), (40, long0)],
        ];
        c.dense_indel = vec![(5, long0, vec![0, 2]), (20, del(9), vec![1, 2, 3])];
        c.vk_snp[0] = vec![(2, 1), (20, 3)];
        check_layouts(&c);
    }

    #[test]
    fn special_positions_of_both_classes() {
        let mut c = Contig::new(2);
        c.vk_snp = vec![
            // Equal keys (dup sites) and descending keys.
            vec![(5, 1), (5, 1), (9, 3), (9, 0)],
            vec![(5, 1)],
            vec![(9, 0), (9, 3)],
            vec![(5, 1), (5, 1), (5, 1)],
        ];
        c.vk_indel = vec![
            vec![(5, del(3)), (5, del(1))],
            vec![(5, del(1)), (5, del(3))],
            vec![(5, del(9)), (5, del(9))],
            vec![(9, indel_key(7)), (9, indel_key(6)), (9, indel_key(4))],
        ];
        // Dense rows out of key order, and a row without carriers that holds
        // back an equal key behind it.
        c.dense_snp = vec![(5, 1, vec![2]), (9, 3, vec![]), (9, 0, vec![1])];
        c.dense_indel = vec![
            (5, del(3), vec![3]),
            (5, del(1), vec![2, 3]),
            (9, indel_key(7), vec![]),
            (9, indel_key(4), vec![0]),
        ];
        check_layouts(&c);
    }

    #[test]
    fn dead_dense_row_and_short_lookup_make_positions_special() {
        let mut c = Contig::new(2);
        // A dead row holds back the equal key behind it: two records.
        c.dense_snp = vec![(5, 3, vec![]), (5, 1, vec![0])];
        c.vk_snp[2] = vec![(5, 1)];
        // Lookup keys whose alleles are short join the inline records.
        c.vk_indel[0] = vec![(9, indel_key(4))];
        c.vk_indel[1] = vec![(9, svar2_codec::encode_lookup(2))];
        c.vk_indel[3] = vec![(9, indel_key(6))];
        check_layouts(&c);
    }

    #[test]
    fn deletion_from_an_earlier_band_over_three_tiles() {
        let mut c = Contig::new(3);
        // At tile size 10 these start in tile 0 and reach tile 2 or 3.
        c.vk_indel[0] = vec![(8, del(25))];
        c.vk_indel[3] = vec![(8, del(25)), (9, del(25))];
        c.vk_indel[4] = vec![(9, del(1)), (9, del(1))];
        c.dense_indel = vec![(7, del(25), vec![1, 3, 5]), (9, del(25), vec![2, 3])];
        c.vk_snp[1] = vec![(21, 0)];
        check_layouts(&c);
        let mut cfg = Cfg::all(&c);
        cfg.tile_size = 10;
        cfg.band_len = 1;
        let chunks = check(&c, &cfg);
        assert!(chunks[0][..4].iter().all(Option::is_some));
    }

    #[test]
    fn format_of_a_sample_carrying_a_site_from_both_sources() {
        let mut c = Contig::new(2);
        // Sample 0: hap 0 from dense, hap 1 from var_key, and the reverse.
        c.vk_snp[1] = vec![(3, 2)];
        c.vk_snp[2] = vec![(3, 2)];
        c.dense_snp = vec![(3, 2, vec![0, 3])];
        c.vk_indel[1] = vec![(6, del(9))];
        c.dense_indel = vec![(6, del(9), vec![0])];
        for seed in 0..4 {
            c.seed = seed;
            check_layouts(&c);
        }
    }

    #[test]
    fn two_dense_rows_of_one_record() {
        // Equal adjacent rows make one record; hap 1 has both bits, hap 2 one.
        let mut c = Contig::new(2);
        c.dense_snp = vec![(5, 2, vec![1]), (5, 2, vec![1, 2])];
        c.dense_indel = vec![(8, del(9), vec![0, 3]), (8, del(9), vec![0])];
        for seed in 0..4 {
            c.seed = seed;
            check_layouts(&c);
        }
    }

    #[test]
    fn dense_and_var_key_hold_the_same_site() {
        let mut c = Contig::new(2);
        c.vk_snp = vec![vec![(3, 2)], vec![(3, 2)], vec![], vec![(3, 2)]];
        c.dense_snp = vec![(3, 2, vec![0, 1, 2])];
        c.vk_indel = vec![vec![(4, del(9))], vec![], vec![(4, indel_key(6))], vec![]];
        c.dense_indel = vec![(4, del(9), vec![0, 1]), (4, indel_key(6), vec![2, 3])];
        c.seed = 1;
        check_layouts(&c);
    }

    #[test]
    fn empty_block() {
        let mut c = Contig::new(3);
        c.vk_snp[0] = vec![(3, 2)];
        c.dense_snp = vec![(15, 1, vec![4])];
        let mut cfg = Cfg::all(&c);
        cfg.tile_size = 10;
        cfg.block_size = 2;
        let chunks = check(&c, &cfg);
        assert!(chunks[1].iter().all(Option::is_none));
        assert!(chunks[0][0].is_some() && chunks[2][1].is_some());
        // Nothing at all.
        let c = Contig::new(2);
        assert!(check(&c, &Cfg::all(&c))[0].iter().all(Option::is_none));
    }

    #[test]
    fn forced_codings_and_many_dense_rows() {
        // Over 64 dense rows, so a hap's row spans several words and ends at
        // the end of the mapping.
        let mut c = Contig::new(5);
        c.dense_snp = (0..203u32)
            .map(|i| {
                let haps = (0..10).filter(|h| (i * 7 + h) % (*h + 2) == 0);
                (i, i % 4, haps.map(|h| h as usize).collect())
            })
            .collect();
        c.vk_snp[9] = vec![(0, 0), (202, 3)];
        for coding in [
            None,
            Some(HapCoding::Legacy),
            Some(HapCoding::Dict { log2_s: 6 }),
            Some(HapCoding::Dict { log2_s: 8 }),
        ] {
            let mut cfg = Cfg::all(&c);
            cfg.tile_size = 256;
            cfg.coding = coding;
            check(&c, &cfg);
            cfg.tile_size = 70;
            cfg.block_size = 4;
            check(&c, &cfg);
        }
    }

    #[test]
    fn wide_tiles_extra_dups_and_wide_indel_rows() {
        let mut c = Contig::new(4);
        // At tile size 5000 the SNP codes span several summary words. Each
        // block sees only the later record of some positions: two dense rows
        // of one key make a `dup` 1 site whose `dup` 0 another block holds.
        c.dense_snp = vec![
            (10, 1, vec![0]),
            (10, 1, vec![2]),
            (1500, 2, vec![1]),
            (1500, 2, vec![6]),
            (3000, 0, vec![3, 7]),
            (4999, 3, vec![5]),
            (4999, 3, vec![4]),
            (7000, 1, vec![2]),
        ];
        c.vk_snp[6] = vec![(0, 0), (2100, 3), (4500, 1), (9999, 2)];
        // Over 64 dense indel rows.
        c.dense_indel = (0..150u32)
            .map(|i| {
                let haps = (0..8).filter(|h| (i * 5 + h) % (*h + 2) == 0);
                (i * 31, indel_key(i), haps.map(|h| h as usize).collect())
            })
            .collect();
        for block_size in [2, 4, 8] {
            for tile_size in [5000, 70_000] {
                let mut cfg = Cfg::all(&c);
                cfg.tile_size = tile_size;
                cfg.block_size = block_size;
                check(&c, &cfg);
                cfg.fields = fields();
                check(&c, &cfg);
            }
        }
    }

    // ----------------------------------------------------------- proptest

    fn contig_strategy() -> impl Strategy<Value = Contig> {
        (1usize..5, 1usize..6, any::<u64>(), any::<bool>()).prop_flat_map(
            |(n_samples, ploidy, seed, ordered)| {
                let n_haps = n_samples * ploidy;
                const POS: u32 = 40;
                // Sorted by position; in `ordered` stores also strictly by key.
                let column = move |snp: bool, max: usize| {
                    prop::collection::vec((0..POS, 0u32..10), 0..max).prop_map(move |mut c| {
                        for x in &mut c {
                            x.1 = if snp { x.1 % 4 } else { indel_key(x.1) };
                        }
                        if ordered {
                            c.sort_unstable();
                            c.dedup();
                        } else {
                            c.sort_by_key(|x| x.0);
                        }
                        c
                    })
                };
                // Now and then more rows than one 64-bit word holds.
                let rows = move |snp: bool| {
                    (
                        prop_oneof![9 => column(snp, 14), 1 => column(snp, 160)],
                        prop::collection::vec(prop::collection::vec(0..n_haps, 0..4), 160),
                    )
                        .prop_map(|(rows, haps)| {
                            rows.into_iter()
                                .zip(haps)
                                .map(|((p, k), h)| (p, k, h))
                                .collect::<Vec<_>>()
                        })
                };
                (
                    prop::collection::vec(column(true, 12), n_haps),
                    prop::collection::vec(column(false, 8), n_haps),
                    rows(true),
                    rows(false),
                )
                    .prop_map(move |(vk_snp, vk_indel, dense_snp, dense_indel)| {
                        Contig {
                            n_samples,
                            ploidy,
                            vk_snp,
                            vk_indel,
                            dense_snp,
                            dense_indel,
                            seed,
                        }
                    })
            },
        )
    }

    fn case_strategy() -> impl Strategy<Value = (Contig, Cfg)> {
        contig_strategy().prop_flat_map(|c| {
            let n = c.n_samples;
            let samples = Just((0..n).collect::<Vec<_>>())
                .prop_shuffle()
                .prop_flat_map(move |v| (1..=n).prop_map(move |k| v[..k].to_vec()));
            let regions = prop_oneof![
                Just(Vec::new()),
                prop::collection::btree_set(0u32..45, 2..8).prop_map(|s| {
                    let v: Vec<u32> = s.into_iter().collect();
                    v.as_chunks::<2>().0.iter().map(|&[a, b]| (a, b)).collect()
                }),
            ];
            let layout = (
                prop::sample::select(vec![4u32, 7, 13, 64]),
                1u32..5,
                prop::sample::select(vec![1u32, 2, 3, u32::MAX]),
                prop::sample::select(vec![1u32, 2, u32::MAX]),
                prop::sample::select(vec![0usize, 0, 0, 1, 2]),
                any::<bool>(),
            );
            // Sometimes the whole contig straddles 2^31.
            let shift = prop_oneof![4 => Just(0u32), 1 => Just((1u32 << 31) - 20)];
            (Just(c), samples, regions, layout, shift).prop_map(
                |(
                    mut c,
                    sample_idx,
                    mut regions,
                    (mut tile_size, block, band_len, run_len, coding, f),
                    shift,
                )| {
                    if shift > 0 {
                        c.shift(shift);
                        for r in &mut regions {
                            *r = (r.0 + shift, r.1 + shift);
                        }
                        // The test walks every tile from the first call.
                        tile_size = 1 << 20;
                    }
                    let coding = match coding {
                        1 => Some(HapCoding::Legacy),
                        2 if !f => Some(HapCoding::Dict { log2_s: 6 }),
                        _ => None,
                    };
                    let cfg = Cfg {
                        sample_idx,
                        regions,
                        fields: if f { fields() } else { Vec::new() },
                        tile_size,
                        block_size: block * c.ploidy as u32,
                        band_len,
                        run_len,
                        coding,
                    };
                    (c, cfg)
                },
            )
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(512))]

        #[test]
        fn every_chunk_equals_the_old_path((c, cfg) in case_strategy()) {
            check(&c, &cfg);
        }
    }

    // ------------------------------------------------------------- timing

    /// Time `encode_run` on every `STRIDE`-th block of contig 22 of `STORE`
    /// (1024-hap blocks, 1 Mb tiles) on `THREADS` threads, and compare with
    /// the old writer's chunks in the SVAR3 store `BASE` if given.
    #[test]
    #[ignore]
    fn time_encode_run() {
        use crate::svar3::direct::columns::gather_block;
        use rayon::prelude::*;
        use std::time::Instant;

        let env = |k: &str| std::env::var(k).ok();
        let store = env("STORE").expect("STORE");
        let threads: usize = env("THREADS").map_or(1, |x| x.parse().unwrap());
        let meta: serde_json::Value =
            serde_json::from_slice(&fs::read(format!("{store}/meta.json")).unwrap()).unwrap();
        let ns = meta["samples"].as_array().unwrap().len();
        let all: Vec<usize> = (0..ns).collect();
        let src = DirectSrc::open(&store, "22", ns, 2, &all, &[], Vec::new()).unwrap();
        let nh = 2 * ns as u32;
        let stride: usize = env("STRIDE").map_or(1, |x| x.parse().unwrap());
        let ids: Vec<u32> = (0..nh.div_ceil(1024)).step_by(stride).collect();
        let last = [&src.reader.vk_snp, &src.reader.vk_indel]
            .iter()
            .flat_map(|v| v.positions().iter().step_by(997))
            .max()
            .copied()
            .unwrap_or(0);
        let n_tiles = last / 1_000_000 + 1;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut cur = Cursors::new(&src);
        let mut carried = Vec::new();
        let mut lut = LutState::default();
        let mut carry: Vec<Vec<CarryDel>> = vec![Vec::new(); ids.len()];
        let base = env("BASE").map(|b| {
            let p = Paths3::new(Path::new(&b), "22");
            (
                fs::read(p.chunk_offset_bin()).unwrap(),
                fs::read(p.chunk_len_bin()).unwrap(),
                fs::read(p.chunks_bin()).unwrap(),
                fs::read(p.block_ntiles_bin()).unwrap(),
            )
        });
        let opt = AsmOpts {
            checksum: true,
            ilen_prefix: true,
            coding: None,
        };
        for tile in 0..n_tiles {
            let band = Band {
                first_tile: tile,
                n_tiles: 1,
                tile_size: 1_000_000,
            };
            let calls: Vec<BlockCalls> = ids
                .iter()
                .map(|&b| {
                    let (lo, hi) = (b * 1024, ((b + 1) * 1024).min(nh));
                    let r = lo as usize..hi as usize;
                    gather_block(
                        &src,
                        band,
                        lo,
                        hi,
                        &mut cur.snp[r.clone()],
                        &mut cur.indel[r],
                        false,
                    )
                })
                .collect();
            let atoms = resolve_band(&src, band, &calls, &mut carried, &mut lut, false);
            let wall = Instant::now();
            let got: Vec<(f64, f64, TileOut, usize)> = pool.install(|| {
                calls
                    .par_iter()
                    .zip(&carry)
                    .map_init(AsmScratch::default, |s, (calls, carry)| {
                        let at = Instant::now();
                        let mut out = encode_run(&src, &atoms, calls, carry, 0..1, &opt, s);
                        let total = at.elapsed().as_secs_f64();
                        // The codec alone, on the arrays left in the scratch.
                        let at = Instant::now();
                        if out[0].chunk.is_some() {
                            let again = encode_calls(
                                &s.snp_sites,
                                &s.indel_sites,
                                calls.hi - calls.lo,
                                2,
                                &s.car,
                                &s.mis,
                                &[],
                                &s.counts,
                                None,
                                &mut s.enc,
                            )
                            .unwrap();
                            std::hint::black_box(crc32fast::hash(&again.0));
                        }
                        let codec = at.elapsed().as_secs_f64();
                        (total, codec, out.remove(0), s.car.site.len())
                    })
                    .collect()
            });
            let wall = wall.elapsed().as_secs_f64();
            for (carry, calls) in carry.iter_mut().zip(&calls) {
                *carry = carry_out(&src, &atoms, calls, carry);
            }
            let n = got.len() as f64;
            let mut same = 0;
            if let Some((off, len, chunks, ntiles)) = &base {
                let u32_at = |v: &[u8], i: usize| {
                    u32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap()) as usize
                };
                for (&b, g) in ids.iter().zip(&got) {
                    let b = b as usize;
                    let row: usize = (0..b).map(|b| u32_at(ntiles, b)).sum();
                    let old = (tile < u32_at(ntiles, b) as u32).then(|| {
                        let i = row + tile as usize;
                        let o = u64::from_le_bytes(off[8 * i..8 * i + 8].try_into().unwrap());
                        &chunks[o as usize..o as usize + u32_at(len, i)]
                    });
                    let new = g.2.chunk.as_ref().map(|c| c.0.as_slice());
                    same += usize::from(new.unwrap_or(&[]) == old.unwrap_or(&[]));
                }
                assert_eq!(same, got.len(), "chunks differ from BASE");
            }
            println!(
                "tile {tile} threads {threads} blocks {} ms/chunk {:.2} (codec again {:.2}) \
                 wall {wall:.2}s dict {} calls/chunk {} KB/chunk {} identical {same}",
                got.len(),
                got.iter().map(|g| g.0).sum::<f64>() / n * 1e3,
                got.iter().map(|g| g.1).sum::<f64>() / n * 1e3,
                got.iter().filter(|g| g.2.uses_dict).count(),
                got.iter().map(|g| g.3).sum::<usize>() / got.len(),
                got.iter()
                    .map(|g| g.2.chunk.as_ref().map_or(0, |c| c.0.len()))
                    .sum::<usize>()
                    / got.len()
                    / 1000,
            );
        }
    }
}
