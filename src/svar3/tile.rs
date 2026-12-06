//! Tiler: turns one contig's ordered `DenseChunk` stream into complete genomic
//! tiles of sites, builds the callset site list, and copies deletions that
//! cross tile boundaries into later tiles as continuation rows (spec §5.2,
//! §5.6; globals decisions 7, 9, 12).
//!
//! - An atom with zero carriers in the callset is dropped, even if some
//!   haplotypes are missing at it (spec §5.2). It is never classified, so it
//!   never spills a long allele into the LUT.
//! - Tile `k` covers `[k*T, (k+1)*T)`. Only non-empty tiles are emitted, in
//!   increasing `index` order; a gap in `index` means the tile has no rows.
//! - A deletion at `pos` with `del_len` spans `[pos, pos + 1 + del_len)`
//!   (decision 9). Its last tile is `(pos + del_len) / T`. It is emitted in
//!   its own tile and as a continuation row (`pos` = tile start,
//!   `cont_start = Some(pos - tile_start)`, same key / `del_len`, same
//!   `Arc<HapSet>`s) in every later tile it reaches.
//! - Tile `k` is complete once the stream reaches `(k+1)*T`: every original
//!   row of tile `k` has then been seen, and every deletion reaching tile `k`
//!   started earlier, so its continuation rows are known too.
//! - A tile's originals join the callset site list when it is built, after
//!   sorting by (class, pos, key); tiles are built in order, so each class's
//!   callset list is globally sorted by (pos, key). Chunks store no row into
//!   it: readers find a site's row by binary search on (pos, key).
//!
//! - Fields (spec §5.4, §5.7): each site carries its staged INFO values
//!   (raw 4-byte bits, one per INFO field) and its carrier samples' staged
//!   FORMAT values (shared `Arc<SiteFormat>`, so continuation rows reuse
//!   the original's values). INFO rows land in [`CallsetSites`] parallel to
//!   the class site lists. FORMAT comes from `format_staged` (dense sources)
//!   or, for a carrier-bearing chunk (`from_vcf_list`'s merge), from
//!   `format_by_carrier`; the latter needs [`Tiler::with_format_specs`].
//!
//! Memory: no per-tile dense `n_sites x n_haps` grid is built. Each site's
//! `HapSet`s are cut straight from its `DenseChunk` row (decision 7).

use std::collections::HashMap;
use std::sync::Arc;

use crate::field::FieldSpec;
use crate::nrvk::LongAlleleTableWriter;
use crate::record_source::{FormatVals, resolve_format};
use crate::rvk::{VarKey, classify_variant};
use crate::svar3::chunk::Class;
use crate::types::{BitGrid3, DenseChunk, StagedColumn};

/// A set of haplotype ids over the callset's haplotypes
/// (`hap = sample * ploidy + p`, the `DenseChunk` column order), held as
/// whichever representation is smaller (decision 7): `List` costs `4 * count`
/// bytes, `Bits` costs `ceil(n_haps / 64) * 8`. Ties go to `List`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HapSet {
    /// Strictly ascending hap ids.
    List(Vec<u32>),
    /// LSB-first bitset over `n_haps` haps; bits past `n_haps` are zero.
    Bits(Vec<u64>),
}

/// Read `len` (1..=64) bits starting at bit `start` of `words`, LSB-first.
#[inline]
fn read_bits(words: &[u64], start: usize, len: usize) -> u64 {
    debug_assert!((1..=64).contains(&len));
    let w = start >> 6;
    let b = start & 63;
    let mut x = words[w] >> b;
    if b != 0 && b + len > 64 {
        x |= words[w + 1] << (64 - b);
    }
    if len == 64 {
        x
    } else {
        x & ((1u64 << len) - 1)
    }
}

impl HapSet {
    /// The set of haps whose bit is set in variant `v`'s `(S, P)` plane.
    pub fn from_bits(row: &BitGrid3, v: usize) -> Self {
        let (_, s, p) = row.shape;
        let n = s * p;
        let start = v * n;
        let n_words = n.div_ceil(64);
        let mut words = Vec::with_capacity(n_words);
        let mut count = 0usize;
        for i in 0..n_words {
            let len = (n - i * 64).min(64);
            let w = read_bits(&row.words, start + i * 64, len);
            count += w.count_ones() as usize;
            words.push(w);
        }
        if 4 * count <= n_words * 8 {
            let mut ids = Vec::with_capacity(count);
            for (i, &w) in words.iter().enumerate() {
                let mut x = w;
                while x != 0 {
                    ids.push((i * 64) as u32 + x.trailing_zeros());
                    x &= x - 1;
                }
            }
            HapSet::List(ids)
        } else {
            HapSet::Bits(words)
        }
    }

    /// The ids in `[lo, hi)`, ascending, rebased so `lo` becomes 0.
    pub fn slice(&self, lo: u32, hi: u32) -> Vec<u32> {
        if hi <= lo {
            return Vec::new();
        }
        match self {
            HapSet::List(ids) => {
                let a = ids.partition_point(|&h| h < lo);
                let b = ids.partition_point(|&h| h < hi);
                ids[a..b].iter().map(|&h| h - lo).collect()
            }
            HapSet::Bits(words) => {
                let mut out = Vec::new();
                let first = (lo >> 6) as usize;
                let end = words.len().min(((hi - 1) >> 6) as usize + 1);
                for (wi, &w) in words.iter().enumerate().take(end).skip(first) {
                    let base = (wi as u32) << 6;
                    let mut x = w;
                    if base < lo {
                        x &= u64::MAX << (lo - base);
                    }
                    if hi - base < 64 {
                        x &= (1u64 << (hi - base)) - 1;
                    }
                    while x != 0 {
                        out.push(base + x.trailing_zeros() - lo);
                        x &= x - 1;
                    }
                }
                out
            }
        }
    }

    /// The set of strictly ascending `ids` over `n_haps` haps, in the
    /// smaller representation (as [`Self::from_bits`]).
    pub fn from_sorted(ids: Vec<u32>, n_haps: u32) -> Self {
        debug_assert!(ids.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(ids.last().is_none_or(|&h| h < n_haps));
        let n_words = (n_haps as usize).div_ceil(64);
        if 4 * ids.len() <= n_words * 8 {
            return HapSet::List(ids);
        }
        let mut words = vec![0u64; n_words];
        for h in ids {
            words[(h >> 6) as usize] |= 1 << (h & 63);
        }
        HapSet::Bits(words)
    }

    pub fn is_empty(&self) -> bool {
        match self {
            HapSet::List(ids) => ids.is_empty(),
            HapSet::Bits(words) => words.iter().all(|&w| w == 0),
        }
    }
}

/// One row of a tile: an original site, or a continuation row of a deletion
/// that started in an earlier tile.
#[derive(Debug, Clone)]
pub struct TileSite {
    /// Absolute position; the tile start for continuation rows.
    pub pos: u32,
    pub class: Class,
    /// SNP: 2-bit code; indel: svar2 u32 key.
    pub key: u32,
    /// Deleted reference bases (`svar2_codec::deletion_len`); 0 for SNPs and
    /// insertions. Continuation rows keep the original's value.
    pub del_len: u32,
    /// ALT minus REF length as `decode` reports it: 0 for SNPs, > 0 for
    /// insertions, < 0 for deletions. Continuation rows keep the original's
    /// value.
    pub ilen: i32,
    /// `Some(original pos - tile start)` (negative) iff a continuation row.
    pub cont_start: Option<i32>,
    pub carriers: Arc<HapSet>,
    pub missing: Arc<HapSet>,
    /// Staged INFO values (raw bits of the staged i32/f32), one per INFO
    /// field. Empty on continuation rows (INFO lives in the callset list).
    pub info: Vec<u32>,
    /// FORMAT values of the carrier samples; shared with continuation rows.
    pub format: Arc<SiteFormat>,
    /// Ordinal among the earlier callset-list rows of the class with the
    /// same `(pos, key)` (duplicate atoms; 0 otherwise). Set by the tile
    /// build; continuation rows keep the original's.
    pub dup: u32,
}

/// One site's staged FORMAT values for its carrier samples.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SiteFormat {
    /// Sorted sample indices with at least one carrier haplotype.
    pub samples: Vec<u32>,
    /// Per FORMAT field: staged bits, parallel to `samples`.
    pub vals: Vec<Vec<u32>>,
}

impl SiteFormat {
    /// Staged value of field `f` for `sample`. Panics if `sample` carries
    /// nothing here.
    pub fn get(&self, f: usize, sample: u32) -> u32 {
        let i = self
            .samples
            .binary_search(&sample)
            .expect("FORMAT value requested for a non-carrier sample");
        self.vals[f][i]
    }
}

/// Raw bits of element `i` of a staged column.
#[inline]
fn staged_bits(c: &StagedColumn, i: usize) -> u32 {
    match c {
        StagedColumn::Int(v) => v[i] as u32,
        StagedColumn::Float(v) => v[i].to_bits(),
    }
}

/// One complete tile. `sites` is sorted by (class, pos, key), SNP before
/// indel, except that continuation rows (pos = tile start) lead the indel
/// rows, ahead of any original indel at the tile start.
#[derive(Debug, Clone)]
pub struct Tile {
    pub index: u32,
    pub sites: Vec<TileSite>,
}

/// The callset site list (spec §5.2, decision 12): every kept atom, per
/// class, sorted by (pos, key).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CallsetSites {
    pub snp_pos: Vec<u32>,
    pub snp_key: Vec<u32>,
    pub indel_pos: Vec<u32>,
    pub indel_key: Vec<u32>,
    /// Per INFO field: staged bits per SNP row (parallel to `snp_pos`).
    pub snp_info: Vec<Vec<u32>>,
    /// Per INFO field: staged bits per indel row (parallel to `indel_pos`).
    pub indel_info: Vec<Vec<u32>>,
}

/// A deletion whose continuation rows are still owed to later tiles.
struct PendingDel {
    pos: u32,
    key: u32,
    del_len: u32,
    ilen: i32,
    last_tile: u64,
    carriers: Arc<HapSet>,
    missing: Arc<HapSet>,
    format: Arc<SiteFormat>,
    dup: u32,
}

/// Long insertions already in a contig's LUT: position -> `(ALT bytes, LUT row)`.
pub type LutKnown = HashMap<u32, Vec<(Vec<u8>, u32)>>;

pub struct Tiler {
    tile_size: u32,
    n_haps: u32,
    bank: LongAlleleTableWriter,
    /// Tile currently collecting original rows; `None` before the first atom.
    cur: Option<u64>,
    /// Original rows of tile `cur`.
    open: Vec<TileSite>,
    /// Deletions reaching past the last built tile.
    pending: Vec<PendingDel>,
    last_pos: u32,
    sites: CallsetSites,
    /// Staged INFO / FORMAT columns every `DenseChunk` must carry.
    n_info: usize,
    n_format: usize,
    /// FORMAT `FieldSpec`s, in staged-column order; needed only to stage
    /// carrier-sparse FORMAT (`DenseChunk::format_by_carrier`).
    format_specs: Vec<FieldSpec>,
    /// Long insertions already in the contig's LUT (an append, spec §5.2):
    /// by position, `(ALT bytes, LUT row)`. A matching atom reuses the row's
    /// key instead of spilling a new one, so a site listed by two callsets
    /// has one key.
    lut_known: LutKnown,
    /// The source records no missingness (SVAR1/SVAR2, `missingness =
    /// "unknown"`): chunks carry no missing grid and every site's missing
    /// set is empty.
    missing_unknown: bool,
}

#[inline]
fn class_rank(c: Class) -> u8 {
    match c {
        Class::Snp => 0,
        Class::Indel => 1,
    }
}

impl Tiler {
    pub fn new(tile_size: u32, n_haps: u32, bank: LongAlleleTableWriter) -> Self {
        assert!(tile_size > 0, "tile_size must be positive");
        Self {
            tile_size,
            n_haps,
            bank,
            cur: None,
            open: Vec::new(),
            pending: Vec::new(),
            last_pos: 0,
            sites: CallsetSites::default(),
            n_info: 0,
            n_format: 0,
            format_specs: Vec::new(),
            lut_known: HashMap::new(),
            missing_unknown: false,
        }
    }

    /// The source records no missingness (`missingness = "unknown"`, SVAR1
    /// and SVAR2 conversion): chunks need not carry `DenseChunk::missing`
    /// (the assembler runs with `track_missing = false`) and no site gets a
    /// missing haplotype.
    pub fn with_missing_unknown(mut self) -> Self {
        self.missing_unknown = true;
        self
    }

    /// Reuse these long-insertion LUT rows (position -> `(ALT, row)`) for
    /// matching atoms instead of spilling them again (append dedupe).
    pub fn with_lut_known(mut self, known: LutKnown) -> Self {
        self.lut_known = known;
        self
    }

    /// Expect `n_info` INFO and `n_format` FORMAT staged columns in every
    /// `DenseChunk` (the reader's requested fields, per category).
    pub fn with_fields(mut self, n_info: usize, n_format: usize) -> Self {
        self.n_info = n_info;
        self.n_format = n_format;
        self.sites.snp_info = vec![Vec::new(); n_info];
        self.sites.indel_info = vec![Vec::new(); n_info];
        self
    }

    /// The FORMAT `FieldSpec`s (one per FORMAT column, in order), so FORMAT
    /// of carrier-bearing chunks (`format_by_carrier`) can be staged. Sets
    /// `n_format` to `specs.len()`.
    pub fn with_format_specs(mut self, specs: Vec<FieldSpec>) -> Self {
        self.n_format = specs.len();
        self.format_specs = specs;
        self
    }

    /// Push one chunk; returns every tile that is now complete.
    ///
    /// Unless built [`with_missing_unknown`](Self::with_missing_unknown), the
    /// chunk must come from an assembler run with `track_missing = true`:
    /// `chunk.missing` must have the same shape as `chunk.genos` (asserted).
    /// Positions must be non-decreasing across the whole stream (asserted).
    pub fn push(&mut self, chunk: &DenseChunk) -> Vec<Tile> {
        let (nv, s, p) = chunk.genos.shape;
        if !self.missing_unknown {
            assert_eq!(
                chunk.missing.shape, chunk.genos.shape,
                "Tiler needs DenseChunk::missing: run the assembler with track_missing=true"
            );
        }
        assert_eq!(
            (s * p) as u64,
            self.n_haps as u64,
            "DenseChunk columns != Tiler n_haps"
        );
        assert_eq!(
            chunk.info_staged.len(),
            self.n_info,
            "INFO columns != Tiler n_info"
        );
        // A carrier-bearing chunk (the k-way merge) stages no FORMAT columns;
        // its values ride `format_by_carrier`, one entry per variant.
        let by_carrier = match chunk.format_by_carrier.as_deref() {
            Some(fbc) if self.n_format > 0 => {
                assert_eq!(
                    self.format_specs.len(),
                    self.n_format,
                    "carrier-sparse FORMAT needs Tiler::with_format_specs"
                );
                assert_eq!(fbc.len(), nv, "format_by_carrier rows != variants");
                Some(fbc)
            }
            _ => {
                assert_eq!(
                    chunk.format_staged.len(),
                    self.n_format,
                    "FORMAT columns != Tiler n_format"
                );
                None
            }
        };
        let mut out = Vec::new();
        for v in 0..nv {
            let pos = chunk.pos[v];
            assert!(
                pos >= self.last_pos,
                "DenseChunk stream not position-sorted: {pos} after {}",
                self.last_pos
            );
            self.last_pos = pos;
            let k = (pos / self.tile_size) as u64;
            match self.cur {
                Some(c) if c == k => {}
                Some(_) => self.advance(k, &mut out),
                None => self.cur = Some(k),
            }

            let carriers = HapSet::from_bits(&chunk.genos, v);
            if carriers.is_empty() {
                continue;
            }
            let missing = if self.missing_unknown {
                HapSet::List(Vec::new())
            } else {
                HapSet::from_bits(&chunk.missing, v)
            };
            let alt = &chunk.alt[chunk.alt_offsets[v] as usize..chunk.alt_offsets[v + 1] as usize];
            let known = (chunk.ilens[v] > 0 && alt.len() > svar2_codec::MAX_INLINE_ALT_LEN)
                .then(|| self.lut_known.get(&pos))
                .flatten()
                .and_then(|rows| rows.iter().find(|(a, _)| a == alt).map(|&(_, r)| r));
            let (class, key, del_len) = match known {
                Some(row) => (Class::Indel, svar2_codec::encode_lookup(row), 0),
                None => match classify_variant(chunk.ilens[v], alt, &mut self.bank) {
                    VarKey::Snp(c) => (Class::Snp, c as u32, 0),
                    VarKey::Indel(key) => (Class::Indel, key, svar2_codec::deletion_len(key)),
                },
            };
            // `decode`'s rule (reader.rs): a pure DEL's length rides its key,
            // every other ALT (inline or LUT) is the atom's ALT bytes.
            let ilen = match class {
                Class::Snp => 0,
                Class::Indel if key & 1 == 0 && (key as i32) < 0 => (key as i32) >> 1,
                Class::Indel => alt.len() as i32 - 1,
            };
            let info = chunk
                .info_staged
                .iter()
                .map(|c| staged_bits(c, v))
                .collect();
            let format = if self.n_format == 0 {
                SiteFormat::default()
            } else {
                let p = p as u32;
                let mut samples: Vec<u32> = carriers.slice(0, self.n_haps);
                for h in &mut samples {
                    *h /= p;
                }
                samples.dedup();
                let vals = match by_carrier {
                    Some(fbc) => {
                        let fv = &*fbc[v];
                        // A carrier-bearing atom's values are resolved per
                        // carrier already; `Dense` would need the atom's
                        // source ALT index, which the chunk does not keep.
                        assert!(
                            matches!(fv, FormatVals::ByCarrier(_)),
                            "format_by_carrier must hold ByCarrier values"
                        );
                        self.format_specs
                            .iter()
                            .enumerate()
                            .map(|(j, spec)| {
                                samples
                                    .iter()
                                    .map(|&smp| {
                                        spec.staged_bits(resolve_format(
                                            fv,
                                            spec,
                                            0,
                                            smp as usize,
                                            j,
                                        ))
                                    })
                                    .collect()
                            })
                            .collect()
                    }
                    None => chunk
                        .format_staged
                        .iter()
                        .map(|c| {
                            samples
                                .iter()
                                .map(|&smp| staged_bits(c, v * s + smp as usize))
                                .collect()
                        })
                        .collect(),
                };
                SiteFormat { samples, vals }
            };
            self.open.push(TileSite {
                pos,
                class,
                key,
                del_len,
                ilen,
                cont_start: None,
                carriers: Arc::new(carriers),
                missing: Arc::new(missing),
                info,
                format: Arc::new(format),
                dup: 0,
            });
        }
        out
    }

    /// Push one site whose `key` is already valid in the contig's LUT
    /// (`write_view`, which copies the source LUT): no classification, no
    /// LUT spill, and the site is kept even with no carrier (a view keeps
    /// every site its callset lists, spec §5.2). Positions must be
    /// non-decreasing across the stream (asserted); duplicate atoms are
    /// numbered (`dup`) in push order. Build the Tiler with no INFO
    /// columns. Returns every tile that is now complete.
    #[allow(clippy::too_many_arguments)]
    pub fn push_keyed(
        &mut self,
        pos: u32,
        class: Class,
        key: u32,
        ilen: i32,
        carriers: HapSet,
        missing: HapSet,
        format: SiteFormat,
    ) -> Vec<Tile> {
        assert_eq!(self.n_info, 0, "push_keyed takes no INFO columns");
        assert!(
            pos >= self.last_pos,
            "keyed stream not position-sorted: {pos} after {}",
            self.last_pos
        );
        self.last_pos = pos;
        let mut out = Vec::new();
        let k = (pos / self.tile_size) as u64;
        match self.cur {
            Some(c) if c == k => {}
            Some(_) => self.advance(k, &mut out),
            None => self.cur = Some(k),
        }
        let del_len = match class {
            Class::Snp => 0,
            Class::Indel => svar2_codec::deletion_len(key),
        };
        let missing = if self.missing_unknown {
            HapSet::List(Vec::new())
        } else {
            missing
        };
        self.open.push(TileSite {
            pos,
            class,
            key,
            del_len,
            ilen,
            cont_start: None,
            carriers: Arc::new(carriers),
            missing: Arc::new(missing),
            info: Vec::new(),
            format: Arc::new(format),
            dup: 0,
        });
        out
    }

    /// Flush every remaining tile (the open one and any continuation-only
    /// tiles after it). Returns them, the callset site list, and the
    /// long-allele LUT offsets from the bank.
    pub fn finish(mut self) -> (Vec<Tile>, CallsetSites, Vec<u64>) {
        let mut out = Vec::new();
        if self.cur.is_some() {
            self.advance(u64::MAX, &mut out);
        }
        debug_assert!(self.pending.is_empty());
        (out, self.sites, self.bank.finalize())
    }

    /// Close tile `cur` and every continuation-only tile before `next`, then
    /// make `next` the open tile.
    fn advance(&mut self, next: u64, out: &mut Vec<Tile>) {
        let cur = self.cur.expect("advance with no open tile");
        debug_assert!(next > cur);
        let originals = std::mem::take(&mut self.open);
        if let Some(t) = self.build(cur, originals) {
            out.push(t);
        }
        // After `build(t)`, every pending deletion reaches t+1, so each tile
        // up to the last pending one is non-empty.
        let mut t = cur + 1;
        while t < next && !self.pending.is_empty() {
            if let Some(tile) = self.build(t, Vec::new()) {
                out.push(tile);
            }
            t += 1;
        }
        self.cur = Some(next);
    }

    /// Build tile `t` from its originals plus continuation rows of pending
    /// deletions, add its originals to the callset site list, and update
    /// the pending set.
    fn build(&mut self, t: u64, mut originals: Vec<TileSite>) -> Option<Tile> {
        let ts = self.tile_size as u64;
        let tile_start = t * ts;

        // Stable: duplicate atoms keep stream order, which `dup` numbers.
        originals.sort_by_key(|s| (class_rank(s.class), s.pos, s.key));
        for i in 1..originals.len() {
            let (a, b) = (&originals[i - 1], &originals[i]);
            if (a.class, a.pos, a.key) == (b.class, b.pos, b.key) {
                originals[i].dup = originals[i - 1].dup + 1;
            }
        }
        for s in &originals {
            let cs = &mut self.sites;
            let (pos_list, key_list, info) = match s.class {
                Class::Snp => (&mut cs.snp_pos, &mut cs.snp_key, &mut cs.snp_info),
                Class::Indel => (&mut cs.indel_pos, &mut cs.indel_key, &mut cs.indel_info),
            };
            assert!(
                u32::try_from(pos_list.len()).is_ok(),
                "callset site list exceeds u32 rows"
            );
            pos_list.push(s.pos);
            key_list.push(s.key);
            for (col, &x) in info.iter_mut().zip(&s.info) {
                col.push(x);
            }
        }

        let mut sites: Vec<TileSite> = Vec::with_capacity(originals.len() + self.pending.len());
        if !self.pending.is_empty() {
            let cont_pos =
                u32::try_from(tile_start).expect("continuation tile start exceeds u32 positions");
            for d in &self.pending {
                debug_assert!(d.last_tile >= t && (d.pos as u64) < tile_start);
                let off = d.pos as i64 - tile_start as i64;
                sites.push(TileSite {
                    pos: cont_pos,
                    class: Class::Indel,
                    key: d.key,
                    del_len: d.del_len,
                    ilen: d.ilen,
                    cont_start: Some(i32::try_from(off).expect("cont_start overflows i32")),
                    carriers: Arc::clone(&d.carriers),
                    missing: Arc::clone(&d.missing),
                    info: Vec::new(),
                    format: Arc::clone(&d.format),
                    dup: d.dup,
                });
            }
        }

        // Deletions from this tile that reach later tiles.
        for s in &originals {
            if s.del_len > 0 {
                let last_tile = (s.pos as u64 + s.del_len as u64) / ts;
                if last_tile > t {
                    self.pending.push(PendingDel {
                        pos: s.pos,
                        key: s.key,
                        del_len: s.del_len,
                        ilen: s.ilen,
                        last_tile,
                        carriers: Arc::clone(&s.carriers),
                        missing: Arc::clone(&s.missing),
                        format: Arc::clone(&s.format),
                        dup: s.dup,
                    });
                }
            }
        }
        self.pending.retain(|d| d.last_tile > t);

        sites.extend(originals);
        if sites.is_empty() {
            return None;
        }
        // Continuation rows (pos = tile start, the minimum) lead their class,
        // as the chunk codec requires.
        sites.sort_by_key(|s| (class_rank(s.class), s.cont_start.is_none(), s.pos, s.key));
        Some(Tile {
            index: u32::try_from(t).expect("tile index exceeds u32"),
            sites,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row of `s`'s original in its class's callset list: the first row
    /// with its (pos, key), plus its `dup` ordinal.
    fn cs_row(cs: &CallsetSites, s: &TileSite) -> Option<u32> {
        let (p, k) = match s.class {
            Class::Snp => (&cs.snp_pos, &cs.snp_key),
            Class::Indel => (&cs.indel_pos, &cs.indel_key),
        };
        let pos = (s.pos as i64 + s.cont_start.unwrap_or(0) as i64) as u32;
        let r = (0..p.len()).find(|&r| (p[r], k[r]) == (pos, s.key))? + s.dup as usize;
        (r < p.len() && (p[r], k[r]) == (pos, s.key)).then_some(r as u32)
    }
    use crate::rvk::{VarKey, classify_variant};
    use crossbeam_channel::{Receiver, unbounded};
    use proptest::prelude::*;

    /// One input atom: (pos, ilen, alt, carrier haps, missing haps).
    type Atom<'a> = (u32, i32, &'a [u8], Vec<usize>, Vec<usize>);
    type OwnedAtom = (u32, i32, Vec<u8>, Vec<usize>, Vec<usize>);

    fn bank() -> (LongAlleleTableWriter, Receiver<Vec<u8>>) {
        let (tx, rx) = unbounded();
        (LongAlleleTableWriter::new(tx, 1 << 20), rx)
    }

    fn chunk(atoms: &[Atom], n_samples: usize, ploidy: usize) -> DenseChunk {
        let v = atoms.len();
        let cols = n_samples * ploidy;
        let mut genos = BitGrid3::zeros(v, n_samples, ploidy);
        let mut missing = BitGrid3::zeros(v, n_samples, ploidy);
        let mut alt = Vec::new();
        let mut alt_offsets = vec![0u32];
        for (i, (_, _, a, c, m)) in atoms.iter().enumerate() {
            for &h in c {
                genos.or_bit(i * cols + h, true);
            }
            for &h in m {
                missing.or_bit(i * cols + h, true);
            }
            alt.extend_from_slice(a);
            alt_offsets.push(alt.len() as u32);
        }
        DenseChunk {
            chunk_id: 0,
            pos: atoms.iter().map(|a| a.0).collect(),
            global_idx: vec![-1; v],
            ilens: atoms.iter().map(|a| a.1).collect(),
            alt,
            alt_offsets,
            genos,
            missing,
            info_staged: Vec::new(),
            format_staged: Vec::new(),
            carriers: None,
            format_by_carrier: None,
        }
    }

    fn all_sites(tiles: &[Tile]) -> Vec<&TileSite> {
        tiles.iter().flat_map(|t| t.sites.iter()).collect()
    }

    fn indices(tiles: &[Tile]) -> Vec<u32> {
        tiles.iter().map(|t| t.index).collect()
    }

    #[test]
    fn drops_zero_carrier_atom_with_missing() {
        let (b, _rx) = bank();
        let mut t = Tiler::new(100, 4, b);
        let mut tiles = t.push(&chunk(
            &[
                (10, 0, b"C", vec![], vec![0]),
                (20, 0, b"G", vec![1], vec![]),
            ],
            2,
            2,
        ));
        let (rest, cs, _) = t.finish();
        tiles.extend(rest);
        let sites = all_sites(&tiles);
        assert_eq!(sites.len(), 1);
        assert_eq!(sites[0].pos, 20);
        assert_eq!(*sites[0].carriers, HapSet::List(vec![1]));
        assert!(sites[0].missing.is_empty());
        assert_eq!(cs.snp_pos, vec![20]);
        assert!(cs.indel_pos.is_empty());
    }

    #[test]
    fn deletion_copied_into_later_tiles() {
        let (b, _rx) = bank();
        let mut t = Tiler::new(100, 4, b);
        // Chunk 1 reaches tile 1, so tile 0 is complete.
        let out = t.push(&chunk(
            &[
                (5, 0, b"C", vec![0], vec![]),
                (150, -260, b"A", vec![1, 2], vec![3]),
            ],
            2,
            2,
        ));
        assert_eq!(indices(&out), vec![0]);
        // Chunk 2 reaches tile 4: tiles 1..=3 are complete, 4 is still open.
        let out2 = t.push(&chunk(&[(420, 0, b"T", vec![0], vec![])], 2, 2));
        assert_eq!(indices(&out2), vec![1, 2, 3]);
        let (rest, cs, _) = t.finish();
        assert_eq!(indices(&rest), vec![4]);

        let tiles: Vec<Tile> = out.into_iter().chain(out2).chain(rest).collect();
        let orig = &tiles[1].sites;
        assert_eq!(orig.len(), 1);
        let del = &orig[0];
        assert_eq!(
            (del.pos, del.class, del.del_len, del.cont_start),
            (150, Class::Indel, 260, None)
        );
        assert_eq!(*del.carriers, HapSet::List(vec![1, 2]));
        assert_eq!(*del.missing, HapSet::List(vec![3]));

        for (ti, want_cs) in [(2usize, -50), (3, -150), (4, -250)] {
            let conts: Vec<&TileSite> = tiles[ti]
                .sites
                .iter()
                .filter(|s| s.cont_start.is_some())
                .collect();
            assert_eq!(conts.len(), 1, "tile {ti}");
            let c = conts[0];
            assert_eq!(c.pos, ti as u32 * 100);
            assert_eq!(c.class, Class::Indel);
            assert_eq!(c.cont_start, Some(want_cs));
            assert_eq!((c.key, c.del_len), (del.key, 260));
            assert!(Arc::ptr_eq(&c.carriers, &del.carriers));
            assert!(Arc::ptr_eq(&c.missing, &del.missing));
        }
        // Tile 4 also holds its own SNP; SNPs sort before indels.
        assert_eq!(tiles[4].sites[0].class, Class::Snp);
        assert_eq!(tiles[4].sites[0].pos, 420);
        assert_eq!(cs.indel_pos, vec![150]);
        assert_eq!(cs.snp_pos, vec![5, 420]);
    }

    /// INFO lands in the callset list in (pos, key) order; FORMAT keeps the
    /// carrier samples' values, shared by continuation rows.
    #[test]
    fn carries_info_and_format() {
        let (b, _rx) = bank();
        let mut t = Tiler::new(100, 6, b).with_fields(1, 2);
        let mut c = chunk(
            &[
                (150, -120, b"A", vec![1, 4, 5], vec![]),
                (160, 0, b"G", vec![], vec![0]),
                (170, 0, b"T", vec![2], vec![]),
            ],
            3,
            2,
        );
        c.info_staged = vec![StagedColumn::Int(vec![7, 8, -3])];
        // variant-major, 3 samples
        c.format_staged = vec![
            StagedColumn::Float(vec![0.5, 1.5, 2.5, 9.0, 9.0, 9.0, 3.0, 4.0, 5.0]),
            StagedColumn::Int(vec![10, 11, 12, 0, 0, 0, i32::MIN, 21, 22]),
        ];
        let mut tiles = t.push(&c);
        let (rest, cs, _) = t.finish();
        tiles.extend(rest);
        assert_eq!(indices(&tiles), vec![1, 2]);
        assert_eq!(cs.snp_info, vec![vec![(-3i32) as u32]]);
        assert_eq!(cs.indel_info, vec![vec![7]]);
        let del = tiles[0]
            .sites
            .iter()
            .find(|s| s.class == Class::Indel)
            .unwrap();
        assert_eq!(del.info, vec![7]);
        assert_eq!(del.format.samples, vec![0, 2]);
        assert_eq!(
            del.format.vals,
            vec![vec![0.5f32.to_bits(), 2.5f32.to_bits()], vec![10, 12]]
        );
        let snp = tiles[0]
            .sites
            .iter()
            .find(|s| s.class == Class::Snp)
            .unwrap();
        assert_eq!(snp.format.samples, vec![1]);
        assert_eq!(snp.format.get(0, 1), 4.0f32.to_bits());
        assert_eq!(snp.format.get(1, 1), 21);
        let cont = &tiles[1].sites[0];
        assert_eq!(cont.cont_start, Some(-50));
        assert!(Arc::ptr_eq(&cont.format, &del.format));
        assert!(cont.info.is_empty());
    }

    #[test]
    #[should_panic(expected = "FORMAT columns")]
    fn rejects_missing_format_columns() {
        let (b, _rx) = bank();
        let mut t = Tiler::new(100, 4, b).with_fields(0, 1);
        t.push(&chunk(&[(10, 0, b"C", vec![0], vec![])], 2, 2));
    }

    #[test]
    fn deletion_ending_at_tile_boundary_not_copied() {
        // DEL at 150, del_len 49: span [150, 200), last base 199 -> tile 1 only.
        let (b, _rx) = bank();
        let mut t = Tiler::new(100, 2, b);
        let mut tiles = t.push(&chunk(&[(150, -49, b"A", vec![0], vec![])], 1, 2));
        let (rest, _, _) = t.finish();
        tiles.extend(rest);
        assert_eq!(indices(&tiles), vec![1]);
        // One more base reaches tile 2.
        let (b, _rx) = bank();
        let mut t = Tiler::new(100, 2, b);
        let mut tiles = t.push(&chunk(&[(150, -50, b"A", vec![0], vec![])], 1, 2));
        let (rest, _, _) = t.finish();
        tiles.extend(rest);
        assert_eq!(indices(&tiles), vec![1, 2]);
        assert_eq!(tiles[1].sites[0].cont_start, Some(-50));
    }

    #[test]
    #[should_panic(expected = "track_missing")]
    fn requires_missing_tracking() {
        let (b, _rx) = bank();
        let mut t = Tiler::new(100, 4, b);
        let mut c = chunk(&[(10, 0, b"C", vec![0], vec![])], 2, 2);
        c.missing = BitGrid3::zeros(0, 0, 0);
        t.push(&c);
    }

    #[test]
    fn missing_unknown_needs_no_missing_grid() {
        let (b, _rx) = bank();
        let mut t = Tiler::new(100, 4, b).with_missing_unknown();
        let mut c = chunk(&[(10, 0, b"C", vec![0, 3], vec![])], 2, 2);
        c.missing = BitGrid3::zeros(0, 0, 0);
        let mut tiles = t.push(&c);
        let (rest, sites, _) = t.finish();
        tiles.extend(rest);
        assert_eq!(tiles.len(), 1);
        assert_eq!(*tiles[0].sites[0].carriers, HapSet::List(vec![0, 3]));
        assert!(tiles[0].sites[0].missing.is_empty());
        assert_eq!(sites.snp_pos, vec![10]);
    }

    #[test]
    fn hapset_picks_smaller() {
        let n = 4096;
        let mut g = BitGrid3::zeros(1, n / 2, 2);
        g.or_bit(7, true);
        assert_eq!(HapSet::from_bits(&g, 0), HapSet::List(vec![7]));

        let mut g = BitGrid3::zeros(1, n / 2, 2);
        for h in 0..4000 {
            g.or_bit(h, true);
        }
        let hs = HapSet::from_bits(&g, 0);
        assert!(matches!(hs, HapSet::Bits(ref w) if w.len() == 64));
        assert_eq!(hs.slice(3990, 4010), (0..10).collect::<Vec<u32>>());

        // Tie: 4 * 2 == ceil(64 / 64) * 8 -> List.
        let mut g = BitGrid3::zeros(1, 32, 2);
        g.or_bit(1, true);
        g.or_bit(5, true);
        assert_eq!(HapSet::from_bits(&g, 0), HapSet::List(vec![1, 5]));
        // 3 of 64 -> Bits (12 > 8).
        g.or_bit(9, true);
        assert_eq!(
            HapSet::from_bits(&g, 0),
            HapSet::Bits(vec![(1 << 1) | (1 << 5) | (1 << 9)])
        );
    }

    #[test]
    fn hapset_from_unaligned_row() {
        // 3 samples x 2 = 6 cols; row 11 starts at bit 66 (unaligned).
        let mut g = BitGrid3::zeros(20, 3, 2);
        for h in [0usize, 2, 5] {
            g.or_bit(11 * 6 + h, true);
        }
        g.or_bit(12 * 6, true); // neighbour row must not leak in
        // 3 ids = 12 B > one 8 B word -> Bits.
        assert_eq!(HapSet::from_bits(&g, 11), HapSet::Bits(vec![0b100101]));
        assert_eq!(HapSet::from_bits(&g, 12), HapSet::List(vec![0]));
        assert!(HapSet::from_bits(&g, 13).is_empty());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn hapset_slice_matches_naive(
            n_haps in 1usize..300,
            row in 0usize..3,
            seed in any::<u64>(),
            density in 0u64..100,
            lo in 0u32..320,
            span in 0u32..320,
        ) {
            let mut state = seed | 1;
            let mut next = || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
            let mut g = BitGrid3::zeros(3, n_haps, 1);
            let mut want = Vec::new();
            for h in 0..n_haps {
                if next() % 100 < density {
                    g.or_bit(row * n_haps + h, true);
                    want.push(h as u32);
                }
            }
            let hs = HapSet::from_bits(&g, row);
            let words = n_haps.div_ceil(64) * 8;
            prop_assert_eq!(matches!(hs, HapSet::List(_)), 4 * want.len() <= words);
            prop_assert_eq!(hs.is_empty(), want.is_empty());
            let hi = (lo + span).min(n_haps as u32);
            let lo = lo.min(hi);
            let naive: Vec<u32> = want.iter().filter(|&&h| h >= lo && h < hi).map(|h| h - lo).collect();
            prop_assert_eq!(hs.slice(lo, hi), naive);
        }

        #[test]
        fn tiles_emitted_in_order_and_complete(
            seed in any::<u64>(),
            n_atoms in 0usize..200,
            tile_size in 1u32..120,
            chunk_len in 1usize..40,
        ) {
            let mut state = seed | 1;
            let mut next = || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
            let (ns, pl) = (3usize, 2usize);
            let n_haps = ns * pl;
            // Sorted positions with ties; mix of SNP / INS / DEL; some zero-carrier.
            let mut pos = 0u32;
            let mut owned: Vec<OwnedAtom> = Vec::new();
            for _ in 0..n_atoms {
                pos += (next() % 30) as u32;
                let (ilen, alt): (i32, Vec<u8>) = match next() % 4 {
                    0 | 1 => (0, vec![b"ACGT"[(next() % 4) as usize]]),
                    2 => {
                        let l = 1 + (next() % 5) as usize;
                        (l as i32, vec![b'G'; l + 1])
                    }
                    _ => (-(1 + (next() % 300) as i32), vec![b'A']),
                };
                let mut c = Vec::new();
                let mut m = Vec::new();
                for h in 0..n_haps {
                    match next() % 6 {
                        0 => c.push(h),
                        1 => m.push(h),
                        _ => {}
                    }
                }
                owned.push((pos, ilen, alt, c, m));
            }
            let atoms: Vec<Atom> = owned
                .iter()
                .map(|(p, i, a, c, m)| (*p, *i, a.as_slice(), c.clone(), m.clone()))
                .collect();

            let (b, _rx) = bank();
            let mut t = Tiler::new(tile_size, n_haps as u32, b);
            let mut tiles = Vec::new();
            for ch in atoms.chunks(chunk_len) {
                tiles.extend(t.push(&chunk(ch, ns, pl)));
            }
            let (rest, cs, _) = t.finish();
            tiles.extend(rest);

            // Tiles: strictly increasing, non-empty, every row inside its tile.
            for w in tiles.windows(2) {
                prop_assert!(w[0].index < w[1].index);
            }
            for tile in &tiles {
                prop_assert!(!tile.sites.is_empty());
                let start = tile.index * tile_size;
                let k = |s: &TileSite| (s.class == Class::Indel, s.cont_start.is_none(), s.pos, s.key);
                for w in tile.sites.windows(2) {
                    prop_assert!(k(&w[0]) <= k(&w[1]));
                }
                for s in &tile.sites {
                    prop_assert!(s.pos >= start && s.pos < start + tile_size);
                    if s.class == Class::Snp {
                        prop_assert!(s.cont_start.is_none() && s.del_len == 0);
                    }
                }
            }

            // Expected originals per class, in (pos, key) order.
            let (mut b2, _rx2) = bank();
            let mut want_snp = Vec::new();
            let mut want_indel = Vec::new();
            let hs = |v: &Vec<usize>| v.iter().map(|&h| h as u32).collect::<Vec<u32>>();
            for (p, i, a, c, m) in &atoms {
                if c.is_empty() {
                    continue;
                }
                match classify_variant(*i, a, &mut b2) {
                    VarKey::Snp(k) => want_snp.push((*p, k as u32, hs(c), hs(m))),
                    VarKey::Indel(k) => want_indel.push((*p, k, hs(c), hs(m))),
                }
            }
            want_snp.sort_by_key(|x| (x.0, x.1));
            want_indel.sort_by_key(|x| (x.0, x.1));

            let full = |h: &HapSet| h.slice(0, n_haps as u32);
            let got = |class: Class| -> Vec<(u32, u32, Vec<u32>, Vec<u32>)> {
                all_sites(&tiles)
                    .into_iter()
                    .filter(|s| s.class == class && s.cont_start.is_none())
                    .map(|s| (s.pos, s.key, full(&s.carriers), full(&s.missing)))
                    .collect()
            };
            prop_assert_eq!(got(Class::Snp), want_snp.clone());
            prop_assert_eq!(got(Class::Indel), want_indel.clone());

            // Callset site list = the originals, and every row (continuation
            // rows at their original pos) is in it.
            prop_assert_eq!(&cs.snp_pos, &want_snp.iter().map(|x| x.0).collect::<Vec<_>>());
            prop_assert_eq!(&cs.snp_key, &want_snp.iter().map(|x| x.1).collect::<Vec<_>>());
            prop_assert_eq!(&cs.indel_pos, &want_indel.iter().map(|x| x.0).collect::<Vec<_>>());
            prop_assert_eq!(&cs.indel_key, &want_indel.iter().map(|x| x.1).collect::<Vec<_>>());
            for s in all_sites(&tiles) {
                prop_assert!(cs_row(&cs, s).is_some());
            }

            // Continuation rows: exactly the tiles each deletion spans past its own.
            let mut want_conts = Vec::new();
            for (row, (p, k, _, _)) in want_indel.iter().enumerate() {
                let dl = svar2_codec::deletion_len(*k);
                let first = (p / tile_size) as u64;
                let last = (*p as u64 + dl as u64) / tile_size as u64;
                for ti in (first + 1)..=last {
                    want_conts.push((ti as u32, row as u32));
                }
            }
            want_conts.sort();
            let mut got_conts: Vec<(u32, u32)> = tiles
                .iter()
                .flat_map(|t| {
                    t.sites
                        .iter()
                        .filter(|s| s.cont_start.is_some())
                        .map(|s| (t.index, cs_row(&cs, s).unwrap()))
                })
                .collect();
            got_conts.sort();
            prop_assert_eq!(got_conts, want_conts);
        }
    }
}
