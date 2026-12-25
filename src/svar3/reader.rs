//! SVAR3 read core (spec §8): range queries over one contig of a store,
//! straight from mmapped files. Not conversion-gated: this is what GVL links.
//!
//! # Files
//!
//! [`ContigReader3::open`] mmaps `chunks.bin`, `chunk_offset.bin`,
//! `chunk_len.bin` and the long-allele LUT (`indel/long_alleles.bin` +
//! `indel/long_allele_offsets.bin`), each clamped to its committed length in
//! `meta.json` (decision 3). `block_ntiles.bin` (one u32 per block) is read
//! into memory. Packed values are read with `from_le_bytes`, so no file offset
//! needs any alignment (ruling R7). See [`super::layout`] for the contract.
//!
//! # Haplotypes
//!
//! Global hap `h = sample * ploidy + p`, samples in `meta.samples` (block)
//! order. Blocks (`meta.blocks`) each cover a contiguous run of `n_haps`
//! global haps, in order; the block of `h` is found from the cumulative
//! `n_haps`, never from `block_size` (a callset's last block is short).
//!
//! # Query (one hap, `[qs, qe)`)
//!
//! For each tile `t` in `qs / T ..= (qe - 1) / T` with `t < block_ntiles[b]`
//! and a non-empty chunk (`chunk_len > 0`): take
//! [`ChunkView::candidate_range`] per class (in-tile lookback by `max_del`
//! and `cont_reach`), walk the hap's calls in it with
//! [`ChunkView::hap_calls`], and keep a site iff (decision 9)
//! `pos < qe && pos + 1 + del_len > qs`. A continuation row reports its true
//! start `tile_start + cont_start` and is kept only when `qs >= t * T`;
//! otherwise the query also scans tile `t - 1`, which holds the original row
//! or an earlier copy, so each deletion is reported once. The rule applies to
//! an empty region `[qs, qs)` too (only deletions strictly covering `qs`
//! match, as in SVAR2); `qs > qe` returns nothing.
//!
//! That is [`Overlap::Variant`], the default. The `*_overlap` entry points
//! also take [`Overlap::Pos`]: keep a site iff its POS (the anchor base, for
//! an indel) is in `[qs, qe)`; continuation rows are never emitted then, so
//! abutting regions select each site exactly once.
//! [`ContigReader3::region_ilen`] reduces a hap's variant-overlap calls to
//! GVL's region-clipped length change without decoding ALT bytes.
//!
//! Per hap the output is sorted by `(pos, class Snp < Indel, key)`. Alleles:
//! SNP → its 2-bit code's base; inline indel key → its ALT bases (`ilen =
//! len - 1`); pure DEL → empty ALT, `ilen < 0`; LUT key → a slice of the
//! mmapped LUT (`ilen = len - 1`), never copied per call.
//!
//! # Batch output ([`BatchOut3`], ruling R5)
//!
//! [`ContigReader3::query_batch`] takes `cells: &[(region, hap)]` and returns
//! two [`CallsCsr`]s, `calls` and `missing`, each flat CSR over the cells in
//! input order:
//!
//! | field            | type       | len           | meaning                                      |
//! |------------------|------------|---------------|----------------------------------------------|
//! | `offsets`        | `Vec<i64>` | `n_cells + 1` | cell `i`'s calls are `offsets[i]..offsets[i+1]` |
//! | `pos`            | `Vec<u32>` | `n_calls`     | 0-based anchor (first REF) base; DEL removes `[pos+1, pos+1-ilen)` |
//! | `ilen`           | `Vec<i32>` | `n_calls`     | ALT − REF length: 0 SNP, > 0 INS, < 0 DEL    |
//! | `allele_offsets` | `Vec<i64>` | `n_calls + 1` | call `j`'s ALT is `alleles[ao[j]..ao[j+1]]`  |
//! | `alleles`        | `Vec<u8>`  | total bytes   | ALT bytes back to back (empty for a pure DEL)|
//!
//! Selected fields ([`ContigReader3::query_batch_fields`], indices into
//! `meta.fields`) add `CallsCsr::fields`: per field, `n_calls * itemsize`
//! bytes in its `meta.json` dtype, parallel to `pos` (calls only; missing
//! records carry no values). INFO comes from the callset's
//! `info/{name}.bin` row of the call's site; FORMAT from the chunk's
//! `fields` section, converted from the staged domain to the dtype with the
//! SVAR2 finalize rule (missing → the dtype's sentinel unless a `default`).
//!
//! Within a cell, calls follow the per-hap order above. `missing` lists the
//! atoms the hap is a no-call at, with the same layout; when `want_missing`
//! is false it has `n_cells + 1` zero offsets and no calls. Offsets are
//! `i64` so they view as numpy `int64` (the `Ragged` offsets dtype).
//!
//! # Dense marker slab ([`ContigReader3::dense_slab`])
//!
//! A dense `u8` grid of selected marker positions × selected haps, written
//! straight into the caller's buffer (no per-call offsets). Each cell gets
//! one code (the LAI alphabet), from the hap's calls and no-calls whose
//! reference span `[pos, pos + 1 + del_len)` holds the marker position `P`
//! (the decision 9 overlap of `[P, P + 1)`):
//!
//! | code | name    | when                                                       |
//! |------|---------|------------------------------------------------------------|
//! | 0    | REF     | none of the below                                          |
//! | 1    | ALT     | a SNP call at `P` whose base is the marker's allele (any SNP when no alleles are given) |
//! | 2    | MISSING | a no-call for any record whose span holds `P` (a SNP or indel anchored at `P`, or a deletion removing `P`) |
//! | 3    | UNKNOWN | a SNP call at `P` with another base                         |
//! | 4    | GAP     | a deletion call anchored before `P` that removes `P` (from any earlier tile: continuation rows) |
//!
//! An insertion or deletion *called* at `P` itself keeps its anchor base
//! (records are atomized, the anchor is the REF base), so it alone leaves
//! the cell REF. When several apply, the highest [`slab_rank`] wins: GAP >
//! UNKNOWN > ALT > MISSING > REF (a removed base beats any call on it; a
//! called base beats a no-call on another record over it).
//!
//! Work is per (block, tile) with markers: the tile's relevant sites
//! (SNPs at a marker, indels whose span holds one) are found once from the
//! site table, then each selected hap of the block is probed site by site
//! (one bit for a dense-routed site, a galloping search through the hap's
//! sparse list otherwise: [`ChunkView::run_has_trusted`]). Each selected
//! hap's sparse lists are validated in full ([`ChunkView::run_has_finish`])
//! the first time a slab probes it in a chunk row, and the reader memoizes
//! that per (row, hap), so repeated slabs skip the O(list) pass. Only
//! selected haps' runs are read and validated.
//!
//! Multi-callset stores (`append`): a site that some callset's site list
//! holds and a block's callset's list does not is *unknown* for that
//! block's haps (spec §5.2), and reads MISSING over every marker in its
//! span, like a no-call of the site. Sites are matched by `(pos, class,
//! key)`, so a different site at the same `P` in the block's own callset
//! counts separately (its call, if any, outranks the MISSING). Positions no
//! callset lists stay REF. Found from the callset site lists alone (one
//! lower bound per marker for SNPs, a merge-join of markers and indel rows
//! for indels), once per call; skipped for single-callset stores.
//!
//! # Site ids ([`ContigReader3::query_batch_ids`], GenVarLoader)
//!
//! A site's id is its rank in the sorted union, over every callset, of the
//! callset site lists' `(pos, class Snp < Indel, key, dup)` rows (`dup`:
//! the row's ordinal among equal `(pos, key)` rows of its list, so
//! duplicate atoms are distinct sites). Ids are dense, follow decode order,
//! and are the same from every callset's haps; continuation rows report
//! their original's id. Single-callset stores compute them from the two
//! site lists (`class row + rows of the other class before it`).
//! Multi-callset stores read `site_ids/{n_callsets}.bin` (written by the
//! append that made the store `n_callsets` wide; format in
//! [`super::site_ids`]), mmapped and validated at `open`, only when
//! `meta.json` declares the `site_ids_map` feature: a map that fails
//! validation fails `open`; a missing one, or a store without the feature
//! (appended by a build that did not keep maps), fails only id queries. Ids are
//! stable for a committed store, not across appends (an append can insert
//! sites). [`ContigReader3::query_batch_ids`] returns per-cell id CSRs (and
//! optionally the batch's sorted distinct sites plus each call's index into
//! them) without copying alleles; [`ContigReader3::site_table`] /
//! [`ContigReader3::site_columns`] give `(pos, class, key, del_len)` per id
//! and [`ContigReader3::long_allele_lut`] the zero-copy LUT to decode keys.
//! It processes cells sorted by `(tile, block, hap)` and scatters results
//! back, so cell order never changes the output.
//!

//! # Errors
//!
//! `open` returns `io::Error` for a missing contig, unreadable files, a
//! `block_ntiles.bin` without exactly one entry per block, an index whose
//! size disagrees with `meta.json`, or a chunk row reaching past the
//! committed `chunks.bin` (checked once, O(rows)). Queries return
//! [`ReadError::Corrupt`] for chunk / LUT bytes that fail validation
//! (corruption after `open`, naming the bad row) and never panic on them; a
//! hap or field index out of range is a caller bug and panics.
//!
//! # Checksums (feature `chunk_checksum`)
//!
//! With [`OpenOptions3::verify_checksums`], a chunk's CRC-32
//! (`chunk_crc32.bin`, [`super::layout`]) is checked the first time the
//! reader fully validates the chunk, before parsing it, so each chunk is
//! hashed at most once per reader (the `validated` memo); a mismatch is
//! [`ReadError::Corrupt`] naming the contig, block and tile. Off (the
//! default) no checksum page is touched, so reads cost the same as
//! without it. [`ContigReader3::verify_checksums`] checks every chunk of
//! the contig at once. Opening with verification on a store without the
//! feature is an error, never a silent no-op.
//!
//! Chunk validation is lazy ([`ChunkView::parse`]): opening a chunk checks
//! only its O(1) / O(sites) structure, and each hap's run is checked when
//! that hap is read. Corruption confined to one hap's run is reported by
//! reads of that hap (and possibly its neighbour in the chunk); reads of
//! other haps of the same chunk still succeed.

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::marker::PhantomData;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use memmap2::Mmap;
use rayon::prelude::*;
use svar2_codec::{ILEN_SHIFT, MAX_INLINE_ALT_LEN, decode_alt_inline_into, decode_snp_2bit};

use super::chunk::{CallKind, CallLoc, ChunkError, ChunkView, Class, FormatCols, HapRun, SiteOut};
use super::cold::{self, ChunkCache, Codec, PatMasks, z_decode};
use super::cold_h::{HCtx, PlainWindow, h_decode};
use super::hapdict::{DictView, Win};
use super::layout::Paths3;
use super::meta::Meta3;
use super::site_ids::SiteIdLayout;
use super::site_table::SbCursor;
use super::sitelist::{RowCursor, SiteList, SiteListLayout};

#[path = "prefetch.rs"]
mod prefetch;
use crate::field::{FieldCategory, StorageDtype};
use crate::field_finalize::{ResolvedField, encode};
pub use prefetch::IoMode;
#[cfg(feature = "conversion")]
pub(crate) use prefetch::STREAM_LOOKAHEAD;

/// Stored bytes of the chunks one [`ContigReader3::verify_checksums`] batch checks
/// while the next batch is prefetched.
const VERIFY_BATCH_BYTES: u64 = 256 << 20;

/// Chunk views parsed by one [`HapOut`] are kept up to this many at a time
/// (consecutive cells usually share region and block, so the same chunks).
const VIEW_CACHE_CAP: usize = 64;

/// One atomic bit per chunk-index row (a row's flag is set at most once).
#[derive(Debug)]
struct RowBits {
    words: Box<[AtomicU64]>,
    len: usize,
}

impl RowBits {
    fn new(len: usize) -> Self {
        Self {
            words: (0..len.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            len,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, i: usize) -> bool {
        self.words[i / 64].load(Ordering::Relaxed) >> (i % 64) & 1 != 0
    }

    fn set(&self, i: usize) {
        self.swap(i);
    }

    /// Set bit `i`; its previous value.
    fn swap(&self, i: usize) -> bool {
        let bit = 1u64 << (i % 64);
        self.words[i / 64].fetch_or(bit, Ordering::Relaxed) & bit != 0
    }
}

/// A read-only file mapping clamped to its committed length.
#[derive(Debug)]
pub(crate) struct Bytes {
    map: Option<Mmap>,
    /// Decoded bytes of a compressed file; set instead of `map`.
    owned: Option<Box<[u8]>>,
    len: usize,
}

impl Bytes {
    fn open(path: &Path, committed: u64) -> io::Result<Self> {
        if committed == 0 {
            return Ok(Bytes {
                map: None,
                owned: None,
                len: 0,
            });
        }
        let f = File::open(path)?;
        let file_len = f.metadata()?.len();
        if file_len < committed {
            return Err(invalid(format!(
                "{} is {file_len} bytes, shorter than its committed {committed}",
                path.display()
            )));
        }
        let len = usize::try_from(committed).map_err(|_| invalid("file too large"))?;
        // SAFETY: committed store files are append-only; bytes below the
        // committed length are never rewritten while a reader exists.
        let map = unsafe { Mmap::map(&f)? };
        Ok(Bytes {
            map: Some(map),
            owned: None,
            len,
        })
    }

    /// A callset site list: `sites.bin` (mmapped), or, when it is absent,
    /// `sites.bin.zst` decoded into memory ([`cold::sites_decode`]). The one
    /// place that knows the two forms: every reader or writer of a callset
    /// site list goes through it (`sites.bin` wins if both exist).
    pub(crate) fn open_sites(bin: &Path, zst: &Path) -> io::Result<Self> {
        let len = match std::fs::metadata(bin) {
            Ok(m) => return Bytes::open(bin, m.len()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => match std::fs::metadata(zst) {
                Ok(m) => m.len(),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("neither {} nor {} exists", bin.display(), zst.display()),
                    ));
                }
                Err(e) => return Err(e),
            },
            Err(e) => return Err(e),
        };
        let z = Bytes::open(zst, len)?;
        let owned = cold::sites_decode(z.get())
            .map_err(|e| invalid(format!("{}: {e}", zst.display())))?
            .into_boxed_slice();
        Ok(Bytes {
            map: None,
            len: owned.len(),
            owned: Some(owned),
        })
    }

    #[inline]
    pub(crate) fn get(&self) -> &[u8] {
        match (&self.map, &self.owned) {
            (Some(m), _) => &m[..self.len],
            (None, Some(o)) => o,
            (None, None) => &[],
        }
    }
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

#[inline]
fn rd_u32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
}

#[inline]
fn rd_u64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap())
}

/// A call's ALT bytes: inline (SNP, short INS, or empty for a pure DEL) or a
/// slice of the mmapped long-allele LUT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AltRef<'a> {
    /// The first `len` bytes hold the ALT.
    Inline([u8; MAX_INLINE_ALT_LEN], u8),
    Lut(&'a [u8]),
}

impl AltRef<'_> {
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        match self {
            AltRef::Inline(b, n) => &b[..*n as usize],
            AltRef::Lut(s) => s,
        }
    }
}

/// One decoded call (or missing record) of a hap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Call<'a> {
    /// 0-based anchor (first REF) base; a deletion removes
    /// `[pos + 1, pos + 1 - ilen)`. A continuation row reports the original
    /// site's anchor, not the tile start.
    pub pos: u32,
    /// ALT − REF length: 0 SNP, > 0 insertion, < 0 deletion.
    pub ilen: i32,
    pub alt: AltRef<'a>,
    /// Block the call was read from.
    pub block: u32,
    /// Tile of the chunk the call was read from (for a deletion reported
    /// from a continuation row, the continuation's tile).
    pub tile: u32,
    /// Global site index (decision 5) of the row in chunk `(block, tile)`.
    pub chunk_site: u32,
    pub class: Class,
    /// SNP: 2-bit code; indel: svar2 u32 key.
    pub key: u32,
    /// Index of this call's values in [`HapOut::field_vals`] (calls read
    /// with fields only; 0 otherwise).
    pub fidx: u32,
}

/// Where one call's field values live (see [`ContigReader3::push_value`]).
struct FieldAt {
    /// Reported position (a continuation row's original pos) and key: the
    /// site's identity in the callset site list.
    pos: u32,
    key: u32,
    /// The site's row in the callset's INFO files (SNP rows, then indel
    /// rows), if listed; looked up only when an INFO field is selected.
    info_row: Option<usize>,
    chunk_row: u64,
    /// Block-local hap.
    hap: u32,
    loc: CallLoc,
}

/// Callset rows (and site ids) of one chunk's sites, memoized across the
/// haps of its block read in one task (each site's callset row is looked
/// up once).
#[derive(Debug, Default)]
struct InfoMemo<'a> {
    /// Per chunk site: its callset class row + 1 (0 = not looked up yet).
    rows: Vec<u64>,
    /// Per chunk site: its site id + 1 (0 = not looked up yet).
    ids: Vec<u64>,
    /// Per class: the callset rows at positions inside the chunk's tile,
    /// which hold every non-continuation site of the chunk (found on first
    /// need).
    tile_rows: Option<[Range<usize>; 2]>,
    /// Per class: merge cursors for ids ([`InfoMemo::site_id_merge`]).
    cursors: [Option<IdCursors<'a>>; 2],
}

impl<'a> InfoMemo<'a> {
    /// Per class: the callset rows at positions inside the tile `[ts, ts +
    /// tile_size)`.
    fn tile_rows(&mut self, callset: &CallsetSites, ts: u64, tile_size: u32) -> &[Range<usize>; 2] {
        self.tile_rows.get_or_insert_with(|| {
            let lo = u32::try_from(ts).unwrap_or(u32::MAX);
            let hi = u32::try_from(ts + tile_size as u64).unwrap_or(u32::MAX);
            [Class::Snp, Class::Indel].map(|c| {
                let l = callset.list(c);
                let a = l.lower_bound(0, lo);
                // The last tile ends past u32: every row from `a` on.
                let b = if ts + tile_size as u64 > u32::MAX as u64 {
                    l.n_rows()
                } else {
                    l.lower_bound(a, hi)
                };
                a..b
            })
        })
    }

    /// Row of chunk site `idx` (`s`, reported at `pos`, in the tile `[ts,
    /// ts + tile_size)`) in its class's list of `callset`, if listed.
    #[allow(clippy::too_many_arguments)]
    fn class_row(
        &mut self,
        callset: &CallsetSites,
        n_sites: u32,
        idx: u32,
        s: &SiteOut,
        pos: u32,
        ts: u64,
        tile_size: u32,
    ) -> Option<usize> {
        if self.rows.len() != n_sites as usize {
            self.rows = vec![0; n_sites as usize];
        }
        let slot = *self.rows.get(idx as usize)?;
        if slot != 0 {
            return Some((slot - 1) as usize);
        }
        let list = callset.list(s.class);
        let r = if s.cont_start.is_none() {
            // Positions in the tile: search only the tile's rows.
            let tr = self.tile_rows(callset, ts, tile_size)[s.class as usize].clone();
            list.row_of_in(tr, pos, s.key, s.dup)
        } else {
            list.row_of(pos, s.key, s.dup)
        }?;
        self.rows[idx as usize] = r as u64 + 1;
        Some(r)
    }

    /// INFO row of chunk site `idx` (as [`Self::class_row`]): the callset's
    /// SNP rows, then its indel rows.
    #[allow(clippy::too_many_arguments)]
    fn row(
        &mut self,
        callset: &CallsetSites,
        n_sites: u32,
        idx: u32,
        s: &SiteOut,
        pos: u32,
        ts: u64,
        tile_size: u32,
    ) -> Option<usize> {
        let r = self.class_row(callset, n_sites, idx, s, pos, ts, tile_size)?;
        Some(match s.class {
            Class::Snp => r,
            Class::Indel => callset.n_rows(Class::Snp) + r,
        })
    }

    /// Site id ([`super::site_ids`]) of chunk site `idx` of a chunk of a
    /// block of callset `cs` (as [`Self::class_row`]).
    #[allow(clippy::too_many_arguments)]
    fn site_id(
        &mut self,
        reader: &ContigReader3,
        cs: usize,
        n_sites: u32,
        idx: u32,
        s: &SiteOut,
        pos: u32,
        ts: u64,
        tile_size: u32,
    ) -> Result<u32, ReadError> {
        if self.ids.len() != n_sites as usize {
            self.ids = vec![0; n_sites as usize];
        }
        if let Some(&slot) = self.ids.get(idx as usize)
            && slot != 0
        {
            return Ok((slot - 1) as u32);
        }
        let callset = &reader.callsets[cs];
        let row = self
            .class_row(callset, n_sites, idx, s, pos, ts, tile_size)
            .ok_or_else(|| {
                ReadError::Corrupt(format!(
                    "SVAR3 site (pos {pos}, key {}) of a chunk is not in callset {cs}'s site \
                     list",
                    s.key
                ))
            })?;
        // A site in the tile has the other class's rows before the tile
        // before it and those after the tile after it: search the tile's.
        let other = match s.class {
            Class::Snp => Class::Indel,
            Class::Indel => Class::Snp,
        };
        let hint = if s.cont_start.is_none() {
            self.tile_rows(callset, ts, tile_size)[other as usize].clone()
        } else {
            0..callset.n_rows(other)
        };
        let id = reader.id_of_row(cs, s.class, row, pos, s.key, hint)?;
        if let Some(slot) = self.ids.get_mut(idx as usize) {
            *slot = id as u64 + 1;
        }
        Ok(id)
    }

    /// Site id of chunk site `idx` (as [`Self::site_id`], same ids and
    /// errors), found by a forward merge instead of a lookup: a hap's calls
    /// arrive in ascending `(pos, key)` order within a class, as the
    /// callset's site list is sorted, so a per-class [`RowCursor`] kept here
    /// moves forward to each call's row ([`RowCursor::seek_ge`]: steps for
    /// short gaps, block heads and the Elias-Fano high bits for long ones),
    /// and restarts at the tile's first row when a later hap's walk starts
    /// over. A single-callset store's id also counts the other class's rows
    /// before the site: a second cursor, moved the same way. A multi-callset
    /// store maps the row through its site-id map (with the same source
    /// checks). Continuation rows, and a site not where the merge expects
    /// it, go through [`Self::site_id`]. Each chunk site is resolved once
    /// per memo; the other haps of the block reuse it.
    #[allow(clippy::too_many_arguments)]
    fn site_id_merge(
        &mut self,
        reader: &'a ContigReader3,
        cs: usize,
        n_sites: u32,
        idx: u32,
        s: &SiteOut,
        pos: u32,
        ts: u64,
        tile_size: u32,
    ) -> Result<u32, ReadError> {
        if self.ids.len() != n_sites as usize {
            self.ids = vec![0; n_sites as usize];
        }
        if let Some(&slot) = self.ids.get(idx as usize)
            && slot != 0
        {
            return Ok((slot - 1) as u32);
        }
        if s.cont_start.is_some() {
            // The original is in an earlier tile: one lookup.
            return self.site_id(reader, cs, n_sites, idx, s, pos, ts, tile_size);
        }
        let callset = &reader.callsets[cs];
        let tr = self.tile_rows(callset, ts, tile_size).clone();
        let class = s.class;
        let other = match class {
            Class::Snp => Class::Indel,
            Class::Indel => Class::Snp,
        };
        let (list, olist) = (callset.list(class), callset.list(other));
        let (rows, orows) = (tr[class as usize].clone(), tr[other as usize].clone());
        let c = self.cursors[class as usize].get_or_insert_with(|| IdCursors {
            lc: list.cursor(rows.start),
            last: (0, 0),
            oc: olist.cursor(orows.start),
            olast: 0,
        });
        if (pos, s.key) < c.last {
            c.lc.seek(rows.start);
        }
        c.last = (pos, s.key);
        let lc = &mut c.lc;
        lc.seek_ge(pos, rows.end);
        while lc.row() < rows.end && lc.pos() == pos && lc.key() < s.key {
            lc.advance();
        }
        let row = lc.row() + s.dup as usize;
        let found = lc.row() < rows.end
            && lc.pos() == pos
            && lc.key() == s.key
            && (s.dup == 0
                || (row < rows.end && list.pos_at(row) == pos && list.key_at(row) == s.key));
        if !found {
            return self.site_id(reader, cs, n_sites, idx, s, pos, ts, tile_size);
        }
        let id = if reader.site_ids.is_none() {
            // Other-class rows before the site: indels at `< pos` for a
            // SNP, SNPs at `<= pos` for an indel.
            let bound = match class {
                Class::Snp => Some(pos),
                Class::Indel => pos.checked_add(1),
            };
            let before = match bound {
                Some(p) => {
                    if p < c.olast {
                        c.oc.seek(orows.start);
                    }
                    c.olast = p;
                    c.oc.seek_ge(p, orows.end);
                    c.oc.row().min(orows.end)
                }
                None => callset.n_rows(Class::Snp),
            };
            u32::try_from(row + before)
                .map_err(|_| ReadError::Corrupt("more than 2^32 sites on a contig".into()))?
        } else {
            reader.map_id(cs, class, row, pos, s.key)?
        };
        self.ids[idx as usize] = id as u64 + 1;
        Ok(id)
    }
}

/// [`InfoMemo::site_id_merge`]'s cursors for one class of one chunk: into
/// the class's site list (at the lower bound of target `last`) and the
/// other class's (at the lower bound of position `olast`).
#[derive(Debug, Clone)]
struct IdCursors<'a> {
    lc: RowCursor<'a>,
    last: (u32, u32),
    oc: RowCursor<'a>,
    olast: u32,
}

/// Source of [`ContigReader3::reader_id`]; ids start at 1 (0 is "none").
static NEXT_READER_ID: AtomicU64 = AtomicU64::new(1);

/// Small per-task cache of parsed chunks, so the haps of one block read in
/// one task share a parse (and its FORMAT column index). Across tasks and
/// calls, [`ContigReader3`]'s `validated` flags make a re-parse O(1).
#[derive(Debug, Default)]
struct ViewCache<'a> {
    /// `reader_id` of the reader the cached views belong to (0: none yet).
    owner: u64,
    views: Vec<ViewEntry<'a>>,
}

/// Chunk row, view, FORMAT columns (parsed on first need), INFO rows found
/// so far, and (cold rows) the decoded bytes the view borrows, kept alive
/// as long as the entry (see [`Chunk`]).
type ViewEntry<'a> = (
    u64,
    ChunkView<'a>,
    Option<FormatCols<'a>>,
    InfoMemo<'a>,
    Option<Arc<[u8]>>,
);

/// Reusable per-hap output (and scratch): [`ContigReader3::query_hap`] clears
/// and refills it, reusing its capacity.
#[derive(Debug, Default)]
pub struct HapOut<'a> {
    pub calls: Vec<Call<'a>>,
    pub missing: Vec<Call<'a>>,
    /// Per selected field: values of `calls` in read order (before the
    /// sort), `itemsize` bytes each; call `c`'s are at `c.fidx`.
    pub field_vals: Vec<Vec<u8>>,
    /// Site ids of `calls` / `missing` in read order (id queries only);
    /// call `c`'s is at `c.fidx`.
    call_ids: Vec<u32>,
    missing_ids: Vec<u32>,
    views: ViewCache<'a>,
    /// Makes `'a` invariant: the cached views borrow one reader's maps, so
    /// a `HapOut` must not be coerced to a shorter lifetime and then reused
    /// with another reader.
    _invariant: PhantomData<fn(&'a ()) -> &'a ()>,
}

/// Flat CSR call buffers over a batch's cells; layout in the module doc.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallsCsr {
    pub offsets: Vec<i64>,
    /// 0-based positions as the public i32 dtype (`POS_TYPE`).
    pub pos: Vec<i32>,
    pub ilen: Vec<i32>,
    pub allele_offsets: Vec<i64>,
    pub alleles: Vec<u8>,
    /// Per selected field: `(itemsize, values)`, values parallel to `pos`.
    pub fields: Vec<(usize, Vec<u8>)>,
}

impl CallsCsr {
    fn with_cells(n_cells: usize, itemsizes: &[usize]) -> Self {
        let mut offsets = Vec::with_capacity(n_cells + 1);
        offsets.push(0);
        CallsCsr {
            offsets,
            pos: Vec::new(),
            ilen: Vec::new(),
            allele_offsets: vec![0],
            alleles: Vec::new(),
            fields: itemsizes.iter().map(|&w| (w, Vec::new())).collect(),
        }
    }

    /// Append one cell; `vals` are the cell's [`HapOut::field_vals`] (empty
    /// slice when no field is selected).
    fn push_cell(&mut self, calls: &[Call], vals: &[Vec<u8>]) {
        for c in calls {
            self.pos.push(c.pos as i32);
            self.ilen.push(c.ilen);
            self.alleles.extend_from_slice(c.alt.bytes());
            self.allele_offsets.push(self.alleles.len() as i64);
            for ((w, out), v) in self.fields.iter_mut().zip(vals) {
                let at = c.fidx as usize * *w;
                out.extend_from_slice(&v[at..at + *w]);
            }
        }
        self.offsets.push(self.pos.len() as i64);
    }

    /// Concatenate per-thread parts, in order, rebasing their offsets.
    /// Small outputs (GVL-sized batches) are appended on this thread, as
    /// zeroed columns and the fork-join cost more than the copy; larger
    /// ones are filled in parallel ([`Self::concat_par`]).
    fn concat(parts: Vec<CallsCsr>, n_cells: usize) -> Self {
        let width: usize = parts
            .first()
            .map_or(0, |p| p.fields.iter().map(|&(w, _)| w).sum());
        let n_calls: usize = parts.iter().map(|p| p.pos.len()).sum();
        let n_bytes: usize = parts.iter().map(|p| p.alleles.len()).sum();
        if n_calls * (16 + width) + n_bytes < CONCAT_PAR_MIN_BYTES {
            Self::concat_serial(parts, n_cells)
        } else {
            Self::concat_par(parts, n_cells)
        }
    }

    /// [`Self::concat`] into columns allocated once (zeroed lazily by the
    /// OS) and filled by every part in parallel, each into its own slices.
    fn concat_par(parts: Vec<CallsCsr>, n_cells: usize) -> Self {
        let sizes: Vec<usize> = parts
            .first()
            .map(|p| p.fields.iter().map(|&(w, _)| w).collect())
            .unwrap_or_default();
        let n_calls: usize = parts.iter().map(|p| p.pos.len()).sum();
        let n_bytes: usize = parts.iter().map(|p| p.alleles.len()).sum();
        let mut out = CallsCsr {
            offsets: vec![0; n_cells + 1],
            pos: vec![0; n_calls],
            ilen: vec![0; n_calls],
            allele_offsets: vec![0; n_calls + 1],
            alleles: vec![0; n_bytes],
            fields: sizes.iter().map(|&w| (w, vec![0; n_calls * w])).collect(),
        };
        debug_assert_eq!(
            parts.iter().map(|p| p.offsets.len() - 1).sum::<usize>(),
            n_cells
        );
        let dsts = out.split_mut(
            parts
                .iter()
                .map(|p| (p.offsets.len() - 1, p.pos.len(), p.alleles.len())),
        );
        let fill = |(d, p): (Dst, &CallsCsr)| {
            for (o, &x) in d.offsets.iter_mut().zip(&p.offsets[1..]) {
                *o = x + d.cell_base;
            }
            for (o, &x) in d.allele_offsets.iter_mut().zip(&p.allele_offsets[1..]) {
                *o = x + d.byte_base;
            }
            d.pos.copy_from_slice(&p.pos);
            d.ilen.copy_from_slice(&p.ilen);
            d.alleles.copy_from_slice(&p.alleles);
            for (o, (_, v)) in d.fields.into_iter().zip(&p.fields) {
                o.copy_from_slice(v);
            }
        };
        dsts.into_par_iter().zip(parts.par_iter()).for_each(fill);
        out
    }

    /// Split pre-sized columns into consecutive runs of `(cells, calls,
    /// allele bytes)`, each with its own slices of every column (after the
    /// shared first entry of the offset columns).
    fn split_mut(&mut self, runs: impl Iterator<Item = (usize, usize, usize)>) -> Vec<Dst<'_>> {
        let mut offsets = &mut self.offsets[1..];
        let mut pos = &mut self.pos[..];
        let mut ilen = &mut self.ilen[..];
        let mut aoff = &mut self.allele_offsets[1..];
        let mut alleles = &mut self.alleles[..];
        let mut fields: Vec<(usize, &mut [u8])> = self
            .fields
            .iter_mut()
            .map(|(w, v)| (*w, &mut v[..]))
            .collect();
        let (mut cell_base, mut byte_base) = (0i64, 0i64);
        runs.map(|(n_cells, n_calls, n_bytes)| {
            let d = Dst {
                cell_base,
                byte_base,
                offsets: take_front(&mut offsets, n_cells),
                pos: take_front(&mut pos, n_calls),
                ilen: take_front(&mut ilen, n_calls),
                allele_offsets: take_front(&mut aoff, n_calls),
                alleles: take_front(&mut alleles, n_bytes),
                fields: fields
                    .iter_mut()
                    .map(|(w, f)| take_front(f, n_calls * *w))
                    .collect(),
            };
            cell_base += n_calls as i64;
            byte_base += n_bytes as i64;
            d
        })
        .collect()
    }

    /// Reorder cells: `parts` hold `order.len()` cells, `per_part` each (the
    /// last may be short), and their `k`-th cell overall becomes cell
    /// `order[k]` of the result. `order` is a permutation.
    fn gather(parts: &[CallsCsr], order: &[u32], per_part: usize) -> Self {
        let n = order.len();
        let mut rank = vec![0u32; n];
        for (k, &i) in order.iter().enumerate() {
            rank[i as usize] = k as u32;
        }
        // Where cell `i` lies: its part and its calls there.
        let src = |i: usize| {
            let k = rank[i] as usize;
            let (p, c) = (&parts[k / per_part], k % per_part);
            (p, p.offsets[c] as usize..p.offsets[c + 1] as usize)
        };
        let bytes = |p: &CallsCsr, r: &Range<usize>| {
            p.allele_offsets[r.start] as usize..p.allele_offsets[r.end] as usize
        };
        let runs: Vec<(usize, usize, usize)> = (0..n.div_ceil(per_part))
            .into_par_iter()
            .map(|t| {
                let cells = t * per_part..((t + 1) * per_part).min(n);
                cells.fold((0, 0, 0), |(nc, calls, nb), i| {
                    let (p, r) = src(i);
                    (nc + 1, calls + r.len(), nb + bytes(p, &r).len())
                })
            })
            .collect();
        let n_calls: usize = runs.iter().map(|r| r.1).sum();
        let mut out = CallsCsr {
            offsets: vec![0; n + 1],
            pos: vec![0; n_calls],
            ilen: vec![0; n_calls],
            allele_offsets: vec![0; n_calls + 1],
            alleles: vec![0; runs.iter().map(|r| r.2).sum()],
            fields: parts.first().map_or(Vec::new(), |p| {
                p.fields
                    .iter()
                    .map(|&(w, _)| (w, vec![0; n_calls * w]))
                    .collect()
            }),
        };
        out.split_mut(runs.into_iter())
            .into_par_iter()
            .enumerate()
            .for_each(|(t, mut d)| {
                let (mut at, mut byte_at) = (0usize, 0usize);
                for c in 0..d.offsets.len() {
                    let (p, r) = src(t * per_part + c);
                    let b = bytes(p, &r);
                    let to = at..at + r.len();
                    d.pos[to.clone()].copy_from_slice(&p.pos[r.clone()]);
                    d.ilen[to.clone()].copy_from_slice(&p.ilen[r.clone()]);
                    let shift = d.byte_base + byte_at as i64 - b.start as i64;
                    for (o, &x) in d.allele_offsets[to.clone()]
                        .iter_mut()
                        .zip(&p.allele_offsets[r.start + 1..r.end + 1])
                    {
                        *o = x + shift;
                    }
                    for (o, (w, v)) in d.fields.iter_mut().zip(&p.fields) {
                        o[to.start * w..to.end * w].copy_from_slice(&v[r.start * w..r.end * w]);
                    }
                    d.alleles[byte_at..byte_at + b.len()].copy_from_slice(&p.alleles[b.clone()]);
                    at = to.end;
                    byte_at += b.len();
                    d.offsets[c] = d.cell_base + at as i64;
                }
            });
        out
    }

    /// [`Self::concat`] on this thread, appending to the first part.
    fn concat_serial(parts: Vec<CallsCsr>, n_cells: usize) -> Self {
        let n_calls: usize = parts.iter().map(|p| p.pos.len()).sum();
        let n_bytes: usize = parts.iter().map(|p| p.alleles.len()).sum();
        let mut parts = parts.into_iter();
        let Some(mut out) = parts.next() else {
            return CallsCsr::with_cells(0, &[]);
        };
        if out.offsets.len() == n_cells + 1 {
            return out;
        }
        out.offsets.reserve(n_cells + 1 - out.offsets.len());
        out.pos.reserve(n_calls - out.pos.len());
        out.ilen.reserve(n_calls - out.ilen.len());
        out.allele_offsets
            .reserve(n_calls + 1 - out.allele_offsets.len());
        out.alleles.reserve(n_bytes - out.alleles.len());
        for p in parts {
            let (cb, ab) = (out.pos.len() as i64, out.alleles.len() as i64);
            out.offsets.extend(p.offsets[1..].iter().map(|&o| o + cb));
            out.allele_offsets
                .extend(p.allele_offsets[1..].iter().map(|&o| o + ab));
            out.pos.extend_from_slice(&p.pos);
            out.ilen.extend_from_slice(&p.ilen);
            out.alleles.extend_from_slice(&p.alleles);
            for ((_, o), (_, v)) in out.fields.iter_mut().zip(&p.fields) {
                o.extend_from_slice(v);
            }
        }
        out
    }
}

/// One task's slices of a [`CallsCsr`] being filled in parallel
/// ([`CallsCsr::split_mut`]).
struct Dst<'a> {
    /// Calls and allele bytes before this run.
    cell_base: i64,
    byte_base: i64,
    offsets: &'a mut [i64],
    pos: &'a mut [i32],
    ilen: &'a mut [i32],
    allele_offsets: &'a mut [i64],
    alleles: &'a mut [u8],
    fields: Vec<&'a mut [u8]>,
}

/// Remove and return the first `n` elements of `s`.
fn take_front<'a, T>(s: &mut &'a mut [T], n: usize) -> &'a mut [T] {
    let (front, rest) = std::mem::take(s).split_at_mut(n);
    *s = rest;
    front
}

/// Output size from which [`CallsCsr::concat`] copies parts in parallel.
const CONCAT_PAR_MIN_BYTES: usize = 4 << 20;

/// Result of [`ContigReader3::query_batch`]: calls and missing records per
/// cell, in cell order (module doc).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchOut3 {
    pub calls: CallsCsr,
    pub missing: CallsCsr,
}

/// Which sites a region `[qs, qe)` selects (names as SVAR2's write-time
/// `regions_overlap`, bcftools `--regions-overlap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Overlap {
    /// The site's reference span overlaps the region (decision 9): `pos <
    /// qe && pos + 1 + del_len > qs`, so a deletion is in every region that
    /// holds its anchor base or a base it removes. The default.
    #[default]
    Variant,
    /// The site's POS (its anchor base) is in `[qs, qe)`. Abutting regions
    /// tiling a contig select each site exactly once; an empty region
    /// selects nothing.
    Pos,
}

/// One site (unioned over callsets by `(pos, class, key)`) of
/// [`ContigReader3::site_counts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiteCount {
    /// 0-based anchor (first REF) base, as in [`Call::pos`].
    pub pos: u32,
    pub class: Class,
    /// SNP: 2-bit code; indel: svar2 u32 key.
    pub key: u32,
    /// Haplotypes of every callset whose site list has the site.
    pub n_listed_haps: u64,
    /// No-calls at the site, summed over every matching chunk row.
    pub n_missing: u64,
}

/// A field read that met inconsistent store bytes: the chunk or callset
/// files disagree with `meta.json` (corruption, or a foreign writer).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldReadError {
    /// A site is missing from its callset site list (so has no INFO row).
    InfoRow { field: String, pos: u32, key: u32 },
    /// A chunk stores fewer FORMAT fields than `meta.json` declares.
    FormatFields {
        chunk_row: u64,
        have: u32,
        want: u32,
    },
    /// A FORMAT value address is outside the chunk's columns.
    FormatValue { field: String, chunk_row: u64 },
}

impl std::fmt::Display for FieldReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InfoRow { field, pos, key } => write!(
                f,
                "SVAR3 INFO {field}: site (pos {pos}, key {key}) is not in the callset site list"
            ),
            Self::FormatFields {
                chunk_row,
                have,
                want,
            } => write!(
                f,
                "SVAR3 chunk row {chunk_row} has {have} FORMAT fields, meta.json needs {want}"
            ),
            Self::FormatValue { field, chunk_row } => write!(
                f,
                "SVAR3 FORMAT {field}: value out of range in chunk row {chunk_row}"
            ),
        }
    }
}

impl std::error::Error for FieldReadError {}

/// A query that could not be answered from the store's bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    /// Chunk or LUT bytes fail validation: corruption after `open`, or a
    /// foreign writer. The message names the bad chunk row or LUT row.
    Corrupt(String),
    /// A field read met files that disagree with `meta.json`.
    Field(FieldReadError),
    /// The store lacks data a query needs (not corruption): e.g. site ids
    /// on a multi-callset store with no declared site-id map.
    Unsupported(String),
}

impl ReadError {
    fn chunk(row: u64, e: ChunkError) -> Self {
        ReadError::Corrupt(format!("SVAR3 chunk row {row} is corrupt: {e}"))
    }
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Corrupt(m) | Self::Unsupported(m) => f.write_str(m),
            Self::Field(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for ReadError {}

impl From<FieldReadError> for ReadError {
    fn from(e: FieldReadError) -> Self {
        ReadError::Field(e)
    }
}

/// One callset's site list on this contig (spec §5.2): `[Snp, Indel]`
/// compact lists (`sites.bin`, [`super::sitelist`]) sorted by `(pos, key)`,
/// plus its hap count.
#[derive(Debug)]
struct CallsetSites {
    n_haps: u64,
    sites: [Bytes; 2],
    layout: [SiteListLayout; 2],
    /// Per `meta.fields` entry: its `info/{name}.bin` (INFO fields only).
    info: Vec<Option<Bytes>>,
    /// Largest `del_len` over the indel list (computed on first use).
    max_del: OnceLock<u32>,
}

impl CallsetSites {
    #[inline]
    fn list(&self, class: Class) -> SiteList<'_> {
        self.layout[class as usize].view(self.sites[class as usize].get())
    }

    fn lists(&self, class: Class, pos: u32, key: u32) -> bool {
        self.row_of(class, pos, key, 0).is_some()
    }

    /// Row of the `dup`-th site with `(pos, key)` in `class`'s list, if
    /// listed.
    fn row_of(&self, class: Class, pos: u32, key: u32, dup: u32) -> Option<usize> {
        self.list(class).row_of(pos, key, dup)
    }

    /// Rows of `class`'s list.
    fn n_rows(&self, class: Class) -> usize {
        self.layout[class as usize].n_rows()
    }

    /// First row of `class`'s list at or after `from` whose POS is `>= pos`.
    fn lower_bound(&self, class: Class, from: usize, pos: u32) -> usize {
        self.list(class).lower_bound(from, pos)
    }

    /// Largest deletion length among the indel sites (over the distinct
    /// keys).
    fn max_del(&self) -> u32 {
        *self.max_del.get_or_init(|| {
            self.list(Class::Indel)
                .dict()
                .map(svar2_codec::deletion_len)
                .max()
                .unwrap_or(0)
        })
    }
}

/// A cached plain-row window as the decoder's view of it.
fn as_window(w: &Option<(usize, cold::PlainRows)>) -> Option<PlainWindow<'_>> {
    w.as_ref()
        .map(|(base, rows)| PlainWindow { base: *base, rows })
}

/// Options of [`ContigReader3::open_with`]. Build with
/// [`OpenOptions3::default`] and the `with_*` setters; fields may be added.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OpenOptions3 {
    /// Check each chunk's CRC-32 the first time it is read (module doc,
    /// "Checksums"). Needs a store with the `chunk_checksum` feature.
    pub verify_checksums: bool,
    /// Decoded-chunk cache for cold chunks ([`ChunkCache`]); hot chunks are
    /// mmapped and never cached. Pass one `Arc` to every contig reader of a
    /// store so its budget is store-wide. The budget bounds the shared
    /// cache only: each concurrent query task also keeps the chunks it is
    /// reading (up to [`VIEW_CACHE_CAP`] = 64 decoded chunks) alive past
    /// eviction, so peak memory can exceed it by that much per concurrent
    /// task.
    pub cache: Arc<ChunkCache>,
    /// How `chunks.bin` pages are pulled in ([`IoMode`]; default
    /// [`IoMode::Prefetch`]).
    pub io: IoMode,
}

impl OpenOptions3 {
    /// Set [`Self::verify_checksums`].
    #[must_use]
    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.verify_checksums = verify;
        self
    }

    /// Set [`Self::cache`].
    #[must_use]
    pub fn with_cache(mut self, cache: Arc<ChunkCache>) -> Self {
        self.cache = cache;
        self
    }

    /// Set [`Self::io`].
    #[must_use]
    pub fn with_io(mut self, io: IoMode) -> Self {
        self.io = io;
        self
    }
}

impl Default for OpenOptions3 {
    fn default() -> Self {
        OpenOptions3 {
            verify_checksums: false,
            cache: Arc::new(ChunkCache::new(512 << 20)),
            io: IoMode::default(),
        }
    }
}

/// The hot bytes of one chunk: borrowed from the mmap (hot rows) or
/// decoded and shared with the cache (cold rows).
#[derive(Debug)]
pub(crate) enum ChunkBytes<'a> {
    Mapped(&'a [u8]),
    Owned(Arc<[u8]>),
}

impl Deref for ChunkBytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            ChunkBytes::Mapped(b) => b,
            ChunkBytes::Owned(a) => a,
        }
    }
}

/// A parsed chunk. For a cold row it also owns the decoded bytes the view
/// borrows, so the view stays valid even after the cache evicts the row.
///
/// The only public way to the view is [`Chunk::view`], which borrows `self`,
/// so nothing derived from it can outlive the decoded bytes. (`view`'s own
/// lifetime is nominally the reader's; for an owned chunk it is really
/// `keep`'s, hence no `Deref`: `ChunkView` is `Copy`.) [`ViewCache`] is the
/// one internal user of the long lifetime: it stores `keep` beside the view.
///
/// ```compile_fail
/// # use genoray_core::svar3::reader::ContigReader3;
/// fn escape(r: &ContigReader3) {
///     // Not `Deref`: the view cannot be copied out of the temporary.
///     let v = *r.chunk_at(0, 0).unwrap().unwrap();
///     let _ = v.n_haps();
/// }
/// ```
///
/// ```compile_fail
/// # use genoray_core::svar3::reader::ContigReader3;
/// fn escape(r: &ContigReader3) {
///     // The view borrows the `Chunk`, which is dropped here.
///     let v = r.chunk_at(0, 0).unwrap().unwrap().view();
///     let _ = v.n_haps();
/// }
/// ```
#[derive(Debug)]
pub struct Chunk<'a> {
    view: ChunkView<'a>,
    keep: Option<Arc<[u8]>>,
}

impl<'a> Chunk<'a> {
    /// The parsed view, borrowed from this `Chunk` (so it, and everything
    /// derived from it, cannot outlive the decoded bytes `Chunk` owns).
    pub fn view(&self) -> ChunkView<'_> {
        self.view
    }

    /// For [`ViewCache`] only, which stores the `Arc` beside the view.
    fn into_parts(self) -> (ChunkView<'a>, Option<Arc<[u8]>>) {
        (self.view, self.keep)
    }
}

/// mmap-backed reader of one contig of an SVAR3 store.
#[derive(Debug)]
pub struct ContigReader3 {
    contig: String,
    chunks: Bytes,
    chunk_offset: Bytes,
    chunk_len: Bytes,
    /// Readahead policy for `chunks.bin` ([`IoMode`]).
    io: IoMode,
    /// Rows recently found resident in the page cache (prefetch).
    warm: prefetch::WarmRows,
    /// `chunk_codec.bin` (one codec id per row), if the store has it; absent
    /// means every chunk is hot.
    chunk_codec: Option<Bytes>,
    /// Decoded cold chunks.
    cache: Arc<ChunkCache>,
    /// This reader's owner id in `cache`.
    cache_owner: u32,
    /// Process-unique, never reused (unlike the reader's address): keys
    /// [`HapOut`]'s cached views to the reader whose maps they borrow.
    reader_id: u64,
    ploidy: u8,
    /// Per FORMAT field: stored as float (what codec H needs).
    format_is_float: Vec<bool>,
    /// `chunk_crc32.bin`, if the store has it.
    chunk_crc: Option<Bytes>,
    /// Verify chunks on first validation ([`OpenOptions3`]).
    verify: bool,
    lut: Bytes,
    lut_offsets: Bytes,
    /// Rows per block in the chunk index (decision 1).
    block_ntiles: Vec<u32>,
    /// First chunk-index row of each block.
    block_row_start: Vec<u64>,
    /// Exclusive end global hap of each block (cumulative `n_haps`).
    block_hap_end: Vec<u32>,
    tile_size: u32,
    callsets: Vec<CallsetSites>,
    /// Callset of each block.
    block_callset: Vec<u32>,
    /// `meta.fields`, and per field its item size and (FORMAT only) index
    /// among the chunks' FORMAT fields.
    fields: Vec<ResolvedField>,
    field_layout: Vec<(usize, Option<u32>)>,
    /// Rows of `lut_offsets` (`n_long + 1`, or 0 when absent).
    n_lut_offsets: usize,
    /// `ilen_prefix.bin` and `ilen_prefix_dir.bin` (spec §5.6), if the
    /// store has them, and the directory row of each block's first row
    /// (layout.rs).
    ilen_prefix: Option<(Bytes, Bytes)>,
    ilen_prefix_start: Vec<u64>,
    /// Per chunk row: has [`ChunkView::parse`] fully validated it? Later
    /// reads of the row use [`ChunkView::parse_prevalidated`], skipping the
    /// O(sites) checks that dominate a warm parse. Atomic flags, so the
    /// reader stays `Sync` across rayon workers without a lock; two threads
    /// racing on a row both validate it, which is harmless.
    validated: RowBits,
    /// Per chunk row, allocated on first use: one bit per local hap, set once
    /// [`ContigReader3::slab_tile`] has validated that hap's sparse lists in
    /// full (`ChunkView::run_has_finish`), so later probes of it gallop
    /// (`ChunkView::run_has_trusted`). Nothing is allocated up front: a row
    /// costs `n_haps / 8` bytes (plus a map entry) once a slab touches it.
    hap_validated: RwLock<std::collections::HashMap<u32, Arc<[AtomicU64]>>>,
    /// Per row: set by the row's first dictionary slab. The first slab decodes
    /// only the probed sites of each pattern; later slabs fill and use
    /// the store-wide cached pattern masks ([`ChunkCache::get_or_insert_masks`]),
    /// which pays for itself only when a pattern is reused.
    pat_warm: RowBits,
    /// Multi-callset stores: the site-id map for the store's callset count
    /// (`site_ids/{n}.bin`, [`super::site_ids`]), if written.
    site_ids: Option<(Bytes, SiteIdLayout)>,
    /// Multi-callset store without the `site_ids_map` feature whose map
    /// file exists anyway (appended by a build that wrote maps before the
    /// feature was declared): never used, only named in the id error.
    site_ids_undeclared: bool,
}

/// One selected field, resolved for a query.
#[derive(Clone, Copy)]
struct Sel<'r> {
    field: &'r ResolvedField,
    itemsize: usize,
    /// FORMAT index in the chunk, or `None` for INFO.
    fmt: Option<u32>,
    meta_idx: usize,
}

/// What one hap query returns.
#[derive(Clone, Copy)]
struct How {
    want_missing: bool,
    overlap: Overlap,
    /// Decode ALT bytes (`false`: `Call::alt` is empty, `ilen` still set).
    alleles: bool,
    /// Look up each call's site id into `HapOut::{call,missing}_ids`
    /// (`Call::fidx` indexes them; no fields then).
    ids: bool,
}

/// Is a site at `pos` deleting `del_len` bases in `[qs, qe)` under `overlap`?
#[inline]
fn site_in(overlap: Overlap, pos: u64, del_len: u32, qs: u32, qe: u32) -> bool {
    match overlap {
        Overlap::Variant => pos < qe as u64 && pos + 1 + del_len as u64 > qs as u64,
        Overlap::Pos => pos >= qs as u64 && pos < qe as u64,
    }
}

impl ContigReader3 {
    /// Open `contig` of the store at `store` described by `meta`, with
    /// default [`OpenOptions3`] (no checksum verification).
    pub fn open(store: &Path, contig: &str, meta: &Meta3) -> io::Result<Self> {
        Self::open_with(store, contig, meta, OpenOptions3::default())
    }

    /// [`Self::open`] with options. `verify_checksums` on a store without
    /// the `chunk_checksum` feature is an `InvalidInput` error.
    pub fn open_with(
        store: &Path,
        contig: &str,
        meta: &Meta3,
        opts: OpenOptions3,
    ) -> io::Result<Self> {
        if meta.tile_size == 0 {
            return Err(invalid("meta.json tile_size is 0"));
        }
        let committed = meta.committed.get(contig).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("contig {contig:?} is not in the SVAR3 store"),
            )
        })?;
        let p = Paths3::new(store, contig);

        let n_blocks = meta.blocks.len();
        let ntiles_bytes = Bytes::open(&p.block_ntiles_bin(), committed.block_ntiles)?;
        let raw = ntiles_bytes.get();
        // One entry per block of the store (a block with no tiles on this
        // contig has an explicit 0); any other count is meta/file disagreement.
        if raw.len() != 4 * n_blocks {
            return Err(invalid(format!(
                "block_ntiles.bin of {contig} has {} bytes for {n_blocks} blocks",
                raw.len()
            )));
        }
        let block_ntiles: Vec<u32> = (0..n_blocks).map(|i| rd_u32(raw, i)).collect();

        let mut block_row_start = Vec::with_capacity(n_blocks);
        let mut rows = 0u64;
        for &n in &block_ntiles {
            block_row_start.push(rows);
            rows += n as u64;
        }
        let mut block_hap_end = Vec::with_capacity(n_blocks);
        let mut haps = 0u32;
        for b in &meta.blocks {
            haps = haps
                .checked_add(b.n_haps)
                .ok_or_else(|| invalid("more than u32::MAX haplotypes"))?;
            block_hap_end.push(haps);
        }

        if committed.chunk_offset != rows * 8 || committed.chunk_len != rows * 4 {
            return Err(invalid(format!(
                "chunk index of {contig} ({} / {} bytes) does not match {rows} rows",
                committed.chunk_offset, committed.chunk_len
            )));
        }
        let lut_offsets = Bytes::open(&p.long_allele_offsets_bin(), committed.long_allele_offsets)?;
        if lut_offsets.len % 8 != 0 {
            return Err(invalid(format!(
                "long_allele_offsets.bin of {contig} is not whole u64s"
            )));
        }
        let chunks = Bytes::open(&p.chunks_bin(), committed.chunks)?;
        let chunk_offset = Bytes::open(&p.chunk_offset_bin(), committed.chunk_offset)?;
        let chunk_len = Bytes::open(&p.chunk_len_bin(), committed.chunk_len)?;
        let has_crc = meta.has_chunk_checksum();
        if has_crc && committed.chunk_crc32 != Some(rows * 4) {
            return Err(invalid(format!(
                "chunk_crc32.bin of {contig} ({:?} committed bytes) does not match {rows} rows",
                committed.chunk_crc32
            )));
        }
        if opts.verify_checksums && !has_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this store has no chunk checksums (feature 'chunk_checksum' absent); \
                 re-convert to add them, or open without verification",
            ));
        }
        let codec_file = match std::fs::metadata(p.chunk_codec_bin()) {
            Ok(m) if m.len() == rows => Some(Bytes::open(&p.chunk_codec_bin(), rows)?),
            Ok(m) => {
                return Err(invalid(format!(
                    "chunk_codec.bin of {contig} has {} bytes for {rows} rows",
                    m.len()
                )));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(e),
        };
        // Mapped whenever present (no page is touched unless verifying).
        let chunk_crc = if has_crc {
            Some(Bytes::open(&p.chunk_crc32_bin(), rows * 4)?)
        } else {
            None
        };
        // One pass over the chunk index. Every non-empty chunk must lie
        // inside the committed chunks.bin, so queries never index past it;
        // every codec id must be declared (`cold_chunks`) and sit on a
        // non-empty row (the writer stores an empty chunk as hot, 0).
        let cold = meta.has_cold_chunks();
        let (offs, lens) = (chunk_offset.get(), chunk_len.get());
        let codecs = codec_file.as_ref().map(Bytes::get);
        for r in 0..rows as usize {
            let len = rd_u32(lens, r) as u64;
            if let Some(&c) = codecs.and_then(|c| c.get(r))
                && c != 0
            {
                if !cold {
                    return Err(invalid(format!(
                        "chunk_codec.bin of {contig} has codec id {c} at row {r} but the \
                         store does not declare the 'cold_chunks' feature"
                    )));
                }
                if len == 0 {
                    return Err(invalid(format!(
                        "chunk_codec.bin of {contig} has codec id {c} at empty row {r}"
                    )));
                }
            }
            let in_bounds = rd_u64(offs, r)
                .checked_add(len)
                .is_some_and(|end| end <= chunks.len as u64);
            if len > 0 && !in_bounds {
                return Err(invalid(format!(
                    "chunk index row {r} of {contig} runs past the committed chunks.bin \
                     ({} bytes)",
                    chunks.len
                )));
            }
        }
        let chunk_codec = codec_file;
        let mut field_layout = Vec::with_capacity(meta.fields.len());
        let mut n_fmt = 0u32;
        for f in &meta.fields {
            let w = f
                .dtype
                .width_bytes()
                .ok_or_else(|| invalid(format!("field {} has no concrete dtype", f.name)))?;
            let fmt = (f.category == FieldCategory::Format).then(|| {
                n_fmt += 1;
                n_fmt - 1
            });
            field_layout.push((w, fmt));
        }
        // `ilen_prefix`: block b has (block_ntiles[b] + 1) packed rows of
        // n_haps(b) values, one directory entry each.
        let mut ilen_prefix_start = Vec::with_capacity(n_blocks);
        let mut rows_ip = 0u64;
        for &n in &block_ntiles {
            ilen_prefix_start.push(rows_ip);
            rows_ip += n as u64 + 1;
        }
        let ilen_prefix = match (committed.ilen_prefix, committed.ilen_prefix_dir) {
            (Some(_), None) => {
                return Err(invalid(format!(
                    "ilen_prefix.bin of {contig} is the pre-release raw i32 layout (no \
                     ilen_prefix_dir.bin); re-convert this SVAR3 store"
                )));
            }
            (Some(len), Some(dir_len)) => {
                let want = rows_ip * super::ilen_prefix::DIR_ENTRY as u64;
                if dir_len != want {
                    return Err(invalid(format!(
                        "ilen_prefix_dir.bin of {contig} has {dir_len} committed bytes, \
                         expected {want}"
                    )));
                }
                let data = Bytes::open(&p.ilen_prefix_bin(), len)?;
                let dir = Bytes::open(&p.ilen_prefix_dir_bin(), dir_len)?;
                let mut e = dir
                    .get()
                    .as_chunks::<{ super::ilen_prefix::DIR_ENTRY }>()
                    .0
                    .iter();
                for (b, &n) in block_ntiles.iter().enumerate() {
                    for t in 0..=n {
                        let entry = e.next().expect("length checked above");
                        super::ilen_prefix::check_entry(entry, meta.blocks[b].n_haps, len)
                            .map_err(|m| {
                                invalid(format!("ilen_prefix of {contig} block {b} tile {t}: {m}"))
                            })?;
                    }
                }
                Some((data, dir))
            }
            (None, _) => None,
        };
        let mut callsets = Vec::with_capacity(meta.callsets.len());
        for (i, cs) in meta.callsets.iter().enumerate() {
            let blocks = meta
                .blocks
                .get(cs.first_block as usize..(cs.first_block + cs.n_blocks) as usize)
                .ok_or_else(|| invalid(format!("callset {i} blocks are out of range")))?;
            let open_col = |path: std::path::PathBuf| -> io::Result<Bytes> {
                let len = std::fs::metadata(&path)?.len();
                Bytes::open(&path, len)
            };
            let open_sites = |c| {
                let zst = p.callset_sites_zst(i, c);
                if !meta.has_cold_chunks() && zst.exists() {
                    return Err(invalid(format!(
                        "{} exists but the store does not declare the 'cold_chunks' feature",
                        zst.display()
                    )));
                }
                Bytes::open_sites(&p.callset_sites_bin(i, c), &zst)
            };
            let sites =
                match open_sites(Class::Snp).and_then(|s| Ok([s, open_sites(Class::Indel)?])) {
                    Ok(s) => s,
                    Err(e)
                        if e.kind() == io::ErrorKind::NotFound
                            && p.callset_class_dir(i, Class::Snp).join("pos.bin").exists() =>
                    {
                        return Err(invalid(format!(
                            "callset {i} of {contig} uses the pre-release raw site list \
                         (pos.bin/key.bin); re-convert this SVAR3 store"
                        )));
                    }
                    Err(e) => return Err(e),
                };
            let mut layout = [SiteListLayout::default(); 2];
            for c in 0..2 {
                layout[c] = SiteListLayout::parse(sites[c].get())
                    .map_err(|e| invalid(format!("callset {i} site list of {contig}: {e}")))?;
            }
            let n_rows = layout[0].n_rows() + layout[1].n_rows();
            let mut info = Vec::with_capacity(meta.fields.len());
            for (f, &(w, fmt)) in meta.fields.iter().zip(&field_layout) {
                if fmt.is_some() {
                    info.push(None);
                    continue;
                }
                let b = open_col(p.callset_info_bin(i, &f.name))?;
                if b.len != n_rows * w {
                    return Err(invalid(format!(
                        "callset {i} INFO {} of {contig} has {} bytes for {n_rows} sites",
                        f.name, b.len
                    )));
                }
                info.push(Some(b));
            }
            callsets.push(CallsetSites {
                n_haps: blocks.iter().map(|b| b.n_haps as u64).sum(),
                sites,
                layout,
                info,
                max_del: OnceLock::new(),
            });
        }
        let site_ids = if callsets.len() > 1 && meta.has_site_ids_map() {
            let path = p.site_ids_bin(callsets.len());
            // NotFound from either call is an absent map (only id queries
            // fail): an append may delete this count's map between them
            // once it commits a wider meta.json.
            match std::fs::metadata(&path).and_then(|m| Bytes::open(&path, m.len())) {
                Ok(b) => {
                    let want: Vec<[usize; 2]> = callsets
                        .iter()
                        .map(|c| [c.n_rows(Class::Snp), c.n_rows(Class::Indel)])
                        .collect();
                    let l = SiteIdLayout::parse(b.get(), &want)
                        .map_err(|e| invalid(format!("{}: {e}", path.display())))?;
                    Some((b, l))
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        let site_ids_undeclared = callsets.len() > 1
            && !meta.has_site_ids_map()
            && p.site_ids_bin(callsets.len()).exists();
        let reader = ContigReader3 {
            io: opts.io,
            warm: prefetch::WarmRows::default(),
            site_ids,
            site_ids_undeclared,
            contig: contig.to_string(),
            callsets,
            chunks,
            chunk_offset,
            chunk_len,
            chunk_codec,
            cache_owner: opts.cache.register(),
            reader_id: NEXT_READER_ID.fetch_add(1, Ordering::Relaxed),
            cache: opts.cache.clone(),
            ploidy: u8::try_from(meta.ploidy).map_err(|_| invalid("ploidy above 255"))?,
            format_is_float: meta
                .fields
                .iter()
                .filter(|f| f.category == FieldCategory::Format)
                .map(|f| matches!(f.dtype, StorageDtype::F16 | StorageDtype::F32))
                .collect(),
            chunk_crc,
            verify: opts.verify_checksums,
            lut: Bytes::open(&p.long_alleles_bin(), committed.long_alleles)?,
            n_lut_offsets: lut_offsets.len / 8,
            lut_offsets,
            block_ntiles,
            block_row_start,
            block_hap_end,
            tile_size: meta.tile_size,
            block_callset: meta.blocks.iter().map(|b| b.callset).collect(),
            fields: meta.fields.clone(),
            field_layout,
            ilen_prefix,
            ilen_prefix_start,
            validated: RowBits::new(rows as usize),
            hap_validated: RwLock::default(),
            pat_warm: RowBits::new(rows as usize),
        };
        if reader.prefetching() {
            // Advice is best effort (like every other prefetch hint).
            let _ = reader.advise_chunks_random(true);
        }
        Ok(reader)
    }

    /// The row's per-hap validation memo (`n_local` bits), created on first
    /// use. Racing threads get the same table.
    fn hap_memo(&self, row: u32, n_local: u32) -> Arc<[AtomicU64]> {
        let table = |m: &std::collections::HashMap<u32, Arc<[AtomicU64]>>| m.get(&row).cloned();
        if let Some(t) = table(&self.hap_validated.read().unwrap_or_else(|e| e.into_inner())) {
            return t;
        }
        let mut w = self
            .hap_validated
            .write()
            .unwrap_or_else(|e| e.into_inner());
        w.entry(row)
            .or_insert_with(|| {
                (0..(n_local as usize).div_ceil(64))
                    .map(|_| AtomicU64::new(0))
                    .collect()
            })
            .clone()
    }

    /// Whether the store has `ilen_prefix.bin` (written with
    /// `ilen_prefix=True`).
    pub fn has_ilen_prefix(&self) -> bool {
        self.ilen_prefix.is_some()
    }

    /// Summed `ilen` of global hap `hap`'s calls starting in tiles `< tile`
    /// (spec §5.6; see layout.rs). Any `tile` is valid: past the hap's block's
    /// last tile it is the hap's total. `None` when the store has no
    /// `ilen_prefix.bin`. Panics if `hap >= n_haps()`.
    pub fn ilen_prefix(&self, tile: u32, hap: u32) -> Option<i32> {
        let (data, dir) = self.ilen_prefix.as_ref()?;
        let (b, local) = self.locate(hap);
        let t = tile.min(self.block_ntiles[b]) as u64;
        let at = (self.ilen_prefix_start[b] + t) as usize * super::ilen_prefix::DIR_ENTRY;
        // In range and checked at open.
        let e = &dir.get()[at..at + super::ilen_prefix::DIR_ENTRY];
        Some(super::ilen_prefix::get(e, data.get(), local))
    }

    /// `meta.fields` of the store this reader was opened on.
    pub fn fields(&self) -> &[ResolvedField] {
        &self.fields
    }

    /// Item size of each of `fields` (indices into [`Self::fields`]).
    /// Panics on an index out of range.
    pub fn field_itemsizes(&self, fields: &[usize]) -> Vec<usize> {
        fields.iter().map(|&i| self.field_layout[i].0).collect()
    }

    fn selection(&self, fields: &[usize]) -> Vec<Sel<'_>> {
        fields
            .iter()
            .map(|&i| {
                assert!(i < self.fields.len(), "field {i} out of range");
                let (itemsize, fmt) = self.field_layout[i];
                Sel {
                    field: &self.fields[i],
                    itemsize,
                    fmt,
                    meta_idx: i,
                }
            })
            .collect()
    }

    /// Every callset's listed site positions on this contig, SNP rows then
    /// indel rows per callset, in callset order (each class sorted).
    pub fn site_positions(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for cs in &self.callsets {
            for c in [Class::Snp, Class::Indel] {
                out.extend(cs.list(c).decode_pairs().into_iter().map(|(pos, _)| pos));
            }
        }
        out
    }

    /// Total haplotypes over all blocks.
    pub fn n_haps(&self) -> u32 {
        self.block_hap_end.last().copied().unwrap_or(0)
    }

    pub fn tile_size(&self) -> u32 {
        self.tile_size
    }

    /// Chunk-index rows (tiles) of block `b` on this contig (spec §6).
    /// Panics if `b` is out of range.
    pub fn block_ntiles(&self, b: usize) -> u32 {
        self.block_ntiles[b]
    }

    /// Parsed chunk of `(block, tile)`, or `None` if it is empty (including
    /// `tile >= block_ntiles(block)`). Panics if `block` is out of range.
    pub fn chunk_at(&self, block: usize, tile: u32) -> Result<Option<Chunk<'_>>, ReadError> {
        if tile >= self.block_ntiles[block] {
            return Ok(None);
        }
        self.chunk(self.block_row_start[block] + tile as u64)
    }

    /// Callset `c`'s compact site list of `class` on this contig (sorted by
    /// `(pos, key)`). Panics if `c` is out of range.
    pub fn callset_sites(&self, c: usize, class: Class) -> SiteList<'_> {
        self.callsets[c].list(class)
    }

    /// Largest deletion length in callset `c`'s indel list.
    pub fn callset_max_del(&self, c: usize) -> u32 {
        self.callsets[c].max_del()
    }

    /// Callset `c`'s `info/{name}.bin` bytes for `meta.fields[field]`
    /// (`None` for a FORMAT field): SNP rows then indel rows, in the
    /// field's resolved dtype.
    pub fn callset_info_bytes(&self, c: usize, field: usize) -> Option<&[u8]> {
        self.callsets[c].info[field].as_ref().map(Bytes::get)
    }

    /// (block, local hap) of global hap `hap`. Panics if out of range.
    fn locate(&self, hap: u32) -> (usize, u32) {
        let b = self.block_hap_end.partition_point(|&e| e <= hap);
        assert!(
            b < self.block_hap_end.len(),
            "hap {hap} out of range (store has {} haps)",
            self.n_haps()
        );
        let start = if b == 0 { 0 } else { self.block_hap_end[b - 1] };
        (b, hap - start)
    }

    /// Rows of the chunk index.
    pub(crate) fn n_rows(&self) -> u64 {
        self.validated.len() as u64
    }

    /// (block, tile) of chunk-index `row`. Panics if out of range.
    pub(crate) fn row_loc(&self, row: u64) -> (usize, u64) {
        let b = self.block_row_start.partition_point(|&s| s <= row) - 1;
        (b, row - self.block_row_start[b])
    }

    /// How the stored bytes of chunk-index `row` are coded. An id this build
    /// does not know (including the reserved 3) is [`ReadError::Corrupt`]
    /// naming it.
    pub fn chunk_codec(&self, row: u64) -> Result<Codec, ReadError> {
        let Some(c) = &self.chunk_codec else {
            return Ok(Codec::Hot);
        };
        let id = c.get()[row as usize];
        Codec::try_from(id).map_err(|id| {
            ReadError::Corrupt(format!(
                "SVAR3 chunk row {row} has unknown codec id {id} (this genoray reads 0..=2)"
            ))
        })
    }

    /// The codec context of chunk-index `row`: its callset's site lists and
    /// what the store knows about the chunk's tile.
    pub(crate) fn row_ctx(&self, row: u64) -> HCtx<'_> {
        let (b, t) = self.row_loc(row);
        let cs = &self.callsets[self.block_callset[b] as usize];
        HCtx {
            snp: cs.list(Class::Snp),
            indel: cs.list(Class::Indel),
            snp_rows: None,
            indel_rows: None,
            tile_start: (t * self.tile_size as u64) as u32,
            ploidy: self.ploidy,
            format_is_float: &self.format_is_float,
        }
    }

    /// The part of `class`'s site list (of the callset owning `row`) that
    /// `row`'s tile can reference, as plain `(pos, key)` rows kept in the
    /// shared cache: positions in `[tile_start - lookback, tile_end)`, where
    /// `lookback` covers the deletions that reach into the tile (the longest
    /// deletion, at most one tile). Returns the window's first row and its
    /// rows, or `None` when the decoder should read the compact list: the
    /// window is empty, over the plain share, being built by another task
    /// (waited for, see [`ChunkCache`]), or evicted and its compact-read
    /// demand since still below [`cold::REBUILD_DEMAND`] x its size. Rows
    /// outside the window (a deletion longer than the lookback) are read
    /// compact by the decoder, so a window never changes the decoded bytes.
    ///
    /// Built serially on purpose, and at most one tile wide (milliseconds).
    /// Deadlock pattern to avoid: an initializer that runs `par_iter` (or
    /// anything that needs the rayon pool) while the pool's other workers
    /// wait on the same entry: no worker is left to run the nested tasks.
    /// Decode workers call this, so the builder must not use rayon.
    /// `demand`: the stored size of the chunk being decoded (rebuild
    /// admission, see [`ChunkCache::get_or_insert_plain`]).
    fn plain_rows(&self, row: u64, class: Class, demand: u64) -> Option<(usize, cold::PlainRows)> {
        let (b, t) = self.row_loc(row);
        let j = self.block_callset[b] as usize;
        let l = self.callsets[j].list(class);
        let tile_size = self.tile_size as u64;
        let (start, end) = (t * tile_size, (t + 1) * tile_size);
        let lookback = match class {
            Class::Snp => 0,
            Class::Indel => (self.callsets[j].max_del() as u64).min(tile_size),
        };
        let clamp = |x: u64| u32::try_from(x).unwrap_or(u32::MAX);
        let lo = l.lower_bound(0, clamp(start.saturating_sub(lookback)));
        let hi = l.lower_bound(lo, clamp(end));
        let bytes = ((hi - lo) * std::mem::size_of::<(u32, u32)>()) as u64;
        if bytes == 0 {
            return None;
        }
        self.cache
            .get_or_insert_plain(
                cold::plain_key(self.cache_owner, j * 2 + class as usize, t),
                bytes,
                demand,
                || l.decode_pairs_in(lo..hi),
            )
            .map(|rows| (lo, rows))
    }

    /// The hot bytes of the chunk at `row` (empty for an empty chunk): the
    /// mmapped span for a hot row, else the decoded bytes (cached).
    pub(crate) fn hot_chunk(&self, row: u64) -> Result<ChunkBytes<'_>, ReadError> {
        let stored = self.chunk_bytes(row)?;
        if stored.is_empty() {
            return Ok(ChunkBytes::Mapped(stored));
        }
        let codec = self.chunk_codec(row)?;
        if codec == Codec::Hot {
            return Ok(ChunkBytes::Mapped(stored));
        }
        self.cache
            .get_or_insert((self.cache_owner, row), || {
                match codec {
                    Codec::Z => z_decode(stored),
                    Codec::H => {
                        let demand = stored.len() as u64;
                        let (snp, indel) = (
                            self.plain_rows(row, Class::Snp, demand),
                            self.plain_rows(row, Class::Indel, demand),
                        );
                        let ctx = HCtx {
                            snp_rows: as_window(&snp),
                            indel_rows: as_window(&indel),
                            ..self.row_ctx(row)
                        };
                        h_decode(stored, &ctx)
                    }
                    Codec::Hot => unreachable!("hot rows return above"),
                }
                .map_err(|e| ReadError::chunk(row, e))
            })
            .map(ChunkBytes::Owned)
    }

    /// The stored bytes of the chunk at `row` (empty for an empty chunk).
    pub(crate) fn chunk_bytes(&self, row: u64) -> Result<&[u8], ReadError> {
        let r = row as usize;
        let len = rd_u32(self.chunk_len.get(), r) as usize;
        if len == 0 {
            return Ok(&[]);
        }
        let off = rd_u64(self.chunk_offset.get(), r) as usize;
        off.checked_add(len)
            .and_then(|end| self.chunks.get().get(off..end))
            .ok_or_else(|| {
                ReadError::Corrupt(format!("SVAR3 chunk row {row} runs past chunks.bin"))
            })
    }

    /// Check `bytes` (chunk `row`) against its stored CRC-32 in `crc`.
    fn check_crc(&self, crc: &[u8], row: u64, bytes: &[u8]) -> Result<(), ReadError> {
        let want = rd_u32(crc, row as usize);
        let got = if bytes.is_empty() {
            0
        } else {
            crc32fast::hash(bytes)
        };
        if got == want {
            return Ok(());
        }
        let (b, t) = self.row_loc(row);
        Err(ReadError::Corrupt(format!(
            "SVAR3 chunk checksum mismatch in contig {:?} block {b} tile {t} (chunk row \
             {row}): stored {want:#010x}, computed {got:#010x}; the store is corrupt",
            self.contig
        )))
    }

    /// Check the hot bytes of chunk `row` against `chunk_crc32.bin`, if the
    /// store has it (whatever the open options).
    #[cfg(feature = "conversion")]
    pub(crate) fn check_hot_crc(&self, row: u64, hot: &[u8]) -> Result<(), ReadError> {
        match &self.chunk_crc {
            Some(crc) => self.check_crc(crc.get(), row, hot),
            None => Ok(()),
        }
    }

    /// Whether the store has per-chunk checksums (feature
    /// `chunk_checksum`).
    pub fn has_chunk_checksums(&self) -> bool {
        self.chunk_crc.is_some()
    }

    /// Check every chunk of the contig against its CRC-32, in parallel,
    /// whatever the open options. Returns the number of non-empty chunks
    /// checked. Errors: `InvalidInput` if the store has no checksums,
    /// `InvalidData` naming the first (lowest-row) bad chunk.
    pub fn verify_checksums(&self) -> io::Result<u64> {
        let Some(crc) = &self.chunk_crc else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "this store has no chunk checksums (feature 'chunk_checksum' absent); \
                 re-convert to add them",
            ));
        };
        let crc = crc.get();
        let rows = self.n_rows();
        // File order, one batch ahead: the scan is sequential over the file.
        let batches = self.row_batches(VERIFY_BATCH_BYTES);
        // Every batch is scanned so the lowest bad row is the one reported.
        let mut bad: Option<(u64, ReadError)> = None;
        for (i, batch) in batches.iter().enumerate() {
            if i == 0 {
                self.prefetch_rows(batch);
            }
            if let Some(next) = batches.get(i + 1) {
                self.prefetch_rows(next);
            }
            let found = batch
                .par_iter()
                .with_min_len(64)
                .filter_map(|&row| {
                    self.hot_chunk(row)
                        .and_then(|b| self.check_crc(crc, row, &b))
                        .err()
                        .map(|e| (row, e))
                })
                .min_by_key(|(row, _)| *row);
            bad = match (bad, found) {
                (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                (a, b) => a.or(b),
            };
        }
        if let Some((_, e)) = bad {
            return Err(invalid(e.to_string()));
        }
        Ok((0..rows as usize)
            .filter(|&r| rd_u32(self.chunk_len.get(), r) > 0)
            .count() as u64)
    }

    /// Parsed chunk at chunk-index `row`, or `None` for an empty chunk.
    fn chunk(&self, row: u64) -> Result<Option<Chunk<'_>>, ReadError> {
        let r = row as usize;
        let hot = self.hot_chunk(row)?;
        if hot.is_empty() {
            // An empty row's stored CRC is 0, so a zeroed `chunk_len` entry
            // (which would hide a chunk) is caught too. One u32 read; empty
            // rows have no memo flag to skip it.
            if self.verify
                && let Some(crc) = &self.chunk_crc
            {
                self.check_crc(crc.get(), row, &hot)?;
            }
            return Ok(None);
        }
        // Committed bytes never change under a reader (see `Bytes::open`),
        // so a row that passed full validation once needs only the O(1)
        // structural parse. The CRC covers the hot bytes (rebuilt ones for
        // a cold row).
        let prevalidated = self.validated.get(r);
        if !prevalidated
            && self.verify
            && let Some(crc) = &self.chunk_crc
        {
            self.check_crc(crc.get(), row, &hot)?;
        }
        fn parse(b: &[u8], prevalidated: bool) -> Result<ChunkView<'_>, ChunkError> {
            if prevalidated {
                ChunkView::parse_prevalidated(b)
            } else {
                ChunkView::parse(b)
            }
        }
        let err = |e| ReadError::chunk(row, e);
        let chunk = match hot {
            ChunkBytes::Mapped(b) => Chunk {
                view: parse(b, prevalidated).map_err(err)?,
                keep: None,
            },
            ChunkBytes::Owned(keep) => {
                // SAFETY: the slice is `keep`'s heap bytes, which the returned
                // `Chunk` owns and which never move (see `Chunk`).
                let bytes: &[u8] = unsafe { &*std::ptr::from_ref::<[u8]>(&keep) };
                let view = parse(bytes, prevalidated).map_err(err)?;
                Chunk {
                    view,
                    keep: Some(keep),
                }
            }
        };
        if !prevalidated {
            self.validated.set(r);
        }
        Ok(Some(chunk))
    }

    /// Long allele `row` of the LUT.
    fn lut_allele(&self, row: u32) -> Result<&[u8], ReadError> {
        let r = row as usize;
        if r + 1 >= self.n_lut_offsets {
            return Err(ReadError::Corrupt(format!(
                "SVAR3 long-allele row {row} out of range"
            )));
        }
        let offs = self.lut_offsets.get();
        let (a, b) = (rd_u64(offs, r) as usize, rd_u64(offs, r + 1) as usize);
        self.lut.get().get(a..b).ok_or_else(|| {
            ReadError::Corrupt(format!("SVAR3 long-allele row {row} runs past the LUT"))
        })
    }

    /// (ilen, ALT) of a site's key, as in [`Call`]. `Err` if a LUT key
    /// names a row the LUT does not hold.
    pub fn alt_of(&self, class: Class, key: u32) -> Result<(i32, AltRef<'_>), ReadError> {
        self.decode(class, key)
    }

    /// (ilen, ALT) of a site's key.
    #[inline]
    fn decode(&self, class: Class, key: u32) -> Result<(i32, AltRef<'_>), ReadError> {
        let mut buf = [0u8; MAX_INLINE_ALT_LEN];
        Ok(match class {
            Class::Snp => {
                buf[0] = decode_snp_2bit(key as u8);
                (0, AltRef::Inline(buf, 1))
            }
            // Same lanes as `svar2_codec::decode_key`, without its per-call
            // allocation: bit 0 = LUT row, then bit 31 = pure DEL, else
            // inline ALT.
            Class::Indel if key & 1 == 1 => {
                let alt = self.lut_allele(key >> 1)?;
                (alt.len() as i32 - 1, AltRef::Lut(alt))
            }
            Class::Indel if (key as i32) < 0 => ((key as i32) >> 1, AltRef::Inline(buf, 0)),
            Class::Indel => {
                let n = decode_alt_inline_into(key, &mut buf);
                (n as i32 - 1, AltRef::Inline(buf, n as u8))
            }
        })
    }

    /// `ilen` of a site's key as [`Self::decode`] gives it, without reading
    /// allele bytes. `Err` exactly when `decode` would be.
    #[inline]
    fn ilen_of(&self, class: Class, key: u32) -> Result<i32, ReadError> {
        Ok(match class {
            Class::Snp => 0,
            Class::Indel if key & 1 == 1 => {
                let row = key >> 1;
                let r = row as usize;
                if r + 1 >= self.n_lut_offsets {
                    return Err(ReadError::Corrupt(format!(
                        "SVAR3 long-allele row {row} out of range"
                    )));
                }
                let offs = self.lut_offsets.get();
                let (a, b) = (rd_u64(offs, r), rd_u64(offs, r + 1));
                if a > b || b > self.lut.len as u64 {
                    return Err(ReadError::Corrupt(format!(
                        "SVAR3 long-allele row {row} runs past the LUT"
                    )));
                }
                (b - a) as i32 - 1
            }
            Class::Indel if (key as i32) < 0 => (key as i32) >> 1,
            // As `decode_alt_inline_into`: the length field, clamped.
            Class::Indel => ((key >> ILEN_SHIFT) as usize + 1).min(MAX_INLINE_ALT_LEN) as i32 - 1,
        })
    }

    /// Calls (and, if `want_missing`, missing records) of global hap `hap`
    /// overlapping `[qs, qe)`, into `out` (cleared first). See the module
    /// doc for the overlap and dedup rules and the output order. Panics if
    /// `hap >= n_haps()`; corrupt store bytes give [`ReadError::Corrupt`].
    pub fn query_hap<'a>(
        &'a self,
        hap: u32,
        qs: u32,
        qe: u32,
        want_missing: bool,
        out: &mut HapOut<'a>,
    ) -> Result<(), ReadError> {
        self.query_hap_fields(hap, qs, qe, want_missing, &[], out)
    }

    /// [`Self::query_hap`], also reading `fields` (indices into
    /// [`Self::fields`]) for every call into `out.field_vals`. Panics on a
    /// field index out of range; store bytes inconsistent with `meta.json`
    /// give [`ReadError::Field`].
    pub fn query_hap_fields<'a>(
        &'a self,
        hap: u32,
        qs: u32,
        qe: u32,
        want_missing: bool,
        fields: &[usize],
        out: &mut HapOut<'a>,
    ) -> Result<(), ReadError> {
        let sel = self.selection(fields);
        let how = How {
            want_missing,
            overlap: Overlap::Variant,
            alleles: true,
            ids: false,
        };
        self.query_hap_sel(hap, qs, qe, how, &sel, out)
    }

    /// [`Self::query_hap`] with the overlap rule `overlap` ([`Overlap`]).
    pub fn query_hap_overlap<'a>(
        &'a self,
        hap: u32,
        qs: u32,
        qe: u32,
        want_missing: bool,
        overlap: Overlap,
        out: &mut HapOut<'a>,
    ) -> Result<(), ReadError> {
        let how = How {
            want_missing,
            overlap,
            alleles: true,
            ids: false,
        };
        self.query_hap_sel(hap, qs, qe, how, &[], out)
    }

    /// Summed length change (`ilen`) of global hap `hap` over `[qs, qe)`
    /// with GVL's rule (`svar2::hap_diffs_svar2`), so the haplotype spans
    /// `qe - qs + region_ilen` bases over the region. Walks the hap's calls
    /// (decision 9 overlap, reader order `(pos, class, key)`); no-calls
    /// count nothing. With `ref_idx = qs`, for each call, `end = pos + 1 +
    /// del_len` (a deletion is anchored at `pos` and removes `[pos + 1,
    /// end)`):
    ///
    /// - a call starting at or after `qs` but before `ref_idx` overlaps an
    ///   applied call and is skipped; otherwise it is applied and `ref_idx
    ///   = max(ref_idx, end)`;
    /// - an applied deletion counts only its removed bases inside the
    ///   region: `ilen + max(qs - pos - 1, 0) + max(end - qe, 0)`
    ///   (insertions and SNPs count their full `ilen`).
    ///
    /// Reads no allele bytes: an indel's length comes from its key (a long
    /// insertion's from the LUT offsets). `out` is scratch. The sum
    /// saturates at the `i32` range. Panics if `hap >= n_haps()`; corrupt
    /// store bytes give [`ReadError::Corrupt`].
    pub fn region_ilen<'a>(
        &'a self,
        hap: u32,
        qs: u32,
        qe: u32,
        out: &mut HapOut<'a>,
    ) -> Result<i32, ReadError> {
        let how = How {
            want_missing: false,
            overlap: Overlap::Variant,
            alleles: false,
            ids: false,
        };
        self.query_hap_sel(hap, qs, qe, how, &[], out)?;
        let (qs, qe) = (qs as i64, qe as i64);
        let (mut ref_idx, mut acc) = (qs, 0i64);
        for c in &out.calls {
            let (start, mut v) = (c.pos as i64, c.ilen as i64);
            let end = start - v.min(0) + 1;
            // Every returned call has `end > qs` and `start < qe` (decision
            // 9), except an empty region's covering deletions, which the
            // clipping below zeroes.
            if start >= qs && start < ref_idx {
                continue;
            }
            ref_idx = ref_idx.max(end);
            if v < 0 {
                v += (qs - start - 1).max(0);
            }
            v += (end - qe).max(0);
            acc += v;
        }
        Ok(acc.clamp(i32::MIN as i64, i32::MAX as i64) as i32)
    }

    /// [`Self::region_ilen`] for every `(region, hap)` cell, in parallel, in
    /// cell order (as [`Self::query_batch`]).
    pub fn region_ilen_batch(
        &self,
        cells: &[(u32, u32)],
        regions: &[(u32, u32)],
    ) -> Result<Vec<i32>, ReadError> {
        self.prefetch_batch(cells, regions);
        let per_task = cells
            .len()
            .div_ceil(rayon::current_num_threads() * 4)
            .max(1);
        let parts: Vec<Vec<i32>> = cells
            .par_chunks(per_task)
            .map(|chunk| -> Result<Vec<i32>, ReadError> {
                let mut scratch = HapOut::default();
                chunk
                    .iter()
                    .map(|&(r, hap)| {
                        let (qs, qe) = regions[r as usize];
                        self.region_ilen(hap, qs, qe, &mut scratch)
                    })
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        Ok(parts.concat())
    }

    fn query_hap_sel<'a>(
        &'a self,
        hap: u32,
        qs: u32,
        qe: u32,
        how: How,
        sel: &[Sel<'a>],
        out: &mut HapOut<'a>,
    ) -> Result<(), ReadError> {
        let How {
            want_missing,
            overlap,
            alleles,
            ids: _,
        } = how;
        out.calls.clear();
        out.missing.clear();
        out.call_ids.clear();
        out.missing_ids.clear();
        out.field_vals.resize_with(sel.len(), Vec::new);
        for v in &mut out.field_vals {
            v.clear();
        }
        let want_fmt = sel.iter().any(|s| s.fmt.is_some());
        if out.views.owner != self.reader_id {
            out.views.owner = self.reader_id;
            out.views.views.clear();
        }
        let (b, local) = self.locate(hap);
        let nt = self.block_ntiles[b];
        if qs > qe || nt == 0 {
            return Ok(());
        }
        let cs_idx = self.block_callset[b] as usize;
        let callset = &self.callsets[cs_idx];
        let want_info = sel.iter().any(|s| s.fmt.is_none());
        let n_fmt_want = sel.iter().filter_map(|s| s.fmt).max().map_or(0, |f| f + 1);
        // An empty region `[qs, qs)` still matches deletions strictly
        // covering `qs` under the decision 9 rule (as in SVAR2's
        // `overlap_range`). Candidates are gathered as for `[qs, qs + 1)`, a
        // superset, and filtered with the real `qe`.
        let qe_scan = (qe as u64).max(qs as u64 + 1);
        let t_size = self.tile_size;
        let t_lo = qs / t_size;
        let t_hi = (((qe_scan - 1) / t_size as u64) as u32).min(nt - 1);
        for t in t_lo..=t_hi {
            let row = self.block_row_start[b] + t as u64;
            let at = match out.views.views.iter().position(|(r, ..)| *r == row) {
                Some(i) => i,
                None => {
                    let Some(c) = self.chunk(row)? else { continue };
                    if out.views.views.len() == VIEW_CACHE_CAP {
                        out.views.views.clear();
                    }
                    let (v, keep) = c.into_parts();
                    out.views
                        .views
                        .push((row, v, None, InfoMemo::default(), keep));
                    out.views.views.len() - 1
                }
            };
            let (_, view, fmt_cols, memo, _) = &mut out.views.views[at];
            let view = *view;
            let n_sites = view.n_sites(Class::Snp) + view.n_sites(Class::Indel);
            if want_fmt && fmt_cols.is_none() {
                *fmt_cols = view.format_cols().map_err(|e| ReadError::chunk(row, e))?;
            }
            let cols = if want_fmt { fmt_cols.as_ref() } else { None };
            let have = cols.map_or(0, |c| c.n_fields());
            if have < n_fmt_want {
                return Err(FieldReadError::FormatFields {
                    chunk_row: row,
                    have,
                    want: n_fmt_want,
                }
                .into());
            }
            if local >= view.n_haps() {
                return Err(ReadError::Corrupt(format!(
                    "SVAR3 chunk row {row} has {} haps, block {b} needs {}",
                    view.n_haps(),
                    local + 1
                )));
            }
            // The hap's run, validated (and its FORMAT slice checked) on
            // first need: a tile with no candidate sites never touches it.
            let mut run: Option<HapRun<'a>> = None;
            let ts = t as u64 * t_size as u64;
            // Decision 9: continuation rows only when tile t - 1 isn't scanned.
            let emit_cont = qs as u64 >= ts;
            let qs_off = (qs as u64).saturating_sub(ts) as u32;
            let qe_off = (qe_scan - ts).min(u32::MAX as u64) as u32;
            let keep = |s: &SiteOut| -> Option<u32> {
                let pos = match s.cont_start {
                    None => ts + s.pos_off as u64,
                    // A continuation row's POS is in an earlier tile, so
                    // before `qs` whenever the row would be emitted.
                    Some(_) if !emit_cont || overlap == Overlap::Pos => return None,
                    Some(c) => u64::try_from(ts as i64 + c as i64).ok()?,
                };
                site_in(overlap, pos, s.del_len, qs, qe).then_some(pos as u32)
            };
            // Calls arrive in ascending site order: one sub-block cursor
            // per view.
            let mut sbc = SbCursor::default();
            for class in [Class::Snp, Class::Indel] {
                let range = view.candidate_range_cur(class, qs_off, qe_off, &mut sbc);
                if range.is_empty() {
                    continue;
                }
                let run = match run {
                    Some(r) => r,
                    None => {
                        let r = view.hap_run(local).map_err(|e| ReadError::chunk(row, e))?;
                        if let Some(c) = cols {
                            c.check_run(&r).map_err(|e| ReadError::chunk(row, e))?;
                        }
                        *run.insert(r)
                    }
                };
                let kinds: &[CallKind] = if want_missing {
                    &[CallKind::Carrier, CallKind::Missing]
                } else {
                    &[CallKind::Carrier]
                };
                for &kind in kinds {
                    // The range's start sub-block, for the walk's dense rank.
                    let seed = sbc;
                    let is_call = kind == CallKind::Carrier;
                    let (dst, vals, id_dst) = match kind {
                        CallKind::Carrier => {
                            (&mut out.calls, &mut out.field_vals, &mut out.call_ids)
                        }
                        CallKind::Missing => {
                            (&mut out.missing, &mut out.field_vals, &mut out.missing_ids)
                        }
                    };
                    let mut err: Option<ReadError> = None;
                    let mut on_call = |idx: u32, loc: CallLoc| {
                        if err.is_some() {
                            return;
                        }
                        let s = view.site_at(idx, &mut sbc);
                        if let Some(pos) = keep(&s) {
                            let decoded = if alleles {
                                self.decode(s.class, s.key)
                            } else {
                                self.ilen_of(s.class, s.key)
                                    .map(|il| (il, AltRef::Inline([0; MAX_INLINE_ALT_LEN], 0)))
                            };
                            let (ilen, alt) = match decoded {
                                Ok(x) => x,
                                Err(e) => {
                                    err = Some(e);
                                    return;
                                }
                            };
                            let fidx = if how.ids {
                                match memo
                                    .site_id_merge(self, cs_idx, n_sites, idx, &s, pos, ts, t_size)
                                {
                                    Ok(id) => {
                                        id_dst.push(id);
                                        id_dst.len() as u32 - 1
                                    }
                                    Err(e) => {
                                        err = Some(e);
                                        return;
                                    }
                                }
                            } else if is_call && !sel.is_empty() {
                                let fidx = dst.len() as u32;
                                let info_row = if want_info {
                                    memo.row(callset, n_sites, idx, &s, pos, ts, t_size)
                                } else {
                                    None
                                };
                                let at = FieldAt {
                                    pos,
                                    key: s.key,
                                    info_row,
                                    chunk_row: row,
                                    hap: local,
                                    loc,
                                };
                                for (sl, v) in sel.iter().zip(vals.iter_mut()) {
                                    if let Err(e) = self.push_value(sl, callset, cols, &at, v) {
                                        err = Some(e.into());
                                        return;
                                    }
                                }
                                fidx
                            } else {
                                0
                            };
                            dst.push(Call {
                                pos,
                                ilen,
                                alt,
                                block: b as u32,
                                tile: t,
                                chunk_site: idx,
                                class: s.class,
                                key: s.key,
                                fidx,
                            });
                        }
                    };
                    // Only FORMAT values need a call's `CallLoc`; without fields the
                    // loc-free walk skips the dense-rank popcount (`loc` is unused).
                    let walked = if is_call && !sel.is_empty() {
                        view.run_calls_seeded::<true>(&run, range.clone(), kind, seed, &mut on_call)
                    } else {
                        view.run_calls_seeded::<false>(
                            &run,
                            range.clone(),
                            kind,
                            seed,
                            &mut on_call,
                        )
                    };
                    if let Some(e) = err {
                        return Err(e);
                    }
                    walked.map_err(|e| ReadError::chunk(row, e))?;
                }
            }
        }
        // Tiles are scanned in order, but SNP/indel rows of a tile and the
        // continuation rows (reported at earlier positions) need merging.
        // The calls are a few ascending runs (per tile and class), which the
        // stable sort detects and merges in linear time; the unstable one
        // does not.
        let order = |c: &Call| (c.pos, c.class as u8, c.key);
        out.calls.sort_by_key(order);
        out.missing.sort_by_key(order);
        Ok(())
    }

    /// Append the value of `sel` for the call at `at` to `out`: INFO from
    /// the callset row of its site, FORMAT from the chunk (`cols`).
    fn push_value(
        &self,
        sel: &Sel,
        callset: &CallsetSites,
        cols: Option<&FormatCols>,
        at: &FieldAt,
        out: &mut Vec<u8>,
    ) -> Result<(), FieldReadError> {
        match sel.fmt {
            None => {
                // Rows are the callset's SNP rows, then its indel rows.
                // The chunk stores no callset row: the caller found the
                // site by (pos, key, dup) in its class's sorted list.
                let row = at.info_row.ok_or_else(|| FieldReadError::InfoRow {
                    field: sel.field.name.clone(),
                    pos: at.pos,
                    key: at.key,
                })?;
                let b = callset.info[sel.meta_idx]
                    .as_ref()
                    .expect("INFO file opened for every INFO field")
                    .get();
                // In range: `open` checked the file is `n_rows * itemsize`.
                out.extend_from_slice(&b[row * sel.itemsize..(row + 1) * sel.itemsize]);
            }
            Some(f) => {
                let err = || FieldReadError::FormatValue {
                    field: sel.field.name.clone(),
                    chunk_row: at.chunk_row,
                };
                let cols = cols.ok_or_else(err)?;
                let v = cols.value(f, at.hap, at.loc).ok_or_else(err)?;
                let missing = sel.field.default.is_none()
                    && crate::field_finalize::is_staged_missing(v, cols.is_float(f));
                encode(out, sel.field.dtype, v, missing);
            }
        }
        Ok(())
    }

    /// Per-site counts for the sites overlapping `[qs, qe)` (same overlap
    /// rule as [`Self::query_hap`], decision 9, including the empty-region
    /// case), sorted by `(pos, class, key)`.
    ///
    /// Reads only chunk site tables (never a hap run) and the callset site
    /// lists. Sites are unioned across callsets by `(pos, class, key)`:
    /// `n_missing` sums the stored per-row counts of every matching row of
    /// every block (two rows with the same site, e.g. from two records that
    /// atomize alike, both count); `n_listed_haps` adds each listing
    /// callset's haplotype count once. Continuation rows carry no counts, so
    /// a deletion that starts before the query's tile is resolved from its
    /// original row. A hap in a callset that does not list the site is
    /// unknown and in neither count (spec §5.2).
    pub fn site_counts(&self, qs: u32, qe: u32) -> Result<Vec<SiteCount>, ReadError> {
        self.site_counts_overlap(qs, qe, Overlap::Variant)
    }

    /// [`Self::site_counts`] with the overlap rule `overlap`. Under
    /// [`Overlap::Pos`] only sites whose POS is in `[qs, qe)` count, so
    /// abutting windows count each site once (continuation rows, whose POS
    /// is in an earlier tile, are never needed).
    pub fn site_counts_overlap(
        &self,
        qs: u32,
        qe: u32,
        overlap: Overlap,
    ) -> Result<Vec<SiteCount>, ReadError> {
        let mut acc: BTreeMap<(u32, u8, u32), (Class, u64)> = BTreeMap::new();
        if qs > qe {
            return Ok(Vec::new());
        }
        let qe_scan = (qe as u64).max(qs as u64 + 1);
        let t_size = self.tile_size as u64;
        let overlaps = |pos: u64, del_len: u32| site_in(overlap, pos, del_len, qs, qe);
        self.prefetch_tiles(
            0..self.block_ntiles.len(),
            qs as u64 / t_size..(qe_scan - 1) / t_size + 1,
        );
        for (b, &nt) in self.block_ntiles.iter().enumerate() {
            let t_lo = qs as u64 / t_size;
            if t_lo >= nt as u64 {
                continue;
            }
            let t_hi = ((qe_scan - 1) / t_size).min(nt as u64 - 1);
            // Deletions that began in an earlier tile: seen only as
            // continuation rows of tile `t_lo` (later tiles' copies are
            // covered by scanning back through `t_lo`).
            let mut conts: Vec<(u32, u32)> = Vec::new();
            for t in t_lo..=t_hi {
                let Some(chunk) = self.chunk(self.block_row_start[b] + t)? else {
                    continue;
                };
                let view = chunk.view();
                let ts = t * t_size;
                let qs_off = (qs as u64).saturating_sub(ts) as u32;
                let qe_off = (qe_scan - ts).min(u32::MAX as u64) as u32;
                let mut sbc = SbCursor::default();
                for class in [Class::Snp, Class::Indel] {
                    for idx in view.candidate_range(class, qs_off, qe_off) {
                        let s = view.site_at(idx, &mut sbc);
                        match s.cont_start {
                            None => {
                                let pos = ts + s.pos_off as u64;
                                if overlaps(pos, s.del_len) {
                                    let e = acc
                                        .entry((pos as u32, class as u8, s.key))
                                        .or_insert((class, 0));
                                    e.1 += s.n_missing as u64;
                                }
                            }
                            Some(_) if t != t_lo || overlap == Overlap::Pos => {}
                            Some(c) => {
                                let Some(pos) = u64::try_from(ts as i64 + c as i64).ok() else {
                                    continue;
                                };
                                if overlaps(pos, s.del_len) {
                                    conts.push((pos as u32, s.key));
                                }
                            }
                        }
                    }
                }
            }
            conts.sort_unstable();
            conts.dedup();
            for (pos, key) in conts {
                let t = pos as u64 / t_size;
                if t >= nt as u64 {
                    continue;
                }
                let Some(chunk) = self.chunk(self.block_row_start[b] + t)? else {
                    continue;
                };
                let view = chunk.view();
                let off = (pos as u64 - t * t_size) as u32;
                for idx in view.candidate_range(Class::Indel, off, off + 1) {
                    let s = view.site(idx);
                    if s.cont_start.is_none() && s.pos_off == off && s.key == key {
                        let e = acc
                            .entry((pos, Class::Indel as u8, key))
                            .or_insert((Class::Indel, 0));
                        e.1 += s.n_missing as u64;
                    }
                }
            }
        }
        Ok(acc
            .into_iter()
            .map(|((pos, _, key), (class, n_missing))| SiteCount {
                pos,
                class,
                key,
                n_listed_haps: self
                    .callsets
                    .iter()
                    .filter(|c| c.lists(class, pos, key))
                    .map(|c| c.n_haps)
                    .sum(),
                n_missing,
            })
            .collect())
    }

    /// [`Self::query_hap`] for every `(region, hap)` cell, `region` indexing
    /// `regions` (`[start, end)` pairs), in parallel. Results are in cell
    /// order; layout in the module doc. Panics on a region index or hap out
    /// of range; corrupt store bytes give [`ReadError::Corrupt`].
    pub fn query_batch(
        &self,
        cells: &[(u32, u32)],
        regions: &[(u32, u32)],
        want_missing: bool,
    ) -> Result<BatchOut3, ReadError> {
        self.query_batch_fields(cells, regions, want_missing, &[])
    }

    /// [`Self::query_batch`], also returning `fields` (indices into
    /// [`Self::fields`]) for every call in `calls.fields` (module doc).
    pub fn query_batch_fields(
        &self,
        cells: &[(u32, u32)],
        regions: &[(u32, u32)],
        want_missing: bool,
        fields: &[usize],
    ) -> Result<BatchOut3, ReadError> {
        self.query_batch_overlap(cells, regions, want_missing, fields, Overlap::Variant)
    }

    /// [`Self::query_batch_fields`] with the overlap rule `overlap`.
    pub fn query_batch_overlap(
        &self,
        cells: &[(u32, u32)],
        regions: &[(u32, u32)],
        want_missing: bool,
        fields: &[usize],
        overlap: Overlap,
    ) -> Result<BatchOut3, ReadError> {
        let (parts, _) = self.query_parts(cells, regions, want_missing, fields, overlap)?;
        let (calls, missing): (Vec<CallsCsr>, Vec<CallsCsr>) =
            parts.into_iter().map(|p| (p.calls, p.missing)).unzip();
        Ok(BatchOut3 {
            calls: CallsCsr::concat(calls, cells.len()),
            missing: CallsCsr::concat(missing, cells.len()),
        })
    }

    /// [`Self::query_batch_overlap`] for cells in any order: reads them in
    /// [`Self::file_order`], so cells sharing a chunk are read together and
    /// each chunk is visited once, then puts the results in `cells` order.
    /// The output is identical to [`Self::query_batch_overlap`]'s.
    pub fn query_batch_sorted(
        &self,
        cells: &[(u32, u32)],
        regions: &[(u32, u32)],
        want_missing: bool,
        fields: &[usize],
        overlap: Overlap,
    ) -> Result<BatchOut3, ReadError> {
        let order = self.file_order(cells, regions);
        if order.is_sorted() {
            return self.query_batch_overlap(cells, regions, want_missing, fields, overlap);
        }
        let sorted: Vec<(u32, u32)> = order.iter().map(|&i| cells[i as usize]).collect();
        let (parts, per_part) =
            self.query_parts(&sorted, regions, want_missing, fields, overlap)?;
        let (calls, missing): (Vec<CallsCsr>, Vec<CallsCsr>) =
            parts.into_iter().map(|p| (p.calls, p.missing)).unzip();
        Ok(BatchOut3 {
            calls: CallsCsr::gather(&calls, &order, per_part),
            missing: CallsCsr::gather(&missing, &order, per_part),
        })
    }

    /// Indices of `cells` in `chunks.bin` file order: chunk rows are
    /// block-major (`row = block_row_start[b] + t`), so by (block, tile of
    /// the region start, hap, index).
    fn file_order(&self, cells: &[(u32, u32)], regions: &[(u32, u32)]) -> Vec<u32> {
        let t_size = self.tile_size;
        let mut keyed: Vec<(u64, u32, u32)> = cells
            .par_iter()
            .enumerate()
            .map(|(i, &(r, h))| {
                let t = regions[r as usize].0 / t_size;
                let b = self.locate(h).0 as u64;
                ((b << 32) | t as u64, h, i as u32)
            })
            .collect();
        keyed.par_sort_unstable();
        keyed.into_iter().map(|(_, _, i)| i).collect()
    }

    /// Query `cells` in order as consecutive parts of the returned number of
    /// cells (the last may be short).
    fn query_parts(
        &self,
        cells: &[(u32, u32)],
        regions: &[(u32, u32)],
        want_missing: bool,
        fields: &[usize],
        overlap: Overlap,
    ) -> Result<(Vec<BatchOut3>, usize), ReadError> {
        let how = How {
            want_missing,
            overlap,
            alleles: true,
            ids: false,
        };
        let sel = self.selection(fields);
        let sizes: Vec<usize> = sel.iter().map(|s| s.itemsize).collect();
        self.prefetch_batch(cells, regions);
        let per_task = cells
            .len()
            .div_ceil(rayon::current_num_threads() * 4)
            .max(1);
        let parts: Vec<BatchOut3> = cells
            .par_chunks(per_task)
            .map(|chunk| -> Result<BatchOut3, ReadError> {
                let mut scratch = HapOut::default();
                let mut part = BatchOut3 {
                    calls: CallsCsr::with_cells(chunk.len(), &sizes),
                    missing: CallsCsr::with_cells(chunk.len(), &[]),
                };
                for &(r, hap) in chunk {
                    let (qs, qe) = regions[r as usize];
                    self.query_hap_sel(hap, qs, qe, how, &sel, &mut scratch)?;
                    part.calls.push_cell(&scratch.calls, &scratch.field_vals);
                    part.missing.push_cell(&scratch.missing, &[]);
                }
                Ok(part)
            })
            .collect::<Result<_, _>>()?;
        Ok((parts, per_task))
    }
}

// ------------------------------------------------------------ site ids

/// Options of [`ContigReader3::query_batch_ids`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdsQuery {
    /// Also return the no-call atoms of each cell ([`BatchIds::missing_site`]).
    pub want_missing: bool,
    pub overlap: Overlap,
    /// Also return [`BatchIds::subset`]: the batch's distinct sites and each
    /// call's index among them.
    pub subset: bool,
    /// Read the cells in `(tile of the region start, hap)` order (so cells
    /// sharing a chunk are read together, and chunks in file order), then
    /// scatter the results back to caller order. Output is identical either
    /// way. Default `true`.
    pub sort_cells: bool,
}

impl Default for IdsQuery {
    fn default() -> Self {
        IdsQuery {
            want_missing: false,
            overlap: Overlap::Variant,
            subset: false,
            sort_cells: true,
        }
    }
}

/// Site columns by site id ([`super::site_ids`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SiteTable {
    pub site_id: Vec<u32>,
    /// 0-based POS (an indel's anchor base).
    pub pos: Vec<u32>,
    /// 0 SNP, 1 indel.
    pub class: Vec<u8>,
    /// SNP: 2-bit code; indel: svar2 u32 key.
    pub key: Vec<u32>,
    /// Reference bases an indel deletes after its anchor (0 for SNPs and
    /// insertions).
    pub del_len: Vec<u32>,
}

impl SiteTable {
    fn with_capacity(n: usize) -> Self {
        SiteTable {
            site_id: Vec::with_capacity(n),
            pos: Vec::with_capacity(n),
            class: Vec::with_capacity(n),
            key: Vec::with_capacity(n),
            del_len: Vec::with_capacity(n),
        }
    }

    fn push(&mut self, id: u32, pos: u32, class: Class, key: u32) {
        self.site_id.push(id);
        self.pos.push(pos);
        self.class.push(class as u8);
        self.key.push(key);
        self.del_len.push(match class {
            Class::Snp => 0,
            Class::Indel => svar2_codec::deletion_len(key),
        });
    }
}

/// The distinct sites of a [`BatchIds`] (`subset = true`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SiteSubset {
    /// The sites referenced by any call or no-call of the batch, ascending
    /// by id.
    pub sites: SiteTable,
    /// Per call: index of its site in `sites` (`sites.site_id[call_local[j]]
    /// == call_site[j]`).
    pub call_local: Vec<u32>,
    /// The same for `missing_site`.
    pub missing_local: Vec<u32>,
}

/// Result of [`ContigReader3::query_batch_ids`]: per cell (caller order),
/// the site ids of its calls, in the order [`ContigReader3::query_batch`]
/// returns them (by `(pos, class, key)`). No allele bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchIds {
    /// `n_cells + 1`: cell `i`'s calls are `call_site[off[i]..off[i + 1]]`.
    pub cell_offsets: Vec<u64>,
    pub call_site: Vec<u32>,
    /// The same for no-call atoms; `n_cells + 1` zeros unless `want_missing`.
    pub missing_offsets: Vec<u64>,
    pub missing_site: Vec<u32>,
    pub subset: Option<SiteSubset>,
}

/// Ordinal of `row` among the equal `(pos, key)` rows before it in `l`
/// (duplicate atoms; almost always 0, so the walk is short).
fn dup_of(l: SiteList<'_>, row: usize) -> usize {
    let (pos, key) = (l.pos_at(row), l.key_at(row));
    (0..row)
        .rev()
        .take_while(|&r| l.pos_at(r) == pos && l.key_at(r) == key)
        .count()
}

/// Zero-copy view of a contig's long-allele LUT: allele `i` is
/// `alleles[offset(i)..offset(i + 1)]` (indel keys with bit 0 set name row
/// `key >> 1`). From [`ContigReader3::long_allele_lut`], which checks that
/// the offsets are whole u64s, start at 0, never decrease and end within
/// `alleles`, so every `offset` / `get` of a view it returns is in bounds.
#[derive(Debug, Clone, Copy)]
pub struct LutView<'a> {
    /// `long_alleles.bin`, as mmapped.
    pub alleles: &'a [u8],
    /// `long_allele_offsets.bin` as mmapped: `n_rows + 1` u64 LE (empty
    /// when the contig has no LUT).
    pub offsets_le: &'a [u8],
}

impl<'a> LutView<'a> {
    /// Long alleles in the LUT.
    pub fn n_rows(&self) -> usize {
        (self.offsets_le.len() / 8).saturating_sub(1)
    }

    /// Offset `i`; `None` past `n_rows()` (or past the offsets file).
    pub fn offset(&self, i: usize) -> Option<u64> {
        let b = self.offsets_le.get(8 * i..8 * i + 8)?;
        Some(u64::from_le_bytes(b.try_into().unwrap()))
    }

    /// Allele `i`; `None` if `i >= n_rows()` or its offsets do not name a
    /// range of `alleles`.
    pub fn get(&self, i: usize) -> Option<&'a [u8]> {
        if i >= self.n_rows() {
            return None;
        }
        let (a, b) = (self.offset(i)?, self.offset(i + 1)?);
        self.alleles
            .get(usize::try_from(a).ok()?..usize::try_from(b).ok()?)
    }

    /// The checks [`ContigReader3::long_allele_lut`] makes, O(n_rows).
    fn validate(&self) -> Result<(), String> {
        let o = self.offsets_le;
        if !o.len().is_multiple_of(8) {
            return Err(format!("LUT offsets are {} bytes, not whole u64s", o.len()));
        }
        if o.is_empty() {
            return if self.alleles.is_empty() {
                Ok(())
            } else {
                Err("LUT has alleles but no offsets".into())
            };
        }
        let mut prev = 0u64;
        for i in 0..o.len() / 8 {
            let v = rd_u64(o, i);
            if (i == 0 && v != 0) || v < prev {
                return Err(format!("LUT offset {i} ({v}) is out of order"));
            }
            prev = v;
        }
        if prev > self.alleles.len() as u64 {
            return Err(format!(
                "LUT offsets end at {prev}, past the {} allele bytes",
                self.alleles.len()
            ));
        }
        Ok(())
    }
}

/// One part of [`ContigReader3::query_batch_ids`]: its cells (caller
/// indices, in read order) and their outputs.
#[derive(Default)]
struct IdsPart {
    cells: Vec<u32>,
    lens: Vec<u32>,
    ids: Vec<u32>,
    m_lens: Vec<u32>,
    m_ids: Vec<u32>,
    /// With `subset`: the distinct sites of `ids` and `m_ids`, as `(id,
    /// pos, class, key)` taken from the calls themselves, sorted by id.
    uniq: Vec<(u32, u32, Class, u32)>,
}

/// Output buffer written by tasks at disjoint ranges.
#[derive(Clone, Copy)]
struct ScatterOut {
    ptr: *mut u32,
    len: usize,
}

// SAFETY: every cell's destination range is disjoint from every other's
// (offsets are a prefix sum over distinct cells), and the buffer outlives
// the tasks (`scatter` holds `&mut` until they join).
unsafe impl Send for ScatterOut {}
unsafe impl Sync for ScatterOut {}

impl ScatterOut {
    #[inline]
    fn put(&self, at: usize, src: &[u32]) {
        assert!(at + src.len() <= self.len, "scatter out of range");
        // SAFETY: in bounds (checked); disjoint per cell (above).
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(at), src.len()) }
    }
}

/// Offsets (caller order) and values of one CSR from the parts.
fn scatter_ids(
    parts: &[IdsPart],
    n_cells: usize,
    sel: impl Fn(&IdsPart) -> (&[u32], &[u32]) + Sync,
) -> (Vec<u64>, Vec<u32>) {
    let mut offsets = vec![0u64; n_cells + 1];
    for p in parts {
        let (lens, _) = sel(p);
        for (&i, &l) in p.cells.iter().zip(lens) {
            offsets[i as usize + 1] = l as u64;
        }
    }
    for i in 0..n_cells {
        offsets[i + 1] += offsets[i];
    }
    let mut out = vec![0u32; offsets[n_cells] as usize];
    let dst = ScatterOut {
        ptr: out.as_mut_ptr(),
        len: out.len(),
    };
    let fill = |p: &IdsPart| {
        let (lens, ids) = sel(p);
        let mut at = 0usize;
        for (&i, &l) in p.cells.iter().zip(lens) {
            let l = l as usize;
            dst.put(offsets[i as usize] as usize, &ids[at..at + l]);
            at += l;
        }
    };
    if out.len() < CONCAT_PAR_MIN_BYTES / 4 {
        parts.iter().for_each(fill);
    } else {
        parts.par_iter().for_each(fill);
    }
    (offsets, out)
}

/// Single-callset id cursor: merged index `k = s + i` with `s` SNP and `i`
/// indel rows before it.
#[derive(Debug, Clone, Copy)]
struct IdCursor {
    s: usize,
    i: usize,
}

impl ContigReader3 {
    /// Site id of `cs`'s `class` row `row` (at `pos`): from the map of a
    /// multi-callset store, else the row plus the other class's rows ordered
    /// before it (one lower bound over `hint`, other-class rows known to
    /// hold the answer: it is in `hint.start..=hint.end`).
    ///
    /// A map's id is checked against its source row: the source must be a
    /// row of the same class at the same `(pos, key)` (the same row when it
    /// is in `cs`), so an in-range but wrong forward entry is an error, not
    /// a silently wrong id. Across callsets the duplicate ordinal must
    /// match too, so a sibling duplicate atom's id is caught.
    #[allow(clippy::too_many_arguments)]
    fn id_of_row(
        &self,
        cs: usize,
        class: Class,
        row: usize,
        pos: u32,
        key: u32,
        hint: Range<usize>,
    ) -> Result<u32, ReadError> {
        if self.site_ids.is_some() {
            return self.map_id(cs, class, row, pos, key);
        }
        self.require_site_ids()?;
        let c = &self.callsets[cs];
        let before = match class {
            Class::Snp => c.list(Class::Indel).lower_bound_in(hint, pos),
            Class::Indel => match pos.checked_add(1) {
                Some(p) => c.list(Class::Snp).lower_bound_in(hint, p),
                None => c.n_rows(Class::Snp),
            },
        };
        u32::try_from(row + before)
            .map_err(|_| ReadError::Corrupt("more than 2^32 sites on a contig".into()))
    }

    /// Site id of `cs`'s `class` row `row` (at `(pos, key)`) from the map of
    /// a multi-callset store, its source checked as [`Self::id_of_row`]
    /// says. Panics without a map.
    fn map_id(
        &self,
        cs: usize,
        class: Class,
        row: usize,
        pos: u32,
        key: u32,
    ) -> Result<u32, ReadError> {
        let (b, l) = self.site_ids.as_ref().expect("map_id needs a site-id map");
        let b = b.get();
        let bad = || {
            ReadError::Corrupt(format!(
                "SVAR3 site-id map has no valid id for callset {cs} {class:?} row {row}"
            ))
        };
        let id = l.id_of(b, cs, class, row).ok_or_else(bad)?;
        let (c0, class0, row0) = l.source(b, id).ok_or_else(bad)?;
        let same = class0 == class
            && if c0 == cs {
                row0 == row
            } else {
                let src = self.callsets.get(c0).map(|c| c.list(class));
                src.is_some_and(|li| {
                    row0 < li.n_rows()
                        && li.pos_at(row0) == pos
                        && li.key_at(row0) == key
                        && dup_of(li, row0) == dup_of(self.callsets[cs].list(class), row)
                })
            };
        if !same {
            return Err(bad());
        }
        Ok(id)
    }

    /// `Err` for a multi-callset store without its site-id map, or without
    /// the `site_ids_map` feature (appended by a build that did not keep
    /// maps: re-convert, or append with this build).
    fn require_site_ids(&self) -> Result<(), ReadError> {
        if self.callsets.len() > 1 && self.site_ids.is_none() {
            let n = self.callsets.len();
            return Err(ReadError::Unsupported(if self.site_ids_undeclared {
                format!(
                    "this multi-callset SVAR3 store has site_ids/{n}.bin but does not declare \
                     feature site_ids_map, so the map is not trusted; appending with this \
                     genoray, or re-converting, adds it"
                )
            } else {
                format!(
                    "this multi-callset SVAR3 store has no site-id map (site_ids/{n}.bin, \
                     feature site_ids_map; written by append); appending with this genoray, \
                     or re-converting, adds it"
                )
            }));
        }
        Ok(())
    }

    /// Number of site ids on this contig ([`super::site_ids`]): the size of
    /// the union of every callset's site list. `Err` for a multi-callset
    /// store without its site-id map.
    pub fn n_site_ids(&self) -> Result<u64, ReadError> {
        self.require_site_ids()?;
        Ok(match (&self.site_ids, self.callsets.first()) {
            (Some((_, l)), _) => l.n_ids(),
            (None, Some(c)) => (c.n_rows(Class::Snp) + c.n_rows(Class::Indel)) as u64,
            (None, None) => 0,
        })
    }

    /// Callset (index into `meta.callsets`) of global hap `hap`. Panics if
    /// `hap >= n_haps()`.
    pub fn hap_callset(&self, hap: u32) -> usize {
        self.block_callset[self.locate(hap).0] as usize
    }

    /// Single-callset store: cursor at merged index `k` (`k <= n_ids`).
    fn id_cursor(&self, k: usize) -> IdCursor {
        let c = &self.callsets[0];
        let (snp, ind) = (c.list(Class::Snp), c.list(Class::Indel));
        // SNP rows whose merged index `s + #indel rows with POS < pos(s)` is
        // below `k` (monotone in s).
        let (mut lo, mut hi) = (0usize, snp.n_rows().min(k));
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if mid + ind.lower_bound(0, snp.pos_at(mid)) < k {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        IdCursor { s: lo, i: k - lo }
    }

    /// Single-callset store: the `(class, row)` at cursor `cur`, then step
    /// past it. `None` past the end.
    fn id_cursor_take(&self, cur: &mut IdCursor) -> Option<(Class, usize)> {
        let c = &self.callsets[0];
        let (snp, ind) = (c.list(Class::Snp), c.list(Class::Indel));
        let (ns, ni) = (snp.n_rows(), ind.n_rows());
        let take_snp = cur.s < ns && (cur.i >= ni || snp.pos_at(cur.s) <= ind.pos_at(cur.i));
        if take_snp {
            cur.s += 1;
            Some((Class::Snp, cur.s - 1))
        } else if cur.i < ni {
            cur.i += 1;
            Some((Class::Indel, cur.i - 1))
        } else {
            None
        }
    }

    /// `(callset, class, row)` of every id of `ids` (any order), in order:
    /// a row of the first callset listing the site.
    fn rows_of_ids(
        &self,
        ids: impl IntoIterator<Item = u32>,
        mut f: impl FnMut(u32, usize, Class, usize),
    ) -> Result<(), ReadError> {
        self.require_site_ids()?;
        let n = self.n_site_ids()?;
        if let Some((b, l)) = &self.site_ids {
            for id in ids {
                let (cs, class, row) = l.source(b.get(), id).ok_or_else(|| {
                    ReadError::Corrupt(format!("SVAR3 site id {id} has no valid source row"))
                })?;
                f(id, cs, class, row);
            }
            return Ok(());
        }
        // Walk forward from the last id while the gap is short; seek
        // otherwise.
        const WALK: u32 = 64;
        let mut cur: Option<(u32, IdCursor)> = None;
        for id in ids {
            if id as u64 >= n {
                return Err(ReadError::Corrupt(format!(
                    "site id {id} out of range (contig has {n})"
                )));
            }
            let mut c = match cur {
                Some((k, c)) if id >= k && id - k <= WALK => {
                    let mut c = c;
                    for _ in k..id {
                        self.id_cursor_take(&mut c);
                    }
                    c
                }
                _ => self.id_cursor(id as usize),
            };
            let (class, row) = self
                .id_cursor_take(&mut c)
                .ok_or_else(|| ReadError::Corrupt(format!("site id {id} is past the lists")))?;
            f(id, 0, class, row);
            cur = Some((id + 1, c));
        }
        Ok(())
    }

    /// Site columns of `ids` (site ids, any order; ascending is fastest), in
    /// order. `Err` for an id `>= n_site_ids()` or a corrupt map.
    pub fn site_columns(&self, ids: &[u32]) -> Result<SiteTable, ReadError> {
        let mut out = SiteTable::with_capacity(ids.len());
        self.rows_of_ids(ids.iter().copied(), |id, cs, class, row| {
            let l = self.callsets[cs].list(class);
            out.push(id, l.pos_at(row), class, l.key_at(row));
        })?;
        Ok(out)
    }

    /// The contig's site table for ids `ids` (e.g. `0..n_site_ids()` for
    /// the whole contig, for one-time GPU residency; `u64` so the full
    /// range of 2^32 ids is expressible). `Err` if the range reaches past
    /// `n_site_ids()`.
    pub fn site_table(&self, ids: Range<u64>) -> Result<SiteTable, ReadError> {
        let n = self.n_site_ids()?;
        if ids.end > n {
            return Err(ReadError::Corrupt(format!(
                "site id range {ids:?} reaches past the contig's {n} ids"
            )));
        }
        let len = ids.end.saturating_sub(ids.start) as usize;
        let mut out = SiteTable::with_capacity(len);
        // Ids are < n <= 2^32, so they fit u32.
        self.rows_of_ids(ids.map(|i| i as u32), |id, cs, class, row| {
            let l = self.callsets[cs].list(class);
            out.push(id, l.pos_at(row), class, l.key_at(row));
        })?;
        Ok(out)
    }

    /// INFO row (in `callsets/{callset}/info/*.bin`: SNP rows, then indel
    /// rows) of site `id`, or `None` if `callset` does not list the site.
    /// Panics if `callset` is out of range.
    pub fn site_info_row(&self, callset: usize, id: u32) -> Result<Option<usize>, ReadError> {
        assert!(
            callset < self.callsets.len(),
            "callset {callset} out of range"
        );
        let mut src = None;
        self.rows_of_ids([id], |_, cs, class, row| src = Some((cs, class, row)))?;
        let (cs, class, row) = src.expect("one id looked up");
        let row = if cs == callset {
            Some(row)
        } else {
            let (b, l) = self.site_ids.as_ref().expect("multi-callset: map checked");
            l.row_with_id(b.get(), callset, class, id)
        };
        Ok(row.map(|r| match class {
            Class::Snp => r,
            Class::Indel => self.callsets[callset].n_rows(Class::Snp) + r,
        }))
    }

    /// The contig's long-allele LUT, zero-copy (for a one-time upload).
    /// Validates the offsets (O(LUT rows), see [`LutView`]): corrupt ones
    /// give [`ReadError::Corrupt`].
    pub fn long_allele_lut(&self) -> Result<LutView<'_>, ReadError> {
        let v = LutView {
            alleles: self.lut.get(),
            offsets_le: self.lut_offsets.get(),
        };
        v.validate()
            .map_err(|e| ReadError::Corrupt(format!("SVAR3 long-allele LUT: {e}")))?;
        Ok(v)
    }

    /// Advise the kernel that `chunks.bin` is read at random
    /// (`MADV_RANDOM`: no readahead, for cold scattered batches) or, with
    /// `random = false`, sequentially-normal again. A no-op off Unix or for
    /// an empty file.
    pub fn advise_chunks_random(&self, random: bool) -> io::Result<()> {
        #[cfg(unix)]
        if let Some(m) = &self.chunks.map {
            let a = if random {
                memmap2::Advice::Random
            } else {
                memmap2::Advice::Normal
            };
            m.advise(a)?;
        }
        #[cfg(not(unix))]
        let _ = random;
        Ok(())
    }

    /// Site ids of every `(region, hap)` cell's calls (and, with
    /// `want_missing`, no-call atoms), in parallel, results in cell order
    /// ([`BatchIds`]). The calls and their order are exactly
    /// [`Self::query_batch_overlap`]'s with the same overlap; no allele
    /// bytes are read. Panics on a region index or hap out of range;
    /// corrupt store bytes (or a multi-callset store without its site-id
    /// map) give [`ReadError::Corrupt`].
    pub fn query_batch_ids(
        &self,
        cells: &[(u32, u32)],
        regions: &[(u32, u32)],
        q: IdsQuery,
    ) -> Result<BatchIds, ReadError> {
        self.require_site_ids()?;
        let how = How {
            want_missing: q.want_missing,
            overlap: q.overlap,
            alleles: false,
            ids: true,
        };
        let n = cells.len();
        self.prefetch_batch(cells, regions);
        let order: Vec<u32> = if q.sort_cells {
            self.file_order(cells, regions)
        } else {
            (0..n as u32).collect()
        };
        let per_task = n.div_ceil(rayon::current_num_threads() * 4).max(1);
        let parts: Vec<IdsPart> = order
            .par_chunks(per_task)
            .map(|chunk| -> Result<IdsPart, ReadError> {
                let mut scratch = HapOut::default();
                let mut p = IdsPart {
                    cells: chunk.to_vec(),
                    lens: Vec::with_capacity(chunk.len()),
                    ..IdsPart::default()
                };
                for &i in chunk {
                    let (r, hap) = cells[i as usize];
                    let (qs, qe) = regions[r as usize];
                    self.query_hap_sel(hap, qs, qe, how, &[], &mut scratch)?;
                    if q.subset {
                        let site = |c: &Call<'_>, ids: &[u32]| {
                            (ids[c.fidx as usize], c.pos, c.class, c.key)
                        };
                        p.uniq
                            .extend(scratch.calls.iter().map(|c| site(c, &scratch.call_ids)));
                        p.uniq.extend(
                            scratch
                                .missing
                                .iter()
                                .map(|c| site(c, &scratch.missing_ids)),
                        );
                    }
                    p.lens.push(scratch.calls.len() as u32);
                    p.ids.extend(
                        scratch
                            .calls
                            .iter()
                            .map(|c| scratch.call_ids[c.fidx as usize]),
                    );
                    if q.want_missing {
                        p.m_lens.push(scratch.missing.len() as u32);
                        p.m_ids.extend(
                            scratch
                                .missing
                                .iter()
                                .map(|c| scratch.missing_ids[c.fidx as usize]),
                        );
                    }
                }
                if q.subset {
                    p.uniq.sort_unstable_by_key(|u| u.0);
                    p.uniq.dedup_by_key(|u| u.0);
                }
                Ok(p)
            })
            .collect::<Result<_, _>>()?;
        let (cell_offsets, call_site) = scatter_ids(&parts, n, |p| (&p.lens, &p.ids));
        let (missing_offsets, missing_site) = if q.want_missing {
            scatter_ids(&parts, n, |p| (&p.m_lens, &p.m_ids))
        } else {
            (vec![0; n + 1], Vec::new())
        };
        let subset = if q.subset {
            // An id names one site, so the calls' `(pos, class, key)` are
            // its site-table columns: no id -> row lookup needed.
            let mut uniq: Vec<(u32, u32, Class, u32)> =
                parts.iter().flat_map(|p| p.uniq.iter().copied()).collect();
            drop(parts);
            uniq.par_sort_unstable_by_key(|u| u.0);
            uniq.dedup_by_key(|u| u.0);
            let mut sites = SiteTable::with_capacity(uniq.len());
            for &(id, pos, class, key) in &uniq {
                sites.push(id, pos, class, key);
            }
            drop(uniq);
            let ids = &sites.site_id;
            let local = |v: &[u32]| -> Vec<u32> {
                v.par_iter()
                    .map(|id| ids.binary_search(id).expect("every id is in the subset") as u32)
                    .collect()
            };
            Some(SiteSubset {
                call_local: local(&call_site),
                missing_local: local(&missing_site),
                sites,
            })
        } else {
            None
        };
        Ok(BatchIds {
            cell_offsets,
            call_site,
            missing_offsets,
            missing_site,
            subset,
        })
    }
}

// ------------------------------------------------------------ dense slab

/// Slab code: no call affecting the marker on this hap (module doc).
pub const SLAB_REF: u8 = 0;
/// Slab code: a SNP call at the marker with the marker's allele.
pub const SLAB_ALT: u8 = 1;
/// Slab code: a no-call for a record whose span holds the marker.
pub const SLAB_MISSING: u8 = 2;
/// Slab code: a SNP call at the marker with another base.
pub const SLAB_UNKNOWN: u8 = 3;
/// Slab code: the marker base is removed by a deletion anchored before it.
pub const SLAB_GAP: u8 = 4;

/// Precedence of slab codes, by code: when several apply to one cell the
/// highest rank is written (GAP > UNKNOWN > ALT > MISSING > REF).
const SLAB_RANKS: [u8; 5] = [0, 2, 1, 3, 4];

/// Precedence rank of slab code `code` (module doc). Panics on a code
/// above [`SLAB_GAP`].
#[inline]
pub fn slab_rank(code: u8) -> u8 {
    SLAB_RANKS[code as usize]
}

/// Memory layout of a [`ContigReader3::dense_slab`] output, C order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabLayout {
    /// `(n_sites, n_haps)`: cell `(i, j)` at `i * n_haps + j`.
    Site,
    /// `(n_haps, n_sites)`: cell `(i, j)` at `j * n_sites + i`.
    Hap,
}

/// Selected haps of one block above which a tile's haps are split across
/// rayon tasks of this many.
const SLAB_HAP_CHUNK: usize = 128;

/// One site of a tile that can set slab cells, and what it sets.
#[derive(Debug, Clone)]
struct SlabSite {
    idx: u32,
    /// Code a carrier call writes over markers `c_lo..c_hi` (empty: the
    /// carrier list is not probed).
    c_code: u8,
    c_lo: u32,
    c_hi: u32,
    /// Markers a no-call sets MISSING (empty: not probed).
    m_lo: u32,
    m_hi: u32,
    c_slot: Option<u32>,
    m_slot: Option<u32>,
}

/// Place hap column `col`'s calls of `kind` at the probes set in `x`
/// (probe `64 * wi + j` for bit `j`).
#[inline(always)]
fn put_hits(out: SlabOut, col: usize, probes: &[SlabSite], wi: usize, mut x: u64, kind: CallKind) {
    while x != 0 {
        let s = &probes[wi * 64 + x.trailing_zeros() as usize];
        x &= x - 1;
        match kind {
            CallKind::Carrier => out.put(col, s.c_lo, s.c_hi, s.c_code),
            CallKind::Missing => out.put(col, s.m_lo, s.m_hi, SLAB_MISSING),
        }
    }
}

/// A dictionary chunk's probed sites grouped by window, for the window-outer
/// slab fill: each (hap, window) reads its pattern id once.
struct SlabWindows {
    groups: Vec<SlabWindow>,
}

struct SlabWindow {
    win: u32,
    /// The window's sites, as a range of the `SlabSite` list.
    sites: Range<usize>,
    /// Probe index (into `sites`' range) per window-local site, `NO_PROBE`
    /// for a site the slab does not probe.
    probe_at: Vec<u16>,
    /// Window-local bit set per kind (carrier, missing) of the sites whose
    /// calls the slab places.
    want: [Vec<u64>; 2],
}

const NO_PROBE: u16 = u16::MAX;

impl SlabWindows {
    fn new(d: &DictView<'_>, sites: &[SlabSite]) -> Self {
        let s = d.log2_s();
        let nw = (1usize << s).div_ceil(64);
        let mut groups: Vec<SlabWindow> = Vec::new();
        for (i, site) in sites.iter().enumerate() {
            let win = site.idx >> s;
            match groups.last_mut() {
                Some(g) if g.win == win => g.sites.end = i + 1,
                _ => groups.push(SlabWindow {
                    win,
                    sites: i..i + 1,
                    probe_at: vec![NO_PROBE; 1 << s],
                    want: [vec![0; nw], vec![0; nw]],
                }),
            }
            let g = groups.last_mut().unwrap();
            let local = (site.idx & ((1 << s) - 1)) as usize;
            g.probe_at[local] = (i - g.sites.start) as u16;
            if site.c_lo < site.c_hi {
                g.want[0][local >> 6] |= 1 << (local & 63);
            }
            if site.m_lo < site.m_hi {
                g.want[1][local >> 6] |= 1 << (local & 63);
            }
        }
        Self { groups }
    }
}

/// The output buffer, shared by tasks that write disjoint cells.
#[derive(Clone, Copy)]
struct SlabOut {
    ptr: *mut u8,
    len: usize,
    n_sites: usize,
    n_haps: usize,
    layout: SlabLayout,
}

// SAFETY: tasks write disjoint cells only: a (block, tile) task owns the
// rectangle of its tile's markers × its block's selection columns (columns
// are unique per selection entry, blocks partition them, tiles partition
// the markers), and hap sub-tasks split those columns. The buffer outlives
// every task (`dense_slab` holds `&mut` to it until they join).
unsafe impl Send for SlabOut {}
unsafe impl Sync for SlabOut {}

impl SlabOut {
    /// Write `code` to markers `lo..hi` of column `col` where it outranks
    /// the cell. Only the task owning those cells may call this.
    #[inline]
    fn put(&self, col: usize, lo: u32, hi: u32, code: u8) {
        let rank = slab_rank(code);
        for i in lo as usize..hi as usize {
            let at = match self.layout {
                SlabLayout::Site => i * self.n_haps + col,
                SlabLayout::Hap => col * self.n_sites + i,
            };
            assert!(at < self.len, "slab cell out of range");
            // SAFETY: in bounds (checked), and the cell belongs to the
            // calling task (see `unsafe impl Sync`).
            unsafe {
                let p = self.ptr.add(at);
                if rank > slab_rank(*p) {
                    *p = code;
                }
            }
        }
    }
}

impl ContigReader3 {
    /// Fill `out` with the dense slab of markers `positions` × haps `haps`
    /// (module doc: codes, precedence). `positions` are 0-based marker POS,
    /// strictly increasing; they need not be sites of the store. `alleles`,
    /// if given, holds one ALT base per marker (ASCII; a SNP call matches
    /// when its base is equal); `None` counts every SNP call as ALT. `haps`
    /// are global haps in output column order (repeats allowed). `out` has
    /// `positions.len() * haps.len()` bytes in `layout`; every cell is
    /// overwritten. Runs in parallel over (block, tile) and hap chunks.
    ///
    /// Panics on unsorted positions, a hap out of range, or a wrong-sized
    /// `alleles` / `out` (caller bugs); corrupt store bytes give
    /// [`ReadError::Corrupt`] (`out` is then partly written).
    pub fn dense_slab(
        &self,
        positions: &[u32],
        alleles: Option<&[u8]>,
        haps: &[u32],
        layout: SlabLayout,
        out: &mut [u8],
    ) -> Result<(), ReadError> {
        let (n, h) = (positions.len(), haps.len());
        assert_eq!(
            Some(out.len()),
            n.checked_mul(h),
            "slab buffer has the wrong size"
        );
        assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "positions must be strictly increasing"
        );
        if let Some(a) = alleles {
            assert_eq!(a.len(), n, "one allele per position");
        }
        out.par_chunks_mut(1 << 20).for_each(|c| c.fill(SLAB_REF));
        if n == 0 || h == 0 {
            return Ok(());
        }
        // Selection columns per block: (output column, block-local hap).
        let mut by_block: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.block_ntiles.len()];
        for (col, &hap) in haps.iter().enumerate() {
            let (b, local) = self.locate(hap);
            by_block[b].push((col as u32, local));
        }
        // (tile, marker range) of every tile holding markers.
        let t_size = self.tile_size as u64;
        let mut tiles: Vec<(u32, u32, u32)> = Vec::new();
        let mut i = 0;
        while i < n {
            let t = positions[i] as u64 / t_size;
            let end = (t + 1) * t_size;
            let j = i + positions[i..].partition_point(|&p| (p as u64) < end);
            tiles.push((t as u32, i as u32, j as u32));
            i = j;
        }
        let mut tasks: Vec<(usize, (u32, u32, u32))> = Vec::new();
        for (b, sel) in by_block.iter().enumerate() {
            if sel.is_empty() {
                continue;
            }
            // Tiles past the block's last are empty: their cells stay REF.
            let nt = self.block_ntiles[b];
            tasks.extend(
                tiles
                    .iter()
                    .take_while(|tile| tile.0 < nt)
                    .map(|&tile| (b, tile)),
            );
        }
        if self.prefetching() {
            let rows: Vec<u64> = tasks
                .iter()
                .map(|&(b, (t, _, _))| self.block_row_start[b] + t as u64)
                .collect();
            self.prefetch_rows(&rows);
        }
        let slab = SlabOut {
            ptr: out.as_mut_ptr(),
            len: out.len(),
            n_sites: n,
            n_haps: h,
            layout,
        };
        tasks.par_iter().try_for_each(|&(b, (t, lo, hi))| {
            self.slab_tile(b, t, lo..hi, positions, alleles, &by_block[b], slab)
        })?;
        // Sites another callset lists but a block's callset does not are
        // unknown for that block's haps: MISSING over their markers. After
        // the tile tasks (cells are max-ranked, so order is free); blocks own
        // disjoint columns.
        if self.callsets.len() > 1 {
            let unknown = self.slab_unknown(positions);
            by_block.par_iter().enumerate().for_each(|(b, sel)| {
                for &(lo, hi) in &unknown[self.block_callset[b] as usize] {
                    for &(col, _) in sel {
                        slab.put(col as usize, lo, hi, SLAB_MISSING);
                    }
                }
            });
        }
        Ok(())
    }

    /// Per callset, the marker ranges `[lo, hi)` (indices into `positions`)
    /// covered by a site that some other callset lists and it does not
    /// (spec §5.2 "unknown"): every `(pos, class, key)` in any callset's
    /// site list whose span `[pos, pos + 1 + del_len)` holds a marker. Reads
    /// only the callset site lists: SNPs by one lower-bound per marker,
    /// indels by a merge-join with the markers (each marker looks back by
    /// the callset's largest deletion), so each row is read at most once.
    fn slab_unknown(&self, positions: &[u32]) -> Vec<Vec<(u32, u32)>> {
        let mut hits: Vec<(u32, u8, u32, u32, u32)> = Vec::new();
        for cs in &self.callsets {
            let (sl, il) = (cs.list(Class::Snp), cs.list(Class::Indel));
            let mut r = 0;
            for (i, &p) in positions.iter().enumerate() {
                r = cs.lower_bound(Class::Snp, r, p);
                let mut j = r;
                while j < cs.n_rows(Class::Snp) && sl.pos_at(j) == p {
                    hits.push((p, Class::Snp as u8, sl.key_at(j), i as u32, i as u32 + 1));
                    j += 1;
                }
            }
            // Merge-join with the markers: per marker `p`, the indel rows
            // anchored in `[p - max_del, p]` not yet visited (a row's marker
            // range is found whole on its first visit), so sparse markers
            // skip the indels between them.
            let (n_ind, max_del) = (cs.n_rows(Class::Indel), cs.max_del());
            let mut done = 0;
            for &p in positions {
                let mut j = cs.lower_bound(Class::Indel, done, p.saturating_sub(max_del));
                while j < n_ind && il.pos_at(j) <= p {
                    let (pos, key) = (il.pos_at(j), il.key_at(j));
                    let end = pos as u64 + 1 + svar2_codec::deletion_len(key) as u64;
                    let lo = positions.partition_point(|&q| q < pos);
                    let hi = positions.partition_point(|&q| (q as u64) < end);
                    if lo < hi {
                        hits.push((pos, Class::Indel as u8, key, lo as u32, hi as u32));
                    }
                    j += 1;
                }
                done = j;
            }
        }
        hits.sort_unstable();
        hits.dedup();
        self.callsets
            .iter()
            .map(|cs| {
                hits.iter()
                    .filter(|h| {
                        let class = if h.1 == Class::Snp as u8 {
                            Class::Snp
                        } else {
                            Class::Indel
                        };
                        !cs.lists(class, h.0, h.2)
                    })
                    .map(|h| (h.3, h.4))
                    .collect()
            })
            .collect()
    }

    /// Window `win` of dictionary row `row` decoded into its patterns' local
    /// bit sets ([`Win::decode_all`]), from the store-wide [`ChunkCache`].
    /// The window is decoded and cached only when `fill` and the request
    /// selects at least as many of the block's haps (`n_sel`) as the window
    /// has patterns, so patterns are reused on average; else, or when the
    /// cache cannot hold it, `None` (the caller decodes from the block).
    fn win_masks<const NW: usize>(
        &self,
        row: usize,
        w: &Win<'_>,
        win: u32,
        n_sel: usize,
        fill: bool,
    ) -> Result<Option<PatMasks>, ChunkError> {
        let u = w.n_patterns() as usize;
        let words = u * 2 * NW;
        let key = (self.cache_owner, row as u64, win);
        // A resident window is used even by a request that would not fill it.
        if !fill || n_sel < u {
            return Ok(self.cache.peek_masks(key));
        }
        self.cache.get_or_insert_masks(key, 8 * words, || {
            let mut m = vec![0u64; words];
            w.decode_all::<NW>(&mut m)?;
            Ok(m.into_boxed_slice())
        })
    }

    /// The dictionary part of [`Self::slab_tile`]: haps `part` (block-local
    /// haps checked in range) of dictionary row `row` over the probed sites
    /// `sites` grouped by window. `NW` is `ceil(S / 64)`, the words of a
    /// window-local bit set.
    ///
    /// Per window, each distinct pattern of the part is decoded once (from
    /// the window's cached bit sets, [`Self::win_masks`], or from the block,
    /// which checks it) and ANDed with the window's probed sites; every hap
    /// with that pattern then places those hits. The window's block is read
    /// once, its id column sequentially; an id above `U` is an error.
    #[allow(clippy::too_many_arguments)]
    fn slab_dict_part<const NW: usize>(
        &self,
        row: usize,
        d: &DictView<'_>,
        groups: &SlabWindows,
        sites: &[SlabSite],
        part: &[(u32, u32)],
        n_sel: usize,
        warm: bool,
        out: SlabOut,
    ) -> Result<(), ChunkError> {
        type Bits<const NW: usize> = [[u64; NW]; 2];
        // Per pattern id of the current window: its hits as bit sets over the
        // window's probes (carriers, then missing), valid where `stamp` is
        // the window's `epoch` (so nothing is reset between windows). A
        // window has at most `64 * NW` probes, one per site.
        let mut stamp: Vec<u32> = Vec::new();
        let mut memo: Vec<Bits<NW>> = Vec::new();
        let mut epoch = 0u32;
        for g in &groups.groups {
            let w = d.win(g.win)?;
            let n_pat = w.n_patterns() as usize;
            if n_pat == 0 {
                continue;
            }
            let masks: Option<PatMasks> = self.win_masks::<NW>(row, &w, g.win, n_sel, warm)?;
            let masks = masks.as_deref();
            epoch += 1;
            if stamp.len() <= n_pat {
                stamp.resize(n_pat + 1, 0);
                memo.resize(n_pat + 1, [[0; NW]; 2]);
            }
            let (stamp, memo) = (&mut stamp[..=n_pat], &mut memo[..=n_pat]);
            let want: Bits<NW> = std::array::from_fn(|k| std::array::from_fn(|wi| g.want[k][wi]));
            let probes = &sites[g.sites.clone()];
            let one_word = probes.len() <= 64;
            for &(col, local) in part {
                let pid = w.id(local) as usize;
                if pid == 0 {
                    continue;
                }
                let (Some(st), Some(me)) = (stamp.get_mut(pid), memo.get_mut(pid)) else {
                    return Err(ChunkError::Corrupt("hap_runs"));
                };
                if *st != epoch {
                    let m: Bits<NW> = match masks {
                        Some(c) => {
                            let c = &c[(pid - 1) * 2 * NW..][..2 * NW];
                            std::array::from_fn(|k| std::array::from_fn(|wi| c[k * NW + wi]))
                        }
                        None => w.decode::<NW>(pid as u32)?,
                    };
                    let mut hp: Bits<NW> = [[0; NW]; 2];
                    for k in 0..2 {
                        for wi in 0..NW {
                            let mut x = m[k][wi] & want[k][wi];
                            while x != 0 {
                                let j = g.probe_at[wi * 64 + x.trailing_zeros() as usize] as usize;
                                x &= x - 1;
                                hp[k][(j >> 6) & (NW - 1)] |= 1 << (j & 63);
                            }
                        }
                    }
                    *me = hp;
                    *st = epoch;
                }
                let col = col as usize;
                if one_word {
                    let (c, m) = (me[0][0], me[1][0]);
                    put_hits(out, col, probes, 0, c, CallKind::Carrier);
                    put_hits(out, col, probes, 0, m, CallKind::Missing);
                } else {
                    let [c, m] = *me;
                    for (wi, (c, m)) in c.into_iter().zip(m).enumerate() {
                        put_hits(out, col, probes, wi, c, CallKind::Carrier);
                        put_hits(out, col, probes, wi, m, CallKind::Missing);
                    }
                }
            }
        }
        Ok(())
    }

    /// One (block, tile) of [`Self::dense_slab`]: markers `marks` (all in
    /// tile `t`) × the block's selection `sel`.
    #[allow(clippy::too_many_arguments)]
    fn slab_tile(
        &self,
        b: usize,
        t: u32,
        marks: Range<u32>,
        positions: &[u32],
        alleles: Option<&[u8]>,
        sel: &[(u32, u32)],
        out: SlabOut,
    ) -> Result<(), ReadError> {
        let row = self.block_row_start[b] + t as u64;
        let Some(chunk) = self.chunk(row)? else {
            return Ok(());
        };
        let view = chunk.view();
        let sites = slab_sites(
            &view,
            t as u64 * self.tile_size as u64,
            marks,
            positions,
            alleles,
        );
        if sites.is_empty() {
            return Ok(());
        }
        let n_local = view.n_haps();
        let memo = self.hap_memo(row as u32, n_local);
        let memo = &*memo;
        // A dictionary chunk: window-outer, so each window's block is read
        // once, each distinct pattern is decoded once, and each hap reads one
        // id per window (not one probe per site).
        let dict_groups = view.dict_view().map(|d| SlabWindows::new(d, &sites));
        // Decided once per row and call, not per hap chunk.
        let warm = self.pat_warm.swap(row as usize);
        let run_haps = |part: &[(u32, u32)]| -> Result<(), ReadError> {
            if let (Some(d), Some(groups)) = (view.dict_view(), &dict_groups) {
                for &(_, local) in part {
                    if local >= n_local {
                        return Err(ReadError::Corrupt(format!(
                            "SVAR3 chunk row {row} has {n_local} haps, block {b} needs {}",
                            local + 1
                        )));
                    }
                }
                let f = match d.log2_s() {
                    ..=6 => Self::slab_dict_part::<1>,
                    7 => Self::slab_dict_part::<2>,
                    8 => Self::slab_dict_part::<4>,
                    _ => Self::slab_dict_part::<8>,
                };
                f(
                    self,
                    row as usize,
                    d,
                    groups,
                    &sites,
                    part,
                    sel.len(),
                    warm,
                    out,
                )
                .map_err(|e| ReadError::chunk(row, e))?;
                return Ok(());
            }
            for &(col, local) in part {
                if local >= n_local {
                    return Err(ReadError::Corrupt(format!(
                        "SVAR3 chunk row {row} has {n_local} haps, block {b} needs {}",
                        local + 1
                    )));
                }
                // Validated per hap, and only for selected haps (lazy).
                let run = view.hap_run(local).map_err(|e| ReadError::chunk(row, e))?;
                // Both sparse lists validated in full once per (row, hap), so
                // a corrupt entry is an `Err`, never a silent REF; then the
                // probes gallop. Racing threads both validate: harmless.
                let (w, bit) = ((local / 64) as usize, 1u64 << (local % 64));
                if memo[w].load(Ordering::Relaxed) & bit == 0 {
                    for kind in [CallKind::Carrier, CallKind::Missing] {
                        view.run_has_finish(&run, kind, 0)
                            .map_err(|e| ReadError::chunk(row, e))?;
                    }
                    memo[w].fetch_or(bit, Ordering::Relaxed);
                }
                let probe = ChunkView::legacy_probe(&run)
                    .ok_or_else(|| ReadError::chunk(row, ChunkError::Corrupt("hap_runs")))?;
                let mut cur = [0u32; 2];
                for s in &sites {
                    if s.c_lo < s.c_hi
                        && probe.has_trusted(CallKind::Carrier, s.idx, s.c_slot, &mut cur[0])
                    {
                        out.put(col as usize, s.c_lo, s.c_hi, s.c_code);
                    }
                    if s.m_lo < s.m_hi
                        && probe.has_trusted(CallKind::Missing, s.idx, s.m_slot, &mut cur[1])
                    {
                        out.put(col as usize, s.m_lo, s.m_hi, SLAB_MISSING);
                    }
                }
            }
            Ok(())
        };
        if sel.len() > SLAB_HAP_CHUNK {
            sel.par_chunks(SLAB_HAP_CHUNK).try_for_each(run_haps)
        } else {
            run_haps(sel)
        }
    }
}

/// The sites of chunk `view` (tile starting at `ts`) that can set a cell of
/// markers `marks`, ascending by site index (so a hap's sparse lists are
/// walked forward once): per marker, the SNP rows at it; then every indel
/// row (original or continuation) whose span `[pos, pos + 1 + del_len)`
/// holds a marker.
fn slab_sites(
    view: &ChunkView<'_>,
    ts: u64,
    marks: Range<u32>,
    positions: &[u32],
    alleles: Option<&[u8]>,
) -> Vec<SlabSite> {
    let m0 = marks.start;
    let tile_pos = &positions[marks.start as usize..marks.end as usize];
    let off = |p: u32| (p as u64 - ts) as u32;
    let mut out = Vec::new();
    // Sites are visited in ascending order per class: one sub-block cursor
    // for the slot lookups and one for the row decodes.
    let (mut slot_cur, mut site_cur) = (SbCursor::default(), SbCursor::default());
    let mut push = |idx: u32, s: &SiteOut, c_code: u8, c: Range<u32>, m: Range<u32>| {
        // Original rows carry counts: skip a probe no hap can satisfy.
        // Continuation rows carry none, so they are always probed.
        let orig = s.cont_start.is_none();
        let c = if orig && s.n_carrier == 0 { 0..0 } else { c };
        let m = if orig && s.n_missing == 0 { 0..0 } else { m };
        if c.is_empty() && m.is_empty() {
            return;
        }
        out.push(SlabSite {
            idx,
            c_code,
            c_lo: c.start,
            c_hi: c.end,
            m_lo: m.start,
            m_hi: m.end,
            c_slot: if c.is_empty() {
                None
            } else {
                view.dense_slot_at(CallKind::Carrier, idx, &mut slot_cur)
            },
            m_slot: if m.is_empty() {
                None
            } else {
                view.dense_slot_at(CallKind::Missing, idx, &mut slot_cur)
            },
        });
    };
    for (k, &p) in tile_pos.iter().enumerate() {
        let i = m0 + k as u32;
        let o = off(p);
        // SNP rows have no continuation rows and del_len 0: exactly those
        // at `o`.
        for idx in view.candidate_range(Class::Snp, o, o + 1) {
            let s = view.site_at(idx, &mut site_cur);
            if s.pos_off != o {
                continue;
            }
            let code = match alleles {
                Some(a) if a[i as usize] != decode_snp_2bit(s.key as u8) => SLAB_UNKNOWN,
                _ => SLAB_ALT,
            };
            push(idx, &s, code, i..i + 1, i..i + 1);
        }
    }
    let (first, last) = (off(tile_pos[0]), off(tile_pos[tile_pos.len() - 1]));
    for idx in view.candidate_range(Class::Indel, first, last + 1) {
        let s = view.site_at(idx, &mut site_cur);
        let pos = ts as i64 + s.cont_start.map_or(s.pos_off as i64, |c| c as i64);
        let end = pos + 1 + s.del_len as i64;
        // Markers in the span [pos, end); a carrier removes [pos + 1, end)
        // (the anchor is kept).
        let lo = tile_pos.partition_point(|&p| (p as i64) < pos) as u32;
        let hi = tile_pos.partition_point(|&p| (p as i64) < end) as u32;
        if lo >= hi {
            continue;
        }
        let c_lo = if tile_pos[lo as usize] as i64 == pos {
            lo + 1
        } else {
            lo
        };
        push(idx, &s, SLAB_GAP, m0 + c_lo..m0 + hi, m0 + lo..m0 + hi);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Part `k`: `k % 3` cells (some parts empty), cell `c` with `c` calls;
    /// one 2-byte field.
    fn part(k: usize) -> CallsCsr {
        let mut p = CallsCsr::with_cells(k % 3, &[2]);
        for c in 0..k % 3 {
            for i in 0..c {
                let v = (100 * k + 10 * c + i) as i32;
                p.pos.push(v);
                p.ilen.push(-v);
                p.alleles.extend(std::iter::repeat_n(b'A' + i as u8, i));
                p.allele_offsets.push(p.alleles.len() as i64);
                p.fields[0].1.extend_from_slice(&(v as u16).to_le_bytes());
            }
            p.offsets.push(p.pos.len() as i64);
        }
        p
    }

    #[test]
    fn concat_matches_serial() {
        for n_parts in [0, 1, 2, 7, 40] {
            let parts: Vec<CallsCsr> = (0..n_parts).map(part).collect();
            let n_cells: usize = parts.iter().map(|p| p.offsets.len() - 1).sum();
            let mut want = CallsCsr::with_cells(n_cells, &[2]);
            for p in &parts {
                let (cb, ab) = (want.pos.len() as i64, want.alleles.len() as i64);
                want.offsets.extend(p.offsets[1..].iter().map(|o| o + cb));
                want.allele_offsets
                    .extend(p.allele_offsets[1..].iter().map(|o| o + ab));
                want.pos.extend_from_slice(&p.pos);
                want.ilen.extend_from_slice(&p.ilen);
                want.alleles.extend_from_slice(&p.alleles);
                want.fields[0].1.extend_from_slice(&p.fields[0].1);
            }
            let got = [
                CallsCsr::concat(parts.clone(), n_cells),
                CallsCsr::concat_par(parts.clone(), n_cells),
                CallsCsr::concat_serial(parts, n_cells),
            ];
            for got in got {
                assert_eq!(got.offsets, want.offsets, "{n_parts}");
                assert_eq!(got.pos, want.pos);
                assert_eq!(got.ilen, want.ilen);
                assert_eq!(got.allele_offsets, want.allele_offsets);
                assert_eq!(got.alleles, want.alleles);
                if n_parts > 0 {
                    assert_eq!(got.fields, want.fields);
                }
            }
        }
    }

    /// Cold-store tests: build a hot store with the writer, then rewrite its
    /// chunks to Z / H.
    #[cfg(feature = "conversion")]
    mod cold_store {
        use super::*;
        use crate::svar3::chunk::CallKind;
        use crate::svar3::cold::{Codec, z_encode};
        use crate::svar3::cold_h::h_encode;
        use crate::svar3::meta::Missingness;
        use crate::svar3::write::{WriteParams, convert};
        use std::fs;
        use std::path::PathBuf;

        const SAMPLES: [&str; 3] = ["s0", "s1", "s2"];

        /// (0-based pos, REF, ALT, per-hap allele).
        type Rec = (i64, &'static [u8], &'static [u8], Vec<i32>);

        fn write_bcf(path: &Path) {
            // (0-based pos, REF, ALT, per-hap allele: 1 alt, 0 ref, -1 missing).
            let recs: [Rec; 5] = [
                (10, b"A", b"C", vec![1, 0, 0, -1, 0, 0]),
                (15, b"G", b"T", vec![0, 0, 0, 0, 1, 1]),
                (250, b"ACGTA", b"A", vec![0, 1, 0, 0, -1, -1]),
                (260, b"C", b"G", vec![-1, -1, 1, 1, 0, 0]),
                (530, b"T", b"A", vec![0, 0, 0, 0, 0, 1]),
            ];
            crate::svar3::write::tests::build_bcf(path, "chr1", &SAMPLES, &recs);
        }

        /// A hot store: 3 blocks x 6 tiles (T = 100), two haps per block.
        fn hot_store(dir: &Path) -> (PathBuf, Meta3) {
            let bcf = dir.join("in.bcf");
            write_bcf(&bcf);
            let store = dir.join("hot");
            let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
            let params = WriteParams {
                hap_coding: None,
                samples: SAMPLES.iter().map(|s| s.to_string()).collect(),
                sources: vec!["in.bcf".into()],
                fasta: None,
                chunk_size: 2,
                skip_out_of_scope: false,
                check_ref: crate::normalize::CheckRef::Error,
                processing_threads: 1,
                dense_cap: 2,
                long_allele_capacity: 1 << 16,
                concurrent_contigs: 1,
                encode_threads: 2,
                fields: Vec::new(),
            };
            let src = crate::orchestrator::SourceSpec::Vcf {
                vcf_path: bcf.to_str().unwrap().to_string(),
                htslib_threads: 1,
                reader_workers: 1,
                overshard: 1,
                contig_records: None,
                pending_budget_bytes: 1 << 30,
                unit_records: 0,
                regions: Vec::new(),
                overlap: crate::svar2_view::OverlapMode::Pos,
            };
            convert(
                vec![("chr1".into(), src)],
                &store,
                &mut meta,
                params,
                &crate::logging::EventSink::disabled(),
            )
            .unwrap();
            (store, meta)
        }

        fn copy_dir(from: &Path, to: &Path) {
            fs::create_dir_all(to).unwrap();
            for e in fs::read_dir(from).unwrap() {
                let e = e.unwrap();
                let dst = to.join(e.file_name());
                if e.file_type().unwrap().is_dir() {
                    copy_dir(&e.path(), &dst);
                } else {
                    fs::copy(e.path(), dst).unwrap();
                }
            }
        }

        /// Copy `hot` to `dst`, then recode every non-empty chunk of `chr1`
        /// to the codec `pick(row)` names (offsets, lens, `chunk_codec.bin`,
        /// meta). CRCs are untouched: they cover the hot bytes.
        fn recode_store(
            hot: &Path,
            meta: &Meta3,
            dst: &Path,
            pick: impl Fn(u64) -> Codec,
        ) -> Meta3 {
            copy_dir(hot, dst);
            let r = ContigReader3::open(hot, "chr1", meta).unwrap();
            let rows = r.validated.len() as u64;
            let (mut chunks, mut offs, mut lens, mut codecs) = (vec![], vec![], vec![], vec![]);
            for row in 0..rows {
                let h = r.hot_chunk(row).unwrap();
                let (c, stored) = match (pick(row), h.is_empty()) {
                    (_, true) | (Codec::Hot, _) => (Codec::Hot, h.to_vec()),
                    (Codec::Z, _) => (Codec::Z, z_encode(&h, 19)),
                    (Codec::H, _) => (Codec::H, h_encode(&h, &r.row_ctx(row), 19).unwrap()),
                };
                offs.extend_from_slice(&(chunks.len() as u64).to_le_bytes());
                lens.extend_from_slice(&(stored.len() as u32).to_le_bytes());
                chunks.extend_from_slice(&stored);
                codecs.push(c as u8);
            }
            let p = Paths3::new(dst, "chr1");
            fs::write(p.chunks_bin(), &chunks).unwrap();
            fs::write(p.chunk_offset_bin(), offs).unwrap();
            fs::write(p.chunk_len_bin(), lens).unwrap();
            fs::write(p.chunk_codec_bin(), codecs).unwrap();
            let mut m = meta.clone();
            m.committed.get_mut("chr1").unwrap().chunks = chunks.len() as u64;
            m.declare_cold_chunks();
            m.commit(dst).unwrap();
            m
        }

        fn open_with_cache(store: &Path, meta: &Meta3, cache: u64, verify: bool) -> ContigReader3 {
            let opts = OpenOptions3 {
                verify_checksums: verify,
                cache: Arc::new(ChunkCache::new(cache)),
                ..OpenOptions3::default()
            };
            ContigReader3::open_with(store, "chr1", meta, opts).unwrap()
        }

        /// Eager per-row state is one bit per row per flag (≤ 1 B/row for
        /// both), and `hap_validated` allocates nothing until a slab runs.
        #[test]
        fn per_row_state_is_bitsets() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let r = open_with_cache(&hot, &meta, 1 << 20, true);
            let rows = r.validated.len();
            assert!(rows > 1);
            let eager = 8 * (r.validated.words.len() + r.pat_warm.words.len());
            assert!(eager <= rows.div_ceil(64) * 16);
            assert!(eager <= rows.max(16), "{eager} B for {rows} rows");
            assert!(r.hap_validated.read().unwrap().is_empty());
            // Flags start clear, set once, and are per row.
            for i in 0..rows {
                assert!(!r.validated.get(i) && !r.pat_warm.get(i));
            }
            assert!(!r.pat_warm.swap(rows - 1));
            assert!(r.pat_warm.swap(rows - 1));
            assert!(r.pat_warm.get(rows - 1) && !r.pat_warm.get(0));
        }

        /// Every chunk's hot bytes and its decoded calls, sites and slots.
        fn fingerprint(r: &ContigReader3) -> Vec<String> {
            let mut out = Vec::new();
            for row in 0..r.validated.len() as u64 {
                out.push(format!("{row} {:?}", r.hot_chunk(row).unwrap().to_vec()));
                let Some(c) = r.chunk(row).unwrap() else {
                    continue;
                };
                let v = c.view();
                let n = v.n_sites(Class::Snp) + v.n_sites(Class::Indel);
                for i in 0..n {
                    out.push(format!("site {i} {:?}", v.site(i)));
                    for k in [CallKind::Carrier, CallKind::Missing] {
                        out.push(format!("slot {i} {:?}", v.dense_slot(k, i)));
                    }
                }
                for h in 0..v.n_haps() {
                    for k in [CallKind::Carrier, CallKind::Missing] {
                        let mut got = vec![];
                        v.hap_calls(h, 0..n, k, |i| got.push(i)).unwrap();
                        out.push(format!("hap {h} {k:?} {got:?}"));
                    }
                }
            }
            out
        }

        #[test]
        fn z_store_reads_equal_hot() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let z = tmp.path().join("z");
            let zmeta = recode_store(&hot, &meta, &z, |_| Codec::Z);
            let rz = open_with_cache(&z, &zmeta, 1 << 20, true);
            assert!((0..18).any(|r| rz.chunk_codec(r).unwrap() == Codec::Z));
            let want = fingerprint(&open_with_cache(&hot, &meta, 1 << 20, true));
            assert!(want.len() > 40);
            assert_eq!(fingerprint(&rz), want);
            assert_eq!(rz.verify_checksums().unwrap(), 7);
        }

        #[test]
        fn h_and_mixed_stores_read_equal_hot() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let want = fingerprint(&open_with_cache(&hot, &meta, 1 << 20, true));
            for (name, pick) in [
                ("h", (|_| Codec::H) as fn(u64) -> Codec),
                ("mixed", |row| {
                    [Codec::Hot, Codec::Z, Codec::H][row as usize % 3]
                }),
            ] {
                let dst = tmp.path().join(name);
                let m = recode_store(&hot, &meta, &dst, pick);
                let r = open_with_cache(&dst, &m, 1 << 20, true);
                assert_eq!(fingerprint(&r), want, "{name}");
                assert_eq!(r.verify_checksums().unwrap(), 7);
            }
        }

        /// Prefetch only changes what is resident: both [`IoMode`]s, with the
        /// whole plan forced on warm pages, read the same batch on hot,
        /// cold (Z, H, mixed) rows, sparse or whole-block.
        #[test]
        fn io_modes_read_equal() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let open = |store: &Path, meta: &Meta3, io| {
                let opts = OpenOptions3 {
                    io,
                    ..OpenOptions3::default()
                };
                ContigReader3::open_with(store, "chr1", meta, opts).unwrap()
            };
            let mut stores = vec![("hot".to_string(), hot.clone(), meta.clone())];
            for (name, pick) in [
                ("z", (|_| Codec::Z) as fn(u64) -> Codec),
                ("h", |_| Codec::H),
                ("mixed", |row| {
                    [Codec::Hot, Codec::Z, Codec::H][row as usize % 3]
                }),
            ] {
                let dst = tmp.path().join(name);
                let m = recode_store(&hot, &meta, &dst, pick);
                stores.push((name.to_string(), dst, m));
            }
            for (name, store, m) in &stores {
                let plain = open(store, m, IoMode::Mmap);
                let pf = open(store, m, IoMode::Prefetch);
                let n = plain.n_haps();
                let regions = [(0u32, 50u32), (40, 400), (0, 1000), (120, 121)];
                // Sparse (every 3rd hap) and whole-block (all haps) cells.
                for step in [3usize, 1] {
                    let cells: Vec<(u32, u32)> = (0..regions.len() as u32)
                        .flat_map(|r| (0..n).step_by(step).map(move |h| (r, h)))
                        .collect();
                    pf.prefetch_batch_with(&cells, &regions, false);
                    pf.prefetch_batch(&cells, &regions);
                    let want = plain.query_batch(&cells, &regions, true).unwrap();
                    let got = pf.query_batch(&cells, &regions, true).unwrap();
                    assert_eq!(got, want, "{name} step {step}");
                    assert_eq!(
                        pf.region_ilen_batch(&cells, &regions).unwrap(),
                        plain.region_ilen_batch(&cells, &regions).unwrap(),
                        "{name} ilen"
                    );
                }
                assert_eq!(pf.verify_checksums().unwrap(), 7, "{name}");
                assert_eq!(
                    pf.site_counts(0, 1000).unwrap(),
                    plain.site_counts(0, 1000).unwrap(),
                    "{name}"
                );
            }
        }

        #[test]
        fn prefetch_state_is_per_row_and_batch_dedups() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let r = ContigReader3::open(&hot, "chr1", &meta).unwrap();
            // Per-reader prefetch state is a fixed header plus one u32 per
            // row; nothing scales with haps x tiles.
            assert!(std::mem::size_of::<prefetch::WarmRows>() <= 64);
            let regions = [(0u32, 400u32)];
            let cells: Vec<(u32, u32)> = (0..r.n_haps()).map(|h| (0, h)).collect();
            let once = r.batch_items(&cells, &regions);
            let twice: Vec<(u32, u32)> = cells.iter().chain(&cells).copied().collect();
            assert_eq!(r.batch_items(&twice, &regions).len(), once.len());
            // Repeated batches leave the query result unchanged.
            for _ in 0..3 {
                r.prefetch_batch(&cells, &regions);
            }
        }

        #[test]
        fn reader_opens_zst_site_lists() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let dst = tmp.path().join("zs");
            copy_dir(&hot, &dst);
            let p = Paths3::new(&dst, "chr1");
            let n_cs = meta.callsets.len();
            for i in 0..n_cs {
                for c in [Class::Snp, Class::Indel] {
                    let bin = p.callset_sites_bin(i, c);
                    let z = cold::sites_encode(&fs::read(&bin).unwrap(), 19);
                    fs::remove_file(&bin).unwrap();
                    fs::write(p.callset_sites_zst(i, c), z).unwrap();
                }
            }
            let mut cold_meta = meta.clone();
            cold_meta.declare_cold_chunks();
            let want = fingerprint(&open_with_cache(&hot, &meta, 1 << 20, true));
            let r = open_with_cache(&dst, &cold_meta, 1 << 20, true);
            assert_eq!(fingerprint(&r), want);
            let h = open_with_cache(&hot, &meta, 1 << 20, true);
            for i in 0..n_cs {
                for c in [Class::Snp, Class::Indel] {
                    assert_eq!(
                        r.callset_sites(i, c).n_rows(),
                        h.callset_sites(i, c).n_rows()
                    );
                    assert_eq!(
                        r.callset_sites(i, c).decode_all(),
                        h.callset_sites(i, c).decode_all()
                    );
                }
            }
            assert_eq!(r.verify_checksums().unwrap(), 7);
        }

        /// The error opening `store` (which must fail).
        fn open_err(store: &Path, meta: &Meta3) -> String {
            let opts = OpenOptions3 {
                verify_checksums: false,
                cache: Arc::new(ChunkCache::new(1 << 20)),
                ..OpenOptions3::default()
            };
            ContigReader3::open_with(store, "chr1", meta, opts)
                .expect_err("open must fail")
                .to_string()
        }

        #[test]
        fn codec_bytes_without_cold_chunks_are_refused() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let z = tmp.path().join("z");
            let mut zmeta = recode_store(&hot, &meta, &z, |_| Codec::Z);
            zmeta.remove_cold_chunks();
            let e = open_err(&z, &zmeta);
            assert!(e.contains("cold_chunks"), "{e}");
            // All-zero codec bytes are a hot store and stay readable.
            let h = tmp.path().join("h");
            copy_dir(&hot, &h);
            let p = Paths3::new(&h, "chr1");
            let rows = fs::read(p.chunk_len_bin()).unwrap().len() / 4;
            fs::write(p.chunk_codec_bin(), vec![0u8; rows]).unwrap();
            open_with_cache(&h, &meta, 1 << 20, true);
        }

        #[test]
        fn sites_zst_without_cold_chunks_is_refused() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let dst = tmp.path().join("zs");
            copy_dir(&hot, &dst);
            let p = Paths3::new(&dst, "chr1");
            for c in [Class::Snp, Class::Indel] {
                let bin = p.callset_sites_bin(0, c);
                let z = cold::sites_encode(&fs::read(&bin).unwrap(), 3);
                fs::remove_file(&bin).unwrap();
                fs::write(p.callset_sites_zst(0, c), z).unwrap();
            }
            let e = open_err(&dst, &meta);
            assert!(
                e.contains("sites.bin.zst") && e.contains("cold_chunks"),
                "{e}"
            );
        }

        #[test]
        fn empty_row_with_a_codec_is_refused() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let z = tmp.path().join("z");
            let zmeta = recode_store(&hot, &meta, &z, |_| Codec::Z);
            let p = Paths3::new(&z, "chr1");
            let lens = fs::read(p.chunk_len_bin()).unwrap();
            let mut codecs = fs::read(p.chunk_codec_bin()).unwrap();
            // An empty row is hot; give it each non-hot id, 3 (P) included.
            let empty = (0..codecs.len())
                .find(|&r| rd_u32(&lens, r) == 0)
                .expect("the fixture has an empty row");
            for id in [1u8, 2, 3] {
                codecs[empty] = id;
                fs::write(p.chunk_codec_bin(), &codecs).unwrap();
                let e = open_err(&z, &zmeta);
                assert!(e.contains("empty row"), "id {id}: {e}");
            }
        }

        #[test]
        fn ploidy_above_255_is_a_clear_error() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, mut meta) = hot_store(tmp.path());
            meta.ploidy = 256;
            let e = open_err(&hot, &meta);
            assert!(e.contains("ploidy above 255"), "{e}");
        }

        #[test]
        fn sites_bin_wins_over_a_sibling_zst() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let dst = tmp.path().join("both");
            copy_dir(&hot, &dst);
            let p = Paths3::new(&dst, "chr1");
            for c in [Class::Snp, Class::Indel] {
                fs::write(p.callset_sites_zst(0, c), b"not a zstd frame").unwrap();
            }
            let mut cold_meta = meta.clone();
            cold_meta.declare_cold_chunks();
            let want = fingerprint(&open_with_cache(&hot, &meta, 1 << 20, false));
            let r = open_with_cache(&dst, &cold_meta, 1 << 20, false);
            assert_eq!(fingerprint(&r), want);
        }

        #[test]
        fn corrupt_sites_zst_is_an_error_naming_the_file() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let dst = tmp.path().join("bad");
            copy_dir(&hot, &dst);
            let p = Paths3::new(&dst, "chr1");
            fs::remove_file(p.callset_sites_bin(0, Class::Snp)).unwrap();
            fs::write(p.callset_sites_zst(0, Class::Snp), b"not a zstd frame").unwrap();
            let mut cold_meta = meta.clone();
            cold_meta.declare_cold_chunks();
            let e = open_err(&dst, &cold_meta);
            assert!(e.contains("sites.bin.zst"), "{e}");
        }

        #[test]
        fn missing_site_list_names_both_files() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let dst = tmp.path().join("none");
            copy_dir(&hot, &dst);
            let p = Paths3::new(&dst, "chr1");
            fs::remove_file(p.callset_sites_bin(0, Class::Indel)).unwrap();
            let e = open_err(&dst, &meta);
            assert!(
                e.contains("sites.bin") && e.contains("sites.bin.zst"),
                "{e}"
            );
        }

        /// A `HapOut` reused across readers must drop the views of a reader
        /// that is gone, even when the new reader sits at the old address
        /// (views were once keyed by address). The lifetime is erased by
        /// hand: `HapOut` is invariant, so safe code cannot do this.
        #[test]
        fn hap_out_views_do_not_outlive_their_reader() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let other = tmp.path().join("other");
            copy_dir(&hot, &other);
            let open = |p: &Path| Box::new(open_with_cache(p, &meta, 1 << 20, false));
            let mut out: HapOut<'static> = HapOut::default();
            let a = open(&hot);
            let a_id = a.reader_id;
            // SAFETY: only to build the stale state; `a`'s views are never read.
            let ra: &'static ContigReader3 = unsafe { &*(&*a as *const ContigReader3) };
            ra.query_hap(0, 0, 600, false, &mut out).unwrap();
            assert!(!out.views.views.is_empty());
            assert_eq!(out.views.owner, a_id);
            let a_addr = &*a as *const ContigReader3;
            drop(a);
            let b = open(&other);
            // Usually true (same-size allocation just freed); not required.
            eprintln!("same address: {}", std::ptr::eq(a_addr, &*b));
            assert_ne!(b.reader_id, a_id);
            let rb: &'static ContigReader3 = unsafe { &*(&*b as *const ContigReader3) };
            rb.query_hap(0, 0, 600, false, &mut out).unwrap();
            assert_eq!(out.views.owner, b.reader_id);
            for (row, view, ..) in &out.views.views {
                let want = b.chunk(*row).unwrap().unwrap();
                assert_eq!(view.bytes_ptr(), want.view().bytes_ptr(), "row {row}");
            }
            let mut fresh = HapOut::default();
            b.query_hap(0, 0, 600, false, &mut fresh).unwrap();
            assert_eq!(out.calls, fresh.calls);
        }

        #[test]
        fn tiny_cache_still_reads() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let want = fingerprint(&open_with_cache(&hot, &meta, 1 << 20, false));
            let z = tmp.path().join("z");
            let zmeta = recode_store(&hot, &meta, &z, |_| Codec::Z);
            let r = open_with_cache(&z, &zmeta, 1, false);
            assert_eq!(fingerprint(&r), want);
            assert_eq!(fingerprint(&r), want);
        }

        #[test]
        fn cold_crc_checks_rebuilt_bytes() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let z = tmp.path().join("z");
            let zmeta = recode_store(&hot, &meta, &z, |_| Codec::Z);
            let p = Paths3::new(&z, "chr1");
            let rz = open_with_cache(&z, &zmeta, 1 << 20, false);
            let row = (0..18u64)
                .find(|&r| !rz.hot_chunk(r).unwrap().is_empty())
                .unwrap();
            let off = rd_u64(&fs::read(p.chunk_offset_bin()).unwrap(), row as usize) as usize;
            let len = rd_u32(&fs::read(p.chunk_len_bin()).unwrap(), row as usize) as usize;
            let good = fs::read(p.chunks_bin()).unwrap();
            let want = rz.hot_chunk(row).unwrap().to_vec();
            drop(rz);
            // Flip a payload byte so that zstd still decodes, to other bytes.
            let mut found = false;
            for at in off..off + len {
                let mut bad = good.clone();
                bad[at] ^= 0x01;
                match z_decode(&bad[off..off + len]) {
                    Ok(d) if d != want => {}
                    _ => continue,
                }
                fs::write(p.chunks_bin(), &bad).unwrap();
                let r = open_with_cache(&z, &zmeta, 1 << 20, true);
                assert!(matches!(r.chunk(row), Err(ReadError::Corrupt(_))), "{at}");
                let e = r.verify_checksums().unwrap_err();
                assert!(e.to_string().contains("checksum"), "{e}");
                // `verify_checksums` checks whatever the open option says.
                let r = open_with_cache(&z, &zmeta, 1 << 20, false);
                assert!(r.verify_checksums().is_err());
                found = true;
                break;
            }
            assert!(found, "no decodable flip found");
        }

        #[test]
        fn codec_3_is_refused() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            let z = tmp.path().join("z");
            let zmeta = recode_store(&hot, &meta, &z, |_| Codec::Z);
            let p = Paths3::new(&z, "chr1");
            let mut codecs = fs::read(p.chunk_codec_bin()).unwrap();
            let row = codecs.iter().position(|&c| c == 1).unwrap();
            codecs[row] = 3;
            fs::write(p.chunk_codec_bin(), codecs).unwrap();
            let r = open_with_cache(&z, &zmeta, 1 << 20, false);
            let e = r.chunk(row as u64).unwrap_err().to_string();
            assert!(e.contains("unknown codec id 3"), "{e}");
        }

        #[test]
        fn absent_codec_file_is_hot() {
            let tmp = tempfile::tempdir().unwrap();
            let (hot, meta) = hot_store(tmp.path());
            assert!(!Paths3::new(&hot, "chr1").chunk_codec_bin().exists());
            let r = open_with_cache(&hot, &meta, 1 << 20, true);
            assert!((0..18).all(|row| r.chunk_codec(row).unwrap() == Codec::Hot));
            assert!(r.chunk(0).is_ok());
        }
    }
}
