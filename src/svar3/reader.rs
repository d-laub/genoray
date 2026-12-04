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
//! | `pos`            | `Vec<u32>` | `n_calls`     | 0-based start (true start for deletions)     |
//! | `ilen`           | `Vec<i32>` | `n_calls`     | ALT − REF length: 0 SNP, > 0 INS, < 0 DEL    |
//! | `allele_offsets` | `Vec<i64>` | `n_calls + 1` | call `j`'s ALT is `alleles[ao[j]..ao[j+1]]`  |
//! | `alleles`        | `Vec<u8>`  | total bytes   | ALT bytes back to back (empty for a pure DEL)|
//!
//! Within a cell, calls follow the per-hap order above. `missing` lists the
//! atoms the hap is a no-call at, with the same layout; when `want_missing`
//! is false it has `n_cells + 1` zero offsets and no calls. Offsets are
//! `i64` so they view as numpy `int64` (the `Ragged` offsets dtype).
//!
//! # Errors
//!
//! `open` returns `io::Error` for a missing contig, unreadable files, a
//! `block_ntiles.bin` without exactly one entry per block, an index whose
//! size disagrees with `meta.json`, or a chunk row reaching past the
//! committed `chunks.bin` (checked once, O(rows)). Queries do not return errors: a hap
//! out of range, or chunk / LUT bytes that fail validation (corruption after
//! `open`), panic with a message naming the bad row.

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::path::Path;

use memmap2::Mmap;
use rayon::prelude::*;
use svar2_codec::{MAX_INLINE_ALT_LEN, decode_alt_inline_into, decode_snp_2bit};

use super::chunk::{CallKind, ChunkView, Class, SiteOut};
use super::layout::Paths3;
use super::meta::Meta3;

/// Chunk views parsed by one [`HapOut`] are kept up to this many at a time
/// (consecutive cells usually share region and block, so the same chunks).
const VIEW_CACHE_CAP: usize = 64;

/// A read-only file mapping clamped to its committed length.
#[derive(Debug)]
struct Bytes {
    map: Option<Mmap>,
    len: usize,
}

impl Bytes {
    fn open(path: &Path, committed: u64) -> io::Result<Self> {
        if committed == 0 {
            return Ok(Bytes { map: None, len: 0 });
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
            len,
        })
    }

    #[inline]
    fn get(&self) -> &[u8] {
        match &self.map {
            Some(m) => &m[..self.len],
            None => &[],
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
    /// 0-based start; a deletion's true start even from a continuation row.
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
}

/// Small cache of parsed chunks: [`ChunkView::parse`] validates every hap
/// run of the block, so re-parsing per hap would cost `O(block haps)` each.
#[derive(Debug, Default)]
struct ViewCache<'a> {
    /// Address of the reader the cached views belong to.
    owner: usize,
    views: Vec<(u64, ChunkView<'a>)>,
}

/// Reusable per-hap output (and scratch): [`ContigReader3::query_hap`] clears
/// and refills it, reusing its capacity.
#[derive(Debug, Default)]
pub struct HapOut<'a> {
    pub calls: Vec<Call<'a>>,
    pub missing: Vec<Call<'a>>,
    views: ViewCache<'a>,
}

/// Flat CSR call buffers over a batch's cells; layout in the module doc.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallsCsr {
    pub offsets: Vec<i64>,
    pub pos: Vec<u32>,
    pub ilen: Vec<i32>,
    pub allele_offsets: Vec<i64>,
    pub alleles: Vec<u8>,
}

impl CallsCsr {
    fn with_cells(n_cells: usize) -> Self {
        let mut offsets = Vec::with_capacity(n_cells + 1);
        offsets.push(0);
        CallsCsr {
            offsets,
            pos: Vec::new(),
            ilen: Vec::new(),
            allele_offsets: vec![0],
            alleles: Vec::new(),
        }
    }

    fn push_cell(&mut self, calls: &[Call]) {
        for c in calls {
            self.pos.push(c.pos);
            self.ilen.push(c.ilen);
            self.alleles.extend_from_slice(c.alt.bytes());
            self.allele_offsets.push(self.alleles.len() as i64);
        }
        self.offsets.push(self.pos.len() as i64);
    }

    /// Concatenate per-thread parts, in order, rebasing their offsets.
    fn concat(parts: &[CallsCsr], n_cells: usize) -> Self {
        let n_calls: usize = parts.iter().map(|p| p.pos.len()).sum();
        let n_bytes: usize = parts.iter().map(|p| p.alleles.len()).sum();
        let mut out = CallsCsr {
            offsets: Vec::with_capacity(n_cells + 1),
            pos: Vec::with_capacity(n_calls),
            ilen: Vec::with_capacity(n_calls),
            allele_offsets: Vec::with_capacity(n_calls + 1),
            alleles: Vec::with_capacity(n_bytes),
        };
        out.offsets.push(0);
        out.allele_offsets.push(0);
        for p in parts {
            let (cb, ab) = (out.pos.len() as i64, out.alleles.len() as i64);
            out.offsets.extend(p.offsets[1..].iter().map(|&o| o + cb));
            out.allele_offsets
                .extend(p.allele_offsets[1..].iter().map(|&o| o + ab));
            out.pos.extend_from_slice(&p.pos);
            out.ilen.extend_from_slice(&p.ilen);
            out.alleles.extend_from_slice(&p.alleles);
        }
        out
    }
}

/// Result of [`ContigReader3::query_batch`]: calls and missing records per
/// cell, in cell order (module doc).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchOut3 {
    pub calls: CallsCsr,
    pub missing: CallsCsr,
}

/// One site (unioned over callsets by `(pos, class, key)`) of
/// [`ContigReader3::site_counts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiteCount {
    /// 0-based start (true start for deletions).
    pub pos: u32,
    pub class: Class,
    /// SNP: 2-bit code; indel: svar2 u32 key.
    pub key: u32,
    /// Haplotypes of every callset whose site list has the site.
    pub n_listed_haps: u64,
    /// No-calls at the site, summed over every matching chunk row.
    pub n_missing: u64,
}

/// One callset's site list on this contig (spec §5.2): `[Snp, Indel]`
/// position and key columns, sorted by `(pos, key)`, plus its hap count.
#[derive(Debug)]
struct CallsetSites {
    n_haps: u64,
    pos: [Bytes; 2],
    key: [Bytes; 2],
}

impl CallsetSites {
    fn lists(&self, class: Class, pos: u32, key: u32) -> bool {
        let (p, k) = (
            self.pos[class as usize].get(),
            self.key[class as usize].get(),
        );
        let n = p.len() / 4;
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if (rd_u32(p, mid), rd_u32(k, mid)) < (pos, key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo < n && rd_u32(p, lo) == pos && rd_u32(k, lo) == key
    }
}

/// mmap-backed reader of one contig of an SVAR3 store.
#[derive(Debug)]
pub struct ContigReader3 {
    chunks: Bytes,
    chunk_offset: Bytes,
    chunk_len: Bytes,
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
    /// Rows of `lut_offsets` (`n_long + 1`, or 0 when absent).
    n_lut_offsets: usize,
}

impl ContigReader3 {
    /// Open `contig` of the store at `store` described by `meta`.
    pub fn open(store: &Path, contig: &str, meta: &Meta3) -> io::Result<Self> {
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
        // Every non-empty chunk must lie inside the committed chunks.bin, so
        // queries never index past it.
        let (offs, lens) = (chunk_offset.get(), chunk_len.get());
        for r in 0..rows as usize {
            let len = rd_u32(lens, r) as u64;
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
            let cols = |f: &dyn Fn(Class) -> std::path::PathBuf| -> io::Result<[Bytes; 2]> {
                Ok([open_col(f(Class::Snp))?, open_col(f(Class::Indel))?])
            };
            let (pos, key) = (
                cols(&|c| p.callset_pos_bin(i, c))?,
                cols(&|c| p.callset_key_bin(i, c))?,
            );
            for c in 0..2 {
                if pos[c].len != key[c].len || pos[c].len % 4 != 0 {
                    return Err(invalid(format!(
                        "callset {i} site list of {contig} has mismatched pos/key files"
                    )));
                }
            }
            callsets.push(CallsetSites {
                n_haps: blocks.iter().map(|b| b.n_haps as u64).sum(),
                pos,
                key,
            });
        }
        Ok(ContigReader3 {
            callsets,
            chunks,
            chunk_offset,
            chunk_len,
            lut: Bytes::open(&p.long_alleles_bin(), committed.long_alleles)?,
            n_lut_offsets: lut_offsets.len / 8,
            lut_offsets,
            block_ntiles,
            block_row_start,
            block_hap_end,
            tile_size: meta.tile_size,
        })
    }

    /// Total haplotypes over all blocks.
    pub fn n_haps(&self) -> u32 {
        self.block_hap_end.last().copied().unwrap_or(0)
    }

    pub fn tile_size(&self) -> u32 {
        self.tile_size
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

    /// Parsed chunk at chunk-index `row`, or `None` for an empty chunk.
    fn chunk(&self, row: u64) -> Option<ChunkView<'_>> {
        let r = row as usize;
        let len = rd_u32(self.chunk_len.get(), r) as usize;
        if len == 0 {
            return None;
        }
        let off = rd_u64(self.chunk_offset.get(), r) as usize;
        let bytes = off
            .checked_add(len)
            .and_then(|end| self.chunks.get().get(off..end))
            .unwrap_or_else(|| panic!("SVAR3 chunk row {row} runs past chunks.bin"));
        Some(
            ChunkView::parse(bytes)
                .unwrap_or_else(|e| panic!("SVAR3 chunk row {row} is corrupt: {e}")),
        )
    }

    /// Long allele `row` of the LUT.
    fn lut_allele(&self, row: u32) -> &[u8] {
        let r = row as usize;
        assert!(
            r + 1 < self.n_lut_offsets,
            "SVAR3 long-allele row {row} out of range"
        );
        let offs = self.lut_offsets.get();
        let (a, b) = (rd_u64(offs, r) as usize, rd_u64(offs, r + 1) as usize);
        self.lut
            .get()
            .get(a..b)
            .unwrap_or_else(|| panic!("SVAR3 long-allele row {row} runs past the LUT"))
    }

    /// (ilen, ALT) of a site's key, as in [`Call`].
    pub fn alt_of(&self, class: Class, key: u32) -> (i32, AltRef<'_>) {
        self.decode(class, key)
    }

    /// (ilen, ALT) of a site's key.
    #[inline]
    fn decode(&self, class: Class, key: u32) -> (i32, AltRef<'_>) {
        let mut buf = [0u8; MAX_INLINE_ALT_LEN];
        match class {
            Class::Snp => {
                buf[0] = decode_snp_2bit(key as u8);
                (0, AltRef::Inline(buf, 1))
            }
            // Same lanes as `svar2_codec::decode_key`, without its per-call
            // allocation: bit 0 = LUT row, then bit 31 = pure DEL, else
            // inline ALT.
            Class::Indel if key & 1 == 1 => {
                let alt = self.lut_allele(key >> 1);
                (alt.len() as i32 - 1, AltRef::Lut(alt))
            }
            Class::Indel if (key as i32) < 0 => ((key as i32) >> 1, AltRef::Inline(buf, 0)),
            Class::Indel => {
                let n = decode_alt_inline_into(key, &mut buf);
                (n as i32 - 1, AltRef::Inline(buf, n as u8))
            }
        }
    }

    /// Calls (and, if `want_missing`, missing records) of global hap `hap`
    /// overlapping `[qs, qe)`, into `out` (cleared first). See the module
    /// doc for the overlap and dedup rules and the output order. Panics if
    /// `hap >= n_haps()`.
    pub fn query_hap<'a>(
        &'a self,
        hap: u32,
        qs: u32,
        qe: u32,
        want_missing: bool,
        out: &mut HapOut<'a>,
    ) {
        out.calls.clear();
        out.missing.clear();
        let owner = self as *const Self as usize;
        if out.views.owner != owner {
            out.views.owner = owner;
            out.views.views.clear();
        }
        let (b, local) = self.locate(hap);
        let nt = self.block_ntiles[b];
        if qs > qe || nt == 0 {
            return;
        }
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
            let cached = out.views.views.iter().find(|(r, _)| *r == row);
            let view = match cached {
                Some(&(_, v)) => v,
                None => {
                    let Some(v) = self.chunk(row) else { continue };
                    if out.views.views.len() == VIEW_CACHE_CAP {
                        out.views.views.clear();
                    }
                    out.views.views.push((row, v));
                    v
                }
            };
            assert!(
                local < view.n_haps(),
                "SVAR3 chunk row {row} has {} haps, block {b} needs {}",
                view.n_haps(),
                local + 1
            );
            let ts = t as u64 * t_size as u64;
            // Decision 9: continuation rows only when tile t - 1 isn't scanned.
            let emit_cont = qs as u64 >= ts;
            let qs_off = (qs as u64).saturating_sub(ts) as u32;
            let qe_off = (qe_scan - ts).min(u32::MAX as u64) as u32;
            let keep = |s: &SiteOut| -> Option<u32> {
                let pos = match s.cont_start {
                    None => ts + s.pos_off as u64,
                    Some(_) if !emit_cont => return None,
                    Some(c) => u64::try_from(ts as i64 + c as i64).ok()?,
                };
                (pos < qe as u64 && pos + 1 + s.del_len as u64 > qs as u64).then_some(pos as u32)
            };
            for class in [Class::Snp, Class::Indel] {
                let range = view.candidate_range(class, qs_off, qe_off);
                if range.is_empty() {
                    continue;
                }
                let kinds: &[CallKind] = if want_missing {
                    &[CallKind::Carrier, CallKind::Missing]
                } else {
                    &[CallKind::Carrier]
                };
                for &kind in kinds {
                    let dst = match kind {
                        CallKind::Carrier => &mut out.calls,
                        CallKind::Missing => &mut out.missing,
                    };
                    view.hap_calls(local, range.clone(), kind, |idx| {
                        let s = view.site(idx);
                        if let Some(pos) = keep(&s) {
                            let (ilen, alt) = self.decode(s.class, s.key);
                            dst.push(Call {
                                pos,
                                ilen,
                                alt,
                                block: b as u32,
                                tile: t,
                                chunk_site: idx,
                                class: s.class,
                                key: s.key,
                            });
                        }
                    });
                }
            }
        }
        // Tiles are scanned in order, but SNP/indel rows of a tile and the
        // continuation rows (reported at earlier positions) need merging.
        let order = |c: &Call| (c.pos, c.class as u8, c.key);
        out.calls.sort_unstable_by_key(order);
        out.missing.sort_unstable_by_key(order);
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
    pub fn site_counts(&self, qs: u32, qe: u32) -> Vec<SiteCount> {
        let mut acc: BTreeMap<(u32, u8, u32), (Class, u64)> = BTreeMap::new();
        if qs > qe {
            return Vec::new();
        }
        let qe_scan = (qe as u64).max(qs as u64 + 1);
        let t_size = self.tile_size as u64;
        let overlaps =
            |pos: u64, del_len: u32| pos < qe as u64 && pos + 1 + del_len as u64 > qs as u64;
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
                let Some(view) = self.chunk(self.block_row_start[b] + t) else {
                    continue;
                };
                let ts = t * t_size;
                let qs_off = (qs as u64).saturating_sub(ts) as u32;
                let qe_off = (qe_scan - ts).min(u32::MAX as u64) as u32;
                for class in [Class::Snp, Class::Indel] {
                    for idx in view.candidate_range(class, qs_off, qe_off) {
                        let s = view.site(idx);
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
                            Some(_) if t != t_lo => {}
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
                let Some(view) = self.chunk(self.block_row_start[b] + t) else {
                    continue;
                };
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
        acc.into_iter()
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
            .collect()
    }

    /// [`Self::query_hap`] for every `(region, hap)` cell, `region` indexing
    /// `regions` (`[start, end)` pairs), in parallel. Results are in cell
    /// order; layout in the module doc. Panics on a region index or hap out
    /// of range.
    pub fn query_batch(
        &self,
        cells: &[(u32, u32)],
        regions: &[(u32, u32)],
        want_missing: bool,
    ) -> BatchOut3 {
        let per_task = cells
            .len()
            .div_ceil(rayon::current_num_threads() * 4)
            .max(1);
        let parts: Vec<BatchOut3> = cells
            .par_chunks(per_task)
            .map(|chunk| {
                let mut scratch = HapOut::default();
                let mut part = BatchOut3 {
                    calls: CallsCsr::with_cells(chunk.len()),
                    missing: CallsCsr::with_cells(chunk.len()),
                };
                for &(r, hap) in chunk {
                    let (qs, qe) = regions[r as usize];
                    self.query_hap(hap, qs, qe, want_missing, &mut scratch);
                    part.calls.push_cell(&scratch.calls);
                    part.missing.push_cell(&scratch.missing);
                }
                part
            })
            .collect();
        let (calls, missing): (Vec<CallsCsr>, Vec<CallsCsr>) =
            parts.into_iter().map(|p| (p.calls, p.missing)).unzip();
        BatchOut3 {
            calls: CallsCsr::concat(&calls, cells.len()),
            missing: CallsCsr::concat(&missing, cells.len()),
        }
    }
}
