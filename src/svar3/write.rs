//! SVAR3 writer: one callset into a store directory (spec §7, globals
//! decisions 1, 3, 8, 12; ruling R4).
//!
//! Per contig (at most `concurrent_contigs` live at once, each driven by its
//! own OS thread so no contig can be stolen into another's rayon wait):
//! `spawn_reader(track_missing = <meta.missingness is recorded>)` →
//! [`Tiler`] → for each complete tile, in tile order, every block's chunk is
//! encoded in parallel ([`encode_chunk`]) and appended to `chunks.bin` in
//! block order. The ragged block-major chunk index, `block_ntiles.bin`, the
//! callset site list and the long-allele LUT are written when the contig's
//! stream ends. See [`super::layout`] for the file contract.
//!
//! Fields (spec §5.4, §5.7): chunks hold FORMAT values in the staged domain
//! (see [`super::chunk`]); INFO goes to `callsets/{i}/info/{name}.bin`,
//! first staged (4 bytes), then rewritten to the field's dtype. Each field's
//! dtype is resolved once every contig is done, from stats over the values
//! actually stored (as SVAR2's finalize pass), and recorded in
//! `meta.fields`.
//!
//! [`write_callset`] only updates the in-memory [`Meta3`]; the caller commits
//! (`meta.json` is the commit point, decision 3). [`convert`] does both for a
//! new store; [`append_callset`] adds a callset to an existing one (spec §8).
//!
//! # Append (spec §6, globals decision 3)
//!
//! Every append-only file is opened at its committed length and written past
//! it; nothing before that length is touched. The new callset's blocks get
//! their own chunk-index rows (block-major, so they follow the old rows) and
//! `block_ntiles` entries, which may cover more tiles than older blocks.
//! Its long insertions continue the contig's LUT (rows after the committed
//! count); one already in the LUT at the same position reuses that row, so
//! a site two callsets list has one key. A contig the store has but the
//! callset lacks gets an empty site list and `block_ntiles` zeros; a contig
//! new to the store gets empty site lists for every older callset and zeros
//! for every older block. Fields must be the store's (same names and
//! categories); the new values are checked against, and written in, the
//! store's resolved dtypes, which never change.
//!
//! An append that makes a store `n` callsets wide also writes, per contig,
//! `site_ids/{n}.bin`: the union of every callset's site list as site ids
//! ([`super::site_ids`]), streamed from the mmapped site lists (at most
//! `concurrent_contigs` contigs at once). It is a new file, never a
//! rewrite; once the new `meta.json` is committed the older maps are
//! deleted, and recovery deletes every map but the committed count's.
//! A reader opened before an append (on the older `meta.json`) must reopen
//! to query ids once its map is deleted; its other queries are unaffected.
//! Every append declares the `site_ids_map` feature (also on a store from a
//! build without it, whose maps this append writes in full).
//!
//! # Chunk checksums (`chunk_crc32.bin`, feature `chunk_checksum`)
//!
//! Each chunk's CRC-32 is computed on the encode pool, next to its
//! encoding, and kept with its index row; the column is appended with the
//! index. Every new store has the feature; an append writes the column iff
//! the store has it, so its rows always cover every chunk-index row.
//!
//! # `ilen_prefix.bin` (spec §5.6, `meta.ilen_prefix`)
//!
//! Built per contig by [`IlenPrefix`] from the same tile stream: each
//! original indel row adds its `ilen` to its carriers' running sums
//! (continuation rows are skipped, so a deletion counts once, in its start
//! tile). An append writes rows for its own blocks only, after the
//! committed length (layout in [`super::layout`]).

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

use crossbeam_channel::bounded;
use rayon::prelude::*;

use crate::error::ConversionError;
use crate::field::{FieldCategory, FieldSpec, StorageDtype};
use crate::field_finalize::{ResolvedField, ScanStats, check_fits, encode_staged, resolve_field};
use crate::logging::EventSink;
use crate::nrvk::LongAlleleTableWriter;
use crate::orchestrator::{ReaderCtx, SourceSpec, spawn_reader};
use crate::record_source::{PhaseFlags, PhaseTally};

use super::chunk::{
    ChunkIn, Class, FormatIn, HapCoding, SiteIn, chunk_uses_hap_dict, encode_chunk,
    encode_chunk_with,
};
use super::direct::{convert_contigs, open_source, plan_contigs, write_contig_direct};
use super::ilen_prefix;
use super::layout::Paths3;
use super::meta::{BlockMeta, CallsetMeta, CommittedLens, Meta3, Missingness, Phasing, sync_dir};
use super::reader::Bytes;
use super::site_ids;
use super::sitelist;
use super::tile::{CallsetSites, LutKnown, Tile, Tiler};

/// Knobs for one [`write_callset`] call. Store-wide settings (`tile_size`,
/// `block_size`, `ploidy`) come from the [`Meta3`] being written.
#[derive(Debug, Clone)]
pub struct WriteParams {
    /// The callset's samples, in source column order; they become the next
    /// blocks of the store, in this order.
    pub samples: Vec<String>,
    /// Source paths, recorded in `CallsetMeta::sources`.
    pub sources: Vec<String>,
    pub fasta: Option<String>,
    /// Variants per `DenseChunk` from the reader.
    pub chunk_size: usize,
    pub skip_out_of_scope: bool,
    pub check_ref: crate::normalize::CheckRef,
    /// Reader-side processing threads (per contig).
    pub processing_threads: usize,
    /// `DenseChunk` channel capacity (per contig).
    pub dense_cap: usize,
    /// Long-allele staging buffer bytes (per contig).
    pub long_allele_capacity: usize,
    /// Contigs converted at once.
    pub concurrent_contigs: usize,
    /// Threads encoding the blocks of one tile, shared by every contig.
    pub encode_threads: usize,
    /// INFO and FORMAT fields to store (SVAR2 manifest semantics); their
    /// order is the `meta.fields` order.
    pub fields: Vec<FieldSpec>,
    /// Force every chunk's haplotype coding (tests and benchmarks). `None`:
    /// the cheapest by exact cost ([`encode_chunk`]). Forcing a dictionary
    /// on a store with FORMAT fields panics.
    pub hap_coding: Option<HapCoding>,
}

/// What one contig's write produced.
pub(super) struct ContigOut {
    pub(super) committed: CommittedLens,
    pub(super) dropped: u64,
    /// Per `WriteParams::fields` entry: stats over the stored values.
    pub(super) stats: Vec<ScanStats>,
    /// Phase states of the het calls the contig's reader served.
    pub(super) phase: PhaseFlags,
    /// Some chunk written is a hap-dictionary chunk.
    pub(super) hap_dict: bool,
}

/// How [`convert_svar2`] turns SVAR2 contigs into SVAR3 ones. Both write the
/// same bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Svar2Engine {
    /// Block by block from the SVAR2 columns ([`super::direct`]). `budget`:
    /// peak RSS bytes, the caller's own if `strict`, else a detected one.
    /// `WriteParams::concurrent_contigs` 0 lets it choose.
    Direct { budget: Option<u64>, strict: bool },
    /// Through the record reader and the `Tiler`, as for every other source.
    /// Also used for appends and for `tile_size > 2^30`.
    Merge,
}

/// The largest tile the direct engine takes.
pub(crate) const DIRECT_MAX_TILE: u32 = 1 << 30;

/// Settings of the direct engine for the contigs sharing a [`ContigCtx`].
#[derive(Debug, Clone, Copy)]
pub(super) struct DirectCx {
    /// Bytes one contig may use.
    pub(super) band_budget: u64,
    /// The caller set the budget.
    pub(super) strict: bool,
    /// Test override of the band length in tiles.
    pub(super) band_tiles: Option<u32>,
}

/// FORMAT layout every chunk of a callset shares.
pub(super) struct FormatSpec {
    pub(super) ploidy: u32,
    /// Per FORMAT field (in `fields` order): staged float?
    pub(super) fields: Vec<bool>,
    /// A forced haplotype coding (`WriteParams::hap_coding`).
    pub(super) coding: Option<HapCoding>,
}

impl FormatSpec {
    fn new(fields: &[FieldSpec], ploidy: u32, coding: Option<HapCoding>) -> Self {
        let fields = fields
            .iter()
            .filter(|f| f.category == FieldCategory::Format)
            .map(|f| f.stage_is_float())
            .collect();
        FormatSpec {
            ploidy,
            fields,
            coding,
        }
    }
}

/// Indices into `fields` of the given category, in order.
pub(super) fn field_idx(fields: &[FieldSpec], cat: FieldCategory) -> Vec<usize> {
    (0..fields.len())
        .filter(|&i| fields[i].category == cat)
        .collect()
}

pub(super) fn io_err(context: impl Into<String>) -> impl FnOnce(io::Error) -> ConversionError {
    let context = context.into();
    move |source| ConversionError::Io { context, source }
}

/// An exclusive advisory lock (`flock`) on a store's `.lock` file
/// ([`super::layout::lock_file`]), held for the whole of one write and
/// released on drop. A store takes a single writer: a second writer fails
/// fast instead of waiting. Readers never lock.
pub struct StoreLock {
    _file: File,
}

impl StoreLock {
    /// Lock `store` (which must exist) without blocking. If another writer
    /// holds the lock, errors with an I/O error saying the store is being
    /// written by another process.
    pub fn acquire(store: &Path) -> Result<Self, ConversionError> {
        let path = super::layout::lock_file(store);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(io_err(format!("open {}", path.display())))?;
        Self::lock(store, &path, file)
    }

    /// A shared lock on a store that is only read (a rewrite's source): many
    /// readers hold it at once, a writer (`acquire`) is excluded, and it is
    /// refused while a writer holds the store. An existing lock file is
    /// opened read-only (`flock` needs no write access). With no lock file
    /// and no right to create one (a permission or read-only-filesystem
    /// error), there is nothing to lock: `Ok(None)`, and the read is
    /// unguarded. That is safe only while no one else writes the store: we
    /// cannot write it, but a process with more rights (another user, or a
    /// read-write mount) could still start an append during the read.
    pub fn acquire_for_read(store: &Path) -> Result<Option<Self>, ConversionError> {
        let path = super::layout::lock_file(store);
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                match OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(&path)
                {
                    Ok(f) => f,
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem
                        ) =>
                    {
                        return Ok(None);
                    }
                    Err(e) => return Err(io_err(format!("open {}", path.display()))(e)),
                }
            }
            Err(e) => return Err(io_err(format!("open {}", path.display()))(e)),
        };
        match file.try_lock_shared() {
            Ok(()) => Ok(Some(Self { _file: file })),
            Err(fs::TryLockError::WouldBlock) => Err(Self::busy(store)),
            Err(fs::TryLockError::Error(e)) => Err(io_err(format!("lock {}", path.display()))(e)),
        }
    }

    fn busy(store: &Path) -> ConversionError {
        ConversionError::Io {
            context: format!(
                "{}: store is being written by another process (an SVAR3 store \
                 takes a single writer at a time)",
                store.display()
            ),
            source: io::Error::from(io::ErrorKind::WouldBlock),
        }
    }

    fn lock(store: &Path, path: &Path, file: File) -> Result<Self, ConversionError> {
        match file.try_lock() {
            Ok(()) => Ok(Self { _file: file }),
            Err(fs::TryLockError::WouldBlock) => Err(Self::busy(store)),
            Err(fs::TryLockError::Error(e)) => Err(io_err(format!("lock {}", path.display()))(e)),
        }
    }
}

/// Delete the store (or file or symlink) at `path`, under the store's writer
/// lock so a store being written is never deleted from under its writer.
pub fn remove_store(path: &Path) -> Result<(), ConversionError> {
    let ctx = || format!("remove {}", path.display());
    if path.is_dir() && !path.is_symlink() {
        let _lock = StoreLock::acquire(path)?;
        fs::remove_dir_all(path).map_err(io_err(ctx()))
    } else {
        fs::remove_file(path).map_err(io_err(ctx()))
    }
}

pub(super) fn create_dir(dir: &Path) -> Result<(), ConversionError> {
    fs::create_dir_all(dir).map_err(io_err(format!("create_dir_all {}", dir.display())))
}

/// Write `bytes` to `path` (truncating) and fsync it.
pub(super) fn write_synced(path: &Path, bytes: &[u8]) -> Result<(), ConversionError> {
    let mut f = File::create(path).map_err(io_err(format!("create {}", path.display())))?;
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .map_err(io_err(format!("write {}", path.display())))
}

pub(super) fn u32s_le(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) fn u64s_le(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Remove `path` if it exists.
fn remove_if_exists(path: &Path) -> Result<(), ConversionError> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => {
            Err(io_err(format!("remove {}", path.display()))(e))
        }
        _ => Ok(()),
    }
}

/// Write a callset site list as `sites.bin` (`bytes` is the list), removing a
/// `sites.bin.zst` beside it: a directory never holds both.
pub(super) fn write_sites_bin(
    paths: &Paths3,
    callset: usize,
    class: Class,
    bytes: &[u8],
) -> Result<(), ConversionError> {
    write_synced(&paths.callset_sites_bin(callset, class), bytes)?;
    remove_if_exists(&paths.callset_sites_zst(callset, class))
}

/// Write a callset site list as `sites.bin.zst` (`zst` is
/// [`cold::sites_encode`]'s output), removing a `sites.bin` beside it.
pub(super) fn write_sites_zst(
    paths: &Paths3,
    callset: usize,
    class: Class,
    zst: &[u8],
) -> Result<(), ConversionError> {
    write_synced(&paths.callset_sites_zst(callset, class), zst)?;
    remove_if_exists(&paths.callset_sites_bin(callset, class))
}

pub(super) fn file_len(path: &Path) -> Result<u64, ConversionError> {
    Ok(fs::metadata(path)
        .map_err(io_err(format!("stat {}", path.display())))?
        .len())
}

/// Open `path` (created if absent) for writing at byte `base`: anything past
/// `base` (an uncommitted write) is dropped, earlier bytes are kept.
pub(super) fn open_at(path: &Path, base: u64) -> Result<File, ConversionError> {
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(path)
        .map_err(io_err(format!("open {}", path.display())))?;
    f.set_len(base)
        .and_then(|_| f.seek(SeekFrom::Start(base)).map(|_| ()))
        .map_err(io_err(format!("truncate {} to {base}", path.display())))?;
    Ok(f)
}

/// Write `bytes` to `path` at byte `base` (see [`open_at`]) and fsync it.
pub(super) fn append_synced(path: &Path, base: u64, bytes: &[u8]) -> Result<(), ConversionError> {
    let mut f = open_at(path, base)?;
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .map_err(io_err(format!("write {}", path.display())))
}

/// The first `len` bytes of `path` (its committed prefix).
pub(super) fn read_prefix(path: &Path, len: u64) -> Result<Vec<u8>, ConversionError> {
    let mut b = fs::read(path).map_err(io_err(format!("read {}", path.display())))?;
    if (b.len() as u64) < len {
        return Err(ConversionError::Input(format!(
            "{} has {} bytes, fewer than its committed {len}",
            path.display(),
            b.len()
        )));
    }
    b.truncate(len as usize);
    Ok(b)
}

/// Encode block `[lo, hi)` of `tile`: every row with at least one carrier or
/// missing call in the block (spec §5.3), plus, in the first block
/// (`lo == 0`), every row with no call in any block. `None` when no row
/// qualifies, i.e. an empty chunk.
fn encode_block(
    tile: &Tile,
    tile_start: u32,
    lo: u32,
    hi: u32,
    fmt: &FormatSpec,
) -> Option<Vec<u8>> {
    let mut snp = Vec::new();
    let mut indel = Vec::new();
    // Per FORMAT field, per class: one value row per kept site.
    let mut vals: Vec<[Vec<Vec<u32>>; 2]> = fmt.fields.iter().map(|_| Default::default()).collect();
    for s in &tile.sites {
        let carriers = s.carriers.slice(lo, hi);
        let missing = s.missing.slice(lo, hi);
        // A site with no call in any block (only `write_view` makes one:
        // conversion drops zero-carrier atoms) still needs one chunk row,
        // in the callset's first block, so `call_rate` (which enumerates
        // chunk rows) lists it.
        let anchor = lo == 0 && s.carriers.is_empty() && s.missing.is_empty();
        if carriers.is_empty() && missing.is_empty() && !anchor {
            continue;
        }
        for (f, v) in vals.iter_mut().enumerate() {
            v[s.class as usize].push(
                carriers
                    .iter()
                    .map(|&h| s.format.get(f, (h + lo) / fmt.ploidy))
                    .collect(),
            );
        }
        let row = SiteIn {
            pos_off: s.pos - tile_start,
            key: s.key,
            cont_start: s.cont_start,
            del_len: s.del_len,
            carriers,
            missing,
            dup: s.dup,
        };
        match s.class {
            Class::Snp => snp.push(row),
            Class::Indel => indel.push(row),
        }
    }
    if snp.is_empty() && indel.is_empty() {
        return None;
    }
    let format = fmt
        .fields
        .iter()
        .zip(vals)
        .map(|(&is_float, [s, i])| FormatIn {
            is_float,
            values: s.into_iter().chain(i).collect(),
        })
        .collect();
    let c = ChunkIn {
        n_haps: hi - lo,
        ploidy: fmt.ploidy,
        snp,
        indel,
        format,
    };
    Some(match fmt.coding {
        None => encode_chunk(&c),
        Some(coding) => encode_chunk_with(&c, coding),
    })
}

/// Appends one contig's chunks in (tile, block) order and accumulates the
/// block-major chunk index in memory (it is written once the contig ends,
/// since a block's rows must be contiguous).
pub(super) struct ChunkWriter {
    out: File,
    /// Length of `chunks.bin` so far.
    end: u64,
    /// Per block, per tile: offset into `chunks.bin` and length (0 = empty).
    offsets: Vec<Vec<u64>>,
    lens: Vec<Vec<u32>>,
    /// Per block, per tile: the chunk's CRC-32 (0 = empty), when the store
    /// has `chunk_crc32.bin`.
    crcs: Option<Vec<Vec<u32>>>,
    /// Tiles recorded so far for every block (`0..next_tile`).
    next_tile: u32,
    /// Blocks of tile `next_tile` recorded so far.
    next_block: usize,
    /// Some chunk written is a hap-dictionary chunk.
    wrote_dict: bool,
}

/// Adjacent chunks are joined into one write of at most this many bytes.
const WRITE_RUN: usize = 1 << 20;

/// Write `chunks`, which lie back to back in `file` from `at`, in one call.
fn write_run(file: &File, at: u64, chunks: &[(u64, Vec<u8>)]) -> io::Result<()> {
    match chunks {
        [(_, bytes)] => file.write_all_at(bytes, at),
        _ => {
            let mut joined = Vec::with_capacity(chunks.iter().map(|c| c.1.len()).sum());
            for (_, bytes) in chunks {
                joined.extend_from_slice(bytes);
            }
            file.write_all_at(&joined, at)
        }
    }
}

impl ChunkWriter {
    /// Write chunks to `path` after its first `base` bytes (0 for a new
    /// contig), with a CRC-32 per chunk iff `checksum`.
    pub(super) fn create(
        path: &Path,
        n_blocks: usize,
        base: u64,
        checksum: bool,
    ) -> Result<Self, ConversionError> {
        Ok(Self {
            out: open_at(path, base)?,
            end: base,
            offsets: vec![Vec::new(); n_blocks],
            lens: vec![Vec::new(); n_blocks],
            crcs: checksum.then(|| vec![Vec::new(); n_blocks]),
            next_tile: 0,
            next_block: 0,
            wrote_dict: false,
        })
    }

    /// Record the next block's chunk of tile `next_tile`, at `end`.
    fn push_row(&mut self, len: u32, crc: u32) {
        let b = self.next_block;
        self.offsets[b].push(self.end);
        self.lens[b].push(len);
        if let Some(c) = &mut self.crcs {
            c[b].push(crc);
        }
        self.end += len as u64;
        self.next_block += 1;
        if self.next_block == self.offsets.len() {
            self.next_block = 0;
            self.next_tile += 1;
        }
    }

    /// Record empty rows for every tile before `tile` not yet recorded. A
    /// tile begun by [`Self::append`] must have all its blocks first.
    pub(super) fn skip_to(&mut self, tile: u32) {
        while self.next_tile < tile {
            assert_eq!(self.next_block, 0, "tile {} is incomplete", self.next_tile);
            if self.offsets.is_empty() {
                self.next_tile = tile;
            }
            for _ in 0..self.offsets.len() {
                self.push_row(0, 0);
            }
        }
    }

    /// Append `chunks`, the chunks from `(tile, block)` on in (tile, block)
    /// order (they may run into later tiles); `None` is an empty chunk. Each
    /// is `(bytes, CRC-32)`; the CRC is ignored without checksums. The first
    /// call for a tile may skip tiles (empty rows are recorded for them);
    /// otherwise `(tile, block)` must continue the last call. `any_dict`:
    /// some chunk here is a hap-dictionary chunk. The chunks are written on
    /// `pool` at offsets fixed by their order.
    pub(super) fn append(
        &mut self,
        tile: u32,
        block: u32,
        chunks: Vec<Option<(Vec<u8>, u32)>>,
        any_dict: bool,
        pool: &rayon::ThreadPool,
    ) -> Result<(), ConversionError> {
        if block == 0 && self.next_block == 0 {
            self.skip_to(tile);
        }
        assert!(
            (tile, block as usize) == (self.next_tile, self.next_block),
            "chunks out of order: ({tile}, {block}) after ({}, {})",
            self.next_tile,
            self.next_block
        );
        if self.offsets.is_empty() {
            self.next_tile += 1;
            return Ok(());
        }
        let checksum = self.crcs.is_some();
        // The non-empty chunks and their offsets.
        let mut writes: Vec<(u64, Vec<u8>)> = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let Some((bytes, crc)) = chunk else {
                self.push_row(0, 0);
                continue;
            };
            debug_assert_eq!(bytes.len() % 8, 0);
            let len = u32::try_from(bytes.len()).map_err(|_| {
                ConversionError::Input(format!(
                    "SVAR3 chunk for tile {} block {} is {} bytes, over the u32 \
                     chunk_len limit; use a smaller tile_size or block_size",
                    self.next_tile,
                    self.next_block,
                    bytes.len()
                ))
            })?;
            self.wrote_dict |= any_dict && chunk_uses_hap_dict(&bytes);
            writes.push((self.end, bytes));
            self.push_row(len, if checksum { crc } else { 0 });
        }
        // Split into runs of adjacent chunks.
        let mut runs = Vec::new();
        let (mut from, mut size) = (0, 0);
        for (i, (_, bytes)) in writes.iter().enumerate() {
            if i > from && size + bytes.len() > WRITE_RUN {
                runs.push(&writes[from..i]);
                (from, size) = (i, 0);
            }
            size += bytes.len();
        }
        if from < writes.len() {
            runs.push(&writes[from..]);
        }
        let file = &self.out;
        let write = |run: &&[(u64, Vec<u8>)]| write_run(file, run[0].0, run);
        match runs.as_slice() {
            [] => Ok(()),
            [run] => write(run),
            _ => pool.install(|| runs.par_iter().try_for_each(write)),
        }
        .map_err(io_err("write chunks.bin"))
    }

    /// Record `tile` (and empty rows for every skipped tile before it).
    pub(super) fn write_tile(
        &mut self,
        tile: &Tile,
        tile_size: u32,
        blocks: &[(u32, u32)],
        fmt: &FormatSpec,
        pool: &rayon::ThreadPool,
    ) -> Result<(), ConversionError> {
        assert!(
            tile.index >= self.next_tile,
            "tiles out of order: {} after {}",
            tile.index,
            self.next_tile
        );
        self.skip_to(tile.index);
        let tile_start = u32::try_from(tile.index as u64 * tile_size as u64)
            .expect("tile start exceeds u32 positions");
        let checksum = self.crcs.is_some();
        let encoded: Vec<Option<(Vec<u8>, u32)>> = pool.install(|| {
            blocks
                .par_iter()
                .map(|&(lo, hi)| {
                    encode_block(tile, tile_start, lo, hi, fmt).map(|bytes| {
                        let crc = if checksum { crc32fast::hash(&bytes) } else { 0 };
                        (bytes, crc)
                    })
                })
                .collect()
        });
        self.append(tile.index, 0, encoded, true, pool)
    }

    /// Flush + fsync `chunks.bin`, then append this callset's rows to the
    /// index files after their committed lengths (`base`). `old_blocks`
    /// zero `block_ntiles` entries come first: earlier blocks of a contig
    /// new to the store. Returns whether any chunk written is a
    /// hap-dictionary chunk.
    pub(super) fn finish(
        self,
        paths: &Paths3,
        base: &CommittedLens,
        old_blocks: usize,
    ) -> Result<bool, ConversionError> {
        let ChunkWriter {
            out,
            offsets,
            lens,
            crcs,
            next_tile,
            next_block,
            wrote_dict,
            end,
        } = self;
        assert_eq!(next_block, 0, "tile {next_tile} is incomplete");
        let len = out.metadata().map_err(io_err("stat chunks.bin"))?.len();
        if len != end {
            return Err(io_err("write chunks.bin")(io::Error::other(format!(
                "chunks.bin is {len} bytes, expected {end}"
            ))));
        }
        out.sync_all().map_err(io_err("fsync chunks.bin"))?;
        // One entry per block, even when the contig produced no tile (all
        // zeros then): every block of this callset covers the same tiles.
        let mut ntiles = vec![0; old_blocks];
        ntiles.extend(std::iter::repeat_n(next_tile, offsets.len()));
        let flat_off: Vec<u64> = offsets.into_iter().flatten().collect();
        let flat_len: Vec<u32> = lens.into_iter().flatten().collect();
        append_synced(
            &paths.chunk_offset_bin(),
            base.chunk_offset,
            &u64s_le(&flat_off),
        )?;
        append_synced(&paths.chunk_len_bin(), base.chunk_len, &u32s_le(&flat_len))?;
        // A cold store's codec column has one byte per row: the new rows are
        // hot (0), so the file keeps matching the index.
        if paths.chunk_codec_bin().exists() {
            append_synced(
                &paths.chunk_codec_bin(),
                base.chunk_offset / 8,
                &vec![0; flat_len.len()],
            )?;
        }
        if let Some(crcs) = crcs {
            let flat: Vec<u32> = crcs.into_iter().flatten().collect();
            append_synced(
                &paths.chunk_crc32_bin(),
                base.chunk_crc32.unwrap_or(0),
                &u32s_le(&flat),
            )?;
        }
        append_synced(
            &paths.block_ntiles_bin(),
            base.block_ntiles,
            &u32s_le(&ntiles),
        )?;
        Ok(wrote_dict)
    }
}

/// Accumulates one contig's `ilen_prefix.bin` rows (spec §5.6; layout in
/// [`super::layout`]). Tiles arrive in order and every row covers all of the
/// callset's haps, but the file is block-major and a block's row count is
/// known only at the end, so rows are spooled tile-major to a scratch file
/// and transposed by [`Self::finish`]. RAM stays `O(n_haps)` (the spooled
/// grid is 4 B per (tile, hap), before bit-packing: ~12 GB at 1M haps and 3000 tiles).
pub(super) struct IlenPrefix {
    spool: BufWriter<File>,
    spool_path: std::path::PathBuf,
    n_haps: u32,
    /// Per hap: summed ilen of the indels in tiles `< next_tile`.
    acc: Vec<i64>,
    /// Rows spooled so far (rows `0..next_tile`).
    next_tile: u32,
    row: Vec<u8>,
}

impl IlenPrefix {
    pub(super) fn create(paths: &Paths3, n_haps: u32) -> Result<Self, ConversionError> {
        let spool_path = paths.ilen_prefix_spool();
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&spool_path)
            .map_err(io_err(format!("create {}", spool_path.display())))?;
        Ok(Self {
            spool: BufWriter::with_capacity(1 << 20, f),
            spool_path,
            n_haps,
            acc: vec![0; n_haps as usize],
            next_tile: 0,
            row: Vec::with_capacity(4 * n_haps as usize),
        })
    }

    /// Spool `acc` as the next row.
    fn emit(&mut self) -> Result<(), ConversionError> {
        self.row.clear();
        for (h, &v) in self.acc.iter().enumerate() {
            let v = i32::try_from(v).map_err(|_| {
                ConversionError::Input(format!(
                    "ilen_prefix of haplotype {h} ({v}) overflows i32 at tile {}",
                    self.next_tile
                ))
            })?;
            self.row.extend_from_slice(&v.to_le_bytes());
        }
        self.spool
            .write_all(&self.row)
            .map_err(io_err(format!("write {}", self.spool_path.display())))
    }

    /// Spool the rows of every tile up to `tile` not yet spooled.
    fn emit_through(&mut self, tile: u32) -> Result<(), ConversionError> {
        while self.next_tile <= tile {
            self.emit()?;
            self.next_tile += 1;
        }
        Ok(())
    }

    /// As [`Self::push`], from the sum of `ilen` over `tile`'s original
    /// indel rows per hap, given per block as `(first hap, sums)`; an absent
    /// block adds nothing. Call it for every emitted tile, even with no
    /// sums; a tile may be split over several calls.
    pub(super) fn push_sums(
        &mut self,
        tile: u32,
        sums: &[(u32, Vec<i64>)],
    ) -> Result<(), ConversionError> {
        debug_assert!(tile + 1 >= self.next_tile, "tiles out of order");
        self.emit_through(tile)?;
        for (lo, block) in sums {
            let lo = *lo as usize;
            for (a, &s) in self.acc[lo..lo + block.len()].iter_mut().zip(block) {
                *a += s;
            }
        }
        Ok(())
    }

    /// Spool the rows of every tile up to `tile.index` (skipped tiles repeat
    /// the running sum), then add `tile`'s indels. Continuation rows are
    /// skipped: a deletion counts once, in its start tile.
    pub(super) fn push(&mut self, tile: &Tile) -> Result<(), ConversionError> {
        debug_assert!(tile.index >= self.next_tile, "tiles out of order");
        self.emit_through(tile.index)?;
        for s in &tile.sites {
            if s.cont_start.is_some() || s.ilen == 0 {
                continue;
            }
            for h in s.carriers.slice(0, self.n_haps) {
                self.acc[h as usize] += s.ilen as i64;
            }
        }
        Ok(())
    }

    /// Spool the total row, then append the rows, packed
    /// ([`super::ilen_prefix`]), to `ilen_prefix.bin` / `ilen_prefix_dir.bin`
    /// after their committed `base` bytes, block-major: first one zero row
    /// (width 0, no data) per block of `old_blocks` (earlier blocks, when the
    /// contig is new to the store: no tile, so their only row is a zero
    /// total), then for each of `blocks` its `next_tile + 1` rows. Deletes
    /// the spool.
    pub(super) fn finish(
        mut self,
        paths: &Paths3,
        base: (u64, u64),
        old_blocks: usize,
        blocks: &[(u32, u32)],
    ) -> Result<(), ConversionError> {
        self.emit()?;
        let IlenPrefix {
            spool,
            spool_path,
            n_haps,
            next_tile,
            ..
        } = self;
        let mut spool = spool
            .into_inner()
            .map_err(|e| io_err(format!("flush {}", spool_path.display()))(e.into_error()))?;
        let path = paths.ilen_prefix_bin();
        let dir_path = paths.ilen_prefix_dir_bin();
        let mut out = BufWriter::with_capacity(1 << 20, open_at(&path, base.0)?);
        let mut dir = BufWriter::with_capacity(1 << 16, open_at(&dir_path, base.1)?);
        let werr = |p: &Path| io_err(format!("write {}", p.display()));
        let zero = ilen_prefix::pack_row(&[], base.0, &mut Vec::new());
        for _ in 0..old_blocks {
            dir.write_all(&zero).map_err(werr(&dir_path))?;
        }
        let mut off = base.0;
        let (mut buf, mut vals, mut data) = (Vec::new(), Vec::new(), Vec::new());
        for &(lo, hi) in blocks {
            buf.resize(4 * (hi - lo) as usize, 0);
            for t in 0..=next_tile as u64 {
                spool
                    .seek(SeekFrom::Start(4 * (t * n_haps as u64 + lo as u64)))
                    .and_then(|_| io::Read::read_exact(&mut spool, &mut buf))
                    .map_err(io_err(format!("read {}", spool_path.display())))?;
                vals.clear();
                vals.extend(
                    buf.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| i32::from_le_bytes(c)),
                );
                data.clear();
                let e = ilen_prefix::pack_row(&vals, off, &mut data);
                out.write_all(&data).map_err(werr(&path))?;
                dir.write_all(&e).map_err(werr(&dir_path))?;
                off += data.len() as u64;
            }
        }
        for (w, p) in [(out, &path), (dir, &dir_path)] {
            let f = w
                .into_inner()
                .map_err(|e| io_err(format!("flush {}", p.display()))(e.into_error()))?;
            f.sync_all().map_err(werr(p))?;
        }
        drop(spool);
        fs::remove_file(&spool_path).map_err(io_err(format!("remove {}", spool_path.display())))?;
        Ok(())
    }
}

/// Rows of one read from a site spool (8 B each).
const SPOOL_ROWS: u64 = 1 << 20;

/// A class's distinct site keys, in at most 8 B per key (at least 512 KiB).
#[derive(Default)]
struct KeySet {
    /// Keys seen, repeats included, up to `limit` of them.
    keys: Vec<u32>,
    limit: usize,
}

impl KeySet {
    fn insert(&mut self, key: u32) {
        if self.keys.last() == Some(&key) {
            return;
        }
        if self.keys.len() >= self.limit {
            self.compact();
        }
        self.keys.push(key);
    }

    fn compact(&mut self) {
        self.keys.sort_unstable();
        self.keys.dedup();
        self.limit = (2 * self.keys.len()).max(1 << 16);
        self.keys.reserve_exact(self.limit - self.keys.len());
    }

    fn into_sorted(mut self) -> Vec<u32> {
        self.compact();
        self.keys
    }
}

/// A file being spooled and its path.
struct Spool {
    out: BufWriter<File>,
    path: PathBuf,
}

impl Spool {
    fn create(path: PathBuf, capacity: usize) -> Result<Self, ConversionError> {
        let f = File::create(&path).map_err(io_err(format!("create {}", path.display())))?;
        Ok(Self {
            out: BufWriter::with_capacity(capacity, f),
            path,
        })
    }

    fn write_u32(&mut self, v: u32) -> Result<(), ConversionError> {
        self.out
            .write_all(&v.to_le_bytes())
            .map_err(io_err(format!("write {}", self.path.display())))
    }

    /// Flush and close; returns the path.
    fn close(self) -> Result<PathBuf, ConversionError> {
        let Spool { out, path } = self;
        out.into_inner()
            .map_err(|e| io_err(format!("flush {}", path.display()))(e.into_error()))?;
        Ok(path)
    }
}

/// One class's spooled site list: `(pos, key)` rows, and one column per INFO
/// field.
struct ClassSpool {
    rows: Spool,
    n_rows: u64,
    keys: KeySet,
    info: Vec<Spool>,
}

/// Spools one contig's callset site list and staged INFO, tile by tile, so
/// no step holds all rows. The spools lie in the callset's class
/// directories, so they go with an uncommitted callset
/// (`recover_uncommitted`); [`Self::create`] truncates any a crash left.
pub(super) struct SiteSpool {
    /// SNP, indel.
    classes: [ClassSpool; 2],
}

impl SiteSpool {
    pub(super) fn create(
        paths: &Paths3,
        callset: usize,
        n_info: usize,
    ) -> Result<Self, ConversionError> {
        let class = |class| -> Result<ClassSpool, ConversionError> {
            let dir = paths.callset_class_dir(callset, class);
            create_dir(&dir)?;
            Ok(ClassSpool {
                rows: Spool::create(dir.join("sites.spool"), 1 << 20)?,
                n_rows: 0,
                keys: KeySet::default(),
                info: (0..n_info)
                    .map(|f| Spool::create(dir.join(format!("info{f}.spool")), 1 << 16))
                    .collect::<Result<_, _>>()?,
            })
        };
        Ok(Self {
            classes: [class(Class::Snp)?, class(Class::Indel)?],
        })
    }

    /// Spool one tile's sites, tiles in order. `snp` is sorted
    /// `(pos - tile_start) << 2 | code`; `indel` is sorted
    /// `(pos, key, dup)` with absolute `pos`; `info` is per field, staged
    /// bits for the SNP rows then the indel rows.
    pub(super) fn push_tile(
        &mut self,
        tile_start: u32,
        snp: &[u32],
        indel: &[(u32, u32, u32)],
        info: &[Vec<u32>],
    ) -> Result<(), ConversionError> {
        let [s, i] = &mut self.classes;
        assert_eq!(info.len(), s.info.len(), "INFO field count");
        for (c, n) in [(&mut *s, snp.len()), (&mut *i, indel.len())] {
            c.n_rows += n as u64;
            if c.n_rows > u32::MAX as u64 {
                return Err(ConversionError::Input(
                    "callset site list exceeds u32 rows".into(),
                ));
            }
        }
        for &v in snp {
            let key = v & 3;
            s.keys.insert(key);
            s.rows.write_u32(tile_start + (v >> 2))?;
            s.rows.write_u32(key)?;
        }
        for &(pos, key, _) in indel {
            debug_assert!(pos >= tile_start, "indel position before its tile");
            i.keys.insert(key);
            i.rows.write_u32(pos)?;
            i.rows.write_u32(key)?;
        }
        for (f, col) in info.iter().enumerate() {
            assert_eq!(col.len(), snp.len() + indel.len(), "INFO row count");
            let (a, b) = col.split_at(snp.len());
            for &x in a {
                s.info[f].write_u32(x)?;
            }
            for &x in b {
                i.info[f].write_u32(x)?;
            }
        }
        Ok(())
    }

    /// Write the staged INFO files (4 B per row, SNP rows then indel rows;
    /// `info_names` in `push_tile`'s field order) and both `sites.bin`, fsync
    /// them and the INFO directory, then delete the spools. The caller fsyncs
    /// the class and callset directories and those above.
    ///
    /// Peak memory: each class's key dictionary (up to 8 B per distinct key),
    /// the block heads of the list being written (16 B per 128 rows), and
    /// under 64 MiB of buffers for one batch of 2^20 rows.
    pub(super) fn finish(
        self,
        paths: &Paths3,
        callset: usize,
        info_names: &[&str],
    ) -> Result<(), ConversionError> {
        let [mut snp, mut indel] = self.classes;
        assert_eq!(info_names.len(), snp.info.len(), "INFO field count");
        if !info_names.is_empty() {
            let dir = paths.callset_dir(callset).join("info");
            create_dir(&dir)?;
            let cols = std::mem::take(&mut snp.info)
                .into_iter()
                .zip(std::mem::take(&mut indel.info));
            for (name, (s, i)) in info_names.iter().zip(cols) {
                let path = paths.callset_info_bin(callset, name);
                let (s, i) = (s.close()?, i.close()?);
                // The SNP column becomes the file; the indel one follows it.
                fs::rename(&s, &path).map_err(io_err(format!("rename {}", s.display())))?;
                let mut out = OpenOptions::new()
                    .append(true)
                    .open(&path)
                    .map_err(io_err(format!("open {}", path.display())))?;
                File::open(&i)
                    .and_then(|mut tail| io::copy(&mut tail, &mut out))
                    .and_then(|_| out.sync_all())
                    .map_err(io_err(format!("write {}", path.display())))?;
                fs::remove_file(&i).map_err(io_err(format!("remove {}", i.display())))?;
            }
            sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
        }
        for (class, c) in [(Class::Snp, snp), (Class::Indel, indel)] {
            let spool = c.rows.close()?;
            let path = paths.callset_sites_bin(callset, class);
            write_spooled_sites(&spool, c.n_rows, &c.keys.into_sorted(), &path)?;
            remove_if_exists(&paths.callset_sites_zst(callset, class))?;
            fs::remove_file(&spool).map_err(io_err(format!("remove {}", spool.display())))?;
        }
        Ok(())
    }
}

/// Encode the `(pos, key)` rows spooled in `spool` as the site list `path`
/// and fsync it.
fn write_spooled_sites(
    spool: &Path,
    n_rows: u64,
    dict: &[u32],
    path: &Path,
) -> Result<(), ConversionError> {
    let n_rows = u32::try_from(n_rows).expect("bounded by push_tile");
    let mut rows = File::open(spool).map_err(io_err(format!("open {}", spool.display())))?;
    let f = File::create(path).map_err(io_err(format!("create {}", path.display())))?;
    let mut out = BufWriter::with_capacity(1 << 20, f);
    let mut buf = Vec::new();
    sitelist::encode_to(
        n_rows,
        dict,
        |pos, key| {
            buf.clear();
            (&mut rows).take(8 * SPOOL_ROWS).read_to_end(&mut buf)?;
            for r in buf.as_chunks::<8>().0 {
                let r = u64::from_le_bytes(*r);
                pos.push(r as u32);
                key.push((r >> 32) as u32);
            }
            Ok(!buf.is_empty())
        },
        &mut out,
    )
    .and_then(|()| out.into_inner().map_err(|e| e.into_error()))
    .and_then(|f| f.sync_all())
    .map_err(io_err(format!("write {}", path.display())))
}

/// Everything a contig's write needs besides its source.
#[derive(Clone, Copy)]
pub(super) struct ContigCtx<'a> {
    pub(super) store: &'a Path,
    pub(super) callset: usize,
    pub(super) tile_size: u32,
    pub(super) ploidy: usize,
    pub(super) blocks: &'a [(u32, u32)],
    /// Blocks the store had before this callset.
    old_blocks: usize,
    /// Write `ilen_prefix.bin` rows (`meta.ilen_prefix`).
    pub(super) ilen_prefix: bool,
    /// Write `chunk_crc32.bin` rows (feature `chunk_checksum`).
    pub(super) checksum: bool,
    /// Committed lengths before this callset (absent: a new contig).
    committed: &'a BTreeMap<String, CommittedLens>,
    pub(super) params: &'a WriteParams,
    /// The store's `missingness` is `recorded`: the reader tracks no-calls
    /// and the Tiler requires them. `unknown` (SVAR1/SVAR2 sources) runs
    /// without missing tracking.
    missing_recorded: bool,
    /// How the readers carry presence (`Sparse` in production; tests force
    /// `Grid` to prove the stores byte-identical).
    presence: crate::types::Presence,
    pub(super) encode_pool: &'a rayon::ThreadPool,
    pub(super) sink: &'a EventSink,
    /// Set to convert the SVAR2 contigs with the direct engine.
    pub(super) direct: Option<DirectCx>,
    /// Test probe counting live contigs.
    #[cfg(test)]
    live: Option<&'a LiveGauge>,
}

/// Test probe: how many contigs are live now, and the most ever live.
#[cfg(test)]
#[derive(Default)]
struct LiveGauge {
    live: std::sync::atomic::AtomicUsize,
    max: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl LiveGauge {
    fn enter(&self) -> LiveGuard<'_> {
        use std::sync::atomic::Ordering::SeqCst;
        let now = self.live.fetch_add(1, SeqCst) + 1;
        self.max.fetch_max(now, SeqCst);
        LiveGuard(self)
    }
}

#[cfg(test)]
struct LiveGuard<'a>(&'a LiveGauge);

#[cfg(test)]
impl Drop for LiveGuard<'_> {
    fn drop(&mut self) {
        self.0
            .live
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
thread_local! {
    /// Presence representation of the readers [`write_callset`] spawns.
    static PRESENCE_OVERRIDE: std::cell::Cell<crate::types::Presence> =
        const { std::cell::Cell::new(crate::types::Presence::Sparse) };
}

#[cfg(test)]
thread_local! {
    /// Set by a test on its own thread; [`write_callset`] hands it to the
    /// contig workers it spawns.
    static LIVE_PROBE: std::cell::RefCell<Option<Arc<LiveGauge>>> =
        const { std::cell::RefCell::new(None) };
}

fn write_contig(
    contig: &str,
    source: SourceSpec,
    cx: &ContigCtx,
) -> Result<ContigOut, ConversionError> {
    #[cfg(test)]
    let _live = cx.live.map(LiveGauge::enter);
    let started = std::time::Instant::now();
    cx.sink.contig_start(contig, None);
    if cx.direct.is_some() {
        let src = open_source(&source, contig, cx)?;
        return write_contig_direct(contig, src, cx);
    }
    let ContigStart {
        paths,
        n_haps,
        base,
        old,
        old_blocks,
    } = begin_contig(contig, cx)?;
    // Long insertions continue the committed LUT; ones already in it are
    // reused (one key per site across callsets).
    let lut_rows = u32::try_from((base.long_allele_offsets / 8).saturating_sub(1))
        .map_err(|_| ConversionError::Input("long-allele LUT exceeds u32 rows".into()))?;
    let lut_known = match &old {
        Some(b) => lut_known(&paths, cx.callset, b)?,
        None => HashMap::new(),
    };
    let lut_file = open_at(&paths.long_alleles_bin(), base.long_alleles)?;

    let (tx_dense, rx_dense) = bounded::<crate::types::DenseChunk>(cx.params.dense_cap.max(1));
    let (tx_long, rx_long) = bounded::<Vec<u8>>(2);

    let phase = Arc::new(PhaseTally::default());
    let reader = spawn_reader(
        source,
        ReaderCtx {
            fasta: cx.params.fasta.clone(),
            chrom: contig.to_string(),
            samples: cx.params.samples.clone(),
            chunk_size: cx.params.chunk_size,
            ploidy: cx.ploidy,
            skip_out_of_scope: cx.params.skip_out_of_scope,
            check_ref: cx.params.check_ref,
            processing_threads: cx.params.processing_threads,
            fields: cx.params.fields.clone(),
            shard_worker_tids: Arc::new(Mutex::new(Vec::new())),
            pending_gauge: Arc::new(crate::monitor::PendingGauge::default()),
            // The Tiler needs the per-record missing mask, unless the store's
            // missingness is unknown (the source has none to give).
            track_missing: cx.missing_recorded,
            // No per-chunk presence grid: the Tiler consumes sets built on
            // the reader threads.
            presence: cx.presence,
            phase: Arc::clone(&phase),
        },
        tx_dense,
    );
    let long_writer = thread::Builder::new()
        .name(format!("lw3-{contig}"))
        .spawn({
            let out = paths.long_alleles_bin();
            move || run_lut_writer(rx_long, lut_file, &out)
        })
        .expect("spawn long allele writer");

    // The Tiler owns the LUT bank (and so `tx_long`): it is dropped when this
    // closure returns, on success or error, which ends the LUT writer.
    let fields = &cx.params.fields;
    let info_idx = field_idx(fields, FieldCategory::Info);
    let fmt_idx = field_idx(fields, FieldCategory::Format);
    let fmt = FormatSpec::new(fields, cx.ploidy as u32, cx.params.hap_coding);
    let mut stats = vec![ScanStats::empty(); fields.len()];
    let consumed = (|| -> Result<(CallsetSites, Vec<u64>, u64, bool), ConversionError> {
        let bank = LongAlleleTableWriter::new(tx_long, cx.params.long_allele_capacity)
            .with_base(lut_rows, base.long_alleles);
        let mut tiler = Tiler::new(cx.tile_size, n_haps, bank)
            .with_fields(info_idx.len(), fmt_idx.len())
            .with_format_specs(fmt_idx.iter().map(|&i| fields[i].clone()).collect())
            .with_lut_known(lut_known);
        if !cx.missing_recorded {
            tiler = tiler.with_missing_unknown();
        }
        let mut cw = ChunkWriter::create(
            &paths.chunks_bin(),
            cx.blocks.len(),
            base.chunks,
            cx.checksum,
        )?;
        let mut ip = if cx.ilen_prefix {
            Some(IlenPrefix::create(&paths, n_haps)?)
        } else {
            None
        };
        let mut atoms = 0u64;
        let mut write = |tile: &Tile, cw: &mut ChunkWriter, ip: &mut Option<IlenPrefix>| {
            observe_format(tile, fields, &fmt_idx, &mut stats);
            if let Some(ip) = ip {
                ip.push(tile)?;
            }
            cw.write_tile(tile, cx.tile_size, cx.blocks, &fmt, cx.encode_pool)
        };
        for chunk in rx_dense.iter() {
            atoms += chunk.pos.len() as u64;
            for tile in tiler.push(&chunk) {
                write(&tile, &mut cw, &mut ip)?;
            }
            cx.sink.tick(contig, chunk.pos.len() as u64);
        }
        let (tiles, sites, lut_offsets) = tiler.finish();
        for tile in &tiles {
            write(tile, &mut cw, &mut ip)?;
        }
        // Both count the contig's tiles: `block_ntiles` = prefix rows - 1.
        debug_assert!(ip.as_ref().is_none_or(|ip| ip.next_tile == cw.next_tile));
        let wrote_dict = cw.finish(&paths, &base, old_blocks)?;
        if let Some(ip) = ip {
            let bases = (
                base.ilen_prefix.unwrap_or(0),
                base.ilen_prefix_dir.unwrap_or(0),
            );
            ip.finish(&paths, bases, old_blocks, cx.blocks)?;
        }
        Ok((sites, lut_offsets, atoms, wrote_dict))
    })();
    // Unblock the reader if we stopped early (its send then fails).
    drop(rx_dense);
    let reader_res = reader.join();
    let long_res = long_writer.join();

    let (sites, lut_offsets, atoms, hap_dict) = consumed?;
    let (dropped, ref_excluded, _normalized) = match reader_res {
        Ok(r) => r?,
        Err(_) => {
            return Err(ConversionError::WorkerPanicked {
                thread: format!("read-{contig}"),
            });
        }
    };
    match long_res {
        Ok(r) => r?,
        Err(_) => {
            return Err(ConversionError::WorkerPanicked {
                thread: format!("lw3-{contig}"),
            });
        }
    }
    // `lut_offsets` starts with the committed end; an existing contig's file
    // already holds it.
    let new_offsets = if old.is_some() {
        &lut_offsets[1..]
    } else {
        &lut_offsets[..]
    };
    let records = (atoms, dropped + ref_excluded);
    let committed = finish_contig(
        contig,
        cx,
        &paths,
        &base,
        new_offsets,
        records,
        started,
        || {
            // Callset site list (decision 12). Written once per callset, so not
            // in `committed`.
            let CallsetSites {
                snp_pos,
                snp_key,
                indel_pos,
                indel_key,
                snp_info,
                indel_info,
            } = sites;
            // INFO, staged (4 bytes per row); narrowed in `write_callset` once
            // every contig's stats are in.
            let info_dir = paths.callset_dir(cx.callset).join("info");
            if !info_idx.is_empty() {
                create_dir(&info_dir)?;
            }
            for ((&fi, s), i) in info_idx.iter().zip(&snp_info).zip(&indel_info) {
                let f = &fields[fi];
                for &x in s.iter().chain(i) {
                    stats[fi].observe_staged(f, x);
                }
                let rows: Vec<u32> = s.iter().chain(i).copied().collect();
                write_synced(
                    &paths.callset_info_bin(cx.callset, &f.name),
                    &u32s_le(&rows),
                )?;
            }
            if !info_idx.is_empty() {
                sync_dir(&info_dir).map_err(io_err(format!("fsync dir {}", info_dir.display())))?;
            }
            write_sites_bin(
                &paths,
                cx.callset,
                Class::Snp,
                &sitelist::encode(&snp_pos, &snp_key),
            )?;
            write_sites_bin(
                &paths,
                cx.callset,
                Class::Indel,
                &sitelist::encode(&indel_pos, &indel_key),
            )
        },
    )?;
    Ok(ContigOut {
        committed,
        dropped: dropped + ref_excluded,
        stats,
        phase: phase.flags(),
        hap_dict,
    })
}

/// What [`begin_contig`] found and prepared.
pub(super) struct ContigStart {
    pub(super) paths: Paths3,
    pub(super) n_haps: u32,
    /// Committed lengths before this callset (zero for a new contig).
    pub(super) base: CommittedLens,
    /// `base`, if the store already had the contig.
    old: Option<CommittedLens>,
    /// `block_ntiles` zeros to write before this callset's rows.
    pub(super) old_blocks: usize,
}

/// Create `contig`'s directories for this callset.
pub(super) fn begin_contig(contig: &str, cx: &ContigCtx) -> Result<ContigStart, ConversionError> {
    let paths = Paths3::new(cx.store, contig);
    create_dir(paths.contig_dir())?;
    create_dir(&paths.indel_dir())?;
    for class in [Class::Snp, Class::Indel] {
        create_dir(&paths.callset_class_dir(cx.callset, class))?;
    }
    let n_haps = (cx.params.samples.len() * cx.ploidy) as u32;
    let old = cx.committed.get(contig).cloned();
    let base = old.clone().unwrap_or_default();
    // A contig new to the store: every earlier callset lists no site here,
    // and every earlier block has no tile (its `block_ntiles` zeros are
    // written by `ChunkWriter::finish`).
    let old_blocks = if old.is_none() {
        for j in 0..cx.callset {
            write_empty_site_list(&paths, j, &cx.params.fields)?;
        }
        cx.old_blocks
    } else {
        0
    };
    Ok(ContigStart {
        paths,
        n_haps,
        base,
        old,
        old_blocks,
    })
}

/// Make a contig's files durable, after its chunk index, `ilen_prefix` rows
/// and long-allele bytes are written: fsync the long alleles and append
/// `new_offsets`, write the site lists and INFO with `write_sites`, fsync the
/// directories and report the contig done. `records` is `(kept, dropped)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_contig(
    contig: &str,
    cx: &ContigCtx,
    paths: &Paths3,
    base: &CommittedLens,
    new_offsets: &[u64],
    records: (u64, u64),
    started: std::time::Instant,
    write_sites: impl FnOnce() -> Result<(), ConversionError>,
) -> Result<CommittedLens, ConversionError> {
    let lut = paths.long_alleles_bin();
    File::open(&lut)
        .and_then(|f| f.sync_all())
        .map_err(io_err(format!("fsync {}", lut.display())))?;
    append_synced(
        &paths.long_allele_offsets_bin(),
        base.long_allele_offsets,
        &u64s_le(new_offsets),
    )?;
    write_sites()?;
    for dir in [
        paths.callset_class_dir(cx.callset, Class::Snp),
        paths.callset_class_dir(cx.callset, Class::Indel),
        paths.callset_dir(cx.callset),
        paths.contig_dir().join("callsets"),
        paths.indel_dir(),
        paths.contig_dir().to_path_buf(),
    ] {
        sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
    }

    let committed = committed_lens(paths, cx.ilen_prefix, cx.checksum)?;
    cx.sink.flush(contig);
    cx.sink.contig_done(
        contig,
        records.0,
        records.1,
        started.elapsed().as_millis() as u64,
    );
    Ok(committed)
}

/// Current lengths of a contig's append-only files (`ilen_prefix.bin` iff
/// `ilen_prefix`, `chunk_crc32.bin` iff `checksum`).
pub(super) fn committed_lens(
    paths: &Paths3,
    ilen_prefix: bool,
    checksum: bool,
) -> Result<CommittedLens, ConversionError> {
    Ok(CommittedLens {
        chunks: file_len(&paths.chunks_bin())?,
        chunk_offset: file_len(&paths.chunk_offset_bin())?,
        chunk_len: file_len(&paths.chunk_len_bin())?,
        chunk_crc32: if checksum {
            Some(file_len(&paths.chunk_crc32_bin())?)
        } else {
            None
        },
        block_ntiles: file_len(&paths.block_ntiles_bin())?,
        ilen_prefix: if ilen_prefix {
            Some(file_len(&paths.ilen_prefix_bin())?)
        } else {
            None
        },
        ilen_prefix_dir: if ilen_prefix {
            Some(file_len(&paths.ilen_prefix_dir_bin())?)
        } else {
            None
        },
        long_alleles: file_len(&paths.long_alleles_bin())?,
        long_allele_offsets: file_len(&paths.long_allele_offsets_bin())?,
    })
}

/// Drain `rx` into `file` (opened at the LUT's committed end), then flush.
fn run_lut_writer(
    rx: crossbeam_channel::Receiver<Vec<u8>>,
    file: File,
    path: &Path,
) -> Result<(), ConversionError> {
    let mut w = BufWriter::with_capacity(1 << 20, file);
    while let Ok(buf) = rx.recv() {
        w.write_all(&buf)
            .map_err(io_err(format!("write {}", path.display())))?;
    }
    w.flush()
        .map_err(io_err(format!("flush {}", path.display())))
}

/// Long insertions of the committed LUT that callsets `0..n_callsets` list
/// on this contig: position -> `(ALT bytes, LUT row)`.
fn lut_known(
    paths: &Paths3,
    n_callsets: usize,
    base: &CommittedLens,
) -> Result<LutKnown, ConversionError> {
    let mut known = LutKnown::new();
    if n_callsets == 0 {
        return Ok(known);
    }
    let lut = read_prefix(&paths.long_alleles_bin(), base.long_alleles)?;
    let offs: Vec<u64> = read_prefix(&paths.long_allele_offsets_bin(), base.long_allele_offsets)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect();
    for j in 0..n_callsets {
        let path = if paths.callset_sites_bin(j, Class::Indel).exists() {
            paths.callset_sites_bin(j, Class::Indel)
        } else {
            paths.callset_sites_zst(j, Class::Indel)
        };
        let bytes = open_sites(paths, j, Class::Indel)?;
        let bytes = bytes.get();
        let (pos, key) = sitelist::SiteListLayout::parse(bytes)
            .map_err(|e| ConversionError::Input(format!("{}: {e}", path.display())))?
            .view(bytes)
            .decode_all();
        for (&p, &k) in pos.iter().zip(&key) {
            let svar2_codec::DecodedKey::Lookup { row } = svar2_codec::decode_key(k) else {
                continue;
            };
            let r = row as usize;
            let bytes = match (offs.get(r), offs.get(r + 1)) {
                (Some(&a), Some(&b)) if a <= b && b as usize <= lut.len() => {
                    &lut[a as usize..b as usize]
                }
                _ => {
                    return Err(ConversionError::Input(format!(
                        "callset {j} of {} lists LUT row {row}, outside the committed LUT",
                        paths.contig_dir().display()
                    )));
                }
            };
            let rows = known.entry(p).or_default();
            if !rows.iter().any(|(a, _)| a == bytes) {
                rows.push((bytes.to_vec(), row));
            }
        }
    }
    Ok(known)
}

/// Write `contig`'s site-id map for callsets `0..n_callsets`
/// ([`super::site_ids`]) from their committed or just-written site lists.
/// The site lists are mmapped and the map is streamed to disk
/// ([`site_ids::encode_to`]): memory is O(callsets), not O(sites). The file
/// is new (`site_ids/{n_callsets}.bin`); the caller deletes older maps once
/// the new `meta.json` is committed ([`remove_site_id_maps`]).
pub(super) fn write_site_ids(
    store: &Path,
    contig: &str,
    n_callsets: usize,
) -> Result<(), ConversionError> {
    let paths = Paths3::new(store, contig);
    let mut maps = Vec::with_capacity(n_callsets);
    for j in 0..n_callsets {
        let mut pair = Vec::with_capacity(2);
        for class in [Class::Snp, Class::Indel] {
            // `sites.bin` is mapped (committed site lists are never modified
            // in place while the store lock is held); a cold list is decoded.
            pair.push(open_sites(&paths, j, class)?);
        }
        maps.push(pair);
    }
    let mut layouts = Vec::with_capacity(n_callsets);
    for (j, pair) in maps.iter().enumerate() {
        let mut l = [sitelist::SiteListLayout::default(); 2];
        for (k, b) in pair.iter().enumerate() {
            l[k] = sitelist::SiteListLayout::parse(b.get()).map_err(|e| {
                ConversionError::Input(format!("callset {j} site list of {contig}: {e}"))
            })?;
        }
        layouts.push(l);
    }
    let views: Vec<[sitelist::SiteList; 2]> = layouts
        .iter()
        .zip(&maps)
        .map(|(l, b)| [l[0].view(b[0].get()), l[1].view(b[1].get())])
        .collect();
    let dir = paths.site_ids_dir();
    create_dir(&dir)?;
    let path = paths.site_ids_bin(n_callsets);
    let mut f = File::create(&path).map_err(io_err(format!("create {}", path.display())))?;
    let size = site_ids::encode_to(&views, &mut f).map_err(|e| match e.kind() {
        io::ErrorKind::InvalidInput => ConversionError::Input(format!("site ids of {contig}: {e}")),
        _ => ConversionError::Io {
            context: format!("write {}", path.display()),
            source: e,
        },
    })?;
    f.set_len(size)
        .and_then(|_| f.sync_all())
        .map_err(io_err(format!("write {}", path.display())))?;
    for d in [dir.as_path(), paths.contig_dir()] {
        sync_dir(d).map_err(io_err(format!("fsync dir {}", d.display())))?;
    }
    Ok(())
}

/// A callset site list's bytes, from `sites.bin` or else `sites.bin.zst`
/// ([`Bytes::open_sites`], the reader's own logic).
pub(super) fn open_sites(
    paths: &Paths3,
    callset: usize,
    class: Class,
) -> Result<Bytes, ConversionError> {
    let (bin, zst) = (
        paths.callset_sites_bin(callset, class),
        paths.callset_sites_zst(callset, class),
    );
    Bytes::open_sites(&bin, &zst).map_err(io_err(format!("read site list {}", bin.display())))
}

/// Delete every entry of each contig's `site_ids/` except the map for
/// `keep` callsets (`None`: delete all), including directories and stray
/// names. Symlinks (an entry, or `site_ids` itself) are unlinked, never
/// followed. Readers only open the committed count's map; on POSIX a
/// reader that still has an older map mmapped keeps its mapping. A reader
/// opened before an append (on the older `meta.json`) must reopen to query
/// ids: once its map is deleted it has none.
fn remove_site_id_maps<'a>(
    store: &Path,
    contigs: impl IntoIterator<Item = &'a String>,
    keep: Option<usize>,
) -> Result<(), ConversionError> {
    for contig in contigs {
        let dir = Paths3::new(store, contig).site_ids_dir();
        let Ok(meta) = fs::symlink_metadata(&dir) else {
            continue;
        };
        if !meta.is_dir() {
            // A symlink (or a stray file) named `site_ids`: remove the
            // link itself, never what it points to.
            fs::remove_file(&dir).map_err(io_err(format!("remove {}", dir.display())))?;
            let parent = Paths3::new(store, contig).contig_dir().to_path_buf();
            sync_dir(&parent).map_err(io_err(format!("fsync dir {}", parent.display())))?;
            continue;
        }
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut removed = false;
        for e in rd {
            let e = e.map_err(io_err(format!("read dir {}", dir.display())))?;
            let path = e.path();
            // `file_type` does not follow symlinks: a link is unlinked.
            let ft = e.file_type().ok();
            let is_dir = ft.is_some_and(|t| t.is_dir());
            let kept = ft.is_some_and(|t| t.is_file())
                && keep.is_some_and(|k| e.file_name().to_str() == Some(&format!("{k}.bin")));
            if kept {
                continue;
            }
            if is_dir {
                fs::remove_dir_all(&path)
            } else {
                fs::remove_file(&path)
            }
            .map_err(io_err(format!("remove {}", path.display())))?;
            removed = true;
        }
        if removed {
            sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
        }
    }
    Ok(())
}

/// Write callset `callset`'s site list on this contig as empty (it lists no
/// site here), with a 0-row file per INFO field of `fields`.
fn write_empty_site_list(
    paths: &Paths3,
    callset: usize,
    fields: &[FieldSpec],
) -> Result<(), ConversionError> {
    for class in [Class::Snp, Class::Indel] {
        let dir = paths.callset_class_dir(callset, class);
        create_dir(&dir)?;
        write_sites_bin(paths, callset, class, &sitelist::encode(&[], &[]))?;
        sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
    }
    let info: Vec<&FieldSpec> = fields
        .iter()
        .filter(|f| f.category == FieldCategory::Info)
        .collect();
    if !info.is_empty() {
        let dir = paths.callset_dir(callset).join("info");
        create_dir(&dir)?;
        for f in info {
            write_synced(&paths.callset_info_bin(callset, &f.name), &[])?;
        }
        sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
    }
    for dir in [
        paths.callset_dir(callset),
        paths.contig_dir().join("callsets"),
    ] {
        sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
    }
    Ok(())
}

/// A contig the store has but callset `callset` lacks: an empty site list
/// and `n_blocks` zero `block_ntiles` entries (no tile) after `base`; with an
/// `ilen_prefix.bin`, each new block's single (total) row, all zeros: one
/// width-0 directory entry per block, no data.
fn write_absent_contig(
    store: &Path,
    contig: &str,
    callset: usize,
    n_blocks: usize,
    base: &CommittedLens,
    fields: &[FieldSpec],
) -> Result<CommittedLens, ConversionError> {
    let paths = Paths3::new(store, contig);
    write_empty_site_list(&paths, callset, fields)?;
    append_synced(
        &paths.block_ntiles_bin(),
        base.block_ntiles,
        &u32s_le(&vec![0; n_blocks]),
    )?;
    let mut out = base.clone();
    out.block_ntiles += 4 * n_blocks as u64;
    if let (Some(ip), Some(dir)) = (base.ilen_prefix, base.ilen_prefix_dir) {
        let zero = ilen_prefix::pack_row(&[], ip, &mut Vec::new());
        append_synced(&paths.ilen_prefix_dir_bin(), dir, &zero.repeat(n_blocks))?;
        out.ilen_prefix_dir = Some(dir + (ilen_prefix::DIR_ENTRY * n_blocks) as u64);
    }
    Ok(out)
}

/// Check that callset `params` can be added to `meta`, before anything is
/// written, and align `params.fields` to `meta.fields`' order. On a store
/// with no callset yet this only checks the samples.
///
/// An append requires: sample names new to the store (and unique), a
/// `recorded` store (appending recorded missingness to `unknown` data would
/// mix semantics), and the store's field set
/// (same names and categories; an explicit dtype or default must equal the
/// store's, and INFO/FORMAT must stage in the store's numeric kind).
///
/// Sources that read fields positionally (PGEN `dosage_files`, one per
/// dosage field in `params.fields` order) are permuted with the fields, so a
/// caller may list the store's fields in any order.
pub fn check_append(
    meta: &Meta3,
    params: &mut WriteParams,
    sources: &mut [(String, SourceSpec)],
) -> Result<(), ConversionError> {
    let bad = |m: String| Err(ConversionError::Input(m));
    meta.check_writable().map_err(|e| ConversionError::Io {
        context: "SVAR3 meta.json features".into(),
        source: e,
    })?;
    let mut seen: std::collections::HashSet<&str> =
        meta.samples.iter().map(String::as_str).collect();
    let dup: Vec<&str> = params
        .samples
        .iter()
        .map(String::as_str)
        .filter(|s| !seen.insert(s))
        .collect();
    if !dup.is_empty() {
        return bad(format!(
            "samples {dup:?} are already in the store (or repeated); appended samples must be new"
        ));
    }
    if meta.callsets.is_empty() {
        return Ok(());
    }
    if meta.missingness == Missingness::Unknown {
        return bad(
            "cannot append to a store whose missingness is 'unknown': appending recorded \
             missingness to data without it is refused"
                .into(),
        );
    }
    if let Some(c) = meta
        .committed
        .iter()
        .find(|(_, c)| c.ilen_prefix.is_some() != meta.ilen_prefix)
        .map(|(c, _)| c)
    {
        return bad(format!(
            "contig {c}: committed ilen_prefix.bin disagrees with meta.json ilen_prefix={}; \
             the store is damaged",
            meta.ilen_prefix
        ));
    }
    if let Some(c) = meta
        .committed
        .iter()
        .find(|(_, c)| c.chunk_crc32.is_some() != meta.has_chunk_checksum())
        .map(|(c, _)| c)
    {
        return bad(format!(
            "contig {c}: committed chunk_crc32.bin disagrees with meta.json feature \
             chunk_checksum={}; the store is damaged",
            meta.has_chunk_checksum()
        ));
    }
    if let Some(c) = meta
        .committed
        .iter()
        .find(|(_, c)| c.ilen_prefix.is_some() && c.ilen_prefix_dir.is_none())
        .map(|(c, _)| c)
    {
        return bad(format!(
            "contig {c}: ilen_prefix.bin is the pre-release raw i32 layout (no \
             ilen_prefix_dir.bin); re-convert this SVAR3 store"
        ));
    }
    let names = |it: &mut dyn Iterator<Item = (String, FieldCategory)>| {
        let mut v: Vec<String> = it.map(|(n, c)| format!("{}/{n}", c.as_str())).collect();
        v.sort();
        v
    };
    let store_names = names(&mut meta.fields.iter().map(|f| (f.name.clone(), f.category)));
    let new_names = names(&mut params.fields.iter().map(|f| (f.name.clone(), f.category)));
    if store_names != new_names {
        return bad(format!(
            "appended fields must match the store's fields: store has {store_names:?}, got \
             {new_names:?}"
        ));
    }
    let mut aligned = Vec::with_capacity(meta.fields.len());
    let mut perm = Vec::with_capacity(meta.fields.len());
    for rf in &meta.fields {
        let i = params
            .fields
            .iter()
            .position(|f| f.name == rf.name && f.category == rf.category)
            .expect("same field set");
        perm.push(i);
        let spec = &params.fields[i];
        if spec.dtype != StorageDtype::Auto && spec.dtype != rf.dtype {
            return bad(format!(
                "field {}: requested dtype {} but the store's is {}",
                rf.name,
                spec.dtype.as_str(),
                rf.dtype.as_str()
            ));
        }
        if spec.default != rf.default {
            return bad(format!(
                "field {}: default {:?} differs from the store's {:?}",
                rf.name, spec.default, rf.default
            ));
        }
        let store_float = matches!(rf.dtype, StorageDtype::F16 | StorageDtype::F32);
        if store_float != spec.stage_is_float() {
            return bad(format!(
                "field {}: the source's type does not match the store's dtype {}",
                rf.name,
                rf.dtype.as_str()
            ));
        }
        aligned.push(spec.clone());
    }
    for (contig, src) in sources.iter_mut() {
        if let SourceSpec::Pgen {
            dosage_files,
            dosage_paths,
            ..
        } = src
            && !dosage_files.is_empty()
        {
            if dosage_files.len() != perm.len() {
                return bad(format!(
                    "contig {contig}: {} dosage files for {} fields",
                    dosage_files.len(),
                    perm.len()
                ));
            }
            *dosage_files = perm.iter().map(|&i| dosage_files[i].clone()).collect();
            *dosage_paths = perm.iter().map(|&i| dosage_paths[i].clone()).collect();
        }
    }
    params.fields = aligned;
    Ok(())
}

/// Truncate every append-only file of every committed contig to its
/// committed length (recovers from a crashed append), and delete callset
/// directories `meta` does not know, plus the directories of `new_contigs`
/// (contigs not in `meta`, so anything there is uncommitted).
fn recover_uncommitted(
    store: &Path,
    meta: &Meta3,
    new_contigs: &[String],
) -> Result<(), ConversionError> {
    for (contig, c) in &meta.committed {
        let p = Paths3::new(store, contig);
        let mut files = vec![
            (p.chunks_bin(), c.chunks),
            (p.chunk_offset_bin(), c.chunk_offset),
            (p.chunk_len_bin(), c.chunk_len),
            (p.block_ntiles_bin(), c.block_ntiles),
            (p.long_alleles_bin(), c.long_alleles),
            (p.long_allele_offsets_bin(), c.long_allele_offsets),
        ];
        if let Some(n) = c.ilen_prefix {
            files.push((p.ilen_prefix_bin(), n));
        }
        if let Some(n) = c.chunk_crc32 {
            files.push((p.chunk_crc32_bin(), n));
        }
        // One byte per chunk row (`chunk_codec.bin` is optional).
        if p.chunk_codec_bin().exists() {
            files.push((p.chunk_codec_bin(), c.chunk_offset / 8));
        }
        if let Some(n) = c.ilen_prefix_dir {
            files.push((p.ilen_prefix_dir_bin(), n));
        }
        for (path, len) in files {
            let have = file_len(&path)?;
            if have < len {
                return Err(ConversionError::Input(format!(
                    "{} has {have} bytes, fewer than its committed {len}; the store is damaged",
                    path.display()
                )));
            }
            if have > len {
                let f = OpenOptions::new()
                    .write(true)
                    .open(&path)
                    .map_err(io_err(format!("open {}", path.display())))?;
                f.set_len(len)
                    .and_then(|_| f.sync_all())
                    .map_err(io_err(format!("truncate {}", path.display())))?;
            }
        }
        // Scratch of a crashed write; never committed.
        let spool = p.ilen_prefix_spool();
        if spool.exists() {
            fs::remove_file(&spool).map_err(io_err(format!("remove {}", spool.display())))?;
        }
        let cs_dir = p.contig_dir().join("callsets");
        if let Ok(rd) = fs::read_dir(&cs_dir) {
            for e in rd.flatten() {
                let name = e.file_name();
                let known = name
                    .to_str()
                    .and_then(|n| n.parse::<usize>().ok())
                    .is_some_and(|i| i < meta.callsets.len());
                if !known {
                    let path = e.path();
                    fs::remove_dir_all(&path)
                        .map_err(io_err(format!("remove {}", path.display())))?;
                }
            }
        }
    }
    // Site-id maps other than the committed count's: uncommitted ones (a
    // crashed append) and older ones (an append that crashed after its
    // commit, before deleting them).
    let keep = (meta.callsets.len() > 1).then_some(meta.callsets.len());
    remove_site_id_maps(store, meta.committed.keys(), keep)?;
    for contig in new_contigs {
        let dir = Paths3::new(store, contig).contig_dir().to_path_buf();
        if dir.is_dir() {
            fs::remove_dir_all(&dir).map_err(io_err(format!("remove {}", dir.display())))?;
        }
    }
    sync_dir(store).map_err(io_err(format!("fsync dir {}", store.display())))
}

/// Fold the FORMAT values of `tile`'s original rows into `stats`
/// (continuation rows repeat an original's values).
fn observe_format(tile: &Tile, fields: &[FieldSpec], fmt_idx: &[usize], stats: &mut [ScanStats]) {
    for s in tile.sites.iter().filter(|s| s.cont_start.is_none()) {
        for (f, &fi) in fmt_idx.iter().enumerate() {
            for &x in &s.format.vals[f] {
                stats[fi].observe_staged(&fields[fi], x);
            }
        }
    }
}

/// Bytes of staged INFO narrowed at a time (a multiple of 4).
const NARROW_PIECE: u64 = 1 << 20;

/// Replace the staged INFO file `path` (4 B per row) with its values in
/// `field`'s dtype, 1 MiB at a time, through a temporary file beside it that
/// is fsynced and renamed over it. The caller fsyncs the directory.
fn narrow_info(path: &Path, field: &ResolvedField, is_float: bool) -> Result<(), ConversionError> {
    let tmp = path.with_extension("bin.tmp");
    let read_err = || io_err(format!("read {}", path.display()));
    let write_err = || io_err(format!("write {}", tmp.display()));
    let mut staged = File::open(path).map_err(read_err())?;
    let mut out = File::create(&tmp).map_err(io_err(format!("create {}", tmp.display())))?;
    let (mut buf, mut narrow) = (Vec::new(), Vec::new());
    loop {
        buf.clear();
        (&mut staged)
            .take(NARROW_PIECE)
            .read_to_end(&mut buf)
            .map_err(read_err())?;
        if buf.is_empty() {
            break;
        }
        narrow.clear();
        for &b in buf.as_chunks::<4>().0 {
            encode_staged(&mut narrow, field, is_float, u32::from_le_bytes(b));
        }
        out.write_all(&narrow).map_err(write_err())?;
    }
    out.sync_all().map_err(write_err())?;
    fs::rename(&tmp, path).map_err(io_err(format!("rename {}", tmp.display())))
}

/// Resolve every field's dtype from the merged per-contig `stats` (or, on
/// an append, check the values fit the store's `existing` dtypes and keep
/// them), then rewrite callset `callset`'s staged INFO files to it.
fn finalize_fields3(
    store: &Path,
    callset: usize,
    contigs: &[String],
    fields: &[FieldSpec],
    stats: &[ScanStats],
    existing: Option<&[ResolvedField]>,
) -> Result<Vec<ResolvedField>, ConversionError> {
    let resolved = match existing {
        Some(store_fields) => {
            for (rf, st) in store_fields.iter().zip(stats) {
                check_fits(rf, st).map_err(|e| {
                    ConversionError::Input(format!(
                        "appended values do not fit the store's {} dtype {}: {e}. Store dtypes \
                         never change on append; pass an explicit wider `dtype` for this \
                         field at the initial conversion (from_*), then append",
                        rf.name,
                        rf.dtype.as_str()
                    ))
                })?;
            }
            store_fields.to_vec()
        }
        None => fields
            .iter()
            .zip(stats)
            .map(|(f, st)| resolve_field(f, st))
            .collect::<Result<Vec<_>, _>>()?,
    };
    for contig in contigs {
        let paths = Paths3::new(store, contig);
        for (f, r) in fields.iter().zip(&resolved) {
            if f.category != FieldCategory::Info {
                continue;
            }
            narrow_info(
                &paths.callset_info_bin(callset, &f.name),
                r,
                f.stage_is_float(),
            )?;
        }
        if fields.iter().any(|f| f.category == FieldCategory::Info) {
            let dir = paths.callset_dir(callset).join("info");
            sync_dir(&dir).map_err(io_err(format!("fsync dir {}", dir.display())))?;
        }
    }
    Ok(resolved)
}

/// Write one callset (`sources`: one `(contig, SourceSpec)` per contig, all
/// over `params.samples`) into `store`, and record it in `meta`: new samples,
/// blocks, the callset, contigs and per-contig committed lengths. Does NOT
/// write `meta.json`; the caller commits. Returns the number of out-of-scope
/// ALTs dropped by the readers.
///
/// On a store that already has callsets this appends (see the module docs):
/// [`check_append`] runs first, and the store's append-only files must
/// already be at their committed lengths ([`append_callset`] ensures it).
pub fn write_callset(
    sources: Vec<(String, SourceSpec)>,
    store: &Path,
    meta: &mut Meta3,
    params: WriteParams,
    sink: &EventSink,
) -> Result<u64, ConversionError> {
    write_callset_with(
        sources,
        store,
        meta,
        params,
        Svar2Engine::Merge,
        sink,
        &mut || Ok(()),
    )
}

fn write_callset_with(
    mut sources: Vec<(String, SourceSpec)>,
    store: &Path,
    meta: &mut Meta3,
    mut params: WriteParams,
    engine: Svar2Engine,
    sink: &EventSink,
    // Called once, after every check and the direct engine's planning and
    // before the first write. Takes or clears the output.
    begin: &mut dyn FnMut() -> Result<(), ConversionError>,
) -> Result<u64, ConversionError> {
    check_append(meta, &mut params, &mut sources)?;
    let appending = !meta.callsets.is_empty();
    if params.samples.is_empty() {
        return Err(ConversionError::Input(
            "an SVAR3 callset needs at least one sample".into(),
        ));
    }
    let ploidy = meta.ploidy as usize;
    let block_size = meta.block_size;
    if ploidy > u8::MAX as usize {
        return Err(ConversionError::Input(format!(
            "SVAR3 supports ploidy up to 255; got {ploidy}"
        )));
    }
    if ploidy == 0
        || meta.tile_size == 0
        || block_size == 0
        || !(block_size as usize).is_multiple_of(ploidy)
    {
        return Err(ConversionError::Input(format!(
            "SVAR3 needs ploidy > 0, tile_size > 0 and block_size a positive multiple of \
             ploidy; got ploidy={ploidy}, tile_size={}, block_size={block_size}",
            meta.tile_size
        )));
    }
    let n_haps = u32::try_from(params.samples.len() * ploidy)
        .map_err(|_| ConversionError::Input("too many haplotypes for SVAR3 (u32)".into()))?;
    let blocks: Vec<(u32, u32)> = (0..n_haps)
        .step_by(block_size as usize)
        .map(|lo| (lo, (lo + block_size).min(n_haps)))
        .collect();
    let callset = meta.callsets.len();
    let encode_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(params.encode_threads.max(1))
        .thread_name(|i| format!("svar3-enc-{i}"))
        .build()
        .expect("build SVAR3 encode pool");
    #[cfg(test)]
    let probe = LIVE_PROBE.with(|p| p.borrow().clone());

    let contigs: Vec<String> = sources.iter().map(|(c, _)| c.clone()).collect();
    let cx = ContigCtx {
        store,
        callset,
        tile_size: meta.tile_size,
        ploidy,
        blocks: &blocks,
        old_blocks: meta.blocks.len(),
        ilen_prefix: meta.ilen_prefix,
        checksum: meta.has_chunk_checksum(),
        committed: &meta.committed,
        params: &params,
        missing_recorded: meta.missingness == Missingness::Recorded,
        #[cfg(test)]
        presence: PRESENCE_OVERRIDE.with(|p| p.get()),
        #[cfg(not(test))]
        presence: crate::types::Presence::Sparse,
        encode_pool: &encode_pool,
        sink,
        direct: None,
        #[cfg(test)]
        live: probe.as_deref(),
    };
    // The direct engine writes new stores only: it has no committed long
    // alleles to reuse.
    let direct = match engine {
        Svar2Engine::Direct { budget, strict }
            if callset == 0
                && meta.tile_size <= DIRECT_MAX_TILE
                && sources
                    .iter()
                    .all(|(_, s)| matches!(s, SourceSpec::Svar2 { .. })) =>
        {
            Some((budget, strict))
        }
        _ => None,
    };
    let planned = match direct {
        Some((budget, strict)) => Some(plan_contigs(&sources, budget, strict, &cx)?),
        None => None,
    };
    begin()?;
    create_dir(store)?;
    if let Some(parent) = store.parent().filter(|p| !p.as_os_str().is_empty()) {
        sync_dir(parent).map_err(io_err(format!("fsync dir {}", parent.display())))?;
    }
    let results = match planned {
        Some(plan) => convert_contigs(sources, plan, &cx)?,
        None => run_contigs(sources, params.concurrent_contigs, &cx),
    };

    let mut dropped = 0u64;
    let mut outs = Vec::with_capacity(results.len());
    let mut stats = vec![ScanStats::empty(); params.fields.len()];
    let mut phase = PhaseFlags::NONE;
    for r in results {
        let out = r?;
        dropped += out.dropped;
        phase.merge(out.phase);
        for (a, b) in stats.iter_mut().zip(&out.stats) {
            a.merge(*b);
        }
        outs.push(out);
    }
    // Contigs the store has but this callset lacks.
    let mut absent = Vec::new();
    for contig in meta.contigs.iter().filter(|c| !contigs.contains(c)) {
        let base = meta.committed.get(contig).ok_or_else(|| {
            ConversionError::Input(format!("contig {contig} has no committed lengths"))
        })?;
        let c = write_absent_contig(store, contig, callset, blocks.len(), base, &params.fields)?;
        absent.push((contig.clone(), c));
    }
    let all_contigs: Vec<String> = contigs
        .iter()
        .chain(absent.iter().map(|(c, _)| c))
        .cloned()
        .collect();
    // A multi-callset store gets a site-id map per contig for its new
    // callset count (svar3::site_ids), from every callset's site list.
    // At most `concurrent_contigs` at once (each maps every callset's site
    // lists and keeps a buffer per section).
    if callset >= 1 {
        for group in all_contigs.chunks(params.concurrent_contigs.max(1)) {
            group
                .par_iter()
                .try_for_each(|c| write_site_ids(store, c, callset + 1))?;
        }
    }
    let resolved = finalize_fields3(
        store,
        callset,
        &all_contigs,
        &params.fields,
        &stats,
        appending.then_some(meta.fields.as_slice()),
    )?;
    sync_dir(store).map_err(io_err(format!("fsync dir {}", store.display())))?;

    let first_block = meta.blocks.len() as u32;
    meta.samples.extend(params.samples.iter().cloned());
    meta.blocks.extend(blocks.iter().map(|&(lo, hi)| BlockMeta {
        callset: callset as u32,
        n_haps: hi - lo,
    }));
    meta.fields = resolved;
    meta.callsets.push(CallsetMeta {
        first_block,
        n_blocks: blocks.len() as u32,
        sources: params.sources.clone(),
    });
    for (contig, out) in contigs.into_iter().zip(outs) {
        if !meta.contigs.contains(&contig) {
            meta.contigs.push(contig.clone());
        }
        meta.committed.insert(contig, out.committed);
        if out.hap_dict {
            meta.declare_hap_dict();
        }
    }
    for (contig, c) in absent {
        meta.committed.insert(contig, c);
    }
    // Every append from this build keeps the maps (written above for a
    // multi-callset result), so the feature holds whatever the store had.
    meta.declare_site_ids_map();
    // Phase status of this callset's het calls; a source without missingness
    // (SVAR1/SVAR2) has no phase to give either. It joins the store's status
    // (a store's first callset has none to join).
    let callset_phasing = if meta.missingness == Missingness::Recorded {
        Phasing::from_flags(phase)
    } else {
        Phasing::Unknown
    };
    meta.phasing = if appending {
        meta.phasing.combine(callset_phasing)
    } else {
        callset_phasing
    };
    meta.declare_phasing();
    Ok(dropped)
}

/// Append one callset (new samples, as new blocks) to the existing store at
/// `store`, whose `meta.json` is `meta` (spec §8): validate
/// ([`check_append`]), truncate every append-only file to its committed
/// length and delete uncommitted callset/contig directories (recovering a
/// crashed append), [`write_callset`], then commit `meta.json`. Old bytes
/// are never modified. On error nothing is committed and `meta` is left as
/// it was.
///
/// Holds the store's [`StoreLock`] from re-reading `meta.json` through the
/// commit; errors if another writer holds it, or if `meta.json` no longer
/// equals `meta` (another writer committed since `meta` was read).
pub fn append_callset(
    mut sources: Vec<(String, SourceSpec)>,
    store: &Path,
    meta: &mut Meta3,
    mut params: WriteParams,
    sink: &EventSink,
) -> Result<u64, ConversionError> {
    let _lock = StoreLock::acquire(store)?;
    // `meta` was read before the lock: if another writer committed since,
    // its validation (samples, fields, lengths) is stale.
    let current = Meta3::load(store).map_err(io_err(format!(
        "read {}",
        super::layout::meta_json(store).display()
    )))?;
    if current != *meta {
        return Err(ConversionError::Input(format!(
            "{} changed since it was opened (another writer committed); reopen it \
             and retry",
            store.display()
        )));
    }
    if meta.callsets.is_empty() {
        return Err(ConversionError::Input(
            "append needs a store with at least one callset".into(),
        ));
    }
    check_append(meta, &mut params, &mut sources)?;
    let new_contigs: Vec<String> = sources
        .iter()
        .map(|(c, _)| c.clone())
        .filter(|c| !meta.committed.contains_key(c))
        .collect();
    recover_uncommitted(store, meta, &new_contigs)?;
    let mut next = meta.clone();
    let dropped = write_callset(sources, store, &mut next, params, sink)?;
    next.commit(store).map_err(io_err(format!(
        "commit {}",
        super::layout::meta_json(store).display()
    )))?;
    *meta = next;
    // Older maps are unreachable from the committed meta. Best effort: a
    // failure leaves them for the next append's recovery to delete.
    let _ = remove_site_id_maps(store, meta.committed.keys(), Some(meta.callsets.len()));
    Ok(dropped)
}

/// Write every contig, at most `concurrent` at a time, and return the results
/// in input order.
///
/// Contigs run on plain OS threads pulling from a shared queue, not on a
/// rayon pool: a rayon worker blocked in `encode_pool.install` steals from
/// its own pool, so a contig pool would start extra contigs mid-tile and
/// break both the `concurrent_contigs` and the memory bound.
pub(super) fn run_contigs(
    sources: Vec<(String, SourceSpec)>,
    concurrent: usize,
    cx: &ContigCtx,
) -> Vec<Result<ContigOut, ConversionError>> {
    let n = sources.len();
    let workers = concurrent.max(1).min(n);
    let queue = Mutex::new(sources.into_iter().enumerate());
    let mut results: Vec<Option<Result<ContigOut, ConversionError>>> =
        (0..n).map(|_| None).collect();
    thread::scope(|s| {
        let queue = &queue;
        let handles: Vec<_> = (0..workers)
            .map(|i| {
                thread::Builder::new()
                    .name(format!("svar3-contig-{i}"))
                    .spawn_scoped(s, move || {
                        let mut done = Vec::new();
                        loop {
                            let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                            let Some((idx, (contig, source))) = next else {
                                break;
                            };
                            done.push((idx, write_contig(&contig, source, cx)));
                        }
                        done
                    })
                    .expect("spawn SVAR3 contig worker")
            })
            .collect();
        for h in handles {
            // A panicked worker leaves its slots empty; reported below.
            if let Ok(done) = h.join() {
                for (idx, r) in done {
                    results[idx] = Some(r);
                }
            }
        }
    });
    results
        .into_iter()
        .map(|r| {
            r.unwrap_or_else(|| {
                Err(ConversionError::WorkerPanicked {
                    thread: "svar3-contig".into(),
                })
            })
        })
        .collect()
}

/// [`write_callset`], then commit `meta.json`, holding the store's
/// [`StoreLock`] throughout (the directory is created if absent). Nothing is
/// committed unless every contig succeeded.
pub fn convert(
    sources: Vec<(String, SourceSpec)>,
    store: &Path,
    meta: &mut Meta3,
    params: WriteParams,
    sink: &EventSink,
) -> Result<u64, ConversionError> {
    convert_svar2(sources, store, meta, params, Svar2Engine::Merge, None, sink)
}

/// [`convert`] of a finished SVAR2 store's contigs with `engine`.
///
/// `replace` says what to do about an output already at `store`: `None` writes
/// into it (as [`convert`] does), `Some(true)` removes it under its writer lock
/// and `Some(false)` refuses a store already committed there. Nothing at
/// `store` is created, removed or changed before the sources are open and, for
/// the direct engine, the conversion is planned: an error raised until then
/// leaves the old output as it was.
pub fn convert_svar2(
    sources: Vec<(String, SourceSpec)>,
    store: &Path,
    meta: &mut Meta3,
    params: WriteParams,
    engine: Svar2Engine,
    replace: Option<bool>,
    sink: &EventSink,
) -> Result<u64, ConversionError> {
    // Held from `begin` through the commit. Only its holder writes or removes
    // anything, so a writer that is refused it changes nothing.
    let mut lock = None;
    let dropped = write_callset_with(sources, store, meta, params, engine, sink, &mut || {
        if replace == Some(true) && (store.exists() || store.is_symlink()) {
            remove_store(store)?;
        }
        create_dir(store)?;
        lock = Some(StoreLock::acquire(store)?);
        if replace == Some(false) && super::layout::meta_json(store).exists() {
            return Err(ConversionError::Input(format!(
                "{} already holds a store (written while this conversion was starting)",
                store.display()
            )));
        }
        Ok(())
    })?;
    commit_locked(meta, store, Meta3::commit)?;
    Ok(dropped)
}

fn commit_locked(
    meta: &Meta3,
    store: &Path,
    commit: impl FnOnce(&Meta3, &Path) -> io::Result<()>,
) -> Result<(), ConversionError> {
    commit(meta, store).map_err(io_err(format!(
        "commit {}",
        super::layout::meta_json(store).display()
    )))
}

/// [`convert`] with the commit step injectable (tests inject a failure).
#[cfg(test)]
fn convert_with_commit(
    sources: Vec<(String, SourceSpec)>,
    store: &Path,
    meta: &mut Meta3,
    params: WriteParams,
    engine: Svar2Engine,
    sink: &EventSink,
    commit: impl FnOnce(&Meta3, &Path) -> io::Result<()>,
) -> Result<u64, ConversionError> {
    create_dir(store)?;
    let _lock = StoreLock::acquire(store)?;
    let dropped = write_callset_with(sources, store, meta, params, engine, sink, &mut || Ok(()))?;
    commit_locked(meta, store, commit)?;
    Ok(dropped)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::svar3::chunk::{CallKind, ChunkView};
    use crate::svar3::meta::Missingness;
    use rust_htslib::bcf::record::GenotypeAllele;
    use rust_htslib::bcf::{Format, Header, Writer};
    use std::collections::BTreeSet;

    /// (0-based pos, REF, ALT, per-hap allele: 1 alt, 0 ref, -1 missing).
    type Rec<'a> = (i64, &'a [u8], &'a [u8], Vec<i32>);

    pub(crate) fn build_bcf(path: &Path, chrom: &str, samples: &[&str], recs: &[Rec]) {
        let mut header = Header::new();
        header.push_record(format!("##contig=<ID={chrom},length=100000>").as_bytes());
        header.push_record(b"##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">");
        for s in samples {
            header.push_sample(s.as_bytes());
        }
        {
            let mut w = Writer::from_path(path, &header, false, Format::Bcf).unwrap();
            for (pos, r, a, gt) in recs {
                let mut rec = w.empty_record();
                rec.set_rid(Some(0));
                rec.set_pos(*pos);
                rec.set_alleles(&[r, a]).unwrap();
                let g: Vec<GenotypeAllele> = gt
                    .iter()
                    .map(|&x| {
                        if x < 0 {
                            GenotypeAllele::PhasedMissing
                        } else {
                            GenotypeAllele::Phased(x)
                        }
                    })
                    .collect();
                rec.push_genotypes(&g).unwrap();
                w.write(&rec).unwrap();
            }
        }
        crate::index_bcf_csi(path.to_str().unwrap()).unwrap();
    }

    fn vcf_source(path: &Path) -> SourceSpec {
        SourceSpec::Vcf {
            vcf_path: path.to_str().unwrap().to_string(),
            htslib_threads: 1,
            reader_workers: 1,
            overshard: 1,
            contig_records: None,
            pending_budget_bytes: 1 << 30,
            unit_records: 0,
            regions: Vec::new(),
            overlap: crate::svar2_view::OverlapMode::Pos,
        }
    }

    fn params(samples: &[&str]) -> WriteParams {
        WriteParams {
            hap_coding: None,
            samples: samples.iter().map(|s| s.to_string()).collect(),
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
        }
    }

    const SAMPLES: [&str; 3] = ["s0", "s1", "s2"];

    /// SNPs in tiles 0, 2 and 5 (T = 100) with missing calls; a deletion in
    /// tile 2 that reaches tile 3.
    fn records() -> Vec<Rec<'static>> {
        vec![
            (10, b"A", b"C", vec![1, 0, 0, -1, 0, 0]),
            (15, b"G", b"T", vec![0, 0, 0, 0, 1, 1]),
            (250, b"ACGTA", b"A", vec![0, 1, 0, 0, -1, -1]),
            (260, b"C", b"G", vec![-1, -1, 1, 1, 0, 0]),
            (530, b"T", b"A", vec![0, 0, 0, 0, 0, 1]),
        ]
    }

    fn write_store(dir: &Path) -> (std::path::PathBuf, Meta3) {
        let bcf = dir.join("in.bcf");
        build_bcf(&bcf, "chr1", &SAMPLES, &records());
        let store = dir.join("store");
        let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
        convert(
            vec![("chr1".into(), vcf_source(&bcf))],
            &store,
            &mut meta,
            params(&SAMPLES),
            &EventSink::disabled(),
        )
        .unwrap();
        (store, meta)
    }

    /// A callset class's `sites.bin` as `(pos, key)` columns.
    fn read_sites(p: &Path) -> (Vec<u32>, Vec<u32>) {
        let b = fs::read(p).unwrap();
        sitelist::SiteListLayout::parse(&b)
            .unwrap()
            .view(&b)
            .decode_all()
    }

    fn read_u32s(p: &Path) -> Vec<u32> {
        fs::read(p)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    }

    fn read_u64s(p: &Path) -> Vec<u64> {
        fs::read(p)
            .unwrap()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| u64::from_le_bytes(c))
            .collect()
    }

    /// Every file under `dir`, as (relative path, bytes).
    fn tree(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    let rel = p.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
                    out.push((rel, fs::read(&p).unwrap()));
                }
            }
        }
        out.sort();
        out
    }

    /// Grid and sparse presence write byte-identical stores, at any chunk
    /// size and thread count.
    #[test]
    fn sparse_presence_stores_equal_grid_stores() {
        use crate::types::Presence;
        let tmp = tempfile::tempdir().unwrap();
        let bcf = tmp.path().join("in.bcf");
        build_bcf(&bcf, "chr1", &SAMPLES, &records());
        let mut reference: Option<Vec<(String, Vec<u8>)>> = None;
        for presence in [Presence::Grid, Presence::Sparse] {
            for chunk_size in [1usize, 2, 3, 100] {
                for threads in [1usize, 4] {
                    PRESENCE_OVERRIDE.with(|p| p.set(presence));
                    let store = tmp
                        .path()
                        .join(format!("s-{presence:?}-{chunk_size}-{threads}"));
                    let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
                    let mut prm = params(&SAMPLES);
                    prm.chunk_size = chunk_size;
                    prm.processing_threads = threads;
                    convert(
                        vec![("chr1".into(), vcf_source(&bcf))],
                        &store,
                        &mut meta,
                        prm,
                        &EventSink::disabled(),
                    )
                    .unwrap();
                    PRESENCE_OVERRIDE.with(|p| p.set(Presence::Sparse));
                    let files = tree(&store);
                    match &reference {
                        None => reference = Some(files),
                        Some(r) => assert_eq!(
                            &files, r,
                            "{presence:?} chunk_size={chunk_size} threads={threads}"
                        ),
                    }
                }
            }
        }
    }

    #[test]
    fn roundtrip_calls_through_chunks() {
        let tmp = tempfile::tempdir().unwrap();
        let (store, meta) = write_store(tmp.path());
        assert_eq!(Meta3::load(&store).unwrap(), meta);
        assert_eq!(meta.blocks.len(), 3);
        assert_eq!(meta.contigs, vec!["chr1".to_string()]);

        let p = Paths3::new(&store, "chr1");
        let ntiles = read_u32s(&p.block_ntiles_bin());
        assert_eq!(ntiles, vec![6, 6, 6]);
        let offs = read_u64s(&p.chunk_offset_bin());
        let lens = read_u32s(&p.chunk_len_bin());
        assert_eq!(offs.len(), 18);
        assert_eq!(lens.len(), 18);
        let chunks = fs::read(p.chunks_bin()).unwrap();
        let c = &meta.committed["chr1"];
        assert_eq!(c.chunks, chunks.len() as u64);
        assert_eq!(c.chunk_offset, 18 * 8);
        assert_eq!(c.chunk_len, 18 * 4);
        assert_eq!(c.block_ntiles, 12);
        assert_eq!(c.long_allele_offsets, 8); // just the leading 0
        assert_eq!(read_u64s(&p.long_allele_offsets_bin()), vec![0]);

        // Tiles 1 and 4 have no sites: empty in every block.
        for b in 0..3 {
            for t in [1usize, 4] {
                assert_eq!(lens[b * 6 + t], 0, "block {b} tile {t}");
            }
        }

        // Decode every (abs pos, global hap, kind) from the chunks.
        let mut got_c = BTreeSet::new();
        let mut got_m = BTreeSet::new();
        let mut cont = BTreeSet::new();
        for b in 0..3u32 {
            for t in 0..6u32 {
                let row = (b * 6 + t) as usize;
                if lens[row] == 0 {
                    continue;
                }
                let bytes = &chunks[offs[row] as usize..offs[row] as usize + lens[row] as usize];
                let v = ChunkView::parse(bytes).unwrap();
                assert_eq!(v.n_haps(), 2);
                let n = v.n_sites(Class::Snp) + v.n_sites(Class::Indel);
                for h in 0..2u32 {
                    for (kind, set) in [
                        (CallKind::Carrier, &mut got_c),
                        (CallKind::Missing, &mut got_m),
                    ] {
                        v.hap_calls(h, 0..n, kind, |i| {
                            let s = v.site(i);
                            if let Some(cs) = s.cont_start {
                                if kind == CallKind::Carrier {
                                    cont.insert((t, (t * 100) as i64 + cs as i64, b * 2 + h));
                                }
                            } else {
                                set.insert((t * 100 + s.pos_off, b * 2 + h));
                            }
                        })
                        .unwrap();
                    }
                }
            }
        }
        let mut want_c = BTreeSet::new();
        let mut want_m = BTreeSet::new();
        for (pos, _, _, gt) in records() {
            for (h, &a) in gt.iter().enumerate() {
                match a {
                    1 => want_c.insert((pos as u32, h as u32)),
                    -1 => want_m.insert((pos as u32, h as u32)),
                    _ => false,
                };
            }
        }
        assert_eq!(got_c, want_c);
        assert_eq!(got_m, want_m);
        // The deletion at 250 (del_len 4) spans [250, 255): tile 2 only, so
        // no continuation rows here.
        assert!(cont.is_empty());

        // Callset site list.
        assert_eq!(
            read_sites(&p.callset_sites_bin(0, Class::Snp)).0,
            vec![10, 15, 260, 530]
        );
        let (ip, ik) = read_sites(&p.callset_sites_bin(0, Class::Indel));
        assert_eq!(ip, vec![250]);
        assert_eq!(ik.len(), 1);
    }

    #[test]
    fn deletion_crossing_tiles_gets_continuation_rows() {
        let tmp = tempfile::tempdir().unwrap();
        let bcf = tmp.path().join("in.bcf");
        // del_len 150 at 90 spans [90, 241): tiles 0, 1, 2.
        let mut r = vec![b'A'; 151];
        r[0] = b'C';
        let r: &'static [u8] = Box::leak(r.into_boxed_slice());
        build_bcf(&bcf, "chr1", &["s0"], &[(90, r, b"C", vec![0, 1])]);
        let store = tmp.path().join("store");
        let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
        convert(
            vec![("chr1".into(), vcf_source(&bcf))],
            &store,
            &mut meta,
            params(&["s0"]),
            &EventSink::disabled(),
        )
        .unwrap();
        let p = Paths3::new(&store, "chr1");
        assert_eq!(read_u32s(&p.block_ntiles_bin()), vec![3]);
        let lens = read_u32s(&p.chunk_len_bin());
        let offs = read_u64s(&p.chunk_offset_bin());
        assert!(lens.iter().all(|&l| l > 0));
        let chunks = fs::read(p.chunks_bin()).unwrap();
        for t in 1..3usize {
            let v =
                ChunkView::parse(&chunks[offs[t] as usize..offs[t] as usize + lens[t] as usize])
                    .unwrap();
            let s = v.site(0);
            assert_eq!(s.cont_start, Some(90 - (t as i32) * 100));
            assert_eq!(s.del_len, 150);
        }
    }

    /// A contig whose only atom has no carrier yields no tile: every block
    /// still gets a `block_ntiles` entry (0) and the index files are empty.
    #[test]
    fn contig_without_tiles_has_zero_ntiles_per_block() {
        let tmp = tempfile::tempdir().unwrap();
        let bcf = tmp.path().join("in.bcf");
        build_bcf(
            &bcf,
            "chr1",
            &SAMPLES,
            &[(10, b"A", b"C", vec![0, -1, 0, 0, 0, 0])],
        );
        let store = tmp.path().join("store");
        let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
        convert(
            vec![("chr1".into(), vcf_source(&bcf))],
            &store,
            &mut meta,
            params(&SAMPLES),
            &EventSink::disabled(),
        )
        .unwrap();
        let p = Paths3::new(&store, "chr1");
        assert_eq!(read_u32s(&p.block_ntiles_bin()), vec![0, 0, 0]);
        let c = &meta.committed["chr1"];
        assert_eq!((c.chunks, c.chunk_offset, c.chunk_len), (0, 0, 0));
        assert_eq!(c.block_ntiles, 12);
        assert!(read_sites(&p.callset_sites_bin(0, Class::Snp)).0.is_empty());
    }

    /// Ruling R2: `meta.json` is the commit; a failed commit leaves none.
    #[test]
    fn test_meta_written_last() {
        let tmp = tempfile::tempdir().unwrap();
        let bcf = tmp.path().join("in.bcf");
        build_bcf(&bcf, "chr1", &SAMPLES, &records());
        let store = tmp.path().join("store");
        let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
        let mut saw_data = false;
        let err = convert_with_commit(
            vec![("chr1".into(), vcf_source(&bcf))],
            &store,
            &mut meta,
            params(&SAMPLES),
            Svar2Engine::Merge,
            &EventSink::disabled(),
            |_, s| {
                // Every data file is in place before the commit runs.
                saw_data = Paths3::new(s, "chr1").chunks_bin().is_file();
                Err(io::Error::other("injected commit failure"))
            },
        )
        .unwrap_err();
        assert!(saw_data);
        assert!(err.to_string().contains("injected commit failure"), "{err}");
        assert!(!store.join("meta.json").exists());
        assert!(!store.join("meta.json.tmp").exists());
    }

    /// A failure before the commit (a source that cannot be read) leaves no
    /// `meta.json` either.
    #[test]
    fn failed_contig_commits_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let bcf = tmp.path().join("in.bcf");
        build_bcf(&bcf, "chr1", &SAMPLES, &records());
        let store = tmp.path().join("store");
        let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
        let res = convert(
            vec![
                ("chr1".into(), vcf_source(&bcf)),
                ("chr2".into(), vcf_source(&tmp.path().join("missing.bcf"))),
            ],
            &store,
            &mut meta,
            params(&SAMPLES),
            &EventSink::disabled(),
        );
        assert!(res.is_err());
        assert!(!store.join("meta.json").exists());
        assert!(meta.callsets.is_empty());
    }

    /// Contigs never nest: with `concurrent_contigs = k`, at most `k` are
    /// live at once even while their tiles wait on the encode pool.
    #[test]
    fn live_contigs_bounded_by_concurrent_contigs() {
        let tmp = tempfile::tempdir().unwrap();
        let contigs: Vec<String> = (1..=6).map(|i| format!("chr{i}")).collect();
        let mut sources = Vec::new();
        for c in &contigs {
            let bcf = tmp.path().join(format!("{c}.bcf"));
            build_bcf(&bcf, c, &SAMPLES, &records());
            sources.push((c.clone(), bcf));
        }
        let mut stores = Vec::new();
        for k in [1usize, 2] {
            let gauge = Arc::new(LiveGauge::default());
            LIVE_PROBE.with(|p| *p.borrow_mut() = Some(gauge.clone()));
            let store = tmp.path().join(format!("store{k}"));
            let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
            let mut prm = params(&SAMPLES);
            prm.concurrent_contigs = k;
            prm.encode_threads = 1;
            convert(
                sources
                    .iter()
                    .map(|(c, p)| (c.clone(), vcf_source(p)))
                    .collect(),
                &store,
                &mut meta,
                prm,
                &EventSink::disabled(),
            )
            .unwrap();
            LIVE_PROBE.with(|p| *p.borrow_mut() = None);
            let max = gauge.max.load(std::sync::atomic::Ordering::SeqCst);
            assert!(max >= 1 && max <= k, "k={k}: max live {max}");
            assert_eq!(gauge.live.load(std::sync::atomic::Ordering::SeqCst), 0);
            assert_eq!(meta.contigs, contigs);
            stores.push(store);
        }
        // Output bytes do not depend on concurrency.
        for c in &contigs {
            let (p1, p2) = (Paths3::new(&stores[0], c), Paths3::new(&stores[1], c));
            for f in [
                Paths3::chunks_bin,
                Paths3::chunk_offset_bin,
                Paths3::chunk_len_bin,
                Paths3::block_ntiles_bin,
            ] {
                assert_eq!(fs::read(f(&p1)).unwrap(), fs::read(f(&p2)).unwrap(), "{c}");
            }
        }
    }

    #[test]
    fn rejects_block_size_not_multiple_of_ploidy() {
        let tmp = tempfile::tempdir().unwrap();
        let mut meta = Meta3::new(2, 100, 3, Missingness::Recorded);
        let err = write_callset(
            Vec::new(),
            tmp.path(),
            &mut meta,
            params(&SAMPLES),
            &EventSink::disabled(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("block_size"));
    }

    #[test]
    fn rejects_ploidy_above_255() {
        let tmp = tempfile::tempdir().unwrap();
        let mut meta = Meta3::new(256, 100, 256, Missingness::Recorded);
        let err = write_callset(
            Vec::new(),
            tmp.path(),
            &mut meta,
            params(&SAMPLES),
            &EventSink::disabled(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("ploidy up to 255"), "{err}");
    }

    /// Append writes only past the committed lengths, adds rows for the new
    /// blocks, and recovers from bytes a crashed append left behind.
    #[test]
    fn append_keeps_old_bytes_and_recovers() {
        let tmp = tempfile::tempdir().unwrap();
        let (store, meta) = write_store(tmp.path());
        let p = Paths3::new(&store, "chr1");
        let files = [
            p.chunks_bin(),
            p.chunk_offset_bin(),
            p.chunk_len_bin(),
            p.block_ntiles_bin(),
            p.long_alleles_bin(),
            p.long_allele_offsets_bin(),
        ];
        let before: Vec<Vec<u8>> = files.iter().map(|f| fs::read(f).unwrap()).collect();
        // Garbage past the committed end, and an orphan callset dir.
        let mut f = OpenOptions::new()
            .append(true)
            .open(p.chunks_bin())
            .unwrap();
        f.write_all(&[0xAB; 13]).unwrap();
        fs::create_dir_all(p.callset_dir(1).join("snp")).unwrap();
        fs::write(p.callset_sites_bin(1, Class::Snp), b"junk").unwrap();

        let bcf = tmp.path().join("new.bcf");
        build_bcf(
            &bcf,
            "chr1",
            &["t0"],
            &[(950, b"A", b"G", vec![1, -1])], // tile 9 > old last tile 5
        );
        let mut m = meta.clone();
        append_callset(
            vec![("chr1".into(), vcf_source(&bcf))],
            &store,
            &mut m,
            params(&["t0"]),
            &EventSink::disabled(),
        )
        .unwrap();
        assert_eq!(Meta3::load(&store).unwrap(), m);
        assert_eq!(m.blocks.len(), 4);
        assert_eq!(m.callsets[1].first_block, 3);
        for (f, old) in files.iter().zip(&before) {
            assert_eq!(&fs::read(f).unwrap()[..old.len()], &old[..], "{f:?}");
        }
        assert_eq!(read_u32s(&p.block_ntiles_bin()), vec![6, 6, 6, 10]);
        assert_eq!(read_sites(&p.callset_sites_bin(1, Class::Snp)).0, vec![950]);
        // Uncommitted bytes were dropped: the new chunk starts where the old
        // committed chunks.bin ended.
        let offs = read_u64s(&p.chunk_offset_bin());
        let lens = read_u32s(&p.chunk_len_bin());
        assert_eq!(offs.len(), 18 + 10);
        assert_eq!(offs[18 + 9], meta.committed["chr1"].chunks);
        assert!(lens[18 + 9] > 0);

        // Appending the same samples again is refused before any write.
        let snapshot: Vec<Vec<u8>> = files.iter().map(|f| fs::read(f).unwrap()).collect();
        let err = append_callset(
            vec![("chr1".into(), vcf_source(&bcf))],
            &store,
            &mut m,
            params(&["t0"]),
            &EventSink::disabled(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("already in the store"), "{err}");
        let after: Vec<Vec<u8>> = files.iter().map(|f| fs::read(f).unwrap()).collect();
        assert_eq!(snapshot, after);
    }

    /// Entries of `contig`'s `site_ids/`, sorted.
    fn site_id_entries(store: &Path, contig: &str) -> Vec<String> {
        let dir = Paths3::new(store, contig).site_ids_dir();
        let mut v: Vec<String> = fs::read_dir(dir)
            .map(|rd| {
                rd.map(|e| e.unwrap().file_name().into_string().unwrap())
                    .collect()
            })
            .unwrap_or_default();
        v.sort();
        v
    }

    /// Appends write a map on every contig, including one the new callset
    /// does not have; a commit deletes the older maps; recovery deletes
    /// uncommitted and stray maps (directories too) and keeps the
    /// committed one.
    #[test]
    fn site_id_maps_multi_contig_cleanup_and_recovery() {
        use crate::svar3::reader::ContigReader3;
        let tmp = tempfile::tempdir().unwrap();
        let (b1, b2) = (tmp.path().join("c1.bcf"), tmp.path().join("c2.bcf"));
        build_bcf(&b1, "chr1", &SAMPLES, &records());
        build_bcf(
            &b2,
            "chr2",
            &SAMPLES,
            &[(40, b"A", b"T", vec![1, 0, 0, 1, 0, 0])],
        );
        let store = tmp.path().join("store");
        let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
        convert(
            vec![
                ("chr1".into(), vcf_source(&b1)),
                ("chr2".into(), vcf_source(&b2)),
            ],
            &store,
            &mut meta,
            params(&SAMPLES),
            &EventSink::disabled(),
        )
        .unwrap();
        assert!(site_id_entries(&store, "chr1").is_empty());

        // Callset 1 has chr1 only.
        let n1 = tmp.path().join("n1.bcf");
        build_bcf(
            &n1,
            "chr1",
            &["t0"],
            &[(10, b"A", b"C", vec![0, 1]), (700, b"G", b"A", vec![1, 1])],
        );
        append_callset(
            vec![("chr1".into(), vcf_source(&n1))],
            &store,
            &mut meta,
            params(&["t0"]),
            &EventSink::disabled(),
        )
        .unwrap();
        for c in ["chr1", "chr2"] {
            assert_eq!(site_id_entries(&store, c), ["2.bin"], "{c}");
        }
        let r2 = ContigReader3::open(&store, "chr2", &meta).unwrap();
        assert_eq!(r2.n_site_ids().unwrap(), 1);
        assert_eq!(r2.site_table(0..1).unwrap().pos, vec![40]);
        let r1 = ContigReader3::open(&store, "chr1", &meta).unwrap();
        // The 5 sites plus 700 (10 A>C is shared).
        assert_eq!(r1.n_site_ids().unwrap(), 6);

        // Crashed-append leftovers: an uncommitted map, a stray name, a
        // directory tree.
        let d1 = Paths3::new(&store, "chr1").site_ids_dir();
        fs::write(d1.join("3.bin"), b"partial").unwrap();
        fs::write(d1.join("tmp"), b"x").unwrap();
        fs::create_dir_all(d1.join("junk").join("deeper")).unwrap();
        fs::write(d1.join("junk").join("deeper").join("f"), b"x").unwrap();
        recover_uncommitted(&store, &meta, &[]).unwrap();
        assert_eq!(site_id_entries(&store, "chr1"), ["2.bin"]);
        assert_eq!(
            ContigReader3::open(&store, "chr1", &meta)
                .unwrap()
                .n_site_ids()
                .unwrap(),
            6
        );

        // Callset 2 has chr2 only: append's own recovery removes the
        // leftovers, then 3.bin replaces 2.bin on both contigs.
        fs::write(d1.join("junkfile"), b"x").unwrap();
        fs::create_dir_all(d1.join("junkdir")).unwrap();
        let n2 = tmp.path().join("n2.bcf");
        build_bcf(
            &n2,
            "chr2",
            &["u0"],
            &[(40, b"A", b"T", vec![1, 0]), (90, b"C", b"G", vec![0, 1])],
        );
        append_callset(
            vec![("chr2".into(), vcf_source(&n2))],
            &store,
            &mut meta,
            params(&["u0"]),
            &EventSink::disabled(),
        )
        .unwrap();
        for c in ["chr1", "chr2"] {
            assert_eq!(site_id_entries(&store, c), ["3.bin"], "{c}");
        }
        let r2 = ContigReader3::open(&store, "chr2", &meta).unwrap();
        assert_eq!(r2.site_table(0..2).unwrap().pos, vec![40, 90]);
        let r1 = ContigReader3::open(&store, "chr1", &meta).unwrap();
        assert_eq!(r1.n_site_ids().unwrap(), 6);
    }

    /// Recovery unlinks symlinks under (or as) `site_ids/` and never
    /// deletes what they point to.
    #[test]
    fn site_id_cleanup_does_not_follow_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        let (store, meta) = write_store(tmp.path());
        let p = Paths3::new(&store, "chr1");
        let outside = tmp.path().join("outside");
        fs::create_dir_all(outside.join("sub")).unwrap();
        fs::write(outside.join("2.bin"), b"keep").unwrap();
        fs::write(outside.join("sub").join("f"), b"keep").unwrap();

        // `site_ids` itself is a link.
        std::os::unix::fs::symlink(&outside, p.site_ids_dir()).unwrap();
        recover_uncommitted(&store, &meta, &[]).unwrap();
        assert!(fs::symlink_metadata(p.site_ids_dir()).is_err());
        assert_eq!(fs::read(outside.join("2.bin")).unwrap(), b"keep");
        assert_eq!(fs::read(outside.join("sub").join("f")).unwrap(), b"keep");

        // Links inside a real `site_ids/`, to a directory and to a file.
        fs::create_dir(p.site_ids_dir()).unwrap();
        std::os::unix::fs::symlink(outside.join("sub"), p.site_ids_dir().join("d")).unwrap();
        std::os::unix::fs::symlink(outside.join("2.bin"), p.site_ids_dir().join("2.bin")).unwrap();
        remove_site_id_maps(&store, meta.committed.keys(), Some(2)).unwrap();
        assert_eq!(fs::read_dir(p.site_ids_dir()).unwrap().count(), 0);
        assert_eq!(fs::read(outside.join("2.bin")).unwrap(), b"keep");
        assert_eq!(fs::read(outside.join("sub").join("f")).unwrap(), b"keep");
    }

    /// A store takes one writer: while another holds `.lock`, an append and a
    /// convert fail fast and write nothing; an append whose `meta` is stale
    /// (another writer committed since) is refused.
    #[test]
    fn single_writer_lock() {
        let tmp = tempfile::tempdir().unwrap();
        let (store, meta) = write_store(tmp.path());
        let p = Paths3::new(&store, "chr1");
        let bcf = tmp.path().join("new.bcf");
        build_bcf(&bcf, "chr1", &["t0"], &[(950, b"A", b"G", vec![1, 0])]);
        let chunks = fs::read(p.chunks_bin()).unwrap();

        let held = StoreLock::acquire(&store).unwrap();
        let mut m = meta.clone();
        let err = append_callset(
            vec![("chr1".into(), vcf_source(&bcf))],
            &store,
            &mut m,
            params(&["t0"]),
            &EventSink::disabled(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("another process"), "{err}");
        let mut fresh = Meta3::new(2, 100, 2, Missingness::Recorded);
        let err = convert(
            vec![("chr1".into(), vcf_source(&bcf))],
            &store,
            &mut fresh,
            params(&["t0"]),
            &EventSink::disabled(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("another process"), "{err}");
        assert_eq!(fs::read(p.chunks_bin()).unwrap(), chunks);
        assert_eq!(Meta3::load(&store).unwrap(), meta);
        drop(held);

        let mut stale = meta.clone();
        stale.samples.push("ghost".into());
        let err = append_callset(
            vec![("chr1".into(), vcf_source(&bcf))],
            &store,
            &mut stale,
            params(&["t0"]),
            &EventSink::disabled(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("changed since"), "{err}");
        assert_eq!(fs::read(p.chunks_bin()).unwrap(), chunks);
    }

    #[test]
    fn append_refuses_raw_ilen_prefix_store() {
        let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
        meta.ilen_prefix = true;
        meta.callsets.push(CallsetMeta {
            first_block: 0,
            n_blocks: 0,
            sources: Vec::new(),
        });
        meta.committed.insert(
            "chr1".into(),
            CommittedLens {
                ilen_prefix: Some(8),
                chunk_crc32: Some(0),
                ..CommittedLens::default()
            },
        );
        let err = check_append(&meta, &mut params(&["x"]), &mut []).unwrap_err();
        assert!(err.to_string().contains("re-convert"), "{err}");
    }

    #[test]
    fn append_refuses_unknown_features() {
        for required in [false, true] {
            let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
            if required {
                meta.features.required.push("future_req".into());
            } else {
                meta.features.optional.push("future_opt".into());
            }
            let err = check_append(&meta, &mut params(&["x"]), &mut []).unwrap_err();
            assert!(matches!(err, ConversionError::Io { .. }), "{err}");
            let want = if required { "future_req" } else { "future_opt" };
            let msg = err.to_string();
            assert!(msg.contains(want) && msg.contains("cannot write"), "{msg}");
        }
        // Store and committed lengths disagree on the checksum column.
        let mut meta = Meta3::new(2, 100, 2, Missingness::Recorded);
        meta.callsets.push(CallsetMeta {
            first_block: 0,
            n_blocks: 0,
            sources: Vec::new(),
        });
        meta.committed
            .insert("chr1".into(), CommittedLens::default());
        let err = check_append(&meta, &mut params(&["x"]), &mut []).unwrap_err();
        assert!(err.to_string().contains("chunk_crc32.bin"), "{err}");
    }

    #[test]
    fn append_refuses_unknown_store() {
        let mut meta = Meta3::new(2, 100, 2, Missingness::Unknown);
        meta.callsets.push(CallsetMeta {
            first_block: 0,
            n_blocks: 0,
            sources: Vec::new(),
        });
        let err = check_append(&meta, &mut params(&["x"]), &mut []).unwrap_err();
        assert!(err.to_string().contains("unknown"), "{err}");
    }

    /// Duplicate atoms (equal `(pos, key)`, two callset rows) each read their
    /// own INFO row: duplicates in one block, in two blocks, and a deletion
    /// pair read through its continuation rows in a later tile.
    #[test]
    fn info_of_duplicate_atoms() {
        use crate::field::{FieldCategory, FieldSpec, HtslibType, StorageDtype};
        use crate::svar3::reader::{ContigReader3, HapOut};
        let tmp = tempfile::tempdir().unwrap();
        let bcf = tmp.path().join("in.bcf");
        // (pos, REF, ALT, haps, AC). Blocks are 2 haps (one sample) each.
        type Rec<'a> = (i64, &'a [u8], &'a [u8], [i32; 6], i32);
        let recs: [Rec; 6] = [
            (3, b"A", b"C", [1, 0, 0, 0, 0, 0], 11),
            (3, b"A", b"C", [0, 1, 0, 0, 0, 0], 12),
            (6, b"G", b"T", [0, 0, 1, 0, 0, 0], 21),
            (6, b"G", b"T", [0, 0, 0, 0, 0, 1], 22),
            (8, b"ACCCCCCCCCCCCCCCCCCCC", b"A", [0, 0, 0, 1, 0, 0], 31),
            (8, b"ACCCCCCCCCCCCCCCCCCCC", b"A", [0, 0, 0, 0, 1, 0], 32),
        ];
        {
            let mut header = Header::new();
            header.push_record(b"##contig=<ID=chr1,length=100000>");
            header.push_record(b"##INFO=<ID=AC,Number=A,Type=Integer,Description=\"AC\">");
            header.push_record(b"##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">");
            for s in SAMPLES {
                header.push_sample(s.as_bytes());
            }
            let mut w = Writer::from_path(&bcf, &header, false, Format::Bcf).unwrap();
            for (pos, r, a, gt, ac) in &recs {
                let mut rec = w.empty_record();
                rec.set_rid(Some(0));
                rec.set_pos(*pos);
                rec.set_alleles(&[r, a]).unwrap();
                rec.push_info_integer(b"AC", &[*ac]).unwrap();
                let g: Vec<GenotypeAllele> =
                    gt.iter().map(|&x| GenotypeAllele::Phased(x)).collect();
                rec.push_genotypes(&g).unwrap();
                w.write(&rec).unwrap();
            }
        }
        crate::index_bcf_csi(bcf.to_str().unwrap()).unwrap();
        for tile in [10u32, 1_000_000] {
            let store = tmp.path().join(format!("store{tile}"));
            let mut meta = Meta3::new(2, tile, 2, Missingness::Recorded);
            let mut p = params(&SAMPLES);
            p.fields = vec![FieldSpec {
                name: "AC".into(),
                category: FieldCategory::Info,
                htype: HtslibType::Int,
                dtype: StorageDtype::I32,
                default: None,
            }];
            convert(
                vec![("chr1".into(), vcf_source(&bcf))],
                &store,
                &mut meta,
                p,
                &EventSink::disabled(),
            )
            .unwrap();
            let r = ContigReader3::open(&store, "chr1", &meta).unwrap();
            let mut out = HapOut::default();
            let ac = |out: &HapOut, i: usize| {
                let v = &out.field_vals[0];
                let at = out.calls[i].fidx as usize * 4;
                i32::from_le_bytes(v[at..at + 4].try_into().unwrap())
            };
            // (hap, query) -> AC of each call, in call order.
            let want: [(u32, u32, &[i32]); 8] = [
                (0, 0, &[11]),
                (1, 0, &[12]),
                (2, 0, &[21]),
                (5, 0, &[22]),
                (3, 0, &[31]),
                (4, 0, &[32]),
                (3, 25, &[31]),
                (4, 25, &[32]),
            ];
            for (hap, qs, acs) in want {
                r.query_hap_fields(hap, qs, qs + 10, false, &[0], &mut out)
                    .unwrap();
                let got: Vec<i32> = (0..out.calls.len()).map(|i| ac(&out, i)).collect();
                assert_eq!(got, acs, "tile {tile} hap {hap} qs {qs}");
            }
        }
    }
}

#[cfg(test)]
mod site_list_form_tests {
    use super::*;

    /// A callset directory never holds both forms of a site list.
    #[test]
    fn writing_one_form_removes_the_other() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = Paths3::new(tmp.path(), "chr1");
        create_dir(&paths.callset_class_dir(0, Class::Snp)).unwrap();
        let (bin, zst) = (
            paths.callset_sites_bin(0, Class::Snp),
            paths.callset_sites_zst(0, Class::Snp),
        );
        write_sites_bin(&paths, 0, Class::Snp, b"a").unwrap();
        assert!(bin.exists() && !zst.exists());
        write_sites_zst(&paths, 0, Class::Snp, b"b").unwrap();
        assert!(zst.exists() && !bin.exists());
        write_sites_bin(&paths, 0, Class::Snp, b"c").unwrap();
        assert!(bin.exists() && !zst.exists());
    }
}

#[cfg(test)]
mod output_tests {
    use super::*;
    use crate::svar3::tile::{SiteFormat, TileSite};
    use crate::types::HapSet;

    fn pool() -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
    }

    /// The chunk of `(tile, block)`, or `None` for an empty one.
    fn chunk(tile: u32, block: u32) -> Option<(Vec<u8>, u32)> {
        let x = tile * 7 + block * 3;
        if x % 4 == 1 || tile == 4 {
            return None;
        }
        // Small ones (coalesced) and ones over the coalescing run size.
        let len = if x.is_multiple_of(11) {
            (3 << 19) + 8 * block as usize
        } else {
            8 * (1 + x as usize % 50)
        };
        let bytes: Vec<u8> = (0..len).map(|i| (i as u32 + x * 31) as u8).collect();
        let crc = crc32fast::hash(&bytes);
        Some((bytes, crc))
    }

    fn contig(dir: &Path) -> Paths3 {
        let paths = Paths3::new(dir, "chr1");
        create_dir(paths.contig_dir()).unwrap();
        paths
    }

    /// `append` against a sequential model of the file and its index, over
    /// skipped tiles, empty chunks, several splits of the chunk sequence and
    /// an uncommitted tail past the committed length.
    #[test]
    fn append_equals_sequential_writes() {
        const BLOCKS: u32 = 5;
        // Tiles 0, 1 and 5 are never appended.
        const TILES: [u32; 5] = [2, 3, 4, 6, 9];
        let pool = pool();
        let base = 16u64;
        let mut data = vec![0xAAu8; base as usize];
        let (mut off, mut len, mut crc) = (vec![], vec![], vec![]);
        let mut rows = vec![vec![(0u64, 0u32, 0u32); 10]; BLOCKS as usize];
        for t in 0..10 {
            for b in 0..BLOCKS {
                let at = data.len() as u64;
                rows[b as usize][t as usize] = (at, 0, 0);
                if let Some((bytes, c)) = TILES.contains(&t).then(|| chunk(t, b)).flatten() {
                    rows[b as usize][t as usize] = (at, bytes.len() as u32, c);
                    data.extend(bytes);
                }
            }
        }
        for &(o, l, c) in rows.iter().flatten() {
            off.push(o);
            len.push(l);
            crc.push(c);
        }
        for group in [1usize, 2, 3, 5, 7, 25] {
            let dir = tempfile::tempdir().unwrap();
            let paths = contig(dir.path());
            fs::write(paths.chunks_bin(), vec![0xAAu8; base as usize + 9_000_000]).unwrap();
            let mut w =
                ChunkWriter::create(&paths.chunks_bin(), BLOCKS as usize, base, true).unwrap();
            // Runs of consecutive tiles are one sequence, cut every `group`.
            for run in [&TILES[..3], &TILES[3..4], &TILES[4..]] {
                let cells: Vec<(u32, u32)> = run
                    .iter()
                    .flat_map(|&t| (0..BLOCKS).map(move |b| (t, b)))
                    .collect();
                for part in cells.chunks(group) {
                    let chunks = part.iter().map(|&(t, b)| chunk(t, b)).collect();
                    w.append(part[0].0, part[0].1, chunks, false, &pool)
                        .unwrap();
                }
            }
            assert!(!w.finish(&paths, &CommittedLens::default(), 2).unwrap());
            assert!(
                fs::read(paths.chunks_bin()).unwrap() == data,
                "group {group}"
            );
            assert_eq!(fs::read(paths.chunk_offset_bin()).unwrap(), u64s_le(&off));
            assert_eq!(fs::read(paths.chunk_len_bin()).unwrap(), u32s_le(&len));
            assert_eq!(fs::read(paths.chunk_crc32_bin()).unwrap(), u32s_le(&crc));
            assert_eq!(
                fs::read(paths.block_ntiles_bin()).unwrap(),
                u32s_le(&[0, 0, 10, 10, 10, 10, 10])
            );
        }
    }

    #[test]
    fn skip_to_adds_empty_rows_and_any_dict_is_kept() {
        let pool = pool();
        let dir = tempfile::tempdir().unwrap();
        let paths = contig(dir.path());
        let mut w = ChunkWriter::create(&paths.chunks_bin(), 2, 0, false).unwrap();
        w.skip_to(3);
        w.skip_to(1);
        w.append(3, 0, vec![None, Some((vec![1; 8], 0))], true, &pool)
            .unwrap();
        w.skip_to(5);
        assert!(w.finish(&paths, &CommittedLens::default(), 0).unwrap());
        assert_eq!(
            fs::read(paths.chunk_offset_bin()).unwrap(),
            u64s_le(&[0, 0, 0, 0, 8, 0, 0, 0, 0, 8])
        );
        assert_eq!(
            fs::read(paths.block_ntiles_bin()).unwrap(),
            u32s_le(&[5, 5])
        );
        assert!(!paths.chunk_crc32_bin().exists());
    }

    #[test]
    #[should_panic(expected = "chunks out of order")]
    fn append_refuses_a_gap_inside_a_tile() {
        let dir = tempfile::tempdir().unwrap();
        let paths = contig(dir.path());
        let mut w = ChunkWriter::create(&paths.chunks_bin(), 3, 0, false).unwrap();
        w.append(0, 0, vec![None], false, &pool()).unwrap();
        let _ = w.append(0, 2, vec![None], false, &pool());
    }

    #[test]
    fn append_reports_a_failed_write() {
        let dir = tempfile::tempdir().unwrap();
        let paths = contig(dir.path());
        for n in [1usize, 4] {
            let mut w = ChunkWriter::create(&paths.chunks_bin(), 4, 0, false).unwrap();
            // A read-only descriptor: every write fails.
            w.out = File::open(paths.chunks_bin()).unwrap();
            let chunks = (0..4)
                .map(|b| (b < n).then(|| (vec![0u8; 2 << 20], 0)))
                .collect();
            let err = w.append(0, 0, chunks, false, &pool()).unwrap_err();
            assert!(
                matches!(&err, ConversionError::Io { context, .. } if context == "write chunks.bin"),
                "{err}"
            );
        }
    }

    fn tile(index: u32, n_haps: u32) -> Tile {
        let site = |i: u32| TileSite {
            pos: index * 100 + i,
            class: Class::Indel,
            key: 0,
            del_len: 0,
            ilen: (index as i32 * 5 + i as i32) % 9 - 4,
            // Continuation rows are not counted.
            cont_start: (i == 3).then_some(-1),
            carriers: Arc::new(HapSet::List(
                (0..n_haps)
                    .filter(|h| (h * 7 + index + i).is_multiple_of(3))
                    .collect(),
            )),
            missing: Arc::new(HapSet::List(Vec::new())),
            info: Vec::new(),
            format: Arc::new(SiteFormat::default()),
            dup: 0,
        };
        Tile {
            index,
            sites: (0..6).map(site).collect(),
        }
    }

    #[test]
    fn push_sums_equals_push() {
        const N_HAPS: u32 = 10;
        let blocks = [(0u32, 4u32), (4, 10)];
        let tiles: Vec<Tile> = [1u32, 2, 5, 6]
            .into_iter()
            .map(|t| tile(t, N_HAPS))
            .collect();
        let run = |sums: bool, split: bool| {
            let dir = tempfile::tempdir().unwrap();
            let paths = contig(dir.path());
            let mut ip = IlenPrefix::create(&paths, N_HAPS).unwrap();
            for t in &tiles {
                if !sums {
                    ip.push(t).unwrap();
                    continue;
                }
                let per_block: Vec<(u32, Vec<i64>)> = blocks
                    .iter()
                    .map(|&(lo, hi)| {
                        let mut v = vec![0i64; (hi - lo) as usize];
                        for s in t.sites.iter().filter(|s| s.cont_start.is_none()) {
                            for h in s.carriers.slice(lo, hi) {
                                v[h as usize] += s.ilen as i64;
                            }
                        }
                        (lo, v)
                    })
                    .collect();
                if split {
                    // One tile in two block groups.
                    ip.push_sums(t.index, &per_block[..1]).unwrap();
                    ip.push_sums(t.index, &per_block[1..]).unwrap();
                } else {
                    ip.push_sums(t.index, &per_block).unwrap();
                }
            }
            ip.finish(&paths, (0, 0), 1, &blocks).unwrap();
            assert!(!paths.ilen_prefix_spool().exists());
            (
                fs::read(paths.ilen_prefix_bin()).unwrap(),
                fs::read(paths.ilen_prefix_dir_bin()).unwrap(),
            )
        };
        let want = run(false, false);
        assert!(!want.0.is_empty());
        assert_eq!(run(true, false), want);
        assert_eq!(run(true, true), want);
    }

    /// One tile's `push_tile` arguments.
    type Sites = (u32, Vec<u32>, Vec<(u32, u32, u32)>, Vec<Vec<u32>>);

    fn sites(tile: u32, n_info: usize) -> Sites {
        const T: u32 = 1 << 16;
        let start = tile * T;
        let snp: Vec<u32> = (0..3000).map(|i| (i / 2 * 11) << 2 | (i % 2 * 2)).collect();
        let indel: Vec<(u32, u32, u32)> = (0..500)
            .map(|i| (start + i * 13, (i * 7919 + tile) % 301 * 2, 0))
            .collect();
        let n = snp.len() + indel.len();
        let info = (0..n_info)
            .map(|f| {
                (0..n)
                    .map(|r| tile * 100_000 + (r * 3 + f) as u32)
                    .collect()
            })
            .collect();
        (start, snp, indel, info)
    }

    /// Every file under `dir`, as (relative path, bytes).
    fn tree(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in fs::read_dir(&d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    let rel = p.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
                    out.push((rel, fs::read(&p).unwrap()));
                }
            }
        }
        out.sort();
        out
    }

    #[test]
    fn site_spool_writes_the_site_lists_and_info() {
        for (n_info, tiles) in [(0usize, vec![0u32, 2]), (2, vec![1, 2, 7]), (1, vec![])] {
            let names = &["AF", "DP"][..n_info];
            let callset = 1;
            // What the in-memory path writes.
            let want_dir = tempfile::tempdir().unwrap();
            let want = contig(want_dir.path());
            let mut cols: [(Vec<u32>, Vec<u32>); 2] = Default::default();
            let mut info = vec![[Vec::new(), Vec::new()]; n_info];
            for &t in &tiles {
                let (start, snp, indel, x) = sites(t, n_info);
                for &v in &snp {
                    cols[0].0.push(start + (v >> 2));
                    cols[0].1.push(v & 3);
                }
                for &(p, k, _) in &indel {
                    cols[1].0.push(p);
                    cols[1].1.push(k);
                }
                for (f, x) in x.iter().enumerate() {
                    info[f][0].extend_from_slice(&x[..snp.len()]);
                    info[f][1].extend_from_slice(&x[snp.len()..]);
                }
            }
            for (class, (pos, key)) in [Class::Snp, Class::Indel].into_iter().zip(&cols) {
                create_dir(&want.callset_class_dir(callset, class)).unwrap();
                write_sites_bin(&want, callset, class, &sitelist::encode(pos, key)).unwrap();
            }
            for (name, [s, i]) in names.iter().zip(&info) {
                create_dir(&want.callset_dir(callset).join("info")).unwrap();
                let rows: Vec<u32> = s.iter().chain(i).copied().collect();
                write_synced(&want.callset_info_bin(callset, name), &u32s_le(&rows)).unwrap();
            }

            let got_dir = tempfile::tempdir().unwrap();
            let got = contig(got_dir.path());
            // Leftovers of a crashed write: spools from a longer run, and a
            // cold list the new one replaces.
            let (start, snp, indel, x) = sites(9, n_info);
            let mut crashed = SiteSpool::create(&got, callset, n_info).unwrap();
            crashed.push_tile(start, &snp, &indel, &x).unwrap();
            drop(crashed);
            write_sites_zst(&got, callset, Class::Snp, b"stale").unwrap();

            let mut spool = SiteSpool::create(&got, callset, n_info).unwrap();
            for &t in &tiles {
                let (start, snp, indel, x) = sites(t, n_info);
                spool.push_tile(start, &snp, &indel, &x).unwrap();
            }
            spool.finish(&got, callset, names).unwrap();
            assert!(
                tree(got_dir.path()) == tree(want_dir.path()),
                "n_info {n_info}, tiles {tiles:?}: {:?} vs {:?}",
                tree(got_dir.path())
                    .iter()
                    .map(|f| &f.0)
                    .collect::<Vec<_>>(),
                tree(want_dir.path())
                    .iter()
                    .map(|f| &f.0)
                    .collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn site_spool_refuses_more_than_u32_rows() {
        let dir = tempfile::tempdir().unwrap();
        let paths = contig(dir.path());
        let mut spool = SiteSpool::create(&paths, 0, 0).unwrap();
        spool.classes[0].n_rows = u32::MAX as u64 - 1;
        spool.push_tile(0, &[0], &[], &[]).unwrap();
        let err = spool.push_tile(0, &[4], &[], &[]).unwrap_err();
        assert!(err.to_string().contains("u32 rows"), "{err}");
    }

    #[test]
    fn key_set_is_sorted_and_distinct() {
        let mut set = KeySet::default();
        let n = 300_000u32;
        for i in 0..n {
            set.insert(i.wrapping_mul(2654435761) % 100_003);
            set.insert(7);
        }
        assert!(set.keys.capacity() <= 4 * 100_003);
        assert_eq!(set.into_sorted(), (0..100_003).collect::<Vec<_>>());
    }

    /// Narrowing in pieces gives the bytes of narrowing in one go.
    #[test]
    fn narrow_info_equals_whole_file_encoding() {
        use StorageDtype::*;
        // Over two pieces, ending inside one.
        const N: usize = (1 << 19) + 12_345;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.bin");
        for dtype in [Bool, I8, U8, I16, U16, I32, U32, F16, F32] {
            for is_float in [false, true] {
                if is_float != matches!(dtype, F16 | F32) {
                    continue;
                }
                for default in [None, Some(0.0)] {
                    let rf = ResolvedField {
                        name: "x".into(),
                        category: FieldCategory::Info,
                        dtype,
                        default,
                    };
                    let staged: Vec<u32> = (0..N)
                        .map(|i| match (i % 97, is_float) {
                            (0, false) => i32::MIN as u32,
                            (0, true) => f32::NAN.to_bits(),
                            (_, false) => (i % 2) as u32 * (i % 100) as u32,
                            (_, true) => (i as f32 * 0.25).to_bits(),
                        })
                        .collect();
                    for n in [0, 1, N] {
                        fs::write(&path, u32s_le(&staged[..n])).unwrap();
                        let mut want = Vec::new();
                        for &bits in &staged[..n] {
                            encode_staged(&mut want, &rf, is_float, bits);
                        }
                        narrow_info(&path, &rf, is_float).unwrap();
                        assert!(
                            fs::read(&path).unwrap() == want,
                            "{dtype:?} {default:?} n {n}"
                        );
                        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
                    }
                }
            }
        }
    }
}
