//! SVAR3 writer: one callset into a store directory (spec §7, globals
//! decisions 1, 3, 8, 12; ruling R4).
//!
//! Per contig (at most `concurrent_contigs` live at once, each driven by its
//! own OS thread so no contig can be stolen into another's rayon wait):
//! `spawn_reader(track_missing = true)` →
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
//! (`meta.json` is the commit point, decision 3). [`convert`] does both.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;

use crossbeam_channel::bounded;
use rayon::prelude::*;

use crate::error::ConversionError;
use crate::field::{FieldCategory, FieldSpec};
use crate::field_finalize::{ScanStats, encode_staged, resolve_field};
use crate::logging::EventSink;
use crate::nrvk::LongAlleleTableWriter;
use crate::orchestrator::{ReaderCtx, SourceSpec, spawn_reader};

use super::chunk::{ChunkIn, Class, FormatIn, SiteIn, encode_chunk};
use super::layout::Paths3;
use super::meta::{BlockMeta, CallsetMeta, CommittedLens, Meta3, sync_dir};
use super::tile::{CallsetSites, Tile, Tiler};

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
}

/// What one contig's write produced.
struct ContigOut {
    committed: CommittedLens,
    dropped: u64,
    /// Per `WriteParams::fields` entry: stats over the stored values.
    stats: Vec<ScanStats>,
}

/// FORMAT layout every chunk of a callset shares.
struct FormatSpec {
    ploidy: u32,
    /// Per FORMAT field (in `fields` order): staged float?, dense fill bits.
    fields: Vec<(bool, u32)>,
}

impl FormatSpec {
    fn new(fields: &[FieldSpec], ploidy: u32) -> Self {
        let fields = fields
            .iter()
            .filter(|f| f.category == FieldCategory::Format)
            .map(|f| (f.stage_is_float(), staged_bits(f, f.missing_sentinel())))
            .collect();
        FormatSpec { ploidy, fields }
    }
}

/// `v` as the staged 4-byte element of `f` (i32 or f32 bits).
fn staged_bits(f: &FieldSpec, v: f64) -> u32 {
    if f.stage_is_float() {
        (v as f32).to_bits()
    } else {
        v as i32 as u32
    }
}

/// Indices into `fields` of the given category, in order.
fn field_idx(fields: &[FieldSpec], cat: FieldCategory) -> Vec<usize> {
    (0..fields.len())
        .filter(|&i| fields[i].category == cat)
        .collect()
}

fn io_err(context: impl Into<String>) -> impl FnOnce(io::Error) -> ConversionError {
    let context = context.into();
    move |source| ConversionError::Io { context, source }
}

fn create_dir(dir: &Path) -> Result<(), ConversionError> {
    fs::create_dir_all(dir).map_err(io_err(format!("create_dir_all {}", dir.display())))
}

/// Write `bytes` to `path` (truncating) and fsync it.
fn write_synced(path: &Path, bytes: &[u8]) -> Result<(), ConversionError> {
    let mut f = File::create(path).map_err(io_err(format!("create {}", path.display())))?;
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .map_err(io_err(format!("write {}", path.display())))
}

fn u32s_le(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u64s_le(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn file_len(path: &Path) -> Result<u64, ConversionError> {
    Ok(fs::metadata(path)
        .map_err(io_err(format!("stat {}", path.display())))?
        .len())
}

/// Encode block `[lo, hi)` of `tile`: every row with at least one carrier or
/// missing call in the block (spec §5.3). `None` when no row qualifies, i.e.
/// an empty chunk.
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
        if carriers.is_empty() && missing.is_empty() {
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
            cs_row: s.cs_row,
            cont_start: s.cont_start,
            del_len: s.del_len,
            carriers,
            missing,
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
        .map(|(&(is_float, fill), [s, i])| FormatIn {
            is_float,
            fill,
            values: s.into_iter().chain(i).collect(),
        })
        .collect();
    Some(encode_chunk(&ChunkIn {
        n_haps: hi - lo,
        ploidy: fmt.ploidy,
        snp,
        indel,
        format,
    }))
}

/// Appends one contig's chunks in (tile, block) order and accumulates the
/// block-major chunk index in memory (it is written once the contig ends,
/// since a block's rows must be contiguous).
struct ChunkWriter {
    out: BufWriter<File>,
    /// Bytes written to `chunks.bin` so far.
    end: u64,
    /// Per block, per tile: offset into `chunks.bin` and length (0 = empty).
    offsets: Vec<Vec<u64>>,
    lens: Vec<Vec<u32>>,
    /// Tiles recorded so far for every block (`0..next_tile`).
    next_tile: u32,
}

impl ChunkWriter {
    fn create(path: &Path, n_blocks: usize) -> Result<Self, ConversionError> {
        let f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(io_err(format!("create {}", path.display())))?;
        Ok(Self {
            out: BufWriter::with_capacity(1 << 20, f),
            end: 0,
            offsets: vec![Vec::new(); n_blocks],
            lens: vec![Vec::new(); n_blocks],
            next_tile: 0,
        })
    }

    fn push_empty(&mut self, b: usize) {
        self.offsets[b].push(self.end);
        self.lens[b].push(0);
    }

    /// Record `tile` (and empty rows for every skipped tile before it).
    fn write_tile(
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
        while self.next_tile < tile.index {
            for b in 0..blocks.len() {
                self.push_empty(b);
            }
            self.next_tile += 1;
        }
        let tile_start = u32::try_from(tile.index as u64 * tile_size as u64)
            .expect("tile start exceeds u32 positions");
        let encoded: Vec<Option<Vec<u8>>> = pool.install(|| {
            blocks
                .par_iter()
                .map(|&(lo, hi)| encode_block(tile, tile_start, lo, hi, fmt))
                .collect()
        });
        for (b, chunk) in encoded.into_iter().enumerate() {
            match chunk {
                None => self.push_empty(b),
                Some(bytes) => {
                    debug_assert_eq!(bytes.len() % 8, 0);
                    let len = u32::try_from(bytes.len()).map_err(|_| {
                        ConversionError::Input(format!(
                            "SVAR3 chunk for tile {} block {b} is {} bytes, over the u32 \
                             chunk_len limit; use a smaller tile_size or block_size",
                            tile.index,
                            bytes.len()
                        ))
                    })?;
                    self.out
                        .write_all(&bytes)
                        .map_err(io_err("write chunks.bin"))?;
                    self.offsets[b].push(self.end);
                    self.lens[b].push(len);
                    self.end += len as u64;
                }
            }
        }
        self.next_tile += 1;
        Ok(())
    }

    /// Flush + fsync `chunks.bin`, then write the index files.
    fn finish(self, paths: &Paths3) -> Result<(), ConversionError> {
        let ChunkWriter {
            out,
            offsets,
            lens,
            next_tile,
            ..
        } = self;
        let f = out
            .into_inner()
            .map_err(|e| io_err("flush chunks.bin")(e.into_error()))?;
        f.sync_all().map_err(io_err("fsync chunks.bin"))?;
        // One entry per block, even when the contig produced no tile (all
        // zeros then): every block of this callset covers the same tiles.
        let ntiles = vec![next_tile; offsets.len()];
        let flat_off: Vec<u64> = offsets.into_iter().flatten().collect();
        let flat_len: Vec<u32> = lens.into_iter().flatten().collect();
        write_synced(&paths.chunk_offset_bin(), &u64s_le(&flat_off))?;
        write_synced(&paths.chunk_len_bin(), &u32s_le(&flat_len))?;
        write_synced(&paths.block_ntiles_bin(), &u32s_le(&ntiles))
    }
}

/// Everything a contig's write needs besides its source.
struct ContigCtx<'a> {
    store: &'a Path,
    callset: usize,
    tile_size: u32,
    ploidy: usize,
    blocks: &'a [(u32, u32)],
    params: &'a WriteParams,
    encode_pool: &'a rayon::ThreadPool,
    sink: &'a EventSink,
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
    let paths = Paths3::new(cx.store, contig);
    create_dir(paths.contig_dir())?;
    create_dir(&paths.indel_dir())?;
    for class in [Class::Snp, Class::Indel] {
        create_dir(&paths.callset_class_dir(cx.callset, class))?;
    }
    let n_haps = (cx.params.samples.len() * cx.ploidy) as u32;

    let (tx_dense, rx_dense) = bounded::<crate::types::DenseChunk>(cx.params.dense_cap.max(1));
    let (tx_long, rx_long) = bounded::<Vec<u8>>(2);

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
            // The Tiler needs the per-record missing mask.
            track_missing: true,
        },
        tx_dense,
    );
    let long_writer = thread::Builder::new()
        .name(format!("lw3-{contig}"))
        .spawn({
            let out = paths.long_alleles_bin();
            let label = contig.to_string();
            move || crate::writer::run_long_allele_writer(rx_long, &out, &label)
        })
        .expect("spawn long allele writer");

    // The Tiler owns the LUT bank (and so `tx_long`): it is dropped when this
    // closure returns, on success or error, which ends the LUT writer.
    let fields = &cx.params.fields;
    let info_idx = field_idx(fields, FieldCategory::Info);
    let fmt_idx = field_idx(fields, FieldCategory::Format);
    let fmt = FormatSpec::new(fields, cx.ploidy as u32);
    let mut stats = vec![ScanStats::empty(); fields.len()];
    let consumed = (|| -> Result<(CallsetSites, Vec<u64>, u64), ConversionError> {
        let bank = LongAlleleTableWriter::new(tx_long, cx.params.long_allele_capacity);
        let mut tiler =
            Tiler::new(cx.tile_size, n_haps, bank).with_fields(info_idx.len(), fmt_idx.len());
        let mut cw = ChunkWriter::create(&paths.chunks_bin(), cx.blocks.len())?;
        let mut atoms = 0u64;
        let mut write = |tile: &Tile, cw: &mut ChunkWriter| {
            observe_format(tile, fields, &fmt_idx, &mut stats);
            cw.write_tile(tile, cx.tile_size, cx.blocks, &fmt, cx.encode_pool)
        };
        for chunk in rx_dense.iter() {
            atoms += chunk.pos.len() as u64;
            for tile in tiler.push(&chunk) {
                write(&tile, &mut cw)?;
            }
            cx.sink.tick(contig, chunk.pos.len() as u64);
        }
        let (tiles, sites, lut_offsets) = tiler.finish();
        for tile in &tiles {
            write(tile, &mut cw)?;
        }
        cw.finish(&paths)?;
        Ok((sites, lut_offsets, atoms))
    })();
    // Unblock the reader if we stopped early (its send then fails).
    drop(rx_dense);
    let reader_res = reader.join();
    let long_res = long_writer.join();

    let (sites, lut_offsets, atoms) = consumed?;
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
    let lut = paths.long_alleles_bin();
    File::open(&lut)
        .and_then(|f| f.sync_all())
        .map_err(io_err(format!("fsync {}", lut.display())))?;
    write_synced(&paths.long_allele_offsets_bin(), &u64s_le(&lut_offsets))?;

    // Callset site list (decision 12). Written once per callset, so not in
    // `committed`.
    let CallsetSites {
        snp_pos,
        snp_key,
        indel_pos,
        indel_key,
        snp_info,
        indel_info,
    } = sites;
    // INFO, staged (4 bytes per row); narrowed in `write_callset` once every
    // contig's stats are in.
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
    write_synced(
        &paths.callset_pos_bin(cx.callset, Class::Snp),
        &u32s_le(&snp_pos),
    )?;
    write_synced(
        &paths.callset_key_bin(cx.callset, Class::Snp),
        &u32s_le(&snp_key),
    )?;
    write_synced(
        &paths.callset_pos_bin(cx.callset, Class::Indel),
        &u32s_le(&indel_pos),
    )?;
    write_synced(
        &paths.callset_key_bin(cx.callset, Class::Indel),
        &u32s_le(&indel_key),
    )?;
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

    let committed = CommittedLens {
        chunks: file_len(&paths.chunks_bin())?,
        chunk_offset: file_len(&paths.chunk_offset_bin())?,
        chunk_len: file_len(&paths.chunk_len_bin())?,
        block_ntiles: file_len(&paths.block_ntiles_bin())?,
        ilen_prefix: None,
        long_alleles: file_len(&lut)?,
        long_allele_offsets: file_len(&paths.long_allele_offsets_bin())?,
    };
    cx.sink.flush(contig);
    cx.sink.contig_done(
        contig,
        atoms,
        dropped + ref_excluded,
        started.elapsed().as_millis() as u64,
    );
    Ok(ContigOut {
        committed,
        dropped,
        stats,
    })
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

/// Resolve every field's dtype from the merged per-contig `stats`, then
/// rewrite each contig's staged INFO files to it.
fn finalize_fields3(
    store: &Path,
    callset: usize,
    contigs: &[String],
    fields: &[FieldSpec],
    stats: &[ScanStats],
) -> Result<Vec<crate::field_finalize::ResolvedField>, ConversionError> {
    let resolved = fields
        .iter()
        .zip(stats)
        .map(|(f, st)| resolve_field(f, st))
        .collect::<Result<Vec<_>, _>>()?;
    for contig in contigs {
        let paths = Paths3::new(store, contig);
        for (f, r) in fields.iter().zip(&resolved) {
            if f.category != FieldCategory::Info {
                continue;
            }
            let path = paths.callset_info_bin(callset, &f.name);
            let staged = fs::read(&path).map_err(io_err(format!("read {}", path.display())))?;
            let mut out = Vec::with_capacity(staged.len());
            for b in staged.chunks_exact(4) {
                let bits = u32::from_le_bytes(b.try_into().unwrap());
                encode_staged(&mut out, r, f.stage_is_float(), bits);
            }
            write_synced(&path, &out)?;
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
/// Appending to a store that already has a callset is Task 12 and is refused.
pub fn write_callset(
    sources: Vec<(String, SourceSpec)>,
    store: &Path,
    meta: &mut Meta3,
    params: WriteParams,
    sink: &EventSink,
) -> Result<u64, ConversionError> {
    if !meta.callsets.is_empty() {
        return Err(ConversionError::Input(
            "appending a callset to an existing SVAR3 store is not supported yet".into(),
        ));
    }
    if params.samples.is_empty() {
        return Err(ConversionError::Input(
            "an SVAR3 callset needs at least one sample".into(),
        ));
    }
    let ploidy = meta.ploidy as usize;
    let block_size = meta.block_size;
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
    create_dir(store)?;
    if let Some(parent) = store.parent().filter(|p| !p.as_os_str().is_empty()) {
        sync_dir(parent).map_err(io_err(format!("fsync dir {}", parent.display())))?;
    }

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
        params: &params,
        encode_pool: &encode_pool,
        sink,
        #[cfg(test)]
        live: probe.as_deref(),
    };
    let results = run_contigs(sources, params.concurrent_contigs, &cx);

    let mut dropped = 0u64;
    let mut outs = Vec::with_capacity(results.len());
    let mut stats = vec![ScanStats::empty(); params.fields.len()];
    for r in results {
        let out = r?;
        dropped += out.dropped;
        for (a, b) in stats.iter_mut().zip(&out.stats) {
            a.merge(*b);
        }
        outs.push(out);
    }
    let resolved = finalize_fields3(store, callset, &contigs, &params.fields, &stats)?;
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
    }
    Ok(dropped)
}

/// Write every contig, at most `concurrent` at a time, and return the results
/// in input order.
///
/// Contigs run on plain OS threads pulling from a shared queue, not on a
/// rayon pool: a rayon worker blocked in `encode_pool.install` steals from
/// its own pool, so a contig pool would start extra contigs mid-tile and
/// break both the `concurrent_contigs` and the memory bound.
fn run_contigs(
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

/// [`write_callset`], then commit `meta.json`. Nothing is committed unless
/// every contig succeeded.
pub fn convert(
    sources: Vec<(String, SourceSpec)>,
    store: &Path,
    meta: &mut Meta3,
    params: WriteParams,
    sink: &EventSink,
) -> Result<u64, ConversionError> {
    convert_with_commit(sources, store, meta, params, sink, Meta3::commit)
}

/// [`convert`] with the commit step injectable (tests inject a failure).
fn convert_with_commit(
    sources: Vec<(String, SourceSpec)>,
    store: &Path,
    meta: &mut Meta3,
    params: WriteParams,
    sink: &EventSink,
    commit: impl FnOnce(&Meta3, &Path) -> io::Result<()>,
) -> Result<u64, ConversionError> {
    let dropped = write_callset(sources, store, meta, params, sink)?;
    commit(meta, store).map_err(io_err(format!(
        "commit {}",
        super::layout::meta_json(store).display()
    )))?;
    Ok(dropped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::svar3::chunk::{CallKind, ChunkView};
    use crate::svar3::meta::Missingness;
    use rust_htslib::bcf::record::GenotypeAllele;
    use rust_htslib::bcf::{Format, Header, Writer};
    use std::collections::BTreeSet;

    /// (0-based pos, REF, ALT, per-hap allele: 1 alt, 0 ref, -1 missing).
    type Rec<'a> = (i64, &'a [u8], &'a [u8], Vec<i32>);

    fn build_bcf(path: &Path, chrom: &str, samples: &[&str], recs: &[Rec]) {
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
            regions: Vec::new(),
            overlap: crate::svar2_view::OverlapMode::Pos,
        }
    }

    fn params(samples: &[&str]) -> WriteParams {
        WriteParams {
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

    fn read_u32s(p: &Path) -> Vec<u32> {
        fs::read(p)
            .unwrap()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn read_u64s(p: &Path) -> Vec<u64> {
        fs::read(p)
            .unwrap()
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect()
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
                        });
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
            read_u32s(&p.callset_pos_bin(0, Class::Snp)),
            vec![10, 15, 260, 530]
        );
        assert_eq!(read_u32s(&p.callset_pos_bin(0, Class::Indel)), vec![250]);
        assert_eq!(read_u32s(&p.callset_key_bin(0, Class::Indel)).len(), 1);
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
        assert!(read_u32s(&p.callset_pos_bin(0, Class::Snp)).is_empty());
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
}
