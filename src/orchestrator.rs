// src/orchestrator.rs
use crossbeam_channel::bounded;
use std::fs;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use crate::enum_map::EnumKey;
use crate::error::ConversionError;
use crate::nrvk::LongAlleleTableWriter;
use crate::streams::{REGISTRY, StreamMap};
use crate::{executor, merge, monitor, writer};

/*
ARCHITECTURE & TENSOR LAYOUT LIFECYCLE

This pipeline converts sequential VCF rows into Sample-Major Sparse Tensors via a 3-Stage
parallel memory architecture.

1. Stage 1: Reader -> DenseChunk
    - Layout: (V, S, P) -> (Variants, Samples, Ploidy)
    - The VCF is read horizontally row-by-row. Data is packed into a dense 3D boolean grid.

2. Stage 2: RVK/Executor -> SparseChunk
    - Layout: (S, P, ~V) -> (Samples, Ploidy, sparse Variants)
    - The dense grid is transposed and compressed. For each sample/ploidy, we only store
     the variants (~V) that are actually mutated.
    * NOTE: Rearranging (v, s, p) -> (s, p, ~v) in these tiny temporary chunks does not
     offer an obvious IO benefit during the final merge. However, we do it here because
     it provides a massive CPU cache-locality advantage during the SIMD encoding phase,
     and it allows the Phase 3 Tile-Merger to confidently copy continuous blocks of memory
     using `copy_from_slice` rather than picking single scattered elements.

3. Stage 3: Merge Phase -> Final Tensors
    - Layout: (S, P, ~V) -> Monolithic 1D Array
    - N-many temporary SparseChunks are interleaved. All Chunk 0 -> Chunk N data for
     Sample 0 is stitched together in RAM, then Sample 1, etc., achieving the final
     read-optimized layout for the PyTorch dataloader.

*/

/// Over-decompose VCF work units beyond the worker count so the work-stealing
/// collector (`shard_exec::run`) can absorb density skew across the contig --
/// more shards than workers means an idle worker always has something to
/// steal. 4 is a starting value to be tuned from benchmark imbalance data.
///
/// VCF-only: PGEN sizes its units by bytes (`pgen_shard::plan_pgen_units_by_bytes`)
/// and reads `overshard` from the tuning, not this constant.
pub(crate) const OVERSHARD_FACTOR: usize = 4;

/// Which backend a contig's records come from. Everything downstream of
/// `ChunkAssembler` is identical for both.
pub enum SourceSpec {
    Vcf {
        vcf_path: String,
        htslib_threads: usize,
        /// Independent indexed shard readers for this contig. These replace
        /// the monolithic reader's HTSlib pool on the sharded path.
        reader_workers: usize,
        /// Fallback over-decomposition factor, used ONLY when
        /// `contig_records` is `None`. Resolved in `lib.rs` so the
        /// `pipeline config` log prints the effective value.
        overshard: usize,
        /// EXACT record count for this contig, or `None` when only the
        /// header-length fallback tier was available. See
        /// `shard::plan_unit_count` -- the fallback tier's values are base
        /// pairs, not records, and must never be passed as records.
        contig_records: Option<u64>,
        /// Byte ceiling on `shard_exec`'s reorder backlog for this contig.
        pending_budget_bytes: u64,
        /// Target records per work unit (`budget::sized_backlog`), or 0 for
        /// the legacy `UNITS_TARGET_CHUNKS`-chunk sizing. The backlog above
        /// was sized to hold `reader_workers` units of this many records.
        unit_records: u64,
        regions: Vec<(u32, u32)>,
        overlap: crate::svar2_view::OverlapMode,
    },
    Pgen {
        pgen_path: String,
        pvar_path: String,
        var_start: usize,
        var_end: usize,
        /// The memory-mapped `.pgen`, shared by every contig (and shard) of the run.
        file: Arc<pgen_codec::reader::PgenFile>,
        /// One file per dosage `FieldSpec`, in field order -- empty when no dosage
        /// fields were requested. Identical paths share one `Arc`.
        dosage_files: Vec<Arc<pgen_codec::reader::PgenFile>>,
        /// Paths of `dosage_files` (error context; permuted together with them).
        dosage_paths: Vec<String>,
        regions: Vec<(u32, u32)>,
        overlap: crate::svar2_view::OverlapMode,
        /// Output sample `o` is file sample `samples[o]`. One cohort-wide selection,
        /// not per-contig.
        samples: Arc<pgen_codec::reader::SampleMap>,
        /// Concurrent shard decoders for this contig (planner-resolved).
        reader_workers: usize,
        /// Work units per reader when no `unit_records` target applies.
        overshard: usize,
        /// Byte ceiling on `shard_exec`'s reorder backlog for this contig.
        pending_budget_bytes: u64,
        /// Target records per work unit (`budget::sized_backlog`), or 0 for the
        /// legacy `UNITS_TARGET_CHUNKS`-chunk sizing.
        unit_records: u64,
    },
    /// `SparseVar2.from_vcf_list`: N single-sample VCFs with possibly disjoint
    /// site lists, k-way merged into ONE record stream (`VcfListRecordSource`).
    /// `vcf_paths[i]` is parallel to `process_chromosome`'s `samples` slice --
    /// column `i`'s sample is `samples[i]`, read from `vcf_paths[i]`.
    VcfList {
        vcf_paths: Vec<String>,
        /// Small per-file HTSlib decompression thread count (e.g. `1`) -- N
        /// files are open concurrently per contig, unlike the single-file
        /// `Vcf` variant.
        htslib_threads: usize,
        regions: Vec<(u32, u32)>,
        overlap: crate::svar2_view::OverlapMode,
        /// `members[i]` is `false` when `vcf_paths[i]` has no records on THIS
        /// contig (Python's per-file cyvcf2 probe). Non-members are never opened
        /// -- their column is hom-ref filled. This is per-contig, so a fresh
        /// `Vec` is built for each `process_chromosome` call (see
        /// `run_vcf_list`). See `VcfListRecordSource::new`.
        members: Vec<bool>,
    },
    Svar1 {
        svar1_dir: String,
        contig_start: usize,
        n_local: usize,
        pos: Vec<u32>,
        ref_bytes: Vec<u8>,
        ref_offsets: Vec<i64>,
        alt_bytes: Vec<u8>,
        alt_offsets: Vec<i64>,
        format_fields: Vec<crate::field::FieldSpec>,
        format_src_dtypes: Vec<String>,
        regions: Vec<(u32, u32)>,
        overlap: crate::svar2_view::OverlapMode,
        /// Original SVAR1 sample indices, in OUTPUT/caller order -- same
        /// permutation for every contig, one cohort-wide sample selection, not
        /// per-contig. See `Svar1RecordSource::new`'s bucket remap.
        sample_idx: Vec<usize>,
    },
    /// A finished SVAR2 store's contig, re-emitted atom by atom
    /// (`Svar2RecordSource`) for `SparseVar3.from_svar2`. SVAR2 has no
    /// missingness: run with `track_missing = false`.
    Svar2 {
        store: String,
        /// The store's sample count (its `meta.json` `samples`).
        n_samples: usize,
        /// Original sample index per output sample, in output order.
        sample_idx: Vec<usize>,
        /// Sorted, non-overlapping `[start, end)`; a record is kept iff its
        /// position lies in one. Empty = the whole contig.
        regions: Vec<(u32, u32)>,
    },
}

/// Wraps `VcfListRecordSource`, mirroring its running `dropped_out_of_scope()`
/// count into a shared cell on every call. Needed because ownership of the
/// concrete source moves into `Box<dyn RecordSource + Send>` for
/// `ChunkAssembler`, so it's otherwise unreachable after construction --
/// unlike `ChunkAssembler` itself (which re-atomizes the already-atomic merged
/// stream and reports 0 additional drops), the REAL out-of-scope drops for
/// this source happen inside the per-file atomization stage during the merge,
/// so that count must be surfaced too.
struct VcfListDroppedProxy {
    inner: crate::vcf_list_reader::VcfListRecordSource,
    dropped_out: Arc<AtomicU64>,
    ref_excluded_out: Arc<AtomicU64>,
}

impl crate::record_source::RecordSource for VcfListDroppedProxy {
    fn phase_flags(&self) -> crate::record_source::PhaseFlags {
        self.inner.phase_flags()
    }

    fn next_record(&mut self) -> Result<Option<crate::record_source::RawRecord>, ConversionError> {
        let rec = self.inner.next_record()?;
        // `dropped_out_of_scope()` sums over every `FileCursor` (O(N) in the
        // file count) -- reading it on EVERY merged record made this an
        // O(N * records) scan on the pipeline's hot path (e.g. N=1000 files
        // and 5M merged records ⇒ 5e9 strided loads). The count only needs
        // to be correct by the time the caller (`process_chromosome`'s
        // reader thread) reads `vcf_list_dropped` after its `while let
        // Some(dense_chunk) = reader.read_next_chunk(...)` loop exits --
        // which happens only once the underlying source (and therefore this
        // proxy) has returned `None` at least once. So it's enough to
        // refresh the stored total on that one EOF transition instead of
        // every record.
        if rec.is_none() {
            self.dropped_out
                .store(self.inner.dropped_out_of_scope(), Ordering::Relaxed);
            self.ref_excluded_out
                .store(self.inner.ref_excluded(), Ordering::Relaxed);
        }
        Ok(rec)
    }
}

/// Emit the per-contig `check_ref=x` exclusion summary (nothing when none were
/// excluded). Shared by the single-reader and sub-contig-sharded paths so both
/// report the same line; the sharded path sums the count across shards first.
fn report_ref_excluded(chrom: &str, ref_excluded: u64) {
    if ref_excluded > 0 {
        tracing::info!(
            chrom = %chrom,
            excluded = ref_excluded,
            "check_ref=x: excluded records whose REF disagreed with the reference FASTA"
        );
    }
}

use crate::monitor::rss_mark;

/// Return this contig's freed arena heaps to the OS.
///
/// glibc keeps freed per-contig heaps mapped, so RSS ratchets across a
/// multi-contig cohort even though every contig drops its whole working set
/// (issue #120). Call at each contig boundary, right after that working set is
/// gone. Measured on the VCF path (#130): peak-RSS exponent N^1.162 -> N^0.901
/// and the ratchet 4.66x -> 1.00x, on contigs with millions of variants.
///
/// The PGEN call site is the same hygiene, but its win is *not* separately
/// measured: on the only PGEN probe available (synthetic, 1,000 variants per
/// contig) the effect is inside run-to-run noise, because per-contig arenas that
/// small leave little to reclaim. Do not cite a PGEN number here without one.
///
/// This is also *not* a lever on `from_pgen`'s per-sample RAM scaling (~8 KB per
/// sample per concurrently processed contig) -- that survives the trim.
///
/// Cheap on the serial `run_vcf_list` loop; on the PGEN path several contigs
/// finish concurrently and each caller takes the arena locks, so this trades a
/// little lock traffic (once per contig, not per allocation) for the ratchet.
///
/// `malloc_trim` is a glibc extension -- absent under musl (Alpine source
/// builds) and on non-Linux, where this compiles away to nothing.
#[inline]
pub(crate) fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: malloc_trim takes no ownership and only releases free memory that
    // the allocator is already holding; it cannot invalidate any live pointer.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Emit the per-contig left-alignment summary (nothing when no atoms moved).
/// Shared by the single-reader and sub-contig-sharded paths, mirroring
/// `report_ref_excluded` above.
fn report_normalized(chrom: &str, normalized_total: u64) {
    if normalized_total > 0 {
        tracing::info!(chrom = %chrom, normalized = normalized_total, "left-aligned indels");
    }
}

fn with_vcf_shard_context(
    err: ConversionError,
    chrom: &str,
    shard: crate::vcf_reader::VcfShard,
) -> ConversionError {
    let label = format!(
        "VCF shard {chrom} ordinal {} ownership [{}, {}) fetch [{}, {})",
        shard.ordinal, shard.own_start, shard.own_end, shard.fetch_start, shard.fetch_end
    );
    match err {
        ConversionError::Input(msg) => ConversionError::Input(format!("{label} failed: {msg}")),
        ConversionError::ContigNotInHeader { chrom: missing } => ConversionError::Input(format!(
            "{label} failed: Chromosome '{missing}' not found in VCF header"
        )),
        ConversionError::Io { context, source } => ConversionError::Io {
            context: format!("{label} failed while {context}"),
            source,
        },
        ConversionError::MissingFile { path } => ConversionError::MissingFile {
            path: format!("{path} ({label})"),
        },
        ConversionError::WorkerPanicked { thread } => ConversionError::WorkerPanicked {
            thread: format!("{thread} ({label})"),
        },
        ConversionError::Npy { path, source } => ConversionError::Npy {
            path: format!("{path} ({label})"),
            source,
        },
        ConversionError::ReadNpy { path, source } => ConversionError::ReadNpy {
            path: format!("{path} ({label})"),
            source,
        },
    }
}

/// Generic PGEN-shard error decorator, mirroring `with_vcf_shard_context`'s
/// per-arm structure. PGEN has no VCF-style header/error strings to special-
/// case, so every arm gets the same shard-region label prefix. `unit.own_*`
/// are 0-based reference *positions* (ownership is position-based -- see
/// `chunk_assembler::ChunkAssembler::with_reference`); `unit.fetch_*` are
/// absolute `.pvar`/`.pgen` variant indices.
fn with_pgen_shard_context(
    err: ConversionError,
    chrom: &str,
    unit: &crate::shard::WorkUnit,
) -> ConversionError {
    let label = format!(
        "PGEN shard {chrom} ordinal {} owned pos [{}, {}) fetch var [{}, {})",
        unit.ordinal, unit.own_start, unit.own_end, unit.fetch_start, unit.fetch_end
    );
    match err {
        ConversionError::Input(msg) => ConversionError::Input(format!("{label} failed: {msg}")),
        ConversionError::ContigNotInHeader { chrom: missing } => {
            ConversionError::Input(format!("{label} failed: Chromosome '{missing}' not found"))
        }
        ConversionError::Io { context, source } => ConversionError::Io {
            context: format!("{label} failed while {context}"),
            source,
        },
        ConversionError::MissingFile { path } => ConversionError::MissingFile {
            path: format!("{path} ({label})"),
        },
        ConversionError::WorkerPanicked { thread } => ConversionError::WorkerPanicked {
            thread: format!("{thread} ({label})"),
        },
        ConversionError::Npy { path, source } => ConversionError::Npy {
            path: format!("{path} ({label})"),
            source,
        },
        ConversionError::ReadNpy { path, source } => ConversionError::ReadNpy {
            path: format!("{path} ({label})"),
            source,
        },
    }
}

/// Capacity of the `DenseChunk` channel between `process_chromosome`'s reader
/// and executor threads (used at its `bounded::<DenseChunk>(..)` call
/// below). Shared infrastructure across every `SourceSpec`, but exported to
/// Python (`_core.VCF_LIST_DENSE_CHANNEL_CAP`, `src/lib.rs`'s `#[pymodule]`)
/// specifically for `from_vcf_list`'s `max_mem` -> `chunk_size` derivation:
/// only the `VcfList` branch has exactly one reader thread and one executor
/// thread, so `VCF_LIST_DENSE_CHANNEL_CAP + 2` (this capacity, plus one
/// chunk each of those two threads may hold outside the channel) is a tight
/// upper bound on `DenseChunk`s resident in memory for that branch. (Other
/// branches -- e.g. sharded `Vcf`, with multiple shard-reader threads
/// feeding the same channel -- have a different, larger bound; the sharded
/// path's memory planning uses the separately-fitted RAM law in
/// `src/budget.rs` instead.) Retuning this capacity changes that Python
/// derivation automatically -- it is read live from this constant, not
/// duplicated.
pub const VCF_LIST_DENSE_CHANNEL_CAP: usize = 6;

/// Everything the reader thread needs besides the source and the output
/// channel, owned so it can be sent into the thread. Built by
/// `process_chromosome` (and, later, the SVAR3 writer).
pub(crate) struct ReaderCtx {
    pub fasta: Option<String>,
    pub chrom: String,
    pub samples: Vec<String>,
    pub chunk_size: usize,
    pub ploidy: usize,
    pub skip_out_of_scope: bool,
    pub check_ref: crate::normalize::CheckRef,
    pub processing_threads: usize,
    pub fields: Vec<crate::field::FieldSpec>,
    /// Registry of `shard-worker-*` OS TIDs; see `shard_exec::run`.
    pub shard_worker_tids: Arc<Mutex<Vec<i32>>>,
    /// Reorder-backlog high-water gauge; see `shard_exec::run`.
    pub pending_gauge: Arc<crate::monitor::PendingGauge>,
    /// Forwarded to every `ChunkAssembler` (per-record missing mask).
    pub track_missing: bool,
    /// How every `ChunkAssembler` of this contig carries presence: SVAR3 writers
    /// use `Sparse`, SVAR2 `Grid`.
    pub presence: crate::types::Presence,
    /// Every `ChunkAssembler` of this contig reports its source's phase flags
    /// here (SVAR3 `phasing`).
    pub phase: Arc<crate::record_source::PhaseTally>,
}

/// `(dropped_out_of_scope, ref_excluded, normalized_total)` so the caller can
/// feed `EventSink::contig_done`'s `excluded` arg (and the left-alignment
/// summary log) without a second cross-thread channel.
pub(crate) type ReaderTotals = (u64, u64, u64);

/// Spawn the reader thread (`read-{chrom}`): builds the record source for
/// `source` and streams `DenseChunk`s into `tx_dense`.
pub(crate) fn spawn_reader(
    source: SourceSpec,
    ctx: ReaderCtx,
    tx_dense: crossbeam_channel::Sender<crate::types::DenseChunk>,
) -> thread::JoinHandle<Result<ReaderTotals, ConversionError>> {
    thread::Builder::new()
        .name(format!("read-{}", ctx.chrom))
        .spawn({
            let ReaderCtx {
                fasta,
                chrom: chr,
                samples: s_owned,
                chunk_size,
                ploidy,
                skip_out_of_scope,
                check_ref,
                processing_threads,
                fields: fields_owned,
                shard_worker_tids,
                pending_gauge,
                track_missing,
                presence,
                phase,
            } = ctx;

            // Returns `(dropped_out_of_scope, ref_excluded, normalized_total)` so
            // the caller can feed `EventSink::contig_done`'s `excluded` arg (and
            // the left-alignment summary log) without a second cross-thread
            // channel.
            move || -> Result<(u64, u64, u64), ConversionError> {
                // passing the thread budget down to HTSLib
                let s_refs: Vec<&str> = s_owned.iter().map(|s| s.as_str()).collect();
                // Only populated (and only meaningful) for `SourceSpec::VcfList`;
                // stays 0 for the other variants.
                let vcf_list_dropped = Arc::new(AtomicU64::new(0));
                let vcf_list_ref_excluded = Arc::new(AtomicU64::new(0));
                let src: Box<dyn crate::record_source::RecordSource + Send> = match source {
                    SourceSpec::Vcf {
                        vcf_path,
                        htslib_threads,
                        reader_workers,
                        overshard,
                        contig_records,
                        pending_budget_bytes,
                        unit_records,
                        regions,
                        overlap,
                    } => {
                        // Sub-contig sharding tiles the coalesced regions into
                        // POS-ownership ranges and dedups every record by POS
                        // (`ChunkAssembler.owned_range`). That composes with the
                        // region filter ONLY when the overlap semantics ARE that
                        // POS partition -- i.e. `Pos` mode, which the whole-contig
                        // default also uses. Under `Record` (keeps `POS == q_end`,
                        // one base past every shard's half-open own-range) or
                        // `Variant` (keeps a deletion whose POS precedes the region
                        // but whose extent spans in -- a POS owned by no shard),
                        // POS-ownership would silently drop kept records, breaking
                        // byte-identity. Those two modes are only ever set with an
                        // explicit user region, so they take the single reader
                        // below, where `VcfRecordSource` applies the exact
                        // per-record predicate. For `Pos`, passing each shard's
                        // padded fetch window as the reader's `regions` with `Pos`
                        // reproduces the whole-contig split byte-for-byte
                        // (`query_window(Pos)` is identity; `keeps(Pos, ..)` is the
                        // half-open POS test the pre-region sharded reader used).
                        // `reader_workers` and `overshard` arrive already
                        // resolved by the planner so the `pipeline config`
                        // line in lib.rs prints what actually ran -- issue
                        // #169 proposal 4.
                        let shard_htslib = crate::budget::SHARDED_VCF_HTSLIB_THREADS_PER_READER;
                        // Two different `chunk_size`-shaped values meet right
                        // here, deliberately: `plan_unit_count` takes the RAW
                        // `chunk_size` -- the actual records-per-chunk this
                        // contig emits -- while `pending_budget_bytes` (used
                        // below, in `shard_exec::run`) was derived in `lib.rs`
                        // from `resident_chunk_size`, the largest-contig-
                        // narrowed value the RAM law was fitted against. Both
                        // are correct for what they size; do not "unify" them.
                        let shards = if overlap == crate::svar2_view::OverlapMode::Pos {
                            let n_units = crate::shard::plan_unit_count(
                                contig_records,
                                reader_workers,
                                chunk_size,
                                overshard,
                            )
                            .max(match contig_records {
                                Some(r) if unit_records > 0 => {
                                    usize::try_from(r.div_ceil(unit_records))
                                        .unwrap_or(crate::shard::MAX_UNITS_PER_CONTIG)
                                        .min(crate::shard::MAX_UNITS_PER_CONTIG)
                                }
                                _ => 0,
                            });
                            // Equal COMPRESSED bytes per unit (index virtual
                            // offsets), so one dense stretch cannot hold the
                            // head of the reorder frontier for the whole run;
                            // equal-bp is only the fallback for an index we
                            // cannot read.
                            match crate::vcf_byte_split::plan_byte_balanced_shards(
                                &vcf_path, &chr, &regions, n_units,
                            ) {
                                Ok(Some(shards)) => shards,
                                // Too small to balance (or an index we cannot
                                // read): the plain equal-bp plan.
                                other => {
                                    if let Err(e) = &other {
                                        tracing::warn!(
                                            chrom = %chr, error = %e,
                                            "byte-balanced unit plan unavailable; using equal-bp units"
                                        );
                                    }
                                    crate::vcf_reader::plan_vcf_shards(
                                        &regions,
                                        &chr,
                                        n_units,
                                        (chunk_size as u32).max(crate::shard::MIN_UNIT_SPAN_BP),
                                    )?
                                }
                            }
                        } else {
                            Vec::new()
                        };
                        if shards.len() > 1 {
                            let (ref_seq, has_reference) = match fasta.as_deref() {
                                Some(path) => (
                                    Arc::new(crate::vcf_reader::load_contig_seq(path, &chr)?),
                                    true,
                                ),
                                None => (Arc::new(Vec::new()), false),
                            };
                            let units: Vec<crate::shard::WorkUnit> = shards
                                .iter()
                                .map(|s| crate::shard::WorkUnit {
                                    own_start: s.own_start,
                                    own_end: s.own_end,
                                    fetch_start: s.fetch_start,
                                    fetch_end: s.fetch_end,
                                    ordinal: s.ordinal,
                                })
                                .collect();
                            // The frontier width and the backlog ceiling are
                            // the two terms that decided both wall time and
                            // peak RSS in issue #169; neither was observable.
                            tracing::debug!(
                                chrom = %chr,
                                reader_workers,
                                units = units.len(),
                                unit_records,
                                unit_starts = ?units.iter().map(|u| u.own_start).collect::<Vec<_>>(),
                                pending_budget_mb =
                                    pending_budget_bytes as f64 / 1e6,
                                "shard plan"
                            );
                            // Resolve the cohort's header-column indices ONCE for
                            // the whole contig. The closure below runs per shard
                            // and `units.len()` scales with `reader_workers`, so
                            // resolving inside it cost O(reader_workers × S) file
                            // opens + header parses. At S=500,000 that dominated
                            // everything: cpu_s regressed on shard count gave
                            // ~1,150s per shard with a statistically ZERO
                            // intercept, i.e. essentially all of phase-1 CPU was
                            // this resolution rather than record decoding, and
                            // adding readers made the conversion monotonically
                            // slower (1.67× at 11 workers) instead of faster.
                            let sample_indices =
                                crate::vcf_reader::VcfRecordSource::resolve_sample_indices(
                                    &vcf_path, &s_refs,
                                )?;
                            let totals = crate::shard_exec::run(
                                units,
                                reader_workers,
                                |unit| {
                                    let source =
                                        crate::vcf_reader::VcfRecordSource::with_sample_indices(
                                            &vcf_path,
                                            &chr,
                                            sample_indices.clone(),
                                            shard_htslib,
                                            ploidy,
                                            &fields_owned,
                                            // The shard's padded fetch window IS the
                                            // reader's region; `Pos` makes the fetch
                                            // unwidened and the per-record filter the
                                            // plain half-open POS test. `owned_range`
                                            // (below) does the cross-shard POS dedup.
                                            vec![(unit.fetch_start, unit.fetch_end)],
                                            crate::svar2_view::OverlapMode::Pos,
                                        )?;
                                    Ok(crate::chunk_assembler::ChunkAssembler::with_reference(
                                        Box::new(source),
                                        s_refs.len(),
                                        ploidy,
                                        &chr,
                                        Arc::clone(&ref_seq),
                                        has_reference,
                                        skip_out_of_scope,
                                        check_ref,
                                        &fields_owned,
                                        Some((unit.own_start, unit.own_end)),
                                        track_missing,
                                    )
                                    .with_phase_tally(Arc::clone(&phase))
                                    .with_presence(presence))
                                },
                                |e, unit| {
                                    with_vcf_shard_context(
                                        e,
                                        &chr,
                                        crate::vcf_reader::VcfShard::from(*unit),
                                    )
                                },
                                chunk_size,
                                &tx_dense,
                                &shard_worker_tids,
                                &pending_gauge,
                                pending_budget_bytes,
                                None,
                            )?;
                            report_ref_excluded(&chr, totals.ref_excluded);
                            report_normalized(&chr, totals.normalized_total);
                            return Ok((
                                totals.dropped_out_of_scope,
                                totals.ref_excluded,
                                totals.normalized_total,
                            ));
                        }
                        Box::new(crate::vcf_reader::VcfRecordSource::new(
                            &vcf_path,
                            &chr,
                            &s_refs,
                            htslib_threads,
                            ploidy,
                            &fields_owned,
                            regions,
                            overlap,
                        )?)
                    }
                    SourceSpec::Pgen {
                        pgen_path,
                        pvar_path,
                        var_start,
                        var_end,
                        file,
                        dosage_files,
                        dosage_paths,
                        regions,
                        overlap,
                        samples: sample_map,
                        reader_workers,
                        overshard,
                        pending_budget_bytes,
                        unit_records,
                    } => {
                        let src_paths: Vec<String> = std::iter::once(pgen_path.clone())
                            .chain(dosage_paths.iter().cloned())
                            .collect();
                        // Ownership is by POSITION (see ChunkAssembler::with_reference),
                        // but the split is by INDEX (plan_pgen_units_by_bytes) -- so read this
                        // contig's .pvar positions up front to translate index-range
                        // shards into contiguous, gap-free position ranges. Every
                        // variant (including co-located multiallelic groups sharing a
                        // position) is then owned by exactly one shard.
                        // The same pass indexes where each row starts, so shards open
                        // their reader at their own first row rather than re-scanning
                        // the file from the top.
                        // Units per contig as a function of its row count; shared by the
                        // pre-scan sharding estimate and the real plan below.
                        // A dosage run with a single reader (the planner's choice, see
                        // `budget::pgen_reader_request`) never shards: sharded units
                        // pack their dense O(N) records serially (no `pack` pool), so
                        // many small units cost more than they save. It takes the
                        // single-source path below, whose chunks pack on the rayon pool.
                        let single_dosage_reader = !dosage_paths.is_empty() && reader_workers <= 1;
                        let unit_count = |n: usize| -> usize {
                            if single_dosage_reader {
                                return 1;
                            }
                            crate::shard::plan_unit_count(
                                Some(n as u64),
                                reader_workers,
                                chunk_size,
                                overshard,
                            )
                            .max(if unit_records > 0 {
                                usize::try_from(
                                    ((n as u64).div_ceil(unit_records))
                                        .min(crate::shard::MAX_UNITS_PER_CONTIG as u64),
                                )
                                .unwrap_or(crate::shard::MAX_UNITS_PER_CONTIG)
                            } else {
                                0
                            })
                        };
                        // A `.pvar.zst` cannot seek, so only a contig that will be sharded
                        // pays for a decompressed copy (priced by the planner); an
                        // unsharded one streams like a single reader.
                        let rows_upper = var_end - var_start;
                        let will_shard = overlap == crate::svar2_view::OverlapMode::Pos
                            && rows_upper > 1
                            && unit_count(rows_upper) > 1;
                        let (pvar_contig, positions) = crate::pvar::PvarContig::scan(
                            &pvar_path, var_start, var_end, will_shard,
                        )?;
                        let pvar_contig = Arc::new(pvar_contig);
                        let n = positions.len();
                        // Intra-contig sharding is restricted to `Pos` overlap: like
                        // the VCF path, POS-ownership dedup only reproduces
                        // `Record`/`Variant` semantics for `Pos`. Those modes are only
                        // set with an explicit user region and take the single reader.
                        //
                        // Units are balanced by RECORD BYTES (a dense 2-bit record is
                        // ~N/4 bytes, a sparse one a handful), so a unit's decode cost
                        // is even and one dense stretch cannot stall the reorder
                        // frontier. Same unit count as the VCF path.
                        let punits = if overlap == crate::svar2_view::OverlapMode::Pos && n > 1 {
                            let n_units = unit_count(n);
                            if n_units > 1 {
                                // One `records` call per contig touches each 2^16 block
                                // once (it revalidates a block per call).
                                let mut recs = Vec::new();
                                let bad = |e: String| {
                                    crate::error::ConversionError::Input(format!(
                                        "{pgen_path}: cannot size records of variants \
                                         [{var_start}, {var_end}): {e}"
                                    ))
                                };
                                let lo = u32::try_from(var_start).map_err(|e| bad(e.to_string()))?;
                                let hi = u32::try_from(var_end).map_err(|e| bad(e.to_string()))?;
                                file.header()
                                    .records(lo, hi, &mut recs)
                                    .map_err(|e| bad(e.to_string()))?;
                                let record_bytes: Vec<u64> =
                                    recs.iter().map(|r| u64::from(r.len)).collect();
                                drop(recs);
                                let target_unit_bytes = if unit_records > 0 {
                                    let total: u64 = record_bytes.iter().sum();
                                    (total / n as u64).max(1).saturating_mul(unit_records)
                                } else {
                                    0
                                };
                                crate::pgen_shard::plan_pgen_units_by_bytes(
                                    &positions,
                                    &record_bytes,
                                    n_units,
                                    target_unit_bytes,
                                    crate::normalize::L_MAX,
                                )
                            } else {
                                Vec::new()
                            }
                        } else {
                            Vec::new()
                        };
                        tracing::debug!(
                            chrom = %chr,
                            reader_workers,
                            units = punits.len(),
                            unit_records,
                            pending_budget_mb = pending_budget_bytes as f64 / 1e6,
                            "pgen shard plan"
                        );
                        if punits.len() <= 1 {
                            // Single-source fallback: identical to today's behavior.
                            Box::new(crate::pgen_native::NativePgenRecordSource::new(
                                file,
                                dosage_files,
                                sample_map,
                                src_paths,
                                pvar_contig.reader_at(var_start)?,
                                var_start,
                                var_end,
                                regions,
                                overlap,
                            )?)
                        } else {
                            let (ref_seq, has_reference) = match fasta.as_deref() {
                                Some(path) => (
                                    Arc::new(crate::vcf_reader::load_contig_seq(path, &chr)?),
                                    true,
                                ),
                                None => (Arc::new(Vec::new()), false),
                            };
                            let units: Vec<crate::shard::WorkUnit> = punits
                                .iter()
                                .map(|u| {
                                    let own_start = if u.own_lo == 0 {
                                        0
                                    } else {
                                        positions[u.own_lo]
                                    };
                                    let own_end = if u.own_hi == n {
                                        u32::MAX
                                    } else {
                                        positions[u.own_hi]
                                    };
                                    crate::shard::WorkUnit {
                                        own_start,
                                        own_end,
                                        fetch_start: (var_start + u.fetch_lo) as u32,
                                        fetch_end: (var_start + u.fetch_hi) as u32,
                                        ordinal: u.ordinal,
                                    }
                                })
                                .collect();
                            // Dosage records are dense O(samples): one pool shared by all
                            // workers packs them, as the single-reader path's pool does.
                            let shard_pack_pool = if dosage_paths.is_empty() {
                                None
                            } else {
                                crate::budget::shared_pack_pool_threads(
                                    processing_threads,
                                    reader_workers,
                                )
                                .map(|threads| {
                                    rayon::ThreadPoolBuilder::new()
                                        .num_threads(threads)
                                        .thread_name(|i| format!("pack-{}", i))
                                        .build()
                                        .expect("build shard pack pool")
                                })
                            };
                            let totals = crate::shard_exec::run(
                                units,
                                reader_workers,
                                |unit| {
                                    let source = crate::pgen_native::NativePgenRecordSource::new(
                                        Arc::clone(&file),
                                        dosage_files.clone(),
                                        Arc::clone(&sample_map),
                                        src_paths.clone(),
                                        pvar_contig.reader_at(unit.fetch_start as usize)?,
                                        unit.fetch_start as usize,
                                        unit.fetch_end as usize,
                                        // Sharding is `Pos`-only, so each shard applies the
                                        // plain half-open POS filter over its own region
                                        // slice while `owned_range` dedups; cloned because
                                        // the closure runs once per shard.
                                        regions.clone(),
                                        overlap,
                                    )?;
                                    Ok(crate::chunk_assembler::ChunkAssembler::with_reference(
                                        Box::new(source),
                                        s_refs.len(),
                                        ploidy,
                                        &chr,
                                        Arc::clone(&ref_seq),
                                        has_reference,
                                        skip_out_of_scope,
                                        check_ref,
                                        &fields_owned,
                                        Some((unit.own_start, unit.own_end)),
                                        track_missing,
                                    )
                                    .with_phase_tally(Arc::clone(&phase))
                                    .with_presence(presence))
                                },
                                |e, unit| with_pgen_shard_context(e, &chr, unit),
                                chunk_size,
                                &tx_dense,
                                &shard_worker_tids,
                                &pending_gauge,
                                pending_budget_bytes,
                                shard_pack_pool.as_ref(),
                            )?;
                            report_ref_excluded(&chr, totals.ref_excluded);
                            report_normalized(&chr, totals.normalized_total);
                            return Ok((
                                totals.dropped_out_of_scope,
                                totals.ref_excluded,
                                totals.normalized_total,
                            ));
                        }
                    }
                    SourceSpec::VcfList {
                        vcf_paths,
                        htslib_threads,
                        regions,
                        overlap,
                        members,
                    } => {
                        let ref_seq_opt: Option<Vec<u8>> = match fasta.as_deref() {
                            Some(f) => Some(crate::vcf_reader::load_contig_seq(f, &chr)?),
                            None => None,
                        };
                        let vcf_list = crate::vcf_list_reader::VcfListRecordSource::new(
                            &vcf_paths,
                            &s_refs,
                            &chr,
                            ref_seq_opt.as_deref(),
                            ploidy,
                            htslib_threads,
                            skip_out_of_scope,
                            check_ref,
                            &fields_owned,
                            regions,
                            overlap,
                            &members,
                        )?;
                        Box::new(VcfListDroppedProxy {
                            inner: vcf_list,
                            dropped_out: Arc::clone(&vcf_list_dropped),
                            ref_excluded_out: Arc::clone(&vcf_list_ref_excluded),
                        })
                    }
                    SourceSpec::Svar1 {
                        svar1_dir,
                        contig_start,
                        n_local,
                        pos,
                        ref_bytes,
                        ref_offsets,
                        alt_bytes,
                        alt_offsets,
                        format_fields,
                        format_src_dtypes,
                        regions,
                        overlap,
                        sample_idx,
                    } => Box::new(crate::svar1_reader::Svar1RecordSource::new(
                        &svar1_dir,
                        contig_start,
                        n_local,
                        s_refs.len(),
                        ploidy,
                        pos,
                        ref_bytes,
                        ref_offsets,
                        alt_bytes,
                        alt_offsets,
                        &format_fields,
                        &format_src_dtypes,
                        regions,
                        overlap,
                        sample_idx,
                    )?),
                    SourceSpec::Svar2 {
                        store,
                        n_samples,
                        sample_idx,
                        regions,
                    } => Box::new(crate::svar2_record_source::Svar2RecordSource::new(
                        &store,
                        &chr,
                        n_samples,
                        ploidy,
                        &sample_idx,
                        &fields_owned,
                        regions,
                    )?),
                };

                // Dedicated rayon pool for reader-side CPU work: bounded per-record
                // normalization batches plus intra-chunk presence packing. The
                // sharded VCF branch above returns before this point because its
                // independent indexed readers consume the backend-specific
                // `reader_workers` budget directly; building both would
                // double-reserve cores.
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(processing_threads.max(1))
                    .thread_name(|i| format!("pack-{}", i))
                    .build()
                    .expect("build processing pool");

                let mut reader = crate::chunk_assembler::ChunkAssembler::new(
                    src,
                    s_refs.len(),
                    ploidy,
                    fasta.as_deref(),
                    &chr,
                    skip_out_of_scope,
                    check_ref,
                    &fields_owned,
                    track_missing,
                )?
                .with_phase_tally(phase)
                .with_presence(presence);
                let mut chunk_id = 0;
                rss_mark(&chr, "reader_ready");
                while let Some(dense_chunk) =
                    reader.read_next_chunk(chunk_size, chunk_id, Some(&pool))?
                {
                    tx_dense.send(dense_chunk).unwrap();
                    chunk_id += 1;
                }
                rss_mark(&chr, "reader_drained");
                let ref_excluded_total =
                    reader.ref_excluded() + vcf_list_ref_excluded.load(Ordering::Relaxed);
                report_ref_excluded(&chr, ref_excluded_total);
                report_normalized(&chr, reader.normalized_total());
                Ok((
                    reader.dropped_out_of_scope() + vcf_list_dropped.load(Ordering::Relaxed),
                    ref_excluded_total,
                    reader.normalized_total(),
                ))
            }
        })
        .expect("spawn reader")
}

//The rust pipeline (Per chromosome conversion from Dense to Sparse)
#[allow(clippy::too_many_arguments)]
pub fn process_chromosome(
    source: SourceSpec,
    fasta_path: Option<&str>,
    chrom: &str,
    base_out_dir: &str,
    samples: &[&str],
    chunk_size: usize,
    ploidy: usize,
    long_allele_capacity: usize,
    skip_out_of_scope: bool,
    check_ref: crate::normalize::CheckRef,
    processing_threads: usize,
    tuning: crate::tuning::ResolvedTuning,
    signatures: bool,
    fields: &[crate::field::FieldSpec],
    sink: &crate::logging::EventSink,
) -> Result<u64, ConversionError> {
    let contig_started = std::time::Instant::now();
    sink.contig_start(chrom, None); // streaming: total unknown
    rss_mark(chrom, "contig_enter");

    // Directory Formatting: svar2/{contig}/var_key/{snp,indel}
    let paths = crate::layout::ContigPaths::new(base_out_dir, chrom);

    // Stream dirs keyed by tag, built up front (no side effects — StreamMap::from_fn
    // can't propagate a Result out of its closure). Adding a new stream means
    // extending `streams::REGISTRY` only — nothing here needs to change.
    let stream_dirs: StreamMap<std::path::PathBuf> = StreamMap::from_fn(|tag| {
        let spec = &REGISTRY[tag.index()];
        std::path::Path::new(base_out_dir)
            .join(chrom)
            .join(spec.subdir)
    });
    // Actually create the directories in a separate loop, where `?` is available.
    for (_, dir) in stream_dirs.iter() {
        fs::create_dir_all(dir).map_err(|e| ConversionError::Io {
            context: format!("create_dir_all {:?}", dir),
            source: e,
        })?;
    }
    // Shared per-contig indel LUT dir (long alleles for var_key + dense indels).
    fs::create_dir_all(paths.shared_indel_dir()).map_err(|e| ConversionError::Io {
        context: format!("create_dir_all {:?}", paths.shared_indel_dir()),
        source: e,
    })?;

    // Dense per-class dirs, built up front the same way as `stream_dirs`.
    let dense_dirs: crate::dense::DenseMap<std::path::PathBuf> =
        crate::dense::DenseMap::from_fn(|c| {
            let spec = &crate::dense::DENSE_REGISTRY[c.index()];
            std::path::Path::new(base_out_dir)
                .join(chrom)
                .join(spec.subdir)
        });
    for spec in &crate::dense::DENSE_REGISTRY {
        let dir = dense_dirs.get(spec.class);
        fs::create_dir_all(dir).map_err(|e| ConversionError::Io {
            context: format!("create_dir_all {:?}", dir),
            source: e,
        })?;
    }

    // Channel capacities tuned for cohort-scale workloads.
    // - tx_dense=VCF_LIST_DENSE_CHANNEL_CAP: smooths HTSlib BGZF block-boundary
    //   jitter so the executor never starves on `rx_dense.recv()`. Each DenseChunk
    //   is ~chunk_size × S × P / 8 bytes. Exported to Python -- see the constant's
    //   doc comment above for why.
    // - tx_sparse=8: a SparseChunk IN FLIGHT is small -- its calls, plus one
    //   `sample_lengths` row per stream, so `2 x columns x 4 B` of the total.
    //   That is ~8.6 MB at 535,662 diploid samples, not the "hundreds of KB"
    //   this comment used to claim; a queue of 8 is still cheap, but the
    //   reassurance was about the wrong object. What did NOT survive cohort
    //   width was RETAINING those rows for the whole contig (#183) -- the
    //   writer now spills them to each stream's ledger.bin instead.
    // - tx_long=2: each buffer is up to long_allele_capacity bytes — keep small.
    let (tx_dense, rx_dense) = bounded::<crate::types::DenseChunk>(tuning.dense_cap);
    let (tx_sparse, rx_sparse) = bounded::<crate::types::SparseChunk>(8);
    let (tx_long, rx_long) = bounded::<Vec<u8>>(2);

    // Registry of `shard-worker-*` OS TIDs for THIS contig, populated by
    // `shard_exec::run` (sharded VCF/PGEN branches only) and read by the
    // monitor sampler below to de-lie its `read=0%` column -- see
    // `shard_exec::run`'s `worker_tids` doc comment for why a shared registry
    // is required instead of matching threads by `comm` name.
    let shard_worker_tids: Arc<Mutex<Vec<i32>>> = Arc::new(Mutex::new(Vec::new()));

    // Reorder-backlog high-water for THIS contig: written by
    // `shard_exec::run`'s collector, read by the sampler below. Stays zero on
    // the single-reader fallback path (nothing inserts into a `pending` map
    // there).
    let pending_gauge: Arc<crate::monitor::PendingGauge> =
        Arc::new(crate::monitor::PendingGauge::default());

    // Executor-pool TID registry; see `monitor::TidRegistry`.
    let exec_worker_tids: crate::monitor::TidRegistry = Arc::new(std::sync::Mutex::new(Vec::new()));

    // Periodic monitoring sampler. Owns Sender clones for read-only len()/capacity()
    // introspection. The clones drop when the sampler joins, allowing the executor's
    // rx_dense.recv() to see channel-close once the reader's Sender also drops.
    let stop_sampler = Arc::new(AtomicBool::new(false));
    let sampler_thread = monitor::spawn_sampler(
        chrom.to_string(),
        tx_dense.clone(),
        tx_sparse.clone(),
        tx_long.clone(),
        stop_sampler.clone(),
        monitor::PipelineProbes {
            shard_worker_tids: Arc::clone(&shard_worker_tids),
            exec_worker_tids: Arc::clone(&exec_worker_tids),
            pending_gauge: Arc::clone(&pending_gauge),
        },
        tuning.sample_interval as u64,
    );

    // Step 1 -> The Producer
    let reader_thread = spawn_reader(
        source,
        ReaderCtx {
            fasta: fasta_path.map(|s| s.to_string()),
            chrom: chrom.to_string(),
            samples: samples.iter().map(|&s| s.to_string()).collect(),
            chunk_size,
            ploidy,
            skip_out_of_scope,
            check_ref,
            processing_threads,
            fields: fields.to_vec(),
            shard_worker_tids: Arc::clone(&shard_worker_tids),
            pending_gauge: Arc::clone(&pending_gauge),
            track_missing: false,
            presence: crate::types::Presence::Grid,
            phase: Arc::default(),
        },
        tx_dense,
    );

    // Step 2 -> The Executor
    let fields_exec: Vec<crate::field::FieldSpec> = fields.to_vec();
    let executor_thread = thread::Builder::new()
        .name(format!("exec-{}", chrom))
        .spawn({
            let exec_sink = sink.clone();
            let exec_chrom = chrom.to_string();
            let exec_worker_tids = Arc::clone(&exec_worker_tids);
            move || {
                let bank = LongAlleleTableWriter::new(tx_long, long_allele_capacity);
                executor::run_compute_engine(
                    rx_dense,
                    tx_sparse,
                    bank,
                    executor::ExecutorParams {
                        sidecar_bits_enabled: signatures,
                        fields: &fields_exec,
                        chrom: &exec_chrom,
                        sink: &exec_sink,
                        exec_tids: &exec_worker_tids,
                    },
                )
            }
        })
        .expect("spawn executor");

    // Step 3a -> The chunk writer
    // StreamMap isn't Clone, so build a separate owned copy (PathBuf IS Clone)
    // for the writer thread to move into its closure; `stream_dirs` itself is
    // kept for the post-Phase-1 merge loop below.
    let dirs_for_writer = StreamMap::from_fn(|tag| stream_dirs.get(tag).clone());
    let dense_dirs_for_writer = crate::dense::DenseMap::from_fn(|c| dense_dirs.get(c).clone());
    let chunk_writer_thread = thread::Builder::new()
        .name(format!("cw-{}", chrom))
        .spawn(move || writer::run_io_writer(rx_sparse, dirs_for_writer, dense_dirs_for_writer))
        .expect("spawn chunk writer");

    // Step 3b -> The long allele chunk writer
    let long_allele_writer_thread = thread::Builder::new()
        .name(format!("lw-{}", chrom))
        .spawn({
            let out_path = paths.long_alleles_bin();
            let chrom_label = chrom.to_string();
            move || crate::writer::run_long_allele_writer(rx_long, &out_path, &chrom_label)
        })
        .expect("spawn long allele writer");

    // Shutdown must be leak-free even on the error path: a detached sampler keeps
    // its tx_* channel clones alive, which would block the executor/writers on
    // recv() forever. So finish the reader, tell the sampler to stop (dropping its
    // clones so the executor can see channel-close and drain), join EVERY thread,
    // and only then surface the first panic as a WorkerPanicked error.
    let reader_res = reader_thread.join();
    stop_sampler.store(true, Ordering::Relaxed);
    let sampler_res = sampler_thread.join();
    let executor_res = executor_thread.join();
    let chunk_writer_res = chunk_writer_thread.join();
    let long_allele_writer_res = long_allele_writer_thread.join();

    // `_normalized_total` (left-aligned atom count) is already reported via
    // `report_normalized` inside the reader thread closure above -- kept here
    // only so the tuple shape stays self-documenting at the call site.
    let (dropped, ref_excluded, _normalized_total) = match reader_res {
        Ok(r) => r?, // ConversionError propagates with its real message
        Err(_) => {
            return Err(ConversionError::WorkerPanicked {
                thread: format!("read-{}", chrom),
            });
        }
    };
    sampler_res.map_err(|_| ConversionError::WorkerPanicked {
        thread: format!("samp-{}", chrom),
    })?;
    let phase1 = executor_res.map_err(|_| ConversionError::WorkerPanicked {
        thread: format!("exec-{}", chrom),
    })?;
    let crate::executor::Phase1Output {
        num_chunks,
        dense_ledgers,
        long_allele_offsets,
        kept_total,
    } = phase1;
    // Reader + executor + writers have all joined here, so their working sets
    // are gone: this mark separates "the streaming pipeline" from "the merge
    // tail" for per-stage RSS attribution.
    rss_mark(chrom, "pipeline_joined");
    match chunk_writer_res {
        Ok(r) => r?,
        Err(_) => {
            return Err(ConversionError::WorkerPanicked {
                thread: format!("cw-{}", chrom),
            });
        }
    }
    match long_allele_writer_res {
        Ok(r) => r?,
        Err(_) => {
            return Err(ConversionError::WorkerPanicked {
                thread: format!("lw-{}", chrom),
            });
        }
    }

    tracing::debug!(chrom = %chrom, "Phase 1 complete; triggering in-memory merge");

    // Per-stage timing for the post-Phase-1 tail. The pipeline sampler stops
    // when Phase 1 does, so this span was previously invisible to every
    // benchmark -- yet it is a near-constant 3-5s that grows to HALF of wall
    // once the reader pool is widened. Emitted on the `genoray::monitor`
    // target so it survives a `genoray::monitor=trace` log filter, which drops
    // every other target.
    macro_rules! stage {
        ($label:expr, $body:expr) => {{
            let t = std::time::Instant::now();
            let rss_before = crate::monitor::rss_bytes();
            let out = $body;
            let rss_after = crate::monitor::rss_bytes();
            tracing::debug!(
                target: "genoray::monitor",
                chrom = %chrom, stage = $label, secs = t.elapsed().as_secs_f64(),
                // Values in the MESSAGE -- see `rss_mark` for why fields alone
                // are invisible through the Python logging bridge. Delta is
                // signed: a merge stage that frees more than it takes is
                // exactly as interesting as one that grows.
                "RSSSTAGE {} secs={:.3} rss_mb={} d_rss_mb={}",
                $label,
                t.elapsed().as_secs_f64(),
                rss_after / 1_000_000,
                (rss_after as i64 - rss_before as i64) / 1_000_000
            );
            out
        }};
    }

    // Long-allele offsets belong to the indel stream.
    let offsets_array = ndarray::Array1::from_vec(long_allele_offsets);
    ndarray_npy::write_npy(paths.long_allele_offsets(), &offsets_array).map_err(|source| {
        ConversionError::Npy {
            path: paths.long_allele_offsets().to_string_lossy().into_owned(),
            source,
        }
    })?;

    let merge_threads = tuning.merge_threads;

    for spec in &REGISTRY {
        let dir = stream_dirs.get(spec.tag).clone();

        // Open this stream's spilled ledger ONCE: every merge below reads the
        // same one, and deriving its per-column offsets means a full scan. The
        // view owns the file's lifetime, so it is dropped (and the file
        // deleted) only after the last merge for this stream.
        let ledger = merge::LedgerView::open(dir.as_path(), num_chunks, samples.len() * ploidy)?;

        // Var_key field values are staged 1:1 with calls, so they share the
        // ledger's column-major reordering with the pos/key streams merged
        // below. The two merges touch disjoint per-chunk files
        // (chunk_{c}_field*.bin vs chunk_{c}_pos/key.bin), so ordering between
        // them doesn't matter for correctness.
        let sub_label = spec.subdir.replace('/', "_");
        for (field_ix, field) in fields.iter().enumerate() {
            let dest_dir = std::path::Path::new(base_out_dir)
                .join(chrom)
                .join("fields")
                .join(field.category.as_str())
                .join(&field.name)
                .join(&sub_label);
            fs::create_dir_all(&dest_dir).map_err(|e| ConversionError::Io {
                context: format!("create_dir_all {:?}", dest_dir),
                source: e,
            })?;
            let dest_values_bin = dest_dir.join("values.bin");
            stage!(
                format!("merge_vk_field/{}/{}", spec.subdir, field.name),
                merge::merge_var_key_field_values(
                    dir.to_str().unwrap(),
                    num_chunks,
                    samples.len(),
                    ploidy,
                    &ledger,
                    field_ix,
                    4, // staged width (i32/f32); narrowed to final dtype at finalize (Task 9)
                    &dest_values_bin,
                    merge_threads,
                )
            )?;
        }

        stage!(
            format!("merge_mini_sc/{}", spec.subdir),
            merge::merge_mini_sc(
                spec.key_bytes,
                num_chunks,
                samples.len(),
                ploidy,
                dir.to_str().unwrap(),
                merge_threads,
                &ledger,
            )
        )?;
        ledger.remove();
        if let Some(hook) = spec.post_merge {
            stage!(format!("post_merge/{}", spec.subdir), hook(&dir))?;
        }
    }

    // Dense merge: one rectangular merge per dense class (no-op-safe when empty).
    let mut dense_ledgers = dense_ledgers; // make mutable to move rows out
    for spec in &crate::dense::DENSE_REGISTRY {
        let dir = std::path::Path::new(base_out_dir)
            .join(chrom)
            .join(spec.subdir);
        let ledger = std::mem::take(dense_ledgers.get_mut(spec.class));

        // Dense field values are staged 1:1 with dense variants under this
        // class, so they need only chunk-order concatenation (no ledger-driven
        // reordering). Merge every field FIRST (borrowing the ledger) — the
        // per-chunk field files (chunk_{c}_finfo{i}.bin / chunk_{c}_fformat{j}.bin)
        // are disjoint from the pos/key/geno files merge_dense_class consumes
        // right after, so ordering between the two doesn't matter for correctness.
        let sub_label = spec.subdir.replace('/', "_");
        let mut info_ix = 0usize;
        let mut format_ix = 0usize;
        for field in fields.iter() {
            let field_ix = match field.category {
                crate::field::FieldCategory::Info => {
                    let ix = info_ix;
                    info_ix += 1;
                    ix
                }
                crate::field::FieldCategory::Format => {
                    let ix = format_ix;
                    format_ix += 1;
                    ix
                }
            };
            let dest_dir = std::path::Path::new(base_out_dir)
                .join(chrom)
                .join("fields")
                .join(field.category.as_str())
                .join(&field.name)
                .join(&sub_label);
            fs::create_dir_all(&dest_dir).map_err(|e| ConversionError::Io {
                context: format!("create_dir_all {:?}", dest_dir),
                source: e,
            })?;
            let dest_values_bin = dest_dir.join("values.bin");
            stage!(
                format!("merge_dense_field/{}/{}", spec.subdir, field.name),
                crate::dense_merge::merge_dense_field_values(
                    dir.to_str().unwrap(),
                    num_chunks,
                    &ledger,
                    field.category,
                    field_ix,
                    &dest_values_bin,
                )
            )?;
        }

        stage!(
            format!("merge_dense_class/{}", spec.subdir),
            crate::dense_merge::merge_dense_class(
                crate::dense_merge::DenseMergeParams {
                    num_chunks,
                    num_samples: samples.len(),
                    ploidy,
                    key_bytes: spec.key_bytes,
                    pack_snp: spec.pack_snp,
                    output_dir: dir.to_str().unwrap(),
                    threads: processing_threads,
                },
                ledger,
            )
        )?;
    }

    // M5 post-pass: emit max-deletion-length artifacts for the overlap query.
    // A pure scan of the finished indel key streams — decoupled from the merge.
    let contig_dir = std::path::Path::new(base_out_dir).join(chrom);
    stage!(
        "write_max_del",
        crate::max_del::write_max_del(&contig_dir, samples.len(), ploidy)
    )?;

    // Optional M-signatures write-time annotation: classify SBS96/ID83 codes
    // and store the mutcat sidecar now, while we're already in the
    // conversion-gated write path. Requires a reference (checked in Python).
    if signatures && let Some(fasta) = fasta_path {
        let ref_seq = crate::vcf_reader::load_contig_seq(fasta, chrom)?;
        let reader = crate::query::ContigReader::open(base_out_dir, chrom, samples.len(), ploidy)
            .map_err(|e| ConversionError::Io {
            context: format!("open ContigReader for mutcat annotate {chrom}"),
            source: e,
        })?;
        crate::mutcat::annotate::annotate_contig(&reader, &paths, &ref_seq, None).map_err(|e| {
            ConversionError::Io {
                context: format!("annotate mutcat {chrom}"),
                source: e,
            }
        })?;
    }

    rss_mark(chrom, "contig_exit");
    tracing::info!(chrom = %chrom, "pipeline execution finished successfully");

    sink.flush(chrom);
    sink.contig_done(
        chrom,
        kept_total,
        ref_excluded + dropped,
        contig_started.elapsed().as_millis() as u64,
    );

    Ok(dropped)
}

/// How many contigs `run_vcf_list` converts concurrently. Currently always
/// `1` (see the MVP-concurrency note below) -- exported to Python
/// (`_core.VCF_LIST_CONCURRENT_CHROMS`, `src/lib.rs`'s `#[pymodule]`) so
/// `_svar2.py`'s `from_vcf_list` `max_mem` -> `chunk_size` derivation reads
/// this value instead of hardcoding it. **If cross-contig parallelism ever
/// ships, update this constant (or however it's computed) FIRST** -- the
/// Python-side derivation divides `max_mem` by
/// `VCF_LIST_CONCURRENT_CHROMS * (VCF_LIST_DENSE_CHANNEL_CAP + 2)`, so it
/// will silently under-estimate per-contig memory demand at biobank scale
/// otherwise.
pub const VCF_LIST_CONCURRENT_CHROMS: usize = 1;

/// `SparseVar2.from_vcf_list`: build ONE SVAR2 store from N single-sample VCFs
/// with possibly disjoint site lists. `vcf_paths[i]`'s sample is `samples[i]`.
///
/// MVP concurrency: contigs are processed SEQUENTIALLY (a plain loop, no rayon
/// pool) -- this bounds open file descriptors to roughly N (one per input
/// file) rather than N * concurrent_chroms. Cross-contig parallelism is
/// explicit future work (see `VCF_LIST_CONCURRENT_CHROMS`'s doc comment
/// above for what must be kept in sync when it lands). Mirrors
/// `run_conversion_pipeline` (`src/lib.rs`)'s hardware-budget derivation,
/// `parse_manifest`, `finalize_fields`, and `write_meta` tail, minus the
/// rayon dispatch.
///
/// Returns the total number of out-of-scope (symbolic/breakend) ALTs dropped
/// across every input file and contig.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn run_vcf_list(
    vcf_paths: &[String],
    reference_path: Option<&str>,
    chroms: &[String],
    output_dir: &str,
    samples: &[String],
    chunk_size: usize,
    ploidy: usize,
    max_threads: Option<usize>,
    long_allele_capacity: usize,
    skip_out_of_scope: bool,
    check_ref: crate::normalize::CheckRef,
    signatures: bool,
    info_fields: Vec<(String, String, String, Option<String>, Option<f64>)>,
    format_fields: Vec<(String, String, String, Option<String>, Option<f64>)>,
    region_ranges: Vec<(String, u32, u32)>,
    overlap: crate::svar2_view::OverlapMode,
    // `contig_membership[c][i]` is `true` when `vcf_paths[i]` has records on
    // `chroms[c]` (Python's per-file cyvcf2 probe). Outer parallel to `chroms`,
    // inner parallel to `vcf_paths`. Threaded into each contig's
    // `SourceSpec::VcfList` so non-member files are never opened for that contig
    // (issue #122).
    contig_membership: Vec<Vec<bool>>,
    // The caller's tuning request. This pipeline is sequential (no
    // `concurrent_chroms` to honour) and has no separate reader-worker pool
    // (no `reader_workers`/`overshard` to honour either) -- only
    // `dense_cap`/`merge_threads`/`sample_interval` apply, matching
    // `_APPLICABLE["vcf_list"]` in `python/genoray/_tuning.py`.
    requested: crate::tuning::TuningIn,
    sink: &crate::logging::EventSink,
) -> Result<u64, ConversionError> {
    if contig_membership.len() != chroms.len() {
        return Err(ConversionError::Input(format!(
            "contig_membership must be parallel to chroms (one row per contig): \
             got {} rows and {} contigs",
            contig_membership.len(),
            chroms.len()
        )));
    }
    // `from_vcf_list` holds every input open at once, per contig, so a per-file decode
    // thread is N threads per contig -- 7,089 on the #120 cohort, recreated 24 times.
    // Each wave takes fresh glibc arenas whose 64 MB heaps are never unmapped. They buy
    // nothing: the read phase is single-core-bound (`read~99% exec=0%`). 0 => inline.
    const VCF_LIST_HTSLIB_THREADS: usize = 0;

    let sample_refs: Vec<&str> = samples.iter().map(|s| s.as_str()).collect();

    let mut raw = info_fields;
    raw.extend(format_fields);
    let fields = crate::field::parse_manifest(raw)?;

    let mut ranges_by_chrom: std::collections::HashMap<String, Vec<(u32, u32)>> =
        std::collections::HashMap::new();
    for (chrom, start, end) in region_ranges {
        ranges_by_chrom.entry(chrom).or_default().push((start, end));
    }

    let available_cores = match max_threads {
        Some(t) if t > 0 => t,
        _ => std::thread::available_parallelism().unwrap().get(),
    };
    // concurrent_chroms is forced to VCF_LIST_CONCURRENT_CHROMS (sequential
    // loop below) regardless of what the plan suggests -- only
    // `processing_threads` is consumed here.
    let plan = crate::budget::plan_thread_budget(available_cores, VCF_LIST_CONCURRENT_CHROMS);
    let processing_threads = plan.processing_threads;
    // No separate "pipeline configured" line: it carried only
    // `processing_threads`, which the banner below now reports as
    // `merge_threads` with its provenance -- and "pipeline configured" is a
    // prefix of "pipeline config", so a banner parser scanning for the first
    // match would have found this line instead of the banner.
    // No `reader_workers` here (single-reader sequential loop below), so
    // resolve against a nominal 1.
    let resolved = requested
        .resolve(VCF_LIST_CONCURRENT_CHROMS, 1)
        .with_merge_threads(processing_threads);
    tracing::info!(
        dense_cap = resolved.dense_cap,
        dense_cap_src = resolved.dense_cap_src(),
        merge_threads = resolved.merge_threads,
        merge_threads_src = resolved.merge_threads_src(),
        sample_interval = resolved.sample_interval,
        sample_interval_src = resolved.sample_interval_src(),
        // Matches the VCF/PGEN/SVAR1 banners, which all still report this
        // alongside `merge_threads`: they are equal only while `merge_threads`
        // is unset (planner-derived), and diverge once `--merge-threads` sets
        // it explicitly, so dropping this field would leave the thread budget
        // unreported in that case.
        processing_threads,
        "pipeline config (VCF list)"
    );

    let fasta_ref = reference_path;
    let mut total_dropped: u64 = 0;
    for (chrom, members) in chroms.iter().zip(contig_membership) {
        tracing::info!(chrom = %chrom, "processing contig");
        let dropped = process_chromosome(
            SourceSpec::VcfList {
                vcf_paths: vcf_paths.to_vec(),
                htslib_threads: VCF_LIST_HTSLIB_THREADS,
                regions: ranges_by_chrom.get(chrom).cloned().unwrap_or_default(),
                overlap,
                members,
            },
            fasta_ref,
            chrom,
            output_dir,
            &sample_refs,
            chunk_size,
            ploidy,
            long_allele_capacity,
            skip_out_of_scope,
            check_ref,
            processing_threads,
            resolved,
            signatures,
            &fields,
            sink,
        )?;
        total_dropped += dropped;

        // With htslib threads at 0 and one processing thread, this is cheap here
        // (no arena-lock contention).
        trim_heap();
    }
    tracing::info!("cohort processing complete");

    // All contigs staged — resolve each field's global on-disk dtype and
    // rewrite its staged values.bin files to that width.
    let resolved_fields =
        crate::field_finalize::finalize_fields(std::path::Path::new(output_dir), chroms, &fields)?;

    // All contigs converted — write the top-level meta.json describing the cohort.
    crate::meta::write_meta(
        std::path::Path::new(output_dir),
        crate::meta::FORMAT_VERSION,
        samples,
        chroms,
        ploidy,
        &resolved_fields,
    )
    .map_err(|e| ConversionError::Io {
        context: format!("write meta.json under {output_dir}"),
        source: e,
    })?;

    Ok(total_dropped)
}
