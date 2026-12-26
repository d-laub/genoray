// Thread-budget planning for the cohort orchestrator. Pure arithmetic, split out
// of the pyo3 entry point so the low-end / high-end / clamp branches are testable
// without side effects.

// 4 fixed OS threads per chrom: reader + executor + chunk_writer + long_allele_writer.
// Governs the MONOLITHIC reader path only (plan_thread_budget); the sharded
// path's per-contig demand is `1 + reader_workers` (see plan_sharded).
pub const PIPELINE_THREADS_PER_CHROM: usize = 4;
// Independent indexed VCF shard readers decompress in their worker thread.
// Giving each one an HTSlib background pool would multiply the process-wide
// thread budget by the shard count.
pub const SHARDED_VCF_HTSLIB_THREADS_PER_READER: usize = 0;
// Floor for HTSlib decode threads — below this the executor channel starves.
// Governs the MONOLITHIC reader path only (plan_thread_budget); the sharded
// path never allocates this pool (shard readers decompress inline).
const MIN_HTSLIB_THREADS: usize = 2;
// Ceiling for HTSlib decode threads. Bumped 4→8 for single-/few-contig
// workloads with many idle cores: gdc's 16007-sample records mean very large
// BGZF blocks where extra decode threads still pay. Multi-contig runs clamp
// well below this via cores_per_chrom, so the bump only bites when cores are idle.
// Governs the MONOLITHIC reader path only (plan_thread_budget); the sharded
// path never allocates this pool (shard readers decompress inline).
const MAX_HTSLIB_THREADS: usize = 8;
// Min viable allocation for one chrom end-to-end.
const MIN_THREADS_PER_CHROM: usize = PIPELINE_THREADS_PER_CHROM + MIN_HTSLIB_THREADS;

/// Denominator of the usable-core fraction reserved for the per-contig merge
/// tail: `ceil(usable / MERGE_RESERVE_DIV)` cores never go to readers.
///
/// `processing_threads_for` sizes `merge.rs`'s var_key gather pool and
/// `dense_merge`'s bit-transpose from whatever the readers leave over.
/// Spending every leftover core on readers floors that pool at 1 and gives
/// back the 2.77-2.82x merge-tiling win from commit c49d1d7.
///
/// STARTING VALUE -- set it from the sweep in
/// `docs/superpowers/specs/2026-09-05-svar2-reader-frontier-design.md`
/// section D and record the measurement here when you do.
pub const MERGE_RESERVE_DIV: usize = 4;

/// Target readers per concurrent contig when choosing `concurrent_chroms`.
///
/// Depth is preferred over breadth: each extra concurrent contig costs a
/// dedicated executor core and a full `per_contig_mb` of RAM while buying no
/// extra reader cores, because the readers are CPU-saturated and total read
/// throughput tracks total reader cores however they are partitioned. The old
/// argument for shallow depth ("surplus readers steal cores from other
/// contigs' executors") was really an argument about the reorder frontier,
/// which `shard::plan_unit_count` now fixes.
///
/// STARTING VALUE -- see the same spec, section D.
pub const W_TARGET: usize = 8;

/// Chunks of reorder backlog `shard_exec`'s collector may hold before non-head
/// readers park. Floored at 2 in [`pending_budget_bytes`] -- a one-chunk
/// budget serializes the frontier back to the head, which is the pathology
/// this whole change exists to remove.
///
/// STARTING VALUE -- see the same spec, section D.
pub const PENDING_BUDGET_CHUNKS: u64 = 8;

/// Byte ceiling for `shard_exec`'s reorder backlog -- the collector's
/// `PendingBacklog` map ALONE. This is the number handed to
/// `shard_exec::run`; it is NOT the pipeline's total in-flight bytes. Use
/// [`in_flight_budget_bytes`] for memory planning.
///
/// Deliberately independent of `max_mem`: `plan_sharded` consumes this budget
/// to choose `concurrent_chroms`, and `max_mem` is what bounds
/// `concurrent_chroms`, so deriving one from the other is circular. Instead
/// the budget is a fixed multiple of the chunk, and `max_mem` constrains
/// concurrency through the law in `plan_sharded`.
///
/// `chunk_bytes` must be the `resident_chunk_size`-narrowed value (see
/// `lib.rs`), not `chunk_size * per_variant_bytes`: `BitGrid3::zeros` is a
/// calloc, so nominal chunk bytes are address space, not RSS.
pub fn pending_budget_bytes(chunk_bytes: u64) -> u64 {
    chunk_bytes.saturating_mul(PENDING_BUDGET_CHUNKS.max(2))
}

/// What the planner knows about one sharded contig's work-unit output, so the
/// reorder backlog can be sized in BYTES against it (issue #249 request 2).
///
/// A unit's whole output must fit in the backlog for every worker at once:
/// when the head-of-line unit is slow, the other `w - 1` workers each finish
/// a unit's worth of chunks ahead of it, and any shortfall parks them in
/// `Frontier::admit` (idle cores). The fixed `PENDING_BUDGET_CHUNKS` chunks
/// were smaller than ONE unit at biobank width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitSizing {
    /// Bytes of one dense variant row (`chunk_bytes / chunk_size`).
    pub per_variant_bytes: u64,
    /// Records per chunk (the RAW `chunk_size`, not the resident-narrowed one).
    pub chunk_size: usize,
    /// Record count of the largest contig -- the one that binds.
    pub max_contig_records: u64,
}

impl UnitSizing {
    /// Records per work unit for the LARGEST contig at `w` readers.
    ///
    /// `crate::shard::target_unit_records`, i.e. `>= UNITS_PER_WORKER` units
    /// per worker, never longer than the legacy `UNITS_TARGET_CHUNKS` chunks.
    /// Candidate sizes, largest first: the target, then repeated halvings
    /// down to one chunk. [`memory_fits`] takes the first that fits, which
    /// is how "if it doesn't fit, shrink units, don't overcommit" is
    /// realised.
    pub fn unit_records_ladder(&self, w: usize) -> impl Iterator<Item = u64> + use<> {
        let target = crate::shard::target_unit_records(self.max_contig_records, w, self.chunk_size);
        let floor = (self.chunk_size as u64).min(target).max(1);
        std::iter::successors(Some(target), move |&u| {
            (u > floor).then(|| (u / 2).max(floor))
        })
    }

    /// Output bytes of one unit of `unit_records` records.
    pub fn unit_bytes(&self, unit_records: u64) -> u64 {
        self.per_variant_bytes.saturating_mul(unit_records)
    }
}

/// Units of output the byte-sized backlog holds PER WORKER.
///
/// One for the unit each worker has in flight (every worker ahead of the
/// head buffers its whole unit), one for units that finished while the head
/// unit was still running. Measured on a 10x-density-hotspot corpus at 16
/// readers: a budget of exactly `w` units still parked the pool for ~29 % of
/// its worker-seconds because the workers run in lockstep waves; 2 removes
/// it (see the PR for the parked-seconds table).
pub const BACKLOG_UNITS_PER_WORKER: u64 = 2;

/// Backlog ceiling when units are byte-sized: at least the fixed
/// [`pending_budget_bytes`] floor, and at least [`BACKLOG_UNITS_PER_WORKER`]
/// units of output per worker so no worker parks while the head unit is slow.
pub fn unit_backlog_bytes(chunk_bytes: u64, w: usize, unit_bytes: u64) -> u64 {
    pending_budget_bytes(chunk_bytes).max(
        unit_bytes
            .saturating_mul(w.max(1) as u64)
            .saturating_mul(BACKLOG_UNITS_PER_WORKER),
    )
}

/// The reader-worker request to plan a PGEN run with.
///
/// A run that converts dosages makes every record a dense O(samples) one, and a
/// sharded unit packs those serially, so extra readers multiply per-chunk cost
/// and starve the `pack` pool of cores. Such a run therefore plans ONE reader and
/// gives the cores to `processing_threads`. An explicit user request always
/// wins; hardcall-only runs (sparse records) are unchanged.
///
/// An explicit `overshard` with dosage fields and no explicit `reader_workers` would
/// be silently ignored (one reader never shards), so it is refused instead.
pub fn pgen_reader_request(
    requested: Option<usize>,
    overshard: Option<usize>,
    n_dosage_fields: usize,
) -> Result<Option<usize>, crate::error::ConversionError> {
    if n_dosage_fields > 0 && requested.is_none() && overshard.is_some() {
        return Err(crate::error::ConversionError::Input(
            "tuning.overshard has no effect on a PGEN run that converts dosages: such runs use \
             one reader plus the pack pool and do not shard. Also set tuning.reader_workers \
             (> 1) to shard, or leave overshard as None."
                .into(),
        ));
    }
    Ok(requested.or((n_dosage_fields > 0).then_some(1)))
}

/// The unit size ([`UnitSizing::unit_records_ladder`] rung) and backlog budget
/// the sharded VCF path should run with, for a plan [`plan_sharded`] already
/// accepted. `unit_records == 0` means "legacy sizing" (no [`UnitSizing`], or
/// the plan was never memory-checked).
pub fn sized_backlog(inp: &PlanInputs, plan: ShardedPlan) -> (u64, u64) {
    let Some(sz) = inp.units else {
        return (0, pending_budget_bytes(inp.chunk_bytes));
    };
    let w = plan.reader_workers;
    let rung = sz
        .unit_records_ladder(w)
        .find(|&u| memory_fits_at(inp, plan.concurrent_chroms, w, Some(u)).is_ok())
        // Unreachable after `plan_sharded` succeeded; the smallest rung is
        // the safest answer if a caller passes a plan it did not validate.
        .or_else(|| sz.unit_records_ladder(w).last())
        .unwrap_or(0);
    (
        rung,
        unit_backlog_bytes(inp.chunk_bytes, w, sz.unit_bytes(rung)),
    )
}

/// Margin on the worst sampled window's mean sparse bytes per variant.
pub const SPARSE_SLOT_MARGIN: f64 = 1.25;

/// Bytes one chunk slot variant costs on the SVAR3 PGEN path.
///
/// With dosage fields the chunk also holds O(samples) values per field per
/// variant, so the dense price stands. Without them it carries
/// `Presence::Sparse` sets only, priced from `sampled`: the mean real sparse
/// bytes per variant of each sampled window of consecutive variants (see
/// `pgen_native::sample_sparse_slot_bytes`). A chunk is contiguous and common
/// variants cluster, so the MAXIMUM window mean (x [`SPARSE_SLOT_MARGIN`]) is
/// charged, never the overall mean, and never more than the dense price. No
/// sample (`None`/empty) prices dense.
pub fn pgen_slot_variant_bytes(
    n_samples: usize,
    ploidy: usize,
    n_format: usize,
    sampled: Option<&[f64]>,
) -> u64 {
    let dense = crate::svar3::py::per_variant_bytes(n_samples, ploidy, n_format);
    if n_format > 0 {
        return dense;
    }
    let Some(worst) = sampled
        .unwrap_or(&[])
        .iter()
        .copied()
        .filter(|m| m.is_finite())
        .reduce(f64::max)
    else {
        return dense;
    };
    ((worst * SPARSE_SLOT_MARGIN).ceil() as u64)
        .max(crate::types::DENSE_CHUNK_META_BYTES_PER_VARIANT)
        .min(dense)
}

// Dosage fields emit `Calls::Dense`, so each PGEN reader's working chunk is
// really `chunk_bytes`: the law must charge >= 1 chunk per reader.
const _: () = assert!(RamLaw::PGEN.kappa >= 1.0);

/// Chunk-shaped bytes one contig can hold in flight, for the memory law.
///
/// `Frontier` bounds only the collector's `PendingBacklog`. Two other places
/// hold assembled chunks at the same time, and pricing only the backlog
/// under-counts real peak RSS:
///
/// - the collector's `PendingBacklog` map: [`pending_budget_bytes`], a ceiling
///   `shard_exec::Frontier` enforces on every path;
/// - `shard_exec`'s bounded result channel `tx_res`, capacity `workers * 2`,
///   enforced by the channel itself on BOTH backends;
/// - each reader's own working chunk -- including the assembled chunk a parked
///   producer is holding, since `admit` is called BEFORE `tx_res.send`. That
///   term is `w` chunks and is carried by `ram.kappa * w * chunk_MB` in
///   `plan_sharded` -- `kappa >= 1` for every backend, PGEN included (it
///   emits `Calls::Dense` chunks whenever dosage fields are requested) -- so
///   it is deliberately NOT repeated here.
///
/// So this returns the backlog ceiling plus the channel capacity. The channel
/// term makes the planner strictly more conservative; it is not a refit of
/// `RamLaw`'s fitted coefficients -- the `in_flight` term was added on top of
/// the fitted laws as deliberate extra conservatism.
pub fn in_flight_budget_bytes(chunk_bytes: u64, workers: usize) -> u64 {
    pending_budget_bytes(chunk_bytes)
        .saturating_add(chunk_bytes.saturating_mul(2u64.saturating_mul(workers.max(1) as u64)))
}

/// Threads for the pack pool shared by sharded PGEN dosage workers: the pool is
/// built only when it is at least as wide as the `workers` it serves, else each
/// worker packs serially as before (a pool narrower than the worker count would
/// serialize them all behind it).
pub fn shared_pack_pool_threads(processing_threads: usize, workers: usize) -> Option<usize> {
    (processing_threads >= workers.max(1)).then_some(processing_threads)
}

/// Cores available to executors and readers after the merge-tail reserve.
/// Floored at 1 so a single-core host still plans.
pub fn reader_pool_cores(usable_cores: usize) -> usize {
    let usable = usable_cores.max(1);
    usable
        .saturating_sub(usable.div_ceil(MERGE_RESERVE_DIV))
        .max(1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadPlan {
    pub concurrent_chroms: usize,
    pub htslib_threads: usize,
    // Cores left idle after the pipeline + htslib threads across all concurrent
    // chroms. This sizes the non-sharded reader-side processing pool used for
    // bounded normalization batches plus intra-chunk presence packing.
    pub processing_threads: usize,
}

/// Decide how many chromosomes to convert concurrently and how many HTSlib decode
/// threads each gets, given the detected/overridden core count and chromosome count.
/// Reserves 1 core for the OS + Python main thread.
pub fn plan_thread_budget(available_cores: usize, n_chroms: usize) -> ThreadPlan {
    let usable_cores = std::cmp::max(1, available_cores.saturating_sub(1));
    let n_chroms = std::cmp::max(1, n_chroms);

    if usable_cores < MIN_THREADS_PER_CHROM {
        // Low-end: run one chrom, pour remaining cores into HTSlib decode.
        let htslib = std::cmp::max(1, usable_cores.saturating_sub(PIPELINE_THREADS_PER_CHROM));
        let htslib = std::cmp::min(htslib, MAX_HTSLIB_THREADS);
        let processing = processing_threads(usable_cores, 1, htslib);
        ThreadPlan {
            concurrent_chroms: 1,
            htslib_threads: htslib,
            processing_threads: processing,
        }
    } else {
        // High-end: pick concurrency first (capped by chrom count), then redistribute.
        let max_concurrent_by_cores = usable_cores / MIN_THREADS_PER_CHROM;
        let concurrent = std::cmp::max(1, std::cmp::min(max_concurrent_by_cores, n_chroms));
        let cores_per_chrom = usable_cores / concurrent;
        let htslib_unclamped = cores_per_chrom.saturating_sub(PIPELINE_THREADS_PER_CHROM);
        let htslib = htslib_unclamped.clamp(MIN_HTSLIB_THREADS, MAX_HTSLIB_THREADS);
        let processing = processing_threads(usable_cores, concurrent, htslib);
        ThreadPlan {
            concurrent_chroms: concurrent,
            htslib_threads: htslib,
            processing_threads: processing,
        }
    }
}

/// Cores one contig of an SVAR2 -> SVAR3 conversion keeps busy: its reader
/// thread (the k-way merge of `Svar2RecordSource`, always saturated) plus
/// about one core of tile encoding on the shared pool. There is no HTSlib
/// decode, so [`plan_thread_budget`]'s [`MIN_THREADS_PER_CHROM`] over-billed
/// each contig threefold (#266). Measured on 1kGP chr1 (3,202 samples): 151.7
/// CPU-seconds over 79.7 s of wall time = 1.9 cores.
pub const SVAR2_CORES_PER_CONTIG: usize = 2;

/// Threads of an SVAR2 -> SVAR3 conversion ([`plan_svar2`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Svar2Plan {
    pub concurrent_chroms: usize,
    /// Threads of the encode pool all contigs share.
    pub encode_threads: usize,
    /// Reader-side processing threads per contig.
    pub processing_threads: usize,
}

/// Plan an SVAR2 -> SVAR3 conversion over `inp.usable_cores` threads (the
/// caller's whole `threads=`; no core is held back, as the main thread only
/// waits).
///
/// A derived contig count is [`SVAR2_CORES_PER_CONTIG`]-bound, then lowered
/// until it fits `inp.max_mem_bytes`. An explicit `inp.concurrent_chroms` is
/// honoured or refused, as in [`plan_sharded`]. If not even one contig fits,
/// `strict` (the caller set the budget) refuses; otherwise the budget was only
/// detected and one contig runs, the least this conversion can use.
/// `inp.reader_workers` is ignored: a contig has one reader.
pub fn plan_svar2(inp: &PlanInputs, strict: bool) -> Result<Svar2Plan, PlanError> {
    let threads = inp.usable_cores.max(1);
    let cc = match inp.concurrent_chroms {
        Some(cc) => {
            let cc = cc.max(1);
            memory_fits(inp, cc, 1)?;
            cc
        }
        None => {
            let by_cores = (threads / SVAR2_CORES_PER_CONTIG).clamp(1, inp.n_contigs.max(1));
            match (1..=by_cores)
                .rev()
                .find(|&cc| memory_fits(inp, cc, 1).is_ok())
            {
                Some(cc) => cc,
                None if strict => {
                    return Err(memory_fits(inp, 1, 1).expect_err("cc=1 failed above"));
                }
                None => 1,
            }
        }
    };
    Ok(Svar2Plan {
        concurrent_chroms: cc,
        encode_threads: threads.saturating_sub(cc).max(1),
        processing_threads: threads
            .saturating_sub(SVAR2_CORES_PER_CONTIG * cc)
            .checked_div(cc)
            .unwrap_or(1)
            .max(1),
    })
}

/// Most tiles of one band of the direct `from_svar2` path.
pub const SVAR2_MAX_BAND_TILES: usize = 64;

/// Contigs of the direct path converted at once, at most.
const SVAR2_DIRECT_CONTIGS: usize = 8;

/// Band budget when the caller set no `max_mem`.
const SVAR2_UNSET_BUDGET: u64 = 16 << 30;

/// Inputs of [`plan_svar2_direct`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Svar2DirectInputs {
    /// The caller's `threads=`.
    pub threads: usize,
    /// Contigs that may run together.
    pub n_contigs: usize,
    /// An explicit `tuning.concurrent_chroms`.
    pub concurrent_chroms: Option<usize>,
    /// The caller's `max_mem`, or else the detected budget.
    pub max_mem_bytes: Option<u64>,
    /// `MemAvailable`, if known.
    pub available_bytes: Option<u64>,
    /// Resident bytes of the process before the conversion.
    pub baseline_bytes: u64,
    /// The least one contig needs: fixed costs, one tile's gather and one
    /// block-tile per thread (the largest over the contigs that run together).
    pub floor_bytes: u64,
}

/// Threads and memory of a direct SVAR2 -> SVAR3 conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Svar2DirectPlan {
    /// Threads of the pool all contigs share.
    pub threads: usize,
    pub concurrent_small: usize,
    /// Bytes each of the `concurrent_small` contigs may use. A contig that
    /// runs alone may use all of them.
    pub band_budget: u64,
}

/// Plan a direct SVAR2 -> SVAR3 conversion. With `strict` (the caller set
/// `max_mem`), `max_mem_bytes` bounds the process's peak RSS and a budget
/// under the floor is refused. Otherwise the budget is the least of 16 GiB, a
/// quarter of the available memory and the detected budget, and is never
/// refused.
pub fn plan_svar2_direct(
    inp: &Svar2DirectInputs,
    strict: bool,
) -> Result<Svar2DirectPlan, PlanError> {
    let threads = inp.threads.max(1);
    let budget = match inp.max_mem_bytes {
        Some(max) if strict => max,
        detected => SVAR2_UNSET_BUDGET
            .min(inp.available_bytes.map_or(u64::MAX, |a| a / 4))
            .min(detected.unwrap_or(u64::MAX)),
    };
    let headroom = budget.saturating_sub(inp.baseline_bytes);
    let cc = match inp.concurrent_chroms {
        Some(cc) => cc.max(1),
        None => {
            let mut cc = threads.min(SVAR2_DIRECT_CONTIGS).min(inp.n_contigs.max(1));
            while cc > 1 && inp.floor_bytes.saturating_mul(cc as u64) > headroom {
                cc -= 1;
            }
            cc
        }
    };
    let needed = inp.floor_bytes.saturating_mul(cc as u64);
    if strict && needed > headroom {
        let mb = |b: u64| b as f64 / 1e6;
        return Err(PlanError::InsufficientMemory {
            tile_resident: false,
            direct: true,
            needed_mb: mb(inp.baseline_bytes.saturating_add(needed)),
            budget_mb: mb(budget),
            baseline_mb: mb(inp.baseline_bytes),
        });
    }
    Ok(Svar2DirectPlan {
        threads,
        concurrent_small: cc,
        band_budget: headroom / cc as u64,
    })
}

/// Estimated bytes one tile adds to a band of the direct path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileCost {
    /// Gathered calls, their mapped pages and the per-tile resolve state.
    pub gather: u64,
    /// Upper bound of the encoded chunks and field values.
    pub encoded: u64,
}

/// How many of the leading `tiles` the next band takes: as many as fit
/// `budget` beside the `fixed` costs, at most [`SVAR2_MAX_BAND_TILES`] and at
/// least 1.
pub fn band_len(tiles: &[TileCost], fixed: u64, budget: u64) -> usize {
    let mut total = fixed;
    tiles
        .iter()
        .take(SVAR2_MAX_BAND_TILES)
        .take_while(|t| {
            total = total.saturating_add(t.gather).saturating_add(t.encoded);
            total <= budget
        })
        .count()
        .max(1)
}

/// HTSlib decode threads for the MONOLITHIC reader when the SHARDED planner
/// chose the concurrency.
///
/// `process_chromosome` falls back to the single monolithic `VcfRecordSource`
/// whenever a contig's shard plan yields at most one shard, and takes it for
/// EVERY contig under `Record`/`Variant` overlap (POS-ownership would drop kept
/// records). The concurrency those contigs run at came from `plan_sharded`,
/// which bills a contig `1 + reader_workers` cores -- an executor plus its
/// readers -- while [`plan_thread_budget`] bills the monolithic shape
/// `PIPELINE_THREADS_PER_CHROM + htslib_threads` at a `concurrent_chroms` of
/// its own. Taking the decode count from that other planner is what
/// oversubscribes the allocation: at 48 cores and 22 contigs the sharded
/// planner picks `cc = 11`, and the monolithic figure for `cc = 7` is then
/// spent 11 times over (#152).
///
/// So spend the contig's OWN billed budget instead: of the `1 + w` cores
/// `plan_sharded` reserved for it, one is the executor and one is the single
/// reader thread it actually runs, leaving `w - 1` for htslib decode. The
/// fallback then costs exactly what was planned for it, whatever `w` is.
///
/// Zero is a legitimate result (`w = 1`) and means "no decode pool" --
/// `vcf_reader::open_vcf` skips `set_threads` entirely at 0, which is the
/// htslib default rather than an error.
pub fn fallback_htslib_threads(reader_workers: usize) -> usize {
    reader_workers.saturating_sub(1)
}

/// Cores left idle after `concurrent` chroms each claim the pipeline threads plus
/// `htslib` decode threads. Floored at 1 so the processing pool always builds.
///
/// `pub(crate)` so a caller that overrides the planner's `concurrent_chroms`
/// can re-size the merge tail against the concurrency it actually dispatches,
/// using this exact formula rather than a second copy of it. Passing the
/// planner's own `concurrent_chroms` reproduces `ThreadPlan::processing_threads`
/// exactly, so recomputing unconditionally is safe.
///
/// This is the MONOLITHIC-reader shape (`PIPELINE_THREADS_PER_CHROM` + htslib
/// decode threads per contig). The sharded VCF path bills readers instead and
/// uses [`processing_threads_for`]; the two are not interchangeable.
pub(crate) fn processing_threads(usable_cores: usize, concurrent: usize, htslib: usize) -> usize {
    let active = concurrent * (PIPELINE_THREADS_PER_CHROM + htslib);
    usable_cores.saturating_sub(active).max(1)
}

/// Fitted peak-RSS coefficients for one conversion backend:
///
/// ```text
///   peak_rss_mb ~ base_mb
///               + per_sample_mb * samples
///               + cc * (per_contig_mb + kappa * w * chunk_MB + in_flight_MB(w))
/// ```
///
/// where `cc` is the concurrently-processed contig count. Everything inside
/// the bracket is owned by ONE live contig pipeline; everything outside it is
/// process-wide.
///
/// A law is an UPPER BOUND, not a prediction. `plan_sharded` divides available
/// headroom by the bracket, so a coefficient that is too small becomes an OOM
/// while one that is too large only costs concurrency. Fit these as envelopes
/// -- the tightest coefficients that over-predict every measured point, plus a
/// stated safety margin -- not by least squares. Fitting the mean and then
/// padding to CI upper bounds optimises the wrong objective and leaves slack
/// that is an accident of the residual spread; on the PGEN data that produced
/// a 10.1x worst-case over-allocation where 2.4x was achievable from the same
/// functional form.
///
/// These are load-bearing in production, not just in the bench: a bad refit
/// becomes an OOM. Change a law only alongside a refit that says so, and
/// record that refit's gate result and n in the constant's doc comment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RamLaw {
    pub base_mb: f64,
    pub per_sample_mb: f64,
    /// RAM held by ONE live contig pipeline that does not scale with
    /// `chunk_bytes` -- staging buffers and per-contig bookkeeping. Charged
    /// per concurrent contig alongside the `kappa` term, so the per-contig
    /// bracket `plan_sharded` divides headroom by is
    /// `per_contig_mb + kappa * w * chunk_MB + in_flight_MB(w)`, where
    /// `in_flight_MB` is [`in_flight_budget_bytes`] -- an additive term
    /// outside `kappa`, priced separately (see `memory_fits`'s doc comment).
    ///
    /// `0.0` means "not fitted for this backend", which leaves the law
    /// exactly as it behaved before this field existed.
    pub per_contig_mb: f64,
    pub kappa: f64,
    /// Per-READER bytes independent of chunk size, in MB: charged `w` times per
    /// contig as `w * (reader_mb + reader_per_sample_mb * samples)`. `0.0`
    /// (VCF) leaves the law as it was.
    pub reader_mb: f64,
    /// The per-sample part of the per-reader term (see `reader_mb`).
    pub reader_per_sample_mb: f64,
    /// The law carries a per-open-tile site-residency term (SVAR3 dosage runs), so
    /// `tile_size` is a lever on the memory it prices. Only used to word refusals.
    pub tile_resident: bool,
}

impl RamLaw {
    /// The PGEN law for a run storing `n_dosage_fields` dosage tracks over
    /// `n_samples` samples, whose busiest tile holds `max_tile_records` records
    /// (the exact per-tile maximum from the `.pvar` positions and `tile_size`;
    /// pass the contig's record count when positions are not known -- an upper
    /// bound).
    ///
    /// Dosage fields make every record `Calls::Dense`, which the hardcall-only
    /// base [`RamLaw::PGEN`] was never fitted to. Two terms, both measured on
    /// the dummy dosage corpora (see `PGEN_MEASURED` in the tests):
    ///
    /// * per reader: the `ChunkAssembler` raw + mask staging (`RAW_STAGE_BYTES`
    ///   + `MASK_STAGE_BYTES`, 64 MiB each, `chunk_assembler.rs`) plus the
    ///     decoder's dosage rows; charged in `reader_mb`. The dense working
    ///     chunk itself is already priced by `per_variant_bytes` (`n_format`).
    /// * per open tile: the Tiler's open tile keeps every record's site data
    ///   (`TileSite` holds an `Arc<SiteFormat>`) until the tile completes, then
    ///   it is written and dropped, so residency scales with the records of ONE
    ///   tile, not of the contig. Per carrier sample per record that is the
    ///   4 B sample id (one vector, shared by all fields) plus 4 B per dosage
    ///   field. RSS grew 0.73 MB per record at N = 100,000 (one field, one tile:
    ///   3,500 -> 7,000 records, 3.12 -> 5.68 GB) = 7.3 B per sample per record,
    ///   inside the 8 B modelled; x1.5 margin. This is dense-worst-case
    ///   (`dosage-freq=0.5`); sparser dosages cost less but the planner has no
    ///   density to go on. Not modelled: multiallelic per-ALT atoms (summed
    ///   carriers per record up to 2N) and a completed tile overlapping the next
    ///   open tile by up to one chunk; both fit inside the 1.5 x 8 -> 12 B margin
    ///   for realistic data, only the worst case (every sample carrying two ALTs
    ///   of one record) would exceed it.
    pub fn pgen(n_dosage_fields: usize, n_samples: usize, max_tile_records: u64) -> RamLaw {
        let mut law = RamLaw::PGEN;
        if n_dosage_fields > 0 {
            law.reader_mb += Self::PGEN_DENSE_STAGING_MB;
            law.tile_resident = max_tile_records > 0;
            let bytes_per_sample_record = 4.0 + 4.0 * n_dosage_fields as f64;
            law.per_contig_mb += Self::PGEN_DOSAGE_MARGIN
                * bytes_per_sample_record
                * 1e-6
                * max_tile_records as f64
                * n_samples as f64;
        }
        law
    }

    /// `RAW_STAGE_BYTES + MASK_STAGE_BYTES` (2 x 64 MiB), the per-reader
    /// staging bound of `ChunkAssembler`, in MB.
    const PGEN_DENSE_STAGING_MB: f64 = 134.217728;
    /// Safety margin on the measured tile-residency bytes.
    const PGEN_DOSAGE_MARGIN: f64 = 1.5;

    /// This law plus `bytes` of resident `.pvar` text per concurrent contig (the
    /// decompressed `.pvar.zst` contig buffer that sharded units cursor into).
    pub fn with_pvar_buffer(mut self, bytes: u64) -> RamLaw {
        self.per_contig_mb += bytes as f64 / 1e6;
        self
    }

    /// MB one reader holds: `reader_mb + reader_per_sample_mb * samples`.
    fn reader_cost_mb(&self, n_samples: usize) -> f64 {
        self.reader_mb + self.reader_per_sample_mb * n_samples as f64
    }
}

impl RamLaw {
    /// Sharded VCF path, refitted 2026-08-11 against the crossed sweep (Slurm
    /// job 13355527, `carter-cn-03`, `n = 48/48` points measured on one
    /// node). See
    /// docs/superpowers/plans/results/2026-08-11-vcf-ram-law-crossed.md.
    ///
    /// **Fitted as an ENVELOPE (LP), not by least squares.** `plan_sharded`
    /// uses this law as an upper bound, and the shipping gate is
    /// over-prediction at every measured point, not squared error. `r2` is
    /// printed by the fitter for description only and is **not** the
    /// shipping criterion -- see `RamLaw`'s top-level doc comment and the
    /// `RamLaw::PGEN` comment below for why an OLS-plus-CI-padding fit is the
    /// wrong objective for a bound.
    ///
    /// ```text
    ///   minimise  t
    ///   s.t.      1.25 * y_i  <=  X_i . b  <=  t * y_i    for every point
    ///             b >= 0
    /// ```
    ///
    /// Gate: over-predicts all 48 measured points as `plan_sharded` evaluates
    /// them, worst **3.7267x**, mean 2.4417x, min exactly 1.2500x (the
    /// margin, honoured as an equality at the binding point).
    ///
    /// **The 1.25 margin is a CHOSEN safety factor, stated here, not
    /// inherited.** An envelope fit touches the data only at its binding
    /// points and therefore carries no margin of its own, and the law is
    /// applied ~3.9x beyond the largest measured cohort (S=128,000 ->
    /// 500,000). Sensitivity, same 48 rows:
    ///
    /// | margin | worst   | mean    |
    /// |-------:|--------:|--------:|
    /// | 1.00   | 2.9814x | 1.9534x |
    /// | 1.25   | 3.7267x | 2.4417x |
    /// | 1.50   | 4.4721x | 2.9301x |
    /// | 2.00   | 5.9628x | 3.9068x |
    ///
    /// `per_contig_mb` is now MEASURED, not zero. This sweep is the first on
    /// this backend to vary `concurrent_chroms` at fixed `(S, chunk_size)`,
    /// and the fitted value prices the ~128 MiB per-live-contig
    /// `ChunkAssembler` staging allocation that the old cc-blind OLS fit left
    /// unpriced -- an UNDER-prediction, the OOM direction, unlike that fit's
    /// double-counted `kappa` (issue #158).
    ///
    /// An interaction term (`per_contig_per_sample_mb`, entering as
    /// `cc * samples`) was fitted and gated against the committed 2026-08-08
    /// PGEN crossed data before this sweep ran, under a decision rule
    /// pre-registered in issue #158: adopt only on a >=20% worst-case
    /// improvement. It reached only 1.76% (2.4189x -> 2.3763x). NO-GO.
    /// `RamLaw::VCF` therefore ships the same four-coefficient FORM as
    /// before (`base_mb`, `per_sample_mb`, `per_contig_mb`, `kappa`) -- not
    /// the same VALUES: all four moved in this refit, and `per_contig_mb`
    /// came off its old `0.0`. `per_contig_per_sample_mb` stays the
    /// tested-but-dormant `0.0` default.
    ///
    /// Validity domain: S in {4,000, 32,000, 128,000}, chunk_MB roughly
    /// 4-100 MB -- but chunk_MB above 16 exists ONLY at S=32,000 (2 chunk
    /// sizes, 25 and 100 MB, each measured at cc=1 and cc=8); the largest
    /// chunk actually measured at S=128,000 is 15.9 MB. `cc` in {1,4,8,16},
    /// `reader_workers == 1` and `pending == 0` in every row, 22 contigs, one
    /// node (`carter-cn-03`), `multiallelic_rate` 0.0, no FORMAT/dosage
    /// fields (gt-only payload, matching issue #156).
    ///
    /// Three extrapolations carry this law from the measured domain to
    /// `from_vcf`'s production defaults (`chunk_size: int = 25_000`,
    /// `DEFAULT_READER_WORKERS = 3`), and `per_sample_mb`'s is the smallest
    /// of the three: ~3.9x beyond the largest measured cohort (128,000) to
    /// reach S=500,000. `from_vcf` does not size chunks via
    /// `_auto_chunk_size` -- that helper is called only from `from_pgen`,
    /// `from_vcf_list`, and `from_svar1` -- it takes a fixed
    /// `chunk_size: int = 25_000`, which is 800 MB at S=128,000 and 3,125 MB
    /// at S=500,000: **8x and 31x** the largest chunk this sweep measured
    /// (`VCF_BIGCHUNK`, 100 MB). And every one of the 48 measured rows pinned
    /// `reader_workers = 1`, but `plan_sharded`'s VCF call site passes
    /// `Some(DEFAULT_READER_WORKERS)` = `Some(3)` today (`src/lib.rs`), so
    /// `kappa * w * chunk_MB` is applied at ~3x the measured `w` -- ~93x
    /// combined with the 31x chunk extrapolation at S=500,000. Once a later
    /// task switches this call site to the derive path, `w` reaches ~10 on
    /// the machine issue #169 was measured on: ~10x the measured `w`, ~312x
    /// combined. `in_flight_budget_bytes`'s contribution is additive and
    /// sits OUTSIDE `kappa`, so it carries no `kappa` extrapolation of its
    /// own -- only the `kappa * w * chunk_MB` term above does. `RamLaw::PGEN`
    /// carries no equivalent `w` extrapolation: `from_pgen` pins
    /// `reader_workers = Some(1)` in production (`src/lib.rs`), matching its
    /// own measured domain exactly, so this asymmetry is VCF-specific.
    ///
    /// `cc = 16` sits OUTSIDE the production domain. Unlike the PGEN path,
    /// nothing in `lib.rs` clamps VCF `concurrent_chroms`, so `cc=16` was
    /// reachable only through a since-removed bench-only sweep override,
    /// applied here purely to give the per-contig term a lever arm.
    ///
    /// Residual sigma (an unconstrained OLS fit of the same four-term form,
    /// computed for description only, never shipped) is ~336 MB, ~5.3x the
    /// 63 MB reproducibility floor measured on the PGEN cc ladder -- the law
    /// still does not describe the mechanism; the per-contig bracket grows
    /// with cohort width (~48 -> ~90 -> ~175 MB at the smallest measured
    /// chunk size across S=4,000/32,000/128,000), the same non-additive
    /// pattern the PGEN sweep showed. The envelope is safe regardless --
    /// that is the point of fitting a bound rather than a mean -- but the
    /// per-contig term's true functional form is a separate open research
    /// question, tracked as its own follow-up rather than under #158 or
    /// #160. This refit closes both: #158's umbrella ask -- a cc-aware,
    /// per-contig-priced envelope for every backend -- is now met by both
    /// `RamLaw::PGEN` and `RamLaw::VCF`, and #160, which #158 split out
    /// specifically for VCF's still-cc-blind OLS fit after c100d51 fixed
    /// only PGEN, is fixed by this same envelope LP.
    pub const VCF: RamLaw = RamLaw {
        base_mb: 457.25887672659735,
        per_sample_mb: 0.011017408281198566,
        per_contig_mb: 111.42612019477279,
        kappa: 6.105786273211022,
        reader_mb: 0.0,
        reader_per_sample_mb: 0.0,
        tile_resident: false,
    };

    /// PGEN path, re-fitted 2026-08-08 against the crossed sweep (job
    /// 13351716, carter-cn-04, 58/58 points measured on one node). See
    /// docs/superpowers/plans/results/2026-08-08-pgen-ram-law-crossed.md.
    ///
    /// **Fitted as an ENVELOPE, not by least squares.** This law is not a
    /// prediction of RSS -- `plan_sharded` uses it as an upper bound and the
    /// shipping gate is over-prediction at every measured point. Fitting by
    /// OLS and then raising slopes to their 95% CI upper bounds (the
    /// 2026-08-07 construction) optimises squared error and *then* pads, so
    /// the resulting slack is an accident of the residual spread: it left the
    /// old law over-predicting by up to 10.111x while no OLS form passed the
    /// gate at all. The coefficients below solve, over the 46 rows where
    /// `concurrent_chroms` was pinned and therefore observed:
    ///
    /// ```text
    ///   minimise  t
    ///   s.t.      1.25 * y_i  <=  X_i . b  <=  t * y_i    for every point
    ///             b >= 0
    /// ```
    ///
    /// so `t` is the worst-case over-allocation and is OPTIMAL for this
    /// functional form -- no other coefficients do better. Gate: over-predicts
    /// all 46 points, worst **2.4189x**, mean 1.8816x, min exactly 1.2500x.
    /// The 2026-08-07 law on this same data is 10.1113x / 3.0497x, so this is
    /// **4.18x less over-allocation at the worst case** and 1.62x on average.
    ///
    /// **The 1.25 margin is a CHOSEN safety factor, stated here, not an
    /// artifact.** The previous law's margin came from `fit_ram_law` fitting
    /// `kappa` cc-blind while `plan_sharded` multiplies by `cc` a second time
    /// -- a double count (issue #158). An envelope fit removes that accident
    /// but would also remove *the* margin, since it touches the data at its
    /// binding points while the law is applied ~3.9x beyond the largest
    /// measured cohort. Raising or lowering it is a deliberate trade of
    /// under-utilisation and spurious `PlanError::InsufficientMemory` against
    /// an OOM; margin 1.00 gives 1.935x worst case, 1.50 gives 2.903x.
    ///
    /// `per_contig_mb` is new and measured: at S=4,000 the per-contig slope is
    /// 83.7-88.8 MB across three chunk sizes, independently reproducing the
    /// 89.67 MB the 2026-08-07 concurrency ladder gave. It is NOT the analytic
    /// `RAW_STAGE_BYTES + MASK_STAGE_BYTES` = 128 MiB = 134.2177 MB: a large
    /// `calloc` costs address space, not resident pages. The shipped value is
    /// above the measured slope because the envelope must also cover S=32,000
    /// and S=128,000, where the slope rises (263 MB, 301 MB) but the CIs are
    /// too wide to identify it -- so the term is a BOUND over the measured
    /// domain, not a per-contig rate.
    ///
    /// **A per-chunk (`n_chunks`) term was measured and deliberately NOT
    /// shipped.** With `chunk_size` pinned and V varied -- holding
    /// `chunk_bytes` exactly constant -- RSS is linear in chunk count at R^2
    /// up to 1.0000, so the term is real, and including it is tightest
    /// in-sample (1.774x). But it would be applied at 40,000 chunks for
    /// V=1e9, ~300x beyond the 32-128 measured, where it dominates and takes
    /// the S=500,000 projection to 160.7 GiB against 65.3 GiB without it. The
    /// ratchet must also saturate physically, since `libc::malloc_trim(0)`
    /// runs at every contig boundary. A well-measured local coefficient is not
    /// licensed for a 300x extrapolation.
    ///
    /// Residual sigma remains ~9x the 63 MB reproducibility floor (measured
    /// from six launches differing only in `cc`, R^2 0.9903): both new
    /// coefficients vary with `S` and `cc`, so the law still does not describe
    /// the mechanism. The envelope is safe regardless -- that is the point of
    /// fitting a bound rather than a mean. #158's own substance (a measured,
    /// non-zero `per_contig_mb` fitted as an envelope) is now closed -- by
    /// this PGEN refit for this backend, and by the 2026-08-11 `RamLaw::VCF`
    /// refit below for the other -- but the per-contig term's true
    /// functional form remains a separate, still-open research question
    /// (see `RamLaw::VCF`'s doc comment).
    ///
    /// Validity domain of the 2026-08-08 fit above (`per_contig_mb`, and the
    /// pgenlib-era `base_mb`/`per_sample_mb` it replaced below): S in
    /// {4,000, 32,000, 128,000}, chunk_bytes 3.125-250 MB, `cc` in
    /// {1,4,8,16}, 22 contigs, one node (carter-cn-04), `multiallelic_rate`
    /// 0.0, no FORMAT/dosage fields (see issue #156), retired pgenlib reader
    /// (`reader_workers == 1`, `pending == 0`). The native decoder's baseline
    /// and per-reader terms are refitted separately -- see the coefficient
    /// comments on `PGEN` below.
    ///
    /// `cc <= 8` is enforced in code, not just documented: `src/lib.rs` clamps
    /// every planned `concurrent_chroms` to the (since removed) PGEN knee, so
    /// `cc > 8` was reachable only via a since-removed bench-only sweep
    /// override. The `cc=16` rows exist to give the per-contig slope a lever
    /// arm and sit OUTSIDE the production domain.
    ///
    /// Still NOT comparable coefficient-by-coefficient with `RamLaw::VCF`,
    /// even though both now come from `vcfixture bulk` against the same
    /// fitted `germline-1kgp-varskew` profile: this corpus predates
    /// vcfixture-rs v0.5.0 (its manifests carry an un-migrated
    /// `profile_hash` that v0.5.x cannot even load), while the 2026-08-11 VCF
    /// sweep used v0.5.0+. v0.5.0 gave variant positions their own PRNG
    /// stream, so a given seed realizes different variants under the two CLI
    /// versions -- the fitted distributions (SFS, class mix, gaps) are
    /// identical, but the realized draws are not, so the two corpora are not
    /// byte-comparable and neither are the two laws' coefficients.
    pub const PGEN: RamLaw = RamLaw {
        base_mb: 161.0,
        per_sample_mb: 7.75e-3,
        per_contig_mb: 209.8696589690541,
        // Native-decoder terms (Tasks 12-13, refit in Task 13 fix round 1),
        // fitted to SVAR3 `from_pgen` runs on the n1M (143,220 variants) and
        // n100k (71,751 variants) corpora, one contig, `threads` in
        // {4, 8, 16, 32, 64, 120} -> w in {1, 4, 10, 22, 46, 88}. Peak RSS
        // (GB): N = 1M: w=1 5.49, 10 5.75, 22 6.48, 46 7.37, 88 9.95;
        // N = 100k: w=1 0.78, 4 0.89, 22 1.20, 88 2.15 (see `PGEN_MEASURED`
        // in the tests; the planner's chunk geometry is the SVAR3 one,
        // `svar3::py::per_variant_bytes`, ~500 KB/variant at N = 1M).
        //
        // `kappa`: the native readers decode carriers sparsely, so
        // hardcall-only runs never show a chunk-sized RSS (N = 1M, w = 88:
        // chunk_size 268 / 536 / 1072 gave 9.91 / 9.95 / 9.89 GB -- flat). A
        // run with dosage fields emits `Calls::Dense`, whose working chunk
        // really is `chunk_bytes` big. `kappa = 1.0` charges exactly one chunk
        // per reader, the floor that holds then. What a chunk's bytes ARE is
        // the caller's `per_variant_bytes`: the dense price for dosage runs,
        // the sampled sparse price for hardcall runs (`pgen_slot_variant_bytes`).
        // Chunk-shaped bytes are additionally charged by
        // `in_flight_budget_bytes` (backlog + 2w channel slots).
        //
        // `base_mb`, `per_sample_mb`: OLS of RSS on w at each N gives
        // w -> 0 intercepts 5,294 MB (N = 1M) and 815 MB (N = 100k). Less
        // `per_contig_mb` (210) that is 5,084 / 605 MB, i.e. 4.98e-3 MB per
        // sample and 107 MB flat. Both x 1.5 margin: `7.47e-3` and `161`.
        // `per_sample_mb` was then raised to `7.75e-3` (#260): with hardcall
        // slots priced from the data (sampled sparse bytes, not dense chunks)
        // the plan at N = 1M, w = 1 is 8,058 MB at 7.47e-3 = 1.47x the measured
        // 5.49 GB, short of 1.5x; 7.75e-3 restores it.
        // (The pgenlib-era 0.01575 / 2,697 over-predicted this intercept 3.5x
        // at N = 1M: 18.4 GB, which refused a 16 GiB box for a job measured
        // at 5.75 GB.)
        //
        // `reader_mb`, `reader_per_sample_mb`: OLS slope of RSS on w is
        // 15.3 MB per reader at N = 100k and 51.3 MB at N = 1M (it includes
        // the encoder-pool growth that scales with `threads`, so it is an
        // upper bound on the readers' own cost). Two-point line through
        // 1.5 x those slopes (23.0 and 77.0 MB): `6.0e-5` MB per sample and
        // 17.0 MB flat. The earlier 5.0e-5 / 1.2 (fitted to N <= 100k
        // sweeps) under-covered the N = 100k slope.
        //
        // Margin: the whole plan (these terms + per_contig + kappa + in-flight)
        // is >= 1.5x measured RSS at all 9 points, by the real planner
        // (`pgen_law_over_predicts_measured_svar3_rss_by_1_5x`): 22 / 39 / 66
        // / 103 GB needed at N = 1M, w = 10 / 22 / 46 / 88 against
        // 5.75-9.95 GB measured, tightest 1.98x at w = 1.
        //
        // Validity domain: N in [100k, 1M] (interpolated; no point between),
        // w in [1, 88], ONE contig (cc = 1; cc > 1 is EXTRAPOLATED through
        // `cc * (per_contig + ...)`, never measured), one node. This base law
        // is hardcalls + phase only; runs with dosage fields use
        // `RamLaw::pgen`, which adds measured dense-call terms, validated at
        // N = 100k only (w = 1 / 22 / 88, one dosage field, `dosage-freq=0.5`
        // worst-case density; N = 1M dosage was not run). Tile residency is
        // measured at 3,509 and 7,000 records per tile (one and two 1 Mb
        // tiles) and extrapolated to ~20,000 records per tile and to N = 500k+
        // (roughly 6x in records, 5-10x in N); more than one dosage field is
        // extrapolated from the model (4 B ids + 4 B per field), not measured.
        // Re-measure beyond N = 1M.
        kappa: 1.0,
        reader_mb: 17.0,
        reader_per_sample_mb: 6.0e-5,
        tile_resident: false,
    };
}

/// Inputs to the sharded-VCF concurrency plan. Every field is data the caller
/// already has before opening a single record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanInputs {
    pub usable_cores: usize,
    pub n_contigs: usize,
    pub n_samples: usize,
    /// Bytes of one FULL dense chunk:
    /// `chunk_size * (n_samples*ploidy/8 + n_format_fields*n_samples*12)`.
    ///
    /// The per-field 12 is `crate::types::FORMAT_BYTES_PER_SAMPLE_PER_VARIANT`:
    /// 8 B of raw `DenseField` retained by `AtomMeta` for the chunk's lifetime
    /// plus the 4 B staged column. It charged the staged 4 alone until #156,
    /// which is the cost of the column and not of the buffer behind it.
    pub chunk_bytes: u64,
    /// `None` means the caller declined a budget; only the core bound applies.
    pub max_mem_bytes: Option<u64>,
    /// `None` asks the planner to choose the contig concurrency. `Some(cc)`
    /// is an explicit caller request, honoured or refused with
    /// `InsufficientMemory` -- the same contract as `reader_workers`, and for
    /// the same reason. It is planned here rather than applied to the returned
    /// plan because overriding `concurrent_chroms` afterwards would leave
    /// `reader_workers` sized for a concurrency that is not running, and would
    /// skip the memory check entirely.
    pub concurrent_chroms: Option<usize>,
    /// `None` asks the planner to derive the reader count from the core
    /// budget. `Some(w)` is an explicit caller request, honoured or refused
    /// with `InsufficientMemory` -- never silently shrunk, because a caller
    /// who asked for 24 readers and got 3 has no way to find out.
    pub reader_workers: Option<usize>,
    /// Which backend's fitted peak-RSS law to plan against.
    pub ram: RamLaw,
    /// Work-unit output sizing, so the backlog is charged in bytes of `w`
    /// units (see [`UnitSizing`]). `None` keeps the fixed
    /// [`PENDING_BUDGET_CHUNKS`] backlog.
    pub units: Option<UnitSizing>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardedPlan {
    pub concurrent_chroms: usize,
    pub reader_workers: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlanError {
    /// The budget cannot fit the cohort baseline plus one contig's chunks.
    ///
    /// `baseline_mb` is carried separately from `needed_mb` (rather than
    /// leaving the caller to re-derive it) because the two failure shapes
    /// need different advice: when `budget_mb` doesn't even cover
    /// `baseline_mb`, `chunk_size` is powerless -- the cohort-baseline term
    /// alone (fixed cost + per-sample cost, independent of `chunk_size`)
    /// already exceeds the budget, so only a larger `max_mem` or a smaller
    /// cohort can help.
    InsufficientMemory {
        needed_mb: f64,
        budget_mb: f64,
        baseline_mb: f64,
        /// The law carries the PGEN dosage per-tile residency term, so `tile_size`
        /// (SVAR3) is a lever on `needed_mb` alongside `chunk_size`.
        tile_resident: bool,
        /// Refused by [`plan_svar2_direct`]: `needed_mb` is the floor of a
        /// direct SVAR2 -> SVAR3 conversion.
        direct: bool,
    },
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::InsufficientMemory {
                needed_mb,
                budget_mb,
                baseline_mb,
                direct: true,
                ..
            } => write!(
                f,
                "max_mem is {budget_mb:.0} MB but this conversion needs at least \
                 {needed_mb:.0} MB ({baseline_mb:.0} MB of it in use before it \
                 starts); raise max_mem, or lower threads or tile_size"
            ),
            PlanError::InsufficientMemory {
                needed_mb,
                budget_mb,
                baseline_mb,
                tile_resident,
                ..
            } => {
                if budget_mb < baseline_mb {
                    write!(
                        f,
                        "max_mem is {budget_mb:.0} MB but this cohort's baseline \
                         memory alone is {baseline_mb:.0} MB, before any \
                         concurrent contig's chunk buffers -- only a larger \
                         max_mem or a smaller cohort can help"
                    )
                } else {
                    write!(
                        f,
                        "max_mem is {budget_mb:.0} MB but converting this cohort needs \
                         at least {needed_mb:.0} MB for one concurrent contig; raise \
                         max_mem or lower chunk_size{}",
                        if *tile_resident {
                            " (or, for an SVAR3 dosage conversion, tile_size: \
                             the open tile's records are held resident)"
                        } else {
                            ""
                        }
                    )
                }
            }
        }
    }
}

/// Plan contig concurrency AND per-contig reader count together for the
/// sharded VCF reader.
///
/// `cc` and `w` are mutually dependent once `w` derives from cores-per-contig:
/// more concurrent contigs means fewer cores left for each one's readers, and
/// vice versa. This breaks the cycle by planning in a fixed order:
///
/// 1. Reserve the merge tail ([`reader_pool_cores`]) BEFORE sizing readers.
///    `processing_threads_for` sizes `merge.rs`'s var_key gather pool and
///    `dense_merge`'s bit-transpose from whatever the readers leave over;
///    spending every leftover core on readers floors that pool at 1 and gives
///    back the 2.77-2.82x merge-tiling win from commit c49d1d7. This holds
///    only up to the reader pool: an explicit `reader_workers` larger than
///    the pool is still honoured (never silently shrunk) and can starve the
///    merge pool to 1, because refusing a request is reserved for the memory
///    budget, not the core count.
/// 2. Choose `cc`. On the derive path (`inp.reader_workers == None`), prefer
///    depth ([`W_TARGET`] readers per contig) over breadth. On the explicit
///    path, size concurrency from the CALLER's own `w` instead -- a caller
///    who asked for 1 reader per contig has already told us its per-contig
///    demand, and sizing its `cc` off `W_TARGET` (a derive-path default it
///    never asked for) needlessly starves concurrency.
/// 3. Fill the depth: one core for the contig's executor, the rest for its
///    readers.
/// 4. Re-check memory, giving back READERS before contigs when it's tight.
///    Decrementing `cc` first would *raise* `w` (`w = pool / cc - 1`), which
///    raises per-contig memory -- a contig-first loop would not converge.
///
/// An explicit `inp.reader_workers` is honoured or refused, never silently
/// shrunk: a caller who asked for 24 readers and got 3 back has no way to
/// find out. Concurrency may still come down to fit the budget -- that's the
/// planner's own knob, not the caller's.
pub fn plan_sharded(inp: PlanInputs) -> Result<ShardedPlan, PlanError> {
    let n_contigs = inp.n_contigs.max(1);
    // Step 1: reserve the merge tail before anything else claims cores.
    let pool = reader_pool_cores(inp.usable_cores);

    // An explicit contig concurrency is the caller's to set, so it is honoured
    // or refused -- never silently shrunk, and never applied after the fact.
    // Deriving `w` AT that `cc` is the point of doing this here: a caller's
    // `cc` stamped onto a plan whose `w` was sized for a different
    // concurrency is a shape the planner never validated and never would.
    if let Some(req_cc) = inp.concurrent_chroms {
        let cc = req_cc.max(1);
        // Same precedent as the PGEN concurrency knee (`lib.rs`): an explicit
        // request past the modelled domain is honoured, not clamped -- but a
        // `cc` past the contig count is strictly more obviously wrong than
        // past a measured constant, so it gets the same warning. The excess
        // contig-pool threads will never receive work.
        if cc > n_contigs {
            tracing::warn!(
                concurrent_chroms = cc,
                n_contigs,
                "explicit concurrent_chroms exceeds the number of contigs; \
                 honouring it, but the excess contig threads will be idle"
            );
        }
        if let Some(req_w) = inp.reader_workers {
            let w = req_w.max(1);
            memory_fits(&inp, cc, w)?;
            return Ok(ShardedPlan {
                concurrent_chroms: cc,
                reader_workers: w,
            });
        }
        // Same give-back order as the planner's own loop: readers before
        // contigs, because `cc` is fixed here and only `w` can yield.
        let w_max = (pool / cc).saturating_sub(1).max(1);
        if let Some(w) = (1..=w_max)
            .rev()
            .find(|&w| memory_fits(&inp, cc, w).is_ok())
        {
            return Ok(ShardedPlan {
                concurrent_chroms: cc,
                reader_workers: w,
            });
        }
        // w=1 is the cheapest shape at this `cc`; if it does not fit, nothing
        // does, and the caller gets the budget error rather than a quiet
        // downgrade.
        return Err(memory_fits(&inp, cc, 1).expect_err("w=1 just failed the scan above"));
    }

    // An explicit request is honoured or refused. Concurrency may still come
    // down to make it fit -- that is the planner's own knob, not the
    // caller's. Size `cc` from the caller's own `w`, not from `W_TARGET`:
    // the caller has already told us its per-contig demand.
    if let Some(req) = inp.reader_workers {
        let w = req.max(1);
        let cc_cap = (pool / (1 + w)).max(1);
        let mut cc = std::cmp::min(n_contigs, cc_cap);
        while cc > 1 && memory_fits(&inp, cc, w).is_err() {
            cc -= 1;
        }
        memory_fits(&inp, cc, w)?;
        return Ok(ShardedPlan {
            concurrent_chroms: cc,
            reader_workers: w,
        });
    }

    // Step 2: choose the contig concurrency, preferring depth.
    let depth_cap = (pool / (1 + W_TARGET)).max(1);
    let mut cc = std::cmp::min(n_contigs, depth_cap);
    loop {
        // Step 3: fill the depth -- one core for this contig's executor, the
        // rest for its readers.
        let w_max = (pool / cc).saturating_sub(1).max(1);
        // Step 4: memory re-check. Give back READERS before contigs:
        // decrementing `cc` raises `w`, which raises per-contig memory, so a
        // contig-first loop does not converge.
        if let Some(w) = (1..=w_max)
            .rev()
            .find(|&w| memory_fits(&inp, cc, w).is_ok())
        {
            return Ok(ShardedPlan {
                concurrent_chroms: cc,
                reader_workers: w,
            });
        }
        if cc == 1 {
            // The scan above covered w=1 at cc=1, so this is a genuine error.
            return Err(memory_fits(&inp, 1, 1).expect_err("cc=1, w=1 just failed the scan above"));
        }
        cc -= 1;
    }
}

/// Does one `(cc, w)` shape fit the caller's byte budget?
///
/// ```text
///   baseline   = base_mb + per_sample_mb * samples
///   per_contig = per_contig_mb + kappa * w * chunk_MB + in_flight_MB(w)
///   fits       <=> budget - baseline >= cc * per_contig
/// ```
///
/// The backlog term was `kappa * (w + (w-1)) * chunk_MB` before issue #169 --
/// quadratic-ish in `w`, which is what made a large reader count unaffordable.
/// `shard_exec::Frontier` now ENFORCES a fixed backlog ceiling, so it becomes
/// an explicit additive budget. This is not a refit of `RamLaw::VCF`: the
/// fitted coefficients are untouched. It is NOT uniformly more conservative,
/// though. Per unit of `w` the old term charged `2 * kappa` (12.21 chunk-MB)
/// against this one's `kappa + 2` (8.11), so the two cross at
/// `w = 14.1058 / 4.1058 ~= 3.44`: at `w <= 3` this law charges MORE, at
/// `w >= 4` it charges LESS -- 21% less per contig at `w = 10` and a 10 MB
/// chunk, which is what the derive path picks on the machine in issue #169.
/// That percentage is chunk-dependent, since `per_contig_mb` is not: on the
/// chunk-scaled part alone the reduction is 23.2%, which is what it approaches
/// at a production-sized chunk (3125 MB at 500,000 samples). That is defensible
/// only because `Frontier` now ENFORCES the backlog ceiling the `(w-1)` term
/// merely fitted; if that enforcement is ever removed or bypassed, this law
/// under-predicts peak RSS at exactly the reader counts #169 exists to reach.
///
/// `in_flight_MB` is [`in_flight_budget_bytes`], NOT `pending_budget_bytes`:
/// the `workers * 2` capacity of `shard_exec`'s bounded result channel, plus
/// the backlog ceiling every sharded path enforces. Pricing only the backlog
/// under-counts real peak by up to `2 * w` chunks per contig. The readers' own
/// `w` working chunks stay in the `kappa` term and are not double-counted
/// here.
fn memory_fits(inp: &PlanInputs, cc: usize, w: usize) -> Result<(), PlanError> {
    // With byte-sized units, ANY rung of the shrink ladder fitting is a fit:
    // `sized_backlog` then picks the largest such rung. Report the error of
    // the smallest rung, the cheapest shape.
    match inp.units {
        None => memory_fits_at(inp, cc, w, None),
        Some(sz) => {
            let mut last = Ok(());
            for u in sz.unit_records_ladder(w) {
                last = memory_fits_at(inp, cc, w, Some(u));
                if last.is_ok() {
                    break;
                }
            }
            last
        }
    }
}

/// [`memory_fits`] at ONE unit size (`None`: the fixed legacy backlog).
fn memory_fits_at(
    inp: &PlanInputs,
    cc: usize,
    w: usize,
    unit_records: Option<u64>,
) -> Result<(), PlanError> {
    let Some(budget) = inp.max_mem_bytes else {
        return Ok(());
    };
    let budget_mb = budget as f64 / 1e6;
    let baseline_mb = inp.ram.base_mb + inp.ram.per_sample_mb * inp.n_samples as f64;
    let mut in_flight = in_flight_budget_bytes(inp.chunk_bytes, w);
    if let (Some(sz), Some(u)) = (inp.units, unit_records) {
        // Charge the byte-sized backlog in place of the fixed one.
        let fixed = pending_budget_bytes(inp.chunk_bytes);
        in_flight = in_flight - fixed + unit_backlog_bytes(inp.chunk_bytes, w, sz.unit_bytes(u));
    }
    let per_contig_mb = inp.ram.per_contig_mb
        + inp.ram.kappa * w as f64 * (inp.chunk_bytes as f64 / 1e6)
        + w as f64 * inp.ram.reader_cost_mb(inp.n_samples)
        + in_flight as f64 / 1e6;
    let needed_mb = baseline_mb + per_contig_mb * cc as f64;
    if budget_mb < needed_mb {
        return Err(PlanError::InsufficientMemory {
            needed_mb,
            budget_mb,
            baseline_mb,
            tile_resident: inp.ram.tile_resident,
            direct: false,
        });
    }
    Ok(())
}

/// Smallest dense chunk (variants) [`derive_chunk_size`] will pick. Below this
/// the per-chunk fixed costs (atom sort, channel hops) stop amortising; a
/// budget that cannot afford even this many variants per reader is refused by
/// [`plan_sharded`] rather than shrunk further.
pub const MIN_DERIVED_CHUNK: usize = 256;

/// The `(cc, w)` the core budget alone would give, mirroring [`plan_sharded`]'s
/// ordering with memory ignored: the shape [`derive_chunk_size`] sizes the
/// chunk FOR, so that it is the cores, not a chunk fixed in advance, that
/// decide the reader count.
fn core_bound_shape(inp: &PlanInputs) -> (usize, usize) {
    let n_contigs = inp.n_contigs.max(1);
    let pool = reader_pool_cores(inp.usable_cores);
    match (inp.concurrent_chroms, inp.reader_workers) {
        (Some(cc), Some(w)) => (cc.max(1), w.max(1)),
        (Some(cc), None) => {
            let cc = cc.max(1);
            (cc, (pool / cc).saturating_sub(1).max(1))
        }
        (None, Some(w)) => {
            let w = w.max(1);
            ((pool / (1 + w)).max(1).min(n_contigs), w)
        }
        (None, None) => {
            let cc = ((pool / (1 + W_TARGET)).max(1)).min(n_contigs);
            (cc, (pool / cc).saturating_sub(1).max(1))
        }
    }
}

/// Largest dense chunk (variants) at which the core-bound reader count is
/// affordable under `inp.max_mem_bytes`:
///
/// ```text
///   chunk_MB <= (budget - baseline - cc*per_contig_mb)
///               / (cc * (kappa*w + in_flight_chunks(w)))
/// ```
///
/// i.e. the inverse of [`memory_fits`] in `chunk_bytes`, at the `(cc, w)` of
/// [`core_bound_shape`] (an explicit `reader_workers`/`concurrent_chroms` in
/// `inp` pins that side). Clamped to `[min(MIN_DERIVED_CHUNK, max_chunk),
/// max_chunk]`. `inp.chunk_bytes` is ignored. With no budget the cap applies.
///
/// A budget too small even for the floor is NOT hidden here: the floor chunk
/// is returned and [`plan_sharded`] then refuses (explicit `w`) or gives back
/// readers (derived `w`) against it.
///
/// `byte_units` says the plan will run with byte-sized shard units
/// ([`PlanInputs::units`]): the backlog is then charged at the smallest
/// ladder rung (one chunk per unit), `max(PENDING_BUDGET_CHUNKS,
/// BACKLOG_UNITS_PER_WORKER * w)` chunks, so the derived chunk and the final
/// [`memory_fits`] agree on the reader count.
pub fn derive_chunk_size(
    inp: &PlanInputs,
    per_variant_bytes: u64,
    max_chunk: usize,
    byte_units: bool,
) -> usize {
    let max_chunk = max_chunk.max(1);
    let floor = MIN_DERIVED_CHUNK.min(max_chunk);
    let Some(budget) = inp.max_mem_bytes else {
        return max_chunk;
    };
    let (cc, w) = core_bound_shape(inp);
    let baseline_mb = inp.ram.base_mb + inp.ram.per_sample_mb * inp.n_samples as f64;
    let avail_mb = budget as f64 / 1e6
        - baseline_mb
        - (inp.ram.per_contig_mb + w as f64 * inp.ram.reader_cost_mb(inp.n_samples)) * cc as f64;
    // MB of RAM per MB of chunk: the readers' working chunks plus the bounded
    // channel and backlog, exactly the chunk-proportional terms of `memory_fits`.
    let mut in_flight = in_flight_budget_bytes(1_000_000, w);
    if byte_units {
        in_flight = in_flight - pending_budget_bytes(1_000_000)
            + unit_backlog_bytes(1_000_000, w, 1_000_000);
    }
    let slots = inp.ram.kappa * w as f64 + in_flight as f64 / 1e6;
    let chunk_mb = avail_mb / (cc as f64 * slots);
    if chunk_mb.is_nan() || chunk_mb <= 0.0 {
        return floor;
    }
    let variants = (chunk_mb * 1e6 / per_variant_bytes.max(1) as f64).floor();
    (variants.min(max_chunk as f64) as usize).clamp(floor, max_chunk)
}

/// Cores left after the planned concurrency's executors and readers.
///
/// Sizes the merge tail — `merge.rs`'s var_key gather pool and
/// `dense_merge`'s bit-transpose — which runs per contig once its pipeline
/// drains. Both backends use this so the tail is sized against the
/// concurrency actually dispatched, not against a different planner's
/// hypothetical one.
///
/// Floors at 1: `rayon::ThreadPoolBuilder::num_threads(0)` means "use the
/// global default", not "no threads", so returning 0 here would silently
/// oversubscribe rather than serialize.
pub fn processing_threads_for(usable_cores: usize, cc: usize, w: usize) -> usize {
    usable_cores.saturating_sub(cc * (1 + w)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w1_inputs(n_samples: usize, cores: usize, mem: u64) -> PlanInputs {
        PlanInputs {
            usable_cores: cores,
            n_contigs: 1,
            n_samples,
            chunk_bytes: 0,
            max_mem_bytes: Some(mem),
            concurrent_chroms: None,
            reader_workers: None,
            ram: RamLaw::VCF,
            units: None,
        }
    }

    /// Plan end-to-end the way the writer does: derive the chunk, then plan.
    fn w1_plan(mut inp: PlanInputs, ploidy: usize) -> (usize, Result<ShardedPlan, PlanError>) {
        let per_variant = (2 * inp.n_samples * ploidy / 8) as u64;
        let chunk = derive_chunk_size(&inp, per_variant, 25_000, false);
        inp.chunk_bytes = chunk as u64 * per_variant;
        (chunk, plan_sharded(inp))
    }

    fn svar2_inputs(threads: usize, n_contigs: usize, max_mem_bytes: Option<u64>) -> PlanInputs {
        PlanInputs {
            usable_cores: threads,
            n_contigs,
            n_samples: 3_202,
            chunk_bytes: 40_000_000,
            max_mem_bytes,
            concurrent_chroms: None,
            reader_workers: None,
            ram: RamLaw::VCF,
            units: None,
        }
    }

    fn direct_inputs(threads: usize, n_contigs: usize) -> Svar2DirectInputs {
        Svar2DirectInputs {
            threads,
            n_contigs,
            concurrent_chroms: None,
            max_mem_bytes: None,
            available_bytes: Some(400 << 30),
            baseline_bytes: 1 << 30,
            floor_bytes: 1 << 30,
        }
    }

    #[test]
    fn band_len_takes_the_tiles_that_fit() {
        let t = |gather, encoded| TileCost { gather, encoded };
        let tiles = [t(10, 20), t(5, 5), t(100, 1), t(1, 1)];
        assert_eq!(band_len(&tiles, 0, 0), 1);
        assert_eq!(band_len(&tiles, 0, 39), 1);
        assert_eq!(band_len(&tiles, 0, 40), 2);
        assert_eq!(band_len(&tiles, 1, 40), 1);
        assert_eq!(band_len(&tiles, 0, 140), 2);
        assert_eq!(band_len(&tiles, 0, 141), 3);
        assert_eq!(band_len(&tiles, 0, u64::MAX), 4);
        assert_eq!(band_len(&[], 0, 100), 1);
        assert_eq!(band_len(&[t(1, 0); 100], 0, u64::MAX), 64);
        assert_eq!(band_len(&[t(u64::MAX, u64::MAX); 3], 5, u64::MAX - 1), 1);
    }

    #[test]
    fn svar2_direct_plan_runs_up_to_eight_contigs() {
        let cc = |t, n| {
            plan_svar2_direct(&direct_inputs(t, n), false)
                .unwrap()
                .concurrent_small
        };
        assert_eq!((cc(1, 22), cc(3, 22), cc(8, 22), cc(64, 22)), (1, 3, 8, 8));
        assert_eq!((cc(64, 2), cc(64, 0)), (2, 1));
    }

    #[test]
    fn svar2_direct_plan_budget() {
        // Unset: min(16 GiB, available / 4, detected), less the baseline.
        let p = plan_svar2_direct(&direct_inputs(2, 2), false).unwrap();
        assert_eq!(p.band_budget, (15 << 30) / 2);
        let inp = Svar2DirectInputs {
            available_bytes: Some(20 << 30),
            ..direct_inputs(1, 1)
        };
        assert_eq!(plan_svar2_direct(&inp, false).unwrap().band_budget, 4 << 30);
        let inp = Svar2DirectInputs {
            max_mem_bytes: Some(3 << 30),
            ..direct_inputs(1, 1)
        };
        assert_eq!(plan_svar2_direct(&inp, false).unwrap().band_budget, 2 << 30);
        // Set: the whole of max_mem, past 16 GiB too.
        let inp = Svar2DirectInputs {
            max_mem_bytes: Some(101 << 30),
            ..direct_inputs(1, 1)
        };
        let p = plan_svar2_direct(&inp, true).unwrap();
        assert_eq!(p.band_budget, 100 << 30);
    }

    #[test]
    fn svar2_direct_plan_refuses_only_under_the_floor() {
        let at = |max| Svar2DirectInputs {
            max_mem_bytes: Some(max),
            ..direct_inputs(8, 22)
        };
        // Room for three floors: three contigs.
        let p = plan_svar2_direct(&at(4 << 30), true).unwrap();
        assert_eq!((p.concurrent_small, p.band_budget), (3, 1 << 30));
        let p = plan_svar2_direct(&at(2 << 30), true).unwrap();
        assert_eq!(p.concurrent_small, 1);
        let e = plan_svar2_direct(&at((2 << 30) - 1), true).unwrap_err();
        assert!(e.to_string().contains("max_mem"), "{e}");
        assert_eq!(
            plan_svar2_direct(&at(1), false).unwrap().concurrent_small,
            1
        );
        let asked = Svar2DirectInputs {
            concurrent_chroms: Some(4),
            ..at(4 << 30)
        };
        assert!(plan_svar2_direct(&asked, true).is_err());
        assert_eq!(
            plan_svar2_direct(&asked, false).unwrap().concurrent_small,
            4
        );
    }

    #[test]
    fn svar2_plan_converts_contigs_concurrently() {
        let cc = |t, n| {
            plan_svar2(&svar2_inputs(t, n, None), false)
                .unwrap()
                .concurrent_chroms
        };
        // Issue #266: 8 threads over 22 contigs ran one contig at a time.
        assert_eq!(cc(8, 22), 4);
        assert_eq!((cc(1, 22), cc(2, 22), cc(3, 22), cc(4, 22)), (1, 1, 1, 2));
        assert_eq!(cc(64, 22), 22);
        assert_eq!(cc(64, 0), 1);
    }

    #[test]
    fn svar2_plan_stays_within_threads() {
        for t in 2..80 {
            for n in [1, 2, 5, 22] {
                let p = plan_svar2(&svar2_inputs(t, n, None), false).unwrap();
                assert!(p.concurrent_chroms + p.encode_threads <= t, "{t} {n} {p:?}");
            }
        }
    }

    #[test]
    fn svar2_plan_lowers_concurrency_to_fit_memory() {
        let free = plan_svar2(&svar2_inputs(16, 22, None), true).unwrap();
        let tight = plan_svar2(&svar2_inputs(16, 22, Some(3_000_000_000)), true).unwrap();
        assert_eq!(free.concurrent_chroms, 8);
        assert!((1..8).contains(&tight.concurrent_chroms), "{tight:?}");
    }

    #[test]
    fn svar2_plan_refuses_only_a_requested_budget_or_concurrency() {
        let tiny = svar2_inputs(16, 22, Some(1_000_000));
        assert!(plan_svar2(&tiny, true).is_err());
        assert_eq!(plan_svar2(&tiny, false).unwrap().concurrent_chroms, 1);
        let asked = PlanInputs {
            concurrent_chroms: Some(6),
            ..tiny
        };
        assert!(plan_svar2(&asked, false).is_err());
        let asked = PlanInputs {
            max_mem_bytes: None,
            ..asked
        };
        assert_eq!(plan_svar2(&asked, false).unwrap().concurrent_chroms, 6);
    }

    #[test]
    fn derived_chunk_gives_core_bound_readers_at_1m_samples() {
        // 1M samples, 120 cores (119 usable), 1 TB: pool = 119 - 30 = 89, one
        // contig => w_core = 88. The fixed 25k chunk planned w=8 here.
        let (chunk, plan) = w1_plan(w1_inputs(1_000_000, 119, 1_000_000_000_000), 2);
        let plan = plan.unwrap();
        assert_eq!(plan.reader_workers, 88);
        assert!((256..25_000).contains(&chunk), "chunk={chunk}");
    }

    #[test]
    fn fixed_25k_chunk_caps_readers_at_biobank_width() {
        // The pre-derivation behaviour this change replaces: 25k variants at
        // 500 KB/variant is a 12.5 GB chunk, so 1 TB affords only w = 8.
        let mut inp = w1_inputs(1_000_000, 119, 1_000_000_000_000);
        inp.chunk_bytes = 25_000 * 500_000;
        assert_eq!(plan_sharded(inp).unwrap().reader_workers, 8);
    }

    #[test]
    fn derived_chunk_fixes_issue_249_config() {
        // 535,662 samples, threads=62 (61 usable), 467 GiB.
        let (chunk, plan) = w1_plan(w1_inputs(535_662, 61, 467 * (1u64 << 30)), 2);
        let plan = plan.unwrap();
        assert!(plan.reader_workers >= 40, "w={}", plan.reader_workers);
        assert_eq!(plan.reader_workers, 44);
        assert!(chunk >= 256);
    }

    #[test]
    fn derived_chunk_is_capped_when_memory_is_plentiful() {
        assert_eq!(
            derive_chunk_size(&w1_inputs(1_000, 8, 1u64 << 40), 500, 25_000, false),
            25_000
        );
        let mut inp = w1_inputs(1_000, 8, 1u64 << 40);
        inp.max_mem_bytes = None;
        assert_eq!(derive_chunk_size(&inp, 500, 25_000, false), 25_000);
    }

    #[test]
    fn derived_chunk_floors_when_budget_is_tiny() {
        let inp = w1_inputs(1_000_000, 119, 12_000_000_000);
        assert_eq!(
            derive_chunk_size(&inp, 500_000, 25_000, false),
            MIN_DERIVED_CHUNK
        );
    }

    #[test]
    fn over_budget_explicit_reader_workers_is_refused_not_shrunk() {
        let mut inp = w1_inputs(1_000_000, 119, 50_000_000_000);
        inp.reader_workers = Some(88);
        let (_, plan) = w1_plan(inp, 2);
        assert!(matches!(plan, Err(PlanError::InsufficientMemory { .. })));
    }

    #[test]
    fn explicit_reader_workers_that_fit_are_honoured_by_the_derived_chunk() {
        let mut inp = w1_inputs(1_000_000, 119, 1_000_000_000_000);
        inp.reader_workers = Some(40);
        let (_, plan) = w1_plan(inp, 2);
        assert_eq!(plan.unwrap().reader_workers, 40);
    }

    #[test]
    fn test_low_end_one_chrom_min_htslib() {
        assert_eq!(
            plan_thread_budget(4, 8),
            ThreadPlan {
                concurrent_chroms: 1,
                htslib_threads: 1,
                processing_threads: 1,
            }
        );
    }

    #[test]
    fn test_single_core_machine() {
        assert_eq!(
            plan_thread_budget(1, 22),
            ThreadPlan {
                concurrent_chroms: 1,
                htslib_threads: 1,
                processing_threads: 1,
            }
        );
    }

    #[test]
    fn test_high_end_fans_out_and_clamps_htslib() {
        assert_eq!(
            plan_thread_budget(65, 22),
            ThreadPlan {
                concurrent_chroms: 10,
                htslib_threads: 2,
                processing_threads: 4,
            }
        );
    }

    #[test]
    fn test_concurrency_capped_by_chrom_count() {
        // Many cores but only 2 chroms → at most 2 concurrent.
        let plan = plan_thread_budget(64, 2);
        assert_eq!(plan.concurrent_chroms, 2);
        assert!(
            plan.htslib_threads >= MIN_HTSLIB_THREADS && plan.htslib_threads <= MAX_HTSLIB_THREADS
        );
    }

    #[test]
    fn test_htslib_never_exceeds_max() {
        // Huge core count, 1 chrom → htslib clamped at MAX_HTSLIB_THREADS.
        assert_eq!(
            plan_thread_budget(256, 1).htslib_threads,
            MAX_HTSLIB_THREADS
        );
    }

    #[test]
    fn test_high_end_single_chrom_uses_raised_htslib_cap() {
        // 33 cores → usable 32; 1 chrom → concurrent 1; cores_per_chrom 32;
        // htslib_unclamped = 32 - 4 = 28, clamped to [2, MAX_HTSLIB_THREADS=8] → 8.
        let plan = plan_thread_budget(33, 1);
        assert_eq!(plan.concurrent_chroms, 1);
        assert_eq!(plan.htslib_threads, 8);
    }

    #[test]
    fn test_processing_threads_absorb_idle_cores() {
        // 33 cores → usable 32; 1 chrom → concurrent 1; htslib 8 (Task 1 cap).
        // active = 1 * (PIPELINE_THREADS_PER_CHROM(4) + 8) = 12.
        // processing = max(1, 32 - 12) = 20.
        let plan = plan_thread_budget(33, 1);
        assert_eq!(plan.processing_threads, 20);
    }

    #[test]
    fn test_processing_threads_floored_at_one_when_saturated() {
        // 65 cores → usable 64; 22 chroms → concurrent 10; htslib 2.
        // active = 10 * (4 + 2) = 60. processing = max(1, 64 - 60) = 4.
        assert_eq!(plan_thread_budget(65, 22).processing_threads, 4);
        // Fully saturated: 7 cores → usable 6 == MIN_THREADS_PER_CHROM → high-end branch
        // (boundary: 6 < 6 is false), 1 chrom, htslib = clamp(6-4, 2, 8) = 2.
        // active = 1*(4+2)=6. processing = max(1, 6-6) = 1 (floored).
        assert_eq!(plan_thread_budget(7, 1).processing_threads, 1);
    }

    // 48 cores -> 47 usable. pool = 47 - ceil(47/4) = 47 - 12 = 35.
    // reader_workers is explicit (Some(2)), so cc seeds from the caller's
    // own w, not W_TARGET (Finding 2, issue #169 review): cc_cap = 35 /
    // (1+2) = 11. n_contigs=22 doesn't bind (11 < 22), so cc = 11.
    // max_mem_bytes is None, so memory_fits always succeeds and w=2 is
    // honoured as-is. The OLD planner (before this task) returned 15 here
    // (core-bound via `usable/(1+w)`, no merge-tail reserve).
    #[test]
    fn core_bound_concurrency() {
        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 47,
            n_contigs: 22,
            n_samples: 4_000,
            chunk_bytes: 10_937_000,
            max_mem_bytes: None,
            reader_workers: Some(2),
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert_eq!(
            plan,
            ShardedPlan {
                concurrent_chroms: 11,
                reader_workers: 2
            }
        );
    }

    // Fewer contigs than the concurrency cap allows: never spawn a pipeline
    // with no contig. pool = 47 - ceil(47/4) = 35; reader_workers is
    // explicit (Some(2)), so cc_cap = 35/(1+2) = 11 > n_contigs=2, so
    // n_contigs binds instead. Unconstrained by memory (max_mem_bytes:
    // None).
    #[test]
    fn contig_count_bounds_concurrency() {
        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 47,
            n_contigs: 2,
            n_samples: 4_000,
            chunk_bytes: 10_937_000,
            max_mem_bytes: None,
            reader_workers: Some(2),
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert_eq!(
            plan,
            ShardedPlan {
                concurrent_chroms: 2,
                reader_workers: 2
            }
        );
    }

    // The memory constraint must actually bind, or it is decoration.
    // S=500,000, ploidy 2, no FORMAT fields, chunk_size 25,000, reader_workers
    // explicit (Some(2)), re-derived for the memory law now including
    // `in_flight_budget_bytes`:
    //   chunk_bytes = 25_000 * (500_000*2/8) = 3.125e9 B = 3125 MB
    //   baseline    = 457.259 + 0.011017*500_000            =  5965.963 MB
    //   kappa*w*chunk_MB (w=2) = 6.105786*2*3125            = 38161.164 MB
    //   in_flight(w=2) = 8*3125 + 2*2*3125 = 25000 + 12500  = 37500     MB
    //   per-contig  = 111.426 + 38161.164 + 37500           = 75772.590 MB
    //   cc=3: needed = 5965.963 + 3*75772.590 = 233283.733 MB > 200,000 -> fails
    //   cc=2: needed = 5965.963 + 2*75772.590 = 157511.143 MB <= 200,000 -> fits
    // reader_workers is explicit (Some(2)): cc_cap = pool/(1+w) = 35/3 = 11,
    // so the scan starts at cc=min(22,11)=11 and the shrink loop gives back
    // contigs until it fits at cc=2 -- the huge in-flight term at this chunk
    // size dominates regardless of where the scan starts, since per-contig
    // cost here does not depend on cc.
    #[test]
    fn memory_bound_beats_core_bound_at_biobank_scale() {
        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 47,
            n_contigs: 22,
            n_samples: 500_000,
            chunk_bytes: 3_125_000_000,
            max_mem_bytes: Some(200_000 * 1_000_000),
            reader_workers: Some(2),
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert_eq!(
            plan,
            ShardedPlan {
                concurrent_chroms: 2,
                reader_workers: 2
            }
        );
    }

    // An explicit `concurrent_chroms` is the caller's, so a roomy budget must
    // return it verbatim rather than the planner's own preference. Asking for
    // fewer contigs than the planner would choose is the interesting
    // direction: a plan that quietly raised it would oversubscribe a caller
    // who lowered it on purpose.
    #[test]
    fn explicit_concurrent_chroms_is_returned_verbatim() {
        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: Some(2),
            usable_cores: 47,
            n_contigs: 22,
            n_samples: 1_000,
            chunk_bytes: 1_000_000,
            max_mem_bytes: None,
            reader_workers: None,
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert_eq!(plan.concurrent_chroms, 2);
        assert!(plan.reader_workers >= 1);
    }

    // `cc` and `w` together, both explicit: neither may be adjusted to
    // accommodate the other.
    #[test]
    fn explicit_concurrent_chroms_and_reader_workers_are_both_honoured() {
        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: Some(3),
            usable_cores: 47,
            n_contigs: 22,
            n_samples: 1_000,
            chunk_bytes: 1_000_000,
            max_mem_bytes: None,
            reader_workers: Some(5),
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert_eq!(plan.concurrent_chroms, 3);
        assert_eq!(plan.reader_workers, 5);
    }

    // The contract this whole field exists for: an explicit `cc` that does not
    // fit `max_mem` is REFUSED, not silently shrunk. Before it was planned
    // here it was stamped onto the plan afterwards in `lib.rs`, which skipped
    // the memory check entirely -- an explicit `cc` could blow the budget with
    // no error and no warning.
    #[test]
    fn explicit_concurrent_chroms_that_busts_the_budget_is_refused() {
        let err = plan_sharded(PlanInputs {
            concurrent_chroms: Some(16),
            usable_cores: 47,
            n_contigs: 22,
            n_samples: 500_000,
            chunk_bytes: 3_125_000_000,
            max_mem_bytes: Some(64_000 * 1_000_000),
            reader_workers: None,
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap_err();
        match err {
            PlanError::InsufficientMemory {
                needed_mb,
                budget_mb,
                ..
            } => assert!(needed_mb > budget_mb),
        }
    }

    // The same budget with the planner choosing must SUCCEED -- otherwise the
    // test above would prove only that the budget is impossible, not that the
    // explicit request is what broke it.
    #[test]
    fn the_same_budget_is_plannable_without_the_explicit_request() {
        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 47,
            n_contigs: 22,
            n_samples: 500_000,
            chunk_bytes: 3_125_000_000,
            max_mem_bytes: Some(64_000 * 1_000_000),
            reader_workers: None,
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert!(plan.concurrent_chroms < 16);
    }

    // A budget below the cohort baseline cannot fit even one contig. Failing
    // loudly beats planning cc=0 (which dispatches nothing and "succeeds"
    // with an empty store) or cc=1 (which OOMs). Assertions are formula-
    // agnostic (they just check the baseline-dominated shape of the error),
    // so they hold unchanged under the new law.
    #[test]
    fn budget_below_baseline_is_an_error() {
        let err = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 47,
            n_contigs: 22,
            n_samples: 500_000,
            chunk_bytes: 3_125_000_000,
            max_mem_bytes: Some(5_000 * 1_000_000),
            reader_workers: Some(2),
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap_err();
        match err {
            PlanError::InsufficientMemory {
                needed_mb,
                budget_mb,
                baseline_mb,
                ..
            } => {
                assert!(needed_mb > budget_mb);
                assert!((budget_mb - 5_000.0).abs() < 1.0);
                assert!(budget_mb < baseline_mb);
            }
        }
    }

    // This budget (1 MB) is far below the cohort baseline (468.28 MB), so
    // `chunk_size` is powerless here -- only `max_mem` or a smaller cohort
    // can help. The message must say so, and must NOT claim `chunk_size`
    // would help (that would be actionable-sounding but false in this
    // regime).
    #[test]
    fn insufficient_memory_message_names_remedies() {
        let err = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 47,
            n_contigs: 1,
            n_samples: 1_000,
            chunk_bytes: 1_000,
            max_mem_bytes: Some(1_000_000), // 1 MB -- far below the cohort baseline
            reader_workers: Some(2),
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("max_mem"), "message = {msg:?}");
        assert!(
            !msg.contains("chunk_size"),
            "chunk_size cannot help when the budget is below baseline; \
             message = {msg:?}"
        );
    }

    // The budget-above-baseline-but-below-needed case is the one where
    // `chunk_size` genuinely IS an actionable remedy alongside `max_mem`, so
    // the message must still offer both there.
    #[test]
    fn insufficient_memory_message_names_both_remedies_when_baseline_fits() {
        let err = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 47,
            n_contigs: 1,
            n_samples: 1_000,
            chunk_bytes: 10_000_000,
            max_mem_bytes: Some(1_200_000_000), // covers baseline (468.28 MB), not per-contig
            reader_workers: Some(16),
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("raise max_mem or lower chunk_size"),
            "message = {msg:?}"
        );
    }

    // Degenerate hardware must still produce a runnable plan.
    #[test]
    fn single_core_single_contig_still_runs() {
        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 1,
            n_contigs: 1,
            n_samples: 250,
            chunk_bytes: 64_000,
            max_mem_bytes: None,
            reader_workers: Some(4),
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert_eq!(
            plan,
            ShardedPlan {
                concurrent_chroms: 1,
                reader_workers: 4
            }
        );
    }

    // Zero contigs is a caller bug, not a plan: clamp rather than divide by it.
    #[test]
    fn zero_contigs_clamps_to_one() {
        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 47,
            n_contigs: 0,
            n_samples: 250,
            chunk_bytes: 64_000,
            max_mem_bytes: None,
            reader_workers: Some(2),
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert_eq!(
            plan,
            ShardedPlan {
                concurrent_chroms: 1,
                reader_workers: 2
            }
        );
    }

    // Per-contig memory is now
    //   per_contig_mb + kappa*w*chunk_MB + in_flight_MB(w)
    // where in_flight_MB = pending ceiling (8 chunks, enforced by
    // `Frontier`) + tx_res channel capacity (2*w chunks, enforced by the
    // bounded channel). The kappa term is linear in `w` (it was
    // kappa*(w + (w-1)) before #169) and carries the readers' own `w` working
    // chunks, so those are not double-counted below.
    // n_samples=1_000, chunk_bytes=10_000_000 (10 MB), against the
    // 2026-08-11 RamLaw::VCF envelope:
    //   baseline   = 457.259 + 0.011017*1_000  =  468.276 MB
    //   in_flight  = 8*10 + 2*w*10             =   80 + 20w MB
    //   per-contig = 111.426 + 61.05786*w + 80 + 20w = 191.426 + 81.05786*w
    //     w=3  ->  191.426 +  243.174 =  434.600 MB -> needs  902.876 MB
    //     w=16 ->  191.426 + 1296.926 = 1488.352 MB -> needs 1956.628 MB
    //   budget = 1_200 MB at cc=1: fits w=3, rejects w=16.
    #[test]
    fn a_high_worker_count_can_exceed_a_budget_a_lower_one_fits() {
        let inp = PlanInputs {
            concurrent_chroms: None,
            usable_cores: 47,
            n_contigs: 1,
            n_samples: 1_000,
            chunk_bytes: 10_000_000,
            max_mem_bytes: Some(1_200_000_000),
            reader_workers: Some(16),
            ram: RamLaw::VCF,
            units: None,
        };
        assert!(matches!(
            plan_sharded(inp),
            Err(PlanError::InsufficientMemory { .. })
        ));
        assert_eq!(
            plan_sharded(PlanInputs {
                concurrent_chroms: None,
                reader_workers: Some(3),
                ..inp
            })
            .unwrap(),
            ShardedPlan {
                concurrent_chroms: 1,
                reader_workers: 3,
            }
        );
    }

    #[test]
    fn ram_law_vcf_reproduces_the_fitted_coefficients() {
        // Re-derived for the 2026-08-11 envelope refit (issue #158). See
        // docs/superpowers/plans/results/2026-08-11-vcf-ram-law-crossed.md --
        // reproduce with (paths matter: `BACKEND_SWEEPS["vcf"]` pools all
        // seven VCF sweep families, so pointing this at a directory holding
        // OTHER sweeps too would silently fit a different law):
        //
        //   D=docs/superpowers/plans/results/2026-08-11-vcf-ram-law-crossed-data
        //   pixi run python -m scripts.bench_svar2.fit_ram \
        //     --results $D --plans $D --manifests $D/manifests \
        //     --backend vcf --margin 1.25
        assert_eq!(RamLaw::VCF.base_mb, 457.25887672659735);
        assert_eq!(RamLaw::VCF.per_sample_mb, 0.011017408281198566);
        assert_eq!(RamLaw::VCF.per_contig_mb, 111.42612019477279);
        assert_eq!(RamLaw::VCF.kappa, 6.105786273211022);
    }

    #[test]
    // The whole point is asserting on RamLaw::VCF's const fields, so clippy
    // sees a compile-time-constant condition; that's the guard, not a bug.
    #[allow(clippy::assertions_on_constants)]
    fn ram_law_vcf_is_a_usable_law() {
        // Guards against a placeholder shipping: a zero kappa would make the
        // memory bound vacuous and silently restore unbounded planning.
        assert!(RamLaw::VCF.kappa > 0.0, "kappa must be positive");
        assert!(RamLaw::VCF.base_mb > 0.0, "baseline must be positive");
        assert!(RamLaw::VCF.per_sample_mb >= 0.0);
        // Measured by the 2026-08-11 crossed sweep, which varied
        // concurrent_chroms at fixed (S, chunk_size) for the first time on
        // this backend. A refit that drops it back to zero has silently
        // discarded the per-contig staging cost and restored the
        // under-prediction #158 was opened about.
        assert!(
            RamLaw::VCF.per_contig_mb > 0.0,
            "VCF's per-contig term is measured, not optional"
        );
    }

    #[test]
    fn the_monolithic_fallback_never_costs_more_than_the_sharded_plan_billed() {
        // `plan_sharded` bills a contig `1 + w` cores (executor + readers) and
        // sizes `concurrent_chroms` against that. A contig that falls back to
        // the monolithic reader runs an executor, ONE reader thread, and
        // `fallback_htslib_threads(w)` decode threads -- which must fit inside
        // the same bill, or the fallback oversubscribes a concurrency that was
        // never planned for it (#152).
        for w in 1..=64 {
            let billed = 1 + w;
            let spent = 1 + 1 + fallback_htslib_threads(w);
            assert!(
                spent <= billed,
                "w={w}: monolithic fallback spends {spent} of {billed} billed cores"
            );
        }
        // And it spends the whole bill rather than leaving decode threads on
        // the table: the fallback is not meant to be slower than it was paid
        // for.
        assert_eq!(fallback_htslib_threads(8), 7);
        // `w = 1` leaves nothing for a decode pool. 0 is "htslib default", not
        // an error -- see `vcf_reader::zero_htslib_threads_opens_without_a_decode_pool`.
        assert_eq!(fallback_htslib_threads(1), 0);
        assert_eq!(fallback_htslib_threads(0), 0);
    }

    #[test]
    fn processing_threads_for_returns_the_cores_left_after_executors_and_readers() {
        // 47 usable, 11 contigs at (1 executor + 3 readers) = 44 spent, 3 left.
        assert_eq!(processing_threads_for(47, 11, 3), 3);
        // PGEN shape: w = 1, so each contig costs 2.
        assert_eq!(processing_threads_for(47, 22, 1), 3);
    }

    #[test]
    fn processing_threads_for_floors_at_one_when_oversubscribed() {
        // Never 0: the merge tail must always get a usable thread count, and a
        // rayon pool of 0 threads panics at build time.
        assert_eq!(processing_threads_for(4, 8, 3), 1);
        assert_eq!(processing_threads_for(1, 1, 1), 1);
    }

    #[test]
    // The whole point is asserting on RamLaw::PGEN's const fields, so clippy
    // sees a compile-time-constant condition; that's the guard, not a bug.
    #[allow(clippy::assertions_on_constants)]
    fn ram_law_pgen_is_a_usable_law() {
        // Guards against a placeholder shipping: a zero kappa would make the
        // memory bound vacuous and silently restore the unbounded planning
        // this whole change exists to remove.
        // kappa is retired for the native decoder; the per-reader term must
        // be what keeps the bound from going vacuous.
        assert!(
            RamLaw::PGEN.reader_mb > 0.0,
            "per-reader term must be positive"
        );
        assert!(RamLaw::PGEN.reader_per_sample_mb > 0.0);
        assert!(RamLaw::PGEN.base_mb > 0.0, "baseline must be positive");
        assert!(RamLaw::PGEN.per_sample_mb >= 0.0);
        // The PGEN law FITTED this term (0.0 would mean "not fitted for
        // this backend" -- true of neither law since the 2026-08-11 VCF
        // refit, see `ram_law_vcf_is_a_usable_law` below). A refit that
        // drops it back to zero here has silently discarded the per-contig
        // staging cost the 2026-08-08 crossed sweep measured.
        assert!(
            RamLaw::PGEN.per_contig_mb > 0.0,
            "PGEN's per-contig term is measured, not optional"
        );
    }

    /// Native SVAR3 `from_pgen` peak RSS, one contig:
    /// `(n_samples, n_dosage_fields, max_tile_records, reader_workers,
    /// peak_rss_gb)`. n1M: 143,220 variants, `chunk_size = 536`, one tile at
    /// 1 Mb; n100k: 71,751 variants, `chunk_size = 5368`. Dummy dosage corpora
    /// (`plink2 --dummy 100000 7000 acgt dosage-freq=0.5`, one `self` dosage
    /// field, planned `chunk_size = 214`): 7,000 variants in ONE tile, and the
    /// same 7,000 variants spread over two 1 Mb tiles (3,509 in the busiest).
    /// Saved as `results/pgen_*.json`; `w` is the planner's `reader_workers`
    /// for `threads = 4, 8, 16, 32, 64, 120`.
    const PGEN_MEASURED: [(usize, usize, usize, usize, f64); 15] = [
        (1_000_000, 0, 143_220, 1, 5.49),
        (1_000_000, 0, 143_220, 10, 5.75),
        (1_000_000, 0, 143_220, 22, 6.48),
        (1_000_000, 0, 143_220, 46, 7.37),
        (1_000_000, 0, 143_220, 88, 9.95),
        (100_000, 0, 71_751, 1, 0.78),
        (100_000, 0, 71_751, 4, 0.89),
        (100_000, 0, 71_751, 22, 1.20),
        (100_000, 0, 71_751, 88, 2.15),
        (100_000, 1, 7_000, 1, 5.64),
        (100_000, 1, 7_000, 22, 10.67),
        (100_000, 1, 7_000, 88, 24.56),
        (100_000, 1, 3_509, 1, 4.07),
        (100_000, 1, 3_509, 22, 6.99),
        (100_000, 1, 3_509, 88, 11.21),
    ];

    /// Stand-in for `sample_sparse_slot_bytes` on the measured corpora (1kGP-shaped
    /// spectrum): the worst of 16 windows of the real n100k_1Mb file has a mean of
    /// 1,886 B of carrier payload per variant plus the two sets' fixed bytes at
    /// N = 100k; payload scales with N at a fixed spectrum.
    fn corpus_sample(n: usize) -> Vec<f64> {
        vec![1_886.0 * n as f64 / 100_000.0 + 2.0 * crate::types::HAPSET_FIXED_BYTES as f64]
    }

    /// What the planner is given on the SVAR3 `from_pgen` path: the real
    /// `plan_chunk_and_workers`, `per_variant_bytes` and `RamLaw::pgen`, ploidy
    /// 2, byte-sized units, one contig of `contig_records` records of which
    /// `tile_records` are in the busiest tile. `chunk` is the chunk size in
    /// variants (`None`: derived against `mem`, capped at `max_chunk`).
    #[allow(clippy::too_many_arguments)]
    fn svar3_pgen_plan(
        n: usize,
        n_format: usize,
        cores: usize,
        mem: Option<u64>,
        w: Option<usize>,
        chunk: Option<usize>,
        max_chunk: usize,
        contig_records: usize,
        tile_records: usize,
    ) -> Result<(usize, ShardedPlan), PlanError> {
        let requested = crate::tuning::TuningIn {
            reader_workers: w,
            ..Default::default()
        };
        crate::svar3::py::plan_chunk_and_workers(
            cores,
            1,
            n,
            pgen_slot_variant_bytes(n, 2, n_format, Some(&corpus_sample(n))),
            mem,
            &requested,
            chunk,
            max_chunk,
            Some(contig_records),
            RamLaw::pgen(n_format, n, tile_records as u64),
            true,
        )
        .map(|(chunk, _, plan)| (chunk, plan))
    }

    /// `(chunk_size, max_chunk, contig_records)` of the corpus with `n` samples.
    fn pgen_corpus(n: usize, n_format: usize) -> (usize, usize, usize) {
        match (n, n_format) {
            (1_000_000, 0) => (536, 536, 143_220),
            (100_000, 0) => (5368, 5368, 71_751),
            (100_000, 1) => (214, 214, 7_000),
            _ => unreachable!(),
        }
    }

    /// `needed_mb` of the real planner for a point, refusing a 1 MB budget.
    fn pgen_needed_mb(n: usize, nf: usize, tile: usize, w: usize) -> f64 {
        let (chunk, max_chunk, records) = pgen_corpus(n, nf);
        let plan = svar3_pgen_plan(
            n,
            nf,
            120,
            Some(1_000_000),
            Some(w),
            Some(chunk),
            max_chunk,
            records,
            tile,
        );
        let Err(PlanError::InsufficientMemory { needed_mb, .. }) = plan else {
            panic!("a 1 MB budget must be refused (n={n}, w={w})");
        };
        needed_mb
    }

    /// OLS slope of RSS (MB) on `w` over the measured points of one corpus.
    fn pgen_measured_slope_mb_per_reader(n: usize, n_format: usize, tile: usize) -> f64 {
        let pts: Vec<(f64, f64)> = PGEN_MEASURED
            .iter()
            .filter(|p| p.0 == n && p.1 == n_format && p.2 == tile)
            .map(|p| (p.3 as f64, p.4 * 1e3))
            .collect();
        let m = pts.len() as f64;
        let (mx, my) = (
            pts.iter().map(|p| p.0).sum::<f64>() / m,
            pts.iter().map(|p| p.1).sum::<f64>() / m,
        );
        let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
        let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
        sxy / sxx
    }

    #[test]
    fn pgen_law_over_predicts_measured_svar3_rss_by_1_5x() {
        // Through the real planner (`memory_fits` via `plan_sharded`): a 1 MB
        // budget is refused with the `needed_mb` of the cheapest shape at this
        // explicit `w`.
        for (n, nf, tile, w, gb) in PGEN_MEASURED {
            let needed_mb = pgen_needed_mb(n, nf, tile, w);
            assert!(
                needed_mb >= 1.5 * gb * 1e3,
                "n={n} dosage_fields={nf} tile={tile} w={w}: plan needs {needed_mb:.0} MB < 1.5 x {gb} GB"
            );
        }
    }

    #[test]
    fn pgen_per_reader_term_covers_measured_slope_by_1_5x() {
        for (n, nf, tile) in [(100_000, 0, 71_751), (1_000_000, 0, 143_220)] {
            let slope = pgen_measured_slope_mb_per_reader(n, nf, tile);
            let term = RamLaw::pgen(nf, n, 0).reader_cost_mb(n);
            assert!(
                term >= 1.5 * slope,
                "n={n} nf={nf}: {term} MB < 1.5 x {slope} MB"
            );
        }
    }

    #[test]
    fn pgen_dosage_plan_per_reader_delta_covers_measured_slope_by_1_5x() {
        // Dense chunks are priced per reader slot too, so the dosage per-reader
        // cost is the full plan's per-`w` delta, not `reader_cost_mb` alone.
        for tile in [7_000, 3_509] {
            let slope = pgen_measured_slope_mb_per_reader(100_000, 1, tile);
            let delta =
                (pgen_needed_mb(100_000, 1, tile, 88) - pgen_needed_mb(100_000, 1, tile, 1)) / 87.0;
            assert!(
                delta >= 1.5 * slope,
                "tile={tile}: plan {delta:.0} MB/reader < 1.5 x {slope:.0} MB"
            );
        }
    }

    #[test]
    fn pgen_dosage_residency_is_priced_per_tile_not_per_contig() {
        // Same contig, same records, but spread over more tiles: cheaper.
        let one = pgen_needed_mb(100_000, 1, 7_000, 1);
        let two = pgen_needed_mb(100_000, 1, 3_509, 1);
        assert!(two < one, "{two} !< {one}");
        // A chr22-scale dosage run (1M records, ~20k per 1 Mb tile, N = 500k)
        // must plan on a 1 TB box (0.8 budget), not be refused: priced per
        // contig it needed ~5.5 TB.
        let budget = (0.8 * 1e12) as u64;
        let plan = svar3_pgen_plan(
            500_000,
            1,
            120,
            Some(budget),
            None,
            None,
            214,
            1_000_000,
            20_000,
        );
        let (_, plan) = plan.expect("1M-record dosage chromosome must fit 1 TB");
        assert!(plan.reader_workers >= 1);
    }

    #[test]
    fn refusal_names_tile_size_only_when_tile_residency_drives_it() {
        let refused = |ram: RamLaw| {
            plan_sharded(PlanInputs {
                concurrent_chroms: Some(1),
                usable_cores: 8,
                n_contigs: 1,
                n_samples: 1000,
                chunk_bytes: 1_000_000,
                max_mem_bytes: Some(400_000_000),
                reader_workers: Some(1),
                ram,
                units: None,
            })
            .unwrap_err()
            .to_string()
        };
        let dosage = refused(RamLaw::pgen(1, 100_000, 1_000_000));
        assert!(dosage.contains("tile_size"), "{dosage}");
        assert!(dosage.contains("chunk_size"), "{dosage}");
        let hardcall = refused(RamLaw::pgen(0, 100_000, 1_000_000));
        assert!(!hardcall.contains("tile_size"), "{hardcall}");
    }

    /// The SVAR2 `from_pgen` law: per-reader dense staging, NO tile residency (SVAR2 has
    /// no Tiler), as built in `lib.rs`.
    fn svar2_law(n_format: usize, n: usize) -> RamLaw {
        RamLaw::pgen(n_format, n, 0)
    }

    fn plan_with(
        ram: RamLaw,
        mem: u64,
        w: Option<usize>,
        contig_records: usize,
    ) -> Result<(usize, ShardedPlan), PlanError> {
        crate::svar3::py::plan_chunk_and_workers(
            120,
            1,
            100_000,
            crate::svar3::py::per_variant_bytes(100_000, 2, 1),
            Some(mem),
            &crate::tuning::TuningIn {
                reader_workers: w,
                ..Default::default()
            },
            Some(214),
            214,
            Some(contig_records),
            ram,
            true,
        )
        .map(|(chunk, _, plan)| (chunk, plan))
    }

    fn needed_for(ram: RamLaw, w: usize) -> f64 {
        let Err(PlanError::InsufficientMemory { needed_mb, .. }) =
            plan_with(ram, 1_000_000, Some(w), 7_000)
        else {
            panic!("a 1 MB budget must be refused");
        };
        needed_mb
    }

    #[test]
    fn svar2_dosage_pgen_charges_staging_but_no_tile_residency() {
        // N = 100k, w = 88, one dosage field: dense staging (88 x 134 MB ~ 11.8 GB) is
        // charged, so the plan is above the hardcall-only law ...
        let svar2 = needed_for(svar2_law(1, 100_000), 88);
        let hardcall = needed_for(RamLaw::PGEN, 88);
        assert!(
            svar2 >= hardcall + 11_000.0,
            "{svar2} vs hardcall {hardcall}"
        );
        // ... but below SVAR3's, which also holds an open tile's sites resident.
        let svar3 = needed_for(RamLaw::pgen(1, 100_000, 7_000), 88);
        assert!(svar2 < svar3, "{svar2} !< {svar3}");
    }

    #[test]
    fn svar2_dosage_chromosome_of_a_million_records_plans_on_64_gb() {
        // Priced with a per-contig residency term this was ~1.2 TB and always refused.
        let plan = plan_with(svar2_law(1, 100_000), 64_000_000_000, None, 1_000_000);
        let (_, plan) = plan.expect("1M-record SVAR2 dosage contig must fit 64 GB");
        assert!(plan.reader_workers >= 1);
    }

    #[test]
    fn svar2_refusal_never_mentions_tile_size() {
        let err = plan_with(svar2_law(1, 100_000), 1_000_000_000, Some(88), 1_000_000)
            .expect_err("1 GB cannot hold 88 dense readers");
        assert!(!err.to_string().contains("tile_size"), "{err}");
    }

    #[test]
    fn pvar_buffer_is_priced_per_contig() {
        let base = needed_for(svar2_law(1, 100_000), 1);
        let with = needed_for(svar2_law(1, 100_000).with_pvar_buffer(3_000_000_000), 1);
        assert!((with - base - 3_000.0).abs() < 1.0, "{with} {base}");
    }

    #[test]
    fn pgen_n1m_plan_is_not_throttled_below_the_core_bound() {
        // 120 cores at N = 1M, 200 GB (well under the box's 1 TB): the
        // derived chunk must leave the core-bound reader count affordable.
        let plan = |mem| {
            svar3_pgen_plan(1_000_000, 0, 119, mem, None, None, 536, 143_220, 143_220)
                .unwrap()
                .1
        };
        let planned = plan(Some(200_000_000_000));
        assert_eq!(planned.reader_workers, plan(None).reader_workers);
        assert!(planned.reader_workers >= 88);
    }

    #[test]
    fn pgen_n1m_small_boxes_plan_what_was_measured() {
        // Production budgets `MEM_BUDGET_FRACTION` (0.8) of RAM, so a "16 GiB"
        // box is a 0.8 x 16 GiB budget. 32 usable cores (core bound w = 23),
        // N = 1M. The pgenlib-era baseline (18.4 GB) refused it and gave 32 GiB
        // w = 21, for a job measured at 5.75 GB (w = 10).
        // Mirrors `MEM_BUDGET_FRACTION` in python/genoray/_utils.py (line ~170);
        // tests/test_mem_budget_fraction.py pins the Python value at 0.8.
        const MEM_BUDGET_FRACTION: f64 = 0.8;
        let plan = |gib: u64| {
            let budget = (MEM_BUDGET_FRACTION * (gib << 30) as f64) as u64;
            svar3_pgen_plan(
                1_000_000,
                0,
                32,
                Some(budget),
                None,
                None,
                536,
                143_220,
                143_220,
            )
            .unwrap()
            .1
            .reader_workers
        };
        // Sampled sparse-priced slots (#260): the 16 GiB box reaches the core
        // bound (it was w = 8 when every slot was priced as a dense chunk).
        assert_eq!(plan(16), 23, "16 GiB box");
        assert_eq!(plan(32), 23);
        assert_eq!(plan(64), 23);
    }

    #[test]
    fn pgen_hardcall_slots_are_priced_from_the_worst_sampled_window() {
        let dense = crate::svar3::py::per_variant_bytes(1_000_000, 2, 0);
        let windows = [800.0, 19_000.0, 3_000.0];
        let price = pgen_slot_variant_bytes(1_000_000, 2, 0, Some(&windows));
        // The max window x margin, not the mean.
        assert_eq!(price, (19_000.0 * SPARSE_SLOT_MARGIN) as u64);
        assert!(price < dense / 10);
        // Never above dense; an all-common sample is capped there.
        assert_eq!(
            pgen_slot_variant_bytes(1_000_000, 2, 0, Some(&[dense as f64 * 3.0])),
            dense
        );
        // No sample: dense.
        assert_eq!(pgen_slot_variant_bytes(1_000_000, 2, 0, None), dense);
        assert_eq!(pgen_slot_variant_bytes(1_000_000, 2, 0, Some(&[])), dense);
    }

    #[test]
    fn pgen_dosage_slots_keep_the_dense_price() {
        for n in [1_000usize, 100_000, 1_000_000] {
            // A sample is ignored: dosage chunks are O(N).
            assert_eq!(
                pgen_slot_variant_bytes(n, 2, 1, Some(&[10.0])),
                crate::svar3::py::per_variant_bytes(n, 2, 1)
            );
        }
        let r = pgen_slot_variant_bytes(200_000, 2, 1, None) as f64
            / pgen_slot_variant_bytes(100_000, 2, 1, None) as f64;
        assert!((1.9..=2.1).contains(&r), "{r}");
    }

    #[test]
    fn common_variant_corpus_does_not_plan_more_readers_than_dense_pricing() {
        // An all-common cohort samples at the dense bound, so its plan must be
        // exactly the dense-priced plan (w <= 8 on a 16 GiB box at N = 1M).
        let budget = Some((0.8 * (16u64 << 30) as f64) as u64);
        let dense = crate::svar3::py::per_variant_bytes(1_000_000, 2, 0);
        let plan = |pv: u64| {
            crate::svar3::py::plan_chunk_and_workers(
                32,
                1,
                1_000_000,
                pv,
                budget,
                &crate::tuning::TuningIn::default(),
                None,
                536,
                Some(143_220),
                RamLaw::pgen(0, 1_000_000, 143_220),
                true,
            )
            .unwrap()
            .2
            .reader_workers
        };
        let common = pgen_slot_variant_bytes(1_000_000, 2, 0, Some(&[dense as f64]));
        assert_eq!(common, dense);
        assert_eq!(plan(common), plan(dense));
        assert!(plan(common) <= 8, "{}", plan(common));
        let rare = pgen_slot_variant_bytes(1_000_000, 2, 0, Some(&corpus_sample(1_000_000)));
        assert_eq!(plan(rare), 23);
    }

    #[test]
    fn shared_pack_pool_needs_at_least_one_thread_per_worker() {
        assert_eq!(shared_pack_pool_threads(7, 23), None);
        assert_eq!(shared_pack_pool_threads(1, 30), None);
        assert_eq!(shared_pack_pool_threads(8, 8), Some(8));
        assert_eq!(shared_pack_pool_threads(23, 4), Some(23));
        assert_eq!(shared_pack_pool_threads(1, 1), Some(1));
    }

    #[test]
    fn pgen_memory_bound_actually_binds() {
        // A budget that fits the baseline plus two contigs (with headroom to
        // 2.5, so floor(2.5) = 2 regardless of float representation of the
        // fitted coefficients) must plan 2, not the core bound. Uses
        // RamLaw::PGEN's real coefficients, so it fails if a future refit
        // makes the law nonsensical.
        let chunk_bytes = 100_000_000u64;
        let baseline_mb = RamLaw::PGEN.base_mb + RamLaw::PGEN.per_sample_mb * 1000.0;
        // Must mirror `plan_sharded`'s bracket EXACTLY, including the
        // chunk-independent `per_contig_mb` AND `in_flight_budget_bytes`
        // (backlog ceiling + bounded result channel). Computing only the
        // kappa term here would under-size the budget and silently turn this
        // into a "cc=1" test that still looks like it is asserting 2.
        let per_contig_mb = RamLaw::PGEN.per_contig_mb
            + RamLaw::PGEN.kappa * 1.0 * (chunk_bytes as f64 / 1e6)
            + in_flight_budget_bytes(chunk_bytes, 1) as f64 / 1e6;
        let budget = ((baseline_mb + 2.5 * per_contig_mb) * 1e6) as u64;

        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 64,
            n_contigs: 22,
            n_samples: 1_000,
            chunk_bytes,
            max_mem_bytes: Some(budget),
            reader_workers: Some(1),
            ram: RamLaw::PGEN,
            units: None,
        })
        .unwrap();
        assert_eq!(plan.concurrent_chroms, 2);
    }

    #[test]
    fn pgen_budget_too_small_for_one_contig_is_an_error_not_a_silent_cc_of_one() {
        // Below the baseline + one contig, planning must FAIL. Clamping to
        // cc=1 and proceeding would OOM at the exact scale the budget exists
        // to protect, and would do it after writing a partial store.
        //
        // This budget (1 MB) is far below even the cohort baseline
        // (base_mb + per_sample_mb*1_000_000 ~= 7,631 MB under RamLaw::PGEN),
        // so this exercises the baseline-dominated branch: `chunk_size`
        // cannot help here, only `max_mem` (or a smaller cohort) can.
        let err = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 64,
            n_contigs: 22,
            n_samples: 1_000_000,
            chunk_bytes: 10_000_000_000,
            max_mem_bytes: Some(1_000_000),
            reader_workers: Some(1),
            ram: RamLaw::PGEN,
            units: None,
        })
        .unwrap_err();
        match err {
            PlanError::InsufficientMemory {
                needed_mb,
                budget_mb,
                baseline_mb,
                ..
            } => {
                assert!(
                    needed_mb > budget_mb,
                    "needed {needed_mb} must exceed budget {budget_mb}"
                );
                assert!(budget_mb < baseline_mb, "budget must be baseline-dominated");
            }
        }
        // The message must name the one knob that can actually help here,
        // and must NOT dangle `chunk_size` as a false remedy.
        let msg = err.to_string();
        assert!(msg.contains("max_mem"), "{msg}");
        assert!(!msg.contains("chunk_size"), "{msg}");
    }

    #[test]
    fn plan_sharded_uses_the_supplied_ram_law_not_a_global() {
        // Two identical inputs differing ONLY in the law: a law with twice the
        // per_contig_mb must halve the memory-bound concurrency. If
        // plan_sharded still read module constants, both would return the
        // same cc.
        //
        // chunk_bytes: 0 zeroes both `kappa*w*chunk_MB` and
        // `in_flight_budget_bytes` (`pending_budget_bytes(0) == 0`, and the
        // channel term is chunk_bytes-scaled too), isolating `per_contig_mb`
        // as the only per-contig cost. With chunk_bytes > 0 the fixed
        // backlog/channel budget is the same in both arms, so doubling ONE
        // coefficient (kappa, as the pre-#169 version of this test did) does
        // NOT exactly double the per-contig bracket, and an exact-2x
        // assertion would be unfounded arithmetic; doubling `per_contig_mb`
        // with chunk_bytes=0 keeps the bracket purely proportional.
        //
        // baseline = 1000 + 0*1000 = 1000 MB; headroom = 3000 - 1000 = 2000 MB.
        // pool = reader_pool_cores(64) = 64 - ceil(64/4) = 48. reader_workers
        // is `Some(1)` (explicit), so cc seeds from the caller's own w, not
        // W_TARGET: cc_cap = (48 / (1+1)).max(1) = 24, cc = min(n_contigs=32,
        // 24) = 24 for both arms. The while loop then shrinks cc by 1 until
        // memory_fits passes.
        //   per_contig_mb=500:  needed(cc) = 1000 + cc*500; fits once cc <= 4.
        //     Loop shrinks 24 -> 4: cc=4 -> needed=1000+4*500=3000 <= 3000 -> a=4.
        //   per_contig_mb=1000: needed(cc) = 1000 + cc*1000; fits once cc <= 2.
        //     Loop shrinks 24 -> 2: cc=2 -> needed=1000+2*1000=3000 <= 3000 -> b=2.
        let base = PlanInputs {
            concurrent_chroms: None,
            usable_cores: 64,
            n_contigs: 32,
            n_samples: 1_000,
            chunk_bytes: 0,
            max_mem_bytes: Some(3_000_000_000),
            reader_workers: Some(1),
            ram: RamLaw {
                base_mb: 1000.0,
                per_sample_mb: 0.0,
                per_contig_mb: 500.0,
                kappa: 0.0,
                reader_mb: 0.0,
                reader_per_sample_mb: 0.0,
                tile_resident: false,
            },
            units: None,
        };
        let doubled = PlanInputs {
            concurrent_chroms: None,
            ram: RamLaw {
                per_contig_mb: 1000.0,
                ..base.ram
            },
            ..base
        };
        let a = plan_sharded(base).unwrap().concurrent_chroms;
        let b = plan_sharded(doubled).unwrap().concurrent_chroms;
        assert_eq!(
            a,
            2 * b,
            "cc must scale inversely with per_contig_mb: {a} vs {b}"
        );
    }

    #[test]
    fn reader_pool_reserves_a_quarter_of_cores_for_the_merge_tail() {
        // Spending every leftover core on readers floors `processing_threads_for`
        // at 1 and gives back the 2.77-2.82x merge-tiling win (c49d1d7).
        assert_eq!(reader_pool_cores(31), 23); // 31 - ceil(31/4)=8
        assert_eq!(reader_pool_cores(16), 12); // 16 - 4
        assert_eq!(reader_pool_cores(1), 1); // never zero
        assert_eq!(reader_pool_cores(0), 1);
    }

    #[test]
    fn pending_budget_is_a_fixed_multiple_of_the_chunk() {
        // Deliberately independent of max_mem: plan_sharded consumes the
        // budget to pick cc, and max_mem is what bounds cc, so deriving one
        // from the other is circular.
        assert_eq!(pending_budget_bytes(10_000_000), 80_000_000);
        assert_eq!(pending_budget_bytes(0), 0);
    }

    #[test]
    fn in_flight_budget_adds_the_bounded_result_channel() {
        // `Frontier` bounds only the collector's backlog map. `shard_exec`'s
        // `tx_res` holds up to `workers * 2` more assembled chunks, so
        // planning against the backlog alone under-counts real peak by 2*w
        // chunks per contig. The readers' own `w` working chunks are NOT
        // added here -- they live in the planner's `kappa * w` term.
        //   w=3:  8*10MB + 2*3*10MB  =  80 +  60 = 140 MB
        //   w=16: 8*10MB + 2*16*10MB =  80 + 320 = 400 MB
        assert_eq!(in_flight_budget_bytes(10_000_000, 3), 140_000_000);
        assert_eq!(in_flight_budget_bytes(10_000_000, 16), 400_000_000);
        // Never cheaper than the backlog ceiling alone, even at w=0.
        assert_eq!(
            in_flight_budget_bytes(10_000_000, 0),
            100_000_000,
            "workers floors at 1"
        );
    }

    #[test]
    fn plan_prefers_depth_over_breadth_on_the_reported_machine() {
        // The #169 machine: 32 vCPU -> 31 usable, 22 contigs, no budget.
        //   pool      = 31 - 8 = 23
        //   depth_cap = 23 / (1 + W_TARGET=8) = 2
        //   cc        = min(22, 2) = 2
        //   w         = 23 / 2 - 1 = 10
        // Today the same machine yields cc=7, w=3.
        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 31,
            n_contigs: 22,
            n_samples: 535_662,
            chunk_bytes: 10_000_000,
            max_mem_bytes: None,
            reader_workers: None,
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert_eq!(
            plan,
            ShardedPlan {
                concurrent_chroms: 2,
                reader_workers: 10,
            }
        );
    }

    #[test]
    fn plan_never_exceeds_the_contig_count() {
        let plan = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 96,
            n_contigs: 1,
            n_samples: 1_000,
            chunk_bytes: 1_000_000,
            max_mem_bytes: None,
            reader_workers: None,
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert_eq!(plan.concurrent_chroms, 1);
        // pool = 96 - 24 = 72; w = 72/1 - 1 = 71.
        assert_eq!(plan.reader_workers, 71);
    }

    #[test]
    fn a_tight_budget_shrinks_workers_before_contigs() {
        // Shrinking cc first would RAISE w (w = pool/cc - 1) and so raise
        // per-contig memory -- the loop would not converge. The plan must
        // give back readers first.
        let roomy = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 31,
            n_contigs: 22,
            n_samples: 1_000,
            chunk_bytes: 10_000_000,
            max_mem_bytes: None,
            reader_workers: None,
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        let tight = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 31,
            n_contigs: 22,
            n_samples: 1_000,
            chunk_bytes: 10_000_000,
            max_mem_bytes: Some(1_200_000_000),
            reader_workers: None,
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap();
        assert!(
            tight.reader_workers < roomy.reader_workers,
            "a tight budget must cost readers: {tight:?} vs {roomy:?}"
        );
        assert!(tight.reader_workers >= 1);
    }

    #[test]
    fn an_explicit_reader_workers_is_honoured_or_refused_never_shrunk() {
        let inp = PlanInputs {
            concurrent_chroms: None,
            usable_cores: 31,
            n_contigs: 22,
            n_samples: 1_000,
            chunk_bytes: 10_000_000,
            max_mem_bytes: None,
            reader_workers: Some(24),
            ram: RamLaw::VCF,
            units: None,
        };
        assert_eq!(plan_sharded(inp).unwrap().reader_workers, 24);

        // Same request against a budget that cannot hold it: refuse rather
        // than quietly hand back a slower plan the caller did not ask for.
        assert!(matches!(
            plan_sharded(PlanInputs {
                concurrent_chroms: None,
                max_mem_bytes: Some(600_000_000),
                ..inp
            }),
            Err(PlanError::InsufficientMemory { .. })
        ));
    }

    #[test]
    fn a_budget_below_the_cohort_baseline_still_reports_the_baseline() {
        // The `budget_mb < baseline_mb` branch of PlanError's Display is the
        // one that tells a caller chunk_size cannot help them; keep it
        // reachable.
        let err = plan_sharded(PlanInputs {
            concurrent_chroms: None,
            usable_cores: 31,
            n_contigs: 1,
            n_samples: 10_000_000,
            chunk_bytes: 10_000_000,
            max_mem_bytes: Some(1_000_000),
            reader_workers: None,
            ram: RamLaw::VCF,
            units: None,
        })
        .unwrap_err();
        let PlanError::InsufficientMemory {
            budget_mb,
            baseline_mb,
            ..
        } = err;
        assert!(budget_mb < baseline_mb);
    }

    #[test]
    fn the_documented_max_mem_floors_match_the_planner() {
        // These three figures are published in skills/genoray/SKILL.md. If
        // this test fails, the law changed and that document is now lying to
        // users about how much memory they need -- update BOTH.
        //
        // The floor is the cc=1, w=1 point, because `plan_sharded`'s derive path
        // scans `w` down to 1 before giving up a contig. `chunk_bytes` is
        // `0.25 * n_samples * chunk_size`: two haplotypes at one bit each.
        for (n_samples, floor_mb) in [(4_000u64, 1_016u64), (128_000, 14_864), (500_000, 56_408)] {
            let chunk_bytes = n_samples * 25_000 / 4;
            let inp = |budget_mb: u64| PlanInputs {
                concurrent_chroms: None,
                usable_cores: 31,
                n_contigs: 22,
                n_samples: n_samples as usize,
                chunk_bytes,
                max_mem_bytes: Some(budget_mb * 1_000_000),
                reader_workers: None,
                ram: RamLaw::VCF,
                units: None,
            };
            // One MB under the published floor must refuse...
            assert!(
                plan_sharded(inp(floor_mb - 1)).is_err(),
                "S={n_samples}: planner accepted a budget below the documented floor"
            );
            // ...and the floor itself must plan, at exactly one reader.
            let plan = plan_sharded(inp(floor_mb)).expect("documented floor must plan");
            assert_eq!(plan.reader_workers, 1, "S={n_samples}");
            assert_eq!(plan.concurrent_chroms, 1, "S={n_samples}");
        }
    }

    fn sized_inputs(max_mem_mb: Option<u64>) -> PlanInputs {
        // 1M-sample-like: 250 KB/record, 1k-record chunks, 1M-record contig.
        let per_variant_bytes = 250_000u64;
        PlanInputs {
            usable_cores: 64,
            n_contigs: 1,
            n_samples: 1,
            chunk_bytes: per_variant_bytes * 1_000,
            max_mem_bytes: max_mem_mb.map(|m| m * 1_000_000),
            concurrent_chroms: Some(1),
            reader_workers: Some(16),
            ram: RamLaw::VCF,
            units: Some(UnitSizing {
                per_variant_bytes,
                chunk_size: 1_000,
                max_contig_records: 1_000_000,
            }),
        }
    }

    #[test]
    fn byte_backlog_holds_w_units_so_no_worker_parks() {
        let inp = sized_inputs(None);
        let plan = plan_sharded(inp).unwrap();
        let (unit_records, backlog) = sized_backlog(&inp, plan);
        // 1M / (8 units per worker * 16 workers) = 7,813, capped at the
        // legacy 4 chunks = 4,000 records.
        assert_eq!(unit_records, 4_000);
        let unit_bytes = 250_000 * unit_records;
        assert!(backlog >= 32 * unit_bytes, "{backlog} < 32 * {unit_bytes}");
        // ...and never below the legacy fixed floor.
        assert!(backlog >= pending_budget_bytes(inp.chunk_bytes));
    }

    #[test]
    fn tight_memory_shrinks_units_instead_of_overcommitting() {
        let roomy = sized_inputs(None);
        let (u_roomy, b_roomy) = sized_backlog(&roomy, plan_sharded(roomy).unwrap());
        // Charge needed for the roomy rung, then budget just under it.
        let need_mb = |inp: &PlanInputs, u: u64| {
            let mut i = *inp;
            i.max_mem_bytes = Some(u64::MAX / 2);
            let w = 16;
            let fixed = pending_budget_bytes(i.chunk_bytes);
            let infl = in_flight_budget_bytes(i.chunk_bytes, w) - fixed
                + unit_backlog_bytes(i.chunk_bytes, w, 250_000 * u);
            (i.ram.base_mb
                + i.ram.per_sample_mb * i.n_samples as f64
                + i.ram.per_contig_mb
                + i.ram.kappa * w as f64 * i.chunk_bytes as f64 / 1e6
                + infl as f64 / 1e6)
                .ceil() as u64
        };
        let mb = need_mb(&roomy, u_roomy) - 1;
        let tight = sized_inputs(Some(mb));
        let plan = plan_sharded(tight).expect("a smaller rung must fit");
        let (u_tight, b_tight) = sized_backlog(&tight, plan);
        assert!(
            u_tight < u_roomy && b_tight < b_roomy,
            "{u_tight} {b_tight}"
        );
        assert!(memory_fits_at(&tight, 1, 16, Some(u_tight)).is_ok());
    }
}
