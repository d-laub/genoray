// src/lib.rs
#[cfg(feature = "conversion")]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
#[cfg(feature = "conversion")]
use rayon::prelude::*;

pub mod bits;
pub mod svar3;

/// Test-facing re-export of `bits::get_bit` for downstream (gvl-side) test
/// oracles that reconstruct per-hap presence bitmasks from `BatchResultSplit`.
///
/// Intentionally public (not `cfg(test)`-gated): ships in `genoray_core`'s
/// public API as part of the gvl-side read-bound parity-oracle surface,
/// alongside `query::oracle::decode_keyref`/`query::oracle::decode_keyref_alt`.
pub fn bits_get_bit(bytes: &[u8], i: usize) -> bool {
    bits::get_bit(bytes, i)
}
#[cfg(feature = "conversion")]
pub mod budget;
#[cfg(feature = "conversion")]
pub mod chunk_assembler;
pub mod cluster;
#[cfg(feature = "conversion")]
pub mod contig_cost;
pub mod cost_model;
pub mod dense;
#[cfg(feature = "conversion")]
pub mod dense_merge;
mod enum_map;
pub mod error;
#[cfg(feature = "conversion")]
pub mod executor;
pub mod field;
// NOTE: `field_finalize` is *not* conversion-only despite housing the write-path
// `finalize_fields` scan/rewrite code: query-core `field.rs::encode_scalar` (the
// SVAR2 decode non-carrier fill, used by gvl with `default-features = false`) calls
// its `encode`/`is_staged_missing` to stay byte-identical to the finalize path, and
// the module has zero htslib dependency (only `error`/`field`/rayon/std). Gating it
// broke the query-core build; it stays ungated as shared infra, same reasoning as
// `py_convert` and `streams` below.
pub mod field_finalize;
pub mod layout;
#[cfg(feature = "conversion")]
pub mod logging;
#[cfg(feature = "conversion")]
pub mod max_del;
#[cfg(feature = "conversion")]
pub mod merge;
#[cfg(feature = "conversion")]
pub mod meta;
#[cfg(feature = "conversion")]
pub mod monitor;
pub mod mutcat;
#[cfg(feature = "conversion")]
pub mod normalize;
pub mod nrvk;
#[cfg(feature = "conversion")]
pub mod orchestrator;
#[cfg(feature = "conversion")]
pub mod pgen_reader;
#[cfg(feature = "conversion")]
pub mod pgen_shard;
#[cfg(feature = "conversion")]
pub mod pipeline_args;
#[cfg(feature = "conversion")]
pub mod pvar;
#[cfg(feature = "conversion")]
pub mod svar1_reader;
// NOTE: `py_convert` is *not* conversion-only despite being in the original gate
// list: query-core `py_query_batch.rs`/`py_query_decode.rs`/`py_query_ranges.rs`
// import its numpy-array conversion helpers unconditionally, and py_convert.rs
// itself has zero htslib dependency (pure numpy/pyo3 glue). Stays ungated as
// shared infra, same reasoning as `streams` above.
pub mod py_cluster;
pub mod py_convert;
pub mod py_mutcat;
pub mod py_query;
pub mod py_query_batch;
pub mod py_query_decode;
pub mod py_query_ranges;
pub mod py_svar1_query;
pub mod query;
// NOTE: `record_source` is *not* conversion-only despite housing the write-path
// `RawRecord`/`RecordSource` seam: query-core `types.rs::DenseChunk` and
// `rvk.rs::dense2sparse_vk` reference its `Carriers` type unconditionally (Task 8,
// route-before-densify), and the module has zero htslib dependency (only
// `error::ConversionError`, itself already ungated). Gating it broke the
// query-core build; it stays ungated as shared infra, same reasoning as
// `field_finalize`/`py_convert`/`streams` above.
pub mod record_source;
pub mod rvk;
pub mod search;
#[cfg(feature = "conversion")]
pub mod shard;
#[cfg(feature = "conversion")]
pub mod shard_exec;
pub mod spine;
// NOTE: `svar1_query` is ungated even though `svar1_reader` (the conversion-side
// SVAR1 RecordSource) is gated: it reads the same raw mmap'd buffers but has zero
// htslib/zstd dependency (memmap2 + bytemuck + `search.rs` only), and gvl links it
// with `default-features = false`. Same reasoning as `query` above.
pub mod svar1_query;
// NOTE: `streams` (StreamTag/StreamMap/REGISTRY) is *not* conversion-only despite
// being in the original gate list: query-core `rvk.rs` and `types.rs` depend on it
// unconditionally (StreamMap is a real struct field / decode-path type, not just an
// errant import), and streams.rs itself has zero htslib dependency. Gating it broke
// the query-core build; it stays ungated as shared infra.
pub mod streams;
#[cfg(feature = "conversion")]
pub mod svar2_record_source;
#[cfg(feature = "conversion")]
pub mod svar2_slice;
#[cfg(feature = "conversion")]
pub mod svar2_view;
// Depends on `orchestrator::{OVERSHARD_FACTOR, VCF_LIST_DENSE_CHANNEL_CAP}`,
// which are conversion-gated, so `tuning` is gated the same way.
#[cfg(feature = "conversion")]
pub mod tuning;
pub mod types;
#[cfg(feature = "conversion")]
pub mod vcf_byte_split;
#[cfg(feature = "conversion")]
#[doc(hidden)]
pub mod vcf_gt_fast;
#[cfg(feature = "conversion")]
pub mod vcf_list_reader;
#[cfg(feature = "conversion")]
pub mod vcf_reader;
#[cfg(feature = "conversion")]
pub mod writer;

#[cfg(feature = "conversion")]
pub use orchestrator::process_chromosome;

/// Build a `.csi` index next to a bgzipped-VCF / BCF at `path`. CSI (min_shift 14)
/// is valid for both, so one path covers `.vcf.gz` and `.bcf`.
#[cfg(feature = "conversion")]
pub fn index_bcf_csi(path: &str) -> Result<(), String> {
    let idx = format!("{path}.csi");
    rust_htslib::bcf::index::build(
        path,
        Some(idx.as_str()),
        1,
        rust_htslib::bcf::index::Type::Csi(14),
    )
    .map_err(|e| format!("failed to build .csi index for {path}: {e:?}"))
}

#[cfg(feature = "conversion")]
#[pyfunction]
fn index_vcf(path: String) -> PyResult<()> {
    index_bcf_csi(&path).map_err(pyo3::exceptions::PyRuntimeError::new_err)
}

//The Python Wrapper and resource allocator
// Keyword-only, and three of the clusters arrive as structs. Together those
// close the hole #153 named: `regions`/`fields`/`plan` are extracted by field
// name, and every argument that remains -- three bare `String`s and two
// `Option<String>`s among them -- has no position a caller could get wrong.
#[cfg(feature = "conversion")]
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, vcf_path, reference_path, output_dir, regions, fields, plan, ploidy=2, skip_out_of_scope=false, signatures=false, check_ref="e".to_string(), log_level="info".to_string(), tuning=None, log_filter=None, receiver=None))]
fn run_conversion_pipeline(
    py: Python,
    vcf_path: String,
    reference_path: Option<String>,
    output_dir: String,
    regions: crate::pipeline_args::RegionSpec,
    fields: crate::pipeline_args::FieldSpec,
    plan: crate::pipeline_args::PlanSettings,
    ploidy: usize,
    skip_out_of_scope: bool,
    signatures: bool,
    check_ref: String,
    log_level: String,
    tuning: Option<crate::tuning::TuningIn>,
    log_filter: Option<String>,
    receiver: Option<Py<PyEventReceiver>>,
) -> PyResult<usize> {
    // Destructured once, here at the boundary. The grouping exists to stop the
    // caller mixing these up; the body below reasons about them individually
    // and reads the same as it did before.
    let crate::pipeline_args::RegionSpec {
        chroms,
        samples,
        region_ranges,
        regions_overlap,
    } = regions;
    let crate::pipeline_args::FieldSpec {
        info: info_fields,
        format: format_fields,
    } = fields;
    let crate::pipeline_args::PlanSettings {
        // default 25K variants/chunk -- halves per-chunk plumbing overhead vs the old 10K
        chunk_size,
        max_threads,
        // default 8MB -- old 100MB rarely flushed mid-run, blocking executor at finalize
        long_allele_capacity,
        max_mem_bytes,
    } = plan;

    let sample_refs: Vec<&str> = samples.iter().map(|s| s.as_str()).collect();

    // Parse the region-overlap mode once, up front, so a bad value raises before
    // any output byte is written.
    let overlap_mode = crate::svar2_view::parse_overlap_mode(&regions_overlap)?;

    let mut raw = info_fields;
    raw.extend(format_fields);
    let fields =
        crate::field::parse_manifest(raw).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let mut ranges_by_chrom: std::collections::HashMap<String, Vec<(u32, u32)>> =
        std::collections::HashMap::new();
    for (chrom, start, end) in region_ranges {
        ranges_by_chrom.entry(chrom).or_default().push((start, end));
    }

    let check_ref: crate::normalize::CheckRef = check_ref.parse().map_err(PyValueError::new_err)?;

    // `receiver` is `None` unless the Python caller opted in (Task 11/12), in
    // which case `sink` publishes into its channel; otherwise a disabled sink
    // is a pure no-op. `EventSink`'s progress buffer is keyed per-chrom (a
    // `Mutex<HashMap<chrom, pending>>`), so it's safe even though this
    // pipeline dispatches chroms CONCURRENTLY (`concurrent_chroms` via
    // `plan_sharded`, can exceed 1): ticks from different chroms
    // accumulate independently and are never flushed under the wrong chrom
    // label.
    let sink = match &receiver {
        Some(r) => r.borrow(py).sink(chunk_size as u64),
        None => crate::logging::EventSink::disabled(),
    };
    let level = log_level.clone();

    let results: Vec<Result<u64, crate::error::ConversionError>> = py.detach(|| {
        crate::logging::with_channel_subscriber(sink.clone(), &level, log_filter.as_deref(), || {
            // Step 1 -> HW discovery/override and budgeting
            let available_cores = match max_threads {
                Some(t) if t > 0 => {
                    tracing::info!(threads = t, "using user-provided thread limit");
                    t
                }
                _ => {
                    let detected = std::thread::available_parallelism().unwrap().get();
                    tracing::info!(
                        cores = detected,
                        "no thread limit provided; hardware detected"
                    );
                    detected
                }
            };

            // Per-variant dense-chunk cost, matching what the RAM law was
            // fitted against: packed presence grid plus staged FORMAT values.
            let n_format = fields
                .iter()
                .filter(|f| f.category == crate::field::FieldCategory::Format)
                .count();
            // Clamped to `DENSE_CHUNK_META_BYTES_PER_VARIANT`: below 4
            // haplotypes `samples * ploidy / 8` integer-divides to 0, which
            // would zero `chunk_bytes` and, downstream, `pending_budget_bytes`
            // -- see that constant's doc comment.
            let per_variant_bytes = ((samples.len() * ploidy / 8
                + n_format * samples.len() * crate::types::FORMAT_BYTES_PER_SAMPLE_PER_VARIANT)
                as u64)
                .max(crate::types::DENSE_CHUNK_META_BYTES_PER_VARIANT);

            // Longest-first cost estimate for the dispatch order (Step 3),
            // computed once: `estimate_contig_costs` opens the VCF and its
            // index, so computing it twice would double that I/O for every
            // conversion.
            let costs = crate::contig_cost::estimate_contig_costs(&vcf_path, &chroms);
            let ordered = crate::contig_cost::order_longest_first(&chroms, &costs);

            // The RAM law (`RamLaw::VCF.kappa` etc., src/budget.rs) was fitted
            // against RESIDENT chunk bytes -- `min(chunk_size, variants)` --
            // not the nominal `chunk_size * per_variant_bytes`:
            // `BitGrid3::zeros` is `alloc_zeroed` (a calloc), so an oversized
            // `chunk_size` costs address space, not RSS, and feeding the
            // nominal size in dragged the fitted kappa ~10x low. Narrowing
            // by the largest contig's true record count is only valid when
            // `costs` came from the index tier (`exact_counts`): the
            // header-length fallback tier's values are base-pair CONTIG
            // LENGTHS, a different unit entirely, and using those here would
            // badly under-estimate. When it isn't known to be safe, fall
            // back to the nominal (over-estimating, never under-estimating)
            // size.
            // Also the record count `plan_unit_count` uses below for the
            // `pipeline config` log's `planned_units` -- both readings of
            // "the largest contig" should agree, so compute it once.
            let max_contig_records = if costs.exact_counts {
                costs.values.values().copied().max()
            } else {
                None
            };
            let resident_chunk_size = max_contig_records.map_or(chunk_size, |max_records| {
                chunk_size.min(max_records as usize)
            });
            let chunk_bytes = per_variant_bytes * resident_chunk_size as u64;

            let requested = tuning.unwrap_or_default();

            let plan_inputs = crate::budget::PlanInputs {
                usable_cores: available_cores.saturating_sub(1).max(1),
                n_contigs: chroms.len(),
                n_samples: samples.len(),
                chunk_bytes,
                max_mem_bytes,
                concurrent_chroms: requested.concurrent_chroms,
                reader_workers: requested.reader_workers,
                ram: crate::budget::RamLaw::VCF,
                // The sharded VCF path hands `shard_exec::run` a real
                // `pending_budget_bytes`, so the plan must afford that ceiling.
                backlog: crate::budget::BacklogGate::Enforced,
                units: max_contig_records.map(|max_contig_records| crate::budget::UnitSizing {
                    per_variant_bytes,
                    chunk_size,
                    max_contig_records,
                }),
            };
            let sharded = crate::budget::plan_sharded(plan_inputs);
            let sharded = match sharded {
                Ok(p) => p,
                Err(e) => return vec![Err(crate::error::ConversionError::from(e))],
            };

            // ONE planner decides the concurrency and every per-contig thread
            // count that goes with it. `plan_sharded` is that planner: it is
            // the only one that bounds `max_mem`, and it already carries an
            // explicit `concurrent_chroms`, honoured or refused against that
            // budget. Overriding it here would skip the check -- and leave
            // `reader_workers` sized for a concurrency that is not running.
            let concurrent_chroms = sharded.concurrent_chroms;
            let reader_workers = sharded.reader_workers;
            // The monolithic reader is still what `process_chromosome` falls
            // back to for a contig with at most one shard, and what every
            // contig takes under Record/Variant overlap -- but it runs at the
            // concurrency chosen above, so its decode threads come out of the
            // budget THAT plan billed for the contig, not out of
            // `plan_thread_budget`'s figure for a different `concurrent_chroms`
            // (#152).
            let htslib_threads = crate::budget::fallback_htslib_threads(reader_workers);
            // Resolve now, finish later: `plan_unit_count` and
            // `SourceSpec::Vcf` need `overshard` before `processing_threads`
            // exists, and `processing_threads` is what completes the
            // resolution. Reading `overshard` off the partial value is what
            // keeps the shard count the pipeline uses and the one the banner
            // reports the same number, so an explicit `Tuning(overshard=8)`
            // cannot leave the banner claiming 8 while the pipeline shards at
            // the planner default.
            let partial = requested.resolve(concurrent_chroms, reader_workers);
            let overshard = partial.overshard();
            let (unit_records, pending_budget_bytes) =
                crate::budget::sized_backlog(&plan_inputs, sharded);
            // `plan_unit_count` is monotonic in the record count, so the
            // largest contig's plan upper-bounds every other contig's --
            // a single representative number for a log line that (unlike
            // `shard plan` in orchestrator.rs) runs once per pipeline, before
            // any specific contig is dispatched.
            let planned_units = crate::shard::plan_unit_count(
                max_contig_records,
                reader_workers,
                chunk_size,
                overshard,
            );
            // Sized against the concurrency this path actually dispatches
            // (`concurrent_chroms`, from `plan_sharded`) — NOT against
            // `plan_thread_budget`'s own `concurrent_chroms`, which models the
            // monolithic reader's 6-cores-per-contig shape. That planner is no
            // longer consulted anywhere in this function (#152).
            let processing_threads = crate::budget::processing_threads_for(
                available_cores.saturating_sub(1).max(1),
                concurrent_chroms,
                reader_workers,
            );
            let resolved = partial.with_merge_threads(processing_threads);

            let monolithic_reader_active =
                concurrent_chroms * (crate::budget::PIPELINE_THREADS_PER_CHROM + htslib_threads);
            let sharded_vcf_active = concurrent_chroms
                * (crate::budget::PIPELINE_THREADS_PER_CHROM
                    + reader_workers * (1 + crate::budget::SHARDED_VCF_HTSLIB_THREADS_PER_READER));
            tracing::info!(cores = available_cores, "using cores");
            tracing::info!(
                concurrent_chroms = resolved.concurrent_chroms,
                concurrent_chroms_src = resolved.concurrent_chroms_src(),
                reader_workers = resolved.reader_workers,
                reader_workers_src = resolved.reader_workers_src(),
                // `overshard` only drives `plan_unit_count` when a contig has
                // no exact record count (the header-length fallback tier);
                // `exact_counts` says whether that's the live tier for this
                // run, so the log doesn't advertise an inert knob.
                overshard = resolved.overshard,
                overshard_src = resolved.overshard_src(),
                dense_cap = resolved.dense_cap,
                dense_cap_src = resolved.dense_cap_src(),
                merge_threads = resolved.merge_threads,
                merge_threads_src = resolved.merge_threads_src(),
                sample_interval = resolved.sample_interval,
                sample_interval_src = resolved.sample_interval_src(),
                htslib_threads,
                monolithic_reader_active,
                exact_counts = costs.exact_counts,
                planned_units,
                pending_budget_mb = pending_budget_bytes as f64 / 1e6,
                sharded_vcf_active,
                processing_threads,
                "pipeline config"
            );

            // Step 2 -> Rayon Pool
            // Rayon hosts one task per concurrent chrom; each task spawns its own pipeline
            // OS threads (reader, executor, writers) plus htslib_threads HTSlib decode threads.
            // Naming the rayon workers makes them grep-able in `top -H` / pidstat alongside
            // the per-chrom threads (read-chr1, exec-chr1, etc.).
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(concurrent_chroms)
                .thread_name(|i| format!("rayon-{}", i))
                .build()
                .unwrap();

            // Step 3 -> Dispatch
            let fasta_ref: Option<&str> = reference_path.as_deref();
            // `ordered` (computed above, longest-first) drives DISPATCH order
            // only: `chroms` itself keeps its original order for
            // `finalize_fields`/`write_meta` below, since the store's on-disk
            // contig order is part of its layout.
            //
            // `results` below therefore comes back in DISPATCH order, not
            // `chroms` order -- safe here only because the sole consumer
            // (just below) sums every entry unconditionally; a future change
            // that instead zips `results` positionally against `chroms` (or
            // `samples`, or anything else keyed by the original order) would
            // silently misattribute per-contig results.
            let results = pool.install(|| {
                ordered
                    .par_iter()
                    .with_min_len(1)
                    .map(|chrom| {
                        tracing::info!(chrom = %chrom, "processing contig");
                        orchestrator::process_chromosome(
                            orchestrator::SourceSpec::Vcf {
                                vcf_path: vcf_path.clone(),
                                htslib_threads,
                                reader_workers,
                                overshard,
                                // `costs.values` is a record count ONLY on the
                                // exact tier; the fallback tier holds base-pair
                                // contig lengths, which would mis-size the
                                // frontier by orders of magnitude.
                                contig_records: if costs.exact_counts {
                                    costs.values.get(chrom.as_str()).copied()
                                } else {
                                    None
                                },
                                pending_budget_bytes,
                                unit_records,
                                regions: ranges_by_chrom.get(chrom).cloned().unwrap_or_default(),
                                overlap: overlap_mode,
                            },
                            fasta_ref,
                            chrom,
                            &output_dir,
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
                            &sink,
                        )
                    })
                    .collect::<Vec<_>>()
            });

            tracing::info!("cohort processing complete");
            results
        })
    });

    let mut total_dropped: u64 = 0;
    for r in results {
        total_dropped += r?; // ConversionError -> PyErr via From (category-aware)
    }

    // All contigs staged — resolve each field's global on-disk dtype and
    // rewrite its staged values.bin files to that width.
    let resolved_fields = crate::field_finalize::finalize_fields(
        std::path::Path::new(&output_dir),
        &chroms,
        &fields,
    )?;

    // All contigs converted — write the top-level meta.json describing the cohort.
    crate::meta::write_meta(
        std::path::Path::new(&output_dir),
        crate::meta::FORMAT_VERSION,
        &samples,
        &chroms,
        ploidy,
        &resolved_fields,
    )
    .map_err(|e| pyo3::exceptions::PyOSError::new_err(format!("failed to write meta.json: {e}")))?;

    Ok(total_dropped as usize)
}

/// Convert a PLINK2 PGEN to an SVAR2 store.
///
/// `contig_ranges[i]` is the half-open `[var_start, var_end)` variant index range
/// of `chroms[i]` within the `.pvar`. `readers[i]` is a pool of distinct
/// `pgenlib.PgenReader`s for `chroms[i]` -- one per potential shard -- since
/// readers seek independently and must never be shared, whether across contigs
/// or across shards of the same contig.
///
/// Keyword-only (#200). `chroms`/`samples`/`region_ranges`/`regions_overlap`
/// arrive grouped in `regions`, and `chunk_size`/`max_threads`/
/// `long_allele_capacity`/`max_mem_bytes` in `plan`; both are destructured at
/// the top of the body, so the names used below are those fields.
#[cfg(feature = "conversion")]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (*, pgen_path, pvar_path, reference_path, output_dir, regions, plan, contig_ranges, dosage_fields, readers, dosage_readers, sample_perm, skip_out_of_scope=false, signatures=false, check_ref="e".to_string(), log_level="info".to_string(), tuning=None, log_filter=None, receiver=None))]
fn run_pgen_conversion_pipeline(
    py: Python,
    pgen_path: String,
    pvar_path: String,
    reference_path: Option<String>,
    output_dir: String,
    regions: crate::pipeline_args::RegionSpec,
    plan: crate::pipeline_args::PlanSettings,
    contig_ranges: Vec<(usize, usize)>,
    dosage_fields: Vec<crate::pipeline_args::FieldTuple>,
    readers: Vec<Vec<Py<PyAny>>>,
    dosage_readers: Vec<Vec<Vec<Py<PyAny>>>>,
    sample_perm: Vec<usize>,
    skip_out_of_scope: bool,
    signatures: bool,
    check_ref: String,
    log_level: String,
    tuning: Option<crate::tuning::TuningIn>,
    log_filter: Option<String>,
    receiver: Option<Py<PyEventReceiver>>,
) -> PyResult<usize> {
    // Destructured once, here at the boundary -- same shape as
    // `run_conversion_pipeline`: the grouping exists to stop a caller mixing
    // these up, and the body below reads exactly as it did before.
    let crate::pipeline_args::RegionSpec {
        chroms,
        samples,
        region_ranges,
        regions_overlap,
    } = regions;
    let crate::pipeline_args::PlanSettings {
        chunk_size,
        max_threads,
        long_allele_capacity,
        max_mem_bytes,
    } = plan;
    if chroms.len() != contig_ranges.len() || chroms.len() != readers.len() {
        return Err(PyValueError::new_err(
            "chroms, contig_ranges, and readers must be the same length",
        ));
    }
    // Dosage readers mirror `readers`' per-contig shard pool, but with an extra
    // per-field dimension: `dosage_readers[i][s]` must supply exactly one
    // reader per parsed dosage `FieldSpec`, in order.
    if dosage_readers.len() != chroms.len() {
        return Err(PyValueError::new_err(
            "dosage_readers must have the same length as chroms",
        ));
    }
    let check_ref: crate::normalize::CheckRef = check_ref.parse().map_err(PyValueError::new_err)?;
    let sample_refs: Vec<&str> = samples.iter().map(|s| s.as_str()).collect();
    // PGEN is diploid-only.
    let ploidy = 2usize;
    let fields = crate::field::parse_manifest(dosage_fields)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    for (i, per_contig) in dosage_readers.iter().enumerate() {
        if per_contig.len() != readers[i].len() {
            return Err(PyValueError::new_err(format!(
                "dosage_readers[{i}] must have one shard per reader in readers[{i}] \
                 ({} vs {})",
                per_contig.len(),
                readers[i].len()
            )));
        }
        for (s, per_shard) in per_contig.iter().enumerate() {
            if per_shard.len() != fields.len() {
                return Err(PyValueError::new_err(format!(
                    "dosage_readers[{i}][{s}] must supply exactly one reader per \
                     dosage field ({} vs {})",
                    per_shard.len(),
                    fields.len()
                )));
            }
        }
    }

    // Parse the region-overlap mode once, up front, so a bad value raises
    // before any output byte is written -- mirrors `run_conversion_pipeline`.
    let overlap_mode = crate::svar2_view::parse_overlap_mode(&regions_overlap)?;

    let mut ranges_by_chrom: std::collections::HashMap<String, Vec<(u32, u32)>> =
        std::collections::HashMap::new();
    for (chrom, start, end) in region_ranges {
        ranges_by_chrom.entry(chrom).or_default().push((start, end));
    }

    // Pair each contig with its own reader pool BEFORE detaching, so the Py
    // handles move into the worker threads (Py<PyAny> is Send; PyAny is not).
    let jobs: Vec<(String, (usize, usize), Vec<Py<PyAny>>, Vec<Vec<Py<PyAny>>>)> = chroms
        .iter()
        .cloned()
        .zip(contig_ranges.iter().copied())
        .zip(readers)
        .zip(dosage_readers)
        .map(|(((c, r), rd), drd)| (c, r, rd, drd))
        .collect();

    // See `run_conversion_pipeline`'s sink-construction comment: `EventSink`'s
    // progress buffer is keyed per-chrom, so it's safe under this pipeline's
    // concurrent chrom dispatch too (this pipeline also dispatches chroms
    // concurrently via rayon).
    let sink = match &receiver {
        Some(r) => r.borrow(py).sink(chunk_size as u64),
        None => crate::logging::EventSink::disabled(),
    };
    let level = log_level.clone();

    let results: Vec<Result<u64, crate::error::ConversionError>> = py.detach(|| {
        crate::logging::with_channel_subscriber(sink.clone(), &level, log_filter.as_deref(), || {
            let available_cores = match max_threads {
                Some(t) if t > 0 => t,
                _ => std::thread::available_parallelism().unwrap().get(),
            };
            // Per-contig costs are EXACT here and cost no I/O: a contig's
            // .pvar index range [lo, hi) IS its record count. The VCF path
            // needs contig_cost's index tiers for this; PGEN does not, and so
            // reaches none of their FFI hazards.
            let costs = crate::contig_cost::ContigCosts::exact(
                jobs.iter()
                    .map(|(chrom, (lo, hi), _, _)| (chrom.clone(), (hi - lo) as u64))
                    .collect(),
            );

            // Every dosage field is FORMAT-category by construction on this
            // path, so unlike the VCF path there is no INFO to filter out.
            let per_variant_bytes = (samples.len() * ploidy / 8
                + fields.len() * samples.len() * crate::types::FORMAT_BYTES_PER_SAMPLE_PER_VARIANT)
                as u64;

            // The RAM law was fitted against RESIDENT chunk bytes, not the
            // nominal chunk_size: BitGrid3::zeros is alloc_zeroed, so an
            // oversized chunk_size costs address space rather than RSS.
            // The VCF path guards this narrowing with `if costs.exact_counts`
            // because its header-length fallback tier yields BASE PAIRS, a
            // different unit. Here the counts are exact by construction, so
            // the guard would always be true -- do not "restore" it.
            let resident_chunk_size = costs
                .values
                .values()
                .copied()
                .max()
                .map_or(chunk_size, |max_records| {
                    chunk_size.min(max_records as usize)
                });
            let chunk_bytes = per_variant_bytes * resident_chunk_size as u64;

            // reader_workers = 1: from_pgen pins P = 1, so a contig's demand
            // is exactly one executor plus one pgenlib reader -- which is
            // what plan_sharded's `1 + reader_workers` already models.
            let requested = tuning.unwrap_or_default();
            let sharded = crate::budget::plan_sharded(crate::budget::PlanInputs {
                usable_cores: available_cores.saturating_sub(1).max(1),
                n_contigs: jobs.len(),
                n_samples: samples.len(),
                chunk_bytes,
                max_mem_bytes,
                concurrent_chroms: requested.concurrent_chroms,
                reader_workers: Some(1),
                ram: crate::budget::RamLaw::PGEN,
                // The PGEN path hands `shard_exec::run` `u64::MAX`
                // (`orchestrator.rs`), so there is no backlog ceiling to
                // afford -- and with `reader_workers = 1` there is one
                // producer per contig, so nothing to reorder either (#173).
                backlog: crate::budget::BacklogGate::Disabled,
                units: None,
            });
            let sharded = match sharded {
                Ok(p) => p,
                Err(e) => return vec![Err(crate::error::ConversionError::from(e))],
            };
            // `processing_threads_for` below consumes this final
            // `concurrent_chroms`, so the merge tail stays sized against what
            // is actually dispatched.
            let concurrent_chroms = match requested.concurrent_chroms {
                // An explicit `concurrent_chroms` is honoured PAST the measured
                // knee (only warned about): clamping the escape hatch would
                // make the constant unfalsifiable, which is why the env-var
                // predecessor of this knob was also applied after the cap.
                // `max_mem` is the one bound that still refuses it, in
                // `plan_sharded` -- a hard ceiling, where the knee is a
                // measured shape.
                Some(_) => {
                    let cc = sharded.concurrent_chroms;
                    if cc > crate::budget::PGEN_MAX_CONCURRENT {
                        tracing::warn!(
                            concurrent_chroms = cc,
                            measured_knee = crate::budget::PGEN_MAX_CONCURRENT,
                            "explicit concurrent_chroms exceeds the measured \
                             PGEN concurrency knee; honouring it so the knee \
                             stays falsifiable, but peak RSS is unmodelled above it"
                        );
                    }
                    cc
                }
                // Floored at 1 as well as capped:
                // `ThreadPoolBuilder::num_threads(0)` means "use the global
                // default", not "run serially", so a zero here would silently
                // oversubscribe instead of serializing.
                None => sharded
                    .concurrent_chroms
                    .clamp(1, crate::budget::PGEN_MAX_CONCURRENT),
            };
            let processing_threads = crate::budget::processing_threads_for(
                available_cores.saturating_sub(1).max(1),
                concurrent_chroms,
                sharded.reader_workers,
            );
            let resolved = requested
                .resolve(concurrent_chroms, sharded.reader_workers)
                .with_merge_threads(processing_threads);
            tracing::info!(cores = available_cores, "using cores");
            tracing::info!(
                concurrent_chroms = resolved.concurrent_chroms,
                concurrent_chroms_src = resolved.concurrent_chroms_src(),
                dense_cap = resolved.dense_cap,
                dense_cap_src = resolved.dense_cap_src(),
                merge_threads = resolved.merge_threads,
                merge_threads_src = resolved.merge_threads_src(),
                sample_interval = resolved.sample_interval,
                sample_interval_src = resolved.sample_interval_src(),
                // No `overshard`/`reader_workers_src`: `from_pgen` pins P=1 and
                // never shards within a contig, so those knobs are inert here.
                reader_workers = sharded.reader_workers,
                processing_threads,
                "pipeline config (PGEN)"
            );

            // Longest-first DISPATCH order. Sort the jobs themselves, not a
            // separate name list: each tuple carries that contig's own
            // pgenlib reader pool and dosage-reader pool, so reordering names
            // alone would pair contigs with the wrong readers.
            //
            // `chroms` keeps its original order for finalize_fields/write_meta
            // below -- the store's on-disk contig order is part of its layout.
            // `results` therefore comes back in DISPATCH order; that is safe
            // only because the sole consumer sums every entry unconditionally.
            // A future change that zips `results` positionally against
            // `chroms` would silently misattribute per-contig results.
            let order = crate::contig_cost::order_longest_first(&chroms, &costs);
            let rank: std::collections::HashMap<&str, usize> = order
                .iter()
                .enumerate()
                .map(|(i, c)| (c.as_str(), i))
                .collect();
            let mut jobs = jobs;
            jobs.sort_by_key(|(chrom, _, _, _)| rank[chrom.as_str()]);

            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(concurrent_chroms)
                .thread_name(|i| format!("chrom-{}", i))
                .build()
                .expect("build chrom pool");

            pool.install(|| {
                jobs.into_par_iter()
                    .map(|(chrom, (lo, hi), readers, dosage_readers)| {
                        // PGEN sub-contig sharding is dead at runtime (see
                        // `SourceSpec::Pgen::readers` doc comment) -- collapse the
                        // per-shard dosage-reader pool down to its one live shard's
                        // per-field readers before handing off to `SourceSpec`.
                        let dosage_readers = dosage_readers.into_iter().next().unwrap_or_default();
                        let result = orchestrator::process_chromosome(
                            orchestrator::SourceSpec::Pgen {
                                pgen_path: pgen_path.clone(),
                                pvar_path: pvar_path.clone(),
                                var_start: lo,
                                var_end: hi,
                                readers,
                                dosage_readers,
                                regions: ranges_by_chrom.get(&chrom).cloned().unwrap_or_default(),
                                overlap: overlap_mode,
                                sample_perm: sample_perm.clone(),
                            },
                            reference_path.as_deref(),
                            &chrom,
                            &output_dir,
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
                            &sink,
                        );
                        // This worker is about to pick up the next contig, so hand
                        // the finished one's freed heaps back to the OS first --
                        // otherwise RSS ratchets across the cohort, the same defect
                        // PR #130 fixed for `run_vcf_list`.
                        orchestrator::trim_heap();
                        result
                    })
                    .collect()
            })
        })
    });

    let mut dropped = 0u64;
    for r in results {
        dropped += r?;
    }

    // All contigs staged — resolve each field's global on-disk dtype (no-op:
    // PGEN carries no fields) and rewrite its staged values.bin files to that
    // width, then write the top-level meta.json describing the cohort. Mirrors
    // the tail of `run_conversion_pipeline` -- without this, `SparseVar2(out)`
    // has no `meta.json` to load.
    let resolved_fields = crate::field_finalize::finalize_fields(
        std::path::Path::new(&output_dir),
        &chroms,
        &fields,
    )?;

    crate::meta::write_meta(
        std::path::Path::new(&output_dir),
        crate::meta::FORMAT_VERSION,
        &samples,
        &chroms,
        ploidy,
        &resolved_fields,
    )
    .map_err(|e| pyo3::exceptions::PyOSError::new_err(format!("failed to write meta.json: {e}")))?;

    Ok(dropped as usize)
}

/// Read `{store_path}/meta.json` and return `(samples, ploidy)`. `run_slice_view`
/// needs both: `samples` to map the caller's subset sample NAMES to original
/// column indices (the per-contig sidecars are indexed by original column, not
/// subset position), `ploidy` because `ContigReader::open` must be opened with
/// the store's actual ploidy.
#[cfg(feature = "conversion")]
fn read_store_meta(
    store_path: &str,
) -> Result<(Vec<String>, usize), crate::error::ConversionError> {
    use crate::error::ConversionError;
    let path = std::path::Path::new(store_path).join("meta.json");
    if !path.exists() {
        return Err(ConversionError::MissingFile {
            path: path.display().to_string(),
        });
    }
    let text = std::fs::read_to_string(&path).map_err(|e| ConversionError::Io {
        context: path.display().to_string(),
        source: e,
    })?;
    let meta: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| ConversionError::Input(format!("malformed {}: {e}", path.display())))?;
    let samples: Vec<String> = meta["samples"]
        .as_array()
        .ok_or_else(|| {
            ConversionError::Input(format!("{} has no `samples` array", path.display()))
        })?
        .iter()
        .map(|v| v.as_str().unwrap_or_default().to_string())
        .collect();
    let ploidy = meta["ploidy"]
        .as_u64()
        .ok_or_else(|| ConversionError::Input(format!("{} has no `ploidy`", path.display())))?
        as usize;
    Ok((samples, ploidy))
}

/// Merge overlapping/adjacent `[start, end)` regions on one contig.
///
/// NOT a correctness requirement: `svar2_slice::region_hits` already sorts and
/// dedups the kept call/row indices across all of a variant's matching regions,
/// so duplicated/adjacent spans decode to the same result either way. This is
/// purely an optimization to avoid redundant search-tree work when
/// `merge_overlapping = true`.
#[cfg(feature = "conversion")]
fn merge_regions(mut regions: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    regions.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(regions.len());
    for (start, end) in regions {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
            continue;
        }
        merged.push((start, end));
    }
    merged
}

/// Write a region/sample subset of a finished SVAR2 store by DIRECTLY slicing
/// its finished sidecars (`svar2_slice::slice_contig`). O(output) memory, no
/// cost model, no pipeline re-run. `reroute` selects a routing policy within
/// this same slicer rather than dispatching to a separate code path — see
/// `svar2_slice::Routing` below.
///
/// This carries INFO/FORMAT fields (the slicer byte-copies each field's
/// `values.bin` at the source dtype) and recomputes the mutcat sidecar from
/// `reference` when given, so the output is a fully self-describing store.
/// Fields are the store's finalized specs as `(name, category, dtype,
/// default)`; `dtype` must be a concrete finalized dtype (never `"auto"`).
///
/// # Why `reference` is used here
///
/// The slicer copies genotype/field bytes verbatim, so no FASTA is needed for
/// them. `reference` is used ONLY to recompute the mutcat (mutational-signature)
/// sidecar over the sliced output, matching `from_vcf(signatures=True)`: mutcat
/// presence is detected purely from the on-disk `mutcat/*/code.bin` sidecar, so
/// this stamps nothing into `meta.json`. If `reference` is `None`, mutcat is
/// skipped entirely.
///
/// `reroute` selects the slicer's own routing policy (`Routing::Recompute`
/// re-runs the cost model on the subset and may flip a variant's stream;
/// `Routing::Preserve`, the default, keeps each variant's source stream) — see
/// `svar2_slice::Routing`. Contigs are sliced concurrently across a rayon pool
/// sized by `max_threads` (`None` autodetects); slicing is independent per
/// contig, so this changes wall time only, never a single output byte.
///
/// Keyword-only (#200). The contigs/samples/ranges/overlap quartet arrives
/// grouped in `regions`; this pipeline's local names `contigs` and `regions`
/// are `RegionSpec`'s `chroms` and `region_ranges`, rebound on destructuring.
#[cfg(feature = "conversion")]
#[allow(clippy::type_complexity)]
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, store_path, out_dir, regions, fields, merge_overlapping, reference=None, reroute=false, max_threads=None, overwrite=false, log_level="info".to_string(), log_filter=None, receiver=None, call_filter=None))]
pub fn run_slice_view(
    py: Python,
    store_path: String,
    out_dir: String,
    regions: crate::pipeline_args::RegionSpec,
    fields: Vec<(String, String, String, Option<f64>)>,
    merge_overlapping: bool,
    reference: Option<String>,
    reroute: bool,
    max_threads: Option<usize>,
    overwrite: bool,
    log_level: String,
    log_filter: Option<String>,
    receiver: Option<Py<PyEventReceiver>>,
    call_filter: Option<(
        (String, String, String, Option<f64>),
        String,
        f64,
        bool,
        Option<Vec<String>>,
    )>,
) -> PyResult<()> {
    use crate::error::ConversionError;
    use crate::field::{FieldCategory, FieldSpec, HtslibType, StorageDtype};
    use crate::field_finalize::ResolvedField;
    use crate::svar2_slice::Routing;

    // Destructured once, here at the boundary -- same shape as
    // `run_conversion_pipeline`. `contigs`/`regions` were this pipeline's local
    // names for `RegionSpec`'s `chroms`/`region_ranges`; the struct's names are
    // the shared ones, so they are rebound here rather than renamed throughout
    // the body. (Note the local `FieldSpec` imported just above is
    // `field::FieldSpec`, unrelated to `pipeline_args::FieldSpec` -- which is
    // why every `pipeline_args` type here stays fully qualified.)
    let crate::pipeline_args::RegionSpec {
        chroms: contigs,
        samples,
        region_ranges: regions,
        regions_overlap,
    } = regions;

    // --- fail-fast band: every raise here happens BEFORE the output dir is
    // created, so a rejected request leaves no bytes. ---
    let overlap_mode = match regions_overlap.as_str() {
        "pos" => crate::svar2_view::OverlapMode::Pos,
        "record" => crate::svar2_view::OverlapMode::Record,
        "variant" => crate::svar2_view::OverlapMode::Variant,
        other => {
            return Err(ConversionError::Input(format!(
                "regions_overlap must be one of 'pos', 'record', 'variant'; got {other:?}"
            ))
            .into());
        }
    };

    // Reject a region naming a contig outside `contigs`.
    let known: std::collections::HashSet<&str> = contigs.iter().map(|s| s.as_str()).collect();
    for (chrom, _, _) in &regions {
        if !known.contains(chrom.as_str()) {
            return Err(ConversionError::Input(format!(
                "region references unknown contig {chrom:?} (not in {contigs:?})"
            ))
            .into());
        }
    }

    // Group regions per contig, preserving `contigs`' order; only contigs with
    // >=1 region are written.
    let mut by_contig: std::collections::HashMap<&str, Vec<(u32, u32)>> =
        std::collections::HashMap::new();
    for (chrom, start, end) in &regions {
        by_contig
            .entry(chrom.as_str())
            .or_default()
            .push((*start, *end));
    }
    let out_contigs: Vec<String> = contigs
        .iter()
        .filter(|c| by_contig.contains_key(c.as_str()))
        .cloned()
        .collect();
    if out_contigs.is_empty() {
        return Err(ConversionError::Input("no regions selected any contig".to_string()).into());
    }
    // Contigs named in `contigs` but with no matching region: silently
    // filtered from `out_contigs` above. Logged (not warned — this is
    // expected, not an error) once the channel subscriber is live below.
    let skipped_contigs: Vec<&String> = contigs
        .iter()
        .filter(|c| !out_contigs.contains(c))
        .collect();

    // Source meta -> subset sample column indices + inherited ploidy.
    let (src_samples, ploidy) = read_store_meta(&store_path)?;
    let mut samples_orig_idx = Vec::with_capacity(samples.len());
    for name in &samples {
        let idx = src_samples.iter().position(|s| s == name).ok_or_else(|| {
            ConversionError::Input(format!("sample {name:?} not found in {store_path}"))
        })?;
        samples_orig_idx.push(idx);
    }
    if samples_orig_idx.is_empty() {
        return Err(
            ConversionError::Input("write_view requires at least one sample".to_string()).into(),
        );
    }

    // Call-level filter: `((name, category, dtype, default), op, threshold,
    // keep_missing, scope_samples)`. Validated here, before any output byte.
    let call_filter: Option<crate::svar2_slice::CallFilter> = match call_filter {
        None => None,
        Some(((name, category, dtype, default), op, threshold, keep_missing, scope)) => {
            if category != "format" {
                return Err(ConversionError::Input(format!(
                    "call_filter field {name:?} must be a FORMAT field; got category {category:?}"
                ))
                .into());
            }
            let dtype = StorageDtype::from_meta_str(&dtype).ok_or_else(|| {
                ConversionError::Input(format!(
                    "call_filter field {name:?} has invalid dtype {dtype:?}"
                ))
            })?;
            let op = crate::svar2_slice::CmpOp::parse(&op).ok_or_else(|| {
                ConversionError::Input(format!(
                    "call_filter op must be one of < <= > >= == !=; got {op:?}"
                ))
            })?;
            let htype = match dtype {
                StorageDtype::F16 | StorageDtype::F32 => HtslibType::Float,
                _ => HtslibType::Int,
            };
            let scope = match scope {
                None => None,
                Some(names) => {
                    let mut mask = vec![false; src_samples.len()];
                    for n in &names {
                        let i = src_samples.iter().position(|s| s == n).ok_or_else(|| {
                            ConversionError::Input(format!(
                                "call_filter scope sample {n:?} not found in {store_path}"
                            ))
                        })?;
                        mask[i] = true;
                    }
                    Some(mask)
                }
            };
            Some(crate::svar2_slice::CallFilter {
                spec: FieldSpec {
                    name,
                    category: FieldCategory::Format,
                    htype,
                    dtype,
                    default,
                },
                op,
                threshold,
                keep_missing,
                scope,
            })
        }
    };

    // Build the field specs (for the slicer) and resolved fields (for meta.json)
    // from the SAME tuples. The slicer byte-copies at the source dtype, so meta
    // records exactly the requested subset at that dtype -- do NOT re-finalize
    // (finalize could re-narrow the dtype and corrupt the copied provenance).
    let mut fields_spec: Vec<FieldSpec> = Vec::with_capacity(fields.len());
    let mut resolved_fields: Vec<ResolvedField> = Vec::with_capacity(fields.len());
    for (name, category, dtype, default) in &fields {
        let category = match category.as_str() {
            "info" => FieldCategory::Info,
            "format" => FieldCategory::Format,
            other => {
                return Err(ConversionError::Input(format!("bad field category {other:?}")).into());
            }
        };
        let dtype = StorageDtype::from_meta_str(dtype).ok_or_else(|| {
            ConversionError::Input(format!(
                "field {name:?} has non-finalized/invalid dtype {dtype:?}; \
                 a finalized store never stores \"auto\""
            ))
        })?;
        // htype is only needed to satisfy `FieldSpec`; the slicer copies raw
        // bytes and never reads it. Float dtypes -> Float, all else -> Int.
        let htype = match dtype {
            StorageDtype::F16 | StorageDtype::F32 => HtslibType::Float,
            _ => HtslibType::Int,
        };
        fields_spec.push(FieldSpec {
            name: name.clone(),
            category,
            htype,
            dtype,
            default: *default,
        });
        resolved_fields.push(ResolvedField {
            name: name.clone(),
            category,
            dtype,
            default: *default,
        });
    }

    // `reroute` selects the routing policy: `Recompute` re-runs the cost model
    // on the subset (may flip a variant's stream), `Preserve` (default) keeps
    // each variant's source stream.
    let routing = if reroute {
        Routing::Recompute
    } else {
        Routing::Preserve
    };

    // Cost-model terms for `Routing::Recompute` (`reroute=True`), computed
    // exactly as the production converter does (`src/rvk.rs:230-238`): the
    // mutational-signature sidecar is on iff a reference was given, and
    // `info_bits`/`format_bits` are the summed per-record field widths in bits.
    // These are IGNORED under `Routing::Preserve`, but computed unconditionally
    // so the two routes cannot silently diverge.
    let sidecar_bits_enabled = reference.is_some();
    let info_bits: u64 = fields_spec
        .iter()
        .filter(|f| f.category == FieldCategory::Info)
        .map(|f| f.dtype.width_bytes().unwrap_or(4) as u64 * 8)
        .sum();
    let format_bits: u64 = fields_spec
        .iter()
        .filter(|f| f.category == FieldCategory::Format)
        .map(|f| f.dtype.width_bytes().unwrap_or(4) as u64 * 8)
        .sum();

    // Reference FASTA (if any): validate the path is openable and contains
    // every out-contig UP FRONT, before any output byte is written. Without
    // this, a missing/unreadable `reference` would only surface inside the
    // per-contig loop below (mutcat recompute step), by which point earlier
    // contigs' sidecars are already on disk -- a partially-written, unreadable
    // store (sidecars present, meta.json absent) rather than a clean fail-fast
    // raise. This validation fetches NO sequence bytes (only faidx open +
    // per-contig length lookups); the loop still loads each contig's sequence
    // LAZILY, keeping peak memory at O(1 contig) rather than O(genome) -- the
    // property `reroute=False` promises for whole-genome reference views.
    if let Some(fasta) = reference.as_deref() {
        crate::vcf_reader::validate_contigs_in_fasta(fasta, &out_contigs)?;
    }

    // Output dir: fail fast unless `overwrite`, then start from a clean slate.
    let out_path = std::path::Path::new(&out_dir);
    if out_path.exists() {
        if !overwrite {
            return Err(
                ConversionError::Input(format!("{out_dir} exists; pass overwrite=True")).into(),
            );
        }
        std::fs::remove_dir_all(out_path).map_err(|e| ConversionError::Io {
            context: format!("remove_dir_all {out_dir}"),
            source: e,
        })?;
    }
    std::fs::create_dir_all(out_path).map_err(|e| ConversionError::Io {
        context: format!("create_dir_all {out_dir}"),
        source: e,
    })?;

    // --- per-contig slice (+ optional mutcat recompute), sliced concurrently
    // across contigs with rayon (Task 6) --- contigs are independent, so
    // threading changes wall time only, never a single output byte (see
    // `multi_contig_slice_is_thread_invariant`). The slicer spawns no threads
    // of its own -- unlike `run_conversion`, there's no htslib-decode budget to
    // split per contig, so this is a plain thread-count pool, NOT
    // `budget::plan_thread_budget` (which splits htslib + pipeline threads the
    // slicer doesn't have). Release the GIL for the pure Rust/IO work.
    //
    // Peak memory: O(output per contig) x concurrent contigs; with
    // `reference=` each in-flight contig also holds that contig's reference
    // sequence resident (~250 MB for chr1) for its mutcat recompute.
    let n_subset = samples_orig_idx.len();
    // See `run_conversion_pipeline`'s sink-construction comment: `EventSink`'s
    // progress buffer is keyed per-chrom, so it's safe under this slicer's
    // concurrent per-contig dispatch too.
    let sink = match &receiver {
        Some(r) => r.borrow(py).sink(1), // coarse: no per-record ticks here, flush_every irrelevant
        None => crate::logging::EventSink::disabled(),
    };
    let level = log_level.clone();
    let results: Vec<Result<usize, ConversionError>> = py.detach(|| {
        crate::logging::with_channel_subscriber(sink.clone(), &level, log_filter.as_deref(), || {
            for c in &skipped_contigs {
                tracing::debug!(chrom = %c, "contig has no regions; skipped");
            }
            let available_cores = match max_threads {
                Some(t) if t > 0 => t,
                _ => std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1),
            };
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(available_cores.min(out_contigs.len()).max(1))
                .thread_name(|i| format!("slice-{i}"))
                .build()
                .unwrap();
            let sink = &sink;
            pool.install(|| {
                out_contigs
                    .par_iter()
                    .map(|chrom| {
                        let started = std::time::Instant::now();
                        sink.contig_start(chrom, None);
                        let mut chrom_regions =
                            by_contig.get(chrom.as_str()).cloned().unwrap_or_default();
                        if merge_overlapping {
                            chrom_regions = merge_regions(chrom_regions);
                        }
                        let n = crate::svar2_slice::slice_contig_filtered(
                            &store_path,
                            &out_dir,
                            chrom,
                            &samples_orig_idx,
                            ploidy,
                            &chrom_regions,
                            overlap_mode,
                            &fields_spec,
                            routing,
                            sidecar_bits_enabled,
                            info_bits,
                            format_bits,
                            call_filter.as_ref(),
                        )?;

                        // Mutcat is detected purely from `mutcat/*/code.bin` on disk (see
                        // Python's `_is_annotated`), so recompute it over the sliced output
                        // when a reference is given -- nothing is stamped into meta.json.
                        // The reference was validated up front (see the fail-fast band), so
                        // this loads lazily: peak O(1 contig) resident PER IN-FLIGHT TASK,
                        // dropped once that task's (single) contig is annotated.
                        if let Some(fasta) = reference.as_deref() {
                            let ref_seq = crate::vcf_reader::load_contig_seq(fasta, chrom)?;
                            let reader =
                                crate::query::ContigReader::open(&out_dir, chrom, n_subset, ploidy)
                                    .map_err(|e| ConversionError::Io {
                                        context: format!("{out_dir}/{chrom}"),
                                        source: e,
                                    })?;
                            let paths = crate::layout::ContigPaths::new(&out_dir, chrom);
                            // Views are strand-free (write_view takes no `gtf=`,
                            // mirroring write-time `signatures=True`): no
                            // StrandIntervals, so SBS192/384 are unavailable on a
                            // sliced view, same as a `from_vcf(signatures=True)` store.
                            crate::mutcat::annotate::annotate_contig(
                                &reader, &paths, &ref_seq, None,
                            )
                            .map_err(|e| ConversionError::Io {
                                context: format!("annotate mutcat {out_dir}/{chrom}"),
                                source: e,
                            })?;
                        }
                        // Slicing excludes nothing (it's a pure subset of an
                        // already-finished store) -- `excluded` is always 0.
                        sink.contig_done(chrom, n as u64, 0, started.elapsed().as_millis() as u64);
                        Ok(n)
                    })
                    .collect()
            })
        })
    });
    for r in results {
        r?;
    }

    // meta.json: subset samples, kept contigs, inherited ploidy, and the fields
    // exactly as requested (source dtype -- see the no-finalize note above).
    crate::meta::write_meta(
        out_path,
        crate::meta::FORMAT_VERSION,
        &samples,
        &out_contigs,
        ploidy,
        &resolved_fields,
    )
    .map_err(|e| pyo3::exceptions::PyOSError::new_err(format!("failed to write meta.json: {e}")))?;

    Ok(())
}

/// Per-variant routing/carrier stats for one finished SVAR2 contig, for the
/// `reroute` measurement spike (`scripts/svar2_reroute_spike.py`). Returns four
/// parallel 1-D arrays, one entry per variant: `is_indel` (u8 0/1), `src_dense`
/// (u8 0/1 — 1 iff stored dense), `x_full` (u32 whole-cohort carrier haps), and
/// `x_sub` (u32 carrier haps among `subset`). `subset` holds *original* sample
/// column indices. No gather is performed — see `ContigReader::variant_stats`.
#[cfg(feature = "conversion")]
#[pyfunction]
#[allow(clippy::type_complexity)]
fn svar2_variant_stats<'py>(
    py: Python<'py>,
    store_path: String,
    chrom: String,
    subset: Vec<usize>,
) -> PyResult<(
    Bound<'py, numpy::PyArray1<u8>>,
    Bound<'py, numpy::PyArray1<u8>>,
    Bound<'py, numpy::PyArray1<u32>>,
    Bound<'py, numpy::PyArray1<u32>>,
)> {
    let (samples, ploidy) =
        read_store_meta(&store_path).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let reader = crate::query::ContigReader::open(&store_path, &chrom, samples.len(), ploidy)
        .map_err(|e| PyValueError::new_err(format!("open {store_path}/{chrom}: {e}")))?;
    let stats = reader.variant_stats(&subset);
    let is_indel: Vec<u8> = stats.is_indel.iter().map(|&b| b as u8).collect();
    let src_dense: Vec<u8> = stats.src_dense.iter().map(|&b| b as u8).collect();
    Ok((
        numpy::PyArray1::from_slice(py, &is_indel),
        numpy::PyArray1::from_slice(py, &src_dense),
        numpy::PyArray1::from_slice(py, &stats.x_full),
        numpy::PyArray1::from_slice(py, &stats.x_sub),
    ))
}

/// Convert N single-sample VCFs (with possibly disjoint site lists) into ONE
/// SVAR2 store (`SparseVar2.from_vcf_list`). `vcf_paths[i]`'s sample is
/// `samples[i]` -- the two lists are parallel, one file per sample. Contigs
/// run sequentially (see `orchestrator::run_vcf_list`'s docs); `signatures`
/// requires a reference (validated Python-side).
///
/// Keyword-only (#200), which is what removes this pipeline's copy of the #153
/// hazard: `info_fields` and `format_fields` now arrive as named members of
/// `fields` rather than as an adjacent, identically typed, interchangeable
/// pair. `regions` and `plan` group the rest. This path plans by core count
/// and never honours a byte budget, so a non-`None` `plan.max_mem_bytes` is
/// rejected up front rather than silently dropped.
#[cfg(feature = "conversion")]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (*, vcf_paths, reference_path, output_dir, regions, fields, plan, contig_membership, ploidy=2, skip_out_of_scope=false, signatures=false, check_ref="e".to_string(), log_level="info".to_string(), tuning=None, log_filter=None, receiver=None))]
fn run_vcf_list_conversion_pipeline(
    py: Python,
    vcf_paths: Vec<String>,
    reference_path: Option<String>,
    output_dir: String,
    regions: crate::pipeline_args::RegionSpec,
    fields: crate::pipeline_args::FieldSpec,
    plan: crate::pipeline_args::PlanSettings,
    // `contig_membership[c][i]` == whether `vcf_paths[i]` has records on
    // `chroms[c]` (computed Python-side via the same cyvcf2 probe that builds
    // the contig union). Parallel: outer to `chroms`, inner to `vcf_paths`.
    // Threaded down so a file with no records on a contig is never opened/seeked
    // for it (issue #122).
    contig_membership: Vec<Vec<bool>>,
    ploidy: usize,
    skip_out_of_scope: bool,
    signatures: bool,
    check_ref: String,
    log_level: String,
    tuning: Option<crate::tuning::TuningIn>,
    log_filter: Option<String>,
    receiver: Option<Py<PyEventReceiver>>,
) -> PyResult<usize> {
    // Destructured once, here at the boundary -- same shape as
    // `run_conversion_pipeline`: the grouping exists to stop a caller mixing
    // these up, and the body below reads exactly as it did before.
    let crate::pipeline_args::RegionSpec {
        chroms,
        samples,
        region_ranges,
        regions_overlap,
    } = regions;
    let crate::pipeline_args::FieldSpec {
        info: info_fields,
        format: format_fields,
    } = fields;
    let crate::pipeline_args::PlanSettings {
        chunk_size,
        max_threads,
        long_allele_capacity,
        max_mem_bytes,
    } = plan;
    // This path never plans against a byte budget. Rather than accept
    // `max_mem_bytes` and drop it silently -- trading a positional hazard for a
    // semantic one (#200) -- reject it, so a caller that sets one finds out.
    if max_mem_bytes.is_some() {
        return Err(PyValueError::new_err(
            "max_mem_bytes is not honoured by this pipeline; leave it None",
        ));
    }
    let check_ref: crate::normalize::CheckRef = check_ref.parse().map_err(PyValueError::new_err)?;
    // Parse the region-overlap mode once, up front, so a bad value raises
    // before any output byte is written -- mirrors `run_conversion_pipeline`.
    let overlap_mode = crate::svar2_view::parse_overlap_mode(&regions_overlap)?;

    // `run_vcf_list` processes contigs SEQUENTIALLY (a plain loop, see its own
    // docs). `EventSink`'s progress buffer is keyed per-chrom, so this is
    // safe here too -- and would remain safe even if this pipeline were later
    // made concurrent like `run_conversion_pipeline`/`run_pgen_conversion_pipeline`.
    let sink = match &receiver {
        Some(r) => r.borrow(py).sink(chunk_size as u64),
        None => crate::logging::EventSink::disabled(),
    };
    let level = log_level.clone();

    let dropped: u64 = py.detach(|| {
        crate::logging::with_channel_subscriber(sink.clone(), &level, log_filter.as_deref(), || {
            orchestrator::run_vcf_list(
                &vcf_paths,
                reference_path.as_deref(),
                &chroms,
                &output_dir,
                &samples,
                chunk_size,
                ploidy,
                max_threads,
                long_allele_capacity,
                skip_out_of_scope,
                check_ref,
                signatures,
                info_fields,
                format_fields,
                region_ranges,
                overlap_mode,
                contig_membership,
                tuning.unwrap_or_default(),
                &sink,
            )
        })
    })?;
    Ok(dropped as usize)
}

/// Convert a SVAR1 (`SparseVar`) store to an SVAR2 store natively (no htslib).
///
/// Per-contig `POS`/`REF`/`ALT` come from Python (it reads `index.arrow` via
/// polars); the big sample-major sparse arrays and per-entry field arrays are
/// mmap'd in Rust from `svar1_dir`. `contig_starts[i]`/`contig_lens[i]` give
/// contig `i`'s global variant-id start and length. `pos_per_contig[i]` is 0-based
/// (`POS-1`). `format_fields` is the SVAR1 field manifest (all FORMAT);
/// `format_src_dtypes[j]` is the numpy dtype of `format_fields[j]`'s on-disk array.
///
/// `region_ranges`/`regions_overlap` restrict conversion to the given per-contig
/// `[start, end)` intervals -- SVAR1 has no covering-range narrowing (unlike
/// PGEN's `.pvar` searchsorted), so every local variant of a selected contig is
/// still scanned; the per-record `keeps`/`extent_overlaps` filter in
/// `Svar1RecordSource::next_record` is the actual gate. `sample_idx[out_s]` is
/// the ORIGINAL SVAR1 sample index that OUTPUT column `out_s` (`samples[out_s]`)
/// reads from -- the same permutation for every contig, threaded down to
/// `Svar1RecordSource::new`'s bucket remap.
///
/// Keyword-only (#200), which is what removes the hazard specific to this
/// signature: `ref_bytes_per_contig`, `ref_offsets_per_contig`,
/// `alt_bytes_per_contig` and `alt_offsets_per_contig` are four vectors whose
/// types make any permutation of them compile. `regions` and `plan` group the
/// usual quartets; as with the VCF-list path, a non-`None` `plan.max_mem_bytes`
/// is rejected rather than ignored.
#[cfg(feature = "conversion")]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
#[pyfunction]
#[pyo3(signature = (*, svar1_dir, reference_path, output_dir, regions, plan, contig_starts, contig_lens, pos_per_contig, ref_bytes_per_contig, ref_offsets_per_contig, alt_bytes_per_contig, alt_offsets_per_contig, format_fields, format_src_dtypes, sample_idx, ploidy=2, skip_out_of_scope=false, signatures=false, check_ref="e".to_string(), log_level="info".to_string(), tuning=None, log_filter=None, receiver=None))]
fn run_svar1_conversion_pipeline(
    py: Python,
    svar1_dir: String,
    reference_path: Option<String>,
    output_dir: String,
    regions: crate::pipeline_args::RegionSpec,
    plan: crate::pipeline_args::PlanSettings,
    contig_starts: Vec<usize>,
    contig_lens: Vec<usize>,
    pos_per_contig: Vec<Vec<u32>>,
    ref_bytes_per_contig: Vec<Vec<u8>>,
    ref_offsets_per_contig: Vec<Vec<i64>>,
    alt_bytes_per_contig: Vec<Vec<u8>>,
    alt_offsets_per_contig: Vec<Vec<i64>>,
    format_fields: Vec<crate::pipeline_args::FieldTuple>,
    format_src_dtypes: Vec<String>,
    sample_idx: Vec<usize>,
    ploidy: usize,
    skip_out_of_scope: bool,
    signatures: bool,
    check_ref: String,
    log_level: String,
    tuning: Option<crate::tuning::TuningIn>,
    log_filter: Option<String>,
    receiver: Option<Py<PyEventReceiver>>,
) -> PyResult<usize> {
    // Destructured once, here at the boundary -- same shape as
    // `run_conversion_pipeline`: the grouping exists to stop a caller mixing
    // these up, and the body below reads exactly as it did before.
    let crate::pipeline_args::RegionSpec {
        chroms,
        samples,
        region_ranges,
        regions_overlap,
    } = regions;
    let crate::pipeline_args::PlanSettings {
        chunk_size,
        max_threads,
        long_allele_capacity,
        max_mem_bytes,
    } = plan;
    // This path never plans against a byte budget. Rather than accept
    // `max_mem_bytes` and drop it silently -- trading a positional hazard for a
    // semantic one (#200) -- reject it, so a caller that sets one finds out.
    if max_mem_bytes.is_some() {
        return Err(PyValueError::new_err(
            "max_mem_bytes is not honoured by this pipeline; leave it None",
        ));
    }
    let n = chroms.len();
    if [
        contig_starts.len(),
        contig_lens.len(),
        pos_per_contig.len(),
        ref_bytes_per_contig.len(),
        ref_offsets_per_contig.len(),
        alt_bytes_per_contig.len(),
        alt_offsets_per_contig.len(),
    ]
    .iter()
    .any(|&l| l != n)
    {
        return Err(PyValueError::new_err(
            "all per-contig inputs must have the same length as `chroms`",
        ));
    }
    let sample_refs: Vec<&str> = samples.iter().map(|s| s.as_str()).collect();
    let fields = crate::field::parse_manifest(format_fields)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let check_ref: crate::normalize::CheckRef = check_ref.parse().map_err(PyValueError::new_err)?;

    // Parse the region-overlap mode once, up front, so a bad value raises
    // before any output byte is written -- mirrors `run_pgen_conversion_pipeline`.
    let overlap_mode = crate::svar2_view::parse_overlap_mode(&regions_overlap)?;

    let mut ranges_by_chrom: std::collections::HashMap<String, Vec<(u32, u32)>> =
        std::collections::HashMap::new();
    for (chrom, start, end) in region_ranges {
        ranges_by_chrom.entry(chrom).or_default().push((start, end));
    }

    // Move per-contig owned data into jobs before detaching.
    let mut jobs: Vec<_> = Vec::with_capacity(n);
    for i in 0..n {
        jobs.push((
            chroms[i].clone(),
            contig_starts[i],
            contig_lens[i],
            pos_per_contig[i].clone(),
            ref_bytes_per_contig[i].clone(),
            ref_offsets_per_contig[i].clone(),
            alt_bytes_per_contig[i].clone(),
            alt_offsets_per_contig[i].clone(),
        ));
    }

    // See `run_conversion_pipeline`'s sink-construction comment: `EventSink`'s
    // progress buffer is keyed per-chrom, so it's safe under this pipeline's
    // concurrent chrom dispatch too (this pipeline also dispatches chroms
    // concurrently via rayon).
    let sink = match &receiver {
        Some(r) => r.borrow(py).sink(chunk_size as u64),
        None => crate::logging::EventSink::disabled(),
    };
    let level = log_level.clone();

    let results: Vec<Result<u64, crate::error::ConversionError>> = py.detach(|| {
        crate::logging::with_channel_subscriber(sink.clone(), &level, log_filter.as_deref(), || {
            let available_cores = match max_threads {
                Some(t) if t > 0 => t,
                _ => std::thread::available_parallelism().unwrap().get(),
            };
            let plan = crate::budget::plan_thread_budget(available_cores, jobs.len());
            let requested = tuning.unwrap_or_default();
            // An explicit `concurrent_chroms` is honoured, same as the VCF path.
            let concurrent_chroms = requested
                .concurrent_chroms
                .unwrap_or(plan.concurrent_chroms)
                .max(1);
            // Re-sized against the concurrency actually dispatched, which an
            // explicit `concurrent_chroms` can change. `plan.processing_threads`
            // is this same formula evaluated at `plan.concurrent_chroms`, so
            // this is identical whenever the caller did not override it --
            // and correct, rather than a merge pool sized for a concurrency
            // that is not running, when they did.
            let processing_threads = crate::budget::processing_threads(
                available_cores.saturating_sub(1).max(1),
                concurrent_chroms,
                plan.htslib_threads,
            );
            // SVAR1 reads pre-decoded columnar data directly -- there is no
            // separate reader-worker pool to size, so, like
            // `orchestrator::run_vcf_list`, resolve against a nominal 1.
            let resolved = requested
                .resolve(concurrent_chroms, 1)
                .with_merge_threads(processing_threads);
            tracing::info!(
                concurrent_chroms = resolved.concurrent_chroms,
                concurrent_chroms_src = resolved.concurrent_chroms_src(),
                dense_cap = resolved.dense_cap,
                dense_cap_src = resolved.dense_cap_src(),
                merge_threads = resolved.merge_threads,
                merge_threads_src = resolved.merge_threads_src(),
                sample_interval = resolved.sample_interval,
                sample_interval_src = resolved.sample_interval_src(),
                processing_threads,
                "pipeline config (SVAR1)"
            );
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(concurrent_chroms)
                .thread_name(|i| format!("chrom-{}", i))
                .build()
                .expect("build chrom pool");

            pool.install(|| {
                jobs.into_par_iter()
                    .map(|(chrom, start, len, pos, rb, ro, ab, ao)| {
                        orchestrator::process_chromosome(
                            orchestrator::SourceSpec::Svar1 {
                                svar1_dir: svar1_dir.clone(),
                                contig_start: start,
                                n_local: len,
                                pos,
                                ref_bytes: rb,
                                ref_offsets: ro,
                                alt_bytes: ab,
                                alt_offsets: ao,
                                format_fields: fields.clone(),
                                format_src_dtypes: format_src_dtypes.clone(),
                                regions: ranges_by_chrom.get(&chrom).cloned().unwrap_or_default(),
                                overlap: overlap_mode,
                                sample_idx: sample_idx.clone(),
                            },
                            reference_path.as_deref(),
                            &chrom,
                            &output_dir,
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
                            &sink,
                        )
                    })
                    .collect()
            })
        })
    });

    let mut dropped = 0u64;
    for r in results {
        dropped += r?;
    }

    let resolved_fields = crate::field_finalize::finalize_fields(
        std::path::Path::new(&output_dir),
        &chroms,
        &fields,
    )?;
    crate::meta::write_meta(
        std::path::Path::new(&output_dir),
        crate::meta::FORMAT_VERSION,
        &samples,
        &chroms,
        ploidy,
        &resolved_fields,
    )
    .map_err(|e| pyo3::exceptions::PyOSError::new_err(format!("failed to write meta.json: {e}")))?;

    Ok(dropped as usize)
}

#[cfg(feature = "conversion")]
#[pyclass]
pub struct PyEventReceiver {
    tx: crossbeam_channel::Sender<crate::logging::Event>,
    rx: crossbeam_channel::Receiver<crate::logging::Event>,
}

#[cfg(feature = "conversion")]
#[pymethods]
impl PyEventReceiver {
    #[new]
    #[pyo3(signature = (flush_every = 25_000))]
    fn new(flush_every: u64) -> Self {
        let (tx, rx) = crossbeam_channel::unbounded();
        let _ = flush_every; // flush_every consumed when the pipeline builds its EventSink
        PyEventReceiver { tx, rx }
    }

    /// Block up to `millis` for the next event. GIL is released while parked.
    /// Returns a decoded tuple, or None on timeout. Raises StopIteration when
    /// all senders have dropped (channel disconnected).
    fn recv_timeout(&self, py: Python, millis: u64) -> PyResult<Option<Py<PyAny>>> {
        use crossbeam_channel::RecvTimeoutError;
        let res = py.detach(|| {
            self.rx
                .recv_timeout(std::time::Duration::from_millis(millis))
        });
        match res {
            Ok(ev) => Ok(Some(encode_event(py, ev)?)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(pyo3::exceptions::PyStopIteration::new_err(
                "event channel closed",
            )),
        }
    }
}

#[cfg(feature = "conversion")]
impl PyEventReceiver {
    /// Build an EventSink that publishes into this receiver's channel.
    pub fn sink(&self, flush_every: u64) -> crate::logging::EventSink {
        crate::logging::EventSink::new(self.tx.clone(), flush_every)
    }
}

#[cfg(feature = "conversion")]
fn encode_event(py: Python, ev: crate::logging::Event) -> PyResult<Py<PyAny>> {
    use crate::logging::Event::*;
    use pyo3::types::PyTuple;

    fn opt_u64<'py>(py: Python<'py>, v: Option<u64>) -> PyResult<Py<PyAny>> {
        match v {
            Some(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
            None => Ok(py.None()),
        }
    }
    fn opt_str<'py>(py: Python<'py>, v: Option<String>) -> PyResult<Py<PyAny>> {
        match v {
            Some(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
            None => Ok(py.None()),
        }
    }
    fn s<'py>(py: Python<'py>, v: String) -> PyResult<Py<PyAny>> {
        Ok(v.into_pyobject(py)?.into_any().unbind())
    }
    fn u<'py>(py: Python<'py>, v: u64) -> PyResult<Py<PyAny>> {
        Ok(v.into_pyobject(py)?.into_any().unbind())
    }

    let elems: [Py<PyAny>; 5] = match ev {
        ContigStart { chrom, total } => [
            s(py, "contig_start".to_string())?,
            s(py, chrom)?,
            opt_u64(py, total)?,
            py.None(),
            py.None(),
        ],
        Progress { chrom, delta } => [
            s(py, "progress".to_string())?,
            s(py, chrom)?,
            u(py, delta)?,
            py.None(),
            py.None(),
        ],
        ContigDone {
            chrom,
            kept,
            excluded,
            elapsed_ms,
        } => [
            s(py, "contig_done".to_string())?,
            s(py, chrom)?,
            u(py, kept)?,
            u(py, excluded)?,
            u(py, elapsed_ms)?,
        ],
        Log {
            level,
            chrom,
            message,
            target,
        } => [
            s(py, "log".to_string())?,
            s(py, level.as_str().to_string())?,
            opt_str(py, chrom)?,
            s(py, message)?,
            s(py, target)?,
        ],
    };
    Ok(PyTuple::new(py, elems)?.into_any().unbind())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(run_conversion_pipeline, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(run_pgen_conversion_pipeline, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(vcf_gt_fast::_debug_force_htslib_gt, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(run_slice_view, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(svar2_variant_stats, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(run_vcf_list_conversion_pipeline, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(run_svar1_conversion_pipeline, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(index_vcf, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(svar3::py::run_svar3_conversion, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(
        svar3::py::run_svar3_vcf_list_conversion,
        m
    )?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(svar3::py::run_svar3_pgen_conversion, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(svar3::py::run_svar3_svar2_conversion, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(svar3::py::run_svar3_svar1_conversion, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(svar3::py::svar3_remove_store, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(svar3::py::svar3_compose_meta, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(svar3::py::svar3_compress, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(svar3::py::svar3_decompress, m)?)?;
    #[cfg(feature = "conversion")]
    m.add_function(wrap_pyfunction!(svar3::py::run_svar3_view, m)?)?;
    // Exported so `_svar2.py`'s `from_vcf_list` `max_mem` -> `chunk_size`
    // derivation reads the vcf_list pipeline's actual concurrency constants
    // instead of duplicating them as hardcoded Python literals -- see both
    // constants' doc comments in `orchestrator.rs` for why this must stay a
    // single source of truth.
    #[cfg(feature = "conversion")]
    m.add(
        "VCF_LIST_DENSE_CHANNEL_CAP",
        crate::orchestrator::VCF_LIST_DENSE_CHANNEL_CAP,
    )?;
    m.add("SVAR3_MAX_HOT", svar3::cold::MAX_HOT)?;
    m.add("SVAR3_REBUILD_DEMAND", svar3::cold::REBUILD_DEMAND)?;
    #[cfg(feature = "conversion")]
    m.add(
        "VCF_LIST_CONCURRENT_CHROMS",
        crate::orchestrator::VCF_LIST_CONCURRENT_CHROMS,
    )?;
    #[cfg(feature = "conversion")]
    m.add_class::<PyEventReceiver>()?;
    m.add_class::<crate::py_query::PyContigReader>()?;
    #[cfg(feature = "conversion")]
    m.add_class::<svar3::py::PyContigReader3>()?;
    #[cfg(feature = "conversion")]
    m.add_class::<svar3::py::PyMeta3>()?;
    #[cfg(feature = "conversion")]
    m.add_class::<svar3::py::PyChunkCache3>()?;
    m.add_class::<crate::py_query_ranges::PyRangesQuery>()?;
    m.add_class::<crate::py_svar1_query::PySvar1Reader>()?;
    Ok(())
}
