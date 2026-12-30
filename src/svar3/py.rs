//! Python entry points for the SVAR3 writer (`SparseVar3.from_vcf`,
//! `from_vcf_list`, `from_pgen`) and the per-contig reader.
//!
//! Planning mirrors the SVAR2 pipeline of the same source: VCF and PGEN use
//! the sharded planner against `max_mem` (with the source's RAM law); a VCF
//! list runs one contig at a time (every input file is open per contig), as
//! `run_vcf_list`. The SVAR3 dense chunk carries a missing grid next to the
//! genotype grid, so it is charged twice the genotype bits per variant.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::field::{FieldCategory, FieldSpec};
use crate::logging::EventSink;
use crate::orchestrator::SourceSpec;
use crate::pipeline_args::{PlanSettings, RegionSpec};
use crate::svar3::meta::{Meta3, Missingness};
use crate::svar3::reader::{
    BatchIds, BatchOut3, CallsCsr, ContigReader3, IdsQuery, IoMode, OpenOptions3, Overlap,
    ReadError, SiteTable, SlabLayout,
};
use crate::svar3::write::{
    DIRECT_MAX_TILE, Svar2Engine, WriteParams, append_callset, convert, convert_svar2,
};

/// INFO then FORMAT (the `meta.json` field order, as SVAR2), parsed; plus
/// the number of FORMAT fields.
fn parse_fields(spec: Vec<crate::pipeline_args::FieldTuple>) -> PyResult<(Vec<FieldSpec>, usize)> {
    let fields =
        crate::field::parse_manifest(spec).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let n_format = fields
        .iter()
        .filter(|f| f.category == FieldCategory::Format)
        .count();
    Ok((fields, n_format))
}

fn check_shape(ploidy: usize, tile_size: u32, block_size: u32) -> PyResult<()> {
    if ploidy == 0
        || tile_size == 0
        || block_size == 0
        || !(block_size as usize).is_multiple_of(ploidy)
    {
        return Err(PyValueError::new_err(format!(
            "block_size ({block_size}) must be a positive multiple of ploidy ({ploidy}) and \
             tile_size ({tile_size}) positive"
        )));
    }
    Ok(())
}

/// The store's `meta.json` when appending (its ploidy must be `ploidy`;
/// `tile_size`/`block_size` are ignored, and `ilen_prefix` must not ask for
/// a sidecar the store lacks), else a new store's.
fn start_meta(
    append: bool,
    output_dir: &str,
    ploidy: usize,
    tile_size: u32,
    block_size: u32,
    ilen_prefix: bool,
) -> PyResult<Meta3> {
    if !append {
        check_shape(ploidy, tile_size, block_size)?;
        let mut meta = Meta3::new(ploidy as u32, tile_size, block_size, Missingness::Recorded);
        meta.ilen_prefix = ilen_prefix;
        return Ok(meta);
    }
    let meta = Meta3::load(Path::new(output_dir))
        .map_err(|e| PyIOError::new_err(format!("cannot read meta.json: {e}")))?;
    meta.check_writable()
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
    if ilen_prefix && !meta.ilen_prefix {
        return Err(PyValueError::new_err(
            "the store has no ilen_prefix.bin; an append cannot add one",
        ));
    }
    if meta.ploidy as usize != ploidy {
        return Err(PyValueError::new_err(format!(
            "ploidy mismatch: the store has ploidy {}, the source has {ploidy}",
            meta.ploidy
        )));
    }
    Ok(meta)
}

/// [`append_callset`] onto `meta` if `append`, else [`convert`] a new store.
fn write_or_append(
    append: bool,
    sources: Vec<(String, SourceSpec)>,
    store: &Path,
    meta: &mut Meta3,
    params: WriteParams,
    sink: &EventSink,
) -> Result<u64, crate::error::ConversionError> {
    if append {
        append_callset(sources, store, meta, params, sink)
    } else {
        convert(sources, store, meta, params, sink)
    }
}

fn group_ranges(region_ranges: Vec<(String, u32, u32)>) -> HashMap<String, Vec<(u32, u32)>> {
    let mut by_chrom: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
    for (chrom, start, end) in region_ranges {
        by_chrom.entry(chrom).or_default().push((start, end));
    }
    by_chrom
}

fn event_sink(
    py: Python,
    receiver: &Option<Py<crate::PyEventReceiver>>,
    chunk_size: usize,
) -> EventSink {
    match receiver {
        Some(r) => r.borrow(py).sink(chunk_size as u64),
        None => EventSink::disabled(),
    }
}

/// `(available, usable)` cores: `max_threads` (or every core), and one fewer
/// (at least 1) for the pipeline's own threads.
fn cores(max_threads: Option<usize>) -> (usize, usize) {
    let available = match max_threads {
        Some(t) if t > 0 => t,
        _ => std::thread::available_parallelism().map_or(1, |n| n.get()),
    };
    (available, available.saturating_sub(1).max(1))
}

/// Bytes one resident dense chunk variant costs: genotype grid + missing grid
/// + staged FORMAT values.
///
/// SVAR3 readers carry `Presence::Sparse` sets instead of grids. Each set is
/// the smaller of a list and an `S * P`-bit bitset, so a variant's carriers
/// cost at most `S * P / 8` bytes and its (record-shared) missing set at most
/// the same -- the grid terms are still an upper bound on the payload -- plus
/// `HAPSET_FIXED_BYTES` per set, which dominates only at toy widths (charged
/// for both sets, ignoring the missing-set sharing, to stay conservative).
pub(crate) fn per_variant_bytes(n_samples: usize, ploidy: usize, n_format: usize) -> u64 {
    ((2 * n_samples * ploidy / 8
        + 2 * crate::types::HAPSET_FIXED_BYTES as usize
        + n_format * n_samples * crate::types::FORMAT_BYTES_PER_SAMPLE_PER_VARIANT) as u64)
        .max(crate::types::DENSE_CHUNK_META_BYTES_PER_VARIANT)
}

/// Pick the dense chunk size (variants) and plan `(cc, w)` against it.
///
/// An explicit `requested_chunk` is used as given (the planner then honours or
/// refuses it); otherwise the chunk is DERIVED as the largest that makes the
/// core-bound reader count affordable ([`crate::budget::derive_chunk_size`]),
/// capped at `max_chunk`. `max_contig_records` (exact counts only) narrows the
/// resident chunk the RAM law is charged for.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_chunk_and_workers(
    usable_cores: usize,
    n_contigs: usize,
    n_samples: usize,
    per_variant_bytes: u64,
    max_mem_bytes: Option<u64>,
    requested: &crate::tuning::TuningIn,
    requested_chunk: Option<usize>,
    max_chunk: usize,
    max_contig_records: Option<usize>,
    ram: crate::budget::RamLaw,
    byte_units: bool,
) -> Result<(usize, crate::budget::PlanInputs, crate::budget::ShardedPlan), crate::budget::PlanError>
{
    let mut inp = crate::budget::PlanInputs {
        usable_cores,
        n_contigs,
        n_samples,
        chunk_bytes: 0,
        max_mem_bytes,
        concurrent_chroms: requested.concurrent_chroms,
        reader_workers: requested.reader_workers,
        ram,
        units: None,
    };
    let chunk_size = requested_chunk.unwrap_or_else(|| {
        crate::budget::derive_chunk_size(
            &inp,
            per_variant_bytes,
            max_chunk,
            byte_units && max_contig_records.is_some(),
        )
    });
    let resident = max_contig_records.map_or(chunk_size, |m| chunk_size.min(m));
    inp.chunk_bytes = per_variant_bytes * resident as u64;
    // Byte-balanced shard units (and a backlog sized to them) need the
    // contig record count; without it the legacy unit sizing applies.
    if byte_units {
        inp.units = max_contig_records.map(|m| crate::budget::UnitSizing {
            per_variant_bytes,
            chunk_size,
            max_contig_records: m as u64,
        });
    }
    let plan = crate::budget::plan_sharded(inp)?;
    Ok((chunk_size, inp, plan))
}

/// `"requested"` / `"planned"` provenance tag for the config log line.
fn src_tag<T>(requested: Option<T>) -> &'static str {
    if requested.is_some() {
        "requested"
    } else {
        "planned"
    }
}

/// Convert a bgzipped VCF/BCF into a new SVAR3 store at `output_dir` and
/// commit its `meta.json`. Returns the number of out-of-scope ALTs dropped.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, vcf_path, reference_path, output_dir, regions, plan, fields=None, ploidy=2, tile_size=1_000_000, block_size=1024, skip_out_of_scope=false, check_ref="e".to_string(), log_level="info".to_string(), log_filter=None, receiver=None, append=false, ilen_prefix=false, tuning=None, chunk_size_request=None))]
pub fn run_svar3_conversion(
    py: Python,
    vcf_path: String,
    reference_path: Option<String>,
    output_dir: String,
    regions: RegionSpec,
    plan: PlanSettings,
    fields: Option<crate::pipeline_args::FieldSpec>,
    ploidy: usize,
    tile_size: u32,
    block_size: u32,
    skip_out_of_scope: bool,
    check_ref: String,
    log_level: String,
    log_filter: Option<String>,
    receiver: Option<Py<crate::PyEventReceiver>>,
    append: bool,
    ilen_prefix: bool,
    tuning: Option<crate::tuning::TuningIn>,
    chunk_size_request: Option<usize>,
) -> PyResult<usize> {
    let RegionSpec {
        chroms,
        samples,
        region_ranges,
        regions_overlap,
    } = regions;
    let PlanSettings {
        chunk_size,
        max_threads,
        long_allele_capacity,
        max_mem_bytes,
    } = plan;
    let overlap = crate::svar2_view::parse_overlap_mode(&regions_overlap)?;
    let crate::pipeline_args::FieldSpec {
        info: mut raw_fields,
        format: format_fields,
    } = fields.unwrap_or_default();
    raw_fields.extend(format_fields);
    let (fields, n_format) = parse_fields(raw_fields)?;
    let check_ref: crate::normalize::CheckRef = check_ref.parse().map_err(PyValueError::new_err)?;
    let mut meta = start_meta(
        append,
        &output_dir,
        ploidy,
        tile_size,
        block_size,
        ilen_prefix,
    )?;
    let ranges_by_chrom = group_ranges(region_ranges);
    let sink = event_sink(py, &receiver, chunk_size);
    let level = log_level.clone();

    let result: Result<u64, crate::error::ConversionError> = py.detach(|| {
        crate::logging::with_channel_subscriber(sink.clone(), &level, log_filter.as_deref(), || {
            let (_, usable_cores) = cores(max_threads);
            let per_variant_bytes = per_variant_bytes(samples.len(), ploidy, n_format);
            let costs = crate::contig_cost::estimate_contig_costs(&vcf_path, &chroms);
            let max_contig_records = if costs.exact_counts {
                costs.values.values().copied().max().map(|m| m as usize)
            } else {
                None
            };
            let requested = tuning.unwrap_or_default();
            let (chunk_size, plan_inputs, sharded) = plan_chunk_and_workers(
                usable_cores,
                chroms.len(),
                samples.len(),
                per_variant_bytes,
                max_mem_bytes,
                &requested,
                chunk_size_request,
                chunk_size,
                max_contig_records,
                crate::budget::RamLaw::VCF,
                true,
            )?;
            let tuning = requested.resolve(sharded.concurrent_chroms, sharded.reader_workers);
            let overshard = tuning.overshard();
            let processing_threads = crate::budget::processing_threads_for(
                usable_cores,
                sharded.concurrent_chroms,
                sharded.reader_workers,
            );
            let resolved = tuning.with_merge_threads(processing_threads);
            let processing_threads = resolved.merge_threads;
            let htslib_threads = crate::budget::fallback_htslib_threads(sharded.reader_workers);
            let (unit_records, pending_budget_bytes) =
                crate::budget::sized_backlog(&plan_inputs, sharded);
            tracing::info!(
                concurrent_chroms = sharded.concurrent_chroms,
                concurrent_chroms_src = src_tag(requested.concurrent_chroms),
                reader_workers = sharded.reader_workers,
                reader_workers_src = src_tag(requested.reader_workers),
                chunk_size,
                chunk_size_src = src_tag(chunk_size_request),
                overshard,
                processing_threads,
                tile_size,
                block_size,
                "svar3 pipeline config"
            );

            let sources: Vec<(String, SourceSpec)> = chroms
                .iter()
                .map(|chrom| {
                    let src = SourceSpec::Vcf {
                        vcf_path: vcf_path.clone(),
                        htslib_threads,
                        reader_workers: sharded.reader_workers,
                        overshard,
                        contig_records: if costs.exact_counts {
                            costs.values.get(chrom.as_str()).copied()
                        } else {
                            None
                        },
                        pending_budget_bytes,
                        unit_records,
                        regions: ranges_by_chrom.get(chrom).cloned().unwrap_or_default(),
                        overlap,
                    };
                    (chrom.clone(), src)
                })
                .collect();
            write_or_append(
                append,
                sources,
                Path::new(&output_dir),
                &mut meta,
                WriteParams {
                    hap_coding: None,
                    samples: samples.clone(),
                    sources: vec![vcf_path.clone()],
                    fasta: reference_path.clone(),
                    chunk_size,
                    skip_out_of_scope,
                    check_ref,
                    processing_threads,
                    dense_cap: resolved.dense_cap,
                    long_allele_capacity,
                    concurrent_contigs: sharded.concurrent_chroms,
                    encode_threads: usable_cores,
                    fields: fields.clone(),
                },
                &sink,
            )
        })
    });
    Ok(result? as usize)
}

/// Convert N single-sample VCF/BCFs (`SparseVar3.from_vcf_list`) into a new
/// SVAR3 store: ONE callset, k-way merged per contig (spec §5.2). A site
/// absent from a file is hom-ref for that file's sample; an in-file no-call
/// is missing. `samples[i]` is `vcf_paths[i]`'s sample;
/// `contig_membership[c][i]` is whether `vcf_paths[i]` has records on
/// `regions.chroms[c]` (non-members are never opened, as `run_vcf_list`).
/// Contigs run one at a time. Returns the number of out-of-scope ALTs dropped.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, vcf_paths, reference_path, output_dir, regions, plan, contig_membership, fields=None, ploidy=2, tile_size=1_000_000, block_size=1024, skip_out_of_scope=false, check_ref="e".to_string(), log_level="info".to_string(), log_filter=None, receiver=None, append=false, ilen_prefix=false, tuning=None, chunk_size_request=None))]
pub fn run_svar3_vcf_list_conversion(
    py: Python,
    vcf_paths: Vec<String>,
    reference_path: Option<String>,
    output_dir: String,
    regions: RegionSpec,
    plan: PlanSettings,
    contig_membership: Vec<Vec<bool>>,
    fields: Option<crate::pipeline_args::FieldSpec>,
    ploidy: usize,
    tile_size: u32,
    block_size: u32,
    skip_out_of_scope: bool,
    check_ref: String,
    log_level: String,
    log_filter: Option<String>,
    receiver: Option<Py<crate::PyEventReceiver>>,
    append: bool,
    ilen_prefix: bool,
    tuning: Option<crate::tuning::TuningIn>,
    chunk_size_request: Option<usize>,
) -> PyResult<usize> {
    let RegionSpec {
        chroms,
        samples,
        region_ranges,
        regions_overlap,
    } = regions;
    let PlanSettings {
        chunk_size,
        max_threads,
        long_allele_capacity,
        max_mem_bytes: _,
    } = plan;
    if contig_membership.len() != chroms.len()
        || contig_membership.iter().any(|m| m.len() != vcf_paths.len())
    {
        return Err(PyValueError::new_err(
            "contig_membership must have one row per contig and one column per input file",
        ));
    }
    if samples.len() != vcf_paths.len() {
        return Err(PyValueError::new_err(
            "samples must be parallel to vcf_paths (one sample per file)",
        ));
    }
    let overlap = crate::svar2_view::parse_overlap_mode(&regions_overlap)?;
    let crate::pipeline_args::FieldSpec {
        info: mut raw_fields,
        format: format_fields,
    } = fields.unwrap_or_default();
    raw_fields.extend(format_fields);
    let (fields, _) = parse_fields(raw_fields)?;
    let check_ref: crate::normalize::CheckRef = check_ref.parse().map_err(PyValueError::new_err)?;
    let mut meta = start_meta(
        append,
        &output_dir,
        ploidy,
        tile_size,
        block_size,
        ilen_prefix,
    )?;
    let ranges_by_chrom = group_ranges(region_ranges);
    let chunk_size = chunk_size_request.unwrap_or(chunk_size);
    let sink = event_sink(py, &receiver, chunk_size);
    let level = log_level.clone();

    let result: Result<u64, crate::error::ConversionError> = py.detach(|| {
        crate::logging::with_channel_subscriber(sink.clone(), &level, log_filter.as_deref(), || {
            let (available_cores, usable_cores) = cores(max_threads);
            let concurrent = crate::orchestrator::VCF_LIST_CONCURRENT_CHROMS;
            let processing_threads =
                crate::budget::plan_thread_budget(available_cores, concurrent).processing_threads;
            let resolved = tuning
                .unwrap_or_default()
                .resolve(concurrent, 1)
                .with_merge_threads(processing_threads);
            let processing_threads = resolved.merge_threads;
            tracing::info!(
                n_files = vcf_paths.len(),
                processing_threads,
                tile_size,
                block_size,
                "svar3 pipeline config (VCF list)"
            );
            let sources: Vec<(String, SourceSpec)> = chroms
                .iter()
                .zip(contig_membership)
                .map(|(chrom, members)| {
                    let src = SourceSpec::VcfList {
                        vcf_paths: vcf_paths.clone(),
                        // Inline decode, as `run_vcf_list`: N files are open
                        // per contig, so per-file htslib threads only add
                        // arenas.
                        htslib_threads: 0,
                        regions: ranges_by_chrom.get(chrom).cloned().unwrap_or_default(),
                        overlap,
                        members,
                    };
                    (chrom.clone(), src)
                })
                .collect();
            write_or_append(
                append,
                sources,
                Path::new(&output_dir),
                &mut meta,
                WriteParams {
                    hap_coding: None,
                    samples: samples.clone(),
                    sources: vcf_paths.clone(),
                    fasta: reference_path.clone(),
                    chunk_size,
                    skip_out_of_scope,
                    check_ref,
                    processing_threads,
                    dense_cap: resolved.dense_cap,
                    long_allele_capacity,
                    concurrent_contigs: concurrent,
                    encode_threads: usable_cores,
                    fields: fields.clone(),
                },
                &sink,
            )
        })
    });
    Ok(result? as usize)
}

/// Convert a PLINK2 PGEN (`SparseVar3.from_pgen`) into a new SVAR3 store.
/// A PGEN no-call is recorded as missing (spec §5.5). Diploid.
///
/// Per contig `c`: `.pvar` variant index range `contig_ranges[c]`. The `.pgen` (and one
/// `.pgen` per dosage field, `dosage_paths` in field order) is memory-mapped and decoded
/// natively; `n_file_samples` is its `.psam` row count and `sample_idx[o]` the `.psam` row
/// of output sample `o` (as `SparseVar2.from_pgen`; a contig is sharded across `reader_workers` decoders).
/// Returns the number of out-of-scope ALTs dropped.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, pgen_path, pvar_path, reference_path, output_dir, regions, plan, contig_ranges, dosage_fields, dosage_paths, n_file_samples, sample_idx, tile_size=1_000_000, block_size=1024, skip_out_of_scope=false, check_ref="e".to_string(), log_level="info".to_string(), log_filter=None, receiver=None, append=false, ilen_prefix=false, tuning=None, chunk_size_request=None, max_tile_records=None))]
pub fn run_svar3_pgen_conversion(
    py: Python,
    pgen_path: String,
    pvar_path: String,
    reference_path: Option<String>,
    output_dir: String,
    regions: RegionSpec,
    plan: PlanSettings,
    contig_ranges: Vec<(usize, usize)>,
    dosage_fields: Vec<crate::pipeline_args::FieldTuple>,
    dosage_paths: Vec<String>,
    n_file_samples: u32,
    sample_idx: Vec<u32>,
    tile_size: u32,
    block_size: u32,
    skip_out_of_scope: bool,
    check_ref: String,
    log_level: String,
    log_filter: Option<String>,
    receiver: Option<Py<crate::PyEventReceiver>>,
    append: bool,
    ilen_prefix: bool,
    tuning: Option<crate::tuning::TuningIn>,
    chunk_size_request: Option<usize>,
    max_tile_records: Option<usize>,
) -> PyResult<usize> {
    let RegionSpec {
        chroms,
        samples,
        region_ranges,
        regions_overlap,
    } = regions;
    let PlanSettings {
        chunk_size,
        max_threads,
        long_allele_capacity,
        max_mem_bytes,
    } = plan;
    // PGEN is diploid-only.
    let ploidy = 2usize;
    let (fields, n_format) = parse_fields(dosage_fields)?;
    if chroms.len() != contig_ranges.len() {
        return Err(PyValueError::new_err(
            "chroms and contig_ranges must be the same length",
        ));
    }
    if dosage_paths.len() != fields.len() {
        return Err(PyValueError::new_err(
            "dosage_paths must supply one path per dosage field",
        ));
    }
    if sample_idx.len() != samples.len() {
        return Err(PyValueError::new_err(
            "sample_idx must have one entry per sample",
        ));
    }
    let overlap = crate::svar2_view::parse_overlap_mode(&regions_overlap)?;
    let check_ref: crate::normalize::CheckRef = check_ref.parse().map_err(PyValueError::new_err)?;
    let mut meta = start_meta(
        append,
        &output_dir,
        ploidy,
        tile_size,
        block_size,
        ilen_prefix,
    )?;
    let ranges_by_chrom = group_ranges(region_ranges);
    let sink = event_sink(py, &receiver, chunk_size);
    let level = log_level.clone();

    let result: Result<u64, crate::error::ConversionError> = py.detach(|| {
        crate::logging::with_channel_subscriber(sink.clone(), &level, log_filter.as_deref(), || {
            // mmap + header parse run off the GIL; errors map as any conversion error.
            let crate::pgen_native::PgenInputs {
                file,
                dosage_files,
                samples: sample_map,
            } = crate::pgen_native::open_inputs(
                &pgen_path,
                &dosage_paths,
                n_file_samples,
                &sample_idx,
            )?;
            let (_, usable_cores) = cores(max_threads);
            // A contig's `.pvar` index range is its exact record count.
            let max_records = contig_ranges.iter().map(|&(lo, hi)| hi - lo).max();
            // As SVAR2's PGEN pipeline: byte-balanced shard units decoded by
            // `reader_workers` native decoders, with a real reorder backlog.
            let requested = tuning.unwrap_or_default();
            // Hardcall chunks are sparse, priced from a decoded sample of the
            // data itself (windows of consecutive variants; the worst one
            // sets the price). Only needed when a memory budget makes the
            // price matter; any sampling failure prices dense.
            let slot_bytes = if n_format == 0 && max_mem_bytes.is_some() {
                let t = std::time::Instant::now();
                let windows = crate::pgen_native::sample_windows(
                    &contig_ranges,
                    crate::pgen_native::SLOT_SAMPLE_WINDOWS,
                    crate::pgen_native::SLOT_SAMPLE_WINDOW_LEN,
                );
                let sampled =
                    crate::pgen_native::sample_sparse_slot_bytes(&file, &sample_map, &windows)
                        .map_err(|e| {
                            tracing::debug!(error = %e, "slot sampling failed; pricing dense");
                        })
                        .ok();
                let price = crate::budget::pgen_slot_variant_bytes(
                    samples.len(),
                    ploidy,
                    n_format,
                    sampled.as_deref(),
                );
                tracing::info!(
                    windows = windows.len(),
                    slot_variant_bytes = price,
                    dense_variant_bytes = per_variant_bytes(samples.len(), ploidy, n_format),
                    sample_ms = t.elapsed().as_millis() as u64,
                    "pgen slot price"
                );
                price
            } else {
                per_variant_bytes(samples.len(), ploidy, n_format)
            };
            let (chunk_size, plan_inputs, sharded) = plan_chunk_and_workers(
                usable_cores,
                chroms.len(),
                samples.len(),
                slot_bytes,
                max_mem_bytes,
                &crate::tuning::TuningIn {
                    reader_workers: crate::budget::pgen_reader_request(
                        requested.reader_workers,
                        requested.overshard,
                        n_format,
                    )?,
                    ..requested
                },
                chunk_size_request,
                chunk_size,
                max_records,
                crate::budget::RamLaw::pgen(
                    n_format,
                    samples.len(),
                    // The open tile's records (exact, from Python); the whole
                    // contig when unknown -- an upper bound.
                    max_tile_records.or(max_records).map_or(0, |r| r as u64),
                )
                .with_pvar_buffer(crate::pvar::buffer_bytes(
                    &pvar_path,
                    overlap == crate::svar2_view::OverlapMode::Pos,
                    max_records.map_or(0, |r| r as u64),
                )?),
                true,
            )?;
            let concurrent = sharded.concurrent_chroms;
            let (unit_records, pending_budget_bytes) =
                crate::budget::sized_backlog(&plan_inputs, sharded);
            let partial = requested.resolve(concurrent, sharded.reader_workers);
            let overshard = partial.overshard();
            let processing_threads = crate::budget::processing_threads_for(
                usable_cores,
                concurrent,
                sharded.reader_workers,
            );
            let resolved = partial.with_merge_threads(processing_threads);
            let processing_threads = resolved.merge_threads;
            let sources: Vec<(String, SourceSpec)> = chroms
                .iter()
                .zip(&contig_ranges)
                .map(|(chrom, &(lo, hi))| {
                    let src = SourceSpec::Pgen {
                        pgen_path: pgen_path.clone(),
                        pvar_path: pvar_path.clone(),
                        var_start: lo,
                        var_end: hi,
                        file: Arc::clone(&file),
                        dosage_files: dosage_files.clone(),
                        dosage_paths: dosage_paths.clone(),
                        regions: ranges_by_chrom.get(chrom).cloned().unwrap_or_default(),
                        overlap,
                        samples: Arc::clone(&sample_map),
                        reader_workers: sharded.reader_workers,
                        overshard,
                        pending_budget_bytes,
                        unit_records,
                    };
                    (chrom.clone(), src)
                })
                .collect();
            tracing::info!(
                concurrent_chroms = concurrent,
                concurrent_chroms_src = src_tag(requested.concurrent_chroms),
                reader_workers = sharded.reader_workers,
                reader_workers_src = src_tag(requested.reader_workers),
                overshard,
                chunk_size,
                chunk_size_src = src_tag(chunk_size_request),
                processing_threads,
                tile_size,
                block_size,
                "svar3 pipeline config (PGEN)"
            );
            write_or_append(
                append,
                sources,
                Path::new(&output_dir),
                &mut meta,
                WriteParams {
                    hap_coding: None,
                    samples: samples.clone(),
                    sources: vec![pgen_path.clone()],
                    fasta: reference_path.clone(),
                    chunk_size,
                    skip_out_of_scope,
                    check_ref,
                    processing_threads,
                    dense_cap: resolved.dense_cap,
                    long_allele_capacity,
                    concurrent_contigs: concurrent,
                    encode_threads: usable_cores,
                    fields: fields.clone(),
                },
                &sink,
            )
        })
    });
    Ok(result? as usize)
}

/// How [`convert_unknown`] picks its threads.
enum UnknownPlan {
    /// By core count only, like SVAR2's `from_svar1`.
    Svar1,
    /// The direct engine, which plans its own contig concurrency and memory
    /// ([`crate::budget::plan_svar2_direct`]); [`crate::budget::plan_svar2`]
    /// for tiles it does not take. `strict_mem`: the caller set `max_mem`, so
    /// refuse a budget too small for the conversion.
    Svar2 {
        tuning: crate::tuning::TuningIn,
        strict_mem: bool,
        /// Replace an output that exists.
        overwrite: bool,
    },
}

/// Write a new `missingness = "unknown"` store from per-contig sources that
/// carry no no-calls (SVAR1/SVAR2), with threads planned per `how`.
#[allow(clippy::too_many_arguments)]
fn convert_unknown(
    py: Python,
    sources: Vec<(String, SourceSpec)>,
    output_dir: &str,
    samples: Vec<String>,
    source_paths: Vec<String>,
    fasta: Option<String>,
    fields: Vec<FieldSpec>,
    ploidy: usize,
    tile_size: u32,
    block_size: u32,
    plan: PlanSettings,
    check_ref: crate::normalize::CheckRef,
    log_level: String,
    receiver: Option<Py<crate::PyEventReceiver>>,
    how: UnknownPlan,
    ilen_prefix: bool,
) -> PyResult<usize> {
    check_shape(ploidy, tile_size, block_size)?;
    let mut meta = Meta3::new(ploidy as u32, tile_size, block_size, Missingness::Unknown);
    meta.ilen_prefix = ilen_prefix;
    let sink = event_sink(py, &receiver, plan.chunk_size);
    let result: Result<u64, crate::error::ConversionError> = py.detach(|| {
        crate::logging::with_channel_subscriber(sink.clone(), &log_level, None, || {
            let (available_cores, usable_cores) = cores(plan.max_threads);
            let replace = match &how {
                UnknownPlan::Svar1 => None,
                UnknownPlan::Svar2 { overwrite, .. } => Some(*overwrite),
            };
            // Only SVAR2 sources look at it.
            let mut engine = Svar2Engine::Merge;
            let (label, requested, concurrent, processing, encode_threads) = match how {
                UnknownPlan::Svar1 => {
                    let tp = crate::budget::plan_thread_budget(available_cores, sources.len());
                    (
                        "SVAR1",
                        crate::tuning::TuningIn::default(),
                        tp.concurrent_chroms,
                        tp.processing_threads,
                        usable_cores,
                    )
                }
                UnknownPlan::Svar2 {
                    tuning, strict_mem, ..
                } if tile_size <= DIRECT_MAX_TILE => {
                    engine = Svar2Engine::Direct {
                        budget: plan.max_mem_bytes,
                        strict: strict_mem,
                    };
                    // 0 lets the engine choose; this is what it chooses when
                    // memory does not bind.
                    let concurrent = tuning
                        .concurrent_chroms
                        .unwrap_or_else(|| available_cores.min(8).min(sources.len()).max(1));
                    ("SVAR2", tuning, concurrent, 1, available_cores)
                }
                UnknownPlan::Svar2 {
                    tuning, strict_mem, ..
                } => {
                    let n_format = fields
                        .iter()
                        .filter(|f| f.category == crate::field::FieldCategory::Format)
                        .count();
                    let inp = crate::budget::PlanInputs {
                        usable_cores: available_cores,
                        n_contigs: sources.len(),
                        n_samples: samples.len(),
                        chunk_bytes: per_variant_bytes(samples.len(), ploidy, n_format)
                            * plan.chunk_size as u64,
                        max_mem_bytes: plan.max_mem_bytes,
                        concurrent_chroms: tuning.concurrent_chroms,
                        reader_workers: None,
                        ram: crate::budget::RamLaw::VCF,
                        units: None,
                    };
                    let p = crate::budget::plan_svar2(&inp, strict_mem)?;
                    (
                        "SVAR2",
                        tuning,
                        p.concurrent_chroms,
                        p.processing_threads,
                        p.encode_threads,
                    )
                }
            };
            let resolved = requested
                .resolve(concurrent, 1)
                .with_merge_threads(processing);
            tracing::info!(
                concurrent_chroms = concurrent,
                concurrent_chroms_src = src_tag(requested.concurrent_chroms),
                processing_threads = resolved.merge_threads,
                encode_threads,
                tile_size,
                block_size,
                "svar3 pipeline config ({label})"
            );
            let params_concurrent = match engine {
                Svar2Engine::Direct { .. } => requested.concurrent_chroms.unwrap_or(0),
                Svar2Engine::Merge => concurrent,
            };
            convert_svar2(
                sources,
                Path::new(output_dir),
                &mut meta,
                WriteParams {
                    hap_coding: None,
                    samples,
                    sources: source_paths,
                    fasta,
                    chunk_size: plan.chunk_size,
                    skip_out_of_scope: false,
                    check_ref,
                    processing_threads: resolved.merge_threads,
                    dense_cap: resolved.dense_cap,
                    long_allele_capacity: plan.long_allele_capacity,
                    concurrent_contigs: params_concurrent,
                    encode_threads,
                    fields,
                },
                engine,
                replace,
                &sink,
            )
        })
    });
    Ok(result? as usize)
}

/// Convert a finished SVAR2 store (`SparseVar3.from_svar2`) into a new SVAR3
/// store with `missingness = "unknown"` (SVAR2 records no no-calls). Each
/// contig's atoms are re-emitted from the SVAR2 var_key columns and dense
/// tables (`Svar2RecordSource`). `sample_idx[s]` is the SVAR2 sample index
/// of output sample `regions.samples[s]`; `n_src_samples` is the SVAR2
/// store's sample count. `fields` are SVAR2 fields with the store's resolved
/// dtypes. A record is kept iff its position lies in one of its contig's
/// `regions.region_ranges` (none: the whole contig). Converts with the direct
/// engine ([`Svar2Engine::Direct`]) on `plan.max_threads` threads within
/// `plan.max_mem_bytes`; `strict_mem` refuses a budget too small instead of
/// running anyway. Returns 0.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, svar2_dir, output_dir, regions, plan, sample_idx, n_src_samples, ploidy, fields, tile_size=1_000_000, block_size=1024, log_level="info".to_string(), receiver=None, ilen_prefix=false, tuning=None, strict_mem=false, overwrite=false))]
pub fn run_svar3_svar2_conversion(
    py: Python,
    svar2_dir: String,
    output_dir: String,
    regions: RegionSpec,
    plan: PlanSettings,
    sample_idx: Vec<usize>,
    n_src_samples: usize,
    ploidy: usize,
    fields: Vec<crate::pipeline_args::FieldTuple>,
    tile_size: u32,
    block_size: u32,
    log_level: String,
    receiver: Option<Py<crate::PyEventReceiver>>,
    ilen_prefix: bool,
    tuning: Option<crate::tuning::TuningIn>,
    strict_mem: bool,
    overwrite: bool,
) -> PyResult<usize> {
    let RegionSpec {
        chroms,
        samples,
        region_ranges,
        regions_overlap,
    } = regions;
    if regions_overlap != "pos" {
        return Err(PyValueError::new_err(
            "SVAR2 conversion filters regions by position only (regions_overlap='pos')",
        ));
    }
    if sample_idx.len() != samples.len() {
        return Err(PyValueError::new_err(
            "sample_idx must have one entry per sample",
        ));
    }
    if let Some(&s) = sample_idx.iter().find(|&&s| s >= n_src_samples) {
        return Err(PyValueError::new_err(format!(
            "sample index {s} out of range for a {n_src_samples}-sample SVAR2 store"
        )));
    }
    let (fields, _) = parse_fields(fields)?;
    let ranges_by_chrom = group_ranges(region_ranges);
    let sources: Vec<(String, SourceSpec)> = chroms
        .iter()
        .map(|chrom| {
            let src = SourceSpec::Svar2 {
                store: svar2_dir.clone(),
                n_samples: n_src_samples,
                sample_idx: sample_idx.clone(),
                regions: ranges_by_chrom.get(chrom).cloned().unwrap_or_default(),
            };
            (chrom.clone(), src)
        })
        .collect();
    convert_unknown(
        py,
        sources,
        &output_dir,
        samples,
        vec![svar2_dir.clone()],
        // Atoms are already normalized; the synthetic REF bases of
        // `Svar2RecordSource` must never meet a FASTA.
        None,
        fields,
        ploidy,
        tile_size,
        block_size,
        plan,
        crate::normalize::CheckRef::Error,
        log_level,
        receiver,
        UnknownPlan::Svar2 {
            tuning: tuning.unwrap_or_default(),
            strict_mem,
            overwrite,
        },
        ilen_prefix,
    )
}

/// Convert a biallelic SVAR1 store (`SparseVar3.from_svar1`) into a new SVAR3
/// store with `missingness = "unknown"` (SVAR1 records no no-calls). Same
/// per-contig inputs as SVAR2's `run_svar1_conversion_pipeline`
/// (`Svar1RecordSource`). Returns 0.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, svar1_dir, reference_path, output_dir, regions, plan, contig_starts, contig_lens, pos_per_contig, ref_bytes_per_contig, ref_offsets_per_contig, alt_bytes_per_contig, alt_offsets_per_contig, format_fields, format_src_dtypes, sample_idx, ploidy=2, tile_size=1_000_000, block_size=1024, check_ref="e".to_string(), log_level="info".to_string(), receiver=None, ilen_prefix=false))]
pub fn run_svar3_svar1_conversion(
    py: Python,
    svar1_dir: String,
    reference_path: Option<String>,
    output_dir: String,
    regions: RegionSpec,
    plan: PlanSettings,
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
    tile_size: u32,
    block_size: u32,
    check_ref: String,
    log_level: String,
    receiver: Option<Py<crate::PyEventReceiver>>,
    ilen_prefix: bool,
) -> PyResult<usize> {
    let RegionSpec {
        chroms,
        samples,
        region_ranges,
        regions_overlap,
    } = regions;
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
    if sample_idx.len() != samples.len() {
        return Err(PyValueError::new_err(
            "sample_idx must have one entry per sample",
        ));
    }
    let (fields, _) = parse_fields(format_fields)?;
    let check_ref: crate::normalize::CheckRef = check_ref.parse().map_err(PyValueError::new_err)?;
    let overlap = crate::svar2_view::parse_overlap_mode(&regions_overlap)?;
    let ranges_by_chrom = group_ranges(region_ranges);
    let per_contig = pos_per_contig
        .into_iter()
        .zip(ref_bytes_per_contig)
        .zip(ref_offsets_per_contig)
        .zip(alt_bytes_per_contig)
        .zip(alt_offsets_per_contig);
    let sources: Vec<(String, SourceSpec)> = per_contig
        .enumerate()
        .map(|(i, ((((pos, rb), ro), ab), ao))| {
            let chrom = &chroms[i];
            let src = SourceSpec::Svar1 {
                svar1_dir: svar1_dir.clone(),
                contig_start: contig_starts[i],
                n_local: contig_lens[i],
                pos,
                ref_bytes: rb,
                ref_offsets: ro,
                alt_bytes: ab,
                alt_offsets: ao,
                format_fields: fields.clone(),
                format_src_dtypes: format_src_dtypes.clone(),
                regions: ranges_by_chrom.get(chrom).cloned().unwrap_or_default(),
                overlap,
                sample_idx: sample_idx.clone(),
            };
            (chrom.clone(), src)
        })
        .collect();
    convert_unknown(
        py,
        sources,
        &output_dir,
        samples,
        vec![svar1_dir.clone()],
        reference_path,
        fields,
        ploidy,
        tile_size,
        block_size,
        plan,
        check_ref,
        log_level,
        receiver,
        UnknownPlan::Svar1,
        ilen_prefix,
    )
}

/// Delete the directory `path` (`SparseVar3.from_*(overwrite=True)`) while
/// holding its SVAR3 writer lock, so a store another process is writing is
/// never deleted from under it: raises `OSError` if the lock is held.
#[pyfunction]
pub fn svar3_remove_store(py: Python, path: String) -> PyResult<()> {
    py.detach(|| crate::svar3::write::remove_store(Path::new(&path)))?;
    Ok(())
}

/// Validate that the stores in `parts` (`(store, contigs)`) can be combined
/// into one store (`SparseVar3.subset_contigs` / `concat` /
/// `split_by_contig`); with `output_dir`, commit the combined `meta.json`
/// there (its contig directories already copied, linked or moved). Raises `ValueError` on
/// mismatched stores, unknown or repeated contigs.
#[pyfunction]
#[pyo3(signature = (parts, output_dir=None))]
pub fn svar3_compose_meta(
    py: Python,
    parts: Vec<(String, Vec<String>)>,
    output_dir: Option<String>,
) -> PyResult<()> {
    py.detach(|| {
        guard(|| {
            let parts: Vec<(&Path, Vec<String>)> = parts
                .iter()
                .map(|(p, c)| (Path::new(p.as_str()), c.clone()))
                .collect();
            match &output_dir {
                Some(out) => {
                    crate::svar3::view::commit_composed(&parts, Path::new(out)).map(|_| ())
                }
                None => crate::svar3::view::compose_meta(&parts, None).map(|_| ()),
            }
        })
    })??;
    Ok(())
}

fn rewrite_opts(
    threads: Option<usize>,
    overwrite: bool,
    batch_bytes: Option<u64>,
) -> crate::svar3::compress::RewriteOpts {
    let d = crate::svar3::compress::RewriteOpts::default();
    crate::svar3::compress::RewriteOpts {
        threads,
        overwrite,
        batch_bytes: batch_bytes.unwrap_or(d.batch_bytes),
    }
}

/// Write a cold copy of the store `source_dir` at `output_dir`
/// (`SparseVar3.compress`): `codecs` are codec names (`"Z"`, `"H"`), `level`
/// the zstd level.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (source_dir, output_dir, codecs, level=19, threads=None, overwrite=false, batch_bytes=None))]
pub fn svar3_compress(
    py: Python,
    source_dir: String,
    output_dir: String,
    codecs: Vec<String>,
    level: i32,
    threads: Option<usize>,
    overwrite: bool,
    batch_bytes: Option<u64>,
) -> PyResult<()> {
    use crate::svar3::cold::Codec;
    let opts = rewrite_opts(threads, overwrite, batch_bytes);
    let codecs = codecs
        .iter()
        .map(|c| match c.as_str() {
            "Z" => Ok(Codec::Z),
            "H" => Ok(Codec::H),
            other => Err(PyValueError::new_err(format!(
                "unknown codec {other:?}; expected \"Z\" or \"H\""
            ))),
        })
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(|| {
        guard(|| {
            crate::svar3::compress::compress_store(
                Path::new(&source_dir),
                Path::new(&output_dir),
                &codecs,
                level,
                opts,
            )
        })
    })??;
    Ok(())
}

/// Write a hot copy of the store `source_dir` at `output_dir`
/// (`SparseVar3.decompress`).
#[pyfunction]
#[pyo3(signature = (source_dir, output_dir, threads=None, overwrite=false, batch_bytes=None))]
pub fn svar3_decompress(
    py: Python,
    source_dir: String,
    output_dir: String,
    threads: Option<usize>,
    overwrite: bool,
    batch_bytes: Option<u64>,
) -> PyResult<()> {
    let opts = rewrite_opts(threads, overwrite, batch_bytes);
    py.detach(|| {
        guard(|| {
            crate::svar3::compress::decompress_store(
                Path::new(&source_dir),
                Path::new(&output_dir),
                opts,
            )
        })
    })??;
    Ok(())
}

/// `(field, op, threshold, keep_missing, scope)` from Python.
type PyCallFilter = (usize, String, f64, bool, Option<Vec<u32>>);

/// Write a region/sample/field subset of the SVAR3 store `source_dir` as a
/// new store at `output_dir` (`SparseVar3.write_view`). `contigs` and
/// `regions` (one sorted `[(start, end)]` list per contig) use the source's
/// contig spellings; `samples` and `fields` index the source's samples and
/// `meta.fields` (fields ascending). `call_filter` is `(field, op,
/// threshold, keep_missing, scope)` with `scope` source sample indices or
/// `None` for all. `drop_empty_sites`: drop the sites hom-ref for every
/// kept haplotype after the filter (`ViewParams::drop_empty_sites`).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, source_dir, output_dir, contigs, regions, regions_overlap, samples, fields, call_filter=None, drop_empty_sites=false, threads=None, log_level="info".to_string(), receiver=None))]
pub fn run_svar3_view(
    py: Python,
    source_dir: String,
    output_dir: String,
    contigs: Vec<String>,
    regions: Vec<Vec<(u32, u32)>>,
    regions_overlap: String,
    samples: Vec<u32>,
    fields: Vec<usize>,
    call_filter: Option<PyCallFilter>,
    drop_empty_sites: bool,
    threads: Option<usize>,
    log_level: String,
    receiver: Option<Py<crate::PyEventReceiver>>,
) -> PyResult<()> {
    use crate::svar3::view::{CallFilter3, CmpOp, ViewParams, write_view};
    let overlap = parse_overlap(&regions_overlap)?;
    let call_filter = call_filter
        .map(|(field, op, threshold, keep_missing, scope)| {
            let op = CmpOp::parse(&op).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "call_filter op must be one of <, <=, >, >=, ==, !=; got {op:?}"
                ))
            })?;
            Ok::<_, PyErr>(CallFilter3 {
                field,
                op,
                threshold,
                keep_missing,
                scope: scope.map(|s| s.into_iter().collect()),
            })
        })
        .transpose()?;
    let (threads, _) = cores(threads);
    let params = ViewParams {
        contigs,
        regions,
        overlap,
        samples,
        fields,
        call_filter,
        drop_empty_sites,
        threads,
    };
    let sink = event_sink(py, &receiver, 1);
    // A panic on a corrupt source becomes OSError, as for the readers.
    py.detach(|| {
        guard(|| {
            crate::logging::with_channel_subscriber(sink.clone(), &log_level, None, || {
                write_view(
                    Path::new(&source_dir),
                    Path::new(&output_dir),
                    &params,
                    &sink,
                )
            })
        })
    })??;
    Ok(())
}

/// Guards running now ([`guard`]); while > 0 the panic hook is silent.
static QUIET_GUARDS: AtomicUsize = AtomicUsize::new(0);

/// Install (once) a panic hook that defers to the previous hook unless a
/// [`guard`] is running. A process-wide counter, not a thread-local: reader
/// panics are raised on rayon worker threads, not on the guard's thread.
/// Swapping hooks per call instead would race between concurrent guards
/// (one could restore another's no-op hook for good). The cost: a panic in
/// other genoray Rust code that overlaps a running guard is not printed
/// either (it is still raised as usual).
fn install_quiet_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(wrap_quiet(prev));
    });
}

type PanicHook = Box<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send + 'static>;

/// `prev`, silenced while a [`guard`] is running.
fn wrap_quiet(prev: PanicHook) -> PanicHook {
    Box::new(move |info| {
        if QUIET_GUARDS.load(Ordering::SeqCst) == 0 {
            prev(info);
        }
    })
}

/// Run a reader call, turning a panic into `OSError("store is corrupt:
/// ...")`, which `except Exception` catches, without printing the Rust
/// panic message to stderr. A backstop: the reader returns
/// [`ReadError::Corrupt`] for the corruption it detects, so a panic here
/// means a check was missed.
fn guard<T>(f: impl FnOnce() -> T) -> PyResult<T> {
    catch_quiet(f).map_err(|msg| PyIOError::new_err(format!("store is corrupt: {msg}")))
}

/// `catch_unwind` with the panic message silenced ([`install_quiet_hook`]);
/// `Err` carries the panic's message.
fn catch_quiet<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    install_quiet_hook();
    run_counted(f)
}

/// The body of [`catch_quiet`] without installing the hook.
fn run_counted<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    QUIET_GUARDS.fetch_add(1, Ordering::SeqCst);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    QUIET_GUARDS.fetch_sub(1, Ordering::SeqCst);
    r.map_err(|payload| {
        payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "reader panicked".to_string())
    })
}

/// `regions_overlap` as the reader's [`Overlap`].
fn parse_overlap(s: &str) -> PyResult<Overlap> {
    match s {
        "variant" => Ok(Overlap::Variant),
        "pos" => Ok(Overlap::Pos),
        _ => Err(PyValueError::new_err(format!(
            "regions_overlap must be 'variant' or 'pos'; got {s:?}"
        ))),
    }
}

/// `genoray.MissingnessUnknownError(msg)` (a `ValueError` subclass), as the
/// Python layer raises; plain `ValueError` if it cannot be imported.
fn missingness_unknown(py: Python<'_>, msg: &str) -> PyErr {
    py.import("genoray._errors")
        .and_then(|m| m.getattr("MissingnessUnknownError"))
        .and_then(|cls| cls.call1((msg,)))
        .map(PyErr::from_value)
        .unwrap_or_else(|_| PyValueError::new_err(msg.to_string()))
}

/// A reader error as a Python exception: corruption is
/// `OSError("store is corrupt: ...")`, missing optional data (e.g. no
/// site-id map) a plain `OSError`, a field/meta mismatch `ValueError`.
fn read_err(e: ReadError) -> PyErr {
    match e {
        ReadError::Corrupt(m) => PyIOError::new_err(format!("store is corrupt: {m}")),
        ReadError::Field(f) => PyValueError::new_err(f.to_string()),
        ReadError::Unsupported(m) => PyIOError::new_err(m),
    }
}

/// One contig of an SVAR3 store opened for querying (spec §8).
///
/// Haplotype ids are global: `sample_index * ploidy + p` over `meta.samples`.
/// Every entry point validates haps before calling the reader, which panics
/// on out-of-range input.
#[pyclass]
pub struct PyContigReader3 {
    inner: ContigReader3,
    ploidy: u32,
    missingness: Missingness,
    n_callsets: usize,
}

fn csr_into_dict<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    prefix: &str,
    csr: CallsCsr,
) -> PyResult<()> {
    // Each column's Vec becomes its numpy array's buffer: no copy.
    let CallsCsr {
        offsets,
        pos,
        ilen,
        allele_offsets,
        alleles,
        fields,
    } = csr;
    d.set_item(format!("{prefix}pos"), PyArray1::from_vec(py, pos))?;
    d.set_item(format!("{prefix}ilen"), PyArray1::from_vec(py, ilen))?;
    d.set_item(format!("{prefix}allele"), PyArray1::from_vec(py, alleles))?;
    d.set_item(
        format!("{prefix}str_off"),
        PyArray1::from_vec(py, allele_offsets),
    )?;
    d.set_item(format!("{prefix}off"), PyArray1::from_vec(py, offsets))?;
    if prefix.is_empty() {
        // Raw bytes per selected field; Python views them in the field's
        // `meta.json` dtype.
        let vals: Vec<Bound<'py, PyArray1<u8>>> = fields
            .into_iter()
            .map(|(_, v)| PyArray1::from_vec(py, v))
            .collect();
        d.set_item("fields", vals)?;
    }
    Ok(())
}

impl PyContigReader3 {
    #[allow(clippy::too_many_arguments)]
    fn run<'py>(
        &self,
        py: Python<'py>,
        cells: Vec<(u32, u32)>,
        regions: Vec<(u32, u32)>,
        missing: bool,
        fields: Vec<usize>,
        overlap: Overlap,
        sort_cells: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if missing && self.missingness != Missingness::Recorded {
            return Err(missingness_unknown(
                py,
                "missing=True needs a store whose missingness is 'recorded'; this \
                 store's is 'unknown' (no-calls were never stored)",
            ));
        }
        let n_fields = self.inner.fields().len();
        if let Some(&f) = fields.iter().find(|&&f| f >= n_fields) {
            return Err(PyValueError::new_err(format!(
                "field index {f} out of range (store has {n_fields} fields)"
            )));
        }
        let out = py
            .detach(|| {
                guard(|| {
                    if sort_cells {
                        self.inner
                            .query_batch_sorted(&cells, &regions, missing, &fields, overlap)
                    } else {
                        self.inner
                            .query_batch_overlap(&cells, &regions, missing, &fields, overlap)
                    }
                })
            })?
            .map_err(read_err)?;
        let d = PyDict::new(py);
        let BatchOut3 { calls, missing: m } = out;
        csr_into_dict(py, &d, "", calls)?;
        if missing {
            csr_into_dict(py, &d, "m_", m)?;
        }
        Ok(d)
    }

    /// Region-major `(region, hap)` cells over `n_regions` regions and
    /// `haps` (default: every hap), each hap checked.
    fn cells(&self, n_regions: usize, haps: Option<Vec<u32>>) -> PyResult<Vec<(u32, u32)>> {
        let haps = haps.unwrap_or_else(|| (0..self.inner.n_haps()).collect());
        for &h in &haps {
            self.check_hap(h)?;
        }
        let mut cells = Vec::with_capacity(n_regions * haps.len());
        for r in 0..n_regions as u32 {
            cells.extend(haps.iter().map(|&h| (r, h)));
        }
        Ok(cells)
    }

    /// Cells and regions of `(region i, sample i)` pairs: every ploid of
    /// sample i against region i, each hap checked.
    #[allow(clippy::type_complexity)]
    fn pair_cells(
        &self,
        starts: Vec<u32>,
        ends: Vec<u32>,
        samples: Vec<u32>,
    ) -> PyResult<(Vec<(u32, u32)>, Vec<(u32, u32)>)> {
        if starts.len() != ends.len() || starts.len() != samples.len() {
            return Err(PyValueError::new_err(
                "starts, ends and samples must have the same length",
            ));
        }
        let ploidy = self.ploidy;
        let mut cells = Vec::with_capacity(samples.len() * ploidy as usize);
        for (i, &s) in samples.iter().enumerate() {
            for p in 0..ploidy {
                let h = s
                    .checked_mul(ploidy)
                    .and_then(|x| x.checked_add(p))
                    .ok_or_else(|| PyValueError::new_err(format!("sample index {s} overflows")))?;
                self.check_hap(h)?;
                cells.push((i as u32, h));
            }
        }
        Ok((cells, starts.into_iter().zip(ends).collect()))
    }

    fn check_hap(&self, h: u32) -> PyResult<()> {
        if h >= self.inner.n_haps() {
            return Err(PyValueError::new_err(format!(
                "haplotype {h} out of range (store has {} haplotypes)",
                self.inner.n_haps()
            )));
        }
        Ok(())
    }
}

/// A decoded-chunk cache with a byte budget, shared by the contig readers
/// of one `SparseVar3`.
#[pyclass(module = "genoray._core")]
pub struct PyChunkCache3(std::sync::Arc<super::cold::ChunkCache>);

#[pymethods]
impl PyChunkCache3 {
    #[new]
    fn new(max_bytes: u64) -> Self {
        Self(std::sync::Arc::new(super::cold::ChunkCache::new(max_bytes)))
    }

    /// Owner ids with resident plain site rows, their bytes, and the number
    /// of plain-list builds so far. Test hooks.
    #[pyo3(name = "_plain_stats")]
    fn plain_stats(&self) -> (Vec<u32>, u64, u64) {
        self.0.plain_stats()
    }

    /// Bytes of plain-list rebuilds admitted by demand, and the demand
    /// (stored chunk bytes) counted toward evicted lists' rebuilds. Test hook.
    #[pyo3(name = "_rebuild_stats")]
    fn rebuild_stats(&self) -> (u64, u64) {
        self.0.rebuild_stats()
    }

    /// Bytes of hap-dictionary pattern masks resident now. Test hook.
    #[pyo3(name = "_mask_bytes")]
    fn mask_bytes(&self) -> u64 {
        self.0.mask_bytes()
    }

    /// Bytes resident now (decoded chunks, plain site rows, pattern masks).
    /// Test hook.
    #[pyo3(name = "_resident_bytes")]
    fn resident_bytes(&self) -> u64 {
        self.0.resident_bytes()
    }
}

/// A store's parsed `meta.json`, shared by every contig reader opened from
/// it (one parse per `SparseVar3`, not one per contig). Sample names are
/// held apart from the shared `Meta3` (which has them emptied), so the
/// Python layer can read the rest of the metadata as small JSON and fetch
/// the names only when it needs them.
#[pyclass]
pub struct PyMeta3 {
    meta: Arc<Meta3>,
    samples: Vec<String>,
}

#[pymethods]
impl PyMeta3 {
    /// Parse and check `store/meta.json` (format major, required features);
    /// `OSError` naming the problem.
    #[staticmethod]
    fn load(store: String) -> PyResult<Self> {
        let mut meta = guard(|| Meta3::load(Path::new(&store)))?
            .map_err(|e| PyIOError::new_err(format!("cannot read meta.json of {store}: {e}")))?;
        let samples = std::mem::take(&mut meta.samples);
        Ok(Self {
            meta: Arc::new(meta),
            samples,
        })
    }

    /// The metadata as JSON, with `samples` emptied (see `n_samples` and
    /// `samples`).
    fn json(&self) -> PyResult<String> {
        serde_json::to_string(&*self.meta).map_err(|e| PyIOError::new_err(e.to_string()))
    }

    #[getter]
    fn n_samples(&self) -> usize {
        self.samples.len()
    }

    /// Sample names in store order.
    fn samples(&self) -> Vec<String> {
        self.samples.clone()
    }

    /// `Meta3::load` calls so far in this process. Test hook.
    #[staticmethod]
    #[pyo3(name = "_load_count")]
    fn load_count() -> usize {
        super::meta::load_count()
    }
}

#[pymethods]
impl PyContigReader3 {
    /// `verify_checksums`: check each chunk's CRC-32 on first read
    /// ([`OpenOptions3`]); `ValueError` on a store without checksums.
    /// `cache`: the store-wide decoded-chunk cache of cold stores
    /// (`OpenOptions3::cache`; per-query view caches can pin up to 64
    /// decoded chunks per concurrent task beyond its budget); omitted: a
    /// private default-budget cache (one reader used alone).
    /// `io`: `"prefetch"` (default; `MADV_RANDOM` plus explicit WILLNEED of
    /// the spans a batch or stream reads) or `"mmap"` (kernel readahead).
    #[new]
    #[pyo3(signature = (store, contig, cache=None, verify_checksums=false, meta=None, io="prefetch"))]
    fn new(
        store: String,
        contig: String,
        cache: Option<PyRef<'_, PyChunkCache3>>,
        verify_checksums: bool,
        meta: Option<PyRef<'_, PyMeta3>>,
        io: &str,
    ) -> PyResult<Self> {
        let io = match io {
            "prefetch" => IoMode::Prefetch,
            "mmap" => IoMode::Mmap,
            other => {
                return Err(PyValueError::new_err(format!(
                    "io must be \"prefetch\" or \"mmap\", got {other:?}"
                )));
            }
        };
        let store = Path::new(&store);
        // Guarded as a backstop: `Meta3::load` / `ContigReader3::open` return
        // `io::Error` for the corruption they detect (a bad meta.json or
        // index raises `OSError` through the `map_err`s below); the guard
        // only catches a missed check so it cannot panic across the FFI
        // boundary.
        let meta = match meta {
            Some(m) => Arc::clone(&m.meta),
            None => Arc::new(
                guard(|| Meta3::load(store))?
                    .map_err(|e| PyIOError::new_err(format!("cannot read meta.json: {e}")))?,
            ),
        };
        let opts = OpenOptions3 {
            verify_checksums,
            cache: cache.map_or_else(|| OpenOptions3::default().cache, |c| c.0.clone()),
            io,
        };
        let inner = guard(|| ContigReader3::open_with(store, &contig, &meta, opts))?.map_err(
            |e| match e.kind() {
                std::io::ErrorKind::InvalidInput => PyValueError::new_err(e.to_string()),
                _ => PyIOError::new_err(format!("cannot open contig {contig:?}: {e}")),
            },
        )?;
        Ok(Self {
            inner,
            ploidy: meta.ploidy,
            missingness: meta.missingness,
            n_callsets: meta.callsets.len(),
        })
    }

    #[getter]
    fn n_haps(&self) -> u32 {
        self.inner.n_haps()
    }

    /// Check every chunk of the contig against its CRC-32
    /// (`ContigReader3::verify_checksums`); returns the number of non-empty
    /// chunks checked. `ValueError` if the store has no checksums,
    /// `OSError` naming the first bad chunk. Releases the GIL.
    fn verify_checksums(&self, py: Python<'_>) -> PyResult<u64> {
        py.detach(|| guard(|| self.inner.verify_checksums()))?
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::InvalidInput => PyValueError::new_err(e.to_string()),
                _ => PyIOError::new_err(format!("store is corrupt: {e}")),
            })
    }

    /// Check a store's `meta.json` the way readers do (format major,
    /// required features); `OSError` naming the problem.
    #[staticmethod]
    fn check_meta(store: String) -> PyResult<()> {
        guard(|| Meta3::load(Path::new(&store)))?
            .map(|_| ())
            .map_err(|e| PyIOError::new_err(format!("cannot read meta.json of {store}: {e}")))
    }

    /// Every callset's listed site positions (u32, 0-based) on this contig:
    /// per callset its SNP rows then its indel rows, each sorted. For tools
    /// and benches; the store's site lists are compact (`sites.bin`).
    fn site_positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let v = py.detach(|| guard(|| self.inner.site_positions()))?;
        Ok(PyArray1::from_vec(py, v))
    }

    /// Calls (and, if `missing`, no-call atoms) of every requested hap in
    /// every region, cells region-major: `cell = r * len(haps) + j`. `haps`
    /// defaults to all haps of the store. `fields` (indices into
    /// `meta.fields`) adds a `fields` list: per field, the calls' values as
    /// raw bytes in its dtype. `overlap` is `"variant"` (default) or
    /// `"pos"` ([`Overlap`]). Releases the GIL while querying.
    #[pyo3(signature = (regions, haps=None, missing=false, fields=Vec::new(), overlap="variant"))]
    fn decode_batch<'py>(
        &self,
        py: Python<'py>,
        regions: Vec<(u32, u32)>,
        haps: Option<Vec<u32>>,
        missing: bool,
        fields: Vec<usize>,
        overlap: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let overlap = parse_overlap(overlap)?;
        let cells = self.cells(regions.len(), haps)?;
        self.run(py, cells, regions, missing, fields, overlap, false)
    }

    /// GVL-clipped length change (`ContigReader3::region_ilen`) of every
    /// requested hap (default: all) in every region, as a flat i32 vector,
    /// cells region-major as `decode_batch`. Reads no allele bytes; releases
    /// the GIL while querying.
    #[pyo3(signature = (regions, haps=None))]
    fn region_ilen_batch<'py>(
        &self,
        py: Python<'py>,
        regions: Vec<(u32, u32)>,
        haps: Option<Vec<u32>>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let cells = self.cells(regions.len(), haps)?;
        let out = py
            .detach(|| guard(|| self.inner.region_ilen_batch(&cells, &regions)))?
            .map_err(read_err)?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// `ilen_prefix` (spec §5.6) at each of `tiles` for each of `haps`
    /// (default: every hap), as a flat i32 vector, tile-major. Raises
    /// `FileNotFoundError` if the store has no `ilen_prefix.bin`.
    #[pyo3(signature = (tiles, haps=None))]
    fn ilen_prefix<'py>(
        &self,
        py: Python<'py>,
        tiles: Vec<u32>,
        haps: Option<Vec<u32>>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        if !self.inner.has_ilen_prefix() {
            return Err(pyo3::exceptions::PyFileNotFoundError::new_err(
                "this SVAR3 store has no ilen_prefix.bin; write it with ilen_prefix=True",
            ));
        }
        let haps = haps.unwrap_or_else(|| (0..self.inner.n_haps()).collect());
        for &h in &haps {
            self.check_hap(h)?;
        }
        let out = guard(|| {
            let mut out = Vec::with_capacity(tiles.len() * haps.len());
            for &t in &tiles {
                for &h in &haps {
                    out.push(self.inner.ilen_prefix(t, h).expect("checked above"));
                }
            }
            out
        })?;
        Ok(PyArray1::from_vec(py, out))
    }

    /// Per-site call counts for each region, from stored counts only (no hap
    /// scan). Rows are region-major, sorted by `(pos, class, key)` within a
    /// region; `allele`/`str_off` are the ALT bytes (empty for a pure DEL).
    /// `overlap` as in `decode_batch`.
    #[pyo3(signature = (regions, overlap="variant"))]
    fn call_rate_batch<'py>(
        &self,
        py: Python<'py>,
        regions: Vec<(u32, u32)>,
        overlap: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let overlap = parse_overlap(overlap)?;
        let per_region: Vec<Vec<crate::svar3::reader::SiteCount>> = py
            .detach(|| {
                guard(|| {
                    regions
                        .iter()
                        .map(|&(s, e)| self.inner.site_counts_overlap(s, e, overlap))
                        .collect::<Result<_, _>>()
                })
            })?
            .map_err(read_err)?;
        let n: usize = per_region.iter().map(Vec::len).sum();
        let (mut region, mut pos, mut ilen) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let (mut n_listed, mut n_missing) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut alleles: Vec<u8> = Vec::new();
        let mut str_off: Vec<i64> = vec![0];
        guard(|| -> Result<(), ReadError> {
            for (r, sites) in per_region.iter().enumerate() {
                for sc in sites {
                    let (il, alt) = self.inner.alt_of(sc.class, sc.key)?;
                    region.push(r as u32);
                    pos.push(sc.pos as i32);
                    ilen.push(il);
                    n_listed.push(sc.n_listed_haps as i64);
                    n_missing.push(sc.n_missing as i64);
                    alleles.extend_from_slice(alt.bytes());
                    str_off.push(alleles.len() as i64);
                }
            }
            Ok(())
        })?
        .map_err(read_err)?;
        let d = PyDict::new(py);
        d.set_item("region", PyArray1::from_vec(py, region))?;
        d.set_item("pos", PyArray1::from_vec(py, pos))?;
        d.set_item("ilen", PyArray1::from_vec(py, ilen))?;
        d.set_item("n_listed", PyArray1::from_vec(py, n_listed))?;
        d.set_item("n_missing", PyArray1::from_vec(py, n_missing))?;
        d.set_item("allele", PyArray1::from_vec(py, alleles))?;
        d.set_item("str_off", PyArray1::from_vec(py, str_off))?;
        Ok(d)
    }

    /// Dense marker slab (`ContigReader3::dense_slab`) into `out`, a
    /// C-contiguous `uint8` array of shape `(len(positions), H)` for
    /// `layout="site"` or `(H, len(positions))` for `"hap"`, `H` = the
    /// number of `haps` (default: every hap). `positions` strictly
    /// increasing; `alleles` one ASCII base per position. Releases the GIL.
    #[pyo3(signature = (positions, out, haps=None, alleles=None, layout="site"))]
    fn dense_slab(
        &self,
        py: Python<'_>,
        positions: PyReadonlyArray1<'_, u32>,
        out: &Bound<'_, PyArray2<u8>>,
        haps: Option<Vec<u32>>,
        alleles: Option<PyReadonlyArray1<'_, u8>>,
        layout: &str,
    ) -> PyResult<()> {
        let layout = match layout {
            "site" => SlabLayout::Site,
            "hap" => SlabLayout::Hap,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "layout must be 'site' or 'hap'; got {layout:?}"
                )));
            }
        };
        if self.missingness != Missingness::Recorded {
            return Err(missingness_unknown(
                py,
                "dense_slab needs a store whose missingness is 'recorded'; this \
                 store's is 'unknown' (no-calls were never stored)",
            ));
        }
        let haps = haps.unwrap_or_else(|| (0..self.inner.n_haps()).collect());
        for &h in &haps {
            self.check_hap(h)?;
        }
        let pos = positions.as_slice()?;
        if pos.windows(2).any(|w| w[0] >= w[1]) {
            return Err(PyValueError::new_err(
                "positions must be strictly increasing",
            ));
        }
        let alleles = alleles.as_ref().map(|a| a.as_slice()).transpose()?;
        if alleles.is_some_and(|a| a.len() != pos.len()) {
            return Err(PyValueError::new_err("need one allele per position"));
        }
        let want = match layout {
            SlabLayout::Site => [pos.len(), haps.len()],
            SlabLayout::Hap => [haps.len(), pos.len()],
        };
        // `try_`: `out` may alias `positions` / `alleles` (held readonly).
        let mut rw = out.try_readwrite().map_err(|_| {
            PyValueError::new_err(
                "out must be a writeable array that does not share memory with \
                 positions or alleles",
            )
        })?;
        if rw.shape() != want {
            return Err(PyValueError::new_err(format!(
                "out has shape {:?}, expected {want:?}",
                rw.shape()
            )));
        }
        let buf = rw
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("out must be a C-contiguous uint8 array"))?;
        py.detach(|| guard(|| self.inner.dense_slab(pos, alleles, &haps, layout, buf)))?
            .map_err(read_err)
    }

    /// One `(region i, sample samples[i])` pair per row; cells are
    /// `i * ploidy + p`. `samples` are sample indices into `meta.samples`.
    /// `fields` as in `decode_batch`.
    #[pyo3(signature = (starts, ends, samples, missing, fields=Vec::new()))]
    fn decode_pairs<'py>(
        &self,
        py: Python<'py>,
        starts: Vec<u32>,
        ends: Vec<u32>,
        samples: Vec<u32>,
        missing: bool,
        fields: Vec<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (cells, regions) = self.pair_cells(starts, ends, samples)?;
        self.run(py, cells, regions, missing, fields, Overlap::Variant, false)
    }

    /// Sparse `(region, hap)` cells: `haps` holds `width` haps per region,
    /// row-major, and cell `i * width + j` is `haps[i * width + j]` against
    /// region `i`. Cells are read in file order unless `sort_cells` is false;
    /// the output is the same either way. `fields` as in `decode_batch`.
    #[pyo3(signature = (starts, ends, haps, width, missing, fields, overlap="variant", sort_cells=true))]
    #[allow(clippy::too_many_arguments)]
    fn decode_cells<'py>(
        &self,
        py: Python<'py>,
        starts: PyReadonlyArray1<'py, u32>,
        ends: PyReadonlyArray1<'py, u32>,
        haps: PyReadonlyArray1<'py, u32>,
        width: usize,
        missing: bool,
        fields: Vec<usize>,
        overlap: &str,
        sort_cells: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let overlap = parse_overlap(overlap)?;
        let (starts, ends, haps) = (starts.as_array(), ends.as_array(), haps.as_array());
        if starts.len() != ends.len() || Some(haps.len()) != starts.len().checked_mul(width) {
            return Err(PyValueError::new_err(
                "starts and ends must have the same length R, and haps R * width",
            ));
        }
        if u32::try_from(haps.len()).is_err() {
            return Err(PyValueError::new_err(format!(
                "{} (region, haplotype) cells exceed the 2**32 - 1 of one call; \
                 split the query",
                haps.len()
            )));
        }
        let mut cells = Vec::with_capacity(haps.len());
        for (i, &h) in haps.iter().enumerate() {
            self.check_hap(h)?;
            cells.push(((i / width) as u32, h));
        }
        let regions = starts.iter().copied().zip(ends.iter().copied()).collect();
        self.run(py, cells, regions, missing, fields, overlap, sort_cells)
    }

    /// `region_ilen_batch` over `(region i, sample i)` pairs, as
    /// `decode_pairs`: a flat i32 vector of `len(samples) * ploidy` entries,
    /// pair-major. Reads no allele bytes; releases the GIL while querying.
    fn region_ilen_pairs<'py>(
        &self,
        py: Python<'py>,
        starts: Vec<u32>,
        ends: Vec<u32>,
        samples: Vec<u32>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let (cells, regions) = self.pair_cells(starts, ends, samples)?;
        let out = py
            .detach(|| guard(|| self.inner.region_ilen_batch(&cells, &regions)))?
            .map_err(read_err)?;
        Ok(PyArray1::from_vec(py, out))
    }
}

/// `BatchIds` as a dict of numpy arrays (no copies): `off` (u64), `site`
/// (u32), `m_off` / `m_site` with `missing`, and with `subset` the
/// `subset_*` columns, `call_local` and `m_local`.
fn ids_into_dict<'py>(
    py: Python<'py>,
    out: BatchIds,
    missing: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let BatchIds {
        cell_offsets,
        call_site,
        missing_offsets,
        missing_site,
        subset,
    } = out;
    d.set_item("off", PyArray1::from_vec(py, cell_offsets))?;
    d.set_item("site", PyArray1::from_vec(py, call_site))?;
    if missing {
        d.set_item("m_off", PyArray1::from_vec(py, missing_offsets))?;
        d.set_item("m_site", PyArray1::from_vec(py, missing_site))?;
    }
    if let Some(s) = subset {
        site_table_into_dict(py, &d, "subset_", s.sites)?;
        d.set_item("call_local", PyArray1::from_vec(py, s.call_local))?;
        if missing {
            d.set_item("m_local", PyArray1::from_vec(py, s.missing_local))?;
        }
    }
    Ok(d)
}

fn site_table_into_dict<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    prefix: &str,
    t: SiteTable,
) -> PyResult<()> {
    d.set_item(
        format!("{prefix}site_id"),
        PyArray1::from_vec(py, t.site_id),
    )?;
    d.set_item(format!("{prefix}pos"), PyArray1::from_vec(py, t.pos))?;
    d.set_item(format!("{prefix}class"), PyArray1::from_vec(py, t.class))?;
    d.set_item(format!("{prefix}key"), PyArray1::from_vec(py, t.key))?;
    d.set_item(
        format!("{prefix}del_len"),
        PyArray1::from_vec(py, t.del_len),
    )?;
    Ok(())
}

impl PyContigReader3 {
    fn run_ids<'py>(
        &self,
        py: Python<'py>,
        cells: Vec<(u32, u32)>,
        regions: Vec<(u32, u32)>,
        q: IdsQuery,
    ) -> PyResult<Bound<'py, PyDict>> {
        if q.want_missing && self.missingness != Missingness::Recorded {
            return Err(missingness_unknown(
                py,
                "missing=True needs a store whose missingness is 'recorded'; this \
                 store's is 'unknown' (no-calls were never stored)",
            ));
        }
        let out = py
            .detach(|| guard(|| self.inner.query_batch_ids(&cells, &regions, q)))?
            .map_err(read_err)?;
        ids_into_dict(py, out, q.want_missing)
    }
}

#[pymethods]
impl PyContigReader3 {
    /// Contig-stable site ids (`ContigReader3::query_batch_ids`) of every
    /// requested hap's calls in every region, cells region-major as
    /// `decode_batch`. Returns a dict: `off` (u64, n_cells + 1) and `site`
    /// (u32 ids, calls in `decode_batch` order); with `missing`, `m_off` /
    /// `m_site`; with `subset`, the batch's distinct sites (`subset_site_id`
    /// ascending, `subset_pos`, `subset_class` 0 SNP / 1 indel, `subset_key`,
    /// `subset_del_len`) and `call_local` / `m_local`, each call's index into
    /// them. Releases the GIL.
    #[pyo3(signature = (regions, haps=None, missing=false, overlap="variant", subset=false, sort_cells=true))]
    #[allow(clippy::too_many_arguments)]
    fn query_batch_ids<'py>(
        &self,
        py: Python<'py>,
        regions: Vec<(u32, u32)>,
        haps: Option<Vec<u32>>,
        missing: bool,
        overlap: &str,
        subset: bool,
        sort_cells: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let overlap = parse_overlap(overlap)?;
        let cells = self.cells(regions.len(), haps)?;
        let q = IdsQuery {
            want_missing: missing,
            overlap,
            subset,
            sort_cells,
        };
        self.run_ids(py, cells, regions, q)
    }

    /// `query_batch_ids` over `(region i, sample i)` pairs, cells
    /// `i * ploidy + p` as `decode_pairs` (the GenVarLoader batch shape).
    #[pyo3(signature = (starts, ends, samples, missing=false, subset=false, sort_cells=true))]
    #[allow(clippy::too_many_arguments)]
    fn query_pairs_ids<'py>(
        &self,
        py: Python<'py>,
        starts: Vec<u32>,
        ends: Vec<u32>,
        samples: Vec<u32>,
        missing: bool,
        subset: bool,
        sort_cells: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (cells, regions) = self.pair_cells(starts, ends, samples)?;
        let q = IdsQuery {
            want_missing: missing,
            overlap: Overlap::Variant,
            subset,
            sort_cells,
        };
        self.run_ids(py, cells, regions, q)
    }

    /// Number of site ids on this contig (the union of every callset's
    /// site list).
    fn n_site_ids(&self) -> PyResult<u64> {
        guard(|| self.inner.n_site_ids())?.map_err(read_err)
    }

    /// Site table for ids `[start, end)` (`end` defaults to `n_site_ids`):
    /// dict of `site_id`, `pos`, `class`, `key`, `del_len`.
    #[pyo3(signature = (start=0, end=None))]
    fn site_table<'py>(
        &self,
        py: Python<'py>,
        start: u64,
        end: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n = guard(|| self.inner.n_site_ids())?.map_err(read_err)?;
        let end = end.unwrap_or(n);
        if end > n || start > end {
            return Err(PyValueError::new_err(format!(
                "site id range [{start}, {end}) is outside [0, {n})"
            )));
        }
        let t = py
            .detach(|| guard(|| self.inner.site_table(start..end)))?
            .map_err(read_err)?;
        let d = PyDict::new(py);
        site_table_into_dict(py, &d, "", t)?;
        Ok(d)
    }

    /// INFO row of site `id` in callset `callset`'s `info/*.bin` files, or
    /// `None` if that callset does not list the site.
    fn site_info_row(&self, callset: usize, id: u32) -> PyResult<Option<usize>> {
        let n = self.n_callsets;
        if callset >= n {
            return Err(PyValueError::new_err(format!(
                "callset {callset} out of range (store has {n})"
            )));
        }
        guard(|| self.inner.site_info_row(callset, id))?.map_err(read_err)
    }

    /// Callset index of global hap `hap`.
    fn hap_callset(&self, hap: u32) -> PyResult<usize> {
        self.check_hap(hap)?;
        Ok(self.inner.hap_callset(hap))
    }

    /// The long-allele LUT as `(alleles u8, offsets u64)` copies (the Rust
    /// API, `ContigReader3::long_allele_lut`, is zero-copy). Offsets are
    /// validated first (monotone, starting at 0, within the alleles):
    /// corrupt ones raise `OSError`.
    #[allow(clippy::type_complexity)]
    fn long_allele_lut<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<u8>>, Bound<'py, PyArray1<u64>>)> {
        let v = guard(|| self.inner.long_allele_lut())?.map_err(read_err)?;
        let offs: Vec<u64> = (0..=v.n_rows())
            .map_while(|i| v.offset(i))
            .take(v.offsets_le.len() / 8)
            .collect();
        Ok((
            PyArray1::from_slice(py, v.alleles),
            PyArray1::from_vec(py, offs),
        ))
    }

    /// `MADV_RANDOM` (or back to normal) on this contig's `chunks.bin`.
    fn advise_random(&self, random: bool) -> PyResult<()> {
        self.inner
            .advise_chunks_random(random)
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// Biobank shape with byte-sized units: the chunk is derived with the
    /// unit-sized backlog charged, so the derived reader count survives the
    /// final `memory_fits` and an explicit request for it is honoured.
    #[test]
    fn byte_units_derived_chunk_agrees_with_final_fit() {
        let pvb = per_variant_bytes(1_000_000, 2, 0);
        let plan = |workers: Option<usize>| {
            let requested = crate::tuning::TuningIn {
                reader_workers: workers,
                ..Default::default()
            };
            plan_chunk_and_workers(
                119,
                1,
                1_000_000,
                pvb,
                Some(1_000_000_000_000),
                &requested,
                None,
                25_000,
                Some(15_000_000),
                crate::budget::RamLaw::VCF,
                true,
            )
        };
        let (_, _, derived) = plan(None).expect("default plan fits");
        assert_eq!(derived.reader_workers, 88);
        let (_, _, explicit) = plan(Some(88)).expect("explicit w=88 is honoured");
        assert_eq!(explicit.reader_workers, 88);
    }

    /// PGEN plans one reader for dosage runs (the cores go to the pack pool) and
    /// many for hardcall-only runs; an explicit `Tuning` request wins either way.
    #[test]
    fn pgen_dosage_runs_plan_one_reader() {
        use crate::budget::{PlanInputs, RamLaw, pgen_reader_request, plan_sharded};
        let planned = |n_dosage: usize, workers: Option<usize>| {
            let requested = crate::tuning::TuningIn {
                reader_workers: pgen_reader_request(workers, None, n_dosage).unwrap(),
                ..Default::default()
            };
            let pvb = per_variant_bytes(100_000, 2, n_dosage);
            plan_chunk_and_workers(
                119,
                1,
                100_000,
                pvb,
                Some(1_000_000_000_000),
                &requested,
                None,
                25_000,
                Some(7_000),
                RamLaw::pgen(n_dosage, 100_000, 7_000),
                true,
            )
            .expect("plan fits")
            .2
            .reader_workers
        };
        assert_eq!(planned(1, None), 1, "dosage: one reader");
        assert!(planned(0, None) > 1, "hardcall-only: sharded readers");
        assert_eq!(planned(1, Some(8)), 8, "explicit Tuning wins with dosage");
        assert_eq!(
            planned(0, Some(1)),
            1,
            "explicit Tuning wins without dosage"
        );
        // SVAR2 builds its PlanInputs inline (src/lib.rs) from the same helper.
        let svar2 = |n_dosage: usize| {
            plan_sharded(PlanInputs {
                usable_cores: 119,
                n_contigs: 1,
                n_samples: 100_000,
                chunk_bytes: 1 << 30,
                max_mem_bytes: Some(1_000_000_000_000),
                concurrent_chroms: None,
                reader_workers: pgen_reader_request(None, None, n_dosage).unwrap(),
                ram: RamLaw::pgen(n_dosage, 100_000, 0),
                units: None,
            })
            .expect("plan fits")
            .reader_workers
        };
        // An explicit overshard that one reader would ignore is refused (both
        // backends call this helper); with an explicit reader_workers it is fine.
        let err = pgen_reader_request(None, Some(8), 1)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("overshard") && err.contains("reader_workers"),
            "{err}"
        );
        assert_eq!(pgen_reader_request(Some(4), Some(8), 1).unwrap(), Some(4));
        assert_eq!(pgen_reader_request(None, Some(8), 0).unwrap(), None);
        assert_eq!(svar2(2), 1);
        assert!(svar2(0) > 1);
    }

    thread_local! {
        static PRINTED: Cell<u32> = const { Cell::new(0) };
    }

    /// Restores the process panic hook on drop (also on assertion failure),
    /// so this test leaves no counting hook behind for other tests.
    struct RestoreHook(Option<PanicHook>);
    impl Drop for RestoreHook {
        fn drop(&mut self) {
            let _ = std::panic::take_hook();
            if let Some(h) = self.0.take() {
                std::panic::set_hook(h);
            }
        }
    }

    /// A panic inside a guard is returned, not printed; outside a guard the
    /// previous hook still runs. (Counts per thread: other tests may panic
    /// concurrently.) Wraps the hook itself ([`wrap_quiet`]) instead of going
    /// through the process-wide `Once`, so it does not depend on test order,
    /// and restores the original hook when done.
    #[test]
    fn catch_quiet_does_not_print() {
        let _restore = RestoreHook(Some(std::panic::take_hook()));
        // Stand-in for the default hook, wrapped by the quiet hook.
        let counting: PanicHook = Box::new(|_| PRINTED.with(|c| c.set(c.get() + 1)));
        std::panic::set_hook(wrap_quiet(counting));
        assert_eq!(
            run_counted(|| -> u32 { panic!("bad chunk {}", 7) }),
            Err("bad chunk 7".to_string())
        );
        assert_eq!(
            run_counted(|| -> u32 { panic!("static") }),
            Err("static".into())
        );
        assert_eq!(PRINTED.with(Cell::get), 0);
        let _ = std::panic::catch_unwind(|| panic!("loud"));
        assert_eq!(PRINTED.with(Cell::get), 1);
        assert_eq!(run_counted(|| 5), Ok(5));
    }
}
