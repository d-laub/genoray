//! Python entry point for the SVAR3 writer (`SparseVar3.from_vcf`).
//!
//! Planning mirrors `run_conversion_pipeline` (SVAR2 VCF): the same sharded
//! planner sizes contig concurrency and reader workers against `max_mem`.
//! The SVAR3 dense chunk carries a missing grid next to the genotype grid, so
//! it is charged twice the genotype bits per variant.

use std::collections::HashMap;
use std::path::Path;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::orchestrator::SourceSpec;
use crate::svar3::meta::{Meta3, Missingness};
use crate::svar3::write::{WriteParams, convert};

/// Convert a bgzipped VCF/BCF into a new SVAR3 store at `output_dir` and
/// commit its `meta.json`. Returns the number of out-of-scope ALTs dropped.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, vcf_path, reference_path, output_dir, regions, plan, ploidy=2, tile_size=1_000_000, block_size=1024, skip_out_of_scope=false, check_ref="e".to_string(), log_level="info".to_string(), log_filter=None, receiver=None))]
pub fn run_svar3_conversion(
    py: Python,
    vcf_path: String,
    reference_path: Option<String>,
    output_dir: String,
    regions: crate::pipeline_args::RegionSpec,
    plan: crate::pipeline_args::PlanSettings,
    ploidy: usize,
    tile_size: u32,
    block_size: u32,
    skip_out_of_scope: bool,
    check_ref: String,
    log_level: String,
    log_filter: Option<String>,
    receiver: Option<Py<crate::PyEventReceiver>>,
) -> PyResult<usize> {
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
    let overlap = crate::svar2_view::parse_overlap_mode(&regions_overlap)?;
    let check_ref: crate::normalize::CheckRef = check_ref.parse().map_err(PyValueError::new_err)?;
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
    let mut ranges_by_chrom: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
    for (chrom, start, end) in region_ranges {
        ranges_by_chrom.entry(chrom).or_default().push((start, end));
    }

    let sink = match &receiver {
        Some(r) => r.borrow(py).sink(chunk_size as u64),
        None => crate::logging::EventSink::disabled(),
    };
    let level = log_level.clone();

    let result: Result<u64, crate::error::ConversionError> = py.detach(|| {
        crate::logging::with_channel_subscriber(sink.clone(), &level, log_filter.as_deref(), || {
            let available_cores = match max_threads {
                Some(t) if t > 0 => t,
                _ => std::thread::available_parallelism().map_or(1, |n| n.get()),
            };
            let usable_cores = available_cores.saturating_sub(1).max(1);
            // Genotype grid + missing grid.
            let per_variant_bytes = ((2 * samples.len() * ploidy / 8) as u64)
                .max(crate::types::DENSE_CHUNK_META_BYTES_PER_VARIANT);
            let costs = crate::contig_cost::estimate_contig_costs(&vcf_path, &chroms);
            let max_contig_records = if costs.exact_counts {
                costs.values.values().copied().max()
            } else {
                None
            };
            let resident_chunk_size =
                max_contig_records.map_or(chunk_size, |m| chunk_size.min(m as usize));
            let chunk_bytes = per_variant_bytes * resident_chunk_size as u64;
            let sharded = crate::budget::plan_sharded(crate::budget::PlanInputs {
                usable_cores,
                n_contigs: chroms.len(),
                n_samples: samples.len(),
                chunk_bytes,
                max_mem_bytes,
                concurrent_chroms: None,
                reader_workers: None,
                ram: crate::budget::RamLaw::VCF,
                backlog: crate::budget::BacklogGate::Enforced,
            })?;
            let tuning = crate::tuning::TuningIn::default()
                .resolve(sharded.concurrent_chroms, sharded.reader_workers);
            let overshard = tuning.overshard();
            let processing_threads = crate::budget::processing_threads_for(
                usable_cores,
                sharded.concurrent_chroms,
                sharded.reader_workers,
            );
            let resolved = tuning.with_merge_threads(processing_threads);
            let htslib_threads = crate::budget::fallback_htslib_threads(sharded.reader_workers);
            let pending_budget_bytes = crate::budget::pending_budget_bytes(chunk_bytes);
            tracing::info!(
                concurrent_chroms = sharded.concurrent_chroms,
                reader_workers = sharded.reader_workers,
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
                        regions: ranges_by_chrom.get(chrom).cloned().unwrap_or_default(),
                        overlap,
                    };
                    (chrom.clone(), src)
                })
                .collect();
            let mut meta = Meta3::new(ploidy as u32, tile_size, block_size, Missingness::Recorded);
            convert(
                sources,
                Path::new(&output_dir),
                &mut meta,
                WriteParams {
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
                },
                &sink,
            )
        })
    });
    Ok(result? as usize)
}
