//! Python entry point for the SVAR3 writer (`SparseVar3.from_vcf`).
//!
//! Planning mirrors `run_conversion_pipeline` (SVAR2 VCF): the same sharded
//! planner sizes contig concurrency and reader workers against `max_mem`.
//! The SVAR3 dense chunk carries a missing grid next to the genotype grid, so
//! it is charged twice the genotype bits per variant.

use std::collections::HashMap;
use std::path::Path;

use numpy::PyArray1;
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::orchestrator::SourceSpec;
use crate::svar3::meta::{Meta3, Missingness};
use crate::svar3::reader::{CallsCsr, ContigReader3};
use crate::svar3::write::{WriteParams, convert};

/// Convert a bgzipped VCF/BCF into a new SVAR3 store at `output_dir` and
/// commit its `meta.json`. Returns the number of out-of-scope ALTs dropped.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (*, vcf_path, reference_path, output_dir, regions, plan, fields=None, ploidy=2, tile_size=1_000_000, block_size=1024, skip_out_of_scope=false, check_ref="e".to_string(), log_level="info".to_string(), log_filter=None, receiver=None))]
pub fn run_svar3_conversion(
    py: Python,
    vcf_path: String,
    reference_path: Option<String>,
    output_dir: String,
    regions: crate::pipeline_args::RegionSpec,
    plan: crate::pipeline_args::PlanSettings,
    fields: Option<crate::pipeline_args::FieldSpec>,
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
    // INFO then FORMAT: the `meta.json` field order (as SVAR2).
    let crate::pipeline_args::FieldSpec {
        info: mut raw_fields,
        format: format_fields,
    } = fields.unwrap_or_default();
    raw_fields.extend(format_fields);
    let fields = crate::field::parse_manifest(raw_fields)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let n_format = fields
        .iter()
        .filter(|f| f.category == crate::field::FieldCategory::Format)
        .count();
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
            // Genotype grid + missing grid + staged FORMAT values.
            let per_variant_bytes = ((2 * samples.len() * ploidy / 8
                + n_format * samples.len() * crate::types::FORMAT_BYTES_PER_SAMPLE_PER_VARIANT)
                as u64)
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
                    fields: fields.clone(),
                },
                &sink,
            )
        })
    });
    Ok(result? as usize)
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
}

fn csr_into_dict<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    prefix: &str,
    csr: &CallsCsr,
) -> PyResult<()> {
    let pos: Vec<i32> = csr.pos.iter().map(|&p| p as i32).collect();
    d.set_item(format!("{prefix}pos"), PyArray1::from_vec(py, pos))?;
    d.set_item(format!("{prefix}ilen"), PyArray1::from_slice(py, &csr.ilen))?;
    d.set_item(
        format!("{prefix}allele"),
        PyArray1::from_slice(py, &csr.alleles),
    )?;
    d.set_item(
        format!("{prefix}str_off"),
        PyArray1::from_slice(py, &csr.allele_offsets),
    )?;
    d.set_item(
        format!("{prefix}off"),
        PyArray1::from_slice(py, &csr.offsets),
    )?;
    if prefix.is_empty() {
        // Raw bytes per selected field; Python views them in the field's
        // `meta.json` dtype.
        let vals: Vec<Bound<'py, PyArray1<u8>>> = csr
            .fields
            .iter()
            .map(|(_, v)| PyArray1::from_slice(py, v))
            .collect();
        d.set_item("fields", vals)?;
    }
    Ok(())
}

impl PyContigReader3 {
    fn run<'py>(
        &self,
        py: Python<'py>,
        cells: Vec<(u32, u32)>,
        regions: Vec<(u32, u32)>,
        missing: bool,
        fields: Vec<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n_fields = self.inner.fields().len();
        if let Some(&f) = fields.iter().find(|&&f| f >= n_fields) {
            return Err(PyValueError::new_err(format!(
                "field index {f} out of range (store has {n_fields} fields)"
            )));
        }
        let out = py
            .detach(|| {
                self.inner
                    .query_batch_fields(&cells, &regions, missing, &fields)
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let d = PyDict::new(py);
        csr_into_dict(py, &d, "", &out.calls)?;
        if missing {
            csr_into_dict(py, &d, "m_", &out.missing)?;
        }
        Ok(d)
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

#[pymethods]
impl PyContigReader3 {
    #[new]
    fn new(store: String, contig: String) -> PyResult<Self> {
        let store = Path::new(&store);
        let meta = Meta3::load(store)
            .map_err(|e| PyIOError::new_err(format!("cannot read meta.json: {e}")))?;
        let inner = ContigReader3::open(store, &contig, &meta)
            .map_err(|e| PyIOError::new_err(format!("cannot open contig {contig:?}: {e}")))?;
        Ok(Self {
            inner,
            ploidy: meta.ploidy,
        })
    }

    #[getter]
    fn n_haps(&self) -> u32 {
        self.inner.n_haps()
    }

    /// Calls (and, if `missing`, no-call atoms) of every requested hap in
    /// every region, cells region-major: `cell = r * len(haps) + j`. `haps`
    /// defaults to all haps of the store. `fields` (indices into
    /// `meta.fields`) adds a `fields` list: per field, the calls' values as
    /// raw bytes in its dtype. Releases the GIL while querying.
    #[pyo3(signature = (regions, haps=None, missing=false, fields=Vec::new()))]
    fn decode_batch<'py>(
        &self,
        py: Python<'py>,
        regions: Vec<(u32, u32)>,
        haps: Option<Vec<u32>>,
        missing: bool,
        fields: Vec<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let haps = haps.unwrap_or_else(|| (0..self.inner.n_haps()).collect());
        for &h in &haps {
            self.check_hap(h)?;
        }
        let mut cells = Vec::with_capacity(regions.len() * haps.len());
        for r in 0..regions.len() as u32 {
            cells.extend(haps.iter().map(|&h| (r, h)));
        }
        self.run(py, cells, regions, missing, fields)
    }

    /// Per-site call counts for each region, from stored counts only (no hap
    /// scan). Rows are region-major, sorted by `(pos, class, key)` within a
    /// region; `allele`/`str_off` are the ALT bytes (empty for a pure DEL).
    fn call_rate_batch<'py>(
        &self,
        py: Python<'py>,
        regions: Vec<(u32, u32)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let per_region: Vec<Vec<crate::svar3::reader::SiteCount>> = py.detach(|| {
            regions
                .iter()
                .map(|&(s, e)| self.inner.site_counts(s, e))
                .collect()
        });
        let n: usize = per_region.iter().map(Vec::len).sum();
        let (mut region, mut pos, mut ilen) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let (mut n_listed, mut n_missing) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut alleles: Vec<u8> = Vec::new();
        let mut str_off: Vec<i64> = vec![0];
        for (r, sites) in per_region.iter().enumerate() {
            for sc in sites {
                let (il, alt) = self.inner.alt_of(sc.class, sc.key);
                region.push(r as u32);
                pos.push(sc.pos as i32);
                ilen.push(il);
                n_listed.push(sc.n_listed_haps as i64);
                n_missing.push(sc.n_missing as i64);
                alleles.extend_from_slice(alt.bytes());
                str_off.push(alleles.len() as i64);
            }
        }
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
        let regions: Vec<(u32, u32)> = starts.into_iter().zip(ends).collect();
        self.run(py, cells, regions, missing, fields)
    }
}
