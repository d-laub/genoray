//! PGEN record source.
//!
//! Genotypes come from the `pgenlib` PyPI wheel (LGPL-3.0) via its **public Python
//! API** -- the same way `genoray/_pgen.py` already uses it. genoray links no
//! plink-ng code and vendors none; `_core` stays MIT. Do not change this without
//! reading `docs/superpowers/specs/2026-07-12-pgen-to-svar2-design.md`.
//!
//! `PgenReader.read_alleles_range` does NOT release the GIL for its decode loop
//! (its compiled module contains no `PyEval_SaveThread`), so it holds the GIL
//! for the whole decode. To keep GIL contention across concurrent shards to the
//! bare minimum, each `refill` acquires the GIL exactly once -- for the
//! `read_alleles_range` call AND a bulk copy of the whole batch into a
//! Rust-owned buffer -- so that `next_record` (called per variant) touches no
//! GIL at all. A previous design acquired the GIL once per row inside
//! `next_record`; at 11-way intra-contig concurrency that per-row GIL churn
//! collapsed throughput to ~zero (a GIL convoy that looked like a deadlock).

use crate::error::ConversionError;
use crate::pvar::PvarReader;
use crate::record_source::{PhaseFlags, RawRecord, RecordSource};
use crate::svar2_view::OverlapMode;
use numpy::{PyArray2, PyArrayMethods};
use pyo3::prelude::*;

/// Byte budget for the `(batch, 2 * n_samples)` int32 allele-code buffer. Sized so
/// small cohorts get thousands of variants per Python call (amortizing dispatch)
/// while biobank cohorts stay memory-bounded.
pub const PGEN_BATCH_BYTES: usize = 32 * 1024 * 1024;

pub struct PgenRecordSource {
    /// A `pgenlib.PgenReader`, constructed in Python and owned here.
    reader: Py<PyAny>,
    /// `(batch, 2 * num_samples)` int32 allele-code scratch buffer, reused per refill.
    buf: Py<PyArray2<i32>>,
    /// Rust-owned mirror of `buf`, refilled in bulk under a single GIL acquisition
    /// per `refill` so `next_record` can serve rows without touching the GIL.
    /// pgenlib's `-9` missing sentinel is already normalized to `-1` here.
    host_buf: Vec<i32>,
    /// `(batch, num_samples)` pgenlib `phasepresent` scratch (a het call's phase
    /// bit; always false for homs and missing calls), filled by the same
    /// `read_alleles_and_phasepresent_range` call as `buf`.
    phase_buf: Py<PyArray2<bool>>,
    /// Rust-owned mirror of `phase_buf`, in pgenlib's subset-sorted sample order.
    host_phase: Vec<bool>,
    /// Phase states of the het calls served so far ([`RecordSource::phase_flags`]).
    phase: PhaseFlags,
    /// One `pgenlib.PgenReader` per dosage `FieldSpec`, in field order --
    /// empty when no dosage fields were requested.
    dosage_readers: Vec<Py<PyAny>>,
    /// `(batch, num_samples)` f32 scratch buffer per dosage reader, mirroring
    /// `buf` above but one array per field instead of `2 * num_samples` allele
    /// columns.
    dosage_bufs: Vec<Py<PyArray2<f32>>>,
    /// Rust-owned mirror of `dosage_bufs`, one `Vec<f32>` per field, filled in
    /// bulk by `refill`. pgenlib's `-9` missing dosage sentinel is normalized
    /// to `f32::NAN` here (matches `genoray/_pgen.py::_read_dosages`).
    host_dosages: Vec<Vec<f32>>,
    batch: usize,
    /// OUTPUT sample width -- already the post-`change_sample_subset` column
    /// count `pgenlib` returns (Python passes `len(selected)`), so the buffer
    /// sizing `2 * num_samples` below is exactly the pgenlib column count. Do
    /// not treat this as the file's raw/full cohort size.
    num_samples: usize,
    /// Next global variant index to fetch from the .pgen.
    var_next: usize,
    /// Exclusive end of this contig's variant index range.
    var_end: usize,
    /// Rows currently valid in `buf`, and the next one to serve.
    filled: usize,
    row: usize,
    pvar: PvarReader,
    /// Sorted, non-overlapping, 0-based half-open query intervals for this
    /// contig. Empty means "no region filter" -- every record is kept
    /// (byte-identical to full-file conversion).
    regions: Vec<(u32, u32)>,
    /// How a record's overlap with `regions[cur_region]` is judged.
    overlap: OverlapMode,
    /// Index into `regions` of the earliest region that might still match an
    /// upcoming (higher-POS) record. Advances monotonically as `meta.pos`
    /// passes each region's end -- see `next_record`.
    cur_region: usize,
    /// `sample_perm[out_s]` = the pgenlib buffer column (within the
    /// post-`change_sample_subset` sorted subset) that output sample `out_s`
    /// reads from. Identity `0..num_samples` when no subsetting was
    /// requested, making the gather byte-identical to the old direct copy.
    sample_perm: Vec<usize>,
}

impl PgenRecordSource {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        reader: Py<PyAny>,
        pvar_path: &str,
        var_start: usize,
        var_end: usize,
        num_samples: usize,
        chunk_size: usize,
        regions: Vec<(u32, u32)>,
        overlap: OverlapMode,
        sample_perm: Vec<usize>,
        dosage_readers: Vec<Py<PyAny>>,
    ) -> Result<Self, ConversionError> {
        let batch = (PGEN_BATCH_BYTES / (2 * num_samples * 4)).clamp(1, chunk_size.max(1));
        let pvar = PvarReader::open(pvar_path, var_start)?;
        let buf = Python::attach(|py| {
            PyArray2::<i32>::zeros(py, [batch, 2 * num_samples], false).unbind()
        });
        let phase_buf =
            Python::attach(|py| PyArray2::<bool>::zeros(py, [batch, num_samples], false).unbind());
        // One `(batch, num_samples)` f32 buffer per dosage reader, mirroring
        // `buf` above.
        let dosage_bufs: Vec<Py<PyArray2<f32>>> = Python::attach(|py| {
            dosage_readers
                .iter()
                .map(|_| PyArray2::<f32>::zeros(py, [batch, num_samples], false).unbind())
                .collect()
        });
        let host_dosages: Vec<Vec<f32>> = vec![Vec::new(); dosage_readers.len()];
        Ok(Self {
            reader,
            buf,
            host_buf: Vec::with_capacity(batch * 2 * num_samples),
            phase_buf,
            host_phase: Vec::with_capacity(batch * num_samples),
            phase: PhaseFlags::NONE,
            dosage_readers,
            dosage_bufs,
            host_dosages,
            batch,
            num_samples,
            var_next: var_start,
            var_end,
            filled: 0,
            row: 0,
            pvar,
            regions,
            overlap,
            cur_region: 0,
            sample_perm,
        })
    }

    /// Refill `buf` with the next `min(batch, var_end - var_next)` variants.
    /// Returns the number of rows filled (0 => this contig is exhausted).
    fn refill(&mut self) -> Result<usize, ConversionError> {
        let lo = self.var_next;
        if lo >= self.var_end {
            return Ok(0);
        }
        let hi = (lo + self.batch).min(self.var_end);
        let columns = 2 * self.num_samples;
        // One GIL acquisition for BOTH the pgenlib decode (which holds the GIL)
        // AND the bulk copy into `host_buf` -- see the module doc for why
        // per-row GIL churn here collapses under concurrent shards.
        Python::attach(|py| -> Result<(), ConversionError> {
            self.reader
                .bind(py)
                .call_method1(
                    "read_alleles_and_phasepresent_range",
                    (
                        lo as u32,
                        hi as u32,
                        self.buf.bind(py),
                        self.phase_buf.bind(py),
                    ),
                )
                .map_err(|e| {
                    ConversionError::Input(format!(
                        "pgenlib read_alleles_and_phasepresent_range({lo}, {hi}) failed: {e}"
                    ))
                })?;
            let parr = self.phase_buf.bind(py).readonly();
            let pflat = parr.as_slice().expect("pgen phase buffer is C-contiguous");
            self.host_phase.clear();
            self.host_phase
                .extend_from_slice(&pflat[..(hi - lo) * self.num_samples]);
            let arr = self.buf.bind(py).readonly();
            let flat = arr.as_slice().expect("pgen buffer is C-contiguous");
            let n = (hi - lo) * columns;
            self.host_buf.clear();
            // pgenlib encodes missing as -9; the conversion spine uses -1.
            self.host_buf
                .extend(flat[..n].iter().map(|&c| if c < 0 { -1 } else { c }));

            // Same GIL acquisition, same batch range: read every dosage
            // field's `(batch, num_samples)` scratch buffer and bulk-copy it
            // into its `host_dosages` mirror, normalizing pgenlib's `-9`
            // missing sentinel to NaN (matches
            // `genoray/_pgen.py::_read_dosages`, lines 773-778).
            for i in 0..self.dosage_readers.len() {
                self.dosage_readers[i]
                    .bind(py)
                    .call_method1(
                        "read_dosages_range",
                        (lo as u32, hi as u32, self.dosage_bufs[i].bind(py)),
                    )
                    .map_err(|e| {
                        ConversionError::Input(format!(
                            "pgenlib read_dosages_range({lo}, {hi}) failed: {e}"
                        ))
                    })?;
                let darr = self.dosage_bufs[i].bind(py).readonly();
                let dflat = darr.as_slice().expect("pgen dosage buffer is C-contiguous");
                let dn = (hi - lo) * self.num_samples;
                self.host_dosages[i].clear();
                self.host_dosages[i].extend(
                    dflat[..dn]
                        .iter()
                        .map(|&d| if d == -9.0 { f32::NAN } else { d }),
                );
            }
            Ok(())
        })?;
        self.var_next = hi;
        self.filled = hi - lo;
        self.row = 0;
        Ok(self.filled)
    }
}

impl RecordSource for PgenRecordSource {
    fn phase_flags(&self) -> PhaseFlags {
        self.phase
    }

    fn next_record(&mut self) -> Result<Option<RawRecord>, ConversionError> {
        loop {
            if self.row == self.filled && self.refill()? == 0 {
                return Ok(None);
            }

            // .pvar and .pgen advance in lockstep -- one metadata row per genotype row.
            // Capture the absolute `.pvar` row index BEFORE calling
            // `next_variant`: `vidx` is incremented inside that call before it
            // returns, so this is the only point where it equals the row
            // about to be returned rather than the one after it.
            let gidx = self.pvar.current_vidx() as i32;
            let Some(meta) = self.pvar.next_variant()? else {
                return Err(ConversionError::Input(
                    "pvar ran out of variants before the .pgen did; \
                     the .pvar and .pgen disagree on variant count"
                        .to_string(),
                ));
            };
            let row = self.row;
            self.row += 1;

            if !self.regions.is_empty() {
                // Advance past regions `meta.pos` has already moved beyond --
                // regions are sorted and non-overlapping, and POS is
                // non-decreasing within a contig, so this cursor only ever
                // moves forward. `Record`'s effective end is one base past
                // the nominal end (mirrors `keeps`'s inclusive upper bound);
                // `Pos`/`Variant` share the exclusive `pos >= q_end`
                // threshold -- safe for `Variant` too, since its extent can
                // only start at or after `pos` (see `svar2_view`'s covering-
                // range invariant note).
                loop {
                    let Some(&(_, q_end)) = self.regions.get(self.cur_region) else {
                        // Every region has been exhausted; no later record
                        // (POS only increases) can match anything either.
                        return Ok(None);
                    };
                    let past_end = match self.overlap {
                        OverlapMode::Record => meta.pos > q_end,
                        OverlapMode::Pos | OverlapMode::Variant => meta.pos >= q_end,
                    };
                    if past_end {
                        self.cur_region += 1;
                        continue;
                    }
                    break;
                }
                let (q_start, q_end) = self.regions[self.cur_region];
                let kept = match self.overlap {
                    OverlapMode::Variant => {
                        let alt_refs: Vec<&[u8]> = meta.alts.iter().map(|a| a.as_slice()).collect();
                        crate::svar2_view::extent_overlaps(
                            meta.pos,
                            meta.reference.len() as u32,
                            &alt_refs,
                            &meta.reference,
                            q_start,
                            q_end,
                        )
                    }
                    m => crate::svar2_view::keeps(m, q_start, q_end, meta.pos),
                };
                if !kept {
                    continue;
                }
            }

            // Serve genotypes straight from `host_buf` -- already normalized
            // (pgenlib's -9 → -1) and bulk-copied under a single GIL acquisition
            // in `refill`, so per-record serving is GIL-free (see the module
            // doc: per-row GIL churn collapses throughput under concurrent
            // shards). `sample_perm` reorders the pgenlib subset columns into
            // output order (identity when no sample subsetting was requested).
            let columns = 2 * self.num_samples;
            let mut gt = vec![-1i32; columns];
            let base = row * columns;
            for (out_s, &src_s) in self.sample_perm.iter().enumerate() {
                for p in 0..2usize {
                    gt[out_s * 2 + p] = self.host_buf[base + src_s * 2 + p];
                }
            }

            // Phase of every het call served: pgenlib stores a phase bit for hets
            // only, so homs and missing calls are skipped.
            if !self.phase.is_saturated() {
                let pbase = row * self.num_samples;
                for (out_s, &src_s) in self.sample_perm.iter().enumerate() {
                    let (a, b) = (gt[out_s * 2], gt[out_s * 2 + 1]);
                    if a >= 0 && b >= 0 && a != b {
                        self.phase.observe(self.host_phase[pbase + src_s]);
                    }
                }
            }

            // Dosage FORMAT values, one entry per requested dosage field (spec
            // order), each a per-OUTPUT-sample vector. `host_dosages[i]` is in
            // pgenlib's subset-sorted order, exactly like `host_buf` above, so
            // the same `sample_perm` gather reorders it into output order --
            // mirrors `src/svar1_reader.rs`'s `format_raw` shape.
            let dbase = row * self.num_samples;
            let format_raw: Vec<Option<crate::record_source::DenseField>> =
                (0..self.dosage_readers.len())
                    .map(|i| {
                        // Number=1 per sample, so one flat scalar buffer per field.
                        Some(crate::record_source::DenseField::scalars(
                            self.sample_perm
                                .iter()
                                .map(|&src_s| self.host_dosages[i][dbase + src_s] as f64)
                                .collect(),
                        ))
                    })
                    .collect();

            return Ok(Some(RawRecord {
                pos: meta.pos,
                reference: meta.reference,
                alts: meta.alts,
                calls: crate::record_source::Calls::Dense(gt),
                // .pvar INFO extraction is out of scope for v1; FORMAT is
                // limited to the requested dosage fields (`format_raw` above).
                info_raw: Vec::new(),
                format_vals: crate::record_source::FormatVals::Dense(format_raw),
                global_idx: gidx, // absolute .pvar row index; survives region-overlap gaps
            }));
        }
    }
}
