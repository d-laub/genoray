//! Native PGEN record source: decodes straight from the memory-mapped `.pgen` with the
//! clean-room `pgen-codec` crate. No pgenlib, no GIL.
//!
//! Semantics mirror the (now unused) pgenlib-backed `pgen_reader::PgenRecordSource`:
//! `.pvar` and `.pgen` advance in lockstep, region/overlap filtering and `global_idx`
//! are identical, phase flags count het calls only, and dosages are `FormatVals::Dense`
//! f64 scalars per output sample (missing = NaN).

use crate::error::ConversionError;
use crate::pvar::PvarReader;
use crate::record_source::{
    Calls, Carriers, DenseField, FormatVals, PhaseFlags, RawRecord, RecordSource,
};
use crate::svar2_view::OverlapMode;
use pgen_codec::reader::{DecodedVariant, PgenFile, SampleMap, VariantDecoder, Want};
use self_cell::self_cell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Everything a PGEN conversion shares across contigs: the main file, one file per dosage
/// field (identical paths share one `Arc`), and the output-sample map.
pub struct PgenInputs {
    pub file: Arc<PgenFile>,
    pub dosage_files: Vec<Arc<PgenFile>>,
    pub samples: Arc<SampleMap>,
}

/// Open `pgen_path` (whose `.psam` has `n_file_samples` rows) and the dosage `.pgen`s.
/// `sample_idx[o]` is the `.psam` row of output sample `o`.
pub fn open_inputs(
    pgen_path: &str,
    dosage_paths: &[String],
    n_file_samples: u32,
    sample_idx: &[u32],
) -> Result<PgenInputs, ConversionError> {
    let mut cache: HashMap<String, Arc<PgenFile>> = HashMap::new();
    let mut get = |p: &str| -> Result<Arc<PgenFile>, ConversionError> {
        if let Some(f) = cache.get(p) {
            return Ok(Arc::clone(f));
        }
        let f = Arc::new(
            PgenFile::open(Path::new(p), None, n_file_samples)
                .map_err(|e| ConversionError::Input(format!("cannot open {p}: {e}")))?,
        );
        cache.insert(p.to_string(), Arc::clone(&f));
        Ok(f)
    };
    let file = get(pgen_path)?;
    let dosage_files = dosage_paths
        .iter()
        .map(|p| get(p))
        .collect::<Result<Vec<_>, _>>()?;
    let is_identity = sample_idx.len() == n_file_samples as usize
        && sample_idx.iter().zip(0u32..).all(|(&s, i)| s == i);
    let samples = if is_identity {
        SampleMap::identity(n_file_samples)
    } else {
        SampleMap::new(n_file_samples, sample_idx)
            .map_err(|e| ConversionError::Input(format!("invalid sample selection: {e}")))?
    };
    Ok(PgenInputs {
        file,
        dosage_files,
        samples: Arc::new(samples),
    })
}

/// The shared, immutable inputs the decoders borrow from.
struct Inputs {
    file: Arc<PgenFile>,
    dosage_files: Vec<Arc<PgenFile>>,
    samples: Arc<SampleMap>,
}

/// One decoder over the hardcalls (+phase) and one per dosage field, all advancing in lockstep.
struct Decoders<'a> {
    main: VariantDecoder<'a>,
    dosage: Vec<VariantDecoder<'a>>,
}

self_cell!(
    struct Cell {
        owner: Inputs,
        #[covariant]
        dependent: Decoders,
    }
);

pub struct NativePgenRecordSource {
    cell: Cell,
    /// Reused decode scratch (hardcalls) and per-dosage-field scratch.
    dv: DecodedVariant,
    dosage_dv: Vec<DecodedVariant>,
    /// Paths for error context: `[main, dosage fields...]`.
    paths: Vec<String>,
    /// `true` for a dosage field whose file is the main file (same variant/allele
    /// layout as the `.pvar`); other dosage files are separate biallelic-style files
    /// whose allele counts need not match the `.pvar`.
    dosage_shares_pvar: Vec<bool>,
    /// Output sample count (width of a dense call row is `2 * n_out`).
    n_out: usize,
    phase: PhaseFlags,
    pvar: PvarReader,
    /// Exclusive end of this contig's variant index range.
    var_end: usize,
    pvar_path: String,
    regions: Vec<(u32, u32)>,
    overlap: OverlapMode,
    cur_region: usize,
}

impl NativePgenRecordSource {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        file: Arc<PgenFile>,
        dosage_files: Vec<Arc<PgenFile>>,
        samples: Arc<SampleMap>,
        paths: Vec<String>,
        pvar_path: &str,
        var_start: usize,
        var_end: usize,
        regions: Vec<(u32, u32)>,
        overlap: OverlapMode,
    ) -> Result<Self, ConversionError> {
        let n_out = samples.n_out() as usize;
        let pvar = PvarReader::open(pvar_path, var_start)?;
        let dosage_shares_pvar = dosage_files.iter().map(|d| Arc::ptr_eq(d, &file)).collect();
        let n_dosage = dosage_files.len();
        let (lo, hi) = (to_u32(var_start)?, to_u32(var_end)?);
        let wrap = |what: &str, i: usize, e: pgen_codec::PgenError| {
            ConversionError::Input(format!(
                "{}: cannot start {what} decoder at variants [{lo}, {hi}): {e}",
                paths[i]
            ))
        };
        let cell = Cell::try_new(
            Inputs {
                file,
                dosage_files,
                samples,
            },
            |inp| -> Result<Decoders<'_>, ConversionError> {
                let main = inp
                    .file
                    .decoder(
                        lo,
                        hi,
                        &inp.samples,
                        Want {
                            phase: true,
                            dosage: false,
                        },
                    )
                    .map_err(|e| wrap("hardcall", 0, e))?;
                let dosage = inp
                    .dosage_files
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        f.decoder(
                            lo,
                            hi,
                            &inp.samples,
                            Want {
                                phase: false,
                                dosage: true,
                            },
                        )
                        .map_err(|e| wrap("dosage", i + 1, e))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Decoders { main, dosage })
            },
        )?;
        Ok(Self {
            cell,
            dv: DecodedVariant::default(),
            dosage_dv: (0..n_dosage).map(|_| DecodedVariant::default()).collect(),
            paths,
            dosage_shares_pvar,
            n_out,
            phase: PhaseFlags::NONE,
            pvar,
            var_end,
            pvar_path: pvar_path.to_string(),
            regions,
            overlap,
            cur_region: 0,
        })
    }
}

fn to_u32(v: usize) -> Result<u32, ConversionError> {
    u32::try_from(v)
        .map_err(|_| ConversionError::Input(format!("variant index {v} exceeds u32::MAX")))
}

impl RecordSource for NativePgenRecordSource {
    fn phase_flags(&self) -> PhaseFlags {
        self.phase
    }

    fn next_record(&mut self) -> Result<Option<RawRecord>, ConversionError> {
        loop {
            // .pvar and .pgen advance in lockstep -- one metadata row per genotype row.
            // Capture the absolute `.pvar` row index BEFORE `next_variant` advances it.
            let gidx = self.pvar.current_vidx();
            if gidx >= self.var_end {
                return Ok(None);
            }
            let Some(meta) = self.pvar.next_variant()? else {
                return Err(ConversionError::Input(format!(
                    "{}: ran out of variants at index {gidx} (contig range ends at {}) before the \
                     .pgen did; the .pvar and .pgen disagree on variant count",
                    self.pvar_path, self.var_end
                )));
            };

            // Decode every stream for this variant, even when the region filter drops it:
            // LD-compressed records are decoded relative to their predecessors.
            // A bare `.` ALT (monomorphic site, parsed as no ALTs) still occupies one ALT
            // slot on disk: plink2 always stores >= 2 alleles.
            let hint = Some(meta.alts.len().max(1) as u32 + 1);
            let Self {
                cell,
                dv,
                dosage_dv,
                paths,
                dosage_shares_pvar,
                ..
            } = self;
            cell.with_dependent_mut(|_, dec| -> Result<(), ConversionError> {
                let ok = dec.main.next_variant(hint, dv).map_err(|e| {
                    ConversionError::Input(format!("{}: variant {gidx}: {e}", paths[0]))
                })?;
                if !ok {
                    return Err(ConversionError::Input(format!(
                        "{}: the .pgen ran out of variants at index {gidx}; \
                         the .pvar and .pgen disagree on variant count",
                        paths[0]
                    )));
                }
                for (i, (d, out)) in dec.dosage.iter_mut().zip(dosage_dv.iter_mut()).enumerate() {
                    // A separate dosage file has its own allele layout; only the main
                    // file is known to match the `.pvar`.
                    let h = if dosage_shares_pvar[i] { hint } else { None };
                    let ok = d.next_variant(h, out).map_err(|e| {
                        ConversionError::Input(format!("{}: variant {gidx}: {e}", paths[i + 1]))
                    })?;
                    if !ok {
                        return Err(ConversionError::Input(format!(
                            "{}: the dosage .pgen ran out of variants at index {gidx}",
                            paths[i + 1]
                        )));
                    }
                }
                Ok(())
            })?;
            if self.dv.vidx as usize != gidx {
                return Err(ConversionError::Input(format!(
                    "{}: decoder returned variant {} where {gidx} was expected",
                    self.paths[0], self.dv.vidx
                )));
            }

            if !self.regions.is_empty() {
                // Advance past regions `meta.pos` has already moved beyond -- regions are
                // sorted and non-overlapping and POS is non-decreasing within a contig, so
                // this cursor only moves forward. `Record`'s effective end is one base past
                // the nominal end; `Pos`/`Variant` share the exclusive `pos >= q_end`
                // threshold (see `svar2_view`'s covering-range invariant note).
                loop {
                    let Some(&(_, q_end)) = self.regions.get(self.cur_region) else {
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

            // Phase flags come from het calls only (the decoder's `any_*_het`).
            if self.dv.any_phased_het {
                self.phase.observe(true);
            }
            if self.dv.any_unphased_het {
                self.phase.observe(false);
            }

            // With dosage FORMAT fields the record must be `Dense`: the assembler routes a
            // `Sparse` record's FORMAT per carrier (`by_carrier`), which would default every
            // non-carrier's dosage, whereas the pgenlib-backed source (and the stored
            // parity oracle) keeps every sample's dosage. Hardcall-only records are
            // identical either way, so they stay sparse (O(carriers), not O(samples)).
            let calls = if self.dosage_dv.is_empty() {
                Calls::Sparse(Carriers::from_sorted_parts(
                    std::mem::take(&mut self.dv.hap_cols),
                    std::mem::take(&mut self.dv.alleles),
                ))
            } else {
                let mut gt = vec![0i32; 2 * self.n_out];
                for (&c, &a) in self.dv.hap_cols.iter().zip(&self.dv.alleles) {
                    gt[c as usize] = a;
                }
                Calls::Dense(gt)
            };
            // One per-OUTPUT-sample scalar vector per dosage field, in field order.
            let format_raw: Vec<Option<DenseField>> = self
                .dosage_dv
                .iter()
                .map(|d| {
                    Some(DenseField::scalars(
                        d.dosage.iter().map(|&x| f64::from(x)).collect(),
                    ))
                })
                .collect();

            return Ok(Some(RawRecord {
                pos: meta.pos,
                reference: meta.reference,
                alts: meta.alts,
                calls,
                // .pvar INFO extraction is out of scope; FORMAT is limited to the
                // requested dosage fields.
                info_raw: Vec::new(),
                format_vals: FormatVals::Dense(format_raw),
                global_idx: gidx as i32, // absolute .pvar row index; survives region gaps
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pgen_codec::testenc::{EncodeOpts, ModelVariant, encode};

    const N: u32 = 2;

    /// A 2-sample, 2-variant (biallelic) `.pgen` and a `.pvar` with `pvar_rows` rows.
    fn fixture(pvar_rows: usize) -> (tempfile::TempDir, String, String) {
        let var = ModelVariant {
            n_alleles: 2,
            gts: vec![Some((0, 1)), Some((1, 1))],
            phase: vec![None, None],
            dosage: None,
        };
        let enc = encode(N, &[var.clone(), var], &EncodeOpts::default());
        let dir = tempfile::tempdir().unwrap();
        let pgen = dir.path().join("t.pgen");
        std::fs::write(&pgen, &enc.pgen).unwrap();
        let mut pvar = String::from("#CHROM\tPOS\tID\tREF\tALT\n");
        for i in 0..pvar_rows {
            pvar += &format!("1\t{}\tv{i}\tA\tG\n", 10 + i);
        }
        let pvar_path = dir.path().join("t.pvar");
        std::fs::write(&pvar_path, pvar).unwrap();
        (
            dir,
            pgen.to_str().unwrap().to_string(),
            pvar_path.to_str().unwrap().to_string(),
        )
    }

    fn source(
        pgen: &str,
        pvar: &str,
        var_end: usize,
    ) -> Result<NativePgenRecordSource, ConversionError> {
        let inp = open_inputs(pgen, &[], N, &[0, 1])?;
        NativePgenRecordSource::new(
            inp.file,
            vec![],
            inp.samples,
            vec![pgen.to_string()],
            pvar,
            0,
            var_end,
            vec![],
            OverlapMode::Pos,
        )
    }

    #[test]
    fn matching_pvar_and_pgen_decode() {
        let (_d, pgen, pvar) = fixture(2);
        let mut s = source(&pgen, &pvar, 2).unwrap();
        assert!(s.next_record().unwrap().is_some());
        assert!(s.next_record().unwrap().is_some());
        assert!(s.next_record().unwrap().is_none());
    }

    #[test]
    fn pvar_with_fewer_variants_than_pgen_errors_with_path_and_index() {
        // The .pgen has 2 variants; the .pvar only 1, but the contig range claims 2.
        let (_d, pgen, pvar) = fixture(1);
        let mut s = source(&pgen, &pvar, 2).unwrap();
        assert!(s.next_record().unwrap().is_some());
        let err = s.next_record().expect_err("must error").to_string();
        assert!(err.contains(&pvar), "{err}");
        assert!(err.contains("index 1"), "{err}");
    }

    #[test]
    fn pvar_with_more_variants_than_pgen_errors_at_construction() {
        // The .pvar has 3 rows, so its contig range is [0, 3); the .pgen only has 2.
        let (_d, pgen, pvar) = fixture(3);
        let err = source(&pgen, &pvar, 3)
            .err()
            .expect("must error")
            .to_string();
        assert!(err.contains("outside"), "{err}");
        assert!(err.contains(&pgen), "{err}");
    }
}
