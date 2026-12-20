//! Native PGEN record source: decodes straight from the memory-mapped `.pgen` with the
//! clean-room `pgen-codec` crate; holds no GIL.
//!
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
    // Keyed by canonical path, so `./a.pgen` and `a.pgen` (or a symlink to it) share one
    // `Arc` and a `source="self"` dosage field is recognised as the main file.
    let mut cache: HashMap<std::path::PathBuf, Arc<PgenFile>> = HashMap::new();
    let mut get = |p: &str| -> Result<Arc<PgenFile>, ConversionError> {
        let key = std::fs::canonicalize(p).unwrap_or_else(|_| Path::new(p).to_path_buf());
        if let Some(f) = cache.get(&key) {
            return Ok(Arc::clone(f));
        }
        let f = Arc::new(
            PgenFile::open(Path::new(p), None, n_file_samples)
                .map_err(|e| ConversionError::Input(format!("cannot open {p}: {e}")))?,
        );
        cache.insert(key, Arc::clone(&f));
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

/// Windows sampled to price sparse chunk slots, and variants per window.
pub const SLOT_SAMPLE_WINDOWS: usize = 16;
pub const SLOT_SAMPLE_WINDOW_LEN: usize = 128;

/// Up to `windows` evenly spaced windows of `len` consecutive variants across
/// the concatenation of `ranges` (`[lo, hi)` variant indices). A window never
/// crosses a range end. When the ranges hold at most `windows * len` variants
/// in all, every variant is covered.
pub fn sample_windows(
    ranges: &[(usize, usize)],
    windows: usize,
    len: usize,
) -> Vec<(usize, usize)> {
    let total: usize = ranges.iter().map(|&(lo, hi)| hi.saturating_sub(lo)).sum();
    if total == 0 || windows == 0 || len == 0 {
        return Vec::new();
    }
    if total <= windows * len {
        return ranges.iter().copied().filter(|&(lo, hi)| hi > lo).collect();
    }
    let span = total - len;
    let mut out = Vec::with_capacity(windows);
    for i in 0..windows {
        let mut off = if windows == 1 {
            0
        } else {
            i * span / (windows - 1)
        };
        for &(lo, hi) in ranges {
            let n = hi.saturating_sub(lo);
            if off < n {
                out.push((lo + off, (lo + off + len).min(hi)));
                break;
            }
            off -= n;
        }
    }
    out.dedup();
    out
}

/// Mean sparse bytes per variant (atom) in each sampled window of the hardcall stream:
/// per ALT atom, its carrier set plus the record's missing set, each the smaller of a
/// 4 B-per-hap list and the `n_haps / 8`-byte bitset (the packer's rule), plus
/// [`crate::types::HAPSET_FIXED_BYTES`] per set. One entry per non-empty window.
pub fn sample_sparse_slot_bytes(
    file: &PgenFile,
    samples: &SampleMap,
    windows: &[(usize, usize)],
) -> Result<Vec<f64>, ConversionError> {
    let n_haps = 2 * samples.n_out() as u64;
    let bitset = n_haps.div_ceil(8);
    let set_bytes = |count: u64| (4 * count).min(bitset) + crate::types::HAPSET_FIXED_BYTES;
    let mut means = Vec::with_capacity(windows.len());
    let mut dv = DecodedVariant::default();
    for &(lo, hi) in windows {
        let mut dec = file
            .decoder(
                to_u32(lo)?,
                to_u32(hi)?,
                samples,
                Want {
                    phase: false,
                    dosage: false,
                },
            )
            .map_err(|e| ConversionError::Input(format!("slot sampling [{lo}, {hi}): {e}")))?;
        let (mut bytes, mut atoms) = (0u64, 0u64);
        loop {
            let more = dec.next_variant(None, &mut dv).map_err(|e| {
                ConversionError::Input(format!("slot sampling variant {}: {e}", dv.vidx))
            })?;
            if !more {
                break;
            }
            let n_alts = dv.n_alleles.saturating_sub(1).max(1) as usize;
            let mut per_allele = vec![0u64; n_alts + 1];
            let mut missing = 0u64;
            for &a in &dv.alleles {
                if a < 0 {
                    missing += 1;
                } else if (a as usize) <= n_alts {
                    per_allele[a as usize] += 1;
                }
            }
            for &c in &per_allele[1..] {
                bytes += set_bytes(c) + set_bytes(missing);
                atoms += 1;
            }
        }
        if atoms > 0 {
            means.push(bytes as f64 / atoms as f64);
        }
    }
    Ok(means)
}

/// The shared, immutable inputs the decoders borrow from.
struct Inputs {
    file: Arc<PgenFile>,
    dosage_files: Vec<Arc<PgenFile>>,
    samples: Arc<SampleMap>,
}

/// One decoder over the hardcalls (+phase), plus one per dosage field that lives in a
/// different file; all advance in lockstep. A dosage field that is the main file itself is
/// `None` here: the main decoder also decodes its dosage track (`dv.dosage`), so the file
/// is decoded once.
struct Decoders<'a> {
    main: VariantDecoder<'a>,
    dosage: Vec<Option<VariantDecoder<'a>>>,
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
    /// Reused decode scratch (hardcalls) and per-dosage-field scratch (unused for a field
    /// served by the main decoder).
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
        pvar: PvarReader,
        var_start: usize,
        var_end: usize,
        regions: Vec<(u32, u32)>,
        overlap: OverlapMode,
    ) -> Result<Self, ConversionError> {
        let n_out = samples.n_out() as usize;
        let pvar_path = pvar.path().to_string();
        let dosage_shares_pvar: Vec<bool> =
            dosage_files.iter().map(|d| Arc::ptr_eq(d, &file)).collect();
        let n_dosage = dosage_files.len();
        let any_self_dosage = dosage_shares_pvar.iter().any(|&b| b);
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
                            dosage: any_self_dosage,
                        },
                    )
                    .map_err(|e| wrap("hardcall", 0, e))?;
                let dosage = inp
                    .dosage_files
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        if dosage_shares_pvar[i] {
                            return Ok(None);
                        }
                        f.decoder(
                            lo,
                            hi,
                            &inp.samples,
                            Want {
                                phase: false,
                                dosage: true,
                            },
                        )
                        .map(Some)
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
            pvar_path,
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

impl NativePgenRecordSource {
    /// Number of `pgen-codec` decoders this source holds open: the main one plus one per
    /// dosage field that lives in a different file. A dosage field that is the main
    /// file costs none (test seam for the one-decoder guarantee).
    pub fn decoder_count(&self) -> usize {
        self.cell
            .with_dependent(|_, dec| 1 + dec.dosage.iter().flatten().count())
    }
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
                    let Some(d) = d else { continue };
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
            // non-carrier's dosage, whereas the stored parity oracle keeps every
            // sample's dosage. Hardcall-only records are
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
                .zip(&self.dosage_shares_pvar)
                .map(|(d, &shared)| {
                    // A field that is the main file was decoded by the main decoder.
                    let d = if shared { &self.dv } else { d };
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
            PvarReader::open(pvar, 0)?,
            0,
            var_end,
            vec![],
            OverlapMode::Pos,
        )
    }

    /// Two-sample `.pgen` with ALT dosages 1.0 and 2.0 (consistent with the hardcalls).
    fn dosage_fixture() -> (tempfile::TempDir, String, String) {
        use pgen_codec::testenc::ModelDosage;
        let mk = |gt: (u32, u32), d: u16| ModelVariant {
            n_alleles: 2,
            gts: vec![Some(gt), Some(gt)],
            phase: vec![None, None],
            dosage: Some(vec![
                Some(ModelDosage {
                    per_allele: vec![d],
                    dphase: None,
                }),
                Some(ModelDosage {
                    per_allele: vec![d],
                    dphase: None,
                }),
            ]),
        };
        let enc = encode(
            N,
            &[mk((0, 1), 16384), mk((1, 1), 32768)],
            &EncodeOpts::default(),
        );
        let dir = tempfile::tempdir().unwrap();
        let pgen = dir.path().join("d.pgen");
        std::fs::write(&pgen, &enc.pgen).unwrap();
        // A byte-identical copy at another path is a genuinely separate dosage file.
        std::fs::write(dir.path().join("copy.pgen"), &enc.pgen).unwrap();
        let mut pvar = String::from("#CHROM\tPOS\tID\tREF\tALT\n");
        for i in 0..2 {
            pvar += &format!("1\t{}\tv{i}\tA\tG\n", 10 + i);
        }
        let pvar_path = dir.path().join("d.pvar");
        std::fs::write(&pvar_path, pvar).unwrap();
        (
            dir,
            pgen.to_str().unwrap().to_string(),
            pvar_path.to_str().unwrap().to_string(),
        )
    }

    fn dosage_source(pgen: &str, pvar: &str, dosage_path: &str) -> NativePgenRecordSource {
        let inp = open_inputs(pgen, &[dosage_path.to_string()], N, &[0, 1]).unwrap();
        NativePgenRecordSource::new(
            inp.file,
            inp.dosage_files,
            inp.samples,
            vec![pgen.to_string(), dosage_path.to_string()],
            PvarReader::open(pvar, 0).unwrap(),
            0,
            2,
            vec![],
            OverlapMode::Pos,
        )
        .unwrap()
    }

    fn all_dosages(s: &mut NativePgenRecordSource) -> Vec<Vec<f64>> {
        let mut out = vec![];
        while let Some(r) = s.next_record().unwrap() {
            let FormatVals::Dense(f) = r.format_vals else {
                panic!("dosage records are dense")
            };
            let f = f[0].as_ref().unwrap();
            out.push((0..f.num_samples()).map(|s| f.sample(s)[0]).collect());
        }
        out
    }

    #[test]
    fn self_dosage_opens_one_decoder_and_matches_a_separate_file() {
        let (d, pgen, pvar) = dosage_fixture();
        let mut own = dosage_source(&pgen, &pvar, &pgen);
        assert_eq!(
            own.decoder_count(),
            1,
            "source=self must not open a second decoder"
        );
        // Same file through a non-canonical spelling is still the same file.
        let dotted = format!("{}/./d.pgen", d.path().display());
        let mut alias = dosage_source(&pgen, &pvar, &dotted);
        assert_eq!(alias.decoder_count(), 1);
        let copy = d.path().join("copy.pgen").to_str().unwrap().to_string();
        let mut sep = dosage_source(&pgen, &pvar, &copy);
        assert_eq!(
            sep.decoder_count(),
            2,
            "a different file keeps its own decoder"
        );
        let want = all_dosages(&mut sep);
        assert_eq!(want, vec![vec![1.0, 1.0], vec![2.0, 2.0]]);
        assert_eq!(all_dosages(&mut own), want);
        assert_eq!(all_dosages(&mut alias), want);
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

    /// A biallelic `.pgen` of `n` samples whose variant `v` has ALT frequency
    /// `af(v)` (deterministic LCG draws per hap).
    fn af_pgen(
        n: u32,
        n_variants: usize,
        af: impl Fn(usize) -> f64,
    ) -> (tempfile::TempDir, String) {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut draw = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let vars: Vec<ModelVariant> = (0..n_variants)
            .map(|v| {
                let p = af(v);
                let gts = (0..n)
                    .map(|_| {
                        let (a, b) = (u32::from(draw() < p), u32::from(draw() < p));
                        Some((a.min(b), a.max(b)))
                    })
                    .collect();
                ModelVariant {
                    n_alleles: 2,
                    gts,
                    phase: vec![None; n as usize],
                    dosage: None,
                }
            })
            .collect();
        let enc = encode(n, &vars, &EncodeOpts::default());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.pgen");
        std::fs::write(&path, &enc.pgen).unwrap();
        (dir, path.to_str().unwrap().to_string())
    }

    /// The planner's slot price for `af_pgen` data, through the real sampler.
    fn sampled_price(n: u32, n_variants: usize, af: impl Fn(usize) -> f64) -> (u64, u64) {
        let (_dir, path) = af_pgen(n, n_variants, af);
        let idx: Vec<u32> = (0..n).collect();
        let inp = open_inputs(&path, &[], n, &idx).unwrap();
        let windows = sample_windows(
            &[(0, n_variants)],
            SLOT_SAMPLE_WINDOWS,
            SLOT_SAMPLE_WINDOW_LEN,
        );
        let means = sample_sparse_slot_bytes(&inp.file, &inp.samples, &windows).unwrap();
        let dense = crate::svar3::py::per_variant_bytes(n as usize, 2, 0);
        (
            crate::budget::pgen_slot_variant_bytes(n as usize, 2, 0, Some(&means)),
            dense,
        )
    }

    #[test]
    fn all_common_pgen_prices_at_or_near_dense() {
        let (price, dense) = sampled_price(4000, 300, |_| 0.3);
        assert!(
            price as f64 >= 0.6 * dense as f64,
            "{price} vs dense {dense}"
        );
        assert!(price <= dense);
    }

    #[test]
    fn all_rare_pgen_prices_far_below_dense() {
        let (price, dense) = sampled_price(4000, 300, |_| 0.0005);
        assert!(
            (price as f64) < 0.2 * dense as f64,
            "{price} vs dense {dense}"
        );
    }

    #[test]
    fn mixed_pgen_prices_by_its_one_common_window() {
        let (common, _) = sampled_price(4000, 300, |_| 0.3);
        let (rare, _) = sampled_price(4000, 300, |_| 0.0005);
        // 4,000 variants > 16 x 128, so windows are evenly spaced and the first
        // one is variants [0, 128): common there, rare everywhere else.
        let (mixed, _) = sampled_price(4000, 4000, |v| if v < 128 { 0.3 } else { 0.0005 });
        assert!(mixed as f64 >= 0.9 * common as f64, "{mixed} vs {common}");
        assert!(mixed > 3 * rare, "{mixed} vs rare {rare}");
    }

    #[test]
    fn sample_windows_spans_the_ranges_and_never_crosses_one() {
        // Small ranges are covered whole.
        assert_eq!(
            sample_windows(&[(0, 100), (500, 600)], 16, 128),
            [(0, 100), (500, 600)]
        );
        let w = sample_windows(&[(0, 5000), (10_000, 15_000)], 16, 128);
        assert_eq!(w.len(), 16);
        assert_eq!(w[0].0, 0);
        assert_eq!(w[15].1, 15_000);
        for &(lo, hi) in &w {
            assert!(hi - lo <= 128 && hi > lo);
            assert!(
                (hi <= 5000) || (lo >= 10_000),
                "crosses a range: {lo}..{hi}"
            );
        }
        assert!(sample_windows(&[], 16, 128).is_empty());
    }
}
