//! Reader facade: memory-maps a `.pgen` (or PLINK 1 `.bed`) and decodes variants one at a time
//! into a sparse, per-haplotype representation.
//!
//! Output semantics (verified against pgenlib's golden output, see `tests/golden.rs`):
//!
//! * a missing call yields `-1` on both haplotypes;
//! * a homozygous call yields the same allele on both haplotypes;
//! * an unphased het yields its two alleles in ascending order; a phased het does the same when
//!   the phase bit is clear and swaps them when it is set (spec §2.3.5);
//! * REF (0) entries are omitted from `hap_cols`.

use crate::{
    PgenError, Result,
    bits::Cursor,
    cats::{Cats, SparseCats},
    dosage::{Dosages, parse_dosage_tracks},
    header::{PgenHeader, RecordInfo, StorageMode},
    main_track::{LdRef, decode_main},
    multiallelic::{Patches, parse_patches},
    phase::{HetPhase, Phase, parse_phase},
};
use memmap2::{Advice, Mmap};
use std::{fs::File, path::Path};

/// Variants per header block; chunk size for record-info fetches.
const BLOCK: u32 = 1 << 16;
/// Stored dosage value meaning "missing" (fixed-width dosage tracks).
const MISSING_DOSAGE: u16 = u16::MAX;
/// Stored dosages are in units of 2^-14.
const DOSAGE_SCALE: f32 = 16384.0;

fn invalid(what: &'static str, detail: impl Into<String>) -> PgenError {
    PgenError::Invalid {
        what,
        detail: detail.into(),
    }
}

#[allow(unsafe_code)]
fn map_file(path: &Path) -> Result<Mmap> {
    let file = File::open(path)?;
    // SAFETY: the mapping is read-only and never exposed as a `&mut`. Precondition (documented
    // on `PgenFile::open`): the file must not be mutated or truncated while mapped. Truncation
    // raises SIGBUS on access and concurrent modification is undefined behaviour; both are
    // outside this API's contract.
    unsafe { Mmap::map(&file) }.map_err(PgenError::from)
}

/// An open PGEN (or `.bed`) file. `Send + Sync`: share it across threads with `Arc`.
pub struct PgenFile {
    map: Mmap,
    header: PgenHeader,
}

impl PgenFile {
    /// `index`: external index path; `None` ⇒ `<pgen>.pgi` is tried for modes 0x20/0x21.
    ///
    /// The files are memory-mapped. **Contract:** they must not be modified or truncated while
    /// this `PgenFile` (or any decoder borrowed from it) is alive. Truncation raises `SIGBUS`
    /// on access and concurrent modification is undefined behaviour.
    pub fn open(pgen: &Path, index: Option<&Path>, n_samples: u32) -> Result<Self> {
        let map = map_file(pgen)?;
        let index_map = match index {
            Some(p) => Some(map_file(p)?),
            None => {
                // Only modes 0x20/0x21 need an index; the header parser rejects a stray one,
                // so look at the mode byte before probing for the default `<pgen>.pgi`.
                let wants = map.len() >= 3 && map[0] == 0x6c && map[1] == 0x1b && {
                    matches!(map[2], 0x20 | 0x21)
                };
                if wants {
                    let mut p = pgen.as_os_str().to_owned();
                    p.push(".pgi");
                    Some(map_file(Path::new(&p))?)
                } else {
                    None
                }
            }
        };
        let header = PgenHeader::parse(&map, index_map.as_deref(), n_samples)?;
        Ok(Self { map, header })
    }

    pub fn header(&self) -> &PgenHeader {
        &self.header
    }

    /// Decoder over variants `[lo, hi)`. Output samples follow `samples`.
    pub fn decoder<'a>(
        &'a self,
        lo: u32,
        hi: u32,
        samples: &'a SampleMap,
        want: Want,
    ) -> Result<VariantDecoder<'a>> {
        let m = self.header.n_variants();
        if lo > hi || hi > m {
            return Err(invalid(
                "variant range",
                format!("[{lo}, {hi}) outside 0..{m}"),
            ));
        }
        if samples.n_file != self.header.n_samples() {
            return Err(invalid(
                "sample map",
                format!(
                    "built for {} file samples, file has {}",
                    samples.n_file,
                    self.header.n_samples()
                ),
            ));
        }
        let mut d = VariantDecoder {
            file: self,
            samples,
            want,
            lo,
            hi,
            next: lo,
            poisoned: false,
            recs: Vec::new(),
            recs_start: lo,
            counts: Vec::new(),
            counts_stored: false,
            ld: LdRef::default(),
            cats: Cats::Sparse(SparseCats::from_parts(0, 0, Vec::new(), Vec::new())),
            patches: Patches::default(),
            phase: Phase::default(),
            dosages: Dosages::default(),
            pairs: Vec::new(),
            skip_calls: false,
        };
        if lo < hi {
            d.warm_up()?;
        }
        Ok(d)
    }

    fn record(&self, r: &RecordInfo) -> Result<&[u8]> {
        let end = r
            .offset
            .checked_add(u64::from(r.len))
            .filter(|&e| e <= self.map.len() as u64)
            .ok_or(PgenError::Truncated {
                what: "variant record",
                offset: r.offset,
            })?;
        Ok(&self.map[r.offset as usize..end as usize])
    }
}

/// File sample → output sample (`u32::MAX` = dropped), plus a monotone flag.
pub struct SampleMap {
    n_file: u32,
    n_out: u32,
    to_out: Vec<u32>,
    /// Kept samples keep their relative order, so per-variant output is already sorted.
    monotone: bool,
}

impl SampleMap {
    pub fn identity(n: u32) -> Self {
        Self {
            n_file: n,
            n_out: n,
            to_out: (0..n).collect(),
            monotone: true,
        }
    }

    /// Output sample `o` is file sample `out_to_file[o]`. Duplicates / out-of-range → `Invalid`.
    pub fn new(n_file: u32, out_to_file: &[u32]) -> Result<Self> {
        let n_out = u32::try_from(out_to_file.len())
            .ok()
            .filter(|&n| n <= n_file)
            .ok_or_else(|| invalid("sample map", "more output samples than file samples"))?;
        let mut to_out = vec![u32::MAX; n_file as usize];
        for (o, &f) in (0u32..).zip(out_to_file) {
            let slot = to_out
                .get_mut(f as usize)
                .ok_or_else(|| invalid("sample map", format!("sample {f} >= {n_file}")))?;
            if *slot != u32::MAX {
                return Err(invalid("sample map", format!("duplicate sample {f}")));
            }
            *slot = o;
        }
        Ok(Self {
            n_file,
            n_out,
            to_out,
            monotone: out_to_file.windows(2).all(|w| w[0] < w[1]),
        })
    }

    pub fn n_out(&self) -> u32 {
        self.n_out
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Want {
    pub phase: bool,
    pub dosage: bool,
}

#[derive(Default)]
pub struct DecodedVariant {
    pub vidx: u32,
    pub n_alleles: u32,
    /// Strictly ascending `2·out_sample + hap`, non-REF calls only.
    pub hap_cols: Vec<u32>,
    /// Parallel to `hap_cols`; k ≥ 1 = ALTk, −1 = missing.
    pub alleles: Vec<i32>,
    /// Over kept samples (only when `want.phase`).
    pub any_phased_het: bool,
    pub any_unphased_het: bool,
    /// Output-sample indices of the unphased hets (only when `want.phase`), in file-sample
    /// order of the kept samples.
    pub unphased_hets: Vec<u32>,
    /// `want.dosage`: per output sample, NaN = missing, pgenlib `read_dosages_range` semantics.
    pub dosage: Vec<f32>,
}

pub struct VariantDecoder<'a> {
    file: &'a PgenFile,
    samples: &'a SampleMap,
    want: Want,
    lo: u32,
    hi: u32,
    /// Next variant to hand out.
    next: u32,
    poisoned: bool,
    /// Record infos for `recs_start..recs_start + recs.len()` (one header block at a time).
    recs: Vec<RecordInfo>,
    recs_start: u32,
    counts: Vec<u32>,
    counts_stored: bool,
    ld: LdRef,
    cats: Cats,
    patches: Patches,
    phase: Phase,
    dosages: Dosages,
    /// Scratch for sorting non-monotone output.
    pairs: Vec<(u32, i32)>,
    /// Dosage-only reads: leave `hap_cols`/`alleles` empty.
    skip_calls: bool,
}

impl VariantDecoder<'_> {
    /// Skip emitting `hap_cols`/`alleles` (and `unphased_hets`): for dosage-only reads, where
    /// `want.dosage` is set and the calls are not wanted. Dosages are unaffected.
    #[must_use]
    pub fn skip_calls(mut self, on: bool) -> Self {
        self.skip_calls = on;
        self
    }

    /// Loads the record infos of the block chunk starting at `v` (≤ `hi`).
    fn fetch(&mut self, v: u32) -> Result<()> {
        let end = (v / BLOCK)
            .checked_add(1)
            .and_then(|b| b.checked_mul(BLOCK))
            .map_or(self.hi, |e| e.min(self.hi));
        let h = &self.file.header;
        h.records(v, end, &mut self.recs)?;
        self.counts_stored = h.allele_counts(v, end, &mut self.counts)?;
        self.recs_start = v;
        Ok(())
    }

    fn rec(&mut self, v: u32) -> Result<RecordInfo> {
        let in_chunk = v >= self.recs_start && ((v - self.recs_start) as usize) < self.recs.len();
        if !in_chunk {
            self.fetch(v)?;
        }
        Ok(self.recs[(v - self.recs_start) as usize])
    }

    /// Decodes main tracks from the LD anchor up to (excluding) `lo` to prime LD state, and
    /// hints the kernel that the range is read sequentially.
    fn warm_up(&mut self) -> Result<()> {
        let h = &self.file.header;
        let anchor = h.ld_anchor(self.lo)?;
        let (mode, n) = (h.mode(), h.n_samples());
        let first = self.rec(anchor)?;
        // Only for shard-sized ranges: `madvise` takes the mmap lock for writing and can split
        // VMAs, which hurts when many threads decode small ranges from one mapping.
        // Applied for ranges of >= BLOCK (65536) variants. Measured on n100k_1Mb (whole-file
        // decode, 12 interleaved runs each): CPU time identical with and without (0.91 s
        // both); median wall 1.07 s vs 1.16 s cold-cache and 1.10 s vs 1.17 s warm, within
        // noise on a loaded host. Kept: on this one file (71,751 variants, just over the threshold) it was not slower; the threshold only guards the
        // many-small-ranges mmap-lock case, which is not measured here.
        if self.hi - self.lo >= BLOCK
            && let Ok(len) = h.record_bytes(anchor, self.hi)
        {
            // Best effort only: never a correctness dependency.
            let _ =
                self.file
                    .map
                    .advise_range(Advice::Sequential, first.offset as usize, len as usize);
        }
        for v in anchor..self.lo {
            let r = self.rec(v)?;
            let bytes = self.file.record(&r)?;
            let mut cur = Cursor::new(bytes);
            decode_main(&mut cur, r.rtype, mode, n, &mut self.ld, &mut self.cats)?;
        }
        Ok(())
    }

    /// Decodes the next variant of `[lo, hi)`. `n_alleles_hint` = .pvar ALT count + 1; must match
    /// header counts when stored; required when the header has none and the record has bit 3 set.
    /// Returns `false` after `hi`. After an error the decoder is poisoned.
    pub fn next_variant(
        &mut self,
        n_alleles_hint: Option<u32>,
        out: &mut DecodedVariant,
    ) -> Result<bool> {
        if self.poisoned {
            return Err(invalid("decoder", "poisoned by an earlier error"));
        }
        if self.next >= self.hi {
            return Ok(false);
        }
        let r = self.decode_one(n_alleles_hint, out);
        match r {
            Ok(()) => {
                self.next += 1;
                Ok(true)
            }
            Err(e) => {
                self.poisoned = true;
                Err(e)
            }
        }
    }

    fn decode_one(&mut self, hint: Option<u32>, out: &mut DecodedVariant) -> Result<()> {
        let v = self.next;
        let rec = self.rec(v)?;
        let file = self.file;
        let h = &file.header;
        let (mode, n) = (h.mode(), h.n_samples());
        let bytes = file.record(&rec)?;
        let mut cur = Cursor::new(bytes);
        decode_main(&mut cur, rec.rtype, mode, n, &mut self.ld, &mut self.cats)?;

        // Track bits; PLINK 1 records have only the genotype track.
        let rtype = if mode == StorageMode::Bed {
            0
        } else {
            rec.rtype
        };
        let (has_multi, has_phase) = (rtype & 8 != 0, rtype & 16 != 0);

        // Resolve the allele count.
        let stored = self
            .counts_stored
            .then(|| self.counts[(v - self.recs_start) as usize]);
        if let (Some(s), Some(h)) = (stored, hint)
            && s != h
        {
            return Err(invalid(
                "allele count",
                format!("variant {v}: hint {h} != header count {s}"),
            ));
        }
        let n_alleles = match stored.or(hint) {
            Some(a) if a < 2 => {
                return Err(invalid("allele count", format!("variant {v}: {a} < 2")));
            }
            Some(a) => a,
            None if has_multi => {
                return Err(invalid(
                    "allele count",
                    format!("variant {v} is multiallelic but no allele count is known"),
                ));
            }
            None => 2,
        };

        self.patches.het.clear();
        self.patches.hom.clear();
        if has_multi {
            parse_patches(&mut cur, &self.cats, n_alleles, &mut self.patches)?;
        }

        // Phase track: needed for hap order (want.phase) and to locate the dosage tracks.
        let parse_ph = has_phase && (self.want.phase || self.want.dosage);
        if parse_ph {
            let hets = self.cats.count(1)
                + self.patches.hom.iter().filter(|&&(_, a, b)| a != b).count() as u32;
            parse_phase(&mut cur, hets, &mut self.phase)?;
        }
        let use_phase = self.want.phase && has_phase;

        let variable = h.is_variable_width();
        if self.want.dosage {
            parse_dosage_tracks(
                &mut cur,
                rtype,
                n,
                n_alleles,
                variable,
                &self.cats,
                true,
                &mut self.dosages,
            )?;
            if cur.remaining() != 0 {
                return Err(invalid(
                    "variant record",
                    format!("variant {v}: {} trailing bytes", cur.remaining()),
                ));
            }
        } else {
            self.dosages.ids.clear();
            self.dosages.values.clear();
        }

        out.vidx = v;
        out.n_alleles = n_alleles;
        out.hap_cols.clear();
        out.alleles.clear();
        out.any_phased_het = false;
        out.any_unphased_het = false;
        out.unphased_hets.clear();
        let n_out = self.samples.n_out as usize;
        out.dosage.clear();
        if self.want.dosage {
            out.dosage.resize(n_out, 0.0);
        }

        self.emit_calls(use_phase, out);
        self.sort_output(out);
        if self.want.dosage {
            self.apply_stored_dosages(n_alleles, out)?;
        }
        Ok(())
    }

    /// One ascending pass over the non-REF calls in file-sample order.
    fn emit_calls(&self, use_phase: bool, out: &mut DecodedVariant) {
        let map = &self.samples.to_out;
        let want_dosage = self.want.dosage;
        let want_phase = self.want.phase;
        let emit = !self.skip_calls;
        let (het_p, hom_p) = (&self.patches.het, &self.patches.hom);
        let (mut hi, mut oi) = (0usize, 0usize);
        let mut phases = use_phase.then(|| self.phase.iter());
        let DecodedVariant {
            hap_cols,
            alleles,
            any_phased_het,
            any_unphased_het,
            unphased_hets,
            dosage,
            ..
        } = out;

        self.cats.for_each_nonref(|s, c| {
            // `None` = missing call.
            let call: Option<(u32, u32)> = match c {
                1 => {
                    while hi < het_p.len() && het_p[hi].0 < s {
                        hi += 1;
                    }
                    Some(match het_p.get(hi) {
                        Some(&(ps, k)) if ps == s => (0, k),
                        _ => (0, 1),
                    })
                }
                2 => {
                    while oi < hom_p.len() && hom_p[oi].0 < s {
                        oi += 1;
                    }
                    Some(match hom_p.get(oi) {
                        Some(&(ps, a, b)) if ps == s => (a, b),
                        _ => (1, 1),
                    })
                }
                _ => None,
            };
            // The phase iterator must advance for every het, kept or not.
            let ph = match call {
                Some((a, b)) if a != b => phases
                    .as_mut()
                    .and_then(Iterator::next)
                    .unwrap_or(HetPhase::Unphased),
                _ => HetPhase::Unphased,
            };
            let so = map[s as usize];
            if so == u32::MAX {
                return;
            }
            let col = 2 * so;
            match call {
                None => {
                    if emit {
                        hap_cols.extend([col, col + 1]);
                        alleles.extend([-1, -1]);
                    }
                    if want_dosage {
                        dosage[so as usize] = f32::NAN;
                    }
                }
                Some((a, b)) => {
                    let (x, y) = if a == b {
                        (a, b)
                    } else {
                        match ph {
                            HetPhase::Swapped => (b, a),
                            _ => (a, b),
                        }
                    };
                    if a != b && want_phase && emit {
                        if ph == HetPhase::Unphased {
                            *any_unphased_het = true;
                            unphased_hets.push(so);
                        } else {
                            *any_phased_het = true;
                        }
                    }
                    if emit && x != 0 {
                        hap_cols.push(col);
                        alleles.push(x as i32);
                    }
                    if emit && y != 0 {
                        hap_cols.push(col + 1);
                        alleles.push(y as i32);
                    }
                    if want_dosage {
                        dosage[so as usize] = f32::from(u8::from(a == 1) + u8::from(b == 1));
                    }
                }
            }
        });
    }

    /// Restores ascending column order when the sample map is not monotone.
    fn sort_output(&mut self, out: &mut DecodedVariant) {
        if self.skip_calls || self.samples.monotone || out.hap_cols.len() < 2 {
            return;
        }
        self.pairs.clear();
        self.pairs.extend(
            out.hap_cols
                .iter()
                .copied()
                .zip(out.alleles.iter().copied()),
        );
        self.pairs.sort_unstable_by_key(|p| p.0);
        for (i, &(c, a)) in self.pairs.iter().enumerate() {
            out.hap_cols[i] = c;
            out.alleles[i] = a;
        }
    }

    /// Stored dosages override the hard-call defaults. Track 4 holds the *total* ALT dosage; on
    /// multiallelic variants the ALT1 dosage (what the hard-call default also means, FINDINGS
    /// Q7) is `v − Σ rare-ALT dosages` of that sample (spec §2.3.7).
    fn apply_stored_dosages(&self, n_alleles: u32, out: &mut DecodedVariant) -> Result<()> {
        let map = &self.samples.to_out;
        let d = &self.dosages;
        // Rare keys are `sample << b | (allele − 2)`, sorted, hence grouped by sample.
        let b = 32 - n_alleles.saturating_sub(3).leading_zeros();
        let mut j = 0usize;
        for (&s, &v) in d.ids.iter().zip(&d.values) {
            let mut rare_sum = 0u32;
            while j < d.rare.len() && (d.rare[j].0 >> b) < u64::from(s) {
                j += 1;
            }
            while j < d.rare.len() && (d.rare[j].0 >> b) == u64::from(s) {
                rare_sum += u32::from(d.rare[j].1);
                j += 1;
            }
            let so = map[s as usize];
            if so == u32::MAX {
                continue;
            }
            out.dosage[so as usize] = if v == MISSING_DOSAGE {
                f32::NAN
            } else {
                let alt1 = u32::from(v).checked_sub(rare_sum).ok_or_else(|| {
                    invalid(
                        "dosage",
                        format!("sample {s}: rare ALT dosages {rare_sum} exceed total {v}"),
                    )
                })?;
                alt1 as f32 / DOSAGE_SCALE
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_map_rejects_bad_input() {
        assert!(matches!(
            SampleMap::new(4, &[0, 2, 2]),
            Err(PgenError::Invalid { .. })
        ));
        assert!(matches!(
            SampleMap::new(4, &[0, 4]),
            Err(PgenError::Invalid { .. })
        ));
        assert!(matches!(
            SampleMap::new(2, &[0, 1, 0]),
            Err(PgenError::Invalid { .. })
        ));
    }

    #[test]
    fn sample_map_monotone_flag() {
        assert!(SampleMap::new(5, &[1, 3, 4]).unwrap().monotone);
        let m = SampleMap::new(5, &[4, 1]).unwrap();
        assert!(!m.monotone);
        assert_eq!(m.n_out(), 2);
        assert_eq!(m.to_out, [u32::MAX, 1, u32::MAX, u32::MAX, 0]);
    }

    #[cfg(feature = "testenc")]
    #[test]
    fn multiallelic_stored_dosage_is_alt1_only() {
        use crate::testenc::{EncodeOpts, ModelDosage, ModelVariant, encode};
        let dos = |per_allele: Vec<u16>| {
            Some(ModelDosage {
                per_allele,
                dphase: None,
            })
        };
        let v = ModelVariant {
            n_alleles: 3,
            gts: vec![Some((0, 2)), Some((1, 1)), Some((0, 0)), None],
            phase: vec![None; 4],
            dosage: Some(vec![
                dos(vec![1000, 15000]),
                dos(vec![32000, 0]),
                dos(vec![0, 0]),
                None,
            ]),
        };
        let enc = encode(4, &[v], &EncodeOpts::default());
        let p = std::env::temp_dir().join(format!("pgen_t9_alt1_{}.pgen", std::process::id()));
        std::fs::write(&p, &enc.pgen).unwrap();
        let f = PgenFile::open(&p, None, 4).unwrap();
        let map = SampleMap::identity(4);
        let want = Want {
            phase: false,
            dosage: true,
        };
        let mut d = f.decoder(0, 1, &map, want).unwrap();
        let mut out = DecodedVariant::default();
        assert!(d.next_variant(Some(3), &mut out).unwrap());
        std::fs::remove_file(&p).ok();
        assert_eq!(out.dosage[0], 1000.0 / 16384.0); // v = 16000, u(ALT2) = 15000
        assert_eq!(out.dosage[1], 32000.0 / 16384.0);
        assert_eq!(out.dosage[2], 0.0);
        assert!(out.dosage[3].is_nan());
    }

    #[test]
    fn pgen_file_is_send_sync() {
        fn is<T: Send + Sync>() {}
        is::<PgenFile>();
        is::<SampleMap>();
    }
}
