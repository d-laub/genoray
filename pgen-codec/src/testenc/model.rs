//! Plain-data model of a PGEN dataset, plus encoder options and output.

/// Per-sample dosage of one variant. Units: `2^15` scale (see spec §2.3.6), so the total
/// ALT dosage `v = sum(per_allele)` is in `[0, 2^15]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDosage {
    /// Length `A - 1`: `per_allele[i]` is the dosage of ALT`i+1` (`u_{i+1}`). The first
    /// entry is the "first ALT allele" dosage, the rest are the rare ALT alleles.
    pub per_allele: Vec<u16>,
    /// `Some` = explicit dosage-phase stored for this sample (tracks 7/8, and 9/10 when
    /// `A > 2`); `None` = no explicit dosage-phase (implicit for biallelic).
    /// Length `A - 1` when `Some`: `dphase[0]` is the total track-#8 value `δ`
    /// (`2^14 * (left - right)` total ALT dosage); `dphase[i]` for `i >= 1` is the
    /// dosage-phase `δ_a` of rare ALT allele `a = i + 1` (track #10; `0` = unlisted).
    pub dphase: Option<Vec<i16>>,
}

impl ModelDosage {
    /// Total ALT dosage `v` (the track #4 value).
    pub fn total(&self) -> u32 {
        self.per_allele.iter().map(|&u| u32::from(u)).sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelVariant {
    /// Allele count `A >= 2` (REF + ALTs).
    pub n_alleles: u32,
    /// Per sample: `Some((a, b))` with `a <= b`, allele indices `< A`; `None` = missing.
    pub gts: Vec<Option<(u32, u32)>>,
    /// Per sample: `Some(swapped)` iff phased heterozygous (`a != b`). `swapped == true`
    /// means the stored order is (larger|smaller), i.e. VCF `b|a`.
    pub phase: Vec<Option<bool>>,
    /// `None` = no dosage data for this variant; else one entry per sample.
    pub dosage: Option<Vec<Option<ModelDosage>>>,
}

impl ModelVariant {
    /// Biallelic unphased variant from categories (0 = hom-ref, 1 = het, 2 = hom-alt,
    /// 3 = missing).
    pub fn from_cats(cats: &[u8]) -> Self {
        Self {
            n_alleles: 2,
            gts: cats
                .iter()
                .map(|&c| match c {
                    0 => Some((0, 0)),
                    1 => Some((0, 1)),
                    2 => Some((1, 1)),
                    _ => None,
                })
                .collect(),
            phase: vec![None; cats.len()],
            dosage: None,
        }
    }

    /// Main-track genotype category of sample `s`: 0 = hom-ref, 1 = REF-ALTx het,
    /// 2 = any genotype with no REF allele (hom-ALT or ALTx/ALTy), 3 = missing.
    pub fn category(&self, s: usize) -> u8 {
        match self.gts[s] {
            None => 3,
            Some((0, 0)) => 0,
            Some((0, _)) => 1,
            Some(_) => 2,
        }
    }

    pub fn cats(&self) -> Vec<u8> {
        (0..self.gts.len()).map(|s| self.category(s)).collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MainChoice {
    /// Smallest valid main-track encoding.
    Auto,
    /// Force record main type `t` (0..=7) when valid for the variant; otherwise fall back
    /// to `Auto` and note it in `Encoded::fallbacks`.
    ForceType(u8),
}

/// How dosage existence (aux tracks #3/#7) is laid out (spec §2.3.6 / §2.3.8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DosageLayout {
    /// Smallest valid layout.
    Auto,
    /// Bit 5 only: track #3 is a difflist of samples with dosage.
    Difflist,
    /// Bits 5 and 6: track #3 is an N-bit bitarray.
    Bitarray,
    /// Bit 6 only: track #4 has an entry for every sample (65535 = missing).
    Full,
}

#[derive(Clone, Debug)]
pub struct EncodeOpts {
    /// Storage mode byte: 0x01, 0x02, 0x03, 0x04, 0x10, 0x11, 0x20, 0x21.
    pub mode: u8,
    /// Header body format 0..=12 or 14, or `HEADER_AUTO` (smallest of 0..=7).
    pub header_fmt: u8,
    pub store_allele_counts: bool,
    /// Header bits 6-7 (0..=3); with 3 the flags are `prov_flag(i)`.
    pub prov_ref: u8,
    pub main_choice: MainChoice,
    /// Allow LD-compressed (types 2/3) records under `Auto`.
    pub use_ld: bool,
    /// Modes 0x11/0x21: emit writer-id, padding and developer extensions plus a footer.
    pub extensions: bool,
    pub dosage_layout: DosageLayout,
    // SPEC-AMBIGUITY: §2.3.5 says "H be the number of heterozygous hard-calls" without
    // saying whether ALTx/ALTy (both non-REF) hets are included. `true` = every call with
    // a != b counts; `false` = only REF-ALTx hets count (phased ALTx/ALTy hets are then
    // unrepresentable and `encode` panics on them; see `normalize_phase`).
    pub phase_counts_alt_hets: bool,
}

impl Default for EncodeOpts {
    fn default() -> Self {
        Self {
            mode: 0x10,
            header_fmt: super::encode::HEADER_AUTO,
            store_allele_counts: true,
            prov_ref: 1,
            main_choice: MainChoice::Auto,
            use_ld: true,
            extensions: false,
            dosage_layout: DosageLayout::Auto,
            phase_counts_alt_hets: true,
        }
    }
}

/// Clears phase on phased heterozygotes that the given H-definition cannot represent.
pub fn normalize_phase(vars: &mut [ModelVariant], phase_counts_alt_hets: bool) {
    if phase_counts_alt_hets {
        return;
    }
    for v in vars {
        for (g, p) in v.gts.iter().zip(v.phase.iter_mut()) {
            if matches!(g, Some((a, _)) if *a != 0) {
                *p = None;
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Encoded {
    pub pgen: Vec<u8>,
    /// External index file (modes 0x20/0x21).
    pub index: Option<Vec<u8>>,
    /// Chosen record type byte per variant (empty for modes 0x01-0x04's fixed types).
    pub types: Vec<u8>,
    /// Header body format actually used (`HEADER_AUTO` never appears here; fixed-width
    /// and bed modes report 0).
    pub header_fmt: u8,
    /// Requests that could not be honoured and were replaced by `Auto`.
    pub fallbacks: Vec<String>,
}
