//! Reader facade (Task 9). Stub: signatures only.
#![allow(dead_code, unused_variables, clippy::ptr_arg)]

use crate::{Result, header::PgenHeader};
use std::marker::PhantomData;

pub struct PgenFile {
    _placeholder: (),
}

impl PgenFile {
    /// `index`: external index path; `None` ⇒ `<pgen>.pgi` is tried for modes 0x20/0x21.
    pub fn open(
        pgen: &std::path::Path,
        index: Option<&std::path::Path>,
        n_samples: u32,
    ) -> Result<Self> {
        todo!()
    }
    pub fn header(&self) -> &PgenHeader {
        todo!()
    }
    pub fn decoder<'a>(
        &'a self,
        lo: u32,
        hi: u32,
        samples: &'a SampleMap,
        want: Want,
    ) -> Result<VariantDecoder<'a>> {
        todo!()
    }
}

/// File sample → output sample (`u32::MAX` = dropped), plus a monotone flag.
pub struct SampleMap {
    _placeholder: (),
}

impl SampleMap {
    pub fn identity(n: u32) -> Self {
        todo!()
    }
    /// Duplicates / out-of-range → `Invalid`.
    pub fn new(n_file: u32, out_to_file: &[u32]) -> Result<Self> {
        todo!()
    }
    pub fn n_out(&self) -> u32 {
        todo!()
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
    /// `want.dosage`: per output sample, NaN = missing, pgenlib `read_dosages_range` semantics.
    pub dosage: Vec<f32>,
}

pub struct VariantDecoder<'a> {
    _marker: PhantomData<&'a ()>,
}

impl<'a> VariantDecoder<'a> {
    /// Decodes the next variant of `[lo, hi)`. `n_alleles_hint` = .pvar ALT count + 1; must match
    /// header counts when stored; required when the header has none and the record has bit 3 set.
    /// Returns `false` after `hi`.
    pub fn next_variant(
        &mut self,
        n_alleles_hint: Option<u32>,
        out: &mut DecodedVariant,
    ) -> Result<bool> {
        todo!()
    }
}
