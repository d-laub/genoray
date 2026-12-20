//! Dosage tracks 3–10 (Task 6). Stub: signatures only.
#![allow(dead_code, unused_variables, clippy::ptr_arg)]

use crate::{Result, bits::Cursor, cats::Cats};

#[derive(Default)]
pub struct Dosages {
    /// Samples with a track-4 value, ascending (all N for fixed-width: bit5 clear, bit6 set).
    pub ids: Vec<u32>,
    /// Track 4, parallel to `ids`; 65535 = missing (fixed-width only).
    pub values: Vec<u16>,
    /// Tracks 5/6: `(s·2^b + a−2, dosage)`.
    pub rare: Vec<(u64, u16)>,
    /// Tracks 7/8: `(index into ids, left−right ×2^14)`; -32768 = missing (fixed-width).
    pub dphase: Vec<(u32, i16)>,
    /// Tracks 9/10.
    pub rare_dphase: Vec<(u64, i16)>,
}

/// Parses tracks 3..=10 per rtype bits 5–7. No-op (clears `out`) when bits 5,6,7 are all zero.
#[allow(clippy::too_many_arguments)]
pub fn parse_dosage_tracks(
    cur: &mut Cursor,
    rtype: u8,
    n: u32,
    n_alleles: u32,
    variable_width: bool,
    cats: &Cats,
    validate: bool,
    out: &mut Dosages,
) -> Result<()> {
    todo!()
}

/// Total-ALT dosage of `s` on a 0..2 scale or `None` if missing, honoring hard-call
/// inference (§2.3.6). Sample-at-a-time helper for tests.
pub fn total_alt_dosage(d: &Dosages, cats: &Cats, s: u32) -> Option<f32> {
    todo!()
}
