//! Multiallelic hard-call patch sets (Task 4). Stub: signatures only.
#![allow(dead_code, unused_variables, clippy::ptr_arg)]

use crate::{Result, bits::Cursor, cats::Cats};

#[derive(Default)]
pub struct Patches {
    /// `(sample, k)`: REF/ALTk, k ≥ 2; ascending sample.
    pub het: Vec<(u32, u32)>,
    /// `(sample, a, b)`: ALTa/ALTb, 1 ≤ a ≤ b, not (1,1); ascending sample.
    pub hom: Vec<(u32, u32, u32)>,
}

/// Track #1 (§2.3.4). `n_alleles` = A (REF + ALTs), ≥ 3.
pub fn parse_patches(
    cur: &mut Cursor,
    cats: &Cats,
    n_alleles: u32,
    out: &mut Patches,
) -> Result<()> {
    todo!()
}
