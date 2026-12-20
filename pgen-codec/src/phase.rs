//! Hardcall phase track (Task 5). Stub: signatures only.
#![allow(dead_code, unused_variables, clippy::ptr_arg)]

use crate::{Result, bits::Cursor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HetPhase {
    Unphased,
    Unswapped,
    Swapped,
}

/// n_het, present bits (empty ⇒ all phased), swapped bits over phased hets.
#[derive(Default)]
pub struct Phase {
    _placeholder: (),
}

impl Phase {
    pub fn n_het(&self) -> u32 {
        todo!()
    }
    /// `j`-th het in ascending sample order; O(1) amortized when iterated in order.
    pub fn het(&self, j: u32) -> HetPhase {
        todo!()
    }
    pub fn iter(&self) -> impl Iterator<Item = HetPhase> + '_ {
        std::iter::empty::<HetPhase>()
    }
}

/// Track #2 (§2.3.5). `n_het` = H > 0 (which calls count as "heterozygous" is fixed by the reader, Task 9).
pub fn parse_phase(cur: &mut Cursor, n_het: u32, out: &mut Phase) -> Result<()> {
    todo!()
}
