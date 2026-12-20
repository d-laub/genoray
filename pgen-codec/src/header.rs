//! PGEN header and record index (Task 2). Stub: signatures only.
#![allow(dead_code, unused_variables, clippy::ptr_arg)]

use crate::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageMode {
    Bed,               // 0x01
    Fixed,             // 0x02
    FixedDosage,       // 0x03
    FixedPhasedDosage, // 0x04
    Var,               // 0x10
    VarExt,            // 0x11
    ExtIndex,          // 0x20
    ExtIndexExt,       // 0x21
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordInfo {
    pub rtype: u8,
    pub offset: u64,
    pub len: u32,
}

pub struct PgenHeader {
    _placeholder: (),
}

impl PgenHeader {
    /// `pgen` = whole file (mmap). `index` = external index file bytes (required for 0x20/0x21, else must be None).
    /// `n_samples` from .psam; must equal the header's N where stored; required for mode 0x01.
    pub fn parse(pgen: &[u8], index: Option<&[u8]>, n_samples: u32) -> Result<Self> {
        todo!()
    }
    pub fn mode(&self) -> StorageMode {
        todo!()
    }
    pub fn n_variants(&self) -> u32 {
        todo!()
    }
    pub fn n_samples(&self) -> u32 {
        todo!()
    }
    pub fn is_variable_width(&self) -> bool {
        todo!()
    }
    /// Touches only blocks overlapping `[lo, hi)`.
    pub fn records(&self, lo: u32, hi: u32, out: &mut Vec<RecordInfo>) -> Result<()> {
        todo!()
    }
    /// `false` = not stored (`out` untouched).
    pub fn allele_counts(&self, lo: u32, hi: u32, out: &mut Vec<u32>) -> Result<bool> {
        todo!()
    }
    /// `None` = not stored in PGEN.
    pub fn provisional_ref(&self, v: u32) -> Result<Option<bool>> {
        todo!()
    }
    /// Greatest `u <= v` whose main-track type (`rtype & 7`) is not in {2, 3}.
    pub fn ld_anchor(&self, v: u32) -> Result<u32> {
        todo!()
    }
    pub fn record_bytes(&self, lo: u32, hi: u32) -> Result<u64> {
        todo!()
    }
}
