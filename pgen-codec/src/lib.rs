//! Clean-room decoder for the PLINK 2 PGEN format (see `PROVENANCE.md`).
//!
//! `deny` rather than `forbid`: the reader needs a scoped `allow` for `mmap`, and a
//! measured SIMD module may opt out later.
#![deny(unsafe_code)]

pub mod bits;
pub mod cats;
pub mod difflist;
pub mod dosage;
pub mod error;
pub mod genovec;
pub mod header;
pub mod main_track;
pub mod multiallelic;
pub mod phase;
pub mod reader;
#[cfg(feature = "testenc")]
pub mod testenc;

pub use error::{PgenError, Result};
