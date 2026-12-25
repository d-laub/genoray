//! Direct, hap-major `SparseVar3.from_svar2` path: gather var_key calls per
//! block, resolve the cohort-wide state per band, encode each (block, tile)
//! and write. See
//! `docs/superpowers/specs/2026-12-25-svar3-from-svar2-biobank-design.md`.

pub(crate) mod assemble;
pub(crate) mod atoms;
pub(crate) mod columns;
pub(crate) mod types;
