//! Main data track + LD compression (Task 3). Stub: signatures only.
#![allow(dead_code, unused_variables, clippy::ptr_arg)]

use crate::{Result, bits::Cursor, cats::Cats, header::StorageMode};

/// Last non-LD record's categories, or empty.
#[derive(Default)]
pub struct LdRef {
    _placeholder: (),
}

impl LdRef {
    pub fn clear(&mut self) {
        todo!()
    }
}

/// Decodes the main track starting at `cur` (record start). Leaves `cur` at the first aux track.
/// Non-LD records update `ld`. Types 2/3 with an empty `ld` → Invalid.
pub fn decode_main(
    cur: &mut Cursor,
    rtype: u8,
    mode: StorageMode,
    n: u32,
    ld: &mut LdRef,
    out: &mut Cats,
) -> Result<()> {
    todo!()
}
