//! Packed `ilen_prefix` rows (spec §5.6, decision 2; Wave C).
//!
//! Each row (one `(block, tile)` of the layout in [`super::layout`]) is
//! frame-of-reference packed: its values minus the row's minimum, at the
//! bit width of the row's range, LSB-first in whole u64 words appended to
//! `ilen_prefix.bin`. `ilen_prefix_dir.bin` has one 16-byte entry per row,
//! in the same block-major row order:
//!
//! | off | type | field                                               |
//! |-----|------|-----------------------------------------------------|
//! | 0   | u64  | byte offset of the row's words in `ilen_prefix.bin` |
//! | 8   | i32  | `base`, the row minimum                             |
//! | 12  | u8   | `width` (<= 32)                                     |
//! | 13  | [u8; 3] | zero                                             |
//!
//! Value `j` of a row is `base.wrapping_add(bits(j * width, width))`, O(1).
//! A row of equal values (the zero rows of blocks with no tile) has width 0
//! and no words. Both files are append-only; an entry's offset is the data
//! length when the row was written.

/// Bytes per directory entry.
pub const DIR_ENTRY: usize = 16;

/// Pack `vals` as one row: append its words to `data` (whose first byte is
/// at file offset `data_off`, 8-aligned) and return its directory entry.
pub fn pack_row(vals: &[i32], data_off: u64, data: &mut Vec<u8>) -> [u8; DIR_ENTRY] {
    debug_assert_eq!(data_off % 8, 0);
    let off = data_off + data.len() as u64;
    let base = vals.iter().copied().min().unwrap_or(0);
    let max = vals.iter().copied().max().unwrap_or(0);
    let span = max.wrapping_sub(base) as u32;
    let width = 32 - span.leading_zeros();
    if width > 0 {
        let n_bits = vals.len() * width as usize;
        let mut words = vec![0u64; n_bits.div_ceil(64)];
        for (j, &v) in vals.iter().enumerate() {
            let d = v.wrapping_sub(base) as u32 as u64;
            let bit = j * width as usize;
            let (w, o) = (bit >> 6, bit & 63);
            words[w] |= d << o;
            if o + width as usize > 64 {
                words[w + 1] |= d >> (64 - o);
            }
        }
        for w in words {
            data.extend_from_slice(&w.to_le_bytes());
        }
    }
    let mut e = [0u8; DIR_ENTRY];
    e[..8].copy_from_slice(&off.to_le_bytes());
    e[8..12].copy_from_slice(&base.to_le_bytes());
    e[12] = width as u8;
    e
}

/// Check entry `e` of a row of `n` values against a data file of
/// `data_len` bytes.
pub fn check_entry(e: &[u8], n: u32, data_len: u64) -> Result<(), String> {
    let off = u64::from_le_bytes(e[..8].try_into().unwrap());
    let width = e[12];
    if width > 32 || e[13..16] != [0; 3] {
        return Err(format!("bad width {width} or padding"));
    }
    let bytes = 8 * (n as u64 * width as u64).div_ceil(64);
    if off % 8 != 0 || off.checked_add(bytes).is_none_or(|end| end > data_len) {
        return Err(format!("row at {off} ({bytes} bytes) is outside the data"));
    }
    Ok(())
}

/// Value `j` of the row with (checked) entry `e` over `data`.
#[inline]
pub fn get(e: &[u8], data: &[u8], j: u32) -> i32 {
    let off = u64::from_le_bytes(e[..8].try_into().unwrap()) as usize;
    let base = i32::from_le_bytes(e[8..12].try_into().unwrap());
    let width = e[12] as usize;
    if width == 0 {
        return base;
    }
    let bit = j as usize * width;
    let at = off + (bit >> 6) * 8;
    let word = |i: usize| {
        data.get(i..i + 8)
            .map_or(0, |s| u64::from_le_bytes(s.try_into().unwrap()))
    };
    let o = bit & 63;
    let mut v = word(at) >> o;
    if o + width > 64 {
        v |= word(at + 8) << (64 - o);
    }
    base.wrapping_add((v & ((1u64 << width) - 1)) as u32 as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn rows_roundtrip(rows in proptest::collection::vec(
            prop_oneof![
                proptest::collection::vec(-50i32..50, 0..70),
                proptest::collection::vec(any::<i32>(), 0..70),
                proptest::collection::vec(Just(7i32), 0..5),
            ], 1..6), lead in 0u64..4) {
            let lead = lead * 8;
            let mut data = Vec::new();
            let mut dir = Vec::new();
            for r in &rows {
                dir.push(pack_row(r, lead, &mut data));
            }
            let mut file = vec![0xEEu8; lead as usize];
            file.extend_from_slice(&data);
            for (r, e) in rows.iter().zip(&dir) {
                check_entry(e, r.len() as u32, file.len() as u64).unwrap();
                for (j, &v) in r.iter().enumerate() {
                    prop_assert_eq!(get(e, &file, j as u32), v);
                }
            }
        }
    }

    #[test]
    fn constant_row_has_no_words_and_bad_entries_fail() {
        let mut data = Vec::new();
        let e = pack_row(&[0; 100], 0, &mut data);
        assert!(data.is_empty());
        assert_eq!(e[12], 0);
        assert_eq!(get(&e, &data, 99), 0);
        let e = pack_row(&[1, 2, 3], 0, &mut data);
        assert!(check_entry(&e, 3, data.len() as u64).is_ok());
        assert!(check_entry(&e, 3, data.len() as u64 - 1).is_err());
        assert!(check_entry(&e, 1000, data.len() as u64).is_err());
        let mut bad = e;
        bad[12] = 33;
        assert!(check_entry(&bad, 3, 1 << 20).is_err());
        let mut bad = e;
        bad[0] = 3;
        assert!(check_entry(&bad, 3, 1 << 20).is_err());
    }
}
