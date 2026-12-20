//! Malformed-input regressions for the #261 hardening pass.
use pgen_codec::{
    bits::Cursor,
    cats::{Cats, SparseCats},
    difflist::parse_deltalist64,
    header::{PgenHeader, RecordInfo},
};

fn varint(mut x: u64, out: &mut Vec<u8>) {
    while x >= 0x80 {
        out.push((x as u8 & 0x7f) | 0x80);
        x >>= 7;
    }
    out.push(x as u8);
}

/// A variable-width (mode 0x10) file with `m` variants, N = 1, fused 1-bit entries
/// (format 8: bit 0 → record 5 of length 0, bit 1 → record 0 of length W = 1). All entries 0
/// except entry 0, which is 1 when `bad_first` — claiming a 1-byte record the file lacks.
fn fused_file(m: u32, bad_first: bool) -> Vec<u8> {
    let n_blocks = (u64::from(m).div_ceil(1 << 16)) as usize;
    let body = (m as usize).div_ceil(8);
    let rec_start = 12 + 8 * n_blocks + body;
    let mut f = vec![0x6c, 0x1b, 0x10];
    f.extend(m.to_le_bytes());
    f.extend(1u32.to_le_bytes());
    f.push(8);
    for _ in 0..n_blocks {
        f.extend((rec_start as u64).to_le_bytes());
    }
    let mut types = vec![0u8; body];
    if bad_first {
        types[0] = 1;
    }
    f.extend(types);
    assert_eq!(f.len(), rec_start);
    f
}

#[test]
fn records_allocation_is_bounded_by_validated_blocks() {
    let f = fused_file(1 << 27, true);
    let h = PgenHeader::parse(&f, None, 1).unwrap();
    let mut out: Vec<RecordInfo> = Vec::new();
    assert!(h.records(0, h.n_variants(), &mut out).is_err());
    // Block 0 fails validation, so nothing close to 2^27 entries (2 GiB) may be reserved.
    assert!(
        out.capacity() <= 1 << 16,
        "reserved {} entries up front",
        out.capacity()
    );
}

#[test]
fn deltalist_bound_zero() {
    let mut out = vec![];
    // Empty list: fine for any bound, including 0.
    parse_deltalist64(&mut Cursor::new(&[0x00]), 0, &mut out).unwrap();
    assert!(out.is_empty());
    // Any element is >= 0 = bound.
    let mut bytes = vec![1];
    bytes.push(0); // first index 0 in bytes_to_represent(0) = 1 byte
    assert!(parse_deltalist64(&mut Cursor::new(&bytes), 0, &mut out).is_err());
    let mut bytes = vec![];
    varint(2, &mut bytes);
    bytes.extend([0, 1]);
    assert!(parse_deltalist64(&mut Cursor::new(&bytes), 0, &mut out).is_err());
}

#[test]
fn sparse_cats_rejects_ids_at_or_past_n() {
    // Before #261 `Cats::Sparse { n: 4, ids: vec![1000], .. }` was constructible from outside
    // the crate and `to_genovec()` then panicked with an index out of bounds.
    assert!(SparseCats::new(4, 0, vec![1000], vec![1]).is_err());
    assert!(SparseCats::new(4, 0, vec![4], vec![1]).is_err());
    let ok = Cats::Sparse(SparseCats::new(4, 0, vec![3], vec![1]).unwrap());
    assert_eq!(ok.to_genovec().get(3), 1);
}
