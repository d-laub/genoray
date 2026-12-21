//! Difflists (spec 2.3.1) and 64-bit deltalists (2.3.2).
use crate::{
    PgenError, Result,
    bits::{Cursor, bytes_to_represent, check_zero_tail},
};

/// Increasing sample ids and, when requested, their 2-bit categories.
#[derive(Default)]
pub struct Difflist {
    pub ids: Vec<u32>,
    /// Empty when parsed with `with_cats == false`.
    pub cats: Vec<u8>,
}

fn le(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .rev()
        .fold(0u64, |a, &b| (a << 8) | u64::from(b))
}

fn invalid(what: &'static str, detail: impl Into<String>) -> PgenError {
    PgenError::Invalid {
        what,
        detail: detail.into(),
    }
}

/// Parses a difflist for `n_samples` samples, replacing the contents of `out`.
pub fn parse_difflist(
    cur: &mut Cursor,
    n_samples: u32,
    with_cats: bool,
    out: &mut Difflist,
) -> Result<()> {
    out.ids.clear();
    out.cats.clear();
    let l = cur.varint("difflist length")?;
    if l == 0 {
        return Ok(());
    }
    if l > u64::from(n_samples / 8) {
        return Err(invalid(
            "difflist",
            format!("length {l} exceeds N/8 for N={n_samples}"),
        ));
    }
    let l = l as usize;
    let g = l.div_ceil(64);
    let w = bytes_to_represent(u64::from(n_samples));
    // Fixed-size components first: they bound the allocations below by the input size.
    let firsts = cur.take(g * w, "difflist group starts")?;
    let sizes = cur.take(g - 1, "difflist group sizes")?;
    let packed = if with_cats {
        let p = cur.take(l.div_ceil(4), "difflist categories")?;
        check_zero_tail(p, l, 2, "difflist categories")?;
        Some(p)
    } else {
        None
    };
    out.ids.reserve(l.min(cur.remaining() + g));
    let n = u64::from(n_samples);
    // Work on a local copy of the cursor: the hot loop then keeps position and buffer in
    // registers. Written back on success; any error poisons the caller's decoder anyway.
    let mut c = *cur;
    let mut prev = 0u64;
    for gi in 0..g {
        let first = le(&firsts[gi * w..(gi + 1) * w]);
        if gi > 0 && first <= prev {
            return Err(invalid("difflist", "sample ids not strictly increasing"));
        }
        if first >= n {
            return Err(invalid("difflist", format!("sample id {first} >= N={n}")));
        }
        let group_start = c.pos();
        let mut id = first;
        out.ids.push(id as u32);
        for _ in 1..(l - gi * 64).min(64) {
            let d = c.varint("difflist delta")?;
            id = id
                .checked_add(d)
                .ok_or_else(|| invalid("difflist", "id overflow"))?;
            if d == 0 {
                return Err(invalid("difflist", "sample ids not strictly increasing"));
            }
            if id >= n {
                return Err(invalid("difflist", format!("sample id {id} >= N={n}")));
            }
            out.ids.push(id as u32);
        }
        if gi + 1 < g {
            check_group(c.pos() - group_start, sizes[gi])?;
        }
        prev = id;
    }
    *cur = c;
    if let Some(p) = packed {
        out.cats.extend(
            p.iter()
                .flat_map(|&b| [b & 3, (b >> 2) & 3, (b >> 4) & 3, b >> 6])
                .take(l),
        );
    }
    Ok(())
}

fn check_group(actual: usize, stored_minus_63: u8) -> Result<()> {
    if actual != usize::from(stored_minus_63) + 63 {
        return Err(invalid(
            "difflist",
            format!(
                "group has {actual} varint bytes, header says {}",
                usize::from(stored_minus_63) + 63
            ),
        ));
    }
    Ok(())
}

/// Parses a 64-bit deltalist of strictly increasing indexes `< bound`, replacing `out`.
pub fn parse_deltalist64(cur: &mut Cursor, bound: u64, out: &mut Vec<u64>) -> Result<()> {
    out.clear();
    let l = cur.varint("deltalist length")?;
    if l == 0 {
        return Ok(());
    }
    if l >= 1 << 31 {
        return Err(invalid("deltalist", format!("length {l} >= 2^31")));
    }
    let l = l as usize;
    let g = l.div_ceil(64);
    let w = bytes_to_represent(bound);
    let firsts = cur.take(g * w, "deltalist group starts")?;
    let sizes = cur.take(2 * (g - 1), "deltalist group sizes")?;
    out.reserve(l.min(cur.remaining() + g));
    let mut group_start = cur.pos();
    let mut prev = 0u64;
    for k in 0..l {
        let idx = if k % 64 == 0 {
            if k > 0 {
                let want = usize::from(u16::from_le_bytes([
                    sizes[2 * (k / 64 - 1)],
                    sizes[2 * (k / 64 - 1) + 1],
                ]));
                if cur.pos() - group_start != want {
                    return Err(invalid("deltalist", "group byte size mismatch"));
                }
            }
            group_start = cur.pos();
            le(&firsts[(k / 64) * w..(k / 64 + 1) * w])
        } else {
            let d = cur.varint("deltalist delta")?;
            if d == 0 {
                return Err(invalid("deltalist", "zero delta"));
            }
            prev.checked_add(d)
                .ok_or_else(|| invalid("deltalist", "index overflow"))?
        };
        if idx >= bound {
            return Err(invalid(
                "deltalist",
                format!("index {idx} >= bound {bound}"),
            ));
        }
        if k > 0 && idx <= prev {
            return Err(invalid("deltalist", "indexes not strictly increasing"));
        }
        prev = idx;
        out.push(idx);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::Cursor;

    fn varint(mut x: u64, out: &mut Vec<u8>) {
        while x >= 0x80 {
            out.push((x as u8 & 0x7f) | 0x80);
            x >>= 7;
        }
        out.push(x as u8);
    }

    /// Reference encoder following spec 2.3.1.
    fn enc(n: u32, ids: &[u32], cats: Option<&[u8]>) -> Vec<u8> {
        let mut out = vec![];
        varint(ids.len() as u64, &mut out);
        if ids.is_empty() {
            return out;
        }
        let w = bytes_to_represent(n as u64);
        let groups: Vec<&[u32]> = ids.chunks(64).collect();
        for g in &groups {
            out.extend_from_slice(&g[0].to_le_bytes()[..w]);
        }
        let bodies: Vec<Vec<u8>> = groups
            .iter()
            .map(|g| {
                let mut b = vec![];
                for p in g.windows(2) {
                    varint((p[1] - p[0]) as u64, &mut b);
                }
                b
            })
            .collect();
        for b in &bodies[..bodies.len() - 1] {
            out.push((b.len() - 63) as u8);
        }
        if let Some(cats) = cats {
            let mut packed = vec![0u8; cats.len().div_ceil(4)];
            for (i, &c) in cats.iter().enumerate() {
                packed[i / 4] |= c << (2 * (i % 4));
            }
            out.extend(packed);
        }
        for b in bodies {
            out.extend(b);
        }
        out
    }

    #[test]
    fn spec_worked_example() {
        let n = 488377;
        let ids: Vec<u32> = (1..=79).map(|k| k * 5000).collect();
        let cats: Vec<u8> = (0..79).map(|i| (i % 3 + 1) as u8).collect();
        let bytes = enc(n, &ids, Some(&cats));
        // Spot-check against the prose of the spec.
        assert_eq!(
            &bytes[..8],
            &[0x4f, 0x88, 0x13, 0x00, 0x88, 0xf5, 0x04, 0x3f]
        );
        assert_eq!(&bytes[8 + 20..8 + 20 + 4], &[0x88, 0x27, 0x88, 0x27]);
        assert_eq!(bytes.len(), 8 + 20 + 154);
        let mut cur = Cursor::new(&bytes);
        let mut out = Difflist::default();
        parse_difflist(&mut cur, n, true, &mut out).unwrap();
        assert_eq!(out.ids, ids);
        assert_eq!(out.cats, cats);
        assert_eq!(cur.remaining(), 0);
        // Without cats the category block is absent.
        let bytes = enc(n, &ids, None);
        let mut cur = Cursor::new(&bytes);
        parse_difflist(&mut cur, n, false, &mut out).unwrap();
        assert_eq!(out.ids, ids);
        assert!(out.cats.is_empty());
    }

    #[test]
    fn empty_and_small_n() {
        let mut out = Difflist {
            ids: vec![1],
            cats: vec![1],
        };
        let mut cur = Cursor::new(&[0]);
        parse_difflist(&mut cur, 3, true, &mut out).unwrap();
        assert!(out.ids.is_empty() && out.cats.is_empty());
        // N < 8 → L must be 0.
        let mut cur = Cursor::new(&[1, 0, 0]);
        assert!(matches!(
            parse_difflist(&mut cur, 7, true, &mut out),
            Err(PgenError::Invalid { .. })
        ));
        // L = floor(N/8) is the max.
        let bytes = enc(16, &[3, 9], Some(&[1, 2]));
        let mut cur = Cursor::new(&bytes);
        parse_difflist(&mut cur, 16, true, &mut out).unwrap();
        let bytes = enc(16, &[3, 9, 10], Some(&[1, 2, 1]));
        let mut cur = Cursor::new(&bytes);
        assert!(matches!(
            parse_difflist(&mut cur, 16, true, &mut out),
            Err(PgenError::Invalid { .. })
        ));
    }

    #[test]
    fn rejects_bad_ids() {
        let mut out = Difflist::default();
        // ids not < N
        let bytes = enc(100, &[5, 100], None);
        assert!(parse_difflist(&mut Cursor::new(&bytes), 100, false, &mut out).is_err());
        // zero delta (not strictly increasing)
        let bytes = enc(100, &[5, 5], None);
        assert!(matches!(
            parse_difflist(&mut Cursor::new(&bytes), 100, false, &mut out),
            Err(PgenError::Invalid { .. })
        ));
        // Truncated everywhere.
        let ids: Vec<u32> = (1..=79).map(|k| k * 5000).collect();
        let bytes = enc(488377, &ids, Some(&[1; 79]));
        for cut in 0..bytes.len() {
            assert!(
                parse_difflist(&mut Cursor::new(&bytes[..cut]), 488377, true, &mut out).is_err(),
                "cut {cut}"
            );
        }
    }

    #[test]
    fn rejects_wrong_group_size_and_tail_bits() {
        let ids: Vec<u32> = (1..=70).map(|k| k * 10).collect();
        let mut bytes = enc(1000, &ids, None);
        let mut out = Difflist::default();
        parse_difflist(&mut Cursor::new(&bytes), 1000, false, &mut out).unwrap();
        // 70 ids, N=1000 → width 2: varint, 2 firsts (4 bytes), 1 size byte.
        let size_pos = 1 + 4;
        bytes[size_pos] += 1;
        assert!(matches!(
            parse_difflist(&mut Cursor::new(&bytes), 1000, false, &mut out),
            Err(PgenError::Invalid { .. })
        ));
        // Category tail bits: L=3 uses 6 bits of a byte.
        let mut bytes = enc(100, &[1, 2, 3], Some(&[1, 2, 3]));
        parse_difflist(&mut Cursor::new(&bytes), 100, true, &mut out).unwrap();
        let cat_pos = 1 + 1;
        bytes[cat_pos] |= 0b0100_0000;
        assert!(matches!(
            parse_difflist(&mut Cursor::new(&bytes), 100, true, &mut out),
            Err(PgenError::Invalid { .. })
        ));
    }

    #[test]
    fn deltalist_spec_example() {
        let mut out = vec![];
        let mut cur = Cursor::new(&[0x02, 0x0a, 0x00, 0x05]);
        parse_deltalist64(&mut cur, 2000, &mut out).unwrap();
        assert_eq!(out, [10, 15]);
        assert_eq!(cur.remaining(), 0);
        // index ≥ bound
        let mut cur = Cursor::new(&[0x02, 0x0a, 0x00, 0x05]);
        assert!(parse_deltalist64(&mut cur, 15, &mut out).is_err());
        // zero delta
        let mut cur = Cursor::new(&[0x02, 0x0a, 0x00, 0x00]);
        assert!(matches!(
            parse_deltalist64(&mut cur, 2000, &mut out),
            Err(PgenError::Invalid { .. })
        ));
        // empty
        let mut cur = Cursor::new(&[0x00]);
        parse_deltalist64(&mut cur, 2000, &mut out).unwrap();
        assert!(out.is_empty());
        // L ≥ 2^31
        let mut cur = Cursor::new(&[0x80, 0x80, 0x80, 0x80, 0x08]);
        assert!(matches!(
            parse_deltalist64(&mut cur, 1 << 40, &mut out),
            Err(PgenError::Invalid { .. })
        ));
    }

    #[test]
    fn deltalist_multi_group_with_plain_uint16_sizes() {
        let idx: Vec<u64> = (0..130).map(|k| 1000 + k * 300).collect();
        let bound = 1 << 20;
        let w = bytes_to_represent(bound);
        let mut bytes = vec![];
        varint(idx.len() as u64, &mut bytes);
        let groups: Vec<&[u64]> = idx.chunks(64).collect();
        for g in &groups {
            bytes.extend_from_slice(&g[0].to_le_bytes()[..w]);
        }
        let bodies: Vec<Vec<u8>> = groups
            .iter()
            .map(|g| {
                let mut b = vec![];
                for p in g.windows(2) {
                    varint(p[1] - p[0], &mut b);
                }
                b
            })
            .collect();
        for b in &bodies[..2] {
            bytes.extend_from_slice(&(b.len() as u16).to_le_bytes());
        }
        for b in &bodies {
            bytes.extend(b);
        }
        let mut out = vec![];
        let mut cur = Cursor::new(&bytes);
        parse_deltalist64(&mut cur, bound, &mut out).unwrap();
        assert_eq!(out, idx);
        assert_eq!(cur.remaining(), 0);
    }
}
