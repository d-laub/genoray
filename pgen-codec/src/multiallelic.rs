//! Multiallelic hard-call patch sets (spec 2.3.4).
use crate::{
    PgenError, Result,
    bits::{Cursor, check_zero_tail, get_bits},
    cats::Cats,
    difflist::{Difflist, parse_difflist},
};

#[derive(Default)]
pub struct Patches {
    /// `(sample, k)`: REF/ALTk, k ≥ 2; ascending sample.
    pub het: Vec<(u32, u32)>,
    /// `(sample, a, b)`: ALTa/ALTb, 1 ≤ a ≤ b, not (1,1); ascending sample.
    pub hom: Vec<(u32, u32, u32)>,
    // Reusable scratch buffers.
    members: Vec<u32>,
    listed: Vec<u32>,
    dl: Difflist,
}

fn invalid(detail: impl Into<String>) -> PgenError {
    PgenError::Invalid {
        what: "multiallelic patch set",
        detail: detail.into(),
    }
}

/// Width in bits of one category-1 value, by number of ALT alleles (≥ 2).
fn cat1_width(n_alt: u32) -> u8 {
    match n_alt {
        0..=2 => 0,
        3 => 1,
        4..=5 => 2,
        6..=17 => 4,
        18..=257 => 8,
        258..=65537 => 16,
        _ => 24,
    }
}

/// Width in bits of one category-2 pair element, by number of ALT alleles (≥ 3).
fn cat2_width(n_alt: u32) -> u8 {
    match n_alt {
        0..=4 => 2,
        5..=16 => 4,
        17..=256 => 8,
        257..=65536 => 16,
        _ => 24,
    }
}

/// Reads the sample list of one patch set (`fmt` 0 = bitarray, 1 = difflist) into `listed`.
/// `members` are the samples of the relevant category, ascending.
fn read_listed(
    cur: &mut Cursor,
    fmt: u8,
    cat: u8,
    cats: &Cats,
    members: &[u32],
    dl: &mut Difflist,
    listed: &mut Vec<u32>,
) -> Result<()> {
    listed.clear();
    if fmt == 0 {
        let j = members.len();
        if j == 0 {
            return Err(invalid(format!("format 0 with no category {cat} samples")));
        }
        let bits = cur.take(j.div_ceil(8), "patch bitarray")?;
        check_zero_tail(bits, j, 1, "patch bitarray")?;
        for (byte_i, &b) in bits.iter().enumerate() {
            let mut b = b;
            while b != 0 {
                let t = b.trailing_zeros() as usize;
                b &= b - 1;
                listed.push(members[byte_i * 8 + t]);
            }
        }
    } else {
        parse_difflist(cur, cats.n(), false, dl)?;
        for &s in &dl.ids {
            if cats.get(s) != cat {
                return Err(invalid(format!(
                    "sample {s} listed but not in category {cat}"
                )));
            }
        }
        listed.extend_from_slice(&dl.ids);
    }
    if listed.is_empty() {
        return Err(invalid(format!("category {cat} patch set has K = 0")));
    }
    Ok(())
}

fn check_fmt(fmt: u8) -> Result<()> {
    match fmt {
        0 | 1 | 15 => Ok(()),
        _ => Err(PgenError::Unsupported {
            what: "multiallelic patch set format",
            detail: format!("reserved format {fmt}"),
        }),
    }
}

/// Track #1 (§2.3.4). `n_alleles` = A (REF + ALTs), ≥ 3.
pub fn parse_patches(
    cur: &mut Cursor,
    cats: &Cats,
    n_alleles: u32,
    out: &mut Patches,
) -> Result<()> {
    out.het.clear();
    out.hom.clear();
    if n_alleles < 3 {
        return Err(invalid(format!("{n_alleles} alleles; need at least 3")));
    }
    let n_alt = n_alleles - 1;
    let head = cur.u8("patch set header")?;
    if head == 0xff {
        return Err(invalid("both patch sets empty (first byte 0xff)"));
    }
    let (f1, f2) = (head & 0x0f, head >> 4);
    check_fmt(f1)?;
    check_fmt(f2)?;
    let Patches {
        het,
        hom,
        members,
        listed,
        dl,
    } = out;

    if f1 != 15 {
        cats.samples_in(1, members);
        read_listed(cur, f1, 1, cats, members, dl, listed)?;
        let w = cat1_width(n_alt);
        let k = listed.len();
        let vals = cur.take((k * usize::from(w)).div_ceil(8), "cat1 patch values")?;
        if w > 0 {
            check_zero_tail(vals, k, w, "cat1 patch values")?;
        }
        for (i, &s) in listed.iter().enumerate() {
            let v = if w == 0 { 0 } else { get_bits(vals, i, w) };
            let allele = v + 2;
            if allele > u64::from(n_alt) {
                return Err(invalid(format!("allele index {allele} >= A={n_alleles}")));
            }
            het.push((s, allele as u32));
        }
    }

    if f2 != 15 {
        cats.samples_in(2, members);
        read_listed(cur, f2, 2, cats, members, dl, listed)?;
        let k = listed.len();
        if n_alt == 2 {
            let bits = cur.take(k.div_ceil(8), "cat2 patch flags")?;
            check_zero_tail(bits, k, 1, "cat2 patch flags")?;
            for (i, &s) in listed.iter().enumerate() {
                hom.push(if get_bits(bits, i, 1) == 1 {
                    (s, 2, 2)
                } else {
                    (s, 1, 2)
                });
            }
        } else {
            let w = cat2_width(n_alt);
            let n_vals = k
                .checked_mul(2)
                .ok_or_else(|| invalid("patch set too large"))?;
            let vals = cur.take((n_vals * usize::from(w)).div_ceil(8), "cat2 patch values")?;
            check_zero_tail(vals, n_vals, w, "cat2 patch values")?;
            for (i, &s) in listed.iter().enumerate() {
                let lo = get_bits(vals, 2 * i, w) + 1;
                let hi = get_bits(vals, 2 * i + 1, w) + 1;
                if lo > hi {
                    return Err(invalid(format!("pair ({lo},{hi}) not ordered")));
                }
                if hi > u64::from(n_alt) {
                    return Err(invalid(format!("allele index {hi} >= A={n_alleles}")));
                }
                if hi == 1 {
                    return Err(invalid("pair (1,1) is the implicit homozygous-ALT1"));
                }
                hom.push((s, lo as u32, hi as u32));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cats::SparseCats;

    fn varint(mut x: u64, out: &mut Vec<u8>) {
        while x >= 0x80 {
            out.push((x as u8 & 0x7f) | 0x80);
            x >>= 7;
        }
        out.push(x as u8);
    }

    /// Single-group difflist (≤ 64 ids), N small (1-byte first id).
    fn difflist(ids: &[u32]) -> Vec<u8> {
        let mut o = vec![];
        varint(ids.len() as u64, &mut o);
        o.push(ids[0] as u8);
        for p in ids.windows(2) {
            varint(u64::from(p[1] - p[0]), &mut o);
        }
        o
    }

    /// n=64: samples 0..10 het(cat1), 10..20 hom-alt(cat2), rest ref.
    fn cats() -> Cats {
        Cats::Sparse(
            SparseCats::new(
                64,
                0,
                (0..20).collect(),
                (0..20).map(|i| if i < 10 { 1 } else { 2 }).collect(),
            )
            .unwrap(),
        )
    }

    fn run(bytes: &[u8], a: u32) -> Result<(Patches, usize)> {
        let mut cur = Cursor::new(bytes);
        let mut p = Patches::default();
        parse_patches(&mut cur, &cats(), a, &mut p)?;
        Ok((p, cur.remaining()))
    }

    #[test]
    fn cat1_zero_width_a3() {
        // fmt1=0, fmt2=15. bitarray 10 bits: j=1,3,9 set.
        let bits: u16 = 1 << 1 | 1 << 3 | 1 << 9;
        let mut b = vec![0xf0, bits as u8, (bits >> 8) as u8];
        let (p, rem) = run(&b, 3).unwrap();
        assert_eq!(p.het, [(1, 2), (3, 2), (9, 2)]);
        assert!(p.hom.is_empty());
        assert_eq!(rem, 0);
        // Padding bit set → Invalid.
        b[2] |= 0x80;
        assert!(matches!(run(&b, 3), Err(PgenError::Invalid { .. })));
    }

    #[test]
    fn cat1_one_bit_a4() {
        let mut b = vec![0xf0, 0b0000_0101, 0];
        b.push(0b10); // K=2: ALT2 then ALT3
        let (p, rem) = run(&b, 4).unwrap();
        assert_eq!(p.het, [(0, 2), (2, 3)]);
        assert_eq!(rem, 0);
        let mut b = vec![0xf0, 0b0000_0001, 0, 0b1];
        assert!(run(&b, 4).is_ok());
        // width-2 for A=5 (4 ALTs): value 3 → ALT5 ≥ A.
        b = vec![0xf0, 0b0000_0001, 0, 0b11];
        assert!(matches!(run(&b, 5), Err(PgenError::Invalid { .. })));
        assert_eq!(run(&b, 6).unwrap().0.het, [(0, 5)]);
    }

    #[test]
    fn cat2_two_alts() {
        // fmt1=15, fmt2=0. cat2 samples are 10..20; set j=0,2,5; flags 0b010 → j=2 hom ALT2.
        let b = vec![0x0f, 0b0010_0101, 0, 0b010];
        let (p, rem) = run(&b, 3).unwrap();
        assert_eq!(p.hom, [(10, 1, 2), (12, 2, 2), (15, 1, 2)]);
        assert_eq!(rem, 0);
    }

    #[test]
    fn cat2_spec_example_alt1_alt3() {
        // A=4 (3 ALTs): width 2; ALT1-ALT3 = 4-bit value 8; ALT2/ALT2 = 0b0101 = 5.
        let b = vec![0x0f, 0b11, 0, 0x58];
        let (p, _) = run(&b, 4).unwrap();
        assert_eq!(p.hom, [(10, 1, 3), (11, 2, 2)]);
        // (1,1) pair → Invalid; unordered pair → Invalid; allele ≥ A → Invalid.
        for v in [0x00u8, 0x01, 0x0c] {
            let b = vec![0x0f, 0b1, 0, v];
            assert!(
                matches!(run(&b, 4), Err(PgenError::Invalid { .. })),
                "{v:#x}"
            );
        }
        let b = vec![0x0f, 0b1, 0, 0xc | 0x3]; // lo=3 (ALT4) ≥ A
        assert!(run(&b, 4).is_err());
    }

    #[test]
    fn format1_difflists_and_both_cats() {
        let mut b = vec![0x11];
        b.extend(difflist(&[2, 7]));
        b.push(0b10); // A=4 1-bit: ALT2, ALT3
        b.extend(difflist(&[11, 13]));
        b.push(0x58);
        let (p, rem) = run(&b, 4).unwrap();
        assert_eq!(p.het, [(2, 2), (7, 3)]);
        assert_eq!(p.hom, [(11, 1, 3), (13, 2, 2)]);
        assert_eq!(rem, 0);
    }

    #[test]
    fn reserved_and_empty_and_membership() {
        assert!(matches!(run(&[0xff], 3), Err(PgenError::Invalid { .. })));
        assert!(matches!(
            run(&[0x2f], 3),
            Err(PgenError::Unsupported { .. })
        ));
        assert!(matches!(
            run(&[0xe0, 0], 3),
            Err(PgenError::Unsupported { .. })
        ));
        // Difflist sample not in category 1 (sample 30 is ref).
        let mut b = vec![0xf1];
        b.extend(difflist(&[30]));
        assert!(matches!(run(&b, 3), Err(PgenError::Invalid { .. })));
        // Truncated.
        assert!(matches!(
            run(&[0xf0, 0x01], 3),
            Err(PgenError::Truncated { .. })
        ));
        // A < 3.
        assert!(run(&[0xf0, 1, 0], 2).is_err());
    }

    #[test]
    fn get_bits_widths_are_closed_patch() {
        // Boundaries of every match arm, plus the extremes.
        let mut alts: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 6, 16, 17, 18, 256, 257, 258, 65536, 65537];
        alts.extend([65538, 1 << 24, u32::MAX]);
        for a in alts {
            let w1 = cat1_width(a);
            assert!(w1 == 0 || matches!(w1, 1 | 2 | 4 | 8 | 16 | 24), "cat1 {a}");
            let w2 = cat2_width(a);
            assert!(matches!(w2, 2 | 4 | 8 | 16 | 24), "cat2 {a}");
        }
    }
}
