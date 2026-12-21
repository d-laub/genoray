//! Dosage tracks 3–10 (spec §2.3.6–2.3.9).

use crate::{
    PgenError, Result,
    bits::{Cursor, check_zero_tail},
    cats::Cats,
    difflist::{Difflist, parse_deltalist64, parse_difflist},
};

const MAX_DOSAGE: u16 = 1 << 15;
const MISSING_DOSAGE: u16 = u16::MAX;
const MISSING_PHASE: i16 = i16::MIN;
const MAX_PHASE: i32 = 1 << 14;
const MAX_PAIRS_PER_SAMPLE: usize = 255;

fn invalid(what: &'static str, detail: impl Into<String>) -> PgenError {
    PgenError::Invalid {
        what,
        detail: detail.into(),
    }
}

#[derive(Default)]
pub struct Dosages {
    /// Samples with a track-4 value, ascending (all N for fixed-width: bit5 clear, bit6 set).
    pub ids: Vec<u32>,
    /// Track 4, parallel to `ids`; 65535 = missing (fixed-width only).
    pub values: Vec<u16>,
    /// Tracks 5/6: `(s·2^b + a−2, dosage)`.
    pub rare: Vec<(u64, u16)>,
    /// Tracks 7/8: `(index into ids, left−right ×2^14)`; -32768 = missing (fixed-width).
    pub dphase: Vec<(u32, i16)>,
    /// Tracks 9/10.
    pub rare_dphase: Vec<(u64, i16)>,
    /// Reused deltalist scratch (tracks 5 and 9).
    keys5: Vec<u64>,
    keys9: Vec<u64>,
    /// Reused set-bit scratch (track 7 existence).
    bits: Vec<u32>,
}

/// `b = ceil(log2(A-2))` for `A >= 3` (0 when `A == 3`).
fn rare_bits(n_alleles: u32) -> u32 {
    32 - (n_alleles - 3).leading_zeros()
}

/// `BIT_POS[b][..b.count_ones()]` are the set-bit positions of byte `b`, ascending.
static BIT_POS: [[u8; 8]; 256] = {
    let mut t = [[0u8; 8]; 256];
    let mut b = 0;
    while b < 256 {
        let (mut k, mut j) = (0, 0);
        while j < 8 {
            if b >> j & 1 != 0 {
                t[b][k] = j as u8;
                k += 1;
            }
            j += 1;
        }
        b += 1;
    }
    t
};

/// Appends the indexes of the set bits of `packed` (little-endian bit order) to `out`.
/// Branch-free per byte: writes 8 candidate positions and advances by the popcount, so
/// the data-dependent trip counts of a `trailing_zeros` loop (mispredicted exits) vanish.
fn push_set_bits(packed: &[u8], out: &mut Vec<u32>) {
    let cnt: usize = packed.iter().map(|b| b.count_ones() as usize).sum();
    let start = out.len();
    out.resize(start + cnt + 8, 0);
    let mut k = start;
    for (bi, &byte) in packed.iter().enumerate() {
        let base = (bi * 8) as u32;
        let pos = &BIT_POS[usize::from(byte)];
        for (slot, &p) in out[k..k + 8].iter_mut().zip(pos) {
            *slot = base + u32::from(p);
        }
        k += byte.count_ones() as usize;
    }
    out.truncate(start + cnt);
}

fn i16_at(c: &[u8]) -> i16 {
    i16::from_le_bytes([c[0], c[1]])
}

/// Parses tracks 3..=10 per rtype bits 5–7. No-op (clears `out`) when bits 5,6,7 are all zero.
///
/// Fixed-width mode (bit 5 clear, bit 6 set): `ids` is `0..N` and `values` has one entry per
/// sample (65535 = missing); with bit 7 also set, `dphase` has one entry per sample
/// (`-32768` = missing) and indexes equal sample ids.
///
/// `validate` adds the hard-call consistency check for biallelic variants (§2.3.6) and the
/// sum/inequality rules of §2.3.7 (`Σ ua ≤ v`) and §2.3.9. The multiallelic hard-call
/// consistency sum (§2.3.7) needs per-allele hard-call copies, which `cats` cannot supply, so it
/// is not checked here (nor by the reader, which only derives the ALT1 dosage `v − Σ ua` from
/// the rare tracks and rejects `Σ ua > v`).
#[allow(clippy::too_many_arguments)]
pub fn parse_dosage_tracks(
    cur: &mut Cursor,
    rtype: u8,
    n: u32,
    n_alleles: u32,
    variable_width: bool,
    cats: &Cats,
    validate: bool,
    out: &mut Dosages,
) -> Result<()> {
    parse_dosage_tracks_impl(
        cur,
        rtype,
        n,
        n_alleles,
        variable_width,
        cats,
        validate,
        true,
        out,
    )
}

/// [`parse_dosage_tracks`] with full validation except the §2.3.6 hard-call consistency
/// check, which the caller must perform with [`check_hardcalls`] (the dense decoder folds it
/// into the pass that applies the stored dosages).
#[allow(clippy::too_many_arguments)]
pub fn parse_dosage_tracks_deferred(
    cur: &mut Cursor,
    rtype: u8,
    n: u32,
    n_alleles: u32,
    variable_width: bool,
    cats: &Cats,
    out: &mut Dosages,
) -> Result<()> {
    parse_dosage_tracks_impl(
        cur,
        rtype,
        n,
        n_alleles,
        variable_width,
        cats,
        true,
        false,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn parse_dosage_tracks_impl(
    cur: &mut Cursor,
    rtype: u8,
    n: u32,
    n_alleles: u32,
    variable_width: bool,
    cats: &Cats,
    validate: bool,
    hardcall: bool,
    out: &mut Dosages,
) -> Result<()> {
    out.ids.clear();
    out.values.clear();
    out.rare.clear();
    out.dphase.clear();
    out.rare_dphase.clear();
    let (bit5, bit6, bit7) = (rtype & 0x20 != 0, rtype & 0x40 != 0, rtype & 0x80 != 0);
    if !(bit5 || bit6 || bit7) {
        return Ok(());
    }
    if !(bit5 || bit6) {
        // SPEC-AMBIGUITY: bit 7 without dosages. §2.3.8 says D = 0 requires bit 7 clear, so
        // reject.
        return Err(invalid(
            "record type",
            "phased dosage bit set without dosages",
        ));
    }
    let fixed = !bit5 && bit6;

    // Tracks 3-4.
    if fixed {
        let raw = cur.take((n as usize).saturating_mul(2), "dosage values")?;
        out.ids.extend(0..n);
        out.values.extend(
            raw.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]])),
        );
    } else if !bit6 {
        let mut dl = Difflist {
            ids: std::mem::take(&mut out.ids),
            cats: Vec::new(),
        };
        let r = parse_difflist(cur, n, false, &mut dl);
        out.ids = dl.ids;
        r?;
        read_values(cur, out)?;
    } else {
        let nbytes = (n as usize).div_ceil(8);
        let packed = cur.take(nbytes, "dosage existence")?;
        check_zero_tail(packed, n as usize, 1, "dosage existence")?;
        let cnt: usize = packed.iter().map(|b| b.count_ones() as usize).sum();
        // Take the values first so `cnt` is bounded by the input before ids are materialised.
        let raw = cur.take(cnt.saturating_mul(2), "dosage values")?;
        push_set_bits(packed, &mut out.ids);
        out.values.extend(
            raw.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]])),
        );
    }
    let out_of_range = |&v: &u16| v > MAX_DOSAGE && !(fixed && v == MISSING_DOSAGE);
    // Branch-free scan first (vectorises); locate the offender only on failure.
    if out.values.iter().fold(false, |a, v| a | out_of_range(v))
        && let Some(i) = out.values.iter().position(out_of_range)
    {
        return Err(invalid(
            "dosage value",
            format!("sample {}: {} > 2^15", out.ids[i], out.values[i]),
        ));
    }

    // Tracks 5-6.
    let multi = variable_width && n_alleles > 2;
    let b = if multi { rare_bits(n_alleles) } else { 0 };
    let bound = u64::from(n) << b;
    if multi {
        parse_deltalist64(cur, bound, &mut out.keys5)?;
        check_rare_keys(&out.keys5, b, n_alleles, &out.ids, &out.values)?;
        let raw = cur.take(out.keys5.len().saturating_mul(2), "rare dosage values")?;
        out.rare.reserve(out.keys5.len());
        for (&k, c) in out.keys5.iter().zip(raw.chunks_exact(2)) {
            let v = u16::from_le_bytes([c[0], c[1]]);
            if !(1..=MAX_DOSAGE).contains(&v) {
                return Err(invalid(
                    "rare dosage",
                    format!("value {v} not in [1, 2^15]"),
                ));
            }
            out.rare.push((k, v));
        }
    }

    // Tracks 7-8.
    if bit7 {
        let bad_phase = |x: i16| !(fixed && x == MISSING_PHASE) && i32::from(x).abs() > MAX_PHASE;
        if fixed {
            let raw = cur.take((n as usize).saturating_mul(2), "dosage-phase values")?;
            let xs = raw.chunks_exact(2).map(i16_at);
            if xs.clone().fold(false, |a, x| a | bad_phase(x))
                && let Some(x) = xs.clone().find(|&x| bad_phase(x))
            {
                return Err(invalid("dosage-phase value", format!("|{x}| > 2^14")));
            }
            out.dphase.reserve(out.ids.len());
            out.dphase.extend((0..n).zip(xs));
        } else {
            let d = out.ids.len();
            let packed = cur.take(d.div_ceil(8), "dosage-phase existence")?;
            check_zero_tail(packed, d, 1, "dosage-phase existence")?;
            let cnt: usize = packed.iter().map(|b| b.count_ones() as usize).sum();
            if cnt == 0 {
                return Err(invalid(
                    "dosage-phase existence",
                    "no bit set (bit 7 of the record type must be clear)",
                ));
            }
            let raw = cur.take(cnt.saturating_mul(2), "dosage-phase values")?;
            out.dphase.reserve(cnt);
            out.bits.clear();
            push_set_bits(packed, &mut out.bits);
            for (&i, c) in out.bits.iter().zip(raw.chunks_exact(2)) {
                let x = i16_at(c);
                if bad_phase(x) {
                    return Err(invalid("dosage-phase value", format!("|{x}| > 2^14")));
                }
                out.dphase.push((i, x));
            }
        }

        // Tracks 9-10.
        if multi {
            parse_deltalist64(cur, bound, &mut out.keys9)?;
            let raw = cur.take(
                out.keys9.len().saturating_mul(2),
                "rare dosage-phase values",
            )?;
            out.rare_dphase.reserve(out.keys9.len());
            for (&k, c) in out.keys9.iter().zip(raw.chunks_exact(2)) {
                let x = i16_at(c);
                if out.rare.binary_search_by_key(&k, |&(k5, _)| k5).is_err() {
                    return Err(invalid("rare dosage-phase", "pair not in track 5"));
                }
                let s = (k >> b) as u32;
                let explicit = out
                    .ids
                    .binary_search(&s)
                    .ok()
                    .and_then(|i| {
                        out.dphase
                            .binary_search_by_key(&(i as u32), |&(j, _)| j)
                            .ok()
                    })
                    .is_some_and(|j| out.dphase[j].1 != MISSING_PHASE);
                if !explicit {
                    return Err(invalid(
                        "rare dosage-phase",
                        format!("sample {s} has no explicit dosage-phase value"),
                    ));
                }
                if x == 0 || i32::from(x).abs() > MAX_PHASE {
                    return Err(invalid("rare dosage-phase", format!("value {x} invalid")));
                }
                out.rare_dphase.push((k, x));
            }
        }
    }

    if validate {
        validate_all(out, cats, n_alleles, multi, b, fixed, hardcall)?;
    }
    Ok(())
}

fn read_values(cur: &mut Cursor, out: &mut Dosages) -> Result<()> {
    let raw = cur.take(out.ids.len().saturating_mul(2), "dosage values")?;
    out.values.extend(
        raw.chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]])),
    );
    Ok(())
}

/// Track 5 structural checks: allele index < A-2, ≤ 255 pairs per sample, samples have a
/// non-missing track-4 value.
fn check_rare_keys(
    keys: &[u64],
    b: u32,
    n_alleles: u32,
    ids: &[u32],
    values: &[u16],
) -> Result<()> {
    let mask = (1u64 << b) - 1;
    let mut run = (u64::MAX, 0usize);
    for &k in keys {
        if (k & mask) >= u64::from(n_alleles - 2) {
            return Err(invalid(
                "rare dosage index",
                format!("allele bits of {k} >= A-2"),
            ));
        }
        let s = k >> b;
        if run.0 == s {
            run.1 += 1;
            if run.1 > MAX_PAIRS_PER_SAMPLE {
                return Err(invalid(
                    "rare dosage index",
                    format!("sample {s} has > 255 pairs"),
                ));
            }
        } else {
            run = (s, 1);
            match ids.binary_search(&(s as u32)) {
                Ok(i) if values[i] != MISSING_DOSAGE => {}
                _ => {
                    return Err(invalid(
                        "rare dosage index",
                        format!("sample {s} has no non-missing dosage"),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn validate_all(
    out: &Dosages,
    cats: &Cats,
    n_alleles: u32,
    multi: bool,
    b: u32,
    fixed: bool,
    hardcall: bool,
) -> Result<()> {
    if hardcall {
        check_hardcalls(out, cats, n_alleles)?;
    }
    validate_rest(out, multi, b, fixed)
}

/// True when stored dosage `v` contradicts hard-call category `c` (§2.3.6).
#[inline(always)]
pub(crate) fn hardcall_bad(c: u8, v: u16, biallelic: bool) -> bool {
    // Non-short-circuit operators: branch-free, so callers can accumulate it in a hot loop.
    (c != 3)
        & ((v == MISSING_DOSAGE)
            | (biallelic & ((16384 * i32::from(c) - i32::from(v)).abs() > 8192)))
}

/// §2.3.6 hard-call consistency over every stored dosage. A missing dosage requires a
/// missing hard-call at any A; the |16384c − v| rule is biallelic only (see
/// `parse_dosage_tracks`).
pub fn check_hardcalls(out: &Dosages, cats: &Cats, n_alleles: u32) -> Result<()> {
    let biallelic = n_alleles <= 2;
    let mut walk = cats.ascending();
    let any_bad = out
        .ids
        .iter()
        .zip(&out.values)
        .any(|(&s, &v)| hardcall_bad(walk.get(s), v, biallelic));
    let mut walk = cats.ascending();
    for (&s, &v) in out
        .ids
        .iter()
        .zip(&out.values)
        .take(if any_bad { usize::MAX } else { 0 })
    {
        let c = walk.get(s);
        if v == MISSING_DOSAGE {
            if c != 3 {
                return Err(invalid(
                    "dosage",
                    format!("sample {s}: missing dosage with non-missing hard-call"),
                ));
            }
        } else if n_alleles <= 2 && c != 3 && (16384 * i32::from(c) - i32::from(v)).abs() > 8192 {
            return Err(invalid(
                "dosage",
                format!("sample {s}: dosage {v} inconsistent with hard-call {c}"),
            ));
        }
    }
    Ok(())
}

fn validate_rest(out: &Dosages, multi: bool, b: u32, fixed: bool) -> Result<()> {
    if !multi {
        return Ok(());
    }
    // §2.3.7: Σ ua ≤ v per sample (rare is sorted by key, hence grouped by sample).
    let mut i = 0;
    while i < out.rare.len() {
        let s = (out.rare[i].0 >> b) as u32;
        let mut sum = 0u32;
        while i < out.rare.len() && (out.rare[i].0 >> b) as u32 == s {
            sum += u32::from(out.rare[i].1);
            i += 1;
        }
        let v = out
            .ids
            .binary_search(&s)
            .map(|j| out.values[j])
            .unwrap_or(0);
        if sum > u32::from(v) {
            return Err(invalid(
                "rare dosage",
                format!("sample {s}: Σ ua {sum} > v {v}"),
            ));
        }
    }
    // §2.3.9 inequalities per explicit dosage-phase entry. Without rare alleles the sums
    // are zero and the rule reduces to |δ| ≤ v: scan that branch-free and only run the
    // detailed loop (which produces the error) when it fails or rare alleles exist.
    if out.rare.is_empty()
        && !out.dphase.iter().fold(false, |a, &(idx, delta)| {
            let skip = fixed && delta == MISSING_PHASE;
            a | (!skip & (i32::from(delta).abs() > i32::from(out.values[idx as usize])))
        })
    {
        return Ok(());
    }
    let (mut pr, mut pd) = (0usize, 0usize);
    for &(idx, delta) in &out.dphase {
        if fixed && delta == MISSING_PHASE {
            continue;
        }
        let (s, v) = (out.ids[idx as usize], i64::from(out.values[idx as usize]));
        let delta = i64::from(delta);
        while pr < out.rare.len() && ((out.rare[pr].0 >> b) as u32) < s {
            pr += 1;
        }
        let (mut left, mut right) = (0i64, 0i64);
        while pr < out.rare.len() && (out.rare[pr].0 >> b) as u32 == s {
            let (k, u) = out.rare[pr];
            while pd < out.rare_dphase.len() && out.rare_dphase[pd].0 < k {
                pd += 1;
            }
            let da = match out.rare_dphase.get(pd) {
                Some(&(k9, x)) if k9 == k => i64::from(x),
                _ => 0,
            };
            let u = i64::from(u);
            if da.abs() > u {
                return Err(invalid(
                    "rare dosage-phase",
                    format!("sample {s}: |δa| > ua"),
                ));
            }
            left += u + da;
            right += u - da;
            pr += 1;
        }
        if left > v + delta || right > v - delta {
            return Err(invalid(
                "dosage-phase",
                format!("sample {s}: haplotype share of first ALT allele negative"),
            ));
        }
    }
    Ok(())
}

/// Total-ALT dosage of `s` on a 0..2 scale or `None` if missing, honoring hard-call
/// inference (§2.3.6). Sample-at-a-time helper for tests.
///
/// A stored value `v` maps to `v / 2^14`: the diploid convention, where `2^15` is the maximum
/// dosage 2.0. `65535` → `None`. A sample without a stored value takes its hard-call category
/// (0/1/2 → 0.0/1.0/2.0; 3 → `None`). Bit-exact agreement with pgenlib's float output is not
/// promised here.
pub fn total_alt_dosage(d: &Dosages, cats: &Cats, s: u32) -> Option<f32> {
    match d.ids.binary_search(&s) {
        Ok(i) => match d.values[i] {
            MISSING_DOSAGE => None,
            v => Some(f32::from(v) / 16384.0),
        },
        Err(_) => match cats.get(s) {
            c @ 0..=2 => Some(f32::from(c)),
            _ => None,
        },
    }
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

    fn cats_all(n: u32, c: u8) -> Cats {
        Cats::Sparse(SparseCats::new(n, c, vec![], vec![]).unwrap())
    }

    fn run(
        bytes: &[u8],
        rtype: u8,
        n: u32,
        a: u32,
        vw: bool,
        cats: &Cats,
        validate: bool,
    ) -> Result<Dosages> {
        let mut cur = Cursor::new(bytes);
        let mut out = Dosages::default();
        parse_dosage_tracks(&mut cur, rtype, n, a, vw, cats, validate, &mut out)?;
        assert_eq!(cur.remaining(), 0, "must consume exactly the record");
        Ok(out)
    }

    #[test]
    fn spec_2_3_6_bitarray_example() {
        let n = 488377u32;
        let mut bytes = vec![0x55u8; 61047];
        bytes.push(0x01);
        for i in 0..244189 {
            let v: u16 = if i == 5000 { 0x6000 } else { 0x3000 };
            bytes.extend(v.to_le_bytes());
        }
        let d = run(&bytes, 0x60, n, 2, true, &cats_all(n, 3), false).unwrap();
        assert_eq!(d.ids.len(), 244189);
        assert_eq!(d.values[5000], 0x6000);
        assert_eq!(d.ids[5000], 10000);
        assert_eq!(total_alt_dosage(&d, &cats_all(n, 3), 10000), Some(1.5));
        assert_eq!(total_alt_dosage(&d, &cats_all(n, 3), 1), None);
        assert_eq!(total_alt_dosage(&d, &cats_all(n, 2), 1), Some(2.0));
        // Padding bits set in the last existence byte.
        bytes[61047] = 0x03;
        assert!(run(&bytes, 0x60, n, 2, true, &cats_all(n, 3), false).is_err());
    }

    #[test]
    fn spec_2_3_7_multiallelic_example() {
        let n = 1000u32;
        // Track 3: difflist of samples 5 and 7 (N=1000 → L ≤ 125; width 2).
        let mut bytes = vec![2];
        bytes.extend([5, 0]); // group start
        bytes.push(2); // delta 7-5
        bytes.extend(8192u16.to_le_bytes()); // track 4: sample 5
        bytes.extend(16384u16.to_le_bytes()); // sample 7
        bytes.extend([0x02, 0x0a, 0x00, 0x05]); // track 5
        bytes.extend([0x00, 0x10, 0x00, 0x20]); // track 6
        let d = run(&bytes, 0x20, n, 4, true, &cats_all(n, 0), false).unwrap();
        assert_eq!(d.ids, [5, 7]);
        assert_eq!(d.rare, [(10, 4096), (15, 8192)]);
        // Σua ≤ v violated for sample 5 when v < 4096.
        let mut bad = bytes.clone();
        bad[4..6].copy_from_slice(&1000u16.to_le_bytes());
        assert!(run(&bad, 0x20, n, 4, true, &cats_all(n, 0), true).is_err());
        assert!(run(&bad, 0x20, n, 4, true, &cats_all(n, 0), false).is_ok());
        // Not variable-width: tracks 5/6 absent.
        let d = run(&bytes[..8], 0x20, n, 4, false, &cats_all(n, 0), false).unwrap();
        assert!(d.rare.is_empty());
        // Allele bits ≥ A-2: A=3 (b=0) needs bound N; index 1000 invalid.
        let mut b3 = bytes[..8].to_vec();
        b3.extend([0x01]);
        varint(1000, &mut b3);
        b3.extend(4096u16.to_le_bytes());
        assert!(run(&b3, 0x20, n, 3, true, &cats_all(n, 0), false).is_err());
        // Sample without a dosage referenced by track 5: index 12 → sample 6.
        let mut b6 = bytes[..8].to_vec();
        b6.extend([0x01, 12, 0]);
        b6.extend(4096u16.to_le_bytes());
        assert!(run(&b6, 0x20, n, 4, true, &cats_all(n, 0), false).is_err());
        // Zero rare dosage value.
        let mut z = bytes.clone();
        z[12..14].copy_from_slice(&0u16.to_le_bytes());
        assert!(run(&z, 0x20, n, 4, true, &cats_all(n, 0), false).is_err());
    }

    #[test]
    fn fixed_width_with_missing() {
        let n = 4u32;
        let vals = [0u16, 65535, 16384, 32768];
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cats = Cats::Sparse(SparseCats::new(n, 0, vec![1, 2, 3], vec![3, 1, 2]).unwrap());
        let d = run(&bytes, 0x40, n, 2, true, &cats, true).unwrap();
        assert_eq!(d.ids, [0, 1, 2, 3]);
        assert_eq!(d.values, vals);
        assert_eq!(total_alt_dosage(&d, &cats, 1), None);
        assert_eq!(total_alt_dosage(&d, &cats, 3), Some(2.0));
        // Missing dosage with a non-missing hard-call is inconsistent.
        assert!(run(&bytes, 0x40, n, 2, true, &cats_all(n, 0), true).is_err());
        // 65535 is not allowed outside fixed width; 2^15+1 never.
        let mut bad = bytes.clone();
        bad[0..2].copy_from_slice(&32769u16.to_le_bytes());
        assert!(run(&bad, 0x40, n, 2, true, &cats, false).is_err());
    }

    #[test]
    fn fixed_width_dphase() {
        let n = 2u32;
        let mut bytes = vec![];
        for v in [16384u16, 16384] {
            bytes.extend(v.to_le_bytes());
        }
        for v in [16384i16, -32768] {
            bytes.extend(v.to_le_bytes());
        }
        let cats = cats_all(n, 1);
        // 0xc0: bit 6 and 7 set, bit 5 clear: fixed width + dphase.
        let d = run(&bytes, 0xc0, n, 2, true, &cats, true).unwrap();
        assert_eq!(d.dphase, [(0, 16384), (1, -32768)]);
    }

    #[test]
    fn dphase_bitarray_rules() {
        let n = 16u32;
        // Bitarray existence: samples 0 and 3; values; track 7 with zero set → Invalid.
        let mut bytes = vec![0b0000_1001, 0];
        bytes.extend(16384u16.to_le_bytes());
        bytes.extend(16384u16.to_le_bytes());
        let mut zero = bytes.clone();
        zero.push(0); // track 7: D=2 → 1 byte, no bits
        assert!(matches!(
            run(&zero, 0xe0, n, 2, true, &cats_all(n, 1), false),
            Err(PgenError::Invalid { .. })
        ));
        bytes.push(0b10); // second dosage has phase
        bytes.extend(100i16.to_le_bytes());
        let d = run(&bytes, 0xe0, n, 2, true, &cats_all(n, 1), true).unwrap();
        assert_eq!(d.dphase, [(1, 100)]);
        // |δ| > 2^14
        let l = bytes.len();
        bytes[l - 2..].copy_from_slice(&16385i16.to_le_bytes());
        assert!(run(&bytes, 0xe0, n, 2, true, &cats_all(n, 1), false).is_err());
    }

    #[test]
    fn validate_catches_hardcall_inconsistency() {
        let n = 8u32;
        // Difflist existence with sample 2, dosage 0 but hard-call 1: |16384-0| > 8192.
        let mut bytes = vec![1, 2]; // L=1, start sample 2 (1-byte width for N=8)
        bytes.extend(0u16.to_le_bytes());
        assert!(run(&bytes, 0x20, n, 2, true, &cats_all(n, 1), true).is_err());
        assert!(run(&bytes, 0x20, n, 2, true, &cats_all(n, 1), false).is_ok());
        assert!(run(&bytes, 0x20, n, 2, true, &cats_all(n, 0), true).is_ok());
        // Boundary: |16384 - 8192| = 8192 passes.
        let mut ok = vec![1, 2];
        ok.extend(8192u16.to_le_bytes());
        assert!(run(&ok, 0x20, n, 2, true, &cats_all(n, 1), true).is_ok());
    }

    #[test]
    fn phased_multiallelic_tracks() {
        let n = 16u32;
        let a = 3; // b = 0
        // Bitarray existence: samples 0, 1; v = 20000, 20000.
        let mut bytes = vec![0b11, 0];
        for _ in 0..2 {
            bytes.extend(20000u16.to_le_bytes());
        }
        // Track 5: pairs for samples 0 and 1, ua = 4000 each.
        bytes.extend([2, 0, 1]);
        for _ in 0..2 {
            bytes.extend(4000u16.to_le_bytes());
        }
        // Track 7: both explicit, δ = 1000, 0.
        bytes.push(0b11);
        for d in [1000i16, 0] {
            bytes.extend(d.to_le_bytes());
        }
        // Track 9: pair for sample 0 with δa = 500.
        let mut t = bytes.clone();
        t.extend([1, 0]);
        t.extend(500i16.to_le_bytes());
        let d = run(&t, 0xe0, n, a, true, &cats_all(n, 1), true).unwrap();
        assert_eq!(d.rare_dphase, [(0, 500)]);
        // δa > ua fails validation only.
        let mut big = t.clone();
        let l = big.len();
        big[l - 2..].copy_from_slice(&5000i16.to_le_bytes());
        assert!(run(&big, 0xe0, n, a, true, &cats_all(n, 1), true).is_err());
        assert!(run(&big, 0xe0, n, a, true, &cats_all(n, 1), false).is_ok());
        // Track 9 pair not in track 5 (sample 2 has no dosage anyway).
        let mut nin = bytes.clone();
        nin.extend([1, 5]);
        nin.extend(500i16.to_le_bytes());
        assert!(run(&nin, 0xe0, n, a, true, &cats_all(n, 1), false).is_err());
        // Zero δa is not allowed.
        let mut zero = t.clone();
        let l = zero.len();
        zero[l - 2..].copy_from_slice(&0i16.to_le_bytes());
        assert!(run(&zero, 0xe0, n, a, true, &cats_all(n, 1), false).is_err());
        // Track 9 on a sample whose δ is missing/absent: make sample 1 have no phase.
        let mut np = bytes[..bytes.len() - 5].to_vec();
        np.push(0b01);
        np.extend(1000i16.to_le_bytes());
        np.extend([1, 1]); // track 9 → sample 1
        np.extend(500i16.to_le_bytes());
        assert!(run(&np, 0xe0, n, a, true, &cats_all(n, 1), false).is_err());
        // Truncation anywhere errors.
        for cut in 0..t.len() {
            let mut cur = Cursor::new(&t[..cut]);
            let mut o = Dosages::default();
            assert!(
                parse_dosage_tracks(&mut cur, 0xe0, n, a, true, &cats_all(n, 1), true, &mut o)
                    .is_err(),
                "cut {cut}"
            );
        }
    }

    #[test]
    fn fixed_width_multiallelic_with_phase() {
        let (n, a) = (3u32, 3u32); // b = 0
        let mut bytes = vec![];
        for v in [20000u16, 65535, 20000] {
            bytes.extend(v.to_le_bytes());
        }
        // Track 5: samples 0 and 2, ua = 4000.
        bytes.extend([2, 0, 2]);
        for _ in 0..2 {
            bytes.extend(4000u16.to_le_bytes());
        }
        // Track 8 (fixed width, no track 7): δ for every sample.
        for d in [1000i16, -32768, 0] {
            bytes.extend(d.to_le_bytes());
        }
        // Tracks 9/10: sample 0, δa = 500.
        let mut t = bytes.clone();
        t.extend([1, 0]);
        t.extend(500i16.to_le_bytes());
        let cats = Cats::Sparse(SparseCats::new(n, 1, vec![1], vec![3]).unwrap());
        let d = run(&t, 0xc0, n, a, true, &cats, true).unwrap();
        assert_eq!(d.rare, [(0, 4000), (2, 4000)]);
        assert_eq!(d.rare_dphase, [(0, 500)]);
        assert_eq!(d.dphase.len(), 3);
        // Track 9 on the sample with a missing δ is rejected.
        let mut m = bytes.clone();
        m.extend([1, 1]);
        m.extend(500i16.to_le_bytes());
        assert!(run(&m, 0xc0, n, a, true, &cats_all(n, 1), false).is_err());
        // Missing dosage with a non-missing hard-call fails validation at A>2 too.
        assert!(run(&t, 0xc0, n, a, true, &cats_all(n, 1), true).is_err());
    }

    #[test]
    fn deltalist_key_above_u32() {
        // N = 2^31, A = 6 → b = 2, bound = 2^33; key = (N-1)·4 + 3 > u32::MAX.
        let n = 1u32 << 31;
        let key = (u64::from(n - 1) << 2) | 3;
        assert!(key > u64::from(u32::MAX));
        // Track 3: difflist L=1 for sample n-1 (4-byte start); N/8 ≥ 1.
        let mut bytes = vec![1];
        bytes.extend((n - 1).to_le_bytes());
        bytes.extend(10000u16.to_le_bytes());
        // Track 5: L=1, start as 5 bytes (bytes_to_represent(2^33) = 5).
        bytes.push(1);
        bytes.extend(&key.to_le_bytes()[..5]);
        bytes.extend(5000u16.to_le_bytes());
        let d = run(&bytes, 0x20, n, 6, true, &cats_all(n, 0), true).unwrap();
        assert_eq!(d.rare, [(key, 5000)]);
    }

    #[test]
    fn noop_when_no_dosage_bits() {
        let mut out = Dosages {
            ids: vec![1],
            ..Default::default()
        };
        let mut cur = Cursor::new(&[9]);
        parse_dosage_tracks(&mut cur, 0x1f, 4, 2, true, &cats_all(4, 0), true, &mut out).unwrap();
        assert!(out.ids.is_empty());
        assert_eq!(cur.remaining(), 1);
        // Bit 7 alone is invalid.
        assert!(run(&[], 0x80, 4, 2, true, &cats_all(4, 0), false).is_err());
    }

    /// Strictness pins (#261): the validator refuses these even though a lenient reader could
    /// still make sense of them. They are deliberate; `validate = false` is the lenient path.
    #[test]
    fn strict_validation_rules() {
        let n = 4u32;
        let fixed =
            |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        // Dosage 32768 (2.0) against hom-ref hard-calls: inconsistent.
        let b = fixed(&[32768, 0, 0, 0]);
        assert!(run(&b, 0x40, n, 2, true, &cats_all(n, 0), true).is_err());
        assert!(run(&b, 0x40, n, 2, true, &cats_all(n, 0), false).is_ok());
        // Missing dosage with a non-missing hard-call.
        let b = fixed(&[65535, 0, 0, 0]);
        assert!(run(&b, 0x40, n, 2, true, &cats_all(n, 0), true).is_err());
        // Dosage above 2^15 (also rejected without `validate`: structural).
        let b = fixed(&[32769, 0, 0, 0]);
        assert!(run(&b, 0x40, n, 2, true, &cats_all(n, 3), false).is_err());
        // Missing (65535) is only legal in the fixed-width layout, not in a bitarray one.
        let mut b = vec![0b0001];
        b.extend(65535u16.to_le_bytes());
        assert!(run(&b, 0x60, n, 2, true, &cats_all(n, 3), false).is_err());
    }
}
