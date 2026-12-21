//! Main data track + LD compression (spec 2.3.3, 2.1).
//!
//! Sparse record types (4–7) and sparse LD references never do `O(N)` work; dense work is
//! word-parallel over packed bytes.
use crate::{
    PgenError, Result,
    bits::Cursor,
    cats::{Cats, SparseCats},
    difflist::{Difflist, parse_difflist},
    genovec::Genovec,
    header::StorageMode,
};

/// Low bit of every 2-bit lane.
const LO: u64 = 0x5555_5555_5555_5555;

fn invalid(what: &'static str, detail: impl Into<String>) -> PgenError {
    PgenError::Invalid {
        what,
        detail: detail.into(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RefKind {
    Empty,
    /// `ids`/`cats` hold the sparse reference with this base category.
    Sparse(u8),
    /// `dense` holds the dense reference.
    Dense,
}

/// Last non-LD record's categories, or empty. Buffers persist across records.
pub struct LdRef {
    kind: RefKind,
    ids: Vec<u32>,
    cats: Vec<u8>,
    dense: Genovec,
    /// Spare buffers kept across a switch between sparse and dense output.
    spare_dense: Option<Genovec>,
    spare_sparse: (Vec<u32>, Vec<u8>),
    /// Scratch for the record's difflist.
    diff: Difflist,
    /// Scratch for dense construction.
    scratch: Vec<u8>,
}

impl Default for LdRef {
    fn default() -> Self {
        Self {
            kind: RefKind::Empty,
            ids: Vec::new(),
            cats: Vec::new(),
            dense: Genovec::new_filled(0, 0),
            spare_dense: None,
            spare_sparse: (Vec::new(), Vec::new()),
            diff: Difflist::default(),
            scratch: Vec::new(),
        }
    }
}

impl LdRef {
    pub fn clear(&mut self) {
        self.kind = RefKind::Empty;
    }

    fn set_sparse(&mut self, base: u8, ids: &[u32], cats: &[u8]) {
        self.kind = RefKind::Sparse(base);
        self.ids.clear();
        self.ids.extend_from_slice(ids);
        self.cats.clear();
        self.cats.extend_from_slice(cats);
    }

    fn set_dense(&mut self, g: &Genovec) {
        self.kind = RefKind::Dense;
        self.dense.copy_from(g);
    }
}

fn inv(c: u8) -> u8 {
    match c {
        0 => 2,
        2 => 0,
        c => c,
    }
}

/// Zeroes the unused lanes of the final byte.
fn clear_tail(bytes: &mut [u8], n: u32) {
    if n % 4 != 0
        && let Some(last) = bytes.last_mut()
    {
        *last &= (1u8 << (2 * (n % 4))) - 1;
    }
}

/// Takes `out`'s sparse buffers (empty), leaving a placeholder. When `out` is dense, its
/// genovec is parked in `ld` and spare sparse buffers are handed out instead.
fn take_sparse_bufs(out: &mut Cats, ld: &mut LdRef) -> (Vec<u32>, Vec<u8>) {
    match out {
        Cats::Sparse(sp) => sp.take_bufs(),
        Cats::Dense(_) => {
            if let Cats::Dense(g) = std::mem::replace(out, Cats::Dense(Genovec::new_filled(0, 0))) {
                ld.spare_dense = Some(g);
            }
            let (mut i, mut c) = std::mem::take(&mut ld.spare_sparse);
            i.clear();
            c.clear();
            (i, c)
        }
    }
}

/// `out` as a dense genovec (contents unspecified), reusing parked buffers.
fn dense_mut<'o>(out: &'o mut Cats, ld: &mut LdRef) -> &'o mut Genovec {
    if !matches!(out, Cats::Dense(_)) {
        let g = ld
            .spare_dense
            .take()
            .unwrap_or_else(|| Genovec::new_filled(0, 0));
        if let Cats::Sparse(sp) = std::mem::replace(out, Cats::Dense(g)) {
            ld.spare_sparse = sp.into_bufs();
        }
    }
    match out {
        Cats::Dense(g) => g,
        Cats::Sparse(_) => unreachable!("just made dense"),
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
    let n_bytes = (n as usize).div_ceil(4);
    if mode == StorageMode::Bed {
        // PLINK 1 codes 0,1,2,3 → 2,3,1,0: new = (!b1 << 1) | (b0 ^ b1), word-parallel.
        let raw = cur.take(n_bytes, "PLINK 1 genotypes")?;
        let s = &mut ld.scratch;
        s.clear();
        s.extend(raw.chunks(8).flat_map(|c| {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            let x = u64::from_le_bytes(w);
            let (b0, b1) = (x & LO, (x >> 1) & LO);
            let y = ((!b1 & LO) << 1) | (b0 ^ b1);
            y.to_le_bytes().into_iter().take(c.len())
        }));
        clear_tail(s, n);
        return dense_mut(out, ld).refill_from_packed(&ld.scratch, n);
    }
    match rtype & 7 {
        0 => {
            let raw = cur.take(n_bytes, "genotype vector")?;
            let g = dense_mut(out, ld);
            g.refill_from_packed(raw, n)?;
            ld.set_dense(g);
        }
        1 => decode_one_bit(cur, n, ld, out)?,
        t @ (2 | 3) => decode_ld(cur, t == 3, n, ld, out)?,
        t @ (4 | 6 | 7) => {
            let base = match t {
                4 => 0,
                6 => 2,
                _ => 3,
            };
            parse_difflist(cur, n, true, &mut ld.diff)?;
            if ld.diff.cats.contains(&base) {
                return Err(invalid(
                    "main track difflist",
                    format!("entry in the base category {base}"),
                ));
            }
            let (mut ids, mut cats) = take_sparse_bufs(out, ld);
            std::mem::swap(&mut ids, &mut ld.diff.ids);
            std::mem::swap(&mut cats, &mut ld.diff.cats);
            ld.set_sparse(base, &ids, &cats);
            *out = Cats::Sparse(SparseCats::from_parts(n, base, ids, cats));
        }
        _ => {
            // 5: every genotype is category 0, no bytes.
            let (ids, cats) = take_sparse_bufs(out, ld);
            ld.set_sparse(0, &[], &[]);
            *out = Cats::Sparse(SparseCats::from_parts(n, 0, ids, cats));
        }
    }
    Ok(())
}

fn decode_one_bit(cur: &mut Cursor, n: u32, ld: &mut LdRef, out: &mut Cats) -> Result<()> {
    let (lo, hi) = match cur.u8("1-bit representation header")? {
        1 => (0u8, 1u8),
        2 => (0, 2),
        3 => (0, 3),
        5 => (1, 2),
        6 => (1, 3),
        9 => (2, 3),
        b => {
            return Err(invalid(
                "1-bit representation header",
                format!("byte {b:#04x} is not one of 1,2,3,5,6,9"),
            ));
        }
    };
    let bits = cur.take((n as usize).div_ceil(8), "1-bit representation bitarray")?;
    crate::bits::check_zero_tail(bits, n as usize, 1, "1-bit representation bitarray")?;
    parse_difflist(cur, n, true, &mut ld.diff)?;
    let dl = ld.diff.ids.len();
    if dl != 0 && dl as u64 >= u64::from(n / 16) {
        return Err(invalid(
            "1-bit representation difflist",
            format!("length {dl} is not below floor(N/16) for N={n}"),
        ));
    }
    // DENSE-ONLY (for now): a Sparse form could skip this when the higher category is rare.
    if let Some(&c) = ld.diff.cats.iter().find(|&&c| c == lo || c == hi) {
        return Err(invalid(
            "1-bit representation difflist",
            format!("entry in common category {c}"),
        ));
    }
    let g = dense_mut(out, ld);
    g.fill_one_bit(n, bits, lo, hi);
    for (&id, &c) in ld.diff.ids.iter().zip(&ld.diff.cats) {
        g.set(id, c);
    }
    ld.set_dense(g);
    Ok(())
}

fn decode_ld(
    cur: &mut Cursor,
    inverted: bool,
    n: u32,
    ld: &mut LdRef,
    out: &mut Cats,
) -> Result<()> {
    if ld.kind == RefKind::Empty {
        return Err(invalid(
            "LD-compressed record",
            "no preceding non-LD-compressed record",
        ));
    }
    parse_difflist(cur, n, true, &mut ld.diff)?;
    match ld.kind {
        RefKind::Empty => unreachable!("checked above"),
        RefKind::Sparse(base) => {
            let (mut ids, mut cats) = take_sparse_bufs(out, ld);
            merge_sparse(base, ld, &mut ids, &mut cats)?;
            let base = if inverted {
                cats.iter_mut().for_each(|c| *c = inv(*c));
                inv(base)
            } else {
                base
            };
            *out = Cats::Sparse(SparseCats::from_parts(n, base, ids, cats));
        }
        RefKind::Dense => {
            if ld.dense.n() != n {
                return Err(invalid(
                    "LD-compressed record",
                    "reference has a different N",
                ));
            }
            let g = dense_mut(out, ld);
            g.copy_from(&ld.dense);
            for (&id, &c) in ld.diff.ids.iter().zip(&ld.diff.cats) {
                if g.get(id) == c {
                    return Err(invalid(
                        "LD-compressed difflist",
                        format!("entry for sample {id} does not change its category"),
                    ));
                }
                g.set(id, c);
            }
            if inverted {
                g.swap_0_2();
            }
        }
    }
    Ok(())
}

/// Merges the sorted sparse reference with the sorted difflist into `ids`/`cats`, keeping only
/// samples whose resulting category differs from `base`.
fn merge_sparse(base: u8, ld: &LdRef, ids: &mut Vec<u32>, cats: &mut Vec<u8>) -> Result<()> {
    let (rid, rc) = (&ld.ids, &ld.cats);
    let (did, dc) = (&ld.diff.ids, &ld.diff.cats);
    ids.reserve(rid.len() + did.len());
    cats.reserve(rid.len() + did.len());
    let (mut i, mut j) = (0, 0);
    loop {
        if j < did.len() && (i >= rid.len() || did[j] <= rid[i]) {
            let before = if i < rid.len() && rid[i] == did[j] {
                i += 1;
                rc[i - 1]
            } else {
                base
            };
            if dc[j] == before {
                return Err(invalid(
                    "LD-compressed difflist",
                    format!("entry for sample {} does not change its category", did[j]),
                ));
            }
            if dc[j] != base {
                ids.push(did[j]);
                cats.push(dc[j]);
            }
            j += 1;
        } else if i < rid.len() {
            ids.push(rid[i]);
            cats.push(rc[i]);
            i += 1;
        } else {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::bytes_to_represent;

    fn varint(mut x: u64, out: &mut Vec<u8>) {
        while x >= 0x80 {
            out.push((x as u8 & 0x7f) | 0x80);
            x >>= 7;
        }
        out.push(x as u8);
    }

    /// Reference difflist encoder (spec 2.3.1) with categories.
    fn dl(n: u32, ids: &[u32], cats: &[u8]) -> Vec<u8> {
        let mut out = vec![];
        varint(ids.len() as u64, &mut out);
        if ids.is_empty() {
            return out;
        }
        let w = bytes_to_represent(u64::from(n));
        let groups: Vec<&[u32]> = ids.chunks(64).collect();
        for g in &groups {
            out.extend_from_slice(&g[0].to_le_bytes()[..w]);
        }
        let bodies: Vec<Vec<u8>> = groups
            .iter()
            .map(|g| {
                let mut b = vec![];
                g.windows(2)
                    .for_each(|p| varint(u64::from(p[1] - p[0]), &mut b));
                b
            })
            .collect();
        for b in &bodies[..bodies.len() - 1] {
            out.push((b.len() - 63) as u8);
        }
        out.extend(pack(cats, 2));
        bodies.into_iter().for_each(|b| out.extend(b));
        out
    }

    fn pack(v: &[u8], width: usize) -> Vec<u8> {
        let mut p = vec![0u8; (v.len() * width).div_ceil(8)];
        for (i, &c) in v.iter().enumerate() {
            p[i * width / 8] |= c << (i * width % 8);
        }
        p
    }

    fn sparse_rec(n: u32, ids: &[u32], cats: &[u8]) -> Vec<u8> {
        dl(n, ids, cats)
    }

    fn dec(
        rtype: u8,
        mode: StorageMode,
        n: u32,
        bytes: &[u8],
        ld: &mut LdRef,
        out: &mut Cats,
    ) -> Result<usize> {
        let mut cur = Cursor::new(bytes);
        decode_main(&mut cur, rtype, mode, n, ld, out)?;
        Ok(cur.remaining())
    }

    fn fixed(rtype: u8, n: u32, bytes: &[u8], ld: &mut LdRef, out: &mut Cats) -> Result<usize> {
        dec(rtype, StorageMode::Var, n, bytes, ld, out)
    }

    fn check(out: &Cats, want: &[u8]) {
        assert_eq!(out.n() as usize, want.len());
        if let Cats::Sparse(sp) = out {
            // `new` re-checks every invariant.
            SparseCats::new(sp.n(), sp.base(), sp.ids().to_vec(), sp.cats().to_vec()).unwrap();
        }
        let g = out.to_genovec();
        for (s, &c) in want.iter().enumerate() {
            assert_eq!(out.get(s as u32), c, "get {s}");
            assert_eq!(g.get(s as u32), c, "genovec {s}");
        }
        for c in 0..4u8 {
            let k = want.iter().filter(|&&x| x == c).count() as u32;
            assert_eq!(out.count(c), k, "count {c}");
        }
    }

    fn rand_cats(n: usize, seed: u64, weights: [u32; 4]) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let mut r = ((s >> 33) as u32) % weights.iter().sum::<u32>();
                (0..4u8)
                    .find(|&c| {
                        let w = weights[c as usize];
                        let hit = r < w;
                        r = r.saturating_sub(w);
                        hit
                    })
                    .unwrap()
            })
            .collect()
    }

    const N: u32 = 37;

    #[test]
    fn type0_dense_and_padding() {
        let want = rand_cats(N as usize, 1, [1, 1, 1, 1]);
        let bytes = pack(&want, 2);
        let (mut ld, mut out) = (LdRef::default(), Cats::Dense(Genovec::new_filled(0, 0)));
        assert_eq!(fixed(0, N, &bytes, &mut ld, &mut out).unwrap(), 0);
        check(&out, &want);
        assert!(matches!(out, Cats::Dense(_)));
        let mut bad = bytes.clone();
        *bad.last_mut().unwrap() |= 0x80;
        assert!(fixed(0, N, &bad, &mut ld, &mut out).is_err());
        assert!(matches!(
            fixed(0, N, &bytes[..9], &mut ld, &mut out),
            Err(PgenError::Truncated { .. })
        ));
    }

    #[test]
    fn type1_all_header_bytes() {
        for (h, lo, hi) in [
            (1u8, 0u8, 1u8),
            (2, 0, 2),
            (3, 0, 3),
            (5, 1, 2),
            (6, 1, 3),
            (9, 2, 3),
        ] {
            let others: Vec<u8> = (0..4).filter(|&c| c != lo && c != hi).collect();
            let mut want = rand_cats(N as usize, u64::from(h), [0, 0, 0, 0].map(|_| 1));
            // N=37: difflist length must be < 2, so at most one outlier.
            let mut kept = false;
            for c in want.iter_mut() {
                if *c != lo && *c != hi {
                    if kept {
                        *c = lo;
                    } else {
                        kept = true;
                    }
                }
            }
            let ids: Vec<u32> = (0..N)
                .filter(|&s| want[s as usize] != lo && want[s as usize] != hi)
                .collect();
            let cats: Vec<u8> = ids.iter().map(|&s| want[s as usize]).collect();
            assert!(ids.len() <= 1 && others.len() == 2);
            let bitvals: Vec<u8> = want.iter().map(|&c| u8::from(c == hi)).collect();
            let mut bytes = vec![h];
            bytes.extend(pack(&bitvals, 1));
            bytes.extend(dl(N, &ids, &cats));
            bytes.extend([0xaa, 0xbb]); // aux bytes that must stay unread
            let (mut ld, mut out) = (LdRef::default(), Cats::Dense(Genovec::new_filled(0, 0)));
            assert_eq!(fixed(1, N, &bytes, &mut ld, &mut out).unwrap(), 2, "h={h}");
            check(&out, &want);
        }
    }

    #[test]
    fn type1_larger_random_matches_reference() {
        for n in [16u32, 31, 32, 33, 64, 200, 1000, 4097] {
            let mut want = rand_cats(n as usize, u64::from(n), [40, 55, 0, 0]);
            // sprinkle outliers (categories 2,3), fewer than n/16
            let k = (n / 16).saturating_sub(1) as usize;
            let ids: Vec<u32> = (0..k as u32)
                .map(|i| (i * 16 + 3).min(n - 1))
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            let cats: Vec<u8> = ids
                .iter()
                .enumerate()
                .map(|(i, _)| 2 + (i % 2) as u8)
                .collect();
            for (&s, &c) in ids.iter().zip(&cats) {
                want[s as usize] = c;
            }
            let bitvals: Vec<u8> = want.iter().map(|&c| u8::from(c == 1)).collect();
            let mut bytes = vec![5u8]; // categories 1 and 2: hi=2... use header 1 instead
            bytes[0] = 1; // lo=0, hi=1
            bytes.extend(pack(&bitvals, 1));
            bytes.extend(dl(n, &ids, &cats));
            let (mut ld, mut out) = (LdRef::default(), Cats::Dense(Genovec::new_filled(0, 0)));
            assert_eq!(fixed(1, n, &bytes, &mut ld, &mut out).unwrap(), 0, "n={n}");
            check(&out, &want);
        }
    }

    #[test]
    fn type1_validation() {
        let (mut ld, mut out) = (LdRef::default(), Cats::Dense(Genovec::new_filled(0, 0)));
        let bits = pack(&vec![0u8; N as usize], 1);
        let mk = |h: u8, bits: &[u8], d: Vec<u8>| {
            let mut b = vec![h];
            b.extend(bits);
            b.extend(d);
            b
        };
        // bad header byte
        for h in [0u8, 4, 7, 8, 10, 255] {
            assert!(fixed(1, N, &mk(h, &bits, dl(N, &[], &[])), &mut ld, &mut out).is_err());
        }
        // tail bit set in the bitarray (37 bits → 5 bytes, bits 5..8 of last unused)
        let mut bad = bits.clone();
        *bad.last_mut().unwrap() |= 0x80;
        assert!(fixed(1, N, &mk(1, &bad, dl(N, &[], &[])), &mut ld, &mut out).is_err());
        // difflist entry in a common category
        assert!(fixed(1, N, &mk(1, &bits, dl(N, &[4], &[1])), &mut ld, &mut out).is_err());
        assert!(fixed(1, N, &mk(1, &bits, dl(N, &[4], &[0])), &mut ld, &mut out).is_err());
        assert!(fixed(1, N, &mk(1, &bits, dl(N, &[4], &[2])), &mut ld, &mut out).is_ok());
        // length must be < floor(37/16)=2: two entries rejected
        assert!(
            fixed(
                1,
                N,
                &mk(1, &bits, dl(N, &[4, 5], &[2, 2])),
                &mut ld,
                &mut out
            )
            .is_err()
        );
    }

    #[test]
    fn types_4_5_6_7() {
        let (mut ld, mut out) = (LdRef::default(), Cats::Dense(Genovec::new_filled(0, 0)));
        for (t, base) in [(4u8, 0u8), (6, 2), (7, 3)] {
            let others: Vec<u8> = (0..4).filter(|&c| c != base).collect();
            let ids = [0u32, 7, 20, 36];
            let cats = [others[0], others[1], others[2], others[0]];
            let mut want = vec![base; N as usize];
            for (&s, &c) in ids.iter().zip(&cats) {
                want[s as usize] = c;
            }
            let mut bytes = sparse_rec(N, &ids, &cats);
            bytes.push(0x77);
            assert_eq!(fixed(t, N, &bytes, &mut ld, &mut out).unwrap(), 1);
            check(&out, &want);
            assert!(matches!(out, Cats::Sparse(_)));
            // entry in the base category is invalid
            let bad = sparse_rec(N, &[3], &[base]);
            assert!(matches!(
                fixed(t, N, &bad, &mut ld, &mut out),
                Err(PgenError::Invalid { .. })
            ));
        }
        assert_eq!(fixed(5, N, &[0x42], &mut ld, &mut out).unwrap(), 1);
        check(&out, &vec![0; N as usize]);
        assert_eq!(out.count(0), N);
    }

    fn apply(mut v: Vec<u8>, ids: &[u32], cats: &[u8]) -> Vec<u8> {
        for (&s, &c) in ids.iter().zip(cats) {
            assert_ne!(v[s as usize], c);
            v[s as usize] = c;
        }
        v
    }

    fn inv_all(v: Vec<u8>) -> Vec<u8> {
        v.into_iter().map(inv).collect()
    }

    fn ld_chain(dense_ref: bool) {
        let mut base = vec![0u8; N as usize];
        base[3] = 1;
        base[10] = 2;
        base[30] = 3;
        let (ref_type, ref_bytes) = if dense_ref {
            (0u8, pack(&base, 2))
        } else {
            (4u8, sparse_rec(N, &[3, 10, 30], &[1, 2, 3]))
        };
        let (mut ld, mut out) = (LdRef::default(), Cats::Dense(Genovec::new_filled(0, 0)));
        fixed(ref_type, N, &ref_bytes, &mut ld, &mut out).unwrap();
        check(&out, &base);

        // type 2: sample 3→0 (was 1), sample 20→3, sample 10 → 0 (was 2), 30 → 1 (was 3)
        let (ids, cats) = ([3u32, 10, 20, 30], [0u8, 0, 3, 1]);
        let t2 = sparse_rec(N, &ids, &cats);
        let want2 = apply(base.clone(), &ids, &cats);
        let mut bytes = t2.clone();
        bytes.push(9);
        assert_eq!(fixed(2, N, &bytes, &mut ld, &mut out).unwrap(), 1);
        check(&out, &want2);

        // type 3 against the same reference (type 2 must not have replaced it)
        let (ids3, cats3) = ([10u32, 11], [0u8, 1]);
        let want3 = inv_all(apply(base.clone(), &ids3, &cats3));
        fixed(3, N, &sparse_rec(N, &ids3, &cats3), &mut ld, &mut out).unwrap();
        check(&out, &want3);

        // type 2 again gives the same answer as the first time
        fixed(2, N, &t2, &mut ld, &mut out).unwrap();
        check(&out, &want2);

        // entry that does not change the category
        assert!(matches!(
            fixed(2, N, &sparse_rec(N, &[3], &[1]), &mut ld, &mut out),
            Err(PgenError::Invalid { .. })
        ));
        assert!(matches!(
            fixed(3, N, &sparse_rec(N, &[5], &[0]), &mut ld, &mut out),
            Err(PgenError::Invalid { .. })
        ));
        // base-category entries that return to base vanish from the sparse form
        fixed(2, N, &sparse_rec(N, &[10], &[0]), &mut ld, &mut out).unwrap();
        let mut w = base.clone();
        w[10] = 0;
        check(&out, &w);
    }

    #[test]
    fn ld_chain_sparse_ref() {
        ld_chain(false);
    }

    #[test]
    fn ld_chain_dense_ref() {
        ld_chain(true);
    }

    #[test]
    fn ld_ref_updated_by_non_ld_records_only() {
        let (mut ld, mut out) = (LdRef::default(), Cats::Dense(Genovec::new_filled(0, 0)));
        fixed(5, N, &[], &mut ld, &mut out).unwrap();
        fixed(4, N, &sparse_rec(N, &[1], &[3]), &mut ld, &mut out).unwrap();
        fixed(2, N, &sparse_rec(N, &[1], &[0]), &mut ld, &mut out).unwrap();
        check(&out, &vec![0; N as usize]);
        // type 7 reference (base 3), then type 3 inverts base 3 → 3
        fixed(7, N, &sparse_rec(N, &[2], &[0]), &mut ld, &mut out).unwrap();
        fixed(3, N, &sparse_rec(N, &[4], &[0]), &mut ld, &mut out).unwrap();
        let mut w = vec![3u8; N as usize];
        w[2] = 2; // ref cat 0 → inverted to 2
        w[4] = 2; // patched to 0 → inverted
        check(&out, &w);
        ld.clear();
        assert!(matches!(
            fixed(2, N, &sparse_rec(N, &[], &[]), &mut ld, &mut out),
            Err(PgenError::Invalid { .. })
        ));
        assert!(matches!(
            fixed(3, N, &sparse_rec(N, &[], &[]), &mut ld, &mut out),
            Err(PgenError::Invalid { .. })
        ));
    }

    #[test]
    fn ld_dense_random_large() {
        for n in [33u32, 64, 1000] {
            let base = rand_cats(n as usize, 7, [5, 3, 3, 1]);
            let ids: Vec<u32> = (0..n).step_by(13).collect();
            let cats: Vec<u8> = ids.iter().map(|&s| (base[s as usize] + 1) % 4).collect();
            for inverted in [false, true] {
                let (mut ld, mut out) = (LdRef::default(), Cats::Dense(Genovec::new_filled(0, 0)));
                fixed(0, n, &pack(&base, 2), &mut ld, &mut out).unwrap();
                let t = if inverted { 3 } else { 2 };
                fixed(t, n, &dl(n, &ids, &cats), &mut ld, &mut out).unwrap();
                let w = apply(base.clone(), &ids, &cats);
                check(&out, &if inverted { inv_all(w) } else { w });
            }
        }
    }

    #[test]
    fn bed_remap() {
        let (mut ld, mut out) = (LdRef::default(), Cats::Dense(Genovec::new_filled(0, 0)));
        for n in [0u32, 1, 4, 37, 64, 70] {
            let raw: Vec<u8> = (0..n).map(|s| (s % 4) as u8).collect();
            let want: Vec<u8> = raw.iter().map(|&c| [2, 3, 1, 0][c as usize]).collect();
            let mut bytes = pack(&raw, 2);
            bytes.push(0xee);
            let left = dec(0, StorageMode::Bed, n, &bytes, &mut ld, &mut out).unwrap();
            assert_eq!(left, 1, "n={n}");
            check(&out, &want);
        }
        // padding garbage in the final byte is not leaked into the lanes
        dec(0, StorageMode::Bed, 5, &[0xff, 0xff], &mut ld, &mut out).unwrap();
        check(&out, &[0; 5]);
        assert!(matches!(
            dec(0, StorageMode::Bed, 37, &[0; 9], &mut ld, &mut out),
            Err(PgenError::Truncated { .. })
        ));
    }

    #[test]
    fn truncated_difflists_never_panic() {
        let (mut ld, mut out) = (LdRef::default(), Cats::Dense(Genovec::new_filled(0, 0)));
        fixed(0, 100, &pack(&[0; 100], 2), &mut ld, &mut out).unwrap();
        let rec = dl(100, &[1, 50, 90], &[1, 2, 3]);
        for t in [1u8, 2, 3, 4, 6, 7] {
            for cut in 0..rec.len() {
                let _ = fixed(t, 100, &rec[..cut], &mut ld, &mut out);
            }
        }
    }
}
