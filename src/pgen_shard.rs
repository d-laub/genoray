//! PGEN variant-index shard planner.
//!
//! Splits a contig's `[0, positions.len())` variant-index range into
//! `<= max_shards` byte-balanced units by INDEX (`own_lo..own_hi`), then widens
//! each unit's FETCH range by POSITION to include close neighbor variants
//! (within `pad` bp of the owned boundary) so downstream left-align/context
//! logic sees them. Ownership itself is never widened -- callers filter
//! decoded atoms back down to `[own_lo, own_hi)` by index; padding only grows
//! what gets fetched from the `.pgen`, never what a unit reports as owned.

/// One PGEN work unit: owns variant indices `[own_lo, own_hi)`, but should
/// fetch the (possibly wider) `[fetch_lo, fetch_hi)` range so boundary-
/// adjacent context (e.g. left-alignment) is available. `ordinal` is the
/// unit's position among its siblings (0-based), stable regardless of how
/// units are later reordered/dispatched.
pub struct PgenUnit {
    pub own_lo: usize,
    pub own_hi: usize,
    pub fetch_lo: usize,
    pub fetch_hi: usize,
    pub ordinal: usize,
}

/// Plan PGEN work units balanced by RECORD BYTES rather than variant count.
///
/// A `.pgen` record's size ranges from a few bytes (common, sparse) to
/// ~`N/4` (dense 2-bit), so equal-count units can differ in decode work by
/// orders of magnitude. `record_bytes[i]` is the on-disk length of variant
/// `i`'s record (from `PgenHeader::records`); the cut for unit `j` is the
/// variant boundary whose cumulative byte count is nearest `j * total / k`.
/// A record larger than a whole unit's share therefore ends up alone in its
/// own unit, and equal-size records give equal-count units.
///
/// `k = min(n, max(max_shards, ceil(total / target_unit_bytes)))`:
/// `max_shards` is the worker-driven floor, `target_unit_bytes` (0 = none) a
/// ceiling on a unit's size so a long contig still yields bounded units.
/// Cuts are strictly increasing, so units are non-empty and tile `[0, n)`.
/// Each unit's FETCH range is then widened by POSITION (see [`pad_units`]).
///
/// # Panics
/// If `positions.len() != record_bytes.len()`.
pub fn plan_pgen_units_by_bytes(
    positions: &[u32],
    record_bytes: &[u64],
    max_shards: usize,
    target_unit_bytes: u64,
    pad: u32,
) -> Vec<PgenUnit> {
    assert_eq!(positions.len(), record_bytes.len());
    let n = positions.len();
    if n == 0 {
        return Vec::new();
    }
    // Cumulative bytes before each variant; every record costs >= 1 so a
    // run of zero-length records still spreads across units.
    let mut prefix = Vec::with_capacity(n + 1);
    let mut acc = 0u128;
    prefix.push(0u128);
    for &b in record_bytes {
        acc += u128::from(b.max(1));
        prefix.push(acc);
    }
    let total = acc;
    let by_target = if target_unit_bytes == 0 {
        0
    } else {
        usize::try_from(total.div_ceil(u128::from(target_unit_bytes))).unwrap_or(usize::MAX)
    };
    let k = max_shards.max(by_target).clamp(1, n);

    let mut his = Vec::with_capacity(k);
    let mut prev = 0usize;
    for j in 1..k {
        let want = total * j as u128 / k as u128;
        // First boundary with cumulative >= want, then the nearer neighbour.
        let hi_idx = prefix.partition_point(|&c| c < want);
        let lo_idx = hi_idx.saturating_sub(1);
        let pick = if want - prefix[lo_idx] <= prefix[hi_idx] - want {
            lo_idx
        } else {
            hi_idx
        };
        // Strictly increasing, leaving room for the remaining units.
        let cut = pick.clamp(prev + 1, n - (k - j));
        his.push(cut);
        prev = cut;
    }
    his.push(n);
    pad_units(positions, &his, pad)
}

/// Turn ascending owned-range upper bounds `his` (last == `positions.len()`)
/// into units with position-padded fetch ranges.
fn pad_units(positions: &[u32], his: &[usize], pad: u32) -> Vec<PgenUnit> {
    let n = positions.len();
    let mut units = Vec::with_capacity(his.len());
    let mut own_lo = 0usize;
    for (ordinal, &own_hi) in his.iter().enumerate() {
        // Extend fetch_lo leftward while the previous variant is within `pad`
        // of positions[own_lo] (one variant at a time).
        let mut fetch_lo = own_lo;
        while fetch_lo > 0 && positions[own_lo] - positions[fetch_lo - 1] <= pad {
            fetch_lo -= 1;
        }

        // Extend fetch_hi to include every variant within `pad` of the OWNERSHIP
        // BOUNDARY position (positions[own_hi]) -- a variant at/after the boundary
        // can left-align by up to `pad` INTO this shard's owned [.., own_end)
        // range, so it must be fetched even across a wide inter-variant gap.
        // Anchoring on positions[own_hi-1] (last owned) under-fetches when
        // gap(own_hi-1, own_hi) > pad, dropping a boundary indel from BOTH shards.
        // Mirrors VCF shard::plan_ranges (fetch_end = own_end + pad).
        let mut fetch_hi = own_hi;
        if own_hi < n {
            let boundary = positions[own_hi];
            while fetch_hi < n && positions[fetch_hi] - boundary <= pad {
                fetch_hi += 1;
            }
        }
        // own_hi == n (last shard): owns to u32::MAX; fetch_hi stays n.

        units.push(PgenUnit {
            own_lo,
            own_hi,
            fetch_lo,
            fetch_hi,
            ordinal,
        });
        own_lo = own_hi;
    }
    units
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetches_boundary_variant_even_across_wide_gap() {
        // positions far apart => left/right *interior* pads pull in no neighbors,
        // BUT unit0 must still fetch the ownership-boundary variant at index 2
        // (pos 2000): a boundary indel there can left-align up to 5bp into
        // unit0's owned [0, 2000) range, so under-fetching it would drop it from
        // both shards. Anchoring fetch_hi on the boundary position (not the last
        // owned variant) makes unit0 fetch index 2.
        let pos = vec![0, 1000, 2000, 3000];
        let u = eq(&pos, 2, 5);
        assert_eq!(u.len(), 2);
        assert_eq!((u[0].own_lo, u[0].own_hi), (0, 2));
        assert_eq!((u[1].own_lo, u[1].own_hi), (2, 4));
        assert_eq!((u[0].fetch_lo, u[0].fetch_hi), (0, 3)); // fetches boundary idx 2
        assert_eq!((u[1].fetch_lo, u[1].fetch_hi), (2, 4)); // last shard: owns to the end
    }

    #[test]
    fn pads_fetch_across_a_close_boundary() {
        // variant index 2 (pos 101) is within 5bp of index 1 (pos 100): shard 1 must fetch index 1.
        let pos = vec![0, 100, 101, 500];
        let u = eq(&pos, 2, 5);
        assert_eq!((u[1].own_lo, u[1].own_hi), (2, 4));
        assert_eq!(u[1].fetch_lo, 1); // pulled in the close left neighbor for left-align context
    }

    #[test]
    fn fetches_boundary_indel_across_gap_wider_than_pad() {
        // idx1(pos 10) and idx2(pos 2000) are 1990bp apart (> pad); unit0 must STILL
        // fetch idx2 because a boundary indel there can left-align into unit0's range.
        // This test FAILS under the old anchor (positions[own_hi-1]=pos 10, so
        // 2000-10=1990 > 5 => old fetch_hi stays 2); it passes only when fetch_hi
        // anchors on the ownership boundary positions[own_hi]=pos 2000.
        let pos = vec![0, 10, 2000, 2010];
        let u = eq(&pos, 2, 5);
        assert_eq!((u[0].own_lo, u[0].own_hi), (0, 2));
        assert_eq!(u[0].fetch_hi, 3); // fetches the boundary variant idx2 despite the wide gap
    }

    #[test]
    fn empty_in_empty_out() {
        assert!(plan_pgen_units_by_bytes(&[], &[], 4, 0, 5).is_empty());
    }

    fn eq(pos: &[u32], k: usize, pad: u32) -> Vec<PgenUnit> {
        plan_pgen_units_by_bytes(pos, &vec![1; pos.len()], k, 0, pad)
    }

    fn owned(u: &[PgenUnit]) -> Vec<(usize, usize)> {
        u.iter().map(|u| (u.own_lo, u.own_hi)).collect()
    }

    #[test]
    fn one_huge_record_gets_its_own_unit() {
        let pos: Vec<u32> = (0..5).map(|i| i * 1000).collect();
        let u = plan_pgen_units_by_bytes(&pos, &[1, 1, 1000, 1, 1], 3, 0, 5);
        assert_eq!(owned(&u), vec![(0, 2), (2, 3), (3, 5)]);
    }

    #[test]
    fn equal_bytes_give_equal_counts() {
        let pos: Vec<u32> = (0..12).map(|i| i * 1000).collect();
        let u = plan_pgen_units_by_bytes(&pos, &[64; 12], 4, 0, 5);
        assert_eq!(owned(&u), vec![(0, 3), (3, 6), (6, 9), (9, 12)]);
    }

    #[test]
    fn skewed_bytes_balance_bytes_not_counts() {
        // 8 cheap records then 4 expensive ones: equal bytes => the expensive
        // tail is split finer than the cheap head.
        let pos: Vec<u32> = (0..12).map(|i| i * 1000).collect();
        let mut b = vec![1u64; 8];
        b.extend([100; 4]);
        let u = plan_pgen_units_by_bytes(&pos, &b, 2, 0, 5);
        assert_eq!(owned(&u), vec![(0, 10), (10, 12)]);
    }

    #[test]
    fn by_bytes_covers_range_without_gaps() {
        let pos: Vec<u32> = (0..257).map(|i| i * 3).collect();
        let b: Vec<u64> = (0..257u64).map(|i| (i * 7919) % 300).collect();
        for k in [1, 2, 7, 64, 257, 1000] {
            for target in [0, 500, 5000] {
                let u = plan_pgen_units_by_bytes(&pos, &b, k, target, 6);
                assert_eq!(u.first().unwrap().own_lo, 0);
                assert_eq!(u.last().unwrap().own_hi, 257);
                for (i, w) in u.iter().enumerate() {
                    assert_eq!(w.ordinal, i);
                    assert!(w.own_lo < w.own_hi, "empty unit k={k} t={target}");
                    assert!(w.fetch_lo <= w.own_lo && w.own_hi <= w.fetch_hi);
                }
                for w in u.windows(2) {
                    assert_eq!(w[0].own_hi, w[1].own_lo);
                }
            }
        }
    }

    #[test]
    fn target_unit_bytes_raises_the_unit_count() {
        let pos: Vec<u32> = (0..100).map(|i| i * 1000).collect();
        let u = plan_pgen_units_by_bytes(&pos, &[10; 100], 2, 100, 5);
        assert_eq!(u.len(), 10);
    }

    #[test]
    fn all_zero_bytes_still_splits() {
        let pos: Vec<u32> = (0..6).map(|i| i * 1000).collect();
        let u = plan_pgen_units_by_bytes(&pos, &[0; 6], 3, 0, 5);
        assert_eq!(owned(&u), vec![(0, 2), (2, 4), (4, 6)]);
    }
}
