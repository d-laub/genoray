//! Per-(site, chunk) sparse/dense routing rule (spec §5.4).
//!
//! Sparse cost is `count * b_idx` bits, where `b_idx` is the bit width of a
//! site index in the chunk. Dense cost is one bit per haplotype in the chunk.
//! A site is routed dense iff dense is strictly cheaper; ties go sparse.

/// Bit width of a site index in a chunk with `n_sites` sites:
/// `max(1, ceil(log2(n_sites)))`.
#[inline]
pub fn site_index_width(n_sites: u32) -> u32 {
    if n_sites <= 2 {
        1
    } else {
        32 - (n_sites - 1).leading_zeros()
    }
}

/// `true` iff a site with `count` calls (carriers or missing) is cheaper to
/// store as a dense bit row over `n_haps` haplotypes than as `count` sparse
/// site indices. Ties go sparse.
#[inline]
pub fn route_dense(count: u32, n_sites_in_chunk: u32, n_haps: u32) -> bool {
    let b_idx = site_index_width(n_sites_in_chunk);
    (n_haps as u64) < count as u64 * b_idx as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_ties_go_sparse() {
        // n_sites = 1000 -> b_idx = 10; h = c * 10 is a tie.
        for c in 1..200u32 {
            assert!(!route_dense(c, 1000, c * 10), "c={c}");
            assert!(route_dense(c, 1000, c * 10 - 1), "c={c}");
        }
        // b_idx floor of 1 for tiny chunks.
        assert!(!route_dense(4, 1, 4));
        assert!(route_dense(5, 1, 4));
    }

    #[test]
    fn route_x_zero_sparse() {
        assert!(!route_dense(0, 10, 1024));
        assert!(!route_dense(0, 0, 0));
    }

    #[test]
    fn site_index_width_is_ceil_log2() {
        assert_eq!(site_index_width(0), 1);
        assert_eq!(site_index_width(1), 1);
        assert_eq!(site_index_width(2), 1);
        assert_eq!(site_index_width(3), 2);
        assert_eq!(site_index_width(4), 2);
        assert_eq!(site_index_width(5), 3);
        assert_eq!(site_index_width(1024), 10);
        assert_eq!(site_index_width(1025), 11);
        assert_eq!(site_index_width(u32::MAX), 32);
    }
}
