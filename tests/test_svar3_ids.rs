// SVAR3 contig-stable site ids (`ContigReader3::query_batch_ids`, the
// GenVarLoader batch query): ids agree with `query_hap`'s calls, with the
// union of the callset site lists, across callsets of an appended store, for
// duplicate atoms and continuation rows; cell order and the internal cell
// sort do not change the output; a corrupt site-id map is an error.

mod common;

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use common::{OwnedRecord, append_svar3_store, build_svar3_store};
use genoray_core::svar3::chunk::Class;
use genoray_core::svar3::layout::Paths3;
use genoray_core::svar3::meta::Meta3;
use genoray_core::svar3::reader::{BatchIds, ContigReader3, HapOut, IdsQuery, Overlap};
use genoray_core::svar3::site_ids::SiteKey;
use genoray_core::svar3::sitelist::SiteListLayout;
use proptest::prelude::*;
use tempfile::tempdir;

const BASES: [u8; 4] = [b'A', b'C', b'T', b'G'];
const CHROM: &str = "chr1";

fn names(prefix: &str, n: usize) -> Vec<String> {
    (0..n).map(|i| format!("{prefix}{i}")).collect()
}

fn rec(pos: i64, r: &[u8], a: &[u8], gt: Vec<i32>) -> OwnedRecord {
    OwnedRecord {
        pos,
        ref_allele: r.to_vec(),
        alt: a.to_vec(),
        gt,
    }
}

fn store_of(
    dir: &Path,
    prefix: &str,
    n_samples: usize,
    tile: u32,
    block: u32,
    recs: &[OwnedRecord],
) -> (std::path::PathBuf, Meta3) {
    let names = names(prefix, n_samples);
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let d = dir.join(prefix);
    fs::create_dir_all(&d).unwrap();
    build_svar3_store(&d, CHROM, &names, 2, tile, block, recs)
}

/// Every callset's `(pos, class, key, dup)` rows, and their sorted union:
/// the id definition, computed straight from the site lists.
fn union_sites(store: &Path, meta: &Meta3) -> (Vec<Vec<SiteKey>>, Vec<SiteKey>) {
    let p = Paths3::new(store, CHROM);
    let mut per = Vec::new();
    let mut all = BTreeSet::new();
    for cs in 0..meta.callsets.len() {
        let mut rows = Vec::new();
        for class in [Class::Snp, Class::Indel] {
            let b = fs::read(p.callset_sites_bin(cs, class)).unwrap();
            let (pos, key) = SiteListLayout::parse(&b).unwrap().view(&b).decode_all();
            let mut dup = 0;
            for i in 0..pos.len() {
                dup = if i > 0 && pos[i - 1] == pos[i] && key[i - 1] == key[i] {
                    dup + 1
                } else {
                    0
                };
                rows.push((pos[i], class as u8, key[i], dup));
            }
        }
        all.extend(rows.iter().copied());
        per.push(rows);
    }
    (per, all.into_iter().collect())
}

fn cell<'a>(off: &[u64], v: &'a [u32], i: usize) -> &'a [u32] {
    &v[off[i] as usize..off[i + 1] as usize]
}

/// `(pos, class, key)` of `ids` from the reader's site table.
fn sites_of(r: &ContigReader3, ids: &[u32]) -> Vec<(u32, u8, u32)> {
    let t = r.site_columns(ids).unwrap();
    assert_eq!(t.site_id, ids);
    (0..ids.len())
        .map(|j| (t.pos[j], t.class[j], t.key[j]))
        .collect()
}

/// `(pos, class, ilen, ALT)` of `ids`: the store-independent identity of a
/// site (LUT keys differ between stores).
fn alleles_of(r: &ContigReader3, ids: &[u32]) -> Vec<(u32, u8, i32, Vec<u8>)> {
    let t = r.site_columns(ids).unwrap();
    (0..ids.len())
        .map(|j| {
            let class = if t.class[j] == 0 {
                Class::Snp
            } else {
                Class::Indel
            };
            let (ilen, alt) = r.alt_of(class, t.key[j]).unwrap();
            (t.pos[j], t.class[j], ilen, alt.bytes().to_vec())
        })
        .collect()
}

/// Check `out` against `query_hap` cell by cell, plus the subset contract.
fn check_ids(
    r: &ContigReader3,
    cells: &[(u32, u32)],
    regions: &[(u32, u32)],
    overlap: Overlap,
    out: &BatchIds,
) {
    let mut scratch = HapOut::default();
    assert_eq!(out.cell_offsets.len(), cells.len() + 1);
    assert_eq!(out.missing_offsets.len(), cells.len() + 1);
    for (i, &(reg, hap)) in cells.iter().enumerate() {
        let (qs, qe) = regions[reg as usize];
        r.query_hap_overlap(hap, qs, qe, true, overlap, &mut scratch)
            .unwrap();
        let want_c: Vec<(u32, u8, u32)> = scratch
            .calls
            .iter()
            .map(|c| (c.pos, c.class as u8, c.key))
            .collect();
        let want_m: Vec<(u32, u8, u32)> = scratch
            .missing
            .iter()
            .map(|c| (c.pos, c.class as u8, c.key))
            .collect();
        let ids = cell(&out.cell_offsets, &out.call_site, i);
        assert_eq!(sites_of(r, ids), want_c, "calls of cell {i}");
        // Within a cell, ids follow the call order, which is id order.
        assert!(ids.windows(2).all(|w| w[0] < w[1]), "cell {i}: {ids:?}");
        let m = cell(&out.missing_offsets, &out.missing_site, i);
        assert_eq!(sites_of(r, m), want_m, "missing of cell {i}");
    }
    if let Some(s) = &out.subset {
        let ids = &s.sites.site_id;
        assert!(ids.windows(2).all(|w| w[0] < w[1]));
        let referenced: BTreeSet<u32> = out
            .call_site
            .iter()
            .chain(&out.missing_site)
            .copied()
            .collect();
        assert_eq!(ids.iter().copied().collect::<BTreeSet<_>>(), referenced);
        assert_eq!(s.sites, r.site_columns(ids).unwrap());
        assert_eq!(s.call_local.len(), out.call_site.len());
        for (j, &l) in s.call_local.iter().enumerate() {
            assert_eq!(ids[l as usize], out.call_site[j]);
        }
        for (j, &l) in s.missing_local.iter().enumerate() {
            assert_eq!(ids[l as usize], out.missing_site[j]);
        }
    }
}

/// The site table is the sorted union of the site lists, and every row of
/// every callset maps back to its INFO row.
fn check_table(r: &ContigReader3, store: &Path, meta: &Meta3) {
    let (per, union) = union_sites(store, meta);
    let n = r.n_site_ids().unwrap();
    assert_eq!(n, union.len() as u64);
    let t = r.site_table(0..n).unwrap();
    let got: Vec<(u32, u8, u32)> = (0..n as usize)
        .map(|j| (t.pos[j], t.class[j], t.key[j]))
        .collect();
    let want: Vec<(u32, u8, u32)> = union.iter().map(|u| (u.0, u.1, u.2)).collect();
    assert_eq!(got, want);
    for (j, u) in union.iter().enumerate() {
        let dl = if u.1 == 0 {
            0
        } else {
            svar2_codec::deletion_len(u.2)
        };
        assert_eq!(t.del_len[j], dl);
    }
    for (cs, rows) in per.iter().enumerate() {
        // INFO rows are the callset's SNP rows, then its indel rows: the
        // order `union_sites` lists them in.
        for (info_row, site) in rows.iter().enumerate() {
            let id = union.binary_search(site).unwrap() as u32;
            assert_eq!(r.site_info_row(cs, id).unwrap(), Some(info_row));
        }
        for (id, site) in union.iter().enumerate() {
            if !rows.contains(site) {
                assert_eq!(r.site_info_row(cs, id as u32).unwrap(), None);
            }
        }
    }
    assert!(r.site_table(0..n + 1).is_err());
}

fn all_cells(n_regions: usize, n_haps: u32) -> Vec<(u32, u32)> {
    let mut cells = Vec::new();
    for reg in 0..n_regions as u32 {
        for h in 0..n_haps {
            cells.push((reg, h));
        }
    }
    cells
}

/// Run every option combination and check each; sorted and unsorted cell
/// processing (and a shuffled cell order) agree.
fn check_store(r: &ContigReader3, regions: &[(u32, u32)], n_haps: u32) {
    let cells = all_cells(regions.len(), n_haps);
    for overlap in [Overlap::Variant, Overlap::Pos] {
        let q = |sort_cells, want_missing, subset| IdsQuery {
            want_missing,
            overlap,
            subset,
            sort_cells,
        };
        let full = r
            .query_batch_ids(&cells, regions, q(true, true, true))
            .unwrap();
        check_ids(r, &cells, regions, overlap, &full);
        let unsorted = r
            .query_batch_ids(&cells, regions, q(false, true, true))
            .unwrap();
        assert_eq!(unsorted, full);
        let bare = r
            .query_batch_ids(&cells, regions, q(true, false, false))
            .unwrap();
        assert_eq!(bare.cell_offsets, full.cell_offsets);
        assert_eq!(bare.call_site, full.call_site);
        assert!(bare.missing_site.is_empty());
        assert!(bare.missing_offsets.iter().all(|&o| o == 0));
        assert!(bare.subset.is_none());
        // Reversed cells: cell i of the result is cell n-1-i of `full`.
        let rev: Vec<(u32, u32)> = cells.iter().rev().copied().collect();
        let back = r
            .query_batch_ids(&rev, regions, q(true, true, false))
            .unwrap();
        for i in 0..cells.len() {
            let j = cells.len() - 1 - i;
            assert_eq!(
                cell(&back.cell_offsets, &back.call_site, i),
                cell(&full.cell_offsets, &full.call_site, j)
            );
            assert_eq!(
                cell(&back.missing_offsets, &back.missing_site, i),
                cell(&full.missing_offsets, &full.missing_site, j)
            );
        }
    }
}

/// Random atomized records as in test_svar3_query (SNP / DEL / INS, some
/// crossing tiles, some long insertions), positions in `[0, 200)`.
fn arb_records(n_haps: usize) -> impl Strategy<Value = Vec<OwnedRecord>> {
    let gt = prop_oneof![5 => Just(0i32), 3 => Just(1i32), 2 => Just(-1i32)];
    proptest::collection::vec(
        (
            0u8..3,
            0usize..4,
            1usize..4,
            proptest::collection::vec(0usize..4, 1..30),
            proptest::collection::vec(gt, n_haps..=n_haps),
            prop_oneof![1 => Just(0u32), 3 => 1u32..25],
        ),
        1..12,
    )
    .prop_map(|specs| {
        let mut pos = 0i64;
        let mut out = Vec::new();
        for (kind, anchor, snp_shift, mut tail, gt, gap) in specs {
            pos += gap as i64;
            if tail.last() == Some(&anchor) {
                *tail.last_mut().unwrap() = (anchor + 1) % 4;
            }
            let b0 = BASES[anchor];
            let tail: Vec<u8> = tail.iter().map(|&x| BASES[x]).collect();
            let (ref_allele, alt) = match kind {
                0 => (vec![b0], vec![BASES[(anchor + snp_shift) % 4]]),
                1 => ([&[b0][..], &tail].concat(), vec![b0]),
                _ => (vec![b0], [&[b0][..], &tail].concat()),
            };
            let dup = out
                .iter()
                .any(|r: &OwnedRecord| r.pos == pos && r.ref_allele == ref_allele && r.alt == alt);
            if !dup {
                out.push(rec(pos, &ref_allele, &alt, gt));
            }
        }
        out
    })
}

fn regions() -> impl Strategy<Value = Vec<(u32, u32)>> {
    proptest::collection::vec((0u32..320, 0u32..160), 3).prop_map(|v| {
        let mut r: Vec<(u32, u32)> = v.into_iter().map(|(s, l)| (s, s + l)).collect();
        r.push((0, u32::MAX));
        r
    })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, ..ProptestConfig::default() })]

    /// Single-callset store: ids match `query_hap`, the site lists, and the
    /// subset contract, for every option combination.
    #[test]
    fn ids_random_single_store(
        tile in prop_oneof![Just(8u32), Just(64u32)],
        block in prop_oneof![Just(2u32), Just(4u32)],
        (n, recs) in (1usize..=6).prop_flat_map(|n| (Just(n), arb_records(2 * n))),
        regions in regions(),
    ) {
        let dir = tempdir().unwrap();
        let (store, meta) = store_of(dir.path(), "a", n, tile, block, &recs);
        let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
        check_table(&r, &store, &meta);
        check_store(&r, &regions, 2 * n as u32);
    }

    /// Appended store: the same checks, and a site both callsets list has
    /// one id, which names the same site the single-callset stores report.
    #[test]
    fn ids_random_appended_store(
        tile in prop_oneof![Just(8u32), Just(64u32)],
        (na, a) in (1usize..=3).prop_flat_map(|n| (Just(n), arb_records(2 * n))),
        (nb, b) in (1usize..=3).prop_flat_map(|n| (Just(n), arb_records(2 * n))),
        regions in regions(),
    ) {
        let dir = tempdir().unwrap();
        let (store, mut meta) = store_of(dir.path(), "a", na, tile, 2, &a);
        let bn = names("b", nb);
        let bn: Vec<&str> = bn.iter().map(|s| s.as_str()).collect();
        append_svar3_store(dir.path(), "b", &store, &mut meta, CHROM, &bn, &b);
        prop_assert!(Paths3::new(&store, CHROM).site_ids_bin(2).exists());
        let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
        check_table(&r, &store, &meta);
        let n_haps = 2 * (na + nb) as u32;
        check_store(&r, &regions, n_haps);

        // Single-callset stores of each part report the same sites per hap.
        let (sa, ma) = store_of(dir.path(), "sa", na, tile, 2, &a);
        let (sb, mb) = store_of(dir.path(), "sb", nb, tile, 2, &b);
        let ra = ContigReader3::open(&sa, CHROM, &ma).unwrap();
        let rb = ContigReader3::open(&sb, CHROM, &mb).unwrap();
        let cells = all_cells(regions.len(), n_haps);
        let q = IdsQuery { want_missing: true, ..IdsQuery::default() };
        let got = r.query_batch_ids(&cells, &regions, q).unwrap();
        let ca = all_cells(regions.len(), 2 * na as u32);
        let cb = all_cells(regions.len(), 2 * nb as u32);
        let oa = ra.query_batch_ids(&ca, &regions, q).unwrap();
        let ob = rb.query_batch_ids(&cb, &regions, q).unwrap();
        for (i, &(reg, h)) in cells.iter().enumerate() {
            let (single, o, j) = if h < 2 * na as u32 {
                (&ra, &oa, reg as usize * 2 * na + h as usize)
            } else {
                (&rb, &ob, reg as usize * 2 * nb + (h as usize - 2 * na))
            };
            prop_assert_eq!(
                alleles_of(&r, cell(&got.cell_offsets, &got.call_site, i)),
                alleles_of(single, cell(&o.cell_offsets, &o.call_site, j))
            );
            prop_assert_eq!(
                alleles_of(&r, cell(&got.missing_offsets, &got.missing_site, i)),
                alleles_of(single, cell(&o.missing_offsets, &o.missing_site, j))
            );
        }
    }
}

/// A site both callsets list (at the same dup ordinal) has one id from
/// either callset's haps; sites only one lists get their own ids.
#[test]
fn shared_sites_share_ids() {
    let dir = tempdir().unwrap();
    let a = vec![
        rec(10, b"C", b"G", vec![1, 0]),
        rec(30, b"ACCC", b"A", vec![0, 1]),
        rec(50, b"A", b"T", vec![1, 1]),
    ];
    let b = vec![
        rec(10, b"C", b"G", vec![0, 1]),
        rec(30, b"ACCC", b"A", vec![1, 0]),
        rec(40, b"G", b"A", vec![1, 0]),
    ];
    let (store, mut meta) = store_of(dir.path(), "a", 1, 16, 2, &a);
    append_svar3_store(dir.path(), "b", &store, &mut meta, CHROM, &["t0"], &b);
    let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
    assert_eq!(r.n_site_ids().unwrap(), 4);
    let cells: Vec<(u32, u32)> = (0..4).map(|h| (0, h)).collect();
    let out = r
        .query_batch_ids(&cells, &[(0, 100)], IdsQuery::default())
        .unwrap();
    let ids: Vec<&[u32]> = (0..4)
        .map(|i| cell(&out.cell_offsets, &out.call_site, i))
        .collect();
    // Union: 10 SNP (0), 30 DEL (1), 40 SNP (2), 50 SNP (3).
    assert_eq!(ids, vec![&[0, 3][..], &[1, 3], &[1, 2], &[0]]);
    assert_eq!(r.hap_callset(0), 0);
    assert_eq!(r.hap_callset(2), 1);
    assert_eq!(r.site_info_row(1, 2).unwrap(), Some(1));
    assert_eq!(r.site_info_row(0, 2).unwrap(), None);
    assert_eq!(r.site_info_row(1, 1).unwrap(), Some(2));
}

/// Sites in the contig's last tile (the test contig is 1_000_000 bp; the
/// last site is its last base), shared and not, including a deletion that
/// runs to the end; regions reaching past the contig (to `u32::MAX`).
#[test]
fn sites_in_last_tile() {
    let dir = tempdir().unwrap();
    let a = vec![
        rec(999_950, b"C", b"G", vec![1, 0]),
        rec(999_990, b"ACCCCCCCC", b"A", vec![0, 1]),
        rec(999_999, b"A", b"T", vec![1, 1]),
    ];
    let b = vec![
        rec(999_950, b"C", b"G", vec![0, 1]),
        rec(999_985, b"G", b"A", vec![1, 0]),
        rec(999_999, b"A", b"T", vec![0, 1]),
        rec(999_999, b"A", b"AGG", vec![1, 0]),
    ];
    let (store, mut meta) = store_of(dir.path(), "a", 1, 16, 2, &a);
    let regions = [
        (999_900u32, 1_000_000u32),
        (999_999, u32::MAX),
        (0, u32::MAX),
        (999_991, 999_995),
    ];
    let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
    check_store(&r, &regions, 2);
    check_table(&r, &store, &meta);
    append_svar3_store(dir.path(), "b", &store, &mut meta, CHROM, &["t0"], &b);
    let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
    assert_eq!(r.n_site_ids().unwrap(), 5);
    check_store(&r, &regions, 4);
    check_table(&r, &store, &meta);
    let t = r.site_table(0..5).unwrap();
    assert_eq!(t.pos, vec![999_950, 999_985, 999_990, 999_999, 999_999]);
}

/// Duplicate atoms (two records atomizing to the same `(pos, key)`) are two
/// sites with distinct ids, in both a single and an appended store.
#[test]
fn duplicate_atoms_get_distinct_ids() {
    let dir = tempdir().unwrap();
    let recs = vec![
        rec(3, b"A", b"C", vec![1, 0]),
        rec(3, b"A", b"C", vec![0, 1]),
        rec(8, b"ACCCCCCCCCCCC", b"A", vec![1, 0]),
        rec(8, b"ACCCCCCCCCCCC", b"A", vec![0, 1]),
    ];
    let (store, mut meta) = store_of(dir.path(), "a", 1, 10, 2, &recs);
    let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
    assert_eq!(r.n_site_ids().unwrap(), 4);
    let regions = [(0u32, 100u32), (12, 13)];
    let cells = all_cells(2, 2);
    let q = IdsQuery {
        subset: true,
        ..IdsQuery::default()
    };
    let out = r.query_batch_ids(&cells, &regions, q).unwrap();
    check_ids(&r, &cells, &regions, Overlap::Variant, &out);
    assert_eq!(cell(&out.cell_offsets, &out.call_site, 0), &[0, 2]);
    assert_eq!(cell(&out.cell_offsets, &out.call_site, 1), &[1, 3]);
    // [12, 13) is in the deletion's second tile: continuation rows carry
    // their original's id.
    assert_eq!(cell(&out.cell_offsets, &out.call_site, 2), &[2]);
    assert_eq!(cell(&out.cell_offsets, &out.call_site, 3), &[3]);
    check_table(&r, &store, &meta);

    append_svar3_store(
        dir.path(),
        "b",
        &store,
        &mut meta,
        CHROM,
        &["t0"],
        &recs[..3],
    );
    let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
    // The appended callset lists both (3, C) atoms (dups 0 and 1: ids 0
    // and 1) and the deletion once (dup 0: id 2), so the union is unchanged.
    assert_eq!(r.n_site_ids().unwrap(), 4);
    let cells = all_cells(2, 4);
    let out = r.query_batch_ids(&cells, &regions, q).unwrap();
    check_ids(&r, &cells, &regions, Overlap::Variant, &out);
    assert_eq!(cell(&out.cell_offsets, &out.call_site, 2), &[0, 2]);
    assert_eq!(cell(&out.cell_offsets, &out.call_site, 3), &[1]);
    check_table(&r, &store, &meta);

    // Callset 1's forward entries for its two (3, C) atoms (after the
    // header and callset 0's 2 SNP + 2 indel rows) pointed at the other
    // duplicate's id: same (pos, key), other dup, so Err.
    let path = Paths3::new(&store, CHROM).site_ids_bin(2);
    let good = fs::read(&path).unwrap();
    let at = 24 + 16 * 2 + 4 * 4;
    let id =
        |b: &[u8], k: usize| u32::from_le_bytes(b[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
    assert_eq!((id(&good, 0), id(&good, 1)), (0, 1));
    for (k, v) in [(0usize, 1u32), (1, 0)] {
        let mut c = good.clone();
        c[at + 4 * k..at + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
        fs::write(&path, &c).unwrap();
        let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
        assert!(
            r.query_batch_ids(&cells, &regions, q).is_err(),
            "entry {k} -> {v}"
        );
    }
    fs::write(&path, &good).unwrap();
}

/// A corrupt or mismatched site-id map fails `open`; byte flips never
/// panic; a multi-callset store without its map still serves every other
/// query, and `query_batch_ids` returns `Err`.
#[test]
fn corrupt_site_id_map() {
    let dir = tempdir().unwrap();
    let a = vec![
        rec(10, b"C", b"G", vec![1, 0]),
        rec(30, b"ACCC", b"A", vec![0, -1]),
    ];
    let b = vec![
        rec(10, b"C", b"G", vec![0, 1]),
        rec(40, b"G", b"A", vec![1, 0]),
    ];
    let (store, mut meta) = store_of(dir.path(), "a", 1, 16, 2, &a);
    append_svar3_store(dir.path(), "b", &store, &mut meta, CHROM, &["t0"], &b);
    let path = Paths3::new(&store, CHROM).site_ids_bin(2);
    let good = fs::read(&path).unwrap();
    let cells = all_cells(1, 4);
    let regions = [(0u32, 100u32)];
    let q = IdsQuery {
        want_missing: true,
        subset: true,
        ..IdsQuery::default()
    };
    let want = ContigReader3::open(&store, CHROM, &meta)
        .unwrap()
        .query_batch_ids(&cells, &regions, q)
        .unwrap();

    fs::write(&path, &good[..good.len() - 8]).unwrap();
    assert!(ContigReader3::open(&store, CHROM, &meta).is_err());
    let mut bad = good.clone();
    bad[0] ^= 1;
    fs::write(&path, &bad).unwrap();
    assert!(ContigReader3::open(&store, CHROM, &meta).is_err());

    // Map sections: header (24 B + 16 B per callset), forward map (u32 per
    // row), padding, sources (u64 per id).
    let n_cs = meta.callsets.len();
    let rows: u64 = (0..2 * n_cs)
        .map(|k| u64::from_le_bytes(good[24 + 8 * k..32 + 8 * k].try_into().unwrap()))
        .sum();
    let fwd = 24 + 16 * n_cs..24 + 16 * n_cs + 4 * rows as usize;
    // A forward entry set to another valid id is caught (the id's source
    // names another site).
    for k in 0..rows as usize {
        for id in 0..3u32 {
            let at = fwd.start + 4 * k;
            if good[at..at + 4] == id.to_le_bytes() {
                continue;
            }
            let mut c = good.clone();
            c[at..at + 4].copy_from_slice(&id.to_le_bytes());
            fs::write(&path, &c).unwrap();
            let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
            assert!(
                r.query_batch_ids(&cells, &regions, q).is_err(),
                "forward entry {k} set to {id}"
            );
        }
    }
    for i in 0..good.len() {
        for flip in [0x01u8, 0x80, 0xFF] {
            let mut c = good.clone();
            c[i] ^= flip;
            fs::write(&path, &c).unwrap();
            if let Ok(r) = ContigReader3::open(&store, CHROM, &meta) {
                let got = r.query_batch_ids(&cells, &regions, q);
                if fwd.contains(&i) {
                    // A changed forward entry is never a silently wrong id.
                    assert!(got.is_err(), "forward byte {i} ^ {flip:#x}");
                } else if let Ok(got) = got {
                    // Elsewhere (sources, padding) an Ok answer is right.
                    assert_eq!(got, want, "byte {i} ^ {flip:#x}");
                }
                let _ = r.n_site_ids().and_then(|n| r.site_table(0..n));
                let _ = r.site_info_row(1, 1);
            }
        }
    }

    fs::remove_file(&path).unwrap();
    let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
    assert!(r.query_batch_ids(&cells, &regions, q).is_err());
    assert!(r.n_site_ids().is_err());
    assert!(r.query_batch(&cells, &regions, true).is_ok());

    fs::write(&path, &good).unwrap();
    let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
    assert_eq!(r.query_batch_ids(&cells, &regions, q).unwrap(), want);
}

/// The long-allele LUT view is the mmapped files, and `advise_chunks_random`
/// leaves results unchanged.
#[test]
fn lut_view_and_advice() {
    let dir = tempdir().unwrap();
    let long: Vec<u8> = [&b"A"[..], &[b'C'; 40]].concat();
    let recs = vec![
        rec(5, b"A", &long, vec![1, 0]),
        rec(9, b"A", b"G", vec![0, 1]),
    ];
    let (store, meta) = store_of(dir.path(), "a", 1, 16, 2, &recs);
    let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let v = r.long_allele_lut().unwrap();
    assert_eq!(v.n_rows(), 1);
    assert_eq!(v.offset(0), Some(0));
    assert_eq!(v.offset(2), None);
    assert_eq!(v.get(1), None);
    assert_eq!(v.get(0), Some(&long[..]));
    let p = Paths3::new(&store, CHROM);
    assert_eq!(v.alleles, &fs::read(p.long_alleles_bin()).unwrap()[..]);
    assert_eq!(
        v.offsets_le,
        &fs::read(p.long_allele_offsets_bin()).unwrap()[..]
    );

    let cells = all_cells(1, 2);
    let before = r
        .query_batch_ids(&cells, &[(0, 50)], IdsQuery::default())
        .unwrap();
    r.advise_chunks_random(true).unwrap();
    let after = r
        .query_batch_ids(&cells, &[(0, 50)], IdsQuery::default())
        .unwrap();
    r.advise_chunks_random(false).unwrap();
    assert_eq!(before, after);

    // Offsets past the alleles: Err, never a bad slice. [0, 0] is valid
    // (an empty allele) and stays in bounds.
    let offs = fs::read(p.long_allele_offsets_bin()).unwrap();
    for v in [10_000u64, 0] {
        let mut c = offs.clone();
        c[8..16].copy_from_slice(&v.to_le_bytes());
        fs::write(p.long_allele_offsets_bin(), &c).unwrap();
        let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
        if v == 0 {
            assert_eq!(r.long_allele_lut().unwrap().get(0), Some(&[][..]));
        } else {
            assert!(r.long_allele_lut().is_err());
        }
    }
}
