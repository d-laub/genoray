// SVAR3 dense marker slab (`ContigReader3::dense_slab`): proptest against a
// brute-force oracle built from `query_hap` (decode) output, hand-checked
// codes and precedence, and corrupt-store errors.

mod common;

use std::fs;
use std::path::Path;

use common::{OwnedRecord, build_svar3_store};
use genoray_core::svar3::layout::Paths3;
use genoray_core::svar3::meta::Meta3;
use genoray_core::svar3::reader::{
    ContigReader3, HapOut, ReadError, SLAB_ALT, SLAB_GAP, SLAB_MISSING, SLAB_REF, SLAB_UNKNOWN,
    SlabLayout, slab_rank,
};
use proptest::prelude::*;
use tempfile::tempdir;

const BASES: [u8; 4] = [b'A', b'C', b'T', b'G'];
const CHROM: &str = "chr1";

fn store_of(
    dir: &Path,
    n_samples: usize,
    tile: u32,
    block: u32,
    recs: &[OwnedRecord],
) -> (std::path::PathBuf, Meta3) {
    let names: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    build_svar3_store(dir, CHROM, &names, 2, tile, block, recs)
}

fn rec(pos: i64, r: &[u8], a: &[u8], gt: Vec<i32>) -> OwnedRecord {
    OwnedRecord {
        pos,
        ref_allele: r.to_vec(),
        alt: a.to_vec(),
        gt,
    }
}

/// The oracle: the code of `hap` at marker `p` from the decode of the 1-bp
/// region `[p, p + 1)` (variant overlap, with no-calls), combined by
/// [`slab_rank`]:
/// - a SNP call (necessarily at `p`): ALT if its base is `allele` (or
///   `allele` is `None`), else UNKNOWN;
/// - a deletion call anchored before `p` (so `p` is a removed base): GAP;
///   an indel call anchored at `p` keeps the anchor: nothing;
/// - any no-call record overlapping `[p, p + 1)`: MISSING.
fn oracle_code(reader: &ContigReader3, hap: u32, p: u32, allele: Option<u8>) -> u8 {
    let mut code = SLAB_REF;
    let mut put = |c: u8| {
        if slab_rank(c) > slab_rank(code) {
            code = c;
        }
    };
    let mut scratch = HapOut::default();
    reader.query_hap(hap, p, p + 1, true, &mut scratch).unwrap();
    for c in &scratch.calls {
        if c.ilen == 0 {
            assert_eq!(c.pos, p);
            let base = c.alt.bytes()[0];
            put(match allele {
                Some(a) if a != base => SLAB_UNKNOWN,
                _ => SLAB_ALT,
            });
        } else if c.ilen < 0 && c.pos < p {
            put(SLAB_GAP);
        }
    }
    if !scratch.missing.is_empty() {
        put(SLAB_MISSING);
    }
    code
}

fn at(layout: SlabLayout, n: usize, h: usize, i: usize, j: usize) -> usize {
    match layout {
        SlabLayout::Site => i * h + j,
        SlabLayout::Hap => j * n + i,
    }
}

/// Random atomized records as in `test_svar3_query.rs`: SNP, DEL (up to 29
/// bp, crossing tiles at T = 8) or INS, about a quarter sharing the
/// previous position; each hap 1 / 0 / -1.
fn arb_store_records(n_haps: usize) -> impl Strategy<Value = Vec<OwnedRecord>> {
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
        1..14,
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
                out.push(OwnedRecord {
                    pos,
                    ref_allele,
                    alt,
                    gt,
                });
            }
        }
        out
    })
}

type Case = (
    u32,
    u32,
    usize,
    Vec<OwnedRecord>,
    Vec<u32>,
    Vec<usize>,
    Option<Vec<usize>>,
);

/// (tile, block, samples, records, marker candidates, hap picks, allele
/// picks). Markers are a sorted, deduplicated set drawn over and past the
/// records (so many sit on record positions, some on deleted bases, some
/// past the last tile); haps are drawn with repeats, in any order.
fn arb_case() -> impl Strategy<Value = Case> {
    (
        prop_oneof![Just(8u32), Just(64u32)],
        prop_oneof![Just(2u32), Just(4u32)],
        1usize..=8,
    )
        .prop_flat_map(|(t, b, n_samples)| {
            (
                Just(t),
                Just(b),
                Just(n_samples),
                arb_store_records(n_samples * 2),
                proptest::collection::vec(0u32..400, 0..60),
                proptest::collection::vec(0usize..1000, 0..12),
                proptest::option::of(proptest::collection::vec(0usize..4, 60)),
            )
        })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 48, ..ProptestConfig::default() })]

    #[test]
    fn slab_matches_decode_oracle(
        (tile, block, n_samples, recs, marks, picks, allele_picks) in arb_case()
    ) {
        let dir = tempdir().unwrap();
        let (store, meta) = store_of(dir.path(), n_samples, tile, block, &recs);
        let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
        let n_haps = reader.n_haps() as usize;

        // Markers: the drawn positions plus every record's POS and the base
        // after it (a deletion's first removed base), sorted and unique.
        let mut pos: Vec<u32> = marks;
        for r in &recs {
            pos.push(r.pos as u32);
            pos.push(r.pos as u32 + 1);
        }
        pos.sort_unstable();
        pos.dedup();
        let alleles: Option<Vec<u8>> = allele_picks
            .map(|a| (0..pos.len()).map(|i| BASES[a[i % a.len()]]).collect());
        let haps: Vec<u32> = if picks.is_empty() {
            (0..n_haps as u32).collect()
        } else {
            picks.iter().map(|&p| (p % n_haps) as u32).collect()
        };
        let (n, h) = (pos.len(), haps.len());
        let mut want = [vec![0u8; n * h], vec![0u8; n * h]];
        for (k, layout) in [SlabLayout::Site, SlabLayout::Hap].into_iter().enumerate() {
            for (i, &p) in pos.iter().enumerate() {
                for (j, &hap) in haps.iter().enumerate() {
                    let a = alleles.as_ref().map(|a| a[i]);
                    want[k][at(layout, n, h, i, j)] =
                        oracle_code(&reader, hap, p, a);
                }
            }
            // Pre-filled garbage must be overwritten.
            let mut got = vec![7u8; n * h];
            reader
                .dense_slab(&pos, alleles.as_deref(), &haps, layout, &mut got)
                .unwrap();
            prop_assert_eq!(&got, &want[k], "layout {:?} pos {:?} haps {:?}", layout, pos, haps);
        }
    }
}

/// T = 100. Hap 0 carries a DEL anchored at 150 removing [151, 411) (copied
/// into tiles 2..4 as continuation rows); hap 2 is a no-call for it.
/// Markers on the anchor, inside every tile it reaches, at its last removed
/// base and just past it.
#[test]
fn gap_across_tiles_and_missing_span() {
    let dir = tempdir().unwrap();
    let mut del = vec![b'A'];
    del.extend(std::iter::repeat_n(b'C', 260));
    let recs = vec![rec(150, &del, b"A", vec![1, 0, -1, 0])];
    let (store, meta) = store_of(dir.path(), 2, 100, 2, &recs);
    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let pos = [150u32, 151, 199, 200, 305, 410, 411];
    let haps = [0u32, 1, 2, 3];
    let mut got = vec![0u8; pos.len() * haps.len()];
    reader
        .dense_slab(&pos, None, &haps, SlabLayout::Hap, &mut got)
        .unwrap();
    let row = |j: usize| &got[j * pos.len()..(j + 1) * pos.len()];
    let (r, g, m) = (SLAB_REF, SLAB_GAP, SLAB_MISSING);
    assert_eq!(row(0), &[r, g, g, g, g, g, r]);
    assert_eq!(row(1), &[r; 7]);
    // A no-call deletion is MISSING over its whole reference span,
    // anchor included (decode's variant overlap of [p, p + 1)).
    assert_eq!(row(2), &[m, m, m, m, m, m, r]);
    assert_eq!(row(3), &[r; 7]);
}

/// Precedence GAP > UNKNOWN > ALT > MISSING > REF, and the allele rule.
/// Hap 0: DEL at 10 removing [11, 14) plus SNP G at 12 (GAP wins); SNP C
/// at 20. Hap 1: SNP T at 12; no-call on the INS at 20 but SNP C called
/// (ALT beats MISSING). Hap 2: no-call on the DEL (MISSING over [10, 14))
/// but SNP T called at 12 (ALT, or UNKNOWN when alleles name G, beats
/// MISSING). Hap 3: INS at 20 only (the anchor stays REF).
#[test]
fn codes_and_precedence() {
    let dir = tempdir().unwrap();
    let recs = vec![
        rec(10, b"ACCC", b"A", vec![1, 0, -1, 0]),
        rec(12, b"C", b"G", vec![1, 0, 0, 0]),
        rec(12, b"C", b"T", vec![0, 1, 1, 0]),
        rec(20, b"A", b"C", vec![1, 1, 0, 0]),
        rec(20, b"A", b"AGG", vec![0, -1, 0, 1]),
    ];
    let (store, meta) = store_of(dir.path(), 2, 8, 4, &recs);
    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let pos = [10u32, 12, 20];
    let haps = [0u32, 1, 2, 3];
    let mut got = vec![0u8; 12];
    let (r, a, m, u, g) = (SLAB_REF, SLAB_ALT, SLAB_MISSING, SLAB_UNKNOWN, SLAB_GAP);

    // alleles = None: any SNP is ALT.
    reader
        .dense_slab(&pos, None, &haps, SlabLayout::Site, &mut got)
        .unwrap();
    assert_eq!(&got[0..4], &[r, r, m, r], "pos 10");
    assert_eq!(&got[4..8], &[g, a, a, r], "pos 12");
    assert_eq!(&got[8..12], &[a, a, r, r], "pos 20");

    // alleles G / C: T at 12 is UNKNOWN (beats hap 2's MISSING).
    reader
        .dense_slab(&pos, Some(b"AGC"), &haps, SlabLayout::Site, &mut got)
        .unwrap();
    assert_eq!(&got[4..8], &[g, u, u, r], "pos 12 alleles");
    assert_eq!(&got[8..12], &[a, a, r, r], "pos 20 alleles");
    reader
        .dense_slab(&pos, Some(b"ATG"), &haps, SlabLayout::Site, &mut got)
        .unwrap();
    assert_eq!(&got[4..8], &[g, a, a, r], "pos 12 alleles T");
    assert_eq!(&got[8..12], &[u, u, r, r], "pos 20 alleles G");

    for c in [r, a, m, u, g] {
        assert!(slab_rank(c) <= slab_rank(g));
    }
    assert!(slab_rank(u) > slab_rank(a) && slab_rank(a) > slab_rank(m));
    assert!(slab_rank(m) > slab_rank(r));
}

/// Empty markers / haps, markers past the last tile, a selection in any
/// order with repeats.
#[test]
fn empty_and_absent() {
    let dir = tempdir().unwrap();
    let recs = vec![rec(5, b"A", b"C", vec![1, 0, 0, 1])];
    let (store, meta) = store_of(dir.path(), 2, 10, 2, &recs);
    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let mut empty: Vec<u8> = Vec::new();
    reader
        .dense_slab(&[], None, &[0, 1], SlabLayout::Site, &mut empty)
        .unwrap();
    reader
        .dense_slab(&[1, 2], None, &[], SlabLayout::Hap, &mut empty)
        .unwrap();
    let mut got = vec![9u8; 4 * 3];
    reader
        .dense_slab(
            &[4, 5, 6, 1_000_000],
            None,
            &[3, 0, 3],
            SlabLayout::Site,
            &mut got,
        )
        .unwrap();
    let (r, a) = (SLAB_REF, SLAB_ALT);
    assert_eq!(got, vec![r, r, r, a, a, a, r, r, r, r, r, r]);
}

fn read_u32s(p: &Path) -> Vec<u32> {
    fs::read(p)
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_u64s(p: &Path) -> Vec<u64> {
    fs::read(p)
        .unwrap()
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Corrupt hap_index entries of block 0's chunk give `ReadError::Corrupt`
/// for slabs reading haps 0 or 1, never a panic; block 1's haps (lazy
/// per-hap validation) still read.
#[test]
fn corrupt_hap_run_is_err() {
    let dir = tempdir().unwrap();
    let recs = vec![
        rec(5, b"A", b"C", vec![1, 0, 0, 1]),
        rec(6, b"A", b"C", vec![1, 0, 0, 0]),
        rec(7, b"A", b"C", vec![1, 0, 0, 0]),
        rec(8, b"A", b"C", vec![0, 1, 1, 0]),
    ];
    let (store, meta) = store_of(dir.path(), 2, 100, 2, &recs);
    let p = Paths3::new(&store, CHROM);
    let (offs, lens) = (
        read_u64s(&p.chunk_offset_bin()),
        read_u32s(&p.chunk_len_bin()),
    );
    assert_eq!(read_u32s(&p.block_ntiles_bin()), vec![1, 1]);
    assert!(lens[0] > 0);
    let mut all = fs::read(p.chunks_bin()).unwrap();
    // Header: `hap_index` (offset, len) at byte 48; its head is 16 bytes
    // (3 totals, 3 widths, 1 pad), then the records. Set every record bit
    // to one: hap 0's entries exceed the totals.
    let o = offs[0] as usize;
    let hi_off = o + u32::from_le_bytes(all[o + 48..o + 52].try_into().unwrap()) as usize;
    let hi_len = u32::from_le_bytes(all[o + 52..o + 56].try_into().unwrap()) as usize;
    for b in &mut all[hi_off + 16..hi_off + hi_len] {
        *b = 0xff;
    }
    fs::write(p.chunks_bin(), &all).unwrap();

    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let pos = [5u32, 6, 7, 8];
    let mut got = vec![0u8; 4];
    // Twice: a failed validation must not mark the hap validated (the
    // per-(row, hap) memo), and a memoized clean hap must still read.
    for round in 0..2 {
        for hap in [0u32, 1] {
            let e = reader
                .dense_slab(&pos, None, &[hap], SlabLayout::Site, &mut got)
                .expect_err(&format!("round {round} hap {hap}"));
            assert!(matches!(e, ReadError::Corrupt(_)), "hap {hap}: {e}");
        }
        reader
            .dense_slab(&pos, None, &[2, 3], SlabLayout::Hap, &mut vec![0u8; 8])
            .unwrap();
    }
}

/// Multi-callset store (`append`): a site in one callset's site list but
/// not another's is unknown for the other callset's haps (spec §5.2), and
/// reads MISSING there, over the site's whole span, like a no-call of it.
/// A site both callsets list reads normally; a different site at the same
/// position counts per site (MISSING from the other's, plus its own call).
/// Callset A = haps 0..4 (s0, s1), callset B = haps 4..6 (t0).
#[test]
fn appended_callset_unknown_is_missing() {
    for (tile, block) in [(8u32, 2u32), (16, 4), (1000, 8)] {
        let dir = tempdir().unwrap();
        let a_recs = vec![
            rec(10, b"C", b"G", vec![1, 0, 0, 0]),
            rec(30, b"ACCC", b"A", vec![0, 1, 0, 0]),
            rec(50, b"A", b"T", vec![1, 0, 0, 0]),
            rec(70, b"A", b"C", vec![1, 0, 0, 0]),
        ];
        let b_recs = vec![
            rec(50, b"A", b"T", vec![0, 1]),
            rec(70, b"A", b"G", vec![1, 0]),
            rec(80, b"GTTT", b"G", vec![0, 1]),
            rec(90, b"G", b"A", vec![1, 0]),
        ];
        let (store, mut meta) =
            build_svar3_store(dir.path(), CHROM, &["s0", "s1"], 2, tile, block, &a_recs);
        common::append_svar3_store(dir.path(), "b", &store, &mut meta, CHROM, &["t0"], &b_recs);
        assert_eq!(meta.callsets.len(), 2);
        let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
        let pos = [10u32, 30, 31, 32, 50, 70, 90, 200];
        let haps = [0u32, 1, 2, 3, 4, 5];
        let mut got = vec![9u8; pos.len() * haps.len()];
        reader
            .dense_slab(&pos, None, &haps, SlabLayout::Hap, &mut got)
            .unwrap();
        let (r, a, m, g) = (SLAB_REF, SLAB_ALT, SLAB_MISSING, SLAB_GAP);
        let want: [[u8; 8]; 6] = [
            //10 30 31 32 50 70 90 200
            [a, r, r, r, a, a, m, r],
            [r, r, g, g, r, m, m, r],
            [r, r, r, r, r, m, m, r],
            [r, r, r, r, r, m, m, r],
            [m, m, m, m, r, a, a, r],
            [m, m, m, m, a, m, r, r],
        ];
        for (j, w) in want.iter().enumerate() {
            assert_eq!(
                &got[j * pos.len()..(j + 1) * pos.len()],
                w,
                "tile {tile} hap {j}"
            );
        }
        // alleles: 70 names G, so hap 0's C is UNKNOWN; hap 4's G is ALT.
        reader
            .dense_slab(
                &pos,
                Some(b"GAAAAGAA"),
                &[0, 4],
                SlabLayout::Site,
                &mut got[..16],
            )
            .unwrap();
        assert_eq!(
            &got[10..12],
            &[SLAB_UNKNOWN, a],
            "tile {tile} alleles at 70"
        );
        // A selection of one callset's haps only still sees the other's sites.
        let mut one = vec![9u8; pos.len()];
        reader
            .dense_slab(&pos, None, &[5], SlabLayout::Site, &mut one)
            .unwrap();
        assert_eq!(&one, &want[5], "tile {tile} hap 5 alone");
        // Markers starting inside another callset's deletion (A's at 30,
        // B's at 80, both anchored before positions[0]): the max_del
        // look-back still finds them.
        for (pos, w) in [
            (
                [33u32, 34],
                [[r, r], [g, r], [r, r], [r, r], [m, r], [m, r]],
            ),
            (
                [83u32, 84],
                [[m, r], [m, r], [m, r], [m, r], [r, r], [g, r]],
            ),
        ] {
            let mut got = vec![9u8; 2 * haps.len()];
            reader
                .dense_slab(&pos, None, &haps, SlabLayout::Hap, &mut got)
                .unwrap();
            let want: Vec<u8> = w.iter().flatten().copied().collect();
            assert_eq!(got, want, "tile {tile} markers {pos:?}");
        }
    }
}
