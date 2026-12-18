// SVAR3 dense marker slab (`ContigReader3::dense_slab`): proptest against a
// brute-force oracle built from `query_hap` (decode) output, hand-checked
// codes and precedence, and corrupt-store errors.

mod common;

use std::fs;
use std::path::Path;

use common::{OwnedRecord, build_svar3_store, build_svar3_store_coded};
use genoray_core::svar3::layout::Paths3;
use genoray_core::svar3::meta::Meta3;
use genoray_core::svar3::reader::{
    ContigReader3, HapOut, ReadError, SLAB_ALT, SLAB_GAP, SLAB_MISSING, SLAB_REF, SLAB_UNKNOWN,
    SlabLayout, slab_rank,
};
use proptest::prelude::*;
use tempfile::tempdir;

const BASES: [u8; 4] = *b"ACTG";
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
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn read_u64s(p: &Path) -> Vec<u64> {
    fs::read(p)
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect()
}

/// Corrupt hap_index entries of block 0's chunk give `ReadError::Corrupt`
/// for slabs reading haps 0 or 1, never a panic; block 1's haps (lazy
/// per-hap validation) still read.
#[test]
fn corrupt_hap_run_is_err() {
    let dir = tempdir().unwrap();
    // Sites 5..8 are sparse (haps 0 and 1); the rest are pseudo-random dense
    // sites over 48-hap blocks, so every hap differs from the others, a hap
    // dictionary saves nothing, and the chunks stay legacy (a dictionary
    // chunk has no `hap_index` to corrupt).
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut recs: Vec<_> = (5..9i64)
        .map(|pos| {
            let mut gt = vec![0; 96];
            gt[if pos == 8 { 1 } else { 0 }] = 1;
            rec(pos, b"A", b"C", gt)
        })
        .collect();
    recs.extend((0..96i64).map(|i| {
        let gt = (0..96)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 33) & 1) as i32
            })
            .collect();
        rec(20 + i, b"A", b"C", gt)
    }));
    let (store, meta) = store_of(dir.path(), 48, 1000, 48, &recs);
    let p = Paths3::new(&store, CHROM);
    let (offs, lens) = (
        read_u64s(&p.chunk_offset_bin()),
        read_u32s(&p.chunk_len_bin()),
    );
    assert_eq!(read_u32s(&p.block_ntiles_bin()), vec![1, 1]);
    assert!(lens[0] > 0);
    let mut all = fs::read(p.chunks_bin()).unwrap();
    // Header: `hap_index` (offset, len) at byte 56; its head is 16 bytes
    // (3 totals, 3 widths, 1 pad), then the records. Set every record bit
    // to one: hap 0's entries exceed the totals.
    let o = offs[0] as usize;
    assert_eq!(all[o + 6] & 1, 0, "chunk must be legacy");
    let hi_off = o + u32::from_le_bytes(all[o + 56..o + 60].try_into().unwrap()) as usize;
    let hi_len = u32::from_le_bytes(all[o + 60..o + 64].try_into().unwrap()) as usize;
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
            .dense_slab(&pos, None, &[50, 51], SlabLayout::Hap, &mut [0u8; 8])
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

// ---------------------------------------------------------------------------
// Hap dictionary: `dense_slab` equals the legacy coding's.

/// The same calls written with every chunk forced to a dictionary (each
/// window size) and forced to the legacy coding read identically through
/// `dense_slab`: random markers (including between sites and inside
/// deletions), both layouts, random hap selections with repeats (more than
/// `SLAB_HAP_CHUNK` of them, so the selection is split across tasks), random
/// `alleles`.
#[test]
fn dict_dense_slab_equals_legacy() {
    use genoray_core::svar3::chunk::{HapCoding, chunk_uses_hap_dict};
    use genoray_core::svar3::hapdict::{MAX_LOG2_S, MIN_LOG2_S};
    let mut x = 0xD1B5_4A32_D192_ED03u64;
    let mut rnd = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) % n
    };
    // 90 samples = 180 haps in one block (> 128), copying 6 founders with
    // sparse flips, no-calls and a few indels.
    let (n_samples, n_haps) = (90usize, 180usize);
    let n_sites = 150i64;
    let founders: Vec<Vec<i32>> = (0..n_sites)
        .map(|_| (0..6).map(|_| (rnd(4) == 0) as i32).collect())
        .collect();
    let recs: Vec<OwnedRecord> = (0..n_sites)
        .map(|i| {
            let gt: Vec<i32> = (0..n_haps)
                .map(|h| match rnd(100) {
                    0 => -1,
                    1 => 1 - founders[i as usize][h % 6],
                    _ => founders[i as usize][h % 6],
                })
                .collect();
            let pos = 10 + 3 * i;
            if i % 11 == 5 {
                rec(pos, b"ACC", b"A", gt)
            } else {
                rec(pos, b"A", BASES[1 + (i % 3) as usize..][..1].as_ref(), gt)
            }
        })
        .collect();
    let names: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let dir = tempdir().unwrap();
    let mut readers = Vec::new();
    let codings = std::iter::once(HapCoding::Legacy)
        .chain((MIN_LOG2_S..=MAX_LOG2_S).map(|log2_s| HapCoding::Dict { log2_s }));
    for (j, coding) in codings.enumerate() {
        let d = dir.path().join(format!("s{j}"));
        fs::create_dir(&d).unwrap();
        let (store, meta) = build_svar3_store_coded(
            &d,
            CHROM,
            &names,
            2,
            200,
            n_haps as u32,
            &recs,
            Some(coding),
        );
        // The forced coding really is what is on disk, in every chunk.
        let p = Paths3::new(&store, CHROM);
        let (offs, lens) = (
            read_u64s(&p.chunk_offset_bin()),
            read_u32s(&p.chunk_len_bin()),
        );
        let all = fs::read(p.chunks_bin()).unwrap();
        let mut n_chunks = 0;
        for (&o, &l) in offs.iter().zip(&lens).filter(|(_, l)| **l > 0) {
            n_chunks += 1;
            let bytes = &all[o as usize..o as usize + l as usize];
            assert_eq!(
                chunk_uses_hap_dict(bytes),
                coding != HapCoding::Legacy,
                "{coding:?}"
            );
        }
        assert!(n_chunks > 1, "needs several tiles");
        readers.push(ContigReader3::open(&store, CHROM, &meta).unwrap());
    }
    let max_pos = 10 + 3 * n_sites as u32 + 6;
    let mut seen = [false; 256];
    for case in 0..40 {
        let mut pos: Vec<u32> = (0..1 + rnd(120))
            .map(|_| rnd(max_pos as u64) as u32)
            .collect();
        pos.sort_unstable();
        pos.dedup();
        let alleles: Option<Vec<u8>> =
            (case % 2 == 0).then(|| pos.iter().map(|_| BASES[rnd(4) as usize]).collect());
        let haps: Vec<u32> = (0..1 + rnd(300))
            .map(|_| rnd(n_haps as u64) as u32)
            .collect();
        for layout in [SlabLayout::Site, SlabLayout::Hap] {
            let mut want = vec![0u8; pos.len() * haps.len()];
            readers[0]
                .dense_slab(&pos, alleles.as_deref(), &haps, layout, &mut want)
                .unwrap();
            want.iter().for_each(|&c| seen[c as usize] = true);
            for (r, log2_s) in readers[1..].iter().zip(MIN_LOG2_S..=MAX_LOG2_S) {
                let mut got = vec![0xAAu8; want.len()];
                r.dense_slab(&pos, alleles.as_deref(), &haps, layout, &mut got)
                    .unwrap();
                assert!(got == want, "case {case} log2_s {log2_s} {layout:?}");
            }
        }
    }
    for code in [SLAB_ALT, SLAB_MISSING, SLAB_GAP, SLAB_REF] {
        assert!(seen[code as usize], "code {code} never read");
    }
}

/// Every single-byte corruption of a dictionary chunk's first window's
/// patterns reads the same on every call (the decoded-pattern cache never
/// holds a pattern its decode rejected, nor changes a result), errs rather
/// than panics, and at least one such corruption errs.
#[test]
fn dict_corrupt_pattern_reads_same_every_call() {
    use genoray_core::svar3::chunk::{HapCoding, chunk_uses_hap_dict};
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) % n
    };
    let (n_samples, n_haps) = (40usize, 80usize);
    let founders: Vec<Vec<i32>> = (0..40)
        .map(|_| (0..5).map(|_| (rnd(3) == 0) as i32).collect())
        .collect();
    let recs: Vec<OwnedRecord> = (0..40i64)
        .map(|i| {
            let gt = (0..n_haps)
                .map(|h| match rnd(60) {
                    0 => -1,
                    1 => 1 - founders[i as usize][h % 5],
                    _ => founders[i as usize][h % 5],
                })
                .collect();
            rec(10 + 2 * i, b"A", b"C", gt)
        })
        .collect();
    let names: Vec<String> = (0..n_samples).map(|i| format!("s{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let dir = tempdir().unwrap();
    let (store, meta) = build_svar3_store_coded(
        dir.path(),
        CHROM,
        &names,
        2,
        1000,
        n_haps as u32,
        &recs,
        Some(HapCoding::Dict { log2_s: 3 }),
    );
    let p = Paths3::new(&store, CHROM);
    let o = read_u64s(&p.chunk_offset_bin())[0] as usize;
    let clean = fs::read(p.chunks_bin()).unwrap();
    assert!(chunk_uses_hap_dict(&clean[o..]));
    // `hap_runs` (offset, length) at header byte 64; window 0's block starts
    // it: `w_ix` (6 bits), `w_k` (6), `U` (`w_k`), the id column, the
    // pattern index, then the patterns, up to window 1's block (the second
    // `hap_index` entry).
    let rd = |at: usize| u32::from_le_bytes(clean[at..at + 4].try_into().unwrap()) as usize;
    let runs = o + rd(o + 64);
    let end = runs + rd(o + rd(o + 56) + 4);
    let head = u64::from_le_bytes(clean[runs..runs + 8].try_into().unwrap());
    let (w_ix, w_k) = ((head & 63) as usize, (head >> 6 & 63) as usize);
    let u = (head >> 12) as usize & ((1 << w_k) - 1);
    let pats = runs + (12 + w_k + n_haps * w_k + u * w_ix) / 8;
    assert!(pats < end, "window 0 has patterns");

    let pos: Vec<u32> = (0..8).map(|i| 10 + 2 * i).collect();
    let haps: Vec<u32> = (0..n_haps as u32).collect();
    let read = |r: &ContigReader3, haps: &[u32]| {
        let mut got = vec![0u8; pos.len() * haps.len()];
        r.dense_slab(&pos, None, haps, SlabLayout::Hap, &mut got)
            .map(|()| got)
            .map_err(|e| e.to_string())
    };
    let mut n_err = 0;
    for at in pats..end {
        for flip in [0xFFu8, 0x55] {
            let mut bad = clean.clone();
            bad[at] ^= flip;
            fs::write(p.chunks_bin(), &bad).unwrap();
            let r = ContigReader3::open(&store, CHROM, &meta).unwrap();
            // A few haps first (fills part of the cache), then all, twice.
            let first = read(&r, &haps[..3]);
            let all = read(&r, &haps);
            assert_eq!(read(&r, &haps[..3]), first, "byte {at} ^ {flip:#x}");
            assert_eq!(read(&r, &haps), all, "byte {at} ^ {flip:#x}");
            n_err += all.is_err() as usize;
        }
    }
    assert!(n_err > 0, "no corruption was caught");
    fs::write(p.chunks_bin(), &clean).unwrap();
}
