// SVAR3 read core (`svar3::reader::ContigReader3`): random-store oracle,
// cross-tile deletion dedup (decision 9), empty / short-block chunks, and the
// mmapped long-allele LUT.

mod common;

use std::fs;
use std::path::Path;

use common::{OwnedRecord, build_svar3_store};
use genoray_core::svar3::layout::Paths3;
use genoray_core::svar3::meta::Meta3;
use genoray_core::svar3::reader::{
    AltRef, BatchOut3, Call, ContigReader3, HapOut, OpenOptions3, Overlap, ReadError,
};
use proptest::prelude::*;
use tempfile::tempdir;

const BASES: [u8; 4] = *b"ACTG";
const CHROM: &str = "chr1";

/// What one call means: (pos, ilen, ALT bytes). ALT is empty for a pure DEL.
type Expect = (u32, i32, Vec<u8>);

fn sample_names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("s{i}")).collect()
}

fn store_of(
    dir: &Path,
    n_samples: usize,
    tile: u32,
    block: u32,
    recs: &[OwnedRecord],
) -> (std::path::PathBuf, Meta3) {
    let names = sample_names(n_samples);
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    build_svar3_store(dir, CHROM, &names, 2, tile, block, recs)
}

fn as_expect(c: &Call) -> Expect {
    (c.pos, c.ilen, c.alt.bytes().to_vec())
}

fn rec_expect(r: &OwnedRecord) -> Expect {
    let ilen = r.alt.len() as i32 - r.ref_allele.len() as i32;
    let alt = if ilen < 0 { Vec::new() } else { r.alt.clone() };
    (r.pos as u32, ilen, alt)
}

fn del_len(r: &OwnedRecord) -> u64 {
    r.ref_allele.len().saturating_sub(r.alt.len()) as u64
}

/// Decision 9: a site overlaps `[qs, qe)` iff `pos < qe && pos + 1 + del_len > qs`.
fn overlaps(r: &OwnedRecord, qs: u32, qe: u32) -> bool {
    let p = r.pos as u64;
    p < qe as u64 && p + 1 + del_len(r) > qs as u64
}

/// (class rank, key) of every record, as the writer assigns them: SNP keys
/// are 2-bit codes; indel keys are svar2 keys, long insertions taking LUT
/// rows in stream order among the records the writer keeps (any carrier).
fn rec_keys(recs: &[OwnedRecord]) -> Vec<(u8, u32)> {
    let mut lut_row = 0u32;
    recs.iter()
        .map(|r| {
            let ilen = r.alt.len() as i32 - r.ref_allele.len() as i32;
            if ilen == 0 {
                (0, svar2_codec::encode_snp_2bit(r.alt[0]) as u32)
            } else if ilen < 0 {
                (1, svar2_codec::encode_pure_del(ilen))
            } else if r.alt.len() <= svar2_codec::MAX_INLINE_ALT_LEN {
                (1, svar2_codec::encode_alt_inline(&r.alt, ilen as u32))
            } else {
                let key = svar2_codec::encode_lookup(lut_row);
                if r.gt.contains(&1) {
                    lut_row += 1;
                }
                (1, key)
            }
        })
        .collect()
}

/// Brute force: (calls, missing) of `hap` in `[qs, qe)`, each sorted by
/// (pos, class, key) like the reader. Atoms with no carrier in the callset
/// are dropped by the writer (spec §5.2), so they contribute no missing
/// records either.
fn oracle(
    recs: &[OwnedRecord],
    keys: &[(u8, u32)],
    hap: usize,
    qs: u32,
    qe: u32,
) -> (Vec<Expect>, Vec<Expect>) {
    let (mut calls, mut missing) = (Vec::new(), Vec::new());
    for (r, &(class, key)) in recs.iter().zip(keys) {
        if !r.gt.contains(&1) || !overlaps(r, qs, qe) {
            continue;
        }
        let e = (r.pos as u32, class, key, rec_expect(r));
        match r.gt[hap] {
            1 => calls.push(e),
            -1 => missing.push(e),
            _ => {}
        }
    }
    let finish = |mut v: Vec<(u32, u8, u32, Expect)>| {
        v.sort_by_key(|e| (e.0, e.1, e.2));
        v.into_iter().map(|e| e.3).collect()
    };
    (finish(calls), finish(missing))
}

fn check_sorted(calls: &[Call]) {
    for w in calls.windows(2) {
        let a = (w[0].pos, w[0].class as u8, w[0].key);
        let b = (w[1].pos, w[1].class as u8, w[1].key);
        assert!(
            a <= b,
            "output not sorted by (pos, class, key): {a:?} > {b:?}"
        );
    }
}

/// Batch cell `i`'s calls (or missing) as `Expect`s.
fn batch_cell(out: &BatchOut3, i: usize, missing: bool) -> Vec<Expect> {
    let csr = if missing { &out.missing } else { &out.calls };
    (csr.offsets[i] as usize..csr.offsets[i + 1] as usize)
        .map(|j| {
            let a = csr.allele_offsets[j] as usize..csr.allele_offsets[j + 1] as usize;
            (csr.pos[j] as u32, csr.ilen[j], csr.alleles[a].to_vec())
        })
        .collect()
}

/// Random atomized records, about a quarter sharing the previous record's
/// position (so SNP/indel and key ties occur; exact duplicates are dropped):
/// SNP, DEL (up to 29 bp, so
/// it crosses tiles at T = 8) or INS (tail up to 29 bp, so some spill to the
/// LUT), each hap 1 / 0 / -1. The tail's last base differs from the anchor
/// so no record needs left-alignment.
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

fn arb_case() -> impl Strategy<Value = (u32, u32, usize, Vec<OwnedRecord>, Vec<(u32, u32)>)> {
    (
        prop_oneof![Just(8u32), Just(64u32)],
        prop_oneof![Just(2u32), Just(4u32)],
        1usize..=16,
    )
        .prop_flat_map(|(t, b, n_samples)| {
            (
                Just(t),
                Just(b),
                Just(n_samples),
                arb_store_records(n_samples * 2),
                proptest::collection::vec((0u32..320, 0u32..160), 4),
            )
        })
        .prop_map(|(t, b, n, recs, qs)| {
            let mut regions: Vec<(u32, u32)> = qs.into_iter().map(|(s, l)| (s, s + l)).collect();
            regions.push((0, u32::MAX));
            (t, b, n, recs, regions)
        })
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, ..ProptestConfig::default() })]

    #[test]
    fn oracle_random_store((tile, block, n_samples, recs, regions) in arb_case()) {
        let dir = tempdir().unwrap();
        let (store, meta) = store_of(dir.path(), n_samples, tile, block, &recs);
        let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
        let n_haps = (n_samples * 2) as u32;
        let keys = rec_keys(&recs);

        let mut out = HapOut::default();
        let mut cells = Vec::new();
        let mut expected = Vec::new();
        for (r, &(qs, qe)) in regions.iter().enumerate() {
            for hap in 0..n_haps {
                reader.query_hap(hap, qs, qe, true, &mut out).unwrap();
                check_sorted(&out.calls);
                check_sorted(&out.missing);
                // Exact order: the oracle sorts by (pos, class, key) too.
                let got_c: Vec<Expect> = out.calls.iter().map(as_expect).collect();
                let got_m: Vec<Expect> = out.missing.iter().map(as_expect).collect();
                let (exp_c, exp_m) = oracle(&recs, &keys, hap as usize, qs, qe);
                prop_assert_eq!(&got_c, &exp_c, "calls hap {} [{}, {})", hap, qs, qe);
                prop_assert_eq!(&got_m, &exp_m, "missing hap {} [{}, {})", hap, qs, qe);

                cells.push((r as u32, hap));
                expected.push((
                    out.calls.iter().map(as_expect).collect::<Vec<_>>(),
                    out.missing.iter().map(as_expect).collect::<Vec<_>>(),
                ));
            }
        }

        // query_batch = query_hap, cell by cell, in cell order.
        let batch = reader.query_batch(&cells, &regions, true).unwrap();
        prop_assert_eq!(batch.calls.offsets.len(), cells.len() + 1);
        for (i, (c, m)) in expected.iter().enumerate() {
            prop_assert_eq!(&batch_cell(&batch, i, false), c);
            prop_assert_eq!(&batch_cell(&batch, i, true), m);
        }
        // Reading in file order changes nothing, whatever the caller's order.
        let shuffled: Vec<(u32, u32)> = (0..cells.len())
            .rev()
            .step_by(2)
            .chain((0..cells.len()).step_by(3))
            .map(|i| cells[i])
            .collect();
        for missing in [false, true] {
            for overlap in [Overlap::Variant, Overlap::Pos] {
                prop_assert_eq!(
                    reader.query_batch_sorted(&shuffled, &regions, missing, &[], overlap).unwrap(),
                    reader.query_batch_overlap(&shuffled, &regions, missing, &[], overlap).unwrap()
                );
            }
        }
        // want_missing = false leaves the missing CSR empty.
        let batch = reader.query_batch(&cells, &regions, false).unwrap();
        prop_assert!(batch.missing.pos.is_empty());
        prop_assert_eq!(batch.missing.offsets.len(), cells.len() + 1);
        for (i, (c, _)) in expected.iter().enumerate() {
            prop_assert_eq!(&batch_cell(&batch, i, false), c);
        }
    }
}

/// Review Focus 1: T = 100, a DEL at 150 deleting 260 bp spans [150, 411)
/// and is copied into tiles 2, 3, 4. Every query reports it once, at 150.
#[test]
fn cross_tile_deletion_once() {
    let dir = tempdir().unwrap();
    let mut ref_allele = vec![b'A'];
    ref_allele.extend(std::iter::repeat_n(b'C', 260));
    let recs = vec![OwnedRecord {
        pos: 150,
        ref_allele,
        alt: vec![b'A'],
        gt: vec![1, 0, -1, 1],
    }];
    let (store, meta) = store_of(dir.path(), 2, 100, 2, &recs);
    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let mut out = HapOut::default();
    for (qs, qe) in [(0, 500), (120, 180), (260, 270), (399, 420), (300, 411)] {
        for hap in [0u32, 3] {
            reader.query_hap(hap, qs, qe, true, &mut out).unwrap();
            let got: Vec<Expect> = out.calls.iter().map(as_expect).collect();
            assert_eq!(got, vec![(150, -260, vec![])], "hap {hap} [{qs}, {qe})");
            assert!(out.missing.is_empty());
        }
        reader.query_hap(2, qs, qe, true, &mut out).unwrap();
        assert!(out.calls.is_empty());
        let got: Vec<Expect> = out.missing.iter().map(as_expect).collect();
        assert_eq!(got, vec![(150, -260, vec![])], "missing [{qs}, {qe})");
        reader.query_hap(1, qs, qe, true, &mut out).unwrap();
        assert!(out.calls.is_empty() && out.missing.is_empty());
    }
    // Empty regions strictly inside the deletion still match (decision 9,
    // as SVAR2), including on a tile boundary; at its start or end they don't.
    for q in [151, 200, 300, 410] {
        reader.query_hap(0, q, q, true, &mut out).unwrap();
        let got: Vec<Expect> = out.calls.iter().map(as_expect).collect();
        assert_eq!(got, vec![(150, -260, vec![])], "[{q}, {q})");
    }
    for q in [150, 411] {
        reader.query_hap(0, q, q, true, &mut out).unwrap();
        assert!(out.calls.is_empty(), "[{q}, {q})");
    }
    // Past the deletion's end.
    for (qs, qe) in [(411, 500), (0, 150), (100, 150)] {
        reader.query_hap(0, qs, qe, true, &mut out).unwrap();
        assert!(out.calls.is_empty(), "[{qs}, {qe})");
    }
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

fn le<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

/// An empty chunk (`chunk_len == 0`), a tile past every block's row count,
/// and a block whose `block_ntiles` is smaller than the queried tile (as an
/// append of a callset with fewer tiles would produce) all read as empty.
#[test]
fn empty_chunk_and_short_block() {
    let dir = tempdir().unwrap();
    // 2 samples, block = 2 haps: block 0 = s0, block 1 = s1. Tiles of 10 bp.
    let recs = vec![
        OwnedRecord {
            pos: 5,
            ref_allele: b"A".to_vec(),
            alt: b"C".to_vec(),
            gt: vec![1, 0, 0, 0], // tile 0: block 0 only -> block 1 empty chunk
        },
        OwnedRecord {
            pos: 25,
            ref_allele: b"G".to_vec(),
            alt: b"T".to_vec(),
            gt: vec![0, 1, 1, 0], // tile 2: both blocks
        },
    ];
    let (store, mut meta) = store_of(dir.path(), 2, 10, 2, &recs);
    let p = Paths3::new(&store, CHROM);
    assert_eq!(read_u32s(&p.block_ntiles_bin()), vec![3, 3]);
    let lens = read_u32s(&p.chunk_len_bin());
    assert_eq!(lens[3], 0, "block 1 tile 0 is an empty chunk");

    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let mut out = HapOut::default();
    reader.query_hap(2, 0, 10, true, &mut out).unwrap();
    assert!(out.calls.is_empty() && out.missing.is_empty());
    reader.query_hap(0, 0, 10, true, &mut out).unwrap();
    assert_eq!(out.calls.len(), 1);
    // Tiles past block_ntiles.
    reader.query_hap(0, 30, 1000, true, &mut out).unwrap();
    assert!(out.calls.is_empty());
    reader.query_hap(2, 20, 30, true, &mut out).unwrap();
    assert_eq!(out.calls.len(), 1);
    drop(reader);

    // Shorten block 1 to one tile: its rows 1, 2 are dropped from the index.
    let offs = read_u64s(&p.chunk_offset_bin());
    let (offs, lens) = (&offs[..4], &lens[..4]);
    fs::write(p.chunk_offset_bin(), le(offs, u64::to_le_bytes)).unwrap();
    fs::write(p.chunk_len_bin(), le(lens, u32::to_le_bytes)).unwrap();
    fs::write(p.block_ntiles_bin(), le(&[3u32, 1], u32::to_le_bytes)).unwrap();
    let crcs = read_u32s(&p.chunk_crc32_bin());
    fs::write(p.chunk_crc32_bin(), le(&crcs[..4], u32::to_le_bytes)).unwrap();
    let c = meta.committed.get_mut(CHROM).unwrap();
    c.chunk_offset = 8 * offs.len() as u64;
    c.chunk_len = 4 * lens.len() as u64;
    c.chunk_crc32 = Some(4 * lens.len() as u64);

    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let mut out = HapOut::default();
    for (qs, qe) in [(20, 30), (0, 30), (25, 26), (0, u32::MAX)] {
        reader.query_hap(2, qs, qe, true, &mut out).unwrap();
        assert!(
            out.calls.is_empty() && out.missing.is_empty(),
            "[{qs}, {qe})"
        );
    }
    // Block 0 is untouched.
    reader.query_hap(1, 20, 30, true, &mut out).unwrap();
    assert_eq!(
        out.calls.iter().map(as_expect).collect::<Vec<_>>(),
        vec![(25, 0, b"T".to_vec())]
    );
    let batch = reader
        .query_batch(&[(0, 2), (0, 1)], &[(0, 100)], false)
        .unwrap();
    assert_eq!(batch.calls.offsets, vec![0, 0, 1]);
}

/// A 20-bp ALT is past the 13-base inline limit: it decodes from the mmapped
/// LUT, alongside a short inline insertion.
#[test]
fn lut_allele() {
    let dir = tempdir().unwrap();
    let long_alt = b"ACGTTGCAACGTTGCAACGC".to_vec();
    assert_eq!(long_alt.len(), 20);
    let recs = vec![
        OwnedRecord {
            pos: 40,
            ref_allele: b"A".to_vec(),
            alt: long_alt.clone(),
            gt: vec![1, 0],
        },
        OwnedRecord {
            pos: 70,
            ref_allele: b"G".to_vec(),
            alt: b"GTTA".to_vec(),
            gt: vec![1, 1],
        },
    ];
    let (store, meta) = store_of(dir.path(), 1, 64, 2, &recs);
    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let mut out = HapOut::default();
    reader.query_hap(0, 0, 100, false, &mut out).unwrap();
    assert_eq!(out.calls.len(), 2);
    assert!(matches!(out.calls[0].alt, AltRef::Lut(_)));
    assert_eq!(as_expect(&out.calls[0]), (40, 19, long_alt.clone()));
    assert!(matches!(out.calls[1].alt, AltRef::Inline(..)));
    assert_eq!(as_expect(&out.calls[1]), (70, 3, b"GTTA".to_vec()));

    let batch = reader.query_batch(&[(0, 0)], &[(0, 100)], false).unwrap();
    assert_eq!(batch_cell(&batch, 0, false)[0], (40, 19, long_alt));
}

fn rec(pos: i64, r: &[u8], a: &[u8], gt: Vec<i32>) -> OwnedRecord {
    OwnedRecord {
        pos,
        ref_allele: r.to_vec(),
        alt: a.to_vec(),
        gt,
    }
}

/// Atoms sharing a position come back SNPs first, then by key, exactly as
/// the oracle orders them (deterministic companion to the proptest).
#[test]
fn same_position_tie_order() {
    let dir = tempdir().unwrap();
    let recs = vec![
        rec(10, b"A", b"ATTC", vec![1, 0]),
        rec(10, b"ACC", b"A", vec![1, 0]),
        rec(10, b"A", b"G", vec![1, -1]),
        rec(10, b"A", b"C", vec![1, 1]),
        rec(10, b"AC", b"A", vec![-1, 1]),
        rec(12, b"C", b"T", vec![1, 0]),
    ];
    let (store, meta) = store_of(dir.path(), 1, 8, 2, &recs);
    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let keys = rec_keys(&recs);
    let mut out = HapOut::default();
    for hap in 0..2u32 {
        for (qs, qe) in [(0, 100), (10, 11), (11, 13)] {
            reader.query_hap(hap, qs, qe, true, &mut out).unwrap();
            check_sorted(&out.calls);
            let (exp_c, exp_m) = oracle(&recs, &keys, hap as usize, qs, qe);
            let got_c: Vec<Expect> = out.calls.iter().map(as_expect).collect();
            let got_m: Vec<Expect> = out.missing.iter().map(as_expect).collect();
            assert_eq!(got_c, exp_c, "hap {hap} [{qs}, {qe})");
            assert_eq!(got_m, exp_m, "hap {hap} [{qs}, {qe})");
        }
    }
    reader.query_hap(0, 10, 11, false, &mut out).unwrap();
    let classes: Vec<u8> = out.calls.iter().map(|c| c.class as u8).collect();
    assert_eq!(classes, vec![0, 0, 1, 1]);
}

fn small_store(dir: &Path) -> (std::path::PathBuf, Meta3) {
    let recs = vec![
        rec(5, b"A", b"C", vec![1, 0, 0, 1]),
        rec(25, b"G", b"T", vec![0, 1, 1, 0]),
    ];
    store_of(dir, 2, 10, 2, &recs)
}

/// A reader fully validates each chunk once, then reuses the verdict: after
/// a chunk's dense count is broken in place, a fresh reader reports it but
/// one that already read the chunk skips the O(sites) check.
#[test]
fn chunk_validation_is_memoized_per_reader() {
    use std::io::{Seek, SeekFrom, Write};
    let dir = tempdir().unwrap();
    // Pseudo-random genotypes over 48-hap blocks: each site is carried by
    // about half of a block (dense), and every hap
    // differs from the others, so a hap dictionary saves nothing and the
    // chunks stay legacy (a dictionary chunk has no dense sites).
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let recs: Vec<_> = (0..100i64)
        .map(|i| {
            let gt = (0..48)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    ((x >> 33) & 1) as i32
                })
                .collect();
            rec(5 + i, b"A", b"C", gt)
        })
        .collect();
    let (store, meta) = store_of(dir.path(), 24, 1000, 48, &recs);
    let warm = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let want = warm.site_counts(0, 100).unwrap();
    assert!(!want.is_empty());

    // Lower a header dense count (u32 n_dense_c at byte 32, n_dense_m at
    // 36) that is at least 2, in place: the flag and rank sections stay
    // present (their layout depends only on count > 0), so only the
    // O(sites) popcount check sees it.
    let p = Paths3::new(&store, CHROM);
    let (offs, lens) = (
        read_u64s(&p.chunk_offset_bin()),
        read_u32s(&p.chunk_len_bin()),
    );
    let mut f = fs::OpenOptions::new()
        .write(true)
        .open(p.chunks_bin())
        .unwrap();
    let all = fs::read(p.chunks_bin()).unwrap();
    let mut hit = 0;
    for (&o, &l) in offs.iter().zip(&lens) {
        // Dictionary chunks reuse these header words for their scalars.
        if l == 0 || all[o as usize + 6] & 1 != 0 {
            continue;
        }
        for at in [o as usize + 32, o as usize + 36] {
            let n = u32::from_le_bytes(all[at..at + 4].try_into().unwrap());
            if n >= 2 {
                f.seek(SeekFrom::Start(at as u64)).unwrap();
                f.write_all(&(n - 1).to_le_bytes()).unwrap();
                hit += 1;
                break;
            }
        }
    }
    drop(f);
    assert!(hit > 0, "no chunk has 2+ dense sites of a kind");

    let cold = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let err = cold.site_counts(0, 100).unwrap_err();
    assert!(err.to_string().contains("corrupt"), "{err}");
    assert_eq!(warm.site_counts(0, 100).unwrap(), want);
}

/// Per-chunk CRC-32 (`chunk_crc32.bin`): written by every store, verified
/// only on request, once per chunk per reader; a mismatch names the
/// contig, block and tile; verification of a store without checksums is an
/// error.
#[test]
fn chunk_checksums() {
    use std::io::ErrorKind;
    let dir = tempdir().unwrap();
    let (store, meta) = small_store(dir.path());
    assert!(meta.has_chunk_checksum());
    let p = Paths3::new(&store, CHROM);
    let (offs, lens, crcs) = (
        read_u64s(&p.chunk_offset_bin()),
        read_u32s(&p.chunk_len_bin()),
        read_u32s(&p.chunk_crc32_bin()),
    );
    assert_eq!(crcs.len(), lens.len());
    let n_chunks = lens.iter().filter(|&&l| l > 0).count() as u64;
    assert!(n_chunks > 0);
    let verify = OpenOptions3::default().with_verify_checksums(true);
    let plain = ContigReader3::open(&store, CHROM, &meta).unwrap();
    assert!(plain.has_chunk_checksums());
    assert_eq!(plain.verify_checksums().unwrap(), n_chunks);
    let warm = ContigReader3::open_with(&store, CHROM, &meta, verify.clone()).unwrap();
    let want = warm.site_counts(0, 100).unwrap();

    // Flip one bit of the first record of the first non-empty chunk's site
    // table: structurally valid, so only the checksum sees it.
    let row = lens.iter().position(|&l| l > 0).unwrap();
    let mut all = fs::read(p.chunks_bin()).unwrap();
    let o = offs[row] as usize;
    let st = u32::from_le_bytes(all[o + 48..o + 52].try_into().unwrap()) as usize;
    all[o + st + 32] ^= 1;
    fs::write(p.chunks_bin(), &all).unwrap();

    // Off: no check (the flipped record just reads differently).
    let cold = ContigReader3::open(&store, CHROM, &meta).unwrap();
    assert!(cold.site_counts(0, 100).is_ok());
    // On: the first read of the chunk fails, naming where.
    let cold = ContigReader3::open_with(&store, CHROM, &meta, verify.clone()).unwrap();
    let err = cold.site_counts(0, 100).unwrap_err();
    let msg = err.to_string();
    assert!(matches!(err, ReadError::Corrupt(_)), "{msg}");
    assert!(
        msg.contains("checksum mismatch") && msg.contains("\"chr1\" block 0 tile"),
        "{msg}"
    );
    // A reader that verified the chunk before the damage does not rehash.
    assert_eq!(warm.site_counts(0, 100).unwrap(), want);
    // The full scan reports it whatever the open options.
    let err = plain.verify_checksums().unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidData);
    assert!(err.to_string().contains("checksum mismatch"), "{err}");

    // A store without the feature reads as before but cannot be verified.
    let mut old = meta.clone();
    old.features.optional.clear();
    old.committed.get_mut(CHROM).unwrap().chunk_crc32 = None;
    let r = ContigReader3::open(&store, CHROM, &old).unwrap();
    assert!(!r.has_chunk_checksums());
    assert_eq!(
        r.verify_checksums().unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let err = ContigReader3::open_with(&store, CHROM, &old, verify.clone()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    // The feature without its committed column is meta/file disagreement.
    let mut bad = meta.clone();
    bad.committed.get_mut(CHROM).unwrap().chunk_crc32 = None;
    let err = ContigReader3::open(&store, CHROM, &bad).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidData);
}

/// A zeroed `chunk_len` entry hides a chunk (the row reads as empty); with
/// verification on, its non-zero stored CRC catches that.
#[test]
fn chunk_checksum_catches_zeroed_len() {
    use std::io::ErrorKind;
    let dir = tempdir().unwrap();
    let (store, meta) = small_store(dir.path());
    let p = Paths3::new(&store, CHROM);
    let mut lens = read_u32s(&p.chunk_len_bin());
    let row = lens.iter().position(|&l| l > 0).unwrap();
    lens[row] = 0;
    let raw: Vec<u8> = lens.iter().flat_map(|l| l.to_le_bytes()).collect();
    fs::write(p.chunk_len_bin(), raw).unwrap();
    let verify = OpenOptions3::default().with_verify_checksums(true);

    // Off: the hidden chunk just reads as empty.
    let plain = ContigReader3::open(&store, CHROM, &meta).unwrap();
    assert!(plain.site_counts(0, 100).is_ok());
    // On: the empty row's stored CRC is not 0.
    let r = ContigReader3::open_with(&store, CHROM, &meta, verify.clone()).unwrap();
    let err = r.site_counts(0, 100).unwrap_err();
    let msg = err.to_string();
    assert!(matches!(err, ReadError::Corrupt(_)), "{msg}");
    assert!(msg.contains("checksum mismatch"), "{msg}");
    assert!(msg.contains("computed 0x00000000"), "{msg}");
    let err = plain.verify_checksums().unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidData);
    assert!(err.to_string().contains("checksum mismatch"), "{err}");
}

/// A chunk row reaching past the committed chunks.bin fails `open`, not a
/// later query.
#[test]
fn open_rejects_chunk_past_committed_end() {
    let dir = tempdir().unwrap();
    let (store, meta) = small_store(dir.path());
    assert!(ContigReader3::open(&store, CHROM, &meta).is_ok());

    // Committed length shorter than the last chunk's end.
    let mut short = meta.clone();
    short.committed.get_mut(CHROM).unwrap().chunks -= 8;
    let err = ContigReader3::open(&store, CHROM, &short).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // Corrupt offset entries: one overflowing offset + len, one at the end.
    let p = Paths3::new(&store, CHROM);
    let lens = read_u32s(&p.chunk_len_bin());
    let row = lens.iter().position(|&l| l > 0).unwrap();
    for bad in [u64::MAX, meta.committed[CHROM].chunks] {
        let mut offs = read_u64s(&p.chunk_offset_bin());
        offs[row] = bad;
        fs::write(p.chunk_offset_bin(), le(&offs, u64::to_le_bytes)).unwrap();
        let err = ContigReader3::open(&store, CHROM, &meta).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData, "offset {bad}");
    }
}

/// `block_ntiles.bin` must have exactly one entry per block.
#[test]
fn open_rejects_block_ntiles_count_mismatch() {
    let dir = tempdir().unwrap();
    let (store, meta) = small_store(dir.path());
    let p = Paths3::new(&store, CHROM);
    assert_eq!(read_u32s(&p.block_ntiles_bin()), vec![3, 3]);
    let offs = read_u64s(&p.chunk_offset_bin());
    let lens = read_u32s(&p.chunk_len_bin());

    // One entry short: drop block 1's entry and its index rows.
    fs::write(p.block_ntiles_bin(), le(&[3u32], u32::to_le_bytes)).unwrap();
    fs::write(p.chunk_offset_bin(), le(&offs[..3], u64::to_le_bytes)).unwrap();
    fs::write(p.chunk_len_bin(), le(&lens[..3], u32::to_le_bytes)).unwrap();
    let mut m = meta.clone();
    let c = m.committed.get_mut(CHROM).unwrap();
    (c.block_ntiles, c.chunk_offset, c.chunk_len) = (4, 24, 12);
    let err = ContigReader3::open(&store, CHROM, &m).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    // One entry too many.
    fs::write(p.block_ntiles_bin(), le(&[3u32, 3, 0], u32::to_le_bytes)).unwrap();
    fs::write(p.chunk_offset_bin(), le(&offs, u64::to_le_bytes)).unwrap();
    fs::write(p.chunk_len_bin(), le(&lens, u32::to_le_bytes)).unwrap();
    let mut m = meta.clone();
    m.committed.get_mut(CHROM).unwrap().block_ntiles = 12;
    let err = ContigReader3::open(&store, CHROM, &m).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

/// Set the all-ones pattern in entry `e` of the packed column whose 16-byte
/// header is at `at` (`base u32, width u8, pad[3], len u32, pad[4]`, then
/// LSB-first words). Returns the column's byte length.
fn set_entry_ones(b: &mut [u8], at: usize, k: usize, h: usize) -> bool {
    // `hap_index`: 16-byte head (3 u32 totals, 3 u8 widths, pad), then one
    // record per hap of the three entries (`sc`, `sm`, `dv`), LSB-first.
    let w: Vec<usize> = b[at + 12..at + 15].iter().map(|&x| x as usize).collect();
    let stride: usize = w.iter().sum();
    let lo = h * stride + w[..k].iter().sum::<usize>();
    for i in lo..lo + w[k] {
        b[at + 16 + i / 8] |= 1 << (i % 8);
    }
    w[k] > 0
}

/// Corrupt hap runs are `Err(ReadError::Corrupt)` from `query_hap`,
/// `query_hap_fields` and `query_batch`, not a panic (a panic fails this
/// test; the Python layer's quiet panic hook would hide it). In every chunk
/// of block 0 (haps 0 and 1), `hap_index` entry 1 of `sc_start` and
/// `sm_start` (hap 0's end, hap 1's start) is set to all ones, past the
/// column total. Block 1 (haps 2 and 3) is untouched and still reads.
#[test]
fn corrupt_hap_index_is_err_not_panic() {
    let dir = tempdir().unwrap();
    // One tile per block. Hap 0 carries sites 5..8, hap 1 site 8 (so block
    // 0's `sc_start` is [0, 3, 4], wider than 1 bit: entry 1 can exceed the
    // total; with 1-bit entries all-ones could be a valid prefix sum).
    // Hap 0 carries sites 5..8 and hap 1 site 8 (the only sparse calls: block
    // 0's `sc_start` is [0, 3, 4, ..], wider than 1 bit, so entry 1 can exceed
    // the total). The other sites are pseudo-random, dense, over 48-hap
    // blocks: every hap differs from the others, so a hap dictionary saves
    // nothing and the chunks stay legacy (a dictionary chunk has no
    // `hap_index` to corrupt).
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
    let mut all = fs::read(p.chunks_bin()).unwrap();
    let mut n_bad = 0;
    for (&o, &l) in offs.iter().zip(&lens).take(1) {
        if l == 0 {
            continue;
        }
        // Header: `hap_index` (offset, len) at byte 56.
        let o = o as usize;
        assert_eq!(all[o + 6] & 1, 0, "chunk must be legacy");
        let at = o + u32::from_le_bytes(all[o + 56..o + 60].try_into().unwrap()) as usize;
        for k in 0..2 {
            // A width-0 column has no bits to set (nothing corrupted).
            n_bad += set_entry_ones(&mut all, at, k, 1) as usize;
        }
    }
    assert!(n_bad > 0, "store needs sparse calls to corrupt");
    fs::write(p.chunks_bin(), &all).unwrap();

    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let mut out = HapOut::default();
    for hap in [0u32, 1] {
        let e = reader.query_hap(hap, 0, 100, true, &mut out);
        let e = e.expect_err(&format!("hap {hap}"));
        assert!(matches!(e, ReadError::Corrupt(_)), "hap {hap}: {e}");
        assert!(e.to_string().contains("chunk row"), "{e}");
        let e = reader.query_hap_fields(hap, 0, 100, false, &[], &mut out);
        let e = e.expect_err(&format!("hap {hap}"));
        assert!(matches!(e, ReadError::Corrupt(_)), "hap {hap}: {e}");
        let e = reader.query_batch(&[(0, hap)], &[(0, 100)], true);
        let e = e.err().unwrap_or_else(|| panic!("hap {hap}"));
        assert!(matches!(e, ReadError::Corrupt(_)), "hap {hap}: {e}");
        // The new entry points read the same runs: same guarantee.
        let e = reader.query_hap_overlap(hap, 0, 100, false, Overlap::Pos, &mut out);
        let e = e.expect_err(&format!("pos hap {hap}"));
        assert!(matches!(e, ReadError::Corrupt(_)), "hap {hap}: {e}");
        let e = reader.region_ilen(hap, 0, 100, &mut out);
        let e = e.expect_err(&format!("ilen hap {hap}"));
        assert!(matches!(e, ReadError::Corrupt(_)), "hap {hap}: {e}");
        let e = reader.region_ilen_batch(&[(0, hap)], &[(0, 100)]);
        let e = e.err().unwrap_or_else(|| panic!("ilen batch hap {hap}"));
        assert!(matches!(e, ReadError::Corrupt(_)), "hap {hap}: {e}");
    }
    reader.query_hap(50, 0, 100, true, &mut out).unwrap();
    reader.query_batch(&[(0, 51)], &[(0, 100)], true).unwrap();
    reader.region_ilen(50, 0, 100, &mut out).unwrap();
    reader.region_ilen_batch(&[(0, 51)], &[(0, 100)]).unwrap();
}

// ---------------------------------------------------------------------------
// Overlap modes and `region_ilen` (reader capabilities for GVL / LAI).

/// `Overlap::Pos`: a site is in `[qs, qe)` iff its POS is.
fn pos_in(r: &OwnedRecord, qs: u32, qe: u32) -> bool {
    (qs as i64..qe as i64).contains(&r.pos)
}

/// GVL's per-hap length delta (`svar2::hap_diffs_svar2`), walked over a
/// hap's calls in reader order: a call ending at or before `qs` is ignored,
/// one starting at or after `qe` ends the walk, one starting at or after
/// `qs` inside the ref span an earlier applied call consumed is skipped; a
/// deletion's removed bases `[pos + 1, pos + 1 - ilen)` are clipped to the
/// region on both sides.
fn gvl_ilen(calls: &[Expect], qs: u32, qe: u32) -> i32 {
    let (qs, qe) = (qs as i64, qe as i64);
    let (mut ref_idx, mut acc) = (qs, 0i64);
    for &(pos, ilen, _) in calls {
        let (v_start, mut v) = (pos as i64, ilen as i64);
        let v_end = v_start - v.min(0) + 1;
        if v_end <= qs {
            continue;
        }
        if v_start >= qe {
            break;
        }
        if v_start >= qs && v_start < ref_idx {
            continue;
        }
        ref_idx = ref_idx.max(v_end);
        if v < 0 {
            v += (qs - v_start - 1).max(0);
        }
        v += (v_end - qe).max(0);
        acc += v;
    }
    acc as i32
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, ..ProptestConfig::default() })]

    /// `Overlap::Pos` keeps exactly the oracle's sites whose POS is in the
    /// region; `region_ilen` is GVL's clipped sum over the variant-overlap
    /// calls; both agree cell by cell with their batch forms. Tiling
    /// `[0, 400)` into abutting windows lists every site once under `Pos`.
    #[test]
    fn overlap_pos_and_region_ilen((tile, block, n_samples, recs, regions) in arb_case()) {
        let dir = tempdir().unwrap();
        let (store, meta) = store_of(dir.path(), n_samples, tile, block, &recs);
        let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
        let n_haps = (n_samples * 2) as u32;
        let keys = rec_keys(&recs);

        let mut out = HapOut::default();
        let (mut cells, mut want_pos, mut want_ilen) = (Vec::new(), Vec::new(), Vec::new());
        for (r, &(qs, qe)) in regions.iter().enumerate() {
            for hap in 0..n_haps {
                reader
                    .query_hap_overlap(hap, qs, qe, true, Overlap::Pos, &mut out)
                    .unwrap();
                check_sorted(&out.calls);
                let kept: Vec<usize> =
                    (0..recs.len()).filter(|&i| pos_in(&recs[i], qs, qe)).collect();
                let sub: Vec<OwnedRecord> = kept.iter().map(|&i| recs[i].clone()).collect();
                let sub_keys: Vec<(u8, u32)> = kept.iter().map(|&i| keys[i]).collect();
                // A record with POS in the region also overlaps it under
                // decision 9, so the oracle over the kept records with
                // `[0, MAX)` lists exactly them.
                let (exp_c, exp_m) = oracle(&sub, &sub_keys, hap as usize, 0, u32::MAX);
                let got_c: Vec<Expect> = out.calls.iter().map(as_expect).collect();
                let got_m: Vec<Expect> = out.missing.iter().map(as_expect).collect();
                prop_assert_eq!(&got_c, &exp_c, "pos calls hap {} [{}, {})", hap, qs, qe);
                prop_assert_eq!(&got_m, &exp_m, "pos missing hap {} [{}, {})", hap, qs, qe);

                let (var_c, _) = oracle(&recs, &keys, hap as usize, qs, qe);
                let il = reader.region_ilen(hap, qs, qe, &mut out).unwrap();
                prop_assert_eq!(il, gvl_ilen(&var_c, qs, qe), "ilen hap {} [{}, {})", hap, qs, qe);

                cells.push((r as u32, hap));
                want_pos.push(got_c);
                want_ilen.push(il);
            }
        }
        let batch = reader
            .query_batch_overlap(&cells, &regions, false, &[], Overlap::Pos)
            .unwrap();
        for (i, c) in want_pos.iter().enumerate() {
            prop_assert_eq!(&batch_cell(&batch, i, false), c);
        }
        prop_assert_eq!(reader.region_ilen_batch(&cells, &regions).unwrap(), want_ilen);

        // Variant is the default: same as query_batch.
        let var = reader
            .query_batch_overlap(&cells, &regions, true, &[], Overlap::Variant)
            .unwrap();
        prop_assert_eq!(var, reader.query_batch(&cells, &regions, true).unwrap());

        // Abutting windows under Pos list each site once.
        let whole = reader.site_counts_overlap(0, 400, Overlap::Pos).unwrap();
        for w in [1u32, 7, 16, 50] {
            let mut tiled = Vec::new();
            for s in (0..400).step_by(w as usize) {
                let e = (s + w).min(400);
                let part = reader.site_counts_overlap(s, e, Overlap::Pos).unwrap();
                prop_assert!(part.iter().all(|c| c.pos >= s && c.pos < e));
                tiled.extend(part);
            }
            prop_assert_eq!(&tiled, &whole, "window {}", w);
        }
        // Variant site counts are unchanged by the new entry point.
        for &(qs, qe) in &regions {
            prop_assert_eq!(
                reader.site_counts_overlap(qs, qe, Overlap::Variant).unwrap(),
                reader.site_counts(qs, qe).unwrap()
            );
        }
    }
}

/// Hand values for `region_ilen`. T = 100. Hap 0: a DEL anchored at 150
/// removing `[151, 411)` (copied into tiles 2..4), an INS +3 at 420, a SNP
/// and a DEL -2 (removing `[431, 433)`) both at 430. Hap 1: the INS and the
/// DEL -2.
#[test]
fn region_ilen_hand_values() {
    let dir = tempdir().unwrap();
    let mut del = vec![b'A'];
    del.extend(std::iter::repeat_n(b'C', 260));
    let recs = vec![
        rec(150, &del, b"A", vec![1, 0]),
        rec(420, b"G", b"GTTA", vec![1, 1]),
        rec(430, b"A", b"C", vec![1, 0]),
        rec(430, b"ACC", b"A", vec![1, 1]),
    ];
    let (store, meta) = store_of(dir.path(), 1, 100, 2, &recs);
    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let mut out = HapOut::default();
    let mut il = |hap, qs, qe| reader.region_ilen(hap, qs, qe, &mut out).unwrap();
    // Whole deletion inside the region.
    assert_eq!(il(0, 0, 411), -260);
    // Region starts inside the deletion, on a tile boundary and off it.
    assert_eq!(il(0, 200, 300), -100);
    assert_eq!(il(0, 300, 400), -100);
    assert_eq!(il(0, 151, 411), -260);
    assert_eq!(il(0, 152, 411), -259);
    // Region ends inside it: only [151, qe) is removed in the region.
    assert_eq!(il(0, 0, 200), -49);
    assert_eq!(il(0, 0, 151), 0);
    // The anchor base alone: none of the deletion is in [150, 151).
    assert_eq!(il(0, 150, 151), 0);
    // Empty regions add nothing, even inside the deletion.
    assert_eq!(il(0, 200, 200), 0);
    assert_eq!(il(0, 0, 0), 0);
    // INS +3 at 420; at 430 the SNP is applied and the DEL at the same base
    // is skipped (GVL's overlap rule), so hap 0 gets no -2.
    assert_eq!(il(0, 411, 500), 3);
    assert_eq!(il(1, 411, 500), 3 - 2);
    assert_eq!(il(0, 0, 1000), -260 + 3);
    // DEL -2 at 430: a region ending or starting at 432 clips it.
    assert_eq!(il(1, 425, 432), -1);
    assert_eq!(il(1, 432, 440), -1);
    assert_eq!(il(1, 433, 440), 0);
    assert_eq!(
        reader
            .region_ilen_batch(&[(0, 0), (1, 1), (0, 1)], &[(0, 1000), (425, 432)])
            .unwrap(),
        vec![-257, -1, 1]
    );
}

/// `region_ilen` reads no allele bytes, yet a LUT key whose row the LUT
/// lacks is still `Err`, not a panic or a garbage length.
#[test]
fn region_ilen_corrupt_lut_is_err() {
    let dir = tempdir().unwrap();
    let long_alt = b"ACGTTGCAACGTTGCAACGC".to_vec();
    let recs = vec![rec(40, b"A", &long_alt, vec![1, 0])];
    let (store, mut meta) = store_of(dir.path(), 1, 64, 2, &recs);
    {
        let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
        let mut out = HapOut::default();
        assert_eq!(reader.region_ilen(0, 0, 100, &mut out).unwrap(), 19);
    }
    // Commit no LUT offsets: row 0 is past the LUT.
    meta.committed.get_mut(CHROM).unwrap().long_allele_offsets = 0;
    let reader = ContigReader3::open(&store, CHROM, &meta).unwrap();
    let mut out = HapOut::default();
    let e = reader.region_ilen(0, 0, 100, &mut out).unwrap_err();
    assert!(matches!(e, ReadError::Corrupt(_)), "{e}");
    let e = reader
        .region_ilen_batch(&[(0, 0)], &[(0, 100)])
        .unwrap_err();
    assert!(matches!(e, ReadError::Corrupt(_)), "{e}");
}
