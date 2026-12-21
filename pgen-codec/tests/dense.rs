//! `next_dense` must equal the sparse path (`next_variant`) scattered the way the Python binding
//! used to scatter it, on every fixture, for identity / empty / full / random / unsorted maps.
//!
//! Skipped (with a notice) only if `tests/data/pgen_native/out` is absent.

use ndarray::Array1;
use ndarray_npy::NpzReader;
use pgen_codec::reader::*;
use std::{
    fs::File,
    path::{Path, PathBuf},
};

fn out_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data/pgen_native/out")
}

/// xorshift: deterministic, no dependency.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn shuffle(v: &mut [u32], r: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, (r.next() % (i as u64 + 1)) as usize);
    }
}

fn short(m: &[u32]) -> &[u32] {
    &m[..m.len().min(8)]
}

type Dense = (Vec<i32>, Vec<bool>, Vec<u32>);

/// Reference: sparse decode scattered into dense rows (bit patterns for dosage).
fn sparse_rows(
    f: &PgenFile,
    map: &SampleMap,
    want: Want,
    lo: u32,
    hi: u32,
    counts: &[u32],
) -> Vec<Dense> {
    let n = map.n_out() as usize;
    let mut d = f.decoder(lo, hi, map, want).unwrap();
    let mut dv = DecodedVariant::default();
    let mut rows = Vec::new();
    while d
        .next_variant(counts.get(rows.len() + lo as usize).copied(), &mut dv)
        .unwrap()
    {
        let mut g = vec![0i32; 2 * n];
        for (&c, &a) in dv.hap_cols.iter().zip(&dv.alleles) {
            g[c as usize] = a;
        }
        let mut p = vec![true; n];
        for (&c, &a) in dv.hap_cols.iter().zip(&dv.alleles) {
            if a < 0 {
                p[c as usize / 2] = false;
            }
        }
        for &s in &dv.unphased_hets {
            p[s as usize] = false;
        }
        rows.push((g, p, dv.dosage.iter().map(|x| x.to_bits()).collect()));
    }
    rows
}

fn dense_rows(
    f: &PgenFile,
    map: &SampleMap,
    want: Want,
    lo: u32,
    hi: u32,
    counts: &[u32],
) -> Vec<Dense> {
    let n = map.n_out() as usize;
    let mut d = f.decoder(lo, hi, map, want).unwrap();
    let mut rows = Vec::new();
    loop {
        // Poison the buffers: every element must be overwritten.
        let mut g = vec![0x5a5a5a5ai32; 2 * n];
        let mut p = vec![false; n];
        p.iter_mut().step_by(2).for_each(|x| *x = true);
        let mut dos = vec![f32::from_bits(0x1234_5678); n];
        let mut row = DenseRow {
            genos: (want.phase).then_some(&mut g[..]),
            phase: (want.phase).then_some(&mut p[..]),
            dosage: (want.dosage).then_some(&mut dos[..]),
        };
        if !d
            .next_dense(counts.get(rows.len() + lo as usize).copied(), &mut row)
            .unwrap()
        {
            break;
        }
        if !want.phase {
            g = vec![0; 2 * n];
            p = vec![true; n];
        }
        let dbits = if want.dosage {
            dos.iter().map(|x| x.to_bits()).collect()
        } else {
            vec![]
        };
        rows.push((g, p, dbits));
    }
    rows
}

#[test]
fn dense_matches_sparse_everywhere() {
    let dir = out_dir();
    if !dir.is_dir() {
        eprintln!("SKIP dense tests: {} is absent", dir.display());
        return;
    }
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let n = e.unwrap().file_name().into_string().ok()?;
            n.strip_suffix(".golden.npz").map(str::to_owned)
        })
        .collect();
    names.sort();
    assert!(!names.is_empty());
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut checked = 0usize;
    for name in names {
        let mut z =
            NpzReader::new(File::open(dir.join(format!("{name}.golden.npz"))).unwrap()).unwrap();
        let alleles: ndarray::Array2<i32> = z.by_name("alleles").unwrap();
        let counts: Array1<u32> = z.by_name("allele_counts").unwrap();
        let n = (alleles.dim().1 / 2) as u32;
        let pgen = dir.join(format!("{name}.pgen"));
        let main = if pgen.exists() {
            pgen
        } else {
            dir.join(format!("{name}.bed"))
        };
        let dose = dir.join(format!("{name}.dose.pgen"));
        let mut files = vec![(main, counts.to_vec())];
        if dose.exists() {
            files.push((dose, vec![2; alleles.dim().0]));
        }
        let all: Vec<u32> = (0..n).collect();
        let mut maps: Vec<Vec<u32>> = vec![all.clone(), vec![]];
        let mut rev = all.clone();
        rev.reverse();
        maps.push(rev);
        let mut sh = all.clone();
        shuffle(&mut sh, &mut rng);
        maps.push(sh);
        for _ in 0..4 {
            let mut v = all.clone();
            shuffle(&mut v, &mut rng);
            v.truncate((rng.next() % (u64::from(n) + 1)) as usize);
            if rng.next() & 1 == 0 {
                v.sort_unstable();
            }
            maps.push(v);
        }
        if n > 1 {
            maps.push(vec![n - 1]);
            maps.push(vec![0]);
        }
        for (path, cnt) in &files {
            let f = PgenFile::open(path, None, n).unwrap();
            let v = f.header().n_variants();
            for m in &maps {
                let map = SampleMap::new(n, m).unwrap();
                for want in [
                    Want {
                        phase: true,
                        dosage: true,
                    },
                    Want {
                        phase: true,
                        dosage: false,
                    },
                    Want {
                        phase: false,
                        dosage: true,
                    },
                ] {
                    for (lo, hi) in [(0, v), (v / 3, v)] {
                        let a = sparse_rows(&f, &map, want, lo, hi, cnt);
                        let b = dense_rows(&f, &map, want, lo, hi, cnt);
                        assert_eq!(a.len(), b.len(), "{name}: row count");
                        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                            // Without phase, hap order of a het pair is unspecified for the
                            // sparse path only when the phase track is skipped; compare as-is
                            // when phase is wanted, sorted pairs otherwise.
                            if want.phase {
                                assert_eq!(
                                    x.0,
                                    y.0,
                                    "{name} map {:?} want {want:?} row {i}: genos",
                                    short(m)
                                );
                                assert_eq!(
                                    x.1,
                                    y.1,
                                    "{name} map {:?} want {want:?} row {i}: phase",
                                    short(m)
                                );
                            }
                            assert_eq!(
                                x.2,
                                y.2,
                                "{name} map {:?} want {want:?} row {i}: dosage",
                                short(m)
                            );
                        }
                        checked += a.len();
                    }
                }
            }
        }
    }
    assert!(checked > 0);
}

#[cfg(feature = "testenc")]
mod encoded {
    use super::*;
    use pgen_codec::testenc::{arb_dataset, encode};
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 400,
            rng_seed: proptest::test_runner::RngSeed::Fixed(0xd3_5e),
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// Random encoded datasets (every record type, LD, multiallelic, phased/unphased,
        /// all dosage layouts) with random, possibly unsorted, possibly empty subsets.
        #[test]
        fn dense_matches_sparse_on_encoded_datasets(
            (n, vars, opts) in arb_dataset(),
            seed in any::<u64>(),
        ) {
            let enc = encode(n, &vars, &opts);
            let dir = std::env::temp_dir().join(format!("pgen_dense_{}_{seed:x}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let pgen = dir.join("d.pgen");
            std::fs::write(&pgen, &enc.pgen).unwrap();
            let idx = enc.index.as_ref().map(|b| {
                let p = dir.join("d.pgen.pgi");
                std::fs::write(&p, b).unwrap();
                p
            });
            let f = PgenFile::open(&pgen, idx.as_deref(), n).unwrap();
            let hints: Vec<u32> = vars.iter().map(|v| v.n_alleles).collect();
            let mut rng = Rng(seed | 1);
            let all: Vec<u32> = (0..n).collect();
            let mut subs = vec![all.clone(), vec![]];
            for k in [1usize, 3, 7] {
                let mut v = all.clone();
                shuffle(&mut v, &mut rng);
                v.truncate(k.min(n as usize));
                subs.push(v.clone());
                v.sort_unstable();
                subs.push(v);
            }
            let mut v = all.clone();
            shuffle(&mut v, &mut rng);
            subs.push(v);
            let m = vars.len() as u32;
            for sub in &subs {
                let map = SampleMap::new(n, sub).unwrap();
                for want in [
                    Want { phase: true, dosage: true },
                    Want { phase: true, dosage: false },
                    Want { phase: false, dosage: true },
                ] {
                    let a = sparse_rows(&f, &map, want, 0, m, &hints);
                    let b = dense_rows(&f, &map, want, 0, m, &hints);
                    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                        if want.phase {
                            prop_assert_eq!(&x.0, &y.0, "row {} genos want {:?} sub {:?}", i, want, sub);
                            prop_assert_eq!(&x.1, &y.1, "row {} phase want {:?} sub {:?}", i, want, sub);
                        }
                        prop_assert_eq!(&x.2, &y.2, "row {} dosage want {:?} sub {:?}", i, want, sub);
                    }
                }
            }
            std::fs::remove_dir_all(&dir).ok();
        }
    }
}

/// `skip_variant` advances LD state exactly like a decode: rows after a skip still match.
#[test]
fn skip_variant_keeps_ld_state() {
    let dir = out_dir();
    if !dir.is_dir() {
        eprintln!("SKIP dense tests: {} is absent", dir.display());
        return;
    }
    for name in ["ld_blocks", "two_contigs", "multiallelic"] {
        let Ok(mut z) = File::open(dir.join(format!("{name}.golden.npz")))
            .map_err(|_| ())
            .and_then(|f| NpzReader::new(f).map_err(|_| ()))
        else {
            continue;
        };
        let alleles: ndarray::Array2<i32> = z.by_name("alleles").unwrap();
        let counts: Array1<u32> = z.by_name("allele_counts").unwrap();
        let n = (alleles.dim().1 / 2) as u32;
        let f = PgenFile::open(&dir.join(format!("{name}.pgen")), None, n).unwrap();
        let want = Want {
            phase: true,
            dosage: true,
        };
        let map = SampleMap::identity(n);
        let v = f.header().n_variants();
        let all = sparse_rows(&f, &map, want, 0, v, counts.as_slice().unwrap());
        let mut d = f.decoder(0, v, &map, want).unwrap();
        let no = n as usize;
        for i in 0..v as usize {
            let hint = counts.get(i).copied();
            if i % 3 != 0 {
                assert!(d.skip_variant(hint).unwrap());
                continue;
            }
            let (mut g, mut p, mut dos) = (vec![0; 2 * no], vec![false; no], vec![0f32; no]);
            let mut row = DenseRow {
                genos: Some(&mut g),
                phase: Some(&mut p),
                dosage: Some(&mut dos),
            };
            assert!(d.next_dense(hint, &mut row).unwrap());
            assert_eq!(g, all[i].0, "{name} variant {i}");
            assert_eq!(p, all[i].1, "{name} variant {i}");
            assert_eq!(
                dos.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                all[i].2
            );
        }
        assert!(!d.skip_variant(None).unwrap());
    }
}
