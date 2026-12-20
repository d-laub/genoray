//! Differential tests: decode every fixture and compare with pgenlib's golden output.
//!
//! Skipped (with a notice) only if `tests/data/pgen_native/out` is absent.

use ndarray::{Array1, Array2};
use ndarray_npy::NpzReader;
use pgen_codec::{PgenError, reader::*};
use std::{
    fs::File,
    path::{Path, PathBuf},
};

fn out_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data/pgen_native/out")
}

struct Golden {
    alleles: Array2<i32>,
    phasepresent: Array2<bool>,
    counts: Array1<u32>,
    dosages: Array2<f32>,
}

fn load_golden(path: &Path) -> Golden {
    let mut z = NpzReader::new(File::open(path).unwrap()).unwrap();
    let names = z.names().unwrap();
    let dosage_key = if names.iter().any(|n| n == "dosages" || n == "dosages.npy") {
        "dosages"
    } else {
        "dosages_probe"
    };
    Golden {
        alleles: z.by_name("alleles").unwrap(),
        phasepresent: z.by_name("phasepresent").unwrap(),
        counts: z.by_name("allele_counts").unwrap(),
        dosages: z.by_name(dosage_key).unwrap(),
    }
}

/// One variant copied out of a decoder.
#[derive(Clone, Debug, PartialEq)]
struct Row {
    vidx: u32,
    n_alleles: u32,
    cols: Vec<u32>,
    alleles: Vec<i32>,
    phased: bool,
    unphased: bool,
    /// Bit patterns, so NaN == NaN and the compare is exact.
    dosage: Vec<u32>,
}

fn decode_all(
    f: &PgenFile,
    lo: u32,
    hi: u32,
    map: &SampleMap,
    want: Want,
    counts: &[u32],
) -> Vec<Row> {
    let mut d = f.decoder(lo, hi, map, want).unwrap();
    let mut out = DecodedVariant::default();
    let mut rows = Vec::new();
    while d
        .next_variant(counts.get(d_next(&rows, lo)).copied(), &mut out)
        .unwrap()
    {
        rows.push(Row {
            vidx: out.vidx,
            n_alleles: out.n_alleles,
            cols: out.hap_cols.clone(),
            alleles: out.alleles.clone(),
            phased: out.any_phased_het,
            unphased: out.any_unphased_het,
            dosage: out.dosage.iter().map(|x| x.to_bits()).collect(),
        });
    }
    rows
}

fn d_next(rows: &[Row], lo: u32) -> usize {
    lo as usize + rows.len()
}

fn expect_nan_bits(x: f32) -> u32 {
    if x == -9.0 {
        f32::NAN.to_bits()
    } else {
        x.to_bits()
    }
}

/// Checks `rows` against golden rows `v` for output samples `out_to_file`.
fn check(name: &str, g: &Golden, dos: &Array2<f32>, out_to_file: &[u32], rows: &[Row], lo: usize) {
    assert!(rows.len() <= g.alleles.nrows() - lo);
    for (i, row) in rows.iter().enumerate() {
        let v = lo + i;
        assert_eq!(row.vidx as usize, v, "{name}: vidx");
        let mut want_cols = vec![];
        let mut want_alleles = vec![];
        let (mut ph, mut unph) = (false, false);
        let mut want_dos = vec![];
        for (o, &f) in out_to_file.iter().enumerate() {
            let f = f as usize;
            let (a, b) = (g.alleles[[v, 2 * f]], g.alleles[[v, 2 * f + 1]]);
            for (h, x) in [a, b].into_iter().enumerate() {
                match x {
                    0 => {}
                    -9 => {
                        want_cols.push((2 * o + h) as u32);
                        want_alleles.push(-1);
                    }
                    k => {
                        want_cols.push((2 * o + h) as u32);
                        want_alleles.push(k);
                    }
                }
            }
            if a >= 0 && b >= 0 && a != b {
                if g.phasepresent[[v, f]] {
                    ph = true;
                } else {
                    unph = true;
                }
            }
            want_dos.push(expect_nan_bits(dos[[v, f]]));
        }
        assert_eq!(row.cols, want_cols, "{name} v{v}: hap_cols");
        assert_eq!(row.alleles, want_alleles, "{name} v{v}: alleles");
        assert_eq!(row.phased, ph, "{name} v{v}: any_phased_het");
        assert_eq!(row.unphased, unph, "{name} v{v}: any_unphased_het");
        assert_eq!(row.dosage.len(), want_dos.len(), "{name} v{v}: dosage len");
        for (s, (&got, &want)) in row.dosage.iter().zip(&want_dos).enumerate() {
            assert_eq!(
                got,
                want,
                "{name} v{v} sample {s}: dosage {} vs {}",
                f32::from_bits(got),
                f32::from_bits(want)
            );
        }
    }
}

fn fixtures() -> Option<Vec<(String, PathBuf)>> {
    let dir = out_dir();
    if !dir.is_dir() {
        eprintln!("SKIP golden tests: {} is absent", dir.display());
        return None;
    }
    let mut v: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.unwrap().path();
            let n = p
                .file_name()?
                .to_str()?
                .strip_suffix(".golden.npz")?
                .to_owned();
            Some((n, p))
        })
        .collect();
    v.sort();
    assert!(!v.is_empty(), "no golden fixtures in {}", dir.display());
    Some(v)
}

/// (genotype file, dosage file) for a fixture.
fn pgen_paths(name: &str) -> (PathBuf, PathBuf) {
    let dir = out_dir();
    let pgen = dir.join(format!("{name}.pgen"));
    let main = if pgen.exists() {
        pgen
    } else {
        dir.join(format!("{name}.bed"))
    };
    let dose = dir.join(format!("{name}.dose.pgen"));
    let dosage = if dose.exists() { dose } else { main.clone() };
    (main, dosage)
}

const WANT: Want = Want {
    phase: true,
    dosage: true,
};

#[test]
fn golden_all_fixtures() {
    let Some(fx) = fixtures() else { return };
    for (name, npz) in fx {
        let g = load_golden(&npz);
        let (v, n2) = g.alleles.dim();
        let n = (n2 / 2) as u32;
        let (main, dose_path) = pgen_paths(&name);
        let f = PgenFile::open(&main, None, n).unwrap();
        assert_eq!(f.header().n_variants() as usize, v, "{name}: variant count");
        let counts = g.counts.to_vec();
        let ident = SampleMap::identity(n);
        let all: Vec<u32> = (0..n).collect();
        // Subset in non-monotone order: every 3rd sample, reversed.
        let sub: Vec<u32> = (0..n).step_by(3).rev().collect();
        let sub_map = SampleMap::new(n, &sub).unwrap();

        // Dosages may live in a separate file (same N and V, biallelic).
        let separate = dose_path != main;
        let df = separate.then(|| PgenFile::open(&dose_path, None, n).unwrap());
        let dcounts = vec![2u32; v];

        for (label, map, cols) in [("identity", &ident, &all), ("subset", &sub_map, &sub)] {
            let (hi, lo) = (v as u32, 0);
            let rows = decode_all(&f, lo, hi, map, WANT, &counts);
            assert_eq!(rows.len(), v, "{name}/{label}: rows");
            let mut dos_rows = None;
            if let Some(df) = &df {
                dos_rows = Some(decode_all(df, lo, hi, map, WANT, &dcounts));
            }
            // With a separate dosage file, hard-calls come from `main`, dosages from `df`.
            let rows_hc: Vec<Row> = match &dos_rows {
                Some(dr) => rows
                    .iter()
                    .zip(dr)
                    .map(|(r, d)| Row {
                        dosage: d.dosage.clone(),
                        ..r.clone()
                    })
                    .collect(),
                None => rows,
            };
            check(&name, &g, &g.dosages, cols, &rows_hc, 0);
            println!(
                "PASS {name}/{label} ({v} variants, {} samples out)",
                cols.len()
            );
        }
    }
}

/// Dense per-sample `(hap0, hap1)` (REF = 0, missing = −1) from sparse output.
fn dense_pairs(cols: &[u32], alleles: &[i32], n_out: usize) -> Vec<[i32; 2]> {
    let mut d = vec![[0i32; 2]; n_out];
    for (&c, &a) in cols.iter().zip(alleles) {
        d[(c / 2) as usize][(c % 2) as usize] = a;
    }
    d
}

#[test]
fn golden_partial_wants() {
    // Every other `Want` combination. Without phase, hap order within a het pair is
    // unspecified (ascending), so compare sorted pairs and require the flags to be false.
    let Some(fx) = fixtures() else { return };
    let wants = [
        Want {
            phase: false,
            dosage: false,
        },
        Want {
            phase: false,
            dosage: true,
        },
        Want {
            phase: true,
            dosage: false,
        },
    ];
    for (name, npz) in fx {
        let g = load_golden(&npz);
        let n = (g.alleles.ncols() / 2) as u32;
        let v = g.alleles.nrows() as u32;
        let counts = g.counts.to_vec();
        let (main, dose_path) = pgen_paths(&name);
        let f = PgenFile::open(&main, None, n).unwrap();
        let df = (dose_path != main).then(|| PgenFile::open(&dose_path, None, n).unwrap());
        let map = SampleMap::identity(n);
        for want in wants {
            let rows = decode_all(&f, 0, v, &map, want, &counts);
            let drows = df
                .as_ref()
                .filter(|_| want.dosage)
                .map(|df| decode_all(df, 0, v, &map, want, &vec![2u32; v as usize]));
            assert_eq!(rows.len(), v as usize, "{name} {want:?}");
            for (i, r) in rows.iter().enumerate() {
                let ctx = format!("{name} {want:?} v{i}");
                assert!(r.cols.windows(2).all(|w| w[0] < w[1]), "{ctx}: ascending");
                let mut got = dense_pairs(&r.cols, &r.alleles, n as usize);
                let mut exp: Vec<[i32; 2]> = (0..n as usize)
                    .map(|s| {
                        let m = |x: i32| if x == -9 { -1 } else { x };
                        [m(g.alleles[[i, 2 * s]]), m(g.alleles[[i, 2 * s + 1]])]
                    })
                    .collect();
                if !want.phase {
                    got.iter_mut()
                        .chain(exp.iter_mut())
                        .for_each(|p| p.sort_unstable());
                    assert!(!r.phased && !r.unphased, "{ctx}: flags must be false");
                }
                assert_eq!(got, exp, "{ctx}: alleles");
                if want.dosage {
                    let dr = drows.as_ref().map_or(r, |d| &d[i]);
                    let exp_d: Vec<u32> = (0..n as usize)
                        .map(|s| expect_nan_bits(g.dosages[[i, s]]))
                        .collect();
                    assert_eq!(dr.dosage, exp_d, "{ctx}: dosage");
                } else {
                    assert!(r.dosage.is_empty(), "{ctx}: dosage must be empty");
                }
            }
            println!("PASS {name}/{want:?}");
        }
    }
}

#[test]
fn two_contigs_ranges() {
    let Some(fx) = fixtures() else { return };
    let Some((name, npz)) = fx.into_iter().find(|(n, _)| n == "two_contigs") else {
        eprintln!("SKIP two_contigs absent");
        return;
    };
    let g = load_golden(&npz);
    let v = g.alleles.nrows() as u32;
    let n = (g.alleles.ncols() / 2) as u32;
    let (main, _) = pgen_paths(&name);
    let f = PgenFile::open(&main, None, n).unwrap();
    let map = SampleMap::identity(n);
    let counts = g.counts.to_vec();
    let full = decode_all(&f, 0, v, &map, WANT, &counts);

    // An LD-compressed record index at/after the block boundary and one before it.
    let mut recs = Vec::new();
    f.header().records(0, v, &mut recs).unwrap();
    let ld_after = recs
        .iter()
        .enumerate()
        .skip(65537)
        .find(|(_, r)| matches!(r.rtype & 7, 2 | 3));
    let ld_before = recs
        .iter()
        .enumerate()
        .find(|(_, r)| matches!(r.rtype & 7, 2 | 3));
    let mut los: Vec<u32> = vec![0, 1, 65535, 65536, 65537, v - 1];
    los.extend(ld_after.map(|(i, _)| i as u32));
    los.extend(ld_before.map(|(i, _)| i as u32));
    let mut x = 0x2545_f491_4f6c_dd1du64;
    while los.len() < 50 {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        los.push(((x >> 33) % u64::from(v)) as u32);
    }
    for (k, &lo) in los.iter().enumerate() {
        let len = [1u32, 7, 300, 70000][k % 4];
        let hi = (lo + len).min(v);
        let rows = decode_all(&f, lo, hi, &map, WANT, &counts);
        assert_eq!(
            rows[..],
            full[lo as usize..hi as usize],
            "range [{lo},{hi})"
        );
    }
    println!("PASS two_contigs/ranges ({} ranges)", los.len());
}

#[test]
fn hint_errors_and_poison() {
    let Some(fx) = fixtures() else { return };
    // multiallelic: header stores no counts, so a missing hint on a bit-3 record is Invalid.
    let Some((name, npz)) = fx.into_iter().find(|(n, _)| n == "multiallelic") else {
        return;
    };
    let g = load_golden(&npz);
    let n = (g.alleles.ncols() / 2) as u32;
    let (main, _) = pgen_paths(&name);
    let f = PgenFile::open(&main, None, n).unwrap();
    let map = SampleMap::identity(n);
    let mut out = DecodedVariant::default();
    let mut d = f
        .decoder(0, f.header().n_variants(), &map, Want::default())
        .unwrap();
    let mut failed = false;
    loop {
        match d.next_variant(None, &mut out) {
            Ok(true) => {}
            Ok(false) => break,
            Err(PgenError::Invalid { .. }) => {
                failed = true;
                break;
            }
            Err(e) => panic!("unexpected {e}"),
        }
    }
    assert!(
        failed,
        "missing hint on a multiallelic record must be Invalid"
    );
    // Poisoned: the next call errors too.
    assert!(d.next_variant(Some(2), &mut out).is_err());
    // Out-of-range / mismatched sample maps.
    assert!(f.decoder(0, u32::MAX, &map, Want::default()).is_err());
    let bad = SampleMap::identity(n + 1);
    assert!(f.decoder(0, 1, &bad, Want::default()).is_err());
}

#[cfg(feature = "testenc")]
mod stored_counts {
    use super::*;
    use pgen_codec::testenc::{EncodeOpts, ModelVariant, encode};

    #[test]
    fn mismatched_hint_is_invalid() {
        let vars = vec![ModelVariant::from_cats(&[0, 1, 2, 3, 1])];
        let enc = encode(
            5,
            &vars,
            &EncodeOpts {
                store_allele_counts: true,
                ..Default::default()
            },
        );
        let p = Path::new(env!("CARGO_TARGET_TMPDIR")).join("hint_mismatch.pgen");
        std::fs::write(&p, &enc.pgen).unwrap();
        let f = PgenFile::open(&p, None, 5).unwrap();
        let map = SampleMap::identity(5);
        let mut out = DecodedVariant::default();
        // Matching hint and no hint both work (counts are stored).
        for hint in [Some(2), None] {
            let mut d = f.decoder(0, 1, &map, Want::default()).unwrap();
            assert!(d.next_variant(hint, &mut out).unwrap());
            assert_eq!(out.n_alleles, 2);
        }
        let mut d = f.decoder(0, 1, &map, Want::default()).unwrap();
        assert!(matches!(
            d.next_variant(Some(3), &mut out),
            Err(PgenError::Invalid { .. })
        ));
        assert!(d.next_variant(Some(2), &mut out).is_err(), "poisoned");
    }
}
