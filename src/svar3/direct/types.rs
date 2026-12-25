//! Types shared by the stages of the direct `from_svar2` path.

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;

use rayon::prelude::*;

use crate::error::ConversionError;
use crate::field::FieldSpec;
use crate::query::ContigReader;
use crate::query::sidecar::as_bytes;
use crate::svar2_record_source::{Field, open_fields};
pub(crate) use crate::svar3::chunk::Class;
use crate::svar3::direct::assemble::read64;
use crate::svar3::direct::columns::{RELEASE_HAPS, release_dense_rows};

/// One SVAR2 contig with the selection to convert.
pub(crate) struct DirectSrc {
    pub reader: ContigReader,
    pub ploidy: usize,
    /// Output hap -> original hap.
    pub orig_haps: Vec<u32>,
    /// Output sample -> original sample.
    pub orig_samples: Vec<u32>,
    /// Sorted by start, non-overlapping; empty = all.
    pub regions: Vec<(u32, u32)>,
    pub info: Vec<Field>,
    pub format: Vec<Field>,
}

impl DirectSrc {
    /// Open `{store}/{chrom}`; the arguments are those of
    /// `Svar2RecordSource::new`.
    pub fn open(
        store: &str,
        chrom: &str,
        n_samples: usize,
        ploidy: usize,
        sample_idx: &[usize],
        fields: &[FieldSpec],
        regions: Vec<(u32, u32)>,
    ) -> Result<Self, ConversionError> {
        // The column walk and `in_regions` agree only on such regions.
        if let Some(w) = regions.windows(2).find(|w| w[1].0 < w[0].1 || w[1] < w[0]) {
            return Err(ConversionError::Input(format!(
                "regions must be sorted and must not overlap; got {:?} before {:?}",
                w[0], w[1]
            )));
        }
        if let Some(&s) = sample_idx.iter().find(|&&s| s >= n_samples) {
            return Err(ConversionError::Input(format!(
                "sample index {s} is out of range for a {n_samples}-sample SVAR2 store"
            )));
        }
        let reader = ContigReader::open(store, chrom, n_samples, ploidy).map_err(|e| {
            ConversionError::Io {
                context: format!("open SVAR2 contig {store}/{chrom}"),
                source: e,
            }
        })?;
        let (info, format) = open_fields(store, chrom, n_samples, fields)?;
        let orig_samples: Vec<u32> = sample_idx.iter().map(|&s| s as u32).collect();
        let ploidy_u32 = ploidy as u32;
        let orig_haps = orig_samples
            .iter()
            .flat_map(|&s| (0..ploidy_u32).map(move |p| s * ploidy_u32 + p))
            .collect();
        Ok(Self {
            reader,
            ploidy,
            orig_haps,
            orig_samples,
            regions,
            info,
            format,
        })
    }

    /// For each dense row `lo..hi` of `class` that `keep` accepts, the first
    /// output hap carrying it; `None` if no selected hap does or the row is not
    /// kept.
    ///
    /// One pass over the haps' bit rows, a word at a time, in output order and
    /// in rounds that double in size: the pass ends once every row has its
    /// carrier, and a row nobody carries costs one bit of each hap's words
    /// rather than a probe of its own per hap.
    pub fn first_carriers(
        &self,
        class: Class,
        lo: usize,
        hi: usize,
        keep: impl Fn(usize) -> bool,
    ) -> Vec<Option<u32>> {
        let mut first = vec![None; hi - lo];
        let table = match class {
            Class::Snp => self.reader.dense_snp.as_ref(),
            Class::Indel => self.reader.dense_indel.as_ref(),
        };
        let Some(table) = table else {
            return first;
        };
        debug_assert!(hi <= table.n_dense_variants);
        let mut want = vec![0u64; (hi - lo).div_ceil(64)];
        for k in (0..hi - lo).filter(|&k| keep(lo + k)) {
            want[k / 64] |= 1 << (k % 64);
        }
        // (word, its rows still without a carrier).
        let mut live: Vec<(usize, u64)> =
            want.into_iter().enumerate().filter(|w| w.1 != 0).collect();
        let bytes = as_bytes(&table.genotypes);
        let rows = table.n_dense_variants;
        let (mut at, mut size) = (0, FIRST_ROUND_HAPS);
        while at < self.orig_haps.len() && !live.is_empty() {
            let end = self.orig_haps.len().min(at.saturating_add(size));
            let found: Vec<Vec<(usize, u32)>> = self.orig_haps[at..end]
                .par_chunks(RELEASE_HAPS)
                .enumerate()
                .map(|(c, haps)| {
                    let base = at + c * RELEASE_HAPS;
                    let mut live = live.clone();
                    let mut found = Vec::new();
                    for (j, &h) in haps.iter().enumerate() {
                        let start = h as usize * rows + lo;
                        live.retain_mut(|(w, mask)| {
                            let mut x = read64(bytes, start + 64 * *w) & *mask;
                            *mask &= !x;
                            while x != 0 {
                                let k = 64 * *w + x.trailing_zeros() as usize;
                                found.push((k, (base + j) as u32));
                                x &= x - 1;
                            }
                            *mask != 0
                        });
                        if live.is_empty() {
                            break;
                        }
                    }
                    release_dense_rows(table, haps);
                    found
                })
                .collect();
            // In hap order, so the first write of a row is its lowest hap.
            for (k, j) in found.into_iter().flatten() {
                first[k].get_or_insert(j);
            }
            live.retain_mut(|(w, mask)| {
                for k in 0..64 {
                    if *mask >> k & 1 == 1 && first[64 * *w + k].is_some() {
                        *mask &= !(1 << k);
                    }
                }
                *mask != 0
            });
            at = end;
            size = size.saturating_mul(2);
        }
        first
    }

    /// First output hap carrying dense `row`; stops at the first hit. `None`
    /// if no selected hap carries it or the class has no dense table. `row`
    /// must be a row of that table.
    #[cfg(test)]
    pub fn first_carrier(&self, class: Class, row: usize) -> Option<u32> {
        let table = match class {
            Class::Snp => self.reader.dense_snp.as_ref(),
            Class::Indel => self.reader.dense_indel.as_ref(),
        }?;
        debug_assert!(row < table.n_dense_variants);
        self.orig_haps
            .iter()
            .position(|&h| table.carried(h as usize, row))
            .map(|j| j as u32)
    }
}

/// Haps of the first round of [`DirectSrc::first_carriers`]: most rows are
/// common and have a carrier among them.
const FIRST_ROUND_HAPS: usize = 64;

/// A run of consecutive tiles; tile `t` covers `[t * tile_size, (t + 1) * tile_size)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Band {
    pub first_tile: u32,
    pub n_tiles: u32,
    pub tile_size: u32,
}

/// Bit 31: dense row; else call index relative to the hap's column.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Prov(pub u32);

/// One block's in-region var_key calls of one band, hap-major.
#[derive(Debug, Default)]
pub(crate) struct BlockCalls {
    pub lo: u32,
    pub hi: u32,
    pub snp_start: Vec<u32>,
    /// `(pos - band start) << 2 | code`.
    pub snp: Vec<u32>,
    pub indel_start: Vec<u32>,
    pub indel_pos: Vec<u32>,
    pub indel_key2: Vec<u32>,
    /// Empty when no field is asked.
    pub snp_idx: Vec<u32>,
    /// Empty when no field is asked.
    pub indel_idx: Vec<u32>,
    /// Sorted, distinct positions.
    pub special: Vec<(Class, u32)>,
    pub next_pos: Option<u32>,
}

/// One output record at a special position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Rec {
    pub key2: u32,
    pub key3: u32,
    pub dup: u32,
}

/// The records of one special `(class, pos)` and who belongs to which.
#[derive(Debug, Default)]
pub(crate) struct Schedule {
    pub recs: Vec<Rec>,
    /// `(output hap, index in its run, rec)`, sorted.
    pub vk: Vec<(u32, u32, u32)>,
    /// `(row, rec)`, live rows only, sorted.
    pub dense: Vec<(u32, u32)>,
}

/// A live dense row at a regular position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct DenseSite {
    pub row: u32,
    pub pos: u32,
    pub key3: u32,
}

/// Cohort-wide state of one tile.
#[derive(Debug, Default)]
pub(crate) struct TileAtoms {
    /// `pos_off << 2 | code`, repeated per dup, sorted.
    pub snp: Vec<u32>,
    /// `(pos, key3, dup)`, sorted.
    pub indel: Vec<(u32, u32, u32)>,
    /// Regular, live.
    pub dense_snp: Vec<DenseSite>,
    /// Regular, live.
    pub dense_indel: Vec<DenseSite>,
    /// Regular dense deletions reaching this tile.
    pub dense_cont: Vec<DenseSite>,
    /// SNP sites, then indel sites; empty without INFO.
    pub info_first: Vec<AtomicU64>,
}

/// Cohort-wide state of one band.
#[derive(Debug)]
pub(crate) struct BandAtoms {
    pub band: Band,
    pub tiles: Vec<TileAtoms>,
    pub schedules: HashMap<(Class, u32), Schedule>,
    /// Regular Lookup atoms: `(pos, key2)` -> `key3`.
    pub lut: HashMap<(u32, u32), u32>,
}

/// A deletion carried into the next band.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct CarryDel {
    pub hap: u32,
    pub pos: u32,
    pub key3: u32,
    pub dup: u32,
    pub prov: Prov,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits;
    use crate::layout::{self, ContigPaths};

    const N_SAMPLES: usize = 3;
    const PLOIDY: usize = 2;

    /// A contig holding only a dense SNP table of 3 rows: row 0 carried by
    /// original haps 1 and 4, row 1 by hap 3, row 2 by nobody.
    fn write_dense_snp(dir: &std::path::Path, positions: &[u32], keys: &[u8], genos: &[u8]) {
        let dense = ContigPaths::new(dir.to_str().unwrap(), "chr1").dense_snp_dir();
        std::fs::create_dir_all(&dense).unwrap();
        std::fs::write(layout::positions(&dense), bytemuck::cast_slice(positions)).unwrap();
        std::fs::write(layout::alleles(&dense), keys).unwrap();
        std::fs::write(layout::genotypes(&dense), genos).unwrap();
    }

    fn dense_store(dir: &std::path::Path) {
        const N_ROWS: usize = 3;
        let dense = ContigPaths::new(dir.to_str().unwrap(), "chr1").dense_snp_dir();
        std::fs::create_dir_all(&dense).unwrap();
        let positions: [u32; N_ROWS] = [5, 6, 7];
        std::fs::write(layout::positions(&dense), bytemuck::cast_slice(&positions)).unwrap();
        std::fs::write(layout::alleles(&dense), [0u8]).unwrap();
        let mut genos = vec![0u8; (N_SAMPLES * PLOIDY * N_ROWS).div_ceil(8)];
        for (hap, row) in [(1, 0), (4, 0), (3, 1)] {
            bits::set_bit(&mut genos, hap * N_ROWS + row);
        }
        std::fs::write(layout::genotypes(&dense), genos).unwrap();
    }

    fn open(dir: &std::path::Path, sample_idx: &[usize]) -> Result<DirectSrc, ConversionError> {
        DirectSrc::open(
            dir.to_str().unwrap(),
            "chr1",
            N_SAMPLES,
            PLOIDY,
            sample_idx,
            &[],
            vec![(0, 10), (30, 40)],
        )
    }

    fn carriers(src: &DirectSrc) -> [Option<u32>; 3] {
        [0, 1, 2].map(|row| src.first_carrier(Class::Snp, row))
    }

    #[test]
    fn open_maps_selection_and_keeps_regions() {
        let dir = tempfile::tempdir().unwrap();
        dense_store(dir.path());
        let src = open(dir.path(), &[2, 0]).unwrap();
        assert_eq!(src.orig_samples, [2, 0]);
        assert_eq!(src.orig_haps, [4, 5, 0, 1]);
        assert_eq!(src.regions, [(0, 10), (30, 40)]);
        assert!(open(dir.path(), &[3]).is_err());
    }

    #[test]
    fn open_refuses_overlapping_or_unsorted_regions() {
        let dir = tempfile::tempdir().unwrap();
        dense_store(dir.path());
        let open = |regions: Vec<(u32, u32)>| {
            DirectSrc::open(
                dir.path().to_str().unwrap(),
                "chr1",
                N_SAMPLES,
                PLOIDY,
                &[0],
                &[],
                regions,
            )
        };
        assert!(open(vec![(0, 10), (10, 20)]).is_ok());
        for bad in [vec![(0, 100), (10, 20)], vec![(30, 40), (0, 10)]] {
            let e = open(bad).err().expect("refused");
            assert!(e.to_string().contains("regions"), "{e}");
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

        #[test]
        fn first_carriers_agree_with_a_probe_per_row(
            n_samples in 1usize..500,
            rows in 1usize..200,
            seed in proptest::prelude::any::<u64>(),
            // Carriers are one hap in `rarity`, so that some rows are dead.
            rarity in 1u64..2000,
            bounds in (0usize..200, 0usize..200),
        ) {
            let dir = tempfile::tempdir().unwrap();
            let mut x = seed | 1;
            let mut next = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            let positions: Vec<u32> = (0..rows as u32).collect();
            let keys = vec![0u8; rows.div_ceil(4)];
            let mut bits = vec![0u8; (n_samples * PLOIDY * rows).div_ceil(8)];
            for i in 0..n_samples * PLOIDY * rows {
                bits[i / 8] |= u8::from(next() % rarity == 0) << (i % 8);
            }
            write_dense_snp(dir.path(), &positions, &keys, &bits);
            let sample_idx: Vec<usize> = (0..n_samples).filter(|_| next() % 3 != 0).collect();
            let src = DirectSrc::open(
                dir.path().to_str().unwrap(), "chr1", n_samples, PLOIDY, &sample_idx, &[], vec![],
            ).unwrap();
            let (a, b) = (bounds.0.min(rows), bounds.1.min(rows));
            let (lo, hi) = (a.min(b), a.max(b));
            let got = src.first_carriers(Class::Snp, lo, hi, |r| r % 5 != 0);
            let want: Vec<_> = (lo..hi)
                .map(|r| if r % 5 != 0 { src.first_carrier(Class::Snp, r) } else { None })
                .collect();
            proptest::prop_assert_eq!(got, want);
        }
    }

    #[test]
    fn first_carrier_whole_cohort_and_dead_row() {
        let dir = tempfile::tempdir().unwrap();
        dense_store(dir.path());
        let src = open(dir.path(), &[0, 1, 2]).unwrap();
        assert_eq!(carriers(&src), [Some(1), Some(3), None]);
        assert_eq!(src.first_carrier(Class::Indel, 0), None);
    }

    #[test]
    fn first_carrier_in_output_hap_order() {
        let dir = tempfile::tempdir().unwrap();
        dense_store(dir.path());
        // Sample 2 (haps 4, 5) before sample 0 (haps 0, 1): row 0 is first
        // carried by output hap 0, not by original hap 1.
        let src = open(dir.path(), &[2, 0]).unwrap();
        assert_eq!(carriers(&src), [Some(0), None, None]);
        // A subset that moves the only carrier of row 1 to the front.
        let src = open(dir.path(), &[1]).unwrap();
        assert_eq!(carriers(&src), [None, Some(1), None]);
    }
}
