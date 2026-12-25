//! Types shared by the stages of the direct `from_svar2` path.

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;

use crate::error::ConversionError;
use crate::field::FieldSpec;
use crate::query::ContigReader;
use crate::svar2_record_source::{Field, open_fields};

/// Variant class. The order (SNP before indel) is the record order within a
/// position, and `class as u8` is the class code `svar2_record_source::sub_idx`
/// takes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Class {
    Snp = 0,
    Indel = 1,
}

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
        mut regions: Vec<(u32, u32)>,
    ) -> Result<Self, ConversionError> {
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
        regions.sort_unstable();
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

    /// First output hap carrying dense `row`; stops at the first hit. `None`
    /// if no selected hap carries it or the class has no dense table. `row`
    /// must be a row of that table.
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
            vec![(30, 40), (0, 10)],
        )
    }

    fn carriers(src: &DirectSrc) -> [Option<u32>; 3] {
        [0, 1, 2].map(|row| src.first_carrier(Class::Snp, row))
    }

    #[test]
    fn open_maps_selection_and_sorts_regions() {
        let dir = tempfile::tempdir().unwrap();
        dense_store(dir.path());
        let src = open(dir.path(), &[2, 0]).unwrap();
        assert_eq!(src.orig_samples, [2, 0]);
        assert_eq!(src.orig_haps, [4, 5, 0, 1]);
        assert_eq!(src.regions, [(0, 10), (30, 40)]);
        assert!(open(dir.path(), &[3]).is_err());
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
