//! `Svar2RecordSource`: a [`RecordSource`] over one finished SVAR2 contig, so
//! `SparseVar3.from_svar2` reuses the shared conversion spine
//! (`ChunkAssembler` → SVAR3 Tiler) exactly as VCF/PGEN sources do.
//!
//! SVAR2 stores each call in exactly one of two places: a haplotype's
//! var_key column (`var_key/{snp,indel}`, sorted by position per column) or a
//! dense class table row (`dense/{snp,indel}`, sorted by position, one
//! carrier bit per haplotype). This source k-way merges every selected
//! haplotype's two var_key columns with the two dense tables, keyed by
//! `(pos, class, key)`, and emits [`RawRecord`]s in position order, with
//! [`Calls::Sparse`] carriers, merging the streams' heads that hold the same
//! atom into one record. That is one record per atom only if every stream is
//! sorted by `(pos, class, key)`; SVAR2 dense rows are sorted by position
//! only (arrival order within a position), so an atom can surface as more
//! than one record (and more than one SVAR3 site) when other atoms at its
//! position interleave between its heads. Each haplotype's calls, and so
//! `decode`, are unchanged; only the site table can hold such a duplicate.
//! Nothing is materialized
//! beyond one heap entry per stream (`2 * haplotypes + 2`) and the current
//! atom's carriers.
//!
//! ## Synthetic REF bases
//!
//! SVAR2 keeps no REF bases. Records are built so that `atomize_record`
//! returns the stored atom unchanged, and the conversion runs without a
//! FASTA (no left-alignment, no REF check):
//!
//! * SNP: REF is a base different from ALT (an equal one would drop it).
//! * Insertion: the stored ALT is `[anchor, inserted...]`, so `REF = [anchor]`.
//! * Pure deletion (`ilen < 0`, no stored bytes): `REF = N * (1 - ilen)`,
//!   `ALT = N`, a clean anchor.
//!
//! ## Fields
//!
//! INFO and FORMAT values are read back from the SVAR2 field sidecars at the
//! call's provenance: var_key values are per call, dense INFO per row, dense
//! FORMAT per `(row, original sample)`. INFO comes from the first carrier
//! call; FORMAT goes per carrier sample ([`FormatVals::ByCarrier`]). A value
//! equal to its dtype's missing sentinel (fields stored without a `default`)
//! is re-staged as the staged missing sentinel, so it encodes back to the
//! same sentinel.
//!
//! SVAR2 has no missingness, so the conversion runs with missing tracking off
//! and the SVAR3 store's `missingness` is `"unknown"`.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::error::ConversionError;
use crate::field::{FieldCategory, FieldSpec};
use crate::layout::{ContigPaths, FieldSub};
use crate::query::ContigReader;
use crate::query::decode::decode_keyref;
use crate::query::field::{FieldValue, FieldView};
use crate::query::sidecar::{as_bytes, as_u32};
use crate::record_source::{Calls, CarrierFormat, Carriers, FormatVals, RawRecord, RecordSource};
use crate::rvk::{snp_code_to_key, unpack_snp_key_at};
use crate::spine::KeyRef;

const SNP: u8 = 0;
const INDEL: u8 = 1;

/// Where one carrier's call lives in the SVAR2 store.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Prov {
    /// Absolute call index into `var_key/{snp,indel}`.
    Vk(usize),
    /// Row of `dense/{snp,indel}`.
    Dense(usize),
}

/// One requested field's four sub-stream views.
pub(crate) struct Field {
    pub(crate) spec: FieldSpec,
    /// Indexed by [`sub_idx`].
    pub(crate) views: Vec<FieldView>,
}

pub(crate) fn sub_idx(class: u8, prov: Prov) -> usize {
    match (class, prov) {
        (SNP, Prov::Vk(_)) => 0,
        (_, Prov::Vk(_)) => 1,
        (SNP, Prov::Dense(_)) => 2,
        (_, Prov::Dense(_)) => 3,
    }
}

/// `v` as a staged f64. A dtype sentinel (fields stored without a default)
/// maps to the staged missing sentinel.
pub(crate) fn to_f64(v: FieldValue, spec: &FieldSpec) -> f64 {
    let sentinel = spec.default.is_none()
        && match v {
            FieldValue::I8(x) => x == i8::MIN,
            FieldValue::I16(x) => x == i16::MIN,
            FieldValue::I32(x) => x == i32::MIN,
            FieldValue::U8(x) => x == u8::MAX,
            FieldValue::U16(x) => x == u16::MAX,
            FieldValue::U32(x) => x == u32::MAX,
            FieldValue::F16(x) => x.is_nan(),
            FieldValue::F32(x) => x.is_nan(),
            FieldValue::Bool(_) => false,
        };
    if sentinel {
        return spec.missing_sentinel();
    }
    match v {
        FieldValue::Bool(x) => f64::from(u8::from(x)),
        FieldValue::I8(x) => x.into(),
        FieldValue::U8(x) => x.into(),
        FieldValue::I16(x) => x.into(),
        FieldValue::U16(x) => x.into(),
        FieldValue::I32(x) => x.into(),
        FieldValue::U32(x) => x.into(),
        FieldValue::F16(x) => x.into(),
        FieldValue::F32(x) => x.into(),
    }
}

/// Whether `pos` lies in one of `regions` (sorted by start, non-overlapping,
/// half-open). Empty = no filter.
pub(crate) fn in_regions(regions: &[(u32, u32)], pos: u32) -> bool {
    if regions.is_empty() {
        return true;
    }
    let i = regions.partition_point(|&(s, _)| s <= pos);
    i > 0 && pos < regions[i - 1].1
}

/// Open the sidecars of `fields` on `{store}/{chrom}`, matched by category and
/// name. Returns `(info, format)`, each in spec order.
pub(crate) fn open_fields(
    store: &str,
    chrom: &str,
    n_samples: usize,
    fields: &[FieldSpec],
) -> Result<(Vec<Field>, Vec<Field>), ConversionError> {
    let paths = ContigPaths::new(store, chrom);
    let mut info = Vec::new();
    let mut format = Vec::new();
    for spec in fields {
        let cat = match spec.category {
            FieldCategory::Info => "info",
            FieldCategory::Format => "format",
        };
        let views = [
            FieldSub::VkSnp,
            FieldSub::VkIndel,
            FieldSub::DenseSnp,
            FieldSub::DenseIndel,
        ]
        .into_iter()
        .map(|sub| FieldView::open(&paths, cat, &spec.name, sub, spec.dtype, n_samples))
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|e| ConversionError::Io {
            context: format!("open SVAR2 field {cat}/{} on {chrom}", spec.name),
            source: e,
        })?;
        let f = Field {
            spec: spec.clone(),
            views,
        };
        match spec.category {
            FieldCategory::Info => info.push(f),
            FieldCategory::Format => format.push(f),
        }
    }
    Ok((info, format))
}

/// Per-stream cursor: `[next, end)` into the stream's absolute index space.
struct Cursor {
    class: u8,
    /// `Some(out_hap)` for a var_key column, `None` for a dense table.
    out_hap: Option<u32>,
    next: usize,
    end: usize,
}

pub struct Svar2RecordSource {
    reader: ContigReader,
    ploidy: usize,
    /// Output hap `j` reads original hap `orig_haps[j]`.
    orig_haps: Vec<usize>,
    /// Output sample `s` is original sample `orig_samples[s]`.
    orig_samples: Vec<usize>,
    cursors: Vec<Cursor>,
    /// `Reverse((pos, class, key, stream))`.
    heap: BinaryHeap<Reverse<(u32, u8, u32, u32)>>,
    /// Sorted by start, non-overlapping; empty = no filter. A record is kept
    /// iff its position lies in one (`"pos"` overlap).
    regions: Vec<(u32, u32)>,
    info: Vec<Field>,
    format: Vec<Field>,
    /// Scratch: `(out_hap, prov)` of the current atom.
    carriers: Vec<(u32, Prov)>,
}

impl Svar2RecordSource {
    /// Open `{store}/{chrom}` (an SVAR2 store of `n_samples` samples at
    /// `ploidy`). `sample_idx[s]` is the original sample index of output
    /// sample `s`. `fields` are the output specs in spec order (INFO and
    /// FORMAT, matched to the store's sidecars by category and name).
    pub fn new(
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

        let orig_haps: Vec<usize> = sample_idx
            .iter()
            .flat_map(|&s| (0..ploidy).map(move |p| s * ploidy + p))
            .collect();
        let mut cursors = Vec::with_capacity(2 * orig_haps.len() + 2);
        for (j, &h) in orig_haps.iter().enumerate() {
            for (class, view) in [(SNP, &reader.vk_snp), (INDEL, &reader.vk_indel)] {
                let r = view.column(h);
                cursors.push(Cursor {
                    class,
                    out_hap: Some(j as u32),
                    next: r.start,
                    end: r.end,
                });
            }
        }
        for (class, view) in [(SNP, &reader.dense_snp), (INDEL, &reader.dense_indel)] {
            cursors.push(Cursor {
                class,
                out_hap: None,
                next: 0,
                end: view.as_ref().map_or(0, |d| d.n_dense_variants),
            });
        }
        regions.sort_unstable();
        let mut src = Self {
            reader,
            ploidy,
            orig_haps,
            orig_samples: sample_idx.to_vec(),
            cursors,
            heap: BinaryHeap::new(),
            regions,
            info,
            format,
            carriers: Vec::new(),
        };
        for i in 0..src.cursors.len() {
            src.push_head(i);
        }
        Ok(src)
    }

    /// `(pos, key)` of stream `i`'s element `idx`. SNP keys are 2-bit codes.
    fn entry(&self, i: usize, idx: usize) -> (u32, u32) {
        let c = &self.cursors[i];
        let r = &self.reader;
        match (c.out_hap.is_some(), c.class) {
            (true, SNP) => (
                r.vk_snp.positions()[idx],
                u32::from(unpack_snp_key_at(as_bytes(&r.vk_snp.keys), idx)),
            ),
            (true, _) => (r.vk_indel.positions()[idx], as_u32(&r.vk_indel.keys)[idx]),
            (false, SNP) => {
                let d = r.dense_snp.as_ref().expect("non-empty dense snp stream");
                (
                    d.positions()[idx],
                    u32::from(unpack_snp_key_at(as_bytes(&d.keys), idx)),
                )
            }
            (false, _) => {
                let d = r
                    .dense_indel
                    .as_ref()
                    .expect("non-empty dense indel stream");
                (d.positions()[idx], as_u32(&d.keys)[idx])
            }
        }
    }

    fn push_head(&mut self, i: usize) {
        let c = &self.cursors[i];
        if c.next < c.end {
            let (pos, key) = self.entry(i, c.next);
            self.heap.push(Reverse((pos, c.class, key, i as u32)));
        }
    }

    fn value(&self, f: &Field, class: u8, prov: Prov, out_sample: Option<usize>) -> f64 {
        let view = &f.views[sub_idx(class, prov)];
        let v = match (prov, out_sample) {
            (Prov::Dense(row), Some(s)) => view.format_at(row, self.orig_samples[s]),
            (Prov::Dense(i) | Prov::Vk(i), _) => view.value_at(i),
        };
        to_f64(v, &f.spec)
    }

    /// Build the record for the atom `(pos, class, key)` from `self.carriers`.
    fn build(&mut self, pos: u32, class: u8, key: u32) -> RawRecord {
        self.carriers.sort_by_key(|&(h, _)| h);
        self.carriers.dedup_by_key(|&mut (h, _)| h);
        let uniform = if class == SNP {
            snp_code_to_key(key as u8)
        } else {
            key
        };
        let call = decode_keyref(
            KeyRef {
                position: pos,
                key: uniform,
            },
            self.reader.lut.as_ref(),
        );
        let (reference, alt) = if call.ilen == 0 {
            let refb = if call.alt[0] == b'A' { b'C' } else { b'A' };
            (vec![refb], call.alt)
        } else if call.ilen > 0 {
            (vec![call.alt[0]], call.alt)
        } else {
            (vec![b'N'; (1 - call.ilen) as usize], vec![b'N'])
        };

        let mut cs = Carriers::new();
        for &(h, _) in &self.carriers {
            cs.push(h, 1);
        }
        let first = self.carriers[0].1;
        let info_raw = self
            .info
            .iter()
            .map(|f| Some(vec![self.value(f, class, first, None)]))
            .collect();
        let mut cf = CarrierFormat::new(self.format.len());
        if !self.format.is_empty() {
            let mut vals = Vec::with_capacity(self.format.len());
            let mut last: Option<usize> = None;
            for &(h, prov) in &self.carriers {
                let s = h as usize / self.ploidy;
                if last == Some(s) {
                    continue;
                }
                last = Some(s);
                vals.clear();
                vals.extend(
                    self.format
                        .iter()
                        .map(|f| self.value(f, class, prov, Some(s))),
                );
                cf.push_sample(s as u32, &vals);
            }
        }
        RawRecord {
            pos,
            reference,
            alts: vec![alt],
            calls: Calls::Sparse(cs),
            info_raw,
            format_vals: FormatVals::ByCarrier(cf),
            global_idx: -1,
        }
    }
}

impl RecordSource for Svar2RecordSource {
    fn next_record(&mut self) -> Result<Option<RawRecord>, ConversionError> {
        loop {
            let Some(&Reverse((pos, class, key, _))) = self.heap.peek() else {
                return Ok(None);
            };
            self.carriers.clear();
            while let Some(&Reverse((p, c, k, i))) = self.heap.peek() {
                if (p, c, k) != (pos, class, key) {
                    break;
                }
                self.heap.pop();
                let i = i as usize;
                let idx = self.cursors[i].next;
                match self.cursors[i].out_hap {
                    Some(j) => self.carriers.push((j, Prov::Vk(idx))),
                    None => {
                        let d = if class == SNP {
                            self.reader.dense_snp.as_ref()
                        } else {
                            self.reader.dense_indel.as_ref()
                        }
                        .expect("dense stream implies table");
                        for (j, &h) in self.orig_haps.iter().enumerate() {
                            if d.carried(h, idx) {
                                self.carriers.push((j as u32, Prov::Dense(idx)));
                            }
                        }
                    }
                }
                self.cursors[i].next += 1;
                self.push_head(i);
            }
            if self.carriers.is_empty() || !in_regions(&self.regions, pos) {
                continue;
            }
            return Ok(Some(self.build(pos, class, key)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_regions_empty_keeps_everything() {
        assert!(in_regions(&[], 0));
        assert!(in_regions(&[], u32::MAX));
    }

    #[test]
    fn in_regions_is_half_open() {
        let r = [(10, 20), (20, 21), (30, 40)];
        for pos in [10, 19, 20, 30, 39] {
            assert!(in_regions(&r, pos), "{pos} should be kept");
        }
        for pos in [0, 9, 21, 29, 40, u32::MAX] {
            assert!(!in_regions(&r, pos), "{pos} should be dropped");
        }
    }
}
