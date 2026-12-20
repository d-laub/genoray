//! Byte-balanced work-unit boundaries for indexed VCF/BCF contigs.
//!
//! Equal-bp units are wildly unequal work where variant density varies (a
//! dense shard held up every other reader in #249). The BGZF virtual offsets
//! in the `.tbi` / `.csi` index say how many COMPRESSED bytes precede each
//! 16 kb window, and compressed bytes track decode + genotype-parse work far
//! better than base pairs do. This module decodes those per-window offsets
//! from the index file (TBI linear index / CSI leaf-bin `loff`s; see
//! [`leaf_offsets`]) and picks cut positions so every unit spans ~equal
//! compressed bytes. If the index file can't be read directly it falls back to
//! `hts_itr_query` lookups.
//!
//! The cuts only choose WHERE units start. Ownership stays "record POS in
//! `[own_start, own_end)`" (see `ChunkAssembler::owned_range`), so any set of
//! cuts partitions the contig exactly and the store is byte-identical to the
//! equal-bp plan; a bad or missing index can only unbalance, never corrupt.

use std::ffi::CString;

use rust_htslib::bcf::Read as _;
use rust_htslib::htslib as hts;

use crate::error::ConversionError;

/// Sampling stride for the offset lookups: the finest granularity of the
/// linear index (`min_shift = 14`) both `tabix` and `bcftools index -c` use.
pub const WINDOW_BP: u32 = 1 << 14;

/// A loaded index plus the contig's tid in it.
struct ContigIndex {
    idx: *mut hts::hts_idx_t,
    tbx: *mut hts::tbx_t,
    tid: i32,
}

impl Drop for ContigIndex {
    fn drop(&mut self) {
        // SAFETY: both pointers are owned by `self`; `tbx` owns `idx` when set.
        unsafe {
            if !self.tbx.is_null() {
                hts::tbx_destroy(self.tbx);
            } else if !self.idx.is_null() {
                hts::hts_idx_destroy(self.idx);
            }
        }
    }
}

fn input_err(msg: String) -> ConversionError {
    ConversionError::Input(msg)
}

impl ContigIndex {
    fn open(path: &str, chrom: &str) -> Result<Self, ConversionError> {
        let c_path = CString::new(path).map_err(|e| input_err(e.to_string()))?;
        let c_chrom = CString::new(chrom).map_err(|e| input_err(e.to_string()))?;
        // SAFETY: plain htslib calls on valid C strings; every non-null
        // return is owned by the `ContigIndex` built below (or freed).
        unsafe {
            let fp = hts::hts_open(c_path.as_ptr(), c"r".as_ptr());
            if fp.is_null() {
                return Err(input_err(format!("cannot open '{path}'")));
            }
            let fmt = (*hts::hts_get_format(fp)).format;
            hts::hts_close(fp);
            if fmt == hts::htsExactFormat_bcf {
                // BCF: the index tid is the header's contig id.
                let rdr = rust_htslib::bcf::Reader::from_path(path)
                    .map_err(|e| input_err(format!("cannot read BCF header of '{path}': {e}")))?;
                let tid = rdr.header().name2rid(chrom.as_bytes()).map_err(|_| {
                    ConversionError::ContigNotInHeader {
                        chrom: chrom.to_string(),
                    }
                })?;
                let idx = hts::hts_idx_load3(c_path.as_ptr(), std::ptr::null(), 0, 0);
                if idx.is_null() {
                    return Err(input_err(format!("no .csi index for '{path}'")));
                }
                Ok(Self {
                    idx,
                    tbx: std::ptr::null_mut(),
                    tid: tid as i32,
                })
            } else {
                // VCF.gz: the index's own name table (first-appearance order,
                // which can differ from header order) defines the tid.
                let tbx = hts::tbx_index_load3(c_path.as_ptr(), std::ptr::null(), 0);
                if tbx.is_null() {
                    return Err(input_err(format!("no .tbi/.csi index for '{path}'")));
                }
                let tid = hts::tbx_name2id(tbx, c_chrom.as_ptr());
                let me = Self {
                    idx: (*tbx).idx,
                    tbx,
                    tid,
                };
                if tid < 0 {
                    return Err(ConversionError::ContigNotInHeader {
                        chrom: chrom.to_string(),
                    });
                }
                Ok(me)
            }
        }
    }

    /// BGZF block address of the first/last chunk overlapping `[beg, end)`,
    /// i.e. `(first.u >> 16, last.v >> 16)`; `None` if the query is empty.
    fn span(&self, beg: u32, end: u32) -> Option<(u64, u64)> {
        // SAFETY: `idx` is live for `&self`; the iterator is destroyed before
        // return and `off[0..n_off]` is valid while it lives. `readrec` is
        // only stored by htslib, never called, since we do not iterate.
        unsafe {
            let it = hts::hts_itr_query(self.idx, self.tid, beg as i64, end as i64, None);
            if it.is_null() {
                return None;
            }
            let n = (*it).n_off;
            let out = (n > 0).then(|| {
                let off = std::slice::from_raw_parts((*it).off, n as usize);
                (off[0].u >> 16, off[n as usize - 1].v >> 16)
            });
            hts::hts_itr_destroy(it);
            out
        }
    }
}

/// Per-window "first record" virtual offsets of one contig, read straight from
/// the index file (see [`leaf_offsets`]). `off[w]` is the virtual offset of the
/// first record overlapping window `w` (`pos >> shift`), or of the next data if
/// the window is empty: monotone, with no coarse-bin outliers.
#[derive(Debug)]
struct LeafOffsets {
    shift: u32,
    off: Vec<u64>,
}

/// Little-endian reader over a BGZF stream (the index files are BGZF).
struct BgzfReader(*mut hts::BGZF);

impl Drop for BgzfReader {
    fn drop(&mut self) {
        // SAFETY: owned, non-null handle.
        unsafe { hts::bgzf_close(self.0) };
    }
}

impl BgzfReader {
    fn open(path: &str) -> Option<Self> {
        let c = CString::new(path).ok()?;
        // SAFETY: valid C strings; null is handled.
        let fp = unsafe { hts::bgzf_open(c.as_ptr(), c"r".as_ptr()) };
        (!fp.is_null()).then_some(Self(fp))
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Option<()> {
        // SAFETY: `buf` is valid for `buf.len()` bytes.
        let n = unsafe { hts::bgzf_read(self.0, buf.as_mut_ptr().cast(), buf.len()) };
        (n >= 0 && n as usize == buf.len()).then_some(())
    }

    fn skip(&mut self, mut n: u64) -> Option<()> {
        let mut scratch = [0u8; 1 << 14];
        while n > 0 {
            let k = n.min(scratch.len() as u64) as usize;
            self.read_exact(&mut scratch[..k])?;
            n -= k as u64;
        }
        Some(())
    }

    fn i32(&mut self) -> Option<i32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Some(i32::from_le_bytes(b))
    }

    fn u32(&mut self) -> Option<u32> {
        self.i32().map(|v| v as u32)
    }

    fn u64(&mut self) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Some(u64::from_le_bytes(b))
    }

    fn count(&mut self) -> Option<u64> {
        u64::try_from(self.i32()?).ok()
    }
}

/// Candidate index paths, in htslib's search order: an embedded `##idx##`
/// name, `{path}.{ext}`, then the data file's last extension swapped for `ext`.
fn index_candidates(path: &str, ext: &str) -> Vec<String> {
    if let Some((_, idx)) = path.split_once("##idx##") {
        return vec![idx.to_string()];
    }
    let mut v = vec![format!("{path}.{ext}")];
    let name_start = path.rfind('/').map_or(0, |i| i + 1);
    if let Some(dot) = path[name_start..].rfind('.') {
        v.push(format!("{}.{ext}", &path[..name_start + dot]));
    }
    v
}

/// Decode the target contig's filled per-window offsets from the `.tbi` / `.csi`
/// file itself. htslib's builder fills empty linear-index windows with the next
/// window's offset, so this is exactly "first record overlapping the window, or
/// next data" -- unlike `hts_itr_query`, which for an empty window may return a
/// far-ahead (or, via a coarse bin's `loff`, far-behind) chunk of a coarse
/// ancestor bin. TBI stores the linear index; CSI has none, but each bin stores
/// the (filled) linear offset at its start as `loff`, so the leaf bins give it.
///
/// `None` if the index file cannot be located or parsed.
fn leaf_offsets(ix: &ContigIndex, path: &str) -> Option<LeafOffsets> {
    // SAFETY: `ix.idx` is live.
    let (ext, is_csi) = match unsafe { hts::hts_idx_fmt(ix.idx) } as u32 {
        hts::HTS_FMT_CSI => ("csi", true),
        hts::HTS_FMT_TBI => ("tbi", false),
        _ => return None,
    };
    let tid = u64::try_from(ix.tid).ok()?;
    index_candidates(path, ext).iter().find_map(|c| {
        let mut r = BgzfReader::open(c)?;
        if is_csi {
            parse_csi(&mut r, tid)
        } else {
            parse_tbi(&mut r, tid)
        }
    })
}

fn parse_tbi(r: &mut BgzfReader, tid: u64) -> Option<LeafOffsets> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"TBI\x01" {
        return None;
    }
    let n_ref = r.count()?;
    r.skip(6 * 4)?; // format, col_seq, col_beg, col_end, meta, skip
    let l_nm = r.count()?;
    r.skip(l_nm)?;
    for t in 0..n_ref {
        let n_bin = r.count()?;
        for _ in 0..n_bin {
            r.skip(4)?; // bin id
            let n_chunk = r.count()?;
            r.skip(16 * n_chunk)?;
        }
        let n_intv = r.count()?;
        if t == tid {
            let off = (0..n_intv).map(|_| r.u64()).collect::<Option<Vec<_>>>()?;
            return Some(LeafOffsets { shift: 14, off });
        }
        r.skip(8 * n_intv)?;
    }
    None
}

fn parse_csi(r: &mut BgzfReader, tid: u64) -> Option<LeafOffsets> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"CSI\x01" {
        return None;
    }
    let shift = u32::try_from(r.i32()?).ok()?;
    let depth = u32::try_from(r.i32()?).ok()?;
    if shift == 0 || shift > 31 || depth == 0 || 3 * depth > 40 {
        return None;
    }
    let l_aux = r.count()?;
    r.skip(l_aux)?;
    let n_ref = r.count()?;
    let first_leaf = ((1u64 << (3 * depth)) - 1) / 7;
    let n_leaf = 1u64 << (3 * depth);
    for t in 0..n_ref {
        let n_bin = r.count()?;
        let mut leaves: Vec<(u64, u64)> = Vec::new(); // (window, loff)
        for _ in 0..n_bin {
            let bin = u64::from(r.u32()?);
            let loff = r.u64()?;
            let n_chunk = r.count()?;
            r.skip(16 * n_chunk)?;
            if t == tid && (first_leaf..first_leaf + n_leaf).contains(&bin) {
                leaves.push((bin - first_leaf, loff));
            }
        }
        if t != tid {
            continue;
        }
        leaves.sort_unstable();
        // Missing leaf bins take the next existing leaf bin's loff; windows
        // past the last one are left out (callers map them to the range end).
        let last = usize::try_from(leaves.last()?.0).ok()?;
        let mut off = vec![0u64; last + 1];
        let mut w = last + 1;
        for &(win, loff) in leaves.iter().rev() {
            let win = win as usize;
            off[win..w].fill(loff);
            w = win;
        }
        off[..w].fill(leaves[0].1);
        return Some(LeafOffsets { shift, off });
    }
    None
}

/// `(pos, cumulative compressed bytes before pos)` samples of one owned range:
/// ascending in `pos`, first at `start`, last at `end`.
pub type RangeCum = Vec<(u32, u64)>;

/// Sample the cumulative compressed-byte curve of each owned range.
pub fn cumulative_bytes(
    vcf_path: &str,
    chrom: &str,
    owned: &[(u32, u32)],
) -> Result<Vec<RangeCum>, ConversionError> {
    let ix = ContigIndex::open(vcf_path, chrom)?;
    let leaf = leaf_offsets(&ix, vcf_path);
    Ok(owned
        .iter()
        .map(|&(s, e)| range_cum(&ix, leaf.as_ref(), s, e))
        .collect())
}

/// Cumulative-byte curve of `[s, e)`. With `leaf` (the normal case) each
/// window's block comes from the index's own filled linear offsets. Without it
/// (index file not found / not parseable) fall back to per-window
/// `hts_itr_query` lookups under a forward running max: that is exact except
/// that a gap window can return a far-ahead coarse-bin chunk and stall the
/// curve across the gap (#256), which only unbalances the plan.
fn range_cum(ix: &ContigIndex, leaf: Option<&LeafOffsets>, s: u32, e: u32) -> RangeCum {
    let mut pos: Vec<u32> = vec![s];
    let mut p = (s / WINDOW_BP + 1).saturating_mul(WINDOW_BP);
    while p < e {
        pos.push(p);
        p = p.saturating_add(WINDOW_BP);
    }
    let Some((first, end_blk)) = ix.span(s, e) else {
        // No data in the range: a flat curve, nothing to balance.
        return vec![(s, 0), (e, 0)];
    };
    let blk: Vec<u64> = match leaf {
        // Windows past the end of the offsets have no data after them.
        Some(l) => pos
            .iter()
            .map(|&p| {
                l.off
                    .get((p >> l.shift) as usize)
                    .map_or(end_blk, |&o| o >> 16)
            })
            .collect(),
        None => pos
            .iter()
            .map(|&p| ix.span(p, p + 1).map_or(end_blk, |(b, _)| b))
            .collect(),
    };
    let mut run = first;
    let mut out: RangeCum = pos
        .iter()
        .zip(&blk)
        .map(|(&p, &b)| {
            run = run.max(b.clamp(first, end_blk));
            (p, run - first)
        })
        .collect();
    out.push((e, end_blk.max(run) - first));
    out
}

/// Choose cut positions so `n_units` units hold ~equal bytes.
///
/// `curves` are [`cumulative_bytes`] outputs, one per owned range, in order.
/// Cuts land on sampled positions strictly inside a range. A cut is dropped
/// if it would leave either neighbouring unit narrower than `min_span` bp, so
/// the result may hold fewer than `n_units - 1` cuts but never an undersized
/// unit. Returns ascending, distinct cuts.
pub fn balanced_cuts(
    curves: &[RangeCum],
    owned: &[(u32, u32)],
    n_units: usize,
    min_span: u32,
) -> Vec<u32> {
    debug_assert_eq!(curves.len(), owned.len());
    let total: u64 = curves.iter().map(|c| c.last().map_or(0, |p| p.1)).sum();
    if n_units < 2 || total == 0 {
        return Vec::new();
    }
    let mut cuts = Vec::new();
    let mut prefix = 0u64;
    let mut k = 1u64; // next target is k * total / n_units
    let mut prev_cut: Option<u32> = None;
    for (curve, &(rs, re)) in curves.iter().zip(owned) {
        let range_total = curve.last().map_or(0, |p| p.1);
        let mut last_in_range = rs;
        while k < n_units as u64 {
            let target = (u128::from(total) * u128::from(k) / n_units as u128) as u64;
            if target >= prefix + range_total && range_total > 0
                || (range_total == 0 && target > prefix)
            {
                break; // belongs to a later range
            }
            // First sample whose cumulative bytes reach the target.
            let want = target.saturating_sub(prefix);
            let i = curve.partition_point(|&(_, c)| c < want);
            let pos = curve.get(i).map_or(re, |&(p, _)| p);
            k += 1;
            let floor = prev_cut
                .filter(|&c| c > rs)
                .map_or(rs, |c| c.max(last_in_range));
            if pos >= re || pos < floor.saturating_add(min_span) || re - pos < min_span {
                continue;
            }
            cuts.push(pos);
            prev_cut = Some(pos);
            last_in_range = pos;
        }
        prefix += range_total;
    }
    cuts
}

/// Byte-balanced replacement for `plan_vcf_shards`: ~`n_units` units of equal
/// compressed size over the coalesced `regions`, none narrower than
/// [`crate::shard::MIN_UNIT_SPAN_BP`], padded by `L_MAX` like the equal-bp plan.
pub(crate) fn plan_byte_balanced_shards(
    vcf_path: &str,
    chrom: &str,
    regions: &[(u32, u32)],
    n_units: usize,
) -> Result<Option<Vec<crate::vcf_reader::VcfShard>>, ConversionError> {
    plan_byte_balanced_shards_with(
        vcf_path,
        chrom,
        regions,
        n_units,
        crate::shard::MIN_UNIT_SPAN_BP,
    )
}

/// [`plan_byte_balanced_shards`] with an explicit minimum unit span.
///
/// `Ok(None)` when the owned ranges span fewer than `2 * min_span` bp (no
/// room for two floor-sized units), or when more than one unit was asked for
/// but the index yields no cut (all bytes in one sampled block): byte
/// balancing has nothing to do and the caller keeps the plain equal-bp plan
/// (which is also what lets small inputs still shard, as the sharded-path
/// tests rely on).
pub(crate) fn plan_byte_balanced_shards_with(
    vcf_path: &str,
    chrom: &str,
    regions: &[(u32, u32)],
    n_units: usize,
    min_span: u32,
) -> Result<Option<Vec<crate::vcf_reader::VcfShard>>, ConversionError> {
    let owned = crate::vcf_reader::coalesce_fetch_regions(regions.to_vec(), chrom)?;
    let span: u64 = owned.iter().map(|&(s, e)| u64::from(e - s)).sum();
    if span < 2 * u64::from(min_span) {
        return Ok(None);
    }
    let curves = cumulative_bytes(vcf_path, chrom, &owned)?;
    let cuts = balanced_cuts(&curves, &owned, n_units, min_span);
    // No cut at all while more than one unit was asked for means the index
    // carries no usable byte signal (e.g. the whole contig sits in one BGZF
    // block): fall back to equal-bp units rather than collapse to one unit.
    if cuts.is_empty() && n_units >= 2 {
        return Ok(None);
    }
    Ok(Some(
        crate::shard::plan_ranges_at(&owned, &cuts, crate::normalize::L_MAX)
            .into_iter()
            .map(crate::vcf_reader::VcfShard::from)
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear(s: u32, e: u32, bytes_per_bp: u64) -> RangeCum {
        let mut v = vec![];
        let mut p = s;
        while p < e {
            v.push((p, u64::from(p - s) * bytes_per_bp));
            p = (p / WINDOW_BP + 1) * WINDOW_BP;
        }
        v.push((e, u64::from(e - s) * bytes_per_bp));
        v
    }

    #[test]
    fn uniform_density_gives_even_cuts() {
        let owned = [(0u32, 1 << 20)];
        let cuts = balanced_cuts(&[linear(0, 1 << 20, 3)], &owned, 8, WINDOW_BP);
        assert_eq!(cuts.len(), 7);
        for (i, &c) in cuts.iter().enumerate() {
            assert_eq!(c, ((i as u32 + 1) << 20) / 8);
        }
    }

    #[test]
    fn hotspot_gets_more_units() {
        // 10x density in [256k, 512k): that quarter holds 10/(10+3)... of bytes.
        let (s, e) = (0u32, 1 << 20);
        let mut curve = vec![];
        let mut acc = 0u64;
        let mut p = s;
        while p < e {
            curve.push((p, acc));
            let dens = if (1 << 18..1 << 19).contains(&p) {
                10
            } else {
                1
            };
            acc += u64::from(WINDOW_BP) * dens;
            p += WINDOW_BP;
        }
        curve.push((e, acc));
        let cuts = balanced_cuts(&[curve], &[(s, e)], 8, WINDOW_BP);
        let in_hot = cuts
            .iter()
            .filter(|&&c| (1 << 18..1 << 19).contains(&c))
            .count();
        assert!(in_hot >= 4, "{cuts:?}");
    }

    #[test]
    fn min_span_is_respected_and_cuts_stay_inside() {
        let owned = [(0u32, 10 * WINDOW_BP), (50 * WINDOW_BP, 60 * WINDOW_BP)];
        let curves: Vec<_> = owned.iter().map(|&(s, e)| linear(s, e, 1)).collect();
        let min = 3 * WINDOW_BP;
        let cuts = balanced_cuts(&curves, &owned, 50, min);
        let mut bounds: Vec<u32> = vec![];
        for &(s, e) in &owned {
            bounds.push(s);
            bounds.extend(cuts.iter().copied().filter(|&c| c > s && c < e));
            bounds.push(e);
            // each range's units are all >= min
            let b = std::mem::take(&mut bounds);
            assert!(b.windows(2).all(|w| w[1] - w[0] >= min), "{b:?}");
        }
        assert!(
            cuts.iter()
                .all(|&c| owned.iter().any(|&(s, e)| c > s && c < e))
        );
    }

    #[test]
    fn empty_or_flat_curves_give_no_cuts() {
        assert!(balanced_cuts(&[vec![(0, 0), (100, 0)]], &[(0, 100)], 8, 1).is_empty());
        assert!(balanced_cuts(&[linear(0, 1000, 1)], &[(0, 1000)], 1, 1).is_empty());
    }

    /// Real BCF + CSI: 10x record density in the middle third; every unit of
    /// the byte-balanced plan must hold ~equal record counts (records are the
    /// proxy for compressed bytes here since genotypes are i.i.d.).
    #[test]
    fn real_index_balances_a_density_hotspot() {
        use rust_htslib::bcf::record::GenotypeAllele;
        use rust_htslib::bcf::{Format, Header, Writer};
        let dir = std::env::temp_dir().join(format!("w4_split_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("hot.bcf");
        let n_samples = 40usize;
        let len = 6_000_000u32;
        let mut header = Header::new();
        header.push_record(format!("##contig=<ID=chrT,length={len}>").as_bytes());
        header.push_record(b"##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">");
        for i in 0..n_samples {
            header.push_sample(format!("s{i}").as_bytes());
        }
        let mut positions = Vec::new();
        {
            let mut w = Writer::from_path(&path, &header, false, Format::Bcf).unwrap();
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let mut pos = 1000u32;
            while pos < len - 1000 {
                let hot = (len / 3..2 * len / 3).contains(&pos);
                pos += 1 + (next() % if hot { 40 } else { 400 }) as u32;
                let mut r = w.empty_record();
                r.set_rid(Some(0));
                r.set_pos(i64::from(pos));
                r.set_alleles(&[b"A", b"G"]).unwrap();
                let gts: Vec<GenotypeAllele> = (0..n_samples)
                    .flat_map(|_| {
                        let x = next();
                        [
                            GenotypeAllele::Unphased((x & 1) as i32),
                            GenotypeAllele::Unphased(((x >> 9) & 1) as i32),
                        ]
                    })
                    .collect();
                r.push_genotypes(&gts).unwrap();
                w.write(&r).unwrap();
                positions.push(pos);
            }
        }
        rust_htslib::bcf::index::build(&path, None, 0, rust_htslib::bcf::index::Type::Csi(14))
            .unwrap();
        let p = path.to_str().unwrap();
        let n_units = 12;
        let shards = plan_byte_balanced_shards_with(p, "chrT", &[(0, len)], n_units, WINDOW_BP)
            .unwrap()
            .unwrap();
        // exact partition
        assert_eq!(shards.first().unwrap().own_start, 0);
        assert_eq!(shards.last().unwrap().own_end, len);
        assert!(shards.windows(2).all(|w| w[0].own_end == w[1].own_start));
        assert!(shards.len() >= n_units - 2, "{}", shards.len());
        let counts: Vec<usize> = shards
            .iter()
            .map(|s| {
                positions
                    .iter()
                    .filter(|&&q| q >= s.own_start && q < s.own_end)
                    .count()
            })
            .collect();
        let mean = positions.len() as f64 / shards.len() as f64;
        for c in &counts {
            assert!(
                (*c as f64 - mean).abs() / mean < 0.15,
                "unit record counts {counts:?} (mean {mean})"
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[derive(Clone, Copy, Debug)]
    enum Kind {
        Csi,
        Tbi,
    }

    const GAP: (u32, u32) = (3_000_000, 9_000_000);
    const SV: (u32, u32) = (16_500_000, 17_000_000); // crosses 2^24
    const GAP_LEN: u32 = 20_500_000;

    /// Write a gapped test file (data on `[100k, data_end)` minus `GAP`, plus
    /// one SV record at `SV.0` spanning to `SV.1`), index it, and return
    /// `(dir, path, record positions)`.
    fn write_gap_file(
        tag: &str,
        kind: Kind,
        data_end: u32,
    ) -> (std::path::PathBuf, String, Vec<u32>) {
        use rust_htslib::bcf::index::{Type, build};
        use rust_htslib::bcf::record::GenotypeAllele;
        use rust_htslib::bcf::{Format, Header, Writer};
        let dir = std::env::temp_dir().join(format!("w4_{tag}_{kind:?}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(match kind {
            Kind::Csi => "gap.bcf",
            Kind::Tbi => "gap.vcf.gz",
        });
        let n_samples = 40usize;
        let mut header = Header::new();
        // A leading contig, so `leaf_offsets` must parse past another ref
        // (bins, chunks and linear index) to reach chrG at tid 1.
        header.push_record(b"##contig=<ID=chrA,length=3000000>");
        header.push_record(format!("##contig=<ID=chrG,length={GAP_LEN}>").as_bytes());
        header.push_record(b"##INFO=<ID=END,Number=1,Type=Integer,Description=\"End\">");
        header.push_record(b"##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">");
        for i in 0..n_samples {
            header.push_sample(format!("s{i}").as_bytes());
        }
        let fmt = match kind {
            Kind::Csi => Format::Bcf,
            Kind::Tbi => Format::Vcf,
        };
        let mut positions = Vec::new();
        {
            let mut w = Writer::from_path(&path, &header, false, fmt).unwrap();
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            // chrA: sparse records plus one long one (a coarse bin with chunks).
            for (i, a) in (1_000..2_000_000u32).step_by(997).enumerate() {
                let mut r = w.empty_record();
                r.set_rid(Some(0));
                r.set_pos(i64::from(a));
                r.set_alleles(&[b"A", b"G"]).unwrap();
                if i == 500 {
                    r.push_info_integer(b"END", &[2_500_000]).unwrap();
                }
                let gts = vec![GenotypeAllele::Unphased(0); 2 * n_samples];
                r.push_genotypes(&gts).unwrap();
                w.write(&r).unwrap();
            }
            let mut pos = 100_000u32;
            let mut sv_done = false;
            while pos < data_end - 1000 {
                pos += 1 + (next() % 800) as u32;
                if (GAP.0..GAP.1).contains(&pos) {
                    pos = GAP.1;
                }
                let is_sv = !sv_done && pos >= SV.0;
                if is_sv {
                    sv_done = true;
                }
                let mut r = w.empty_record();
                r.set_rid(Some(1));
                r.set_pos(i64::from(pos));
                r.set_alleles(&[b"A", b"G"]).unwrap();
                if is_sv {
                    r.push_info_integer(b"END", &[SV.1 as i32]).unwrap();
                }
                let gts: Vec<GenotypeAllele> = (0..n_samples)
                    .flat_map(|_| {
                        let x = next();
                        [
                            GenotypeAllele::Unphased((x & 1) as i32),
                            GenotypeAllele::Unphased(((x >> 9) & 1) as i32),
                        ]
                    })
                    .collect();
                r.push_genotypes(&gts).unwrap();
                w.write(&r).unwrap();
                positions.push(pos);
            }
        }
        let ty = match kind {
            Kind::Csi => Type::Csi(14),
            Kind::Tbi => Type::Tbx,
        };
        build(&path, None, 0, ty).unwrap();
        let p = path.to_str().unwrap().to_string();
        (dir, p, positions)
    }

    fn unit_counts(p: &str, positions: &[u32], n_units: usize) -> Vec<usize> {
        let shards = plan_byte_balanced_shards_with(p, "chrG", &[(0, GAP_LEN)], n_units, WINDOW_BP)
            .unwrap()
            .unwrap();
        assert!(
            shards.len() >= n_units - 2,
            "too few units: {}",
            shards.len()
        );
        shards
            .iter()
            .map(|s| {
                positions
                    .iter()
                    .filter(|&&q| q >= s.own_start && q < s.own_end)
                    .count()
            })
            .collect()
    }

    fn assert_no_straggler(counts: &[usize]) {
        let mean = counts.iter().sum::<usize>() as f64 / counts.len() as f64;
        for c in counts {
            assert!(
                (*c as f64) < 2.0 * mean,
                "straggler unit: counts {counts:?} (mean {mean})"
            );
        }
    }

    /// Regression (#256, forward spike): an SV straddling a level-2 bin boundary
    /// lives in a coarse ancestor bin; htslib returns its far-ahead chunk for
    /// queries in an empty gap, which must not make the byte curve jump forward.
    /// Data runs to the contig end here.
    fn coarse_bin_spike_does_not_stall_curve(kind: Kind) {
        let (dir, p, positions) = write_gap_file("gap", kind, GAP_LEN);
        // Precondition: the gap query really returns the SV's coarse chunk,
        // ahead of the first leaf record at 9 Mb.
        let ix = ContigIndex::open(&p, "chrG").unwrap();
        let (b9, _) = ix.span(GAP.1, GAP.1 + 1).unwrap();
        let (bgap, _) = ix.span(5_000_000, 5_000_001).unwrap();
        assert!(bgap > b9, "no coarse-bin spike: gap {bgap} vs 9Mb {b9}");

        let leaf = leaf_offsets(&ix, &p).expect("index parsed");
        let curve = range_cum(&ix, Some(&leaf), 0, GAP_LEN);
        assert!(curve.windows(2).all(|w| w[0].1 <= w[1].1), "non-monotone");
        let at9 = curve.iter().find(|&&(q, _)| q >= GAP.1).unwrap().1;
        let at3 = curve.iter().rev().find(|&&(q, _)| q < GAP.0).unwrap().1;
        // The gap holds no data: flat across it (within one BGZF block).
        for &(q, c) in curve.iter().filter(|&&(q, _)| (GAP.0..=GAP.1).contains(&q)) {
            assert!(c <= at9, "curve jumped at {q}: {c} > {at9}");
            assert!(
                c <= at3 + (1 << 18),
                "curve not flat in gap at {q}: {c} vs {at3}"
            );
        }
        assert_no_straggler(&unit_counts(&p, &positions, 12));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn real_index_coarse_bin_spike_does_not_stall_curve_csi() {
        coarse_bin_spike_does_not_stall_curve(Kind::Csi);
    }

    #[test]
    fn real_index_coarse_bin_spike_does_not_stall_curve_tbi() {
        coarse_bin_spike_does_not_stall_curve(Kind::Tbi);
    }

    /// Backward spike: data stops at 18 Mb, so tail windows have no leaf data and
    /// htslib falls back to a coarse bin's `loff` / the SV's chunk, far *behind*
    /// the real data. The curve must keep rising through 16.6-17.9 Mb.
    fn empty_tail_does_not_flatten_curve(kind: Kind) {
        let (dir, p, positions) = write_gap_file("tail", kind, 18_000_000);
        let ix = ContigIndex::open(&p, "chrG").unwrap();
        let leaf = leaf_offsets(&ix, &p).expect("index parsed");
        let curve = range_cum(&ix, Some(&leaf), 0, GAP_LEN);
        assert!(curve.windows(2).all(|w| w[0].1 <= w[1].1), "non-monotone");
        let at = |x: u32| curve.iter().find(|&&(q, _)| q >= x).unwrap().1;
        let (lo, hi) = (at(16_600_000), at(17_900_000));
        assert!(
            hi > lo + (1 << 15),
            "curve flat over 16.6-17.9 Mb: {lo} -> {hi}"
        );
        assert_no_straggler(&unit_counts(&p, &positions, 12));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn real_index_empty_tail_does_not_flatten_curve_csi() {
        empty_tail_does_not_flatten_curve(Kind::Csi);
    }

    #[test]
    fn real_index_empty_tail_does_not_flatten_curve_tbi() {
        empty_tail_does_not_flatten_curve(Kind::Tbi);
    }

    /// The parsed offsets are monotone and agree with htslib's own first-chunk
    /// block for windows that hold data and lie outside the SV's span.
    fn leaf_offsets_match_htslib(kind: Kind) {
        let (dir, p, positions) = write_gap_file("leaf", kind, GAP_LEN);
        let ix = ContigIndex::open(&p, "chrG").unwrap();
        let leaf = leaf_offsets(&ix, &p).expect("index parsed");
        assert_eq!(leaf.shift, 14);
        assert!(leaf.off.windows(2).all(|w| w[0] <= w[1]), "non-monotone");
        let mut checked = 0;
        let mut seen = std::collections::BTreeSet::new();
        for &q in &positions {
            let w = q >> 14;
            let p0 = w << 14;
            // Window's own data only: skip SV-span windows and the first
            // window with data (a record may overlap from the left).
            if (SV.0 - (1 << 14)..SV.1).contains(&p0) || p0 < 200_000 || !seen.insert(w) {
                continue;
            }
            if let Some((b, _)) = ix.span(p0, p0 + 1) {
                assert_eq!(leaf.off[w as usize] >> 16, b, "window {w} ({p0})");
                checked += 1;
            }
        }
        assert!(checked > 500, "only {checked} windows checked");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn leaf_offsets_match_htslib_csi() {
        leaf_offsets_match_htslib(Kind::Csi);
    }

    #[test]
    fn leaf_offsets_match_htslib_tbi() {
        leaf_offsets_match_htslib(Kind::Tbi);
    }
}
