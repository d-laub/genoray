//! Gather each block's var_key calls of a band.
//!
//! One persistent cursor per output hap and class walks the hap's var_key
//! column forward, so a band costs what it reads, not a search per column.
//!
//! Cursors (and `snp_idx` / `indel_idx`) are **relative to the hap's column**:
//! call `c` of output hap `j` is element `offsets[orig_haps[j]] + c` of the
//! sub-stream. Absolute indices exceed `u32` in a large cohort; a single column
//! does not.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use rayon::prelude::*;

use crate::query::sidecar::{DenseView, as_bytes, as_u32};
use crate::rvk::unpack_snp_key_at;
use crate::svar3::direct::types::{Band, BlockCalls, Class, DirectSrc};

/// Haps gathered between two updates of the shared byte count.
const BUDGET_STRIDE: usize = 64;

/// Haps whose mapped pages are released together: what bounds the pages one
/// thread holds mapped.
pub(crate) const RELEASE_HAPS: usize = 128;

/// The most the kernel maps around one touched page of a cached file.
pub(crate) const FAULT_AROUND: usize = 64 << 10;

/// A band's calls do not fit: in the given number of bytes, or a block's in
/// `u32` offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TooBig;

/// The next unread call of each output hap, relative to the hap's column.
pub(crate) struct Cursors {
    pub snp: Vec<u32>,
    pub indel: Vec<u32>,
}

impl Cursors {
    pub fn new(src: &DirectSrc) -> Self {
        let n = src.orig_haps.len();
        Self {
            snp: vec![0; n],
            indel: vec![0; n],
        }
    }
}

/// `s.partition_point(pred)`, in time logarithmic in the answer.
#[inline]
fn gallop<T>(s: &[T], pred: impl Fn(&T) -> bool) -> usize {
    if !s.first().is_some_and(&pred) {
        return 0;
    }
    let mut hi = 1;
    while hi < s.len() && pred(&s[hi]) {
        hi *= 2;
    }
    let lo = hi / 2;
    lo + s[lo..hi.min(s.len())].partition_point(pred)
}

/// Walk the column `col` from call `c` over `[start, end)`, giving `emit` each
/// run `a..b` of calls that lie in the window and in `regions`. Calls before
/// `start` or outside `regions` are skipped, past `end` too. `ri` is any region
/// index at or before the first one ending after `start`.
///
/// Returns the new cursor and its position: the first call at or past `end`
/// that lies in a region, or `(col.len(), None)`.
#[inline]
fn walk(
    col: &[u32],
    mut c: usize,
    regions: &[(u32, u32)],
    mut ri: usize,
    start: u64,
    end: u64,
    mut emit: impl FnMut(usize, usize),
) -> (usize, Option<u32>) {
    loop {
        let (rs, re) = match regions.get(ri) {
            Some(&(s, e)) => (u64::from(s), u64::from(e)),
            None if regions.is_empty() => (0, u64::MAX),
            None => return (col.len(), None),
        };
        let lower = rs.max(start);
        let a = c + gallop(&col[c..], |&p| u64::from(p) < lower);
        let Some(&p) = col.get(a) else {
            return (a, None);
        };
        if u64::from(p) >= re {
            c = a;
            ri += gallop(&regions[ri..], |&(_, e)| e <= p);
            continue;
        }
        if u64::from(p) >= end {
            return (a, Some(p));
        }
        let upper = re.min(end);
        let b = a + gallop(&col[a..], |&q| u64::from(q) < upper);
        emit(a, b);
        c = b;
    }
}

/// Bytes shared by the workers of one [`gather_band`].
struct Budget {
    used: AtomicU64,
    cap: u64,
}

/// `len` as a call offset of [`BlockCalls`]; `None` past `u32::MAX`.
fn count(len: usize) -> Option<u32> {
    u32::try_from(len).ok()
}

/// [`gather_block`], giving up (`None`) once `budget` is exceeded or the block
/// holds more than `u32::MAX` calls of a class.
#[allow(clippy::too_many_arguments)]
fn gather(
    src: &DirectSrc,
    band: Band,
    lo: u32,
    hi: u32,
    cur_snp: &mut [u32],
    cur_indel: &mut [u32],
    want_idx: bool,
    budget: Option<&Budget>,
) -> Option<BlockCalls> {
    let n = (hi - lo) as usize;
    assert_eq!(cur_snp.len(), n);
    assert_eq!(cur_indel.len(), n);
    let ts = u64::from(band.tile_size);
    let start = u64::from(band.first_tile) * ts;
    let len = u64::from(band.n_tiles) * ts;
    // `(pos - start) << 2` must fit in a u32.
    assert!(len <= 1 << 30, "a band spans at most 2^30 bp");
    let end = start + len;
    let regions = src.regions.as_slice();
    let ri = regions.partition_point(|&(_, e)| u64::from(e) <= start);

    let snp_view = &src.reader.vk_snp;
    let snp_pos = snp_view.positions();
    let snp_keys = as_bytes(&snp_view.keys);
    let indel_view = &src.reader.vk_indel;
    let indel_pos = indel_view.positions();
    let indel_keys = as_u32(&indel_view.keys);

    let mut out = BlockCalls {
        lo,
        hi,
        snp_start: Vec::with_capacity(n + 1),
        indel_start: Vec::with_capacity(n + 1),
        ..Default::default()
    };
    out.snp_start.push(0);
    out.indel_start.push(0);
    let snp_bytes: u64 = if want_idx { 8 } else { 4 };
    let indel_bytes: u64 = if want_idx { 12 } else { 8 };
    let mut counted = 0;
    let mut next: Option<u32> = None;

    for j in 0..n {
        let hap = src.orig_haps[lo as usize + j] as usize;

        let column = snp_view.column(hap);
        let base = column.start;
        let col = &snp_pos[column];
        let first = out.snp.len();
        let (c, p) = walk(col, cur_snp[j] as usize, regions, ri, start, end, |a, b| {
            out.snp.extend((a..b).map(|i| {
                ((u64::from(col[i]) - start) as u32) << 2
                    | u32::from(unpack_snp_key_at(snp_keys, base + i))
            }));
            if want_idx {
                out.snp_idx.extend(a as u32..b as u32);
            }
        });
        cur_snp[j] = c as u32;
        next = next.into_iter().chain(p).min();
        // Position and code share a word, so "not strictly ascending in it"
        // is "same position, key equal or descending".
        for w in out.snp[first..].windows(2) {
            if w[1] <= w[0] {
                out.special
                    .push((Class::Snp, (start + u64::from(w[1] >> 2)) as u32));
            }
        }
        out.snp_start.push(count(out.snp.len())?);

        let column = indel_view.column(hap);
        let base = column.start;
        let col = &indel_pos[column];
        let first = out.indel_pos.len();
        let (c, p) = walk(
            col,
            cur_indel[j] as usize,
            regions,
            ri,
            start,
            end,
            |a, b| {
                out.indel_pos.extend_from_slice(&col[a..b]);
                out.indel_key2
                    .extend_from_slice(&indel_keys[base + a..base + b]);
                if want_idx {
                    out.indel_idx.extend(a as u32..b as u32);
                }
            },
        );
        cur_indel[j] = c as u32;
        next = next.into_iter().chain(p).min();
        for i in first + 1..out.indel_pos.len() {
            if out.indel_pos[i] == out.indel_pos[i - 1]
                && out.indel_key2[i] <= out.indel_key2[i - 1]
            {
                out.special.push((Class::Indel, out.indel_pos[i]));
            }
        }
        out.indel_start.push(count(out.indel_pos.len())?);

        if (j + 1) % RELEASE_HAPS == 0 || j + 1 == n {
            let from = lo as usize + j - j % RELEASE_HAPS;
            release_columns(src, &src.orig_haps[from..=lo as usize + j]);
        }

        if let Some(budget) = budget
            && ((j + 1) % BUDGET_STRIDE == 0 || j + 1 == n)
        {
            let total = out.snp.len() as u64 * snp_bytes + out.indel_pos.len() as u64 * indel_bytes;
            let added = total - counted;
            counted = total;
            if budget.used.fetch_add(added, Relaxed) + added > budget.cap {
                return None;
            }
        }
    }
    out.special.sort_unstable();
    out.special.dedup();
    out.next_pos = next;
    // The band keeps every block's calls, and is budgeted by their length:
    // give back what doubling over-allocated.
    for v in [
        &mut out.snp,
        &mut out.snp_idx,
        &mut out.indel_pos,
        &mut out.indel_key2,
        &mut out.indel_idx,
    ] {
        v.shrink_to_fit();
    }
    Some(out)
}

/// Calls of haps `lo..hi` in `band`. Advances the block's cursor slices, which
/// hold one cursor for each of those haps.
#[cfg(test)]
pub(crate) fn gather_block(
    src: &DirectSrc,
    band: Band,
    lo: u32,
    hi: u32,
    cur_snp: &mut [u32],
    cur_indel: &mut [u32],
    want_idx: bool,
) -> BlockCalls {
    gather(src, band, lo, hi, cur_snp, cur_indel, want_idx, None).expect("no budget to exceed")
}

/// All blocks in parallel; `blocks` must be ascending and disjoint.
/// `Err(TooBig)` if the calls (and their indices) take more than `cap_bytes`,
/// with the cursors as they were.
pub(crate) fn gather_band(
    src: &DirectSrc,
    band: Band,
    blocks: &[(u32, u32)],
    cur: &mut Cursors,
    want_idx: bool,
    cap_bytes: u64,
) -> Result<Vec<BlockCalls>, TooBig> {
    let budget = Budget {
        used: AtomicU64::new(0),
        cap: cap_bytes,
    };
    let mut tasks = Vec::with_capacity(blocks.len());
    let (mut snp, mut indel) = (cur.snp.as_mut_slice(), cur.indel.as_mut_slice());
    let mut done = 0;
    for &(lo, hi) in blocks {
        let (skip, n) = ((lo - done) as usize, (hi - lo) as usize);
        let (s, snp_rest) = std::mem::take(&mut snp)[skip..].split_at_mut(n);
        let (i, indel_rest) = std::mem::take(&mut indel)[skip..].split_at_mut(n);
        (snp, indel, done) = (snp_rest, indel_rest, hi);
        tasks.push((lo, hi, s, i));
    }
    let results: Vec<_> = tasks
        .into_par_iter()
        .with_max_len(1)
        .map(|(lo, hi, snp, indel)| {
            let saved = (snp.to_vec(), indel.to_vec());
            // Once over budget, the remaining blocks are not started.
            let calls = (budget.used.load(Relaxed) <= budget.cap)
                .then(|| gather(src, band, lo, hi, snp, indel, want_idx, Some(&budget)))
                .flatten();
            (calls, snp, indel, saved)
        })
        .collect();
    if budget.used.load(Relaxed) > budget.cap {
        results.into_par_iter().for_each(|(_, snp, indel, saved)| {
            snp.copy_from_slice(&saved.0);
            indel.copy_from_slice(&saved.1);
        });
        return Err(TooBig);
    }
    Ok(results
        .into_iter()
        .map(|r| r.0.expect("every block ran within budget"))
        .collect())
}

/// Move every cursor to the first call at or after `pos`, forwards or back.
#[cfg(test)]
pub(crate) fn seek(src: &DirectSrc, cur: &mut Cursors, pos: u32) {
    for (view, cursors) in [
        (&src.reader.vk_snp, &mut cur.snp),
        (&src.reader.vk_indel, &mut cur.indel),
    ] {
        let positions = view.positions();
        cursors
            .par_iter_mut()
            .zip(src.orig_haps.par_iter())
            .with_min_len(256)
            .for_each(|(c, &h)| {
                *c = positions[view.column(h as usize)].partition_point(|&p| p < pos) as u32;
            });
    }
}

/// Estimated selected in-region calls per tile, `(snp, indel)`, from `n_haps`
/// evenly spaced output haps. Element `t` is tile `t`; the list ends at the
/// last tile holding a sampled call or a dense row, so later tiles are zero.
pub(crate) fn sample_density(src: &DirectSrc, tile_size: u32, n_haps: usize) -> Vec<(u64, u64)> {
    let total = src.orig_haps.len();
    let n = n_haps.min(total);
    if n == 0 {
        return Vec::new();
    }
    let hap = |k: usize| src.orig_haps[(k as u64 * total as u64 / n as u64) as usize] as usize;
    let views = [&src.reader.vk_snp, &src.reader.vk_indel];
    let columns = views.map(|v| (v, v.positions()));

    let dense_last = [&src.reader.dense_snp, &src.reader.dense_indel]
        .into_iter()
        .flatten()
        .filter_map(|d| d.positions().last().copied())
        .max();
    let last = (0..n)
        .into_par_iter()
        .filter_map(|k| {
            let last = columns
                .iter()
                .filter_map(|(v, pos)| pos[v.column(hap(k))].last().copied())
                .max();
            release_columns(src, &[hap(k) as u32]);
            last
        })
        .max()
        .max(dense_last);
    let Some(last) = last else {
        return Vec::new();
    };
    let n_tiles = (last / tile_size) as usize + 1;
    let ts = u64::from(tile_size);

    let mut counts = (0..n)
        .into_par_iter()
        .fold(
            || vec![(0u64, 0u64); n_tiles],
            |mut acc, k| {
                for (class, (view, pos)) in columns.iter().enumerate() {
                    let col = &pos[view.column(hap(k))];
                    let mut c = 0;
                    // One search per tile the column reaches, not a scan.
                    while c < col.len() {
                        let t = u64::from(col[c]) / ts;
                        let slot = &mut acc[t as usize];
                        let slot = if class == 0 { &mut slot.0 } else { &mut slot.1 };
                        c = walk(col, c, &src.regions, 0, t * ts, (t + 1) * ts, |a, b| {
                            *slot += (b - a) as u64;
                        })
                        .0;
                    }
                }
                release_columns(src, &[hap(k) as u32]);
                acc
            },
        )
        .reduce(
            || vec![(0, 0); n_tiles],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    x.0 += y.0;
                    x.1 += y.1;
                }
                a
            },
        );
    for c in &mut counts {
        c.0 = (c.0 * total as u64).div_ceil(n as u64);
        c.1 = (c.1 * total as u64).div_ceil(n as u64);
    }
    counts
}

/// Unmap the [`FAULT_AROUND`] windows of `map` that overlap the byte `ranges`,
/// which is all a read of them can have mapped, joining ranges that touch. A hint: the mapping is a clean, read-only view of a finished file, so
/// a later read, a neighbouring block's included, faults the same bytes back.
#[cfg(target_os = "linux")]
fn drop_pages(map: &Option<memmap2::Mmap>, ranges: impl Iterator<Item = std::ops::Range<usize>>) {
    let Some(map) = map else {
        return;
    };
    // The kernel aligns its windows by address, and `base` is page-aligned.
    let base = map.as_ptr() as usize;
    let drop = |(s, e): (usize, usize)| {
        // SAFETY: a shared, read-only file mapping of a file nothing writes to;
        // MADV_DONTNEED cannot change what any borrow of it reads. Failure
        // only leaves the pages resident.
        let _ = unsafe { map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, s, e - s) };
    };
    let mut pending: Option<(usize, usize)> = None;
    for r in ranges.filter(|r| !r.is_empty()) {
        let s = ((base + r.start) / FAULT_AROUND * FAULT_AROUND).saturating_sub(base);
        let e = ((base + r.end).next_multiple_of(FAULT_AROUND) - base).min(map.len());
        pending = Some(match pending {
            Some((ps, pe)) if ps <= s && s <= pe => (ps, pe.max(e)),
            other => {
                other.into_iter().for_each(drop);
                (s, e)
            }
        });
    }
    pending.into_iter().for_each(drop);
}

/// Drop the mapped dense genotype rows of the store haps `haps` from RSS.
pub(crate) fn release_dense_rows(table: &DenseView, haps: &[u32]) {
    #[cfg(target_os = "linux")]
    {
        let rows = table.n_dense_variants;
        drop_pages(
            &table.genotypes,
            haps.iter()
                .map(|&h| h as usize * rows / 8..((h as usize + 1) * rows).div_ceil(8)),
        );
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (table, haps);
}

/// Drop the mapped var_key columns of the store haps `haps` from RSS. They stay
/// in the page cache. Does nothing off Linux.
fn release_columns(src: &DirectSrc, haps: &[u32]) {
    #[cfg(target_os = "linux")]
    for (view, is_snp) in [(&src.reader.vk_snp, true), (&src.reader.vk_indel, false)] {
        let columns = || haps.iter().map(|&h| view.column(h as usize));
        drop_pages(&view.positions, columns().map(|c| c.start * 4..c.end * 4));
        drop_pages(
            &view.keys,
            columns().map(|c| match (c.is_empty(), is_snp) {
                (true, _) => 0..0,
                (false, true) => c.start / 4..c.end.div_ceil(4),
                (false, false) => c.start * 4..c.end * 4,
            }),
        );
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (src, haps);
}

/// Release everything mapped of output haps `lo..hi`.
#[cfg(test)]
fn release_block(src: &DirectSrc, lo: u32, hi: u32) {
    let haps = &src.orig_haps[lo as usize..hi as usize];
    release_columns(src, haps);
    for table in [&src.reader.dense_snp, &src.reader.dense_indel]
        .into_iter()
        .flatten()
    {
        release_dense_rows(table, haps);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{Seek, SeekFrom, Write};
    use std::path::Path;

    use proptest::prelude::*;

    use super::*;
    use crate::layout::{self, ContigPaths};
    use crate::svar2_record_source::in_regions;

    /// `(pos, key)` calls of one hap column, sorted by position.
    type Col = Vec<(u32, u32)>;

    fn pack(codes: impl ExactSizeIterator<Item = u32>) -> Vec<u8> {
        let mut out = vec![0u8; codes.len().div_ceil(4)];
        for (i, c) in codes.enumerate() {
            out[i >> 2] |= (c as u8) << ((i & 3) * 2);
        }
        out
    }

    fn write_stream(dir: &Path, cols: &[Col], snp: bool) {
        fs::create_dir_all(dir).unwrap();
        let mut offsets = vec![0u64];
        for c in cols {
            offsets.push(offsets.last().unwrap() + c.len() as u64);
        }
        let all: Vec<(u32, u32)> = cols.concat();
        let pos: Vec<u32> = all.iter().map(|c| c.0).collect();
        let keys: Vec<u8> = if snp {
            pack(all.iter().map(|c| c.1))
        } else {
            all.iter().flat_map(|c| c.1.to_le_bytes()).collect()
        };
        fs::write(layout::positions(dir), bytemuck::cast_slice(&pos)).unwrap();
        fs::write(layout::alleles(dir), keys).unwrap();
        ndarray_npy::write_npy(layout::offsets(dir), &ndarray::Array1::from(offsets)).unwrap();
    }

    fn paths(dir: &Path) -> ContigPaths {
        ContigPaths::new(dir.to_str().unwrap(), "chr1")
    }

    fn open(dir: &Path, n_samples: usize, idx: &[usize], regions: &[(u32, u32)]) -> DirectSrc {
        DirectSrc::open(
            dir.to_str().unwrap(),
            "chr1",
            n_samples,
            2,
            idx,
            &[],
            regions.to_vec(),
        )
        .unwrap()
    }

    /// A diploid store whose original hap `h` holds `snp[h]` and `indel[h]`
    /// (no indel stream at all when `indel` is `None`).
    fn store(snp: &[Col], indel: Option<&[Col]>) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("chr1")).unwrap();
        write_stream(&paths(dir.path()).var_key_snp_dir(), snp, true);
        if let Some(indel) = indel {
            write_stream(&paths(dir.path()).var_key_indel_dir(), indel, false);
        }
        dir
    }

    /// What one hap contributes, per band, in a naive scan of its column.
    fn naive(col: &Col, regions: &[(u32, u32)], lo: u64, hi: u64) -> Vec<(u32, u32, u32)> {
        col.iter()
            .enumerate()
            .filter(|(_, c)| {
                u64::from(c.0) >= lo && u64::from(c.0) < hi && in_regions(regions, c.0)
            })
            .map(|(i, &(p, k))| (p, k, i as u32))
            .collect()
    }

    fn special_of(calls: &[(u32, u32, u32)]) -> Vec<u32> {
        calls
            .windows(2)
            .filter(|w| w[0].0 == w[1].0 && w[1].1 <= w[0].1)
            .map(|w| w[0].0)
            .collect()
    }

    /// `(pos, key, idx)` of block hap `j` in `class`.
    fn hap_calls(b: &BlockCalls, class: Class, start: u32, j: usize) -> Vec<(u32, u32, u32)> {
        let (starts, idx) = match class {
            Class::Snp => (&b.snp_start, &b.snp_idx),
            Class::Indel => (&b.indel_start, &b.indel_idx),
        };
        (starts[j] as usize..starts[j + 1] as usize)
            .map(|i| match class {
                Class::Snp => (start + (b.snp[i] >> 2), b.snp[i] & 3, idx[i]),
                Class::Indel => (b.indel_pos[i], b.indel_key2[i], idx[i]),
            })
            .collect()
    }

    /// Check one gathered block of `band` against the naive scan.
    fn check_block(
        src: &DirectSrc,
        b: &BlockCalls,
        band: Band,
        snp: &[Col],
        indel: &[Col],
    ) -> Result<(), TestCaseError> {
        let start = u64::from(band.first_tile) * u64::from(band.tile_size);
        let end = start + u64::from(band.n_tiles) * u64::from(band.tile_size);
        let n = (b.hi - b.lo) as usize;
        prop_assert_eq!(b.snp_start.len(), n + 1);
        prop_assert_eq!(b.indel_start.len(), n + 1);
        prop_assert_eq!(b.indel_pos.len(), b.indel_key2.len());
        let mut special = Vec::new();
        let mut next: Option<u32> = None;
        for j in 0..n {
            let h = src.orig_haps[b.lo as usize + j] as usize;
            for (class, cols) in [(Class::Snp, snp), (Class::Indel, indel)] {
                let want = naive(&cols[h], &src.regions, start, end);
                prop_assert_eq!(hap_calls(b, class, start as u32, j), want.clone());
                special.extend(special_of(&want).into_iter().map(|p| (class, p)));
                let rest = naive(&cols[h], &src.regions, end, u64::MAX);
                next = next.into_iter().chain(rest.first().map(|c| c.0)).min();
            }
        }
        special.sort_unstable();
        special.dedup();
        prop_assert_eq!(&b.special, &special);
        prop_assert_eq!(b.next_pos, next);
        Ok(())
    }

    fn column(max_pos: u32, n_keys: u32) -> impl Strategy<Value = Col> {
        prop::collection::vec((0..max_pos, 0..n_keys), 0..24).prop_map(|mut c| {
            // Stable: the key order within a position stays random.
            c.sort_by_key(|x| x.0);
            c
        })
    }

    fn regions_strategy() -> impl Strategy<Value = Vec<(u32, u32)>> {
        prop::collection::btree_set(0u32..45, 0..10).prop_map(|s| {
            let v: Vec<u32> = s.into_iter().collect();
            v.as_chunks::<2>().0.iter().map(|c| (c[0], c[1])).collect()
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(200))]

        #[test]
        fn consecutive_bands_match_a_naive_scan(
            snp in prop::collection::vec(column(40, 4), 8),
            indel in prop::collection::vec(column(40, 6), 8),
            samples in Just((0usize..4).collect::<Vec<_>>()).prop_shuffle(),
            n_sel in 1usize..=4,
            regions in regions_strategy(),
            tile_size in 1u32..7,
            lens in prop::collection::vec(1u32..5, 1..6),
            block in 1u32..5,
            jump in any::<bool>(),
        ) {
            let dir = store(&snp, Some(&indel));
            let src = open(dir.path(), 4, &samples[..n_sel], &regions);
            let h = src.orig_haps.len() as u32;
            let blocks: Vec<(u32, u32)> =
                (0..h).step_by(block as usize).map(|lo| (lo, (lo + block).min(h))).collect();
            let mut cur = Cursors::new(&src);
            let mut tile = 0u32;
            let mut seen = 0usize;
            for i in 0.. {
                let band = Band { first_tile: tile, n_tiles: lens[i % lens.len()], tile_size };
                let got = gather_band(&src, band, &blocks, &mut cur, true, u64::MAX).unwrap();
                prop_assert_eq!(got.len(), blocks.len());
                for (b, &(lo, hi)) in got.iter().zip(&blocks) {
                    prop_assert_eq!((b.lo, b.hi), (lo, hi));
                    check_block(&src, b, band, &snp, &indel)?;
                    seen += b.snp.len() + b.indel_pos.len();
                }
                tile += band.n_tiles;
                match got.iter().filter_map(|b| b.next_pos).min() {
                    None => break,
                    Some(p) => {
                        prop_assert!(p / tile_size >= tile);
                        if jump {
                            tile = p / tile_size;
                        }
                    }
                }
            }
            // Every selected in-region call was seen exactly once.
            let total: usize = src
                .orig_haps
                .iter()
                .flat_map(|&h| [&snp[h as usize], &indel[h as usize]])
                .map(|c| naive(c, &src.regions, 0, u64::MAX).len())
                .sum();
            prop_assert_eq!(seen, total);
        }

        #[test]
        fn seek_equals_a_linear_skip(
            snp in prop::collection::vec(column(40, 4), 8),
            indel in prop::collection::vec(column(40, 6), 8),
            first in 0u32..45,
            second in 0u32..45,
        ) {
            let dir = store(&snp, Some(&indel));
            let src = open(dir.path(), 4, &[3, 1, 0], &[]);
            let mut cur = Cursors::new(&src);
            // The second seek may go backwards.
            for pos in [first, second] {
                seek(&src, &mut cur, pos);
                for (j, &h) in src.orig_haps.iter().enumerate() {
                    let skip = |c: &Col| c.iter().filter(|x| x.0 < pos).count() as u32;
                    prop_assert_eq!(cur.snp[j], skip(&snp[h as usize]));
                    prop_assert_eq!(cur.indel[j], skip(&indel[h as usize]));
                }
            }
        }
    }

    fn band(first_tile: u32, n_tiles: u32) -> Band {
        Band {
            first_tile,
            n_tiles,
            tile_size: 10,
        }
    }

    fn one_block(src: &DirectSrc, b: Band) -> BlockCalls {
        let n = src.orig_haps.len() as u32;
        let mut cur = Cursors::new(src);
        gather_block(src, b, 0, n, &mut cur.snp, &mut cur.indel, false)
    }

    #[test]
    fn equal_and_descending_runs_are_special_ascending_are_not() {
        let snp = vec![
            vec![(1, 0), (1, 1), (1, 2), (2, 2), (2, 2), (3, 3)],
            // Position 4 is shared with the previous hap: not special.
            vec![(3, 3), (4, 0), (5, 1), (5, 2), (5, 1)],
        ];
        let indel = vec![vec![(1, 9), (1, 7), (6, 1), (6, 2), (6, 3)], vec![(1, 8)]];
        let dir = store(&snp, Some(&indel));
        let b = one_block(&open(dir.path(), 1, &[0], &[]), band(0, 1));
        assert_eq!(
            b.special,
            [(Class::Snp, 2), (Class::Snp, 5), (Class::Indel, 1)]
        );
        // No index was asked for.
        assert!(b.snp_idx.is_empty() && b.indel_idx.is_empty());
        assert_eq!(b.snp.len(), 11);
    }

    #[test]
    fn regions_move_the_cursor_past_dropped_calls() {
        let snp = vec![
            vec![(1, 0), (5, 1), (12, 2), (25, 3), (31, 0)],
            vec![(45, 1)],
        ];
        let dir = store(&snp, None);
        let src = open(dir.path(), 1, &[0], &[(5, 6), (30, 40)]);
        let mut cur = Cursors::new(&src);
        let b = gather_block(&src, band(0, 1), 0, 2, &mut cur.snp, &mut cur.indel, true);
        assert_eq!(b.snp, [5 << 2 | 1]);
        assert_eq!(b.snp_idx, [1]);
        // Hap 0 rests on position 31; hap 1 has nothing left in any region.
        assert_eq!(cur.snp, [4, 1]);
        assert_eq!(b.next_pos, Some(31));
    }

    #[test]
    fn empty_columns_and_no_indel_stream() {
        let dir = store(&[vec![], vec![(3, 1)]], None);
        let src = open(dir.path(), 1, &[0], &[]);
        let b = one_block(&src, band(0, 1));
        assert_eq!(b.snp_start, [0, 0, 1]);
        assert_eq!(b.indel_start, [0, 0, 0]);
        assert_eq!(b.snp, [3 << 2 | 1]);
        assert!(b.indel_pos.is_empty());
        assert_eq!(b.next_pos, None);
        let dir = store(&[vec![], vec![]], None);
        let src = open(dir.path(), 1, &[0], &[]);
        assert!(one_block(&src, band(0, 1)).snp.is_empty());
    }

    #[test]
    fn too_big_restores_the_cursors() {
        let snp: Vec<Col> = (0..600)
            .map(|h| vec![(1, 0), (11 + h % 3, 1), (15, 2)])
            .collect();
        let indel: Vec<Col> = (0..600).map(|_| vec![(2, 5), (12, 6)]).collect();
        let dir = store(&snp, Some(&indel));
        let src = open(dir.path(), 300, &(0..300).collect::<Vec<_>>(), &[]);
        let blocks = [(0, 200), (200, 400), (400, 600)];
        let mut cur = Cursors::new(&src);
        gather_band(&src, band(0, 1), &blocks, &mut cur, false, u64::MAX).unwrap();
        let before = (cur.snp.clone(), cur.indel.clone());
        // 1200 SNP calls of 4 bytes and 600 indel calls of 8; 4 more each with idx.
        for (want_idx, exact) in [(false, 1200 * 4 + 600 * 8), (true, 1200 * 8 + 600 * 12)] {
            for cap in [0, 100, exact - 1] {
                let r = gather_band(&src, band(1, 1), &blocks, &mut cur, want_idx, cap);
                assert!(r.is_err(), "cap {cap}");
                assert_eq!((&cur.snp, &cur.indel), (&before.0, &before.1));
            }
            let mut c = Cursors {
                snp: before.0.clone(),
                indel: before.1.clone(),
            };
            assert!(gather_band(&src, band(1, 1), &blocks, &mut c, want_idx, exact).is_ok());
            assert_eq!(c.snp, vec![3; 600]);
        }
    }

    /// Cursors and `idx` are relative to the hap's column: here the selected
    /// columns start past `u32::MAX` calls in a sparse file.
    #[test]
    #[cfg(target_os = "linux")]
    fn cursors_are_relative_to_columns_past_u32() {
        const BASE: u64 = (1 << 32) + 8;
        let dir = tempfile::tempdir().unwrap();
        let vk = paths(dir.path()).var_key_snp_dir();
        fs::create_dir_all(&vk).unwrap();
        let sparse = |path, len: u64, at: u64, bytes: &[u8]| {
            let mut f = fs::File::create(path).unwrap();
            f.set_len(len).unwrap();
            f.seek(SeekFrom::Start(at)).unwrap();
            f.write_all(bytes).unwrap();
        };
        // Haps 0 and 1 (not selected) hold BASE calls; haps 2 and 3 follow.
        let pos: [u32; 5] = [3, 13, 23, 4, 14];
        let n = BASE + pos.len() as u64;
        sparse(
            layout::positions(&vk),
            4 * n,
            4 * BASE,
            bytemuck::cast_slice(&pos),
        );
        sparse(
            layout::alleles(&vk),
            n.div_ceil(4),
            BASE / 4,
            &pack([1u32, 2, 3, 0, 1].into_iter()),
        );
        let offsets = ndarray::Array1::from(vec![0, BASE, BASE, BASE + 3, BASE + 5]);
        ndarray_npy::write_npy(layout::offsets(&vk), &offsets).unwrap();

        let src = open(dir.path(), 2, &[1], &[]);
        let mut cur = Cursors::new(&src);
        let b = gather_block(&src, band(0, 1), 0, 2, &mut cur.snp, &mut cur.indel, true);
        assert_eq!(b.snp, [3 << 2 | 1, 4 << 2]);
        assert_eq!(b.snp_idx, [0, 0]);
        assert_eq!(cur.snp, [1, 1]);
        release_block(&src, 0, 2);
        let b = gather_block(&src, band(1, 2), 0, 2, &mut cur.snp, &mut cur.indel, true);
        assert_eq!(b.snp, [3 << 2 | 2, 13 << 2 | 3, 4 << 2 | 1]);
        assert_eq!(b.snp_idx, [1, 2, 1]);
        assert_eq!(cur.snp, [3, 2]);
        seek(&src, &mut cur, 14);
        assert_eq!(cur.snp, [2, 1]);
        assert_eq!(sample_density(&src, 10, 16), [(2, 0), (2, 0), (1, 0)]);
    }

    #[test]
    fn sample_density_of_every_hap_is_exact() {
        let snp: Vec<Col> = vec![
            vec![(1, 0), (2, 1), (35, 0)],
            vec![(12, 0)],
            vec![],
            vec![(9, 1)],
        ];
        let indel: Vec<Col> = vec![vec![], vec![(10, 4), (19, 4)], vec![(55, 4)], vec![]];
        let dir = store(&snp, Some(&indel));
        let src = open(dir.path(), 2, &[0, 1], &[]);
        assert_eq!(
            sample_density(&src, 10, 4096),
            [(3, 0), (1, 2), (0, 0), (1, 0), (0, 0), (0, 1)]
        );
        // One hap of four, scaled up.
        assert_eq!(
            sample_density(&src, 10, 1),
            [(8, 0), (0, 0), (0, 0), (4, 0)]
        );
        // Regions drop calls from the estimate.
        let src = open(dir.path(), 2, &[0, 1], &[(2, 11), (50, 60)]);
        assert_eq!(
            sample_density(&src, 10, 4096),
            [(2, 0), (0, 1), (0, 0), (0, 0), (0, 0), (0, 1)]
        );
    }

    #[test]
    fn release_block_keeps_the_data_readable() {
        let snp: Vec<Col> = (0..8u32)
            .map(|h| (0..4000).map(|i| (i, (i + h) % 4)).collect())
            .collect();
        let dir = store(&snp, Some(&snp));
        for idx in [&[0usize, 1, 2, 3][..], &[3, 0]] {
            let src = open(dir.path(), 4, idx, &[]);
            let h = src.orig_haps.len() as u32;
            let big = Band {
                first_tile: 0,
                n_tiles: 1,
                tile_size: 4000,
            };
            let first = one_block(&src, big);
            release_block(&src, 0, 1);
            release_block(&src, 1, h);
            release_block(&src, h, h);
            let again = one_block(&src, big);
            assert_eq!(first.snp, again.snp);
            assert_eq!(first.indel_key2, again.indel_key2);
        }
    }

    /// `GATHER_STORE=.../n1M_1Mb.svar2 cargo test --release -- --ignored time_gather_band`
    #[test]
    #[ignore]
    fn time_gather_band() {
        let store = std::env::var("GATHER_STORE").expect("set GATHER_STORE");
        let chrom = std::env::var("GATHER_CHROM").unwrap_or_else(|_| "22".into());
        let meta: serde_json::Value =
            serde_json::from_slice(&fs::read(format!("{store}/meta.json")).unwrap()).unwrap();
        let ns = meta["samples"].as_array().unwrap().len();
        let idx: Vec<usize> = (0..ns).collect();
        let src = DirectSrc::open(&store, &chrom, ns, 2, &idx, &[], vec![]).unwrap();
        let h = src.orig_haps.len() as u32;
        let blocks: Vec<(u32, u32)> = (0..h)
            .step_by(1024)
            .map(|lo| (lo, (lo + 1024).min(h)))
            .collect();
        let t = std::time::Instant::now();
        let density = sample_density(&src, 1_000_000, 4096);
        let sampled = t.elapsed();
        println!("sample_density {sampled:?}: {density:?}");
        let tiles = density.len() as u32;
        let band = Band {
            first_tile: 0,
            n_tiles: tiles,
            tile_size: 1_000_000,
        };
        for threads in [1usize, 8, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                // Run 0 faults the pages in; the best of the rest is reported.
                let mut best = f64::MAX;
                let mut calls = 0usize;
                for run in 0..6 {
                    let mut cur = Cursors::new(&src);
                    let t = std::time::Instant::now();
                    let got = gather_band(&src, band, &blocks, &mut cur, false, u64::MAX).unwrap();
                    let secs = t.elapsed().as_secs_f64();
                    if run == 0 {
                        println!("threads {threads} first run {secs:.3} s");
                    } else {
                        best = best.min(secs);
                    }
                    calls = got.iter().map(|b| b.snp.len() + b.indel_pos.len()).sum();
                }
                let t = std::time::Instant::now();
                blocks
                    .par_iter()
                    .for_each(|&(lo, hi)| release_block(&src, lo, hi));
                println!(
                    "threads {threads}: {calls} calls, {} blocks, {best:.3} s, \
                     {:.3} ms wall/block, {:.3} ms thread-time/block, release {:?}",
                    blocks.len(),
                    best * 1e3 / blocks.len() as f64,
                    best * 1e3 * threads as f64 / blocks.len() as f64,
                    t.elapsed(),
                );
            });
        }
    }
}
