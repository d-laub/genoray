//! Direct, hap-major `SparseVar3.from_svar2` path: gather var_key calls per
//! block, resolve the cohort-wide state per band, encode each (block, tile)
//! and write. See
//! `docs/superpowers/specs/2026-12-25-svar3-from-svar2-biobank-design.md`.

pub(crate) mod assemble;
pub(crate) mod atoms;
pub(crate) mod columns;
pub(crate) mod types;

use std::cell::Cell;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use rayon::prelude::*;

use self::assemble::{AsmOpts, AsmScratch, TileOut, carry_out, encode_run};
use self::atoms::{LutState, resolve_band};
use self::columns::{Cursors, FAULT_AROUND, RELEASE_HAPS, gather_band, sample_density};
use self::types::{Band, BlockCalls, CarryDel, DirectSrc, TileAtoms};
use super::write::{
    ChunkWriter, ContigCtx, ContigOut, ContigStart, DirectCx, IlenPrefix, SiteSpool, begin_contig,
    field_idx, finish_contig, io_err, open_at, run_contigs,
};
use crate::budget::{
    SVAR2_MAX_BAND_TILES, Svar2DirectInputs, TileCost, band_len, plan_svar2_direct,
};
use crate::error::ConversionError;
use crate::field::FieldCategory;
use crate::field_finalize::ScanStats;
use crate::orchestrator::SourceSpec;
use crate::record_source::{PhaseFlags, resolve_scalar};
use crate::svar2_record_source::{in_regions, to_f64};

/// Contigs with at least this many var_key calls convert one at a time.
const BIG_CONTIG_CALLS: u64 = 64 << 20;
/// Haps sampled to estimate a contig's calls per tile.
const SAMPLE_HAPS: usize = 4096;
/// Writer buffers, other bookkeeping of one contig and freed memory the
/// allocator keeps.
const CONTIG_SLACK: u64 = 160 << 20;
/// Encode tasks per pool thread, at least, when the tiles allow it.
const TASKS_PER_THREAD: usize = 8;

#[cfg(test)]
thread_local! {
    /// Forced band length of the contigs [`convert_contigs`] starts.
    static BAND_TILES: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Each encode thread's buffers, kept across blocks, tiles and bands. It
    /// is taken out while in use, so a re-entrant task gets its own.
    static SCRATCH: Cell<Option<Box<AsmScratch>>> = const { Cell::new(None) };
}

/// Selected calls and dense rows of one tile.
#[derive(Debug, Clone, Copy, Default)]
struct Counts {
    snp: u64,
    indel: u64,
    dense: u64,
}

/// The most mapped bytes of hap-ordered `files` of `orig` haps resident at once
/// while each thread reads [`RELEASE_HAPS`] of the `haps` selected ones and then
/// releases them.
fn mapped_pages(files: &[u64], orig: u64, haps: u64, threads: u64) -> u64 {
    let window = 2 * FAULT_AROUND as u64;
    let group = RELEASE_HAPS as u64;
    let held = (threads * group).min(haps);
    files
        .iter()
        .map(|&bytes| {
            let per_hap = bytes.div_ceil(orig.max(1));
            // Each hap on its own windows, or the whole span of a group
            // (with a quarter more for uneven columns).
            let apart = held * (per_hap + window);
            let span = group * orig / haps.max(1) * per_hap;
            apart.min(threads * (span + span / 4 + window)).min(bytes)
        })
        .sum()
}

/// The sizes the memory costs of one contig depend on.
#[derive(Debug, Clone, Copy)]
struct Shape {
    /// Original and output haps.
    orig: u64,
    haps: u64,
    blocks: u64,
    tile_size: u64,
    threads: u64,
    format: u64,
    info: bool,
    fields: bool,
    ilen: bool,
    /// Mapped var_key and dense pages held at once.
    pages: u64,
}

impl Shape {
    fn new(src: &DirectSrc, cx: &ContigCtx) -> Self {
        let orig = (src.reader.n_samples * src.ploidy) as u64;
        let haps = src.orig_haps.len() as u64;
        let blocks = cx.blocks.len() as u64;
        let [dense_snp, dense_indel] = [&src.reader.dense_snp, &src.reader.dense_indel]
            .map(|d| d.as_ref().map_or(0, |d| d.n_dense_variants) as u64);
        let snp = src.reader.vk_snp.positions().len() as u64;
        let indel = src.reader.vk_indel.positions().len() as u64;
        let files = [
            4 * snp,
            snp / 4,
            4 * indel,
            4 * indel,
            orig * dense_snp / 8,
            orig * dense_indel / 8,
        ];
        let threads = cx.encode_pool.current_num_threads() as u64;
        let pages = mapped_pages(&files, orig, haps, threads);
        Self {
            orig,
            haps,
            blocks,
            pages,
            tile_size: cx.tile_size as u64,
            threads,
            format: src.format.len() as u64,
            info: !src.info.is_empty(),
            fields: !src.info.is_empty() || !src.format.is_empty(),
            ilen: cx.ilen_prefix,
        }
    }

    /// Bytes of one tile's gathered calls and its resolve state.
    fn gather(&self, c: Counts) -> u64 {
        let x = 4 * u64::from(self.fields);
        let calls = (4 + x) * c.snp + (8 + x) * c.indel;
        // Half a byte per base: `resolve_band`'s SNP bitmap.
        let mut state = self.tile_size / 2 + 24 * c.dense;
        if self.info {
            state += 8 * (c.snp + c.indel + c.dense).min(4 * self.tile_size);
        }
        calls + state
    }

    /// Upper bound of one tile's encoded chunks (with FORMAT values) and
    /// `ilen` sums. `ratio` scales the chunk part.
    fn encoded(&self, c: Counts, ratio: f64) -> u64 {
        let v = c.snp + c.indel;
        let chunks =
            self.haps * c.dense / 8 + 9 * v / 4 + 12 * self.haps + 10 * (v + self.blocks * c.dense);
        let format = 4 * self.format * (v + self.haps * c.dense);
        let ilen = if self.ilen { 8 * self.haps } else { 0 };
        (chunks as f64 * ratio) as u64 + format + ilen
    }

    /// The part of `encoded` held while only one block-tile per thread is
    /// being encoded.
    fn group_min(&self, encoded: u64) -> u64 {
        (encoded / self.blocks.max(1)).saturating_mul(self.threads.min(self.blocks))
    }

    /// Costs that do not grow with the band. `most` is the most calls of one
    /// tile, `tiles` the number of tiles.
    fn fixed(&self, most: u64, tiles: u64) -> u64 {
        // The offsets, and the chunk index of every (block, tile).
        let offsets = 20 * self.orig + 16 * self.haps + 16 * self.blocks * tiles;
        let ilen = if self.ilen { 12 * self.haps } else { 0 };
        // Each thread's `AsmScratch` (with its `EncodeScratch`): position
        // bitmaps per base of a tile and arrays per call of a block-tile.
        let scratch = self.threads * (self.tile_size + 32 * most / self.blocks.max(1));
        offsets + ilen + scratch + self.pages + CONTIG_SLACK
    }
}

/// Estimated counts per tile of one contig.
struct Density {
    /// Sampled var_key calls, scaled up.
    calls: Vec<(u64, u64)>,
    /// Exact dense rows.
    dense: Vec<u64>,
}

impl Density {
    fn new(src: &DirectSrc, tile_size: u32) -> Self {
        let calls = sample_density(src, tile_size, SAMPLE_HAPS);
        let mut dense = vec![0; calls.len()];
        for table in [&src.reader.dense_snp, &src.reader.dense_indel]
            .into_iter()
            .flatten()
        {
            for &pos in table.positions() {
                if in_regions(&src.regions, pos)
                    && let Some(n) = dense.get_mut((pos / tile_size) as usize)
                {
                    *n += 1;
                }
            }
        }
        Self { calls, dense }
    }

    fn tile(&self, t: u64) -> Counts {
        let t = usize::try_from(t).unwrap_or(usize::MAX);
        let (snp, indel) = self.calls.get(t).copied().unwrap_or_default();
        Counts {
            // A sample can miss a hot spot: a quarter more.
            snp: snp + snp.div_ceil(4),
            indel: indel + indel.div_ceil(4),
            dense: self.dense.get(t).copied().unwrap_or(0),
        }
    }

    fn most_calls(&self) -> u64 {
        (0..self.calls.len() as u64)
            .map(|t| self.tile(t))
            .map(|c| c.snp + c.indel)
            .max()
            .unwrap_or(0)
    }

    /// The least one contig needs: the fixed costs, one tile's gather and one
    /// block-tile per thread.
    fn floor(&self, shape: &Shape) -> u64 {
        let tile = (0..self.calls.len() as u64)
            .map(|t| {
                let c = self.tile(t);
                shape.gather(c) + shape.group_min(shape.encoded(c, 1.0))
            })
            .max()
            .unwrap_or(0);
        shape.fixed(self.most_calls(), self.calls.len() as u64) + tile
    }
}

/// Give freed heap pages back to the kernel. Does nothing off glibc.
fn trim_heap() {
    // SAFETY: `malloc_trim` has no preconditions.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Resident bytes of this process (0 where unknown).
fn resident_bytes() -> u64 {
    let pages = std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_ascii_whitespace().nth(1)?.parse::<u64>().ok());
    // SAFETY: `sysconf` has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    pages.unwrap_or(0) * u64::try_from(page).unwrap_or(0)
}

/// `MemAvailable`, where known.
fn available_bytes() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
    let kb: u64 = line.split_ascii_whitespace().next()?.parse().ok()?;
    Some(kb * 1024)
}

/// The first of the sorted `positions` at or past `from` that lies in one of
/// `regions` (sorted, non-overlapping; empty: everywhere). One step per region
/// passed over, not per position.
fn next_in_regions(positions: &[u32], regions: &[(u32, u32)], from: u64) -> Option<u32> {
    let mut i = positions.partition_point(|&p| u64::from(p) < from);
    let mut r = 0;
    loop {
        let &p = positions.get(i)?;
        if regions.is_empty() {
            return Some(p);
        }
        r += regions[r..].partition_point(|&(_, e)| e <= p);
        let &(start, _) = regions.get(r)?;
        if p >= start {
            return Some(p);
        }
        i += positions[i..].partition_point(|&q| q < start);
    }
}

/// The indices of the contigs that convert one at a time, largest first, and
/// of those that convert together.
fn group_contigs(calls: &[u64]) -> (Vec<usize>, Vec<usize>) {
    let (mut big, small): (Vec<usize>, Vec<usize>) =
        (0..calls.len()).partition(|&i| calls[i] >= BIG_CONTIG_CALLS);
    big.sort_by_key(|&i| std::cmp::Reverse(calls[i]));
    (big, small)
}

pub(super) fn open_source(
    source: &SourceSpec,
    contig: &str,
    cx: &ContigCtx,
) -> Result<DirectSrc, ConversionError> {
    let SourceSpec::Svar2 {
        store,
        n_samples,
        sample_idx,
        regions,
    } = source
    else {
        unreachable!("the direct engine converts SVAR2 sources only")
    };
    cx.encode_pool.install(|| {
        DirectSrc::open(
            store,
            contig,
            *n_samples,
            cx.ploidy,
            sample_idx,
            &cx.params.fields,
            regions.clone(),
        )
    })
}

/// How [`convert_contigs`] runs the contigs of one callset.
pub(super) struct ContigsPlan {
    strict: bool,
    /// (contig indices, how many at once, each one's band budget).
    groups: [(Vec<usize>, usize, u64); 2],
}

/// Open every source and fit the conversion to `budget`. Writes nothing.
/// Large contigs go one at a time, the rest several at once sharing the pool
/// and the budget, unless `concurrent_contigs` asks for a number.
pub(super) fn plan_contigs(
    sources: &[(String, SourceSpec)],
    budget: Option<u64>,
    strict: bool,
    cx: &ContigCtx,
) -> Result<ContigsPlan, ConversionError> {
    let baseline = resident_bytes();
    // Calls and least memory of each contig.
    let mut calls = Vec::with_capacity(sources.len());
    let mut floors = Vec::with_capacity(sources.len());
    for (contig, source) in sources {
        let src = open_source(source, contig, cx)?;
        calls.push(
            (src.reader.vk_snp.positions().len() + src.reader.vk_indel.positions().len()) as u64,
        );
        let shape = Shape::new(&src, cx);
        floors.push(
            cx.encode_pool
                .install(|| Density::new(&src, cx.tile_size).floor(&shape)),
        );
    }
    let asked = Some(cx.params.concurrent_contigs).filter(|&n| n > 0);
    let (big, small) = match asked {
        Some(_) => (Vec::new(), (0..sources.len()).collect()),
        None => group_contigs(&calls),
    };
    let available = available_bytes();
    let plan = |group: &[usize], concurrent_chroms| {
        let inp = Svar2DirectInputs {
            threads: cx.encode_pool.current_num_threads(),
            n_contigs: group.len(),
            concurrent_chroms,
            max_mem_bytes: budget,
            available_bytes: available,
            baseline_bytes: baseline,
            floor_bytes: group.iter().map(|&i| floors[i]).max().unwrap_or(0),
        };
        plan_svar2_direct(&inp, strict)
    };
    // Both plans are made here, so a budget under either floor writes nothing.
    let together = plan(&small, asked)?;
    let alone = plan(&big, Some(1))?;
    tracing::debug!(
        concurrent = together.concurrent_small,
        band_budget = together.band_budget,
        one_at_a_time = big.len(),
        "svar3 direct plan"
    );
    Ok(ContigsPlan {
        strict,
        groups: [
            (big, 1, alone.band_budget),
            (small, together.concurrent_small, together.band_budget),
        ],
    })
}

/// Convert every SVAR2 contig with the direct engine and return the results in
/// input order.
pub(super) fn convert_contigs(
    sources: Vec<(String, SourceSpec)>,
    plan: ContigsPlan,
    cx: &ContigCtx,
) -> Result<Vec<Result<ContigOut, ConversionError>>, ConversionError> {
    #[cfg(test)]
    let band_tiles = BAND_TILES.with(|b| b.get());
    #[cfg(not(test))]
    let band_tiles = None;

    let n = sources.len();
    let mut slots: Vec<Option<(String, SourceSpec)>> = sources.into_iter().map(Some).collect();
    let mut results: Vec<Option<Result<ContigOut, ConversionError>>> =
        (0..n).map(|_| None).collect();
    for (group, concurrent, band_budget) in plan.groups {
        if group.is_empty() {
            continue;
        }
        let mut cx = *cx;
        cx.direct = Some(DirectCx {
            band_budget,
            strict: plan.strict,
            band_tiles,
        });
        let batch = group
            .iter()
            .map(|&i| slots[i].take().expect("one group per contig"))
            .collect();
        for (i, r) in group.into_iter().zip(run_contigs(batch, concurrent, &cx)) {
            // Nothing of the callset commits: stop at the first failure.
            results[i] = Some(Ok(r?));
        }
    }
    Ok(results
        .into_iter()
        .map(|r| r.expect("every contig was in a group"))
        .collect())
}

/// Exact counts of each tile of a gathered band.
fn band_counts(src: &DirectSrc, band: Band, calls: &[BlockCalls]) -> Vec<Counts> {
    let n = band.n_tiles as usize;
    let ts = u64::from(band.tile_size);
    let start = u64::from(band.first_tile) * ts;
    let mut counts = calls
        .par_iter()
        .fold(
            || vec![Counts::default(); n],
            |mut acc, b| {
                for &v in &b.snp {
                    acc[(u64::from(v >> 2) / ts) as usize].snp += 1;
                }
                for &p in &b.indel_pos {
                    acc[((u64::from(p) - start) / ts) as usize].indel += 1;
                }
                acc
            },
        )
        .reduce(
            || vec![Counts::default(); n],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    x.snp += y.snp;
                    x.indel += y.indel;
                }
                a
            },
        );
    for table in [&src.reader.dense_snp, &src.reader.dense_indel]
        .into_iter()
        .flatten()
    {
        let pos = table.positions();
        let mut from = pos.partition_point(|&p| u64::from(p) < start);
        for (t, c) in counts.iter_mut().enumerate() {
            let to =
                from + pos[from..].partition_point(|&p| u64::from(p) < start + (t as u64 + 1) * ts);
            c.dense += (to - from) as u64;
            from = to;
        }
    }
    counts
}

/// The leading tiles of `encoded` (at least one) that fit `room`.
fn sub_band(encoded: &[u64], room: u64) -> usize {
    let mut total = 0u64;
    encoded
        .iter()
        .take_while(|&&e| {
            total = total.saturating_add(e);
            total <= room
        })
        .count()
        .max(1)
}

/// Staged INFO of one tile's listed sites, SNPs then indels, per field.
fn stage_info(src: &DirectSrc, tile: &TileAtoms) -> Vec<Vec<u32>> {
    src.info
        .iter()
        .map(|field| {
            tile.info_first
                .par_iter()
                .enumerate()
                .with_min_len(1024)
                .map(|(i, first)| {
                    let v = first.load(Relaxed);
                    let (hap, prov) = ((v >> 32) as usize, v as u32);
                    let class = usize::from(i >= tile.snp.len());
                    let dense = prov >> 31 == 1;
                    let view = &field.views[2 * usize::from(dense) + class];
                    let at = if dense {
                        (prov & !(1 << 31)) as usize
                    } else {
                        let vk = [&src.reader.vk_snp, &src.reader.vk_indel][class];
                        vk.column(src.orig_haps[hap] as usize).start + prov as usize
                    };
                    let x = to_f64(view.value_at(at), &field.spec);
                    field
                        .spec
                        .staged_bits(resolve_scalar(Some(&[x]), 1, &field.spec))
                })
                .collect()
        })
        .collect()
}

/// Where one contig's tiles go.
struct Output<'a> {
    cx: &'a ContigCtx<'a>,
    chunks: ChunkWriter,
    ilen: Option<IlenPrefix>,
    /// Per field of the callset.
    stats: Vec<ScanStats>,
    fmt_idx: Vec<usize>,
    opt: AsmOpts,
    /// Encoded bytes of the last band.
    written: u64,
}

impl Output<'_> {
    /// Encode `tiles` (relative to the band) and write them. Blocks go in
    /// groups of `group`, each written before the next is encoded.
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        src: &DirectSrc,
        atoms: &types::BandAtoms,
        calls: &[BlockCalls],
        carry: &[Vec<CarryDel>],
        tiles: Range<u32>,
        group: usize,
    ) -> Result<(), ConversionError> {
        let pool = self.cx.encode_pool;
        let n_blocks = calls.len();
        let group = group.clamp(1, n_blocks.max(1));
        // A group short of a whole tile is only ever cut from one tile.
        assert!(group >= n_blocks || tiles.len() == 1);
        // Blocks already passed of a tile that nothing has been written for.
        let mut pending = vec![0usize; tiles.len()];
        let mut started = vec![false; tiles.len()];
        for lo in (0..n_blocks).step_by(group) {
            let hi = (lo + group).min(n_blocks);
            let runs = (TASKS_PER_THREAD * pool.current_num_threads())
                .div_ceil(hi - lo)
                .clamp(1, tiles.len());
            let run_len = tiles.len().div_ceil(runs) as u32;
            let tasks: Vec<(usize, Range<u32>)> = (lo..hi)
                .flat_map(|b| {
                    let end = tiles.end;
                    tiles
                        .clone()
                        .step_by(run_len as usize)
                        .map(move |t| (b, t..end.min(t + run_len)))
                })
                .collect();
            let opt = &self.opt;
            let done: Vec<(usize, Vec<TileOut>)> = pool.install(|| {
                tasks
                    .into_par_iter()
                    .with_max_len(1)
                    .map(|(b, run)| {
                        let mut s = SCRATCH.take().unwrap_or_default();
                        let out = encode_run(src, atoms, &calls[b], &carry[b], run, opt, &mut s);
                        SCRATCH.set(Some(s));
                        (b, out)
                    })
                    .collect()
            });
            // Back to (tile, block) order.
            let mut per_block: Vec<Vec<TileOut>> = (lo..hi).map(|_| Vec::new()).collect();
            for (b, out) in done {
                per_block[b - lo].extend(out);
            }
            let mut per_block: Vec<_> = per_block.into_iter().map(Vec::into_iter).collect();
            for (i, t) in tiles.clone().enumerate() {
                let tile = atoms.band.first_tile + t;
                let mut chunks = Vec::with_capacity(hi - lo);
                let mut sums = Vec::new();
                let mut any_dict = false;
                for (b, outs) in (lo..hi).zip(&mut per_block) {
                    let out = outs.next().expect("one output per tile");
                    any_dict |= out.uses_dict;
                    self.written += out.chunk.as_ref().map_or(0, |c| c.0.len() as u64);
                    chunks.push(out.chunk);
                    if let Some(ilen) = out.ilen {
                        sums.push((self.cx.blocks[b].0, ilen));
                    }
                    for (&fi, s) in self.fmt_idx.iter().zip(&out.stats) {
                        self.stats[fi].merge(*s);
                    }
                }
                // A tile with no site in any block gets no row of its own.
                if !started[i] {
                    if chunks.iter().all(Option::is_none) {
                        pending[i] += chunks.len();
                        continue;
                    }
                    started[i] = true;
                    let mut all: Vec<_> = (0..pending[i]).map(|_| None).collect();
                    all.append(&mut chunks);
                    self.chunks.append(tile, 0, all, any_dict, pool)?;
                } else {
                    self.chunks
                        .append(tile, lo as u32, chunks, any_dict, pool)?;
                }
                if let Some(ip) = &mut self.ilen {
                    ip.push_sums(tile, &sums)?;
                }
            }
        }
        Ok(())
    }
}

/// Write one contig of a new store from its SVAR2 columns: the same files as
/// `write_contig`'s record path, band by band (see the design's section 4).
pub(super) fn write_contig_direct(
    contig: &str,
    src: DirectSrc,
    cx: &ContigCtx,
) -> Result<ContigOut, ConversionError> {
    let started = Instant::now();
    let d = cx.direct.expect("the direct engine's settings");
    let ContigStart {
        paths,
        n_haps,
        base,
        old_blocks,
        ..
    } = begin_contig(contig, cx)?;
    let pool = cx.encode_pool;
    let fields = &cx.params.fields;
    let info_idx = field_idx(fields, FieldCategory::Info);
    let shape = Shape::new(&src, cx);
    let lut_path = paths.long_alleles_bin();
    let lut_err = || io_err(format!("write {}", lut_path.display()));
    let mut lut_file: BufWriter<File> =
        BufWriter::with_capacity(1 << 20, open_at(&lut_path, base.long_alleles)?);
    let mut lut_offsets = vec![base.long_alleles];
    let mut out = Output {
        cx,
        chunks: ChunkWriter::create(
            &paths.chunks_bin(),
            cx.blocks.len(),
            base.chunks,
            cx.checksum,
        )?,
        ilen: if cx.ilen_prefix {
            Some(IlenPrefix::create(&paths, n_haps)?)
        } else {
            None
        },
        stats: vec![ScanStats::empty(); fields.len()],
        fmt_idx: field_idx(fields, FieldCategory::Format),
        opt: AsmOpts {
            checksum: cx.checksum,
            ilen_prefix: cx.ilen_prefix,
            coding: cx.params.hap_coding,
        },
        written: 0,
    };
    let mut sites = SiteSpool::create(&paths, cx.callset, info_idx.len())?;
    let density = pool.install(|| Density::new(&src, cx.tile_size));
    let fixed = shape.fixed(density.most_calls(), density.calls.len() as u64);
    let room = d.band_budget.saturating_sub(fixed);
    // Observed over bounded chunk bytes; only a detected budget uses it.
    let mut ratio = 1.0;
    let mut worst = 0.0f64;

    let mut cur = Cursors::new(&src);
    let mut carried = Vec::new();
    let mut carry: Vec<Vec<CarryDel>> = vec![Vec::new(); cx.blocks.len()];
    let mut lut = LutState::default();
    let ts = u64::from(cx.tile_size);
    let want_idx = shape.fields;
    let mut records = 0u64;
    // Nothing lies before the first region.
    let mut next = Some(src.regions.first().map_or(0, |&(s, _)| s / cx.tile_size));
    while let Some(first) = next {
        let longest = ((1u64 << 30) / ts).clamp(1, SVAR2_MAX_BAND_TILES as u64) as u32;
        let mut n_tiles = d.band_tiles.map_or_else(
            || {
                let costs: Vec<TileCost> = (0..longest)
                    .map(|t| {
                        let c = density.tile(u64::from(first) + u64::from(t));
                        TileCost {
                            gather: shape.gather(c),
                            encoded: shape.encoded(c, ratio),
                        }
                    })
                    .collect();
                band_len(&costs, fixed, d.band_budget) as u32
            },
            |n| n.clamp(1, longest),
        );
        // The last band's buffers are free; glibc would keep them resident.
        trim_heap();
        let (band, calls) = loop {
            let band = Band {
                first_tile: first,
                n_tiles,
                tile_size: cx.tile_size,
            };
            // A one-tile band cannot be halved, so nothing stops it.
            let cap = if n_tiles == 1 || d.band_tiles.is_some() {
                u64::MAX
            } else {
                let first = density.tile(u64::from(first));
                room.saturating_sub(shape.group_min(shape.encoded(first, ratio)))
            };
            match pool.install(|| gather_band(&src, band, cx.blocks, &mut cur, want_idx, cap)) {
                Ok(calls) => break (band, calls),
                Err(_) if n_tiles > 1 => n_tiles /= 2,
                // One tile has no byte cap: a block's calls overflow `u32`.
                Err(_) => {
                    return Err(ConversionError::Input(format!(
                        "{contig}: a haplotype block holds more than {} calls in one tile; \
                         lower tile_size or block_size",
                        u32::MAX
                    )));
                }
            }
        };
        let atoms =
            pool.install(|| resolve_band(&src, band, &calls, &mut carried, &mut lut, shape.info));
        lut_file.write_all(&lut.bytes).map_err(lut_err())?;
        lut.bytes.clear();
        lut_offsets.append(&mut lut.ends);

        let mut band_records = 0;
        for (i, tile) in atoms.tiles.iter().enumerate() {
            let n = tile.snp.len() + tile.indel.len();
            if n == 0 {
                continue;
            }
            band_records += n as u64;
            let info = pool.install(|| stage_info(&src, tile));
            for (&fi, column) in info_idx.iter().zip(&info) {
                for &x in column {
                    out.stats[fi].observe_staged(&fields[fi], x);
                }
            }
            let start = u32::try_from((u64::from(first) + i as u64) * ts)
                .expect("a tile with a site starts at a u32 position");
            sites.push_tile(start, &tile.snp, &tile.indel, &info)?;
        }

        // The counts are exact now: cut the band where its chunks would not
        // fit beside the gathered calls, and a tile that alone does not fit
        // into groups of blocks.
        let counts = pool.install(|| band_counts(&src, band, &calls));
        let gathered: u64 = counts.iter().map(|&c| shape.gather(c)).sum();
        let free = room.saturating_sub(gathered);
        let encoded: Vec<u64> = counts.iter().map(|&c| shape.encoded(c, ratio)).collect();
        out.written = 0;
        let mut t = 0;
        while t < n_tiles {
            let end = t + sub_band(&encoded[t as usize..], free) as u32;
            let whole = encoded[t as usize];
            let group = if end - t == 1 && whole > free {
                let block = (whole / shape.blocks.max(1)).max(1);
                (free / block).max(shape.threads).min(shape.blocks) as usize
            } else {
                cx.blocks.len()
            };
            out.encode(&src, &atoms, &calls, &carry, t..end, group)?;
            t = end;
        }
        if !d.strict {
            let bound: u64 = counts.iter().map(|&c| shape.encoded(c, 1.0)).sum();
            worst = worst.max(out.written as f64 / bound.max(1) as f64);
            ratio = (1.25 * worst).min(1.0);
        }

        pool.install(|| {
            carry = calls
                .par_iter()
                .zip(&carry)
                .map(|(calls, carry)| carry_out(&src, &atoms, calls, carry))
                .collect();
        });
        records += band_records;
        cx.sink.tick(contig, band_records);

        let end = u64::from(first) + u64::from(n_tiles);
        next = if !carried.is_empty() || carry.iter().any(|c| !c.is_empty()) {
            Some(end as u32)
        } else {
            // Skip to the next call or dense row.
            let dense = [&src.reader.dense_snp, &src.reader.dense_indel]
                .into_iter()
                .flatten()
                .filter_map(|table| next_in_regions(table.positions(), &src.regions, end * ts));
            calls
                .iter()
                .filter_map(|c| c.next_pos)
                .chain(dense)
                .min()
                .map(|pos| (u64::from(pos) / ts) as u32)
        };
    }

    let Output {
        chunks,
        ilen,
        stats,
        ..
    } = out;
    let hap_dict = chunks.finish(&paths, &base, old_blocks)?;
    if let Some(ip) = ilen {
        ip.finish(&paths, (0, 0), old_blocks, cx.blocks)?;
    }
    lut_file.flush().map_err(lut_err())?;
    drop(lut_file);
    let names: Vec<&str> = info_idx.iter().map(|&i| fields[i].name.as_str()).collect();
    let committed = finish_contig(
        contig,
        cx,
        &paths,
        &base,
        &lut_offsets,
        (records, 0),
        started,
        || sites.finish(&paths, cx.callset, &names),
    )?;
    Ok(ContigOut {
        committed,
        dropped: 0,
        stats,
        phase: PhaseFlags::NONE,
        hap_dict,
    })
}

#[cfg(test)]
mod tests {
    //! Whole stores written by [`Svar2Engine::Direct`] are compared, file by
    //! file, with those of [`Svar2Engine::Merge`] from the same SVAR2 files.

    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;

    use proptest::prelude::*;

    use super::*;
    use crate::field::{FieldSpec, HtslibType, StorageDtype};
    use crate::layout::{self, ContigPaths, FieldSub};
    use crate::logging::EventSink;
    use crate::nrvk::LongAlleleTableWriter;
    use crate::rvk::{VarKey, classify_variant};
    use crate::svar3::meta::{Meta3, Missingness};
    use crate::svar3::write::{Svar2Engine, WriteParams, convert_svar2};

    const PLOIDY: usize = 2;
    /// Long ALT alleles of the source LUT.
    const LONG: [&[u8]; 3] = [b"ACGTACGTACGTACG", b"TTTTTTTTTTTTTTTTTTTT", b"AC"];

    fn indel_key(i: u32) -> u32 {
        match i % 8 {
            0 => svar2_codec::encode_pure_del(-1),
            1 => svar2_codec::encode_pure_del(-3),
            2 => svar2_codec::encode_pure_del(-25),
            // Longer than two of the smaller tiles.
            3 => svar2_codec::encode_pure_del(-40_000),
            4 | 5 => {
                let alt: &[u8] = if i % 8 == 4 { b"AC" } else { b"GTG" };
                let (tx, _rx) = crossbeam_channel::unbounded();
                let mut bank = LongAlleleTableWriter::new(tx, 1 << 16);
                match classify_variant(alt.len() as i32 - 1, alt, &mut bank) {
                    VarKey::Indel(k) => k,
                    VarKey::Snp(_) => unreachable!(),
                }
            }
            x => svar2_codec::encode_lookup(x - 6),
        }
    }

    /// `(pos, key)` calls.
    type Column = Vec<(u32, u32)>;
    /// `(pos, key, carrier haps)` rows.
    type Rows = Vec<(u32, u32, Vec<usize>)>;

    #[derive(Clone, Debug, Default)]
    struct Contig {
        /// Per original hap, sorted by position; SNP then indel.
        vk: [Vec<Column>; 2],
        dense: [Rows; 2],
    }

    impl Contig {
        fn empty(n_samples: usize) -> Self {
            let columns = vec![Vec::new(); n_samples * PLOIDY];
            Self {
                vk: [columns.clone(), columns],
                dense: Default::default(),
            }
        }

        fn write(&self, dir: &Path, chrom: &str, n_samples: usize, fields: &[FieldSpec]) {
            let paths = ContigPaths::new(dir.to_str().unwrap(), chrom);
            let n_haps = n_samples * PLOIDY;
            let keys = |k: Vec<u32>, snp: bool| {
                if !snp {
                    return bytemuck::cast_slice(&k).to_vec();
                }
                let mut out = vec![0u8; k.len().div_ceil(4)];
                for (i, &c) in k.iter().enumerate() {
                    out[i >> 2] |= (c as u8) << ((i & 3) * 2);
                }
                out
            };
            let mut n_calls = [0; 2];
            for (class, sub) in [paths.var_key_snp_dir(), paths.var_key_indel_dir()]
                .into_iter()
                .enumerate()
            {
                fs::create_dir_all(&sub).unwrap();
                let mut offsets = vec![0u64];
                for c in &self.vk[class] {
                    offsets.push(offsets.last().unwrap() + c.len() as u64);
                }
                let all = self.vk[class].concat();
                n_calls[class] = all.len();
                let pos: Vec<u32> = all.iter().map(|c| c.0).collect();
                fs::write(layout::positions(&sub), bytemuck::cast_slice(&pos)).unwrap();
                let k = all.iter().map(|c| c.1).collect();
                fs::write(layout::alleles(&sub), keys(k, class == 0)).unwrap();
                ndarray_npy::write_npy(layout::offsets(&sub), &ndarray::Array1::from(offsets))
                    .unwrap();
            }
            let mut n_rows = [0; 2];
            for (class, sub) in [paths.dense_snp_dir(), paths.dense_indel_dir()]
                .into_iter()
                .enumerate()
            {
                let rows = &self.dense[class];
                n_rows[class] = rows.len();
                if rows.is_empty() {
                    continue;
                }
                fs::create_dir_all(&sub).unwrap();
                let pos: Vec<u32> = rows.iter().map(|r| r.0).collect();
                fs::write(layout::positions(&sub), bytemuck::cast_slice(&pos)).unwrap();
                let k = rows.iter().map(|r| r.1).collect();
                fs::write(layout::alleles(&sub), keys(k, class == 0)).unwrap();
                let mut genos = vec![0u8; (n_haps * rows.len()).div_ceil(8)];
                for (row, r) in rows.iter().enumerate() {
                    for &h in &r.2 {
                        crate::bits::set_bit(&mut genos, h * rows.len() + row);
                    }
                }
                fs::write(layout::genotypes(&sub), genos).unwrap();
            }
            fs::create_dir_all(paths.long_alleles_bin().parent().unwrap()).unwrap();
            fs::write(paths.long_alleles_bin(), LONG.concat()).unwrap();
            let mut offsets = vec![0u64];
            for a in LONG {
                offsets.push(offsets.last().unwrap() + a.len() as u64);
            }
            ndarray_npy::write_npy(paths.long_allele_offsets(), &ndarray::Array1::from(offsets))
                .unwrap();

            for (f, spec) in fields.iter().enumerate() {
                let format = spec.category == FieldCategory::Format;
                let cat = if format { "format" } else { "info" };
                for (i, (sub, n)) in [
                    (FieldSub::VkSnp, n_calls[0]),
                    (FieldSub::VkIndel, n_calls[1]),
                    (FieldSub::DenseSnp, n_rows[0]),
                    (FieldSub::DenseIndel, n_rows[1]),
                ]
                .into_iter()
                .enumerate()
                {
                    let n = if format && i >= 2 { n * n_samples } else { n };
                    let mut bytes = Vec::new();
                    for v in 0..n {
                        let x = (((f * 4 + i) as u64) << 32 ^ v as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            >> 40;
                        match spec.dtype {
                            StorageDtype::F32 => bytes.extend((x as f32 / 64.0).to_le_bytes()),
                            StorageDtype::I16 => bytes.extend((x as i16).to_le_bytes()),
                            _ => bytes.extend((x as i32).to_le_bytes()),
                        }
                    }
                    let path = paths.field_values(cat, &spec.name, sub);
                    fs::create_dir_all(path.parent().unwrap()).unwrap();
                    fs::write(path, bytes).unwrap();
                }
            }
        }
    }

    fn fields() -> Vec<FieldSpec> {
        let f = |name: &str, category, htype, dtype| FieldSpec {
            name: name.into(),
            category,
            htype,
            dtype,
            default: None,
        };
        use FieldCategory::{Format, Info};
        vec![
            f("DP", Info, HtslibType::Int, StorageDtype::I32),
            f("DS", Format, HtslibType::Float, StorageDtype::F32),
            f("AF", Info, HtslibType::Float, StorageDtype::F32),
            f("AD", Format, HtslibType::Int, StorageDtype::I16),
        ]
    }

    #[derive(Clone, Debug)]
    struct Case {
        n_samples: usize,
        contigs: Vec<Contig>,
        sample_idx: Vec<usize>,
        regions: Vec<(u32, u32)>,
        fields: bool,
        tile_size: u32,
        block_size: u32,
        ilen_prefix: bool,
    }

    impl Case {
        fn new(n_samples: usize, contigs: Vec<Contig>) -> Self {
            Case {
                n_samples,
                contigs,
                sample_idx: (0..n_samples).collect(),
                regions: Vec::new(),
                fields: true,
                tile_size: 16_384,
                block_size: 2,
                ilen_prefix: true,
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct Run {
        threads: usize,
        band: Option<u32>,
        budget: Option<u64>,
        strict: bool,
        concurrent: usize,
    }

    impl Default for Run {
        fn default() -> Self {
            Run {
                threads: 3,
                band: None,
                budget: None,
                strict: false,
                concurrent: 0,
            }
        }
    }

    type Tree = BTreeMap<String, Vec<u8>>;

    fn tree(dir: &Path) -> Tree {
        fn walk(root: &Path, dir: &Path, out: &mut Tree) {
            for e in fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    walk(root, &p, out);
                } else {
                    let name = p.strip_prefix(root).unwrap().to_str().unwrap().to_string();
                    out.insert(name, fs::read(&p).unwrap());
                }
            }
        }
        let mut out = Tree::new();
        walk(dir, dir, &mut out);
        out
    }

    /// Write `case`'s SVAR2 files under `dir/in`.
    fn write_source(case: &Case, dir: &Path) {
        let fields = if case.fields { fields() } else { Vec::new() };
        for (i, c) in case.contigs.iter().enumerate() {
            c.write(&dir.join("in"), &format!("chr{i}"), case.n_samples, &fields);
        }
    }

    fn convert_case(
        case: &Case,
        dir: &Path,
        out: &str,
        engine: Svar2Engine,
        run: Run,
    ) -> Result<(), ConversionError> {
        let sources = (0..case.contigs.len())
            .map(|i| {
                let source = SourceSpec::Svar2 {
                    store: dir.join("in").to_str().unwrap().into(),
                    n_samples: case.n_samples,
                    sample_idx: case.sample_idx.clone(),
                    regions: case.regions.clone(),
                };
                (format!("chr{i}"), source)
            })
            .collect();
        let mut meta = Meta3::new(
            PLOIDY as u32,
            case.tile_size,
            case.block_size,
            Missingness::Unknown,
        );
        meta.ilen_prefix = case.ilen_prefix;
        let params = WriteParams {
            hap_coding: None,
            samples: case.sample_idx.iter().map(|s| format!("s{s}")).collect(),
            sources: vec!["in".into()],
            fasta: None,
            chunk_size: 3,
            skip_out_of_scope: false,
            check_ref: crate::normalize::CheckRef::Error,
            processing_threads: 1,
            dense_cap: 2,
            long_allele_capacity: 1 << 16,
            concurrent_contigs: match engine {
                Svar2Engine::Direct { .. } => run.concurrent,
                Svar2Engine::Merge => 1,
            },
            encode_threads: run.threads,
            fields: if case.fields { fields() } else { Vec::new() },
        };
        BAND_TILES.with(|b| b.set(run.band));
        let result = convert_svar2(
            sources,
            &dir.join(out),
            &mut meta,
            params,
            engine,
            None,
            &EventSink::disabled(),
        );
        BAND_TILES.with(|b| b.set(None));
        result.map(|_| ())
    }

    /// Every run of the direct engine writes the record path's files.
    fn check(case: &Case, runs: &[Run]) -> Tree {
        let tmp = tempfile::tempdir().unwrap();
        write_source(case, tmp.path());
        convert_case(
            case,
            tmp.path(),
            "merge",
            Svar2Engine::Merge,
            Run::default(),
        )
        .unwrap();
        let want = tree(&tmp.path().join("merge"));
        for (i, &run) in runs.iter().enumerate() {
            let out = format!("direct{i}");
            let engine = Svar2Engine::Direct {
                budget: run.budget,
                strict: run.strict,
            };
            convert_case(case, tmp.path(), &out, engine, run).unwrap();
            let got = tree(&tmp.path().join(&out));
            assert_eq!(
                got.keys().collect::<Vec<_>>(),
                want.keys().collect::<Vec<_>>(),
                "{run:?}"
            );
            for (name, bytes) in &want {
                assert!(
                    got[name] == *bytes,
                    "{name} differs under {run:?}\n{case:?}"
                );
            }
        }
        want
    }

    /// Threads x band lengths, then the memory budgets.
    fn all_runs() -> Vec<Run> {
        let mut runs: Vec<Run> = [1, 3, 8]
            .into_iter()
            .flat_map(|threads| {
                [Some(1), Some(2), None].map(|band| Run {
                    threads,
                    band,
                    ..Run::default()
                })
            })
            .collect();
        // Nothing fits: one-tile bands, a few blocks at a time.
        runs.extend([1, 3].map(|threads| Run {
            threads,
            budget: Some(1),
            ..Run::default()
        }));
        runs.push(Run {
            concurrent: 2,
            ..Run::default()
        });
        runs
    }

    /// Positions near both ends of tiles 0, 1, 2 and 6.
    fn position(tile_size: u32) -> impl Strategy<Value = u32> {
        (
            prop::sample::select(vec![0u32, 1, 2, 6]),
            prop_oneof![0u32..6, tile_size - 6..tile_size],
        )
            .prop_map(move |(t, off)| t * tile_size + off)
    }

    fn contig(n_samples: usize, tile_size: u32) -> impl Strategy<Value = Contig> {
        let n_haps = n_samples * PLOIDY;
        let column = move |snp: bool, max: usize| {
            prop::collection::vec((position(tile_size), 0u32..8), 0..max).prop_map(move |mut c| {
                for x in &mut c {
                    x.1 = if snp { x.1 % 4 } else { indel_key(x.1) };
                }
                c.sort_by_key(|x| x.0);
                c
            })
        };
        let rows = move |snp: bool| {
            (
                column(snp, 8),
                prop::collection::vec(prop::collection::vec(0..n_haps, 0..4), 8),
            )
                .prop_map(|(rows, haps)| {
                    rows.into_iter()
                        .zip(haps)
                        .map(|((p, k), h)| (p, k, h))
                        .collect::<Vec<_>>()
                })
        };
        (
            prop::collection::vec(column(true, 10), n_haps),
            prop::collection::vec(column(false, 6), n_haps),
            rows(true),
            rows(false),
        )
            .prop_map(|(snp, indel, dense_snp, dense_indel)| Contig {
                vk: [snp, indel],
                dense: [dense_snp, dense_indel],
            })
    }

    fn case() -> impl Strategy<Value = Case> {
        (2usize..5, prop::sample::select(vec![16_384u32, 1_000_000])).prop_flat_map(
            |(n, tile_size)| {
                let samples = Just((0..n).collect::<Vec<_>>())
                    .prop_shuffle()
                    .prop_flat_map(move |v| (1..=n).prop_map(move |k| v[..k].to_vec()));
                let regions = prop_oneof![
                    Just(Vec::new()),
                    prop::collection::btree_set(position(tile_size), 2..6).prop_map(|s| {
                        let v: Vec<u32> = s.into_iter().collect();
                        v.as_chunks::<2>().0.iter().map(|&[a, b]| (a, b)).collect()
                    }),
                ];
                (
                    prop::collection::vec(contig(n, tile_size), 1..3),
                    samples,
                    regions,
                    any::<bool>(),
                    1u32..4,
                    any::<bool>(),
                )
                    .prop_map(
                        move |(contigs, sample_idx, regions, fields, block, ilen_prefix)| Case {
                            n_samples: n,
                            contigs,
                            sample_idx,
                            regions,
                            fields,
                            tile_size,
                            block_size: block * PLOIDY as u32,
                            ilen_prefix,
                        },
                    )
            },
        )
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(16))]

        #[test]
        fn direct_stores_equal_merge_stores(case in case()) {
            check(&case, &all_runs());
        }
    }

    /// One SNP per hap in each of `tiles`.
    fn snps_in(n_samples: usize, tile_size: u32, tiles: &[u32]) -> Contig {
        let mut c = Contig::empty(n_samples);
        for (h, column) in c.vk[0].iter_mut().enumerate() {
            column.extend(
                tiles
                    .iter()
                    .map(|&t| (t * tile_size + h as u32, h as u32 % 4)),
            );
        }
        c
    }

    #[test]
    fn empty_contig() {
        check(
            &Case::new(3, vec![Contig::empty(3), snps_in(3, 16_384, &[1])]),
            &all_runs(),
        );
    }

    #[test]
    fn region_without_a_variant() {
        let mut case = Case::new(3, vec![snps_in(3, 16_384, &[0, 2])]);
        case.regions = vec![(20_000, 20_100)];
        check(&case, &all_runs());
    }

    #[test]
    fn contig_ending_in_a_deletion_that_crosses_tiles() {
        let mut c = snps_in(3, 16_384, &[0]);
        // Reaches tiles 1 and 2, then ends the contig.
        c.vk[1][4].push((16_000, indel_key(3)));
        c.dense[1].push((16_100, indel_key(3), vec![1, 5]));
        let files = check(&Case::new(3, vec![c]), &all_runs());
        let ntiles = files
            .iter()
            .find(|(k, _)| k.starts_with("chr0") && k.ends_with("block_ntiles.bin"))
            .unwrap_or_else(|| panic!("{:?}", files.keys()))
            .1;
        assert_eq!(&ntiles[..4], &4u32.to_le_bytes(), "{:?}", files.keys());
    }

    #[test]
    fn distant_tiles_and_many_blocks() {
        let tiles: Vec<u32> = (0..3).chain(200..203).collect();
        let mut case = Case::new(40, vec![snps_in(40, 16_384, &tiles)]);
        case.block_size = 2;
        check(&case, &all_runs());
    }

    #[test]
    fn a_max_mem_under_the_floor_is_refused_and_writes_nothing() {
        let case = Case::new(3, vec![snps_in(3, 16_384, &[0])]);
        let tmp = tempfile::tempdir().unwrap();
        write_source(&case, tmp.path());
        let engine = Svar2Engine::Direct {
            budget: Some(1_000_000),
            strict: true,
        };
        let e = convert_case(&case, tmp.path(), "out", engine, Run::default()).unwrap_err();
        assert!(e.to_string().contains("max_mem"), "{e}");
        assert!(!tmp.path().join("out").exists());
    }

    #[test]
    fn mapped_pages_are_bounded_by_the_haps_held_and_the_file() {
        let window = 2 * FAULT_AROUND as u64;
        let group = RELEASE_HAPS as u64;
        // Long columns: one group per thread, not the whole file.
        let file = 40_000 * 160_000;
        let held = mapped_pages(&[file], 40_000, 40_000, 8);
        assert!(held >= 8 * group * 160_000 && held < file / 20, "{held}");
        // Two samples of a million: at most their own windows.
        assert_eq!(
            mapped_pages(&[file], 2_000_000, 4, 8),
            4 * (file / 2_000_000 + window)
        );
        // Never more than the file.
        assert_eq!(mapped_pages(&[1000, 0], 10, 10, 8), 1000);
    }

    #[test]
    fn next_in_regions_skips_what_the_regions_drop() {
        let pos = [1, 5, 10, 11, 12, 30, 40, 41];
        let regions = [(11, 12), (13, 20), (40, 41)];
        assert_eq!(next_in_regions(&pos, &regions, 0), Some(11));
        assert_eq!(next_in_regions(&pos, &regions, 12), Some(40));
        assert_eq!(next_in_regions(&pos, &regions, 41), None);
        assert_eq!(next_in_regions(&pos, &[], 6), Some(10));
        assert_eq!(next_in_regions(&pos, &[(50, 60)], 0), None);
        assert_eq!(next_in_regions(&[], &regions, 0), None);
    }

    #[test]
    fn contigs_over_the_call_limit_convert_alone_largest_first() {
        let big = BIG_CONTIG_CALLS;
        let (alone, together) = group_contigs(&[5, big, big - 1, 2 * big, 0]);
        assert_eq!(alone, [3, 1]);
        assert_eq!(together, [0, 2, 4]);
    }

    #[test]
    fn sub_band_takes_at_least_one_tile() {
        assert_eq!(sub_band(&[10, 10, 10], 0), 1);
        assert_eq!(sub_band(&[10, 10, 10], 19), 1);
        assert_eq!(sub_band(&[10, 10, 10], 20), 2);
        assert_eq!(sub_band(&[10, 10, 10], u64::MAX), 3);
    }
}
