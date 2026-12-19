//! Explicit readahead for `chunks.bin` (module `reader`, child module so it
//! sees the reader's private state).
//!
//! Under [`IoMode::Prefetch`] the chunk file is mapped `MADV_RANDOM` (a cold
//! scattered batch no longer reads 8x the bytes it needs through the
//! kernel's readahead) and the readers ask for exactly what they will touch
//! with `MADV_WILLNEED` first: the kernel then fetches all the spans in
//! parallel instead of one serial page fault at a time. Whole-tile streams
//! WILLNEED the contiguous span of a tile across all blocks a few tiles
//! ahead, which gives back the sequential readahead `MADV_RANDOM` removed.
//!
//! Prefetching only changes which pages are resident when a read faults on
//! them, never what is read: output is byte-identical between modes.

use std::io;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use memmap2::{Advice, Mmap};
use rayon::prelude::*;

use super::{ChunkView, ContigReader3, rd_u32, rd_u64};

/// One chunk a batch cell scans: the cell's hap (local to its block) and
/// its window in tile offsets.
#[derive(Clone, Copy)]
struct Item {
    row: u64,
    local: u32,
    qs_off: u32,
    qe_off: u32,
}

/// Threads that wait on page faults while the batch is planned. Distinct
/// from the compute pool: they only block on I/O.
const IO_THREADS: usize = 32;

fn io_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(IO_THREADS)
            .thread_name(|i| format!("svar3-io-{i}"))
            .build()
            .expect("I/O thread pool")
    })
}

/// Whether every page of `[s, e)` of `map` is in the page cache.
fn resident(map: &Mmap, s: u64, e: u64) -> bool {
    let s = s & !(PAGE - 1);
    let n = (e - s).div_ceil(PAGE) as usize;
    let mut v = vec![0u8; n];
    // SAFETY: `[s, s + n * PAGE)` lies in the mapping (`e` is a chunk end,
    // within the committed file) and `v` has one byte per page.
    let r = unsafe {
        libc::mincore(
            map.as_ptr().add(s as usize) as *mut _,
            n * PAGE as usize,
            v.as_mut_ptr(),
        )
    };
    r == 0 && v.iter().all(|b| b & 1 == 1)
}

/// Batches per residency window: a row found resident stays "warm" for this
/// many batches before it is checked again.
const WARM_PERIOD: u64 = 64;

/// Per-row memo of residency checks, so rows of a hot store cost one relaxed
/// load per batch instead of a `mincore` over the whole chunk. Only a hint:
/// a stale answer costs latency (a row evicted within its window is not
/// re-prefetched), never correctness.
#[derive(Debug, Default)]
pub(crate) struct WarmRows {
    batches: AtomicU64,
    /// Window id (+1) in which each row was last found resident; 0 = never.
    seen: OnceLock<Box<[AtomicU32]>>,
    /// One bit per (row, hap of its block) already planned this window, and
    /// the window it belongs to: a batch repeating cells skips them.
    planned: OnceLock<Box<[AtomicU64]>>,
    planned_window: AtomicU32,
    /// First bit of each block in `planned`, and the total.
    bit_base: OnceLock<(Vec<u64>, u64)>,
}

impl WarmRows {
    /// The current window and the memo, without starting a batch.
    fn window(&self, n_rows: usize) -> (u32, &[AtomicU32]) {
        let seen = self
            .seen
            .get_or_init(|| (0..n_rows).map(|_| AtomicU32::new(0)).collect());
        let w = self.batches.load(Ordering::Relaxed) / WARM_PERIOD + 1;
        (w as u32, seen)
    }

    /// Marks the (row, hap) bit `bit` planned in `window` (of `n_bits`
    /// bits); false if it already was.
    fn first_plan(&self, n_bits: u64, window: u32, bit: u64) -> bool {
        let bits = self.planned.get_or_init(|| {
            (0..n_bits.div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect()
        });
        if self.planned_window.load(Ordering::Relaxed) != window {
            // New window: forget everything (racing batches only re-plan).
            if self.planned_window.swap(window, Ordering::Relaxed) != window {
                bits.iter().for_each(|w| w.store(0, Ordering::Relaxed));
            }
        }
        let m = 1u64 << (bit % 64);
        bits[(bit / 64) as usize].fetch_or(m, Ordering::Relaxed) & m == 0
    }

    /// Starts a batch; returns its window id (never 0).
    fn begin(&self, n_rows: usize) -> (u32, &[AtomicU32]) {
        let seen = self
            .seen
            .get_or_init(|| (0..n_rows).map(|_| AtomicU32::new(0)).collect());
        let w = self.batches.fetch_add(1, Ordering::Relaxed) / WARM_PERIOD + 1;
        (w as u32, seen)
    }
}

/// How a reader pulls `chunks.bin` pages in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoMode {
    /// `MADV_RANDOM` plus explicit `MADV_WILLNEED` of the spans a batch
    /// query or tile stream will read (cold network storage). The default.
    #[default]
    Prefetch,
    /// Plain mmap with the kernel's default readahead.
    Mmap,
}

/// Bytes of each chunk's head WILLNEEDed per batch cell: the 80-byte header,
/// the sub-index and the dense flags, which every lookup reads.
pub(crate) const HEAD_BYTES: u64 = 16 << 10;

/// Most bytes one batch (or one stream step) asks the kernel to fetch, so a
/// huge batch cannot evict what it prefetched first.
pub(crate) const BATCH_BUDGET: u64 = 1 << 30;

/// Tiles a stream prefetches ahead of the one it is decoding.
pub(crate) const STREAM_LOOKAHEAD: u64 = 2;

const PAGE: u64 = 4096;

/// Sort `spans` (`[start, end)` byte ranges) and merge those closer than
/// `gap` bytes; returns them in file order.
pub(crate) fn coalesce(mut spans: Vec<(u64, u64)>, gap: u64) -> Vec<(u64, u64)> {
    spans.par_sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (s, e) in spans {
        match out.last_mut() {
            Some(l) if s <= l.1.saturating_add(gap) => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// `MADV_WILLNEED` on `spans` of `map`, in order, until `budget` bytes.
fn willneed(map: &Mmap, spans: &[(u64, u64)], mut budget: u64) -> io::Result<()> {
    for &(s, e) in spans {
        // madvise wants a page-aligned start.
        let s = s & !(PAGE - 1);
        let e = e.min(map.len() as u64);
        if e <= s {
            continue;
        }
        let len = (e - s).min(budget);
        map.advise_range(Advice::WillNeed, s as usize, len as usize)?;
        budget -= len;
        if budget == 0 {
            break;
        }
    }
    Ok(())
}

impl ContigReader3 {
    /// Whether this reader prefetches.
    #[inline]
    pub(crate) fn prefetching(&self) -> bool {
        self.io == IoMode::Prefetch
    }

    /// WILLNEED chunk spans (file offsets). Advice is best effort: a failed
    /// madvise never fails a read.
    fn willneed_spans(&self, spans: Vec<(u64, u64)>) {
        if spans.is_empty() {
            return;
        }
        if let Some(m) = &self.chunks.map {
            let spans = coalesce(spans, PAGE);
            let _ = willneed(m, &spans, BATCH_BUDGET);
        }
    }

    /// Chunk rows a `(qs, qe)` query on `hap` scans (as `query_hap_sel`).
    fn cell_rows(&self, hap: u32, qs: u32, qe: u32) -> Range<u64> {
        let (b, _) = self.locate(hap);
        let nt = self.block_ntiles[b];
        if qs > qe || nt == 0 {
            return 0..0;
        }
        let qe_scan = (qe as u64).max(qs as u64 + 1);
        let t_lo = qs / self.tile_size;
        let t_hi = (((qe_scan - 1) / self.tile_size as u64) as u32).min(nt - 1);
        if t_lo > t_hi {
            return 0..0;
        }
        let r0 = self.block_row_start[b];
        r0 + t_lo as u64..r0 + t_hi as u64 + 1
    }

    /// What a batch cell reads of chunk `row`: its hap (local to the block)
    /// and the tile-relative window, as `query_hap_sel` computes them.
    fn batch_items(
        &self,
        cells: &[(u32, u32)],
        regions: &[(u32, u32)],
        window: Option<u32>,
    ) -> Vec<Item> {
        let (base, n_bits) = self.warm.bit_base.get_or_init(|| {
            let (mut at, mut prev) = (0u64, 0u32);
            let base = (0..self.block_ntiles.len())
                .map(|b| {
                    let o = at;
                    at += (self.block_hap_end[b] - prev) as u64 * self.block_ntiles[b] as u64;
                    prev = self.block_hap_end[b];
                    o
                })
                .collect();
            (base, at)
        });
        let t_size = self.tile_size as u64;
        let mut items: Vec<Item> = cells
            .par_iter()
            .with_min_len(256)
            .flat_map_iter(|&(r, hap)| {
                let (qs, qe) = regions[r as usize];
                let (b, local) = self.locate(hap);
                let rows = self.cell_rows(hap, qs, qe);
                let t0 = rows.start.saturating_sub(self.block_row_start[b]);
                let qe_scan = (qe as u64).max(qs as u64 + 1);
                let bh = (self.block_hap_end[b]
                    - b.checked_sub(1).map_or(0, |p| self.block_hap_end[p]))
                    as u64;
                rows.enumerate().filter_map(move |(i, row)| {
                    if let Some(w) = window {
                        let bit = base[b] + (row - self.block_row_start[b]) * bh + local as u64;
                        if !self.warm.first_plan(*n_bits, w, bit) {
                            return None;
                        }
                    }
                    let ts = (t0 + i as u64) * t_size;
                    Some(Item {
                        row,
                        local,
                        qs_off: (qs as u64).saturating_sub(ts) as u32,
                        qe_off: (qe_scan - ts).min(u32::MAX as u64) as u32,
                    })
                })
            })
            .collect();
        items.par_sort_unstable_by_key(|i| i.row);
        items
    }

    /// Absolute `chunks.bin` byte range of non-empty chunk `row`.
    fn row_span(&self, row: u64) -> Option<(u64, u64)> {
        let len = rd_u32(self.chunk_len.get(), row as usize) as u64;
        (len > 0).then(|| {
            let o = rd_u64(self.chunk_offset.get(), row as usize);
            (o, o + len)
        })
    }

    /// Prefetch for a batch query over `(region, hap)` cells (module doc).
    /// Rows already resident in the page cache are skipped, so a hot batch
    /// pays one `mincore` per distinct chunk. Three async WILLNEED steps,
    /// each of what the previous step's (parallel, blocking) reads
    /// located: chunk heads; sub-index, site records and `hap_index`
    /// entries (dictionary: offset table and window blocks); each hap's
    /// run. No-op under [`IoMode::Mmap`].
    pub(crate) fn prefetch_batch(&self, cells: &[(u32, u32)], regions: &[(u32, u32)]) {
        self.prefetch_batch_with(cells, regions, true);
    }

    /// [`Self::prefetch_batch`]; `skip_resident = false` plans every row even
    /// when its pages are cached (tests).
    pub(super) fn prefetch_batch_with(
        &self,
        cells: &[(u32, u32)],
        regions: &[(u32, u32)],
        skip_resident: bool,
    ) {
        let Some(map) = self.chunks.map.as_ref().filter(|_| self.prefetching()) else {
            return;
        };
        let (window, seen) = self.warm.begin(self.chunk_len.get().len() / 4);
        let mut items = self.batch_items(cells, regions, skip_resident.then_some(window));
        items.retain(|i| self.row_span(i.row).is_some());
        let mut groups: Vec<Range<usize>> = Vec::new();
        let mut at = 0;
        while at < items.len() {
            let row = items[at].row;
            let end = at + items[at..].partition_point(|i| i.row == row);
            groups.push(at..end);
            at = end;
        }
        // A row read for at least half its block's haps is a tile stream's:
        // fetch it whole and the next tiles of its block ahead of the caller.
        let (dense, groups): (Vec<_>, Vec<_>) = groups.into_iter().partition(|g| {
            let (b, _) = self.row_loc(items[g.start].row);
            let n_haps =
                self.block_hap_end[b] - b.checked_sub(1).map_or(0, |p| self.block_hap_end[p]);
            2 * g.len() as u64 >= n_haps as u64
        });
        if !dense.is_empty() {
            let mut rows: Vec<u64> = Vec::new();
            for g in &dense {
                let row = items[g.start].row;
                let (b, t) = self.row_loc(row);
                rows.push(row);
                let ahead = STREAM_LOOKAHEAD.min(self.block_ntiles[b] as u64 - 1 - t);
                rows.extend(row + 1..=row + ahead);
            }
            self.prefetch_rows(&rows);
        }
        // Cold rows only: one residency check per distinct row.
        let groups: Vec<Range<usize>> = groups
            .into_iter()
            .filter(|g| {
                let (s, e) = self.row_span(items[g.start].row).expect("filtered above");
                let row = items[g.start].row as usize;
                if skip_resident {
                    if seen[row].load(Ordering::Relaxed) == window {
                        return false;
                    }
                    if resident(map, s, e) {
                        seen[row].store(window, Ordering::Relaxed);
                        return false;
                    }
                }
                true
            })
            .collect();
        if groups.is_empty() {
            return;
        }
        // 1. chunk heads.
        let heads = groups
            .iter()
            .map(|g| {
                let (s, e) = self.row_span(items[g.start].row).expect("filtered above");
                (s, e.min(s + HEAD_BYTES))
            })
            .collect();
        self.willneed_spans(heads);
        // 2. Sections named by the headers (parallel blocking reads on the
        // I/O pool; each thread advises what it located straight away).
        let adv = |base: u64, r: Range<usize>| {
            let _ = willneed(
                map,
                &[(base + r.start as u64, base + r.end as u64)],
                BATCH_BUDGET,
            );
        };
        #[allow(clippy::type_complexity)]
        let secs = |row: u64| -> Option<(u64, &[u8], [Range<usize>; 5])> {
            let (base, _) = self.row_span(row)?;
            let b = self.chunk_bytes(row).ok()?;
            let sec = |i: usize| -> Option<Range<usize>> {
                let (o, l) = (
                    rd_u32(b.get(40 + 8 * i..44 + 8 * i)?, 0),
                    rd_u32(b.get(44 + 8 * i..48 + 8 * i)?, 0),
                );
                let (o, e) = (o as usize, o as usize + l as usize);
                (e <= b.len()).then_some(o..e)
            };
            Some((base, b, [sec(0)?, sec(1)?, sec(2)?, sec(3)?, sec(4)?]))
        };
        io_pool().install(|| {
            groups.par_iter().for_each(|g| {
                if let Some((base, _, s)) = secs(items[g.start].row) {
                    // sub-index (+ dense flags), the first class head, and
                    // the whole `hap_index` (a few KB: n_haps entries).
                    adv(base, s[0].clone());
                    adv(base, s[1].start..s[1].start + 32);
                    adv(base, s[2].clone());
                }
            })
        });
        // 3. The second class head sits after the first class's records.
        io_pool().install(|| {
            groups.par_iter().for_each(|g| {
                if let Some((base, b, s)) = secs(items[g.start].row) {
                    let head = &b[s[1].start..(s[1].start + 32).min(b.len())];
                    let n_snp = rd_u32(b, 12) as u64;
                    if head.len() == 32 {
                        let stride: u64 =
                            head[..5].iter().chain(&head[6..7]).map(|&w| w as u64).sum();
                        let words = (n_snp * stride).div_ceil(64) * 8;
                        let at = s[1].start + 32 + words as usize;
                        adv(base, at..(at + 32).min(b.len()));
                    }
                }
            })
        });
        // 4. Site records, window blocks and each hap's run.
        let spans: Vec<(u64, u64)> = io_pool().install(|| {
            groups
                .par_iter()
                .flat_map_iter(|g| {
                    let row = items[g.start].row;
                    let (base, _) = self.row_span(row).expect("filtered above");
                    let mut rel: Vec<Range<usize>> = Vec::new();
                    if let Ok(bytes) = self.chunk_bytes(row)
                        && let Ok(v) = ChunkView::parse_prevalidated(bytes)
                    {
                        for it in &items[g.clone()] {
                            v.prefetch_spans(it.local, it.qs_off, it.qe_off, &mut rel);
                            rel.extend(v.run_span(it.local));
                        }
                    }
                    rel.into_iter()
                        .map(move |r| (base + r.start as u64, base + r.end as u64))
                })
                .collect()
        });
        self.willneed_spans(spans);
    }

    /// WILLNEED the stored bytes of chunk-index `rows` (a stream's next
    /// batch of rows, in file order).
    pub(crate) fn prefetch_rows(&self, rows: &[u64]) {
        if !self.prefetching() {
            return;
        }
        let Some(map) = self.chunks.map.as_ref() else {
            return;
        };
        let (offs, lens) = (self.chunk_offset.get(), self.chunk_len.get());
        let (window, seen) = self.warm.window(lens.len() / 4);
        let spans = rows
            .iter()
            .filter_map(|&r| {
                let len = rd_u32(lens, r as usize) as u64;
                if len == 0 || seen[r as usize].load(Ordering::Relaxed) == window {
                    return None;
                }
                let o = rd_u64(offs, r as usize);
                if resident(map, o, o + len) {
                    seen[r as usize].store(window, Ordering::Relaxed);
                    return None;
                }
                Some((o, o + len))
            })
            .collect();
        self.willneed_spans(spans);
    }

    /// WILLNEED the chunks of `blocks` at tiles `tiles` (a tile stream's
    /// next steps). Rows of one tile are adjacent in the file, so a full
    /// block set is one contiguous span per callset.
    pub(crate) fn prefetch_tiles(&self, blocks: impl Iterator<Item = usize>, tiles: Range<u64>) {
        if !self.prefetching() {
            return;
        }
        let rows: Vec<u64> = blocks
            .flat_map(|b| {
                let nt = self.block_ntiles[b] as u64;
                let r0 = self.block_row_start[b];
                (tiles.start..tiles.end.min(nt)).map(move |t| r0 + t)
            })
            .collect();
        self.prefetch_rows(&rows);
    }

    /// Chunk rows in `chunks.bin` order, in batches of at most `bytes`
    /// stored bytes (one oversize row is its own batch; empty rows ride
    /// along): for whole-contig scans that prefetch one batch ahead.
    pub(crate) fn row_batches(&self, bytes: u64) -> Vec<Vec<u64>> {
        let (offs, lens) = (self.chunk_offset.get(), self.chunk_len.get());
        let mut rows: Vec<u64> = (0..self.n_rows()).collect();
        rows.par_sort_unstable_by_key(|&r| (rd_u64(offs, r as usize), r));
        let mut out: Vec<Vec<u64>> = Vec::new();
        let mut acc = 0u64;
        for r in rows {
            let len = rd_u32(lens, r as usize) as u64;
            match out.last_mut() {
                Some(b) if acc + len <= bytes => {
                    b.push(r);
                    acc += len;
                }
                _ => {
                    out.push(vec![r]);
                    acc = len;
                }
            }
        }
        out
    }
}
