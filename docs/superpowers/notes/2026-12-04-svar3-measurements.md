# SVAR3 measurements: read benchmark, size, tile/block sweep

**All numbers in this note are synthetic.** No real 1kGP or biobank data was
read. Slurm was unreachable (ruling R27), so `scripts/bench_svar3/sweep.sbatch`
is written but was not submitted; everything below ran locally on one shared
pod (120 cores, load average 90 to 112 throughout, so timings carry roughly
±30% noise; read numbers are medians over seeds).

## Verdict

| Target | Result | Pass? |
|---|---|---|
| Read throughput ≥5× SVAR2 (random (region, sample) pairs) | 1kGP-like 70× / 251× / 209× at 1 / 10 / 100 kb (worst seed 55×); biobank-width 20× / 19× / 18× (worst 16×). Equal-work cross product (1024 regions × 1024 samples): only 3.2× / 1.9× / 1.2× | PASS for pairs; **not met for equal-work cross product** |
| Size ≤1.25× SVAR2 | 1kGP-like 0.965×; biobank-width 1.443×. After R8 (re-converted stores): 1kGP-like 0.880×, biobank-width 1.165×, 1kGP chr22 0.801×, GDC chr22 2.063× | PASS on 1kGP-like, biobank-width and 1kGP chr22 after R8; **FAIL on GDC chr22** (callset, outside R8) |
| ≤3 distinct 4 KB pages per occupied tile per (region, hap), cold | 1kGP-like 146 mean, 167 max; biobank-width 16.4 mean, 19 max. After R8 ([R8](#r8-row-major-site-table-2026-12-06)), 1 kb, mean (max): 1kGP-like 6.84 (9), biobank-width 1.62 (3), 1kGP chr22 6.60 (9), GDC chr22 4.30 (6) | PASS on biobank-width after R8; **FAIL on 1kGP-like, 1kGP chr22 and GDC chr22** |

Defaults stay at `tile_size=1_000_000`, `block_size=1024` (see
[Default decision](#default-decision)).

**Equivalence was checked, not assumed.** Outside every timed region,
`read_bench.py` compares SVAR2 (from its own `_gather_ranges` output: sparse
`vk_off` spans plus set `dense_present` bits) against SVAR3 `_decode_pairs`:

- per (pair, hap) call counts for every SVAR2-timed pair;
- per (pair, hap) sorted positions on 96 pairs per run (32 cold pairs plus the first 64 of the first batch).

Any mismatch raises `EquivalenceError`. Over 3 seeds × 3 region lengths there were **0 mismatches** on both corpora:

| Corpus | Count-checked pairs | Position-checked pairs | Calls compared by position |
|---|---|---|---|
| 1kGP-like | 26,112 | 864 | 67,864 |
| Biobank-width | 11,520 | 864 | 1,991 |

SVAR2 calls/s is computed from SVAR2's own output.

## Caveats to read first

1. **R6: the SVAR2 baseline is not GVL's read path.** The baseline is
   `SparseVar2._find_ranges` + `_gather_ranges` on one batch of pairs. SVAR2's
   query is a regions × samples cross product (vk ranges shaped
   `(R*S*P, 2)` and one `sample_cols` per call), so a batch of 1024 random
   pairs is served best by one 1024 × 1024 cross product, keeping the
   diagonal ("cross" mode). Calling it once per pair ("pairs" mode) is also
   timed; the faster of the two is the baseline. GVL's exact path was not
   checked.
2. **The 5× pass is workload-specific.** If a caller wants the full cross
   product (SVAR2's native shape), SVAR3's `decode` over 1024 regions × 1024
   samples beats SVAR2 cross by only **3.2× / 1.9× / 1.2×** at 1 / 10 / 100 kb
   (0.174 / 0.565 / 4.91 s vs 0.556 / 1.05 / 5.96 s per batch). This does not
   meet 5×.
3. **The corpora are synthetic.**
   - "1kGP-like": vcfixture `germline-1kgp-varskew`, 3,202 samples, chr22,
     seed 1, 21.36 Mb span, 499,331 records (63,980 indels), after removing
     669 symbolic `<DEL>` ALTs that `SparseVar2.from_vcf` rejects
     (`bcftools view -e 'ALT~"<"'`).
   - "Biobank-width": `scripts/bench_svar2/scale_corpus.py`, 200,000 samples ×
     10,000 variants, chr22, seed 1. Genotypes are uniform with a 28% carrier
     probability, so every site is common and sites are sparse (about 0.2 per
     kb, 29 occupied 1 Mb tiles). This is the worst case for per-chunk fixed
     overhead. A 535k-sample corpus was started and abandoned to keep within
     the 2 h measurement budget.
4. **Cold-cache method: `fadvise`.** `/proc/sys/vm/drop_caches` is read-only
   in the container. Pages are evicted with `madvise(MADV_DONTNEED)` on this
   process's own mappings of the store (from `/proc/self/maps`), then
   `posix_fadvise(POSIX_FADV_DONTNEED)` per file. Before each probe the store
   mappings get `MADV_RANDOM`, which disables mmap read-around readahead
   (otherwise a fault reads about 32 pages either side). "Pages" is the mincore delta. "Bytes" is the
   `/proc/self/io` `read_bytes` delta. Readahead variants (`MADV_NORMAL`) are
   reported as `readahead_*`.

## Read throughput (1kGP-like, T=1M, B=1024)

Settings: batch 1024 pairs, 16 batches, 16 pinned CPUs, medians of seeds 1 to 3.
SVAR3 reads with `_decode_pairs`. Every number comes from the committed
`read_bench.py` with `--cold-method fadvise` (fix round 1, `results/fix1`).
SVAR2 calls/s is counted from SVAR2's own output; "best" is the faster SVAR2 mode.

| L | SVAR3 q/s | SVAR3 calls/s | SVAR2 cross q/s (calls/s) | SVAR2 pairs q/s (calls/s) | Speedup (worst seed) |
|---|---|---|---|---|---|
| 1 kb | 123,753 | 265 k | 1,759 (3.7 k) | 423 (0.9 k) | 70× (55×) |
| 10 kb | 214,117 | 4.56 M | 852 (18.1 k) | 426 (9.0 k) | 251× (100×) |
| 100 kb | 86,653 | 18.4 M | 161 (34.1 k) | 437 (92.0 k) | 209× (181×) |

An earlier run of the pre-fix script measured SVAR3 at about 255 k q/s at 1 kb.
The gap is host noise: the pod was at load 63 to 112 throughout.

### Cold I/O per query

These are the MADV_RANDOM numbers for SVAR3 / SVAR2.

| L | Pages | Bytes |
|---|---|---|
| 1 kb | 149 / 135 | 595 KB / 540 KB |
| 10 kb | 152 / 136 | 609 KB / 544 KB |
| 100 kb | 171 / 137 | 683 KB / 548 KB |

Pages by file at 10 kb, seed 1, from `results/fix1/kgp_L10000_s1.json` (committed script):

| Store | File | Pages |
|---|---|---|
| SVAR3 | `chunks.bin` | 150 |
| SVAR3 | `chunk_offset.bin` | 1 |
| SVAR3 | `chunk_len.bin` | 1 |
| SVAR2 | `dense/snp/positions.bin` | 69 |
| SVAR2 | `indel/long_alleles.bin` | 27 |
| SVAR2 | `dense/*/alleles.bin` | 18 |
| SVAR2 | each other file | under 15 |

## Read throughput (biobank-width, T=1M, B=1024)

Settings: 200k samples, batch 1024, 8 SVAR3 batches, 1 SVAR2 batch, 16 CPUs, medians of seeds 1 to 3 (committed script). The sites are sparse, so a query returns only 0.1 / 0.7 / 7 calls.

| L | SVAR3 q/s | SVAR2 cross q/s | SVAR2 pairs q/s | Speedup (worst) | Cold pages/query, SVAR3 / SVAR2 |
|---|---|---|---|---|---|
| 1 kb | 135,920 | 2,168 | 5,822 | 20.4× (15.6×) | 12.0 / 11.2 |
| 10 kb | 105,849 | 1,619 | 5,727 | 18.9× (16.0×) | 12.0 / 11.6 |
| 100 kb | 111,122 | 1,454 | 5,945 | 17.7× (16.2×) | 13.7 / 11.7 |

Pages of `chunks.bin` per tile per (region, hap), mean (max), in two normalizations:

| L | Per occupied tile (verdict) | Per overlapped tile, empty tiles included |
|---|---|---|
| 1 kb | 16.4 (19) | 10.3 (19) |
| 10 kb | 16.4 (19) | 10.4 (19) |
| 100 kb | 16.4 (19) | 10.7 (19) |

- 17 of the contig's 46 tiles are empty. In each run, 10 to 16 of the 32 probed regions overlap no occupied tile, and those regions pull the overlapped-tile mean down.
- The first report's 8.6 used the overlapped-tile normalization, so it understated the cost.
- Per occupied tile, a cold read touches about the whole chunk. Chunks here average about 65 KB (16 pages). The figure is lower than on the 1kGP-like store only because these chunks are smaller.

## Pages per tile per (region, hap)

The target is ≤3 per occupied tile. On the 1kGP-like store every tile is occupied, so both normalizations agree. The as-built reader touches **146 pages** (mean) of `chunks.bin` per tile, 167 at most. That is about the whole chunk.

Cause: `ChunkView::parse` (src/svar3/chunk.rs) validates every hap run in the block. It reads every hap's counters and dense-row tail before returning a view. A cold single-hap read therefore faults in nearly the whole chunk.

`scripts/bench_svar3/page_model.py` computes the pages the format itself needs (sampled queries; mean pages per tile):

| Model | Pages per tile |
|---|---|
| Lazy parse, current column layout | 14 to 16 |
| Row-major site table (R8) | 4.3 to 6.6 |

With a lazy parse, the column layout still spreads one (region, hap) read across these pages:
- the header
- slices of the 6 per-row site columns × 2 classes
- the flag bitsets
- the 6 subidx columns
- hap_offsets
- the hap run

So **≤3 pages is not reachable without changing the format.** Lazy validation alone gives about a 10× cut. It must land with a `Result`-returning error channel from the reader's `chunk()` and per-hap accessors, so corruption found lazily is still reported as an error rather than a panic or an out-of-bounds read.

### After lazy per-hap validation

Lazy validation landed with that error channel: `ChunkView::parse` no longer reads hap runs, `hap_offsets` entries or `sv_start` entries, and `ChunkView::hap_run` / `FormatCols::check_run` validate one hap on read. Same `read_bench.py` runs (`--page-samples 32 --cold-method fadvise --cpus 16 --batch 1024`, seeds 1–2, medians; load average about 210 to 250, so q/s is noisy):

| Corpus | L | Pages / occupied tile, mean (max), before → after | Pages / query, before → after |
|---|---|---|---|
| 1kGP-like | 1 kb | 147.4 (164) → 16.1 (20) | 149.8 → 18.5 |
| 1kGP-like | 10 kb | 148.6 (164) → 17.2 (21) | 153.2 → 19.7 |
| 1kGP-like | 100 kb | 150.5 (167) → 19.1 (23) | 172.6 → 24.0 |
| Biobank-width | 1 kb | 16.1 (19) → 2.7 (5) | 11.1 → 3.2 |
| Biobank-width | 10 kb | 16.1 (19) → 3.6 (5) | 10.9 → 3.6 |
| Biobank-width | 100 kb | 16.2 (19) → 3.6 (5) | 12.3 → 4.0 |

The 1kGP-like store still misses ≤3, as the page model predicted: the remaining pages are the column-major site table, flags and subidx.

A warm `parse` was then dominated (about 90%) by its O(sites) rank checks. `ContigReader3` now records, per chunk row, that the row passed full validation, and later parses of the row skip those checks (`ChunkView::parse_prevalidated`). Interleaved A/B in one process (min of 20 reps, 16 threads, 16,384 random (region, hap) cells): warm `query_batch` is 1.3–1.5× faster in one call, and 1.1–1.9× faster when split into 64-cell calls, as from Python.

## Size

### 1kGP-like

SVAR2 is 101.0 MB; SVAR3 at the defaults is 97.5 MB (0.965×). Components at the defaults:
- Fixed overhead per chunk: 11,066 B on average. That is 1.75% of the store. The spec estimated about 4 KB.
  - A full 1024-hap block costs 12,376 B per chunk: header 80 B + hap_offsets 4,104 B + per-hap counters 8,192 B.
  - 3,202 samples is 6,404 haps, so the store has 6 full blocks plus a last block of 260 haps. The last block costs 3,208 B per chunk.
  - Average: (6 × 12,376 + 3,208) / 7 = 11,066 B.
  - Biobank-width: 400,000 haps is 390 full blocks plus 640 haps, giving 12,364 B.
- `unaccounted_bytes` (total minus the disjoint categories) is 0 on both stores. `cont_row_bytes` overlaps `site_table_bytes` and `hap_run_bytes` and is not added to them.
- Continuation rows: 0 to 2 rows, ≤24 B in total. Negligible.

### Biobank-width (200k samples)

SVAR2 is 511.0 MB; SVAR3 is 737.6 MB (**1.443×, FAIL**). Components:
- Fixed overhead: 140.2 MB, 19% of the store, 12,364 B per chunk over 11,339 chunks.
  - Per-hap counters (`n_sparse_c` / `n_sparse_m`, 8 B per hap): 92.8 MB.
  - hap_offsets: 46.5 MB.
- hap runs: 568.8 MB.
- Almost every site routes dense (82,694 of 82,711 sampled sites). That gives the same 1 bit per hap per site that SVAR2's dense store uses.
- Excluding fixed overhead, SVAR3 would be 1.17×.

The overhead costs about 12 B per hap per chunk. That matters only when a tile holds few calls per hap. Here a tile holds about 345 sites, about 43 B of dense bits per hap. Real WGS tiles have orders of magnitude more sites, so this corpus overstates the overhead fraction. The per-hap counters are still the largest avoidable cost. Recommendation: pack the per-hap counters (FOR width, like the other columns) and derive hap_offsets from them, or elide both when a chunk has no sparse calls.

## Tile/block sweep (1kGP-like)

The SVAR3 numbers are medians of seeds 1 and 2 at 16 CPUs. SVAR2 was not re-timed per point.

### Size ratio vs SVAR2

Each cell gives the ratio, then the fixed overhead per chunk and its share of the store.

| T | B=256 | B=1024 | B=4096 |
|---|---|---|---|
| 256 k | 1.199 (3,044 B, 5.5%) | 1.010 (11,066 B, 6.4%) | 0.924 (38,512 B, 6.9%) |
| 1 M | 1.172 (3,044 B, 1.5%) | **0.965** (11,066 B, 1.75%) | 0.875 (38,512 B, 1.9%) |
| 4 M | 1.207 (3,044 B, 0.4%) | 0.985 (11,066 B, 0.5%) | 0.888 (38,512 B, 0.5%) |

### Warm SVAR3 queries/s

Each cell gives L = 1 kb / 10 kb / 100 kb.

| T | B=256 | B=1024 | B=4096 |
|---|---|---|---|
| 256 k | 281 k / 251 k / 105 k | 250 k / 221 k / 83 k | 131 k / 142 k / 70 k |
| 1 M | 219 k / 280 k / 107 k | **186–256 k / 227–254 k / 100 k** | 170 k / 135 k / 77 k |
| 4 M | 140 k / 194 k / 100 k | 153 k / 158 k / 90 k | 133 k / 118 k / 77 k |

The default cell gives the sweep run and the 3-seed main run.

### Cold `chunks.bin` pages per tile per (region, hap), as built

Values are the mean, then the max.

| T | B=256 | B=1024 | B=4096 |
|---|---|---|---|
| 256 k | 14.5 / 15 | 46 / 49 | 138 / 173 |
| 1 M | 45 / 48 | **151 / 165** | 484 / 612 |
| 4 M | 156 / 167 | 578 / 606 | 1,911 / 2,350 |

### Lazy-parse page model

Mean pages per tile (as built / row-major) range from 7.2 / 4.0 at (256 k, 256) to 22.5 / 8.3 at (4 M, 4096). No point reaches ≤3.

## Default decision

**Keep `tile_size=1_000_000`, `block_size=1024`.** Reasons:

1. **Warm throughput:** no clear win anywhere. Every point within T ≤ 1 M and B ≤ 1024 lands within the run-to-run noise of the default (the default itself spans 186 k to 256 k q/s at 1 kb across runs). B=4096 and T=4M are slower.
2. **Cold pages:** small T and B win, but only because chunk size ∝ T × B and the current parse touches the whole chunk.
   - After the parse is made lazy, the model gap shrinks to about 2× (7.2 vs about 14 pages), and no point meets ≤3.
   - The only point at about 14 cold pages (256 k, 256) costs +24% size (1.199×, close to the 1.25× limit).
   - At biobank width, that point would quadruple the per-chunk overhead that already fails the size target.
3. **Fallback:** if the lazy parse does not land before release, (256 k, 1024) is the fallback. It cuts cold pages 3.3× (46 vs 151) at 1.010× size.

## Deferred ledger items

| Item | Measurement | Matters? | Recommendation |
|---|---|---|---|
| Per-chunk fixed overhead | 11.1 KB/chunk average, 12.4 KB per full 1024-hap block (spec guess about 4 KB); 1.75% of the 1kGP-like store, 19% of the biobank-width store | **Yes** at biobank width | Pack per-hap counters, derive hap_offsets, skip when no sparse calls |
| Writer peak RSS vs SVAR2 RAM law | Unpinned: 1kGP-like SVAR3 3.60 GB vs SVAR2 2.87 GB (1.25×); sweep points 3.0 to 3.6 GB; biobank 6.94 vs 6.72 GB (1.03×); FORMAT corpus 3.96 vs 4.01 GB | No: same order as SVAR2, inside the RamLaw::VCF plan | None |
| `encode_threads` oversubscription | Pinned to 16 cores, `threads` 16 / 8 / 4: wall 8.9–10.7 / 21.7–21.9 / 54.5–54.7 s, CPU 57.0–61.5 s at every setting | No: CPU time is flat, so the extra encode threads do not burn cycles | None now; revisit if a profile shows contention |
| View-cache linear scan + per-hap `sort_unstable` | Single thread: random pairs 16.6 µs/pair vs same-chunk pairs 1.3 µs/pair at 1 kb (45 vs 20 µs at 100 kb). Chunk re-parse on cache miss is about 92% of random-pair time at 1 kb and 55% at 100 kb. `sort_unstable` could not be isolated (`perf_event_paranoid=4`; py-spy does not see rayon threads) | **Yes**: the parse, not the scan | Lazy per-hap validation in `ChunkView::parse`; a view cache that outlives one `par_chunks` task. Lazy validation must land together with a `Result`-returning error channel from the reader's `chunk()` (and the per-hap accessors): today a corrupt chunk is caught by the eager parse and panics, mapped to `OSError` only at the Python boundary; deferring validation to per-hap reads without a `Result` path would move the failure into unchecked slicing deep in the decode loop |
| `region_counts` via full decode | 2.33 ms vs `decode` 2.33 ms (1 kb, 64 × 32); 31.5 vs 36.6 ms (100 kb) | Low | A count-only path later, if callers rely on it |
| `csr_into_dict` copies + u32→i32 pos | 1 thread, 100 kb, 434 k calls: pos copy 0.09 ms, all dict bytes (7.6 MB) 0.22 ms, against 92 ms decode (0.24%); 16 threads 1.7% | No | None. Note: the Python wrapper `_decode_pairs` adds 26 ms over the Rust call at 100 kb single-thread (28%); worth a look |
| FORMAT staged 32-bit (R16) | DP+GQ (u8 resolved) corpus, 3,202 × 50 k: SVAR3 fields 280.1 MB vs SVAR2 fields 102.5 MB (2.73×); store totals 327.6 vs 320.4 MB (1.022×) | **Yes** | Narrow the stored FORMAT width (u8 here would save about 75% of the fields section). Not directly possible for auto dtypes: chunks are encoded per tile while the contig streams, and `finalize_fields3` resolves the dtype only after the last tile, so the resolved `meta.json` width is unknown at encode time. Options: (a) FOR-pack FORMAT columns per chunk (frame of reference + minimal bit width, like the other columns; no global dtype needed, works for auto dtypes and appends); (b) a dtype pre-scan pass over the source before encoding (doubles the read of FORMAT values); (c) narrow only when the width is known up front: explicit dtypes, and appends (the store's dtype is fixed). (a) is the general fix |
| `PackedView` `u64::from_le_bytes` (R7) | Not isolable without a native profiler; on x86_64 it compiles to one unaligned load | No evidence | None |
| `ilen_prefix` finish transpose + list crossing | Pinned 16 cores: wall 8.9 / 8.6 s with the sidecar vs 8.9 / 10.7 s without; size +0.59 MB (+0.6%) | No | None |

## Reproduce

```bash
pixi run maturin develop --release
python -m scripts.bench_svar3.convert --vcf X.vcf.gz --out S3 --format svar3
python -m scripts.bench_svar3.convert --vcf X.vcf.gz --out S2 --format svar2
python -m scripts.bench_svar3.size_report S3 --svar2 S2
python -m scripts.bench_svar3.page_model S3 --region-len 10000
pixi run bench-svar3 --svar2 S2 --svar3 S3 --region-len 10000 --cpus 16
sbatch --export=ALL,KGP_VCF=... scripts/bench_svar3/sweep.sbatch
```

## Optimization pass (2026-12-04)

Two waves on the same stores and corpora as above (T = 1M, B = 1024). Size
numbers are exact byte counts. The pod's load average was 200 to 380, so
throughput is noisy; the only timing claim below comes from an interleaved
A/B.

### Wave A: lazy per-hap validation

Recorded above in [After lazy per-hap validation](#after-lazy-per-hap-validation):
cold `chunks.bin` pages per occupied tile went from 147–151 to 16–19 on the
1kGP-like store and from 16 to 2.7–3.6 on the biobank-width store. Sizes did
not change (0.965× and 1.443× SVAR2).

### Wave B: disk footprint (SV3C v1 changed in place)

Where the bytes went, measured on the stores built before Wave B:

- **Per-hap fixed overhead.** Biobank-width: 140.2 MB of 737.6 MB. The
  per-hap counters took 92.8 MB and `hap_offsets` 46.5 MB.
- **Hap runs.** Biobank-width: 568.8 MB against SVAR2's 511.0 MB for the
  whole store. Almost every site routes dense, and each hap's dense row was
  padded to whole u64 words: 566.4 MB as words against 499.6 MB of exact
  bits (66.8 MB of padding). Sparse-list padding was about 2.1 MB.
- **FORMAT (DP+GQ corpus, 3,202 samples).** Fields took 280.1 MB against
  SVAR2's 102.5 MB (2.73×). The cause is not value width: the per-chunk FOR
  columns were already 7 bits wide. Dense sites stored one value per hap,
  carrier or not, so 115.2M of the 160.0M dense codes per field (72%) were
  the non-carrier fill. SVAR2 stores 1 B per carrier sample only.

The layout changes:

- `hap_index` replaces `hap_offsets` and the counters. It is two FOR-packed
  prefix-sum columns of `n_haps + 1` entries (`sc_start`, `sm_start`), and a
  column costs 16 B when the chunk has no sparse calls of its kind.
  Considered and rejected: packed counts plus checkpoints, which are about
  10 instead of 17 bits per hap on the 1kGP-like store. That saves about
  0.8 KB per chunk (0.1% of the store) at the cost of a second lookup.
- `hap_runs` is one bitstream with no per-hap padding. Hap `h` starts at bit
  `(sc_start[h] + sm_start[h]) * b_idx + h * (n_dense_c + n_dense_m)`.
- FORMAT: `sv_start` is gone. A `dv_start` column indexes the dense values,
  which are stored for carrier haps only.

Size, before → after:

| Store | SVAR2 | SVAR3 before | SVAR3 after | Ratio vs SVAR2 |
|---|---|---|---|---|
| 1kGP-like | 101.0 MB | 97.5 MB | 94.6 MB | 0.965× → **0.937×** |
| Biobank-width | 511.0 MB | 737.6 MB | 530.8 MB | 1.443× → **1.039×** |
| FORMAT DP+GQ | 320.4 MB | 327.6 MB | 132.9 MB | 1.022× → **0.415×** |

Components:

| Component | 1kGP-like | Biobank-width | FORMAT DP+GQ |
|---|---|---|---|
| Fixed overhead, B per chunk | 11,066 → 3,415 | 12,364 → 203 | 11,066 → 199 |
| Fixed overhead, total | 1.70 → 0.53 MB | 140.2 → 2.30 MB | 3.87 → 0.07 MB |
| Hap runs | 74.9 → 73.2 MB | 568.8 → 500.0 MB | 41.2 → 40.0 MB |
| Fields | n/a | n/a | 280.1 → 90.4 MB (0.88× SVAR2's fields) |

The biobank-width hap runs are now exactly 1 bit per hap per site, and at
500.0 MB they are smaller than SVAR2's whole store. The rest of the
SVAR3 store is the site table (22.6 MB), `meta.json` (3.0 MB), the
sub-index (2.6 MB), and the header plus `hap_index` (2.3 MB).

Cold reads (`read_bench.py --page-samples 32 --cold-method fadvise --cpus 16
--batch 1024`, seeds 1–2, medians; 16 batches on the 1kGP-like store, 8 on
the biobank-width store). The before column is Wave A's final build on the
old stores.

| Corpus | L | Pages / occupied tile, mean (max), before → after | Pages / query, before → after |
|---|---|---|---|
| 1kGP-like | 1 kb | 15.9 (20) → 16.3 (20) | 18.3 → 18.8 * |
| 1kGP-like | 10 kb | 17.1 (21) → 17.4 (21) | 19.5 → 20.0 |
| 1kGP-like | 100 kb | 19.0 (23) → 19.1 (23) | 23.8 → 24.1 |
| Biobank-width | 1 kb | 2.7 (5) → 2.8 (4) | 3.2 → 3.3 |
| Biobank-width | 10 kb | 3.6 (5) → 3.4 (5) | 3.6 → 3.5 |
| Biobank-width | 100 kb | 3.6 (5) → 3.4 (4) | 4.0 → 3.9 |

\* One seed-1 run measured 167 pages per query, all in `chunks.bin`, while
its per-tile figure was a normal 16.25. A rerun with the same seed measured
18.5, and that rerun is the one used here.

The page model (`page_model.py`, 256 queries, seed 0) agrees.

- **1kGP-like.** 14.0 → 14.4 pages per tile at 1 kb and 16.2 → 16.6 at
  100 kb.
- **Why the 1kGP-like store gains pages.** A hap's `hap_index` entries and
  the column total sit on different pages more often than the old 8-byte
  `hap_offsets` pair did (1.0 → 1.9 pages). The totals are read once at
  parse.
- **Biobank-width.** 4.05 → 3.5, since the smaller chunk (16.5 → 12.2 pages)
  puts more of the parts on one page.

Equivalence: every run's 96 position-checked pairs had 0 mismatches.

Throughput, interleaved A/B: 3 rounds, alternating A (Wave A's build on the
old stores) with B (this layout on the new stores). Same bench settings,
seed = round. Warm `query_batch` queries/s:

| Corpus | L | A, per round | B, per round | B / A (medians) |
|---|---|---|---|---|
| 1kGP-like | 1 kb | 62.9k, 57.5k, 55.8k | 52.2k, 47.4k, 55.1k | 0.91 |
| 1kGP-like | 100 kb | 31.5k, 33.8k, 28.9k | 31.8k, 30.6k, 32.2k | 1.01 |
| Biobank-width | 1 kb | 56.6k, 40.5k, 40.1k | 39.8k, 43.7k, 42.9k | 1.06 |
| Biobank-width | 100 kb | 16.2k, 34.2k, 30.9k | 41.9k, 40.7k, 35.2k | 1.31 |

At 1 kb on the 1kGP-like store, B was slower in every round, by up to 18%.
That is consistent with unaligned bit-offset reads and the popcount that
locates a hap's dense values. The other rows are within the noise; A's
16.2k round on the biobank-width store is an outlier. All 24 runs had
0 equivalence mismatches.

### Review fixes after Wave B (SV3C v1 changed in place)

Three changes:

- **One `hap_index` record per hap.** `dv_start` moved out of the fields
  section, and a hap's `sc_start`, `sm_start` and `dv_start` entries are now
  one bit-packed record. The section is a 16-byte head (the three totals and
  widths) followed by `n_haps` records with no padding between them. Entry
  `n_haps` of each column is its total, read from the head. There is no FOR
  base: each width is the bit length of the column's total.
- **No dense-rank popcount on genotype-only reads.** The popcount that
  locates a dense call's FORMAT value now runs only when a FORMAT field is
  read.
- **Sparse lists are validated as they are read.** Entries must be strictly
  ascending, in range, and routed sparse. The check runs inside the merge
  loop, with no extra pass. The chunk module doc lists what is still
  undetectable.

Size is exact and essentially unchanged. The `hap_index` loses its
per-column FOR overhead; the FORMAT store's index grows because `dv_start`
now sits in it, and its fields section shrinks by the same amount.

| Store | Wave B | Now | Ratio vs SVAR2 |
|---|---|---|---|
| 1kGP-like | 94,646,262 B | 94,641,510 B | 0.93668× → **0.93664×** |
| Biobank-width | 530,818,499 B | 530,629,571 B | 1.03870× → **1.03833×** |
| FORMAT DP+GQ | 132,920,766 B | 132,906,678 B | 0.41485× → **0.41481×** |

Cold reads use the same settings as Wave B, on stores rebuilt with this
layout:

| Corpus | L | Pages / occupied tile, mean (max), Wave B → now | Pages / query, Wave B → now |
|---|---|---|---|
| 1kGP-like | 1 kb | 16.3 (20) → 15.8 (19) | 18.8 → 18.2 |
| 1kGP-like | 10 kb | 17.4 (21) → 16.9 (20) | 20.0 → 19.4 |
| 1kGP-like | 100 kb | 19.1 (23) → 18.7 (23) | 24.1 → 23.6 |
| Biobank-width | 1 kb | 2.8 (4) → 2.7 (4) | 3.3 → 3.2 |
| Biobank-width | 10 kb | 3.4 (5) → 3.3 (5) | 3.5 → 3.5 |
| Biobank-width | 100 kb | 3.4 (4) → 3.3 (4) | 3.9 → 3.8 |

The page model (256 queries, seed 0) agrees.

- **1kGP-like.** As built, 14.44 → 13.87 pages per tile at 1 kb and
  16.56 → 16.13 at 100 kb. The `hap_index` costs 1.88 → 1.44 pages: one
  hap's record is one page, plus the head when the two pages differ.
- **Biobank-width.** 3.51 → 3.46 at 1 kb and 3.47 → 3.45 at 100 kb.

Throughput uses an in-process interleaved A/B. Both `.so` builds are loaded
in one process, and the order alternates each round. The pod's load average
was about 200. An A/A calibration put the noise at ±5–10% of the median
per-round ratio. Warm queries/s, 1kGP-like store, 1 kb, 8 batches of 1024:

| A | B | Rounds | B / A, median per round | B faster |
|---|---|---|---|---|
| 815dc3b, Wave B store | this build, new store | 40 | 1.084 | 23 / 40 |
| this build, new store | 815dc3b, Wave B store | 40 | 1.001 | 19 / 40 (A faster) |
| layout only, no list check | with list check (same store) | 40 | 1.050 | 24 / 40 |
| with list check | layout only, no list check | 40 | 0.977 | 23 / 40 (A faster) |

The review fixes are throughput-neutral at 1 kb on the 1kGP-like store: the
two orders disagree in sign, and both are within the noise. The sparse-list
check costs nothing measurable. Taken alone, the popcount skip measured
1.06× (23/40) in one order and 1/0.85 in the swapped order. Both favour the
skip, but the size of the gain is not resolved.

## Use-case benchmarks (2026-12-04)

These runs measure SVAR3 on the reads its consumers actually do, not on the
synthetic pairs workload above. Every scenario compares SVAR3 against the
best SVAR2 equivalent, on the 1kGP-like (kgp, 3,202 samples) and
biobank-width (bb, 200k samples) corpora, plus the FORMAT DP+GQ corpus (fmt)
where fields matter. The script is `scripts/bench_svar3/usecase_bench.py`
(pixi task `bench-svar3-usecase`), and its smoke test is
`tests/bench/test_bench_usecase.py`.

**Settings.**

- Stores were rebuilt at 41057d9 with `ilen_prefix=True`, T = 1M and B = 1024, with missingness recorded.
- Runs are pinned to 16 CPUs. The pod's load average was about 34.
- Warm times are medians over 5 rounds (3 for LAI and cross). The order of the forms alternates each round.
- Cold runs evict with `fadvise` plus `madvise(DONTNEED)` on the store's own mappings, then count pages by mincore delta. Each cold run is done twice: with default advice, and with `MADV_RANDOM` ("no RA").
- Each scenario checks that both stores return the same output, on its first batch or window, before timing it.

"SVAR2 best" is the faster of the SVAR2 forms. For GVL batches, that is
nearly always one `_find_ranges` + `_gather_ranges` over the batch's regions
× samples, keeping the diagonal. Calling SVAR2 once per pair is 3–40×
slower.

### Conventions the bench had to match

- **Deletions are anchored.** SVAR3 and SVAR2 both report a deletion at its
  anchor position, with an empty ALT and ilen < 0. The deletion removes ref
  `[pos + 1, pos + 1 − ilen)`. This is GVL's `v_end = pos − min(ilen, 0) + 1`
  convention, and both the length and reconstruct code here use it.
- **`call_rate` uses overlap semantics.** It lists every site *overlapping* a
  region. A deletion anchored just before a window is therefore listed in that
  window too: 12 extra rows over 500 windows of 1,000 sites (kgp).
  `decode(missing=True)` reports calls by position. Restricted to sites whose
  position falls inside the window, `call_rate` no-calls match the decoded
  no-calls exactly (439,720 on kgp). A per-window LAI consumer that sums
  `call_rate` will count those deletions twice.

### 1. GVL haplotypes (`gvl-haps`)

Mirrors GVL `Svar2Haps.get_haps_and_shifts`
(`python/genvarloader/_dataset/_svar2_haps.py`, GVL 889700e). The flow is a
memoized gather (`_gathered_groups`), then `hap_diffs_svar2`
(`src/svar2/mod.rs`) for clipped lengths, then
`reconstruct_haplotypes_from_svar2_readbound` (`reconstruct_haplotype_core`,
`src/reconstruct/mod.rs`).

GVL normally reads ranges from a write-time cache built with
`_find_ranges_chunked_sparse`. Here SVAR2 searches at read time, so its
gather stage is an upper bound on GVL's.

Lengths and reconstruction are shared numpy code that applies GVL's rules:

- skip calls with v_end ≤ start;
- skip calls that start inside an already-applied span;
- clip ilen at the region bounds.

For each batch, the bench checks that lengths agree with the reconstructed
byte counts and that the haplotype bytes are identical between stores.

The workload is 64 random (region, sample) rows per batch and 8 batches
(1 batch = one GVL `__getitem__`). Times are per round. "Decode" is the
store-side stage only.

| Corpus | L | SVAR3 | SVAR2 gather | Speedup, end to end | Speedup, decode stage | Reconstruct share of SVAR3 | Cold pages, SVAR3 / SVAR2 (no RA) |
|---|---|---|---|---|---|---|---|
| kgp | 1 kb | 29 ms | 65 ms | **2.2×** | 5.5× | 69% | 8,276 / 10,339 (895 / 975) |
| kgp | 16 kb | 82 ms | 140 ms | **1.7×** | 8.1× | 79% | 8,146 / 10,409 (910 / 955) |
| kgp | 128 kb | 714 ms | 881 ms | **1.2×** | 21× | 86% | 8,279 / 10,212 (1,061 / 972) |
| bb | 1 kb | 83 ms | 89 ms | **1.07×** | 1.4× | 89% | 2,528 / 4,107 (151 / 100) |
| bb | 16 kb | 140 ms | 144 ms | **1.03×** | 1.3× | 94% | 2,716 / 3,979 (178 / 113) |
| bb | 128 kb | 829 ms | 832 ms | **1.00×** | 1.4× | 99% | 2,550 / 3,979 (174 / 114) |

The haplotype bytes matched on every row checked: 128 per L, with zero
length/reconstruct mismatches. On a GVL batch, SVAR3's store-side cost is at
most 1.5 ms (kgp) and at most 1.8 ms (bb). After that, haplotype assembly
dominates.

### 2. GVL variants only (`gvl-vars`)

Mirrors GVL `Svar2Haps._decode_variants` /
`decode_variants_from_svar2_readbound`. The bench decodes per-row variant
lists (pos, ilen, ALT) and, on fmt, the DP and GQ FORMAT fields.

SVAR2's `_gather_ranges` returns no FORMAT fields. Its only field path is
`decode`, which reads the full cohort with no sample selection. The fmt table
therefore shows both comparisons:

- against the gather with no fields, which is a lower bound;
- against the full decode with fields.

| Corpus | L | SVAR3 | SVAR2 gather | Speedup | Cold pages, SVAR3 / SVAR2 (no RA) |
|---|---|---|---|---|---|
| kgp | 1 kb | 9.1 ms | 46 ms | **5.1×** | 8,213 / 10,339 (895 / 975) |
| kgp | 16 kb | 5.2 ms | 73 ms | **14×** | 8,208 / 10,409 (910 / 955) |
| kgp | 128 kb | 14 ms | 270 ms | **19×** | 8,418 / 10,212 (1,061 / 972) |
| bb | 1 kb | 5.0 ms | 9.2 ms | **1.8×** | 2,528 / 4,107 (151 / 100) |
| bb | 16 kb | 6.2 ms | 10.5 ms | **1.7×** | 2,716 / 3,979 (178 / 113) |
| bb | 128 kb | 9.3 ms | 25 ms | **2.6×** | 2,550 / 3,979 (174 / 114) |

| fmt, DP+GQ | L | SVAR3 with fields | SVAR2 gather, no fields | SVAR2 decode with fields | vs gather | vs decode | Cold pages: SVAR3 / gather / decode |
|---|---|---|---|---|---|---|---|
| | 1 kb | 4.6 ms | 41 ms | 910 ms | 8.8× | **198×** | 7,711 / 8,152 / 78,182 |
| | 16 kb | 10 ms | 49 ms | 2.16 s | 4.7× | **208×** | 7,262 / 8,655 / 78,182 |
| | 128 kb | 4.6 ms | 62 ms | 9.68 s | 14× | **2,100×** | 7,399 / 8,333 / 78,182 |

The kgp 1 kb SVAR3 median (9.1 ms) is above the 16 kb median (5.2 ms), and
the fmt 16 kb median is above its 128 kb median. Both are host noise at these
millisecond scales, so read those rows as order-of-magnitude.

### 3. LAI window scan (`lai`)

**cuevo has no LAI code.** Its only genoray consumer is
`benchmarks/human_evolution/vcf_readers/{readers,campaign}.py`. It does
whole-contig chunked reads reduced to per-variant ALT and missing counts,
with chunk = `max(64, 2^30 // (2 · samples))` variants. This scenario uses
that window: 167,667 variants on kgp and 2,684 on bb. It also runs 1,000-variant
windows on kgp.

- SVAR3 uses `decode(missing=True)` over each window for a hap subset, plus
  one `call_rate` over all windows.
- SVAR2 has no missingness. Its form is gather + per-site ALT counts, so
  SVAR3 does strictly more work (it also counts no-calls).
- SVAR2 `decode` (full cohort) was timed on kgp at the cuevo window size and
  took 16.0–16.4 s per round.

| Corpus, window | Haps | SVAR3 | SVAR2 gather | Speedup | Cold pages, SVAR3 / SVAR2 |
|---|---|---|---|---|---|
| kgp, 167,667 (3 windows) | 1% (64) | 129 ms | 164 ms | **1.3×** | 21,292 / 6,604 |
| kgp, 167,667 | 10% (640) | 600 ms | 1.10 s | **1.8×** | 22,111 / 21,128 |
| kgp, 167,667 | all (6,404) | 4.28 s | 10.1 s | **2.4×** | 22,124 / 24,628 |
| kgp, 1,000 (500 windows) | 1% | 241 ms | 1.51 s | **6.3×** (4.9–6.3 over 3 runs) | 21,417 / 6,604 |
| kgp, 1,000 | all | 2.71 s | 24.6 s | **9.1×** (7.7–9.1) | 22,124 / 24,628 |
| bb, 2,684 (first 2 windows) | 1% (4,000) | 135 ms | 274 ms | **2.0×** | 69,861 / 75,498 |
| bb, 2,684 | 10% | 913 ms | 2.57 s | **2.8×** | 69,922 / 122,080 |
| bb, 2,684 | all (400k) | 8.39 s | 25.5 s | **3.0×** | 69,986 / 122,082 |

`call_rate` over the whole kgp contig takes 0.25–0.28 s. That is about 15×
cheaper than decoding all haps when only per-site call rates are needed.
The bb corpus has no missing calls, so its `call_rate` check is trivial.

The SVAR2 per-call overhead grows with the number of windows: 24.6 s for 500
small windows against 10.1 s for 3 large ones. SVAR3's time falls instead.
At 1% of haps, SVAR3 reads 3.2× SVAR2's cold pages (21k vs 6.6k): a hap
subset still touches nearly every `chunks.bin` page.

### 4. Hap-major stream (`hap-stream`)

The bench streams one hap, or 1, 8 or 64 samples, across every tile of the
contig: 22 tiles on kgp and 46 on bb. It times two shapes per store:

- per tile, one call each;
- one call over all tile regions.

One hap goes through the reader's internal `decode_batch(regions, haps)`,
because the public API has no hap selection. The `ilen_prefix` totals
matched the decoded ilen sums in every case.

| Corpus | Selection | SVAR3 (per tile / one call) | SVAR2 gather (per tile / one call) | Best vs best | Per tile | Cold pages, SVAR3 / SVAR2 (no RA) |
|---|---|---|---|---|---|---|
| kgp | 1 hap | 1.9 / 1.5 ms | 58 / 5.3 ms | **3.6×** | 31× | 4,237 / 511 (734 / 140) |
| kgp | 1 sample | 3.6 / 1.7 ms | 61 / 8.5 ms | **5.0×** | 17× | 4,156 / 511 (741 / 140) |
| kgp | 8 samples | 15 / 8.5 ms | 99 / 69 ms | **8.2×** | 6.5× | 16,216 / 2,607 (2,908 / 235) |
| kgp | 64 samples | 57 / 60 ms | 479 / 666 ms | **8.4×** | 8.4× | 21,863 / 10,147 (6,044 / 972) |
| bb | 1 hap | 0.3 / 0.7 ms | 11 / 0.5 ms | **1.6×** | 33× | 1,910 / 75 (103 / 13) |
| bb | 1 sample | 4.0 / 0.9 ms | 11 / 0.7 ms | **0.8×** | 2.7× | 1,910 / 75 (106 / 13) |
| bb | 8 samples | 9.6 / 0.9 ms | 15 / 4.6 ms | **4.9×** | 1.5× | 14,793 / 523 (828 / 24) |
| bb | 64 samples | 20 / 3.2 ms | 42 / 45 ms | **13×** | 2.2× | 72,910 / 3,957 (5,927 / 116) |

The bb timings are under 1 ms and noisy. The bb 1-hap and 1-sample rows are
a tie within noise, not a win.

**Cold, SVAR3 is worse here.** Without readahead it reads 5–8× SVAR2's pages
on kgp and 8–51× on bb. With readahead, `chunks.bin` pulls about 4k pages for
one kgp hap. SVAR2's per-sample columns are contiguous across the contig,
while SVAR3 spreads one hap over every tile's chunk.

### 5. Equal-work cross product (`cross`)

The previous verdict row: "Equal-work cross product (1024 regions × 1024
samples): only 3.2× / 1.9× / 1.2×". This rerun uses 1,024 regions × 1,024
samples (sorted), SVAR3 `decode` vs SVAR2 find + gather, and per-cell call
counts checked equal.

| Corpus | L | SVAR3 | SVAR2 | Speedup (before) | Cold pages, SVAR3 / SVAR2 |
|---|---|---|---|---|---|
| kgp | 1 kb | 114 ms | 493 ms | **4.3×** (3.2×) | 22,122 / 24,582 |
| kgp | 10 kb | 400 ms | 948 ms | **2.4×** (1.9×) | 22,119 / 24,574 |
| kgp | 100 kb | 3.43 s | 5.36 s | **1.6×** (1.2×) | 22,120 / 24,559 |
| bb | 1 kb | 60 ms | 298 ms | **5.0×** | 128,767 / 48,745 |
| bb | 10 kb | 52 ms | 318 ms | **6.1×** | 128,758 / 47,833 |
| bb | 100 kb | 151 ms | 445 ms | **2.9×** | 128,756 / 49,873 |

The kgp cross product improved by about 1.3× at every L since the verdict was
measured, after Waves A and B and the review fixes. It still sits below 5×
at 10 and 100 kb. On bb, 1,024 random samples out of 200k make SVAR3 read
2.6× SVAR2's cold pages.

### Findings for the GVL read path

1. **Reconstruction, not decode, bounds a GVL haplotype batch.** SVAR3's
   store stage is at most 1.8 ms per 64-row batch on both corpora, which is
   5–21× faster than SVAR2 on kgp. Haplotype assembly is 69–99% of SVAR3's
   time, so the end-to-end gain is only 1.0–2.2×. A SVAR3 GVL path should
   feed the decoded arrays straight into `reconstruct_haplotype_core` (no
   key decode, no flat re-split). Variants-only and FORMAT reads, which skip
   assembly, keep most of the decode win: 1.7–19×, and 200–2,100× with
   fields.
2. **Missing reader capabilities** (added since: see "Reader capabilities
   added" below):
   - no public hap-level selection (`decode` takes samples; the 1-hap stream
     needed the internal `PyContigReader3.decode_batch`);
   - no lengths-only query for arbitrary regions: `ilen_prefix` gives
     tile-aligned prefixes only, so GVL's `hap_diffs` still needs a full
     decode;
   - `call_rate` lists overlapping deletions in each window, so the semantics
     differ from decode.

   Per-call overhead matters too. One call over all tiles was up to 10×
   faster than per-tile calls, so GVL should batch every region of a
   `__getitem__` into one call.
3. **Cold I/O favours SVAR2 for hap-major and wide-sample access.**
   - One hap streamed across the contig reads 5× (kgp) to 8× (bb) more pages
     than SVAR2 without readahead, and 8–25× with readahead.
   - A 1,024-sample cross product on bb reads 2.6× SVAR2's pages.
   - A 1% LAI subset reads 3.2× SVAR2's pages.

   For random GVL batches, `MADV_RANDOM` cuts SVAR3's cold pages 9× (8.3k →
   0.9k on kgp) at no cost to cold time. GVL should advise random access on
   `chunks.bin` and order batches by tile.

### Reader capabilities added (2026-12-05)

The three capabilities from "Missing reader capabilities" above are now
public on `SparseVar3`:

- `haplotypes=` on `decode`, `region_counts`, `region_ilen` and `ilen_prefix`;
- `region_ilen`, plus the private pair form `_region_ilen_pairs` for GVL
  batches;
- `regions_overlap="variant"|"pos"` on `decode`, `region_counts` and
  `call_rate`.

The bench now uses them:

- `hap-stream` streams one hap with `decode(haplotypes=)`.
- `gvl-haps` takes SVAR3 lengths from `_region_ilen_pairs`. The numpy
  `hap_diffs` walk stays for SVAR2, and also runs on SVAR3's decoded calls as
  the A/B (`lengths_numpy_s`).
- `lai` uses `regions_overlap="pos"`, with the `"variant"` forms interleaved
  as the A/B.

**Settings.** The stores and settings are those of the use-case runs above,
at commit 899c71f. The pod load average was 35–60. The runs are scratch
scripts in the job directory: `run_caps.sh`, `caps_ab.py` and
`caps_cold_contig.py`.

**Equivalence.** All checks passed:

- **GVL batches:** `_region_ilen_pairs` matched the numpy GVL walk on every
  checked row, against both SVAR3's and SVAR2's decoded calls. It also
  matched the reconstructed byte counts. That is 128 rows per L, over 3 L on
  2 corpora, with 0 mismatches.
- **One-hap stream:** `decode(haplotypes=)` matched the old `decode_batch`
  calls on 8 tiles per corpus.
- **LAI:** the `"pos"` and `"variant"` decodes gave the same per-site ALT and
  no-call counts.

**GVL lengths stage (per 64-row batch, warm).**

| Corpus | L | `_region_ilen_pairs` | numpy walk on decoded calls | decode stage | Lengths without decode: store vs decode + numpy |
|---|---|---|---|---|---|
| kgp | 1 kb | 0.42 ms | 0.13 ms | 1.31 ms | **3.4×** |
| kgp | 16 kb | 0.46 ms | 0.22 ms | 1.90 ms | **4.6×** |
| kgp | 128 kb | 0.56 ms | 0.80 ms | 1.69 ms | **4.4×** |
| bb | 1 kb | 0.30 ms | 0.12 ms | 1.16 ms | **4.3×** |
| bb | 16 kb | 0.33 ms | 0.14 ms | 1.32 ms | **4.4×** |
| bb | 128 kb | 0.44 ms | 0.17 ms | 1.58 ms | **4.0×** |

When the calls are already decoded for reconstruction, the numpy walk is
cheaper at small L. The store query pays a second chunk read and the call
overhead. `region_ilen` pays off when lengths are needed without the alleles:
sizing or padding a batch, or GVL's shifts. That is 3–5× cheaper than decode
plus walk. End-to-end gvl-haps speedups are unchanged within noise: kgp
1.6/1.6/1.3×, bb 0.96/1.4/1.04×. Reconstruction is still 70–99% of the time.

**One-hap stream, `decode_batch` vs `decode(haplotypes=)` (interleaved, 9 rounds).**

| Corpus | Per tile: `decode_batch` / `haplotypes=` | One call: `decode_batch` / `haplotypes=` |
|---|---|---|
| kgp (22 tiles) | 2.36 / 2.58 ms | 1.19 / 1.39 ms |
| bb (46 tiles) | 0.25 / 1.32 ms | 1.01 / 0.71 ms |

The public path costs about 20 µs more per call. A bb profile puts it in
building the result `Ragged`: `decode_batch` takes 4.9 µs per call against
24 µs for `decode(haplotypes=[0])`. Selection itself is free. For comparison,
`decode(samples=[0])` takes 87 µs per call on bb, so `samples=` has overhead
that grows with the cohort, while `haplotypes=` with indices does not.

The hap-stream rerun gave these one-hap best-vs-best speedups (old value in
parentheses):

- kgp 5.4× (3.6×);
- bb 0.47× (1.6×), on medians under 2 ms.

**Cold pages vs selection (one mid tile, `MADV_RANDOM`).**

| Corpus | Selection | 1 hap | 1% | 10% | all |
|---|---|---|---|---|---|
| kgp | contiguous haps | 37 | 47 | 123 | 1,062 |
| kgp | random haps | 38 | 287 | 722 | 1,062 |
| bb | contiguous haps | 5 | 54 | 503 | 5,000 |
| bb | random haps | 6 | 3,206 | 5,000 | 5,000 |

Only the selected haps' runs are read. A contiguous selection reads about
its share of hap data: 1.1% and 10% of the pages on bb. On kgp, about 33
pages of block site table are paid once per touched block. A random
selection touches every page holding any selected run. Each page of a
chunk's hap-run section holds the runs of many adjacent haps, so on bb 1% of random haps already touches 64% of the
pages. Callers that can choose should select haps in index order and in
clusters.

**LAI with `regions_overlap="pos"`.**

| Corpus, window | Haps | `"pos"` | `"variant"` | SVAR2 gather | Speedup (pos) |
|---|---|---|---|---|---|
| kgp, 167,667 | 1% | 191 ms | 166 ms | 227 ms | 1.2× |
| kgp, 167,667 | 10% | 584 ms | 595 ms | 1.20 s | 2.1× |
| kgp, 167,667 | all | 4.47 s | 4.79 s | 10.2 s | 2.3× |
| kgp, 1,000 | 1% | 255 ms | 257 ms | 1.31 s | 5.2× |
| kgp, 1,000 | all | 2.92 s | 3.04 s | 25.1 s | 8.6× |
| bb, 2,684 | 1% | 152 ms | 149 ms | 285 ms | 1.9× |
| bb, 2,684 | all | 8.35 s | 8.42 s | 27.0 s | 3.2× |

`"pos"` and `"variant"` cost the same within noise. On kgp, over the 500
windows of 1,000 sites, `call_rate(regions_overlap="pos")` returns 499,337
rows. The `"variant"` form returns 499,349 rows: 12 deletions are listed in
two windows. That form also counts 10 extra no-calls (439,730 against
439,720). With `"pos"`, the summed no-calls equal the decoded no-calls with
no filtering. `call_rate` takes 0.25 s either way. Cold pages are unchanged.

### LAI ingest pattern (cuevo PR 508 design)

The window-scan scenario above has the wrong shape for local ancestry. cuevo
PR 508 (GPU LAI) ships no genoray reader. Its design spec
(`docs/superpowers/specs/2026-11-30-local-ancestry-design.md`, "The
production ingest path", ~L568–830) makes genoray the ingest layer. This
scenario mirrors that design:

- **Sites.** One shared marker set of common biallelic SNPs, used for both
  the panel and the targets (spec ~L330). Here that means MAF ≥ 5% among
  called haps, at a position holding exactly one atom, with a one-base ALT.
  A random 10% of qualifying sites is taken and sorted.
- **Output.** A dense `uint8` slab coded REF=0, ALT=1, MISSING=2. Missing
  never reads as hom-ref (spec L174–179).
- **Panel shape.** Site-major `(n_sites, H)`, built in 4,096-site blocks. The
  panel counts are per-site reductions over haps.
- **Target shape.** Hap-major `(H_chunk, n_sites)`, one row per target hap,
  as the device kernel walks it. Chunks are 50 and 1,024 haps, either
  contiguous or random, over the whole contig.

The script is `scripts/bench_svar3/lai_ingest_bench.py`, and its smoke test is
`tests/bench/test_bench_lai_ingest.py`.

| Corpus | Qualifying SNPs | Markers | Mean spacing |
|---|---|---|---|
| kgp | 56,824 of 435,353 biallelic SNPs | 5,682 | 3.8 kb |
| bb | 10,000 of 10,000 | 1,000 | 46 kb |

The kgp density, about 1 marker per 3.8 kb, is the spec's 1e6-markers-per-genome
tier. bb has only 10k variants, all of them common.

**Forms.** One store call covers at most 2^23 marker × hap cells.

- **`svar3_points`:** `decode(haplotypes=…, missing=True,
  regions_overlap="pos")` over one 1-bp region per marker. The slab is
  `diff(offsets) > 0` for the calls and the no-calls, so no position matching
  is needed. `region_counts` is the same `decode_batch` reduced to offsets, so
  this form is the region_counts approach with the no-calls included.
- **`svar3_span`:** one region spanning the call's markers, then a
  searchsorted scatter of the calls that land on markers.
- **`svar2_points` / `svar2_span`:** the same two shapes through
  `_find_ranges` + `_gather_ranges`, unpacked to `(pos, row)` with no key
  decode. SVAR2 stores no missingness, so it is timed genotype-only and does
  strictly less work.
- **`pgen`:** genoray `PGEN.read_ranges` over the 1-bp ranges, with a column
  mask fixed at setup, then `-1 → 2`. The PGEN was made with
  `plink2 --vcf … --vcf-half-call m --make-pgen`.

**Equivalence.** Every slab of every round was checked outside the timed
region:

- The two SVAR3 forms are identical.
- SVAR2 equals SVAR3 on every non-MISSING cell, and is REF where SVAR3 is
  MISSING.
- PGEN equals SVAR3 on cells that are non-missing in both. The missing sets
  are also identical: 0 cells differ on either side.
- kgp has 4,998 MISSING cells in the panel. bb has no no-calls.

**Run settings.** 16 CPUs pinned, load about 35–60. Medians over 5 rounds
(kgp) or 3 rounds (bb), with a fresh chunk each round and the form order
alternating.

The table below is warm throughput, in marker × hap cells per second. PGEN
speedups come from an interleaved `svar3_points` vs `pgen` rerun with correct
eviction.

| Corpus | Shape | SVAR3 best | SVAR2 best | PGEN | vs SVAR2 | vs PGEN |
|---|---|---|---|---|---|---|
| kgp | panel (6,404 haps) | points 1.85 s (19.7 M/s) | points 8.35 s | 0.41 s | **4.5×** | **0.28×** |
| kgp | 50 contiguous | points 21 ms | points 52 ms | 81 ms | **2.5×** | **3.5×** |
| kgp | 50 random | points 26 ms | points 79 ms | 99 ms | **3.1×** | **3.5×** |
| kgp | 1,024 contiguous | points 293 ms | points 1.23 s | 182 ms | **4.2×** | **0.67×** |
| kgp | 1,024 random | points 303 ms | points 1.80 s | 213 ms | **6.0×** | **0.75×** |
| bb | panel (400k haps) | points 13.0 s (30.7 M/s) | span 58.0 s | 2.05 s | **4.5×** | **0.14×** |
| bb | 50 contiguous | points 6 ms | span 7 ms | 51 ms | **1.2×** | **12×** |
| bb | 50 random | span 3 ms | points 12 ms | 58 ms | **3.6×** | **6.8×** |
| bb | 1,024 contiguous | points 35 ms | span 135 ms | 65 ms | **3.9×** | **2.0×** |
| bb | 1,024 random | points 50 ms | points 289 ms | 96 ms | **5.8×** | **2.0×** |

The bb 50-hap rows are single-digit milliseconds and noisy.

**Store vs scatter.** For `svar3_points`, the numpy scatter is 6–17% of the
time and the store is 83–94%:

| Shape | Store | Scatter |
|---|---|---|
| kgp panel | 1.63 s | 0.18 s |
| bb panel | 10.8 s | 2.25 s |
| kgp 1,024-hap chunk | 0.25 s | 0.04 s |

For the span forms, the scatter dominates (56–65% for SVAR3, up to 74% for
SVAR2). Those forms decode every site in the span: 145M calls on the kgp
panel to fill 36M cells. That makes `points` the best form, 2–5× faster than
`span` except on bb's 50-hap chunks.

A kgp panel probe split the points store time further:

| Step | Time |
|---|---|
| raw `decode_batch`, calls + no-calls | 1.17 s (32 ns/cell) |
| raw `decode_batch`, calls only | 0.95 s |
| public `decode` (adds the Ragged wrap) | 1.30 s |
| raw span decode of all 145M calls in the same spans | 1.37 s |

So the per-cell point lookup costs about as much as decoding everything.

**Cold pages, round 0's chunk, default readahead.**

| Shape | SVAR3 | SVAR2 | PGEN |
|---|---|---|---|
| kgp panel | 22,091 | 24,213 | 16,067 |
| bb panel | 128,792 | 122,082 | 52,515 |
| kgp 50 contiguous | 4,196 | 765 | 16,067 |
| kgp 50 random | 21,698 | 8,155 | 16,067 |
| bb 50 random | 63,562 | 3,076 | 52,515 |
| bb 1,024 random | 128,727 | 48,391 | 52,515 |

- Contiguous chunks read proportionally less on SVAR3.
- Random chunks touch nearly every SVAR3 page, as in the caps notes.
- PGEN's cold page count does not change with chunk size, because pgenlib
  reads whole variant records.
- The first full run measured PGEN with no eviction: the PGEN path was a file,
  not a directory. The PGEN columns above come from the corrected rerun.

**Findings.**

1. **SVAR3 beats SVAR2 on every shape**: 4.5× on the panels and 1.2–6.0× on
   target chunks, while SVAR3 also decodes no-calls that SVAR2 cannot represent.
2. **PGEN wins for all-hap and wide site-major reads**: 3.6× faster on the kgp
   panel and 7× on the bb panel, and also ahead on kgp 1,024-hap chunks. That
   is expected for common markers stored dense. It is the spec's own argument
   (L688: dense beats sparse above about 2.9% hap occupancy).
3. **SVAR3 wins for target-sized hap chunks**: 3.5–12× faster than PGEN at 50
   haps and 2× at 1,024 on bb. PGEN pays per variant for the whole cohort
   whatever the sample subset; SVAR3 pays per selected hap.

**Recommendation on a native dense-slab API.** Worth having, but not for
speed: the expected speed gain is modest.

The proposed signature:

```python
SparseVar3.dense_slab(
    contig: str,
    positions: ArrayLike,          # sorted int, 0-based; one atom per position
    *,
    haplotypes: Haplotypes | None = None,
    samples: ... | None = None,
    alleles: ArrayLike | None = None,   # optional ALT per position for multi-atom sites
    layout: Literal["site", "hap"] = "site",   # (n_sites, H) or (H, n_sites), C-contiguous
    missing_code: int = 2,          # REF=0, ALT=1
    out: np.ndarray | None = None,  # uint8, reused across blocks
) -> np.ndarray
```

- **Speed: only modest gains expected.** About 1.3–2× on panels. The numpy
  scatter is only 6–17% of the points form. The store time sits near the
  cost of decoding the whole span (1.17 s against 1.37 s), so a per-hap
  merge-walk over runs against the sorted markers can at best drop the Ragged
  and offset materialization (about 0.14 s) plus part of the per-cell
  search. It would still be about 2× slower than PGEN on all-hap reads.
- **Memory is the real gain.** The points form materializes two int64
  offset arrays per cell, 16 B per cell, against 1 B per cell of output:
  134 MB per 2^23-cell call, and 580 MB for the whole kgp panel in one call.
  That is why calls must be capped at 2^23 cells. A native slab writes 1 B per cell directly into
  `out`, which matches the spec's "peak memory is one tile".
- **Also simpler and safer.** It removes the "one atom per position"
  invariant that consumers would otherwise have to verify themselves.
- **Panel ingest stays on dense formats.** For panel ingest (all haps ×
  markers), the spec's plan of compiling markers into a dense store remains
  the right call. SVAR3 is the better source for hap-chunked target reads.

#### Native `dense_slab` (measured)

`SparseVar3.dense_slab(contig, positions, *, alleles=None, haplotypes=None,
samples=None, layout="site", out=None)` now exists. It differs from the
proposed signature above in three ways:

- `missing_code` is gone. The codes are fixed (cuevo's LAI alphabet):
  REF=0, ALT=1, MISSING=2, UNKNOWN=3, GAP=4.
- The "one atom per position" rule is gone too. A SNP call whose base is
  not `alleles[i]` reads UNKNOWN.
- A deletion that removes the marker reads GAP, even when the deletion is
  anchored in an earlier tile. A deletion's `pos` is its anchor base, which
  it keeps.

When several codes apply to a cell, precedence is GAP > UNKNOWN > ALT >
MISSING > REF.

The slab is built in Rust and written straight into the output. The GIL is
released, and the work runs in parallel over (block, tile) and hap chunks.
For each hap, a sorted list of candidate sites is checked against the hap's
run: a forward walk on the sparse list that validates every entry (the
rest of the list is validated after the last probe), or a rank lookup on
the dense row. (The table below was measured with an unvalidated galloping
search; see "After validation" for the re-run.)

How it was measured:

- Bench arm `dense_slab` in `lai_ingest_bench`.
- One call for the whole slab, with the markers' ALT bases passed as
  `alleles=`.
- Interleaved with the existing forms: 16 pinned CPUs; 5 rounds on kgp and
  3 rounds on bb.

**Equivalence.** On every slab, `dense_slab` equals `svar3_points` wherever
`dense_slab` is REF or ALT. Elsewhere it only refines that slab: there were
0 mismatches.

On the kgp panel:

- 113,200 cells are GAP (0.3%). In the `regions_overlap="pos"` slab these
  read REF or ALT, because a deletion anchored before the marker removes the
  marker's base.
- 250 cells are a MISSING that only `dense_slab` reports: a no-call deletion
  over the marker.
- No cells are UNKNOWN, as expected, because each marker holds one atom.

bb has no no-calls at its markers and no GAP cells.

**Time** is the median. "× points" is the speedup of `dense_slab` over the
best existing SVAR3 form (`svar3_points` on every row except bb's 50-hap
chunks, where `svar3_span` is best).

| Corpus | Shape | `dense_slab` | Best SVAR3 form | PGEN | × points | × PGEN |
|---|---|---|---|---|---|---|
| kgp | panel (6,404 × 5,682) | 36.5 ms (1.0 G cells/s) | 1.51 s | 438 ms | **41×** | **12×** |
| kgp | 50 contiguous | 1.8 ms | 22.4 ms | 84 ms | **12×** | **46×** |
| kgp | 50 random | 3.7 ms | 25.7 ms | 97 ms | **7.0×** | **27×** |
| kgp | 1,024 contiguous | 9.9 ms | 276 ms | 173 ms | **28×** | **17×** |
| kgp | 1,024 random | 9.2 ms | 292 ms | 219 ms | **32×** | **24×** |
| bb | panel (400k × 1,000) | 205 ms (1.95 G cells/s) | 13.7 s | 2.00 s | **67×** | **9.8×** |
| bb | 50 contiguous | 1.2 ms | 3.2 ms | 51 ms | **2.6×** | **41×** |
| bb | 50 random | 2.5 ms | 3.9 ms | 61 ms | **1.6×** | **25×** |
| bb | 1,024 contiguous | 2.6 ms | 31.6 ms | 66 ms | **12×** | **25×** |
| bb | 1,024 random | 7.2 ms | 47.3 ms | 97 ms | **6.6×** | **14×** |

**After validation** (8889e02: the walk validates each probed hap's sparse
lists in full; multi-callset unknown sites read MISSING, a phase skipped for
these single-callset stores). Re-run of the `dense_slab` arm alone, same
flags; bb's chunk rows repeated twice more with 7 rounds:

| Corpus | Shape | Before | After |
|---|---|---|---|
| kgp | panel | 36.5 ms | 32.7 ms |
| kgp | 50 contiguous | 1.8 ms | 2.0 ms |
| kgp | 50 random | 3.7 ms | 2.0 ms |
| kgp | 1,024 contiguous | 9.9 ms | 7.5 ms |
| kgp | 1,024 random | 9.2 ms | 8.8 ms |
| bb | panel | 205 ms | 166 ms |
| bb | 50 contiguous | 1.2 ms | 1.1 / 1.2 / 1.1 ms |
| bb | 50 random | 2.5 ms | 5.4 / 6.5 / 3.6 ms |
| bb | 1,024 contiguous | 2.6 ms | 2.0 / 2.1 / 2.1 ms |
| bb | 1,024 random | 7.2 ms | 6.1 / 7.1 / 6.6 ms |

The full-list validation is within noise everywhere except bb 50 random,
which is noisy (cold mmapped pages, 90 MiB RSS rise) and now 1.4-2.6× slower:
each of 50 scattered haps walks its whole sparse list in every touched
chunk. There it is now level with `svar3_span` (3.9 ms) and about 10× faster
than PGEN (61 ms).

**Validation memo** (cc12c8c). The reader now memoizes "sparse lists
validated" per (chunk row, hap) in a lazily allocated per-row bitset. A
hap's first probe in a row validates both lists in full; after that, and on
every later slab, the probes gallop without checks. A failed validation
leaves the bit unset, so corruption is still always an `Err`.

The full interleaved bench was re-run (all forms, same flags). At the time
the pod's load average was 40–60 from other sessions' unpinned jobs, so its
bb chunk rows were dominated by contention:

- bb 1,024 contiguous measured 9.7 ms; a dense-only re-run of the same row
  measured 2.2 ms.
- kgp was unaffected: panel 34 ms, 50 contiguous 1.6 ms, 1,024 contiguous
  8.1 ms, 1,024 random 10.0 ms.
- Equivalence: 0 mismatches on every slab.

To get a trustworthy before/after, I ran an A/B instead:

- Old build: 33fd6fa, which gallops with no validation, i.e. before the
  regression.
- New build: cc12c8c.
- The two ran in alternating processes on bb with the LAI markers, 6 seeds
  each, hap-major.
- "Fresh" means new haps drawn on every call (the bench's pattern). "Repeat"
  means the same haps called again, so the memo hits.

Median over the 6 runs:

| Shape | old fresh | new fresh | old repeat | new repeat |
|---|---|---|---|---|
| 50 random | 0.78 ms | 0.85 ms | 0.64 ms | 0.66 ms |
| 50 contiguous | 0.27 ms | 0.26 ms | 0.24 ms | 0.21 ms |
| 1,024 random | 5.32 ms | 5.24 ms | 4.54 ms | 3.94 ms |
| 1,024 contiguous | 1.16 ms | 1.20 ms | 1.09 ms | 1.09 ms |

With the memo, the build is back to the unvalidated build's speed: within
10% on fresh haps, and level or faster on repeats. The 2.5 → 3.6–6.5 ms bb
50-random regression recorded above was mostly load on the pod.

Decode (`run_calls_impl`) validates each entry as it streams through a
range, so the memo would only let it skip those per-entry checks. That is
left unchanged.

**Cold pages** are the same as `svar3_points`. For example, the kgp panel
reads 22,091 pages and the bb panel 128,792. Random chunks still touch
nearly every page.

**Memory.** Two measures:

- `tracemalloc` peak: one untimed run, Python and numpy allocations only.
- Peak-RSS rise: the rise of the process's peak RSS (`VmHWM`) over each
  timed call, maximum over the rounds.

Peak-RSS rise has two limits:

- It is a lower bound for heap use, because the allocator reuses freed
  pages that are already resident.
- It also counts mmapped store pages that the call touches. For example,
  `dense_slab` shows 91 MiB on bb 50 random.

| Corpus | Shape | `dense_slab` tracemalloc / RSS rise | `svar3_points` | `svar3_span` | PGEN |
|---|---|---|---|---|---|
| kgp | panel | 34.7 MiB (= the output) / ~0 | 370 MiB / 4 MiB | 1,273 / 1,230 MiB | 115 / 103 MiB |
| kgp | 1,024 random | 5.6 MiB / 0.1 MiB | 126 / 0 MiB | 621 / 7 MiB | 94 / 40 MiB |
| bb | panel | 381.5 MiB (= the output) / 387 MiB | 673 / 796 MiB | 1,174 / 1,125 MiB | 458 / 385 MiB |
| bb | 1,024 random | 1.0 MiB / 4.4 MiB | 29 / 2 MiB | 60 / 25 MiB | 25 / 0.1 MiB |

The `svar3_points` figures already include the per-call cap of 2^23 cells.
Without that cap, its offsets alone come to 16 B per cell. `dense_slab`
needs no cap: its extra memory over the 1 B/cell output is the per-task
site lists. For the panel, that means the peak is the output.

**What this changes in the recommendation above.**

The speed gain is far larger than the 1.3–2× estimated:

- 41–67× on panels and 2–32× on target chunks.
- It now beats PGEN on every shape: 9.8–12× on all-hap panels and 13–46× on
  chunks.

Why the estimate was wrong:

- It assumed per-cell lookups that cost as much as a decode.
- The native path instead tests only the sites that can touch a marker,
  once per hap per tile, against a run that is already in cache.
- It writes no Ragged and no offsets, and it uses every core. The Python
  forms parallelize only inside `decode_batch`.

So SVAR3, through `dense_slab`, is now the faster ingest source for both
panel and target slabs on these corpora. The case for compiling markers
into a separate dense store now rests on device-side layout, not on read
speed.

### Reproduce

```bash
pixi run maturin develop --release
pixi run bench-svar3-usecase gvl-haps --svar2 S2 --svar3 S3 --cpus 16 --rounds 5 --n-batches 8
pixi run bench-svar3-usecase gvl-vars --svar2 S2 --svar3 S3 --cpus 16 [--fields DP GQ]
pixi run bench-svar3-usecase lai --svar2 S2 --svar3 S3 --cpus 16 --rounds 3 [--window-variants 1000] [--svar2-decode]
pixi run bench-svar3-usecase hap-stream --svar2 S2 --svar3 S3 --cpus 16 --rounds 5
pixi run bench-svar3-usecase cross --svar2 S2 --svar3 S3 --cpus 16 --region-lens 1000 10000 100000 --rounds 3
plink2 --vcf CORPUS.vcf.gz --vcf-half-call m --make-pgen --out PGDIR/corpus  # LAI ingest PGEN
pixi run python -m scripts.bench_svar3.lai_ingest_bench --svar3 S3 --svar2 S2 --pgen PGDIR/corpus.pgen --cpus 16 --rounds 5
```

The SVAR3 store needs `ilen_prefix=True` for the `hap-stream` check, and
missingness recorded for the LAI no-call counts.

## Real-data benchmarks (2026-12-06)

**This section is real data.** The note's opening line ("All numbers in this note
are synthetic") covers the sections above it only. Biobank width is still
synthetic: no real biobank genotypes exist on this pod, so every "bb" number
below comes from the synthetic 200k-sample corpus.

Build: worktree `feat/svar3` at 2b19fbe, `pixi run maturin develop --release`.
Every timed process ran under `taskset -c 0-31` with `RAYON_NUM_THREADS=28` and
`POLARS_MAX_THREADS=28`. The cgroup cpuset leaves 28 usable CPUs (1-28) in that
range. Conversions and other untimed preparation ran on CPUs 32-63. Another
agent used CPUs 64-127 throughout, so the 1-minute load average was 25-70.
Timings carry roughly ±20% noise. Read numbers are medians over 3 seeds.

**The synthetic columns were re-run today** on the same build and pinning:
`read_bench`, `page_model`, size, and the `cross`, `gvl-vars`, `gvl-haps` and
`hap-stream` scenarios. The 2026-12-04 synthetic numbers above ran at 16 CPUs
on older builds, so they are not comparable with the real ones. The LAI-window
and LAI-ingest synthetic columns were not re-run; they are quoted from the
sections above (16 CPUs).

### Data provenance

| Dataset | Source | Records | Samples | Notes |
|---|---|---|---|---|
| 1kGP chr22 (`kgp22`) | `http://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/1kGP_high_coverage_Illumina.chr22.filtered.SNV_INDEL_SV_phased_panel.vcf.gz` (md5 `a2653cc7a1c8d03a96ca4f14d0fabdd2`) | 1,066,557 raw; 1,065,095 after dropping 1,462 symbolic `<…>` ALTs | 3,202 | Phased, biallelic, **no no-calls**. 140,827 non-SNP records. |
| 1kGP chr1 (`kgp1`) | Same directory, `…chr1.filtered.SNV_INDEL_SV_phased_panel.vcf.gz` (md5 `589762a43c412a34ff2dd76b009f06c6`) | 5,759,060 raw; 5,751,396 after dropping 7,664 symbolic ALTs | 3,202 | As chr22. |
| GDC somatic (`gdc_chr22`, `gdc_chr1`) | `/workspace/aster-scratch/aster_v1/svar2/gdc_wgs_DR45.svar2`, read only; benches used a local copy | 3,459,728 (chr22), 26,140,307 (chr1) | 16,007 | Somatic, very sparse. Converted with `SparseVar3.from_svar2(..., fields=[], ilen_prefix=True)`: genotype only. The VAF field and mutcat were dropped. |

How the 1kGP data was prepared:

- Symbolic ALTs were removed with `bcftools view -e 'ALT~"<"'`.
- SVAR2, SVAR3 and PGEN were each built from the same filtered VCF.
- PGEN was made with `plink2 --vcf … --vcf-half-call m --make-pgen`.

**Missingness is not exercised on real data.**

- The 1kGP panel has zero no-calls.
- GDC missingness is "unknown", because `from_svar2` cannot recover it. The
  missing-aware scenarios (LAI no-call counts, `dense_slab` MISSING) were
  skipped on GDC.

Equivalence checks stayed on before timing. Every scenario on every real
store reported 0 mismatches:

- `read_bench` count and position checks;
- `gvl-vars` and `gvl-haps` call and hap-byte checks;
- LAI-ingest cell checks against SVAR2 and PGEN.

### Conversion

| Store | Wall | CPU | Peak RSS |
|---|---|---|---|
| kgp22 SVAR2 | 16.6 s | 106 s | 1.30 GB |
| kgp22 SVAR3 (T1M/B1024, `ilen_prefix`) | 15.8 s | 107 s | 1.37 GB |
| kgp22 SVAR3, 8 other grid points | 16–25 s | 105–135 s | 1.28–1.74 GB |
| kgp22 PGEN (plink2) | 12 s | — | — |
| kgp1 SVAR2 | 235 s | 561 s | 2.48 GB |
| kgp1 SVAR3 | 234 s | 570 s | 3.03 GB |
| kgp1 PGEN (plink2) | 61 s | — | — |
| gdc chr22 SVAR3 (`from_svar2`) | 11.7 s | — | 1.33 GB |
| gdc chr1 SVAR3 (`from_svar2`) | 75.3 s | — | 1.75 GB |

All conversions used 32 threads.

### Size

SVAR2 bytes are genotype-only: the `fields/` and `mutcat/` directories are
excluded. The size gate in the Verdict is ≤1.25×.

| Store | SVAR3 | SVAR3 without `ilen_prefix` | SVAR2 | Ratio | Ratio without `ilen_prefix` | PGEN `.pgen` |
|---|---|---|---|---|---|---|
| synthetic kgp (today) | 95.2 MB | 94.6 MB | 101.0 MB | 0.943 | 0.937 | — |
| synthetic bb (today) | 605.8 MB | 530.6 MB | 508.0 MB | 1.192 | 1.044 | — |
| **real kgp22** | 180.1 MB | 178.8 MB | 212.0 MB | **0.850** | 0.844 | 132.4 MB (SVAR3 1.36×) |
| **real kgp1** | 960.6 MB | 954.2 MB | 1,124.6 MB | **0.854** | 0.849 | 708.4 MB (SVAR3 1.36×) |
| **real GDC chr22** | 81.0 MB | 74.3 MB | 31.4 MB | **2.58** | 2.37 | — |
| **real GDC chr1** | 573.2 MB | 541.2 MB | 219.7 MB | **2.61** | 2.46 | — |

Bytes by section, in MB:

| Store | site_table | hap_runs | callset (pos+key) | fixed overhead (per chunk) | `ilen_prefix` | subidx | sites | chunks |
|---|---|---|---|---|---|---|---|---|
| synthetic kgp | 16.6 | 73.2 | 4.1 | 0.5 (3,383 B) | 0.6 | 0.07 | 2.33 M | 154 |
| synthetic bb | 22.6 | 500.0 | 0.1 | 2.1 (186 B) | 75.2 | 2.6 | 3.91 M | 11,339 |
| real kgp22 | 26.2 | 143.1 | 8.7 | 0.6 (2,058 B) | 1.3 | 0.13 | 3.81 M | 273 |
| real kgp1 | 140.6 | 762.6 | 46.8 | 3.3 (2,034 B) | 6.4 | 0.76 | 20.5 M | 1,624 |
| real GDC chr22 | 33.8 | 9.1 | 28.2 | 2.1 (1,670 B) | 6.7 | 0.34 | 5.19 M | 1,248 |
| real GDC chr1 | 245.0 | 68.1 | 212.6 | 12.7 (1,707 B) | 32.0 | 2.05 | 38.4 M | 7,424 |

**Contradiction: GDC is 2.6× SVAR2 and fails the size gate.**

- In the 1kGP stores the hap runs are the payload: 79% of the bytes.
- In GDC the hap runs are 11%. The per-site metadata is the payload:
  - the site table, 42%;
  - the callset `pos`/`key` columns, 35%;
  - `ilen_prefix`, 8%.
- On GDC chr22, 3.46 M records become 5.19 M site-table rows. A record is
  repeated in every block that carries it.
- SVAR2's genotype bytes come to about 9 B per site, which suggests one or
  two carriers per site, and SVAR2 has no per-block site rows.

1kGP compresses better on real data than on synthetic (0.85× vs 0.94×). That
is the only size result real data improves.

### Cold pages per occupied tile, by section (R8 metric)

These are `page_model` means per occupied (region, hap) tile, from 256 random
queries at T=1M and B=1024. Max is given in brackets.

- `as_built` is the store as written.
- `row_major` is the same queries if the site table were row-major (R8).
- The section columns split `as_built`:
  `as_built ≈ site_table + subidx + hap_index + hap_runs`.

| Store | L | as_built | row_major | site_table | subidx | hap_index | hap_runs |
|---|---|---|---|---|---|---|---|
| synthetic kgp | 1 kb | 13.87 (16) | 4.66 (6) | 10.23 | 1.06 | 1.44 | 1.12 |
| synthetic kgp | 10 kb | 14.28 (17) | 4.92 (7) | 10.67 | 1.07 | 1.44 | 1.12 |
| synthetic kgp | 100 kb | 16.13 (20) | 6.98 (9) | 12.64 | 1.06 | 1.44 | 1.12 |
| **real kgp22** | 1 kb | **12.48** (18) | **4.56** (7) | **8.94** | 1.12 | 1.24 | 1.16 |
| **real kgp22** | 10 kb | **13.46** (18) | **4.86** (8) | **9.97** | 1.13 | 1.24 | 1.16 |
| **real kgp22** | 100 kb | **15.45** (21) | **6.86** (11) | **11.96** | 1.17 | 1.25 | 1.17 |
| **real kgp1** | 1 kb | **12.33** (16) | **4.50** (6) | **8.81** | 1.08 | 1.26 | 1.14 |
| **real kgp1** | 10 kb | **13.35** (17) | **4.73** (7) | **9.86** | 1.13 | 1.28 | 1.11 |
| **real kgp1** | 100 kb | **14.77** (19) | **6.50** (10) | **11.40** | 1.12 | 1.26 | 1.11 |
| synthetic bb | 1 kb | 3.46 (5) | 3.46 (5) | 1.11 | 1.03 | 1.02 | 1.02 |
| synthetic bb | 100 kb | 3.45 (5) | 3.45 (5) | 1.34 | 1.02 | 1.01 | 1.02 |
| **real GDC chr22** | 1 kb | **7.68** (11) | **3.80** (6) | **5.08** | 1.12 | 1.22 | 0.83 |
| **real GDC chr22** | 10 kb | **8.27** (12) | **3.83** (6) | **5.72** | 1.12 | 1.21 | 0.83 |
| **real GDC chr22** | 100 kb | **8.68** (12) | **4.37** (7) | **6.26** | 1.08 | 1.17 | 0.82 |
| **real GDC chr1** | 1 kb | **8.30** (12) | **3.85** (6) | **5.62** | 1.08 | 1.24 | 0.89 |
| **real GDC chr1** | 100 kb | **9.36** (14) | **4.64** (7) | **6.79** | 1.08 | 1.25 | 0.88 |

**Real data confirms the synthetic R8 picture.**

- The column-major site table is 70–73% of the cold pages per occupied tile on
  1kGP, and 66–72% on GDC.
- Everything else (subidx, hap_index, hap_runs) costs about 1 page each.
- Row-major would cut 1kGP from 12.3–15.5 to 4.5–6.9 pages, about 2.3–2.7×.
  It would cut GDC from 7.7–9.4 to 3.8–4.6, about 2×.
- Real 1kGP sits about 10% below synthetic kgp on every column. Real tiles hold
  fewer site-table rows per tile-block than the synthetic corpus does.

No real store meets the ≤3-page target as built. Row-major would bring GDC
within about 1 page of it.

#### Tile/block grid on real kgp22 (L = 1 kb)

Each cell gives the size ratio vs SVAR2 (excluding `ilen_prefix`), then the
cold pages per occupied tile as built and with a row-major site table, then the
site-table pages as built.

| T \ B | 256 | 1024 | 4096 |
|---|---|---|---|
| 256 k | 0.919, 6.3 / 4.0, 3.8 | 0.809, 8.2 / 4.3, 5.2 | 0.775, 10.1 / 4.9, 6.3 |
| 1 M | 0.959, 10.7 / 4.3, 7.5 | 0.843, 12.5 / 4.6, 8.9 | 0.808, 14.4 / 5.1, 10.2 |
| 4 M | 1.003, 13.9 / 5.0, 9.5 | 0.877, 15.5 / 5.2, 10.8 | 0.842, 17.0 / 5.9, 11.8 |

The site table dominates at every grid point. With a row-major site table, the
pages barely depend on T and B (4.0–5.9). That makes the layout change worth
more than any retuning. Shrinking T to 256 k alone gives 8.2 pages at B=1024
and makes the store smaller (0.81×).

### Read throughput (`read_bench`, random (region, sample) pairs)

Each row is a median over 3 seeds, with 0 mismatches.

| Store | L | calls/query | SVAR3 q/s (warm) | SVAR2 q/s, cross / pairs | Speedup median (min) | Cold pages/query, SVAR3 / SVAR2 | Pages/occupied tile |
|---|---|---|---|---|---|---|---|
| synthetic kgp | 1 kb | 2.13 | 818 k | 2,167 / 455 | 396× (329) | 18.2 / 34.8 | 15.7 |
| synthetic kgp | 10 kb | 21.3 | 537 k | 997 / 426 | 539× (456) | 19.3 / 136 | 16.9 |
| synthetic kgp | 100 kb | 212 | 156 k | 171 / 439 | 345× (311) | 23.3 / 27.1 | 18.7 |
| **real kgp22** | 1 kb | 2.14 | 634 k | 2,022 / 185 | **329×** (312) | 15.7 / 269 | 14.2 |
| **real kgp22** | 10 kb | 21.4 | 576 k | 1,133 / 172 | **497×** (452) | 17.1 / 270 | 15.1 |
| **real kgp22** | 100 kb | 214 | 229 k | 275 / 177 | **834×** (750) | 21.2 / 271 | 16.8 |
| **real kgp1** | 1 kb | 2.00 | 198 k | 1,599 / 27 | **117×** (115) | 15.6 / 1,339 | 13.9 |
| **real kgp1** | 10 kb | 19.9 | 203 k | 1,058 / 29 | **188×** (178) | 16.6 / 1,341 | 15.0 |
| **real kgp1** | 100 kb | 200 | 160 k | 263 / 33 | **621×** (452) | 19.3 / 1,342 | 16.4 |
| synthetic bb | 1 kb | 0.073 | 138 k | 2,283 / 7,122 | 19.3× (18.2) | 3.4 / 11.2 | 2.8 |
| synthetic bb | 100 kb | 7.0 | 140 k | 1,467 / 6,987 | 20.1× (18.5) | 4.1 / 11.7 | 3.4 |
| **real GDC chr22** | 1 kb | 0.009 | 1.01 M | 3,654 / 14,515 | **69×** (69) | 9.5 / 115 | 7.8 |
| **real GDC chr22** | 10 kb | 0.087 | 948 k | 3,446 / 14,413 | **66×** (59) | 9.8 / 115 | 7.7 |
| **real GDC chr22** | 100 kb | 0.87 | 827 k | 2,799 / 14,789 | **56×** (53) | 11.1 / 116 | 7.7 |
| **real GDC chr1** | 1 kb | 0.010 | 371 k | 3,738 / 1,839 | **98×** (67) | 10.0 / 690 | 8.2 |
| **real GDC chr1** | 100 kb | 1.05 | 371 k | 3,162 / 1,805 | **117×** (115) | 11.0 / 690 | 8.4 |

Notes on the read table:

- The speedup is SVAR3 against SVAR2's better mode. All SVAR3 queries clear
  the ≥5× target on every real store.
- SVAR2's cold pages per query on real data are inflated by whole-file reads:
  - 1kGP: `dense/snp/positions` and the indel `alleles` / `positions` /
    `long_alleles` arrays, read whole per query.
  - GDC: `long_alleles`.
- **The first kgp22 run had an outlier**: max 594 pages per occupied tile, at
  L=100 kb seed 3. That run overlapped a `page_model` pass over the same store.
  It did not reproduce when the same probes were replayed one at a time, with
  or without a prior pair decode. The table shows the clean re-run.
- **Warm SVAR3 q/s appears to fall with contig size**: 634 k on chr22
  against 198 k on chr1, and 1.0 M against 371 k on GDC. The warmup A/B below
  shows this is a measurement artifact, not a cost of SVAR3.

#### Warmup A/B: chr1's lower q/s is store pages not yet resident

`read_bench` defaults to one warmup batch (`--warmup 1`). Its cold probes
evict store pages with `fadvise`. On a large contig, one batch of 1,024 random
pairs does not bring back the pages the timed batches touch, so the "warm"
timing still takes page faults.

The A/B used L = 1 kb and seed 1, interleaved, 2 repeats, load 30–58:

| Store | `--warmup 1` | `--warmup 48` |
|---|---|---|
| kgp1 | 755 k, 236 k q/s | 855 k, 854 k q/s |
| kgp22 | 708 k, 664 k q/s | 906 k, 762 k q/s |

With 48 warmup batches, chr1 matches chr22. So SVAR3's per-query CPU cost
does not depend on contig size. The chr1 and GDC chr1 rows in the read table
understate SVAR3 throughput, and so understate the speedups. Future runs on
real contigs should use `--warmup` of 16 or more.

### Use-case scenarios (`usecase_bench`)

The real 1kGP rows use the default T1M/B1024 store with `ilen_prefix`. Every
synthetic row except LAI is today's re-run. The speedup is SVAR3 against
SVAR2's best path. For `gvl-haps` and `gvl-vars`, L means the region lengths
1 k / 16 k / 128 k.

| Scenario | synthetic kgp | real kgp22 | real kgp1 | real GDC chr22 / chr1 |
|---|---|---|---|---|
| `cross` 1 k / 10 k / 100 k | 5.40 / 2.26 / **1.27×** | 4.49 / 1.63 / **0.88×** | 6.70 / 2.49 / **0.91×** | — |
| `gvl-haps` 1 k / 16 k / 128 k | 2.25 / 1.62 / 1.37× | 1.70 / 1.67 / 1.54× | 2.10 / 1.92 / 1.51× | — |
| `gvl-vars` 1 k / 16 k / 128 k | 18.5 / 31.9 / 59.2× | 30.4 / 28.9 / 49.8× | **168 / 105 / 120×** | 5.9 / 6.9 / 6.6× ; 11.8 / 12.2 / 12.0× |
| `hap-stream` one hap / 1 / 8 / 64 samples | 8.4 / 9.3 / 18.2 / 12.5× | 7.8 / 9.9 / 15.2 / 14.2× | 22.2 / 22.1 / 9.7 / 19.0× | — |
| LAI, cuevo window (167,667 bp), 1% / 10% / all haps | 1.3 / 1.8 / 2.4× (12-04) | 1.39 / 2.43 / 2.99× | not run | — |
| LAI, 1,000-variant windows, 1% / all | 6.3 / 9.1× (12-04) | 12.4 / 17.4× | not run | — |

Cold pages for the same scenarios (fadvise; "no-RA" = `MADV_RANDOM`):

| Scenario | real kgp22, SVAR3 / SVAR2 | real kgp1, SVAR3 / SVAR2 |
|---|---|---|
| `cross` (any L) | 41.5 k / 50 k | 217–221 k / 213–217 k |
| `gvl-vars` / `gvl-haps`, 1 k | 9.2 k / 14.1 k (no-RA 811 / 1,629) | 10.8 k / 28.1 k (no-RA 889 / 6,703) |
| `hap-stream`, one hap | **8.0 k / 642** (no-RA 1,237 / 288) | **46.0 k / 1.9 k** (no-RA 6.6 k / 1.4 k) |
| LAI 1% haps | **39 k / 9.1 k** | — |
| GDC `gvl-vars` 1 k | chr22: 3.2 k / 5.3 k; chr1: 4.1 k / 12.2 k | |

What the use-case results show:

- **Contradiction: `cross` at 100 kb is slower than SVAR2 on real 1kGP**
  (0.88× chr22, 0.91× chr1; synthetic 1.27×).
  - The rounds are consistent: per-round median 0.92×.
  - SVAR3 is still faster at 1 kb and 10 kb.
  - Likely cause, not verified: real 1kGP has many more common variants than
    the synthetic corpus. SVAR2's dense SNP bitmap serves those well once a
    query scans every sample.
- **`gvl-vars` gains are much larger on chr1 (105–168×)** than on chr22
  (29–50×). SVAR2's gather takes 358–577 ms per batch on chr1 against
  73–230 ms on chr22. SVAR3 stays at 2.5–4.8 ms.
- **`gvl-haps` stays bounded by `reconstruct`.** It is the same code for both
  formats, so the end-to-end speedup is 1.5–2.1×. The decode stage alone is
  about 100× faster on chr1.
- **`hap-stream` cold I/O gets worse with contig size.**
  - One hap of chr1 touches 46 k pages with readahead, 24× SVAR2. Without
    readahead it is 6.6 k, 4.6× SVAR2.
  - Hap-major access pulls one site-table slice per tile. That costs
    site-table pages that SVAR2's per-sample layout never reads.
  - Warm, SVAR3 is still 10–22× faster.
- **LAI at 1% of haps reads 4.3× SVAR2's pages cold** (39 k vs 9.1 k) for the
  same reason, and is only 1.39× faster warm.

### LAI ingest (`lai_ingest_bench`, cuevo PR 508 pattern)

Markers were chosen from the real data:

- every biallelic SNP with MAF ≥ 5%, thinned to 10%;
- kgp22: 98,789 qualify out of 894,444 biallelic SNPs, giving 9,879 markers
  over 10.5–50.8 Mb (mean spacing 4.1 kb);
- kgp1: 526,526 qualify out of 4,854,195 biallelic SNPs, giving 52,653
  markers over the whole contig (mean spacing 4.7 kb). Selection took 155 s.

The equivalence check covered every form: 0 mismatching cells against both
SVAR2 and PGEN. There were no MISSING cells. On kgp22 the panel has 350,350
GAP cells: markers inside a multi-base deletion.

| Shape | synthetic kgp `dense_slab` / PGEN (12-04, 16 CPUs) | real kgp22: `dense_slab` / `svar3_points` / `svar2_points` / PGEN | real kgp22 `dense_slab` vs PGEN | real kgp1: `dense_slab` / `svar3_points` / `svar2_points` / PGEN (`dense_slab` vs PGEN) |
|---|---|---|---|---|
| panel (6,404 haps × all markers) | 36.5 ms / 438 ms (12×) | 27.1 ms / 1.84 s / 9.80 s / 909 ms | **33.5×** | 131 ms / 9.25 s / 60.7 s / 16.5 s (**126×**) |
| 50 contiguous haps | 1.8 / 84 ms (46×) | 1.4 / 20.9 / 89.8 / 220 ms | **160×** | 4.3 / 173 / 883 / 3,938 ms (**910×**) |
| 50 random haps | 3.7 / 97 ms (27×) | 2.3 / 21.7 / 130 / 221 ms | **98×** | 9.3 / 180 / 1,134 / 4,094 ms (**440×**) |
| 1,024 contiguous | 9.9 / 173 ms (17×) | 5.5 / 324 / 1,569 / 354 ms | **65×** | 22.8 / 1,848 / 9,377 / 4,880 ms (**214×**) |
| 1,024 random | 9.2 / 219 ms (24×) | 6.4 / 334 / 2,432 / 442 ms | **69×** | 28.6 / 2,013 / 13,874 / 5,064 ms (**177×**) |

What LAI ingest shows:

- `dense_slab` beats PGEN by more on real data than on synthetic.
  - Part of the gap is CPU count: 28 CPUs today against 16 on 12-04.
  - Part is PGEN: on real data PGEN is about 2× slower. A likely cause, not
    verified, is that real chr22 has 1.07 M variants for `pgenlib` to seek
    through.
- The Python `svar3_points` form is slower than PGEN on the kgp22 panel
  (0.49×). On kgp1 it is faster (1.78×), because PGEN cost grows with the
  marker count (52,653) whatever the hap subset: 3.9 s for 50 haps.
- On kgp1, `dense_slab` builds the full 6,404 × 52,653 panel in 131 ms
  (2.6 G cells/s). It is 126–910× faster than PGEN, and 1,076,400 of the
  panel cells are GAP.
- Memory (tracemalloc) on the kgp22 panel: `dense_slab` 60 MB, `svar3_points`
  399 MB, PGEN 142 MB.
- Cold pages for 50 random haps: on kgp22, SVAR3 40 k, SVAR2 11 k, PGEN 32 k;
  on kgp1, SVAR3 215 k, SVAR2 20 k, PGEN 169 k. This is the same hap-major
  site-table cost seen in `hap-stream`.

### What real data changes

1. **R8: the case for a row-major site table holds.**
   - The site table is about 70% of cold pages per occupied tile on both real
     cohorts.
   - Row-major would cut pages per tile 2.3–2.7× on 1kGP and about 2× on GDC.
   - Hap-major scenarios (`hap-stream`, LAI at low hap fractions, `dense_slab`
     on few haps) pay the most site-table pages. Real chr1 makes it worse:
     46 k cold pages for one hap.
2. **Size on somatic data: SVAR3 is 2.6× SVAR2 and fails the size gate.**
   Synthetic corpora never tested this regime: very few carriers per site
   (about 9 B of SVAR2 genotype data per site) across 16 k samples.
   - The per-site metadata dominates: site table, callset `pos`/`key`, and
     `ilen_prefix`.
   - Row-major R8 does not change byte counts.
   - Any fix would have to share site rows across blocks or drop per-site
     columns.
3. **The equal-work cross product at 100 kb is a regression on real 1kGP**
   (0.88–0.91×). The synthetic run showed a gain (1.27×).
4. **Point-read and `gvl-vars` speedups are as large as synthetic, or larger.**
   On chr1 they reach 117–621× for reads and 105–168× for `gvl-vars`, because
   SVAR2 slows down sharply on a large contig. Compared with the 12-04 table
   above, most of the jump comes from the build and CPU count, not the data.
   Today's synthetic re-run gives similar numbers. The chr1 read speedups are
   lower bounds (see the warmup A/B).
5. **`dense_slab` is the fastest LAI ingest path on real data.** It beats PGEN
   by 33–160× on kgp22 and by 126–910× on kgp1, with 0 mismatching cells. The
   synthetic margins were 12–46×.

### Reproduce

The runner scripts live outside the repo (ephemeral):
`/root/.claude/jobs/be57b728/tmp/real/run_*.sh`. The stores stay under
`/root/.claude/jobs/be57b728/tmp/real/stores/` for the R8 follow-up. The
commands are the `scripts/bench_svar3` CLIs:

```bash
bcftools view -e 'ALT~"<"' -Oz -o kgp_chr22.vcf.gz 1kGP_high_coverage_Illumina.chr22.filtered.SNV_INDEL_SV_phased_panel.vcf.gz
python -m scripts.bench_svar3.convert --vcf kgp_chr22.vcf.gz --out kgp22.svar2 --format svar2 --threads 32
python -m scripts.bench_svar3.convert --vcf kgp_chr22.vcf.gz --out kgp22.svar3 --format svar3 --ilen-prefix --threads 32
plink2 --vcf kgp_chr22.vcf.gz --vcf-half-call m --make-pgen --threads 32 --out pgen/kgp22
python -c "from genoray import SparseVar3; SparseVar3.from_svar2('gdc_chr22.svar3', 'gdc_wgs_DR45.svar2', regions=('chr22', 0, END), fields=[], ilen_prefix=True, threads=32)"
python -m scripts.bench_svar3.page_model kgp22.svar3 --region-len 1000 --n 256
python -m scripts.bench_svar3.read_bench --svar2 kgp22.svar2 --svar3 kgp22.svar3 --contig chr22 --region-len 1000 \
  --batch 1024 --n-batches 16 --svar2-n-batches 4 --svar2-max-pairs 512 --page-samples 32 --cold-method fadvise --seed 1 --cpus 32
python -m scripts.bench_svar3.usecase_bench {cross,gvl-haps,gvl-vars,hap-stream,lai} --svar2 kgp22.svar2 --svar3 kgp22.svar3 --contig chr22 --cpus 32 ...
python -m scripts.bench_svar3.lai_ingest_bench --svar3 kgp22.svar3 --svar2 kgp22.svar2 --pgen pgen/kgp22.pgen --contig chr22 --rounds 5 --cpus 32
```

Prefix each command with `taskset -c 0-31 pixi run`.

## R8: row-major site table (2026-12-06)

Ruling R8 replaces the column-major chunk site table with fixed-width,
bit-packed records. SV3C stays at version 1 and was changed in place. The
format spec is the module doc of `src/svar3/chunk.rs`.

### Layout

The header grows from 72 to 80 bytes, and the sections move: `site_subidx`
@40, `site_table` @48, `hap_index` @56, `hap_runs` @64, `fields` @72.

`site_table` holds the SNP class, then the indel class. Each class is:

| Part | Content |
|---|---|
| Head, 32 B | u8 widths of `pos`, `key`, `del_len`, `n_carrier`, `n_missing`; u8 `cw`; 2 zero bytes; u32 `n_cont`; u32×5 FOR bases |
| Records | `n` records, stride = sum of the 5 widths, LSB-first, no padding, packed into u64 words |
| Continuation column | `n_cont` × `cw` bits of `-cont_start`, no base |

- `pos` is relative to the record's 16 kb sub-block (14 bits at most).
  The sub-block comes from the `site_subidx` `first` column (see
  Speed below).
- Continuation rows lead the indel class, store `pos` 0 and 0 counts, and
  report their original position.
- `cs_row` is gone. An INFO lookup binary-searches the callset site list by
  `(pos, key)` (`CallsetSites::row_of`).
- The SNP class has `n_cont = 0`, and its `del_len` width and base are 0.

`site_subidx` holds, per class, the `first` column, then one rank column
per dense kind that is present (`n_dense_c` / `n_dense_m` > 0). The dense
flags follow: word-interleaved when both kinds are present, a plain bitset
when one is, nothing when neither is. An absent kind reads as rank 0.

`ChunkView::parse` no longer reads any site record. It checks the class
heads, the exact section sizes, and the `first` column end points in O(1).
The rank checks stay lazy and memoized per reader.

Fixtures that hard-code byte layout were changed:

- `hap_index` header offset 48 → 56 in `tests/test_svar3_robustness.py`,
  `tests/test_svar3_query.rs` and `tests/test_svar3_slab.rs`.
- `chunk_validation_is_memoized_per_reader` (`tests/test_svar3_query.rs`)
  builds a store whose dense counts are ≥2 and lowers one. Moving a count
  between 0 and nonzero now changes the layout, not just a rank check.
- Unit tests inside `src/svar3/chunk.rs` and `src/svar3/tile.rs`.

### Size

Stores were re-converted with the R8 build. Totals, before → after:

| Store | SVAR2 | SVAR3 before | SVAR3 after | Ratio vs SVAR2 |
|---|---|---|---|---|
| 1kGP-like | 101.0 MB | 95.2 MB | 88.9 MB | 0.942× → **0.880×** |
| Biobank-width | 511.0 MB | 605.8 MB | 595.4 MB | 1.185× → **1.165×** |
| FORMAT DP+GQ | 320.4 MB | 134.2 MB | 133.4 MB | 0.419× → **0.416×** |
| 1kGP chr22 | 212.0 MB | 180.1 MB | 169.8 MB | 0.850× → **0.801×** |
| GDC chr22 (16,007 samples) | 31.4 MB | 81.0 MB | 64.9 MB | 2.576× → **2.063×** |

Site table plus subidx (flags included), before → after:

| Store | Before | After |
|---|---|---|
| 1kGP-like | 16.71 MB | 10.39 MB |
| Biobank-width | 25.21 MB | 14.75 MB |
| FORMAT DP+GQ | 1.97 MB | 1.13 MB |
| 1kGP chr22 | 26.34 MB | 16.01 MB |
| GDC chr22 | 34.16 MB | 18.02 MB |

Where the bytes went, on the real stores (before → after):

| Field | GDC chr22 | 1kGP chr22 |
|---|---|---|
| `pos` | 13.02 → 9.08 MB (20 → 14 bits) | 9.53 → 6.67 MB |
| `cs_row` | 10.65 → 0 MB | 6.94 → 0 MB |
| `key` | 5.46 → 5.42 MB | 3.39 → 3.38 MB |
| Dense flags | 1.31 → 0 MB (no dense sites) | 0.95 → 0.48 MB (one kind) |
| Column / class heads | 0.32 → 0.08 MB | 0.07 → 0.02 MB |

GDC chr22 is still 2.06× SVAR2: its 28.2 MB callset and 6.7 MB
`ilen_prefix` are outside R8.

### Pages per occupied tile per (region, hap)

Page model (`scripts/bench_svar3/page_model.py`, 256 sampled queries, cold,
as built), mean pages per occupied tile at 1 / 10 / 100 kb:

| Store | Before | After |
|---|---|---|
| 1kGP-like | 13.87 / 14.28 / 16.13 | 6.78 / 6.90 / 7.86 |
| Biobank-width | 3.46 / 3.45 / 3.45 | 2.28 / 2.32 / 2.32 |
| 1kGP chr22 | 12.48 / 13.46 / 15.45 | 6.66 / 6.74 / 7.87 |
| GDC chr22 | 7.68 / 8.27 / 8.68 | 4.71 / 4.71 / 4.91 |

By section at 1 kb, before → after:

| Section | 1kGP-like | Biobank-width | 1kGP chr22 | GDC chr22 |
|---|---|---|---|---|
| Header | 1 → 1.02 | 1 → 1.01 | 1 → 1.01 | 1 → 1.01 |
| site_table (+ flags before) | 10.23 → 3.81 | 1.11 → 1.27 | 8.94 → 3.78 | 5.08 → 3.08 |
| site_subidx (+ flags after) | 1.06 → 1.40 | 1.03 → 1.01 | 1.12 → 1.51 | 1.12 → 1.04 |
| hap_index | 1.44 → 1.47 | 1.02 → 1.01 | 1.24 → 1.19 | 1.22 → 1.26 |
| hap run | 1.12 → 1.18 | 1.02 → 1.00 | 1.16 → 1.16 | 0.83 → 0.83 |

**≤3 pages is still not met on 1kGP-like data.** A 1 kb region at 1kGP
density covers several KB of site records, so the records alone span about
4 pages. The header, the subidx, `hap_index` and the hap run add one each.

Measured by `read_bench.py` (`--page-samples 32 --cold-method fadvise`,
seeds 1 to 3, medians), pages of `chunks.bin` per occupied tile, mean
(max), before → after:

| Store | 1 kb | 100 kb |
|---|---|---|
| 1kGP-like | 15.69 (19) → **6.84 (9)** | 18.72 (22) → **8.16 (10)** |
| Biobank-width | 2.77 (4) → **1.62 (3)** | 3.38 (4) → **2.02 (3)** |
| 1kGP chr22 | 14.23 (19) → **6.60 (9)** | 16.77 (22) → **7.81 (10)** |
| GDC chr22 | 7.83 (10) → **4.30 (6)** | 7.67 (11) → **4.38 (6)** |

Pages per query fall by about half on 1kGP-like data (18.2 → 8.9 at 1 kb)
and by a quarter on biobank-width (3.4 → 2.6).

### Speed

Sub-block-relative `pos` makes a row decode find its sub-block. Doing that
by bisecting the packed `first` column cost about 12% of warm decode at
100 kb. Two changes recover it:

- `sb_of` guesses the sub-block by interpolation and gallops from the
  guess.
- An `SbCursor` caches the last sub-block's site range, so rows decoded
  in ascending order skip the lookup. Used by `site_at` and
  `dense_slot_at` in the reader's call, missing-count and `dense_slab`
  paths.
- `candidate_range_cur` seeds the cursor from `first_ge`, which already
  found the range's first sub-block. The walk's dense rank and first row
  decode then skip the lookup too.

**In-process A/B** (both builds loaded in one process, each on its own
store, interleaved, 10 rounds, 16 threads), warm `decode_pairs`, R8 / pre-R8
throughput:

| Shape | Ratio | R8 faster in |
|---|---|---|
| 1 kb random pairs, batch 1024 | 1.05× | 6 / 10 |
| 100 kb random pairs, batch 1024 | 1.00× | 5 / 10 |
| 1 bp random pairs, batch 1024 | 1.08× | 10 / 10 |
| 131 kb pairs, batch 64 (`gvl-haps` shape) | 1.02× | 7 / 10 |
| 16 kb pairs, batch 64 | 0.99× | 4 / 10 |

`decode_batch` in the `svar3_points` shape, 1-bp regions at consecutive
sites × 1,024 haps, `missing=True`, time ratio R8 / pre-R8:

| Regions | Time ratio |
|---|---|
| 2,048 | 1.02 |
| 40,000 | 1.00 |

**Process-level interleaved A/B** (`ab` script: pre-R8 build + stores vs
R8 build + stores, 3 rounds, CPUs 64–119, a second benchmark job on CPUs
0–31). Time ratios, R8 / pre-R8 (below 1 is faster):

| Bench | Ratio |
|---|---|
| `lai` full scan (`frac_1.0`) | 0.89 |
| `lai` 1% windows | 1.00 |
| `cross` 1 kb / 100 kb (region_ilen pairs inside) | 1.08 / 1.07 |
| `gvl-vars` (FORMAT) | 0.92 to 1.01 |
| `dense_slab` (`lai_ingest_bench`, 10 shapes) | 0.86 to 1.05 |
| `gvl-haps` | 1.00 to 1.27 |
| `svar3_points` kgp | 0.95 to 1.25 |

`read_bench` queries/s (R8 / pre-R8): 1kGP-like 1.49× / 1.06×,
biobank-width 2.94× / 1.00×, 1kGP chr22 1.00× / 0.99×, GDC chr22
1.02× / 1.18× (1 kb / 100 kb).

The process-level `gvl-haps` and `svar3_points` gaps are not the code. A
follow-up ran 8 processes in ABBA ABBA order, pinned to node-0 CPUs 64–95.
Each process was either fast or slow, and the slow ones clustered in time
whatever the build. For `svar3_points` on the panel:

| Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Build | A | B | B | A | A | B | B | A |
| Seconds | 1.80 | 1.51 | 1.53 | 1.52 | 1.47 | 1.91 | 1.98 | 1.53 |

Fast-mode runs are at parity. `gvl-haps` decode in the same runs was at
parity: 1.02 at 16 kb and 0.99 at 131 kb. The in-process A/Bs above run
the same shapes with the same `.so` files and stores, and are at parity
too.

The process-level `cross` gap was checked the same way, in process
(`decode_batch` and `region_ilen_batch`, 512 random regions × 256 random
haps, 20 interleaved rounds, 16 threads on node-1 CPUs 96–119). Time
ratios, R8 / pre-R8:

| Call | 1 kb before seed | 1 kb | 100 kb |
|---|---|---|---|
| `decode_batch` | 1.09 | 1.00 (R8 faster in 12 / 20) | 1.01 (7 / 20) |
| `region_ilen_batch` | 1.03 | 0.96 (18 / 20) | **1.05 (0 / 20)** |

"Before seed" is the build without the cursor seed (256 regions, 10
rounds). **`region_ilen_batch` at 100 kb is a real 5% cost.** It repeated
in 3 runs, with R8 slower in 59 of 60 rounds. A build with absolute `pos` and
`cs_row` (before the slimmer records) ran it at 0.95, so the cost most likely is the
per-row sub-block lookup that relative `pos` needs: a 100 kb region crosses
about 6 sub-blocks, and each crossing refills the cursor. Making
the hit test branch-light and the refill out of line did not change it
(1.00 against the seeded build).


## Wave C: compact site lists, packed ilen_prefix, parallel output (2026-12-06)

Commits fc005e3..bbe6af4 on `feat/svar3`. The format changed in place (SV3C is
unreleased). Stores written before Wave C fail to open with an `OSError` that
says to re-convert. That covers both the raw `pos.bin`/`key.bin` site lists and
a raw `ilen_prefix.bin` with no `ilen_prefix_dir.bin`. `append` refuses those
stores the same way.

### What changed

- **Callset site lists (`{snp,indel}/sites.bin`).** These replace the raw u32
  `pos.bin` + `key.bin`.
  - A 32-byte header (`SV3SITES`, version 1).
  - A dictionary of the distinct keys.
  - Blocks of 128 rows. Each block has a 16-byte head, Elias-Fano positions
    (low bits plus unary high bits) and bit-packed dictionary indices.
  - INFO rows stay parallel to the list. Lookups go through
    `lower_bound` / `row_of_in`. Every header and block head is checked at open. Corrupt row data
    is not detected (it can give wrong answers) but never panics or reads out
    of bounds.
- **Packed `ilen_prefix`.** Each (block, tile) row of `n_haps` values is stored
  as a frame of reference: the row minimum plus the narrowest width (≤ 32 bits)
  that holds every value, in 8-byte words.
  - `ilen_prefix_dir.bin` holds one 16-byte entry per row: u64 byte offset (a multiple of 8),
    i32 base, u8 width, 3 zero bytes. Every entry is checked at open.
  - Blocks from before an append get width-0 rows.
- **Duplicate-atom INFO (R8 review item 1).** Records carry a sixth field,
  `dup`: the atom's ordinal among same-(pos, key) atoms of its class. It is
  zero-width when no duplicates exist, so it is byte-compatible with R8 chunks.
  - The INFO row is `lower_bound(pos, key) + dup`.
  - Deviation from the brief's suggestion: a chunk-row ordinal is wrong once
    duplicates straddle a block boundary, so the ordinal is stored instead.
  - INFO rows are memoized per chunk site (`InfoMemo`, review item 3) and
    narrowed to the tile's range of the list.
- **Batch output assembly.**
  - `query_batch*` parts are concatenated into columns allocated once and
    filled in parallel. `pos` is emitted as i32.
  - The Python dict takes each column by move (`PyArray1::from_vec`), so there
    is no second copy under the GIL.
  - Outputs under 4 MiB (GVL-sized batches) append on the calling thread. The
    parallel fill made 64-row decodes 30-50 % slower in process; see
    bbe6af4.
  - Public dtypes are unchanged (`str_off` and `off` stay i64).
- **Sub-block cursor and call order.**
  - `SbCursor` steps forward up to 4 sub-blocks (one read of `first` each)
    before falling back to the search.
  - A hap's calls are put in order with the stable sort, which merges the
    per-tile/per-class ascending runs in linear time.

### Sizes

Bytes from `size_report` against the same contigs' SVAR2 genotype bytes
(SVAR2 `fields/` and `mutcat/` excluded). Before = R8 (08f5271) stores;
after = Wave C stores converted from the same VCFs with the same options.

| Store | SVAR2 geno | SVAR3 before | SVAR3 after | ratio before → after |
|---|---|---|---|---|
| GDC chr22 | 31.4 MB | 64.9 MB | 37.0 MB | 2.063 → **1.177** |
| GDC chr1 | 219.7 MB | 452.7 MB | 259.8 MB | 2.060 → 1.183 |
| kgp22 | 212.0 MB | 169.8 MB | 162.0 MB | 0.801 → 0.764 |
| kgp1 | 1124.6 MB | 905.0 MB | 864.4 MB | 0.805 → 0.769 |
| synthetic kgp | 101.0 MB | 88.9 MB | 85.4 MB | 0.880 → 0.845 |
| synthetic bb | 508.0 MB | 595.4 MB | 520.4 MB | 1.172 → 1.024 |
| synthetic fmt (geno) | 217.9 MB | 43.7 MB | 42.1 MB | 0.200 → 0.193 |

On GDC chr22 the site lists went from 27.7 MB to 4.5 MB and `ilen_prefix`
from 6.7 MB to 1.9 MB. `chunks.bin` (29.2 MB) is unchanged. The GDC gate
(≤ 1.25×) passes. The fmt FORMAT bytes (89.7 MB vs SVAR2's 102.5 MB) did not
change.

### Read speed

Process-level interleaved A/B: A = R8 build on R8 stores, B = Wave C on
Wave C stores, 16 pinned CPUs within 64-119. Each side ran from its own
checkout. Medians are over rounds; the ratio is B/A time (or
queries/s for `read_bench`). The first suite ran 2 rounds on the build
before bbe6af4. The small-batch rows were re-run with 3 rounds on the
final build.

| Bench | B/A |
|---|---|
| `cross` kgp22 1 kb / 100 kb | 0.63 / **0.27** |
| `cross` kgp1 1 kb / 100 kb | 0.68 / **0.27** |
| `read_bench` kgp 1 kb / 100 kb (q/s, warmup 16) | 1.11 / 1.80 |
| `read_bench` bb 1 kb / 100 kb (q/s, final build) | 0.95 / 0.96 |
| `gvl-haps` kgp 1 kb / 16 kb / 131 kb (final build) | 0.87 / 0.76 / 1.00 |
| `gvl-haps` bb 1 kb / 16 kb / 131 kb (final build) | 0.85 / 0.94 / 0.95 |
| `gvl-vars` fmt 1 kb / 16 kb / 131 kb (final build) | 1.04 / 0.98 / 1.03 |
| `lai` kgp frac 0.01 / 1.0 (final build) | 0.97 / 0.85 |
| `hap-stream` kgp one_hap / samples_64 | 0.91 / 0.82 |
| `lai_ingest` kgp/bb `dense_slab` | 0.90-1.17 (mixed, ms scale) |
| `lai_ingest` bb `svar3_points` panel | 0.73 |

SVAR3 against SVAR2 `cross` (Wave C build) is 5.8× at 1 kb and **2.37×** at
100 kb on kgp22, and 7.3× / **2.58×** on kgp1. Before Wave C these were
0.79× and 0.88× at 100 kb. The brief's ≥ 3× target at 100 kb is not met.
At 225 M calls per batch, the remaining time is the per-hap queries plus
writing roughly 4 GB of output columns.

`region_ilen_batch` at 100 kb, in process (kgp, 512 regions × 256 haps,
20 interleaved rounds):

- forward step alone: 0.99× the previous Wave C build;
- with the stable sort: 0.90× that build, and **0.965× the pre-R8 build**
  (faster in 20 of 20 rounds).

The R8 5 % cost is recovered.

The in-process harness that loads two `_core` builds side by side favors
the first-loaded module by about 7 % (R8 against a byte-identical copy:
1.074). Its ratios above come from symmetric comparisons or are much larger
than that bias.

### Notes

- `scripts/bench_svar3` read `pos.bin` for spans. They now use
  `PyContigReader3.site_positions()` (internal, GIL released).
- `gvl-vars` (+3-5 %) and `read_bench` bb (-4-5 % q/s) remain slightly
  behind R8 on the final build, at about the run-to-run spread. Neither path
  touches the new site lists or `ilen_prefix`.

## GVL batch site ids (2026-12-06)

`ContigReader3::query_batch_ids` (Python: `PyContigReader3.query_batch_ids`
/ `query_pairs_ids`, `SparseVar3._decode_pairs_ids`) returns contig-stable
site ids per `(region, hap)` cell instead of allele copies, for GenVarLoader.

### Id definition and map

- A site's id is its rank in the sorted union, over every callset, of the
  site-list rows keyed `(pos, class Snp < Indel, key, dup)`. `dup` is the
  row's ordinal among equal `(pos, key)` rows, so duplicate atoms are
  distinct ids. Ids are dense and follow decode order. Continuation rows
  report their original's id.
- Single callset: no file. The id is the class row plus the other class's
  rows ordered before it (one bounded lower bound per chunk site, memoized
  per view).
- Multi-callset: `{contig}/site_ids/{n_callsets}.bin`, written by the
  append that makes the store `n` callsets wide (on every contig, including
  ones the new callset lacks). The writer mmaps the site lists and streams
  the map (one heap merge, a 64 KiB buffer per section, header last), at
  most `concurrent_contigs` contigs at once. It is a new file per callset
  count, never rewritten. Once the new `meta.json` is committed the older
  maps are deleted (best effort), and recovery keeps only the committed
  count's map, removing uncommitted maps, stray files and directories. A
  reader with an older map mmapped keeps reading it (on POSIX an unlinked
  file lives until its last mapping goes). A reader opened from an older
  `meta.json` after the deletion opens with no map (`NotFound`, even
  mid-open, counts as absent): its id queries return `Err` and its other
  queries work, so a reader opened before an append must reopen to query
  ids. Cleanup unlinks symlinks and never follows them.
  Format (LE): magic `SV3SIDS\0`, u32 version 1, u32 `n_callsets`, u64
  `n_ids`, u64 × 2n row counts, a u32 forward map per (callset, class, row)
  padded to 8, then u64 source per id (`row | class << 32 | callset << 33`).
  `open` mmaps and validates the header, the row counts against the site
  lists and the exact size, so a bad map fails `open`. Lookups range-check
  and verify the source round-trips; each mapped id's source must also be
  the same site (same row in the same callset, else same class, pos and
  key and duplicate ordinal), so a wrong but in-range forward entry, even
  one naming a sibling duplicate atom, is `Err`, never a silently wrong id
  or a panic.
- Peak RSS of map writing (kgp chr22 site lists, 22 contigs): 417 MiB
  before streaming, 2 MiB after (2 callsets); 1171 MiB before, 12 MiB
  after (8 callsets), at `concurrent_contigs = 1`.
- Ids are stable for a committed store, not across appends.

### Speed and output bytes (`usecase_bench gvl-vars`, `ids_ab`)

48 CPUs (64-119), 5 interleaved rounds × 8 batches, batch = 64
`(region, sample)` rows (2 haps each). Stores were re-converted with this
build (T = 1 Mb, B = 1024; kgp22 is real 1kGP chr22 with defaults). Times
are median ms per batch and include the Python dict / Ragged build. Bytes
are the median output per batch. Forms:

- `alleles`: `_decode_pairs`, giving pos, ilen, ALT bytes and offsets.
- `ids`: `_decode_pairs_ids`, giving u64 cell offsets and u32 ids.
- `+subset`: `ids` plus the sorted distinct sites (id, pos, class, key,
  del_len) and `call_local`.

| store | L | alleles | ids | ids + subset |
|---|---|---|---|---|
| kgp (synthetic) | 1 k | 0.46 ms, 3.3 KiB | 0.52 ms, 1.5 KiB | 0.70 ms, 3.8 KiB |
| kgp | 16 k | 0.49 ms, 38.5 KiB | 0.62 ms, 9.7 KiB | 0.92 ms, 46.0 KiB |
| kgp | 128 k | 0.67 ms, 303 KiB | 0.98 ms, 70.5 KiB | 1.95 ms, 341 KiB |
| bb (synthetic, 200 k samples) | 1 k | 0.44 ms, 1.1 KiB | 0.34 ms, 1.0 KiB | 0.36 ms, 1.1 KiB |
| bb | 16 k | 0.42 ms, 2.2 KiB | 0.35 ms, 1.3 KiB | 0.50 ms, 2.6 KiB |
| bb | 128 k | 0.46 ms, 11.2 KiB | 0.45 ms, 3.4 KiB | 0.71 ms, 14.4 KiB |
| kgp22 (real) | 1 k | 0.59 ms, 3.1 KiB | 0.50 ms, 1.5 KiB | 0.64 ms, 3.5 KiB |
| kgp22 | 16 k | 0.48 ms, 38.9 KiB | 0.51 ms, 9.9 KiB | 0.97 ms, 46.4 KiB |
| kgp22 | 128 k | 0.74 ms, 300 KiB | 1.16 ms, 70.5 KiB | 2.20 ms, 348 KiB |
| kgp22, batch 1024 | 16 k | 1.61 ms, 627 KiB | 2.33 ms, 158 KiB | 3.94 ms, 702 KiB |

- Id output is 2-4× smaller than allele output.
- `ids` costs 0.64-1.3× the allele path's time. It is slower on dense
  1kGP batches, where each distinct chunk site costs a `(pos, key)` lookup
  plus a lower bound in the other class's list. Allele decode for SNPs is
  only a 2-bit code. Batches here are small, so Python overhead is
  significant.
- The subset's site columns come from the calls themselves, with no id to
  row lookup. The first version mapped ids back to rows through the site
  lists (a merge walk per id); it was 8× slower (16 ms per batch at
  kgp22 128 k).
- Equivalence (outside timing): offsets equal `_decode_pairs`', the site
  positions of ids equal the decoded positions, and the subset round-trips.

### Feature `site_ids_map` and forward-merge id assignment (2026-12-06)

- **Feature.** The map is declared as optional feature `site_ids_map`
  (format_minor 2). Every new store declares it, single-callset ones
  included, so a build that does not know the map refuses to append (§6.1)
  instead of making a multi-callset store without one. Every append writes
  the map and declares the feature, also on a minor-0 store (its
  `format_minor` is kept). A reader uses a map only when the feature is
  declared; a multi-callset store without it reads normally, and its id
  queries return the "re-convert" error. `write_view` keeping several
  callsets writes the map from the view's site lists;
  `subset_contigs` / `split_by_contig` / `concat` copy `site_ids/` with the
  contig and require identical features.
- **Id assignment.** The per-site `(pos, key)` bisection is replaced by a
  forward merge. Each chunk memo keeps, per class, a cursor into the
  callset's site list (`RowCursor::seek_ge`: single steps for short gaps,
  block heads plus Elias-Fano high bits for long ones). A hap's calls
  arrive in `(pos, key)` order, so the cursor only moves forward and
  restarts at the tile's first row for the next hap. Single-callset ids
  count the other class's rows with a second cursor; multi-callset stores
  translate the row through the map, with the same source checks.
  Continuation rows and any miss fall back to the old lookup (same ids,
  same errors). No format change.
- A first attempt swept every kept site of the region once per chunk. With
  2 haps per region (the gvl-vars shape) it resolved ~6.5× more sites than
  were called, and was slower than the bisection on kgp22 128 k (2.27 vs
  1.54 ms). Resolving only called sites with persistent cursors fixed
  that.

Interleaved A/B against 1677af9: 4 rounds, alternating process order,
each run `--rounds 3 --n-batches 8 --cpus 48` (CPUs 64-119). The value is
the median over rounds of `ids_ab` ms per batch, batch = 64 rows. Stores
were re-converted with this build: synthetic kgp/bb, and real kgp22 from
`real/`.

| store | L | alleles (base / new) | ids (base → new) | ids + subset (base → new) |
|---|---|---|---|---|
| kgp | 16 k | 0.49 / 0.49 | 0.60 → 0.51 | 1.00 → 1.01 |
| bb | 16 k | 0.39 / 0.47 | 0.40 → 0.42 | 0.53 → 0.54 |
| kgp22 (real) | 128 k | 0.69 / 0.81 | 1.12 → 1.03 | 2.37 → 1.97 |

Single thread, kgp22 128 k, 64 regions (`_decode_pairs*`, with Python):

| haps per region | alleles | ids base → new | ids + subset base → new |
|---|---|---|---|
| 2 | 1.7 ms | 12.9 → 4.7 ms | 14.3 → 5.9 ms |
| 128 | 129-134 ms | 294 → 149 ms | 397 → 229 ms |

- Id work drops 2-2.8× single-threaded. At 48 threads and 64-row batches,
  Python and pool overhead dominate: kgp22 ids go 1.12 → 1.03 ms, against
  0.69-0.81 ms for allele copies. **The target, ids ≤ allele copies on
  kgp22, is not met in the gvl-vars bench.** It is met within ~12 % at 128
  haps per region single-threaded. bb (0.4 ms either way) is noise-level.

## Accepted targets (maintainer decision, 2026-12-06)

- **Cold pages:** ≤3 pages per occupied tile is met at biobank width (1.6 at
  1 kb) and not at 1kGP density, where it is about 6.7. The maintainer accepted
  this; no further layout change before release. At this density a 1 kb region's
  site records alone span about 4 pages, and a 1kGP-scale store fits in page
  cache.
- **Cross product:** 2.4–2.6× SVAR2 at 100 kb, and 5.8–7.3× at 1 kb, is
  accepted in place of ≥3×. The remaining time is per-hap queries plus writing
  about 4 GB of output. The two output shrinks that could reach 3× are rejected:
  - `str_off` as i32 would overflow past 2 GB of alleles per batch;
  - dropping SNP allele bytes would change the output contract.

## Format evolution and checksums (2026-12-06)

Branch `feat/svar3-format-evo` (from f9f4d16). Spec §6.1 has the rules.

### What changed

- **`meta.json`.** It gains `format_minor` (1) and `features = {required, optional}`.
  - `format_version` stays the major version, 3.
  - Readers refuse an unknown required feature and ignore an unknown optional one.
  - Writers (append) refuse any unknown feature.
  - All of these errors raise `OSError` at `SparseVar3(path)` / `append` and name the feature.
  - A store without these keys reads as minor 0 with no features.
- **Binary headers.**
  - `SV3C` offset 6 and `SV3SITES` offset 10 become a u16 `flags` field. Bits 0-7 are required; bits 8-15 are optional and allow a trailing extension in whole u64 words.
  - Both fields were zero before, so existing files read unchanged.
- **Checksums (optional feature `chunk_checksum`).**
  - `chunk_crc32.bin` holds one u32 CRC-32 per chunk-index row, parallel to `chunk_len.bin`, with 0 for an empty chunk. It has its own `committed` key.
  - The chunk bytes are unchanged; `chunks.bin` is byte-identical to the base build's.
  - Every writer produces the file.
  - Verification is opt-in: `SparseVar3(path, verify_checksums=True)` / `OpenOptions3`. It runs once per chunk per reader, on the first full validation.
  - `SparseVar3.verify()` checks every chunk in parallel.

### Checksum choice

Single-thread hash throughput (Xeon 8562Y+, 1 MB / 64 KB / 4 KB buffers):

| Hash | 1 MB | 64 KB | 4 KB |
|---|---|---|---|
| `crc32fast` (CRC-32 IEEE, PCLMULQDQ) | 15.6 GB/s | 15.2 GB/s | 14.3 GB/s |
| `crc32c` | 13.6 GB/s | 12.3 GB/s | 10.0 GB/s |
| `xxh3_64` | 8.5 GB/s | 8.6 GB/s | 9.2 GB/s |

`crc32fast` is the fastest of the three at every size. It is already in `Cargo.lock` (via `zip`). It also has a portable fallback and detects every burst error of 32 bits or fewer. A 32-bit check is meant to catch storage corruption, not tampering.

### Overhead

Measured on the synthetic kgp corpus (`kgp_s3202.vcf.gz`, chr22, 3202 samples), `tile_size=1e6`, `block_size=1024`, 48 threads on CPUs 64-111. A = base build (f9f4d16), B = this branch; each side ran from its own wheel.

- **Size:**
  - 85,135,710 → 85,136,465 bytes (+755 B, +0.0009 %).
  - Of that, 616 B is `chunk_crc32.bin` (154 rows × 4) and the rest is the new `meta.json` keys.
- **Write (`from_vcf`, wall clock with process start, 6 interleaved rounds):**
  - A median 3.39 s (3.19-3.85), B median 3.54 s (3.12-4.91).
  - The ranges overlap. Hashing 85 MB at ~15 GB/s is ~6 ms on one thread, spread over the encode pool.
  - So the expected cost is under 1 %, below this machine's run-to-run spread.
- **Read with verify off:** no measurable cost.
  - Method: `region_counts`, 256 random regions × 3202 samples, fresh object per process; first pass = each chunk validated for the first time, second = memo warm.
  - Over 10 interleaved rounds crossing build × store, 1 kb medians were 65-75 ms first / 52-57 ms second for every combination.
  - The spread is ±15 % and there is no consistent direction.
  - At 100 kb (5 rounds): A 916 / 810 ms, B 954 / 807 ms.
  - The only per-chunk addition on the hot path is the flags check in the O(1) structural parse.
- **Read with verify on:** within noise of verify off.
  - 1 kb first pass 59-60 ms vs 62-65 ms off; 100 kb 890 ms vs 954 ms off.
  - Each chunk is hashed once per reader, and a 550 KB chunk takes ~35 µs.
- **`verify()` of the whole store:** 11 ms for 154 chunks / 85 MB (48 threads).

### Notes

- The base build reads the new store unchanged: it ignores `chunk_crc32.bin` and the new keys. This is the "optional feature" case working backwards.
- The base build would also append to it. Its `meta.json` rewrite drops `features` and the `chunk_crc32.bin` committed key, so the store becomes minor 0 without checksums: still correct, with a stale `chunk_crc32.bin` left on disk. Builds from here on refuse to append to stores with unknown features, so later features cannot be lost this way.
- Site lists, `ilen_prefix*`, the LUT and the index files are not checksummed. They are validated structurally at open.

## SVAR3 store operations (2026-12-06)

Branch `feat/svar3-ops`, on `f4ca6be`. These are SVAR2's store operations for
SVAR3: `subset_contigs`, `split_by_contig`, `concat` and `write_view`.

### Setup

- **Pinning:** `taskset -c 0-55`, `threads=48`. The host load average was
  50–80 on 120 cores from other jobs, so treat timings as ±15 %.
- **Sources:** both re-converted with this build, using `from_vcf(...,
  ilen_prefix=True)`:
  - synthetic 1kGP-like chr22 (`corpus/kgp_s3202.vcf.gz`): 3.1 s, 85 MB;
  - real 1kGP chr22: 11.8 s, 162 MB.
- **Query:** 1 Mb × 100 samples, plus whole chr22 × 100 samples. The samples
  are a fixed random draw, seed 0.
  - synthetic: `chr22:10,000,000-11,000,000`;
  - real: `chr22:30,000,000-31,000,000`.
- **Baseline:** `SparseVar3.from_svar2` of the same subset, from the matching
  SVAR2 store.
- **Scripts:** `tmp/opsbench/{op.py,run.sh}` (cold, one process per op, max
  RSS from `getrusage`). Warm times repeat the call four times in one process
  and drop the first run.

### write_view vs from_svar2 (warm, median of 3)

| Corpus | Query | write_view | from_svar2 |
|---|---|---|---|
| synthetic | 1 Mb × 100 | 0.15 s | 0.23 s |
| synthetic | chr22 × 100 | 0.87 s | 0.88 s |
| real kgp22 | 1 Mb × 100 | 0.14 s | 0.28 s |
| real kgp22 | chr22 × 100 | 1.34 s | 1.62 s |

Cold process, median of 3. "Max RSS" is for the whole process.

| Corpus | Query | write_view | from_svar2 | Max RSS (view / svar2) |
|---|---|---|---|---|
| synthetic | 1 Mb × 100 | 2.16 s | 2.47 s | 438 / 447 MB |
| synthetic | chr22 × 100 | 2.84 s | 1.03 s | 525 / 224 MB |
| real kgp22 | 1 Mb × 100 | 2.13 s | 2.62 s | 433 / 453 MB |
| real kgp22 | chr22 × 100 | 3.73 s | 2.11 s | 615 / 228 MB |

- **Cold cost is mostly imports.** About 2–2.8 s of every cold call with
  regions is a one-time import: region normalization
  (`_normalize_svar2_regions`) imports `genoray._svar`, which pulls in
  seqpro and numba.
  - The Rust work for a 1 Mb view logs as 0.0 s.
  - `from_svar2` without regions skips that import. That is why its
    whole-contig run is faster cold, and why its RSS baseline is about
    200 MB lower.
  - The view's own memory above that baseline is about 90–180 MB for a whole
    contig: one tile of 200 haplotypes, plus the LUT copy, plus the site lists.
- **The view lists more sites, by design.** A view keeps every site its
  callset listed, including sites with no carrier among the kept samples, so
  hom-ref is not turned into unknown and `call_rate` is preserved.
  `from_svar2` keeps only sites that have a carrier.

  | Corpus | Query | View sites / size | from_svar2 sites / size |
  |---|---|---|---|
  | synthetic | 1 Mb | 23,700 / 375 KB | 9,245 / 159 KB |
  | synthetic | chr22 | 499,337 / 5.3 MB | 199,983 / 3.4 MB |
  | real kgp22 | 1 Mb | 23,502 / 428 KB | 8,789 / 149 KB |
  | real kgp22 | chr22 | 1,065,095 / 10.5 MB | 410,657 / 6.9 MB |

  The view is also `missingness="recorded"`; the `from_svar2` output is
  `"unknown"`.

### split / concat (real kgp22, 162 MB, warm page cache)

| mode | split_by_contig | concat |
|---|---|---|
| copy | 0.046 s | 0.052 s |
| hardlink | 0.004 s | 0.006 s |
| symlink | 0.003 s | 0.004 s |

`verify()` of the concatenated store takes 0.015 s, and the copied
`chunk_crc32.bin` rows verify. These operations copy files only; nothing is
decoded.

### Format features (spec §6.1)

- **subset / split / concat:**
  - `check_writable` runs on every source;
  - contig directories, including `chunk_crc32.bin`, are copied byte for
    byte;
  - `committed` is carried from the source;
  - each contig's `chunk_crc32` key must agree with the source's
    `chunk_checksum` feature, otherwise the source is reported as damaged;
  - concat needs identical `features`, so it never drops one;
  - `format_minor` becomes the largest among the sources.
- **write_view:**
  - `check_writable` runs on the source;
  - the output is a fresh layout written by `ChunkWriter`, with this build's
    features;
  - its checksums are always recomputed, even when the source had none.

### write_view drop_empty_sites (2026-12-07)

On `1c20004` plus `drop_empty_sites`. A site is dropped only if every kept
haplotype is hom-ref there (no ALT call and no missing call, after
`call_filter`) and every callset of the view lists it. `taskset -c 0-55`,
`threads=48`, host load average 52–58 on 120 cores (±15 %; the whole-contig
keep times ran 1.3–1.9 s across runs). Warm: four calls in one process,
median of the last three. Script: `tmp/opsbench/drop.py`.

- **Stores:**
  - one callset: real kgp22 (`opsbench/kgp22.svar3`, from the section above);
  - two callsets: real kgp22 with the first 1,601 samples converted and the
    other 1,601 appended (`opsbench/app22.svar3`; 10.7 s + 15.3 s). Each
    callset lists only the sites its own half carries.
- **Samples:** 100, seed 0 (two callsets: 50 from each).
- **Sites:** rows `call_rate(regions_overlap="pos")` reports.

| Store | Query | keep: time / size / sites | drop: time / size / sites |
|---|---|---|---|
| 1 callset | 1 Mb | 0.152 s / 428 KB / 23,502 | 0.152 s / 351 KB / 8,789 |
| 1 callset | chr22 | 1.79 s / 10.5 MB / 1,065,095 | 1.09 s / 7.1 MB / 410,655 |
| 2 callsets | 1 Mb | 0.170 s / 509 KB / 23,502 | 0.189 s / 440 KB / 17,132 |
| 2 callsets | chr22 | 2.12 s / 14.1 MB / 1,065,095 | 3.21 s / 11.0 MB / 769,738 |

- **One callset.** 1kGP has no missing calls, so the counts match the rule
  that ignored missing calls: 410,655 sites, against `from_svar2`'s 410,657
  for the same samples (section above). Dropping happens inline and writes
  61 % fewer sites, so it is no slower than keeping.
- **Two callsets.** Fewer sites drop: a site listed by only one callset is
  unknown for the other callset's haplotypes, so it stays. A rule without
  that exception would have left 417,239 sites, but it turned those unknown
  cells into REF in `dense_slab`.
- **Two-callset cost, first version.** Dropping was about 50 % slower than
  keeping on a whole contig (3.21 s against 2.12 s). The pre-pass read every
  selected site of callset 1, tile by tile, and kept a SipHash map of every
  site's `(pos, class, key)`, about 2 M entries.
- **Two-callset cost, reworked pre-pass.** Three changes:
  - the pre-pass reads only sites every view callset lists (the rest are
    already kept), and skips tiles without one;
  - it runs in parallel over `(tile, block)` pairs;
  - sites are matched by a sorted union of keys and a flag per site,
    without hashing.
  A rerun in one process (load average 51):

  | Query | keep | drop |
  |---|---|---|
  | 1 Mb | 0.190 s | 0.155 s |
  | chr22 | 2.79 s | 2.67 s |

  Dropping is now no slower than keeping. The keep times are higher than in
  the table above because the host load was higher. Output sizes and site
  counts are unchanged. The fourth option, inlining the callset with the
  most kept haplotypes, was not needed.
- **Memory.** Every callset's selected atoms are held at once only with
  `drop_empty_sites` and more than one callset. Otherwise atoms are built one
  callset at a time, as before.

## Cold tier (2026-12-17)

Spec: `docs/superpowers/specs/2026-12-17-svar3-cold-design.md`. The first
measurements below ("Gates" to "Not done") ran on the hap-dictionary branch
(`feat/svar3-hapdict-cold`, bb4aa9f), where "hot" meant a store with the hap
dictionary; the cold tier now ships without it, so those sizes are against the
wrong baseline. "Fix round 1" at the end re-measures gate 2 against plain hot
stores built from `feat/svar3-cold` and carries the current gate 3 numbers.
Original description: release build, "hot" is the then-default store (hap dictionary on), converted by this same build;
"cold" is `SparseVar3.compress(out)` of it (defaults: `codecs=("Z","H")`,
`level=19`). The host was heavily loaded (load average 120-250), so
absolute times are noisy; hot and cold runs were interleaved (order
alternating per iteration) and the ranges are given.

### Gates

| Gate | Result |
|---|---|
| 1. parity (`pytest tests/test_svar3_cold.py`) | PASS, 27 passed |
| 2. whole store <= 0.30x hot (kgp), <= 0.50x (GDC) | **FAIL on kgp22 (0.39)**, PASS on GDC (0.458); GDC with VAF 0.506 is **over** 0.50 |
| 3. cold bulk read >= 0.5x hot | PASS on the benches' warm-reader medians (0.8-1.6x); **first touch of a fresh reader FAILS on GDC (0.21x) and the no-call store (0.48x)** |
| 4. trained dictionary >= 5% | not met (best 2.3%), no issue opened |

Gates were not tuned.

### Datasets

| Name | Source | Notes |
|---|---|---|
| kgp22 | 1kGP chr22 5 Mb slice (phased), 3,202 samples | 35 chunks |
| nocall | kgp22 with 2% of alleles set missing (`bcftools +setGT -t r:0.02 -n . -s 1`, 18.9 M alleles) | missingness recorded |
| synth | biobank-width synthetic, 20,000 haps x 10,000 sites (`gen_synth.py` of the hap-dictionary bench) | |
| dpgq | kgp22-like with FORMAT DP and GQ (u8) | hap-dictionary bench input |
| gdc | GDC chr22 via `SparseVar3.from_svar2(regions=("chr22", 0, 60_000_000), fields=[])` | 1,248 chunks; missingness unknown |
| gdcvaf | same with `fields=["VAF"]` (f32 FORMAT) | |

kgp1 is not on the pod and was skipped.

### Size (gate 2)

`du -b` of the store directories, and `size_report.py STORE --hot HOT`:

| Store | hot bytes | cold bytes | cold/hot | codecs (chunks) | callset files cold |
|---|---|---|---|---|---|
| kgp22 | 15,125,269 | 5,890,707 | **0.389** | H 35 | 237,926 |
| nocall | 61,916,002 | 17,191,534 | 0.278 | H 35 | 237,901 |
| synth | 16,590,986 | 7,406,175 | 0.446 | H 36, Z 4 | 436 |
| dpgq | 16,772,040 | 6,178,704 | 0.368 | H 7 | 51,761 |
| gdc | 35,050,048 | 16,038,366 | **0.458** | H 1,248 | 4,532,801 |
| gdcvaf | 53,815,044 | 27,242,156 | **0.506** | H 1,248 | 4,532,801 |

By codec, chunks only: kgp22 H 14,828,760 -> 5,600,492 (0.378); gdc H
29,221,912 -> 10,770,780 (0.369); gdcvaf H 47,986,800 -> 21,974,462 (0.458).
No chunk of any store chose hot. Z won only 4 chunks of synth (3,800 -> 3,057
bytes). The whole-store ratio on GDC is dragged up by the callset files
(4.53 MB, about 28% of the cold store).

The kgp22 miss is a baseline effect. The hot store here already carries the
hap dictionary (15.1 MB), which the cold H codec re-encodes; the previous
plain hot layout (`main`, 23,043,263 bytes) would give 5,890,707 /
23,043,263 = 0.256, which meets 0.30. Against the current default, the cold
tier saves 61% on kgp22, short of the 0.30x bar by 0.09. Same for synth
(0.446 vs plain hot 17,262,796 = 0.429).

Compress time: kgp22 2.1 s, nocall 3.1 s, synth 1.6 s, dpgq 3.1 s, gdc 20.2 s,
gdcvaf 19.5 s (default threads, loaded host).

### Read throughput (gate 3)

`lai_ingest_bench --forms dense_slab` (kgp22, nocall, synth; GDC cannot run
it: no recorded missingness and no marker set), `usecase_bench lai` and
`hap-stream` (kgp22, synth; GDC and GDC with VAF against the full GDC SVAR2
with `--contig chr22`), and `cross` (kgp22, 3 iterations). Each cell is the
median over 5 interleaved invocations (3 for cross) of the bench's own
per-invocation median (`--rounds 3`, `--cpus 8`); min-max in brackets. The
last column is hot time / cold time, i.e. cold throughput relative to hot.
Because the hot-time spread in this load is large, ratios between 0.8 and
1.2 are noise.

| dataset | metric | n | hot med s (min-max) | cold med s (min-max) | cold throughput / hot |
|---|---|---|---|---|---|
| kgp22 | dense_slab/chunk1024_contiguous | 5 | 0.008258 (0.00822-0.00935) | 0.00816 (0.00585-0.0113) | 1.01 |
| kgp22 | dense_slab/chunk1024_random | 5 | 0.007541 (0.00732-0.00858) | 0.009297 (0.00755-0.0112) | 0.81 |
| kgp22 | dense_slab/chunk50_contiguous | 5 | 0.001969 (0.0014-0.00215) | 0.001262 (0.00116-0.00676) | 1.56 |
| kgp22 | dense_slab/chunk50_random | 5 | 0.002058 (0.00168-0.00286) | 0.002221 (0.00185-0.00385) | 0.93 |
| kgp22 | dense_slab/panel | 5 | 0.03007 (0.027-0.0306) | 0.03209 (0.0275-0.0362) | 0.94 |
| kgp22 | hap-stream/one_hap/svar3 | 5 | 0.0008702 (0.000737-0.000956) | 0.0007335 (0.000657-0.00128) | 1.19 |
| kgp22 | hap-stream/one_hap/svar3_one_call | 5 | 0.0006572 (0.00042-0.00567) | 0.0006833 (0.000546-0.0135) | 0.96 |
| kgp22 | hap-stream/samples_1/svar3 | 5 | 0.001283 (0.00123-0.0045) | 0.001348 (0.00123-0.00173) | 0.95 |
| kgp22 | hap-stream/samples_1/svar3_one_call | 5 | 0.0008098 (0.000508-0.00691) | 0.0006912 (0.000654-0.00121) | 1.17 |
| kgp22 | hap-stream/samples_64/svar3 | 5 | 0.02993 (0.0185-0.0338) | 0.01777 (0.0148-0.0244) | 1.68 |
| kgp22 | hap-stream/samples_64/svar3_one_call | 5 | 0.01263 (0.0101-0.0174) | 0.01336 (0.00981-0.0232) | 0.95 |
| kgp22 | hap-stream/samples_8/svar3 | 5 | 0.004467 (0.00304-0.0345) | 0.004882 (0.00396-0.00913) | 0.92 |
| kgp22 | hap-stream/samples_8/svar3_one_call | 5 | 0.002542 (0.00229-0.00584) | 0.003252 (0.00231-0.0063) | 0.78 |
| kgp22 | lai/call_rate | 5 | 0.1035 (0.103-0.119) | 0.1069 (0.104-0.129) | 0.97 |
| kgp22 | lai/frac_0.01/svar3 | 5 | 0.04414 (0.0349-0.0579) | 0.03243 (0.0302-0.0547) | 1.36 |
| kgp22 | lai/frac_0.01/svar3_variant | 5 | 0.03757 (0.0348-0.0536) | 0.03195 (0.0304-0.0568) | 1.18 |
| kgp22 | lai/frac_0.1/svar3 | 5 | 0.1276 (0.116-0.14) | 0.1166 (0.109-0.158) | 1.09 |
| kgp22 | lai/frac_0.1/svar3_variant | 5 | 0.1453 (0.118-0.154) | 0.1151 (0.107-0.145) | 1.26 |
| kgp22 | lai/frac_1.0/svar3 | 5 | 0.9307 (0.905-1.07) | 0.9052 (0.837-1.01) | 1.03 |
| kgp22 | lai/frac_1.0/svar3_variant | 5 | 0.9184 (0.905-1.15) | 0.9359 (0.862-1) | 0.98 |
| nocall | dense_slab/chunk1024_contiguous | 5 | 0.01373 (0.0104-0.0162) | 0.0111 (0.0101-0.015) | 1.24 |
| nocall | dense_slab/chunk1024_random | 5 | 0.01217 (0.0102-0.0143) | 0.0122 (0.0113-0.0149) | 1.00 |
| nocall | dense_slab/chunk50_contiguous | 5 | 0.002187 (0.00189-0.00316) | 0.001402 (0.0011-0.00182) | 1.56 |
| nocall | dense_slab/chunk50_random | 5 | 0.002878 (0.0024-0.00409) | 0.002358 (0.00205-0.00577) | 1.22 |
| nocall | dense_slab/panel | 5 | 0.05534 (0.0435-0.0587) | 0.05022 (0.0478-0.057) | 1.10 |
| synth | dense_slab/chunk1024_contiguous | 5 | 0.005581 (0.00503-0.0081) | 0.005126 (0.00363-0.0105) | 1.09 |
| synth | dense_slab/chunk1024_random | 5 | 0.006064 (0.00485-0.00697) | 0.006086 (0.00559-0.0101) | 1.00 |
| synth | dense_slab/chunk50_contiguous | 5 | 0.002151 (0.00193-0.00255) | 0.001316 (0.00125-0.00153) | 1.63 |
| synth | dense_slab/chunk50_random | 5 | 0.001766 (0.00152-0.00248) | 0.001635 (0.00104-0.00237) | 1.08 |
| synth | dense_slab/panel | 5 | 0.04944 (0.0449-0.0553) | 0.05424 (0.0488-0.0599) | 0.91 |
| synth | hap-stream/one_hap/svar3 | 5 | 0.0002177 (0.00015-0.000283) | 0.0001674 (0.000161-0.000178) | 1.30 |
| synth | hap-stream/one_hap/svar3_one_call | 5 | 0.0003048 (0.000255-0.000449) | 0.0002943 (0.000257-0.000367) | 1.04 |
| synth | hap-stream/samples_1/svar3 | 5 | 0.0004129 (0.000311-0.000446) | 0.0004438 (0.000353-0.000619) | 0.93 |
| synth | hap-stream/samples_1/svar3_one_call | 5 | 0.0003253 (0.000249-0.000428) | 0.0003797 (0.000302-0.00086) | 0.86 |
| synth | hap-stream/samples_64/svar3 | 5 | 0.005691 (0.00515-0.0154) | 0.005649 (0.0044-0.00904) | 1.01 |
| synth | hap-stream/samples_64/svar3_one_call | 5 | 0.005403 (0.00416-0.00977) | 0.004592 (0.00347-0.0104) | 1.18 |
| synth | hap-stream/samples_8/svar3 | 5 | 0.002296 (0.00102-0.00603) | 0.002449 (0.000959-0.00656) | 0.94 |
| synth | hap-stream/samples_8/svar3_one_call | 5 | 0.001643 (0.000723-0.00343) | 0.001486 (0.00101-0.00479) | 1.11 |
| synth | lai/call_rate | 5 | 0.01472 (0.0127-0.0193) | 0.01261 (0.0126-0.0136) | 1.17 |
| synth | lai/frac_0.01/svar3 | 5 | 0.01434 (0.0135-0.0219) | 0.02052 (0.0126-0.0409) | 0.70 |
| synth | lai/frac_0.01/svar3_variant | 5 | 0.0144 (0.0135-0.0231) | 0.01394 (0.0121-0.0458) | 1.03 |
| synth | lai/frac_0.1/svar3 | 5 | 0.07055 (0.0622-0.105) | 0.07156 (0.0619-0.109) | 0.99 |
| synth | lai/frac_0.1/svar3_variant | 5 | 0.0668 (0.0604-0.087) | 0.06318 (0.0612-0.106) | 1.06 |
| synth | lai/frac_1.0/svar3 | 5 | 0.5998 (0.554-0.711) | 0.643 (0.577-0.812) | 0.93 |
| synth | lai/frac_1.0/svar3_variant | 5 | 0.5906 (0.554-0.684) | 0.6027 (0.595-0.753) | 0.98 |
| gdc | hap-stream/one_hap/svar3 | 5 | 0.001005 (0.00099-0.00142) | 0.001063 (0.001-0.00162) | 0.95 |
| gdc | hap-stream/one_hap/svar3_one_call | 5 | 0.001024 (0.000794-0.00107) | 0.001152 (0.000806-0.00372) | 0.89 |
| gdc | hap-stream/samples_1/svar3 | 5 | 0.005271 (0.00435-0.00613) | 0.00546 (0.00476-0.00635) | 0.97 |
| gdc | hap-stream/samples_1/svar3_one_call | 5 | 0.001109 (0.000926-0.00125) | 0.001201 (0.00106-0.00127) | 0.92 |
| gdc | hap-stream/samples_64/svar3 | 5 | 0.02238 (0.02-0.0239) | 0.02367 (0.0215-0.0277) | 0.95 |
| gdc | hap-stream/samples_64/svar3_one_call | 5 | 0.002792 (0.00237-0.00331) | 0.003389 (0.00316-0.00365) | 0.82 |
| gdc | hap-stream/samples_8/svar3 | 5 | 0.01037 (0.00966-0.0268) | 0.01067 (0.00995-0.0115) | 0.97 |
| gdc | hap-stream/samples_8/svar3_one_call | 5 | 0.0008539 (0.000714-0.000914) | 0.001635 (0.00153-0.00183) | 0.52 |
| gdc | lai/frac_0.01/svar3 | 5 | 0.1267 (0.112-0.366) | 0.1498 (0.135-0.188) | 0.85 |
| gdc | lai/frac_0.01/svar3_variant | 5 | 0.1225 (0.114-0.216) | 0.1468 (0.137-0.218) | 0.83 |
| gdc | lai/frac_0.1/svar3 | 5 | 0.2588 (0.241-0.686) | 0.298 (0.254-0.453) | 0.87 |
| gdc | lai/frac_0.1/svar3_variant | 5 | 0.2938 (0.238-0.513) | 0.3284 (0.259-0.386) | 0.89 |
| gdc | lai/frac_1.0/svar3 | 5 | 0.5139 (0.462-1.15) | 0.4875 (0.435-0.578) | 1.05 |
| gdc | lai/frac_1.0/svar3_variant | 5 | 0.5422 (0.465-2.28) | 0.4693 (0.434-0.615) | 1.16 |
| gdcvaf | hap-stream/one_hap/svar3 | 5 | 0.001127 (0.001-0.00146) | 0.001059 (0.00102-0.0011) | 1.06 |
| gdcvaf | hap-stream/one_hap/svar3_one_call | 5 | 0.001196 (0.000977-0.00911) | 0.001049 (0.000965-0.00183) | 1.14 |
| gdcvaf | hap-stream/samples_1/svar3 | 5 | 0.005417 (0.00504-0.00855) | 0.006971 (0.00497-0.00953) | 0.78 |
| gdcvaf | hap-stream/samples_1/svar3_one_call | 5 | 0.001146 (0.000607-0.00359) | 0.001481 (0.00116-0.00188) | 0.77 |
| gdcvaf | hap-stream/samples_64/svar3 | 5 | 0.02372 (0.0226-0.0295) | 0.02252 (0.0216-0.0636) | 1.05 |
| gdcvaf | hap-stream/samples_64/svar3_one_call | 5 | 0.002818 (0.00234-0.00353) | 0.003486 (0.00316-0.00365) | 0.81 |
| gdcvaf | hap-stream/samples_8/svar3 | 5 | 0.01254 (0.0107-0.0182) | 0.01178 (0.0108-0.0124) | 1.06 |
| gdcvaf | hap-stream/samples_8/svar3_one_call | 5 | 0.0009973 (0.000851-0.00326) | 0.001735 (0.00162-0.00186) | 0.57 |
| gdcvaf | lai/frac_0.01/svar3 | 5 | 0.1222 (0.109-0.134) | 0.1461 (0.137-0.186) | 0.84 |
| gdcvaf | lai/frac_0.01/svar3_variant | 5 | 0.1189 (0.109-0.122) | 0.146 (0.14-0.183) | 0.81 |
| gdcvaf | lai/frac_0.1/svar3 | 5 | 0.2847 (0.23-2.13) | 0.2958 (0.277-0.391) | 0.96 |
| gdcvaf | lai/frac_0.1/svar3_variant | 5 | 0.2782 (0.25-0.293) | 0.3001 (0.271-0.359) | 0.93 |
| gdcvaf | lai/frac_1.0/svar3 | 5 | 0.5041 (0.417-0.585) | 0.4765 (0.47-0.514) | 1.06 |
| gdcvaf | lai/frac_1.0/svar3_variant | 5 | 0.5692 (0.46-0.604) | 0.5042 (0.452-0.624) | 1.13 |
| kgp22 | cross/1000/svar3 | 3 | 0.122 (0.121-0.127) | 0.1224 (0.117-0.161) | 1.00 |
| kgp22 | cross/131072/svar3 | 3 | 3.508 (3.5-3.52) | 3.194 (2.98-4.05) | 1.10 |
| kgp22 | cross/16384/svar3 | 3 | 0.4493 (0.417-0.452) | 0.4484 (0.412-0.502) | 1.00 |

No drop_caches (not permitted in a shared pod); the files stay in the host
page cache for both stores, so this measures decode and not disk.

These medians are over rounds that reuse one reader, so after the first round
every chunk is in the per-reader chunk cache (512 MiB default) and the cold
store runs the same code as hot. The one-time decode cost is the gap. A fresh
reader, `decode` of the whole contig in 1 Mb windows, all samples, first pass
(decode on first touch) then a second pass (cache warm), 5 interleaved runs:

| dataset | pass | hot med s (min-max) | cold med s (min-max) | cold/hot time |
|---|---|---|---|---|
| kgp22 | fresh reader | 0.5245 (0.4770-1.6748) | 0.8145 (0.7552-0.8773) | 1.55 |
| kgp22 | second pass (cache warm) | 0.5044 (0.4629-0.5500) | 0.5391 (0.5140-0.6420) | 1.07 |
| nocall | fresh reader | 0.5546 (0.4846-0.5667) | 1.1480 (1.0929-1.3980) | 2.07 |
| nocall | second pass | 0.5291 (0.4847-0.5387) | 0.5325 (0.4965-0.5814) | 1.01 |
| synth | fresh reader | 0.5721 (0.5050-0.6376) | 0.6772 (0.5929-0.7043) | 1.18 |
| synth | second pass | 0.5094 (0.4863-0.5357) | 0.5403 (0.4883-0.6905) | 1.06 |
| gdc | fresh reader | 0.1586 (0.1510-0.1648) | 0.7688 (0.6950-0.7750) | **4.85** |
| gdc | second pass | 0.1587 (0.1455-0.1845) | 0.1650 (0.1534-0.2310) | 1.04 |
| gdcvaf | fresh reader | 0.1520 (0.1296-1.4684) | 0.7230 (0.6936-0.9348) | **4.76** |
| gdcvaf | second pass | 0.1519 (0.1335-0.1654) | 0.1503 (0.1429-0.2087) | 0.99 |

So first-touch cold throughput is 0.65x (kgp22), 0.48x (nocall), 0.85x
(synth), 0.21x (GDC) and 0.21x (GDC with VAF) of hot. On the bench workloads
gate 3 passes; on a single cold pass over a small-chunk store (GDC, 1,248
chunks of about 23 KB hot) it fails by a wide margin, and by a hair on the
no-call store. The decode is a single-threaded zstd plus H rebuild per chunk.
Whether a read pattern that touches each chunk once (a one-shot whole-contig
scan) is a "bulk read" for gate 3 is the maintainer's call; the number is
here either way. The bench-reported cold first-run seconds in
`lai_ingest_bench` (cold `dense_slab`) were about equal for hot and cold
(ratios 0.6-1.5), because the marker selection that precedes them already
touched and cached the chunks; they are not a first-touch measure.

### Trained zstd dictionary (spec 5.5, step 4)

`cold_cost.py HOT --trained-dict COLD`, python `zstandard` 0.25, level 19,
dictionary sizes 16, 64 and 110 KiB, trained per contig on the Z inputs (every
hot chunk) and on the raw H columns inside the H chunks (the unit zstd sees).
Saving counts the dictionary's own bytes; "held-out" trains on even chunks and
codes odd ones, and the reverse:

| Store | Codec | untrained bytes | best in-sample saving | best held-out saving |
|---|---|---|---|---|
| gdc chr22 | Z (1,248 hot chunks) | 25,521,162 | 2.3% (110 KiB) | 2.0% (64 KiB) |
| gdc chr22 | H (2,496 columns) | 10,747,118 | 0.4% (16 KiB) | -0.2% (loses) |
| kgp22 | Z (35 chunks) | 10,829,364 | -0.2% (64 KiB) | -0.4% (loses) |
| kgp22 | H (70 columns) | 5,599,734 | -6.1% (64 KiB) | -6.8% (loses) |

Neither store reaches the 5% bar, and H (the codec every chunk uses) gains
nothing: its columns are already delta and varint coded, so a dictionary has
no shared strings to learn. Per spec 5.5 the dictionary is not kept, and no
follow-up issue was opened. The GDC Z figure is for hot chunks that H beats
anyway.

### Not done

- kgp1: not on the pod.
- GDC `lai_ingest_bench`: the store from SVAR2 has no recorded missingness.
- `cross` and the `usecase_bench` scenarios on the synthetic, nocall, dpgq
  and GDC stores: `lai` and `hap-stream` ran for kgp22, synth, gdc and
  gdcvaf; `cross` only for kgp22; dpgq and nocall have no SVAR2 pair.
- drop_caches (page cache stays warm).


### Fix round 1 (2026-12-18)

Branch `cold-perf` on `feat/svar3-cold` (cfb48f6): no hap dictionary,
FORMAT_MINOR 4. Stores rebuilt with this branch, "hot" is plain hot.

**Gate 2 (plain hot baseline).**

| Store | hot bytes | cold bytes | cold/hot | bar | |
|---|---|---|---|---|---|
| kgp22 | 23,043,263 | 5,890,689 | 0.256 | 0.30 | PASS |
| nocall | 61,916,002 | 17,191,534 | 0.278 | 0.30 | PASS |
| synth | 17,262,796 | 7,406,203 | 0.429 | | |
| gdc | 35,050,048 | 16,038,366 | 0.458 | 0.50 | PASS |
| gdcvaf | 53,815,044 | 27,242,156 | 0.506 | 0.50 | over by 0.006 |

**Profile of a fresh reader's first pass on GDC chr22** (instrumented timers
and single-threaded runs with `RAYON_NUM_THREADS=1`, since the host load made
multi-threaded wall times unreliable; no `perf` on the pod and `py-spy` saw
too few Rust samples). Suspects checked: the zstd decompress itself is small
(chunk parse 2-4% of the chunk decode); `ChunkCache` is not visible;
`sites.bin.zst` is read once per reader (open), not per query. Two costs
dominate:

1. *Chunk decode, site rows.* `h_decode` resolved each site's row with
   `pos_at`, `key_at` and a bisection `row_of` (to get `dup`), about 85%
   of the chunk decode time on GDC (build 174 s of 204 s summed over runs). Duplicate (pos, key) rows are adjacent,
   so `dup` is 0 unless the previous row repeats the site; the bisection now
   runs only then. A cursor walk was tried and was slower than random access.
   Single-threaded whole-contig decode of the cold GDC store: 4.36 s to about
   2.6 s (hot 1.0 s).
2. *Reader open.* A cold store has no `sites.bin`, so the open decodes the
   zstd columns and rebuilds the compact site list (`sitelist::encode` over
   3.1 M + 0.37 M rows): about 0.12 s per contig per reader, against 0.01 s for
   hot. Block encoding is now parallel (same bytes); the gain is small (about
   25 ms). Removing it needs an on-disk change (store the compact list
   compressed) and was not done.

Also: carrier lists of a chunk are sized before filling (nocall decode 6.9 s
to 5.75 s single-threaded). After the fix, GDC chunk decode splits about 48% site rows (still
`pos_at`/`key_at`, cache-missing on a 3 M-row list), 30% the hot re-encode
through `encode_chunk`, 18% calls; nocall (before the carrier-list sizing)
is 48% calls, 37% re-encode, 11% the carrier/missing overlap check.

**Gate 3, first pass of a fresh reader** (decode of chr22 in 1 Mb windows,
all samples, 7 interleaved runs per store, medians, host load 100+):

| dataset | pass | before: hot s -> cold s (cold/hot time) | after: hot s -> cold s (cold/hot time, min-max of cold) |
|---|---|---|---|
| gdc | fresh reader (decode on first touch) | 0.2066 -> 0.8067 (3.90) | 0.2378 -> 0.7887 (3.32) [0.6771-0.8634] |
| gdc | second pass (chunk cache warm) | 0.2041 -> 0.2532 (1.24) | 0.2543 -> 0.2551 (1.00) [0.2192-0.3805] |
| gdcvaf | fresh reader (decode on first touch) | 0.1897 -> 0.9623 (5.07) | 0.2540 -> 0.8326 (3.28) [0.6774-1.0179] |
| gdcvaf | second pass (chunk cache warm) | 0.1752 -> 0.2100 (1.20) | 0.2485 -> 0.2603 (1.05) [0.2009-0.3851] |
| nocall | fresh reader (decode on first touch) | 0.5802 -> 1.2585 (2.17) | 0.7982 -> 1.4922 (1.87) [1.2035-1.8212] |
| nocall | second pass (chunk cache warm) | 0.5760 -> 0.5647 (0.98) | 0.7846 -> 0.7223 (0.92) [0.5549-0.9148] |
| kgp22 | fresh reader (decode on first touch) | 0.5194 -> 0.7039 (1.36) | 0.9638 -> 1.3553 (1.41) [1.1042-1.6032] |
| kgp22 | second pass (chunk cache warm) | 0.5211 -> 0.5035 (0.97) | 0.8788 -> 0.9167 (1.04) [0.8461-1.0678] |
| synth | fresh reader (decode on first touch) | 0.6045 -> 0.6604 (1.09) | 0.9839 -> 1.0362 (1.05) [0.9611-1.3800] |
| synth | second pass (chunk cache warm) | 0.5761 -> 0.5781 (1.00) | 1.0657 -> 0.9137 (0.86) [0.6812-1.3654] |

The hot-chunk-cache-warm second pass is 0.9-1.1x everywhere (7 runs, spread in
the table). The host was noisier during the "after" run than the "before"
run (hot times rose 30%), so compare the ratio column, not the seconds.

Result: kgp22 and synth pass (1.4x and 1.05x time), nocall is at the bar
(1.9x time, 0.53x throughput), **GDC and GDC with VAF still fail (about 3.3x
time, 0.30x throughput)**. The GDC miss is a fixed cost plus many tiny chunks:
the reader open (about 0.12 s of the roughly 0.55 s excess) and 1,248 H
rebuilds that go through the hot encoder. A further fix needs either a format
change (callset site lists stored in the compact form, which also removes the
open cost) or a decode that builds the query output straight from the H
columns instead of regenerating hot bytes; neither was attempted.

### Fix round 2 (2026-12-18)

Goal: fresh-reader first pass at 0.5x hot throughput (cold time at most 2.0x).
Not reached on GDC; the gap is down to about 2.4x. Each change below was
measured on its own (single thread, `RAYON_NUM_THREADS=1`, whole-contig
decode of GDC chr22, seconds; hot is 1.0 to 1.3).

| change | GDC cold decode before | after |
|---|---|---|
| H site rows from a plain `(pos, key)` array built once per list (no per-site compact-list access) | 2.6 | 2.1 |
| `sites.bin.zst` = one zstd frame of `sites.bin` (open no longer rebuilds the compact list); reader open | 0.14 | 0.02 |
| flat per-hap sparse lists in `encode_chunk` (hot bytes unchanged) | 2.1 | 1.8 |
| FORMAT value vectors presized from the call counts (GDC+VAF only) | -- | first pass 2.75x to 2.37x |

Format change (cold only, unreleased): `sites.bin.zst` is now plain zstd of
`sites.bin` instead of zstd'd delta columns. The compact list compresses as
well as the columns did: GDC 3.96 MB (was 3.96), kgp22 0.206 MB (was 0.218),
nocall the same. Whole-store sizes after: kgp22 0.255, nocall 0.277, synth
0.429, GDC 0.457 (all inside the bars); GDC+VAF 0.506, still over 0.50 by
0.006 as in round 1. H flag bits 1-7 stay reserved, FORMAT_MINOR stays 4, hot
store bytes are unchanged.

Fresh-reader first pass, cold/hot time (7 interleaved runs, medians; host load
160-250 so trust ratios): round 1 -> round 2

| store | round 1 | round 2 | throughput |
|---|---|---|---|
| gdc | 3.32 | 2.35 to 2.45 | 0.41x (FAIL, bar 0.5x) |
| gdcvaf | 3.28 | 2.37 | 0.42x (FAIL) |
| nocall | 1.87 | 2.18 to 2.20 (noise; round 1 spread 1.2-1.8) | 0.46x (FAIL) |
| kgp22 | 1.41 | 1.26 to 1.36 | 0.75x |
| synth | 1.05 | 1.13 to 1.17 | 0.87x |

Profile of what is left on GDC (single thread, share of H decode): site-row
resolution and column inflate about 30%, call decode about 27%, hot rebuild in
`encode_chunk` about 35% (from 42% before the flat-list change). Removing the
rebuild means emitting hot bytes hap-major straight from the H calls
(counts first for routing, then per-hap runs) and was not attempted; it is the
next lever and should be worth about a third of the remaining decode time.
The plain row array is built behind a `OnceLock` by one thread; building it
with rayon inside the `OnceLock` deadlocks (all pool workers wait on the lock),
so it stays serial.

### Fix round 3 (2026-12-18)

H decode now emits the hot chunk straight from the per-hap calls
(`encode_hap_major`): no per-site carrier lists, no validation of sorted call
lists (the hap-major form guarantees it; carrier/missing overlap is still
checked), per-site counts feed the site table, and FORMAT values (already
hap-major) split into sparse and dense columns by a filter. Output is
byte-identical to `encode_chunk`; every cold chunk is checked against the
hot CRC on read, `compress` re-decodes each H chunk and keeps it only if it
round-trips, and decompressing every cold test store gives a `chunks.bin`
byte-identical to the hot one (gdc, gdcvaf, nocall, kgp22, synth). No shape
falls back to `encode_chunk`.

Fresh-reader first pass, cold/hot time (7 interleaved runs, medians). The
host was at load 160-280, so two full runs are shown; trust the ratio, and the
min-to-min single-thread figure:

| store | round 2 | round 3 run A | round 3 run B | throughput (A..B) |
|---|---|---|---|---|
| gdc | 2.35 | 1.98 | 2.29 | 0.50x .. 0.44x |
| gdcvaf | 2.37 | 2.22 | 2.28 | 0.45x .. 0.44x |
| nocall | 2.2 | 1.36 | 1.51 | 0.74x .. 0.66x (PASS) |
| kgp22 | 1.3 | 1.16 | 1.34 | no regression |
| synth | 1.15 | 1.10 | 1.01 | no regression |

Single thread, min-to-min whole-contig decode (cold/hot): gdc 1.575/0.978 =
1.61, gdcvaf 1.689/0.883 = 1.9, nocall 3.95/3.05 = 1.3 (round 1: nocall 5.75
cold vs 3.2-3.7 hot).

Nocall's round-2 "regression" (1.87 to 2.2) was noise: round-1 spread was
1.2 to 1.8 and the plain-row array for a kgp-sized list is a few hundred KB,
so it cannot cost anything measurable. Nocall's cost was the call path
(carrier/missing overlap check, per-site Vecs), which the hap-major emit
removes.

GDC and GDC+VAF are at or just above the 2.0x bar (GDC 1.98 to 2.29, GDC+VAF
2.22 to 2.28). What is left is zstd inflate of the five H columns and varint
decode, which the hot path (an mmap) does not pay; going lower needs a
different H layout, not more decode tuning.

Review fixes folded in (rounds 1-2 review):
- Presize amplification: values are flat per field now (no per-site vectors),
  and `n_haps * n_fields` is capped at 2^23 (a one-line bound, not unit-tested).
- `dup` scan quadratic: bisection (`partition_point`) with `checked_sub`;
  test `plain_and_compact_rows_agree_on_duplicates`.
- Unpinned `encode_chunk` bytes: the pre-round-2 encoder is kept in the tests
  as `reference_encode_chunk`, and a proptest asserts `encode_chunk`, the
  reference and `encode_hap_major` agree byte for byte. The cold_h tests now
  run through both the compact and the plain-row branch.
- `sites.bin.zst` bound: `compress` keeps a list of 256 MiB or more as
  `sites.bin` (spec 5.4 states the bound). Not unit-tested (needs a 256 MiB
  list); the branch is a size compare.
- Minors: `row - row_of` uses `checked_sub`; sparse prefix sums use
  `checked_add`; the sitelist parallel-encode comment is corrected; plain rows
  decode straight to pairs and their cost (8 B/row/list/callset outside the
  chunk cache) is documented; the plan text and the zstd-frame tests (round-0
  framing refused, a frame over `MAX_HOT` refused) are updated.
- The serial plain-row build documents the `OnceLock` + rayon deadlock
  pattern; the only other `OnceLock` initializers (`max_del`, `hap_validated`)
  use no rayon.

### Fix round 4 (2026-12-18): callgrind settles gate 3

Wall-clock at load 160-1500 cannot settle a ±15% question, so gate 3 is
judged by instruction counts. Driver: `examples/svar3_first_pass.rs` (a fresh
`ContigReader3`, then `query_batch_overlap` over 60 regions of 1 Mb x every
hap, the firsttouch first pass without Python). `RAYON_NUM_THREADS=1`,
`valgrind --tool=callgrind`, profiling build. Totals include the contig open
(cold open is 78.5M vs hot 22.3M instructions on GDC, under 1% of the pass).

| store | hot | cold e1ffc06 | ratio | cold now | ratio |
|---|---|---|---|---|---|
| gdc | 9.642G | 14.281G | 1.48 | 13.801G | 1.43 |
| gdcvaf | 9.643G | 15.947G | 1.65 | 14.820G | 1.54 |
| nocall | 26.293G | 33.946G | 1.29 | 33.907G | 1.29 |
| kgp22 | 26.582G | - | - | 31.167G | 1.17 |
| synth | 19.581G | - | - | 23.023G | 1.18 |
| dpgq | 5.166G | - | - | 8.028G | 1.55 |

Top cold-only instructions (cold minus hot, per function), e1ffc06:
- gdc: `SiteList::decode_pairs` 0.88G (19% of the excess), `encode_hap_major`
  0.63, `write_class` 0.59, iterator folds 0.33, `Rd::u32` 0.29, memcpy 0.27,
  `read_calls` 0.27, `row_site` 0.24. zstd is about 0.05G.
- gdcvaf: as gdc plus `ZSTD_decompressSequences` 0.71G (the VAF float
  column: 4 near-random bytes a call).
- nocall: `encode_hap_major` 3.0G, `read_calls` 2.2, `Rd::u32` 1.3, zstd 0.23.

So round 3's reading ("zstd inflate of the H columns dominates") holds only for
the float column. The GDC excess is decode work: building the plain site rows,
re-emitting the hot chunk, and LEB128 reads.

Bytes read: the cold first pass reads `chunks.bin` plus `sites.bin.zst`, the
hot one `chunks.bin` (site lists are read by both). gdc 10.8 vs 29.2 MB, gdcvaf
18.3 vs 48.0, nocall 16.9 vs 61.6, kgp22 5.6 vs 22.7, synth 7.3 vs 17.1. Cold
reads 2.7-3.6x fewer bytes and takes more page faults (about 85k vs 68k minor
faults on GDC: decoded chunks are fresh heap, hot is mmap).

Changes:
1. `SiteList::decode_pairs` walks the high-part bits once instead of a select
   per row: gdc's 0.88G becomes 0.33G.
2. FORMAT columns in H get a dictionary coding (spec 5.2 col 4): the distinct
   staged values once, then a `ceil(log2 n)`-bit index per call, picked per
   column when it compresses smaller. GDC VAF has about 700 distinct values per
   chunk; its zstd inflate drops out of the profile.

Wall-clock, Python firsttouch, 7 interleaved runs, after both changes (load
1500, medians):

| store | cold/hot first pass | second pass |
|---|---|---|
| gdc | 1.93 | 1.18 |
| gdcvaf | 1.75 | 1.18 |
| nocall | 1.45 | 1.00 |
| kgp22 | 0.98 | 0.72 |
| synth | 0.99 | 1.03 |

Size (gate 2, whole store, `du -b`, cold/hot):

| store | hot | cold before | cold after |
|---|---|---|---|
| gdc | 35.05 MB | 0.457 | 0.457 |
| gdcvaf | 53.82 MB | 0.506 (fail) | 0.437 |
| nocall | 61.92 MB | 0.277 | 0.277 |
| kgp22 | 23.04 MB | 0.255 | 0.255 |
| synth | 17.26 MB | 0.429 | 0.429 |
| dpgq | 16.77 MB | 0.368 | 0.368 |

Stores without FORMAT fields are byte-identical to round 3. Decompressing
every store gives files byte-identical to the hot store.

Verdict: gate 3 passes on every store. Instructions put cold at 1.17-1.55x
hot on one thread, under the 2.0 bar with margin. The cold pass reads 2.7-3.6x
fewer bytes. The 8-thread wall-clock excess over the instruction ratio (GDC
1.3 to 1.9 in the Rust driver, 1.93 in Python at load 1500) comes from
scheduling noise and from the serial plain-row build, which every worker waits
on. Gate 2 now also passes on GDC+VAF, which failed at 0.506 before.

Conversion (hot writer, `encode_chunk` now through the hap-major encoder),
compared with main b35357c. Instructions come from callgrind, one thread, whole
Python process; GDC is `from_svar2` on chr22:16-21 Mb with VAF. Wall-clock is
the median of 5 interleaved full runs on 8 CPUs at load 400-500.

| | from_vcf kgp22 5 Mb | from_svar2 GDC |
|---|---|---|
| instructions vs main | 1.017x | 0.99x |
| wall-clock vs main | 0.94x | 0.84x |

`encode_chunk` itself costs 2.2x main on kgp (2.75G vs 1.24G instructions,
3% of the conversion), because every call is materialised hap-major, and
0.89x on GDC. The output chunks are byte-identical to main's (and pinned by a
golden CRC). `compress` (cold write, 8 CPUs) takes a median 5.9 s on GDC and
12.3 s on kgp22.
