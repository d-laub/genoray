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
| Size ≤1.25× SVAR2 | 1kGP-like 0.965×; biobank-width 1.443× | PASS on 1kGP-like, **FAIL on biobank-width** |
| ≤3 distinct 4 KB pages per occupied tile per (region, hap), cold | 1kGP-like 146 mean, 167 max; biobank-width 16.4 mean, 19 max | **FAIL** |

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
