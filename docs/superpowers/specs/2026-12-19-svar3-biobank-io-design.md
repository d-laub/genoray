# SVAR3 biobank-scale I/O pass (1M WGS samples)

Date: 2026-12-19. Issues: #249 (writer reader starvation + straggler barrier), #241 (cold-tier follow-ups).

## Intent

Make SVAR3 conversion and reads practical at biobank width: 500k–1M diploid
samples (1–2M haplotypes, ~2,000 blocks at `block_size=1024`), one joint-called
VCF/BCF per chromosome, stores of 100s of GB per chromosome, frequently read
cold from network storage. Consumers: gvl (region × sample batches, site-id
batches), cuevo (whole-contig hap-major streams via `dense_slab`), GWAS-style
tile streams, sample-subset reads.

## Goals / non-goals / anti-goals

- Goal: chr22 at 1M samples converts in well under an hour on a 120-core host
  (today: ~63 h estimated, reader-bound at 8 readers).
- Goal: cold gvl batches and tile streams within a small factor of hot.
- Goal: open cost and per-process reader state independent of sample count
  beyond one meta parse.
- Non-goal: on-disk format changes (every measured bottleneck is upstream of
  the format). A shared per-tile site table (2.8× less subset I/O, ~20 %
  smaller stores) is deferred to a separate spec issue.
- Non-goal: `from_vcf_list` over 1M single-sample files and a native PGEN
  decoder — separate issues.
- Anti-goals: non-deterministic output (stores must be byte-identical across
  thread counts, chunk sizes, presence representation, I/O mode); a soft
  memory bound; behavior-changing env vars.

## Measured picture (planner reports, host under load 130–500)

Write, per record at 1M samples: inflate 4 ms, htslib `vcf_parse` 21 ms,
genoray reader post-processing ~50 ms (int8→int32 widening, per-sample slices,
dense grid packing); serial `Tiler::push` 0.5 ms/variant (reads every word of
two 250 KB grid rows) → 2.8 h serial floor at chr22; encode 3 %. Planner
charges 500 KB/variant × fixed 25k chunk → `reader_workers=8` regardless of
cores. Units are equal-bp, ~38 min each at 1M, and the 8-chunk backlog is
smaller than one unit, so a slow head unit parks every other worker.

Read: cold page faults dominate. GDC chr1 on NFS, 256 random (100 kb, sample)
pairs: `MADV_RANDOM` 1.17–1.43 s at 1 thread (≈1,700 serial faults);
`MADV_NORMAL` reads 8× the bytes; WILLNEED on the needed spans: 80 ms. Tile
streams: 3.1–3.5 s cold vs 1.23 s with two-tile-ahead WILLNEED. Open: 1M-name
`meta.json` (19 MB) parsed once in Python plus once per contig reader in Rust
(~2.7 s, 475 MB per process over 25 contigs); ~26 B/row eager per-reader
state (~157 MB per process genome-wide at 1 Mb tiles). Cold tier: the plain
site-row cache is contig-wide (8 B/row), so lists over ~33.5M rows never fit
the `chunk_cache/2` share and H decode always takes the slow compact path.
#241: hardening/tests/docs all landed in #245; only the two measurements
remain, and they need an idle host.

## Approaches considered

1. Tune knobs only (expose `Tuning`, more readers). Cheap, ~5–11× from
   parallelism, but leaves the 2.8 h serial Tiler floor and 76 ms/record
   reader cost. Insufficient alone.
2. **Remove each bottleneck in pipeline order, keep the format (chosen).**
   Tuning + width-aware chunk sizing, a fast GT decode, sparse presence into
   the Tiler, byte-balanced units; on the read side explicit prefetch under
   `MADV_RANDOM`, shared meta, compact per-reader state, tile-windowed plain
   rows. Each is independently verifiable by byte-identical output.
3. Format change (shared per-tile site table / Elias-Fano refs). Real I/O win
   for subset reads but touches writer, H, dict and spec; deferred to a spec
   spike after this pass.

## Tasks (one implementer each, own worktree, merged into `perf/svar3-biobank-io`)

- W1 Tuning on SVAR3 writers + width-aware chunk sizing + unit span floor (#249.1).
- W2 Fast GT decode: raw-line SWAR scan for `GT`-only text VCF emitting
  `Calls::Sparse`, per-record htslib fallback; int8 BCF GT fast path.
- W3 Sparse presence for SVAR3: reader threads build `HapSet`s, no `BitGrid3`,
  chunks closed at a byte cap; `approx_bytes` counts real payload.
- W4 Byte-balanced shard units (index virtual offsets) + backlog sized to
  ≥ `w ×` unit output inside `memory_fits` (#249.2).
- R1 Explicit `io` mode (prefetch default under `MADV_RANDOM`) for batch
  queries and tile streams; WILLNEED planning with a byte budget.
- R2 Open-time: one `Meta3` parse shared by all contig readers, lazy name
  index, bitset per-row state, lazy `hap_validated`.
- R3 Cold tier: tile-windowed plain rows; re-derive `REBUILD_DEMAND`; run the
  #241 measurements only if the host is idle (else report and leave open).

## Decided

- No `FORMAT_MINOR` bump. All new knobs are explicit arguments recorded at the
  call site. Public API changes update `skills/genoray/SKILL.md`.
- `OpenOptions3` gains fields only behind a constructor / `#[non_exhaustive]`
  so gvl keeps compiling; gvl gets pinged on signature changes.

## Left to the builders

Exact thresholds (prefetch K and byte budget, chunk byte cap, units per
worker) are chosen by measurement and recorded in the PR.
