# SVAR3 cold tier: per-chunk compression that keeps every read working

Status: design, not yet implemented.
Parent: `docs/superpowers/specs/2026-12-03-svar3-design.md` ("parent §N").
Cost models: `scripts/bench_svar3/cold_cost.py`
(real store bytes and PBWT streams) and
`scripts/bench_svar3/site_codec_cost.py` (column-wise site codecs).

Calls marked **[call]** were made while writing this spec, not decided by the
maintainer. Change them freely.

## 1. Why

The hot layout is built for one access pattern: random (region, haplotype)
reads at a few pages each (GVL). It pays for that in bytes: fixed widths, no
entropy coding, site metadata repeated per block. Many stores are mostly read
in bulk instead: GWAS and PCA scans, local-ancestry inference over all
haplotypes of a region (`dense_slab`), allele-frequency and LD passes, and
archives. Those reads touch every haplotype of a region anyway, so decoding a
whole chunk costs them nothing extra, and they can trade random-read speed
for size.

The parent spec left "an optional cold-storage layer" for later (parent §2,
non-goals). This spec defines it.

## 2. Goals, non-goals, anti-goals

**Goals**

1. Every public read works on a cold store with identical results: `decode`
   (with `missing=True`), `region_counts`, `region_ilen`, `dense_slab`,
   `call_rate`, `ilen_prefix`, `write_view`, `verify`.
2. Whole-store size at most **0.30×** hot on real kgp22 and kgp1, and at most
   **0.50×** hot on real GDC chr22 **[call]**, measured on written stores.
   The models give 0.23× and 0.41× (section 3).
3. Full-contig bulk throughput (`dense_slab` over all haplotypes, and
   `region_counts` over all samples) at least **0.5×** hot on kgp22, cold page
   cache **[call]**. Unmeasured; the gate decides whether the tier ships.
4. Cold is per chunk: one store may mix hot and cold chunks. Appends stay
   append-only (they write hot chunks, section 6).
5. Decoding a cold chunk is checked by the chunk's existing CRC-32.

**Non-goals**

- Fast single-haplotype random reads on cold chunks. They work (goal 1), but
  each touched chunk decodes whole. Keep GVL training data hot.
- GPU decode (nvCOMP and the like). CPU decodes; the decoded chunk is the
  same bytes the GPU path already reads.
- Cross-chunk or cross-block sharing. Chunks stay independent so decode
  parallelizes and appends stay local.

**Anti-goals**

- A cold store whose reads differ from the hot store it came from by even one
  call, missing call or field value.
- A codec chosen by anything but measured size: the writer picks the smallest
  valid encoding per chunk.

## 3. Measurements

Two real stores, built by this repo's writer:

- **1kGP slice**: `SparseVar3.from_vcf` on 1kGP chr22:20-25 Mb, phased,
  biallelic: 147,664 sites, 6,404 haplotypes, 40.1 M carrier calls, 35
  chunks. Store 23.04 MB.
- **GDC chr22**: `SparseVar3.from_svar2` from `gdc_wgs_DR45.svar2`, genotype
  only (`fields=[]`): 3,459,728 sites, 16,007 samples, 5.75 M calls,
  somatic, `missingness="unknown"`. Store 35.05 MB (SVAR2: 31.4 MB).

Whole-store size, cold vs hot (each includes every file of the store):

| Codec | 1kGP slice | GDC chr22 |
|---|---|---|
| Hot (today) | 23.04 MB (1.00×) | 35.05 MB (1.00×) |
| **Z**: zstd-19 over each hot chunk, and over each other file | 10.89 MB (0.47×) | 29.88 MB (0.85×) |
| **H**: per haplotype, deltas into the contig site list; zstd per column | **5.38 MB (0.23×)** | **14.42 MB (0.41×)** |
| **P**: PBWT run lengths + zstd (carriers) + site list | ~5.1 MB (~0.22×) | not run |
| xz-9 over each hot chunk, for reference | 0.45× of chunk bytes | 0.87× of chunk bytes |

By section, on the hot stores (zstd-19, `cold_cost.py`):

| Section | 1kGP slice | GDC chr22 |
|---|---|---|
| `hap_runs` | 20.44 → 8.73 MB (0.43×) | 9.12 → 9.13 MB (1.00×) |
| `site_table` | 2.15 → 1.80 MB (0.84×) | **17.76 → 14.09 MB (0.79×)** |
| `hap_index` | 0.07 → 0.07 MB | 1.98 → 1.84 MB (0.93×) |
| other files (callset site list, long alleles, `meta.json`) | 0.30 → 0.21 MB | 5.83 → 4.36 MB (0.75×) |

What the numbers say:

- **General compression alone works only where haplotypes repeat.** On GDC the
  carrier lists are incompressible (1.00×) and the per-block site table, which
  repeats every site's position and allele in each block that calls it, is
  most of the store. Z barely helps there.
- **H wins on both.** On GDC it stores each call once as a small delta into a
  site list kept once per contig. On 1kGP, zstd's long-range matching finds
  the repeated delta sequences of haplotypes that share a stretch, which is
  the same sharing PBWT exploits, so H lands within ~5% of
  PBWT without a permutation.
- The PBWT row counts carriers plus the contig site list but
  not each chunk's site membership, so they are slightly optimistic.
- Site-major columns with the site list referenced (`ref` in
  `site_codec_cost.py`) tie H on GDC (14.01 MB) and lose on 1kGP (8.38 MB).
  Not pursued.

Not measured: decode throughput of any codec, stores with FORMAT fields,
stores with no-calls, biobank width, zstd trained dictionaries (section 5.5).

## 4. Data model

Nothing above the chunk changes: contigs, tiles, blocks, callsets and their
site lists, `ilen_prefix`, `meta.json` semantics.

A **cold chunk** is an encoding of a hot chunk's exact bytes. Each codec is a
bijection onto hot SV3C bytes: the decoder rebuilds the hot chunk, so every reader after that is today's reader.

- The hot encoder is deterministic (parent: same input, same bytes at any
  thread count). H and P store the chunk's content (sites, carriers, missing
  calls, field values) and rebuild the bytes by running the hot encoder on it,
  routing included.
- `chunk_crc32.bin` keeps meaning the CRC-32 of the **hot** bytes. A cold read
  rebuilds the chunk and, with `verify_checksums=True` or `verify()`, checks
  it. That checks the codec, not only the disk.

## 5. Codecs

One codec byte per chunk. The writer encodes each chunk with every enabled
codec and keeps the smallest; ties go to the lower id.

| id | name | content |
|---|---|---|
| 0 | hot | today's bytes, uncompressed |
| 1 | Z | zstd of the hot bytes |
| 2 | H | hap-major call lists (5.2) |
| 3 | P | PBWT carrier columns (5.3) |

### 5.1 Z

`zstd(hot bytes)`, level 19 **[call]**. Simplest, and the right codec where
haplotypes repeat inside a chunk's bit layout (1kGP `hap_runs` 0.43×).

### 5.2 H: hap-major call lists

Per chunk, columns, each zstd'd separately (column order fixed):

1. **Chunk sites**: the chunk's sites as ascending rows of the callset's site
   list per class (SNP, indel): LEB128 deltas. Continuation rows (parent §5.6)
   as their own short list of rows.
2. **Calls**: per haplotype of the block, the number of carrier calls (LEB128),
   then their local site indices as LEB128 deltas, first one absolute.
3. **Missing**: the same shape for missing calls. Absent when the chunk has
   none (one flag bit).
4. **Fields**: per FORMAT field, one staged value per carrier call in column
   2's order (the hot `fields` section also stores values for carrier calls
   only, parent §5.7), zstd'd. A leading byte names the coding, and the
   writer keeps whichever compresses smaller (ties: plain): **plain** (0;
   int as zigzag LEB128, float as its 4 little-endian bytes) or
   **dictionary** (1; LEB128 count of distinct values, the distinct staged
   values ascending as LEB128 deltas, the first delta taken from 0, then each
   call's index into them in `ceil(log2(count))` bits, LSB-first,
   zero-padded to a byte). Dictionary entries are the staged `u32` bit
   patterns (an int's raw i32 bits, not zigzag; a float's f32 bits). With no
   carrier calls the column is empty, with no coding byte. GDC's VAF has
   about 700 distinct values per chunk: the dictionary cuts its column from
   11.2 to 7.5 MB on chr22 and decodes without inflating 4 bytes a call
   (fix round 4). The decoder bounds calls × fields by the raw-size cap, since
   a one-value dictionary codes a call in 0 bits.

Everything else in the hot chunk (`pos_off`, `key`, `del_len`, `dup`,
counts, sub-index, `max_del`, `cont_reach`, routing) is derived from the
callset site list and these columns by the hot encoder.

The H header has a flags byte. Bit 0 flags a missing column; bits 1-7 are **reserved
for a future hot coding**: the encoder writes them as 0 and the decoder
returns a corruption error if any is set.

The model measured contig-level site ids instead of column 1 plus local
indices; the builder confirms the size on written stores.

### 5.3 P: PBWT carrier columns

Per chunk: column 1 and 3 as in H, then the carrier matrix in site order
(SNP class, then indel), each site's column of the block's haplotypes in PBWT
order as LEB128 run lengths (first value: the bit of the first run), zstd'd.
The order starts as the identity at the chunk's first site, so no
checkpoints: a cold chunk decodes whole. Field columns as in H, in site-major
call order.

Missing calls stay in column 3; PBWT here is binary.

**Phase gate**: P ships only if it saves at least **10%** of whole-store size
over the best of {Z, H} on kgp22 or kgp1 **[call]**. The model puts it at about
5% below H on the 1kGP slice, so it may not.

### 5.4 Store-level files

The callset site lists (`callsets/*/{snp,indel}/sites.bin`), long alleles and
`meta.json` are small on 1kGP and 5.83 MB on GDC. On a cold store, each site
list is stored as one zstd frame of the compact `sites.bin` bytes in
`sites.bin.zst` **[call]**, and readers decompress it into memory on open (no
rebuild; it is no larger than zstd'd delta columns). A list of 256 MiB or
more (the decoder's `MAX_HOT` bound) stays `sites.bin`. The
other files stay as they are.

### 5.5 Trained zstd dictionaries

GDC chunks are small (about 23 KB of hot bytes on average, 1,248 chunks), where zstd
without a dictionary is weak. A per-contig dictionary trained on the
contig's own chunks, stored as `zstd_dict.bin`, may cut Z and H further.
Measure during phase 1 and keep only if it saves at least 5% **[call]**.

## 6. Format

- Per contig, `chunk_codec.bin`: one u8 per chunk, aligned with
  `chunk_offset.bin`. Absent means all chunks are hot.
- `chunk_offset.bin` and `chunk_len.bin` address the **stored** (cold) bytes.
  `chunk_crc32.bin` covers the **hot** bytes (section 4).
- New required feature `cold_chunks` (parent §6.1), declared iff any chunk's
  codec is not 0 or any `sites.bin.zst` exists. Older readers refuse such a
  store by name.
- `format_minor`: 4 (the value after 3, the SVAR3 phasing record).
- `append` writes hot chunks (codec 0) into a cold store, so the store becomes
  mixed. Compressing again recompresses only hot chunks.
- `concat`, `subset_contigs`, `split_by_contig` copy chunk bytes and codec
  bytes as they are. `write_view` re-tiles, so it writes hot chunks; it can
  then be compressed.

## 7. Read path

1. Resolve chunks as today.
2. Codec 0: read the mapped bytes as today. Otherwise decode the chunk into a
   cache of decoded chunks, one per `SparseVar3` and shared by all its
   contig readers (keyed by (contig reader, chunk row)), bounded in bytes.
3. Run today's reader on the decoded bytes.

The cache size is an explicit constructor argument, `SparseVar3(path, *,
chunk_cache: int | str = "512MiB")` **[call]**, never an environment
variable. The budget is store-wide, not per contig. It also covers the
expanded (plain-row) site lists the H decoder reads (8 bytes per site row):

- Plain rows, resident plus builds in flight, are capped at half the budget
  (the plain share); decoded chunks use the rest and never evict plain rows.
  Hap-dictionary pattern masks (one entry per window, keyed `(owner, row,
  window)`) are charged to the same share: they evict each other least
  recently used, give way to plain lists, and never evict plain rows or
  chunks; a miss recomputes them, so there is no demand tracking.
  Plain lists evict each other least recently used (a genome-wide pass
  recycles them across contigs).
- Plain rows are kept per **tile window**, not per contig list: the rows of
  `[tile_start - lookback, tile_end)` of one callset and class, keyed
  `(owner, list, tile)`. `lookback` is the longest deletion (at most one
  tile), the furthest back a continuation row can start; a row outside the
  window (a longer deletion) is read from the compact list, so a window never
  changes the decoded bytes. A window is ~0.9 MB on a 1 Mb tile of GDC chr1
  (~3 MB at 1M samples), built in ~2 ms, so a contig list of any size (a
  biobank chromosome is ~1 GB of plain rows) still gets plain rows.
- A window is built by one task at a time, outside the cache lock (and without
  rayon, see the reader's deadlock note), its bytes reserved against the
  plain share first. A task that wants a window being built waits for it (a
  build is milliseconds, and every block of the tile wants the same rows; the
  builder never needs the rayon pool). So the transient build memory is inside
  the budget: chunks + plain rows + builds in flight <= the budget.
- The H decoder reads the compact list instead of building a window when the
  window is over the plain share or when in-flight builds hold the share.
- Rebuilds are admitted by demand. A window is built on first use. An evicted
  window that fits beside the resident ones is rebuilt at once. Otherwise
  each chunk decoded against its compact form adds the chunk's stored bytes
  to the window's demand; when the demand reaches `REBUILD_DEMAND` (1) times
  the window's plain bytes, it is rebuilt, evicting the least recently used
  windows, and its demand restarts at its next eviction. Without admission a
  scan that outruns the share rebuilds a window per chunk (+47% CPU on GDC
  chr1, block-major and random scans, 8 threads); with 1 it reads like
  compact there, and a moving working set regains plain rows after ~54 chunk
  reads (16 waited ~680, 25% more CPU). Break-even from the measured costs
  (build ~2 ns per plain byte, compact penalty ~22 ns per stored byte) is
  ~0.1x. Rebuilt bytes x 1 <= demand.

`with_fields` builds a new `SparseVar3` with its own cache of the same
budget (not shared with the parent). Each concurrent query task additionally
pins up to 64 decoded chunks past eviction. Batch reads (`decode`, `dense_slab`, `region_counts` over many
regions) decode the chunks they need in parallel, one task per chunk.

## 8. Compressed-domain kernels (phase 3)

Bulk reads that only need aggregates do not need hot bytes:

- **Allele counts and call rate per site** (`region_counts` summed over
  samples, `call_rate`): from H, count call deltas per site; from P, sum the
  1-runs. No rebuild.

These add no format. Genotype-by-vector kernels (GWAS score tests, PCA
iterations) over a future hot haplotype-sharing coding are future work and not
part of this spec.

## 9. Public API

- `SparseVar3.compress(output, *, codecs=("Z", "H"), level=19, overwrite=False,
  threads=None) -> Path` writes a cold copy of the store. `codecs` lists the
  codecs the writer may choose from (hot is always allowed).
- `SparseVar3.decompress(output, *, overwrite=False, threads=None) -> Path`
  writes the hot copy.
- `SparseVar3(path, *, chunk_cache=...)`: section 7.
- `SparseVar3.storage -> Literal["hot", "cold", "mixed"]`.
- CLI: `genoray compress svar3` and `genoray decompress svar3`.

All are public, so the implementing PR updates `skills/genoray/SKILL.md`
(SparseVar3 quick reference, plus the format-versions note for
`cold_chunks`).

**[call]**: separate `compress` / `decompress` methods rather than a flag on
`write_view`, because `write_view` re-tiles and takes regions and samples,
while compression is a whole-store byte transform.

## 10. Phases and gates

1. **Container + Z + H + site lists**: section 6 format, section 7 read path,
   `compress` / `decompress`, `verify`. Gates: goal 1 (bit-identical reads on
   the SVAR3 test corpus, plus a proptest that round-trips random chunks
   through every codec and compares hot bytes), goal 2, goal 3. Also measure
   the trained dictionary (5.5).
2. **P**: gate in 5.3.
3. **Compressed-domain kernels**: gate in section 8.

Benches: `size_report.py` and `cold_cost.py` on kgp22, kgp1, GDC chr22,
biobank-width synthetic, and one store with FORMAT fields (DP+GQ, and GDC
with VAF) and one with no-calls. Throughput: `read_bench.py`,
`usecase_bench.py` (`lai`, `hap-stream`, `cross`), `lai_ingest_bench.py`, hot
and cold, cold page cache.

## 11. Left to the builder

- Whether H's column 2 needs a per-haplotype offset table so a single-
  haplotype read can skip decoding the others' lists (an optimization of the
  non-goal; only if cheap).
- zstd frame layout (one frame per column, or one frame with a column index).
- Cache eviction policy.
