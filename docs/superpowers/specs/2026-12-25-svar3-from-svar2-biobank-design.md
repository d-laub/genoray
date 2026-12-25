# `SparseVar3.from_svar2` at biobank scale: direct block encoder

Status: design and plan, not implemented. Base commit 99e0d3d.

Labels used throughout: **[M]** measured on this pod for this design, **[B]** the
given baseline, **[E]** estimate, **[A]** argued from reading the code, not run.

## 1. Result in brief

Replace the cohort-wide heap merge with a direct, hap-major path. For a **band**
of consecutive tiles:

1. **Gather** (parallel over blocks): copy each haplotype's var_key slice.
2. **Resolve** (small, mostly serial): settle everything that needs the whole
   cohort, which is duplicate ordinals, long-allele rows and the site list.
3. **Encode** (parallel over block x tile): build each chunk from the gathered
   calls plus the block's dense bits, with a much cheaper dictionary planner.
4. **Write** chunks in (tile, block) order with parallel `pwrite`.

A SNP-only prototype of steps 1 and 3 produced **byte-identical chunks** for all
1,954 chunks of `n1M_1Mb` and all 196 of `n100k_1Mb` [M].

| Input | Old path | Prototype (see limits below) |
|---|---|---|
| 1M samples, 1 Mb, unlinked synthetic, 8 CPUs | 74.8 s wall, 122.4 CPU-s [B] | 2.0 s wall, 16.0 CPU-s [M] |
| same, 1 CPU / 16 CPUs | not run | 9.8 s / 1.22 s wall [M] |
| 100k samples, 3 Mb, WGS density with indels, 8 CPUs | 45.2 s wall, 75.1 CPU-s [M] | 1.14 s wall, 6.2 CPU-s, **SNPs only** [M] |

Limits of the prototype numbers: they exclude opening the store, writing
`chunks.bin`, the site list, indels, INFO and FORMAT. The input was in page
cache. A "CPU" is a hardware thread (2 per core), on a pod other jobs were using.

## 2. Measurements behind the choices

Prototype source: `/root/bbproto/src/src/svar3/proto.rs` (outside the repo, on
ephemeral disk). It is a reference for the kernels, not code to merge.

### 2.1 Time per chunk, 1024 haps x 1 Mb [M]

| Stage (ms/chunk) | n1M, 1 CPU | n1M, 8 CPUs | n1M, 16 CPUs | w100k, 1 CPU | w100k, 8 CPUs |
|---|---|---|---|---|---|
| gather var_key + dense bits | 0.17 | 0.28 | 0.30 | 0.40 | 0.58 |
| site map + merge to CSR | 1.31 | 2.36 | 2.38 | 2.72 | 4.46 |
| legacy cost | 0.04 | 0.07 | 0.10 | 0.09 | 0.12 |
| dictionary planning | 1.97 | 3.30 | 4.86 | 2.76 | 4.47 |
| encode | 1.43 | 2.15 | 2.18 | 0.49 | 0.81 |
| CRC | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |

The existing encoder on the same chunks, 8 CPUs, sampled: `choose_coding`
21.8 ms and `encode_chunk_with` 6.0 ms (n1M); about 19.8 and 10.6 ms (w100k)
[M]. Dictionary planning is therefore the largest encoder cost, and it slows
down as threads share cache.

### 2.2 The hap dictionary matters on real-looking data [M]

* `n1M_1Mb` haplotypes are unlinked: the dictionary costs 2.6x legacy, so no
  chunk uses it. This corpus overstates output size and hides dictionary cost.
* `w100k` (coalescent, linked): the dictionary costs 0.39-0.41x legacy and
  every chunk uses it.

Tune on both. Neither alone represents the workload.

### 2.3 Record order within a position [M]

| Store, class | var_key calls | calls sharing a hap and position | of those, key descending | dense rows out of key order |
|---|---|---|---|---|
| w2k chr1 indel | 686,863 | 14,278 | 6,101 | 57 |
| w100k indel | 1,285,979 | 2,804 | 727 | 3 |
| w2k chr1 / w100k SNP | 2.5M / 16.6M | 0 | 0 | 2 / 5 |

No atom appeared twice in dense, or in both dense and var_key. The generator
adds same-position indels on purpose, so the rates are not real-data rates. The
point stands: **out-of-order indels are common enough that "encode first, repair
if wrong" would re-encode almost every tile.** The design resolves them first.

### 2.4 I/O access patterns [M]

16 GiB file, 2^20 haps, 16 KiB column stride, reading one small slice per hap:

| Pattern, 16 threads | Cost |
|---|---|
| mmap, page cache warm, 64 B / 4 KiB slice | 0.9 / 1.4 us per hap |
| pread, warm, 64 B / 4 KiB slice | 2.0 / 7.3 us per hap |
| mmap warm + `MADV_DONTNEED` per block | 1.3 / 1.6 us per hap |
| cold, per-hap 4 KiB pread | 5.6 s total |
| cold, mmap read-around, or whole block ranges | 1.6 s total (10.7 GB/s) |

mmap wins. Cold, streaming whole block ranges beats one read per hap until the
column stride reaches about 57 KiB (derived from the last two rows).

### 2.5 Site list [M]

`sitelist::encode` takes 0.69 s for 100M rows on 8 CPUs. Peak RSS was 1.49 GB,
0.8 GB of it the input columns. CPU is fine; memory needs streaming at 250M rows.

## 3. Approaches considered

| Approach | Verdict |
|---|---|
| A. Shard the heap merge by position range | Rejected. Each shard still transposes to variant order and back, and each needs 2M cursors. It parallelises the waste. |
| B. Direct (tile, block) with a contig-wide pre-pass for ordinals and LUT rows | Rejected. Reads the indel columns twice, and SNP order violations still need a repair path. |
| C. Direct, optimistic, re-encode on violation | Rejected by 2.3. |
| D. Whole contig block by block, spill, then reorder | Best read pattern, but writes all of `chunks.bin` twice. It is the limit of E with one band. |
| **E. Direct, banded: gather, resolve, encode, write** | **Chosen.** One code path, no repair, band length set by memory. |

Corrections to the starting hypothesis:

* Dense genotypes are **hap-major** on disk (`hap * n_dense + col`), so no bit
  transpose is needed. They have the same strided access problem as var_key.
* The site list is not the only cross-block state. Duplicate ordinals and
  long-allele row numbers also need the cohort.

## 4. Algorithm

Terms: `H` output haps, `T` tile size, tile `t` covers `[tT, (t+1)T)`, a block
is a `(lo, hi)` range of output haps, `key2` is an SVAR2 key, `key3` the SVAR3
key. `key3 == key2` except for long insertions, whose LUT row is renumbered.

### 4.1 Gather

One task per block. For each output hap (original hap `orig_haps[j]`), read its
SNP and indel columns from a persistent cursor until a position is at or past
the band end, and advance the cursor. No per-tile search over 2M columns.

* Drop calls outside `regions`.
* Record a position as **special** if the hap's keys there are not strictly
  ascending (equal keys count as special too).
* Return the next unread position. The next band starts at the tile of the
  minimum over blocks, dense tables and carried deletions, which skips gaps.
* With `regions`, first binary-search each column to the next region start.

### 4.2 Resolve

**Dense rows.** For each class, scan the band's dense rows. A position is special
if its rows are not strictly ascending by key. A row is *live* if some selected
hap carries it: scan haps and stop at the first carrier. A dead
row (no selected carrier) makes no record, but it still counts towards whether
its position is special and takes part in the replay: it can hold back the rows
behind it and so split a key into two records.
Evaluate this for every in-region row.

**Special positions.** Collect, from the gathered calls, every selected hap's
ordered run at each special `(class, pos)`, plus the dense rows there. Replay the
old heap on that position alone: heap entries `(key2, stream)`, with the old
stream numbers, and the old loop "pop while the head equals the current key,
pushing the popped stream's next head after each pop". Drop records with no
carrier. `dup` = number of earlier kept records at the position with the same
`key3`. The result is a `Schedule`: the records, and which record each run
element and dense row belongs to. Positions are independent, so replay in
parallel.

**Regular positions.** Each key forms one record, in key order, `dup` 0. Its
carriers are the var_key carriers plus the dense row's.

**LUT rows.** List the band's Lookup atoms by `(pos, record order)`. For each, in
that order, take the next row number from a contig-wide counter and append the
allele bytes. Never dedupe: the old path gives every record its own row. Key the
map by `(pos, key2, record index among equal key2)`.

**Site lists.** Per tile: SNPs as a bitmap of `4T` bits that workers OR into
(0.5 MB per 1 Mb tile, whatever the number of sites), indels as sorted distinct
`(pos, key3, dup)`. Add live dense rows and schedule records. Read out in order
to the site spools (4.6).

### 4.3 Encode one (tile, block)

1. **Local SNP sites.** Set a bit per call at `pos_off * 4 + code` in a scratch
   bitmap; also for each dense row that any hap of the block carries. A
   one-bit-per-word summary makes clearing and scanning cost proportional to
   use. Site id = rank of the bit. SNP records with `dup >= 1` go in a sorted
   `extras` list that shifts later ids; it is normally empty.
2. **Local indel sites.** Sort and dedup `u128` keys:
   * original: `1<<127 | pos_off<<64 | key3<<32 | dup`
   * continuation: `key3<<64 | origin_pos<<32 | dup`

   This one order reproduces the Tiler: continuations first, by key, then origin
   position, then `dup`.
3. **Per-hap CSR.** Merge the hap's var_key ids and dense ids, both ascending at
   regular positions. When both name one site keep the var_key call. Calls at
   special positions come only from the schedule; if a hap has any, or any
   indels, sort and dedup that segment (stable, var_key first, then row order).
4. **Choose coding and encode** from the CSR (section 5), then CRC-32.
5. **`ilen_prefix`**, only if enabled: per-hap sum of `ilen` over original
   (non-continuation) sites.

### 4.4 Deletions that cross tiles

A deletion at `pos` reaches tile `t` when `pos < tT` and
`(pos + del_len) / T >= t`. Within a band, find them in the gathered calls.
Across bands, carry them:

* var_key deletions and all deletions at special positions: a per-block list
  `{hap, pos, key3, dup, prov}`.
* regular dense deletions: one contig-wide list of rows; test the block's bits.

Tiles that hold only continuations are emitted, and bands continue until no
deletion is carried, as today.

### 4.5 Fields

A call's provenance is a `u32`: bit 31 = dense, the rest is the dense row or the
call index relative to the hap's column.

* **FORMAT**: each carrying hap stores the value of the *first carrying hap of
  its sample* for that site. Blocks hold whole samples (`check_shape`), so this
  is local. Dense values use the original sample index. Continuation rows repeat
  the original's value and do not enter the dtype statistics.
* **INFO**: per tile, one `AtomicU64` per listed site, `fetch_min` of
  `hap << 32 | prov`. The minimum is the lowest output hap, as today.
* Conversion of a stored value stays exactly the old chain:
  `spec.staged_bits(resolve_scalar(Some(&[to_f64(v, spec)]), 1, spec))` for INFO,
  and `spec.staged_bits(to_f64(v, spec))` for FORMAT.

### 4.6 Output

* Chunks are assigned offsets by prefix sum in (tile, block) order, then written
  with parallel `write_all_at`. Chunk index vectors are unchanged (16 B per
  chunk, about 8 MB for 250 tiles x 1,954 blocks).
* Site rows and staged INFO go to spool files, as `IlenPrefix` already does, and
  are encoded in a streaming pass at contig end. The spools are deleted.

### 4.7 Scheduling and imbalance

An encode task is `(block, run of tiles)`. Runs per block =
`clamp(ceil(8 * threads / n_blocks), 1, band_len)`, so small cohorts still fill
the machine. Rayon balances the tasks. Hot tiles only cost more in their own
tasks, because every task covers at most one block. Band ends are barriers: the
idle time is at most one task per thread.

Contigs: those with at least 64M var_key calls run one at a time, largest first.
The rest run together, `min(threads, 8)` at once, sharing the pool and splitting
the budget. An explicit `tuning.concurrent_chroms` overrides this.

## 5. Encoder: cheaper dictionary planning

Today each window size (64, 128, 256 sites) rebuilds bitmaps and re-hashes
patterns with SipHash, and the winner is planned again to encode. Instead:

1. Fill one matrix of 64-site masks, `mask[window][hap]`, from the CSR (a
   carrier word and, only if any call is missing, a missing word).
2. **Level 64**: ids by first appearance in hap order, through an
   open-addressing table with a multiplicative hash and generation stamps.
3. **Level 128**: hash the *pair* of level-64 ids. **Level 256**: the pair of
   level-128 ids. Equal pairs mean equal patterns, and first appearance is
   unchanged, so ids are the same as today's.
4. Encode the winner from the saved ids. Never plan twice.
5. **Skip rule.** A merged window has at least as many patterns as each of its
   sub-windows, and each covers at least that sub-window's calls. So the largest
   sub-window cost, recomputed at the merged window's widths, is a lower bound.
   If the bounds of all coarser levels exceed the 950-permille threshold, stop.
   This cut n1M planning from 2.69 to 1.97 ms on 1 CPU [M].

Store ids as `u16` when `n_haps < 65536`, to reduce the cache pressure seen in
2.1. That step is unmeasured; keep it only if it helps at 16 CPUs.

The coding choice keeps today's rules: strict `<` in the order legacy, 64, 128,
256; the 950-permille margin; the `8 * MAX_HOT` cap; FORMAT forces legacy.

Trap found in the prototype: the dictionary path passes `counts = None` to
`write_site_table`, which then reads `carriers.len()`. Hap-major callers have
empty `carriers`, so they must pass the real counts.

All other `from_*` writers share this encoder and gain from it.

## 6. Byte identity, case by case

No case needs an exception. Identity was run only for SNP chunks (section 1);
the rest is argued here and must be proven by the tests in section 9.

| Case | Why it is identical |
|---|---|
| Regular position [A] | Every stream there is strictly ascending. When the heap reaches key `k`, every stream has already given up its smaller keys, so all copies of `k` are at the heads and form one record. |
| Duplicate atoms, `dup` [A] | They need a non-ascending stream, which makes the position special, and the old loop is replayed there. Heap order starts with position and class, so other positions cannot affect it. |
| Continuation rows [A] | Same reach formula; the `u128` order equals the Tiler's stable sort; `dup` and FORMAT come from the original. |
| LUT row order [A] | Rows follow record order: position, then record order within it. SNP records never take a row. Bands run in order with one counter. |
| INFO [A] | Lowest output hap; at equal haps var_key beats dense and earlier dense rows beat later ones, as the old stable sort and dedup do. |
| FORMAT, sentinels [A] | First carrying hap of the sample, then the old conversion functions. |
| Sample subset, reorder [A] | Everything is indexed by output hap, including stream numbers in the replay. Dense rows without a selected carrier are dead: no record, no `dup` step, no LUT row. |
| `regions` [A] | The filter depends on position only, so it keeps or drops whole positions. Kept deletions still continue outside the region. |
| `ilen_prefix` [A] | Same sums over original rows, same tile-major spool and packing. |
| Coding choice, CRC | Same costs, order and margin; run on 2,150 chunks [M]. |
| Empty tile, block, contig [A] | Same empty index rows; `block_ntiles` = last emitted tile + 1; an empty contig writes the same empty files. |
| Thread count, band length [A] | Output order is fixed by (tile, block), and no result depends on completion order: OR, `fetch_min`, and min/max statistics commute. |

Event streams may differ: `tick` fires per band, not per variant chunk. Totals
and `contig_done` counts must match. Events are not part of the store.

The old engine stays, reachable from Rust only, as the test oracle. It is also
the production path when `tile_size > 2^30`, because the direct path packs
`pos_off << 2 | code` in a `u32`.

## 7. Memory

### 7.1 Costs

Let `D_t` = dense rows in tile `t`, `V_t` = selected var_key calls in it, split
as `Vs_t` SNP and `Vi_t` indel, `P` threads, `N` original haps, `F` FORMAT
fields, `x` = 1 if any field is requested else 0.

| Item | Bytes |
|---|---|
| Offsets, `max_del`, cursors | `20 N + 8 H` |
| Gathered calls, tile `t` | `(4 + 4x) Vs_t + (8 + 4x) Vi_t` |
| Gather CSR starts, per band | `8 H` |
| SNP bitmap; with INFO also site slots | `T / 2`; `+ 8` per site |
| Encoded chunks, tile `t`, upper bound | `H D_t / 8 + 2.25 V_t + 12 H + 10 (V_t + n_blocks D_t)` |
| FORMAT values, tile `t`, upper bound | `4 F (V_t + H D_t)` |
| Scratch per thread | `0.75 T + 24 c`, `c` = most calls in one block-tile |
| Mapped pages | at most one block's column ranges per thread |

The chunk bound holds because the chosen coding never costs more than legacy,
and a legacy site costs at most `min(count * width, n_haps)` bits.

mmapped pages count toward RSS. Each task ends with `MADV_DONTNEED` on its block
ranges, which unmaps them but leaves them in page cache (0.4 us per hap or less
[M]).

### 7.2 Planning

`D_t` is exact. Estimate `V_t` by counting calls per tile in 4,096 evenly spaced
selected haps, scaled up, times 1.25. Extend the band while the total fits,
up to 64 tiles and `2^30` bp.

* **`max_mem` set**: use the upper bounds above. After gather `V_t` is exact, so
  if the band no longer fits, encode and write it in shorter tile sub-bands.
* **`max_mem` unset**: budget `min(16 GiB, MemAvailable / 4)`, and after the
  first band scale the chunk bound by 1.25 x the worst observed ratio.
* **One tile does not fit**: encode it in groups of blocks, writing after each.
  This is still in (tile, block) order.
* **Floor**: fixed costs, one tile's gather, and `P` block-tiles. If that exceeds
  an explicit `max_mem`, return `InsufficientMemory`, as today.

Remaining looseness: the gather itself relies on the sampled `V_t`. If a band's
gather reaches its share of the budget, workers stop, cursors return to the band
start, and the band is halved and gathered again. A one-tile band cannot be
halved and may exceed the estimate.

For 1M samples at WGS density, one tile needs about 0.3 GB gathered and has an
encoded upper bound of about 1.6 GB [E, w100k counts x 10].

## 8. Cost model: 1M samples, 3.1 Gb [E]

Scaling assumption: cost is linear in blocks and tiles. It ignores that each
block sees slightly more distinct sites as a cohort grows.

| Quantity | Basis | Estimate |
|---|---|---|
| Old path, 8 CPUs, one contig at a time | 74.8 s/Mb [B] x 3,100 | 64 h |
| New encode CPU, WGS density | w100k: 1.27 CPU-s/Mb on 1 CPU, 2.6 on 16 [M], x 10 | 11 to 22 CPU-h |
| New encode wall, 16 CPUs | w100k: 0.17 s/Mb [M] x 10 x 3,100 | about 1.5 h |
| Indels, resolve, writes | not measured | assume +25% |
| Output size | w100k `chunks.bin` 51 MB/Mb [M] x 10 x 3,100 | about 1.6 TB |
| chr1 input: var_key and dense | n1M file sizes x 250 | 33 GB and 102 GB |

**Reads when the input does not fit in page cache.** Each band streams about the
whole contig's files, so bytes read = file size x number of bands. For chr1 with
16-tile bands: 16 x 135 GB = 2.2 TB, about 200 s at the measured 10.7 GB/s. With
64-tile bands: 4 passes, 50 s. More memory directly buys fewer passes. On slow
network storage this term could dominate.

When the mean column stride exceeds the band slice by more than 64 KiB, set
`MADV_RANDOM` so that only needed pages are read; otherwise keep the default.

## 9. Implementation plan

Rules for every task:

* Work in `/root/genoray-bb`, only in the files the task owns. Leave
  `scripts/bench_svar3/svar2_{convert,corpus,identity}.py` alone.
* Write the listed tests first and see them fail.
* `export BINDGEN_EXTRA_CLANG_ARGS="-I/usr/lib/gcc/x86_64-linux-gnu/13/include -I/usr/include -I/usr/include/x86_64-linux-gnu"`.
  Tests: `srun -c 8 pixi run -e lint test-rust`. Run builds and tests in Slurm.
* Conventional Commits. Never edit `CHANGELOG.md` or bump the version.
* `cargo fmt --all -- --check` and clippy must be clean.

| Task | Depends on | May run alongside |
|---|---|---|
| T0 skeleton | none | none |
| T1 encoder | none | T0, T2, T3, T5 |
| T2 gather | T0 | T1, T3, T5 |
| T3 resolve | T0 | T1, T2, T5 |
| T4 assemble | T0, T1 | T5 (start after T1; T2 and T3 are only needed for its last test) |
| T5 output | T0 | T1, T2, T3, T4 |
| T6 driver, planner, API | T2, T3, T4, T5 | none |
| T7 proof and performance | T6 | none |

### T0. Skeleton and shared types

Owns: `src/svar3/mod.rs`, new `src/svar3/direct/{mod,types}.rs` and empty
`{columns,atoms,assemble}.rs`, `src/svar2_record_source.rs`.

Gate `direct` on the `conversion` feature. In `svar2_record_source.rs`, make
`Field`, `sub_idx`, `to_f64` `pub(crate)`, and turn `in_regions` into a
`pub(crate) fn in_regions(regions: &[(u32, u32)], pos: u32) -> bool`. Move the
field-opening code into `pub(crate) fn open_fields(...) -> Result<(Vec<Field>,
Vec<Field>), ConversionError>`. No behaviour change.

```rust
// types.rs
pub(crate) struct DirectSrc {
    pub reader: ContigReader,
    pub ploidy: usize,
    pub orig_haps: Vec<u32>,       // output hap -> original hap
    pub orig_samples: Vec<u32>,
    pub regions: Vec<(u32, u32)>,  // sorted; empty = all
    pub info: Vec<Field>,
    pub format: Vec<Field>,
}
impl DirectSrc {
    pub fn open(store: &str, chrom: &str, n_samples: usize, ploidy: usize,
        sample_idx: &[usize], fields: &[FieldSpec], regions: Vec<(u32, u32)>)
        -> Result<Self, ConversionError>;
    /// First output hap carrying dense `row`; stops at the first hit.
    pub fn first_carrier(&self, class: Class, row: usize) -> Option<u32>;
}
#[derive(Clone, Copy)]
pub(crate) struct Band { pub first_tile: u32, pub n_tiles: u32, pub tile_size: u32 }

/// Bit 31: dense row; else call index relative to the hap's column.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Prov(pub u32);

/// One block's in-region var_key calls of one band, hap-major.
pub(crate) struct BlockCalls {
    pub lo: u32, pub hi: u32,
    pub snp_start: Vec<u32>, pub snp: Vec<u32>,  // (pos - band start) << 2 | code
    pub indel_start: Vec<u32>, pub indel_pos: Vec<u32>, pub indel_key2: Vec<u32>,
    pub snp_idx: Vec<u32>, pub indel_idx: Vec<u32>, // empty when no field is asked
    pub special: Vec<(Class, u32)>,  // sorted, distinct positions
    pub next_pos: Option<u32>,
}
pub(crate) struct Rec { pub key2: u32, pub key3: u32, pub dup: u32 }
pub(crate) struct Schedule {
    pub recs: Vec<Rec>,
    pub vk: Vec<(u32, u32, u32)>,  // (output hap, index in its run, rec), sorted
    pub dense: Vec<(u32, u32)>,    // (row, rec), live rows only, sorted
}
pub(crate) struct DenseSite { pub row: u32, pub pos: u32, pub key3: u32 }
pub(crate) struct TileAtoms {
    pub snp: Vec<u32>,               // pos_off << 2 | code, repeated per dup, sorted
    pub indel: Vec<(u32, u32, u32)>, // (pos, key3, dup), sorted
    pub dense_snp: Vec<DenseSite>, pub dense_indel: Vec<DenseSite>, // regular, live
    pub dense_cont: Vec<DenseSite>,  // regular dense deletions reaching this tile
    pub info_first: Vec<AtomicU64>,  // snp then indel; empty without INFO
}
pub(crate) struct BandAtoms {
    pub band: Band,
    pub tiles: Vec<TileAtoms>,
    pub schedules: HashMap<(Class, u32), Schedule>,
    pub lut: HashMap<(u32, u32), u32>, // regular Lookup atoms: (pos, key2) -> key3
}
pub(crate) struct CarryDel { pub hap: u32, pub pos: u32, pub key3: u32, pub dup: u32, pub prov: Prov }
```

Tests first: `in_regions` edges; `first_carrier` with a subset, a reorder and a
dead row. Accept: existing Rust tests pass unchanged.

### T1. Hap-major encoder with the hierarchical dictionary

Owns: `src/svar3/chunk.rs`, `src/svar3/hapdict.rs`, `src/svar3/site_table.rs`.

```rust
#[derive(Default)]
pub(crate) struct EncodeScratch { /* masks, ids, table, counts */ }

/// `counts[i]` = [carrier, missing] calls of site `i` (SNPs, then indels).
/// `coding: None` picks as `choose_coding` does. Returns (bytes, uses dictionary).
pub(crate) fn encode_calls(
    snp: &[SiteIn], indel: &[SiteIn], n_haps: u32, ploidy: u32,
    car: &HapCalls, mis: &HapCalls, fields: &[(bool, &[u32])],
    counts: &[[u32; 2]], coding: Option<HapCoding>, s: &mut EncodeScratch,
) -> Result<(Vec<u8>, bool), ChunkError>;
```

Implement section 5. Derive `Default` on `HapCalls`-style inputs as needed, make
`HapCalls` `pub(crate)`. Rewrite `choose_coding`, `encode_chunk_with` and
`encode_hap_major` on top of the same planner. Keep the old `plan_window`
functions under `#[cfg(test)]` as the oracle.

Tests first (proptest, `n_haps` 2-300, sites 0-700, with and without missing,
linked and unlinked haplotypes, continuation and `dup` rows):

1. New cost equals old `dict_cost_bits` at every level that is computed.
2. The skip rule never skips a level that would have won.
3. `encode_calls(None)` equals the old `encode_chunk_with(choose_coding)`; also
   for each forced coding, and with FORMAT.
4. Site counts at 0, 1, 64, 65, 128, 129, 256, 257, 512.

Accept: tests pass; on one n1M chunk, planning is at least 4x faster than the old
`choose_coding` in the same run.

### T2. Gather

Owns: `src/svar3/direct/columns.rs`.

```rust
pub(crate) struct Cursors { pub snp: Vec<u32>, pub indel: Vec<u32> } // per output hap
impl Cursors { pub fn new(src: &DirectSrc) -> Self; }

/// Calls of haps lo..hi in `band`. Advances the block's cursor slices.
pub(crate) fn gather_block(src: &DirectSrc, band: Band, lo: u32, hi: u32,
    cur_snp: &mut [u32], cur_indel: &mut [u32], want_idx: bool) -> BlockCalls;
/// All blocks in parallel. `Err(TooBig)` past `cap_bytes`, cursors restored.
pub(crate) fn gather_band(src: &DirectSrc, band: Band, blocks: &[(u32, u32)],
    cur: &mut Cursors, want_idx: bool, cap_bytes: u64) -> Result<Vec<BlockCalls>, TooBig>;
/// Move every cursor to the first call at or after `pos`.
pub(crate) fn seek(src: &DirectSrc, cur: &mut Cursors, pos: u32);
/// Estimated selected calls per tile, (snp, indel), from sampled haps.
pub(crate) fn sample_density(src: &DirectSrc, tile_size: u32, n_haps: usize) -> Vec<(u64, u64)>;
/// Drop a block's mapped pages from RSS.
pub(crate) fn release_block(src: &DirectSrc, lo: u32, hi: u32);
```

`release_block` applies only when the block's original haps are contiguous;
otherwise release per hap column.

Tests first: consecutive bands of any length concatenate to the full column;
`seek` equals a linear skip; regions drop calls while `idx` still names the right
call; equal and descending runs are flagged and ascending ones are not; `TooBig`
restores cursors; empty columns and a missing indel stream work.

### T3. Resolve

Owns: `src/svar3/direct/atoms.rs`.

```rust
pub(crate) struct LutState { pub next_row: u32, pub bytes: Vec<u8>, pub ends: Vec<u64>, pub end: u64 }

pub(crate) fn replay(src: &DirectSrc, class: Class, pos: u32,
    runs: &[(u32, Vec<u32>)],     // (output hap, key2 in column order), by hap
    dense: &[(u32, u32)],         // (row, key2) in row order
) -> Schedule;                    // key3 == key2 until LUT rows are assigned

pub(crate) fn resolve_band(src: &DirectSrc, band: Band, blocks: &[BlockCalls],
    carried: &mut Vec<DenseSite>, // regular dense deletions; updated for the next band
    lut: &mut LutState, want_info: bool) -> BandAtoms;
```

`LutState.bytes` and `ends` hold the band's new rows; the driver appends them to
disk and clears them. Re-classify each Lookup allele with `svar2_codec` as
`classify_variant` does, so an allele short enough to inline becomes inline. Then
recompute `dup` on `key3`. Sort `TileAtoms.indel` after renumbering.

Tests first:

1. **Main proof**: proptest small SVAR2 contigs (1-6 haps, positions 0-4, random
   key order within a position, duplicate rows, Lookup keys, subsets) written
   straight to sidecar files. The records from `resolve_band` must equal those of
   `Svar2RecordSource`: order, key, carriers, first provenance.
   Then compare against the Tiler as well: run the same source through
   `ChunkAssembler` and `Tiler`, and require the same per-tile `(class, pos, key,
   dup)` rows and callset site list. The assembler sits between the source and
   the store, so matching the source alone does not prove row order.
2. LUT bytes and offsets equal the old path's on the same stores.
3. A dead dense row takes no record, `dup` step or LUT row.
4. Splitting a contig into bands does not change the result.

### T4. Assemble and encode a block-tile

Owns: `src/svar3/direct/assemble.rs`.

```rust
#[derive(Default)]
pub(crate) struct AsmScratch { /* bitmap, summary, rank, CSR, provenance, EncodeScratch */ }

pub(crate) struct TileOut {
    pub chunk: Option<(Vec<u8>, u32)>, // bytes, CRC (0 when checksums are off)
    pub uses_dict: bool,
    pub ilen: Option<Vec<i64>>,        // per hap of the block; None when all zero or off
    pub stats: Vec<ScanStats>,         // per FORMAT field
}

/// Encode tiles `tiles` (band-relative) of one block, in order.
pub(crate) fn encode_run(src: &DirectSrc, atoms: &BandAtoms, calls: &BlockCalls,
    carry: &[CarryDel], tiles: Range<u32>, opt: &AsmOpts, s: &mut AsmScratch) -> Vec<TileOut>;
pub(crate) struct AsmOpts { pub checksum: bool, pub ilen_prefix: bool, pub coding: Option<HapCoding> }
/// Deletions of this block that reach past the band, old and new.
pub(crate) fn carry_out(src: &DirectSrc, atoms: &BandAtoms, calls: &BlockCalls,
    carry: &[CarryDel]) -> Vec<CarryDel>;
```

Follow 4.3 to 4.5. Read dense bits as unaligned words over the tile's row range.
The prototype's `block()` shows the bitmap, rank and merge kernels. `CarryDel.hap`
is local to the block.

Tests first: each chunk equals the old `encode_block` on Tiler output, for SNP
only, indels, special positions of both classes, a deletion spanning 3 tiles with
its origin in an earlier band, FORMAT with both haps of a sample carrying a site
from different sources, dense and var_key holding the same site, and an empty
block. Build inputs from small SVAR2 stores.

### T5. Output

Owns: `src/svar3/sitelist.rs`, `src/svar3/write.rs`.

```rust
impl ChunkWriter {
    /// Chunks from (tile, block) on, in (tile, block) order, continuing the last
    /// call. `None` is an empty chunk. Offsets by prefix sum, then parallel pwrite.
    pub(super) fn append(&mut self, tile: u32, block: u32,
        chunks: Vec<Option<(Vec<u8>, u32)>>, any_dict: bool,
        pool: &rayon::ThreadPool) -> Result<(), ConversionError>;
    pub(super) fn skip_to(&mut self, tile: u32); // empty rows for skipped tiles
}
impl IlenPrefix {
    /// As `push`, from per-block hap sums. Skipped tiles repeat the running sum.
    pub(super) fn push_sums(&mut self, tile: u32, sums: &[(u32, Vec<i64>)])
        -> Result<(), ConversionError>;
}
pub(super) struct SiteSpool { /* per class: (pos, key3) rows and staged INFO */ }
impl SiteSpool {
    pub(super) fn create(paths: &Paths3, callset: usize, n_info: usize) -> Result<Self, ConversionError>;
    pub(super) fn push_tile(&mut self, tile_start: u32, snp: &[u32],
        indel: &[(u32, u32, u32)], info: &[Vec<u32>]) -> Result<(), ConversionError>;
    /// Writes both sites.bin and the staged INFO files, then deletes the spools.
    pub(super) fn finish(self, paths: &Paths3, callset: usize, info_names: &[&str])
        -> Result<(), ConversionError>;
}
// sitelist.rs: rows arrive in batches; heads are kept in memory (16 B / 128 rows)
pub fn encode_to<W: Write + Seek>(n_rows: u32, dict: &[u32],
    next: impl FnMut(&mut Vec<u32>, &mut Vec<u32>) -> io::Result<bool>, out: &mut W) -> io::Result<()>;
```

`info` is per field, SNP rows then indel rows. Re-express `sitelist::encode` and
`ChunkWriter::write_tile` through the new functions. Make `finalize_fields3`
stream INFO files in 1 MiB pieces to a temporary file and rename it. Use
`encode_calls` in `encode_block`, with thread-local scratch. For the indel key
dictionary, keep a sorted distinct set in memory and charge 8 B per key.

Tests first: `encode_to` equals `encode` at 0, 1, 127, 128, 129 and 1M+1 rows for
several batch sizes; `append` equals the old writer across skipped tiles, empty
chunks and tiles split into block groups; `push_sums` equals `push`; streamed
INFO narrowing equals the old bytes for every dtype. No spool file remains.

### T6. Driver, planner and public surface

Owns: `src/svar3/direct/{mod,types}.rs`, `src/svar3/write.rs` (after T5),
`src/svar3/py.rs`, `src/budget.rs`, `python/genoray/_svar3.py`,
`skills/genoray/SKILL.md`.

```rust
// direct/mod.rs
pub(crate) fn write_contig_direct(contig: &str, src: DirectSrc, cx: &ContigCtx)
    -> Result<ContigOut, ConversionError>;
// write.rs
pub enum Svar2Engine { Direct { budget: Option<u64> }, Merge }  // WriteParams::svar2_engine
// budget.rs
pub struct Svar2DirectPlan { pub threads: usize, pub concurrent_small: usize, pub band_budget: u64 }
pub fn plan_svar2_direct(inp: &Svar2DirectInputs, strict: bool) -> Result<Svar2DirectPlan, PlanError>;
/// Tiles for the next band under 7.1 and 7.2 (at least 1).
pub fn band_len(tiles: &[TileCost], fixed: u64, budget: u64) -> usize;
pub struct TileCost { pub gather: u64, pub encoded: u64 }
```

Loop: plan band, gather, resolve, encode and write (in sub-bands or block groups
if needed), spool sites and INFO, compute carries, release pages, next band. Then
finish as `write_contig` does: same files, fsyncs, `committed_lens` and
`ContigOut`, with `phase` none and `dropped` 0. Share that tail with
`write_contig` instead of copying it. `write_contig` dispatches
`SourceSpec::Svar2` here unless the engine is `Merge` or `tile_size > 2^30`.
Split `run_contigs` calls by the 64M-call rule and restore input order.

Python: signature unchanged. Update the docstring and SKILL.md: `threads` now
scales within a contig; `max_mem` sets the band length; `tuning.dense_cap` and
`tuning.merge_threads` have no effect here; `concurrent_chroms` still forces
contig concurrency. Replace the `plan_svar2` tests that pin two cores per contig.

Tests first:

1. Rust: `Direct` and `Merge` stores are file-for-file equal for random small
   stores x threads {1, 3, 8} x forced band lengths {1, 2, all} x tile sizes
   {16 kb, 1 Mb} x `ilen_prefix`, with INFO and FORMAT, subsets and regions.
2. Budgets that force a one-tile band, block groups, and `InsufficientMemory`.
3. Empty contig, region with no variant, contig ending in a tile-crossing
   deletion.
4. `band_len` against hand-computed cases.

Accept: Rust and Python suites pass.

### T7. Proof and performance

Owns: nothing in the repo except fixes agreed with the owning task. Report
results in the PR, not in a new file.

1. `svar2_identity.py check` passes for all `small` and `mid` cases at threads
   1, 3 and 8, then `n1M_region` and `n1M_whole`. The `mid`, `big` and `huge`
   oracles must come from commit 99e0d3d.
2. `n100k_1Mb` and `n1M_1Mb` equal `svar2_out/base_*` with `diff -r`.
3. Benchmark with `svar2_convert.py` at 1, 8 and 16 threads, at least 3 runs.
   Targets at 8 threads, including writes: n1M at most 6 s wall and 35 CPU-s;
   w100k at most 4 s wall. If missed, report the stage timings before tuning.
4. Peak RSS stays at or below `max_mem` for 2, 4 and 16 GiB on the 1M corpus.
5. Compare `u32` and `u16` ids at 16 threads and keep the faster.
6. Run once with the input evicted from page cache and compare with section 8.

## 10. Risks and open points

1. **The within-position replay is argued, not run.** If section 6's first two
   rows are wrong, indel sites, `dup` or LUT rows differ. T3 test 1 targets
   exactly this and should pass before T4 and T6 build on it.
2. **Cache pressure limits scaling.** Planning time per chunk rose from 2.0 to
   4.9 ms between 1 and 16 CPUs. Behaviour above 16 CPUs is unknown.
3. **Real data was not available.** All inputs are synthetic. Real indel density,
   dictionary gain and same-position indel rates may differ.
4. **FORMAT is large.** Every dense carrier stores a value, about 3.6 GB per tile
   and field at 911M calls. Expect one-tile bands and block groups.
5. **Not measured**: indels, INFO and FORMAT cost, chunk writes, whole-contig
   runs, inputs larger than RAM, network storage.
