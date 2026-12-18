# SVAR3 hap dictionary: per-window shared haplotype patterns in a chunk

Status: design, not yet implemented.
Parent: `docs/superpowers/specs/2026-12-03-svar3-design.md` (section numbers
written "parent §N" refer to it). Chunk codec: `src/svar3/chunk.rs`.
Cost model: `scripts/bench_svar3/hapdict_cost.py`. GRG comparison:
`scripts/bench_svar3/grg_ancestors.py`.

Calls marked **[call]** were made while writing this spec, not decided by the
maintainer. Change them freely.

## 1. Why

On 1kGP-density data the carrier payload is the store. On real kgp22,
`hap_runs` is 143 MB of the 170 MB store (84%, after R8), and SVAR3 is still 1.28× the PGEN
(measurements note, "Real-data benchmarks"). Inside one chunk (1 Mb tile ×
1024 haplotypes), most haplotypes repeat another haplotype of the same block
exactly over a short stretch of sites. A 1024-hap block of 1kGP has about 9%
distinct haplotypes per 4 kb. Today each of them stores its calls again.

The idea comes from genotype representation graphs (GRGs; DeHaas et al.) and
ancestral recombination graphs (ARGs): store a set of carriers that many
haplotypes share once, and point to it. A full graph is the wrong shape for
SVAR3 (section 3). A **one-level dictionary per window** keeps the sharing
that matters and keeps SVAR3's read path: fixed-width, a constant number of
lookups, local to one chunk.

## 2. Goals, non-goals, anti-goals

**Goals**

1. Carrier + missing payload (`hap_runs` + `hap_index` + dense flags) at most
   **0.65×** today's on real kgp22 and kgp1 **[call]**, measured on stores
   written by the implementation, not the model. Both are phased; the gain
   depends on phase (section 3.1), so unphased stores have no size goal beyond
   goal 2.
2. Never larger: per chunk, the writer picks the cheaper of today's encoding
   and the dictionary by exact bit cost. A store without sharing (GDC somatic)
   comes out byte-identical to today's.
3. Pages per occupied tile per (region, hap), cold, at most +1 over today
   (parent goal 3; today 6.6 on kgp22 at 1 kb).
4. Random (region, sample) read throughput at least 0.9× today's on kgp22,
   kgp1 and biobank-width (`read_bench.py`).
5. Decoding stays fixed-width and branch-light, so the parent's GPU-decode
   goal (parent goal 6) still holds: one gather for the pattern id, one for
   the pattern.
6. Appends stay append-only: a dictionary never spans blocks.

**Non-goals**

- Sharing across blocks. A cross-block dictionary is where a GRG gets most of
  its gain at biobank width, but blocks are the append unit (parent §5.1).
  Revisit only with a measurement showing cross-block gain worth giving up
  append-only blocks.
- More than one level (patterns built from patterns). Every extra level is a
  dependent lookup and a page.
- FORMAT fields in dictionary chunks, in this version (section 5.6). Chunks of
  a store with FORMAT fields keep today's encoding.
- All-sample linear algebra (GWAS, PCA as matrix products over the graph):
  GRG's other strength, not what SVAR3 serves.
- Any public API change. The encoding is chosen per chunk by the writer.

**Anti-goals**

- A no-call reads as hom-ref (parent anti-goal). Patterns carry missing calls
  exactly like carrier calls.
- A store that an older genoray misreads. Dictionary chunks are a required
  format feature (section 6), so older readers refuse the store by name.

## 3. Measurements and rejected options

All on real 1kGP, chr22:20,000,000-25,000,000, biallelic, symbolic ALTs
removed: 147,664 sites, 3,202 samples (6,404 haplotypes), 35 chunks at
`T = 1 Mb`, `B = 1024`. The 1kGP panel has no no-calls, so these are carrier
calls only. Model bits, not stored bytes (`hapdict_cost.py` lists what the
model leaves out).

Today's carrier payload on the slice is 20.6 MB (model). Real kgp22's
`hap_runs` is 143 MB over the contig, about 3.7 MB per Mb, so the slice is
representative.

| Option | Payload vs today | One-hap read | Outcome |
|---|---|---|---|
| Today (SV3C v1 sparse/dense routing) | 1.00× | ~6.6 pages | baseline |
| Dedup identical carrier columns (GRG level 1: one stored carrier set per distinct site column) | 0.76× | +1 lookup | dominated by the dictionary |
| Hap dictionary, bp windows, no index overhead: 1 / 2 / **4** / 8 / 16 kb | 0.91 / 0.63 / **0.52** / 0.56 / 0.80× | +1 lookup | first estimate |
| Hap dictionary, site-count windows, overhead included (section 5): S = 32 / **64** / 128 / 256 / 512 | 0.71 / **0.58** / 0.63 / 0.86 / 1.00× (routed) | +1 lookup | **chosen** |
| Same, best S per chunk | 0.58× | +1 lookup | S stored per chunk anyway (section 5.2) |
| Real GRG (`pygrgl`, whole slice, includes site metadata) | 0.68× | **walks ~8,400 of 366k nodes** (mean of 64 haps), scattered | rejected |
| ARG inference (tsinfer and the like) | not measured | as GRG | rejected |
| PBWT, run-length columns, prefix-array checkpoint every 64 / 256 / 1024 sites | 0.86 / 0.49 / 0.40× | **whole tile of all 1024 haps** (~290 KB at 256) | rejected for the hot path (section 3.2) |

Why the graph options are rejected:

- **Random reads.** A haplotype carries a mutation iff the mutation's node is
  one of its ancestors, so reading one haplotype walks all its ancestors:
  ~8,400 pointer-chasing node visits for one 5 Mb slice, against SVAR3's
  ~7 pages per tile. Partitioning the graph by region shrinks this but does
  not make it a constant.
- **Missingness.** ARG inference imputes no-calls (parent anti-goal). GRG
  construction has an `--ignore-missing` mode, not a no-call state.
- **Appends.** Both get their gain from sharing across the whole cohort.

S = 64 is about 2 kb at 1kGP density, which is why the 4 kb bp window and the
64-site window land close together. Larger windows lose because almost every
haplotype becomes unique; smaller ones because the pattern-id rows dominate.

Projection for real kgp22, from the model ratio: 143 MB → about 83 MB of
payload, a store of about 110 MB, about 0.52× SVAR2 and 0.83× PGEN. This is a
projection; goal 1 is checked on real stores.

### 3.1 Phasing

The gain depends on the data being **phased**. The dictionary needs no
inference (no ARG, no haplotype caller): the writer groups identical bit rows
per window. Identical rows are common because phased haplotypes inherit long
shared stretches. Unphased calls break that up.

Measured on the same slice with phase removed from every het call
(`hapdict_cost.py --unphase`):

| Data | Dictionary, routed (best S) | Chunks choosing the dictionary (S = 64) | PBWT, checkpoint every 256 |
|---|---|---|---|
| Phased (as shipped) | 0.58× | 35/35 | 0.49× |
| Unphased, ALT on the 2nd haplotype (`canonical`: what an unphased `0/1` decodes to today) | 0.84× | 31/35 | 0.68× |
| Unphased, haplotype per het by coin flip (`random`) | 1.00× | 0/35 | 1.20× |

- Correctness never depends on phase: decoded calls are the same bits either
  way.
- Size never gets worse (goal 2): with random het placement no chunk chooses
  the dictionary, so the store is byte-identical to today's.
- The `canonical` row is the realistic one for unphased VCF/PGEN input: the
  writer keeps GT allele order, and callers write an unphased het as `0/1`. The `random` row
  is the floor.
- Benchmarks report size by the store's `phasing` status (parent §5.5, "Phase status").
  The writer does not use the status: per-chunk routing decides from the bits
  alone, so `mixed` and `unknown` stores need no special case.

### 3.2 PBWT

The parent spec rejected PBWT without a measurement (parent §2, non-goals).
Measured here as run-length columns in PBWT order, one flag per site, dense
fallback, and a prefix-array checkpoint (`B × bw(B)` bits) every K sites
(`hapdict_cost.py --pbwt-checkpoints`): 0.49× at K = 256 and 0.40× at
K = 1024, smaller than the dictionary's 0.58×. It is rejected for the hot path
for its read shape, not its size:

- **One haplotype costs as much as all of them.** A haplotype's position in a
  column is known only by replaying every column from the last checkpoint, so
  a one-hap read of a tile reads every column byte of the chunk: ~290 KB
  (~70 pages) at K = 256, against ~7 pages today. This is the
  GVL random-access path SVAR3 is built for.
- **Sequential decode.** Each site's order depends on the previous site's,
  which breaks goal 5 (one gather per lookup). Parallelism is only across
  checkpoints.
- **Missingness.** Binary PBWT has no no-call state; a ternary PBWT or a
  separate missing stream is extra design.

Where PBWT does fit: an all-haplotype sequential scan (`dense_slab` over a
whole block, `hap-stream`), and the parent's optional cold-storage layer
(parent §2), where reads are bulk. The cold tier is specified separately in
`2026-12-17-svar3-cold-design.md` (on branch `feat/svar3-cold`), with PBWT as its phase-2 codec. The dictionary
gets most of the same sharing at a constant two lookups per (window, hap).

### 3.3 Not measured

**Not measured:** biobank width (mostly rare variants; the synthetic
biobank-width store has no realistic LD, so its number will not mean much),
and data with no-calls. Section 8 says what to run.

## 4. Data model

Nothing above the chunk changes: tiles, blocks, callsets, callset site lists,
site tables, counts, continuation rows, `max_del`, `ilen_prefix`, checksums
(parent §5, §6). The dictionary replaces only how a chunk stores which
haplotype has a call at which site (parent §5.4).

A chunk's sites have indices `0..n` (SNP class, then indel class, as today).
A **window** is `S` consecutive site indices, `[k*S, (k+1)*S)`; the last may
be short. Windows ignore the class boundary and genomic distance: they are
defined on the site index, which is what a region query already produces
(`[a, b)` per class from `site_subidx`).

For a window and a haplotype, the haplotype's **pattern** is the pair (carrier
set, missing set), as local site indices `0..n_k`. The two sets are disjoint
(parent §5.4). The **empty pattern** (no carrier, no missing) is pattern id 0
and is not stored. The window's distinct non-empty patterns get ids
`1..=U_k`, in order of first appearance by haplotype index **[call]**
(deterministic and cheap; any fixed order works).

Each haplotype stores one pattern id per window. Each pattern is stored once
per window.

## 5. Chunk layout

### 5.1 Header and flag

A dictionary chunk sets **required flag bit 0, `HAP_DICT`**, in the SV3C
header (`chunk.rs`, parent §6.1). Codec version stays 1. With the bit set:

- `n_dense_c = n_dense_m = 0`. `site_subidx` holds only the `first` columns
  and no dense flags or rank columns (dense routing is per pattern now).
- The `hap_index` slot (offset 56) holds the **dictionary directory**.
- The `hap_runs` slot (offset 64) holds the **dictionary data**.
- `fields` is empty (section 5.6).
- Header, `site_subidx` `first` columns and `site_table` are unchanged, so
  `call_rate`, which reads only those, does not change.

### 5.2 Dictionary directory (`hap_index` slot)

| bytes | content |
|---|---|
| 1 | `log2_s` u8: window size `S = 1 << log2_s`, 5 to 9 |
| 3 | zero |
| 4 | `n_win` u32 = `ceil(n / S)` |
| 4 | `row_bits` u32: bits of one haplotype's pattern-id row, `R = sum(w_k)` |
| 4 | zero |
| 16 × `n_win` | per window: `data_off` u32 (bit offset of the window's data in the dictionary data), `row_off` u32 (bit offset of the window's id inside a row, `W_k = sum(w_j, j < k)`), `U_k` u32 (distinct non-empty patterns, at most `B`; `block_size` has no upper bound), `w_k` u8 (id width, `ceil(log2(U_k + 1))`, 0 when `U_k = 0`), `w_ix` u8 (pattern-index width), 2 zero bytes |
| pad | to 8 bytes |
| words | **pattern-id rows**: `n_haps` rows of `R` bits, hap-major, LSB-first u64 words, no padding between rows. Hap `h`'s id in window `k` is the `w_k` bits at `h * R + W_k`. |

A haplotype's ids for all windows are one contiguous `R`-bit row: about
460 windows × 7 bits ≈ 400 B on 1kGP, so one page. That row replaces
`hap_index` + the hap run in the page budget.

### 5.3 Dictionary data (`hap_runs` slot)

One LSB-first bitstream. Window `k`'s data starts at bit `data_off[k]`:

1. **Pattern index**: `U_k` entries of `w_ix` bits, the bit offset of each
   pattern from the start of the window's patterns. Pattern `p`'s end is
   pattern `p + 1`'s start, or the window's end (`data_off[k+1]`).
2. **Patterns**, in id order. Pattern `p`:
   - `mode_c` bit, `mode_m` bit: 0 sparse, 1 dense, for the carrier part and
     the missing part.
   - Carrier part. Dense: `n_k` bits, bit `i` = carrier at local site `i`.
     Sparse: a count `c` of `bw(n_k + 1)` bits, then `c` local indices of
     `bw(n_k)` bits, ascending.
   - Missing part. Dense: `n_k` bits. Sparse: local indices of `bw(n_k)` bits
     up to the pattern's end (count implied by the length).
   - Each part's mode is the cheaper by exact bits; ties sparse (parent
     §5.4's rule).

`bw(x) = max(1, ceil(log2(x)))`, as `b_idx` today.

### 5.4 Reading one (region, haplotype)

1. Header, `site_subidx`, site records: as today. Gives `[a, b)` per class.
2. Windows touched: `a >> log2_s ..= (b - 1) >> log2_s`, per class (two runs
   of windows at most).
3. For each window: read id `w_k` bits at `h * R + W_k`. Id 0 → nothing.
   Otherwise read the pattern's index entry, decode its parts, keep local
   indices in `[a, b) - k*S`, add `k*S`.

Pages: the directory entries of the touched windows (contiguous, 16 B each)
and the window data (contiguous per class run) replace today's `hap_index` and
hap-run pages; the id row adds one. Goal 3 bounds the net at +1.

Batch reads gain a compute shortcut that is not a format matter: within one
call, a (window, pattern) decodes once and is reused for every haplotype with
that id. `dense_slab` (LAI) and GVL haplotype reconstruction over many
haplotypes of one region benefit most. The reader should memoize per call
**[call]**.

`region_counts` per haplotype: for a window fully inside `[a, b)`, the
pattern's carrier count (the sparse count, or a popcount of the dense part);
partial windows decode.

### 5.5 Continuation rows, missingness, counts

- Continuation rows are indel-class sites like any other; they fall in windows
  with no special case.
- Missing calls live in the pattern's missing part. `decode(missing=True)`,
  `dense_slab`'s `SLAB_MISSING` and `call_rate` keep their meaning.
- `n_carrier` / `n_missing` stay in the site table and must equal the
  patterns' totals. The writer asserts it; the reader's lazy per-hap check
  (Wave A) checks the id against `U_k` and the pattern's indices against
  `n_k`.

### 5.6 FORMAT fields

Out of scope here **[call]**. FORMAT values are hap-major per carrier call
(parent §5.7), addressed by `sc_start` / `dv_start` prefix sums. A dictionary
chunk has no per-hap prefix of its calls, and computing one from the id row
is a scan over windows. The writer therefore never picks the dictionary for a
store with FORMAT fields. Follow-up options: a per-hap carrier-count prefix
every `M` windows, or per-(window, hap) value offsets. Measure on the DP+GQ
corpus first.

## 6. Format evolution

- New `meta.json` feature **`hap_dict`**, required (parent §6.1): a chunk
  with flag bit 0 cannot be read by a reader that does not know it.
  `format_minor` 5 (`cold_chunks` took 4 when the cold tier shipped first).
- A store declares `hap_dict` iff at least one of its chunks sets the bit. A
  store with no sharing (GDC) keeps today's features and stays readable by
  older genoray.
- `append` on a store without the feature may write dictionary chunks and then
  declares it. Older genoray then refuses the store; that is the required
  feature's purpose.
- `write_view` re-encodes through the writer, so it routes afresh.
  `subset_contigs` / `split_by_contig` / `concat` copy chunks byte for byte
  and derive the feature from the contigs they keep (header-only peeks at
  each chunk, as for `cold_chunks`), so a subset of a `hap_dict` store whose
  kept contigs hold no dictionary chunk drops it. The parent rule that
  `concat` sources agree on features exempts `hap_dict` and `cold_chunks`, as
  it does `phasing`.
- Cold tier: `compress` / `decompress` keep every chunk's hot coding. Codec Z
  is coding-blind. Codec H records the coding in its flags byte (bit 1: the
  hot chunk is a dictionary chunk; bits 2..5: `log2_s - 3`; bits 5..8 stay
  reserved), and `h_decode` returns the exact hot bytes, so the hot CRC still
  holds. A cold store with dictionary chunks declares `hap_dict` as well as
  `cold_chunks`; a build that knows only `cold_chunks` refuses it by name
  (and would reject H flag bit 1 anyway).
- CRC-32 is over chunk bytes and needs no change.

## 7. Write path

After the chunk assembler has a chunk's sites, carrier sets and missing sets
(today's input to `route.rs`):

1. Compute today's encoding's exact bit cost.
2. If the store has no FORMAT fields, for each `S` in `{32, 64, 128, 256}`
   **[call]**: hash each haplotype's per-window (carrier, missing) bits,
   assign ids, and compute the exact dictionary cost.
3. Encode the cheapest. Ties go to today's encoding, then to the smaller `S`.

Step 2 is about `4 × n × B / 64` word operations per chunk plus hashing, small
next to VCF parsing. Goal: conversion time at most 1.2× today's **[call]**.
If step 2 is the bottleneck, use a cheaper estimate to pick one `S`, then
cost it exactly.

The result is deterministic: the same input gives the same bytes at any thread
count (as today).

## 8. Measurement plan and gates

Build the codec behind the feature, then rerun the parent's benches on stores
written both ways:

- **Size** (`size_report.py`): kgp22, kgp1, GDC chr22, biobank-width
  synthetic, DP+GQ. Gate: goal 1 on kgp22 and kgp1. GDC: zero dictionary
  chunks and byte-identical chunks. DP+GQ: unchanged (FORMAT store).
- **Pages** (`page_model.py`, extended for the dictionary sections): gate
  goal 3.
- **Read speed** (`read_bench.py`, `usecase_bench.py` `gvl-haps`, `lai`,
  `hap-stream`, `cross`; `lai_ingest_bench.py`): gate goal 4. Report the
  per-call pattern memo's effect on `lai` and `gvl-haps` separately.
- **Unphased data**: kgp22 with phase removed
  (`bcftools +setGT -- -t a -n u`; check that `1|0` comes out as `0/1`, so
  the ALT lands on the 2nd haplotype as in section 3.1's `canonical` row). Expect about 0.84× (section
  3.1); report it, do not gate on it.
- **Data with no-calls**: one real VCF with no-calls (a GDC germline or a
  biobank extract), to check that missing parts do not erase the gain.
- **Correctness**: every store decodes identically both ways (`decode` with
  `missing=True`, `region_counts`, `region_ilen`, `dense_slab`, `call_rate`,
  `ilen_prefix`) across the existing SVAR3 test corpus, plus proptests that
  force the dictionary on every chunk and every `S`.
- **Conversion time and peak RAM**: goal in section 7.

If biobank-width shows little sharing, that is fine: routing keeps today's
encoding there (goal 2).

## 9. Left to the builder

- The exact directory packing (16-byte entries) and whether `w_ix` is per
  window or per chunk.
- Whether the id row is worth splitting by class (SNP windows, indel windows)
  for locality.
- The candidate `S` set, from the real-store measurements.
- How the reader's pattern memo is keyed and bounded.

## 10. Public API

None. `skills/genoray-api/SKILL.md`'s "Format versions" bullet should mention
that stores written with `hap_dict` need a genoray that knows it. That is a
documentation update, not a public-name change.
