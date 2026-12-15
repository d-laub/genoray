# SVAR3: tiled, block-appendable, missingness-aware variant store

Status: design, not yet implemented. Implementation starts on a GPU box.
Closes (when built): #226.
Prior art and measurements: GenVarLoader branch `perf/read-path-10x`,
`docs/superpowers/notes/2026-11-18-read-path-10x-investigation.md` (the
"read path 10x" investigation, 2026-11-18). SVAR2 reference:
`docs/roadmap/data-model.md`.

Calls marked **[call]** were made while writing this spec, not decided by the
maintainer. Change them freely.

## 1. Why

Two problems with SVAR2 share one fix, a new on-disk format.

1. **No-calls are lost (#226).** SVAR2 stores carriers only. A `./.` and a
   hom-ref call are both "no entry", so call rate cannot be computed and every
   frequency denominator is inflated. Missingness differs by ancestry, so the
   bias looks like population structure. This blocks using a genoray store as a
   reference panel for local ancestry inference, where a no-call must be
   uninformative. The `-1` survives conversion up to
   `src/chunk_assembler.rs:233` (`if a < 0 { continue; }`) and through
   `from_vcf_list` (`src/vcf_list_reader.rs:598`), so the information is
   available at write time. SVAR2 has nowhere to put it.
2. **Random (region, sample) reads are scattered.** A dense SVAR2 genotype bit
   for haplotype `h` and dense variant `v` sits at `h * V_dense + v`, where
   `V_dense` counts the whole contig. One (region, hap) read touches about
   12-20 scattered 4 KB pages. Indel queries also look leftward by `max_del`.
   Downstream training needs fully random (region, sample) sampling (batches
   grouped by region caused within-epoch overfitting), so no batch-level
   sharing can hide this cost.

Two smaller SVAR2 limits are fixed by the same layout:

- No sample appends. Today adding samples means re-converting, because the
  cost model routes on whole-cohort allele frequency.
- Dense FORMAT values are `n_samples`-strided: one random read per dense
  variant per haplotype.

## 2. Goals, non-goals, anti-goals

**Goals**

1. Every haplotype call is one of three states: carrier (of a specific ALT
   atom), hom-ref, or missing. Missing is recorded per haplotype, so `./1`
   keeps its called ploid.
2. Per-site call rate is cheap: one stored count per site per chunk, no
   per-call scan.
3. Reading one (region, haplotype) touches at most 3 pages per tile the
   region overlaps (chunk header + site sub-block + hap run), against about
   12-20 for SVAR2. Regions under the tile size overlap one tile, at most two.
   The benchmark reports pages and bytes per query so this is checked, not
   assumed.
4. No leftward search across tiles. Within a tile the lookback is bounded by a
   per-chunk value.
5. Adding samples writes new chunks and appends to the index. Existing chunks
   are never rewritten.
6. The chunk encoding is fixed-width bit-packing that a GPU kernel can decode
   without a CPU pass. This spec does not include the GPU kernel (see
   non-goals), but must not rule it out.
7. Read throughput at least 5x the SVAR2 read path as it exists today (not a
   fused SVAR2, approach C; decided 2026-12-03) on random (region, sample)
   queries, and on-disk size at most 1.25x SVAR2, on the 1kGP benchmark in
   section 9. The 5x and 1.25x numbers are **[call]**; adjust after the first
   measurement.

**Non-goals**

- GPU decode or GPU windowing kernels. Those live in GenVarLoader/calla and
  follow once the format exists.
- Haplotype-compression schemes (PBWT, GBZ). Rejected: single-sample random
  access needs checkpoint replay.
- General compression (zstd) in the hot path. An optional cold-storage layer
  may come later.
- Removing SVAR1 or SVAR2. Both stay readable.
- Bulk N-way merge of stores (still deferred, as for SVAR2 M12).

**Anti-goals** (failure even if it works)

- A consumer reading genotypes gets hom-ref where the source said missing,
  with no way to tell. Every read surface must either return missingness or
  say clearly that it does not.
- A store converted from a source with no missingness information (SVAR1,
  SVAR2) claims "no missing calls". It must say "missingness unknown".
- Reads that are fast only when a batch shares regions.

## 3. Constraints

- **Cross-repo.** GenVarLoader imports private genoray modules (see memory
  note "genoray private API is cross-repo"). Any SVAR3 reader GVL uses needs
  a paired GVL PR.
- **Public API.** A new public class means updating
  `skills/genoray-api/SKILL.md` in the same PR.
- **Scale.** Must convert and read at biobank width (535k samples is a real
  cohort: #176, #168). Index structures must be sized for 1M haplotypes.
- **Reuse the conversion front end.** Readers (VCF, VCF list, PGEN),
  normalization, atomization and `chunk_assembler` stay. SVAR3 replaces the
  routing, merge and writer stages.
- **Conventions.** Ranges 0-based half-open. Missing genotype is `-1`.
- **Ploidy.** Same model as SVAR2: one ploidy per store. Variable ploidy
  (haploid chrX/chrY calls) is out of scope here.

## 4. Approaches considered

| Approach | Trade-off | Outcome |
|---|---|---|
| A. Add an optional sparse missing stream to SVAR2 | Ships #226 fast and stays compatible. Leaves the scattered reads, `max_del` lookback and no-append limits in place. | Not chosen. |
| B. Fold #226 into a new SVAR3 format | One format break fixes missingness, read locality, lookback and appends together. #226 waits for the format. | **Chosen by the maintainer (2026-12-03).** |
| C. Fused SVAR2 read path, no format change | About 10x of slack exists in the current code, but it cannot fix missingness or page scatter. | Still worth doing separately, but not part of this spec. |

## 5. Data model

### 5.1 Tiles and blocks

- A **tile** is a fixed genomic bin per contig, `[k*T, (k+1)*T)`. `T` is set at
  write time and stored in `meta.json`. Default `T = 1 Mb` **[call]**.
  Tiles never depend on user regions.
- A **block** is a fixed run of haplotypes, `B` haplotypes (`B/ploidy`
  samples). Default `B = 1024` **[call]**. Blocks are numbered in append order.
  The last block of each append may be short. Appending samples starts a new
  block; it never fills an old one **[call]**.
- A **chunk** is one (tile, block) pair. It is the unit of I/O: one
  contiguous byte range in the contig's chunk file. Empty chunks (no carriers
  and no missing calls) are not written, except that a chunk may hold only
  **anchor rows** (5.3) and nothing else.

### 5.2 Callsets and the callset site list

A **callset** is the set of blocks written by one conversion or one append
call. Each callset stores, per contig, a **callset site list**: every atom
its source contained that has at least one carrier anywhere in that callset,
sorted by (position, key). Atoms with zero carriers in the callset are
dropped, as SVAR2 drops zero-carrier atoms (`src/rvk.rs:461`), even if some
haplotypes are missing at them. This keeps no-call-only sites from bloating
the tables.

A list **may** still hold sites with zero calls (no carrier and no missing
haplotype anywhere in the callset): `write_view` (7.1) by default keeps
every site the source callset listed, even when none of the kept samples
carries it, so that hom-ref stays hom-ref and does not become unknown.
Readers must accept such sites. Conversion never writes them. With one
callset, `write_view(drop_empty_sites=True)` writes none either. With
several callsets, it still writes a zero-call site when another view
callset has a call there, or when some view callset does not list it.

The callset site list gives three states for a (site, haplotype) pair:

| Site in haplotype's callset list? | Haplotype in chunk's carrier or missing data? | Meaning |
|---|---|---|
| no | (never) | **unknown**: the callset never looked at this site |
| yes | carrier | carrier |
| yes | missing | missing (no-call) |
| yes | neither | hom-ref |

Call rate at a site = called haplotypes / haplotypes whose callset lists the
site. Unknown haplotypes drop out of both numerator and denominator.

INFO columns live in the callset site list, once per callset, not once per
block (decided: avoids repeating INFO in every block at biobank width).
Chunk site rows find their callset site list row by (position, key), plus
the `dup` ordinal when the list holds duplicate atoms (R8 and Wave C; no stored
row index).

`from_vcf_list` is one callset. Its existing rule stays: a site absent from
one input file is hom-ref for that file's samples, because all files are
merged into one callset and the site is on its list.

**Appending from a different callset** (decided 2026-12-03): allowed, but
`append` emits a warning every time. The warning says that sites called in
only one callset will read as unknown for the other's samples, and that
re-converting jointly called data is the better choice. Appending often
is not a supported pattern.

### 5.3 Site table (per chunk)

A chunk's site table lists every callset-list atom that has at least one
carrier or at least one missing haplotype in that block. Sorted by
(position, key). Stored row-major in 16 kb sub-blocks **[call]** so one
region's rows are contiguous.

Columns:

- `pos_off`: position minus tile start, FOR bit-packed (width `ceil(log2 T)`,
  20 bits at 1 Mb).
- `key`: the SVAR2 key (`svar2-codec`). SNPs and indels stay in separate
  sub-tables, as in SVAR2 (2-bit SNP keys, 32-bit indel keys with the
  per-contig long-allele LUT).
- `n_carrier`, `n_missing`: per-site counts within the block (u16 when
  `B <= 65535`). Continuation rows (5.6) are excluded from counts.
- `dup`: ordinal among atoms with the same (position, key) in the callset site
  list (usually 0 bits). INFO and cohort lookups binary-search the list by
  (position, key) and add `dup` (R8 dropped the stored `cs_row`).
- `cont` flag (indel sub-table only): this row is a copy of a deletion that
  started in an earlier tile and spans into this one (section 5.6).
- `dense_c`, `dense_m` flags: whether this site's carriers / missing calls are
  routed dense. Each 16 kb sub-index entry stores the dense rank of its first
  site, so a haplotype slices its dense rows by sub-index rank + popcount of
  the flags, without a scan **[call]**.

**Anchor rows.** A listed site with no carrier and no missing haplotype in
any block of its callset still gets one site row, with zero counts, in the
chunk of the callset's **first block** (the tile holding the site). Without
it, `call_rate` (which enumerates sites from chunk site tables) would not see
the site. Such a chunk may consist of anchor rows only. Only zero-call sites
get an anchor, so conversion output is unchanged.

Because the site table is per chunk, common sites repeat in every block.
At 1M haplotypes (about 1000 blocks) that costs about 8 KB per common site
across all blocks, against 125 KB of genotype bits for that site, about 6%.
Rare sites appear only in the blocks that carry them. This duplication is
what lets appends avoid rewriting old chunks.

Per-chunk fixed overhead (header + `hap_offsets`, about 4 KB at `B = 1024`)
matters for sparse data: about 12 GB at 3M non-empty chunks. Measure it in
section 9; if it dominates, store `hap_offsets` only for non-empty haps.

### 5.4 Calls (per chunk, haplotype-major)

Each site in a chunk is routed independently, twice: once for carriers, once
for missing calls. Each routing picks sparse or dense with the same exact
integer cost rule as SVAR2, re-derived for in-chunk costs:

- sparse cost = `x * b_idx`, where `x` is the count (`n_carrier` or
  `n_missing`) and `b_idx` is the bit width of a site index in this chunk.
- dense cost = `B_chunk` bits (one bit per haplotype in the block).
- dense iff strictly cheaper; ties go sparse.

Note the sparse cost is now a site index, not position + key, since those
live in the site table once. This moves the crossover; it must be measured
(section 9), not assumed.

Per haplotype in the chunk, stored contiguously in this order:

1. Sparse carrier site indices (sorted, FOR bit-packed).
2. Dense carrier bit row over the chunk's carrier-dense sites.
3. Sparse missing site indices.
4. Dense missing bit row over the chunk's missing-dense sites.

A haplotype's four parts are adjacent, so one (region, hap) read within a
chunk is one contiguous range. Carrier and missing are mutually exclusive per
(site, hap); the writer asserts it.

### 5.5 Missingness semantics

- VCF `./.` sets missing on both haplotypes. `./1` and `.|1` set missing on the
  `.` ploid only.
- A missing call on a multi-allelic record sets missing on every atom the
  record produced.
- `from_vcf_list`: a site absent from one file stays hom-ref for that file's
  samples (current behaviour, see 5.2); an in-file `./.` is missing. The `-1`
  code already reaches the chunk assembler on this path.
- Sites absent from a haplotype's callset site list are unknown (5.2), not
  missing and not hom-ref.
- PGEN: pgenlib's missing code (already mapped to `-1` in
  `src/pgen_reader.rs:160`) is missing.
- `meta.json` carries `missingness: "recorded" | "unknown"`. VCF, VCF list
  and PGEN sources write `recorded`. Conversion from SVAR1 or SVAR2 writes
  `unknown`. Every read API that returns missingness raises (or returns a
  clearly typed "unknown") on an `unknown` store rather than returning
  all-called.

#### Phase status

SVAR3 stores haplotypes but, without a record of it, an unphased `0/1` is
indistinguishable from a phased `0|1` (the haplotype assignment is arbitrary).
`meta.json` therefore carries `phasing: "phased" | "unphased" | "mixed" |
"unknown"` (optional feature `phasing`, 6.1; a store without the key reads as
`unknown`). Only this status is stored, not per-call phase.

- It is computed at write time from **heterozygous, fully-called, diploid**
  calls only: homozygous phase is meaningless (PGEN stores phase for hets
  only), and missing-allele or haploid calls carry none. All such calls phased
  gives `phased`, none gives `unphased`, both give `mixed`. With **no** such
  call (all homozygous, all missing, not diploid) nothing was observed, so
  the status is `unknown`, never `phased`.
- VCF/BCF and `from_vcf_list`: the phase bit of a call is the separator before
  its 2nd allele (`|` phased, `/` unphased); the 1st allele's bit is ignored
  per the VCF spec. PGEN: pgenlib's `phasepresent`. SVAR1/SVAR2 conversion
  writes `unknown`.
- Combining (`append`, `concat`, and `subset_contigs`/`split_by_contig` as
  the degenerate case): any `unknown` gives `unknown`; equal statuses stay;
  otherwise `mixed`.
- `write_view` keeps the source's status, including over a sample subset: the
  per-call phase needed to recompute it is not stored, so a view of a `mixed`
  store may be entirely phased and still says `mixed`.

### 5.6 Deletions across tiles

A deletion starting in tile `k` and ending in tile `k+j` is written in tile
`k` normally and copied into tiles `k+1 .. k+j` as continuation rows
(`cont = 1`) **[call]**:

- A continuation row carries the same carrier and missing calls as the
  original, so a query in a tile never reads earlier tiles.
- Its `pos_off` is 0. Its original `pos` (the anchor base), as a negative offset from the tile
  start, is in a small i32 column present only for continuation rows.
- Continuation rows are excluded from `n_carrier`, `n_missing`, call rate,
  and `max_del`. A tile holding only continuation rows is still a non-empty
  chunk.
- Consumers that count variants per region skip continuation rows when the
  region also covers the original's tile, to avoid double counting.
- No cap on how many tiles a deletion is copied into. Long SVs are rare;
  section 9 measures the copy cost.

Inside a tile, each chunk stores `max_del` (u32, largest deletion length
among non-continuation rows). Leftward search inside the chunk is bounded by
it.

Per (tile, hap), a cumulative indel length at the tile start (i32) lets a
consumer compute haplotype coordinates without walking earlier tiles. It sums
the full `ilen` of every indel whose start lies in an earlier tile, including
deletions that cross into this tile. This
lives in its own sidecar (`ilen_prefix.bin`) so stores that do not need it can
skip it **[call]**. Size: at most 4 B per (tile, hap), about 12 GB at 1M
haplotypes and 3000 tiles. Each (block, tile) row is stored frame-of-reference
packed (row minimum + the narrowest bit width that holds the row), located by
a 16-byte entry per row in `ilen_prefix_dir.bin` (Wave C; most rows need far
fewer than 32 bits).

### 5.7 FORMAT fields

- Sparse carriers: one value per call, parallel to that haplotype's sparse
  carrier list.
- Dense sites: per **sample** in the block, a contiguous run of values over
  the chunk's dense sites (sample-major, not site-major), so one sample's
  FORMAT values for a region are one read.
- Missing calls carry no FORMAT values.

## 6. On-disk layout

```
store.svar3/
├── meta.json                 # format_version=3, format_minor, features, samples (in
│                             # block order), ploidy, contigs, tile_size, block_size,
│                             # missingness, phasing, fields
└── {contig}/
    ├── chunks.bin            # all chunks, append-only
    ├── chunk_offset.bin      # u64 (n_blocks, n_tiles), block-major so appends add rows
    ├── chunk_len.bin         # u32 (n_blocks, n_tiles); 0 = empty chunk
    ├── chunk_crc32.bin       # feature chunk_checksum: u32 CRC-32 per chunk (0 = empty)
    ├── ilen_prefix.bin       # optional, packed rows (block, tile) of n_haps values
    ├── ilen_prefix_dir.bin   # with it: u64 byte offset, i32 base, u8 width (+3 pad) per row
    ├── callsets/{i}/         # one per callset (5.2)
    │   ├── {snp,indel}/sites.bin  # callset site list: Elias-Fano pos + dictionary key index
    │   └── info/{name}.bin   # INFO columns, parallel to sites.bin
    └── indel/
        ├── long_alleles.bin  # per-contig LUT, append-only
        └── long_allele_offsets.npy
```

Chunk internal layout (all little-endian, 8-byte aligned sections) **[call]**:

```
header        widths, counts, max_del, section offsets
site_table    snp and indel sub-tables, row-major per 16 kb sub-block (5.3)
hap_offsets   per hap: start of its call run (u32 relative to chunk start)
hap_runs      per hap: the four parts of 5.4, back to back
site_subidx   per 16 kb of tile: first site index + dense ranks (5.3)
fields        sparse FORMAT values, dense FORMAT runs (INFO is per callset)
```

The 16 kb sub-index is on the site table only. A region maps to a site-index
range `[a, b)` once per chunk; each haplotype then binary-searches its own
short sparse list for `[a, b)` and slices its dense rows.

Append (new samples, a new callset): for each contig, write the new blocks'
chunks to the end of `chunks.bin`, add rows to the LUT, append rows to
`chunk_offset.bin` / `chunk_len.bin`, write `callsets/{i}/`, then rewrite
`meta.json` last via atomic rename **[call]**. Old data is never modified.
Readers take `n_blocks` from `meta.json`, so a reader running during an
append sees the old store until the rename. Append warns as described in
5.2.

### 6.1 Format evolution

SVAR3 has to grow without forcing re-conversion each time. The rules
(feature names so far: `chunk_checksum`, `site_ids_map`, `phasing`;
implemented in `src/svar3/meta.rs`, `chunk.rs`, `sitelist.rs`; per-file
notes in `layout.rs`):

- **Major version.** `meta.json` `format_version` is the major version (3).
  A reader refuses any other value with an error that names it ("re-convert
  with this genoray, or read it with the genoray that wrote it"). A major
  bump is reserved for changes that cannot be expressed as features.
- **Features.** Every addition within major 3 is named in
  `meta.json` `features = {"required": [...], "optional": [...]}`.
  - A **required** feature changes how bytes an old reader would read must
    be interpreted (a new chunk encoding, meaning for reserved bytes). A
    reader that does not know one refuses the store, naming the feature
    ("upgrade genoray"); Python raises `OSError` at `SparseVar3(path)`.
  - An **optional** feature only adds data an old reader can skip: a new
    per-contig file (with its own `committed` key), a new `meta.json` key,
    an optional chunk / site-list flag with a trailing extension. Readers
    ignore unknown optional features and unknown JSON keys.
  - **Writers** (append, and any tool that rewrites a store) refuse a store
    with any unknown feature, required *or* optional: they cannot keep data
    they do not understand consistent with what they add (an append that
    ignored an unknown per-chunk column would leave it short). The error
    names the feature. Rewriting `meta.json` drops unknown keys, which is
    safe only because of this rule.
  - Any tool that copies, concatenates, subsets or rewrites a store (not
    only append) must call `Meta3::check_writable` first and keep every
    known feature's data consistent with the rows it writes. For
    `chunk_checksum`: for each chunk-index row it copies, carry the
    matching `chunk_crc32.bin` row (and set `committed[c].chunk_crc32` to
    the new length), or recompute the CRC for chunks it re-lays out;
    otherwise drop `chunk_checksum` from the output's features and write
    no `chunk_crc32.bin` / committed key. For `site_ids_map`: write
    `{contig}/site_ids/{n}.bin` for the output's callset count `n` (when
    `n > 1`) from the output's site lists; a byte copy of the map is valid
    only when every callset and its site lists are copied unchanged;
    otherwise drop `site_ids_map` and write no `site_ids/`. A feature whose
    data was not kept consistent must never be left declared.
  - Every new key or file must come with a feature name; nothing new may
    appear in a store silently.
- **Minor version.** `format_minor` records the writer's format revision
  (0 = no features; 1 = `chunk_checksum`; 2 = `site_ids_map`). It is
  informational: readers never gate on it, features do, and an append
  keeps the store's value. An absent `format_minor` / `features` is minor 0
  with no features, so stores written before this section still read (and
  append, without checksums).
- **Binary files.** `SV3C` chunks and `SV3SITES` site lists carry a u16
  codec version (a major: other values are refused) and a u16 `flags`
  field: bits 0-7 required (an unknown set bit is refused), bits 8-15
  optional. An optional bit may append a trailing extension of whole u64
  words after the last known section, which old readers skip; with no
  optional bit set the file must end exactly at its last section, so
  truncation and stray bytes are still caught. Both fields replaced bytes
  that were always zero, so files written before read unchanged. A store
  whose chunks use a flag also declares a matching `meta.json` feature, so
  readers learn of it before touching a chunk. Headerless files (chunk
  index, `block_ntiles.bin`, `ilen_prefix*`, the LUT, INFO columns) never
  change shape: new per-row data goes in a new parallel file under an
  optional feature (as `chunk_crc32.bin`); the zero padding of an
  `ilen_prefix_dir.bin` entry is checked, so giving it meaning is a
  required feature.

Known features: `chunk_checksum` (optional, minor 1): `chunk_crc32.bin`
holds the CRC-32 (IEEE, via `crc32fast`) of every chunk's bytes, parallel to
`chunk_len.bin`, 0 for an empty chunk; stored in the index so chunk bytes do
not change. Every writer produces it; an append writes it iff the store has
it. Verification is opt-in (`SparseVar3(path, verify_checksums=True)` /
`ContigReader3::open_with`): each chunk is hashed once per reader, on its
first full validation, and a mismatch names contig, block and tile.
`SparseVar3.verify()` checks every chunk of every contig. Site lists,
`ilen_prefix*` and the index files have no checksum (they are validated
structurally when a contig is opened).

`site_ids_map` (optional, minor 2): `{contig}/site_ids/{n}.bin` is the
site-id map of a store with `n > 1` callsets (the union of every callset's
site list as contig-stable site ids; format in `src/svar3/site_ids.rs`),
written by the append that made the store `n` wide. Every new store
declares it, single-callset ones included (they have no map yet): the
feature means "this store's writers keep the map", so a build that does not
know it refuses to append instead of producing a multi-callset store
without a map. Every append writes the map for its new callset count and
declares the feature, also on a store that lacked it (the map is rebuilt
from all site lists, so nothing older is needed). Readers use a map only
when the feature is declared: on a multi-callset store without it, site-id
queries fail with a "re-convert" error and every other read works.

## 7. Write path

Reuse readers, normalization, atomization and `chunk_assembler`. Change
`chunk_assembler`'s mask build (`src/chunk_assembler.rs:233`) to emit a
missing mask next to the carrier mask instead of dropping `a < 0`. From
there, a new SVAR3 stage groups atoms by tile, splits haplotypes into blocks,
routes per (site, chunk), and writes chunks. The SVAR2 executor, budget
planner and sharding work carry over where they fit; whether they map onto
tile-parallel writing cleanly is left to the builder. Note that a chunk
depends only on its own block's samples plus the callset site list, so
writing can shard by sample block; routing needs no cohort-wide pass beyond
building the callset site list.

Conversions: `from_vcf`, `from_vcf_list`, `from_pgen`, `from_svar2`,
`from_svar1` (the last two write `missingness = "unknown"`).

### 7.1 Store operations

- `subset_contigs`, `split_by_contig`, `concat` copy whole contig
  directories byte for byte and commit a new `meta.json` (6.1 applies: copied
  `chunk_crc32.bin` rows are carried, a contig's `site_ids/` is copied
  with its directory, and `concat` sources must agree on features, except
  `phasing`, which they combine, 5.5).
- `write_view(regions, samples, fields)` re-tiles a subset through the
  normal writer (fresh layout, recomputed checksums; a view keeping more
  than one callset gets each contig's site-id map, written from the view's
  site lists by the append-time writer, so its ids are the view's own):
  - **Samples are grouped by callset**: callsets keep store order, kept
    samples the caller's order within a callset; a callset with no kept
    sample is dropped. Each view callset lists exactly the source callset's
    sites in the regions.
  - **Zero-carrier sites are kept** by default (5.2), with an anchor row
    (5.3), so `decode(missing=True)`, `region_counts`, `call_rate` and fields
    equal the source's restricted to the view's samples and regions (same
    `regions_overlap`, no `call_filter`).
  - **`call_filter` is not SVAR2's.** SVAR2's `write_view` removes a failing
    call and drops a variant left with no carrier. SVAR3 turns a failing
    in-scope carrier call into a **missing** call when `missingness =
    "recorded"` (the site stays listed; its `call_rate` drops by one
    haplotype per filtered call), or drops the call (reads hom-ref) when
    `"unknown"`. The site stays listed even with no carrier left, unless
    `drop_empty_sites` (a call made missing keeps the site).
  - **`drop_empty_sites`** (default off) drops, after `call_filter`, every
    site at which no kept haplotype of any view callset has an ALT call or
    a missing call (on `"unknown"` stores only ALT calls exist), i.e. the
    sites hom-ref for every kept haplotype, from every callset's list
    together (sites match across callsets by `(pos, class, key)`);
    per-callset dropping would turn the other callsets' hom-ref into
    unknown (5.2), and a site some view callset does not list is never
    dropped (dropping it would turn that callset's unknown into reference).
    Continuation rows follow their site; INFO rows of
    dropped sites are not copied; `ilen_prefix` is unchanged. Reading a
    dropped site as unlisted (reference) is lossless; only `call_rate`
    changes, omitting it. With several callsets a pre-pass (carrier and
    missing calls, no FORMAT values) over the chunks of callsets 1..
    decides (callset 0 inline); memory stays O(selected sites of a contig).
  - Tile size, block size, missingness, `phasing` (5.5), `ilen_prefix` and
    field dtypes are kept; the long-allele LUT is copied so keys stay valid.
  - Memory grows with one contig's selected sites, as conversion.

## 8. Read path and public API

New public class `SparseVar3` **[call]** (a separate class rather than a
mode of `SparseVar2`, because the query semantics now include missingness and
`cont` rows). Same coordinate and contig-normalization conventions as
`SparseVar2`.

- `decode(...)` gains `missing: bool = False`. When `True`, it also returns
  missing records per haplotype. Default output matches `SparseVar2.decode`.
- Dense genotype outputs (if any) use `-1` for missing.
- `call_rate(...)`: per-site call rate from the stored counts, with unknown
  haplotypes (5.2) excluded from the denominator.
- `append(...)`: adds samples as a new callset; always warns (5.2).
- Haplotype reconstruction treats missing as reference and documents it; a
  flag to expose which positions were missing is left to GVL.
- Reader is one Rust pass over mmap'd chunks, parallel over queries, writing
  straight into output buffers. No per-haplotype allocation. The long-allele
  LUT is mmap'd, never copied per call (a current SVAR2 cost,
  `src/nrvk.rs:171`).

`skills/genoray-api/SKILL.md` documents `SparseVar3`, `missing=`,
`call_rate`, and the `missingness` meta value in the same PR.

## 9. Measurement plan

Run before tuning defaults; the defaults above are starting points.

- Corpus: 1kGP 3202-sample SVAR2 store already used by downstream projects,
  plus one biobank-width synthetic (existing scale bench harness,
  `docs/superpowers/specs/2026-07-28-svar2-scale-bench-harness-design.md`).
- Queries: uniform random (region, sample) with region lengths 1 kb, 10 kb,
  100 kb; batch 1024.
- Report: read throughput (calls/s and queries/s), bytes and distinct pages
  read per query, store size (with per-chunk overhead and continuation-row
  cost broken out), conversion time and peak RAM, all against today's SVAR2
  read path on the same input.
- Sweep `T` (256 kb, 1 Mb, 4 Mb) and `B` (256, 1024, 4096) and pick defaults
  from the data.
- Correctness oracle: decoding an SVAR3 store matches decoding the source VCF
  with `-1` kept, for every call, including multi-allelic and `./1` records.
  Use `vcfixture` ground truth for synthetic cases.

## 10. Left to the builder

- Exact chunk header fields and FOR widths per column.
- Whether SVAR2's executor and sharding drive SVAR3 writing directly or need a
  tile-oriented scheduler.
- How `decode(missing=True)` shapes its output (separate ragged array or a
  state column), as long as default output is unchanged and the choice is in
  the skill doc.
- Migration ordering for GVL (paired PR).
