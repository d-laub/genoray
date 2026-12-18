# SVAR3 on-disk format (`.svar3`)

This page is the normative specification of the SVAR3 store written by
`genoray.SparseVar3`, at `format_version` 3, `format_minor` 5. It is meant to be
enough to write an independent reader (and, with the derivation rules in
Section 6, a writer) without reading genoray's source.
The key words MUST, MUST NOT, SHOULD and MAY are used as in
[RFC 2119](https://www.rfc-editor.org/rfc/rfc2119).

## 1. Conventions

| Item | Rule |
|---|---|
| Byte order | Every multi-byte integer and IEEE float is little-endian. |
| Bit order | Bitstreams are LSB-first: bit `i` of a stream is bit `i % 8` of byte `i / 8`, and equivalently bit `i % 64` of little-endian u64 word `i / 64`. A multi-bit value at bit offset `o` with width `w` has its least significant bit at `o`. |
| Coordinates | 0-based. A query `[qs, qe)` is half-open. |
| `pos` | The 0-based position of the anchor (first REF) base of the allele. A deletion at `pos` that removes `del_len` bases occupies `[pos, pos + 1 + del_len)`. A site is selected by a query iff `pos < qe` and `pos + 1 + del_len > qs`. |
| Sites | Sites are atoms: one ALT allele of one record, after atomization. A multi-base substitution is split into SNPs and indels, so a site is either a SNP (class `snp`) or an indel (class `indel`; insertions and deletions). A site MAY be listed more than once with the same `(pos, key)`; the ordinal among equal `(pos, key)` rows of one callset list is its `dup`. |
| Haplotype | Global haplotype `h = sample * ploidy + p`, `0 <= p < ploidy`. |
| Alignment | Fixed-layout sections are padded with zero bytes to a multiple of 8 bytes where stated. |
| Missing | A genotype no-call is not a value: it is a separate per-site, per-haplotype *missing* record (see Section 6.7). |
| Packed column | A *packed column* is the 16-byte header `base u32, width u8, 3 zero bytes, len u32, 4 zero bytes` followed by `ceil(len * width / 64)` u64 words. Value `j` is `(base + bits[j * width, (j + 1) * width)) mod 2^32`. `width` MUST be at most 32 (a reader MUST reject more). `width = 0` means no words and every value equals `base`. A writer MUST write zero padding bytes; a reader MAY reject non-zero padding. |
| Site index width | `siw(n) = 1` if `n <= 2`, else `bit_length(n - 1)` (so `siw(n) = max(1, ceil(log2 n))`). |

## 2. Directory layout

A store is a directory. `{contig}` is a contig name from `meta.json`; `{i}` is a
callset index; `{name}` is a field name.

```
store.svar3/
  meta.json                          commit point (Section 3)
  .lock                              empty; writers flock it
  meta.json.tmp                      transient, written then renamed over meta.json
  {contig}/
    chunks.bin                       chunk bytes, appended back to back
    chunk_offset.bin                 u64 per chunk row
    chunk_len.bin                    u32 per chunk row
    chunk_codec.bin                  u8 per chunk row       (feature cold_chunks, optional file)
    chunk_crc32.bin                  u32 per chunk row      (feature chunk_checksum, optional file)
    block_ntiles.bin                 u32 per block
    ilen_prefix.bin                  packed words           (only if meta.ilen_prefix)
    ilen_prefix_dir.bin              16 bytes per row       (only if meta.ilen_prefix)
    ilen_prefix.spool                writer scratch; MUST be ignored by readers
    callsets/{i}/snp/sites.bin       site list (or sites.bin.zst)
    callsets/{i}/indel/sites.bin     site list (or sites.bin.zst)
    callsets/{i}/info/{name}.bin     one per INFO field
    site_ids/{n}.bin                 site-id map, n = callset count (feature site_ids_map, n >= 2)
    indel/long_alleles.bin           concatenated long-allele bytes
    indel/long_allele_offsets.bin    u64 byte offsets, n_long + 1 entries, first is 0
```

| Path | Content | Presence |
|---|---|---|
| `meta.json` | JSON, Section 3. | Required. |
| `.lock` | Empty. Writers take an exclusive `flock`; readers never lock. | Writers create it. |
| `{contig}/` | One directory per name in `meta.contigs` that has data. | A contig MUST appear in `meta.committed` to be readable. |
| `chunks.bin` | All chunks of the contig. | Required per contig. |
| `chunk_offset.bin`, `chunk_len.bin` | Chunk index (Section 4). | Required. |
| `chunk_codec.bin` | Codec id per row (Section 9). | Optional; absent means every row is codec 0 (hot). |
| `chunk_crc32.bin` | CRC-32 of the hot chunk bytes (Section 8.3). | Present iff feature `chunk_checksum` is declared. |
| `block_ntiles.bin` | Tiles per block. | Required. |
| `ilen_prefix.bin`, `ilen_prefix_dir.bin` | Section 8.2. | Present iff the contig's `committed` has the key `ilen_prefix.bin` (Section 8.2). |
| `callsets/{i}/{snp,indel}/sites.bin[.zst]` | Section 5. | Required per callset and contig, as a pair. |
| `callsets/{i}/info/{name}.bin` | INFO column, Section 5.4. | One per `meta.fields` entry with category `info`. |
| `site_ids/{n}.bin` | Section 8.4. | Optional file; see there. |
| `indel/long_alleles.bin`, `indel/long_allele_offsets.bin` | Section 8.5. | Required per contig (possibly empty). |

Append-only files (`chunks.bin`, `chunk_*.bin`, `block_ntiles.bin`,
`ilen_prefix*.bin`, `indel/*`) have a *committed length* recorded in
`meta.json`. A reader MUST treat bytes past the committed length as absent and
MUST NOT read them. A file shorter than its committed length is an error.
`chunk_codec.bin`, `callsets/*` and `site_ids/*` are not in `meta.committed`;
their lengths come from the file system.

## 3. `meta.json`

A UTF-8 JSON object. `meta.json` is the commit point: a writer writes
`meta.json.tmp`, fsyncs it, renames it over `meta.json`, then fsyncs the
directory. A reader MUST ignore unknown keys. The keys `samples`, `ploidy`, `contigs`, `tile_size`, `block_size`, `missingness`, `fields`, `blocks`, `callsets` and `committed` are required; the others have the defaults stated.

| Key | Type | Meaning |
|---|---|---|
| `format_version` | u32 | Major version. MUST be 3. A reader MUST reject any other value, and MUST check this before parsing the rest. |
| `format_minor` | u32, default 0 | Writer's format revision: 1 `chunk_checksum`, 2 `site_ids_map`, 3 `phasing`, 4 `cold_chunks`, 5 `hap_dict`. Informational; a reader MUST NOT gate on it. |
| `features` | object `{required: [str], optional: [str]}`; default both empty | Feature names (below). |
| `samples` | [str] | Required. Sample names, in haplotype order. |
| `ploidy` | u32 | Required. Haplotypes per sample; at most 255. |
| `contigs` | [str] | Required. Contig names. |
| `tile_size` | u32 | Required. Tile width in bp; MUST be greater than 0. |
| `block_size` | u32 | Required. Haplotypes per block; MUST be greater than 0. |
| `missingness` | `"recorded"` or `"unknown"` | Required. `recorded`: no-calls are stored as missing records. `unknown`: the source did not distinguish; no missing records exist. |
| `phasing` | `"phased"`, `"unphased"`, `"mixed"`, `"unknown"`; default `"unknown"` | Summary of the source phasing. Informational; calls carry no per-call phase bit. |
| `ilen_prefix` | bool, default false | Writers set it when the per-contig `ilen_prefix*` files exist. A reader decides presence from `committed`, not from this key. |
| `fields` | [Field] | Required. Stored INFO and FORMAT fields. |
| `blocks` | [{`callset`: u32, `n_haps`: u32}] | Required. Every block of the store, in global block order. |
| `callsets` | [{`first_block`: u32, `n_blocks`: u32, `sources`: [str]}] | Required. Callset `i` owns `blocks[first_block .. first_block + n_blocks]`. `sources` are provenance strings. |
| `committed` | object: contig to Committed | Required. Committed byte lengths (below). |

`Field` is `{name: str, category: "info" or "format", dtype, default: number or null}`.
`dtype` is one of `bool`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `f16`, `f32`
and MUST be concrete (the write-time value `auto` MUST NOT appear in a committed store). `default`, if non-null, is the value stored for a missing
entry.

`Committed` (per contig) is an object of u64 byte lengths with keys
`chunks.bin`, `chunk_offset.bin`, `chunk_len.bin`, `block_ntiles.bin`,
`indel/long_alleles.bin`, `indel/long_allele_offsets.bin`, and optionally
`chunk_crc32.bin`, `ilen_prefix.bin`, `ilen_prefix_dir.bin`.

### 3.1 Hap blocks and callsets

The haplotypes of a callset are `callset_samples * ploidy` flat indices, cut
into blocks of `block_size`: every block has `n_haps = block_size` except the
last block of a callset, which MAY be shorter. A callset is one conversion or
one `append`. A multi-callset store has one site list pair per callset per
contig.

A site listed by some callset but not by the callset that owns a block is
*unknown* for that block's haplotypes. Within one callset a site absent from a
source file is homozygous reference. Because converters drop atoms with no carrier in the callset (Section 6), a site at which a callset has only no-calls is unknown, not missing, for that callset. A contig absent from a callset's sources has empty site lists in that callset.

### 3.2 Features and versioning

| Feature | Kind | Meaning |
|---|---|---|
| `chunk_checksum` | optional | `chunk_crc32.bin` exists for every contig. |
| `site_ids_map` | optional | A site-id map exists per contig when the store has two or more callsets. |
| `phasing` | optional | `meta.phasing` is meaningful. |
| `cold_chunks` | required | Some chunk has a non-zero codec, or some site list is `sites.bin.zst`. |
| `hap_dict` | required | Some hot chunk sets header flag `HAP_DICT`. |

`cold_chunks` and `hap_dict` count as declared only when listed under `required`; `chunk_checksum`, `site_ids_map` and `phasing` count when listed under either.

A writer declares a required feature only if the store uses it. A new store
declares the optional features `chunk_checksum`, `site_ids_map` and `phasing`.

Reader rules:

1. Reject `format_version != 3`.
2. Reject a store that lists any unknown feature under `required`, naming it.
3. Ignore unknown names under `optional`.
4. Ignore unknown JSON keys.
5. A writer that modifies a store (append) MUST refuse any unknown feature,
   required or optional.

## 4. Tiles, blocks and the chunk index

Tile `k` covers `[k * tile_size, (k + 1) * tile_size)`. A site belongs to the tile
of its `pos`. A *chunk* holds the calls of one `(block, tile)` pair on one
contig.

`block_ntiles.bin` holds one u32 per block in global block order:
`block_ntiles[b]` is, for the callset that owns `b`, one plus the largest tile index
holding any of that callset's sites on this contig (0 if none). All blocks of a callset
have the same value; a `(block, tile)` with no calls is an empty row. The file size MUST be `4 * n_blocks`.

The chunk index files have one row per `(block, tile)` with
`tile < block_ntiles[b]`, ordered block-major (all tiles of block 0, then block
1, and so on). The row of `(b, t)` is `sum(block_ntiles[..b]) + t`. Let `rows`
be the total.

| File | Row type | Meaning |
|---|---|---|
| `chunk_offset.bin` | u64 | Byte offset of the chunk in `chunks.bin`. |
| `chunk_len.bin` | u32 | Stored byte length. |
| `chunk_codec.bin` | u8 | Codec id, Section 9. |
| `chunk_crc32.bin` | u32 | CRC-32 of the hot chunk bytes. |

`committed.chunk_offset` MUST equal `8 * rows`, `committed.chunk_len` MUST
equal `4 * rows`, and `chunk_codec.bin`, if present, MUST have exactly `rows`
bytes. If `chunk_checksum` is declared, `committed.chunk_crc32` MUST equal
`4 * rows`.

A row with `chunk_len = 0` is an *empty chunk*: it has no bytes, a reader MUST
NOT parse it and MUST ignore its offset, its CRC is 0 and its codec MUST be 0. A tile `t >= block_ntiles[b]`
is also empty. A non-empty chunk is `chunks.bin[offset .. offset + len]` and MUST
lie inside the committed length of `chunks.bin`. Chunks are written in physical order (callset, tile, block), so index rows are
not in file order. In a store whose chunks are all hot, every non-empty offset
and length is a multiple of 8.

## 5. Site lists (`sites.bin`)

A site list holds the `(pos, key)` of every site of one class of one callset on
one contig, sorted by `(pos, key)`, duplicates kept. Row `r` of a class is the
`r`-th entry. `pos` is a u32 (0-based anchor). `key` is a u32 whose meaning
depends on the class.

### 5.1 Keys

For class `snp` the key is the ALT base code: A = 0, C = 1, T = 2, G = 3. Writers compute it as `(ascii >> 1) & 3`, so lowercase bases map like uppercase and any other byte (for example `N`, which maps to 3) maps lossily; a writer SHOULD exclude non-ACGT bases.

For class `indel` the key is a u32 `k`:

| Condition | Kind | Meaning |
|---|---|---|
| `k & 1 == 1` | Long allele | Row `k >> 1` of the long-allele table (Section 8.5). `ilen = len(row) - 1`. |
| `k & 1 == 0` and bit 31 set | Pure deletion | `ilen = (k as i32) >> 1` (negative); `del_len = -ilen`; ALT is empty after the anchor. |
| `k & 1 == 0` and bit 31 clear | Inline insertion | `ilen = (k >> 27) & 31`, which a writer MUST keep at most 12 (genoray's reader clamps larger values to 12); ALT length is `ilen + 1` (at most 13); ALT base `i` is the 2-bit code (as for SNPs) at bits `[26 - 2i, 25 - 2i]` of `k`. |

`del_len` of a site is 0 for every SNP, long allele and inline insertion, and
`-ilen` for a pure deletion.

### 5.2 File layout

All offsets are in bytes from the start of the file.

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 8 | bytes | magic `SV3SITES` |
| 8 | 2 | u16 | version, MUST be 1 |
| 10 | 2 | u16 | flags. Bits 0-7: required (none defined; a reader MUST reject any set bit). Bits 8-15: optional; if any is set, trailing whole u64 words after the defined layout are allowed and ignored. |
| 12 | 4 | u32 | `n_rows` |
| 16 | 4 | u32 | `n_dict`, the number of distinct keys |
| 20 | 4 | u32 | `n_blocks` = `ceil(n_rows / 128)` |
| 24 | 8 | u64 | `n_words`, total u64 words of block data |
| 32 | `4 * n_dict`, padded with zeros to a multiple of 8 | u32[] | key dictionary, strictly ascending |
| then | `16 * n_blocks` | block heads | see below |
| then | `8 * n_words` | u64[] | block data, blocks back to back |

`(n_rows > 0)` MUST equal `(n_dict > 0)`, and `n_dict <= n_rows`.

Block head (16 bytes), block `i` covers rows `[128 i, min(128 (i + 1), n_rows))`,
`m` rows:

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 4 | u32 | `first`: `pos` of the block's first row; `first` is nondecreasing across blocks |
| 4 | 4 | u32 | `word_off`: index of the block's first data word; MUST equal the running sum of earlier blocks' word counts |
| 8 | 4 | u32 | `idx_base`: smallest dictionary index used in the block; MUST be `< n_dict` |
| 12 | 1 | u8 | `l`, at most 31 |
| 13 | 1 | u8 | `iw`, at most 32 |
| 14 | 1 | u8 | `n_high` |
| 15 | 1 | u8 | MUST be 0 |

Block data, in order, `ceil(m * l / 64) + n_high + ceil(m * iw / 64)` words:

1. Low parts: `m` values of `l` bits, value `j` is `rel_j & (2^l - 1)`, where
   `rel_j = pos_j - first`. Padded to a whole word.
2. High part: `n_high` words forming a bitset. For row `j` the bit at index
   `(rel_j >> l) + j` is set. Since `rel` is nondecreasing these are `m`
   distinct bits. `n_high * 64` MUST be at least `m`.
3. Key indices: `m` values of `iw` bits, value `j` is
   `dict_index(key_j) - idx_base`. Padded to a whole word.

Decoding: let `s_j` be the index of the `j`-th set bit of the high part; then
`pos_j = first + (((s_j - j) << l) | low_j)` and
`key_j = dict[idx_base + idx_j]`.

The file size MUST be exactly `32 + pad8(4 n_dict) + 16 n_blocks + 8 n_words`,
or larger by a multiple of 8 if an optional flag is set. The sum of the blocks'
word counts MUST equal `n_words`.

### 5.3 Compressed lists (`sites.bin.zst`)

`sites.bin.zst` is exactly one zstd frame whose decompressed bytes are the
`sites.bin` layout above. The frame MUST declare its content size, which MUST be
at most `MAX_HOT` (256 MiB). If both files exist, `sites.bin` wins. A `.zst` list
is legal only if the `cold_chunks` feature is declared. If neither `sites.bin` nor `sites.bin.zst` exists but `pos.bin` does, the list is the pre-release layout and MUST be rejected; a stray `pos.bin` or `key.bin` beside a `sites.bin[.zst]` is ignored.

### 5.4 INFO columns

`callsets/{i}/info/{name}.bin` is a flat array with one value per site-list row
of the callset: all `snp` rows, then all `indel` rows. Each value is in the
field's `dtype`, little-endian, `f16` as IEEE binary16, `bool` as one byte
(0 or 1). The file size MUST be `(n_snp_rows + n_indel_rows) * width`. A missing
value is `default` if the field has one; otherwise the dtype sentinel: `u*::MAX`
for unsigned, `i*::MIN` for signed, NaN for floats; `bool` has no sentinel.

## 6. Chunk encoding

A hot chunk is the stored form of one `(block, tile)`: the sites of the block's
callset list whose `pos` is in the tile (plus deletion continuations) that have
at least one carrier or missing haplotype in the block, and for each haplotype
of the block its carrier and missing sites. A converter drops any atom with no
carrier haplotype in the whole callset, even if some haplotypes are no-calls at
it, so such an atom is in no site list and no chunk. A listed site with no call
in any block of the callset (possible only in stores derived by subsetting) gets
one row, with no calls, in the chunk of the callset's first block. `n_haps` is the block's haplotype count; haplotype `h` of the chunk is
haplotype `h` of the block.

The chunk is: an 80-byte header, then five sections laid out contiguously in the
order `site_subidx`, `site_table`, `hap_index`, `hap_runs`, `fields`.

### 6.1 Header (80 bytes)

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 4 | bytes | magic `SV3C` |
| 4 | 2 | u16 | version, MUST be 1 |
| 6 | 2 | u16 | flags. Bits 0-7 required: bit 0 `HAP_DICT`; a reader MUST reject any other set bit. Bits 8-15 optional (none defined): if any is set, trailing whole u64 words after the last section are allowed and ignored. |
| 8 | 4 | u32 | `n_haps` |
| 12 | 4 | u32 | `n_snp`, SNP rows in the chunk |
| 16 | 4 | u32 | `n_indel`, indel rows in the chunk (originals plus continuations) |
| 20 | 4 | u32 | `max_del`: largest `del_len` over non-continuation indel rows, 0 if none |
| 24 | 4 | u32 | `cont_reach`: largest `cont_start + 1 + del_len` over continuation rows (the signed `cont_start` of Section 6.3), clamped to `[0, u32::MAX]`; 0 if none |
| 28 | 4 | u32 | `n_subblocks` |
| 32 | 4 | u32 | `n_dense_c`. Legacy chunk: number of carrier-dense sites. Dict chunk: `(log2_s - 3) << 28`; the low 28 bits MUST be 0. |
| 36 | 4 | u32 | `n_dense_m`. Legacy chunk: number of missing-dense sites. Dict chunk: exact byte length of the dictionary data before padding. |
| 40 | 8 | (u32 offset, u32 length) | `site_subidx` |
| 48 | 8 | (u32, u32) | `site_table` |
| 56 | 8 | (u32, u32) | `hap_index` |
| 64 | 8 | (u32, u32) | `hap_runs` |
| 72 | 8 | (u32, u32) | `fields` |

Offsets are from the chunk start. The first offset MUST be 80; each section's
offset MUST equal the end of the previous one; every length MUST be a multiple
of 8; the last section MUST end at the chunk end (or, with an optional flag set,
be followed only by whole trailing u64 words, which are ignored). `n_sites = n_snp + n_indel`. The
chunk-wide *site index* of a site is its row among SNP rows (`0 .. n_snp`)
followed by indel rows (`n_snp .. n_sites`). `b_idx = siw(n_sites)`.

### 6.2 `site_subidx`

Sub-blocks partition a tile into spans of 16384 bp (`sb = pos_off >> 14`).
`n_subblocks` is 0 iff the chunk has no sites, MUST be at most 2^18, and MUST be
minimal (some class has a site in sub-block `n_subblocks - 1`).

Contents, in order, for class SNP then class indel:

1. Packed column `first` with `n_subblocks + 1` entries: `first[k]` is the
   chunk-wide site index of the first class row with `pos_off >> 14 >= k` (equal
   to `first[k + 1]` when sub-block `k` is empty), `first[n_subblocks]` the class
   end. The indel class starts at `n_snp`. `first` MUST be
   nondecreasing, `first[0]` MUST be the class start and `first[n_subblocks]` the
   class end.
2. Packed column `rank_c` with `n_subblocks + 1` entries, present iff
   `n_dense_c > 0`: `rank_c[k]` is the number of carrier-dense sites with chunk
   site index below `first[k]`.
3. Packed column `rank_m`, same, present iff `n_dense_m > 0`.

Then the dense flag bitsets over all `n_sites` sites (bit `i` is site index
`i`; bits past `n_sites` MUST be written as 0; a reader MAY reject otherwise):

| Both kinds present | Only one kind present | Neither |
|---|---|---|
| `2 * ceil(n_sites / 64)` words, word interleaved: word `2w` is carrier-dense flags `[64w, 64w + 64)`, word `2w + 1` is missing-dense flags | `ceil(n_sites / 64)` words of that kind | nothing |

Ranks MUST equal the exact popcounts of the flags below `first[k]`, and each
flag popcount MUST equal `n_dense_c` / `n_dense_m`, which MUST be at most
`n_sites`. A dict chunk has no flags and no rank columns (its `n_dense` header fields do
not count flags): its section is only the two `first` columns.

### 6.3 `site_table`

Two blocks, SNP class then indel class, each:

**Head (32 bytes)**

| Offset | Size | Field |
|---|---|---|
| 0 | 5 | `w[0..5]`: bit widths of the fields `pos`, `key`, `del_len`, `n_carrier`, `n_missing` |
| 5 | 1 | `cw`, width of continuation column entries |
| 6 | 1 | `w_dup`, width of `dup` |
| 7 | 1 | MUST be 0 |
| 8 | 4 | u32 `n_cont`, number of continuation rows (the first `n_cont` rows of the indel class; 0 for SNP) |
| 12 | 20 | five u32 FOR bases for the five fields above |

All widths MUST be at most 32 (`cw` as well). `n_cont == 0` MUST imply
`cw == 0`, and `n_cont` MUST be at most the class row count.

**Records.** `n` records (`n` = the class's row count, from `first`), each
`stride = w[0] + ... + w[4] + w_dup` bits, LSB-first, no padding between
records, the whole block padded to a whole u64 word. Within a record the
fields are in the order `pos`, `key`, `del_len`, `n_carrier`, `n_missing`,
`dup`; the value is `field_bits + base` (for `dup`, base 0).

| Field | Meaning |
|---|---|
| `pos` | `(base + bits) & 16383`. Full `pos_off = (sb << 14) | that`, with `sb` the largest `k < n_subblocks` such that `first[k] <= i` for the row's chunk-wide site index `i` (continuation rows are in sub-block 0); the site's `pos` is `tile_start + pos_off`. The width of `pos` MUST be at most 14 and its base below 16384. |
| `key` | The key of Section 5.1. |
| `del_len` | The site's deletion length (0 for SNPs; the SNP block MUST have width 0 and base 0). |
| `n_carrier`, `n_missing` | Number of carrier and missing haplotypes of this site in this chunk. 0 on continuation rows. |
| `dup` | Ordinal among rows with the same `(pos, key)` in the callset's site list. |

**Continuation column.** After the records, `n_cont` entries of `cw` bits,
entry `i` being `-cont_start` of continuation row `i`, padded to a whole word.
A deletion that starts in an earlier tile and reaches into this one appears as a
continuation row of this tile: `pos_off = 0` and `cont_start = pos - tile_start`
(negative), with the original's `key`, `del_len` and `dup`, and
`n_carrier = n_missing = 0` (these two fields are not counts on continuation
rows). Its carrier, missing and FORMAT entries in the haplotype data are those
of the original row. Continuation rows precede all other rows of the indel
class.

Block size is exactly `32 + 8 * ceil(n * stride / 64) + 8 * ceil(n_cont * cw / 64)`;
the section MUST be exactly the sum of the two blocks. The SNP block MUST have
`n_cont = 0`.

**Site-list row of a site.** No record names its site-list row. For a record
with `(pos, key, dup)`, the INFO row is the first row of the class list whose
`(pos, key)` equal the record's, plus `dup`, with the indel rows offset by the
callset's SNP row count.

### 6.4 Legacy haplotype coding (`hap_index`, `hap_runs`)

Used when `HAP_DICT` is clear. Each haplotype has up to four kinds of entry:
*sparse carriers*, *dense carrier row*, *sparse missing*, *dense missing row*.

Routing: for each site (continuation rows included) and each kind, let `count` be
the number of haplotypes of the chunk with a call of that kind at that site index
(NOT the site-table `n_carrier` / `n_missing`, which are 0 on continuation rows);
the site is *dense* for that kind iff `n_haps < count * b_idx` (ties are sparse). A dense
site contributes one bit to every haplotype's dense row for that kind; a sparse
site contributes `b_idx` bits per call to the haplotype's sparse list.

**`hap_index`.** 16-byte head:

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 4 | u32 | `sc_tot`, total sparse carrier entries |
| 4 | 4 | u32 | `sm_tot`, total sparse missing entries |
| 8 | 4 | u32 | `dv_tot`, total set bits over all haplotypes' dense carrier rows (0 if the chunk has no FORMAT fields) |
| 12 | 1 | u8 | `w_sc` (at most 32), bit length of `sc_tot` |
| 13 | 1 | u8 | `w_sm` (at most 32), bit length of `sm_tot` |
| 14 | 1 | u8 | `w_dv` (at most 32), bit length of `dv_tot`; 0 and `dv_tot` 0 if there are no FORMAT fields |
| 15 | 1 | u8 | 0 |

Then `n_haps` records of `w_sc + w_sm + w_dv` bits (LSB-first, no padding
between records, padded to a word): `sc_start[h]`, `sm_start[h]`, `dv_start[h]`.
These are prefix sums: `sc_start[h]` is the number of sparse carrier entries of
haplotypes before `h`, and so on; entry `n_haps` is the total, taken from the
head. The section is exactly `16 + 8 * ceil(n_haps * (w_sc + w_sm + w_dv) / 64)`
bytes. `dv_start[h]` MUST equal the popcount of the dense carrier rows of
haplotypes before `h`.

**`hap_runs`.** A bitstream with the runs of haplotypes `0, 1, ...` back to
back, no padding between runs, padded to a whole word. Haplotype `h`'s run
starts at bit `(sc_start[h] + sm_start[h]) * b_idx + h * (n_dense_c + n_dense_m)`
and holds, in order:

1. its sparse carrier site indices, `n_sparse_c(h) * b_idx` bits (each entry a
   chunk site index, strictly ascending, below `n_sites`, naming a site that is
   sparse for carriers);
2. its dense carrier row, `n_dense_c` bits: bit `r` is set iff the haplotype
   carries the `r`-th carrier-dense site in site-index order;
3. its sparse missing site indices, same form, over missing-sparse sites;
4. its dense missing row, `n_dense_m` bits.

`n_sparse_c(h) = sc_start[h + 1] - sc_start[h]` (with the head's total for the
last), similarly `n_sparse_m`. The section is exactly
`8 * ceil(((sc_tot + sm_tot) * b_idx + n_haps * (n_dense_c + n_dense_m)) / 64)`
bytes. A writer MUST NOT mark a haplotype both carrier and missing at a site; a reader MAY reject it (genoray rejects it only when re-encoding an H chunk).

### 6.5 Haplotype dictionary (`HAP_DICT` set)

Sites (SNP then indel, by site index) are cut into windows of `S = 2^log2_s`
consecutive site indices, `log2_s = 3 + (n_dense_c >> 28)`, in `3 ..= 9`
(the writer uses 6, 7 or 8). The number of windows is `n_win = ceil(n_sites / S)`.
Both `n_dense` flag counts are 0 in the sense of Section 6.2 (no flags or ranks).
A dict chunk MUST have an empty `fields` section.

| Slot | Content |
|---|---|
| `hap_index` | `n_win` u32 byte offsets into the data, padded with zeros to a multiple of 8 bytes. Entries are nondecreasing and at most `data_bytes` (= `n_dense_m`); entry 0 MUST be 0; entry `i` is the start of window `i`, window `i` ends at entry `i + 1` (the last at `data_bytes`). |
| `hap_runs` | The data: window blocks back to back, padded with zeros to a multiple of 8 bytes. Its length MUST equal `pad8(data_bytes)`. |

Each window block is byte-aligned. A window with no pattern is a zero-length
block (start equals end). Otherwise, LSB-first from the block start, with `n_k`
the number of sites in the window (`S`, or fewer for the last):

| Bits | Content |
|---|---|
| 6 | `w_ix`, 1 to 32 |
| 6 | `w_k`, 1 to 32, equal to `bit_length(U_k)` |
| `w_k` | `U_k`, the number of distinct non-empty patterns, `1 <= U_k <= n_haps` |
| `n_haps * w_k` | pattern ids: haplotype `h` at bit offset `h * w_k` of this column; 0 means no calls in this window, `p` in `1 ..= U_k` means pattern `p` |
| `U_k * w_ix` | pattern index: entry `p - 1` is the END bit offset of pattern `p` within the patterns area (pattern 1 starts at 0) |
| varies | the patterns, back to back |
| padding | zero bits to the next byte |

A pattern is, LSB-first: bit 0 `c_dense`, bit 1 `m_dense`, then the carriers,
then the missing set, over the window's local indices `0 .. n_k`:

| Field | `c_dense` / `m_dense` = 1 | = 0 |
|---|---|---|
| carriers | `n_k` bits, bit `i` set iff the haplotype carries local site `i` | a count of `siw(n_k + 1)` bits, then `count` local indices of `siw(n_k)` bits each |
| missing | `n_k` bits, same | local indices of `siw(n_k)` bits each, filling the rest of the pattern (count = remaining bits / `siw(n_k)`, which MUST divide evenly) |

Sparse local indices MUST be strictly ascending and below `n_k`. A pattern
occupies at least 2 bits. A block MUST satisfy
`ceil((patterns_start + total_pattern_bits) / 8) == block_length`, where
`patterns_start` is the bit offset of the first pattern. Pattern ids MUST be at
most `U_k`. The site index of local index `i` of window `w` is `w * S + i`.
A haplotype's calls are the union over windows of the carrier sets of its
patterns; its missing records likewise.

Pattern identity is by exact (carrier, missing) sets. A writer picks, per
pattern, the dense form iff `n_k < sparse_bits`.

### 6.6 FORMAT fields (`fields`)

Empty (length 0) if the store has no FORMAT fields. Otherwise:

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | u32 `n_fields`, at least 1 (the store's FORMAT fields, in `meta.fields` order) |
| 4 | 4 | u32 `ploidy`, at least 1 and dividing `n_haps` (informational) |
| 8 | per field | field block |

Field block: 8 bytes `kind u8` (0 integer, 1 float), `has_missing u8` (0 or 1;
MUST be 0 for float), 2 zero bytes, `min i32` (0 for float); then a packed
column `sparse` of length `sc_tot` and a packed column `dense` of length
`dv_tot`. A float value is the f32 bit pattern. An integer value is stored as
`0` if missing and `has_missing`, else `v - min + has_missing`. Values appear
haplotype by haplotype, in the order of the haplotype's calls: `sparse` holds
the values of sparse carrier entries in `hap_runs` order, `dense` the values of
dense carrier bits in dense-rank order (carrier-dense site index ascending, per
haplotype). Missing calls carry no value. Both columns' lengths MUST equal
`sc_tot` and `dv_tot`, and the section MUST end exactly after the last field
(`n_fields` MUST be at most `section_length / 40`).

### 6.7 Missing calls

With `missingness = "recorded"`, a haplotype that is a no-call at a site has a
missing record at that site (sparse missing entry, dense missing bit, or a
pattern's missing set). A site-haplotype pair is either a carrier, missing, or
neither (homozygous reference / absent); never both carrier and missing (writers MUST NOT produce both). A
multi-allelic `./.` produces a missing record at every atom of that record that the callset keeps (an atom with at least one carrier in the callset).
With `missingness = "unknown"`, `sm_tot`, `n_dense_m` and all missing sets are 0.

For a multi-callset store, a site listed by another callset but not by the
block's callset is *unknown* for that block's haplotypes; this is derived from
the site lists and is not stored in chunks.

### 6.8 Chunk validation

A reader MUST reject a chunk when any of the following hold: bad magic;
version not 1; a required flag bit it does not know; a section offset or
length violating Section 6.1; any limit stated in Sections 6.2 to 6.6; sparse
index lists not strictly ascending or not below `n_sites`; a sparse entry
naming a site that is dense for that kind; `hap_index` totals disagreeing with `hap_runs` size,
`fields` column lengths, or the dense-row popcounts; a haplotype's run outside
`hap_runs`; a chunk whose `n_haps` is smaller than the block's local haplotype
index; a non-zero reserved byte in the `hap_index` head (byte 15), the `site_table` head (byte 7) or `fields` (bytes 2-3 of a field head).

Writers MUST write zero in every padding byte and bit of a chunk and MUST NOT mark a haplotype both carrier and missing at a site; a reader MAY reject a chunk that violates either (genoray checks only the reserved bytes listed above).

A dict chunk additionally: `log2_s` outside `3 ..= 9`, a non-zero low 28 bits of
`n_dense_c`, a window table whose length is not `pad8(4 * n_win)`, and the
window and pattern checks of Section 6.5.

### 6.9 Canonical encoding

A chunk is canonical when produced by the following rules. They are required
for H (Section 9.2) and otherwise describe genoray's writer.

1. Packed columns (`first`, `rank_*`, FORMAT `sparse` / `dense`): `base` is the
   minimum value, `width = bit_length(max - min)`; an empty column is
   `base 0, width 0, len 0`. All padding is zero.
2. `site_table`, per class: the base of `pos`, `key`, `del_len`, `n_carrier`,
   `n_missing` is the class minimum of each, with width `bit_length(max - base)`;
   `dup` has base 0 and width `bit_length(max dup)`; `cw = bit_length(max(-cont_start))`;
   in the SNP class `del_len` has width 0 and base 0.
3. `first[k]` as in Section 6.2. Dense flag words are interleaved iff both kinds
   have at least one dense site. `hap_index` widths `w_* = bit_length(total)`.
4. FORMAT integer fields: `min` is the smallest non-missing value over the
   chunk's sparse and dense values (0 if none); `has_missing = 1` iff some value
   is the missing sentinel `i32::MIN`. Float fields: `min 0`, `has_missing 0`.
5. Row order within a class: continuation rows first, then originals in ascending
   callset site-list row order, that is `(pos, key, dup)`.
6. Routing of sites to sparse or dense: Section 6.4. `max_del` and `cont_reach`:
   Section 6.1 (also for dict chunks).
7. Dict windows: pattern ids `1 ..= U_k` are assigned by first appearance in
   haplotype order; `w_k = bit_length(U_k)`; `w_ix = max(1, bit_length(total pattern bits))`;
   per pattern, carriers are dense iff `n_k < siw(n_k + 1) + c * siw(n_k)` and
   missing are dense iff `n_k < m * siw(n_k)`, where `c` and `m` are the numbers
   of carrier and missing local sites of the pattern.

Not part of the canonical form, recorded instead by the chunk itself: whether it
uses the legacy or the dictionary coding and the window size.

Writer choices (non-normative, to reproduce genoray's output): the site list
uses `l = bit_length(span / m) - 1` (0 if `span / m == 0`) and
`n_high = ceil(((span >> l) + m) / 64)`; a dictionary coding is chosen only if at
least 5 % smaller than legacy, with `log2_s` in 6, 7, 8, ties going to legacy and
then to the smaller window; an H field column uses the dictionary coding iff its
zstd size is strictly smaller than the plain coding's.

## 7. Reading a query

For a query on contig `c`, region `[qs, qe)`, haplotype `h` in block `b`
(`local` = index of `h` within the block):

1. For each tile `t` from `qs / tile_size` to `(qe - 1) / tile_size` with
   `t < block_ntiles[b]` and `chunk_len != 0`, obtain the hot chunk bytes
   (Section 9 for cold codecs). Tiles before `qs / tile_size` MAY also hold
   deletions reaching into the query; they are found as continuation rows of
   the query's tiles.
2. In the chunk take `local`'s carrier site indices (and missing indices if
   wanted). Resolve each site's `pos_off`, `key`, `del_len` from the site
   table; its `pos` is `tile_start + pos_off`, or `tile_start + cont_start`
   for a continuation row.
3. Keep a site iff `pos < qe` and `pos + 1 + del_len > qs`. A deletion that
   spans several tiles is listed in the haplotype data of every tile it
   touches (as an original row once, as continuation rows afterwards).
4. Decode `key` per Section 5.1. FORMAT values come from the field columns,
   INFO values from the callset's `info/{name}.bin` at the site-list row of
   Section 6.3.

## 8. Sidecar files

### 8.1 INFO columns

See Section 5.4.

### 8.2 `ilen_prefix.bin` and `ilen_prefix_dir.bin`

Present iff the contig's `committed` has the key `ilen_prefix.bin`; a writer sets `meta.ilen_prefix` to match, but a reader MUST decide presence from `committed`. If `committed` has `ilen_prefix.bin` but not `ilen_prefix_dir.bin`, the store MUST be rejected. For block `b`, haplotype `h` of the block and
tile index `t` in `0 ..= block_ntiles[b]`, `P[b][t][h]` is the sum of the full
`ilen` (ALT length minus REF length, Section 5.1) of every call of haplotype
`h` at a position in a tile before `t`. A deletion is counted once, in the tile
that holds its `pos`. Row `t = block_ntiles[b]` is the haplotype's total.

The directory has `rows_ip = sum_b (block_ntiles[b] + 1)` entries of 16 bytes,
indexed by `sum_{b' < b} (block_ntiles[b'] + 1) + t`:

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 8 | u64 | byte offset of the row's first word in `ilen_prefix.bin`; MUST be a multiple of 8 |
| 8 | 4 | i32 | `base` |
| 12 | 1 | u8 | `width`, at most 32 |
| 13 | 3 | bytes | MUST be 0 |

Entry value `j` (haplotype `j` of the block) is `base + bits[j * width, (j + 1) * width)` in wrapping i32 arithmetic,
of the little-endian u64 words at the offset. `width = 0` means no words and every
value is `base`. Row words are `ceil(n_haps(b) * width / 64)`; the row MUST lie
inside `ilen_prefix.bin`. `committed.ilen_prefix_dir` MUST equal `16 * rows_ip`.
A store with `ilen_prefix.bin` but no `ilen_prefix_dir.bin` is a pre-release
layout and MUST be rejected.

### 8.3 `chunk_crc32.bin`

One u32 per chunk row: the CRC-32 (IEEE 802.3, the zlib `crc32`) of the hot
chunk bytes, 0 for an empty chunk. For a cold row it covers the hot bytes the
codec decodes to, not the stored bytes. Verification is on request; a mismatch
is a corrupt-chunk error naming contig, block and tile. A reader asked to
verify a store without `chunk_checksum` MUST fail.

### 8.4 `site_ids/{n}.bin`

A map from site-list rows to contig-stable site ids, where `n` is the callset
count. A single-callset store has no map; its ids are computed by the reader.
A store with `n >= 2` callsets and the `site_ids_map` feature has the map for
its current `n`; older maps are deleted after an append commits. Id queries
fail if it is missing; other reads are unaffected. A site is identified by
`(pos, class, key, dup)` with class 0 for SNP and 1 for indel; its id is its
rank in the sorted union of those tuples over all callsets, so ids are dense in
`0 .. n_ids`.

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 8 | bytes | magic `SV3SIDS\0` |
| 8 | 4 | u32 | version, MUST be 1 |
| 12 | 4 | u32 | `n_callsets`, MUST equal the store's |
| 16 | 8 | u64 | `n_ids`, at most 2^32 |
| 24 | `16 * n_callsets` | u64[] | rows per `(callset, class)`: callset 0 SNP, callset 0 indel, callset 1 SNP, ... MUST equal the site list row counts |
| then | `4 * sum(rows)` zero-padded to a multiple of 8 | u32[] | forward map: per `(callset, class)`, in the order above, the site id of each row; strictly increasing within a `(callset, class)` |
| then | `8 * n_ids` | u64[] | source of each id: `row | class << 32 | callset << 33`, the first callset that lists it |

`n_ids` MUST be at least the largest per-callset row count and at most the
sum of all rows. The file size MUST be exact.

### 8.5 Long alleles

`indel/long_allele_offsets.bin` is `n_long + 1` u64 byte offsets into
`indel/long_alleles.bin`, nondecreasing, the first 0. Its size MUST be a multiple
of 8; a reader MUST accept an empty offsets file when `long_alleles.bin` is empty.
Row `r` is the byte range `[offsets[r], offsets[r + 1])`, which MUST lie inside
`long_alleles.bin`. A key naming row `r` requires `r + 1 < n_offsets`.

Row `r` holds the insertion's full ALT allele bytes as given in the source (the
anchor base first), unnormalized, so `ilen` of the site is the row length minus 1.
A writer MUST place an insertion in the table iff its ALT is longer than 13
bases. When appending, a writer MUST reuse an existing row with identical `pos`
and bytes instead of adding a new one, so that one site has one key across
callsets (Section 8.4 identifies sites by key); a new row is appended after the
committed rows.

## 9. Cold tier

A cold chunk is an encoding of a hot chunk's exact bytes. `chunk_codec.bin`
holds one u8 per row:

| Id | Name | Stored bytes |
|---|---|---|
| 0 | hot | the hot chunk, unchanged |
| 1 | Z | one zstd frame of the hot chunk |
| 2 | H | the H stream below |
| 3 | P | reserved. A reader MUST reject it. |

Any id other than 0, 1 or 2 is an error naming the id. A non-zero id requires
the `cold_chunks` feature and MUST NOT appear on an empty row. For cold rows,
`chunk_offset` and `chunk_len` address the stored bytes (arbitrary byte
offsets and lengths).

Decode limits. They apply only to codecs 1 and 2 and to `sites.bin.zst`: a reader
MAY refuse a cold chunk beyond them and MUST NOT apply them to hot (codec 0)
chunks, which may exceed `MAX_HOT` (a writer keeps such a chunk hot). Dictionary
data (Section 6.5) MUST be at most `MAX_HOT` bytes. A writer MUST NOT exceed them
for codecs it emits:

| Limit | Value |
|---|---|
| `MAX_HOT` | 256 MiB (`256 << 20`): bounds Z frames, `sites.bin.zst` frames and dictionary data |
| `MAX_HAPS` | 2^22 |
| `MAX_SITES` | 2^22 |
| `MAX_FIELDS` | 64 |
| `n_sites * (n_fields + 1)` | at most 2^24 |
| `n_sites * n_haps * (n_fields + 1)` | at most 2^28 |
| total raw column bytes (`MAX_RAW_TOTAL`) | 2^28 |

### 9.1 Z

One zstd frame. The frame MUST record its content size, which MUST be at most
`MAX_HOT`; the decompressed length MUST equal it. The decompressed bytes are the
hot chunk.

### 9.2 H

H stores each haplotype's calls as site-index deltas, and rebuilds the hot chunk
by the writer's deterministic hot encoder. It decodes against the callset's
`snp` and `indel` site lists, `tile_start = tile_index * tile_size`, the
store's `ploidy`, and for each FORMAT field whether it is float.

Varint: LEB128 u64, at most 10 bytes, the tenth group at most 1. A final byte of
0 after a continuation bit (a padded, non-canonical varint) MUST be rejected. A
value read as u32 MUST be at most `u32::MAX`.

Stored layout:

| Part | Content |
|---|---|
| `flags` u8 | bit 0: a `missing` column follows. Bit 1: the hot chunk is a hap-dictionary chunk, with `log2_s = 3 + ((flags >> 2) & 7)`, at most 9. Bits 5-7 MUST be 0. Bits 2-4 set without bit 1 is an error. |
| varints | `n_haps`, `n_snp`, `n_orig` (non-continuation indel rows), `n_cont`, `n_fields` |
| column table | `(raw_len, stored_len)` varint pairs, one per column, in order: `sites`, `calls`, `missing` (only if flagged), one per FORMAT field, `extras` |
| column bytes | the columns back to back; each is zstd of its raw bytes, and `stored_len = 0` means an empty column with no frame |

The columns MUST consume the chunk exactly. `n_sites = n_snp + n_orig + n_cont`,
at most `MAX_SITES`; `n_haps` at most `MAX_HAPS`; `n_fields` at most `MAX_FIELDS`;
a dict chunk MUST have `n_fields = 0` and `n_win * n_haps <= 8 * MAX_HOT`.
Each column's `raw_len` MUST not exceed: `sites` `5 * n_sites`; `calls` and
`missing` `5 * (n_sites * n_haps + n_haps)`; a field `9 * n_sites * n_haps + 6`;
`extras` `10 * n_sites`. The sum of all `raw_len` MUST be at most
`MAX_RAW_TOTAL`. These are checked from the header, before any column is decoded.

Site indices in `calls`, `missing` and `extras` are hot-chunk site indices
(Section 6.1): `0 .. n_snp` are the SNP rows in `sites` order;
`n_snp .. n_snp + n_cont` are the continuation rows in `sites` order; then come
the `n_orig` indel originals in `sites` order. The `sites` column stores the
continuation rows last, but they come before the originals in the index space.

Raw columns, all LEB128 varints unless noted:

| Column | Content |
|---|---|
| `sites` | `n_snp` SNP rows as deltas into the callset's `snp` list (the first from 0, each later one from the previous original SNP row), then the `n_orig` indel original rows as deltas into the `indel` list, the first from 0 (not from the last SNP row), each later one from the previous indel original, then `n_cont` continuation rows as ABSOLUTE `indel`-list row numbers (not deltas). |
| `calls` | Per haplotype, in order: a count `c`, then `c` site-index deltas (the first from 0, each later one from the previous; every later delta MUST be greater than 0; the resulting indices MUST be below `n_sites`; `c` MUST not exceed `n_sites`). |
| `missing` | Same form as `calls`, for missing records. |
| field `f` | Empty iff there are no carrier calls. Otherwise the first byte is the coding. 0, plain: float is 4 bytes LE per call, integer is a zigzag varint (u32) per call. 1, dictionary: varint `n_dict`, then `n_dict` distinct values ascending as deltas (the first absolute, each later delta greater than 0), then one index per call of `iw = bit_length(n_dict - 1)` bits (`iw = 0` when `n_dict = 1`, so no index bytes follow), LSB-first, zero-padded to a byte (writers MUST write zero padding bits). The packed index part MUST be exactly `ceil(n_calls * iw / 8)` bytes. `n_dict` MUST be at least 1 and at most `n_calls` and at most the body byte count. Values are in the order of `calls`. |
| `extras` | Pairs of varints: the delta of the global site index from the previous extra (the first absolute) and a `del_len`. The site index MUST lie in the indel range. |

Rebuilding the rows: a row `r` of a list gives `pos` and `key` from the list, and
`pos_off = pos - tile_start`; `dup` is `r` minus the first row with the same
`(pos, key)`. A continuation row has `cont_start = pos - tile_start`, which MUST
be negative. `del_len` is 0 for SNPs and `deletion_len(key)` (Section 5.1) for
indel rows, except where `extras` lists an exception. The calls give each
haplotype's carriers. The hot chunk is then the canonical encoding of these rows (Section 6.9),
with the coding and `log2_s` recorded in `flags`.

A reader can decode H straight to rows, calls and FORMAT values without the
canonical encoder; it needs the encoder only to rebuild the hot bytes (for CRC
verification and codec-agnostic caching). A writer MUST emit H only for a hot
chunk that is byte-identical to the canonical encoding of its rows (genoray
refuses H otherwise, "not a bijection"). A writer that does not reproduce
Section 6.9 exactly SHOULD emit Z or hot instead.

Further H decode errors: a field dictionary with `n_dict` 0, above `n_calls`, or
above the body size; an unknown field coding byte; a non-empty field column with
no calls, or an empty one with calls; a plain float column whose length is not
`4 * n_calls`; `n_fields` different from the store's FORMAT field count;
`n_fields > 0` with `ploidy` not dividing `n_haps`; an original row with
`pos < tile_start`; a row number past the site list; site rows not ascending.

The writer keeps a chunk hot if it is over `MAX_HOT`, keeps the smallest
stored candidate and breaks ties toward the lower id. A site list of size
`MAX_HOT` or more stays `sites.bin`.

## 10. Validation summary

A conforming reader MUST refuse to open a contig (and MAY refuse the whole store) when:

1. `format_version != 3`, or `meta.json` fails to parse, or `tile_size` or
   `block_size` is 0, or `ploidy > 255`.
2. A feature in `features.required` is unknown to it.
3. The contig is not in `meta.committed` (that contig is unreadable; others are unaffected); a file is shorter than its committed
   length; `committed.chunk_offset != 8 * rows`; `committed.chunk_len != 4 *
   rows`; `block_ntiles.bin` size is not `4 * n_blocks`; `long_allele_offsets.bin`
   size is not a multiple of 8; `chunk_codec.bin` size is not `rows`; a
   non-empty chunk row lies outside committed `chunks.bin`.
4. A field has no concrete dtype; an INFO file's size is not `n_rows * width`.
5. `callsets` ranges fall outside `blocks`; a site list fails Section 5.2; a
   `.zst` list exists without `cold_chunks`; no `sites.bin[.zst]` exists but a legacy
   `pos.bin` does.
6. `committed` of the contig has `ilen_prefix.bin` and the directory fails Section 8.2.
7. `chunk_checksum` is declared and `committed.chunk_crc32 != 4 * rows`, or checksum verification is requested without the feature.
8. A non-zero codec appears without `cold_chunks` or on an empty row.
9. The `site_ids` map, if the feature is declared, the store has more than one
   callset and the file exists, fails Section 8.4.

A reader MUST reject a chunk when it fails Section 6.8 or, for a cold row, the
decode rules of Section 9, and MUST report a CRC mismatch when verification was
requested.

## 11. Worked example

The store is built from the test fixture `tests/data/fixtures.py::biallelic`
(two samples `sample1`, `sample2`; contigs `chr1`, `chr2`) with

```python
SparseVar3.from_vcf(out, vcf, tile_size=65536, block_size=2,
                    ilen_prefix=True, format_fields=["DS"])
```

The `chr1` records are:

```
chr1 81262 . GAT A  GT:DS  0|1:1.0  1|1:2.0
chr1 81262 . G   A  GT:DS  ./.:.    0/1:1.0
chr1 81265 . T   C  GT:DS  1|0:0.9  ./.:.
```

Atomization turns the first record into an SNP `G>A` plus a deletion of two
bases (ALT `A` does not share the anchor base `G`). With 0-based positions the
`chr1` sites are: SNP `A` at 81261 (twice: `dup` 0 from record 1, `dup` 1 from
record 2), SNP `C` at 81264, and one deletion at 81261 with `ilen = -2`. All sit
in tile 1 (`65536 .. 131071`), so `pos_off = pos - 65536` is 15725 and 15728.

`meta.json` (abridged) has `format_version` 3, `format_minor` 5,
`features.optional = [chunk_checksum, site_ids_map, phasing]`, `ploidy` 2,
`tile_size` 65536, `block_size` 2, `missingness` "recorded", `phasing` "mixed",
`ilen_prefix` true, one FORMAT field `DS` (`f32`), two blocks of 2 haplotypes
(sample1, then sample2) in callset 0, and for `chr1`
`committed = {chunks.bin: 720, chunk_offset.bin: 32, chunk_len.bin: 16,
chunk_crc32.bin: 16, block_ntiles.bin: 8, ilen_prefix.bin: 8,
ilen_prefix_dir.bin: 96, indel/long_alleles.bin: 0,
indel/long_allele_offsets.bin: 8}`.

### 11.1 Index files of `chr1`

```
block_ntiles.bin     02 00 00 00  02 00 00 00
chunk_offset.bin     00*8  00*8  00*8  50 01 00 00 00 00 00 00      (0, 0, 0, 336)
chunk_len.bin        00 00 00 00  50 01 00 00  00 00 00 00  80 01 00 00   (0, 336, 0, 384)
chunk_crc32.bin      00 00 00 00  14 b0 d1 de  00 00 00 00  26 9b e0 c4
indel/long_allele_offsets.bin   00 00 00 00 00 00 00 00
```

Both blocks have two tiles (`block_ntiles = [2, 2]`), so `rows = 4` in the order
`(b0,t0) (b0,t1) (b1,t0) (b1,t1)`. Tile 0 holds no sites, so rows 0 and 2 are
empty (`chunk_len = 0`, CRC 0). Chunks are written in physical order (tile, then
block), so the empty rows carry the then-current end of `chunks.bin` as their
offset (0, ignored) and `(b1,t1)` follows `(b0,t1)` at offset 336. The CRC values
are the zlib CRC-32 of `chunks.bin[0:336]` (`0xded1b014`) and
`chunks.bin[336:720]` (`0xc4e09b26`).

`ilen_prefix_dir.bin` has `rows_ip = (2 + 1) * 2 = 6` entries. Entries 0, 1 are
all zero (no `ilen` before tile 1). Entry 2 (block 0, total) is
`offset 0, base -2, width 2`; with `ilen_prefix.bin` = `02 00 00 00 00 00 00 00`
it reads haplotype 0 as `-2 + 2 = 0` and haplotype 1 as `-2 + 0 = -2`: the
deletion is on haplotype 1 of sample1 only. Block 1: entries 3, 4 are
`offset 8, base 0, width 0`, entry 5 is `offset 8, base -2, width 0`: both
haplotypes of sample2 have total `ilen -2`.

### 11.2 Site lists of `chr1`

SNP list `callsets/0/snp/sites.bin` (72 bytes):

```
0000  53 56 33 53 49 54 45 53 01 00 00 00 03 00 00 00
0016  02 00 00 00 01 00 00 00 02 00 00 00 00 00 00 00
0032  00 00 00 00 01 00 00 00 6d 3d 01 00 00 00 00 00
0048  00 00 00 00 00 01 01 00 23 00 00 00 00 00 00 00
0064  04 00 00 00 00 00 00 00
```

| Offset | Bytes | Meaning |
|---|---|---|
| 0 | `SV3SITES` | magic |
| 8 | `01 00` / `00 00` | version 1, flags 0 |
| 12 | `03 00 00 00` | `n_rows` 3 |
| 16 | `02 00 00 00` | `n_dict` 2 |
| 20 | `01 00 00 00` | `n_blocks` 1 |
| 24 | `02 00 .. 00` | `n_words` 2 |
| 32 | `00 00 00 00`, `01 00 00 00` | dictionary: keys 0 (A), 1 (C) |
| 40 | `6d 3d 01 00` | block head `first` = 0x13d6d = 81261 |
| 44 | `00 00 00 00` | `word_off` 0 |
| 48 | `00 00 00 00` | `idx_base` 0 |
| 52 | `00 01 01 00` | `l` 0, `iw` 1, `n_high` 1, zero |
| 56 | `23 00 .. 00` | high part `0b100011`: rows have `rel` 0, 0, 3, so bits `rel + j` = 0, 1, 5 are set |
| 64 | `04 00 .. 00` | key indices (1 bit each) `0, 0, 1`: A, A, C |

Indel list `callsets/0/indel/sites.bin` (64 bytes):

```
0000  53 56 33 53 49 54 45 53 01 00 00 00 01 00 00 00
0016  01 00 00 00 01 00 00 00 01 00 00 00 00 00 00 00
0032  fc ff ff ff 00 00 00 00 6d 3d 01 00 00 00 00 00
0048  00 00 00 00 00 00 01 00 01 00 00 00 00 00 00 00
```

One row, `n_dict` 1, dictionary key `0xfffffffc` (bit 0 clear, bit 31 set: a
pure deletion with `ilen = (0xfffffffc as i32) >> 1 = -2`), block head
`first = 81261`, `l 0, iw 0, n_high 1`, then one high word `01` (bit `0 + 0`);
`iw = 0` so there are no key-index words.

### 11.3 Chunk row 1, `chunks.bin[0:336]` (block 0, tile 1)

Block 0 is sample1 (haplotypes 0 and 1). Its calls: haplotype 0 carries SNP `C`
at 81264 (`DS` 0.9); haplotype 1 carries SNP `A` at 81261 (`dup` 0, `DS` 1.0)
and the deletion (`DS` 1.0); both haplotypes are no-calls at the second SNP `A`
(`dup` 1). Site indices: SNP rows 0 (`A`, dup 0), 1 (`A`, dup 1), 2 (`C`); indel
row 3 (deletion). `n_sites = 4`, `b_idx = siw(4) = 2`.

```
0000  53 56 33 43 01 00 00 00 02 00 00 00 03 00 00 00
0016  01 00 00 00 02 00 00 00 00 00 00 00 01 00 00 00
0032  00 00 00 00 01 00 00 00 50 00 00 00 60 00 00 00
0048  b0 00 00 00 48 00 00 00 f8 00 00 00 18 00 00 00
0064  10 01 00 00 08 00 00 00 18 01 00 00 38 00 00 00
```

Header (offsets 0 to 79):

| Offset | Value | Field |
|---|---|---|
| 0 | `SV3C` | magic |
| 4 | 1 | version |
| 6 | 0 | flags (legacy coding) |
| 8 | 2 | `n_haps` |
| 12 | 3 | `n_snp` |
| 16 | 1 | `n_indel` |
| 20 | 2 | `max_del` (the deletion removes 2 bases) |
| 24 | 0 | `cont_reach` |
| 28 | 1 | `n_subblocks` |
| 32 | 0 | `n_dense_c` |
| 36 | 1 | `n_dense_m` (site 1: 2 missing calls, `n_haps = 2 < 2 * 2`) |
| 40 | 80, 96 | `site_subidx` |
| 48 | 176, 72 | `site_table` |
| 56 | 248, 24 | `hap_index` |
| 64 | 272, 8 | `hap_runs` |
| 72 | 280, 56 | `fields` |

The sections end at 280 + 56 = 336, the chunk length.

`site_subidx` (offset 80, 96 bytes) is four packed columns then one flag word:

```
0080  00 00 00 00 02 00 00 00 02 00 00 00 00 00 00 00
0096  0c 00 00 00 00 00 00 00 00 00 00 00 01 00 00 00
0112  02 00 00 00 00 00 00 00 02 00 00 00 00 00 00 00
0128  03 00 00 00 01 00 00 00 02 00 00 00 00 00 00 00
0144  02 00 00 00 00 00 00 00 01 00 00 00 00 00 00 00
0160  02 00 00 00 00 00 00 00 02 00 00 00 00 00 00 00
```

| Offset | Content |
|---|---|
| 80 | SNP `first`: base 0, width 2, len 2; word `0x0c`: values `[0, 3]` |
| 104 | SNP `rank_m` (present since `n_dense_m > 0`): base 0, width 1, len 2; word `0b10`: `[0, 1]` |
| 128 | indel `first`: base 3, width 1, len 2; word `0b10`: `[3, 4]` |
| 152 | indel `rank_m`: base 1, width 0, len 2: `[1, 1]` |
| 168 | one flag word `0x02`: only site 1 is missing-dense (carrier-dense flags are absent: `n_dense_c = 0`) |

`site_table` (offset 176, 72 bytes):

```
0176  02 01 00 01 02 00 01 00 00 00 00 00 6d 3d 00 00
0192  00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
0208  08 f0 03 00 00 00 00 00 00 00 00 00 00 00 00 00
0224  00 00 00 00 6d 3d 00 00 fc ff ff ff 02 00 00 00
0240  01 00 00 00 00 00 00 00
```

SNP head (176): widths `pos 2, key 1, del_len 0, n_carrier 1, n_missing 2`,
`cw 0`, `w_dup 1`, `n_cont 0`, bases `pos 15725 (0x3d6d)`, others 0. Stride
`2 + 1 + 0 + 1 + 2 + 1 = 7` bits; the one record word is `0x3f008` (offset 208). Its
three records decode to `(pos_off, key, n_carrier, n_missing, dup)` =
`(15725, 0, 1, 0, 0)`, `(15725, 0, 0, 2, 1)`, `(15728, 1, 1, 0, 0)`, where the
`pos` field is `0, 0, 3` plus the base. Indel head (216): all widths 0,
`n_cont 0`, bases `pos 15725, key 0xfffffffc, del_len 2, n_carrier 1, n_missing 0`:
one record of zero bits, no words.

`hap_index` (offset 248, 24 bytes): head `sc_tot 3, sm_tot 0, dv_tot 0, w_sc 2,
w_sm 0, w_dv 0`, then one word `0x04` holding `sc_start[0] = 0` (bits 0-1) and
`sc_start[1] = 1` (bits 2-3): haplotype 0 has 1 sparse carrier, haplotype 1 has
2.

`hap_runs` (offset 272) is the word `0xe6` = `0b11100110`:

| Bits | Value | Meaning |
|---|---|---|
| haplotype 0, starting at bit `(0 + 0) * 2 + 0 * 1 = 0`: 0-1 | 2 | sparse carrier site 2 (SNP `C`) |
| 2 | 1 | dense missing row: missing at the missing-dense site (site 1) |
| haplotype 1, starting at bit `(1 + 0) * 2 + 1 * 1 = 3`: 3-4 | 0 | sparse carrier site 0 (SNP `A`, dup 0) |
| 5-6 | 3 | sparse carrier site 3 (the deletion) |
| 7 | 1 | dense missing row: missing at site 1 |

`fields` (offset 280, 56 bytes): `n_fields 1`, `ploidy 2`, field head
`kind 1 (float), has_missing 0, min 0`, then the `sparse` column: base
`0x3f666666` (0.9f), width 21, len 3, and one word of three 21-bit values
(code minus base: `0` for 0.9, `0x19999a` for both 1.0), then an empty `dense`
column (base 0, width 0, len 0). The sparse values are in `hap_runs` order:
haplotype 0's `C` (0.9), haplotype 1's `A` (1.0) and deletion (1.0).

A decoding of this chunk with tile start 65536 yields, per haplotype: h0
`{81264 C}`; h1 `{81261 A, 81261 del 2}`; missing `{81261 A}` on both.
