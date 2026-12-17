# SVAR3 cold tier, phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Run independent tasks in parallel with superpowers:dispatching-parallel-agents (see "Parallel schedule"). Implementers: Sonnet or a weaker model; use a stronger model only for a second pass after a critical failure.

**Goal:** Add a per-chunk cold encoding to SVAR3 stores (codecs Z and H, plus zstd'd callset site lists). Expose it as `SparseVar3.compress` / `decompress`. Every read on a cold store must return exactly what it returns on the hot store.

**Architecture:** Each chunk gets a codec byte in a new per-contig file, `chunk_codec.bin`. `ContigReader3` turns a cold chunk back into its exact hot SV3C bytes, through a byte-bounded per-reader cache, and then runs today's parse and reads unchanged. H rebuilds the hot bytes by running the deterministic hot encoder (`encode_chunk`) on the chunk content it stores. A required feature, `cold_chunks`, makes older readers refuse cold stores.

**Tech Stack:** Rust (`zstd` 0.13, `proptest`), PyO3, Python 3 (`pytest`, `vcfixture`, typer CLI), pixi.

**Spec:** `docs/superpowers/specs/2026-12-17-svar3-cold-design.md` ("spec §N"). Related: `docs/superpowers/specs/2026-12-17-svar3-hapdict-design.md` and its plan `docs/superpowers/plans/2026-12-17-svar3-hapdict.md`.

## Global Constraints

- Codec ids, one `u8` per chunk, aligned with `chunk_offset.bin`: 0 hot, 1 Z, 2 H. Id 3 (P) is reserved and rejected in phase 1. If `chunk_codec.bin` is absent, every chunk is hot (spec §5, §6).
- `chunk_offset.bin` and `chunk_len.bin` address the **stored** bytes. `chunk_crc32.bin` covers the **hot** bytes (spec §4, §6).
- The writer encodes each chunk with every enabled codec and keeps the smallest. Ties go to the lower id. Hot (0) is always allowed (spec §5).
- Z = zstd of the hot bytes. The level comes from `compress(level=19)` (spec §5.1).
- Feature `cold_chunks` is **required**. It is declared iff some chunk's codec is non-zero or some `sites.bin.zst` exists. `FORMAT_MINOR` becomes 5, which assumes the hap-dictionary plan has already taken 4 (spec §6).
- Cache: `SparseVar3(path, *, chunk_cache: int | str = "512MiB")`, parsed like other memory strings. Never an environment variable (spec §7).
- Public API exactly as spec §9: `compress(output, *, codecs=("Z", "H"), level=19, overwrite=False, threads=None) -> Path`, `decompress(output, *, overwrite=False, threads=None) -> Path`, `storage -> Literal["hot", "cold", "mixed"]`, and the CLI commands `genoray compress svar3` / `genoray decompress svar3`. `skills/genoray-api/SKILL.md` must be updated (Task 4).
- `zstd` becomes a plain (non-optional) dependency in `Cargo.toml`, because the query-only core (`--no-default-features`, which gvl links) must read cold stores.
- Output bytes are identical at any thread count.
- Conventional Commits. Never edit `CHANGELOG.md`. No behavior-changing environment variables.
- Commands:
  - Before Python tests: `pixi run maturin develop --release`.
  - Rust tests: `pixi run -e lint test-rust`.
  - Query-core build: `cargo check --no-default-features`.

## Review Focus

1. **A cold store with `verify_checksums=True`, where a cold chunk is corrupted so that it still decompresses** (one flipped byte inside a zstd literal, or a delta in H). Expect a checksum error that names the contig and the chunk, never wrong data. Test: Task 1 `cold_crc_checks_rebuilt_bytes`.
2. **`append` to a cold store, then `compress` again.** The store reads as `"mixed"` after the append. The second `compress` recompresses only the hot chunks; already-cold chunks are copied byte for byte. Test: Task 4 `test_append_then_recompress`.
3. **A chunk cache smaller than one decoded chunk** (`chunk_cache=1`). Reads still return correct results, because a chunk larger than the cache is decoded and used without being cached. Test: Task 1 `tiny_cache_still_reads`.
4. **H on chunks with FORMAT fields, continuation rows, duplicate `(pos, key)` sites, no-calls, and hap-dictionary chunks.** The rebuilt hot bytes must equal the original exactly. Test: Task 2 `h_roundtrip_matches_hot_bytes` (proptest) plus the named fixed cases.
5. **`concat` of a cold store with a hot store, and `write_view` of a cold store.** `concat` copies the codec bytes and declares `cold_chunks`. `write_view` writes a hot store with no `chunk_codec.bin`. In both cases reads equal the sources'. Test: Task 4 `test_cold_store_ops`.

## Parallel schedule

The two plans touch the same files (`meta.rs`, `chunk.rs`, `reader.rs`), so:

- **Task 2** (H codec, a pure module) can start at any time, even in parallel with the hap-dictionary plan. It adds its hap-dictionary proptest case once that plan's Task 3 has merged.
- **Task 1** starts after the hap-dictionary plan's Task 2 has merged (it owns `FORMAT_MINOR` 4).
- **Task 3** (callset site lists) runs in parallel with Task 2, after Task 1.
- **Task 4** (public API) runs after Tasks 1-3.
- **Task 5** (benchmarks and gates) runs after Task 4.

---

### Task 1: Codec container, Z codec, cold read path

**Files:**
- Create: `src/svar3/cold.rs` (codec ids, the Z codec, the decoded-chunk cache)
- Modify:
  - `src/svar3/mod.rs`
  - `Cargo.toml`: `zstd` becomes non-optional; remove `dep:zstd` from the `conversion` feature
  - `src/svar3/layout.rs`: `CHUNK_CODEC_BIN = "chunk_codec.bin"` and `Paths3::chunk_codec_bin()`
  - `src/svar3/meta.rs`: `FEATURE_COLD_CHUNKS`, added to `KNOWN_REQUIRED`; `FORMAT_MINOR = 5`; `declare_cold_chunks()`
  - `src/svar3/reader.rs`: `OpenOptions3.chunk_cache_bytes`, `ContigReader3` loads `chunk_codec.bin`, `chunk_bytes`, `check_crc`, `chunk`, `verify_checksums`
- Test: unit tests in `cold.rs` and `reader.rs`

**Interfaces:**
- Produces:
  - In `cold.rs`:
    - `#[repr(u8)] pub enum Codec { Hot = 0, Z = 1, H = 2 }`
    - `impl TryFrom<u8> for Codec`: errors on 3 and above.
    - `pub fn z_encode(hot: &[u8], level: i32) -> Vec<u8>`
    - `pub fn z_decode(stored: &[u8]) -> Result<Vec<u8>, ChunkError>`
    - `pub struct ChunkCache`, with `new(max_bytes: u64)` and `get_or_insert(row: u64, f: impl FnOnce() -> Result<Vec<u8>, ReadError>) -> Result<Arc<[u8]>, ReadError>`. It is `Sync`, behind a `Mutex`, evicts least-recently-used, and never caches an entry larger than `max_bytes`.
  - In `reader.rs`:
    - `pub fn chunk_codec(&self, row: u64) -> Codec`
    - `fn hot_chunk(&self, row: u64) -> Result<ChunkBytes<'_>, ReadError>`, where `enum ChunkBytes<'a> { Mapped(&'a [u8]), Owned(Arc<[u8]>) }` derefs to `[u8]`.
    - Decoding dispatches on codec: Z → `z_decode`; H → Task 2's `h_decode`, called with the row's `HCtx` (Task 2 Interfaces).
    - `chunk()` and `verify_checksums` hash and parse the hot bytes.

- [ ] **Step 1: Write the failing tests.** Build a hot store with the writer, rewrite its `chunks.bin` and offsets so every chunk is Z, and write `chunk_codec.bin` (test helper `zify_store(path)` in `reader.rs` tests):
  - `z_store_reads_equal_hot`: `hap_calls` for every chunk and hap, `dense_slot`, and `site` are identical between the hot and Z stores.
  - `cold_crc_checks_rebuilt_bytes`: flip one byte of a Z chunk's payload so that zstd still decodes (search for a flip position that decodes, inside the test). Expect `ReadError` for that chunk with `verify=true`, and `verify_checksums` reports it.
  - `tiny_cache_still_reads`: `chunk_cache_bytes = 1`, then reads equal the hot store.
  - `codec_3_is_refused`: `chunk_codec.bin` holds 3, so a read returns an error naming the unknown codec.
  - `absent_codec_file_is_hot`: today's stores read unchanged.
  - `meta.rs`: `declare_cold_chunks_is_idempotent`.
- [ ] **Step 2: Run** `pixi run -e lint test-rust -- svar3::cold svar3::reader` → FAIL.
- [ ] **Step 3: Implement** the items above. Decode on cache miss, then insert. Codec-0 rows never touch the cache. Thread `chunk_cache_bytes` from `OpenOptions3` (default 512 MiB) through to `ContigReader3`. Every place that currently takes `&[u8]` from `chunk_bytes` gets the bytes from `hot_chunk` instead.
- [ ] **Step 4: Run** the Step 2 command, then `cargo check --no-default-features`, then the full `pixi run -e lint test-rust` → PASS.
- [ ] **Step 5: Commit** `feat(svar3): per-chunk codec container and zstd cold chunks`.

### Task 2: H codec (hap-major call lists)

**Files:**
- Create: `src/svar3/cold_h.rs`
- Modify: `src/svar3/mod.rs`
- Test: unit tests and proptest in `cold_h.rs`

**Interfaces:**
- Consumes:
  - `chunk::{ChunkView, ChunkIn, SiteIn, FormatIn, encode_chunk, CallKind}`
  - `sitelist::SiteList` (`row_of_in`, `pos_at`, `key_at`)
- Produces:
  - `pub struct HCtx<'a> { pub snp: SiteList<'a>, pub indel: SiteList<'a>, pub tile_start: u32, pub ploidy: u8, pub format_is_float: &'a [bool] }`. These are the chunk's callset site lists; `tile_start` and `ploidy` come from the reader.
  - `pub fn h_encode(hot: &[u8], ctx: &HCtx, level: i32) -> Result<Vec<u8>, ChunkError>`
  - `pub fn h_decode(stored: &[u8], ctx: &HCtx) -> Result<Vec<u8>, ChunkError>`. Returns the exact hot bytes.

- [ ] **Step 0: Confirm which `SiteIn` fields the site list determines** (`pos`, `key`, and `dup` from row order are certain). Check `del_len` and `cont_start` against `write.rs:293`. Store every field the site list does not determine as an extra zstd column, so that H stays a bijection. Write the finding as a doc comment at the top of `cold_h.rs`.
- [ ] **Step 1: Write the failing tests:**
  - `h_roundtrip_matches_hot_bytes` (proptest). Generate inputs with `chunk.rs`'s test generators `gen_chunk` and `gen_chunk_with_fields(seed, n_haps, n_snp, n_indel)` (`chunk.rs:1630`; make them `pub(crate)` inside `#[cfg(test)]`), so cases with and without FORMAT fields are both covered. Build matching site lists with `sitelist::encode`. Assert `h_decode(h_encode(hot)) == hot`.
  - Fixed cases, each asserting byte equality:
    - `h_continuation_rows`
    - `h_duplicate_pos_key`
    - `h_missing_absent_flag`: no missing calls, so the column is omitted and the flag bit is 0
    - `h_format_float_and_int`
  - `h_hapdict_chunk`: add once the hap-dictionary plan's Task 3 has merged. Encode with `HapCoding::Dict { log2_s: 6 }`; the H round trip returns the same bytes.
  - `h_corrupt_is_error`: truncate the payload, or point a call index past `n_sites`. Expect `Err(ChunkError::Corrupt(_))`, never a panic.
- [ ] **Step 2: Run** `pixi run -e lint test-rust -- svar3::cold_h` → FAIL.
- [ ] **Step 3: Implement** the columns per spec §5.2, in order: sites, calls, missing (flag-gated), fields, then the Step 0 extras. Encoding:
  - Each column is LEB128 values, zstd'd separately at `level`.
  - A small header holds the column byte lengths and the flags.
  - `h_decode` rebuilds a `ChunkIn` and calls `encode_chunk`.
  - In `h_encode`, re-encode once and assert byte equality. If the bytes differ, return `ChunkError::Corrupt("h: not a bijection")`; the caller then falls back to another codec.
- [ ] **Step 4: Run** the Step 2 command → PASS.
- [ ] **Step 5: Commit** `feat(svar3): H cold codec`.

### Task 3: Compressed callset site lists (`sites.bin.zst`)

**Files:**
- Modify:
  - `src/svar3/layout.rs`: `SITES_BIN_ZST`, plus the `Paths3` method for the per-callset, per-class path
  - `src/svar3/reader.rs`: `Bytes` gains an owned variant; `CallsetSites` loads `sites.bin.zst` when `sites.bin` is absent
  - `src/svar3/cold.rs`: `sites_encode`, `sites_decode`
- Test: unit tests in `cold.rs` and `reader.rs`

**Interfaces:**
- Produces:
  - `pub fn sites_encode(sites_bin: &[u8], level: i32) -> Vec<u8>`: columns (position deltas, keys), zstd'd.
  - `pub fn sites_decode(zst: &[u8]) -> Result<Vec<u8>, String>`: the exact `sites.bin` bytes.

- [ ] **Step 1: Write the failing tests:**
  - `sites_roundtrip`: random ascending `(pos, key)` lists (proptest) → `sitelist::encode` → `sites_encode` → `sites_decode` gives identical bytes.
  - `reader_opens_zst_site_lists`: replace each `sites.bin` with `sites.bin.zst`; reads and `call_rate` equal the hot store.
- [ ] **Step 2: Run** `pixi run -e lint test-rust -- svar3::cold svar3::reader` → FAIL.
- [ ] **Step 3: Implement.** Decode into memory on open. The `committed` length check in `meta.json` applies to the `.zst` file.
- [ ] **Step 4: Run** the Step 2 command → PASS.
- [ ] **Step 5: Commit** `feat(svar3): zstd callset site lists for cold stores`.

### Task 4: `compress` / `decompress`, `storage`, `chunk_cache`, CLI, docs

**Files:**
- Create:
  - `src/svar3/compress.rs` (feature `conversion`): whole-store rewrite
  - `tests/test_svar3_cold.py`
- Modify:
  - `src/svar3/py.rs`: `svar3_compress`, `svar3_decompress`; `chunk_cache` on the reader constructor
  - `python/genoray/_svar3.py`: `compress`, `decompress`, `storage`, `__init__(..., chunk_cache="512MiB")`
  - `python/genoray/_cli/_svar3.py` and `python/genoray/_cli/__main__.py`: `compress svar3`, `decompress svar3`
  - `src/svar3/view.rs` (`compose_meta`): `cold_chunks` is carried by union. `write_view` writes hot stores only.
  - `skills/genoray-api/SKILL.md`
  - `docs/source/svar.md` (one subsection)

**Interfaces:**
- Consumes: Task 1 `Codec`, `z_encode`; Task 2 `h_encode`, `HCtx`; Task 3 `sites_encode`.
- Produces:
  - `pub fn compress_store(src: &Path, out: &Path, codecs: &[Codec], level: i32, threads: Option<usize>) -> Result<(), ConversionError>`. A non-hot source chunk is copied as is; each hot chunk is encoded with every codec in `codecs`, smallest wins, ties to the lower id. It also writes `sites.bin.zst` and declares the feature.
  - `pub fn decompress_store(src: &Path, out: &Path, threads: Option<usize>) -> Result<(), ConversionError>`. Writes hot chunks, `sites.bin`, no `chunk_codec.bin`, and removes `cold_chunks`.
  - Python signatures: exactly as in Global Constraints.

- [ ] **Step 1: Write the failing tests** in `tests/test_svar3_cold.py`. Use a `vcfixture` cohort of 24 samples with phased shared haplotypes, SNPs and indels, `./.` at 2%, and DP as a FORMAT field; plus a genotype-only copy.
  - `test_compress_reads_identical`: test both copies, and `codecs` set to `("Z",)`, `("H",)` and `("Z", "H")`. Check:
    - `decode(missing=True)`, `region_counts`, `region_ilen`, `dense_slab`, `call_rate`, `ilen_prefix`, and fields: all equal the hot store
    - `storage == "cold"`
    - `"cold_chunks"` is in `features.required`
    - `verify()` passes
  - `test_decompress_restores_bytes`: `decompress(compress(x))` has `chunks.bin`, `chunk_offset.bin`, `chunk_len.bin`, `chunk_crc32.bin` and `sites.bin` byte-identical to `x`, and has no `cold_chunks`.
  - `test_append_then_recompress`: after `append`, `storage == "mixed"`. After a second `compress`, the cold chunks are byte-identical to the first run's. `storage == "cold"`.
  - `test_cold_store_ops`: `concat(cold, hot)` declares `cold_chunks` and reads equal the sources'. `write_view` of a cold store gives `storage == "hot"` and equal reads. `subset_contigs` and `split_by_contig` keep `chunk_codec.bin`.
  - `test_chunk_cache_arg`: `SparseVar3(p, chunk_cache="1KiB")` and `chunk_cache=0` both read correctly. A bad string raises `ValueError`.
  - `test_compress_cli`: run `genoray compress svar3 IN OUT` and `genoray decompress svar3 OUT BACK` through typer's `CliRunner`. Check the round trip.
  - `test_compress_deterministic`: `threads=1` and `threads=4` give byte-identical stores.
- [ ] **Step 2: Run** `pixi run maturin develop --release && pixi run pytest tests/test_svar3_cold.py -v` → FAIL.
- [ ] **Step 3: Implement.** Process chunks in parallel with rayon, then write in row order. Docstrings: Google style, like the existing `SparseVar3` methods. Update SKILL.md:
  - Add `compress`, `decompress`, `storage` and `chunk_cache=` to the `SparseVar3` bullets and the `_svar3.py` signature list.
  - Add the CLI commands to the `_cli` line.
  - Add the `cold_chunks` note to "Format versions".
- [ ] **Step 4: Run** the Step 2 command, then `pixi run test`, `pixi run typecheck`, and `pixi run -e lint lint` → PASS.
- [ ] **Step 5: Commit** `feat(svar3): compress and decompress stores to the cold tier`.

### Task 5: Benchmarks, gates, trained dictionaries

**Files:**
- Modify:
  - `scripts/bench_svar3/size_report.py` (report stored vs hot bytes, by codec)
  - `scripts/bench_svar3/cold_cost.py` (add a `--trained-dict` measurement)
  - `docs/superpowers/notes/2026-12-04-svar3-measurements.md` (new section "Cold tier")

- [ ] **Step 1: Build the stores, hot and cold:** kgp22, kgp1, GDC chr22, biobank-width synthetic, DP+GQ, GDC with VAF, and one with no-calls (spec §10).
- [ ] **Step 2: Run the benches:**
  - `size_report.py`
  - `read_bench.py`
  - `usecase_bench.py` with `lai`, `hap-stream` and `cross`
  - `lai_ingest_bench.py`

  Run each hot and cold, with a cold page cache (`echo 3 > /proc/sys/vm/drop_caches` if permitted; otherwise fresh copies of the files).
- [ ] **Step 3: Check the gates:**
  - Goal 1: the Task 4 parity tests pass.
  - Goal 2: whole store ≤ 0.30× of hot on kgp, ≤ 0.50× on GDC.
  - Goal 3: cold bulk-read throughput ≥ 0.5× of hot.
  - If a gate fails, report the gap with numbers. Do not tune the gates.
- [ ] **Step 4: Measure a per-contig trained zstd dictionary** (spec §5.5) on GDC chr22 and kgp22, for Z and H. Report the saving. If it is ≥ 5% on either store, open a follow-up issue `svar3: trained zstd dictionary for cold chunks`, quoting the numbers. Implementing it is out of this plan's scope.
- [ ] **Step 5: Write up the results** in the measurements note, then commit `docs(svar3): cold tier measurements`.
