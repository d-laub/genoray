# SVAR3 hot hap dictionary Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Run independent tasks in parallel with superpowers:dispatching-parallel-agents (see "Parallel schedule"). Implementers: Sonnet or a weaker model; use a stronger model only for a second pass after a critical failure.

**Goal:** Encode each SVAR3 chunk's carrier and missing calls as per-window hap dictionaries whenever that is smaller than today's SV3C encoding, with identical reads.

**Architecture:** A new module `src/svar3/hapdict.rs` holds the dictionary's cost model, encoder and zero-copy view. `encode_chunk` (the writer's single encoder entry, `chunk.rs:452`) costs legacy against the dictionary at `S ∈ {32, 64, 128, 256}`, then sets required flag bit 0 (`HAP_DICT`) when the dictionary wins. `ChunkView`/`HapRun` dispatch on the flag, so the reader (`reader.rs`) and every public read run unchanged. A required `meta.json` feature `hap_dict` makes older readers refuse such stores.

**Tech Stack:** Rust (pyo3 extension, `proptest`), Python 3 (`pytest`, `vcfixture`), pixi.

**Spec:** `docs/superpowers/specs/2026-12-17-svar3-hapdict-design.md` ("spec §N"). Parent spec: `docs/superpowers/specs/2026-12-03-svar3-design.md`.

## Global Constraints

- Directory and data layout exactly as spec §5.2 and §5.3 (16-byte directory entries; `log2_s` 5..=9; `bw(x) = max(1, ceil(log2(x)))` = `route::site_index_width`).
- Pattern ids: 0 = empty pattern (not stored), others `1..=U_k` in order of first appearance by haplotype index (spec §4).
- Windows are over the chunk's global site index (SNP class, then indel class), `[k*S, (k+1)*S)`; they ignore the class boundary (spec §4).
- Choice per chunk: smallest exact bit cost; ties → legacy, then smaller `S` (spec §7). Never picked when the chunk has FORMAT fields (spec §5.6).
- Output byte-identical at any thread count (spec §4).
- Feature name `hap_dict`, **required**; `FORMAT_MINOR` 4 → 5 (`cold_chunks` is 4) (`src/svar3/meta.rs:48`). Declared iff some chunk sets the flag (spec §6).
- `concat`/`compose_meta`: feature union for `hap_dict`, like `phasing` (spec §6).
- No public API change. `skills/genoray/SKILL.md` gains one "Format versions" line (Task 2).
- Conventional Commits; never edit `CHANGELOG.md`; no behavior-changing environment variables.
- Rebuild the extension before Python tests: `pixi run maturin develop --release`. Rust tests: `pixi run -e lint test-rust` (or `cargo test --no-default-features --features conversion`).

## Review Focus

1. **A region query whose `[a, b)` crosses the SNP/indel boundary inside one window.** Expect exactly the calls of both class ranges, none from the gap. Test: Task 3 `dict_window_spans_class_boundary`.
2. **A hap with only missing calls in a window** (carrier part empty, missing part non-empty), on a `missingness="recorded"` store. Expect `decode(missing=True)` and `dense_slab` `SLAB_MISSING` to match the legacy encoding. Test: Task 3 `dict_missing_only_pattern` and Task 5 Python parity.
3. **A chunk where every haplotype is empty in some window** (`U_k = 0`, `w_k = 0`, zero id bits). Expect reads to return nothing and no out-of-bounds read. Test: Task 1 `encode_window_with_no_patterns`.
4. **A store that mixes dictionary and legacy chunks, then `append`, `concat` with a non-dict store, and `write_view`.** Expect reads identical to the source, and `hap_dict` declared on the output iff a dictionary chunk exists. Test: Task 5 `test_hapdict_store_ops`.
5. **Corrupt dictionary bytes** (id `> U_k`, a local index `>= n_k`, a pattern index past the window end). Expect `ChunkError::Corrupt`, never a panic. Test: Task 3 `dict_corrupt_is_error`.

## Parallel schedule

- Wave 1 (parallel): **Task 1** (codec) and **Task 2** (format feature).
- Wave 2 (parallel, after Task 1): **Task 3** (read path) and **Task 4** (write routing).
- Wave 3: **Task 5** (end-to-end parity) after Tasks 2-4.
- Wave 4: **Task 6** (benchmarks and gates) after Task 5.

---

### Task 1: Dictionary codec (cost, encode, parse)

**Files:**
- Create: `src/svar3/hapdict.rs`
- Modify: `src/svar3/mod.rs` (add `pub mod hapdict;`)
- Test: unit tests in `src/svar3/hapdict.rs`

**Interfaces:**
- Consumes: `chunk::{SiteIn, CallKind, ChunkError}`, `route::site_index_width` (= `bw`), `site_table::{word_at, rd_u32}` bit helpers (`pub(super)`; widen to `pub(crate)` if needed).
- Produces:
  - `pub const FLAG_HAP_DICT: u16 = 1;`
  - `pub const DICT_LOG2_S: [u8; 4] = [5, 6, 7, 8];`
  - `pub fn dict_cost_bits(sites: &[&SiteIn], n_haps: u32, log2_s: u8) -> u64`: exact bits of directory + id rows + data, padding included.
  - `pub fn encode_dict(sites: &[&SiteIn], n_haps: u32, log2_s: u8) -> (Vec<u8>, Vec<u8>)`: (directory section, data section), each padded to 8 bytes.
  - `pub struct DictView<'a>` with `pub fn parse(dir: &'a [u8], data: &'a [u8], n_sites: u32, n_haps: u32) -> Result<Self, ChunkError>`, `pub fn log2_s(&self) -> u8`, `pub fn n_win(&self) -> u32`, `pub fn pattern_id(&self, hap: u32, win: u32) -> u32`, `pub fn for_each_local(&self, win: u32, pid: u32, kind: CallKind, f: impl FnMut(u32)) -> Result<(), ChunkError>` (ascending local indices), and `pub fn count(&self, win: u32, pid: u32, kind: CallKind) -> Result<u32, ChunkError>`.

- [ ] **Step 1: Write the failing tests** in `hapdict.rs` `mod tests`:
  - `roundtrip_every_window_size`: 64 haps copying 4 founders over 300 sites (some sites with missing calls); for each `log2_s` in `DICT_LOG2_S`, encode, parse, and for every (hap, site) assert carrier/missing membership equals the input.
  - `ids_follow_first_appearance`: haps `[A, B, A, empty, C]` in one window → ids `[1, 2, 1, 0, 3]`.
  - `cost_matches_encoded_len`: `dict_cost_bits(..) == 8 * (dir.len() + data.len())` for the same inputs.
  - `encode_window_with_no_patterns`: a window where every hap is empty → `U_k = 0`, `w_k = 0`, `pattern_id == 0` for all haps.
  - `part_mode_ties_go_sparse`: a pattern whose sparse carrier part costs exactly `n_k` bits is stored sparse (mode bit 0).
- [ ] **Step 2: Run** `cargo test --no-default-features --features conversion svar3::hapdict` → FAIL (module missing).
- [ ] **Step 3: Implement** the items above per spec §5.2-5.3. Hash per-(window, hap) carrier and missing bit rows with a `HashMap<(Vec<u64>, Vec<u64>), u32>` keyed in first-appearance order; part mode = cheaper exact bits, ties sparse; sparse carrier count `bw(n_k + 1)` bits; sparse missing count implied by the pattern's end. `parse` validates the directory against `n_sites`/`n_haps` and the section lengths; per-pattern checks happen lazily in `for_each_local`/`count` (id `<= U_k`, index entry inside the window, locals `< n_k`, ascending).
- [ ] **Step 4: Run** the same command → PASS.
- [ ] **Step 5: Commit** `feat(svar3): hap dictionary codec`.

### Task 2: `hap_dict` format feature

**Files:**
- Modify: `src/svar3/meta.rs` (constants, `KNOWN_REQUIRED`, `FORMAT_MINOR`, `declare_hap_dict`), `src/svar3/view.rs:1250` (`compose_meta` union), `skills/genoray/SKILL.md` (Format versions line)
- Test: `tests/test_svar3_format.py`, unit test in `meta.rs`

**Interfaces:**
- Produces: `pub const FEATURE_HAP_DICT: &str = "hap_dict";` in `meta.rs`; `KNOWN_REQUIRED = &[FEATURE_HAP_DICT]`; `pub fn declare_hap_dict(&mut self)` on `Meta3` (adds to `features.required` once, sets `format_minor = max(format_minor, 5)`); `pub fn has_hap_dict(&self) -> bool`.

- [ ] **Step 1: Write the failing tests:**
  - Rust `meta.rs`: `declare_hap_dict_is_idempotent` (twice → one entry in `required`, `format_minor == 5`).
  - Python `test_svar3_format.py::test_hap_dict_required_feature_is_known`: edit a store's `meta.json` to add `"hap_dict"` to `required`; `SparseVar3(store)` opens without error (today: refused as unknown).
  - Python `test_svar3_format.py::test_concat_unions_hap_dict`: two single-contig stores, one with `hap_dict` added to `required` via `_edit_meta`; `SparseVar3.concat(out, [a, b])` succeeds and `out/meta.json` `features.required == ["hap_dict"]`.
  - Update `test_new_store_declares_minor_and_checksum` only if a store from that fixture now uses the dictionary (Task 5 decides; leave as is here).
- [ ] **Step 2: Run** `pixi run maturin develop --release && pixi run pytest tests/test_svar3_format.py -k "hap_dict"` → FAIL.
- [ ] **Step 3: Implement** the constants and methods; `FORMAT_MINOR = 5`; in `compose_meta`, remove `hap_dict` from the must-match comparison and declare it on the output if any source has it (mirror the `phasing` exception at `view.rs:1201`/`1267`). Add to SKILL.md "Format versions": "SVAR3 stores may declare the required feature `hap_dict` (format_minor 5, genoray ≥ the release that ships it); older genoray refuses them by name."
- [ ] **Step 4: Run** the Step 2 command and `cargo test ... svar3::meta` → PASS.
- [ ] **Step 5: Commit** `feat(svar3): hap_dict required feature`.

### Task 3: Read path over dictionary chunks

**Files:**
- Modify: `src/svar3/chunk.rs` (`ChunkView::parse*`, `site_subidx` parse when the flag is set, `HapRun`, `run_calls_impl`, `run_has`, `run_has_finish`, `run_has_trusted`, `dense_slot`, `dense_slot_at`, `format_cols`), `KNOWN_REQUIRED_FLAGS` = `FLAG_HAP_DICT`
- Test: unit tests in `src/svar3/chunk.rs`

**Interfaces:**
- Consumes: Task 1 `DictView`, `FLAG_HAP_DICT`.
- Produces: `pub fn is_hap_dict(&self) -> bool` on `ChunkView`; `HapRun` holds either the legacy views or `(dict: DictView<'a>, hap: u32)`; every existing public `ChunkView` method keeps its signature. On dictionary chunks `dense_slot*` return `None` and `format_cols` returns `Ok(None)`. Also `pub fn encode_chunk_with(c: &ChunkIn, coding: HapCoding) -> Vec<u8>` and `pub enum HapCoding { Legacy, Dict { log2_s: u8 } }` (test hook; Task 4 uses them).

- [ ] **Step 1: Write the failing tests** (proptest where marked), each comparing a chunk encoded with `HapCoding::Legacy` against the same `ChunkIn` with `HapCoding::Dict { log2_s }` for every `log2_s` in `DICT_LOG2_S`:
  - `dict_reads_equal_legacy` (proptest over `seed`, `n_haps`, `n_snp`, `n_indel` like `chunk_roundtrip` at `chunk.rs:1887`, inputs from the test generator `gen_chunk(seed, n_haps, n_snp, n_indel)` with `c.format.clear()`): for every hap, `hap_calls` over random ranges, both `CallKind`s, gives equal output; `run_has`/`run_has_trusted` agree at every site; `site`/`candidate_range` unchanged.
  - `dict_window_spans_class_boundary`: 40 SNP + 40 indel sites, `S = 32`, query ranges straddling index 40.
  - `dict_missing_only_pattern`: one hap with only missing calls in a window.
  - `dict_corrupt_is_error`: flip an id to `U_k + 1`, a local index to `n_k`, and a pattern-index entry past the window; each read returns `Err(ChunkError::Corrupt(_))`.
  - `unknown_flag_still_refused`: flag bit 1 set → `ChunkError::UnknownFlags`.
- [ ] **Step 2: Run** `cargo test --no-default-features --features conversion svar3::chunk` → FAIL.
- [ ] **Step 3: Implement.** `encode_chunk_with(.., Dict)` writes the flag, `n_dense_c = n_dense_m = 0`, `site_subidx` `first` columns only, Task 1's sections in the `hap_index`/`hap_runs` slots, and an empty `fields`; panic if `c.format` is non-empty. `run_calls_impl` on a dictionary run: windows `a >> log2_s ..= (b - 1) >> log2_s`, read the id, `for_each_local`, keep locals inside `[a, b)` after adding `k << log2_s`. `CallLoc` for dictionary calls is `CallLoc::Sparse(0)` (never used: no FORMAT).
- [ ] **Step 4: Run** the Step 2 command, then the whole Rust suite `pixi run -e lint test-rust` → PASS.
- [ ] **Step 5: Commit** `feat(svar3): read hap dictionary chunks`.

### Task 4: Writer routing

**Files:**
- Modify: `src/svar3/chunk.rs` (`encode_chunk`, new `legacy_cost_bits`), `src/svar3/write.rs` (declare the feature after a contig's chunks), `src/svar3/view.rs` (`write_view` declares it), append path in `write.rs`
- Test: unit tests in `chunk.rs`; `tests/test_svar3_write.py`

**Interfaces:**
- Consumes: Task 1 `dict_cost_bits`, `DICT_LOG2_S`; Task 3 `encode_chunk_with`, `HapCoding`; Task 2 `Meta3::declare_hap_dict`.
- Produces: `pub fn choose_coding(c: &ChunkIn) -> HapCoding`; `pub fn legacy_cost_bits(c: &ChunkIn) -> u64` (exact bits of today's `hap_index` + `hap_runs` + the dense flag and rank columns of `site_subidx`); `pub fn chunk_uses_hap_dict(bytes: &[u8]) -> bool` (reads header flag bit 0). `encode_chunk(c)` becomes `encode_chunk_with(c, choose_coding(c))`.

- [ ] **Step 1: Write the failing tests:**
  - `choose_legacy_with_format_fields`: a shared-haplotype `ChunkIn` with one `FormatIn` → `HapCoding::Legacy`.
  - `choose_dict_when_shared`: 1024 haps copying 4 founders over 500 sites → `Dict { .. }`, and `encode_chunk(c).len() < encode_chunk_with(c, Legacy).len()`.
  - `choose_legacy_when_private`: every carrier private to one hap (GDC-like) → `Legacy`.
  - `choose_ties_prefer_legacy_then_smaller_s`: a hand-built case where two `S` cost the same → the smaller `log2_s`.
  - `legacy_cost_matches_len`: `legacy_cost_bits` equals 8 × the legacy chunk's `hap_index` + `hap_runs` + `site_subidx` dense-part bytes.
  - Python `test_svar3_write.py::test_shared_haplotypes_declare_hap_dict`: a `vcfixture` VCF with 32 samples whose phased haplotypes copy 3 founders over 300 SNPs → store `meta.json` has `"hap_dict"` in `features.required` and `format_minor == 5`; a VCF with only private singletons → no `hap_dict`, `required == []`.
- [ ] **Step 2: Run** the Rust tests and `pixi run maturin develop --release && pixi run pytest tests/test_svar3_write.py -k hap_dict` → FAIL.
- [ ] **Step 3: Implement** `choose_coding`: skip the dictionary when `!c.format.is_empty()`; else cost legacy and each `log2_s`; ties → legacy, then smaller `log2_s`. The writer calls `Meta3::declare_hap_dict` iff any chunk it wrote passes `chunk_uses_hap_dict`; same in `write_view` and `append`.
- [ ] **Step 4: Run** the Step 2 commands → PASS.
- [ ] **Step 5: Commit** `feat(svar3): route chunks to the hap dictionary by exact cost`.

### Task 5: End-to-end parity

**Files:**
- Create: `tests/test_svar3_hapdict.py`
- Modify: whichever existing test asserts `features.required == []` on a store that now uses the dictionary (expected only `test_svar3_format.py::test_new_store_declares_minor_and_checksum`; assert on the fixture's actual chunks instead of a fixed list)

**Interfaces:**
- Consumes: Tasks 2-4 through the public API only.

- [ ] **Step 1: Write the tests** in `test_svar3_hapdict.py`, on a `vcfixture` cohort of 40 samples, phased, haplotypes copying 4 founders with 5% random flips, SNPs and indels (`_random_vcf`-style allele mix from `test_svar3_ops.py:32`), and `./.` calls at 2% of entries:
  - `test_hapdict_used`: the store declares `hap_dict`.
  - `test_hapdict_decode_matches_vcf`: `decode(missing=True)` over 20 random regions equals genotypes read with `genoray.VCF` (carriers and no-calls per haplotype).
  - `test_hapdict_reads_match_legacy_store`: build the same cohort with one sample's DP as a FORMAT field (forces legacy on every chunk) vs genotype-only; `decode`, `region_counts`, `region_ilen`, `dense_slab`, `call_rate`, `ilen_prefix` all equal (fields ignored).
  - `test_hapdict_store_ops`: `append` a second phased cohort, `concat` with a GDC-like private-singleton store, `subset_contigs`, `write_view` → reads equal the sources'; `hap_dict` declared iff any output chunk uses it; `verify()` passes on all.
- [ ] **Step 2: Run** `pixi run pytest tests/test_svar3_hapdict.py -v` → PASS (failures here are bugs in Tasks 2-4; fix them in place).
- [ ] **Step 3: Run** the full suite `pixi run test` and `pixi run -e lint test-rust` → PASS.
- [ ] **Step 4: Commit** `test(svar3): end-to-end hap dictionary parity`.

### Task 6: Benchmarks and gates

**Files:**
- Modify: `scripts/bench_svar3/page_model.py` (dictionary sections: directory entries, id row, window data), `docs/superpowers/notes/2026-12-04-svar3-measurements.md` (new section "Hap dictionary")
- Possibly modify: `src/svar3/reader.rs` (per-call pattern memo; only under Step 4)

- [ ] **Step 1: Build stores** with `pixi run python -m scripts.bench_svar3.convert` for kgp22, kgp1, GDC chr22, biobank-width synthetic, DP+GQ, plus kgp22 unphased (`bcftools +setGT -- -t a -n u`; check `1|0` comes out `0/1`), on this branch and on `main`.
- [ ] **Step 2: Run** `size_report.py`, `page_model.py`, `read_bench.py`, `usecase_bench.py` (`gvl-haps`, `lai`, `hap-stream`, `cross`), `lai_ingest_bench.py`, and conversion time and peak RAM.
- [ ] **Step 3: Check the gates** (spec §2, §7, §8): carrier + missing payload ≤ 0.65× on kgp22 and kgp1; GDC chunks byte-identical; DP+GQ unchanged; pages ≤ +1 per occupied tile; random read throughput ≥ 0.9×; conversion ≤ 1.2×. Record the unphased result without gating it.
- [ ] **Step 4: Only if read throughput fails:** add the per-call (window, pattern) memo to `slab_tile` and the batch decode loop in `reader.rs`, rerun Step 2, and report both numbers.
- [ ] **Step 5: Write up** results in the measurements note (tables in the note's existing style) and commit `docs(svar3): hap dictionary measurements`.
