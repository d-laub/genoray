# Native PGEN decoder (clean room) — design

Date: 2026-12-19. Issue: #252. Supersedes the "Rejected alternative: a native
Rust PGEN decoder" section of `2026-07-12-pgen-to-svar2-design.md`.

## Intent

`from_pgen` (SVAR3 and SVAR2) decodes through `pgenlib`'s Python API
(`src/pgen_reader.rs`). pgenlib holds the GIL through `read_alleles_range`,
so the planner pins one reader per contig, and every variant crosses the
boundary as a dense `2·N` int32 row (8 MB at 1M samples) that the pipeline
immediately re-sparsifies. At biobank width (500k–1M WGS samples) this is the
ceiling on PGEN → SVAR3. A native, GIL-free decoder that emits sparse carriers
straight from PGEN's own sparse encodings removes it.

## Goals

- **Complete from day one.** Every storage mode (0x01 PLINK1 `.bed`, 0x02–0x04
  fixed width, 0x10, 0x11 extensions, 0x20/0x21 external index), every
  header-format value (0–7 and fused 8–12, 14), every main-track type (0–7,
  incl. LD and inverted LD), multiallelic patch sets (all widths), hardcall
  phase, and all ten auxiliary tracks (biallelic / multiallelic / phased /
  phased-multiallelic dosages) decoded and validated.
- **Max throughput at 1M samples.** Per-variant work is O(nnz + difflist
  length) for sparse records and O(N/32) word ops for dense ones; no
  per-sample branch over N. No GIL anywhere. Intra-contig sharding enabled.
  Target: `from_pgen` at n1M ≤ the VCF path's 97 s on the same corpus
  (`/root/svar3-biobank-data`), ideally encoder-bound.
- **Parity.** SVAR2/SVAR3 stores written via the native path are
  byte-identical to the pgenlib path on every fixture and on the biobank
  corpus. Decoder outputs equal pgenlib's `read_alleles_and_phasepresent_range`
  and `read_dosages_range` on every fixture.
- **Clean-room provenance**, documented (below).

## Non-goals

- Writing PGEN (except a test-only encoder, below).
- Replacing pgenlib in the Python `PGEN` class (`genoray/_pgen.py`). Follow-up
  issue; the decoder crate is built so that swap is small.
- Format changes to SVAR2/SVAR3.

## Anti-goals

- Any plink-ng / pgenlib / genoio source read, copied, or paraphrased.
- Silent acceptance of malformed files (panics, UB, or wrong genotypes on
  corrupt input). Every spec "must" is checked or makes decode fail.
- Non-deterministic output across thread counts / shard plans.
- Behavior-changing env vars; a runtime fallback to pgenlib (one obvious way).

## Clean-room protocol

- **Sole format input:** `pgen_spec.pdf`, plink-ng commit
  `a3b2fa0cd588bdea936d1c379af7d33ea547d8bf` (2026-11-28), sha256
  `a8a9b1a5b9ac60393ff53023348d38c16372f5b8ca67c2133cfc7dc45d826e90`. Text at
  `/root/pgen-spec/spec.txt` for implementers; not vendored (its license is
  unstated), referenced by URL + hash in `pgen-codec/PROVENANCE.md`.
- **Behavioral oracle:** pgenlib and plink2 used only as black boxes (their
  public Python API / CLI) to generate fixtures and golden outputs.
- Implementers must not open plink-ng sources, pgenlib's installed package
  sources (`.pyx`, `.pxd`, `.cc`, `.h`), or genoio. Where the spec is silent
  (e.g. allele order for unphased hets, multiallelic dosage semantics of
  `read_dosages_range`), behavior is set by differential testing and the
  finding is recorded in `PROVENANCE.md`.
- Caveat stated plainly: the model writing the code may have seen plink-ng in
  pretraining; the protocol is spec-only authoring plus black-box testing, and
  that is what is documented.

## Approaches considered

1. **Keep pgenlib, patch around the GIL** (pool of processes, shared memory).
   Removes the GIL convoy but keeps the dense 8 MB/variant boundary and adds
   IPC. Rejected: the densify→re-sparsify waste is the main cost at 1M.
2. **Port genoio's decoder.** Rejected in the 2026-07 spec (no multiallelic,
   no allele-code API, missing modes); "complete day one" makes it worse.
3. **Clean-room Rust decoder crate emitting sparse carriers (chosen).** New
   workspace crate `pgen-codec` (MIT, no pyo3), a native `RecordSource` in
   `_core`, pgenlib removed from the conversion path.

## Architecture

### Crate `pgen-codec/` (workspace member, like `svar2-codec`)

Pure Rust, `#![forbid(unsafe_code)]` except an audited `simd` module if
measurement justifies it. Modules:

- `bits` — little-endian packed 1/2/4-bit arrays over `u64` words, varint,
  uintN readers, bounds-checked `Cursor` over `&[u8]`.
- `difflist` — difflist (with/without 2-bit categories) and 64-bit deltalist
  decode, both streaming (iterate) and bulk (into `Vec<u32>` + packed cats).
  Validates L ≤ ⌊N/8⌋, strictly increasing IDs, group sizes.
- `header` — `PgenHeader::parse(&[u8], n_samples_hint)` for all modes;
  external index (`.pgen.pgi`) loading for 0x20/0x21; extensions parsed and
  ignored; per-variant `(type, byte_range, allele_count)` lookup, with block
  offsets so lookups touch only one block's arrays. Provisional-REF flags
  exposed. Mode 0x01 needs `n_samples` from `.psam`.
- `main_track` — decode types 0–7 into a `Genovec` (packed 2-bit, `u64`
  words) **or** a sparse `(sample, category)` list, whichever the record's
  encoding makes cheap; LD reference state (`LdRef`) kept per reader in the
  cheap form of the last non-LD record; inversion for type 3. PLINK1 2-bit
  remap for mode 0x01.
- `multiallelic` — category-1 and category-2 patch sets, formats 0/1/15, all
  widths, applied in ascending sample order to yield per-sample allele pairs.
- `phase` — phasepresent / phaseinfo; yields per-het (phased, swapped).
- `dosage` — tracks 3–10: existence (difflist / bitarray / fixed-width),
  uint16 values, rare-ALT deltalists, int16 dosage-phase; consistency rules
  validated (cheap ones always, full multiallelic sums behind a `validate`
  option that tests enable).
- `reader` — `PgenFile` (mmap, `MADV_SEQUENTIAL` per range) and
  `VariantDecoder` (per-thread state: LD ref, scratch). API:
  `decode(var_idx, &Want, &mut Out)` where `Want` selects
  hardcalls / phase / dosage-kinds and `Out` gets
  - `carriers`: ascending `(hap_col, allele)` non-REF calls (allele −1 =
    missing), phase-resolved exactly like pgenlib's allele codes;
  - `het_phase`: per-het phased flag (for `PhaseFlags`);
  - dense or sparse dosages per requested kind.
  Sample subsetting: a `SampleMap` (file sample → output sample, sentinel for
  dropped) applied during carrier emission; ascending output order when the
  map is monotone, sort per record otherwise.
  Sequential decode from an arbitrary `var_idx` backs up to the nearest
  preceding non-LD record (bounded by the 2^16 block start, where LD is
  forbidden).
- `testenc` (feature `testenc`, dev only) — a spec-derived **encoder** able
  to emit every mode / record type / track, incl. ones plink2 never writes
  (0x01, 0x02–0x04, 0x20, 0x11 with extensions, fused 8–14, type 3, 24-bit
  patch widths). Drives proptest round-trips against a naïve reference model
  of the genotypes (`Vec<Option<(u8,u8)>>` + phase + dosages).

### Integration in `_core`

- `src/pgen_native.rs`: `NativePgenRecordSource: RecordSource` — wraps
  `VariantDecoder` + existing `PvarReader`; emits `Calls::Sparse(Carriers)`,
  `PhaseFlags`, and dosage `FormatVals` (dense per sample, as today; sparse
  if `FormatVals::ByCarrier` fits parity). Region filtering logic moves over
  unchanged from `PgenRecordSource`.
- Sharding: remove the P = 1 pin. `plan_pgen_units` balances units by
  **record bytes** from the header (cf. W4's byte-balanced VCF units), keeps
  the existing position padding; each unit's decoder starts at the backed-up
  non-LD record and discards pre-`fetch_lo` output.
- Planner (`budget.rs`): replace the pgenlib-fit PGEN RAM law and the
  GIL-derived contig-concurrency ceiling with the native per-reader cost
  (≈ N/4 B LD ref + scratch + carriers), refit by measurement.
- Python: `_open_pgen_readers` / pgenlib objects leave the conversion path;
  `run_svar3_pgen_conversion` / SVAR2's equivalent take paths + a sample index
  list in output order. `src/pgen_reader.rs` (pyo3 pgenlib source) deleted.
  pgenlib stays a dependency for `genoray/_pgen.py` and tests.

## Verification

- Unit + proptest in `pgen-codec` (testenc round-trips over every feature,
  N ∈ {1, 2, 7, 8, 15, 16, 255, 256, 65535, 65536, 2^24 boundary via sparse
  records}).
- Golden differential: plink2-made fixtures (phased / unphased / mixed,
  missing, multiallelic up to ≥ 18 ALTs, HDS/DS dosages, LD-heavy haplotype
  blocks, N < 8, single-sample fused, `.pvar.zst`, mode 0x01 from `--make-bed`)
  dumped through pgenlib to `.npz`; Rust tests compare every array.
- E2E: SVAR2 and SVAR3 stores byte-identical vs the pgenlib path (captured
  before deletion) on fixtures; biobank corpus (plink2 `--make-pgen` of
  `n100k_1Mb` and `n1M_1Mb`) byte-identical, with wall / RSS / per-group CPU
  in the PR.
- `cargo fuzz` targets for header and record decode: no panics, no OOM.

## Decided

- Separate crate `pgen-codec`, MIT, spec-only provenance file.
- Native path replaces pgenlib for SVAR2 and SVAR3 `from_pgen`; no fallback,
  no flag.
- Parity target is the current pgenlib path's output, bit for bit.

## Left to the builders

SIMD vs SWAR, exact LD-ref representation switch-over, batch sizes, unit byte
targets, planner constants — chosen by measurement and recorded in the PR.
