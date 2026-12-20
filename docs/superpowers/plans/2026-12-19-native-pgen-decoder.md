# Native PGEN Decoder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A clean-room, GIL-free Rust PGEN decoder (`pgen-codec` crate) that replaces pgenlib in SVAR2/SVAR3 `from_pgen`, emitting sparse carriers, with byte-identical stores.

**Architecture:** New workspace crate `pgen-codec/` (pure Rust, no pyo3) decodes every PGEN mode/track from `pgen_spec.pdf`. `_core` gets `NativePgenRecordSource` emitting `Calls::Sparse`, byte-balanced intra-contig sharding, and a refit planner law. pgenlib leaves the conversion path.

**Tech Stack:** Rust 2024, memmap2, thiserror, proptest; Python (pixi, pytest), plink2 + pgenlib as black-box oracles only.

**Spec:** `docs/superpowers/specs/2026-12-19-native-pgen-decoder-design.md`

## Global Constraints

- **Clean room.** Sole format source: `/root/pgen-spec/spec.txt` (text of `pgen_spec.pdf`, plink-ng commit `a3b2fa0c`, sha256 `a8a9b1a5…6e90`). NEVER open plink-ng sources, pgenlib's installed package files (`.pyx`/`.pxd`/`.cc`/`.h`/`.so` strings), or genoio; never web-search for their code. pgenlib/plink2 may only be *run* (Python API / CLI). Where the spec is silent, decide by black-box differential test and record the finding in `pgen-codec/PROVENANCE.md`.
- Crate `pgen-codec`: `license = "MIT OR Apache-2.0"`, no pyo3, `#![forbid(unsafe_code)]` (a `simd` module may opt out later only with measurement + review).
- Malformed input → `Err(PgenError)`, never panic, never unbounded allocation (cap allocations by remaining input bytes or `N`).
- No env vars that change behavior; no runtime fallback to pgenlib.
- Determinism: output independent of thread count / shard plan.
- Commits: Conventional Commits, end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. prek hooks are installed; they must pass.
- Commands: Rust crate tests `cargo test -p pgen-codec`; core tests `pixi run -e lint test-rust`; Python `pixi run pytest <file>`; rebuild extension `pixi run maturin develop --release` (only tasks that touch `_core`).

## Review Focus

1. Corrupt/truncated input (cut at every byte, random bytes, huge varints) → error, no panic/OOM. Pinned in Task 10.
2. `samples=` in non-psam order or a sparse subset → carriers in ascending *output* column order. Pinned in Task 9.
3. A decode range starting on an LD-compressed record (mid-run, near a 2^16 block boundary) equals the sequential decode. Pinned in Task 9.
4. N edge cases: N<8 (difflists always empty), N=1 (fused encodings), N not a multiple of 4/32, N≥2^24 (uint32 difflist ids). Pinned in Tasks 7/10.
5. Header allele counts absent while multiallelic, or disagreeing with `.pvar` ALT count → clear error. Pinned in Task 9.

---

## File Structure

```
pgen-codec/
  Cargo.toml, README.md, PROVENANCE.md
  src/lib.rs          re-exports
  src/error.rs        PgenError, Result                      (T1)
  src/bits.rs         Cursor, varint, uintN, packed 1/2/4-bit (T1)
  src/genovec.rs      Genovec (2-bit packed over u64)          (T1)
  src/cats.rs         Cats (sparse-or-dense categories)        (T1)
  src/difflist.rs     difflist + 64-bit deltalist              (T1)
  src/header.rs       StorageMode, PgenHeader, RecordInfo      (T2)
  src/main_track.rs   decode_main, LdRef                       (T3)
  src/multiallelic.rs Patches, parse_patches                   (T4)
  src/phase.rs        Phase, parse_phase                       (T5)
  src/dosage.rs       Dosages, parse_dosage_tracks             (T6)
  src/testenc/        spec-derived encoder, feature "testenc"  (T7)
  src/reader.rs       PgenFile, SampleMap, Want, VariantDecoder, DecodedVariant (T9)
  tests/golden.rs     differential vs pgenlib dumps            (T9)
  tests/roundtrip.rs  proptest testenc→reader, garbage input   (T10)
tests/data/pgen_native/
  make_fixtures.py    VCF→plink2 fixtures + pgenlib golden .npz + golden store manifests (T8)
src/pgen_native.rs    NativePgenRecordSource                   (T11)
src/pgen_shard.rs     byte-balanced units                      (T12)
src/budget.rs         native PGEN law                          (T12)
```

## Dependency waves

- **Wave 0:** T1 (scaffold + primitives) ∥ T8 (fixtures/golden — Python, independent).
- **Wave 1 (parallel, after T1):** T2, T3, T4, T5, T6, T7.
- **Wave 2:** T9 (after T2–T6, T8). T10 after T7+T9.
- **Wave 3:** T11 (after T9) ∥ T10.
- **Wave 4:** T12 (after T11). Then T13 (perf, after T12) and T14 (cleanup/docs, after T13).

Each task runs in its own worktree branched from `feat/native-pgen` and is merged back by the coordinator.

---

### Task 1: Crate scaffold + primitives

**Files:** Create `pgen-codec/{Cargo.toml,README.md,PROVENANCE.md,src/lib.rs,src/error.rs,src/bits.rs,src/genovec.rs,src/cats.rs,src/difflist.rs}`; stub files for `header.rs main_track.rs multiallelic.rs phase.rs dosage.rs reader.rs` containing only the Produces-signatures of T2–T6/T9 with `todo!()` bodies (so wave-1 tasks are file-disjoint). Modify root `Cargo.toml` `[workspace] members = ["svar2-codec", "pgen-codec"]`. `pgen-codec/Cargo.toml` declares every dep later tasks need up front (`thiserror`, `memmap2`, `libc`; optional `proptest`; `[features] testenc = ["dep:proptest"]`; dev-deps `proptest`, `ndarray`, `ndarray-npy`) and `lib.rs` declares every module incl. `#[cfg(feature = "testenc")] pub mod testenc;` with an empty stub, so wave-1 tasks never touch `Cargo.toml`/`lib.rs`.

**Interfaces — Produces:**
```rust
// error.rs
#[derive(Debug, thiserror::Error)]
pub enum PgenError {
    #[error("truncated {what} at byte {offset}")] Truncated { what: &'static str, offset: u64 },
    #[error("invalid {what}: {detail}")]          Invalid { what: &'static str, detail: String },
    #[error("unsupported {what}: {detail}")]      Unsupported { what: &'static str, detail: String },
    #[error(transparent)]                         Io(#[from] std::io::Error),
}
pub type Result<T> = std::result::Result<T, PgenError>;

// bits.rs
pub struct Cursor<'a> { /* buf, pos */ }
impl<'a> Cursor<'a> {
    pub fn new(buf: &'a [u8]) -> Self; pub fn pos(&self) -> usize; pub fn remaining(&self) -> usize;
    pub fn u8(&mut self, what: &'static str) -> Result<u8>;
    pub fn uint_le(&mut self, width: usize, what: &'static str) -> Result<u64>; // width 1..=8
    pub fn varint(&mut self, what: &'static str) -> Result<u64>;            // base-128, ≤10 bytes, overflow → Invalid
    pub fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8]>;
}
pub fn bytes_to_represent(x: u64) -> usize;           // spec 2.3.1: 255→1, 256→2, 2^16→3, 2^24→4 (min 1)
pub fn get_bits(packed: &[u8], i: usize, width: u8) -> u64;  // LE packed, width ∈ {1,2,4,8,16,24}
pub fn check_zero_tail(packed: &[u8], n_elems: usize, width: u8, what: &'static str) -> Result<()>;

// genovec.rs — 2-bit categories, 32 per u64, LE (sample i at bits 2*(i%32))
pub struct Genovec { words: Vec<u64>, n: u32 }
impl Genovec {
    pub fn new_filled(n: u32, cat: u8) -> Self;
    pub fn from_packed(bytes: &[u8], n: u32) -> Result<Self>;   // bytes.len() == ceil(n/4); tail bits must be 0
    pub fn n(&self) -> u32; pub fn get(&self, s: u32) -> u8; pub fn set(&mut self, s: u32, c: u8);
    pub fn words(&self) -> &[u64];
    pub fn count(&self, cat: u8) -> u32;                         // popcount-based, no per-sample loop
    pub fn swap_0_2(&mut self);                                  // word-parallel
    pub fn for_each_not(&self, base: u8, f: impl FnMut(u32, u8)); // word-parallel skip of `base` samples, ascending
}

// cats.rs — one record's genotype categories: 0 hom-ref, 1 het, 2 hom-alt, 3 missing
pub enum Cats {
    /// every sample is `base` except `ids` (strictly ascending), whose categories are `cats[i] != base`
    Sparse { n: u32, base: u8, ids: Vec<u32>, cats: Vec<u8> },
    Dense(Genovec),
}
impl Cats {
    pub fn n(&self) -> u32; pub fn get(&self, s: u32) -> u8; pub fn count(&self, cat: u8) -> u32;
    pub fn samples_in(&self, cat: u8, out: &mut Vec<u32>);           // ascending
    pub fn for_each_nonref(&self, f: impl FnMut(u32, u8));           // category != 0, ascending
    pub fn to_genovec(&self) -> Genovec;
}

// difflist.rs
#[derive(Default)] pub struct Difflist { pub ids: Vec<u32>, pub cats: Vec<u8> } // cats empty when !with_cats
pub fn parse_difflist(cur: &mut Cursor, n_samples: u32, with_cats: bool, out: &mut Difflist) -> Result<()>;
pub fn parse_deltalist64(cur: &mut Cursor, bound: u64, out: &mut Vec<u64>) -> Result<()>;
```
Difflist validation (spec 2.3.1): `L ≤ ⌊N/8⌋`; ids strictly increasing and `< N`; each non-last group's varint bytes equal its stored size (`byte+63`); category tail bits zero. Deltalist (2.3.2): `L < 2^31`, deltas > 0, indexes `< bound`, group sizes are plain uint16.

- [ ] **Step 1:** Write tests in each module (`#[cfg(test)]`): spec 2.3.1 worked example (N=488377, L=79, ids 5000..=395000 step 5000, with cats) decodes exactly; spec 2.3.7 example deltalist (`02 0a 00 05`, bound 2000) → `[10, 15]`; `bytes_to_represent` table above; varint of 10 bytes with overflow → `Invalid`; `Genovec::for_each_not` on n=70 with three non-base samples yields exactly those; `from_packed` rejects nonzero tail bits; `Cursor::take` past end → `Truncated`.
- [ ] **Step 2:** `cargo test -p pgen-codec` → fails (unimplemented).
- [ ] **Step 3:** Implement. `PROVENANCE.md`: spec URL, commit, sha256, clean-room rules, empty "Black-box findings" section.
- [ ] **Step 4:** `cargo test -p pgen-codec` passes; `cargo clippy -p pgen-codec -- -D warnings` clean.
- [ ] **Step 5:** Commit `feat(pgen-codec): scaffold crate with bit/difflist primitives`.

### Task 2: Header and record index

**Files:** `pgen-codec/src/header.rs`.

**Interfaces — Consumes:** T1 `Cursor`, `PgenError`. **Produces:**
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageMode { Bed, Fixed, FixedDosage, FixedPhasedDosage, Var, VarExt, ExtIndex, ExtIndexExt } // 0x01,02,03,04,10,11,20,21
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordInfo { pub rtype: u8, pub offset: u64, pub len: u32 }
pub struct PgenHeader { /* … */ }
impl PgenHeader {
    /// `pgen` = whole file (mmap). `index` = external index file bytes (required for 0x20/0x21, else must be None).
    /// `n_samples` from .psam; must equal the header's N where stored; required for mode 0x01.
    pub fn parse(pgen: &[u8], index: Option<&[u8]>, n_samples: u32) -> Result<Self>;
    pub fn mode(&self) -> StorageMode; pub fn n_variants(&self) -> u32; pub fn n_samples(&self) -> u32;
    pub fn is_variable_width(&self) -> bool;
    pub fn records(&self, lo: u32, hi: u32, out: &mut Vec<RecordInfo>) -> Result<()>;   // touches only blocks overlapping [lo,hi)
    pub fn allele_counts(&self, lo: u32, hi: u32, out: &mut Vec<u32>) -> Result<bool>; // false = not stored (out untouched)
    pub fn provisional_ref(&self, v: u32) -> Result<Option<bool>>;                      // None = not stored in PGEN
    pub fn ld_anchor(&self, v: u32) -> Result<u32>;  // greatest u ≤ v whose main-track type (rtype & 7) ∉ {2,3}
    pub fn record_bytes(&self, lo: u32, hi: u32) -> Result<u64>;
}
```
Rules: §2.2.2–2.2.6. Fixed-width record lengths with `W = ceil(N/4)`: 0x02 → W (rtype 0); 0x03 → W+2N (rtype 0x40); 0x04 → W+4N (rtype 0xc0); 0x01 → W, `n_variants = (len-3)/W`, remainder must be 0, rtype reported as 0 with mode Bed (main-track decoder remaps). Fused encodings 8–12, 14 per §2.2.3 (validate N==1 for 12/14; reject invalid entry values; 13/15 → `Unsupported`). Allele-count width = bits 4–5 bytes; prov-ref bits 6–7. Extensions (0x11/0x21): parse flag varints (reject bits past 1<<255), optional footer offset, lengths, skip bodies; the record area starts after them. Validate: block offsets monotone and in-file; each block's records end exactly at the next block offset (or file/footer end); first record of each block not LD (types 2/3); record len ≤ 4294736160.

- [ ] **Step 1:** Tests: the §2.2.7 example header (N=1092, M=39728178, byte 11=0x81) built in-test as bytes up to the first type/length arrays — assert block-offset count 607 and that record #0's offset parses as 99325313; `records()` on a hand-built 3-variant 0x10 file (4-bit types, 1-byte lengths); 0x02 and 0x01 length math for N=5; fused mode 9 entries → (type,len) table; external index mode with `index=None` → `Invalid`; LD record at block start → `Invalid`; `ld_anchor` over types `[0,2,2,1,3]` → `[0,0,0,3,3]`.
- [ ] **Step 2–4:** fail → implement → `cargo test -p pgen-codec header` passes.
- [ ] **Step 5:** Commit `feat(pgen-codec): parse PGEN headers for all storage modes`.

### Task 3: Main data track + LD

**Files:** `pgen-codec/src/main_track.rs`.

**Interfaces — Consumes:** T1 `Cursor`, `Cats`, `Genovec`, `Difflist`, `parse_difflist`; T2 `StorageMode`. **Produces:**
```rust
#[derive(Default)] pub struct LdRef { /* last non-LD record's Cats, or empty */ }
impl LdRef { pub fn clear(&mut self); }
/// Decodes the main track starting at `cur` (record start). Leaves `cur` at the first aux track.
/// Non-LD records update `ld`. Types 2/3 with an empty `ld` → Invalid.
pub fn decode_main(cur: &mut Cursor, rtype: u8, mode: StorageMode, n: u32, ld: &mut LdRef, out: &mut Cats) -> Result<()>;
```
Per §2.3.3: PLINK1 remap `0→2,1→3,2→1,3→0`; type 0 → `Cats::Dense`; type 1 → choose representation by the less-common count (Sparse with base = more-common-lower category when the bitarray's set count is small, else Dense — decide by measurement, both must be correct); type 4/6/7 → `Sparse{base:0/2/3}` straight from the difflist; type 5 → `Sparse{base:0, ids:[]}`; types 2/3 → patch a copy of `ld` (merge two sorted lists when `ld` is Sparse, else Dense patch), type 3 then `0↔2`. Enforce "every difflist entry must change its sample's category" and type-1 length `< ⌊N/16⌋` and first-byte ∈ {1,2,3,5,6,9}. Reuse buffers: no allocation per record in steady state.

- [ ] **Step 1:** Tests per type 0–7 on hand-built N=37 records (compare `Cats::to_genovec()` with expected 2-bit vectors), LD chain `[type4, type2, type3, type2]` against expected, type-2-without-ref → `Invalid`, type-4 entry with cat 0 → `Invalid`, Bed remap.
- [ ] **Step 2–4:** fail → implement → pass.
- [ ] **Step 5:** Commit `feat(pgen-codec): decode main data track incl. LD compression`.

### Task 4: Multiallelic patch sets

**Files:** `pgen-codec/src/multiallelic.rs`.

**Interfaces — Consumes:** T1 `Cursor`, `Cats`, `parse_difflist`, `get_bits`. **Produces:**
```rust
#[derive(Default)] pub struct Patches {
    pub het: Vec<(u32, u32)>,        // (sample, k): REF/ALTk, k ≥ 2; ascending sample
    pub hom: Vec<(u32, u32, u32)>,   // (sample, a, b): ALTa/ALTb, 1 ≤ a ≤ b, not (1,1); ascending sample
}
/// Track #1 (§2.3.4). `n_alleles` = A (REF + ALTs), ≥ 3.
pub fn parse_patches(cur: &mut Cursor, cats: &Cats, n_alleles: u32, out: &mut Patches) -> Result<()>;
```
Formats 0/1/15 for both nibbles; reserved 2..14 → `Unsupported`; first byte 0xff → `Invalid`; J>0/K>0 rules; cat-1 value widths `{2:0,3:1,4-5:2,6-17:4,18-257:8,258-65537:16,…:24}` (value = k−2); cat-2 pair widths `{2 ALTs: 1-bit hom-ALT2 flag, 3-4:2,5-16:4,17-256:8,257-65536:16,…:24}` (value = allele−1, first ≤ second); allele indices must be < A.

- [ ] **Step 1:** Tests: A=3 cat-1 format 0 (zero width); A=4 1-bit; cat-2 with 2 ALTs (hom-ALT2 vs ALT1/ALT2); cat-2 A=4 example "ALT1-ALT3 = 4-bit value 8" from the spec; format 1 (difflist) for both; 0xff → Invalid; allele ≥ A → Invalid.
- [ ] **Step 2–4:** fail → implement → pass. **Step 5:** Commit `feat(pgen-codec): decode multiallelic hard-call patch sets`.

### Task 5: Hardcall phase track

**Files:** `pgen-codec/src/phase.rs`.

**Interfaces — Produces:**
```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub enum HetPhase { Unphased, Unswapped, Swapped }
#[derive(Default)] pub struct Phase { /* n_het, present bits (empty ⇒ all phased), swapped bits over phased hets */ }
impl Phase {
    pub fn n_het(&self) -> u32;
    pub fn het(&self, j: u32) -> HetPhase;     // j-th het in ascending sample order; O(1) amortized when iterated in order
    pub fn iter(&self) -> impl Iterator<Item = HetPhase> + '_;
}
/// Track #2 (§2.3.5). `n_het` = H > 0 (which calls count as "heterozygous" is fixed by the reader, Task 9).
pub fn parse_phase(cur: &mut Cursor, n_het: u32, out: &mut Phase) -> Result<()>;
```
Bit-level layout: with phasepresent the phaseinfo starts at the next byte boundary; without, at bit 1 of byte 0. Phasepresent must have ≥1 set bit. Tail bits zero.

- [ ] **Step 1:** Tests: H=5 explicit present `[1,0,1,1,0]` + swapped `[0,1,1]`; H=9 all-phased (bit0 clear) with phaseinfo crossing a byte; present-all-zero → Invalid. **Step 2–4.** **Step 5:** Commit `feat(pgen-codec): decode hardcall phase track`.

### Task 6: Dosage tracks 3–10

**Files:** `pgen-codec/src/dosage.rs`.

**Interfaces — Consumes:** T1 primitives, `Cats`. **Produces:**
```rust
#[derive(Default)] pub struct Dosages {
    pub ids: Vec<u32>,            // samples with a track-4 value, ascending (all N for fixed-width: bit5 clear, bit6 set)
    pub values: Vec<u16>,         // track 4, parallel to ids; 65535 = missing (fixed-width only)
    pub rare: Vec<(u64, u16)>,    // tracks 5/6: (s·2^b + a−2, dosage)
    pub dphase: Vec<(u32, i16)>,  // tracks 7/8: (index into ids, left−right ×2^14); -32768 = missing (fixed-width)
    pub rare_dphase: Vec<(u64, i16)>, // tracks 9/10
}
/// Parses tracks 3..=10 per rtype bits 5–7. No-op (clears out) when bits 5,6,7 are all zero.
pub fn parse_dosage_tracks(cur: &mut Cursor, rtype: u8, n: u32, n_alleles: u32, variable_width: bool,
                           cats: &Cats, validate: bool, out: &mut Dosages) -> Result<()>;
/// Total-ALT dosage of `s` on a 0..2 scale or None if missing, honoring hard-call inference (§2.3.6). Sample-at-a-time helper for tests.
pub fn total_alt_dosage(d: &Dosages, cats: &Cats, s: u32) -> Option<f32>;
```
Always validate: value ranges (≤ 2^15, rare ∈ [1,2^15], |δ| ≤ 2^14), deltalist bounds, low-b-bit allele < A−2, ≤255 pairs per sample, track 9 ⊆ track 5. `validate=true` adds hard-call consistency (§2.3.6/2.3.7 sums) and §2.3.9 inequalities.

- [ ] **Step 1:** Tests: §2.3.6 example (N=488377, bitarray existence, 0x3000 ×5000 then 0x6000) → spot-check `values[5000]==0x6000`, `ids.len()==244189`; §2.3.7 example (N=1000, A=4) → `rare == [(10,4096),(15,8192)]`; fixed-width 0x40 record with 65535 missing; dphase bitarray with zero set → Invalid; validate catches |16384c−v|>8192.
- [ ] **Step 2–4.** **Step 5:** Commit `feat(pgen-codec): decode dosage and phased-dosage tracks`.

### Task 7: Spec-derived test encoder

**Files:** `pgen-codec/src/testenc/{mod.rs,model.rs,encode.rs,strategy.rs}` behind feature `testenc` (`[features] testenc = ["dep:proptest"]`, proptest also a dev-dep).

**Interfaces — Produces:**
```rust
pub struct ModelVariant { pub n_alleles: u32, pub gts: Vec<Option<(u32, u32)>>, /* None = missing */
    pub phase: Vec<Option<bool>>,  /* per sample: Some(swapped) iff phased het */
    pub dosage: Option<Vec<Option<ModelDosage>>> }
pub struct ModelDosage { pub per_allele: Vec<u16> /* ALT1..: u_a, 2^15 scale */, pub dphase: Option<Vec<i16>> }
pub struct EncodeOpts { pub mode: u8 /*0x01..0x21*/, pub header_fmt: u8 /*0..=12,14*/, pub store_allele_counts: bool,
    pub prov_ref: u8, pub main_choice: MainChoice /* Auto|ForceType(u8) */, pub use_ld: bool, pub extensions: bool }
pub struct Encoded { pub pgen: Vec<u8>, pub index: Option<Vec<u8>> }
pub fn encode(n_samples: u32, vars: &[ModelVariant], opts: &EncodeOpts) -> Encoded;
pub fn arb_dataset() -> impl proptest::strategy::Strategy<Value = (u32, Vec<ModelVariant>, EncodeOpts)>;
```
Must be able to emit every record type 0–7 (incl. inverted LD), patch formats 0/1, all widths (cap A in strategies at ~300 but unit-test 24-bit width once with sparse data), phasepresent on/off, every dosage-existence layout, all modes and fused header formats. Written from the spec only; independent of the decoder (do not import decode modules).

- [ ] **Step 1:** Tests: encoding the §2.3.1/§2.3.7 examples reproduces their exact bytes; every `EncodeOpts` combination in `arb_dataset` produces a file whose header bytes 0–2 match the mode. **Step 2–4.** **Step 5:** Commit `test(pgen-codec): spec-derived PGEN encoder for round-trip tests`.

### Task 8: plink2 fixtures, pgenlib golden outputs, golden store manifests

**Files:** Create `tests/data/pgen_native/make_fixtures.py`, `tests/data/pgen_native/README.md`; outputs under `tests/data/pgen_native/out/` (gitignored, regenerated by the script; add it to `pixi.toml` `gen` task). Append findings to `pgen-codec/PROVENANCE.md`.

**Produces:** for each fixture `<name>`: `<name>.pgen/.pvar[.zst]/.psam` (or `.bed/.bim/.fam`), `<name>.golden.npz` with arrays `alleles (V, 2N) int32` and `phasepresent (V, N) bool` from `read_alleles_and_phasepresent_range`, `dosages (V, N) float32` from `read_dosages_range` (where dosages exist), `allele_counts (V,) uint32`; and `<name>.<svar2|svar3>.<variant>.manifest.json` = `{relative file path: sha256}` of stores written by the **current pgenlib path** for variants `full`, `subset` (every 3rd sample, reversed order), `region` (middle third of contig), `dosage` (when available), excluding fields the script proves are volatile (diff two runs; record which).

Fixtures (msprime or `tests/data/gen_vcfs.py`-style synthetic VCFs): `biallelic_unphased` (N=200), `phased` (N=200, all phased), `mixed_phase` (some `/`), `missing` (5% `./.`), `multiallelic` (A up to 6, cat-1 and cat-2 patches), `many_alleles` (A=20 and A=260 sites), `dosage_ds` (`dosage=DS`), `dosage_hds` (`dosage=HDS`, phased dosages), `multiallelic_dosage`, `ld_blocks` (haplotype blocks → LD-compressed records; assert ≥1 type-2 and ≥1 type-3 record exists by parsing the header in Python — or log counts per type from pgenlib-free byte parsing), `tiny_n3` (N=3), `single_sample` (N=1, fused header), `n_257` (uint16 ids), `bed_mode` (`plink2 --make-bed`), `vzs` (`.pvar.zst`), `two_contigs` (chr1+chr2, ≥70k variants on one contig so a 2^16 block boundary exists), `pgi` (external index if plink2 can write one; else note "plink2 cannot emit 0x20" in PROVENANCE).

Black-box findings to determine and record (with the fixture that shows it): allele order of an unphased het (REF/ALTk → `[0,k]`?) and of unphased/phased ALTx/ALTy; whether "heterozygous hard-calls" H in the phase track includes ALTx/ALTy hets; `read_dosages_range` semantics for multiallelic sites, for samples without a stored dosage, and for missing; how pgenlib reports half-missing input (`--vcf-half-call r`).

- [ ] **Step 1:** Write the script; run `pixi run python tests/data/pgen_native/make_fixtures.py`; it must print the per-fixture record-type histogram and finish without error.
- [ ] **Step 2:** Run it twice; manifests identical (determinism).
- [ ] **Step 3:** Commit `test: PGEN fixtures with pgenlib golden outputs and store manifests` (script + README + PROVENANCE findings; not `out/`).

### Task 9: Reader facade + golden differential tests

**Files:** `pgen-codec/src/reader.rs`, `pgen-codec/tests/golden.rs` (reads `.npz` via `ndarray-npy` dev-dep; skipped with a printed notice if `tests/data/pgen_native/out` is absent).

**Interfaces — Consumes:** T2–T6. **Produces:**
```rust
pub struct PgenFile { /* mmap(s), PgenHeader */ }
impl PgenFile {
    /// `index`: external index path; None ⇒ `<pgen>.pgi` is tried for modes 0x20/0x21.
    pub fn open(pgen: &std::path::Path, index: Option<&std::path::Path>, n_samples: u32) -> Result<Self>;
    pub fn header(&self) -> &PgenHeader;
    pub fn decoder<'a>(&'a self, lo: u32, hi: u32, samples: &'a SampleMap, want: Want) -> Result<VariantDecoder<'a>>;
}
pub struct SampleMap { /* file sample → output sample (u32::MAX = dropped), monotone flag */ }
impl SampleMap {
    pub fn identity(n: u32) -> Self;
    pub fn new(n_file: u32, out_to_file: &[u32]) -> Result<Self>; // duplicates / out-of-range → Invalid
    pub fn n_out(&self) -> u32;
}
#[derive(Clone, Copy, Debug, Default)] pub struct Want { pub phase: bool, pub dosage: bool }
#[derive(Default)] pub struct DecodedVariant {
    pub vidx: u32, pub n_alleles: u32,
    pub hap_cols: Vec<u32>,  // strictly ascending 2·out_sample + hap, non-REF calls only
    pub alleles: Vec<i32>,   // parallel; k ≥ 1 = ALTk, −1 = missing
    pub any_phased_het: bool, pub any_unphased_het: bool, // over kept samples (only when want.phase)
    pub dosage: Vec<f32>,    // want.dosage: per output sample, NaN = missing, pgenlib read_dosages_range semantics
}
impl<'a> VariantDecoder<'a> {
    /// Decodes the next variant of [lo, hi). `n_alleles_hint` = .pvar ALT count + 1; must match header counts when stored;
    /// required when the header has none and the record has bit 3 set. Returns false after hi.
    pub fn next_variant(&mut self, n_alleles_hint: Option<u32>, out: &mut DecodedVariant) -> Result<bool>;
}
```
Allele assignment must match the T8 findings exactly. Decoding starts at `header.ld_anchor(lo)`, decoding only main tracks until `lo`. Per-variant cost: O(non-ref + difflist) for sparse records; no per-sample loop over N except Dense cats and dense dosages. `madvise(Sequential)` over the range's bytes. Reuse all buffers.

- [ ] **Step 1:** Golden tests: for every fixture, decode all variants with identity map and `Want{phase:true,dosage:true}`; expand `hap_cols/alleles` to dense `(2N)` and assert equal to `alleles` row; assert `any_*_het` equals the phasepresent row reduced over hets; dosage equal with NaN==NaN (bitwise). Same with a reversed every-3rd-sample `SampleMap` against the golden rows gathered in that order. Range test: for `two_contigs`, `decoder(lo, hi)` for 50 random `lo` (incl. 65535, 65536, an LD-record index) equals the sequential decode's slice. Mismatched `n_alleles_hint` → Invalid; missing hint with multiallelic and no header counts → Invalid.
- [ ] **Step 2–4:** fail → implement → `cargo test -p pgen-codec --test golden` passes.
- [ ] **Step 5:** Commit `feat(pgen-codec): sparse VariantDecoder matching pgenlib on all fixtures`.

### Task 10: Round-trip properties + garbage-input robustness

**Files:** `pgen-codec/tests/roundtrip.rs`.

**Consumes:** T7 `encode`, `arb_dataset`; T9 reader. Tests: (a) `encode → PgenFile → decode` equals the model for `arb_dataset()` (≥ 2000 cases in CI-length config); explicit cases N ∈ {1,2,3,7,8,15,16,31,32,33,255,256,257}, and one N = 2^24+3 dataset with only sparse (type 4/5) records; (b) every prefix truncation of 20 encoded files → `Err`, never panic; (c) proptest random bytes after a valid magic/mode → `Err` or `Ok`, never panic, peak alloc bounded (assert via a counting global allocator in the test binary: < 64 × input len + 16 MiB); (d) single-bit flips of valid files never panic.
- [ ] Steps: write → run (expect failures to drive fixes in owning modules; fix them in this task with a test per bug) → pass → commit `test(pgen-codec): round-trip and malformed-input properties`.

### Task 11: `_core` integration (SVAR2 + SVAR3 `from_pgen`)

**Files:** Modify `Cargo.toml` (dep `pgen-codec = { path = "pgen-codec" }`), `src/record_source.rs` (add `Carriers::from_sorted_parts(cols: Vec<u32>, alleles: Vec<i32>) -> Self`, debug-asserting invariants), create `src/pgen_native.rs`, modify `src/orchestrator.rs` (`SourceSpec::Pgen` fields → `file: Arc<PgenFile>`, `dosage_files: Vec<Arc<PgenFile>>`, `samples: Arc<SampleMap>`; drop `readers/dosage_readers/sample_perm`), `src/svar3/py.rs` `run_svar3_pgen_conversion` and `src/lib.rs` `run_pgen_conversion_pipeline` (take `sample_idx: Vec<u32>` in output order instead of reader objects + `sample_perm`; open files in Rust), `python/genoray/_svar3.py::_pgen_job` and `_svar2.py::from_pgen` (stop calling `_open_pgen_readers`; pass `sample_idx` = psam indices of selected samples in output order and dosage pgen paths), tests `tests/test_pgen_native_parity.py`.

**Produces:** `pub struct NativePgenRecordSource; impl RecordSource` — same region/overlap filtering and `global_idx` semantics as `PgenRecordSource`; `Calls::Sparse(Carriers::from_sorted_parts(..))`; `phase_flags()` from `any_*_het`; dosages as `FormatVals::Dense` scalars (unchanged shape). Leave `pgen_reader.rs` compiled but unused until Task 14 (do not delete yet).

- [ ] **Step 1:** `tests/test_pgen_native_parity.py`: for every T8 manifest, write the store with the native path and assert per-file sha256 equals the manifest (minus recorded volatile fields).
- [ ] **Step 2:** Run → fails. **Step 3:** Implement; `pixi run maturin develop --release`. **Step 4:** parity tests + `pixi run pytest tests/ -k "pgen"` + `pixi run -e lint test-rust` pass.
- [ ] **Step 5:** Commit `feat: native PGEN record source for from_pgen (no pgenlib, no GIL)`.

### Task 12: Intra-contig sharding + planner

**Files:** `src/pgen_shard.rs`, `src/orchestrator.rs` (PGEN branch), `src/budget.rs`, `python/genoray/_svar2.py` / `_svar3.py` (remove the P=1 pin and its comment), tests in those modules + `tests/test_pgen_native_parity.py` (add `threads ∈ {1, 4, 32}` parametrization).

**Produces:** `pub fn plan_pgen_units_by_bytes(positions: &[u32], record_bytes: &[u64] /* per variant, from header */, max_shards: usize, target_unit_bytes: u64, pad: u32) -> Vec<PgenUnit>` — split points chosen on cumulative bytes, then the existing position padding; each unit opens its own `VariantDecoder` over `[fetch_lo, fetch_hi)` (LD back-up is internal to the decoder). Budget: replace the pgenlib RAM law + GIL concurrency ceiling (`budget.rs:572` area) with a native law: per reader ≈ `N/4 + carriers` bytes; fit constants from a measured sweep (n100k corpus, threads 8/32/120), record the fit in the PR and a comment.

- [ ] Steps: unit tests (byte-balanced split: one huge record → its own unit; equal bytes → equal-count; coverage without gaps) → stores byte-identical across thread counts on every fixture → commit `perf: byte-balanced intra-contig PGEN sharding`.

### Task 13: Biobank benchmark and tuning

**Files:** `scripts/bench_svar3/biobank_pgen.py` (mirrors `biobank_convert.py`; JSON with wall, cpu_s_by_group, peak RSS, planner line), PR notes.

- [ ] **Step 1:** `plink2 --vcf /root/svar3-biobank-data/vcf/n{100k,1M}_1Mb.vcf.gz --make-pgen --out /root/svar3-biobank-data/pgen/n{100k,1M}_1Mb` (record type histogram).
- [ ] **Step 2:** Baseline: pgenlib path from `main` (separate worktree) at n100k (and n1M if it finishes < 2 h) → stores + timings in `/root/svar3-biobank-data/results/pgen_baseline_*`.
- [ ] **Step 3:** Native path at t120: stores byte-identical to baseline; target n1M wall ≤ 97 s (VCF path). Profile (`perf`, frame pointers) and optimize decoder/emission hot spots with measurements in commit messages; re-verify byte identity after each change.
- [ ] **Step 4:** Commit `perf(pgen-codec): …` per optimization; bench script commit `chore(bench): biobank PGEN conversion bench`.

### Task 14: Remove pgenlib from conversion, docs, provenance

**Files:** delete `src/pgen_reader.rs` and its `lib.rs` mod; remove `_open_pgen_readers` usage from conversion code (keep anything `genoray/_pgen.py` still needs); update `docs/superpowers/specs/2026-07-12-pgen-to-svar2-design.md` "Rejected alternative" with a pointer to this design; `docs/source/svar.md` (from_pgen no longer uses pgenlib, scales with threads); `skills/genoray/SKILL.md` only if user-visible behavior changed (it did: `threads` now parallelizes within a contig — document); finalize `pgen-codec/PROVENANCE.md`; open a follow-up issue "Use pgen-codec in genoray.PGEN".
- [ ] Steps: full `pixi run test` + `pixi run -e lint test-rust` + `cargo test -p pgen-codec` pass → commit `refactor!: drop pgenlib from the from_pgen conversion path` (no `!` unless a public API changed — it should not).
