# Provenance

`pgen-codec` is a clean-room implementation of the PLINK 2 PGEN format.

## Format source

The sole format reference is the PGEN specification:

- URL: <https://github.com/chrchang/plink-ng/blob/a3b2fa0cd588bdea936d1c379af7d33ea547d8bf/pgen_spec/pgen_spec.pdf>
- plink-ng commit: `a3b2fa0cd588bdea936d1c379af7d33ea547d8bf` (dated 2026-11-28)
- sha256 of `pgen_spec.pdf`: `a8a9b1a5b9ac60393ff53023348d38c16372f5b8ca67c2133cfc7dc45d826e90`

## Clean-room rules

- The spec is the **sole** format source. Implementers never read GPL sources:
  not plink-ng source code, not pgenlib's installed package files
  (`.pyx` / `.pxd` / `.cc` / `.h` / `.so` strings), not the `genoio` package; and
  nobody searched the web for their code.
- pgenlib and plink2 were only *run* (Python API / CLI) to produce golden outputs.
- Where the spec is silent, behaviour was decided by black-box differential testing
  against pgenlib/plink2 outputs and recorded below.

## Naming and lint notes

- **"Genovec"** is a name this project's own design coined for the spec's 2-bit
  packed genotype vector (two bits per sample, 32 samples per `u64` word). It is
  not a term taken from the spec or from any other implementation's source.
- The crate uses `#![deny(unsafe_code)]`, not `forbid`, because exactly one scoped
  `#[allow(unsafe_code)]` is needed: the read-only memory map of the `.pgen` in
  `map_file` (`src/reader.rs`). Everything else is safe code.

## Semantics: spec versus black-box runs

Taken from the spec: the header layout (including the record-type and length
tables and the writer-id extension), every record type (raw 1-bit/2-bit, difflist,
LD-compressed, the multiallelic and phase tracks, dosage tracks), storage modes,
and the fused single-sample header encodings (implemented from the spec, never
exercised, because plink2 cannot emit them).

Decided by black-box runs (fixtures built by
`tests/data/pgen_native/make_fixtures.py` with plink2 `2.0.0a.6.9` and pgenlib
`0.91.0`; full tables in `tests/data/pgen_native/FINDINGS.md`):

- **Allele order of a het.** Unphased hets come back in ascending allele index
  (`2/1` is `[1, 2]`); phased hets keep their stored order (`2|1` is `[2, 1]`),
  for every het kind including ALTx|ALTy.
- **Phase track scope.** It covers every heterozygous hard-call, not just
  REF/ALT1.
- **`phasepresent` for non-het calls.** True for every non-missing homozygous
  call, false for missing calls and unphased hets. Consumers must AND it with
  het-ness; `pgen-codec` reports phase flags for het calls only.
- **Half-calls.** The `.pgen` stores none; the outcome depends only on plink2's
  `--vcf-half-call` (`m`: whole call missing; `r`: missing allele becomes REF;
  `h`: homozygous for the present allele).
- **Dosage with no stored dosage.** The hard-call ALT1 copy count (0/1/2);
  missing when the hard-call is missing. At multiallelic sites ALT2+ count as 0.
- **Stored dosages.** Returned verbatim (1/16384 quantisation); phased dosages
  are the per-sample `h1+h2`; a call with a missing hard-call can still carry a
  dosage. plink2 regenerates hard-calls from dosages on import.
- **Header facts.** The block offset table at byte 12 points at the records, and
  the type/length arrays follow it. 4-bit type entries hold the full type value.
  plink2 never writes allele counts into the header, so they come from the
  `.pvar`. Type 5 is never emitted.

Not produced by plink2, so unexercised against a real file: an external index
(`0x20`/`0x21`), fixed-width dosage modes `0x03`/`0x04`, the fused single-sample
header encodings, 16-bit patch widths (>=258 ALTs), and provisional-REF code 3.

## Parity manifests

The frozen parity manifests (`tests/data/pgen_native/manifests/`) were produced
by the old pgenlib-backed `from_pgen`. They cannot be regenerated now that
`from_pgen` no longer uses pgenlib. Re-blessing would require checking out a
pre-switch commit (see `tests/data/pgen_native/README.md`).
