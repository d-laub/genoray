# Provenance

`pgen-codec` is a clean-room implementation of the PLINK 2 PGEN format.

## Format source

The sole format reference is the PGEN specification:

- URL: <https://github.com/chrchang/plink-ng/blob/a3b2fa0cd588bdea936d1c379af7d33ea547d8bf/pgen_spec/pgen_spec.pdf>
- plink-ng commit: `a3b2fa0cd588bdea936d1c379af7d33ea547d8bf` (dated 2026-11-28)
- sha256 of `pgen_spec.pdf`: `a8a9b1a5b9ac60393ff53023348d38c16372f5b8ca67c2133cfc7dc45d826e90`

## Clean-room rules

- Never open plink-ng source code, pgenlib's installed package files
  (`.pyx` / `.pxd` / `.cc` / `.h` / `.so` strings), or the `genoio` package; never
  search the web for their code.
- pgenlib and plink2 may only be *run* (Python API / CLI) to produce golden outputs.
- Where the spec is silent, behaviour is decided by black-box differential testing
  against pgenlib/plink2 outputs, and the finding is recorded below.

## Black-box findings

<!-- One entry per spec gap: what was asked, the experiment, the observed behaviour. -->
