# PGEN native-decoder oracle fixtures

`make_fixtures.py` builds the oracle the clean-room Rust PGEN decoder is tested against.
Everything is generated into `out/` (gitignored) and is deterministic (seeded numpy, plink2
with `--threads 1`).

Two modes:

```bash
# default (fast, what the pixi `gen` task runs): fixtures + golden .npz + findings tables
pixi run python tests/data/pgen_native/make_fixtures.py [fixture ...]

# re-bless (slow, ~4 min): ALSO writes SVAR2/SVAR3 stores and the committed oracle files
pixi run python tests/data/pgen_native/make_fixtures.py --write-manifests [fixture ...]
```

**The store manifests are the parity oracle and are committed**: `manifests/<name>.<svar2|svar3>.<variant>.manifest.json`,
`manifests/volatile.json` and `fixtures.sha256.json` (sha256 of every plink2 output file). They record the
pgenlib-backed `from_pgen`. Never regenerate them with the native decoder.

The default run recomputes the fixture file hashes and **exits non-zero ("FIXTURE DRIFT")** if any differs from
`fixtures.sha256.json` (e.g. a plink2 version change): the committed manifests would then describe different inputs.

**The manifests cannot be regenerated on current code**: `from_pgen` no longer uses pgenlib, so
`--write-manifests` would record the native decoder, not the oracle. Re-blessing requires checking out a pre-switch
commit (one before `from_pgen` moved to `pgen-codec`).

Re-bless procedure (only if the inputs must change): check out a commit that still has the pgenlib path,
run with `--write-manifests`, review the diff of `manifests/` and `fixtures.sha256.json`, commit.
The golden `.npz` files need no freezing (pgenlib stays installed for `genoray.PGEN`).

## Per fixture `<name>` (in `out/`)

| file | content |
|---|---|
| `<name>.pgen/.pvar[.zst]/.psam` (or `.bed/.bim/.fam`) | plink2 output; `<name>.dose.pgen/...` for a separate dosage file |
| `<name>.golden.npz` | `alleles (V,2N) int32` + `phasepresent (V,N) bool` from `read_alleles_and_phasepresent_range`; `dosages (V,N) float32` from `read_dosages_range` (stored dosages) or `dosages_probe` (file with no stored dosage); `allele_counts (V,) uint32` (REF + ALTs); `truth_*` = what the VCF said. pgenlib's raw `-9` missing sentinel is kept. |
| `<name>.header.json` | storage mode, header format byte, per-record-type histograms (parsed from the header per spec 2.2, no pgenlib) |
| `manifests/<name>.<svar2\|svar3>.<variant>.manifest.json` (committed) | `{store-relative path: sha256}` of the store written by `from_pgen`; variants `full`, `subset` (every 3rd psam sample, reversed), `region` (middle third of the first contig), `dosage` (dosage fixtures) |
| `manifests/volatile.json` (committed) | fields excluded from manifests because they differ between runs/paths (currently none) |
| `findings_tables.txt` | raw truth-vs-observed tables behind `FINDINGS.md` |
| `skipped_stores.txt` (`--write-manifests` only) | store variants the API rejected / fixtures with no stores |

Manifest hashing: files listed in `volatile.json["files"]` are skipped; for JSON files in
`volatile.json["json_keys"]` the dotted keys are removed from the parsed JSON, which is then
re-serialized with `sort_keys=True` before hashing; every other file is hashed as raw bytes.
Each store is written three times (twice to one path, once to another) and the volatile set is
what differed.

`FINDINGS.md` records the black-box answers (allele order, phase track, dosage semantics,
half-calls, plink2 limits) with the fixture that demonstrates each.

## Extra flags

- `--write-params`: (re)write `manifests/params.json` (exactly the arguments each store write used: sample
  subsets, regions, dosage fields, `no_reference`/`reference`, `overwrite`, `threads`, `max_mem`) without
  writing stores. `--write-manifests` writes it too.
- `--check-determinism` (one-off, not in the default run): for `two_contigs`, `multiallelic`, `dosage_ds`
  rewrites the SVAR2 and SVAR3 `full` stores with `threads=1`, `threads=4`, `threads=1 chunk_size=64` and
  `threads=4 chunk_size=64 max_mem=4GiB` and compares to the committed manifests. **Result: all 24 writes
  matched the committed manifests byte-for-byte**, i.e. output is independent of thread count and chunking.
- plink2 is pinned to `==2.0.0a.6.9` in `pixi.toml`; `fixtures.sha256.json` records the version under
  `_plink2`. The default run warns (and skips the drift failure) if a different plink2 is running.
