# PGEN native-decoder oracle fixtures

`make_fixtures.py` builds the oracle the clean-room Rust PGEN decoder is tested against.
Everything is generated into `out/` (gitignored) and is deterministic (seeded numpy, plink2
with `--threads 1`).

```bash
pixi run python tests/data/pgen_native/make_fixtures.py            # all fixtures (~3 min)
pixi run python tests/data/pgen_native/make_fixtures.py ld_blocks  # a subset
```

It is also appended to the pixi `gen` task.

**The golden outputs and store manifests record the pgenlib-backed code path.** Regenerate them
only on a commit that still has the pgenlib path (the baseline commit of the native-decoder
work); regenerating after the switch makes the oracle compare the new decoder with itself.

## Per fixture `<name>` (in `out/`)

| file | content |
|---|---|
| `<name>.pgen/.pvar[.zst]/.psam` (or `.bed/.bim/.fam`) | plink2 output; `<name>.dose.pgen/...` for a separate dosage file |
| `<name>.golden.npz` | `alleles (V,2N) int32` + `phasepresent (V,N) bool` from `read_alleles_and_phasepresent_range`; `dosages (V,N) float32` from `read_dosages_range` (stored dosages) or `dosages_probe` (file with no stored dosage); `allele_counts (V,) uint32` (REF + ALTs); `truth_*` = what the VCF said. pgenlib's raw `-9` missing sentinel is kept. |
| `<name>.header.json` | storage mode, header format byte, per-record-type histograms (parsed from the header per spec 2.2, no pgenlib) |
| `<name>.<svar2\|svar3>.<variant>.manifest.json` | `{store-relative path: sha256}` of the store written by `from_pgen`; variants `full`, `subset` (every 3rd psam sample, reversed), `region` (middle third of the first contig), `dosage` (dosage fixtures) |
| `volatile.json` | fields excluded from manifests because they differ between runs/paths (currently none) |
| `findings_tables.txt` | raw truth-vs-observed tables behind `FINDINGS.md` |
| `skipped_stores.txt` | store variants the API rejected / fixtures with no stores |

Manifest hashing: files listed in `volatile.json["files"]` are skipped; for JSON files in
`volatile.json["json_keys"]` the dotted keys are removed from the parsed JSON, which is then
re-serialized with `sort_keys=True` before hashing; every other file is hashed as raw bytes.
Each store is written three times (twice to one path, once to another) and the volatile set is
what differed.

`FINDINGS.md` records the black-box answers (allele order, phase track, dosage semantics,
half-calls, plink2 limits) with the fixture that demonstrates each.
