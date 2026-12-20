"""Native-decoder parity: `from_pgen` must reproduce, byte for byte, the stores the
pgenlib-backed path wrote (committed manifests; see tests/data/pgen_native/README.md).

Each manifest `<fixture>.<svar2|svar3>.<variant>.manifest.json` is re-created with the
exact call `make_fixtures.store_variants`/`write_store` used (mirrored here, not imported:
that module has import-time side effects) and every file's sha256 is compared.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import genoray
from genoray._svar2_fields import DosageField

DATA = Path(__file__).parent / "data" / "pgen_native"
OUT = DATA / "out"
MANIFESTS = sorted((DATA / "manifests").glob("*.manifest.json"))
VOLATILE = json.loads((DATA / "manifests" / "volatile.json").read_text())

pytestmark = pytest.mark.skipif(
    not OUT.exists(), reason="run tests/data/pgen_native/make_fixtures.py first"
)


def _drop_key(obj, dotted: str) -> None:
    parts = dotted.replace("[", ".[").split(".")
    cur = obj
    for p in parts[:-1]:
        cur = cur[int(p[1:-1])] if p.startswith("[") else cur[p]
    last = parts[-1]
    if last.startswith("["):
        cur[int(last[1:-1])] = None
    else:
        cur.pop(last, None)


# The SVAR3 `meta.json` records the absolute `.pgen` path it was converted from
# (`callsets[*].sources`), and the committed manifests were blessed from this checkout
# location. The hash is therefore only comparable after mapping our fixture directory
# onto it. (Re-blessing with the path in `volatile.json` would remove this shim.)
ORACLE_OUT = "/root/genoray-recon3/.claude/worktrees/pgen-t8/tests/data/pgen_native/out"


def _hash_store(root: Path) -> dict[str, str]:
    man = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        if rel in VOLATILE["files"]:
            continue
        raw = p.read_bytes()
        if rel == "meta.json":
            raw = raw.replace(str(OUT).encode(), ORACLE_OUT.encode())
        if rel in VOLATILE["json_keys"]:
            obj = json.loads(raw)
            for k in VOLATILE["json_keys"][rel]:
                _drop_key(obj, k)
            raw = json.dumps(obj, sort_keys=True).encode()
        man[rel] = hashlib.sha256(raw).hexdigest()
    return man


PARAMS = json.loads((DATA / "manifests" / "params.json").read_text())


def _call_kwargs(name: str, variant: str, kind: str) -> dict:
    """The exact `from_pgen` kwargs recorded in `params.json` for this store."""
    p = dict(PARAMS[name][f"{kind}.{variant}"])
    if p["regions"] is not None:
        p["regions"] = tuple(p["regions"])
    if p["dosages"] is not None:
        p["dosages"] = [
            DosageField(
                **{
                    **d,
                    "source": d["source"]
                    if d["source"] == "self"
                    else str(OUT / d["source"]),
                }
            )
            for d in p["dosages"]
        ]
    if kind == "svar3":
        assert p.pop("no_reference") is False
    return p


# Intra-contig sharding must not change a single byte: 1 thread is the serial
# plan, 4 and 32 shard each contig across many byte-balanced units.
@pytest.mark.parametrize("threads", [1, 4, 32])
@pytest.mark.parametrize(
    "manifest", MANIFESTS, ids=lambda p: p.name.split(".manifest")[0]
)
def test_native_store_matches_pgenlib_manifest(
    manifest: Path, tmp_path: Path, threads: int
) -> None:
    name, kind, variant = manifest.name.removesuffix(".manifest.json").split(".")
    src = OUT / f"{name}.pgen"
    kw = _call_kwargs(name, variant, kind)
    kw["threads"] = threads
    out = tmp_path / "store"
    reference = kw.pop("reference")
    if reference is not None:
        reference = str(OUT / reference)
    if kind == "svar2":
        genoray.SparseVar2.from_pgen(out, src, reference, **kw)
    else:
        genoray.SparseVar3.from_pgen(out, src, reference, **kw)
    expected = json.loads(manifest.read_text())
    got = _hash_store(out)
    assert sorted(got) == sorted(expected)
    assert {k: v for k, v in got.items() if v != expected[k]} == {}
