"""Byte-identity harness for ``SparseVar3.from_svar2``.

``compare A B`` compares two store directories: the set of files, then every
file's bytes, ``meta.json`` included. It prints each differing file with the
first differing offset (for ``meta.json``, the first differing key) and exits 1
on any difference.

``oracle`` converts every case with the genoray of ``--python`` and saves the
stores under ``--oracle-dir`` with a record of commit and arguments. ``check``
converts the same cases at several thread counts and compares with the saved
stores; it needs no genoray of its own and never writes to the oracle::

    python scripts/bench_svar3/svar2_identity.py check \\
        --python .pixi/envs/py310/bin/python --threads 1 3 8

Cases are in ``CASES``; ``--cases`` picks some by name or by tag.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

DATA = Path("/root/svar3-biobank-data")
BLOCK = 1 << 24

# name -> (tag, source store, from_svar2 kwargs). ``shuffle`` = [seed, n] picks n
# samples in shuffled order.
CASES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "s2k_whole": ("small", "w2k", {}),
    "s2k_subset": ("small", "w2k", {"shuffle": [1, 701]}),
    "s2k_one_sample": ("small", "w2k", {"shuffle": [2, 1]}),
    "s2k_regions": (
        "small",
        "w2k",
        {
            "regions": [
                ["1", 150_000, 400_000],
                ["1", 999_000, 1_001_500],
                ["1", 2_500_000, 3_100_000],
                ["2", 0, 50_000],
            ]
        },
    ),
    "s2k_region_one_contig": ("small", "w2k", {"regions": "1:1500001-2500000"}),
    "s2k_no_fields": ("small", "w2k", {"fields": []}),
    "s2k_some_fields": ("small", "w2k", {"fields": ["DP", "XI"]}),
    "s2k_ilen_prefix": ("small", "w2k", {"ilen_prefix": True}),
    "s2k_tile256k_block256": (
        "small",
        "w2k",
        {"tile_size": 256_000, "block_size": 256},
    ),
    "s2k_tile3M_block4096": (
        "small",
        "w2k",
        {"tile_size": 3_000_000, "block_size": 4096},
    ),
    "s2k_combo": (
        "small",
        "w2k",
        {
            "shuffle": [3, 1500],
            "regions": [["1", 700_000, 2_300_000], ["2", 100_000, 600_000]],
            "fields": ["DS", "XF"],
            "ilen_prefix": True,
            "tile_size": 500_000,
            "block_size": 128,
        },
    ),
    "n100k_whole": ("mid", "w100k", {}),
    "n100k_subset_ilen": (
        "mid",
        "w100k",
        {"shuffle": [4, 20_000], "ilen_prefix": True},
    ),
    "n1M_region": ("big", "w1M", {"regions": [["22", 900_000, 1_100_000]]}),
    "n1M_whole": ("huge", "w1M", {}),
}  # fmt: skip


def _files(d: Path) -> dict[str, Path]:
    return {str(p.relative_to(d)): p for p in d.rglob("*") if p.is_file()}


def _first_diff(a: Path, b: Path) -> int | None:
    """Offset of the first differing byte (the shorter length if a prefix)."""
    na, nb = a.stat().st_size, b.stat().st_size
    n = min(na, nb)
    if n:
        with (
            open(a, "rb") as fa,
            open(b, "rb") as fb,
            mmap.mmap(fa.fileno(), 0, access=mmap.ACCESS_READ) as ma,
            mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ) as mb,
        ):
            for o in range(0, n, BLOCK):
                x, y = ma[o : min(o + BLOCK, n)], mb[o : min(o + BLOCK, n)]
                if x != y:
                    d = np.frombuffer(x, np.uint8) != np.frombuffer(y, np.uint8)
                    return o + int(d.argmax())
    return None if na == nb else n


def _json_diff(a: Any, b: Any, path: str = "$") -> str | None:
    if type(a) is not type(b):
        return f"{path}: {a!r:.80} != {b!r:.80}"
    if isinstance(a, dict):
        if list(a) != list(b):
            return f"{path}: keys {list(a)} != {list(b)}"
        pairs = [(f"{path}.{k}", a[k], b[k]) for k in a]
    elif isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        pairs = [(f"{path}[{i}]", x, y) for i, (x, y) in enumerate(zip(a, b))]
    else:
        return None if a == b else f"{path}: {a!r:.80} != {b!r:.80}"
    for p, x, y in pairs:
        if x != y:
            return _json_diff(x, y, p)
    return None


def _hex(p: Path, off: int) -> str:
    with open(p, "rb") as f:
        f.seek(max(0, off - 8))
        return f.read(24).hex(" ")


def _chunk_of(store_file: Path, off: int) -> str:
    """For ``chunks.bin``: which chunk row holds `off`."""
    p = store_file.with_name("chunk_offset.bin")
    if store_file.name != "chunks.bin" or not p.exists():
        return ""
    o = np.fromfile(p, "<u8")
    before = np.flatnonzero(o <= off)
    if not len(before):
        return ""
    i = int(before[np.argmax(o[before])])
    return f" [chunk row {i} of {len(o)}, byte {off - int(o[i])} in it]"


def compare(a: Path, b: Path) -> list[str]:
    """Differences between two store directories, empty if byte-identical."""
    if not (a / "meta.json").exists() or not (b / "meta.json").exists():
        return [
            f"not a store (no meta.json): {a if not (a / 'meta.json').exists() else b}"
        ]
    fa, fb = _files(a), _files(b)
    out = [f"only in {a}: {f}" for f in sorted(fa.keys() - fb.keys())]
    out += [f"only in {b}: {f}" for f in sorted(fb.keys() - fa.keys())]
    for f in sorted(fa.keys() & fb.keys()):
        off = _first_diff(fa[f], fb[f])
        if off is None:
            continue
        msg = (
            f"{f}: first difference at byte {off} (sizes {fa[f].stat().st_size}, "
            f"{fb[f].stat().st_size}){_chunk_of(fa[f], off)}\n"
            f"    A ..{_hex(fa[f], off)}\n    B ..{_hex(fb[f], off)}"
        )
        if f.endswith(".json"):
            try:
                ja, jb = json.loads(fa[f].read_text()), json.loads(fb[f].read_text())
            except ValueError as e:
                msg += f"\n    unparsable JSON: {e}"
            else:
                d = _json_diff(ja, jb)
                msg += f"\n    {d or 'same JSON value, different text'}"
        out.append(msg)
    return out


_CHILD = """
import json, sys
import numpy as np
from genoray import SparseVar3
out, src, kw, threads = json.loads(sys.argv[1])
if "shuffle" in kw:
    seed, n = kw.pop("shuffle")
    names = json.load(open(src + "/meta.json"))["samples"]
    kw["samples"] = [names[i] for i in np.random.default_rng(seed).permutation(len(names))[:n]]
if isinstance(kw.get("regions"), list):
    import polars as pl
    c, s, e = zip(*kw["regions"])
    kw["regions"] = pl.DataFrame({"chrom": c, "start": s, "end": e})
SparseVar3.from_svar2(out, src, threads=threads, overwrite=True, **kw)
"""


def _convert(python: str, out: Path, src: Path, kw: dict, threads: int) -> float:
    t0 = time.perf_counter()
    r = subprocess.run(
        [python, "-c", _CHILD, json.dumps([str(out), str(src), kw, threads])],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        text=True,
    )
    if r.returncode:
        raise RuntimeError(f"conversion failed ({r.returncode}):\n{r.stdout[-3000:]}")
    return time.perf_counter() - t0


def _select(wanted: list[str]) -> list[str]:
    known = set(CASES) | {t for t, _, _ in CASES.values()} | {"all"}
    if bad := set(wanted) - known:
        raise SystemExit(f"unknown case(s) {sorted(bad)}; known: {sorted(known)}")
    return [
        n for n, (tag, _, _) in CASES.items() if {n, tag, "all"} & set(wanted)
    ]  # fmt: skip


def _provenance(python: str) -> dict[str, Any]:
    """Commit, dirtiness and extension hash of the genoray that `python` imports.

    The commit is the checkout's. A compiled extension older than that commit was
    built from an earlier one: compare `extension_mtime`.
    """
    code = (
        "import json,genoray,importlib;"
        "print(json.dumps([genoray.__file__,importlib.import_module('genoray._core').__file__]))"
    )
    pkg, core = json.loads(subprocess.check_output([python, "-c", code], text=True))

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(Path(pkg).parent), *args], text=True
        ).strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "tracked_changes": git("status", "--porcelain", "--untracked-files=no"),
        "genoray": pkg,
        "extension": core,
        "extension_mtime": datetime.datetime.fromtimestamp(
            os.path.getmtime(core), datetime.timezone.utc
        ).isoformat(),
        "extension_sha256": hashlib.sha256(Path(core).read_bytes()).hexdigest(),
    }


def oracle(a: argparse.Namespace) -> int:
    prov = _provenance(a.python)
    a.oracle_dir.mkdir(parents=True, exist_ok=True)
    for name in _select(a.cases):
        _, src, kw = CASES[name]
        d = a.oracle_dir / name
        if d.exists():
            raise SystemExit(f"{d} exists; an oracle is never overwritten")
        d.mkdir()
        s = _convert(
            a.python, d / "store.svar3", a.svar2_dir / f"{src}.svar2", kw, a.threads[0]
        )
        files = _files(d / "store.svar3")
        rec = {
            "case": name,
            "source": str(a.svar2_dir / f"{src}.svar2"),
            "kwargs": kw,
            "threads": a.threads[0],
            "wall_s": round(s, 2),
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "store_bytes": sum(p.stat().st_size for p in files.values()),
            **prov,
        }  # fmt: skip
        (d / "oracle.json").write_text(json.dumps(rec, indent=1))
        print(f"saved {name}  {s:.1f}s  {rec['store_bytes']:,} bytes", flush=True)
    return 0


def check(a: argparse.Namespace) -> int:
    failed = []
    tmp = Path(tempfile.mkdtemp(prefix="svar2-identity-", dir=a.tmp))
    try:
        for name in _select(a.cases):
            _, src, kw = CASES[name]
            d = a.oracle_dir / name
            rec = json.loads((d / "oracle.json").read_text())
            if rec["kwargs"] != kw:
                raise SystemExit(f"{name}: arguments differ from the saved oracle's")
            for t in a.threads:
                out = tmp / f"{name}.svar3"
                try:
                    s = _convert(a.python, out, a.svar2_dir / f"{src}.svar2", kw, t)
                    diffs = compare(d / "store.svar3", out)
                except RuntimeError as e:
                    s, diffs = 0.0, [str(e)]
                print(
                    f"{'FAIL' if diffs else 'ok  '} {name} threads={t} {s:.1f}s",
                    flush=True,
                )
                for m in diffs[:5]:
                    print("  " + m, flush=True)
                if diffs:
                    failed.append(f"{name}@{t}")
                shutil.rmtree(out, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED: " + ", ".join(failed) if failed else "all identical")
    return 1 if failed else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="compare two store directories")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    for name, threads in (("oracle", [8]), ("check", [1, 3, 8])):
        s = sub.add_parser(name)
        s.add_argument("--python", default=sys.executable, help="env to convert with")
        s.add_argument("--cases", nargs="+", default=["small"], help="names or tags")
        s.add_argument("--threads", type=int, nargs="+", default=threads)
        s.add_argument("--svar2-dir", type=Path, default=DATA / "svar2")
        s.add_argument("--oracle-dir", type=Path, default=DATA / "svar2_oracle")
        s.add_argument("--tmp", type=Path, default=DATA / "tmp")
    a = p.parse_args()
    a.python = os.path.abspath(a.python) if getattr(a, "python", None) else None
    if a.cmd == "compare":
        diffs = compare(a.a, a.b)
        print("\n".join(diffs) if diffs else "identical")
        return 1 if diffs else 0
    return oracle(a) if a.cmd == "oracle" else check(a)


if __name__ == "__main__":
    sys.exit(main())
