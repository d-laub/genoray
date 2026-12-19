"""SVAR3 open cost on a store with a many-name meta.json.

Usage: python open_bench.py STORE [N_NAMES] [REPEATS]

Copies STORE's layout via symlinks into a scratch dir, pads `meta.json`
`samples` to N_NAMES (default 1,000,000), then times `SparseVar3(...)` plus a
reader per contig (min of REPEATS), counting Rust `meta.json` parses.
"""

from __future__ import annotations

import json
import resource
import sys
import tempfile
import time
from pathlib import Path

from genoray import _core
from genoray._svar3 import SparseVar3


def main(store: Path, n_names: int, repeats: int) -> None:
    with tempfile.TemporaryDirectory() as td:
        big = Path(td) / "big.svar3"
        big.mkdir()
        for p in store.iterdir():
            if p.name != "meta.json":
                (big / p.name).symlink_to(p.resolve())
        meta = json.loads((store / "meta.json").read_text())
        real = meta["samples"]
        meta["samples"] = real + [f"S{i:08d}" for i in range(n_names - len(real))]
        (big / "meta.json").write_text(json.dumps(meta))
        SparseVar3(big)
        best = float("inf")
        for _ in range(repeats):
            p0 = _core.PyMeta3._load_count()
            r0 = resource.getrusage(resource.RUSAGE_SELF)
            t = time.perf_counter()
            sv = SparseVar3(big)
            for c in sv.contigs:
                sv._reader(c)
            dt = time.perf_counter() - t
            r1 = resource.getrusage(resource.RUSAGE_SELF)
            best = min(best, dt)
            print(
                f"open {dt * 1e3:.1f} ms, parses {_core.PyMeta3._load_count() - p0}, "
                f"contigs {len(sv.contigs)}, minflt {r1.ru_minflt - r0.ru_minflt}"
            )
        print(f"best {best * 1e3:.1f} ms")


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000,
        int(sys.argv[3]) if len(sys.argv) > 3 else 5,
    )
