"""Benchmark ``SparseVar3.from_svar2`` with per-thread-group CPU attribution.

The conversion runs in a child process; the parent samples its threads as
``biobank_convert.py`` does. Prints one JSON line.

    pixi run python scripts/bench_svar3/svar2_convert.py --svar2 X.svar2 --out Y.svar3 --threads 8
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from biobank_convert import _dir_bytes, _read_threads, thread_group


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--svar2", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--max-mem", default=None)
    p.add_argument("--regions", default=None)
    p.add_argument("--sample-s", type=float, default=0.5)
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child:
        from genoray import SparseVar3

        SparseVar3.from_svar2(
            a.out,
            a.svar2,
            regions=a.regions,
            threads=a.threads,
            max_mem=a.max_mem,
            overwrite=True,
        )
        return
    log = a.out.with_suffix(".log")
    t0 = time.perf_counter()
    cpu: dict[int, tuple[str, float]] = {}
    with open(log, "w") as f:
        proc = subprocess.Popen(
            [sys.executable, __file__, *sys.argv[1:], "--child"], stdout=f, stderr=f
        )
        while proc.poll() is None:
            cpu.update(_read_threads(proc.pid))
            time.sleep(a.sample_s)
    wall = time.perf_counter() - t0
    if proc.returncode:
        raise SystemExit(f"child failed ({proc.returncode}); see {log}")
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    groups: dict[str, float] = defaultdict(float)
    for comm, secs in cpu.values():
        groups[thread_group(comm)] += secs
    rec = {
        "svar2": a.svar2.name,
        "threads": a.threads,
        "wall_s": round(wall, 2),
        "cpu_s": round(ru.ru_utime + ru.ru_stime, 1),
        "peak_rss_gb": round(ru.ru_maxrss / 1024**2, 2),
        "cpu_s_by_group": {k: round(v, 1) for k, v in sorted(groups.items())},
        "store_bytes": _dir_bytes(a.out),
    }
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
