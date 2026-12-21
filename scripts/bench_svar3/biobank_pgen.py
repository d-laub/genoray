"""Benchmark ``SparseVar3.from_pgen`` on one PGEN (+ .pvar/.psam) at biobank scale.

The conversion runs in a child process (so peak RSS is that conversion's
alone). The parent samples ``/proc/<pid>/task/*/{stat,comm}`` every
``--sample-s`` seconds and attributes per-thread CPU time (utime+stime) to
thread-name groups (``shard-worker``, ``svar3-enc``, ``svar3-contig``,
``read``, ``lw3``, ...). A thread's CPU is its last observed value, so threads
that die between samples lose at most one interval. It also captures the
planner's ``svar3 pipeline config ...`` log line and the output store size.
Prints one JSON line.

    pixi run python scripts/bench_svar3/biobank_convert.py \\
        --pgen X.pgen --out STORE --threads 120 [--max-mem 500GiB]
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

from scripts.bench_svar3.biobank_convert import (
    _dir_bytes,
    _read_threads,
    thread_group,
)


def _child(a: argparse.Namespace) -> None:
    from genoray import SparseVar3
    from genoray._svar2_fields import DosageField

    SparseVar3.from_pgen(
        a.out,
        a.pgen,
        tile_size=a.tile_size,
        block_size=a.block_size,
        threads=a.threads,
        overwrite=True,
        max_mem=a.max_mem,
        chunk_size=a.chunk_size,
        dosages=[DosageField(name="DS", source="self")] if a.dosage else None,
        log_level="info",
    )


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pgen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tile-size", type=int, default=1_000_000)
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--max-mem", default=None, help='e.g. "64GiB"; None = detect')
    p.add_argument(
        "--chunk-size", type=int, default=None, help="variants/chunk; None = planned"
    )
    p.add_argument(
        "--dosage", action="store_true", help="also store the .pgen's dosage track"
    )
    p.add_argument("--sample-s", type=float, default=2.0)
    p.add_argument("--log", type=Path, default=None, help="keep child stdout/stderr")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.child:
        _child(a)
        return {}

    args = list(argv if argv is not None else sys.argv[1:])
    log_path = a.log or a.out.with_suffix(".log")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cpu: dict[int, tuple[str, float]] = {}
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "scripts.bench_svar3.biobank_pgen",
                *args,
                "--child",
            ],
            stdout=log,
            stderr=log,
        )
        while proc.poll() is None:
            cpu.update(_read_threads(proc.pid))
            time.sleep(a.sample_s)
        wall = time.perf_counter() - t0
    if proc.returncode:
        raise RuntimeError(f"child failed ({proc.returncode}); see {log_path}")
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    by_group: dict[str, float] = defaultdict(float)
    n_threads: dict[str, int] = defaultdict(int)
    for comm, secs in cpu.values():
        g = thread_group(comm)
        by_group[g] += secs
        n_threads[g] += 1
    text = log_path.read_text()
    lines = text.splitlines()
    # rich wraps the log line at the console width, so join the continuation.
    planner = [
        " ".join(lines[i : i + 2]).split(" chr", 1)[0].strip()
        for i, ln in enumerate(lines)
        if "pipeline config" in ln
    ]
    rec = {
        "pgen": str(a.pgen),
        "out": str(a.out),
        "threads": a.threads,
        "max_mem": a.max_mem,
        "tile_size": a.tile_size,
        "block_size": a.block_size,
        "chunk_size": a.chunk_size,
        "dosage": a.dosage,
        "wall_s": round(wall, 2),
        "cpu_s_total": round(ru.ru_utime + ru.ru_stime, 1),
        "cpu_cores_avg": round((ru.ru_utime + ru.ru_stime) / wall, 1),
        "peak_rss_gb": round(ru.ru_maxrss / 1024**2, 2),
        "cpu_s_by_group": {k: round(v, 1) for k, v in sorted(by_group.items())},
        "threads_by_group": dict(sorted(n_threads.items())),
        "planner": planner,
        "store_bytes": _dir_bytes(a.out),
        "log": str(log_path),
    }
    print(json.dumps(rec), flush=True)
    return rec


if __name__ == "__main__":
    main()
