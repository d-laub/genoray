"""Convert one VCF to an SVAR2 or SVAR3 store, recording wall time and peak RSS.

Each conversion runs in a fresh child process so `ru_maxrss` is that
conversion's peak alone (a parent that already converted once would report
its own high-water mark). Prints one JSON line.

    python -m scripts.bench_svar3.convert --vcf X.vcf.gz --out S --format svar3 \
        --tile-size 1000000 --block-size 1024 [--threads N]
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path


def _child(a: argparse.Namespace) -> None:
    from genoray import SparseVar2, SparseVar3

    fmt = [f for f in a.format_fields.split(",") if f] or None
    if a.format == "svar2":
        SparseVar2.from_vcf(
            a.out,
            a.vcf,
            no_reference=True,
            threads=a.threads,
            overwrite=True,
            max_mem=a.max_mem,
            format_fields=fmt,
        )
    else:
        SparseVar3.from_vcf(
            a.out,
            a.vcf,
            tile_size=a.tile_size,
            block_size=a.block_size,
            ilen_prefix=a.ilen_prefix,
            threads=a.threads,
            overwrite=True,
            max_mem=a.max_mem,
            format_fields=fmt,
        )


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--vcf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--format", choices=("svar2", "svar3"), required=True)
    p.add_argument("--tile-size", type=int, default=1_000_000)
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--ilen-prefix", action="store_true")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--max-mem", default=None, help='e.g. "4GiB"; None = detect')
    p.add_argument("--format-fields", default="", help="comma-separated FORMAT")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.child:
        _child(a)
        return {}
    args = list(argv if argv is not None else sys.argv[1:])
    t0 = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    subprocess.run(
        [sys.executable, "-m", "scripts.bench_svar3.convert", *args, "--child"],
        check=True,
        env={**os.environ, "RUST_LOG": os.environ.get("RUST_LOG", "warn")},
    )
    wall = time.perf_counter() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak_kb = ru.ru_maxrss
    rec = {
        "format": a.format,
        "vcf": str(a.vcf),
        "out": str(a.out),
        "tile_size": a.tile_size if a.format == "svar3" else None,
        "block_size": a.block_size if a.format == "svar3" else None,
        "ilen_prefix": a.ilen_prefix,
        "threads": a.threads,
        "max_mem": a.max_mem,
        "format_fields": a.format_fields,
        "wall_s": round(wall, 3),
        # Child user+sys CPU; cpu_s / wall_s is the achieved parallelism.
        "cpu_s": round(ru.ru_utime + ru.ru_stime, 3),
        # RUSAGE_CHILDREN is a max over all reaped children; a fresh parent
        # has reaped only this one, so `before` is 0 and this is exact.
        "peak_rss_mb": round(peak_kb / 1024, 1),
        "peak_rss_exact": before == 0,
    }
    print(json.dumps(rec), flush=True)
    return rec


if __name__ == "__main__":
    main()
