"""Cold vs hot whole-tile stream benchmark of a SVAR3 contig.

Decodes ``--tiles`` consecutive tiles for every haplotype (one ``decode`` per
tile) per mode, each measurement in a fresh subprocess on a store whose files
were evicted with ``posix_fadvise(DONTNEED)`` (modes ``mmap``, ``random``,
``prefetch``), or not evicted after a warming pass (``hot``). ``random`` is
plain ``MADV_RANDOM`` with no prefetch (the pre-R1 cold baseline). Modes are
interleaved over ``--reps``; the minimum is reported. The store is only read.

    python stream_bench.py STORE chr1 --tiles 120
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cold_batch_bench import evict, read_bytes  # noqa: E402


def worker(a: argparse.Namespace) -> None:
    from genoray import SparseVar3

    mode = a.worker
    sv = SparseVar3(a.store, io="prefetch" if mode == "prefetch" else "mmap")
    if mode == "random":
        sv._reader(a.contig).advise_random(True)
    t_size = sv.tile_size
    sv.decode(a.contig, [(0, 10)])  # open state
    h = hashlib.sha1()
    if mode == "hot":
        for t in range(a.tiles):
            sv.decode(a.contig, [(t * t_size, (t + 1) * t_size)])
    else:
        evict(f"{a.store}/{a.contig}")
    b0, t0 = read_bytes(a.store), time.perf_counter()
    for t in range(a.tiles):
        out = sv.decode(a.contig, [(t * t_size, (t + 1) * t_size)])
        for v in out.data.values():
            h.update(v.tobytes())
        h.update(out.offsets.tobytes())
    dt, db = time.perf_counter() - t0, read_bytes(a.store) - b0
    print(json.dumps({"s": dt, "mb": db / 1e6, "sha": h.hexdigest()}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("contig")
    ap.add_argument("--tiles", type=int, default=120)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--modes", nargs="+", default=["hot", "mmap", "random", "prefetch"])
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    best: dict[str, dict] = {}
    shas = set()
    for _ in range(a.reps):
        for m in a.modes:
            cmd = [
                sys.executable,
                "-I",
                __file__,
                a.store,
                a.contig,
                "--tiles",
                str(a.tiles),
                "--worker",
                m,
            ]
            r = json.loads(
                subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
            )
            shas.add(r["sha"])
            if m not in best or r["s"] < best[m]["s"]:
                best[m] = r
    assert len(shas) == 1, "outputs differ between modes"
    print(
        f"load {os.getloadavg()[0]:.0f}, threads {os.environ.get('RAYON_NUM_THREADS', 'all')}"
    )
    for m, r in best.items():
        print(f"{m:9s} min {r['s']:7.2f} s  read {r['mb']:8.1f} MB")


if __name__ == "__main__":
    main()
