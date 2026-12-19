"""Cold (page cache evicted) batch-query benchmark of a SVAR3 contig.

Draws N random (L bp, sample) pairs and, per ``--io`` mode, times one
``decode_pairs`` on a freshly opened store whose files were evicted with
``posix_fadvise(DONTNEED)`` (valid on NFS, not on overlay; pages a process
has already touched stay mapped, so every measurement runs in its own
subprocess). Reports wall time and the NFS bytes read (``/proc/self/mountstats``
``READ`` bytes of the store's mount, falling back to ``/proc/self/io``).
Modes are interleaved over ``--reps`` and the minimum is reported. Use
``RAYON_NUM_THREADS=1`` for the serial-fault number. The store is only read.

    RAYON_NUM_THREADS=1 python cold_batch_bench.py STORE chr1 --n 256 --len 100000
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np


def evict(d: str) -> None:
    for f in glob.glob(f"{d}/**/*", recursive=True):
        if os.path.isfile(f):
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)


def read_bytes(path: str) -> int:
    """Bytes the kernel fetched for this process from `path`'s filesystem."""
    mount = ""
    best = -1
    with open("/proc/self/mountinfo") as fh:
        for line in fh:
            mp = line.split()[4]
            if os.path.abspath(path).startswith(mp) and len(mp) > best:
                best, mount = len(mp), mp
    cur = False
    with open("/proc/self/mountstats") as fh:
        for line in fh:
            if line.startswith("device"):
                cur = f"mounted on {mount} with" in line
            elif cur and "bytes:" in line:
                # bytes: normal-read normal-write direct-read direct-write
                # server-read server-write read-pages write-pages
                return int(line.split()[5])
    with open("/proc/self/io") as fh:
        for line in fh:
            if line.startswith("read_bytes"):
                return int(line.split()[1])
    raise RuntimeError("cannot read byte counters")


def draw(sv, contig: str, n: int, length: int, seed: int):
    pos = sv._reader(contig).site_positions()
    lo, hi = int(pos.min()), int(pos.max())
    rng = np.random.default_rng(seed)
    starts = rng.integers(lo, hi - length, n)
    return starts, starts + length, rng.integers(0, sv.n_samples, n)


def worker(a: argparse.Namespace) -> None:
    from genoray import SparseVar3

    # "random": plain MADV_RANDOM, no prefetch (the pre-R1 cold baseline).
    sv = SparseVar3(a.store, io="mmap" if a.worker == "random" else a.worker)
    if a.worker == "random":
        sv._reader(a.contig).advise_random(True)
    starts, ends, samples = draw(sv, a.contig, a.n, a.len, a.seed)
    sv._decode_pairs(a.contig, starts[:1], ends[:1], samples[:1])  # open state
    if a.ids:
        sv._decode_pairs_ids(a.contig, starts[:1], ends[:1], samples[:1])
    evict(f"{a.store}/{a.contig}")
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    b0, t0 = read_bytes(a.store), time.perf_counter()
    if a.ids:
        out = sv._decode_pairs_ids(a.contig, starts, ends, samples)
    else:
        out = sv._decode_pairs(a.contig, starts, ends, samples)
    dt, db = time.perf_counter() - t0, read_bytes(a.store) - b0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    h = hashlib.sha1()
    if a.ids:
        for k in sorted(out):
            h.update(np.asarray(out[k]).tobytes())
        calls = int(out["off"][-1])
    else:
        for v in out.data.values():
            h.update(v.tobytes())
        h.update(out.offsets.tobytes())
        calls = int(out.offsets[-1])
    print(
        json.dumps(
            {
                "s": dt,
                "mb": db / 1e6,
                "majflt": ru1.ru_majflt - ru0.ru_majflt,
                "cpu": ru1.ru_utime + ru1.ru_stime - ru0.ru_utime - ru0.ru_stime,
                "sha": h.hexdigest(),
                "calls": calls,
            }
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("contig")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--len", type=int, default=100_000)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=["mmap", "random", "prefetch"])
    ap.add_argument(
        "--ids", action="store_true", help="site-id query (_decode_pairs_ids)"
    )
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
                "--n",
                str(a.n),
                "--len",
                str(a.len),
                "--seed",
                str(a.seed),
                "--worker",
                m,
            ]
            if a.ids:
                cmd.append("--ids")
            r = json.loads(
                subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
            )
            shas.add(r["sha"])
            if m not in best or r["s"] < best[m]["s"]:
                best[m] = r
    assert len(shas) == 1, "outputs differ between io modes"
    print(
        f"load {os.getloadavg()[0]:.0f}, threads {os.environ.get('RAYON_NUM_THREADS', 'all')}, "
        f"calls {best[a.modes[0]]['calls']}"
    )
    for m, r in best.items():
        print(
            f"{m:9s} min {r['s'] * 1e3:7.0f} ms  read {r['mb']:8.1f} MB  "
            f"majflt {r['majflt']:7d}  cpu {r['cpu'] * 1e3:6.0f} ms"
        )


if __name__ == "__main__":
    main()
