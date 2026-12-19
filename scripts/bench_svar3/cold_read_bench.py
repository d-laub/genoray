"""Cold-tier H decode benchmark: plain site-row regimes on one contig (R3).

One pass decodes, for every `--tile-stride`-th tile of `--contig`, one sample
from each haplotype block: one chunk per (block, tile), each touched once, so
the decoded-chunk cache never helps and the pass measures chunk decode (H:
site-list lookups) rather than I/O. A fresh `SparseVar3` per regime means an
empty cache and fresh readers.

Regimes are `--chunk-cache` budgets (the plain share is half of one):

- a small budget (e.g. `1MiB`): the plain share is below one tile's window, so
  every chunk decodes against the compact site list (row by row);
- a middle budget (e.g. `64MiB`): below the whole contig list but above a
  window (the biobank regime the windowed rows exist for);
- a large budget (e.g. `2GiB`): the whole list would fit (the pre-window
  behaviour; each window is still built once here).

Reported per regime: wall seconds, process CPU seconds (user + system, all
threads; the number to compare on a loaded host), load average before and
after, plain-row stats, and a CRC of the decoded calls. All CRCs must agree
(decode is identical in every regime).

    RAYON_NUM_THREADS=8 python cold_read_bench.py STORE --contig chr1 \\
        --chunk-cache 1MiB 64MiB 2GiB [--vs-hot HOT_STORE]
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
import zlib

import numpy as np

from genoray import SparseVar3


def _cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def _pass(
    sv: SparseVar3, contig: str, tiles: list[int], tile_size: int, order: str
) -> int:
    """Decode one sample per block for every tile in `tiles`; CRC of the calls.

    `order`: `tile` (all blocks of a tile, tiles ascending: every window is used
    by every block while resident), `block` (all tiles of a block, blocks
    ascending: a cyclic scan over the windows) `random` (the same pairs in a seeded
    random order, in batches of 32) or `drift` (a hot set of tiles that moves).
    """
    n_blocks = -(-sv.ploidy * sv.n_samples // 1024)
    per_block = 1024 // sv.ploidy
    sample_of = [min(b * per_block, sv.n_samples - 1) for b in range(n_blocks)]
    pairs = np.array([(t, b) for t in tiles for b in range(n_blocks)], dtype=np.int64)
    if order == "block":
        pairs = pairs[np.lexsort((pairs[:, 0], pairs[:, 1]))]
    elif order == "random":
        pairs = pairs[np.random.default_rng(0).permutation(len(pairs))]
    elif order == "drift":
        # Four phases; in each 90% of the pairs fall in 12 hot tiles (a new
        # set per phase), the rest anywhere: a working set that moves.
        rng = np.random.default_rng(0)
        n, ph = len(pairs), len(pairs) // 4
        t_hot = np.stack(
            [rng.choice(tiles[p * 60 : p * 60 + 60], 12) for p in range(4)]
        )
        t = np.where(
            rng.random(n) < 0.9,
            t_hot[np.arange(n) // ph % 4, rng.integers(0, 12, n)],
            rng.choice(tiles, n),
        )
        pairs = np.stack([t, rng.integers(0, n_blocks, n)], axis=1)
    crc = 0
    for i in range(0, len(pairs), 32 if order != "block" else len(tiles)):
        batch = pairs[i : i + (32 if order != "block" else len(tiles))]
        s = batch[:, 0] * tile_size
        out = sv._decode_pairs(
            contig, s, s + tile_size, [sample_of[b] for b in batch[:, 1]]
        )
        for name in ("pos", "ilen"):
            crc = zlib.crc32(np.ascontiguousarray(out.data[name]).tobytes(), crc)
        crc = zlib.crc32(np.ascontiguousarray(out.offsets).tobytes(), crc)
    return crc


def _stored_bytes(store: str, contig: str, tiles: list[int]) -> int:
    """Stored (compressed) bytes of the chunks `_pass` decodes."""
    nt = np.fromfile(f"{store}/{contig}/block_ntiles.bin", dtype="<u4").astype(np.int64)
    ln = np.fromfile(f"{store}/{contig}/chunk_len.bin", dtype="<u4").astype(np.int64)
    start = np.concatenate([[0], np.cumsum(nt)[:-1]])
    t = np.array(tiles, dtype=np.int64)
    rows = (start[:, None] + t[None, :])[t[None, :] < nt[:, None]]
    return int(ln[rows].sum())


def _run(store: str, label: str, args: argparse.Namespace, cache: str) -> dict:
    sv = SparseVar3(store, chunk_cache=cache)
    tile_size = json.load(open(f"{store}/meta.json"))["tile_size"]
    last = int(sv._reader(args.contig).site_positions().max())
    n_tiles = -(-last // tile_size)
    tiles = list(range(0, int(n_tiles), args.tile_stride))[: args.tiles]
    load0, c0, t0 = os.getloadavg()[0], _cpu(), time.perf_counter()
    crc = _pass(sv, args.contig, tiles, tile_size, args.order)
    wall, cpu = time.perf_counter() - t0, _cpu() - c0
    _, plain, builds = sv._cache._plain_stats()
    rebuilt, demand = sv._cache._rebuild_stats()
    return {
        "label": label,
        "chunk_cache": cache,
        "tiles": len(tiles),
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "load1_before": load0,
        "load1_after": os.getloadavg()[0],
        "plain_bytes": plain,
        "plain_builds": builds,
        "rebuilt_bytes": rebuilt,
        "compact_demand": demand,
        "resident_bytes": sv._cache._resident_bytes(),
        "stored_bytes": _stored_bytes(store, args.contig, tiles),
        "crc": crc,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("store")
    ap.add_argument("--contig", default="chr1")
    ap.add_argument("--chunk-cache", nargs="+", default=["1MiB", "64MiB", "2GiB"])
    ap.add_argument(
        "--order", choices=("tile", "block", "random", "drift"), default="tile"
    )
    ap.add_argument("--tiles", type=int, default=40)
    ap.add_argument("--tile-stride", type=int, default=6)
    ap.add_argument("--repeat", type=int, default=3, help="min-of-N per regime")
    ap.add_argument("--vs-hot", help="hot store: also time a fresh-reader pass on it")
    args = ap.parse_args()
    # Warm the page cache once so the regimes compare CPU, not NFS.
    _run(args.store, "warmup", args, args.chunk_cache[-1])
    rows = []
    for cache in args.chunk_cache:
        runs = [_run(args.store, "cold", args, cache) for _ in range(args.repeat)]
        best = min(runs, key=lambda r: r["cpu_s"])
        best["wall_all"] = [r["wall_s"] for r in runs]
        best["cpu_all"] = [r["cpu_s"] for r in runs]
        rows.append(best)
    if args.vs_hot:
        _run(args.vs_hot, "warmup-hot", args, "1MiB")
        runs = [_run(args.vs_hot, "hot", args, "1MiB") for _ in range(args.repeat)]
        best = min(runs, key=lambda r: r["cpu_s"])
        best["wall_all"] = [r["wall_s"] for r in runs]
        best["cpu_all"] = [r["cpu_s"] for r in runs]
        rows.append(best)
    crcs = {r["crc"] for r in rows}
    print(json.dumps({"rows": rows, "decode_identical": len(crcs) == 1}, indent=1))
    if len(crcs) != 1:
        raise SystemExit("decode differs between regimes")


if __name__ == "__main__":
    main()
