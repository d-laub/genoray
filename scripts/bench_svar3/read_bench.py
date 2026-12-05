"""SVAR3 vs SVAR2 random (region, sample) read benchmark (spec §9, Task 15).

Queries are uniform random `(region, sample)` pairs: a region of fixed length
`--region-len` with a uniform start inside the contig's variant span, and a
uniform sample. Both stores answer the same pairs.

- SVAR3 answers a batch with `SparseVar3._decode_pairs` (one pair per row).
- SVAR2 has no pairs API. Ruling R6 fixes its baseline to the search/gather
  split GVL uses, `SparseVar2._find_ranges` + `_gather_ranges`, in two forms:
  `cross` (one call per batch with every region and the batch's samples, so
  the store does the full `batch x batch` cross product and only the
  diagonal is wanted) and `pairs` (one find+gather per pair with
  `samples=[s]`, i.e. exactly the requested work plus Python call overhead).
  The headline SVAR2 number is the FASTER of the two, so the ratio is
  conservative. GVL's exact call pattern was not checked (its note lives in
  another repo).

Throughput is measured warm (after `--warmup` untimed batches): calls/s and
queries/s. Each store's calls are counted from its OWN output: SVAR3 from the
decoded `Ragged`, SVAR2 from the gather dict (sparse `vk_off` spans plus the
set bits of each cell's `dense_present` row), outside the timed region.

Equivalence is checked, never assumed (outside every timed region):
- per (pair, hap) call counts of every SVAR2-timed pair against SVAR3;
- per (pair, hap) sorted call positions on the `--page-samples` cold pairs
  plus the first `--check-pairs` pairs of the first timed batch.
Any mismatch raises `EquivalenceError`.

Bytes and pages per query are measured cold, one pair at a time on
`--page-samples` pairs: every store file is evicted from the page cache first
(`--cold-method`: `auto` tries `echo 3 > drop_caches`, which empties the
WHOLE host page cache, then falls back to `fadvise`; `fadvise` is
`posix_fadvise(DONTNEED)` per store file only), then the query runs, and the
`/proc/self/io` `read_bytes` delta and the `mincore` residency delta over
every store file are recorded. mmap read-around readahead would otherwise
inflate a one-page fault to ~32 pages either side, so the store's mappings in
this process are `madvise(MADV_RANDOM)`'d (which disables read-around) for the
page pass; `readahead_*` keys repeat the pass with default advice.

For SVAR3 the spec's goal 3 metric is also reported: distinct `chunks.bin`
pages per tile for ONE (region, hap), from single-hap cold queries, under two
normalizations: per OCCUPIED tile (non-zero chunk for the hap's block; the
goal-3 verdict, matching `page_model.py`) and per overlapped tile (including
empty tiles).

Prints (and with `--out`, writes) one JSON object.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

PAGE = 4096


class EquivalenceError(AssertionError):
    """SVAR2 and SVAR3 disagree on the calls of some (region, sample) pair."""


_MADV_NORMAL, _MADV_RANDOM, _MADV_DONTNEED = 0, 1, 4

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
_libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]


# ------------------------------------------------------------------ page cache


def store_files(store: Path) -> list[Path]:
    return sorted(p.resolve() for p in Path(store).rglob("*") if p.is_file())


def resident_pages(path: Path) -> int:
    """Pages of `path` in the page cache (`mincore` over a private mapping)."""
    n = path.stat().st_size
    if n == 0:
        return 0
    fd = os.open(path, os.O_RDONLY)
    try:
        a = _libc.mmap(None, n, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    finally:
        os.close(fd)
    if a in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_errno(), f"mmap {path}")
    try:
        vec = ctypes.create_string_buffer((n + PAGE - 1) // PAGE)
        if _libc.mincore(ctypes.c_void_p(a), n, vec) != 0:
            raise OSError(ctypes.get_errno(), f"mincore {path}")
        return int(np.count_nonzero(np.frombuffer(vec.raw, np.uint8) & 1))
    finally:
        _libc.munmap(ctypes.c_void_p(a), n)


def read_bytes() -> int:
    with open("/proc/self/io") as f:
        for line in f:
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    raise RuntimeError("no read_bytes in /proc/self/io")


def _try_drop_caches() -> bool:
    try:
        os.sync()
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3\n")
        return True
    except OSError:
        return False


def evict(files: list[Path], method: str, roots: list[Path] | None = None) -> None:
    """Evict `files` from the page cache.

    Pages mapped by a live mapping (the readers' own mmaps) are not evicted by
    `fadvise`, so this process's mappings under `roots` first drop their page
    table entries with `madvise(MADV_DONTNEED)` (they refault on next touch).
    """
    if roots:
        madvise_store_maps(list(roots), _MADV_DONTNEED)
    if method == "drop_caches":
        _try_drop_caches()
        return
    if method == "none":
        return
    for p in files:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def pick_cold_method(files: list[Path], roots: list[Path]) -> str:
    """`drop_caches` if writable; else `fadvise` if it actually evicts; else `none`."""
    if _try_drop_caches():
        return "drop_caches"
    big = max(files, key=lambda p: p.stat().st_size)
    with open(big, "rb") as f:
        f.read(1 << 20)
    evict([big], "fadvise", roots)
    return "fadvise" if resident_pages(big) == 0 else "none"


def madvise_store_maps(roots: list[Path], advice: int) -> int:
    """`madvise` every mapping of a file under `roots` in this process."""
    prefixes = [str(Path(r).resolve()) for r in roots]
    n = 0
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split(maxsplit=5)
            if len(parts) < 6:
                continue
            path = parts[5].strip()
            if not any(path.startswith(p) for p in prefixes):
                continue
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            if _libc.madvise(ctypes.c_void_p(lo), hi - lo, advice) == 0:
                n += 1
    return n


def cold_probe(
    run: Callable[[], object],
    files: list[Path],
    method: str,
    roots: list[Path],
    random_advice: bool,
) -> tuple[int, dict[str, int]]:
    """Evict, run once, return (`read_bytes` delta, per-file resident delta)."""
    evict(files, method, roots)
    madvise_store_maps(roots, _MADV_RANDOM if random_advice else _MADV_NORMAL)
    before = {str(p): resident_pages(p) for p in files}
    r0 = read_bytes()
    run()
    r1 = read_bytes()
    after = {str(p): resident_pages(p) for p in files}
    return r1 - r0, {k: after[k] - before[k] for k in after}


# --------------------------------------------------------------------- queries


def contig_span(svar3: Path, contig: str) -> tuple[int, int]:
    """[min, max] variant position of `contig` over every SVAR3 callset."""
    lo, hi = None, None
    for cs in sorted((svar3 / contig / "callsets").iterdir()):
        for cls in ("snp", "indel"):
            p = cs / cls / "pos.bin"
            if p.is_file() and p.stat().st_size:
                pos = np.fromfile(p, np.uint32)
                lo = int(pos.min()) if lo is None else min(lo, int(pos.min()))
                hi = int(pos.max()) if hi is None else max(hi, int(pos.max()))
    if lo is None or hi is None:
        raise ValueError(f"{svar3}: contig {contig} has no sites")
    return lo, hi + 1


def make_queries(
    rng: np.random.Generator, n: int, span: tuple[int, int], L: int, n_samples: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo, hi = span
    starts = rng.integers(lo, max(lo + 1, hi - L + 1), size=n, dtype=np.int64)
    return starts, starts + L, rng.integers(0, n_samples, size=n, dtype=np.int64)


def n_calls(rag) -> int:
    return int(np.asarray(rag["pos"].data).shape[0])


def svar3_hap_counts(rag) -> np.ndarray:
    """(N, P) calls per (pair, hap) of a `_decode_pairs` result."""
    return np.asarray(rag.lengths, np.int64)


def svar3_cells(rag) -> list[list[list[int]]]:
    """Per pair, per hap: sorted call positions of a `_decode_pairs` result."""
    lens = svar3_hap_counts(rag)
    pos = np.asarray(rag["pos"].data)
    off = np.concatenate([[0], np.cumsum(lens.ravel())])
    n, P = lens.shape
    return [
        [sorted(pos[off[i * P + p] : off[i * P + p + 1]].tolist()) for p in range(P)]
        for i in range(n)
    ]


def _dense_bits(g) -> tuple[np.ndarray, np.ndarray]:
    bits = np.unpackbits(np.asarray(g["dense_present"]), bitorder="little")
    return bits.astype(bool), np.asarray(g["dense_present_off"], np.int64)


def _cell_ids(g, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    S, P = int(g["n_samples"]), int(g["ploidy"])
    return ((r * S + s)[:, None] * P + np.arange(P)[None, :]).astype(np.int64)


def svar2_counts(g, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(len(r), P) calls per hap of cells (region r[i], sample s[i]) of a
    `_gather_ranges` dict: sparse `vk_off` span + set `dense_present` bits."""
    c = _cell_ids(g, np.asarray(r, np.int64), np.asarray(s, np.int64))
    vk_off = np.asarray(g["vk_off"], np.int64)
    bits, dpo = _dense_bits(g)
    cs = np.concatenate([[0], np.cumsum(bits, dtype=np.int64)])
    return (vk_off[c + 1] - vk_off[c]) + (cs[dpo[c + 1]] - cs[dpo[c]])


def svar2_cells(g, cells: list[tuple[int, int]]) -> list[list[list[int]]]:
    """Per (region, sample) cell, per hap: sorted call positions of a
    `_gather_ranges` dict (sparse `vk_pos` + dense positions whose bit is set)."""
    vk_pos = np.asarray(g["vk_pos"])
    vk_off = np.asarray(g["vk_off"], np.int64)
    dpos = np.asarray(g["dense_pos"])
    dr = np.asarray(g["dense_range"], np.int64)
    bits, dpo = _dense_bits(g)
    out = []
    for r, s in cells:
        haps = []
        for c in _cell_ids(g, np.array([r]), np.array([s]))[0]:
            d0, d1 = dr[r]
            row = bits[dpo[c] : dpo[c + 1]]
            if row.shape[0] != d1 - d0:
                raise EquivalenceError(f"dense row width {row.shape[0]} != {d1 - d0}")
            dense = dpos[d0:d1][row]
            sparse = vk_pos[vk_off[c] : vk_off[c + 1]]
            haps.append(sorted(np.concatenate([sparse, dense]).tolist()))
        out.append(haps)
    return out


# ----------------------------------------------------------------------- bench


def _pin(cpus: int | None) -> list[int]:
    avail = sorted(os.sched_getaffinity(0))
    if cpus:
        avail = avail[:cpus]
        os.sched_setaffinity(0, avail)
    return avail


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--svar2", type=Path, required=True)
    p.add_argument("--svar3", type=Path, required=True)
    p.add_argument("--contig", default=None, help="default: first SVAR3 contig")
    p.add_argument("--region-len", type=int, required=True)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--n-batches", type=int, default=8)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--page-samples", type=int, default=32)
    p.add_argument(
        "--svar2-mode", choices=("best", "cross", "pairs", "none"), default="best"
    )
    p.add_argument(
        "--svar2-max-pairs",
        type=int,
        default=4096,
        help="cap on pairs the per-pair SVAR2 loop times (it is slow)",
    )
    p.add_argument(
        "--svar2-n-batches",
        type=int,
        default=None,
        help="time SVAR2 `cross` on only the first N timed batches (it is slow)",
    )
    p.add_argument(
        "--check-pairs",
        type=int,
        default=64,
        help="pairs of the first timed batch whose positions are compared",
    )
    p.add_argument(
        "--cold-method",
        choices=("auto", "fadvise", "none"),
        default="auto",
        help="auto tries drop_caches (whole host cache) first; tests use fadvise",
    )
    p.add_argument("--cpus", type=int, default=None, help="pin to N CPUs")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    cpus = _pin(a.cpus)
    # Imported after pinning so rayon sizes its pool from the pinned set.
    from genoray import SparseVar2, SparseVar3

    sv3 = SparseVar3(a.svar3)
    sv2 = SparseVar2(a.svar2)
    contig = a.contig or sv3.contigs[0]
    names2 = list(sv2.available_samples)
    if list(sv3.available_samples) != names2:
        raise ValueError("SVAR2 and SVAR3 stores must hold the same samples in order")
    span = contig_span(a.svar3, sv3._resolve_contig(contig))
    rng = np.random.default_rng(a.seed)
    L, N = a.region_len, a.batch
    batches = [
        make_queries(rng, N, span, L, sv3.n_samples)
        for _ in range(a.warmup + a.n_batches)
    ]
    warm, timed = batches[: a.warmup], batches[a.warmup :]
    n_q = N * len(timed)

    # ---- SVAR3 warm throughput
    def v3(b):
        s, e, smp = b
        return sv3._decode_pairs(contig, s, e, smp)

    for b in warm:
        v3(b)
    per_batch: list[int] = []
    t0 = time.perf_counter()
    for b in timed:
        per_batch.append(n_calls(v3(b)))
    t3 = time.perf_counter() - t0
    calls = sum(per_batch)
    res3: dict = {"seconds": t3, "calls": calls, "queries": n_q}

    # ---- equivalence bookkeeping (all checks run outside timed regions)
    eq = {"pairs_checked": 0, "calls_checked": 0, "count_pairs_checked": 0}
    eq_bad: list[str] = []

    def check_counts(c2: np.ndarray, c3: np.ndarray, where: str) -> None:
        eq["count_pairs_checked"] += int(c2.shape[0])
        if c2.shape != c3.shape:
            eq_bad.append(f"{where}: count shape {c2.shape} != {c3.shape}")
        elif not np.array_equal(c2, c3):
            bad = np.flatnonzero((c2 != c3).any(1))
            eq_bad.append(f"{where}: count mismatch at pairs {bad[:5].tolist()}")

    def check_positions(starts, ends, smps) -> None:
        for s, e, m in zip(starts, ends, smps, strict=True):
            s, e, m = int(s), int(e), int(m)
            p3 = svar3_cells(sv3._decode_pairs(contig, [s], [e], [m]))[0]
            p2 = svar2_cells(v2_pair(s, e, m), [(0, 0)])[0]
            eq["pairs_checked"] += 1
            eq["calls_checked"] += sum(len(h) for h in p3)
            if p2 != p3:
                eq_bad.append(f"pos mismatch at ({s}, {e}, sample {m}): {p2} != {p3}")

    # ---- SVAR2 warm throughput
    def v2_cross(b):
        s, e, smp = b
        names = [names2[i] for i in smp]
        return sv2._gather_ranges(contig, sv2._find_ranges(contig, s, e, names))

    def v2_pair(s, e, smp):
        return sv2._gather_ranges(
            contig, sv2._find_ranges(contig, [s], [e], [names2[smp]])
        )

    modes: dict[str, dict] = {}
    if a.svar2_mode in ("best", "cross"):
        nb = min(a.svar2_n_batches or len(timed), len(timed))
        for b in warm:
            v2_cross(b)
        find_s = gather_s = 0.0
        cross_calls = 0
        diag = np.arange(N)
        for b in timed[:nb]:
            s, e, smp = b
            t0 = time.perf_counter()
            bundle = sv2._find_ranges(contig, s, e, [names2[i] for i in smp])
            t1 = time.perf_counter()
            g = sv2._gather_ranges(contig, bundle)
            gather_s += time.perf_counter() - t1
            find_s += t1 - t0
            del bundle
            # Untimed: count SVAR2's own diagonal calls, check against SVAR3.
            c2 = svar2_counts(g, diag, diag)
            del g
            check_counts(c2, svar3_hap_counts(v3(b)), "cross")
            cross_calls += int(c2.sum())
        modes["cross"] = {
            "seconds": find_s + gather_s,
            "find_seconds": find_s,
            "gather_seconds": gather_s,
            "queries": N * nb,
            "calls": cross_calls,
            "calls_source": "svar2",
            "cells_computed": N * N * nb,
        }
    if a.svar2_mode in ("best", "pairs"):
        flat = [
            (int(s), int(e), int(m)) for b in timed for s, e, m in zip(*b, strict=True)
        ][: a.svar2_max_pairs]
        for b in warm:
            v2_pair(int(b[0][0]), int(b[1][0]), int(b[2][0]))
        t = 0.0
        zero = np.zeros(1, np.int64)
        c2_rows = []
        for q in flat:
            t0 = time.perf_counter()
            g = v2_pair(*q)
            t += time.perf_counter() - t0
            c2_rows.append(svar2_counts(g, zero, zero)[0])  # untimed
        c2 = np.array(c2_rows, np.int64).reshape(len(flat), -1)
        ss, ee, mm = (np.array(c) for c in zip(*flat, strict=True))
        c3 = svar3_hap_counts(sv3._decode_pairs(contig, ss, ee, mm))
        check_counts(c2, c3, "pairs")
        modes["pairs"] = {
            "seconds": t,
            "queries": len(flat),
            "calls": int(c2.sum()),
            "calls_source": "svar2",
        }
    for m in modes.values():
        c = m["calls"]
        m["queries_per_s"] = m["queries"] / m["seconds"]
        m["calls_per_s"] = c / m["seconds"]

    # ---- cold bytes/pages per query
    files3, files2 = store_files(a.svar3), store_files(a.svar2)
    if a.cold_method == "auto":
        method = pick_cold_method(files3, [a.svar3, a.svar2])
    else:
        method = a.cold_method
    qs, qe, qm = make_queries(
        np.random.default_rng(a.seed + 1), a.page_samples, span, L, sv3.n_samples
    )
    rdr3 = sv3._reader(contig)
    chunks3 = str((a.svar3 / sv3._resolve_contig(contig) / "chunks.bin").resolve())

    by_file: dict[str, dict[str, float]] = {}

    def cold_stats(run_one, files, root, random_advice, tag=None):
        rb, pg, pg_chunks = [], [], []
        acc: dict[str, int] = {}
        for i in range(a.page_samples):
            b, d = cold_probe(
                lambda i=i: run_one(i), files, method, [root], random_advice
            )
            rb.append(b)
            pg.append(sum(max(v, 0) for v in d.values()))
            pg_chunks.append(max(d.get(chunks3, 0), 0))
            for k, v in d.items():
                rel = str(Path(k).relative_to(Path(root).resolve()))
                acc[rel] = acc.get(rel, 0) + max(v, 0)
        if tag:
            by_file[tag] = {k: v / a.page_samples for k, v in sorted(acc.items()) if v}
        return rb, pg, pg_chunks

    def one3(i):
        return sv3._decode_pairs(contig, qs[i : i + 1], qe[i : i + 1], qm[i : i + 1])

    def one2(i):
        return v2_pair(int(qs[i]), int(qe[i]), int(qm[i]))

    one2(0)  # open SVAR2's contig reader (mmaps) before advising
    rb3, pg3, _ = cold_stats(one3, files3, a.svar3, True, "svar3")
    rb3_ra, pg3_ra, _ = cold_stats(one3, files3, a.svar3, False)
    rb2, pg2, _ = cold_stats(one2, files2, a.svar2, True, "svar2")
    rb2_ra, pg2_ra, _ = cold_stats(one2, files2, a.svar2, False)

    # Goal 3: chunks.bin pages per overlapped tile for ONE (region, hap).
    T = sv3.tile_size
    P = sv3.ploidy

    def one_hap(i):
        h = int(qm[i]) * P + (i % P)
        return rdr3.decode_batch([(int(qs[i]), int(qe[i]))], [h], False)

    _, _, pg_hap = cold_stats(one_hap, files3, a.svar3, True)
    cdir = a.svar3 / sv3._resolve_contig(contig)
    ntiles = np.fromfile(cdir / "block_ntiles.bin", np.uint32).astype(np.int64)
    clen = np.fromfile(cdir / "chunk_len.bin", np.uint32)
    base = np.concatenate([[0], np.cumsum(ntiles)])
    tiles, occ = [], []
    for i in range(a.page_samples):
        s, e = int(qs[i]), int(qe[i])
        t0, t1 = s // T, (e - 1) // T
        tiles.append(t1 - t0 + 1)
        blk = (int(qm[i]) * P + (i % P)) // sv3.block_size
        ts = np.arange(t0, min(t1, ntiles[blk] - 1) + 1)
        occ.append(int(np.count_nonzero(clen[base[blk] + ts])) if ts.size else 0)
    per_tile = [c / t for c, t in zip(pg_hap, tiles, strict=True)]
    per_occ = [c / o for c, o in zip(pg_hap, occ, strict=True) if o]

    # ---- equivalence: positions on the cold pairs + head of the first batch
    check_positions(qs, qe, qm)
    k = min(a.check_pairs, N)
    check_positions(timed[0][0][:k], timed[0][1][:k], timed[0][2][:k])
    eq["mismatches"] = len(eq_bad)
    if eq_bad:
        raise EquivalenceError(
            f"{len(eq_bad)} SVAR2/SVAR3 mismatches; first: " + "; ".join(eq_bad[:3])
        )

    res3.update(
        calls_per_s=calls / t3,
        queries_per_s=n_q / t3,
        bytes_per_query=float(np.mean(rb3)),
        pages_per_query=float(np.mean(pg3)),
        readahead_bytes_per_query=float(np.mean(rb3_ra)),
        readahead_pages_per_query=float(np.mean(pg3_ra)),
        # Goal 3 verdict: per OCCUPIED tile (non-empty chunk of the hap's block).
        chunk_pages_per_occupied_tile_mean=float(np.mean(per_occ)) if per_occ else 0.0,
        chunk_pages_per_occupied_tile_max=float(np.max(per_occ)) if per_occ else 0.0,
        chunk_pages_per_overlapped_tile_mean=float(np.mean(per_tile)),
        chunk_pages_per_overlapped_tile_max=float(np.max(per_tile)),
        tiles_per_region_mean=float(np.mean(tiles)),
        occupied_tiles_per_region_mean=float(np.mean(occ)),
        regions_with_no_occupied_tile=int(sum(o == 0 for o in occ)),
    )
    out: dict = {
        "config": {
            "svar2": str(a.svar2),
            "svar3": str(a.svar3),
            "contig": contig,
            "span": list(span),
            "region_len": L,
            "batch": N,
            "n_batches": a.n_batches,
            "seed": a.seed,
            "page_samples": a.page_samples,
            "tile_size": T,
            "block_size": sv3.block_size,
            "n_samples": sv3.n_samples,
            "cpus": len(cpus),
        },
        "cold_method": method,
        "equivalence": eq,
        "svar3": res3,
        "svar2_modes": modes,
        "pages_per_query_by_file": by_file,
    }
    if modes:
        best = max(modes, key=lambda k: modes[k]["queries_per_s"])
        res2 = dict(modes[best])
        res2.update(
            mode=best,
            bytes_per_query=float(np.mean(rb2)),
            pages_per_query=float(np.mean(pg2)),
            readahead_bytes_per_query=float(np.mean(rb2_ra)),
            readahead_pages_per_query=float(np.mean(pg2_ra)),
        )
        out["svar2"] = res2
        out["speedup_queries_per_s"] = res3["queries_per_s"] / res2["queries_per_s"]
    text = json.dumps(out, indent=1)
    print(text, flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
