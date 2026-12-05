"""LAI ingest-pattern benchmark: dense marker slabs from SVAR3, SVAR2 and PGEN.

Mirrors the genoray ingest path of cuevo PR 508's local-ancestry design
(`docs/superpowers/specs/2026-11-30-local-ancestry-design.md`, "The
production ingest path", ~L568-830; PR 508 itself ships no genoray reader):

- **Site set.** One shared marker set, chosen once: common biallelic SNPs
  (MAF >= `--maf` among called haplotypes; a position holding exactly one
  atom, `ilen == 0`, one-base ALT), a random `--marker-frac` of the
  qualifying sites (capped by `--max-markers`), sorted. The same positions
  are read for the panel and for every target chunk. Because a selected
  position holds exactly one atom in the store, a call at that position is
  that site's ALT, so every form scatters by position alone.
- **Output.** A dense `uint8` slab, REF=0, ALT=1, MISSING=2. The panel is
  site-major `(n_sites, H)`; a target chunk is hap-major `(H_chunk, n_sites)`
  (the device layout, one target haplotype per row).
- **Blocking.** Sites are processed in blocks of `--site-block` (4096). One
  store call covers at most `max(1, --cell-cap // H)` sites of a block, so a
  call's dense footprint is bounded (cuevo: "reads are tile-bounded").
- **Shapes.** `panel`: every haplotype x every marker, whole contig.
  `chunk{N}_{contiguous,random}`: N target haplotypes (contiguous flat hap
  indices from a random start, or N random ones, sorted) x every marker.
  Each round draws a fresh chunk (seed + round); every form reads the same
  chunk in that round.

Forms (a missing input is skipped):

- `svar3_points`: `decode(haplotypes=..., missing=True,
  regions_overlap="pos")` over one 1-bp region per marker. The slab is
  `diff(offsets) > 0` of the calls (ALT) and of the no-calls (MISSING), so no
  position matching is needed. This is the region_counts shape
  (`region_counts` is the same `decode_batch` reduced to offsets) plus the
  no-calls in the same call.
- `svar3_span`: the same `decode` over one region spanning the call's
  markers, then the calls at marker positions scattered (searchsorted) into
  the slab. Reads every site in the span, selected or not.
- `svar2_points` / `svar2_span`: `_find_ranges` + `_gather_ranges` for the
  samples covering the chunk, calls unpacked to `(pos, row)` (no key
  decode), scattered by position. SVAR2 stores no missingness, so its slab
  never holds MISSING: it does strictly less work (genotype only).
- `dense_slab`: `SparseVar3.dense_slab` (native Rust slab, GIL released)
  called once for the whole slab (all markers, the chunk's haplotypes, the
  markers' ALT bases as `alleles=`, `layout="site"` for the panel and
  `"hap"` for chunks). It ignores `--site-block` / `--cell-cap`: its
  footprint is the output slab. Its alphabet is wider (UNKNOWN=3, GAP=4: a
  deletion removing the marker), so it is checked against the SVAR3 slab
  under a containment rule (below). Needs `missingness == "recorded"`.
- `pgen`: genoray `PGEN.read_ranges` over 1-bp ranges (pgenlib dense
  read of only those variants, `set_samples` to the covering samples), the
  columns of the markers kept (a mask fixed at setup drops variants that
  merely overlap), `-1 -> 2`, cast to `uint8`.

Each form reports total, store (the reader calls) and scatter (the numpy
that turns the reader output into the slab) seconds. Equivalence, checked
on every slab outside the timed region: the two SVAR3 forms are identical;
SVAR2 equals SVAR3 wherever SVAR3 is not MISSING (and is REF where SVAR3 is
MISSING); PGEN equals SVAR3 wherever both are not MISSING. `dense_slab` equals SVAR3 wherever it
is REF or ALT; where SVAR3 is ALT it is ALT, UNKNOWN or GAP; where SVAR3 is
MISSING it is MISSING, UNKNOWN or GAP; where SVAR3 is REF it is REF,
MISSING or GAP (a no-call / call of a deletion over the marker, which
`regions_overlap="pos"` does not see). A mismatch raises `EquivalenceError`.

Memory, per form: `peak_rss_mb`, the largest rise of the process's peak RSS
over its RSS before the call across the timed rounds (`VmHWM`, reset with
`/proc/self/clear_refs` before each call; counts Rust and numpy
allocations, and the output slab), and `tracemalloc_peak_mb`, the
`tracemalloc` peak of one extra untimed run on round 0's chunk (Python and
numpy allocations only; Rust's are invisible to it). `--no-tracemalloc`
skips that run.

Timing as `usecase_bench`: CPUs pinned (`--cpus`), the form order
alternating each round, medians over `--rounds`. Before the rounds each form
runs once cold on round 0's chunk (store evicted with `fadvise` +
`madvise(DONTNEED)`, default readahead; pages by mincore delta), which also
warms it. Throughput is marker x haplotype cells per second.

Prints (and with `--out`, writes) one JSON object.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.bench_svar3.read_bench import _pin
from scripts.bench_svar3.usecase_bench import (
    EquivalenceError,
    cold_run,
    med,
    svar2_pos_rows,
    windows_by_sites,
)

REF, ALT, MISSING, UNKNOWN, GAP = 0, 1, 2, 3, 4
FORMS = (
    "svar3_points",
    "svar3_span",
    "svar2_points",
    "svar2_span",
    "pgen",
    "dense_slab",
)
_WHOLE = (0, 2**31 - 1)


# ------------------------------------------------------------- marker set


def select_markers(
    sv3, contig: str, maf: float, frac: float, max_markers: int | None, seed: int
) -> tuple[np.ndarray, dict]:
    """Sorted positions of the shared marker set, and selection stats.

    Site atoms come from `call_rate` (pos overlap, whole contig); ALT counts
    from a windowed all-haplotype `decode`. Allele number excludes no-calls
    when missingness is recorded.
    """
    H = sv3.n_samples * sv3.ploidy
    recorded = sv3.missingness == "recorded"
    if recorded:
        cr = sv3.call_rate(contig, [_WHOLE], regions_overlap="pos")
        pos = cr["pos"].to_numpy().astype(np.int64)
        ilen = cr["ilen"].to_numpy()
        alen = cr["allele"].bin.size().to_numpy()
        an_all = (cr["n_listed"] - cr["n_missing"]).to_numpy()
    else:  # no call_rate: atoms from a decode, every hap called
        pos = ilen = alen = an_all = None
    t0 = time.perf_counter()
    # ALT calls per position and per (pos, ilen, allele) atom, windowed
    c_pos, c_ilen, c_alen = [], [], []
    sites = pos if pos is not None else np.arange(*_span_of(sv3, contig))
    for w in windows_by_sites(np.unique(sites), max(1, (1 << 26) // H), None):
        rag = sv3.decode(contig, [w], regions_overlap="pos")
        c_pos.append(np.asarray(rag["pos"].data, np.int64))
        c_ilen.append(np.asarray(rag["ilen"].data))
        c_alen.append(np.diff(np.asarray(rag["allele"]._layout.str_offsets)))
    cp, ci, ca = (np.concatenate(x) for x in (c_pos, c_ilen, c_alen))
    if pos is None:  # atoms = distinct (pos, ilen, alen) among the calls
        atoms = np.unique(np.stack([cp, ci, ca]), axis=1)
        pos, ilen, alen = atoms[0], atoms[1], atoms[2]
        an_all = np.full(pos.shape[0], H)
    up, n_atoms = np.unique(pos, return_counts=True)
    single = np.isin(pos, up[n_atoms == 1])
    snp = single & (ilen == 0) & (alen == 1) & (an_all > 0)
    sp = pos[snp]
    ac = np.bincount(np.searchsorted(sp, cp[np.isin(cp, sp)]), minlength=sp.shape[0])
    af = ac / an_all[snp]
    q = sp[np.minimum(af, 1 - af) >= maf]
    n = max(1, round(frac * q.shape[0])) if q.shape[0] else 0
    if max_markers:
        n = min(n, max_markers)
    sel = np.sort(np.random.default_rng(seed).choice(q, n, replace=False))
    return sel.astype(np.int64), {
        "n_atoms": int(pos.shape[0]),
        "n_biallelic_snps": int(sp.shape[0]),
        "n_qualifying": int(q.shape[0]),
        "n_markers": int(n),
        "maf": maf,
        "marker_frac": frac,
        "span": [int(sel[0]), int(sel[-1]) + 1] if n else None,
        "mean_spacing_bp": float(np.diff(sel).mean()) if n > 1 else None,
        "select_s": time.perf_counter() - t0,
    }


def _span_of(sv3, contig: str) -> tuple[int, int]:
    from scripts.bench_svar3.read_bench import contig_span

    return contig_span(sv3.path, sv3._resolve_contig(contig))


def groups_of(n_sites: int, block: int, per_call: int) -> list[tuple[int, int]]:
    """`[lo, hi)` marker-index ranges, one per store call: blocks of `block`
    sites, each split into calls of at most `per_call` sites."""
    out = []
    for b0 in range(0, n_sites, block):
        b1 = min(n_sites, b0 + block)
        out.extend((lo, min(b1, lo + per_call)) for lo in range(b0, b1, per_call))
    return out


# ------------------------------------------------------------------ forms


@dataclass
class Sel:
    """A haplotype selection. `haps` is `None` for every haplotype."""

    haps: np.ndarray | None
    n: int
    samples: np.ndarray  # covering sample indices, sorted
    local: np.ndarray  # row of each hap within the covering samples' haps


def make_sel(haps: np.ndarray | None, S: int, P: int) -> Sel:
    if haps is None:
        return Sel(None, S * P, np.arange(S), np.arange(S * P))
    haps = np.asarray(haps, np.int64)
    smp = np.unique(haps // P)
    local = np.searchsorted(smp, haps // P) * P + haps % P
    return Sel(haps, haps.shape[0], smp, local)


@dataclass
class Bench:
    a: argparse.Namespace
    contig: str
    sv3: object
    sv2: object | None
    pg: object | None
    names: list[str]
    sites: np.ndarray
    block: int
    recorded: bool
    pg_keep: dict[tuple[int, int], np.ndarray]
    alleles: bytes | None = None


class Timer:
    def __init__(self) -> None:
        self.store = 0.0
        self.scatter = 0.0
        self._t = time.perf_counter()

    def lap(self, attr: str) -> None:
        t = time.perf_counter()
        setattr(self, attr, getattr(self, attr) + t - self._t)
        self._t = t


def _put(out: np.ndarray, site_major: bool, si, hi, code: int) -> None:
    if site_major:
        out[si, hi] = code
    else:
        out[hi, si] = code


def _put_block(out: np.ndarray, site_major: bool, lo: int, hi: int, blk) -> None:
    """`blk` is `(sites, haps)`."""
    if site_major:
        out[lo:hi] = blk
    else:
        out[:, lo:hi] = blk.T


def _scatter_pos(out, site_major, gs, lo, pos, row, code) -> None:
    """Calls at a marker position of `gs` (sites `lo + i`) into the slab."""
    if pos.shape[0] == 0:
        return
    i = np.searchsorted(gs, pos)
    np.minimum(i, gs.shape[0] - 1, out=i)
    k = gs[i] == pos
    _put(out, site_major, lo + i[k], row[k], code)


def _rows_of(off: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(off.shape[0] - 1), np.diff(off))


def run_svar3(b: Bench, sel: Sel, site_major: bool, points: bool):
    sv3, sites = b.sv3, b.sites
    shape = (sites.shape[0], sel.n) if site_major else (sel.n, sites.shape[0])
    out = np.zeros(shape, np.uint8)
    kw = {"missing": b.recorded, "regions_overlap": "pos"}
    if sel.haps is not None:
        kw["haplotypes"] = sel.haps
    t = Timer()
    for lo, hi in groups_of(sites.shape[0], b.block, _per_call(b, sel.n)):
        gs = sites[lo:hi]
        if points:
            regs = np.stack([gs, gs + 1], 1).tolist()
        else:
            regs = [(int(gs[0]), int(gs[-1]) + 1)]
        r = sv3.decode(b.contig, regs, **kw)
        calls, miss = r if b.recorded else (r, None)
        t.lap("store")
        off = np.asarray(calls["pos"].offsets)
        moff = None if miss is None else np.asarray(miss["pos"].offsets)
        if points:
            blk = (np.diff(off) > 0).astype(np.uint8).reshape(hi - lo, sel.n)
            if moff is not None:
                blk[(np.diff(moff) > 0).reshape(hi - lo, sel.n)] = MISSING
            _put_block(out, site_major, lo, hi, blk)
        else:
            cpos = np.asarray(calls["pos"].data)
            _scatter_pos(out, site_major, gs, lo, cpos, _rows_of(off), ALT)
            if miss is not None:
                mpos = np.asarray(miss["pos"].data)
                _scatter_pos(out, site_major, gs, lo, mpos, _rows_of(moff), MISSING)
        t.lap("scatter")
    return out, t


def run_svar2(b: Bench, sel: Sel, site_major: bool, points: bool):
    sv2, sites = b.sv2, b.sites
    shape = (sites.shape[0], sel.n) if site_major else (sel.n, sites.shape[0])
    out = np.zeros(shape, np.uint8)
    names = [b.names[i] for i in sel.samples]
    n_cov = len(names) * b.sv3.ploidy  # haps per region in the gather
    t = Timer()
    for lo, hi in groups_of(sites.shape[0], b.block, _per_call(b, sel.n)):
        gs = sites[lo:hi]
        if points:
            R = hi - lo
            g = sv2._gather_ranges(
                b.contig, sv2._find_ranges(b.contig, gs, gs + 1, names)
            )
            t.lap("store")
            rows = (np.arange(R)[:, None] * n_cov + sel.local).ravel()
            pos, _, row, _ = svar2_pos_rows(
                g, rows, np.repeat(np.arange(R), sel.n), False
            )
            r_of, h_of = np.divmod(row, sel.n)
            k = pos == gs[r_of]
            _put(out, site_major, lo + r_of[k], h_of[k], ALT)
        else:
            g = sv2._gather_ranges(
                b.contig,
                sv2._find_ranges(b.contig, [int(gs[0])], [int(gs[-1]) + 1], names),
            )
            t.lap("store")
            pos, _, row, _ = svar2_pos_rows(
                g, sel.local, np.zeros(sel.n, np.int64), False
            )
            _scatter_pos(out, site_major, gs, lo, pos, row, ALT)
        t.lap("scatter")
    return out, t


def run_pgen(b: Bench, sel: Sel, site_major: bool):
    pg, sites = b.pg, b.sites
    shape = (sites.shape[0], sel.n) if site_major else (sel.n, sites.shape[0])
    out = np.empty(shape, np.uint8)
    t = Timer()
    pg.set_samples(None if sel.haps is None else [b.names[i] for i in sel.samples])
    P = b.sv3.ploidy
    for lo, hi in groups_of(sites.shape[0], b.block, _per_call(b, sel.n)):
        gs = sites[lo:hi]
        g, _ = pg.read_ranges(b.contig, gs, gs + 1)
        t.lap("store")
        g = np.asarray(g)
        g = g.reshape(g.shape[0] * P, g.shape[2])[:, b.pg_keep[(lo, hi)]]
        if sel.haps is not None:
            g = g[sel.local]
        blk = g.astype(np.uint8)  # -1 -> 255
        blk[g < 0] = MISSING
        _put_block(out, site_major, lo, hi, blk.T)
        t.lap("scatter")
    return out, t


def run_dense(b: Bench, sel: Sel, site_major: bool):
    t = Timer()
    out = b.sv3.dense_slab(
        b.contig,
        b.sites,
        alleles=b.alleles,
        haplotypes=sel.haps,
        layout="site" if site_major else "hap",
    )
    t.lap("store")
    return out, t


def marker_alleles(sv3, contig: str, sites: np.ndarray) -> bytes:
    """The ALT base of each marker (each a single-atom biallelic SNP)."""
    cr = sv3.call_rate(contig, [_WHOLE], regions_overlap="pos")
    pos = cr["pos"].to_numpy().astype(np.int64)
    k = np.isin(pos, sites)
    if not np.array_equal(pos[k], sites):
        raise ValueError("markers do not map 1:1 to call_rate rows")
    al = cr["allele"].gather(np.flatnonzero(k)).to_list()
    if any(len(a) != 1 for a in al):
        raise ValueError("a marker's ALT is not one base")
    return b"".join(al)


def _vm(field: str) -> int:
    """`/proc/self/status` field `field` in bytes."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) * 1024
    raise KeyError(field)


def _reset_hwm() -> int:
    """Reset the peak RSS to the current RSS; return the current RSS."""
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    return _vm("VmRSS")


def tracemalloc_peak(fn: Callable[[], object]) -> float:
    """`tracemalloc` peak (MiB) of one call of `fn`."""
    import gc
    import tracemalloc

    gc.collect()
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()


def _per_call(b: Bench, n_haps: int) -> int:
    """Markers per store call: at most `cell_cap` markers x haps."""
    return max(1, min(b.block, b.a.cell_cap // max(n_haps, 1)))


def form_fns(b: Bench) -> dict[str, Callable]:
    fns: dict[str, Callable] = {
        "svar3_points": lambda s, m: run_svar3(b, s, m, True),
        "svar3_span": lambda s, m: run_svar3(b, s, m, False),
    }
    if b.sv2 is not None:
        fns["svar2_points"] = lambda s, m: run_svar2(b, s, m, True)
        fns["svar2_span"] = lambda s, m: run_svar2(b, s, m, False)
    if b.pg is not None:
        fns["pgen"] = lambda s, m: run_pgen(b, s, m)
    if b.recorded:
        fns["dense_slab"] = lambda s, m: run_dense(b, s, m)
    return {k: v for k, v in fns.items() if k in b.a.forms}


def pgen_keep(b: Bench, pg) -> dict[tuple[int, int], np.ndarray]:
    """Per store call: the `read_ranges` columns that are the markers. Every
    marker must map to exactly one column (else the PGEN is not the store's
    corpus)."""
    keep = {}
    groups = set()
    H = b.sv3.n_samples * b.sv3.ploidy
    for n in {H, *(min(c, H) for c in b.a.chunk_haps)}:
        groups.update(groups_of(b.sites.shape[0], b.block, _per_call(b, n)))
    for lo, hi in sorted(groups):
        gs = b.sites[lo:hi]
        rec = pg.var_records(b.contig, gs, gs + 1)
        rng = rec["range"].to_numpy().astype(np.int64)
        pos0 = rec["POS"].to_numpy().astype(np.int64) - 1
        ok = (pos0 == gs[rng]) & (rec["REF"].str.len_bytes() == 1).to_numpy()
        ok &= (rec["ALT"].list.len() == 1).to_numpy()
        if np.bincount(rng[ok], minlength=hi - lo).tolist() != [1] * (hi - lo):
            raise ValueError(f"PGEN: markers {lo}:{hi} do not map 1:1 to variants")
        keep[(lo, hi)] = ok
    return keep


# ------------------------------------------------------------ equivalence


def check(ref: np.ndarray, name: str, got: np.ndarray, where: str) -> dict:
    """Compare `got` against the SVAR3 slab `ref` under `name`'s contract."""
    if got.shape != ref.shape:
        raise EquivalenceError(f"{where} {name}: shape {got.shape} != {ref.shape}")
    rm = ref == MISSING
    if name == "dense_slab":
        ok = np.where(
            (got == REF) | (got == ALT),
            got == ref,
            np.where(
                ref == ALT,
                (got == UNKNOWN) | (got == GAP),
                np.where(rm, got != REF, (got == MISSING) | (got == GAP)),
            ),
        )
        bad = int((~ok).sum())
        out = {
            "mismatch_cells": bad,
            **{
                f"{c}_cells": int((got == v).sum())
                for c, v in (("missing", MISSING), ("unknown", UNKNOWN), ("gap", GAP))
            },
            "extra_missing_cells": int(((got == MISSING) & ~rm).sum()),
        }
    elif name.startswith("svar3"):
        bad = int((got != ref).sum())
        out = {"mismatch_cells": bad}
    elif name.startswith("svar2"):
        bad = int((got[~rm] != ref[~rm]).sum()) + int((got[rm] != REF).sum())
        out = {"mismatch_cells": bad, "svar3_missing_cells": int(rm.sum())}
    else:
        gm = got == MISSING
        both = ~rm & ~gm
        bad = int((got[both] != ref[both]).sum())
        out = {
            "mismatch_cells": bad,
            "missing_only_svar3": int((rm & ~gm).sum()),
            "missing_only_pgen": int((gm & ~rm).sum()),
        }
    if bad:
        raise EquivalenceError(f"{where} {name}: {bad} cells differ from svar3_points")
    return out


# ------------------------------------------------------------------ shapes


def chunk_haps(kind: str, n: int, H: int, rng: np.random.Generator) -> np.ndarray:
    n = min(n, H)
    if kind == "contiguous":
        s = int(rng.integers(0, H - n + 1))
        return np.arange(s, s + n)
    return np.sort(rng.choice(H, n, replace=False))


def run_shape(b: Bench, name: str, draw: Callable[[int], np.ndarray | None],
              site_major: bool) -> dict:  # fmt: skip
    S, P = b.sv3.n_samples, b.sv3.ploidy
    fns = form_fns(b)
    stores = {
        "svar3": b.a.svar3,
        "dense": b.a.svar3,
        "svar2": b.a.svar2,
        "pgen": b.a.pgen and Path(b.a.pgen).parent,
    }
    sel0 = make_sel(draw(0), S, P)
    cold = {}
    for k, fn in fns.items():
        root = Path(stores[k.split("_")[0]])
        if b.a.no_cold:
            fn(sel0, site_major)
            continue
        cold[k] = cold_run(lambda fn=fn: fn(sel0, site_major), root)
    tm = {}
    if not b.a.no_tracemalloc:
        for k, fn in fns.items():
            tm[k] = tracemalloc_peak(lambda fn=fn: fn(sel0, site_major))
    rss: dict[str, list[float]] = {k: [] for k in fns}
    times: dict[str, dict[str, list[float]]] = {
        k: {"total": [], "store": [], "scatter": []} for k in fns
    }
    eq: dict[str, dict] = {}
    names = list(fns)
    n_cells = 0
    for r in range(b.a.rounds):
        sel = make_sel(draw(r), S, P)
        n_cells = sel.n * b.sites.shape[0]
        slabs = {}
        for k in names if r % 2 == 0 else names[::-1]:
            base = _reset_hwm()
            t0 = time.perf_counter()
            slab, t = fns[k](sel, site_major)
            times[k]["total"].append(time.perf_counter() - t0)
            rss[k].append((_vm("VmHWM") - base) / 2**20)
            times[k]["store"].append(t.store)
            times[k]["scatter"].append(t.scatter)
            slabs[k] = slab
        ref = slabs.get("svar3_points", slabs.get("svar3_span"))
        for k, s in slabs.items():
            if ref is None:
                break
            e = check(ref, k, s, f"{name} round {r}")
            for kk, v in e.items():
                eq.setdefault(k, {}).setdefault(kk, 0)
                eq[k][kk] += v
        if r == 0 and ref is not None:
            eq["missing_cells_round0"] = int((ref == MISSING).sum())
            eq["alt_cells_round0"] = int((ref == ALT).sum())
        del slabs, ref
    layout = "site-major (n_sites, H)" if site_major else "hap-major (H, n_sites)"
    res: dict = {"haps": sel0.n, "n_cells": n_cells, "layout": layout}
    for k, tt in times.items():
        tot = med(tt["total"])
        res[k] = {
            "median_s": tot,
            "store_median_s": med(tt["store"]),
            "scatter_median_s": med(tt["scatter"]),
            "scatter_share": med(tt["scatter"]) / tot,
            "cells_per_s": n_cells / tot,
            "rounds_s": tt["total"],
            "peak_rss_mb": max(rss[k]),
            "tracemalloc_peak_mb": tm.get(k),
        }
    v3 = {k: res[k]["median_s"] for k in fns if k.startswith("svar3")}
    v2 = {k: res[k]["median_s"] for k in fns if k.startswith("svar2")}
    if v3:
        best3 = min(v3, key=v3.__getitem__)
        res["svar3_best"] = best3
        if v2:
            best2 = min(v2, key=v2.__getitem__)
            res["svar2_best"] = best2
            res["speedup_vs_svar2"] = v2[best2] / v3[best3]
        if "pgen" in fns:
            res["speedup_vs_pgen"] = res["pgen"]["median_s"] / v3[best3]
        if "dense_slab" in fns:
            d = res["dense_slab"]["median_s"]
            res["dense_speedup_vs_svar3_best"] = v3[best3] / d
            if "pgen" in fns:
                res["dense_speedup_vs_pgen"] = res["pgen"]["median_s"] / d
    res["cold"] = cold
    res["equivalence"] = eq
    return res


# -------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--svar3", type=Path, required=True)
    p.add_argument("--svar2", type=Path, default=None)
    p.add_argument("--pgen", type=Path, default=None, help="PGEN of the same corpus")
    p.add_argument("--contig", default=None)
    p.add_argument("--maf", type=float, default=0.05)
    p.add_argument("--marker-frac", type=float, default=0.1)
    p.add_argument("--max-markers", type=int, default=None)
    p.add_argument("--site-block", type=int, default=4096)
    p.add_argument("--cell-cap", type=int, default=1 << 23,
                   help="max markers x haps per store call")  # fmt: skip
    p.add_argument("--chunk-haps", type=int, nargs="*", default=[50, 1024])
    p.add_argument("--chunk-kinds", nargs="*", default=["contiguous", "random"])
    p.add_argument("--no-panel", action="store_true")
    p.add_argument("--forms", nargs="+", default=list(FORMS), choices=FORMS)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-cold", action="store_true")
    p.add_argument("--no-tracemalloc", action="store_true")
    p.add_argument("--cpus", type=int, default=None)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    cpus = _pin(a.cpus)
    from genoray import PGEN, SparseVar2, SparseVar3

    t_setup = time.perf_counter()
    sv3 = SparseVar3(a.svar3)
    names = list(sv3.available_samples)
    sv2 = SparseVar2(a.svar2) if a.svar2 else None
    if sv2 is not None and list(sv2.available_samples) != names:
        raise ValueError("SVAR2 and SVAR3 stores must hold the same samples in order")
    pg = PGEN(a.pgen) if a.pgen else None
    if pg is not None and list(pg.available_samples) != names:
        raise ValueError("PGEN and SVAR3 must hold the same samples in order")
    contig = a.contig or sv3.contigs[0]
    sites, msel = select_markers(
        sv3, contig, a.maf, a.marker_frac, a.max_markers, a.seed
    )
    if sites.shape[0] == 0:
        raise ValueError("no marker qualifies")
    b = Bench(
        a=a, contig=contig, sv3=sv3, sv2=sv2, pg=pg, names=names, sites=sites,
        block=a.site_block, recorded=sv3.missingness == "recorded", pg_keep={},
    )  # fmt: skip
    if pg is not None:
        b.pg_keep = pgen_keep(b, pg)
    if b.recorded and "dense_slab" in a.forms:
        b.alleles = marker_alleles(sv3, contig, sites)
    S, P = sv3.n_samples, sv3.ploidy
    H = S * P
    setup_s = time.perf_counter() - t_setup

    res: dict = {}
    if not a.no_panel:
        res["panel"] = run_shape(b, "panel", lambda r: None, site_major=True)
    for n in a.chunk_haps:
        for kind in a.chunk_kinds:

            def draw(r, n=n, kind=kind):
                return chunk_haps(kind, n, H, np.random.default_rng(a.seed + 1000 + r))

            res[f"chunk{n}_{kind}"] = run_shape(b, f"chunk{n}_{kind}", draw, False)
    out = {
        "scenario": "lai-ingest",
        "config": {
            "svar3": str(a.svar3),
            "svar2": str(a.svar2) if a.svar2 else None,
            "pgen": str(a.pgen) if a.pgen else None,
            "contig": contig,
            "n_samples": S,
            "ploidy": P,
            "missingness": sv3.missingness,
            "tile_size": sv3.tile_size,
            "block_size": sv3.block_size,
            "site_block": a.site_block,
            "cell_cap": a.cell_cap,
            "cpus": len(cpus),
            "rounds": a.rounds,
            "seed": a.seed,
            "setup_s": setup_s,
        },
        "markers": msel,
        "results": res,
    }
    text = json.dumps(out, indent=1, default=float)
    print(text, flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
