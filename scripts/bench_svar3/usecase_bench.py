"""SVAR3 vs SVAR2 use-case read benchmarks: GVL haplotypes/variants, LAI scan,
hap-major stream, equal-work cross product.

The consumers this models are haplotype-major, not random single pairs:

- `gvl-haps`: GenVarLoader (GVL) haplotype batches. A batch is `--batch`
  random `(region, sample)` rows (GVL's `Dataset[idx]` shape, `idx` drawn
  from `regions x samples`), each row giving `ploidy` haplotypes. Per batch:
  decode calls (pos, ilen, ALT bytes), compute per-hap length deltas, then
  rebuild the haplotype bytes against a synthetic reference (`reconstruct`, a
  vectorized numpy stand-in for GVL `reconstruct::reconstruct_haplotype_core`:
  no jitter shift, no padding, overlapping calls skipped by a running max of
  ref ends). The three stages are timed separately. SVAR3's lengths come from
  the store (`_region_ilen_pairs`, no allele decode); SVAR2 has no such query,
  so its lengths are `hap_diffs` (numpy, mirroring GVL
  `svar2::hap_diffs_svar2`) over its decoded calls, which is also timed on
  SVAR3's calls (`lengths_numpy_s`) as the A/B. Reconstruction is
  store-independent numpy run on each store's own decoded calls.
- `gvl-vars`: the same batches returning the variants only (pos, ilen, ALT
  bytes and, with `--fields`, FORMAT values), mirroring GVL
  `decode_variants_from_svar2_readbound`. Without `--fields` it also runs
  `ids_ab`: SVAR3 `_decode_pairs` (allele copies) against
  `_decode_pairs_ids` (contig-stable site ids, plain and with the batch's
  site subset), interleaved, with per-batch output bytes.
- `lai`: a whole-contig scan in windows of `--window-variants` sites (default
  cuevo's reader-campaign chunk, `max(64, 2**30 // (2 * n_samples))`), over all
  haps and random sample subsets, reduced per site to an ALT-call count and a
  no-call count (cuevo `readers.py`'s reduction). SVAR3 uses
  `decode(missing=True, regions_overlap="pos")` (each site in exactly one
  window) and times `call_rate(regions_overlap="pos")` separately; the
  `"variant"` forms run interleaved as the A/B. SVAR2 stores no missingness,
  so it is timed on calls only.
- `hap-stream`: one hap (`decode(haplotypes=...)`) and small sample subsets,
  every tile in contig order,
  one call per tile, plus one batched call over all tiles and SVAR3's
  `ilen_prefix` over all tiles.
- `cross`: the equal-work cross product (`--batch` regions x `--batch`
  samples): SVAR3 `decode` against SVAR2 `_find_ranges` + `_gather_ranges`.

SVAR2's baseline is the best of the forms genoray's Python surface offers:
`gather` (`_find_ranges` + `_gather_ranges` with the needed samples, then the
key decode done here in numpy, `svar2_calls`; the gather-only time is also
reported, because GVL decodes keys in Rust), `pairs` (one find+gather per
row) and `decode` (SVAR2's `decode`, which has no sample selection and so
reads the full cohort). For each scenario the SVAR2 headline is its fastest
form, and the speedup divides that by SVAR3's time.

Timing: CPUs pinned with `--cpus`, `--rounds` rounds with the store order
alternating each round (interleaved A/B), medians reported. Cold: every store
file is evicted (`fadvise` per file; `drop_caches` is never used), the unit of
work runs once with default mmap advice (readahead on, as a consumer would
run), and the `/proc/self/io` `read_bytes` and `mincore` page deltas over the
store's files are recorded along with the cold wall time.

Equivalence is checked outside every timed region: decoded calls per hap
(sorted `(pos, ilen, allele)` multisets, plus FORMAT values), per-site counts
for `lai`, per-cell counts for `cross`, `ilen_prefix` against the cumulative
decoded ilen for `hap-stream`, and haplotype bytes for `gvl-haps`. A call
mismatch raises `EquivalenceError`.

Prints (and with `--out`, writes) one JSON object.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from genoray import _core

from scripts.bench_svar3.read_bench import (
    _pin,
    contig_span,
    evict,
    madvise_store_maps,
    read_bytes,
    resident_pages,
    store_files,
)

_MADV_NORMAL, _MADV_RANDOM = 0, 1
BASES = np.frombuffer(b"ACTG", np.uint8)


class EquivalenceError(AssertionError):
    """SVAR2 and SVAR3 disagree on a use-case output."""


# ---------------------------------------------------------------- flat calls


@dataclass
class Flat:
    """Calls of `n_rows` haplotype rows, row-major, position-sorted per row."""

    pos: np.ndarray  # i32 (n,)
    ilen: np.ndarray  # i32 (n,)
    allele: np.ndarray  # u8 ALT bytes
    str_off: np.ndarray  # i64 (n + 1,)
    row_off: np.ndarray  # i64 (n_rows + 1,)
    fields: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.pos.shape[0])

    @property
    def n_rows(self) -> int:
        return int(self.row_off.shape[0] - 1)


def ragged_arange(starts: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """Concatenation of `arange(s, s + l)` for each `(s, l)`."""
    lens = np.asarray(lens, np.int64)
    tot = int(lens.sum())
    if tot == 0:
        return np.zeros(0, np.int64)
    off = np.zeros(lens.shape[0], np.int64)
    np.cumsum(lens[:-1], out=off[1:])
    return np.repeat(np.asarray(starts, np.int64) - off, lens) + np.arange(tot)


def flat_from_ragged(rag, field_keys: tuple[str, ...] = ()) -> Flat:
    """A `Flat` over a SVAR3/SVAR2 record `Ragged` (rows = every leading cell)."""
    a = rag["allele"]._layout
    return Flat(
        pos=np.asarray(rag["pos"].data),
        ilen=np.asarray(rag["ilen"].data),
        allele=np.asarray(a.data).view(np.uint8),
        str_off=np.asarray(a.str_offsets, np.int64),
        row_off=np.asarray(rag["pos"].offsets, np.int64),
        fields={k: np.asarray(rag[k].data) for k in field_keys},
    )


def take_rows(f: Flat, rows: np.ndarray) -> Flat:
    """The sub-`Flat` of `rows` (in that order)."""
    rows = np.asarray(rows, np.int64)
    lo, hi = f.row_off[rows], f.row_off[rows + 1]
    idx = ragged_arange(lo, hi - lo)
    lens = hi - lo
    row_off = np.zeros(rows.shape[0] + 1, np.int64)
    np.cumsum(lens, out=row_off[1:])
    blen = (f.str_off[1:] - f.str_off[:-1])[idx]
    str_off = np.zeros(idx.shape[0] + 1, np.int64)
    np.cumsum(blen, out=str_off[1:])
    return Flat(
        pos=f.pos[idx],
        ilen=f.ilen[idx],
        allele=f.allele[ragged_arange(f.str_off[idx], blen)],
        str_off=str_off,
        row_off=row_off,
        fields={k: v[idx] for k, v in f.fields.items()},
    )


def decode_keys(
    key: np.ndarray, lut_bytes: np.ndarray, lut_off: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SVAR2 32-bit keys to `(ilen, allele bytes, str_off)` (svar2-codec rules:
    bit 0 set = long-allele LUT row `key >> 1`; else sign bit = pure deletion,
    `ilen = key >> 1`, no ALT bytes; else inline, `ilen = key >> 27`, ALT =
    `ilen + 1` 2-bit bases MSB-first from bit 25, `ACTG`)."""
    k = np.asarray(key).view(np.uint32)
    ks = k.view(np.int32)
    lookup = (k & 1) == 1
    pdel = ~lookup & (ks < 0)
    inline = ~lookup & ~pdel
    row = (k >> 1).astype(np.int64)
    lut_off = np.asarray(lut_off, np.int64)
    alen = np.zeros(k.shape[0], np.int64)
    alen[inline] = (k[inline] >> 27).astype(np.int64) + 1
    rl = row[lookup]
    alen[lookup] = lut_off[rl + 1] - lut_off[rl]
    ilen = np.where(pdel, ks >> 1, alen - 1).astype(np.int32)
    str_off = np.zeros(k.shape[0] + 1, np.int64)
    np.cumsum(alen, out=str_off[1:])
    tot = int(str_off[-1])
    owner = np.repeat(np.arange(k.shape[0]), alen)
    j = np.arange(tot) - str_off[owner]
    out = np.empty(tot, np.uint8)
    is_inl = inline[owner]
    oi, ji = owner[is_inl], j[is_inl]
    out[is_inl] = BASES[(k[oi] >> (25 - 2 * ji).astype(np.uint32)) & 3]
    ol = ~is_inl
    out[ol] = np.asarray(lut_bytes)[lut_off[row[owner[ol]]] + j[ol]]
    return ilen, out, str_off


def svar2_pos_rows(
    g: dict, rows: np.ndarray, regions_of_rows: np.ndarray, keys: bool = True
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, int]:
    """`(pos, key, row, n_sparse)` of every call of hap `rows` of a
    `_gather_ranges` dict, unordered: the sparse `vk_off` spans (the first
    `n_sparse` calls) then the dense positions whose `dense_present` bit is
    set. `row` indexes into `rows`. `key` is `None` unless `keys`."""
    rows = np.asarray(rows, np.int64)
    n = rows.shape[0]
    vk_off = np.asarray(g["vk_off"], np.int64)
    s_lo, s_hi = vk_off[rows], vk_off[rows + 1]
    s_idx = ragged_arange(s_lo, s_hi - s_lo)
    s_row = np.repeat(np.arange(n), s_hi - s_lo)
    dr = np.asarray(g["dense_range"], np.int64)[regions_of_rows]
    width = dr[:, 1] - dr[:, 0]
    dpo = np.asarray(g["dense_present_off"], np.int64)[rows]
    dp = np.asarray(g["dense_present"])
    w0 = int(width[0]) if n else 0
    if n and (width == w0).all() and (dpo == dpo[0] + w0 * np.arange(n)).all():
        # equal widths, rows back to back: unpack the bit block once (each
        # row's columns start at its own region's dense_range)
        b0 = int(dpo[0])
        lo8, hi8 = b0 >> 3, (b0 + n * w0 + 7) >> 3
        bits = np.unpackbits(dp[lo8:hi8], bitorder="little")
        bits = bits[b0 - 8 * lo8 : b0 - 8 * lo8 + n * w0].reshape(n, w0)
        d_row, col = np.nonzero(bits)
        d_col = dr[d_row, 0] + col
    else:
        bit = ragged_arange(dpo, width)
        on = ((dp[bit >> 3] >> (bit & 7).astype(np.uint8)) & 1).astype(bool)
        d_col = ragged_arange(dr[:, 0], width)[on]
        d_row = np.repeat(np.arange(n), width)[on]
    pos = np.concatenate(
        [np.asarray(g["vk_pos"])[s_idx], np.asarray(g["dense_pos"])[d_col]]
    )
    key = (
        np.concatenate(
            [np.asarray(g["vk_key"])[s_idx], np.asarray(g["dense_key"])[d_col]]
        )
        if keys
        else None
    )
    row = np.concatenate([s_row, d_row])
    return pos, key, row, int(s_idx.shape[0])


def svar2_rows(
    g: dict, rows: np.ndarray, regions_of_rows: np.ndarray, sort: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(pos, key, row_off)` of hap rows of a `_gather_ranges` dict: the sparse
    `vk_off` span plus the dense positions whose `dense_present` bit is set.
    With `sort`, merged and position-sorted per row (sparse first on ties, as
    GVL `merge_hap`); without, sparse then dense per row, unordered."""
    n = np.asarray(rows).shape[0]
    pos, key, row, n_sparse = svar2_pos_rows(g, rows, regions_of_rows)
    assert key is not None
    row_off = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(row, minlength=n), out=row_off[1:])
    if not sort:
        return pos, key, row_off
    src = np.ones(pos.shape[0], np.int8)
    src[:n_sparse] = 0
    o = np.lexsort((src, pos, row))
    return pos[o], key[o], row_off


def svar2_calls(g: dict, rows: np.ndarray, regions_of_rows: np.ndarray) -> Flat:
    """`svar2_rows` with the keys decoded (what GVL does in Rust)."""
    pos, key, row_off = svar2_rows(g, rows, regions_of_rows)
    ilen, allele, str_off = decode_keys(key, g["lut_bytes"], g["lut_off"])
    return Flat(pos=pos, ilen=ilen, allele=allele, str_off=str_off, row_off=row_off)


def canon(f: Flat) -> list[list[tuple]]:
    """Per row: sorted `(pos, ilen, allele, *fields)` tuples (equivalence)."""
    keys = sorted(f.fields)
    out = []
    for r in range(f.n_rows):
        lo, hi = int(f.row_off[r]), int(f.row_off[r + 1])
        out.append(
            sorted(
                (
                    int(f.pos[i]),
                    int(f.ilen[i]),
                    f.allele[f.str_off[i] : f.str_off[i + 1]].tobytes(),
                    *(f.fields[k][i].item() for k in keys),
                )
                for i in range(lo, hi)
            )
        )
    return out


def check_flat(a: Flat, b: Flat, where: str, max_rows: int | None = None) -> int:
    """Compare two `Flat`s row by row (first `max_rows`); returns calls compared."""
    if a.n_rows != b.n_rows:
        raise EquivalenceError(f"{where}: {a.n_rows} rows != {b.n_rows}")
    if max_rows is not None and max_rows < a.n_rows:
        rows = np.arange(max_rows)
        a, b = take_rows(a, rows), take_rows(b, rows)
    ca, cb = canon(a), canon(b)
    for r, (x, y) in enumerate(zip(ca, cb, strict=True)):
        if x != y:
            raise EquivalenceError(f"{where}: row {r}: {x[:4]} != {y[:4]}")
    return a.n


# ------------------------------------------------- GVL length + reconstruct


def _row_of(f: Flat) -> np.ndarray:
    return np.repeat(np.arange(f.n_rows), np.diff(f.row_off))


def _excl_cummax(v: np.ndarray, row: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Per element: max of the earlier elements of its row (-1 if none)."""
    big = np.int64(1) << 34
    acc = np.maximum.accumulate(np.maximum(v, -1) + 1 + row * big)
    prev = np.empty_like(acc)
    prev[1:] = acc[:-1]
    return np.where(first, -1, prev - row * big - 1)


def _applied(f: Flat, qs: np.ndarray, row: np.ndarray):
    """Per call: ref end, GVL's `ref_idx` before it (max ref end of the
    earlier applied calls of its row), and whether GVL applies it.

    GVL walks a hap's calls in order, skipping a call that starts inside the
    ref span already consumed. That is sequential; here it is two vectorized
    passes (exact unless three or more calls overlap in a chain)."""
    alen = np.diff(f.str_off)
    # atomized: a call replaces ref [pos, pos + 1 - min(ilen, 0)) (anchor
    # base included; a pure deletion's empty ALT keeps the anchor), as GVL
    end = f.pos.astype(np.int64) + 1 - np.minimum(f.ilen, 0)
    first = np.ones(f.n, bool)
    first[1:] = row[1:] != row[:-1]
    q = qs[row]
    pos = f.pos.astype(np.int64)
    keep = np.ones(f.n, bool)
    for _ in range(2):
        prev = _excl_cummax(np.where(keep, end, -1), row, first)
        keep = (end > q) & ~((pos >= q) & (pos < prev))
    return end, prev, keep, alen


def hap_diffs(f: Flat, qs: np.ndarray, qe: np.ndarray) -> np.ndarray:
    """Per row: applied, region-clipped ilen sum (GVL `hap_diffs_svar2`)."""
    if f.n == 0:
        return np.zeros(f.n_rows, np.int64)
    row = _row_of(f)
    end, _, keep, _ = _applied(f, qs, row)
    q0, q1 = qs[row], qe[row]
    v = f.ilen.astype(np.int64)
    v = v + np.where(f.ilen < 0, np.maximum(q0 - f.pos - 1, 0), 0)
    v = v + np.maximum(end - q1, 0)
    return np.bincount(row[keep], weights=v[keep], minlength=f.n_rows).astype(np.int64)


def reconstruct(
    f: Flat, qs: np.ndarray, qe: np.ndarray, ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Haplotype bytes per row: ref between applied calls, each applied call's
    ALT bytes, ref to the region end. Returns `(bytes, row_off)`."""
    n_rows = f.n_rows
    row = _row_of(f)
    if f.n:
        end, prev, applied, alen = _applied(f, qs, row)
        keep = applied & (f.pos >= qs[row])  # emits ref + ALT bytes
    else:
        end = prev = np.zeros(0, np.int64)
        applied = keep = np.zeros(0, bool)
        alen = np.zeros(0, np.int64)
    # tail start: max(qs, every applied call's ref end) per row
    tail = qs.astype(np.int64).copy()
    if f.n:
        np.maximum.at(tail, row[applied], end[applied])
    kr = row[keep]
    kpos = f.pos[keep].astype(np.int64)
    kstart = np.maximum(prev[keep], qs[kr])  # ref segment before the call
    nk = kr.shape[0]
    kcount = np.bincount(kr, minlength=n_rows)
    koff = np.zeros(n_rows + 1, np.int64)
    np.cumsum(kcount, out=koff[1:])
    g = np.arange(nk)
    n_pieces = 2 * nk + n_rows
    p_start = np.empty(n_pieces, np.int64)
    p_len = np.empty(n_pieces, np.int64)
    ri = 2 * g + kr  # ref piece index before call g (row r has r earlier tails)
    p_start[ri] = kstart
    p_len[ri] = np.maximum(kpos - kstart, 0)
    a0 = ref.shape[0]
    ka = alen[keep]
    # ALT bytes; a pure deletion (empty ALT) re-emits its anchor base
    p_start[ri + 1] = np.where(ka > 0, a0 + f.str_off[:-1][keep], kpos)
    p_len[ri + 1] = np.maximum(ka, 1)
    ti = 2 * koff[1:] + np.arange(n_rows)
    p_start[ti] = tail
    p_len[ti] = np.maximum(qe.astype(np.int64) - tail, 0)
    src = np.concatenate([ref, f.allele])
    out = src[ragged_arange(p_start, p_len)]
    plen_row = np.add.reduceat(p_len, np.r_[0, ti[:-1] + 1]) if n_rows else p_len
    row_off = np.zeros(n_rows + 1, np.int64)
    np.cumsum(plen_row, out=row_off[1:])
    return out, row_off


def hap_rows_equal(h3, o3, h2, o2) -> np.ndarray:
    """Per row: are the two haplotype byte rows identical?"""
    same = np.diff(o3) == np.diff(o2)
    for r in np.flatnonzero(same):
        same[r] = np.array_equal(h3[o3[r] : o3[r + 1]], h2[o2[r] : o2[r + 1]])
    return same


# ------------------------------------------------------------- measurement


def timed(fn: Callable[[], object]) -> tuple[float, object]:
    t0 = time.perf_counter()
    r = fn()
    return time.perf_counter() - t0, r


def cold_run(
    fn: Callable[[], object], store: Path, random_advice: bool = False
) -> dict:
    """Evict `store`, run `fn` once, return cold stats. Default mmap advice
    (readahead on) unless `random_advice` (`MADV_RANDOM`: no read-around)."""
    files = store_files(store)
    evict(files, "fadvise", [store])
    madvise_store_maps([store], _MADV_RANDOM if random_advice else _MADV_NORMAL)
    before = {p: resident_pages(p) for p in files}
    r0 = read_bytes()
    t, _ = timed(fn)
    r1 = read_bytes()
    root = Path(store).resolve()
    delta = {p: max(resident_pages(p) - before[p], 0) for p in files}
    top = sorted(
        ((v, str(p.relative_to(root))) for p, v in delta.items() if v), reverse=True
    )
    return {
        "seconds": t,
        "read_bytes": r1 - r0,
        "pages": sum(delta.values()),
        "top_files_pages": {k: v for v, k in top[:6]},
    }


def interleave(
    runs: dict[str, Callable[[], float]], rounds: int
) -> dict[str, list[float]]:
    """Run each named timing function once per round, order alternating."""
    names = list(runs)
    out: dict[str, list[float]] = {n: [] for n in names}
    for r in range(rounds):
        for n in names if r % 2 == 0 else names[::-1]:
            out[n].append(runs[n]())
    return out


def med(x: list[float]) -> float:
    return float(np.median(x)) if x else float("nan")


def summarize(times: dict[str, list[float]], sv3_key: str = "svar3") -> dict:
    """Medians, best SVAR2 form, speedup of SVAR3 over it (median of the
    per-round ratios too, since rounds are paired)."""
    out: dict = {k: {"median_s": med(v), "rounds_s": v} for k, v in times.items()}
    v2 = {k: v for k, v in times.items() if k.startswith("svar2")}
    if v2 and sv3_key in times:
        best = min(v2, key=lambda k: med(v2[k]))
        out["svar2_best"] = best
        out["speedup"] = med(v2[best]) / med(times[sv3_key])
        out["speedup_per_round_median"] = med(
            [b / a for a, b in zip(times[sv3_key], v2[best], strict=False)]
        )
    return out


# ------------------------------------------------------------------ setup


@dataclass
class Ctx:
    a: argparse.Namespace
    sv2: object
    sv3: object
    contig: str
    names2: list[str]
    span: tuple[int, int]
    rng: np.random.Generator


def make_batches(c: Ctx, L: int, n: int, batch: int):
    lo, hi = c.span
    out = []
    for _ in range(n):
        s = c.rng.integers(lo, max(lo + 1, hi - L + 1), size=batch, dtype=np.int64)
        out.append((s, s + L, c.rng.integers(0, c.sv3.n_samples, size=batch)))
    return out


def sv3_pairs(c: Ctx, sv3, b, keys=()) -> Flat:
    s, e, m = b
    return flat_from_ragged(sv3._decode_pairs(c.contig, s, e, m), keys)


def sv3_lengths(c: Ctx, b) -> np.ndarray:
    """Per (row, ploid), flat: the store's GVL-clipped length change."""
    s, e, m = b
    return c.sv3._region_ilen_pairs(c.contig, s, e, m).ravel().astype(np.int64)


def sv2_gather_cross(c: Ctx, b, decode: bool = True):
    """One find+gather over the batch's regions x samples; diagonal rows."""
    s, e, m = b
    n, P = len(s), c.sv3.ploidy
    g = c.sv2._gather_ranges(
        c.contig, c.sv2._find_ranges(c.contig, s, e, [c.names2[i] for i in m])
    )
    if not decode:
        return g
    rows = ((np.arange(n) * n + np.arange(n))[:, None] * P + np.arange(P)).ravel()
    return svar2_calls(g, rows, np.repeat(np.arange(n), P))


def sv2_gather_pairs(c: Ctx, b) -> Flat:
    """One find+gather per row (exact work, per-call overhead)."""
    s, e, m = b
    P = c.sv3.ploidy
    parts = []
    for i in range(len(s)):
        g = c.sv2._gather_ranges(
            c.contig,
            c.sv2._find_ranges(c.contig, [s[i]], [e[i]], [c.names2[m[i]]]),
        )
        parts.append(svar2_calls(g, np.arange(P), np.zeros(P, np.int64)))
    return concat_flats(parts)


def concat_flats(parts: list[Flat]) -> Flat:
    str_lens = [np.diff(p.str_off) for p in parts]
    row_lens = [np.diff(p.row_off) for p in parts]
    so = np.zeros(sum(len(x) for x in str_lens) + 1, np.int64)
    np.cumsum(np.concatenate(str_lens) if str_lens else [], out=so[1:])
    ro = np.zeros(sum(len(x) for x in row_lens) + 1, np.int64)
    np.cumsum(np.concatenate(row_lens) if row_lens else [], out=ro[1:])
    keys = parts[0].fields.keys() if parts else ()
    return Flat(
        pos=np.concatenate([p.pos for p in parts]),
        ilen=np.concatenate([p.ilen for p in parts]),
        allele=np.concatenate([p.allele for p in parts]),
        str_off=so,
        row_off=ro,
        fields={k: np.concatenate([p.fields[k] for p in parts]) for k in keys},
    )


def sv2_decode_diag(c: Ctx, sv2f, b, keys=()) -> Flat:
    """SVAR2 `decode` (full cohort) of the batch's regions; the wanted rows."""
    s, e, m = b
    S, P = c.sv3.n_samples, c.sv3.ploidy
    f = flat_from_ragged(sv2f.decode(c.contig, list(zip(s.tolist(), e.tolist()))), keys)
    rows = ((np.arange(len(s)) * S + m)[:, None] * P + np.arange(P)).ravel()
    return take_rows(f, rows)


# --------------------------------------------------------------- scenarios


def flat_bytes(f: Flat) -> int:
    """Output bytes of an allele-copy batch (pos, ilen, ALT bytes, offsets)."""
    return int(
        f.pos.nbytes
        + f.ilen.nbytes
        + f.allele.nbytes
        + f.str_off.nbytes
        + f.row_off.nbytes
    )


def ids_bytes(d: dict) -> int:
    return int(sum(v.nbytes for v in d.values()))


def gvl_ids_ab(c: Ctx, timed_b, f3: Flat) -> dict:
    """`_decode_pairs` (allele copies) against `_decode_pairs_ids` (site ids;
    plain and with the batch's site subset), interleaved per round. Checks,
    outside timing, that ids name the decoded calls' positions and that the
    subset round-trips."""
    sv3 = c.sv3
    table = sv3._site_table(c.contig)
    s, e, m = timed_b[0]
    d = sv3._decode_pairs_ids(c.contig, s, e, m, subset=True)
    if not np.array_equal(d["off"].astype(np.int64), f3.row_off):
        raise EquivalenceError("ids: cell offsets differ from _decode_pairs")
    if not np.array_equal(table["pos"][d["site"]].astype(np.int64), f3.pos):
        raise EquivalenceError("ids: site positions differ from _decode_pairs")
    if not np.array_equal(d["subset_site_id"][d["call_local"]], d["site"]):
        raise EquivalenceError("ids: subset/call_local round-trip")
    forms = {
        "alleles": lambda b: sv3._decode_pairs(c.contig, *b),
        "ids": lambda b: sv3._decode_pairs_ids(c.contig, *b),
        "ids_subset": lambda b: sv3._decode_pairs_ids(c.contig, *b, subset=True),
    }
    nbytes: dict[str, list[int]] = {k: [] for k in forms}

    def run(name):
        def go():
            tot = 0.0
            for b in timed_b:
                dt, r = timed(lambda b=b: forms[name](b))
                tot += dt
                nb = (
                    flat_bytes(flat_from_ragged(r))
                    if name == "alleles"
                    else ids_bytes(r)
                )
                nbytes[name].append(nb)
            return tot

        return go

    rounds = interleave({k: run(k) for k in forms}, c.a.rounds)
    out = {k: {"median_s": med(v), "rounds_s": v} for k, v in rounds.items()}
    for k in forms:
        out[k]["median_bytes_per_batch"] = med(nbytes[k])
    out["ids_speedup"] = out["alleles"]["median_s"] / out["ids"]["median_s"]
    out["ids_subset_speedup"] = (
        out["alleles"]["median_s"] / out["ids_subset"]["median_s"]
    )
    out["n_site_ids"] = int(table["site_id"].shape[0])
    return out


def scen_gvl(c: Ctx, haps: bool) -> dict:
    """GVL batches; `haps` adds lengths + reconstruction."""
    a = c.a
    keys = tuple(a.fields) if (a.fields and not haps) else ()
    sv3 = c.sv3 if not keys else c.sv3.with_fields(list(keys))
    sv2f = c.sv2 if not keys else c.sv2.with_fields(list(keys))
    P = c.sv3.ploidy
    ref = None
    if haps:
        ref = np.random.default_rng(a.seed).choice(
            BASES, c.span[1] + max(a.region_lens) + 1
        )
    res: dict = {}
    for L in a.region_lens:
        batches = make_batches(c, L, a.n_batches + 1, a.batch)
        warm, timed_b = batches[0], batches[1:]

        def qse(i):
            s, e, _ = timed_b[i]
            return np.repeat(s, P), np.repeat(e, P)

        forms: dict[str, Callable[[object], Flat]] = {
            "svar3": lambda b: sv3_pairs(c, sv3, b, keys)
        }
        forms["svar2_gather"] = lambda b: sv2_gather_cross(c, b)
        if not keys:
            forms["svar2_pairs"] = lambda b: sv2_gather_pairs(c, b)
        if keys or a.svar2_decode:
            forms["svar2_decode"] = lambda b: sv2_decode_diag(c, sv2f, b, keys)
        for fn in forms.values():
            fn(warm)
        # equivalence on the first timed batch (all rows), outside timing
        f3 = forms["svar3"](timed_b[0])
        checked = 0
        for k, fn in forms.items():
            if k != "svar3":
                f2 = fn(timed_b[0])
                # the gather form carries no FORMAT values: compare calls only
                f3k = (
                    f3
                    if f2.fields
                    else Flat(f3.pos, f3.ilen, f3.allele, f3.str_off, f3.row_off)
                )
                checked += check_flat(f3k, f2, f"{k} L={L}")
        hap_check = {}
        if haps:
            q0, q1 = qse(0)
            h3, o3 = reconstruct(f3, q0, q1, ref)
            l3 = sv3_lengths(c, timed_b[0])
            d3 = hap_diffs(f3, q0, q1)
            f2 = forms["svar2_gather"](timed_b[0])
            h2, o2 = reconstruct(f2, q0, q1, ref)
            d2 = hap_diffs(f2, q0, q1)
            same = hap_rows_equal(h3, o3, h2, o2)
            hap_check = {
                "haps_compared": int(f3.n_rows),
                "hap_bytes_equal": bool(same.all()),
                # calls already match as multisets; a differing hap can only
                # come from the order of same-position calls (GVL applies the
                # first and skips the rest)
                "haps_differing": int((~same).sum()),
                "length_vs_reconstruct_mismatch_rows": int(
                    np.count_nonzero((q1 - q0) + l3 != np.diff(o3))
                ),
                # the store's lengths against the numpy walk over the same
                # decoded calls (must be 0), and over SVAR2's calls (can
                # differ only where the haplotype bytes do)
                "region_ilen_vs_numpy_mismatch_rows": int(np.count_nonzero(l3 != d3)),
                "region_ilen_vs_svar2_numpy_mismatch_rows": int(
                    np.count_nonzero(l3 != d2)
                ),
            }

        stage: dict[str, dict[str, list[float]]] = {}

        def run(name):
            def go():
                tot = 0.0
                for i, b in enumerate(timed_b):
                    if name == "svar2_gather":
                        t0 = time.perf_counter()
                        g = sv2_gather_cross(c, b, decode=False)
                        t1 = time.perf_counter()
                        s_, e_, _ = b
                        n = len(s_)
                        rows = (
                            (np.arange(n) * (n + 1))[:, None] * P + np.arange(P)
                        ).ravel()
                        f = svar2_calls(g, rows, np.repeat(np.arange(n), P))
                        t2 = time.perf_counter()
                        stage.setdefault(name, {}).setdefault(
                            "gather_only_s", []
                        ).append(t1 - t0)
                        stage[name].setdefault("key_decode_s", []).append(t2 - t1)
                        stage[name].setdefault("decode_s", []).append(t2 - t0)
                        dt = t2 - t0
                    else:
                        dt, f = timed(lambda b=b: forms[name](b))
                    stage.setdefault(name, {}).setdefault("decode_s", []).append(dt)
                    tot += dt
                    if haps:
                        q0, q1 = qse(i)
                        st = stage.setdefault(name, {})
                        if name == "svar3":
                            t_l, _ = timed(lambda b=b: sv3_lengths(c, b))
                            # A/B: the numpy walk over the decoded calls
                            t_n, _ = timed(lambda: hap_diffs(f, q0, q1))
                            st.setdefault("lengths_numpy_s", []).append(t_n)
                        else:
                            t_l, _ = timed(lambda: hap_diffs(f, q0, q1))
                        t_r, _ = timed(lambda: reconstruct(f, q0, q1, ref))
                        st.setdefault("lengths_s", []).append(t_l)
                        st.setdefault("reconstruct_s", []).append(t_r)
                        tot += t_l + t_r
                return tot

            return go

        rounds = interleave({k: run(k) for k in forms}, a.rounds)
        out = summarize(rounds)
        out["batches_per_round"] = len(timed_b)
        out["rows_per_batch"] = a.batch
        out["calls_first_batch"] = f3.n
        out["equivalence"] = {"calls_compared": checked, **hap_check}
        for k, st in stage.items():
            out[k]["stage_median_per_batch_s"] = {s: med(v) for s, v in st.items()}
        if haps and "svar2_best" in out:
            d3 = med(stage["svar3"]["decode_s"])
            out["decode_only_speedup"] = med(stage[out["svar2_best"]]["decode_s"]) / d3
        if "svar2_gather" in rounds:
            go = med(stage["svar2_gather"]["gather_only_s"]) * len(timed_b)
            extra = 0.0
            if haps:
                extra = (
                    med(stage["svar2_gather"]["lengths_s"])
                    + med(stage["svar2_gather"]["reconstruct_s"])
                ) * len(timed_b)
            out["svar2_gather_without_key_decode_s"] = go + extra
            out["speedup_vs_gather_without_key_decode"] = (go + extra) / out["svar3"][
                "median_s"
            ]
        if not haps and not keys:
            out["ids_ab"] = gvl_ids_ab(c, timed_b, f3)
        # cold: one batch each, fresh cache
        cb = make_batches(c, L, 1, a.batch)[0]
        out["cold"] = {}
        for k in forms:
            if k == "svar2_pairs":
                continue
            st = c.a.svar3 if k == "svar3" else c.a.svar2
            out["cold"][k] = cold_run(lambda k=k: forms[k](cb), st)
            out["cold"][k + "_no_readahead"] = cold_run(
                lambda k=k: forms[k](cb), st, True
            )
        res[str(L)] = out
    return res


def site_positions(store: Path, contig: str) -> np.ndarray:
    pos = _core.PyContigReader3(str(store), contig).site_positions()
    return np.unique(pos).astype(np.int64)


def windows_by_sites(
    pos: np.ndarray, w: int, max_windows: int | None
) -> list[tuple[int, int]]:
    # contiguous, disjoint windows: each ends where the next starts, so sites
    # sharing a position at a boundary all fall in one window
    starts = pos[::w].astype(np.int64)
    ends = np.append(starts[1:], int(pos[-1]) + 1)
    out = [(int(s), int(e)) for s, e in zip(starts, ends) if e > s]
    return out[:max_windows] if max_windows else out


def count_by_pos(pos: np.ndarray, lo: int, hi: int) -> np.ndarray:
    p = pos.astype(np.int64)
    p = p[(p >= lo) & (p < hi)]
    return np.bincount(p - lo, minlength=hi - lo)


def scen_lai(c: Ctx) -> dict:
    a = c.a
    S, P = c.sv3.n_samples, c.sv3.ploidy
    rc = c.sv3._resolve_contig(c.contig)
    sites = site_positions(a.svar3, rc)
    W = a.window_variants or max(64, (1 << 30) // (2 * S))
    wins = windows_by_sites(sites, W, a.max_windows)
    recorded = c.sv3.missingness == "recorded"
    res: dict = {
        "window_variants": W,
        "n_windows": len(wins),
        "n_sites_contig": int(sites.shape[0]),
        "missingness": c.sv3.missingness,
    }
    for frac in a.fractions:
        n_s = max(1, round(frac * S))
        smp = (
            None
            if n_s >= S
            else np.sort(np.random.default_rng(a.seed).choice(S, n_s, replace=False))
        )
        names = c.names2 if smp is None else [c.names2[i] for i in smp]
        rows_all = None if smp is None else ((smp[:, None] * P) + np.arange(P)).ravel()

        def v3(win, smp=smp, ov="pos"):
            # "pos": each site in exactly one window, so count_by_pos keeps
            # every call; "variant" (the A/B) also returns deletions anchored
            # before the window, which count_by_pos drops
            sel = None if smp is None else smp.tolist()
            kw = {"samples": sel, "regions_overlap": ov}
            if not recorded:
                calls = c.sv3.decode(c.contig, [win], **kw)
                return count_by_pos(np.asarray(calls["pos"].data), *win), None
            calls, miss = c.sv3.decode(c.contig, [win], missing=True, **kw)
            return (
                count_by_pos(np.asarray(calls["pos"].data), *win),
                count_by_pos(np.asarray(miss["pos"].data), *win),
            )

        def v3_variant(win, smp=smp):
            return v3(win, smp, "variant")

        def v2_gather(win, names=names):
            g = c.sv2._gather_ranges(
                c.contig, c.sv2._find_ranges(c.contig, [win[0]], [win[1]], names)
            )
            n_rows = len(names) * P
            pos, _, _ = svar2_rows(
                g, np.arange(n_rows), np.zeros(n_rows, np.int64), sort=False
            )
            return count_by_pos(pos, *win), None

        def v2_decode(win, rows=rows_all):
            f = flat_from_ragged(c.sv2.decode(c.contig, [win]))
            if rows is not None:
                f = take_rows(f, rows)
            return count_by_pos(f.pos, *win), None

        forms = {"svar3": v3, "svar3_variant": v3_variant, "svar2_gather": v2_gather}
        if a.svar2_decode:
            forms["svar2_decode"] = v2_decode
        # equivalence: per-site ALT-call counts, first window; the pos and
        # variant forms also agree on the no-calls
        ref3 = v3(wins[0])
        for k, fn in forms.items():
            if k == "svar3":
                continue
            got = fn(wins[0])
            if not np.array_equal(ref3[0], got[0]):
                raise EquivalenceError(f"lai {k} frac={frac}: per-site counts differ")
            if k == "svar3_variant" and ref3[1] is not None:
                if not np.array_equal(ref3[1], got[1]):
                    raise EquivalenceError(f"lai {k} frac={frac}: no-calls differ")
        out_calls = {"n": 0, "missing": 0}

        def scan(fn, tag):
            def go():
                t0 = time.perf_counter()
                tot = miss = 0
                for w in wins:
                    cnt, m = fn(w)
                    tot += int(cnt.sum())
                    miss += 0 if m is None else int(m.sum())
                if tag == "svar3":
                    out_calls.update(n=tot, missing=miss)
                return time.perf_counter() - t0

            return go

        rounds = interleave({k: scan(fn, k) for k, fn in forms.items()}, a.rounds)
        out = summarize(rounds)
        out["haps"] = n_s * P
        out["calls_counted"] = out_calls["n"]
        out["nocalls_counted"] = out_calls["missing"]
        out["calls_per_s_svar3"] = out_calls["n"] / out["svar3"]["median_s"]
        out["pos_vs_variant_speedup"] = (
            out["svar3_variant"]["median_s"] / out["svar3"]["median_s"]
        )
        out["cold"] = {
            "svar3": cold_run(scan(v3, "x"), a.svar3),
            "svar2_gather": cold_run(scan(v2_gather, "x"), a.svar2),
        }
        res[f"frac_{frac}"] = out
    if not recorded:
        return res
    # call_rate: per-site rates for every window, no hap scan (SVAR3 only).
    # "pos" lists each site in exactly one window; "variant" (the A/B) also
    # lists a deletion anchored just before a window in that window
    t_cr = interleave(
        {
            ov: (lambda ov=ov: timed(
                lambda: c.sv3.call_rate(c.contig, wins, regions_overlap=ov)
            )[0])
            for ov in ("pos", "variant")
        },
        a.rounds,
    )  # fmt: skip
    cr = c.sv3.call_rate(c.contig, wins, regions_overlap="pos")
    crv = c.sv3.call_rate(c.contig, wins)
    ws = np.array([w[0] for w in wins], np.int64)
    we = np.array([w[1] for w in wins], np.int64)

    def inside(df):
        rg = df["region"].to_numpy().astype(np.int64)
        p = df["pos"].to_numpy().astype(np.int64)
        return (p >= ws[rg]) & (p < we[rg])

    res["call_rate"] = {
        "median_s": med(t_cr["pos"]),
        "variant_median_s": med(t_cr["variant"]),
        "rows": cr.height,
        "rows_outside_window": int((~inside(cr)).sum()),
        "variant_rows": crv.height,
        "variant_rows_anchored_before_window": int((~inside(crv)).sum()),
        "n_missing_total": int(cr["n_missing"].sum()),
        "variant_n_missing_total": int(crv["n_missing"].sum()),
    }
    full = res.get("frac_1.0")
    if full is not None:
        res["call_rate"]["matches_decode_nocalls"] = (
            res["call_rate"]["n_missing_total"] == full["nocalls_counted"]
        )
    return res


def scen_stream(c: Ctx) -> dict:
    a = c.a
    P, T = c.sv3.ploidy, c.sv3.tile_size
    lo, hi = c.span
    tiles = list(range(lo // T, (hi - 1) // T + 1))
    regs = [(t * T, (t + 1) * T) for t in tiles]
    rng = np.random.default_rng(a.seed)
    res: dict = {"n_tiles": len(tiles)}
    for ns in a.stream_samples:
        smp = (
            np.sort(rng.choice(c.sv3.n_samples, ns, replace=False))
            if ns
            else np.array([int(rng.integers(c.sv3.n_samples))])
        )
        haps = (
            [int(smp[0]) * P]
            if ns == 0
            else [int(s) * P + p for s in smp for p in range(P)]
        )
        names = [c.names2[i] for i in smp]
        # one hap: hap-level selection; else whole samples
        sel = {"haplotypes": haps} if ns == 0 else {"samples": smp.tolist()}
        n_rows = len(haps) if ns == 0 else len(names) * P
        rows2 = np.array([0]) if ns == 0 else np.arange(n_rows)

        def v3_tile():
            return [
                np.asarray(c.sv3.decode(c.contig, [r], **sel)["ilen"].data)
                for r in regs
            ]

        def v3_batched():
            return c.sv3.decode(c.contig, regs, **sel)

        def v2_tile():
            out = []
            for r in regs:
                g = c.sv2._gather_ranges(
                    c.contig, c.sv2._find_ranges(c.contig, [r[0]], [r[1]], names)
                )
                out.append(svar2_calls(g, rows2, np.zeros(len(rows2), np.int64)).ilen)
            return out

        def v2_batched():
            R = len(regs)
            g = c.sv2._gather_ranges(
                c.contig,
                c.sv2._find_ranges(
                    c.contig, [r[0] for r in regs], [r[1] for r in regs], names
                ),
            )
            rows = (np.arange(R)[:, None] * n_rows + rows2[None, :]).ravel()
            return svar2_calls(g, rows, np.repeat(np.arange(R), len(rows2)))

        # equivalence: per tile, per hap calls (first 8 tiles with data)
        checked = 0
        for r in regs[:8]:
            f3 = flat_from_ragged(c.sv3.decode(c.contig, [r], **sel))
            g = c.sv2._gather_ranges(
                c.contig, c.sv2._find_ranges(c.contig, [r[0]], [r[1]], names)
            )
            checked += check_flat(
                f3, svar2_calls(g, rows2, np.zeros(len(rows2), np.int64)), "stream"
            )
        forms = {
            "svar3": v3_tile,
            "svar3_one_call": v3_batched,
            "svar2_gather": v2_tile,
            "svar2_gather_one_call": v2_batched,
        }
        rounds = interleave(
            {k: (lambda fn=fn: timed(fn)[0]) for k, fn in forms.items()}, a.rounds
        )
        out = summarize(rounds)
        b3 = min(med(rounds["svar3"]), med(rounds["svar3_one_call"]))
        b2 = min(med(rounds["svar2_gather"]), med(rounds["svar2_gather_one_call"]))
        out["speedup_per_tile"] = med(rounds["svar2_gather"]) / med(rounds["svar3"])
        out["speedup_one_call"] = med(rounds["svar2_gather_one_call"]) / med(
            rounds["svar3_one_call"]
        )
        out["speedup"] = b2 / b3  # best SVAR3 form over best SVAR2 form
        out.pop("speedup_per_round_median", None)
        out["haps"] = len(haps)
        out["equivalence_calls"] = checked
        # ilen_prefix: tile-start hap coordinate offsets, checked against the
        # decoded ilens (calls whose position precedes each tile start)
        if ns:
            try:
                t_ip = [
                    timed(lambda: c.sv3.ilen_prefix(c.contig, tiles, smp.tolist()))[0]
                    for _ in range(a.rounds)
                ]
                ip = c.sv3.ilen_prefix(c.contig, tiles, smp.tolist()).reshape(
                    len(tiles), -1
                )
                f = flat_from_ragged(
                    c.sv3.decode(c.contig, [(0, hi + 1)], samples=smp.tolist())
                )
                row = _row_of(f)
                want = np.stack(
                    [
                        np.bincount(
                            row[f.pos < t * T],
                            weights=f.ilen[f.pos < t * T],
                            minlength=f.n_rows,
                        )
                        for t in tiles
                    ]
                ).astype(np.int64)
                out["ilen_prefix"] = {
                    "median_s": med(t_ip),
                    "matches_decode": bool(np.array_equal(ip, want)),
                }
            except FileNotFoundError as e:
                out["ilen_prefix"] = {"error": str(e)}
        out["cold"] = {
            "svar3": cold_run(v3_tile, a.svar3),
            "svar3_no_readahead": cold_run(v3_tile, a.svar3, True),
            "svar2_gather": cold_run(v2_tile, a.svar2),
            "svar2_gather_no_readahead": cold_run(v2_tile, a.svar2, True),
        }
        res[f"samples_{ns}" if ns else "one_hap"] = out
    return res


def scen_cross(c: Ctx) -> dict:
    a = c.a
    S, P, N = c.sv3.n_samples, c.sv3.ploidy, a.cross_n
    res: dict = {}
    for L in a.region_lens:
        rng = np.random.default_rng(a.seed + L)
        lo, hi = c.span
        st = rng.integers(lo, max(lo + 1, hi - L), N)
        regs = [(int(s), int(s) + L) for s in st]
        smp = sorted(rng.choice(S, min(N, S), replace=False).tolist())
        names = [c.names2[i] for i in smp]

        def v3():
            return c.sv3.decode(c.contig, regs, samples=smp)

        def v2():
            return c.sv2._gather_ranges(
                c.contig,
                c.sv2._find_ranges(
                    c.contig, [r[0] for r in regs], [r[1] for r in regs], names
                ),
            )

        v3()
        g = v2()
        # equivalence: per-cell call counts over the whole cross product
        c3 = np.asarray(v3()["pos"].lengths, np.int64).ravel()
        vk_off = np.asarray(g["vk_off"], np.int64)
        dr = np.asarray(g["dense_range"], np.int64)
        n_rows = len(regs) * len(smp) * P
        reg_of = np.arange(n_rows) // (len(smp) * P)
        width = dr[reg_of, 1] - dr[reg_of, 0]
        dpo = np.asarray(g["dense_present_off"], np.int64)
        bits = np.unpackbits(np.asarray(g["dense_present"]), bitorder="little")
        cs = np.concatenate([[0], np.cumsum(bits, dtype=np.int64)])
        d0 = dpo[:-1]
        c2 = (vk_off[1:] - vk_off[:-1]) + (cs[d0 + width] - cs[d0])
        if not np.array_equal(c2, c3):
            raise EquivalenceError(f"cross L={L}: per-cell counts differ")
        del g
        rounds = interleave(
            {"svar3": lambda: timed(v3)[0], "svar2_cross": lambda: timed(v2)[0]},
            a.rounds,
        )
        out = summarize(rounds)
        out["cells"] = n_rows
        out["calls"] = int(c3.sum())
        out["cold"] = {
            "svar3": cold_run(v3, a.svar3),
            "svar2_cross": cold_run(v2, a.svar2),
        }
        res[str(L)] = out
    return res


SCENARIOS = ("gvl-haps", "gvl-vars", "lai", "hap-stream", "cross")


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("scenario", choices=SCENARIOS)
    p.add_argument("--svar2", type=Path, required=True)
    p.add_argument("--svar3", type=Path, required=True)
    p.add_argument("--contig", default=None)
    p.add_argument("--region-lens", type=int, nargs="+", default=[1000, 16384, 131072])
    p.add_argument("--batch", type=int, default=64, help="rows per GVL batch")
    p.add_argument("--n-batches", type=int, default=8)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fields", nargs="*", default=[], help="FORMAT fields (gvl-vars)")
    p.add_argument(
        "--svar2-decode", action="store_true", help="also time SVAR2 full-cohort decode"
    )
    p.add_argument(
        "--window-variants", type=int, default=None, help="default: cuevo chunk"
    )
    p.add_argument("--max-windows", type=int, default=None)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.1, 1.0])
    p.add_argument(
        "--stream-samples", type=int, nargs="+", default=[0, 1, 8, 64],
        help="0 = one hap; N = N samples (2N haps)",
    )  # fmt: skip
    p.add_argument("--cross-n", type=int, default=1024)
    p.add_argument("--cpus", type=int, default=None)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    cpus = _pin(a.cpus)
    from genoray import SparseVar2, SparseVar3

    sv3 = SparseVar3(a.svar3)
    sv2 = SparseVar2(a.svar2)
    if list(sv3.available_samples) != list(sv2.available_samples):
        raise ValueError("SVAR2 and SVAR3 stores must hold the same samples in order")
    contig = a.contig or sv3.contigs[0]
    c = Ctx(
        a=a, sv2=sv2, sv3=sv3, contig=contig,
        names2=list(sv2.available_samples),
        span=contig_span(a.svar3, sv3._resolve_contig(contig)),
        rng=np.random.default_rng(a.seed),
    )  # fmt: skip
    t0 = time.perf_counter()
    if a.scenario == "gvl-haps":
        res = scen_gvl(c, haps=True)
    elif a.scenario == "gvl-vars":
        res = scen_gvl(c, haps=False)
    elif a.scenario == "lai":
        res = scen_lai(c)
    elif a.scenario == "hap-stream":
        res = scen_stream(c)
    else:
        res = scen_cross(c)
    out = {
        "scenario": a.scenario,
        "config": {
            "svar2": str(a.svar2),
            "svar3": str(a.svar3),
            "contig": contig,
            "span": list(c.span),
            "n_samples": sv3.n_samples,
            "ploidy": sv3.ploidy,
            "tile_size": sv3.tile_size,
            "block_size": sv3.block_size,
            "cpus": len(cpus),
            "rounds": a.rounds,
            "seed": a.seed,
            "batch": a.batch,
            "n_batches": a.n_batches,
            "fields": a.fields,
        },  # fmt: skip
        "wall_s": time.perf_counter() - t0,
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
