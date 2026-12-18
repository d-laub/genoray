"""Analytic page model for one SVAR3 (region, hap) read (spec goal 3).

Computes, from the bytes on disk, which 4 KB pages of `chunks.bin` one
(region, hap) read touches per overlapped non-empty tile, by section
(`src/svar3/chunk.rs` documents the layout):

- `header`: the 80-byte chunk header.
- `subidx`: the region's `site_subidx` entries (per class the whole `first`
  column, which locates a record's sub-block, and the region's entries of
  the rank column of each present flag kind, column headers included) and
  the region's slice of the dense flags of the present kinds (word-
  interleaved when both are), which follow the columns.
- `site_table`: per class, the region's site records (one contiguous span
  of `rows * stride` bits; ruling R8's row-major table), the class head,
  and the region's entries of the indel continuation column.
- `hap_index`: the 16-byte head (totals and widths) and the hap's two
  adjacent records (`h`, and `h + 1` unless `h` is the last hap, whose end
  is the head's total).
- `hap_run`: the hap's whole run (a bit range of the `hap_runs` bitstream).

A hap-dictionary chunk (required flag bit 0; hap-dictionary spec §5.2-§5.4)
reuses the `hap_index` / `hap_run` sections for the dictionary:

- `hap_index`: the 16-byte directory head, the 16-byte directory entries of
  the windows the region touches (per class, `a >> log2_s ..= (z - 1) >>
  log2_s` over the chunk's global site index), and the hap's `R`-bit
  pattern-id row.
- `hap_run`: per touched window with a non-empty id `p`, the pattern-index
  entries `p - 1` and `p` and the pattern's own bits, in the dictionary data.

`as_built` is their union: what a decode reads after the chunk was
validated once. `cold` adds what the first (fully validating) parse of a
chunk reads on top: the whole `site_subidx` section (the rank checks
popcount every flag word). `read_bench.py` measures the cold case.

Spec goal 3 counts header + site sub-block + hap run (3 pages); the
`hap_index` entries are a fourth page whenever they do not share one.

    python -m scripts.bench_svar3.page_model STORE --region-len 1000 --n 256
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.bench_svar3.size_report import (
    CLASS_HEAD,
    HEADER_LEN,
    SEC_HI,
    SEC_HR,
    SEC_ST,
    SEC_SUB,
    _class_pos,
    _column,
    _site_index_width,
    _site_recs,
    _unpack,
)

PAGE = 4096
SUBBLOCK_SHIFT = 14


def _pages(ranges: list[tuple[int, int]]) -> set[int]:
    out: set[int] = set()
    for lo, hi in ranges:
        if hi > lo:
            out.update(range(lo // PAGE, (hi - 1) // PAGE + 1))
    return out


def _bits(start: int, a: int, b: int, width: int) -> tuple[int, int]:
    """Byte range of entries `[a, b)` of `width`-bit entries starting at `start`."""
    if b <= a or width == 0:
        return (start, start)
    return (start + (a * width) // 8, start + (b * width + 7) // 8)


def _bsearch_probes(pos: np.ndarray, p: int) -> list[int]:
    """Records `ChunkView`'s `first_ge(p)` reads: a binary search of `pos`
    over the sub-block of `p` (`[first[sb], first[sb + 1])`)."""
    sb = p >> SUBBLOCK_SHIFT
    blk = pos >> SUBBLOCK_SHIFT
    a = int(np.searchsorted(blk, sb, "left"))
    b = int(np.searchsorted(blk, sb + 1, "left"))
    out = []
    while a < b:
        mid = a + (b - a) // 2
        out.append(mid)
        if pos[mid] < p:
            a = mid + 1
        else:
            b = mid
    return out


def _hap_index_head(buf, at: int) -> tuple[list[int], list[int], int]:
    """`hap_index` head at byte `at`: totals, widths, record stride (bits)."""
    tot = [int(x) for x in np.frombuffer(buf, np.uint32, 3, at)]
    width = [int(x) for x in np.frombuffer(buf, np.uint8, 3, at + 12)]
    return tot, width, sum(width)


def _entry(buf, at: int, width: list[int], stride: int, k: int, h: int) -> int:
    """Entry `h` (< n_haps) of `hap_index` column `k` (records follow the head)."""
    if width[k] == 0:
        return 0
    lo = h * stride + sum(width[:k])
    b0 = at + 16 + lo // 8
    raw = int.from_bytes(bytes(buf[b0 : b0 + (lo % 8 + width[k] + 7) // 8]), "little")
    return (raw >> (lo % 8)) & ((1 << width[k]) - 1)


class Store:
    def __init__(self, store: Path, contig: str | None = None):
        meta = json.loads((store / "meta.json").read_text())
        self.contig = contig or meta["contigs"][0]
        cdir = store / self.contig
        self.T = int(meta["tile_size"])
        self.offs = np.fromfile(cdir / "chunk_offset.bin", np.uint64)
        self.lens = np.fromfile(cdir / "chunk_len.bin", np.uint32)
        self.ntiles = np.fromfile(cdir / "block_ntiles.bin", np.uint32)
        self.row0 = np.concatenate([[0], np.cumsum(self.ntiles)[:-1]]).astype(np.int64)
        haps = [int(b["n_haps"]) for b in meta["blocks"]]
        self.hap_end = np.cumsum(haps)
        self.data = np.memmap(cdir / "chunks.bin", np.uint8, "r")
        self.buf = memoryview(self.data)
        self._cache: dict[int, dict] = {}

    def _chunk(self, row: int) -> dict | None:
        if row in self._cache:
            return self._cache[row]
        off, ln = int(self.offs[row]), int(self.lens[row])
        if ln == 0:
            return None
        h = np.frombuffer(self.buf, np.uint32, HEADER_LEN // 4, off)
        n_snp, n_indel, max_del = int(h[3]), int(h[4]), int(h[5])
        sec = h[10:20].reshape(5, 2).astype(np.int64) + np.array([off, 0])
        recs = _site_recs(self.buf, int(sec[SEC_ST, 0]), n_snp, n_indel)
        is_dict = bool(int(h[1]) >> 16 & 1)
        # A dictionary chunk keeps its scalars in these two header words.
        head = (int(h[8]), int(h[9]))
        n_dense = (0, 0) if is_dict else head
        # Per class: (first column, [rank columns of present kinds]).
        sub, firsts, at = [], [], int(sec[SEC_SUB, 0])
        for _ in range(2):
            first = _column(self.buf, at)  # (base, width, len, words_at, next)
            firsts.append(_unpack(self.buf, first))
            at = first[4]
            ranks = []
            for d in n_dense:
                if d > 0:
                    ranks.append(_column(self.buf, at))
                    at = ranks[-1][4]
            sub.append((first, ranks))
        n = n_snp + n_indel
        c = {
            "off": off,
            "n_haps": int(h[2]),
            "dict": is_dict,
            "dict_head": head,
            "n": n,
            "max_del": max_del,
            "n_dense": n_dense,
            "n_kinds": sum(d > 0 for d in n_dense),
            "sec": sec,
            "recs": recs,
            "pos": (
                _class_pos(self.buf, recs[0], firsts[0], 0),
                _class_pos(self.buf, recs[1], firsts[1], n_snp),
            ),
            "sub": sub,
            "flags_at": at,
            "b_idx": _site_index_width(n),
        }
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[row] = c
        return c

    def pages(self, qs: int, qe: int, hap: int) -> list[dict]:
        """Per overlapped non-empty tile: page counts by section."""
        b = int(np.searchsorted(self.hap_end, hap, side="right"))
        lh = hap - (int(self.hap_end[b - 1]) if b else 0)
        out = []
        for t in range(qs // self.T, (qe - 1) // self.T + 1):
            if t >= self.ntiles[b]:
                break
            c = self._chunk(int(self.row0[b]) + t)
            if c is None:
                continue
            lo_off = max(qs - t * self.T, 0)
            hi_off = min(qe - t * self.T, self.T)
            header = [(c["off"], c["off"] + HEADER_LEN)]
            site, flags, rows = [], [], 0
            spans: list[tuple[int, int]] = []  # global site-index runs [g0, g1)
            sb_lo, sb_hi = None, None
            base = 0
            for k in range(2):
                r, pos = c["recs"][k], c["pos"][k]
                lb = lo_off - (c["max_del"] if k == 1 else 0)
                a = int(np.searchsorted(pos, max(lb, 0), "left"))
                if k == 1 and lb <= 0:
                    a = 0  # continuation rows (pos_off 0) are always candidates
                z = int(np.searchsorted(pos, hi_off, "left"))
                rows += z - a
                if z > a:
                    spans.append((base + a, base + z))
                site.append((r["start"] - CLASS_HEAD, r["start"]))
                site.append(_bits(r["start"], a, z, r["stride"]))
                _, cw, _, cont_at, _ = r["cont"]
                site.append(_bits(cont_at, a, min(z, r["n_cont"]), cw))
                # `first_ge`'s binary searches inside the sub-block.
                searches = [hi_off] + ([max(lb, 0)] if not (k == 1 and lb <= 0) else [])
                for p in searches:
                    for i in _bsearch_probes(pos, p):
                        site.append(_bits(r["start"], i, i + 1, r["stride"]))
                if z > a and c["n_kinds"]:
                    w0, w1 = (base + a) >> 6, (base + z - 1) >> 6
                    wb = 8 * c["n_kinds"]
                    flags.append(
                        (c["flags_at"] + wb * w0, c["flags_at"] + wb * (w1 + 1))
                    )
                base += len(pos)
                s0, s1 = (
                    max(lb, 0) >> SUBBLOCK_SHIFT,
                    max(hi_off - 1, 0) >> SUBBLOCK_SHIFT,
                )
                sb_lo = s0 if sb_lo is None else min(sb_lo, s0)
                sb_hi = s1 if sb_hi is None else max(sb_hi, s1)
            # site_subidx: each class's whole `first` column (a record's
            # sub-block is a binary search of it), entries sb_lo..sb_hi+1 of
            # each rank column (16-byte column headers), plus the region's
            # flag words.
            sub = list(flags)
            for first, ranks in c["sub"]:
                sub.append((first[3] - 16, first[4]))
                for _, width, n_e, words_at, _ in ranks:
                    sub.append((words_at - 16, words_at))
                    sub.append(_bits(words_at, sb_lo, min(sb_hi + 2, n_e), width))
            if c["dict"]:
                hap_off, run = self._dict_ranges(c, lh, spans)
            else:
                hap_off, run = self._legacy_ranges(c, lh)
            built = _pages(header + site + sub + hap_off + run)
            # First parse: the whole site_subidx section (rank checks).
            sub_at, sub_len = int(c["sec"][SEC_SUB, 0]), int(c["sec"][SEC_SUB, 1])
            cold = built | _pages([(sub_at, sub_at + sub_len)])
            out.append(
                {
                    "tile": t,
                    "rows": rows,
                    "as_built": len(built),
                    "cold": len(cold),
                    "header_pages": len(_pages(header)),
                    "site_table_pages": len(_pages(site)),
                    "subidx_pages": len(_pages(sub)),
                    "hap_index_pages": len(_pages(hap_off)),
                    "hap_run_pages": len(_pages(run)),
                    "chunk_pages": -(-int(self.lens[int(self.row0[b]) + t]) // PAGE),
                    "dict": c["dict"],
                }
            )
        return out

    def _legacy_ranges(
        self, c: dict, lh: int
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """`hap_index` and `hap_run` byte ranges of a legacy chunk's read."""
        # hap_index: the head, record lh and (unless lh is the last hap)
        # record lh + 1, adjacent.
        at = int(c["sec"][SEC_HI, 0])
        tot, width, stride = _hap_index_head(self.buf, at)
        first, end = [], []
        for k in range(2):
            first.append(_entry(self.buf, at, width, stride, k, lh))
            end.append(
                tot[k]
                if lh + 1 == c["n_haps"]
                else _entry(self.buf, at, width, stride, k, lh + 1)
            )
        count = [e - f for f, e in zip(first, end, strict=True)]
        n_rec = min(lh + 2, c["n_haps"])
        hap_off = [(at, at + 16), _bits(at + 16, lh, n_rec, stride)]
        nd = c["n_dense"]
        b0 = sum(first) * c["b_idx"] + lh * (nd[0] + nd[1])
        b1 = b0 + sum(count) * c["b_idx"] + nd[0] + nd[1]
        hr = int(c["sec"][SEC_HR, 0])
        assert 0 <= b0 <= b1 <= int(c["sec"][SEC_HR, 1]) * 8, "hap_index misread"
        run = [(hr + b0 // 8, hr + (b1 + 7) // 8)]
        return hap_off, run

    def _dict_ranges(
        self, c: dict, lh: int, spans: list[tuple[int, int]]
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Byte ranges a dictionary chunk's read touches in the directory
        (`hap_index` slot) and the dictionary data (`hap_runs` slot)."""
        at = int(c["sec"][SEC_HI, 0])
        hr = int(c["sec"][SEC_HR, 0])
        # Head: header words n_dense_c = row_bits | (log2_s - 5) << 28 and
        # n_dense_m = data_bits.
        hc, data_bits = c["dict_head"]
        row_bits, log2_s = hc & ((1 << 28) - 1), 5 + (hc >> 28)
        n_win = -(-c["n"] // (1 << log2_s))
        ent = np.frombuffer(self.buf, np.uint8, 16 * n_win, at).reshape(n_win, 16)
        data_off = ent[:, 0:4].copy().view("<u4").ravel()
        row_off = ent[:, 4:8].copy().view("<u4").ravel()
        n_pat = ent[:, 8:12].copy().view("<u4").ravel()
        w_k, w_ix = ent[:, 12], ent[:, 13]
        rows_at = at + (16 * n_win + 7) // 8 * 8
        wins = sorted(
            {
                k
                for g0, g1 in spans
                for k in range(g0 >> log2_s, ((g1 - 1) >> log2_s) + 1)
            }
        )

        def field(base: int, bit: int, width: int) -> int:
            raw = int.from_bytes(
                bytes(self.buf[base + bit // 8 : base + (bit + width + 7) // 8 + 1]),
                "little",
            )
            return (raw >> (bit % 8)) & ((1 << width) - 1)

        idx = [(at + 16 * k, at + 16 + 16 * k) for k in wins]
        idx.append(_bits(rows_at, lh * row_bits, (lh + 1) * row_bits, 1))
        run: list[tuple[int, int]] = []
        for k in wins:
            width, wix, u, d0 = (
                int(w_k[k]),
                int(w_ix[k]),
                int(n_pat[k]),
                int(data_off[k]),
            )
            p = field(rows_at, lh * row_bits + int(row_off[k]), width) if width else 0
            if p == 0:
                continue
            end_w = int(data_off[k + 1]) if k + 1 < n_win else data_bits
            pat0 = d0 + u * wix
            start = pat0 + field(hr, d0 + (p - 1) * wix, wix)
            end = pat0 + field(hr, d0 + p * wix, wix) if p < u else end_w
            run.append(
                (hr + (d0 + (p - 1) * wix) // 8, hr + (d0 + (p + 1) * wix + 7) // 8)
            )
            run.append((hr + start // 8, hr + (end + 7) // 8))
        return idx, run


def run(
    store: Path, region_len: int, n: int, seed: int, contig: str | None = None
) -> dict:
    s = Store(store, contig)
    rng = np.random.default_rng(seed)
    pos_hi = int(s.T * int(s.ntiles.max()))
    n_haps = int(s.hap_end[-1])
    tiles: list[dict] = []
    for _ in range(n):
        qs = int(rng.integers(0, max(1, pos_hi - region_len)))
        tiles.extend(s.pages(qs, qs + region_len, int(rng.integers(0, n_haps))))
    keys = (
        "as_built",
        "cold",
        "header_pages",
        "site_table_pages",
        "subidx_pages",
        "hap_index_pages",
        "hap_run_pages",
        "chunk_pages",
        "rows",
    )
    return {
        "store": str(store),
        "region_len": region_len,
        "n_queries": n,
        "n_tiles": len(tiles),
        "n_dict_tiles": sum(bool(t["dict"]) for t in tiles),
        **{f"{k}_mean": float(np.mean([t[k] for t in tiles])) for k in keys},
        **{f"{k}_max": int(np.max([t[k] for t in tiles])) for k in keys},
    }


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("store", type=Path)
    p.add_argument("--contig", default=None)
    p.add_argument("--region-len", type=int, required=True)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    out = run(a.store, a.region_len, a.n, a.seed, a.contig)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
