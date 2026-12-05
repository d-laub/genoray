"""Analytic page model for one SVAR3 (region, hap) read (spec goal 3, Task 15).

The measured cold page count (`read_bench`) is dominated by
`ChunkView::parse`, which validates EVERY hap run of the block before any
decode (`src/svar3/chunk.rs`), so a cold (region, hap) read faults in nearly
the whole chunk. This script separates the layout's own cost from that
validation by computing, from the bytes on disk, which 4 KB pages of
`chunks.bin` a decode would touch per overlapped tile if parse validated only
what it reads:

- `as_built`: today's columnar site table (ruling R8). Header; the region's
  slice of every site-table column (8 per class) and of both flag bitsets;
  the region's `site_subidx` entries (6 columns); the `hap_index` head
  (16 B: totals and widths) and the hap's two adjacent records (`h`, and
  `h + 1` unless `h` is the last hap, whose end is the head's total); the
  hap's whole run (a bit range of the `hap_runs` bitstream).
- `row_major`: the same, but with the region's site rows stored contiguously
  (spec §5.3's row-major 16 kb sub-blocks): one span of
  `rows * sum(column widths)` bits in place of the per-column slices.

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
    HEADER_LEN,
    _class_cols,
    _site_index_width,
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
    """Byte range of entries `[a, b)` of a packed column whose words start at `start`."""
    if b <= a or width == 0:
        return (start, start)
    return (start + (a * width) // 8, start + (b * width + 7) // 8)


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
        scols, at = _class_cols(self.buf, int(sec[0, 0]))
        icols, at = _class_cols(self.buf, at)
        n = n_snp + n_indel
        c = {
            "off": off,
            "n_haps": int(h[2]),
            "n": n,
            "max_del": max_del,
            "n_dense": (int(h[8]), int(h[9])),
            "sec": sec,
            "cols": (scols, icols),
            "pos": (_unpack(self.buf, scols[0]), _unpack(self.buf, icols[0])),
            "flags_at": at,
            "flag_words": (n + 63) // 64,
            "b_idx": _site_index_width(n),
        }
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[row] = c
        return c

    def pages(self, qs: int, qe: int, hap: int) -> list[dict]:
        """Per overlapped non-empty tile: page counts under both models."""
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
            common = [(c["off"], c["off"] + HEADER_LEN)]
            col_ranges, span_bits, rows = [], 0, 0
            sb_lo, sb_hi = None, None
            base = 0
            for k in range(2):
                cols, pos = c["cols"][k], c["pos"][k]
                lb = lo_off - (c["max_del"] if k == 1 else 0)
                a = int(np.searchsorted(pos, max(lb, 0), "left"))
                if k == 1 and lb <= 0:
                    a = 0  # continuation rows (pos_off 0) are always candidates
                z = int(np.searchsorted(pos, hi_off, "left"))
                rows += z - a
                for col in cols[:6]:
                    col_ranges.append(_bits(col[3], a, z, col[1]))
                    span_bits += (z - a) * col[1]
                for col in cols[6:]:  # cont_idx / cont_start: whole (tiny)
                    col_ranges.append((col[3] - 16, col[4]))
                for f in range(2):
                    start = c["flags_at"] + f * c["flag_words"] * 8
                    col_ranges.append(_bits(start, base + a, base + z, 1))
                base += len(pos)
                s0, s1 = (
                    max(lb, 0) >> SUBBLOCK_SHIFT,
                    max(hi_off - 1, 0) >> SUBBLOCK_SHIFT,
                )
                sb_lo = s0 if sb_lo is None else min(sb_lo, s0)
                sb_hi = s1 if sb_hi is None else max(sb_hi, s1)
            # site_subidx: 6 packed columns of n_sb + 1 u32-ish entries; read
            # entries sb_lo..sb_hi+1 of each (column headers are 16 B).
            sub = []
            at = int(c["sec"][3, 0])
            for _ in range(6):
                hdr = np.frombuffer(self.buf, np.uint8, 16, at)
                width = int(hdr[4])
                n_e = int(hdr[8:12].view(np.uint32)[0])
                sub.append((at, at + 16))
                sub.append(_bits(at + 16, sb_lo, min(sb_hi + 2, n_e), width))
                at += 16 + ((n_e * width + 63) // 64) * 8
            # hap_index: the head, record lh and (unless lh is the last hap)
            # record lh + 1, adjacent.
            at = int(c["sec"][1, 0])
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
            hr = int(c["sec"][2, 0])
            assert 0 <= b0 <= b1 <= int(c["sec"][2, 1]) * 8, "hap_index misread"
            run = [(hr + b0 // 8, hr + (b1 + 7) // 8)]
            built = _pages(common + col_ranges + sub + hap_off + run)
            # Row-major: the region's rows as one contiguous span at the
            # start of the site table, plus the flag bits.
            st0 = int(c["sec"][0, 0])
            rm_site = [(st0, st0 + (span_bits + 7) // 8)]
            row_major = _pages(common + rm_site + sub + hap_off + run)
            out.append(
                {
                    "tile": t,
                    "rows": rows,
                    "as_built": len(built),
                    "row_major": len(row_major),
                    "site_table_pages": len(_pages(col_ranges)),
                    "subidx_pages": len(_pages(sub)),
                    "hap_index_pages": len(_pages(hap_off)),
                    "hap_run_pages": len(_pages(run)),
                    "chunk_pages": -(-int(self.lens[int(self.row0[b]) + t]) // PAGE),
                }
            )
        return out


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
        "row_major",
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
