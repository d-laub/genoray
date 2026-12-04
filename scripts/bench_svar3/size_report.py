"""Break an SVAR3 store's on-disk size into its parts (spec §9, Task 15).

    python -m scripts.bench_svar3.size_report STORE [--svar2 SVAR2_STORE]

Reports, summed over contigs:

- `total_bytes`: every file under the store.
- `fixed_overhead_bytes`: per-chunk fixed cost, the 80-byte header plus
  `hap_offsets` (4 B per hap + 4, padded to 8) plus each hap run's two u32
  counters (8 B per hap; ruling R9's "12 B per hap"). Spec §5.3 estimates
  about 4 KB per chunk at B = 1024 haps. `fixed_overhead_per_chunk` is the
  mean over chunks, so a short last block pulls it below the full-block cost
  (a full 1024-hap block is 80 + 4,104 + 8,192 = 12,376 B per chunk).
- `site_table_bytes` / `subidx_bytes` / `hap_run_bytes` / `fields_bytes`: the
  chunk sections (hap runs without their counters).
- `cont_row_bytes`: continuation rows (spec §5.6): their site-table bits (all
  indel columns at the chunk's widths, plus `cont_idx`/`cont_start` and two
  flag bits) plus their calls (a copy of the original row's carriers and
  missing calls, priced at the chunk's routing: `n_haps` bits if dense, else
  `count * b_idx`). The original row is found by `cs_row` in an earlier tile
  of the same block. An estimate to word padding. NOT an extra category: these
  bytes are already inside `site_table_bytes` and `hap_run_bytes`, so do not
  add it to the other categories.
- `callset_bytes`: `callsets/` (per-callset site lists and INFO) plus the
  long-allele LUT under `indel/`.
- `index_bytes`: `chunk_offset.bin`, `chunk_len.bin`, `block_ntiles.bin`.
- `ilen_prefix_bytes`, `meta_bytes`.
- `unaccounted_bytes`: `total_bytes` minus the disjoint categories (fixed
  overhead, site table, subidx, hap runs, fields, callset, index, ilen_prefix,
  meta): section padding and anything else not attributed.

Prints one JSON object; `report()` returns it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HEADER_LEN = 80
_PACK_HDR = 16


def dir_bytes(p: Path) -> int:
    return (
        sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0
    )


def _column(buf: memoryview, at: int) -> tuple[int, int, int, int, int]:
    """(base, width, len, words_offset, next_offset) of a packed column."""
    h = np.frombuffer(buf, np.uint8, _PACK_HDR, at)
    base = int(h[0:4].view(np.uint32)[0])
    width = int(h[4])
    n = int(h[8:12].view(np.uint32)[0])
    n_words = (n * width + 63) // 64
    start = at + _PACK_HDR
    return base, width, n, start, start + n_words * 8


def _unpack(buf: memoryview, col: tuple[int, int, int, int, int]) -> np.ndarray:
    base, width, n, start, end = col
    if n == 0:
        return np.zeros(0, np.int64)
    if width == 0:
        return np.full(n, base, np.int64)
    words = np.zeros((end - start) // 8 + 1, np.uint64)
    words[:-1] = np.frombuffer(buf, np.uint64, (end - start) // 8, start)
    bit = np.arange(n, dtype=np.uint64) * np.uint64(width)
    w, off = bit >> np.uint64(6), bit & np.uint64(63)
    lo = words[w] >> off
    # `<< 64` is undefined, so shift in two steps (off == 0 -> hi = 0).
    hi = (words[w + np.uint64(1)] << (np.uint64(63) - off)) << np.uint64(1)
    mask = np.uint64((1 << width) - 1)
    return ((lo | hi) & mask).astype(np.int64) + base


def _class_cols(buf: memoryview, at: int) -> tuple[list, int]:
    cols = []
    for _ in range(8):
        c = _column(buf, at)
        cols.append(c)
        at = c[4]
    return cols, at


def _site_index_width(n: int) -> int:
    return 1 if n <= 2 else int(n - 1).bit_length()


def _contig_report(cdir: Path) -> dict:
    offs = np.fromfile(cdir / "chunk_offset.bin", np.uint64)
    lens = np.fromfile(cdir / "chunk_len.bin", np.uint32)
    ntiles = np.fromfile(cdir / "block_ntiles.bin", np.uint32)
    data = np.memmap(cdir / "chunks.bin", np.uint8, "r")
    buf = memoryview(data)
    r = dict.fromkeys(
        (
            "n_chunks",
            "n_empty_chunks",
            "header_bytes",
            "hap_offsets_bytes",
            "hap_counter_bytes",
            "site_table_bytes",
            "subidx_bytes",
            "hap_run_bytes",
            "fields_bytes",
            "n_sites",
            "n_cont_rows",
            "cont_row_bytes",
        ),
        0,
    )
    row = 0
    for b, nt in enumerate(ntiles.tolist()):
        # cs_row -> (n_carrier, n_missing) of non-continuation indel rows
        # seen so far in this block (originals of later continuation rows).
        originals: dict[int, tuple[int, int]] = {}
        for _t in range(nt):
            off, ln = int(offs[row]), int(lens[row])
            row += 1
            if ln == 0:
                r["n_empty_chunks"] += 1
                continue
            r["n_chunks"] += 1
            h = np.frombuffer(buf, np.uint32, HEADER_LEN // 4, off)
            n_haps, n_snp, n_indel = int(h[2]), int(h[3]), int(h[4])
            sec = h[10:20].reshape(5, 2)
            r["header_bytes"] += HEADER_LEN
            r["hap_offsets_bytes"] += int(sec[1, 1])
            r["hap_counter_bytes"] += 8 * n_haps
            r["site_table_bytes"] += int(sec[0, 1])
            r["hap_run_bytes"] += int(sec[2, 1]) - 8 * n_haps
            r["subidx_bytes"] += int(sec[3, 1])
            r["fields_bytes"] += int(sec[4, 1])
            n = n_snp + n_indel
            r["n_sites"] += n
            if n_indel == 0:
                continue
            _, at = _class_cols(buf, off + int(sec[0, 0]))
            icols, at = _class_cols(buf, at)
            n_flag_words = (n + 63) // 64
            dense = [
                np.unpackbits(
                    np.frombuffer(
                        buf, np.uint8, n_flag_words * 8, at + k * n_flag_words * 8
                    ),
                    bitorder="little",
                )[:n].astype(bool)
                for k in range(2)
            ]
            cs_row = _unpack(buf, icols[2])
            nc, nm = _unpack(buf, icols[4]), _unpack(buf, icols[5])
            cont_idx = _unpack(buf, icols[6])
            is_cont = np.zeros(n_indel, bool)
            is_cont[cont_idx] = True
            for i in np.flatnonzero(~is_cont).tolist():
                originals[int(cs_row[i])] = (int(nc[i]), int(nm[i]))
            if cont_idx.size == 0:
                continue
            row_bits = sum(c[1] for c in icols[:6]) + icols[6][1] + icols[7][1] + 2
            b_idx = _site_index_width(n)
            call_bits = 0
            for i in cont_idx.tolist():
                c, m = originals.get(int(cs_row[i]), (0, 0))
                g = n_snp + i
                call_bits += n_haps if dense[0][g] else c * b_idx
                call_bits += n_haps if dense[1][g] else m * b_idx
            r["n_cont_rows"] += int(cont_idx.size)
            r["cont_row_bytes"] += (row_bits * cont_idx.size + call_bits) // 8
    del buf, data
    return r


def report(store: str | Path, svar2: str | Path | None = None) -> dict:
    store = Path(store)
    meta = json.loads((store / "meta.json").read_text())
    tot: dict = {}
    per_contig = {}
    callset = index = ilen = 0
    for c in meta["contigs"]:
        cdir = store / c
        r = _contig_report(cdir)
        per_contig[c] = r
        for k, v in r.items():
            tot[k] = tot.get(k, 0) + v
        callset += dir_bytes(cdir / "callsets") + dir_bytes(cdir / "indel")
        index += sum(
            (cdir / f).stat().st_size
            for f in ("chunk_offset.bin", "chunk_len.bin", "block_ntiles.bin")
        )
        p = cdir / "ilen_prefix.bin"
        ilen += p.stat().st_size if p.exists() else 0
    total = dir_bytes(store)
    fixed = tot["header_bytes"] + tot["hap_offsets_bytes"] + tot["hap_counter_bytes"]
    out = {
        "store": str(store),
        "tile_size": meta["tile_size"],
        "block_size": meta["block_size"],
        "n_samples": len(meta["samples"]),
        "total_bytes": total,
        "chunks_bytes": sum(dir_bytes(store / c) for c in meta["contigs"])
        - callset
        - index
        - ilen,
        "fixed_overhead_bytes": fixed,
        "fixed_overhead_per_chunk": fixed / max(tot["n_chunks"], 1),
        **tot,
        "callset_bytes": callset,
        "index_bytes": index,
        "ilen_prefix_bytes": ilen,
        "meta_bytes": (store / "meta.json").stat().st_size,
        "per_contig": per_contig,
    }
    out["unaccounted_bytes"] = total - sum(
        out[k]
        for k in (
            "fixed_overhead_bytes",
            "site_table_bytes",
            "subidx_bytes",
            "hap_run_bytes",
            "fields_bytes",
            "callset_bytes",
            "index_bytes",
            "ilen_prefix_bytes",
            "meta_bytes",
        )
    )
    if svar2 is not None:
        s2 = dir_bytes(Path(svar2))
        out["svar2_bytes"] = s2
        out["size_ratio_vs_svar2"] = total / s2
    return out


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("store", type=Path)
    p.add_argument("--svar2", type=Path, default=None)
    a = p.parse_args(argv)
    rep = report(a.store, a.svar2)
    print(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    main()
