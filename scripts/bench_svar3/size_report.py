"""Break an SVAR3 store's on-disk size into its parts (spec §9, Task 15).

    python -m scripts.bench_svar3.size_report STORE [--svar2 SVAR2_STORE]

Reports, summed over contigs:

- `total_bytes`: every file under the store.
- `fixed_overhead_bytes`: per-chunk fixed cost, the 80-byte header plus
  `hap_index` (a 16-byte head, then one record per hap of the `sc_start`,
  `sm_start` and `dv_start` prefix sums, each as wide as its total; just
  the head when the chunk has no sparse calls and no FORMAT fields). Spec §5.3 estimates about 4 KB per chunk at B = 1024 haps.
  `fixed_overhead_per_chunk` is the mean over chunks.
- `site_table_bytes` / `subidx_bytes` / `hap_run_bytes` / `fields_bytes`: the
  chunk sections (`site_table` is the row-major site records, `site_subidx`
  the 16 kb sub-index plus the dense flags, `hap_runs` one bitstream of every
  hap's run). `flag_bytes` is the dense-flag part of `subidx_bytes` (not an
  extra category).
- `cont_row_bytes`: continuation rows (spec §5.6): their site-table bits (one
  indel record at the chunk's widths, its `cont_start` entry, plus a flag bit
  per present flag kind) plus their calls (a copy of the original row's
  carriers and missing calls, priced at the chunk's routing: `n_haps` bits if
  dense, else `count * b_idx`). The original row is found by (pos, key) in an
  earlier tile of the same block. An estimate to word padding. NOT an extra category: these
  bytes are already inside `site_table_bytes` and `hap_run_bytes`, so do not
  add it to the other categories.
- `callset_bytes`: `callsets/` (per-callset site lists and INFO) plus the
  long-allele LUT under `indel/`.
- `index_bytes`: `chunk_offset.bin`, `chunk_len.bin`, `block_ntiles.bin`.
- `checksum_bytes`: `chunk_crc32.bin` (4 bytes per chunk-index row).
- `ilen_prefix_bytes`, `meta_bytes`.
- `unaccounted_bytes`: `total_bytes` minus the disjoint categories (fixed
  overhead, site table, subidx, hap runs, fields, callset, index, ilen_prefix,
  meta): section padding and anything else not attributed.

Cold stores (`chunk_codec.bin`): only hot (id 0) chunks are parsed into the
section categories above. `by_codec` reports, per codec (hot / Z / H), the
chunk count and stored bytes; with `--hot HOT_STORE` (the same store before
`compress`) it adds `hot_bytes` (the bytes the same chunks take in the hot
store), `chunk_ratio`, and `whole_store_ratio` (`total_bytes` cold / hot, the
spec §2 goal-2 quantity).

Prints one JSON object; `report()` returns it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HEADER_LEN = 80
CODEC_NAMES = {0: "hot", 1: "Z", 2: "H"}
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


# Site record fields, in record (bit) order. `pos` is sub-block-relative.
REC_FIELDS = ("pos", "key", "del_len", "n_carrier", "n_missing")
CLASS_HEAD = 32
SUBBLOCK_SHIFT = 14
# Header slots (= physical section order).
SEC_SUB, SEC_ST, SEC_HI, SEC_HR, SEC_FIELDS = range(5)


def _class_recs(buf: memoryview, at: int, n: int) -> tuple[dict, int]:
    """One class sub-table of `n` records at byte `at`: its widths, FOR
    bases, field bit offsets, record stride (bits), record word offset and
    leading continuation rows (`n_cont`, their `cont_start` column); and the
    offset of the next sub-table."""
    h = np.frombuffer(buf, np.uint8, CLASS_HEAD, at)
    width = [int(x) for x in h[:5]]
    cw = int(h[5])
    n_cont = int(h[8:12].view(np.uint32)[0])
    base = [int(x) for x in h[12:32].view(np.uint32)]
    off = np.concatenate([[0], np.cumsum(width)[:-1]]).astype(int).tolist()
    stride = sum(width)
    start = at + CLASS_HEAD
    end = start + ((n * stride + 63) // 64) * 8
    cont_end = end + ((n_cont * cw + 63) // 64) * 8
    return {
        "n": n,
        "width": width,
        "base": base,
        "off": off,
        "stride": stride,
        "start": start,
        "end": end,
        "n_cont": n_cont,
        "cont": (0, cw, n_cont, end, cont_end),
    }, cont_end


def _rec_field(buf: memoryview, r: dict, name: str) -> np.ndarray:
    """Field `name` of every record of a class sub-table (FOR base added)."""
    f = REC_FIELDS.index(name)
    n, w = r["n"], r["width"][f]
    if n == 0 or w == 0:
        return np.full(n, r["base"][f], np.int64)
    words = np.zeros((r["end"] - r["start"]) // 8 + 1, np.uint64)
    words[:-1] = np.frombuffer(buf, np.uint64, (r["end"] - r["start"]) // 8, r["start"])
    bit = np.arange(n, dtype=np.uint64) * np.uint64(r["stride"]) + np.uint64(
        r["off"][f]
    )
    wi, off = bit >> np.uint64(6), bit & np.uint64(63)
    lo = words[wi] >> off
    hi = (words[wi + np.uint64(1)] << (np.uint64(63) - off)) << np.uint64(1)
    mask = np.uint64((1 << w) - 1)
    return ((lo | hi) & mask).astype(np.int64) + r["base"][f]


def _class_pos(buf: memoryview, r: dict, first: np.ndarray, start: int) -> np.ndarray:
    """`pos_off` of every record of a class whose global indices start at
    `start` (0 on continuation rows): sub-block from the sub-index `first`
    column, plus the record's relative `pos`."""
    rel = _rec_field(buf, r, "pos") & ((1 << SUBBLOCK_SHIFT) - 1)
    g = np.arange(r["n"]) + start
    sb = np.maximum(np.searchsorted(first[:-1], g, side="right") - 1, 0)
    pos = (sb << SUBBLOCK_SHIFT) | rel
    pos[: r["n_cont"]] = 0
    return pos


def _cont_start(buf: memoryview, r: dict) -> np.ndarray:
    """`cont_start` (negative) of the class's leading continuation rows."""
    return -_unpack(buf, r["cont"])


def _site_recs(
    buf: memoryview, st_at: int, n_snp: int, n_indel: int
) -> tuple[dict, dict]:
    s, at = _class_recs(buf, st_at, n_snp)
    i, _ = _class_recs(buf, at, n_indel)
    return s, i


def _subidx(buf: memoryview, sub_at: int, n_dense: tuple[int, int]):
    """`first` column of each class and the byte offset of the dense flags:
    per class a `first` column, then a rank column per present flag kind."""
    at = sub_at
    firsts = []
    for _ in range(2):
        col = _column(buf, at)
        firsts.append(_unpack(buf, col))
        at = col[4]
        for d in n_dense:
            if d > 0:
                at = _column(buf, at)[4]
    return firsts, at


def _dense_flags(
    buf: memoryview, at: int, n: int, n_dense: tuple[int, int]
) -> list[np.ndarray]:
    """Per kind, the dense flag of every site (all False for an absent kind)."""
    present = [k for k in range(2) if n_dense[k] > 0]
    n_words = (n + 63) // 64
    out = [np.zeros(n, bool), np.zeros(n, bool)]
    if not present:
        return out
    fl = np.frombuffer(buf, np.uint64, len(present) * n_words, at).reshape(
        -1, len(present)
    )
    for j, k in enumerate(present):
        out[k] = np.unpackbits(
            np.ascontiguousarray(fl[:, j]).view(np.uint8), bitorder="little"
        )[:n].astype(bool)
    return out


def _site_index_width(n: int) -> int:
    return 1 if n <= 2 else int(n - 1).bit_length()


def _codecs(cdir: Path, n: int) -> np.ndarray:
    p = cdir / "chunk_codec.bin"
    return np.fromfile(p, np.uint8) if p.exists() else np.zeros(n, np.uint8)


def _by_codec(cdir: Path, hot_cdir: Path | None) -> dict:
    lens = np.fromfile(cdir / "chunk_len.bin", np.uint32).astype(np.int64)
    codec = _codecs(cdir, len(lens))
    hot = (
        np.fromfile(hot_cdir / "chunk_len.bin", np.uint32).astype(np.int64)
        if hot_cdir is not None
        else None
    )
    out = {}
    for i, name in CODEC_NAMES.items():
        m = (codec == i) & (lens > 0)
        d = {"n_chunks": int(m.sum()), "stored_bytes": int(lens[m].sum())}
        if hot is not None:
            d["hot_bytes"] = int(hot[m].sum())
        out[name] = d
    return out


def _contig_report(cdir: Path, tile_size: int) -> dict:
    offs = np.fromfile(cdir / "chunk_offset.bin", np.uint64)
    lens = np.fromfile(cdir / "chunk_len.bin", np.uint32)
    codec = _codecs(cdir, len(lens))
    ntiles = np.fromfile(cdir / "block_ntiles.bin", np.uint32)
    data = np.memmap(cdir / "chunks.bin", np.uint8, "r")
    buf = memoryview(data)
    r = dict.fromkeys(
        (
            "n_chunks",
            "n_empty_chunks",
            "n_cold_chunks",
            "n_dict_chunks",
            "header_bytes",
            "hap_index_bytes",
            "site_table_bytes",
            "subidx_bytes",
            "flag_bytes",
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
        # (pos, key) -> (n_carrier, n_missing) of non-continuation indel rows
        # seen so far in this block (originals of later continuation rows).
        originals: dict[tuple[int, int], tuple[int, int]] = {}
        for t in range(nt):
            off, ln = int(offs[row]), int(lens[row])
            row += 1
            if ln == 0:
                r["n_empty_chunks"] += 1
                continue
            r["n_chunks"] += 1
            if codec[row - 1] != 0:
                r["n_cold_chunks"] += 1
                continue
            h = np.frombuffer(buf, np.uint32, HEADER_LEN // 4, off)
            n_haps, n_snp, n_indel = int(h[2]), int(h[3]), int(h[4])
            sec = h[10:20].reshape(5, 2)
            r["header_bytes"] += HEADER_LEN
            r["hap_index_bytes"] += int(sec[SEC_HI, 1])
            r["site_table_bytes"] += int(sec[SEC_ST, 1])
            r["hap_run_bytes"] += int(sec[SEC_HR, 1])
            r["subidx_bytes"] += int(sec[SEC_SUB, 1])
            r["fields_bytes"] += int(sec[SEC_FIELDS, 1])
            n = n_snp + n_indel
            if int(h[1]) >> 16 & 1:  # hap-dict chunk: h[8:10] is (c, m), no flags
                r["n_dict_chunks"] += 1
                r["n_sites"] += n
                continue
            n_dense = (int(h[8]), int(h[9]))
            n_kinds = sum(d > 0 for d in n_dense)
            r["flag_bytes"] += n_kinds * ((n + 63) // 64) * 8
            r["n_sites"] += n
            if n_indel == 0:
                continue
            _, irecs = _site_recs(buf, off + int(sec[SEC_ST, 0]), n_snp, n_indel)
            firsts, flags_at = _subidx(buf, off + int(sec[SEC_SUB, 0]), n_dense)
            dense = _dense_flags(buf, flags_at, n, n_dense)
            tile_start = t * tile_size
            pos = _class_pos(buf, irecs, firsts[1], n_snp) + tile_start
            key = _rec_field(buf, irecs, "key")
            nc = _rec_field(buf, irecs, "n_carrier")
            nm = _rec_field(buf, irecs, "n_missing")
            n_cont = irecs["n_cont"]
            for i in range(n_cont, n_indel):
                originals[(int(pos[i]), int(key[i]))] = (int(nc[i]), int(nm[i]))
            if n_cont == 0:
                continue
            cs = _cont_start(buf, irecs)
            row_bits = irecs["stride"] + irecs["cont"][1] + n_kinds
            b_idx = _site_index_width(n)
            call_bits = 0
            for i in range(n_cont):
                o = (int(tile_start + cs[i]), int(key[i]))
                c, m = originals.get(o, (0, 0))
                g = n_snp + i
                call_bits += n_haps if dense[0][g] else c * b_idx
                call_bits += n_haps if dense[1][g] else m * b_idx
            r["n_cont_rows"] += n_cont
            r["cont_row_bytes"] += (row_bits * n_cont + call_bits) // 8
    del buf, data
    return r


def report(
    store: str | Path,
    svar2: str | Path | None = None,
    hot: str | Path | None = None,
) -> dict:
    store = Path(store)
    meta = json.loads((store / "meta.json").read_text())
    tot: dict = {}
    per_contig = {}
    callset = index = ilen = crc = 0
    by_codec: dict[str, dict[str, int]] = {}
    for c in meta["contigs"]:
        cdir = store / c
        for name, d in _by_codec(cdir, Path(hot) / c if hot else None).items():
            acc = by_codec.setdefault(name, dict.fromkeys(d, 0))
            for k, v in d.items():
                acc[k] += v
        r = _contig_report(cdir, meta["tile_size"])
        per_contig[c] = r
        for k, v in r.items():
            tot[k] = tot.get(k, 0) + v
        callset += dir_bytes(cdir / "callsets") + dir_bytes(cdir / "indel")
        index += sum(
            (cdir / f).stat().st_size
            for f in ("chunk_offset.bin", "chunk_len.bin", "block_ntiles.bin")
        )
        for f in ("ilen_prefix.bin", "ilen_prefix_dir.bin"):
            p = cdir / f
            ilen += p.stat().st_size if p.exists() else 0
        p = cdir / "chunk_crc32.bin"
        crc += p.stat().st_size if p.exists() else 0
    total = dir_bytes(store)
    fixed = tot["header_bytes"] + tot["hap_index_bytes"]
    out = {
        "store": str(store),
        "tile_size": meta["tile_size"],
        "block_size": meta["block_size"],
        "n_samples": len(meta["samples"]),
        "total_bytes": total,
        "chunks_bytes": sum(dir_bytes(store / c) for c in meta["contigs"])
        - callset
        - index
        - ilen
        - crc,
        "fixed_overhead_bytes": fixed,
        "fixed_overhead_per_chunk": fixed / max(tot["n_chunks"], 1),
        **tot,
        "callset_bytes": callset,
        "index_bytes": index,
        "ilen_prefix_bytes": ilen,
        "checksum_bytes": crc,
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
            "checksum_bytes",
            "meta_bytes",
        )
    )
    out["by_codec"] = by_codec
    if hot is not None:
        hot_total = dir_bytes(Path(hot))
        out["hot_total_bytes"] = hot_total
        out["whole_store_ratio"] = total / hot_total
        for d in by_codec.values():
            d["chunk_ratio"] = (
                d["stored_bytes"] / d["hot_bytes"] if d["hot_bytes"] else None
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
    p.add_argument("--hot", type=Path, default=None, help="pre-compress store")
    a = p.parse_args(argv)
    rep = report(a.store, a.svar2, a.hot)
    print(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    main()
