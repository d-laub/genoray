"""Cold-storage codec sizes for SVAR3 chunks (spec 2026-12-17-svar3-hapdict).

Two inputs, one report:

1. A real SVAR3 store: every chunk of `chunks.bin` compressed whole and per
   section (site tables vs carrier sections), with zstd and xz. This is the
   "general compression over the hot layout" option: decode = decompress, then
   the unchanged SV3C reader.
2. The same VCF re-encoded as byte streams for transforms the hot layout does
   not have, then zstd'd, per (tile x block) chunk:
     pbwt    per site the run lengths of the column in PBWT order, LEB128
             varints. No checkpoints: a cold chunk is decoded whole, from the
             identity order at the chunk start.
     dict    hap-dictionary windows of S sites (hapdict_cost.py): pattern-id
             rows as u8/u16, then each pattern as (count, local indices) u8.
Carrier calls only (the 1kGP panel has no no-calls).

    pixi run python scripts/bench_svar3/cold_cost.py kgp.svar3 kgp22_5mb.bcf
"""

import argparse
import lzma
import struct
from pathlib import Path

import numpy as np
import zstandard
from hapdict_cost import load

SECTIONS = {"site_subidx": 40, "site_table": 48, "hap_index": 56, "hap_runs": 64}


def zst(b: bytes, level: int = 19) -> int:
    return len(zstandard.ZstdCompressor(level=level).compress(b)) if b else 0


def leb128(a: np.ndarray) -> bytes:
    out = bytearray()
    for v in a.tolist():
        while True:
            byte = v & 0x7F
            v >>= 7
            out.append(byte | (0x80 if v else 0))
            if not v:
                break
    return bytes(out)


def store_report(store: Path) -> int:
    contig = next(p for p in store.iterdir() if p.is_dir())
    data = (contig / "chunks.bin").read_bytes()
    off = np.fromfile(contig / "chunk_offset.bin", dtype="<u8")
    ln = np.fromfile(contig / "chunk_len.bin", dtype="<u4")
    raw = whole3 = whole19 = xz = 0
    sec_raw = dict.fromkeys(SECTIONS, 0)
    sec_z = dict.fromkeys(SECTIONS, 0)
    for o, n in zip(off.tolist(), ln.tolist()):
        if n == 0:
            continue
        c = data[o : o + n]
        raw += n
        whole3 += zst(c, 3)
        whole19 += zst(c)
        xz += len(lzma.compress(c, preset=9))
        for name, h in SECTIONS.items():
            so, sl = struct.unpack_from("<II", c, h)
            sec_raw[name] += sl
            sec_z[name] += zst(c[so : so + sl])
    print(f"real store chunks: {raw / 1e6:.2f} MB")
    print(
        f"  whole chunk  zstd-3 {whole3 / raw:.2f}x  zstd-19 {whole19 / raw:.2f}x"
        f"  xz-9 {xz / raw:.2f}x"
    )
    for name in SECTIONS:
        r = sec_raw[name]
        print(
            f"  {name:12s} {r / 1e6:6.2f} MB raw -> zstd-19 {sec_z[name] / 1e6:6.2f} MB"
            f" ({sec_z[name] / max(r, 1):.2f}x)"
        )
    other_raw = other_z = 0
    for f in sorted(store.rglob("*")):
        if f.is_file() and f.name != "chunks.bin":
            b = f.read_bytes()
            other_raw += len(b)
            other_z += zst(b)
    print(
        f"  other files  {other_raw / 1e6:6.2f} MB raw -> zstd-19 {other_z / 1e6:6.2f} MB"
        f" ({other_z / max(other_raw, 1):.2f}x)"
    )
    print(
        f"  whole store  {(raw + other_raw) / 1e6:6.2f} MB -> per-chunk zstd-19 + files"
        f" {(whole19 + other_z) / 1e6:6.2f} MB ({(whole19 + other_z) / (raw + other_raw):.2f}x)"
    )
    return sec_raw["hap_runs"] + sec_raw["hap_index"]


def pbwt_stream(X: np.ndarray) -> bytes:
    order = np.arange(X.shape[1])
    parts = []
    for row in X:
        y = row[order]
        cut = np.flatnonzero(y[1:] != y[:-1]) + 1
        runs = np.diff(np.concatenate(([0], cut, [len(y)])))
        parts.append(np.concatenate(([len(runs), int(y[0])], runs)))
        order = np.concatenate((order[~y], order[y]))
    return leb128(np.concatenate(parts))


def dict_stream(X: np.ndarray, s: int) -> bytes:
    ids, pats = [], []
    for k0 in range(0, len(X), s):
        w = X[k0 : k0 + s]
        packed = np.packbits(w.T, axis=1)
        _, first, inv = np.unique(
            packed, axis=0, return_index=True, return_inverse=True
        )
        empty = ~w.any(0)
        # ids in order of first appearance, 0 = empty pattern
        rank = np.empty(len(first), dtype=np.int64)
        rank[np.argsort(first)] = np.arange(len(first))
        pid = rank[inv.reshape(-1)] + 1
        if empty.any():
            e = pid[empty][0]
            pid = np.where(pid > e, pid - 1, pid)
            pid[empty] = 0
        ids.append(pid)
        for h in first[np.argsort(first)]:
            loc = np.flatnonzero(w[:, h])
            if len(loc):
                pats.append(np.concatenate(([len(loc)], loc)).astype(np.uint8))
    idm = np.stack(ids, axis=1)  # hap-major rows
    dt = np.uint8 if idm.max() < 256 else np.uint16
    return idm.astype(dt).tobytes() + b"".join(p.tobytes() for p in pats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("vcf", nargs="?", help="omit to report the store only")
    ap.add_argument("--tile-size", type=int, default=1_000_000)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--window", type=int, default=64)
    a = ap.parse_args()

    carrier_raw = store_report(a.store)
    if a.vcf is None:
        return
    pos, snp, G = load(a.vcf)
    pb_raw = pb_z = d_raw = d_z = 0
    tiles = pos // a.tile_size
    for t in np.unique(tiles):
        sel = np.flatnonzero(tiles == t)
        sel = sel[np.lexsort((pos[sel], ~snp[sel]))]
        for b0 in range(0, G.shape[1], a.block_size):
            X = G[sel, b0 : b0 + a.block_size]
            X = X[X.any(1)]
            if len(X) == 0:
                continue
            p = pbwt_stream(X)
            d = dict_stream(X, a.window)
            pb_raw += len(p)
            pb_z += zst(p)
            d_raw += len(d)
            d_z += zst(d)
    print(
        f"carrier sections of the real store (hap_index + hap_runs): {carrier_raw / 1e6:.2f} MB"
    )
    for name, r, z in (("pbwt", pb_raw, pb_z), (f"dict S={a.window}", d_raw, d_z)):
        print(
            f"  {name:10s} stream {r / 1e6:6.2f} MB -> zstd-19 {z / 1e6:6.2f} MB"
            f" ({z / carrier_raw:.2f}x of real carrier sections)"
        )


if __name__ == "__main__":
    main()
