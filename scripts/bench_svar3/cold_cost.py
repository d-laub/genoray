"""Cold-storage codec sizes for SVAR3 chunks (spec 2026-12-17-svar3-cold-design).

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
Carrier calls only (the 1kGP panel has no no-calls).

    pixi run python scripts/bench_svar3/cold_cost.py kgp.svar3 kgp22_5mb.bcf

`--trained-dict COLD_STORE` instead measures a per-contig trained zstd
dictionary (cold spec 5.5) on STORE (hot) and COLD_STORE (its `compress`
output): Z inputs are the hot chunks, H inputs the raw columns inside the H
chunks. Reports, per contig, untrained vs dictionary level-19 bytes, in-sample
and 2-fold held-out (train on even chunks, test on odd, and back), with the
dictionary's own size counted:

    pixi run python scripts/bench_svar3/cold_cost.py hot.svar3 --trained-dict cold.svar3
"""

import argparse
import lzma
import struct
from pathlib import Path

import numpy as np
import zstandard
from cyvcf2 import VCF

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


def load(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Biallelic VCF/BCF -> (0-based positions, is_snp, carriers[site, hap])."""
    pos, snp, rows = [], [], []
    vcf = VCF(path)
    n_haps = 2 * len(vcf.samples)
    for v in vcf:
        if len(v.ALT) != 1:
            raise ValueError(
                f"multi-allelic record at {v.CHROM}:{v.POS}; split it first"
            )
        g = v.genotype.array()[:, :2]
        pos.append(v.POS - 1)
        snp.append(len(v.REF) == 1 and len(v.ALT[0]) == 1)
        rows.append(np.packbits((g == 1).reshape(-1)))
    carriers = np.unpackbits(np.stack(rows), axis=1, count=n_haps).astype(bool)
    return np.asarray(pos), np.asarray(snp), carriers


def _varint(b: bytes, i: int) -> tuple[int, int]:
    v = sh = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << sh
        if not c & 0x80:
            return v, i
        sh += 7


def h_columns(stored: bytes) -> list[bytes]:
    """The raw (pre-zstd) columns of one stored H chunk (cold_h.rs `pack`)."""
    flags, i = stored[0], 1
    n = []
    for _ in range(5):
        v, i = _varint(stored, i)
        n.append(v)
    n_cols = 2 + (flags & 1) + n[4] + 1
    lens = []
    for _ in range(n_cols):
        r, i = _varint(stored, i)
        c, i = _varint(stored, i)
        lens.append((r, c))
    d = zstandard.ZstdDecompressor()
    cols = []
    for r, c in lens:
        cols.append(
            d.decompress(stored[i : i + c], max_output_size=max(r, 1)) if r else b""
        )
        i += c
    return cols


def _dict_sizes(samples: list[bytes], test: list[bytes], size: int, level: int):
    """(untrained bytes, dictionary-coded bytes) of `test`, dict trained on `samples`."""
    plain = zstandard.ZstdCompressor(level=level)
    base = sum(len(plain.compress(b)) for b in test)
    try:
        zd = zstandard.train_dictionary(size, samples, level=level)
    except zstandard.ZstdError as e:
        return base, None, str(e)
    c = zstandard.ZstdCompressor(level=level, dict_data=zd)
    return base, sum(len(c.compress(b)) for b in test), len(zd.as_bytes())


def trained_dict_report(hot: Path, cold: Path, level: int = 19) -> None:
    for cdir in sorted(p for p in cold.iterdir() if p.is_dir()):
        hdir = hot / cdir.name
        hbuf = np.memmap(hdir / "chunks.bin", np.uint8, "r")
        cbuf = np.memmap(cdir / "chunks.bin", np.uint8, "r")
        hoff = np.fromfile(hdir / "chunk_offset.bin", "<u8")
        hln = np.fromfile(hdir / "chunk_len.bin", "<u4")
        coff = np.fromfile(cdir / "chunk_offset.bin", "<u8")
        cln = np.fromfile(cdir / "chunk_len.bin", "<u4")
        codec = np.fromfile(cdir / "chunk_codec.bin", np.uint8)
        z_in = [
            bytes(hbuf[o : o + n]) for o, n in zip(hoff.tolist(), hln.tolist()) if n
        ]
        h_in: list[bytes] = []
        for o, n, c in zip(coff.tolist(), cln.tolist(), codec.tolist()):
            if n and c == 2:
                h_in.extend(x for x in h_columns(bytes(cbuf[o : o + n])) if x)
        print(f"{cdir.name}: {len(z_in)} hot chunks, {len(h_in)} H columns")
        for name, data in (("Z", z_in), ("H", h_in)):
            if len(data) < 8:
                print(f"  {name}: too few samples")
                continue
            for size in (16 << 10, 64 << 10, 112_640):
                base, ins, dsz = _dict_sizes(data, data, size, level)
                if ins is None:
                    print(f"  {name} dict {size >> 10} KiB: train failed ({dsz})")
                    continue
                even, odd = data[0::2], data[1::2]
                b1, h1, _ = _dict_sizes(even, odd, size, level)
                b2, h2, _ = _dict_sizes(odd, even, size, level)
                ho = (h1 or b1) + (h2 or b2)
                print(
                    f"  {name} dict {size >> 10:3d} KiB: untrained {base:>11,d}"
                    f"  in-sample {ins:>11,d} (+dict {dsz:,d}) save "
                    f"{1 - (ins + dsz) / base:6.1%}  held-out {ho:>11,d} vs "
                    f"{b1 + b2:,d} save {1 - (ho + dsz) / (b1 + b2):6.1%}"
                )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("--trained-dict", type=Path, metavar="COLD_STORE")
    ap.add_argument("vcf", nargs="?", help="omit to report the store only")
    ap.add_argument("--tile-size", type=int, default=1_000_000)
    ap.add_argument("--block-size", type=int, default=1024)
    a = ap.parse_args()

    if a.trained_dict is not None:
        trained_dict_report(a.store, a.trained_dict)
        return
    carrier_raw = store_report(a.store)
    if a.vcf is None:
        return
    pos, snp, G = load(a.vcf)
    pb_raw = pb_z = 0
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
            pb_raw += len(p)
            pb_z += zst(p)
    print(
        f"carrier sections of the real store (hap_index + hap_runs): {carrier_raw / 1e6:.2f} MB"
    )
    for name, r, z in (("pbwt", pb_raw, pb_z),):
        print(
            f"  {name:10s} stream {r / 1e6:6.2f} MB -> zstd-19 {z / 1e6:6.2f} MB"
            f" ({z / carrier_raw:.2f}x of real carrier sections)"
        )


if __name__ == "__main__":
    main()
