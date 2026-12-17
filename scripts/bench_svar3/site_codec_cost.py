"""Cold site codecs for sparse (somatic-like) SVAR3 stores (spec 2026-12-17-svar3-cold).

Decodes every call of one contig from an SVAR3 store and re-encodes each
(tile x block) chunk's sites and carriers as zstd'd columns, three ways:

    site      per chunk: site pos deltas, allele codes, carrier counts and
              carrier hap ids, each a varint column (pos and alleles repeated
              in every chunk, as the hot site_table does)
    ref       as site, but a site is a delta into the contig's site list
              (stored once: pos deltas + allele codes), not pos + allele
    hap       per hap: call count, then per call a delta into the site list

The contig site list (`ref`/`hap`) is counted once. Allele code: SNP base
(1 byte), or zigzag ilen + ALT bytes for indels. Compare with the store's
chunk + callset bytes, raw and per-chunk zstd (cold_cost.py).

    pixi run python scripts/bench_svar3/site_codec_cost.py gdc22.svar3 chr22
"""

import argparse

import numpy as np
import polars as pl
import zstandard

import genoray


def zst(b: bytes) -> int:
    return len(zstandard.ZstdCompressor(level=19).compress(b)) if b else 0


def varint(a: np.ndarray) -> bytes:
    """LEB128 of non-negative ints, vectorized over up to 5 bytes."""
    a = np.asarray(a, dtype=np.uint64)
    n = np.ones(len(a), dtype=np.int64)
    for k in range(1, 10):
        n += a >= np.uint64(1 << (7 * k))
    out = np.zeros(int(n.sum()), dtype=np.uint8)
    starts = np.concatenate(([0], np.cumsum(n)[:-1]))
    for k in range(int(n.max(initial=0))):
        m = n > k
        byte = (a[m] >> np.uint64(7 * k)) & np.uint64(0x7F)
        cont = (n[m] > k + 1).astype(np.uint8) << 7
        out[starts[m] + k] = byte.astype(np.uint8) | cont
    return out.tobytes()


def zigzag(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.int64)
    return ((a << 1) ^ (a >> 63)).astype(np.uint64)


def allele_bytes(df: pl.DataFrame) -> bytes:
    snp = df["ilen"].to_numpy() == 0
    head = varint(zigzag(df["ilen"].to_numpy()[~snp]))
    body = b"".join(df["allele"].to_list())
    return head + body


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("store")
    ap.add_argument("contig")
    a = ap.parse_args()

    sv = genoray.SparseVar3(a.store)
    r = sv.decode(a.contig, [(0, 2**31 - 1)])
    pos = r["pos"]
    n_haps = sv.n_samples * sv.ploidy
    hap = np.repeat(np.arange(n_haps), np.diff(pos.offsets))
    al = r["allele"]
    calls = pl.DataFrame(
        {
            "pos": pos.data,
            "ilen": r["ilen"].data,
            "allele": _alleles(al),
            "hap": hap,
        }
    )
    tile, block = sv.tile_size, sv.block_size
    sites = (
        calls.select("pos", "ilen", "allele")
        .unique()
        .sort("pos", "ilen", "allele")
        .with_row_index("sid")
    )
    calls = calls.join(sites, on=["pos", "ilen", "allele"], how="left").with_columns(
        tile=pl.col("pos") // tile, blk=pl.col("hap") // block
    )
    print(f"calls={len(calls):,} sites={len(sites):,} haps={n_haps:,}")

    site_list = zst(varint(np.diff(sites["pos"].to_numpy(), prepend=0))) + zst(
        allele_bytes(sites)
    )
    tot = {"site": 0, "ref": site_list, "hap": site_list}
    for (_, _), g in calls.group_by("tile", "blk"):
        g = g.sort("sid", "hap")
        cs = g.group_by("sid", maintain_order=True).agg(
            pl.col("pos", "ilen", "allele").first(), n=pl.len()
        )
        local = (g["hap"].to_numpy() % block).astype(np.uint64)
        hap_col = zst(varint(local))
        n_col = zst(varint(cs["n"].to_numpy()))
        tot["site"] += (
            zst(varint(np.diff(cs["pos"].to_numpy(), prepend=0)))
            + zst(allele_bytes(cs))
            + n_col
            + hap_col
        )
        tot["ref"] += (
            zst(varint(np.diff(cs["sid"].to_numpy(), prepend=0))) + n_col + hap_col
        )
        h = g.sort("hap", "sid")
        cnt = np.bincount(h["hap"].to_numpy() % block, minlength=block)
        sid = h["sid"].to_numpy().astype(np.int64)
        first = np.concatenate(([0], np.cumsum(cnt)[:-1]))[cnt > 0]
        d = np.diff(sid, prepend=0)
        d[first] = sid[first]
        tot["hap"] += zst(varint(cnt)) + zst(varint(d))
    print(f"  contig site list (in ref and hap) {site_list / 1e6:.2f} MB")
    for k, v in tot.items():
        print(f"  {k:5s} {v / 1e6:7.2f} MB")


def _alleles(al) -> list[bytes]:
    """Per-call ALT bytes (string offsets live on the layout)."""
    raw = np.asarray(al.data).tobytes()
    off = np.asarray(al._layout.str_offsets)
    return [raw[s:e] for s, e in zip(off[:-1].tolist(), off[1:].tolist())]


if __name__ == "__main__":
    main()
