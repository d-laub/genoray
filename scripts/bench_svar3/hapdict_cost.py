"""Cost model for SVAR3 hap-dictionary chunks (spec 2026-12-17-svar3-hapdict).

Reads a biallelic VCF/BCF and, per (tile x block) chunk, compares the carrier
payload of today's SV3C v1 encoding against the hap-dictionary encoding at
several window sizes. Carrier calls only: no-calls are ignored (the 1kGP panel
has none). Bits are model bits, not bytes on disk: section heads, word
padding and the sparse-count field of dictionary patterns are left out.

    legacy  hap_runs (min(n_carrier * b_idx, B) per site, as route.rs)
            + hap_index (B + 1 prefix entries of bw(sc_tot + 1) bits)
            + one dense flag per site
    dict    per window k of S site indices (n_k sites, U_k distinct non-empty
            hap patterns; pattern id 0 = no call in the window):
              128-bit directory entry
              pid rows:      B * w_k, w_k = ceil(log2(U_k + 1)), 0 when U_k = 0
              pattern index: U_k * bw(window data bits + 1)
              patterns:      per pattern 1 mode bit + min(c * bw(n_k), n_k)
    best    per chunk, the cheapest of legacy and every S
    pbwt    positional BWT over the chunk's sites, haplotypes of the block:
              per site 1 flag + min(runs * bw(B + 1) + 1, B)
              + a B * bw(B) prefix-array checkpoint every K sites

--unphase drops phase from het calls before encoding: "canonical" puts the
ALT on the second haplotype (what an unphased 0/1 decodes to), "random" picks
the haplotype by a seeded coin flip.

Site order inside a chunk is the SNP class, then the indel class, each by
position (src/svar3/chunk.rs). Run from the pixi env (needs cyvcf2):

    pixi run python scripts/bench_svar3/hapdict_cost.py kgp22_5mb.bcf
"""

import argparse
from math import ceil, log2

import numpy as np
from cyvcf2 import VCF


def bw(n: int) -> int:
    return max(1, ceil(log2(max(n, 2))))


def load(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def legacy_bits(X: np.ndarray) -> int:
    n, b = X.shape
    cnt = X.sum(1)
    b_idx = bw(n)
    dense = cnt * b_idx > b
    sc_tot = int(cnt[~dense].sum())
    return int(np.where(dense, b, cnt * b_idx).sum()) + (b + 1) * bw(sc_tot + 1) + n


def dict_bits(X: np.ndarray, s: int) -> int:
    n, b = X.shape
    total = 0
    for k0 in range(0, n, s):
        w = X[k0 : k0 + s]
        nk = len(w)
        pats = np.unique(np.packbits(w.T, axis=1), axis=0)
        pc = np.unpackbits(pats, axis=1, count=nk).sum(1)
        pc = pc[pc > 0]
        u = len(pc)
        data = int((1 + np.minimum(pc * bw(nk), nk)).sum())
        w_k = 0 if u == 0 else ceil(log2(u + 1))
        total += 128 + b * w_k + u * bw(data + 1) + data
    return total


def unphase(G: np.ndarray, mode: str, seed: int) -> None:
    """Drop phase from het calls in place; haplotypes 2i, 2i+1 are sample i."""
    rng = np.random.default_rng(seed)
    for r0 in range(0, len(G), 4096):
        a, b = G[r0 : r0 + 4096, 0::2], G[r0 : r0 + 4096, 1::2]
        het = a != b
        flip = (
            het & (b == 0)
            if mode == "canonical"
            else het & rng.integers(0, 2, het.shape, dtype=bool)
        )
        a ^= flip
        b ^= flip


def pbwt_run_bits(X: np.ndarray) -> int:
    """Run-length PBWT columns, checkpoints excluded."""
    n, b = X.shape
    order = np.arange(b)
    total = 0
    rl = bw(b + 1)
    for j in range(n):
        y = X[j, order]
        runs = 1 + int(np.count_nonzero(y[1:] != y[:-1]))
        total += 1 + min(runs * rl + 1, b)
        order = np.concatenate((order[~y], order[y]))
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("vcf")
    ap.add_argument("--tile-size", type=int, default=1_000_000)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--windows", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    ap.add_argument("--pbwt-checkpoints", type=int, nargs="*", default=[])
    ap.add_argument("--unphase", choices=["canonical", "random"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    pos, snp, G = load(a.vcf)
    if a.unphase:
        unphase(G, a.unphase, a.seed)
    print(f"sites={len(pos)} haps={G.shape[1]}")
    legacy = 0
    best = 0
    per_s = dict.fromkeys(a.windows, 0)
    routed = dict.fromkeys(a.windows, 0)
    won = dict.fromkeys(a.windows, 0)
    pbwt = dict.fromkeys(a.pbwt_checkpoints, 0)
    n_chunks = 0
    tiles = pos // a.tile_size
    for t in np.unique(tiles):
        sel = np.flatnonzero(tiles == t)
        sel = sel[np.lexsort((pos[sel], ~snp[sel]))]
        for b0 in range(0, G.shape[1], a.block_size):
            X = G[sel, b0 : b0 + a.block_size]
            X = X[X.any(1)]
            if len(X) == 0:
                continue
            n_chunks += 1
            lb = legacy_bits(X)
            legacy += lb
            chunk_best = lb
            for s in a.windows:
                d = dict_bits(X, s)
                per_s[s] += d
                routed[s] += min(lb, d)
                won[s] += d < lb
                chunk_best = min(chunk_best, d)
            best += chunk_best
            if a.pbwt_checkpoints:
                p0 = pbwt_run_bits(X)
                for k in a.pbwt_checkpoints:
                    pbwt[k] += p0 + ceil(len(X) / k) * X.shape[1] * bw(X.shape[1])

    print(f"chunks={n_chunks}  legacy {legacy / 8e6:.2f} MB")
    for s in a.windows:
        print(
            f"S={s:4d}  dict {per_s[s] / 8e6:6.2f} MB ({per_s[s] / legacy:.2f}x)"
            f"  routed {routed[s] / 8e6:6.2f} MB ({routed[s] / legacy:.2f}x)"
            f"  dict chunks {won[s]}/{n_chunks}"
        )
    print(f"per-chunk best S: {best / 8e6:.2f} MB ({best / legacy:.2f}x)")
    for k in a.pbwt_checkpoints:
        print(
            f"PBWT, checkpoint every {k:4d} sites: {pbwt[k] / 8e6:6.2f} MB ({pbwt[k] / legacy:.2f}x)"
        )


if __name__ == "__main__":
    main()
