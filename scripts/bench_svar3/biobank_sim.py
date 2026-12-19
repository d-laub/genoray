"""Simulate a biobank-scale phased genotype dataset (msprime) and write it as VCF.

A recent explosive-growth demography gives a biobank-like site frequency
spectrum (most variants are singletons/doubletons). The tree sequence is
simulated with msprime (binary infinite-sites-like mutations), then VCF rows
are rendered directly into byte buffers in parallel shards (tskit's VCF writer
is far too slow at millions of haplotypes), piped through ``bgzip`` and
concatenated, and indexed with ``tabix -C`` (CSI). Output is deterministic for
a given seed and argument set (independent of ``--jobs``).

Run with msprime/tskit/numpy available, e.g.::

    uv run --no-project --with msprime --with tskit --with numpy \\
        python scripts/bench_svar3/biobank_sim.py --n-samples 100000 \\
        --length 1000000 --out /data/vcf/n100k.vcf.gz

Requires ``bgzip``, ``tabix`` and ``bcftools`` (BCF only) on ``PATH``. Prints one JSON summary line.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CONTIG = "chr22"
BASES = np.frombuffer(b"ACGT", dtype=np.uint8)


def simulate(
    n_samples: int,
    length: int,
    seed: int,
    anc_ne: int,
    final_ne: float,
    growth_gens: float,
    mu: float,
    rho: float,
):
    """Simulate diploids with exponential growth over the last `growth_gens`."""
    import msprime

    rate = math.log(final_ne / anc_ne) / growth_gens
    demog = msprime.Demography()
    demog.add_population(name="pop", initial_size=final_ne, growth_rate=rate)
    demog.add_population_parameters_change(
        time=growth_gens, population="pop", initial_size=anc_ne, growth_rate=0
    )
    ts = msprime.sim_ancestry(
        samples=n_samples,
        ploidy=2,
        demography=demog,
        sequence_length=length,
        recombination_rate=rho,
        random_seed=seed,
    )
    return msprime.sim_mutations(
        ts,
        rate=mu,
        model=msprime.BinaryMutationModel(),
        discrete_genome=True,
        random_seed=seed + 1,
    )


def _shard(args: tuple) -> tuple[int, np.ndarray]:
    """Render sites [lo, hi) to a bgzipped part file; return (shard, ACs)."""
    import tskit

    trees_path, lo, hi, part, seed, missing, level = args
    ts = tskit.load(trees_path)
    n_hap = ts.num_samples
    n_ind = n_hap // 2
    sites = ts.tables.sites
    muts = ts.tables.mutations
    # One mutation per site is kept; recurrent sites are skipped entirely.
    mut_site = muts.site
    counts = np.bincount(mut_site, minlength=ts.num_sites)
    first_mut = np.full(ts.num_sites, -1, dtype=np.int64)
    first_mut[mut_site[::-1]] = np.arange(len(mut_site))[::-1]
    template = np.tile(np.frombuffer(b"0|0\t", dtype=np.uint8), n_ind)
    template[-1] = ord("\n")
    rng = np.random.default_rng([seed, lo])
    part_f = open(part, "wb")  # noqa: SIM115 -- closed after bgzip exits
    proc = subprocess.Popen(
        ["bgzip", "-l", str(level), "-@", "2", "-c"],
        stdin=subprocess.PIPE,
        stdout=part_f,
    )
    assert proc.stdin is not None
    acs: list[int] = []
    tree = ts.first()
    tree.seek(sites.position[lo])
    for s in range(lo, hi):
        if counts[s] != 1:
            continue
        pos = int(sites.position[s])
        tree.seek(pos)
        node = int(muts.node[first_mut[s]])
        carriers = np.asarray(list(tree.samples(node)), dtype=np.int64)
        acs.append(len(carriers))
        ref = BASES[(pos * 2654435761) % 4]
        alt = BASES[((pos * 2654435761) % 4 + 1 + (pos % 3)) % 4]
        row = template.copy()
        row[(carriers // 2) * 4 + (carriers % 2) * 2] = ord("1")
        if missing > 0:
            k = rng.binomial(n_ind, missing)
            if k:
                ind = rng.choice(n_ind, size=k, replace=False)
                row[ind * 4] = ord(".")
                row[ind * 4 + 2] = ord(".")
        head = f"{CONTIG}\t{pos + 1}\t.\t{chr(ref)}\t{chr(alt)}\t.\t.\t.\tGT\t"
        proc.stdin.write(head.encode())
        proc.stdin.write(row.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    part_f.close()
    if rc:
        raise RuntimeError("bgzip failed")
    return lo, np.asarray(acs, dtype=np.int64)


def write_vcf(
    ts, out: Path, jobs: int, seed: int, missing: float, level: int, tmp: Path
) -> np.ndarray:
    """Write `ts` as a bgzipped, phased, GT-only VCF; return per-site AC."""
    tmp.mkdir(parents=True, exist_ok=True)
    trees_path = str(tmp / "ts.trees")
    ts.dump(trees_path)
    n_ind = ts.num_samples // 2
    header = (
        "##fileformat=VCFv4.2\n"
        f"##contig=<ID={CONTIG},length={int(ts.sequence_length)}>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
        + "\t".join(f"s{i}" for i in range(n_ind))
        + "\n"
    )
    hdr = tmp / "header.vcf.gz"
    with open(hdr, "wb") as f:
        subprocess.run(
            ["bgzip", "-l", str(level), "-c"],
            input=header.encode(),
            stdout=f,
            check=True,
        )
    n_sites = ts.num_sites
    n_shards = max(1, min(jobs * 4, n_sites))
    edges = np.linspace(0, n_sites, n_shards + 1).astype(int)
    tasks = [
        (
            trees_path,
            int(a),
            int(b),
            str(tmp / f"part{i:05d}.vcf.gz"),
            seed,
            missing,
            level,
        )
        for i, (a, b) in enumerate(itertools.pairwise(edges.tolist()))
        if b > a
    ]
    with ProcessPoolExecutor(jobs) as ex:
        results = list(ex.map(_shard, tasks))
    with open(out, "wb") as fo:
        for p in [hdr, *(t[3] for t in tasks)]:
            with open(p, "rb") as fi:
                shutil.copyfileobj(fi, fo, 1 << 24)
    shutil.rmtree(tmp)
    return np.concatenate([r[1] for r in results])


def sfs_summary(ac: np.ndarray, n_hap: int) -> dict:
    """Frequency-spectrum fractions (AC counted on the alt/derived allele)."""
    af = ac / n_hap
    minor = np.minimum(af, 1 - af)
    return {
        "n_variants": len(ac),
        "pct_singleton_AC1": round(100 * float(np.mean(ac == 1)), 2),
        "pct_AF_le_0.01pct": round(100 * float(np.mean(af <= 1e-4)), 2),
        "pct_AF_gt_10pct": round(100 * float(np.mean(af > 0.1)), 2),
        "pct_MAF_le_0.01pct": round(100 * float(np.mean(minor <= 1e-4)), 2),
        "median_AC": float(np.median(ac)),
    }


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n-samples", type=int, required=True, help="diploid samples")
    p.add_argument("--length", type=int, default=1_000_000, help="bp simulated")
    p.add_argument("--out", type=Path, required=True, help="output .vcf.gz")
    p.add_argument("--bcf", action="store_true", help="also write <out>.bcf (+csi)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--mu", type=float, default=1.29e-8)
    p.add_argument("--rho", type=float, default=1e-8)
    p.add_argument("--anc-ne", type=int, default=10_000)
    p.add_argument("--final-ne", type=float, default=1e6, help="present-day Ne")
    p.add_argument("--growth-gens", type=float, default=200, help="growth duration")
    p.add_argument(
        "--missing-rate", type=float, default=0.0, help="per-call `.|.` rate"
    )
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    p.add_argument("--no-index", action="store_true", help="skip the .csi index")
    p.add_argument("--bgzip-level", type=int, default=1)
    p.add_argument("--tmp", type=Path, default=Path(os.environ.get("TMPDIR", "/tmp")))
    a = p.parse_args(argv)

    t0 = time.perf_counter()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ts = simulate(
        a.n_samples, a.length, a.seed, a.anc_ne, a.final_ne, a.growth_gens, a.mu, a.rho
    )
    t_sim = time.perf_counter() - t0
    ac = write_vcf(
        ts, a.out, a.jobs, a.seed, a.missing_rate, a.bgzip_level,
        a.tmp / f"biobank_sim_{a.out.name}",
    )  # fmt: skip
    t_write = time.perf_counter() - t0 - t_sim
    t_idx = time.perf_counter()
    if not a.no_index:
        # tabix only parses the first columns, far faster than bcftools index
        # on multi-megabyte rows.
        subprocess.run(["tabix", "-f", "-C", "-p", "vcf", str(a.out)], check=True)
    sizes = {"vcf_gz_bytes": a.out.stat().st_size}
    if a.bcf:
        bcf = a.out.with_name(a.out.name.removesuffix(".vcf.gz") + ".bcf")
        subprocess.run(
            ["bcftools", "view", "-Ob", "--threads", str(min(a.jobs, 32)), "-o", str(bcf), str(a.out)],
            check=True,
        )  # fmt: skip
        subprocess.run(["bcftools", "index", "-f", str(bcf)], check=True)
        sizes["bcf_bytes"] = bcf.stat().st_size
    rec = {
        "n_samples": a.n_samples,
        "length": a.length,
        "seed": a.seed,
        "final_ne": a.final_ne,
        "growth_gens": a.growth_gens,
        "missing_rate": a.missing_rate,
        **sfs_summary(ac, 2 * a.n_samples),
        **sizes,
        "sim_s": round(t_sim, 1),
        "write_s": round(t_write, 1),
        "index_s": round(time.perf_counter() - t_idx, 1),
        "total_s": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(rec), flush=True)
    return rec


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
