"""Generate WGS-density biobank corpora for ``SparseVar3.from_svar2``, in two stages.

``sim`` simulates phased diploids and writes a PGEN (any size) or a bgzipped VCF
with INFO/FORMAT fields (small sizes). ``store`` converts that file with
genoray's own SVAR2 writer, so the store is what the writer produces::

    # 1. simulate (needs msprime, tskit, numba; not in the pixi env)
    uv run --no-project --with msprime --with tskit --with numba --with numpy \\
        python scripts/bench_svar3/svar2_corpus.py sim \\
        --n-samples 100000 --contig 22:3000000 --out DIR/w100k --jobs 8
    # 2. convert (needs genoray)
    pixi run --no-install -e py310 python scripts/bench_svar3/svar2_corpus.py \\
        store --prefix DIR/w100k --out DIR/w100k.svar2 --threads 8
    # 3. measure the finished store
    ... svar2_corpus.py stats --svar2 DIR/w100k.svar2 --sites DIR/w100k.sites.npz

What is modelled and what is assumed
------------------------------------
* Genealogies come from msprime (coalescent with recombination), so linkage
  between variants and haplotype sharing between people are model output, not
  independent draws. The demography is an ASSUMPTION: constant ``--anc-ne``,
  then exponential growth to ``--final-ne`` over ``--growth-gens``. The defaults
  were tuned by hand so that 1M samples give ~0.4-0.5 variants per bp and about
  1,500 non-reference genotypes per person per Mb. One panmictic population: no
  structure, relatedness, selection or gene conversion.
* With ``--sim-block`` a contig is a chain of independent genealogies, so there
  is no linkage across block borders (the big corpora use 250 kb blocks).
* ASSUMPTION: mutations follow JC69 at a uniform rate (no CpG or
  transition/transversion bias). Recurrent hits at one position with different
  bases become several records at that position.
* ASSUMPTION: a fraction ``--indel-frac`` of alternate alleles is turned into an
  indel (55% deletions). Lengths are 45% one base, 47% geometric (mean 4, at
  least 2), 7% uniform 14-60, 1% log-uniform 60-5000. Allele frequency does not
  depend on type or length.
* ASSUMPTION: ``--border-frac`` of the deletions within 2 kb before a 1 Mb tile
  border are lengthened to cross it. This over-represents crossers on purpose.
* ASSUMPTION: ``--overlay-frac`` of positions get an extra indel record carried
  by about half of the position's carriers, so one haplotype can hold a SNP and an
  indel at the same position. Records within a position are in random order.
* Field values (VCF only) are random and have no biological meaning.

``--density-scale`` thins (<1) or multiplies (>1) the mutation rate; this also
scales calls per person. Output is deterministic for a given argument set and
does not depend on ``--jobs``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

TILE = 1_000_000
BASES = np.frombuffer(b"ACGT", dtype=np.uint8)
SITES_PER_SHARD = 5000


# ---------------------------------------------------------------- simulation


def _simulate(a: argparse.Namespace, span: int, seed: int) -> Any:
    import msprime

    d = msprime.Demography()
    d.add_population(
        name="p",
        initial_size=a.final_ne,
        growth_rate=math.log(a.final_ne / a.anc_ne) / a.growth_gens,
    )
    d.add_population_parameters_change(
        time=a.growth_gens, population="p", initial_size=a.anc_ne, growth_rate=0
    )
    ts = msprime.sim_ancestry(
        samples=a.n_samples,
        ploidy=2,
        demography=d,
        sequence_length=span,
        recombination_rate=a.rho,
        random_seed=seed,
    )
    return msprime.sim_mutations(
        ts,
        rate=a.mu * a.density_scale,
        model=msprime.JC69(),
        discrete_genome=True,
        random_seed=seed + 1,
    )


def _sim_block(
    a: argparse.Namespace, span: int, seed: int, trees: str
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one block to `trees`; return its site positions and REF bases."""
    ts = _simulate(a, span, seed)
    ts.dump(trees)
    sites = ts.tables.sites
    return sites.position.astype(np.int64), sites.ancestral_state.view(np.uint8)


def _kernels() -> tuple[Any, Any]:
    """Compile the two hot loops: carriers of a site, and one PGEN record."""
    import numba as nb

    @nb.njit(cache=False)
    def carriers(nodes, states, anc, left_child, right_sib, state, stack, out):
        """Fill `out` with the haplotypes whose state differs from `anc`, sorted.

        `nodes`/`states` are the site's mutations, parents first. `state` must
        be all -1 and is reset on return. Returns (count, their states).
        """
        n = len(state)
        k = 0
        for m in range(len(nodes)):
            top = 1
            stack[0] = nodes[m]
            while top:
                top -= 1
                u = stack[top]
                if u < n:
                    if state[u] == -1:
                        out[k] = u
                        k += 1
                    state[u] = states[m]
                else:
                    c = left_child[u]
                    while c != -1:
                        stack[top] = c
                        top += 1
                        c = right_sib[c]
        if k > n // 50:
            k = 0
            for u in range(n):
                if state[u] != -1:
                    out[k] = u
                    k += 1
        else:
            out[:k].sort()
        st = np.empty(k, np.int8)
        j = 0
        for i in range(k):
            u = out[i]
            if state[u] != anc:
                out[j] = u
                st[j] = state[u]
                j += 1
            state[u] = -1
        return j, st[:j]

    @nb.njit(cache=False)
    def varint(buf, p, x):
        while x >= 128:
            buf[p] = (x & 127) | 128
            x >>= 7
            p += 1
        buf[p] = x
        return p + 1

    @nb.njit(cache=False)
    def encode(haps, n, buf):
        """One phased biallelic PGEN record; returns (record type, length)."""
        ids = np.empty(len(haps), np.int64)
        cat = np.empty(len(haps), np.uint8)
        swap = np.empty(len(haps), np.uint8)
        m = 0
        het = 0
        i = 0
        while i < len(haps):
            s = haps[i] >> 1
            ids[m] = s
            if i + 1 < len(haps) and (haps[i + 1] >> 1) == s:
                cat[m] = 2
                i += 2
            else:
                cat[m] = 1
                swap[het] = 1 - (haps[i] & 1)  # 1|0 is the "swapped" het
                het += 1
                i += 1
            m += 1
        p = 0
        if m > n // 8:  # dense 2-bit genotypes
            rtype = 0
            p = (n + 3) // 4
            buf[:p] = 0
            for j in range(m):
                buf[ids[j] >> 2] |= cat[j] << (2 * (ids[j] & 3))
        else:  # difflist against all hom-ref
            rtype = 4
            p = varint(buf, p, m)
            g = (m + 63) // 64
            w = 1
            while n >> (8 * w):
                w += 1
            for q in range(g):
                x = ids[q * 64]
                for b in range(w):
                    buf[p] = (x >> (8 * b)) & 255
                    p += 1
            sizes = p
            p += g - 1
            for j in range((m + 3) // 4):
                buf[p + j] = 0
            for j in range(m):
                buf[p + (j >> 2)] |= cat[j] << (2 * (j & 3))
            p += (m + 3) // 4
            for q in range(g):
                start = p
                for j in range(q * 64 + 1, min(m, q * 64 + 64)):
                    p = varint(buf, p, ids[j] - ids[j - 1])
                if q < g - 1:
                    buf[sizes + q] = p - start - 63
        if het:  # every het phased: bit 0 clear, then one swap bit per het
            rtype |= 16
            nb_ = (het + 1 + 7) // 8
            buf[p : p + nb_] = 0
            for j in range(het):
                buf[p + ((j + 1) >> 3)] |= swap[j] << ((j + 1) & 7)
            p += nb_
        return rtype, p

    return carriers, encode


def _indel_len(rng: np.random.Generator) -> int:
    u = rng.random()
    if u < 0.45:
        return 1
    if u < 0.92:
        return 1 + int(rng.geometric(1 / 3))
    if u < 0.99:
        return int(rng.integers(14, 61))
    return round(math.exp(rng.uniform(math.log(60), math.log(5000))))


def _indel(
    rng: np.random.Generator, pos: int, refseq: np.ndarray, border_frac: float
) -> tuple[bytes, bytes]:
    """A left-anchored pure insertion or deletion at `pos`."""
    n = _indel_len(rng)
    anchor = refseq[pos : pos + 1].tobytes()
    if rng.random() >= 0.55:
        return anchor, anchor + BASES[rng.integers(0, 4, n)].tobytes()
    to_border = TILE - pos % TILE
    if to_border <= 2000 and rng.random() < border_frac:
        n = to_border + int(rng.integers(0, 200))
    n = min(n, len(refseq) - pos - 1)
    if n < 1:  # last base of the contig: no room for a deletion
        return anchor, anchor + b"A"
    return refseq[pos : pos + n + 1].tobytes(), anchor


_W: dict[str, Any] = {}


def _load(trees: str, ref: str) -> None:
    """Load one simulated block into this worker, unless it is already there."""
    import tskit

    if _W.get("trees") == trees:
        return
    if "carriers" not in _W:
        _W["carriers"], _W["encode"] = _kernels()
    ts = tskit.load(trees)
    _W["trees"] = trees
    _W["ts"] = ts
    _W["ref"] = np.load(ref, mmap_mode="r")
    n = ts.num_samples
    _W["state"] = np.full(n, -1, np.int8)
    _W["stack"] = np.empty(ts.num_nodes, np.int32)
    _W["out"] = np.empty(n, np.int64)
    _W["buf"] = np.empty(n * 4 + 64, np.uint8)
    muts = ts.tables.mutations
    _W["mut_node"] = muts.node
    _W["mut_state"] = muts.derived_state.view(np.uint8)
    assert len(_W["mut_state"]) == ts.num_mutations
    _W["mut_off"] = np.searchsorted(muts.site, np.arange(ts.num_sites + 1))
    _W["pos"] = ts.tables.sites.position.astype(np.int64)


def _shard(job: tuple) -> tuple:
    trees, ref, offset, lo, hi, part, seed, opts = job
    _load(trees, ref)
    W = _W
    ts, refseq, enc, buf = W["ts"], W["ref"], W["encode"], W["buf"]
    n_ind = ts.num_samples // 2
    vcf = opts["format"] == "vcf"
    tree = ts.first() if lo == 0 else ts.at(W["pos"][lo])
    left, right = tree.left_child_array, tree.right_sib_array
    rtypes, lens, acs, poss, n_nonref, kinds = [], [], [], [], [], []
    text = []
    with open(part, "wb") as f:
        for s in range(lo, hi):
            local = int(W["pos"][s])
            if local >= tree.interval.right:
                while local >= tree.interval.right:
                    tree.next()
                left, right = tree.left_child_array, tree.right_sib_array
            pos = offset + local
            a, b = W["mut_off"][s], W["mut_off"][s + 1]
            anc = refseq[pos]
            k, st = W["carriers"](
                W["mut_node"][a:b],
                W["mut_state"][a:b].view(np.int8),
                np.int8(anc),
                left,
                right,
                W["state"],
                W["stack"],
                W["out"],
            )
            if k == 0:
                continue
            haps = W["out"][:k]
            rng = np.random.default_rng([seed, s])
            recs: dict[tuple[bytes, bytes], np.ndarray] = {}
            ref1 = bytes([anc])
            alts = [int(st[0])] if b - a == 1 else np.unique(st).tolist()
            for alt in alts:
                h = haps if len(alts) == 1 else haps[st == alt]
                atom = (ref1, bytes([alt]))
                if rng.random() < opts["indel_frac"]:
                    indel = _indel(rng, pos, refseq, opts["border_frac"])
                    atom = atom if indel in recs else indel
                recs[atom] = h
            if rng.random() < opts["overlay_frac"]:
                indel = _indel(rng, pos, refseq, opts["border_frac"])
                h = haps[rng.random(k) < 0.5]
                if indel not in recs and len(h):
                    recs[indel] = h
            items = list(recs.items())
            if len(items) > 1:
                items = [items[i] for i in rng.permutation(len(items))]
            for (r, alt_b), h in items:
                poss.append(pos)
                acs.append(len(h))
                dup = int(np.count_nonzero((h[1:] >> 1) == (h[:-1] >> 1)))
                n_nonref.append(len(h) - dup)
                kinds.append(len(alt_b) - len(r))
                if vcf:
                    f.write(_vcf_row(rng, opts["contig"], pos, r, alt_b, h, n_ind))
                else:
                    text.append(
                        b"%s\t%d\t.\t%s\t%s\n"
                        % (opts["contig"].encode(), pos + 1, r, alt_b)
                    )
                    rt, ln = enc(h, n_ind, buf)
                    rtypes.append(rt)
                    lens.append(ln)
                    f.write(buf[:ln])
    if not vcf:
        Path(part + ".pvar").write_bytes(b"".join(text))
    return (
        np.array(rtypes, np.uint8),
        np.array(lens, np.uint32),
        np.array(poss, np.int64),
        np.array(acs, np.int64),
        np.array(n_nonref, np.int64),
        np.array(kinds, np.int32),
    )


# ---------------------------------------------------------------- output files

VCF_FIELDS = (
    '##INFO=<ID=XF,Number=A,Type=Float,Description="random; ~5% missing">\n'
    '##INFO=<ID=XI,Number=1,Type=Integer,Description="random; ~5% missing">\n'
    '##INFO=<ID=XB,Number=0,Type=Flag,Description="random">\n'
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
    '##FORMAT=<ID=DS,Number=A,Type=Float,Description="random; ~2% missing">\n'
    '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="random; ~2% missing">\n'
)
_CELL = np.frombuffer(b"0|0:0.00:00\t", np.uint8)


def _vcf_row(
    rng: np.random.Generator,
    contig: str,
    pos: int,
    ref: bytes,
    alt: bytes,
    haps: np.ndarray,
    n: int,
) -> bytes:
    cells = np.tile(_CELL, (n, 1))
    cells[haps >> 1, (haps & 1) * 2] = ord("1")
    for i, hi in ((4, 2), (6, 10), (7, 10), (9, 6), (10, 10)):
        cells[:, i] = ord("0") + rng.integers(0, hi, n, dtype=np.uint8)
    miss = rng.random((n, 2)) < 0.02
    cells[miss[:, 0], 4] = ord(".")
    cells[miss[:, 0], 5:8] = 0
    cells[miss[:, 1], 9] = ord(".")
    cells[miss[:, 1], 10] = 0
    flat = cells.ravel()
    flat = flat[flat != 0]
    flat[-1] = ord("\n")
    xf = "." if rng.random() < 0.05 else f"{rng.random():.4f}"
    xi = "." if rng.random() < 0.05 else str(int(rng.integers(-300, 300)))
    info = f"XF={xf};XI={xi}" + (";XB" if rng.random() < 0.5 else "")
    head = (
        f"{contig}\t{pos + 1}\t.\t{ref.decode()}\t{alt.decode()}"
        f"\t.\t.\t{info}\tGT:DS:DP\t"
    )
    return head.encode() + flat.tobytes()


def _write_pgen(
    out: Path, parts: list[str], rtypes: np.ndarray, lens: np.ndarray, n: int
) -> None:
    """Assemble a variable-width PGEN (mode 0x10; 8-bit types, 4-byte lengths)."""
    m = len(rtypes)
    n_blocks = -(-m // 65536)
    data0 = 12 + 8 * n_blocks + 5 * m
    ends = np.concatenate([[0], np.cumsum(lens, dtype=np.uint64)])
    with open(out, "wb") as f:
        # header byte: type/length format 7, no allele counts, REFs not provisional
        f.write(b"\x6c\x1b\x10" + struct.pack("<IIB", m, n, 0x47))
        f.write((ends[: n_blocks * 65536 : 65536][:n_blocks] + data0).astype("<u8"))
        for b in range(n_blocks):
            sl = slice(b * 65536, (b + 1) * 65536)
            f.write(rtypes[sl].tobytes())
            f.write(lens[sl].astype("<u4").tobytes())
        assert f.tell() == data0
        for p in parts:
            with open(p, "rb") as g:
                shutil.copyfileobj(g, f, 1 << 24)


def sim(a: argparse.Namespace) -> None:
    out: Path = a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.mkdir()
    contigs = [(c.split(":")[0], int(c.split(":")[1])) for c in a.contig]
    parts: list[str] = []
    cols: list[list[np.ndarray]] = [[] for _ in range(6)]
    contig_of: list[np.ndarray] = []
    timing = {}
    pool = ProcessPoolExecutor(a.jobs)
    for ci, (name, span) in enumerate(contigs):
        t0 = time.perf_counter()
        step = a.sim_block or span
        blocks = [
            (off, min(step, span - off), a.seed + 1000 * ci + 10 * b)
            for b, off in enumerate(range(0, span, step))
        ]
        trees = [str(tmp / f"{ci}.{off}.trees") for off, _, _ in blocks]
        sims = [
            pool.submit(_sim_block, a, size, seed, t)
            for (_, size, seed), t in zip(blocks, trees, strict=True)
        ]
        refseq = BASES[
            np.random.default_rng([a.seed, ci, 7]).integers(0, 4, span)
        ].copy()
        opts = {
            "format": a.format,
            "contig": name,
            "indel_frac": a.indel_frac,
            "border_frac": a.border_frac,
            "overlay_frac": a.overlay_frac,
        }
        ref = str(tmp / f"{ci}.ref.npy")
        jobs = []
        for (off, _, seed), t, fut in zip(blocks, trees, sims, strict=True):
            site_pos, anc = fut.result()
            refseq[off + site_pos] = anc
            n = len(site_pos)
            for lo in range(0, n, SITES_PER_SHARD):
                part = str(tmp / f"{ci}.{off}.{lo:010d}")
                hi = min(lo + SITES_PER_SHARD, n)
                jobs.append((t, ref, off, lo, hi, part, seed + 2, opts))
        np.save(ref, refseq)
        t1 = time.perf_counter()
        for job, r in zip(jobs, pool.map(_shard, jobs), strict=True):
            parts.append(job[5])
            for c, x in zip(cols, r, strict=True):
                c.append(x)
            contig_of.append(np.full(len(r[2]), ci, np.int16))
        timing[name] = [round(t1 - t0, 1), round(time.perf_counter() - t1, 1)]
    pool.shutdown()
    rtypes, lens, pos, ac, nonref, ilen = (np.concatenate(c) for c in cols)
    n = a.n_samples
    hdr_contigs = "".join(f"##contig=<ID={c},length={s}>\n" for c, s in contigs)
    if a.format == "vcf":
        hdr = (
            "##fileformat=VCFv4.2\n" + hdr_contigs + VCF_FIELDS
            + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
            + "\t".join(f"s{i}" for i in range(n)) + "\n"
        )  # fmt: skip
        vcf = out.with_name(out.name + ".vcf.gz")
        with open(vcf, "wb") as f:
            p = subprocess.Popen(
                ["bgzip", "-l", "1", "-@", str(a.jobs), "-c"],
                stdin=subprocess.PIPE,
                stdout=f,
            )
            assert p.stdin is not None
            p.stdin.write(hdr.encode())
            for part in parts:
                with open(part, "rb") as g:
                    shutil.copyfileobj(g, p.stdin, 1 << 24)
            p.stdin.close()
            if p.wait():
                raise RuntimeError("bgzip failed")
        subprocess.run(["tabix", "-C", "-p", "vcf", str(vcf)], check=True)
    else:
        _write_pgen(out.with_name(out.name + ".pgen"), parts, rtypes, lens, n)
        with open(out.with_name(out.name + ".pvar"), "wb") as f:
            f.write((hdr_contigs + "#CHROM\tPOS\tID\tREF\tALT\n").encode())
            for part in parts:
                f.write(Path(part + ".pvar").read_bytes())
        psam = "#IID\tSEX\n" + "".join(f"s{i}\tNA\n" for i in range(n))
        out.with_name(out.name + ".psam").write_text(psam)
    np.savez(
        out.with_name(out.name + ".sites.npz"),
        contig=np.concatenate(contig_of),
        pos=pos,
        ac=ac,
        n_nonref=nonref,
        ilen=ilen,
    )
    shutil.rmtree(tmp)
    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    rec = {"args": args, "sim_write_s": timing, "n_records": len(pos)}
    out.with_name(out.name + ".sim.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


# ---------------------------------------------------------------- store + stats


def store(a: argparse.Namespace) -> None:
    from genoray import FormatField, InfoField, SparseVar2

    pre: Path = a.prefix
    vcf = pre.with_name(pre.name + ".vcf.gz")
    t0 = time.perf_counter()
    if vcf.exists():
        fields: dict[str, Any] = {}
        if not a.no_fields:
            fields = {
                # XF/XI/DP keep a missing sentinel; DS fills missing values
                "info_fields": [InfoField("XF"), InfoField("XI"), InfoField("XB")],
                "format_fields": [
                    FormatField("DS", default=0.0),
                    FormatField("DP", dtype="u8"),
                ],
            }
        SparseVar2.from_vcf(
            a.out,
            vcf,
            no_reference=True,
            threads=a.threads,
            max_mem=a.max_mem,
            **fields,
        )
    else:
        SparseVar2.from_pgen(
            a.out,
            pre.with_name(pre.name + ".pgen"),
            no_reference=True,
            threads=a.threads,
            max_mem=a.max_mem,
        )
    print(json.dumps({"store": str(a.out), "s": round(time.perf_counter() - t0, 1)}))


def stats(a: argparse.Namespace) -> None:
    """Statistics of the simulated records plus row counts read from the store."""
    meta = json.loads((a.svar2 / "meta.json").read_text())
    z = np.load(a.sites)
    n = len(meta["samples"])
    contig, pos, ac, ilen = z["contig"], z["pos"], z["ac"], z["ilen"]
    af = ac / (2 * n)
    res: dict[str, Any] = {"n_samples": n, "contigs": meta["contigs"]}
    span = 0.0
    vk = {"snp": 0, "indel": 0}
    dense = {"snp": 0, "indel": 0}
    for ci, c in enumerate(meta["contigs"]):
        span += float(np.ptp(pos[contig == ci]) + 1) / 1e6
        d = a.svar2 / c
        for k in ("snp", "indel"):
            vk[k] += (d / "var_key" / k / "positions.bin").stat().st_size // 4
            p = d / "dense" / k / "positions.bin"
            dense[k] += p.stat().st_size // 4 if p.exists() else 0
    key = contig.astype(np.int64) << 40 | pos
    _, per_pos = np.unique(key, return_counts=True)
    dele = ilen < 0
    cross = dele & (pos // TILE != (pos - ilen) // TILE)
    res |= {
        "span_mb": round(span, 3),
        "sites": len(pos),
        "sites_per_mb": round(len(pos) / span),
        "distinct_positions": len(per_pos),
        "positions_with_2plus_alleles": int((per_pos > 1).sum()),
        "singleton_share": round(float((ac == 1).mean()), 4),
        "af_le_1e-4_share": round(float((af <= 1e-4).mean()), 4),
        "af_ge_1pct_per_mb": round(float((af >= 0.01).sum()) / span),
        "nonref_genotypes_per_person_per_mb": round(float(z["n_nonref"].sum()) / n / span),
        "alt_haplotype_entries_per_person_per_mb": round(float(ac.sum()) / n / span),
        "indel_share": round(float((ilen != 0).mean()), 4),
        "insertions": int((ilen > 0).sum()),
        "insertions_alt_gt_13": int((ilen > 12).sum()),
        "deletions": int(dele.sum()),
        "tile_crossing_deletions": int(cross.sum()),
        "max_del": int(-ilen.min()),
        "var_key_calls": vk,
        "dense_rows": dense,
        "store_bytes": sum(f.stat().st_size for f in a.svar2.rglob("*") if f.is_file()),
    }  # fmt: skip
    print(json.dumps(res, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("sim", help="simulate a PGEN or VCF")
    s.add_argument("--n-samples", type=int, required=True)
    s.add_argument("--contig", action="append", required=True, metavar="NAME:SPAN_BP")
    s.add_argument("--out", type=Path, required=True, help="output path prefix")
    s.add_argument("--format", choices=["pgen", "vcf"], default="pgen")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument(
        "--sim-block",
        type=int,
        default=0,
        help="simulate independent genealogies per this many bp, in parallel "
        "(0: one per contig, which gets slow above ~1 Mb at 100k samples)",
    )
    s.add_argument("--density-scale", type=float, default=1.0)
    s.add_argument("--indel-frac", type=float, default=0.12)
    s.add_argument("--border-frac", type=float, default=0.3)
    s.add_argument("--overlay-frac", type=float, default=0.005)
    s.add_argument("--anc-ne", type=float, default=20_000)
    s.add_argument("--final-ne", type=float, default=7e6)
    s.add_argument("--growth-gens", type=float, default=150)
    s.add_argument("--mu", type=float, default=1.29e-8)
    s.add_argument("--rho", type=float, default=1e-8)
    s.add_argument(
        "--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    )
    s.set_defaults(fn=sim)
    s = sub.add_parser("store", help="write the SVAR2 store")
    s.add_argument("--prefix", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--threads", type=int, default=None)
    s.add_argument("--max-mem", default=None)
    s.add_argument("--no-fields", action="store_true")
    s.set_defaults(fn=store)
    s = sub.add_parser("stats", help="print corpus statistics as JSON")
    s.add_argument("--svar2", type=Path, required=True)
    s.add_argument("--sites", type=Path, required=True)
    s.set_defaults(fn=stats)
    a = p.parse_args()
    fn = a.fn
    del a.fn
    fn(a)


if __name__ == "__main__":
    main()
