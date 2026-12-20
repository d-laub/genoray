"""PGEN decoder oracle: plink2 fixtures, pgenlib golden outputs, golden store manifests.

Generates synthetic VCFs (numpy, seeded), converts them with ``plink2``, then records
what the CURRENT pgenlib-backed code produces:

* ``<name>.golden.npz`` -- ``alleles (V, 2N) int32`` and ``phasepresent (V, N) bool`` from
  ``PgenReader.read_alleles_and_phasepresent_range``, ``dosages (V, N) float32`` from
  ``read_dosages_range`` (when the fixture has dosages), ``allele_counts (V,) uint32``
  (allele count per variant incl. REF, taken from the .pvar), and ``truth_*`` arrays from
  the VCF the fixture was built from. pgenlib's raw ``-9`` missing sentinel is KEPT.
* ``<name>.<svar2|svar3>.<variant>.manifest.json`` -- ``{relative path: sha256}`` of the
  stores written by ``from_pgen`` (the pgenlib path), after normalizing the fields that
  are proven volatile (see ``volatile.json``).
* ``<name>.header.json`` -- parsed PGEN header and record-type histograms.

pgenlib and plink2 are only RUN (black box); the header parser follows
/root/pgen-spec/spec.txt section 2.2.

Run: ``pixi run python tests/data/pgen_native/make_fixtures.py [fixture ...]``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "out"
MANIFESTS = HERE / "manifests"  # committed: the parity oracle
FIXTURE_SHA = HERE / "fixtures.sha256.json"  # committed
PARAMS = MANIFESTS / "params.json"  # committed
FIXTURE_SUFFIXES = (".pgen", ".pvar", ".zst", ".psam", ".bed", ".bim", ".fam")
SEED = 20261219
BASES = "ACGT"


# --------------------------------------------------------------------------- data model
@dataclass
class Data:
    """Truth for one fixture. ``gt`` is (V, N, 2) int32 with -1 = missing allele."""

    chrom: list[str]
    pos: np.ndarray  # (V,)
    ref: list[str]
    alts: list[list[str]]
    gt: np.ndarray
    phased: np.ndarray  # (V, N) bool; only meaningful where the call is a het
    samples: list[str]
    ds: np.ndarray | None = None  # (V, N) float, nan = absent
    hds: np.ndarray | None = None  # (V, N, 2) float, nan = absent

    @property
    def n_variants(self) -> int:
        return len(self.pos)

    @property
    def n_samples(self) -> int:
        return len(self.samples)


@dataclass
class Fixture:
    name: str
    build: "callable"
    mode: str = "pgen"  # pgen | vzs | bed | fixed
    dosage: str | None = None  # None | "DS" | "HDS"
    half_call: str = "r"
    plink_args: list[str] = field(default_factory=list)
    sep_dosage: bool = (
        False  # dosages live in a separate biallelic .dose.pgen (see FINDINGS)
    )
    note: str = ""


def sample_names(n: int) -> list[str]:
    return [f"S{i:05d}" for i in range(n)]


def make_alleles(n_alt: int, ref_base: str) -> list[str]:
    """``n_alt`` distinct, normalized ALT strings (SNVs, then anchor+kmer insertions)."""
    snvs = [b for b in BASES if b != ref_base]
    alts = snvs[:n_alt]
    k = 4
    i = 0
    while len(alts) < n_alt:
        kmer = "".join(BASES[(i >> (2 * j)) & 3] for j in range(k))
        alts.append(ref_base + kmer)
        i += 1
        if i == 4**k:
            k, i = k + 1, 0
    return alts


def site_layout(n_v: int, n_alts, rng, contigs=(("chr1", 1.0),)):
    chrom, pos, ref, alts = [], [], [], []
    start = 0
    for ci, (cname, frac) in enumerate(contigs):
        cnt = n_v - start if ci == len(contigs) - 1 else int(round(n_v * frac))
        p = 1000
        for _ in range(cnt):
            p += int(rng.integers(40, 80))
            chrom.append(cname)
            pos.append(p)
        start += cnt
    for i in range(n_v):
        r = BASES[int(rng.integers(0, 4))]
        na = n_alts(i) if callable(n_alts) else n_alts
        ref.append(r)
        alts.append(make_alleles(na, r))
    return chrom, np.asarray(pos, dtype=np.int64), ref, alts


def draw_haps(rng, n_v, n_hap, n_alts_per_v, concentrate=True):
    """(V, n_hap) allele indices; ALT1 dominant, higher ALTs rarer, per-variant freqs."""
    H = np.zeros((n_v, n_hap), dtype=np.int32)
    for v in range(n_v):
        a = int(n_alts_per_v[v])
        # allele frequency vector: REF/ALT1 take most mass, tail geometric
        w = rng.dirichlet(np.ones(a + 1) * (0.3 if concentrate else 1.0))
        # make half of the sites "rare higher alleles" (-> difflist patch sets) and
        # half "common higher alleles" (-> bitarray patch sets)
        if a > 1 and v % 2 == 0:
            w[2:] *= 0.05
            w /= w.sum()
        H[v] = rng.choice(a + 1, size=n_hap, p=w)
    return H


def build_data(
    rng,
    n_s,
    n_v,
    n_alts=1,
    phased="no",
    missing=0.0,
    contigs=None,
    half_frac=0.0,
    haps=None,
) -> Data:
    contigs = contigs or (("chr1", 1.0),)
    chrom, pos, ref, alts = site_layout(n_v, n_alts, rng, contigs)
    n_alt_v = np.array([len(a) for a in alts])
    if haps is None:
        if np.all(n_alt_v == 1):
            af = rng.beta(0.4, 1.2, size=n_v)[:, None]
            H = (rng.random((n_v, 2 * n_s)) < af).astype(np.int32)
        else:
            H = draw_haps(rng, n_v, 2 * n_s, n_alt_v)
    else:
        H = haps
    gt = H.reshape(n_v, n_s, 2).copy()
    # unphased calls: random allele order so the reader's ordering is observable
    swap = rng.random((n_v, n_s)) < 0.5
    ph = np.zeros((n_v, n_s), dtype=bool)
    if phased == "all":
        ph[:] = True
    elif phased == "mixed":
        mode = rng.integers(0, 3, size=n_v)  # 0 none, 1 all, 2 per-call
        ph = np.broadcast_to((mode == 1)[:, None], (n_v, n_s)).copy()
        ph |= (mode == 2)[:, None] & (rng.random((n_v, n_s)) < 0.5)
    unph = ~ph
    sw = swap & unph
    g0, g1 = gt[..., 0].copy(), gt[..., 1].copy()
    gt[..., 0] = np.where(sw, g1, g0)
    gt[..., 1] = np.where(sw, g0, g1)
    if missing:
        m = rng.random((n_v, n_s)) < missing
        gt[m] = -1
    if half_frac:
        hm = rng.random((n_v, n_s)) < half_frac
        which = rng.integers(0, 2, size=(n_v, n_s))
        for k in (0, 1):
            sel = hm & (which == k) & (gt[..., 0] >= 0)
            gt[..., k][sel] = -1
    return Data(chrom, pos, ref, alts, gt, ph, sample_names(n_s))


def add_dosage(rng, d: Data, kind: str, noisy=0.35, absent=0.1) -> None:
    n_alt = (d.gt > 0).sum(-1).astype(float)  # biallelic-style ALT dosage
    n_alt[(d.gt < 0).any(-1)] = np.nan
    if kind == "DS":
        noise = rng.uniform(-0.35, 0.35, size=n_alt.shape)
        noisy_mask = rng.random(n_alt.shape) < noisy
        ds = np.where(
            noisy_mask,
            np.clip(np.nan_to_num(n_alt, nan=1.0) + noise, 0, 2),
            np.nan_to_num(n_alt, nan=np.nan),
        )
        ds = np.round(ds, 3)
        # some calls have no dosage at all
        ds[rng.random(ds.shape) < absent] = np.nan
        d.ds = ds
    else:
        hap = (d.gt > 0).astype(float)
        hap[d.gt < 0] = np.nan
        noise = rng.uniform(-0.3, 0.3, size=hap.shape)
        noisy_mask = rng.random(hap.shape) < noisy
        hds = np.where(
            noisy_mask, np.clip(np.nan_to_num(hap, nan=0.5) + noise, 0, 1), hap
        )
        hds = np.round(hds, 3)
        hds[rng.random(hds.shape[:2]) < absent] = np.nan
        hds[np.isnan(hds).any(-1)] = np.nan
        d.hds = hds


def write_vcf(d: Data, path: Path, dosage: str | None) -> None:
    fmt = "GT" + (":DS" if dosage == "DS" else ":DS:HDS" if dosage == "HDS" else "")
    with open(path, "w") as f:
        f.write("##fileformat=VCFv4.2\n")
        for c in dict.fromkeys(d.chrom):
            f.write(f"##contig=<ID={c}>\n")
        f.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        if dosage == "DS":
            f.write('##FORMAT=<ID=DS,Number=1,Type=Float,Description="Dosage">\n')
        if dosage == "HDS":
            f.write('##FORMAT=<ID=DS,Number=1,Type=Float,Description="Dosage">\n')
            f.write(
                '##FORMAT=<ID=HDS,Number=2,Type=Float,Description="Haploid dosage">\n'
            )
        f.write(
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
            + "\t".join(d.samples)
            + "\n"
        )
        al = {i: str(i) for i in range(300)}
        al[-1] = "."
        for v in range(d.n_variants):
            cols = []
            for s in range(d.n_samples):
                a, b = int(d.gt[v, s, 0]), int(d.gt[v, s, 1])
                sep = "|" if d.phased[v, s] else "/"
                c = f"{al[a]}{sep}{al[b]}"
                if dosage == "DS":
                    x = d.ds[v, s]
                    c += ":" + ("." if np.isnan(x) else f"{x:g}")
                elif dosage == "HDS":
                    h = d.hds[v, s]
                    c += ":" + (
                        ".:."
                        if np.isnan(h[0])
                        else f"{h[0] + h[1]:g}:{h[0]:g},{h[1]:g}"
                    )
                cols.append(c)
            f.write(
                f"{d.chrom[v]}\t{d.pos[v]}\t.\t{d.ref[v]}\t{','.join(d.alts[v]) or '.'}\t.\t.\t.\t{fmt}\t"
                + "\t".join(cols)
                + "\n"
            )


# --------------------------------------------------------------------------- LD blocks
def ld_haps(rng, n_s, n_v, block=48, n_founders=3, noise=0.004, invert_frac=0.35):
    """Haplotype blocks: near-identical genotype columns, some near-inverted (type 3)."""
    n_hap = 2 * n_s
    H = np.zeros((n_v, n_hap), dtype=np.int32)
    v = 0
    while v < n_v:
        bl = min(block, n_v - v)
        fid = rng.integers(0, n_founders, size=n_hap)
        base = (
            rng.random((n_founders, 1)) < 0.5
        )  # founder alleles for this block's anchor
        fcols = rng.random((n_founders, bl)) < 0.5
        fcols[:, 0] = base[:, 0]
        # all variants in the block copy the anchor column (so LD refs stay close) ...
        for j in range(bl):
            col = fcols[fid, 0] if j == 0 else fcols[fid, 0]
            col = col.copy()
            if rng.random() < invert_frac and j > 0:
                col = ~col
            flip = rng.random(n_hap) < noise
            H[v + j] = (col ^ flip).astype(np.int32)
        v += bl
    return H


# --------------------------------------------------------------------------- fixtures
def fx_biallelic_unphased(rng):
    return build_data(rng, 200, 1500)


def fx_phased(rng):
    return build_data(rng, 200, 1500, phased="all")


def fx_mixed_phase(rng):
    return build_data(rng, 200, 1500, phased="mixed")


def fx_missing(rng):
    return build_data(rng, 200, 1500, phased="mixed", missing=0.05)


def fx_multiallelic(rng):
    d = build_data(
        rng, 200, 1200, n_alts=lambda i: 1 + (i * 7) % 6, phased="mixed", missing=0.02
    )
    return d


def fx_many_alleles(rng):
    d = build_data(
        rng,
        200,
        120,
        n_alts=lambda i: 254 if i % 40 == 7 else 20 if i % 2 == 0 else 3,
        phased="mixed",
        missing=0.01,
    )
    return d


def fx_dosage_ds(rng):
    d = build_data(rng, 200, 800, phased="mixed", missing=0.03)
    add_dosage(rng, d, "DS")
    return d


def fx_dosage_hds(rng):
    d = build_data(rng, 200, 800, phased="all", missing=0.03)
    add_dosage(rng, d, "HDS")
    return d


def fx_multiallelic_dosage(rng):
    # plink2 cannot write multiallelic dosages (FINDINGS.md), so the dosages come from a
    # separate biallelic .dose.pgen with the same samples and variant count.
    return build_data(
        rng, 100, 400, n_alts=lambda i: 1 + i % 4, phased="mixed", missing=0.02
    )


def fx_ld_blocks(rng):
    n_s, n_v = 200, 3000
    return build_data(rng, n_s, n_v, haps=ld_haps(rng, n_s, n_v))


def fx_tiny_n3(rng):
    return build_data(
        rng, 3, 600, n_alts=lambda i: 1 + i % 3, phased="mixed", missing=0.05
    )


def fx_single_sample(rng):
    return build_data(
        rng, 1, 400, n_alts=lambda i: 1 + i % 3, phased="mixed", missing=0.05
    )


def fx_single_sample_phased(rng):
    d = build_data(rng, 1, 400, phased="all", missing=0.05)
    add_dosage(rng, d, "HDS")
    return d


def fx_single_sample_dosage(rng):
    d = build_data(rng, 1, 400, phased="no", missing=0.05)
    add_dosage(rng, d, "DS", noisy=0.5)
    return d


def fx_n_257(rng):
    return build_data(
        rng, 257, 600, n_alts=lambda i: 1 + i % 3, phased="mixed", missing=0.02
    )


def fx_bed_mode(rng):
    return build_data(rng, 200, 600)


def fx_vzs(rng):
    return build_data(rng, 200, 600, phased="mixed", missing=0.02)


def fx_fixed_width(rng):
    return build_data(rng, 64, 400)


def fx_half_call_m(rng):
    return build_data(rng, 100, 500, phased="mixed", missing=0.02, half_frac=0.04)


def fx_half_call_r(rng):
    return build_data(rng, 100, 500, phased="mixed", missing=0.02, half_frac=0.04)


def fx_half_call_h(rng):
    return build_data(rng, 100, 500, phased="mixed", missing=0.02, half_frac=0.04)


def fx_writer_ver(rng):
    return build_data(
        rng, 100, 500, n_alts=lambda i: 1 + i % 3, phased="mixed", missing=0.02
    )


def fx_provref(rng):
    return build_data(rng, 100, 500, phased="no", missing=0.02)


def fx_monomorphic(rng):
    """All-REF / all-ALT / all-missing / singleton / ALT='.' sites -> record types 4-7 edge cases."""
    n_s, n_v = 50, 240
    d = build_data(rng, n_s, n_v)
    for v in range(n_v):
        k = v % 6
        if k == 0:
            d.gt[v] = 0
        elif k == 1:
            d.gt[v] = 1
        elif k == 2:
            d.gt[v] = -1
        elif k == 3:
            d.gt[v] = 0
            d.alts[v] = []
        elif k == 4:
            d.gt[v] = 0
            d.gt[v, int(rng.integers(0, n_s))] = (0, 1)
    return d


def fx_two_contigs(rng):
    n_s, n_v = 64, 70000
    haps = ld_haps(rng, n_s, n_v, block=64, noise=0.0004)
    return build_data(
        rng, n_s, n_v, contigs=(("chr1", 0.97), ("chr2", 0.03)), haps=haps
    )


FIXTURES = [
    Fixture("biallelic_unphased", fx_biallelic_unphased),
    Fixture("phased", fx_phased),
    Fixture("mixed_phase", fx_mixed_phase),
    Fixture("missing", fx_missing),
    Fixture("multiallelic", fx_multiallelic),
    Fixture("many_alleles", fx_many_alleles),
    Fixture("dosage_ds", fx_dosage_ds, dosage="DS"),
    Fixture("dosage_hds", fx_dosage_hds, dosage="HDS"),
    Fixture(
        "multiallelic_dosage", fx_multiallelic_dosage, dosage="DS", sep_dosage=True
    ),
    Fixture("ld_blocks", fx_ld_blocks),
    Fixture("tiny_n3", fx_tiny_n3),
    Fixture("single_sample", fx_single_sample, plink_args=["--vcf-allow-no-nonvar"]),
    Fixture(
        "single_sample_phased",
        fx_single_sample_phased,
        dosage="HDS",
        plink_args=["--vcf-allow-no-nonvar"],
    ),
    Fixture(
        "single_sample_dosage",
        fx_single_sample_dosage,
        dosage="DS",
        plink_args=["--vcf-allow-no-nonvar"],
    ),
    Fixture("n_257", fx_n_257),
    Fixture("bed_mode", fx_bed_mode, mode="bed"),
    Fixture("vzs", fx_vzs, mode="vzs"),
    Fixture("fixed_width", fx_fixed_width, mode="fixed"),
    Fixture("half_call_m", fx_half_call_m, half_call="m"),
    Fixture("half_call_r", fx_half_call_r, half_call="r"),
    Fixture("half_call_h", fx_half_call_h, half_call="h"),
    Fixture("monomorphic", fx_monomorphic, plink_args=["--vcf-allow-no-nonvar"]),
    Fixture("two_contigs", fx_two_contigs),
    Fixture("writer_ver", fx_writer_ver, mode="writer_ver"),
    Fixture("provref", fx_provref, mode="from_bed"),
]


def replace_dosage(fx: Fixture) -> Fixture:
    """The hardcall conversion of a separate-dosage fixture imports no dosages."""
    if not fx.sep_dosage:
        return fx
    from dataclasses import replace

    return replace(fx, dosage=None)


# --------------------------------------------------------------------------- plink2
# plink2's .pgen encoding depends on its workspace size (--memory, default: half of RAM), so a
# 1 TB pod and a 16 GB CI runner produce different bytes. Pin it so fixture hashes reproduce.
PLINK2_MEMORY_MB = "2000"


def run_plink2(fx: Fixture, vcf: Path, prefix: Path) -> tuple[bool, str]:
    cmd = ["plink2", "--vcf", str(vcf)]
    if fx.dosage:
        cmd.append(f"dosage={fx.dosage}")
    cmd += ["--vcf-half-call", fx.half_call, "--memory", PLINK2_MEMORY_MB]
    cmd += ["--out", str(prefix), "--threads", "1"]
    cmd += fx.plink_args
    if fx.mode == "bed":
        cmd += ["--make-bed"]
    elif fx.mode == "vzs":
        cmd += ["--make-pgen", "vzs"]
    elif fx.mode == "fixed":
        cmd += ["--make-pgen", "format=2"]
    elif fx.mode == "writer_ver":
        cmd += ["--make-pgen", "writer-ver"]
    elif fx.mode == "from_bed":
        # two steps: VCF -> .bed, then .bed -> .pgen (all REF alleles provisional)
        tmp = prefix.with_name(prefix.name + ".tmpbed")
        r = subprocess.run(
            [*cmd[: cmd.index("--out")], "--out", str(tmp), "--make-bed"],
            capture_output=True,
            text=True,
        )
        Path(str(tmp) + ".log").unlink(missing_ok=True)
        if r.returncode:
            return False, r.stdout + r.stderr
        cmd = [
            "plink2",
            "--bfile",
            str(tmp),
            "--make-pgen",
            "--out",
            str(prefix),
            "--threads",
            "1",
            "--memory",
            PLINK2_MEMORY_MB,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        for ext in (".bed", ".bim", ".fam"):
            Path(str(tmp) + ext).unlink(missing_ok=True)
        Path(str(prefix) + ".log").unlink(missing_ok=True)
        return r.returncode == 0, r.stdout + r.stderr
    else:
        cmd += ["--make-pgen"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    Path(str(prefix) + ".log").unlink(missing_ok=True)
    return r.returncode == 0, (r.stdout + r.stderr)


# --------------------------------------------------------------------------- header parse
def parse_header(path: Path, n_samples: int | None = None) -> dict:
    """Parse the .pgen header per spec 2.2 and return per-variant record-type bytes."""
    buf = path.read_bytes()
    assert buf[:2] == b"\x6c\x1b", "bad magic"
    mode = buf[2]
    info: dict = {"storage_mode": mode, "size": len(buf)}
    if mode == 0x01:
        info["note"] = "plink1 .bed; no header, no per-record types"
        return info
    if mode in (0x20, 0x21):
        info["note"] = "external index; header is 3 bytes"
        return info
    M, N = struct.unpack_from("<II", buf, 3)
    fb = buf[11]
    info.update(n_variants=M, n_samples=N, fmt_byte=fb)
    lo4 = fb & 15
    info["type_len_fmt"] = lo4
    info["allele_ct_bytes_code"] = (fb >> 4) & 3
    info["ref_prov_code"] = fb >> 6
    if mode in (0x02, 0x03, 0x04):
        t = {2: 0x00, 3: 0x40, 4: 0xC0}[mode]
        types = np.full(M, t, dtype=np.uint8)
    else:
        nblk = (M + 65535) // 65536
        offs = struct.unpack_from(f"<{nblk}Q", buf, 12)
        W = (N + 3) // 4
        types = np.zeros(M, dtype=np.uint8)
        fused = {
            8: (1, {0: 0x05, 1: 0x00}),
            9: (2, {0: 0x05, 1: 0x00, 2: 0x08, 3: 0x08}),
            10: (2, {0: 0x05, 1: 0x00, 2: 0x10, 3: 0x10}),
            11: (
                4,
                {
                    **{0: 0x05, 1: 0x00, 9: 0x10},
                    **{v: 0x08 for v in range(2, 8)},
                    **{v: 0x18 for v in range(10, 16)},
                },
            ),
            12: (2, {0: 0x05, 1: 0x00, 2: 0x45, 3: 0x40}),
            14: (
                4,
                {
                    0: 0x05,
                    1: 0x00,
                    3: 0x10,
                    4: 0x45,
                    5: 0x40,
                    12: 0xC5,
                    13: 0xC0,
                    15: 0xE0,
                },
            ),
        }
        # Header body per block (spec 2.2.5): types, lengths, [allele counts], [prov-REF bits].
        # Offsets in 12.. point at the variant RECORDS, so walk the body sequentially.
        pos = 12 + 8 * nblk
        ct_bytes = {0: 0, 1: 1, 2: 2, 3: 4}[
            (fb >> 4) & 3
        ]  # width map is an assumption; validated below
        for b in range(nblk):
            cnt = min(65536, M - b * 65536)
            if lo4 in fused:
                bits, mp = fused[lo4]
                len_bytes = 0
            else:
                bits, mp = (4 if lo4 < 4 else 8), None
                len_bytes = (lo4 & 3) + 1
            nbytes = (cnt * bits + 7) // 8
            raw = np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=pos)
            if bits == 8:
                vals = raw[:cnt].copy()
            elif bits == 4:
                vals = np.empty(2 * nbytes, dtype=np.uint8)
                vals[0::2], vals[1::2] = raw & 15, raw >> 4
                vals = vals[:cnt]
            elif bits == 2:
                vals = np.stack([(raw >> (2 * k)) & 3 for k in range(4)], 1).reshape(
                    -1
                )[:cnt]
            else:
                vals = np.unpackbits(raw, bitorder="little")[:cnt]
            if mp is not None:
                vals = np.array([mp[int(x)] for x in vals], dtype=np.uint8)
            types[b * 65536 : b * 65536 + cnt] = vals
            pos += nbytes + cnt * len_bytes + cnt * ct_bytes
            if (fb >> 6) == 3:
                pos += (cnt + 7) // 8
        info["fused"] = lo4 in fused
        info["W"] = W
        info["header_body_end"] = pos
        info["first_record_offset"] = int(offs[0])
        info["header_walk_consistent"] = (
            (pos == offs[0]) if mode == 0x10 else (pos <= offs[0])
        )
    info["types"] = types
    return info


def histograms(info: dict) -> dict:
    t = info.get("types")
    if t is None:
        return {}
    return {
        "main_rtype&7": dict(sorted(Counter((t & 7).tolist()).items())),
        "multiallelic(bit3)": int(((t >> 3) & 1).sum()),
        "phase(bit4)": int(((t >> 4) & 1).sum()),
        "dosage(bits5-6)": dict(sorted(Counter(((t >> 5) & 3).tolist()).items())),
        "phased_dosage(bit7)": int((t >> 7).sum()),
    }


# --------------------------------------------------------------------------- golden
def read_pvar_alts(prefix: Path, mode: str) -> tuple[list[str], list[int], list[str]]:
    """chrom, pos, alt-string per variant from .pvar / .pvar.zst / .bim."""

    if mode == "bed":
        text = (prefix.with_suffix(".bim")).read_text()
        rows = [ln.split("\t") for ln in text.splitlines()]
        return (
            [r[0] for r in rows],
            [int(r[3]) for r in rows],
            [r[4] for r in rows],
        )  # bim: A1 col 5
    p = (
        prefix.with_suffix(".pvar.zst")
        if mode == "vzs"
        else prefix.with_suffix(".pvar")
    )
    if mode == "vzs":
        raw = subprocess.run(
            ["zstd", "-dc", str(p)], capture_output=True, check=True
        ).stdout.decode()
    else:
        raw = p.read_text()
    rows = [ln.split("\t") for ln in raw.splitlines() if not ln.startswith("##")]
    hdr, rows = rows[0], rows[1:]
    ci = hdr.index("ALT")
    return [r[0] for r in rows], [int(r[1]) for r in rows], [r[ci] for r in rows]


def allele_offsets(alt_strs: list[str]) -> np.ndarray:
    n = np.array(
        [1 if a == "." else a.count(",") + 1 for a in alt_strs], dtype=np.uintp
    )
    off = np.zeros(len(n) + 1, dtype=np.uintp)
    np.cumsum(n + 1, out=off[1:])
    return off


def golden(
    fx: Fixture, prefix: Path, d: Data, alts: list[str], dose_pgen: Path | None = None
) -> dict:
    import pgenlib

    pgen = prefix.with_suffix(".bed" if fx.mode == "bed" else ".pgen")
    V, N = len(alts), d.n_samples
    off = allele_offsets(alts)
    multi = bool((np.diff(off.astype(np.int64)) > 2).any())
    kw = {"allele_idx_offsets": off} if multi else {}
    out: dict = {}
    r = pgenlib.PgenReader(bytes(pgen), N, **kw)
    assert r.get_variant_ct() == V
    al = np.empty((V, 2 * N), dtype=np.int32)
    ph = np.empty((V, N), dtype=np.bool_)
    r.read_alleles_and_phasepresent_range(0, V, al, ph)
    out["alleles"], out["phasepresent"] = al, ph
    out["allele_counts"] = (np.diff(off.astype(np.int64))).astype(np.uint32)
    # Dosages: stored ones for dosage fixtures; otherwise probe what pgenlib returns for a
    # file with no stored dosage (kept under dosages_probe, error text under dosage_error).
    key = "dosages" if fx.dosage else "dosages_probe"
    dr = (
        pgenlib.PgenReader(bytes(dose_pgen), N)
        if dose_pgen
        else pgenlib.PgenReader(bytes(pgen), N, **kw)
    )
    ds = np.empty((V, N), dtype=np.float32)
    try:
        dr.read_dosages_range(0, V, ds)
        out[key] = ds
    except Exception as e:  # recorded, not fatal
        out["dosage_error"] = repr(e)
    dr.close()
    out["truth_gt"] = d.gt.reshape(d.n_variants, 2 * N).astype(np.int32)
    out["truth_phased"] = d.phased
    if d.ds is not None:
        out["truth_ds"] = d.ds.astype(np.float32)
    if d.hds is not None:
        out["truth_hds"] = d.hds.astype(np.float32)
    return out


# --------------------------------------------------------------------------- findings probes
def kind_of(a: int, b: int) -> str:
    if a < 0 and b < 0:
        return "missing"
    if a < 0 or b < 0:
        return "half"
    if a == b:
        return "hom_ref" if a == 0 else "hom_alt1" if a == 1 else "hom_altk"
    lo, hi = min(a, b), max(a, b)
    if lo == 0:
        return "het_ref_alt1" if hi == 1 else "het_ref_altk"
    return "het_alt1_altk" if lo == 1 else "het_altx_alty"


def probe_phase_order(name: str, d: Data, g: dict) -> list[str]:
    obs = g["alleles"].reshape(d.n_variants, d.n_samples, 2)
    ph = g["phasepresent"]
    tab: Counter = Counter()
    gt = d.gt
    a, b = gt[..., 0], gt[..., 1]
    x, y = obs[..., 0], obs[..., 1]
    kinds = np.vectorize(kind_of)(a, b)
    for k in np.unique(kinds):
        for tp in (False, True):
            for order in ("asc", "desc", "eq"):
                sel = (kinds == k) & (d.phased == tp)
                sel &= (
                    (a < b)
                    if order == "asc"
                    else (a > b)
                    if order == "desc"
                    else (a == b)
                )
                if not sel.any():
                    continue
                same = (x == a) & (y == b)
                swapped = (x == b) & (y == a)
                miss = (x < 0) | (y < 0)
                rel = np.where(
                    same,
                    "same",
                    np.where(swapped, "swapped", np.where(miss, "missing", "other")),
                )
                for r_, q in zip(rel[sel], ph[sel]):
                    tab[
                        (
                            k,
                            "VCF-phased" if tp else "VCF-unphased",
                            order,
                            r_,
                            f"phasepresent={bool(q)}",
                        )
                    ] += 1
    lines = [
        f"[{name}] truth-kind | VCF phase | VCF order | observed vs VCF | phasepresent : count"
    ]
    lines += [
        f"  {k} | {tp} | {o} | {r} | {q} : {c}"
        for (k, tp, o, r, q), c in sorted(tab.items())
    ]
    return lines


def probe_dosage(name: str, d: Data, g: dict) -> list[str]:
    if "dosages" not in g:
        return [f"[{name}] dosages unavailable: {g.get('dosage_error')}"]
    obs = g["dosages"]
    alts = g["allele_counts"] - 1
    lines = [f"[{name}] dosage semantics (observed read_dosages_range)"]
    tab: Counter = Counter()
    gt = d.gt
    nalt_hc = (gt > 0).sum(-1).astype(float)
    miss_gt = (gt < 0).any(-1)
    if d.ds is not None:
        ds = d.ds
    else:
        ds = np.nansum(d.hds, -1)
        ds[np.isnan(d.hds[..., 0])] = np.nan
    for v in range(d.n_variants):
        multi = alts[v] > 1
        for s in range(d.n_samples):
            o = obs[v, s]
            t = ds[v, s]
            hc = nalt_hc[v, s]
            cat_in = "VCFdosage=NA" if np.isnan(t) else "VCFdosage=value"
            cat_gt = "GT missing" if miss_gt[v, s] else "GT called"
            if o == -9:
                rel = "-9(missing)"
            elif not np.isnan(t) and abs(o - t) < 2e-3:
                rel = "==VCF dosage"
            elif not miss_gt[v, s] and abs(o - hc) < 1e-6:
                rel = "==hardcall alt-allele count (non-REF copies)"
            elif not miss_gt[v, s] and abs(o - (gt[v, s] == 1).sum()) < 1e-6:
                rel = "==count of ALT1 copies"
            elif not np.isnan(t) and abs(o - t) < 0.01:
                rel = "~VCF dosage (quantised, |d|<0.01)"
            else:
                rel = "other"
            tab[("multiallelic" if multi else "biallelic", cat_in, cat_gt, rel)] += 1
    lines += [
        f"  {a} | {b} | {c} | {r} : {n}" for (a, b, c, r), n in sorted(tab.items())
    ]
    return lines


# --------------------------------------------------------------------------- stores
def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tree_files(root: Path) -> dict[str, Path]:
    return {str(p.relative_to(root)): p for p in sorted(root.rglob("*")) if p.is_file()}


def json_diff(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}" if path else k)
            else:
                out += json_diff(a[k], b[k], f"{path}.{k}" if path else k)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += json_diff(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [path]


def drop_key(obj, dotted: str):
    parts = dotted.replace("[", ".[").split(".")
    cur = obj
    for p in parts[:-1]:
        cur = cur[int(p[1:-1])] if p.startswith("[") else cur[p]
    last = parts[-1]
    if last.startswith("["):
        cur[int(last[1:-1])] = None
    else:
        cur.pop(last, None)


def write_store(
    kind: str, src: Path, out: Path, kw: dict, *, threads=None, max_mem=None, **extra
) -> None:
    """The pgenlib-path store write. Keep STORE_FIXED (recorded in params.json) in sync."""
    import genoray

    if kind == "svar2":
        genoray.SparseVar2.from_pgen(
            out,
            src,
            no_reference=True,
            overwrite=True,
            threads=threads,
            max_mem=max_mem,
            log_level="error",
            **kw,
            **extra,
        )
    else:
        genoray.SparseVar3.from_pgen(
            out,
            src,
            None,
            overwrite=True,
            threads=threads,
            max_mem=max_mem,
            log_level="error",
            **kw,
            **extra,
        )


def store_variants(
    fx: Fixture,
    d: Data,
    psam_ids: list[str],
    pos: list[int],
    chrom: list[str],
    dose_pgen: Path | None,
):
    from genoray._svar2_fields import DosageField

    c0 = chrom[0]
    ps = [p for c, p in zip(chrom, pos) if c == c0]
    lo, hi = min(ps), max(ps) + 1
    third = (hi - lo) // 3
    vs: dict[str, dict] = {
        "full": {},
        "subset": {"samples": list(reversed(psam_ids[::3]))},
        "region": {"regions": (c0, lo + third, lo + 2 * third)},
    }
    if fx.dosage:
        vs["dosage"] = {
            "dosages": [
                DosageField(
                    name="dosage", source=str(dose_pgen) if dose_pgen else "self"
                )
            ]
        }
    return vs


def run_stores(fx, d, src, psam_ids, pos, chrom, report, dose_pgen) -> dict:
    """Write every (format, variant) store 3x (A, A again, B elsewhere); return metadata."""
    vols: dict = {"files": set(), "json_keys": {}}
    done: list[tuple[str, str]] = []
    skipped: list[str] = []
    sdir = OUT / "stores" / fx.name
    shutil.rmtree(sdir, ignore_errors=True)
    for kind in ("svar2", "svar3"):
        for vname, kw in store_variants(fx, d, psam_ids, pos, chrom, dose_pgen).items():
            tag = f"{kind}.{vname}"
            a = sdir / tag
            try:
                write_store(kind, src, a, kw)
            except Exception as e:  # API rejects this combination: record, skip
                skipped.append(f"{fx.name} {tag}: {type(e).__name__}: {str(e)[:200]}")
                shutil.rmtree(a, ignore_errors=True)
                continue
            a2, b = (
                OUT / "scratch" / fx.name / f"{tag}.a2",
                OUT / "scratch" / f"{fx.name}_other_path" / tag,
            )
            write_store(kind, src, a2, kw)
            b.parent.mkdir(parents=True, exist_ok=True)
            write_store(kind, src, b, kw)
            fa, f2, fb = tree_files(a), tree_files(a2), tree_files(b)
            if set(fa) != set(f2) or set(fa) != set(fb):
                report.append(
                    f"!! {fx.name} {tag}: file SET differs between runs: {sorted(set(fa) ^ set(f2) | set(fa) ^ set(fb))}"
                )
            for rel in sorted(set(fa) & set(f2) & set(fb)):
                ba, b2, bb = (x[rel].read_bytes() for x in (fa, f2, fb))
                if ba == b2 == bb:
                    continue
                if rel.endswith(".json"):
                    ja, j2, jb = (json.loads(x) for x in (ba, b2, bb))
                    keys = sorted(set(json_diff(ja, j2)) | set(json_diff(ja, jb)))
                    vols["json_keys"].setdefault(rel, set()).update(keys)
                else:
                    vols["files"].add(rel)
            shutil.rmtree(a2.parent, ignore_errors=True)
            shutil.rmtree(b.parent, ignore_errors=True)
            done.append((kind, vname))
    return {"vol": vols, "done": done, "skipped": skipped}


def manifest_of(root: Path, volatile: dict) -> dict[str, str]:
    man = {}
    for rel, p in tree_files(root).items():
        if rel in volatile["files"]:
            continue
        raw = p.read_bytes()
        if rel in volatile["json_keys"]:
            obj = json.loads(raw)
            for k in volatile["json_keys"][rel]:
                drop_key(obj, k)
            raw = json.dumps(obj, sort_keys=True).encode()
        man[rel] = sha256(raw)
    return man


# What write_store passes besides store_variants()'s kwargs (recorded in params.json).
STORE_FIXED = {
    "overwrite": True,
    "threads": None,
    "max_mem": None,
    "log_level": "error",
}
DETERMINISM_FIXTURES = ("two_contigs", "multiallelic", "dosage_ds")


def store_params(fx: Fixture, variants: dict[str, dict]) -> dict:
    """JSON-able record of exactly what each store write was called with."""
    out: dict = {}
    for kind in ("svar2", "svar3"):
        for vname, kw in variants.items():
            rec: dict = {
                "samples": kw.get("samples"),
                "regions": list(kw["regions"]) if "regions" in kw else None,
                "dosages": [
                    {
                        "name": df.name,
                        "source": "self"
                        if df.source == "self"
                        else Path(df.source).name,
                        "dtype": df.dtype,
                        "default": df.default,
                    }
                    for df in kw.get("dosages", [])
                ]
                or None,
                "no_reference": kind == "svar2",
                "reference": None,
                **STORE_FIXED,
            }
            out[f"{kind}.{vname}"] = rec
    return out


def check_determinism(
    fx: Fixture, src: Path, variants: dict, volatile: dict
) -> list[str]:
    """Full stores under other thread counts / chunkings must match the committed manifest."""
    bad: list[str] = []
    configs = [
        {"threads": 1},
        {"threads": 4},
        {"threads": 1, "chunk_size": 64},
        {"threads": 4, "chunk_size": 64, "max_mem": "4GiB"},
    ]
    for kind in ("svar2", "svar3"):
        committed = json.loads(
            (MANIFESTS / f"{fx.name}.{kind}.full.manifest.json").read_text()
        )
        for cfg in configs:
            tmp = OUT / "scratch" / f"det_{fx.name}_{kind}"
            try:
                write_store(kind, src, tmp, variants["full"], **cfg)
            except Exception as e:
                bad.append(
                    f"{fx.name} {kind} {cfg}: REJECTED {type(e).__name__}: {str(e)[:150]}"
                )
                continue
            got = manifest_of(tmp, volatile)
            diff = sorted(
                k for k in set(got) | set(committed) if got.get(k) != committed.get(k)
            )
            print(
                f"   determinism {kind} {cfg}: {'OK' if not diff else 'DIFF ' + str(diff)}"
            )
            if diff:
                bad.append(f"{fx.name} {kind} {cfg}: DIFF {diff}")
            shutil.rmtree(tmp, ignore_errors=True)
    return bad


def write_manifests(fx: Fixture, done, volatile: dict) -> None:
    sdir = OUT / "stores" / fx.name
    for kind, vname in done:
        root = sdir / f"{kind}.{vname}"
        man = manifest_of(root, volatile)
        (MANIFESTS / f"{fx.name}.{kind}.{vname}.manifest.json").write_text(
            json.dumps(man, indent=1, sort_keys=True) + "\n"
        )


# --------------------------------------------------------------------------- main
def fixture_hashes(name: str) -> dict[str, str]:
    """sha256 of every plink2 output file of fixture ``name`` (incl. its .dose.* files)."""
    return {
        p.name: sha256(p.read_bytes())
        for p in sorted(OUT.glob(f"{name}.*"))
        if p.is_file() and p.name.endswith(FIXTURE_SUFFIXES)
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("fixtures", nargs="*", help="fixture names (default: all)")
    ap.add_argument(
        "--write-manifests",
        action="store_true",
        help="ALSO write the SVAR2/SVAR3 stores and re-bless manifests/, volatile.json "
        "and fixtures.sha256.json. Only on a commit that still has the pgenlib path.",
    )
    ap.add_argument(
        "--write-params",
        action="store_true",
        help="write manifests/params.json (store call arguments) without writing stores",
    )
    ap.add_argument(
        "--check-determinism",
        action="store_true",
        help="one-off: re-write full stores of a few fixtures with other threads/chunk_size/"
        "max_mem and compare to the committed manifests",
    )
    args = ap.parse_args()
    write_man = args.write_manifests
    plink_ver = subprocess.run(
        ["plink2", "--version"], capture_output=True, text=True
    ).stdout.strip()
    all_params: dict = {}
    det_bad: list[str] = []
    sel = set(args.fixtures)
    OUT.mkdir(exist_ok=True)
    committed_sha = json.loads(FIXTURE_SHA.read_text()) if FIXTURE_SHA.exists() else {}
    new_sha: dict[str, dict[str, str]] = {}
    drift: list[str] = []
    rng_root = np.random.SeedSequence(SEED)
    seeds = rng_root.spawn(len(FIXTURES))
    report: list[str] = []
    findings: list[str] = []
    skipped_all: list[str] = []
    vol_all: dict = {"files": set(), "json_keys": {}}
    done_all: dict[str, list] = {}
    for fx, ss in zip(FIXTURES, seeds):
        if sel and fx.name not in sel:
            continue
        print(f"== {fx.name}", flush=True)
        rng = np.random.default_rng(ss)
        d = fx.build(rng)
        vcf = OUT / f"{fx.name}.vcf"
        write_vcf(d, vcf, None if fx.sep_dosage else fx.dosage)
        dose_pgen = None
        if fx.sep_dosage:
            dd = Data(
                d.chrom,
                d.pos,
                d.ref,
                [a[:1] for a in d.alts],
                np.minimum(d.gt, 1),
                d.phased,
                d.samples,
            )
            add_dosage(rng, dd, "DS")
            d.ds = dd.ds
            dvcf = OUT / f"{fx.name}.dose.vcf"
            write_vcf(dd, dvcf, "DS")
            dfx = Fixture(fx.name + ".dose", None, dosage="DS", half_call=fx.half_call)
            okd, logd = run_plink2(dfx, dvcf, OUT / f"{fx.name}.dose")
            dvcf.unlink()
            assert okd, logd
            dose_pgen = OUT / f"{fx.name}.dose.pgen"
            for j in OUT.glob(f"{fx.name}.dose*.gvi"):
                j.unlink()
        prefix = OUT / fx.name
        ok, log = run_plink2(replace_dosage(fx), vcf, prefix)
        if not ok:
            msg = log.strip().splitlines()[-3:]
            print(f"   plink2 FAILED: {msg}")
            report.append(f"{fx.name}: plink2 failed: {' | '.join(msg)}")
            continue
        vcf.unlink()
        for junk in OUT.glob(f"{fx.name}*.gvi"):
            junk.unlink()
        new_sha[fx.name] = fixture_hashes(fx.name)
        if not write_man and new_sha[fx.name] != committed_sha.get(fx.name):
            drift.append(fx.name)
        pgen = prefix.with_suffix(".bed" if fx.mode == "bed" else ".pgen")
        info = parse_header(pgen)
        hist = histograms(info)
        meta = {k: v for k, v in info.items() if k != "types"}
        meta["histograms"] = hist
        (OUT / f"{fx.name}.header.json").write_text(
            json.dumps(meta, indent=1, sort_keys=True) + "\n"
        )
        print(
            f"   consistent={info.get('header_walk_consistent')} mode=0x{info['storage_mode']:02x} fmt={info.get('type_len_fmt')} M={info.get('n_variants')} N={info.get('n_samples')}"
        )
        for k, v in hist.items():
            print(f"   {k}: {v}")
        chrom_p, pos_p, alts = read_pvar_alts(prefix, fx.mode)
        n_alt_truth = [max(len(a), 1) for a in d.alts]
        n_alt_pvar = [1 if a == "." else a.count(",") + 1 for a in alts]
        if len(alts) != d.n_variants or n_alt_truth != n_alt_pvar:
            report.append(
                f"!! {fx.name}: pvar variants/ALT counts differ from VCF truth (plink2 dropped/changed): V {len(alts)} vs {d.n_variants}"
            )
            print("   !! pvar != truth")
        g = golden(fx, prefix, d, alts, dose_pgen)
        np.savez_compressed(
            OUT / f"{fx.name}.golden.npz",
            **{k: v for k, v in g.items() if isinstance(v, np.ndarray)},
        )
        if d.gt.shape[0] == g["alleles"].shape[0]:
            findings += probe_phase_order(fx.name, d, g)
        if "dosages_probe" in g or "dosage_error" in g:
            findings.append(
                f"[{fx.name}] dosage probe on a file with NO stored dosage: "
                + (
                    g.get("dosage_error")
                    or f"returned; unique values {np.unique(g['dosages_probe'])[:10].tolist()}"
                )
            )
        if fx.dosage:
            findings += probe_dosage(fx.name, d, g)
        if not (write_man or args.write_params or args.check_determinism):
            continue
        if fx.mode == "bed":
            report.append(
                f"{fx.name}: stores skipped (from_pgen requires a .pgen source)"
            )
            continue
        hdr = (
            prefix.with_suffix(".psam")
            .read_text()
            .splitlines()[0]
            .lstrip("#")
            .split("\t")
        )
        iid_col = hdr.index("IID")
        psam_ids = [
            ln.split("\t")[iid_col]
            for ln in prefix.with_suffix(".psam").read_text().splitlines()[1:]
        ]
        variants = store_variants(fx, d, psam_ids, pos_p, chrom_p, dose_pgen)
        if write_man or args.write_params:
            all_params[fx.name] = store_params(fx, variants)
        if args.check_determinism and fx.name in DETERMINISM_FIXTURES:
            det_vol = json.loads((MANIFESTS / "volatile.json").read_text())
            det_bad += check_determinism(fx, pgen, variants, det_vol)
        if not write_man:
            continue
        res = run_stores(fx, d, pgen, psam_ids, pos_p, chrom_p, report, dose_pgen)
        skipped_all += res["skipped"]
        vol_all["files"] |= res["vol"]["files"]
        for k, v in res["vol"]["json_keys"].items():
            vol_all["json_keys"].setdefault(k, set()).update(v)
        done_all[fx.name] = res["done"]
        print(f"   stores: {len(res['done'])} written, {len(res['skipped'])} skipped")
    if write_man:
        volatile = {
            "files": sorted(vol_all["files"]),
            "json_keys": {
                k: sorted(v) for k, v in sorted(vol_all["json_keys"].items()) if v
            },
            "note": "Excluded from manifests: whole files in `files`; for `json_keys` the dotted keys are removed from the parsed JSON, which is re-serialized with sort_keys=True before hashing.",
        }
        MANIFESTS.mkdir(exist_ok=True)
        if sel:  # partial re-bless: keep the other fixtures' entries
            new_sha = {**committed_sha, **new_sha}
            all_params = {**json.loads(PARAMS.read_text()), **all_params}
        else:
            for old in MANIFESTS.glob("*.manifest.json"):
                old.unlink()
            (MANIFESTS / "volatile.json").write_text(
                json.dumps(volatile, indent=1) + "\n"
            )
        new_sha["_plink2"] = plink_ver
        FIXTURE_SHA.write_text(json.dumps(new_sha, indent=1, sort_keys=True) + "\n")
        for fx in FIXTURES:
            if fx.name in done_all:
                write_manifests(fx, done_all[fx.name], volatile)
        print(f"volatile: {volatile}")
        (OUT / "skipped_stores.txt").write_text("\n".join(skipped_all + report) + "\n")
        print("\n".join(report + skipped_all))
    (OUT / "findings_tables.txt").write_text("\n".join(findings) + "\n")
    shutil.rmtree(OUT / "scratch", ignore_errors=True)
    if args.write_params or write_man:
        MANIFESTS.mkdir(exist_ok=True)
        PARAMS.write_text(json.dumps(all_params, indent=1, sort_keys=True) + "\n")
    if det_bad:
        print("DETERMINISM FAILURES:\n" + "\n".join(det_bad), file=sys.stderr)
        return 2
    if args.check_determinism:
        print("determinism: all configurations match the committed manifests")
    committed_ver = committed_sha.get("_plink2")
    if drift and committed_ver and committed_ver != plink_ver:
        print(
            f"WARNING: plink2 version differs (committed fixtures: {committed_ver!r}; "
            f"running: {plink_ver!r}); fixture drift check skipped for: {', '.join(drift)}",
            file=sys.stderr,
        )
        drift = []
    if drift:
        print(
            "FIXTURE DRIFT: plink2 output differs from fixtures.sha256.json for: "
            + ", ".join(drift)
            + "\n(plink2 version or generator change; the committed manifests no longer "
            "describe these inputs. See README: re-bless procedure.)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
