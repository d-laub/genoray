"""The fast GT decode (raw-line text scan / int8 BCF scan) must change no byte
of any store: build SVAR2 and SVAR3 stores from the same VCF/BCF with the fast
route and with htslib forced (`_debug_force_htslib_gt`), then compare every
file's hash."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar2, SparseVar3
from genoray import _core

N_SAMPLES = 150
N_RECORDS = 400
CALLS = ["0|0"] * 12 + [
    "0|1", "1|0", "1|1", "0/1", "1/0", "1/1", "./.", ".|.", "0|.", ".|1",
    "1|2", "2|1", "2/2", "0|2",
]  # fmt: skip


def _make_vcf(
    path: Path,
    rng: np.random.Generator,
    haploid_row: bool,
    dp: bool = False,
    phasing: str = "phased",
) -> Path:
    """`phasing`: "phased" (`0|0` ref), "unphased" (all `/`), or "mixed" (ref
    spelled `0|0` or `0/0` at random, calls keep both separators)."""
    samples = [f"s{i}" for i in range(N_SAMPLES)]
    lines = [
        "##fileformat=VCFv4.2",
        "##contig=<ID=chr1,length=1000000>",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples),
    ]
    pos = 1000
    for r in range(N_RECORDS):
        pos += int(rng.integers(1, 40))
        kind = r % 4
        ref, alts = {
            0: ("A", ["T"]),
            1: ("C", ["G", "T"]),
            2: ("G", ["GA"]),  # insertion
            3: ("TA", ["T"]),  # deletion
        }[kind]
        weight = rng.choice([0.0, 0.02, 0.3, 0.9])
        row = []
        for _ in range(N_SAMPLES):
            c = (
                CALLS[int(rng.integers(0, len(CALLS)))]
                if rng.random() < weight
                else "0|0"
            )
            if phasing == "unphased":
                c = c.replace("|", "/")
            elif phasing == "mixed" and c == "0|0" and rng.random() < 0.5:
                c = "0/0"
            if len(alts) == 1 and "2" in c:
                c = "1|1"
            row.append(f"{c}:{int(rng.integers(1, 90))}" if dp else c)
        if haploid_row and r % 50 == 7:
            row[3] = "1"  # mixed ploidy forces the per-record htslib fallback
        lines.append(
            f"chr1\t{pos}\t.\t{ref}\t{','.join(alts)}\t.\t.\t.\t{'GT:DP' if dp else 'GT'}\t"
            + "\t".join(row)
        )
    raw = path.with_suffix("")
    raw.write_text("\n".join(lines) + "\n")
    subprocess.run(["bgzip", "-f", str(raw)], check=True)
    subprocess.run(["bcftools", "index", "-f", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def corpora(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("gtfast")
    rng = np.random.default_rng(7)
    vcf = _make_vcf(d / "plain.vcf.gz", rng, haploid_row=False)
    mixed = _make_vcf(d / "mixed.vcf.gz", rng, haploid_row=True)
    bcf = d / "plain.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", "-f", str(bcf)], check=True)
    dp_vcf = _make_vcf(d / "dp.vcf.gz", rng, haploid_row=False, dp=True)
    dp_bcf = d / "dp.bcf"
    subprocess.run(
        ["bcftools", "view", "-Ob", "-o", str(dp_bcf), str(dp_vcf)], check=True
    )
    subprocess.run(["bcftools", "index", "-f", str(dp_bcf)], check=True)
    unphased = _make_vcf(d / "unphased.vcf.gz", rng, False, phasing="unphased")
    mixed_phase = _make_vcf(d / "mixedphase.vcf.gz", rng, False, phasing="mixed")
    return {
        "vcf": vcf,
        "mixed": mixed,
        "bcf": bcf,
        "dp_vcf": dp_vcf,
        "dp_bcf": dp_bcf,
        "unphased": unphased,
        "mixedphase": mixed_phase,
    }


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _build(kind: str, src: Path, out: Path, samples, force_htslib: bool) -> dict:
    _core._debug_force_htslib_gt(force_htslib)
    fmt = ["DP"] if src.name.startswith("dp.") else None
    try:
        if kind == "svar3":
            SparseVar3.from_vcf(
                out,
                src,
                samples=samples,
                tile_size=2000,
                block_size=64,
                threads=4,
                format_fields=fmt,
            )
        elif kind == "svar3_missing_chunks":
            SparseVar3.from_vcf(
                out, src, samples=samples, tile_size=500, block_size=64, threads=1
            )
        else:
            SparseVar2.from_vcf(
                out,
                src,
                no_reference=True,
                samples=samples,
                chunk_size=64,
                threads=4,
                format_fields=fmt,
            )
    finally:
        _core._debug_force_htslib_gt(False)
    return _tree_hashes(out)


SUBSETS = {
    "all": None,
    "reordered": [f"s{i}" for i in (9, 3, 77, 0, 140, 5)],
    "every_third": [f"s{i}" for i in range(0, N_SAMPLES, 3)],
}


@pytest.mark.parametrize("kind", ["svar3", "svar3_missing_chunks", "svar2"])
@pytest.mark.parametrize(
    "corpus", ["vcf", "mixed", "bcf", "dp_vcf", "dp_bcf", "unphased", "mixedphase"]
)
@pytest.mark.parametrize("subset", list(SUBSETS))
def test_fast_gt_decode_is_byte_identical(tmp_path, corpora, kind, corpus, subset):
    samples = SUBSETS[subset]
    fast = _build(kind, corpora[corpus], tmp_path / "fast", samples, False)
    slow = _build(kind, corpora[corpus], tmp_path / "slow", samples, True)
    assert fast.keys() == slow.keys()
    assert fast == slow
