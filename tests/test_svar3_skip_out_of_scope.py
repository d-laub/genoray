"""SVAR3 writers' `skip_out_of_scope` (issue #247).

SVAR3 is short-read only: symbolic (`<DEL>`, ...) and breakend ALTs cannot be
stored. By default the writers raise on the first one; with
`skip_out_of_scope=True` they drop those ALTs, return how many they dropped,
and store exactly what the in-scope records alone would give.
"""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar3, SparseVar3AppendWarning
from vcfixture import Bnd, Seq, Sym, VcfBuilder

SAMPLES = ["S1", "S2"]
#: ALTs the full VCF holds that SVAR3 cannot store.
N_OUT_OF_SCOPE = 3


def _vcf(path: Path, samples: list[str], *, out_of_scope: bool) -> Path:
    """chr1 SNVs and an indel, plus (if asked) a <DEL>, a <DUP> next to an
    in-scope SNV ALT at one site, and a breakend."""
    b = (
        VcfBuilder(samples=samples, contigs=[("chr1", 1_000_000)])
        .fmt("GT")
        .info("SVLEN")
        .info("SVCLAIM")
    )
    gts = ["0|1", "1|1", "1|0", "0|0"]

    def gt(i: int) -> list[str]:
        return [gts[(i + j) % len(gts)] for j in range(len(samples))]

    b.record("chr1", 101, ref="A", alt=[Seq("C")], gt=gt(0))
    if out_of_scope:
        b.record(
            "chr1",
            200,
            ref="T",
            alt=[Sym.deletion()],
            gt=gt(1),
            info={"SVLEN": [50], "SVCLAIM": ["D"]},
        )
        # Multi-allelic: the SNV ALT is kept, the <DUP> ALT is dropped.
        multi = ["1|2", "2|0", "0|1"][: len(samples)]
        b.record(
            "chr1",
            300,
            ref="G",
            alt=[Seq("A"), Sym.duplication()],
            gt=multi,
            info={"SVLEN": [None, 30], "SVCLAIM": [None, "DJ"]},
        )
        b.record("chr1", 400, ref="C", alt=[Bnd("C[chr1:5000[")], gt=gt(3))
    else:
        # The multi-allelic's kept SNV ALT; calls of the dropped ALT read as
        # reference.
        multi = ["1|0", "0|0", "0|1"][: len(samples)]
        b.record("chr1", 300, ref="G", alt=[Seq("A")], gt=multi)
    b.record("chr1", 500, ref="GAT", alt=[Seq("G")], gt=gt(1))
    return b.write(path, bgzip=True, index=True)


def _decoded(path: Path) -> tuple[list, list, list]:
    got = SparseVar3(path).decode("chr1", [(0, 1_000_000)])
    return (
        np.asarray(got["pos"].data).tolist(),
        np.asarray(got["ilen"].data).tolist(),
        np.asarray(got["pos"].offsets).tolist(),
    )


@pytest.fixture(scope="module")
def vcfs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("svar3_oos")
    return (
        _vcf(tmp / "full.vcf.gz", SAMPLES, out_of_scope=True),
        _vcf(tmp / "in_scope.vcf.gz", SAMPLES, out_of_scope=False),
    )


def test_from_vcf_raises_without_skip(tmp_path: Path, vcfs):
    with pytest.raises(ValueError, match="out of scope"):
        SparseVar3.from_vcf(tmp_path / "x.svar3", vcfs[0])


def test_from_vcf_skip(tmp_path: Path, vcfs):
    full, in_scope = vcfs
    got = tmp_path / "got.svar3"
    assert SparseVar3.from_vcf(got, full, skip_out_of_scope=True) == N_OUT_OF_SCOPE
    want = tmp_path / "want.svar3"
    assert SparseVar3.from_vcf(want, in_scope) == 0
    assert _decoded(got) == _decoded(want)


def _split(vcf: Path, out_dir: Path) -> list[Path]:
    paths = []
    for s in SAMPLES:
        p = out_dir / f"{vcf.name.split('.')[0]}_{s}.vcf.gz"
        subprocess.run(
            ["bcftools", "view", "-s", s, "-Oz", "-o", str(p), str(vcf)], check=True
        )
        subprocess.run(["bcftools", "index", str(p)], check=True)
        paths.append(p)
    return paths


def test_from_vcf_list_skip(tmp_path: Path, vcfs):
    full, in_scope = (_split(v, tmp_path) for v in vcfs)
    with pytest.raises(ValueError, match="out of scope"):
        SparseVar3.from_vcf_list(tmp_path / "err.svar3", full)
    got = tmp_path / "got.svar3"
    # Each single-sample file holds every out-of-scope ALT once.
    dropped = SparseVar3.from_vcf_list(got, full, skip_out_of_scope=True)
    assert dropped == N_OUT_OF_SCOPE * len(SAMPLES)
    want = tmp_path / "want.svar3"
    SparseVar3.from_vcf_list(want, in_scope)
    assert _decoded(got) == _decoded(want)


def _pgen(vcf: Path, prefix: Path) -> Path:
    subprocess.run(
        ["plink2", "--make-pgen", "--vcf", vcf, "--out", prefix]
        + ["--output-chr", "chrM", "--allow-extra-chr"],
        check=True,
        capture_output=True,
    )
    return prefix.with_suffix(".pgen")


def test_from_pgen_skip(tmp_path: Path, vcfs):
    full = _pgen(vcfs[0], tmp_path / "full")
    in_scope = _pgen(vcfs[1], tmp_path / "in_scope")
    with pytest.raises(ValueError, match="out of scope"):
        SparseVar3.from_pgen(tmp_path / "err.svar3", full)
    got = tmp_path / "got.svar3"
    assert SparseVar3.from_pgen(got, full, skip_out_of_scope=True) == N_OUT_OF_SCOPE
    want = tmp_path / "want.svar3"
    SparseVar3.from_pgen(want, in_scope)
    assert _decoded(got) == _decoded(want)


def test_append_skip(tmp_path: Path, vcfs):
    store = tmp_path / "s.svar3"
    SparseVar3.from_vcf(store, vcfs[1])
    new = _vcf(tmp_path / "new.vcf.gz", ["S3"], out_of_scope=True)
    sv = SparseVar3(store)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SparseVar3AppendWarning)
        with pytest.raises(ValueError, match="out of scope"):
            sv.append(new)
        assert sv.append(new, skip_out_of_scope=True) == N_OUT_OF_SCOPE
    assert sv.available_samples == [*SAMPLES, "S3"]


def _run(argv):
    return subprocess.run(
        [sys.executable, "-m", "genoray._cli", *map(str, argv)],
        capture_output=True,
        text=True,
    )


def test_cli_write_svar3_vcf(tmp_path: Path, vcfs):
    full, in_scope = vcfs
    r = _run(["write", "svar3", "vcf", full, tmp_path / "err.svar3"])
    assert r.returncode != 0
    assert "out of scope" in r.stderr
    out = tmp_path / "cli.svar3"
    r = _run(["write", "svar3", "vcf", full, out, "--skip-symbolics-and-breakends"])
    assert r.returncode == 0, r.stderr
    assert f"Dropped {N_OUT_OF_SCOPE} out-of-scope" in r.stdout
    want = tmp_path / "want.svar3"
    SparseVar3.from_vcf(want, in_scope)
    assert _decoded(out) == _decoded(want)
