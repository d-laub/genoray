"""`genoray write svar3 ...`, `view svar3`, `append`, and SVAR3 `concat`/`split`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar, SparseVar2, SparseVar3
from vcfixture import Number, Seq, Type, VcfBuilder

from tests.data.fixtures import biallelic


def _run(argv):
    return subprocess.run(
        [sys.executable, "-m", "genoray._cli", *map(str, argv)],
        capture_output=True,
        text=True,
    )


def _vcf(path: Path, samples: list[str]) -> Path:
    bld = (
        VcfBuilder(samples=samples, contigs=[("chr1", None), ("chr2", None)])
        .fmt("GT")
        .info("AF", Number.A, Type.FLOAT)
        .fmt("DP", Number.ONE, Type.INTEGER)
    )
    gts = ["0|1", "1|1", "./.", "0|0", "1|0"]
    for i, (contig, pos) in enumerate(
        [("chr1", 10), ("chr1", 20), ("chr1", 150), ("chr2", 30), ("chr2", 300)]
    ):
        bld.record(
            contig,
            pos,
            ref="A",
            alt=[Seq("G")],
            gt=[gts[(i + j) % len(gts)] for j in range(len(samples))],
            info={"AF": [0.25]},
            DP=[10 + j for j in range(len(samples))],
        )
    return bld.write(path, bgzip=True, index=True)


@pytest.fixture(scope="module")
def vcf(tmp_path_factory) -> Path:
    return _vcf(tmp_path_factory.mktemp("svar3_cli") / "x.vcf.gz", ["A", "B", "C"])


@pytest.fixture(scope="module")
def store(tmp_path_factory, vcf) -> Path:
    out = tmp_path_factory.mktemp("svar3_cli_store") / "x.svar3"
    r = _run(
        ["write", "svar3", "vcf", vcf, out, "--tile-size", "100", "--block-size", "2"]
        + ["-f", "INFO/AF", "-f", "FORMAT/DP", "--ilen-prefix", "-@", "2"]
    )
    assert r.returncode == 0, r.stderr
    return out


def _calls(path: Path, contig: str, **kw):
    sv = SparseVar3(path)
    got = sv.decode(contig, [(0, 1000)], **kw)
    return np.asarray(got["pos"].data).tolist(), np.asarray(got["pos"].offsets).tolist()


def test_write_svar3_vcf(store, vcf):
    sv = SparseVar3(store)
    assert sv.available_samples == ["A", "B", "C"]
    assert (sv.tile_size, sv.block_size, sv.missingness) == (100, 2, "recorded")
    assert sorted(sv.available_fields) == ["AF", "DP"]
    meta = json.loads((store / "meta.json").read_text())
    assert meta["ilen_prefix"] is True
    ref = SparseVar3.from_vcf(
        store.parent / "api.svar3", vcf, tile_size=100, block_size=2
    )
    assert ref == 0
    for c in ("chr1", "chr2"):
        assert _calls(store, c) == _calls(store.parent / "api.svar3", c)


def test_write_svar3_vcf_samples_regions(tmp_path, vcf):
    out = tmp_path / "s.svar3"
    r = _run(["write", "svar3", "vcf", vcf, out, "-s", "C,A", "-r", "chr1:1-100"])
    assert r.returncode == 0, r.stderr
    sv = SparseVar3(out)
    assert sv.available_samples == ["C", "A"]
    assert sv.contigs == ["chr1"]


def test_write_svar3_vcf_list(tmp_path, vcf):
    parts = []
    for s in ("A", "B"):
        p = tmp_path / f"{s}.vcf.gz"
        subprocess.run(["bcftools", "view", "-s", s, "-Oz", "-o", p, vcf], check=True)
        subprocess.run(["bcftools", "index", p], check=True)
        parts.append(p)
    out = tmp_path / "l.svar3"
    r = _run(["write", "svar3", "vcf-list", *parts, "-o", out, "--block-size", "2"])
    assert r.returncode == 0, r.stderr
    assert SparseVar3(out).available_samples == ["A", "B"]
    # A directory goes through `write svar3 vcf` too.
    r = _run(["write", "svar3", "vcf", tmp_path, tmp_path / "d.svar3"])
    assert r.returncode == 0, r.stderr
    assert sorted(SparseVar3(tmp_path / "d.svar3").available_samples) == ["A", "B"]


def test_write_svar3_pgen(tmp_path):
    vcf = biallelic().write(tmp_path / "b.vcf.gz", bgzip=True, index=True)
    subprocess.run(
        ["plink2", "--make-pgen", "--output-chr", "chrM", "--vcf", vcf, "dosage=DS"]
        + ["--out", tmp_path / "b", "--vcf-half-call", "r"],
        check=True,
        capture_output=True,
    )
    out = tmp_path / "p.svar3"
    r = _run(
        ["write", "svar3", "pgen", tmp_path / "b.pgen", out, "--dosages", "DS=self"]
    )
    assert r.returncode == 0, r.stderr
    sv = SparseVar3(out)
    assert sv.available_samples == ["sample1", "sample2"]
    assert "DS" in sv.available_fields


def test_write_svar3_from_svar2_and_svar1(tmp_path, vcf, tiny_svar):
    s2 = tmp_path / "x.svar2"
    SparseVar2.from_vcf(s2, vcf, no_reference=True, format_fields=["DP"])
    out = tmp_path / "from2.svar3"
    r = _run(
        [
            "write",
            "svar3",
            "svar2",
            s2,
            out,
            "-s",
            "B",
            "--tile-size",
            "64",
            "--max-mem",
            "8g",
        ]
    )
    assert r.returncode == 0, r.stderr
    sv = SparseVar3(out)
    assert sv.missingness == "unknown"
    assert sv.available_samples == ["B"]
    assert sorted(sv.available_fields) == ["DP"]
    out1 = tmp_path / "from1.svar3"
    r = _run(["write", "svar3", "svar1", tiny_svar, out1])
    assert r.returncode == 0, r.stderr
    assert SparseVar3(out1).available_samples == list(
        SparseVar(tiny_svar).available_samples
    )


def test_append_cli(tmp_path, vcf):
    out = tmp_path / "a.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=100, block_size=2, format_fields=["DP"])
    new = _vcf(tmp_path / "new.vcf.gz", ["D", "E"])
    r = _run(["append", out, new, "-f", "FORMAT/DP"])
    assert r.returncode == 0, r.stderr
    sv = SparseVar3(out)
    assert sv.available_samples == ["A", "B", "C", "D", "E"]
    assert len(json.loads((out / "meta.json").read_text())["callsets"]) == 2
    r = _run(["append", out, new, "-f", "FORMAT/DP"])
    assert r.returncode != 0
    assert "already in the store" in r.stderr


def test_view_svar3_cli(tmp_path, store):
    out = tmp_path / "v.svar3"
    r = _run(["view", "svar3", store, out, "-r", "chr1:1-100", "-s", "C,A", "-f", "DP"])
    assert r.returncode == 0, r.stderr
    v = SparseVar3(out, fields=["DP"])
    assert v.available_samples == ["C", "A"]
    assert v.contigs == ["chr1"]
    src = SparseVar3(store, fields=["DP"])
    got = v.decode("chr1", [(0, 100)], missing=True, regions_overlap="pos")
    want = src.decode(
        "chr1", [(0, 100)], samples=["C", "A"], missing=True, regions_overlap="pos"
    )
    for g, w in zip(got, want):
        assert np.asarray(g["pos"].data).tolist() == np.asarray(w["pos"].data).tolist()
    # Samples only: every contig, whole.
    r = _run(["view", "svar3", store, tmp_path / "w.svar3", "-s", "B"])
    assert r.returncode == 0, r.stderr
    assert SparseVar3(tmp_path / "w.svar3").contigs == ["chr1", "chr2"]
    r = _run(["view", "svar3", store, tmp_path / "z.svar3"])
    assert r.returncode != 0


def test_view_svar3_cli_call_filter_drop_empty(tmp_path, store):
    """--call-filter makes failing calls MISSING (recorded store), which
    keeps their sites; --drop-empty-sites drops only sites hom-ref for every
    kept sample."""
    base = ["view", "svar3", store]
    args = ["-r", "chr1:1-1000", "-s", "A,B", "--call-filter", "DP>=11"]
    r = _run([*base, tmp_path / "k.svar3", *args])
    assert r.returncode == 0, r.stderr
    fmt_args = [*args[:-1], "FORMAT/DP>=11"]
    r = _run([*base, tmp_path / "d.svar3", *fmt_args, "--drop-empty-sites"])
    assert r.returncode == 0, r.stderr
    k = SparseVar3(tmp_path / "k.svar3").call_rate("chr1", [(0, 1000)])
    d = SparseVar3(tmp_path / "d.svar3").call_rate("chr1", [(0, 1000)])
    # A's calls (DP 10) fail: missing, not dropped; the site stays listed.
    assert k["pos"].to_list() == [9, 19, 149]
    assert k["n_missing"].to_list() == [1, 4, 2]
    # Every site has a carrier or missing call among A, B: nothing drops.
    assert d.equals(k)
    # B alone: hom-ref at 149 (dropped); missing-only at 19 (kept).
    r = _run([*base, tmp_path / "b.svar3", "-r", "chr1:1-1000", "-s", "B"])
    r2 = _run(
        [
            *base,
            tmp_path / "bd.svar3",
            "-r",
            "chr1:1-1000",
            "-s",
            "B",
            "--drop-empty-sites",
        ]
    )
    assert r.returncode == 0 and r2.returncode == 0, r.stderr + r2.stderr
    b = SparseVar3(tmp_path / "b.svar3").call_rate("chr1", [(0, 1000)])
    bd = SparseVar3(tmp_path / "bd.svar3").call_rate("chr1", [(0, 1000)])
    assert b["pos"].to_list() == [9, 19, 149]
    assert bd["pos"].to_list() == [9, 19]
    assert bd["n_missing"].to_list() == [0, 2]
    r = _run([*base, tmp_path / "x.svar3", "-s", "A", "--call-filter", "DP>>1"])
    assert r.returncode != 0
    assert "operator '>>'" in r.stderr
    for bad, msg in (("DP>=nan", "must be finite"), ("DP<inf", "must be finite")):
        r = _run([*base, tmp_path / "x.svar3", "-s", "A", "--call-filter", bad])
        assert r.returncode != 0
        assert msg in r.stderr
    r = _run(["view", "svar3", "--help"])
    assert "--drop-empty-sites" in r.stdout and "MISSING" in r.stdout


def test_svar3_split_then_concat(tmp_path, store):
    r = _run(["split", store, tmp_path / "parts"])
    assert r.returncode == 0, r.stderr
    parts = sorted((tmp_path / "parts").glob("*.svar3"))
    assert [p.name for p in parts] == ["chr1.svar3", "chr2.svar3"]
    r = _run(["concat", tmp_path / "m.svar3", *parts])
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "m.svar3" / "meta.json").read_text()) == json.loads(
        (store / "meta.json").read_text()
    )
    r = _run(["split", store, tmp_path / "one.svar3", "--contigs", "chr2"])
    assert r.returncode == 0, r.stderr
    assert SparseVar3(tmp_path / "one.svar3").contigs == ["chr2"]
    r = _run(["concat", tmp_path / "bad.svar3", parts[0], store])
    assert r.returncode != 0
    assert "disjoint" in r.stderr
