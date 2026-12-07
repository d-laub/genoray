"""SVAR3 `call_rate`: per-site call rate from stored per-chunk counts."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from genoray import MissingnessUnknownError, SparseVar3AppendWarning
from genoray._svar3 import SparseVar3
from vcfixture import Seq, VcfBuilder

from tests.data.fixtures import biallelic


@pytest.fixture(scope="module")
def vcf_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("svar3_cr")
    return biallelic().write(tmp / "biallelic.vcf.gz", bgzip=True, index=True)


@pytest.fixture(scope="module")
def sv3(tmp_path_factory: pytest.TempPathFactory, vcf_path: Path) -> SparseVar3:
    out = tmp_path_factory.mktemp("svar3_cr_store") / "store.svar3"
    SparseVar3.from_vcf(out, vcf_path, tile_size=16, block_size=2)
    return SparseVar3(out)


def _row(df: pl.DataFrame, pos: int, ilen: int, allele: bytes) -> dict:
    sub = df.filter(
        (pl.col("pos") == pos) & (pl.col("ilen") == ilen) & (pl.col("allele") == allele)
    )
    assert sub.height == 1, sub
    return sub.row(0, named=True)


def test_call_rate_schema(sv3: SparseVar3):
    df = sv3.call_rate("chr1", [(81_000, 82_000)])
    assert df.schema == pl.Schema(
        {
            "region": pl.UInt32,
            "pos": pl.Int32,
            "ilen": pl.Int32,
            "allele": pl.Binary,
            "n_listed": pl.Int64,
            "n_missing": pl.Int64,
            "call_rate": pl.Float64,
        }
    )


def test_call_rate_biallelic(sv3: SparseVar3):
    df = sv3.call_rate("chr1", [(81_000, 82_000)])
    # 1-based 81262 G>A: sample1 is ./. on the G>A record (2 haps); the
    # GAT>A record atomizes to the same (pos, SNP, key) as a second row.
    r = _row(df, 81261, 0, b"A")
    assert (r["n_listed"], r["n_missing"], r["call_rate"]) == (4, 2, 0.5)
    # 1-based 81265 T>C: sample2 is ./.
    r = _row(df, 81264, 0, b"C")
    assert (r["n_listed"], r["n_missing"], r["call_rate"]) == (4, 2, 0.5)
    # The AT deletion from GAT>A has no no-calls.
    r = _row(df, 81261, -2, b"")
    assert (r["n_listed"], r["n_missing"], r["call_rate"]) == (4, 0, 1.0)
    assert df.height == 3
    assert df["region"].to_list() == [0, 0, 0]
    assert df["pos"].to_list() == sorted(df["pos"].to_list())


def test_call_rate_regions(sv3: SparseVar3):
    df = sv3.call_rate("chr1", [(0, 10), (81_264, 81_265), (81_000, 82_000)])
    assert df["region"].to_list() == [1, 2, 2, 2]
    assert df.filter(pl.col("region") == 1)["pos"].to_list() == [81264]
    assert sv3.call_rate("chr1", []).height == 0
    assert sv3.call_rate("chr1", [(10**9, 10**9 + 5)]).height == 0
    with pytest.raises(ValueError):
        sv3.call_rate("chr1", [(5, 1)])
    assert sv3.call_rate("1", [(81_000, 82_000)]).height == 3


def test_call_rate_matches_decode_missing(sv3: SparseVar3):
    """n_missing equals the per-atom no-call count over every haplotype."""
    reg = (81_000, 82_000)
    for contig in ("chr1", "chr2"):
        _, miss = sv3.decode(contig, [reg], missing=True)
        pos = np.asarray(miss["pos"].data)
        ilen = np.asarray(miss["ilen"].data)
        allele = [a for cell in miss["allele"].to_ak().to_list() for a in cell]
        want = Counter((int(p), int(i), bytes(a)) for p, i, a in zip(pos, ilen, allele))
        df = sv3.call_rate(contig, [reg])
        got = {
            (r["pos"], r["ilen"], r["allele"]): r["n_missing"]
            for r in df.iter_rows(named=True)
            if r["n_missing"]
        }
        assert got == dict(want)
        assert (df["n_listed"] == 4).all()


def test_call_rate_unknown_raises(tmp_path: Path, sv3: SparseVar3):
    out = tmp_path / "unk.svar3"
    shutil.copytree(sv3.path, out)
    meta = json.loads((out / "meta.json").read_text())
    meta["missingness"] = "unknown"
    (out / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(MissingnessUnknownError):
        SparseVar3(out).call_rate("chr1", [(0, 10)])


def test_call_rate_dropped_site_absent(tmp_path: Path):
    b = VcfBuilder(samples=["s1", "s2"], contigs=[("chr1", None)]).fmt("GT")
    b.record("chr1", 100, ref="G", alt=[Seq("C")], gt=["./.", "./."])  # no carriers
    b.record("chr1", 110, ref="A", alt=[Seq("G")], gt=["0|1", "./."])
    vcf = b.write(tmp_path / "d.vcf.gz", bgzip=True, index=True)
    SparseVar3.from_vcf(tmp_path / "d.svar3", vcf, tile_size=8, block_size=2)
    df = SparseVar3(tmp_path / "d.svar3").call_rate("chr1", [(0, 1000)])
    assert df["pos"].to_list() == [109]
    assert df.row(0, named=True)["n_missing"] == 2
    assert df.row(0, named=True)["call_rate"] == 0.5


def test_call_rate_tile_invariance_with_long_deletion(tmp_path: Path):
    ref = "C" + "A" * 40
    b = VcfBuilder(samples=["s1", "s2"], contigs=[("chr1", None)]).fmt("GT")
    b.record("chr1", 10, ref=ref, alt=[Seq("C")], gt=["./.", "0|1"])
    b.record("chr1", 20, ref="A", alt=[Seq("G")], gt=["1|0", "./."])
    b.record("chr1", 60, ref="A", alt=[Seq("G")], gt=["1|1", "0|0"])
    vcf = b.write(tmp_path / "l.vcf.gz", bgzip=True, index=True)
    regions = [(0, 100), (15, 25), (30, 31), (45, 70), (55, 55), (70, 80)]
    frames = []
    for tile in (4, 16, 1_000_000):
        for block in (2, 4):
            out = tmp_path / f"s_{tile}_{block}.svar3"
            SparseVar3.from_vcf(out, vcf, tile_size=tile, block_size=block)
            frames.append(SparseVar3(out).call_rate("chr1", regions))
    for f in frames[1:]:
        assert f.equals(frames[0])
    df = frames[0]
    # Region 2 (30, 31) sits inside the deletion [9, 50): only it overlaps.
    r2 = df.filter(pl.col("region") == 2)
    assert r2.height == 1
    row = r2.row(0, named=True)
    assert (row["pos"], row["ilen"], row["n_listed"], row["n_missing"]) == (
        9,
        -40,
        4,
        2,
    )
    # Empty region [55, 55) is past the deletion's end (50): nothing.
    assert df.filter(pl.col("region") == 4).height == 0
    assert df.filter(pl.col("region") == 3)["pos"].to_list() == [9, 59]


def test_call_rate_excludes_unknown(tmp_path: Path):
    b0 = VcfBuilder(samples=["a", "b"], contigs=[("chr1", None)]).fmt("GT")
    b0.record("chr1", 100, ref="A", alt=[Seq("G")], gt=["0|1", "1|1"])
    v0 = b0.write(tmp_path / "c0.vcf.gz", bgzip=True, index=True)
    b1 = VcfBuilder(samples=["c"], contigs=[("chr1", None)]).fmt("GT")
    b1.record("chr1", 200, ref="A", alt=[Seq("G")], gt=["0|1"])
    v1 = b1.write(tmp_path / "c1.vcf.gz", bgzip=True, index=True)
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, v0, tile_size=64, block_size=2)
    sv = SparseVar3(out)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(v1)
    df = sv.call_rate("chr1", [(0, 1000)])
    # Sample c's callset never listed 99: its 2 haps are unknown there.
    assert df.filter(pl.col("pos") == 99)["n_listed"].to_list() == [4]
    assert df.filter(pl.col("pos") == 199)["n_listed"].to_list() == [2]
