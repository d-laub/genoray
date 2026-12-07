"""Smoke tests for the SVAR3 read benchmark and size report (Task 15)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from genoray import SparseVar2, SparseVar3

from tests.data.fixtures import biallelic

pytestmark = pytest.mark.bench

KEYS = ("calls_per_s", "queries_per_s", "bytes_per_query", "pages_per_query")


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("bench_svar3")
    vcf = biallelic().write(tmp / "biallelic.vcf.gz", bgzip=True, index=True)
    sv2 = tmp / "store.svar2"
    sv3 = tmp / "store.svar3"
    SparseVar2.from_vcf(sv2, vcf, no_reference=True)
    SparseVar3.from_vcf(sv3, vcf, tile_size=1024, block_size=2)
    return sv2, sv3


def test_read_bench_runs(stores: tuple[Path, Path], tmp_path: Path):
    from scripts.bench_svar3 import read_bench

    sv2, sv3 = stores
    out = tmp_path / "res.json"
    read_bench.main(
        [
            "--svar2", str(sv2),
            "--svar3", str(sv3),
            "--contig", "chr1",
            "--region-len", "1000",
            "--batch", "8",
            "--n-batches", "1",
            "--seed", "0",
            "--cold-method", "fadvise",
            "--out", str(out),
        ]
    )  # fmt: skip
    res = json.loads(out.read_text())
    for store in ("svar3", "svar2"):
        for k in KEYS:
            assert k in res[store], (store, k)
            assert res[store][k] >= 0
    assert res["svar3"]["calls"] > 0
    # Never drop the host page cache from a test.
    assert res["cold_method"] == "fadvise"
    # SVAR2's call counts come from its own gather output and agree with SVAR3.
    eq = res["equivalence"]
    assert eq["pairs_checked"] > 0 and eq["calls_checked"] > 0
    assert eq["mismatches"] == 0
    for mode in res["svar2_modes"].values():
        assert mode["calls_source"] == "svar2"
    assert res["svar2"]["calls"] == res["svar3"]["calls"]
    # Goal-3 pages per tile: both normalizations.
    for k in (
        "chunk_pages_per_occupied_tile_mean",
        "chunk_pages_per_overlapped_tile_mean",
    ):
        assert res["svar3"][k] >= 0


def test_read_bench_detects_mismatch(stores: tuple[Path, Path], monkeypatch):
    from scripts.bench_svar3 import read_bench

    sv2, sv3 = stores
    real = read_bench.svar2_cells

    def corrupt(g, cells):
        out = real(g, cells)
        out[0][0] = list(out[0][0]) + [123]
        return out

    monkeypatch.setattr(read_bench, "svar2_cells", corrupt)
    with pytest.raises(read_bench.EquivalenceError):
        read_bench.main(
            [
                "--svar2", str(sv2),
                "--svar3", str(sv3),
                "--contig", "chr1",
                "--region-len", "1000",
                "--batch", "8",
                "--n-batches", "1",
                "--seed", "0",
                "--cold-method", "none",
            ]
        )  # fmt: skip


def test_size_report_runs(stores: tuple[Path, Path]):
    from scripts.bench_svar3 import size_report

    _, sv3 = stores
    rep = size_report.report(sv3)
    assert rep["total_bytes"] > 0
    parts = ("fixed_overhead_bytes", "cont_row_bytes", "site_table_bytes")
    for k in (*parts, "callset_bytes", "n_chunks", "unaccounted_bytes"):
        assert k in rep
    assert rep["fixed_overhead_bytes"] > 0
    assert rep["site_table_bytes"] > 0
    # Categories are disjoint and cover the store up to section padding.
    assert 0 <= rep["unaccounted_bytes"] < 0.05 * rep["total_bytes"]
