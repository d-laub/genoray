"""Smoke tests for the LAI ingest-pattern benchmark."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar2, SparseVar3

from tests.data.fixtures import biallelic

pytestmark = pytest.mark.bench

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    tmp = tmp_path_factory.mktemp("bench_lai")
    vcf = biallelic().write(tmp / "biallelic.vcf.gz", bgzip=True, index=True)
    sv2 = tmp / "store.svar2"
    sv3 = tmp / "store.svar3"
    SparseVar2.from_vcf(sv2, vcf, no_reference=True)
    SparseVar3.from_vcf(sv3, vcf, tile_size=1024, block_size=2)
    pg = tmp / "pgen"
    pg.mkdir()
    for ext in ("pgen", "psam", "pvar"):
        shutil.copy(DATA / f"biallelic.{ext}", pg / f"biallelic.{ext}")
    return sv2, sv3, pg / "biallelic.pgen"


def run(tmp_path: Path, *args: str) -> dict:
    from scripts.bench_svar3 import lai_ingest_bench as m

    out = tmp_path / "res.json"
    m.main([*args, "--contig", "chr1", "--marker-frac", "1.0",
                           "--rounds", "2", "--out", str(out)])  # fmt: skip
    return json.loads(out.read_text())


def test_lai_ingest(stores, tmp_path):
    from scripts.bench_svar3 import lai_ingest_bench as m

    sv2, sv3, pg = stores
    o = run(tmp_path, "--svar3", str(sv3), "--svar2", str(sv2), "--pgen", str(pg),
            "--chunk-haps", "2", "--chunk-kinds", "contiguous", "random")  # fmt: skip
    # chr1: 81262 holds two atoms (excluded); 81265 T>C is the one marker
    assert o["markers"]["n_markers"] == 1 and o["markers"]["span"] == [81264, 81265]
    r = o["results"]
    for shape in ("panel", "chunk2_contiguous", "chunk2_random"):
        res = r[shape]
        for k in m.FORMS:
            assert res[k]["median_s"] > 0
            assert res[k]["store_median_s"] + res[k]["scatter_median_s"] <= (
                res[k]["median_s"] * 1.5 + 1e-3
            )
            assert res["equivalence"][k]["mismatch_cells"] == 0
            assert res[k]["peak_rss_mb"] >= 0 and res[k]["tracemalloc_peak_mb"] >= 0
        assert res["speedup_vs_svar2"] > 0 and res["speedup_vs_pgen"] > 0
        assert res["dense_speedup_vs_svar3_best"] > 0
    # dense_slab reads the same codes here (no deletion over the marker)
    assert r["panel"]["equivalence"]["dense_slab"]["missing_cells"] == 2 * 2
    # panel: 1|0 and ./. -> haps (ALT, REF, MISSING, MISSING)
    eq = r["panel"]["equivalence"]
    assert eq["alt_cells_round0"] == 1 and eq["missing_cells_round0"] == 2
    assert eq["svar2_span"]["svar3_missing_cells"] == 2 * 2  # 2 rounds
    assert r["panel"]["haps"] == 4 and "hap-major" in r["chunk2_random"]["layout"]


def test_slab_codes(stores):
    from scripts.bench_svar3 import lai_ingest_bench as m

    sv2, sv3, _ = stores
    s3 = SparseVar3(sv3)
    sites, _ = m.select_markers(s3, "chr1", 0.05, 1.0, None, 0)
    ns = type("A", (), {"cell_cap": 1 << 20, "forms": m.FORMS})()
    b = m.Bench(a=ns, contig="chr1", sv3=s3, sv2=SparseVar2(sv2), pg=None,
                names=list(s3.available_samples), sites=sites, block=4096,
                recorded=True, pg_keep={})  # fmt: skip
    for points in (True, False):
        slab, _ = m.run_svar3(b, m.make_sel(None, 2, 2), True, points)
        assert slab.tolist() == [[1, 0, 2, 2]]
        slab, _ = m.run_svar3(b, m.make_sel(np.array([3, 0]), 2, 2), False, points)
        assert slab.tolist() == [[2], [1]]
        slab, _ = m.run_svar2(b, m.make_sel(np.array([3, 0]), 2, 2), False, points)
        assert slab.tolist() == [[0], [1]]
    assert m.groups_of(10, 4, 3) == [(0, 3), (3, 4), (4, 7), (7, 8), (8, 10)]
