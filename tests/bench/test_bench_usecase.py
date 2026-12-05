"""Smoke tests for the SVAR3 use-case read benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar2, SparseVar3

from tests.data.fixtures import biallelic

pytestmark = pytest.mark.bench

COMMON = ("--contig", "chr1", "--rounds", "2", "--seed", "0")


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("bench_usecase")
    vcf = biallelic().write(tmp / "biallelic.vcf.gz", bgzip=True, index=True)
    sv2 = tmp / "store.svar2"
    sv3 = tmp / "store.svar3"
    SparseVar2.from_vcf(sv2, vcf, no_reference=True)
    SparseVar3.from_vcf(sv3, vcf, tile_size=1024, block_size=2, ilen_prefix=True)
    return sv2, sv3


def run(stores, tmp_path, *args) -> dict:
    from scripts.bench_svar3 import usecase_bench

    sv2, sv3 = stores
    out = tmp_path / "res.json"
    usecase_bench.main(
        [*args[:1], "--svar2", str(sv2), "--svar3", str(sv3), *COMMON, *args[1:]]
        + ["--out", str(out)]
    )
    return json.loads(out.read_text())["results"]


def test_gvl_haps(stores, tmp_path):
    res = run(stores, tmp_path, "gvl-haps", "--region-lens", "500", "--batch", "4",
              "--n-batches", "1")  # fmt: skip
    r = res["500"]
    assert r["speedup"] > 0 and r["svar2_best"].startswith("svar2")
    assert r["equivalence"]["hap_bytes_equal"]
    assert r["equivalence"]["length_vs_reconstruct_mismatch_rows"] == 0
    assert r["equivalence"]["region_ilen_vs_numpy_mismatch_rows"] == 0
    assert {"lengths_s", "lengths_numpy_s", "reconstruct_s", "decode_s"} <= set(
        r["svar3"]["stage_median_per_batch_s"]
    )
    assert r["cold"]["svar3"]["pages"] >= 0


def test_gvl_vars_lai_stream_cross(stores, tmp_path):
    r = run(stores, tmp_path, "gvl-vars", "--region-lens", "500", "--batch", "4",
            "--n-batches", "1")  # fmt: skip
    assert r["500"]["speedup"] > 0
    r = run(
        stores, tmp_path, "lai", "--window-variants", "2", "--fractions", "0.5", "1.0"
    )
    assert r["frac_1.0"]["haps"] == 4 and r["frac_1.0"]["speedup"] > 0
    assert r["frac_1.0"]["pos_vs_variant_speedup"] > 0
    if "call_rate" in r:  # missingness recorded
        assert r["call_rate"]["rows_outside_window"] == 0
        assert r["call_rate"]["matches_decode_nocalls"]
    r = run(stores, tmp_path, "hap-stream", "--stream-samples", "0", "1")
    assert r["one_hap"]["haps"] == 1 and r["samples_1"]["haps"] == 2
    assert r["samples_1"]["ilen_prefix"]["matches_decode"]
    r = run(stores, tmp_path, "cross", "--region-lens", "500", "--cross-n", "2")
    assert r["500"]["speedup"] > 0


def test_decode_keys_and_reconstruct():
    from scripts.bench_svar3.usecase_bench import Flat, decode_keys, reconstruct

    # inline SNP 'G' (code 3 at bit 25), pure deletion ilen -2, inline ins 'AC'
    snp = np.uint32(3 << 25)
    pdel = np.uint32(((-2 << 1) & 0xFFFFFFFF) | (1 << 31))
    ins = np.uint32((1 << 27) | (0 << 25) | (1 << 23))
    ilen, allele, off = decode_keys(
        np.array([snp, pdel, ins], np.uint32).view(np.int32),
        np.zeros(0, np.uint8),
        np.zeros(1, np.int64),
    )
    assert ilen.tolist() == [0, -2, 1]
    assert allele.tobytes() == b"GAC" and off.tolist() == [0, 1, 1, 3]
    # region [0, 10): SNP at 1, deletion anchored at 3 (drops 4..5), ins at 7
    ref = np.frombuffer(b"0123456789", np.uint8)
    f = Flat(
        pos=np.array([1, 3, 7], np.int32),
        ilen=ilen,
        allele=allele,
        str_off=off,
        row_off=np.array([0, 3], np.int64),
    )
    out, row_off = reconstruct(f, np.array([0]), np.array([10]), ref)
    assert out.tobytes() == b"0G2" + b"3" + b"6AC" + b"89"
    assert row_off.tolist() == [0, 9]
