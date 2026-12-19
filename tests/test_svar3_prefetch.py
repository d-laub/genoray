"""SVAR3 `io` modes: `"prefetch"` (MADV_RANDOM + WILLNEED) and `"mmap"`.

The mode changes only which pages are resident when a read faults, so every
read path must return byte-identical results in both modes, on hot, cold-tier,
hap-dictionary and multi-callset stores. (The page-cache effect itself is
measured by `scripts/bench_svar3/cold_batch_bench.py` / `stream_bench.py`.)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar3, SparseVar3AppendWarning

from tests.test_svar3_cold import _assert_same, _cohort, _snapshot, _write
from tests.test_svar3_hapdict import _build, _cohort as _hd_cohort, _write_vcf


@pytest.fixture(scope="module")
def stores(tmp_path_factory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("svar3_prefetch")
    gt = _cohort(tmp / "gt.vcf.gz", [f"s{i}" for i in range(24)], 1, dp=False)
    extra = _cohort(tmp / "extra.vcf.gz", ["t0", "t1", "t2", "t3"], 7, dp=False)
    hot = _write(tmp / "hot.svar3", gt)
    cold = hot.compress(tmp / "cold.svar3")
    multi = _write(tmp / "multi.svar3", gt)
    with pytest.warns(SparseVar3AppendWarning):
        multi.append(extra)
    samples = [f"d{i}" for i in range(40)]
    vcf = _write_vcf(tmp / "hd.vcf.gz", samples, _hd_cohort(3, samples))
    hd = _build(tmp / "hd.svar3", vcf)
    return {
        "hot": hot.path,
        "cold": Path(cold),
        "multi": multi.path,
        "hapdict": hd.path,
    }


@pytest.mark.parametrize("name", ["hot", "cold", "multi", "hapdict"])
def test_io_modes_read_identically(stores, name):
    a = SparseVar3(stores[name], io="prefetch")
    b = SparseVar3(stores[name], io="mmap")
    _assert_same(_snapshot(a, []), _snapshot(b, []))
    assert a.verify() == b.verify()
    rng = np.random.default_rng(0)
    for c in a.contigs:
        n = 200
        starts = rng.integers(0, 1100, n)
        ends = starts + rng.integers(1, 300, n)
        samples = rng.integers(0, a.n_samples, n)
        ra = a._decode_pairs(c, starts, ends, samples)
        rb = b._decode_pairs(c, starts, ends, samples)
        assert np.array_equal(ra.offsets, rb.offsets)
        for k in ra.data:
            assert np.array_equal(ra.data[k], rb.data[k]), k
        ia = a._decode_pairs_ids(c, starts, ends, samples, subset=True)
        ib = b._decode_pairs_ids(c, starts, ends, samples, subset=True)
        assert ia.keys() == ib.keys()
        for k in ia:
            assert np.array_equal(ia[k], ib[k]), k


def test_io_modes_whole_tile_stream_identical(stores):
    """A batch reading every hap of a tile takes the streaming path."""
    a = SparseVar3(stores["hot"], io="prefetch")
    b = SparseVar3(stores["hot"], io="mmap")
    for t in range(0, 1300, 200):
        ra = a.decode("chr1", [(t, t + 200)])
        rb = b.decode("chr1", [(t, t + 200)])
        assert np.array_equal(ra.offsets, rb.offsets)
        for k in ra.data:
            assert np.array_equal(ra.data[k], rb.data[k]), k


def test_io_argument(stores):
    assert SparseVar3(stores["hot"])._io == "prefetch"
    with pytest.raises(ValueError, match="io must be"):
        SparseVar3(stores["hot"], io="nope")  # type: ignore[arg-type]
    assert SparseVar3(stores["hot"], io="mmap").with_fields([])._io == "mmap"
