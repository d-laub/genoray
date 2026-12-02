"""Issue #227: a negative region start must clamp to 0, not overflow in Rust."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from genoray import SparseVar2


def _lens(rag) -> list[int]:
    return rag["pos"].lengths.reshape(-1).tolist()


def test_decode_negative_start_matches_clamped(svar2_store: Path):
    sv = SparseVar2(svar2_store)
    clamped = sv.decode("chr1", [(0, 40)])
    neg = sv.decode("chr1", [(-1_000, 40)])
    assert _lens(neg) == _lens(clamped)
    assert sum(_lens(neg)) > 0
    np.testing.assert_array_equal(
        np.asarray(neg["pos"].data), np.asarray(clamped["pos"].data)
    )


def test_decode_window_entirely_below_zero_is_empty(svar2_store: Path):
    sv = SparseVar2(svar2_store)
    rag = sv.decode("chr1", [(-100, -50)])
    assert rag.shape[0] == 1
    assert sum(_lens(rag)) == 0


def test_decode_end_before_start_raises(svar2_store: Path):
    sv = SparseVar2(svar2_store)
    with pytest.raises(ValueError, match="end"):
        sv.decode("chr1", [(10, 5)])
    with pytest.raises(ValueError, match="end"):
        sv.decode("chr1", [(-5, -10)])


def test_region_counts_negative_start(svar2_store: Path):
    sv = SparseVar2(svar2_store)
    np.testing.assert_array_equal(
        sv.region_counts("chr1", [(-1_000, 40), (-100, -50)]),
        np.concatenate(
            [sv.region_counts("chr1", [(0, 40)]), sv.region_counts("chr1", [(0, 0)])]
        ),
    )
    with pytest.raises(ValueError, match="end"):
        sv.region_counts("chr1", [(10, 5)])


def test_range_readers_negative_start(svar2_store: Path):
    sv = SparseVar2(svar2_store)
    keys = ["vk_pos", "vk_key", "vk_off", "dense_pos", "dense_key", "n_regions"]
    want = sv.read_ranges("chr1", [0], [40])
    for got in (
        sv.read_ranges("chr1", [-500], [40]),
        sv._overlap_batch("chr1", [(-500, 40)]),
        sv._gather_ranges("chr1", sv._find_ranges("chr1", [-500], [40])),
    ):
        for k in keys:
            np.testing.assert_array_equal(np.asarray(got[k]), np.asarray(want[k]), k)
    with pytest.raises(ValueError, match="end"):
        sv.read_ranges("chr1", [10], [5])
    with pytest.raises(ValueError, match="end"):
        sv._find_ranges("chr1", [10], [5])


def test_chunk_streams_negative_start(svar2_store: Path):
    sv = SparseVar2(svar2_store)
    plan_neg = sv._ranges_chunk_plan("chr1", [-500], [40], None, None)
    plan_ok = sv._ranges_chunk_plan("chr1", [0], [40], None, None)
    assert plan_neg.n_regions == plan_ok.n_regions
    with pytest.raises(ValueError, match="end"):
        sv._ranges_chunk_plan("chr1", [10], [5], None, None)


# Audit regression: the v1 / PGEN / VCF readers already clamp negative starts.
_DDIR = Path(__file__).parent / "data"
_END = 81262


def test_svar1_negative_start_matches_clamped():
    from genoray import SparseVar

    sv = SparseVar(_DDIR / "biallelic.vcf.svar", "AF")
    np.testing.assert_array_equal(
        sv.var_ranges("chr1", [-1000], [_END]), sv.var_ranges("chr1", [0], [_END])
    )
    np.testing.assert_array_equal(
        sv.read_ranges("chr1", [-1000], [_END]).data,
        sv.read_ranges("chr1", [0], [_END]).data,
    )


def test_pgen_negative_start_matches_clamped():
    from genoray import PGEN

    p = PGEN(_DDIR / "biallelic.pgen")
    np.testing.assert_array_equal(p.read("chr1", -1000, _END), p.read("chr1", 0, _END))
    np.testing.assert_array_equal(
        p.n_vars_in_ranges("chr1", [-1000], [_END]),
        p.n_vars_in_ranges("chr1", [0], [_END]),
    )
    assert len(list(p.chunk("chr1", -1000, _END))) == len(
        list(p.chunk("chr1", 0, _END))
    )


def test_vcf_negative_start_matches_clamped():
    from genoray import VCF

    v = VCF(_DDIR / "biallelic.vcf.gz", phasing=True, dosage_field="DS")
    np.testing.assert_array_equal(v.read("chr1", -1000, _END), v.read("chr1", 0, _END))
    np.testing.assert_array_equal(
        v.n_vars_in_ranges("chr1", [-1000], [_END]),
        v.n_vars_in_ranges("chr1", [0], [_END]),
    )
