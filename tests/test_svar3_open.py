"""SVAR3 open cost: one `meta.json` parse per `SparseVar3`, lazy name index."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from genoray import _core
from genoray._svar3 import SparseVar3

from tests.data.fixtures import biallelic

N_NAMES = 1_000_000


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("svar3_open")
    vcf = biallelic().write(tmp / "b.vcf.gz", bgzip=True, index=True)
    out = tmp / "store.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=16, block_size=2)
    return out


def _parses() -> int:
    return _core.PyMeta3._load_count()


def test_one_meta_parse_per_open(store: Path):
    sv = SparseVar3(store)
    before = _parses()
    sv = SparseVar3(store)
    for c in sv.contigs:
        sv._reader(c)
    assert _parses() - before == 1


def test_names_lazy_and_correct(store: Path):
    sv = SparseVar3(store)
    want = json.loads((store / "meta.json").read_text())["samples"]
    assert "_sample_idx" not in sv.__dict__
    assert sv.available_samples == want
    assert sv.n_samples == len(want)
    assert sv._sample_indices(want[-1]) == [len(want) - 1]
    assert "_sample_idx" in sv.__dict__


def test_open_1m_names(store: Path, tmp_path: Path):
    """A 1M-name meta.json (19 MB) opens fast: one Rust parse, no Python parse,
    and no name index until names are used."""
    big = tmp_path / "big.svar3"
    big.mkdir()
    meta = json.loads((store / "meta.json").read_text())
    # 25 contigs, each a symlink to the store's first one.
    src = meta["contigs"][0]
    names = [f"c{i}" for i in range(25)]
    for n in names:
        (big / n).symlink_to(store / src)
    meta["contigs"] = names
    meta["committed"] = {n: meta["committed"][src] for n in names}
    real = meta["samples"]
    meta["samples"] = real + [f"S{i:07d}" for i in range(N_NAMES - len(real))]
    (big / "meta.json").write_text(json.dumps(meta))
    SparseVar3(big)  # warm file cache
    before = _parses()
    t = time.perf_counter()
    sv = SparseVar3(big)
    for c in sv.contigs:
        sv._reader(c)
    dt = time.perf_counter() - t
    assert _parses() - before == 1
    assert sv.n_samples == N_NAMES
    assert "_sample_idx" not in sv.__dict__
    # Loose bound for a loaded host; the bench records the real number.
    assert len(sv.contigs) == 25
    assert dt < 2.0
    assert sv._sample_indices(f"S{N_NAMES - 3:07d}") == [N_NAMES - 1]
    np.testing.assert_array_equal(sv.available_samples[: len(real)], real)
