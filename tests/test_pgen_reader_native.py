"""Unit tests for the native `PgenReader` (`genoray._core`), independent of pgenlib."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from genoray._core import PgenReader

PGEN = Path(__file__).parent / "data" / "pgen_native" / "out" / "ld_blocks.pgen"

pytestmark = pytest.mark.skipif(
    not PGEN.exists(), reason="run tests/data/pgen_native/make_fixtures.py first"
)


def _n_samples() -> int:
    return sum(1 for _ in PGEN.with_suffix(".psam").open()) - 1


def _read(r: PgenReader, idx, ns: int):
    idx = np.asarray(idx, dtype=np.uint32)
    g = np.empty((len(idx), 2 * ns), np.int32)
    r.read_alleles_list(idx, g)
    return g


def test_unsorted_and_repeated_indices_match_sorted():
    ns = _n_samples()
    r = PgenReader(str(PGEN), ns)
    idx = np.array([900, 3, 3, 1500, 0, 901, 2999, 3])
    got = _read(r, idx, ns)
    for row, v in zip(got, idx):
        np.testing.assert_array_equal(row, _read(r, [v], ns)[0])


def test_sample_subset_follows_given_order():
    ns = _n_samples()
    r = PgenReader(str(PGEN), ns)
    full = _read(r, np.arange(50), ns).reshape(50, ns, 2)
    sub = np.array([ns - 1, 0, 5], dtype=np.uint32)
    r.set_samples(sub)
    got = _read(r, np.arange(50), 3).reshape(50, 3, 2)
    np.testing.assert_array_equal(got, full[:, sub])
    r.set_samples(None)
    np.testing.assert_array_equal(_read(r, np.arange(50), ns).reshape(50, ns, 2), full)


def test_errors():
    ns = _n_samples()
    r = PgenReader(str(PGEN), ns)
    with pytest.raises(RuntimeError):
        _read(r, [r.get_variant_ct()], ns)
    with pytest.raises(RuntimeError):
        r.set_samples(np.array([0, 0], dtype=np.uint32))
    with pytest.raises(RuntimeError):
        _read(r, [0], ns - 1)  # wrong buffer width
    with pytest.raises(RuntimeError):
        PgenReader(str(PGEN) + ".nope", ns)
    r.close()
    with pytest.raises(RuntimeError):
        _read(r, [0], ns)


def test_concurrent_reads_agree():
    ns = _n_samples()
    r = PgenReader(str(PGEN), ns)
    idx = np.arange(r.get_variant_ct())
    want = _read(r, idx, ns)
    outs: list[np.ndarray] = []

    def work():
        outs.append(_read(r, idx, ns))

    ts = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(outs) == 4
    for o in outs:
        np.testing.assert_array_equal(o, want)
