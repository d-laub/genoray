"""Differential test: `genoray.PGEN` (native `pgen-codec` reader) vs the pgenlib oracle.

pgenlib is a test-only dependency here. `_OracleReader` re-implements, on top of
`pgenlib.PgenReader`, the exact reader interface `PGEN` expects (sample order, missing
sentinels) so that every public `PGEN` read method runs once per backend and the outputs
must be identical. Fixtures pgenlib cannot open (multiallelic files need allele offsets it
is never given) are skipped; those are covered by the codec's golden tests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pgenlib = pytest.importorskip("pgenlib")

from genoray._pgen import PGEN  # noqa: E402

DATA = Path(__file__).parent / "data"
NATIVE_OUT = DATA / "pgen_native" / "out"
FIXTURES = sorted(
    p
    for p in [*DATA.glob("*.pgen"), *NATIVE_OUT.glob("*.pgen")]
    if not p.name.endswith(".dose.pgen") and p.with_suffix(".psam").exists()
)

# chunking shares the read path; two modes cover genos-only and everything at once.
CHUNK_MODES = {"Genos", "GenosPhasingDosages"}
MODES = ["Genos", "Dosages", "GenosPhasing", "GenosDosages", "GenosPhasingDosages"]


class _OracleReader:
    """pgenlib behind the native reader's interface."""

    def __init__(self, path: str, n_samples: int):
        self._r = pgenlib.PgenReader(path.encode(), n_samples)
        self._unsorter: np.ndarray | None = None

    def set_samples(self, idx):
        if idx is None:
            self._r.change_sample_subset(None)
            self._unsorter = None
            return
        idx = np.ascontiguousarray(idx, dtype=np.uint32)
        sorter = np.argsort(idx, kind="stable")
        self._r.change_sample_subset(idx[sorter])
        self._unsorter = np.argsort(sorter, kind="stable")

    def _reorder(self, a, axis_len_ploidy):
        if self._unsorter is None:
            return a
        n = len(self._unsorter)
        v = a.shape[0]
        return a.reshape(v, n, axis_len_ploidy)[:, self._unsorter].reshape(a.shape)

    def read_alleles_list(self, idxs, out):
        self._r.read_alleles_list(idxs, out)
        out[:] = self._reorder(out, 2)
        out[out == -9] = -1

    def read_alleles_and_phasepresent_list(self, idxs, out, phase):
        self._r.read_alleles_and_phasepresent_list(idxs, out, phase)
        out[:] = self._reorder(out, 2)
        phase[:] = self._reorder(phase, 1)
        out[out == -9] = -1

    def read_dosages_list(self, idxs, out):
        self._r.read_dosages_list(idxs, out)
        out[:] = self._reorder(out, 1)
        out[out == -9] = np.nan

    def close(self):
        self._r.close()


def _oracle_pgen(path: Path) -> PGEN:
    p = PGEN(path)
    p._geno_pgen = p._dose_pgen = _OracleReader(str(path), len(p.available_samples))
    return p


def _flat(x):
    if isinstance(x, np.ndarray):
        return [x]
    if isinstance(x, (tuple, list)):
        return [a for y in x for a in _flat(y)]
    return _flat(list(x))  # generator


def _same(a, b):
    fa, fb = _flat(a), _flat(b)
    assert len(fa) == len(fb)
    for x, y in zip(fa, fb):
        assert x.dtype == y.dtype and x.shape == y.shape
        np.testing.assert_array_equal(x, y)


def _openable(path: Path) -> bool:
    try:
        pgenlib.PgenReader(str(path).encode()).close()
    except RuntimeError:
        return False
    return True


def _subsets(samples: list[str]):
    yield None
    if len(samples) > 1:
        yield samples[::-1]
        rng = np.random.default_rng(0)
        k = max(1, len(samples) // 2)
        yield [samples[i] for i in rng.permutation(len(samples))[:k]]
    yield samples[:1]


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_pgen_matches_pgenlib(path: Path):
    if not _openable(path):
        pytest.skip("pgenlib cannot open this fixture (multiallelic)")
    new, old = PGEN(path), _oracle_pgen(path)

    for subset in _subsets(new.available_samples):
        new.set_samples(subset)
        old.set_samples(subset)
        for contig in new.contigs:
            pos = new._index.filter(new._index["CHROM"] == contig)["POS"].to_numpy() - 1
            lo, hi = int(pos.min()), int(pos.max()) + 1
            mid = (lo + hi) // 2
            starts = np.array([lo, mid, lo + 1, hi - 1], dtype=np.int64)
            ends = np.array([mid, hi, mid + 1, hi], dtype=np.int64)
            for m in MODES:
                nm, om = getattr(new, m), getattr(old, m)
                _same(new.read(contig, lo, hi, nm), old.read(contig, lo, hi, om))
                _same(new.read(contig, mid, hi, nm), old.read(contig, mid, hi, om))
                _same(
                    new.read_ranges(contig, starts, ends, nm),
                    old.read_ranges(contig, starts, ends, om),
                )
                if m not in CHUNK_MODES:
                    continue
                # budget for ~5 chunks per contig (>= 2 variants each)
                mem = max(2, len(pos) // 5) * new._mem_per_variant(nm)
                _same(
                    list(new.chunk(contig, lo, hi, mem, nm)),
                    list(old.chunk(contig, lo, hi, mem, om)),
                )
                _same(
                    [list(g) for g in new.chunk_ranges(contig, starts, ends, mem, nm)],
                    [list(g) for g in old.chunk_ranges(contig, starts, ends, mem, om)],
                )


def test_dosage_path_matches_pgenlib(tmp_path):
    """A separate biallelic dosage .pgen next to the hardcall file."""
    p = NATIVE_OUT / "dosage_ds.pgen"
    if not p.exists():
        pytest.skip("fixtures not generated")
    new = PGEN(p, dosage_path=p)
    old = _oracle_pgen(p)
    old._dose_pgen = _OracleReader(str(p), len(old.available_samples))
    old._dose_path = p
    for subset in _subsets(new.available_samples):
        new.set_samples(subset)
        old.set_samples(subset)
        old._dose_pgen.set_samples(None if subset is None else old._s_idx)
        for c in new.contigs:
            _same(
                new.read(c, 0, 10**9, new.GenosPhasingDosages),
                old.read(c, 0, 10**9, old.GenosPhasingDosages),
            )
