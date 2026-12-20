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
CHUNK_MODES = {"Genos", "Dosages", "GenosPhasingDosages"}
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

    def read_list(self, idxs, genos=None, phase=None, dosage=None):
        # pgenlib has no combined call: separate reads, as the pre-native code did.
        if phase is not None:
            self.read_alleles_and_phasepresent_list(idxs, genos, phase)
        elif genos is not None:
            self.read_alleles_list(idxs, genos)
        if dosage is not None:
            self.read_dosages_list(idxs, dosage)

    def close(self):
        self._r.close()


def _oracle_pgen(path: Path, dosage_path: Path | None = None, **kw) -> PGEN:
    p = PGEN(path, dosage_path=dosage_path, **kw)
    n = len(p.available_samples)
    p._geno_pgen = _OracleReader(str(path), n)
    p._dose_pgen = (
        p._geno_pgen if dosage_path is None else _OracleReader(str(dosage_path), n)
    )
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


def _compare_all(new: PGEN, old: PGEN, modes=MODES):
    for contig in new.contigs:
        pos = new._index.filter(new._index["CHROM"] == contig)["POS"].to_numpy() - 1
        lo, hi = int(pos.min()), int(pos.max()) + 1
        mid = (lo + hi) // 2
        starts = np.array([lo, mid, hi - 1], dtype=np.int64)
        ends = np.array([mid, hi, hi], dtype=np.int64)
        for m in modes:
            nm, om = getattr(new, m), getattr(old, m)
            _same(new.read(contig, lo, hi, nm), old.read(contig, lo, hi, om))
            _same(
                new.read_ranges(contig, starts, ends, nm),
                old.read_ranges(contig, starts, ends, om),
            )
            mem = max(2, len(pos) // 4) * new._mem_per_variant(nm)
            _same(
                list(new.chunk(contig, lo, hi, mem, nm)),
                list(old.chunk(contig, lo, hi, mem, om)),
            )
            _same(
                [list(g) for g in new.chunk_ranges(contig, starts, ends, mem, nm)],
                [list(g) for g in old.chunk_ranges(contig, starts, ends, mem, om)],
            )


@pytest.mark.parametrize("name", ["ld_blocks", "biallelic_unphased", "dosage_ds"])
def test_filter_matches_pgenlib(name: str):
    """A filter makes the physical variant ids non-contiguous."""
    import polars as pl

    path = NATIVE_OUT / f"{name}.pgen"
    flt = (pl.col("POS") % 3) != 0
    new, old = PGEN(path, filter=flt), _oracle_pgen(path, filter=flt)
    assert len(new._index) < len(PGEN(path)._index)
    subset = new.available_samples[::-1][:7]
    for sub in (None, subset):
        new.set_samples(sub)
        old.set_samples(sub)
        _compare_all(new, old, ["Genos", "Dosages", "GenosPhasingDosages"])


def test_real_dose_pgen_as_separate_dosage_path():
    p = NATIVE_OUT / "multiallelic_dosage.dose.pgen"
    new = PGEN(p, dosage_path=p)
    old = _oracle_pgen(p, dosage_path=p)
    assert new._dose_pgen is not new._geno_pgen
    for sub in (None, new.available_samples[::-1][:5]):
        new.set_samples(sub)
        old.set_samples(sub)
        _compare_all(new, old, ["Dosages", "GenosDosages", "GenosPhasingDosages"])


def test_dosage_path_setter_with_active_subset():
    p = NATIVE_OUT / "dosage_ds.pgen"
    new, old = PGEN(p), _oracle_pgen(p)
    sub = new.available_samples[::-1][:9]
    new.set_samples(sub)
    old.set_samples(sub)
    new.dosage_path = p
    old._dose_pgen = _OracleReader(str(p), len(old.available_samples))
    old._dose_pgen.set_samples(old._s_idx)
    old._dose_path = p
    _compare_all(new, old, ["Dosages", "GenosPhasingDosages"])


def _n_samples(path: Path) -> int:
    return sum(1 for _ in path.with_suffix(".psam").open()) - 1


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_constructor_errors_match_pgenlib(path: Path):
    from genoray._core import PgenReader

    n = _n_samples(path)

    def outcome(f):
        try:
            f().close()
        except Exception as e:  # noqa: BLE001
            msg = e.args[0]
            return type(e), msg.decode() if isinstance(msg, bytes) else msg
        return None

    old = outcome(lambda: pgenlib.PgenReader(str(path).encode(), n))
    new = outcome(lambda: PgenReader(str(path), n))
    assert (old is None) == (new is None)
    if old is not None:
        assert old[0] is new[0] is RuntimeError
        if "multiallelic" in old[1]:
            assert old[1] == new[1]
    # wrong sample count, missing and junk files all raise RuntimeError in both
    for bad_n in {n + 1, n + 5}:
        if old is None:
            for mk in (
                lambda: pgenlib.PgenReader(str(path).encode(), bad_n),
                lambda: PgenReader(str(path), bad_n),
            ):
                with pytest.raises(RuntimeError):
                    mk()


def test_missing_and_junk_files_raise_runtime_error(tmp_path):
    from genoray._core import PgenReader

    junk = tmp_path / "junk.pgen"
    junk.write_bytes(b"not a pgen at all")
    for f in (tmp_path / "missing.pgen", junk):
        with pytest.raises(RuntimeError):
            pgenlib.PgenReader(str(f).encode(), 3)
        with pytest.raises(RuntimeError):
            PgenReader(str(f), 3)


def test_many_sparse_runs_across_blocks():
    """Random sparse ids on a file spanning two 65,536-variant blocks."""
    from genoray._core import PgenReader

    path = NATIVE_OUT / "two_contigs.pgen"
    n = _n_samples(path)
    old, new = _OracleReader(str(path), n), PgenReader(str(path), n)
    nv = new.get_variant_ct()
    assert nv > 65536
    rng = np.random.default_rng(1)
    for k in (1, 5, 300):
        for idx in (
            np.sort(rng.choice(nv, k, replace=False)),
            rng.choice(nv, k, replace=False),  # unsorted
            np.array([65535, 65536, 65537, 0, 65536][: k + 0 if k < 5 else 5]),
        ):
            idx = idx.astype(np.uint32)
            a = np.empty((len(idx), 2 * n), np.int32)
            b = np.empty_like(a)
            pa, pb = np.empty((len(idx), n), bool), np.empty((len(idx), n), bool)
            da, db = (
                np.empty((len(idx), n), np.float32),
                np.empty((len(idx), n), np.float32),
            )
            old.read_alleles_and_phasepresent_list(idx, a, pa)
            new.read_list(idx, b, pb, db)
            old.read_dosages_list(idx, da)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(pa, pb)
            np.testing.assert_array_equal(da, db)


def test_svar1_from_pgen_matches_pgenlib_built_store(tmp_path, monkeypatch):
    """The SVAR1 store written through the native reader equals one written through pgenlib."""
    import genoray._svar._convert as conv
    from genoray import SparseVar

    path = NATIVE_OUT / "dosage_ds.pgen"
    samples = PGEN(path).available_samples
    kw = dict(max_mem="1g", with_dosages=True, n_jobs=1)
    for name, sub in (("all", None), ("sub", samples[::-1][:11])):
        pg = PGEN(path, dosage_path=path)
        new_out, old_out = tmp_path / f"new_{name}.svar", tmp_path / f"old_{name}.svar"
        SparseVar.from_pgen(new_out, pg, samples=sub, **kw)
        with monkeypatch.context() as mp:
            mp.setattr(conv, "PgenReader", _SortedOracle)
            SparseVar.from_pgen(
                old_out, PGEN(path, dosage_path=path), samples=sub, **kw
            )
        for f in sorted(p for p in old_out.rglob("*") if p.is_file()):
            rel = f.relative_to(old_out)
            if rel.name == "metadata.json":
                continue
            assert (new_out / rel).read_bytes() == f.read_bytes(), rel


class _SortedOracle(_OracleReader):
    """pgenlib behind the reader interface, for `_process_contig_pgen`'s own sort handling."""
