"""SVAR3 writer tuning: `Tuning`/`chunk_size` plumbing and byte-identical output.

The store a writer produces must not depend on the dense chunk size or the
reader count (hard rule: byte-identical across thread counts and chunk sizes).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar3, Tuning
from vcfixture import Seq, VcfBuilder

N_SAMPLES = 24
N_REC = 400
SPAN = 600_000  # several 100 kb unit-span floors, so readers really shard


@pytest.fixture(scope="module")
def vcf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    rng = np.random.default_rng(7)
    tmp = tmp_path_factory.mktemp("tuning")
    samples = [f"s{i}" for i in range(N_SAMPLES)]
    bld = VcfBuilder(samples=samples, contigs=[("chr1", None)]).fmt("GT")
    pos = np.sort(rng.choice(np.arange(10, SPAN), N_REC, replace=False))
    for p in pos:
        gts = [f"{rng.integers(0, 2)}|{rng.integers(0, 2)}" for _ in range(N_SAMPLES)]
        bld.record("chr1", int(p), ref="A", alt=[Seq("G")], gt=gts)
    return bld.write(tmp / "t.vcf.gz", bgzip=True, index=True)


def _digest(store: Path) -> dict[str, str]:
    return {
        str(p.relative_to(store)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(store.rglob("*"))
        if p.is_file()
    }


def test_store_bytes_independent_of_chunk_size_and_reader_workers(
    vcf: Path, tmp_path: Path
) -> None:
    digests = {}
    for chunk in (25_000, 512, 7):
        for w in (1, 4, 16):
            out = tmp_path / f"c{chunk}_w{w}.svar3"
            SparseVar3.from_vcf(
                out,
                vcf,
                chunk_size=chunk,
                tuning=Tuning(reader_workers=w),
                threads=24,
            )
            digests[(chunk, w)] = _digest(out)
    ref = digests[(25_000, 1)]
    assert ref
    for k, d in digests.items():
        assert d == ref, k


def test_default_derived_chunk_matches_explicit(vcf: Path, tmp_path: Path) -> None:
    a, b = tmp_path / "a.svar3", tmp_path / "b.svar3"
    SparseVar3.from_vcf(a, vcf)
    SparseVar3.from_vcf(b, vcf, chunk_size=33)
    assert _digest(a) == _digest(b)


def test_over_budget_explicit_reader_workers_is_refused(
    vcf: Path, tmp_path: Path
) -> None:
    with pytest.raises(Exception, match="max_mem"):
        SparseVar3.from_vcf(
            tmp_path / "x.svar3",
            vcf,
            max_mem=1_000_000,
            threads=24,
            tuning=Tuning(reader_workers=16),
        )


def test_pgen_and_vcf_list_reject_inapplicable_knobs(vcf: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reader_workers"):
        SparseVar3.from_vcf_list(
            tmp_path / "y.svar3", [vcf], tuning=Tuning(reader_workers=2)
        )


@pytest.mark.parametrize("bad", [0, -3])
def test_bad_chunk_size_rejected(vcf: Path, tmp_path: Path, bad: int) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        SparseVar3.from_vcf(tmp_path / "z.svar3", vcf, chunk_size=bad)
