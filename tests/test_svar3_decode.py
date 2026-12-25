"""SVAR3 read API: `SparseVar3.decode(missing=...)`, validation, parity with SVAR2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from genoray import MissingnessUnknownError, SparseVar2, SparseVar3
from vcfixture import Seq, VcfBuilder

from tests.data.fixtures import biallelic

Cell = list[tuple[int, int, bytes]]


def _cells(rag) -> list[Cell]:
    """Flatten a record Ragged to one sorted `(pos, ilen, allele)` list per cell."""
    pos = np.asarray(rag["pos"].data)
    ilen = np.asarray(rag["ilen"].data)
    off = np.asarray(rag["pos"].offsets)
    alleles = [a for cell in rag["allele"].to_ak().to_list() for a in cell]
    off = off if off.ndim == 1 else off[0]
    out: list[Cell] = []
    for i in range(len(off) - 1):
        lo, hi = int(off[i]), int(off[i + 1])
        out.append(
            sorted(
                (int(pos[j]), int(ilen[j]), bytes(alleles[j])) for j in range(lo, hi)
            )
        )
    return out


@pytest.fixture(scope="module")
def vcf_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("svar3_decode")
    return biallelic().write(tmp / "biallelic.vcf.gz", bgzip=True, index=True)


@pytest.fixture(scope="module")
def sv2(tmp_path_factory: pytest.TempPathFactory, vcf_path: Path) -> SparseVar2:
    out = tmp_path_factory.mktemp("svar2_oracle") / "store.svar2"
    SparseVar2.from_vcf(out, vcf_path, no_reference=True)
    return SparseVar2(out)


@pytest.fixture(scope="module")
def sv3(tmp_path_factory: pytest.TempPathFactory, vcf_path: Path) -> SparseVar3:
    out = tmp_path_factory.mktemp("svar3_store") / "store.svar3"
    SparseVar3.from_vcf(out, vcf_path, tile_size=16, block_size=2)
    return SparseVar3(out)


def test_properties(sv3: SparseVar3):
    assert sv3.contigs == ["chr1", "chr2"]
    assert sv3.available_samples == ["sample1", "sample2"]
    assert (sv3.n_samples, sv3.ploidy) == (2, 2)
    assert (sv3.tile_size, sv3.block_size) == (16, 2)
    assert sv3.missingness == "recorded"


def test_unknown_field_raises(sv3: SparseVar3):
    # Written without fields: nothing is available, so any key is unknown.
    assert sv3.available_fields == {}
    with pytest.raises(ValueError, match="not in this store"):
        SparseVar3(sv3.path, fields=["DP"])


def test_missingness_error_is_value_error():
    assert issubclass(MissingnessUnknownError, ValueError)


@pytest.mark.parametrize("contig", ["chr1", "chr2"])
def test_decode_matches_svar2(sv3: SparseVar3, sv2: SparseVar2, contig: str):
    regions = [(81_000, 82_000)]
    got = sv3.decode(contig, regions, missing=False)
    want = sv2.decode(contig, regions)
    assert got.shape == want.shape == (1, 2, 2, None)
    assert _cells(got) == _cells(want)
    assert np.asarray(got["pos"].data).dtype == np.int32
    assert np.asarray(got["ilen"].data).dtype == np.int32
    assert any(_cells(got))  # not vacuous


def test_decode_missing_dot_dot(sv3: SparseVar3):
    calls, missing = sv3.decode("chr1", [(81_000, 82_000)], missing=True)
    miss = _cells(missing)
    cs = _cells(calls)
    atom = (81261, 0, b"A")
    # sample1 (cells 0, 1) is ./. at 81262 G>A.
    assert atom in miss[0] and atom in miss[1]
    assert atom not in cs[0]
    # Ploid 1 carries `GAT>A` (0|1), which atomizes to the same G>A SNP plus
    # a deletion, so the atom is genuinely called there (SVAR2 agrees, see
    # `test_decode_matches_svar2`) as well as listed as a no-call from `./.`.
    assert cs[1] == [(81261, -2, b""), atom]
    # sample2 ploid 0/1 never lists it as missing.
    assert atom not in miss[2] and atom not in miss[3]


def test_decode_missing_half_call(sv3: SparseVar3):
    calls, missing = sv3.decode("chr2", [(81_000, 82_000)], missing=True)
    miss, cs = _cells(missing), _cells(calls)
    atom = (81261, 0, b"A")
    assert atom in miss[0] and atom not in cs[0]  # `.` allele
    assert atom in cs[1] and atom not in miss[1]  # `1` allele


def test_multiallelic_missing(tmp_path: Path):
    b = VcfBuilder(samples=["s1", "s2"], contigs=[("chr1", None)]).fmt("GT")
    b.record("chr1", 100, ref="G", alt=[Seq("C"), Seq("T")], gt=["./.", "1|2"])
    b.record("chr1", 110, ref="A", alt=[Seq("G")], gt=["0|1", "1|1"])
    vcf = b.write(tmp_path / "m.vcf.gz", bgzip=True, index=True)
    s3 = SparseVar3.from_vcf(tmp_path / "m.svar3", vcf, tile_size=8, block_size=2)
    assert s3 == 0
    s2 = SparseVar2.from_vcf(tmp_path / "m.svar2", vcf, no_reference=True)
    sv3, sv2 = SparseVar3(tmp_path / "m.svar3"), SparseVar2(tmp_path / "m.svar2")
    calls, missing = sv3.decode("chr1", [(0, 1000)], missing=True)
    assert _cells(calls) == _cells(sv2.decode("chr1", [(0, 1000)]))
    miss = _cells(missing)
    both = [(99, 0, b"C"), (99, 0, b"T")]
    assert miss[0] == both and miss[1] == both  # s1 ./. -> every atom, both ploids
    assert miss[2] == [] and miss[3] == []
    del s2


@pytest.mark.parametrize("tile_size", [4, 16, 1_000_000])
@pytest.mark.parametrize("block_size", [2, 4])
def test_small_tiles_same_answer(
    tmp_path: Path, vcf_path: Path, sv3: SparseVar3, tile_size: int, block_size: int
):
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, vcf_path, tile_size=tile_size, block_size=block_size)
    other = SparseVar3(out)
    for contig in ("chr1", "chr2"):
        for region in ([(81_000, 82_000)], [(81_262, 81_263)], [(0, 81_262)]):
            a, am = other.decode(contig, region, missing=True)
            b, bm = sv3.decode(contig, region, missing=True)
            assert _cells(a) == _cells(b)
            assert _cells(am) == _cells(bm)


def test_region_validation(sv3: SparseVar3):
    clamped = sv3.decode("chr1", [(-5, 81_300)])
    plain = sv3.decode("chr1", [(0, 81_300)])
    assert _cells(clamped) == _cells(plain)
    with pytest.raises(ValueError):
        sv3.decode("chr1", [(100, 50)])
    far = sv3.decode("chr1", [(10**9, 10**9 + 10)])
    assert all(c == [] for c in _cells(far))
    assert sv3.region_counts("chr1", [(10**9, 10**9 + 10)]).sum() == 0


def test_samples_select_and_reorder(sv3: SparseVar3):
    full = _cells(sv3.decode("chr1", [(81_000, 82_000)], missing=False))
    sub = sv3.decode("chr1", [(81_000, 82_000)], samples=["sample2", "sample1"])
    assert sub.shape == (1, 2, 2, None)
    assert _cells(sub) == full[2:] + full[:2]
    one = sv3.decode("chr1", [(81_000, 82_000)], samples="sample2")
    assert one.shape == (1, 1, 2, None)
    assert _cells(one) == full[2:]
    with pytest.raises(ValueError, match="not found"):
        sv3.decode("chr1", [(0, 10)], samples=["nope"])
    with pytest.raises(ValueError):
        sv3.decode("chr1", [(0, 10)], samples=[7])


def test_region_counts(sv3: SparseVar3):
    regs = [(81_000, 82_000), (0, 10)]
    counts = sv3.region_counts("chr1", regs)
    assert counts.shape == (2, 2, 2)
    lengths = sv3.decode("chr1", regs)["pos"].lengths
    assert counts.tolist() == np.asarray(lengths).reshape(2, 2, 2).tolist()
    sub = sv3.region_counts("chr1", regs, samples=["sample2"])
    assert sub.shape == (2, 1, 2)
    assert sub.tolist() == counts[:, 1:2].tolist()


def test_decode_pairs_matches_decode(sv3: SparseVar3):
    starts = [81_000, 81_262, 0]
    ends = [82_000, 81_263, 81_300]
    samples = ["sample2", "sample1", "sample1"]
    pairs, pmiss = sv3._decode_pairs("chr1", starts, ends, samples, missing=True)
    assert pairs.shape == (3, 2, None)
    pc, pm = _cells(pairs), _cells(pmiss)
    for i, (s, e, name) in enumerate(zip(starts, ends, samples)):
        calls, miss = sv3.decode("chr1", [(s, e)], samples=[name], missing=True)
        assert pc[2 * i : 2 * i + 2] == _cells(calls)
        assert pm[2 * i : 2 * i + 2] == _cells(miss)
    plain = sv3._decode_pairs("chr1", starts, ends, samples)
    assert _cells(plain) == pc


def test_public_decode_pairs_matches_decode(sv3: SparseVar3):
    """Unsorted, repeated pairs come back in caller order, for every input form."""
    regions = [(81_262, 81_263), (81_000, 82_000), (0, 81_300), (81_000, 82_000)]
    names = ["sample2", "sample1", "sample2", "sample2"]
    idx = [1, 0, 1, 1]
    for ov in ("variant", "pos"):
        want_c, want_m = [], []
        for r, name in zip(regions, names):
            c, m = sv3.decode(
                "chr1", [r], samples=[name], missing=True, regions_overlap=ov
            )
            want_c += _cells(c)
            want_m += _cells(m)
        assert any(want_c)
        for reg in (regions, np.array(regions), np.array(regions, np.int32)):
            for s in (
                names,
                np.array(names),
                np.array(names, object),
                idx,
                np.array(idx),
            ):
                c, m = sv3.decode_pairs(
                    "chr1", reg, s, missing=True, regions_overlap=ov
                )
                assert c.shape == m.shape == (4, 2, None)
                assert _cells(c) == want_c
                assert _cells(m) == want_m
        haps = np.array(idx)[:, None] * 2 + np.array([0, 1])
        two = sv3.decode_pairs("chr1", regions, haplotypes=haps, regions_overlap=ov)
        assert two.shape == (4, 2, None)
        assert _cells(two) == want_c
        one = sv3.decode_pairs(
            "chr1", regions, haplotypes=haps[:, 1], regions_overlap=ov
        )
        assert one.shape == (4, None)
        assert _cells(one) == want_c[1::2]


def test_decode_pairs_empty(sv3: SparseVar3):
    assert sv3.decode_pairs("chr1", [], []).shape == (0, 2, None)
    none = sv3.decode_pairs(
        "chr1", np.array([[0, 100_000]]), haplotypes=np.empty((1, 0), np.int64)
    )
    assert none.shape == (1, 0, None)


@pytest.mark.parametrize(
    ("regions", "kw", "match"),
    [
        ([(0, 1)], {}, "exactly one"),
        ([(0, 1)], dict(samples=[0], haplotypes=[0]), "exactly one"),
        ([(0, 1)], dict(samples=[0, 1]), "one entry per region"),
        ([(0, 1)], dict(samples=[2]), "out of range"),
        ([(0, 1)], dict(samples=["nope"]), "not found"),
        ([(0, 1)], dict(haplotypes=[4]), "out of range"),
        ([(0, 1)], dict(haplotypes=[-1]), "out of range"),
        ([(0, 1)], dict(haplotypes=[0.5]), "integers"),
        (np.array([[5, 1]]), dict(samples=[0]), "end must be >= start"),
        (np.array([5, 1]), dict(samples=[0, 0]), "shape"),
    ],
)
def test_decode_pairs_rejects(sv3: SparseVar3, regions, kw, match):
    with pytest.raises(ValueError, match=match):
        sv3.decode_pairs("chr1", regions, **kw)


def test_unknown_contig_message(sv3: SparseVar3):
    with pytest.raises(ValueError, match="not found in store"):
        sv3.decode("chrZ", [(0, 10)])


def test_contig_alias(sv3: SparseVar3):
    assert _cells(sv3.decode("1", [(81_000, 82_000)])) == _cells(
        sv3.decode("chr1", [(81_000, 82_000)])
    )


def _raw_cell(rag, cell: int) -> list[tuple[int, int, bytes]]:
    """One cell's calls in stored order (not sorted)."""
    pos = np.asarray(rag["pos"].data)
    ilen = np.asarray(rag["ilen"].data)
    off = np.asarray(rag["pos"].offsets)
    off = off if off.ndim == 1 else off[0]
    alleles = [a for c in rag["allele"].to_ak().to_list() for a in c]
    return [
        (int(pos[j]), int(ilen[j]), bytes(alleles[j]))
        for j in range(int(off[cell]), int(off[cell + 1]))
    ]


def test_decode_missing_requires_recorded(tmp_path: Path, sv3: SparseVar3):
    import json
    import shutil

    out = tmp_path / "unk.svar3"
    shutil.copytree(sv3.path, out)
    meta = json.loads((out / "meta.json").read_text())
    meta["missingness"] = "unknown"
    (out / "meta.json").write_text(json.dumps(meta))
    unk = SparseVar3(out)
    with pytest.raises(MissingnessUnknownError):
        unk.decode("chr1", [(0, 100_000)], missing=True)
    # Plain decode of an unknown store still works.
    assert unk.decode("chr1", [(81_000, 82_000)]).shape == (1, 2, 2, None)


def test_call_order_identical_across_tile_sizes(tmp_path: Path, vcf_path: Path):
    """Within a cell, call order (not just the set) is tile-size independent."""
    got = {}
    for tile in (4, 16, 1_000_000):
        out = tmp_path / f"o{tile}.svar3"
        SparseVar3.from_vcf(out, vcf_path, tile_size=tile, block_size=2)
        calls = SparseVar3(out).decode("chr1", [(0, 100_000)])
        got[tile] = [_raw_cell(calls, c) for c in range(4)]
    assert got[4] == got[16] == got[1_000_000]
    assert any(len(c) > 1 for c in got[4])  # not vacuous


def test_empty_region_inside_deletion(sv3: SparseVar3, sv2: SparseVar2):
    """Ruling R13: `[p, p)` strictly inside a deletion returns it; `[pos, pos)`
    at the deletion's start returns nothing. Matches SVAR2."""
    for contig in ("chr1", "chr2"):
        for p in (81_261, 81_262, 81_263, 81_264):
            got = sv3.decode(contig, [(p, p)])
            assert _cells(got) == _cells(sv2.decode(contig, [(p, p)])), (contig, p)
    start = _cells(sv3.decode("chr1", [(81_261, 81_261)]))
    assert all(c == [] for c in start)
    inside = _cells(sv3.decode("chr1", [(81_262, 81_262)]))
    assert any((81_261, -2, b"") in c for c in inside)
