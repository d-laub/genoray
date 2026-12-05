"""SVAR3 reader capabilities for GVL / LAI consumers.

- `haplotypes=`: haplotype-level selection on `decode`, `region_counts`,
  `region_ilen` and `ilen_prefix` (shape `(R, H, ...)`).
- `region_ilen`: per-(region, hap) length change with GVL's clipping rule,
  checked against the same walk over `decode`'s calls.
- `regions_overlap=`: `"variant"` (default, unchanged) or `"pos"` (POS in
  `[start, end)`) on `decode`, `region_counts` and `call_rate`.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar3

from tests.test_svar3_ilen_prefix import SAMPLES, TILE, _write

# chr1 (0-based) from test_svar3_ilen_prefix.RECS, tiles of 16 bp:
#   SNP 4; INS +3 at 9; DEL -9 at 13 removing [14, 23) (tiles 0-1);
#   DEL -39 at 29 removing [30, 69) (tiles 1-4); long INS +21 at 39;
#   DEL -2 at 69 removing [70, 72); INS +1 at 119.
EDGES = sorted(
    {0, 4, 5, 9, 10, 13, 14, 15, 16, 17, 22, 23, 29, 30, 31, 32, 39, 40}
    | {47, 48, 50, 64, 68, 69, 70, 71, 72, 80, 119, 120, 128, 200}
)


@pytest.fixture(scope="module")
def sv(tmp_path_factory: pytest.TempPathFactory) -> SparseVar3:
    tmp = tmp_path_factory.mktemp("caps")
    out = tmp / "s.svar3"
    # block_size 4 at ploidy 2: blocks of 4 and 2 haps.
    SparseVar3.from_vcf(
        out, _write(tmp, "in", SAMPLES), tile_size=TILE, block_size=4, ilen_prefix=True
    )
    return SparseVar3(out)


def _cell(rag, *idx) -> list[tuple[int, int, bytes]]:
    """Cell `idx`'s `(pos, ilen, allele)` calls, in order."""
    i = int(np.ravel_multi_index(idx, rag.shape[:-1]))
    pos = np.asarray(rag["pos"].data)
    ilen = np.asarray(rag["ilen"].data)
    off = np.asarray(rag["pos"].offsets)
    off = off if off.ndim == 1 else off[0]
    alleles = [a for cell in rag["allele"].to_ak().to_list() for a in cell]
    return [
        (int(pos[j]), int(ilen[j]), bytes(alleles[j]))
        for j in range(int(off[i]), int(off[i + 1]))
    ]


def _cells(rag) -> list[list[tuple[int, int]]]:
    """Every leading cell's `(pos, ilen)` calls, flattened row-major."""
    pos = np.asarray(rag["pos"].data)
    ilen = np.asarray(rag["ilen"].data)
    off = np.asarray(rag["pos"].offsets)
    off = off if off.ndim == 1 else off[0]
    return [
        list(zip(pos[a:b].tolist(), ilen[a:b].tolist()))
        for a, b in itertools.pairwise(off.tolist())
    ]


def _gvl_ilen(calls: list[tuple[int, int]], qs: int, qe: int) -> int:
    """GVL `hap_diffs_svar2` over one hap's calls (in `decode` order)."""
    ref_idx, acc = qs, 0
    for pos, ilen in calls:
        end = pos - min(ilen, 0) + 1
        if end <= qs:
            continue
        if pos >= qe:
            break
        if qs <= pos < ref_idx:
            continue
        ref_idx = max(ref_idx, end)
        v = ilen
        if v < 0:
            v += max(qs - pos - 1, 0)
        v += max(end - qe, 0)
        acc += v
    return acc


# --- haplotypes= -------------------------------------------------------------


def test_haplotypes_flat_and_pairs(sv: SparseVar3):
    reg = [(0, 200), (13, 31), (64, 70)]
    full = sv.decode("chr1", reg)
    P = sv.ploidy
    flat = [5, 0, 3, 3]
    for sel in (
        flat,
        np.array(flat),
        [("s2", 1), ("s0", 0), (1, 1), ("s1", 1)],
        np.array([[2, 1], [0, 0], [1, 1], [1, 1]]),
    ):
        got = sv.decode("chr1", reg, haplotypes=sel)
        assert got.shape == (3, 4, None)
        for r in range(3):
            for j, h in enumerate(flat):
                assert _cell(got, r, j) == _cell(full, r, h // P, h % P)
    one = sv.decode("chr1", reg, haplotypes=4)
    assert one.shape == (3, 1, None)
    assert _cell(one, 1, 0) == _cell(full, 1, 2, 0)
    assert sv.decode("chr1", reg, haplotypes=[]).shape == (3, 0, None)


def test_haplotypes_missing_and_reductions(sv: SparseVar3):
    reg = [(0, 200), (13, 31)]
    haps = [3, 2]  # s1 hap 1, s1 hap 0 (a no-call at the 9-DEL)
    calls, miss = sv.decode("chr1", reg, haplotypes=haps, missing=True)
    fc, fm = sv.decode("chr1", reg, missing=True)
    for r in range(2):
        for j, h in enumerate(haps):
            assert _cell(calls, r, j) == _cell(fc, r, h // 2, h % 2)
            assert _cell(miss, r, j) == _cell(fm, r, h // 2, h % 2)
    assert _cell(miss, 1, 1) != []

    counts = sv.region_counts("chr1", reg, haplotypes=haps)
    assert counts.shape == (2, 2)
    np.testing.assert_array_equal(
        counts, sv.region_counts("chr1", reg).reshape(2, -1)[:, haps]
    )
    il = sv.region_ilen("chr1", reg, haplotypes=haps)
    assert il.shape == (2, 2) and il.dtype == np.int32
    np.testing.assert_array_equal(
        il, sv.region_ilen("chr1", reg).reshape(2, -1)[:, haps]
    )
    tiles = [0, 2, 9]
    pre = sv.ilen_prefix("chr1", tiles, haplotypes=haps)
    assert pre.shape == (3, 2)
    np.testing.assert_array_equal(
        pre, sv.ilen_prefix("chr1", tiles).reshape(3, -1)[:, haps]
    )


def test_haplotypes_errors(sv: SparseVar3):
    reg = [(0, 100)]
    with pytest.raises(ValueError, match="mutually exclusive"):
        sv.decode("chr1", reg, samples=["s0"], haplotypes=[0])
    for m in ("region_counts", "region_ilen"):
        with pytest.raises(ValueError, match="mutually exclusive"):
            getattr(sv, m)("chr1", reg, samples=["s0"], haplotypes=[0])
    with pytest.raises(ValueError, match="mutually exclusive"):
        sv.ilen_prefix("chr1", [0], samples=["s0"], haplotypes=[0])
    with pytest.raises(ValueError, match="out of range"):
        sv.decode("chr1", reg, haplotypes=[6])
    with pytest.raises(ValueError, match="out of range"):
        sv.decode("chr1", reg, haplotypes=[-1])
    with pytest.raises(ValueError, match="ploid"):
        sv.decode("chr1", reg, haplotypes=[("s0", 2)])
    with pytest.raises(ValueError, match="not found"):
        sv.decode("chr1", reg, haplotypes=[("nope", 0)])
    with pytest.raises(ValueError, match="haplotypes"):
        sv.decode("chr1", reg, haplotypes=[1.5])


# --- region_ilen ---------------------------------------------------------------


def test_region_ilen_matches_decode_walk(sv: SparseVar3):
    """Every `(qs, qe)` pair of interesting edges (deletion anchors, first
    and last removed bases, tile boundaries), empty regions included."""
    reg = [(a, b) for a in EDGES for b in EDGES if a <= b]
    for contig in sv.contigs:
        got = sv.region_ilen(contig, reg)
        assert got.dtype == np.int32
        assert got.shape == (len(reg), sv.n_samples, sv.ploidy)
        cells = _cells(sv.decode(contig, reg))
        n = sv.n_samples * sv.ploidy
        want = [
            _gvl_ilen(cells[i * n + h], qs, qe)
            for i, (qs, qe) in enumerate(reg)
            for h in range(n)
        ]
        np.testing.assert_array_equal(got.reshape(-1), want, contig)


def test_region_ilen_pairs_matches_cross(sv: SparseVar3):
    """`_region_ilen_pairs` row i equals `region_ilen` of (region i, sample
    i), as `_decode_pairs` does for `decode`."""
    rng = np.random.default_rng(0)
    e = np.array(EDGES)
    st = rng.choice(e, 40)
    en = st + rng.integers(0, 60, 40)
    smp = rng.integers(0, sv.n_samples, 40)
    got = sv._region_ilen_pairs("chr1", st, en, smp)
    assert got.dtype == np.int32
    assert got.shape == (40, sv.ploidy)
    for i in range(40):
        want = sv.region_ilen("chr1", [(st[i], en[i])], samples=[int(smp[i])])
        np.testing.assert_array_equal(got[i], want[0, 0])
    names = [sv.available_samples[i] for i in smp]
    np.testing.assert_array_equal(sv._region_ilen_pairs("chr1", st, en, names), got)
    with pytest.raises(ValueError, match="same length"):
        sv._region_ilen_pairs("chr1", st, en, smp[:3])


def test_region_ilen_hand_values(sv: SparseVar3):
    """s0 hap 0 carries INS +3 at 9 and DEL -39 at 29 (removes [30, 69));
    s0 hap 1 carries DEL -9 at 13 (removes [14, 23)) and long INS +21 at 39."""
    reg = [(0, 200), (32, 48), (48, 64), (0, 40), (60, 100), (29, 30), (50, 50)]
    got = sv.region_ilen("chr1", reg, samples="s0")[:, 0]
    assert got[:, 0].tolist() == [3 - 39 - 2, -16, -16, 3 - 10, -9 - 2, 0, 0]
    # Region [0, 40) clips the 9-DEL in full and stops before the INS at 40.
    assert got[3, 1] == -9 + 21
    # The tile-boundary region [16, 32) holds removed bases 16..22 of the 9-DEL.
    assert sv.region_ilen("chr1", [(16, 32)], haplotypes=[1]).tolist() == [[-7]]
    # Region length plus region_ilen is the haplotype length; never negative.
    full = sv.region_ilen("chr1", reg)
    lens = np.array([b - a for a, b in reg])[:, None, None]
    assert (lens + full >= 0).all()


def test_region_ilen_errors(sv: SparseVar3):
    assert sv.region_ilen("chr1", []).shape == (0, 3, 2)
    with pytest.raises(ValueError):
        sv.region_ilen("chr1", [(5, 1)])
    with pytest.raises(ValueError, match="not found"):
        sv.region_ilen("chrX", [(0, 1)])


# --- regions_overlap= ------------------------------------------------------------


def _windows(end: int, w: int) -> list[tuple[int, int]]:
    return [(s, min(s + w, end)) for s in range(0, end, w)]


def test_call_rate_pos_tiles_count_each_site_once(sv: SparseVar3):
    for w in (1, 7, 16, 30):
        win = _windows(200, w)
        var = sv.call_rate("chr1", win)
        pos = sv.call_rate("chr1", win, regions_overlap="pos")
        whole = sv.call_rate("chr1", [(0, 200)], regions_overlap="pos")
        key = ["pos", "ilen", "allele"]
        assert pos.select(key).equals(whole.select(key))
        assert pos["n_missing"].sum() == whole["n_missing"].sum()
        # Each row's POS is in its own window.
        starts = np.array([s for s, _ in win])[pos["region"].to_numpy()]
        ends = np.array([e for _, e in win])[pos["region"].to_numpy()]
        p = pos["pos"].to_numpy()
        assert ((p >= starts) & (p < ends)).all()
        # The default still lists a deletion in every window it overlaps.
        if w < 39:
            assert var.height > pos.height
    # Whole contig: both modes agree.
    a = sv.call_rate("chr1", [(0, 200)])
    b = sv.call_rate("chr1", [(0, 200)], regions_overlap="pos")
    assert a.equals(b)


def test_call_rate_default_is_variant(sv: SparseVar3):
    win = _windows(200, 16)
    assert sv.call_rate("chr1", win).equals(
        sv.call_rate("chr1", win, regions_overlap="variant")
    )
    with pytest.raises(ValueError, match="regions_overlap"):
        sv.call_rate("chr1", win, regions_overlap="record")


def test_decode_and_counts_pos(sv: SparseVar3):
    for w in (1, 16, 30):
        win = _windows(200, w)
        dec = sv.decode("chr1", win, regions_overlap="pos")
        whole = sv.decode("chr1", [(0, 200)], regions_overlap="pos")
        n = sv.n_samples * sv.ploidy
        cells = _cells(dec)
        tiled = [sum((cells[r * n + h] for r in range(len(win))), []) for h in range(n)]
        assert tiled == _cells(whole)
        for r, (s, e) in enumerate(win):
            for h in range(n):
                assert all(s <= p < e for p, _ in cells[r * n + h])
        counts = sv.region_counts("chr1", win, regions_overlap="pos")
        np.testing.assert_array_equal(
            counts.sum(0), sv.region_counts("chr1", [(0, 200)])[0]
        )
    # Tile 3, [48, 64), holds only bases the 29-DEL removes: variant mode
    # reports the deletion there, pos mode nothing.
    assert any(_cells(sv.decode("chr1", [(48, 64)])))
    assert not any(_cells(sv.decode("chr1", [(48, 64)], regions_overlap="pos")))
    # Missing records follow the same rule (s1 hap 0 is a no-call at 13).
    _, m = sv.decode(
        "chr1", [(14, 20)], haplotypes=[2], missing=True, regions_overlap="pos"
    )
    assert _cells(m) == [[]]
    _, m = sv.decode("chr1", [(14, 20)], haplotypes=[2], missing=True)
    assert _cells(m) == [[(13, -9)]]
    with pytest.raises(ValueError, match="regions_overlap"):
        sv.decode("chr1", [(0, 1)], regions_overlap="POS")
    with pytest.raises(ValueError, match="regions_overlap"):
        sv.region_counts("chr1", [(0, 1)], regions_overlap="x")


def test_fields_ride_along_with_haplotypes(tmp_path: Path):
    """`haplotypes=` and `regions_overlap=` keep `fields=` values aligned."""
    from tests.data.fixtures import biallelic

    vcf = biallelic().write(tmp_path / "b.vcf.gz", bgzip=True, index=True)
    out = tmp_path / "f.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=16, block_size=2, format_fields=["DS"])
    sv = SparseVar3(out, fields=["DS"])
    reg = [(81_000, 82_000), (81_262, 81_270)]
    full = sv.decode("chr1", reg)
    n = sv.n_samples * sv.ploidy
    haps = list(range(n))[::-1]
    for ov in ("variant", "pos"):
        got = sv.decode("chr1", reg, haplotypes=haps, regions_overlap=ov)
        ref = full if ov == "variant" else sv.decode("chr1", reg, regions_overlap=ov)
        ds, ref_ds = np.asarray(got["DS"].data), np.asarray(ref["DS"].data)
        off, ref_off = (np.asarray(x["pos"].offsets) for x in (got, ref))
        off = off if off.ndim == 1 else off[0]
        ref_off = ref_off if ref_off.ndim == 1 else ref_off[0]
        for r in range(len(reg)):
            for j, h in enumerate(haps):
                a, b = off[r * n + j], off[r * n + j + 1]
                c, d = ref_off[r * n + h], ref_off[r * n + h + 1]
                np.testing.assert_array_equal(ds[a:b], ref_ds[c:d])


def test_haplotypes_bare_tuple_rejected(sv: SparseVar3):
    reg = [(0, 100)]
    for bad in ((3, 1), ("s1", 1), (0,)):
        with pytest.raises(TypeError, match="bare tuple"):
            sv.decode("chr1", reg, haplotypes=bad)
    with pytest.raises(TypeError, match="bare tuple"):
        sv.region_ilen("chr1", reg, haplotypes=(3, 1))
    # The fixes named in the message work.
    flat = sv.decode("chr1", reg, haplotypes=[3, 1])
    pair = sv.decode("chr1", reg, haplotypes=[("s1", 1)])
    assert flat.shape == (1, 2, None)
    assert _cell(pair, 0, 0) == _cell(flat, 0, 0)


def test_snp_before_overlapping_deletion_same_pos(tmp_path: Path):
    """A SNP and a deletion at one POS on one hap: SVAR3 orders the SNP first
    (R24), so `region_ilen` applies the SNP and skips the overlapped deletion."""
    recs = [
        ("chr1", 10, "A", "G", ["1|0"]),  # SNP at 0-based 9
        ("chr1", 10, "ACGT", "A", ["1|0"]),  # DEL -3 at 0-based 9
    ]
    out = tmp_path / "o.svar3"
    SparseVar3.from_vcf(out, _write(tmp_path, "o", ["s0"], recs), tile_size=TILE)
    sv = SparseVar3(out)
    got = sv.decode("chr1", [(0, 50)], haplotypes=[0])
    assert [(p, i) for p, i, _ in _cell(got, 0, 0)] == [(9, 0), (9, -3)]
    assert sv.region_ilen("chr1", [(0, 50)], haplotypes=[0]).tolist() == [[0]]
    assert _gvl_ilen([(9, 0), (9, -3)], 0, 50) == 0
    # The deletion alone (hap 1 carries neither) is not skipped when alone.
    only = [("chr1", 10, "ACGT", "A", ["1|0"])]
    out2 = tmp_path / "o2.svar3"
    SparseVar3.from_vcf(out2, _write(tmp_path, "o2", ["s0"], only), tile_size=TILE)
    assert SparseVar3(out2).region_ilen("chr1", [(0, 50)], haplotypes=[0]).tolist() == [
        [-3]
    ]
