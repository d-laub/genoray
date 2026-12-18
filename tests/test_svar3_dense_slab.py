"""SVAR3 `dense_slab`: a dense uint8 marker x haplotype slab (LAI alphabet)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from genoray import MissingnessUnknownError, SparseVar2, SparseVar3
from vcfixture import Number, Seq, Type, VcfBuilder

from tests.data.fixtures import biallelic
from tests.test_svar3_robustness import _corrupt_chunks, _corrupt_hap_run

R, A, M, U, G = 0, 1, 2, 3, 4
TILE, BLOCK = 16, 2
SAMPLES = ["a", "b", "c"]  # haps a0=0 a1=1 b0=2 b1=3 c0=4 c1=5

# (1-based POS, REF, [ALT...], GTs a, b, c). 0-based positions in comments.
RECS = [
    (11, "A", ["G"], ["0|1", "0|0", "0|0"]),  # 10: SNP
    # 12: DEL anchored at 12 removing [13, 23), crossing tile 0 -> 1; c no-call
    (13, "CGTACGTACGT", ["C"], ["1|0", "0|0", "./."]),
    (19, "T", ["A"], ["1|0", "0|1", "0|0"]),  # 18: SNP, a0 also deleted here
    (21, "G", ["A", "C"], ["0|0", "1|2", "2|0"]),  # 20: multi-allelic SNP
    (31, "A", ["ATT"], ["0|1", "./.", "0|0"]),  # 30: INS (anchor kept)
    (31, "A", ["G"], ["0|1", "0|0", "1|0"]),  # 30: SNP at the INS anchor
]
POS = [10, 12, 13, 16, 18, 20, 22, 23, 30, 50, 1_000_000]
# Hap-major expectation with alleles=None: rows are haps 0..5.
WANT = np.array(
    [
        #  10 12 13 16 18 20 22 23 30 50 1e6
        [R, R, G, G, G, G, G, R, R, R, R],  # a0: DEL carrier (+ SNP at 18)
        [A, R, R, R, R, R, R, R, A, R, R],  # a1: SNP 10, INS + SNP at 30
        [R, R, R, R, R, A, R, R, M, R, R],  # b0: A at 20; no-call INS at 30
        [R, R, R, R, A, A, R, R, M, R, R],  # b1: SNP 18, C at 20
        [R, M, M, M, M, A, M, R, A, R, R],  # c0: DEL no-call, C at 20, SNP 30
        [R, M, M, M, M, M, M, R, R, R, R],  # c1: DEL no-call
    ],
    np.uint8,
)


def _vcf(tmp: Path, dp: bool = False) -> Path:
    bld = VcfBuilder(samples=SAMPLES, contigs=[("chr1", None)]).fmt("GT")
    if dp:
        bld = bld.fmt("DP", Number.ONE, Type.INTEGER)
    extra = {"DP": [10, 11, 12]} if dp else {}
    for pos, ref, alts, gts in RECS:
        bld.record("chr1", pos, ref=ref, alt=[Seq(a) for a in alts], gt=gts, **extra)
    return bld.write(tmp / "slab.vcf.gz", bgzip=True, index=True)


@pytest.fixture(scope="module")
def vcf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _vcf(tmp_path_factory.mktemp("slab_vcf"))


@pytest.fixture(scope="module")
def sv(tmp_path_factory: pytest.TempPathFactory, vcf: Path) -> SparseVar3:
    out = tmp_path_factory.mktemp("slab_store") / "s.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=TILE, block_size=BLOCK)
    return SparseVar3(out)


def test_codes_are_exposed():
    assert (
        SparseVar3.SLAB_REF,
        SparseVar3.SLAB_ALT,
        SparseVar3.SLAB_MISSING,
        SparseVar3.SLAB_UNKNOWN,
        SparseVar3.SLAB_GAP,
    ) == (R, A, M, U, G)


@pytest.mark.parametrize("layout", ["site", "hap"])
def test_every_code(sv: SparseVar3, layout: str):
    got = sv.dense_slab("chr1", POS, layout=layout)
    assert got.dtype == np.uint8 and got.flags.c_contiguous
    want = WANT if layout == "hap" else WANT.T
    np.testing.assert_array_equal(got, want)
    # chr-less contig spelling and an int64 array work too.
    again = sv.dense_slab("1", np.asarray(POS, np.int64), layout=layout)
    np.testing.assert_array_equal(again, want)


def test_alleles(sv: SparseVar3):
    # Marker 20 names A: b1's and c0's C are UNKNOWN; b0's A stays ALT.
    # Marker 30 names T: c0's and a1's G are UNKNOWN. Every other SNP
    # marker names its ALT.
    names = ["A", "A", "A", "A", "A", "A", "A", "A", "T", "A", "A"]
    names[0] = "G"
    want = WANT.copy()
    want[3, 5] = U
    want[4, 5] = U
    want[1, 8] = U
    want[4, 8] = U
    for alleles in (
        names,
        "".join(names),
        "".join(names).lower().encode(),
        np.array(names, dtype="S1"),
        np.frombuffer("".join(names).encode(), np.uint8),
    ):
        got = sv.dense_slab("chr1", POS, alleles=alleles, layout="hap")
        np.testing.assert_array_equal(got, want)
    # alleles=None: any SNP is ALT.
    np.testing.assert_array_equal(sv.dense_slab("chr1", POS, layout="hap"), WANT)


@pytest.mark.parametrize(
    "bad",
    [
        ["A"] * 3,  # wrong length
        ["N"] * len(POS),  # not a base
        ["AC"] + ["A"] * (len(POS) - 1),  # not one base
        np.zeros((len(POS), 1), np.uint8),  # not 1-D
    ],
)
def test_bad_alleles(sv: SparseVar3, bad):
    with pytest.raises(ValueError, match="allele"):
        sv.dense_slab("chr1", POS, alleles=bad)


def test_selection(sv: SparseVar3):
    # haplotypes= order (with repeats and (sample, ploid) pairs) = columns.
    sel = [5, 0, ("b", 1), 0]
    got = sv.dense_slab("chr1", POS, haplotypes=sel)
    np.testing.assert_array_equal(got, WANT[[5, 0, 3, 0]].T)
    got = sv.dense_slab("chr1", POS, haplotypes=np.array([[2, 0], [0, 1]]))
    np.testing.assert_array_equal(got, WANT[[4, 1]].T)
    # samples=: every ploid of each sample, in the given sample order.
    got = sv.dense_slab("chr1", POS, samples=["c", "a"], layout="hap")
    np.testing.assert_array_equal(got, WANT[[4, 5, 0, 1]])
    got = sv.dense_slab("chr1", POS, samples="b", layout="hap")
    np.testing.assert_array_equal(got, WANT[[2, 3]])
    with pytest.raises(ValueError, match="mutually exclusive"):
        sv.dense_slab("chr1", POS, samples=["a"], haplotypes=[0])
    with pytest.raises(TypeError, match="bare tuple"):
        sv.dense_slab("chr1", POS, haplotypes=(3, 1))
    with pytest.raises(ValueError, match="out of range"):
        sv.dense_slab("chr1", POS, haplotypes=[6])
    with pytest.raises(ValueError, match="not found"):
        sv.dense_slab("chr1", POS, samples=["zz"])


def test_out_reuse(sv: SparseVar3):
    out = np.full((len(POS), 6), 99, np.uint8)
    got = sv.dense_slab("chr1", POS, out=out)
    assert got is out
    np.testing.assert_array_equal(out, WANT.T)
    out[:] = 77
    sv.dense_slab("chr1", POS, out=out)
    np.testing.assert_array_equal(out, WANT.T)
    hap = np.empty((2, len(POS)), np.uint8)
    assert sv.dense_slab("chr1", POS, haplotypes=[1, 4], layout="hap", out=hap) is hap
    np.testing.assert_array_equal(hap, WANT[[1, 4]])


@pytest.mark.parametrize(
    "out, match",
    [
        (np.zeros((6, len(POS)), np.uint8), "shape"),  # hap shape for site
        (np.zeros((len(POS), 5), np.uint8), "shape"),
        (np.zeros((len(POS), 6), np.int8), "uint8"),
        (np.zeros((len(POS), 6), np.uint8, order="F"), "C-contiguous"),
        (np.zeros((len(POS), 12), np.uint8)[:, ::2], "C-contiguous"),
        ([[0] * 6] * len(POS), "numpy"),
    ],
)
def test_out_errors(sv: SparseVar3, out, match: str):
    with pytest.raises(ValueError, match=match):
        sv.dense_slab("chr1", POS, out=out)


def test_out_readonly(sv: SparseVar3):
    out = np.zeros((len(POS), 6), np.uint8)
    out.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        sv.dense_slab("chr1", POS, out=out)


@pytest.mark.parametrize(
    "positions",
    [[5, 4], [3, 3], [1, 2, 2, 9], [-1, 4], [[1, 2]], [1.5, 2.0], [0, 2**32]],
)
def test_bad_positions(sv: SparseVar3, positions):
    with pytest.raises(ValueError, match="positions"):
        sv.dense_slab("chr1", positions)


def test_empty_and_absent(sv: SparseVar3):
    got = sv.dense_slab("chr1", [])
    assert got.shape == (0, 6) and got.dtype == np.uint8
    assert sv.dense_slab("chr1", [], layout="hap").shape == (6, 0)
    assert sv.dense_slab("chr1", [3], haplotypes=[]).shape == (1, 0)
    # Positions with no site anywhere near are REF.
    far = sv.dense_slab("chr1", [0, 1, 5_000, 2**32 - 1])
    assert (far == R).all()


def test_bad_layout_and_contig(sv: SparseVar3):
    with pytest.raises(ValueError, match="layout"):
        sv.dense_slab("chr1", POS, layout="sites")
    with pytest.raises(ValueError, match="not found"):
        sv.dense_slab("chrZ", POS)


def test_unknown_missingness_raises(tmp_path: Path, sv: SparseVar3):
    out = tmp_path / "unk.svar3"
    shutil.copytree(sv.path, out)
    meta = json.loads((out / "meta.json").read_text())
    meta["missingness"] = "unknown"
    (out / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(MissingnessUnknownError):
        SparseVar3(out).dense_slab("chr1", POS)


def test_unknown_missingness_from_svar2(tmp_path: Path, vcf: Path):
    s2 = tmp_path / "s.svar2"
    SparseVar2.from_vcf(s2, vcf, no_reference=True)
    s3 = tmp_path / "s.svar3"
    SparseVar3.from_svar2(s3, s2, tile_size=TILE, block_size=BLOCK)
    sv = SparseVar3(s3)
    assert sv.missingness == "unknown"
    with pytest.raises(MissingnessUnknownError):
        sv.dense_slab("chr1", POS)
    # Enforced by the Rust reader too.
    with pytest.raises(ValueError, match="recorded"):
        sv._reader("chr1").dense_slab(
            np.asarray(POS, np.uint32), np.zeros((len(POS), 6), np.uint8)
        )


def test_corrupt_store_raises_oserror(tmp_path: Path, vcf: Path):
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=TILE, block_size=BLOCK)
    _corrupt_chunks(out)
    with pytest.raises(OSError, match="store is corrupt: SVAR3 chunk row"):
        SparseVar3(out).dense_slab("chr1", POS)


@pytest.mark.parametrize("legacy", [False, True], ids=["auto", "legacy"])
def test_corrupt_hap_run_is_lazy(tmp_path: Path, vcf: Path, legacy: bool):
    """Only selected haps' runs are read: corrupting block 0's hap 1 (and, in
    a legacy chunk, its neighbour) fails slabs over that hap, not over other
    blocks. `legacy` forces the per-haplotype layout with a FORMAT field."""
    out = tmp_path / "s.svar3"
    src = _vcf(tmp_path, dp=True) if legacy else vcf
    SparseVar3.from_vcf(
        out,
        src,
        tile_size=TILE,
        block_size=4,
        **({"format_fields": ["DP"]} if legacy else {}),
    )
    req = json.loads((out / "meta.json").read_text())["features"]["required"]
    assert ("hap_dict" in req) != legacy
    sv = SparseVar3(out)
    want = sv.dense_slab("chr1", POS, haplotypes=[4, 5], layout="hap")
    _corrupt_hap_run(out, "chr1", row=0, hap=1)
    sv = SparseVar3(out)
    with pytest.raises(OSError, match=r"store is corrupt: SVAR3 chunk row \d+"):
        sv.dense_slab("chr1", POS, haplotypes=[1])
    got = sv.dense_slab("chr1", POS, haplotypes=[4, 5], layout="hap")
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(got, WANT[[4, 5]])


# --- oracle: decode(missing=True) over 1-bp regions ---------------------------


def _oracle(sv: SparseVar3, contig: str, pos, alleles, haps) -> np.ndarray:
    """Site-major slab from `decode(missing=True)` of each `[p, p + 1)`
    (variant overlap), combined with the documented precedence."""
    rank = {R: 0, M: 1, A: 2, U: 3, G: 4}
    calls, miss = sv.decode(
        contig, [(p, p + 1) for p in pos], haplotypes=haps, missing=True
    )
    c_off = np.asarray(calls["pos"].offsets)
    m_off = np.asarray(miss["pos"].offsets)
    cpos = np.asarray(calls["pos"].data)
    cilen = np.asarray(calls["ilen"].data)
    cal = [a for cell in calls["allele"].to_ak().to_list() for a in cell]
    out = np.zeros((len(pos), len(haps)), np.uint8)
    for i, p in enumerate(pos):
        for j in range(len(haps)):
            cell = i * len(haps) + j
            codes = [R]
            for k in range(int(c_off[cell]), int(c_off[cell + 1])):
                if cilen[k] == 0:
                    ok = alleles is None or bytes(cal[k]) == alleles[i : i + 1]
                    codes.append(A if ok else U)
                elif cilen[k] < 0 and cpos[k] < p:
                    codes.append(G)
            if m_off[cell + 1] > m_off[cell]:
                codes.append(M)
            out[i, j] = max(codes, key=rank.__getitem__)
    return out


@pytest.mark.parametrize("tile", [4, 16, 1_000_000])
def test_matches_decode_oracle(tmp_path: Path, tile: int):
    vcf = biallelic().write(tmp_path / "b.vcf.gz", bgzip=True, index=True)
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=tile, block_size=2)
    sv = SparseVar3(out)
    rng = np.random.default_rng(tile)
    for contig in sv.contigs:
        calls = sv.decode(contig, [(0, 2**31 - 1)])
        sites = np.unique(np.asarray(calls["pos"].data))
        near = np.concatenate([sites, sites + 1, sites + 2, sites - 1])
        pos = np.unique(near[near >= 0])
        pos = np.sort(rng.choice(pos, min(len(pos), 300), replace=False))
        alleles = bytes(rng.choice(list(b"ACGT"), len(pos)).astype(np.uint8))
        H = sv.n_samples * sv.ploidy
        haps = rng.permutation(H).tolist()
        for al in (None, alleles):
            want = _oracle(sv, contig, pos.tolist(), al, haps)
            got = sv.dense_slab(contig, pos, alleles=al, haplotypes=haps)
            np.testing.assert_array_equal(got, want, err_msg=f"{contig} {al!r}")
            got = sv.dense_slab(contig, pos, alleles=al, haplotypes=haps, layout="hap")
            np.testing.assert_array_equal(got, want.T)


# --- review fixes ---------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_unsigned_unsorted_positions(sv: SparseVar3, dtype):
    from genoray._svar3 import _slab_positions

    # np.diff wraps on unsigned input: [5, 4] must still be refused, by the
    # Python validation itself (not only by the Rust backstop).
    for bad in ([5, 4], [3, 3]):
        with pytest.raises(ValueError, match="strictly increasing"):
            _slab_positions(np.array(bad, dtype))
        with pytest.raises(ValueError, match="strictly increasing"):
            sv.dense_slab("chr1", np.array(bad, dtype))
    got = sv.dense_slab("chr1", np.array([10, 20], dtype), haplotypes=[0, 4])
    np.testing.assert_array_equal(got, WANT[[0, 4]][:, [0, 5]].T)


def test_out_aliasing_positions(sv: SparseVar3):
    # A C-contiguous uint32 positions array is passed through uncopied, so
    # `out` can be a view of it: a ValueError, never a panic.
    pos = np.array([10, 12, 13, 16], np.uint32)
    out = pos.view(np.uint8).reshape(4, 4)
    with pytest.raises(ValueError, match="share memory"):
        sv.dense_slab("chr1", pos, haplotypes=[0, 1, 2, 3], out=out)
    # (`SparseVar3` copies alleles; the binding refuses aliasing too.)
    al = np.frombuffer(b"GAAA", np.uint8).copy()
    with pytest.raises(ValueError, match="share memory"):
        sv._reader("chr1").dense_slab(pos, al.reshape(4, 1), [0], al)


def test_rust_binding_raises_missingness_unknown(tmp_path: Path, vcf: Path):
    s2 = tmp_path / "s.svar2"
    SparseVar2.from_vcf(s2, vcf, no_reference=True)
    s3 = tmp_path / "s.svar3"
    SparseVar3.from_svar2(s3, s2, tile_size=TILE, block_size=BLOCK)
    r = SparseVar3(s3)._reader("chr1")
    with pytest.raises(MissingnessUnknownError, match="recorded"):
        r.dense_slab(np.asarray(POS, np.uint32), np.zeros((len(POS), 6), np.uint8))
    with pytest.raises(MissingnessUnknownError, match="recorded"):
        r.decode_batch([(0, 10_000)], None, True)


# --- multi-callset stores (append) -------------------------------------------

# Callset A (samples a, b: haps 0-3) and an appended callset B (sample c:
# haps 4, 5). 1-based POS; markers are 0-based.
A_RECS = [
    (11, "C", ["G"], ["1|0", "0|0"]),  # 10: A only
    (31, "ACCC", ["A"], ["0|1", "0|0"]),  # 30: DEL [31, 34), A only
    (51, "A", ["T"], ["1|0", "0|0"]),  # 50: in both
    (71, "A", ["C"], ["1|0", "0|0"]),  # 70: A's site; B has another
]
B_RECS = [
    (51, "A", ["T"], ["0|1"]),
    (71, "A", ["G"], ["1|0"]),  # 70: a different site at the same POS
    (91, "G", ["A"], ["1|0"]),  # 90: B only
]
APP_POS = [10, 30, 31, 33, 34, 50, 70, 90, 500]
APP_WANT = np.array(
    [
        #  10 30 31 33 34 50 70 90 500
        [A, R, R, R, R, A, A, M, R],
        [R, R, G, G, R, R, M, M, R],
        [R, R, R, R, R, R, M, M, R],
        [R, R, R, R, R, R, M, M, R],
        [M, M, M, M, R, R, A, A, R],
        [M, M, M, M, R, A, M, R, R],
    ],
    np.uint8,
)


def _app_vcf(tmp: Path, name: str, samples: list[str], recs) -> Path:
    bld = VcfBuilder(samples=samples, contigs=[("chr1", None)]).fmt("GT")
    for pos, ref, alts, gts in recs:
        bld.record("chr1", pos, ref=ref, alt=[Seq(x) for x in alts], gt=gts)
    return bld.write(tmp / f"{name}.vcf.gz", bgzip=True, index=True)


@pytest.mark.parametrize("tile, block", [(8, 2), (16, 4), (1_000_000, 8)])
def test_appended_callset_unknown_is_missing(tmp_path: Path, tile: int, block: int):
    """A site one callset lists and another does not is unknown for the
    other callset's haps (see `SparseVar3AppendWarning`): MISSING over its
    whole span, like a no-call of it. Positions in no callset stay REF."""
    from genoray import SparseVar3AppendWarning

    out = tmp_path / "s.svar3"
    va = _app_vcf(tmp_path, "a", ["a", "b"], A_RECS)
    SparseVar3.from_vcf(out, va, tile_size=tile, block_size=block)
    sv = SparseVar3(out)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(_app_vcf(tmp_path, "b", ["c"], B_RECS))
    sv = SparseVar3(out)
    np.testing.assert_array_equal(
        sv.dense_slab("chr1", APP_POS, layout="hap"), APP_WANT
    )
    np.testing.assert_array_equal(sv.dense_slab("chr1", APP_POS), APP_WANT.T)
    # One callset's haps alone, in any order.
    got = sv.dense_slab("chr1", APP_POS, samples=["c"], layout="hap")
    np.testing.assert_array_equal(got, APP_WANT[[4, 5]])
    got = sv.dense_slab("chr1", APP_POS, haplotypes=[5, 1], layout="hap")
    np.testing.assert_array_equal(got, APP_WANT[[5, 1]])
    # alleles naming G at 70: A's C call is UNKNOWN, B's G call ALT.
    al = "GAAAAAGAA"
    got = sv.dense_slab("chr1", APP_POS, alleles=al, haplotypes=[0, 4], layout="hap")
    assert got[:, 6].tolist() == [U, A]
    # Markers starting inside A's deletion (anchored at 30, before
    # positions[0]): B's haps still read it MISSING.
    got = sv.dense_slab("chr1", [33, 34], layout="hap")
    np.testing.assert_array_equal(got, APP_WANT[:, [3, 4]])
