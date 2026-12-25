"""SVAR3 INFO (per callset) and FORMAT (per chunk) fields (Task 10).

INFO lives once per callset in `callsets/{i}/info/{name}.bin`, parallel to the
callset site list (SNP rows then indel rows). FORMAT lives in each chunk's
`fields` section, routed like the carriers (sparse values per hap, dense runs
per sample). `decode` returns selected fields as extra `Ragged` fields named
as in SVAR2.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from genoray import FormatField, SparseVar2, SparseVar3
from vcfixture import Number, Seq, Type, VcfBuilder

from tests.data.fixtures import biallelic


def _rows(rag, field_names: list[str]) -> list[list[tuple]]:
    """Per cell, sorted `(pos, ilen, allele, *fields)` tuples (NaN -> 'nan')."""
    pos = np.asarray(rag["pos"].data)
    ilen = np.asarray(rag["ilen"].data)
    off = np.asarray(rag["pos"].offsets)
    off = off if off.ndim == 1 else off[0]
    alleles = [a for cell in rag["allele"].to_ak().to_list() for a in cell]
    cols = [np.asarray(rag[f].data) for f in field_names]

    def norm(x):
        x = x.item()
        return "nan" if isinstance(x, float) and math.isnan(x) else x

    out = []
    for i in range(len(off) - 1):
        lo, hi = int(off[i]), int(off[i + 1])
        out.append(
            sorted(
                (int(pos[j]), int(ilen[j]), bytes(alleles[j]))
                + tuple(norm(c[j]) for c in cols)
                for j in range(lo, hi)
            )
        )
    return out


# ------------------------------------------------------------------ SVAR2 parity


@pytest.fixture(scope="module")
def bial_vcf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("svar3_fields")
    return biallelic().write(tmp / "biallelic.vcf.gz", bgzip=True, index=True)


@pytest.mark.parametrize("tile_size", [16, 1_000_000])
@pytest.mark.parametrize("block_size", [2, 4])
def test_format_ds_matches_svar2(
    tmp_path: Path, bial_vcf: Path, tile_size: int, block_size: int
):
    SparseVar2.from_vcf(
        tmp_path / "s.svar2", bial_vcf, no_reference=True, format_fields=["DS"]
    )
    SparseVar3.from_vcf(
        tmp_path / "s.svar3",
        bial_vcf,
        tile_size=tile_size,
        block_size=block_size,
        format_fields=["DS"],
    )
    sv2 = SparseVar2(tmp_path / "s.svar2", fields=["DS"])
    sv3 = SparseVar3(tmp_path / "s.svar3", fields=["DS"])
    meta = json.loads((tmp_path / "s.svar3" / "meta.json").read_text())
    assert meta["fields"] == [
        {"name": "DS", "category": "format", "dtype": "f32", "default": None}
    ]
    for contig in ("chr1", "chr2"):
        for reg in ([(81_000, 82_000)], [(81_262, 81_263)], [(81_263, 81_300)]):
            got = sv3.decode(contig, reg)
            want = sv2.decode(contig, reg)
            assert np.asarray(got["DS"].data).dtype == np.float32
            assert _rows(got, ["DS"]) == _rows(want, ["DS"])
    assert any(_rows(sv3.decode("chr1", [(81_000, 82_000)]), ["DS"]))


def test_fields_default_none_and_unknown_raises(tmp_path: Path, bial_vcf: Path):
    SparseVar3.from_vcf(tmp_path / "s.svar3", bial_vcf, format_fields=["DS"])
    plain = SparseVar3(tmp_path / "s.svar3")
    assert set(plain.available_fields) == {"DS"}
    got = plain.decode("chr1", [(81_000, 82_000)])
    assert "DS" not in got.fields
    with pytest.raises(ValueError, match="not in this store"):
        SparseVar3(tmp_path / "s.svar3", fields=["NOPE"])
    assert "DS" in plain.with_fields(["DS"]).decode("chr1", [(0, 10)]).fields


def test_decode_pairs_carries_fields(tmp_path: Path, bial_vcf: Path):
    SparseVar3.from_vcf(
        tmp_path / "s.svar3", bial_vcf, tile_size=16, format_fields=["DS"]
    )
    sv3 = SparseVar3(tmp_path / "s.svar3", fields=["DS"])
    # Later tile first, so the pairs are read in another order than given.
    regions = [(81_262, 81_300), (81_000, 82_000), (81_000, 81_263)]
    samples = [1, 0, 1]
    got = _rows(sv3.decode_pairs("chr1", regions, samples), ["DS"])
    want = [
        cell
        for r, s in zip(regions, samples)
        for cell in _rows(sv3.decode("chr1", [r], samples=[s]), ["DS"])
    ]
    assert any(want)
    assert got == want


def test_missing_output_has_no_fields(tmp_path: Path, bial_vcf: Path):
    SparseVar3.from_vcf(
        tmp_path / "s.svar3", bial_vcf, tile_size=16, format_fields=["DS"]
    )
    sv3 = SparseVar3(tmp_path / "s.svar3", fields=["DS"])
    calls, missing = sv3.decode("chr1", [(81_000, 82_000)], missing=True)
    assert "DS" in calls.fields
    assert "DS" not in missing.fields


# ------------------------------------------------------------- INFO per callset


def _info_vcf(tmp: Path) -> Path:
    b = (
        VcfBuilder(samples=["a", "b", "c", "d"], contigs=[("chr1", None)])
        .fmt("GT")
        .info("AC", Number.A, Type.INTEGER)
        .info("AF", Number.A, Type.FLOAT)
        .fmt("DP", Number.ONE, Type.INTEGER)
    )
    recs = [
        (100, "A", "C", ["0|1", "0|0", "0|0", "1|0"], 2, 0.25),
        (120, "G", "T", ["0|0", "0|0", "0|1", "0|0"], 1, 0.125),
        (130, "TAC", "T", ["1|1", "0|0", "0|0", "0|0"], 7, 0.5),
        (150, "C", "CGG", ["0|0", "1|0", "0|0", "0|1"], 300, 0.75),
    ]
    for i, (pos, ref, alt, gt, ac, af) in enumerate(recs):
        b.record(
            "chr1",
            pos,
            ref=ref,
            alt=[Seq(alt)],
            gt=gt,
            info={"AC": ac, "AF": af},
            DP=[[10 + i], [20 + i], [30 + i], [40 + i]],
        )
    return b.write(tmp / "info.vcf.gz", bgzip=True, index=True)


def test_info_once_per_callset(tmp_path: Path):
    vcf = _info_vcf(tmp_path)
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(
        out, vcf, tile_size=1000, block_size=2, info_fields=["AC", "AF"]
    )
    meta = json.loads((out / "meta.json").read_text())
    assert len(meta["blocks"]) == 4  # 4 samples x 2 = 8 haps / 2
    dtypes = {f["name"]: f["dtype"] for f in meta["fields"]}
    assert dtypes == {"AC": "u16", "AF": "f32"}  # AC max 300 -> u16
    cs = out / "chr1" / "callsets" / "0"
    # `sites.bin` header: u32 n_rows at byte 12.
    n_sites = sum(
        int.from_bytes((cs / c / "sites.bin").read_bytes()[12:16], "little")
        for c in ("snp", "indel")
    )
    assert n_sites == 4
    for name, dt in dtypes.items():
        f = cs / "info" / f"{name}.bin"
        itemsize = {"u16": 2, "f32": 4}[dt]
        assert f.stat().st_size == n_sites * itemsize  # not n_blocks * ...

    sv3 = SparseVar3(out, fields=["AC", "AF"])
    rows = _rows(sv3.decode("chr1", [(0, 1000)]), ["AC", "AF"])
    # Sample a hap 1 carries the SNP at 100 (AC 2) and the DEL at 130 (AC 7).
    assert rows[1] == [(99, 0, b"C", 2, 0.25), (129, -2, b"", 7, 0.5)]
    # Sample b hap 0: the insertion at 150 (AC 300).
    assert rows[2] == [(149, 2, b"CGG", 300, 0.75)]
    assert rows[3] == []


def test_info_and_format_together(tmp_path: Path):
    vcf = _info_vcf(tmp_path)
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(
        out,
        vcf,
        tile_size=1000,
        block_size=4,
        info_fields=["AC"],
        format_fields=["DP"],
    )
    sv3 = SparseVar3(out, fields=["DP", "AC"])
    rag = sv3.decode("chr1", [(0, 1000)])
    assert np.asarray(rag["DP"].data).dtype == np.uint8
    rows = _rows(rag, ["AC", "DP"])
    # Record i has DP 10+i, 20+i, 30+i, 40+i for samples a..d.
    assert rows[0] == [(129, -2, b"", 7, 12)]
    assert rows[1] == [(99, 0, b"C", 2, 10), (129, -2, b"", 7, 12)]
    assert rows[5] == [(119, 0, b"T", 1, 31)]
    assert rows[6] == [(99, 0, b"C", 2, 40)]
    assert rows[7] == [(149, 2, b"CGG", 300, 43)]


# --------------------------------------------------------- FORMAT dense routing


def test_dense_format_routing(tmp_path: Path):
    """All 4 haps carry the SNP at 110: with 4 sites in the chunk (b_idx 2),
    sparse costs 4 * 2 = 8 bits > 4 dense bits, so the site is dense."""
    b = (
        VcfBuilder(samples=["a", "b"], contigs=[("chr1", None)])
        .fmt("GT")
        .fmt("DS", Number.ONE, Type.FLOAT)
    )
    b.record("chr1", 100, ref="A", alt=[Seq("C")], gt=["0|1", "0|0"], DS=[[0.5], [0.0]])
    b.record(
        "chr1", 110, ref="G", alt=[Seq("T")], gt=["1|1", "1|1"], DS=[[1.5], [1.75]]
    )
    b.record(
        "chr1", 120, ref="C", alt=[Seq("A")], gt=["0|0", "1|0"], DS=[[0.0], [0.25]]
    )
    b.record(
        "chr1", 130, ref="T", alt=[Seq("G")], gt=["0|0", "0|1"], DS=[[0.0], [0.75]]
    )
    vcf = b.write(tmp_path / "d.vcf.gz", bgzip=True, index=True)
    out = tmp_path / "d.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=1000, block_size=4, format_fields=["DS"])
    sv3 = SparseVar3(out, fields=["DS"])
    rows = _rows(sv3.decode("chr1", [(0, 1000)]), ["DS"])
    assert rows[0] == [(109, 0, b"T", 1.5)]
    assert rows[1] == [(99, 0, b"C", 0.5), (109, 0, b"T", 1.5)]
    assert rows[2] == [(109, 0, b"T", 1.75), (119, 0, b"A", 0.25)]
    assert rows[3] == [(109, 0, b"T", 1.75), (129, 0, b"G", 0.75)]
    # Sub-regions and sample subsets read the same values.
    sub = _rows(sv3.decode("chr1", [(109, 110)], samples=["b"]), ["DS"])
    assert sub == [[(109, 0, b"T", 1.75)], [(109, 0, b"T", 1.75)]]


def test_format_on_continuation_rows(tmp_path: Path):
    """A deletion crossing tiles keeps its FORMAT values when the query starts
    in a later tile (read from the continuation row)."""
    b = (
        VcfBuilder(samples=["a", "b"], contigs=[("chr1", None)])
        .fmt("GT")
        .fmt("DP", Number.ONE, Type.INTEGER)
    )
    b.record(
        "chr1", 5, ref="A" + "C" * 40, alt=[Seq("A")], gt=["0|1", "1|0"], DP=[[7], [9]]
    )
    b.record("chr1", 30, ref="G", alt=[Seq("T")], gt=["1|0", "0|0"], DP=[[3], [4]])
    vcf = b.write(tmp_path / "c.vcf.gz", bgzip=True, index=True)
    out = tmp_path / "c.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=10, block_size=2, format_fields=["DP"])
    sv3 = SparseVar3(out, fields=["DP"])
    rows = _rows(sv3.decode("chr1", [(25, 35)]), ["DP"])
    assert rows == [
        [(29, 0, b"T", 3)],
        [(4, -40, b"", 7)],
        [(4, -40, b"", 9)],
        [],
    ]
    pairs = _rows(sv3._decode_pairs("chr1", [25], [35], ["b"]), ["DP"])
    assert pairs == [[(4, -40, b"", 9)], []]


def test_info_on_continuation_rows(tmp_path: Path):
    """A deletion read through its continuation row (query in a later tile)
    reports the same INFO value as its original row."""
    b = (
        VcfBuilder(samples=["a", "b"], contigs=[("chr1", None)])
        .fmt("GT")
        .info("AC", Number.A, Type.INTEGER)
    )
    b.record(
        "chr1",
        5,
        ref="A" + "C" * 40,
        alt=[Seq("A")],
        gt=["0|1", "1|0"],
        info={"AC": 77},
    )
    b.record("chr1", 30, ref="G", alt=[Seq("T")], gt=["1|0", "0|0"], info={"AC": 5})
    vcf = b.write(tmp_path / "c.vcf.gz", bgzip=True, index=True)
    out = tmp_path / "c.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=10, block_size=2, info_fields=["AC"])
    sv3 = SparseVar3(out, fields=["AC"])
    # Original row (query starting in tile 0) and continuation row (tile 2).
    assert _rows(sv3.decode("chr1", [(0, 10)]), ["AC"]) == [
        [],
        [(4, -40, b"", 77)],
        [(4, -40, b"", 77)],
        [],
    ]
    assert _rows(sv3.decode("chr1", [(25, 35)]), ["AC"]) == [
        [(29, 0, b"T", 5)],
        [(4, -40, b"", 77)],
        [(4, -40, b"", 77)],
        [],
    ]


@pytest.mark.parametrize("default", [None, 0])
@pytest.mark.parametrize("tile_size", [25, 1_000_000])
def test_int_format_missing_on_carriers_matches_svar2(
    tmp_path: Path, default: int | None, tile_size: int
):
    """An Integer FORMAT field with VCF-missing (`.`) values on carriers, at
    sparse and dense sites, reads exactly as SVAR2 (sentinel or default)."""
    b = (
        VcfBuilder(samples=["a", "b", "c", "d"], contigs=[("chr1", None)])
        .fmt("GT")
        .fmt("DP", Number.ONE, Type.INTEGER)
    )
    recs = [
        # sparse: one carrier, missing DP
        (10, "A", "C", ["0|1", "0|0", "0|0", "0|0"], [None, 3, 4, 5]),
        # dense (every hap carries): mixed missing
        (20, "G", "T", ["1|1", "1|1", "1|1", "1|1"], [None, 12, None, 1000]),
        (30, "TAC", "T", ["0|0", "1|0", "0|0", "0|1"], [6, None, 8, 9]),
        (40, "C", "A", ["1|0", "0|1", "0|0", "0|0"], [70, 71, None, None]),
    ]
    for pos, ref, alt, gt, dp in recs:
        b.record("chr1", pos, ref=ref, alt=[Seq(alt)], gt=gt, DP=[[d] for d in dp])
    vcf = b.write(tmp_path / "m.vcf.gz", bgzip=True, index=True)
    spec = ["DP"] if default is None else [FormatField("DP", default=default)]
    SparseVar2.from_vcf(
        tmp_path / "m.svar2", vcf, no_reference=True, format_fields=spec
    )
    SparseVar3.from_vcf(
        tmp_path / "m.svar3", vcf, tile_size=tile_size, block_size=2, format_fields=spec
    )
    sv2 = SparseVar2(tmp_path / "m.svar2", fields=["DP"])
    sv3 = SparseVar3(tmp_path / "m.svar3", fields=["DP"])
    for reg in ([(0, 100)], [(15, 35)], [(19, 20)]):
        got, want = sv3.decode("chr1", reg), sv2.decode("chr1", reg)
        assert np.asarray(got["DP"].data).dtype == np.asarray(want["DP"].data).dtype
        assert _rows(got, ["DP"]) == _rows(want, ["DP"])
    rows = _rows(sv3.decode("chr1", [(0, 100)]), ["DP"])
    miss = (
        default
        if default is not None
        else np.iinfo(np.asarray(sv3.decode("chr1", [(0, 100)])["DP"].data).dtype).max
    )
    assert (9, 0, b"C", miss) in rows[1]  # sample a, hap 1: '.' on a carrier


def test_format_fields_missing_from_chunk_is_value_error(tmp_path: Path):
    """meta.json declaring more FORMAT fields than the chunks store is a
    ValueError on read, not a panic."""
    b = (
        VcfBuilder(samples=["a"], contigs=[("chr1", None)])
        .fmt("GT")
        .fmt("DP", Number.ONE, Type.INTEGER)
    )
    b.record("chr1", 10, ref="A", alt=[Seq("C")], gt=["0|1"], DP=[[3]])
    vcf = b.write(tmp_path / "f.vcf.gz", bgzip=True, index=True)
    out = tmp_path / "f.svar3"
    SparseVar3.from_vcf(out, vcf, format_fields=["DP"])
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["fields"].append(
        {"name": "GQ", "category": "format", "dtype": "u8", "default": None}
    )
    meta_path.write_text(json.dumps(meta))
    sv3 = SparseVar3(out, fields=["GQ"])
    with pytest.raises(ValueError, match="FORMAT fields"):
        sv3.decode("chr1", [(0, 100)])


@pytest.mark.parametrize("tile_size", [10, 1_000_000])
def test_info_of_duplicate_atoms(tmp_path: Path, tile_size: int):
    """Two records with the same (pos, ALT) are two rows of the callset site
    list with equal (pos, key); each call reads its own row's INFO, whether
    the duplicates' carriers share a block or not, and through a deletion's
    continuation row too."""
    b = (
        VcfBuilder(samples=["a", "b", "c"], contigs=[("chr1", None)])
        .fmt("GT")
        .info("AC", Number.A, Type.INTEGER)
    )
    recs = [
        # Same block (sample a, block_size=2): hap 0, then hap 1.
        (3, "A", "C", ["1|0", "0|0", "0|0"], 11),
        (3, "A", "C", ["0|1", "0|0", "0|0"], 12),
        # Different blocks: sample b, then sample c.
        (6, "G", "T", ["0|0", "1|0", "0|0"], 21),
        (6, "G", "T", ["0|0", "0|0", "0|1"], 22),
        # Duplicate deletions reaching later tiles, carriers in two blocks.
        (8, "A" + "C" * 30, "A", ["0|0", "0|1", "0|0"], 31),
        (8, "A" + "C" * 30, "A", ["0|0", "0|0", "1|0"], 32),
    ]
    for pos, ref, alt, gt, ac in recs:
        b.record("chr1", pos, ref=ref, alt=[Seq(alt)], gt=gt, info={"AC": ac})
    vcf = b.write(tmp_path / "d.vcf.gz", bgzip=True, index=True)
    out = tmp_path / "d.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=tile_size, block_size=2, info_fields=["AC"])
    sv3 = SparseVar3(out, fields=["AC"])
    rows = _rows(sv3.decode("chr1", [(0, 10)]), ["AC"])
    assert rows == [
        [(2, 0, b"C", 11)],
        [(2, 0, b"C", 12)],
        [(5, 0, b"T", 21)],
        [(7, -30, b"", 31)],
        [(7, -30, b"", 32)],
        [(5, 0, b"T", 22)],
    ]
    # Through the continuation rows (tile 2 when tile_size = 10).
    rows = _rows(sv3.decode("chr1", [(25, 30)]), ["AC"])
    assert rows == [[], [], [], [(7, -30, b"", 31)], [(7, -30, b"", 32)], []]
