"""SVAR3 `from_vcf_list` and `from_pgen` (Task 11).

A VCF list is one callset (spec §5.2): a site absent from a sample's file is
hom-ref for that sample, not missing and not unknown. PGEN no-calls (pgenlib's
missing code, `-1` through `PGEN.read`) are recorded as missing (spec §5.5).
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from genoray import PGEN, DosageField, SparseVar2, SparseVar3
from vcfixture import Number, Seq, Type, VcfBuilder

from tests.data.fixtures import biallelic

Cell = list[tuple]
NAN = float("nan")


def _cells(rag, fields: tuple[str, ...] = ()) -> list[Cell]:
    """Per cell, sorted `(pos, ilen, allele, *fields)` tuples (NaN -> 'nan')."""
    pos = np.asarray(rag["pos"].data)
    ilen = np.asarray(rag["ilen"].data)
    off = np.asarray(rag["pos"].offsets)
    off = off if off.ndim == 1 else off[0]
    alleles = [a for cell in rag["allele"].to_ak().to_list() for a in cell]
    cols = [np.asarray(rag[f].data) for f in fields]

    def norm(x):
        x = x.item()
        return "nan" if isinstance(x, float) and math.isnan(x) else x

    out: list[Cell] = []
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


def _split(vcf: Path, samples: list[str], out_dir: Path) -> list[Path]:
    """One bgzipped, indexed single-sample VCF per sample (all records kept)."""
    paths = []
    for s in samples:
        p = out_dir / f"{s}.vcf.gz"
        subprocess.run(
            ["bcftools", "view", "-s", s, "-Oz", "-o", str(p), str(vcf)], check=True
        )
        subprocess.run(["bcftools", "index", str(p)], check=True)
        paths.append(p)
    return paths


# ------------------------------------------------------------------ from_vcf_list


@pytest.fixture(scope="module")
def bial(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[Path]]:
    tmp = tmp_path_factory.mktemp("svar3_sources")
    vcf = biallelic().write(tmp / "biallelic.vcf.gz", bgzip=True, index=True)
    return vcf, _split(vcf, ["sample1", "sample2"], tmp)


def _cohort() -> VcfBuilder:
    """Three samples; no-calls on SNPs, a multi-allelic, a deletion half-call.

    No file holds two records producing the same atom, so the list merge's
    same-file collapse (see `test_vcf_list_biallelic_same_file_collision`)
    never applies and list == merged exactly.
    """
    b = (
        VcfBuilder(samples=["s1", "s2", "s3"], contigs=[("chr1", None), ("chr2", None)])
        .fmt("GT")
        .fmt("DS", Number.A, Type.FLOAT)
    )
    b.record(
        "chr1",
        100,
        ref="A",
        alt=[Seq("G")],
        gt=["0|1", "./.", "1|1"],
        DS=[[1.0], NAN, [2.0]],
    )
    b.record(
        "chr1",
        105,
        ref="C",
        alt=[Seq("T"), Seq("A")],
        gt=["./.", "1|2", "0|0"],
        DS=[NAN, [1.0, 1.0], [0.0, 0.0]],
    )
    b.record(
        "chr1",
        110,
        ref="GTA",
        alt=[Seq("G")],
        gt=["0/1", "./1", "0|0"],
        DS=[[1.0], [1.0], [0.0]],
    )
    b.record(
        "chr1",
        120,
        ref="T",
        alt=[Seq("TCC")],
        gt=["0|0", "0|0", "./."],
        DS=[[0.0], [0.0], NAN],
    )
    b.record(
        "chr1",
        130,
        ref="G",
        alt=[Seq("C")],
        gt=[".|.", "0|0", "0|1"],
        DS=[NAN, [0.0], [1.0]],
    )
    b.record(
        "chr2",
        50,
        ref="A",
        alt=[Seq("T")],
        gt=["1|0", "0|0", "./."],
        DS=[[1.0], [0.0], NAN],
    )
    return b


@pytest.fixture(scope="module")
def cohort(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[Path]]:
    tmp = tmp_path_factory.mktemp("svar3_cohort")
    vcf = _cohort().write(tmp / "cohort.vcf.gz", bgzip=True, index=True)
    return vcf, _split(vcf, ["s1", "s2", "s3"], tmp)


COHORT_REGIONS = [[(0, 1000)], [(99, 100)], [(104, 106)], [(111, 112)], [(125, 200)]]


@pytest.mark.parametrize("tile_size", [4, 1_000_000])
@pytest.mark.parametrize("block_size", [2, 4])
def test_vcf_list_matches_merged_vcf(
    tmp_path: Path, cohort: tuple[Path, list[Path]], tile_size: int, block_size: int
):
    vcf, parts = cohort
    kw = dict(tile_size=tile_size, block_size=block_size)
    SparseVar3.from_vcf(tmp_path / "merged.svar3", vcf, **kw)
    SparseVar3.from_vcf_list(tmp_path / "list.svar3", parts, **kw)
    merged = SparseVar3(tmp_path / "merged.svar3")
    listed = SparseVar3(tmp_path / "list.svar3")
    assert listed.available_samples == ["s1", "s2", "s3"]
    assert listed.missingness == "recorded"
    assert listed.contigs == merged.contigs == ["chr1", "chr2"]
    for contig in ("chr1", "chr2"):
        for region in COHORT_REGIONS:
            a, am = listed.decode(contig, region, missing=True)
            b, bm = merged.decode(contig, region, missing=True)
            assert _cells(a) == _cells(b), (contig, region)
            assert _cells(am) == _cells(bm), (contig, region)
    # Not vacuous: calls and every kind of no-call are compared.
    c, m = listed.decode("chr1", [(0, 1000)], missing=True)
    cs, ms = _cells(c), _cells(m)
    assert any(cs)
    assert ms[0] == [(104, 0, b"A"), (104, 0, b"T"), (129, 0, b"C")]  # s1 p0
    assert ms[2] == [(99, 0, b"G"), (109, -2, b"")]  # s2 p0: ./., ./1
    assert ms[3] == [(99, 0, b"G")]  # s2 p1: ./.


def test_vcf_list_biallelic_same_file_collision(
    tmp_path: Path, bial: tuple[Path, list[Path]]
):
    """`biallelic()` against the merged VCF: no-calls are identical.

    Calls differ only where one file has two records producing the same atom
    (GAT>A and G>A at 81262 both yield the 81261 G>A SNP): the list merge
    keeps one row per (atom, sample), last record wins, as
    `SparseVar2.from_vcf_list` does. So calls are checked against SVAR2's
    list conversion, the oracle for that rule.
    """
    vcf, parts = bial
    SparseVar3.from_vcf(tmp_path / "merged.svar3", vcf, tile_size=16, block_size=2)
    SparseVar3.from_vcf_list(tmp_path / "list.svar3", parts, tile_size=16, block_size=2)
    SparseVar2.from_vcf_list(tmp_path / "list.svar2", parts, no_reference=True)
    merged = SparseVar3(tmp_path / "merged.svar3")
    listed = SparseVar3(tmp_path / "list.svar3")
    sv2 = SparseVar2(tmp_path / "list.svar2")
    for contig in ("chr1", "chr2"):
        for region in REGIONS:
            a, am = listed.decode(contig, region, missing=True)
            _, bm = merged.decode(contig, region, missing=True)
            assert _cells(am) == _cells(bm), (contig, region)
            assert _cells(a) == _cells(sv2.decode(contig, region)), (contig, region)


REGIONS = [[(81_000, 82_000)], [(81_261, 81_262)], [(81_264, 81_266)], [(0, 81_261)]]


def test_vcf_list_format_fields_match_merged_vcf(
    tmp_path: Path, cohort: tuple[Path, list[Path]]
):
    vcf, parts = cohort
    kw = dict(tile_size=16, block_size=2, format_fields=["DS"])
    SparseVar3.from_vcf(tmp_path / "merged.svar3", vcf, **kw)
    SparseVar3.from_vcf_list(tmp_path / "list.svar3", parts, **kw)
    merged = SparseVar3(tmp_path / "merged.svar3", fields=["DS"])
    listed = SparseVar3(tmp_path / "list.svar3", fields=["DS"])
    assert listed.available_fields.keys() == merged.available_fields.keys()
    assert listed.available_fields["DS"].dtype == merged.available_fields["DS"].dtype
    for contig in ("chr1", "chr2"):
        a = listed.decode(contig, [(0, 1000)])
        b = merged.decode(contig, [(0, 1000)])
        assert _cells(a, ("DS",)) == _cells(b, ("DS",))
        assert any(_cells(a, ("DS",)))


def _site_vcfs(tmp: Path) -> list[Path]:
    """sample1 has sites at 100 and 200; sample2's file only has 200."""
    b1 = VcfBuilder(samples=["sample1"], contigs=[("chr1", None)]).fmt("GT")
    b1.record("chr1", 100, ref="A", alt=[Seq("G")], gt=["0|1"])
    b1.record("chr1", 200, ref="C", alt=[Seq("T")], gt=["1|1"])
    b2 = VcfBuilder(samples=["sample2"], contigs=[("chr1", None)]).fmt("GT")
    b2.record("chr1", 200, ref="C", alt=[Seq("T")], gt=["./1"])
    return [
        b1.write(tmp / "s1.vcf.gz", bgzip=True, index=True),
        b2.write(tmp / "s2.vcf.gz", bgzip=True, index=True),
    ]


def test_vcf_list_absent_site_is_hom_ref(tmp_path: Path):
    parts = _site_vcfs(tmp_path)
    out = tmp_path / "list.svar3"
    SparseVar3.from_vcf_list(out, parts, tile_size=64, block_size=2)
    sv = SparseVar3(out)
    calls, missing = sv.decode("chr1", [(0, 1000)], missing=True)
    cs, ms = _cells(calls), _cells(missing)
    only1 = (99, 0, b"G")
    shared = (199, 0, b"T")
    # Cells: sample1 p0, p1, sample2 p0, p1.
    assert cs == [[shared], [only1, shared], [], [shared]]
    # The site absent from sample2's file is hom-ref there: not missing.
    assert ms == [[], [], [shared], []]
    df = sv.call_rate("chr1", [(0, 1000)])
    r = df.filter(pl.col("pos") == 99).row(0, named=True)
    # Listed for every haplotype of the one callset (sample2 is hom-ref).
    assert (r["n_listed"], r["n_missing"], r["call_rate"]) == (4, 0, 1.0)
    r = df.filter(pl.col("pos") == 199).row(0, named=True)
    assert (r["n_listed"], r["n_missing"]) == (4, 1)


def test_vcf_list_sources_forms(tmp_path: Path):
    parts = _site_vcfs(tmp_path)
    SparseVar3.from_vcf_list(tmp_path / "a.svar3", parts, tile_size=64, block_size=2)
    manifest = tmp_path / "list.txt"
    manifest.write_text("\n".join(str(p) for p in parts) + "\n")
    SparseVar3.from_vcf_list(tmp_path / "b.svar3", manifest, tile_size=64, block_size=2)
    a, b = SparseVar3(tmp_path / "a.svar3"), SparseVar3(tmp_path / "b.svar3")
    assert a.available_samples == b.available_samples == ["sample1", "sample2"]
    assert _cells(a.decode("chr1", [(0, 1000)])) == _cells(
        b.decode("chr1", [(0, 1000)])
    )


def test_vcf_list_overwrite_keeps_store_when_validation_fails(tmp_path: Path):
    parts = _site_vcfs(tmp_path)
    out = tmp_path / "list.svar3"
    SparseVar3.from_vcf_list(out, parts, tile_size=64, block_size=2)
    before = sorted(p.relative_to(out) for p in out.rglob("*"))
    with pytest.raises(ValueError, match="block_size"):
        SparseVar3.from_vcf_list(out, parts, block_size=3, overwrite=True)
    with pytest.raises(ValueError, match="duplicate sample"):
        SparseVar3.from_vcf_list(out, [parts[0], parts[0]], overwrite=True)
    assert sorted(p.relative_to(out) for p in out.rglob("*")) == before
    with pytest.raises(FileExistsError):
        SparseVar3.from_vcf_list(out, parts)
    with pytest.raises(NotImplementedError):
        SparseVar3.from_vcf_list(tmp_path / "x.svar3", parts, ilen_prefix=True)


# ------------------------------------------------------------------ from_pgen


@pytest.fixture(scope="module")
def bial_pgen(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`biallelic()` as a PGEN, as `tests/data/gen_from_vcf.sh` builds it."""
    tmp = tmp_path_factory.mktemp("svar3_pgen")
    vcf = biallelic().write(tmp / "biallelic.vcf.gz", bgzip=True, index=True)
    subprocess.run(
        [
            "plink2",
            "--make-pgen",
            "--output-chr",
            "chrM",
            "--vcf",
            str(vcf),
            "dosage=DS",
            "--out",
            str(tmp / "biallelic"),
            "--vcf-half-call",
            "r",
        ],
        check=True,
        capture_output=True,
    )
    return tmp / "biallelic.pgen"


def _pvar(pgen: Path) -> pl.DataFrame:
    return pl.read_csv(
        pgen.with_suffix(".pvar"),
        separator="\t",
        comment_prefix="##",
        schema_overrides={"#CHROM": pl.Utf8, "POS": pl.Int64},
    ).rename({"#CHROM": "CHROM"})


@pytest.mark.parametrize("tile_size", [4, 1_000_000])
def test_pgen_missing(tmp_path: Path, bial_pgen: Path, tile_size: int):
    out = tmp_path / "pgen.svar3"
    SparseVar3.from_pgen(out, bial_pgen, tile_size=tile_size, block_size=2)
    sv = SparseVar3(out)
    assert sv.missingness == "recorded"
    assert sv.available_samples == ["sample1", "sample2"]
    pvar = _pvar(bial_pgen)
    pgen = PGEN(bial_pgen)
    n_missing_total = 0
    for contig in ("chr1", "chr2"):
        region = (81_000, 82_000)
        genos = pgen.read(contig, *region)  # (samples, ploidy, variants)
        recs = pvar.filter(
            (pl.col("CHROM") == contig)
            & (pl.col("POS") - 1 >= region[0])
            & (pl.col("POS") - 1 < region[1])
        )
        assert genos.shape[-1] == recs.height
        want: list[set] = [set() for _ in range(4)]
        for v, (pos, ref, alt) in enumerate(recs.select("POS", "REF", "ALT").rows()):
            for s in range(2):
                for p in range(2):
                    if genos[s, p, v] == -1:
                        # The fixture's no-calls are all on SNPs.
                        assert len(ref) == len(alt) == 1
                        want[s * 2 + p].add((pos - 1, 0, alt.encode()))
        n_missing_total += sum(len(w) for w in want)
        calls, missing = sv.decode(contig, [region], missing=True)
        assert [set(c) for c in _cells(missing)] == want, contig
        # Calls agree with SVAR2's PGEN conversion of the same file.
        s2 = tmp_path / f"{contig}.svar2"
        SparseVar2.from_pgen(s2, bial_pgen, no_reference=True)
        assert _cells(calls) == _cells(SparseVar2(s2).decode(contig, [region]))
    assert n_missing_total > 0  # not vacuous


def test_pgen_dosages(tmp_path: Path, bial_pgen: Path):
    out = tmp_path / "pgen.svar3"
    SparseVar3.from_pgen(
        out, bial_pgen, tile_size=16, block_size=2, dosages=[DosageField()]
    )
    sv = SparseVar3(out, fields=["dosage"])
    assert "dosage" in sv.available_fields
    s2 = tmp_path / "pgen.svar2"
    SparseVar2.from_pgen(s2, bial_pgen, no_reference=True, dosages=[DosageField()])
    sv2 = SparseVar2(s2, fields=["dosage"])
    for contig in ("chr1", "chr2"):
        got = _cells(sv.decode(contig, [(81_000, 82_000)]), ("dosage",))
        want = _cells(sv2.decode(contig, [(81_000, 82_000)]), ("dosage",))
        assert got == want
        assert any(got)


def test_pgen_samples_and_validation(tmp_path: Path, bial_pgen: Path):
    out = tmp_path / "pgen.svar3"
    SparseVar3.from_pgen(
        out, bial_pgen, samples=["sample2"], tile_size=16, block_size=2
    )
    sub = SparseVar3(out)
    assert sub.available_samples == ["sample2"]
    full_out = tmp_path / "full.svar3"
    SparseVar3.from_pgen(full_out, bial_pgen, tile_size=16, block_size=2)
    full = SparseVar3(full_out)
    a, am = sub.decode("chr1", [(81_000, 82_000)], missing=True)
    b, bm = full.decode("chr1", [(81_000, 82_000)], samples=["sample2"], missing=True)
    assert _cells(a) == _cells(b)
    # Spec §5.3: an atom with no carrier in the callset is dropped, missing
    # calls and all. sample2 alone carries no ALT at 81264, so that site and
    # its no-calls leave the store; every other missing call is kept.
    kept = {x for cell in _cells(a) for x in cell}
    assert _cells(am) == [[x for x in cell if x in kept] for cell in _cells(bm)]
    assert any(_cells(bm)) and not any(_cells(am))

    before = sorted(p.relative_to(out) for p in out.rglob("*"))
    with pytest.raises(ValueError, match="block_size"):
        SparseVar3.from_pgen(out, bial_pgen, block_size=3, overwrite=True)
    with pytest.raises(ValueError):
        SparseVar3.from_pgen(out, bial_pgen, samples=["nope"], overwrite=True)
    assert sorted(p.relative_to(out) for p in out.rglob("*")) == before
    with pytest.raises(NotImplementedError):
        SparseVar3.from_pgen(tmp_path / "x.svar3", bial_pgen, ilen_prefix=True)
