"""SVAR3 `from_svar2` / `from_svar1`: conversion with missingness "unknown".

SVAR1 and SVAR2 store carriers only (no no-calls), so a converted store
claims nothing about missingness (spec §5.5): `meta.json` says
`missingness: "unknown"`, `decode(missing=True)` and `call_rate` raise
`MissingnessUnknownError`, and `decode(missing=False)` returns exactly what
the source store decodes.
"""

from __future__ import annotations

import json
import math
import random
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from genoray import MissingnessUnknownError, SparseVar2, SparseVar3, Tuning
from vcfixture import Number, Seq, Type, VcfBuilder

from tests.test_svar2_from_svar1 import _build_svar1, _build_svar1_with_dosages

LONG = "C" + "GATTACA" * 3  # 22-base ALT: a long-allele LUT row in SVAR2/SVAR3


def _cells(rag, field_names: tuple[str, ...] = ()) -> list[list[tuple]]:
    """Per cell, sorted `(pos, ilen, allele, *fields)` tuples.

    Sorted because SVAR3 and SVAR2 decode break a position tie between a SNP
    and an indel differently (SVAR3: SNP first); the calls are the same."""
    pos = np.asarray(rag["pos"].data)
    ilen = np.asarray(rag["ilen"].data)
    off = np.asarray(rag["pos"].offsets)
    off = off if off.ndim == 1 else off[0]
    alleles = [a for cell in rag["allele"].to_ak().to_list() for a in cell]
    cols = [np.asarray(rag[f].data) for f in field_names]

    def norm(x):
        x = x.item()
        return "nan" if isinstance(x, float) and math.isnan(x) else x

    return [
        sorted(
            (int(pos[j]), int(ilen[j]), bytes(alleles[j]))
            + tuple(norm(c[j]) for c in cols)
            for j in range(int(off[i]), int(off[i + 1]))
        )
        for i in range(len(off) - 1)
    ]


def _cohort_vcf(tmp: Path) -> Path:
    """64 samples (128 haps): singletons route to SVAR2 var_key, common sites
    to SVAR2 dense, so both SVAR2 streams feed the conversion. SNPs, short and
    long insertions, deletions (one spanning many bases), a SNP and an indel at
    one position, two contigs, an INFO and a FORMAT field."""
    rng = random.Random(13)
    samples = [f"s{i:02d}" for i in range(64)]
    b = (
        VcfBuilder(samples=samples, contigs=[("chr1", None), ("chr2", None)])
        .fmt("GT")
        .info("AC", Number.A, Type.INTEGER)
        .fmt("DP", Number.ONE, Type.INTEGER)
    )
    recs = [
        ("chr1", 100, "A", "G", 0.02),
        ("chr1", 120, "C", "CAT", 0.4),
        ("chr1", 130, "G", "T", 0.6),
        ("chr1", 130, "GTAC", "G", 0.01),
        ("chr1", 150, "T", LONG, 0.03),
        ("chr1", 170, "A", "C", 0.5),
        ("chr1", 180, "C" + "A" * 40, "C", 0.05),
        ("chr1", 200, "G", "A", 0.01),
        ("chr1", 210, "T", "TGG", 0.3),
        ("chr2", 50, "A", "T", 0.5),
        ("chr2", 60, "C", LONG, 0.4),
        ("chr2", 70, "G", "C", 0.02),
    ]
    for i, (contig, pos, ref, alt, af) in enumerate(recs):
        gt = [f"{int(rng.random() < af)}|{int(rng.random() < af)}" for _ in samples]
        if all(g == "0|0" for g in gt):
            gt[i] = "0|1"
        ac = sum(g.count("1") for g in gt)
        b.record(
            contig,
            pos,
            ref=ref,
            alt=[Seq(alt)],
            gt=gt,
            info={"AC": ac},
            DP=[[10 + i + s] for s in range(len(samples))],
        )
    return b.write(tmp / "cohort.vcf.gz", bgzip=True, index=True)


@pytest.fixture(scope="module")
def cohort_svar2(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("svar3_from_svar2")
    vcf = _cohort_vcf(tmp)
    out = tmp / "cohort.svar2"
    SparseVar2.from_vcf(
        out, vcf, no_reference=True, info_fields=["AC"], format_fields=["DP"]
    )
    return out


def _routes(store: Path) -> tuple[int, int]:
    """(var_key calls, dense rows) across contigs: the fixture must use both."""
    vk = sum(
        (store / c / "var_key" / k / "positions.bin").stat().st_size
        for c in ("chr1", "chr2")
        for k in ("snp", "indel")
        if (store / c / "var_key" / k / "positions.bin").exists()
    )
    dense = sum(
        (store / c / "dense" / k / "positions.bin").stat().st_size
        for c in ("chr1", "chr2")
        for k in ("snp", "indel")
        if (store / c / "dense" / k / "positions.bin").exists()
    )
    return vk, dense


REGIONS = [(0, 1000), (95, 101), (125, 135), (185, 190), (149, 150), (0, 0)]


def test_from_svar2_roundtrip_small(tmp_path: Path, svar2_store: Path):
    out = tmp_path / "s.svar3"
    SparseVar3.from_svar2(out, svar2_store, tile_size=8, block_size=2)
    sv2, sv3 = SparseVar2(svar2_store), SparseVar3(out)
    assert sv3.available_samples == sv2.available_samples
    assert sv3.ploidy == sv2.ploidy
    for reg in ([(0, 40)], [(2, 3)], [(5, 13)], [(13, 14)]):
        assert _cells(sv3.decode("chr1", reg)) == _cells(sv2.decode("chr1", reg))


@pytest.mark.parametrize("tile_size", [32, 1_000_000])
@pytest.mark.parametrize("block_size", [2, 48])
def test_from_svar2_roundtrip(
    tmp_path: Path, cohort_svar2: Path, tile_size: int, block_size: int
):
    vk, dense = _routes(cohort_svar2)
    assert vk > 0 and dense > 0, "fixture must exercise var_key and dense"
    out = tmp_path / "c.svar3"
    n = SparseVar3.from_svar2(
        out, cohort_svar2, tile_size=tile_size, block_size=block_size, threads=2
    )
    assert n == 0
    sv2, sv3 = SparseVar2(cohort_svar2), SparseVar3(out)
    assert sv3.contigs == sv2.contigs
    for contig in ("chr1", "chr2"):
        for reg in REGIONS:
            assert _cells(sv3.decode(contig, [reg])) == _cells(
                sv2.decode(contig, [reg])
            ), (contig, reg)


def test_from_svar2_fields(tmp_path: Path, cohort_svar2: Path):
    out = tmp_path / "c.svar3"
    SparseVar3.from_svar2(out, cohort_svar2, tile_size=64, block_size=16)
    meta2 = json.loads((cohort_svar2 / "meta.json").read_text())
    meta3 = json.loads((out / "meta.json").read_text())
    assert meta3["fields"] == meta2["fields"]
    names = ("AC", "DP")
    sv2 = SparseVar2(cohort_svar2, fields=list(names))
    sv3 = SparseVar3(out, fields=list(names))
    for contig in ("chr1", "chr2"):
        got = sv3.decode(contig, [(0, 1000)])
        want = sv2.decode(contig, [(0, 1000)])
        for f in names:
            assert np.asarray(got[f].data).dtype == np.asarray(want[f].data).dtype
        assert _cells(got, names) == _cells(want, names)

    # A subset of fields, and none.
    SparseVar3.from_svar2(tmp_path / "dp.svar3", cohort_svar2, fields=["DP"])
    assert set(SparseVar3(tmp_path / "dp.svar3").available_fields) == {"DP"}
    SparseVar3.from_svar2(tmp_path / "none.svar3", cohort_svar2, fields=[])
    assert SparseVar3(tmp_path / "none.svar3").available_fields == {}


def test_from_svar2_samples_and_regions(tmp_path: Path, cohort_svar2: Path):
    sv2 = SparseVar2(cohort_svar2)
    pick = ["s40", "s03", "s17"]
    out = tmp_path / "sub.svar3"
    SparseVar3.from_svar2(
        out,
        cohort_svar2,
        samples=pick,
        regions=[("chr1", 110, 175)],
        tile_size=32,
        block_size=2,
    )
    sv3 = SparseVar3(out)
    assert sv3.available_samples == pick
    assert sv3.contigs == ["chr1"]
    got = _cells(sv3.decode("chr1", [(0, 1000)]))
    full = _cells(sv2.decode("chr1", [(0, 1000)]))
    idx = [sv2.available_samples.index(s) for s in pick]
    want = [full[i * 2 + p] for i in idx for p in range(2)]
    # Region filter by start position ("pos" overlap, as every SVAR3 writer).
    want = [[c for c in cell if 110 <= c[0] < 175] for cell in want]
    assert got == want


def test_from_svar2_unknown(tmp_path: Path, cohort_svar2: Path):
    out = tmp_path / "c.svar3"
    SparseVar3.from_svar2(out, cohort_svar2)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["missingness"] == "unknown"
    sv3 = SparseVar3(out)
    assert sv3.missingness == "unknown"
    with pytest.raises(MissingnessUnknownError):
        sv3.decode("chr1", [(0, 1000)], missing=True)
    with pytest.raises(MissingnessUnknownError):
        sv3.call_rate("chr1", [(0, 1000)])
    with pytest.raises(ValueError, match="unknown"):
        sv3.append(cohort_svar2)


def test_from_svar2_validates_before_clearing(tmp_path: Path, cohort_svar2: Path):
    out = tmp_path / "c.svar3"
    out.mkdir()
    (out / "keep").write_text("x")
    with pytest.raises(FileExistsError):
        SparseVar3.from_svar2(out, cohort_svar2)
    with pytest.raises(ValueError, match="NOPE"):
        SparseVar3.from_svar2(out, cohort_svar2, fields=["NOPE"], overwrite=True)
    with pytest.raises(ValueError, match="block_size"):
        SparseVar3.from_svar2(out, cohort_svar2, block_size=3, overwrite=True)
    assert (out / "keep").exists()


def test_from_svar1_unknown(tmp_path: Path):
    ref, src = _build_svar1_with_dosages(tmp_path)
    sv2_out = tmp_path / "ref.svar2"
    SparseVar2.from_svar1(sv2_out, src, ref, threads=1)
    out = tmp_path / "s.svar3"
    n = SparseVar3.from_svar1(out, src, ref, tile_size=8, block_size=2, threads=1)
    assert n == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["missingness"] == "unknown"
    sv2 = SparseVar2(sv2_out, fields=["dosages"])
    sv3 = SparseVar3(out, fields=["dosages"])
    assert sv3.available_samples == sv2.available_samples
    for contig in sv2.contigs:
        got = sv3.decode(contig, [(0, 1000)])
        want = sv2.decode(contig, [(0, 1000)])
        assert _cells(got, ("dosages",)) == _cells(want, ("dosages",))
        assert any(_cells(got))
    with pytest.raises(MissingnessUnknownError):
        sv3.decode(sv2.contigs[0], [(0, 1000)], missing=True)
    with pytest.raises(MissingnessUnknownError):
        sv3.call_rate(sv2.contigs[0], [(0, 1000)])


def test_from_svar1_plain(tmp_path: Path):
    src = _build_svar1(tmp_path)
    sv2_out = tmp_path / "ref.svar2"
    SparseVar2.from_svar1(sv2_out, src, no_reference=True, threads=1)
    out = tmp_path / "s.svar3"
    SparseVar3.from_svar1(out, src, block_size=4)
    sv2, sv3 = SparseVar2(sv2_out), SparseVar3(out)
    assert sv3.missingness == "unknown"
    for contig in sv2.contigs:
        assert _cells(sv3.decode(contig, [(0, 1000)])) == _cells(
            sv2.decode(contig, [(0, 1000)])
        )


def _files(store: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(store)): p.read_bytes()
        for p in sorted(store.rglob("*"))
        if p.is_file()
    }


def _svar2_config(err: str) -> dict[str, str]:
    """The `key=value` pairs of the config line, which the console wraps."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", err)
    line = plain[plain.index("svar3 pipeline config (SVAR2)") :]
    return {k: v.strip('"') for k, v in re.findall(r"(\w+)=(\S+)", line)}


def test_from_svar2_threads_run_contigs_concurrently(
    tmp_path: Path, cohort_svar2: Path, capfd: pytest.CaptureFixture[str]
):
    """`threads=8` over two contigs converts both at once (#266), and neither
    `threads` nor `concurrent_chroms` changes a byte of the store."""
    stores, configs = {}, {}
    runs = {
        "t1": dict(threads=1),
        "t8": dict(threads=8),
        "t8_cc1": dict(threads=8, tuning=Tuning(concurrent_chroms=1)),
        "t1_cc2": dict(threads=1, tuning=Tuning(concurrent_chroms=2)),
    }
    for name, kw in runs.items():
        out = tmp_path / f"{name}.svar3"
        SparseVar3.from_svar2(out, cohort_svar2, tile_size=32, block_size=2, **kw)
        stores[name] = _files(out)
        cap = capfd.readouterr()
        c = _svar2_config(cap.out + cap.err)
        configs[name] = (c["concurrent_chroms"], c["concurrent_chroms_src"])
    assert configs == {
        "t1": ("1", "planned"),
        "t8": ("2", "planned"),
        "t8_cc1": ("1", "requested"),
        "t1_cc2": ("2", "requested"),
    }
    for name, files in stores.items():
        assert files == stores["t1"], name


def test_from_svar2_budget_and_tuning_are_checked(tmp_path: Path, cohort_svar2: Path):
    out = tmp_path / "x.svar3"
    with pytest.raises(Exception, match="max_mem"):
        SparseVar3.from_svar2(out, cohort_svar2, max_mem=1_000_000)
    with pytest.raises(ValueError, match="reader_workers"):
        SparseVar3.from_svar2(out, cohort_svar2, tuning=Tuning(reader_workers=2))


@pytest.mark.parametrize("failure", ["max_mem", "corrupt_source"])
def test_from_svar2_overwrite_keeps_the_old_store_on_failure(
    tmp_path: Path, cohort_svar2: Path, failure: str
):
    """An error raised before writing starts leaves the old store as it was."""
    out = tmp_path / "old.svar3"
    SparseVar3.from_svar2(out, cohort_svar2)
    before = _files(out)
    source, kw = cohort_svar2, {}
    if failure == "max_mem":
        kw["max_mem"] = 1_000_000
    else:
        source = tmp_path / "bad.svar2"
        shutil.copytree(cohort_svar2, source)
        (source / "chr2" / "var_key" / "snp" / "offsets.npy").write_bytes(b"junk")
    with pytest.raises(Exception):
        SparseVar3.from_svar2(out, source, overwrite=True, **kw)
    assert _files(out) == before


def test_from_svar2_never_deletes_its_source(tmp_path: Path, cohort_svar2: Path):
    source = tmp_path / "dir" / "s.svar2"
    shutil.copytree(cohort_svar2, source)
    before = _files(source)
    for out in (source, source.parent):
        with pytest.raises(ValueError, match="delete its source"):
            SparseVar3.from_svar2(out, source, overwrite=True)
    assert _files(source) == before


def test_from_svar2_refusal_leaves_no_directory(tmp_path: Path, cohort_svar2: Path):
    out = tmp_path / "new.svar3"
    with pytest.raises(ValueError, match="max_mem"):
        SparseVar3.from_svar2(out, cohort_svar2, max_mem=1_000_000)
    assert not out.exists()


def test_from_svar2_overwrite_replaces_a_file(tmp_path: Path, cohort_svar2: Path):
    out = tmp_path / "x.svar3"
    out.write_text("not a store")
    SparseVar3.from_svar2(out, cohort_svar2, overwrite=True)
    assert SparseVar3(out).contigs == ["chr1", "chr2"]


def test_from_svar2_racing_writers_never_remove_the_lock(
    tmp_path: Path, cohort_svar2: Path
):
    """A writer that is refused the lock of a new `out` removes nothing."""

    def convert(out: Path) -> str | None:
        try:
            SparseVar3.from_svar2(out, cohort_svar2)
        except Exception as e:
            return str(e)
        return None

    with ThreadPoolExecutor(2) as pool:
        for i in range(20):
            out = tmp_path / f"{i}.svar3"
            errors = [e for e in pool.map(convert, [out, out]) if e is not None]
            for e in errors:
                assert re.search("being written|already", e), e
            assert len(errors) < 2
            assert (out / ".lock").is_file()
