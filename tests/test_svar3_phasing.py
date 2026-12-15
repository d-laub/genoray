"""SVAR3 `phasing`: whether the source calls were phased (spec 5.5).

Judged from heterozygous, fully-called, diploid calls only; stored as a status
in `meta.json`, combined by append / concat / split / view.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from genoray import SparseVar2, SparseVar3, SparseVar3AppendWarning
from vcfixture import Seq, VcfBuilder

SAMPLES = ["a", "b"]


def _vcf(
    tmp: Path,
    name: str,
    rows: list[tuple[str, int, list[str]]],
    samples: list[str] = SAMPLES,
) -> Path:
    """One biallelic SNP per `(contig, pos, per-sample GT)` row."""
    contigs = sorted({r[0] for r in rows})
    b = VcfBuilder(samples=samples, contigs=[(c, None) for c in contigs]).fmt("GT")
    for contig, pos, gts in rows:
        b.record(contig, pos, ref="A", alt=[Seq("G")], gt=gts)
    return b.write(tmp / f"{name}.vcf.gz", bgzip=True, index=True)


def _store(tmp: Path, name: str, rows, samples: list[str] = SAMPLES) -> SparseVar3:
    out = tmp / f"{name}.svar3"
    SparseVar3.from_vcf(out, _vcf(tmp, name, rows, samples), tile_size=64, block_size=2)
    return SparseVar3(out)


def _meta(store: Path) -> dict:
    return json.loads((store / "meta.json").read_text())


PHASED = [("chr1", 10, ["0|1", "1|0"]), ("chr1", 20, ["1|1", "0|1"])]
UNPHASED = [("chr1", 10, ["0/1", "1/0"]), ("chr1", 20, ["1/1", "0/1"])]


@pytest.mark.parametrize(
    ("name", "rows", "want"),
    [
        ("phased", PHASED, "phased"),
        ("unphased", UNPHASED, "unphased"),
        # Phased and unphased het calls, at different sites.
        ("mixed_sites", [PHASED[0], UNPHASED[1]], "mixed"),
        # ... and within one site.
        ("mixed_site", [("chr1", 10, ["0|1", "0/1"])], "mixed"),
        # Homozygous phase is meaningless: no het call, nothing observed.
        (
            "all_hom",
            [("chr1", 10, ["1|1", "0/0"]), ("chr1", 20, ["0|0", "1/1"])],
            "unknown",
        ),
        # A no-call carries no phase.
        (
            "missing_phased",
            [("chr1", 10, ["0|1", ".|."]), ("chr1", 20, ["./.", "1|0"])],
            "phased",
        ),
        ("missing_unphased", [("chr1", 10, ["0/1", "./."])], "unphased"),
        ("only_missing", [("chr1", 10, [".|.", "./."])], "unknown"),
        # A half-call is not a fully-called het.
        (
            "half_call",
            [("chr1", 10, ["0|.", "./1"]), ("chr1", 20, ["0|1", "0|0"])],
            "phased",
        ),
    ],
)
def test_vcf_phasing(tmp_path: Path, name, rows, want):
    sv = _store(tmp_path, name, rows)
    assert sv.phasing == want
    assert _meta(sv.path)["phasing"] == want
    assert "phasing" in _meta(sv.path)["features"]["optional"]


def test_vcf_list_phasing(tmp_path: Path):
    a = _vcf(tmp_path, "sa", [("chr1", 10, ["0|1"])], ["a"])
    b = _vcf(tmp_path, "sb", [("chr1", 10, ["0|1"])], ["b"])
    out = tmp_path / "l.svar3"
    SparseVar3.from_vcf_list(out, [a, b], tile_size=64, block_size=2)
    assert SparseVar3(out).phasing == "phased"
    c = _vcf(tmp_path, "sc", [("chr1", 10, ["0/1"])], ["c"])
    out2 = tmp_path / "l2.svar3"
    SparseVar3.from_vcf_list(out2, [a, c], tile_size=64, block_size=2)
    assert SparseVar3(out2).phasing == "mixed"


def _pgen(tmp: Path, name: str, rows) -> Path:
    vcf = _vcf(tmp, name, rows)
    subprocess.run(
        [
            "plink2",
            "--make-pgen",
            "--vcf",
            str(vcf),
            "--out",
            str(tmp / name),
        ],
        check=True,
        capture_output=True,
    )
    return tmp / f"{name}.pgen"


@pytest.mark.parametrize(
    ("name", "rows", "want"),
    [
        ("pphased", PHASED, "phased"),
        ("punphased", UNPHASED, "unphased"),
        ("pmixed", [PHASED[0], UNPHASED[1]], "mixed"),
        ("phom", [("chr1", 10, ["1|1", "0|0"])], "unknown"),
        (
            "pmissing",
            [("chr1", 10, ["0|1", ".|."]), ("chr1", 20, ["0|0", "1|0"])],
            "phased",
        ),
    ],
)
def test_pgen_phasing(tmp_path: Path, name, rows, want):
    out = tmp_path / f"{name}.svar3"
    SparseVar3.from_pgen(out, _pgen(tmp_path, name, rows), tile_size=64, block_size=2)
    assert SparseVar3(out).phasing == want


def test_svar2_conversion_is_unknown(tmp_path: Path):
    vcf = _vcf(tmp_path, "s2", PHASED)
    s2 = tmp_path / "s.svar2"
    SparseVar2.from_vcf(s2, vcf, no_reference=True)
    out = tmp_path / "from2.svar3"
    SparseVar3.from_svar2(out, s2, tile_size=64, block_size=2)
    sv = SparseVar3(out)
    assert sv.phasing == "unknown"
    assert _meta(out)["phasing"] == "unknown"


def _append(sv: SparseVar3, vcf: Path) -> None:
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(vcf)


@pytest.mark.parametrize(
    ("first", "second", "want"),
    [
        (PHASED, PHASED, "phased"),
        (UNPHASED, UNPHASED, "unphased"),
        (PHASED, UNPHASED, "mixed"),
        (UNPHASED, PHASED, "mixed"),
        # A callset with no het call has unknown phase, and so does the store.
        (PHASED, [("chr1", 10, ["1|1", "0|0"])], "unknown"),
        ([("chr1", 10, ["1|1", "0|0"])], PHASED, "unknown"),
    ],
)
def test_append_combines(tmp_path: Path, first, second, want):
    sv = _store(tmp_path, "first", first)
    _append(sv, _vcf(tmp_path, "second", second, ["c", "d"]))
    assert sv.phasing == want
    assert SparseVar3(sv.path).phasing == want


def test_append_mixed_stays_mixed(tmp_path: Path):
    sv = _store(tmp_path, "m", [PHASED[0], UNPHASED[1]])
    _append(sv, _vcf(tmp_path, "m2", PHASED, ["c", "d"]))
    assert sv.phasing == "mixed"


def test_old_store_without_phasing_reads_unknown(tmp_path: Path):
    sv = _store(tmp_path, "old", PHASED)
    p = sv.path / "meta.json"
    m = json.loads(p.read_text())
    del m["phasing"]
    m["features"]["optional"].remove("phasing")
    m["format_minor"] = 2
    p.write_text(json.dumps(m))
    old = SparseVar3(sv.path)
    assert old.phasing == "unknown"
    # Appending to it: still unknown, and the key is written and declared.
    _append(old, _vcf(tmp_path, "new", PHASED, ["c", "d"]))
    assert old.phasing == "unknown"
    assert "phasing" in _meta(sv.path)["features"]["optional"]


def test_unknown_phasing_value_is_refused_not_guessed(tmp_path: Path):
    """A corrupt value fails to open rather than reading as some status."""
    sv = _store(tmp_path, "bad", PHASED)
    m = _meta(sv.path)
    m["phasing"] = "maybe"
    (sv.path / "meta.json").write_text(json.dumps(m))
    with pytest.raises(Exception, match="phasing|variant"):
        SparseVar3(sv.path)


def test_ops_combine_and_keep(tmp_path: Path):
    """split / subset keep a store's status; concat combines; write_view keeps."""
    joint = _store(tmp_path, "joint", [PHASED[0], ("chr2", 10, ["0/1", "0/1"])])
    assert joint.phasing == "mixed"
    parts = joint.split_by_contig(tmp_path / "parts")
    assert [SparseVar3(p).phasing for p in parts] == ["mixed", "mixed"]
    sub = tmp_path / "sub.svar3"
    joint.subset_contigs(sub, ["chr2"])
    assert SparseVar3(sub).phasing == "mixed"

    # Concat of disjoint-contig stores with the same samples.
    p1 = _store(tmp_path, "c1", [("chr1", 10, ["0|1", "1|0"])])
    p2 = _store(tmp_path, "c2", [("chr2", 10, ["0/1", "1/0"])])
    p3 = _store(tmp_path, "c3", [("chr3", 10, ["0|1", "1|0"])])
    p4 = _store(tmp_path, "c4", [("chr4", 10, ["1|1", "0|0"])])
    cases = [
        ([p1, p3], "phased"),
        ([p1, p2], "mixed"),
        ([p1, p4], "unknown"),
        ([p2, p4], "unknown"),
    ]
    for i, (stores, want) in enumerate(cases):
        out = tmp_path / f"cat{i}.svar3"
        SparseVar3.concat(out, [s.path for s in stores])
        assert SparseVar3(out).phasing == want, i

    view = tmp_path / "view.svar3"
    joint.write_view(("chr1", 0, 1000), ["a"], view)
    assert SparseVar3(view).phasing == "mixed"
