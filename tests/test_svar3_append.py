"""SVAR3 `append`: a new callset (new samples) as new blocks of an existing store."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from genoray import SparseVar3, SparseVar3AppendWarning
from vcfixture import Number, Seq, Type, VcfBuilder

TILE = 64
BLOCK = 2
LONG = "C" + "GATTACA" * 3  # 22-base ALT: spills to the long-allele LUT
LONG_B = "C" + "TTAGGC" * 4  # another long ALT, only in callset B

# (contig, 1-based pos, REF, ALT, {sample: GT}); samples absent are 0|0 in the
# joint file and absent from the other callset's file.
RECS = [
    ("chr1", 100, "A", "G", {"a": "0|1", "b": "./.", "c": "1|1", "d": "0|0"}),
    ("chr1", 150, "C", LONG, {"a": "1|0", "b": "0|0", "c": "0|1", "d": "./."}),
    ("chr1", 200, "T", "C", {"a": "0|1", "b": "1|1"}),  # only callset A
    ("chr1", 250, "G", "A", {"c": "1|0", "d": "./."}),  # only callset B
    ("chr1", 300, "TACG", "T", {"a": "0|1", "b": "0|0", "c": "1|0", "d": "0|0"}),
    ("chr1", 400, "C", LONG_B, {"c": "0|1", "d": "1|1"}),  # only B, long
    ("chr2", 50, "A", "T", {"a": "1|1", "b": "0|1"}),  # contig only in A
    ("chr3", 70, "G", "C", {"c": "0|1", "d": "./."}),  # contig only in B
]
A = ["a", "b"]
B = ["c", "d"]


def _write(
    tmp: Path,
    name: str,
    samples: list[str],
    recs=RECS,
    joint=False,
    dp: bool = False,
) -> Path:
    """`dp` adds a FORMAT/DP field; a store built with it selected is always
    legacy-coded (FORMAT fields rule out the hap dictionary)."""
    contigs = sorted({r[0] for r in recs})
    bld = VcfBuilder(samples=samples, contigs=[(c, None) for c in contigs]).fmt("GT")
    if dp:
        bld = bld.fmt("DP", Number.ONE, Type.INTEGER)
    for contig, pos, ref, alt, gts in recs:
        if not joint and not any(s in gts for s in samples):
            continue
        bld.record(
            contig,
            pos,
            ref=ref,
            alt=[Seq(alt)],
            gt=[gts.get(s, "0|0") for s in samples],
            **({"DP": [10 + i for i in range(len(samples))]} if dp else {}),
        )
    return bld.write(tmp / f"{name}.vcf.gz", bgzip=True, index=True)


def _cells(rag) -> list[list[tuple[int, int, bytes]]]:
    pos = np.asarray(rag["pos"].data)
    ilen = np.asarray(rag["ilen"].data)
    off = np.asarray(rag["pos"].offsets)
    off = off if off.ndim == 1 else off[0]
    alleles = [a for cell in rag["allele"].to_ak().to_list() for a in cell]
    return [
        sorted(
            (int(pos[j]), int(ilen[j]), bytes(alleles[j]))
            for j in range(int(off[i]), int(off[i + 1]))
        )
        for i in range(len(off) - 1)
    ]


def _decode_all(sv: SparseVar3, contig: str, reg=(0, 10_000)):
    calls, miss = sv.decode(contig, [reg], missing=True)
    return _cells(calls), _cells(miss)


def _appended(tmp: Path) -> SparseVar3:
    va = _write(tmp, "a", A)
    vb = _write(tmp, "b", B)
    out = tmp / "app.svar3"
    SparseVar3.from_vcf(out, va, tile_size=TILE, block_size=BLOCK)
    sv = SparseVar3(out)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(vb)
    return sv


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_append_warns_always(tmp_path: Path):
    va = _write(tmp_path, "a", A)
    vb = _write(tmp_path, "b", B)
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, va, tile_size=TILE, block_size=BLOCK)
    sv = SparseVar3(out)
    with pytest.warns(SparseVar3AppendWarning, match="unknown") as rec:
        n = sv.append(vb)
    assert n == 0
    msg = str(rec[0].message)
    assert "re-convert" in msg
    assert issubclass(SparseVar3AppendWarning, UserWarning)
    # `self` is reloaded.
    assert sv.available_samples == A + B


def test_append_old_bytes_untouched(tmp_path: Path):
    va = _write(tmp_path, "a", A)
    vb = _write(tmp_path, "b", B)
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, va, tile_size=TILE, block_size=BLOCK)
    meta = json.loads((out / "meta.json").read_text())

    def old_ranges() -> dict[str, str]:
        h = {}
        for contig, lens in meta["committed"].items():
            for rel, n in lens.items():
                b = (out / contig / rel).read_bytes()
                assert len(b) >= n
                h[f"{contig}/{rel}"] = hashlib.sha256(b[:n]).hexdigest()
            h.update(
                {
                    f"{contig}/{k}": v
                    for k, v in _tree_hashes(out / contig / "callsets" / "0").items()
                }
            )
        return h

    before = old_ranges()
    sv = SparseVar3(out)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(vb)
    assert old_ranges() == before
    new = json.loads((out / "meta.json").read_text())
    assert len(new["callsets"]) == 2
    assert new["callsets"][1]["first_block"] == len(meta["blocks"])
    assert new["blocks"][: len(meta["blocks"])] == meta["blocks"]
    assert new["contigs"] == ["chr1", "chr2", "chr3"]


def test_append_decode_union(tmp_path: Path):
    sv = _appended(tmp_path)
    joint_vcf = _write(tmp_path, "joint", A + B, joint=True)
    jout = tmp_path / "joint.svar3"
    SparseVar3.from_vcf(jout, joint_vcf, tile_size=TILE, block_size=BLOCK)
    joint = SparseVar3(jout)
    assert sv.available_samples == joint.available_samples
    for contig in ("chr1", "chr2", "chr3"):
        assert _decode_all(sv, contig) == _decode_all(joint, contig), contig

    # Sites only one callset lists: the other's samples have no calls, no missing.
    calls, miss = _decode_all(sv, "chr1", (249, 250))
    assert calls[:4] == [[], [], [], []]  # a, b: unknown at 250
    assert miss[:4] == [[], [], [], []]
    assert miss[6:8] == [[(249, 0, b"A")], [(249, 0, b"A")]]  # d is ./.

    df = sv.call_rate("chr1", [(0, 10_000)])
    by_pos = {
        (r["pos"], r["ilen"]): (r["n_listed"], r["n_missing"])
        for r in df.iter_rows(named=True)
    }
    assert by_pos[(99, 0)] == (8, 2)
    # The shared long insertion has ONE key across callsets (LUT dedupe).
    assert by_pos[(149, len(LONG) - 1)] == (8, 2)
    assert df.filter(pl.col("pos") == 149).height == 1
    assert by_pos[(199, 0)] == (4, 0)  # only A lists it
    assert by_pos[(249, 0)] == (4, 2)  # only B lists it
    assert by_pos[(399, len(LONG_B) - 1)] == (4, 0)
    r = df.filter(pl.col("pos") == 399).row(0, named=True)
    assert r["allele"] == LONG_B.encode()


def test_append_more_tiles(tmp_path: Path):
    va = _write(tmp_path, "a", A)
    far = [("chr1", 100, "A", "G", {"c": "0|1", "d": "0|0"})]
    far.append(("chr1", 5000, "A", "T", {"c": "1|0", "d": "0|1"}))
    vb = _write(tmp_path, "b", B, recs=far)
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, va, tile_size=TILE, block_size=BLOCK)
    old_ntiles = (out / "chr1" / "block_ntiles.bin").read_bytes()
    assert max(np.frombuffer(old_ntiles, np.uint32)) < 5000 // TILE
    sv = SparseVar3(out)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(vb)
    calls, miss = _decode_all(sv, "chr1", (4990, 5010))
    assert calls == [[], [], [], [], [(4999, 0, b"T")], [], [], [(4999, 0, b"T")]]
    assert miss == [[]] * 8


def _tree(root: Path) -> dict[str, str]:
    return _tree_hashes(root)


def test_append_validation(tmp_path: Path):
    va = _write(tmp_path, "a", A)
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, va, tile_size=TILE, block_size=BLOCK)
    before = _tree(out)
    sv = SparseVar3(out)

    # Duplicate sample names.
    with pytest.raises(ValueError, match="already in the store"):
        sv.append(va)
    assert _tree(out) == before

    # Ploidy mismatch: haploid store, diploid VCF.
    hb = VcfBuilder(samples=["h"], contigs=[("chr1", None)]).fmt("GT")
    hb.record("chr1", 100, ref="A", alt=[Seq("G")], gt=["1"])
    hv = hb.write(tmp_path / "h.vcf.gz", bgzip=True, index=True)
    hout = tmp_path / "h.svar3"
    SparseVar3.from_vcf(hout, hv, ploidy=1, tile_size=TILE, block_size=1)
    hbefore = _tree(hout)
    vb = _write(tmp_path, "b", B)
    with pytest.raises(ValueError, match="ploidy"):
        SparseVar3(hout).append(vb)
    assert _tree(hout) == hbefore
    # And diploid store, haploid VCF.
    with pytest.raises(ValueError, match="ploidy"):
        sv.append(hv)
    assert _tree(out) == before

    # An `unknown` store refuses appends.
    meta = json.loads((out / "meta.json").read_text())
    meta["missingness"] = "unknown"
    (out / "meta.json").write_text(json.dumps(meta))
    before = _tree(out)
    with pytest.raises(ValueError, match="unknown"):
        SparseVar3(out).append(vb)
    assert _tree(out) == before

    with pytest.raises(TypeError):
        sv.append(vb, tile_size=10)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="source_type"):
        sv.append(vb, source_type="bogus")  # type: ignore[arg-type]


def test_append_crash_recovery(tmp_path: Path):
    va = _write(tmp_path, "a", A)
    vb = _write(tmp_path, "b", B)
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, va, tile_size=TILE, block_size=BLOCK)
    want_old = {c: _decode_all(SparseVar3(out), c) for c in ("chr1", "chr2")}

    # A crashed append: bytes past the committed lengths (also on chr2, which
    # the new callset lacks, so its write never touches those files) and
    # orphan callsets the new write will not overwrite.
    garbage = [
        ("chr1", "chunks.bin"),
        ("chr1", "chunk_offset.bin"),
        ("chr2", "chunks.bin"),
        ("chr2", "chunk_offset.bin"),
        ("chr2", "indel/long_alleles.bin"),
    ]
    old_committed = json.loads((out / "meta.json").read_text())["committed"]
    for contig, f in garbage:
        with open(out / contig / f, "ab") as fh:
            fh.write(b"\xde\xad\xbe\xef" * 7)
    orphans = [
        out / "chr1" / "callsets" / "1" / "info" / "X.bin",
        out / "chr1" / "callsets" / "2" / "snp" / "sites.bin",
        out / "chr2" / "callsets" / "2" / "indel" / "sites.bin",
    ]
    for o in orphans:
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_bytes(b"junk")
    assert {c: _decode_all(SparseVar3(out), c) for c in ("chr1", "chr2")} == want_old

    sv = SparseVar3(out)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(vb)
    committed = json.loads((out / "meta.json").read_text())["committed"]
    for contig, f in garbage:
        assert (out / contig / f).stat().st_size == committed[contig][f], (contig, f)
    # chr2 has no new tiles: its data files did not grow past the old commit.
    for f in ("chunks.bin", "indel/long_alleles.bin"):
        assert committed["chr2"][f] == old_committed["chr2"][f]
    for o in orphans:
        assert not o.exists(), o
    assert not (out / "chr1" / "callsets" / "2").exists()
    joint_vcf = _write(tmp_path, "joint", A + B, joint=True)
    jout = tmp_path / "joint.svar3"
    SparseVar3.from_vcf(jout, joint_vcf, tile_size=TILE, block_size=BLOCK)
    joint = SparseVar3(jout)
    for contig in ("chr1", "chr2", "chr3"):
        assert _decode_all(sv, contig) == _decode_all(joint, contig), contig


# ------------------------------------------------------------------ fields


def _field_vcf(tmp: Path, name: str, samples: list[str], recs) -> Path:
    bld = (
        VcfBuilder(samples=samples, contigs=[("chr1", None)])
        .fmt("GT")
        .info("AC", Number.A, Type.INTEGER)
        .fmt("DP", Number.ONE, Type.INTEGER)
    )
    for pos, alt, gts, ac, dps in recs:
        bld.record(
            "chr1",
            pos,
            ref="A",
            alt=[Seq(alt)],
            gt=gts,
            info={"AC": ac},
            DP=[[d] for d in dps],
        )
    return bld.write(tmp / f"{name}.vcf.gz", bgzip=True, index=True)


def test_append_fields(tmp_path: Path):
    va = _field_vcf(tmp_path, "a", A, [(100, "G", ["0|1", "1|1"], 3, [10, 20])])
    vb = _field_vcf(tmp_path, "b", B, [(100, "G", ["1|0", "0|0"], 1, [30, 40])])
    out = tmp_path / "s.svar3"
    kw = {"info_fields": ["AC"], "format_fields": ["DP"]}
    SparseVar3.from_vcf(out, va, tile_size=TILE, block_size=BLOCK, **kw)
    sv = SparseVar3(out, fields=["AC", "DP"])
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(vb, **kw)
    rag = sv.decode("chr1", [(0, 1000)])
    ac = np.asarray(rag["AC"].data).tolist()
    dp = np.asarray(rag["DP"].data).tolist()
    # Calls: a hap 1, b haps 0 and 1, c hap 0.
    assert ac == [3, 3, 3, 1]
    assert dp == [10, 20, 20, 30]
    assert sv.available_fields.keys() == {"AC", "DP"}

    # A different field set is refused before any write.
    vc = _field_vcf(tmp_path, "c", ["e"], [(100, "G", ["0|1"], 1, [5])])
    before = _tree(out)
    with (
        pytest.warns(SparseVar3AppendWarning),
        pytest.raises(ValueError, match="fields"),
    ):
        sv.append(vc, info_fields=["AC"])
    assert _tree(out) == before

    # New values that do not fit the store's dtype (u8) are refused, and
    # nothing is committed.
    vd = _field_vcf(tmp_path, "d", ["f"], [(100, "G", ["0|1"], 1, [70_000])])
    meta_before = (out / "meta.json").read_bytes()
    with (
        pytest.warns(SparseVar3AppendWarning),
        pytest.raises(ValueError, match=r"DP(.|\n)*explicit wider `dtype`"),
    ):
        sv.append(vd, **kw)
    assert (out / "meta.json").read_bytes() == meta_before
    assert SparseVar3(out).available_samples == A + B


# ------------------------------------------------------------------ pgen dosages


def test_append_pgen_dosage_order(tmp_path: Path):
    """Dosage fields listed in a different order than the store's keep their
    own values (PGEN reads dosage fields positionally)."""
    import subprocess

    from genoray import DosageField, SparseVar2

    from tests.data.fixtures import biallelic
    from tests.test_svar3_sources import _cells as _fcells

    vcf = biallelic().write(tmp_path / "bial.vcf.gz", bgzip=True, index=True)

    def plink(out: str, *extra: str) -> Path:
        subprocess.run(
            ["plink2", "--make-pgen", "--output-chr", "chrM", "--vcf", str(vcf)]
            + list(extra)
            + ["--out", str(tmp_path / out), "--vcf-half-call", "r"],
            check=True,
            capture_output=True,
        )
        return tmp_path / f"{out}.pgen"

    ds = plink("ds", "dosage=DS")  # DS dosages (0.9 at chr*:81265 sample1)
    hc = plink("hc")  # hardcall-derived dosages (1.0 there)
    d_ds = DosageField(name="ds")
    d_hc = DosageField(name="hc", source=hc)

    out = tmp_path / "s.svar3"
    SparseVar3.from_pgen(
        out, ds, samples=["sample2"], dosages=[d_ds, d_hc], tile_size=16, block_size=2
    )
    sv = SparseVar3(out, fields=["ds", "hc"])
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(ds, source_type="pgen", samples=["sample1"], dosages=[d_hc, d_ds])

    s2 = tmp_path / "s.svar2"
    SparseVar2.from_pgen(s2, ds, no_reference=True, dosages=[d_ds, d_hc])
    sv2 = SparseVar2(s2, fields=["ds", "hc"])
    reg = [(81_000, 82_000)]
    differ = False
    for contig in ("chr1", "chr2"):
        got = _fcells(
            sv.decode(contig, reg, samples=["sample1", "sample2"]), ("ds", "hc")
        )
        want = _fcells(sv2.decode(contig, reg), ("ds", "hc"))
        assert got == want, contig
        # Appended sample1 (cells 0, 1): DS 0.9 vs hardcall 1.0 at 81265.
        differ |= any(c[3] != c[4] for cell in got[:2] for c in cell)
    assert differ  # the two fields are distinguishable: a swap would show
