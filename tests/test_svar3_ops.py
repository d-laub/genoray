"""SVAR3 store operations: `subset_contigs`, `concat`, `split_by_contig` and
`write_view`.

`write_view` is checked by equivalence: every query on the view (decode with
missing calls and fields, region_counts, call_rate) equals the same query on
the source restricted to the view's samples and regions.
"""

from __future__ import annotations

import json
import math
import random
import shutil
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from genoray import CallFilter, SparseVar2, SparseVar3, SparseVar3AppendWarning
from vcfixture import Number, Seq, Type, VcfBuilder

TILE = 100
BLOCK = 4
CONTIGS = ["chr1", "chr2", "chr10"]
SAMPLES = [f"s{i}" for i in range(7)]
GTS = ["0|0"] * 6 + ["0|1", "1|0", "1|1", "./.", "1|.", "0/1"]
LONG = "GATTACAGATTACAGATTACA"


def _random_vcf(path: Path, samples: list[str], seed: int, n: int = 160) -> Path:
    rng = random.Random(seed)
    bld = (
        VcfBuilder(samples=samples, contigs=[(c, None) for c in CONTIGS])
        .fmt("GT")
        .info("AC", Number.A, Type.INTEGER)
        .info("AF", Number.A, Type.FLOAT)
        .fmt("DP", Number.ONE, Type.INTEGER)
        .fmt("GQ", Number.ONE, Type.FLOAT)
    )
    recs = []
    for contig in CONTIGS:
        for pos in sorted(rng.sample(range(2, 1500), n // len(CONTIGS))):
            kind = rng.random()
            if kind < 0.55:
                ref, alt = "A", rng.choice("CGT")
            elif kind < 0.7:
                ref, alt = "C", "C" + rng.choice(["T", "TT", LONG])
            elif kind < 0.9:
                d = rng.choice([1, 2, 5, 40, 130])
                ref, alt = "G" + "A" * d, "G"
            else:
                ref, alt = "TAC", "T"
            recs.append((contig, pos, ref, alt))
    for contig, pos, ref, alt in recs:
        gt = [rng.choice(GTS) for _ in samples]
        dp = [rng.choice([".", 3, 10, 25, 60]) for _ in samples]
        gq = [rng.choice([".", 5.5, 20.25, 40.0, 99.0]) for _ in samples]
        bld.record(
            contig,
            pos,
            ref=ref,
            alt=[Seq(alt)],
            gt=gt,
            info={"AC": [rng.randint(0, 9)], "AF": [round(rng.random(), 3)]},
            DP=dp,
            GQ=gq,
        )
    return bld.write(path, bgzip=True, index=True)


FIELDS = ["AC", "AF", "DP", "GQ"]


@pytest.fixture(scope="module")
def vcfs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("svar3_ops_vcf")
    return {
        "joint": _random_vcf(tmp / "joint.vcf.gz", SAMPLES, seed=1),
        "a": _random_vcf(tmp / "a.vcf.gz", SAMPLES[:4], seed=2),
        "b": _random_vcf(tmp / "b.vcf.gz", ["t0", "t1", "t2"], seed=3),
    }


def _write3(out: Path, vcf: Path, **kw) -> SparseVar3:
    SparseVar3.from_vcf(
        out,
        vcf,
        tile_size=TILE,
        block_size=BLOCK,
        info_fields=["AC", "AF"],
        format_fields=["DP", "GQ"],
        **kw,
    )
    return SparseVar3(out, fields=FIELDS)


@pytest.fixture(scope="module")
def single(tmp_path_factory: pytest.TempPathFactory, vcfs) -> SparseVar3:
    tmp = tmp_path_factory.mktemp("svar3_ops_single")
    return _write3(tmp / "s.svar3", vcfs["joint"], ilen_prefix=True)


@pytest.fixture(scope="module")
def appended(tmp_path_factory: pytest.TempPathFactory, vcfs) -> SparseVar3:
    tmp = tmp_path_factory.mktemp("svar3_ops_app")
    sv = _write3(tmp / "app.svar3", vcfs["a"])
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(vcfs["b"], info_fields=["AC", "AF"], format_fields=["DP", "GQ"])
    return SparseVar3(sv.path, fields=FIELDS)


@pytest.fixture(scope="module")
def unknown(tmp_path_factory: pytest.TempPathFactory, vcfs) -> SparseVar3:
    tmp = tmp_path_factory.mktemp("svar3_ops_unknown")
    SparseVar2.from_vcf(
        tmp / "s.svar2",
        vcfs["joint"],
        no_reference=True,
        info_fields=["AC", "AF"],
        format_fields=["DP", "GQ"],
    )
    SparseVar3.from_svar2(
        tmp / "u.svar3", tmp / "s.svar2", tile_size=TILE, block_size=BLOCK
    )
    sv = SparseVar3(tmp / "u.svar3")
    assert sv.missingness == "unknown"
    return SparseVar3(sv.path, fields=list(sv.available_fields))


# ---------------------------------------------------------------- helpers


def _norm(x):
    x = x.item() if hasattr(x, "item") else x
    return "nan" if isinstance(x, float) and math.isnan(x) else x


def _cells(rag, fields: list[str]) -> list[list[tuple]]:
    pos = np.asarray(rag["pos"].data)
    ilen = np.asarray(rag["ilen"].data)
    off = np.asarray(rag["pos"].offsets)
    off = off if off.ndim == 1 else off[0]
    alleles = [a for cell in rag["allele"].to_ak().to_list() for a in cell]
    cols = [np.asarray(rag[f].data) for f in fields]
    return [
        sorted(
            (int(pos[j]), int(ilen[j]), bytes(alleles[j]))
            + tuple(_norm(c[j]) for c in cols)
            for j in range(int(off[i]), int(off[i + 1]))
        )
        for i in range(len(off) - 1)
    ]


def _decode(sv: SparseVar3, contig, regs, overlap, samples=None, fields=()):
    sv = sv.with_fields(list(fields))
    missing = sv.missingness == "recorded"
    got = sv.decode(
        contig, regs, samples=samples, missing=missing, regions_overlap=overlap
    )
    if missing:
        calls, miss = got
        return _cells(calls, list(fields)), _cells(miss, [])
    return _cells(got, list(fields)), None


def _sites(df) -> dict:
    return {
        (r["region"], r["pos"], r["ilen"], r["allele"]): (r["n_listed"], r["n_missing"])
        for r in df.iter_rows(named=True)
    }


def _assert_view_equal(
    src: SparseVar3,
    view: SparseVar3,
    regions: dict[str, list[tuple[int, int]]],
    overlap: str,
    fields: list[str],
    listing: dict[str, set] | None = None,
    check_call_rate: bool = True,
):
    """Every query on `view` equals the source restricted to its samples."""
    samples = view.available_samples
    assert view.contigs == [c for c in src.contigs if c in regions]
    assert view.missingness == src.missingness
    assert view.tile_size == src.tile_size and view.block_size == src.block_size
    assert sorted(view.available_fields) == sorted(fields)
    for contig, regs in regions.items():
        # Query the regions themselves and windows inside them.
        queries = [regs] + [[(s, s + (e - s) // 2)] for s, e in regs if e - s > 1]
        for q in queries:
            assert _decode(view, contig, q, overlap, fields=fields) == _decode(
                src, contig, q, overlap, samples=samples, fields=fields
            )
            got = view.region_counts(contig, q, regions_overlap=overlap)
            want = src.region_counts(
                contig, q, samples=samples, regions_overlap=overlap
            )
            assert np.array_equal(np.asarray(got), np.asarray(want))
        if src.missingness != "recorded" or not check_call_rate:
            continue
        got = _sites(view.call_rate(contig, regs, regions_overlap=overlap))
        full = src.call_rate(contig, regs, regions_overlap=overlap)
        _, miss = src.decode(
            contig, regs, samples=samples, missing=True, regions_overlap=overlap
        )
        # Missing calls per (region, site) among the view's samples.
        n_miss: Counter = Counter()
        for i, cell in enumerate(_cells(miss, [])):
            for p, il, a in cell:
                n_miss[(p, il, a)] += 1
        kept = set(samples)
        want = {}
        for r in full.iter_rows(named=True):
            site = (r["pos"], r["ilen"], r["allele"])
            if listing is None:
                n_listed = len(samples) * src.ploidy
            else:
                n_listed = sum(
                    len(kept & set(cs)) * src.ploidy
                    for cs, sites in listing[contig].items()
                    if site in sites
                )
            if n_listed:
                want[(r["region"], *site)] = (n_listed, 0)
        # Each region counts its own missing calls (decode reports them
        # once per region the site overlaps; rebuild per region).
        for (reg_i, p, il, a), (nl, _) in list(want.items()):
            _, m = src.decode(
                contig,
                [regs[reg_i]],
                samples=samples,
                missing=True,
                regions_overlap=overlap,
            )
            cnt = sum(1 for cell in _cells(m, []) for x in cell if x == (p, il, a))
            want[(reg_i, p, il, a)] = (nl, cnt)
        assert got == want


# ---------------------------------------------------------------- write_view


REGIONS = {"chr1": [(0, 180), (420, 1100)], "chr10": [(250, 900)]}


def _bed(regions: dict[str, list[tuple[int, int]]]) -> list[tuple[str, int, int]]:
    return [(c, s, e) for c, rs in regions.items() for s, e in rs]


@pytest.mark.parametrize("overlap", ["pos", "variant"])
@pytest.mark.parametrize("samples", [["s5", "s1", "s3"], SAMPLES, ["s6"]])
def test_view_single_equivalent(tmp_path, single, overlap, samples):
    out = tmp_path / "v.svar3"
    single.write_view(
        _bed(REGIONS), samples, out, fields=FIELDS, regions_overlap=overlap
    )
    view = SparseVar3(out, fields=FIELDS)
    assert view.available_samples == samples
    assert json.loads((out / "meta.json").read_text())["ilen_prefix"] is True
    _assert_view_equal(single, view, REGIONS, overlap, FIELDS)


def test_view_keeps_zero_carrier_sites(tmp_path, single):
    """A site with no carrier among the kept samples stays listed."""
    out = tmp_path / "v.svar3"
    single.write_view(_bed(REGIONS), ["s6"], out)
    view = SparseVar3(out)
    df = view.call_rate("chr1", REGIONS["chr1"], regions_overlap="pos")
    calls, _ = view.decode("chr1", REGIONS["chr1"], missing=True, regions_overlap="pos")
    carried = {(p, il, a) for cell in _cells(calls, []) for p, il, a in cell}
    listed = {(r["pos"], r["ilen"], r["allele"]) for r in df.iter_rows(named=True)}
    assert listed - carried, "expected listed sites with no carrier in the view"
    assert (df["n_listed"] == 2).all()


def test_view_subset_fields(tmp_path, single):
    out = tmp_path / "v.svar3"
    single.write_view(_bed(REGIONS), ["s2", "s0"], out, fields=["GQ", "AC"])
    view = SparseVar3(out, fields=["AC", "GQ"])
    meta = json.loads((out / "meta.json").read_text())
    src_meta = json.loads((single.path / "meta.json").read_text())
    want = [f for f in src_meta["fields"] if f["name"] in ("AC", "GQ")]
    assert meta["fields"] == want
    _assert_view_equal(single, view, REGIONS, "pos", ["AC", "GQ"])
    # Default: genotypes only.
    single.write_view(_bed(REGIONS), ["s2"], tmp_path / "g.svar3")
    assert SparseVar3(tmp_path / "g.svar3").available_fields == {}


@pytest.mark.parametrize("overlap", ["pos", "variant"])
@pytest.mark.parametrize(
    "samples",
    [["t2", "s1", "t0"], ["s3", "s0"], ["t1"], SAMPLES[:4] + ["t0", "t1", "t2"]],
)
def test_view_appended_equivalent(tmp_path, vcfs, appended, overlap, samples):
    out = tmp_path / "v.svar3"
    appended.write_view(
        _bed(REGIONS), samples, out, fields=FIELDS, regions_overlap=overlap
    )
    view = SparseVar3(out, fields=FIELDS)
    # Grouped by callset (store order), caller order within one.
    a = [s for s in samples if s.startswith("s")]
    b = [s for s in samples if s.startswith("t")]
    assert view.available_samples == a + b
    meta = json.loads((out / "meta.json").read_text())
    assert len(meta["callsets"]) == bool(a) + bool(b)
    # Which sites each callset lists, from the callsets written alone.
    listing: dict[str, dict] = {}
    for name, vcf, cs in (
        ("a", vcfs["a"], SAMPLES[:4]),
        ("b", vcfs["b"], ["t0", "t1", "t2"]),
    ):
        alone = _write3(tmp_path / f"{name}.svar3", vcf)
        for contig, regs in REGIONS.items():
            df = alone.call_rate(contig, regs, regions_overlap=overlap)
            listing.setdefault(contig, {})[tuple(cs)] = {
                (r["pos"], r["ilen"], r["allele"]) for r in df.iter_rows(named=True)
            }
    _assert_view_equal(appended, view, REGIONS, overlap, FIELDS, listing)


@pytest.mark.parametrize("samples", [["s4", "s2"], SAMPLES])
def test_view_unknown_equivalent(tmp_path, unknown, samples):
    out = tmp_path / "v.svar3"
    fields = list(unknown.available_fields)
    unknown.write_view(_bed(REGIONS), samples, out, fields=fields)
    view = SparseVar3(out, fields=fields)
    assert view.missingness == "unknown"
    _assert_view_equal(unknown, view, REGIONS, "pos", fields)


def test_view_whole_store_round_trip(tmp_path, single):
    """All samples and whole contigs: identical queries everywhere."""
    out = tmp_path / "v.svar3"
    whole = [(c, 0, 2**31 - 1) for c in single.contigs]
    single.write_view(whole, SAMPLES, out, fields=FIELDS, regions_overlap="pos")
    view = SparseVar3(out, fields=FIELDS)
    regions = {c: [(0, 10_000)] for c in single.contigs}
    _assert_view_equal(single, view, regions, "pos", FIELDS)
    for c in single.contigs:
        assert view.call_rate(c, [(0, 10_000)]).equals(
            single.call_rate(c, [(0, 10_000)])
        )
        tiles = list(range(16))
        assert np.array_equal(view.ilen_prefix(c, tiles), single.ilen_prefix(c, tiles))


@pytest.mark.parametrize("keep_missing", [True, False])
def test_view_call_filter(tmp_path, single, keep_missing):
    samples = ["s0", "s1", "s2", "s5"]
    cf = CallFilter(
        "GQ", ">=", 20.25, samples=["s0", "s1", "s5"], keep_missing=keep_missing
    )
    out = tmp_path / "v.svar3"
    single.write_view(_bed(REGIONS), samples, out, fields=["GQ"], call_filter=cf)
    view = SparseVar3(out, fields=["GQ"])
    src = single.with_fields(["GQ"])
    for contig, regs in REGIONS.items():
        calls, miss = src.decode(
            contig, regs, samples=samples, missing=True, regions_overlap="pos"
        )
        vcalls, vmiss = view.decode(contig, regs, missing=True, regions_overlap="pos")
        want_calls, want_miss = [], []
        for i, (cell, mcell) in enumerate(zip(_cells(calls, ["GQ"]), _cells(miss, []))):
            # Cells are (region, sample, ploid), ploidy 2.
            in_scope = samples[(i // 2) % len(samples)] in cf.samples
            keep, drop = [], []
            for row in cell:
                gq = row[3]
                ok = (gq == "nan" and keep_missing) or (gq != "nan" and gq >= 20.25)
                (keep if ok or not in_scope else drop).append(row)
            want_calls.append(keep)
            want_miss.append(sorted(mcell + [r[:3] for r in drop]))
        assert _cells(vcalls, ["GQ"]) == want_calls
        assert _cells(vmiss, []) == want_miss


def test_view_errors(tmp_path, single):
    out = tmp_path / "v.svar3"
    with pytest.raises(ValueError, match="at least one sample"):
        single.write_view(_bed(REGIONS), [], out)
    with pytest.raises(ValueError):
        single.write_view(_bed(REGIONS), ["nope"], out)
    with pytest.raises(ValueError, match="Fields not found"):
        single.write_view(_bed(REGIONS), ["s0"], out, fields=["XX"])
    with pytest.raises(ValueError, match="FORMAT"):
        single.write_view(
            _bed(REGIONS), ["s0"], out, call_filter=CallFilter("AC", ">", 1)
        )
    with pytest.raises(ValueError, match="regions_overlap"):
        single.write_view(_bed(REGIONS), ["s0"], out, regions_overlap="record")
    with pytest.raises(ValueError, match="in place"):
        single.write_view(_bed(REGIONS), ["s0"], single.path, overwrite=True)
    single.write_view(_bed(REGIONS), ["s0"], out)
    with pytest.raises(FileExistsError):
        single.write_view(_bed(REGIONS), ["s0"], out)
    single.write_view(_bed(REGIONS), ["s1"], out, overwrite=True)
    assert SparseVar3(out).available_samples == ["s1"]


def test_view_corrupt_source(tmp_path, single):
    src = tmp_path / "src.svar3"
    shutil.copytree(single.path, src)
    chunks = src / "chr1" / "chunks.bin"
    data = bytearray(chunks.read_bytes())
    data[len(data) // 2 : len(data) // 2 + 64] = b"\xff" * 64
    chunks.write_bytes(bytes(data))
    with pytest.raises((ValueError, OSError)):
        SparseVar3(src).write_view([("chr1", 0, 10_000)], SAMPLES, tmp_path / "v.svar3")
    # Truncated below the committed length.
    with open(chunks, "r+b") as f:
        f.truncate(10)
    with pytest.raises((ValueError, OSError)):
        SparseVar3(src).write_view([("chr1", 0, 10_000)], SAMPLES, tmp_path / "w.svar3")


@pytest.mark.parametrize("seed", range(8))
def test_view_corrupt_site_list_raises(tmp_path, single, seed):
    """Scrambled site-list bytes give ValueError/OSError, never a Rust panic
    (pyo3's PanicException is a BaseException, so `raises` would miss it)."""
    src = tmp_path / "src.svar3"
    shutil.copytree(single.path, src)
    sites = src / "chr1" / "callsets" / "0" / "snp" / "sites.bin"
    data = bytearray(sites.read_bytes())
    rng = random.Random(seed)
    for _ in range(16):
        i = rng.randrange(16, len(data))
        data[i] = rng.randrange(256)
    sites.write_bytes(bytes(data))
    try:
        SparseVar3(src).write_view(
            [("chr1", 0, 10_000)], SAMPLES, tmp_path / "v.svar3", fields=FIELDS
        )
    except (ValueError, OSError):
        pass


def test_view_corrupt_meta_raises(tmp_path, single):
    for edit, err in [
        (lambda m: m.update(block_size=0), OSError),
        (lambda m: m["blocks"][0].update(callset=1), ValueError),
    ]:
        src = tmp_path / "src.svar3"
        shutil.rmtree(src, ignore_errors=True)
        shutil.copytree(single.path, src)
        m = json.loads((src / "meta.json").read_text())
        edit(m)
        (src / "meta.json").write_text(json.dumps(m))
        with pytest.raises((ValueError, OSError)) as e:
            SparseVar3(src).write_view(
                [("chr1", 0, 10_000)], SAMPLES, tmp_path / "v.svar3"
            )
        assert isinstance(e.value, err), e.value


# ---------------------------------------------------------------- subset/concat/split


def _same_queries(a: SparseVar3, b: SparseVar3, contig: str):
    reg = [(0, 10_000)]
    assert _decode(a, contig, reg, "variant", fields=FIELDS) == _decode(
        b, contig, reg, "variant", fields=FIELDS
    )
    if a.missingness == "recorded":
        assert a.call_rate(contig, reg).equals(b.call_rate(contig, reg))


@pytest.mark.parametrize("mode", ["copy", "hardlink", "symlink"])
def test_subset_contigs(tmp_path, single, mode):
    out = tmp_path / "sub.svar3"
    single.subset_contigs(out, ["10", "chr1"], mode=mode)
    sub = SparseVar3(out, fields=FIELDS)
    assert sub.contigs == ["chr1", "chr10"]
    assert sub.available_samples == single.available_samples
    for c in sub.contigs:
        _same_queries(sub, single, c)
    with pytest.raises(ValueError, match="not found"):
        single.subset_contigs(tmp_path / "x.svar3", ["chrZ"])
    with pytest.raises(FileExistsError):
        single.subset_contigs(out, ["chr1"])
    if mode != "copy":
        # Refused before the append warning is emitted.
        with warnings.catch_warnings():
            warnings.simplefilter("error", SparseVar3AppendWarning)
            with pytest.raises(ValueError, match="linked"):
                sub.append(tmp_path / "never-read.vcf.gz")


def test_split_concat_round_trip(tmp_path, appended):
    parts = appended.split_by_contig(tmp_path / "parts")
    assert [p.name for p in parts] == [f"{c}.svar3" for c in appended.contigs]
    out = tmp_path / "cat.svar3"
    SparseVar3.concat(out, list(reversed(parts)))
    cat = SparseVar3(out, fields=FIELDS)
    assert cat.contigs == ["chr1", "chr2", "chr10"]
    src_meta = json.loads((appended.path / "meta.json").read_text())
    cat_meta = json.loads((out / "meta.json").read_text())
    assert cat_meta == src_meta
    for c in cat.contigs:
        _same_queries(cat, appended, c)


def _movable(src: SparseVar3, path: Path, cold: bool) -> SparseVar3:
    """A private copy of `src` that `mode="move"` may consume."""
    if cold:
        src.compress(path)
    else:
        shutil.copytree(src.path, path)
    return SparseVar3(path, fields=FIELDS)


@pytest.mark.parametrize("cold", [False, True])
def test_subset_contigs_move(tmp_path, appended, cold):
    """#271: the output's meta.json is built from the moved directories."""
    src = _movable(appended, tmp_path / "src.svar3", cold)
    features = src._meta["features"]
    out = tmp_path / "sub.svar3"
    src.subset_contigs(out, ["10", "chr1"], mode="move")
    sub = SparseVar3(out, fields=FIELDS)
    assert sub.contigs == ["chr1", "chr10"]
    assert sub._meta["features"] == features
    sub.verify()
    for c in sub.contigs:
        _same_queries(sub, appended, c)
        assert not (src.path / c).exists()
    assert (src.path / "chr2").is_dir()


@pytest.mark.parametrize("cold", [False, True])
def test_split_concat_move_round_trip(tmp_path, appended, cold):
    """#271: `split_by_contig` then `concat`, both by moving."""
    src = _movable(appended, tmp_path / "src.svar3", cold)
    src_meta = json.loads((src.path / "meta.json").read_text())
    parts = src.split_by_contig(tmp_path / "parts", mode="move")
    assert [p.name for p in parts] == [f"{c}.svar3" for c in appended.contigs]
    for p, c in zip(parts, appended.contigs):
        assert not (src.path / c).exists()
        part = SparseVar3(p, fields=FIELDS)
        assert part.contigs == [c]
        _same_queries(part, appended, c)
    out = tmp_path / "cat.svar3"
    SparseVar3.concat(out, list(reversed(parts)), mode="move")
    assert json.loads((out / "meta.json").read_text()) == src_meta
    cat = SparseVar3(out, fields=FIELDS)
    cat.verify()
    for p, c in zip(parts, appended.contigs):
        assert not (p / c).exists()
        _same_queries(cat, appended, c)


def test_concat_errors(tmp_path, single, appended, vcfs):
    parts = single.split_by_contig(tmp_path / "parts")
    with pytest.raises(ValueError, match="disjoint"):
        SparseVar3.concat(tmp_path / "x.svar3", [parts[0], single.path])
    with pytest.raises(ValueError, match="at least one"):
        SparseVar3.concat(tmp_path / "x.svar3", [])
    app_parts = appended.split_by_contig(tmp_path / "app_parts")
    with pytest.raises(ValueError, match="samples"):
        SparseVar3.concat(tmp_path / "x.svar3", [parts[0], app_parts[1]])
    other = tmp_path / "t.svar3"
    SparseVar3.from_vcf(
        other,
        vcfs["joint"],
        tile_size=TILE * 2,
        block_size=BLOCK,
        info_fields=["AC", "AF"],
        format_fields=["DP", "GQ"],
    )
    SparseVar3(other).subset_contigs(tmp_path / "t2.svar3", ["chr2"])
    with pytest.raises(ValueError, match="tile_size"):
        SparseVar3.concat(tmp_path / "x.svar3", [parts[0], tmp_path / "t2.svar3"])
    nofields = tmp_path / "nf.svar3"
    SparseVar3.from_vcf(nofields, vcfs["joint"], tile_size=TILE, block_size=BLOCK)
    SparseVar3(nofields).subset_contigs(tmp_path / "nf2.svar3", ["chr2"])
    with pytest.raises(ValueError, match="fields"):
        SparseVar3.concat(tmp_path / "x.svar3", [parts[0], tmp_path / "nf2.svar3"])
    assert not (tmp_path / "x.svar3").exists()


def _strip_checksums(store: Path) -> None:
    """Make `store` look like a pre-checksum (format_minor 0) store."""
    p = store / "meta.json"
    m = json.loads(p.read_text())
    del m["format_minor"]
    del m["features"]
    for c, lens in m["committed"].items():
        del lens["chunk_crc32.bin"]
        (store / c / "chunk_crc32.bin").unlink()
    p.write_text(json.dumps(m))


def test_ops_checksums_and_features(tmp_path, single):
    """Copies keep checksums as they are; views recompute them; concat needs
    equal features; unknown features are refused."""
    parts = single.split_by_contig(tmp_path / "parts")
    for p in parts:
        sv = SparseVar3(p)
        assert sv.has_checksums
        sv.verify()
    cat = tmp_path / "cat.svar3"
    SparseVar3.concat(cat, parts)
    assert SparseVar3(cat).has_checksums
    SparseVar3(cat).verify()

    # A source without checksums: copies stay without, the view gains them.
    old = tmp_path / "old.svar3"
    shutil.copytree(single.path, old)
    _strip_checksums(old)
    sv_old = SparseVar3(old, fields=FIELDS)
    assert not sv_old.has_checksums
    sv_old.subset_contigs(tmp_path / "old_sub.svar3", ["chr2"])
    assert not SparseVar3(tmp_path / "old_sub.svar3").has_checksums
    assert not (tmp_path / "old_sub.svar3" / "chr2" / "chunk_crc32.bin").exists()
    view = tmp_path / "old_view.svar3"
    sv_old.write_view(_bed(REGIONS), SAMPLES[:3], view, fields=FIELDS)
    v = SparseVar3(view, fields=FIELDS)
    assert v.has_checksums
    v.verify()
    vm = json.loads((view / "meta.json").read_text())
    for lens in vm["committed"].values():
        assert lens["chunk_crc32.bin"] == lens["chunk_len.bin"]

    with pytest.raises(ValueError, match="features"):
        SparseVar3.concat(tmp_path / "x.svar3", [parts[0], tmp_path / "old_sub.svar3"])
    assert not (tmp_path / "x.svar3").exists()

    # Unknown feature: refused before anything is written.
    unk = tmp_path / "unk.svar3"
    shutil.copytree(parts[0], unk)
    m = json.loads((unk / "meta.json").read_text())
    m["features"]["optional"].append("from_the_future")
    (unk / "meta.json").write_text(json.dumps(m))
    sv_unk = SparseVar3(unk)
    with pytest.raises(OSError, match="from_the_future"):
        sv_unk.subset_contigs(tmp_path / "u2.svar3", sv_unk.contigs)
    assert not (tmp_path / "u2.svar3").exists()
    with pytest.raises(OSError, match="from_the_future"):
        sv_unk.write_view(_bed(REGIONS), SAMPLES[:1], tmp_path / "u3.svar3")
    assert not (tmp_path / "u3.svar3" / "meta.json").exists()

    # A copy of a minor-0 store stays minor 0.
    old_meta = json.loads((tmp_path / "old_sub.svar3" / "meta.json").read_text())
    assert old_meta.get("format_minor", 0) == 0


def test_view_duplicate_atoms(tmp_path):
    """Repeated records (same site, several rows) and split multi-allelics
    at one position survive the view's key remap."""
    rng = random.Random(7)
    bld = (
        VcfBuilder(samples=SAMPLES, contigs=[(c, None) for c in CONTIGS])
        .fmt("GT")
        .info("AC", Number.A, Type.INTEGER)
        .info("AF", Number.A, Type.FLOAT)
        .fmt("DP", Number.ONE, Type.INTEGER)
        .fmt("GQ", Number.ONE, Type.FLOAT)
    )
    for pos in range(10, 1400, 37):
        snps = [("A", "C")] * 3 if pos % 2 else [("A", "C"), ("A", "G")]
        # A long insertion (LUT key), twice.
        for ref, alt in snps + [("A", "A" + LONG)] * 2:
            bld.record(
                "chr1",
                pos,
                ref=ref,
                alt=[Seq(alt)],
                gt=[rng.choice(GTS) for _ in SAMPLES],
                info={"AC": [rng.randint(0, 9)], "AF": [round(rng.random(), 3)]},
                DP=[rng.choice([".", 3, 10]) for _ in SAMPLES],
                GQ=[rng.choice([".", 5.5, 40.0]) for _ in SAMPLES],
            )
    vcf = bld.write(tmp_path / "dup.vcf.gz", bgzip=True, index=True)
    src = _write3(tmp_path / "dup.svar3", vcf, ilen_prefix=True)
    regions = {"chr1": [(0, 500), (700, 1450)]}
    samples = ["s6", "s0", "s3"]
    out = tmp_path / "v.svar3"
    src.write_view(_bed(regions), samples, out, fields=FIELDS)
    view = SparseVar3(out, fields=FIELDS)
    # The call_rate oracle keys sites by (pos, ilen, allele), which merges
    # duplicate rows; check call_rate on an all-sample view instead.
    _assert_view_equal(src, view, regions, "pos", FIELDS, check_call_rate=False)
    src.write_view(_bed(regions), SAMPLES, tmp_path / "all.svar3")
    full = SparseVar3(tmp_path / "all.svar3")
    for regs in regions.values():
        assert full.call_rate("chr1", regs, regions_overlap="pos").equals(
            src.call_rate("chr1", regs, regions_overlap="pos")
        )
    # Duplicates really are there: one site listed on several rows.
    cr = src.call_rate("chr1", [(0, 1450)], regions_overlap="pos")
    assert cr.select("pos", "ilen", "allele").is_duplicated().any()


def test_view_ilen_prefix_multi_callset(tmp_path, vcfs):
    """A sample-subset view of an appended store keeps ilen_prefix equal to
    the source's for the kept samples (whole contigs)."""
    sv = _write3(tmp_path / "app.svar3", vcfs["a"], ilen_prefix=True)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(vcfs["b"], info_fields=["AC", "AF"], format_fields=["DP", "GQ"])
    src = SparseVar3(sv.path, fields=FIELDS)
    out = tmp_path / "v.svar3"
    whole = [(c, 0, 2**31 - 1) for c in src.contigs]
    src.write_view(whole, ["t2", "s1", "t0", "s3"], out, regions_overlap="pos")
    view = SparseVar3(out)
    assert view.available_samples == ["s1", "s3", "t2", "t0"]
    for c in view.contigs:
        tiles = list(range(16))
        got = view.ilen_prefix(c, tiles)
        want = src.ilen_prefix(c, tiles, samples=view.available_samples)
        assert np.array_equal(got, want)
        assert np.abs(want).sum() > 0


# ------------------------------------------------- write_view drop_empty_sites


def _live_sites(view: SparseVar3, contig: str) -> set:
    """`(pos, ilen, allele)` of every site with a call or a missing call
    among `view`'s haps (the sites `drop_empty_sites` keeps)."""
    recorded = view.missingness == "recorded"
    got = view.with_fields([]).decode(
        contig, [(0, 10_000)], missing=recorded, regions_overlap="variant"
    )
    parts = got if recorded else (got,)
    return {x for part in parts for cell in _cells(part, []) for x in cell}


def _listed_sites(view: SparseVar3, contig: str) -> set:
    """`(pos, ilen, allele)` of every site some callset of `view` lists."""
    if view.missingness != "recorded":
        return _live_sites(view, contig)
    df = view.call_rate(contig, [(0, 10_000)], regions_overlap="pos")
    return {(r["pos"], r["ilen"], r["allele"]) for r in df.iter_rows(named=True)}


def _assert_dropped_equal(
    keep: SparseVar3,
    drop: SparseVar3,
    regions: dict[str, list[tuple[int, int]]],
    overlap: str,
    fields: list[str],
) -> int:
    """`drop` is `keep` with its sites hom-ref for every kept hap removed:
    every genotype query is unchanged, call_rate loses those sites. Returns
    the number of sites dropped."""
    assert drop.available_samples == keep.available_samples
    assert drop.contigs == keep.contigs
    n_dropped = 0
    for contig, regs in regions.items():
        live = _live_sites(keep, contig)
        if keep.missingness == "recorded":
            # Sites some callset does not list stay (unknown for its haps).
            n_haps = len(keep.available_samples) * keep.ploidy
            df = keep.call_rate(contig, [(0, 10_000)], regions_overlap="pos")
            live |= {
                (r["pos"], r["ilen"], r["allele"])
                for r in df.iter_rows(named=True)
                if r["n_listed"] < n_haps
            }
        assert _listed_sites(drop, contig) == live
        n_dropped += len(_listed_sites(keep, contig) - live)
        queries = [regs] + [[(s, s + (e - s) // 2)] for s, e in regs if e - s > 1]
        for q in queries:
            kc, km = _decode(keep, contig, q, overlap, fields=fields)
            dc, dm = _decode(drop, contig, q, overlap, fields=fields)
            assert dc == kc
            assert dm == km
            assert np.array_equal(
                np.asarray(drop.region_counts(contig, q, regions_overlap=overlap)),
                np.asarray(keep.region_counts(contig, q, regions_overlap=overlap)),
            )
        if keep.missingness == "recorded":
            kr = _sites(keep.call_rate(contig, regs, regions_overlap=overlap))
            dr = _sites(drop.call_rate(contig, regs, regions_overlap=overlap))
            assert dr == {k: v for k, v in kr.items() if k[1:] in live}
        # dense_slab is unchanged at every listed position: dropped sites
        # had no call and no missing call (and every callset listed them).
        pos = np.array(sorted({p for p, _, _ in _listed_sites(keep, contig)}))
        if len(pos) and keep.missingness == "recorded":
            assert np.array_equal(
                drop.dense_slab(contig, pos), keep.dense_slab(contig, pos)
            )
        meta = json.loads((keep.path / "meta.json").read_text())
        if meta["ilen_prefix"]:
            tiles = list(range(16))
            assert np.array_equal(
                drop.ilen_prefix(contig, tiles), keep.ilen_prefix(contig, tiles)
            )
    return n_dropped


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory, vcfs) -> SparseVar3:
    """Two callsets over the same sites: the joint VCF's first four samples,
    then its other three appended."""
    tmp = tmp_path_factory.mktemp("svar3_ops_shared")
    sv = _write3(tmp / "sh.svar3", vcfs["joint"], samples=SAMPLES[:4], ilen_prefix=True)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(
            vcfs["joint"],
            samples=SAMPLES[4:],
            info_fields=["AC", "AF"],
            format_fields=["DP", "GQ"],
        )
    return SparseVar3(sv.path, fields=FIELDS)


def _view_pair(src, tmp_path, regions, samples, overlap="pos", fields=(), **kw):
    for name, d in (("keep", False), ("drop", True)):
        src.write_view(
            _bed(regions),
            samples,
            tmp_path / f"{name}.svar3",
            fields=list(fields),
            regions_overlap=overlap,
            drop_empty_sites=d,
            **kw,
        )
    return (
        SparseVar3(tmp_path / "keep.svar3", fields=list(fields)),
        SparseVar3(tmp_path / "drop.svar3", fields=list(fields)),
    )


@pytest.mark.parametrize("overlap", ["pos", "variant"])
@pytest.mark.parametrize("samples", [["s6"], ["s5", "s1", "s3"]])
def test_view_drop_empty_single(tmp_path, single, overlap, samples):
    keep, drop = _view_pair(single, tmp_path, REGIONS, samples, overlap, FIELDS)
    assert _assert_dropped_equal(keep, drop, REGIONS, overlap, FIELDS) > 0
    # The keep view is the source restricted (tested above), so call_rate at
    # the drop view's sites is the source's for the kept samples.
    for contig, regs in REGIONS.items():
        src = _sites(single.call_rate(contig, regs, regions_overlap=overlap))
        got = _sites(drop.call_rate(contig, regs, regions_overlap=overlap))
        assert set(got) <= set(src)
        for k, (nl, _) in got.items():
            assert src[k][0] == len(SAMPLES) * 2
            assert nl == len(samples) * 2


@pytest.mark.parametrize("samples", [["s6", "s1", "s4"], ["s3"], ["s0", "s5"]])
def test_view_drop_empty_multi_callset(tmp_path, shared, samples):
    keep, drop = _view_pair(shared, tmp_path, REGIONS, samples, "pos", FIELDS)
    assert _assert_dropped_equal(keep, drop, REGIONS, "pos", FIELDS) > 0


@pytest.mark.parametrize("samples", [["t2", "s1", "t0"], ["s0", "t1"]])
def test_view_drop_empty_keeps_partly_listed(tmp_path, appended, samples):
    """A site one view callset does not list is unknown for its haps, so it
    is never dropped (that would read it as reference); the oracle checks
    dense_slab is unchanged."""
    keep, drop = _view_pair(appended, tmp_path, REGIONS, samples, "pos", FIELDS)
    _assert_dropped_equal(keep, drop, REGIONS, "pos", FIELDS)


def test_view_drop_empty_keeps_site_in_both_callsets(tmp_path, shared):
    """A site carried only by callset 2's kept samples stays listed in
    callset 1 too (hom-ref there, not unknown)."""
    samples = ["s0", "s4", "s5", "s6"]
    n_s = len(samples)
    keep, drop = _view_pair(shared, tmp_path, REGIONS, samples, "pos")
    found = 0
    for contig, regs in REGIONS.items():
        calls, _ = keep.decode(contig, regs, missing=True, regions_overlap="pos")
        cells = _cells(calls, [])
        # Cells: (region, sample, ploid), ploidy 2; sample 0 is s0.
        in_s0 = {x for i, c in enumerate(cells) if (i // 2) % n_s == 0 for x in c}
        in_t = {x for i, c in enumerate(cells) if (i // 2) % n_s != 0 for x in c}
        kr = keep.call_rate(contig, regs, regions_overlap="pos")
        both = {
            (r["pos"], r["ilen"], r["allele"])
            for r in kr.iter_rows(named=True)
            if r["n_listed"] == 2 * n_s
        }
        dr = drop.call_rate(contig, regs, regions_overlap="pos")
        n_listed = {
            (r["pos"], r["ilen"], r["allele"]): r["n_listed"]
            for r in dr.iter_rows(named=True)
        }
        for site in (in_t - in_s0) & both:
            assert n_listed[site] == 2 * n_s
            found += 1
    assert found > 0


def test_view_drop_empty_missing_only_and_filter(tmp_path):
    """Missing-only sites are kept, including sites whose calls call_filter
    made missing; only sites hom-ref for every kept hap are dropped."""
    bld = (
        VcfBuilder(samples=["a", "b", "c"], contigs=[("chr1", None)])
        .fmt("GT")
        .fmt("DP", Number.ONE, Type.INTEGER)
    )
    rows = {
        10: (["0|1", "0|0", "1|1"], [30, 30, 30]),  # carried by a
        20: (["./.", "0|0", "1|1"], [30, 30, 30]),  # missing-only for a, b
        30: (["0|0", "0|0", "0|1"], [30, 30, 30]),  # zero-call for a, b
        40: (["0|1", "1|0", "0|0"], [5, 5, 30]),  # both filtered to missing
        50: (["0|1", "0|0", "0|0"], [5, 30, 30]),  # a filtered, b hom-ref
        60: (["1|1", "0|0", "0|0"], [50, 5, 30]),  # a passes
    }
    for pos, (gt, dp) in rows.items():
        bld.record("chr1", pos, ref="A", alt=[Seq("C")], gt=gt, DP=dp)
    vcf = bld.write(tmp_path / "m.vcf.gz", bgzip=True, index=True)
    SparseVar3.from_vcf(
        tmp_path / "m.svar3",
        vcf,
        tile_size=TILE,
        block_size=BLOCK,
        format_fields=["DP"],
    )
    src = SparseVar3(tmp_path / "m.svar3")
    regions = {"chr1": [(0, 100)]}
    cf = CallFilter("DP", ">=", 10)
    keep, drop = _view_pair(src, tmp_path, regions, ["a", "b"], call_filter=cf)
    assert _assert_dropped_equal(keep, drop, regions, "pos", []) == 1
    assert sorted(p for p, _, _ in _listed_sites(drop, "chr1")) == [9, 19, 39, 49, 59]
    # The keep view lists all six; filtered calls are missing there.
    kr = keep.call_rate("chr1", [(0, 100)], regions_overlap="pos")
    assert kr["pos"].to_list() == [9, 19, 29, 39, 49, 59]
    assert kr["n_missing"].to_list() == [0, 2, 0, 2, 1, 0]
    dr = drop.call_rate("chr1", [(0, 100)], regions_overlap="pos")
    assert dr["n_missing"].to_list() == [0, 2, 2, 1, 0]
    # dense_slab equals the source's for a, b: MISSING kept, 29 reads REF.
    pos = np.array([9, 19, 29, 39, 49, 59])
    got = drop.dense_slab("chr1", pos)
    assert np.array_equal(got, keep.dense_slab("chr1", pos))
    assert (got[2] == SparseVar3.SLAB_REF).all()
    assert (got[1] == SparseVar3.SLAB_MISSING).sum() == 2


@pytest.mark.parametrize("samples", [["s4", "s2"], ["s6"]])
def test_view_drop_empty_unknown(tmp_path, unknown, samples):
    fields = list(unknown.available_fields)
    keep, drop = _view_pair(unknown, tmp_path, REGIONS, samples, "pos", fields)
    _assert_dropped_equal(keep, drop, REGIONS, "pos", fields)
    # Unknown missingness has no call_rate to list sites; the dropped
    # sites' rows are gone from the store.
    assert _dir_bytes(drop.path / "chr1") < _dir_bytes(keep.path / "chr1")


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def test_view_drop_empty_unknown_call_filter(tmp_path, unknown):
    """On an unknown store a filtered call is dropped, so it can empty a
    site, which is then dropped."""
    fields = list(unknown.available_fields)
    samples = ["s4", "s2", "s0"]
    plain = tmp_path / "plain"
    plain.mkdir()
    _, d0 = _view_pair(unknown, plain, REGIONS, samples, "pos", fields)
    cf = CallFilter("GQ", ">=", 99.0)
    keep, drop = _view_pair(
        unknown, tmp_path, REGIONS, samples, "pos", fields, call_filter=cf
    )
    _assert_dropped_equal(keep, drop, REGIONS, "pos", fields)
    assert _dir_bytes(drop.path / "chr1") < _dir_bytes(keep.path / "chr1")
    for contig in REGIONS:
        assert _live_sites(drop, contig) < _live_sites(d0, contig)


@pytest.mark.parametrize("keep_missing", [True, False])
def test_view_drop_empty_call_filter(tmp_path, shared, keep_missing):
    cf = CallFilter("GQ", ">=", 40.0, samples=["s1", "s4"], keep_missing=keep_missing)
    samples = ["s1", "s4", "s6"]
    keep, drop = _view_pair(
        shared, tmp_path, REGIONS, samples, "variant", ["GQ", "AF"], call_filter=cf
    )
    assert _assert_dropped_equal(keep, drop, REGIONS, "variant", ["GQ", "AF"]) > 0
