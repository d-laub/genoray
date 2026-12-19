"""SVAR3 cold tier: `compress` / `decompress`, `storage`, `chunk_cache`, CLI.

A cold store must read exactly like the hot store it came from, so every test
compares query results against the hot source.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar3, SparseVar3AppendWarning
from vcfixture import Number, Seq, Type, VcfBuilder

TILE = 200
BLOCK = 16
N = 24
SAMPLES = [f"s{i}" for i in range(N)]
CONTIGS = ["chr1", "chr2"]
SLAB_POS = np.arange(0, 1300, 3, dtype=np.uint32)
HOT_FILES = ["chunks.bin", "chunk_offset.bin", "chunk_len.bin", "chunk_crc32.bin"]


def _cohort(path: Path, samples: list[str], seed: int, dp: bool) -> Path:
    """Phased cohort whose haplotypes are drawn from a few founders."""
    rng = random.Random(seed)
    bld = VcfBuilder(samples=samples, contigs=[(c, None) for c in CONTIGS]).fmt("GT")
    if dp:
        bld = bld.fmt("DP", Number.ONE, Type.INTEGER)
    n_founders = 4
    for contig in CONTIGS:
        for pos in sorted(rng.sample(range(2, 1200), 90)):
            k = rng.random()
            if k < 0.7:
                ref, alt = "A", rng.choice("CGT")
            elif k < 0.85:
                ref, alt = "C", "C" + rng.choice(["T", "TT", "GATTACAGATTACAGATTACA"])
            else:
                ref, alt = "G" + "A" * rng.choice([1, 2, 5, 40]), "G"
            founder = [rng.random() < 0.4 for _ in range(n_founders)]
            gts = []
            for s in range(len(samples)):
                haps = [founder[(s + p) % n_founders] for p in range(2)]
                if rng.random() < 0.02:
                    gts.append("./.")
                else:
                    gts.append(f"{int(haps[0])}|{int(haps[1])}")
            kw = {"DP": [rng.choice([5, 12, 30]) for _ in samples]} if dp else {}
            bld.record(contig, pos, ref=ref, alt=[Seq(alt)], gt=gts, **kw)
    return bld.write(path, bgzip=True, index=True)


def _write(out: Path, vcf: Path, **kw) -> SparseVar3:
    SparseVar3.from_vcf(
        out,
        vcf,
        tile_size=TILE,
        block_size=BLOCK,
        ilen_prefix=True,
        **kw,
    )
    return SparseVar3(out, fields=["DP"] if kw.get("format_fields") else None)


@pytest.fixture(scope="module")
def vcfs(tmp_path_factory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("svar3_cold_vcf")
    return {
        "dp": _cohort(tmp / "dp.vcf.gz", SAMPLES, 1, dp=True),
        "gt": _cohort(tmp / "gt.vcf.gz", SAMPLES, 1, dp=False),
        "extra": _cohort(tmp / "extra.vcf.gz", ["t0", "t1", "t2", "t3"], 7, dp=False),
    }


@pytest.fixture(scope="module", params=["dp", "gt"])
def hot(request, vcfs, tmp_path_factory) -> SparseVar3:
    out = tmp_path_factory.mktemp(f"svar3_cold_{request.param}") / "h.svar3"
    kw = {"format_fields": ["DP"]} if request.param == "dp" else {}
    return _write(out, vcfs[request.param], **kw)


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
            + tuple(float(c[j]) for c in cols)
            for j in range(int(off[i]), int(off[i + 1]))
        )
        for i in range(len(off) - 1)
    ]


def _snapshot(sv: SparseVar3, fields: list[str]) -> dict:
    """Every read path, on every contig."""
    if [f.key for f in sv._fields] != fields:
        sv = sv.with_fields(fields)
    reg = [(0, 400), (390, 1300)]
    snap: dict = {}
    for c in sv.contigs:
        calls, miss = sv.decode(c, reg, missing=True)
        snap[c, "decode"] = (_cells(calls, fields), _cells(miss, []))
        snap[c, "counts"] = sv.region_counts(c, reg)
        snap[c, "ilen"] = sv.region_ilen(c, reg)
        snap[c, "call_rate"] = sv.call_rate(c, reg).to_dicts()
        snap[c, "prefix"] = sv.ilen_prefix(c, [0, 1, 2, 3, 5, 9])
        snap[c, "slab"] = sv.dense_slab(c, SLAB_POS)
        snap[c, "slab_hap"] = sv.dense_slab(c, SLAB_POS, layout="hap")
    return snap


def _assert_same(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], np.ndarray):
            assert np.array_equal(a[k], b[k]), k
        else:
            assert a[k] == b[k], k


def _fields(sv: SparseVar3) -> list[str]:
    return list(sv.available_fields)


def _codecs(store: Path) -> set[int]:
    out: set[int] = set()
    for p in store.glob("*/chunk_codec.bin"):
        out |= set(np.fromfile(p, dtype=np.uint8).tolist())
    return out


def _digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("codecs", [("Z",), ("H",), ("Z", "H")])
def test_compress_reads_identical(hot, tmp_path, codecs):
    out = hot.compress(tmp_path / "c.svar3", codecs=codecs, threads=2)
    cold = SparseVar3(out)
    assert hot.storage == "hot"
    assert cold.storage == "cold"
    feats = cold._meta["features"]
    assert "cold_chunks" in feats["required"]
    assert "cold_chunks" not in hot._meta["features"]["required"]
    # Every site list is compressed, none left beside its `.zst`.
    assert not list(out.rglob("sites.bin"))
    assert list(out.rglob("sites.bin.zst"))
    # The codec ids written are only the ones asked for.
    allowed = {0} | {{"Z": 1, "H": 2}[c] for c in codecs}
    assert _codecs(out) <= allowed
    assert _codecs(out) - {0}, "nothing compressed"
    fields = _fields(hot)
    _assert_same(_snapshot(hot, fields), _snapshot(cold, fields))
    # Cold and tiny cache: the same reads.
    _assert_same(
        _snapshot(hot, fields), _snapshot(SparseVar3(out, chunk_cache=0), fields)
    )
    assert cold.verify() == hot.verify()


def test_hap_codec_wins_on_shared_haplotypes(hot, tmp_path):
    out = hot.compress(tmp_path / "c.svar3", codecs=("H",))
    assert 2 in _codecs(out)


def test_compress_smaller(hot, tmp_path):
    out = hot.compress(tmp_path / "c.svar3")
    size = lambda d: sum(p.stat().st_size for p in d.rglob("*") if p.is_file())  # noqa: E731
    assert size(out) < size(hot.path)


def test_decompress_restores_bytes(hot, tmp_path):
    cold = SparseVar3(hot.compress(tmp_path / "c.svar3"))
    back = cold.decompress(tmp_path / "b.svar3")
    assert "cold_chunks" not in SparseVar3(back)._meta["features"]["required"]
    assert SparseVar3(back).storage == "hot"
    for c in hot.contigs:
        for name in HOT_FILES:
            assert _digest(hot.path / c / name) == _digest(back / c / name), (c, name)
        assert not (back / c / "chunk_codec.bin").exists()
        for p in (hot.path / c).rglob("sites.bin"):
            assert _digest(p) == _digest(back / p.relative_to(hot.path))
    assert not list(back.rglob("sites.bin.zst"))
    _assert_same(
        _snapshot(hot, _fields(hot)), _snapshot(SparseVar3(back), _fields(hot))
    )


def test_compress_deterministic(hot, tmp_path):
    a = hot.compress(tmp_path / "a.svar3", threads=1)
    b = hot.compress(tmp_path / "b.svar3", threads=4)
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    for f in files:
        assert _digest(a / f) == _digest(b / f), f


def test_compress_args(hot, tmp_path):
    with pytest.raises(ValueError, match="codecs"):
        hot.compress(tmp_path / "x.svar3", codecs=("Q",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="codecs"):
        hot.compress(tmp_path / "x.svar3", codecs=())
    for bad in (0, 23):
        with pytest.raises(ValueError, match="level"):
            hot.compress(tmp_path / "x.svar3", level=bad)
    with pytest.raises(ValueError, match="in place"):
        hot.compress(hot.path)
    out = hot.compress(tmp_path / "c.svar3")
    with pytest.raises(FileExistsError):
        hot.compress(out)
    hot.compress(out, overwrite=True)
    # A failed rewrite leaves nothing behind.
    assert not (tmp_path / "x.svar3").exists()


def test_append_then_recompress(vcfs, tmp_path):
    base = _write(tmp_path / "h.svar3", vcfs["gt"])
    cold = SparseVar3(base.compress(tmp_path / "c.svar3"))
    first = {
        (c, n): (cold.path / c / n).read_bytes()
        for c in cold.contigs
        for n in ("chunks.bin", "chunk_codec.bin")
    }
    with pytest.warns(SparseVar3AppendWarning):
        cold.append(vcfs["extra"])
    assert cold.storage == "mixed"
    assert "cold_chunks" in cold._meta["features"]["required"]
    # Old callset's site lists stay `.zst`, never beside a `.bin`.
    assert list(cold.path.rglob("sites.bin.zst"))
    for z in cold.path.rglob("sites.bin.zst"):
        assert not z.with_name("sites.bin").exists()
    # The appended store reads and verifies like one appended while hot.
    assert cold.n_samples == N + 4
    cold.verify()
    ref = _write(tmp_path / "r.svar3", vcfs["gt"])
    with pytest.warns(SparseVar3AppendWarning):
        ref.append(vcfs["extra"])
    _assert_same(_snapshot(ref, []), _snapshot(cold, []))

    again = SparseVar3(cold.compress(tmp_path / "c2.svar3"))
    assert again.storage == "cold"
    _assert_same(_snapshot(ref, []), _snapshot(again, []))
    # Chunks that were already cold are copied as stored: the first callset's
    # chunks come first in `chunks.bin` and its rows lead `chunk_codec.bin`.
    for (c, n), want in first.items():
        assert (again.path / c / n).read_bytes()[: len(want)] == want, (c, n)

    # A further append to a cold-plus-hot store, then decompress.
    with pytest.warns(SparseVar3AppendWarning):
        again.append(_cohort(tmp_path / "e2.vcf.gz", ["u0", "u1"], 11, dp=False))
    assert again.storage == "mixed"
    again.verify()
    back = SparseVar3(again.decompress(tmp_path / "d.svar3"))
    assert back.storage == "hot"
    assert not list(back.path.rglob("sites.bin.zst"))
    assert "cold_chunks" not in back._meta["features"]["required"]
    _assert_same(_snapshot(again, []), _snapshot(back, []))


def test_append_extends_chunk_codec(vcfs, tmp_path):
    base = _write(tmp_path / "h.svar3", vcfs["gt"])
    cold = SparseVar3(base.compress(tmp_path / "c.svar3"))
    old_rows = {
        c: (cold.path / c / "chunk_offset.bin").stat().st_size // 8
        for c in cold.contigs
    }
    with pytest.warns(SparseVar3AppendWarning):
        cold.append(vcfs["extra"])
    for c in cold.contigs:
        rows = (cold.path / c / "chunk_offset.bin").stat().st_size // 8
        assert rows > old_rows[c]
        codec = np.fromfile(cold.path / c / "chunk_codec.bin", dtype=np.uint8)
        assert len(codec) == rows
        assert not codec[old_rows[c] :].any(), "appended rows are hot"


def test_cold_store_ops(vcfs, tmp_path):
    h1 = _write(tmp_path / "h1.svar3", vcfs["gt"])
    cold = SparseVar3(h1.compress(tmp_path / "c.svar3"))
    parts = cold.split_by_contig(tmp_path / "parts")
    for p in parts:
        assert "cold_chunks" in SparseVar3(p)._meta["features"]["required"]
        assert list(p.rglob("chunk_codec.bin"))
    hot_parts = h1.split_by_contig(tmp_path / "hparts")
    # concat(cold, hot) over disjoint contigs.
    SparseVar3.concat(tmp_path / "mix.svar3", [parts[0], hot_parts[1]])
    mix = SparseVar3(tmp_path / "mix.svar3")
    assert "cold_chunks" in mix._meta["features"]["required"]
    assert mix.storage == "mixed"
    _assert_same(_snapshot(h1, []), _snapshot(mix, []))
    # An all-hot concat does not declare it.
    SparseVar3.concat(tmp_path / "hh.svar3", hot_parts)
    assert (
        "cold_chunks"
        not in SparseVar3(tmp_path / "hh.svar3")._meta["features"]["required"]
    )
    SparseVar3.concat(tmp_path / "cc.svar3", parts)
    cc = SparseVar3(tmp_path / "cc.svar3")
    assert cc.storage == "cold"
    _assert_same(_snapshot(h1, []), _snapshot(cc, []))
    # write_view of a cold store is hot and reads the same.
    cold.write_view(
        [("chr1", 0, 1300), ("chr2", 0, 1300)], SAMPLES, tmp_path / "v.svar3"
    )
    v = SparseVar3(tmp_path / "v.svar3")
    assert v.storage == "hot"
    assert "cold_chunks" not in v._meta["features"]["required"]
    assert not list(v.path.rglob("chunk_codec.bin"))
    _assert_same(_snapshot(h1, []), _snapshot(v, []))


def test_chunk_cache_arg(hot, tmp_path):
    out = hot.compress(tmp_path / "c.svar3")
    fields = _fields(hot)
    want = _snapshot(hot, fields)
    for cache in ("1KiB", 0, 1, "64MiB"):
        _assert_same(want, _snapshot(SparseVar3(out, chunk_cache=cache), fields))
    with pytest.raises(ValueError):
        SparseVar3(out, chunk_cache="lots")
    with pytest.raises(ValueError):
        SparseVar3(out, chunk_cache=-1)
    # Carried through with_fields.
    assert SparseVar3(out, chunk_cache="1KiB").with_fields([])._chunk_cache == 1024


def _run(argv):
    return subprocess.run(
        [sys.executable, "-m", "genoray._cli", *map(str, argv)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_compress_cli(hot, tmp_path):
    cold_p, back_p = tmp_path / "cold.svar3", tmp_path / "back.svar3"
    r = _run(["compress", "svar3", hot.path, cold_p, "--codec", "Z", "--threads", "2"])
    assert r.returncode == 0, r.stderr
    assert SparseVar3(cold_p).storage == "cold"
    assert _codecs(cold_p) <= {0, 1}
    r = _run(["decompress", "svar3", cold_p, back_p])
    assert r.returncode == 0, r.stderr
    assert SparseVar3(back_p).storage == "hot"
    _assert_same(
        _snapshot(hot, _fields(hot)), _snapshot(SparseVar3(back_p), _fields(hot))
    )
    r = _run(["compress", "svar3", hot.path, cold_p])
    assert r.returncode != 0
    assert _run(["compress", "svar3", hot.path, cold_p, "--overwrite"]).returncode == 0


def _required(p: Path) -> list[str]:
    return SparseVar3(p)._meta["features"]["required"]


@pytest.mark.parametrize("how", ["split", "subset"])
def test_features_follow_kept_contigs(vcfs, tmp_path, how):
    """concat(cold chr1, hot chr2): a chr2-only result declares no cold_chunks."""
    h1 = _write(tmp_path / "h1.svar3", vcfs["gt"])
    cold = SparseVar3(h1.compress(tmp_path / "c.svar3"))
    cp = cold.split_by_contig(tmp_path / "cparts")
    hp = h1.split_by_contig(tmp_path / "hparts")
    SparseVar3.concat(tmp_path / "mix.svar3", [cp[0], hp[1]])
    mix = SparseVar3(tmp_path / "mix.svar3")
    assert mix.storage == "mixed"
    if how == "split":
        by_contig = {
            p.name.split(".")[0]: p for p in mix.split_by_contig(tmp_path / "s")
        }
        chr1, chr2 = by_contig["chr1"], by_contig["chr2"]
    else:
        chr1, chr2 = tmp_path / "o1.svar3", tmp_path / "o2.svar3"
        mix.subset_contigs(chr1, ["chr1"])
        mix.subset_contigs(chr2, ["chr2"])
    assert "cold_chunks" in _required(chr1)
    assert SparseVar3(chr1).storage == "cold"
    assert "cold_chunks" not in _required(chr2)
    assert SparseVar3(chr2).storage == "hot"


def _flip_last_byte(chunks: Path) -> None:
    raw = bytearray(chunks.read_bytes())
    raw[-1] ^= 0xFF
    chunks.write_bytes(raw)


def test_compress_checks_source_crc(vcfs, tmp_path):
    h1 = _write(tmp_path / "h1.svar3", vcfs["gt"])
    bad = tmp_path / "bad.svar3"
    shutil.copytree(h1.path, bad)
    _flip_last_byte(bad / "chr2" / "chunks.bin")
    with pytest.raises(Exception, match=r"chr2.*row \d+|row \d+.*chr2"):
        SparseVar3(bad).compress(tmp_path / "out.svar3")
    assert not (tmp_path / "out.svar3").exists()


def test_decompress_checks_decoded_crc(vcfs, tmp_path):
    h1 = _write(tmp_path / "h1.svar3", vcfs["gt"])
    cold = h1.compress(tmp_path / "c.svar3", codecs=("Z",))
    # The stored CRC no longer matches the decoded bytes.
    crc = cold / "chr1" / "chunk_crc32.bin"
    raw = bytearray(crc.read_bytes())
    raw[0] ^= 0xFF
    crc.write_bytes(raw)
    with pytest.raises(Exception, match=r"chr1.*row \d+"):
        SparseVar3(cold).decompress(tmp_path / "d.svar3")
    assert not (tmp_path / "d.svar3").exists()


def test_chunk_cache_budget_is_store_wide(hot, tmp_path):
    """A genome-wide read keeps decoded bytes (chunks + plain site rows) within
    one budget shared by all contigs, and still reads exactly like hot."""
    out = hot.compress(tmp_path / "c.svar3")
    fields = _fields(hot)
    want = _snapshot(hot, fields)
    big = SparseVar3(out, chunk_cache="512MiB").with_fields(fields)
    _snapshot(big, fields)
    full = big._cache._resident_bytes()
    assert full > 0
    budget = full // 3
    assert budget > 0
    small = SparseVar3(out, chunk_cache=budget).with_fields(fields)
    _assert_same(want, _snapshot(small, fields))
    assert 0 < small._cache._resident_bytes() <= budget
    # Every contig reader shares the one cache.
    assert len(small.contigs) > 1
    assert len(small._readers) == len(small.contigs)
    # with_fields builds its own cache of the same budget.
    assert small.with_fields([])._cache is not small._cache
    assert SparseVar3(out, chunk_cache=0)._cache._resident_bytes() == 0


def test_plain_rows_are_evicted_not_first_come(hot, tmp_path):
    """Plain site rows are LRU entries: once earlier contigs' rows are
    evicted, the last contig still gets its own."""
    out = hot.compress(tmp_path / "c.svar3", codecs=("H",))
    fields = _fields(hot)
    probe = SparseVar3(out, chunk_cache="512MiB").with_fields(fields)
    _snapshot(probe, fields)
    owners, total, _ = probe._cache._plain_stats()
    assert len(owners) > 1 and total > 0, "no H chunk needed plain rows"
    per_contig = total // len(owners)
    # Plain share (half the budget) has room for one contig's lists but not
    # all of them.
    small = SparseVar3(out, chunk_cache=3 * per_contig).with_fields(fields)
    contigs = small.contigs
    for c in contigs:
        small.decode(c, [(0, 1300)])
    owners, plain, _ = small._cache._plain_stats()
    last_owner = len(contigs) - 1
    assert last_owner in owners
    assert plain < total, "earlier contigs' rows were evicted"
    assert plain <= 3 * per_contig // 2, "plain rows stay within half the budget"
    assert small._cache._resident_bytes() <= 3 * per_contig
    _assert_same(_snapshot(hot, fields), _snapshot(small, fields))


def test_plain_windows_build_for_lists_over_the_plain_share(hot, tmp_path):
    """A site list larger than the whole plain share still gets plain rows,
    tile window by tile window, within the budget; reads match hot."""
    out = hot.compress(tmp_path / "c.svar3", codecs=("H",))
    fields = _fields(hot)
    probe = SparseVar3(out, chunk_cache="512MiB").with_fields(fields)
    want = _snapshot(hot, fields)
    _assert_same(want, _snapshot(probe, fields))
    owners, total, builds = probe._cache._plain_stats()
    per_contig = total // len(owners)
    # The plain share (half the budget) is below one contig's list, but holds
    # a window or several.
    budget = per_contig
    small = SparseVar3(out, chunk_cache=budget).with_fields(fields)
    _assert_same(want, _snapshot(small, fields))
    _, plain, built = small._cache._plain_stats()
    assert built > 0 and 0 < plain <= budget // 2, (built, plain, budget)
    assert small._cache._resident_bytes() <= budget


def _two_callset_cold(vcfs, tmp_path) -> tuple[SparseVar3, Path]:
    hot = _write(tmp_path / "h.svar3", vcfs["gt"])
    with pytest.warns(SparseVar3AppendWarning):
        hot.append(vcfs["extra"])
    return hot, hot.compress(tmp_path / "c.svar3", codecs=("H",))


def _plain_total(out: Path) -> tuple[int, int]:
    """(bytes, builds) of every plain-row window of the store (one per tile,
    callset and class; empty windows are never built)."""
    probe = SparseVar3(out, chunk_cache="512MiB")
    for c in probe.contigs:
        probe.decode(c, [(0, 1300)])
    _, total, n_lists = probe._cache._plain_stats()
    assert n_lists >= 2 * len(probe.contigs), "every window was built once"
    return total, n_lists


def test_interleaved_callsets_rebuild_by_demand(vcfs, tmp_path):
    """Two callsets whose site lists do not fit in the plain share together:
    reads alternating between them rebuild an evicted list only after
    compact reads worth REBUILD_DEMAND times its size, and read like hot."""
    from genoray import _core

    hot, out = _two_callset_cold(vcfs, tmp_path)
    total, n_lists = _plain_total(out)
    # Plain share = half the budget: about one contig's lists, not two.
    budget = total // 2
    small = SparseVar3(out, chunk_cache=budget)
    reg = [(0, 400), (390, 1300)]
    for _ in range(5):
        for c in small.contigs:
            for samples in (["s0", "s1"], ["t0", "t1"], None):
                got, _ = small.decode(c, reg, samples=samples, missing=True)
                want, _ = hot.decode(c, reg, samples=samples, missing=True)
                assert _cells(got, []) == _cells(want, [])
    _, plain, builds = small._cache._plain_stats()
    assert plain <= budget // 2
    rebuilt, demand = small._cache._rebuild_stats()
    assert builds > n_lists and rebuilt > 0, "evicted lists in use come back"
    assert _core.SVAR3_REBUILD_DEMAND * rebuilt <= demand


def test_plain_share_is_not_pinned_across_passes(vcfs, tmp_path):
    """After every list has been built, later genome-wide passes still
    rebuild the lists they use (on demand) instead of reading compact for
    the object's life."""
    from genoray import _core

    _, out = _two_callset_cold(vcfs, tmp_path)
    total, n_lists = _plain_total(out)
    sv = SparseVar3(out, chunk_cache=total // 2)
    per_pass = []
    for _ in range(3):
        for c in sv.contigs:
            sv.decode(c, [(0, 400), (390, 1300)])
        per_pass.append(sv._cache._plain_stats()[2])
    assert per_pass[0] >= n_lists // 2
    assert per_pass[1] > per_pass[0] and per_pass[2] > per_pass[1], per_pass
    owners, _, _ = sv._cache._plain_stats()
    assert owners == [len(sv.contigs) - 1], "the last contig holds the share"
    rebuilt, demand = sv._cache._rebuild_stats()
    assert _core.SVAR3_REBUILD_DEMAND * rebuilt <= demand


def test_rewrite_refuses_output_containing_source(hot, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    src = SparseVar3(shutil.copytree(hot.path, work / "s.svar3"))
    for out in (work, work / "s.svar3" / "inner"):
        with pytest.raises(ValueError, match="contain"):
            src.compress(out, overwrite=True)
        with pytest.raises(ValueError, match="contain"):
            src.decompress(out, overwrite=True)
        # The Rust rewrite refuses too, for callers that skip the Python check.
        from genoray import _core

        with pytest.raises(ValueError, match="contain"):
            _core.svar3_compress(str(src.path), str(out), ["Z"], 3, None, True)
        with pytest.raises(ValueError, match="contain"):
            _core.svar3_decompress(str(src.path), str(out), None, True)
    assert (work / "s.svar3" / "meta.json").is_file()
    assert src.verify() == hot.verify()


def test_storage_ignores_lists_too_big_to_compress(hot, tmp_path):
    cold = SparseVar3(hot.compress(tmp_path / "c.svar3"))
    assert cold.storage == "cold"
    zst = next(cold.path.rglob("sites.bin.zst"))
    big = zst.with_name("sites.bin")
    with big.open("wb") as f:  # sparse: `compress` leaves lists >= 256 MiB hot
        f.truncate(256 << 20)
    zst.unlink()
    assert cold.storage == "cold"
    big.unlink()


def test_rewrite_locks_source_and_cleans_up(hot, tmp_path):
    import fcntl

    out = tmp_path / "out.svar3"
    with (hot.path / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(OSError, match="another process"):
            hot.compress(out)
        with pytest.raises(OSError, match="another process"):
            hot.decompress(out)
    assert not out.exists()
    # An output that already exists is left alone on a refused overwrite.
    keep = tmp_path / "keep"
    keep.mkdir()
    (keep / "x").write_text("x")
    with pytest.raises(FileExistsError):
        hot.compress(keep)
    assert (keep / "x").read_text() == "x"


def test_compress_checks_crc_of_cold_chunks(vcfs, tmp_path):
    h1 = _write(tmp_path / "h1.svar3", vcfs["gt"])
    cold = SparseVar3(h1.compress(tmp_path / "c.svar3", codecs=("Z",)))
    _flip_last_byte(cold.path / "chr2" / "chunks.bin")
    with pytest.raises(Exception, match=r"chr2.*row \d+|row \d+.*chr2"):
        cold.compress(tmp_path / "again.svar3")
    assert not (tmp_path / "again.svar3").exists()


def _sparse_vcf(path: Path, n_sites: int, step: int, only: list[str]) -> Path:
    rng = random.Random(3)
    bld = VcfBuilder(samples=SAMPLES, contigs=[(c, None) for c in CONTIGS]).fmt("GT")
    for contig in only:
        for i in range(n_sites):
            gts = [
                f"{int(rng.random() < 0.3)}|{int(rng.random() < 0.3)}" for _ in SAMPLES
            ]
            bld.record(contig, 2 + i * step, ref="A", alt=[Seq("C")], gt=gts)
    return bld.write(path, bgzip=True, index=True)


def _decode_all(sv: SparseVar3, end: int) -> dict:
    out: dict = {}
    for c in sv.contigs:
        out[c, "cells"] = _cells(sv.decode(c, [(0, end)]), [])
        out[c, "counts"] = sv.region_counts(c, [(0, end)])
    return out


def test_contig_without_sites_for_a_callset(vcfs, tmp_path):
    base = _write(tmp_path / "h.svar3", vcfs["gt"])
    with pytest.warns(SparseVar3AppendWarning):
        base.append(_extra_chr1_only(tmp_path))
    cold = SparseVar3(base.compress(tmp_path / "c.svar3"))
    assert cold.storage == "cold"
    _assert_same(_decode_all(cold, 1300), _decode_all(base, 1300))
    assert cold.verify() == base.verify()
    _assert_same(_snapshot(base, []), _snapshot(cold, []))
    back = SparseVar3(cold.decompress(tmp_path / "d.svar3"))
    _assert_same(_snapshot(base, []), _snapshot(back, []))


def _extra_chr1_only(tmp: Path) -> Path:
    rng = random.Random(5)
    names = ["t0", "t1"]
    bld = VcfBuilder(samples=names, contigs=[(c, None) for c in CONTIGS]).fmt("GT")
    for pos in sorted(rng.sample(range(2, 1200), 20)):
        bld.record(
            "chr1",
            pos,
            ref="A",
            alt=[Seq("G")],
            gt=[f"{rng.randint(0, 1)}|{rng.randint(0, 1)}" for _ in names],
        )
    return bld.write(tmp / "chr1only.vcf.gz", bgzip=True, index=True)


def test_many_chunk_rows_keep_order(tmp_path):
    vcf = _sparse_vcf(tmp_path / "m.vcf.gz", 300, 8, ["chr1", "chr2"])
    out = tmp_path / "m.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=8, block_size=BLOCK)
    hot = SparseVar3(out)
    rows = {
        c: (hot.path / c / "chunk_offset.bin").stat().st_size // 8 for c in hot.contigs
    }
    assert all(r > 512 for r in rows.values()), rows
    cold = SparseVar3(hot.compress(tmp_path / "c.svar3", threads=3))
    _assert_same(_decode_all(cold, 2500), _decode_all(hot, 2500))
    back = cold.decompress(tmp_path / "d.svar3", threads=2)
    for c in hot.contigs:
        for n in HOT_FILES:
            assert _digest(back / c / n) == _digest(hot.path / c / n), (c, n)


def test_cold_view_call_filter_with_fields(vcfs, tmp_path):
    from genoray import CallFilter

    hot = _write(tmp_path / "h.svar3", vcfs["dp"], format_fields=["DP"])
    cold = SparseVar3(hot.compress(tmp_path / "c.svar3"))
    regions = [("chr1", 0, 1300), ("chr2", 0, 1300)]
    cf = CallFilter("DP", ">", 10)
    hot.write_view(
        regions, SAMPLES, tmp_path / "vh.svar3", fields=["DP"], call_filter=cf
    )
    cold.write_view(
        regions, SAMPLES, tmp_path / "vc.svar3", fields=["DP"], call_filter=cf
    )
    vh, vc = SparseVar3(tmp_path / "vh.svar3"), SparseVar3(tmp_path / "vc.svar3")
    assert vc.storage == "hot"
    _assert_same(_snapshot(vh, ["DP"]), _snapshot(vc, ["DP"]))


def test_cold_fields_checksums_and_eviction(vcfs, tmp_path):
    hot = _write(tmp_path / "h.svar3", vcfs["dp"], format_fields=["DP"])
    cold = hot.compress(tmp_path / "c.svar3")
    want = _snapshot(hot, ["DP"])
    sv = SparseVar3(cold, fields=["DP"], verify_checksums=True, chunk_cache=1)
    for _ in range(2):
        _assert_same(want, _snapshot(sv, ["DP"]))
    assert sv._cache._resident_bytes() <= 1


def test_compress_hardlinked_subset_then_append(vcfs, tmp_path):
    hot = _write(tmp_path / "h.svar3", vcfs["gt"])
    cold = SparseVar3(hot.compress(tmp_path / "c.svar3"))
    cold.subset_contigs(tmp_path / "link.svar3", ["chr1"], mode="hardlink")
    link = SparseVar3(tmp_path / "link.svar3")
    assert link.storage == "cold"
    before = _snapshot(link, [])
    with pytest.raises(ValueError, match="hardlinked"):
        link.append(vcfs["extra"])
    # A recompressed copy owns its files, so it takes the append.
    again = SparseVar3(link.compress(tmp_path / "again.svar3"))
    _assert_same(before, _snapshot(again, []))
    with pytest.warns(SparseVar3AppendWarning):
        again.append(vcfs["extra"])
    assert again.storage == "mixed"
    again.verify()
    # The hardlinked store is untouched.
    _assert_same(before, _snapshot(SparseVar3(tmp_path / "link.svar3"), []))


def test_concurrent_rewrites_share_the_source_lock(hot, tmp_path):
    import fcntl

    with (hot.path / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)  # another reader
        out = hot.compress(tmp_path / "c.svar3")
        SparseVar3(out).decompress(tmp_path / "d.svar3")
        assert SparseVar3(out).storage == "cold"


def test_overwrite_keeps_old_output_when_source_is_locked(hot, tmp_path):
    import fcntl

    old = hot.compress(tmp_path / "old.svar3")
    keep = (old / "meta.json").read_bytes()
    with (hot.path / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(OSError, match="another process"):
            hot.compress(old, overwrite=True)
    assert (old / "meta.json").read_bytes() == keep
    assert SparseVar3(old).storage == "cold"


def test_batch_boundaries_keep_order(hot, tmp_path):
    from genoray import _core

    want = hot.compress(tmp_path / "ref.svar3", threads=1)
    # A tiny byte budget makes nearly every chunk its own batch.
    out = tmp_path / "tiny.svar3"
    _core.svar3_compress(str(hot.path), str(out), ["Z", "H"], 19, 3, False, 64)
    for c in hot.contigs:
        for n in ("chunks.bin", "chunk_offset.bin", "chunk_len.bin", "chunk_codec.bin"):
            assert _digest(out / c / n) == _digest(want / c / n), (c, n)
    back = tmp_path / "back.svar3"
    _core.svar3_decompress(str(out), str(back), 2, False, 1)
    for c in hot.contigs:
        for n in HOT_FILES:
            assert _digest(back / c / n) == _digest(hot.path / c / n), (c, n)


# --- malformed cold inputs are refused, not read -----------------------------


def _strip_cold_feature(store: Path) -> None:
    meta = json.loads((store / "meta.json").read_text())
    meta["features"]["required"].remove("cold_chunks")
    (store / "meta.json").write_text(json.dumps(meta))


def test_cold_files_without_the_feature_are_refused(hot, tmp_path):
    out = hot.compress(tmp_path / "c.svar3")
    _strip_cold_feature(out)
    with pytest.raises(OSError, match="cold_chunks"):
        SparseVar3(out)._reader(out_contig(out))


def out_contig(store: Path) -> str:
    return sorted(p.parent.name for p in store.glob("*/chunk_len.bin"))[0]


def test_corrupt_sites_zst_is_an_error(hot, tmp_path):
    out = hot.compress(tmp_path / "c.svar3")
    contig = out_contig(out)
    zst = next((out / contig).rglob("sites.bin.zst"))
    zst.write_bytes(b"not a zstd frame")
    with pytest.raises(OSError, match=r"sites\.bin\.zst"):
        SparseVar3(out)._reader(contig)


def test_missing_site_list_names_both_files(hot, tmp_path):
    out = hot.compress(tmp_path / "c.svar3")
    contig = out_contig(out)
    next((out / contig).rglob("sites.bin.zst")).unlink()
    with pytest.raises(OSError, match=r"sites\.bin\b.*sites\.bin\.zst"):
        SparseVar3(out)._reader(contig)


def test_sites_bin_beats_a_sibling_zst(hot, tmp_path):
    out = hot.compress(tmp_path / "c.svar3")
    fields = _fields(hot)
    want = _snapshot(hot, fields)
    for zst in out.rglob("sites.bin.zst"):
        # A stale sibling `sites.bin` (the valid list) wins over the `.zst`.
        zst.with_suffix("").write_bytes(_decode_zst(zst.read_bytes()))
        zst.write_bytes(b"ignored: sites.bin wins")
    _assert_same(want, _snapshot(SparseVar3(out), fields))


def _decode_zst(b: bytes) -> bytes:
    import zstandard

    return zstandard.ZstdDecompressor().decompress(b)
