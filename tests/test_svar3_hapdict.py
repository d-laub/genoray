"""SVAR3 hap-dictionary chunks: end-to-end parity through the public API.

The cohort copies four founder haplotypes with 5% random flips and 2% no-calls,
so the writer's exact-cost routing picks the hap dictionary for some chunks.
Which chunks use it is not public; the store's `hap_dict` required feature is
declared iff at least one chunk does.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
from genoray import VCF, SparseVar3, SparseVar3AppendWarning
from vcfixture import Number, Seq, Type, VcfBuilder

from tests.test_svar3_append import _cells

TILE = 1000
BLOCK = 8
N_SAMPLES = 40
N_FOUNDERS = 4
FLIP = 0.05
NOCALL = 0.02
STEP = 20
N_SITES = 280
SAMPLES = [f"s{i}" for i in range(N_SAMPLES)]
Record = tuple[int, str, str]  # 1-based pos, REF, ALT


def _sites(rng: random.Random, n: int = N_SITES) -> list[Record]:
    recs: list[Record] = []
    for i in range(n):
        pos = 10 + STEP * i + rng.randrange(5)
        kind = rng.random()
        if kind < 0.7:
            ref, alt = "A", rng.choice("CGT")
        elif kind < 0.85:
            ref, alt = "C", "C" + rng.choice(["T", "TT"])
        else:
            ref, alt = "G" + "A" * rng.choice([1, 2, 5]), "G"
        recs.append((pos, ref, alt))
    return recs


def _haps(rng: random.Random, n_sites: int, n_haps: int) -> np.ndarray:
    """(n_sites, n_haps) 0/1 matrix: founder copies with flips; -1 = no-call."""
    founders = (
        np.array([rng.random() for _ in range(n_sites * N_FOUNDERS)]) < 0.3
    ).reshape(n_sites, N_FOUNDERS)
    which = [rng.randrange(N_FOUNDERS) for _ in range(n_haps)]
    g = founders[:, which].astype(np.int8)
    flips = np.array([rng.random() for _ in range(g.size)]).reshape(g.shape) < FLIP
    return np.where(flips, 1 - g, g).astype(np.int8)


def _nocalls(rng: random.Random, n_sites: int, n_samples: int) -> np.ndarray:
    return (
        np.array([rng.random() for _ in range(n_sites * n_samples)]).reshape(
            n_sites, n_samples
        )
        < NOCALL
    )


def _write_vcf(
    path: Path,
    samples: list[str],
    per_contig: dict[str, tuple[list[Record], np.ndarray, np.ndarray]],
    *,
    dp: bool = False,
) -> Path:
    bld = VcfBuilder(
        samples=samples, contigs=[(c, None) for c in ("chr1", "chr2", "chr3")]
    )
    bld = bld.fmt("GT")
    if dp:
        bld = bld.fmt("DP", Number.ONE, Type.INTEGER)
    for contig, (recs, haps, nc) in per_contig.items():
        for i, (pos, ref, alt) in enumerate(recs):
            gt = [
                "./." if nc[i, s] else f"{haps[i, 2 * s]}|{haps[i, 2 * s + 1]}"
                for s in range(len(samples))
            ]
            extra = {"DP": [10 + (s % 7) for s in range(len(samples))]} if dp else {}
            bld.record(contig, pos, ref=ref, alt=[Seq(alt)], gt=gt, **extra)
    return bld.write(path, bgzip=True, index=True)


def _cohort(seed: int, samples: list[str], contigs=("chr1", "chr2")):
    rng = random.Random(seed)
    out = {}
    for c in contigs:
        recs = _sites(rng)
        out[c] = (
            recs,
            _haps(rng, len(recs), 2 * len(samples)),
            _nocalls(rng, len(recs), len(samples)),
        )
    return out


def _singletons(seed: int, samples: list[str], contig: str = "chr3"):
    """No-dictionary-chunk cohort: no site has a carrier, so every chunk is
    just a site table and the dictionary is never smaller. (Private
    singletons only beat the dictionary at scale, not at this chunk size.)"""
    rng = random.Random(seed)
    recs = _sites(rng)
    haps = np.zeros((len(recs), 2 * len(samples)), dtype=np.int8)
    return {contig: (recs, haps, np.zeros((len(recs), len(samples)), dtype=bool))}


def _build(out: Path, vcf: Path, **kw) -> SparseVar3:
    SparseVar3.from_vcf(
        out, vcf, tile_size=TILE, block_size=BLOCK, ilen_prefix=True, **kw
    )
    return SparseVar3(out)


def _required(store: Path | SparseVar3) -> list[str]:
    p = store.path if isinstance(store, SparseVar3) else store
    return json.loads((Path(p) / "meta.json").read_text())["features"]["required"]


def _reads(sv: SparseVar3, contig: str, regions, positions):
    calls, miss = sv.decode(contig, regions, missing=True, regions_overlap="pos")
    return {
        "calls": _cells(calls),
        "miss": _cells(miss),
        "counts": sv.region_counts(contig, regions, regions_overlap="pos"),
        "ilen": sv.region_ilen(contig, regions),
        "slab": sv.dense_slab(contig, positions),
        "call_rate": sv.call_rate(contig, regions, regions_overlap="pos"),
        "prefix": sv.ilen_prefix(contig, np.arange(0, 8)),
    }


def _assert_reads_equal(a: dict, b: dict) -> None:
    for k, x in a.items():
        if k == "call_rate":
            assert x.equals(b[k]), k
        elif isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, b[k], err_msg=k)
        else:
            assert x == b[k], k


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory):
    tmp = tmp_path_factory.mktemp("hapdict")
    coh = _cohort(1, SAMPLES)
    vcf = _write_vcf(tmp / "plain.vcf.gz", SAMPLES, coh)
    vcf_dp = _write_vcf(tmp / "dp.vcf.gz", SAMPLES, coh, dp=True)
    return tmp, coh, vcf, vcf_dp


@pytest.fixture(scope="module")
def hd(data) -> SparseVar3:
    tmp, _, vcf, _ = data
    return _build(tmp / "hd.svar3", vcf)


@pytest.fixture(scope="module")
def legacy(data) -> SparseVar3:
    tmp, _, _, vcf_dp = data
    out = tmp / "legacy.svar3"
    SparseVar3.from_vcf(
        out,
        vcf_dp,
        tile_size=TILE,
        block_size=BLOCK,
        ilen_prefix=True,
        format_fields=["DP"],
    )
    return SparseVar3(out)  # fields not selected: reads ignore DP


def _regions(seed: int, n: int = 20) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    top = 10 + STEP * N_SITES + 10
    out = []
    for _ in range(n):
        s = rng.randrange(0, top)
        out.append((s, s + rng.choice([1, 30, 400, 2500])))
    return out


@pytest.mark.filterwarnings("ignore:no intervals found:UserWarning")
def test_hapdict_used(hd: SparseVar3, legacy: SparseVar3):
    assert _required(hd) == ["hap_dict"]
    assert _required(legacy) == []  # FORMAT fields force legacy on every chunk
    hd.verify()


def test_hapdict_decode_matches_vcf(data, hd: SparseVar3):
    _, coh, vcf, _ = data
    reader = VCF(vcf)
    for contig, (recs, _, _) in coh.items():
        g = reader.read(contig)  # (samples, ploidy, variants), -1 = no-call
        pos0 = np.array([p - 1 for p, _, _ in recs])
        ilen = np.array([len(a) - len(r) for _, r, a in recs])
        regions = _regions(7)
        calls, miss = hd.decode(contig, regions, missing=True, regions_overlap="pos")
        gc, gm = _cells(calls), _cells(miss)
        flat = g.reshape(-1, g.shape[-1])  # (haps, variants), sample-major
        carried = (flat == 1).any(axis=0)  # sites with no carrier are not stored
        assert ((flat == -1) & carried).any(), "fixture lost its no-calls"
        for r, (s, e) in enumerate(regions):
            sel = np.flatnonzero((pos0 >= s) & (pos0 < e))
            for h in range(flat.shape[0]):
                i = r * flat.shape[0] + h
                want_c = sorted(
                    (int(pos0[v]), int(ilen[v])) for v in sel if flat[h, v] == 1
                )
                want_m = sorted(
                    (int(pos0[v]), int(ilen[v]))
                    for v in sel
                    if carried[v] and flat[h, v] == -1
                )
                assert [(p, il) for p, il, _ in gc[i]] == want_c
                assert [(p, il) for p, il, _ in gm[i]] == want_m


def test_hapdict_reads_match_legacy_store(data, hd: SparseVar3, legacy: SparseVar3):
    _, coh, _, _ = data
    for contig, (recs, _, _) in coh.items():
        positions = np.array(
            sorted({p - 1 + d for p, _, _ in recs[:150] for d in (0, 1)})
        )
        regs = _regions(11)
        _assert_reads_equal(
            _reads(hd, contig, regs, positions), _reads(legacy, contig, regs, positions)
        )


@pytest.mark.filterwarnings("ignore:no intervals found:UserWarning")
def test_subset_without_dict_chunks_drops_hap_dict(
    tmp_path: Path, data, hd: SparseVar3
):
    gdc_vcf = _write_vcf(tmp_path / "gdc.vcf.gz", SAMPLES, _singletons(3, SAMPLES))
    gdc = _build(tmp_path / "gdc.svar3", gdc_vcf)
    cat_path = tmp_path / "cat.svar3"
    SparseVar3.concat(cat_path, [hd, gdc])
    out = tmp_path / "sub_gdc.svar3"
    SparseVar3(cat_path).subset_contigs(out, ["chr3"])
    assert _required(out) == []


@pytest.mark.filterwarnings("ignore:no intervals found:UserWarning")
def test_hapdict_store_ops(tmp_path: Path, data, hd: SparseVar3):
    _, _, vcf, _ = data
    regs = _regions(13)

    def reads(sv, contig, **kw):
        calls, miss = sv.decode(contig, regs, missing=True, regions_overlap="pos", **kw)
        return _cells(calls), _cells(miss)

    # append: a second phased cohort as a new callset.
    b_samples = [f"t{i}" for i in range(12)]
    b_coh = _cohort(2, b_samples)
    vcf_b = _write_vcf(tmp_path / "b.vcf.gz", b_samples, b_coh)
    b_only = _build(tmp_path / "b.svar3", vcf_b)
    app_path = tmp_path / "app.svar3"
    SparseVar3.from_vcf(
        app_path, vcf, tile_size=TILE, block_size=BLOCK, ilen_prefix=True
    )
    app = SparseVar3(app_path)
    with pytest.warns(SparseVar3AppendWarning):
        app.append(vcf_b)
    assert _required(app) == ["hap_dict"]
    assert app.verify()
    for contig in ("chr1", "chr2"):
        assert reads(app, contig, samples=SAMPLES) == reads(hd, contig)
        assert reads(app, contig, samples=b_samples) == reads(b_only, contig)

    # concat with a GDC-like private-singleton store (dictionary never smaller).
    gdc_vcf = _write_vcf(tmp_path / "gdc.vcf.gz", SAMPLES, _singletons(3, SAMPLES))
    gdc = _build(tmp_path / "gdc.svar3", gdc_vcf)
    assert _required(gdc) == []
    cat_path = tmp_path / "cat.svar3"
    SparseVar3.concat(cat_path, [hd, gdc])
    cat = SparseVar3(cat_path)
    assert _required(cat) == ["hap_dict"]
    assert cat.verify()
    for contig, src in (("chr1", hd), ("chr2", hd), ("chr3", gdc)):
        assert reads(cat, contig) == reads(src, contig)

    # subset_contigs (the no-dictionary-chunk subset is its own test).
    sub_hd = tmp_path / "sub_hd.svar3"
    cat.subset_contigs(sub_hd, ["chr2"])
    assert _required(sub_hd) == ["hap_dict"]
    sub_gdc = tmp_path / "sub_gdc.svar3"
    cat.subset_contigs(sub_gdc, ["chr3"])
    for path, contig, src in ((sub_hd, "chr2", hd), (sub_gdc, "chr3", gdc)):
        sv = SparseVar3(path)
        assert sv.verify()
        assert reads(sv, contig) == reads(src, contig)

    # write_view: all samples re-chunk through the dictionary; a sample subset
    # is checked by equivalence with the source restricted to those samples.
    view_all = tmp_path / "view_all.svar3"
    hd.write_view(("chr1", 0, 10 + STEP * N_SITES + 10), SAMPLES, view_all)
    v = SparseVar3(view_all)
    assert v.verify()
    assert _required(v) == ["hap_dict"]
    assert reads(v, "chr1") == reads(hd, "chr1")
    keep = SAMPLES[3:23]
    view_sub = tmp_path / "view_sub.svar3"
    hd.write_view(("chr1", 0, 10 + STEP * N_SITES + 10), keep, view_sub)
    vs = SparseVar3(view_sub)
    assert vs.verify()
    assert _required(vs) == ["hap_dict"]
    assert reads(vs, "chr1") == reads(hd, "chr1", samples=keep)


def _chunk_files(store: Path) -> dict[str, bytes]:
    """Every contig's chunk store and index files, by relative path."""
    names = ("chunks.bin", "chunk_offset.bin", "chunk_len.bin", "chunk_crc32.bin")
    return {
        f"{c.name}/{n}": (c / n).read_bytes()
        for c in sorted(Path(store).iterdir())
        if c.is_dir() and (c / "chunks.bin").exists()
        for n in names
        if (c / n).exists()
    }


@pytest.mark.filterwarnings("ignore:no intervals found:UserWarning")
@pytest.mark.parametrize("codecs", [("Z",), ("H",), ("Z", "H")])
def test_hapdict_cold_roundtrip(tmp_path: Path, data, hd: SparseVar3, codecs):
    """Dictionary chunks keep their coding through the cold tier: H and Z
    rebuild the exact hot bytes, the store declares both features, and reads
    match the hot store."""
    _, coh, _, _ = data
    cold_path = hd.compress(tmp_path / "cold.svar3", codecs=codecs)
    cold = SparseVar3(cold_path)
    assert sorted(_required(cold)) == ["cold_chunks", "hap_dict"]
    assert cold.verify()
    for contig, (recs, _, _) in coh.items():
        positions = np.array(sorted({p - 1 for p, _, _ in recs[:150]}))
        regs = _regions(17)
        _assert_reads_equal(
            _reads(cold, contig, regs, positions), _reads(hd, contig, regs, positions)
        )
    back = cold.decompress(tmp_path / "back.svar3")
    assert _required(back) == ["hap_dict"]
    assert _chunk_files(back) == _chunk_files(hd.path)


@pytest.mark.filterwarnings("ignore:no intervals found:UserWarning")
def test_hapdict_cold_store_ops(tmp_path: Path, data, hd: SparseVar3):
    """Store ops on a cold dictionary store derive both features from the
    contigs they keep."""
    gdc_vcf = _write_vcf(tmp_path / "gdc.vcf.gz", SAMPLES, _singletons(3, SAMPLES))
    gdc = _build(tmp_path / "gdc.svar3", gdc_vcf)
    cat = tmp_path / "cat.svar3"
    SparseVar3.concat(cat, [hd, gdc])
    cold = SparseVar3(SparseVar3(cat).compress(tmp_path / "cold.svar3"))
    keep = tmp_path / "keep.svar3"
    cold.subset_contigs(keep, ["chr2"])
    assert sorted(_required(keep)) == ["cold_chunks", "hap_dict"]
    drop = tmp_path / "drop.svar3"
    cold.subset_contigs(drop, ["chr3"])
    # chr3 holds no dictionary chunk, so only the cold feature remains.
    assert _required(drop) == ["cold_chunks"]
    regs = _regions(19)
    for path, contig, src in ((keep, "chr2", hd), (drop, "chr3", gdc)):
        sv = SparseVar3(path)
        assert sv.verify()
        a = sv.decode(contig, regs, regions_overlap="pos")
        b = src.decode(contig, regs, regions_overlap="pos")
        assert _cells(a) == _cells(b)


def _slabs(sv: SparseVar3, positions) -> list[np.ndarray]:
    """Repeated slabs over every contig: the first of a row decodes only the
    probed sites, later ones fill the pattern-mask cache."""
    return [sv.dense_slab(c, positions) for _ in range(3) for c in sv.contigs]


@pytest.mark.filterwarnings("ignore:no intervals found:UserWarning")
def test_pattern_masks_are_charged_to_the_chunk_cache(data, hd: SparseVar3):
    """Pattern masks live in the store-wide `chunk_cache` budget: resident
    bytes (chunks + plain rows + masks) never exceed it across contigs, and
    any budget, even one too small for a single mask, reads correctly."""
    pos = np.arange(0, 10 + STEP * N_SITES, 7)
    want = _slabs(hd, pos)
    big = SparseVar3(hd.path, chunk_cache="512MiB")
    _slabs(big, pos)
    held = big._cache._mask_bytes()
    assert held > 0, "no pattern masks were cached"
    assert big._cache._resident_bytes() >= held
    # Masks get at most half the budget: half of what they need evicts some.
    budget = held
    small = SparseVar3(hd.path, chunk_cache=budget)
    for got, exp in zip(_slabs(small, pos), want):
        np.testing.assert_array_equal(got, exp)
        assert small._cache._resident_bytes() <= budget
    assert 0 < small._cache._mask_bytes() <= budget // 2
    # No room at all, or less than one mask: still correct, nothing resident.
    for tiny in (0, 1, 64):
        sv = SparseVar3(hd.path, chunk_cache=tiny)
        for got, exp in zip(_slabs(sv, pos), want):
            np.testing.assert_array_equal(got, exp)
        assert sv._cache._resident_bytes() <= tiny
