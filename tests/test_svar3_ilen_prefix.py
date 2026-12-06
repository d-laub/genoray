"""SVAR3 `ilen_prefix` sidecar (spec §5.6, globals decision 2).

`prefix[k][h]` is the sum of the full `ilen` of every indel hap `h` carries
whose start is in a tile `< k`, including deletions that cross into tile `k`.
Every test checks it against the same sum over `decode`'s calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar3, SparseVar3AppendWarning
from vcfixture import Seq, VcfBuilder

TILE = 16
LONG = "C" + "GATTACA" * 3  # 22-base ALT: spills to the long-allele LUT

# (contig, 1-based pos, REF, ALT, GT per sample). 0-based tiles of 16 bp.
RECS = [
    ("chr1", 5, "A", "G", ["0|1", "1|1", "1|0"]),  # SNP, tile 0
    ("chr1", 10, "A", "ACGT", ["1|0", "0|1", "1|1"]),  # INS +3, tile 0
    # DEL -9 at 0-based 13, deleting 14..22: starts in tile 0, crosses into 1.
    ("chr1", 14, "ACGTACGTAC", "A", ["0|1", "./.", "1|1"]),
    # DEL -39 at 0-based 29, deleting 30..68: tiles 1..4.
    ("chr1", 30, "A" + "C" * 39, "A", ["1|0", "0|0", "0|1"]),
    ("chr1", 40, "C", LONG, ["0|1", "1|0", "1|."]),  # long INS +21, tile 2
    # tile 3 (48..63) has no record: only the 30-DEL's continuation.
    ("chr1", 70, "TAC", "T", ["1|1", "0|1", "0|0"]),  # DEL -2, tile 4
    ("chr1", 120, "A", "AT", ["0|0", "1|0", "0|1"]),  # INS +1, tile 7
    ("chr2", 3, "G", "GAA", ["1|0", "0|0", "1|1"]),  # INS +2, tile 0
    ("chr2", 40, "GTT", "G", ["0|1", "1|1", "0|0"]),  # DEL -2, tile 2
]
SAMPLES = ["s0", "s1", "s2"]


def _write(
    tmp: Path, name: str, samples: list[str], recs=RECS, cols: list[int] | None = None
) -> Path:
    cols = list(range(len(samples))) if cols is None else cols
    contigs = sorted({r[0] for r in recs})
    bld = VcfBuilder(samples=samples, contigs=[(c, None) for c in contigs]).fmt("GT")
    for contig, pos, ref, alt, gts in recs:
        bld.record(contig, pos, ref=ref, alt=[Seq(alt)], gt=[gts[c] for c in cols])
    return bld.write(tmp / f"{name}.vcf.gz", bgzip=True, index=True)


def _expected(sv: SparseVar3, contig: str, tiles, samples=None) -> np.ndarray:
    """`(T, S, P)` sums of `decode` ilens with `pos < k * tile_size`."""
    calls = sv.decode(contig, [(0, 1 << 30)], samples=samples)
    pos = np.asarray(calls["pos"].data)
    ilen = np.asarray(calls["ilen"].data)
    off = np.asarray(calls["pos"].offsets)
    off = off if off.ndim == 1 else off[0]
    n_cells = len(off) - 1
    out = np.zeros((len(tiles), n_cells), np.int32)
    for i, k in enumerate(tiles):
        for c in range(n_cells):
            a, b = int(off[c]), int(off[c + 1])
            sel = pos[a:b] < k * sv.tile_size
            out[i, c] = ilen[a:b][sel].sum()
    return out.reshape(len(tiles), n_cells // sv.ploidy, sv.ploidy)


def _check_all(sv: SparseVar3, n_tiles: int = 12) -> None:
    tiles = np.arange(n_tiles)
    for contig in sv.contigs:
        got = sv.ilen_prefix(contig, tiles)
        assert got.dtype == np.int32
        assert got.shape == (n_tiles, sv.n_samples, sv.ploidy)
        np.testing.assert_array_equal(got, _expected(sv, contig, tiles), contig)


@pytest.fixture(scope="module")
def vcf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write(tmp_path_factory.mktemp("ilen_prefix"), "in", SAMPLES)


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory, vcf: Path) -> SparseVar3:
    out = tmp_path_factory.mktemp("ilen_prefix_store") / "s.svar3"
    # block_size 4 at ploidy 2: blocks of 4 and 2 haps.
    SparseVar3.from_vcf(out, vcf, tile_size=TILE, block_size=4, ilen_prefix=True)
    return SparseVar3(out)


def test_ilen_prefix_matches_cumsum(store: SparseVar3):
    _check_all(store)


def test_ilen_prefix_hand_values(store: SparseVar3):
    """Indels counted once, in their start tile, with their full ilen."""
    got = store.ilen_prefix("chr1", [0, 1, 2, 3, 4, 5, 7, 8, 100])
    s0 = got[:, 0]  # sample s0: RECS column 0
    # tile 0: nothing before it.
    assert (got[0] == 0).all()
    # tile 1: INS +3 (hap 0), DEL -9 (hap 1) -- the DEL crosses into tile 1.
    assert s0[1].tolist() == [3, -9]
    # tile 2: + DEL -39 (hap 0), which reaches tile 4; counted once.
    assert s0[2].tolist() == [3 - 39, -9]
    # tile 3: + long INS +21 (hap 1).
    assert s0[3].tolist() == [3 - 39, -9 + 21]
    assert s0[4].tolist() == s0[3].tolist()  # tile 3 adds nothing
    # tile 5: + DEL -2 (both haps).
    assert s0[5].tolist() == [3 - 39 - 2, -9 + 21 - 2]
    assert (got[6] == got[5]).all()  # tiles 5, 6 start no indel
    # Tile 8 is past chr1's last tile (7): every hap's total.
    assert got[7, 1].tolist() == [21 + 1, 3 - 2]  # s1: + INS +1 at 0-based 119
    assert (got[8] == got[7]).all()
    # s1 hap 0 is a no-call at the 14-DEL: no contribution.
    assert got[1, 1].tolist() == [0, 3]


def test_ilen_prefix_samples(store: SparseVar3):
    tiles = [0, 2, 5, 9]
    full = store.ilen_prefix("chr1", tiles)
    sub = store.ilen_prefix("chr1", tiles, samples=["s2", "s0"])
    assert sub.shape == (4, 2, 2)
    np.testing.assert_array_equal(sub, full[:, [2, 0]])
    np.testing.assert_array_equal(
        sub, _expected(store, "chr1", tiles, samples=["s2", "s0"])
    )
    np.testing.assert_array_equal(
        store.ilen_prefix("1", tiles, samples="s1"), full[:, [1]]
    )
    with pytest.raises(ValueError, match="not found"):
        store.ilen_prefix("chr1", tiles, samples=["nope"])
    with pytest.raises(ValueError, match="tile"):
        store.ilen_prefix("chr1", [-1])
    assert store.ilen_prefix("chr1", []).shape == (0, 3, 2)


def test_ilen_prefix_meta(store: SparseVar3):
    meta = json.loads((store.path / "meta.json").read_text())
    assert meta["ilen_prefix"] is True
    for contig in meta["contigs"]:
        c = meta["committed"][contig]
        n, nd = c["ilen_prefix.bin"], c["ilen_prefix_dir.bin"]
        assert (store.path / contig / "ilen_prefix.bin").stat().st_size == n
        assert (store.path / contig / "ilen_prefix_dir.bin").stat().st_size == nd
        # Decision 2 + one total row: (block_ntiles[b] + 1) packed rows per
        # block, one 16-byte directory entry each; rows are 8-byte words.
        ntiles = np.fromfile(store.path / contig / "block_ntiles.bin", "<u4")
        assert nd == 16 * sum(int(t) + 1 for t in ntiles)
        assert n % 8 == 0
        # Packed: never more than the raw i32 grid.
        haps = [b["n_haps"] for b in meta["blocks"]]
        assert n <= 4 * sum((int(t) + 1) * h for t, h in zip(ntiles, haps)) + 8 * nd


def test_raw_ilen_prefix_store_is_refused(tmp_path: Path, vcf: Path):
    """A pre-release store (raw i32 `ilen_prefix.bin`, no directory) raises
    a clear OSError on read (appends: Rust `append_refuses_raw_ilen_prefix_store`)."""
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=TILE, block_size=4, ilen_prefix=True)
    meta = json.loads((out / "meta.json").read_text())
    for c in meta["committed"].values():
        del c["ilen_prefix_dir.bin"]
    (out / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(OSError, match="re-convert"):
        SparseVar3(out).ilen_prefix("chr1", [0])


def test_ilen_prefix_absent_raises(tmp_path: Path, vcf: Path):
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, vcf, tile_size=TILE, block_size=4)
    assert "ilen_prefix" not in json.loads((out / "meta.json").read_text()) or (
        json.loads((out / "meta.json").read_text())["ilen_prefix"] is False
    )
    with pytest.raises(FileNotFoundError, match="ilen_prefix=True"):
        SparseVar3(out).ilen_prefix("chr1", [0, 1])


def test_ilen_prefix_after_append(tmp_path: Path):
    a = _write(tmp_path, "a", ["s0", "s1"], cols=[0, 1])
    # Callset B reaches tile 62, far past A's last tile (7); it lacks chr2
    # (absent contig) and adds chr3 (a contig new to the store).
    far = [r for r in RECS if r[0] == "chr1"] + [
        ("chr1", 1000, "GCC", "G", ["1|0", "0|1", "1|1"]),
        ("chr3", 20, "A", "AGG", ["0|0", "0|0", "0|1"]),
    ]
    b = _write(tmp_path, "b", ["s2"], recs=far, cols=[2])
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, a, tile_size=TILE, block_size=2, ilen_prefix=True)
    meta = json.loads((out / "meta.json").read_text())
    old = {
        c: {
            f: (out / c / f).read_bytes()[: lens[f]]
            for f in ("ilen_prefix.bin", "ilen_prefix_dir.bin")
        }
        for c, lens in meta["committed"].items()
    }
    # A crashed earlier append: uncommitted rows and a writer spool linger.
    for f in ("ilen_prefix.bin", "ilen_prefix_dir.bin"):
        with open(out / "chr2" / f, "ab") as fh:
            fh.write(b"\xff" * 12)
    (out / "chr1" / "ilen_prefix.spool").write_bytes(b"\xff" * 8)
    sv = SparseVar3(out)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(b)
    new = json.loads((out / "meta.json").read_text())
    assert new["ilen_prefix"] is True
    assert not list(out.rglob("*.spool"))
    for c, files in old.items():
        for f, before in files.items():
            assert (out / c / f).read_bytes()[: len(before)] == before
        # New blocks got their own rows.
        n = new["committed"][c]["ilen_prefix_dir.bin"]
        assert n > len(files["ilen_prefix_dir.bin"])
    _check_all(sv, n_tiles=70)
    # Old blocks past their last tile read their total.
    got = sv.ilen_prefix("chr1", [8, 63, 64])
    assert (got[:, :2] == got[0, :2]).all()
    # B's DEL at 0-based 999 is in tile 62: counted from tile 63 on.
    assert got[0, 2].tolist() != got[1, 2].tolist()
    assert (got[1, 2] == got[2, 2]).all()
    assert (sv.ilen_prefix("chr2", [5])[0, 2] == 0).all()
    assert (sv.ilen_prefix("chr3", [5])[0, :2] == 0).all()
    assert sv.ilen_prefix("chr3", [5])[0, 2].tolist() == [0, 2]


def test_append_without_ilen_prefix_creates_none(tmp_path: Path):
    a = _write(tmp_path, "a", ["s0", "s1"], cols=[0, 1])
    b = _write(tmp_path, "b", ["s2"], cols=[2])
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, a, tile_size=TILE, block_size=2)
    sv = SparseVar3(out)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(b)
    assert not list(out.rglob("ilen_prefix*"))
    assert "ilen_prefix.bin" not in json.dumps(
        json.loads((out / "meta.json").read_text())["committed"]
    )
    with (
        pytest.warns(SparseVar3AppendWarning),
        pytest.raises(TypeError, match="ilen_prefix"),
    ):
        sv.append(b, ilen_prefix=True)


def test_ilen_prefix_from_vcf_list(tmp_path: Path):
    parts = [_write(tmp_path, s, [s], cols=[i]) for i, s in enumerate(SAMPLES)]
    out = tmp_path / "list.svar3"
    SparseVar3.from_vcf_list(out, parts, tile_size=TILE, block_size=2, ilen_prefix=True)
    _check_all(SparseVar3(out))


def test_ilen_prefix_from_pgen(tmp_path: Path, small_pgen: Path):
    # small_pgen: INS at 0-based 6, DEL GTA>G at 0-based 11 (deletes 12, 13).
    for tile in (4, 12):  # tile 12: the DEL starts in tile 0, crosses into 1
        out = tmp_path / f"p{tile}.svar3"
        SparseVar3.from_pgen(out, small_pgen, tile_size=tile, ilen_prefix=True)
        _check_all(SparseVar3(out))


def test_ilen_prefix_from_svar2(tmp_path: Path, svar2_store: Path):
    for tile in (4, 12):
        out = tmp_path / f"s{tile}.svar3"
        SparseVar3.from_svar2(
            out, svar2_store, tile_size=tile, block_size=2, ilen_prefix=True
        )
        sv = SparseVar3(out)
        assert sv.missingness == "unknown"
        _check_all(sv)
        assert np.any(sv.ilen_prefix("chr1", [3]))  # INS at 0-based 6


def test_ilen_prefix_from_svar1(tmp_path: Path):
    from tests.test_svar2_from_svar1 import _build_svar1

    src = _build_svar1(tmp_path)
    out = tmp_path / "s.svar3"
    SparseVar3.from_svar1(out, src, tile_size=8, block_size=2, ilen_prefix=True)
    sv = SparseVar3(out)
    _check_all(sv)
    assert np.any(sv.ilen_prefix(sv.contigs[0], [5]))
