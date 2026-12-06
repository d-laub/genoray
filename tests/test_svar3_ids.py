"""SVAR3 contig-stable site ids (`SparseVar3._decode_pairs_ids`, the
GenVarLoader batch query): ids follow `_decode_pairs`' calls, name the same
sites from every callset of an appended store, and round-trip via subset."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar3, SparseVar3AppendWarning
from vcfixture import Seq, VcfBuilder

LONG = "C" + "GATTACA" * 3
# (1-based pos, REF, ALT, {sample: GT}); absent samples are 0|0.
RECS = [
    (100, "A", "G", {"a": "0|1", "b": "./.", "c": "1|1", "d": "0|0"}),
    (150, "C", LONG, {"a": "1|0", "c": "0|1", "d": "./."}),
    (200, "T", "C", {"a": "0|1", "b": "1|1"}),  # only callset A
    (250, "G", "A", {"c": "1|0", "d": "./."}),  # only callset B
    (300, "TACG", "T", {"a": "0|1", "c": "1|0"}),
]
A = ["a", "b"]
B = ["c", "d"]


def _write(tmp: Path, name: str, samples: list[str]) -> Path:
    bld = VcfBuilder(samples=samples, contigs=[("chr1", None)]).fmt("GT")
    for pos, ref, alt, gts in RECS:
        if not any(s in gts for s in samples):
            continue
        bld.record(
            "chr1",
            pos,
            ref=ref,
            alt=[Seq(alt)],
            gt=[gts.get(s, "0|0") for s in samples],
        )
    return bld.write(tmp / f"{name}.vcf.gz", bgzip=True, index=True)


def _store(tmp: Path, appended: bool) -> SparseVar3:
    out = tmp / ("app.svar3" if appended else "one.svar3")
    if not appended:
        SparseVar3.from_vcf(out, _write(tmp, "ab", A + B), tile_size=64, block_size=2)
        return SparseVar3(out)
    SparseVar3.from_vcf(out, _write(tmp, "a", A), tile_size=64, block_size=2)
    sv = SparseVar3(out)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(_write(tmp, "b", B))
    return sv


def _pairs(sv: SparseVar3):
    starts = [0, 0, 120, 0, 0, 260, 0]
    ends = [10_000, 10_000, 280, 10_000, 10_000, 400, 220]
    samples = ["a", "b", "a", "c", "d", "c", "d"]
    return starts, ends, samples


@pytest.mark.parametrize("appended", [False, True])
def test_ids_follow_decode(tmp_path: Path, appended: bool):
    sv = _store(tmp_path, appended)
    st, en, sm = _pairs(sv)
    calls, miss = sv._decode_pairs("chr1", st, en, sm, missing=True)
    d = sv._decode_pairs_ids("chr1", st, en, sm, missing=True, subset=True)
    table = sv._site_table("chr1")
    n = len(table["site_id"])
    np.testing.assert_array_equal(table["site_id"], np.arange(n))
    assert np.all(np.diff(table["pos"].astype(np.int64)) >= 0)
    for rag, off_k, site_k, local_k in [
        (calls, "off", "site", "call_local"),
        (miss, "m_off", "m_site", "m_local"),
    ]:
        off = np.asarray(rag["pos"].offsets)
        off = off if off.ndim == 1 else off[0]
        np.testing.assert_array_equal(d[off_k], off)
        site = d[site_k]
        # Calls map to sites at their decoded position.
        np.testing.assert_array_equal(table["pos"][site], np.asarray(rag["pos"].data))
        # Subset round-trip.
        np.testing.assert_array_equal(d["subset_site_id"][d[local_k]], site)
    sub = d["subset_site_id"]
    assert np.all(np.diff(sub.astype(np.int64)) > 0)
    for k in ("pos", "class", "key", "del_len"):
        np.testing.assert_array_equal(d[f"subset_{k}"], table[k][sub])
    # Without options, only the call CSR.
    bare = sv._decode_pairs_ids("chr1", st, en, sm)
    assert set(bare) == {"off", "site"}
    np.testing.assert_array_equal(bare["site"], d["site"])


def test_appended_shared_sites_share_ids(tmp_path: Path):
    app = _store(tmp_path, True)
    one = _store(tmp_path, False)
    # Same union of sites in both stores: same table.
    ta, to = app._site_table("chr1"), one._site_table("chr1")
    for k in ("pos", "class", "del_len"):
        np.testing.assert_array_equal(ta[k], to[k])
    # pos 100 (0-based 99): a (callset A) hap 1 and c (callset B) both carry it.
    da = app._decode_pairs_ids("chr1", [99, 99], [100, 100], ["a", "c"])
    site = da["site"]
    assert len(site) == 3 and len(set(site.tolist())) == 1
    do = one._decode_pairs_ids("chr1", [99, 99], [100, 100], ["a", "c"])
    np.testing.assert_array_equal(do["site"], site)


def test_site_table_range(tmp_path: Path):
    sv = _store(tmp_path, True)
    full = sv._site_table("chr1")
    part = sv._site_table("chr1", 1, 3)
    np.testing.assert_array_equal(part["site_id"], [1, 2])
    np.testing.assert_array_equal(part["pos"], full["pos"][1:3])
    with pytest.raises(ValueError):
        sv._site_table("chr1", 0, len(full["site_id"]) + 1)


def test_corrupt_site_id_map_raises(tmp_path: Path):
    sv = _store(tmp_path, True)
    st, en, sm = _pairs(sv)
    want = sv._decode_pairs_ids("chr1", st, en, sm)
    (path,) = (tmp_path / "app.svar3").rglob("site_ids/2.bin")
    good = path.read_bytes()
    n_ids = int.from_bytes(good[16:24], "little")
    # First forward entry (after the 24 B header and 2 x 16 B row counts)
    # set to another valid id: its source names another site.
    at = 24 + 16 * 2
    v = int.from_bytes(good[at : at + 4], "little")
    bad = bytearray(good)
    bad[at : at + 4] = ((v + 1) % n_ids).to_bytes(4, "little")
    path.write_bytes(bytes(bad))
    with pytest.raises(OSError, match="corrupt"):
        SparseVar3(tmp_path / "app.svar3")._decode_pairs_ids("chr1", st, en, sm)
    path.write_bytes(good)
    got = SparseVar3(tmp_path / "app.svar3")._decode_pairs_ids("chr1", st, en, sm)
    for k in want:
        np.testing.assert_array_equal(got[k], want[k])


def test_corrupt_lut_offsets_raise(tmp_path: Path):
    sv = _store(tmp_path, False)
    alleles, offsets = sv._reader("chr1").long_allele_lut()
    assert offsets[0] == 0 and offsets[-1] == len(alleles)
    (path,) = (tmp_path / "one.svar3").rglob("long_allele_offsets.bin")
    o = bytearray(path.read_bytes())
    o[-8:] = (len(alleles) + 1).to_bytes(8, "little")
    path.write_bytes(bytes(o))
    with pytest.raises(OSError, match="LUT"):
        SparseVar3(tmp_path / "one.svar3")._reader("chr1").long_allele_lut()


# --- `site_ids_map` feature -----------------------------------------------------


def _meta(store: Path) -> dict:
    return json.loads((store / "meta.json").read_text())


def _edit_meta(store: Path, f) -> None:
    m = _meta(store)
    f(m)
    (store / "meta.json").write_text(json.dumps(m))


def _calls_pos(sv: SparseVar3, st, en, sm) -> np.ndarray:
    return np.asarray(sv._decode_pairs("chr1", st, en, sm)["pos"].data)


@pytest.mark.parametrize("appended", [False, True])
def test_site_ids_map_declared(tmp_path: Path, appended: bool):
    """Every store of this build declares the feature: single-callset stores
    (no map yet) and appended ones (map written)."""
    _store(tmp_path, appended)
    store = tmp_path / ("app.svar3" if appended else "one.svar3")
    assert "site_ids_map" in _meta(store)["features"]["optional"]
    assert any(store.rglob("site_ids/2.bin")) == appended


def test_multi_callset_without_feature_fails_ids_only(tmp_path: Path):
    """A multi-callset store whose meta.json lacks `site_ids_map` (appended by
    a build that did not keep maps) ignores any map on disk: id queries fail,
    every other read works."""
    sv = _store(tmp_path, True)
    st, en, sm = _pairs(sv)
    want = _calls_pos(sv, st, en, sm)
    store = tmp_path / "app.svar3"
    _edit_meta(store, lambda m: m["features"]["optional"].remove("site_ids_map"))
    assert any(store.rglob("site_ids/2.bin"))
    sv = SparseVar3(store)
    np.testing.assert_array_equal(_calls_pos(sv, st, en, sm), want)
    with pytest.raises(OSError, match="re-convert"):
        sv._decode_pairs_ids("chr1", st, en, sm)
    with pytest.raises(OSError, match="re-convert"):
        sv._site_table("chr1")


def _write_e(tmp: Path) -> Path:
    bld = VcfBuilder(samples=["e"], contigs=[("chr1", None)]).fmt("GT")
    bld.record("chr1", 100, ref="A", alt=[Seq("G")], gt=["1|0"])
    bld.record("chr1", 400, ref="G", alt=[Seq("T")], gt=["0|1"])
    return bld.write(tmp / "e.vcf.gz", bgzip=True, index=True)


def test_minor_zero_appended_store(tmp_path: Path):
    """A minor-0 store appended before maps existed (no `format_minor`, no
    `features`, no checksums, no `site_ids/`) reads as before with id
    queries refused; appending to it with this build writes the map for
    every callset and declares the feature (checksums stay absent)."""
    sv = _store(tmp_path, True)
    st, en, sm = _pairs(sv)
    want = _calls_pos(sv, st, en, sm)
    store = tmp_path / "app.svar3"

    def strip(m):
        del m["format_minor"]
        del m["features"]
        for c in m["committed"].values():
            del c["chunk_crc32.bin"]

    _edit_meta(store, strip)
    for c in _meta(store)["contigs"]:
        (store / c / "chunk_crc32.bin").unlink()
        shutil.rmtree(store / c / "site_ids")
    sv = SparseVar3(store)
    np.testing.assert_array_equal(_calls_pos(sv, st, en, sm), want)
    with pytest.raises(OSError, match="re-convert"):
        sv._decode_pairs_ids("chr1", st, en, sm)

    with pytest.warns(SparseVar3AppendWarning):
        sv.append(_write_e(tmp_path))
    meta = _meta(store)
    assert meta.get("format_minor", 0) == 0
    assert meta["features"] == {"required": [], "optional": ["site_ids_map"]}
    assert [p.name for p in store.rglob("site_ids/*")] == ["3.bin"]
    sv = SparseVar3(store)
    table = sv._site_table("chr1")
    # RECS' five sites plus 400 G>T (100 A>G is shared).
    np.testing.assert_array_equal(table["pos"], [99, 149, 199, 249, 299, 399])
    st2, en2, sm2 = [*st, 0], [*en, 10_000], [*sm, "e"]
    d = sv._decode_pairs_ids("chr1", st2, en2, sm2, subset=True)
    np.testing.assert_array_equal(
        table["pos"][d["site"]], _calls_pos(sv, st2, en2, sm2)
    )
    np.testing.assert_array_equal(d["subset_site_id"][d["call_local"]], d["site"])
