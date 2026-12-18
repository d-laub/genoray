"""SVAR3 format evolution (`format_minor`, `features`) and per-chunk checksums."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from genoray import SparseVar3, SparseVar3AppendWarning

from tests.test_svar3_append import A, B, BLOCK, TILE, _decode_all, _tree_hashes, _write


@pytest.fixture
def store(tmp_path: Path) -> Path:
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, _write(tmp_path, "a", A), tile_size=TILE, block_size=BLOCK)
    return out


def _edit_meta(store: Path, f) -> None:
    p = store / "meta.json"
    meta = json.loads(p.read_text())
    f(meta)
    p.write_text(json.dumps(meta))


def _n_chunks(store: Path, contig: str = "chr1") -> int:
    lens = np.fromfile(store / contig / "chunk_len.bin", dtype="<u4")
    return int((lens > 0).sum())


def _flip_chunk_byte(store: Path, contig: str = "chr1") -> None:
    """Flip one bit inside the first record of the first non-empty chunk's
    site table: structurally valid, so only the checksum notices."""
    d = store / contig
    offs = np.fromfile(d / "chunk_offset.bin", dtype="<u8")
    lens = np.fromfile(d / "chunk_len.bin", dtype="<u4")
    row = int(np.flatnonzero(lens > 0)[0])
    b = bytearray((d / "chunks.bin").read_bytes())
    o = int(offs[row])
    st = int.from_bytes(b[o + 48 : o + 52], "little")
    b[o + st + 32] ^= 1
    (d / "chunks.bin").write_bytes(bytes(b))


# --- meta.json features --------------------------------------------------------


def test_new_store_declares_minor_and_checksum(store: Path):
    meta = json.loads((store / "meta.json").read_text())
    assert meta["format_version"] == 3
    assert meta["format_minor"] >= 1
    # Tiny chunks are cheaper as hap dictionaries, so `hap_dict` is required.
    assert meta["features"] == {
        "required": ["hap_dict"],
        "optional": ["chunk_checksum", "site_ids_map", "phasing"],
    }
    for c in meta["contigs"]:
        assert (store / c / "chunk_crc32.bin").is_file()
        assert (
            meta["committed"][c]["chunk_crc32.bin"]
            == (meta["committed"][c]["chunk_len.bin"])
        )
    assert SparseVar3(store).has_checksums


def test_unknown_optional_feature_is_readable(store: Path):
    want = _decode_all(SparseVar3(store), "chr1")

    def add(m):
        m["format_minor"] = 99
        m["features"]["optional"].append("from_the_future")
        m["future_key"] = [1, 2, 3]

    _edit_meta(store, add)
    sv = SparseVar3(store)
    assert _decode_all(sv, "chr1") == want
    assert sv.verify() == {c: _n_chunks(store, c) for c in sv.contigs}


def test_hap_dict_required_feature_is_known(store: Path):
    _edit_meta(store, lambda m: m["features"]["required"].append("hap_dict"))
    SparseVar3(store)


def test_concat_derives_hap_dict_from_chunks(tmp_path: Path, store: Path):
    """The flag follows the chunk content, not a source's store-level claim
    (the union over real dictionary chunks is in test_svar3_hapdict.py)."""
    a, b = SparseVar3(store).split_by_contig(tmp_path / "parts")
    _edit_meta(a, lambda m: m["features"]["required"].append("hap_dict"))
    out = tmp_path / "cat.svar3"
    SparseVar3.concat(out, [a, b])
    meta = json.loads((out / "meta.json").read_text())
    # `b` is stripped of the claim, yet both parts hold dictionary chunks.
    assert meta["features"]["required"] == ["hap_dict"]
    assert meta["format_minor"] >= 5


def test_unknown_required_feature_is_refused(store: Path):
    _edit_meta(store, lambda m: m["features"]["required"].append("from_the_future"))
    with pytest.raises(OSError, match="from_the_future"):
        SparseVar3(store)


@pytest.mark.parametrize("kind", ["optional", "required"])
def test_append_refuses_unknown_feature(tmp_path: Path, store: Path, kind: str):
    sv = SparseVar3(store)
    _edit_meta(store, lambda m: m["features"][kind].append("from_the_future"))
    before = _tree_hashes(store)
    with pytest.warns(SparseVar3AppendWarning):
        # Required: refused as unreadable; optional: as unwritable.
        with pytest.raises(OSError, match="from_the_future"):
            sv.append(_write(tmp_path, "b", B))
    assert _tree_hashes(store) == before


@pytest.mark.parametrize("version", [2, 4, None])
def test_other_major_is_refused(store: Path, version):
    def set_v(m):
        if version is None:
            del m["format_version"]
        else:
            m["format_version"] = version

    _edit_meta(store, set_v)
    with pytest.raises(OSError, match="format_version is"):
        SparseVar3(store)


def test_minor_zero_store_reads_without_checksums(store: Path):
    """A store from before features/checksums (no `format_minor`, no
    `features`, no `chunk_crc32.bin`) reads as before and appends stay
    without checksums."""
    want = _decode_all(SparseVar3(store), "chr1")

    def strip(m):
        del m["format_minor"]
        del m["features"]
        for c in m["committed"].values():
            del c["chunk_crc32.bin"]

    _edit_meta(store, strip)
    for c in json.loads((store / "meta.json").read_text())["contigs"]:
        (store / c / "chunk_crc32.bin").unlink()
    sv = SparseVar3(store)
    assert not sv.has_checksums
    assert _decode_all(sv, "chr1") == want
    with pytest.raises(ValueError, match="no chunk checksums"):
        SparseVar3(store, verify_checksums=True)
    with pytest.raises(ValueError, match="no chunk checksums"):
        sv.verify()


def test_minor_zero_store_appends_without_checksums(tmp_path: Path, store: Path):
    """Appending to a minor-0 store keeps it minor 0 with no checksums: no
    `chunk_crc32.bin`, no committed key, no `chunk_checksum` feature. The
    append writes the site-id maps, so it declares `site_ids_map`."""

    def strip(m):
        del m["format_minor"]
        del m["features"]
        for c in m["committed"].values():
            del c["chunk_crc32.bin"]

    _edit_meta(store, strip)
    contigs = json.loads((store / "meta.json").read_text())["contigs"]
    for c in contigs:
        (store / c / "chunk_crc32.bin").unlink()
    sv = SparseVar3(store)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(_write(tmp_path, "b", B))
    meta = json.loads((store / "meta.json").read_text())
    # The store's (and the append's) chunks are hap dictionaries, which need
    # minor 5; checksums stay absent.
    assert meta["format_minor"] == 5
    assert meta["features"] == {
        "required": ["hap_dict"],
        "optional": ["site_ids_map", "phasing"],
    }
    for c in meta["contigs"]:
        assert "chunk_crc32.bin" not in meta["committed"][c]
        assert not (store / c / "chunk_crc32.bin").exists()
    sv = SparseVar3(store)
    assert not sv.has_checksums
    assert len(sv.available_samples) > 1
    _decode_all(sv, "chr1")


# --- checksums -----------------------------------------------------------------


def test_verify_clean_store(store: Path):
    sv = SparseVar3(store)
    got = sv.verify()
    assert set(got) == set(sv.contigs)
    assert all(got[c] == _n_chunks(store, c) for c in sv.contigs)
    assert sum(got.values()) > 0


def test_verify_checksums_detects_flip(store: Path):
    sv_warm = SparseVar3(store, verify_checksums=True)
    want = _decode_all(sv_warm, "chr1")
    _flip_chunk_byte(store)

    # Off (default): structurally valid damage reads without error.
    _decode_all(SparseVar3(store), "chr1")
    # On: the first read of the chunk raises, naming where.
    sv = SparseVar3(store, verify_checksums=True)
    with pytest.raises(
        OSError, match=r'checksum mismatch in contig "chr1" block \d+ tile \d+'
    ):
        _decode_all(sv, "chr1")
    # A reader that verified the chunk before the damage hashes it once only.
    assert _decode_all(sv_warm, "chr1") == want
    # verify() finds it whatever the option.
    with pytest.raises(OSError, match="checksum mismatch"):
        SparseVar3(store).verify()
    # with_fields keeps the option.
    assert sv.with_fields([])._verify_checksums


def test_append_extends_checksums(tmp_path: Path, store: Path):
    sv = SparseVar3(store)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(_write(tmp_path, "b", B))
    meta = json.loads((store / "meta.json").read_text())
    for c in meta["contigs"]:
        lc = meta["committed"][c]
        assert lc["chunk_crc32.bin"] == lc["chunk_len.bin"]
    got = SparseVar3(store, verify_checksums=True).verify()
    assert got == {c: _n_chunks(store, c) for c in meta["contigs"]}


def test_append_truncates_uncommitted_checksum_rows(tmp_path: Path, store: Path):
    """Rows past the committed length (a crashed append) are truncated by
    the next append, and the result verifies."""
    sv = SparseVar3(store)
    contigs = sv.contigs
    for c in contigs:
        with open(store / c / "chunk_crc32.bin", "ab") as f:
            f.write(b"\xde\xad\xbe\xef" * 3)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(_write(tmp_path, "b", B))
    meta = json.loads((store / "meta.json").read_text())
    for c in contigs:
        lc = meta["committed"][c]
        assert lc["chunk_crc32.bin"] == lc["chunk_len.bin"]
        assert (store / c / "chunk_crc32.bin").stat().st_size == lc["chunk_crc32.bin"]
    got = SparseVar3(store).verify()
    assert got == {c: _n_chunks(store, c) for c in meta["contigs"]}
