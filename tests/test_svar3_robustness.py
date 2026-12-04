"""SVAR3 robustness: single-writer lock, corrupt stores, refusals, regions."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

import numpy as np
import pytest
from genoray import MissingnessUnknownError, SparseVar2, SparseVar3
from genoray import SparseVar3AppendWarning

from tests.test_svar3_append import A, B, BLOCK, TILE, _tree_hashes, _write


@pytest.fixture
def store(tmp_path: Path) -> Path:
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, _write(tmp_path, "a", A), tile_size=TILE, block_size=BLOCK)
    return out


class _Held:
    """Hold an exclusive flock on `store/.lock`, as a concurrent writer would."""

    def __init__(self, store: Path):
        self.fd = os.open(store / ".lock", os.O_RDWR | os.O_CREAT, 0o644)

    def __enter__(self):
        fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)


# --- single writer -----------------------------------------------------------


def test_append_refuses_locked_store(tmp_path: Path, store: Path):
    vb = _write(tmp_path, "b", B)
    sv = SparseVar3(store)
    before = _tree_hashes(store)
    with _Held(store), pytest.warns(SparseVar3AppendWarning):
        with pytest.raises(OSError, match="another process"):
            sv.append(vb)
    assert _tree_hashes(store) == before
    # Released: the append now succeeds.
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(vb)
    assert sv.available_samples == A + B


def test_overwrite_refuses_locked_store(tmp_path: Path, store: Path):
    vb = _write(tmp_path, "b", B)
    before = _tree_hashes(store)
    with _Held(store), pytest.raises(OSError, match="another process"):
        SparseVar3.from_vcf(store, vb, tile_size=TILE, block_size=BLOCK, overwrite=True)
    assert _tree_hashes(store) == before
    assert SparseVar3(store).available_samples == A


def test_readers_do_not_lock(store: Path):
    with _Held(store):
        sv = SparseVar3(store)
        assert sv.region_counts("chr1", [(0, 10_000)]).sum() > 0


# --- corrupt store -------------------------------------------------------------


def _corrupt_chunks(store: Path) -> None:
    p = store / "chr1" / "chunks.bin"
    b = bytearray(p.read_bytes())
    b[:8] = b"XXXXXXXX"
    p.write_bytes(bytes(b))


def test_corrupt_chunk_raises_oserror(store: Path):
    _corrupt_chunks(store)
    sv = SparseVar3(store)
    calls = [
        lambda: sv.decode("chr1", [(0, 10_000)]),
        lambda: sv.decode("chr1", [(0, 10_000)], missing=True),
        lambda: sv.region_counts("chr1", [(0, 10_000)]),
        lambda: sv.call_rate("chr1", [(0, 10_000)]),
        lambda: sv._decode_pairs("chr1", [0], [10_000], [0]),
    ]
    for call in calls:
        try:
            call()
        except Exception as e:  # must be catchable as an ordinary Exception
            assert isinstance(e, OSError), type(e)
            assert "corrupt" in str(e)
        else:
            raise AssertionError("expected OSError on a corrupt chunk")


# --- _decode_pairs(missing=True) on an "unknown" store -----------------------


def test_decode_pairs_missing_refused_on_unknown(tmp_path: Path):
    s2 = tmp_path / "s.svar2"
    SparseVar2.from_vcf(s2, _write(tmp_path, "a", A), no_reference=True)
    s3 = tmp_path / "s3.svar3"
    SparseVar3.from_svar2(s3, s2, tile_size=TILE, block_size=BLOCK)
    sv = SparseVar3(s3)
    assert sv.missingness == "unknown"
    with pytest.raises(MissingnessUnknownError):
        sv._decode_pairs("chr1", [0], [10_000], [0], missing=True)
    # Enforced by the Rust reader too.
    with pytest.raises(ValueError, match="recorded"):
        sv._reader("chr1").decode_pairs([0], [10_000], [0], True)
    with pytest.raises(ValueError, match="recorded"):
        sv._reader("chr1").decode_batch([(0, 10_000)], None, True)
    sv._decode_pairs("chr1", [0], [10_000], [0])  # missing=False still works


# --- misc ----------------------------------------------------------------------


def test_dangling_symlink_out_needs_overwrite(tmp_path: Path):
    va = _write(tmp_path, "a", A)
    out = tmp_path / "link.svar3"
    out.symlink_to(tmp_path / "nowhere")
    with pytest.raises(FileExistsError):
        SparseVar3.from_vcf(out, va, tile_size=TILE, block_size=BLOCK)
    assert out.is_symlink()


def test_svar2_on_svar3_store_is_clear(store: Path):
    with pytest.raises(ValueError, match="SparseVar3"):
        SparseVar2(store)
