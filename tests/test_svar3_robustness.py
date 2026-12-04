"""SVAR3 robustness: single-writer lock, corrupt stores, refusals, regions."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

import numpy as np
import pytest
from genoray import MissingnessUnknownError, SparseVar2, SparseVar3
from genoray import SparseVar3AppendWarning

from tests.test_svar3_append import A, B, BLOCK, TILE, _cells, _tree_hashes, _write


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


def test_corrupt_chunk_raises_oserror(store: Path, capfd):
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
    # An error result, not a Rust panic: no panic message on stderr.
    assert "panicked" not in capfd.readouterr().err


def _corrupt_hap_run(store: Path, contig: str, row: int, hap: int) -> None:
    """Set block-local `hap`'s end entry in chunk `row`'s `hap_index` to all
    ones, past the column's total (so `hap` and `hap + 1` are corrupt).

    Layout (src/svar3/chunk.rs): header u32x2 `hap_index` (offset, len) at
    byte 48; it holds two packed columns (`sc_start`, `sm_start`) of
    `n_haps + 1` prefix sums, each a 16-byte header (`base u32, width u8,
    pad[3], len u32, pad[4]`) then LSB-first u64 words. Entry `hap + 1` is
    `hap`'s end. The first column whose all-ones entry exceeds its total is
    used.
    """
    d = store / contig
    off = int(np.fromfile(d / "chunk_offset.bin", dtype="<u8")[row])
    assert int(np.fromfile(d / "chunk_len.bin", dtype="<u4")[row]) > 0
    b = bytearray((d / "chunks.bin").read_bytes())
    at = off + int.from_bytes(b[off + 48 : off + 52], "little")
    for _ in range(2):
        width, n = b[at + 4], int.from_bytes(b[at + 8 : at + 12], "little")
        words = at + 16
        bits = int.from_bytes(b[words : words + (n * width + 63) // 64 * 8], "little")
        total = (bits >> ((n - 1) * width)) & ((1 << width) - 1)
        if width and total < (1 << width) - 1:
            for i in range((hap + 1) * width, (hap + 2) * width):
                b[words + i // 8] |= 1 << (i % 8)
            (d / "chunks.bin").write_bytes(bytes(b))
            return
        at = words + (n * width + 63) // 64 * 8
    raise AssertionError("chunk has no corruptible hap_index column")


def test_corrupt_hap_run_is_lazy(tmp_path: Path, capfd):
    """Hap runs are validated when read: a corrupt run raises OSError on a
    read of that hap; other haps of the same chunk still decode."""
    out = tmp_path / "s.svar3"
    # One block holding both samples' 4 haps; chr1 pos 100 is in tile 1.
    SparseVar3.from_vcf(out, _write(tmp_path, "a", A), tile_size=TILE, block_size=4)
    reg = [(64, 128)]
    sv = SparseVar3(out)
    want_a = _cells(sv.decode("chr1", reg, samples=["a"]))
    assert any(want_a), "sample a needs a call in the region"
    _corrupt_hap_run(out, "chr1", row=1, hap=2)  # sample b, ploid 0

    sv = SparseVar3(out)
    for call in [
        lambda: sv.decode("chr1", reg, samples=["b"]),
        lambda: sv.decode("chr1", reg),
        lambda: sv.region_counts("chr1", reg, samples=["b"]),
        lambda: sv._decode_pairs("chr1", [64], [128], ["b"]),
    ]:
        with pytest.raises(OSError, match="store is corrupt"):
            call()
    assert _cells(sv.decode("chr1", reg, samples=["a"])) == want_a
    sv._decode_pairs("chr1", [64], [128], ["a"])
    # call_rate reads site tables only, never hap runs.
    sv.call_rate("chr1", reg)
    # Corruption is an error result, not a Rust panic: nothing on stderr.
    assert "panicked" not in capfd.readouterr().err


def test_corrupt_meta_raises_oserror(store: Path):
    (store / "chr1" / "chunk_len.bin").write_bytes(b"\x00")
    with pytest.raises(OSError):
        SparseVar3(store)._reader("chr1")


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


# --- merge_overlapping ---------------------------------------------------------

_OVERLAP = [("chr1", 0, 200), ("chr1", 120, 400)]


def test_overlap_error_names_a_real_argument(tmp_path: Path):
    va = _write(tmp_path, "a", A)
    with pytest.raises(ValueError, match="merge_overlapping=True"):
        SparseVar3.from_vcf(tmp_path / "x", va, regions=_OVERLAP)


@pytest.mark.parametrize("writer", ["vcf", "vcf_list", "svar2"])
def test_merge_overlapping(tmp_path: Path, writer: str):
    va = _write(tmp_path, "a", A[:1])  # single-sample: valid for from_vcf_list
    out = tmp_path / "m.svar3"
    kw = {"tile_size": TILE, "block_size": BLOCK, "regions": _OVERLAP}
    if writer == "vcf":
        SparseVar3.from_vcf(out, va, merge_overlapping=True, **kw)
    elif writer == "vcf_list":
        SparseVar3.from_vcf_list(out, [va], merge_overlapping=True, **kw)
    else:
        s2 = tmp_path / "s.svar2"
        SparseVar2.from_vcf(s2, va, no_reference=True)
        SparseVar3.from_svar2(out, s2, merge_overlapping=True, **kw)
    ref = tmp_path / "ref.svar3"
    SparseVar3.from_vcf(
        ref, va, tile_size=TILE, block_size=BLOCK, regions=[("chr1", 0, 400)]
    )
    got = SparseVar3(out).region_counts("chr1", [(0, 10_000)])
    want = SparseVar3(ref).region_counts("chr1", [(0, 10_000)])
    np.testing.assert_array_equal(got, want)


def test_append_merge_overlapping(tmp_path: Path, store: Path):
    vb = _write(tmp_path, "b", B)
    sv = SparseVar3(store)
    with pytest.warns(SparseVar3AppendWarning), pytest.raises(ValueError):
        sv.append(vb, regions=_OVERLAP)
    with pytest.warns(SparseVar3AppendWarning):
        sv.append(vb, regions=_OVERLAP, merge_overlapping=True)
    assert sv.available_samples == A + B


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
