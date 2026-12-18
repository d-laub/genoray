"""SVAR3 robustness: single-writer lock, corrupt stores, refusals, regions."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

import numpy as np
import pytest
from vcfixture import Number, Seq, Type, VcfBuilder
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


def test_corrupt_chunk_raises_oserror(store: Path):
    _corrupt_chunks(store)
    sv = SparseVar3(store)
    calls = [
        lambda: sv.decode("chr1", [(0, 10_000)]),
        lambda: sv.decode("chr1", [(0, 10_000)], missing=True),
        lambda: sv.region_counts("chr1", [(0, 10_000)]),
        lambda: sv.call_rate("chr1", [(0, 10_000)]),
        lambda: sv._decode_pairs("chr1", [0], [10_000], [0]),
        lambda: sv.decode("chr1", [(0, 10_000)], haplotypes=[1]),
        lambda: sv.decode("chr1", [(0, 10_000)], regions_overlap="pos"),
        lambda: sv.region_ilen("chr1", [(0, 10_000)]),
        lambda: sv.call_rate("chr1", [(0, 10_000)], regions_overlap="pos"),
    ]
    for call in calls:
        try:
            call()
        except Exception as e:  # must be catchable as an ordinary Exception
            assert isinstance(e, OSError), type(e)
            # The reader's own error naming the chunk row, not the `guard`
            # backstop (which would carry a bare panic message).
            assert "store is corrupt: SVAR3 chunk row" in str(e), str(e)
        else:
            raise AssertionError("expected OSError on a corrupt chunk")


def _hap_index(b: bytes, off: int) -> tuple[int, list[int], list[int], int]:
    """Chunk at `off`'s `hap_index` (src/svar3/chunk.rs): header u32x2
    (offset, len) at byte 56; the section is a 16-byte head (`sc`, `sm`,
    `dv` totals as u32, then their widths as u8, then a zero pad byte) and
    one record per hap of the three entries (`sc_start[h]`, `sm_start[h]`,
    `dv_start[h]`, at those widths), LSB-first with no padding. Entries are
    raw prefix sums (no frame-of-reference base); entry `n_haps` of each
    column is its total, in the head. Returns (record words' byte offset,
    totals, widths, record stride in bits).
    """
    at = off + int.from_bytes(b[off + 56 : off + 60], "little")
    tot = [int.from_bytes(b[at + 4 * k : at + 4 * k + 4], "little") for k in range(3)]
    width = list(b[at + 12 : at + 15])
    return at + 16, tot, width, sum(width)


def _set_entry(b: bytearray, off: int, k: int, h: int, value: int) -> None:
    """Set entry `h` (< n_haps) of `hap_index` column `k` (0 `sc_start`,
    1 `sm_start`, 2 `dv_start`) of the chunk at `off` to `value`."""
    words, _, width, stride = _hap_index(b, off)
    lo = h * stride + sum(width[:k])
    assert 0 <= value < 1 << width[k]
    for j in range(width[k]):
        i = lo + j
        mask = 1 << (i % 8)
        if value >> j & 1:
            b[words + i // 8] |= mask
        else:
            b[words + i // 8] &= ~mask & 0xFF


def _corrupt_hap_run(store: Path, contig: str, row: int, hap: int) -> None:
    """Corrupt block-local `hap` of chunk `row` so reading it fails while the
    chunk still validates.

    Legacy chunk: set `hap`'s end entry (entry `hap + 1`) of a `hap_index`
    column past the column's total, so `hap` and `hap + 1` are corrupt (the
    first sparse column whose width can hold a value above its total).

    Hap-dictionary chunk: set `hap`'s pattern id in every window's id column
    to one above the window's pattern count (where the column is wide enough).
    """
    d = store / contig
    off = int(np.fromfile(d / "chunk_offset.bin", dtype="<u8")[row])
    assert int(np.fromfile(d / "chunk_len.bin", dtype="<u4")[row]) > 0
    b = bytearray((d / "chunks.bin").read_bytes())
    if int.from_bytes(b[off + 4 : off + 8], "little") >> 16 & 1:
        _corrupt_dict_hap(b, off, hap)
        (d / "chunks.bin").write_bytes(bytes(b))
        return
    _, tot, width, _ = _hap_index(b, off)
    for k in range(2):
        if tot[k] + 1 < 1 << width[k]:
            _set_entry(b, off, k, hap + 1, tot[k] + 1)
            (d / "chunks.bin").write_bytes(bytes(b))
            return
    raise AssertionError("chunk has no corruptible hap_index column")


def _corrupt_dict_hap(b: bytearray, off: int, hap: int) -> None:
    """Window-major dictionary chunk at `off` (hap-dictionary spec §5): the
    `hap_index` slot (header byte 56) is a u32 byte-offset table of the
    windows' blocks in the `hap_runs` slot (header byte 64); the header words
    at 32 and 36 hold `(log2_s - 3) << 28` and the data length. A non-empty
    block is `w_ix:6 | w_k:6 | U:w_k | id column (n_haps x w_k) | ...`,
    LSB-first. Set `hap`'s id to `U + 1` wherever that fits `w_k` bits."""
    u32 = lambda at: int.from_bytes(b[at : at + 4], "little")  # noqa: E731
    n_haps = u32(off + 8)
    n_sites = u32(off + 12) + u32(off + 16)
    log2_s = 3 + (u32(off + 32) >> 28)
    n_win = -(-n_sites // (1 << log2_s))
    tab, runs, data = off + u32(off + 56), off + u32(off + 64), u32(off + 36)
    starts = [u32(tab + 4 * k) for k in range(n_win)] + [data]

    def bits(base: int, at: int, width: int) -> int:
        v = int.from_bytes(
            b[base + at // 8 : base + (at + width + 7) // 8 + 1], "little"
        )
        return v >> (at % 8) & ((1 << width) - 1)

    done = 0
    for k in range(n_win):
        if starts[k] == starts[k + 1]:
            continue
        blk = 8 * starts[k]
        w_k = bits(runs, blk + 6, 6)
        u = bits(runs, blk + 12, w_k)
        if u + 1 >= 1 << w_k:
            continue
        at = blk + 12 + w_k + hap * w_k
        for j in range(w_k):
            i = at + j
            if (u + 1) >> j & 1:
                b[runs + i // 8] |= 1 << (i % 8)
            else:
                b[runs + i // 8] &= ~(1 << (i % 8)) & 0xFF
        done += 1
    assert done, "chunk has no corruptible dictionary window"
    assert hap < n_haps


@pytest.mark.parametrize("legacy", [False, True], ids=["auto", "legacy"])
def test_corrupt_hap_run_is_lazy(tmp_path: Path, legacy: bool):
    """Hap runs are validated when read: a corrupt run raises OSError on a
    read of that hap; other haps of the same chunk still decode. `legacy`
    forces the per-haplotype layout (a FORMAT field); the auto store holds
    hap-dictionary chunks."""
    out = tmp_path / "s.svar3"
    # One block holding both samples' 4 haps; chr1 pos 100 is in tile 1.
    SparseVar3.from_vcf(
        out,
        _write(tmp_path, "a", A, dp=legacy),
        tile_size=TILE,
        block_size=4,
        **({"format_fields": ["DP"]} if legacy else {}),
    )
    req = json.loads((out / "meta.json").read_text())["features"]["required"]
    assert ("hap_dict" in req) != legacy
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
        lambda: sv.decode("chr1", reg, haplotypes=[2]),
        lambda: sv.decode("chr1", reg, samples=["b"], regions_overlap="pos"),
        lambda: sv.region_ilen("chr1", reg, samples=["b"]),
        lambda: sv.region_ilen("chr1", reg, haplotypes=[2]),
    ]:
        # `Err(ReadError::Corrupt)`, not the panic backstop: the message names
        # the chunk row. (The quiet panic hook hides panics from stderr, so
        # stderr cannot distinguish the two.)
        with pytest.raises(OSError, match=r"store is corrupt: SVAR3 chunk row \d+"):
            call()
    assert _cells(sv.decode("chr1", reg, samples=["a"])) == want_a
    sv._decode_pairs("chr1", [64], [128], ["a"])
    # Hap selection reads only the selected haps' runs: haps 0 and 1
    # (sample a) still read, though chunk 1 also holds corrupt haps 2 and 3.
    assert _cells(sv.decode("chr1", reg, haplotypes=[0, 1])) == want_a
    sv.region_ilen("chr1", reg, haplotypes=[1, 0])
    # call_rate reads site tables only, never hap runs.
    sv.call_rate("chr1", reg)


def test_corrupt_format_dv_start_is_err(tmp_path: Path):
    """FORMAT `dv_start` inconsistent with a hap's dense row is an `Err`
    (a clear OSError naming the chunk row, not a caught panic) when that hap's
    values are read; other haps still decode with their values."""
    b = (
        VcfBuilder(samples=["a", "b"], contigs=[("chr1", None)])
        .fmt("GT")
        .fmt("DS", Number.ONE, Type.FLOAT)
    )
    b.record("chr1", 100, ref="A", alt=[Seq("C")], gt=["0|1", "0|0"], DS=[[0.5], [0.0]])
    b.record(
        "chr1", 110, ref="G", alt=[Seq("T")], gt=["1|1", "1|1"], DS=[[1.5], [1.75]]
    )
    b.record(
        "chr1", 120, ref="C", alt=[Seq("A")], gt=["0|0", "1|0"], DS=[[0.0], [0.25]]
    )
    b.record(
        "chr1", 130, ref="T", alt=[Seq("G")], gt=["0|0", "0|1"], DS=[[0.0], [0.75]]
    )
    vcf = b.write(tmp_path / "d.vcf.gz", bgzip=True, index=True)
    out = tmp_path / "d.svar3"
    # Site 110 is carrier-dense (all 4 haps), so `dv_start` = 0,1,2,3,4.
    SparseVar3.from_vcf(out, vcf, tile_size=1000, block_size=4, format_fields=["DS"])
    reg = [(0, 1000)]
    want_a = _cells(SparseVar3(out).decode("chr1", reg, samples=["a"]))

    d = out / "chr1"
    assert int(np.fromfile(d / "chunk_len.bin", dtype="<u4")[0]) > 0
    off = int(np.fromfile(d / "chunk_offset.bin", dtype="<u8")[0])
    bts = bytearray((d / "chunks.bin").read_bytes())
    # `dv_start` (column 2 of `hap_index`) is 0, 1, 2, 3 (total 4). Set hap
    # 2's end entry (entry 3) to 2, so haps 2 and 3 disagree with their
    # dense rows (a monotone but wrong prefix sum).
    _, tot, width, _ = _hap_index(bts, off)
    assert tot[2] == 4 and width[2] > 0
    _set_entry(bts, off, 2, 3, 2)
    (d / "chunks.bin").write_bytes(bytes(bts))

    sv = SparseVar3(out, fields=["DS"])
    pat = r"store is corrupt: SVAR3 chunk row \d+"
    with pytest.raises(OSError, match=pat):
        sv.decode("chr1", reg, samples=["b"])
    with pytest.raises(OSError, match=pat):
        sv.decode("chr1", reg)
    assert _cells(sv.decode("chr1", reg, samples=["a"])) == want_a


def test_corrupt_chunk_index_raises_oserror(store: Path):
    (store / "chr1" / "chunk_len.bin").write_bytes(b"\x00")
    with pytest.raises(OSError, match="cannot open contig"):
        SparseVar3(store)._reader("chr1")


def test_unreadable_meta_raises_oserror(store: Path):
    """Valid JSON that the Rust `Meta3` loader rejects: `OSError`, not a
    panic or a bare parse error."""
    meta = json.loads((store / "meta.json").read_text())
    del meta["committed"]
    (store / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(OSError, match="cannot read meta.json"):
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
