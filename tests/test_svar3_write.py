"""SVAR3 writer: `SparseVar3.from_vcf` produces a store whose `meta.json`
(format_version 3) is the commit point and whose append-only per-contig files
match `meta.committed[contig]` byte-for-byte.

`test_meta_written_last` (ruling R2) is a Rust unit test in
`src/svar3/write.rs`: Python cannot inject a failure into the Rust commit.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from genoray._svar3 import SparseVar3

from tests.data.fixtures import biallelic


@pytest.fixture(scope="module")
def vcf_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("svar3_write")
    return biallelic().write(tmp / "biallelic.vcf.gz", bgzip=True, index=True)


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory, vcf_path: Path) -> Path:
    out = tmp_path_factory.mktemp("svar3_store") / "store.svar3"
    SparseVar3.from_vcf(out, vcf_path, tile_size=16, block_size=2)
    return out


def _meta(store: Path) -> dict:
    return json.loads((store / "meta.json").read_text())


def test_meta_fields(store: Path):
    meta = _meta(store)
    assert meta["format_version"] == 3
    assert meta["missingness"] == "recorded"
    assert meta["tile_size"] == 16
    assert meta["block_size"] == 2
    assert meta["ploidy"] == 2
    assert meta["samples"] == ["sample1", "sample2"]
    assert meta["contigs"] == ["chr1", "chr2"]
    assert meta["fields"] == []
    # 2 samples x ploidy 2 = 4 haps at block_size 2 -> 2 blocks, one callset.
    assert len(meta["blocks"]) == 2
    assert all(b == {"callset": 0, "n_haps": 2} for b in meta["blocks"])
    assert len(meta["callsets"]) == 1
    cs = meta["callsets"][0]
    assert cs["first_block"] == 0
    assert cs["n_blocks"] == 2
    assert len(cs["sources"]) == 1


def test_raw_site_list_store_is_refused(store: Path, tmp_path: Path):
    """A pre-release store with raw `pos.bin`/`key.bin` site lists raises a
    clear OSError instead of misreading them."""
    import shutil

    old = tmp_path / "old.svar3"
    shutil.copytree(store, old)
    contig = _meta(old)["contigs"][0]
    for c in ("snp", "indel"):
        d = old / contig / "callsets" / "0" / c
        (d / "sites.bin").unlink()
        (d / "pos.bin").write_bytes(b"")
        (d / "key.bin").write_bytes(b"")
    with pytest.raises(OSError, match="re-convert"):
        SparseVar3(old).decode(contig, [(0, 10)])


def test_layout_files_exist(store: Path):
    meta = _meta(store)
    assert set(meta["committed"]) == set(meta["contigs"])
    for contig in meta["contigs"]:
        cdir = store / contig
        for name in (
            "chunks.bin",
            "chunk_offset.bin",
            "chunk_len.bin",
            "block_ntiles.bin",
            "callsets/0/snp/sites.bin",
            "callsets/0/indel/sites.bin",
            "indel/long_alleles.bin",
            "indel/long_allele_offsets.bin",
        ):
            assert (cdir / name).is_file(), f"{contig}/{name} missing"
        committed = meta["committed"][contig]
        for rel in (
            "chunks.bin",
            "chunk_offset.bin",
            "chunk_len.bin",
            "block_ntiles.bin",
            "indel/long_alleles.bin",
            "indel/long_allele_offsets.bin",
        ):
            assert rel in committed, f"committed[{contig}] lacks {rel}"
        for rel, size in committed.items():
            assert (cdir / rel).stat().st_size == size, f"{contig}/{rel}"
        assert not (cdir / "ilen_prefix.bin").exists()


def test_chunk_index_shape(store: Path):
    """Ragged block-major index (decision 1): every block covers tiles
    0..n_tiles, gaps are empty (len 0) entries, offsets are 8-aligned."""
    import numpy as np

    meta = _meta(store)
    tile_size = meta["tile_size"]
    n_blocks = len(meta["blocks"])
    for contig in meta["contigs"]:
        cdir = store / contig
        ntiles = np.fromfile(cdir / "block_ntiles.bin", dtype="<u4")
        offs = np.fromfile(cdir / "chunk_offset.bin", dtype="<u8")
        lens = np.fromfile(cdir / "chunk_len.bin", dtype="<u4")
        assert ntiles.shape == (n_blocks,)
        # Last record is at 0-based 81264 (VCF POS 81265).
        assert (ntiles == 81264 // tile_size + 1).all()
        assert offs.shape == lens.shape == (int(ntiles.sum()),)
        assert (offs % 8 == 0).all()
        assert (lens % 8 == 0).all()
        nonempty = lens > 0
        assert nonempty.any()
        chunks = (cdir / "chunks.bin").read_bytes()
        assert int(lens.sum()) == len(chunks)
        for o, n in zip(offs[nonempty], lens[nonempty]):
            assert chunks[int(o) : int(o) + 4] == b"SV3C"


def test_overwrite_guard(store: Path, vcf_path: Path):
    with pytest.raises(FileExistsError):
        SparseVar3.from_vcf(store, vcf_path, tile_size=16, block_size=2)


def test_overwrite_replaces(tmp_path: Path, vcf_path: Path):
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, vcf_path, tile_size=16, block_size=2)
    first = _meta(out)
    SparseVar3.from_vcf(out, vcf_path, tile_size=16, block_size=4, overwrite=True)
    second = _meta(out)
    assert first["block_size"] == 2 and second["block_size"] == 4
    assert len(second["blocks"]) == 1
    for contig, committed in second["committed"].items():
        for rel, size in committed.items():
            assert (out / contig / rel).stat().st_size == size


def test_overwrite_keeps_store_when_validation_fails(tmp_path: Path, vcf_path: Path):
    out = tmp_path / "s.svar3"
    SparseVar3.from_vcf(out, vcf_path, tile_size=16, block_size=2)
    before = _meta(out)
    with pytest.raises(ValueError, match="not found"):
        SparseVar3.from_vcf(
            out, vcf_path, tile_size=16, block_size=2, samples=["nope"], overwrite=True
        )
    assert _meta(out) == before


def test_block_size_must_be_multiple_of_ploidy(tmp_path: Path, vcf_path: Path):
    with pytest.raises(ValueError, match="block_size"):
        SparseVar3.from_vcf(tmp_path / "s.svar3", vcf_path, block_size=3)
