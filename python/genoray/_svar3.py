"""SVAR3: tiled, appendable, missingness-aware sparse variant store.

Write side only for now (`SparseVar3.from_vcf`); the read API arrives in a
later task, together with the public `genoray.SparseVar3` export and its
SKILL.md section.

Store layout: `docs/superpowers/specs/2026-12-03-svar3-design.md` §6 and
`src/svar3/layout.rs`. `meta.json` (format_version 3) is written last and is
the commit point.
"""

from __future__ import annotations

import shutil
import warnings
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from natsort import natsorted

from genoray import _core
from genoray._pipeline_args import PlanSettings, RegionSpec
from genoray._svar2 import (
    _ensure_bgzipped,
    _ensure_index,
    _normalize_svar2_regions,
    _validate_check_ref,
)
from genoray._utils import detect_memory_budget, parse_memory

if TYPE_CHECKING:
    from collections.abc import Sequence

# Reader knobs not (yet) exposed on `from_vcf`; same values as SVAR2's defaults.
_CHUNK_SIZE = 25_000
_LONG_ALLELE_CAPACITY = 8 * 1024 * 1024


class SparseVar3:
    """An SVAR3 store. Only conversion (`from_vcf`) exists so far."""

    @classmethod
    def from_vcf(
        cls,
        out: str | Path,
        source: str | Path,
        reference: str | Path | None = None,
        *,
        regions: str | tuple[str, int, int] | PathLike | object | None = None,
        samples: str | Sequence[str] | PathLike | None = None,
        ploidy: int = 2,
        tile_size: int = 1_000_000,
        block_size: int = 1024,
        ilen_prefix: bool = False,
        threads: int | None = None,
        overwrite: bool = False,
        check_ref: Literal["e", "x"] = "e",
        progress: bool = False,
        log_level: str | int = "info",
        max_mem: int | str | None = None,
    ) -> int:
        """Convert a bgzipped VCF (`.vcf.gz`/`.vcf.bgz`) or BCF to an SVAR3 store.

        Missing genotypes (`.`) are recorded, so the store's `missingness` is
        `"recorded"`. Returns the number of out-of-scope (symbolic/breakend)
        ALTs dropped; `skip_out_of_scope` is not exposed yet, so this is 0.

        Args:
            out: Store directory to create.
            source: Bgzipped VCF or BCF; indexed (a `.csi` is built if absent).
            reference: FASTA to validate REF against and left-align indels to.
                `None` trusts the input to be normalized already.
            regions: Restrict conversion, as in `SparseVar2.from_vcf`:
                `"chrom:start-end"` is 1-based inclusive; tuple/BED/frame
                inputs are 0-based half-open. Overlapping regions raise.
            samples: Select and reorder samples by name (first occurrence wins).
            ploidy: Haplotypes per sample.
            tile_size: Genomic bin width in bp (spec §5.1).
            block_size: Haplotypes per block; a positive multiple of `ploidy`.
            ilen_prefix: Write the per-(tile, hap) indel-length prefix sidecar.
                Not implemented yet: `True` raises `NotImplementedError`.
            threads: Thread cap; `None` uses every available core.
            overwrite: Replace an existing `out` (it is deleted first).
            check_ref: `"e"` raises on a REF/FASTA mismatch, `"x"` drops the
                record. Ignored without a reference.
            progress: Render live progress.
            log_level: Minimum severity for write-time log lines (see
                `SparseVar2.from_vcf`).
            max_mem: Whole-process byte budget for the concurrency planner, an
                int or a string like `"64GiB"`. `None` detects one (80% of the
                cgroup limit or of total memory), or plans by core count only
                if detection fails.
        """
        from cyvcf2 import VCF as _CyVCF

        from genoray._sample_select import _normalize_samples

        if ilen_prefix:
            raise NotImplementedError("ilen_prefix=True is not implemented yet.")
        if ploidy < 1:
            raise ValueError(f"ploidy must be >= 1, got {ploidy}")
        if tile_size < 1:
            raise ValueError(f"tile_size must be >= 1, got {tile_size}")
        if block_size < 1 or block_size % ploidy != 0:
            raise ValueError(
                f"block_size must be a positive multiple of ploidy ({ploidy}), "
                f"got {block_size}"
            )
        _validate_check_ref(check_ref)

        out = Path(out)
        source = Path(source)
        if out.exists() and not overwrite:
            raise FileExistsError(
                f"Output path {out} already exists. Use overwrite=True to overwrite."
            )

        _ensure_bgzipped(source)
        _ensure_index(source)

        v = _CyVCF(str(source))
        available_samples = list(v.samples)
        selected_samples = (
            available_samples
            if samples is None
            else _normalize_samples(samples, available_samples)
        )
        if not selected_samples:
            raise ValueError("from_vcf requires at least one sample")

        contigs, region_ranges = _resolve_contigs(v, regions)
        if not contigs:
            raise ValueError(f"No variants found in {source}.")

        if max_mem is None:
            try:
                max_mem_bytes = detect_memory_budget()
            except RuntimeError as e:
                warnings.warn(
                    f"could not detect a memory budget ({e}); planning "
                    "concurrency by core count only. Pass max_mem explicitly "
                    "to plan against a byte budget.",
                    stacklevel=2,
                )
                max_mem_bytes = None
        else:
            max_mem_bytes = parse_memory(max_mem)

        # Delete only after every input check passed, so a bad call with
        # overwrite=True leaves the existing store intact.
        if out.exists() or out.is_symlink():
            if out.is_dir() and not out.is_symlink():
                shutil.rmtree(out)
            else:
                out.unlink()
        out.parent.mkdir(parents=True, exist_ok=True)

        from ._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            return _core.run_svar3_conversion(
                vcf_path=str(source),
                reference_path=None if reference is None else str(reference),
                output_dir=str(out),
                regions=RegionSpec(
                    chroms=contigs,
                    samples=selected_samples,
                    region_ranges=region_ranges,
                    regions_overlap="pos",
                ),
                plan=PlanSettings(
                    chunk_size=_CHUNK_SIZE,
                    max_threads=threads,
                    long_allele_capacity=_LONG_ALLELE_CAPACITY,
                    max_mem_bytes=max_mem_bytes,
                ),
                ploidy=ploidy,
                tile_size=tile_size,
                block_size=block_size,
                check_ref=check_ref,
                log_level=level,
                receiver=rx,
            )


def _resolve_contigs(
    v: Any, regions: object
) -> tuple[list[str], list[tuple[str, int, int]]]:
    """Resolve the contigs to convert and the 0-based half-open ranges to read.

    Contigs are those with at least one record (in the requested regions, if
    any), natsorted. Same rules as `SparseVar2.from_vcf`: without `regions`,
    each contig with a known length gets one `[0, len)` range so the reader
    can shard it.
    """
    all_contigs = list(v.seqnames)
    region_ranges = _normalize_svar2_regions(
        regions, all_contigs, merge_overlapping=False
    )
    if region_ranges:
        by_contig: dict[str, list[tuple[int, int]]] = {}
        for chrom, start, end in region_ranges:
            by_contig.setdefault(chrom, []).append((start, end))
        contigs = [
            chrom
            for chrom in natsorted(by_contig)
            if any(
                next(v(f"{chrom}:{s + 1}-{e}"), None) is not None
                for s, e in by_contig[chrom]
            )
        ]
        if not contigs:
            raise ValueError("No variants found in the requested regions.")
        return contigs, [(c, s, e) for c in contigs for s, e in by_contig[c]]

    contigs = [c for c in natsorted(all_contigs) if next(v(c), None) is not None]
    lengths = {
        chrom: int(length)
        for chrom, length in zip(all_contigs, getattr(v, "seqlens", []) or [])
        if length is not None and int(length) > 0
    }
    return contigs, [(c, 0, lengths[c]) for c in contigs if c in lengths]
