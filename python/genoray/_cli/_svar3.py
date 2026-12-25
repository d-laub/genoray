"""SVAR3 commands: `write svar3`, `view svar3`, `append`, `compress svar3`, `decompress svar3`.

`write svar3` takes {vcf,vcf-list,pgen,svar1,svar2}. `concat` and `split`
(in `__main__`) detect SVAR3 stores.

Options mirror the `SparseVar3.from_*` / `append` / `write_view` keywords;
region, sample and field flags are spelled as the SVAR2 commands'.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from cyclopts import App, Parameter, validators

from genoray._logging import parse_log_level


def _validate_log_level(_type: Any, value: str) -> None:
    parse_log_level(value)


Regions = Annotated[str | None, Parameter(name=["--regions", "-r"])]
RegionsFile = Annotated[
    Path | None,
    Parameter(
        name=["--regions-file", "-R"],
        validator=validators.Path(exists=True, dir_okay=False, file_okay=True),
    ),
]
Samples = Annotated[str | None, Parameter(name=["--samples", "-s"])]
SamplesFile = Annotated[
    Path | None,
    Parameter(
        name=["--samples-file", "-S"],
        validator=validators.Path(exists=True, dir_okay=False, file_okay=True),
    ),
]
Fields = Annotated[list[str] | None, Parameter(name=["--fields", "-f"])]
Threads = Annotated[int | None, Parameter(name=["--threads", "-@"])]
MaxMem = Annotated[str | None, Parameter(name="--max-mem")]
CheckRef = Annotated[Literal["e", "x"], Parameter(name="--check-ref")]
SkipOutOfScope = Annotated[
    bool, Parameter(name="--skip-symbolics-and-breakends", negative="")
]
Progress = Annotated[bool, Parameter(name="--progress", negative="--no-progress")]
LogLevel = Annotated[str, Parameter(name="--log-level", validator=_validate_log_level)]
TileSize = Annotated[int, Parameter(name="--tile-size")]
BlockSize = Annotated[int, Parameter(name="--block-size")]
IlenPrefix = Annotated[bool, Parameter(name="--ilen-prefix", negative="")]
StoreDir = Annotated[
    Path,
    Parameter(validator=validators.Path(exists=True, dir_okay=True, file_okay=False)),
]

svar3_write = App(
    name="svar3",
    help="Convert a VCF, VCF list, PGEN, SVAR1 or SVAR2 store to an SVAR3 store.",
)


def _regions_samples(
    regions: str | None,
    regions_file: Path | None,
    samples: str | None,
    samples_file: Path | None,
):
    from .__main__ import _resolve_regions_samples

    return _resolve_regions_samples(
        regions=regions,
        regions_file=regions_file,
        samples=samples,
        samples_file=samples_file,
    )


def _vcf_fields(fields: list[str] | None) -> tuple[list[str], list[str]]:
    from genoray._svar2_fields import _parse_cli_field_specs

    return _parse_cli_field_specs(fields) if fields else ([], [])


def _report_dropped(skipped: bool, dropped: int) -> None:
    if skipped:
        print(f"Dropped {dropped} out-of-scope (symbolic/breakend) ALT alleles.")


@svar3_write.command(name="vcf")
def write_svar3_vcf(
    source: Path,
    out: Path,
    *,
    reference: Annotated[Path | None, Parameter(name="--reference")] = None,
    regions: Regions = None,
    regions_file: RegionsFile = None,
    samples: Samples = None,
    samples_file: SamplesFile = None,
    fields: Fields = None,
    merge_overlapping: bool = False,
    ploidy: int = 2,
    tile_size: TileSize = 1_000_000,
    block_size: BlockSize = 1024,
    ilen_prefix: IlenPrefix = False,
    threads: Threads = None,
    max_mem: MaxMem = None,
    overwrite: bool = False,
    check_ref: CheckRef = "e",
    skip_symbolics_and_breakends: SkipOutOfScope = False,
    progress: Progress = False,
    log_level: LogLevel = "info",
) -> None:
    """Convert a bgzipped VCF or BCF to an SVAR3 store (`SparseVar3.from_vcf`).

    No-calls are recorded (``missingness = "recorded"``). A directory or a
    manifest of single-sample files is converted as ``write svar3 vcf-list``.

    Args:
        source: A bgzipped VCF (``.vcf.gz``/``.vcf.bgz``) or BCF (auto-indexed),
            or a directory/manifest of single-sample VCFs/BCFs.
        out: The output SVAR3 directory.
        reference: Reference FASTA (with ``.fai``): REF is checked and indels
            are left-aligned. Without it the input is trusted as normalized.
        regions: Inline region(s): ``chrom:start-end`` (1-based inclusive) or a
            comma-separated list. Mutually exclusive with --regions-file.
        regions_file: BED file (0-based half-open) of regions.
        samples: Comma-separated sample names to keep (single-file input only).
        samples_file: File of sample names, one per line.
        fields: INFO/FORMAT fields to store, e.g. ``-f INFO/AF -f FORMAT/DP``
            (``FMT/`` also accepted). Default: genotypes only.
        merge_overlapping: Merge overlapping regions instead of raising.
        ploidy: Ploidy of the samples.
        tile_size: Bases per tile (chunk-index row).
        block_size: Haplotypes per block (a multiple of the ploidy).
        ilen_prefix: Also write the per-haplotype indel-length prefix sidecar.
        threads: Threads (default: all CPUs).
        max_mem: Memory budget, e.g. ``8g`` (default: detected).
        overwrite: Replace an existing output directory.
        check_ref: With --reference: ``e`` (default) aborts on a REF/FASTA
            mismatch, ``x`` drops the record.
        skip_symbolics_and_breakends: Drop symbolic (``<DEL>``, ``<INS>``, ...)
            and breakend ALTs instead of erroring; SVAR3 cannot store either.
        progress: Show live write progress.
        log_level: ``off``, ``critical``, ``error``, ``warning``, ``info``
            (default) or ``debug``, or a ``logging`` integer.
    """
    from genoray import SparseVar3
    from genoray._utils import is_bgzf_vcf

    regions_arg, samples_arg = _regions_samples(
        regions, regions_file, samples, samples_file
    )
    info, fmt = _vcf_fields(fields)
    common: dict[str, Any] = dict(
        regions=regions_arg,
        merge_overlapping=merge_overlapping,
        ploidy=ploidy,
        tile_size=tile_size,
        block_size=block_size,
        ilen_prefix=ilen_prefix,
        threads=threads,
        overwrite=overwrite,
        check_ref=check_ref,
        skip_out_of_scope=skip_symbolics_and_breakends,
        progress=progress,
        log_level=log_level,
        max_mem=max_mem,
        info_fields=info,
        format_fields=fmt,
    )
    if source.is_file() and (is_bgzf_vcf(source) or source.suffix == ".bcf"):
        dropped = SparseVar3.from_vcf(
            out, source, reference, samples=samples_arg, **common
        )
    else:
        if samples_arg is not None:
            raise ValueError(
                "--samples is not supported for multi-file (vcf-list) input; "
                "each input file contributes its own sample."
            )
        dropped = SparseVar3.from_vcf_list(out, source, reference, **common)
    _report_dropped(skip_symbolics_and_breakends, dropped)


@svar3_write.command(name="vcf-list")
def write_svar3_vcf_list(
    sources: list[Path],
    out: Annotated[Path, Parameter(name=["--out", "-o"])],
    *,
    reference: Annotated[Path | None, Parameter(name="--reference")] = None,
    regions: Regions = None,
    regions_file: RegionsFile = None,
    fields: Fields = None,
    merge_overlapping: bool = False,
    ploidy: int = 2,
    tile_size: TileSize = 1_000_000,
    block_size: BlockSize = 1024,
    ilen_prefix: IlenPrefix = False,
    threads: Threads = None,
    max_mem: MaxMem = None,
    overwrite: bool = False,
    check_ref: CheckRef = "e",
    skip_symbolics_and_breakends: SkipOutOfScope = False,
    progress: Progress = False,
    log_level: LogLevel = "info",
) -> None:
    """Convert single-sample VCFs/BCFs to one SVAR3 store (`SparseVar3.from_vcf_list`).

    Args:
        sources: The single-sample files, or one directory or manifest of them.
        out: The output SVAR3 directory.
        reference: As ``write svar3 vcf``.
        regions: As ``write svar3 vcf``.
        regions_file: As ``write svar3 vcf``.
        fields: As ``write svar3 vcf``.
        merge_overlapping: As ``write svar3 vcf``.
        ploidy: As ``write svar3 vcf``.
        tile_size: As ``write svar3 vcf``.
        block_size: As ``write svar3 vcf``.
        ilen_prefix: As ``write svar3 vcf``.
        threads: As ``write svar3 vcf``.
        max_mem: As ``write svar3 vcf``.
        overwrite: As ``write svar3 vcf``.
        check_ref: As ``write svar3 vcf``.
        skip_symbolics_and_breakends: As ``write svar3 vcf``.
        progress: As ``write svar3 vcf``.
        log_level: As ``write svar3 vcf``.
    """
    from genoray import SparseVar3

    regions_arg, _ = _regions_samples(regions, regions_file, None, None)
    info, fmt = _vcf_fields(fields)
    dropped = SparseVar3.from_vcf_list(
        out,
        sources[0] if len(sources) == 1 else sources,
        reference,
        regions=regions_arg,
        merge_overlapping=merge_overlapping,
        ploidy=ploidy,
        tile_size=tile_size,
        block_size=block_size,
        ilen_prefix=ilen_prefix,
        threads=threads,
        overwrite=overwrite,
        check_ref=check_ref,
        skip_out_of_scope=skip_symbolics_and_breakends,
        progress=progress,
        log_level=log_level,
        max_mem=max_mem,
        info_fields=info,
        format_fields=fmt,
    )
    _report_dropped(skip_symbolics_and_breakends, dropped)


def _dosage_specs(dosages: list[str] | None):
    from genoray import DosageField

    if not dosages:
        return None
    out = []
    for entry in dosages:
        name, sep, src = entry.partition("=")
        if not sep or not name or not src:
            raise ValueError(
                f"--dosages must be NAME=self or NAME=/path.pgen, got {entry!r}"
            )
        out.append(DosageField(name=name, source=src))
    return out


@svar3_write.command(name="pgen")
def write_svar3_pgen(
    source: Path,
    out: Path,
    *,
    reference: Annotated[Path | None, Parameter(name="--reference")] = None,
    regions: Regions = None,
    regions_file: RegionsFile = None,
    samples: Samples = None,
    samples_file: SamplesFile = None,
    dosages: Annotated[list[str] | None, Parameter(name="--dosages")] = None,
    merge_overlapping: bool = False,
    tile_size: TileSize = 1_000_000,
    block_size: BlockSize = 1024,
    ilen_prefix: IlenPrefix = False,
    threads: Threads = None,
    max_mem: MaxMem = None,
    overwrite: bool = False,
    check_ref: CheckRef = "e",
    skip_symbolics_and_breakends: SkipOutOfScope = False,
    progress: Progress = False,
    log_level: LogLevel = "info",
) -> None:
    """Convert a PLINK2 PGEN to an SVAR3 store (`SparseVar3.from_pgen`).

    Args:
        source: The ``.pgen`` (with its ``.pvar``/``.psam``).
        out: The output SVAR3 directory.
        reference: As ``write svar3 vcf``.
        regions: As ``write svar3 vcf``.
        regions_file: As ``write svar3 vcf``.
        samples: As ``write svar3 vcf``.
        samples_file: As ``write svar3 vcf``.
        dosages: Dosage FORMAT fields, ``NAME=self`` (the hardcall PGEN's
            dosages) or ``NAME=/path.pgen``; repeatable.
        merge_overlapping: As ``write svar3 vcf``.
        tile_size: As ``write svar3 vcf``.
        block_size: As ``write svar3 vcf``.
        ilen_prefix: As ``write svar3 vcf``.
        threads: As ``write svar3 vcf``.
        max_mem: As ``write svar3 vcf``.
        overwrite: As ``write svar3 vcf``.
        check_ref: As ``write svar3 vcf``.
        skip_symbolics_and_breakends: As ``write svar3 vcf``.
        progress: As ``write svar3 vcf``.
        log_level: As ``write svar3 vcf``.
    """
    from genoray import SparseVar3

    regions_arg, samples_arg = _regions_samples(
        regions, regions_file, samples, samples_file
    )
    dropped = SparseVar3.from_pgen(
        out,
        source,
        reference,
        regions=regions_arg,
        merge_overlapping=merge_overlapping,
        samples=samples_arg,
        dosages=_dosage_specs(dosages),
        tile_size=tile_size,
        block_size=block_size,
        ilen_prefix=ilen_prefix,
        threads=threads,
        overwrite=overwrite,
        check_ref=check_ref,
        skip_out_of_scope=skip_symbolics_and_breakends,
        progress=progress,
        log_level=log_level,
        max_mem=max_mem,
    )
    _report_dropped(skip_symbolics_and_breakends, dropped)


@svar3_write.command(name="svar2")
def write_svar3_svar2(
    source: StoreDir,
    out: Path,
    *,
    regions: Regions = None,
    regions_file: RegionsFile = None,
    samples: Samples = None,
    samples_file: SamplesFile = None,
    fields: Fields = None,
    merge_overlapping: bool = False,
    tile_size: TileSize = 1_000_000,
    block_size: BlockSize = 1024,
    ilen_prefix: IlenPrefix = False,
    threads: Threads = None,
    max_mem: MaxMem = None,
    overwrite: bool = False,
    progress: Progress = False,
    log_level: LogLevel = "info",
) -> None:
    """Convert an SVAR2 store to SVAR3 (`SparseVar3.from_svar2`).

    SVAR2 records no no-calls, so the store's missingness is ``unknown``.

    Args:
        source: The SVAR2 directory.
        out: The output SVAR3 directory.
        regions: As ``write svar3 vcf`` (a record is kept iff its POS is in a
            region).
        regions_file: As ``write svar3 vcf``.
        samples: As ``write svar3 vcf``.
        samples_file: As ``write svar3 vcf``.
        fields: Stored SVAR2 fields to carry (``available_fields`` keys);
            default: every stored field.
        merge_overlapping: As ``write svar3 vcf``.
        tile_size: As ``write svar3 vcf``.
        block_size: As ``write svar3 vcf``.
        ilen_prefix: As ``write svar3 vcf``.
        threads: As ``write svar3 vcf``.
        max_mem: As ``write svar3 vcf``.
        overwrite: As ``write svar3 vcf``.
        progress: As ``write svar3 vcf``.
        log_level: As ``write svar3 vcf``.
    """
    from genoray import SparseVar3

    regions_arg, samples_arg = _regions_samples(
        regions, regions_file, samples, samples_file
    )
    SparseVar3.from_svar2(
        out,
        source,
        regions=regions_arg,
        merge_overlapping=merge_overlapping,
        samples=samples_arg,
        fields=fields,
        tile_size=tile_size,
        block_size=block_size,
        ilen_prefix=ilen_prefix,
        threads=threads,
        max_mem=max_mem,
        overwrite=overwrite,
        progress=progress,
        log_level=log_level,
    )


@svar3_write.command(name="svar1")
def write_svar3_svar1(
    source: StoreDir,
    out: Path,
    *,
    reference: Annotated[Path | None, Parameter(name="--reference")] = None,
    regions: Regions = None,
    regions_file: RegionsFile = None,
    samples: Samples = None,
    samples_file: SamplesFile = None,
    fields: Fields = None,
    merge_overlapping: bool = False,
    tile_size: TileSize = 1_000_000,
    block_size: BlockSize = 1024,
    ilen_prefix: IlenPrefix = False,
    threads: Threads = None,
    overwrite: bool = False,
    check_ref: CheckRef = "e",
    progress: Progress = False,
    log_level: LogLevel = "info",
) -> None:
    """Convert an SVAR1 store to SVAR3 (`SparseVar3.from_svar1`).

    SVAR1 records no no-calls, so the store's missingness is ``unknown``.

    Args:
        source: The SVAR1 directory.
        out: The output SVAR3 directory.
        reference: As ``write svar3 vcf``.
        regions: As ``write svar3 vcf``.
        regions_file: As ``write svar3 vcf``.
        samples: As ``write svar3 vcf``.
        samples_file: As ``write svar3 vcf``.
        fields: SVAR1 FORMAT fields to carry; default: every stored field.
        merge_overlapping: As ``write svar3 vcf``.
        tile_size: As ``write svar3 vcf``.
        block_size: As ``write svar3 vcf``.
        ilen_prefix: As ``write svar3 vcf``.
        threads: As ``write svar3 vcf``.
        overwrite: As ``write svar3 vcf``.
        check_ref: As ``write svar3 vcf``.
        progress: As ``write svar3 vcf``.
        log_level: As ``write svar3 vcf``.
    """
    from genoray import SparseVar3

    regions_arg, samples_arg = _regions_samples(
        regions, regions_file, samples, samples_file
    )
    SparseVar3.from_svar1(
        out,
        source,
        reference,
        regions=regions_arg,
        merge_overlapping=merge_overlapping,
        samples=samples_arg,
        fields=fields,
        tile_size=tile_size,
        block_size=block_size,
        ilen_prefix=ilen_prefix,
        threads=threads,
        overwrite=overwrite,
        check_ref=check_ref,
        progress=progress,
        log_level=log_level,
    )


def append(
    store: StoreDir,
    source: Path,
    *,
    source_type: Literal["vcf", "vcf-list", "pgen"] = "vcf",
    reference: Annotated[Path | None, Parameter(name="--reference")] = None,
    regions: Regions = None,
    regions_file: RegionsFile = None,
    samples: Samples = None,
    samples_file: SamplesFile = None,
    fields: Fields = None,
    dosages: Annotated[list[str] | None, Parameter(name="--dosages")] = None,
    merge_overlapping: bool = False,
    threads: Threads = None,
    max_mem: MaxMem = None,
    check_ref: CheckRef = "e",
    skip_symbolics_and_breakends: SkipOutOfScope = False,
    progress: Progress = False,
    log_level: LogLevel = "info",
) -> None:
    """Add new samples to an SVAR3 store as a new callset (`SparseVar3.append`).

    Sites called in only one callset read as unknown for the other callsets'
    samples; re-convert jointly called data instead when you can. Tile size,
    block size, ploidy and the ilen prefix come from the store.

    Args:
        store: The SVAR3 directory to append to (``missingness`` recorded).
        source: The new samples' VCF/BCF, VCF directory/manifest, or PGEN.
        source_type: ``vcf``, ``vcf-list`` or ``pgen``.
        reference: As ``write svar3 vcf``.
        regions: As ``write svar3 vcf``.
        regions_file: As ``write svar3 vcf``.
        samples: As ``write svar3 vcf`` (not for ``vcf-list``).
        samples_file: As ``write svar3 vcf``.
        fields: As ``write svar3 vcf``; must equal the store's fields.
        dosages: As ``write svar3 pgen`` (``pgen`` only).
        merge_overlapping: As ``write svar3 vcf``.
        threads: As ``write svar3 vcf``.
        max_mem: As ``write svar3 vcf``.
        check_ref: As ``write svar3 vcf``.
        skip_symbolics_and_breakends: As ``write svar3 vcf``.
        progress: As ``write svar3 vcf``.
        log_level: As ``write svar3 vcf``.
    """
    import warnings

    from genoray import SparseVar3, SparseVar3AppendWarning

    regions_arg, samples_arg = _regions_samples(
        regions, regions_file, samples, samples_file
    )
    kw: dict[str, Any] = dict(
        regions=regions_arg,
        merge_overlapping=merge_overlapping,
        threads=threads,
        check_ref=check_ref,
        skip_out_of_scope=skip_symbolics_and_breakends,
        progress=progress,
        log_level=log_level,
        max_mem=max_mem,
    )
    if source_type == "pgen":
        if fields:
            raise ValueError("--fields is not supported for pgen; use --dosages")
        kw.update(samples=samples_arg, dosages=_dosage_specs(dosages))
    else:
        if dosages:
            raise ValueError("--dosages is only supported for pgen")
        info, fmt = _vcf_fields(fields)
        kw.update(info_fields=info, format_fields=fmt)
        if source_type == "vcf":
            kw["samples"] = samples_arg
        elif samples_arg is not None:
            raise ValueError("--samples is not supported for vcf-list input")
    sv = SparseVar3(store)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SparseVar3AppendWarning)
        dropped = sv.append(
            source,
            reference,
            source_type="vcf_list" if source_type == "vcf-list" else source_type,
            **kw,
        )
    _report_dropped(skip_symbolics_and_breakends, dropped)


def compress_svar3(
    source: StoreDir,
    out: Path,
    *,
    codecs: Annotated[list[Literal["Z", "H"]], Parameter(name="--codec")] = [  # noqa: B006
        "Z",
        "H",
    ],
    level: Annotated[int, Parameter(name="--level")] = 19,
    overwrite: bool = False,
    threads: Threads = None,
) -> None:
    """Write a cold (compressed) copy of an SVAR3 store (`SparseVar3.compress`).

    Each chunk keeps the smallest of its hot bytes and its encoding under
    every --codec; site lists are compressed. The output reads like the
    source but needs a genoray that knows the ``cold_chunks`` format feature.

    Args:
        source: The SVAR3 directory.
        out: The output SVAR3 directory.
        codecs: Codec to try, repeatable: ``Z`` (zstd) or ``H`` (per-haplotype
            call lists). Default: both.
        level: zstd level.
        overwrite: Replace an existing output directory.
        threads: Threads (default: all CPUs).
    """
    from genoray import SparseVar3

    SparseVar3(source).compress(
        out, codecs=codecs, level=level, overwrite=overwrite, threads=threads
    )


def decompress_svar3(
    source: StoreDir,
    out: Path,
    *,
    overwrite: bool = False,
    threads: Threads = None,
) -> None:
    """Write a hot copy of a cold SVAR3 store (`SparseVar3.decompress`).

    Args:
        source: The cold SVAR3 directory.
        out: The output SVAR3 directory.
        overwrite: Replace an existing output directory.
        threads: Threads (default: all CPUs).
    """
    from genoray import SparseVar3

    SparseVar3(source).decompress(out, overwrite=overwrite, threads=threads)


def view_svar3(
    source: StoreDir,
    out: Path,
    *,
    regions: Regions = None,
    regions_file: RegionsFile = None,
    samples: Samples = None,
    samples_file: SamplesFile = None,
    fields: Fields = None,
    merge_overlapping: bool = False,
    regions_overlap: Literal["pos", "variant"] = "pos",
    call_filter: Annotated[str | None, Parameter(name="--call-filter")] = None,
    call_filter_drop_missing: Annotated[
        bool, Parameter(name="--call-filter-drop-missing", negative="")
    ] = False,
    drop_empty_sites: Annotated[
        bool, Parameter(name="--drop-empty-sites", negative="")
    ] = False,
    overwrite: bool = False,
    threads: Threads = None,
    progress: Progress = False,
    log_level: LogLevel = "info",
) -> None:
    """Write a region/sample subset of an SVAR3 store (`SparseVar3.write_view`).

    At least one of --regions/--regions-file or --samples/--samples-file is
    required; the omitted side means all samples or whole contigs. The view
    keeps the store's tile/block size, missingness and callset structure.
    By default a site with no carrier left among the kept samples stays
    listed (hom-ref or missing for them); --drop-empty-sites removes the
    sites that are hom-ref for every kept sample.

    --call-filter does NOT drop failing calls as the SVAR2 ``view`` does: on a
    store with recorded missingness a failing call becomes MISSING (the site
    stays listed and its call rate drops); on a store with unknown
    missingness it is dropped (reads as reference).

    Args:
        source: The SVAR3 directory.
        out: The output SVAR3 directory.
        regions: As ``write svar3 vcf``.
        regions_file: As ``write svar3 vcf``.
        samples: As ``write svar3 vcf``.
        samples_file: As ``write svar3 vcf``.
        fields: Stored fields to carry (``available_fields`` keys, e.g.
            ``-f AF -f DP``). Default: genotypes only.
        merge_overlapping: As ``write svar3 vcf``.
        regions_overlap: ``pos`` (default: a site's POS is in a region) or
            ``variant`` (its span overlaps one).
        call_filter: Call-level filter ``FIELD OP VALUE`` over a stored
            FORMAT field, e.g. ``"DP>=10"`` (OP: < <= > >= == !=; every
            sample). A carrier call that fails is NOT removed as in SVAR2:
            with recorded missingness it becomes a MISSING call (site stays
            listed, call rate drops); with unknown missingness it is dropped
            (reads as reference). Calls with a missing value are kept unless
            --call-filter-drop-missing.
        call_filter_drop_missing: Filter calls whose --call-filter field
            value is missing (default: keep them).
        drop_empty_sites: Drop every site at which no kept haplotype of any
            callset has an ALT or MISSING call (after --call-filter), i.e.
            hom-ref for all kept samples (and listed by every callset).
            Lossless for genotypes; call rate
            no longer reports the dropped sites. Default: keep.
        overwrite: Replace an existing output directory.
        threads: Threads (default: all CPUs).
        progress: Show per-contig progress.
        log_level: As ``write svar3 vcf``.
    """
    from genoray import SparseVar3

    if (
        regions is None
        and regions_file is None
        and samples is None
        and samples_file is None
    ):
        raise ValueError(
            "at least one of --regions/--regions-file or --samples/--samples-file is required"
        )
    regions_arg, samples_arg = _regions_samples(
        regions, regions_file, samples, samples_file
    )
    sv = SparseVar3(source)
    if regions_arg is None:
        # POS is i32: [0, i32::MAX) spans a contig.
        regions_arg = [(c, 0, 2**31 - 1) for c in sv.contigs]
    if samples_arg is None:
        samples_arg = list(sv.available_samples)
    cf = None
    if call_filter is not None:
        cf = _parse_call_filter(call_filter, keep_missing=not call_filter_drop_missing)
    elif call_filter_drop_missing:
        raise ValueError("--call-filter-drop-missing needs --call-filter")
    sv.write_view(
        regions_arg,
        samples_arg,
        out,
        fields=fields,
        merge_overlapping=merge_overlapping,
        regions_overlap=regions_overlap,
        call_filter=cf,
        drop_empty_sites=drop_empty_sites,
        overwrite=overwrite,
        threads=threads,
        progress=progress,
        log_level=log_level,
    )


def _parse_call_filter(expr: str, *, keep_missing: bool) -> Any:
    """``FIELD OP VALUE`` (e.g. ``DP>=10``) as a :class:`~genoray.CallFilter`."""
    import re

    from genoray import CallFilter

    import math

    m = re.fullmatch(r"\s*([^<>=!\s]+)\s*([<>=!]+)\s*(\S+)\s*", expr)
    if m is None:
        raise ValueError(
            f"--call-filter must be FIELD OP VALUE with OP one of < <= > >= == !=, "
            f"e.g. 'DP>=10'; got {expr!r}"
        )
    field, op, value = m.groups()
    if op not in ("<", "<=", ">", ">=", "==", "!="):
        raise ValueError(
            f"--call-filter operator {op!r} is not one of < <= > >= == !=; got {expr!r}"
        )
    if field.upper().startswith("FORMAT/"):
        field = field[len("FORMAT/") :]
    try:
        threshold = float(value)
    except ValueError:
        raise ValueError(f"--call-filter value {value!r} is not a number") from None
    if not math.isfinite(threshold):
        raise ValueError(f"--call-filter value {value!r} must be finite")
    return CallFilter(field, op, threshold, keep_missing=keep_missing)


def is_svar3(path: Path) -> bool:
    """Whether `path` is an SVAR3 store (`meta.json` with format_version 3)."""
    import json

    meta = Path(path) / "meta.json"
    if not meta.is_file():
        return False
    try:
        return json.loads(meta.read_text()).get("format_version") == 3
    except (OSError, ValueError):
        return False
