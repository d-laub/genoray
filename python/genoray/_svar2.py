from __future__ import annotations

import json
import warnings
from collections.abc import Sequence as AbcSequence
from collections import Counter
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import polars as pl
from natsort import natsorted

import genoray._core as _core
from genoray._contigs import _MITO_ALIASES
from genoray._svar2_batch import _BatchQueryMixin
from genoray._svar2_clusters import _ClustersMixin
from genoray._svar2_decode import _DecodeMixin
from genoray._svar2_fields import (
    _META_DTYPE,
    StoredField,
    _load_field_manifest,
    _resolve_fields,
    _resolve_read_fields,
)
from genoray._svar2_mutcat import _MutcatMixin, _stamp_mutcat_meta
from genoray._svar2_ops import Mode, _assert_concat_compatible, _load_meta, _write_store
from genoray._pipeline_args import FieldSpec, PlanSettings, RegionSpec
from genoray._tuning import Tuning, resolve_tuning
from genoray._utils import (
    BGZF_VCF_SUFFIXES,
    detect_memory_budget,
    is_bgzf_vcf,
    parse_memory,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from genoray._svar2_fields import CallFilter, DosageField, FormatField, InfoField


def _resolve_vcf_sources(sources: "str | Path | Sequence[str | Path]") -> list[Path]:
    """Resolve `sources` (as accepted by :meth:`SparseVar2.from_vcf_list`) to a concrete, ordered list of VCF/BCF paths.

    `sources` may be:

    - a `Sequence` (list/tuple, not `str`/`Path`) of file paths, taken as-is
      and in the given order.
    - a single directory `Path`: every bgzipped VCF (`*.vcf.gz`/`*.vcf.bgz`)
      then every `*.bcf` directly inside it (non-recursive), each group
      name-sorted (`natsort`).
    - a single file `Path` ending in `.vcf.gz`/`.vcf.bgz` or `.bcf`: that one
      file.
    - any other single file `Path`: treated as a manifest -- one path per
      line, blank lines and `#`-prefixed comment lines skipped, relative
      entries resolved against the manifest's parent directory.
    """
    if isinstance(sources, (str, Path)):
        path = Path(sources)
        if path.is_dir():
            vcfs = [p for suf in BGZF_VCF_SUFFIXES for p in path.glob(f"*{suf}")]
            paths = natsorted(vcfs) + natsorted(path.glob("*.bcf"))
        elif is_bgzf_vcf(path) or path.suffix == ".bcf":
            paths = [path]
        elif path.suffix == ".vcf":
            # Without this, a bare `.vcf` single-path `sources` falls into the
            # manifest branch below: every `##`/`#CHROM` header line reads as
            # a `#`-comment (skipped), then every data line is treated as a
            # *path* -- producing a bewildering downstream error far from the
            # real problem. `_ensure_bgzipped` always raises here (this
            # branch is reached only when the suffix is exactly `.vcf`, which
            # is neither `.bcf` nor a bgzipped VCF); the `paths = []` afterward is
            # unreachable but keeps this branch's static type honest.
            _ensure_bgzipped(path)
            paths = cast("list[Path]", [])
        else:
            paths = []
            for line in path.read_text().splitlines():
                entry = line.strip()
                if not entry or entry.startswith("#"):
                    continue
                entry_path = Path(entry)
                if not entry_path.is_absolute():
                    entry_path = path.parent / entry_path
                paths.append(entry_path)
    else:
        paths = [Path(s) for s in sources]

    if not paths:
        raise ValueError(f"no VCF/BCF files found in {sources}")
    return paths


def _ensure_bgzipped(source: Path) -> None:
    """Reject a plain (uncompressed) VCF — it can't be tabix/csi-indexed."""
    is_bcf = source.suffix == ".bcf"
    if not (is_bcf or is_bgzf_vcf(source)):
        raise ValueError(
            f"{source} must be a BCF (.bcf) or bgzipped VCF "
            f"({'/'.join(BGZF_VCF_SUFFIXES)}); bgzip it first."
        )


def _ensure_index(source: Path) -> None:
    """Build a .csi index next to `source` if it has no .csi/.tbi index."""
    csi = source.with_name(source.name + ".csi")
    tbi = source.with_name(source.name + ".tbi")
    if csi.exists() or tbi.exists():
        return
    _core.index_vcf(str(source))


def _is_region_triplet(value: object) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 3
        and isinstance(value[0], str)
        and isinstance(value[1], int)
        and isinstance(value[2], int)
    )


def _normalize_svar2_regions(
    regions: "str | tuple[str, int, int] | PathLike | object | None",
    available_contigs: "Sequence[str]",
    *,
    merge_overlapping: bool,
) -> list[tuple[str, int, int]]:
    """Normalize caller regions to coalesced, backend-agnostic genomic intervals.

    This is intentionally a pre-conversion/pre-slice helper: it reuses the v1
    coordinate parser/sample conventions, then returns per-contig 0-based
    half-open intervals. It is mode-independent -- `regions_overlap` (which
    variants a region's POS/record/anchor-trimmed-extent must overlap) is
    applied downstream (Rust `query_window`/`parse_overlap_mode`), not here.
    """
    if regions is None:
        return []

    # Imported here rather than at function entry: `genoray._svar._regions`
    # costs ~2.2s to import (seqpro -> numba/llvmlite, hirola, plus the SVAR1
    # package __init__), and a conversion with no `regions=` -- the common case
    # -- must not pay it. `_normalize_regions` genuinely needs that stack
    # (`sp.bed.read` for BED input), so it stays there; only the ordering moves.
    from genoray._contigs import ContigNormalizer
    from genoray._svar._regions import _normalize_regions

    cnorm = ContigNormalizer(available_contigs)

    if isinstance(regions, AbcSequence) and not isinstance(
        regions, (str, bytes, PathLike)
    ):
        if _is_region_triplet(regions):
            frames = [_normalize_regions(regions, cnorm)]
        else:
            frames = [_normalize_regions(r, cnorm) for r in regions]
        regions_df = pl.concat(frames) if frames else pl.DataFrame()
    else:
        regions_df = _normalize_regions(regions, cnorm)

    if regions_df.height == 0:
        raise ValueError("No requested regions match VCF contigs.")

    rows = regions_df.sort(["chrom", "start", "end"]).iter_rows(named=True)

    merged: list[tuple[str, int, int]] = []
    for row in rows:
        chrom = str(row["chrom"])
        start = int(row["start"])
        end = int(row["end"])
        if start < 0:
            raise ValueError(f"region start must be >= 0; got {start} for {chrom}")
        if end <= start:
            raise ValueError(
                f"region end must be greater than start; got {chrom}:{start}-{end}"
            )

        if merged and merged[-1][0] == chrom and start <= merged[-1][2]:
            prev_chrom, prev_start, prev_end = merged[-1]
            if start < prev_end and not merge_overlapping:
                raise ValueError(
                    "regions overlap; pass merge_overlapping=True to dedupe"
                )
            merged[-1] = (prev_chrom, prev_start, max(prev_end, end))
        else:
            merged.append((chrom, start, end))

    return merged


def _reject_multiregion_variant(
    region_ranges: "list[tuple[str, int, int]]", regions_overlap: str
) -> None:
    """`regions_overlap="variant"` is only sound with at most ONE region per contig.

    A variant whose anchor-trimmed extent spans the gap between two disjoint
    regions on the same contig is handled inconsistently across the conversion
    readers (double-counted in the VCF path, dropped in the PGEN/SVAR1 paths).
    Until per-region ownership is unified, reject it up front. `pos`/`record`
    modes are unaffected (POS belongs to exactly one coalesced region).
    """
    if regions_overlap != "variant":
        return
    from collections import Counter

    counts = Counter(chrom for chrom, _s, _e in region_ranges)
    multi = sorted(c for c, n in counts.items() if n > 1)
    if multi:
        raise ValueError(
            "regions_overlap='variant' currently supports at most one region "
            f"per contig, but these contigs have multiple: {multi}. Convert "
            "them in separate calls, coalesce with merge_overlapping=True if "
            "they are adjacent/overlapping, or use regions_overlap='pos'/'record'."
        )


def _canonical_contig_id(name: str) -> str:
    """A `chr`-prefix-insensitive, mito-alias-aware contig identity.

    Matches what :class:`genoray._contigs.ContigNormalizer` treats as "the same
    contig" -- used here only to *detect* (not resolve) a cohort mixing
    `chr1`/`1`-style naming across input files, mirroring `ContigNormalizer`'s
    own rule (`contig_map`'s `chr`-stripping and `_MITO_ALIASES` grouping).
    """
    if name in _MITO_ALIASES:
        return "MT"
    return name[3:] if name.startswith("chr") else name


def _check_consistent_contig_naming(
    per_file_contigs: "list[tuple[Path, set[str]]]",
) -> None:
    """Raise if the cohort mixes naming schemes for the same logical contig across input files (e.g. file A calls it ``chr1``, file B calls it ``1``).

    `from_vcf_list`'s native k-way merge (`VcfListRecordSource`) matches
    contigs by exact per-file string, not through `ContigNormalizer` -- each
    contig name is opened literally against every file's own header. A cohort
    that mixes naming schemes would otherwise silently produce two separate
    entries in the union contig list (e.g. ``["1", "chr1", ...]``); each
    "contig" then converts using only the files whose spelling matches, with
    every other file's column filled hom-ref via the existing
    contig-missing-from-header skip -- with no error and no warning.
    `from_vcf` cannot have this bug structurally (one file, one scheme); this
    entry point can, because it merges N independently-produced files.
    """
    spellings: dict[str, dict[str, list[Path]]] = {}
    for path, contigs in per_file_contigs:
        for c in contigs:
            spellings.setdefault(_canonical_contig_id(c), {}).setdefault(c, []).append(
                path
            )

    conflicts = {k: v for k, v in spellings.items() if len(v) > 1}
    if not conflicts:
        return

    lines: list[str] = []
    for canonical, by_spelling in sorted(conflicts.items()):
        for spelling, paths in sorted(by_spelling.items()):
            names = ", ".join(str(p) for p in paths)
            lines.append(f"  {spelling!r} (contig {canonical!r}): {names}")
    raise ValueError(
        "from_vcf_list: inconsistent contig naming across input files -- the "
        "same contig is spelled differently in different files (e.g. 'chr1' "
        "vs '1'). The native k-way merge matches contigs by an exact "
        "per-file string, so a mixed cohort would silently be treated as if "
        "these were different contigs, filling every file that uses the "
        "OTHER spelling hom-ref with no error. Conflicting spellings:\n"
        + "\n".join(lines)
        + "\nNormalize contig names across all inputs first (e.g. `bcftools "
        "annotate --rename-chrs`) before calling from_vcf_list."
    )


# Rough per-file FD cost of `from_vcf_list` opening N single-sample VCFs
# concurrently: one for the data file, one for its .tbi/.csi index (htslib's
# `IndexedReader` holds both). `_FD_SAFETY_MARGIN` covers stdio, the output
# writer/monitor threads' files, and other process-wide overhead.
_FD_PER_INPUT_FILE = 2
_FD_SAFETY_MARGIN = 64


def _probe_vcf_list(paths: list[Path]) -> tuple[list[str], list[tuple[Path, set[str]]]]:
    """Index each single-sample input and probe it for `from_vcf_list`.

    Returns `(samples, per_file_contigs)`: each file's one sample, and the
    contigs it has records on (parallel to `paths`). Raises if a file is not
    single-sample, contig naming schemes differ, or sample names repeat.
    Shared by `SparseVar2.from_vcf_list` and `SparseVar3.from_vcf_list`.
    """
    from cyvcf2 import VCF as _CyVCF

    samples: list[str] = []
    per_file_contigs: list[tuple[Path, set[str]]] = []
    for path in paths:
        _ensure_bgzipped(path)
        _ensure_index(path)
        v = _CyVCF(str(path))
        if len(v.samples) != 1:
            raise ValueError(
                f"{path} is not single-sample (has {len(v.samples)} samples)"
            )
        samples.append(v.samples[0])
        file_contigs = {c for c in v.seqnames if next(v(c), None) is not None}
        per_file_contigs.append((path, file_contigs))

    _check_consistent_contig_naming(per_file_contigs)

    sample_counts = Counter(samples)
    dupes = sorted(s for s, n in sample_counts.items() if n > 1)
    if dupes:
        raise ValueError(f"duplicate sample names across inputs: {dupes}")
    return samples, per_file_contigs


def _check_fd_budget(n_files: int) -> None:
    """Guard against FD exhaustion before opening `n_files` inputs concurrently.

    `from_vcf_list` holds one `IndexedReader` per file per contig -- see
    `VcfListRecordSource` -- and this raises an error that actually names the real
    problem.

    Without this, hitting a common soft `RLIMIT_NOFILE` (e.g. 1024) at large
    N surfaces as htslib's *"Failed to open VCF/BCF index ... (is there a
    .tbi or .csi file?)"* for some arbitrary file near the ceiling -- sending
    users to debug a nonexistent indexing problem instead of the real
    open-file limit. There is no batched/hierarchical merge to fall back on
    (explicit future work); the only fix at this entry point is raising the
    ulimit.
    """
    import resource

    needed = n_files * _FD_PER_INPUT_FILE + _FD_SAFETY_MARGIN
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft >= needed:
        return

    # Try to raise the soft limit toward the hard ceiling ourselves first --
    # cheap, and transparent whenever the hard limit already allows it.
    if hard == resource.RLIM_INFINITY or hard >= needed:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))
            return
        except (ValueError, OSError):
            pass

    hard_str = "unlimited" if hard == resource.RLIM_INFINITY else str(hard)
    raise ValueError(
        f"from_vcf_list needs to open {n_files} input files concurrently "
        f"(~{needed} file descriptors, including index files and process "
        f"overhead), but the current open-file limit is {soft} (hard limit "
        f"{hard_str}). Raise it before retrying, e.g. `ulimit -n {needed}` "
        "(or higher, up to the hard limit) in the shell that launches this "
        "process. from_vcf_list does not batch the merge hierarchically to "
        "work around this ceiling -- see its docstring."
    )


def _validate_check_ref(check_ref: str) -> str:
    """Validate a `check_ref` mode string. Returns it unchanged on success."""
    if check_ref not in ("e", "x"):
        raise ValueError(
            f'check_ref must be "e" (error) or "x" (exclude), got {check_ref!r}'
        )
    return check_ref


class SparseVar2(_BatchQueryMixin, _DecodeMixin, _MutcatMixin, _ClustersMixin):
    """Reader for a finished SVAR2 store (M6a skeleton).

    Loads the top-level ``meta.json`` and opens one native
    :class:`genoray._core.PyContigReader` per contig. Query methods land in M6b
    (raw two-channel result) and M6c (decoded ``seqpro.rag.Ragged``).
    """

    def __init__(
        self, path: str | Path, *, fields: "Sequence[str] | None" = None
    ) -> None:
        self.path = Path(path)
        meta = json.loads((self.path / "meta.json").read_text())
        if meta.get("format_version") == 3:
            raise ValueError(
                f"{self.path} is an SVAR3 store; open it with genoray.SparseVar3, "
                "not SparseVar2."
            )
        self.format_version: int = meta["format_version"]
        self.available_samples: list[str] = list(meta["samples"])
        self.contigs: list[str] = list(meta["contigs"])
        self.ploidy: int = meta["ploidy"]
        self.available_fields: dict[str, StoredField] = _load_field_manifest(meta)
        #: The fields this reader decodes. Empty unless opted into via
        #: ``fields=`` / :meth:`with_fields` — decoding a field costs extra I/O.
        self._fields: list[StoredField] = _resolve_read_fields(
            fields, self.available_fields
        )
        self._readers: dict[str, _core.PyContigReader] = {
            contig: _core.PyContigReader(
                str(self.path), contig, len(self.available_samples), self.ploidy
            )
            for contig in self.contigs
        }

        from genoray._contigs import ContigNormalizer

        self._cnorm = ContigNormalizer(self.contigs)

    # pyrefly: ignore [missing-override-decorator]
    def _resolve_contig(self, contig: str) -> str:
        """Resolve a caller-supplied contig name to the store's own spelling.

        Handles ``chr``-prefix and mito-alias differences via the store's
        :class:`~genoray._contigs.ContigNormalizer` (e.g. ``"1"`` -> ``"chr1"``).
        Raises ``ValueError`` if no store contig is equivalent.
        """
        norm = self._cnorm.norm(contig)
        if norm is None:
            raise ValueError(
                f"Contig {contig!r} not found in store; available contigs: {self.contigs}"
            )
        return norm

    def _resolve_contigs(self, contigs: "Sequence[str]") -> list[str]:
        """Resolve each contig via :meth:`_resolve_contig`, preserving order."""
        return [self._resolve_contig(c) for c in contigs]

    # pyrefly: ignore [missing-override-decorator]
    def _reader(self, contig: str) -> "_core.PyContigReader":
        """The per-contig Rust reader for ``contig``, resolving naming schemes."""
        return self._readers[self._resolve_contig(contig)]

    @property
    def n_samples(self) -> int:
        return len(self.available_samples)

    def with_fields(self, fields: "Sequence[str]") -> "SparseVar2":
        """A new reader over the same store that also decodes ``fields``.

        Keys are those of :attr:`available_fields`: the bare field name when it
        is unique across INFO/FORMAT, else bcftools-style ``INFO/DP`` /
        ``FORMAT/DP``.
        """
        return SparseVar2(self.path, fields=fields)

    def subset_contigs(
        self,
        output: str | Path,
        contigs: str | Sequence[str],
        *,
        mode: Mode = "copy",
        overwrite: bool = False,
    ) -> None:
        """Write a new SVAR2 store containing only `contigs` (metadata + file copy)."""
        output = Path(output)
        wanted = [contigs] if isinstance(contigs, str) else list(contigs)
        resolved = set(self._resolve_contigs(wanted))  # raises ValueError on any miss
        if output.resolve() == self.path.resolve():
            raise ValueError("cannot write a subset in place (output == source)")
        kept = [c for c in self.contigs if c in resolved]  # preserve source order
        meta = _load_meta(self.path)
        meta["contigs"] = kept
        _write_store(output, {c: self.path for c in kept}, meta, mode, overwrite)

    def split_by_contig(
        self, out_dir: str | Path, *, mode: Mode = "copy", overwrite: bool = False
    ) -> list[Path]:
        """Explode into one single-contig store per contig at out_dir/{contig}.svar2."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for c in self.contigs:
            p = out_dir / f"{c}.svar2"
            self.subset_contigs(p, [c], mode=mode, overwrite=overwrite)
            paths.append(p)
        return paths

    @classmethod
    def concat(
        cls,
        output: str | Path,
        sources: Sequence[str | Path | "SparseVar2"],
        *,
        mode: Mode = "copy",
        overwrite: bool = False,
    ) -> None:
        """Concatenate disjoint-contig SVAR2 stores (identical samples/ploidy/fields) into one."""
        paths = [Path(s.path if isinstance(s, SparseVar2) else s) for s in sources]
        if not paths:
            raise ValueError("concat requires at least one source")
        output = Path(output)
        if any(output.resolve() == p.resolve() for p in paths):
            raise ValueError(
                "cannot write concat output in place (output == one of the sources)"
            )
        metas = [_load_meta(p) for p in paths]
        _assert_concat_compatible(metas)
        contig_sources: dict[str, Path] = {}
        for p, m in zip(paths, metas):
            for c in m["contigs"]:
                if c in contig_sources:
                    raise ValueError(
                        f"contig {c!r} appears in multiple sources; concat requires disjoint contigs"
                    )
                contig_sources[c] = p
        merged_contigs = natsorted(contig_sources)
        meta = dict(metas[0])
        meta["contigs"] = merged_contigs
        _write_store(
            Path(output),
            {c: contig_sources[c] for c in merged_contigs},
            meta,
            mode,
            overwrite,
        )

    def write_view(
        self,
        regions: "str | tuple[str, int, int] | Path | object",
        samples: "str | Sequence[str] | Path",
        output: str | Path,
        fields: "Sequence[str] | None" = None,
        reference: str | Path | None = None,
        *,
        merge_overlapping: bool = False,
        regions_overlap: "Literal['pos', 'record', 'variant']" = "pos",
        call_filter: "CallFilter | None" = None,
        reroute: "bool | Literal['auto']" = "auto",
        overwrite: bool = False,
        threads: int | None = None,
        progress: bool = False,
        log_level: str | int = "info",
        log_filter: str | None = None,
    ) -> None:
        """Write a region/sample subset of this store to `output`.

        `regions`/`samples` accept the same inputs as the query methods (region
        string, `(chrom, start, end)` tuple, BED path, or a samples sequence /
        path to a sample list). `regions_overlap` controls how a variant's span
        is matched against the requested regions (`"pos"`/`"record"`/`"variant"`
        — see `_normalize_regions`/`_resolve_kept_rows`); `merge_overlapping`
        silently merges overlapping input regions instead of raising.

        `fields` defaults to `None`, meaning *no* fields are carried through
        (genotypes only) — this always succeeds, even on a store that has
        INFO/FORMAT fields (`available_fields` non-empty). `"mutcat"` is
        always excluded from `fields` — pass `reference=` to recompute it
        instead of copying.

        Both `reroute=True` and `reroute=False` go through the same slicer
        backend, which carries `fields` and recomputes `mutcat` from
        `reference` (when given) on either path:

        - `reroute=True` reruns the var_key/dense routing cost model over the
          subset. This is *size-optimal* (each variant is re-routed to
          whichever representation is smaller for the subset's sample/carrier
          counts).
        - `reroute=False` directly slices each variant's *existing* on-disk
          representation (byte-copy, no cost model) — representation-
          preserving regardless of the subset's sample/carrier counts.
          Recommended when the subset is expected to route the same way as
          the source anyway (e.g. slicing somatic/rare-variant cohorts, where
          nearly every variant is already var_key-routed) or when the view
          must be produced under tight memory constraints.
        - `"auto"` (default) resolves to `False` when any FORMAT field is
          carried (any entry of `fields` other than `"mutcat"` whose
          `available_fields[...].category == "format"`), `True` otherwise. A
          dense->var_key flip stores one value per *carrier call* and has no
          slot for a non-carrier sample's FORMAT value, so re-routing a
          source-dense variant under a FORMAT-carrying view would silently
          drop that value; `"auto"` prefers fidelity in that case and takes
          the size-optimal re-route otherwise (genotype-only / INFO-only
          views, which have no per-sample slot to lose).

        `call_filter`: an optional :class:`~genoray.CallFilter` -- a call-level
        predicate over one FORMAT field, optionally scoped to a set of
        samples. In scope, a call (one carrier haplotype of one variant) whose
        value fails ``value <op> threshold`` is removed from the view: its
        genotype entry and every field value it carries. Samples outside the
        scope are untouched. Missing values (NaN / integer sentinels) are kept
        unless ``keep_missing=False``. A variant left with zero carriers in
        the view is dropped, as for any MAC=0 variant. Works for var_key- and
        dense-routed variants under every ``reroute`` value (the filter runs
        before routing, so ``reroute=True``'s cost model sees the post-filter
        carrier counts). ``call_filter=None`` (default) is byte-identical to a
        view without the argument. Mutcat is never copied: it exists in the
        view only when ``reference=`` is given, in which case it is recomputed
        over the *filtered* calls -- a filtered view cannot carry a stale
        mutcat. The filter field need not be in ``fields``. Note that with
        ``reroute="auto"`` and a FORMAT field carried, the view keeps each
        variant's source representation (see above).

        `progress`: if True, render live write progress. Unlike the other
        `from_*` writers, `write_view` has no per-record stream to sample --
        progress here is COARSE, one line per contig (no within-contig bar
        movement): in a terminal or Jupyter this is a live-updating list of
        in-flight/finished contigs, elsewhere compact "chrom done" lines as
        each contig finishes. Regardless of `progress`, a one-line "chrom
        done: N kept, 0 excluded (Ts)" summary is printed per contig once it
        finishes, unless `log_level="off"` (slicing never excludes variants,
        so `excluded` is always 0). Default False keeps writes silent aside
        from those summaries.

        `log_level`: minimum severity for structured write-time log lines --
        one of `"off"`, `"critical"`, `"error"`, `"warning"`, `"info"`
        (default), or `"debug"` (case-insensitive), or a `logging` integer
        level (or its decimal spelling, `"10"`). `"off"` disables all output, including the per-contig
        summaries and progress rendering (a pure no-op, zero overhead).
        `"critical"` is an alias for `"error"`; see `parse_log_level` for the
        exact mapping.

        `log_filter`: an optional `tracing`-style `EnvFilter` directive
        string (e.g. `"genoray=debug"`) applied to genoray's own stderr
        diagnostic output, independent of `log_level` (which gates the
        structured progress/summary events surfaced above). `None` (default)
        leaves stderr silent; an unparseable directive silences stderr
        rather than raising.

        `threads` caps the number of contigs sliced concurrently (autodetected
        from available CPUs when `None`), same convention as `from_vcf`.
        Peak memory is O(output size) **per in-flight contig** times
        `threads`; with `reference=` given, each in-flight contig additionally
        holds that contig's reference sequence in memory.

        Raises `FileExistsError` if `output` exists and `overwrite=False`, and
        `ValueError` if `output` resolves to this store's own path (writing a
        view in place is not supported).
        """
        from genoray._contigs import ContigNormalizer
        from genoray._sample_select import _normalize_samples
        from genoray._svar._regions import _normalize_regions, _validate_fields

        output = Path(output)
        if reroute != "auto" and not isinstance(reroute, bool):
            raise ValueError(f"reroute must be 'auto', True, or False; got {reroute!r}")
        if fields is not None and "mutcat" in fields and reference is None:
            raise ValueError(
                "'mutcat' cannot be copied through write_view; pass "
                "reference= to recompute it."
            )
        if output.exists() and not overwrite:
            raise FileExistsError(f"{output} exists; pass overwrite=True")
        if output.resolve() == self.path.resolve():
            raise ValueError(
                "output resolves to the same path as the source; cannot "
                "write a view in place"
            )
        cnorm = ContigNormalizer(self.contigs)
        regions_df = _normalize_regions(regions, cnorm)
        caller_samples = _normalize_samples(samples, self.available_samples)
        if not caller_samples:
            raise ValueError("write_view requires at least one sample")
        if fields is None:
            # `_validate_fields(None, available)` returns *all* available
            # fields (its semantics for the read path), not "none" -- the
            # write_view default must mean "genotypes only" so a plain
            # `write_view(...)` call succeeds on any store, including one
            # with INFO/FORMAT fields.
            fields_to_write: list[str] = []
        else:
            fields_to_write = [
                f
                for f in _validate_fields(
                    fields, cast("dict[str, Any]", self.available_fields)
                )
                if f != "mutcat"
            ]
        region_tuples = [
            (row["chrom"], int(row["start"]), int(row["end"]))
            for row in regions_df.iter_rows(named=True)
        ]
        reference_str = str(reference) if reference is not None else None
        call_filter_arg = None
        if call_filter is not None:
            sf = self.available_fields.get(call_filter.field)
            if sf is None:
                raise ValueError(
                    f"call_filter field {call_filter.field!r} is not in this "
                    f"store; available fields: {sorted(self.available_fields)}"
                )
            if sf.category != "format":
                raise ValueError(
                    f"call_filter field {call_filter.field!r} is a {sf.category} "
                    "field; only FORMAT (per-sample) fields can filter calls"
                )
            scope = None
            if call_filter.samples is not None:
                known = set(self.available_samples)
                missing = [s for s in call_filter.samples if s not in known]
                if missing:
                    raise ValueError(
                        f"call_filter.samples names {len(missing)} sample(s) not in "
                        f"this store, e.g. {missing[:3]!r}"
                    )
                scope = list(dict.fromkeys(call_filter.samples))
            call_filter_arg = (
                (sf.name, sf.category, _META_DTYPE[sf.dtype], sf.default),
                call_filter.op,
                float(call_filter.threshold),
                bool(call_filter.keep_missing),
                scope,
            )
        if reroute == "auto":
            # A dense->var_key flip stores one value per CARRIER CALL and has
            # no slot for a non-carrier sample's FORMAT value, so re-routing a
            # source-dense variant would silently drop it. Prefer fidelity
            # (reroute=False, preserve each variant's source representation)
            # when FORMAT is in play; take the size-optimal re-route otherwise
            # -- that is also where the win is: genotype-only / INFO-only
            # views have no per-sample slot to lose.
            carries_format = any(
                self.available_fields[key].category == "format"
                for key in fields_to_write
            )
            reroute = not carries_format
        field_tuples = [
            (sf.name, sf.category, _META_DTYPE[sf.dtype], sf.default)
            for sf in (self.available_fields[key] for key in fields_to_write)
        ]
        from ._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            _core.run_slice_view(
                store_path=str(self.path),
                out_dir=str(output),
                regions=RegionSpec(
                    chroms=self.contigs,
                    samples=caller_samples,
                    region_ranges=region_tuples,
                    regions_overlap=regions_overlap,
                ),
                fields=field_tuples,
                merge_overlapping=merge_overlapping,
                reference=reference_str,
                reroute=reroute,
                max_threads=threads,
                overwrite=overwrite,
                log_level=level,
                log_filter=log_filter,
                receiver=rx,
                call_filter=call_filter_arg,
            )
        if reference_str is not None:
            # `reference=` recomputes mutcat on the view; stamp it like `from_*`.
            _stamp_converted_store(output)

    @classmethod
    def from_vcf(
        cls,
        out: str | Path,
        source: str | Path,
        reference: str | Path | None = None,
        *,
        regions: "str | tuple[str, int, int] | PathLike | object | None" = None,
        samples: "str | Sequence[str] | PathLike | None" = None,
        merge_overlapping: bool = False,
        regions_overlap: "Literal['pos', 'record', 'variant']" = "pos",
        no_reference: bool = False,
        skip_out_of_scope: bool = False,
        ploidy: int = 2,
        chunk_size: int = 25_000,
        threads: int | None = None,
        overwrite: bool = False,
        long_allele_capacity: int = 8 * 1024 * 1024,
        signatures: bool = False,
        info_fields: Sequence[str | InfoField] | None = None,
        format_fields: Sequence[str | FormatField] | None = None,
        check_ref: Literal["e", "x"] = "e",
        progress: bool = False,
        tuning: Tuning | None = None,
        log_level: str | int = "info",
        log_filter: str | None = None,
        max_mem: int | str | None = None,
    ) -> int:
        """Convert a bgzipped VCF (`.vcf.gz`/`.vcf.bgz`) or BCF (`.bcf`) to an SVAR2 store.

        Exactly one of `reference` or `no_reference=True` is required. With a
        reference, indels are validated against and left-aligned to the FASTA;
        with `no_reference`, validation and left-alignment are skipped and the
        input is trusted to be already normalized. Returns the number of
        out-of-scope (symbolic/breakend) ALTs dropped (0 unless
        `skip_out_of_scope`).

        `regions` restricts conversion to one or more indexed VCF fetch
        intervals. Region strings use Genoray's existing convention:
        ``"chrom:start-end"`` is 1-based inclusive and is converted to a
        0-based half-open interval; tuple/BED/frame inputs are already 0-based
        half-open. Overlapping regions raise unless `merge_overlapping=True`.

        `regions_overlap` controls which variants a region keeps, matching
        bcftools --regions-overlap: "pos" (POS inside [start,end)), "record"
        (POS in [start,end+1), so an indel at the region's last base is
        kept), or "variant" (the anchor-trimmed variant extent overlaps the
        region). In "variant" mode a multiallelic record is kept whole if ANY
        of its alleles truly overlaps the region; individual non-overlapping
        alleles are not dropped.

        `samples` selects and reorders VCF samples by name, preserving caller
        order and de-duplicating first occurrences.

        `tuning`: explicit scheduling knobs (see `Tuning`), replacing the old
        `GENORAY_*` environment variables. `None` (the default) is the same
        as `Tuning()`: every knob is planner-derived. `from_vcf` accepts all
        six `Tuning` fields, including `reader_workers` (independent indexed
        shard readers per concurrent contig) and `overshard` (work units per
        reader). A field you do set is honoured or refused (e.g. a
        `reader_workers` that cannot fit `max_mem` raises) -- never silently
        shrunk -- and is reported in the `pipeline config` log line tagged
        `explicit`; every field left `None` is reported tagged `planner`.
        Setting a field outside a backend's applicable set (see `Tuning`'s
        table) raises `ValueError`. This is a scheduling knob only -- output
        is byte-identical at every value.

        signatures: if True, classify SBS96/ID83 codes during the write and
        store the mutcat sidecar (factored into the dense/var_key cost model).
        Requires a reference; raises if `no_reference=True`.

        info_fields, format_fields: scalar-numeric (Integer/Float, and Flag for
        INFO) header fields to carry through to the SVAR2 store. Each entry is
        either a bare field name (dtype auto-narrowed from the header, no
        default fill) or an :class:`InfoField`/:class:`FormatField` spec
        (explicit `dtype`/`default`). `default` fills VCF-missing entries;
        otherwise a reserved sentinel/NaN is written. FORMAT fields are
        genotype-aligned: non-carrier values are dropped for var_key-routed
        variants.

        check_ref: policy for a record whose REF disagrees with the reference
        FASTA (ignored when `no_reference=True`). `"e"` (default) raises and
        aborts the build — matching `bcftools norm --check-ref e`. `"x"` drops
        the offending record (including a REF that runs past the contig end)
        and continues, logging a per-contig count. Comparison is
        case-insensitive, so soft-masked (lowercase) reference bases match.

        progress: if True, render live write progress. In a terminal or
        Jupyter, this is a `rich` progress bar (one row per in-flight contig);
        elsewhere it falls back to compact heartbeat lines ("chr1 42%
        (12,345/29,000) ..."), throttled to roughly one line every 5s per
        contig. Regardless of `progress`, a one-line "chrom done: N kept, M
        excluded (Ts)" summary is printed per contig once it finishes,
        unless `log_level="off"`. Default False keeps writes silent aside
        from those summaries.

        log_level: minimum severity for structured write-time log lines —
        one of `"off"`, `"critical"`, `"error"`, `"warning"`, `"info"`
        (default), or `"debug"` (case-insensitive), or a `logging` integer
        level (or its decimal spelling, `"10"`). `"off"` disables all output, including the per-contig
        summaries and progress rendering (a pure no-op, zero overhead).
        `"critical"` is an alias for `"error"`; see `parse_log_level` for the
        exact mapping.

        log_filter: an optional `tracing`-style `EnvFilter` directive string
        (e.g. `"genoray=debug"`) applied to genoray's own stderr diagnostic
        output, independent of `log_level` (which gates the structured
        progress/summary events surfaced above). `None` (default) leaves
        stderr silent; an unparseable directive silences stderr rather than
        raising.

        max_mem: byte budget the concurrency planner may use, as an int or a
        string like `"64GiB"` (see `parse_memory`). **This is a WHOLE-PROCESS
        planning budget** -- concurrent-contig count is chosen so cohort
        baseline memory plus each concurrent contig's in-flight chunk buffers
        fit inside it, in addition to the existing core-count bound. **Same
        meaning as** :meth:`from_vcf_list`'s `max_mem` -- both are
        whole-process budgets; `from_vcf_list` has no fitted concurrency
        planner to spend it on (its contigs run strictly sequentially), so it
        derives its own per-chunk `chunk_size` from this budget instead (see
        its docstring for the derivation). **`None` (the default) means a DETECTED budget** -- 80% of
        the cgroup memory limit (or `/proc/meminfo` total outside a cgroup)
        -- **not unbounded**. This is a deliberate default behavior change:
        unbounded planning preserves exactly the biobank-scale OOM exposure
        the byte-budgeted planner exists to remove. If detection itself
        fails (no cgroup limit and no readable `/proc/meminfo` -- always true
        on macOS), a warning is emitted and planning falls back to the old
        core-bound-only behavior rather than raising. Pass an explicit value
        to raise or lower the budget, or a very large value to approximate
        unbounded planning. Note the practical floor: the planner's RAM law
        has a fixed cohort-baseline term of roughly 457 MB (plus ~0.011
        MB/sample), but that alone understates the floor here -- at this
        method's own defaults (`chunk_size=25_000`, three reader shards per
        contig) the per-contig term dominates, putting the real floor at
        roughly 1.38 GB even for a tiny cohort (S=4,000). Any budget that
        can't cover baseline plus one concurrent contig's chunk buffers --
        in practice, anything much below that -- is rejected with a
        `ValueError`.
        """
        from cyvcf2 import VCF as _CyVCF
        from genoray._sample_select import _normalize_samples

        tuning = resolve_tuning(tuning, "vcf")

        if regions_overlap not in {"pos", "record", "variant"}:
            raise ValueError(
                "regions_overlap must be one of 'pos', 'record', or 'variant'; "
                f"got {regions_overlap!r}"
            )

        out = Path(out)
        source = Path(source)

        if (reference is None) == (not no_reference):
            raise ValueError(
                "provide exactly one of `reference` (a FASTA path) or "
                "`no_reference=True`"
            )
        if signatures and no_reference:
            raise ValueError("signatures=True requires a reference (not no_reference).")
        if out.exists() and not overwrite:
            raise FileExistsError(
                f"Output path {out} already exists. Use overwrite=True to overwrite."
            )
        out.parent.mkdir(parents=True, exist_ok=True)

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

        all_contigs = list(v.seqnames)
        region_ranges = _normalize_svar2_regions(
            regions,
            all_contigs,
            merge_overlapping=merge_overlapping,
        )
        _reject_multiregion_variant(region_ranges, regions_overlap)

        if region_ranges:
            ranges_by_contig: dict[str, list[tuple[int, int]]] = {}
            for chrom, start, end in region_ranges:
                ranges_by_contig.setdefault(chrom, []).append((start, end))

            contigs = []
            for chrom in natsorted(ranges_by_contig):
                has_variant = any(
                    next(v(f"{chrom}:{start + 1}-{end}"), None) is not None
                    for start, end in ranges_by_contig[chrom]
                )
                if has_variant:
                    contigs.append(chrom)
            if not contigs:
                raise ValueError(
                    f"No variants found in requested regions for {source}."
                )

            region_ranges = [
                (chrom, start, end)
                for chrom in contigs
                for start, end in ranges_by_contig[chrom]
            ]
        else:
            contigs = [c for c in natsorted(v.seqnames) if next(v(c), None) is not None]
            # Whole-contig conversion: fill explicit [0, len) ranges so the Rust
            # VCF path can sub-contig shard -- its shard planner needs concrete
            # intervals, and an empty region list disables sharding. `regions`
            # was None here, so `regions_overlap` stays the default "pos", which
            # is exactly what the sharded path requires for byte-identity. A
            # contig with variants but no reported length simply gets no range
            # (Rust then reads it whole via the single reader).
            contig_lengths = {
                chrom: int(length)
                for chrom, length in zip(v.seqnames, getattr(v, "seqlens", []) or [])
                if length is not None and int(length) > 0
            }
            region_ranges = [
                (chrom, 0, contig_lengths[chrom])
                for chrom in contigs
                if chrom in contig_lengths
            ]
        if not contigs:
            raise ValueError(f"No variants found in {source}.")

        reference_path = None if no_reference else str(reference)
        flds = _resolve_fields(str(source), info_fields, format_fields)
        info = [t for t in flds if t[1] == "info"]
        format_ = [t for t in flds if t[1] == "format"]
        _validate_check_ref(check_ref)

        # `None` means a DETECTED budget, not unbounded. Unbounded preserves
        # exactly the biobank-scale OOM exposure the byte-budgeted planner
        # exists to remove. Detection itself is an optimization, though, not
        # a requirement -- it raises RuntimeError whenever there is no cgroup
        # limit AND no readable /proc/meminfo, which is every macOS run (this
        # project ships an osx-arm64 wheel) and any host without /proc. A
        # detection failure must not turn into a hard failure of the whole
        # conversion: fall back to unconstrained (core-bound-only) planning,
        # same as the pre-`max_mem` behavior, and say so.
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

        from ._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            result = _core.run_conversion_pipeline(
                vcf_path=str(source),
                reference_path=reference_path,
                output_dir=str(out),
                regions=RegionSpec(
                    chroms=contigs,
                    samples=selected_samples,
                    region_ranges=region_ranges,
                    regions_overlap=regions_overlap,
                ),
                fields=FieldSpec(info=info, format=format_),
                plan=PlanSettings(
                    chunk_size=chunk_size,
                    max_threads=threads,  # None => auto
                    long_allele_capacity=long_allele_capacity,
                    max_mem_bytes=max_mem_bytes,
                ),
                ploidy=ploidy,
                skip_out_of_scope=skip_out_of_scope,
                signatures=signatures,
                check_ref=check_ref,
                tuning=tuning,
                log_filter=log_filter,
                log_level=level,
                receiver=rx,
            )
        if signatures:
            _stamp_converted_store(out)
        return result

    @classmethod
    def from_pgen(
        cls,
        out: str | Path,
        source: str | Path,
        reference: str | Path | None = None,
        *,
        regions: "str | tuple[str, int, int] | PathLike | object | None" = None,
        samples: "str | Sequence[str] | PathLike | None" = None,
        merge_overlapping: bool = False,
        regions_overlap: "Literal['pos', 'record', 'variant']" = "pos",
        no_reference: bool = False,
        skip_out_of_scope: bool = False,
        chunk_size: int | None = None,
        max_mem: int | str | None = None,
        threads: int | None = None,
        overwrite: bool = False,
        long_allele_capacity: int = 8 * 1024 * 1024,
        signatures: bool = False,
        dosages: "Sequence[DosageField] | None" = None,
        check_ref: Literal["e", "x"] = "e",
        progress: bool = False,
        tuning: Tuning | None = None,
        log_level: str | int = "info",
        log_filter: str | None = None,
    ) -> int:
        """Convert a PLINK2 PGEN to an SVAR2 store.

        Genotypes are read through the ``pgenlib`` package; variant metadata comes
        from the sibling ``.pvar``/``.pvar.zst`` and sample names from the ``.psam``.

        Exactly one of `reference` or `no_reference=True` is required, with the same
        meaning as :meth:`from_vcf`: with a reference, indels are validated against
        and left-aligned to the FASTA; with `no_reference`, both are skipped and the
        input is trusted to be already normalized. Returns the number of
        out-of-scope (symbolic/breakend) ALTs dropped (0 unless `skip_out_of_scope`).

        PGEN is diploid, so there is no `ploidy` parameter.

        chunk_size: variants per conversion chunk. Defaults to a value derived from
        a memory budget, since a chunk costs
        ``chunk_size * (n_samples * 2 / 8 + n_dosage_fields * n_samples * 12)``
        bytes -- the packed dense grid plus, per dosage field, the 4 B staged
        value and the 8 B of raw buffer the reader holds for the chunk's
        lifetime.

        max_mem: byte budget the concurrency planner may use, as an int or a
        string like `"64GiB"` (see `parse_memory`). **This is a
        WHOLE-PROCESS planning budget** -- concurrent-contig count is chosen
        so cohort baseline memory plus each concurrent contig's in-flight
        chunk buffers fit inside it, in addition to the existing core-count
        bound (also capped at 8 concurrent contigs regardless of budget).
        **Same meaning as** :meth:`from_vcf`'s `max_mem` -- both pipelines
        have a fitted concurrency planner and spend the budget on
        concurrency the same way, just with separately-fitted RAM-law
        coefficients (a PGEN chunk decodes both haplotypes at once, so its
        per-variant cost is higher). `from_vcf_list`'s `max_mem` means the
        same whole-process budget too, but that path has no concurrency
        planner to spend it on (its contigs run strictly sequentially), so
        it derives its own per-chunk `chunk_size` from the budget instead
        (see its docstring). Here the budget buys concurrency and
        `chunk_size` keeps its own independent default. **`None` (the
        default) means a DETECTED budget** -- 80% of the cgroup memory limit
        (or `/proc/meminfo` total outside a cgroup) -- **not unbounded**.
        This is a deliberate default behavior change: unbounded planning
        preserves exactly the biobank-scale OOM exposure the byte-budgeted
        planner exists to remove. If detection itself fails (no cgroup limit
        and no readable `/proc/meminfo` -- always true on macOS, and this
        project ships an osx-arm64 wheel), a warning is emitted and planning
        falls back to the old core-bound-only behavior rather than raising.
        Pass an explicit value to raise or lower the budget, or a very large
        value to approximate unbounded planning. Note the practical floor:
        the planner's RAM law has a fixed cohort-baseline term of roughly
        2.7 GB (PGEN's own fitted coefficients, higher than `from_vcf`'s
        ~457 MB), so any budget that can't cover baseline plus one
        concurrent contig's chunk buffers is rejected with a `ValueError`
        even for a tiny cohort. That baseline term also scales with cohort
        size (`~0.0158 MB/sample`), so this floor is not just a small-cohort
        curiosity: at ~500k samples the baseline alone predicts ~10.6 GB,
        so a *detected* budget (80% of a smaller host's RAM) will reject
        the conversion outright -- pass an explicit `max_mem` sized to the
        host in that case.

        `regions` restricts conversion to one or more `.pvar` variant-index
        ranges. Region strings use Genoray's existing convention:
        ``"chrom:start-end"`` is 1-based inclusive and is converted to a
        0-based half-open interval; tuple/BED/frame inputs are already 0-based
        half-open. Overlapping regions raise unless `merge_overlapping=True`.

        `regions_overlap` controls which variants a region keeps, matching
        bcftools --regions-overlap: "pos" (POS inside [start,end)), "record"
        (POS in [start,end+1), so an indel at the region's last base is
        kept), or "variant" (the anchor-trimmed variant extent overlaps the
        region). In "variant" mode a multiallelic record is kept whole if ANY
        of its alleles truly overlaps the region; individual non-overlapping
        alleles are not dropped.

        `samples` selects and reorders `.psam` samples by name, preserving
        caller order and de-duplicating first occurrences -- the store's
        `available_samples` (and every decoded column) matches that order
        exactly, regardless of each sample's original `.psam` position.

        `dosages` stores one or more ``.pgen`` dosage tracks as SVAR2 FORMAT
        fields, in addition to (never instead of) the hardcalls read as usual.
        Each :class:`DosageField` names its ``source``: ``"self"`` reads the
        dosage track from `source` itself (the same file supplying hardcalls),
        while a separate ``.pgen`` path reads dosages from that file instead
        (e.g. a VAF/CCF track kept apart because pgenlib derives hardcalls
        from dosage when both live in one file). A separate dosage file's
        ``.psam`` samples must match `source`'s exactly, same names in the
        same order, and its ``.pvar`` must align 1:1 on variant count with
        `source`'s. Like every FORMAT field, dosages are
        genotype-aligned: under var_key routing a non-carrier's dosage is
        dropped from the store.

        Not supported (and silently ignored rather than errored, where noted):

        - **INFO fields.** ``.pvar`` INFO extraction is not implemented.

        Haplotype resolution for *unphased* heterozygotes follows the allele-code
        order ``pgenlib`` returns — the same caveat :meth:`from_vcf` carries for
        unphased ``GT``.

        check_ref: policy for a record whose REF disagrees with the reference
        FASTA (ignored when `no_reference=True`). `"e"` (default) raises and
        aborts the build — matching `bcftools norm --check-ref e`. `"x"` drops
        the offending record (including a REF that runs past the contig end)
        and continues, logging a per-contig count. Comparison is
        case-insensitive, so soft-masked (lowercase) reference bases match.

        progress: if True, render live write progress. In a terminal or
        Jupyter, this is a `rich` progress bar (one row per in-flight contig);
        elsewhere it falls back to compact heartbeat lines ("chr1 42%
        (12,345/29,000) ..."), throttled to roughly one line every 5s per
        contig. Regardless of `progress`, a one-line "chrom done: N kept, M
        excluded (Ts)" summary is printed per contig once it finishes,
        unless `log_level="off"`. Default False keeps writes silent aside
        from those summaries.

        `tuning`: explicit scheduling knobs (see `Tuning`), replacing the
        old `GENORAY_*` environment variables. `None` (the default) is the
        same as `Tuning()`: every knob is planner-derived. `from_pgen` pins
        `reader_workers=1` and never shards within a contig (pgenlib holds
        the GIL through decode, so sub-contig sharding is pure overhead), so
        setting `tuning.reader_workers` or `tuning.overshard` raises
        `ValueError`; `concurrent_chroms`, `dense_cap`, `merge_threads`, and
        `sample_interval` are honoured. A field you do set is honoured or
        refused -- never silently shrunk -- and is reported in the `pipeline
        config` log line tagged `explicit`; every field left `None` is
        reported tagged `planner`.

        log_level: minimum severity for structured write-time log lines --
        one of `"off"`, `"critical"`, `"error"`, `"warning"`, `"info"`
        (default), or `"debug"` (case-insensitive), or a `logging` integer
        level (or its decimal spelling, `"10"`). `"off"` disables all output, including the per-contig
        summaries and progress rendering (a pure no-op, zero overhead).
        `"critical"` is an alias for `"error"`; see `parse_log_level` for the
        exact mapping.

        log_filter: an optional `tracing`-style `EnvFilter` directive string
        (e.g. `"genoray=debug"`) applied to genoray's own stderr diagnostic
        output, independent of `log_level` (which gates the structured
        progress/summary events surfaced above). `None` (default) leaves
        stderr silent; an unparseable directive silences stderr rather than
        raising.
        """
        from genoray._pgen import _read_psam

        tuning = resolve_tuning(tuning, "pgen")

        if regions_overlap not in {"pos", "record", "variant"}:
            raise ValueError(
                "regions_overlap must be one of 'pos', 'record', or 'variant'; "
                f"got {regions_overlap!r}"
            )

        out = Path(out)
        source = Path(source)

        if (reference is None) == (not no_reference):
            raise ValueError(
                "provide exactly one of `reference` (a FASTA path) or "
                "`no_reference=True`"
            )
        if signatures and no_reference:
            raise ValueError("signatures=True requires a reference (not no_reference).")
        if out.exists() and not overwrite:
            raise FileExistsError(
                f"Output path {out} already exists. Use overwrite=True to overwrite."
            )
        if source.suffix != ".pgen":
            raise ValueError(f"Expected a .pgen file, got {source}")
        if not source.exists():
            raise FileNotFoundError(source)

        pvar = _find_pvar(source)
        psam = source.with_suffix(".psam")
        if not psam.exists():
            raise FileNotFoundError(psam)
        out.parent.mkdir(parents=True, exist_ok=True)

        all_psam_samples = cast("list[str]", _read_psam(psam).tolist())
        n_samples = len(all_psam_samples)
        if n_samples == 0:
            raise ValueError(f"No samples found in {psam}.")

        selected_samples, sample_perm, subset_idx = _pgen_sample_selection(
            samples, all_psam_samples
        )

        dosage_specs, dosage_field_tuples = _pgen_dosage_specs(dosages)

        contigs, ranges, allele_idx_offsets = _pvar_contig_ranges(pvar)
        if not contigs:
            raise ValueError(f"No variants found in {pvar}.")

        region_ranges = _normalize_svar2_regions(
            regions,
            contigs,
            merge_overlapping=merge_overlapping,
        )
        _reject_multiregion_variant(region_ranges, regions_overlap)
        if region_ranges:
            covering = _pvar_covering_ranges(
                pvar, contigs, ranges, region_ranges, regions_overlap
            )
            contigs = [c for c in contigs if c in covering]
            ranges = [covering[c] for c in contigs]
            if not contigs:
                raise ValueError(
                    f"No variants found in requested regions for {source}."
                )

        if chunk_size is None:
            # from_pgen is diploid-only (no `ploidy=` parameter).
            chunk_size = _auto_chunk_size(
                len(selected_samples), 2, n_format_fields=len(dosage_specs)
            )

        readers, dosage_readers = _open_pgen_readers(
            source,
            contigs,
            all_psam_samples,
            allele_idx_offsets,
            subset_idx,
            dosage_specs,
        )

        _validate_check_ref(check_ref)

        # `None` means a DETECTED budget, not unbounded -- unbounded preserves
        # exactly the biobank-scale OOM exposure the byte-budgeted planner
        # exists to remove. Detection is an optimization, not a requirement:
        # it raises RuntimeError when there is no cgroup limit AND no readable
        # /proc/meminfo, which is every macOS run (this project ships an
        # osx-arm64 wheel). That must not fail the whole conversion.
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

        from ._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            result = _core.run_pgen_conversion_pipeline(
                pgen_path=str(source),
                pvar_path=str(pvar),
                reference_path=None if no_reference else str(reference),
                output_dir=str(out),
                regions=RegionSpec(
                    chroms=contigs,
                    samples=selected_samples,
                    region_ranges=region_ranges,
                    regions_overlap=regions_overlap,
                ),
                plan=PlanSettings(
                    chunk_size=chunk_size,
                    max_threads=threads,  # None => auto
                    long_allele_capacity=long_allele_capacity,
                    max_mem_bytes=max_mem_bytes,
                ),
                contig_ranges=ranges,
                dosage_fields=dosage_field_tuples,
                readers=readers,
                dosage_readers=dosage_readers,
                sample_perm=sample_perm,
                skip_out_of_scope=skip_out_of_scope,
                signatures=signatures,
                check_ref=check_ref,
                tuning=tuning,
                log_filter=log_filter,
                log_level=level,
                receiver=rx,
            )
        if signatures:
            _stamp_converted_store(out)
        return result

    @classmethod
    def from_vcf_list(
        cls,
        out: str | Path,
        sources: "str | Path | Sequence[str | Path]",
        reference: str | Path | None = None,
        *,
        regions: "str | tuple[str, int, int] | PathLike | object | None" = None,
        merge_overlapping: bool = False,
        regions_overlap: "Literal['pos', 'record', 'variant']" = "pos",
        no_reference: bool = False,
        skip_out_of_scope: bool = False,
        ploidy: int = 2,
        chunk_size: int | None = None,
        max_mem: int | str | None = None,
        threads: int | None = None,
        overwrite: bool = False,
        long_allele_capacity: int = 8 * 1024 * 1024,
        signatures: bool = False,
        info_fields: "Sequence[str | InfoField] | None" = None,
        format_fields: "Sequence[str | FormatField] | None" = None,
        check_ref: Literal["e", "x"] = "e",
        progress: bool = False,
        tuning: Tuning | None = None,
        log_level: str | int = "info",
        log_filter: str | None = None,
    ) -> int:
        """Build one SVAR2 store from many **single-sample** VCFs/BCFs via a native k-way merge (no `bcftools merge`, no intermediate multi-sample VCF).

        Each file in `sources` must have exactly one sample column; that
        sample becomes one sample in the resulting store, named after its
        VCF header sample name (duplicates across files are rejected). A
        site present in some input files but absent from another is filled
        **hom-ref (`0`)** for the samples that lack it. An in-file `./.`
        (missing) call is *not* separately preserved once merged: SVAR2's
        sparse layout stores only ALT-carrying entries, so a missing hap and
        a hom-ref hap both produce zero entries and are indistinguishable
        through `decode` or `region_counts`. (The `-1` missing sentinel is a
        dense `genoray.VCF`/`genoray.PGEN` convention; it is not part of
        SVAR2's decode.)
        The merge is join-on-atom: files are merged one contig at a time by
        walking each file's already-sorted record stream in lockstep, so a
        variant is one shared row in the output store iff its normalized
        (pos, ref, alt) atom matches exactly across files, not merely its
        position.

        `sources` accepts three forms (resolved by module-level
        `_resolve_vcf_sources`):

        - a `Sequence` of paths -- explicit, in the given order.
        - a single directory `Path` -- every bgzipped VCF
          (`*.vcf.gz`/`*.vcf.bgz`) then every `*.bcf` directly inside it
          (non-recursive), each group name-sorted.
        - a single file `Path` -- if it ends in `.vcf.gz`/`.vcf.bgz`/`.bcf`,
          that one file; otherwise treated as a manifest (one path per line, blank
          and `#`-comment lines skipped, relative entries resolved against
          the manifest's directory).

        As with :meth:`from_vcf`, each input VCF's records must already be
        position-sorted per contig; an unsorted file raises `ValueError`
        naming the offending file and positions rather than silently
        corrupting the k-way merge.

        Every input file must also use the **same contig naming scheme**
        (e.g. all `chr1`-style or all `1`-style) -- the merge matches contigs
        by an exact per-file string, so a cohort mixing schemes raises
        `ValueError` up front (naming the conflicting files/spellings)
        instead of silently producing a half-hom-ref-filled store.

        Opens all `N` input files concurrently (one file descriptor per file,
        per contig); at large `N` (roughly `N > (RLIMIT_NOFILE - 64) / 2`)
        this raises `ValueError` with the `ulimit -n` remedy rather than
        htslib's more confusing "no index?" error. There is no batched/
        hierarchical merge to fall back on for very large cohorts (future
        work) -- raise the open-file limit instead.

        Exactly one of `reference` or `no_reference=True` is required, with the
        same semantics as :meth:`from_vcf`: with a reference, atoms are
        validated against it and left-aligned before merging; with
        `no_reference`, both are skipped and each atom's REF is reconstructed
        from its own record's REF bytes. **Caveat specific to this method:**
        because merging is a per-contig k-way join on normalized (pos, ref,
        alt) atoms across *independently produced* files, skipping
        left-alignment under `no_reference` means a shared site only joins
        into one output row if every input file already represents it
        identically (e.g. all inputs came from the same caller, or were all
        already run through `bcftools norm` against the same reference). Two
        files encoding the same indel differently (different anchor base,
        different padding) will NOT join under `no_reference` -- they surface
        as two separate variants in the output store instead of one shared
        row, silently. `signatures=True` requires a reference (not
        `no_reference`).

        `info_fields`/`format_fields`: same declaration API as :meth:`from_vcf`
        (resolved against the FIRST file in `sources`' header). INFO fields
        merge **first-carrier-wins**: when a site is shared across files, the
        value comes from the lowest-numbered (earliest in `sources` order)
        file that carries the atom, not the last or the max. FORMAT fields
        remain per-sample, exactly as in `from_vcf`: each sample gets its own
        file's value, and a sample that doesn't carry the atom gets the
        field's default.

        `regions` restricts the merge to one or more indexed VCF fetch
        intervals, with the same convention as :meth:`from_vcf`:
        ``"chrom:start-end"`` is 1-based inclusive (converted to 0-based
        half-open); tuple/BED/frame inputs are already 0-based half-open.
        Overlapping regions raise unless `merge_overlapping=True`.
        `regions_overlap` controls which variants a region keeps, matching
        bcftools --regions-overlap: "pos" (POS inside [start,end)), "record"
        (POS in [start,end+1), so an indel at the region's last base is
        kept), or "variant" (the anchor-trimmed variant extent overlaps the
        region). In "variant" mode a multiallelic record is kept whole if ANY
        of its alleles truly overlaps the region; individual non-overlapping
        alleles are not dropped. The mode applies identically to every input
        file in the merge.

        `from_vcf_list` has no `samples` parameter -- each input is
        single-sample and the cohort is defined by `sources`.

        Returns the number of out-of-scope (symbolic/breakend) ALTs dropped
        (0 unless `skip_out_of_scope`).

        check_ref: policy for a record whose REF disagrees with the reference
        FASTA (ignored when `no_reference=True`). `"e"` (default) raises and
        aborts the build — matching `bcftools norm --check-ref e`. `"x"` drops
        the offending record (including a REF that runs past the contig end)
        and continues, logging a per-contig count. Comparison is
        case-insensitive, so soft-masked (lowercase) reference bases match.

        chunk_size: variants per conversion chunk. When omitted (`None`,
        default), a memory-budget-derived value (`_auto_chunk_size`) is used so
        one packed dense chunk stays within a `max_mem`-derived per-chunk
        target (see `max_mem` below) — the same default `from_pgen` and
        `from_svar1` already use. Scope: this bounds only the *dense-chunk*
        term, which is a small fraction of peak RAM at typical cohort sizes.
        It is a large-cohort guardrail, not a fix for overall RAM scaling in
        the number of input files. Pass an int to override with a fixed
        count.

        max_mem: byte budget the WHOLE PROCESS may use, as an int or a string
        like `"64GiB"` (see `parse_memory`) -- **the same meaning as**
        :meth:`from_vcf`'s `max_mem`, not a per-chunk cap. **This budget only
        sizes the dense-chunk term** (below); it does NOT cap the reader's
        per-input-file overhead (`from_vcf_list` opens all `N` files at once
        per contig), which scales with the number of input files and is not
        bounded by `max_mem` at all -- see `chunk_size`'s scope note above.

        **BREAKING CHANGE:** earlier versions of `from_vcf_list` treated
        `max_mem` as a direct cap on the bytes of *one in-flight dense
        chunk*. It is now a whole-process budget, matching `from_vcf`. A call
        like ``max_mem="512MiB"`` that used to mean "let one dense chunk use
        up to 512 MiB" now means "the dense-chunk term should use at most
        512 MiB" -- which derives a MUCH smaller `chunk_size`. Re-tune any
        `max_mem` value carried over from before this change.

        `from_vcf_list` has no fitted concurrency planner the way the
        sharded `from_vcf` reader does -- its contigs convert strictly
        sequentially (`orchestrator::run_vcf_list` is a plain loop, forced
        `concurrent_chroms=1`), and there is no RAM law fitted for this
        pipeline the way :data:`RAM_BASE_MB`/:data:`RAM_PER_SAMPLE_MB`/
        :data:`RAM_KAPPA` were fitted for the sharded one. So instead of
        planning concurrency, it derives a per-chunk byte target from the
        budget:

            ``chunk_target = min(_DENSE_CHUNK_TARGET_BYTES, max_mem // (concurrent_jobs * in_flight_chunks_per_job))``

        `concurrent_jobs` and `in_flight_chunks_per_job` are **not** hardcoded
        Python literals -- they are read live from the Rust extension module
        (`_core.VCF_LIST_CONCURRENT_CHROMS`, currently `1` since contigs run
        one at a time, and `_core.VCF_LIST_DENSE_CHANNEL_CAP + 2`, currently
        `8`: the bounded reader/executor channel's capacity, plus up to one
        chunk each of the single reader thread and single executor thread may
        hold outside the channel), so this derivation cannot silently drift
        out of sync with the orchestrator's actual architecture the way a
        duplicated constant could. See `VCF_LIST_CONCURRENT_CHROMS` and
        `VCF_LIST_DENSE_CHANNEL_CAP`'s doc comments in `orchestrator.rs` for
        the full accounting. There is no cohort-independent baseline term
        (`baseline=0`): unlike the sharded path's fitted RAM law, nothing has
        been measured for this pipeline, so subtracting an invented baseline
        would look fitted without being fitted. `_DENSE_CHUNK_TARGET_BYTES`
        (~256 MiB) stays a **ceiling**: a large budget cannot grow chunks past
        today's size (so this cannot regress a cohort that is currently
        fine), while a tight budget shrinks `chunk_target` -- and therefore
        `chunk_size` -- below it.

        The resulting per-chunk target is still a worst-case ceiling on top of
        that: `_auto_chunk_size` assumes every variant routes dense, so
        cohorts whose variants route sparse (e.g. private somatic calls) use
        considerably less than the budget allows.

        **`None` (the default) means a DETECTED budget** -- same 80%-of-cgroup
        (or `/proc/meminfo`) detection `from_vcf` uses, **not unbounded**. If
        detection fails (no cgroup limit and no readable `/proc/meminfo` --
        always true on macOS), a warning is emitted and `chunk_size` derivation
        falls back to the historical fixed `_DENSE_CHUNK_TARGET_BYTES` target
        rather than raising. Detection (and this whole `max_mem` derivation)
        is only attempted when `chunk_size` is left at its default `None` --
        it is ignored entirely, without even a detection attempt, when
        `chunk_size` is passed explicitly.

        For large multi-contig merges, also consider setting
        ``MALLOC_ARENA_MAX`` in the environment -- see the note below.

        Note:
            Peak RSS on very large multi-contig merges is dominated by glibc
            arena behaviour, not by live data: glibc sizes its arena count from
            the *machine's* core count (8 x ncores, so 768 on a 96-core node)
            and never unmaps a heap once created.

            Setting ``MALLOC_ARENA_MAX=2`` in the environment *before* the
            process starts can help -- measured 9.20 GB -> 6.89 GB peak on a
            3-contig, 1000-file merge at no time cost. It is **not** a safe
            default: with thousands of concurrent readers contending on two
            arena locks the same knob measured 12% *worse* RAM and **73%
            slower** on a 4000-file single-contig merge. Measure before
            adopting it.

        progress: if True, render live write progress. In a terminal or
        Jupyter, this is a `rich` progress bar (one row per in-flight contig);
        elsewhere it falls back to compact heartbeat lines ("chr1 42%
        (12,345/29,000) ..."), throttled to roughly one line every 5s per
        contig. Regardless of `progress`, a one-line "chrom done: N kept, M
        excluded (Ts)" summary is printed per contig once it finishes,
        unless `log_level="off"`. Default False keeps writes silent aside
        from those summaries.

        `tuning`: explicit scheduling knobs (see `Tuning`), replacing the
        old `GENORAY_*` environment variables. `None` (the default) is the
        same as `Tuning()`: every knob is planner-derived. `from_vcf_list`
        walks contigs strictly sequentially by design, so it accepts only
        `dense_cap`, `merge_threads`, and `sample_interval` -- setting
        `concurrent_chroms`, `reader_workers`, or `overshard` raises
        `ValueError`. A field you do set is honoured or refused -- never
        silently shrunk -- and is reported in the `pipeline config` log line
        tagged `explicit`; every field left `None` is reported tagged
        `planner`.

        log_level: minimum severity for structured write-time log lines --
        one of `"off"`, `"critical"`, `"error"`, `"warning"`, `"info"`
        (default), or `"debug"` (case-insensitive), or a `logging` integer
        level (or its decimal spelling, `"10"`). `"off"` disables all output, including the per-contig
        summaries and progress rendering (a pure no-op, zero overhead).
        `"critical"` is an alias for `"error"`; see `parse_log_level` for the
        exact mapping.

        log_filter: an optional `tracing`-style `EnvFilter` directive string
        (e.g. `"genoray=debug"`) applied to genoray's own stderr diagnostic
        output, independent of `log_level` (which gates the structured
        progress/summary events surfaced above). `None` (default) leaves
        stderr silent; an unparseable directive silences stderr rather than
        raising.
        """
        tuning = resolve_tuning(tuning, "vcf_list")

        if regions_overlap not in {"pos", "record", "variant"}:
            raise ValueError(
                "regions_overlap must be one of 'pos', 'record', or 'variant'; "
                f"got {regions_overlap!r}"
            )

        out = Path(out)

        if (reference is None) == (not no_reference):
            raise ValueError(
                "provide exactly one of `reference` (a FASTA path) or "
                "`no_reference=True`"
            )
        if signatures and no_reference:
            raise ValueError("signatures=True requires a reference (not no_reference).")
        if out.exists() and not overwrite:
            raise FileExistsError(
                f"Output path {out} already exists. Use overwrite=True to overwrite."
            )

        paths = _resolve_vcf_sources(sources)
        _check_fd_budget(len(paths))
        out.parent.mkdir(parents=True, exist_ok=True)

        samples, per_file_contigs = _probe_vcf_list(paths)
        contig_set = {c for _p, cs in per_file_contigs for c in cs}

        contigs = natsorted(contig_set)
        if not contigs:
            raise ValueError("No variants found in any input.")

        region_ranges = _normalize_svar2_regions(
            regions,
            sorted(contig_set),
            merge_overlapping=merge_overlapping,
        )
        _reject_multiregion_variant(region_ranges, regions_overlap)
        if regions is not None:
            ranges_by_contig: dict[str, list[tuple[int, int]]] = {}
            for chrom, start, end in region_ranges:
                ranges_by_contig.setdefault(chrom, []).append((start, end))
            contigs = [c for c in contigs if c in ranges_by_contig]
            if not contigs:
                raise ValueError("No requested regions match any input contig.")
            region_ranges = [
                (chrom, start, end)
                for chrom in contigs
                for start, end in ranges_by_contig[chrom]
            ]

        # Field specs are resolved against the FIRST file's header -- every
        # input is single-sample and expected to share a header schema (same
        # assumption the reference/samples handling already makes).
        flds = _resolve_fields(str(paths[0]), info_fields, format_fields)
        info = [t for t in flds if t[1] == "info"]
        format_ = [t for t in flds if t[1] == "format"]

        _validate_check_ref(check_ref)

        if chunk_size is None:
            # `max_mem` only feeds this derivation, so it -- and any
            # memory-budget DETECTION, which has an observable side effect
            # (a warning on failure) -- must be attempted only when
            # chunk_size is actually being derived. An explicit chunk_size
            # means max_mem's derived target is never consulted (matches the
            # docstring: "ignored when chunk_size is passed explicitly"), so
            # skip detection entirely rather than warn about a derivation
            # that isn't happening. (This block previously ran
            # unconditionally above this `if`, which produced exactly that
            # misleading warning for a caller passing an explicit chunk_size
            # on a host where memory-budget detection fails -- regression
            # test: test_from_vcf_list_explicit_chunk_size_skips_max_mem_detection.)
            #
            # `max_mem` is a WHOLE-PROCESS budget here too -- same meaning
            # and same detect/fall-back shape as `from_vcf` (see its comment
            # above `if max_mem is None:`). Detection failure is a lost
            # optimization, not a hard error: fall back to
            # `_auto_chunk_size`'s historical fixed dense-chunk target
            # (`chunk_target_bytes = None` below) rather than raising.
            if max_mem is None:
                try:
                    max_mem_bytes = detect_memory_budget()
                except RuntimeError as e:
                    warnings.warn(
                        f"could not detect a memory budget ({e}); deriving "
                        "chunk_size from the historical fixed dense-chunk "
                        "target instead. Pass max_mem explicitly to plan "
                        "against a byte budget.",
                        stacklevel=2,
                    )
                    max_mem_bytes = None
            else:
                max_mem_bytes = parse_memory(max_mem)

            # Derive a per-chunk byte target from the whole-process budget --
            # see the `max_mem` docstring above for the full derivation and
            # why `concurrent_jobs`/`in_flight_chunks_per_job` have the
            # values they do. `_DENSE_CHUNK_TARGET_BYTES` is a CEILING so a
            # large budget can't grow chunks past today's size; only a tight
            # budget shrinks them.
            if max_mem_bytes is None:
                chunk_target_bytes = None  # _auto_chunk_size treats None as the ceiling
            else:
                chunk_target_bytes = min(
                    _DENSE_CHUNK_TARGET_BYTES,
                    max_mem_bytes
                    // (_VCF_LIST_CONCURRENT_JOBS * _VCF_LIST_IN_FLIGHT_CHUNKS_PER_JOB),
                )
            # Budget-derive so a packed dense chunk stays within that target
            # regardless of cohort size -- a fixed 25k chunk's dense RAM
            # grows linearly in the number of input files (issue #120).
            chunk_size = _auto_chunk_size(
                len(samples),
                ploidy,
                n_format_fields=len(format_),
                max_mem=chunk_target_bytes,
            )

        # Per-contig, per-file membership: `contig_membership[c][i]` is True iff
        # paths[i] has records on contigs[c]. Built from the SAME cyvcf2 probe
        # (`per_file_contigs`) that produced the contig union above, so Rust
        # never opens/seeks a file for a contig it has no records on. This is
        # what fixes issue #122: a cohort-shared header declares every contig in
        # every file, but a file with no records on a contig (e.g. a female
        # sample has no somatic chrY) makes rust-htslib's seek raise -- while
        # cyvcf2 (hence this probe) just returns empty. `per_file_contigs` is
        # parallel to `paths` (built in the same order above), so the inner
        # list is parallel to the paths list passed to Rust.
        contig_membership = [
            [contig in file_contigs for _p, file_contigs in per_file_contigs]
            for contig in contigs
        ]

        from ._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            result = _core.run_vcf_list_conversion_pipeline(
                vcf_paths=[str(p) for p in paths],
                reference_path=None if no_reference else str(reference),
                output_dir=str(out),
                regions=RegionSpec(
                    chroms=contigs,
                    samples=samples,
                    region_ranges=region_ranges,
                    regions_overlap=regions_overlap,
                ),
                fields=FieldSpec(info=info, format=format_),
                # No `max_mem_bytes`: the merge path plans by core count only,
                # and passing one is rejected rather than ignored (#200).
                plan=PlanSettings(
                    chunk_size=chunk_size,
                    max_threads=threads,  # None => auto
                    long_allele_capacity=long_allele_capacity,
                ),
                contig_membership=contig_membership,
                ploidy=ploidy,
                skip_out_of_scope=skip_out_of_scope,
                signatures=signatures,
                check_ref=check_ref,
                tuning=tuning,
                log_filter=log_filter,
                log_level=level,
                receiver=rx,
            )
        if signatures:
            _stamp_converted_store(out)
        return result

    @classmethod
    def from_svar1(
        cls,
        out: str | Path,
        source: str | Path,
        reference: str | Path | None = None,
        *,
        regions: "str | tuple[str, int, int] | PathLike | object | None" = None,
        samples: "str | Sequence[str] | PathLike | None" = None,
        merge_overlapping: bool = False,
        regions_overlap: "Literal['pos', 'record', 'variant']" = "pos",
        no_reference: bool = False,
        skip_out_of_scope: bool = False,
        chunk_size: int | None = None,
        threads: int | None = None,
        overwrite: bool = False,
        long_allele_capacity: int = 8 * 1024 * 1024,
        signatures: bool = False,
        fields: "Sequence[str] | None" = None,
        check_ref: Literal["e", "x"] = "e",
        progress: bool = False,
        tuning: Tuning | None = None,
        log_level: str | int = "info",
        log_filter: str | None = None,
    ) -> int:
        """Convert a SVAR1 (``SparseVar``) store to an SVAR2 store natively.

        Reads no VCF and no htslib: SVAR1 is already sparse, so this reconstructs
        variant records from SVAR1's arrays and reuses the same conversion spine
        as :meth:`from_vcf`.

        Exactly one of `reference` or `no_reference=True` is required, same meaning
        as :meth:`from_vcf`. `ploidy` is read from SVAR1's metadata. Returns the
        number of out-of-scope (symbolic/breakend) ALTs dropped.

        Only **biallelic** SVAR1 stores are supported (SVAR1's ``geno==1`` model);
        multiallelic input raises. `fields` selects which SVAR1 FORMAT fields
        (e.g. ``dosages``) are carried through: `None` (default) carries all of
        them, matching prior behavior; `[]` carries none; a subset of names
        carries only those. An unknown name raises `ValueError` listing the
        available fields. ``mutcat`` is never selectable this way and is always
        dropped (pass `signatures=True` to recompute signatures from the
        reference). Because SVAR1 discarded non-carrier FORMAT values, a
        dense-routed variant's non-carrier cells are filled with the field's
        default/missing sentinel — field output is byte-identical to
        :meth:`from_vcf` only for var_key (carrier-only) routing.

        chunk_size: variants per conversion chunk. `None` (default) derives
        one from cohort width the same way as `from_pgen`/`from_vcf_list`
        (`_auto_chunk_size`), budgeting both the packed presence grid and the
        FORMAT values `fields` carries -- so a wide `fields` set shrinks the
        chunk instead of overshooting the dense-chunk target.

        check_ref: policy for a record whose REF disagrees with the reference
        FASTA (ignored when `no_reference=True`). `"e"` (default) raises and
        aborts the build — matching `bcftools norm --check-ref e`. `"x"` drops
        the offending record (including a REF that runs past the contig end)
        and continues, logging a per-contig count. Comparison is
        case-insensitive, so soft-masked (lowercase) reference bases match.

        `regions` restricts conversion to one or more genomic ranges. Region
        strings use Genoray's existing convention: ``"chrom:start-end"`` is
        1-based inclusive and is converted to a 0-based half-open interval;
        tuple/BED/frame inputs are already 0-based half-open. Overlapping
        regions raise unless `merge_overlapping=True`. Unlike :meth:`from_pgen`,
        SVAR1 has no on-disk covering-range index to narrow against, so a
        selected contig's local variants are still scanned in full -- the
        per-record filter (in the Rust `Svar1RecordSource`) is what actually
        restricts the output.

        `regions_overlap` controls which variants a region keeps, matching
        bcftools --regions-overlap: "pos" (POS inside [start,end)), "record"
        (POS in [start,end+1), so an indel at the region's last base is
        kept), or "variant" (the anchor-trimmed variant extent overlaps the
        region). In "variant" mode a multiallelic record is kept whole if ANY
        of its alleles truly overlaps the region; individual non-overlapping
        alleles are not dropped. (SVAR1 is itself biallelic-only, so this only
        ever judges a single ALT.)

        `samples` selects and reorders SVAR1 samples by name, preserving
        caller order and de-duplicating first occurrences -- the store's
        `available_samples` (and every decoded column) matches that order
        exactly, regardless of each sample's original SVAR1 position.

        progress: if True, render live write progress. In a terminal or
        Jupyter, this is a `rich` progress bar (one row per in-flight contig);
        elsewhere it falls back to compact heartbeat lines ("chr1 42%
        (12,345/29,000) ..."), throttled to roughly one line every 5s per
        contig. Regardless of `progress`, a one-line "chrom done: N kept, M
        excluded (Ts)" summary is printed per contig once it finishes,
        unless `log_level="off"`. Default False keeps writes silent aside
        from those summaries.

        `tuning`: explicit scheduling knobs (see `Tuning`), replacing the
        old `GENORAY_*` environment variables. `None` (the default) is the
        same as `Tuning()`: every knob is planner-derived. `from_svar1`
        never shards within a contig, so setting `tuning.reader_workers` or
        `tuning.overshard` raises `ValueError`; `concurrent_chroms`,
        `dense_cap`, `merge_threads`, and `sample_interval` are honoured. A
        field you do set is honoured or refused -- never silently shrunk --
        and is reported in the `pipeline config` log line tagged `explicit`;
        every field left `None` is reported tagged `planner`.

        log_level: minimum severity for structured write-time log lines --
        one of `"off"`, `"critical"`, `"error"`, `"warning"`, `"info"`
        (default), or `"debug"` (case-insensitive), or a `logging` integer
        level (or its decimal spelling, `"10"`). `"off"` disables all output, including the per-contig
        summaries and progress rendering (a pure no-op, zero overhead).
        `"critical"` is an alias for `"error"`; see `parse_log_level` for the
        exact mapping.

        log_filter: an optional `tracing`-style `EnvFilter` directive string
        (e.g. `"genoray=debug"`) applied to genoray's own stderr diagnostic
        output, independent of `log_level` (which gates the structured
        progress/summary events surfaced above). `None` (default) leaves
        stderr silent; an unparseable directive silences stderr rather than
        raising.
        """
        from genoray._svar import SparseVar
        from genoray._sample_select import _normalize_samples

        tuning = resolve_tuning(tuning, "svar1")

        if regions_overlap not in {"pos", "record", "variant"}:
            raise ValueError(
                "regions_overlap must be one of 'pos', 'record', or 'variant'; "
                f"got {regions_overlap!r}"
            )

        out = Path(out)
        source = Path(source)

        if (reference is None) == (not no_reference):
            raise ValueError(
                "provide exactly one of `reference` (a FASTA path) or "
                "`no_reference=True`"
            )
        if signatures and no_reference:
            raise ValueError("signatures=True requires a reference (not no_reference).")
        if out.exists() and not overwrite:
            raise FileExistsError(
                f"Output path {out} already exists. Use overwrite=True to overwrite."
            )
        if not source.exists():
            raise FileNotFoundError(source)

        sv1 = SparseVar(source)
        if not sv1._is_biallelic:
            raise ValueError(
                "from_svar1 supports only biallelic SVAR1 stores; this store has "
                "multiallelic variants. Re-create it biallelically first."
            )
        meta_samples, ploidy, contigs, fields_meta = _read_svar1_metadata(source)
        if len(meta_samples) == 0:
            raise ValueError(f"No samples found in {source}.")

        # `sample_idx[out_s]` = the ORIGINAL SVAR1 sample index that output
        # column `out_s` (`selected_samples[out_s]`) reads from. Identity when
        # no subsetting is requested, so the Rust bucket remap is a no-op.
        if samples is None:
            selected_samples = meta_samples
            sample_idx = list(range(len(meta_samples)))
        else:
            selected_samples = _normalize_samples(samples, meta_samples)
            if not selected_samples:
                raise ValueError("from_svar1 requires at least one sample")
            sample_pos = {s: i for i, s in enumerate(meta_samples)}
            sample_idx = [sample_pos[s] for s in selected_samples]

        # `_svar1_index_arrays` must see the FULL contig list to compute
        # correct GLOBAL variant-id starts (the CSR spans the whole store) --
        # any region-based contig filtering happens AFTER, on its parallel
        # per-contig outputs, never by re-deriving `starts` from a narrowed
        # contig list.
        (
            starts,
            lens,
            pos_pc,
            ref_bytes_pc,
            ref_off_pc,
            alt_bytes_pc,
            alt_off_pc,
        ) = _svar1_index_arrays(source, contigs)

        region_ranges = _normalize_svar2_regions(
            regions,
            contigs,
            merge_overlapping=merge_overlapping,
        )
        _reject_multiregion_variant(region_ranges, regions_overlap)
        if region_ranges:
            region_contigs = {c for c, _, _ in region_ranges}
            keep = [i for i, c in enumerate(contigs) if c in region_contigs]
            if not keep:
                raise ValueError(
                    f"No variants found in requested regions for {source}."
                )
            contigs = [contigs[i] for i in keep]
            starts = [starts[i] for i in keep]
            lens = [lens[i] for i in keep]
            pos_pc = [pos_pc[i] for i in keep]
            ref_bytes_pc = [ref_bytes_pc[i] for i in keep]
            ref_off_pc = [ref_off_pc[i] for i in keep]
            alt_bytes_pc = [alt_bytes_pc[i] for i in keep]
            alt_off_pc = [alt_off_pc[i] for i in keep]

        if fields is None:
            selected_fields = fields_meta  # carry all (lossless migration)
        else:
            available = [n for n in fields_meta if n != "mutcat"]
            unknown = [n for n in fields if n not in available]
            if unknown:
                raise ValueError(
                    f"unknown SVAR1 field(s) {unknown}; available: {sorted(available)}"
                )
            selected_fields = {n: fields_meta[n] for n in fields}

        format_tuples, src_dtypes = _svar1_fields_manifest(selected_fields)

        if chunk_size is None:
            # Every SVAR1 custom field is FORMAT and is staged at 4 B per
            # (variant, sample, field), so the manifest length is the count the
            # budget needs -- `fields=None` carries all of them. Passing 0 here
            # sized the chunk against the packed grid alone, which the FORMAT
            # term outweighs by `32 * F / ploidy` (#157).
            chunk_size = _auto_chunk_size(
                len(selected_samples), ploidy, n_format_fields=len(format_tuples)
            )

        out.parent.mkdir(parents=True, exist_ok=True)
        _validate_check_ref(check_ref)

        from ._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            result = _core.run_svar1_conversion_pipeline(
                svar1_dir=str(source),
                reference_path=None if no_reference else str(reference),
                output_dir=str(out),
                regions=RegionSpec(
                    chroms=contigs,
                    samples=selected_samples,
                    region_ranges=region_ranges,
                    regions_overlap=regions_overlap,
                ),
                # No `max_mem_bytes`: this path plans by core count only, and
                # passing one is rejected rather than ignored (#200).
                plan=PlanSettings(
                    chunk_size=chunk_size,
                    max_threads=threads,  # None => auto
                    long_allele_capacity=long_allele_capacity,
                ),
                contig_starts=starts,
                contig_lens=lens,
                pos_per_contig=pos_pc,
                ref_bytes_per_contig=ref_bytes_pc,
                ref_offsets_per_contig=ref_off_pc,
                alt_bytes_per_contig=alt_bytes_pc,
                alt_offsets_per_contig=alt_off_pc,
                format_fields=format_tuples,
                format_src_dtypes=src_dtypes,
                sample_idx=sample_idx,
                ploidy=ploidy,
                skip_out_of_scope=skip_out_of_scope,
                signatures=signatures,
                check_ref=check_ref,
                tuning=tuning,
                log_filter=log_filter,
                log_level=level,
                receiver=rx,
            )
        if signatures:
            _stamp_converted_store(out)
        return result


def _stamp_converted_store(path: str | PathLike[str]) -> None:
    """Stamp the current mutcat version on a store whose sidecars Rust just wrote.

    A crash between the Rust conversion and this stamp leaves a store that reads
    stale -- safe, and ``annotate_mutations`` recovers it.
    """
    path = Path(path)
    contigs = json.loads((path / "meta.json").read_text())["contigs"]
    _stamp_mutcat_meta(path, contigs, strand=False)


def _pgen_sample_selection(
    samples: "str | Sequence[str] | PathLike | None", all_psam_samples: list[str]
) -> "tuple[list[str], list[int], NDArray[np.uint32] | None]":
    """`(selected_samples, sample_perm, subset_idx)` for a PGEN `samples=`.

    Shared by `SparseVar2.from_pgen` and `SparseVar3.from_pgen`.
    """
    from genoray._sample_select import _normalize_samples

    n_samples = len(all_psam_samples)
    # `sample_perm[out]` = the position, within the sorted subset pgenlib
    # returns after `change_sample_subset`, that output column `out`
    # (caller order) should read from. Identity when no subsetting is
    # requested, so the Rust gather is byte-identical to a plain copy.
    subset_idx: "NDArray[np.uint32] | None" = None
    if samples is None:
        selected_samples = all_psam_samples
        sample_perm = list(range(n_samples))
    else:
        selected_samples = _normalize_samples(samples, all_psam_samples)
        if not selected_samples:
            raise ValueError("from_pgen requires at least one sample")
        psam_index = {s: i for i, s in enumerate(all_psam_samples)}
        sel_idx = [psam_index[s] for s in selected_samples]
        sorted_idx = sorted(set(sel_idx))
        pos_in_sorted = {orig: k for k, orig in enumerate(sorted_idx)}
        sample_perm = [pos_in_sorted[i] for i in sel_idx]
        subset_idx = np.asarray(sorted_idx, dtype=np.uint32)
    return selected_samples, sample_perm, subset_idx


def _pgen_dosage_specs(
    dosages: "Sequence[DosageField] | None",
) -> "tuple[list[DosageField], list[tuple[str, str, str, str, float | None]]]":
    """Validate dosage field names; return the specs and their field tuples."""
    from genoray._svar2_fields import _dosage_field_to_tuple

    dosage_specs = list(dosages) if dosages is not None else []
    # Reject duplicate / reserved names up front, before any reader is
    # opened -- mirrors the from_vcf/from_vcf_list field-spec guards.
    seen_names: set[str] = set()
    for df in dosage_specs:
        if df.name == "mutcat":
            raise ValueError("dosage field name 'mutcat' is reserved")
        if df.name in seen_names:
            raise ValueError(f"duplicate dosage field name {df.name!r}")
        seen_names.add(df.name)
    dosage_field_tuples = [_dosage_field_to_tuple(df) for df in dosage_specs]
    return dosage_specs, dosage_field_tuples


def _open_pgen_readers(
    source: Path,
    contigs: list[str],
    all_psam_samples: list[str],
    allele_idx_offsets: NDArray[np.uintp],
    subset_idx: "NDArray[np.uint32] | None",
    dosage_specs: "list[DosageField]",
) -> tuple[list[list[object]], list[list[list[object]]]]:
    """Open the hardcall and dosage `pgenlib.PgenReader`s for `contigs`.

    One hardcall reader per contig (P=1) and, per contig, one dosage reader per
    dosage field. Validates separate dosage files.

    Shared by `SparseVar2.from_pgen` and `SparseVar3.from_pgen`.
    """
    import pgenlib

    from genoray._pgen import _read_psam

    n_samples = len(all_psam_samples)

    # A pool of P readers per contig: readers seek independently, so
    # concurrent shards (and concurrent contigs) must not share one. The
    # Rust side caps the actual shard count at
    # `min(processing_threads, len(pool))`, so `len(pool)` also bounds
    # intra-contig sharding. `allele_idx_offsets` is required (not just
    # used) once any variant in the file is multiallelic -- it is a
    # file-wide array, so every reader is constructed with the same one.
    # Readers are ALWAYS constructed with the full `.psam` sample count
    # (`n_samples`) -- the file's raw on-disk cohort size, independent of any
    # `samples=` subset, which is applied afterwards via change_sample_subset.
    #
    # P == 1 => PGEN sub-contig sharding is DISABLED (single reader per
    # contig, byte-identical to the serial path). Rationale, from a
    # reproducible sweep on carter-cn-02 over chr21c (~1M variants x 3202
    # samples): single-reader conversion is already fast (~33s) and is
    # bound by the shared executor/writer + reference I/O, NOT by pgenlib
    # decode. So sub-contig sharding cannot beat that floor -- measured
    # threads=24 sharding is NET SLOWER (44.9s vs 32.6s, 0.73x) because
    # concurrent readers add coordination overhead and, on `pgenlib`<0.92,
    # serialize on the CPython GIL (verified: 0 `nogil`/`prange` in
    # 0.91.0's .pyx). Nor does bumping to a GIL-releasing pgenlib help:
    # 0.94.1 parallelizes `read_alleles_range` decode via `prange`
    # (nogil=True), yet the same conversion is unchanged at ~33s across
    # OMP_NUM_THREADS 1..32 -- decode isn't the bottleneck, so the internal
    # parallelism buys nothing here. (An earlier 273s/340s serial/sharded
    # pair was a cluster-contention artifact and does not reproduce; the
    # slower-when-sharded conclusion holds at both scales.) The intra-contig
    # sharding machinery (plan_pgen_units, per-ordinal readers) is retained
    # and validated byte-identical at 1M-variant scale for re-enablement
    # only if a future reader/executor change shifts the bottleneck onto
    # decode. See docs/roadmap/svar2-conversion-decision-2026-07-15.md and
    # memory `pgenlib-holds-gil-sharded-reads`.
    P = 1
    readers = [
        [
            pgenlib.PgenReader(
                bytes(source), n_samples, allele_idx_offsets=allele_idx_offsets
            )
            for _ in range(P)
        ]
        for _ in contigs
    ]
    if subset_idx is not None:
        # `readers` is nested (a per-shard pool per contig, P readers each),
        # so subset every reader in every pool.
        for pool in readers:
            for r in pool:
                r.change_sample_subset(subset_idx)

    # Resolve each dosage field's (dpath, d_offsets) ONCE, up front -- this
    # depends only on `df`, not on contig/shard, so doing it inside the
    # contig/shard loop below would re-validate the `.psam` and re-parse
    # the entire separate-file `.pvar` once per contig for no reason.
    # Running this pre-pass unconditionally (even if `contigs` is empty)
    # is a slight improvement: validation now always fires.
    dosage_dpath_offsets: list[tuple[Path, object]] = []
    for df in dosage_specs:
        if df.source == "self":
            dpath = source
            d_offsets = allele_idx_offsets
        else:
            dpath = Path(df.source)
            if dpath.suffix != ".pgen":
                raise ValueError(
                    f"dosage source for {df.name!r} must be a .pgen, got {dpath}"
                )
            if not dpath.exists():
                raise FileNotFoundError(dpath)
            # Separate dosage file: samples must match `source`'s
            # .psam exactly, and variant count must align 1:1 with
            # `source`'s .pvar.
            dose_psam = dpath.with_suffix(".psam")
            if not dose_psam.exists():
                raise FileNotFoundError(dose_psam)
            dose_samples = _read_psam(dose_psam).tolist()
            if dose_samples != all_psam_samples:
                raise ValueError(
                    f"dosage file {dpath} samples do not match {source} .psam"
                )
            _dc, _dr, d_offsets = _pvar_contig_ranges(_find_pvar(dpath))
            # 1:1 variant alignment: offset arrays are length
            # n_variants + 1.
            if len(d_offsets) != len(allele_idx_offsets):
                raise ValueError(
                    f"dosage file {dpath} has "
                    f"{len(d_offsets) - 1} variants; {source} has "
                    f"{len(allele_idx_offsets) - 1} variants -- "
                    ".pvar must align 1:1"
                )
            # (position/allele identity beyond count is a caller
            # precondition, not checked here.)
        dosage_dpath_offsets.append((dpath, d_offsets))

    # One dosage reader per (contig, shard, dosage_field), parallel to
    # `readers` ([contig][shard]) with an extra per-field dimension:
    # `dosage_readers[i][s]` supplies exactly one reader per `dosage_specs`
    # entry, in spec order.
    dosage_readers: list[list[list[object]]] = []
    for _contig in contigs:
        per_contig: list[list[object]] = []
        for _shard in range(P):
            per_shard: list[object] = []
            for dpath, d_offsets in dosage_dpath_offsets:
                r = pgenlib.PgenReader(
                    bytes(dpath), n_samples, allele_idx_offsets=d_offsets
                )
                if subset_idx is not None:
                    r.change_sample_subset(subset_idx)
                per_shard.append(r)
            per_contig.append(per_shard)
        dosage_readers.append(per_contig)
    return readers, dosage_readers


def _find_pvar(pgen: Path) -> Path:
    """Locate the `.pvar` / `.pvar.zst` sibling of `pgen`."""
    for suffix in (".pvar", ".pvar.zst"):
        cand = pgen.with_suffix(suffix)
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"No .pvar or .pvar.zst found next to {pgen}. "
        f"Looked for {pgen.with_suffix('.pvar')} and {pgen.with_suffix('.pvar.zst')}."
    )


def _pvar_contig_ranges(
    pvar: Path,
) -> tuple[list[str], list[tuple[int, int]], NDArray[np.uintp]]:
    """Contigs in `.pvar` file order, each one's half-open `[lo, hi)` variant index range, and the file-wide `allele_idx_offsets` array.

    The `allele_idx_offsets` array is what `pgenlib.PgenReader` requires once any
    variant in the file is multiallelic.

    `allele_idx_offsets` has length `n_variants + 1`: `offsets[0] = 0` and
    `offsets[i+1] = offsets[i] + 1 + n_alts(i)`, where `n_alts(i)` is the number of
    comma-separated ALT tokens of variant `i` -- including a variant whose ALT is
    the bare `.` sentinel (no ALT observed), which still counts as 1 token/2 total
    alleles, matching `pgenlib`'s on-disk model (see the comment at its
    computation below). It is a single, file-wide array -- every per-contig reader
    is constructed with the same one, not a per-contig slice.

    Raises if a contig's variants are not contiguous -- SVAR2 converts one contig at
    a time from a variant index range, which requires the `.pvar` to be grouped by
    contig (as plink2 always writes it).
    """
    import polars as pl

    from genoray._pgen import _scan_pvar

    df = _scan_pvar(pvar).select("#CHROM", "ALT").with_row_index("vidx").collect()

    # `_scan_pvar` opens the .pvar with `null_values="."`, so a monomorphic
    # variant's ALT ('.' -- no alternate allele observed) reads as a polars
    # null, and `.list.len()` on a null is null. Left un-guarded, `.to_numpy()`
    # would upcast to float64 (NaN for that slot) and
    # `np.cumsum(..., out=<uintp>)` would silently reinterpret that NaN as a
    # huge garbage integer -- for that variant *and every one after it*, since
    # cumsum is prefix-summed.
    #
    # The count to fill in is 1, not 0: `pgenlib`'s on-disk `allele_idx_offsets`
    # model reserves a minimum of 2 allele slots (REF + one ALT slot) per
    # variant, even when plink2 has no observed ALT to report -- the ALT
    # column's bare '.' is a *display* convention for "no ALT was observed",
    # not "no ALT slot exists". Verified directly against `pgenlib`: building
    # `allele_idx_offsets` with a 0-count (1 total allele) for a '.'-ALT
    # variant makes `PgenReader.read_alleles_range` segfault on every
    # multiallelic variant after it (offsets one short of what the file
    # actually stores); a 1-count (2 total alleles, matching every other
    # biallelic row) reads correctly and matches the VCF-derived genotypes.
    # (Rust's `PvarReader` separately empties `alts` for a '.' ALT -- that's
    # about which alleles the *conversion spine* atomizes, an independent
    # question from what `pgenlib` needs to step through the file.)
    n_alts_col = df["ALT"].str.split(",").list.len().fill_null(1)
    if n_alts_col.null_count():  # pragma: no cover - defensive, should be unreachable
        raise ValueError(
            f"Could not determine the ALT-allele count for every variant in {pvar}; "
            "expected only null ALTs (from the '.' monomorphic sentinel) to be null "
            "here, but some remained null after filling."
        )
    n_alts = n_alts_col.to_numpy()
    if n_alts.dtype.kind not in "iu" or (n_alts < 0).any():
        raise ValueError(
            f"Computed a negative or non-integer ALT-allele count while parsing {pvar} "
            f"(dtype={n_alts.dtype}); this indicates a malformed ALT column."
        )
    allele_idx_offsets = np.empty(len(n_alts) + 1, dtype=np.uintp)
    allele_idx_offsets[0] = 0
    np.cumsum(n_alts + 1, out=allele_idx_offsets[1:])

    grouped = (
        df.lazy()
        .group_by("#CHROM", maintain_order=True)
        .agg(
            pl.col("vidx").min().alias("lo"),
            pl.col("vidx").max().alias("hi"),
            pl.len().alias("n"),
        )
        .collect()
    )
    contigs: list[str] = []
    ranges: list[tuple[int, int]] = []
    for chrom, lo, hi, n in grouped.iter_rows():
        if hi - lo + 1 != n:
            raise ValueError(
                f"Contig {chrom!r} is not contiguous in {pvar} "
                f"(spans indices {lo}..{hi} but has {n} variants). "
                "SVAR2 requires a .pvar grouped by contig."
            )
        contigs.append(str(chrom))
        ranges.append((int(lo), int(hi) + 1))
    return contigs, ranges, allele_idx_offsets


def _pvar_covering_ranges(
    pvar: Path,
    contigs: list[str],
    ranges: list[tuple[int, int]],
    region_ranges: list[tuple[str, int, int]],
    regions_overlap: str,
) -> dict[str, tuple[int, int]]:
    """Narrow each contig's `[lo, hi)` variant-index range to the covering range of its `region_ranges`.

    Narrows the range from `_pvar_contig_ranges` via a searchsorted over that
    contig's `.pvar` POS column.

    This is ONLY an optimization for how much of the `.pgen`/`.pvar` gets
    scanned -- the per-record Rust filter (`PgenRecordSource`, via
    `svar2_view::keeps`/`extent_overlaps`) is the source of truth for which
    variants are actually kept. The covering range returned here MUST include
    every variant the per-record filter would keep, or a real match would
    silently never reach the reader:

    - **Upper bound** is safe to narrow for every mode: a variant whose
      0-based POS lands at or past a region's end can never overlap it --
      even a `"variant"`-mode extent can only start at or after POS, never
      before it. `"record"` mode's effective end is one base past the
      nominal end (mirrors `keeps`'s inclusive upper bound).
    - **Lower bound** is only safe to narrow for `"pos"`/`"record"` (POS-
      membership rules: a variant whose POS precedes every region's start can
      never be kept). `"variant"` mode can keep a call whose POS precedes the
      region but whose anchor-trimmed *extent* (e.g. a deletion) reaches into
      it, so the lower bound stays at the contig's original `lo`.

    Returns only the contigs with >= 1 region AND >= 1 covered variant.
    """
    from genoray._pgen import _scan_pvar

    by_contig: dict[str, list[tuple[int, int]]] = {}
    for chrom, start, end in region_ranges:
        by_contig.setdefault(chrom, []).append((start, end))

    contig_range = dict(zip(contigs, ranges))
    pos_df = _scan_pvar(pvar).select("#CHROM", "POS").with_row_index("vidx").collect()

    out: dict[str, tuple[int, int]] = {}
    for chrom, regs in by_contig.items():
        if chrom not in contig_range:
            continue
        lo, hi = contig_range[chrom]
        # `.pvar` POS is 1-based; local index `i` (0-based, ascending within
        # the contig) maps to global vidx `lo + i`.
        pos = pos_df.filter(pl.col("#CHROM") == chrom).sort("vidx")["POS"].to_numpy()
        min_start = min(s for s, _ in regs)
        max_end = max(e for _, e in regs)

        eff_end = max_end + 1 if regions_overlap == "record" else max_end
        hi_local = int(np.searchsorted(pos, eff_end + 1, side="left"))

        if regions_overlap == "variant":
            lo_local = 0
        else:
            lo_local = int(np.searchsorted(pos, min_start + 1, side="left"))

        new_lo, new_hi = lo + lo_local, lo + hi_local
        if new_hi > new_lo:
            out[chrom] = (new_lo, new_hi)
    return out


def _read_svar1_metadata(
    source: Path,
) -> tuple[list[str], int, list[str], dict[str, str]]:
    """(samples, ploidy, contigs, fields) from a SVAR1 metadata.json."""
    meta = json.loads((source / "metadata.json").read_text())
    return (
        list(meta["samples"]),
        int(meta["ploidy"]),
        list(meta["contigs"]),
        dict(meta.get("fields", {})),
    )


def _pack_strings(values: list[str]) -> tuple[bytes, "np.ndarray"]:
    """Pack a list of ASCII allele strings into (concatenated bytes, i64 offsets) with offsets length len(values)+1."""
    encoded = [v.encode("ascii") for v in values]
    offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
    np.cumsum([len(b) for b in encoded], out=offsets[1:])
    return b"".join(encoded), offsets


def _svar1_index_arrays(
    source: Path, contigs: list[str]
) -> tuple[
    list[int],
    list[int],
    list["np.ndarray"],
    list[bytes],
    list["np.ndarray"],
    list[bytes],
    list["np.ndarray"],
]:
    """Per-contig POS(0-based)/REF/ALT arrays + global contig start/len ranges.

    SVAR1's index.arrow is variant-major and contig-contiguous; POS is 1-based.
    """
    df = pl.read_ipc(source / "index.arrow", columns=["CHROM", "POS", "REF", "ALT"])
    # Global contig_start/len offsets below are only correct if index.arrow's
    # physical row order is contig-contiguous AND those runs appear in the same
    # order as `contigs` (from metadata.json). Verify via run-length encoding of
    # CHROM: a well-formed store has exactly one run per contig that has any rows,
    # in `contigs` order. `contigs` is the source's full header contig dictionary,
    # though, so it routinely includes contigs with zero surviving variants (no
    # rows in index.arrow at all) -- those legitimately contribute no RLE run, so
    # they're dropped from the expected side rather than required to match.
    run_order = df["CHROM"].rle().struct.field("value").to_list()
    present = set(df["CHROM"].unique().to_list())
    expected_order = [c for c in contigs if c in present]
    if run_order != expected_order:
        raise ValueError(
            f"{source / 'index.arrow'} is not contig-contiguous in the order given "
            f"by metadata.json's contigs list, so SVAR1->SVAR2 conversion cannot "
            f"safely assign global variant-id ranges per contig.\n"
            f"Expected contig run order (metadata.contigs, dropping contigs with no "
            f"rows in index.arrow): {expected_order}\n"
            f"Actual CHROM run order (from index.arrow): {run_order}"
        )
    # ALT is comma-Utf8 on disk; biallelic => a single token per row.
    starts: list[int] = []
    lens: list[int] = []
    pos_pc: list[np.ndarray] = []
    ref_b: list[bytes] = []
    ref_o: list[np.ndarray] = []
    alt_b: list[bytes] = []
    alt_o: list[np.ndarray] = []
    cursor = 0
    for c in contigs:
        sub = df.filter(pl.col("CHROM") == c)
        n = sub.height
        starts.append(cursor)
        lens.append(n)
        cursor += n
        pos_pc.append((sub["POS"].to_numpy().astype(np.int64) - 1).astype(np.uint32))
        rb, ro = _pack_strings(sub["REF"].to_list())
        ab, ao = _pack_strings(sub["ALT"].to_list())
        ref_b.append(rb)
        ref_o.append(ro)
        alt_b.append(ab)
        alt_o.append(ao)
    return starts, lens, pos_pc, ref_b, ref_o, alt_b, alt_o


def _svar1_fields_manifest(
    fields: dict[str, str],
) -> tuple[list[tuple[str, str, str, None, None]], list[str]]:
    """Map SVAR1 metadata.fields -> (FORMAT FieldSpec tuples, source numpy dtypes).

    Every SVAR1 custom field is FORMAT. `mutcat` is dropped (signature machinery).
    htype is inferred from the numpy dtype; storage dtype is left None (Auto).
    """
    tuples: list[tuple[str, str, str, None, None]] = []
    src_dtypes: list[str] = []
    for name, np_dtype in fields.items():
        if name == "mutcat":
            continue
        htype = "float" if np.dtype(np_dtype).kind == "f" else "int"
        tuples.append((name, "format", htype, None, None))
        src_dtypes.append(np_dtype)
    return tuples, src_dtypes


# Target byte size of one packed dense chunk (chunk_size * n_samples * ploidy / 8).
# Also the CEILING `from_vcf_list` derives its per-chunk target against (see
# its `max_mem` docstring) -- a large whole-process budget can grow the
# per-chunk target up to, but never past, this.
_DENSE_CHUNK_TARGET_BYTES = 256 * 1024 * 1024
# Staged FORMAT is one 4-byte value per (variant, sample, field).
_STAGED_FORMAT_BYTES = 4
# The reader ALSO retains the record's raw FORMAT buffer for as long as the
# chunk's metadata is live (`AtomMeta.format_vals`, src/chunk_assembler.rs):
# one f64 per (variant, sample, field) for a Number=1 field, held in a flat
# `DenseField` (src/record_source.rs). This budget charged the staged column
# alone until #156, where the raw side was a separately heap-allocated
# `Vec<f64>` per (field, sample) -- ~56 B apiece, ~3.5 GB over a chunk at
# S=128,000 -- and so was neither shrunk nor counted. A Number=A field of
# width w retains `8 * w`; the budget does not model w.
_RETAINED_FORMAT_BYTES = 8
# What one FORMAT field costs per sample per variant. Mirrored on the Rust side
# as `crate::types::FORMAT_BYTES_PER_SAMPLE_PER_VARIANT`, which sizes the
# concurrency plan against the same figure.
_FORMAT_BYTES_PER_SAMPLE = _STAGED_FORMAT_BYTES + _RETAINED_FORMAT_BYTES
# How many contigs `from_vcf_list` converts concurrently. Read live from Rust
# (`orchestrator::VCF_LIST_CONCURRENT_CHROMS`, exported via `_core`'s
# `#[pymodule]`) instead of duplicated as a Python literal, so this can never
# drift out of sync with the orchestrator's actual (currently sequential --
# "MVP concurrency", cross-contig parallelism is explicit future work)
# architecture. See that Rust constant's doc comment for what changes when
# cross-contig parallelism ships.
_VCF_LIST_CONCURRENT_JOBS = _core.VCF_LIST_CONCURRENT_CHROMS
# Upper bound on `DenseChunk`s simultaneously resident in memory for ONE
# contig's pipeline (`orchestrator.rs`, `process_chromosome`): the bounded
# reader/executor channel (`orchestrator::VCF_LIST_DENSE_CHANNEL_CAP`,
# likewise read live via `_core` rather than duplicated), plus up to 1 the
# single reader thread has just finished building and is blocked trying to
# send, plus up to 1 the single executor thread has already received and is
# actively processing: cap + 1 + 1. (This accounts for the DENSE-chunk
# channel only -- there is a separate, smaller `SparseChunk` queue downstream
# of the executor that this term does not need to budget for, since sparse
# chunks are tiny relative to dense ones.) Because both constants are read
# from Rust rather than hardcoded, retuning the channel capacity or ever
# enabling cross-contig parallelism updates this derivation automatically --
# no Python-side constant to remember to bump.
_VCF_LIST_IN_FLIGHT_CHUNKS_PER_JOB = _core.VCF_LIST_DENSE_CHANNEL_CAP + 2


def _auto_chunk_size(
    n_samples: int,
    ploidy: int,
    n_format_fields: int = 0,
    max_mem: int | None = None,
) -> int:
    """Variants per dense chunk, sized so one chunk fits `max_mem`.

    Budgets both terms a chunk actually costs: the packed presence grid
    (`n_samples * ploidy / 8` bytes per variant) and FORMAT values
    (`n_format_fields * n_samples * 12`). The FORMAT term dominates by
    `96 * F / ploidy` -- 336x at F=7, ploidy=2 -- so budgeting the grid alone is
    meaningless whenever fields are requested (issue #120).

    The per-field 12 is `_FORMAT_BYTES_PER_SAMPLE`: 4 B staged plus the 8 B of
    raw buffer the reader retains for the chunk's lifetime. Charging the staged
    4 alone (through #156) under-counted by 3x what is live, on top of the raw
    buffer being 7x larger than it needed to be -- together, the ~3.5 GB that
    issue measured at S=128,000 with one field.

    The estimate is deliberately worst-case: it assumes every variant routes dense.
    The dense fraction is a per-chunk, data-dependent routing outcome and is not known
    here, so `max_mem` is a ceiling rather than a prediction. Cohorts whose variants
    route sparse simply come in under it -- under-budgeting would reintroduce the OOM.

    There is no floor beyond 1. A floor of 1024 shipped previously and broke
    this function's whole contract at biobank width -- at S=2,000,000 the budget
    affords 536 variants and the floor returned 1024, i.e. a ~512 MB chunk
    against a 256 MiB target. Lowering it is cheap: `plans/build_plans.py`
    records chunk-size wall-time sensitivity under 3% across a 400x range
    (S=500,000 ran 41.6 s at chunk_size=87 and 41.0 s at 25,000).
    """
    budget = _DENSE_CHUNK_TARGET_BYTES if max_mem is None else max_mem
    grid_bytes = (n_samples * ploidy) // 8
    format_bytes = n_format_fields * n_samples * _FORMAT_BYTES_PER_SAMPLE
    per_variant = max(grid_bytes + format_bytes, 1)
    chunk_size = max(1, min(25_000, budget // per_variant))
    if chunk_size < 256:
        warnings.warn(
            f"budget of {budget} B affords only {chunk_size} variants per dense "
            f"chunk at n_samples={n_samples}, ploidy={ploidy}, "
            f"n_format_fields={n_format_fields}; per-chunk overhead starts to "
            "matter below ~256. Raise max_mem or request fewer FORMAT fields.",
            # 3, not 2: `_auto_chunk_size` is a private helper called from
            # `from_pgen`/`from_svar1`/`from_vcf_list`, so 2 would name this
            # module rather than the user's call site.
            stacklevel=3,
        )
    return chunk_size
