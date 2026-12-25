"""SVAR3: tiled, appendable, missingness-aware sparse variant store.

`SparseVar3.from_vcf` writes a store; `SparseVar3(path).decode(...)` reads it.

Store layout: `docs/superpowers/specs/2026-12-03-svar3-design.md` §6 and
`src/svar3/layout.rs`. `meta.json` (format_version 3) is written last and is
the commit point.
"""

from __future__ import annotations

import functools
import json
import warnings
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl
from natsort import natsorted

from genoray import _core
from genoray._errors import MissingnessUnknownError, SparseVar3AppendWarning
from genoray._pipeline_args import FieldSpec, PlanSettings, RegionSpec
from genoray._svar2_ops import Mode, _copy_contig_dir
from genoray._tuning import Tuning, resolve_tuning
from genoray._svar2 import (
    _DENSE_CHUNK_TARGET_BYTES,
    _VCF_LIST_CONCURRENT_JOBS,
    _VCF_LIST_IN_FLIGHT_CHUNKS_PER_JOB,
    _auto_chunk_size,
    _check_fd_budget,
    _ensure_bgzipped,
    _ensure_index,
    _find_pvar,
    _normalize_svar2_regions,
    _pgen_dosage_paths,
    _pgen_dosage_specs,
    _pgen_sample_selection,
    _probe_vcf_list,
    _pvar_contig_ranges,
    _pvar_covering_ranges,
    _resolve_vcf_sources,
    _validate_check_ref,
)
from genoray._svar2_fields import (
    CallFilter,
    StoredField,
    _load_field_manifest,
    _resolve_fields,
    _resolve_read_fields,
)
from genoray._utils import clamp_regions, detect_memory_budget, parse_memory

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from seqpro.rag import Ragged

    from genoray._svar2_fields import DosageField, FormatField, InfoField

# Reader knobs not (yet) exposed on `from_vcf`; same values as SVAR2's defaults.
_CHUNK_SIZE = 25_000
_LONG_ALLELE_CAPACITY = 8 * 1024 * 1024
_U32_MAX = 2**32 - 1

#: `haplotypes=`: flat hap indices (`sample_index * ploidy + ploid`) and/or
#: `(sample, ploid)` pairs, or an `(H, 2)` integer array of pairs. Give several
#: entries as a list or array, never a bare tuple (`(3, 1)` is ambiguous).
Haplotypes = Any


class SparseVar3:
    """An SVAR3 store: tiled, appendable, missingness-aware sparse variants.

    Open an existing store with `SparseVar3(path)`; create one with
    `SparseVar3.from_vcf`. Coordinates are 0-based half-open.

    A store takes a single writer at a time: writers (`from_*`, `append`)
    hold an exclusive lock on `<store>/.lock` and a second one raises
    `OSError` instead of waiting. Readers never lock.

    Args:
        path: Store directory (contains `meta.json`).
        fields: INFO/FORMAT fields `decode` returns alongside calls, as keys
            of `available_fields` (the bare name when unique across INFO and
            FORMAT, else `INFO/<name>` / `FORMAT/<name>`). `None` (default)
            reads none. An unknown key raises `ValueError`.
        verify_checksums: Check each chunk's CRC-32 the first time this
            object reads it (once per chunk per object; a mismatch raises
            `OSError` naming the contig, block and tile). Default `False`:
            reads cost the same as on a store without checksums. Raises
            `ValueError` on a store without checksums. `verify()` checks a
            whole store at once.
        io: How `chunks.bin` pages are pulled in. `"prefetch"` (default) maps
            the chunk file `MADV_RANDOM` and asks the kernel for the spans a
            batch query or tile stream will read (`MADV_WILLNEED`) before
            reading them: much faster on cold network storage, same results.
            `"mmap"` leaves it to the kernel's default readahead.
        chunk_cache: Memory budget (bytes, or a string such as `"512MiB"`)
            of the cache of decoded chunks of a cold store (see `compress`);
            hot chunks are memory-mapped and never cached (only dictionary
            chunks' pattern masks are). The budget is
            store-wide: one cache, shared by all contigs of this object. It
            also covers the expanded site lists that cold haplotype chunks
            decode against (8 bytes per site), and the decoded pattern masks
            of hap-dictionary chunks (hot or cold; recomputed on a miss).
            Site lists, lists being built and pattern masks together take at
            most half the budget; lists evict each other least-recently-used
            (so a genome-wide pass recycles them), masks evict each other
            and give way to lists, and masks never evict lists. Decoded
            chunks use the rest, so chunks, site lists, masks and builds in
            flight together stay within the budget. Each list is built by
            one thread at a time; meanwhile, and for a list too big for half
            the budget, chunks read the compact form instead (slower per
            chunk). An evicted list that no longer fits is rebuilt only once
            chunks decoded against its compact form reach 16 times its size
            (stored bytes), so lists in use come back after compact reads
            worth 16 times their size, while lists that keep evicting each
            other are not rebuilt per chunk.
            Each concurrent query task also keeps the chunks it is reading
            (up to 64 decoded chunks) alive past eviction, so peak memory can
            exceed the budget by that much per concurrent task. `with_fields`
            builds a new object with its own cache of the same budget (it does
            not share the parent's). `0` caches nothing. Raises `ValueError`
            if it is negative or cannot be parsed.

    Raises:
        OSError: if `meta.json` is not a readable SVAR3 store: another
            `format_version` (re-convert with this genoray), or a required
            format feature this genoray does not know (upgrade genoray).
    """

    #: `dense_slab` codes (cuevo's LAI alphabet); see `dense_slab`.
    SLAB_REF: int = 0
    SLAB_ALT: int = 1
    SLAB_MISSING: int = 2
    SLAB_UNKNOWN: int = 3
    SLAB_GAP: int = 4

    def __init__(
        self,
        path: str | Path,
        *,
        fields: Sequence[str] | None = None,
        verify_checksums: bool = False,
        chunk_cache: int | str = "512MiB",
        io: Literal["prefetch", "mmap"] = "prefetch",
    ):
        self.path = Path(path)
        if io not in ("prefetch", "mmap"):
            raise ValueError(f"io must be 'prefetch' or 'mmap', got {io!r}")
        self._io: Literal["prefetch", "mmap"] = io
        self._chunk_cache = parse_memory(chunk_cache)
        if self._chunk_cache < 0:
            raise ValueError(f"chunk_cache must be >= 0, got {chunk_cache!r}")
        # One cache for every contig reader: the budget is store-wide.
        self._cache = _core.PyChunkCache3(self._chunk_cache)
        meta_path = self.path / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"{self.path} is not an SVAR3 store (no meta.json)")
        # Parsed once, in Rust (format major and required features checked
        # there), and shared with every contig reader. The names stay in
        # Rust until asked for: `self._meta` has `samples` emptied.
        self.__dict__.pop("_sample_idx", None)  # re-init after an append
        self._rmeta = _core.PyMeta3.load(str(self.path))
        meta = json.loads(self._rmeta.json())
        self._meta = meta
        self._verify_checksums = bool(verify_checksums)
        if self._verify_checksums and not self.has_checksums:
            raise ValueError(
                f"{self.path}: this store has no chunk checksums (feature "
                "'chunk_checksum' absent); re-convert to add them, or open it "
                "with verify_checksums=False."
            )
        #: Fields stored in this store, by canonical key (as SVAR2).
        self.available_fields: dict[str, StoredField] = _load_field_manifest(meta)
        self._fields: list[StoredField] = _resolve_read_fields(
            fields, self.available_fields
        )
        # Index of each stored field in `meta.json`'s `fields` (the reader's
        # field numbering).
        order = {(e["name"], e["category"]): i for i, e in enumerate(meta["fields"])}
        self._field_idx = [order[(f.name, f.category)] for f in self._fields]
        from genoray._contigs import ContigNormalizer

        self._cnorm = ContigNormalizer(self.contigs)
        self._readers: dict[str, Any] = {}

    def with_fields(self, fields: Sequence[str]) -> SparseVar3:
        """A new reader over the same store that also decodes `fields`.

        Keys are those of `available_fields`.
        """
        return SparseVar3(
            self.path,
            fields=fields,
            verify_checksums=self._verify_checksums,
            chunk_cache=self._chunk_cache,
            io=self._io,
        )

    @property
    def has_checksums(self) -> bool:
        """Whether the store has per-chunk checksums.

        Needed by `verify_checksums` and `verify`; every store this genoray
        writes has them.
        """
        feats = self._meta.get("features", {})
        return "chunk_checksum" in feats.get("required", []) + feats.get("optional", [])

    def verify(self) -> dict[str, int]:
        """Check every chunk of every contig against its stored CRC-32.

        Reads the whole store: contigs one after another, each contig's
        chunks in parallel. Independent of
        `verify_checksums`. Site lists, `ilen_prefix` files and the index
        files have no checksum (they are structurally validated when a
        contig is opened).

        Returns:
            Per contig, the number of (non-empty) chunks verified.

        Raises:
            ValueError: if the store has no chunk checksums.
            OSError: on the first mismatch, naming the contig, block and
                tile (or if a contig cannot be opened).
        """
        if not self.has_checksums:
            raise ValueError(
                f"{self.path}: this store has no chunk checksums (feature "
                "'chunk_checksum' absent); re-convert to add them."
            )
        return {c: int(self._reader(c).verify_checksums()) for c in self.contigs}

    @property
    def storage(self) -> Literal["hot", "cold", "mixed"]:
        """How the store is laid out: `"hot"`, `"cold"` or `"mixed"`.

        `"hot"`: nothing is compressed (what the writers produce).
        `"cold"`: every callset site list is compressed (`compress` did this
        for the whole store). `"mixed"`: some are not, e.g. after `append`
        added a hot callset to a cold store; `compress` it again to make it
        cold (already-cold chunks are copied as they are). A site list of
        256 MiB or more (`MAX_HOT`) is never compressed (`compress` leaves it as
        `sites.bin`), so it does not count against `"cold"`.
        """
        lists: list[Path] = []
        any_cold_chunk = False
        # `compress` keeps a list of at least MAX_HOT bytes as `sites.bin`
        # (the decoders refuse larger frames); it is not "hot" data.
        max_hot = _core.SVAR3_MAX_HOT
        for c in self.contigs:
            cdir = self.path / c
            codec = cdir / "chunk_codec.bin"
            if codec.is_file():
                any_cold_chunk |= bool(np.fromfile(codec, dtype=np.uint8).any())
            for i in range(len(self._meta["callsets"])):
                for cls in ("snp", "indel"):
                    p = cdir / "callsets" / str(i) / cls / "sites.bin"
                    if not (p.exists() and p.stat().st_size >= max_hot):
                        lists.append(p)
        cold_lists = sum(not p.exists() for p in lists)
        if not any_cold_chunk and cold_lists == 0:
            return "hot"
        return "cold" if cold_lists == len(lists) else "mixed"

    @property
    def contigs(self) -> list[str]:
        """Contig names in the store."""
        return list(self._meta["contigs"])

    @property
    def available_samples(self) -> list[str]:
        """Sample names, in store (block) order."""
        return self._rmeta.samples()

    @property
    def n_samples(self) -> int:
        return self._rmeta.n_samples

    @property
    def ploidy(self) -> int:
        return int(self._meta["ploidy"])

    @property
    def tile_size(self) -> int:
        """Genomic bin width in bp."""
        return int(self._meta["tile_size"])

    @property
    def block_size(self) -> int:
        """Haplotypes per block."""
        return int(self._meta["block_size"])

    @property
    def missingness(self) -> str:
        """`"recorded"` if no-calls were stored at write time, else `"unknown"`."""
        return str(self._meta["missingness"])

    @property
    def phasing(self) -> Literal["phased", "unphased", "mixed", "unknown"]:
        """Whether the source calls were phased.

        Judged at write time from heterozygous, fully-called, diploid calls.
        `"phased"`: every such call was phased; `"unphased"`: none was;
        `"mixed"`: some were. `"unknown"`: the source had no phase to give
        (SVAR1/SVAR2), had no such call (e.g. all homozygous), or the store
        predates this field. Only the status is stored, not per-call phase:
        `write_view` over a sample subset keeps the source's status, and
        `append`/`concat` combine statuses (any `"unknown"` makes `"unknown"`,
        differing statuses make `"mixed"`).
        """
        return self._meta.get("phasing", "unknown")

    @functools.cached_property
    def _sample_idx(self) -> dict[Any, int]:
        """Sample name -> index; built on first use (O(n_samples))."""
        return {s: i for i, s in enumerate(self._rmeta.samples())}

    def _resolve_contig(self, contig: str) -> str:
        norm = self._cnorm.norm(contig)
        if norm is None:
            raise ValueError(
                f"Contig {contig!r} not found in store; available contigs: {self.contigs}"
            )
        return norm

    def _reader(self, contig: str) -> Any:
        resolved = self._resolve_contig(contig)
        r = self._readers.get(resolved)
        if r is None:
            r = self._readers[resolved] = _core.PyContigReader3(
                str(self.path),
                resolved,
                self._cache,
                self._verify_checksums,
                self._rmeta,
                io=self._io,
            )
        return r

    def _sample_indices(self, samples: Any) -> list[int]:
        """Sample names (or indices) to indices into the store's sample order."""
        if isinstance(samples, (str, int, np.integer)):
            samples = [samples]
        out: list[int] = []
        for s in samples:
            if isinstance(s, (int, np.integer)) and not isinstance(s, bool):
                i = int(s)
                if not 0 <= i < self.n_samples:
                    raise ValueError(
                        f"Sample index {i} out of range for {self.n_samples} samples"
                    )
            else:
                i = self._sample_idx.get(s, -1)
                if i < 0:
                    raise ValueError(
                        f"Samples not found in store: {[s]}; available samples: "
                        f"{self.available_samples}"
                    )
            out.append(i)
        return out

    def _haps(self, samples: Any) -> list[int] | None:
        if samples is None:
            return None
        P = self.ploidy
        return [i * P + p for i in self._sample_indices(samples) for p in range(P)]

    def _hap_indices(self, haplotypes: Any) -> list[int]:
        """Flat hap indices (`sample_index * ploidy + ploid`) of `haplotypes=`.

        Entries are flat hap indices and/or `(sample, ploid)` pairs, given as
        a list, a 1-D array, an `(H, 2)` array of pairs, or one int. A bare
        top-level tuple is rejected: `(3, 1)` could be two flat haps or one
        pair.
        """
        if isinstance(haplotypes, tuple):
            raise TypeError(
                f"haplotypes={haplotypes!r} is a bare tuple, which is ambiguous "
                "(two flat hap indices or one (sample, ploid) pair?). Use a list "
                "of flat indices, e.g. [3, 1], or a list of pairs, e.g. "
                "[(sample, ploid)]."
            )
        P = self.ploidy
        n = self.n_samples * P
        if isinstance(haplotypes, np.ndarray):
            if haplotypes.ndim == 2 and haplotypes.shape[1] == 2:
                items: list[Any] = [tuple(r) for r in haplotypes.tolist()]
            elif haplotypes.ndim <= 1:
                items = np.atleast_1d(haplotypes).tolist()
            else:
                raise ValueError(
                    "haplotypes must be 1-D hap indices or an (H, 2) array of "
                    f"(sample, ploid) pairs; got shape {haplotypes.shape}"
                )
        elif isinstance(haplotypes, (int, np.integer)):
            items = [haplotypes]
        else:
            items = list(haplotypes)

        def is_int(x: Any) -> bool:
            return isinstance(x, (int, np.integer)) and not isinstance(x, bool)

        out: list[int] = []
        for x in items:
            if is_int(x):
                h = int(x)
                if not 0 <= h < n:
                    raise ValueError(
                        f"Haplotype index {h} out of range for {n} haplotypes"
                    )
            elif isinstance(x, (tuple, list)) and len(x) == 2:
                smp, ploid = x
                if not is_int(ploid) or not 0 <= int(ploid) < P:
                    raise ValueError(f"ploid {ploid!r} out of range for ploidy {P}")
                h = self._sample_indices([smp])[0] * P + int(ploid)
            else:
                raise ValueError(
                    "haplotypes entries must be hap indices (sample_index * ploidy "
                    f"+ ploid) or (sample, ploid) pairs; got {x!r}"
                )
            out.append(h)
        return out

    def _select(
        self, samples: Any, haplotypes: Any
    ) -> tuple[list[int] | None, tuple[int, ...]]:
        """Flat haps to read (`None`: all) and the per-region cell shape.

        The shape is `(S, ploidy)` for `samples=`, `(H,)` for `haplotypes=`.
        """
        if haplotypes is not None:
            if samples is not None:
                raise ValueError("samples and haplotypes are mutually exclusive")
            haps = self._hap_indices(haplotypes)
            return haps, (len(haps),)
        haps = self._haps(samples)
        S = self.n_samples if haps is None else len(haps) // self.ploidy
        return haps, (S, self.ploidy)

    def _to_ragged(self, d: dict, prefix: str, shape: tuple[int | None, ...]) -> Ragged:
        from seqpro.rag import Ragged

        off = d[f"{prefix}off"]
        rec = {
            "pos": Ragged.from_offsets(d[f"{prefix}pos"], shape, off),
            "ilen": Ragged.from_offsets(d[f"{prefix}ilen"], shape, off),
            "allele": Ragged.from_offsets(
                d[f"{prefix}allele"].view("S1"),
                shape,
                off,
                str_offsets=d[f"{prefix}str_off"],
            ),
        }
        if not prefix:
            # Selected fields ride along with calls only (missing records
            # carry no values), in their stored dtype, sentinels as stored.
            n = len(d["pos"])
            for f, raw in zip(self._fields, d["fields"], strict=True):
                if raw.nbytes != n * f.dtype.itemsize:
                    raise RuntimeError(
                        f"field {f.key!r}: {raw.nbytes} bytes for {n} calls "
                        f"of dtype {f.dtype}"
                    )
                rec[f.key] = Ragged.from_offsets(raw.view(f.dtype), shape, off)
        return Ragged.from_fields(rec)

    def decode(
        self,
        contig: str,
        regions: Iterable[tuple[int, int]],
        *,
        samples: str | int | Sequence[str | int] | None = None,
        haplotypes: Haplotypes | None = None,
        missing: bool = False,
        regions_overlap: Literal["variant", "pos"] = "variant",
    ) -> Ragged | tuple[Ragged, Ragged]:
        """Materialize the calls overlapping each region for `contig`.

        Returns a record `Ragged` with fields `pos` (i32, 0-based position of
        the anchor/first REF base; a deletion removes `[pos + 1, pos + 1 -
        ilen)`), `ilen` (i32, ALT minus REF length) and `allele`
        (opaque ALT bytes; empty for a pure deletion), shape
        `(R, S, P, None)`. Within a cell, calls are ordered by position.
        Each field selected at construction (`fields=`) is one more record
        field, keyed as in `available_fields`, in its stored dtype: INFO is
        the site's value, FORMAT the sample's. A missing value is the dtype's
        sentinel (`iinfo.max` unsigned, `iinfo.min` signed, NaN float)
        unless the field was written with a `default`.

        Args:
            contig: Contig name; `chr1`/`1` spellings are interchangeable.
            regions: 0-based half-open `(start, end)` pairs. Negative bounds
                clamp to 0; `end < start` raises `ValueError`.
            samples: Sample names (or indices) to select and reorder; `None`
                is every sample, in store order.
            haplotypes: Haplotypes to select and reorder instead of whole
                samples (mutually exclusive with `samples`): flat hap indices
                `sample_index * ploidy + ploid`, `(sample, ploid)` pairs
                (sample a name or index), or an `(H, 2)` integer array of
                pairs. Pass several entries as a list or array, not a bare
                tuple (`TypeError`: `(3, 1)` is ambiguous; use `[3, 1]` or
                `[(3, 1)]`). The shape is then `(R, H, None)`. Only the
                selected haplotypes' runs are read; the I/O saving is
                proportional for haplotypes stored close together (e.g.
                contiguous indices), while a scattered subset still touches
                most hap-data pages.
            missing: If `False` (default), no-calls are omitted, so a
                haplotype that is no-call at a site reads as reference there
                (spec anti-goal 1: nothing is imputed). If `True`, returns
                `(calls, missing)`, two `Ragged`s of the same shape, where
                `missing` lists the atoms each haplotype is a no-call at (a
                `./.` on a multi-allelic record lists every atom). Requires a
                store whose `missingness` is `"recorded"`.
            regions_overlap: Which sites a region selects. `"variant"`
                (default): every site whose reference span overlaps the
                region, so a deletion (anchored at `pos`, removing
                `[pos + 1, pos + 1 - ilen)`) appears in every region holding
                its anchor or a base it removes. `"pos"`: only sites whose
                `pos` is in `[start, end)`, so abutting regions tiling a
                contig list each site exactly once. Names follow SVAR2's
                write-time `regions_overlap`; `"record"` is not offered.
        """
        if missing:
            self._require_recorded("decode(missing=True)")
        _check_overlap(regions_overlap)
        reg = _validate_regions(regions)
        haps, cell = self._select(samples, haplotypes)
        reader = self._reader(contig)
        d = reader.decode_batch(reg, haps, missing, self._field_idx, regions_overlap)
        shape = (len(reg), *cell, None)
        calls = self._to_ragged(d, "", shape)
        if not missing:
            return calls
        return calls, self._to_ragged(d, "m_", shape)

    def _require_recorded(self, what: str) -> None:
        if self.missingness != "recorded":
            raise MissingnessUnknownError(
                f"{what} needs a store whose missingness is 'recorded'; "
                f"{self.path} has {self.missingness!r} (no-calls were never stored)."
            )

    def call_rate(
        self,
        contig: str,
        regions: Iterable[tuple[int, int]],
        *,
        regions_overlap: Literal["variant", "pos"] = "variant",
    ) -> pl.DataFrame:
        """Per-site call rate for each region, from stored per-chunk counts.

        No haplotype is scanned: counts come from the chunk site tables and the
        callset site lists. One row per site overlapping each region (same
        overlap rule as `decode`), ordered by region then position. Columns:
        `region` (u32, index into `regions`), `pos` (i32, 0-based anchor base,
        as in `decode`), `ilen` (i32), `allele` (binary; empty for a pure
        deletion), `n_listed` (i64, haplotypes whose callset lists the site),
        `n_missing` (i64, of those, no-calls) and `call_rate` (f64,
        `(n_listed - n_missing) / n_listed`). Haplotypes of a callset that
        never listed the site are unknown and count in neither. Atoms with no
        carrier in a callset are dropped at write time and do not appear.

        With the default `regions_overlap="variant"` a deletion is listed in
        every region it overlaps, so summing over abutting windows counts it
        once per window. Pass `regions_overlap="pos"` (a site belongs to the
        region holding its `pos`, the anchor base) to count each site
        exactly once over windows that tile a contig; see `decode`.

        Raises:
            MissingnessUnknownError: if the store's `missingness` is `"unknown"`.
            ValueError: if a region has `end < start`, the contig is unknown,
                or `regions_overlap` is not `"variant"` / `"pos"`.
        """
        self._require_recorded("call_rate")
        _check_overlap(regions_overlap)
        reg = _validate_regions(regions)
        d = self._reader(contig).call_rate_batch(reg, regions_overlap)
        buf, off = d["allele"].tobytes(), d["str_off"]
        allele = [buf[a:b] for a, b in zip(off[:-1].tolist(), off[1:].tolist())]
        n_listed, n_missing = d["n_listed"], d["n_missing"]
        return pl.DataFrame(
            {
                "region": pl.Series(d["region"], dtype=pl.UInt32),
                "pos": pl.Series(d["pos"], dtype=pl.Int32),
                "ilen": pl.Series(d["ilen"], dtype=pl.Int32),
                "allele": pl.Series(allele, dtype=pl.Binary),
                "n_listed": pl.Series(n_listed, dtype=pl.Int64),
                "n_missing": pl.Series(n_missing, dtype=pl.Int64),
                "call_rate": pl.Series(
                    (n_listed - n_missing) / n_listed, dtype=pl.Float64
                ),
            }
        )

    def region_counts(
        self,
        contig: str,
        regions: Iterable[tuple[int, int]],
        *,
        samples: str | int | Sequence[str | int] | None = None,
        haplotypes: Haplotypes | None = None,
        regions_overlap: Literal["variant", "pos"] = "variant",
    ) -> np.ndarray:
        """Number of calls per `(region, sample, ploid)`, shape `(R, S, P)`.

        With `haplotypes=`, per `(region, haplotype)`, shape `(R, H)`.
        Counts calls only (no-calls are not included). Same `regions`,
        `samples`, `haplotypes` and `regions_overlap` semantics as `decode`.
        """
        _check_overlap(regions_overlap)
        reg = _validate_regions(regions)
        haps, cell = self._select(samples, haplotypes)
        d = self._reader(contig).decode_batch(reg, haps, False, [], regions_overlap)
        return np.diff(d["off"]).reshape(len(reg), *cell)

    def region_ilen(
        self,
        contig: str,
        regions: Iterable[tuple[int, int]],
        *,
        samples: str | int | Sequence[str | int] | None = None,
        haplotypes: Haplotypes | None = None,
    ) -> np.ndarray:
        """Per-haplotype length change over each region, without decoding alleles.

        Haplotype `(s, p)` spans `end - start + out[r, s, p]` bases over
        region `r`.

        Sums the `ilen` of the haplotype's calls overlapping the region (the
        default `regions_overlap="variant"` set of `decode`), with
        GenVarLoader's rule (`hap_diffs_svar2`), walking calls in `decode`
        order:

        - A deletion at `pos` (the anchor base) removes `[pos + 1, pos + 1 -
          ilen)`; only its removed bases inside `[start, end)` count:
          `ilen + max(start - pos - 1, 0) + max(pos + 1 - ilen - end, 0)`.
          Insertions and SNPs count their full `ilen`.
        - A call starting at or after `start` inside the reference span an
          earlier counted call already consumed (e.g. a deletion at the
          same base as a SNP) is skipped, as GVL skips it when building the
          haplotype.
        - No-calls count nothing.

        Unlike `ilen_prefix` (tile boundaries only, a sidecar), this takes
        arbitrary regions and needs no sidecar. Named for `region_counts`:
        one reduction per `(region, haplotype)` cell.

        Args:
            contig: Contig name; `chr1`/`1` spellings are interchangeable.
            regions: 0-based half-open `(start, end)` pairs, as `decode`.
            samples: As `decode`.
            haplotypes: As `decode`; the shape is then `(R, H)`.

        Returns:
            `int32` array of shape `(R, S, ploidy)`, or `(R, H)`.
        """
        reg = _validate_regions(regions)
        haps, cell = self._select(samples, haplotypes)
        flat = self._reader(contig).region_ilen_batch(reg, haps)
        return np.asarray(flat, dtype=np.int32).reshape(len(reg), *cell)

    def ilen_prefix(
        self,
        contig: str,
        tiles: Any,
        samples: str | int | Sequence[str | int] | None = None,
        *,
        haplotypes: Haplotypes | None = None,
    ) -> np.ndarray:
        """Per-haplotype indel-length prefix at the start of each tile.

        Value `[i, s, p]` is the sum of the full `ilen` (as `decode` reports
        it: insertions positive, deletions negative, SNPs 0) of every call of
        haplotype `(s, p)` whose position is before tile `tiles[i]`'s start
        (`tiles[i] * tile_size`), so a deletion starting in an earlier tile
        counts in full even when it reaches into this one. Add it to a
        reference coordinate in the tile to get the haplotype coordinate
        without walking earlier tiles. No-calls contribute nothing. A tile
        past the last tile with data is the haplotype's total on the contig.

        Args:
            contig: Contig name; `chr1`/`1` spellings are interchangeable.
            tiles: Tile indices (integers `>= 0`; tile `k` covers
                `[k * tile_size, (k + 1) * tile_size)`).
            samples: Sample names (or indices) to select and reorder; `None`
                is every sample, in store order.
            haplotypes: As `decode` (mutually exclusive with `samples`); the
                shape is then `(len(tiles), H)`.

        Returns:
            `int32` array of shape `(len(tiles), S, ploidy)`, or
            `(len(tiles), H)` with `haplotypes=`.

        Raises:
            FileNotFoundError: if the store was written without
                `ilen_prefix=True`.
            ValueError: on a negative or non-integer tile, an unknown sample
                or contig.
        """
        t = np.atleast_1d(np.asarray(tiles))
        if t.size == 0:
            t = t.astype(np.int64)
        if t.ndim != 1 or not np.issubdtype(t.dtype, np.integer):
            raise ValueError("tiles must be a 1-D sequence of integer tile indices")
        if (t < 0).any() or (t > _U32_MAX).any():
            raise ValueError(f"tile indices must be in [0, {_U32_MAX}]")
        haps, cell = self._select(samples, haplotypes)
        flat = self._reader(contig).ilen_prefix(t.tolist(), haps)
        return np.asarray(flat, dtype=np.int32).reshape(len(t), *cell)

    def dense_slab(
        self,
        contig: str,
        positions: Any,
        *,
        alleles: Any = None,
        haplotypes: Haplotypes | None = None,
        samples: str | int | Sequence[str | int] | None = None,
        layout: Literal["site", "hap"] = "site",
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Dense `uint8` slab of marker positions x haplotypes.

        Built in Rust straight into the output (no per-call offsets), with the
        GIL released, in parallel over tiles and haplotypes. Each cell holds
        one code (class constants `SLAB_*`), from the haplotype's calls and
        no-calls whose reference span `[pos, pos + 1 - min(ilen, 0))` holds
        the marker position `P` (the calls and no-calls that `decode(...,
        missing=True)` returns for the 1-bp region `[P, P + 1)`):

        - `SLAB_REF` (0): none of the below.
        - `SLAB_ALT` (1): a SNP call at `P` whose base is `alleles[i]` (any
          SNP call when `alleles` is `None`).
        - `SLAB_MISSING` (2): a no-call for any record whose span holds `P`:
          a SNP or indel at `P`, or a deletion whose removed bases include
          `P`.
        - `SLAB_UNKNOWN` (3): a SNP call at `P` with another base. (Records
          are atomized, so multi-base substitutions are SNPs here.)
        - `SLAB_GAP` (4): a deletion call removing `P`. A deletion's `pos` is
          its anchor base, which it keeps: it removes `[pos + 1, pos + 1 -
          ilen)`, including bases in later tiles.

        An insertion or deletion called *at* `P` keeps the anchor base, so on
        its own it leaves the cell `SLAB_REF`.

        In a store with several callsets (`append`), a site that another
        callset lists but the haplotype's callset does not is unknown for
        that haplotype (see `SparseVar3AppendWarning`) and counts as a
        no-call of it: `SLAB_MISSING` over every marker in its span. Sites
        are matched by position, class and allele, so if the haplotype's own
        callset has a *different* site at `P`, that site still counts (a
        call on it outranks the `SLAB_MISSING`). A position no callset lists
        stays `SLAB_REF`. (`decode` returns neither a call nor a no-call for
        an unknown site; `dense_slab` marks it, so a slab never reads
        unknown as reference.) When several codes apply, the
        highest precedence wins: GAP > UNKNOWN > ALT > MISSING > REF (a
        removed base beats any call on it; a called base beats a no-call on
        another record over it).

        Args:
            contig: Contig name; `chr1`/`1` spellings are interchangeable.
            positions: 1-D integers, 0-based marker positions, strictly
                increasing. They need not be sites of the store (a position
                with nothing on it is `SLAB_REF`).
            alleles: Optional ALT base per position (`A`/`C`/`G`/`T`, any
                case): a `str` or `bytes` of length `len(positions)`, a list
                of one-character strings/bytes, or a 1-D `S1`/`uint8` array.
                `None` counts every SNP call as ALT.
            haplotypes: As `decode` (flat indices or `(sample, ploid)` pairs,
                mutually exclusive with `samples`). Column order is the
                selection order; repeats are allowed. Only the selected
                haplotypes' runs are read.
            samples: As `decode`: every ploid of each sample, in the given
                order. Default (both `None`): every haplotype in store order.
            layout: `"site"` for shape `(n_sites, H)`, `"hap"` for
                `(H, n_sites)`. C-contiguous either way.
            out: Optional preallocated C-contiguous, writeable `uint8` array
                of exactly that shape, overwritten in place and returned.

        Returns:
            `out`, or a new `uint8` array.

        Raises:
            MissingnessUnknownError: if the store's `missingness` is
                `"unknown"`.
            ValueError: on positions that are not 1-D integers in `[0,
                2**32)` strictly increasing, bad `alleles`, `layout` or `out`,
                or an unknown contig / sample / haplotype.
            OSError: if the store is corrupt.
        """
        self._require_recorded("dense_slab")
        if layout not in ("site", "hap"):
            raise ValueError(f"layout must be 'site' or 'hap'; got {layout!r}")
        pos = _slab_positions(positions)
        n = len(pos)
        al = None if alleles is None else _slab_alleles(alleles, n)
        haps, _ = self._select(samples, haplotypes)
        reader = self._reader(contig)
        H = self.n_samples * self.ploidy if haps is None else len(haps)
        shape = (n, H) if layout == "site" else (H, n)
        if out is None:
            out = np.empty(shape, np.uint8)
        else:
            if not isinstance(out, np.ndarray):
                raise ValueError("out must be a numpy array")
            if out.dtype != np.uint8:
                raise ValueError(f"out must have dtype uint8; got {out.dtype}")
            if out.shape != shape:
                raise ValueError(f"out has shape {out.shape}, expected {shape}")
            if not out.flags.c_contiguous:
                raise ValueError("out must be C-contiguous")
            if not out.flags.writeable:
                raise ValueError("out must be writeable")
        reader.dense_slab(pos, out, haps, al, layout)
        return out

    def decode_pairs(
        self,
        contig: str,
        regions: Iterable[tuple[int, int]] | np.ndarray,
        samples: Sequence[str | int] | np.ndarray | None = None,
        *,
        haplotypes: Sequence[int] | np.ndarray | None = None,
        missing: bool = False,
        regions_overlap: Literal["variant", "pos"] = "variant",
    ) -> Ragged | tuple[Ragged, Ragged]:
        """`decode` for sparse `(region, sample)` pairs instead of `R x S`.

        Region `i` is decoded for `samples[i]` only (or for the haplotypes
        `haplotypes[i]`). Row `i` equals `decode(contig, [regions[i]],
        samples=[samples[i]])[0, 0]`, so repeat a region to pair it with
        several samples. Pairs may be in any order: they are read in file
        order, each chunk once, and returned in the order given. Pass numpy
        arrays for large queries; they are not converted to Python objects.

        Args:
            contig: Contig name; `chr1`/`1` spellings are interchangeable.
            regions: `R` 0-based half-open `(start, end)` pairs, or an
                `(R, 2)` integer array; bounds as in `decode`.
            samples: `R` sample names or indices, one per region. Exactly one
                of `samples` and `haplotypes` is required.
            haplotypes: Flat haplotype indices `sample_index * ploidy +
                ploid`, shape `(R,)` or `(R, H)`: `H` haplotypes for each
                region. Unlike `decode`, `(sample, ploid)` pairs are not
                accepted: an `(R, 2)` array is two haplotypes per region.
            missing: As `decode`: also return the no-calls.
            regions_overlap: As `decode`.

        Returns:
            A record `Ragged` with the fields of `decode`, shape
            `(R, ploidy, None)` for `samples`, `(R, None)` or `(R, H, None)`
            for `haplotypes`; with `missing=True`, `(calls, missing)`.

        Raises:
            MissingnessUnknownError: if `missing` and the store's
                `missingness` is `"unknown"`.
            ValueError: if a region has `end < start`, the lengths differ, a
                contig, sample or haplotype is unknown, or not exactly one of
                `samples` and `haplotypes` is given.
        """
        if missing:
            self._require_recorded("decode_pairs(missing=True)")
        _check_overlap(regions_overlap)
        if (samples is None) == (haplotypes is None):
            raise ValueError("pass exactly one of samples and haplotypes")
        starts, ends = _region_arrays(regions)
        if samples is not None:
            idx = self._sample_index_array(samples)
            haps = idx[:, None] * self.ploidy + np.arange(self.ploidy)
        else:
            haps = _int_array(haplotypes, "haplotypes", self.n_samples * self.ploidy)
            if haps.ndim not in (1, 2):
                raise ValueError(
                    f"haplotypes must have shape (R,) or (R, H); got shape {haps.shape}"
                )
        if len(haps) != len(starts):
            what = "samples" if samples is not None else "haplotypes"
            raise ValueError(
                f"{what} must have one entry per region: got {len(haps)} for "
                f"{len(starts)} regions"
            )
        d = self._reader(contig).decode_cells(
            starts,
            ends,
            haps.astype(np.uint32).reshape(-1),
            1 if haps.ndim == 1 else haps.shape[1],
            missing,
            self._field_idx,
            regions_overlap,
        )
        shape = (*haps.shape, None)
        calls = self._to_ragged(d, "", shape)
        if not missing:
            return calls
        return calls, self._to_ragged(d, "m_", shape)

    def _sample_index_array(self, samples: Any) -> np.ndarray:
        """`_sample_indices` as a 1-D int64 array; each distinct name is looked up once."""
        a = samples if isinstance(samples, np.ndarray) else np.asarray(samples)
        if a.ndim != 1:
            raise ValueError(f"samples must be 1-D; got shape {a.shape}")
        if a.dtype.kind in "iu":
            return _int_array(a, "samples", self.n_samples)
        if a.dtype.kind == "U" and (
            isinstance(samples, np.ndarray) or all(isinstance(s, str) for s in samples)
        ):
            names, inverse = np.unique(a, return_inverse=True)
            found = np.array(self._sample_indices(names.tolist()), dtype=np.int64)
            return found[inverse.reshape(-1)]
        # Mixed names and indices, object arrays, or empty.
        return np.array(self._sample_indices(list(samples)), dtype=np.int64)

    def _decode_pairs(
        self,
        contig: str,
        starts: Any,
        ends: Any,
        samples: Any,
        *,
        missing: bool = False,
    ) -> Ragged | tuple[Ragged, Ragged]:
        """One `(region i, sample i)` pair per row; shape `(N, P, None)`.

        Row `i` equals `decode(contig, [(starts[i], ends[i])], samples=
        [samples[i]])[0, 0]`. `samples` are names or indices. `missing=True`
        needs a `"recorded"` store, as `decode`.
        """
        if missing:
            self._require_recorded("_decode_pairs(missing=True)")
        s = np.atleast_1d(np.asarray(starts)).tolist()
        e = np.atleast_1d(np.asarray(ends)).tolist()
        reg = _validate_regions(zip(s, e))
        idx = self._sample_indices(np.atleast_1d(np.asarray(samples)).tolist())
        if len(idx) != len(reg):
            raise ValueError("starts, ends and samples must have the same length")
        d = self._reader(contig).decode_pairs(
            [r[0] for r in reg], [r[1] for r in reg], idx, missing, self._field_idx
        )
        shape = (len(reg), self.ploidy, None)
        calls = self._to_ragged(d, "", shape)
        if not missing:
            return calls
        return calls, self._to_ragged(d, "m_", shape)

    def _decode_pairs_ids(
        self,
        contig: str,
        starts: Any,
        ends: Any,
        samples: Any,
        *,
        missing: bool = False,
        subset: bool = False,
    ) -> dict[str, Any]:
        """Contig-stable site ids of `_decode_pairs`' calls (GenVarLoader).

        Returns the reader's dict: `off` (u64, `N * ploidy + 1`) and `site`
        (u32 ids, `_decode_pairs` call order); with `missing`, `m_off` /
        `m_site`; with `subset`, the distinct sites (`subset_site_id`,
        `subset_pos`, `subset_class`, `subset_key`, `subset_del_len`) and
        `call_local` / `m_local`. Ids index `_site_table(contig)`.
        """
        if missing:
            self._require_recorded("_decode_pairs_ids(missing=True)")
        s = np.atleast_1d(np.asarray(starts)).tolist()
        e = np.atleast_1d(np.asarray(ends)).tolist()
        reg = _validate_regions(zip(s, e))
        idx = self._sample_indices(np.atleast_1d(np.asarray(samples)).tolist())
        if len(idx) != len(reg):
            raise ValueError("starts, ends and samples must have the same length")
        return self._reader(contig).query_pairs_ids(
            [r[0] for r in reg], [r[1] for r in reg], idx, missing, subset
        )

    def _site_table(
        self, contig: str, start: int = 0, end: int | None = None
    ) -> dict[str, Any]:
        """Site columns of site ids `[start, end)` on `contig`.

        Keys: `site_id`, `pos`, `class` (0 SNP, 1 indel), `key`, `del_len`.
        """
        return self._reader(contig).site_table(start, end)

    def _region_ilen_pairs(
        self, contig: str, starts: Any, ends: Any, samples: Any
    ) -> np.ndarray:
        """`region_ilen` of one `(region i, sample i)` pair per row; shape `(N, P)`.

        Row `i` equals `region_ilen(contig, [(starts[i], ends[i])], samples=
        [samples[i]])[0, 0]`, as `_decode_pairs` does for `decode` (the
        GenVarLoader batch shape). `samples` are names or indices.
        """
        s = np.atleast_1d(np.asarray(starts)).tolist()
        e = np.atleast_1d(np.asarray(ends)).tolist()
        reg = _validate_regions(zip(s, e))
        idx = self._sample_indices(np.atleast_1d(np.asarray(samples)).tolist())
        if len(idx) != len(reg):
            raise ValueError("starts, ends and samples must have the same length")
        out = self._reader(contig).region_ilen_pairs(
            [r[0] for r in reg], [r[1] for r in reg], idx
        )
        return np.asarray(out).reshape(len(reg), self.ploidy)

    @classmethod
    def from_vcf(
        cls,
        out: str | Path,
        source: str | Path,
        reference: str | Path | None = None,
        *,
        regions: str | tuple[str, int, int] | PathLike | object | None = None,
        merge_overlapping: bool = False,
        samples: str | Sequence[str] | PathLike | None = None,
        ploidy: int = 2,
        tile_size: int = 1_000_000,
        block_size: int = 1024,
        ilen_prefix: bool = False,
        threads: int | None = None,
        overwrite: bool = False,
        check_ref: Literal["e", "x"] = "e",
        skip_out_of_scope: bool = False,
        progress: bool = False,
        log_level: str | int = "info",
        max_mem: int | str | None = None,
        info_fields: Sequence[str | InfoField] | None = None,
        format_fields: Sequence[str | FormatField] | None = None,
        tuning: Tuning | None = None,
        chunk_size: int | None = None,
    ) -> int:
        """Convert a bgzipped VCF (`.vcf.gz`/`.vcf.bgz`) or BCF to an SVAR3 store.

        Missing genotypes (`.`) are recorded, so the store's `missingness` is
        `"recorded"`. Returns the number of out-of-scope (symbolic/breakend)
        ALTs dropped (0 unless `skip_out_of_scope`).

        Args:
            out: Store directory to create.
            source: Bgzipped VCF or BCF; indexed (a `.csi` is built if absent).
            reference: FASTA to validate REF against and left-align indels to.
                `None` trusts the input to be normalized already.
            regions: Restrict conversion, as in `SparseVar2.from_vcf`:
                `"chrom:start-end"` is 1-based inclusive; tuple/BED/frame
                inputs are 0-based half-open. Overlapping regions raise unless
                `merge_overlapping=True`.
            merge_overlapping: Coalesce overlapping (and abutting) regions
                instead of raising on an overlap.
            samples: Select and reorder samples by name (first occurrence wins).
            ploidy: Haplotypes per sample.
            tile_size: Genomic bin width in bp (spec §5.1).
            block_size: Haplotypes per block; a positive multiple of `ploidy`.
            ilen_prefix: Also write the per-(tile, haplotype) indel-length
                prefix sidecar (`ilen_prefix.bin`, at most 4 bytes per tile
                and haplotype, bit-packed per row), read with `ilen_prefix()`. Fixed for the store's
                lifetime: `append` writes rows for its samples iff it is set.
            threads: Thread cap; `None` uses every available core.
            overwrite: Replace an existing `out` (it is deleted first).
            check_ref: `"e"` raises on a REF/FASTA mismatch, `"x"` drops the
                record. Ignored without a reference.
            skip_out_of_scope: Drop symbolic (`<DEL>`, `<INS>`, ...) and
                breakend ALTs instead of raising on the first one. SVAR3 is
                short-read only, so neither can be stored.
            progress: Render live progress.
            log_level: Minimum severity for write-time log lines (see
                `SparseVar2.from_vcf`).
            max_mem: Whole-process byte budget for the concurrency planner, an
                int or a string like `"64GiB"`. `None` detects one (80% of the
                cgroup limit or of total memory), or plans by core count only
                if detection fails.
            info_fields: INFO fields to store, as in `SparseVar2.from_vcf`
                (scalar Integer/Float/Flag; a bare name or an `InfoField` with
                explicit `dtype`/`default`). Stored once per callset site.
            format_fields: FORMAT fields to store, as in
                `SparseVar2.from_vcf` (scalar Integer/Float; a bare name or a
                `FormatField`). Stored per carrier call; no-calls carry none.
                Auto dtypes are narrowed from the values actually stored.
            tuning: Explicit scheduling knobs (see `Tuning`), resolved as in
                `SparseVar2.from_vcf`: `None` is `Tuning()`, every knob
                planner-derived. A value you set is honoured or refused with
                an `InsufficientMemory` error against `max_mem` -- never
                silently shrunk -- and the `svar3 pipeline config` log line
                reports each value as `requested` or `planned`. All six `Tuning` fields apply.
            chunk_size: Variants per dense chunk. `None` (default) derives the
                largest chunk at which the core-bound `reader_workers` is
                affordable under `max_mem` (clamped to 256..25,000 variants);
                an explicit value is used as given. Output is byte-identical
                for every value.
        """
        _check_layout(ploidy, tile_size, block_size, ilen_prefix, check_ref)
        out = _check_out(out, overwrite)
        job = _vcf_job(
            source,
            reference,
            regions=regions,
            merge_overlapping=merge_overlapping,
            samples=samples,
            threads=threads,
            check_ref=check_ref,
            skip_out_of_scope=skip_out_of_scope,
            max_mem=max_mem,
            tuning=tuning,
            chunk_size=chunk_size,
            info_fields=info_fields,
            format_fields=format_fields,
        )
        # Delete only after every input check passed, so a bad call with
        # overwrite=True leaves the existing store intact.
        _clear_out(out)
        return job.run(
            out,
            ploidy=ploidy,
            tile_size=tile_size,
            block_size=block_size,
            progress=progress,
            log_level=log_level,
            ilen_prefix=ilen_prefix,
        )

    @classmethod
    def from_vcf_list(
        cls,
        out: str | Path,
        sources: str | Path | Sequence[str | Path],
        reference: str | Path | None = None,
        *,
        regions: str | tuple[str, int, int] | PathLike | object | None = None,
        merge_overlapping: bool = False,
        ploidy: int = 2,
        tile_size: int = 1_000_000,
        block_size: int = 1024,
        ilen_prefix: bool = False,
        threads: int | None = None,
        overwrite: bool = False,
        check_ref: Literal["e", "x"] = "e",
        skip_out_of_scope: bool = False,
        progress: bool = False,
        log_level: str | int = "info",
        max_mem: int | str | None = None,
        info_fields: Sequence[str | InfoField] | None = None,
        format_fields: Sequence[str | FormatField] | None = None,
        tuning: Tuning | None = None,
        chunk_size: int | None = None,
    ) -> int:
        """Merge many single-sample VCF/BCFs into one SVAR3 store (one callset).

        Each input has exactly one sample, which becomes one store sample
        (named from its header; duplicates raise), in `sources` order. Files
        are k-way merged per contig on the normalized `(pos, ilen, alt)` atom,
        as in `SparseVar2.from_vcf_list`. The whole list is ONE callset
        (spec §5.2): a site present in some files but absent from another is
        **hom-ref** for the samples lacking it (on the callset site list, not
        missing, not unknown), while an in-file `.` call is recorded as
        missing. `missingness` is `"recorded"`. Contigs are converted one at
        a time; every input file is open at once per contig. Returns the
        number of out-of-scope (symbolic/breakend) ALTs dropped (0 unless
        `skip_out_of_scope`).

        Args:
            out: Store directory to create.
            sources: A sequence of bgzipped VCF/BCF paths; a directory (every
                `*.vcf.gz`/`*.vcf.bgz`, then `*.bcf`, name-sorted); one VCF/BCF;
                or a manifest file (one path per line, `#` comments, relative
                entries resolved against the manifest's directory). Indexes
                are built if absent; records must be position-sorted.
            reference: FASTA to validate REF against and left-align indels to.
                `None` trusts every input to be normalized identically (two
                files spelling the same indel differently will not join).
            regions: Restrict conversion, as in `from_vcf`.
            merge_overlapping: Coalesce overlapping (and abutting) regions
                instead of raising on an overlap.
            ploidy: Haplotypes per sample.
            tile_size: Genomic bin width in bp (spec §5.1).
            block_size: Haplotypes per block; a positive multiple of `ploidy`.
            ilen_prefix: Also write the per-(tile, haplotype) indel-length
                prefix sidecar (`ilen_prefix.bin`, at most 4 bytes per tile
                and haplotype, bit-packed per row), read with `ilen_prefix()`. Fixed for the store's
                lifetime: `append` writes rows for its samples iff it is set.
            threads: Thread cap; `None` uses every available core.
            overwrite: Replace an existing `out` (deleted only after every
                input check passed).
            check_ref: `"e"` raises on a REF/FASTA mismatch, `"x"` drops the
                record. Ignored without a reference.
            skip_out_of_scope: Drop symbolic (`<DEL>`, `<INS>`, ...) and
                breakend ALTs instead of raising on the first one. SVAR3 is
                short-read only, so neither can be stored.
            progress: Render live progress.
            log_level: Minimum severity for write-time log lines.
            max_mem: Whole-process byte budget (int or e.g. `"64GiB"`); sizes
                the reader's dense chunks, as in `SparseVar2.from_vcf_list`.
                `None` detects one (80% of the cgroup limit or total memory).
            info_fields: INFO fields to store (resolved against the first
                file's header); first-carrier-wins across files. Stored once
                per callset site.
            format_fields: FORMAT fields to store; each sample keeps its own
                file's value, per carrier call.
            tuning: Explicit scheduling knobs (see `Tuning`), resolved as in
                `SparseVar2.from_vcf`: `None` is `Tuning()`, every knob
                planner-derived. A value you set is honoured or refused with
                an `InsufficientMemory` error against `max_mem` -- never
                silently shrunk -- and the `svar3 pipeline config` log line
                reports each value as `requested` or `planned`. Only `dense_cap`, `merge_threads` and `sample_interval` apply.
            chunk_size: Variants per dense chunk. `None` (default) derives the
                largest chunk at which the core-bound `reader_workers` is
                affordable under `max_mem` (clamped to 256..25,000 variants);
                an explicit value is used as given. Output is byte-identical
                for every value.
        """
        _check_layout(ploidy, tile_size, block_size, ilen_prefix, check_ref)
        out = _check_out(out, overwrite)
        job = _vcf_list_job(
            sources,
            reference,
            regions=regions,
            merge_overlapping=merge_overlapping,
            threads=threads,
            check_ref=check_ref,
            skip_out_of_scope=skip_out_of_scope,
            max_mem=max_mem,
            tuning=tuning,
            chunk_size=chunk_size,
            info_fields=info_fields,
            format_fields=format_fields,
        )
        _clear_out(out)
        return job.run(
            out,
            ploidy=ploidy,
            tile_size=tile_size,
            block_size=block_size,
            progress=progress,
            log_level=log_level,
            ilen_prefix=ilen_prefix,
        )

    @classmethod
    def from_pgen(
        cls,
        out: str | Path,
        source: str | Path,
        reference: str | Path | None = None,
        *,
        regions: str | tuple[str, int, int] | PathLike | object | None = None,
        merge_overlapping: bool = False,
        samples: str | Sequence[str] | PathLike | None = None,
        dosages: Sequence[DosageField] | None = None,
        tile_size: int = 1_000_000,
        block_size: int = 1024,
        ilen_prefix: bool = False,
        threads: int | None = None,
        overwrite: bool = False,
        check_ref: Literal["e", "x"] = "e",
        skip_out_of_scope: bool = False,
        progress: bool = False,
        log_level: str | int = "info",
        max_mem: int | str | None = None,
        tuning: Tuning | None = None,
        chunk_size: int | None = None,
    ) -> int:
        """Convert a PLINK2 PGEN (with its `.pvar`/`.pvar.zst` and `.psam`) to SVAR3.

        Genotypes are decoded natively, as `SparseVar2.from_pgen`.
        The missing genotype (`-1` from `PGEN.read`) is recorded as
        missing, so `missingness` is `"recorded"`. PGEN is diploid (no
        `ploidy`). Returns the number of out-of-scope (symbolic/breakend)
        ALTs dropped (0 unless `skip_out_of_scope`).

        Args:
            out: Store directory to create.
            source: The `.pgen` file.
            reference: FASTA to validate REF against and left-align indels to.
                `None` trusts the input to be normalized already.
            regions: Restrict conversion, as in `SparseVar2.from_pgen`:
                `"chrom:start-end"` is 1-based inclusive; tuple/BED/frame
                inputs are 0-based half-open. Overlapping regions raise unless
                `merge_overlapping=True`.
            merge_overlapping: Coalesce overlapping (and abutting) regions
                instead of raising on an overlap.
            samples: Select and reorder `.psam` samples by name (first
                occurrence wins).
            dosages: Dosage tracks to store as FORMAT fields (see
                `DosageField`; `source="self"` or a separate `.pgen` with the
                same samples and variant count). Stored per carrier call.
            tile_size: Genomic bin width in bp (spec §5.1).
            block_size: Haplotypes per block; a positive even number.
            ilen_prefix: Also write the per-(tile, haplotype) indel-length
                prefix sidecar (`ilen_prefix.bin`, at most 4 bytes per tile
                and haplotype, bit-packed per row), read with `ilen_prefix()`. Fixed for the store's
                lifetime: `append` writes rows for its samples iff it is set.
            threads: Thread cap; `None` uses every available core.
            overwrite: Replace an existing `out` (deleted only after every
                input check passed).
            check_ref: `"e"` raises on a REF/FASTA mismatch, `"x"` drops the
                record. Ignored without a reference.
            skip_out_of_scope: Drop symbolic (`<DEL>`, `<INS>`, ...) and
                breakend ALTs instead of raising on the first one. SVAR3 is
                short-read only, so neither can be stored.
            progress: Render live progress.
            log_level: Minimum severity for write-time log lines.
            max_mem: Whole-process byte budget for the concurrency planner
                (PGEN's RAM law, as `SparseVar2.from_pgen`). `None` detects
                one, or plans by core count only if detection fails.
            tuning: Explicit scheduling knobs (see `Tuning`), resolved as in
                `SparseVar2.from_vcf`: `None` is `Tuning()`, every knob
                planner-derived. A value you set is honoured or refused with
                an `InsufficientMemory` error against `max_mem` -- never
                silently shrunk -- and the `svar3 pipeline config` log line
                reports each value as `requested` or `planned`. `concurrent_chroms`, `dense_cap`, `merge_threads` and `sample_interval` apply.
            chunk_size: Variants per dense chunk. `None` (default) derives the
                largest chunk at which the core-bound `reader_workers` is
                affordable under `max_mem` (clamped to 256..25,000 variants);
                an explicit value is used as given. Output is byte-identical
                for every value.
        """
        _check_layout(2, tile_size, block_size, ilen_prefix, check_ref)
        out = _check_out(out, overwrite)
        job = _pgen_job(
            source,
            reference,
            regions=regions,
            merge_overlapping=merge_overlapping,
            samples=samples,
            dosages=dosages,
            threads=threads,
            check_ref=check_ref,
            skip_out_of_scope=skip_out_of_scope,
            max_mem=max_mem,
            tuning=tuning,
            chunk_size=chunk_size,
        )
        _clear_out(out)
        return job.run(
            out,
            ploidy=2,
            tile_size=tile_size,
            block_size=block_size,
            progress=progress,
            log_level=log_level,
            ilen_prefix=ilen_prefix,
        )

    @classmethod
    def from_svar2(
        cls,
        out: str | Path,
        source: str | Path,
        *,
        regions: str | tuple[str, int, int] | PathLike | object | None = None,
        merge_overlapping: bool = False,
        samples: str | Sequence[str] | PathLike | None = None,
        fields: Sequence[str] | None = None,
        tile_size: int = 1_000_000,
        block_size: int = 1024,
        ilen_prefix: bool = False,
        threads: int | None = None,
        overwrite: bool = False,
        progress: bool = False,
        log_level: str | int = "info",
        max_mem: int | str | None = None,
        tuning: Tuning | None = None,
    ) -> int:
        """Convert a finished SVAR2 store to SVAR3.

        SVAR2 stores carriers only, with no record of no-calls, so the new
        store's `missingness` is `"unknown"`: `decode(missing=True)` and
        `call_rate` raise `MissingnessUnknownError`, and `append` is refused.
        `decode(missing=False)` returns the same calls as `SparseVar2.decode`,
        in position order; where a SNP and an indel share a position, SVAR3
        puts the SNP first and SVAR2 the indel, so sort within a position
        before comparing. Atoms are copied as stored (already normalized), so
        no reference is taken. Returns 0 (no ALT is dropped).

        Args:
            out: Store directory to create.
            source: The SVAR2 store directory.
            regions: Restrict conversion, as in `SparseVar2.from_vcf`:
                `"chrom:start-end"` is 1-based inclusive; tuple/BED/frame
                inputs are 0-based half-open. A call is kept iff its position
                is in a region. Overlapping regions raise unless
                `merge_overlapping=True`.
            merge_overlapping: Coalesce overlapping (and abutting) regions
                instead of raising on an overlap.
            samples: Select and reorder samples by name.
            fields: SVAR2 INFO/FORMAT fields to carry over, by `SparseVar2`
                field key. `None` (default) carries all of them, `[]` none.
                Each keeps its SVAR2 dtype and default.
            tile_size: Genomic bin width in bp (spec §5.1).
            block_size: Haplotypes per block; a positive multiple of ploidy.
            ilen_prefix: Also write the indel-length prefix sidecar, as in
                `from_vcf`.
            threads: Thread cap; `None` uses every available core. Threads are
                shared within and across contigs: the haplotype blocks of a
                contig are encoded in parallel, so a single large contig
                scales too. Contigs with at least 64M `var_key` calls convert
                one at a time and the rest up to 8 at once. Output is
                byte-identical for every value.
            overwrite: Replace an existing `out`. It is deleted only once the
                source is open and the conversion planned, so an error raised
                before then (a `max_mem` too small included) leaves it as it was.
            progress: Render live progress.
            log_level: Minimum severity for write-time log lines.
            max_mem: Whole-process peak-memory budget (int or e.g. `"64GiB"`).
                It sets how many tiles are converted in one pass (and, if
                needed, how many contigs run at once). A value under what one
                tile needs is refused with an `InsufficientMemory` error.
                Memory-mapped pages of SVAR2 field files are not counted or
                released: with `fields`, peak RSS can exceed `max_mem` by up to the
                size of those files.
                `None` uses at most 16 GiB and a quarter of the available
                memory, and is never refused.
            tuning: Explicit scheduling knobs (see `Tuning`):
                `concurrent_chroms` and `sample_interval` apply. An explicit
                `concurrent_chroms` forces that many contigs at once, or is
                refused with an `InsufficientMemory` error if they do not fit
                `max_mem`. `dense_cap` and `merge_threads` have no effect here
                (they apply only when `tile_size > 2**30`).
        """
        from genoray._sample_select import _normalize_samples

        tuning = resolve_tuning(tuning, "svar2")
        source = Path(source)
        meta_path = source / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        meta = json.loads(meta_path.read_text())
        all_samples = [str(s) for s in meta["samples"]]
        ploidy = int(meta["ploidy"])
        contigs = [str(c) for c in meta["contigs"]]
        _check_layout(ploidy, tile_size, block_size, ilen_prefix, "e")
        out = _check_out(out, overwrite)
        # `out` is deleted while `source` is being read.
        old, src = out.resolve(), source.resolve()
        if not out.is_symlink() and (old == src or old in src.parents):
            raise ValueError(f"writing {out} would delete its source {source}")
        if not all_samples:
            raise ValueError(f"No samples found in {source}.")
        if samples is None:
            selected = all_samples
        else:
            selected = _normalize_samples(samples, all_samples)
            if not selected:
                raise ValueError("from_svar2 requires at least one sample")
        pos = {s: i for i, s in enumerate(all_samples)}
        sample_idx = [pos[s] for s in selected]

        stored = _load_field_manifest(meta)
        if fields is None:
            chosen = list(stored.values())
        else:
            unknown = [f for f in fields if f not in stored]
            if unknown:
                raise ValueError(
                    f"unknown SVAR2 field(s) {unknown}; available: {sorted(stored)}"
                )
            chosen = [stored[f] for f in fields]
        field_tuples = [_svar2_field_tuple(meta, f) for f in chosen]

        region_ranges = _normalize_svar2_regions(
            regions, contigs, merge_overlapping=merge_overlapping
        )
        if region_ranges:
            wanted = {c for c, _, _ in region_ranges}
            contigs = [c for c in contigs if c in wanted]
        n_format = sum(t[1] == "format" for t in field_tuples)
        chunk_size = _auto_chunk_size(len(selected), ploidy, n_format_fields=n_format)
        max_mem_bytes = _max_mem_bytes(max_mem)
        # An old `out` is removed by the conversion itself, once planned.
        out.parent.mkdir(parents=True, exist_ok=True)
        from ._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            return _core.run_svar3_svar2_conversion(
                svar2_dir=str(source),
                output_dir=str(out),
                regions=RegionSpec(
                    chroms=contigs,
                    samples=selected,
                    region_ranges=region_ranges,
                    regions_overlap="pos",
                ),
                plan=PlanSettings(
                    chunk_size=chunk_size,
                    max_threads=threads,
                    long_allele_capacity=_LONG_ALLELE_CAPACITY,
                    max_mem_bytes=max_mem_bytes,
                ),
                sample_idx=sample_idx,
                n_src_samples=len(all_samples),
                ploidy=ploidy,
                fields=field_tuples,
                tile_size=tile_size,
                block_size=block_size,
                log_level=level,
                receiver=rx,
                ilen_prefix=bool(ilen_prefix),
                tuning=tuning,
                strict_mem=max_mem is not None,
                overwrite=overwrite,
            )

    @classmethod
    def from_svar1(
        cls,
        out: str | Path,
        source: str | Path,
        reference: str | Path | None = None,
        *,
        regions: str | tuple[str, int, int] | PathLike | object | None = None,
        merge_overlapping: bool = False,
        samples: str | Sequence[str] | PathLike | None = None,
        fields: Sequence[str] | None = None,
        tile_size: int = 1_000_000,
        block_size: int = 1024,
        ilen_prefix: bool = False,
        threads: int | None = None,
        overwrite: bool = False,
        check_ref: Literal["e", "x"] = "e",
        progress: bool = False,
        log_level: str | int = "info",
    ) -> int:
        """Convert a biallelic SVAR1 store to SVAR3.

        Reads the SVAR1 store directly, as `SparseVar2.from_svar1` (no
        intermediate SVAR2). SVAR1 records no no-calls, so the new store's
        `missingness` is `"unknown"` (see `from_svar2`). Returns 0.

        Args:
            out: Store directory to create.
            source: The SVAR1 store directory (biallelic; multiallelic raises).
            reference: FASTA to validate REF against and left-align indels
                to. `None` trusts the store to be normalized already.
            regions: Restrict conversion, as in `from_svar2` (a variant is
                kept iff its position is in a region).
            merge_overlapping: Coalesce overlapping (and abutting) regions
                instead of raising on an overlap.
            samples: Select and reorder samples by name.
            fields: SVAR1 FORMAT fields to carry over. `None` (default)
                carries all (except `mutcat`), `[]` none.
            tile_size: Genomic bin width in bp (spec §5.1).
            block_size: Haplotypes per block; a positive multiple of ploidy.
            ilen_prefix: Also write the indel-length prefix sidecar, as in
                `from_vcf`.
            threads: Thread cap; `None` uses every available core.
            overwrite: Replace an existing `out` (deleted only after every
                input check passed).
            check_ref: `"e"` raises on a REF/FASTA mismatch, `"x"` drops the
                record. Ignored without a reference.
            progress: Render live progress.
            log_level: Minimum severity for write-time log lines.
        """
        from genoray._sample_select import _normalize_samples
        from genoray._svar import SparseVar
        from genoray._svar2 import (
            _read_svar1_metadata,
            _svar1_fields_manifest,
            _svar1_index_arrays,
        )

        source = Path(source)
        if not source.exists():
            raise FileNotFoundError(source)
        all_samples, ploidy, contigs, fields_meta = _read_svar1_metadata(source)
        _check_layout(ploidy, tile_size, block_size, ilen_prefix, check_ref)
        out = _check_out(out, overwrite)
        if not all_samples:
            raise ValueError(f"No samples found in {source}.")
        if not SparseVar(source)._is_biallelic:
            raise ValueError(
                "from_svar1 supports only biallelic SVAR1 stores; this store has "
                "multiallelic variants. Re-create it biallelically first."
            )
        if samples is None:
            selected = all_samples
        else:
            selected = _normalize_samples(samples, all_samples)
            if not selected:
                raise ValueError("from_svar1 requires at least one sample")
        pos = {s: i for i, s in enumerate(all_samples)}
        sample_idx = [pos[s] for s in selected]

        if fields is None:
            chosen = fields_meta
        else:
            available = [n for n in fields_meta if n != "mutcat"]
            unknown = [n for n in fields if n not in available]
            if unknown:
                raise ValueError(
                    f"unknown SVAR1 field(s) {unknown}; available: {sorted(available)}"
                )
            chosen = {n: fields_meta[n] for n in fields}
        format_tuples, src_dtypes = _svar1_fields_manifest(chosen)

        # The FULL contig list gives the global variant-id starts; region
        # filtering selects from its per-contig outputs afterwards.
        per_contig = list(zip(*_svar1_index_arrays(source, contigs)))
        region_ranges = _normalize_svar2_regions(
            regions, contigs, merge_overlapping=merge_overlapping
        )
        keep = [
            i
            for i, c in enumerate(contigs)
            if not region_ranges or any(r[0] == c for r in region_ranges)
        ]
        if region_ranges and not keep:
            raise ValueError(f"No variants found in requested regions for {source}.")
        contigs = [contigs[i] for i in keep]
        cols = list(zip(*[per_contig[i] for i in keep])) or [()] * 7
        starts, lens, pos_pc, rb_pc, ro_pc, ab_pc, ao_pc = (list(c) for c in cols)
        chunk_size = _auto_chunk_size(
            len(selected), ploidy, n_format_fields=len(format_tuples)
        )
        _clear_out(out)
        from ._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            return _core.run_svar3_svar1_conversion(
                svar1_dir=str(source),
                reference_path=None if reference is None else str(reference),
                output_dir=str(out),
                regions=RegionSpec(
                    chroms=contigs,
                    samples=selected,
                    region_ranges=region_ranges,
                    regions_overlap="pos",
                ),
                plan=PlanSettings(
                    chunk_size=chunk_size,
                    max_threads=threads,
                    long_allele_capacity=_LONG_ALLELE_CAPACITY,
                    max_mem_bytes=None,
                ),
                contig_starts=starts,
                contig_lens=lens,
                pos_per_contig=pos_pc,
                ref_bytes_per_contig=rb_pc,
                ref_offsets_per_contig=ro_pc,
                alt_bytes_per_contig=ab_pc,
                alt_offsets_per_contig=ao_pc,
                format_fields=format_tuples,
                format_src_dtypes=src_dtypes,
                sample_idx=sample_idx,
                ploidy=ploidy,
                tile_size=tile_size,
                block_size=block_size,
                check_ref=check_ref,
                log_level=level,
                receiver=rx,
                ilen_prefix=bool(ilen_prefix),
            )

    def append(
        self,
        source: Any,
        reference: str | Path | None = None,
        *,
        source_type: Literal["vcf", "vcf_list", "pgen"] = "vcf",
        **kwargs: Any,
    ) -> int:
        """Add new samples to this store as a new callset (new blocks).

        Always emits `SparseVar3AppendWarning` (spec §5.2): a site called in
        only one callset reads as **unknown** for the other callsets'
        samples (no call, no missing; excluded from `call_rate`'s
        denominator), so re-converting jointly called data is the better
        choice. Appending often is not a supported pattern.

        The store's existing bytes are never modified: new chunks, index rows,
        long alleles and the new callset's site list are written after the
        committed lengths, then `meta.json` is replaced atomically. Bytes an
        interrupted append left past the committed lengths are discarded
        first. `self` is reloaded afterwards (same `fields` selection).

        Args:
            source: As the matching `from_*` writer's source argument.
            reference: FASTA, as in `from_*`.
            source_type: `"vcf"` (`from_vcf`), `"vcf_list"` (`from_vcf_list`)
                or `"pgen"` (`from_pgen`).
            **kwargs: That writer's keyword arguments (including `tuning` and
                `chunk_size`) except `tile_size`,
                `block_size`, `ploidy`, `ilen_prefix` and `overwrite` (taken
                from the store). A store with the `ilen_prefix` sidecar gets
                rows for the new samples; one without stays without.

        Returns:
            The number of out-of-scope ALTs dropped (0 unless
            `skip_out_of_scope`, as `from_*`).

        Raises:
            ValueError: before anything is written, if a sample is already in
                the store, the source's ploidy differs from the store's, the
                store's `missingness` is `"unknown"`, the INFO/FORMAT field
                set differs from the store's (or an explicit dtype/default
                differs), or a source contig is spelled differently from the
                store's (`1` vs `chr1`), or a contig directory is shared with
                another store (`subset_contigs`/`concat`/`split_by_contig`
                with `mode="hardlink"`/`"symlink"`). Also (after writing, before the
                commit; nothing is committed) if the new values of a field do
                not fit the store's dtype.
            TypeError: on `tile_size`, `block_size`, `ploidy`, `ilen_prefix`,
                `overwrite` or an unknown keyword.
            OSError: if another process is writing the store (a store takes a
                single writer; nothing is written). If another writer
                committed since `self` was opened, `ValueError` (reopen and
                retry). Also, before writing, if the store uses a format
                feature (`meta.json` `features`, required or optional) this
                genoray does not know: a writer cannot keep data it does not
                understand consistent (upgrade genoray).
        """
        # Refused before the warning: nothing about this append applies.
        shared = _shared_contig_dirs(self.path, self.contigs)
        if shared:
            raise ValueError(
                f"cannot append to {self.path}: contig directories {shared} are "
                "symlinked or hardlinked to another store (subset_contigs/concat/"
                "split_by_contig with mode='symlink'/'hardlink'), and an append "
                "would modify both stores. Copy the store with mode='copy' first."
            )
        warnings.warn(_APPEND_WARNING, SparseVar3AppendWarning, stacklevel=2)
        builders = {"vcf": _vcf_job, "vcf_list": _vcf_list_job, "pgen": _pgen_job}
        if source_type not in builders:
            raise ValueError(
                f"source_type must be one of {sorted(builders)}, got {source_type!r}"
            )
        fixed = sorted(
            {"tile_size", "block_size", "ploidy", "ilen_prefix", "overwrite"}
            & kwargs.keys()
        )
        if fixed:
            raise TypeError(
                f"append() takes no {fixed}: they are fixed by the existing store"
            )
        run_kw = {k: kwargs.pop(k) for k in ("progress", "log_level") if k in kwargs}
        if self.missingness != "recorded":
            raise ValueError(
                f"cannot append to {self.path}: its missingness is "
                f"{self.missingness!r} (unknown); appending recorded missingness "
                "to data without it is refused."
            )
        job = builders[source_type](source, reference, **kwargs)
        self._check_append(job)
        n = job.run(
            self.path,
            ploidy=self.ploidy,
            tile_size=self.tile_size,
            block_size=self.block_size,
            append=True,
            **run_kw,
        )
        self.__init__(
            self.path,
            fields=[f.key for f in self._fields],
            verify_checksums=self._verify_checksums,
            chunk_cache=self._chunk_cache,
            io=self._io,
        )
        return n

    def _check_append(self, job: _Job) -> None:
        """Validate an append of `job` before anything is written."""
        dup = sorted(set(job.samples) & set(self._sample_idx))
        if dup or len(set(job.samples)) != len(job.samples):
            raise ValueError(
                f"samples {dup} are already in the store (or repeated); appended "
                "samples must be new."
            )
        src_ploidy = job.ploidy()
        if src_ploidy is not None and src_ploidy != self.ploidy:
            raise ValueError(
                f"ploidy mismatch: the store has ploidy {self.ploidy}, the source "
                f"has {src_ploidy}."
            )
        have = sorted(f"{e['category']}/{e['name']}" for e in self._meta["fields"])
        got = sorted(f"{t[1]}/{t[0]}" for t in job.fields)
        if have != got:
            raise ValueError(
                f"appended fields must match the store's fields: store has {have}, "
                f"got {got}."
            )
        for c in job.contigs:
            norm = self._cnorm.norm(c)
            if norm is not None and norm != c:
                raise ValueError(
                    f"source contig {c!r} is spelled {norm!r} in the store; rename "
                    "it to match before appending."
                )

    # ------------------------------------------------------------------
    # Store operations (SVAR2 parity)
    # ------------------------------------------------------------------

    def subset_contigs(
        self,
        output: str | Path,
        contigs: str | Sequence[str],
        *,
        mode: Mode = "copy",
        overwrite: bool = False,
    ) -> None:
        """Write a new SVAR3 store holding only `contigs` of this one.

        A file-level operation, as `SparseVar2.subset_contigs`: each kept
        contig's directory (chunks, chunk index, site lists, INFO columns,
        long-allele table, `ilen_prefix` sidecar) is copied or linked as is,
        then a new `meta.json` (same samples, fields, callsets; only the
        kept contigs) is committed last. Contigs keep this store's order.

        Args:
            output: The new store's directory.
            contigs: Contig names (either `chr1` or `1` spelling).
            mode: `"copy"` (default), `"hardlink"`, `"symlink"` or `"move"`
                (moves the directories out of this store, which can no longer
                read them). A store sharing contig directories with another
                (`"hardlink"`/`"symlink"`) refuses `append`. A `"symlink"`
                output's source does not: appending to the source changes
                the output too, and deletes the superseded site-id map
                (`site_ids/{n}.bin`) through the shared directories, so the
                output's site-id queries then fail. Re-copy it, or use
                `"copy"`.
            overwrite: Replace an existing `output`.

        Raises:
            ValueError: an unknown contig, or `output` is this store.
            FileExistsError: `output` exists and `overwrite=False`.
        """
        wanted = [contigs] if isinstance(contigs, str) else list(contigs)
        resolved = {self._resolve_contig(c) for c in wanted}
        out = Path(output)
        if out.exists() and out.resolve() == self.path.resolve():
            raise ValueError("cannot write a subset in place (output == source)")
        kept = [c for c in self.contigs if c in resolved]
        _compose_store(out, [(self.path, kept)], mode, overwrite)

    def split_by_contig(
        self, out_dir: str | Path, *, mode: Mode = "copy", overwrite: bool = False
    ) -> list[Path]:
        """One single-contig store per contig, at `out_dir/{contig}.svar3`.

        As `subset_contigs` per contig (same `mode` and `overwrite`); returns
        the new stores' paths in this store's contig order.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for c in self.contigs:
            p = out_dir / f"{c}.svar3"
            self.subset_contigs(p, [c], mode=mode, overwrite=overwrite)
            paths.append(p)
        return paths

    @classmethod
    def concat(
        cls,
        output: str | Path,
        sources: Sequence[str | Path | SparseVar3],
        *,
        mode: Mode = "copy",
        overwrite: bool = False,
    ) -> None:
        """Concatenate SVAR3 stores with disjoint contigs into one store.

        Every source must have the same structure: identical `meta.json`
        except for its contigs and each callset's `sources` list -- the same
        samples in the same order, ploidy, `tile_size`, `block_size`,
        `missingness`, `ilen_prefix`, fields (names, categories, defaults
        and resolved dtypes) and callset/block layout (so appended stores
        concat only with stores appended alike). Every per-contig file,
        including each contig's long-allele table and site lists, is
        per-contig, so contig directories are copied (or linked) as is. The
        output's contigs are natsorted; each callset's `sources` is the
        union of the sources'.

        Raises:
            ValueError: no sources, a contig in more than one source, a
                structural mismatch (the message names the differing
                `meta.json` keys; for field dtypes, write the sources with
                explicit dtypes), or `output` is one of the sources.
            FileExistsError: `output` exists and `overwrite=False`.
        """
        paths = [Path(s.path if isinstance(s, SparseVar3) else s) for s in sources]
        if not paths:
            raise ValueError("concat requires at least one source")
        out = Path(output)
        if out.exists() and any(out.resolve() == p.resolve() for p in paths):
            raise ValueError(
                "cannot write concat output in place (output == one of the sources)"
            )
        owner: dict[str, Path] = {}
        for p in paths:
            for c in cls(p).contigs:
                if c in owner:
                    raise ValueError(
                        f"contig {c!r} appears in multiple sources; concat requires "
                        "disjoint contigs"
                    )
                owner[c] = p
        parts = [(owner[c], [c]) for c in natsorted(owner)]
        _compose_store(out, parts, mode, overwrite)

    def compress(
        self,
        output: str | Path,
        *,
        codecs: Sequence[Literal["Z", "H"]] = ("Z", "H"),
        level: int = 19,
        overwrite: bool = False,
        threads: int | None = None,
    ) -> Path:
        """Write a cold (compressed) copy of this store for archival.

        Every callset site list becomes `sites.bin.zst`. Each hot chunk is
        encoded with every codec in `codecs` and keeps the smallest result
        (hot if none is smaller; ties go to the lower codec id): `"Z"` is
        zstd of the chunk, `"H"` stores each haplotype's calls as
        site-index deltas and entropy-codes them, which wins where zstd of
        the hot bytes does not (e.g. large cohorts of rare variants). A chunk that is already cold is copied as it is, so
        compressing a `"mixed"` store (see `storage`) only encodes the hot
        part. A chunk over the H decoder's bounds (more than 2**22
        haplotypes or sites, or more than 256 MiB decoded) never gets `"H"`
        and falls back to `"Z"` (or hot): a ratio cost only. Queries read a cold store unchanged, decoding a chunk the first
        time it is touched (`chunk_cache`); `decompress` restores the hot
        layout. The output declares the required format feature
        `cold_chunks`: older genoray versions refuse it by name.

        Output bytes are identical at every thread count. Per-chunk CRC-32s
        are carried over unchanged (they cover the hot bytes), so `verify()`
        checks a cold store end to end.

        Args:
            output: The new store's directory.
            codecs: Codecs to try on hot chunks, a subset of `("Z", "H")`.
                Chunks that are already cold are copied as stored.
            level: zstd level (1-22) for every codec and the site lists.
            overwrite: Replace an existing `output`.
            threads: Worker threads (default: all CPUs).

        Returns:
            `output`, as a `Path`.

        Raises:
            ValueError: unknown or empty `codecs`, `level` outside 1-22, or
                `output` is this store.
            FileExistsError: `output` exists and `overwrite=False`.
        """
        names = list(dict.fromkeys(codecs))
        bad = [c for c in names if c not in ("Z", "H")]
        if bad or not names:
            raise ValueError(
                f"codecs must be a non-empty subset of Z, H; got {codecs!r}"
            )
        if not 1 <= level <= 22:
            raise ValueError(f"level must be in 1..=22; got {level}")
        return self._rewrite(
            output,
            overwrite,
            lambda out, ow: _core.svar3_compress(
                str(self.path), out, names, level, threads, ow
            ),
        )

    def decompress(
        self,
        output: str | Path,
        *,
        overwrite: bool = False,
        threads: int | None = None,
    ) -> Path:
        """Write a hot copy of this (cold or mixed) store.

        The inverse of `compress`: every chunk and site list is decoded and
        the `cold_chunks` feature is dropped. Compressing then decompressing
        a store the writer made restores its chunk and site-list files byte
        for byte.

        Args:
            output: The new store's directory.
            overwrite: Replace an existing `output`.
            threads: Worker threads (default: all CPUs).

        Returns:
            `output`, as a `Path`.

        Raises:
            ValueError: `output` is this store.
            FileExistsError: `output` exists and `overwrite=False`.
        """
        return self._rewrite(
            output,
            overwrite,
            lambda out, ow: _core.svar3_decompress(str(self.path), out, threads, ow),
        )

    def _rewrite(
        self, output: str | Path, overwrite: bool, run: Callable[[str, bool], None]
    ) -> Path:
        """Run a whole-store rewrite `run(output, overwrite)`."""
        out = Path(output)
        src, dst = self.path.resolve(), out.resolve()
        if dst == src:
            raise ValueError("cannot write in place (output == source)")
        if src.is_relative_to(dst) or dst.is_relative_to(src):
            raise ValueError(
                f"output {out} and source {self.path} must not contain one another "
                "(overwriting would delete the source)"
            )
        out = _check_out(out, overwrite)
        # The Rust rewrite locks the source first, then deletes an old `out`
        # (so a locked source costs nothing), and removes a partial output it
        # created itself.
        run(str(out), overwrite)
        return out

    def write_view(
        self,
        regions: str | tuple[str, int, int] | Path | object,
        samples: str | Sequence[str] | Path,
        output: str | Path,
        fields: Sequence[str] | None = None,
        *,
        merge_overlapping: bool = False,
        regions_overlap: Literal["pos", "variant"] = "pos",
        call_filter: CallFilter | None = None,
        drop_empty_sites: bool = False,
        overwrite: bool = False,
        threads: int | None = None,
        progress: bool = False,
        log_level: str | int = "info",
    ) -> None:
        """Write the sites of `regions` for `samples` as a new SVAR3 store.

        Decodes this store's chunks for the kept haplotypes and re-tiles and
        re-blocks them through the SVAR3 writer, contig by contig. Memory
        grows with the selected sites of one contig (as conversion), plus one
        tile of chunks. The view keeps this store's `tile_size`,
        `block_size`, `missingness`, `ilen_prefix` sidecar and field dtypes, and its callset structure: kept samples
        stay grouped by their callset (a callset with no kept sample is
        dropped), so a site listed by a callset stays listed for that
        callset's kept samples and `call_rate`, hom-ref and unknown reads are
        those of this store restricted to the view. By default **a site with
        no carrier left among the kept samples stays listed** (it reads as
        hom-ref or missing for them, not as unknown); `decode`, `region_counts`,
        `call_rate` and the fields of the view equal the same queries on this
        store restricted to the view's samples and regions.

        **`call_filter` does not drop failing calls the way
        `SparseVar2.write_view` does.** A carrier call of an in-scope sample
        whose FORMAT value fails the test stops being a carrier, and what it
        becomes depends on this store's `missingness`:

        - `"recorded"`: the call becomes **MISSING** (a filtered genotype is a
          no-call). The site stays listed, so `decode(missing=True)` returns
          the call as missing and `call_rate` at the site drops by one
          haplotype per filtered call.
        - `"unknown"`: the store cannot record a no-call, so the call is
          **dropped** and the haplotype reads as reference (hom-ref) there.

        Either way the site stays listed even if no carrier is left, unless
        `drop_empty_sites=True` (a filtered call that became missing still
        keeps the site; one dropped on an `"unknown"` store does not).

        **`drop_empty_sites=True`** drops, after `call_filter`, every site at
        which no kept haplotype of any callset of the view has an ALT call
        **or a missing call**: exactly the sites that are hom-ref for every
        kept haplotype. (An `"unknown"` store has no missing calls, so there
        only ALT calls count.) A site that some callset of the view does not
        list is never dropped: it is unknown for that callset's haplotypes,
        and dropping it would make it read as reference. A dropped site is
        removed from every callset of the view together, with its INFO
        rows. Reading it as unlisted is
        lossless: `decode`, `region_counts`, fields, `ilen_prefix` and
        `dense_slab` (`SLAB_REF`, as at any position no callset lists) are
        unchanged. Only `call_rate` differs: the site is **absent**, where the
        default view reports it as fully called. Sites that stay are
        untouched, so `call_rate` at them equals this store's restricted to
        the view. With several callsets this costs one extra pass (calls
        only, no FORMAT values) over the chunks of every callset but the
        first.

        Args:
            regions: Region string, `(chrom, start, end)` tuple, BED path or a
                list of those (as `SparseVar2.write_view`). Contigs absent
                from `regions` are not in the view.
            samples: Sample names, or a path to a sample list. Samples are
                ordered by callset (store order), then as given within one.
            output: The new store's directory.
            fields: Stored fields (`available_fields` keys) to carry; `None`
                (default) carries none.
            merge_overlapping: Merge overlapping regions instead of raising.
            regions_overlap: `"pos"` (default; a site is kept iff its
                position is in a region) or `"variant"` (iff its span
                overlaps one, as `decode`).
            call_filter: A :class:`~genoray.CallFilter` over a stored FORMAT
                field (need not be in `fields`). An in-scope carrier
                haplotype whose value fails the test is no longer a carrier:
                on a `"recorded"` store it becomes a **missing** call (a
                filtered genotype is a no-call; `call_rate` drops), on an
                `"unknown"` store it is dropped and reads as reference. Per
                haplotype; the site stays listed unless `drop_empty_sites`.
                See the call_filter paragraph above.
            drop_empty_sites: Drop the sites with no ALT and no missing
                call among the kept haplotypes of every callset (after
                `call_filter`), i.e. hom-ref for all of them, and listed by
                every callset of the view. Default `False`
                keeps them listed. Lossless except for `call_rate`, which no
                longer reports them.
            overwrite: Replace an existing `output`.
            threads: Threads that read source blocks (default: all CPUs).
            progress: Render per-contig progress.
            log_level: As `from_vcf`.

        Raises:
            ValueError: unknown samples/fields/contigs, no sample, no region
                on any contig, a non-FORMAT `call_filter` field, `output` is
                this store, or a corrupt source chunk.
            FileExistsError: `output` exists and `overwrite=False`.
        """
        from genoray._sample_select import _normalize_samples

        out = _check_out(output, overwrite)
        if out.exists() and out.resolve() == self.path.resolve():
            raise ValueError(
                "output resolves to the same path as the source; cannot write a "
                "view in place"
            )
        _check_overlap(regions_overlap)
        if regions is None:
            raise ValueError("write_view requires regions")
        ranges = _normalize_svar2_regions(
            regions, self.contigs, merge_overlapping=merge_overlapping
        )
        by_contig: dict[str, list[tuple[int, int]]] = {}
        for chrom, start, end in ranges:
            by_contig.setdefault(self._resolve_contig(chrom), []).append((start, end))
        contigs = [c for c in self.contigs if c in by_contig]
        if not contigs:
            raise ValueError("No requested regions match the store's contigs.")
        regs = [sorted(_validate_regions(by_contig[c])) for c in contigs]
        names = _normalize_samples(samples, self.available_samples)
        if not names:
            raise ValueError("write_view requires at least one sample")
        sample_idx = self._sample_indices(names)
        keys: list[str] = [] if fields is None else list(dict.fromkeys(fields))
        unknown = [k for k in keys if k not in self.available_fields]
        if unknown:
            raise ValueError(
                f"Fields not found in store: {unknown}; available fields: "
                f"{sorted(self.available_fields)}"
            )
        order = {
            (e["name"], e["category"]): i for i, e in enumerate(self._meta["fields"])
        }
        field_idx = sorted(
            order[(self.available_fields[k].name, self.available_fields[k].category)]
            for k in keys
        )
        cf = None
        if call_filter is not None:
            sf = self.available_fields.get(call_filter.field)
            if sf is None:
                raise ValueError(
                    f"call_filter field {call_filter.field!r} is not in this store; "
                    f"available fields: {sorted(self.available_fields)}"
                )
            if sf.category != "format":
                raise ValueError(
                    f"call_filter field {call_filter.field!r} is a {sf.category} "
                    "field; only FORMAT (per-sample) fields can filter calls"
                )
            scope = None
            if call_filter.samples is not None:
                missing = [s for s in call_filter.samples if s not in self._sample_idx]
                if missing:
                    raise ValueError(
                        f"call_filter.samples names {len(missing)} sample(s) not in "
                        f"this store, e.g. {missing[:3]!r}"
                    )
                scope = sorted({self._sample_idx[s] for s in call_filter.samples})
            cf = (
                order[(sf.name, sf.category)],
                call_filter.op,
                float(call_filter.threshold),
                bool(call_filter.keep_missing),
                scope,
            )
        _clear_out(out)
        from genoray._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            _core.run_svar3_view(
                source_dir=str(self.path),
                output_dir=str(out),
                contigs=contigs,
                regions=regs,
                regions_overlap=regions_overlap,
                samples=sample_idx,
                fields=field_idx,
                call_filter=cf,
                drop_empty_sites=bool(drop_empty_sites),
                threads=threads,
                log_level=level,
                receiver=rx,
            )


_SVAR2_HTYPE = {"f16": "float", "f32": "float", "bool": "flag"}


def _svar2_field_tuple(meta: dict, f: StoredField) -> tuple:
    """`(name, category, htype, dtype, default)` of a stored SVAR2 field.

    The stored dtype is kept, so values (and missing sentinels) round-trip.
    """
    (entry,) = (
        e for e in meta["fields"] if e["name"] == f.name and e["category"] == f.category
    )
    dtype = entry["dtype"]
    return (f.name, f.category, _SVAR2_HTYPE.get(dtype, "int"), dtype, f.default)


def _check_layout(
    ploidy: int, tile_size: int, block_size: int, ilen_prefix: bool, check_ref: str
) -> None:
    """Validate the store-shape kwargs every SVAR3 writer takes."""
    if not isinstance(ilen_prefix, (bool, np.bool_)):
        raise TypeError(f"ilen_prefix must be a bool, got {ilen_prefix!r}")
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


def _shared_contig_dirs(store: Path, contigs: Sequence[str]) -> list[str]:
    """Contigs whose directory is a symlink or holds a hardlinked file."""
    shared = []
    for c in contigs:
        d = store / c
        if d.is_symlink() or any(
            f.stat().st_nlink > 1 for f in d.rglob("*") if f.is_file()
        ):
            shared.append(c)
    return shared


def _compose_store(
    out: Path, parts: list[tuple[Path, list[str]]], mode: Mode, overwrite: bool
) -> None:
    """Write a store made of `parts` (`(store, contigs)`).

    Validate, copy or link each contig directory as is, then commit the
    combined `meta.json` (built and validated in Rust from the sources'
    `meta.json`).
    """
    if mode not in ("copy", "hardlink", "symlink", "move"):
        raise ValueError(f"unknown mode {mode!r}")
    if not any(cs for _, cs in parts):
        raise ValueError("no contigs to write")
    spec = [(str(p), list(cs)) for p, cs in parts]
    _core.svar3_compose_meta(spec)  # raises ValueError before any write
    out = _check_out(out, overwrite)
    _clear_out(out)
    out.mkdir(parents=True)
    for store, cs in parts:
        for c in cs:
            _copy_contig_dir(Path(store) / c, out / c, mode)
    _core.svar3_compose_meta(spec, str(out))


def _check_out(out: str | Path, overwrite: bool) -> Path:
    out = Path(out)
    if (out.exists() or out.is_symlink()) and not overwrite:
        raise FileExistsError(
            f"Output path {out} already exists. Use overwrite=True to overwrite."
        )
    return out


def _clear_out(out: Path) -> None:
    """Delete an existing `out` (call only after every input check passed).

    A directory is deleted under its SVAR3 writer lock, so a store another
    process is writing raises `OSError` instead of being deleted under it.
    """
    if out.exists() or out.is_symlink():
        if out.is_dir() and not out.is_symlink():
            _core.svar3_remove_store(str(out))
        else:
            out.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)


def _max_mem_bytes(max_mem: int | str | None) -> int | None:
    """`max_mem` in bytes; `None` detects a budget (or `None` if that fails)."""
    if max_mem is not None:
        return parse_memory(max_mem)
    try:
        return detect_memory_budget()
    except RuntimeError as e:
        warnings.warn(
            f"could not detect a memory budget ({e}); planning by core count "
            "only. Pass max_mem explicitly to plan against a byte budget.",
            stacklevel=3,
        )
        return None


def _slab_positions(positions: Any) -> np.ndarray:
    """`dense_slab` positions as a C-contiguous `uint32` array, validated."""
    pos = np.asarray(positions)
    if pos.ndim != 1:
        raise ValueError(f"positions must be 1-D; got shape {pos.shape}")
    if pos.size == 0:
        return np.empty(0, np.uint32)
    if not np.issubdtype(pos.dtype, np.integer):
        raise ValueError(f"positions must be integers; got dtype {pos.dtype}")
    if pos.min() < 0 or pos.max() > _U32_MAX:
        raise ValueError(f"positions must be in [0, {_U32_MAX}]")
    if (np.diff(pos.astype(np.int64)) <= 0).any():  # unsigned diff wraps
        raise ValueError("positions must be strictly increasing")
    return np.ascontiguousarray(pos, dtype=np.uint32)


def _slab_alleles(alleles: Any, n: int) -> np.ndarray:
    """`dense_slab` alleles as `n` uppercase ASCII bases (`uint8`)."""
    if isinstance(alleles, str):
        alleles = alleles.encode()
    if isinstance(alleles, (bytes, bytearray, memoryview)):
        a = np.frombuffer(bytes(alleles), np.uint8)
    else:
        arr = np.asarray(alleles)
        if arr.ndim != 1:
            raise ValueError(f"alleles must be 1-D; got shape {arr.shape}")
        if arr.dtype == np.uint8:
            a = arr
        elif arr.dtype.kind in "SU" or arr.dtype == object:
            items = [x.encode() if isinstance(x, str) else bytes(x) for x in arr]
            if any(len(x) != 1 for x in items):
                raise ValueError("alleles must be one base each")
            a = np.frombuffer(b"".join(items), np.uint8)
        else:
            raise ValueError(f"alleles must be bases; got dtype {arr.dtype}")
    if len(a) != n:
        raise ValueError(f"need one allele per position ({n}); got {len(a)}")
    a = np.where((a >= ord("a")) & (a <= ord("z")), a - 32, a).astype(np.uint8)
    if not np.isin(a, np.frombuffer(b"ACGT", np.uint8)).all():
        raise ValueError("alleles must be A, C, G or T")
    return np.ascontiguousarray(a)


def _check_overlap(regions_overlap: str) -> None:
    if regions_overlap not in ("variant", "pos"):
        raise ValueError(
            f"regions_overlap must be 'variant' or 'pos'; got {regions_overlap!r}"
        )


def _validate_regions(regions: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """`clamp_regions`, then clamp both bounds to `2**32 - 1`.

    `clamp_regions` (#227) validates (`end < start` raises `ValueError`) and
    clamps negative bounds to 0 but leaves large bounds alone. The SVAR3
    reader takes `u32`, so bounds above `2**32 - 1` also clamp to it rather
    than raising `OverflowError` at the Rust boundary.
    """
    return [(min(s, _U32_MAX), min(e, _U32_MAX)) for s, e in clamp_regions(regions)]


def _int_array(x: Any, what: str, n: int) -> np.ndarray:
    """`x` as an int64 array of indices in `[0, n)`."""
    a = np.asarray(x)
    if a.size == 0:
        return a.astype(np.int64)
    if a.dtype.kind not in "iu":
        raise ValueError(f"{what} must be integers; got dtype {a.dtype}")
    if a.min() < 0 or a.max() >= n:
        bad = a[(a < 0) | (a >= n)][0]
        raise ValueError(f"{what}: index {bad} out of range [0, {n})")
    return a.astype(np.int64)


def _region_arrays(regions: Any) -> tuple[np.ndarray, np.ndarray]:
    """`_validate_regions` as `uint32` `(starts, ends)`; integer arrays are vectorized."""
    if isinstance(regions, np.ndarray) and regions.dtype.kind in "iu":
        if regions.ndim != 2 or regions.shape[1] != 2:
            raise ValueError(f"regions must have shape (R, 2); got {regions.shape}")
        reg = regions
        bad = np.flatnonzero(reg[:, 1] < reg[:, 0])
        if len(bad):
            s, e = reg[bad[0]].tolist()
            raise ValueError(f"Invalid region ({s}, {e}): end must be >= start.")
        # Bounds first: clipping to 2**32 - 1 overflows narrower dtypes.
        if reg.dtype.itemsize < 8:
            reg = reg.astype(np.int64)
        reg = np.clip(reg, 0, _U32_MAX)
    else:
        reg = np.array(_validate_regions(regions), dtype=np.int64).reshape(-1, 2)
    return reg[:, 0].astype(np.uint32), reg[:, 1].astype(np.uint32)


def _resolve_contigs(
    v: Any, regions: object, merge_overlapping: bool = False
) -> tuple[list[str], list[tuple[str, int, int]]]:
    """Resolve the contigs to convert and the 0-based half-open ranges to read.

    Contigs are those with at least one record (in the requested regions, if
    any), natsorted. Same rules as `SparseVar2.from_vcf`: without `regions`,
    each contig with a known length gets one `[0, len)` range so the reader
    can shard it.
    """
    all_contigs = list(v.seqnames)
    region_ranges = _normalize_svar2_regions(
        regions, all_contigs, merge_overlapping=merge_overlapping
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


_APPEND_WARNING = (
    "SparseVar3.append adds a new callset: sites called in only one callset "
    "read as unknown (no call, no missing) for the other callsets' samples. "
    "If the samples were called jointly, re-convert them together instead; "
    "appending often is not a supported pattern."
)


@dataclass
class _Job:
    """A validated source, ready to write as one callset.

    `run(out, *, ploidy, tile_size, block_size, progress=False,
    log_level="info", append=False)` writes it (a new store, or an append to
    `out`). `ploidy()` is the source's own ploidy, if it has one.
    """

    samples: list[str]
    #: Field tuples `(name, category, htype, dtype, default)`.
    fields: list[tuple]
    contigs: list[str]
    ploidy: Callable[[], int | None]
    run: Callable[..., int]


def _vcf_ploidy(path: Path) -> int | None:
    """Ploidy of the first record of a VCF/BCF (`None` if it has none)."""
    from cyvcf2 import VCF as _CyVCF

    v = _CyVCF(str(path))
    try:
        rec = next(iter(v), None)
        return None if rec is None else int(rec.ploidy)
    finally:
        v.close()


def _check_chunk_size(chunk_size: int | None) -> None:
    """Reject a non-positive explicit `chunk_size` (`None` lets the planner derive it)."""
    if chunk_size is None:
        return
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int | np.integer):
        raise TypeError(f"chunk_size must be None or an int; got {chunk_size!r}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be None or >= 1; got {chunk_size!r}")


def _vcf_job(
    source: str | Path,
    reference: str | Path | None = None,
    *,
    regions: str | tuple[str, int, int] | PathLike | object | None = None,
    merge_overlapping: bool = False,
    samples: str | Sequence[str] | PathLike | None = None,
    threads: int | None = None,
    check_ref: Literal["e", "x"] = "e",
    skip_out_of_scope: bool = False,
    max_mem: int | str | None = None,
    info_fields: Sequence[str | InfoField] | None = None,
    format_fields: Sequence[str | FormatField] | None = None,
    tuning: Tuning | None = None,
    chunk_size: int | None = None,
) -> _Job:
    """`from_vcf`'s input checks and its writer call."""
    tuning = resolve_tuning(tuning, "vcf")
    _check_chunk_size(chunk_size)
    from cyvcf2 import VCF as _CyVCF

    from genoray._sample_select import _normalize_samples

    _validate_check_ref(check_ref)
    source = Path(source)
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

    contigs, region_ranges = _resolve_contigs(v, regions, merge_overlapping)
    if not contigs:
        raise ValueError(f"No variants found in {source}.")
    flds = _resolve_fields(str(source), info_fields, format_fields)
    info = [t for t in flds if t[1] == "info"]
    format_ = [t for t in flds if t[1] == "format"]
    max_mem_bytes = _max_mem_bytes(max_mem)

    def run(
        out: Path,
        *,
        ploidy: int,
        tile_size: int,
        block_size: int,
        progress: bool = False,
        log_level: str | int = "info",
        append: bool = False,
        ilen_prefix: bool = False,
    ) -> int:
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
                fields=FieldSpec(info=info, format=format_),
                ploidy=ploidy,
                tile_size=tile_size,
                block_size=block_size,
                check_ref=check_ref,
                skip_out_of_scope=skip_out_of_scope,
                log_level=level,
                receiver=rx,
                append=append,
                ilen_prefix=bool(ilen_prefix),
                tuning=tuning,
                chunk_size_request=chunk_size,
            )

    return _Job(selected_samples, flds, contigs, lambda: _vcf_ploidy(source), run)


def _vcf_list_job(
    sources: str | Path | Sequence[str | Path],
    reference: str | Path | None = None,
    *,
    regions: str | tuple[str, int, int] | PathLike | object | None = None,
    merge_overlapping: bool = False,
    threads: int | None = None,
    check_ref: Literal["e", "x"] = "e",
    skip_out_of_scope: bool = False,
    max_mem: int | str | None = None,
    info_fields: Sequence[str | InfoField] | None = None,
    format_fields: Sequence[str | FormatField] | None = None,
    tuning: Tuning | None = None,
    chunk_size: int | None = None,
) -> _Job:
    """`from_vcf_list`'s input checks and its writer call."""
    tuning = resolve_tuning(tuning, "vcf_list")
    _check_chunk_size(chunk_size)
    _validate_check_ref(check_ref)
    paths = _resolve_vcf_sources(sources)
    _check_fd_budget(len(paths))
    samples, per_file_contigs = _probe_vcf_list(paths)
    contig_set = {c for _p, cs in per_file_contigs for c in cs}
    contigs = natsorted(contig_set)
    if not contigs:
        raise ValueError("No variants found in any input.")
    region_ranges = _normalize_svar2_regions(
        regions, sorted(contig_set), merge_overlapping=merge_overlapping
    )
    if regions is not None:
        by_contig: dict[str, list[tuple[int, int]]] = {}
        for chrom, start, end in region_ranges:
            by_contig.setdefault(chrom, []).append((start, end))
        contigs = [c for c in contigs if c in by_contig]
        if not contigs:
            raise ValueError("No requested regions match any input contig.")
        region_ranges = [(c, s, e) for c in contigs for s, e in by_contig[c]]
    flds = _resolve_fields(str(paths[0]), info_fields, format_fields)
    info = [t for t in flds if t[1] == "info"]
    format_ = [t for t in flds if t[1] == "format"]
    max_mem_bytes = _max_mem_bytes(max_mem)
    membership = [
        [c in file_contigs for _p, file_contigs in per_file_contigs] for c in contigs
    ]

    def run(
        out: Path,
        *,
        ploidy: int,
        tile_size: int,
        block_size: int,
        progress: bool = False,
        log_level: str | int = "info",
        append: bool = False,
        ilen_prefix: bool = False,
    ) -> int:
        # As SVAR2: the budget sizes the dense chunk (contigs run one at a
        # time). The SVAR3 chunk also holds a missing grid as large as the
        # genotype grid, charged here as a doubled ploidy.
        target = (
            None
            if max_mem_bytes is None
            else min(
                _DENSE_CHUNK_TARGET_BYTES,
                max_mem_bytes
                // (_VCF_LIST_CONCURRENT_JOBS * _VCF_LIST_IN_FLIGHT_CHUNKS_PER_JOB),
            )
        )
        auto_chunk = _auto_chunk_size(
            len(samples), 2 * ploidy, n_format_fields=len(format_), max_mem=target
        )
        from ._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            return _core.run_svar3_vcf_list_conversion(
                vcf_paths=[str(p) for p in paths],
                reference_path=None if reference is None else str(reference),
                output_dir=str(out),
                regions=RegionSpec(
                    chroms=contigs,
                    samples=samples,
                    region_ranges=region_ranges,
                    regions_overlap="pos",
                ),
                plan=PlanSettings(
                    chunk_size=auto_chunk,
                    max_threads=threads,
                    long_allele_capacity=_LONG_ALLELE_CAPACITY,
                ),
                contig_membership=membership,
                fields=FieldSpec(info=info, format=format_),
                ploidy=ploidy,
                tile_size=tile_size,
                block_size=block_size,
                check_ref=check_ref,
                skip_out_of_scope=skip_out_of_scope,
                log_level=level,
                receiver=rx,
                append=append,
                ilen_prefix=bool(ilen_prefix),
                tuning=tuning,
                chunk_size_request=chunk_size,
            )

    return _Job(samples, flds, contigs, lambda: _vcf_ploidy(paths[0]), run)


def _max_tile_records(pvar: Path, contigs: list[str], tile_size: int) -> int | None:
    """Most `.pvar` records in any single `tile_size` tile of `contigs`.

    The SVAR3 Tiler keeps one open tile's site data resident (dosage runs make
    that dense), so the PGEN RAM law charges this, not the contig's record
    count (`None` when no record matches, so the planner falls back to the
    contig record count rather than charging nothing). Tile = 0-based
    position // `tile_size`, as the Tiler keys it. Region restriction is
    ignored, which only over-counts.
    """
    import polars as pl

    from genoray._pgen import _scan_pvar

    counts = (
        _scan_pvar(pvar)
        .filter(pl.col("#CHROM").is_in(contigs))
        .group_by("#CHROM", ((pl.col("POS") - 1) // tile_size).alias("tile"))
        .len()
        .select(pl.col("len").max())
        .collect()
    )
    top = counts.item()
    return None if top is None else int(top)


def _pgen_job(
    source: str | Path,
    reference: str | Path | None = None,
    *,
    regions: str | tuple[str, int, int] | PathLike | object | None = None,
    merge_overlapping: bool = False,
    samples: str | Sequence[str] | PathLike | None = None,
    dosages: Sequence[DosageField] | None = None,
    threads: int | None = None,
    check_ref: Literal["e", "x"] = "e",
    skip_out_of_scope: bool = False,
    max_mem: int | str | None = None,
    tuning: Tuning | None = None,
    chunk_size: int | None = None,
) -> _Job:
    """`from_pgen`'s input checks and its writer call (PGEN is diploid)."""
    tuning = resolve_tuning(tuning, "pgen")
    _check_chunk_size(chunk_size)
    from genoray._pgen_meta import _read_psam

    _validate_check_ref(check_ref)
    source = Path(source)
    if source.suffix != ".pgen":
        raise ValueError(f"Expected a .pgen file, got {source}")
    if not source.exists():
        raise FileNotFoundError(source)
    pvar = _find_pvar(source)
    psam = source.with_suffix(".psam")
    if not psam.exists():
        raise FileNotFoundError(psam)
    all_psam_samples = [str(x) for x in _read_psam(psam).tolist()]
    if not all_psam_samples:
        raise ValueError(f"No samples found in {psam}.")
    selected, sample_idx = _pgen_sample_selection(samples, all_psam_samples)
    dosage_specs, dosage_tuples = _pgen_dosage_specs(dosages)

    contigs, ranges, n_variants = _pvar_contig_ranges(pvar)
    if not contigs:
        raise ValueError(f"No variants found in {pvar}.")
    region_ranges = _normalize_svar2_regions(
        regions, contigs, merge_overlapping=merge_overlapping
    )
    if region_ranges:
        covering = _pvar_covering_ranges(pvar, contigs, ranges, region_ranges, "pos")
        contigs = [c for c in contigs if c in covering]
        ranges = [covering[c] for c in contigs]
        if not contigs:
            raise ValueError(f"No variants found in requested regions for {source}.")
    auto_chunk = _auto_chunk_size(
        len(selected), 2 * 2, n_format_fields=len(dosage_specs)
    )
    dosage_paths = _pgen_dosage_paths(
        source, all_psam_samples, n_variants, dosage_specs
    )
    max_mem_bytes = _max_mem_bytes(max_mem)

    def run(
        out: Path,
        *,
        ploidy: int,
        tile_size: int,
        block_size: int,
        progress: bool = False,
        log_level: str | int = "info",
        append: bool = False,
        ilen_prefix: bool = False,
    ) -> int:
        assert ploidy == 2, "PGEN is diploid"
        from ._logging import write_reporting

        with write_reporting(progress, log_level) as (rx, level):
            return _core.run_svar3_pgen_conversion(
                pgen_path=str(source),
                pvar_path=str(pvar),
                reference_path=None if reference is None else str(reference),
                output_dir=str(out),
                regions=RegionSpec(
                    chroms=contigs,
                    samples=selected,
                    region_ranges=region_ranges,
                    regions_overlap="pos",
                ),
                plan=PlanSettings(
                    chunk_size=auto_chunk,
                    max_threads=threads,
                    long_allele_capacity=_LONG_ALLELE_CAPACITY,
                    max_mem_bytes=max_mem_bytes,
                ),
                contig_ranges=ranges,
                dosage_fields=dosage_tuples,
                dosage_paths=dosage_paths,
                n_file_samples=len(all_psam_samples),
                sample_idx=sample_idx,
                tile_size=tile_size,
                block_size=block_size,
                check_ref=check_ref,
                skip_out_of_scope=skip_out_of_scope,
                log_level=level,
                receiver=rx,
                append=append,
                ilen_prefix=bool(ilen_prefix),
                tuning=tuning,
                chunk_size_request=chunk_size,
                max_tile_records=(
                    _max_tile_records(pvar, contigs, tile_size)
                    if dosage_specs
                    else None
                ),
            )

    return _Job(selected, list(dosage_tuples), contigs, lambda: 2, run)
