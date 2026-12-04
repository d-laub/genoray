"""genoray package — lazy public API.

Heavy modules (``_pgen``, ``_svar``, ``_vcf``, ``exprs``) are loaded on first
access via PEP 562 ``__getattr__``. This keeps ``import genoray`` (and therefore
``genoray --help``) sub-second.
"""

from __future__ import annotations

import importlib
from importlib.metadata import version
from typing import TYPE_CHECKING

__version__ = version("genoray")

__all__ = [
    "PGEN",
    "SPA_CONNECTED_GROUPS",
    "VCF",
    "ActivityScale",
    "CallFilter",
    "Criterion",
    "DosageField",
    "Filter",
    "FormatField",
    "Forward",
    "InfoField",
    "Metric",
    "MissingnessUnknownError",
    "Reference",
    "Spa",
    "SparseVar",
    "SparseVar2",
    "SparseVar3",
    "SparseVar3AppendWarning",
    "Strategy",
    "Tuning",
    "cosmic_signatures",
    "exprs",
    "fit_signatures",
]

# Public name -> (module path, attribute name | None for the module itself).
_LAZY: dict[str, tuple[str, str | None]] = {
    "PGEN": ("genoray._pgen", "PGEN"),
    "Reference": ("genoray._reference", "Reference"),
    "VCF": ("genoray._vcf", "VCF"),
    "Filter": ("genoray._vcf", "Filter"),
    "SparseVar": ("genoray._svar", "SparseVar"),
    "SparseVar2": ("genoray._svar2", "SparseVar2"),
    "SparseVar3": ("genoray._svar3", "SparseVar3"),
    "MissingnessUnknownError": ("genoray._errors", "MissingnessUnknownError"),
    "SparseVar3AppendWarning": ("genoray._errors", "SparseVar3AppendWarning"),
    "InfoField": ("genoray._svar2_fields", "InfoField"),
    "FormatField": ("genoray._svar2_fields", "FormatField"),
    "CallFilter": ("genoray._svar2_fields", "CallFilter"),
    "DosageField": ("genoray._svar2_fields", "DosageField"),
    "Tuning": ("genoray._tuning", "Tuning"),
    "exprs": ("genoray.exprs", None),
    "fit_signatures": ("genoray._signatures", "fit_signatures"),
    "cosmic_signatures": ("genoray._signatures", "cosmic_signatures"),
    "Criterion": ("genoray._signatures", "Criterion"),
    "Forward": ("genoray._signatures", "Forward"),
    "Spa": ("genoray._signatures", "Spa"),
    "Strategy": ("genoray._signatures", "Strategy"),
    "SPA_CONNECTED_GROUPS": ("genoray._signatures", "SPA_CONNECTED_GROUPS"),
    "Metric": ("genoray._signatures", "Metric"),
    "ActivityScale": ("genoray._signatures", "ActivityScale"),
}


def __getattr__(name: str):
    if name in _LAZY:
        mod_path, attr = _LAZY[name]
        mod = importlib.import_module(mod_path)
        result = mod if attr is None else getattr(mod, attr)
        globals()[name] = result
        return result
    raise AttributeError(f"module 'genoray' has no attribute {name!r}")


if TYPE_CHECKING:  # pragma: no cover
    from . import exprs as exprs
    from ._errors import MissingnessUnknownError as MissingnessUnknownError
    from ._errors import SparseVar3AppendWarning as SparseVar3AppendWarning
    from ._pgen import PGEN as PGEN
    from ._reference import Reference as Reference
    from ._signatures import SPA_CONNECTED_GROUPS as SPA_CONNECTED_GROUPS
    from ._signatures import ActivityScale as ActivityScale
    from ._signatures import Criterion as Criterion
    from ._signatures import Forward as Forward
    from ._signatures import Metric as Metric
    from ._signatures import Spa as Spa
    from ._signatures import Strategy as Strategy
    from ._signatures import cosmic_signatures as cosmic_signatures
    from ._signatures import fit_signatures as fit_signatures
    from ._svar import SparseVar as SparseVar
    from ._svar2 import SparseVar2 as SparseVar2
    from ._svar2_fields import CallFilter as CallFilter
    from ._svar2_fields import DosageField as DosageField
    from ._svar2_fields import FormatField as FormatField
    from ._svar2_fields import InfoField as InfoField
    from ._svar3 import SparseVar3 as SparseVar3
    from ._tuning import Tuning as Tuning
    from ._vcf import VCF as VCF
    from ._vcf import Filter as Filter
