"""Public exception types."""

from __future__ import annotations


class MissingnessUnknownError(ValueError):
    """The store did not record missing genotypes, so no-calls cannot be listed.

    Raised by `SparseVar3.decode(missing=True)` and call-rate queries on a
    store whose `missingness` is `"unknown"` (e.g. converted from a source that
    does not distinguish no-calls from reference).
    """
