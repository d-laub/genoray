"""PGEN dosage runs use one reader; an `overshard` that would be ignored is refused."""

from __future__ import annotations

from pathlib import Path

import pytest

import genoray
from genoray import Tuning

from test_pgen_native_parity import MANIFESTS, OUT, _call_kwargs


def _dosage_case(kind: str) -> tuple[Path, dict]:
    for m in MANIFESTS:
        name, k, variant = m.name.removesuffix(".manifest.json").split(".")
        if k != kind:
            continue
        kw = _call_kwargs(name, variant, kind)
        if kw["dosages"]:
            return OUT / f"{name}.pgen", kw
    pytest.skip(f"no {kind} dosage fixture")


@pytest.mark.parametrize("kind", ["svar2", "svar3"])
def test_overshard_without_reader_workers_is_refused_with_dosage(
    kind: str, tmp_path: Path
) -> None:
    src, kw = _dosage_case(kind)
    reference = kw.pop("reference")
    reference = str(OUT / reference) if reference is not None else None
    cls = genoray.SparseVar2 if kind == "svar2" else genoray.SparseVar3
    kw["tuning"] = Tuning(overshard=8)
    with pytest.raises(ValueError, match=r"overshard.*reader_workers"):
        cls.from_pgen(tmp_path / "a", src, reference, **kw)
    # With an explicit reader_workers the request is honoured (sharded run).
    kw["tuning"] = Tuning(overshard=8, reader_workers=2)
    cls.from_pgen(tmp_path / "b", src, reference, **kw)
