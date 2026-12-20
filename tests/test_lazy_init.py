"""Regression: importing genoray must not pull in heavy optional deps.

Heavy deps are loaded lazily on first attribute access (PEP 562 __getattr__ in
__init__.py). Verified in a subprocess so that test-collection imports don't
pollute the result.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


def test_import_genoray_does_not_load_heavy_deps():
    code = (
        "import sys\n"
        "import genoray\n"
        "heavy = {'cyvcf2', 'numba', 'polars_bio', 'pgenlib'}\n"
        "loaded = heavy & set(sys.modules)\n"
        "assert not loaded, f'genoray import pulled in heavy modules: {loaded}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


PGEN = Path(__file__).parent / "data" / "biallelic.pgen"


@pytest.mark.parametrize(
    ("cls", "kwargs"),
    [("SparseVar2", "no_reference=True"), ("SparseVar3", "")],
)
def test_from_pgen_conversion_does_not_import_pgenlib(cls, kwargs, tmp_path):
    """`from_pgen` decodes natively, so its path must not import pgenlib/numba/seqpro."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        f"from genoray import {cls}\n"
        f"{cls}.from_pgen(Path({str(tmp_path / 'o.svar')!r}), "
        f"Path({str(PGEN)!r}), {kwargs})\n"
        "heavy = {'pgenlib', 'numba', 'seqpro'}\n"
        "loaded = heavy & set(sys.modules)\n"
        "assert not loaded, f'from_pgen pulled in {loaded}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
