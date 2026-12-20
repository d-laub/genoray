from pathlib import Path

from genoray._svar3 import _max_tile_records


def _pvar(tmp_path: Path) -> Path:
    p = tmp_path / "t.pvar"
    rows = ["#CHROM\tPOS\tID\tREF\tALT"]
    rows += [f"1\t{pos}\tv{pos}\tA\tG" for pos in (1, 2, 3, 1_000_001)]
    p.write_text("\n".join(rows) + "\n")
    return p


def test_max_tile_records_counts_busiest_tile(tmp_path):
    assert _max_tile_records(_pvar(tmp_path), ["1"], 1_000_000) == 3


def test_max_tile_records_is_none_when_no_contig_matches(tmp_path):
    assert _max_tile_records(_pvar(tmp_path), ["nope"], 1_000_000) is None
