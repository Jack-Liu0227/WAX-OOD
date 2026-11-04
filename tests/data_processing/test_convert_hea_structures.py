from __future__ import annotations

import csv
from pathlib import Path

import pytest

pymatgen_core = pytest.importorskip("pymatgen.core")
Lattice = pymatgen_core.Lattice
Structure = pymatgen_core.Structure
from scripts.data_processing.structure_conversion import (
    is_rendered_structure,
    render_structure,
    rewrite_csv_in_place,
    rewrite_structure_column,
    structure_from_cell,
)


def _example_structure() -> Structure:
    return Structure(Lattice.cubic(3.5), ["Fe", "Ni"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])


def _write_source_csv(path: Path) -> str:
    serialized = str(_example_structure().as_dict())
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["fid", "value", "structure_as_dict", "structure_ini_as_dict"])
        writer.writerow(["target-1", "1.2300", serialized, serialized])
        writer.writerow(["auxiliary-1", "", serialized, ""])
    return serialized


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_structure_cell_round_trip_uses_pymatgen_text_format() -> None:
    original = _example_structure()
    restored = structure_from_cell(str(original.as_dict()))
    rendered = render_structure(restored)
    assert restored == original
    assert rendered.startswith("Full Formula (Fe1 Ni1)")
    assert "Sites (2)" in rendered
    assert is_rendered_structure(rendered)


def test_rewrite_structure_column_replaces_only_the_selected_field(tmp_path: Path) -> None:
    source = tmp_path / "hea.csv"
    destination = tmp_path / "converted.csv"
    serialized = _write_source_csv(source)
    stats = rewrite_structure_column(source, destination)
    rows = _read_rows(destination)
    assert stats == {"rows_read": 2, "converted": 2, "already_converted": 0, "missing_structure": 0}
    assert rows[0]["value"] == "1.2300"
    assert rows[1]["value"] == ""
    assert rows[0]["structure_ini_as_dict"] == serialized
    assert is_rendered_structure(rows[0]["structure_as_dict"])
    assert "\nSites (2)" in rows[0]["structure_as_dict"]


def test_in_place_rewrite_keeps_an_unchanged_backup(tmp_path: Path) -> None:
    source = tmp_path / "hea.csv"
    serialized = _write_source_csv(source)
    stats, backup = rewrite_csv_in_place(source)
    assert stats["converted"] == 2
    assert backup == tmp_path / "hea.csv.bak"
    assert _read_rows(backup)[0]["structure_as_dict"] == serialized
    assert is_rendered_structure(_read_rows(source)[0]["structure_as_dict"])


def test_already_rendered_cells_are_preserved(tmp_path: Path) -> None:
    source = tmp_path / "hea.csv"
    first_output = tmp_path / "first.csv"
    second_output = tmp_path / "second.csv"
    _write_source_csv(source)
    rewrite_structure_column(source, first_output)
    stats = rewrite_structure_column(first_output, second_output)
    assert stats["converted"] == 0
    assert stats["already_converted"] == 2
    assert _read_rows(first_output) == _read_rows(second_output)
