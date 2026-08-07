"""Replace a serialized HEA structure column with Pymatgen text.

The source CSV stores Python-literal representations of
``Structure.as_dict()``. This script converts each non-empty cell to
``str(Structure)`` while preserving all other CSV field values as strings.
By default it rewrites the source CSV atomically and keeps a ``.bak`` copy.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, TextIO

import pandas as pd

try:
    from pymatgen.core import Structure
except ImportError as exc:  # pragma: no cover - exercised only without optional tooling
    raise ImportError(
        "pymatgen is required for HEA structure conversion; "
        "install it with `pip install -e \".[hea-tools]\"`"
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "datasets" / "HEA_data" / "hea.2023-04-06.csv"
STRUCTURE_COLUMNS = ("structure_as_dict", "structure_ini_as_dict")
UTF8_BOM = b"\xef\xbb\xbf"


def _set_csv_field_size_limit() -> None:
    """Raise the CSV parser limit for serialized supercell dictionaries."""

    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip() or value.strip().lower() in {"nan", "none", "null"}
    if isinstance(value, dict):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def is_rendered_structure(value: str) -> bool:
    """Return whether a cell already contains Pymatgen's text table."""

    text = value.lstrip()
    return (
        text.startswith("Full Formula (")
        and "\nReduced Formula:" in text
        and "\nSites (" in text
    )


def structure_from_cell(value: Any) -> Structure:
    """Deserialize one ``structure_*_as_dict`` cell into a Structure."""

    if _is_missing(value):
        raise ValueError("structure cell is empty")
    try:
        payload = value if isinstance(value, dict) else ast.literal_eval(str(value))
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"invalid serialized structure dictionary: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"expected a structure dictionary, got {type(payload).__name__}")
    try:
        return Structure.from_dict(payload)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"invalid Pymatgen structure dictionary: {exc}") from exc


def render_structure(structure: Structure, *, add_zero_velocities: bool = False) -> str:
    """Render a structure in Pymatgen's standard human-readable format."""

    if add_zero_velocities and "velocities" not in structure.site_properties:
        structure.add_site_property(
            "velocities",
            [[0.0, 0.0, 0.0] for _ in structure],
        )
    return str(structure)


def _source_encoding(path: Path) -> str:
    with path.open("rb") as stream:
        return "utf-8-sig" if stream.read(len(UTF8_BOM)) == UTF8_BOM else "utf-8"


def _open_csv(path: Path, mode: str, *, encoding: str) -> TextIO:
    return path.open(mode, encoding=encoding, newline="")


def rewrite_structure_column(
    source: Path,
    destination: Path,
    *,
    column: str = "structure_as_dict",
    add_zero_velocities: bool = False,
) -> dict[str, int]:
    """Write a converted CSV to ``destination`` without modifying ``source``."""

    source = Path(source)
    destination = Path(destination)
    if not source.is_file():
        raise FileNotFoundError(f"input CSV does not exist: {source}")
    if source.resolve() == destination.resolve():
        raise ValueError("source and destination must differ; use rewrite_csv_in_place")
    if column not in STRUCTURE_COLUMNS:
        raise ValueError(
            f"unsupported structure column {column!r}; "
            f"choose one of {', '.join(STRUCTURE_COLUMNS)}"
        )

    _set_csv_field_size_limit()
    encoding = _source_encoding(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "rows_read": 0,
        "converted": 0,
        "already_converted": 0,
        "missing_structure": 0,
    }

    with _open_csv(source, "r", encoding=encoding) as source_stream, _open_csv(
        destination,
        "w",
        encoding=encoding,
    ) as destination_stream:
        reader = csv.reader(source_stream)
        writer = csv.writer(destination_stream, lineterminator="\n")
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"input CSV is empty: {source}") from exc
        if column not in header:
            raise ValueError(f"column {column!r} is not present in {source}")

        structure_index = header.index(column)
        fid_index = header.index("fid") if "fid" in header else None
        writer.writerow(header)
        for csv_row_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"CSV row {csv_row_number} has {len(row)} fields; expected {len(header)}"
                )
            stats["rows_read"] += 1
            value = row[structure_index]
            if _is_missing(value):
                stats["missing_structure"] += 1
            elif is_rendered_structure(value):
                stats["already_converted"] += 1
            else:
                fid = row[fid_index] if fid_index is not None else f"row {csv_row_number}"
                try:
                    row[structure_index] = render_structure(
                        structure_from_cell(value),
                        add_zero_velocities=add_zero_velocities,
                    )
                except (SyntaxError, TypeError, ValueError) as exc:
                    raise ValueError(f"fid {fid!r}: {exc}") from exc
                stats["converted"] += 1
            writer.writerow(row)

    return stats


def validate_converted_csv(
    path: Path,
    *,
    column: str,
    expected_rows: int,
    expected_nonempty: int,
) -> None:
    """Read back a converted CSV before it is allowed to replace the source."""

    _set_csv_field_size_limit()
    encoding = _source_encoding(path)
    row_count = 0
    nonempty_count = 0
    with _open_csv(path, "r", encoding=encoding) as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or column not in reader.fieldnames:
            raise ValueError(f"converted CSV is missing column {column!r}")
        for csv_row_number, row in enumerate(reader, start=2):
            row_count += 1
            value = row.get(column, "")
            if _is_missing(value):
                continue
            nonempty_count += 1
            if not is_rendered_structure(str(value)):
                raise ValueError(
                    f"converted CSV row {csv_row_number} is not valid Pymatgen text"
                )

    if row_count != expected_rows:
        raise ValueError(
            f"converted CSV row count changed: expected {expected_rows}, got {row_count}"
        )
    if nonempty_count != expected_nonempty:
        raise ValueError(
            "converted CSV non-empty structure count changed: "
            f"expected {expected_nonempty}, got {nonempty_count}"
        )


def rewrite_csv_in_place(
    csv_path: Path,
    *,
    column: str = "structure_as_dict",
    backup_path: Path | None = None,
    add_zero_velocities: bool = False,
) -> tuple[dict[str, int], Path]:
    """Atomically replace one CSV column and retain the original as a backup."""

    csv_path = Path(csv_path).resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"input CSV does not exist: {csv_path}")
    backup_path = (
        Path(backup_path).resolve()
        if backup_path is not None
        else csv_path.with_suffix(csv_path.suffix + ".bak")
    )
    if backup_path == csv_path:
        raise ValueError("backup path must differ from the input CSV")
    if backup_path.exists():
        raise FileExistsError(
            f"backup already exists: {backup_path}; move it before replacing the CSV again"
        )

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{csv_path.name}.",
        suffix=".tmp",
        dir=csv_path.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        stats = rewrite_structure_column(
            csv_path,
            temporary_path,
            column=column,
            add_zero_velocities=add_zero_velocities,
        )
        validate_converted_csv(
            temporary_path,
            column=column,
            expected_rows=stats["rows_read"],
            expected_nonempty=stats["converted"] + stats["already_converted"],
        )
        shutil.copy2(csv_path, backup_path)
        os.replace(temporary_path, csv_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return stats, backup_path


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replace an HEA CSV structure column with Pymatgen text.",
        epilog=(
            "By default the input file is replaced atomically and its original contents "
            "are saved as <input>.bak. Use --output to write a separate converted CSV.\n\n"
            "Zero velocities are schema placeholders only; the source CSV does not contain "
            "physical velocity data."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"HEA CSV path (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write a separate converted CSV instead of replacing --input",
    )
    parser.add_argument(
        "--backup",
        type=Path,
        help="backup path for in-place replacement (default: <input>.bak)",
    )
    parser.add_argument(
        "--column",
        choices=STRUCTURE_COLUMNS,
        default="structure_as_dict",
        help="structure column to replace (default: structure_as_dict)",
    )
    parser.add_argument(
        "--add-zero-velocities",
        action="store_true",
        help="add [0.0, 0.0, 0.0] velocities before rendering",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    if args.output is not None and args.backup is not None:
        print("error: --backup is only valid for in-place replacement", file=sys.stderr)
        return 1

    try:
        if args.output is not None:
            stats = rewrite_structure_column(
                args.input,
                args.output,
                column=args.column,
                add_zero_velocities=args.add_zero_velocities,
            )
            validate_converted_csv(
                args.output,
                column=args.column,
                expected_rows=stats["rows_read"],
                expected_nonempty=stats["converted"] + stats["already_converted"],
            )
            result: dict[str, Any] = {"output": str(args.output.resolve()), **stats}
        else:
            stats, backup_path = rewrite_csv_in_place(
                args.input,
                column=args.column,
                backup_path=args.backup,
                add_zero_velocities=args.add_zero_velocities,
            )
            result = {
                "output": str(args.input.resolve()),
                "backup": str(backup_path),
                **stats,
            }
    except (FileExistsError, FileNotFoundError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
