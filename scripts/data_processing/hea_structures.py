from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

import pandas as pd


DEFAULT_CHUNKSIZE = 10_000
STRUCTURE_COLUMNS = ("structure_as_dict", "structure_ini_as_dict")


def _load_structure_type():
    try:
        from pymatgen.core import Structure
    except (ImportError, ValueError) as exc:
        raise RuntimeError(
            "pymatgen could not be loaded in the active environment; "
            "verify that its compiled extensions are compatible with NumPy"
        ) from exc
    return Structure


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


def structure_from_cell(value: Any):
    if _is_missing(value):
        raise ValueError("structure cell is empty")
    try:
        payload = value if isinstance(value, dict) else ast.literal_eval(str(value))
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"invalid serialized structure dictionary: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"expected a structure dictionary, got {type(payload).__name__}")
    try:
        return _load_structure_type().from_dict(payload)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"invalid Pymatgen structure dictionary: {exc}") from exc


def render_structure(structure: Any, *, add_zero_velocities: bool = False) -> str:
    if add_zero_velocities and "velocities" not in structure.site_properties:
        structure.add_site_property(
            "velocities",
            [[0.0, 0.0, 0.0] for _ in structure],
        )
    return str(structure)


def output_filename(fid: str) -> str:
    filename = quote(str(fid).strip(), safe="-_.")
    if not filename or filename in {".", ".."}:
        raise ValueError(f"invalid fid for output filename: {fid!r}")
    return f"{filename}.txt"


def convert_csv(
    csv_path: Path,
    output_dir: Path,
    *,
    fids: Iterable[str] | None = None,
    structure_column: str = "structure_as_dict",
    chunksize: int = DEFAULT_CHUNKSIZE,
    add_zero_velocities: bool = False,
    overwrite: bool = False,
    strict: bool = False,
) -> dict[str, int]:
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    if not csv_path.is_file():
        raise FileNotFoundError(f"input CSV does not exist: {csv_path}")
    if structure_column not in STRUCTURE_COLUMNS:
        raise ValueError(
            f"unsupported structure column {structure_column!r}; "
            f"choose one of {', '.join(STRUCTURE_COLUMNS)}"
        )
    if chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")

    requested = None if fids is None else {str(fid) for fid in fids}
    found: set[str] = set()
    stats = {
        "rows_read": 0,
        "converted": 0,
        "skipped_missing_structure": 0,
        "skipped_existing": 0,
        "errors": 0,
        "missing_fids": 0,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    for chunk in pd.read_csv(
        csv_path,
        usecols=["fid", structure_column],
        chunksize=chunksize,
        dtype={"fid": "string"},
    ):
        stats["rows_read"] += len(chunk)
        for row_number, row in chunk.iterrows():
            fid_value = row.get("fid")
            if pd.isna(fid_value):
                stats["errors"] += 1
                message = f"row {row_number}: fid is empty"
                if strict:
                    raise ValueError(message)
                print(f"warning: {message}", file=sys.stderr)
                continue
            fid = str(fid_value)
            if requested is not None and fid not in requested:
                continue
            found.add(fid)
            value = row.get(structure_column)
            if _is_missing(value):
                stats["skipped_missing_structure"] += 1
                message = f"fid {fid!r}: {structure_column} is empty"
                if strict:
                    raise ValueError(message)
                if requested is not None:
                    print(f"warning: {message}", file=sys.stderr)
                continue

            try:
                structure_text = render_structure(
                    structure_from_cell(value),
                    add_zero_velocities=add_zero_velocities,
                )
                destination = output_dir / output_filename(fid)
                if destination.exists() and not overwrite:
                    stats["skipped_existing"] += 1
                    continue
                destination.write_text(structure_text, encoding="utf-8")
                stats["converted"] += 1
            except (OSError, ValueError, SyntaxError, TypeError, RuntimeError) as exc:
                stats["errors"] += 1
                message = f"fid {fid!r}: {exc}"
                if strict:
                    raise RuntimeError(message) from exc
                print(f"warning: {message}", file=sys.stderr)

        if requested is not None and found >= requested:
            break

    if requested is not None:
        stats["missing_fids"] = len(requested - found)
    return stats


def build_argument_parser(
    *,
    default_input: Path,
    default_output_root: Path,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert serialized HEA structures to Pymatgen text files.",
        epilog=(
            "examples:\n"
            "  Export one relaxed structure:\n"
            "    python scripts/data_processing/convert_hea_structures.py "
            "--fid nia7669522 --output-dir .\n\n"
            "  Export all initial structures:\n"
            "    python scripts/data_processing/convert_hea_structures.py "
            "--structure-column structure_ini_as_dict\n\n"
            "Zero velocities are schema placeholders only; the source CSV does not "
            "contain physical velocity data."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help=f"HEA CSV path (default: {default_input})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "directory for <fid>.txt files "
            f"(default: {default_output_root}/relaxed or {default_output_root}/initial)"
        ),
    )
    parser.add_argument(
        "--fid",
        action="append",
        dest="fids",
        metavar="FID",
        help="export only this fid; repeat the option for multiple fids",
    )
    parser.add_argument(
        "--structure-column",
        choices=STRUCTURE_COLUMNS,
        default="structure_as_dict",
        help="serialized structure column to convert (default: structure_as_dict)",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=DEFAULT_CHUNKSIZE,
        help=f"CSV rows per read chunk (default: {DEFAULT_CHUNKSIZE})",
    )
    parser.add_argument(
        "--add-zero-velocities",
        action="store_true",
        help="add [0.0, 0.0, 0.0] velocities to each site before rendering",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite existing text files (otherwise leave them unchanged)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="stop at the first missing or invalid record instead of warning",
    )
    return parser


def run_cli(
    argv: list[str] | None,
    *,
    default_input: Path,
    default_output_root: Path,
) -> int:
    args = build_argument_parser(
        default_input=default_input,
        default_output_root=default_output_root,
    ).parse_args(argv)
    structure_kind = "relaxed" if args.structure_column == "structure_as_dict" else "initial"
    output_dir = args.output_dir or default_output_root / structure_kind
    try:
        stats = convert_csv(
            args.input,
            output_dir,
            fids=args.fids,
            structure_column=args.structure_column,
            chunksize=args.chunksize,
            add_zero_velocities=args.add_zero_velocities,
            overwrite=args.overwrite,
            strict=args.strict,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {"output_dir": str(output_dir.resolve()), **stats},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    requested_structure_missing = bool(args.fids) and bool(
        stats["skipped_missing_structure"]
    )
    return 1 if stats["errors"] or stats["missing_fids"] or requested_structure_missing else 0
