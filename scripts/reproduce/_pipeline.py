from __future__ import annotations

import csv
import json
import math
import runpy
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
from joblib import delayed
from PIL import Image

from scripts._shared.contracts import InputBundle
from scripts._shared.io import atomic_json, sha256
from scripts._shared.parallel import DEFAULT_JOBS, run_parallel, validate_jobs


def compare_csv(
    actual: Path, expected: Path, *, atol: float = 1e-10, contract: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Compare declared numeric cells by tolerance; all identities are exact strings."""

    def records(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return [row for row in csv.reader(stream) if row]

    left, right = (records(actual), records(expected))
    if not right or len(left) != len(right) or any((len(a) != len(b) for a, b in zip(left, right))):
        raise ValueError(f"CSV shape mismatch: {actual}")
    contract = contract or {"header_rows": 1, "numeric_columns": []}
    header_rows = int(contract.get("header_rows", 1))
    numeric = set(contract.get("numeric_columns", []))
    if header_rows < 1 or numeric.difference(range(len(right[0]))):
        raise ValueError(f"Invalid CSV schema: {actual}")
    for row_index, (a, b) in enumerate(zip(left, right)):
        for column, (observed, reference) in enumerate(zip(a, b)):
            if (
                row_index >= header_rows
                and column in numeric
                and (reference not in ("", "nan", "NaN"))
            ):
                try:
                    x, y = (float(observed), float(reference))
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid numeric cell: {actual}:{row_index + 1}:{column + 1}"
                    ) from exc
                equal = (
                    math.isfinite(x)
                    and math.isfinite(y)
                    and math.isclose(x, y, rel_tol=1e-10, abs_tol=atol)
                )
            else:
                equal = observed == reference
            if not equal:
                raise ValueError(
                    f"CSV value mismatch: {actual}:{row_index + 1}:{column + 1}: {observed!r} != {reference!r}"
                )
    return {
        "file": actual.name,
        "rows": len(left) - header_rows,
        "columns": len(left[0]),
        "sha256": sha256(actual),
        "status": "pass",
    }


def validate_png(path: Path, dpi: int) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty PNG: {path}")
    with Image.open(path) as picture:
        if picture.format != "PNG":
            raise ValueError(f"Not a PNG: {path}")
        resolution = picture.info.get("dpi", (0, 0))
        if any(abs(value - dpi) > 0.05 for value in resolution):
            raise ValueError(f"Incorrect PNG resolution: {path}: {resolution}")
        picture.verify()
    return {
        "path": path.name,
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size,
        "dpi": dpi,
    }


def _render_figure_png(figure: str, directory: Path, dpi: int) -> dict[str, Any]:
    with mpl.rc_context():
        namespace = runpy.run_path(str(directory / "plot.py"))
        if not callable(namespace.get("render")):
            raise TypeError(f"Missing render() function: {figure}")
        target = directory / f"{figure}.png"
        temporary = directory / f".{figure}.pending.png"
        namespace["render"](output=temporary, dpi=dpi)
        png_info = validate_png(temporary, dpi)
        temporary.replace(target)
    return png_info


def reproduce(
    *,
    bundle: InputBundle,
    figures: Sequence[str],
    output: Path,
    renderers: Mapping[str, Path],
    configurations: Mapping[str, Path],
    derive: Callable[[str, Path], Mapping[str, str]],
    table_specs: Mapping[str, Mapping[str, Any]],
    dpi: int = 600,
    jobs: int = DEFAULT_JOBS,
) -> dict[str, Any]:
    jobs = validate_jobs(jobs)
    if dpi != 600:
        raise ValueError("Publication reproduction requires 600 dpi")
    if len(set(figures)) != len(figures) or not figures:
        raise ValueError("Select a nonempty list of unique figure identifiers")
    output = output.resolve()
    if output == bundle.root or output.is_relative_to(bundle.root):
        raise ValueError("Outputs cannot overwrite the input release")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Reproduction requires a new empty staging directory")
    report_path = output / "validation_report.json"
    previous: dict[str, Any] = {}
    if report_path.is_file():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
    results = {
        row["figure"]: row
        for row in previous.get("figures", [])
        if row.get("input_manifest_sha256") == bundle.manifest_sha256
    }
    status = {"schema_version": 1, "status": "running", "figures": list(results.values())}
    atomic_json(report_path, status)
    atomic_json(
        output / "manifest.json",
        {"schema_version": 1, "status": "running", "requested_figures": list(figures)},
    )
    try:
        for figure in figures:
            if figure not in renderers or figure not in configurations:
                raise ValueError(f"No registered renderer/configuration: {figure}")
            directory = output / figure
            directory.mkdir(parents=True, exist_ok=True)
            references = sorted((bundle.root / "reference" / figure / "source_data").rglob("*"))
            if not references:
                raise ValueError(f"No source inputs for {figure}")
            for path in references:
                if path.is_file():
                    relative = path.relative_to(bundle.root).as_posix()
                    source = bundle.path(relative)
                    local = path.relative_to(bundle.root / "reference" / figure)
                    target = directory / local
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
            shutil.copy2(configurations[figure], directory / f"{figure}.yaml")
            shutil.copy2(renderers[figure], directory / "plot.py")
        derived_entries: list[tuple[str, Path, dict[str, Any], list[dict[str, Any]]]] = []
        for figure in figures:
            print(f"Deriving {figure}", flush=True)
            directory = output / figure
            state = {
                "figure": figure,
                "status": "running",
                "input_manifest_sha256": bundle.manifest_sha256,
            }
            atomic_json(directory / "reproduction.json", state)
            specs = table_specs[figure]
            expected_csv = {p.name for p in (directory / "source_data").glob("*.csv")}
            if expected_csv != set(specs):
                raise ValueError(
                    f"Incomplete table registry for {figure}: {expected_csv.symmetric_difference(specs)}"
                )
            for name, spec in specs.items():
                if spec["mode"] == "derived":
                    (directory / "source_data" / name).unlink()
                elif spec["mode"] != "frozen":
                    raise ValueError(f"Unknown source-data mode: {figure}/{name}")
            origins = dict(derive(figure, directory))
            actual_csv = {p.name for p in (directory / "source_data").glob("*.csv")}
            if actual_csv != expected_csv:
                raise ValueError(
                    f"Missing or unexpected derived tables for {figure}: {actual_csv.symmetric_difference(expected_csv)}"
                )
            tables = []
            for path in sorted((directory / "source_data").glob("*.csv")):
                reference = bundle.path(f"reference/{figure}/source_data/{path.name}")
                check = compare_csv(path, reference, contract=specs[path.name])
                check["mode"] = specs[path.name]["mode"]
                if check["mode"] == "derived" and path.name not in origins:
                    raise ValueError(f"Unregistered derivation: {figure}/{path.name}")
                check["origin"] = origins.get(path.name, "frozen_input_record")
                tables.append(check)
            derived_entries.append((figure, directory, state, tables))

        print(f"Rendering {len(derived_entries)} figure(s) (600 dpi, {jobs} worker(s))", flush=True)
        run_parallel(
            [
                delayed(_render_figure_png)(figure, directory, dpi)
                for figure, directory, _, _ in derived_entries
            ],
            jobs=jobs,
        )

        for figure, directory, state, tables in derived_entries:
            target = directory / f"{figure}.png"
            forbidden = [
                p.name
                for p in directory.rglob("*")
                if p.suffix.lower() in {".pdf", ".svg", ".tif", ".tiff", ".eps"}
            ]
            if forbidden:
                raise ValueError(f"Forbidden generated figure exports in {figure}: {forbidden}")
            state.update(
                status="pass",
                tables=tables,
                png=validate_png(target, dpi),
                renderer_sha256=sha256(renderers[figure]),
                config_sha256=sha256(configurations[figure]),
            )
            atomic_json(
                directory / "source_manifest.json",
                {
                    "schema_version": 1,
                    "figure": figure,
                    "files": [
                        {"path": p.relative_to(directory).as_posix(), "sha256": sha256(p)}
                        for p in sorted((directory / "source_data").rglob("*"))
                        if p.is_file()
                    ],
                    "derivation": tables,
                },
            )
            atomic_json(directory / "reproduction.json", state)
            results[figure] = state
            status["figures"] = list(results.values())
            atomic_json(report_path, status)
    except Exception as error:
        status.update(status="fail", error=f"{type(error).__name__}: {error}")
        if "state" in locals():
            state.update(status="fail", error=status["error"])
            atomic_json(directory / "reproduction.json", state)
            results[figure] = state
            status["figures"] = list(results.values())
        atomic_json(report_path, status)
        atomic_json(
            output / "manifest.json",
            {"schema_version": 1, "status": "fail", "error": status["error"]},
        )
        raise
    status.update(status="pass", requested_figures=list(figures), figures=list(results.values()))
    atomic_json(report_path, status)
    atomic_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "status": "pass",
            "input_manifest_sha256": bundle.manifest_sha256,
            "inputs_read": bundle.reads,
            "figures": {
                name: row["png"] for name, row in results.items() if row["status"] == "pass"
            },
        },
    )
    return status
