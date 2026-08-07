from __future__ import annotations

import argparse
import csv
import json
import shutil
import sqlite3
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .catalog import DEFAULT_TARGET, WAX_ROOT, Bundle, build_bundles, excluded_sources
from .file_transfer import copy_entry
from .inventory import entries_from_inventory, inventory_stats, open_inventory, scan
from .reporting import (
    MetricStats,
    build_metrics_summary,
    consume_summary_file,
    write_csv,
    write_import_summary,
    write_local_gitignore,
    write_readme,
    write_source_roots,
)


SOURCE_MAP_FIELDS = [
    "bundle",
    "source",
    "target_pattern",
    "mode",
    "model",
    "scenario",
    "kind",
    "status",
    "file_count",
    "bytes",
]

MANIFEST_FIELDS = [
    "source_path",
    "target_path",
    "target_relative",
    "bundle",
    "mode",
    "model",
    "scenario",
    "size",
    "mtime_ns",
    "sha256",
    "status",
    "error",
]


def _prepare_output_directories(target: Path) -> tuple[Path, Path]:
    target.mkdir(parents=True, exist_ok=True)
    manifest_dir = target / "manifest"
    summary_dir = target / "summary"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (target / "results").mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    write_readme(target / "README.md")
    write_local_gitignore(target / ".gitignore")
    write_source_roots(manifest_dir / "source_roots.yaml")
    return manifest_dir, summary_dir


def _initial_coverage(inventory: sqlite3.Connection) -> dict[tuple[str, str, str], dict[str, int | str]]:
    coverage: dict[tuple[str, str, str], dict[str, int | str]] = {}
    query = (
        "SELECT mode,model,scenario,COUNT(*),COALESCE(SUM(size),0) "
        "FROM entries GROUP BY mode,model,scenario"
    )
    for mode, model, scenario, count, bytes_sum in inventory.execute(query):
        coverage[(mode, model, scenario)] = {
            "mode": mode,
            "model": model,
            "scenario": scenario,
            "expected_files": int(count),
            "expected_bytes": int(bytes_sum),
            "copied_or_verified_files": 0,
            "errors": 0,
        }
    return coverage


def execute_copy(
    target: Path,
    bundles: list[Bundle],
    inventory: sqlite3.Connection,
    bundle_rows: list[dict[str, Any]],
    workers: int,
) -> int:
    del bundles  # Bundle definitions are represented in bundle_rows after scanning.
    manifest_dir, summary_dir = _prepare_output_directories(target)
    write_csv(manifest_dir / "source_to_target_map.csv", SOURCE_MAP_FIELDS, bundle_rows)
    write_csv(
        manifest_dir / "excluded_results.csv",
        ["source", "reason"],
        ({"source": str(path), "reason": reason} for path, reason in excluded_sources()),
    )

    metric_path = summary_dir / "metrics_long.csv"
    prediction_path = summary_dir / "predictions_index.csv"
    failure_path = summary_dir / "metric_parse_failures.csv"
    stats: MetricStats = {}
    coverage = _initial_coverage(inventory)
    expected_files, expected_bytes = inventory_stats(inventory)

    copied_count = 0
    skipped_count = 0
    error_count = 0
    copied_bytes = 0
    started = time.time()
    with (
        (manifest_dir / "file_manifest.csv").open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as manifest_handle,
        (manifest_dir / "checksums.sha256").open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as checksum_handle,
        metric_path.open("w", encoding="utf-8-sig", newline="") as metric_handle,
        prediction_path.open("w", encoding="utf-8-sig", newline="") as prediction_handle,
        failure_path.open("w", encoding="utf-8-sig", newline="") as failure_handle,
    ):
        manifest_writer = csv.DictWriter(
            manifest_handle,
            fieldnames=MANIFEST_FIELDS,
            extrasaction="ignore",
        )
        manifest_writer.writeheader()
        metric_writer = csv.DictWriter(
            metric_handle,
            fieldnames=[
                "mode",
                "model",
                "scenario",
                "metric_file",
                "metric_key",
                "record_index",
                "value",
                "path",
            ],
        )
        metric_writer.writeheader()
        prediction_writer = csv.DictWriter(
            prediction_handle,
            fieldnames=["mode", "model", "scenario", "path", "size", "sha256"],
        )
        prediction_writer.writeheader()
        failure_writer = csv.DictWriter(failure_handle, fieldnames=["path", "error"])
        failure_writer.writeheader()

        entry_iterator = entries_from_inventory(inventory, target)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            while True:
                batch = []
                try:
                    for _ in range(1000):
                        batch.append(next(entry_iterator))
                except StopIteration:
                    pass
                if not batch:
                    break
                for result in executor.map(copy_entry, batch):
                    manifest_writer.writerow(result)
                    coverage_key = (result["mode"], result["model"], result["scenario"])
                    if result["status"] in {"copied", "skipped_same_hash"}:
                        checksum_handle.write(
                            f"{result['sha256']}  {result['target_relative']}\n"
                        )
                        coverage[coverage_key]["copied_or_verified_files"] += 1
                        consume_summary_file(
                            result,
                            metric_writer,
                            prediction_writer,
                            failure_writer,
                            stats,
                        )
                        if result["status"] == "copied":
                            copied_count += 1
                            copied_bytes += int(result["size"])
                        else:
                            skipped_count += 1
                    else:
                        error_count += 1
                        coverage[coverage_key]["errors"] += 1
                        print(
                            f"COPY_ERROR {result['source_path']} -> {result['target_path']} "
                            f"| {result['error']}",
                            flush=True,
                        )
                processed = copied_count + skipped_count + error_count
                if processed % 2000 < 1000:
                    print(
                        f"COPY_PROGRESS processed={processed}/{expected_files} "
                        f"copied={copied_count} skipped={skipped_count} errors={error_count}",
                        flush=True,
                    )

    write_csv(
        manifest_dir / "coverage_matrix.csv",
        [
            "mode",
            "model",
            "scenario",
            "expected_files",
            "expected_bytes",
            "copied_or_verified_files",
            "errors",
        ],
        sorted(coverage.values(), key=lambda row: (row["mode"], row["model"], row["scenario"])),
    )
    shutil.copy2(manifest_dir / "coverage_matrix.csv", summary_dir / "coverage_matrix.csv")
    missing_rows = [row for row in bundle_rows if row["status"] != "present"]
    write_csv(summary_dir / "missing_results.csv", SOURCE_MAP_FIELDS, missing_rows)

    summary_rows = build_metrics_summary(stats)
    write_csv(
        summary_dir / "metrics_summary.csv",
        [
            "mode",
            "model",
            "scenario",
            "metric_file",
            "metric_key",
            "count",
            "mean",
            "stdev",
            "min",
            "max",
        ],
        summary_rows,
    )

    report = {
        "operation": "copy",
        "source_files": expected_files,
        "source_bytes": expected_bytes,
        "copied_files": copied_count,
        "copied_bytes": copied_bytes,
        "skipped_same_hash": skipped_count,
        "errors": error_count,
        "duration_seconds": round(time.time() - started, 3),
        "workers": workers,
        "excluded_tabpfn_v2": True,
        "metric_rows": sum(int(row["count"]) for row in summary_rows),
        "metric_groups": len(summary_rows),
    }
    (manifest_dir / "import_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_import_summary(
        summary_dir / "import_summary.md",
        expected_files=expected_files,
        copied_count=copied_count,
        skipped_count=skipped_count,
        error_count=error_count,
        expected_bytes=expected_bytes,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 1 if error_count else 0


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Copy Pure/Hybrid OOD results into WAX/OOD.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--inventory",
        type=Path,
        help="Reuse a completed inventory.sqlite file to resume without rescanning sources.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_argument_parser().parse_args(argv)


def _run_from_inventory(args: argparse.Namespace, target: Path, bundles: list[Bundle]) -> int:
    inventory_path = args.inventory.resolve()
    if not inventory_path.is_file():
        print(f"Inventory database not found: {inventory_path}", file=sys.stderr)
        return 2
    inventory = sqlite3.connect(f"file:{inventory_path.as_posix()}?mode=ro", uri=True)
    try:
        file_count, total_bytes = inventory_stats(inventory)
        report = {
            "operation": "dry-run" if args.dry_run else "resume-execute",
            "target": str(target),
            "inventory": str(inventory_path),
            "file_count": file_count,
            "total_bytes": total_bytes,
            "total_gib": round(total_bytes / (1024**3), 3),
            "excluded_tabpfn_v2": True,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if args.dry_run:
            return 0
        mapping_path = target / "manifest" / "source_to_target_map.csv"
        if not mapping_path.is_file():
            print(f"Resume mapping file not found: {mapping_path}", file=sys.stderr)
            return 2
        with mapping_path.open("r", encoding="utf-8-sig", newline="") as handle:
            bundle_rows = list(csv.DictReader(handle))
        return execute_copy(target, bundles, inventory, bundle_rows, args.workers)
    finally:
        inventory.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = args.target.resolve()
    wax_root = WAX_ROOT.resolve()
    if target != wax_root and wax_root not in target.parents:
        print(f"Refusing target outside WAX: {target}", file=sys.stderr)
        return 2
    if not 1 <= args.workers <= 16:
        print("--workers must be between 1 and 16", file=sys.stderr)
        return 2

    bundles = build_bundles()
    if args.inventory is not None:
        return _run_from_inventory(args, target, bundles)

    with tempfile.TemporaryDirectory(prefix=".ood_import_scan_", dir=WAX_ROOT) as temp_dir:
        inventory = open_inventory(Path(temp_dir) / "inventory.sqlite")
        try:
            bundle_rows, errors = scan(target, bundles, inventory)
            file_count, total_bytes = inventory_stats(inventory)
            report = {
                "operation": "dry-run" if args.dry_run else "execute",
                "target": str(target),
                "bundle_count": len(bundles),
                "present_bundles": sum(row["status"] == "present" for row in bundle_rows),
                "missing_or_empty_bundles": sum(
                    row["status"] != "present" for row in bundle_rows
                ),
                "file_count": file_count,
                "total_bytes": total_bytes,
                "total_gib": round(total_bytes / (1024**3), 3),
                "scan_errors": errors,
                "excluded_tabpfn_v2": True,
            }
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
            if errors:
                return 1
            if args.dry_run:
                return 0
            return execute_copy(target, bundles, inventory, bundle_rows, args.workers)
        finally:
            inventory.close()
