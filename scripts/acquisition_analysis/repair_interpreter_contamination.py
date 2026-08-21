from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path


TABLES = (
    "model_acquisition_runs.csv",
    "model_metric_summary.csv",
    "model_selection_events.csv",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header")
        return reader.fieldnames, list(reader)


def _write(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", delete=False, dir=path.parent, suffix=".tmp"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def repair(root: Path, wrong_log: Path, next_log: Path) -> dict[str, object]:
    root = root.resolve()
    wrong_log = wrong_log.resolve()
    next_log = next_log.resolve()
    if root.name != ".model_comparison_staging" or wrong_log.parent != root or next_log.parent != root:
        raise ValueError("repair paths must belong to .model_comparison_staging")
    start = wrong_log.stat().st_ctime
    stop = next_log.stat().st_ctime
    if stop <= start:
        raise ValueError("the clean-interpreter log must have been created after the wrong log")
    checkpoint_dir = root / "checkpoints"
    contaminated = {
        path.stem
        for path in checkpoint_dir.glob("*.json")
        if start <= path.stat().st_mtime < stop
    }
    if len(contaminated) != 27:
        raise ValueError(f"expected 27 contaminated checkpoint IDs, found {len(contaminated)}")
    if any(re.fullmatch(r"[0-9a-f]{64}", value) is None for value in contaminated):
        raise ValueError("contaminated trajectory IDs are not SHA-256 identifiers")

    before_hashes = {name: _sha256(root / name) for name in TABLES}
    counts: dict[str, dict[str, int]] = {}
    for name in TABLES:
        path = root / name
        fields, rows = _read(path)
        retained = [row for row in rows if row.get("trajectory_id") not in contaminated]
        _write(path, fields, retained)
        counts[name] = {"before": len(rows), "removed": len(rows) - len(retained)}
    for trajectory_id in contaminated:
        checkpoint = checkpoint_dir / f"{trajectory_id}.json"
        checkpoint.unlink()

    audit = {
        "repair": "wrong_python_interpreter_contamination",
        "wrong_log": wrong_log.name,
        "next_log": next_log.name,
        "window_start": datetime.fromtimestamp(start).astimezone().isoformat(),
        "window_stop": datetime.fromtimestamp(stop).astimezone().isoformat(),
        "trajectory_count": len(contaminated),
        "trajectory_ids": sorted(contaminated),
        "table_counts": counts,
        "before_sha256": before_hashes,
        "after_sha256": {name: _sha256(root / name) for name in TABLES},
    }
    audit_path = root / "interpreter_contamination_repair_audit.json"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=root, suffix=".tmp") as handle:
        json.dump(audit, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, audit_path)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wrong-log", type=Path, required=True)
    parser.add_argument("--next-log", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(repair(args.root, args.wrong_log, args.next_log), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
