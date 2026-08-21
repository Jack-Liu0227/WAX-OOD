from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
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


def _read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        return reader.fieldnames, list(reader)


def _atomic_write(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", delete=False, dir=path.parent, suffix=".tmp"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def repair(root: Path, *, task_id: str, loco_cluster: str, partition_seeds: tuple[str, ...], model_name: str) -> dict[str, object]:
    root = root.resolve()
    if root.name != ".model_comparison_staging" or not root.is_dir():
        raise ValueError("root must be the existing .model_comparison_staging directory")
    checkpoint_dir = (root / "checkpoints").resolve()
    run_path = root / TABLES[0]
    fieldnames, runs = _read_rows(run_path)
    target_manifests = {
        row["manifest_id"]
        for row in runs
        if row["task_id"] == task_id
        and row["loco_cluster"] == loco_cluster
        and row["partition_seed"] in partition_seeds
        and row["model_name"] == model_name
    }
    if len(target_manifests) != len(partition_seeds):
        raise ValueError(f"expected {len(partition_seeds)} failed manifests, found {len(target_manifests)}")
    target_ids = {
        row["trajectory_id"]
        for row in runs
        if row["manifest_id"] in target_manifests and row["model_name"] == model_name
    }
    # A failed block may have stopped before writing its later trajectories. Missing
    # trajectory IDs need no cleanup; the runner will deterministically recreate them.
    if not target_ids:
        raise ValueError("no partial trajectories found for the failed model blocks")
    invalid = [value for value in target_ids if re.fullmatch(r"[0-9a-f]{64}", value) is None]
    if invalid:
        raise ValueError("target trajectory IDs are not SHA-256 identifiers")

    before_hashes = {name: _sha256(root / name) for name in TABLES}
    counts: dict[str, dict[str, int]] = {}
    for name in TABLES:
        path = root / name
        fields, rows = _read_rows(path)
        retained = [row for row in rows if row.get("trajectory_id") not in target_ids]
        _atomic_write(path, fields, retained)
        counts[name] = {"before": len(rows), "removed": len(rows) - len(retained)}

    removed_checkpoints = 0
    missing_checkpoints: list[str] = []
    for trajectory_id in target_ids:
        checkpoint = (checkpoint_dir / f"{trajectory_id}.json").resolve()
        if checkpoint.parent != checkpoint_dir:
            raise ValueError("checkpoint escaped staging root")
        if checkpoint.is_file():
            checkpoint.unlink()
            removed_checkpoints += 1
        else:
            missing_checkpoints.append(trajectory_id)

    failure_path = root / "failure_log.csv"
    failure_fields, failure_rows = _read_rows(failure_path)
    retained_failures = [
        row
        for row in failure_rows
        if not (
            row.get("task_id") == task_id
            and row.get("loco_cluster") == loco_cluster
            and row.get("partition_seed") in partition_seeds
            and row.get("model_name") == model_name
        )
    ]
    _atomic_write(failure_path, failure_fields, retained_failures)

    audit = {
        "repair": "failed_acquisition_blocks",
        "task_id": task_id,
        "loco_cluster": loco_cluster,
        "partition_seeds": list(partition_seeds),
        "model_name": model_name,
        "target_manifest_count": len(target_manifests),
        "target_trajectory_count": len(target_ids),
        "removed_checkpoints": removed_checkpoints,
        "missing_checkpoints": sorted(missing_checkpoints),
        "table_counts": counts,
        "before_sha256": before_hashes,
        "after_sha256": {name: _sha256(root / name) for name in TABLES},
    }
    audit_path = root / "failed_block_repair_audit.json"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=root, suffix=".tmp") as handle:
        json.dump(audit, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, audit_path)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--loco-cluster", required=True)
    parser.add_argument("--partition-seed", action="append", required=True)
    parser.add_argument("--model-name", required=True)
    args = parser.parse_args()
    print(json.dumps(repair(
        args.root,
        task_id=args.task_id,
        loco_cluster=args.loco_cluster,
        partition_seeds=tuple(args.partition_seed),
        model_name=args.model_name,
    ), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
