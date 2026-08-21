from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Iterable


RETAINED_POLICY = "uncertainty"
AFFECTED_POLICIES = {"random", "wax_contribution"}
EXPECTED_AFFECTED_TRAJECTORIES = 2_400
FILTERED_TABLES = (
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


def _read_affected_trajectory_ids(path: Path) -> tuple[str, ...]:
    affected: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"trajectory_id", "policy"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} lacks columns {sorted(required)}")
        for row in reader:
            if row["policy"] in AFFECTED_POLICIES:
                affected.add(row["trajectory_id"])
    if len(affected) != EXPECTED_AFFECTED_TRAJECTORIES:
        raise ValueError(
            f"expected {EXPECTED_AFFECTED_TRAJECTORIES} affected trajectories, "
            f"found {len(affected)}"
        )
    invalid = [value for value in affected if re.fullmatch(r"[0-9a-f]{64}", value) is None]
    if invalid:
        raise ValueError("affected trajectory IDs are not SHA-256 identifiers")
    return tuple(sorted(affected))


def _filter_table(path: Path) -> tuple[int, int]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or "policy" not in reader.fieldnames:
            raise ValueError(f"{path} lacks a policy column")
        rows = list(reader)
        retained = [row for row in rows if row["policy"] == RETAINED_POLICY]
        unexpected = {
            row["policy"]
            for row in rows
            if row["policy"] not in AFFECTED_POLICIES | {RETAINED_POLICY}
        }
        if unexpected:
            raise ValueError(f"{path} contains unexpected policies: {sorted(unexpected)}")
        fieldnames = reader.fieldnames
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", delete=False, dir=path.parent, suffix=".tmp"
    ) as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(retained)
        temporary_path = Path(destination.name)
    os.replace(temporary_path, path)
    return len(rows), len(retained)


def repair(root: Path) -> dict[str, object]:
    root = root.resolve()
    if root.name != ".model_comparison_staging" or not root.is_dir():
        raise ValueError("repair root must be the existing .model_comparison_staging directory")
    checkpoints = (root / "checkpoints").resolve()
    if not checkpoints.is_dir() or checkpoints.parent != root:
        raise ValueError("staging checkpoint directory is missing or outside the repair root")

    run_table = root / "model_acquisition_runs.csv"
    affected_ids = _read_affected_trajectory_ids(run_table)
    before_hashes = {name: _sha256(root / name) for name in FILTERED_TABLES}
    table_counts = {
        name: dict(zip(("before", "retained"), _filter_table(root / name), strict=True))
        for name in FILTERED_TABLES
    }

    missing_checkpoints = []
    for trajectory_id in affected_ids:
        checkpoint = (checkpoints / f"{trajectory_id}.json").resolve()
        if checkpoint.parent != checkpoints:
            raise ValueError("checkpoint path escaped the staging directory")
        if checkpoint.is_file():
            checkpoint.unlink()
        else:
            missing_checkpoints.append(trajectory_id)
    if missing_checkpoints:
        raise FileNotFoundError(
            f"{len(missing_checkpoints)} affected checkpoints were already missing"
        )

    canonical = root / "canonical_selection_manifest.csv"
    if not canonical.is_file():
        raise FileNotFoundError("canonical selection manifest is missing")
    canonical.unlink()
    remaining_checkpoints = sum(1 for path in checkpoints.iterdir() if path.is_file())
    if remaining_checkpoints != 600:
        raise RuntimeError(f"expected 600 retained checkpoints, found {remaining_checkpoints}")

    audit: dict[str, object] = {
        "repair": "canonical_preselection_round_index",
        "affected_policies": sorted(AFFECTED_POLICIES),
        "retained_policy": RETAINED_POLICY,
        "affected_trajectory_count": len(affected_ids),
        "remaining_checkpoint_count": remaining_checkpoints,
        "table_counts": table_counts,
        "before_sha256": before_hashes,
        "after_sha256": {name: _sha256(root / name) for name in FILTERED_TABLES},
    }
    audit_path = root / "canonical_round_index_repair_audit.json"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", delete=False, dir=root, suffix=".tmp"
    ) as handle:
        json.dump(audit, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary_audit = Path(handle.name)
    os.replace(temporary_audit, audit_path)
    return audit


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Remove trajectories affected by the canonical round-index reconstruction bug."
    )
    parser.add_argument("--root", type=Path, required=True)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    print(json.dumps(repair(args.root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
