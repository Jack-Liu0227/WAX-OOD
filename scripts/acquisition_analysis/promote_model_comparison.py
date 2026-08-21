from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

if __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_PROJECT_ROOT))
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from wax.acquisition.models import ids_hash  # noqa: E402
from wax.acquisition.schema import MODEL_COMPARISON_SCHEMA_VERSION, atomic_json  # noqa: E402


EXPECTED_PNGS = {
    "model_comparison/figures/main/figure_acquisition_integrated.png",
    "model_comparison/figures/supporting/figure_acquisition_test_set_comparison.png",
    "model_comparison/figures/supporting/task_trajectories_by_model/"
    "figure_task_policy_trajectories_sklearn_rf.png",
    "model_comparison/figures/supporting/task_trajectories_by_model/"
    "figure_task_policy_trajectories_xgboost.png",
    "model_comparison/figures/supporting/task_trajectories_by_model/"
    "figure_task_policy_trajectories_lightgbm.png",
    "model_comparison/figures/supporting/task_trajectories_by_model/"
    "figure_task_policy_trajectories_catboost.png",
    "model_comparison/figures/supporting/task_trajectories_by_model/"
    "figure_task_policy_trajectories_mlp.png",
}
DERIVED_FILES = (
    "block_policy_aulc.csv",
    "combination_ranking.csv",
    "leave_one_task_out_selection.csv",
    "model_policy_aulc.csv",
    "predefined_policy_effects.csv",
    "task_combination_ranks.csv",
    "test_set_block_policy_aulc.csv",
    "test_set_fold_policy_aulc.csv",
    "test_set_predefined_policy_effects.csv",
    "test_set_task_final_improvement.csv",
    "test_set_task_policy_aulc.csv",
    "test_set_task_policy_effects.csv",
    "test_set_trajectory_aulc.csv",
    "trajectory_aulc.csv",
    "test_set_analysis_summary.md",
)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _files(path: Path) -> Iterable[Path]:
    if path.is_file():
        yield path
    elif path.is_dir():
        yield from (item for item in path.rglob("*") if item.is_file())


def _entry(
    project_root: Path,
    source: Path,
    destination: Path,
    action: str,
) -> dict[str, object]:
    return {
        "action": action,
        "source": source.relative_to(project_root).as_posix(),
        "destination": destination.relative_to(project_root).as_posix(),
        "size_bytes": source.stat().st_size,
        "sha256": _sha256(source),
    }


def _validate_candidate(candidate: Path, acquisition_root: Path) -> None:
    if candidate.parent != acquisition_root or not candidate.name.startswith(".model_comparison"):
        raise ValueError("candidate must be a staging directory directly under output/acquisition")
    required = (
        "schema.json",
        "run_config.json",
        "model_acquisition_runs.csv",
        "model_metric_summary.csv",
        "model_selection_events.csv",
        "model_tuning.csv",
        "canonical_selection_manifest.csv",
        "validation_summary.json",
        "split_closure_backfill_audit.json",
        "combined_test_recomputation_audit.json",
        "source_data/figure_acquisition_integrated_aulc.csv",
        "source_data/figure_acquisition_integrated_closure.csv",
        "source_data/figure_task_policy_trajectories_by_model.csv",
        "source_data/figure_acquisition_combined_test_metrics.csv",
    )
    missing = [name for name in required if not (candidate / name).is_file()]
    if missing:
        raise FileNotFoundError(f"candidate is missing required files: {missing}")
    schema = json.loads((candidate / "schema.json").read_text(encoding="utf-8"))
    if int(schema.get("schema_version", -1)) != MODEL_COMPARISON_SCHEMA_VERSION:
        raise ValueError("candidate is not the current model-comparison schema")
    backfill = json.loads(
        (candidate / "split_closure_backfill_audit.json").read_text(encoding="utf-8")
    )
    validation = json.loads((candidate / "validation_summary.json").read_text(encoding="utf-8"))
    if backfill.get("status") != "passed" or int(validation.get("failure_count", -1)) != 0:
        raise RuntimeError("candidate backfill or model-comparison validation did not pass")
    if int(validation.get("trajectory_count", -1)) != 3000:
        raise RuntimeError("candidate does not contain all 3,000 trajectories")
    candidate_pngs = {
        f"model_comparison/{path.relative_to(candidate).as_posix()}"
        for path in candidate.rglob("*.png")
    }
    if candidate_pngs != EXPECTED_PNGS:
        raise RuntimeError(
            "candidate must contain exactly the six approved PNGs: "
            f"unexpected={sorted(candidate_pngs - EXPECTED_PNGS)}, "
            f"missing={sorted(EXPECTED_PNGS - candidate_pngs)}"
        )
    forbidden = [
        path
        for suffix in ("*.pdf", "*.svg", "*.tif", "*.tiff", "*.eps")
        for path in (candidate / "figures").rglob(suffix)
    ]
    if forbidden:
        raise RuntimeError(f"candidate contains forbidden figure exports: {forbidden}")


def _migrate_training_artifacts(source: Path, candidate: Path) -> dict[str, object]:
    source_checkpoints = source / "checkpoints"
    source_tuning = source / "tuning_cache"
    if not source_checkpoints.is_dir() or not source_tuning.is_dir():
        raise FileNotFoundError("source staging is missing checkpoints or tuning_cache")
    target_checkpoints = candidate / "checkpoints"
    target_tuning = candidate / "tuning_cache"
    if target_checkpoints.exists() or target_tuning.exists():
        raise FileExistsError("candidate already contains migrated training artifacts")
    identity = [
        "manifest_id",
        "model_name",
        "policy",
        "acquisition_seed",
        "committee_hash",
    ]
    old_runs = pd.read_csv(
        source / "model_acquisition_runs.csv",
        usecols=["trajectory_id", *identity],
    ).drop_duplicates()
    new_runs = pd.read_csv(
        candidate / "model_acquisition_runs.csv",
        usecols=[
            "trajectory_id",
            *identity,
            "budget_count",
            "selected_ids_hash",
        ],
    )
    new_identities = new_runs[["trajectory_id", *identity]].drop_duplicates()
    mapping = old_runs.merge(
        new_identities,
        on=identity,
        how="inner",
        suffixes=("_old", "_new"),
        validate="one_to_one",
    )
    if len(mapping) != 3000:
        raise RuntimeError(f"checkpoint mapping has {len(mapping)} rows, expected 3000")
    final_states = (
        new_runs.sort_values("budget_count")
        .groupby("trajectory_id", as_index=False)
        .tail(1)
        .set_index("trajectory_id")
    )
    target_checkpoints.mkdir()
    try:
        for row in mapping.itertuples(index=False):
            old_id = str(row.trajectory_id_old)
            new_id = str(row.trajectory_id_new)
            source_path = source_checkpoints / f"{old_id}.json"
            if not source_path.is_file():
                raise FileNotFoundError(f"missing source checkpoint: {old_id}")
            payload = json.loads(source_path.read_text(encoding="utf-8"))
            if payload.get("trajectory_id") != old_id or payload.get("status") != "complete":
                raise RuntimeError(f"source checkpoint is not complete: {old_id}")
            final = final_states.loc[new_id]
            selected_ids = [str(sample_id) for sample_id in payload.get("selected_ids", [])]
            if int(payload.get("completed_budget", -1)) != int(final["budget_count"]):
                raise RuntimeError(f"checkpoint budget differs from migrated runs: {old_id}")
            if ids_hash(selected_ids) != str(final["selected_ids_hash"]):
                raise RuntimeError(f"checkpoint selected IDs differ from migrated runs: {old_id}")
            payload["trajectory_id"] = new_id
            atomic_json(target_checkpoints / f"{new_id}.json", payload)
        source_tuning_files = sorted(source_tuning.glob("*.json"))
        expected_cache_keys = set(
            pd.read_csv(candidate / "model_tuning.csv", usecols=["cache_key"])["cache_key"]
            .astype(str)
            .tolist()
        )
        observed_cache_keys = {path.stem for path in source_tuning_files}
        if observed_cache_keys != expected_cache_keys:
            raise RuntimeError("tuning cache keys do not match model_tuning.csv")
        target_tuning.mkdir()
        for source_path in source_tuning_files:
            shutil.copy2(source_path, target_tuning / source_path.name)
    except Exception:
        shutil.rmtree(target_checkpoints, ignore_errors=True)
        shutil.rmtree(target_tuning, ignore_errors=True)
        raise
    audit = {
        "status": "passed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_count": len(mapping),
        "tuning_cache_count": len(expected_cache_keys),
        "checkpoint_identity": "current trajectory IDs with unchanged selected-ID states",
    }
    atomic_json(candidate / "training_artifact_migration_audit.json", audit)
    return audit


def _archive_roots(acquisition: Path) -> list[Path]:
    return [
        path
        for path in (
            acquisition / "model_comparison",
            acquisition / ".model_comparison_staging",
            acquisition / "full_acquisition",
            acquisition / "secondary_geometry_oracle",
            acquisition / "FIGURE_GUIDE.md",
        )
        if path.exists()
    ]


def _candidate_archive_files(candidate: Path) -> list[Path]:
    return [candidate / name for name in DERIVED_FILES if (candidate / name).is_file()]


def _collect_plan(
    project: Path,
    acquisition: Path,
    candidate: Path,
    archive: Path,
) -> tuple[list[dict[str, object]], list[Path], list[Path]]:
    roots = _archive_roots(acquisition)
    candidate_archive = _candidate_archive_files(candidate)
    entries: list[dict[str, object]] = []
    for root in roots:
        for source in sorted(_files(root)):
            destination = archive / source.relative_to(project)
            entries.append(_entry(project, source, destination, "archive"))
    for source in candidate_archive:
        destination = (
            archive
            / "superseded_latest_derivatives"
            / "output"
            / "acquisition"
            / "model_comparison"
            / source.name
        )
        entries.append(_entry(project, source, destination, "archive"))
    excluded = set(candidate_archive)
    final = acquisition / "model_comparison"
    for source in sorted(_files(candidate)):
        if source in excluded:
            continue
        entries.append(
            _entry(
                project,
                source,
                final / source.relative_to(candidate),
                "promote",
            )
        )
    return entries, roots, candidate_archive


def _write_manifest(
    archive: Path,
    entries: list[dict[str, object]],
    summary: dict[str, object],
) -> None:
    with (archive / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["action", "source", "destination", "size_bytes", "sha256"],
        )
        writer.writeheader()
        writer.writerows(entries)
    atomic_json(archive / "manifest.json", {"summary": summary, "entries": entries})
    counts: dict[str, int] = {}
    bytes_by_action: dict[str, int] = {}
    for entry in entries:
        action = str(entry["action"])
        counts[action] = counts.get(action, 0) + 1
        bytes_by_action[action] = bytes_by_action.get(action, 0) + int(entry["size_bytes"])
    lines = [
        "# Acquisition cleanup report",
        "",
        f"- Status: {summary['status']}",
        f"- Archive created: {summary['created_at']}",
        f"- Active PNG count: {summary['active_png_count']}",
        f"- Retained checkpoints: {summary['training_artifacts']['checkpoint_count']}",
        f"- Retained tuning caches: {summary['training_artifacts']['tuning_cache_count']}",
        "",
        "| Action | Files | Bytes |",
        "|---|---:|---:|",
    ]
    for action in sorted(counts):
        lines.append(f"| {action} | {counts[action]} | {bytes_by_action[action]} |")
    (archive / "cleanup_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def promote(
    project_root: str | Path,
    candidate: str | Path,
    archive_dir: str | Path,
    *,
    execute: bool,
) -> dict[str, object]:
    project = Path(project_root).resolve()
    acquisition = (project / "output" / "acquisition").resolve()
    candidate_path = Path(candidate).resolve()
    archive = Path(archive_dir).resolve()
    if not acquisition.is_dir():
        raise FileNotFoundError(f"acquisition output root does not exist: {acquisition}")
    for path in (candidate_path, archive.parent):
        if not _is_relative_to(path, project):
            raise ValueError(f"path escapes project root: {path}")
    if archive.exists():
        raise FileExistsError(f"archive directory already exists: {archive}")
    _validate_candidate(candidate_path, acquisition)
    old_staging = acquisition / ".model_comparison_staging"
    if not execute:
        entries, _, _ = _collect_plan(project, acquisition, candidate_path, archive)
        return {
            "status": "dry_run",
            "archive_dir": str(archive),
            "candidate": str(candidate_path),
            "counts": {
                action: sum(entry["action"] == action for entry in entries)
                for action in ("archive", "promote")
            },
            "training_artifacts_to_migrate": {
                "checkpoints": len(list((old_staging / "checkpoints").glob("*.json"))),
                "tuning_cache": len(list((old_staging / "tuning_cache").glob("*.json"))),
            },
        }

    training_audit = _migrate_training_artifacts(old_staging, candidate_path)
    entries, roots, candidate_archive = _collect_plan(
        project,
        acquisition,
        candidate_path,
        archive,
    )
    archive.mkdir(parents=True)
    atomic_json(archive / "planned_manifest.json", {"status": "planned", "entries": entries})
    for source in roots:
        destination = archive / source.relative_to(project)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    for source in candidate_archive:
        destination = (
            archive
            / "superseded_latest_derivatives"
            / "output"
            / "acquisition"
            / "model_comparison"
            / source.name
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
    final = acquisition / "model_comparison"
    if final.exists():
        raise RuntimeError("old model_comparison output was not archived")
    shutil.move(str(candidate_path), str(final))
    active_pngs = {
        path.relative_to(acquisition).as_posix()
        for path in acquisition.rglob("*.png")
    }
    if active_pngs != EXPECTED_PNGS:
        raise RuntimeError(
            "post-promotion PNG audit failed: "
            f"unexpected={sorted(active_pngs - EXPECTED_PNGS)}, "
            f"missing={sorted(EXPECTED_PNGS - active_pngs)}"
        )
    staging = [
        path.name
        for path in acquisition.iterdir()
        if path.is_dir() and path.name.startswith(".model_comparison")
    ]
    if staging:
        raise RuntimeError(f"staging directories remain after promotion: {staging}")
    if len(list((final / "checkpoints").glob("*.json"))) != 3000:
        raise RuntimeError("final result does not retain all 3,000 checkpoints")
    if len(list((final / "tuning_cache").glob("*.json"))) != 200:
        raise RuntimeError("final result does not retain all 200 tuning caches")
    counts = {
        action: sum(entry["action"] == action for entry in entries)
        for action in ("archive", "promote")
    }
    summary = {
        "status": "passed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "schema_version": MODEL_COMPARISON_SCHEMA_VERSION,
        "archive_dir": str(archive),
        "active_png_count": len(active_pngs),
        "counts": counts,
        "training_artifacts": training_audit,
    }
    _write_manifest(archive, entries, summary)
    atomic_json(final / "promotion_audit.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Archive old acquisition outputs and promote the audited current result."
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path("output/acquisition/.model_comparison_v3_staging"),
    )
    parser.add_argument("--archive-dir", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = promote(
        args.project_root,
        args.candidate,
        args.archive_dir,
        execute=args.execute,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
