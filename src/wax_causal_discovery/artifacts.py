"""Portable, auditable artifact contracts for WaX causal discovery."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .config import ANALYSIS_NAME, AnalysisConfig
from .data import sha256_file, threshold_paths

MANIFEST_SCHEMA_VERSION = 2
REPLAY_SCHEMA_VERSION = 1
CORE_TABLE_NAMES = (
    "candidate_trace.csv",
    "wax_persistence_summary.csv",
    "causal_effect_summary.csv",
    "dose_response_summary.csv",
)
CORE_FIGURE_NAMES = (
    "figure_{task_id}_candidate_benchmark.png",
    "figure_{task_id}_response_segment_panorama.png",
    "figure_{task_id}_local_design_regions.png",
    "figure_{task_id}_wax_fingerprint.png",
)
LEGACY_TABLE_NAMES = frozenset(
    {
        "bootstrap_effects.csv",
        "candidate_benchmark.csv",
        "candidate_trace.csv",
        "causal_effect_summary.csv",
        "dose_response_summary.csv",
        "evidence_summary.csv",
        "experiment_candidates.csv",
        "extension_status.csv",
        "fold_assignments.csv",
        "joint_bootstrap_summary.csv",
        "joint_design_regions.csv",
        "joint_response_summary.csv",
        "joint_response_surfaces.csv",
        "local_design_regions.csv",
        "pareto_regions.csv",
        "performance_threshold_summary.csv",
        "source_stability.csv",
        "wax_candidate_fingerprints.csv",
        "wax_persistence_summary.csv",
    }
)
LEGACY_TASK_FIGURE_TEMPLATES = (
    "figure_{task_id}_candidate_benchmark.png",
    "figure_{task_id}_causal_dose_response.png",
    "figure_{task_id}_joint_response_surface.png",
    "figure_{task_id}_local_design_regions.png",
    "figure_{task_id}_multithreshold_persistence.png",
    "figure_{task_id}_response_segment_panorama.png",
    "figure_{task_id}_wax_fingerprint.png",
)


@dataclass(frozen=True)
class CleanupResult:
    archived: tuple[Path, ...]
    deleted: tuple[Path, ...]
    preserved_unknown: tuple[Path, ...]
    manifest_path: Path


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV atomically, retaining an explicit schema for empty tables."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        output = frame if len(frame.columns) else pd.DataFrame(columns=["status"])
        output.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_text(path: Path, content: str) -> None:
    """Write UTF-8 text atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def relative_path(path: Path, project_root: Path) -> str:
    """Return a portable POSIX path relative to the repository root."""
    return Path(os.path.relpath(path.resolve(), project_root.resolve())).as_posix()


def _portable(value: Any, project_root: Path) -> Any:
    if isinstance(value, Path):
        return relative_path(value, project_root)
    if isinstance(value, dict):
        return {str(key): _portable(item, project_root) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable(item, project_root) for item in value]
    return value


def resolved_config_payload(
    config: AnalysisConfig,
    *,
    destination_dir: Path | None = None,
) -> dict[str, Any]:
    """Serialize every resolved setting without workstation-specific absolute paths."""
    payload = _portable(asdict(config), config.project_root)
    payload["project_root"] = (
        "."
        if destination_dir is None
        else Path(
            os.path.relpath(config.project_root.resolve(), destination_dir.resolve())
        ).as_posix()
    )
    if payload.get("model_root") is None:
        payload["model_root"] = "models/wax_causal_discovery"
    return payload


def write_resolved_config(config: AnalysisConfig, path: Path) -> None:
    atomic_text(
        path,
        yaml.safe_dump(
            resolved_config_payload(config, destination_dir=path.parent),
            sort_keys=False,
            allow_unicode=True,
        ),
    )


def _file_record(path: Path, project_root: Path) -> dict[str, Any]:
    return {
        "path": relative_path(path, project_root),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _package_versions() -> dict[str, str]:
    packages = (
        "joblib",
        "matplotlib",
        "numpy",
        "pandas",
        "Pillow",
        "PyYAML",
        "reportlab",
        "scikit-learn",
        "scipy",
    )
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _git_state(project_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        completed = subprocess.run(
            ["git", *args],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return completed.stdout.strip() if completed.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def _input_records(config: AnalysisConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    datasets = [
        {
            "dataset_id": dataset.dataset_id,
            **_file_record(dataset.path, config.project_root),
        }
        for dataset in config.datasets
    ]
    upstream: list[dict[str, Any]] = []
    for dataset in config.datasets:
        for task in dataset.tasks:
            for threshold in config.discovery.thresholds:
                for kind, path in zip(
                    ("feature_contributions", "sample_target_beeswarm"),
                    threshold_paths(config.discovery, task.task_id, threshold),
                    strict=True,
                ):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    upstream.append(
                        {
                            "dataset_id": dataset.dataset_id,
                            "task_id": task.task_id,
                            "threshold": threshold,
                            "kind": kind,
                            **_file_record(path, config.project_root),
                        }
                    )
    return datasets, upstream


def _source_records(config: AnalysisConfig) -> list[dict[str, Any]]:
    candidates = sorted((config.project_root / "src" / ANALYSIS_NAME).glob("*.py"))
    candidates.extend(sorted((config.project_root / "scripts" / ANALYSIS_NAME).glob("*.py")))
    return [_file_record(path, config.project_root) for path in candidates if path.is_file()]


def write_manifest(
    root: Path,
    config: AnalysisConfig,
    statistics: dict[str, Any],
    *,
    replay_paths: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Write the complete schema-v2 publication and same-input replay manifest."""
    from .replay import REPLAY_FILENAME, load_replay_bundle

    expected_replays = {
        task.task_id: (
            (config.model_root or config.project_root / "models" / ANALYSIS_NAME)
            / task.task_id
            / REPLAY_FILENAME
        ).resolve()
        for dataset in config.datasets
        for task in dataset.tasks
    }
    supplied_replays = tuple(path.resolve() for path in replay_paths)
    if len(supplied_replays) != len(expected_replays):
        raise ValueError(
            "manifest requires exactly one replay bundle per configured task: "
            f"expected {len(expected_replays)}, received {len(supplied_replays)}"
        )
    if len(set(supplied_replays)) != len(supplied_replays):
        raise ValueError("manifest replay_paths contains duplicate paths")
    missing_paths = sorted(str(path) for path in expected_replays.values() if not path.is_file())
    if missing_paths:
        raise FileNotFoundError(
            "configured replay bundles are missing: " + ", ".join(missing_paths)
        )
    if set(supplied_replays) != set(expected_replays.values()):
        raise ValueError(
            "manifest replay_paths must match the configured task bundle paths exactly"
        )
    replay_records: list[dict[str, Any]] = []
    for dataset in config.datasets:
        for task in dataset.tasks:
            path = expected_replays[task.task_id]
            bundle = load_replay_bundle(path, config=config)
            identity = bundle["identity"]
            if (
                identity.get("dataset_id") != dataset.dataset_id
                or identity.get("task_id") != task.task_id
            ):
                raise ValueError(
                    f"replay identity mismatch at {path}: "
                    f"{identity.get('dataset_id')}/{identity.get('task_id')}"
                )
            task_root = root / dataset.dataset_id / "source_data" / task.task_id
            for filename in CORE_TABLE_NAMES:
                core_path = task_root / filename
                if not core_path.is_file():
                    raise FileNotFoundError(f"publication core table is missing: {core_path}")
                actual_hash = sha256_file(core_path)
                replay_hash = bundle["tables"][filename]["sha256"]
                if actual_hash != replay_hash:
                    raise ValueError(
                        "publication core table differs from its replay bundle: "
                        f"{dataset.dataset_id}/{task.task_id}/{filename}"
                    )
            replay_records.append(
                {
                    "dataset_id": dataset.dataset_id,
                    "task_id": task.task_id,
                    **_file_record(path, config.project_root),
                }
            )
    files = [
        {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    ]
    datasets, upstream = _input_records(config)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "analysis_name": ANALYSIS_NAME,
        "analysis_version": "2.0",
        "replay_schema_version": REPLAY_SCHEMA_VERSION,
        "reproduction_scope": "same-input result replay",
        "statistics": statistics,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": _package_versions(),
        },
        "git": _git_state(config.project_root),
        "input_datasets": datasets,
        "upstream_wax_inputs": upstream,
        "replay_bundles": replay_records,
        "source_files": _source_records(config),
        "config": _file_record(root / "resolved_config.yaml", config.project_root),
        "files": files,
    }
    atomic_text(root / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def write_root_readme(root: Path) -> None:
    atomic_text(
        root / "README.md",
        "# wax_causal_discovery\n\n"
        "Lean, task-centered publication artifacts for WaX-guided observational "
        "dose-response analysis. Each task retains four audit CSVs, four 600-dpi PNGs, "
        "and a concise bilingual report set. Compact replay bundles under "
        "`models/wax_causal_discovery/` reproduce the same configured results without "
        "refitting estimators. New data, grids, or configurations require retraining.\n\n"
        "WaX is distribution evidence, not causal importance. All proposed design "
        "regions require controlled experimental confirmation.\n",
    )


def expected_output_paths(config: AnalysisConfig) -> set[Path]:
    """Return the complete lean publication allowlist for the configured tasks."""
    root = config.output_root.resolve()
    expected = {
        root / "README.md",
        root / "manifest.json",
        root / "resolved_config.yaml",
        root / "statistics.json",
        root / "figures" / "all_tasks" / "figure_all_tasks_evidence_summary.png",
    }
    for dataset in config.datasets:
        dataset_root = root / dataset.dataset_id
        for task in dataset.tasks:
            task_root = dataset_root / "source_data" / task.task_id
            expected.update(task_root / name for name in CORE_TABLE_NAMES)
            figure_root = dataset_root / "figures" / task.task_id
            expected.update(
                figure_root / template.format(task_id=task.task_id)
                for template in CORE_FIGURE_NAMES
            )
            expected.update(
                {
                    dataset_root / f"{task.task_id}_core_results_report_en.md",
                    dataset_root / f"{task.task_id}_core_results_report_en.pdf",
                    dataset_root / f"{task.task_id}_core_results_report_zh.md",
                }
            )
    return {path.resolve() for path in expected}


def _known_managed_paths(config: AnalysisConfig) -> set[Path]:
    root = config.output_root.resolve()
    managed = {root / name for name in LEGACY_TABLE_NAMES} | {
        root / "README.md",
        root / "analysis_zh.md",
        root / "manifest.json",
        root / "resolved_config.yaml",
        root / "statistics.json",
        root / "figures" / "all_tasks" / "figure_all_tasks_evidence_summary.png",
    }
    for dataset in config.datasets:
        dataset_root = root / dataset.dataset_id
        managed.update(dataset_root / name for name in LEGACY_TABLE_NAMES)
        managed.update(
            {
                dataset_root / "README.md",
                dataset_root / "analysis_zh.md",
                dataset_root / "manifest.json",
                dataset_root / "resolved_config.yaml",
                dataset_root / "statistics.json",
                dataset_root
                / "figures"
                / "all_tasks"
                / f"figure_{dataset.dataset_id}_pareto_regions.png",
            }
        )
        for task in dataset.tasks:
            task_root = dataset_root / "source_data" / task.task_id
            managed.update(task_root / name for name in LEGACY_TABLE_NAMES)
            managed.update(
                {
                    dataset_root / f"{task.task_id}_figure_analysis_zh.md",
                    dataset_root / f"{task.task_id}_core_results_report_en.md",
                    dataset_root / f"{task.task_id}_core_results_report_en.pdf",
                    dataset_root / f"{task.task_id}_core_results_report_zh.md",
                }
            )
            figure_root = dataset_root / "figures" / task.task_id
            managed.update(
                figure_root / template.format(task_id=task.task_id)
                for template in LEGACY_TASK_FIGURE_TEMPLATES
            )
    return {path.resolve() for path in managed}


def _managed_generated_file(path: Path, config: AnalysisConfig, managed: set[Path]) -> bool:
    del config
    return path.resolve() in managed


def _checked_cleanup_roots(config: AnalysisConfig, archive_root: Path) -> tuple[Path, Path]:
    project = config.project_root.resolve()
    generated_root = (project / "output").resolve()
    output = config.output_root.resolve()
    archive = archive_root.resolve()
    for candidate, label in ((output, "output_root"), (archive, "archive_root")):
        try:
            candidate.relative_to(generated_root)
        except ValueError as exc:
            raise ValueError(
                f"{label} must stay inside the project's output directory: {candidate}"
            ) from exc
        if candidate == generated_root:
            raise ValueError(f"{label} must not equal the project's output directory")
    try:
        archive.relative_to(output)
    except ValueError:
        pass
    else:
        raise ValueError("archive_root must not be inside output_root")
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"cleanup requires an analysis manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"cleanup manifest is invalid: {manifest_path}") from exc
    if not isinstance(manifest, dict) or manifest.get("analysis_name") != ANALYSIS_NAME:
        raise ValueError(f"cleanup manifest does not identify {ANALYSIS_NAME!r}: {manifest_path}")
    return output, archive


def prune_managed_output(
    config: AnalysisConfig,
    *,
    archive_root: Path,
    dry_run: bool = False,
) -> CleanupResult:
    """Prune obsolete managed artifacts and archive legacy long reports.

    Unknown files are never removed. The exact pre-action inventory is recorded in
    the archive so cleanup remains auditable.
    """
    output, archive = _checked_cleanup_roots(config, archive_root)
    if not output.is_dir():
        raise FileNotFoundError(output)
    expected = expected_output_paths(config)
    managed = _known_managed_paths(config)
    archive_candidates: list[Path] = []
    delete_candidates: list[Path] = []
    unknown: list[Path] = []
    for path in sorted(output.rglob("*")):
        if not path.is_file() or path.resolve() in expected:
            continue
        if not _managed_generated_file(path, config, managed):
            unknown.append(path.resolve())
        elif path.name.endswith("_figure_analysis_zh.md"):
            archive_candidates.append(path.resolve())
        else:
            delete_candidates.append(path.resolve())

    rows: list[dict[str, Any]] = []
    for action, paths in (("archive", archive_candidates), ("delete", delete_candidates)):
        for path in paths:
            rows.append(
                {
                    "action": action,
                    "path": path.relative_to(output).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    manifest_path = archive / "cleanup_manifest.json"
    if not dry_run:
        if archive.exists():
            raise FileExistsError(
                f"cleanup archive already exists; choose a new immutable archive root: {archive}"
            )
        archive.mkdir(parents=True, exist_ok=True)
        inventory = pd.DataFrame(
            rows,
            columns=["action", "path", "size_bytes", "sha256"],
        )
        atomic_csv(inventory, archive / "cleanup_inventory.csv")
        manifest = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "planned",
            "output_root": relative_path(output, config.project_root),
            "archive_root": relative_path(archive, config.project_root),
            "archived_count": len(archive_candidates),
            "deleted_count": len(delete_candidates),
            "preserved_unknown": [path.relative_to(output).as_posix() for path in unknown],
            "inventory": "cleanup_inventory.csv",
        }
        atomic_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
        try:
            for path in archive_candidates:
                destination = archive / path.relative_to(output)
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, destination)
            for path in delete_candidates:
                path.unlink()
            for directory in sorted(
                (path for path in output.rglob("*") if path.is_dir()),
                key=lambda item: len(item.parts),
                reverse=True,
            ):
                try:
                    directory.rmdir()
                except OSError:
                    pass
        except Exception as exc:
            manifest["status"] = "interrupted"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            atomic_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
            raise
        manifest["status"] = "completed"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
    return CleanupResult(
        archived=tuple(archive_candidates),
        deleted=tuple(delete_candidates),
        preserved_unknown=tuple(unknown),
        manifest_path=manifest_path,
    )
