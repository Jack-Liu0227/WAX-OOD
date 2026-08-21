"""Build a representation-aligned 10-task Random-CV versus extrapolation result."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from scripts.random_cv_rx_analysis.core import (
    DEFAULT_TASKS,
    AnalysisConfig as RandomCVConfig,
    build_correlation_table,
    run_analysis as run_random_cv_analysis,
)
from scripts.random_cv_rx_analysis.plotting import (
    REPRESENTATION_STYLES,
    render_analysis_figures,
)


VRH_TASKS: tuple[str, str] = ("Matbench log-GVRH", "Matbench log-KVRH")
FORBIDDEN_FIGURE_SUFFIXES = frozenset({".pdf", ".svg", ".tif", ".tiff", ".eps"})


@dataclass(frozen=True, slots=True)
class IntegrationConfig:
    project_root: Path
    baseline_run_dir: Path
    composition_split_root: Path
    composition_rx_summary: Path
    output_dir: Path
    task_order: tuple[str, ...] = DEFAULT_TASKS
    replacement_tasks: tuple[str, ...] = VRH_TASKS
    expected_representation_id: str = "composition_fraction_v1"
    expected_representation_kind: str = "composition"
    inner_splits: int = 3
    tuning_seed: int = 314159
    model_seed: int = 42
    thread_count: int = 1
    max_inner_candidates: int | None = None
    bootstrap_replicates: int = 2_000
    bootstrap_seed: int = 42
    dpi: int = 600
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"unsupported schema_version: {self.schema_version}")
        if len(self.task_order) != 10 or len(set(self.task_order)) != 10:
            raise ValueError("task_order must contain exactly ten unique tasks")
        if tuple(self.replacement_tasks) != VRH_TASKS:
            raise ValueError(f"replacement_tasks must be {VRH_TASKS}")
        if not set(self.replacement_tasks).issubset(self.task_order):
            raise ValueError("replacement tasks must be present in task_order")
        if self.inner_splits < 2 or self.thread_count < 1:
            raise ValueError("inner_splits must be >=2 and thread_count must be positive")
        if self.max_inner_candidates is not None and self.max_inner_candidates < 1:
            raise ValueError("max_inner_candidates must be positive when specified")
        if self.bootstrap_replicates <= 0:
            raise ValueError("bootstrap_replicates must be positive")
        if self.dpi != 600:
            raise ValueError("formal aligned figures must use exactly 600 dpi")


@dataclass(frozen=True, slots=True)
class IntegrationResult:
    output_dir: Path
    task_metrics: pd.DataFrame
    fold_metrics: pd.DataFrame
    inner_tuning: pd.DataFrame
    correlations: pd.DataFrame
    figures: tuple[Path, ...]


def _resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve(strict=False) if path.is_absolute() else (project_root / path).resolve(strict=False)


def load_integration_config(path: str | Path) -> IntegrationConfig:
    config_path = Path(path).resolve(strict=True)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("integration config must be a mapping")
    project_value = Path(payload.get("project_root", "."))
    project_root = (
        project_value.resolve(strict=False)
        if project_value.is_absolute()
        else (config_path.parent.parent / project_value).resolve(strict=False)
    )
    return IntegrationConfig(
        project_root=project_root,
        baseline_run_dir=_resolve(project_root, payload["baseline_run_dir"]),
        composition_split_root=_resolve(project_root, payload["composition_split_root"]),
        composition_rx_summary=_resolve(project_root, payload["composition_rx_summary"]),
        output_dir=_resolve(project_root, payload["output_dir"]),
        task_order=tuple(str(value) for value in payload.get("task_order", DEFAULT_TASKS)),
        replacement_tasks=tuple(str(value) for value in payload.get("replacement_tasks", VRH_TASKS)),
        expected_representation_id=str(
            payload.get("expected_representation_id", "composition_fraction_v1")
        ),
        expected_representation_kind=str(payload.get("expected_representation_kind", "composition")),
        inner_splits=int(payload.get("inner_splits", 3)),
        tuning_seed=int(payload.get("tuning_seed", 314159)),
        model_seed=int(payload.get("model_seed", 42)),
        thread_count=int(payload.get("thread_count", 1)),
        max_inner_candidates=(
            None
            if payload.get("max_inner_candidates") is None
            else int(payload["max_inner_candidates"])
        ),
        bootstrap_replicates=int(payload.get("bootstrap_replicates", 2_000)),
        bootstrap_seed=int(payload.get("bootstrap_seed", 42)),
        dpi=int(payload.get("dpi", 600)),
        schema_version=int(payload.get("schema_version", 1)),
    )


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_",
        suffix=path.suffix,
        dir=path.parent,
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_",
        suffix=path.suffix,
        dir=path.parent,
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_table(run_dir: Path, name: str) -> pd.DataFrame:
    path = run_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"required Random-CV table does not exist: {path}")
    return pd.read_csv(path)


def _ordered(frame: pd.DataFrame, task_order: Sequence[str], secondary: str | None = None) -> pd.DataFrame:
    rank = {task: index for index, task in enumerate(task_order)}
    work = frame.copy()
    work["_task_rank"] = work["task_id"].map(rank)
    if work["_task_rank"].isna().any():
        unknown = sorted(work.loc[work["_task_rank"].isna(), "task_id"].astype(str).unique())
        raise ValueError(f"table contains tasks outside task_order: {unknown}")
    columns = ["_task_rank"] + ([] if secondary is None else [secondary])
    return work.sort_values(columns, kind="stable").drop(columns="_task_rank").reset_index(drop=True)


def merge_aligned_task_metrics(
    baseline: pd.DataFrame,
    replacement: pd.DataFrame,
    *,
    task_order: Sequence[str],
    replacement_tasks: Sequence[str],
    baseline_run_dir: Path,
    replacement_run_dir: Path,
    expected_representation_id: str,
    expected_representation_kind: str,
) -> pd.DataFrame:
    """Replace selected task rows while enforcing representation-aligned provenance."""

    required = {
        "task_id",
        "representation_id",
        "representation_kind",
        "fold_count",
        "pooled_r2",
        "pooled_nrmse",
        "extrapolation_rx",
        "source_rx_file",
    }
    for label, frame in (("baseline", baseline), ("replacement", replacement)):
        missing = required - set(frame.columns)
        if missing:
            raise KeyError(f"{label} task metrics are missing columns: {sorted(missing)}")
        if frame["task_id"].duplicated().any():
            raise ValueError(f"{label} task metrics contain duplicate task rows")
    order = tuple(str(task) for task in task_order)
    replacement_set = set(str(task) for task in replacement_tasks)
    if set(baseline["task_id"].astype(str)) != set(order):
        raise ValueError("baseline task metrics do not match the configured ten-task universe")
    if set(replacement["task_id"].astype(str)) != replacement_set:
        raise ValueError("replacement task metrics do not exactly match replacement_tasks")
    if set(replacement["representation_id"].astype(str)) != {expected_representation_id}:
        raise ValueError("replacement representation_id does not match composition configuration")
    if set(replacement["representation_kind"].astype(str)) != {expected_representation_kind}:
        raise ValueError("replacement representation_kind does not match composition configuration")
    if not replacement["fold_count"].astype(int).eq(5).all():
        raise ValueError("replacement tasks must each contain five outer folds")
    numeric = replacement[["pooled_r2", "pooled_nrmse", "extrapolation_rx"]].apply(
        pd.to_numeric,
        errors="coerce",
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("replacement task metrics contain non-finite plotted values")

    baseline_keep = baseline.loc[~baseline["task_id"].isin(replacement_set)].copy()
    baseline_keep["source_run_dir"] = str(baseline_run_dir.resolve())
    baseline_keep["alignment_status"] = "matched_existing_representation"
    replacement_work = replacement.copy()
    replacement_work["source_run_dir"] = str(replacement_run_dir.resolve())
    replacement_work["alignment_status"] = "matched_element_fraction_representation"
    combined = pd.concat([baseline_keep, replacement_work], ignore_index=True)
    if len(combined) != len(order) or combined["task_id"].duplicated().any():
        raise ValueError("aligned task metrics must contain exactly one row per configured task")
    return _ordered(combined, order)


def _merge_detail_table(
    baseline: pd.DataFrame,
    replacement: pd.DataFrame,
    *,
    task_order: Sequence[str],
    replacement_tasks: Sequence[str],
    baseline_run_dir: Path,
    replacement_run_dir: Path,
    secondary: str,
) -> pd.DataFrame:
    if "task_id" not in baseline or "task_id" not in replacement:
        raise KeyError("detail tables require task_id")
    replacement_set = set(replacement_tasks)
    baseline_keep = baseline.loc[~baseline["task_id"].isin(replacement_set)].copy()
    baseline_keep["artifact_root"] = str(baseline_run_dir.resolve())
    replacement_work = replacement.copy()
    replacement_work["artifact_root"] = str(replacement_run_dir.resolve())
    combined = pd.concat([baseline_keep, replacement_work], ignore_index=True)
    return _ordered(combined, task_order, secondary)


def _load_extrapolation_rx(path: Path, tasks: Sequence[str]) -> dict[str, float]:
    frame = pd.read_csv(path)
    required = {"task_id", "method_short", "Rx", "representation_id"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"composition severity summary is missing columns: {sorted(missing)}")
    selected = frame.loc[frame["method_short"].eq("Extra.") & frame["task_id"].isin(tasks)].copy()
    if len(selected) != len(tasks) or selected["task_id"].duplicated().any():
        raise ValueError("composition severity summary must contain one Extra. row per replacement task")
    values = dict(zip(selected["task_id"], selected["Rx"].astype(float), strict=True))
    if not all(np.isfinite(value) and value > 0 for value in values.values()):
        raise ValueError("composition extrapolation R_x values must be finite and positive")
    return values


def _validate_component_manifest(component_dir: Path, config: IntegrationConfig) -> bool:
    manifest_path = component_dir / "manifest.json"
    run_config_path = component_dir / "run_config.json"
    if not manifest_path.is_file() or not run_config_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    expected_candidates = 8 if config.max_inner_candidates is None else config.max_inner_candidates
    if (
        manifest.get("task_count") != len(config.replacement_tasks)
        or manifest.get("fold_count") != 5 * len(config.replacement_tasks)
        or manifest.get("saved_outer_model_count") != 5 * len(config.replacement_tasks)
        or run_config.get("tasks") != list(config.replacement_tasks)
        or Path(run_config.get("split_root", "")).resolve(strict=False)
        != config.composition_split_root.resolve(strict=False)
        or Path(run_config.get("rx_summary_path", "")).resolve(strict=False)
        != config.composition_rx_summary.resolve(strict=False)
        or run_config.get("inner_tuning", {}).get("candidate_count") != expected_candidates
        or run_config.get("render_figures") is not False
    ):
        return False
    for item in manifest.get("files", []):
        path = component_dir / item["path"]
        if not path.is_file() or path.stat().st_size != item["size_bytes"]:
            return False
        if _sha256(path) != item["sha256"]:
            return False
    return True


def _component_config(config: IntegrationConfig, component_dir: Path) -> RandomCVConfig:
    return RandomCVConfig(
        project_root=config.project_root,
        split_root=config.composition_split_root,
        rx_summary_path=config.composition_rx_summary,
        output_dir=component_dir,
        tasks=config.replacement_tasks,
        inner_splits=config.inner_splits,
        tuning_seed=config.tuning_seed,
        model_seed=config.model_seed,
        thread_count=config.thread_count,
        max_inner_candidates=config.max_inner_candidates,
        bootstrap_replicates=config.bootstrap_replicates,
        bootstrap_seed=config.bootstrap_seed,
        dpi=config.dpi,
        save_models=True,
        render_figures=False,
    )


def _ensure_component(config: IntegrationConfig, component_dir: Path) -> None:
    if _validate_component_manifest(component_dir, config):
        return
    existing = list(component_dir.rglob("*")) if component_dir.exists() else []
    if existing:
        raise RuntimeError(
            f"composition component is partial or incompatible; use a fresh output directory: {component_dir}"
        )
    run_random_cv_analysis(_component_config(config, component_dir))
    if not _validate_component_manifest(component_dir, config):
        raise RuntimeError("newly trained composition component failed manifest validation")


def _source_provenance(
    task_metrics: pd.DataFrame,
    baseline_config: dict[str, Any],
    config: IntegrationConfig,
    component_dir: Path,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    replacement_set = set(config.replacement_tasks)
    for row in task_metrics.itertuples(index=False):
        replacement = row.task_id in replacement_set
        rows.append(
            {
                "task_id": row.task_id,
                "representation_id": row.representation_id,
                "representation_kind": row.representation_kind,
                "random_cv_run_dir": str(
                    component_dir.resolve() if replacement else config.baseline_run_dir.resolve()
                ),
                "split_root": str(
                    config.composition_split_root.resolve()
                    if replacement
                    else Path(baseline_config["split_root"]).resolve(strict=False)
                ),
                "rx_summary": str(
                    config.composition_rx_summary.resolve()
                    if replacement
                    else Path(baseline_config["rx_summary_path"]).resolve(strict=False)
                ),
                "feature_alignment": row.alignment_status,
            }
        )
    return pd.DataFrame.from_records(rows)


def _external_sources(config: IntegrationConfig) -> list[dict[str, Any]]:
    paths = [
        ("baseline_manifest", config.baseline_run_dir / "manifest.json"),
        ("baseline_task_metrics", config.baseline_run_dir / "task_metrics.csv"),
        ("baseline_fold_metrics", config.baseline_run_dir / "fold_metrics.csv"),
        ("baseline_inner_tuning", config.baseline_run_dir / "inner_tuning.csv"),
        ("composition_rx_summary", config.composition_rx_summary),
    ]
    records = []
    for role, path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"required external source does not exist: {path}")
        records.append(
            {
                "role": role,
                "path": str(path.resolve()),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return records


def _write_manifest(
    output_dir: Path,
    *,
    external_sources: list[dict[str, Any]],
    task_count: int,
    fold_count: int,
    tuning_row_count: int,
    figure_paths: Sequence[Path],
) -> None:
    files = []
    manifest_path = output_dir / "manifest.json"
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path != manifest_path:
            files.append(
                {
                    "path": path.relative_to(output_dir).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    _atomic_json(
        manifest_path,
        {
            "schema_version": 1,
            "analysis": "composition_aligned_random_cv_rx_10_tasks",
            "task_count": task_count,
            "fold_count": fold_count,
            "tuning_row_count": tuning_row_count,
            "saved_composition_outer_model_count": 10,
            "figures": [path.relative_to(output_dir).as_posix() for path in figure_paths],
            "external_sources": external_sources,
            "files": files,
        },
    )


def run_integration(config: IntegrationConfig) -> IntegrationResult:
    """Train the composition K/G component and assemble the aligned 10-task result."""

    for path in (
        config.baseline_run_dir / "run_config.json",
        config.baseline_run_dir / "manifest.json",
        config.composition_rx_summary,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"required integration input does not exist: {path}")
    rx = _load_extrapolation_rx(config.composition_rx_summary, config.replacement_tasks)
    output_dir = config.output_dir
    component_dir = output_dir / "components" / "composition_k_g_nested_cv"
    output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_component(config, component_dir)

    baseline_config = json.loads(
        (config.baseline_run_dir / "run_config.json").read_text(encoding="utf-8")
    )
    baseline_task = _read_table(config.baseline_run_dir, "task_metrics.csv")
    component_task = _read_table(component_dir, "task_metrics.csv")
    aligned = merge_aligned_task_metrics(
        baseline_task,
        component_task,
        task_order=config.task_order,
        replacement_tasks=config.replacement_tasks,
        baseline_run_dir=config.baseline_run_dir,
        replacement_run_dir=component_dir,
        expected_representation_id=config.expected_representation_id,
        expected_representation_kind=config.expected_representation_kind,
    )
    observed_rx = dict(
        zip(
            aligned.loc[aligned["task_id"].isin(config.replacement_tasks), "task_id"],
            aligned.loc[aligned["task_id"].isin(config.replacement_tasks), "extrapolation_rx"].astype(float),
            strict=True,
        )
    )
    if set(observed_rx) != set(rx) or any(
        not np.isclose(observed_rx[task], rx[task], rtol=1e-12, atol=1e-12) for task in rx
    ):
        raise ValueError("component task metrics do not use the configured composition R_x values")

    folds = _merge_detail_table(
        _read_table(config.baseline_run_dir, "fold_metrics.csv"),
        _read_table(component_dir, "fold_metrics.csv"),
        task_order=config.task_order,
        replacement_tasks=config.replacement_tasks,
        baseline_run_dir=config.baseline_run_dir,
        replacement_run_dir=component_dir,
        secondary="fold",
    )
    if len(folds) != 50 or not folds.groupby("task_id").size().eq(5).all():
        raise ValueError("aligned fold metrics must contain five folds for each of ten tasks")
    tuning = _merge_detail_table(
        _read_table(config.baseline_run_dir, "inner_tuning.csv"),
        _read_table(component_dir, "inner_tuning.csv"),
        task_order=config.task_order,
        replacement_tasks=config.replacement_tasks,
        baseline_run_dir=config.baseline_run_dir,
        replacement_run_dir=component_dir,
        secondary="fold",
    )
    correlations = build_correlation_table(
        aligned,
        bootstrap_replicates=config.bootstrap_replicates,
        bootstrap_seed=config.bootstrap_seed,
    )
    plot_source = aligned.loc[
        : ,
        [
            "task_id",
            "target",
            "representation_id",
            "representation_kind",
            "pooled_r2",
            "pooled_nrmse",
            "extrapolation_rx",
            "sample_count",
            "fold_count",
            "source_run_dir",
            "source_rx_file",
            "alignment_status",
        ],
    ].copy()
    plot_source["representation_label"] = plot_source["representation_kind"].map(
        {kind: style["label"] for kind, style in REPRESENTATION_STYLES.items()}
    )
    if plot_source["representation_label"].isna().any():
        raise ValueError("plot source contains an unmapped representation kind")
    provenance = _source_provenance(aligned, baseline_config, config, component_dir)

    _atomic_csv(output_dir / "task_metrics.csv", aligned)
    _atomic_csv(output_dir / "fold_metrics.csv", folds)
    _atomic_csv(output_dir / "inner_tuning.csv", tuning)
    _atomic_csv(output_dir / "correlations.csv", correlations)
    _atomic_csv(output_dir / "plot_source_data.csv", plot_source)
    _atomic_csv(output_dir / "source_provenance.csv", provenance)
    run_payload = json.loads(json.dumps(asdict(config), default=str))
    run_payload.update(
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "composition_extrapolation_rx": rx,
            "scientific_contract": (
                "each plotted Random-CV metric and Extrapolation R_x use the same feature representation"
            ),
        }
    )
    _atomic_json(output_dir / "run_config.json", run_payload)
    figures = tuple(
        render_analysis_figures(aligned, correlations, output_dir / "figures", dpi=config.dpi)
    )
    forbidden = [
        path for path in output_dir.rglob("*") if path.suffix.lower() in FORBIDDEN_FIGURE_SUFFIXES
    ]
    if forbidden:
        raise ValueError(f"forbidden generated figure formats found: {forbidden}")
    external = _external_sources(config)
    _write_manifest(
        output_dir,
        external_sources=external,
        task_count=len(aligned),
        fold_count=len(folds),
        tuning_row_count=len(tuning),
        figure_paths=figures,
    )
    return IntegrationResult(
        output_dir=output_dir,
        task_metrics=aligned,
        fold_metrics=folds,
        inner_tuning=tuning,
        correlations=correlations,
        figures=figures,
    )


def smoke_config(config: IntegrationConfig) -> IntegrationConfig:
    suffix = "" if config.output_dir.name.endswith("_smoke") else "_smoke"
    return replace(
        config,
        output_dir=config.output_dir.with_name(f"{config.output_dir.name}{suffix}"),
        max_inner_candidates=1,
        bootstrap_replicates=100,
    )
