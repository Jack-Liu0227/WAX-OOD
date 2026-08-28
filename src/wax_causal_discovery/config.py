"""Validated configuration for the dataset-agnostic discovery workflow."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ANALYSIS_NAME = "wax_causal_discovery"
_SAFE_NAMESPACE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _validate_namespace(value: str, label: str) -> None:
    candidate = Path(value)
    if (
        not value
        or value in {".", ".."}
        or candidate.name != value
        or "/" in value
        or "\\" in value
        or _SAFE_NAMESPACE.fullmatch(value) is None
        or value.endswith((".", " "))
        or value.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES
    ):
        raise ValueError(f"{label} must be one safe path component: {value!r}")


@dataclass(frozen=True)
class DiscoverySpec:
    wax_output_root: Path
    thresholds: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)
    rank_limit: int = 6
    minimum_hps: float = 0.75
    minimum_direction_consistency: float = 0.75
    minimum_interval_iou: float = 0.50
    highood_quantile: float = 0.75
    minimum_range_support: int = 3
    bootstrap_replicates: int = 500


@dataclass(frozen=True)
class EstimatorSpec:
    folds: int = 5
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46)
    spline_knots: int = 5
    grid_points: int = 80
    bootstrap_replicates: int = 500
    minimum_local_support: int = 10
    minimum_source_support: int = 3
    minimum_direction_stability: float = 0.80
    support_quantiles: tuple[float, float] = (0.05, 0.95)
    ridge_alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)


@dataclass(frozen=True)
class TreatmentRule:
    feature: str | None = None
    role: str | None = None
    type: str = "continuous"
    threshold: float = 0.0
    positive_only: bool = False
    shared_presence_group: str | None = None
    reference_component: str | None = None
    replacement_strategy: str = "reference_component"
    adjustment_columns: tuple[str, ...] = ()
    adjustment_strategy: str = "all_other_active"


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    target_column: str
    label: str | None = None
    objective: str = "maximize"


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    path: Path
    sample_id_column: str
    tasks: tuple[TaskSpec, ...]
    source_column: str | None = None
    family_column: str | None = None
    excluded_columns: tuple[str, ...] = ()
    treatment_defaults: tuple[TreatmentRule, ...] = ()
    treatment_overrides: tuple[TreatmentRule, ...] = ()
    joint_treatments: tuple[tuple[str, str], ...] = ()
    mediator_columns: tuple[str, ...] = ()
    experimental_feedback_path: Path | None = None


@dataclass(frozen=True)
class AnalysisConfig:
    project_root: Path
    discovery: DiscoverySpec
    estimator: EstimatorSpec
    datasets: tuple[DatasetSpec, ...]
    output_root: Path
    model_root: Path | None = None
    analysis_name: str = ANALYSIS_NAME
    dpi: int = 600
    random_baseline_repeats: int = 5

    def __post_init__(self) -> None:
        if self.analysis_name != ANALYSIS_NAME:
            raise ValueError(f"analysis_name must be {ANALYSIS_NAME!r}")
        if not self.datasets:
            raise ValueError("at least one dataset is required")
        dataset_ids = [dataset.dataset_id for dataset in self.datasets]
        if len(dataset_ids) != len(set(dataset_ids)):
            raise ValueError("dataset_id values must be unique")
        for dataset_id in dataset_ids:
            _validate_namespace(dataset_id, "dataset_id")
        task_ids = [task.task_id for dataset in self.datasets for task in dataset.tasks]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("task_id values must be unique across datasets")
        for task_id in task_ids:
            _validate_namespace(task_id, "task_id")
        invalid_objectives = sorted(
            {
                task.objective
                for dataset in self.datasets
                for task in dataset.tasks
                if task.objective not in {"maximize", "minimize"}
            }
        )
        if invalid_objectives:
            raise ValueError(
                "task objective must be 'maximize' or 'minimize': "
                + ", ".join(invalid_objectives)
            )
        if self.dpi != 600:
            raise ValueError("publication output must use 600 dpi")
        if not 0 < self.discovery.minimum_hps <= 1:
            raise ValueError("minimum_hps must be in (0, 1]")
        if self.discovery.rank_limit < 1:
            raise ValueError("rank_limit must be positive")
        if len(self.discovery.thresholds) < 2:
            raise ValueError("at least two performance thresholds are required")
        if self.estimator.folds < 2 or len(self.estimator.seeds) < 1:
            raise ValueError("cross-fitting requires folds >= 2 and at least one seed")
        if self.estimator.bootstrap_replicates < 100:
            raise ValueError("bootstrap_replicates must be at least 100")
        project = self.project_root.resolve()
        output = self.output_root.resolve()
        model = (
            self.model_root or self.project_root / "models" / ANALYSIS_NAME
        ).resolve()
        for path, label in ((output, "output_root"), (model, "model_root")):
            if path == project or not _is_relative_to(path, project):
                raise ValueError(f"{label} must be a strict descendant of project_root")
        if _is_relative_to(output, model) or _is_relative_to(model, output):
            raise ValueError("output_root and model_root must not overlap")
        scientific_inputs = [
            (self.discovery.wax_output_root.resolve(), "discovery.wax_output_root"),
            *((dataset.path.resolve(), f"dataset {dataset.dataset_id} path") for dataset in self.datasets),
        ]
        for input_path, label in scientific_inputs:
            for write_root, write_label in ((output, "output_root"), (model, "model_root")):
                if _is_relative_to(input_path, write_root) or _is_relative_to(write_root, input_path):
                    raise ValueError(f"{write_label} must not overlap {label}")


def _tuple(value: Any) -> tuple[str, ...]:
    if value in (None, ""):
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)


def _path(value: Any, root: Path) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _rule(raw: dict[str, Any]) -> TreatmentRule:
    return TreatmentRule(
        feature=None if raw.get("feature") is None else str(raw["feature"]),
        role=None if raw.get("role") is None else str(raw["role"]),
        type=str(raw.get("type", "continuous")),
        threshold=float(raw.get("threshold", 0.0)),
        positive_only=bool(raw.get("positive_only", False)),
        shared_presence_group=raw.get("shared_presence_group"),
        reference_component=raw.get("reference_component"),
        replacement_strategy=str(raw.get("replacement_strategy", "reference_component")),
        adjustment_columns=_tuple(raw.get("adjustment_columns")),
        adjustment_strategy=str(raw.get("adjustment_strategy", "all_other_active")),
    )


def load_config(path: str | Path) -> AnalysisConfig:
    """Load a single- or multi-dataset YAML configuration."""
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if raw.get("include"):
        include_path = (config_path.parent / str(raw["include"])).resolve()
        included = yaml.safe_load(include_path.read_text(encoding="utf-8")) or {}
        selected = set(str(item) for item in raw.get("select_datasets", []))
        overrides = {key: value for key, value in raw.items() if key not in {"include", "select_datasets"}}
        raw = {**included, **overrides}
        if selected:
            raw["datasets"] = [
                item for item in included.get("datasets", []) if str(item.get("dataset_id")) in selected
            ]
    inferred_root = (
        config_path.parents[2]
        if config_path.parent.name == "wax_causal_discovery"
        else config_path.parent
    )
    root = _path(raw.get("project_root"), config_path.parent) or inferred_root
    discovery_raw = raw.get("discovery", {}) or {}
    discovery = DiscoverySpec(
        wax_output_root=_path(
            discovery_raw.get(
                "wax_output_root",
                "output/paper_figures/wx_wy_wax_extrapolation_thresholds",
            ),
            root,
        )
        or root,
        thresholds=tuple(float(item) for item in discovery_raw.get("thresholds", [0.05, 0.10, 0.15, 0.20])),
        rank_limit=int(discovery_raw.get("rank_limit", 6)),
        minimum_hps=float(discovery_raw.get("minimum_hps", 0.75)),
        minimum_direction_consistency=float(discovery_raw.get("minimum_direction_consistency", 0.75)),
        minimum_interval_iou=float(discovery_raw.get("minimum_interval_iou", 0.50)),
        highood_quantile=float(discovery_raw.get("highood_quantile", 0.75)),
        minimum_range_support=int(discovery_raw.get("minimum_range_support", 3)),
        bootstrap_replicates=int(discovery_raw.get("bootstrap_replicates", 500)),
    )
    estimator_raw = raw.get("estimator", {}) or {}
    estimator = EstimatorSpec(
        folds=int(estimator_raw.get("folds", 5)),
        seeds=tuple(int(item) for item in estimator_raw.get("seeds", [42, 43, 44, 45, 46])),
        spline_knots=int(estimator_raw.get("spline_knots", 5)),
        grid_points=int(estimator_raw.get("grid_points", 80)),
        bootstrap_replicates=int(estimator_raw.get("bootstrap_replicates", 500)),
        minimum_local_support=int(estimator_raw.get("minimum_local_support", 10)),
        minimum_source_support=int(estimator_raw.get("minimum_source_support", 3)),
        minimum_direction_stability=float(estimator_raw.get("minimum_direction_stability", 0.80)),
        support_quantiles=tuple(float(item) for item in estimator_raw.get("support_quantiles", [0.05, 0.95])),
        ridge_alphas=tuple(float(item) for item in estimator_raw.get("ridge_alphas", [0.01, 0.1, 1.0, 10.0, 100.0])),
    )
    datasets: list[DatasetSpec] = []
    for item in raw.get("datasets", []):
        tasks = tuple(
            TaskSpec(
                task_id=str(task["task_id"]),
                target_column=str(task["target_column"]),
                label=task.get("label"),
                objective=str(task.get("objective", "maximize")),
            )
            for task in item.get("tasks", [])
        )
        feedback = _path(item.get("experimental_feedback_path"), root)
        datasets.append(
            DatasetSpec(
                dataset_id=str(item["dataset_id"]),
                path=_path(item["path"], root) or root,
                sample_id_column=str(item["sample_id_column"]),
                tasks=tasks,
                source_column=item.get("source_column"),
                family_column=item.get("family_column"),
                excluded_columns=_tuple(item.get("excluded_columns")),
                treatment_defaults=tuple(_rule(rule) for rule in item.get("treatment_defaults", [])),
                treatment_overrides=tuple(_rule(rule) for rule in item.get("treatment_overrides", [])),
                joint_treatments=tuple((str(pair[0]), str(pair[1])) for pair in item.get("joint_treatments", [])),
                mediator_columns=_tuple(item.get("mediator_columns")),
                experimental_feedback_path=feedback,
            )
        )
    output_root = _path(
        raw.get("output_root", "output/paper_figures/wax_causal_discovery"), root
    ) or root
    model_root = _path(raw.get("model_root", "models/wax_causal_discovery"), root)
    return AnalysisConfig(
        project_root=root,
        discovery=discovery,
        estimator=estimator,
        datasets=tuple(datasets),
        output_root=output_root,
        model_root=model_root,
        analysis_name=str(raw.get("analysis_name", ANALYSIS_NAME)),
        dpi=int(raw.get("dpi", 600)),
        random_baseline_repeats=int(raw.get("random_baseline_repeats", 5)),
    )
