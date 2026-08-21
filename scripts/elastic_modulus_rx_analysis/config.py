"""Validated configuration for the elastic-modulus representation audit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .splits_and_severity import CompositionSplitSettings, CompositionTaskSpec


@dataclass(frozen=True, slots=True)
class InferenceSettings:
    seed: int = 314159
    bootstrap_replicates: int = 2_000
    permutation_replicates: int = 10_000
    max_pair_draws: int = 100_000
    bootstrap_pair_draws: int = 512
    permutation_pair_pool: int = 25_000
    structural_bootstrap_replicates: int = 2_000

    def __post_init__(self) -> None:
        for name, value in (
            ("bootstrap_replicates", self.bootstrap_replicates),
            ("permutation_replicates", self.permutation_replicates),
            ("max_pair_draws", self.max_pair_draws),
            ("bootstrap_pair_draws", self.bootstrap_pair_draws),
            ("permutation_pair_pool", self.permutation_pair_pool),
            ("structural_bootstrap_replicates", self.structural_bootstrap_replicates),
        ):
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    project_root: Path
    output_dir: Path
    splits_dir: Path
    ofm_split_distances: Path
    ofm_severity_summary: Path
    random_cv_task_metrics: Path
    tasks: tuple[CompositionTaskSpec, ...]
    split_settings: CompositionSplitSettings
    inference: InferenceSettings
    tail_fractions: tuple[float, ...] = (0.1, 0.2, 0.3)
    dpi: int = 600
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"unsupported config schema_version: {self.schema_version}")
        if len(self.tasks) != 2:
            raise ValueError("elastic-modulus audit requires exactly two paired tasks")
        if len({task.task_id for task in self.tasks}) != len(self.tasks):
            raise ValueError("task IDs must be unique")
        if self.dpi != 600:
            raise ValueError("publication figures must use 600 dpi")
        if not self.tail_fractions or any(not 0.0 < value < 1.0 for value in self.tail_fractions):
            raise ValueError("tail_fractions must lie strictly between zero and one")
        if 0.2 not in self.tail_fractions:
            raise ValueError("tail_fractions must include the canonical 0.2 analysis")


def _resolve(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve(strict=False) if path.is_absolute() else (project_root / path).resolve(strict=False)


def _mapping(payload: Any, name: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"{name} must be a mapping")
    return payload


def load_config(path: str | Path) -> AnalysisConfig:
    """Load a versioned YAML analysis specification."""

    config_path = Path(path).resolve(strict=True)
    payload = _mapping(yaml.safe_load(config_path.read_text(encoding="utf-8")), "config")
    project_value = Path(payload.get("project_root", "."))
    project_root = (
        project_value.resolve(strict=False)
        if project_value.is_absolute()
        else (config_path.parent.parent / project_value).resolve(strict=False)
    )
    task_rows = payload.get("tasks")
    if not isinstance(task_rows, list) or not task_rows:
        raise ValueError("config tasks must be a non-empty list")
    tasks = tuple(
        CompositionTaskSpec(
            task_id=str(row["task_id"]),
            alloy_type=str(row["alloy_type"]),
            data_path=_resolve(project_root, row["data_path"]),
            target_column=str(row["target_column"]),
            structure_column=str(row.get("structure_column", "structure")),
            id_column=str(row.get("id_column", "ID")),
        )
        for row in task_rows
    )
    split = _mapping(payload.get("split", {}), "split")
    split_settings = CompositionSplitSettings(
        random_state=int(split.get("random_state", 42)),
        test_size=float(split.get("test_size", 0.2)),
        extrapolation_side=str(split.get("extrapolation_side", "low_to_high")),
        random_cv_folds=int(split.get("random_cv_folds", 5)),
        loco_cluster_count=int(split.get("loco_cluster_count", 50)),
        sparse_candidate_pool_size=int(split.get("sparse_candidate_pool_size", 500)),
        sparse_cluster_count=int(split.get("sparse_cluster_count", 50)),
        sparse_samples_per_cluster=int(split.get("sparse_samples_per_cluster", 1)),
        sparse_neighbors_per_seed=int(split.get("sparse_neighbors_per_seed", 5)),
        pca_components=(
            None if split.get("pca_components", 20) is None else int(split.get("pca_components", 20))
        ),
    )
    inference_payload = _mapping(payload.get("inference", {}), "inference")
    inference = InferenceSettings(
        seed=int(inference_payload.get("seed", 314159)),
        bootstrap_replicates=int(inference_payload.get("bootstrap_replicates", 2_000)),
        permutation_replicates=int(inference_payload.get("permutation_replicates", 10_000)),
        max_pair_draws=int(inference_payload.get("max_pair_draws", 100_000)),
        bootstrap_pair_draws=int(inference_payload.get("bootstrap_pair_draws", 512)),
        permutation_pair_pool=int(inference_payload.get("permutation_pair_pool", 25_000)),
        structural_bootstrap_replicates=int(
            inference_payload.get("structural_bootstrap_replicates", 2_000)
        ),
    )
    output_dir = _resolve(project_root, payload["output_dir"])
    return AnalysisConfig(
        project_root=project_root,
        output_dir=output_dir,
        splits_dir=_resolve(project_root, payload.get("splits_dir", output_dir / "splits")),
        ofm_split_distances=_resolve(project_root, payload["ofm_split_distances"]),
        ofm_severity_summary=_resolve(project_root, payload["ofm_severity_summary"]),
        random_cv_task_metrics=_resolve(project_root, payload["random_cv_task_metrics"]),
        tasks=tasks,
        split_settings=split_settings,
        inference=inference,
        tail_fractions=tuple(float(value) for value in payload.get("tail_fractions", (0.1, 0.2, 0.3))),
        dpi=int(payload.get("dpi", 600)),
        schema_version=int(payload.get("schema_version", 1)),
    )
