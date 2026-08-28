"""Schema-v3 configuration for the elastic-modulus representation workflow."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class TaskConfig:
    """Shared-source configuration for one paired Matbench target."""

    task_id: str
    data_path: Path
    target_column: str
    structure_column: str = "structure"
    id_column: str | None = None


@dataclass(frozen=True, slots=True)
class ProfileConfig:
    """Representation selection for the ten-task background profile."""

    profile_id: str
    task_representations: dict[str, str]


@dataclass(frozen=True, slots=True)
class MigrationConfig:
    """One-time, explicitly requested legacy-layout migration sources."""

    legacy_elastic_root: Path
    legacy_random_cv_root: Path
    archive_root: Path
    staging_root: Path
    legacy_ofm_split_distances: Path
    legacy_composition_split_distances: Path
    legacy_composition_split_root: Path
    supporting_sources: dict[str, Path]


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """Validated schema-v3 workflow configuration."""

    project_root: Path
    output_dir: Path
    splits_root: Path
    result_directories: dict[str, str]
    migration: MigrationConfig
    tasks: tuple[TaskConfig, ...]
    task_order: tuple[str, ...]
    profiles: tuple[ProfileConfig, ...]
    paired_tasks: tuple[str, str]
    shared_identity_prefix: str
    tail_fractions: tuple[float, ...]
    high_tail_fraction: float
    chemistry_top_elements: int
    chemistry_top_systems: int
    seed: int
    bootstrap_replicates: int
    permutation_replicates: int
    database_null_replicates: int
    diversity_pair_draws: int
    inner_splits: int
    tuning_seed: int
    model_seed: int
    model_thread_count: int
    model_candidates: tuple[dict[str, Any], ...]
    performance_label_offsets: dict[str, dict[str, tuple[float, float]]]
    dpi: int = 600
    schema_version: int = 3

    def __post_init__(self) -> None:
        if self.schema_version != 3:
            raise ValueError(f"unsupported config schema_version: {self.schema_version}")
        expected_directories = {"ofm", "composition", "comparison"}
        if set(self.result_directories) != expected_directories:
            raise ValueError("result_directories must define ofm, composition, and comparison")
        names = tuple(self.result_directories.values())
        if any(not name.strip() or Path(name).name != name for name in names) or len(set(names)) != 3:
            raise ValueError("result directory names must be unique, non-blank basenames")
        if len(self.task_order) != 10 or len(set(self.task_order)) != 10:
            raise ValueError("elastic comparison task_order must contain exactly ten unique tasks")
        expected_profiles = {"composition", "ofm"}
        if len(self.profiles) != 2 or {profile.profile_id for profile in self.profiles} != expected_profiles:
            raise ValueError("profiles must define composition and ofm")
        for profile in self.profiles:
            if set(profile.task_representations) != set(self.task_order):
                raise ValueError(f"profile {profile.profile_id} must configure every task")
        if len(self.paired_tasks) != 2 or len(set(self.paired_tasks)) != 2:
            raise ValueError("paired_tasks must contain exactly two unique task IDs")
        if set(self.paired_tasks).difference(self.task_order):
            raise ValueError("paired_tasks must be present in task_order")
        if len(self.tasks) != 2 or {task.task_id for task in self.tasks} != set(self.paired_tasks):
            raise ValueError("paired_task_data must describe the two paired tasks")
        if not self.shared_identity_prefix.strip():
            raise ValueError("shared_identity_prefix must not be blank")
        for task in self.tasks:
            required = (task.task_id, task.target_column, task.structure_column)
            if any(not value.strip() for value in required):
                raise ValueError("paired task fields must not be blank")
            if task.id_column is not None and not task.id_column.strip():
                raise ValueError("id_column must be null or a non-blank column name")
        if self.tail_fractions != (0.1, 0.2, 0.3):
            raise ValueError("tail_fractions must be exactly [0.1, 0.2, 0.3]")
        if self.high_tail_fraction != 0.2:
            raise ValueError("high_tail_fraction must be exactly 0.2")
        positive = (
            self.chemistry_top_elements,
            self.chemistry_top_systems,
            self.bootstrap_replicates,
            self.permutation_replicates,
            self.database_null_replicates,
            self.diversity_pair_draws,
            self.inner_splits,
            self.model_thread_count,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("counts, replicates, tuning, pair-draw, and thread settings must be positive")
        if self.inner_splits < 2 or not self.model_candidates:
            raise ValueError("nested tuning requires at least two splits and one candidate")
        expected_performance_metrics = {"pooled_r2", "pooled_nrmse"}
        if set(self.performance_label_offsets) != expected_performance_metrics:
            raise ValueError(
                "plotting.performance_label_offsets must define pooled_r2 and pooled_nrmse"
            )
        for metric, offsets in self.performance_label_offsets.items():
            if set(offsets) != set(self.task_order):
                raise ValueError(f"performance label offsets for {metric} must define every task")
            if any(
                len(offset) != 2 or not all(math.isfinite(value) for value in offset)
                for offset in offsets.values()
            ):
                raise ValueError(f"performance label offsets for {metric} must be finite pairs")
        if self.dpi != 600:
            raise ValueError("formal figures require 600 dpi")
        if self.output_dir == self.migration.staging_root:
            raise ValueError("canonical output and staging roots must differ")
        if self.migration.archive_root in {
            self.migration.legacy_elastic_root,
            self.migration.legacy_random_cv_root,
        }:
            raise ValueError("archive root must differ from both legacy roots")

    def profile(self, profile_id: str) -> ProfileConfig:
        """Return one configured profile by stable schema-v3 ID."""

        for profile in self.profiles:
            if profile.profile_id == profile_id:
                return profile
        raise KeyError(profile_id)

    def result_dir(self, result_id: str) -> Path:
        """Return the canonical path for one first-level result bundle."""

        try:
            name = self.result_directories[result_id]
        except KeyError as exc:
            raise KeyError(f"unknown result directory: {result_id}") from exc
        return self.output_dir / name


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve(strict=False) if path.is_absolute() else (root / path).resolve(strict=False)


def _parameter_candidates(grid: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    if not grid:
        raise ValueError("model.parameter_grid must not be empty")
    names = tuple(grid)
    values: list[tuple[Any, ...]] = []
    for name in names:
        raw = grid[name]
        options = tuple(raw) if isinstance(raw, list) else (raw,)
        if not options:
            raise ValueError(f"model.parameter_grid.{name} must not be empty")
        values.append(options)
    return tuple(
        dict(zip(names, combination, strict=True))
        for combination in itertools.product(*values)
    )


def _performance_label_offsets(
    payload: Mapping[str, Any],
) -> dict[str, dict[str, tuple[float, float]]]:
    parsed: dict[str, dict[str, tuple[float, float]]] = {}
    for metric, raw_offsets in payload.items():
        offsets = _mapping(raw_offsets, f"plotting.performance_label_offsets.{metric}")
        parsed[str(metric)] = {}
        for task, raw_offset in offsets.items():
            if not isinstance(raw_offset, (list, tuple)) or len(raw_offset) != 2:
                raise ValueError(
                    f"performance label offset for {metric}/{task} must be a two-value sequence"
                )
            parsed[str(metric)][str(task)] = (float(raw_offset[0]), float(raw_offset[1]))
    return parsed


def load_config(path: str | Path) -> AnalysisConfig:
    """Load and validate the sole schema-v3 elastic analysis config."""

    config_path = Path(path).resolve(strict=True)
    payload = _mapping(yaml.safe_load(config_path.read_text(encoding="utf-8")), "config")
    project_value = Path(payload.get("project_root", "."))
    project_root = (
        project_value.resolve(strict=False)
        if project_value.is_absolute()
        else (config_path.parent.parent / project_value).resolve(strict=False)
    )
    migration_payload = _mapping(payload["migration"], "migration")
    migration_supporting = _mapping(
        migration_payload.get("supporting_sources", {}),
        "migration.supporting_sources",
    )
    model = _mapping(payload.get("model", {}), "model")
    inference = _mapping(payload.get("inference", {}), "inference")
    chemistry = _mapping(payload.get("chemistry", {}), "chemistry")
    plotting = _mapping(payload.get("plotting", {}), "plotting")
    performance_offsets = _performance_label_offsets(
        _mapping(
            plotting.get("performance_label_offsets", {}),
            "plotting.performance_label_offsets",
        )
    )
    tasks = tuple(
        TaskConfig(
            task_id=str(row["task_id"]),
            data_path=_resolve(project_root, row["data_path"]),
            target_column=str(row["target_column"]),
            structure_column=str(row.get("structure_column", "structure")),
            id_column=(None if row.get("id_column") is None else str(row["id_column"])),
        )
        for row in payload["paired_task_data"]
    )
    profiles_payload = _mapping(payload["profiles"], "profiles")
    profiles = tuple(
        ProfileConfig(str(profile_id), {str(key): str(value) for key, value in rows.items()})
        for profile_id, rows in profiles_payload.items()
    )
    result_directories = {
        str(key): str(value)
        for key, value in _mapping(payload["result_directories"], "result_directories").items()
    }
    migration = MigrationConfig(
        legacy_elastic_root=_resolve(project_root, migration_payload["legacy_elastic_root"]),
        legacy_random_cv_root=_resolve(project_root, migration_payload["legacy_random_cv_root"]),
        archive_root=_resolve(project_root, migration_payload["archive_root"]),
        staging_root=_resolve(project_root, migration_payload["staging_root"]),
        legacy_ofm_split_distances=_resolve(
            project_root, migration_payload["legacy_ofm_split_distances"]
        ),
        legacy_composition_split_distances=_resolve(
            project_root, migration_payload["legacy_composition_split_distances"]
        ),
        legacy_composition_split_root=_resolve(
            project_root, migration_payload["legacy_composition_split_root"]
        ),
        supporting_sources={
            name: _resolve(project_root, value) for name, value in migration_supporting.items()
        },
    )
    return AnalysisConfig(
        project_root=project_root,
        output_dir=_resolve(project_root, payload["output_dir"]),
        splits_root=_resolve(project_root, payload["splits_root"]),
        result_directories=result_directories,
        migration=migration,
        tasks=tasks,
        task_order=tuple(map(str, payload["task_order"])),
        profiles=profiles,
        paired_tasks=tuple(map(str, payload["paired_tasks"])),  # type: ignore[arg-type]
        shared_identity_prefix=str(payload["shared_identity_prefix"]),
        tail_fractions=tuple(float(value) for value in payload["tail_fractions"]),
        high_tail_fraction=float(chemistry.get("high_tail_fraction", 0.2)),
        chemistry_top_elements=int(chemistry.get("top_elements", 12)),
        chemistry_top_systems=int(chemistry.get("top_systems", 12)),
        seed=int(inference.get("seed", 314159)),
        bootstrap_replicates=int(inference.get("bootstrap_replicates", 2_000)),
        permutation_replicates=int(inference.get("permutation_replicates", 10_000)),
        database_null_replicates=int(inference.get("database_null_replicates", 10_000)),
        diversity_pair_draws=int(inference.get("diversity_pair_draws", 512)),
        inner_splits=int(model.get("inner_splits", 3)),
        tuning_seed=int(model.get("tuning_seed", 314159)),
        model_seed=int(model.get("model_seed", 42)),
        model_thread_count=int(model.get("thread_count", 1)),
        model_candidates=_parameter_candidates(
            _mapping(model["parameter_grid"], "model.parameter_grid")
        ),
        performance_label_offsets=performance_offsets,
        dpi=int(payload.get("dpi", 600)),
        schema_version=int(payload.get("schema_version", 0)),
    )
